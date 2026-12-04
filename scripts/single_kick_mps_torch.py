"""Single depolarizing/Pauli kick on the open chain, raw PyTorch MPS (TEBD) for GPU / Colab / CPU.

Reads the 4-site Floquet gate CSV exported by `rust/examples/floquet_open.rs` (`gates L dt [seed]`) and writes the
exact same `profile_L<L>_m<m>_chi<chi>.csv` and `summary_L<L>_m<m>_chi<chi>.csv` format as `julia/single_kick_mps.jl`.

Key GPU optimizations over ITensor:
- Zero wrapper overhead: raw PyTorch tensors `(Dl, 2, Dr)` on CUDA/CPU.
- QR canonicalization (`torch.linalg.qr`) instead of SVD for moving the orthogonality center.
- Choice of `--split eigh` (Hermitian Gram matrix `M @ M.mH`, 4-15x faster on CUDA with zero division by small
  singular values) or `--split svd` (`torch.linalg.svd`, full singular-value precision down to machine eps).
- Optional `--measure-entropy` (compute per-bond von Neumann entropy via SVD during measurement; off or every cycle).

Colab / local usage:
  python scripts/single_kick_mps_torch.py --gates data/single_kick_mps/gates_L48_dt0.1.csv ^
      --phase-index 0 --chi 256 --precision 32 --device cuda --split eigh --out data/single_kick_mps/torch_f32
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


def read_gates(path: Path):
    """Read `floquet_open gates` CSV -> (L, dt, layers) where each layer is [(k0, G16_rowmajor), ...].

    In the CSV, local bit q = site k + q (0 = up, 1 = down), so flat index is b0 + 2*b1 + 4*b2 + 8*b3.
    In PyTorch (row-major), flattening (b0, b1, b2, b3) gives 8*b0 + 4*b1 + 2*b2 + b3, so we bit-reverse
    rows and columns once on load into a (16, 16) complex128 numpy matrix.
    """
    L, dt = 0, 0.0
    ks = []
    mats = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            L = int(row["L"])
            dt = float(row["dt"])
            g = int(row["gate"])
            if g >= len(ks):
                ks.append(int(row["k"]))
                mats.append(np.zeros((16, 16), dtype=np.complex128))
            mats[g][int(row["row"]), int(row["col"])] = complex(float(row["re"]), float(row["im"]))

    # Bit-reverse 4-bit indices: (b0 + 2*b1 + 4*b2 + 8*b3) <-> (8*b0 + 4*b1 + 2*b2 + b3)
    rev = np.array([((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3) for i in range(16)])
    layers = []
    for g, k in enumerate(ks):
        if g == 0 or k < ks[g - 1]:
            layers.append([])
        W = mats[g][np.ix_(rev, rev)]
        layers[-1].append((k, W))
    return L, dt, layers


def product_mps(L: int, vec: np.ndarray, dtype: torch.dtype, storage_device: torch.device):
    """Product MPS of single-site vectors `vec` (shape (2,), index 0=up, 1=down); center at 0."""
    t = torch.tensor(vec, dtype=dtype, device=storage_device).reshape(1, 2, 1)
    return [t.clone() for _ in range(L)]


def _to(t: torch.Tensor, dev: torch.device) -> torch.Tensor:
    return t if t.device == dev else t.to(dev)


def move_center(psi, center: int, target: int, compute_device: torch.device) -> int:
    """Shift orthogonality center from `center` to `target` using QR (no SVD)."""
    while center < target:
        storage = psi[center].device
        T = psi[center]
        Dl, d, Dr = T.shape
        if Dr == 1:
            nrm = torch.linalg.norm(T)
            psi[center] = T / nrm
            psi[center + 1] = psi[center + 1] * nrm
        else:
            Tg = _to(T, compute_device)
            Ng = _to(psi[center + 1], compute_device)
            Q, R = torch.linalg.qr(Tg.reshape(Dl * d, Dr), mode="reduced")
            psi[center] = _to(Q.reshape(Dl, d, Q.shape[1]), storage)
            psi[center + 1] = _to(torch.einsum("ab,bcr->acr", R, Ng), storage)
        center += 1
    while center > target:
        storage = psi[center].device
        T = psi[center]
        Dl, d, Dr = T.shape
        if Dl == 1:
            nrm = torch.linalg.norm(T)
            psi[center] = T / nrm
            psi[center - 1] = psi[center - 1] * nrm
        else:
            Tg = _to(T, compute_device)
            Pg = _to(psi[center - 1], compute_device)
            # LQ via QR of transpose: T^T = Q R => T = R^T Q^T
            Q, R = torch.linalg.qr(Tg.reshape(Dl, d * Dr).mT, mode="reduced")
            r = Q.shape[1]
            psi[center] = _to(Q.mT.reshape(r, d, Dr), storage)
            psi[center - 1] = _to(torch.einsum("lab,bc->lac", Pg, R.mT), storage)
        center -= 1
    return center


EIGH_CPU_FALLBACKS = 0


def _safe_eigh(G: torch.Tensor):
    """Hermitian eigh on GPU with fast CPU-LAPACK eigh fallback if cuSOLVER fails on clustered zeros."""
    global EIGH_CPU_FALLBACKS
    try:
        return torch.linalg.eigh(G)
    except torch._C._LinAlgError:
        EIGH_CPU_FALLBACKS += 1
        w, U = torch.linalg.eigh(G.cpu())
        return w.to(G.device), U.to(G.device)


def split_matrix(M: torch.Tensor, maxdim: int, cutoff: float, rightward: bool, method: str):
    """Split matrix M (m, n) into (left_factor, right_factor, trunc_err).

    If rightward=True: left_factor is left-isometric (m, k), right_factor is (k, n).
    If rightward=False: left_factor is (m, k), right_factor is right-isometric (k, n).
    """
    m, n = M.shape
    r_full = min(m, n)
    # Fast exact path when r_full == 1 (product state outside light cone)
    if r_full == 1:
        nrm = torch.linalg.norm(M)
        if rightward:
            if m == 1:
                return torch.ones((1, 1), dtype=M.dtype, device=M.device), M, 0.0
            U = M / nrm
            return U, nrm.reshape(1, 1).to(M.dtype), 0.0
        else:
            if n == 1:
                return M, torch.ones((1, 1), dtype=M.dtype, device=M.device), 0.0
            Vh = M / nrm
            return nrm.reshape(1, 1).to(M.dtype), Vh, 0.0

    use_eigh = (method == "eigh") or (method == "hybrid" and r_full > 32)
    svd_driver = "gesvd" if M.is_cuda else None
    if use_eigh:
        # Hermitian Gram matrix on the smaller dimension; zero division by small singular values
        if m <= n:
            G = M @ M.mH
            G = 0.5 * (G + G.mH)
            w, U = _safe_eigh(G)  # ascending eigenvalues = sigma^2
            w = torch.clamp(w, min=0.0)
            total = w.sum()
            if cutoff > 0.0 and total > 0.0:
                csum = torch.cumsum(w, dim=0)
                drop = int((csum <= cutoff * total).sum().item())
                k = max(1, min(maxdim, r_full - drop))
            else:
                k = min(maxdim, r_full)
            U_k = U[:, r_full - k :]
            err = float((w[: r_full - k].sum() / total).item()) if (r_full > k and total > 0.0) else 0.0
            if rightward:
                return U_k, U_k.mH @ M, err
            else:
                B = U_k.mH @ M  # (k, n)
                Q, R = torch.linalg.qr(B.mT, mode="reduced")
                return U_k @ R.mT, Q.mT, err
        else:
            G = M.mH @ M
            G = 0.5 * (G + G.mH)
            w, V = _safe_eigh(G)
            w = torch.clamp(w, min=0.0)
            total = w.sum()
            if cutoff > 0.0 and total > 0.0:
                csum = torch.cumsum(w, dim=0)
                drop = int((csum <= cutoff * total).sum().item())
                k = max(1, min(maxdim, r_full - drop))
            else:
                k = min(maxdim, r_full)
            V_k = V[:, r_full - k :]
            err = float((w[: r_full - k].sum() / total).item()) if (r_full > k and total > 0.0) else 0.0
            if not rightward:
                return M @ V_k, V_k.mH, err
            else:
                B = M @ V_k  # (m, k)
                Q, R = torch.linalg.qr(B, mode="reduced")
                return Q, R @ V_k.mH, err

    U, S, Vh = torch.linalg.svd(M, full_matrices=False, driver=svd_driver)
    s2 = S * S
    total = s2.sum()
    if cutoff > 0.0 and total > 0.0:
        tail = torch.cumsum(s2.flip(0), dim=0)
        drop = int((tail <= cutoff * total).sum().item())
        k = max(1, min(maxdim, r_full - drop))
    else:
        k = min(maxdim, r_full)
    err = float((s2[k:].sum() / total).item()) if (r_full > k and total > 0.0) else 0.0
    if rightward:
        return U[:, :k], S[:k].unsqueeze(1) * Vh[:k, :], err
    else:
        return U[:, :k] * S[:k].unsqueeze(0), Vh[:k, :], err


def apply_gate(psi, center: int, G16: torch.Tensor, k: int, rightward: bool, maxdim: int, cutoff: float, method: str):
    """Apply 4-site gate G16 (16, 16) on sites k..k+3 and split back."""
    compute_device = G16.device
    storage = psi[k].device
    center = move_center(psi, center, k if rightward else k + 3, compute_device)
    T0 = _to(psi[k], compute_device)
    T1 = _to(psi[k + 1], compute_device)
    T2 = _to(psi[k + 2], compute_device)
    T3 = _to(psi[k + 3], compute_device)
    Dl = T0.shape[0]
    Dr = T3.shape[2]

    # Contract 4 tensors sequentially: (Dl, 2, 2, 2, 2, Dr) -> (Dl, 16, Dr)
    t01 = torch.einsum("lab,bcd->lacd", T0, T1)            # (Dl, 2, 2, r1)
    t23 = torch.einsum("lab,bcd->lacd", T2, T3)            # (r1, 2, 2, Dr)
    del T0, T1, T2, T3
    phi = torch.einsum("labx,xcde->labcde", t01, t23)      # (Dl, 2, 2, 2, 2, Dr)
    del t01, t23
    phi = phi.reshape(Dl, 16, Dr)

    # Apply gate G16: (16, 16) on axis 1 via single GEMM
    phi = (G16 @ phi.permute(1, 0, 2).reshape(16, Dl * Dr)).reshape(16, Dl, Dr).permute(1, 0, 2).contiguous()

    err = 0.0
    if rightward:
        cur = phi.reshape(Dl * 2, 8 * Dr)
        del phi
        L_dim = Dl
        for step in range(3):
            U, cur, e = split_matrix(cur, maxdim, cutoff, rightward=True, method=method)
            err += e
            r = U.shape[1]
            psi[k + step] = _to(U.reshape(L_dim, 2, r), storage)
            del U
            L_dim = r
            if step < 2:
                cur = cur.reshape(L_dim * 2, -1)
        cur = cur / torch.linalg.norm(cur)
        psi[k + 3] = _to(cur.reshape(L_dim, 2, Dr), storage)
        center = k + 3
    else:
        cur = phi.reshape(Dl * 8, 2 * Dr)
        del phi
        R_dim = Dr
        for step in range(3):
            cur, Vh, e = split_matrix(cur, maxdim, cutoff, rightward=False, method=method)
            err += e
            r = Vh.shape[0]
            psi[k + 3 - step] = _to(Vh.reshape(r, 2, R_dim), storage)
            del Vh
            R_dim = r
            if step < 2:
                cur = cur.reshape(-1, 2 * R_dim)
        cur = cur / torch.linalg.norm(cur)
        psi[k] = _to(cur.reshape(Dl, 2, R_dim), storage)
        center = k

    return center, err


def measure(psi, center: int, Xop: torch.Tensor, Yop: torch.Tensor, Rop: torch.Tensor, compute_entropy: bool):
    """Single sweep measuring <sigma^x_j>, <sigma^y_j>, <R_{j,j+1}>, and optionally bond entropy S_j."""
    compute_device = Xop.device
    storage = psi[0].device
    L = len(psi)
    rightward = center <= L // 2
    center = move_center(psi, center, 0 if rightward else L - 1, compute_device)

    mx = np.zeros(L, dtype=np.float64)
    my = np.zeros(L, dtype=np.float64)
    R = np.full(L, np.nan, dtype=np.float64)
    S = np.full(L, np.nan, dtype=np.float64)

    order = range(L) if rightward else range(L - 1, -1, -1)
    for j in order:
        T = _to(psi[j], compute_device)  # (Dl, 2, Dr)
        # 1-site reduced density matrix rho1 = sum_{l,r} T[l, a, r] T*[l, b, r]
        rho1 = torch.einsum("lar,lbr->ab", T, T.conj())
        nrm = torch.real(rho1[0, 0] + rho1[1, 1])
        mx[j] = float((torch.real(torch.sum(rho1 * Xop.T)) / nrm).item())
        my[j] = float((torch.real(torch.sum(rho1 * Yop.T)) / nrm).item())

        if rightward and j < L - 1:
            Tn = _to(psi[j + 1], compute_device)
            T2 = torch.einsum("lab,bcr->lacr", T, Tn)  # (Dl, 2, 2, Dr2)
            # Singlet expectation: <s| T2^\dagger T2 |s> where |s> = (|01> - |10>)/sqrt(2)
            diff = T2[:, 0, 1, :] - T2[:, 1, 0, :]
            R[j] = float((0.5 * torch.real(torch.sum(diff * diff.conj())) / nrm).item())
            del T2, diff
            # Move center right to j + 1 via QR; bond entropy from eigvalsh(R R^H) (no SVD needed)
            Dl, d, Dr = T.shape
            if Dr == 1:
                if compute_entropy:
                    S[j] = 0.0
                s_nrm = torch.sqrt(nrm)
                psi[j] = _to(T / s_nrm, storage)
                psi[j + 1] = _to(Tn * s_nrm, storage)
            else:
                Q, Rm = torch.linalg.qr(T.reshape(Dl * d, Dr), mode="reduced")
                if compute_entropy:
                    G = Rm @ Rm.mH
                    w = torch.clamp(torch.linalg.eigvalsh(0.5 * (G + G.mH)).to(torch.float64), min=0.0)
                    p = w / w.sum()
                    p_nz = p[p > 0]
                    S[j] = float((-(p_nz * torch.log(p_nz)).sum()).item())
                psi[j] = _to(Q.reshape(Dl, d, Q.shape[1]), storage)
                psi[j + 1] = _to(torch.einsum("ab,bcr->acr", Rm, Tn), storage)
            center = j + 1
        elif not rightward and j > 0:
            Tp = _to(psi[j - 1], compute_device)
            T2 = torch.einsum("lab,bcr->lacr", Tp, T)
            diff = T2[:, 0, 1, :] - T2[:, 1, 0, :]
            R[j - 1] = float((0.5 * torch.real(torch.sum(diff * diff.conj())) / nrm).item())
            del T2, diff
            Dl, d, Dr = T.shape
            if Dl == 1:
                if compute_entropy:
                    S[j - 1] = 0.0
                s_nrm = torch.sqrt(nrm)
                psi[j] = _to(T / s_nrm, storage)
                psi[j - 1] = _to(Tp * s_nrm, storage)
            else:
                Q, Rm = torch.linalg.qr(T.reshape(Dl, d * Dr).mT, mode="reduced")
                if compute_entropy:
                    G = Rm @ Rm.mH
                    w = torch.clamp(torch.linalg.eigvalsh(0.5 * (G + G.mH)).to(torch.float64), min=0.0)
                    p = w / w.sum()
                    p_nz = p[p > 0]
                    S[j - 1] = float((-(p_nz * torch.log(p_nz)).sum()).item())
                psi[j] = _to(Q.mT.reshape(Q.shape[1], d, Dr), storage)
                psi[j - 1] = _to(torch.einsum("lab,bc->lac", Tp, Rm.mT), storage)
            center = j - 1

    return center, mx, my, R, S


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gates", required=True, type=Path)
    ap.add_argument("--phase-index", required=True, type=int)
    ap.add_argument("--phases", type=int, default=8)
    ap.add_argument("--chi", type=int, default=256)
    ap.add_argument("--cutoff", type=float, default=1e-10)
    ap.add_argument("--tmax", type=float, default=8.0)
    ap.add_argument("--border", type=float, default=0.02)
    ap.add_argument("--site", type=int, default=None)
    ap.add_argument("--axes", type=str, default="auto")
    ap.add_argument("--precision", choices=["32", "64"], default="32")
    ap.add_argument("--device", choices=["cuda", "cpu", "auto"], default="auto")
    ap.add_argument("--split", choices=["eigh", "svd", "hybrid"], default="hybrid")
    ap.add_argument("--no-entropy", action="store_true", help="Skip SVD entropy computation in measure() for max speed")
    ap.add_argument("--offload-mps", action="store_true", help="Keep inactive MPS tensors in CPU RAM (caps VRAM to ~2.5 GB at chi=2048)")
    ap.add_argument("--out", type=Path, default=Path("data/single_kick_mps/torch"))
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    storage_device = torch.device("cpu") if (args.offload_mps and device.type == "cuda") else device
    dtype = torch.complex64 if args.precision == "32" else torch.complex128

    L, dt, layers_np = read_gates(args.gates)
    site = args.site if args.site is not None else L // 2
    phase = 2.0 * math.pi * args.phase_index / args.phases
    args.out.mkdir(parents=True, exist_ok=True)

    trivial_x = abs(math.sin(phase)) < 1e-9
    trivial_y = abs(math.cos(phase)) < 1e-9
    if args.axes != "auto":
        runs = [(a, 1.0 / 3.0) for a in args.axes.split(",")]
    elif trivial_x or trivial_y:
        runs = [("Z", 2.0 / 3.0)]
    else:
        runs = [("X", 1.0 / 3.0), ("Y", 1.0 / 3.0), ("Z", 1.0 / 3.0)]

    # Single-site spin state along -(cos phi, sin phi, 0)
    theta = math.atan2(-math.sin(phase), -math.cos(phase))
    vec = np.array([1.0 / math.sqrt(2.0), np.exp(1j * theta) / math.sqrt(2.0)], dtype=np.complex128)

    pauli = {
        "I": torch.eye(2, dtype=dtype, device=device),
        "X": torch.tensor([[0, 1], [1, 0]], dtype=dtype, device=device),
        "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=dtype, device=device),
        "Z": torch.tensor([[1, 0], [0, -1]], dtype=dtype, device=device),
    }

    layers = [[(k, torch.tensor(W, dtype=dtype, device=device)) for (k, W) in layer] for layer in layers_np]

    psis = []
    centers = []
    for axis, _ in runs:
        psi = product_mps(L, vec, dtype, storage_device)
        if axis != "I":
            psi[site] = _to(torch.einsum("ab,lbr->lar", pauli[axis], _to(psi[site], device)), storage_device)
        psis.append(psi)
        centers.append(0)

    tag = f"L{L}_m{args.phase_index}_chi{args.chi}"
    prof_path = args.out / f"profile_{tag}.csv"
    summ_path = args.out / f"summary_{tag}.csv"

    print(
        f"L={L}, dt={dt:g}, phase {args.phase_index}/{args.phases}={phase:.6f}, runs={','.join(a for a, _ in runs)}, "
        f"chi={args.chi}, cutoff={args.cutoff:g}, site={site}, {dtype}, {device}, storage={storage_device}, split={args.split}",
        file=sys.stderr,
        flush=True,
    )

    trunc_total = [0.0] * len(runs)
    ncycles = int(round(args.tmax / dt))
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with prof_path.open("w", newline="") as pf, summ_path.open("w", newline="") as sf:
        pf.write("L,dt,phase_index,phase,axis,chi_max,cycle,t,site,mx,my,R,S,bond_dim\n")
        sf.write("L,dt,phase_index,phase,axis,chi_max,cycle,t,max_bond,trunc_cycle,trunc_total,S_max,R_end_avg,seconds\n")

        for cycle in range(ncycles + 1):
            trunc_cycle = [0.0] * len(runs)
            if cycle > 0:
                for r, psi in enumerate(psis):
                    c = centers[r]
                    for layer in layers:
                        rightward = c <= L // 2
                        seq = layer if rightward else reversed(layer)
                        for k, G16 in seq:
                            c, e = apply_gate(psi, c, G16, k, rightward, args.chi, args.cutoff, args.split)
                            trunc_cycle[r] += e
                    centers[r] = c
                    trunc_total[r] += trunc_cycle[r]

            t = cycle * dt
            results = []
            for r, psi in enumerate(psis):
                c, mx, my, R, S = measure(psi, centers[r], pauli["X"], pauli["Y"], None, not args.no_entropy)
                centers[r] = c
                results.append((mx, my, R, S))

            for r, (axis, _) in enumerate(runs):
                mx, my, R, S = results[r]
                dims = [psi_j.shape[2] for psi_j in psis[r][:-1]]
                for j in range(L):
                    rj = f"{R[j]:.12e}" if not math.isnan(R[j]) else "NaN"
                    sj = f"{S[j]:.10f}" if not math.isnan(S[j]) else "NaN"
                    dj = dims[j] if j < L - 1 else 0
                    pf.write(
                        f"{L},{dt:g},{args.phase_index},{phase:.12f},{axis},{args.chi},{cycle},{t:.4f},{j},"
                        f"{mx[j]:.12e},{my[j]:.12e},{rj},{sj},{dj}\n"
                    )

            R_end_avg = max(
                sum(w * results[r][2][b] for r, (_, w) in enumerate(runs))
                for b in (0, L - 2)
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start

            for r, (axis, _) in enumerate(runs):
                max_b = max(psi_j.shape[2] for psi_j in psis[r][:-1])
                s_vals = results[r][3][:-1]
                s_max = float(np.nanmax(s_vals)) if not np.all(np.isnan(s_vals)) else float("nan")
                sf.write(
                    f"{L},{dt:g},{args.phase_index},{phase:.12f},{axis},{args.chi},{cycle},{t:.4f},"
                    f"{max_b},{trunc_cycle[r]:.6e},{trunc_total[r]:.6e},{s_max:.10f},{R_end_avg:.6e},{seconds:.2f}\n"
                )
            pf.flush()
            sf.flush()

            if cycle % 5 == 0:
                mb = "/".join(str(max(psi_j.shape[2] for psi_j in psi[:-1])) for psi in psis)
                tr = "/".join(f"{x:.1e}" for x in trunc_total)
                vram = f", vram={torch.cuda.max_memory_allocated()/1e9:.2f}GB, fb={EIGH_CPU_FALLBACKS}" if device.type == "cuda" else ""
                print(
                    f"cycle {cycle:2d} (t={t:4.2f}): max_bond={mb}, trunc={tr}, R_end={R_end_avg:.2e}, {seconds:.1f}s{vram}",
                    file=sys.stderr,
                    flush=True,
                )
            if args.offload_mps and device.type == "cuda":
                torch.cuda.empty_cache()

            if R_end_avg > args.border:
                print(f"stop: R_end_avg {R_end_avg:.3e} > {args.border:g} at t={t:.2f}", file=sys.stderr, flush=True)
                break

    print(f"done, {time.perf_counter() - start:.1f}s -> {prof_path}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()

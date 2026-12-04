"""CLIK (Westhoff, Moroder, Schollwöck, Paeckel, PRX 16, 041020 (2026)) in PyTorch: Lindbladian eigenvalues from
time-evolved states, with ρ stored as a dense 2^L × 2^L matrix (the 4^L × 4^L generator is never formed).

    dρ/dt = 𝓛ρ = −i[H, ρ] + γ Σ_j (σᶻ_j ρ σᶻ_j − ρ)        (model and conventions: CLAUDE.md)

The dissipator is diagonal in the z basis: (σᶻ_j ρ σᶻ_j)_ab = z_j(a) z_j(b) ρ_ab, so 𝓓ρ = D ∘ ρ with
D_ab = −2γ · popcount(a xor b). Algorithm as in julia/clik.jl (Alg. 1, 2 of the paper):
  ρ_p (physical, real time δt) and ρ_u (traceless, complex time δt e^{−iα}) are evolved together, normalized and
  stored after every step (--states B > 2: B − 2 more random physical states in real time, a block Krylov space);
  M_ij = ⟪ρ_i|ρ_j⟫, L_ij = ⟪ρ_i|𝓛ρ_j⟫ (Hilbert–Schmidt); the eigenvalues of 𝓛 projected on
  the span of the states with |z| ≤ T are those of X†LX, X†MX = 1 (Gram eigenvalues below eps dropped).
e^{𝓛 dz} is a Taylor series summed to round-off, in substeps with |dz| · (E_max − E_min + 2γL) ≤ 2 per substep.
--precision 32: states and evolution in complex64 (for the GPU). M_ij = ⟨ρ_i|ρ_j⟩ and L_ij = ⟨ρ_i|𝓛ρ_j⟩ are computed in
--gram-precision (default 64) from the stored states: in complex128 they are the exact Gram and Rayleigh matrices of
the stored (FP32) subspace, so Rayleigh–Ritz stays consistent; with --gram-precision 32, 𝓛ρ_j carries round-off
≈ 1e-7 ‖𝓛‖ ≈ 4e-6 (L = 6), far above the slow rates' resolution. Alg. 2 always runs in complex128 on the CPU.
Gram cutoff eps default 1e-12, or 1e-6 with --gram-precision 32.

Input:  data/hamiltonian_L<L>.csv (`cargo run --release --bin hamiltonian -- --L <L>`; random c, seed 1), looked up
        in data/ and then in the WSL checkout's data/.
Reference: the Rust ED lindblad_entanglement_L<L>_g<γ>.csv (eigenvalues and tower weights), from data/used_data/ or
        the WSL checkout's data/used_data/ (or --ref). Without one (L ≥ 8) the targets are the exact edge modes
        λ = 0 and −2nγ + ihn (|Φ_0⟩⟨Φ_n|, n = 1 … L; h = E(Φ_0) − E(Φ_1) from H).
Checks without a reference, for every Krylov eigenvalue with Re λ > --re-min at the largest T: the drift (distance
        to the closest Krylov eigenvalue of the previous nested T, (n_T − 1) T / n_T), and the Ritz residual
        ‖𝓛v − λv‖/‖v‖ (v assembled from the stored states, 𝓛v applied directly, in the working precision). The
        residual is pessimistic (𝓛 is non-normal): at L = 6 eigenvalues within 5e-7 of ED have residuals ≈ 3e-3.
Memory: the N states stay on the device (N · 4^L · 8 or 16 B); 𝓛ρ is recomputed in chunks for L_ij.
Output (<B> = _B<B> for --states B > 2, <P> = _f32 for --precision 32, plus _gram32 for --gram-precision 32):
        data/clik_torch/clik_torch_L<L>_g<γ>_<init><B>_T<T>_dt<dt><P>_eigs.csv    T, n_states, rank, re, im
        data/clik_torch/clik_torch_L<L>_g<γ>_<init><B>_T<T>_dt<dt><P>_errors.csv  T, n_states, rank, target, target_re,
            target_im, tower, error (distance of the target to the closest Krylov eigenvalue); targets = the
            distinct ED eigenvalues with Im λ ≥ 0 and Re λ > --re-min
        printed per T: targets within 1e-6 / 1e-8, and spurious slow Krylov eigenvalues (Re λ > --re-min, no ED
        eigenvalue within 1e-4; only with the ED reference)
        data/clik_torch/<tag>_ritz.csv  re, im, drift, residual: Krylov eigenvalues with Re λ > --re-min, largest T
        data/clik_torch/<tag>_gram.npz  z, M, L (with --save-gram 1), to redo Alg. 2 with another eps

Usage:
  python scripts/clik_torch.py [--L 6] [--gamma 0.01] [--T 400] [--dt 0.5] [--alpha 0.0005] [--init random|scar]
      [--terms 4] [--states 2] [--seed 1] [--eps 1e-12] [--n-T 10] [--re-min -0.04] [--device cpu|cuda] [--threads 8]
      [--precision 64|32] [--gram-precision 64|32] [--save-gram 0|1] [--ref path]
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
WSL_DATA = Path(r"\\wsl.localhost\Ubuntu\home\wccuirom\repos\open_exact_scars\data")
SUBSTEP_NORM = 2.0


def find(name, subdir):
    """First existing data/<subdir>/<name> in this checkout, then in the WSL one (None if neither)."""
    for root in (DATA, WSL_DATA):
        p = root / subdir / name
        if p.is_file():
            return p
    return None


def num(x):
    """γ, T, dt as the Rust binaries print an f64 (1.0 → 1, 0.01 → 0.01)."""
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def popcount(a):
    return np.array([bin(int(v)).count("1") for v in np.ravel(a)]).reshape(np.shape(a))


def read_hamiltonian(path):
    """(L, H) from the Pauli-string CSV (one of I, X, Y, Z per site 0 … L−1, coef). Site j = bit j, 0 = ↑."""
    lines = path.read_text().splitlines()[1:]
    L = len(lines[0].split(",")[0])
    b = np.arange(2**L)
    H = np.zeros((2**L, 2**L), dtype=complex)
    for line in lines:
        s, c = line.split(",")
        x = sum(1 << j for j, ch in enumerate(s) if ch in "XY")
        z = sum(1 << j for j, ch in enumerate(s) if ch in "YZ")
        # P|b⟩ = i^{#Y} (−1)^{popcount(b & z)} |b ^ x⟩
        H[b ^ x, b] += float(c) * 1j ** s.count("Y") * (1 - 2 * (popcount(b & z) % 2))
    return L, H


def dicke_states(L):
    """|Φ_n⟩ ∝ (S⁻_tot)ⁿ |↑…↑⟩: uniform superposition of the basis states with n down spins (bits set)."""
    pc = popcount(np.arange(2**L))
    out = []
    for n in range(L + 1):
        v = (pc == n).astype(complex)
        out.append(v / np.linalg.norm(v))
    return out


def product_rho(vecs):
    """⊗_j (1 + n_j·σ)/2 with site j = bit j (kron: last site most significant)."""
    rho = np.ones((1, 1), dtype=complex)
    for n in vecs:
        r = 0.5 * np.array([[1 + n[2], n[0] - 1j * n[1]], [n[0] + 1j * n[1], 1 - n[2]]])
        rho = np.kron(r, rho)
    return rho


def random_mixture(rng, L, K, scar):
    """Σ_k w_k ⊗_j (1 + n_kj·σ)/2 as in julia/clik.jl: random weights; n uniform in the Bloch ball, independent per
    site (random), or one unit vector for all sites (scar: spin coherent states, in the tower)."""
    w = rng.random(K)
    w /= w.sum()
    rho = 0
    for k in range(K):
        if scar:
            n = rng.normal(size=3)
            vecs = [n / np.linalg.norm(n)] * L
        else:
            vecs = []
            for _ in range(L):
                n = rng.normal(size=3)
                vecs.append(n * rng.random() ** (1 / 3) / np.linalg.norm(n))
        rho = rho + w[k] * product_rho(vecs)
    return rho


def run(args):
    dev = torch.device(args.device)
    torch.set_num_threads(args.threads)
    hpath = find(f"hamiltonian_L{args.L}.csv", "")
    if hpath is None:
        raise SystemExit(f"hamiltonian_L{args.L}.csv not found: `cargo run --release --bin hamiltonian -- --L {args.L}`")
    L, Hnp = read_hamiltonian(hpath)
    assert L == args.L
    E = np.linalg.eigvalsh(Hnp)
    herm = np.abs(Hnp - Hnp.conj().T).max()
    scar = max(np.linalg.norm(Hnp @ v - (v.conj() @ Hnp @ v) * v) for v in dicke_states(L))
    print(f"H from {hpath}: {2**L}×{2**L}, |H − H†| = {herm:.1e}, scar residual {scar:.1e}, "
          f"E in [{E[0]:.4f}, {E[-1]:.4f}]")

    d = 2**L
    a = np.arange(d)
    Dnp = -2 * args.gamma * popcount(a[:, None] ^ a[None, :])
    cdt = torch.complex64 if args.precision == 32 else torch.complex128
    tol = 1e-8 if args.precision == 32 else 1e-17       # Taylor series: stop when a term is below tol × the sum
    H = torch.tensor(Hnp, dtype=cdt, device=dev)
    D = torch.tensor(Dnp, dtype=cdt, device=dev)
    bound = (E[-1] - E[0]) + 2 * args.gamma * L          # ‖𝓛‖ ≤ ‖[H, ·]‖ + max |D|

    def gen(r):
        return -1j * (H @ r - r @ H) + D * r

    B = args.states
    dz_np = np.array([args.dt, args.dt * np.exp(-1j * args.alpha)] + [args.dt] * (B - 2), dtype=complex)
    dzs = torch.tensor(dz_np, dtype=cdt, device=dev)
    n_sub = max(1, math.ceil(args.dt * bound / SUBSTEP_NORM))
    hs = (dzs / n_sub).reshape(B, 1, 1)

    def step(r):
        """r (B, d, d) → e^{𝓛 dz_e} r[e] for every state: n_sub Taylor substeps summed to round-off."""
        for _ in range(n_sub):
            term, out, k = r, r.clone(), 1
            while True:
                term = gen(term) * (hs / k)
                out += term
                k += 1
                if k > 8 and torch.linalg.vector_norm(term) <= tol * torch.linalg.vector_norm(out):
                    break
            r = out
        return r

    rng = np.random.default_rng(args.seed)
    scar_init = args.init == "scar"
    rp = random_mixture(rng, L, args.terms, scar_init)
    ru = random_mixture(rng, L, args.terms, scar_init) - random_mixture(rng, L, args.terms, scar_init)
    print(f"initial traces: physical {np.trace(rp).real:.3e}, traceless {abs(np.trace(ru)):.1e}")
    more = [random_mixture(rng, L, args.terms, scar_init) for _ in range(B - 2)]
    r = torch.tensor(np.stack([rp, ru] + more), dtype=cdt, device=dev)
    r = r / torch.linalg.matrix_norm(r).reshape(B, 1, 1)

    n_steps = round(args.T / args.dt)
    N = B * (n_steps + 1)
    S = torch.empty((N, d * d), dtype=cdt, device=dev)
    z = np.zeros(N, dtype=complex)
    t0 = time.time()
    for n in range(n_steps + 1):
        if n > 0:
            r = step(r)
            r = r / torch.linalg.matrix_norm(r).reshape(B, 1, 1)
        S[B * n: B * n + B] = r.reshape(B, -1)
        z[B * n: B * n + B] = n * dz_np
        if n % max(1, n_steps // 10) == 0:
            tr = torch.diagonal(r, dim1=1, dim2=2).sum(-1).abs().cpu().numpy()
            print(f"t = {n * args.dt:7.1f}: {B * n + B} states, |tr ρ_p| = {tr[0]:.3f}, |tr ρ_u| = {tr[1]:.1e}, "
                  f"{time.time() - t0:.1f} s")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    print(f"evolution: {n_steps} steps × {n_sub} substeps, {time.time() - t0:.1f} s on {dev}, {cdt}")

    t1 = time.time()
    gdt = torch.complex64 if args.gram_precision == 32 else torch.complex128
    Hg, Dg = H.to(gdt), D.to(gdt)
    M = torch.empty((N, N), dtype=torch.complex128)
    Lm = torch.empty_like(M)
    chunk = max(1, 2**23 // (d * d))                      # columns: 𝓛ρ for 2^23 / 4^L states at a time (L = 10: 8)
    rows = max(1, 2**24 // (d * d))                       # rows converted to the Gram precision at a time (16)
    for c in range(0, N, chunk):
        Sc = S[c: c + chunk].to(gdt)
        Gc = (-1j * (Hg @ Sc.reshape(-1, d, d) - Sc.reshape(-1, d, d) @ Hg) + Dg * Sc.reshape(-1, d, d)).reshape(len(Sc), -1)
        A = torch.cat([Sc, Gc]).conj().T                  # (4^L, 2 · chunk)
        del Gc
        for a in range(0, N, rows):
            # M_ij = Σ conj(S_i) S_j = conj(S_i · conj(S_j)), L_ij likewise with 𝓛S_j
            blk = (S[a: a + rows].to(gdt) @ A).conj().cpu().to(torch.complex128)
            M[a: a + rows, c: c + len(Sc)] = blk[:, : len(Sc)]
            Lm[a: a + rows, c: c + len(Sc)] = blk[:, len(Sc):]
        del A, Sc
    print(f"M, L ({N}×{N}) in {gdt}: {time.time() - t1:.1f} s")
    h = float(np.real(dicke_states(L)[0].conj() @ Hnp @ dicke_states(L)[0]
                      - dicke_states(L)[1].conj() @ Hnp @ dicke_states(L)[1]))
    return z, M, Lm, S, gen, h


def krylov_eigs(M, Lm, eps, vectors=False):
    """Alg. 2: eigenvalues of 𝓛 on the span of the states with Gram matrix M (sorted by Re λ descending), the number
    of Gram eigenvalues kept, and with vectors=True the coefficients C (N × rank): Ritz vector k = Σ_i C_ik ρ_i."""
    dg = torch.sqrt(torch.diagonal(M).real)
    Mn = M / (dg[:, None] * dg[None, :])
    s, U = torch.linalg.eigh(Mn)
    keep = s > eps
    X = U[:, keep] / torch.sqrt(s[keep]).to(U.dtype) / dg[:, None].to(U.dtype)
    A = X.conj().T @ Lm @ X
    if not vectors:
        lam = torch.linalg.eigvals(A).numpy()
        return lam[np.lexsort((-lam.imag, -lam.real))], int(keep.sum())
    lam, Y = torch.linalg.eig(A)
    lam = lam.numpy()
    order = np.lexsort((-lam.imag, -lam.real))
    return lam[order], int(keep.sum()), (X @ Y)[:, order]


def residuals(S, gen, lam, C, d):
    """‖𝓛v − λv‖/‖v‖ of the Ritz vectors v_k = Σ_i C_ik ρ_i (columns of C), in the precision of S, on its device."""
    out = []
    for k in range(C.shape[1]):
        c = C[:, k].to(device=S.device, dtype=S.dtype)
        v = (c @ S).reshape(d, d)
        out.append(float(torch.linalg.matrix_norm(gen(v) - complex(lam[k]) * v) / torch.linalg.matrix_norm(v)))
    return np.array(out)


def reference(args):
    """(eigenvalues, tower weights) of the Rust ED, or None."""
    path = Path(args.ref) if args.ref else find(f"lindblad_entanglement_L{args.L}_g{num(args.gamma)}.csv", "used_data")
    if path is None or not path.is_file():
        print("no reference spectrum: errors not computed")
        return None
    import pandas as pd
    df = pd.read_csv(path)
    df = df[np.isclose(df["gamma"], args.gamma)]
    print(f"reference: {path} ({len(df)} eigenvalues)")
    return df["re"].to_numpy() + 1j * df["im"].to_numpy(), df["tower"].to_numpy()


def targets(lam, tower, re_min):
    """Distinct (1e-7) eigenvalues with Im λ ≥ 0 and Re λ > re_min, slowest first: list of (λ, tower weight)."""
    keep = (lam.imag > -1e-9) & (lam.real > re_min)
    lam, tower = lam[keep], tower[keep]
    order = np.lexsort((-lam.imag, -lam.real))
    out = []
    for x, w in zip(lam[order], tower[order]):
        if all(abs(x - y) > 1e-7 for y, _ in out):
            out.append((x, w))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--T", type=float, default=400.0)
    p.add_argument("--dt", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=5e-4)
    p.add_argument("--init", choices=("random", "scar"), default="random")
    p.add_argument("--terms", type=int, default=4)
    p.add_argument("--states", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--n-T", type=int, default=10)
    p.add_argument("--re-min", type=float, default=-0.04)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--precision", type=int, choices=(64, 32), default=64)
    p.add_argument("--gram-precision", type=int, choices=(64, 32), default=64)
    p.add_argument("--save-gram", type=int, choices=(0, 1), default=0)
    p.add_argument("--ref", default=None)
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default (cp1252) has no γ, λ, −
    if args.eps is None:
        args.eps = 1e-6 if args.gram_precision == 32 else 1e-12
    if args.precision == 64 and args.gram_precision == 32:
        raise SystemExit("--gram-precision 32 needs --precision 32")

    z, M, Lm, S, gen, h = run(args)
    ref = reference(args)
    if ref is not None:
        tg = targets(*ref, args.re_min)
    else:
        tg = [(complex(-2 * n * args.gamma, h * n), 1.0) for n in range(args.L + 1)]
        print(f"targets: the exact edge modes −2nγ + ihn, h = {h:.12f}")
    out = DATA / "clik_torch"
    out.mkdir(exist_ok=True)
    blk = f"_B{args.states}" if args.states > 2 else ""
    tag = (f"clik_torch_L{args.L}_g{num(args.gamma)}_{args.init}{blk}_T{num(args.T)}_dt{num(args.dt)}"
           f"{'_f32' if args.precision == 32 else ''}{'_gram32' if args.gram_precision == 32 else ''}")
    if args.save_gram:
        np.savez(out / f"{tag}_gram.npz", z=z, M=M.numpy(), L=Lm.numpy())
    eig_rows, err_rows, prev = [], [], None
    for k in range(1, args.n_T + 1):
        Tk = args.T * k / args.n_T
        n = int(np.sum(np.abs(z) <= Tk * (1 + 1e-12)))     # z is ordered by step
        t1 = time.time()
        last = k == args.n_T
        res = krylov_eigs(M[:n, :n], Lm[:n, :n], args.eps, vectors=last)
        lam, rank = res[0], res[1]
        eig_rows += [(Tk, n, rank, x.real, x.imag) for x in lam]
        line = f"T = {Tk:g}: {n} states, rank {rank}, {time.time() - t1:.1f} s"
        if tg:
            up = lam[lam.imag > -1e-6]
            errs = [np.min(np.abs(up - x)) for x, _ in tg]
            err_rows += [(Tk, n, rank, i, x.real, x.imag, w, e) for i, ((x, w), e) in enumerate(zip(tg, errs))]
            line += (f"; targets within 1e-6: {sum(e < 1e-6 for e in errs)}/{len(tg)},"
                     f" 1e-8: {sum(e < 1e-8 for e in errs)}/{len(tg)}")
            if ref is not None:
                slow = lam[lam.real > args.re_min]
                spurious = sum(np.min(np.abs(ref[0] - x)) > 1e-4 for x in slow)
                line += f"; spurious slow (Re λ > {args.re_min:g}): {spurious}/{len(slow)}"
        print(line, flush=True)
        if last:
            sel = lam.real > args.re_min
            t1 = time.time()
            rr = residuals(S[:n], gen, lam[sel], res[2][:, sel], 2**args.L)
            drift = np.array([np.min(np.abs(prev - x)) if prev is not None and len(prev) else np.inf
                              for x in lam[sel]])
            ritz = np.column_stack([lam[sel].real, lam[sel].imag, drift, rr])
            print(f"{sel.sum()} Krylov eigenvalues with Re λ > {args.re_min:g}: drift below 1e-8 "
                  f"{np.sum(drift < 1e-8)}, 1e-6 {np.sum(drift < 1e-6)}, 1e-4 {np.sum(drift < 1e-4)}; residual below "
                  f"1e-4 {np.sum(rr < 1e-4)}, 1e-2 {np.sum(rr < 1e-2)} ({time.time() - t1:.1f} s)")
        prev = lam
    np.savetxt(out / f"{tag}_eigs.csv", np.array(eig_rows), delimiter=",", header="T,n_states,rank,re,im",
               comments="", fmt=["%g", "%d", "%d", "%.15e", "%.15e"])
    if err_rows:
        np.savetxt(out / f"{tag}_errors.csv", np.array(err_rows), delimiter=",",
                   header="T,n_states,rank,target,target_re,target_im,tower,error", comments="",
                   fmt=["%g", "%d", "%d", "%d", "%.15e", "%.15e", "%.6f", "%.6e"])
        print("largest T, per target:")
        for (Tk, n, rank, i, xr, xi, w, e) in err_rows[-len(tg):]:
            print(f"  λ = {xr:+.6f} {xi:+.6f}i  tower {w:.2f}  error {e:.1e}")
    np.savetxt(out / f"{tag}_ritz.csv", ritz, delimiter=",", header="re,im,drift,residual", comments="",
               fmt=["%.15e", "%.15e", "%.6e", "%.6e"])
    print("slowest Krylov eigenvalues at the largest T (Im λ ≥ 0):")
    for xr, xi, dr, rres in ritz[ritz[:, 1] > -1e-6][:40]:
        line = f"  λ = {xr:+.6f} {xi:+.6f}i  drift {dr:.1e}  residual {rres:.1e}"
        if ref is not None:
            line += f"  (ED distance {np.min(np.abs(ref[0] - complex(xr, xi))):.1e})"
        print(line)
    print("->", out / f"{tag}_eigs.csv")


if __name__ == "__main__":
    main()

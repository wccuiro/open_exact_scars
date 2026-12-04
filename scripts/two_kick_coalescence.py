"""Exact L=20 two-kick coalescence test for the disordered Floquet scar circuit.

Verifies exact periodic-ring Floquet evolution against Rust `data/kjma_sweep/single_L20_dt0.1_n300_p8`,
then measures two-kick damage D_12(t) and singlet weight K_{R,12}(t) vs:
  1) Additive sum:     D_add  = D_1 + D_2
  2) Local KJMA union: D_kjma = sum_j [1 - (1 - d_1(j))(1 - d_2(j))]
  3) Global MF KJMA:   D_mf   = L * [1 - (1 - D_1/L)(1 - D_2/L)]
across spatial separations dx, time lags dt_lag, precession phases, and Pauli kick pairs.
"""
import argparse
import gzip
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# ---------- Exact RustRng + periodic Floquet gate builder (matches rust/src/floquet.rs) ----------
class RustRng:
    """Exact replica of xoshiro256++ Rng in rust/src/trajectory.rs."""
    def __init__(self, seed: int):
        M = 0xFFFFFFFFFFFFFFFF
        z = seed & M
        self.s = []
        for _ in range(4):
            z = (z + 0x9E3779B97F4A7C15) & M
            x = z
            x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
            self.s.append((x ^ (x >> 31)) & M)

    def next_u64(self) -> int:
        M = 0xFFFFFFFFFFFFFFFF
        s = self.s
        tmp = (s[0] + s[3]) & M
        rot = ((tmp << 23) | (tmp >> 41)) & M
        result = (rot + s[0]) & M
        t = (s[1] << 17) & M
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = ((s[3] << 45) | (s[3] >> 19)) & M
        return result

    def f64(self) -> float:
        return ((self.next_u64() >> 11) + 1.0) / float(1 << 53)


def layer_count(L: int) -> int:
    for d in range(4, L + 1):
        if L % d == 0:
            return d
    raise ValueError(L)


def build_periodic_floquet_gates(L: int, dt: float = 0.1, seed: int = 1, h_field: float = 1.0):
    """Exact replica of rust/src/floquet.rs `schedule` for periodic ring + Params::random_c(L, Rng::new(1000*seed + L))."""
    rng = RustRng(1000 * seed + L)
    c_bond = []
    for _ in range(L):
        c = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                val = 0.5 + rng.f64()
                if a == b:
                    c[a, b] = val
        c_bond.append(c)

    I2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    P = [sx, sy, sz]
    # Singlet projector on two qubits: basis |00>, |01>, |10>, |11>
    R2 = np.zeros((4, 4), dtype=np.complex128)
    R2[1, 1] = 0.5
    R2[2, 2] = 0.5
    R2[1, 2] = -0.5
    R2[2, 1] = -0.5

    # Rust qubit ordering in block_unitary: qubit q = sites[q], bit q of state b is qubit q!
    # So index b = b0 + 2*b1 + 4*b2 + 8*b3 => kron(q3, kron(q2, kron(q1, q0))).
    def op4(o0, o1, o2, o3):
        return np.kron(np.kron(np.kron(o3, o2), o1), o0)

    def op4_R_mid(o0, o3):
        # R acts on (q1, q2), bit1 + 2*bit2 => kron(o3, kron(R2, o0))
        # Check: in kron(A, B), B is fast (LSB). R2 is symmetric under swap(q1, q2), so kron(R2, o0) works!
        return np.kron(np.kron(o3, R2), o0)

    d_layers = layer_count(L)
    order = []
    for layer in range(d_layers, 0, -1):
        for k in range(layer - 1, L, d_layers):
            order.append(k)

    folded = [False] * L
    fold_list = [[False] * 4 for _ in order]
    for i in range(len(order) - 1, -1, -1):
        k = order[i]
        for q in range(4):
            s = (k + q) % L
            if not folded[s]:
                folded[s] = True
                fold_list[i][q] = True
    assert all(folded)

    gates = []
    for k, fold in zip(order, fold_list):
        sites = [(k + q) % L for q in range(4)]
        c = c_bond[(k + 1) % L]
        H = np.zeros((16, 16), dtype=np.complex128)
        # a = b = (1, 1, 1): sum_a (R_{1,2} s^a_3 + s^a_0 R_{1,2}) + sum_{a,b} c[a,b] s^b_0 R_{1,2} s^a_3
        for a in range(3):
            H += op4_R_mid(I2, P[a])
            H += op4_R_mid(P[a], I2)
            for b in range(3):
                if c[a, b] != 0.0:
                    H += c[a, b] * op4_R_mid(P[b], P[a])
        evals, evecs = np.linalg.eigh(H)
        U = (evecs * np.exp(-1j * dt * evals)) @ evecs.conj().T
        # Field on folded qubits: e^{-i (h/2) dt sum_{q folded} sz_q}
        phases = np.zeros(16, dtype=np.float64)
        for idx in range(16):
            fld = 0.0
            for q in range(4):
                if fold[q]:
                    fld += 1.0 if ((idx >> q) & 1) == 0 else -1.0
            phases[idx] = -0.5 * h_field * dt * fld
        W = np.exp(1j * phases)[:, None] * U
        gates.append((sites, W))
    return gates


# ---------- Fast batched PyTorch state-vector Floquet engine ----------
class BatchedFloquetSV:
    """Exact state-vector simulator for batched trajectories of shape (B, 2, 2, ..., 2).

    Bit convention: axis `L - 1 - s` corresponds to site `s`? No, even cleaner:
    axis `1 + s` (for s = 0..L-1) is site `s`!
    Then a 4-site gate W indexed by `b = b0 + 2*b1 + 4*b2 + 8*b3` reshaped to `(2,2,2,2, 2,2,2,2)`
    with axes `(b3', b2', b1', b0', b3, b2, b1, b0)` transposed to `(b0', b1', b2', b3', b0, b1, b2, b3)`
    acts directly on axes `(1+s0, 1+s1, 1+s2, 1+s3)`.
    """
    def __init__(self, L: int, gates, device: torch.device, dtype: torch.dtype):
        self.L = L
        self.device = device
        self.dtype = dtype
        self.gates_gpu = []
        # Group gates into contiguous-site and wrap-around, pre-transpose W to (16, 16) in (b0,b1,b2,b3) order!
        # Map idx_rust = b0 + 2*b1 + 4*b2 + 8*b3 -> idx_c = 8*b0 + 4*b1 + 2*b2 + b3
        perm16 = [((i & 1) << 3) | (((i >> 1) & 1) << 2) | (((i >> 2) & 1) << 1) | ((i >> 3) & 1) for i in range(16)]
        inv_perm16 = [0] * 16
        for i, p in enumerate(perm16):
            inv_perm16[p] = i
        for sites, W in gates:
            # W_c[p_out, p_in] = W[inv_perm16[p_out], inv_perm16[p_in]]
            W_c = W[np.ix_(inv_perm16, inv_perm16)]
            Wt = torch.tensor(W_c.T.copy(), device=device, dtype=dtype)  # row-vec multiply: v @ W^T
            # Precompute permutation for non-contiguous wrap-around sites
            is_contig = (sites[1] == sites[0] + 1 and sites[2] == sites[0] + 2 and sites[3] == sites[0] + 3)
            if is_contig:
                s0 = sites[0]
                left_dim = 1 << s0
                right_dim = 1 << (L - s0 - 4)
                self.gates_gpu.append((True, s0, left_dim, right_dim, Wt))
            else:
                # Move the 4 sites to the end, apply matmul, then inverse permute
                other = [s for s in range(L) if s not in sites]
                fwd = [0] + [1 + s for s in other] + [1 + s for s in sites]
                inv = [0] * (L + 1)
                for idx, ax in enumerate(fwd):
                    inv[ax] = idx
                self.gates_gpu.append((False, fwd, inv, None, Wt))

    def scar_state(self, phases: list[float]) -> torch.Tensor:
        """Build batch of product scar states |psi(phi)> = prod_j (e^{-i phi/2}|0> - e^{+i phi/2}|1>)/sqrt(2)."""
        B = len(phases)
        psi = torch.ones((B, 1), device=self.device, dtype=self.dtype)
        ph = torch.tensor(phases, device=self.device, dtype=torch.float64)
        c0 = torch.exp(-0.5j * ph) / math.sqrt(2.0)
        c1 = -torch.exp(0.5j * ph) / math.sqrt(2.0)
        vec = torch.stack([c0, c1], dim=1).to(self.dtype)  # (B, 2)
        for _ in range(self.L):
            psi = (psi.unsqueeze(2) * vec.unsqueeze(1)).reshape(B, -1)
        return psi  # (B, 2^L)

    def apply_kick(self, psi: torch.Tensor, batch_indices, sites, axes):
        """Apply single-site Pauli kick X/Y/Z in place to selected batch elements."""
        for b, site, ax in zip(batch_indices, sites, axes):
            if ax is None or ax == "I":
                continue
            left = 1 << site
            right = 1 << (self.L - site - 1)
            v = psi[b].view(left, 2, right)
            if ax == "Z":
                v[:, 1, :] = -v[:, 1, :]
            elif ax == "X":
                tmp = v[:, 0, :].clone()
                v[:, 0, :] = v[:, 1, :]
                v[:, 1, :] = tmp
            elif ax == "Y":
                tmp = v[:, 0, :].clone()
                v[:, 0, :] = -1j * v[:, 1, :]
                v[:, 1, :] = 1j * tmp
            else:
                raise ValueError(ax)

    def step(self, psi: torch.Tensor) -> torch.Tensor:
        """Apply one full Floquet step to psi of shape (B, 2^L)."""
        B = psi.shape[0]
        L = self.L
        for is_contig, a, b, c, Wt in self.gates_gpu:
            if is_contig:
                left_dim, right_dim = b, c
                if right_dim == 1:
                    psi = (psi.view(B * left_dim, 16) @ Wt).view(B, 1 << L)
                else:
                    # (B*left, 16, right) -> transpose -> (B*left, right, 16) @ Wt -> transpose back
                    v = psi.view(B * left_dim, 16, right_dim).transpose(1, 2).contiguous()
                    v = (v.view(-1, 16) @ Wt).view(B * left_dim, right_dim, 16).transpose(1, 2).contiguous()
                    psi = v.view(B, 1 << L)
            else:
                fwd, inv = a, b
                v = psi.view((B,) + (2,) * L).permute(fwd).contiguous()
                v = (v.view(-1, 16) @ Wt).view((B,) + (2,) * L).permute(inv).contiguous()
                psi = v.view(B, 1 << L)
        return psi

    def measure_profiles(self, psi: torch.Tensor):
        """Return mx (B, L), my (B, L), R (B, L) on periodic ring bonds (j, (j+1)%L)."""
        B = psi.shape[0]
        L = self.L
        mx = torch.empty((B, L), device=self.device, dtype=torch.float64)
        my = torch.empty((B, L), device=self.device, dtype=torch.float64)
        R = torch.empty((B, L), device=self.device, dtype=torch.float64)
        for s in range(L):
            left = 1 << s
            right = 1 << (L - s - 1)
            v = psi.view(B, left, 2, right)
            # <0|psi><psi|1> = sum conj(v0) * v1
            ov = (v[:, :, 0, :].conj() * v[:, :, 1, :]).sum(dim=(1, 2))
            mx[:, s] = 2.0 * ov.real.to(torch.float64)
            my[:, s] = 2.0 * ov.imag.to(torch.float64)
        for s in range(L - 1):
            left = 1 << s
            right = 1 << (L - s - 2)
            v = psi.view(B, left, 4, right)
            # |01> = idx 1, |10> = idx 2; singlet amp = (v[:, :, 1, :] - v[:, :, 2, :]) / sqrt(2)
            diff = v[:, :, 1, :] - v[:, :, 2, :]
            R[:, s] = 0.5 * (diff.real.to(torch.float64) ** 2 + diff.imag.to(torch.float64) ** 2).sum(dim=(1, 2))
        # Wrap bond (L-1, 0): qubit 0 is bit 0 (first axis), qubit L-1 is last axis
        v = psi.view(B, 2, 1 << (L - 2), 2)
        diff = v[:, 0, :, 1] - v[:, 1, :, 0]
        R[:, L - 1] = 0.5 * (diff.real.to(torch.float64) ** 2 + diff.imag.to(torch.float64) ** 2).sum(dim=1)
        return mx.cpu().numpy(), my.cpu().numpy(), R.cpu().numpy()


def verify_against_rust(sim: BatchedFloquetSV, tol: float = 1e-11):
    ref_path = Path(r"C:\Users\wey09\Documents\repos\open_exact_scars\data\kjma_sweep\single_L20_dt0.1_n300_p8\seed_3.csv.gz")
    df = pd.read_csv(ref_path)
    psi = sim.scar_state([0.0])
    sim.apply_kick(psi, [0], [0], ["Z"])
    max_err_m = 0.0
    max_err_r = 0.0
    t0 = time.perf_counter()
    for cyc in range(51):
        if cyc in (0, 10, 25, 50):
            mx, my, R = sim.measure_profiles(psi)
            row = df[df.cycle == cyc].iloc[0]
            em = max(abs(mx[0].mean() - row.mx), abs(my[0].mean() - row.my))
            r_ref = np.array([row[f"r{j}"] for j in range(20)])
            er = np.max(np.abs(R[0] - r_ref))
            max_err_m = max(max_err_m, em)
            max_err_r = max(max_err_r, er)
        if cyc < 50:
            psi = sim.step(psi)
    dt_s = time.perf_counter() - t0
    print(f"[VERIFY {sim.dtype} vs Rust L=20 seed_3] max|dm|={max_err_m:.2e}, max|dR|={max_err_r:.2e} ({dt_s:.2f}s for 50 cycles)", flush=True)
    assert max_err_m < tol and max_err_r < tol, "Mismatch vs Rust!"


def run_experiment():
    L = 20
    dt = 0.1
    cycles = 80  # t up to 8.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gates = build_periodic_floquet_gates(L, dt=dt, seed=1, h_field=1.0)
    # Machine-precision check in complex128, then fast complex64 sweep (checked to <1e-5)
    verify_against_rust(BatchedFloquetSV(L, gates, device, torch.complex128), tol=1e-11)
    dtype = torch.complex64
    sim = BatchedFloquetSV(L, gates, device, dtype)
    verify_against_rust(sim, tol=1e-5)
    print(f"Running L={L} exact two-kick coalescence on {device} ({dtype})", flush=True)

    out_dir = Path(r"C:\Users\wey09\Documents\repos\open_exact_scars\data\two_kick_coalescence")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- PART A: Z-Z kicks across dx, lag, 4 phases (m=0,2,4,6), 2 base sites (x1=0, 5) ----------
    # First run ALL single-kick baselines for (site in 0..L-1, m in {0,2,4,6}, lag in {0, 10, 20, 40})
    # Notice: a single kick at (x2, lag) at phase phi_m is equivalent to starting at phi_m + lag*dt, kicking at t=0,
    # and evolving for (t - lag)! Even cleaner & exact: just start at phi_m, wait `lag` cycles (exact scar orbit),
    # kick at cycle `lag`, and record profiles for all cycles 0..80!
    phases_even = [0, 2, 4, 6]
    dxs = [0, 1, 2, 3, 4, 6, 8, 10]
    lags = [0, 10, 20, 40]  # dt_lag = 0.0, 1.0, 2.0, 4.0
    base_sites = [0]

    single_needed = set()
    two_specs = []
    for x1 in base_sites:
        for m in phases_even:
            single_needed.add((m, x1, 0, "Z"))
            for dx in dxs:
                x2 = (x1 + dx) % L
                for lag in lags:
                    single_needed.add((m, x2, lag, "Z"))
                    two_specs.append(("ZZ", x1, x2, dx, lag, m, "Z", "Z"))

    # ---------- PART B: Full depolarizing (alpha, beta) in {X,Y,Z}^2 at x1=0, m=1 (phi=pi/4, all 3 axes distinct) ----------
    dep_dxs = [0, 1, 2, 4, 6, 10]
    dep_lags = [0, 20]
    for m in (1,):
        for ax1 in ("X", "Y", "Z"):
            single_needed.add((m, 0, 0, ax1))
            for dx in dep_dxs:
                x2 = dx % L
                for lag in dep_lags:
                    for ax2 in ("X", "Y", "Z"):
                        single_needed.add((m, x2, lag, ax2))
                        two_specs.append(("dep", 0, x2, dx, lag, m, ax1, ax2))

    single_list = sorted(single_needed)
    print(f"Total unique single-kick baselines: {len(single_list)}, total two-kick runs: {len(two_specs)}", flush=True)

    meas_cycles = list(range(0, cycles + 1, 2))
    meas_idx = {c: idx for idx, c in enumerate(meas_cycles)}

    def run_batch_kicks(specs_kicks, batch_size=16):
        """specs_kicks: list of (m, [(cyc, site, ax), ...]) -> dict idx -> (d_prof, R_prof) of shape (len(meas_cycles), L)."""
        results = {}
        t_start = time.perf_counter()
        n_tot = len(specs_kicks)
        for i0 in range(0, n_tot, batch_size):
            chunk = specs_kicks[i0:i0 + batch_size]
            B = len(chunk)
            ph_list = [2.0 * math.pi * sp[0] / 8.0 for sp in chunk]
            psi = sim.scar_state(ph_list)
            d_arr = np.empty((B, len(meas_cycles), L), dtype=np.float64)
            r_arr = np.empty((B, len(meas_cycles), L), dtype=np.float64)
            kicks_by_cyc = {}
            for bi, (_, klist) in enumerate(chunk):
                for kcyc, ksite, kax in klist:
                    kicks_by_cyc.setdefault(kcyc, []).append((bi, ksite, kax))
            for cyc in range(cycles + 1):
                if cyc in kicks_by_cyc:
                    bis, ks, kaxs = zip(*kicks_by_cyc[cyc])
                    sim.apply_kick(psi, bis, ks, kaxs)
                mi = meas_idx.get(cyc)
                if mi is not None:
                    mx, my, R = sim.measure_profiles(psi)
                    t_val = cyc * dt
                    ang = np.array(ph_list)[:, None] + t_val
                    d_arr[:, mi, :] = 1.0 + mx * np.cos(ang) + my * np.sin(ang)
                    r_arr[:, mi, :] = 4.0 * R  # normalized to 1 in thermal bulk
                if cyc < cycles:
                    psi = sim.step(psi)
            for bi in range(B):
                results[i0 + bi] = (d_arr[bi], r_arr[bi])
            if (i0 // batch_size) % 4 == 0 or i0 + B == n_tot:
                print(f"  completed {i0 + B}/{n_tot} ({time.perf_counter() - t_start:.1f}s)", flush=True)
        return results

    print("Running single-kick baselines...", flush=True)
    s_kicks = [(m, [(lag, site, ax)]) for (m, site, lag, ax) in single_list]
    s_res_raw = run_batch_kicks(s_kicks, batch_size=16)
    s_map = {key: s_res_raw[i] for i, key in enumerate(single_list)}

    print("Running two-kick trajectories...", flush=True)
    t_kicks = [(m, [(0, x1, ax1), (lag, x2, ax2)]) for (_, x1, x2, _, lag, m, ax1, ax2) in two_specs]
    t_res_raw = run_batch_kicks(t_kicks, batch_size=16)

    rows = []
    for i, (suite, x1, x2, dx, lag, m, ax1, ax2) in enumerate(two_specs):
        d12, r12 = t_res_raw[i]
        d1, r1 = s_map[(m, x1, 0, ax1)]
        d2, r2 = s_map[(m, x2, lag, ax2)]
        d_kjma = d1 + d2 - d1 * d2
        r_kjma = r1 + r2 - r1 * r2

        D12 = d12.sum(axis=1)
        D1 = d1.sum(axis=1)
        D2 = d2.sum(axis=1)
        D_add = D1 + D2
        D_kjma = d_kjma.sum(axis=1)
        D_mf = L * (1.0 - (1.0 - D1 / L) * (1.0 - D2 / L))
        O_d = (d1 * d2).sum(axis=1)

        R12 = r12.sum(axis=1)
        R1 = r1.sum(axis=1)
        R2 = r2.sum(axis=1)
        R_add = R1 + R2
        R_kjma = r_kjma.sum(axis=1)
        R_mf = L * (1.0 - (1.0 - R1 / L) * (1.0 - R2 / L))
        O_r = (r1 * r2).sum(axis=1)

        for mi, cyc in enumerate(meas_cycles):
            if cyc < lag:
                continue
            rows.append({
                "suite": suite, "x1": x1, "x2": x2, "dx": dx, "lag_t": round(lag * dt, 2),
                "m": m, "ax1": ax1, "ax2": ax2, "t": round(cyc * dt, 2),
                "D1": D1[mi], "D2": D2[mi], "D12": D12[mi], "D_add": D_add[mi],
                "D_kjma": D_kjma[mi], "D_mf": D_mf[mi], "O_d": O_d[mi],
                "R1": R1[mi], "R2": R2[mi], "R12": R12[mi], "R_add": R_add[mi],
                "R_kjma": R_kjma[mi], "R_mf": R_mf[mi], "O_r": O_r[mi],
            })

    out_df = pd.DataFrame(rows)
    out_csv = out_dir / "two_kick_L20_coalescence.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {len(out_df)} rows -> {out_csv}")


if __name__ == "__main__":
    run_experiment()

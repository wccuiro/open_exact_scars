"""Selected Liouvillian modes at finite γ for larger L: sparse 𝓛 on a Pauli-weight-cut basis, shift-invert eigensolver.

xyz noise (jumps √γ σ^α_j, every Pauli factor damped at 4γ). Basis: Pauli strings with weight |P| ≤ w_max (w_max ≥ L is
the exact 𝓛); strings outside are dropped (infinite damping), so the Hamiltonian part stays antisymmetric, Re λ ≤ 0 and
Re λ = −4γ⟨w⟩ hold in the cut space too. For each (L, w_max, γ): the k eigenvalues nearest a real shift σ, right and
left vectors, c_k = ⟨l_k|ρ₀⟩/⟨l_k|r_k⟩, singlet = L/4 + m Re[c_k Tr(R_k Σ_j R_{j,j+1})] (m = 2 for a complex pair): the
rule of plot_scripts/fit_min_singlet_mode.py (minimum for |−⟩^⊗L, maximum for z-Néel, steady state excluded) applied to
the computed modes. σ follows the selected mode from large to small γ (continuation).

Eigensolver: one dense LU of 𝓛 − σ per (γ, init) (a sparse LU of this 𝓛 fills in almost completely), then a restarted
block shift-invert Krylov method (krylov_eigs: `--blocks` blocks of ≈ k vectors per cycle, Rayleigh–Ritz on (𝓛 − σ)⁻¹,
restart from the wanted Ritz vectors), so every solve is a BLAS-3 triangular solve with ≈ k right-hand sides.
Converged when the k Ritz pairs nearest σ have ‖𝓛v − λv‖ ≤ tol · max(1, |λ|) ‖v‖ (residual against the sparse 𝓛,
independent of the LU). Left vectors: the same with 𝓛ᵀ (k + 20 pairs). Memory ≈ 8 n² bytes (the LU, in place) plus
≈ 2 · blocks · 2k vectors of n doubles.

Usage: python scripts/finite_gamma_modes.py L w_max [--k 80] [--gammas 10,5,...] [--ham DIR] [--out DIR]
       [--max-dim N] [--tol 1e-6] [--max-cycles 20] [--blocks 4]
Output: <out>/modes_L<L>_w<w_max>.csv (default data/finite_gamma), rewritten after every (γ, init); a rerun skips the
(γ, init) already in it and continues σ from the last one (restart after a cut job). Columns: L, w_max, dim, gamma,
init, re, im, singlet, mean_w (from the eigenvector: Σ_Q |Q| |v_Q|² / Σ|v_Q|², equals −Re λ/4γ for a converged
eigenvector), rank (modes with larger Re λ among those found), n_found, sigma, seconds, solves (right + left solved columns), residual (largest relative residual of
both eigensolves; above tol = not converged, a WARNING in the log), p0 … pL (Pauli-weight
shape of the mode's part of ρ₀).
Runs on Python ≥ 3.6 with numpy ≥ 1.17, scipy, pandas (Leonardo's system python3 3.6 with pip's numpy 1.19 is enough).
"""
import argparse
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
GAMMAS = [10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
MAX_DENSE = 22000   # default dense limit for the laptop: 8 n² bytes (3.9 GB at n = 22000); --max-dim on a cluster


def pauli_masks(string):
    x = z = 0
    for j, ch in enumerate(string):
        if ch in "XY":
            x |= 1 << j
        if ch in "ZY":
            z |= 1 << j
    return x, z


_BYTE_BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def popcount(a):
    """Number of set bits of each (non-negative) entry; byte table, so it runs on any numpy (no np.bitwise_count)."""
    a = np.asarray(a, dtype=np.int64)
    count = np.zeros(a.shape, dtype=np.int64)
    while a.any():
        count += _BYTE_BITS[a & 255]
        a = a >> 8
    return count


def dimension(L, w_max):
    """Σ_{k ≤ w_max} C(L, k) 3^k (no math.comb: Python 3.6 has none)."""
    n, c = 0, 1
    for k in range(min(w_max, L) + 1):
        n += c * 3**k
        c = c * (L - k) // (k + 1)
    return n


def basis_codes(L, w_max):
    """Sorted codes x | z << L of every Pauli string with weight ≤ w_max (no 4^L arrays)."""
    parts = [np.zeros(1, dtype=np.int64)]
    for k in range(1, min(w_max, L) + 1):
        sites = np.array(list(combinations(range(L), k)), dtype=np.int64)          # (C, k)
        letters = np.array(list(product((1, 2, 3), repeat=k)), dtype=np.int64)     # (3^k, k): 1 X, 2 Y, 3 Z
        sbit = (1 << sites)[:, None, :]                                            # (C, 1, k)
        x = (sbit * (letters <= 2)[None]).sum(-1)                                  # X, Y carry x
        z = (sbit * (letters >= 2)[None]).sum(-1)                                  # Y, Z carry z
        parts.append((x | (z << L)).ravel())
    codes = np.sort(np.concatenate(parts))
    assert len(codes) == dimension(L, w_max) and np.all(np.diff(codes) > 0)
    return codes


def lookup(basis, codes):
    """Index of each code in the sorted basis, −1 where it is not in it."""
    pos = np.searchsorted(basis, codes)
    pos[pos == len(basis)] = 0
    return np.where(basis[pos] == codes, pos, -1)


def build(L, w_max, ham_dir):
    """Basis (sorted codes), x and z masks, weights, Hamiltonian part M (CSR, dr/dt = M r)."""
    basis = basis_codes(L, w_max)
    mask = (1 << L) - 1
    qx, qz = basis & mask, basis >> L
    weight = popcount(qx | qz)
    rows, cols, vals = [], [], []
    ham = pd.read_csv(ham_dir / f"hamiltonian_L{L}.csv")
    n_q = popcount(qx & qz)
    for string, h in zip(ham.string, ham.coef):
        px, pz = pauli_masks(string)
        anti = np.nonzero(popcount((px & qz) ^ (pz & qx)) & 1)[0]
        rx, rz = qx[anti] ^ px, qz[anti] ^ pz
        tgt = lookup(basis, rx | (rz << L))
        keep = tgt >= 0
        src, rx, rz, tgt = anti[keep], rx[keep], rz[keep], tgt[keep]
        # P Q = i^f σ_R, f = |px&pz| + |qx&qz| − |rx&rz| + 2|pz&qx| (Hermitian Paulis i^{|x&z|} X^x Z^z)
        f = (bin(px & pz).count("1") + n_q[src] - popcount(rx & rz) + 2 * popcount(pz & qx[src])) % 4
        # −i[P, Q] = −2i P Q = −2 i^{f+1} σ_R, f odd
        rows.append(tgt)
        cols.append(src)
        vals.append(-2.0 * h * np.where((f + 1) % 4 == 0, 1.0, -1.0))
    n = len(basis)
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return basis, qx, qz, weight, M


def orth(W, drop=1e-10, scale=None):
    """Orthonormal basis of the columns of W (pivoted QR); columns with |R_ii| ≤ drop · scale are dropped. scale: the
    largest column norm before W was projected (after a projection that leaves only round-off, a threshold relative to
    the largest |R_ii| would keep that round-off); default the largest |R_ii|."""
    Q, R, _ = la.qr(W, mode="economic", pivoting=True)
    d = abs(np.diag(R))
    if not len(d):
        return Q[:, :0]
    ref = d[0] if scale is None else scale
    return Q[:, : int(np.sum(d > drop * ref))] if ref > 0 else Q[:, :0]


def krylov_eigs(A, lu, s, k, trans, tol, max_cycles, blocks, seed):
    """k eigenpairs of A (A = 𝓛, or 𝓛ᵀ with trans = 1) nearest the real shift s: restarted block shift-invert Krylov.

    One cycle: Krylov space of `blocks` blocks of S = (op − s)⁻¹ from the start block X, block Gram–Schmidt (two passes);
    the products S Q of every block are kept, so Hs = Qᵀ S Q is exact; λ = s + 1/μ for the eigenvalues μ of Hs of
    largest modulus. Converged when the k pairs have ‖op v − λ v‖ ≤ tol · max(1, |λ|) · ‖v‖ (against the sparse op).
    Restart: X = orthonormal basis of the real and imaginary parts of the k + buffer Ritz vectors nearest s (the buffer,
    max(20, k/2), keeps the k-th boundary from cutting through clusters). Returns λ, V, number of solved columns and the
    largest relative residual; after max_cycles without convergence it warns and returns the last Ritz pairs.
    """
    n = A.shape[0]
    op = A.T if trans else A
    keep = k + max(20, k // 2)
    X = orth(np.random.default_rng(seed).standard_normal((n, keep)))
    n_solved = 0
    for cycle in range(1, max_cycles + 1):
        Qs, SQs = [X], []
        for j in range(blocks):
            W = la.lu_solve(lu, Qs[-1], trans=trans, check_finite=False)
            n_solved += W.shape[1]
            SQs.append(W)
            if j == blocks - 1:
                break
            scale = np.linalg.norm(W, axis=0).max()
            W = W.copy()
            for _ in range(2):
                for Q in Qs:
                    W -= Q @ (Q.T @ W)
            W = orth(W, scale=scale)
            if W.shape[1] == 0:
                break
            Qs.append(W)
        Qa = np.hstack(Qs)
        SQa = np.hstack(SQs)
        mu, Y = la.eig(Qa.T @ SQa)
        order = np.argsort(-abs(mu))[:keep]
        lam, V = s + 1.0 / mu[order], Qa @ Y[:, order]
        res = np.linalg.norm(op @ V[:, :k] - V[:, :k] * lam[:k], axis=0) / np.linalg.norm(V[:, :k], axis=0)
        rel = (res / np.maximum(1.0, abs(lam[:k]))).max()
        if rel <= tol:
            return lam[:k], V[:, :k], n_solved, rel
        X = orth(np.hstack([V.real, V.imag]))
    print(f"  WARNING: no convergence in {max_cycles} cycles (trans = {trans}): max relative residual {rel:.1e}",
          flush=True)
    return lam[:k], V[:, :k], n_solved, rel


def solve(L, w_max, k, gammas, ham_dir, out, max_dim, tol, max_cycles, blocks):
    t0 = time.time()
    n = dimension(L, w_max)
    assert n <= max_dim, f"dimension {n} > {max_dim} (--max-dim): too large for the dense LU on this machine"
    basis, qx, qz, weight, M = build(L, w_max, ham_dir)
    asym = abs(M + M.T).max()
    print(f"L = {L}, w_max = {w_max}: dim {n}, nnz {M.nnz}, |M + Mᵀ| = {asym:.1e}, built in {time.time() - t0:.1f} s",
          flush=True)
    # initial states and the singlet-sum strings (raw coordinates r_Q = Tr(ρ₀ Q))
    rho = {"minus-x": np.where(qz == 0, (-1.0) ** weight, 0.0)}
    if L % 2 == 0:
        odd = sum(1 << j for j in range(1, L, 2))
        rho["neel"] = np.where(qx == 0, (-1.0) ** popcount(qz & odd), 0.0)
    bond = []
    for j in range(L):
        pair = (1 << j) | (1 << ((j + 1) % L))
        for x, z in ((pair, 0), (pair, pair), (0, pair)):
            bond.append(x | (z << L))
    bond_idx = lookup(basis, np.array(bond, dtype=np.int64))
    bond_idx = bond_idx[bond_idx >= 0]            # all present for w_max ≥ 2
    # restart: keep the finished (γ, init), continue σ from the last finished γ of each init
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {(r["gamma"], r["init"]) for r in rows}
    sigma = {init: None for init in rho}
    for g in gammas:
        for init, r0 in rho.items():
            if (g, init) in done:
                last = [r for r in rows if r["init"] == init and r["gamma"] == g][0]
                sigma[init] = last["re"] / g
                print(f"  γ = {g}: {init}: in {out.name}, skipped", flush=True)
                continue
            s = sigma[init] * g if sigma[init] is not None else -8.0 * g
            # keep σ off an exact eigenvalue (L = 4: −8γ is one, and the continuation returns to it at every γ): there
            # 𝓛 − σ is singular to round-off and the solves lose every other direction
            s += 1e-6 * max(1.0, abs(s))
            t1 = time.time()
            A = (M + sp.diags(-4.0 * g * weight)).tocsr()
            dense = A.toarray(order="F")
            dense.flat[:: n + 1] -= s
            lu = la.lu_factor(dense, overwrite_a=True, check_finite=False)
            del dense
            t_lu = time.time() - t1
            lam, V, it_r, res_r = krylov_eigs(A, lu, s, k, 0, tol, max_cycles, blocks, seed=1)
            lamL, U, it_l, res_l = krylov_eigs(A, lu, s, k + 20, 1, tol, max_cycles, blocks, seed=2)
            del lu
            best = None
            found = []
            for i, l in enumerate(lam):
                if l.imag < -1e-10 or abs(l) < 1e-9 * max(1.0, g):
                    continue
                j = np.argmin(abs(lamL - l))
                if abs(lamL[j] - l) > 1e-7 * max(1.0, abs(l)):
                    continue
                v, u = V[:, i], U[:, j]
                c = (u @ r0) / (u @ v)
                tr = -0.25 * v[bond_idx].sum()
                m = 2.0 if l.imag > 1e-10 else 1.0
                singlet = L / 4 + m * (c * tr).real
                found.append(l)
                key = -singlet if init == "minus-x" else singlet
                if best is None or key > best[0]:
                    best = (key, l, singlet, v, c, m)
            _, l, singlet, v, c, m = best
            a2 = abs(v) ** 2
            mean_w = (weight * a2).sum() / a2.sum()
            xk = m * (c * v).real if m == 2 else (c * v).real
            hist = np.bincount(weight, weights=xk**2, minlength=L + 1)
            hist = hist / hist.sum()
            rank = int(sum(f.real > l.real + 1e-12 for f in found))
            sec = time.time() - t1
            rows.append(dict(L=L, w_max=w_max, dim=n, gamma=g, init=init, re=l.real, im=l.imag, singlet=singlet,
                             mean_w=mean_w, rank=rank, n_found=len(found), sigma=s, seconds=sec, solves=it_r + it_l, residual=max(res_r, res_l),
                             **{f"p{w}": hist[w] for w in range(L + 1)}))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"  γ = {g}: {init}: Re λ/γ = {l.real / g:.4f}, Im λ = {l.imag:.2e}, singlet = {singlet:.4f}, "
                  f"<w> = {mean_w:.4f} (−Re λ/4γ = {-l.real / (4 * g):.4f}), rank {rank}/{len(found)}, σ/γ = {s / g:.2f}, "
                  f"LU {t_lu:.1f} s, solved columns {it_r} + {it_l}, {sec:.1f} s", flush=True)
            sigma[init] = l.real / g          # continuation: the next σ at the same Re λ/γ
    print(f"wrote {out} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("L", type=int)
    ap.add_argument("w_max", type=int)
    ap.add_argument("--k", type=int, default=80)
    ap.add_argument("--gammas", default=",".join(map(str, GAMMAS)))
    ap.add_argument("--ham", default=str(REPO / "data" / "finite_gamma" / "ham"))
    ap.add_argument("--out", default=str(REPO / "data" / "finite_gamma"))
    ap.add_argument("--max-dim", type=int, default=MAX_DENSE)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--max-cycles", type=int, default=20)
    ap.add_argument("--blocks", type=int, default=4)
    a = ap.parse_args()
    gammas = [float(g) for g in a.gammas.split(",")]
    w = min(a.w_max, a.L)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    solve(a.L, w, a.k, gammas, Path(a.ham), out_dir / f"modes_L{a.L}_w{w}.csv", a.max_dim, a.tol, a.max_cycles, a.blocks)


if __name__ == "__main__":
    main()

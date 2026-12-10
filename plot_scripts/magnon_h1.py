"""Analysis of the projected h = 1, λ = 0 magnon runs (binary `magnon_h1`), data/magnon_h1/.

Reads (all written by `magnon_h1 floquet|evolve`): g_uniform.csv, UF_*.npy, Havg_*.npy, H0_*.npy, mh1_N{1,2}_{runs,bonds}.csv;
read-only comparisons: data/single_kick_mps/{torch_f32/profile_L48_m0_chi2048.csv, profile_L48_m<m>_chi128.csv} (axis Z),
data/flip_production/fp_{A,B}_runs.csv, data/quasiparticle/qp_reference_velocities.csv.

Writes to data/magnon_h1/:
  mh1_g_summary.csv            g(θ) of the uniform N = 1 sector: analytic check, ḡ, max|g|, ⟨|g|⟩
  mh1_N1_floquet_uniform.csv   ε_F(k) numerical and analytic, v_F
  mh1_N1_analytic_check.csv    uniform N = 1 runs against n_r = J_r(G)², G = ∫ g
  mh1_N1_localization.csv      random N = 1: PR/L of U_F, H̄ and the static h = 0 H(φ_m) eigenvectors, per L
  mh1_N1_lyapunov.csv          static h = 0 localization length ξ(E) from transfer matrices (L = 2e5, same c distribution)
  mh1_N2_floquet_uniform.csv   uniform N = 2 per K: quasi-energies, P(d ≤ 2), ⟨d⟩, distance to the free continuum
  mh1_N2_bound_branch.csv      bound branch per K (L = 48), unwrapped ε, group velocity
  mh1_N2_random.csv            random N = 2: PR, ⟨d⟩ of the U_F eigenvectors
  mh1_fronts.csv               front speeds (envelope and arrival-time estimators) for every source, phase, field, θ, window
  mh1_phase_spread.csv         per phase at t = 3, 6: front position (R = 0.01), σ, ΣR, for every source
  mh1_sumR.csv                 ΣR(t) phase averages of every source
  figures mh1_dispersion.png, mh1_localization.png, mh1_fronts.png, mh1_phases.png, mh1_sumR.png
Usage: python plot_scripts/magnon_h1.py [data_dir]   (default <repo>/data)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import jv

REPO = Path(__file__).resolve().parents[1]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data"
OUT = DATA / "magnon_h1"
MPS = DATA / "single_kick_mps"
L = 48
TWO_PI = 2 * np.pi
THR_R = (0.01, 0.02, 0.04, 0.06)
THR_N = (0.01, 0.02, 0.05)
WINDOWS = ((1.5, 3.0), (2.0, 6.0))


def write(df: pd.DataFrame, name: str):
    df.to_csv(OUT / name, index=False, float_format="%.6g")


# ---------------------------------------------------------------------------------------------------------------
# fronts


def bond_pos(l: int, kick: float) -> np.ndarray:
    """Signed ring distance of bond (j, j+1) (centre j + 1/2) from the kicked site."""
    return (np.arange(l) + 0.5 - kick + l / 2) % l - l / 2


def site_pos(l: int, kick: float) -> np.ndarray:
    return (np.arange(l) - kick + l / 2) % l - l / 2


def envelope_front(field: np.ndarray, pos: np.ndarray, th: float) -> np.ndarray:
    """(times, 2): outermost |pos| on each side with field ≥ th, linearly interpolated to the next column outward."""
    out = np.full((field.shape[0], 2), np.nan)
    order = {+1: np.argsort(pos), -1: np.argsort(-pos)}
    for side, sgn in enumerate((1, -1)):
        idx = [i for i in order[sgn] if np.sign(pos[i]) == sgn or pos[i] == 0]
        for it, row in enumerate(field):
            above = [k for k, i in enumerate(idx) if row[i] >= th]
            if not above:
                continue
            k = max(above)
            i = idx[k]
            r = abs(pos[i])
            if k + 1 < len(idx) and not np.isnan(row[idx[k + 1]]):
                j = idx[k + 1]
                r += (row[i] - th) / (row[i] - row[j]) * abs(abs(pos[j]) - abs(pos[i]))
            out[it, side] = r
    return out


def crossing_times(field: np.ndarray, times: np.ndarray, th: float) -> np.ndarray:
    tc = np.full(field.shape[1], np.nan)
    for i in range(field.shape[1]):
        k = np.nonzero(field[:, i] >= th)[0]
        if len(k) == 0:
            continue
        k = k[0]
        tc[i] = times[0] if k == 0 else times[k - 1] + (th - field[k - 1, i]) * (times[k] - times[k - 1]) / (field[k, i] - field[k - 1, i])
    return tc


def speeds(field: np.ndarray, times: np.ndarray, pos: np.ndarray, th: float, win) -> dict:
    """v_env: slope of the envelope front over the window (mean of both sides); v_arr: 1/slope of t_θ(|r|) over the
    columns first reached inside the window (both sides pooled)."""
    s = (times >= win[0] - 1e-9) & (times <= win[1] + 1e-9)
    fr = envelope_front(field, pos, th)
    v_side = []
    for side in range(2):
        y = fr[s, side]
        ok = ~np.isnan(y)
        v_side.append(np.polyfit(times[s][ok], y[ok], 1)[0] if ok.sum() >= 3 else np.nan)
    tc = crossing_times(field, times, th)
    sel = (tc >= win[0] - 1e-9) & (tc <= win[1] + 1e-9)
    if sel.sum() >= 3 and np.ptp(np.abs(pos[sel])) > 0:
        sl = np.polyfit(np.abs(pos[sel]), tc[sel], 1)[0]
        v_arr = 1 / sl if sl > 0 else np.nan
    else:
        v_arr = np.nan
    return {"v_env": np.nanmean(v_side), "v_env_plus": v_side[0], "v_env_minus": v_side[1], "v_arr": v_arr, "n_arr": int(sel.sum())}


# ---------------------------------------------------------------------------------------------------------------
# sources: (name, m, times, R[t, bond], n[t, site] or None, kick site)


def load_mps():
    out = []
    d = pd.read_csv(MPS / "torch_f32" / "profile_L48_m0_chi2048.csv")
    d = d[d.axis == "Z"]
    out.append(("MPS chi2048", 0, *mps_fields(d)))
    for m in range(8):
        d = pd.read_csv(MPS / f"profile_L48_m{m}_chi128.csv")
        d = d[d.axis == "Z"]
        out.append(("MPS chi128", m, *mps_fields(d)))
    return out


def mps_fields(d: pd.DataFrame):
    t = np.sort(d.t.unique())
    cols = range(L)  # open chain: no bond (47, 0), its R column stays NaN
    r = d.pivot_table(index="t", columns="site", values="R").reindex(index=t, columns=cols).to_numpy()
    mx = d.pivot_table(index="t", columns="site", values="mx").reindex(index=t, columns=cols).to_numpy()
    my = d.pivot_table(index="t", columns="site", values="my").reindex(index=t, columns=cols).to_numpy()
    phi = d.phase.iloc[0]
    # n_j = (1 − m̂(t)·σ_j)/2 in the lab frame, m̂(t) = (−cos(φ+t), −sin(φ+t))
    n = 0.5 * (1 + np.cos(phi + t)[:, None] * mx + np.sin(phi + t)[:, None] * my)
    return t, r, n, 24


def magnon_fields(bonds: pd.DataFrame):
    t = np.sort(bonds.t.unique())
    r = bonds.pivot_table(index="t", columns="j", values="R").reindex(t).to_numpy()
    n = bonds.pivot_table(index="t", columns="j", values="n").reindex(t).to_numpy()
    return t, r, n


def load_magnons():
    out = []
    b1 = pd.read_csv(OUT / "mh1_N1_bonds.csv")
    for (v, m, k), g in b1.groupby(["variant", "m", "k"]):
        out.append((f"N1 {v}", m, *magnon_fields(g), k))
    b2 = pd.read_csv(OUT / "mh1_N2_bonds.csv")
    for (v, init, m), g in b2.groupby(["variant", "init", "m"]):
        kick = 24.5 if init == "adjacent" else 25.0
        out.append((f"N2 {v} {init}", m, *magnon_fields(g), kick))
    return out


# ---------------------------------------------------------------------------------------------------------------
# N = 1


def g_analysis():
    g = pd.read_csv(OUT / "g_uniform.csv")
    th, gv = g.theta.to_numpy(), g.g.to_numpy()
    ana = 1 - 2 * np.sqrt(2) * np.cos(th - np.pi / 4)
    row = {
        "max_dev_analytic": np.abs(gv - ana).max(),
        "g_mean": np.trapezoid(gv, th) / TWO_PI,
        "abs_g_mean": np.trapezoid(np.abs(gv), th) / TWO_PI,
        "g_min": gv.min(),
        "g_max": gv.max(),
        "max_abs_g": np.abs(gv).max(),
        "analytic": "g = 1 - 2*sqrt(2)*cos(theta - pi/4); g_mean = 1; max|g| = 1 + 2*sqrt(2)",
    }
    write(pd.DataFrame([row]), "mh1_g_summary.csv")
    return row


def G_of(phi: float, t: np.ndarray) -> np.ndarray:
    """∫₀ᵗ g(φ + s) ds."""
    return t - 2 * np.sqrt(2) * (np.sin(phi + t - np.pi / 4) - np.sin(phi - np.pi / 4))


def quasi(ev: np.ndarray) -> np.ndarray:
    """Quasi-energy ε = −arg(λ)/T, T = 2π, in (−1/2, 1/2]."""
    return -np.angle(ev) / TWO_PI


def n1_uniform_floquet():
    u = np.load(OUT / "UF_N1_uniform_L48.npy")
    # translation check: U_F commutes with the shift
    sh = np.roll(np.eye(L), 1, axis=0)
    comm = np.abs(u @ sh - sh @ u).max()
    k = TWO_PI * np.arange(L) / L
    plane = np.exp(1j * np.outer(np.arange(L), k)) / np.sqrt(L)
    diag = np.einsum("ik,ij,jk->k", plane.conj(), u, plane)
    eps_num = quasi(diag)
    eps_ana = (1 - np.cos(k) + 0.5) % 1 - 0.5
    dev = np.abs((eps_num - eps_ana + 0.5) % 1 - 0.5).max()
    off = np.abs(plane.conj().T @ u @ plane - np.diag(diag)).max()
    unw = np.unwrap(-np.angle(np.r_[diag, diag[0]])) / TWO_PI
    vf = np.max(np.abs(np.diff(unw))) / (TWO_PI / L)
    write(pd.DataFrame({"k": k, "eps_F": eps_num, "eps_F_analytic": eps_ana}), "mh1_N1_floquet_uniform.csv")
    return {"translation_commutator": comm, "max_dev_eps": dev, "offdiag_in_k": off, "v_F_numeric_finite_diff": vf}, k, eps_num


def n1_analytic_check(runs1: pd.DataFrame, b1: pd.DataFrame):
    rows = []
    for m, g in b1[b1.variant == "uniform"].groupby("m"):
        t, _, n = magnon_fields(g)
        phi = 2 * np.pi * m / 8
        G = G_of(phi, t)
        r = site_pos(L, 24)
        # ring with L = 48 and |G| ≤ 8: wrap-around negligible (J_24(8) ~ 1e-9), so the infinite-chain formula holds
        n_ana = jv(r[None, :], G[:, None]) ** 2
        sig = runs1[(runs1.variant == "uniform") & (runs1.m == m)].sigma.to_numpy()
        rows.append({"m": m, "max_dev_n": np.abs(n - n_ana).max(), "max_dev_sigma": np.abs(sig - np.abs(G) / np.sqrt(2)).max(),
                     "G_t3": G_of(phi, np.array([3.0]))[0], "G_t6": G_of(phi, np.array([6.0]))[0]})
    df = pd.DataFrame(rows)
    write(df, "mh1_N1_analytic_check.csv")
    return df


def pr(vecs: np.ndarray) -> np.ndarray:
    """Participation ratio 1/Σ|ψ|⁴ of every column."""
    p = np.abs(vecs) ** 2
    p /= p.sum(axis=0)
    return 1 / (p**2).sum(axis=0)


def n1_localization():
    rows, spectra = [], {}
    for l in (16, 24, 48):
        u = np.load(OUT / f"UF_N1_random_L{l}.npy")
        ev, vec = np.linalg.eig(u)
        eps = quasi(ev)
        p = pr(vec)
        spectra[("floquet", l)] = (eps, p / l)
        rows.append(loc_row(l, "floquet U_F", p, vec))
        h = np.load(OUT / f"Havg_N1_random_L{l}.npy")
        e, v = np.linalg.eigh(h)
        spectra[("Havg", l)] = (e, pr(v) / l)
        rows.append(loc_row(l, "period average H0", pr(v), v))
        ps, vs = [], []
        for m in range(8):
            e, v = np.linalg.eigh(np.load(OUT / f"H0_N1_random_L{l}_m{m}.npy"))
            ps.append(pr(v))
            vs.append(v)
            if m == 0:
                spectra[("static m0", l)] = (e, pr(v) / l)
        rows.append({**loc_row(l, "static h=0, 8 phases", np.concatenate(ps), None),
                     "return_prob_x_L": np.mean([ret_prob(v) for v in vs]) * l})
    # uniform reference (plane waves, degenerate ±k: PR/L between 2/3 and 1)
    df = pd.DataFrame(rows)
    write(df, "mh1_N1_localization.csv")
    return df, spectra


def ret_prob(vec: np.ndarray) -> float:
    """Long-time average return probability Σ_α |⟨α|x⟩|⁴, averaged over the start site x."""
    p = np.abs(vec) ** 2
    return float((p**2).sum(axis=1).mean())


def loc_row(l, kind, p, vec):
    r = {"L": l, "kind": kind, "PR_over_L_mean": np.mean(p) / l, "PR_over_L_median": np.median(p) / l,
         "PR_over_L_min": np.min(p) / l, "frac_PR_over_L_below_0.2": np.mean(p / l < 0.2)}
    if vec is not None:
        r["return_prob_x_L"] = ret_prob(vec) * l
    return r


def lyapunov(n_sites=200_000, seed=7):
    """Static h = 0, phase φ: H = Σ_j g_j R_j, g_j = −2(cos φ + sin φ) + f^xx_j cos²φ + f^yy_j sin²φ, f ∈ U[0.5, 1.5].
    Transfer matrix of −(g_j/2) ψ_{j+1} + ((g_{j−1} + g_j)/2) ψ_j − (g_{j−1}/2) ψ_{j−1} = E ψ_j; ξ(E) = 1/γ(E)."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(8):
        phi = 2 * np.pi * m / 8
        g = -2 * (np.cos(phi) + np.sin(phi)) + rng.uniform(0.5, 1.5, n_sites) * np.cos(phi) ** 2 + rng.uniform(0.5, 1.5, n_sites) * np.sin(phi) ** 2
        gbar = np.mean(g)
        for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98):
            e = frac * 2 * gbar  # band of the clean chain: [0, 2 ḡ] (sign of ḡ)
            a, b, lg = 1.0, 0.0, 0.0  # (ψ_j, ψ_{j−1})
            for j in range(1, n_sites):
                nxt = (((g[j - 1] + g[j]) / 2 - e) * a - g[j - 1] / 2 * b) / (g[j] / 2)
                b, a = a, nxt
                s = abs(a) + abs(b)
                if s > 1e100 or s < 1e-100:
                    lg += np.log(s)
                    a, b = a / s, b / s
            lg += np.log(abs(a) + abs(b))
            gam = lg / n_sites
            rows.append({"m": m, "g_mean": gbar, "E_over_bandwidth": frac, "xi": 1 / gam if gam > 0 else np.inf})
    df = pd.DataFrame(rows)
    write(df, "mh1_N1_lyapunov.csv")
    return df


# ---------------------------------------------------------------------------------------------------------------
# N = 2


def pairs(l):
    return [(i, j) for i in range(l) for j in range(i + 1, l)]


def n2_uniform(l):
    u = np.load(OUT / f"UF_N2_uniform_L{l}.npy")
    ps = pairs(l)
    idx = {p: a for a, p in enumerate(ps)}

    def key(i, j):
        i, j = i % l, j % l
        return idx[(min(i, j), max(i, j))]

    # translation check
    perm = np.array([key(i + 1, j + 1) for (i, j) in ps])
    comm = np.abs(u[perm][:, perm] - u).max()
    eps1 = 1 - np.cos(TWO_PI * np.arange(l) / l)  # free single-magnon quasi-energy (unfolded), ḡ = 1
    rows = []
    for kk in range(l):
        K = TWO_PI * kk / l
        basis, ds = [], []
        for d in range(1, l // 2 + 1):
            orbit = l if d < l / 2 else l // 2
            if d == l / 2 and (kk * (l // 2)) % l != 0:
                continue
            v = np.zeros(len(ps), complex)
            for x in range(l):
                v[key(x, x + d)] += np.exp(1j * K * x)
            v /= np.linalg.norm(v)
            basis.append(v)
            ds.append(d)
        b = np.array(basis).T
        blk = b.conj().T @ u @ b
        leak = np.linalg.norm(u @ b - b @ blk)
        ev, vec = np.linalg.eig(blk)
        eps = quasi(ev)
        # free (non-interacting) continuum for this K: ε(k) + ε(K − k), folded
        free = np.array([(eps1[q] + eps1[(kk - q) % l]) for q in range(l)])
        free = (free + 0.5) % 1 - 0.5
        ds = np.array(ds)
        for a in range(len(ev)):
            w = np.abs(vec[:, a]) ** 2
            w /= w.sum()
            dist = np.abs((free - eps[a] + 0.5) % 1 - 0.5).min()
            rows.append({"L": l, "K_index": kk, "K": K, "eps": eps[a], "P_d_le2": w[ds <= 2].sum(), "mean_d": (w * ds).sum(),
                         "dist_to_free": dist, "block_dim": len(ds), "block_leak": leak})
    df = pd.DataFrame(rows)
    return df, comm


def bound_branch(df, p_bound=0.8):
    """Most-bound state per K (largest P(d ≤ 2)); bound if P > p_bound. Group velocity only from neighbouring K that are
    both bound (central difference where both neighbours are bound, else one-sided)."""
    rows = []
    for l, g in df.groupby("L"):
        best = g.loc[g.groupby("K_index").P_d_le2.idxmax()].sort_values("K_index").reset_index(drop=True)
        eps, K, bound = best.eps.to_numpy(), best.K.to_numpy(), best.P_d_le2.to_numpy() > p_bound
        dk = TWO_PI / l
        for i in range(l):
            lo, hi = (i - 1) % l, (i + 1) % l
            dif = lambda a, b: ((eps[b] - eps[a] + 0.5) % 1 - 0.5) / dk
            if not bound[i]:
                v = np.nan
            elif bound[lo] and bound[hi]:
                v = 0.5 * (dif(lo, i) + dif(i, hi))
            elif bound[hi]:
                v = dif(i, hi)
            elif bound[lo]:
                v = dif(lo, i)
            else:
                v = np.nan
            rows.append({"L": l, "K": K[i], "eps": eps[i], "P_d_le2": best.P_d_le2[i], "mean_d": best.mean_d[i], "bound": bool(bound[i]), "v_group": v})
    out = pd.DataFrame(rows)
    write(out, "mh1_N2_bound_branch.csv")
    return out


def n2_random():
    rows = []
    for l in (24, 32):
        u = np.load(OUT / f"UF_N2_random_L{l}.npy")
        ev, vec = np.linalg.eig(u)
        ps = pairs(l)
        dd = np.array([min(j - i, l - (j - i)) for (i, j) in ps])
        w = np.abs(vec) ** 2
        w /= w.sum(axis=0)
        p = 1 / (w**2).sum(axis=0)
        md = (w * dd[:, None]).sum(axis=0)
        pd2 = w[dd <= 2].sum(axis=0)
        for a in range(len(ev)):
            rows.append({"L": l, "eps": quasi(ev[a]), "PR": p[a], "PR_over_dim": p[a] / len(ps), "mean_d": md[a], "P_d_le2": pd2[a]})
    df = pd.DataFrame(rows)
    write(df, "mh1_N2_random.csv")
    return df


# ---------------------------------------------------------------------------------------------------------------


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    log = []
    p = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))

    gs = g_analysis()
    p("g(θ):", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in gs.items()})
    n1u, k1, eps1 = n1_uniform_floquet()
    p("N1 uniform Floquet:", n1u)
    runs1 = pd.read_csv(OUT / "mh1_N1_runs.csv")
    runs2 = pd.read_csv(OUT / "mh1_N2_runs.csv")
    b1 = pd.read_csv(OUT / "mh1_N1_bonds.csv")
    ac = n1_analytic_check(runs1, b1)
    p("N1 uniform vs J_r(G)^2: max dev n", ac.max_dev_n.max(), "sigma", ac.max_dev_sigma.max())
    loc, spectra = n1_localization()
    p(loc.to_string())
    ly = lyapunov()
    p("static ξ(E) (h=0, L=2e5): min over phases per E fraction:")
    p(ly.groupby("E_over_bandwidth").xi.agg(["min", "median", "max"]).to_string())

    n2 = []
    for l in (24, 48):
        df, comm = n2_uniform(l)
        n2.append(df)
        p(f"N2 uniform L={l}: translation commutator {comm:.2e}, max block leak {df.block_leak.max():.2e}")
    n2 = pd.concat(n2)
    write(n2, "mh1_N2_floquet_uniform.csv")
    bb = bound_branch(n2)
    for l, g in n2.groupby("L"):
        nb = (g.P_d_le2 > 0.5).sum()
        p(f"N2 uniform L={l}: {len(g)} states, {nb} with P(d<=2) > 0.5, {(g.P_d_le2 > 0.8).sum()} with > 0.8;"
          f" max dist to free continuum {g.dist_to_free.max():.3e}, states with dist > 0.01: {(g.dist_to_free > 0.01).sum()}")
        b = bb[(bb.L == l) & bb.bound]
        p(f"  bound states (P(d<=2) > 0.8) L={l} at K/pi = {np.round(b.K.to_numpy() / np.pi, 3).tolist()}, eps = {np.round(b.eps.to_numpy(), 3).tolist()},"
          f" <d> = {np.round(b.mean_d.to_numpy(), 2).tolist()}; |v_group| = {np.round(np.abs(b.v_group.to_numpy()), 3).tolist()}")
        cont = g[g.P_d_le2 < 0.5]
        p(f"  continuum (P < 0.5) L={l}: {len(cont)} states; quasi-energy coverage of (-1/2, 1/2]: largest gap {np.max(np.diff(np.sort(np.r_[cont.eps, cont.eps.min() + 1]))):.4f}")
    r2 = n2_random()
    p("N2 random:", r2.groupby("L")[["PR_over_dim", "mean_d", "P_d_le2"]].describe().T.to_string())

    # fronts
    sources = load_mps() + load_magnons()
    fr_rows, ph_rows, sumr = [], [], []
    for name, m, t, r, n, kick in sources:
        pb, psi = bond_pos(L, kick), site_pos(L, kick)
        for field, arr, pos, thr in (("R", r, pb, THR_R), ("n", n, psi, THR_N)):
            if arr is None:
                continue
            for th in thr:
                for win in WINDOWS + ((1.0, 3.0),):
                    if t.max() < win[1] - 1e-9:
                        continue
                    fr_rows.append({"source": name, "m": m, "kick": kick, "field": field, "theta": th, "t_lo": win[0], "t_hi": win[1], **speeds(arr, t, pos, th, win)})
        fe = envelope_front(r, pb, 0.01)
        for tt in (3.0, 6.0):
            if t.max() < tt - 1e-9:
                continue
            i = int(np.argmin(np.abs(t - tt)))
            w = n[i] / n[i].sum()
            ph_rows.append({"source": name, "m": m, "kick": kick, "t": tt, "front_R0.01": np.nanmean(fe[i]), "sigma_n": np.sqrt((w * psi**2).sum()),
                            "sum_R": np.nansum(r[i]), "sum_n": n[i].sum()})
        for i in range(len(t)):
            sumr.append({"source": name, "m": m, "kick": kick, "t": t[i], "sum_R": np.nansum(r[i]), "front_R0.01": np.nanmean(fe[i])})
    fr = pd.DataFrame(fr_rows)
    write(fr, "mh1_fronts.csv")
    ph = pd.DataFrame(ph_rows)
    write(ph, "mh1_phase_spread.csv")
    sr = pd.DataFrame(sumr)
    sr["t"] = sr.t.round(4)
    # fp_A (λ = 1) and fp_B (λ = 0.25 … 0.75), h = 1, L = 16: phase and site averages
    for tag in ("A", "B"):
        f = pd.read_csv(DATA / "flip_production" / f"fp_{tag}_runs.csv")
        f = f[f.h == 1]
        for lam, g in f.groupby("lambda"):
            a = g.groupby("t").sum_R.mean().reset_index()
            for _, row in a.iterrows():
                sumr.append({"source": f"fp_{tag} L16 lambda={lam}", "m": -1, "kick": -1, "t": round(row.t, 4), "sum_R": row.sum_R, "front_R0.01": np.nan})
    sr = pd.DataFrame(sumr)
    avg = sr.groupby(["source", "t"]).agg(sum_R=("sum_R", "mean"), front=("front_R0.01", "mean")).reset_index()
    write(avg, "mh1_sumR.csv")

    # summaries printed to the log
    key = fr[(fr.field == "R")]
    p("\nFront speeds v_env (phase/site mean, [min, max] over phases), field R:")
    for win in WINDOWS:
        for th in THR_R:
            sel = key[(key.t_lo == win[0]) & (key.t_hi == win[1]) & (key.theta == th)]
            line = []
            for s, g in sel.groupby("source"):
                gm = g.groupby("m").v_env.mean()
                line.append(f"{s}: {gm.mean():.2f} [{gm.min():.2f},{gm.max():.2f}]")
            p(f" win {win} θ={th}: " + "; ".join(line))
    p("\nArrival-time speeds v_arr, field R, window (1.5, 3):")
    for th in THR_R:
        sel = key[(key.t_lo == 1.5) & (key.t_hi == 3.0) & (key.theta == th)]
        p(f" θ={th}: " + "; ".join(f"{s}: {g.groupby('m').v_arr.mean().mean():.2f}" for s, g in sel.groupby("source")))
    p("\nn fronts v_env window (1.5, 3) / (2, 6):")
    keyn = fr[fr.field == "n"]
    for th in THR_N:
        for win in WINDOWS:
            sel = keyn[(keyn.t_lo == win[0]) & (keyn.t_hi == win[1]) & (keyn.theta == th)]
            p(f" θ={th} {win}: " + "; ".join(f"{s}: {g.groupby('m').v_env.mean().mean():.2f}" for s, g in sel.groupby("source")))
    p("\nPer-phase spread at t = 3 and 6 (front R=0.01, σ_n, ΣR):")
    for tt in (3.0, 6.0):
        for s, g in ph[ph.t == tt].groupby("source"):
            gm = g.groupby("m")[["front_R0.01", "sigma_n", "sum_R"]].mean()
            p(f" t={tt} {s}: front [{gm['front_R0.01'].min():.2f}, {gm['front_R0.01'].max():.2f}] σ_n [{gm.sigma_n.min():.2f}, {gm.sigma_n.max():.2f}]"
              f" ΣR [{gm.sum_R.min():.2f}, {gm.sum_R.max():.2f}] mean {gm.sum_R.mean():.2f}")
    p("\nN2 pair separation <d>(t) (phase mean) adjacent / nnn, uniform / random:")
    for (v, init), g in runs2.groupby(["variant", "init"]):
        a = g.groupby("t")[["mean_d", "P_d1", "P_d2"]].mean()
        p(f" {v} {init}: " + ", ".join(f"t={tt:g}: <d>={a.mean_d.loc[tt]:.2f} P1={a.P_d1.loc[tt]:.2f} P2={a.P_d2.loc[tt]:.2f}" for tt in (0, 1, 3, 6)))
    ref = pd.read_csv(DATA / "quasiparticle" / "qp_reference_velocities.csv")
    p("\nqp_reference_velocities (h = 0):", ref.to_dict("records"))
    p("\nΣR(t) comparisons (phase means):")
    for s, g in avg.groupby("source"):
        g = g.set_index("t")
        p(f" {s}: " + ", ".join(f"t={tt:g}: {g.sum_R.loc[tt]:.3f}" for tt in (1.0, 2.0, 3.0, 6.0) if tt in g.index))
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs" / "analysis.log").write_text("\n".join(log), encoding="utf8")

    figures(gs, k1, eps1, spectra, n2, bb, sources, avg, ph)


def figures(gs, k1, eps1, spectra, n2, bb, sources, avg, ph):
    # 1. g(θ), ε_F(k), N = 2 spectrum
    g = pd.read_csv(OUT / "g_uniform.csv")
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    a = ax[0, 0]
    a.plot(g.theta, g.g, "k")
    a.axhline(1, ls="--", c="C0", label=r"$\bar g=1$")
    a.axhline(0, c="0.6", lw=0.5)
    a.set(xlabel=r"$\theta=\phi+t$", ylabel=r"$g(\theta)$", title=r"uniform $N=1$: $H_{\rm rot}=g(\phi+t)\sum_j R_j$")
    a.legend()
    a = ax[0, 1]
    a.plot(k1, eps1, "o", ms=3, label="numerical $U_F$")
    kk = np.linspace(0, TWO_PI, 400)
    a.plot(kk, (1 - np.cos(kk) + 0.5) % 1 - 0.5, "k.", ms=0.8, label=r"$(1-\cos k)$ folded")
    a.set(xlabel="$k$", ylabel=r"$\varepsilon_F$", title=r"$N=1$ uniform, $L=48$, $v_F=\bar g=1$")
    a.legend(fontsize=8)
    for i, l in enumerate((48,)):
        a = ax[1, 0]
        d = n2[n2.L == l]
        sc = a.scatter(d.K, d.eps, c=d.P_d_le2, s=4, cmap="viridis", vmin=0, vmax=1)
        plt.colorbar(sc, ax=a, label=r"$P(d\leq2)$")
        a.set(xlabel="$K$", ylabel=r"$\varepsilon_F^{(2)}$", title=f"$N=2$ uniform, $L={l}$")
    a = ax[1, 1]
    for l, gg in bb.groupby("L"):
        a.plot(gg.K, gg.P_d_le2, "o-", ms=3, label=f"L={l}: max P(d≤2) per K")
        b = gg[gg.bound]
        a.plot(b.K, np.abs(b.v_group), "s", ms=5, label=f"L={l}: |v_group| of bound states")
    a.axhline(0.8, c="0.5", ls=":")
    a.set(xlabel="$K$", title="most-bound $N=2$ state per $K$")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "mh1_dispersion.png", dpi=130)
    plt.close(fig)

    # 2. localization
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for l, c in zip((16, 24, 48), ("C0", "C1", "C2")):
        e, pl = spectra[("floquet", l)]
        ax[0].plot(e, pl, "o", c=c, ms=4, label=f"U_F, L={l}")
        e, pl = spectra[("static m0", l)]
        ax[1].plot(e, pl, "o", c=c, ms=4, label=f"static h=0 φ=0, L={l}")
        e, pl = spectra[("Havg", l)]
        ax[1].plot(e, pl, "x", c=c, ms=4, label=f"period average, L={l}")
    ax[0].set(xlabel=r"$\varepsilon_F$", ylabel="PR / L", title="random c, N = 1, Floquet", ylim=(0, 1.05))
    ax[1].set(xlabel="E", ylabel="PR / L", title="random c, N = 1, static", ylim=(0, 1.05))
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "mh1_localization.png", dpi=130)
    plt.close(fig)

    # 3. heat maps
    pick = [("MPS chi2048", 0, 24), ("N1 uniform", 0, 24), ("N1 random", 0, 24), ("N2 uniform adjacent", 0, 24.5)]
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for a, (nm, m, kick) in zip(ax, pick):
        s = next(s for s in sources if s[0] == nm and s[1] == m and s[5] == kick)
        t, r = s[2], s[3]
        pb = bond_pos(L, kick)
        o = np.argsort(pb)
        a.pcolormesh(pb[o], t, np.log10(np.maximum(r[:, o], 1e-6)), vmin=-4, vmax=-0.3, cmap="magma", shading="nearest")
        a.contour(pb[o], t, r[:, o], levels=list(THR_R), colors=["w", "c", "y", "g"], linewidths=0.7)
        a.set(xlabel="bond − kick", title=f"{nm}, m = {m}", xlim=(-24, 24))
    ax[0].set_ylabel("t")
    fig.suptitle(r"$\log_{10}R_j(t)$, contours $R$ = 0.01, 0.02, 0.04, 0.06")
    fig.tight_layout()
    fig.savefig(OUT / "mh1_fronts.png", dpi=130)
    plt.close(fig)

    # 4. per-phase front trajectories at R = 0.01
    fig, ax = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for a, nm in zip(ax, ("MPS chi128", "N1 uniform", "N1 random", "N2 uniform adjacent")):
        for m in range(8):
            for s in sources:
                if s[0] == nm and s[1] == m and s[5] in (24, 24.5):
                    fe = envelope_front(s[3], bond_pos(L, s[5]), 0.01)
                    a.plot(s[2], np.nanmean(fe, axis=1), c=plt.cm.twilight(m / 8), label=f"m={m}")
        a.set(xlabel="t", title=f"{nm}: front R = 0.01")
    ax[0].set_ylabel("front distance")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "mh1_phases.png", dpi=130)
    plt.close(fig)

    # 5. ΣR(t)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for s, g in avg.groupby("source"):
        if s.startswith("N2") and "random" in s:
            continue
        ls = "--" if s.startswith("fp_") else "-"
        ax.plot(g.t, g.sum_R, ls, label=s)
    ax.set(xlabel="t", ylabel=r"$\sum_j R_j$ (phase mean)", title="h = 1: λ = 0 sectors vs MPS (λ = 1) and fp_A/fp_B (L = 16)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "mh1_sumR.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()

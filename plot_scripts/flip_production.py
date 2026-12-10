#!/usr/bin/env python3
"""Analysis of the flip-production runs (rust/src/bin/flip_production.rs; data in data/flip_production/).

    python plot_scripts/flip_production.py [dir] [--used <used_data dir>]

N(t) = Σ_j (1 − m̂(t)·⟨σ_j⟩)/2 is the number of spins flipped by one σᶻ kick on the scar state (L = 16, random c,
seed 1); P_j = ⟨i[h_j, N]⟩ is the production on bond (j, j+1), Σ_j P_j = dN/dt, split into (i) the transverse linear
dressings, (ii) the q = ±1 part of c, (iii) its q = ±2 part (q = charge of m̂·S_tot); λ multiplies the q ≠ 0 parts.

Test A (fp_A_*: h = 1, λ = 1, 8 phases × 16 kick sites): production profile P(r, t), share inside the damaged core
(definition 1: bonds inside the n = 0.15 contour, of the averaged profile and of every run; definition 2: |r| ≤ 2.5),
the split (i)/(ii)/(iii), phases 0 and π, production per singlet weight, connected part of (i).
Test B (fp_B_*, λ = 1 from fp_C_*, fp_pert_*): (N − 1)/λ², onset c₂, late slopes, crossover t*, the λ² coefficient N₂
at L = 16, 32, 64.
Test C (fp_C_*: λ = 1, h = 0, 0.5, 1, 2): N(t) and late slopes against h, per-phase slope against the window average of
τ² = |a × m̂|² + |b × m̂|² = 4 − 2 sin 2(φ + ht), the size-converged window (kjma_damage.csv, single_kick_damage.csv).
Figures fp_*.png (at most 4 panels), summaries fp_summary_*.csv in the same folder; the numbers for REPORT.md are
printed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WSL_USED = Path(r"\\wsl.localhost\Ubuntu\home\wccuirom\repos\open_exact_scars\data\used_data")
L = 16
CORE_N = 0.15  # definition 1: n = 0.15 contour (D_j = 0.3)
CORE_R = 2.5  # definition 2: |r| ≤ 2.5
EPS = 1e-9


def parse_args():
    args = sys.argv[1:]
    used = WSL_USED
    if "--used" in args:
        i = args.index("--used")
        used = Path(args[i + 1])
        del args[i : i + 2]
    d = Path(args[0]) if args else ROOT / "data" / "flip_production"
    return d, used


def win(t, t0, t1):
    return (t >= t0 - EPS) & (t <= t1 + EPS)


def slope(t, y, t0, t1):
    w = win(t, t0, t1)
    return np.polyfit(t[w], y[w], 1)[0]


def onset_c2(t, dndt, tmax=0.2):
    """c₂ of N − 1 = c₂ t² + …, from the measured dN/dt = ΣP = 2c₂ t + 3c₃ t² + 4c₄ t³ fitted on 0 < t ≤ tmax
    (a fit of N itself on the 0.05 output grid is biased by the t⁴ terms by up to 7 %)."""
    w = (t > EPS) & (t <= tmax + EPS)
    a = np.vstack([t[w], t[w] ** 2, t[w] ** 3]).T
    return np.linalg.lstsq(a, dndt[w], rcond=None)[0][0] / 2


def local_exponent_crossing(t, y, level=1.5, tmin=0.2):
    """First t > tmin where d ln y / d ln t falls below `level` (linear interpolation)."""
    w = t > EPS
    tt, yy = t[w], y[w]
    p = np.gradient(np.log(yy), np.log(tt))
    for i in range(1, len(tt)):
        if tt[i] > tmin and p[i - 1] >= level > p[i]:
            return tt[i - 1] + (p[i - 1] - level) / (p[i - 1] - p[i]) * (tt[i] - tt[i - 1])
    return np.nan


def trapz(y, t):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(t)))


def tau2(phi, h, t):
    """|a × m̂|² + |b × m̂|² for a = b = (1, 1, 1), m̂ = −(cos θ, sin θ, 0), θ = φ + ht."""
    return 4.0 - 2.0 * np.sin(2.0 * (phi + h * t))


# ---------------------------------------------------------------------------------------------------------------
# bond arrays, centred on the kicked site


def bond_arrays(df, l=L):
    """(keys, ts, arrays (run, t, i)): site i is at offset i − l/2 from the kick, bond i (sites i, i+1) at i − l/2 + 1/2."""
    df = df.sort_values(["h", "lambda", "m", "k", "t", "j"])
    keys = df[["h", "lambda", "m", "k"]].drop_duplicates().to_numpy()
    ts = np.sort(df.t.unique())
    nr, nt = len(keys), len(ts)
    assert len(df) == nr * nt * l, (len(df), nr, nt)
    idx = (np.arange(l)[None, :] + keys[:, 3].astype(int)[:, None] - l // 2) % l
    idx = np.repeat(idx[:, None, :], nt, axis=1)
    out = {}
    for col in ["n", "R", "P_lin", "P_c1", "P_c2", "D_lin"]:
        out[col] = np.take_along_axis(df[col].to_numpy().reshape(nr, nt, l), idx, axis=2)
    out["P"] = out["P_lin"] + out["P_c1"] + out["P_c2"]
    return keys, ts, out


RB = np.arange(L) - L / 2 + 0.5  # bond offsets −7.5 … 7.5
RS = np.arange(L) - L // 2  # site offsets −8 … 7


def contour_core(n, thr=CORE_N):
    """Bonds inside the n = thr contour: contiguous from the two bonds next to the kicked site with n_bond ≥ thr
    (n_bond = mean of its two sites). n: (..., l) centred site profile; boolean mask over centred bonds."""
    l = n.shape[-1]
    ok = 0.5 * (n + np.roll(n, -1, axis=-1)) >= thr
    right = np.cumprod(ok[..., l // 2 :], axis=-1).astype(bool)
    left = np.cumprod(ok[..., : l // 2][..., ::-1], axis=-1)[..., ::-1].astype(bool)
    return np.concatenate([left, right], axis=-1)


def contour_radius(n, thr=CORE_N):
    """Distance from the kicked site of the thr crossing of the centred site profile n, mean of both sides."""
    c = len(n) // 2
    out = []
    for sgn in (1, -1):
        r = len(n) / 2
        for d in range(1, len(n) // 2 + 1):
            prev, cur = n[(c + sgn * (d - 1)) % len(n)], n[(c + sgn * d) % len(n)]
            if cur < thr <= prev:
                r = d - 1 + (prev - thr) / (prev - cur)
                break
        out.append(r)
    return float(np.mean(out))


DEF2 = np.abs(RB) <= CORE_R + EPS


# ---------------------------------------------------------------------------------------------------------------
# test A


def test_a(d):
    runs = pd.read_csv(d / "fp_A_runs.csv")
    keys, ts, a = bond_arrays(pd.read_csv(d / "fp_A_bonds.csv"))
    P, n = a["P"], a["n"]
    n_avg, P_avg = n.mean(axis=0), P.mean(axis=0)  # (t, i)
    core1_avg = contour_core(n_avg)  # (t, i)
    core1_run = contour_core(n)  # (run, t, i)
    res = {"ts": ts, "P_avg": P_avg, "n_avg": n_avg}

    # fractions inside the core
    def frac(mask, t0, t1, sel=slice(None)):
        w = win(ts, t0, t1)
        tot = P[sel][:, w].sum()
        if mask.ndim == 2:
            inside = (P[sel][:, w] * mask[None, w]).sum()
        else:
            inside = (P[sel][:, w] * mask[sel][:, w]).sum()
        return inside / tot

    rows = []
    for t0, t1 in [(1.5, 3.0), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (1.5, 2.5)]:
        r = {"t0": t0, "t1": t1}
        r["def1_avg_inside"] = frac(core1_avg, t0, t1)
        r["def1_run_inside"] = frac(core1_run, t0, t1)
        r["def2_inside"] = frac(np.broadcast_to(DEF2, P_avg.shape), t0, t1)
        per_m1, per_m2 = [], []
        for m in range(8):
            sel = keys[:, 2] == m
            per_m1.append(frac(core1_run, t0, t1, sel))
            per_m2.append(frac(np.broadcast_to(DEF2, P_avg.shape), t0, t1, sel))
        r["def1_run_inside_min_m"], r["def1_run_inside_max_m"] = min(per_m1), max(per_m1)
        r["def2_inside_min_m"], r["def2_inside_max_m"] = min(per_m2), max(per_m2)
        rows.append(r)
    fr = pd.DataFrame(rows)
    res["fractions"] = fr

    # per-t curves
    tot_t = P.sum(axis=(0, 2))
    res["frac_t"] = pd.DataFrame(
        {
            "t": ts,
            "def1_avg_inside": (P * core1_avg[None]).sum(axis=(0, 2)) / tot_t,
            "def1_run_inside": (P * core1_run).sum(axis=(0, 2)) / tot_t,
            "def2_inside": (P * DEF2).sum(axis=(0, 2)) / tot_t,
            "contour_r": [contour_radius(n_avg[i]) for i in range(len(ts))],
            "mean_abs_r_P": (np.abs(RB)[None, :] * P_avg).sum(axis=1) / P_avg.sum(axis=1),
            "core1_avg_bonds": core1_avg.sum(axis=1),
        }
    )

    # split (i)/(ii)/(iii), per singlet weight, connected part, phase average
    g = runs.groupby("t")[["N", "sumP", "P_lin", "P_c1", "P_c2", "D_lin", "sum_R"]].mean()
    res["avg"] = g
    t = g.index.to_numpy()
    split = []
    for t0, t1 in [(0.0, 3.0), (1.5, 3.0), (0.0, 1.0)]:
        w = win(t, t0, t1)
        s = {k: trapz(g[k].to_numpy()[w], t[w]) for k in ["sumP", "P_lin", "P_c1", "P_c2", "D_lin"]}
        split.append(
            {
                "t0": t0,
                "t1": t1,
                "dN": s["sumP"],
                "frac_lin": s["P_lin"] / s["sumP"],
                "frac_c1": s["P_c1"] / s["sumP"],
                "frac_c2": s["P_c2"] / s["sumP"],
                "connected_frac_lin": 1 - s["D_lin"] / s["P_lin"],
            }
        )
    res["split"] = pd.DataFrame(split)

    # phases 0 and π (m = 0, 4)
    ph = {}
    for m in (0, 4):
        sel = keys[:, 2] == m
        gm = runs[runs.m == m].groupby("t")[["N", "sumP", "P_lin", "P_c1", "P_c2", "energy"]].mean()
        Pm = P[sel].mean(axis=0)  # (t, i)
        terms = {k: a[k][sel].mean(axis=0).sum(axis=1) for k in ["P_lin", "P_c1", "P_c2"]}
        c1 = core1_run[sel]
        ph[m] = {
            "N": gm.N.to_numpy(),
            "dNdt": gm.sumP.to_numpy(),
            "E0": gm.energy.iloc[0],
            "terms": terms,
            "def2_in": (Pm * DEF2).sum(axis=1),
            "def2_out": (Pm * ~DEF2).sum(axis=1),
            "def1_in": (P[sel] * c1).mean(axis=0).sum(axis=1),
            "def1_out": (P[sel] * ~c1).mean(axis=0).sum(axis=1),
            "profile": Pm,
            "slope_1.5_2.5": slope(ts, gm.N.to_numpy(), 1.5, 2.5),
            "slope_1.5_3": slope(ts, gm.N.to_numpy(), 1.5, 3.0),
        }
    prow = []
    for t0, t1 in [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (1.5, 3.0), (0.0, 3.0)]:
        w = win(ts, t0, t1)
        r = {"t0": t0, "t1": t1}
        for m in (0, 4):
            for k in ["P_lin", "P_c1", "P_c2"]:
                r[f"m{m}_{k}"] = trapz(ph[m]["terms"][k][w], ts[w])
            for k in ["def2_in", "def2_out", "def1_in", "def1_out"]:
                r[f"m{m}_{k}"] = trapz(ph[m][k][w], ts[w])
        prow.append(r)
    res["phases"] = ph
    res["phase_table"] = pd.DataFrame(prow)

    # per-phase N(t) (averaged over the 16 kick sites)
    res["per_m"] = runs.groupby(["m", "t"]).N.mean().unstack(0)
    return res


def plot_a(d, res):
    ts, P_avg, n_avg = res["ts"], res["P_avg"], res["n_avg"]
    ft = res["frac_t"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    vmax = np.abs(P_avg).max()
    edges_r = np.append(RB - 0.5, RB[-1] + 0.5)
    dt = ts[1] - ts[0]
    edges_t = np.append(ts - dt / 2, ts[-1] + dt / 2)
    im = ax[0, 0].pcolormesh(edges_r, edges_t, P_avg, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="flat")
    fig.colorbar(im, ax=ax[0, 0], label=r"$P(r,t)$")
    for s in (1, -1):
        ax[0, 0].plot(s * ft.contour_r, ts, "k-", lw=1)
        ax[0, 0].axvline(s * CORE_R, color="k", ls=":", lw=1)
    ax[0, 0].set(xlabel="bond offset r from the kick", ylabel="t", title="(a) production per bond, h = 1, λ = 1")
    edges_s = np.append(RS - 0.5, RS[-1] + 0.5)
    im = ax[0, 1].pcolormesh(edges_s, edges_t, n_avg, cmap="viridis", shading="flat")
    fig.colorbar(im, ax=ax[0, 1], label=r"$n(r,t)$")
    ax[0, 1].contour(RS, ts, n_avg, levels=[CORE_N], colors="w", linewidths=1)
    ax[0, 1].set(xlabel="site offset r", ylabel="t", title=f"(b) flip density, n = {CORE_N} contour")
    for tt in [1.0, 1.5, 2.0, 2.5, 3.0]:
        i = np.argmin(np.abs(ts - tt))
        ax[1, 0].plot(RB / tt, tt * P_avg[i], "o-", ms=3, label=f"t = {tt}")
    ax[1, 0].set(xlabel="r / t", ylabel=r"$t\,P(r,t)$", title="(c) profile against r/t")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(ts, ft.def1_avg_inside, label="def. 1, contour of the mean profile")
    ax[1, 1].plot(ts, ft.def1_run_inside, label="def. 1, contour of every run")
    ax[1, 1].plot(ts, ft.def2_inside, label=r"def. 2, $|r| \leq 2.5$")
    ax[1, 1].axhline(0.3, color="g", ls=":", lw=1)
    ax[1, 1].axhline(0.5, color="r", ls=":", lw=1)
    ax[1, 1].axvline(1.5, color="k", ls=":", lw=1)
    ax[1, 1].set(xlabel="t", ylabel="fraction of ΣP inside the core", ylim=(-0.1, 1.1), title="(d) core share (0.3: edges; 0.5: core)")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "fp_A_map.png", dpi=130)
    plt.close(fig)

    g = res["avg"]
    t = g.index.to_numpy()
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    ax[0, 0].plot(t, g.sumP, "k", label="ΣP = dN/dt")
    ax[0, 0].plot(t, g.P_lin, label="(i) linear dressings")
    ax[0, 0].plot(t, g.P_c1, label="(ii) c, q = ±1")
    ax[0, 0].plot(t, g.P_c2, label="(iii) c, q = ±2")
    ax[0, 0].set(xlabel="t", ylabel="production", title="(a) split, mean over phases and sites")
    ax[0, 0].legend(fontsize=8)
    pm = res["per_m"]
    for m in pm.columns:
        ax[0, 1].plot(pm.index, pm[m], lw=2.5 if m in (0, 4) else 1, label=f"m = {m}")
    ax[0, 1].plot(t, g.N, "k--", label="mean")
    ax[0, 1].set(xlabel="t", ylabel="N(t)", title=r"(b) N per phase $\phi_m = 2\pi m/8$")
    ax[0, 1].legend(fontsize=7, ncol=2)
    ax[1, 0].plot(t, g.sumP / g.sum_R, label="ΣP / Σ⟨R⟩")
    ax[1, 0].plot(t, g.sum_R, label="Σ⟨R⟩")
    ax[1, 0].set(xlabel="t", title="(c) production per unit singlet weight")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(t, g.P_lin, label="(i)")
    ax[1, 1].plot(t, g.D_lin, label="disconnected ⟨R⟩⟨τ·σ⟩")
    ax[1, 1].plot(t, g.P_lin - g.D_lin, label="connected")
    ax[1, 1].set(xlabel="t", title="(d) term (i): connected and disconnected")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "fp_A_terms.png", dpi=130)
    plt.close(fig)

    ph = res["phases"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    for m, lab in [(0, "φ = 0"), (4, "φ = π")]:
        ax[0, 0].plot(ts, ph[m]["dNdt"], label=f"{lab}: dN/dt")
        ax[0, 0].plot(ts, ph[m]["N"], "--", label=f"{lab}: N")
    ax[0, 0].set(xlabel="t", title="(a) phases 0 and π (identical τ²)")
    ax[0, 0].legend(fontsize=8)
    cum = lambda y: np.concatenate([[0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(ts))])  # noqa: E731
    for k, lab in [("P_lin", "(i)"), ("P_c1", "(ii)"), ("P_c2", "(iii)")]:
        ax[0, 1].plot(ts, cum(ph[4]["terms"][k] - ph[0]["terms"][k]), label=lab)
    ax[0, 1].plot(ts, ph[4]["N"] - ph[0]["N"], "k--", label="N(π) − N(0)")
    ax[0, 1].set(xlabel="t", title="(b) ∫ (P(π) − P(0)) by term")
    ax[0, 1].legend(fontsize=8)
    for k, lab in [("def2_in", "|r| ≤ 2.5"), ("def2_out", "|r| > 2.5"), ("def1_in", "inside n = 0.15"), ("def1_out", "outside n = 0.15")]:
        ax[1, 0].plot(ts, cum(ph[4][k] - ph[0][k]), label=lab)
    ax[1, 0].set(xlabel="t", title="(c) ∫ (P(π) − P(0)) by region")
    ax[1, 0].legend(fontsize=8)
    w = win(ts, 1.5, 3.0)
    for m, lab in [(0, "φ = 0"), (4, "φ = π")]:
        ax[1, 1].plot(RB, ph[m]["profile"][w].mean(axis=0), "o-", ms=3, label=lab)
    ax[1, 1].set(xlabel="bond offset r", ylabel="mean P over 1.5 ≤ t ≤ 3", title="(d) production profile")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "fp_A_phases.png", dpi=130)
    plt.close(fig)


def print_a(res):
    print("\n=== Test A (h = 1, λ = 1, 8 phases × 16 sites) ===")
    g = res["avg"]
    print("phase average:   t      N     dN/dt   (i)     (ii)     (iii)   ΣR    ΣP/ΣR  conn(i)")
    for tt in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        r = g.loc[np.isclose(g.index, tt)].iloc[0]
        print(
            f"               {tt:4.1f}  {r.N:6.3f}  {r.sumP:6.3f}  {r.P_lin:6.3f}  {r.P_c1:7.4f}  {r.P_c2:7.4f}  {r.sum_R:5.3f}"
            f"  {r.sumP / r.sum_R:5.3f}  {1 - r.D_lin / r.P_lin:5.3f}"
        )
    print("core share (fraction of ΣP inside), windows:")
    print(res["fractions"].round(3).to_string(index=False))
    ft = res["frac_t"]
    print("contour radius r_c (n = 0.15) and production-weighted <|r|>:")
    for tt in [1.0, 1.5, 2.0, 2.5, 3.0]:
        r = ft.loc[np.isclose(ft.t, tt)].iloc[0]
        print(f"   t = {tt}: r_c = {r.contour_r:.2f}, <|r|>_P = {r.mean_abs_r_P:.2f}, core bonds (def 1, mean profile) = {r.core1_avg_bonds:.0f}")
    print("split (∫ over window):")
    print(res["split"].round(4).to_string(index=False))
    ph = res["phases"]
    print(
        f"phases: E0(0) = {ph[0]['E0']:.4f}, E0(π) = {ph[4]['E0']:.4f}; slope 1.5–2.5: {ph[0]['slope_1.5_2.5']:.3f} / "
        f"{ph[4]['slope_1.5_2.5']:.3f}; 1.5–3: {ph[0]['slope_1.5_3']:.3f} / {ph[4]['slope_1.5_3']:.3f}"
    )
    pt = res["phase_table"]
    for _, r in pt.iterrows():
        dl, d1, d2 = (r[f"m4_{k}"] - r[f"m0_{k}"] for k in ["P_lin", "P_c1", "P_c2"])
        di2, do2 = r["m4_def2_in"] - r["m0_def2_in"], r["m4_def2_out"] - r["m0_def2_out"]
        di1, do1 = r["m4_def1_in"] - r["m0_def1_in"], r["m4_def1_out"] - r["m0_def1_out"]
        print(
            f"   [{r.t0}, {r.t1}]: ΔN(0) = {r.m0_P_lin + r.m0_P_c1 + r.m0_P_c2:.3f}, ΔN(π) = {r.m4_P_lin + r.m4_P_c1 + r.m4_P_c2:.3f};"
            f" difference by term (i) {dl:+.3f} (ii) {d1:+.4f} (iii) {d2:+.4f}; by region |r|≤2.5 {di2:+.3f}, outside {do2:+.3f};"
            f" inside/outside n=0.15 {di1:+.3f} / {do1:+.3f}"
        )


# ---------------------------------------------------------------------------------------------------------------
# test B


def test_b(d):
    b = pd.read_csv(d / "fp_B_runs.csv")
    c = pd.read_csv(d / "fp_C_runs.csv")
    allr = pd.concat([b, c[(c["lambda"] == 1) & c.h.isin([0, 1])]])
    g = allr.groupby(["h", "lambda", "t"]).N.mean()
    gp = allr.groupby(["h", "lambda", "t"]).sumP.mean()
    rows, curves = [], {}
    for (h, lam), s in g.groupby(level=[0, 1]):
        t = s.index.get_level_values(2).to_numpy()
        y = s.to_numpy() - 1
        c2 = onset_c2(t, gp.loc[(h, lam)].to_numpy())
        r = {"h": h, "lambda": lam, "c2": c2, "c2_over_l2": c2 / lam**2}
        for t0, t1 in [(1.0, 1.5), (1.5, 2.5), (2.0, 3.0)]:
            sl = slope(t, y, t0, t1)
            r[f"slope_{t0}_{t1}"] = sl
            r[f"slope_{t0}_{t1}_over_l2"] = sl / lam**2
        r["tstar_slope"] = r["slope_1.5_2.5"] / (2 * c2)
        r["tstar_exp1.5"] = local_exponent_crossing(t, y)
        for tt in [0.5, 1.0, 2.0, 3.0]:
            r[f"R_t{tt}"] = y[np.argmin(np.abs(t - tt))] / lam**2
        rows.append(r)
        curves[(h, lam)] = (t, y / lam**2)
    tab = pd.DataFrame(rows)
    return {"table": tab, "curves": curves, "lam0": tiny_lambda(d), "dir": d}


def tiny_lambda(d):
    """λ → 0 limit of (N − 1)/λ² and ΣP/λ² per (m, k, t) from the `pertcheck` runs (h = 0, λ = ±0.002, ±0.004):
    the ±λ average removes the odd orders (q = ±2 parts), Richardson (4 f(λ) − f(2λ))/3 the λ⁴ term. None if absent."""
    f = d / "fp_pertcheck_runs.csv"
    if not f.exists():
        return None
    r = pd.read_csv(f)
    r["t"] = r.t.round(6)

    def sym(lam, col, shift):
        a = r[np.isclose(r["lambda"], lam)].set_index(["m", "k", "t"])[col]
        b = r[np.isclose(r["lambda"], -lam)].set_index(["m", "k", "t"])[col]
        return (a + b - 2 * shift) / (2 * lam * lam)

    n = (4 * sym(0.002, "N", 1.0) - sym(0.004, "N", 1.0)) / 3
    p = (4 * sym(0.002, "sumP", 0.0) - sym(0.004, "sumP", 0.0)) / 3
    return pd.DataFrame({"N2": n, "dN2dt": p})


def test_pert(d):
    p = pd.read_csv(d / "fp_pert_runs.csv")
    g = p.groupby(["L", "t"])[["N2", "dN2dt", "W2", "W3"]].mean()
    return g


def plot_b(d, rb, gp, rc):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    for col, h in enumerate([0.0, 1.0]):
        a = ax[0, col]
        for lam in [0.25, 0.5, 0.75, 1.0]:
            t, y = rb["curves"][(h, lam)]
            a.plot(t, y, label=f"λ = {lam}")
        if h == 0.0:
            if gp is not None:
                s = gp.loc[16]
                a.plot(s.index, s.N2, "k--", label=r"$N_2$ (λ² order, L = 16)")
        a.set(xlabel="t", ylabel=r"$(N-1)/\lambda^2$", title=f"({'ab'[col]}) h = {h:g}")
        a.legend(fontsize=8)
    tab = rb["table"]
    for h, mk in [(0.0, "o"), (1.0, "s")]:
        s = tab[tab.h == h].sort_values("lambda")
        for key, ls in [("slope_1.5_2.5_over_l2", "-"), ("slope_2.0_3.0_over_l2", "--"), ("slope_1.0_1.5_over_l2", ":")]:
            ax[1, 0].plot(s["lambda"], s[key], mk + ls, label=f"h = {h:g}, {key.split('_over')[0][6:]}")
    ax[1, 0].set(xlabel="λ", ylabel=r"late slope / λ²", title="(c) slope of N over windows / λ²")
    ax[1, 0].legend(fontsize=7)
    for h, mk in [(0.0, "o"), (1.0, "s")]:
        s = tab[tab.h == h].sort_values("lambda")
        ax[1, 1].plot(s["lambda"], s.tstar_slope, mk + "-", label=f"h = {h:g}: slope/(2c₂)")
        ax[1, 1].plot(s["lambda"], s["tstar_exp1.5"], mk + "--", label=f"h = {h:g}: d ln(N−1)/d ln t = 1.5")
    lam = np.linspace(0.25, 1, 50)
    ax[1, 1].set(xlabel="λ", ylabel="t*", title="(d) crossover t² → linear")
    ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "fp_B_collapse.png", dpi=130)
    plt.close(fig)

    if gp is None:
        return
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    for Lp in gp.index.get_level_values(0).unique():
        s = gp.loc[Lp]
        ax[0, 0].plot(s.index, s.N2, label=f"L = {Lp}")
        ax[0, 1].plot(s.index, s.dN2dt, label=f"L = {Lp}")
        ax[1, 0].plot(s.index, s.W2, label=f"W₂, L = {Lp}")
        ax[1, 0].plot(s.index, 2 * s.W3, "--", label=f"2W₃, L = {Lp}")
    if rc is not None:
        for h, ls in [(0.0, ":"), (1.0, "-.")]:
            v = rc["table"].set_index("h").loc[h, "slope_1.5_2.5"]
            ax[0, 1].axhline(v, color="k", ls=ls, lw=1, label=f"exact λ = 1, h = {h:g}, slope 1.5–2.5")
    ax[0, 0].set(xlabel="t", ylabel=r"$N_2$", title="(a) λ² coefficient, h = 0")
    ax[0, 1].set(xlabel="t", ylabel=r"$dN_2/dt$", title="(b) golden-rule rate?")
    ax[1, 0].set(xlabel="t", title="(c) 2- and 3-flip weights (λ² order)")
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.legend(fontsize=7)
    s16 = gp.loc[16]
    for lam in [0.25, 0.5, 0.75]:
        t, y = rb["curves"][(0.0, lam)]
        n2 = np.interp(t, s16.index.to_numpy(), s16.N2.to_numpy())
        w = t > 0.1
        ax[1, 1].plot(t[w], y[w] / n2[w] - 1, label=f"λ = {lam}")
    if rb["lam0"] is not None:
        g0 = rb["lam0"].groupby("t").N2.mean()
        n2 = np.interp(g0.index.to_numpy(), s16.index.to_numpy(), s16.N2.to_numpy())
        w = g0.index.to_numpy() > 0.1
        ax[1, 1].plot(g0.index[w], g0.to_numpy()[w] / n2[w] - 1, "k:", label="λ = ±0.002, ±0.004 (Richardson)")
    ax[1, 1].set(xlabel="t", ylabel=r"$(N-1)/(\lambda^2 N_2) - 1$", title="(d) exact against λ² order, L = 16, h = 0")
    ax[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "fp_B_pert.png", dpi=130)
    plt.close(fig)


def print_b(rb, gp):
    print("\n=== Test B (λ scan; λ = 1 from C; 8 phases × sites 0, 4, 8, 12) ===")
    cols = ["h", "lambda", "c2", "c2_over_l2", "slope_1.0_1.5_over_l2", "slope_1.5_2.5_over_l2", "slope_2.0_3.0_over_l2",
            "tstar_slope", "tstar_exp1.5", "R_t0.5", "R_t1.0", "R_t2.0", "R_t3.0"]
    print(rb["table"][cols].round(4).to_string(index=False))
    if gp is None:
        return
    print("perturbative N₂ (h = 0), mean over 8 phases × 4 kick sites:")
    for Lp in gp.index.get_level_values(0).unique():
        s = gp.loc[Lp]
        t = s.index.to_numpy()
        vals = ", ".join(f"t={tt}: N2={s.N2.iloc[np.argmin(np.abs(t - tt))]:.4f} dN2/dt={s.dN2dt.iloc[np.argmin(np.abs(t - tt))]:.4f}" for tt in [0.5, 1, 1.5, 2, 2.5, 3])
        trend = slope(t, s.dN2dt.to_numpy(), 1.5, 3.0)
        print(f"   L = {Lp}: {vals}; d²N2/dt² over 1.5–3 = {trend:+.4f}; mean dN2/dt 2–3 = {s.dN2dt[win(t, 2, 3)].mean():.4f}")
    s16, s64 = gp.loc[16], gp.loc[64] if 64 in gp.index.get_level_values(0) else None
    if s64 is not None:
        t = s16.index.to_numpy()
        rel = np.abs(s16.N2.to_numpy() / np.where(t > 0, s64.N2.to_numpy(), 1.0) - 1)
        for thr in [0.01, 0.02, 0.05]:
            i = np.argmax((rel > thr) & (t > 0.1))
            print(f"   N2(L=16) departs from N2(L=64) by > {thr:.0%} at t = {t[i] if rel[i] > thr else np.nan}")
        s32 = gp.loc[32]
        rel = np.abs(s32.N2.to_numpy() / np.where(t > 0, s64.N2.to_numpy(), 1.0) - 1)
        i = np.argmax((rel > 0.01) & (t > 0.1))
        print(f"   N2(L=32) departs from N2(L=64) by > 1% at t = {t[i] if rel[i] > 0.01 else 'never (t ≤ 3)'}")
    s16 = gp.loc[16]
    for lam in [0.25, 0.5, 0.75]:
        t, y = rb["curves"][(0.0, lam)]
        n2 = np.interp(t, s16.index.to_numpy(), s16.N2.to_numpy())
        w = t > 0.1
        print(f"   exact (N−1)/λ² vs N2(L=16), λ = {lam}: max rel. dev {np.max(np.abs(y[w] / n2[w] - 1)):.3f}")
    lam0 = rb["lam0"]
    if lam0 is not None:
        q = pd.read_csv(rb["dir"] / "fp_pert_runs.csv")
        q = q[q.L == 16].assign(t=lambda x: x.t.round(6)).set_index(["m", "k", "t"])[["N2", "dN2dt"]]
        j = lam0.join(q, rsuffix="_pert", how="inner")
        dn = (j.N2 - j.N2_pert).abs() / (1 + j.N2_pert)
        dp = (j.dN2dt - j.dN2dt_pert).abs() / (1 + j.dN2dt_pert.abs())
        print(f"   check of N2 (L = 16, every m, k, t ≤ 3; exact runs at λ = ±0.002, ±0.004, Richardson): "
              f"max rel. dev N2 {dn.max():.1e}, dN2/dt {dp.max():.1e} over {len(j)} points")


# ---------------------------------------------------------------------------------------------------------------
# test C


def test_c(d, used, a_avg=None):
    c = pd.read_csv(d / "fp_C_runs.csv")
    g = c.groupby(["h", "t"]).N.mean()
    rows, per_phase = [], []
    windows = [(1.0, 1.5), (1.5, 2.5), (2.0, 3.0)]
    for h, s in g.groupby(level=0):
        t = s.index.get_level_values(1).to_numpy()
        y = s.to_numpy()
        r = {"h": h, "c2": onset_c2(t, c[c.h == h].groupby("t").sumP.mean().to_numpy())}
        for t0, t1 in windows:
            r[f"slope_{t0}_{t1}"] = slope(t, y, t0, t1)
        pm = c[c.h == h].groupby(["m", "t"]).N.mean()
        for t0, t1 in windows:
            xs, ys = [], []
            for m, sm in pm.groupby(level=0):
                tm = sm.index.get_level_values(1).to_numpy()
                phi = 2 * np.pi * m / 8
                tw = np.linspace(t0, t1, 201)
                xs.append(tau2(phi, h, tw).mean())
                ys.append(slope(tm, sm.to_numpy(), t0, t1))
                per_phase.append({"h": h, "m": m, "t0": t0, "t1": t1, "tau2_window": xs[-1], "slope": ys[-1]})
            xs, ys = np.array(xs), np.array(ys)
            kappa = (xs @ ys) / (xs @ xs)
            p = np.polyfit(xs, ys, 1)
            pred = np.polyval(p, xs)
            r2 = 1 - np.sum((ys - pred) ** 2) / np.sum((ys - ys.mean()) ** 2) if np.ptp(xs) > 1e-9 else np.nan
            r[f"kappa_{t0}_{t1}"] = kappa
            r[f"fit_{t0}_{t1}"] = f"{p[0]:.3f} tau2 + {p[1]:.3f}"
            r[f"R2_{t0}_{t1}"] = r2
            r[f"phase_spread_{t0}_{t1}"] = f"{ys.min():.3f}..{ys.max():.3f}"
        rows.append(r)
    tab = pd.DataFrame(rows)

    # size convergence at h = 1
    conv = {}
    t_a = None
    if a_avg is not None:
        t_a = a_avg.index.to_numpy()
        conv["A_L16"] = (t_a, a_avg.N.to_numpy())
    kd = ROOT / "data" / "kjma_sweep" / "kjma_plan_r0.125" / "kjma_damage.csv"
    if kd.exists():
        k = pd.read_csv(kd)
        for Lk in sorted(k.L.unique()):
            s = k[k.L == Lk].sort_values("age")
            conv[f"kjma_L{Lk}"] = (s.age.to_numpy(), s.D_z.to_numpy() / 2)
    sk = used / "single_kick_damage.csv"
    if sk.exists():
        k = pd.read_csv(sk)
        for Lk in sorted(k.L.unique()):
            s = k[k.L == Lk].sort_values("tau")
            conv[f"sk_L{Lk}"] = (s.tau.to_numpy(), s.D_mean.to_numpy() / 2)
    return {"table": tab, "per_phase": pd.DataFrame(per_phase), "g": g, "conv": conv}


def first_departure(conv, a, b, thr, tmax=3.0):
    ta, ya = conv[a]
    tb, yb = conv[b]
    t = np.round(np.arange(0.1, tmax + 1e-9, 0.1), 6)
    ra, rb_ = np.interp(t, ta, ya), np.interp(t, tb, yb)
    rel = np.abs(ra / rb_ - 1)
    i = np.argmax(rel > thr)
    return (t[i] if rel[i] > thr else np.inf), rel


def plot_c(d, rc):
    g, tab, pp, conv = rc["g"], rc["table"], rc["per_phase"], rc["conv"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    for h, s in g.groupby(level=0):
        ax[0, 0].plot(s.index.get_level_values(1), s.to_numpy(), label=f"h = {h:g}")
    ax[0, 0].set(xlabel="t", ylabel="N(t)", title="(a) λ = 1, mean over 8 phases × 4 sites")
    ax[0, 0].legend(fontsize=8)
    for key, mk in [("slope_1.0_1.5", "o-"), ("slope_1.5_2.5", "s-"), ("slope_2.0_3.0", "^-")]:
        ax[0, 1].plot(tab.h, tab[key], mk, label=key[6:].replace("_", "–"))
    k1 = tab.set_index("h").loc[1.0, "kappa_1.5_2.5"]
    ax[0, 1].axhline(4 * k1, color="k", ls=":", lw=1, label=f"κ⟨τ²⟩, κ(h=1) = {k1:.3f}, ⟨τ²⟩ = 4")
    ax[0, 1].axhline(2 * k1, color="k", ls="--", lw=1, label="same κ, rotating-wave τ² = 2")
    ax[0, 1].set(xlabel="h", ylabel="dN/dt", title="(b) slope against h")
    ax[0, 1].legend(fontsize=7)
    for h, mk in zip(sorted(pp.h.unique()), "osD^"):
        s = pp[(pp.h == h) & (pp.t0 == 1.5)]
        ax[1, 0].plot(s.tau2_window, s.slope, mk, label=f"h = {h:g}")
    ax[1, 0].set(xlabel="window-averaged τ² (1.5 ≤ t ≤ 2.5)", ylabel="slope of N per phase", title="(c) per-phase slope vs τ²")
    ax[1, 0].legend(fontsize=8)
    pairs = [("kjma_L16", "kjma_L24"), ("kjma_L20", "kjma_L24"), ("sk_L16", "sk_L24"), ("sk_L20", "sk_L24"), ("A_L16", "kjma_L16"), ("A_L16", "sk_L16")]
    for a_, b_ in pairs:
        if a_ in conv and b_ in conv:
            t = np.round(np.arange(0.1, 3.0 + 1e-9, 0.1), 6)
            _, rel = first_departure(conv, a_, b_, 1.0)
            ax[1, 1].semilogy(t, np.maximum(rel, 1e-6), label=f"{a_} / {b_}")
    ax[1, 1].axhline(0.01, color="k", ls=":", lw=1)
    ax[1, 1].set(xlabel="t", ylabel="|ratio − 1|", title="(d) size convergence of N at h = 1")
    ax[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(d / "fp_C_field.png", dpi=130)
    plt.close(fig)


def print_c(rc):
    print("\n=== Test C (λ = 1, h scan; 8 phases × sites 0, 4, 8, 12) ===")
    tab = rc["table"]
    print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    conv = rc["conv"]
    print("size convergence of N(t) at h = 1 (first t with |ratio − 1| above the threshold):")
    for a_, b_ in [("kjma_L16", "kjma_L24"), ("kjma_L20", "kjma_L24"), ("sk_L16", "sk_L24"), ("sk_L16", "sk_L20"),
                   ("sk_L20", "sk_L24"), ("A_L16", "kjma_L16"), ("A_L16", "sk_L16")]:
        if a_ in conv and b_ in conv:
            out = []
            for thr in (0.005, 0.01, 0.02):
                tt, rel = first_departure(conv, a_, b_, thr)
                out.append(f"{thr:.1%}: t = {tt:g}")
            _, rel = first_departure(conv, a_, b_, 1.0)
            print(f"   {a_} vs {b_}: " + ", ".join(out) + f"; max over t ≤ 3: {rel.max():.4f}")


def main():
    d, used = parse_args()
    summaries = {}
    ra = None
    if (d / "fp_A_runs.csv").exists():
        ra = test_a(d)
        plot_a(d, ra)
        print_a(ra)
        ra["fractions"].to_csv(d / "fp_summary_A_fractions.csv", index=False)
        ra["frac_t"].to_csv(d / "fp_summary_A_fraction_t.csv", index=False)
        ra["split"].to_csv(d / "fp_summary_A_split.csv", index=False)
        ra["phase_table"].to_csv(d / "fp_summary_A_phases.csv", index=False)
    rc = None
    if (d / "fp_C_runs.csv").exists():
        rc = test_c(d, used, ra["avg"] if ra else None)
        plot_c(d, rc)
        print_c(rc)
        rc["table"].to_csv(d / "fp_summary_C.csv", index=False)
        rc["per_phase"].to_csv(d / "fp_summary_C_per_phase.csv", index=False)
    gp = test_pert(d) if (d / "fp_pert_runs.csv").exists() else None
    if gp is not None:
        gp.reset_index().to_csv(d / "fp_summary_pert.csv", index=False)
    if (d / "fp_B_runs.csv").exists() and rc is not None:
        rb = test_b(d)
        plot_b(d, rb, gp, rc)
        print_b(rb, gp)
        rb["table"].to_csv(d / "fp_summary_B.csv", index=False)
    return summaries


if __name__ == "__main__":
    main()

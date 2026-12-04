"""Figures of the speed-limit study (data/speed_limit/, from `speed_limit` (Rust), speed_limit_lr_bounds.py and
speed_limit_ed.py). Writes lr_bounds_comparison.png, otoc_lightcones.png, otoc_vs_opnorm_scaling.png,
qsl_bounds_vs_actual.png and the velocity table velocities_summary.csv; checks v_LR >= v_op >= v_B and the scar
light cone of the free-spin limit (tests/speed_limit.rs)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from speed_limit_ed import crossing_times, front_velocity  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "speed_limit"
VARIANTS = ["uniform", "random_c", "uniform_dm", "random_c_dm"]
LABEL = {"uniform": "uniform", "random_c": "random $c$", "uniform_dm": "uniform + DM", "random_c_dm": "random $c$ + DM"}
COLOR = {"uniform": "#1f77b4", "random_c": "#ff7f0e", "uniform_dm": "#2ca02c", "random_c_dm": "#d62728"}
STATES = ["scar", "kicked_scar_t0", "kicked_scar_t5", "neel_x", "neel_z", "bulk", "tower_ghz"]
SCOLOR = dict(zip(STATES, ["#1f77b4", "#aec7e8", "#9467bd", "#ff7f0e", "#d62728", "#2ca02c", "#8c564b"]))
THETA = 0.1          # threshold of the commutator fronts (C and N/2)
THETA_SINGLET = 0.02  # threshold of the singlet front of one kick (as in the DM kick runs)

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7, "figure.dpi": 150})


def directional(field: np.ndarray, times: np.ndarray, rs_all: np.ndarray, centres: np.ndarray, theta: float,
                rmax: float) -> dict:
    """Front velocities v+ (r > 0) and v- (r < 0) of a (time x column) field: columns at signed positions `centres`,
    fit t_theta = t0 + |r| / v over 1 <= |r| <= rmax."""
    tc = crossing_times(field, times, theta)
    out = {}
    for d, sel in (("+", (centres >= 1) & (centres <= rmax)), ("-", (centres <= -1) & (centres >= -rmax))):
        v, n = front_velocity(tc[sel], np.abs(centres[sel]))
        out[d] = v
    return out

# ---------------------------------------------------------------- numerical velocities


def scar_velocities() -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        for f in sorted(OUT.glob(f"scar_cone_{v}_L*_tk*.csv")):
            df = pd.read_csv(f)
            l = int(df.L.iloc[0])
            for (alpha, tk), g in df.groupby(["alpha", "t_kick"]):
                times = np.sort(g.t.unique())
                rs = np.arange(-l // 2, l // 2)
                gmax = g.pivot(index="t", columns="r", values="Gmax").reindex(columns=rs).to_numpy()
                sing = g.pivot(index="t", columns="r", values="singlet").reindex(columns=rs).to_numpy()
                # bond (i0 + r, i0 + r + 1) sits at r + 1/2; the two bonds of the kicked site are at -1/2, +1/2
                vs = directional(gmax, times, rs, rs.astype(float), THETA, l // 2 - 1)
                vk = directional(sing, times, rs, rs + 0.5, THETA_SINGLET, l // 2 - 1)
                rows.append(dict(variant=v, L=l, alpha=alpha, t_kick=tk, v_scar_plus=vs["+"], v_scar_minus=vs["-"],
                                 v_kick_plus=vk["+"], v_kick_minus=vk["-"]))
    return pd.DataFrame(rows)


def otoc_typ_velocities() -> pd.DataFrame:
    rows = []
    for v in VARIANTS:
        f = OUT / f"otoc_typ_{v}_L14.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        l = 14
        rs = np.arange(-l // 2, l // 2)
        for pair, g in df.groupby("pair"):
            times = np.sort(g.t.unique())
            c = g.pivot(index="t", columns="r", values="C").reindex(columns=rs).to_numpy()
            for theta in (0.05, 0.1, 0.2):
                vv = directional(c, times, rs, rs.astype(float), theta, l // 2 - 1)
                rows.append(dict(variant=v, L=l, field=f"C_{pair}_typ", theta=theta, v_plus=vv["+"], v_minus=vv["-"]))
    return pd.DataFrame(rows)


def velocity_table() -> pd.DataFrame:
    lr = pd.read_csv(OUT / "lr_bounds.csv")
    ed = pd.read_csv(OUT / "ed_velocities.csv")
    sc = scar_velocities()
    sc.to_csv(OUT / "scar_cone_velocities.csv", index=False)
    typ = otoc_typ_velocities()
    typ.to_csv(OUT / "otoc_typ_velocities.csv", index=False)
    rows = []
    for v in VARIANTS:
        r = dict(variant=v)
        for kind in ("naive", "block", "split", "pauli"):
            sel = lr[(lr.variant == v) & lr.decomposition.str.startswith(kind)]
            r[f"vLR_{kind}"] = sel.v_LR.min()
            if not v.startswith("uniform"):
                r[f"vLR_{kind}_realization"] = sel.v_realization.min()
        r["vLR_best"] = min(r[f"vLR_{k}"] for k in ("block", "split", "pauli"))

        def edv(field, l, d, theta=THETA):
            s = ed[(ed.variant == v) & (ed.L == l) & (ed.field == field) & (ed.theta == theta) & (ed.direction == d)]
            return float(s.v.iloc[0]) if len(s) else np.nan

        for d, nm in (("+", "plus"), ("-", "minus")):
            r[f"v_op_{nm}"] = edv("N_max", 10, d, 0.01)
            r[f"v_op_theta0.1_{nm}"] = edv("N_max", 10, d)
            r[f"v_B_{nm}"] = edv("C_rms", 12, d)
            r[f"v_B_zz_{nm}"] = edv("C_zz", 12, d)
            s = typ[(typ.variant == v) & (typ.field == "C_zz_typ") & (typ.theta == THETA)] if len(typ) else typ
            r[f"v_B_zz_L14_{nm}"] = float(s[f"v_{nm}"].iloc[0]) if len(s) else np.nan
            for tk in (0, 5):
                s = sc[(sc.variant == v) & (sc.L == 16) & (sc.alpha == "z") & (sc.t_kick == tk)]
                r[f"v_scar_tk{tk}_{nm}"] = float(s[f"v_scar_{nm}"].iloc[0]) if len(s) else np.nan
                r[f"v_kick_tk{tk}_{nm}"] = float(s[f"v_kick_{nm}"].iloc[0]) if len(s) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "velocities_summary.csv", index=False)
    return t

# ---------------------------------------------------------------- figure 1


def fig_lr(vt: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axes[0]
    kinds = ["naive", "block", "split", "pauli"]
    w = 0.2
    for i, v in enumerate(VARIANTS):
        r = vt[vt.variant == v].iloc[0]
        vals = [r[f"vLR_{k}"] for k in kinds]
        ax.bar(np.arange(4) + (i - 1.5) * w, vals, w, color=COLOR[v], label=LABEL[v])
        if not v.startswith("uniform"):
            real = [r[f"vLR_{k}_realization"] for k in kinds]
            ax.scatter(np.arange(4) + (i - 1.5) * w, real, marker="_", s=60, color="k", zorder=3,
                       label="seed-1 ring ($L=20$)" if i == 1 else None)
    ax.set_xticks(range(4), ["naive\n(unshifted)", "4-site\nblock", "split\nterms", "Pauli\nstrings"])
    ax.set_ylabel(r"Lieb–Robinson bound $v_{LR}$")
    ax.set_ylim(100, 220)
    ax.set_title("(a) rigorous bounds (random $c$: worst case $c=1.5$)")
    ax.legend(loc="upper right", ncol=1)
    ax = axes[1]
    quants = [("v_op", r"$v_{op}$ ($N/2>0.01$, $L=10$)"), ("v_op_theta0.1", r"$v_{op}$ ($N/2>0.1$, $L=10$)"),
              ("v_B", r"$v_B$ ($C_{rms}>0.1$, $L=12$)"), ("v_B_zz_L14", r"$v_B$ ($C_{zz}>0.1$, $L=14$ typ.)"),
              ("v_scar_tk0", r"$v_{scar}$ ($G>0.1$, $t_k=0$)"), ("v_scar_tk5", r"$v_{scar}$ ($t_k=5$)"),
              ("v_kick_tk0", r"$v_{kick}$ ($\langle R\rangle>0.02$, $t_k=0$)"), ("v_kick_tk5", r"$v_{kick}$ ($t_k=5$)")]
    for i, v in enumerate(VARIANTS):
        r = vt[vt.variant == v].iloc[0]
        x = np.arange(len(quants)) + (i - 1.5) * 0.18
        ax.scatter(x, [r[f"{q}_plus"] for q, _ in quants], marker="^", color=COLOR[v], s=18,
                   label=LABEL[v] if i == 0 else None)
        ax.scatter(x, [r[f"{q}_minus"] for q, _ in quants], marker="v", color=COLOR[v], s=18, facecolors="none")
    ax.scatter([], [], marker="^", color="gray", label="$+r$")
    ax.scatter([], [], marker="v", color="gray", facecolors="none", label="$-r$")
    for v in VARIANTS:
        ax.scatter([], [], marker="s", color=COLOR[v], label=LABEL[v])
    ax.set_xticks(range(len(quants)), [q for _, q in quants], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("front velocity (sites / unit $t$)")
    for v in VARIANTS:
        ax.axhline(vt[vt.variant == v].iloc[0].vLR_best, color=COLOR[v], ls="--", lw=0.8)
    ax.set_title("(b) measured fronts; dashed: best $v_{LR}$")
    h, lab = ax.get_legend_handles_labels()
    keep = [i for i, x in enumerate(lab) if x in ("$+r$", "$-r$") or x in LABEL.values()]
    seen = set()
    hh, ll = [], []
    for i in keep:
        if lab[i] not in seen:
            seen.add(lab[i])
            hh.append(h[i])
            ll.append(lab[i])
    ax.legend(hh, ll, fontsize=6, ncol=2, loc="center right")
    ax.set_yscale("log")
    ax.set_ylim(1, 400)
    fig.tight_layout()
    fig.savefig(OUT / "lr_bounds_comparison.png")
    plt.close(fig)

# ---------------------------------------------------------------- figure 2


def commutator_file(v: str, l: int):
    """The fine-grid ED commutators (t <= 0.6, dt = 0.02; `speed_limit_ed.py --fine`) where they exist."""
    fine = OUT / f"ed_commutator_fine_{v}_L{l}.csv"
    return fine if fine.exists() else OUT / f"ed_commutator_{v}_L{l}.csv"


def c_rms(df: pd.DataFrame, l: int):
    rs = np.arange(-l // 2, l // 2)
    mats = [g.pivot(index="t", columns="r", values="C").reindex(columns=rs).to_numpy()
            for _, g in df.groupby(["alpha", "beta"])]
    times = np.sort(df.t.unique())
    return times, rs, np.sqrt(np.mean([m**2 for m in mats], axis=0))


def fig_lightcones(vt: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey=True)
    for ax, v in zip(axes.flat, VARIANTS):
        df = pd.read_csv(commutator_file(v, 12))
        times, rs, c = c_rms(df, 12)
        im = ax.pcolormesh(rs, times, c, shading="nearest", cmap="magma", vmin=0, vmax=c.max())
        cs = ax.contour(rs, times, c, levels=[0.01, 0.1], colors=["w", "c"], linewidths=0.9)
        ax.clabel(cs, fmt={0.01: "0.01", 0.1: "0.1"}, fontsize=6)
        r = vt[vt.variant == v].iloc[0]
        tt = np.linspace(0, times[-1], 50)
        for vb, sgn in ((r.v_B_plus, 1), (r.v_B_minus, -1)):
            # fitted line through the theta = 0.1 crossings: r = v (t - t0)
            ed = crossing_times(c, times, THETA)
            sel = (sgn * rs >= 1) & (sgn * rs <= 5) & ~np.isnan(ed)
            if sel.sum() >= 2 and np.isfinite(vb):
                t0 = np.mean(ed[sel] - np.abs(rs[sel]) / vb)
                ax.plot(sgn * vb * (tt - t0), tt, "g--", lw=1)
        f14 = OUT / f"otoc_typ_{v}_L14.csv"
        if f14.exists():
            d = pd.read_csv(f14)
            d = d[d.pair == "zz"]
            r14 = np.arange(-7, 7)
            m = d.pivot(index="t", columns="r", values="C").reindex(columns=r14)
            ax.contour(r14, m.index.to_numpy(), m.to_numpy(), levels=[THETA], colors="lime", linewidths=1.0,
                       linestyles=":")
        ax.set_xlim(-6, 5)
        ax.set_ylim(0, min(times[-1], 0.6))
        ax.set_title(f"{LABEL[v]}: $v_B^+={r.v_B_plus:.2f}$, $v_B^-={r.v_B_minus:.2f}$")
        fig.colorbar(im, ax=ax, label=r"$C_{rms}(r,t)$", shrink=0.85)
    for ax in axes[1]:
        ax.set_xlabel("$r = j - i_0$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$t$")
    axes[0, 0].plot([], [], "w-", label="$C_{rms}=0.01$")
    axes[0, 0].plot([], [], "c-", label="$C_{rms}=0.1$")
    axes[0, 0].plot([], [], "g--", label=r"$\pm v_B$ fit")
    axes[0, 0].plot([], [], color="lime", ls=":", label="$C_{zz}=0.1$, $L=14$ typ.")
    axes[0, 0].legend(loc="upper left", fontsize=6, framealpha=0.6)
    fig.suptitle(r"Infinite-temperature OTOC $C_{rms}(r,t)$, ED $L=12$ (RMS over $\alpha,\beta\in\{x,y,z\}$)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "otoc_lightcones.png")
    plt.close(fig)

# ---------------------------------------------------------------- figure 3


def front_times(times, rs, field, theta):
    return crossing_times(field, times, theta)


def fig_scaling(vt: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8))
    v = "random_c_dm"
    # (a) theta = 0.1 contours of N_max/2 and C_rms for every L (one variant)
    ax = axes[0, 0]
    cmap = plt.get_cmap("viridis")
    sizes = [6, 8, 10, 12]
    for k, l in enumerate(sizes):
        df = pd.read_csv(commutator_file(v, l))
        times, rs, c = c_rms(df, l)
        col = cmap(k / (len(sizes)))
        ax.contour(rs, times, c, levels=[THETA], colors=[col], linestyles="--", linewidths=1)
        if "N" in df and df.N.notna().any():
            n = np.max([g.pivot(index="t", columns="r", values="N").reindex(columns=rs).to_numpy()
                        for _, g in df.groupby(["alpha", "beta"])], axis=0) / 2
            ax.contour(rs, times, n, levels=[THETA], colors=[col], linewidths=1.2)
        ax.plot([], [], color=col, label=f"$L={l}$")
    f14 = OUT / f"otoc_typ_{v}_L14.csv"
    if f14.exists():
        d = pd.read_csv(f14)
        d = d[d.pair == "zz"]
        r14 = np.arange(-7, 7)
        m = d.pivot(index="t", columns="r", values="C").reindex(columns=r14)
        ax.contour(r14, m.index.to_numpy(), m.to_numpy(), levels=[THETA], colors=[cmap(0.95)], linestyles=":")
        ax.plot([], [], color=cmap(0.95), ls=":", label="$L=14$ $C_{zz}$ typ.")
    ax.plot([], [], "k-", label=r"$N_{max}/2=0.1$")
    ax.plot([], [], "k--", label=r"$C_{rms}=0.1$")
    ax.set_xlabel("$r$")
    ax.set_ylabel("$t$")
    ax.set_ylim(0, 0.5)
    ax.set_title(f"(a) fronts, {LABEL[v]}")
    ax.legend(fontsize=6, loc="upper center", ncol=2)
    # (b) arrival time against r with linear fits (uniform)
    ax = axes[0, 1]
    v = "uniform"
    specs = [(10, "N", "N_max/2, $L=10$", "s", "C0"), (12, "C", "$C_{rms}$, $L=12$", "o", "C1"),
             (14, "typ", "$C_{zz}$, $L=14$ typ.", "^", "C2"), (16, "scar", "scar $G_{max}$, $L=16$, $t_k=0$", "D", "C3")]
    for l, kind, lab, mk, col in specs:
        if kind in ("N", "C"):
            df = pd.read_csv(commutator_file(v, l))
            times, rs, c = c_rms(df, l)
            if kind == "N":
                c = np.max([g.pivot(index="t", columns="r", values="N").reindex(columns=rs).to_numpy()
                            for _, g in df.groupby(["alpha", "beta"])], axis=0) / 2
        elif kind == "typ":
            f = OUT / f"otoc_typ_{v}_L14.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            d = d[d.pair == "zz"]
            rs = np.arange(-7, 7)
            m = d.pivot(index="t", columns="r", values="C").reindex(columns=rs)
            times, c = m.index.to_numpy(), m.to_numpy()
        else:
            d = pd.read_csv(OUT / f"scar_cone_{v}_L16_tk0.csv")
            d = d[d.alpha == "z"]
            rs = np.arange(-8, 8)
            m = d.pivot(index="t", columns="r", values="Gmax").reindex(columns=rs)
            times, c = m.index.to_numpy(), m.to_numpy()
        tc = crossing_times(c, times, THETA)
        sel = (rs >= 1) & (rs <= l // 2 - 1) & ~np.isnan(tc)
        ax.plot(rs[sel], tc[sel], mk, color=col, ms=4, label=lab)
        if sel.sum() >= 2:
            p = np.polyfit(rs[sel], tc[sel], 1)
            x = np.linspace(0, rs[sel].max(), 10)
            ax.plot(x, np.polyval(p, x), "-", color=col, lw=0.8)
            ax.text(rs[sel].max() + 0.1, tc[sel].max(), f"v={1 / p[0]:.1f}", fontsize=6, color=col)
    ax.set_xlabel("$r$ ($>0$)")
    ax.set_ylabel(r"arrival time $t_\theta(r)$, $\theta=0.1$")
    ax.set_title(f"(b) arrival times, {LABEL[v]}")
    ax.legend(fontsize=6)
    # (c) asymmetry v+ - v-
    ax = axes[1, 0]
    x = np.arange(len(VARIANTS))
    qs = [("v_B", r"OTOC $v_B$ ($L=12$)"), ("v_op_theta0.1", r"$v_{op}$ ($L=10$)"), ("v_scar_tk0", r"scar $G$, $t_k=0$"),
          ("v_scar_tk5", r"scar $G$, $t_k=5$"), ("v_kick_tk0", r"singlet, $t_k=0$"), ("v_kick_tk5", r"singlet, $t_k=5$")]
    for i, (q, lab) in enumerate(qs):
        vals = [vt[vt.variant == v].iloc[0][f"{q}_plus"] - vt[vt.variant == v].iloc[0][f"{q}_minus"] for v in VARIANTS]
        ax.bar(x + (i - 2.5) * 0.13, vals, 0.13, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x, [LABEL[v].replace(" + ", "\n+ ") for v in VARIANTS], fontsize=7)
    ax.set_ylabel("$v^+ - v^-$")
    ax.set_title("(c) directional asymmetry")
    ax.legend(fontsize=6, ncol=2)
    # (d) VDLE
    ax = axes[1, 1]
    vd = pd.read_csv(OUT / "ed_vdle.csv")
    for v in VARIANTS:
        for d, ls in (("+", "-"), ("-", "--")):
            s = vd[(vd.variant == v) & (vd.L == 12) & (vd.direction == d)]
            ax.plot(s.v, s.lam, ls, color=COLOR[v], label=f"{LABEL[v]} ${d}r$" if d == "+" else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("$v$")
    ax.set_ylabel(r"$\lambda(v) = t^{-1}\ln C_{rms}(vt,t)$")
    ax.set_title(r"(d) VDLE, $L=12$ (dashed: $-r$)")
    ax.set_ylim(-25, 5)
    ax.set_xlim(0, 40)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "otoc_vs_opnorm_scaling.png")
    plt.close(fig)

# ---------------------------------------------------------------- figure 4


def qsl_table() -> pd.DataFrame:
    ed = pd.read_csv(OUT / "ed_qsl_summary.csv")
    rust = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("qsl_summary_*_L*.csv"))])
    rust = rust[rust.L > 12][["L", "variant", "state", "E", "dE", "E0", "Emax"]]
    return pd.concat([ed, rust], ignore_index=True)


def fig_qsl():
    q = qsl_table()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    ax = axes[0, 0]
    v = "random_c"
    for s in STATES:
        d = q[(q.variant == v) & (q.state == s)].sort_values("L")
        ax.plot(d.L, d.dE / np.sqrt(d.L), "o-", color=SCOLOR[s], ms=3, label=s)
    for vv in VARIANTS:
        d = q[(q.variant == vv) & (q.state == "scar")].sort_values("L")
        ax.plot(d.L, (d.Emax - d.E0) / (2 * d.L), "k" + {"uniform": "-", "random_c": "--", "uniform_dm": ":",
                                                          "random_c_dm": "-."}[vv], lw=1,
                label=f"$(E_{{max}}-E_0)/2L$ {LABEL[vv]}")
    ax.set_xlabel("$L$")
    ax.set_ylabel(r"$\Delta E/\sqrt{L}$")
    ax.set_title(r"(a) energy spread ({}; scar: $h/2$)".format(LABEL[v]))
    ax.legend(fontsize=5.5, ncol=2)
    # (b) F(t) against cos^2(dE t)
    ax = axes[0, 1]
    tr = pd.read_csv(OUT / "ed_qsl_traces_random_c_L12.csv")
    summ = q[(q.variant == "random_c") & (q.L == 12)]
    for s in STATES:
        d = tr[tr.state == s]
        de = float(summ[summ.state == s].dE.iloc[0])
        ax.plot(d.t, d.F, color=SCOLOR[s], lw=1, label=s)
        t = d.t.to_numpy()
        mt = np.where(de * t < np.pi / 2, np.cos(de * t) ** 2, 0)
        ax.plot(t, mt, ":", color=SCOLOR[s], lw=1)
    ax.set_xlim(0, 1.5)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.1)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$F(t)$")
    ax.set_title(r"(b) $F(t)$ vs MT $\cos^2(\Delta E\,t)$ (dotted), random $c$, $L=12$")
    ax.legend(fontsize=5.5, ncol=2)
    # (c) bounds at L = pi/4 against t_half
    ax = axes[1, 0]
    e = pd.read_csv(OUT / "ed_qsl_summary.csv")
    for col, mk, lab in (("tau_MT_half", "o", "MT"), ("tau_ML_half", "s", "ML"), ("tau_ML_dual_half", "^", "ML dual")):
        ax.scatter(e.t_half, e[col], marker=mk, s=10, c=[SCOLOR[s] for s in e.state], alpha=0.7, label=lab,
                   edgecolors="none")
    lim = [0.03, 3]
    ax.plot(lim, lim, "k-", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(1e-3, 3)
    ax.set_xlabel(r"actual $t_{1/2}$ ($F=1/2$)")
    ax.set_ylabel(r"bound $\tau(\pi/4)$")
    ax.set_title(r"(c) bounds to $\mathcal{L}=\pi/4$, $L=4\ldots12$, 4 variants")
    h = [plt.Line2D([], [], marker=m, ls="", color="gray", label=l) for m, l in (("o", "MT"), ("s", "ML"), ("^", "ML dual"))]
    h += [plt.Line2D([], [], marker="o", ls="", color=SCOLOR[s], label=s, ms=4) for s in STATES]
    ax.legend(handles=h, fontsize=5.5, ncol=2)
    # (d) tau_QSL_perp against t_min, per variant
    ax = axes[1, 1]
    for vv in VARIANTS:
        d = e[e.variant == vv]
        ax.scatter(d.t_min, d.tau_QSL_perp, s=12, color=COLOR[vv], label=LABEL[vv], alpha=0.75, edgecolors="none")
    ax.plot(lim, lim, "k-", lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.03, 4)
    ax.set_ylim(0.03, 4)
    ax.set_xlabel(r"actual $t_{min}$ (first minimum of $F$)")
    ax.set_ylabel(r"$\tau_{QSL}^\perp = \max(\tau_{MT},\tau_{ML},\tau_{ML}^*)$")
    ax.set_title(r"(d) orthogonality bound vs first fidelity minimum")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "qsl_bounds_vs_actual.png")
    plt.close(fig)


def checks(vt: pd.DataFrame):
    """Rigorous orderings: v_LR (best bound) above every measured front; N/2 >= C pointwise, so at equal L and theta
    the operator-norm front arrives no later than the Frobenius one at every r (arrival times, not fitted slopes)."""
    for _, r in vt.iterrows():
        meas = [r[c] for c in vt.columns if c.startswith(("v_op", "v_B", "v_scar", "v_kick")) and np.isfinite(r[c])]
        assert r.vLR_best >= max(meas), (r.variant, r.vLR_best, max(meas))
    for v in VARIANTS:
        for l in (6, 8, 10):
            df = pd.read_csv(OUT / f"ed_commutator_{v}_L{l}.csv")
            assert (df.N / 2 >= df.C - 1e-10).all(), (v, l)
            times, rs, c = c_rms(df, l)
            n = np.max([g.pivot(index="t", columns="r", values="N").reindex(columns=rs).to_numpy()
                        for _, g in df.groupby(["alpha", "beta"])], axis=0) / 2
            cmax = np.max([g.pivot(index="t", columns="r", values="C").reindex(columns=rs).to_numpy()
                           for _, g in df.groupby(["alpha", "beta"])], axis=0)
            for theta in (0.01, 0.05, 0.1, 0.2):
                tn, tc = crossing_times(n, times, theta), crossing_times(cmax, times, theta)
                ok = ~np.isnan(tc)
                assert np.all(~np.isnan(tn[ok])) and np.all(tn[ok] <= tc[ok] + 1e-12), (v, l, theta)
    q = pd.read_csv(OUT / "ed_qsl_summary.csv")
    s = q[q.state == "scar"]
    assert np.allclose(s.dE, np.sqrt(s.L) / 2, atol=1e-10)
    print("checks: v_LR >= every measured front; N/2 >= C and t_theta(N/2) <= t_theta(C_max) at every r "
          "(L = 6, 8, 10); scar dE = h sqrt(L)/2")
    for _, r in vt.iterrows():
        print(f"  {r.variant:12s} v_LR {r.vLR_best:7.2f}  v_op(0.1) {r['v_op_theta0.1_plus']:.2f}/"
              f"{r['v_op_theta0.1_minus']:.2f}  v_B {r.v_B_plus:.2f}/{r.v_B_minus:.2f}  (+r/-r)")


def main():
    vt = velocity_table()
    pd.set_option("display.width", 250)
    print(vt.T.to_string())
    checks(vt)
    fig_lr(vt)
    fig_lightcones(vt)
    fig_scaling(vt)
    fig_qsl()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()

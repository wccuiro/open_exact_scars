#!/usr/bin/env python3
"""Flip-parity pulse after one σᶻ kick on the scar state (`flip_production evolve --pulse`, data in data/flip_production/).

    python plot_scripts/flip_parity_pulse.py [dir]

Runs fp_pulse_L<L>_runs.csv (h = 1, λ = 1 and 0.5, 8 phases × 4 kick sites, random c seed 1): at t_p every run splits
into the control and a copy with (−1)^N = Π_j m̂(t_p)·σ_j applied. The pulse keeps every n_j and ⟨R_j⟩ and reverses the
q = ±1 production, so J = dN/dt jumps from J_odd + J_even to −J_odd + J_even. All quantities are averages over the 32
runs of one (L, λ): J_c, J_p (control, pulsed), ratio J_p/J_c, deficit ΔN = N_c − N_p.

Predictions written down before the run (council session 5, OPUS round 2):
  Born (coherent single emission, L = 40, uniform c, 16 phases, λ-independent clock): J_p < 0 for 0.40 – 0.50, within
  10 % of J_c after 0.7 – 1.0, overshoot 1.3 – 1.9×, deficit peak near t − t_p ≈ 1, healed to 20 % of the peak by 2.5;
  kinetic (coherences slaved to the occupations): back within t* = 0.43 (λ = 1), 0.76 (λ = 0.5), no overshoot,
  permanent deficit ≈ 2 J_odd t* ≈ 1.2, 1.6; coherent relay: every time doubles from λ = 1 to λ = 0.5.
Null model added here ("same N"): a system that is only delayed, J_p(t) = J_c(t′) with N_c(t′) = N_p(t). It needs no
parameter and is what a kinetic description with N as its only variable gives once the coherences have re-slaved.
Border time: the averaged control ⟨R⟩ on the bond farthest from the kick (|r| = L/2 − 1/2) exceeds 0.02.

Writes fp_pulse.png (2 × 2: ratio and deficit for λ = 1, 0.5) and fp_pulse_summary.csv in the data folder.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {16: "#2a78d6", 20: "#eb6834", 24: "#1baf7a"}
INK, MUTED = "#3d3d3a", "#8a8980"
BORDER_R = 0.02

# OPUS round 2 (r2_p2_pulse_born_out.txt), pulse at t_p = 1: t − t_p, J_p/J_c, deficit in units of λ². The printed
# t − t_p = 0 ratio (+0.05) is a centred difference across the pulse; the exact value there is −1 and is left out.
BORN = np.array([
    [0.25, -0.48, 2.546], [0.50, 0.16, 5.190], [0.75, 0.53, 6.182], [1.00, 1.03, 6.653], [1.25, 1.31, 6.417],
    [1.50, 1.65, 5.505], [1.75, 1.81, 4.682], [2.00, 1.92, 3.350], [2.25, 1.93, 2.489], [2.50, 1.90, 1.327],
])
KINETIC = {1.0: (0.43, 1.2), 0.5: (0.76, 1.6)}  # (t*, permanent deficit)


def first_crossing(s, y, level, start=0.0):
    """First s ≥ start with y ≥ level (linear interpolation), NaN if none."""
    for i in range(1, len(s)):
        if s[i] >= start and y[i - 1] < level <= y[i]:
            return s[i - 1] + (level - y[i - 1]) * (s[i] - s[i - 1]) / (y[i] - y[i - 1])
    return np.nan


def load(d, l):
    """Averages of one size, or None while its run is still writing (empty file, or runs not yet at the last t)."""
    path = d / f"fp_pulse_L{l}_runs.csv"
    if path.stat().st_size < 200:
        return None
    runs = pd.read_csv(path)
    ctrl = runs[runs.pulsed == 0]
    if (ctrl.t == ctrl.t.max()).sum() < (ctrl.t == 0).sum() or ctrl.groupby(["lambda", "m", "k"]).ngroups < 64:
        return None
    runs["odd"] = runs.P_lin + runs.P_c1
    avg = runs.groupby(["lambda", "pulsed", "t"])[["N", "sumP", "odd", "P_c2"]].mean().reset_index()
    bonds = pd.read_csv(d / f"fp_pulse_L{l}_bonds.csv", usecols=["lambda", "t", "r_bond", "R", "pulsed"])
    far = bonds[(bonds.pulsed == 0) & np.isclose(np.abs(bonds.r_bond), l / 2 - 0.5)].groupby(["lambda", "t"]).R.mean()
    return avg, far, runs.t_pulse.iloc[0]


def analyse(avg, far, tp, lam):
    c = avg[(avg["lambda"] == lam) & (avg.pulsed == 0)].set_index("t").sort_index()
    p = avg[(avg["lambda"] == lam) & (avg.pulsed == 1)].set_index("t").sort_index()
    t = p.index.to_numpy()
    s = t - tp
    jc, jp = c.sumP.loc[t].to_numpy(), p.sumP.to_numpy()
    deficit = c.N.loc[t].to_numpy() - p.N.to_numpy()
    # same-N null model: J_c at the control time where N_c equals N_p (N_c increases monotonically)
    nc_all, jc_all, t_all = c.N.to_numpy(), c.sumP.to_numpy(), c.index.to_numpy()
    assert np.all(np.diff(nc_all) > 0), "N_c not monotonic"
    t_same = np.interp(p.N.to_numpy(), nc_all, t_all, left=np.nan, right=np.nan)
    j_same = np.interp(t_same, t_all, jc_all)
    f = far.loc[lam]
    border = f[f > BORDER_R].index.min() - tp
    ratio = jp / jc
    i_peak = int(np.nanargmax(deficit))
    i_over = int(np.argmax(ratio))
    row = {
        "lambda": lam, "J_before": jc[0], "J_after": jp[0], "J_odd": c.odd.loc[tp], "J_even": c.P_c2.loc[tp],
        "N_tp": c.N.loc[tp], "s_zero": first_crossing(s, jp, 0.0), "s_within10": first_crossing(s, ratio, 0.9),
        "ratio_max": ratio[i_over], "s_ratio_max": s[i_over], "deficit_max": deficit[i_peak], "s_deficit_max": s[i_peak],
        "deficit_end": deficit[-1], "s_end": s[-1], "s_border": border,
    }
    # values at the border time (last time before the ring is filled)
    if np.isfinite(border):
        row["deficit_at_border"] = np.interp(border, s, deficit)
    return s, ratio, deficit, j_same / jc, row


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "flip_production"
    data = {}
    for f in sorted(d.glob("fp_pulse_L*_runs.csv")):
        l = int(f.stem.split("_L")[1].split("_")[0])
        loaded = load(d, l)
        if loaded is None:
            print(f"L = {l}: incomplete, left out")
        else:
            data[l] = loaded
    sizes = sorted(data)
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    rows = []
    for col, lam in enumerate((1.0, 0.5)):
        a_r, a_d = ax[0, col], ax[1, col]
        for l in sizes:
            avg, far, tp = data[l]
            s, ratio, deficit, same_n, row = analyse(avg, far, tp, lam)
            rows.append({"L": l, **row})
            color = COLORS.get(l, INK)
            a_r.plot(s, ratio, color=color, lw=2, label=f"L = {l}")
            a_r.plot(s, same_n, color=color, lw=1.2, ls=":", label=f"L = {l}: control at the same N")
            a_d.plot(s, deficit, color=color, lw=2, label=f"L = {l}")
            for a in (a_r, a_d):
                if np.isfinite(row["s_border"]):
                    a.axvline(row["s_border"], color=color, lw=0.8, ls="--", alpha=0.8)
        a_r.plot(BORN[:, 0], BORN[:, 1], "o", ms=5, color=MUTED, mfc="none", label="Born (predicted)")
        t_star, plateau = KINETIC[lam]
        a_r.plot([0, t_star, 2.5], [-1, 1, 1], color=MUTED, lw=1, ls="-.", label="kinetic (predicted, schematic)")
        peak = max(r["deficit_max"] for r in rows if r["lambda"] == lam)
        a_d.plot(BORN[:, 0], BORN[:, 2] / BORN[:, 2].max() * peak, "o", ms=5, color=MUTED, mfc="none",
                 label="Born shape (scaled to the measured peak)")
        a_d.axhline(plateau, color=MUTED, lw=1, ls="-.", label="kinetic permanent deficit (predicted)")
        a_r.axhline(1, color=MUTED, lw=0.6)
        a_r.axhline(0, color=MUTED, lw=0.6)
        a_r.set_title(f"λ = {lam:g}: production after the pulse", color=INK, fontsize=11)
        a_d.set_title(f"λ = {lam:g}: flips lost to the pulse", color=INK, fontsize=11)
        a_r.set_ylabel(r"$J_{\rm pulse}/J_{\rm ctrl}$")
        a_d.set_ylabel(r"$N_{\rm ctrl}-N_{\rm pulse}$")
        a_d.set_xlabel(r"$t-t_p$")
        a_r.set_ylim(-1.15, 2.1)
        a_d.set_ylim(0, max(1.75, plateau + 0.15))
    for a in ax.flat:
        a.grid(color="#e8e7e2", lw=0.6)
        a.tick_params(colors=INK, labelsize=9)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax[0, 0].legend(fontsize=7.5, frameon=False, loc="lower right")
    ax[1, 0].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.5, 0.005, "dashed vertical lines: border bond of that L reached (control ⟨R⟩ > 0.02); "
             "h = 1, t_p = 1, 8 phases × 4 kick sites", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(d / "fp_pulse.png", dpi=130)
    out = pd.DataFrame(rows)
    out.to_csv(d / "fp_pulse_summary.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

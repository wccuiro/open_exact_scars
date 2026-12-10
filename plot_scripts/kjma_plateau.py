"""Why the singlet kernel grows at half the rate of the m_perp kernel: one kick at phase 0, front and plateau.

MPS run of julia/single_kick_mps.jl (torch_f32, L = 48, sigma^z kick on site 24 of |->^L at t = 0, dt = 0.1, h = 1,
chi = 2048, converged to 1 % against chi = 1024 for tau < 5.3). Per window of the observable, damage 0 on the scar, 1 at
infinite temperature, 2 on a flipped window:
  m_perp   d_j = 1 - m_j . m_ref(tau)  per site,  m_ref = (-cos tau, -sin tau),  K_perp = 2 sum_j d_j
  singlet  4 <R_{j,j+1}>               per bond,                                 K_R    = 2 sum_j 4 <R_j>
Panels: (a) the two profiles at tau = 1 ... 5 against the distance from the kicked site; (b) their sums against tau with
the straight lines over TAU_FIT (slope of the sum = b/2); (c) inside the damaged core (|r| <= 3): d, the local transverse
length |m_perp,j|, 4<R> and the neighbour alignment <sigma_j . sigma_j+1> = 1 - 4<R>.

Usage: python plot_scripts/kjma_plateau.py [profile_dir]   (default data/single_kick_mps/torch_f32)
Writes kjma_plateau.png in that folder and prints the numbers quoted in the notes (Sec. sec:kjma-velocity).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "single_kick_mps" / "torch_f32"
FILE = "profile_L48_m0_chi2048.csv"
KICK = 24
TAUS = (1, 2, 3, 4, 5)
TAU_FIT = (2.0, 5.2)   # inside the converged window tau < 5.3 of both observables
TAU_MAX = 5.2
CORE = 3


def main():
    d = pd.read_csv(DIR / FILE)
    d = d[d.t <= TAU_MAX + 1e-9].copy()
    d["r"] = d.site - KICK
    d["dmg"] = 1 + d.mx * np.cos(d.t) + d.my * np.sin(d.t)
    d["perp"] = np.hypot(d.mx, d.my)
    d["r4"] = 4 * d.R            # bond (site, site + 1); the last bond of the open chain is NaN
    taus = np.sort(d.t.unique())
    sums = d.groupby("t").agg(dmg=("dmg", "sum"), r4=("r4", "sum")).reindex(taus)
    core = d[d.r.abs() <= CORE].groupby("t").agg(dmg=("dmg", "mean"), perp=("perp", "mean"), r4=("r4", "mean"))
    fit = (taus >= TAU_FIT[0] - 1e-9) & (taus <= TAU_FIT[1] + 1e-9)
    slope = {k: np.polyfit(taus[fit], sums[k].to_numpy()[fit], 1) for k in ("dmg", "r4")}
    for k, name in (("dmg", "m_perp sum d_j"), ("r4", "singlet sum 4<R>")):
        print(f"{name}: slope over tau = {TAU_FIT[0]:g} - {TAU_FIT[1]:g}: {slope[k][0]:.3f} (b = {2 * slope[k][0]:.2f})")
    print(f"ratio of the slopes: {slope['r4'][0] / slope['dmg'][0]:.3f}")
    print(" tau  sum d  sum 4R | core d  |m_perp|  4R  1-4R | width d>0.2  4R>0.1")
    for tau in TAUS:
        s = d[np.isclose(d.t, tau)]
        c = core.loc[np.isclose(core.index, tau)].iloc[0]
        print(f"{tau:4g} {s.dmg.sum():6.2f} {s.r4.sum():6.2f} | {c.dmg:.2f}   {c.perp:.2f}   {c.r4:.2f}  {1 - c.r4:.2f} |"
              f" {(s.dmg > 0.2).sum():3d} {(s.r4 > 0.1).sum():3d}")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(TAUS)))
    for tau, color in zip(TAUS, colors):
        s = d[np.isclose(d.t, tau)].sort_values("r")
        ax.plot(s.r, s.dmg, color=color, lw=1.5, label=rf"$\tau={tau}$")
        ax.plot(s.r + 0.5, s.r4, color=color, lw=1.5, ls="--")
    ax.plot([], [], color="0.3", lw=1.5, label=r"$d_j$ ($m_\perp$, per site)")
    ax.plot([], [], color="0.3", lw=1.5, ls="--", label=r"$4\langle R_{j,j+1}\rangle$ (per bond)")
    ax.set(xlim=(-22, 22), ylim=(0, 1.2), xlabel="distance from the kicked site",
           ylabel="damage per window", title="(a) profiles of one kick, phase 0")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[1]
    for k, color, label in (("dmg", "C0", r"$\sum_j d_j$ ($m_\perp$)"), ("r4", "C3", r"$\sum_j 4\langle R_{j,j+1}\rangle$")):
        ax.plot(taus, sums[k], color=color, lw=2, label=f"{label}, slope {slope[k][0]:.2f}")
        ax.plot(taus[fit], np.polyval(slope[k], taus[fit]), color="k", ls=":", lw=1.2)
    ax.set(xlabel=r"$\tau$", ylabel="summed damage $=K/2$",
           title=rf"(b) sums; dotted: lines over $\tau={TAU_FIT[0]:g}$–${TAU_FIT[1]:g}$")
    ax.legend(fontsize=8)
    ax = axes[2]
    ax.plot(core.index, core.dmg, color="C0", lw=2, label=r"$d_j$")
    ax.plot(core.index, core.perp, color="C2", lw=1.5, label=r"$|m_{\perp,j}|$")
    ax.plot(core.index, core.r4, color="C3", lw=2, ls="--", label=r"$4\langle R\rangle$")
    ax.plot(core.index, 1 - core.r4, color="C1", lw=1.5, ls="--",
            label=r"$\langle\vec\sigma_j\cdot\vec\sigma_{j+1}\rangle=1-4\langle R\rangle$")
    ax.set(xlabel=r"$\tau$", ylim=(0, 1.2), title=rf"(c) mean over the core $|r|\leq{CORE}$")
    ax.legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.savefig(DIR / "kjma_plateau.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

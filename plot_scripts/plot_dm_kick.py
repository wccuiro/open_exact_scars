"""Singlet weight <R_{j,j+1}> per bond after one kick on |->^L at t = 0, without and with the DM term.

Reads `rust/examples/kjma_bond.rs` output (`-- L t_max dt site z D`), default data/dm_kick_L20: H = H_I + h S^z_tot
(random c, seed 1), and H + D.sum_j S_j x S_{j+1}. A sigma^z kick on site k at t = 0, then H only. (On |->^L at t = 0
a sigma^x kick is a global phase and sigma^y equals sigma^z, so the depolarizing jump is 2/3 of this map.)
Panels: (a, b) heat maps of <R_{j,j+1}> against bond centre - k and t, same colour scale; (c) centre of mass of the
singlet weight, r_bar = sum_r r <R_r> / sum_r <R_r> (bond centres r in (-L/2, L/2)); (d) sum_j <R_{j,j+1}>.
Output <data_dir>/dm_kick_L<L>.png.
Also reads `kick_energy.rs` output with a later kick (`--prefix kick_obs --tag _tk5`, column t_kick): the kick time is
marked by a dashed line (before it the state is in the tower and every <R> = 0).

    python plot_scripts/plot_dm_kick.py [data_dir] [--L 20] [--site 10] [--dm 1_1_1] [--prefix kick_bond] [--tag ""]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = {False: "#2a78d6", True: "#eb6834"}  # categorical slots 1, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "dm_kick_L20", type=Path)
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--site", type=int, default=10)
    ap.add_argument("--dm", default="1_1_1")
    ap.add_argument("--prefix", default="kick_bond")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    d_label = args.dm.replace("_", ", ")
    labels = {False: "without DM (Type I only)", True: f"with DM, D = ({d_label})"}

    maps = {}
    for dm in (False, True):
        sfx = f"_dm{args.dm}" if dm else ""
        d = pd.read_csv(args.data / f"{args.prefix}_L{args.L}_site{args.site}_z{args.tag}{sfx}.csv")
        L, k = int(d.L[0]), int(d.kick_site[0])
        t_kick = float(d.t_kick[0]) if "t_kick" in d else 0.0
        # bond j joins sites j, j+1; its centre j + 1/2 measured from the kicked site, on the ring
        d["r"] = (d.bond + 0.5 - k + L / 2) % L - L / 2
        maps[dm] = d.pivot_table(index="t", columns="r", values="singlet")

    vmax = max(m.values.max() for m in maps.values())
    fig = plt.figure(figsize=(10, 8.2), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.6, 1])
    for col, dm in enumerate((False, True)):
        ax = fig.add_subplot(grid[0, col])
        m = maps[dm]
        heat = ax.pcolormesh(m.columns, m.index, m, shading="nearest", cmap="inferno", vmin=0, vmax=vmax)
        ax.set(xlabel="bond centre − kicked site", title=labels[dm])
        if t_kick > 0:
            ax.axhline(t_kick, color="white", lw=0.9, ls="--")
        ax.set_xticks(np.arange(-args.L // 2 + 0.5, args.L // 2, 2), minor=False)
        ax.tick_params(axis="x", labelsize=8)
        if col == 0:
            ax.set_ylabel("time $t$")
    fig.colorbar(heat, ax=fig.axes, location="right", shrink=0.95, label=r"$\langle R_{j,j+1}\rangle$")

    ax_c, ax_s = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for dm in (False, True):
        m = maps[dm]
        r = m.columns.values
        total = m.sum(axis=1)
        # no singlet weight before a later kick (round-off only): no centre there
        com = ((m * r).sum(axis=1) / total).where(total > 1e-9)
        ax_c.plot(m.index, com, color=COLORS[dm], lw=2.4 if not dm else 1.4, label=labels[dm])
        ax_s.plot(m.index, total, color=COLORS[dm], lw=2.4 if not dm else 1.4)
        print(f"{labels[dm]}: r_bar range {com.min():+.3f} .. {com.max():+.3f}, "
              f"sum R at t = 0, 2, 5, 10: {', '.join(f'{total.loc[t]:.3f}' for t in (0, 2, 5, 10) if t in total.index)}")
    ax_c.axhline(0, color="0.85", lw=0.8, zorder=0)
    ax_c.set(xlabel="time $t$", ylabel=r"$\bar r$ (centre of singlet weight)")
    ax_c.legend(frameon=False, fontsize=8.5)
    ax_s.set(xlabel="time $t$", ylabel=r"$\sum_j \langle R_{j,j+1}\rangle$", ylim=(0, None))
    for a in (ax_c, ax_s):
        a.spines[["top", "right"]].set_visible(False)
        if t_kick > 0:
            a.axvline(t_kick, color="0.6", lw=0.9, ls="--", zorder=0)
    fig.suptitle(rf"One $\sigma^z$ kick on site {args.site} of $|-\rangle^{{\otimes {args.L}}}$ at $t={t_kick:g}$, $H$ only "
                 "otherwise (depolarizing jump = 2/3 of this)", fontsize=10.5)
    out = args.data / f"dm_kick_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

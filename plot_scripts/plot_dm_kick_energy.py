"""Local energy <h_j> per bond after one kick on |->^L at t = 0, without and with the DM term.

Reads `rust/examples/kick_energy.rs` output (`-- L t_max dt site z D`), default data/dm_kick_L20_t5:
h_j = h^I_j + h^DM_j, the term of H_I on bond (j, j+1) (sites j-1 .. j+2) plus D.(S_j x S_{j+1}); the lifting term
h S^z is left out. A sigma^z kick on site k at t = 0, then H only. Heat maps against bond centre - k and t, diverging
colour scales (blue < 0, grey 0, red > 0): (a, b) <h_j> without and with DM, one shared scale; (c) the DM part
<h^DM_j> alone, from the DM run, on its own scale. Prints sum_j <h_j>, sum_j <h^DM_j> and the largest |<h^DM_j>|.
Output <data_dir>/dm_kick_energy_L<L>.png.
Files with a later kick (`--prefix kick_obs --tag _tk5`, column t_kick): the kick time is marked by a dashed line.

    python plot_scripts/plot_dm_kick_energy.py [data_dir] [--L 20] [--site 10] [--dm 1_1_1] [--prefix kick_energy] [--tag ""]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

REPO = Path(__file__).resolve().parents[1]
# diverging pair blue <-> red with a neutral grey midpoint
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#2a78d6", "#f0efec", "#e34948"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "dm_kick_L20_t5", type=Path)
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--site", type=int, default=10)
    ap.add_argument("--dm", default="1_1_1")
    ap.add_argument("--prefix", default="kick_energy")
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
        d["r"] = (d.bond + 0.5 - k + L / 2) % L - L / 2  # bond centre j + 1/2 from the kicked site, on the ring
        d["h"] = d.h_I + d.h_DM
        maps[dm] = d.pivot_table(index="t", columns="r", values="h")
        total = maps[dm].sum(axis=1)
        print(f"{labels[dm]}: sum_j <h_j> at t = 0, 1, 2, 5: "
              f"{', '.join(f'{total.loc[t]:+.4f}' for t in (0, 1, 2, 5) if t in total.index)}; "
              f"max |<h^DM_j>| = {d.h_DM.abs().max():.3f}; range of <h_j> {d.h.min():+.3f} .. {d.h.max():+.3f}")
        if dm:
            dm_map = d.pivot_table(index="t", columns="r", values="h_DM")
            dm_total = dm_map.sum(axis=1)
            print(f"  sum_j <h^DM_j> at t = 0, 1, 2, 5: "
                  f"{', '.join(f'{dm_total.loc[t]:+.4f}' for t in (0, 1, 2, 5) if t in dm_total.index)}; "
                  f"range of <h^DM_j> {d.h_DM.min():+.3f} .. {d.h_DM.max():+.3f}")

    vmax = max(np.abs(m.values).max() for m in maps.values())
    vmax_dm = np.abs(dm_map.values).max()
    panels = [(maps[False], labels[False], Normalize(-vmax, vmax)),
              (maps[True], labels[True], Normalize(-vmax, vmax)),
              (dm_map, rf"with DM: only $h^{{DM}}_j$", Normalize(-vmax_dm, vmax_dm))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained", sharey=True)
    heats = []
    for ax, (m, title, norm) in zip(axes, panels):
        heats.append(ax.pcolormesh(m.columns, m.index, m, shading="nearest", cmap=DIVERGING, norm=norm))
        ax.set(xlabel="bond centre − kicked site", title=title)
        if t_kick > 0:
            ax.axhline(t_kick, color="0.3", lw=0.9, ls="--")
        ax.set_xticks(np.arange(-args.L // 2 + 0.5, args.L // 2, 2))
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("time $t$")
    fig.colorbar(heats[1], ax=axes[:2], location="right", shrink=0.95,
                 label=r"$\langle h_j\rangle = \langle h^{I}_j + h^{DM}_j\rangle$ (no lifting term)")
    fig.colorbar(heats[2], ax=axes[2], location="right", shrink=0.95,
                 label=r"$\langle h^{DM}_j\rangle = \langle\mathbf{D}\cdot(\mathbf{S}_j\times\mathbf{S}_{j+1})\rangle$")
    fig.suptitle(rf"Local energy, one $\sigma^z$ kick on site {args.site} of $|-\rangle^{{\otimes {args.L}}}$ "
                 rf"at $t={t_kick:g}$, $H$ only otherwise", fontsize=10.5)
    out = args.data / f"dm_kick_energy_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

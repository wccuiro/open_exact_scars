"""Norm of the bond terms applied to the state, ||h_j psi||, for one kick on |->^L, without and with the DM term.

Reads `rust/examples/kick_energy.rs` output (`-- L t_max dt site z D t_kick`), default data/dm_kick_L20_tk5 with
`kick_obs_L20_site10_z_tk5[_dm1_1_1].csv`: H = H_I + h S^z_tot (random c, seed 1), and H + D.sum_j S_j x S_{j+1};
the scar state precesses until t_kick, gets a sigma^z kick on site k and evolves with H. h_j is the term of bond
(j, j+1) without the lifting term: h^I_j (sites j-1 .. j+2) plus h^DM_j = D.(S_j x S_{j+1}). Type I: h^I_j = X_j R_{j,j+1},
so ||h^I_j psi|| <= ||X_j|| sqrt(<R_{j,j+1}>) vanishes on the tower; Type II: on the tower
||h^DM_j psi|| = |D x m| / (2 sqrt 2) = sqrt((2 - sin 2t)/8) for D = (1, 1, 1) and m = (-cos t, -sin t, 0).
Three heat maps against bond centre - k and t, one colour scale: (a) ||h^I_j psi|| without DM, (b) ||(h^I_j + h^DM_j) psi||
with DM, (c) ||h^DM_j psi|| with DM. Dashed line: the kick. Output <data_dir>/dm_kick_norm_L<L>.png.

    python plot_scripts/plot_dm_kick_norm.py [data_dir] [--L 20] [--site 10] [--dm 1_1_1] [--prefix kick_obs] [--tag _tk5]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "dm_kick_L20_tk5", type=Path)
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--site", type=int, default=10)
    ap.add_argument("--dm", default="1_1_1")
    ap.add_argument("--prefix", default="kick_obs")
    ap.add_argument("--tag", default="_tk5")
    args = ap.parse_args()
    d_label = args.dm.replace("_", ", ")

    runs = {}
    for dm in (False, True):
        sfx = f"_dm{args.dm}" if dm else ""
        d = pd.read_csv(args.data / f"{args.prefix}_L{args.L}_site{args.site}_z{args.tag}{sfx}.csv")
        L, k = int(d.L[0]), int(d.kick_site[0])
        d["r"] = (d.bond + 0.5 - k + L / 2) % L - L / 2  # bond centre j + 1/2 from the kicked site, on the ring
        runs[dm] = d
    t_kick = float(runs[True].t_kick[0])
    panels = [
        (runs[False], "nh_I", r"without DM: $\Vert h^{I}_j\psi\Vert$"),
        (runs[True], "nh", rf"with DM, D = ({d_label}): $\Vert (h^{{I}}_j+h^{{DM}}_j)\psi\Vert$"),
        (runs[True], "nh_DM", r"with DM: only $\Vert h^{DM}_j\psi\Vert$"),
    ]
    maps = [d.pivot_table(index="t", columns="r", values=col) for d, col, _ in panels]

    # checks: before the kick (tower) and far from the kick
    t_all = maps[0].index.values
    pre = t_all < t_kick - 1e-9
    m_hat = np.stack([-np.cos(t_all), -np.sin(t_all), np.zeros_like(t_all)], axis=1)
    dvec = np.array([float(x) for x in args.dm.split("_")])
    tower = np.linalg.norm(np.cross(dvec, m_hat), axis=1) / (2 * np.sqrt(2))
    if pre.any():
        print(f"before the kick: max ||h^I psi|| without DM {maps[0].values[pre].max():.1e}; "
              f"max | ||h^DM psi|| - |D x m|/(2 sqrt 2) | {np.abs(maps[2].values[pre] - tower[pre, None]).max():.1e}; "
              f"max | ||(h^I + h^DM) psi|| - same | {np.abs(maps[1].values[pre] - tower[pre, None]).max():.1e}")
    for (d, col, _), m in zip(panels, maps):
        post = m.index.values >= t_kick - 1e-9
        r_far = np.abs(m.columns).max() - 1  # the two farthest bonds on each side
        far = m.loc[post, np.abs(m.columns) >= r_far]
        near = m.loc[post, np.abs(m.columns) <= 1.5]
        print(f"{col:6s} ({'DM' if d is runs[True] else 'no DM'}): after the kick max {m.values[post].max():.3f}; "
              f"near the kick (|r| <= 1.5) max {near.values.max():.3f}; "
              f"far (|r| >= {r_far:g}) at t_kick + 0.5: {far.loc[np.isclose(far.index, t_kick + 0.5)].values.max():.3f}")

    vmax = max(m.values.max() for m in maps)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), layout="constrained", sharey=True)
    for ax, m, (_, _, title) in zip(axes, maps, panels):
        heat = ax.pcolormesh(m.columns, m.index, m, shading="nearest", cmap="inferno", vmin=0, vmax=vmax)
        ax.set(xlabel="bond centre − kicked site", title=title)
        ax.set_xticks(np.arange(-args.L // 2 + 0.5, args.L // 2, 2))
        ax.tick_params(axis="x", labelsize=8)
        ax.axhline(t_kick, color="white", lw=0.9, ls="--")
    axes[0].set_ylabel("time $t$")
    fig.colorbar(heat, ax=axes, location="right", shrink=0.95, label=r"$\Vert h_j\psi\Vert$ (no lifting term)")
    fig.suptitle(rf"Bond terms on the state, one $\sigma^z$ kick on site {args.site} of $|-\rangle^{{\otimes {args.L}}}$ "
                 rf"at $t={t_kick:g}$ (dashed), $H$ only otherwise", fontsize=10.5)
    out = args.data / f"dm_kick_norm_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

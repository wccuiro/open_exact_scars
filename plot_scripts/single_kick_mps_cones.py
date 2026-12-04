"""Light cones of one depolarizing kick, every phase: heat maps of the averaged <R_{j,j+1}> (julia/single_kick_mps.jl,
averaged as in single_kick_mps.py) against tau and bond, one panel per phase index m, 4 panels per page.

Drawn on each panel: the contour <R> = 0.02 (the border threshold), the ends of a 24-site chain centred on the kick
(dashed white), and the time where the summed discarded weight of the run passes 1e-2 (dashed cyan: from there the
chi = 128 run is no longer reliable; for phase 0 it fails against chi = 256 at tau = 3.4, discarded weight 1e-2 at 3.5).

Usage: python plot_scripts/single_kick_mps_cones.py [data/single_kick_mps] [--chi 128]
Writes single_kick_mps_cones_chi<chi>_1.png (m = 0 ... 3) and _2.png (m = 4 ... 7).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from single_kick_mps import BORDER, DEFAULT, averaged

TRUNC = 1e-2
CHAIN = 24
FRAC = {0: "0", 1: r"\pi/4", 2: r"\pi/2", 3: r"3\pi/4", 4: r"\pi", 5: r"5\pi/4", 6: r"3\pi/2", 7: r"7\pi/4"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", nargs="?", default=DEFAULT, type=Path)
    parser.add_argument("--chi", type=int, default=128)
    args = parser.parse_args()
    files = {}
    for path in args.directory.glob(f"profile_L*_m*_chi{args.chi}.csv"):
        L, m = map(int, re.match(r"profile_L(\d+)_m(\d+)_chi\d+\.csv", path.name).groups())
        files[m] = (L, path)
    phases = sorted(files)
    for page, start in enumerate(range(0, len(phases), 4), 1):
        chunk = phases[start:start + 4]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True, sharex=True, sharey=True)
        for ax, m in zip(axes.flat, chunk):
            L, path = files[m]
            run = averaged(path)
            kick = L // 2
            t, R = run["t"], run["R"]
            im = ax.imshow(R.T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=0.1,
                           extent=[t[0] - 0.05, t[-1] + 0.05, -0.5, R.shape[1] - 0.5])
            ax.contour(t, np.arange(R.shape[1]), R.T, levels=[BORDER], colors="c", linewidths=0.8)
            for b in (kick - CHAIN // 2, kick + CHAIN // 2 - 2):
                ax.axhline(b, color="w", lw=0.8, ls="--")
            summary = pd.read_csv(path.with_name(path.name.replace("profile_", "summary_")))
            worst = summary.groupby("cycle").agg(t=("t", "first"), trunc=("trunc_total", "max"))
            hit = worst[worst.trunc > TRUNC]
            if len(hit):
                ax.axvline(hit.t.iloc[0], color="c", lw=1, ls="--")
            phase = rf"2\pi \cdot {m}/8" if m not in FRAC else FRAC[m]
            ax.set_title(f"m = {m}, $\\varphi$ = ${phase}$, $\\chi$ = {args.chi}")
            ax.set(xlabel=r"$\tau$", ylabel="bond j (kick on site %d)" % kick)
        for ax in axes.flat[len(chunk):]:
            ax.set_visible(False)
        fig.colorbar(im, ax=axes, label=r"averaged $\langle R_{j,j+1}\rangle$ (clipped at 0.1)", shrink=0.8)
        fig.suptitle(rf"cyan contour: $\langle R\rangle$ = {BORDER}; white dashed: ends of a {CHAIN}-site chain; "
                     rf"cyan dashed: discarded weight > {TRUNC:g}", fontsize=10)
        out = args.directory / f"single_kick_mps_cones_chi{args.chi}_{page}.png"
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()

"""Avrami form of the singlet density in the KJMA quench sweep.

n_s(t) = (1/L) sum_j <R_{j,j+1}>, averaged over the trajectories of one (L, gamma) quench from |->^L (xyz noise,
user's gamma). Plots Y(t)/(gamma t) with Y = -ln[1 - 4 n_s] (4 n_s = 1 at infinite temperature).

Usage: python plot_scripts/plot_singlet_avrami.py [sweep_dir]   (default data/kjma_sweep)
Writes <sweep_dir>/singlet_avrami.csv (L, gamma, t, n_s, n_s_sem, y, y_sem with y = Y/(gamma t)) and
singlet_avrami.png, singlet_avrami_short.png.
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "kjma_sweep"
PATTERN = re.compile(r"quench_L(\d+)_g([0-9.e-]+)_dt([0-9.]+)_n(\d+)$")


def singlet_density(directory):
    """Trajectory mean and standard error of n_s(t) for one quench directory."""
    size, gamma = int(PATTERN.match(directory.name)[1]), float(PATTERN.match(directory.name)[2])
    columns = [f"r{j}" for j in range(size)]
    total = total2 = None
    count = 0
    time = None
    for path in sorted(directory.glob("seed_*.csv.gz")):
        data = pd.read_csv(path, usecols=["t"] + columns)
        n = data[columns].to_numpy().mean(axis=1)
        if total is None:
            time, total, total2 = data.t.to_numpy(), np.zeros_like(n), np.zeros_like(n)
        m = min(len(n), len(total))          # all trajectories of one run share the time grid
        total, total2, time = total[:m] + n[:m], total2[:m] + n[:m]**2, time[:m]
        count += 1
    mean = total / count
    sem = np.sqrt(np.maximum(total2 / count - mean**2, 0) / (count - 1))
    return pd.DataFrame(dict(L=size, gamma=gamma, trajectories=count, t=time, n_s=mean, n_s_sem=sem))


def main():
    directories = sorted(d for d in ROOT.iterdir() if d.is_dir() and PATTERN.match(d.name))
    with ProcessPoolExecutor() as pool:
        table = pd.concat(pool.map(singlet_density, directories), ignore_index=True)
    one_minus = 1 - 4 * table.n_s
    with np.errstate(divide="ignore", invalid="ignore"):
        gt = table.gamma * table.t
        table["y"] = np.where((one_minus > 0) & (gt > 0), -np.log(one_minus) / gt, np.nan)
        table["y_sem"] = np.where((one_minus > 0) & (gt > 0), 4 * table.n_s_sem / one_minus / gt, np.nan)
    table.to_csv(ROOT / "singlet_avrami.csv", index=False)

    sizes = sorted(table.L.unique())
    gammas = sorted(table.gamma.unique())
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(gammas)))
    for name, t_max, logx in (("singlet_avrami.png", None, True), ("singlet_avrami_short.png", 12, False)):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True, constrained_layout=True)
        for ax, size in zip(axes.flat, sizes):
            for gamma, color in zip(gammas, colors):
                s = table[(table.L == size) & (table.gamma == gamma) & (table.t > 0)]
                # keep 1 - 4 n_s above 0.05 and at least 3 standard errors of 4 n_s
                s = s[(1 - 4 * s.n_s > np.maximum(0.05, 12 * s.n_s_sem))]
                if t_max is not None:
                    s = s[s.t <= t_max]
                if s.empty:
                    continue
                ax.plot(s.t, s.y, color=color, lw=1.2, label=f"{gamma:g}")
                ax.fill_between(s.t, s.y - s.y_sem, s.y + s.y_sem, color=color, alpha=0.25, lw=0)
            ax.axhline(8, color="0.4", ls=":", lw=1)
            ax.set(title=f"L = {size}", xlabel="t", xscale="log" if logx else "linear")
            ax.grid(alpha=0.3)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$-\ln[1-4n_s(t)]\,/\,(\gamma t)$")
        axes[0, 0].legend(title=r"$\gamma$", fontsize=8, ncol=2)
        fig.suptitle(r"$n_s=\sum_j\langle R_{j,j+1}\rangle/L$, quench from $|-\rangle^{\otimes L}$, xyz noise "
                     r"(dotted: $t\to0$ value 8)")
        fig.savefig(ROOT / name, dpi=150)
        plt.close(fig)
    print(table.groupby(["L", "gamma"]).agg(trajectories=("trajectories", "first"), t_end=("t", "max")).to_string())


if __name__ == "__main__":
    main()

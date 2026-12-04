"""Bond dimension of the two halves of a split single-kick evolution (rust/examples/heisenberg_bonddim.rs).

State half: |phi(tau)> = U(tau) sigma^z_c |->^L (Schroedinger); observable half: A(tau) = U(tau)^dag A U(tau)
(Heisenberg) for A = sigma^x_c, R_{c-1,c} - 1/4 and sum_j sigma^x_j, all cut at the bond c-1|c. Plots the entropy S and
chi at discarded weight 1e-6 and 1e-3 against tau, with the maximum 2^ell (state) or 4^ell (operator) of each cut.

Usage: python plot_scripts/heisenberg_bonddim.py [data/heisenberg_bonddim]
Writes heisenberg_bonddim.png and prints, per object and L, the first tau at which chi_1e-6 and chi_1e-3 exceed
64, 256, 1024 (or the cut maximum).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parent.parent / "data" / "heisenberg_bonddim"
STYLE = {"state_kick_z": ("k", "kicked state"), "op_x_local": ("C0", r"$\sigma^x_c(\tau)$"),
         "op_R_minus_quarter": ("C3", r"$R_{c-1,c}(\tau) - 1/4$"), "op_x_sum": ("C2", r"$\sum_j \sigma^x_j(\tau)$")}
MARKERS = {12: "o", 14: "s", 20: "^", 24: "D"}


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    files = [p for p in sorted(directory.glob("heisenberg_bonddim_L*.csv")) if p.stat().st_size > 0]
    table = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for (obj, size), part in table.groupby(["object", "L"]):
        color, label = STYLE[obj]
        kw = dict(color=color, marker=MARKERS.get(size, "."), ms=3, lw=1, label=f"{label}, L={size}")
        axes[0].plot(part.t, part.S, **kw)
        axes[1].plot(part.t, part["chi_1e-6"], **kw)
        axes[2].plot(part.t, part["chi_1e-3"], **kw)
    for ax, title in zip(axes[1:], (r"$\chi$ at discarded weight $10^{-6}$", r"$\chi$ at discarded weight $10^{-3}$")):
        ax.set(yscale="log", xlabel=r"$\tau$", title=title)
        for cap in sorted(table.chi_max.unique()):
            ax.axhline(cap, color="0.8", lw=0.8, zorder=0)
    axes[0].set(xlabel=r"$\tau$", ylabel="entropy across the cut next to the kick (nats)",
                title="Schmidt (state) / operator Schmidt entropy")
    axes[0].legend(frameon=False, fontsize=7, ncol=1)
    fig.savefig(directory / "heisenberg_bonddim.png", dpi=160)
    plt.close(fig)
    for (obj, size), part in table.groupby(["object", "L"]):
        cap = part.chi_max.iloc[0]
        cells = []
        for column in ("chi_1e-6", "chi_1e-3"):
            for level in (64, 256, 1024):
                if level >= cap:
                    continue
                hit = part[part[column] > level]
                cells.append(f"{column}>{level}: {hit.t.iloc[0]:.1f}" if len(hit) else f"{column}>{level}: -")
        print(f"{obj:20s} L={size:2d} (cap {cap:5d}, S max {part.S.max():.2f}): " + "  ".join(cells))


if __name__ == "__main__":
    main()

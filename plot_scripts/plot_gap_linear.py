"""|Re λ| against γ, linear axes, not rescaled, for selected modes side by side, one curve per L.
Bottom row: the departure from the large-γ straight line, |Re λ| − cγ, same units (c = 4: one-site Paulis,
c = 8: two-site Paulis).

    python plot_gap_linear.py [prefix:c ...]      default: gap:4 min_singlet:8

Each prefix is an output of fit_min_singlet_mode.py (data/<prefix>_modes.csv): gap (--gap), min_singlet (default),
max_singlet (--max), and the same with _init<state> (--init <state>, c_k from that initial state). Finite L only (no
1/L extrapolation), notes_layout.GAMMA_MIN <= γ <= GAMMA_MAX (the mode tables also hold γ < 0.01). Complex selected modes (pairs) are drawn hollow.
Writes data/<prefix1>_<prefix2>…_linear.png (default: gap_min_singlet_linear.png).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from notes_layout import keep_gamma

DATA = Path(__file__).resolve().parents[1] / "data"
GAMMA_MAX = 10
SIZES = ((4, "o", "#9ec5ef"), (5, "s", "#4f94e0"), (6, "D", "#1c5aa6"))
TITLES = {
    "gap": r"Slowest decaying mode (largest $\mathrm{Re}\,\lambda \neq 0$)",
    "min_singlet": r"Minimum-singlet mode (smallest $\bar R_j$), $c_j$ from $|-\rangle^{\otimes L}$",
    "max_singlet": r"Maximum-singlet mode (largest $\bar R_j$), $c_j$ from $|-\rangle^{\otimes L}$",
    "max_singlet_initneel": r"Maximum-singlet mode (largest $\bar R_j$), $c_j$ from z-Néel",
    "min_singlet_initneel": r"Minimum-singlet mode (smallest $\bar R_j$), $c_j$ from z-Néel",
}


def main():
    panels = [(p.split(":")[0], int(p.split(":")[1])) for p in (sys.argv[1:] or ["gap:4", "min_singlet:8"])]
    fig, axes = plt.subplots(2, len(panels), figsize=(5.5 * len(panels), 7.6), sharex=True, layout="constrained",
                             squeeze=False)
    top = 0.0
    for col, (prefix, slope) in enumerate(panels):
        ax, ax_d = axes[0, col], axes[1, col]
        modes = pd.read_csv(DATA / f"{prefix}_modes.csv")
        modes = modes[modes.gamma.map(lambda g: keep_gamma(g, zero=False)) & (modes.gamma <= GAMMA_MAX)]
        for L, marker, color in SIZES:
            d = modes[modes.L == L].sort_values("gamma")
            if d.empty:
                continue
            dev = d.re.abs() - slope * d.gamma
            ax.plot(d.gamma, d.re.abs(), marker + "-", color=color, ms=4, lw=1.1, label=f"L = {L}")
            ax_d.plot(d.gamma, dev, marker + "-", color=color, ms=4, lw=1.1)
            pair = d.im > 0
            for a, y in ((ax, d.re.abs()), (ax_d, dev)):
                a.plot(d.gamma[pair], y[pair], marker, ms=7, mfc="white", mec=color, mew=1.3, zorder=5)
        ax.plot([0, GAMMA_MAX], [0, slope * GAMMA_MAX], ":", color="0.4", lw=1, label=rf"${slope}\gamma$")
        if (modes.im > 0).any():
            ax.plot([], [], "o", ms=7, mfc="white", mec="0.4", label="complex pair")
        ax_d.axhline(0, ls=":", color="0.4", lw=1)
        top = max(top, modes.re.abs().max())
        ax.set_title(TITLES.get(prefix, prefix), fontsize=10)
        ax_d.set_ylabel(rf"$|\mathrm{{Re}}\,\lambda| - {slope}\gamma$")
        ax_d.set_xlabel(r"$\gamma$")
        ax.legend(frameon=False, loc="upper left")
        for a in (ax, ax_d):
            a.set_xlim(0, None)
            a.grid(color="0.92", lw=0.6)
            a.spines[["top", "right"]].set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(0, 1.05 * top)
    axes[0, 0].set_ylabel(r"$|\mathrm{Re}\,\lambda|$")
    out = DATA / f"{'_'.join(p for p, _ in panels)}_linear.png"
    fig.savefig(out, dpi=220)
    print(out)


if __name__ == "__main__":
    main()

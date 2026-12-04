"""Singlet weight of every Liouvillian mode against its rate: where the maximum-singlet mode is (ill-)defined.

Reads data/spectrum_L<L>_chxyz_g<γ>.csv (`ed --channel xyz`, L = 4, 5, 6). Weight of a mode or pair:
w_j = m Re[c_j Tr(R_j Σ R)] (column cr_re; m = 2 for a complex pair, 1 for a real mode; Im λ >= 0 only; the
steady state λ = 0 has w = 0 and is left out), so R̄_j = L/4 + w_j and Σ_j w_j = −L/4.

  python plot_singlet_weights.py [γ ...]     (γ as in the file names; default 0.05 0.5 2 4 8 9)
  python plot_singlet_weights.py --notes     only the ambiguity figure, without the grey bands and the title
                                             (they refer to a plot that is not in the notes):
                                             data/singlet_weights_ambiguity_notes.png

Writes data/singlet_weights_g<γ>.png (one panel per L: |w_j| against Re λ_j/γ, positive and negative weights
apart, the max, its runner-up and the min marked) and data/singlet_weights_ambiguity.png (against γ >= 0.01:
runner-up/max, share of the positive weight held by the max, total positive weight). Only the |−⟩^⊗L spectra
(files without the _init<state> suffix of `ed --init`).
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notes_layout import keep_gamma

DATA = Path(__file__).resolve().parents[1] / "data"
SIZES = (4, 5, 6)
W_FLOOR = 1e-4
POS, NEG = "#e34948", "#2a78d6"          # diverging pair: positive (red), negative (blue)
SIZE_COLORS = {4: "#2a78d6", 5: "#eb6834", 6: "#1baf7a"}
INK, MUTED = "#0b0b0b", "#898781"
CROSSED = (2, 4, 8, 9)                   # points crossed out in the max-singlet |A| plot


def weights(L, tag):
    """Modes with Im λ >= 0 other than λ = 0, with their weight w, sorted by w."""
    spec = pd.read_csv(DATA / f"spectrum_L{L}_chxyz_g{tag}.csv")
    gamma = spec.gamma[spec.gamma > 0].unique()
    if len(gamma) != 1:
        raise ValueError(f"L = {L}, g{tag}: expected one γ > 0")
    gamma = gamma[0]
    d = spec[(spec.gamma == gamma) & (spec.im >= 0)]
    steady = (d.re == 0) & (d.im == 0)
    if steady.sum() != 1:
        raise ValueError(f"L = {L}, g{tag}: expected exactly one zero eigenvalue")
    d = d[~steady].assign(w=lambda x: np.where(x.im > 0, 2, 1) * x.cr_re, x=lambda x: x.re / gamma)
    return gamma, d.sort_values("w", ignore_index=True)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="0.92", lw=0.6)


def plot_spectrum(tag):
    fig, axes = plt.subplots(1, len(SIZES), figsize=(12, 4.2), sharey=True, layout="constrained")
    for ax, L in zip(axes, SIZES):
        gamma, d = weights(L, tag)
        shown = d[d.w.abs() >= W_FLOOR]
        pos, neg = shown[shown.w > 0], shown[shown.w < 0]
        ax.scatter(neg.x, -neg.w, marker="v", s=22, facecolors="none", edgecolors=NEG, lw=1, label="$w_j<0$")
        ax.scatter(pos.x, pos.w, marker="o", s=22, color=POS, edgecolors="white", lw=0.5, label="$w_j>0$")
        top, second, low = d.iloc[-1], d.iloc[-2], d.iloc[0]
        ax.scatter(top.x, top.w, marker="*", s=230, facecolors="none", edgecolors=INK, lw=1.2)
        ax.scatter(second.x, second.w, marker="o", s=110, facecolors="none", edgecolors=INK, lw=1.0)
        for mode, text, offset in ((top, "max", (8, 6)), (second, "2nd", (8, -14)), (low, "min", (8, 6))):
            ax.annotate(text, (mode.x, abs(mode.w)), textcoords="offset points", xytext=offset, fontsize=9,
                        color=INK)
        positive = d.w[d.w > 0].sum()
        ax.set_title(f"L = {L}\n2nd/max = {second.w / top.w:.2f},  max holds {top.w / positive:.0%} of "
                     f"$\\Sigma w_+ = {positive:.3f}$", fontsize=9.5)
        ax.set_yscale("log")
        ax.set_ylim(W_FLOOR / 2, 3)
        ax.set_xlim(-4.2 * L, 0.5)
        ax.set_xlabel(r"$\mathrm{Re}\,\lambda_j/\gamma$")
        style(ax)
    axes[0].set_ylabel(r"$|w_j|,\ w_j = m_j\,\mathrm{Re}[c_j\,\mathrm{Tr}(R_j\Sigma R)]$")
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle(f"Singlet weight of each mode, γ = {gamma:g}  (max = largest $w_j$, 2nd = runner-up; "
                 f"modes with $|w_j| < 10^{{-4}}$ not shown)", fontsize=11)
    out = DATA / f"singlet_weights_g{tag}.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_ambiguity(notes=False):
    rows = []
    for path in DATA.glob("spectrum_L*_chxyz_g*.csv"):
        match = re.match(r"spectrum_L(\d+)_chxyz_g([^_]+)\.csv$", path.name)
        if match is None:
            continue
        L, tag = match.groups()
        if int(L) not in SIZES:
            continue
        gamma, d = weights(int(L), tag)
        if not keep_gamma(gamma, zero=False):
            continue
        positive = d.w[d.w > 0].sum()
        rows.append(dict(L=int(L), gamma=gamma, ratio=d.w.iloc[-2] / d.w.iloc[-1],
                         share=d.w.iloc[-1] / positive, positive=positive))
    df = pd.DataFrame(rows).sort_values(["L", "gamma"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for L, grp in df.groupby("L"):
        for ax, col in zip(axes, ("ratio", "share", "positive")):
            ax.plot(grp.gamma, grp[col], "o-", color=SIZE_COLORS[L], ms=4, lw=1.2, label=f"L = {L}")
    axes[0].axhline(0.4, ls=":", color=MUTED, lw=1)
    axes[0].text(0.011, 0.36, "clear winner below 0.4", fontsize=8, color="#52514e", va="top")
    axes[0].set_ylabel("runner-up / max")
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylabel(r"share of $\Sigma w_+$ held by the max")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_ylabel(r"$\Sigma w_+$ (all positive weights)")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"$\gamma$")
        if not notes:
            for g in CROSSED:
                ax.axvline(g, color="0.85", lw=3, zorder=0)
        style(ax)
    axes[2].legend(frameon=False, fontsize=9)
    if not notes:
        fig.suptitle("How well the maximum-singlet mode is defined (grey bands: the γ crossed out in the |A| plot)",
                     fontsize=11)
    out = DATA / ("singlet_weights_ambiguity_notes.png" if notes else "singlet_weights_ambiguity.png")
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    if "--notes" in sys.argv[1:]:
        print(plot_ambiguity(notes=True))
        return
    tags = sys.argv[1:] or ["0.05", "0.5", "2", "4", "8", "9"]
    for tag in tags:
        print(plot_spectrum(tag))
    print(plot_ambiguity())


if __name__ == "__main__":
    main()

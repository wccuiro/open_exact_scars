"""Singlet sum R̄_j = L/4 + w_j of every mode against Re λ at one γ, with the max and min R̄_j marked, and their
Re λ against 1/L with the A + B/L fits (the selections of fit_min_singlet_mode.py --max and without).

Reads data/spectrum_L<L>_chxyz_g<γ>.csv (L = 4, 5, 6); w_j as in plot_singlet_weights.py (Im λ >= 0, steady state
λ = 0 marked separately and excluded from max and min).

  python plot_singlet_sum_extremes.py [γ]     (γ as in the file names, default 0.01)

Writes data/singlet_sum_extremes_g<γ>.png.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from plot_singlet_weights import DATA, INK, MUTED, NEG, POS, SIZES, style, weights


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "0.01"
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.1]))
    picks = {"max": [], "min": []}
    for ax, L in zip(axes, SIZES):
        gamma, d = weights(L, tag)
        rbar = L / 4 + d.w
        top, second, low = d.iloc[-1], d.iloc[-2], d.iloc[0]
        picks["max"].append(top.re)
        picks["min"].append(low.re)
        ax.axhline(L / 4, ls=":", color=MUTED, lw=1, label="$L/4$ (no singlet weight)")
        ax.scatter(d.re, rbar, s=9, color="#52514e", alpha=0.6, lw=0, label="modes / pairs")
        ax.scatter(0, L / 4, marker="s", s=45, color=INK, label=r"steady state, $\lambda = 0$")
        ax.scatter(top.re, L / 4 + top.w, marker="*", s=220, color=POS, edgecolors=INK, lw=0.6, zorder=3,
                   label=r"max $\bar R_j$")
        ax.scatter(low.re, L / 4 + low.w, marker="v", s=80, color=NEG, edgecolors=INK, lw=0.6, zorder=3,
                   label=r"min $\bar R_j$")
        above = L / 4 + top.w < 1.6
        ax.annotate(f"max {L / 4 + top.w:.4f}\n(2nd {L / 4 + second.w:.4f})\nRe λ = {top.re / gamma:.2f}γ",
                    (top.re, L / 4 + top.w), textcoords="offset points", xytext=(10, 10 if above else -10),
                    ha="left", va="bottom" if above else "top", fontsize=8, color=INK)
        ax.annotate(f"min, Re λ = {low.re / gamma:.2f}γ", (low.re, L / 4 + low.w), textcoords="offset points",
                    xytext=(8, -3), fontsize=8, color=INK)
        ax.set_xlim(-4.2 * L * gamma, 0.15 * L * gamma)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_ylim(-0.15, 2.15)
        ax.set_xlabel(r"$\mathrm{Re}\,\lambda_j$")
        ax.set_title(f"L = {L}", fontsize=10)
        style(ax)
    axes[0].set_ylabel(r"$\bar R_j = L/4 + w_j$")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")

    ax = axes[3]
    inv = 1 / np.array(SIZES)
    x_fit = np.array([0, 0.27])
    for name, color, marker in (("max", POS, "*"), ("min", NEG, "v")):
        re = np.array(picks[name])
        slope, intercept = np.polyfit(inv, re, 1)
        ax.scatter(inv, re / gamma, marker=marker, s=120 if marker == "*" else 60, color=color, edgecolors=INK,
                   lw=0.6, zorder=3, label=f"{name} $\\bar R_j$:  $A/\\gamma = {intercept / gamma:.2f}$")
        ax.plot(x_fit, (intercept + slope * x_fit) / gamma, "--", color=color, lw=1)
    ax.set_xticks([0, 1 / 6, 1 / 5, 1 / 4], ["0", "1/6", "1/5", "1/4"])
    ax.set_xlim(-0.005, 0.27)
    ax.set_xlabel(r"$1/L$")
    ax.set_ylabel(r"$\mathrm{Re}\,\lambda/\gamma$ of the selected mode")
    ax.set_title(r"fit $A + B/L$ over $L = 4, 5, 6$", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(ax)
    fig.suptitle(f"Singlet sum across the spectrum, γ = {gamma:g}: max and min point per L", fontsize=11)
    out = DATA / f"singlet_sum_extremes_g{tag}.png"
    fig.savefig(out, dpi=180)
    print(out)


if __name__ == "__main__":
    main()

"""Minimum-singlet (or, with --max, maximum-singlet; with --gap, the slowest) Liouvillian mode against L,
extrapolated in 1/L at each noise strength.

Reads data/spectrum_L<L>_chxyz_g<γ>.csv (`ed --channel xyz`, one γ > 0 per file, L <= L_MAX).
Selected mode at each (L, γ): among eigenvalues with Im λ >= 0 other than the steady state (λ = 0, R̄ = L/4),
the one with the smallest (--max: largest) total singlet expectation L/4 + m Re c_k Tr(R_k Σ R) (column cr_re;
m = 2 for a complex pair, 1 for a real mode), or (--gap) the largest Re λ: the Liouvillian gap.
Fit Re λ(L) = A + B/L (unweighted) per γ; A = Re λ_∞.

--init neel (or neel-x): read the spectra of `ed --init <state>` (data/spectrum_L<L>_chxyz_g<γ>_init<state>.csv, even L
only), whose c_k come from that initial state; the prefix gets `_init<state>`. Without it only the |−⟩^⊗L files are read.
A γ with fewer than three sizes is listed in the modes CSV but not fitted.

Writes, with <prefix> = min_singlet (default), max_singlet or gap: data/<prefix>_modes.csv,
data/<prefix>_thermodynamic_fits.csv, data/<prefix>_thermodynamic_vs_gamma.png (signed, log γ),
data/<prefix>_abs_thermodynamic_vs_gamma_linear.png (|A| against γ, linear axes) and
data/<prefix>_notes.png (notes figure, γ >= notes_layout.GAMMA_MIN only).
"""
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from notes_layout import keep_gamma


DATA = Path(__file__).resolve().parents[1] / "data"
L_MAX = 6
PATTERN = re.compile(r"^spectrum_L(\d+)_chxyz_g([0-9.e+-]+)(?:_init([a-z-]+))?\.csv$")
KIND = "max" if "--max" in sys.argv[1:] else "gap" if "--gap" in sys.argv[1:] else "min"
INIT = sys.argv[sys.argv.index("--init") + 1] if "--init" in sys.argv[1:] else None
NAME = {"min": "Minimum-singlet", "max": "Maximum-singlet", "gap": "Slowest (gap)"}[KIND]
PREFIX = {"min": "min_singlet", "max": "max_singlet", "gap": "gap"}[KIND] + (f"_init{INIT}" if INIT else "")
REF_RATE = 4 if KIND == "gap" else 8     # Re λ/γ of the Pauli strings on 1 (gap) or 2 sites at large γ


def pick_mode(spec, L, kind):
    """The selected mode of one spectrum (the rows of its γ > 0) and its singlet expectation.

    kind "min" / "max": among eigenvalues with Im λ >= 0 other than the steady state, the smallest / largest
    L/4 + m Re c_k Tr(R_k Σ R) (m = 2 for a complex pair, 1 for a real mode); "gap": the largest Re λ.
    """
    d = spec[spec.im >= 0]
    steady = (d.re == 0) & (d.im == 0)
    if steady.sum() != 1:
        raise ValueError("expected exactly one zero eigenvalue (the steady state)")
    d = d[~steady]
    singlet = L / 4 + np.where(d.im > 0, 2, 1) * d.cr_re
    pick = {"max": singlet.idxmax, "min": singlet.idxmin, "gap": d.re.idxmax}[kind]()
    return d.loc[pick], singlet[pick]


def select_modes():
    rows = []
    for path in sorted(DATA.glob("spectrum_L*_chxyz_g*.csv")):
        match = PATTERN.match(path.name)
        if match is None or match.group(3) != INIT:
            continue
        L = int(match.group(1))
        if L > L_MAX:
            continue
        spec = pd.read_csv(path)
        gammas = spec.gamma[spec.gamma > 0].unique()
        if len(gammas) != 1 or (spec.gamma == gammas[0]).sum() != 4**L:
            raise ValueError(f"{path.name}: expected one full spectrum at one gamma > 0")
        mode, singlet = pick_mode(spec[spec.gamma == gammas[0]], L, KIND)
        rows.append(dict(gamma=gammas[0], L=L, inv_L=1 / L, re=mode.re, im=mode.im, singlet_sum=singlet))
    return pd.DataFrame(rows).sort_values(["gamma", "L"], ignore_index=True)


def fit(modes):
    rows = []
    for gamma, group in modes.groupby("gamma"):
        sizes = group.L.to_numpy()
        if len(np.unique(sizes)) != len(sizes):
            raise ValueError(f"Two spectra of the same size at gamma={gamma}")
        if len(sizes) < 3:
            continue
        slope, intercept = np.polyfit(1 / group.L, group.re, 1)
        rows.append(dict(gamma=gamma, sizes=",".join(map(str, sizes)), n=len(sizes),
                         A=intercept, B=slope, A_over_gamma=intercept / gamma))
    return pd.DataFrame(rows)


def plot_signed(fits):
    fig, ax = plt.subplots(figsize=(6.8, 4.4), layout="constrained")
    ax.plot(fits.gamma, fits.A, color="#23699a", marker="o", ms=5, lw=1.1)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=min(abs(fits.A)) / 10)
    ax.set_ylim(fits.A.min() * 2, fits.A.max() / 2)
    ax.set_xlabel(r"Noise strength $\gamma$")
    ax.set_ylabel(r"$\mathrm{Re}\,\lambda_{\infty}$  (signed log scale)")
    ax.set_title(f"{NAME} mode, A + B/L over L = 4 … {L_MAX}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    fig.savefig(DATA / f"{PREFIX}_thermodynamic_vs_gamma.png", dpi=220)


def plot_linear(fits):
    fig, ax = plt.subplots(figsize=(6.3, 4.0), layout="constrained")
    ax.plot(fits.gamma, fits.A.abs(), color="#23699a", marker="o", ms=5, lw=1.2)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Noise strength $\gamma$")
    ax.set_ylabel(r"$|\mathrm{Re}\,\lambda_\infty|$")
    ax.set_title(f"{NAME} mode, A + B/L over L = 4 … {L_MAX}")
    ax.grid(color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DATA / f"{PREFIX}_abs_thermodynamic_vs_gamma_linear.png", dpi=220)


def plot_notes(modes, fits):
    """(a) singlet sum and (b) Re λ/γ of the selected mode against 1/L, with the A + B/L fits;
    (c) |A| against γ, linear axes; (d) A/γ against γ."""
    modes = modes[[keep_gamma(g, zero=False) for g in modes.gamma]]
    fits = fits[[keep_gamma(g, zero=False) for g in fits.gamma]]
    norm = LogNorm(fits.gamma.min(), fits.gamma.max())
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4), layout="constrained")
    (ax_r, ax_l), (ax_a, ax_g) = axes
    x_fit = np.linspace(0, 0.27, 2)
    for gamma, group in modes.groupby("gamma"):
        color = cmap(norm(gamma))
        fit = fits[fits.gamma == gamma].iloc[0]
        if KIND != "gap":
            ax_r.plot(group.inv_L, group.singlet_sum, "o-", color=color, ms=4, lw=1)
        ax_l.plot(group.inv_L, group.re / gamma, "o", color=color, ms=4)
        ax_l.plot(x_fit, (fit.A + fit.B * x_fit) / gamma, "--", color=color, lw=0.8)
    for ax in (ax_l,) if KIND == "gap" else (ax_r, ax_l):
        ax.set_xticks([0, 1 / 6, 1 / 5, 1 / 4], ["0", "1/6", "1/5", "1/4"])
        ax.set_xlabel(r"$1/L$")
    ax_l.set_xlim(-0.005, 0.265)
    if KIND == "gap":     # the slowest mode is real everywhere: show the raw Re λ/γ per L instead of Im λ
        for L, marker, color in ((4, "o", "#9ec5ef"), (5, "s", "#4f94e0"), (6, "D", "#1c5aa6")):
            per_L = modes[modes.L == L]
            ax_r.plot(per_L.gamma, per_L.re / per_L.gamma, marker + "-", color=color, ms=4, lw=1, label=f"L = {L}")
        ax_r.plot(fits.gamma, fits.A_over_gamma, "o--", color="0.25", ms=3, lw=1, label=r"$A/\gamma$ ($L\to\infty$)")
        ax_r.axhline(-REF_RATE, ls=":", color="0.4", lw=1)
        ax_r.set_xscale("log")
        ax_r.set_xlabel(r"$\gamma$")
        ax_r.legend(frameon=False, loc="center right", fontsize=8)
    else:
        ax_r.set_xlim(0.15, 0.265)
    if KIND == "max":
        sizes = np.arange(4, L_MAX + 1)
        ax_r.plot(1 / sizes, sizes / 4, ":", color="0.4", lw=1, label=r"$L/4$")
        ax_r.legend(frameon=False, loc="lower left")
    if KIND == "gap":
        ax_r.set_ylabel(r"$\mathrm{Re}\,\lambda_{\rm gap}/\gamma$ per $L$")
    else:
        ax_r.set_ylabel(rf"$\bar R_{{j^*}} = \{KIND}_j \bar R_j$")
    ax_l.set_ylabel(r"$\mathrm{Re}\,\lambda_{j^*}/\gamma$")
    ax_a.plot(fits.gamma, fits.A.abs(), "o-", color="#23699a", ms=4, lw=1.1)
    ax_a.plot([0, fits.gamma.max()], [0, REF_RATE * fits.gamma.max()], ":", color="0.4", lw=1,
              label=rf"${REF_RATE}\gamma$")
    ax_a.set_xlim(0, None)
    ax_a.set_ylim(0, None)
    ax_a.set_xlabel(r"$\gamma$")
    ax_a.set_ylabel(r"$|A| = |\mathrm{Re}\,\lambda_\infty|$")
    ax_g.plot(fits.gamma, fits.A_over_gamma, "o-", color="#23699a", ms=4, lw=1.1)
    ax_g.axhline(-REF_RATE, ls=":", color="0.4", lw=1)
    ax_g.set_xscale("log")
    ax_g.set_xlabel(r"$\gamma$")
    ax_g.set_ylabel(r"$A/\gamma$")
    ax_a.legend(frameon=False, loc="upper left")
    for ax, tag, y in zip(axes.flat, "abcd", (0.05 if KIND == "gap" else 0.95, 0.05, 0.05, 0.05)):
        ax.text(0.97, y, f"({tag})", transform=ax.transAxes, ha="right", va="center", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.92", lw=0.6)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=[ax_r, ax_l], label=r"$\gamma$")
    fig.savefig(DATA / f"{PREFIX}_notes.png", dpi=220)


def main():
    modes = select_modes()
    modes.to_csv(DATA / f"{PREFIX}_modes.csv", index=False)
    fits = fit(modes)
    if fits.empty:
        print(f"{PREFIX}: no gamma with three sizes, modes only (L = {sorted(modes.L.unique())})")
    else:
        fits.to_csv(DATA / f"{PREFIX}_thermodynamic_fits.csv", index=False)
        plot_signed(fits)
        plot_linear(fits)
        plot_notes(modes, fits)
        print(fits.to_string(index=False))
    complex_modes = modes[modes.im > 0]
    if len(complex_modes):
        print("complex selected modes:\n" + complex_modes.to_string(index=False))


if __name__ == "__main__":
    main()

"""Singlet content R̄_j = L/4 + m_j Re[c_j Tr(R_j ΣR)] of every Liouvillian mode for two initial states.

Same Liouvillian (same eigenvalues λ_j and eigenmatrices R_j), only c_j = ⟨⟨l_j|ρ₀⟩⟩ changes with ρ₀:
|−⟩^⊗L (data/spectrum_L<L>_chxyz_g<γ>.csv) and the z-Néel state |↑↓↑↓…⟩ (`ed --init neel`,
data/spectrum_L<L>_chxyz_g<γ>_initneel.csv). m_j = 1 for a real mode, 2 for a pair (counted once, Im λ ≥ 0).
Usage: python plot_singlet_init.py [L] [γ]   (default 6 0.1). Writes data/singlet_init_L<L>_g<γ>.png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
INK, MUTED = "#0b0b0b", "#898781"
STATES = (("", r"$|-\rangle^{\otimes L}$ (scar)", "#2a78d6"), ("_initneel", r"z-Néel $|\uparrow\downarrow\uparrow\downarrow\cdots\rangle$", "#e34948"))


def modes(L, gamma, suffix):
    d = pd.read_csv(DATA / f"spectrum_L{L}_chxyz_g{gamma:g}{suffix}.csv")
    d = d[(d.gamma == gamma) & (d.im >= 0)].copy()
    d["rbar"] = L / 4 + np.where(d.im > 0, 2, 1) * d.cr_re
    d["steady"] = (d.re == 0) & (d.im == 0)
    return d


def main():
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    data = [(label, color, modes(L, gamma, sfx)) for sfx, label, color in STATES]
    a, b = data[0][2], data[1][2]
    assert np.allclose(np.sort(a.re), np.sort(b.re)) and np.allclose(np.sort(a.im), np.sort(b.im)), "different spectra"

    lo = min(d.rbar.min() for *_, d in data)
    hi = max(d.rbar.max() for *_, d in data)
    pad = 0.06 * (hi - lo)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharey=True, layout="constrained")
    for row, (label, color, d) in zip(axes, data):
        rest, ss = d[~d.steady], d[d.steady]
        low = rest.loc[rest.rbar.idxmin()]
        total = L / 4 + (d.rbar[~d.steady] - L / 4).sum()
        for ax, x in zip(row, ("re", "im")):
            ax.axhline(L / 4, ls=":", color=MUTED, lw=1)
            ax.scatter(rest[x].abs() if x == "im" else rest[x], rest.rbar, s=14, color=color, alpha=0.75,
                       edgecolors="white", linewidths=0.3, label="modes / pairs")
            ax.scatter(ss[x], ss.rbar, marker="*", s=180, color="#f0c419", edgecolors=INK, zorder=5,
                       label=r"steady state $\lambda = 0$")
            ax.scatter(abs(low[x]) if x == "im" else low[x], low.rbar, marker="v", s=90, facecolors="none",
                       edgecolors=INK, lw=1.2, zorder=6, label=r"min $\bar R_j$")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="0.92", lw=0.6)
        row[0].set_ylabel(r"$\bar R_j = L/4 + m_j\,\mathrm{Re}[c_j\,\mathrm{Tr}(R_j\Sigma R)]$")
        row[0].set_title(f"{label}:  $\\Sigma_j$ terms $\\to$ Tr$(\\rho_0\\Sigma R)$ = {total:.3f};  "
                         f"min $\\bar R$ = {low.rbar:.3f} at Re $\\lambda$ = {low.re:.3f}", fontsize=9.5, loc="left")
        row[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1][0].set_xlabel(r"$\mathrm{Re}\,\lambda_j$")
    axes[1][1].set_xlabel(r"$|\mathrm{Im}\,\lambda_j|$")
    axes[0][0].set_ylim(lo - pad, hi + pad)
    fig.suptitle(f"Same spectrum, two initial states: L = {L}, γ = {gamma:g} (xyz noise; dotted: L/4)", fontsize=11)
    out = DATA / f"singlet_init_L{L}_g{gamma:g}.png"
    fig.savefig(out, dpi=200)
    print(out)
    for label, _, d in data:
        rest = d[~d.steady]
        dev = (rest.rbar - L / 4).abs()
        print(label, "modes |Rbar - L/4| > 1e-2:", int((dev > 1e-2).sum()), "of", len(rest),
              "| min", round(rest.rbar.min(), 4), "max", round(rest.rbar.max(), 4))


if __name__ == "__main__":
    main()

"""Pauli-weight histogram of the minimum-singlet mode (scar init |−⟩^⊗L) and of the maximum-singlet mode
(z-Néel init), with the steady state subtracted.

Reads data/pauli_weight/spectrum_L<L>_chxyz_g<γ>[_initneel].csv (`ed --channel xyz [--init neel]` with the columns
pw0 … pwL, made by data/pauli_weight/run.sh). The mode is selected with `fit_min_singlet_mode.pick_mode` (the rule of
the lspec chapter). W(w) = Σ_{|P| = w} r_P², r_P = Tr(X P), |P| = number of non-identity sites, for
  ρ_ss = 𝟙/2^L (the steady-state row: W(0) = 1),
  ρ_k = ρ_ss + X_k, X_k = c_k R_k (c_k from the initial state; X_k is traceless, so W_ρk = W_ss + W_mode),
  the difference W_mode, and its shape p(w) = W_mode(w) / Σ_w W_mode.
Check: Σ_w w p(w) = −Re λ / (4γ) (xyz dissipator −4γ|P|; exact for a real mode).

Writes data/pauli_weight/mode_pauli_weight.csv (one row per init, L, γ, w) and
data/pauli_weight/mode_pauli_weight_<scar|neel>.png (p(w) against w, one panel per L, one line per γ).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from fit_min_singlet_mode import pick_mode

DIR = Path(__file__).resolve().parents[1] / "data" / "pauli_weight"
PATTERN = re.compile(r"^spectrum_L(\d+)_chxyz_g([0-9.e+-]+)(_initneel)?\.csv$")
CASES = {"scar": ("min", "minimum-singlet mode, initial state $|-\\rangle^{\\otimes L}$"),
         "neel": ("max", "maximum-singlet mode, initial state z-Néel")}


def histograms():
    rows = []
    for path in sorted(DIR.glob("spectrum_L*_chxyz_g*.csv")):
        match = PATTERN.match(path.name)
        if match is None:
            continue
        L, init = int(match.group(1)), "neel" if match.group(3) else "scar"
        spec = pd.read_csv(path)
        spec = spec[spec.gamma > 0]
        gamma = spec.gamma.iloc[0]
        cols = [f"pw{w}" for w in range(L + 1)]
        steady = spec[(spec.re == 0) & (spec.im == 0)]
        assert len(steady) == 1, path.name
        w_ss = steady[cols].to_numpy()[0]
        mode, singlet = pick_mode(spec, L, CASES[init][0])
        w_mode = mode[cols].to_numpy(dtype=float)
        p = w_mode / w_mode.sum()
        mean_w, mean_re = (np.arange(L + 1) * p).sum(), -mode.re / (4 * gamma)
        if mode.im == 0 and abs(mean_w - mean_re) > 1e-8 * mean_re:
            raise ValueError(f"{path.name}: <w> = {mean_w} from the histogram, {mean_re} from Re λ")
        for w in range(L + 1):
            rows.append(dict(init=init, L=L, gamma=gamma, re=mode.re, im=mode.im, singlet_sum=singlet,
                             mean_w=mean_w, mean_w_re=mean_re, w=w, W_ss=w_ss[w], W_rho=w_ss[w] + w_mode[w],
                             W_mode=w_mode[w], p=p[w]))
    return pd.DataFrame(rows).sort_values(["init", "L", "gamma", "w"], ignore_index=True)


def plot(table, init):
    data = table[table.init == init]
    sizes = sorted(data.L.unique())
    gammas = sorted(data.gamma.unique())
    norm, cmap = LogNorm(min(gammas), max(gammas)), plt.cm.viridis
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.6), squeeze=False, sharey=True)
    for ax, L in zip(axes[0], sizes):
        for g in gammas:
            d = data[(data.L == L) & (data.gamma == g)]
            ax.plot(d.w, d.p, "o-", ms=3.5, lw=1, color=cmap(norm(g)))
            ax.plot(d.mean_w.iloc[0], 1.02, "v", ms=5, color=cmap(norm(g)), clip_on=False)
        ax.set_title(f"L = {L}", pad=14)
        ax.set_xlabel("Pauli weight $w$")
        ax.set_xticks(range(L + 1))
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.92", lw=0.6)
    axes[0][0].set_ylabel(r"$p(w)$ of $X_k = c_k R_k$  ($\rho_k - \rho_{\rm ss}$)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes[0].tolist(), label=r"$\gamma$")
    fig.suptitle(f"{CASES[init][1]}, xyz noise (triangles: $\\langle w\\rangle = -\\mathrm{{Re}}\\,\\lambda/4\\gamma$)",
                 fontsize=10, y=1.04)
    out = DIR / f"mode_pauli_weight_{init}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


def main():
    table = histograms()
    table.to_csv(DIR / "mode_pauli_weight.csv", index=False)
    for init in sorted(table.init.unique()):
        plot(table, init)
    wide = table.pivot_table(index=["init", "L", "gamma"], columns="w", values="p")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 160):
        print(wide)


if __name__ == "__main__":
    main()

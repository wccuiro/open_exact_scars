"""|Re λ| − 8γ of the selected Liouvillian modes against γ for every L, xyz noise: the minimum-singlet mode of |−⟩^⊗L and the
maximum-singlet mode of the z-Néel state (selection of fit_min_singlet_mode.py).

Finite γ: data/finite_gamma/modes_L<L>_w<w_max>.csv (scripts/finite_gamma_modes.py; w_max = L is the exact 𝓛, smaller
w_max a Pauli-weight cut). γ → 0 at fixed L: data/finite_gamma/gamma0_*.log (energy-diagonal rate matrix from the
eigenstates of H; valid for γ ≪ the level spacing of H), drawn as the lines (|κ_L| − 8) γ. Linear axes. Dense ED (L ≤ 6, data/) as crosses.
Writes data/finite_gamma/finite_gamma_modes.png and finite_gamma_modes.csv (finite-γ rows plus the γ → 0 rows, gamma = 0).
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DIR = DATA / "finite_gamma"
INITS = {"minus-x": ("scar $|-\\rangle^{\\otimes L}$: minimum-singlet mode", "min_singlet_modes.csv"),
         "neel": ("z-Néel: maximum-singlet mode", "max_singlet_initneel_modes.csv")}


def gamma0():
    rows = []
    for path in sorted(DIR.glob("gamma0_*.log")):
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"L = (\d+), init (\S+): κ = Re λ/γ = (\S+), <w> = (\S+)", line)
            if m:
                rows.append(dict(L=int(m[1]), init=m[2], kappa=float(m[3]), mean_w=float(m[4])))
    return pd.DataFrame(rows).drop_duplicates(["L", "init"]).sort_values(["init", "L"])


def main():
    finite = pd.concat([pd.read_csv(p) for p in sorted(DIR.glob("modes_L*_w*.csv"))], ignore_index=True)
    finite["re_over_gamma"] = finite.re / finite.gamma
    g0 = gamma0()
    sizes = sorted(set(finite.L) | set(g0.L))
    cmap = plt.cm.viridis
    color = {L: cmap((L - min(sizes)) / max(1, max(sizes) - min(sizes))) for L in sizes}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=False)
    for ax, (init, (title, ed_file)) in zip(axes, INITS.items()):
        d = finite[finite.init == init]
        for (L, w), run in d.groupby(["L", "w_max"]):
            run = run.sort_values("gamma")
            exact = w >= L
            style = "o-" if exact else {4: "v:", 5: "s--", 6: "^-."}.get(w, "d--")
            ax.plot(run.gamma, run.re.abs() - 8 * run.gamma, style, ms=3.5, lw=1.2, color=color[L],
                    label=f"L = {L}" + ("" if exact else f", $w\\leq {w}$"))
        gg = np.array([0.0, 10.0])
        for _, r in g0[g0.init == init].iterrows():
            ax.plot(gg, (abs(r.kappa) - 8) * gg, ":", lw=0.9, color=color[r.L])
        ed = DATA / ed_file
        if ed.exists():
            e = pd.read_csv(ed)
            e = e[(e.gamma >= 0.01) & (e.L <= 6)]
            ax.plot(e.gamma, e.re.abs() - 8 * e.gamma, "x", ms=6, color="0.3", label="dense ED")
        ax.plot([], [], ":", color="0.4", label=r"$\gamma\to0$ at fixed L: $(|\kappa_L| - 8)\gamma$")
        ax.set_xlim(0, 10.3)
        top = (d.re.abs() - 8 * d.gamma).max()
        ax.set_ylim(-0.05 * top, 1.25 * top)   # the γ → 0 lines leave the frame
        ax.set_xlabel("γ")
        ax.set_ylabel(r"$|\mathrm{Re}\,\lambda| - 8\gamma$")
        ax.set_title(title, fontsize=10)
        ax.grid(color="0.92", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(DIR / "finite_gamma_modes.png", dpi=200)
    g0_rows = g0.assign(gamma=0.0, re_over_gamma=g0.kappa, w_max=g0.L)
    pd.concat([finite, g0_rows], ignore_index=True).to_csv(DIR / "finite_gamma_modes.csv", index=False)
    print(f"wrote {DIR / 'finite_gamma_modes.png'}")


if __name__ == "__main__":
    main()

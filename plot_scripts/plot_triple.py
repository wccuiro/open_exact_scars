"""Three-site transverse observable O = <A>^2 + <B>^2 from the exact Lindblad evolution (states --triple 1).

A_j + i B_j = (sigma^x + i sigma^y)^{x3} on the sites (j, j+1, j+2):
    A = xxx - xyy - yxy - yyx,  B = yxx + xyx + xxy - yyy   (Hermitian, every string of weight 3),
<A>, <B> averaged over j (columns A3, B3). A rotation about z rotates (A, B) by 3 phi, so O does not see the precession;
O = 1 on the scar at gamma = 0. Quench from |->^L, xyz noise (user's gamma, every Pauli at 4 gamma): with dissipation
alone every Bloch vector shrinks as e^{-4 gamma t}, so O = e^{-24 gamma t} (dashed line 24 t).

Plots -ln[O(t)/O(0)]/gamma against t, one column per L; top: every kept time, bottom: t <= T_ZOOM. Points with
O < O_MIN are dropped (round-off of the exact evolution). triple_gap.png has no fits.

triple_fit.png: -ln O/gamma = 24 t + b3 t^2 (intercept fixed, unweighted least squares over 0 < t <= T_FIT, every gamma
whose data cover the window; L = 8, 10 fill the ring by t ~ 1 - 2, so the window is short) and the fit-free
(y - 24 t)/t^2, with m_perp of the same runs for comparison, 2 (-ln m_perp/gamma - 4 t)/t^2 (the b_p of 4 t + b_p t^2/2;
-ln O/gamma = 2 (12 t + b3 t^2/2), so b3 is the slope of the three-site kernel K_3 = 12 + b3 tau).
Usage: python plot_scripts/plot_triple.py [dir]   (default data/triple_lindblad)
Writes <dir>/triple_gap.png and <dir>/triple_fit.png.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "triple_lindblad"
PATTERN = re.compile(r"states_minus-x_L(\d+)_g([0-9.e-]+)_chxyz\.csv$")
O_MIN = 1e-10
T_ZOOM = 3
T_FIT = 2


def load():
    rows = []
    for path in sorted(ROOT.glob("states_minus-x_L*_chxyz.csv")):
        match = PATTERN.match(path.name)
        if not match or float(match[2]) == 0:
            continue
        d = pd.read_csv(path, usecols=["L", "gamma", "t", "mx", "my", "A3", "B3"])
        d["O"] = d.A3**2 + d.B3**2
        d["y"] = -np.log(d.O / d.O.iloc[0]) / d.gamma
        d["yp"] = -np.log(np.hypot(d.mx, d.my)) / d.gamma
        rows.append(d[d.O > O_MIN])
    return pd.concat(rows, ignore_index=True)


def fit_b3(s, t_fit=T_FIT):
    """b3 of y = 24 t + b3 t^2 over 0 < t <= t_fit (None if the data do not reach t_fit)."""
    s = s[(s.t > 0) & (s.t <= t_fit + 1e-9)]
    if s.t.max() < t_fit - 1e-9:
        return None
    x = s.t.to_numpy()
    return np.sum(x**2 * (s.y - 24 * x)) / np.sum(x**4)


def plot_fit(table):
    sizes = sorted(table.L.unique())
    gammas = sorted(table.gamma.unique())
    color_of = dict(zip(gammas, plt.cm.viridis(np.linspace(0, 0.92, len(gammas)))))
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 8), constrained_layout=True, squeeze=False)
    for col, size in enumerate(sizes):
        ax, ax_b = axes[:, col]
        d = table[(table.L == size) & (table.t > 0) & (table.t <= T_ZOOM)]
        for gamma, s in d.groupby("gamma"):
            b3 = fit_b3(s)
            if b3 is None:
                continue
            c = color_of[gamma]
            ax.plot(s.t, s.y, color=c, lw=1.4, label=rf"{gamma:g}: $b_3$ = {b3:.2f}")
            tl = np.linspace(0, T_ZOOM, 200)
            ax.plot(tl, 24 * tl + b3 * tl**2, color=c, lw=1, ls="--")
            ax_b.plot(s.t, (s.y - 24 * s.t) / s.t**2, color=c, lw=1.4, label=f"{gamma:g}")
            print(f"L = {size}, gamma {gamma:g}: b3 = {b3:.3f} (t <= {T_FIT})")
        p = d[d.gamma == min(gammas)]
        ax_b.plot(p.t, 2 * (p.yp - 4 * p.t) / p.t**2, color="k", lw=1.2, ls="--",
                  label=rf"$m_\perp$, $\gamma$ = {min(gammas):g}: $2(y_\perp-4t)/t^2$")
        tl = np.linspace(0, T_ZOOM, 2)
        ax.plot(tl, 24 * tl, color="0.35", ls=":", lw=1, label=r"$24t$")
        ax.axvline(T_FIT, color="0.5", lw=0.8)
        ax_b.axvline(T_FIT, color="0.5", lw=0.8)
        ax.set(xlim=(0, T_ZOOM), ylim=(0, None), xlabel=r"$t$", ylabel=r"$-\ln O/\gamma$",
               title=rf"L = {size}: $24t+b_3t^2$ over $t\leq{T_FIT}$ (dashed)")
        ax_b.set(xlim=(0, T_ZOOM), ylim=(0, 8), xlabel=r"$t$", ylabel=r"effective $b_3$: $(-\ln O/\gamma-24t)/t^2$",
                 title=f"L = {size}: fit-free slope")
        ax.legend(title=r"$\gamma$", fontsize=8)
        ax_b.legend(title=r"$\gamma$", fontsize=8, ncol=2)
        for a in (ax, ax_b):
            a.grid(alpha=0.3)
    fig.savefig(ROOT / "triple_fit.png", dpi=150)
    plt.close(fig)


def main():
    table = load()
    sizes = sorted(table.L.unique())
    gammas = sorted(table.gamma.unique())
    color_of = dict(zip(gammas, plt.cm.viridis(np.linspace(0, 0.92, len(gammas)))))
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.2 * len(sizes), 8), constrained_layout=True, squeeze=False)
    for col, size in enumerate(sizes):
        for row, t_max in enumerate((None, T_ZOOM)):
            ax = axes[row, col]
            d = table[table.L == size]
            if t_max is not None:
                d = d[d.t <= t_max]
            for gamma, s in d.groupby("gamma"):
                ax.plot(s.t, s.y, color=color_of[gamma], lw=1.4, label=f"{gamma:g}")
            end = d.t.max()
            tl = np.linspace(0, end, 200)
            ax.plot(tl, 24 * tl, color="0.35", ls="--", lw=1, label=r"$24t$ (dissipation only)")
            ax.set(xlim=(0, end), ylim=(0, 1.05 * d.y.max()), xlabel=r"$t$",
                   title=f"L = {size}" + ("" if t_max is None else rf", $t\leq{t_max}$"))
            ax.grid(alpha=0.3)
            if col == 0:
                ax.set_ylabel(r"$-\ln[O(t)/O(0)]/\gamma$,  $O=\langle A\rangle^2+\langle B\rangle^2$")
            print(f"L = {size}, t <= {end:g}: " + ", ".join(
                f"gamma {g:g} to t = {s.t.max():.2f}" for g, s in d.groupby("gamma")))
    axes[0, 0].legend(title=r"$\gamma$", fontsize=8)
    fig.suptitle(r"three-site $A+iB=(\sigma^x+i\sigma^y)^{\otimes 3}$, exact Lindblad, quench from "
                 r"$|-\rangle^{\otimes L}$, xyz noise")
    out = ROOT / "triple_gap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(out)
    plot_fit(table)


if __name__ == "__main__":
    main()

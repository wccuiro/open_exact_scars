"""Log of the singlet-density gap, divided by gamma, against t on linear axes (KJMA quench sweep).

Reads singlet_avrami.csv (written by plot_singlet_avrami.py: n_s(t) = (1/L) sum_j <R_{j,j+1}>, trajectory mean and
standard error, quench from |->^L, xyz noise, user's gamma) and plots

    Y(t)/gamma = -ln[(1/4 - n_s(t)) / (1/4)] / gamma = -ln[1 - 4 n_s(t)] / gamma

against t, both axes linear, t <= T_MAX, one panel per L. The gap is divided by its t = 0 value 1/4 before the log so that
Y(0) = 0. Independent spins (every Bloch vector decays at 4 gamma, 1/4 - <R> = |m|^2/4) give Y/gamma = 8 t, the same
line for every gamma (dashed); if the KJMA picture holds, Y/gamma does not depend on gamma either. Points are kept
while 1 - 4 n_s > max(0.05, 12 standard errors of n_s) (as in plot_singlet_avrami.py) and n_s > max(3 standard
errors, 1e-6) (at small gamma the earliest times have too few kicked trajectories).

Usage: python plot_scripts/plot_singlet_gap.py [sweep_dir]   (default data/kjma_sweep)
Writes <sweep_dir>/singlet_gap.png and singlet_gap_fit_L<L>.png (largest L, gamma >= GAMMA_MIN: fit 8 t + b t^2/2 over t <= T_FIT,
weighted by the errors and with equal weight per gamma; the line uses the mean of the two b). b is the slope of the
kernel K(tau) = 8 + b tau, Y/gamma = int_0^t K, the convention of Gamma = [a gamma + sqrt(a^2 gamma^2 + 2 b gamma)]/2.
The fit figure also draws the single-kick kernel at phase 0 (MPS, L = 48, kick at t = 0 on |->, Z only: X is a phase
on |->, Y = Z; K = 8 sum_j <R_j>, K(0) = 8), integrated, while the two largest bond dimensions agree to 1 %, and the
fit-free b_eff(t) = 2 (Y/gamma - 8 t)/t^2 of the quench and of the single kick.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notes_layout import GAMMA_MIN
from single_kick_phase0_heatmap import integrated_kernel

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "kjma_sweep"
T_MAX = 40  # linear time axis up to here (the small-gamma runs go on to t ~ 1700, in the finite-ring regime)
T_FIT = 8   # fit window of 8 t + b t^2 (largest L, before the ring is filled)
T_SHOW = 20  # time axis of the fit figure
MPS_CHI = (1024, 2048)  # phase-0 single kick: last bond dimension, checked against the one before


def main():
    table = pd.read_csv(ROOT / "singlet_avrami.csv")
    one_minus = 1 - 4 * table.n_s
    # also drop the early times where n_s is not resolved from 0 (at small gamma few trajectories have a kick yet)
    table = table[(table.t > 0) & (one_minus > np.maximum(0.05, 12 * table.n_s_sem))
                  & (table.n_s > np.maximum(3 * table.n_s_sem, 1e-6))].copy()
    table["y"] = -np.log(1 - 4 * table.n_s) / table.gamma
    table["y_sem"] = 4 * table.n_s_sem / (1 - 4 * table.n_s) / table.gamma
    sizes = sorted(table.L.unique())
    gammas = sorted(table.gamma.unique())
    colors = plt.cm.viridis(np.linspace(0, 0.92, len(gammas)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True, constrained_layout=True)
    t_line = np.linspace(0.05, T_MAX, 200)
    for ax, size in zip(axes.flat, sizes):
        for gamma, color in zip(gammas, colors):
            s = table[(table.L == size) & (table.gamma == gamma)]
            if s.empty:
                continue
            ax.plot(s.t, s.y, color=color, lw=1.3, label=f"{gamma:g}")
            ax.fill_between(s.t, s.y - s.y_sem, s.y + s.y_sem, color=color, alpha=0.25, lw=0)
        ax.plot(t_line, 8 * t_line, color="0.35", ls="--", lw=1, label=r"$8t$")
        ax.set(title=f"L = {size}")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$-\ln\!\left[\left(\frac{1}{4}-n_s\right)/\frac{1}{4}\right]/\gamma$")
    for ax in axes[1]:
        ax.set_xlabel(r"$t$")
    axes[0, 0].set_ylim(0, 1100)
    axes[0, 0].set_xlim(0, T_MAX)
    axes[0, 0].legend(title=r"$\gamma$", fontsize=8, ncol=2)
    fig.suptitle(r"$n_s=\sum_j\langle R_{j,j+1}\rangle/L$, quench from $|-\rangle^{\otimes L}$, xyz noise "
                 r"(dashed: independent spins, $8t$)")
    fig.savefig(ROOT / "singlet_gap.png", dpi=150)
    plt.close(fig)
    plot_fit(table, sizes[-1], dict(zip(gammas, colors)))


def fit_b(s, weight, a=8):
    """b of Y/gamma = a t + b t^2/2 (a t exact: dissipation alone), weighted least squares."""
    x, y = s.t.to_numpy(), s.y.to_numpy()
    if weight == "errors":
        w = 1 / s.y_sem.clip(lower=1e-9).to_numpy()
    else:  # every gamma the same total weight
        w = np.sqrt(1 / s.groupby("gamma").t.transform("size").to_numpy())
    u = x**2 / 2
    return np.sum(w**2 * u * (y - a * x)) / np.sum(w**2 * u**2)


def plot_fit(table, size, color_of, a=8, obs="singlet", sym="b", ylabel=r"$-\ln[1-4n_s]/\gamma$",
             name="singlet_gap"):
    """Largest L: data, the fit a t + b t^2/2 over t <= T_FIT and the phase-0 single kick; b_eff(t) on the right.

    table: columns L, gamma, t, y = Y/gamma, y_sem; only gamma >= GAMMA_MIN enters (smaller gamma: finite-size regime).
    Writes <ROOT>/<name>_fit_L<size>.png."""
    data = table[(table.L == size) & (table.gamma >= GAMMA_MIN)]
    s = data[data.t <= T_FIT]
    b = {wt: fit_b(s, wt, a) for wt in ("errors", "equal")}
    for wt, val in b.items():
        print(f"{obs}: L = {size}, t <= {T_FIT}, weights {wt}: {sym} = {val:.3f}")
    b_mid = 0.5 * (b["errors"] + b["equal"])
    t_k, int_k = integrated_kernel(obs, ROOT.parent / "single_kick_mps" / "torch_f32", MPS_CHI)
    b_kick = 2 * (int_k[1:] - a * t_k[1:]) / t_k[1:] ** 2
    print(f"phase-0 single kick (chi {MPS_CHI[1]}, t <= {t_k[-1]:g}): b_eff at t = 2 ... {t_k[-1]:g}: "
          f"{b_kick[t_k[1:] >= 2].min():.3f} – {b_kick[t_k[1:] >= 2].max():.3f}")
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    t_line = np.linspace(0, T_SHOW, 300)
    for gamma, color in color_of.items():
        g = data[(data.gamma == gamma) & (data.t <= T_SHOW)]
        if g.empty:
            continue
        ax.plot(g.t, g.y, color=color, lw=1.3, label=f"{gamma:g}")
        ax.fill_between(g.t, g.y - g.y_sem, g.y + g.y_sem, color=color, alpha=0.25, lw=0)
        ax_r.plot(g.t, 2 * (g.y - a * g.t) / g.t**2, color=color, lw=1.2)
    lo, hi = sorted(b.values())
    ax.fill_between(t_line, a * t_line + lo * t_line**2 / 2, a * t_line + hi * t_line**2 / 2, color="#eb6834",
                    alpha=0.25, lw=0)
    ax.plot(t_line, a * t_line + b_mid * t_line**2 / 2, color="#eb6834", lw=2,
            label=rf"${a}t+{sym}t^2/2$, ${sym}={b_mid:.2f}$ ({lo:.2f}–{hi:.2f})")
    ax.plot(t_k, int_k, color="k", lw=2, label=rf"one kick, phase 0: $\int_0^t K$ (MPS $L=48$)")
    ax.plot(t_line, a * t_line, color="0.35", ls="--", lw=1, label=rf"${a}t$ (dissipation only)")
    ax_r.axhspan(lo, hi, color="#eb6834", alpha=0.25, lw=0)
    ax_r.axhline(b_mid, color="#eb6834", lw=2)
    ax_r.plot(t_k[1:], b_kick, color="k", lw=2)
    for axis in (ax, ax_r):
        axis.axvspan(0, T_FIT, color="0.5", alpha=0.08, lw=0)
        axis.grid(alpha=0.3)
        axis.set_xlim(0, T_SHOW)
        axis.set_xlabel(r"$t$")
    ax_r.set_ylim(0, 2 * b_mid)
    ax.set_ylim(0, (a * T_SHOW + hi * T_SHOW**2 / 2) * 1.05)
    ax.set_ylabel(ylabel)
    ax_r.set_ylabel(rf"effective ${sym}$: $2\,(Y/\gamma-{a}t)/t^2$")
    ax.set_title(rf"L = {size}, $\gamma\geq{GAMMA_MIN:g}$: fit over t ≤ {T_FIT:g} (shaded)", fontsize=11)
    ax_r.set_title("fit-free (black: one kick at phase 0)", fontsize=11)
    ax.legend(title=r"$\gamma$", fontsize=8, ncol=2)
    fig.savefig(ROOT / f"{name}_fit_L{size}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

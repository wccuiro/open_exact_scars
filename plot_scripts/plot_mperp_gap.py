"""Log of the transverse magnetization, divided by gamma, against t on linear axes (KJMA quench sweep).

Reads the quench files written by data/bashes/kjma/analyze.py (<sweep>/kjma_plan_r0.125/quench_L<L>_g<γ>_dt<dt>_n<N>.csv:
trajectory-averaged m_x, m_y, m_perp = sqrt(m_x^2 + m_y^2), their standard errors and covariance; quench from |->^L,
xyz noise, user's gamma) and plots

    Y(t)/gamma = -ln[m_perp(t) / m_perp(0)] / gamma        (m_perp(0) = 1)

against t, one panel per L, t <= T_MAX. Independent spins (every Bloch vector decays at 4 gamma) give 4 t (dashed). The
black curve is the single kick at phase 0 (MPS, L = 48), int_0^t K_perp with K_perp = 2 sum_j [1 - m_j . m_ref],
while its two largest bond dimensions agree to 1 % (single_kick_phase0_heatmap.integrated_kernel). Points are kept
while m_perp > max(0.05, 12 standard errors) and 1 - m_perp > max(3 standard errors, 1e-6) (as for the singlet plot).
Usage: python plot_scripts/plot_mperp_gap.py [sweep_dir]   (default data/kjma_sweep)
Writes <sweep_dir>/mperp_gap.png (every L, t <= T_MAX), mperp_gap_L<L>.png (largest L, t <= T_ZOOM, no fit) and
mperp_gap_fit_L<L>.png (largest L: fit 4 t + b_p t^2/2 over t <= 8, plot_singlet_gap.plot_fit) and
mperp_gap_fullwindow_L<L>.png (the same fit over every kept time, per gamma and for all gammas >= 0.01; b_p of every
(L, gamma) against the end of its window).
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notes_layout import GAMMA_MIN
from plot_singlet_gap import fit_b, plot_fit
from single_kick_phase0_heatmap import integrated_kernel, kernel

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "kjma_sweep"
ANALYSIS = "kjma_plan_r0.125"
PATTERN = re.compile(r"quench_L(\d+)_g([0-9.e-]+)_dt([0-9.]+)_n(\d+)\.csv$")
T_MAX = 40   # as singlet_gap.png
T_ZOOM = 20  # as singlet_gap_fit_L24.png


def load():
    rows = []
    for path in sorted((ROOT / ANALYSIS).glob("quench_L*.csv")):
        match = PATTERN.match(path.name)
        if not match:
            continue
        d = pd.read_csv(path, usecols=["t", "mx", "my", "m_perp", "mx_sem", "my_sem", "mxmy_cov"])
        d["L"], d["gamma"] = int(match[1]), float(match[2])
        rows.append(d)
    table = pd.concat(rows, ignore_index=True)
    m = table.m_perp
    m0 = table.groupby(["L", "gamma"]).m_perp.transform("first")
    sem = np.sqrt((table.mx**2 * table.mx_sem**2 + table.my**2 * table.my_sem**2
                   + 2 * table.mx * table.my * table.mxmy_cov).clip(lower=0)) / m
    table = table.assign(sem=sem, y=-np.log(m / m0) / table.gamma, y_sem=sem / m / table.gamma)
    keep = (table.t > 0) & (m > np.maximum(0.05, 12 * sem)) & (1 - m > np.maximum(3 * sem, 1e-6))
    return table[keep]


def draw(ax, table, size, color_of, t_max, kick):
    for gamma, color in color_of.items():
        s = table[(table.L == size) & (table.gamma == gamma) & (table.t <= t_max)]
        if s.empty:
            continue
        ax.plot(s.t, s.y, color=color, lw=1.3, label=f"{gamma:g}")
        ax.fill_between(s.t, s.y - s.y_sem, s.y + s.y_sem, color=color, alpha=0.25, lw=0)
    t_line = np.linspace(0, t_max, 200)
    ax.plot(*kick, color="k", lw=2, label=r"one kick, phase 0: $\int_0^tK_\perp$ (MPS $L=48$)")
    ax.plot(t_line, 4 * t_line, color="0.35", ls="--", lw=1, label=r"$4t$ (dissipation only)")
    ax.set(title=f"L = {size}", xlim=(0, t_max))
    ax.grid(alpha=0.3)


def plot_full_window(table, size, color_of, ylabel):
    """Fit 4 t + b_p t^2/2 over every kept time: L = size per gamma and all gammas together (left); b_p of every
    (L, gamma) against the end of its window (right), with the phase-0 single kick (4 + b_p tau over its window).
    Only gamma >= GAMMA_MIN (the smaller gamma are not used)."""
    t_k, k_k, tau_c = kernel("mperp", ROOT.parent / "single_kick_mps" / "torch_f32")
    s = (t_k >= 1) & (t_k < tau_c)
    b_kick = np.sum(t_k[s] * (k_k[s] - 4)) / np.sum(t_k[s] ** 2)
    table = table[table.gamma >= GAMMA_MIN]
    color_of = {g: c for g, c in color_of.items() if g >= GAMMA_MIN}
    data = table[table.L == size]
    b_all = {wt: fit_b(data, wt, 4) for wt in ("errors", "equal")}
    for L, d in table.groupby("L"):
        print(f"full window, gamma >= {GAMMA_MIN:g}, L = {L} (t <= {d.t.max():.1f}): b_p = {fit_b(d, 'errors', 4):.3f} "
              f"(errors), {fit_b(d, 'equal', 4):.3f} (equal per gamma)")
    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for gamma, color in color_of.items():
        g = data[data.gamma == gamma]
        if g.empty:
            continue
        b = fit_b(g, "errors", 4)
        ax.plot(g.t, g.y, color=color, lw=1.3, label=rf"{gamma:g}: $b_p$ = {b:.2f}")
        ax.fill_between(g.t, g.y - g.y_sem, g.y + g.y_sem, color=color, alpha=0.25, lw=0)
        tl = np.linspace(0, g.t.max(), 200)
        ax.plot(tl, 4 * tl + b * tl**2 / 2, color=color, lw=1, ls="--")
    tl = np.linspace(0, data.t.max(), 300)
    for wt, ls in (("errors", "-"), ("equal", ":")):
        ax.plot(tl, 4 * tl + b_all[wt] * tl**2 / 2, color="#eb6834", lw=2, ls=ls,
                label=rf"all $\gamma$ ({wt}): $b_p$ = {b_all[wt]:.2f}")
    ax.plot(tl, 4 * tl, color="0.35", ls="--", lw=1, label=r"$4t$")
    ax.set(xlabel=r"$t$", ylabel=ylabel, xlim=(0, data.t.max()), ylim=(0, 1.1 * data.y.max()),
           title=rf"L = {size}: $4t+b_pt^2/2$ over each full window (dashed: per $\gamma$)")
    ax.legend(title=r"$\gamma$ (fit weighted by errors)", fontsize=7.5, ncol=2)
    ax.grid(alpha=0.3)
    markers = dict(zip(sorted(table.L.unique()), "osD^"))
    for L, mk in markers.items():
        rows = [(g.t.max(), fit_b(g, "errors", 4), gamma) for gamma, g in table[table.L == L].groupby("gamma")]
        end, b, gam = map(np.array, zip(*rows))
        ax_r.plot(end, b, color="0.4", lw=0.8, zorder=1)
        ax_r.scatter(end, b, c=[color_of[x] for x in gam], marker=mk, s=40, edgecolor="k", lw=0.5, zorder=2,
                     label=f"L = {L}")
    ax_r.axhline(b_kick, color="k", lw=1.5, ls="--",
                 label=rf"one kick, phase 0: $4+b_p\tau$, $b_p$ = {b_kick:.2f}")
    ax_r.set(xscale="log", xlabel=r"end of the fit window $t_{\rm end}$ ($m_\perp$ = 0.05)", ylabel=r"$b_p$",
             title=r"$b_p$ of each $(L,\gamma)$ over its full window (colour: $\gamma$)")
    ax_r.legend(fontsize=8)
    ax_r.grid(alpha=0.3, which="both")
    fig.savefig(ROOT / f"mperp_gap_fullwindow_L{size}.png", dpi=150)
    plt.close(fig)


def main():
    table = load()
    sizes = sorted(table.L.unique())
    gammas = sorted(table.gamma.unique())
    color_of = dict(zip(gammas, plt.cm.viridis(np.linspace(0, 0.92, len(gammas)))))
    kick = integrated_kernel("mperp", ROOT.parent / "single_kick_mps" / "torch_f32")
    ylabel = r"$-\ln[m_\perp(t)/m_\perp(0)]/\gamma$"

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True, constrained_layout=True)
    for ax, size in zip(axes.flat, sizes):
        draw(ax, table, size, color_of, T_MAX, kick)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel(r"$t$")
    axes[0, 0].set_ylim(0, None)
    axes[0, 0].legend(title=r"$\gamma$", fontsize=8, ncol=2)
    fig.suptitle(r"$m_\perp$ from trajectory-averaged $m_x, m_y$, quench from $|-\rangle^{\otimes L}$, xyz noise")
    fig.savefig(ROOT / "mperp_gap.png", dpi=150)
    plt.close(fig)

    size = sizes[-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.6), constrained_layout=True)
    draw(ax, table, size, color_of, T_ZOOM, kick)
    top = table[(table.L == size) & (table.t <= T_ZOOM)].y.max()
    ax.set(xlabel=r"$t$", ylabel=ylabel, ylim=(0, 1.05 * top))
    ax.legend(title=r"$\gamma$", fontsize=8, ncol=2)
    fig.savefig(ROOT / f"mperp_gap_L{size}.png", dpi=150)
    plt.close(fig)
    plot_fit(table, size, color_of, a=4, obs="mperp", sym="b_p", ylabel=ylabel, name="mperp_gap")
    plot_full_window(table, size, color_of, ylabel)

    t_k, i_k = kick
    print(f"single kick, phase 0: int K_perp at t = 1, 2, 3, 4, 5:",
          [round(float(np.interp(x, t_k, i_k)), 2) for x in (1, 2, 3, 4, 5)], f"(converged to t = {t_k[-1]:g})")
    for gamma in gammas:
        s = table[(table.L == size) & (table.gamma == gamma)]
        if not s.empty:
            print(f"L = {size}, gamma {gamma:g}: Y/gamma at t = 1, 2, 3, 4, 5:",
                  [round(float(np.interp(x, s.t, s.y, left=np.nan)), 2) for x in (1, 2, 3, 4, 5)])


if __name__ == "__main__":
    main()

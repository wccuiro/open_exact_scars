"""One kick at phase 0: heat map of the local damage against tau and the slope of its kernel K.

MPS runs of julia/single_kick_mps.jl (torch_f32, L = 48, sigma^z kick on site 24 of |->^L at t = 0, dt = 0.1, h = 1).
At phase 0 the sigma^x kick is a phase on |-> and sigma^y gives the same state as sigma^z, so with xyz noise (rate gamma
per axis) the kernel is twice the sigma^z one. Observables (--obs):
  singlet  <R_{j,j+1}> per bond,                        K = 4 * 2 * sum_j <R_j>,   K(0) = 8  (Y = -ln[1 - 4 n_s])
  mperp    d_j = 1 - m_j . m_ref(tau) per site,          K = 2 * sum_j d_j,         K(0) = 4  (Y = -ln m_perp)
           (m_ref = (-cos tau, -sin tau): the unkicked precessing spin; d = 2 on the kicked site at tau = 0)

Panels (shared tau axis):
  (a) the local damage, largest chi, against tau and the position r relative to the kicked site; cyan contour at
      BORDER (the fronts); dashed: the two largest bond dimensions differ by 1 % in K.
  (b) K(tau) for chi = 512, 1024, 2048 (with --fits: the lines fitted over the converged window).
  (c) local slope dK/dtau (line over tau +- 0.5) for the same bond dimensions.

Usage: python plot_scripts/single_kick_phase0_heatmap.py [--obs singlet|mperp] [--no-fits] [--dir data/single_kick_mps/torch_f32]
Writes single_kick_phase0_heatmap.png (singlet) or single_kick_phase0_heatmap_mperp.png in that folder.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parents[1] / "data" / "single_kick_mps" / "torch_f32"
CHIS = (512, 1024, 2048)
BORDER = 0.02
FIT_FROM = 1.0  # the first unit of tau is the burst (singlet: K(0.5) = 10.3, K(1) = 10.1)
HALF = 0.5      # half width of the local-slope window
COLORS = {512: "#9ecae1", 1024: "#4292c6", 2048: "#08306b"}
OBS = {
    # weight: K = weight * sum of the field; offset: position of entry j relative to site j; vmax: colour cap
    "singlet": dict(weight=8, offset=0.5, vmax=0.15, a=8, out="single_kick_phase0_heatmap.png",
                    field=r"$\langle R_{j,j+1}\rangle$", kernel=r"$K=8\sum_j\langle R_j\rangle$",
                    position=r"bond position $r$ from the kicked site"),
    "mperp": dict(weight=2, offset=0.0, vmax=1.0, a=4, out="single_kick_phase0_heatmap_mperp.png",
                  field=r"$d_j=1-\mathbf{m}_j\cdot\hat m_{\rm ref}(\tau)$", kernel=r"$K_\perp=2\sum_j d_j$",
                  position=r"site position $r$ from the kicked site"),
}


def profile(obs, chi, directory=DIR):
    """Local damage of one run as (tau, position array, field[tau, position])."""
    d = pd.read_csv(directory / f"profile_L48_m0_chi{chi}.csv")
    if obs == "singlet":
        field = d.pivot(index="t", columns="site", values="R").iloc[:, :-1]  # the last site carries no bond
    else:
        d["damage"] = 1 + d.mx * np.cos(d.t) + d.my * np.sin(d.t)
        field = d.pivot(index="t", columns="site", values="damage")
    r = np.arange(field.shape[1]) + OBS[obs]["offset"] - int(d.L.iloc[0]) // 2
    return field.index.to_numpy(), r, field.to_numpy()


def kernel(obs, directory=DIR, chis=CHIS[-2:]):
    """K(tau) of the largest chi and the first tau where it differs by 1 % from the smaller chi."""
    (t_lo, _, f_lo), (t_hi, _, f_hi) = (profile(obs, c, directory) for c in chis)
    w = OBS[obs]["weight"]
    k_lo, k_hi = w * f_lo.sum(axis=1), w * f_hi.sum(axis=1)
    bad = np.abs(k_lo[np.isin(t_lo, t_hi)] / k_hi[np.isin(t_hi, t_lo)] - 1) > 0.01
    tau_c = t_lo[np.isin(t_lo, t_hi)][bad.argmax()] if bad.any() else t_hi[-1]
    return t_hi, k_hi, tau_c


def integrated_kernel(obs, directory=DIR, chis=CHIS[-2:]):
    """int_0^t K (trapezoids) over the converged times tau < tau_c: the single-kick prediction of Y/gamma."""
    t, k, tau_c = kernel(obs, directory, chis)
    keep = t < tau_c
    t, k = t[keep], k[keep]
    return t, np.concatenate([[0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))])


def line(t, k, lo, hi):
    s = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    return np.polyfit(t[s], k[s], 1)


def fronts(t, F, r):
    """Outermost positions r with field = BORDER, linear interpolation."""
    left, right = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for i, row in enumerate(F):
        above = np.flatnonzero(row >= BORDER)
        if not len(above):
            continue
        a, b = above[0], above[-1]
        left[i] = r[a] if a == 0 else r[a - 1] + (BORDER - row[a - 1]) / (row[a] - row[a - 1])
        right[i] = r[b] if b == len(r) - 1 else r[b] + (row[b] - BORDER) / (row[b] - row[b + 1])
    return left, right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--obs", choices=OBS, default="singlet")
    parser.add_argument("--no-fits", action="store_true")
    parser.add_argument("--dir", type=Path, default=DIR)
    args = parser.parse_args()
    cfg = OBS[args.obs]
    runs = {c: profile(args.obs, c, args.dir) for c in CHIS}
    K = {c: cfg["weight"] * runs[c][2].sum(axis=1) for c in CHIS}
    t_hi, k_hi, tau_c = kernel(args.obs, args.dir)
    fit_to = tau_c - 0.1
    print(f"{args.obs}: K(0) = {k_hi[0]:.4f}; chi {CHIS[-2]} vs {CHIS[-1]}: K differs by 1 % from tau = {tau_c:g}")
    print("K(tau):", {x: round(float(k_hi[np.argmin(abs(t_hi - x))]), 2) for x in (0, 0.5, 1, 2, 3, 4, 5)})

    t, r, F = runs[CHIS[-1]]
    left, right = fronts(t, F, r)
    for x in (2, 3, 4, 5):
        i = np.argmin(abs(t - x))
        print(f"  tau {x}: fronts ({cfg['field']} = {BORDER}) {left[i]:6.2f} {right[i]:6.2f}")

    fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.2, 1.2, 1]})
    ax = axes[0]
    im = ax.pcolormesh(t, r, F.T, cmap="magma", vmin=0, vmax=cfg["vmax"], shading="nearest", rasterized=True)
    ax.contour(t, r, F.T, levels=[BORDER], colors="c", linewidths=1)
    ax.set_ylim(r[0] - 0.5, r[-1] + 0.5)
    ax.set_ylabel(cfg["position"])
    ax.set_title(rf"one $\sigma^z$ kick on $|-\rangle^{{\otimes 48}}$ at phase 0, MPS $\chi$ = {CHIS[-1]}", fontsize=11)
    fig.colorbar(im, ax=ax, label=f"{cfg['field']} (clipped at {cfg['vmax']:g})", pad=0.01)

    ax = axes[1]
    for c in CHIS:
        ax.plot(runs[c][0], K[c], color=COLORS[c], lw=1.6, label=rf"$\chi$ = {c}")
    if not args.no_fits:
        sf = (t >= 2) & (t <= fit_to)
        v_l, v_r = -np.polyfit(t[sf], left[sf], 1)[0], np.polyfit(t[sf], right[sf], 1)[0]
        print(f"fronts, tau 2 - {fit_to:g}: left {v_l:.2f}, right {v_r:.2f} sites per unit tau")
        tf = np.linspace(2, fit_to, 2)
        for edge, v, dy in ((right, v_r, 1.2), (left, v_l, -2.4)):
            p = np.polyfit(t[sf], edge[sf], 1)
            axes[0].plot(tf, np.polyval(p, tf), color="w", lw=1.2, ls=":")
            axes[0].text(fit_to - 0.1, np.polyval(p, fit_to) + dy, f"{v:.2f} sites/τ", color="w", ha="right",
                         fontsize=9)
        slope, icpt = line(t_hi, k_hi, FIT_FROM, fit_to)
        s = (t_hi >= FIT_FROM) & (t_hi <= fit_to)
        a = cfg["a"]
        slope_a = np.sum(t_hi[s] * (k_hi[s] - a)) / np.sum(t_hi[s] ** 2)
        print(f"K = {icpt:.2f} + {slope:.3f} tau (tau {FIT_FROM:g} - {fit_to:g}); intercept {a}: slope {slope_a:.3f}")
        tl = np.linspace(0, t_hi[-1], 2)
        ax.plot(tl, icpt + slope * tl, color="#eb6834", lw=1.4, ls="--",
                label=rf"${icpt:.2f}+{slope:.2f}\,\tau$ (fit $\tau$ = {FIT_FROM:g}–{fit_to:g})")
        ax.plot(tl, a + slope_a * tl, color="#1baf7a", lw=1.4, ls="--", label=rf"${a}+{slope_a:.2f}\,\tau$")
        for val, color in ((slope, "#eb6834"), (slope_a, "#1baf7a")):
            axes[2].axhline(val, color=color, lw=1.2, ls="--")
    ax.set_ylabel(cfg["kernel"])
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, None)

    ax = axes[2]
    for c in CHIS:
        tc, kc = runs[c][0], K[c]
        centres = tc[(tc >= HALF) & (tc <= tc[-1] - HALF)]
        ax.plot(centres, [line(tc, kc, x - HALF, x + HALF)[0] for x in centres], color=COLORS[c], lw=1.4)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_ylabel(r"local $dK/d\tau$")
    ax.set_xlabel(r"$\tau$")
    for a in axes:
        a.axvline(tau_c, color="0.5" if a is not axes[0] else "w", lw=1, ls="--")
        a.axvspan(tau_c, t_hi[-1] + 0.5, color="0.5", alpha=0.15 if a is not axes[0] else 0.35, lw=0)
    for a in axes[1:]:
        a.grid(alpha=0.3)
    axes[0].set_xlim(0, t_hi[-1])
    out = args.dir / cfg["out"]
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()

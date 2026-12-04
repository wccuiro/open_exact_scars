"""m_x(t) or m_⊥(t) of the scar state |−⟩^⊗L under depolarizing noise, with and without the DM term.

Reads `states --state minus-x --channel xyz [--dm Dx,Dy,Dz]` output (default data/dm_L8): H = H_I + h Sᶻ_tot
(random c, seed 1) without and with D·Σ_j S_j × S_{j+1}; jumps √γ σ^α_j (γ in the user's convention, a free
spin's m_x decays as e^(−4γt)). One column per γ > 0; dashed, in the color of each run, e^(−Γ_e t) (±e^(−Γ_e t) for
m_x): the exponential from S(0) = 1 through the 1/e point of the envelope of m_⊥ (Γ_e as in fit_states.py, not a fit).
Time axis up to the 1/e time t_e = 1/Γ_e (the later of the two runs).
--obs mx: m_x, below it the difference m_x(with DM) − m_x(without); output <data_dir>/dm_mx_L<L>.png.
--obs mperp: m_⊥ = √(m_x² + m_y²) on a log axis (1/e line), below it the ratio m_⊥(with DM) / m_⊥(without);
output <data_dir>/dm_mperp_L<L>.png.
Prints the γ = 0 deviation from −cos(ht) and Γ_e (1/e time of the envelope of m_⊥, as in fit_states.py).

    python plot_scripts/plot_dm.py [data_dir] [--L 8] [--dm 1_1_1] [--obs mx|mperp]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = {False: "#2a78d6", True: "#eb6834"}  # categorical slots 1, 2


def gamma_e(t, s):
    """1/t_e, t_e the first time the envelope max_{t' ≥ t} s(t') drops below 1/e (linear in ln E)."""
    env = np.maximum.accumulate(s[::-1])[::-1]
    i = np.argmax(env < np.exp(-1))
    if env[i] >= np.exp(-1):
        return np.nan
    la, lb = np.log(env[i - 1]), np.log(env[i])
    t_e = t[i - 1] + (-1 - la) / (lb - la) * (t[i] - t[i - 1])
    return 1 / t_e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "dm_L8", type=Path)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--dm", default="1_1_1")
    ap.add_argument("--obs", choices=("mx", "mperp"), default="mx")
    args = ap.parse_args()

    def read(g, dm):
        sfx = f"_dm{args.dm}" if dm else ""
        return pd.read_csv(args.data / f"states_minus-x_L{args.L}_g{g}_chxyz{sfx}.csv")

    for dm in (False, True):
        d = read(0, dm)
        dev = np.max(np.abs(d.mx + np.cos(d.t)))
        print(f"gamma = 0, DM {'on ' if dm else 'off'}: max |m_x + cos t| = {dev:.1e} (t <= {d.t.max():g})")

    gammas = sorted(
        float(p.name.split("_g")[1].split("_")[0])
        for p in args.data.glob(f"states_minus-x_L{args.L}_g*_chxyz_dm{args.dm}.csv")
    )
    gammas = [g for g in gammas if g > 0]
    fig, axes = plt.subplots(2, len(gammas), figsize=(4.2 * len(gammas), 4.9), sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [3, 1.3]})
    d_label = args.dm.replace("_", ", ")
    labels = {False: "without DM", True: f"with DM, D = ({d_label})"}
    for col, g in enumerate(gammas):
        ax, ax_d = axes[0, col], axes[1, col]
        runs, rates = {}, {}
        for dm in (False, True):
            d = runs[dm] = read(g, dm)
            d["mperp"] = np.hypot(d.mx, d.my)
            rates[dm] = gamma_e(d.t.values, d.mperp.values)
            print(f"gamma = {g}: {labels[dm]}: Gamma_e = {rates[dm]:.4f} (Gamma_e/gamma = {rates[dm] / g:.2f})")
        # only up to the 1/e time t_e = 1/Γ_e (the later of the two runs); one output step more so the curves reach it
        obs = args.obs
        t_end = max(1 / rates[False], 1 / rates[True])
        step = runs[False].t.diff().max()
        for dm in (False, True):
            runs[dm] = runs[dm][runs[dm].t <= t_end + step]
        # without DM drawn wider underneath, so both stay visible where they overlap
        for dm, lw in ((False, 2.6), (True, 1.3)):
            ax.plot(runs[dm].t, runs[dm][obs], color=COLORS[dm], lw=lw, label=labels[dm] if col == 0 else None)
        m = runs[False].merge(runs[True], on="t", suffixes=("", "_dm"))
        t = np.linspace(0, t_end, 400)
        # the exponential through S(0) = 1 and the 1/e point of the envelope: e^(−Γ_e t), one per run, its color
        signs = (1, -1) if obs == "mx" else (1,)
        exp_label = r"$\pm e^{-\Gamma_e t}$" if obs == "mx" else r"$e^{-\Gamma_e t}$"
        for dm in (False, True):
            for sign in signs:
                ax.plot(t, sign * np.exp(-rates[dm] * t), color=COLORS[dm], lw=1.1, ls=(0, (4, 2.5)),
                        label=f"{exp_label}, {labels[dm]}" if sign > 0 and col == 0 else None)
        if obs == "mx":
            ax.axhline(0, color="0.85", lw=0.8, zorder=0)
            ax.set_ylim(-1.05, 1.05)
            ax_d.plot(m.t, m.mx_dm - m.mx, color="0.2", lw=1.2)
            ax_d.axhline(0, color="0.85", lw=0.8, zorder=0)
        else:
            ax.set_yscale("log")
            ax.set_ylim(np.exp(-1) * 0.9, 1.06)
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticks([np.exp(-1), 0.5, 0.7, 1.0], ["1/e", "0.5", "0.7", "1"])
            ax.axhline(np.exp(-1), color="0.8", lw=0.8, zorder=0)
            ax_d.plot(m.t, m.mperp_dm / m.mperp, color="0.2", lw=1.2)
            ax_d.axhline(1, color="0.85", lw=0.8, zorder=0)
        ax.set_title(rf"$\gamma$ = {g:g}", fontsize=10)
        ax.text(0.97 if obs == "mx" else 0.03, 0.06 if obs == "mx" else 0.15, rf"$\Gamma_e$ = {rates[False]:.3f} without, {rates[True]:.3f} with DM",
                transform=ax.transAxes, ha="right" if obs == "mx" else "left", fontsize=8, color="0.25")
        ax_d.set_xlim(0, t_end)
        ax_d.set_xlabel("$t$")
        for a in (ax, ax_d):
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    if args.obs == "mx":
        axes[0, 0].set_ylabel("$m_x$")
        axes[1, 0].set_ylabel("$m_x^{DM} - m_x$")
    else:
        axes[0, 0].set_ylabel(r"$m_\perp$")
        axes[1, 0].set_ylabel(r"$m_\perp^{DM} / m_\perp$")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle(rf"Scar state $|-\rangle^{{\otimes {args.L}}}$, depolarizing noise (jumps $\sqrt{{\gamma}}\,\sigma^\alpha_j$)",
                 fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    out = args.data / f"dm_{args.obs}_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

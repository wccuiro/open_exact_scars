"""m_⊥(t) of the scar state with the noise on only inside a time window, with and without the DM term.

Reads `states --state minus-x --channel xyz --noise-window t_on,t_off [--dm Dx,Dy,Dz] --t-max T --stop-te 1` output
(default data/dm_L8): H only for t < t_on and t > t_off, depolarizing jumps √γ σ^α_j (user's γ) in between; the run
stops at the first output time with m_⊥ below 1/e, or at T. One column per γ, noise window shaded: m_⊥ with the 1/e
line, and below it ⟨Σ_j R_{j,j+1}⟩ (column sum_R, `states --sum-r 1`; 0 on the tower, L/4 at infinite temperature).
Prints whether each run reached 1/e and m_⊥ at its last time.

    python plot_scripts/plot_dm_window.py [data_dir] [--L 8] [--dm 1_1_1] [--window 0.5_1]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = {False: "#2a78d6", True: "#eb6834"}  # categorical slots 1, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "dm_L8", type=Path)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--dm", default="1_1_1")
    ap.add_argument("--window", default="0.5_1")
    args = ap.parse_args()
    t_on, t_off = (float(x) for x in args.window.split("_"))

    def read(g, dm):
        sfx = f"_dm{args.dm}" if dm else ""
        return pd.read_csv(args.data / f"states_minus-x_L{args.L}_g{g}_chxyz{sfx}_win{args.window}.csv")

    gammas = sorted(
        float(p.name.split("_g")[1].split("_")[0])
        for p in args.data.glob(f"states_minus-x_L{args.L}_g*_chxyz_dm{args.dm}_win{args.window}.csv")
    )
    fig, axes = plt.subplots(2, len(gammas), figsize=(4.2 * len(gammas), 6.0), sharex="col", squeeze=False)
    d_label = args.dm.replace("_", ", ")
    labels = {False: "without DM", True: f"with DM, D = ({d_label})"}
    for col, g in enumerate(gammas):
        ax, ax_r = axes[0, col], axes[1, col]
        t_end = 0
        for dm, lw in ((False, 2.6), (True, 1.3)):
            d = read(g, dm)
            m = np.hypot(d.mx, d.my)
            reached = m.iloc[-1] < np.exp(-1)
            print(f"gamma = {g}, {labels[dm]}: stopped at t = {d.t.iloc[-1]:g}, m_perp = {m.iloc[-1]:.4f} "
                  f"({'reached 1/e' if reached else 'above 1/e'})")
            ax.plot(d.t, m, color=COLORS[dm], lw=lw, label=labels[dm] if col == 0 else None)
            if "sum_R" in d:
                ax_r.plot(d.t, d.sum_R, color=COLORS[dm], lw=lw)
            t_end = max(t_end, d.t.iloc[-1])
        for a in (ax, ax_r):
            a.axvspan(t_on, t_off, color="0.9", zorder=0, lw=0)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
        ax.text((t_on + t_off) / 2, 0.04, "noise on", ha="center", va="bottom", rotation=90, fontsize=7.5,
                color="0.35", transform=ax.get_xaxis_transform())
        ax.axhline(np.exp(-1), color="0.6", lw=0.9, ls="--", zorder=0)
        ax.text(2.0, np.exp(-1) - 0.015, "1/e", ha="left", va="top", fontsize=8, color="0.4")
        ax.set_ylim(0, 1.05)
        ax.set_title(rf"$\gamma$ = {g:g}", fontsize=10)
        ax_r.set_ylim(bottom=0)
        ax_r.set_xlim(0, t_end)
        ax_r.set_xlabel("$t$")
    axes[0, 0].set_ylabel(r"$m_\perp$")
    axes[1, 0].set_ylabel(r"$\langle \Sigma_j\, R_{j,j+1} \rangle$")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=2, fontsize=8.5, frameon=False)
    fig.suptitle(rf"Scar state $|-\rangle^{{\otimes {args.L}}}$, depolarizing noise ($\sqrt{{\gamma}}\,\sigma^\alpha_j$) "
                 rf"only for {t_on:g} $\leq t \leq$ {t_off:g}", fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = args.data / f"dm_window_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

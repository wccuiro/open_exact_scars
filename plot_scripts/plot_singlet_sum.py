"""Singlet content ⟨Σ_j R_{j,j+1}⟩/L of the scar state |−⟩^⊗L against time, one curve per γ.

Reads `states --state minus-x --channel xyz --stop-r tol[,W]` output (default data/singlet_sum): exact ρ, depolarizing
jumps √γ σ^α_j (user's γ), column sum_R (0 on the tower, L/4 at infinite temperature, the unique steady state);
each run stops once sum_R/L has varied by less than tol over the last W time units. A run still going is read up to
its last complete row. Left: against t (log axis); right: against γt. Prints the last time and value of every run.

    python plot_scripts/plot_singlet_sum.py [data_dir] [--L 12]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # categorical slots 1 – 4, by increasing γ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", default=REPO / "data" / "singlet_sum", type=Path)
    ap.add_argument("--L", type=int, default=12)
    args = ap.parse_args()

    files = {float(p.name.split("_g")[1].split("_")[0]): p
             for p in args.data.glob(f"states_minus-x_L{args.L}_g*_chxyz.csv")}
    if not files:
        raise SystemExit(f"no states_minus-x_L{args.L}_g*_chxyz.csv in {args.data}")
    fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=True)
    gt_end = []
    for k, g in enumerate(sorted(files)):
        d = pd.read_csv(files[g], on_bad_lines="skip").dropna(subset=["t", "sum_R"])
        r = d.sum_R / args.L
        print(f"gamma = {g:g}: last t = {d.t.iloc[-1]:g}, sum_R/L = {r.iloc[-1]:.6f}, "
              f"1/4 - sum_R/L = {0.25 - r.iloc[-1]:.2e}, max sum_R/L = {r.max():.6f}")
        c = COLORS[k]
        late = d.t > 0
        ax_t.plot(d.t[late], r[late], color=c, lw=2)
        ax_g.plot(g * d.t, r, color=c, lw=2, label=rf"$\gamma$ = {g:g}")
        gt_end.append(g * d.t.iloc[-1])
        # direct label where the curve crosses 1/8
        i = (r - 0.125).abs().idxmin()
        ax_t.annotate(rf"$\gamma$ = {g:g}", (d.t[i], r[i]), xytext=(6, -2), textcoords="offset points",
                      fontsize=8.5, color="0.2", ha="left", va="top")
    for ax in (ax_t, ax_g):
        ax.axhline(0.25, color="0.6", lw=0.9, ls="--", zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color="0.92", lw=0.6)
    ax_t.text(0.02, 0.255, "1/4 (infinite temperature)", transform=ax_t.get_yaxis_transform(), fontsize=8,
              color="0.4", va="bottom")
    ax_t.set_xscale("log")
    ax_t.set_xlabel("$t$")
    ax_g.set_xlabel(r"$\gamma t$")
    ax_g.set_xlim(0, min(gt_end))  # up to the end of the run with the shortest γt
    ax_t.set_ylabel(r"$\langle \Sigma_j\, R_{j,j+1} \rangle / L$")
    ax_t.set_ylim(0, 0.27)
    ax_g.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.suptitle(rf"Scar state $|-\rangle^{{\otimes {args.L}}}$, depolarizing noise $\sqrt{{\gamma}}\,\sigma^\alpha_j$, "
                 rf"exact $\rho$, $L$ = {args.L}", fontsize=10.5)
    fig.tight_layout()
    out = args.data / f"singlet_sum_L{args.L}.png"
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

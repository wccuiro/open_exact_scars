"""
Plot min_j R̄_j versus 1/L for each γ, where
  R̄_j = (1/L) min_θ Tr[(ρ_ss + α_max(θ) H_j(θ)) Σ_i R_{i,i+1}]
is the bond-averaged singlet-bond trace of the maximal physical perturbation along Liouvillian eigenmode j.

Reads all data/spectrum_L*_chxyz_g*.csv files that contain the `sum_r_min` column.
Output: data/min_singlet_vs_invL.png and data/min_singlet_vs_invL.csv
"""

from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

mpl.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "axes.linewidth": 1.1,
    "savefig.dpi": 250,
    "savefig.bbox": "tight",
})

PAT = re.compile(r"^spectrum_L(\d+)_chxyz_g(.+)\.csv$")


def fmt_gamma(g: float) -> str:
    if g > 0 and g < 1e-3:
        exp = int(round(np.log10(g)))
        if abs(g - 10.0**exp) / g < 1e-6:
            return rf"10^{{{exp}}}"
    return f"{g:g}"


def main():
    rows = []
    for path in sorted(DATA.glob("spectrum_L*_chxyz_g*.csv")):
        m = PAT.match(path.name)
        if not m:
            continue
        L = int(m.group(1))
        df = pd.read_csv(path)
        if "cr_re" not in df.columns:
            continue
        d = df[(df["gamma"] > 0) & (df["im"] >= 0)].copy()
        if d.empty:
            continue
        gamma = float(d["gamma"].iloc[0])
        mult = np.where(d["im"] > 0.0, 2.0, 1.0)
        d["Rj"] = L / 4.0 + mult * d["cr_re"]
        idx = d["Rj"].idxmin()
        best = d.loc[idx]
        rows.append({
            "L": L,
            "inv_L": 1.0 / L,
            "gamma": gamma,
            "gamma_tag": m.group(2),
            "min_R_bar": float(best["Rj"]) / L,
            "min_sum_R": float(best["Rj"]),
            "re": float(best["re"]),
            "re_over_gamma": float(best["re"]) / gamma,
            "im": float(best["im"]),
        })

    if not rows:
        raise SystemExit("no spectrum_L*_chxyz_g*.csv files with sum_r_min found")

    res = pd.DataFrame(rows).sort_values(["gamma", "L"], ascending=[False, True])
    csv_out = DATA / "min_singlet_vs_invL.csv"
    res.to_csv(csv_out, index=False)
    print(res[["L", "gamma", "min_R_bar", "re_over_gamma", "im"]].to_string(index=False))

    gammas = sorted(res["gamma"].unique(), reverse=True)
    styles = [
        dict(color="#1f4e79", marker="o", ms=7.0, ls="-", lw=1.6, mfc="#1f4e79"),
        dict(color="#d95f02", marker="s", ms=6.5, ls="-", lw=1.6, mfc="#d95f02"),
        dict(color="#1b9e77", marker="^", ms=7.5, ls="-", lw=1.5, mfc="#1b9e77"),
        dict(color="#7570b3", marker="D", ms=6.5, ls="--", lw=1.3, mfc="none", mew=1.5),
        dict(color="#e7298a", marker="v", ms=6.0, ls=":", lw=1.3, mfc="none", mew=1.4),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3), gridspec_kw={"wspace": 0.28})
    ax2.axhline(0.25, color="#888888", ls=":", lw=1.1, label=r"$\rho_{\mathrm{ss}}$ ($1/4$)")

    for i, g in enumerate(gammas):
        sub = res[res["gamma"] == g].sort_values("inv_L")
        st = styles[i % len(styles)]
        lbl = rf"$\gamma = {fmt_gamma(g)}$"
        ax1.plot(sub["inv_L"], sub["min_sum_R"], label=lbl, **st)
        ax2.plot(sub["inv_L"], sub["min_R_bar"], label=lbl, **st)

    Ls = sorted(res["L"].unique())
    inv_Ls = [1.0 / L for L in sorted(Ls, reverse=True)]
    for ax in (ax1, ax2):
        ax.plot(
            inv_Ls, [0.0] * len(inv_Ls),
            color="#111111", marker="*", ms=9.0, ls="-", lw=1.5, mfc="#111111",
            label=r"$\gamma = 0$",
        )

    xlim = (0.0, max(1.0 / min(Ls) + 0.025, 0.275))
    for ax, tag in [(ax1, "(a)"), (ax2, "(b)")]:
        ax.axhline(0.0, color="#bbbbbb", ls="--", lw=0.9, zorder=0)
        ax.set_xlim(*xlim)
        ax.set_xlabel(r"$1/L$")
        ax.text(0.05, 0.91, tag, transform=ax.transAxes, fontsize=12, fontweight="bold")
        ax_top = ax.twiny()
        ax_top.set_xlim(xlim)
        ax_top.set_xticks([1.0 / L for L in Ls])
        ax_top.set_xticklabels([f"${L}$" for L in Ls], fontsize=10.0)
        ax_top.set_xlabel(r"$L$", fontsize=11.0, labelpad=4)
        ax_top.tick_params(direction="in", length=4.0)

    y1_lo = min(0.0, float(res["min_sum_R"].min())) - 0.08
    y1_hi = float(res["min_sum_R"].max()) + 0.08
    y2_lo = min(0.0, float(res["min_R_bar"].min())) - 0.025
    ax1.set_ylim(y1_lo, y1_hi)
    ax2.set_ylim(y2_lo, 0.275)
    ax1.set_ylabel(r"$\min_j\,\bar{R}_j$")
    ax2.set_ylabel(r"$\frac{1}{L}\,\min_j\,\bar{R}_j$")
    ax1.legend(frameon=False, fontsize=9.0, loc="lower left")
    ax2.legend(frameon=False, fontsize=9.0, loc="center left")

    fig.suptitle(
        r"Minimum $\bar{R}_j = \mathrm{Tr}[(\rho_{\mathrm{ss}}+\Delta\rho_j)\Sigma_i R_{i,i+1}]$ from $|-\rangle^{\otimes L}$ vs $1/L$ (depolarizing)",
        fontsize=10.8, y=1.08,
    )

    out_png = DATA / "min_singlet_vs_invL.png"
    fig.savefig(out_png)
    print(f"wrote {csv_out}")
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()

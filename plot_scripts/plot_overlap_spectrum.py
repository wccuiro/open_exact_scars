"""
Overlap spectrum |o_k c_k| of the exact Liouvillian eigenmodes with the scar state
ρ₀ = |−⟩⟨−|^⊗L, following Eq. (S5) and Fig. 1 of arXiv:2610.22223.

Two columns per row:
  left:  |o_k c_k| vs Re λ
  right: |o_k c_k| vs Im λ   (dashed lines: bare scar-dyad frequencies E_m − E_{m'} = ±n h)

Pass one CSV for a 1x2 plot, or several CSVs to stack them one below the other on the exact
same axes scales (shared Re λ, Im λ, |o_k c_k|, and W_k colorbar).

Usage:
  python plot_scripts/plot_overlap_spectrum.py [csv1 [csv2 ...]] [-o out.png]
Default input:  data/spectrum_L6_chxyz.csv
Default output: data/overlap_<stem>.png (or data/overlap_spectrum_compare.png for multiple)
"""

import argparse
from pathlib import Path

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


def fmt_gamma(g: float) -> str:
    if g > 0 and g < 1e-3:
        exp = int(round(np.log10(g)))
        if abs(g - 10.0**exp) / g < 1e-6:
            return rf"10^{{{exp}}}"
    return f"{g:g}"


def load_case(csv_path: Path):
    df = pd.read_csv(csv_path)
    gammas = sorted(g for g in df["gamma"].unique() if g > 0)
    if not gammas:
        raise SystemExit(f"no dissipative (gamma > 0) rows in {csv_path}")
    gamma = gammas[-1]
    d = df[df["gamma"] == gamma].copy()
    d0 = df[df["gamma"] == 0].copy()
    L = int(d["L"].iloc[0])
    d["W"] = d["tower"] ** 2
    d["re_scaled"] = d["re"] / gamma
    d["log_oc"] = np.where(d["oc_abs"] > 1e-15, np.log(np.maximum(d["oc_abs"], 1e-300)) / L, np.nan)
    if "sum_r_min" in d.columns:
        d["sum_r_avg"] = d["sum_r_min"] / L
    if "cr_re" in d.columns:
        # Hermitian mode/pair from |- >^⊗L decomposition:
        #   real mode (Im λ = 0):  ρ_ss + c_j R_j          -> L/4 + cr_re
        #   conjugate pair (Im>0): ρ_ss + c_j R_j + h.c.   -> L/4 + 2 cr_re
        mult = np.where(np.abs(d["im"]) > 0.0, 2.0, 1.0)
        d["decomp_r"] = L / 4.0 + mult * d["cr_re"]
        d["decomp_r_avg"] = d["decomp_r"] / L
    ss_tol = min(1e-10, 1e-2 * gamma)
    is_ss = np.hypot(d["re"], d["im"]) < ss_tol
    ss = d[is_ss]
    dec = d[~is_ss].copy()
    # Top ~2*L decaying modes, never splitting a complex-conjugate pair
    dec_sorted = dec.sort_values("oc_abs", ascending=False)
    k_cut = min(2 * L, len(dec_sorted))
    thresh = float(dec_sorted["oc_abs"].iloc[k_cut - 1]) * (1.0 - 1e-9)
    top = dec_sorted[dec_sorted["oc_abs"] >= thresh]

    bare_freqs = []
    if len(d0) > 0:
        d0_scar = d0[d0["oc_abs"] > 1e-12].copy()
        d0_scar["freq"] = np.round(d0_scar["im"], 6)
        by_freq = d0_scar.groupby("freq")["oc_abs"].sum()
        bare_freqs = sorted(f for f, w in by_freq.items() if w >= 1e-2 and abs(f) > 1e-6)

    return dict(L=L, gamma=gamma, d=d, ss=ss, dec=dec, top=top, bare_freqs=bare_freqs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csvs", nargs="*", help="One or more spectrum CSV files")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Output PNG path")
    parser.add_argument(
        "--obs", choices=["overlap", "log-overlap", "singlet", "singlet-avg", "decomp", "decomp-avg"], default="overlap",
        help="Y-axis observable",
    )
    parser.add_argument(
        "--plain", action="store_true",
        help="Single color for all decaying modes: no red circles and no W_k colorbar",
    )
    parser.add_argument(
        "--scale-gamma", action="store_true",
        help="Plot Re λ / γ on the left x-axis instead of Re λ",
    )
    parser.add_argument(
        "--ymin", type=float, default=None,
        help="Optional lower y-axis limit (useful for log-overlap)",
    )
    args = parser.parse_args()

    csv_paths = [Path(p) for p in args.csvs] if args.csvs else [DATA / "spectrum_L6_chxyz.csv"]
    prefix = {
        "overlap": "overlap",
        "log-overlap": "log_overlap",
        "singlet": "singlet",
        "singlet-avg": "singlet_avg",
        "decomp": "decomp_singlet",
        "decomp-avg": "decomp_singlet_avg",
    }[args.obs]
    if args.out is not None:
        out_path = args.out
    elif len(csv_paths) == 1:
        out_path = DATA / f"{prefix}_{csv_paths[0].stem}.png"
    else:
        out_path = DATA / f"{prefix}_spectrum_compare.png"

    cases = [load_case(p) for p in csv_paths]
    nrows = len(cases)
    ycol = {
        "overlap": "oc_abs",
        "log-overlap": "log_oc",
        "singlet": "sum_r_min",
        "singlet-avg": "sum_r_avg",
        "decomp": "decomp_r",
        "decomp-avg": "decomp_r_avg",
    }[args.obs]
    is_singlet = args.obs in ("singlet", "singlet-avg", "decomp", "decomp-avg")
    is_decomp = args.obs in ("decomp", "decomp-avg")
    is_avg = args.obs in ("singlet-avg", "decomp-avg")
    is_log_ov = args.obs == "log-overlap"
    recol = "re_scaled" if args.scale_gamma else "re"

    if is_decomp:
        # Keep each conjugate pair once (Im λ >= 0) since (R_j, R_j†) forms one Hermitian pair
        for c in cases:
            c["d"] = c["d"][c["d"]["im"] >= 0.0].copy()
            c["dec"] = c["dec"][c["dec"]["im"] >= 0.0].copy()
            c["bare_freqs"] = [f for f in c["bare_freqs"] if f > 0.0]
    if is_log_ov:
        for c in cases:
            c["d"] = c["d"].dropna(subset=["log_oc"]).copy()
            c["dec"] = c["dec"].dropna(subset=["log_oc"]).copy()

    # Common scales across all rows
    re_min = min(float(c["d"][recol].min()) for c in cases)
    re_span = abs(re_min) if re_min < 0 else 1.0
    re_xlim = (re_min - 0.05 * re_span, 0.09 * re_span)

    all_bare = [f for c in cases for f in c["bare_freqs"]]
    im_lim = max(abs(f) for f in all_bare) + 1.3 if all_bare else 5.5
    im_xlim = (-0.25, im_lim) if is_decomp else (-im_lim, im_lim)

    if args.obs == "overlap":
        ymax = max(max(float(c["d"][ycol].max()) for c in cases) * 1.12, 0.05)
        ylim = (-0.005, ymax)
    elif is_log_ov:
        ymin_data = min(float(c["d"][ycol].min()) for c in cases)
        ymin_val = args.ymin if args.ymin is not None else max(ymin_data - 0.3, -6.5)
        ylim = (ymin_val, 0.15)
        ymax = ylim[1]
    else:
        ymin_data = min(float(c["d"][ycol].min()) for c in cases)
        ymax_data = max(float(c["d"][ycol].max()) for c in cases)
        yspan = max(ymax_data - ymin_data, 0.1)
        ylim = (ymin_data - 0.10 * yspan, ymax_data + 0.10 * yspan)
        ymax = ylim[1]

    row_h = 3.65 if nrows <= 2 else (2.85 if nrows == 3 else 2.45)
    fig_w = 8.0 if args.plain else 8.8
    fig, axes = plt.subplots(
        nrows, 2,
        figsize=(fig_w, row_h * nrows + 0.35),
        sharex="col",
        sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.14},
    )
    if nrows == 1:
        axes = np.array([axes])

    labels = [f"({chr(ord('a') + i)})" for i in range(2 * nrows)]
    multi_L = len({c["L"] for c in cases}) > 1
    sc_ref = None

    for row, c in enumerate(cases):
        ax_re, ax_im = axes[row]
        order = c["dec"].sort_values("W")
        top = c["top"]
        ss = c["ss"]

        for f in c["bare_freqs"]:
            ax_im.axvline(f, color="#c4c4c4", ls="--", lw=1.0, zorder=1)
        if is_singlet:
            ss_ref = float(ss[ycol].iloc[0]) if len(ss) else (0.25 if is_avg else c["L"] / 4.0)
            ax_re.axhline(ss_ref, color="#c4c4c4", ls=":", lw=1.0, zorder=1)
            ax_im.axhline(ss_ref, color="#c4c4c4", ls=":", lw=1.0, zorder=1)
        elif is_log_ov:
            ax_re.axhline(-np.log(2.0), color="#c4c4c4", ls=":", lw=1.0, zorder=1)
            ax_im.axhline(-np.log(2.0), color="#c4c4c4", ls=":", lw=1.0, zorder=1)

        if args.plain:
            ax_re.scatter(order[recol], order[ycol], color="#1f4e79", s=15, linewidths=0, zorder=2)
            ax_im.scatter(order["im"], order[ycol], color="#1f4e79", s=15, linewidths=0, zorder=2)
        else:
            sc_ref = ax_re.scatter(
                order[recol], order[ycol], c=order["W"], cmap="viridis",
                vmin=0.0, vmax=1.0, s=16, linewidths=0, zorder=2
            )
            ax_im.scatter(
                order["im"], order[ycol], c=order["W"], cmap="viridis",
                vmin=0.0, vmax=1.0, s=16, linewidths=0, zorder=2
            )
            for ax, col in [(ax_re, recol), (ax_im, "im")]:
                ax.scatter(
                    top[col], top[ycol],
                    s=85, facecolors="none", edgecolors="#e02020", linewidths=1.3, zorder=4
                )

        for ax, col in [(ax_re, recol), (ax_im, "im")]:
            ax.scatter(
                ss[col], ss[ycol],
                marker="*", s=180, facecolors="#f5c71a", edgecolors="#111111", linewidths=0.9, zorder=5
            )

        if len(ss) == 1:
            ss_re = float(ss[recol].iloc[0])
            ss_im = float(ss["im"].iloc[0])
            ss_y = float(ss[ycol].iloc[0])
            row_re_span = abs(float(c["d"][recol].min()))
            if args.obs == "overlap":
                dx_re = 0.035 * re_span if row_re_span < 0.35 * re_span else -0.125 * re_span
                dy_re = 0.16 * ymax if row_re_span < 0.35 * re_span else 0.14 * ymax
                ax_re.annotate(
                    "SS", xy=(ss_re, ss_y), xytext=(ss_re + dx_re, ss_y + dy_re),
                    fontsize=10.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )
                ax_im.annotate(
                    "SS", xy=(ss_im, ss_y), xytext=(ss_im + 0.78, 0.42 * ymax),
                    fontsize=10.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )
            elif is_log_ov:
                yspan_ax = ylim[1] - ylim[0]
                dx_re = 0.035 * re_span if row_re_span < 0.35 * re_span else -0.16 * re_span
                dy_re = -0.20 * yspan_ax
                ax_re.annotate(
                    "SS", xy=(ss_re, ss_y), xytext=(ss_re + dx_re, ss_y + dy_re),
                    fontsize=10.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )
                ax_im.annotate(
                    "SS", xy=(ss_im, ss_y), xytext=(ss_im + 0.52, ss_y + 0.52),
                    fontsize=10.0, ha="center",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0),
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )
            else:
                yspan_ax = ylim[1] - ylim[0]
                dx_re = 0.035 * re_span if row_re_span < 0.35 * re_span else -0.16 * re_span
                dy_re = -0.22 * yspan_ax
                ax_re.annotate(
                    "SS", xy=(ss_re, ss_y), xytext=(ss_re + dx_re, ss_y + dy_re),
                    fontsize=10.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )
                ax_im.annotate(
                    "SS", xy=(ss_im, ss_y), xytext=(ss_im + (0.65 if is_decomp else 1.15), ss_y - 0.24 * yspan_ax),
                    fontsize=10.5, ha="center",
                    arrowprops=dict(arrowstyle="-", color="#222222", lw=0.9, shrinkA=0, shrinkB=5),
                    zorder=6,
                )

        if args.obs == "overlap":
            ax_re.set_ylabel(r"Overlap $|o_k c_k|$")
            ly = 0.88 if nrows > 2 else 0.90
        elif is_log_ov:
            if nrows <= 2:
                ax_re.set_ylabel(r"$\frac{1}{L}\ln |o_k c_k|$")
            ly = 0.06
        elif args.obs == "singlet":
            if nrows <= 2:
                ax_re.set_ylabel(r"$\mathrm{min}_\theta\,\mathrm{Tr}[(\rho_{\mathrm{ss}}+\alpha_k H_k)\Sigma_i R_{i,i+1}]$")
            ly = 0.07
        elif args.obs == "singlet-avg":
            if nrows <= 2:
                ax_re.set_ylabel(r"$\frac{1}{L}\,\mathrm{min}_\theta\,\mathrm{Tr}[(\rho_{\mathrm{ss}}+\alpha_k H_k)\Sigma_i R_{i,i+1}]$")
            ly = 0.07
        elif args.obs == "decomp":
            if nrows <= 2:
                ax_re.set_ylabel(r"$\bar{R}_j = \mathrm{Tr}[(\rho_{\mathrm{ss}}+\Delta\rho_j)\Sigma_i R_{i,i+1}]$")
            ly = 0.07
        else:
            if nrows <= 2:
                ax_re.set_ylabel(r"$\frac{1}{L}\,\bar{R}_j$")
            ly = 0.07
        ax_re.text(0.04, ly, labels[2 * row], transform=ax_re.transAxes, fontsize=12, fontweight="bold")
        ly_im = (0.87 if nrows > 2 else 0.90) if is_log_ov else ly
        ax_im.text(
            0.88 if is_decomp else 0.04, ly_im, labels[2 * row + 1],
            transform=ax_im.transAxes, fontsize=12, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0) if is_log_ov else None,
        )

        if nrows > 1:
            row_lbl = rf"$L = {c['L']},\ \gamma = {fmt_gamma(c['gamma'])}$" if multi_L else rf"$\gamma = {fmt_gamma(c['gamma'])}$"
            ax_re.text(
                0.15, ly, row_lbl,
                transform=ax_re.transAxes, fontsize=11.0 if multi_L else 11.5, va="baseline",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2) if is_log_ov else None,
            )

    axes[0, 0].set_ylim(*ylim)
    axes[-1, 0].set_xlim(*re_xlim)
    axes[-1, 1].set_xlim(*im_xlim)
    axes[-1, 0].set_xlabel(r"$\mathrm{Re}\,\lambda / \gamma$" if args.scale_gamma else r"$\mathrm{Re}\,\lambda$")
    axes[-1, 1].set_xlabel(r"$|\mathrm{Im}\,\lambda|$" if is_decomp else r"$\mathrm{Im}\,\lambda$")

    if (is_singlet or is_log_ov) and nrows > 2:
        supy_map = {
            "log-overlap": r"$\frac{1}{L}\ln |o_k c_k|$",
            "singlet": r"$\mathrm{min}_\theta\,\mathrm{Tr}[(\rho_{\mathrm{ss}}+\alpha_k H_k)\Sigma_i R_{i,i+1}]$",
            "singlet-avg": r"$\frac{1}{L}\,\mathrm{min}_\theta\,\mathrm{Tr}[(\rho_{\mathrm{ss}}+\alpha_k H_k)\Sigma_i R_{i,i+1}]$",
            "decomp": r"$\bar{R}_j = \mathrm{Tr}[(\rho_{\mathrm{ss}}+\Delta\rho_j)\Sigma_i R_{i,i+1}]$",
            "decomp-avg": r"$\frac{1}{L}\,\mathrm{Tr}[(\rho_{\mathrm{ss}}+\Delta\rho_j)\Sigma_i R_{i,i+1}]$",
        }
        fig.supylabel(supy_map[args.obs], fontsize=12, x=0.025)

    if not args.plain:
        cbar = fig.colorbar(sc_ref, ax=axes.ravel().tolist(), pad=0.025, fraction=0.032, aspect=22 * nrows * 0.72)
        cbar.set_label(r"$\mathcal{W}_k$")

    L_vals = sorted({c["L"] for c in cases})
    L_str = ", ".join(str(x) for x in L_vals)
    g_vals = []
    for c in cases:
        s = fmt_gamma(c["gamma"])
        if s not in g_vals:
            g_vals.append(s)
    g_list = ", ".join(g_vals)
    if args.obs == "overlap":
        title = (
            rf"Liouvillian overlap spectrum with $|-\rangle^{{\otimes L}}$ "
            rf"($L = {L_str}$, depolarizing, $\gamma = {g_list}$)"
        )
    elif is_log_ov:
        title = (
            rf"Intensive log-overlap $\frac{{1}}{{L}}\ln |o_k c_k|$ with $|-\rangle^{{\otimes L}}$ "
            rf"($L = {L_str}$, depolarizing, $\gamma = {g_list}$)"
        )
    elif args.obs == "singlet":
        title = (
            rf"Singlet-bond trace $\mathrm{{Tr}}[(\rho_{{\mathrm{{ss}}}} + \alpha_k H_k)\Sigma_i R_{{i,i+1}}]$ "
            rf"($L = {L_str}$, depolarizing, $\gamma = {g_list}$)"
        )
    elif args.obs == "singlet-avg":
        title = (
            rf"Bond-averaged singlet trace $\frac{{1}}{{L}}\,\mathrm{{Tr}}[(\rho_{{\mathrm{{ss}}}} + \alpha_k H_k)\Sigma_i R_{{i,i+1}}]$ "
            rf"($L = {L_str}$, depolarizing, $\gamma = {g_list}$)"
        )
    elif args.obs == "decomp":
        title = (
            rf"$\bar{{R}}_j$ for Hermitian modes/pairs ($\Delta\rho_j = c_j R_j$ or $c_j R_j + \mathrm{{h.c.}}$) "
            rf"($L = {L_str}$, $\gamma = {g_list}$)"
        )
    else:
        title = (
            rf"$\frac{{1}}{{L}}\,\bar{{R}}_j$ from $|-\rangle^{{\otimes L}}$ "
            rf"($L = {L_str}$, depolarizing, $\gamma = {g_list}$)"
        )
    top_y = 0.935 if nrows >= 4 else (0.94 if nrows == 3 else (0.955 if nrows == 2 else 1.01))
    fig.suptitle(title, fontsize=11.5, y=top_y)

    fig.savefig(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

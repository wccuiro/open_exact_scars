"""Fit the directly propagated single-pair fidelity once per period.

Run ed with --single-pair 1 --channel xyz --lmin 4 --lmax 6 for each of
--gamma 0.1, 0.01 and 1e-5, then run this script without arguments.
--notes: only the γ >= notes_layout.GAMMA_MIN columns (at most 4 panels), written to
single_pair_fidelity_notes.png; rates.csv is written only without --notes.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from notes_layout import keep_gamma


ROOT = Path(__file__).resolve().parents[1] / "data/single_pair/xyz_seed1_periodic"
GAMMAS = [(0.1, "0.1"), (0.01, "0.01"), (1e-5, "0.00001")]
COLORS = {4: "#23699a", 5: "#b65316", 6: "#13755d"}


def main():
    notes = "--notes" in sys.argv[1:]
    gammas = [(g, tag) for g, tag in GAMMAS if keep_gamma(g, zero=False)] if notes else GAMMAS
    fig, axes = plt.subplots(2, len(gammas), figsize=(3.4 * len(gammas), 5.2), sharex=True,
                             constrained_layout=True)
    rows = []
    for col, (gamma, tag) in enumerate(gammas):
        ax_f, ax_log = axes[:, col]
        ax_f.set_title(rf"$\gamma = {gamma:g}$" if gamma >= 0.001 else r"$\gamma = 10^{-5}$")
        for size, color in COLORS.items():
            path = ROOT / f"L{size}_g{tag}" / "fidelity.csv"
            df = pd.read_csv(path, float_precision="round_trip")
            steady = 2.0**(-size)
            strobe = df.loc[df.periods.isin([0, 1, 2])]
            assert list(strobe.periods) == [0, 1, 2], path
            log_delta = np.log(np.abs(strobe.fidelity.to_numpy() - steady))
            fit_rate = -np.polyfit(strobe.t, log_delta, 1)[0]
            row = df.iloc[0]
            rel_err = abs(fit_rate + row.re) / abs(row.re)
            assert rel_err < 1e-6, (path, rel_err)
            rows.append(dict(L=size, gamma=gamma, rate=fit_rate, rate_over_gamma=fit_rate/gamma,
                             rate_spectral=-row.re, relative_error=rel_err, omega=row.im,
                             s=row.s, min_eig_initial=row.min_eig, min_eig_sampled=df.min_eig.min(),
                             max_trace_error=(df.trace-1).abs().max(),
                             max_fidelity_error=(df.fidelity-df.fidelity_pair).abs().max()))
            ax_f.plot(df.periods, df.fidelity, color=color, label=f"L = {size}")
            ax_f.axhline(steady, color=color, lw=0.8, ls=":", alpha=0.7)
            ax_log.plot(strobe.periods, (log_delta-log_delta[0])/size, "o-", color=color, ms=4)
        ax_f.set_ylim(0, 0.105)
        ax_log.set_xlabel("Time / mode period")
        ax_log.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
        for ax in (ax_log, ax_f):
            ax.set_xticks([0, 0.5, 1, 1.5, 2])
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Scar-projector fidelity")
    axes[1, 0].set_ylabel(r"$L^{-1}\ln |\Delta F(t)/\Delta F(0)|$")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=8)
    summary = pd.DataFrame(rows)
    if notes:
        fig.savefig(ROOT / "single_pair_fidelity_notes.png", dpi=210)
    else:
        fig.savefig(ROOT / "single_pair_fidelity.png", dpi=210)
        summary.to_csv(ROOT / "rates.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

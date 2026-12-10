"""b_p of m_perp from the phase-0 single kick and from the quench, with their uncertainties.

  one kick (MPS L = 48, chi 2048, single_kick_phase0_heatmap.kernel): K_perp = 4 + b_p tau, intercept fixed at 4,
      fitted over every window [start, end], start in STARTS, end in ENDS (all inside the converged tau < tau_c);
      b_p = mean +- spread over the windows; the same windows at chi 1024 show the truncation effect.
  quench (plot_mperp_gap.load, gamma >= GAMMA_MIN, full window): Y/gamma = 4 t + b_p t^2/2 for every gamma;
      b_p = mean +- standard error over the gammas of L = L_QUENCH.

Panels: (a) quench Y/gamma at L_QUENCH with 4 t + b_p t^2/2 (band = +- error) and the integrated single kick;
(b) single-kick K_perp with 4 + b_p tau; (c) b_p of every single-kick window against its end; (d) b_p of every gamma.

Usage: python plot_scripts/mperp_bp_check.py [sweep_dir]   (default data/kjma_sweep)
Writes <sweep_dir>/mperp_bp_check.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from notes_layout import GAMMA_MIN
from plot_mperp_gap import load
from plot_singlet_gap import fit_b
from single_kick_phase0_heatmap import integrated_kernel, kernel, profile

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data" / "kjma_sweep"
MPS = ROOT.parent / "single_kick_mps" / "torch_f32"
STARTS = (0, 0.5, 1, 1.5, 2)
ENDS = (4.0, 4.5, 5.0, 5.4)
L_QUENCH = 24
KICK, QUENCH = "k", "#eb6834"


def fixed(t, k, lo, hi):
    s = (t >= lo - 1e-9) & (t <= hi + 1e-9)
    return np.sum(t[s] * (k[s] - 4)) / np.sum(t[s] ** 2)


def main():
    t, k, tau_c = kernel("mperp", MPS)
    assert max(ENDS) < tau_c, "fit windows must end before the chi 1024 / 2048 split"
    t1, _, f1 = profile("mperp", 1024, MPS)
    k1 = 2 * f1.sum(axis=1)
    win = np.array([[fixed(t, k, a, b) for b in ENDS] for a in STARTS])
    win1 = np.array([[fixed(t1, k1, a, b) for b in ENDS] for a in STARTS])
    b_kick, e_kick = win.mean(), win.std()

    table = load()
    table = table[table.gamma >= GAMMA_MIN]
    per = {L: {g: fit_b(s, "errors", 4) for g, s in table[table.L == L].groupby("gamma")} for L in (20, 24)}
    v = np.array(list(per[L_QUENCH].values()))
    b_q, e_q = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    print(f"one kick: b_p = {b_kick:.3f} +- {e_kick:.3f} (windows {win.min():.3f} - {win.max():.3f}); "
          f"chi 1024 - 2048 at most {np.abs(win1 - win).max():.3f}")
    print(f"quench L = {L_QUENCH}, gamma >= {GAMMA_MIN:g}: b_p = {b_q:.3f} +- {e_q:.3f} (per gamma {np.round(v, 3)})")

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    gammas = sorted(table.gamma.unique())
    colors = dict(zip(gammas, plt.cm.viridis(np.linspace(0.45, 0.92, len(gammas)))))

    # (a) quench
    a = ax[0, 0]
    d = table[table.L == L_QUENCH]
    for g, s in d.groupby("gamma"):
        a.plot(s.t, s.y, color=colors[g], lw=1.4, label=rf"$\gamma$ = {g:g}")
        a.fill_between(s.t, s.y - s.y_sem, s.y + s.y_sem, color=colors[g], alpha=0.25, lw=0)
    tl = np.linspace(0, d.t.max(), 200)
    a.fill_between(tl, 4 * tl + (b_q - e_q) * tl**2 / 2, 4 * tl + (b_q + e_q) * tl**2 / 2, color=QUENCH, alpha=0.3,
                   lw=0)
    a.plot(tl, 4 * tl + b_q * tl**2 / 2, color=QUENCH, lw=1.8, label=rf"$4t+b_pt^2/2$, $b_p$ = {b_q:.2f} ± {e_q:.2f}")
    a.plot(*integrated_kernel("mperp", MPS), color=KICK, lw=2, ls="--", label=r"one kick: $\int_0^tK_\perp$")
    a.plot(tl, 4 * tl, color="0.5", lw=1, ls=":", label=r"$4t$")
    a.set(xlabel=r"$t$", ylabel=r"$-\ln[m_\perp(t)/m_\perp(0)]/\gamma$", xlim=(0, d.t.max()), ylim=(0, None),
          title=rf"(a) quench, L = {L_QUENCH}, $\gamma\geq{GAMMA_MIN:g}$, full windows")
    a.legend(fontsize=8)

    # (b) single-kick kernel
    a = ax[0, 1]
    a.plot(t1, k1, color="#4292c6", lw=1.2, label=r"$\chi$ = 1024")
    a.plot(t, k, color=KICK, lw=1.8, label=r"$\chi$ = 2048")
    tl = np.linspace(0, t[-1], 2)
    a.fill_between(tl, 4 + (b_kick - e_kick) * tl, 4 + (b_kick + e_kick) * tl, color="0.4", alpha=0.3, lw=0)
    a.plot(tl, 4 + b_kick * tl, color="0.25", lw=1.5, label=rf"$4+b_p\tau$, $b_p$ = {b_kick:.2f} ± {e_kick:.2f}")
    a.axvline(tau_c, color="0.5", lw=1, ls="--")
    a.axvspan(tau_c, t[-1], color="0.5", alpha=0.15, lw=0)
    a.set(xlabel=r"$\tau$", ylabel=r"$K_\perp=2\sum_j d_j$", xlim=(0, t[-1]), ylim=(0, None),
          title=r"(b) one kick at phase 0, MPS $L=48$ (grey: $\chi$ not converged)")
    a.legend(fontsize=8, loc="upper left")

    # (c) single-kick b_p per window
    a = ax[1, 0]
    shades = plt.cm.Greys(np.linspace(0.45, 0.95, len(STARTS)))
    for i, (start, shade) in enumerate(zip(STARTS, shades)):
        a.plot(ENDS, win[i], "o-", color=shade, ms=6, label=rf"from $\tau$ = {start:g}")
        a.plot(ENDS, win1[i], "o", mfc="none", color=shade, ms=10, lw=0)
    a.axhspan(b_kick - e_kick, b_kick + e_kick, color="0.4", alpha=0.2, lw=0)
    a.axhline(b_kick, color="0.25", lw=1.5)
    a.axhspan(b_q - e_q, b_q + e_q, color=QUENCH, alpha=0.15, lw=0)
    a.set(xlabel=r"end of the fit window ($\tau$)", ylabel=r"$b_p$ in $4+b_p\tau$",
          title=r"(c) one kick: every window (open circles: $\chi$ = 1024)", ylim=(3.4, 4.8))
    a.legend(fontsize=8, ncol=2)

    # (d) quench b_p per gamma
    a = ax[1, 1]
    for L, mk in ((20, "D"), (24, "^")):
        g, b = zip(*sorted(per[L].items()))
        a.plot(g, b, mk + "-", color=QUENCH if L == L_QUENCH else "#f4a582", ms=8, label=f"quench, L = {L}")
    a.axhspan(b_q - e_q, b_q + e_q, color=QUENCH, alpha=0.2, lw=0)
    a.axhline(b_q, color=QUENCH, lw=1.5)
    a.axhspan(b_kick - e_kick, b_kick + e_kick, color="0.4", alpha=0.2, lw=0)
    a.axhline(b_kick, color="0.25", lw=1.5, ls="--", label=rf"one kick, {b_kick:.2f} ± {e_kick:.2f}")
    a.set(xscale="log", xlabel=r"$\gamma$", ylabel=r"$b_p$ in $4t+b_pt^2/2$", ylim=(3.4, 4.8),
          title=rf"(d) quench: every $\gamma$ (band: L = {L_QUENCH} mean ± error)")
    a.legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=0.3, which="both")
    out = ROOT / "mperp_bp_check.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()

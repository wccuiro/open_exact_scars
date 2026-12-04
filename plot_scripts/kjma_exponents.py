"""Exponents of the noisy Floquet scar quench (KJMA sweep, output of data/bashes/kjma/analyze.py).

For every (L, gamma) of the sweep, from the comparison table quench_L<L>_g<gamma>_dt<dt>_n<cycles>.csv:
- coverage: f(t) = fraction of bonds ever reached, Y = -ln(1 - f) (KJMA: Y = C t^n, C proportional to gamma);
  t_c = first time f >= 1 - 1/e (Y = 1), linear interpolation; Avrami exponent n = slope of ln Y against ln t
  between f = 0.1 and 0.9, and the local slope at Y = 1; the same for the KJMA prediction from the single kicks.
- scar signal: m_perp = |trajectory mean of (mx, my)|, envelope E(t) = max over t' >= t, Gamma_e = 1/t_e at E = 1/e
  (interpolated in ln E), error Gamma_e^2 sigma_m / |dE/dt| (sigma_m with the mx, my covariance), as in fit_states.py.
- gamma exponents: alpha in t_c ~ gamma^-alpha and beta in Gamma_e ~ gamma^beta, local (neighbouring gamma) and
  over ranges of gamma; ballistic KJMA in one dimension: n = 2, alpha = beta = 1/2; isolated kicks on a finite ring
  (every footprint saturated): n = 1, alpha = beta = 1.

Usage: python plot_scripts/kjma_exponents.py [data/kjma_sweep/kjma_plan_r0.125]
Writes kjma_exponents.csv, kjma_gamma_exponents.csv and kjma_exponents.png into that directory.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parent.parent / "data" / "kjma_sweep" / "kjma_plan_r0.125"
TARGET = 1 - np.exp(-1)
F_WINDOW = (0.1, 0.9)


def crossing(t, y, level):
    """First time y >= level, linear interpolation between output times (nan if never)."""
    above = np.nonzero(y >= level)[0]
    if len(above) == 0 or above[0] == 0:
        return np.nan
    i = above[0]
    return t[i-1] + (level - y[i-1]) * (t[i] - t[i-1]) / (y[i] - y[i-1])


def avrami(t, f):
    """Slope of ln Y against ln t for F_WINDOW[0] <= f <= F_WINDOW[1], and the local slope at Y = 1."""
    keep = (f >= F_WINDOW[0]) & (f <= F_WINDOW[1]) & (t > 0)
    if keep.sum() < 3:
        return np.nan, np.nan
    x, y = np.log(t[keep]), np.log(-np.log1p(-f[keep]))
    n_fit = np.polyfit(x, y, 1)[0]
    # Local slope at Y = 1: straight line through the points with 0.5 <= Y <= 2 (f = 0.39 ... 0.86).
    near = keep & (-np.log1p(-np.minimum(f, 1 - 1e-12)) >= 0.5) & (-np.log1p(-np.minimum(f, 1 - 1e-12)) <= 2)
    n_local = np.polyfit(np.log(t[near]), np.log(-np.log1p(-f[near])), 1)[0] if near.sum() >= 3 else np.nan
    return n_fit, n_local


def gamma_e(table):
    """Gamma_e of m_perp and its statistical error (fit_states.py / fit_small_gamma.py convention)."""
    t, m = table.t.to_numpy(), table.m_perp.to_numpy()
    envelope = np.maximum.accumulate(m[::-1])[::-1]
    below = np.nonzero(envelope < np.exp(-1))[0]
    if len(below) == 0:
        return np.nan, np.nan, t[-1]
    i = below[0]
    l0, l1 = np.log(envelope[i-1]), np.log(envelope[i])
    t_e = t[i-1] + (-1 - l0) * (t[i] - t[i-1]) / (l1 - l0)
    mx, my = table.mx.to_numpy(), table.my.to_numpy()
    var = (mx**2 * table.mx_sem**2 + my**2 * table.my_sem**2 + 2 * mx * my * table.mxmy_cov) / np.maximum(m**2, 1e-300)
    sigma = np.sqrt(np.maximum(var.to_numpy()[i], 0))
    lo, hi = max(i - 4, 0), min(i + 4, len(t) - 1)
    slope = abs((envelope[hi] - envelope[lo]) / (t[hi] - t[lo]))
    rate = 1 / t_e
    return rate, rate**2 * sigma / slope if slope > 0 else np.nan, t_e


def read(directory):
    rows = []
    for path in sorted(directory.glob("quench_L*_g*_dt*_n*.csv")):
        L, g, dt = re.match(r"quench_L(\d+)_g([0-9.e-]+)_dt([0-9.]+)_n\d+", path.stem).groups()
        table = pd.read_csv(path)
        t, f, k = table.t.to_numpy(), table.f_observed.to_numpy(), table.f_kjma.to_numpy()
        sem = table.f_sem.to_numpy()
        tc = crossing(t, f, TARGET)
        # Error of t_c from the standard error of f at the crossing and the local slope of f.
        i = np.searchsorted(t, tc) if np.isfinite(tc) else 0
        lo, hi = max(i - 4, 0), min(i + 4, len(t) - 1)
        df = (f[hi] - f[lo]) / (t[hi] - t[lo]) if np.isfinite(tc) else np.nan
        n_fit, n_local = avrami(t, f)
        nk_fit, nk_local = avrami(t, k)
        rate, rate_err, t_e = gamma_e(table)
        rows.append(dict(L=int(L), gamma=float(g), dt=float(dt), t_max=t[-1], f_final=f[-1],
                         t_c=tc, t_c_err=sem[i] / df if np.isfinite(tc) and df > 0 else np.nan,
                         t_c_kjma=crossing(t, k, TARGET), n_fit=n_fit, n_local=n_local,
                         n_kjma_fit=nk_fit, n_kjma_local=nk_local, Gamma_e=rate, Gamma_e_err=rate_err, t_e=t_e,
                         file=path.name))
    return pd.DataFrame(rows).sort_values(["L", "gamma"]).reset_index(drop=True)


def slope(g, y, err=None):
    """Weighted least-squares slope of ln y against ln g and its error (unweighted if no errors)."""
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 2:
        return np.nan, np.nan
    x, z = np.log(g[ok]), np.log(y[ok])
    w = 1 / (err[ok] / y[ok])**2 if err is not None and np.all(np.isfinite(err[ok])) and np.all(err[ok] > 0) else None
    if ok.sum() == 2:
        return (z[1] - z[0]) / (x[1] - x[0]), np.nan
    # cov=True scales by the reduced chi^2: the error includes the misfit of a straight line (curved data).
    coef, cov = np.polyfit(x, z, 1, w=None if w is None else np.sqrt(w), cov=True)
    return coef[0], np.sqrt(cov[0, 0])


def exponents(table, ranges):
    rows = []
    for L, group in table.groupby("L"):
        g = group.gamma.to_numpy()
        for lo, hi in ranges:
            sel = (g >= lo * (1 - 1e-9)) & (g <= hi * (1 + 1e-9))
            part = group[sel]
            gg = part.gamma.to_numpy()
            a, a_err = slope(gg, part.t_c.to_numpy(), part.t_c_err.to_numpy())
            ak, _ = slope(gg, part.t_c_kjma.to_numpy())
            b, b_err = slope(gg, part.Gamma_e.to_numpy(), part.Gamma_e_err.to_numpy())
            rows.append(dict(L=L, gamma_min=lo, gamma_max=hi, points=int(sel.sum()),
                             alpha=-a, alpha_err=a_err, alpha_kjma=-ak, beta=b, beta_err=b_err))
    return pd.DataFrame(rows)


def extrapolate(table, l_min):
    """Gamma_inf, t_c,inf = A of A + B/L over L >= l_min (>= 3 sizes), per gamma; error from the fit (chi^2 scaled)."""
    rows = []
    for g, part in table[table.L >= l_min].groupby("gamma"):
        if len(part) < 3:
            continue
        row = dict(gamma=g, L_min=l_min, sizes=len(part), L_max=part.L.max())
        for column in ("Gamma_e", "t_c"):
            coef, cov = np.polyfit(1 / part.L.to_numpy(), part[column].to_numpy(), 1, cov=True)
            row[column + "_inf"], row[column + "_inf_err"] = coef[1], np.sqrt(cov[1, 1])
            row[column + "_Lmax"] = part[part.L == part.L.max()][column].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def figure(table, limit, output):
    sizes = sorted(table.L.unique())
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sizes)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    ax = axes[0, 0]
    for L, c in zip(sizes, colors):
        part = table[table.L == L]
        ax.errorbar(part.gamma, part.t_c, part.t_c_err, fmt="o-", color=c, ms=4, label=f"L={L}")
        ax.plot(part.gamma, part.t_c_kjma, "x--", color=c, ms=5)
    g = np.geomspace(table.gamma.min(), table.gamma.max())
    ref = table[(table.L == sizes[-1])].set_index("gamma").t_c
    g0 = ref.index.max()
    ax.plot(g, ref[g0] * (g / g0)**-0.5, "k:", lw=1, label=r"$\gamma^{-1/2}$")
    ax.plot(g, ref[g0] * (g / g0)**-1.0, "k-.", lw=1, label=r"$\gamma^{-1}$")
    ax.set(xscale="log", yscale="log", xlabel=r"$\gamma$", ylabel=r"$t_c$ ($f = 1 - 1/e$)",
           title="Coverage time (o measured, x KJMA)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    for L, c in zip(sizes, colors):
        part = table[table.L == L]
        ax.plot(part.gamma, part.n_local, "o-", color=c, ms=4, label=f"L={L}")
        ax.plot(part.gamma, part.n_kjma_local, "x--", color=c, ms=5)
    ax.axhline(2, color="k", ls=":", lw=1)
    ax.axhline(1, color="k", ls="-.", lw=1)
    ax.set(xscale="log", xlabel=r"$\gamma$", ylabel=r"$n = d\ln Y/d\ln t$ at $Y \approx 1$",
           title="Avrami exponent (o measured, x KJMA)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    for L, c in zip(sizes, colors):
        part = table[table.L == L]
        ax.errorbar(part.gamma, part.Gamma_e, part.Gamma_e_err, fmt="o-", color=c, ms=4, label=f"L={L}")
        ax.plot(part.gamma, 1 / part.t_c, "s:", color=c, ms=3, mfc="none")
    fit = limit[limit.gamma >= 0.01]
    ax.errorbar(fit.gamma, fit.Gamma_e_inf, fit.Gamma_e_inf_err, fmt="k*", ms=8,
                label=r"$\Gamma_\infty$ ($A + B/L$, $\gamma \geq 0.01$)")
    ref = table[(table.L == sizes[-1])].set_index("gamma").Gamma_e
    ax.plot(g, ref[g0] * (g / g0)**0.5, "k:", lw=1, label=r"$\gamma^{1/2}$")
    ax.plot(g, ref[g0] * (g / g0)**1.0, "k-.", lw=1, label=r"$\gamma$")
    ax.set(xscale="log", yscale="log", xlabel=r"$\gamma$", ylabel=r"$\Gamma_e$ of $m_\perp$ (squares: $1/t_c$)",
           title="Scar decay rate")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    for L, c in zip(sizes, colors):
        part = table[table.L == L]
        gm = np.sqrt(part.gamma.to_numpy()[1:] * part.gamma.to_numpy()[:-1])
        dl = np.diff(np.log(part.gamma.to_numpy()))
        ax.plot(gm, np.diff(np.log(part.Gamma_e.to_numpy())) / dl, "o-", color=c, ms=4, label=f"L={L}")
        ax.plot(gm, -np.diff(np.log(part.t_c.to_numpy())) / dl, "s:", color=c, ms=3, mfc="none")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.axhline(1, color="k", ls="-.", lw=1)
    ax.set(xscale="log", xlabel=r"$\gamma$ (geometric mean of neighbours)",
           ylabel=r"local exponent: $\beta$ (o, $\Gamma_e$), $\alpha$ (squares, $t_c$)",
           title="Local γ exponents")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    table = read(directory)
    table.to_csv(directory / "kjma_exponents.csv", index=False)
    gammas = sorted(table.gamma.unique())
    ranges = [(gammas[0], gammas[-1]), (0.0001, 0.001), (0.001, 0.01), (0.01, 0.1), (0.0025, 0.025)]
    gexp = exponents(table, ranges)
    gexp.to_csv(directory / "kjma_gamma_exponents.csv", index=False)
    # Thermodynamic limit: A + B/L on every size (L >= 12) and, as a check, without the smallest (L >= 16).
    limits = pd.concat([extrapolate(table, l_min) for l_min in (12, 16)], ignore_index=True)
    limits.to_csv(directory / "kjma_inverse_L.csv", index=False)
    figure(table, limits[limits.L_min == 12], directory / "kjma_exponents.png")
    pd.set_option("display.width", 200)
    print(table.drop(columns="file").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(gexp.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(limits.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    # Exponents of the extrapolated values. Below gamma = 0.01 the 1/L fit is not converged (t_c(1/L) is curved,
    # Gamma_e(24) is 25 - 35 % below the intercept), so those gamma are left out.
    for l_min in (12, 16):
        for lo, hi in ((0.01, 0.1), (0.01, 0.05), (0.025, 0.1)):
            part = limits[(limits.L_min == l_min) & (limits.gamma >= lo) & (limits.gamma <= hi * (1 + 1e-9))]
            beta, beta_err = slope(part.gamma.to_numpy(), part.Gamma_e_inf.to_numpy(), part.Gamma_e_inf_err.to_numpy())
            alpha, alpha_err = slope(part.gamma.to_numpy(), part.t_c_inf.to_numpy(), part.t_c_inf_err.to_numpy())
            print(f"L >= {l_min}, gamma {lo:g} - {hi:g} ({len(part)} points): Gamma_inf ~ gamma^{beta:.3f} +- "
                  f"{beta_err:.3f}, t_c,inf ~ gamma^-{-alpha:.3f} +- {alpha_err:.3f}")


if __name__ == "__main__":
    main()

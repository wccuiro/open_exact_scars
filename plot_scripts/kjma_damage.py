"""Single-kick damage D(tau) from the KJMA calibration runs, and the decay rate it predicts.

The calibration (`--single` runs of rust/examples/floquet_traj_bond.rs) kicks one site of the clean precessing state
with one Pauli (every site, X/Y/Z, 8 phases) and evolves it without noise. The clean orbit is
m = -(cos(phi + t), sin(phi + t)) (h = 1, exact for the circuit), so with c_j = <sigma^+_j> / clean value

    D(tau) = sum_j [1 - Re c_j] = L [1 + mx cos(phi + tau) + my sin(phi + tau)],

the damage of single_kick.py / single_flip (D(0) = 2 for a kick perpendicular to the spin). Independent kicks
(probability p per site and cycle, axis uniform) give ln m_perp(n) = -p sum_{m=1..n} D(age (n - m) dt, birth phase m dt),
so Gamma_e follows from D alone. D is held at its mean over ages 20 - 30 beyond the calibration window.

Writes, next to the analysis tables (default data/kjma_sweep/kjma_plan_r0.125):
  kjma_damage.csv            L, age, D (mean over sites, axes, phases), D_x, D_y, D_z, slope dD/dtau
  kjma_damage_rates.csv      measured Gamma_e of the quench against the one predicted from D at the same L
  kjma_damage_infinite.csv   Gamma from D of the largest L inside its unwrapped window, continued beyond it
  kjma_damage.png
Usage: python plot_scripts/kjma_damage.py [data/kjma_sweep] [WSL used_data dir for the sigma^z single_flip check]
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "data" / "kjma_sweep"
WSL_USED = Path(r"\\wsl.localhost\Ubuntu\home\wccuirom\repos\open_exact_scars\data\used_data")
WRAP_TOL = 0.01      # sizes L and L + 4 agree within 1 %: D of L is the infinite-size damage up to there
TAIL = (20.0, 30.0)  # ages averaged for the saturated damage beyond the calibration window


def damage(root, row):
    """D[phase, axis, site, age] of one calibration block."""
    size, phases, cycles = int(row["L"]), int(row["phases"]), int(row["cycles"])
    out = np.full((phases, 3, size, cycles + 1), np.nan)
    for seed in range(int(row["first"]), int(row["first"]) + int(row["count"])):
        data = pd.read_csv(root / row["directory"] / f"seed_{seed}.csv.gz", usecols=["seed", "phase", "t", "mx", "my"])
        phase, mark = divmod(seed - 1, 3 * size)
        site, axis = divmod(mark, 3)
        angle = data.phase.to_numpy() + data.t.to_numpy()
        out[phase, axis, site] = size * (1 + data.mx * np.cos(angle) + data.my * np.sin(angle))
    if np.isnan(out).any():
        raise ValueError(f"calibration incomplete: {row['directory']}")
    return out


def predicted_rate(d_phase, tail, p, dt, cycles):
    """Gamma_e = 1/t_e of exp(-p sum D) for independent kicks.

    d_phase[phase, age]: D for ages 0 ... A - 1 cycles by birth phase; tail(a) for ages a >= A, the same for every
    phase (an array indexed by a - A, or a number)."""
    phases, ages = d_phase.shape
    n = np.arange(cycles + 1)
    position = (n * dt / (2 * np.pi) % 1) * phases          # birth phase of a kick after cycle m (h = 1)
    left = np.floor(position).astype(int) % phases
    weight = position - np.floor(position)
    exposure = np.zeros(cycles + 1)
    for phase in range(phases):
        births = (left == phase) * (1 - weight) + ((left + 1) % phases == phase) * weight
        births[0] = 0
        exposure += np.convolve(births, d_phase[phase])[:cycles + 1]
    # Births older than A cycles (one birth per cycle from cycle 1): sum of tail(a) over a = A ... n - 1.
    tail = np.broadcast_to(np.asarray(tail, dtype=float), (max(cycles - ages + 1, 1),))
    cumulative = np.concatenate(([0.0], np.cumsum(tail)))
    exposure += cumulative[np.clip(n - ages, 0, len(cumulative) - 1)]
    log_m = -p * exposure
    below = np.nonzero(log_m < -1)[0]
    if len(below) == 0:
        return np.nan
    i = below[0]
    t_e = (i - 1 + (-1 - log_m[i-1]) / (log_m[i] - log_m[i-1])) * dt
    return 1 / t_e


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    used = Path(sys.argv[2]) if len(sys.argv) > 2 else WSL_USED
    output = root / "kjma_plan_r0.125"
    with (root / "kjma_plan.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    singles = {int(r["L"]): r for r in rows if r["mode"] == "single"}
    measured = pd.read_csv(output / "kjma_exponents.csv")
    dt = float(next(iter(singles.values()))["dt"])

    tables, curves, phase_curves = [], {}, {}
    for size, row in sorted(singles.items()):
        d = damage(root, row)
        age = np.arange(d.shape[-1]) * dt
        # Checks: an X kick at phase 0 is a global phase (sigma^x |-> = -|->); D(0) = 2 sin^2, 2 cos^2, 2 for X, Y, Z.
        phi = 2 * np.pi * np.arange(d.shape[0]) / d.shape[0]
        d0 = d[:, :, :, 0].mean(axis=2)
        err0 = np.abs(d0 - 2 * np.stack((np.sin(phi)**2, np.cos(phi)**2, np.ones_like(phi)), axis=1)).max()
        print(f"L={size}: X kick at phase 0 max |D| = {np.abs(d[0, 0]).max():.1e}; D(0) against 2 sin^2, 2 cos^2, 2: "
              f"{err0:.1e}")
        mean = d.mean(axis=(0, 1, 2))
        curves[size] = mean
        phase_curves[size] = d.mean(axis=(1, 2))
        slope = np.gradient(mean, dt)
        tables.append(pd.DataFrame(dict(L=size, age=age, D=mean, D_x=d[:, 0].mean(axis=(0, 1)),
                                        D_y=d[:, 1].mean(axis=(0, 1)), D_z=d[:, 2].mean(axis=(0, 1)), slope=slope)))
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(output / "kjma_damage.csv", index=False)
    sizes = sorted(curves)
    age = np.arange(len(curves[sizes[0]])) * dt

    # Unwrapped window: D of L equals D of L + 4 within WRAP_TOL up to tau_w(L). The largest L has no larger size to
    # compare with: its known infinite-size window is that of the next smaller size (it wraps later, by an unknown
    # amount; beyond, the L = 16, 20 curves show that the post-wrap flattening looks like a slower linear growth).
    wrap = {}
    for small, large in zip(sizes[:-1], sizes[1:]):
        off = np.nonzero(np.abs(curves[small] - curves[large]) > WRAP_TOL * curves[large])[0]
        wrap[small] = age[off[0] - 1] if len(off) else age[-1]
    print(f"unwrapped window (L agrees with L + 4 within {WRAP_TOL:.0%}): " +
          ", ".join(f"L={l}: tau <= {w:.1f}" for l, w in wrap.items()))
    lmax = sizes[-1]
    wrap[lmax] = wrap[sizes[-2]]
    print(f"L={lmax}: infinite-size damage known for tau <= {wrap[lmax]:.1f} (window of L={sizes[-2]})")

    # Sigma^z check: Z kicks of the circuit (dt 0.1) against the continuous-time single_flip D of used_data.
    old = used / "single_kick_damage.csv"
    if old.exists():
        ref = pd.read_csv(old)
        for size in sizes:
            z = table[table.L == size].set_index("age").D_z
            r = ref[ref.L == size].set_index("tau").D_mean
            common = [t for t in (1.0, 2.0, 4.0, 8.0) if t in r.index]
            print(f"L={size} Z kick, circuit / single_flip: " +
                  ", ".join(f"tau={t:g}: {z.loc[np.isclose(z.index, t)].iloc[0]:.3f} / {r[t]:.3f}" for t in common))

    # Finite L: Gamma_e predicted from D of the same L against the measured quench.
    rows_out = []
    for _, m in measured.iterrows():
        size, gamma = int(m.L), m.gamma
        p = -0.75 * np.expm1(-4 * gamma * dt)
        tail = curves[size][(age >= TAIL[0]) & (age <= TAIL[1])].mean()
        cycles = int(round(m.t_max / dt))
        pred = predicted_rate(phase_curves[size], tail, p, dt, max(cycles, int(30 / gamma / size / dt) + 400))
        rows_out.append(dict(L=size, gamma=gamma, Gamma_measured=m.Gamma_e, Gamma_err=m.Gamma_e_err,
                             Gamma_damage=pred, ratio=m.Gamma_e / pred))
    rates = pd.DataFrame(rows_out)
    rates.to_csv(output / "kjma_damage_rates.csv", index=False)

    # Infinite size: D of the largest L (phase-resolved) inside the known window tau <= tau_w, then continued with the
    # same value for every phase: "ballistic" = linear with the slope of the last unit of the window, "flat" = held
    # (finite reach). Only gamma with t_e <= tau_w need no continuation.
    w = wrap[lmax]
    nw = int(round(w / dt))
    inside = age <= w + 1e-9
    fit = (age >= w - 1 - 1e-9) & inside
    c_slope = np.polyfit(age[fit], curves[lmax][fit], 1)[0]
    dw = curves[lmax][nw]
    print(f"L={lmax}: D(tau_w = {w:.1f}) = {dw:.2f}; slope over the last unit of the window {c_slope:.2f}, over "
          f"tau = 1.5 - 2.5: {np.polyfit(age[(age >= 1.5) & (age <= 2.5)], curves[lmax][(age >= 1.5) & (age <= 2.5)], 1)[0]:.2f}")
    window = phase_curves[lmax][:, :nw + 1]
    gammas = np.geomspace(1e-6, 0.1, 61)
    out = {"gamma": gammas}
    for name in ("ballistic", "flat"):
        rate = []
        for g in gammas:
            p = -0.75 * np.expm1(-4 * g * dt)
            cycles = int(1.2 / (p * curves[lmax][0])) + 50     # D >= D(0), so t_e <= 1/(p D(0)/dt)
            a = np.arange(nw + 1, cycles + 1) * dt
            tail = dw + c_slope * (a - w) if name == "ballistic" else dw
            rate.append(predicted_rate(window, tail, p, dt, cycles))
        out[f"Gamma_{name}"] = np.array(rate)
        out[f"t_e_{name}"] = 1 / np.array(rate)
        out[f"exponent_{name}"] = np.gradient(np.log(rate), np.log(gammas))
    inf = pd.DataFrame(out)
    inf["inside_window"] = inf.t_e_ballistic <= w
    inf.to_csv(output / "kjma_damage_infinite.csv", index=False)
    tau = np.arange(0, 12 + dt / 2, dt)
    continuation = np.where(tau <= w, np.interp(tau, age, curves[lmax]), dw + c_slope * (tau - w))

    pd.set_option("display.width", 200)
    print(rates.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    show = inf.iloc[::6][["gamma", "t_e_ballistic", "Gamma_ballistic", "exponent_ballistic", "Gamma_flat",
                          "exponent_flat", "inside_window"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    colors = plt.cm.viridis(np.linspace(0, 0.85, len(sizes)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    ax = axes[0, 0]
    for size, c in zip(sizes, colors):
        ax.plot(age, curves[size], color=c, label=f"L={size}")
        ax.axvline(wrap[size], color=c, ls=":", lw=0.8)
    ax.plot(tau, continuation, "k--", lw=1, label=f"L={lmax} to $\\tau_w$, then linear")
    ax.set(xlim=(0, 12), xlabel=r"age $\tau$ of the kick", ylabel=r"$\bar D(\tau)$ (sites, X/Y/Z, phases)",
           title="Single-kick damage (dotted: end of the unwrapped window)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[0, 1]
    for size, c in zip(sizes, colors):
        sl = table[table.L == size].slope.rolling(5, center=True).mean()
        ax.plot(age, sl, color=c, label=f"L={size}")
    ax.set(xlim=(0, 12), xlabel=r"$\tau$", ylabel=r"$d\bar D/d\tau$", title="Growth rate of the damage")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 0]
    for size, c in zip(sizes, colors):
        part = rates[rates.L == size]
        ax.errorbar(part.gamma, part.ratio, part.Gamma_err / part.Gamma_damage, fmt="o-", color=c, ms=4, label=f"L={size}")
    ax.axhline(1, color="k", lw=0.8)
    ax.set(xscale="log", xlabel=r"$\gamma$", ylabel=r"$\Gamma_e$ measured / predicted from $\bar D$ (same L)",
           title="Quench against independent kicks")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    for name, style in (("ballistic", "-"), ("flat", "--")):
        ax.plot(inf.gamma, inf[f"exponent_{name}"], "k" + style, label=f"from $\\bar D_{{24}}$, {name} beyond $\\tau_w$")
    ax.axvspan(inf.gamma[inf.inside_window].min(), 0.1, color="0.9", label=r"$t_e \leq \tau_w$ (no continuation)")
    for size, c in zip(sizes, colors):
        part = measured[measured.L == size].sort_values("gamma")
        gm = np.sqrt(part.gamma.to_numpy()[1:] * part.gamma.to_numpy()[:-1])
        ax.plot(gm, np.diff(np.log(part.Gamma_e)) / np.diff(np.log(part.gamma)), "o", color=c, ms=3)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.axhline(1, color="k", ls="-.", lw=1)
    ax.set(xscale="log", xlabel=r"$\gamma$", ylabel=r"$d\ln\Gamma/d\ln\gamma$",
           title="Exponent: infinite-size damage (lines), quench per L (dots)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(output / "kjma_damage.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

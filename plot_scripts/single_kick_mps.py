"""Single depolarizing kick on the open chain, MPS (julia/single_kick_mps.jl): what limits the simulation, the size or
the bond dimension?

Reads data/single_kick_mps/profile_L<L>_m<m>_chi<chi>.csv (one file per phase index m and chi_max; X, Y, Z runs).
Depolarizing average per phase: (1/3)(X + Y + Z); at the phases where one Pauli is a phase and the other equals Z, the
file holds only Z (weight 2/3) and the unkicked state (weight 1/3: R = 0, m on the clean orbit) is added here.
D(t) = sum_j [1 + mx_j cos(phi + t) + my_j sin(phi + t)] from the averaged magnetization.

- Border time tau_b(L', m): the first time the averaged <R> exceeds BORDER on an end bond of a chain of L' sites
  centred on the kick (kick site L'/2 as in the runs), read from the long chain: its bonds at distances L'/2 to the left
  and L'/2 - 2 to the right of the kick (the long chain is the same circuit there until the front arrives). Taken from
  the largest chi of each phase.
- Bond-dimension time tau_chi(chi, m): the first time the averaged <R> profile at chi differs from the one at 2 chi by
  more than TOL of the profile maximum (largest difference over bonds), or D by more than TOL relative.
- Largest useful L'(chi): the largest L' whose border time is not after tau_chi(chi), for every phase with a 2 chi run.

Any subset of phases and chi (e.g. only m = 0 at chi = 256).
Usage: python plot_scripts/single_kick_mps.py [data/single_kick_mps]
Writes single_kick_mps.png (4 panels), single_kick_mps_border.csv, single_kick_mps_chi.csv and prints the tables.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parent.parent / "data" / "single_kick_mps"
BORDER = 0.02
TOL = 0.01
CHI = r"$\chi$"


def averaged(path):
    """Depolarizing average of one profile file: dict with t (cycles), R (cycles x bonds), D (cycles), bond (max
    bond dimension per cycle over the runs), S (cycles x bonds, mean over runs)."""
    p = pd.read_csv(path)
    L, phase = int(p.L.iloc[0]), float(p.phase.iloc[0])
    axes = sorted(p.axis.unique())
    weights = {"Z": 2 / 3} if axes == ["Z"] else {a: 1 / 3 for a in axes}
    w_clean = 1 - sum(weights.values())
    cycles = np.sort(p.cycle.unique())
    t = p.groupby("cycle").t.first().loc[cycles].to_numpy()
    shape = (len(cycles), L)
    R, mx, my, S = (np.zeros(shape) for _ in range(4))
    bond = np.zeros(len(cycles), dtype=int)
    for axis, w in weights.items():
        q = p[p.axis == axis].sort_values(["cycle", "site"])
        q = q[q.cycle.isin(cycles)]
        R += w * q.R.to_numpy().reshape(shape)
        mx += w * q.mx.to_numpy().reshape(shape)
        my += w * q.my.to_numpy().reshape(shape)
        S += q.S.to_numpy().reshape(shape) / len(weights)
        bond = np.maximum(bond, q.bond_dim.to_numpy().reshape(shape).max(axis=1))
    mx += w_clean * -np.cos(phase + t)[:, None]
    my += w_clean * -np.sin(phase + t)[:, None]
    D = (1 + mx * np.cos(phase + t)[:, None] + my * np.sin(phase + t)[:, None]).sum(axis=1)
    return dict(L=L, phase=phase, t=t, R=R[:, :-1], D=D, bond=bond, S=S[:, :-1])


def border_times(run, kick, sizes):
    """tau_b for chains of L' sites centred on `kick` (site L'/2 of the short chain)."""
    out = {}
    for size in sizes:
        left, right = kick - size // 2, kick + size // 2 - 2   # end bonds (left, left+1), (right, right+1)
        if left < 0 or right > run["R"].shape[1] - 1:
            continue
        hit = np.nonzero(np.maximum(run["R"][:, left], run["R"][:, right]) > BORDER)[0]
        out[size] = run["t"][hit[0]] if len(hit) else np.nan
    return out


def deviation(a, b):
    """Relative deviation of the run a (chi) from b (2 chi) on their common cycles: t, profile, D."""
    n = min(len(a["t"]), len(b["t"]))
    dr = np.abs(a["R"][:n] - b["R"][:n]).max(axis=1) / b["R"][:n].max(axis=1)
    dd = np.abs(a["D"][:n] - b["D"][:n]) / np.maximum(b["D"][:n], 1e-12)
    return b["t"][:n], dr, dd


def main():
    directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    runs = {}
    for path in sorted(directory.glob("profile_L*_m*_chi*.csv")):
        L, m, chi = map(int, re.match(r"profile_L(\d+)_m(\d+)_chi(\d+)\.csv", path.name).groups())
        runs[(L, chi, m)] = averaged(path)
    if not runs:
        sys.exit(f"no profile files in {directory}")
    L = max(k[0] for k in runs)
    chis = sorted({k[1] for k in runs if k[0] == L})
    phases = sorted({k[2] for k in runs if k[0] == L})
    kick = L // 2
    sizes = list(range(8, L + 1, 4))
    top = {m: max(chi for (l, chi, mm) in runs if l == L and mm == m) for m in phases}

    rows = []
    for (l, chi, m), run in runs.items():
        if l == L:
            for size, tb in border_times(run, kick, sizes).items():
                rows.append(dict(chi=chi, phase_index=m, L=size, t_border=tb))
    border = pd.DataFrame(rows)
    border.to_csv(directory / "single_kick_mps_border.csv", index=False)
    best = border[[top[m] == chi for m, chi in zip(border.phase_index, border.chi)]]
    table = best.pivot(index="L", columns="phase_index", values="t_border")
    print(f"border time (averaged <R> > {BORDER} on an end bond), largest chi of each phase {top}:")
    print(table.to_string(float_format=lambda x: f"{x:.1f}"))

    rows, deviations = [], {}
    for chi in chis:
        for m in phases:
            a, b = runs.get((L, chi, m)), runs.get((L, 2 * chi, m))
            if a is None:
                continue
            t_chi = np.nan
            if b is not None:
                t, dr, dd = deviation(a, b)
                deviations[(chi, m)] = (t, dr, dd)
                bad = np.nonzero((dr > TOL) | (dd > TOL))[0]
                t_chi = t[bad[0]] if len(bad) else np.inf
            rows.append(dict(chi=chi, phase_index=m, t_chi=t_chi, t_end=a["t"][-1], max_bond_end=a["bond"][-1]))
    chi_table = pd.DataFrame(rows)
    chi_table.to_csv(directory / "single_kick_mps_chi.csv", index=False)
    useful = []
    for chi, part in chi_table.groupby("chi"):
        known = part.dropna(subset=["t_chi"])
        if known.empty:
            continue
        largest = None
        for size in sizes:
            ok = [size in table.index and m in table.columns and np.isfinite(table.loc[size, m])
                  and table.loc[size, m] <= tc for m, tc in zip(known.phase_index, known.t_chi)]
            if all(ok):
                largest = size
        useful.append(dict(chi=chi, phases=",".join(map(str, known.phase_index)), largest_L=largest))
    print(f"\nbond-dimension time (profile or D off by > {TOL:.0%} against 2 chi; nan: no 2 chi run):")
    print(chi_table.pivot(index="phase_index", columns="chi", values="t_chi").to_string(float_format=lambda x: f"{x:.1f}"))
    print("\nlargest L whose border time is not after the bond-dimension time (phases with a 2 chi run):")
    print(pd.DataFrame(useful).to_string(index=False))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    # (a) cone of the averaged <R> at the largest chi of all
    chi_max = max(top.values())
    m_show = min(m for m in phases if top[m] == chi_max)
    run = runs[(L, chi_max, m_show)]
    im = axes[0, 0].imshow(run["R"].T, origin="lower", aspect="auto", cmap="magma",
                           extent=[run["t"][0], run["t"][-1], 0.5, L - 0.5], vmin=0, vmax=0.1)
    fig.colorbar(im, ax=axes[0, 0], label=r"averaged $\langle R_{j,j+1}\rangle$ (clipped at 0.1)")
    axes[0, 0].axhline(kick - 0.5, color="w", lw=0.6, ls=":")
    axes[0, 0].set(xlabel=r"$\tau$", ylabel="bond j", title=f"L = {L}, phase index {m_show}, {CHI} = {chi_max}")
    # (b) border time against L' (largest chi of each phase); bond-dimension times as dashed lines
    for i, m in enumerate(phases):
        part = best[best.phase_index == m].sort_values("L")
        axes[0, 1].plot(part.L, part.t_border, marker="o", ms=3, color=f"C{i}", label=f"m = {m} ({CHI} = {top[m]})")
        for _, row in chi_table[(chi_table.phase_index == m) & chi_table.t_chi.notna()].iterrows():
            axes[0, 1].axhline(row.t_chi, color=f"C{i}", ls="--", lw=0.8)
            axes[0, 1].annotate(f"{CHI} = {int(row.chi)} fails (m = {m})", (sizes[0], row.t_chi), fontsize=7,
                                color=f"C{i}", va="bottom")
    axes[0, 1].set(xlabel="chain length L'", ylabel=r"border time $\tau_b$", title=f"front at the ends (<R> > {BORDER})")
    axes[0, 1].legend(fontsize=7, ncol=2, frameon=False)
    # (c) deviation of chi from 2 chi
    for i, ((chi, m), (t, dr, dd)) in enumerate(sorted(deviations.items())):
        axes[1, 0].plot(t, dr, color=f"C{i}", label=f"profile, {CHI} = {chi} vs {2 * chi}, m = {m}")
        axes[1, 0].plot(t, dd, color=f"C{i}", ls="--", label=f"D, {CHI} = {chi} vs {2 * chi}, m = {m}")
    axes[1, 0].axhline(TOL, color="0.5", lw=0.8)
    axes[1, 0].set(yscale="log", ylim=(1e-6, 1), xlabel=r"$\tau$", ylabel="relative deviation",
                   title=r"$\chi$ against $2\chi$ (profile: largest bond difference / maximum)")
    axes[1, 0].legend(fontsize=7, frameon=False)
    # (d) D(tau) per chi, mean over the phases every chi has
    common = [m for m in phases if all((L, chi, m) in runs for chi in chis)]
    for i, chi in enumerate(chis):
        sets = [runs[(L, chi, m)] for m in common]
        n = min(len(a["t"]) for a in sets)
        axes[1, 1].plot(sets[0]["t"][:n], np.mean([a["D"][:n] for a in sets], axis=0), color=f"C{i}", label=f"{CHI} = {chi}")
    axes[1, 1].set(xlabel=r"$\tau$", ylabel=r"$\bar D(\tau)$ (depolarizing)",
                   title=f"damage of one kick, phases {','.join(map(str, common))}")
    axes[1, 1].legend(frameon=False)
    fig.savefig(directory / "single_kick_mps.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()

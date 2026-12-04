"""Plot the total and per-bond singlet expectation in the prepared single-pair states at t=0."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_single_pair_fidelity import GAMMAS, ROOT


def main():
    sizes = [6, 5, 4]
    fig, (total, average) = plt.subplots(1, 2, figsize=(8.0, 3.8), constrained_layout=True)
    colors = ["#245581", "#c45a18", "#167359"]
    markers = ["o", "s", "^"]
    rows = []
    for (gamma, tag), color, marker in zip(GAMMAS, colors, markers):
        values = []
        for size in sizes:
            path = ROOT / f"L{size}_g{tag}" / "state.csv"
            pauli = pd.read_csv(path, float_precision="round_trip").set_index(["x_mask", "z_mask"]).trace_rho_P
            trace = pauli.loc[0, 0]
            bonds = []
            for site in range(size):
                mask = (1 << site) | (1 << ((site + 1) % size))
                corr = pauli.loc[mask, 0] + pauli.loc[mask, mask] + pauli.loc[0, mask]
                bonds.append((trace - corr) / 4)
            rj = sum(bonds)
            values.append(rj)
            rows.append(dict(L=size, inv_L=1/size, gamma=gamma, Rj=rj, Rj_per_bond=rj/size,
                             excess_over_steady=rj-size/4))
        inv_size = 1 / np.array(sizes)
        label = r"$\gamma=10^{-5}$" if gamma == 1e-5 else rf"$\gamma={gamma}$"
        style = dict(color=color, marker=marker, fillstyle="none", lw=1.4, ms=6, label=label)
        total.plot(inv_size, values, **style)
        average.plot(inv_size, np.array(values)/sizes, **style)
    average.axhline(0.25, color="0.35", ls=":", lw=1, label=r"$\rho_{\rm ss}$")
    total.set_ylabel(r"Total singlet expectation $R_j$")
    average.set_ylabel(r"Singlet probability per bond $R_j/L$")
    average.ticklabel_format(axis="y", useOffset=False)
    for ax in (total, average):
        ax.set_xticks(inv_size, [f"1/{size}" for size in sizes])
        ax.set_xlabel(r"Inverse system size $1/L$")
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = average.get_legend_handles_labels()
    total.legend(handles, labels, frameon=False, fontsize=9, loc="upper right")
    fig.savefig(ROOT / "Rj_vs_invL.png", dpi=240)
    pd.DataFrame(rows).to_csv(ROOT / "Rj_vs_invL.csv", index=False)


if __name__ == "__main__":
    main()

"""Generate Round 2 presentation figures self-contained under latex/presentation/figures/.

Produces:
  1A: figures/singlet_sum_L8.png           (Slide 3: fine small-t down to 1e-4 merged with long-t runs)
  1C: figures/scar_return_fidelity_L4_L7.png (Slide 11: exact F0(t) from spectrum CSVs, F0(0)=1 for L=4..7)
  1D: figures/singlet_init_L6_g0.1.png     (Slide 12: scar min Rbar and z-Neel max Rbar, clean gap line)
  1B: figures/kjma_pulses_off_first_L20.png (Slide 7: L=20 pulsed trajectories vs continuous) if data exists.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
PRES = REPO / "latex" / "presentation"
PDATA = PRES / "data"
FIG = PRES / "figures"

mpl.rcParams.update({
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.9,
})


def make_singlet_sum_L8():
    L = 8
    orig = DATA / "singlet_sum"
    fine = PDATA / "singlet_sum_fine"
    gammas = [0.01, 0.1, 1.0]
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]

    fig, (ax_t, ax_g) = plt.subplots(1, 2, figsize=(10.0, 3.95), sharey=True, layout="constrained")
    axins = ax_t.inset_axes([0.08, 0.44, 0.38, 0.40])
    gt_end = []

    print("=== 1A: singlet_sum_L8 merged summary ===")
    for g, c in zip(gammas, colors):
        gtag = f"{g:g}"
        frames = []
        # Priority: finest dt first
        sources = [
            fine / "dt1e-4" / f"states_minus-x_L{L}_g{gtag}_chxyz.csv",
            fine / "dt1e-3" / f"states_minus-x_L{L}_g{gtag}_chxyz.csv",
            fine / "dt1e-2" / f"states_minus-x_L{L}_g{gtag}_chxyz.csv",
            orig / f"states_minus-x_L{L}_g{gtag}_chxyz.csv",
        ]
        for p in sources:
            df = pd.read_csv(p, on_bad_lines="skip").dropna(subset=["t", "sum_R"])
            frames.append(df[["t", "sum_R"]])
        merged = pd.concat(frames, ignore_index=True)
        merged["t_key"] = merged["t"].round(8)
        merged = merged.drop_duplicates(subset=["t_key"], keep="first").sort_values("t").reset_index(drop=True)
        r = merged["sum_R"] / L
        t = merged["t"]

        print(f"gamma={gtag}: total pts={len(merged)}, t=[{t.iloc[1]:.1e} .. {t.iloc[-1]:g}], sum_R/L_end={r.iloc[-1]:.6f}")
        pos = t > 0
        ax_t.plot(t[pos], r[pos], color=c, lw=2.0)
        ax_g.plot(g * t, r, color=c, lw=2.0, label=rf"$\gamma = {gtag}$")
        gt_end.append(float(g * t.iloc[-1]))

        # Direct label near R/L = 0.13
        i = (r - 0.135).abs().idxmin()
        ax_t.annotate(
            rf"$\gamma={gtag}$",
            (t.iloc[i], r.iloc[i]),
            xytext=(6, -2),
            textcoords="offset points",
            fontsize=8.5,
            color="0.15",
            ha="left",
            va="top",
        )

        # Log-log small-t inset showing exact ~ 2 * gamma * t
        small = (t >= 1e-4) & (t <= 0.15)
        axins.loglog(t[small], r[small], color=c, lw=1.6)

    # Inset formatting + 2*gamma*t reference slope for gamma=1
    t_ref = np.array([1e-4, 0.04])
    axins.loglog(t_ref, 2.0 * 1.0 * t_ref, color="0.35", ls=":", lw=1.0)
    axins.text(0.08, 0.86, r"$\langle\Sigma R\rangle/L \simeq 2\gamma t$", transform=axins.transAxes, fontsize=7.0, color="0.25")
    axins.set_xlim(1e-4, 0.15)
    axins.set_ylim(1e-6, 0.25)
    axins.set_xticks([1e-4, 1e-2])
    axins.set_yticks([1e-6, 1e-3, 1e-1])
    axins.tick_params(labelsize=6.5, pad=1.5)
    axins.spines[["top", "right"]].set_visible(False)
    axins.grid(color="0.93", lw=0.4)

    for ax in (ax_t, ax_g):
        ax.axhline(0.25, color="0.55", lw=0.9, ls="--", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="0.92", lw=0.6)

    ax_t.text(0.98, 0.254, r"$1/4$ (infinite temperature)", transform=ax_t.get_yaxis_transform(),
              fontsize=8.0, color="0.4", va="bottom", ha="right")
    ax_t.set_xscale("log")
    ax_t.set_xlim(1e-4, 80)
    ax_t.set_xlabel("$t$")
    ax_g.set_xlabel(r"$\gamma t$")
    ax_g.set_xlim(0, min(gt_end))
    ax_t.set_ylabel(r"$\langle \Sigma_j\, R_{j,j+1} \rangle / L$")
    ax_t.set_ylim(-0.005, 0.275)
    ax_g.legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.suptitle(rf"Scar state $|-\rangle^{{\otimes 8}}$, depolarizing noise $\sqrt{{\gamma}}\,\sigma^\alpha_j$, "
                 rf"exact $\rho$, $L = 8$ ($dt \geq 10^{{-4}}$)", fontsize=10.5)
    out = FIG / "singlet_sum_L8.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Wrote", out)


def make_scar_return_fidelity():
    gammas = [0.01, 0.1]
    sizes = [4, 5, 6, 7]
    colors = {4: "#2a77d4", 5: "#1aae7e", 6: "#e8673a", 7: "#7a3aa0"}
    T = 2.0 * np.pi
    t_grid = np.linspace(0.0, 3.0 * T, 601)
    periods_grid = t_grid / T
    strobe_m = np.array([0, 1, 2, 3], dtype=float)
    strobe_t = strobe_m * T

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex=True, constrained_layout=True)

    print("\n=== 1C: exact F0(t) for L=4..7 ===")
    for col, gamma in enumerate(gammas):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        ax_top.set_title(rf"$\gamma = {gamma:g}$" if gamma >= 0.01 else rf"$\gamma = 10^{{-2}}$", fontsize=10)

        for L in sizes:
            df = pd.read_csv(DATA / f"spectrum_L{L}_chxyz_g{gamma:g}.csv")
            df = df[np.isclose(df["gamma"], gamma)]
            re = df["re"].to_numpy()[:, None]
            im = df["im"].to_numpy()[:, None]
            oc_re = df["oc_re"].to_numpy()[:, None]
            oc_im = df["oc_im"].to_numpy()[:, None]

            f0_check = float(oc_re.sum())
            assert abs(f0_check - 1.0) < 1e-9, (L, gamma, f0_check)

            phase = im * t_grid[None, :]
            decay = np.exp(re * t_grid[None, :])
            ft = (decay * (oc_re * np.cos(phase) - oc_im * np.sin(phase))).sum(axis=0)

            sp_phase = im * strobe_t[None, :]
            sp_decay = np.exp(re * strobe_t[None, :])
            f_strobe = (sp_decay * (oc_re * np.cos(sp_phase) - oc_im * np.sin(sp_phase))).sum(axis=0)

            ss = 2.0 ** (-L)
            # Only plot stroboscopic log where signal strictly exceeds noise floor 1e-4
            delta = f_strobe - ss
            valid = delta > 1e-4
            y_log = np.log(delta[valid] / (1.0 - ss)) / L

            c = colors[L]
            ax_top.plot(periods_grid, ft, color=c, lw=1.6, label=rf"$L = {L}$")
            ax_top.plot(strobe_m[valid], f_strobe[valid], "o", color=c, ms=3.5, mfc="white", mew=1.1)
            ax_bot.plot(strobe_m[valid], y_log, "o-", color=c, lw=1.6, ms=4.2, label=rf"$L = {L}$")

            rate_norm = -np.log(f_strobe[1] - ss) / (T * L * gamma)
            print(f"g={gamma:g}, L={L}: F0(0)={f0_check:.8f}, F0(T)={f_strobe[1]:.6f}, F0(2T)={f_strobe[2]:.6f}, -ln(dF(T))/(TLg)={rate_norm:.4f}")

        # Asymptote slope reference -2 * gamma * t = -2 * gamma * T * m
        m_ref = np.array([0.0, 3.0 if gamma == 0.01 else 1.15])
        ax_bot.plot(m_ref, -2.0 * gamma * T * m_ref, color="0.25", ls="--", lw=1.1,
                    label=rf"slope $-2\gamma T$" if col == 0 else None)

        ax_top.set_ylim(-0.04, 1.07)
        ax_top.set_xlim(-0.08, 3.08)
        ax_top.annotate(r"$F_0(0)=1$" + "\n(all $L$)", xy=(0.0, 1.0), xytext=(0.35, 0.90),
                        fontsize=7.8, color="0.2",
                        arrowprops=dict(arrowstyle="->", color="0.35", lw=0.8))

        if gamma == 0.01:
            ax_bot.set_ylim(-0.46, 0.04)
            ax_bot.text(1.75, -0.09, r"collapses $\to -2\gamma t$", fontsize=7.8, color="0.25")
        else:
            ax_bot.set_ylim(-1.40, 0.08)
            ax_bot.text(1.08, -0.82, r"for $m \geq 2$:" + "\n" + r"$|F_0 - 2^{-L}| < 10^{-4}$" + "\n(saturated)",
                        fontsize=7.5, color="0.35", bbox=dict(boxstyle="round,pad=0.25", fc="0.97", ec="0.82"))

        for ax in (ax_top, ax_bot):
            ax.set_xticks([0, 1, 2, 3])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="0.92", lw=0.6)
        ax_bot.set_xlabel(r"Time $t / T$  ($T = 2\pi/h$)")

    axes[0, 0].set_ylabel(r"Return fidelity $F_0(t) = \mathrm{Tr}[\rho_0\rho(t)]$")
    axes[1, 0].set_ylabel(r"$L^{-1}\ln\left[\frac{F_0(mT)-2^{-L}}{1-2^{-L}}\right]$")
    axes[0, 0].legend(frameon=False, loc="upper right", fontsize=8.0, ncol=2)
    axes[1, 0].legend(frameon=False, loc="lower left", fontsize=7.8)
    fig.suptitle(r"Exact ED ($\rho_0 = |-\rangle^{\otimes L}$, depolarizing noise, $L = 4$–$7$): extensive global fidelity decay",
                 fontsize=10.2)
    out = FIG / "scar_return_fidelity_L4_L7.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Wrote", out)


def make_singlet_init_L6():
    L = 6
    gamma = 0.1
    INK, MUTED = "#0b0b0b", "#777570"
    specs = [
        ("", r"$|-\rangle^{\otimes 6}$ (scar)", "#2a78d6", "min"),
        ("_initneel", r"$z$-Néel $|\uparrow\downarrow\uparrow\downarrow\uparrow\downarrow\rangle$", "#e34948", "max"),
    ]
    rows = []
    for sfx, label, color, extr in specs:
        d = pd.read_csv(DATA / f"spectrum_L{L}_chxyz_g{gamma:g}{sfx}.csv")
        d = d[(d["gamma"] == gamma) & (d["im"] >= 0)].copy()
        d["rbar"] = L / 4.0 + np.where(d["im"] > 0, 2.0, 1.0) * d["cr_re"]
        d["steady"] = (d["re"] == 0) & (d["im"] == 0)
        rows.append((label, color, extr, d))

    # Find gap: slowest non-steady real/complex decay rate
    all_dec = rows[0][3][~rows[0][3]["steady"]]
    gap_row = all_dec.loc[all_dec["re"].idxmax()]
    gap_re = float(gap_row["re"])
    print(f"\n=== 1D: singlet_init_L6_g0.1 gap Re lambda = {gap_re:.6f} ===")

    lo = min(d["rbar"].min() for *_, d in rows)
    hi = max(d["rbar"].max() for *_, d in rows)
    pad = 0.08 * (hi - lo)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6), sharey=True, layout="constrained")
    for ax_row, (label, color, extr, d) in zip(axes, rows):
        rest, ss = d[~d["steady"]], d[d["steady"]]
        pick = rest.loc[rest["rbar"].idxmin() if extr == "min" else rest["rbar"].idxmax()]
        total = L / 4.0 + (rest["rbar"] - L / 4.0).sum()
        if abs(total) < 1e-9:
            total = 0.0
        marker = "v" if extr == "min" else "^"
        pick_lab = r"$\min\,\bar R_j$" if extr == "min" else r"$\max\,\bar R_j$"
        val_fmt = f"{pick.rbar:.3f}" if extr == "min" else f"{pick.rbar:.2f}"
        print(f"  {label}: sum={total:.4f}, {extr} Rbar={pick.rbar:.4f} at Re lambda={pick.re:.4f}")

        for ax, xcol in zip(ax_row, ("re", "im")):
            ax.axhline(L / 4.0, ls=":", color=MUTED, lw=1.0)
            if xcol == "re":
                ax.axvline(gap_re, ls="--", color="0.55", lw=0.9, zorder=1)
                ax.text(gap_re + 0.03, hi + 0.02 * (hi - lo), rf"gap $\Delta = {-gap_re/gamma:.2f}\gamma$",
                        fontsize=8.0, color="0.35", va="top", ha="left")
            ax.scatter(
                rest[xcol].abs() if xcol == "im" else rest[xcol],
                rest["rbar"],
                s=15,
                color=color,
                alpha=0.78,
                edgecolors="white",
                linewidths=0.3,
                label="modes / pairs",
            )
            ax.scatter(
                ss[xcol],
                ss["rbar"],
                marker="*",
                s=190,
                color="#f0c419",
                edgecolors=INK,
                zorder=5,
                label=r"steady state ($\lambda = 0$)",
            )
            px = abs(pick[xcol]) if xcol == "im" else pick[xcol]
            ax.scatter(
                [px],
                [pick["rbar"]],
                marker=marker,
                s=95,
                facecolors="none",
                edgecolors=INK,
                lw=1.35,
                zorder=6,
                label=f"{pick_lab} = {val_fmt}",
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="0.92", lw=0.6)

        ax_row[0].set_ylabel(r"$\bar R_j = L/4 + m_j\,\mathrm{Re}[c_j\,\mathrm{Tr}(R_j\Sigma R)]$")
        title_extr = rf"min $\bar R$ = {pick.rbar:.3f}" if extr == "min" else rf"max $\bar R$ = {pick.rbar:.2f}"
        ax_row[0].set_title(
            rf"{label}:  $\langle \Sigma R\rangle_0$ = {total:.1f};  {title_extr} at $\mathrm{{Re}}\,\lambda$ = {pick.re:.3f}",
            fontsize=9.3,
            loc="left",
        )
        loc = "lower left" if extr == "min" else "upper left"
        ax_row[0].legend(frameon=False, fontsize=8.0, loc=loc)

    axes[1, 0].set_xlabel(r"$\mathrm{Re}\,\lambda_j$")
    axes[1, 1].set_xlabel(r"$|\mathrm{Im}\,\lambda_j|$")
    axes[0, 0].set_ylim(lo - pad, hi + pad)
    fig.suptitle(rf"Same Liouvillian spectrum, two initial states: $L = {L}$, $\gamma = {gamma:g}$ (xyz noise; dotted: $L/4$)",
                 fontsize=10.5)
    out = FIG / f"singlet_init_L{L}_g{gamma:g}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Wrote", out)


def make_pulsed_L20():
    cont_p = DATA / "kjma_sweep" / "kjma_plan_r0.125" / "quench_L20_g0.025_dt0.1_n140.csv"
    pulse_p = PDATA / "floquet_off_on_L20_g0.025.csv"
    if not (cont_p.exists() and pulse_p.exists()):
        print("\n=== 1B: L=20 pulsed CSV not yet present; skipping kjma_pulses_off_first_L20.png ===")
        return

    dc = pd.read_csv(cont_p).copy()
    # Propagate delta-method SEM on m_perp = hypot(mx, my) from continuous trajectory CSV
    dc_var = (dc["mx"]**2 * dc["mx_sem"]**2 + dc["my"]**2 * dc["my_sem"]**2 + 2.0 * dc["mx"] * dc["my"] * dc["mxmy_cov"]).clip(lower=0.0)
    dc["m_perp_err"] = np.where(dc["m_perp"] > 0.0, np.sqrt(dc_var) / dc["m_perp"], np.hypot(dc["mx_sem"], dc["my_sem"]))

    dp = pd.read_csv(pulse_p)
    dt = float(dp["t"].iloc[1] - dp["t"].iloc[0])
    # Determine window duration from gamma_previous column
    gp = dp["gamma_previous"].iloc[1:].to_numpy()
    is_off = gp == 0.0
    changes = np.where(np.diff(is_off.astype(int)) != 0)[0] + 1
    bounds = np.concatenate([[0], changes, [len(is_off)]])
    window_cycles = int(bounds[1] - bounds[0])
    tw = window_cycles * dt

    inv_e = np.exp(-1.0)
    ic_cross = int((dc["m_perp"] <= inv_e).idxmax())
    ip_cross = int((dp["m_perp"] <= inv_e).idxmax())
    t_cont_e = float(dc.loc[ic_cross, "t"])
    t_pulse_e = float(dp.loc[ip_cross, "t"])

    print(f"\n=== 1B: L=20 pulsed off-first summary (window={window_cycles} cycles = {tw:.1f}) ===")
    print(f"Continuous 1/e: t={t_cont_e:.2f}, m_perp={dc.loc[ic_cross, 'm_perp']:.4f} +/- {dc.loc[ic_cross, 'm_perp_err']:.4f}")
    print(f"Pulsed 1/e:     t={t_pulse_e:.2f}, m_perp={dp.loc[ip_cross, 'm_perp']:.4f} +/- {dp.loc[ip_cross, 'm_perp_err']:.4f}")
    for idx in range(len(bounds) - 1):
        c0 = int(bounds[idx])      # cycle index at start of window
        c1 = int(bounds[idx + 1])  # cycle index at end of window
        kind = "OFF" if is_off[bounds[idx]] else "ON"
        r0, r1 = dp.iloc[c0], dp.iloc[c1]
        drop_pct = 100.0 * (r1.m_perp - r0.m_perp) / r0.m_perp
        print(f"  Window {idx} ({kind:3s}, t={r0.t:.1f}..{r1.t:.1f}): "
              f"m_perp {r0.m_perp:.4f}+/-{r0.m_perp_err:.4f} -> {r1.m_perp:.4f}+/-{r1.m_perp_err:.4f} ({drop_pct:+.1f}%)")

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(8.8, 5.4), sharex=True, constrained_layout=True)
    tmax = float(dp["t"].max())
    dc_sub = dc[dc["t"] <= tmax + 1e-9]

    for idx in range(len(bounds) - 1):
        t0 = float(dp.iloc[bounds[idx]]["t"])
        t1 = float(dp.iloc[bounds[idx + 1]]["t"])
        off = bool(is_off[bounds[idx]])
        bg = "#e4f2f8" if off else "#fdf0d5"
        fg = "#16506e" if off else "#7b4b00"
        for ax in (ax_top, ax_bot):
            ax.axvspan(t0, t1, color=bg, alpha=0.9, zorder=0)
        if t1 - t0 >= 0.4 * tw:
            ax_top.text(0.5 * (t0 + t1), 1.07, "OFF" if off else "ON",
                        ha="center", va="bottom", fontsize=8.8, color=fg, fontweight="bold")

    ax_top.axhline(inv_e, color="#a83226", ls=":", lw=1.4, label=r"$1/e$ threshold")
    ax_top.fill_between(
        dc_sub["t"],
        dc_sub["m_perp"] - dc_sub["m_perp_err"],
        dc_sub["m_perp"] + dc_sub["m_perp_err"],
        color="0.45",
        alpha=0.18,
    )
    ax_top.plot(dc_sub["t"], dc_sub["m_perp"], color="0.38", ls="--", lw=1.7, label=r"Continuously on ($N=224$, $\pm 1\sigma$)")

    ax_top.fill_between(
        dp["t"],
        dp["m_perp"] - dp["m_perp_err"],
        dp["m_perp"] + dp["m_perp_err"],
        color="#2a77d4",
        alpha=0.22,
    )
    ax_top.plot(dp["t"], dp["m_perp"], color="#133d6e", lw=2.3, label=r"Pulsed off-first ($N=128$, $\pm 1\sigma$)")
    ax_top.plot([t_pulse_e], [dp.loc[ip_cross, "m_perp"]], "o", color="#a83226", ms=5.5, zorder=6)

    ax_top.set_ylim(0.0, 1.06)
    ax_top.set_xlim(0.0, tmax)
    ax_top.set_ylabel(r"Transverse amplitude $m_\perp$")
    ax_top.legend(frameon=False, loc="lower left", fontsize=8.0, ncol=2)

    ax_bot.axhline(0.0, color="0.6", lw=0.7)
    ax_bot.plot(dp["t"], dp["mx"], color="#23557a", lw=2.0, label=r"$m_x$")
    ax_bot.plot(dp["t"], dp["my"], color="#9c3f6e", ls="--", lw=2.0, label=r"$m_y$")
    ax_bot.set_ylim(-1.05, 1.05)
    ax_bot.set_ylabel("Magnetization per site")
    ax_bot.set_xlabel("Time $t$")
    ax_bot.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=2)

    for ax in (ax_top, ax_bot):
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(rf"$L = 20$ trajectories (pulsed $N = 128$, cont. $N = 224$)  $\cdot$  $\gamma_{{\mathrm{{on}}}} = 0.025$  $\cdot$  window $= {tw:.1f}$",
                 fontsize=10.0)
    out = FIG / "kjma_pulses_off_first_L20.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_singlet_sum_L8()
    make_scar_return_fidelity()
    make_singlet_init_L6()
    make_pulsed_L20()

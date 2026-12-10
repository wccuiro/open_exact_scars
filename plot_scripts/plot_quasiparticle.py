"""Figures of the quasiparticle study (data/quasiparticle/, from `quasiparticle` (Rust) and quasiparticle_analysis.py).

  qp_dispersion.png            ε(k), ΔE(k), sector leakage, v_mag(φ)
  qp_spectral_function.png     A(k, ω) above |⇓⟩, |−⟩^⊗L, φ = 5; pole weight and decay width
  qp_magnon_vs_kick_cones.png  magnon density of S⁺|⇓⟩ against singlet weight after a σᶻ kick on |−⟩^⊗L; W₁, N_mag, Σp
  qp_fronts_and_kjma.png       front velocities against thresholds and φ; no-fit KJMA Γ∞(γ); implied v_eff
Run quasiparticle_analysis.py first."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from quasiparticle_analysis import OMEGA_S, OUT, load_evol, one_magnon_model  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7})
BG_STYLE = {"down": ("C0", r"$|\Downarrow\rangle$"), "minus_x": ("C1", r"$|-\rangle^{\otimes L}$"),
            "phi5": ("C2", r"$\phi=5$")}


def g_phi(phi):
    """Uniform couplings: g(φ) = (a + b)·n̂ + n̂ᵀCn̂ = 1 − 2(cos φ + sin φ)."""
    return 1 - 2 * (np.cos(phi) + np.sin(phi))


def fig_dispersion():
    d = pd.read_csv(OUT / "qp_dispersion.csv")
    sp = pd.read_csv(OUT / "qp_p1_spectrum.csv")
    fr = pd.read_csv(OUT / "qp_fronts.csv")
    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    kk = np.linspace(0, 2 * np.pi, 400)
    l = 16
    for bg, (col, lab) in BG_STYLE.items():
        u = d[(d.variant == "uniform") & (d.L == l) & (d.background == bg)].sort_values("m")
        r = d[(d.variant == "random_c") & (d.L == l) & (d.background == bg)].sort_values("m")
        g = float(u.g_mean.iloc[0])
        ax[0, 0].plot(kk, g * (1 - np.cos(kk)), color=col, lw=1, label=lab + f", $g={g:.3f}$")
        ax[0, 0].plot(u.k, u.eps_num, "o", color=col, ms=4)
        ax[0, 0].plot(r.k, r.eps_num, "x", color=col, ms=5)
        s = sp[(sp.variant == "random_c") & (sp.L == l) & (sp.background == bg)].sort_values("idx")
        ax[0, 0].scatter(np.full(len(s), 2 * np.pi + 0.25), s.eig_num, marker="_", color=col, s=60)
        # ΔE against |ε|
        a = u.k.to_numpy()
        ax[0, 1].plot(a, u.dE_num, "o-", color=col, ms=3, lw=1, label=lab + r" $\Delta E$")
        ax[0, 1].plot(a, np.abs(u.eps_num), "--", color=col, lw=1)
        ax[0, 1].plot(r.k, r.dE_num, "x", color=col, ms=5)
        tot = (u.p1_num + u.p2_num + u.p3_num).to_numpy()
        ok = tot > 1e-14
        ax[1, 0].plot(a[ok], (u.p2_num / tot)[ok], "o-", color=col, ms=3, lw=1, label=lab + r" $P_2$")
        rt = (r.p1_num + r.p2_num + r.p3_num).to_numpy()
        okr = rt > 1e-14
        ax[1, 0].plot(r.k[okr], (r.p2_num / rt)[okr], "x:", color=col, ms=4, lw=0.8)
        ax[1, 0].plot(r.k[okr], (r.p3_num / rt)[okr], "^:", color=col, ms=3, lw=0.8, mfc="none")
    ax[0, 0].set(xlabel="$k$", ylabel=r"$\varepsilon(k)=\langle k|H_I|k\rangle$",
                 title=rf"(a) $\varepsilon(k)$, $L={l}$ (o uniform, x random $c$)" "\n" r"right ticks: eigenvalues of $P_1H_IP_1$, random $c$; $|\Downarrow\rangle\equiv|-\rangle^{\otimes L}$ (uniform)")
    ax[0, 0].axhline(0, color="k", lw=0.5)
    ax[0, 0].legend(loc="upper left")
    ax[0, 1].set(xlabel="$k$", ylabel="energy", title=r"(b) $\Delta E(k)$ (solid) vs $|\varepsilon(k)|$ (dashed); x random $c$")
    ax[0, 1].legend(loc="upper left")
    ax[1, 0].set(xlabel="$k$", ylabel=r"fraction of $\|H_I|k\rangle\|^2$",
                 title=r"(c) leakage: 2-magnon (o/x), 3-magnon (△, random $c$ only)", ylim=(0, 1))
    ax[1, 0].legend(loc="center right")
    # v_mag(φ)
    phis = np.linspace(0, 2 * np.pi, 400)
    ax[1, 1].plot(phis, np.abs(g_phi(phis)), "k-", lw=1, label=r"$v_{\rm mag}=|g(\phi)|=|1-2(\cos\phi+\sin\phi)|$")
    eq = d[(d.L == 16) & d.background.str.startswith("phi")].drop_duplicates(["variant", "background"])
    for v, mk in (("uniform", "o"), ("random_c", "x")):
        e = eq[eq.variant == v]
        ax[1, 1].plot(e.phi, np.abs(e.g_mean), mk, color="0.4", ms=4, label=rf"$|\bar g|$ {v}")
    f = fr[(fr.field == "p") & (fr.theta == 0.02) & (fr.L == 16) & fr.phi.notna()]
    for v, mk, col in (("uniform", "s", "C3"), ("random_c", "D", "C4")):
        e = f[(f.variant == v) & (f.case.str.startswith("phi") | (f.case == "minusx_z"))].sort_values("phi")
        ax[1, 1].plot(e.phi, e.v_plus, mk, color=col, ms=5, mfc="none", label=rf"kick front $v_+$ ($p_j$, $\theta=0.02$), {v}")
        ax[1, 1].plot(e.phi, e.v_minus, mk, color=col, ms=3, label=rf"kick front $v_-$, {v}")
    ax[1, 1].set(xlabel=r"background angle $\phi$ of $(-\cos\phi,-\sin\phi,0)$", ylabel="velocity",
                 title=r"(d) magnon velocity vs $\sigma^z$-kick front ($h=0$, $L=16$)")
    ax[1, 1].axvline(5, color="C2", lw=0.6, ls=":")
    ax[1, 1].legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "qp_dispersion.png", dpi=150)
    plt.close(fig)


def fig_spectral():
    """A(k, ω) from the Chebyshev moments (exact Lorentzian broadening, quasiparticle_analysis.spectral_summary)."""
    disp = pd.read_csv(OUT / "qp_dispersion.csv")
    ss = pd.read_csv(OUT / "qp_spectral_summary.csv")
    l, eta = 16, 0.05
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.5))
    panels = [("uniform", "down", ax[0, 0]), ("uniform", "minus_x", ax[0, 1]), ("uniform", "phi5", ax[1, 0])]
    for n, (v, bg, a) in enumerate(panels):
        img = np.load(OUT / f"qp_A_{v}_{bg}_L{l}_eta{eta}.npy").astype(float)
        ks = 2 * np.pi * np.arange(l) / l
        ks_s = np.where(ks > np.pi, ks - 2 * np.pi, ks)
        order = np.argsort(ks_s)
        win = np.abs(OMEGA_S) <= 9
        im = a.pcolormesh(ks_s[order], OMEGA_S[win], np.log10(np.clip(img[order][:, win].T, 1e-4, None)),
                          shading="nearest", cmap="magma", vmin=-3, vmax=1)
        e = disp[(disp.variant == v) & (disp.L == l) & (disp.background == bg)]
        es = e.assign(ks=np.where(e.k > np.pi, e.k - 2 * np.pi, e.k)).sort_values("ks")
        a.plot(es.ks, es.eps_num, "c.-", lw=0.8, ms=4, label=r"$\varepsilon(k)$")
        a.plot(es.ks, es.eps_num + es.dE_num, "c:", lw=0.8, label=r"$\varepsilon\pm\Delta E$")
        a.plot(es.ks, es.eps_num - es.dE_num, "c:", lw=0.8)
        pk = ss[(ss.variant == v) & (ss.L == l) & (ss.background == bg) & (ss.eta == eta)]
        pk = pk.assign(ks=np.where(pk.k > np.pi, pk.k - 2 * np.pi, pk.k)).sort_values("ks")
        a.plot(pk.ks, pk.omega_peak, "w+", ms=6, label=r"$\omega_{\rm peak}$")
        a.set(xlabel="$k$", ylabel=r"$\omega$", ylim=(-9, 9),
              title=rf"({'abc'[n]}) $\log_{{10}}A(k,\omega)$, {BG_STYLE[bg][1]}, {v}, $L={l}$, $\eta={eta}$")
        a.legend(loc="lower left", fontsize=6)
        fig.colorbar(im, ax=a, fraction=0.04)
    a = ax[1, 1]
    s = ss[(ss.L == l) & (ss.eta == eta) & (ss.m != 0)]
    for bg, (col, lab) in BG_STYLE.items():
        for v, mk in (("uniform", "o"), ("random_c", "x")):
            e = s[(s.variant == v) & (s.background == bg)].sort_values("k")
            a.plot(e.k, e.Z_window, mk + "-", color=col, ms=4, lw=0.8, label=f"{lab} {v}" if v == "uniform" else None)
            if v == "uniform":
                a.plot(e.k, e.Gamma_qp, mk + "--", color=col, ms=3, lw=0.8, mfc="none")
    a.axhline(1, color="k", lw=0.5)
    a.set(xlabel="$k$", yscale="log",
          title=r"(d) weight within $\omega_{\rm peak}\pm$FWHM (solid; 1 = one Lorentzian)" "\n"
                r"and survival rate $\Gamma_{qp}=1/t_{1/e}$ of $|\langle k|e^{-iHt}|k\rangle|$ (dashed), $L=16$")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "qp_spectral_function.png", dpi=150)
    plt.close(fig)


def heat(a, field, times, l, title, bond=False, vline=None, cmap="viridis", vmax=None):
    i0 = l // 2
    pos = np.arange(l) - i0 + (0.5 if bond else 0)
    im = a.pcolormesh(pos, times, field, shading="nearest", cmap=cmap, vmin=0, vmax=vmax)
    a.set(xlabel="site $j-L/2$" + (" (bond centre)" if bond else ""), ylabel="$t$", title=title)
    if vline:
        for v, st, lab in vline:
            a.plot(v * times, times, st, lw=1, label=lab)
            a.plot(-v * times, times, st, lw=1)
        a.set_xlim(pos.min() - 0.5, pos.max() + 0.5)
        a.legend(loc="upper left", fontsize=6)
    return im


def fig_cones():
    l, v = 16, "uniform"
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.5))
    t, f, s = load_evol("down_magnon", v, l)
    im = heat(ax[0, 0], f["n"], t, l, r"(a) $n_j(t)$ after $S^+_{L/2}|\Downarrow\rangle$, uniform, $L=16$",
              vline=[(1.0, "w--", r"$\pm v_{\rm mag}t$, $v_{\rm mag}=|g|=1$")], vmax=0.5)
    fig.colorbar(im, ax=ax[0, 0], fraction=0.04)
    t2, f2, s2 = load_evol("minusx_z", v, l)
    im = heat(ax[0, 1], f2["p"], t2, l, r"(b) $p_j=\langle R_{j,j+1}\rangle$ after $\sigma^z_{L/2}|-\rangle^{\otimes L}$, $h=0$",
              bond=True, vline=[(1.0, "w--", r"$\pm v_{\rm mag}t$")], vmax=0.3, cmap="magma")
    fig.colorbar(im, ax=ax[0, 1], fraction=0.04)
    a = ax[1, 0]
    for case, col, lab in (("down_magnon", "C0", r"$S^+|\Downarrow\rangle$"), ("minusx_z", "C1", r"$\sigma^z|-\rangle^{\otimes L}$"),
                           ("phi5.0000_z", "C2", r"$\sigma^z$ on $\phi=5$")):
        for vv, ls in (("uniform", "-"), ("random_c", ":")):
            tt, ff, sm = load_evol(case, vv, l)
            a.plot(sm.t, sm.W1, ls, color=col, label=f"$W_1$ {lab}" if vv == "uniform" else None)
            a.plot(sm.t, sm.N_mag, ls, color=col, lw=2, alpha=0.4, label=r"$N_{\rm mag}$ " + lab if vv == "uniform" else None)
    a.set(xlabel="$t$", ylabel="", title="(c) one-magnon weight $W_1$ (thin), $N_{\\rm mag}$ (thick)\ndotted: random $c$",
          ylim=(0, 3.2))
    a.legend(fontsize=6, loc="upper right")
    a = ax[1, 1]
    i0 = l // 2
    model = one_magnon_model(v, l, "down", t)
    for case, col, lab, fld in (("down_magnon", "C0", r"$S^+|\Downarrow\rangle$: $n_{L/2}$", "n"),
                                ("minusx_z", "C1", r"$\sigma^z|-\rangle$: $n_{L/2}=d_{L/2}/2$", "n"),
                                ("phi5.0000_z", "C2", r"$\sigma^z$, $\phi=5$: $n_{L/2}$", "n")):
        tt, ff, sm = load_evol(case, v, l)
        a.plot(tt, ff[fld][:, i0], color=col, label=lab)
        a.plot(sm.t, sm.sum_p / 4, "--", color=col, lw=0.8, label=r"$\sum_j p_j/4$" if case == "down_magnon" else None)
    a.plot(t, model[:, i0], "k:", lw=1, label=r"one-magnon model $|\psi_{L/2}|^2$")
    a.set(xlabel="$t$", ylabel="", ylim=(0, 1.05),
          title="(d) kicked-site core; $\\Sigma_j p_j/4$ dashed\n"
                "uniform: blue = orange exactly ($C_3$ about (1,1,1))")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "qp_magnon_vs_kick_cones.png", dpi=150)
    plt.close(fig)


def fig_fronts_kjma():
    fr = pd.read_csv(OUT / "qp_fronts.csv")
    kj = pd.read_csv(OUT / "qp_kjma.csv")
    vel = pd.read_csv(OUT / "qp_reference_velocities.csv", index_col=0)["v"]
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.5))
    a = ax[0, 0]
    for (case, fld), col, lab in ((("down_magnon", "n"), "C0", r"magnon $n_j$"), (("down_magnon", "n_1mag"), "k", "1-magnon model"),
                                  (("minusx_z", "p"), "C1", r"$\sigma^z$ kick $p_j$"), (("minusx_z", "n"), "C3", r"$\sigma^z$ kick $d_j/2$"),
                                  (("minusx_dep", "p"), "C4", r"dep. kick $p_j$")):
        for l, mk in ((12, "s"), (14, "^"), (16, "o")):
            e = fr[(fr.case == case) & (fr.field == fld) & (fr.L == l) & (fr.variant == "uniform")].sort_values("theta")
            vv = e[["v_plus", "v_minus"]].mean(axis=1)
            a.plot(e.theta, vv, mk + "-", color=col, ms=4, lw=0.8, label=f"{lab}" if l == 16 else None)
    a.axhline(1.0, color="k", ls="--", lw=0.8, label=r"$v_{\rm mag}=1$")
    a.set(xscale="log", xlabel=r"threshold $\theta$", ylabel=r"front velocity $(v_++v_-)/2$",
          title=r"(a) fronts, uniform, $h=0$ (□ $L=12$, △ 14, ○ 16)" "\n"
                r"magnon $n_j$ = $\sigma^z$ kick $d_j/2$ exactly (C3 symmetry)")
    a.legend(fontsize=6)
    a = ax[0, 1]
    phis = np.linspace(0, 2 * np.pi, 400)
    a.plot(phis, np.abs(g_phi(phis)), "k-", lw=1, label=r"$v_{\rm mag}(\phi)=|g(\phi)|$")
    for th, col in ((0.01, "C0"), (0.02, "C1"), (0.05, "C2"), (0.1, "C3")):
        e = fr[(fr.field == "p") & (fr.theta == th) & (fr.L == 16) & (fr.variant == "uniform")
               & (fr.case.str.startswith("phi") | (fr.case == "minusx_z"))].sort_values("phi")
        a.plot(e.phi, e[["v_plus", "v_minus"]].mean(axis=1), "o-", color=col, ms=4, lw=0.8, label=rf"kick $p_j$, $\theta={th}$")
    a.set(xlabel=r"$\phi$", ylabel="velocity", title=r"(b) $h=0$ kick front vs background angle, $L=16$, uniform")
    a.legend(fontsize=6)
    a = ax[1, 0]
    for ds, col in (("sigma_z", "C0"), ("dep (gamma_dep)", "C1"), ("xyz exact Lindblad", "C2"), ("xyz Floquet KJMA sweep", "C3")):
        e = kj[kj.dataset == ds].sort_values("gamma")
        a.errorbar(e.gamma, e.Gamma_inf, yerr=e.sigma, fmt="o", color=col, ms=3, label=ds)
        g = np.logspace(np.log10(e.gamma.min()), np.log10(e.gamma.max()), 100)
        a0, c0 = float(e.a.iloc[0]), float(e.c.iloc[0])
        for name, ls in (("v_mag", "-"), ("v_kick_h0", "--"), ("v_kick_h1_tk0", ":")):
            vv = float(vel[name])
            a.plot(g, (a0 * g + np.sqrt((a0 * g) ** 2 + 4 * c0 * vv * g)) / 2, ls, color=col, lw=0.8)
    a.set(xscale="log", yscale="log", xlabel=r"$\gamma$ (channel's own convention)", ylabel=r"$\Gamma_\infty$",
          title="(c) no-fit KJMA: — $v_{\\rm mag}$, -- $v_{\\rm kick}(h=0)$, ··· $v_{\\rm kick}(h=1)$")
    a.legend(fontsize=6)
    a = ax[1, 1]
    for ds, col in (("sigma_z", "C0"), ("dep (gamma_dep)", "C1"), ("xyz exact Lindblad", "C2"), ("xyz Floquet KJMA sweep", "C3")):
        e = kj[kj.dataset == ds].sort_values("gamma")
        e = e[(e.v_eff > 0) & (e.gamma <= 0.5)]
        a.plot(e.gamma, e.v_eff, "o-", color=col, ms=3, lw=0.8, label=ds)
    for name, ls in (("v_mag", "-"), ("v_kick_h0", "--"), ("v_kick_h1_tk0", ":"), ("v_mag_phi_avg", "-.")):
        a.axhline(float(vel[name]), color="k", ls=ls, lw=0.8, label=f"{name} = {float(vel[name]):.2f}")
    a.set(xscale="log", yscale="log", xlabel=r"$\gamma$", ylabel=r"$v_{\rm eff}=\Gamma_\infty(\Gamma_\infty-a\gamma)/(c\gamma)$",
          title=r"(d) velocity implied by the measured $\Gamma_\infty$")
    a.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "qp_fronts_and_kjma.png", dpi=150)
    plt.close(fig)


def main():
    fig_dispersion()
    fig_spectral()
    fig_cones()
    fig_fronts_kjma()
    print("figures in", OUT)


if __name__ == "__main__":
    main()

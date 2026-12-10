"""Analysis of the one-magnon (quasiparticle) runs of `quasiparticle` (Rust) in data/quasiparticle/.

H_I alone (h = 0, D = 0), variants uniform and random_c (seed 1). Writes, in data/quasiparticle/:
  qp_dispersion_summary.csv  per (variant, L, background): g, v_mag, max errors analytic vs numeric, ΔE/|ε|, leakage
  qp_spectral_summary.csv    per (variant, L, background, k, η): ω_peak, ε, FWHM, weight near the peak, survival decay
                             (A from the Chebyshev moments: exact Lorentzian broadening; qp_A_*.npy = A on OMEGA_S)
  qp_ed_check.csv            Chebyshev, exhausted and 200-step Lanczos A(k, ω) against dense ED (L = 10, 12; --ed)
  qp_fronts.csv              front velocities v± of n_j, p_j, d_j (and the one-magnon model) per case, L, threshold
  qp_cores.csv               core and total singlet weight at t = 4, W1, N_mag
  qp_kjma.csv                no-fit KJMA Γ∞(γ) = [aγ + √(a²γ² + 4cvγ)]/2 against the measured Γ∞, implied v_eff
Run after data/bashes/quasiparticle/run_laptop.sh (`quasiparticle dispersion|terms|spectral|cheb|evolve`)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import jv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "quasiparticle"
WSL_USED = Path(r"\\wsl.localhost\Ubuntu\home\wccuirom\repos\open_exact_scars\data\used_data")
THETAS = (0.01, 0.02, 0.05, 0.1)
ETAS = (0.05, 0.1)
OMEGA = np.arange(-14.0, 14.0 + 1e-9, 0.0025)
OMEGA_S = np.arange(-14.0, 14.0 + 1e-9, 0.005)  # A(k, ω) from the Chebyshev moments
T_SURV = np.arange(0.0, 10.0 + 1e-9, 0.01)
SIZES_EVOL = (12, 14, 16)
VARIANTS = ("uniform", "random_c")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from speed_limit_ed import crossing_times  # noqa: E402


# ------------------------------------------------------------------------------------------------ helpers


def spectral(theta: np.ndarray, w: np.ndarray, omega: np.ndarray, eta: float) -> np.ndarray:
    """A(ω) = Σ_i w_i (η/π) / ((ω − θ_i)² + η²)."""
    return (w[None, :] * eta / np.pi / ((omega[:, None] - theta[None, :]) ** 2 + eta**2)).sum(axis=1)


def survival(theta: np.ndarray, w: np.ndarray, t: np.ndarray) -> np.ndarray:
    """|⟨k|e^{−iHt}|k⟩|."""
    return np.abs((w[None, :] * np.exp(-1j * t[:, None] * theta[None, :])).sum(axis=1))


def peak_and_fwhm(omega: np.ndarray, a: np.ndarray) -> tuple[float, float, float]:
    """(ω of the maximum, FWHM of the peak containing it, A_max)."""
    i = int(np.argmax(a))
    half = a[i] / 2
    lo = i
    while lo > 0 and a[lo] > half:
        lo -= 1
    hi = i
    while hi < len(a) - 1 and a[hi] > half:
        hi += 1
    # linear interpolation of the half-maximum crossings
    wl = omega[lo] + (half - a[lo]) * (omega[lo + 1] - omega[lo]) / (a[lo + 1] - a[lo]) if lo < i else omega[lo]
    wh = omega[hi - 1] + (half - a[hi - 1]) * (omega[hi] - omega[hi - 1]) / (a[hi] - a[hi - 1]) if hi > i else omega[hi]
    return float(omega[i]), float(wh - wl), float(a[i])


def first_below(t: np.ndarray, f: np.ndarray, level: float) -> float:
    idx = np.nonzero(f < level)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1]))


def front_fit(field: np.ndarray, times: np.ndarray, pos: np.ndarray, theta: float, rmin: float, rmax: float) -> dict:
    """v± from crossing times t_θ(r) = t0 + |r|/v, columns at signed positions `pos`, rmin ≤ |r| ≤ rmax."""
    tc = crossing_times(field, times, theta)
    out = {}
    for sgn, nm in ((1, "+"), (-1, "-")):
        sel = (np.sign(pos) == sgn) & (np.abs(pos) >= rmin - 1e-9) & (np.abs(pos) <= rmax + 1e-9)
        r, t = np.abs(pos[sel]), tc[sel]
        ok = ~np.isnan(t)
        if ok.sum() < 3:
            out[nm] = (np.nan, int(ok.sum()))
            continue
        slope = np.polyfit(r[ok], t[ok], 1)[0]
        out[nm] = (1 / slope if slope > 0 else np.nan, int(ok.sum()))
    return out


class Frame:
    """Python copy of quasiparticle::Frame (for the dense check)."""

    def __init__(self, n):
        n = np.asarray(n, float)
        n = n / np.linalg.norm(n)
        self.n = n
        zp = np.array([-n[2] * n[0], -n[2] * n[1], 1 - n[2] ** 2])
        ex = zp / np.linalg.norm(zp) if np.linalg.norm(zp) > 1e-8 else np.array([1.0, 0, 0])
        th, ph = np.arccos(np.clip(n[2], -1, 1)), np.arctan2(n[1], n[0])
        down = np.array([np.cos(th / 2), np.exp(1j * ph) * np.sin(th / 2)])
        m = np.array([[ex[2], ex[0] - 1j * ex[1]], [ex[0] + 1j * ex[1], -ex[2]]])
        self.u = np.column_stack([m @ down, down])

    @staticmethod
    def background(name: str) -> "Frame":
        if name == "down":
            return Frame([0, 0, -1])
        if name == "minus_x":
            return Frame([-1, 0, 0])
        phi = float(name[3:])
        return Frame([-np.cos(phi), -np.sin(phi), 0])

    def plane_wave(self, l: int, m: int) -> np.ndarray:
        """|k⟩ in the computational basis (bit j of the index = site j, 0 = ↑)."""
        v = np.zeros(2**l, complex)
        full = 2**l - 1
        for j in range(l):
            v[full & ~(1 << j)] = np.exp(2j * np.pi * m * j / l) / np.sqrt(l)
        psi = v.reshape([2] * l)  # axis a ↔ bit l − 1 − a
        for j in range(l):
            psi = np.moveaxis(np.tensordot(self.u, psi, axes=([1], [l - 1 - j])), 0, l - 1 - j)
        return psi.reshape(-1)


def dense_h(path: Path, l: int) -> np.ndarray:
    """H from the (string, coef) list; string char j = site j; bit j of the index = site j, 0 = ↑."""
    df = pd.read_csv(path)
    dim = 2**l
    s = np.arange(dim)
    h = np.zeros((dim, dim), complex)
    for string, coef in zip(df.string, df.coef):
        x = z = ny = 0
        for j, ch in enumerate(string):
            if ch in "XY":
                x |= 1 << j
            if ch in "ZY":
                z |= 1 << j
            ny += ch == "Y"
        # P|s⟩ = i^{n_y} (−1)^{|z & s|} |s ^ x⟩   (Y = iXZ)
        sign = (-1.0) ** np.array([bin(v).count("1") for v in (s & z)])
        h[s ^ x, s] += coef * (1j**ny) * sign
    return h


# ------------------------------------------------------------------------------------------------ Part 1


def dispersion_summary() -> pd.DataFrame:
    d = pd.read_csv(OUT / "qp_dispersion.csv")
    sp = pd.read_csv(OUT / "qp_p1_spectrum.csv")
    bonds = pd.read_csv(OUT / "qp_bond_amps.csv")
    rows = []
    for (v, l, bg), g in d.groupby(["variant", "L", "background"], sort=False):
        g = g.sort_values("m")
        k, e = g.k.to_numpy(), g.eps_num.to_numpy()
        # v_g by the periodic central difference (exact derivative of the analytic form at k: ḡ sin k)
        vg_fd = (np.roll(e, -1) - np.roll(e, 1)) / (2 * 2 * np.pi / l)
        nz = g.m != 0
        h2 = (g.p1_num + g.p2_num + g.p3_num)[nz]
        s = sp[(sp.variant == v) & (sp.L == l) & (sp.background == bg)]
        gm = float(g.g_mean.iloc[0])
        gj = bonds[(bonds.variant == v) & (bonds.L == l) & (bonds.background == bg)].g.to_numpy()
        rows.append(dict(
            variant=v, L=l, background=bg, phi=g.phi.iloc[0], g_mean=gm, v_mag=abs(gm),
            g_min=float(gj.min()), g_max=float(gj.max()),
            g_hmean=float(len(gj) / np.sum(1 / gj)) if np.all(gj != 0) else np.nan,
            v_mag_fd=np.max(np.abs(vg_fd)),
            err_eps=np.max(np.abs(g.eps_num - g.eps_an)), err_dE=np.max(np.abs(g.dE_num - g.dE_an)),
            err_p2=np.max(np.abs(g.p2_num - g.p2_an)), err_p3=np.max(np.abs(g.p3_num - g.p3_an)),
            err_P1HP1=float(s.max_dev_matrix.max()), err_P1_eigs=float(np.max(np.abs(s.eig_num - s.eig_an))),
            P1_band_min=float(s.eig_num.min()), P1_band_max=float(s.eig_num.max()),
            dE_over_eps_kpi=float((g.dE_num / g.eps_num.abs()).iloc[np.argmin(np.abs(k - np.pi))]),
            dE_over_eps_min=float((g.dE_num / g.eps_num.abs())[nz].min()),
            leak2_frac_max=float((g.p2_num[nz] / h2).max()), leak3_frac_max=float((g.p3_num[nz] / h2).max()),
            leak_frac_kpi=float(((g.p2_num + g.p3_num) / (g.p1_num + g.p2_num + g.p3_num)).iloc[np.argmin(np.abs(k - np.pi))]),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qp_dispersion_summary.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------------ Part 2: A(k, ω)


def load_poles(l: int, tag: str = "") -> pd.DataFrame:
    return pd.read_csv(OUT / f"qp_poles_L{l}{tag}.csv")


def load_cheb(l: int) -> dict:
    """{(variant, background): (a, b, μ[k index, n])} from qp_cheb_L<L>.csv."""
    df = pd.read_csv(OUT / f"qp_cheb_L{l}.csv")
    out = {}
    for (v, bg), g in df.groupby(["variant", "background"]):
        n_mom = int(g.n.max()) + 1
        mu = g.sort_values(["m", "n"]).mu.to_numpy().reshape(-1, n_mom)
        out[(v, bg)] = (float(g.a.iloc[0]), float(g.b.iloc[0]), mu)
    return out


def cheb_green(mu: np.ndarray, a: float, b: float, omega: np.ndarray, eta: float) -> np.ndarray:
    """G(ω + iη) for every row of μ (k) and every ω: (2/(a s)) [μ₀/2 + Σ μ_n wⁿ], s = √(z̃² − 1), |w| < 1."""
    zt = (omega + 1j * eta - b) / a
    s = np.sqrt(zt * zt - 1)
    w = zt - s
    flip = np.abs(w) > 1
    s[flip] = -s[flip]
    w = zt - s
    acc = np.zeros((mu.shape[0], len(omega)), complex)
    for n in range(mu.shape[1] - 1, 0, -1):
        acc = acc * w[None, :] + mu[:, n][:, None]
    acc = acc * w[None, :] + mu[:, 0][:, None] / 2
    return 2 * acc / (a * s[None, :])


def cheb_survival(mu: np.ndarray, a: float, b: float, t: np.ndarray) -> np.ndarray:
    """|⟨k|e^{−iHt}|k⟩| = |Σ_n (2 − δ_n0)(−i)ⁿ J_n(a t) μ_n| (the phase e^{−ibt} drops out)."""
    n = np.arange(mu.shape[1])
    jn = jv(n[None, :], a * t[:, None])  # t × n
    coef = (2.0 - (n == 0)) * (-1j) ** n
    return np.abs((jn * coef[None, :]) @ mu.T).T  # k × t


def spectral_summary() -> pd.DataFrame:
    """A(k, ω) from the Chebyshev moments (exact Lorentzian broadening): peak, FWHM, weight near the peak, survival."""
    disp = pd.read_csv(OUT / "qp_dispersion.csv")
    rows = []
    for l in (12, 14, 16):
        f = OUT / f"qp_cheb_L{l}.csv"
        if not f.exists():
            continue
        for (v, bg), (a, b, mu) in load_cheb(l).items():
            surv = cheb_survival(mu, a, b, T_SURV)
            for eta in ETAS:
                amat = -cheb_green(mu, a, b, OMEGA_S, eta).imag / np.pi
                np.save(OUT / f"qp_A_{v}_{bg}_L{l}_eta{eta}.npy", amat.astype(np.float32))
                for m in range(mu.shape[0]):
                    k = 2 * np.pi * m / l
                    d = disp[(disp.variant == v) & (disp.L == l) & (disp.background == bg) & (disp.m == m)]
                    eps = float(d.eps_num.iloc[0]) if len(d) else np.nan
                    de = float(d.dE_num.iloc[0]) if len(d) else np.nan
                    av = amat[m]
                    wp, fwhm, amax = peak_and_fwhm(OMEGA_S, av)
                    win = np.abs(OMEGA_S - wp) <= fwhm  # ± one FWHM: 70 % of a Lorentzian
                    z_win = float(np.trapezoid(av[win], OMEGA_S[win])) / (2 / np.pi * np.arctan(2))
                    t_e = first_below(T_SURV, surv[m], 1 / np.e)
                    rows.append(dict(
                        variant=v, L=l, background=bg, m=m, k=k, eta=eta, n_moments=mu.shape[1],
                        eps=eps, dE=de, mean_cheb=float(np.trapezoid(OMEGA_S * av, OMEGA_S)),
                        weight_in_grid=float(np.trapezoid(av, OMEGA_S)),
                        omega_peak=wp, fwhm=fwhm, gamma_intr=max(fwhm - 2 * eta, 0.0), A_max=amax,
                        Z_lorentz=np.pi * amax * fwhm / 2, Z_window=z_win,
                        t_surv=t_e, Gamma_qp=1 / t_e if t_e and t_e > 0 else np.nan,
                        t_gauss=np.sqrt(2) / de if de > 0 else np.inf,
                        surv_late=float(surv[m][T_SURV >= 6].mean()),
                    ))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qp_spectral_summary.csv", index=False)
    return out


def ed_check() -> pd.DataFrame:
    """A(k, ω) at L = 10, 12 against dense ED: Chebyshev (truncation ≤ 1e-13), exhausted Lanczos (L = 10) and the
    200-step Lanczos (L = 12), on ω ∈ [−14, 14] (step 0.01) for η = 0.05, 0.1."""
    om = np.arange(-14.0, 14.0 + 1e-9, 0.01)
    rows = []
    for l in (10, 12):
        cheb = load_cheb(l) if (OUT / f"qp_cheb_L{l}.csv").exists() else {}
        poles = {tag: load_poles(l, tag) for tag in ("", "_exhaust") if (OUT / f"qp_poles_L{l}{tag}.csv").exists()}
        for v in VARIANTS:
            f = OUT / f"qp_terms_{v}_L{l}.csv"
            if not f.exists():
                continue
            h = dense_h(f, l)
            e, vec = np.linalg.eigh(h)
            print(f"ED L={l} {v}: E in [{e[0]:.3f}, {e[-1]:.3f}]", flush=True)
            for bg in ("down", "minus_x", "phi5"):
                fr = Frame.background(bg)
                ovs = [np.abs(vec.conj().T @ fr.plane_wave(l, m)) ** 2 for m in range(l)]
                for eta in ETAS:
                    a_ed = np.array([spectral(e, ov, om, eta) for ov in ovs])
                    if (v, bg) in cheb:
                        a, b, mu = cheb[(v, bg)]
                        a_c = -cheb_green(mu, a, b, om, eta).imag / np.pi
                        for m in range(l):
                            rows.append(dict(L=l, variant=v, background=bg, m=m, eta=eta, method="chebyshev",
                                             steps=mu.shape[1], max_abs_dev=float(np.abs(a_c[m] - a_ed[m]).max()),
                                             A_max=float(a_ed[m].max())))
                    for tag, p in poles.items():
                        pp = p[(p.variant == v) & (p.background == bg)]
                        for m, g in pp.groupby("m"):
                            a_l = spectral(g.theta.to_numpy(), g.weight.to_numpy(), om, eta)
                            rows.append(dict(L=l, variant=v, background=bg, m=m, eta=eta,
                                             method="lanczos_exhausted" if tag else "lanczos_200",
                                             steps=int(g.steps.iloc[0]), max_abs_dev=float(np.abs(a_l - a_ed[m]).max()),
                                             A_max=float(a_ed[m].max())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qp_ed_check.csv", index=False)
    return out


# ------------------------------------------------------------------------------------------------ Parts 2–4: fronts


def load_evol(case: str, v: str, l: int) -> tuple[np.ndarray, dict, pd.DataFrame]:
    """times, fields (time × site arrays: n, sx, sy, sz, p) and the summary."""
    if case == "minusx_dep":  # depolarizing kick: (x + y + z)/3, linear in ρ
        parts = [load_evol(f"minusx_{a}", v, l) for a in "xyz"]
        f = {key: sum(pp[1][key] for pp in parts) / 3 for key in parts[0][1]}
        s = sum(pp[2] for pp in parts) / 3
        return parts[0][0], f, s
    df = pd.read_csv(OUT / f"qp_evol_{case}_{v}_L{l}.csv")
    times = np.sort(df.t.unique())
    f = {c: df.pivot(index="t", columns="j", values=c).to_numpy() for c in ("n", "sx", "sy", "sz", "p")}
    s = pd.read_csv(OUT / f"qp_evol_{case}_{v}_L{l}_summary.csv")
    return times, f, s


def one_magnon_model(v: str, l: int, bg: str, times: np.ndarray) -> np.ndarray:
    """|ψ_j(t)|² of e^{−iP₁HP₁t}|L/2⟩ (P₁HP₁ from the bond amplitudes g_j)."""
    b = pd.read_csv(OUT / "qp_bond_amps.csv")
    b = b[(b.variant == v) & (b.L == l)]
    if bg in set(b.background):
        g = b[b.background == bg].sort_values("j").g.to_numpy()
    else:  # φ written with full precision in the file: nearest equatorial background
        bb = b[b.background.str.startswith("phi")].copy()
        phi = float(bg[3:])
        bb["d"] = np.abs(bb.phi - phi)
        g = bb[bb.d == bb.d.min()].sort_values("j").g.to_numpy()
    h = np.zeros((l, l))
    for j in range(l):
        k = (j + 1) % l
        h[j, j] += g[j] / 2
        h[k, k] += g[j] / 2
        h[j, k] -= g[j] / 2
        h[k, j] -= g[j] / 2
    ev, vec = np.linalg.eigh(h)
    psi0 = np.zeros(l)
    psi0[l // 2] = 1
    c = vec.T @ psi0
    amp = (vec[None, :, :] * (np.exp(-1j * np.outer(times, ev)) * c[None, :])[:, None, :]).sum(axis=2)
    return np.abs(amp) ** 2


CASES = ["down_magnon", "minusx_z", "minusx_y", "minusx_dep"] + [f"phi{q * np.pi / 4:.4f}_z" for q in range(1, 8)] + ["phi5.0000_z", "n111_z", "nm111_z"]
CASE_BG = {"down_magnon": "down", "minusx_z": "minus_x", "minusx_y": "minus_x", "minusx_dep": "minus_x",
           "n111_z": "n111", "nm111_z": "nm111"}


def case_phi(case: str) -> float:
    if case.startswith("phi"):
        return float(case[3:].split("_")[0])
    return 0.0 if case.startswith("minusx") else np.nan  # down, n111, nm111: not equatorial


def fronts() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cores = [], []
    for case in CASES:
        for v in VARIANTS:
            for l in SIZES_EVOL:
                try:
                    times, f, s = load_evol(case, v, l)
                except FileNotFoundError:
                    continue
                i0 = l // 2
                r_site = (np.arange(l) - i0 + l // 2) % l - l // 2
                r_bond = ((np.arange(l) - i0 + l // 2) % l - l // 2) + 0.5
                r_bond[r_bond == l // 2 + 0.5] -= l
                # damage d_j = 2 n_j (= 1 + ⟨σˣ⟩ on |−⟩); n of the frame for every case
                fields = {"n": (f["n"], r_site, 1.0), "p": (f["p"], r_bond, 1.5)}
                bg = CASE_BG.get(case, case.split("_")[0])
                model = one_magnon_model(v, l, bg if bg != "minus_x" else "minus_x", times)
                # the one-magnon part carries weight W1(0) (2/3 for the depolarizing kick and for σᶻ on n̂ ∥ ±(1,1,1));
                # the background component adds nothing to n_j (n_j conserves the magnon number of the frame)
                model = model * float(s.W1.iloc[0])
                fields["n_1mag"] = (model, r_site, 1.0)
                for name, (fld, pos, rmin) in fields.items():
                    for th in THETAS:
                        fr = front_fit(fld, times, pos, th, rmin, l / 2 - 1)
                        # outer fit r ≥ 4: t_θ(r) of the leaking backgrounds is convex (a burst at r ≤ 3 from the
                        # pair-creation terms, then slower), so the full-range fit grows as L shrinks
                        fo = front_fit(fld, times, pos, th, 4.0, l / 2 - 1)
                        rows.append(dict(case=case, phi=case_phi(case), variant=v, L=l, field=name, theta=th,
                                         v_plus=fr["+"][0], v_minus=fr["-"][0], n_plus=fr["+"][1], n_minus=fr["-"][1],
                                         v_plus_outer=fo["+"][0], v_minus_outer=fo["-"][0]))
                late = times >= 3.0
                kick_bonds = np.abs(r_bond) == 0.5
                cores.append(dict(
                    case=case, phi=case_phi(case), variant=v, L=l, energy=float(s.energy.iloc[0]),
                    sum_p_0=float(s.sum_p.iloc[0]), sum_p_end=float(s.sum_p.iloc[-1]),
                    core_p_late=float(f["p"][late][:, kick_bonds].mean()), core_n_late=float(f["n"][late][:, r_site == 0].mean()),
                    core_n_1mag_late=float(model[late][:, r_site == 0].mean()),
                    W1_end=float(s.W1.iloc[-1]), t_W1_half=first_below(s.t.to_numpy(), s.W1.to_numpy() / s.W1.iloc[0], 0.5),
                    N_mag_end=float(s.N_mag.iloc[-1]), N_mag_0=float(s.N_mag.iloc[0]),
                    norm_dev=float(np.abs(s.norm - 1).max()), energy_dev=float(np.abs(s.energy - s.energy.iloc[0]).max()),
                ))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qp_fronts.csv", index=False)
    co = pd.DataFrame(cores)
    co.to_csv(OUT / "qp_cores.csv", index=False)
    return out, co


# ------------------------------------------------------------------------------------------------ Part 5: KJMA


def kjma_gamma(gamma, a, c, v):
    gamma = np.asarray(gamma, float)
    return (a * gamma + np.sqrt((a * gamma) ** 2 + 4 * c * v * gamma)) / 2


def v_implied(gamma, gam_inf, a, c):
    return gam_inf * (gam_inf - a * gamma) / (c * gamma)


def kjma_datasets() -> list[tuple[str, pd.DataFrame, float, float]]:
    """(label, frame with gamma, Gamma_inf, sigma; γ in the channel's own convention), a, c."""
    out = []
    s = pd.read_csv(WSL_USED / "states_inverse_L.csv")
    s = s[s.state == "minus-x"][["gamma", "Gamma_inf", "sigma_Gamma_inf"]].rename(columns={"sigma_Gamma_inf": "sigma"})
    out.append(("sigma_z", s, 2.0, 1.0))
    c = pd.read_csv(WSL_USED / "channels_inverse_L.csv")
    c = c[(c.state == "minus-x") & (c.channel == "dep")][["gamma", "Gamma_inf", "sigma_Gamma_inf"]]
    out.append(("dep (gamma_dep)", c.rename(columns={"sigma_Gamma_inf": "sigma"}), 2.0, 1.0))
    f = pd.read_csv(ROOT / "data" / "floquet_dep" / "floquet_dep_inverse_L.csv")
    f = f[f.state == "minus-x"].drop_duplicates("gamma")[["gamma", "Gamma_inf_exact", "sigma_Gamma_inf_exact"]]
    out.append(("xyz exact Lindblad", f.rename(columns={"Gamma_inf_exact": "Gamma_inf", "sigma_Gamma_inf_exact": "sigma"}), 4.0, 2.0))
    k = pd.read_csv(ROOT / "data" / "kjma_sweep" / "kjma_plan_r0.125" / "kjma_inverse_L.csv")
    k = k[k.L_min == 12][["gamma", "Gamma_e_inf", "Gamma_e_inf_err"]]
    out.append(("xyz Floquet KJMA sweep", k.rename(columns={"Gamma_e_inf": "Gamma_inf", "Gamma_e_inf_err": "sigma"}), 4.0, 2.0))
    return out


def kjma(vel: dict) -> pd.DataFrame:
    rows = []
    for label, d, a, c in kjma_datasets():
        for _, r in d.iterrows():
            g = float(r.gamma)
            row = dict(dataset=label, a=a, c=c, gamma=g, Gamma_inf=float(r.Gamma_inf), sigma=float(r.sigma),
                       v_eff=float(v_implied(g, r.Gamma_inf, a, c)), Gamma_free=a * g)
            for name, vv in vel.items():
                row[f"pred_{name}"] = float(kjma_gamma(g, a, c, vv))
                row[f"ratio_{name}"] = float(r.Gamma_inf / kjma_gamma(g, a, c, vv))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "qp_kjma.csv", index=False)
    return out


def reference_velocities(fr: pd.DataFrame) -> dict:
    """v used in the KJMA comparison (uniform variant): v_mag (|g| above |−⟩ at h = 0), the h = 0 kick front (p, θ = 0.02,
    L = 16, mean of ±), the h = 1 kick fronts of data/speed_limit (t_kick = 0 and 5), the mean of |g(φ)| over one
    precession period, and the mean h = 0 front over the φ grid."""
    vs = pd.read_csv(ROOT / "data" / "speed_limit" / "velocities_summary.csv").set_index("variant")
    sel = fr[(fr.variant == "uniform") & (fr.L == 16) & (fr.field == "p") & (fr.theta == 0.02)]
    v0 = sel[sel.case == "minusx_z"][["v_plus", "v_minus"]].to_numpy().mean()
    phis = np.linspace(0, 2 * np.pi, 4001)[:-1]
    gabs = np.abs(1 - 2 * (np.cos(phis) + np.sin(phis))).mean()
    grid = sel[sel.case.str.startswith("phi") & (sel.case != "phi5.0000_z")]  # φ = π/4 … 7π/4
    vphi = grid[["v_plus", "v_minus"]].to_numpy().mean()
    vphi = (vphi * 7 + v0) / 8 if np.isfinite(vphi) else np.nan  # with φ = 0 (minusx_z): the grid 0, π/4, …, 7π/4
    return dict(
        v_mag=1.0,
        v_kick_h0=float(v0),
        v_kick_h1_tk0=float(vs.loc["uniform", ["v_kick_tk0_plus", "v_kick_tk0_minus"]].mean()),
        v_kick_h1_tk5=float(vs.loc["uniform", ["v_kick_tk5_plus", "v_kick_tk5_minus"]].mean()),
        v_mag_phi_avg=float(gabs),
        v_kick_h0_phi_avg=float(vphi),
    )


def main():
    ds = dispersion_summary()
    print(ds[ds.background.isin(["down", "minus_x", "phi5", "n111", "nm111"])].to_string(index=False), flush=True)
    ss = spectral_summary()
    print(ss[(ss.eta == 0.05) & (ss.L == 16) & (ss.variant == "uniform")].to_string(index=False), flush=True)
    fr, co = fronts()
    print(co.to_string(index=False), flush=True)
    vel = reference_velocities(fr)
    print(vel, flush=True)
    pd.Series(vel).to_csv(OUT / "qp_reference_velocities.csv", header=["v"])
    kj = kjma(vel)
    print(kj.to_string(index=False), flush=True)
    if "--ed" in sys.argv:
        ec = ed_check()
        print(ec.groupby(["L", "variant", "method", "eta"]).agg(dev=("max_abs_dev", "max"), steps=("steps", "max")).to_string(), flush=True)


if __name__ == "__main__":
    main()

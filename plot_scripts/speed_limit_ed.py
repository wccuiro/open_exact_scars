"""Exact diagonalization of H = H_I + h S^z_tot + H_DM (four variants of `speed_limit`): commutator light cones and
quantum speed limits. Reads data/speed_limit/terms_<v>_L<L>.csv and states_<v>_L<L>.csv (`speed_limit export-terms`).

Commutators (i0 = L/2, B = sigma^beta_j, r = j - i0 on the ring in -L/2 ... L/2 - 1):
  C_ab(r, t) = ||[A(t), B]||_F / (2 * 2^{L/2}),  A(t) = U^dag sigma^a_{i0} U,  N_ab(r, t) = ||[A(t), B]||_op.
  With A = sum_P a_P P (sum |a_P|^2 = 1), C_ab^2 = sum over the strings whose factor on j anticommutes with sigma^b of
  |a_P|^2 = the site weights w_j(mu) of A, from the 2 x 2 blocks of A on site j (no products with B needed).
  ||[A, B]||_op = ||A - B A B||_op (B unitary, [A, B] = (A - BAB) B); A - BAB is Hermitian with a spectrum symmetric about
  0, so its norm is its largest eigenvalue (Lanczos at L = 10, full eigvalsh below; checked against the SVD of [A, B]).
  C <= N/2 always (normalized Frobenius <= operator norm); thresholds act on C and on N/2.
QSL: E, dE, E0, Emax from the spectrum; F(t) = |sum_n p_n exp(-i E_n t)|^2, Bures angle L(t) = arccos sqrt F;
  Mandelstam-Tamm tau_MT(L) = L / dE; Margolus-Levitin for any angle tau_ML(L) = alpha(L) / (E - E0) with
  alpha(L) = min_{phi in [2L, pi]} (phi/2)(1 - sqrt(1 - sin^2 L / sin^2(phi/2))) (the two-level minimum), its dual with
  Emax - E. Asserted: every bound <= t at every t.

Outputs in data/speed_limit/: ed_commutator_<v>_L<L>.csv, ed_velocities.csv, ed_vdle.csv, ed_qsl_summary.csv,
ed_qsl_traces_<v>_L<L>.csv, ed_crosschecks.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sla

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "speed_limit"
VARIANTS = ["uniform", "random_c", "uniform_dm", "random_c_dm"]
STATES = ["scar", "kicked_scar_t0", "kicked_scar_t5", "neel_x", "neel_z", "bulk", "tower_ghz"]
AX = "xyz"
THETAS = [0.01, 0.05, 0.1, 0.2]


def parse(s: str) -> tuple[int, int]:
    x = z = 0
    for j, ch in enumerate(s):
        if ch in "XY":
            x |= 1 << j
        if ch in "ZY":
            z |= 1 << j
    return x, z


def popcount_arr(a: np.ndarray) -> np.ndarray:
    c = np.zeros_like(a)
    while np.any(a):
        c += a & 1
        a = a >> 1
    return c


def pauli_action(x: int, z: int, l: int):
    """P|s> = phase[s] |s ^ x> for P = i^{|x z|} X^x Z^z."""
    s = np.arange(2**l)
    phase = (1j ** (bin(x & z).count("1"))) * (-1.0) ** popcount_arr(s & z)
    return s ^ x, phase


def build_h(variant: str, l: int) -> np.ndarray:
    df = pd.read_csv(OUT / f"terms_{variant}_L{l}.csv")
    n = 2**l
    h = np.zeros((n, n), complex)
    s = np.arange(n)
    for string, c in zip(df.string, df.coef):
        x, z = parse(string)
        target, phase = pauli_action(x, z, l)
        h[target, s] += c * phase
    assert np.abs(h - h.conj().T).max() < 1e-14, "H not Hermitian"
    return h


def single(alpha: int, j: int) -> tuple[int, int]:
    return ((1 << j) if alpha in (0, 1) else 0, (1 << j) if alpha in (1, 2) else 0)


def read_states(variant: str, l: int) -> dict:
    df = pd.read_csv(OUT / f"states_{variant}_L{l}.csv")
    return {s: df[f"{s}_re"].to_numpy() + 1j * df[f"{s}_im"].to_numpy() for s in STATES}


def disp(j: int, i0: int, l: int) -> int:
    return (j - i0 + l // 2) % l - l // 2

# ---------------------------------------------------------------- commutators

def site_weights(a: np.ndarray, l: int) -> np.ndarray:
    """w[j, mu] = sum over strings with factor mu (I, X, Y, Z) on site j of |a_P|^2, A = sum a_P P."""
    n = 2**l
    w = np.zeros((l, 4))
    for j in range(l):
        hi, lo = 2 ** (l - 1 - j), 2**j
        t = a.reshape(hi, 2, lo, hi, 2, lo)
        b = [[t[:, p, :, :, q, :] for q in range(2)] for p in range(2)]
        # every weight as the norm of one block combination (sums of squares: no cancellation for small weights)
        norm = 4 * 2 ** (l - 1)
        d_i, d_z = b[0][0] + b[1][1], b[0][0] - b[1][1]
        d_x, d_y = b[0][1] + b[1][0], b[0][1] - b[1][0]
        # A_I = (A00 + A11)/2, A_Z = (A00 - A11)/2, A_X = (A01 + A10)/2, A_Y = i (A01 - A10)/2; w = ||A_mu||^2 / 2^{L-1}
        w[j] = [np.vdot(d, d).real / norm for d in (d_i, d_x, d_y, d_z)]
    assert abs(w[0].sum() - 1) < 1e-9, w[0].sum()
    return w


def c2_from_weights(w: np.ndarray, beta: int) -> np.ndarray:
    """C^2 = weight of the factors (X, Y, Z without sigma^beta) on each site."""
    return w[:, 1:].sum(1) - w[:, 1 + beta]


# eigenvectors (columns: +1, -1) of sigma^x, sigma^y, sigma^z on one site
_EIG = [np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.array([[1, 1], [1j, -1j]]) / np.sqrt(2), np.eye(2)]


def op_norm(a: np.ndarray, beta: int, j: int, l: int) -> float:
    """||[A, B]||_op, B = sigma^beta_j: [A, B] = (A - BAB) B and K = A - BAB anticommutes with B, so in the eigenbasis of
    B it is block off-diagonal with blocks 2 P+ A P- and its adjoint: ||K|| = 2 sigma_max(P+ A P-), a 2^{L-1} block."""
    hi, lo = 2 ** (l - 1 - j), 2**j
    t = a.reshape(hi, 2, lo, hi, 2, lo)
    v = _EIG[beta]
    # (V^dag A V) on site j: rows with V^dag, columns with V
    t = np.einsum("pa,xaybcz,cq->xpybqz", v.conj().T, t, v, optimize=True)
    x = t[:, 0, :, :, 1, :].reshape(hi * lo, hi * lo)
    xx = x @ x.conj().T
    top = sla.eigh(xx, eigvals_only=True, subset_by_index=[hi * lo - 1, hi * lo - 1], driver="evr")[0]
    return 2 * float(np.sqrt(max(top, 0.0)))


def commutators(variant: str, l: int, e: np.ndarray, v: np.ndarray, t_max: float, dt: float, opnorm: bool,
                check: bool) -> pd.DataFrame:
    i0 = l // 2
    nt = int(round(t_max / dt))
    rows = []
    vh = v.conj().T
    for k in range(nt + 1):
        t = k * dt
        u = (v * np.exp(-1j * e * t)) @ vh
        for alpha in range(3):
            perm, phase = pauli_action(*single(alpha, i0), l)
            pu = np.empty_like(u)
            pu[perm] = phase[:, None] * u  # (P U)[perm[s]] = phase[s] U[s]
            a = u.conj().T @ pu
            w = site_weights(a, l)
            for beta in range(3):
                c2 = np.clip(c2_from_weights(w, beta), 0, None)
                for j in range(l):
                    row = dict(L=l, variant=variant, alpha=AX[alpha], beta=AX[beta], t=round(t, 6), j=j,
                               r=disp(j, i0, l), C=np.sqrt(c2[j]))
                    if opnorm:
                        row["N"] = op_norm(a, beta, j, l)
                        assert np.sqrt(c2[j]) <= row["N"] / 2 + 1e-10, (row, c2[j])
                    rows.append(row)
                if check and k in (0, nt // 2, nt) and alpha == 2:
                    # direct commutators: Frobenius and the SVD operator norm
                    for j in range(l):
                        bm = np.zeros((2**l, 2**l), complex)
                        p2, ph2 = pauli_action(*single(beta, j), l)
                        bm[p2, np.arange(2**l)] = ph2
                        kk = a @ bm - bm @ a
                        cf = np.linalg.norm(kk) / (2 * 2 ** (l / 2))
                        assert abs(cf - np.sqrt(c2[j])) < 1e-10, (cf, np.sqrt(c2[j]))
                        if opnorm:
                            sv = np.linalg.svd(kk, compute_uv=False)[0]
                            got = rows[-l + j]["N"]
                            assert abs(sv - got) < 1e-10, (sv, got)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- velocities

FINE_T_MAX, FINE_DT = 0.6, 0.02  # fine grid of the front velocities (--fine)


def crossing_times(field: np.ndarray, times: np.ndarray, theta: float) -> np.ndarray:
    """First time each column of field (time x r) exceeds theta; NaN if never. The commutators grow as a power of t at
    early times (C ~ t^n, n set by the number of hops), and the fronts cross most sites within the first one or two
    output steps, so the crossing is interpolated in ln f against ln t (linear interpolation would put it late); in the
    first interval [0, t_1], where f(0) = 0, with the exponent of the next interval, f = f_1 (t / t_1)^n."""
    out = np.full(field.shape[1], np.nan)
    for c in range(field.shape[1]):
        f = field[:, c]
        idx = np.nonzero(f >= theta)[0]
        if len(idx) == 0:
            continue
        i = idx[0]
        if i == 0:
            out[c] = times[0]
        elif f[i - 1] > 0 and times[i - 1] > 0:
            x = np.log(theta / f[i - 1]) / np.log(f[i] / f[i - 1])
            out[c] = times[i - 1] * (times[i] / times[i - 1]) ** x
        elif i == 1 and len(f) > 2 and 0 < f[1] < f[2]:
            n = np.log(f[2] / f[1]) / np.log(times[2] / times[1])
            out[c] = times[1] * (theta / f[1]) ** (1 / n)
        else:
            out[c] = times[i - 1] + (theta - f[i - 1]) * (times[i] - times[i - 1]) / (f[i] - f[i - 1])
    return out


def front_velocity(tc: np.ndarray, rs: np.ndarray) -> tuple[float, int]:
    ok = ~np.isnan(tc)
    if ok.sum() < 2:
        return np.nan, int(ok.sum())
    slope = np.polyfit(rs[ok], tc[ok], 1)[0]  # t = t0 + r / v
    return (1 / slope if slope > 0 else np.nan), int(ok.sum())


def velocities(df: pd.DataFrame, variant: str, l: int) -> tuple[list[dict], list[dict]]:
    times = np.sort(df.t.unique())
    rs_all = np.arange(-l // 2, l // 2)
    fields = {}
    piv = {}
    for col in ["C"] + (["N"] if "N" in df else []):
        piv[col] = {(a, b): g.pivot(index="t", columns="r", values=col).reindex(columns=rs_all).to_numpy()
                    for (a, b), g in df.groupby(["alpha", "beta"])}
    fields["C_rms"] = np.sqrt(np.mean([m**2 for m in piv["C"].values()], axis=0))
    fields["C_zz"] = piv["C"][("z", "z")]
    fields["C_xx"] = piv["C"][("x", "x")]
    if "N" in piv:
        fields["N_max"] = np.max(list(piv["N"].values()), axis=0) / 2
        fields["N_zz"] = piv["N"][("z", "z")] / 2
    rows = []
    for name, f in fields.items():
        for theta in THETAS:
            tc = crossing_times(f, times, theta)
            for sign, d in ((1, "+"), (-1, "-")):
                rs = np.arange(1, l // 2)  # |r| = L/2 is the antipode, left out
                cols = [list(rs_all).index(sign * r) for r in rs]
                v, n = front_velocity(tc[cols], rs.astype(float))
                rows.append(dict(L=l, variant=variant, field=name, theta=theta, direction=d, v=v, n_points=n))
    # VDLE of C_rms: lambda(v) = (1/t) ln C(v t, t) at the largest t with v t <= L/2 - 1
    vdle = []
    f = fields["C_rms"]
    for sign, d in ((1, "+"), (-1, "-")):
        rs = np.arange(0, l // 2)
        cols = [list(rs_all).index(sign * r) for r in rs]
        g = f[:, cols]
        for vv in np.linspace(1, 60, 60):  # v_B ~ 15 - 20: lambda(v) crosses 0 inside
            tt = times[(times > 0) & (vv * times <= l // 2 - 1)]
            if len(tt) == 0:
                continue
            t = tt[-1]
            row = g[list(times).index(t)]
            c = np.interp(vv * t, rs, row)
            vdle.append(dict(L=l, variant=variant, direction=d, v=vv, t=t, lam=np.log(max(c, 1e-300)) / t))
    return rows, vdle

# ---------------------------------------------------------------- QSL

def alpha_ml(angle: np.ndarray) -> np.ndarray:
    """min_{phi in [2L, pi]} (phi/2)(1 - sqrt(1 - sin^2 L / sin^2(phi/2))), vectorized golden section."""
    angle = np.asarray(angle, float)
    s2 = np.sin(angle) ** 2

    def f(phi):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.nan_to_num(np.clip(s2 / np.sin(phi / 2) ** 2, 0, 1))
        return phi / 2 * (1 - np.sqrt(1 - r))

    a, b = 2 * angle, np.full_like(angle, np.pi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(120):
        left = fc < fd
        b = np.where(left, d, b)
        a = np.where(left, a, c)
        c_new, d_new = b - g * (b - a), a + g * (b - a)
        c, d = c_new, d_new
        fc, fd = f(c), f(d)
    best = np.minimum.reduce([f(a), f(b), fc, fd, f(2 * angle), f(np.full_like(angle, np.pi))])
    return np.where(angle > 0, best, 0.0)


def check_alpha_ml():
    ang = np.linspace(0.01, np.pi / 2, 50)
    al = alpha_ml(ang)
    for x, y in zip(ang, al):
        phi = np.linspace(2 * x, np.pi, 20001)
        grid = (phi / 2 * (1 - np.sqrt(np.clip(1 - np.sin(x) ** 2 / np.sin(phi / 2) ** 2, 0, 1)))).min()
        assert y <= grid + 1e-12, (x, y, grid)
    assert abs(alpha_ml(np.array([np.pi / 2]))[0] - np.pi / 2) < 1e-12
    # two-level brute force: energies 0, w; the fastest state to angle L has E t = alpha(L)
    for x in (0.2, np.pi / 4, 1.2):
        best = np.inf
        for p in np.linspace(1e-4, 0.5, 4000):
            # |S|^2 = 1 - 4 p (1 - p) sin^2(phi/2) = cos^2 x
            r = np.sin(x) ** 2 / (4 * p * (1 - p))
            if r <= 1:
                phi = 2 * np.arcsin(np.sqrt(r))
                best = min(best, p * phi)  # E t = p w t with the excited weight p
        assert abs(best - alpha_ml(np.array([x]))[0]) < 2e-4, (x, best)


def first_cross(t, f, level):
    idx = np.nonzero(f <= level)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return t[0]
    return t[i - 1] + (level - f[i - 1]) * (t[i] - t[i - 1]) / (f[i] - f[i - 1])


def qsl(variant: str, l: int, e: np.ndarray, v: np.ndarray, states: dict) -> tuple[list[dict], pd.DataFrame]:
    t = np.round(np.arange(0, 3.5 + 1e-9, 0.005), 6)
    e0, emax = e[0], e[-1]
    rows, traces = [], []
    phases = np.exp(-1j * np.outer(t, e))
    for name, psi in states.items():
        c = v.conj().T @ psi
        p = np.abs(c) ** 2
        assert abs(p.sum() - 1) < 1e-12
        en = p @ e
        de = np.sqrt(max(p @ e**2 - en**2, 0))
        assert e0 - 1e-10 <= en <= emax + 1e-10
        s = phases @ p
        f = np.clip(np.abs(s) ** 2, 0, 1)
        # 1 - F without cancellation: with eps_n = E_n - E, u = 1 - Re S' = sum p 2 sin^2(eps t/2), Im S' = sum p sin(eps t)
        # (S' = e^{iEt} S), 1 - F = 2u - u^2 - (Im S')^2; the angle from both 1 - F and F (each accurate where small)
        eps = e - en
        u = (2 * np.sin(np.outer(t, eps) / 2) ** 2) @ p
        im = np.sin(np.outer(t, eps)) @ p
        omf = np.clip(2 * u - u**2 - im**2, 0, 1)
        bures = np.arctan2(np.sqrt(omf), np.sqrt(f))
        tau_mt = bures / de if de > 0 else np.zeros_like(bures)
        al = alpha_ml(bures)
        tau_ml = al / (en - e0) if en - e0 > 1e-12 else np.where(bures > 0, np.inf, 0)
        tau_mld = al / (emax - en) if emax - en > 1e-12 else np.where(bures > 0, np.inf, 0)
        for nm, tau in (("MT", tau_mt), ("ML", tau_ml), ("ML_dual", tau_mld)):
            bad = tau > t + 1e-11
            assert not bad.any(), f"{variant} L={l} {name}: {nm} bound violated at t = {t[bad][:3]}, {tau[bad][:3]}"
        # first local minimum of F
        dmin = np.nonzero((f[1:-1] < f[:-2]) & (f[1:-1] <= f[2:]))[0]
        imin = dmin[0] + 1 if len(dmin) else len(t) - 1
        tq = dict(MT=np.pi / (2 * de) if de > 0 else np.inf,
                  ML=np.pi / (2 * (en - e0)) if en > e0 else np.inf,
                  ML_dual=np.pi / (2 * (emax - en)) if emax > en else np.inf)
        a_half = alpha_ml(np.array([np.pi / 4]))[0]
        rows.append(dict(
            L=l, variant=variant, state=name, E=en, dE=de, E0=e0, Emax=emax, bw_density=(emax - e0) / l,
            dE_over_sqrtL=de / np.sqrt(l),
            tau_MT_perp=tq["MT"], tau_ML_perp=tq["ML"], tau_ML_dual_perp=tq["ML_dual"],
            tau_QSL_perp=max(tq.values()), tau_QSL_min=np.pi / (emax - e0),
            tau_MT_half=(np.pi / 4) / de if de > 0 else np.inf,
            tau_ML_half=a_half / (en - e0) if en > e0 else np.inf,
            tau_ML_dual_half=a_half / (emax - en) if emax > en else np.inf,
            t_half=first_cross(t, f, 0.5), t_e=first_cross(t, f, np.exp(-1)),
            t_min=t[imin], F_min=f[imin], L_max=bures[imin],
            t_perp=first_cross(t, f, 1e-6),
            max_ratio_MT=np.max(np.where(t > 0, tau_mt / np.maximum(t, 1e-300), 0)),
            max_ratio_ML=np.max(np.where(t > 0, np.nan_to_num(tau_ml / np.maximum(t, 1e-300), posinf=0), 0)),
            max_ratio_ML_dual=np.max(np.where(t > 0, np.nan_to_num(tau_mld / np.maximum(t, 1e-300), posinf=0), 0))))
        traces.append(pd.DataFrame(dict(L=l, variant=variant, state=name, t=t, F=f, bures=bures, tau_MT=tau_mt,
                                        tau_ML=tau_ml, tau_ML_dual=tau_mld)))
    return rows, pd.concat(traces)

# ---------------------------------------------------------------- cross-checks against the Rust runs

def crosschecks() -> pd.DataFrame:
    rows = []
    summ = pd.read_csv(OUT / "ed_qsl_summary.csv")
    for v in VARIANTS:
        f = OUT / f"qsl_summary_{v}_L12.csv"
        if f.exists():
            r = pd.read_csv(f)
            m = r.merge(summ[summ.L == 12], on=["variant", "state"], suffixes=("_rust", "_ed"))
            for _, x in m.iterrows():
                rows.append(dict(check="qsl_L12", variant=v, item=x.state,
                                 max_abs_diff=max(abs(x.E_rust - x.E_ed), abs(x.dE_rust - x.dE_ed),
                                                  abs(x.E0_rust - x.E0_ed), abs(x.Emax_rust - x.Emax_ed))))
            tr = pd.read_csv(OUT / f"qsl_trace_{v}_L12.csv")
            ed = pd.read_csv(OUT / f"ed_qsl_traces_{v}_L12.csv")
            mm = tr.merge(ed, on=["state", "t"], suffixes=("_rust", "_ed"))
            for s, g in mm.groupby("state"):
                rows.append(dict(check="qsl_trace_F_L12", variant=v, item=s, max_abs_diff=(g.F_rust - g.F_ed).abs().max()))
        for lt, sfx in ((10, ""), (10, "_nrand32"), (12, "")):
            f = OUT / f"otoc_typ_{v}_L{lt}{sfx}.csv"
            if f.exists() and (OUT / f"ed_commutator_{v}_L{lt}.csv").exists():
                typ = pd.read_csv(f)
                ed = pd.read_csv(OUT / f"ed_commutator_{v}_L{lt}.csv")
                ed["pair"] = ed.alpha + ed.beta
                ed["t"] = ed.t.round(4)
                typ["t"] = typ.t.round(4)
                m = typ.merge(ed, on=["pair", "t", "j"], suffixes=("_typ", "_ed"))
                d = (m.C2 - m.C_ed**2)
                z = d / m.C2_err.replace(0, np.nan)
                rows.append(dict(check=f"otoc_typ_L{lt}{sfx}_C2", variant=v, item="zz,xx", max_abs_diff=d.abs().max(),
                                 max_abs_z=z.abs().max(), rms_z=float(np.sqrt((z**2).mean())), n=len(m)))
        f = OUT / f"otoc_pauli_{v}_L8.csv"
        if f.exists():
            pa = pd.read_csv(f)
            ed = pd.read_csv(OUT / f"ed_commutator_{v}_L8.csv")
            ed["pair"] = ed.alpha + ed.beta
            ed["t"] = ed.t.round(4)
            pa["t"] = pa.t.round(4)
            m = pa.merge(ed, on=["pair", "t", "j"], suffixes=("_pauli", "_ed"))
            rows.append(dict(check="otoc_pauli_L8_C", variant=v, item="all pairs",
                             max_abs_diff=(m.C_pauli - m.C_ed).abs().max(), n=len(m)))
    return pd.DataFrame(rows)


def main():
    check_alpha_ml()
    only_check = "--crosscheck" in sys.argv
    if "--fine" in sys.argv:
        # the fronts cross the ring by t ~ 0.3: a fine grid for the velocities (L = 8, 10 with the operator norm)
        sel = sys.argv[sys.argv.index("--variants") + 1].split(",") if "--variants" in sys.argv else VARIANTS
        for v in sel:
            for l in (8, 10, 12):
                t0 = time.time()
                e, vec = sla.eigh(build_h(v, l))
                com = commutators(v, l, e, vec, FINE_T_MAX, FINE_DT, opnorm=l <= 10, check=False)
                com.to_csv(OUT / f"ed_commutator_fine_{v}_L{l}.csv", index=False)
                print(f"fine {v} L = {l}: {time.time() - t0:.1f} s", flush=True)
        if "--variants" in sys.argv:
            return
        only_check = True
    if not only_check:
        summary = []
        for v in VARIANTS:
            for l in (4, 6, 8, 10, 12):
                t0 = time.time()
                h = build_h(v, l)
                e, vec = sla.eigh(h)
                states = read_states(v, l)
                rows, tr = qsl(v, l, e, vec, states)
                summary += rows
                tr.to_csv(OUT / f"ed_qsl_traces_{v}_L{l}.csv", index=False)
                if l >= 6:
                    dt = 0.05 if l <= 8 else 0.1
                    com = commutators(v, l, e, vec, 2.5, dt, opnorm=l <= 10, check=l in (6, 8))
                    com.to_csv(OUT / f"ed_commutator_{v}_L{l}.csv", index=False)
                print(f"{v} L = {l}: {time.time() - t0:.1f} s", flush=True)
        pd.DataFrame(summary).to_csv(OUT / "ed_qsl_summary.csv", index=False)
        s = pd.DataFrame(summary)
        scar = s[s.state == "scar"]
        assert np.allclose(scar.E, 0, atol=1e-10) and np.allclose(scar.dE, np.sqrt(scar.L) / 2, atol=1e-10)
        print("scar: E = 0, dE = h sqrt(L)/2 for every variant and L")
    # velocities and VDLE from the stored commutator files (so a change of the front analysis needs no new ED);
    # the fine-grid file where it exists (column grid)
    vel, vdle = [], []
    for v in VARIANTS:
        for l in (6, 8, 10, 12):
            fine = OUT / f"ed_commutator_fine_{v}_L{l}.csv"
            r1, r2 = velocities(pd.read_csv(fine if fine.exists() else OUT / f"ed_commutator_{v}_L{l}.csv"), v, l)
            for r in r1 + r2:
                r["grid"] = "fine" if fine.exists() else "coarse"
            vel += r1
            vdle += r2
    pd.DataFrame(vel).to_csv(OUT / "ed_velocities.csv", index=False)
    pd.DataFrame(vdle).to_csv(OUT / "ed_vdle.csv", index=False)
    cc = crosschecks()
    cc.to_csv(OUT / "ed_crosschecks.csv", index=False)
    print(cc.to_string())


if __name__ == "__main__":
    main()

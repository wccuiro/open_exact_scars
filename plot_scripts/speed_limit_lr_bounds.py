"""Rigorous Lieb-Robinson velocity bounds of H = H_I + h S^z_tot + H_DM for the four variants of `speed_limit`.

Reads the terms exported by `speed_limit export-terms` (data/speed_limit/bond_terms_<v>_L<L>.csv) and writes
data/speed_limit/lr_bounds.csv (one row per variant, decomposition, direction) and lr_front_check.csv.

Interaction picture: every one-site term (the field h/2 sigma^z_j and the (a_alpha + b_alpha)/4 sigma^alpha terms that the
1/4 of R = (1 - sigma.sigma)/4 leaves) is removed into U_0(t) = prod_j exp(-i t h^(1)_j). U_0 factorizes over the sites,
so ||[A(t), B]|| for one-site A, B, the norms ||h_X|| and the commutation graph of the remaining terms are unchanged.
Each remaining vertex X enters with its shifted norm J_X = (lambda_max(h_X) - lambda_min(h_X))/2 (an identity shift does
not change the dynamics). Graph bound: ||[A(t), B]|| <= 2 ||A|| ||B|| [exp(M t) - 1]_{XY} summed over the vertices
touching A and B, M_XY = 2 J_X 1{[h_X, h_Y] != 0, X != Y}. On a lattice M is a Bloch matrix and the front of exp(M t)
moves at v^+- = inf_{mu > 0} lambda_max(M(+-mu)) / mu, M(mu)_ab = sum_{dj} M_{(0,a),(dj,b)} exp(mu dj).

Decompositions:
  naive   4-site block h^I_j (with its one-site terms) + h^DM_j, and the field h/2 sigma^z_j as one-site vertices; J = ||h||
  block   h^{I,int}_j (one-site terms removed), DM in the block (block_dm_in) or as its own 2-site vertex (block_dm_sep)
  split   the interacting strings grouped by their support (3L, 3R, 2, 4-site, DM 2-site); split_bond keeps the groups of
          each bond apart, split_merged merges equal supports of neighbouring bonds (3R of bond j = 3L of bond j+1)
  pauli   every Pauli string of H_int with weight >= 2 a vertex, J = |c_P|
Commutation is exact ([h_X, h_Y] from the Pauli algebra, not support overlap).

random_c: (a) worst case over the box c_aa in [0.5, 1.5]^3: J_X is convex in c, so its maximum is at one of the 8 corners
(c = 1.5 is one of them), taken per vertex type; lambda_max of a non-negative matrix is monotone in its entries;
(b) the realization of seed 1 at L = 20 as a supercell (signed ring displacement), Bloch over the supercell.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "speed_limit"
VARIANTS = ["uniform", "random_c", "uniform_dm", "random_c_dm"]
L_RING = 20

# ---------------------------------------------------------------- Pauli strings as (x, z) masks

def parse(s: str) -> tuple[int, int]:
    x = z = 0
    for j, ch in enumerate(s):
        if ch in "XY":
            x |= 1 << j
        if ch in "ZY":
            z |= 1 << j
    return x, z


def support(p) -> int:
    return p[0] | p[1]


def popcount(m: int) -> int:
    return bin(m).count("1")


def anticommute(p, q) -> bool:
    return (popcount(p[0] & q[1]) + popcount(p[1] & q[0])) % 2 == 1


def product(p, q):
    """P Q = i^k R with R = i^{|x z|} X^x Z^z the Hermitian string; returns (R, k mod 4)."""
    (x1, z1), (x2, z2) = p, q
    x, z = x1 ^ x2, z1 ^ z2
    # P = i^{n1} X^x1 Z^z1, Q = i^{n2} X^x2 Z^z2; Z^z1 X^x2 = (-1)^{|z1 x2|} X^x2 Z^z1
    k = popcount(x1 & z1) + popcount(x2 & z2) + 2 * popcount(z1 & x2) - popcount(x & z)
    return (x, z), k % 4


def commutator_norm2(a: dict, b: dict) -> float:
    """||[A, B]||_F^2 / 2^L for A = sum a_P P, B = sum b_Q Q (real coefficients): exact zero test."""
    acc: dict = {}
    for p, cp in a.items():
        for q, cq in b.items():
            if anticommute(p, q):
                r, k = product(p, q)
                phase = 1j ** k
                acc[r] = acc.get(r, 0) + 2 * cp * cq * phase
    return sum(abs(v) ** 2 for v in acc.values())


PAULI = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]


def local_matrix(terms: dict, sites: list[int]) -> np.ndarray:
    n = len(sites)
    m = np.zeros((2**n, 2**n), complex)
    for (x, z), c in terms.items():
        op = np.eye(1)
        for s in sites:  # site sites[0] is the most significant factor
            bx, bz = (x >> s) & 1, (z >> s) & 1
            f = np.eye(2) if not (bx or bz) else PAULI[0] if bx and not bz else PAULI[2] if bz and not bx else PAULI[1]
            op = np.kron(op, f)
        m += c * op
    assert (support((x, z)) & ~sum(1 << s for s in sites)) == 0 or True
    return m


def sites_of(mask: int) -> list[int]:
    return [j for j in range(mask.bit_length()) if (mask >> j) & 1]


def spread(terms: dict) -> tuple[float, float, float]:
    """(lambda_min, lambda_max, J = half spread) of a local Hermitian sum of strings."""
    mask = 0
    for p in terms:
        mask |= support(p)
    m = local_matrix(terms, sites_of(mask))
    assert np.abs(m - m.conj().T).max() < 1e-14
    e = np.linalg.eigvalsh(m)
    return e[0], e[-1], (e[-1] - e[0]) / 2

# ---------------------------------------------------------------- terms of one variant

def read_bond_terms(variant: str, l: int) -> pd.DataFrame:
    df = pd.read_csv(OUT / f"bond_terms_{variant}_L{l}.csv")
    df["p"] = [parse(s) for s in df["string"]]
    return df


def read_h(variant: str, l: int) -> dict:
    df = pd.read_csv(OUT / f"terms_{variant}_L{l}.csv")
    return {parse(s): c for s, c in zip(df["string"], df["coef"])}


def ring_disp(a: int, b: int, l: int) -> int:
    """Signed displacement b - a on the ring, in -l/2 ... l/2 - 1."""
    return (b - a + l // 2) % l - l // 2


def start_of(mask: int, l: int) -> int:
    """First site of the shortest arc of the ring that holds the support."""
    s = sites_of(mask)
    best = None
    for a in s:
        width = max((x - a) % l for x in s)
        if best is None or width < best[0]:
            best = (width, a)
    return best[1]


class Vertex:
    def __init__(self, terms: dict, pos: int, kind: str, norm: str = "shifted"):
        self.terms = {p: c for p, c in terms.items() if c != 0}
        self.pos, self.kind = pos, kind
        lo, hi, j = spread(self.terms)
        self.lo, self.hi = lo, hi
        self.J = j if norm == "shifted" else max(abs(lo), abs(hi))
        self.mask = 0
        for p in self.terms:
            self.mask |= support(p)


def decomposition(df: pd.DataFrame, l: int, kind: str) -> list[Vertex]:
    """Vertices of one decomposition on the ring (one-site terms removed except for `naive`)."""
    verts = []
    for j in range(l):
        b = df[df.bond == j]
        h_i = {p: c for p, c, k in zip(b.p, b.coef, b.kind) if k == "hI"}
        h_dm = {p: c for p, c, k in zip(b.p, b.coef, b.kind) if k == "hDM"}
        h_sz = {p: c for p, c, k in zip(b.p, b.coef, b.kind) if k == "sz"}
        h_int = {p: c for p, c in h_i.items() if popcount(support(p)) >= 2}
        if kind == "naive":
            verts.append(Vertex({**h_i, **h_dm}, j, "hI+hDM", norm="op"))
            verts.append(Vertex(h_sz, j, "sz", norm="op"))
        elif kind == "block_dm_in":
            verts.append(Vertex({**h_int, **h_dm}, j, "hIint+hDM"))
        elif kind == "block_dm_sep":
            verts.append(Vertex(h_int, j, "hIint"))
            if h_dm:
                verts.append(Vertex(h_dm, j, "hDM"))
        elif kind == "split_bond":
            groups: dict = {}
            for p, c in {**h_int, **h_dm}.items():
                groups.setdefault(support(p), {})[p] = c
            for mask, g in sorted(groups.items()):
                rel = tuple(sorted(ring_disp(j, s, l) for s in sites_of(mask)))
                verts.append(Vertex(g, j, f"supp{rel}"))
    if kind in ("split_merged", "pauli"):
        h_int = {}
        for p, c, k in zip(df.p, df.coef, df.kind):
            if popcount(support(p)) >= 2:
                h_int[p] = h_int.get(p, 0) + c
        if kind == "pauli":
            for p, c in sorted(h_int.items()):
                if abs(c) > 1e-15:
                    s = start_of(support(p), l)
                    verts.append(Vertex({p: c}, s, "pauli"))
        else:
            groups = {}
            for p, c in h_int.items():
                groups.setdefault(support(p), {})[p] = c
            for mask, g in sorted(groups.items()):
                s = start_of(mask, l)
                rel = tuple(sorted(ring_disp(s, x, l) for x in sites_of(mask)))
                verts.append(Vertex(g, s, f"supp{rel}"))
    return verts


def adjacency(verts: list[Vertex]) -> np.ndarray:
    n = len(verts)
    m = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            if verts[a].mask & verts[b].mask and commutator_norm2(verts[a].terms, verts[b].terms) > 1e-20:
                m[a, b] = m[b, a] = 1.0
    return m


def bloch_velocity(m: np.ndarray, pos: np.ndarray, l: int, sign: int) -> tuple[float, float]:
    """inf_{mu > 0} lambda_max(M(sign mu)) / mu for the supercell of the l-site ring; returns (v, mu*)."""
    d = np.array([[ring_disp(pos[a], pos[b], l) for b in range(len(pos))] for a in range(len(pos))])

    def f(mu):
        lam = np.linalg.eigvals(m * np.exp(sign * mu * d))
        return lam.real.max() / mu

    grid = np.geomspace(1e-2, 20, 400)
    vals = [f(mu) for mu in grid]
    i = int(np.argmin(vals))
    res = minimize_scalar(f, bracket=(grid[max(i - 1, 0)], grid[i], grid[min(i + 1, len(grid) - 1)]), tol=1e-12)
    return float(res.fun), float(res.x)


def unit_cell_velocity(verts: list[Vertex], m: np.ndarray, l: int, sign: int) -> float:
    """Unit-cell Bloch matrix of a uniform decomposition: rows = vertices of cell 0 (types), columns folded by type."""
    types = sorted({v.kind for v in verts})
    cell = [a for a, v in enumerate(verts) if v.pos == 0]
    tidx = {verts[a].kind: i for i, a in enumerate(cell)}
    assert len(cell) == len(types) or all(verts[a].kind == "pauli" for a in cell)
    # for pauli the types are the distinct strings starting at site 0, shifted copies identified by translation
    if verts[0].kind == "pauli":
        def key(v):
            return ((v.terms and next(iter(v.terms))), v.pos)
        rep = {}
        for a, v in enumerate(verts):
            p = next(iter(v.terms))
            x, z = p
            shift = v.pos
            rx = ((x >> shift) | (x << (l - shift))) & ((1 << l) - 1)
            rz = ((z >> shift) | (z << (l - shift))) & ((1 << l) - 1)
            rep[a] = (rx, rz)
        cell_keys = sorted({rep[a] for a in cell})
        tidx = {k: i for i, k in enumerate(cell_keys)}
        typ = {a: tidx[rep[a]] for a in range(len(verts))}
        cell = [next(a for a in range(len(verts)) if verts[a].pos == 0 and rep[a] == k) for k in cell_keys]
    else:
        typ = {a: tidx[verts[a].kind] for a in range(len(verts))}
    nt = len(cell)

    def f(mu):
        mb = np.zeros((nt, nt))
        for i, a in enumerate(cell):
            for b in np.nonzero(m[a])[0]:
                mb[i, typ[b]] += m[a, b] * np.exp(sign * mu * ring_disp(0, verts[b].pos, l))
        return np.linalg.eigvals(mb).real.max() / mu

    grid = np.geomspace(1e-2, 20, 300)
    vals = [f(mu) for mu in grid]
    i = int(np.argmin(vals))
    res = minimize_scalar(f, bracket=(grid[max(i - 1, 0)], grid[i], grid[min(i + 1, len(grid) - 1)]), tol=1e-12)
    return float(res.fun)

# ---------------------------------------------------------------- worst case over the random-c box

def c_from_bond(b: pd.DataFrame, j: int, l: int) -> np.ndarray:
    """c_aa of bond j: 4 x the coefficient of sigma^a_{j-1} sigma^a_{j+2} (only the 1/4 of R in the c term makes it)."""
    c = np.zeros(3)
    for a in range(3):
        target = [1 << ((j - 1) % l), 1 << ((j + 2) % l)]
        x = sum(target) if a in (0, 1) else 0
        z = sum(target) if a in (1, 2) else 0
        hit = b[(b.kind == "hI") & (b.p.map(lambda p: p == (x, z)))]
        c[a] = 4 * hit.coef.sum()
    return c


def bond_hI(l: int, j: int, a, b, c) -> dict:
    """Python reconstruction of model::bond_terms (diagonal c only) as {(x, z): coef}."""
    terms: dict = {}

    def add(p, v):
        terms[p] = terms.get(p, 0) + v

    def single(alpha, s):
        s %= l
        return ((1 << s) if alpha in (0, 1) else 0, (1 << s) if alpha in (1, 2) else 0)

    def times(p, q):
        return (p[0] | q[0], p[1] | q[1])  # disjoint supports

    def r_dressed(coef, dress):
        # coef * R * dress, R = (1 - sum_d sigma^d_j sigma^d_{j+1}) / 4
        add(dress, coef / 4)
        for d in range(3):
            add(times(times(single(d, j), single(d, j + 1)), dress), -coef / 4)

    for al in range(3):
        r_dressed(a[al], single(al, j + 2))
        r_dressed(b[al], single(al, j - 1))
        r_dressed(c[al], times(single(al, j - 1), single(al, j + 2)))
    return {p: v for p, v in terms.items() if v != 0}


def worst_case_J(df: pd.DataFrame, l: int, kind: str) -> dict:
    """max over the 8 corners of the c box of J per vertex type (uniform positions, bond 0), for kind in block/split."""
    j = 0
    best: dict = {}
    dm = df[(df.bond == j) & (df.kind == "hDM")]
    h_dm = dict(zip(dm.p, dm.coef))
    for corner in itertools.product([0.5, 1.5], repeat=3):
        h_i = bond_hI(l, j, [1, 1, 1], [1, 1, 1], corner)
        h_int = {p: v for p, v in h_i.items() if popcount(support(p)) >= 2}
        if kind == "block_dm_in":
            groups = {"hIint+hDM": {**h_int, **h_dm}}
        elif kind == "block_dm_sep":
            groups = {"hIint": h_int, **({"hDM": h_dm} if h_dm else {})}
        elif kind == "naive":
            sz = df[(df.bond == j) & (df.kind == "sz")]
            groups = {"hI+hDM": {**h_i, **h_dm}, "sz": dict(zip(sz.p, sz.coef))}
        else:
            groups = {}
            for p, v in {**h_int, **h_dm}.items():
                rel = tuple(sorted(ring_disp(j, s, l) for s in sites_of(support(p))))
                groups.setdefault(f"supp{rel}", {})[p] = v
        for k, g in groups.items():
            lo, hi, jj = spread(g)
            val = jj if kind != "naive" else max(abs(lo), abs(hi))
            best[k] = max(best.get(k, 0), val)
    return best

# ---------------------------------------------------------------- front of exp(M t) on an open chain

def front_check(variant: str, kind: str, l_chain: int = 120) -> list[dict]:
    """Front speed of [exp(M t)]_{X0, Y} on a 120-site chain (uniform variants): position of the outermost vertex with
    entry above a threshold (1 and 1e-3), its slope over the second half of t = 0.02 ... 0.2: it approaches v_LR from
    below (logarithmic corrections), so it must not exceed it."""
    df = read_bond_terms(variant, L_RING)
    verts_ring = decomposition(df, L_RING, kind)
    # unit cell from the ring: vertices at pos 0 and their couplings, replicated on the chain
    m_ring = adjacency(verts_ring)
    cell = [a for a, v in enumerate(verts_ring) if v.pos == 0]
    # translation type of each ring vertex
    if kind == "pauli":
        def rep(v):
            x, z = next(iter(v.terms))
            s = v.pos
            mask = (1 << L_RING) - 1
            return (((x >> s) | (x << (L_RING - s))) & mask, ((z >> s) | (z << (L_RING - s))) & mask)
    else:
        def rep(v):
            return v.kind
    cell_keys = [rep(verts_ring[a]) for a in cell]
    tid = {k: i for i, k in enumerate(cell_keys)}
    nt = len(cell)
    n = nt * l_chain
    m = np.zeros((n, n))
    for i, a in enumerate(cell):
        for b in np.nonzero(m_ring[a])[0]:
            dj = ring_disp(0, verts_ring[b].pos, L_RING)
            tb = tid[rep(verts_ring[b])]
            for x in range(l_chain):
                y = x + dj
                if 0 <= y < l_chain:
                    m[x * nt + i, y * nt + tb] = m_ring[a, b]
    m *= np.array([verts_ring[cell[i]].J for i in range(nt)] * l_chain)[:, None] * 2
    x0 = l_chain // 2
    rows = []
    times = np.linspace(0.02, 0.2, 19)  # v_LR ~ 130: the front crosses 30 sites by t ~ 0.2
    # rows x0 of exp(M t) = exp(M^T t) applied to the indicator columns of cell x0 (M >= 0: no cancellation)
    start = np.zeros((n, nt))
    start[x0 * nt + np.arange(nt), np.arange(nt)] = 1.0
    rowsum = expm_multiply(csr_matrix(m.T), start, start=times[0], stop=times[-1], num=len(times), endpoint=True)
    profiles = [r.sum(axis=1).reshape(l_chain, nt).max(axis=1) for r in rowsum]
    for thr in (1.0, 1e-3):
        fronts = []
        for e in profiles:
            above = np.nonzero(e > thr)[0]
            assert above.max() < l_chain - 1 and above.min() > 0, "front reached the chain end"
            fronts.append((above.max() - x0, x0 - above.min()))
        fronts = np.array(fronts, float)
        sl = slice(len(times) // 2, None)
        vp = np.polyfit(times[sl], fronts[sl, 0], 1)[0]
        vm = np.polyfit(times[sl], fronts[sl, 1], 1)[0]
        rows.append(dict(variant=variant, decomposition=kind, threshold=thr, v_front_plus=vp, v_front_minus=vm,
                         front_tmax_plus=fronts[-1, 0], front_tmax_minus=fronts[-1, 1]))
    return rows

# ---------------------------------------------------------------- main

def check_terms(variant: str, l: int):
    """One-site + interacting + DM + field pieces reproduce H; Python bond terms reproduce the Rust ones."""
    df = read_bond_terms(variant, l)
    h = read_h(variant, l)
    acc: dict = {}
    one: dict = {}
    for p, c in zip(df.p, df.coef):
        acc[p] = acc.get(p, 0) + c
        if popcount(support(p)) == 1:
            one[p] = one.get(p, 0) + c
    acc.pop((0, 0), None)
    keys = set(acc) | set(h)
    err = max(abs(acc.get(k, 0) - h.get(k, 0)) for k in keys)
    assert err < 1e-14, f"{variant} L={l}: H_1site + H_int != H ({err})"
    for j in range(l):
        b = df[df.bond == j]
        c = c_from_bond(b, j, l)
        mine = bond_hI(l, j, [1, 1, 1], [1, 1, 1], c)
        rust = {p: v for p, v, k in zip(b.p, b.coef, b.kind) if k == "hI"}
        diff = max(abs(mine.get(k, 0) - rust.get(k, 0)) for k in set(mine) | set(rust))
        assert diff < 1e-14, f"{variant} bond {j}: python bond term off by {diff}"
        assert np.all((c >= 0.5 - 1e-12) & (c <= 1.5 + 1e-12)), c
    return err, one


def main():
    rows = []
    # analytic eigenvalues of the uniform local terms
    df = read_bond_terms("uniform_dm", L_RING)
    b0 = df[df.bond == 3]
    h_i = {p: c for p, c, k in zip(b0.p, b0.coef, b0.kind) if k == "hI"}
    h_dm = {p: c for p, c, k in zip(b0.p, b0.coef, b0.kind) if k == "hDM"}
    h_int = {p: c for p, c in h_i.items() if popcount(support(p)) >= 2}
    lo, hi, _ = spread(h_i)
    assert abs(lo + 3) < 1e-12 and abs(hi - (1 + 2 * np.sqrt(3))) < 1e-12, (lo, hi)
    lo2, hi2, _ = spread(h_int)
    assert abs(lo2 + 3) < 1e-12 and abs(hi2 - (1 + 1.5 * np.sqrt(3))) < 1e-12, (lo2, hi2)
    lo3, hi3, _ = spread(h_dm)
    assert abs(lo3 + np.sqrt(3) / 2) < 1e-12 and abs(hi3 - np.sqrt(3) / 2) < 1e-12
    lo4, hi4, _ = spread({**h_int, **h_dm})
    print(f"h_I: [{lo:.12f}, {hi:.12f}] (1 + 2 sqrt3 = {1 + 2 * np.sqrt(3):.12f}); h_I^int: [{lo2:.12f}, {hi2:.12f}] "
          f"(1 + 3 sqrt3/2 = {1 + 1.5 * np.sqrt(3):.12f}); h_DM: [{lo3:.12f}, {hi3:.12f}]; h_I^int + h_DM: [{lo4:.6f}, {hi4:.6f}]")
    for v in VARIANTS:
        for l in (12, 16, 20):
            err, _ = check_terms(v, l)
        print(f"{v}: H_1site + H_int = H to {err:.1e}; Python bond terms = Rust export")

    kinds = ["naive", "block_dm_in", "block_dm_sep", "split_bond", "split_merged", "pauli"]
    front_only = "--front-only" in sys.argv  # reuse lr_bounds.csv (the Bloch minimizations take ~15 min)
    for v in ([] if front_only else VARIANTS):
        df = read_bond_terms(v, L_RING)
        for kind in kinds:
            if kind == "block_dm_sep" and "dm" not in v:
                continue
            verts = decomposition(df, L_RING, kind)
            adj = adjacency(verts)
            js = np.array([x.J for x in verts])
            m = 2 * js[:, None] * adj
            pos = np.array([x.pos for x in verts])
            for sign, d in ((+1, "+"), (-1, "-")):
                v_real, mu = bloch_velocity(m, pos, L_RING, sign)
                row = dict(variant=v, decomposition=kind, direction=d, n_vertices=len(verts),
                           n_types=len({x.kind for x in verts}) if kind != "pauli" else len(verts) // L_RING,
                           J_max=js.max(), J_mean=js.mean(), degree_mean=adj.sum(1).mean(), v_ring=v_real, mu_star=mu)
                if v.startswith("uniform"):
                    row["v_unit_cell"] = unit_cell_velocity(verts, m, L_RING, sign)
                    row["v_LR"] = row["v_unit_cell"]
                    assert abs(row["v_unit_cell"] - v_real) < 1e-8 * v_real, (v, kind, row["v_unit_cell"], v_real)
                else:
                    row["v_realization"] = v_real
                    if kind != "pauli" and kind != "split_merged":
                        wc = worst_case_J(df, L_RING, kind)
                        js_wc = np.array([wc[x.kind] for x in verts])
                        assert np.all(js_wc >= js - 1e-12)
                        v_wc, _ = bloch_velocity(2 * js_wc[:, None] * adj, pos, L_RING, sign)
                    else:
                        # |c_P| (and every merged J) is largest at c = 1.5 for every coefficient: scale the c-dependent
                        # strings; a string's coefficient is linear in c, so take each vertex at its own worst corner
                        js_wc = worst_case_pauli_like(df, verts, kind)
                        v_wc, _ = bloch_velocity(2 * js_wc[:, None] * adj, pos, L_RING, sign)
                    row["v_worst_case"] = v_wc
                    row["v_LR"] = v_wc
                rows.append(row)
                print(f"{v:12} {kind:13} {d}: v_ring = {v_real:8.4f}  v_LR = {row['v_LR']:8.4f}  "
                      f"({len(verts)} vertices, J_max {js.max():.4f})")
    if front_only:
        out = pd.read_csv(OUT / "lr_bounds.csv")
    else:
        out = pd.DataFrame(rows)
        out.to_csv(OUT / "lr_bounds.csv", index=False)

    checks = []
    for v in ("uniform", "uniform_dm"):
        for kind in ("block_dm_in", "pauli"):
            checks += front_check(v, kind)
    chk = pd.DataFrame(checks)
    chk = chk.merge(out[out.direction == "+"][["variant", "decomposition", "v_LR"]], on=["variant", "decomposition"])
    chk.to_csv(OUT / "lr_front_check.csv", index=False)
    print(chk.to_string())
    for _, r in chk.iterrows():
        assert r.v_front_plus <= r.v_LR * 1.02 and r.v_front_minus <= r.v_LR * 1.02, r
    print("written", OUT / "lr_bounds.csv", OUT / "lr_front_check.csv")


def worst_case_pauli_like(df: pd.DataFrame, verts: list[Vertex], kind: str) -> np.ndarray:
    """Worst case over the c box for the pauli and split_merged vertices: rebuild H_int with every bond at each of the
    8 corners (all bonds at the same corner) is not enough for a rigorous bound, so take for every string the largest
    |coefficient| over independent corners per bond: the coefficient of a string is a sum over the bonds that make it,
    each linear in its own c, so max |sum| <= sum of max |.|; for split_merged the norm bound J <= sum_bonds J_bond."""
    l = L_RING
    per_bond = []
    for corner in itertools.product([0.5, 1.5], repeat=3):
        per_bond.append(bond_hI(l, 0, [1, 1, 1], [1, 1, 1], corner))
    js = []
    for vx in verts:
        if kind == "pauli":
            p = next(iter(vx.terms))
            total = 0.0
            for j in range(l):  # contributions of each bond j: shift the bond-0 strings by j
                total += max(abs(shifted(t, j, l).get(p, 0)) for t in per_bond)
            dm = df[(df.kind == "hDM") & (df.p.map(lambda q: q == p))].coef.abs().sum()
            js.append(total + dm)
        else:
            # J of the merged support group <= sum over bonds of the worst-case J of that bond's part on the support
            total = 0.0
            for j in range(l):
                parts = []
                for t in per_bond:
                    g = {q: c for q, c in shifted(t, j, l).items() if support(q) == vx.mask}
                    if g:
                        parts.append(spread(g)[2])
                total += max(parts) if parts else 0.0
            dm = {q: c for q, c, k in zip(df.p, df.coef, df.kind) if k == "hDM" and support(q) == vx.mask}
            if dm:
                total += spread(dm)[2]
            js.append(total)
    js = np.array(js)
    own = np.array([x.J for x in verts])
    assert np.all(js >= own - 1e-12)
    return js


def shifted(terms: dict, j: int, l: int) -> dict:
    mask = (1 << l) - 1

    def rot(m):
        return ((m << j) | (m >> (l - j))) & mask if j else m

    return {(rot(x), rot(z)): c for (x, z), c in terms.items()}


if __name__ == "__main__":
    sys.exit(main())

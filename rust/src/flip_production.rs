//! Flip production after one σᶻ kick on the precessing scar state (binary `flip_production`, tests
//! `tests/flip_production.rs`).
//!
//! H = h Sᶻ_tot + Σ_j R_{j,j+1} ⊗ D_j on the periodic ring; the dressing of bond (j, j+1) acts on its outer sites
//! L = j − 1 and R = j + 2:  D_j = a·σ_R + b·σ_L + Σ_{αβ} c^(j)_{αβ} σ^β_L σ^α_R  (the terms of `model::bond_terms`).
//! N = Σ_j (1 − m̂·σ_j)/2 counts the spins flipped against the scar direction m̂(t) = (−cos(φ + ht), −sin(φ + ht), 0)
//! (N = D/2 of `single_flip`).
//!
//! Charge decomposition. In the right-handed frame (x′, y′, z′) = (e₁, e₂, m̂), e₁ = the part of ẑ orthogonal to m̂
//! (x̂ if m̂ ∥ ẑ), e₂ = m̂ × e₁, every piece of D_j has a charge q under Q = m̂·S_tot:
//!   q = 0:  the z′ components of a and b; c′_{z′z′}; the transverse 2 × 2 block M of c′ as (tr M/2) 𝟙 + its
//!           antisymmetric part;
//!   q = ±1: the x′, y′ components of a and b (part (i), `lin`); c′_{z′⊥} and c′_{⊥z′} (part (ii), `c1`);
//!   q = ±2: the traceless symmetric part of M (part (iii), `c2`).
//! R commutes with S_tot, so R ⊗ (q = 0 part) conserves N; only (i)–(iii) make flips. H_λ keeps the q = 0 parts and
//! multiplies (i)–(iii) by λ (λ = 1: H itself; λ = 0: N conserved).
//!
//! Production per bond: P_j = ⟨i[h_j, N]⟩ = ⟨R_{j,j+1} ⊗ K_j⟩ with K_j = i[D_j^{q≠0}, N_L + N_R] (4 × 4 on the outer
//! sites; R commutes with N_j + N_{j+1}), and Σ_j P_j = dN/dt (the field cancels the precession of m̂). For part (i)
//! K = λ[(a × m̂)·σ_R + (b × m̂)·σ_L].
//!
//! Frames of the evolution (`Mode`). Lab: e^{−iH_λ t} with a time-independent H_λ (λ = 1 at any h, or h = 0 at any
//! λ), Taylor series summed to round-off. Rotating: for h ≠ 0 and λ ≠ 1 the split follows m̂(t), so H_λ(t) depends
//! on time; the state is kept in the frame rotating with h Sᶻ_tot, ψ_rot = e^{ihSᶻt} ψ, where m̂ = m̂(0) is fixed and
//! the couplings rotate, a → R_z(−ht) a, b → R_z(−ht) b, c → R_z(−ht) c R_z(ht) (no field). Every frozen H_rot is then
//! split about the same m̂(0), so λ = 0 conserves N to round-off also with the integrator. Time stepping:
//! commutator-free fourth-order Magnus (two exponentials per step at the Gauss points).
//!
//! Second order in λ (`Pert`, h = 0): N − 1 = λ² N₂(t) + O(λ³), N₂ = ‖ψ₂⁽¹⁾‖² + 2‖ψ₃⁽¹⁾‖² with
//! ψ_n⁽¹⁾(t) = −i ∫₀ᵗ ds e^{−iH₀(t−s)} P_n V e^{−iH₀s}|k⟩ in the sectors of n spins flipped about m̂ (u64 masks, L ≤ 64).
//!
//! State vectors as in `trajectory.rs` (bit j = 0 for |↑⟩). H is applied bond by bond through the singlet amplitude
//! ⟨s|ψ⟩ of the middle pair, |s⟩ = (|↑↓⟩ − |↓↑⟩)/√2, one 4 × 4 product per outer configuration.

use std::collections::HashMap;

use crate::model::Params;
use crate::trajectory::{product_amplitudes, Amp, Rng};

pub type V3 = [f64; 3];
/// 4 × 4 complex matrix on the outer pair of a bond, entry [o′][o] = ⟨o′|X|o⟩, o = bit_L + 2 bit_R.
pub type Mat4 = [[Amp; 4]; 4];

const SQRT3: f64 = 1.732_050_807_568_877_2;
/// Taylor substeps have 1.5 · (estimated ‖H‖) · τ ≤ SUBSTEP_NORM (as in `trajectory.rs`).
const SUBSTEP_NORM: f64 = 4.0;

// ---------------------------------------------------------------------------------------------------------------
// Small vector and complex helpers

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn scale3(s: f64, a: V3) -> V3 {
    [s * a[0], s * a[1], s * a[2]]
}

fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn normalized(a: V3) -> V3 {
    scale3(1.0 / dot(a, a).sqrt(), a)
}

#[inline]
fn cmul(a: Amp, b: Amp) -> Amp {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn cconj_mul(a: Amp, b: Amp) -> Amp {
    // conj(a) · b
    [a[0] * b[0] + a[1] * b[1], a[0] * b[1] - a[1] * b[0]]
}

/// ⟨r|σ^α|s⟩ (α = 0, 1, 2 for x, y, z; bit 0 = |↑⟩).
fn pauli(alpha: usize, r: usize, s: usize) -> Amp {
    match (alpha, r, s) {
        (0, 0, 1) | (0, 1, 0) => [1.0, 0.0],
        (1, 0, 1) => [0.0, -1.0],
        (1, 1, 0) => [0.0, 1.0],
        (2, 0, 0) => [1.0, 0.0],
        (2, 1, 1) => [-1.0, 0.0],
        _ => [0.0, 0.0],
    }
}

/// i[X, Y] for 4 × 4 matrices.
pub fn i_commutator(x: &Mat4, y: &Mat4) -> Mat4 {
    let mut out = [[[0.0; 2]; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut acc = [0.0; 2];
            for k in 0..4 {
                let xy = cmul(x[r][k], y[k][c]);
                let yx = cmul(y[r][k], x[k][c]);
                acc[0] += xy[0] - yx[0];
                acc[1] += xy[1] - yx[1];
            }
            // i · acc
            out[r][c] = [-acc[1], acc[0]];
        }
    }
    out
}

/// Re Tr(K ρ) = Re Σ_{o,o′} K[o][o′] ρ[o′][o].
pub fn trace_product(k: &Mat4, rho: &Mat4) -> f64 {
    let mut acc = 0.0;
    for o in 0..4 {
        for o2 in 0..4 {
            acc += cmul(k[o][o2], rho[o2][o])[0];
        }
    }
    acc
}

// ---------------------------------------------------------------------------------------------------------------
// Frame and charge decomposition

/// Right-handed frame e[0] = e₁ (x′), e[1] = e₂ (y′), e[2] = m̂ (z′).
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub e: [V3; 3],
}

impl Frame {
    pub fn new(m: V3) -> Self {
        let m = normalized(m);
        let mut e1 = sub3([0.0, 0.0, 1.0], scale3(m[2], m));
        if dot(e1, e1) < 1e-20 {
            e1 = sub3([1.0, 0.0, 0.0], scale3(m[0], m));
        }
        let e1 = normalized(e1);
        Frame { e: [e1, cross(m, e1), m] }
    }

    pub fn m(&self) -> V3 {
        self.e[2]
    }
}

/// Scar direction at precession phase φ: (−cos φ, −sin φ, 0) (reference 1 at h t = φ).
pub fn scar_direction(phi: f64) -> V3 {
    let (s, c) = phi.sin_cos();
    [-c, -s, 0.0]
}

/// Dressing of one bond: a·σ_R + b·σ_L + Σ_{αβ} c[α][β] σ^β_L σ^α_R (index order of `Params.c`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dressing {
    pub a: V3,
    pub b: V3,
    pub c: [[f64; 3]; 3],
}

impl Dressing {
    /// self + s · other.
    pub fn axpy(&self, s: f64, o: &Dressing) -> Dressing {
        let mut d = *self;
        for i in 0..3 {
            d.a[i] += s * o.a[i];
            d.b[i] += s * o.b[i];
            for k in 0..3 {
                d.c[i][k] += s * o.c[i][k];
            }
        }
        d
    }

    pub fn scaled(&self, s: f64) -> Dressing {
        Dressing::default().axpy(s, self)
    }

    /// Components in the frame: v′_α′ = e_α′·v, c′[α′][β′] = e_α′·(c e_β′).
    pub fn to_frame(&self, f: &Frame) -> Dressing {
        let mut d = Dressing::default();
        for i in 0..3 {
            d.a[i] = dot(f.e[i], self.a);
            d.b[i] = dot(f.e[i], self.b);
            for k in 0..3 {
                d.c[i][k] = (0..3).map(|al| f.e[i][al] * dot(self.c[al], f.e[k])).sum();
            }
        }
        d
    }

    /// Inverse of `to_frame`: v = Σ_α′ v′_α′ e_α′, c = Σ c′[α′][β′] e_α′ e_β′ᵀ.
    pub fn from_frame(&self, f: &Frame) -> Dressing {
        let mut d = Dressing::default();
        for al in 0..3 {
            d.a[al] = (0..3).map(|i| self.a[i] * f.e[i][al]).sum();
            d.b[al] = (0..3).map(|i| self.b[i] * f.e[i][al]).sum();
            for be in 0..3 {
                d.c[al][be] = (0..3).flat_map(|i| (0..3).map(move |k| (i, k))).map(|(i, k)| self.c[i][k] * f.e[i][al] * f.e[k][be]).sum();
            }
        }
        d
    }

    /// Lab couplings after the rotation by θ about ẑ: v → R v, c → R c Rᵀ. With θ = −ht this is
    /// e^{ihSᶻt} (D) e^{−ihSᶻt} (the dressing in the frame rotating with h Sᶻ).
    pub fn rotated_z(&self, theta: f64) -> Dressing {
        let (s, c) = theta.sin_cos();
        let r = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
        let rv = |v: V3| -> V3 { [dot(r[0], v), dot(r[1], v), dot(r[2], v)] };
        let mut d = Dressing { a: rv(self.a), b: rv(self.b), c: [[0.0; 3]; 3] };
        for i in 0..3 {
            for k in 0..3 {
                d.c[i][k] = (0..3).flat_map(|p| (0..3).map(move |q| (p, q))).map(|(p, q)| r[i][p] * self.c[p][q] * r[k][q]).sum();
            }
        }
        d
    }

    /// The 4 × 4 matrix on (L, R), o = bit_L + 2 bit_R, [o′][o] = ⟨o′|D|o⟩ (in whatever basis the components refer to:
    /// lab components act on the computational basis, frame components on the basis quantized along m̂).
    pub fn matrix(&self) -> Mat4 {
        let mut m = [[[0.0; 2]; 4]; 4];
        for o in 0..4 {
            let (l, r) = (o & 1, o >> 1);
            for o2 in 0..4 {
                let (l2, r2) = (o2 & 1, o2 >> 1);
                let mut acc = [0.0; 2];
                for al in 0..3 {
                    if l2 == l {
                        let p = pauli(al, r2, r);
                        acc[0] += self.a[al] * p[0];
                        acc[1] += self.a[al] * p[1];
                    }
                    if r2 == r {
                        let p = pauli(al, l2, l);
                        acc[0] += self.b[al] * p[0];
                        acc[1] += self.b[al] * p[1];
                    }
                    for be in 0..3 {
                        let p = cmul(pauli(be, l2, l), pauli(al, r2, r));
                        acc[0] += self.c[al][be] * p[0];
                        acc[1] += self.c[al][be] * p[1];
                    }
                }
                m[o2][o] = acc;
            }
        }
        m
    }
}

/// The four charge parts of a dressing (same components as the dressing they come from).
#[derive(Clone, Copy, Debug, Default)]
pub struct Parts {
    pub q0: Dressing,
    pub lin: Dressing,
    pub c1: Dressing,
    pub c2: Dressing,
}

impl Parts {
    /// q = 0 + λ (q ≠ 0).
    pub fn scaled(&self, lambda: f64) -> Dressing {
        self.q0.axpy(lambda, &self.flips())
    }

    /// The q ≠ 0 part, lin + c1 + c2.
    pub fn flips(&self) -> Dressing {
        self.lin.axpy(1.0, &self.c1).axpy(1.0, &self.c2)
    }

    pub fn all(&self) -> [Dressing; 4] {
        [self.q0, self.lin, self.c1, self.c2]
    }
}

/// Charge decomposition of a dressing given in frame components (z′ = m̂).
pub fn split_frame(d: &Dressing) -> Parts {
    let mut p = Parts::default();
    p.q0.a[2] = d.a[2];
    p.q0.b[2] = d.b[2];
    p.lin.a = [d.a[0], d.a[1], 0.0];
    p.lin.b = [d.b[0], d.b[1], 0.0];
    let c = &d.c;
    p.q0.c[2][2] = c[2][2];
    for t in 0..2 {
        p.c1.c[2][t] = c[2][t];
        p.c1.c[t][2] = c[t][2];
    }
    let (tr, anti) = ((c[0][0] + c[1][1]) / 2.0, (c[0][1] - c[1][0]) / 2.0);
    let (dif, sym) = ((c[0][0] - c[1][1]) / 2.0, (c[0][1] + c[1][0]) / 2.0);
    p.q0.c[0][0] = tr;
    p.q0.c[1][1] = tr;
    p.q0.c[0][1] = anti;
    p.q0.c[1][0] = -anti;
    p.c2.c[0][0] = dif;
    p.c2.c[1][1] = -dif;
    p.c2.c[0][1] = sym;
    p.c2.c[1][0] = sym;
    p
}

/// Charge decomposition of a lab dressing about m̂ (parts in lab components).
pub fn split(d: &Dressing, f: &Frame) -> Parts {
    let p = split_frame(&d.to_frame(f));
    Parts { q0: p.q0.from_frame(f), lin: p.lin.from_frame(f), c1: p.c1.from_frame(f), c2: p.c2.from_frame(f) }
}

/// The dressings of every bond of H (random c per bond if `p.c_bond` is set). Periodic ring, no DM term.
pub fn bond_dressings(p: &Params) -> Vec<Dressing> {
    assert!(p.periodic && p.l >= 4, "periodic ring with L >= 4 only");
    assert_eq!(p.dm, [0.0; 3], "the DM term is not a bond dressing");
    (0..p.l)
        .map(|j| Dressing { a: p.a, b: p.b, c: p.c_bond.as_ref().map_or(p.c, |cb| cb[j]) })
        .collect()
}

/// N_L + N_R − 1 = −(m̂·σ_L + m̂·σ_R)/2 on the outer pair (lab components).
pub fn outer_flip_number(m: V3) -> Mat4 {
    Dressing { a: scale3(-0.5, m), b: scale3(-0.5, m), c: [[0.0; 3]; 3] }.matrix()
}

// ---------------------------------------------------------------------------------------------------------------
// State vectors

/// Sites (j − 1, j, j + 1, j + 2) of bond (j, j+1) on the ring.
pub fn bond_sites(l: usize, j: usize) -> [usize; 4] {
    [(j + l - 1) % l, j, (j + 1) % l, (j + 2) % l]
}

/// The r-th integer with zeros inserted at the (sorted) bit positions.
#[inline]
fn insert_zeros(r: usize, sorted: &[usize; 4]) -> usize {
    let mut x = r;
    for &p in sorted {
        let low = x & ((1usize << p) - 1);
        x = ((x >> p) << (p + 1)) | low;
    }
    x
}

/// Geometry of one bond for the state-vector loops.
struct BondBits {
    sorted: [usize; 4],
    b0: usize,
    b1: usize,
    /// offsets of the outer configurations o = bit_L + 2 bit_R
    offs: [usize; 4],
}

impl BondBits {
    fn new(l: usize, j: usize) -> Self {
        let [sl, s0, s1, sr] = bond_sites(l, j);
        let mut sorted = [sl, s0, s1, sr];
        sorted.sort_unstable();
        let (bl, br) = (1usize << sl, 1usize << sr);
        BondBits { sorted, b0: 1 << s0, b1: 1 << s1, offs: [0, bl, br, bl | br] }
    }
}

/// H = (h/2) Σ_j σᶻ_j + Σ_j R_{j,j+1} ⊗ D_j on state vectors.
#[derive(Clone)]
pub struct BondHam {
    pub l: usize,
    pub h: f64,
    pub d: Vec<Mat4>,
    /// Estimate of the spectral radius (sizes the Taylor substeps).
    pub norm: f64,
}

impl BondHam {
    pub fn new(l: usize, h: f64, dressings: &[Dressing]) -> Self {
        assert_eq!(dressings.len(), l);
        BondHam { l, h, d: dressings.iter().map(Dressing::matrix).collect(), norm: f64::NAN }
    }

    /// Power iteration from a fixed pseudo-random vector (as `trajectory::Hamiltonian::new`).
    pub fn estimate_norm(&mut self) {
        let dim = 1usize << self.l;
        let mut rng = Rng::new(0x5eed);
        let mut v: Vec<Amp> = (0..dim).map(|_| [rng.gaussian(), rng.gaussian()]).collect();
        let mut w = vec![[0.0; 2]; dim];
        for _ in 0..40 {
            let s = 1.0 / norm(&v);
            v.iter_mut().for_each(|a| *a = [a[0] * s, a[1] * s]);
            self.apply(&v, &mut w);
            self.norm = norm(&w);
            std::mem::swap(&mut v, &mut w);
        }
    }

    /// out = H psi.
    pub fn apply(&self, psi: &[Amp], out: &mut [Amp]) {
        let l = self.l;
        let hz = self.h / 2.0;
        for (s, o) in out.iter_mut().enumerate() {
            let f = hz * (l as f64 - 2.0 * s.count_ones() as f64);
            *o = [psi[s][0] * f, psi[s][1] * f];
        }
        for j in 0..l {
            let bb = BondBits::new(l, j);
            let d = &self.d[j];
            for r in 0..1usize << (l - 4) {
                let base = insert_zeros(r, &bb.sorted);
                let mut s = [[0.0; 2]; 4];
                for (o, so) in s.iter_mut().enumerate() {
                    let i = base | bb.offs[o];
                    let (u, v) = (psi[i | bb.b1], psi[i | bb.b0]);
                    *so = [u[0] - v[0], u[1] - v[1]];
                }
                for o2 in 0..4 {
                    let mut u = [0.0; 2];
                    for o in 0..4 {
                        let p = cmul(d[o2][o], s[o]);
                        u[0] += p[0];
                        u[1] += p[1];
                    }
                    let i = base | bb.offs[o2];
                    let (x, y) = (&mut out[i | bb.b1], 0.5);
                    x[0] += y * u[0];
                    x[1] += y * u[1];
                    let x = &mut out[i | bb.b0];
                    x[0] -= 0.5 * u[0];
                    x[1] -= 0.5 * u[1];
                }
            }
        }
    }
}

pub fn norm(a: &[Amp]) -> f64 {
    a.iter().map(|x| x[0] * x[0] + x[1] * x[1]).sum::<f64>().sqrt()
}

/// Compensated (Neumaier) sum: the plain sum of 2^15 terms of equal sign, as in ⟨σ_j⟩ of a product state, carries a
/// rounding error ≈ 1e-13 per site, which shows in N − 1 at the 1e-12 level.
#[derive(Clone, Copy, Default)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    #[inline]
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        self.c += if self.s.abs() >= x.abs() { (self.s - t) + x } else { (x - t) + self.s };
        self.s = t;
    }

    fn value(&self) -> f64 {
        self.s + self.c
    }
}

/// ⟨ψ|σ^α_j|ψ⟩ for α = x, y, z and every site j (as `trajectory::per_site_expectations`, compensated sums).
pub fn site_bloch(psi: &[Amp], l: usize) -> [Vec<f64>; 3] {
    let mut m = [vec![0.0; l], vec![0.0; l], vec![0.0; l]];
    for j in 0..l {
        let bit = 1usize << j;
        let (mut x, mut y, mut z) = (Sum::default(), Sum::default(), Sum::default());
        for s in (0..psi.len()).filter(|s| s & bit == 0) {
            let (up, down) = (psi[s], psi[s | bit]);
            // conj(down) · up
            x.add(2.0 * (down[0] * up[0] + down[1] * up[1]));
            y.add(-2.0 * (down[0] * up[1] - down[1] * up[0]));
            z.add(up[0] * up[0] + up[1] * up[1]);
            z.add(-(down[0] * down[0] + down[1] * down[1]));
        }
        (m[0][j], m[1][j], m[2][j]) = (x.value(), y.value(), z.value());
    }
    m
}

/// Workspace of the Taylor series.
#[derive(Clone)]
pub struct Work {
    term: Vec<Amp>,
    tmp: Vec<Amp>,
}

impl Work {
    pub fn new(dim: usize) -> Self {
        Work { term: vec![[0.0; 2]; dim], tmp: vec![[0.0; 2]; dim] }
    }
}

/// psi ← e^{−iHτ} psi (τ of either sign), Taylor series summed to round-off in substeps.
pub fn taylor(ham: &BondHam, psi: &mut [Amp], tau: f64, w: &mut Work) {
    assert!(ham.norm.is_finite(), "estimate the norm first");
    let n_sub = (1.5 * ham.norm * tau.abs() / SUBSTEP_NORM).ceil().max(1.0) as usize;
    let tau = tau / n_sub as f64;
    for _ in 0..n_sub {
        w.term.copy_from_slice(psi);
        for order in 1..=80 {
            ham.apply(&w.term, &mut w.tmp);
            let f = tau / order as f64;
            let mut size = 0.0;
            for ((t, h), p) in w.term.iter_mut().zip(&w.tmp).zip(psi.iter_mut()) {
                *t = [h[1] * f, -h[0] * f];
                p[0] += t[0];
                p[1] += t[1];
                size += t[0] * t[0] + t[1] * t[1];
            }
            if size <= 1e-34 {
                break;
            }
            assert!(order < 80, "Taylor series did not converge");
        }
    }
}

/// ρ̃[o′][o] = Σ ⟨s, o′|ψ⟩⟨ψ|s, o⟩ over the other sites: the outer pair of bond j projected on the singlet of the middle
/// pair (Tr ρ̃ = ⟨R_{j,j+1}⟩, ⟨R ⊗ K⟩ = Tr(K ρ̃)).
pub fn singlet_outer_dm(psi: &[Amp], l: usize, j: usize) -> Mat4 {
    let bb = BondBits::new(l, j);
    let mut rho = [[[0.0; 2]; 4]; 4];
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    for r in 0..1usize << (l - 4) {
        let base = insert_zeros(r, &bb.sorted);
        let mut s = [[0.0; 2]; 4];
        for (o, so) in s.iter_mut().enumerate() {
            let i = base | bb.offs[o];
            let (u, v) = (psi[i | bb.b1], psi[i | bb.b0]);
            *so = [(u[0] - v[0]) * inv, (u[1] - v[1]) * inv];
        }
        for o2 in 0..4 {
            for o in 0..4 {
                // s_{o′} conj(s_o)
                let p = cconj_mul(s[o], s[o2]);
                rho[o2][o][0] += p[0];
                rho[o2][o][1] += p[1];
            }
        }
    }
    rho
}

// ---------------------------------------------------------------------------------------------------------------
// One kick run

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Time-independent H_λ in the lab frame (λ = 1, or h = 0).
    Lab,
    /// Frame rotating with h Sᶻ_tot, m̂ = m̂(0) fixed, CF4 Magnus steps.
    Rotating,
}

/// Measured at one time (frame-independent quantities).
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub t: f64,
    /// Lab-frame ⟨σ^α_j⟩ (only in Lab mode; the rotating frame stores the rotated ones).
    pub bloch: [Vec<f64>; 3],
    /// n_j = (1 − m̂·⟨σ_j⟩)/2.
    pub n: Vec<f64>,
    /// ⟨R_{j,j+1}⟩.
    pub p: Vec<f64>,
    /// Production per bond: linear dressings (i), c with q = ±1 (ii), c with q = ±2 (iii).
    pub p_lin: Vec<f64>,
    pub p_c1: Vec<f64>,
    pub p_c2: Vec<f64>,
    /// λ ⟨R⟩ [(a × m̂)·⟨σ_R⟩ + (b × m̂)·⟨σ_L⟩]: the disconnected part of p_lin.
    pub disc_lin: Vec<f64>,
    /// ⟨H_λ⟩ (in the frame of the state; conserved in Lab mode).
    pub energy: f64,
    pub norm: f64,
}

impl Snapshot {
    pub fn n_total(&self) -> f64 {
        self.n.iter().sum()
    }

    pub fn production(&self) -> f64 {
        self.p_lin.iter().chain(&self.p_c1).chain(&self.p_c2).sum()
    }
}

/// One σᶻ kick on the scar state at phase φ, evolved with H_λ.
#[derive(Clone)]
pub struct Run {
    pub l: usize,
    pub h: f64,
    pub lambda: f64,
    pub phi: f64,
    pub kick: usize,
    pub mode: Mode,
    /// Lab dressings of H (λ = 1).
    dress: Vec<Dressing>,
    pub t: f64,
    pub psi: Vec<Amp>,
    /// Lab mode: the time-independent H_λ.
    ham: Option<BondHam>,
    norm_est: f64,
    work: Work,
}

/// CF4 Magnus: Gauss nodes and the weights of the two exponentials (each over δ/2).
pub const CF4_C1: f64 = 0.5 - SQRT3 / 6.0;
pub const CF4_C2: f64 = 0.5 + SQRT3 / 6.0;
pub const CF4_W_EARLY: f64 = 0.5 + SQRT3 / 3.0;
pub const CF4_W_LATE: f64 = 0.5 - SQRT3 / 3.0;

impl Run {
    /// Mode: Lab if λ = 1 or h = 0, else Rotating (`force` overrides, e.g. Rotating at λ = 1 as a check).
    pub fn new(p: &Params, lambda: f64, phi: f64, kick: usize, force: Option<Mode>) -> Self {
        let l = p.l;
        let dress = bond_dressings(p);
        let mode = force.unwrap_or(if lambda == 1.0 || p.h == 0.0 { Mode::Lab } else { Mode::Rotating });
        assert!(mode == Mode::Rotating || lambda == 1.0 || p.h == 0.0, "λ ≠ 1 at h ≠ 0 needs the rotating frame");
        let m0 = scar_direction(phi);
        let bloch: Vec<V3> = (0..l).map(|j| if j == kick { scale3(-1.0, m0) } else { m0 }).collect();
        let psi = product_amplitudes(&bloch);
        let mut run = Run { l, h: p.h, lambda, phi, kick, mode, dress, t: 0.0, psi, ham: None, norm_est: f64::NAN, work: Work::new(1 << l) };
        let mut ham = run.frozen(0.0);
        ham.estimate_norm();
        // the rotating-frame H(t) and the CF4 combinations can exceed the t = 0 radius somewhat
        run.norm_est = if mode == Mode::Rotating { 1.25 * ham.norm } else { ham.norm };
        if mode == Mode::Lab {
            run.ham = Some(ham);
        }
        run
    }

    /// H_λ dressings at time t in the frame of the state.
    fn dressings_at(&self, t: f64) -> Vec<Dressing> {
        let f = Frame::new(scar_direction(self.phi));
        self.dress
            .iter()
            .map(|d| {
                let d = if self.mode == Mode::Rotating { d.rotated_z(-self.h * t) } else { *d };
                split(&d, &f).scaled(self.lambda)
            })
            .collect()
    }

    /// H_λ(t) in the frame of the state.
    fn frozen(&self, t: f64) -> BondHam {
        let field = if self.mode == Mode::Lab { self.h } else { 0.0 };
        BondHam::new(self.l, field, &self.dressings_at(t))
    }

    /// psi(t0) → psi(t0 + dt) (dt of either sign); Rotating mode in `n_magnus` CF4 steps.
    fn propagate(&self, psi: &mut [Amp], t0: f64, dt: f64, n_magnus: usize, work: &mut Work) {
        match self.mode {
            Mode::Lab => taylor(self.ham.as_ref().unwrap(), psi, dt, work),
            Mode::Rotating if self.h == 0.0 => {
                let mut ham = self.frozen(0.0);
                ham.norm = self.norm_est;
                taylor(&ham, psi, dt, work)
            }
            Mode::Rotating => {
                let delta = dt / n_magnus as f64;
                for s in 0..n_magnus {
                    let ts = t0 + s as f64 * delta;
                    let (d1, d2) = (self.dressings_at(ts + CF4_C1 * delta), self.dressings_at(ts + CF4_C2 * delta));
                    for (w1, w2) in [(CF4_W_EARLY, CF4_W_LATE), (CF4_W_LATE, CF4_W_EARLY)] {
                        let d: Vec<Dressing> = d1.iter().zip(&d2).map(|(x, y)| x.scaled(w1).axpy(w2, y)).collect();
                        let mut ham = BondHam::new(self.l, 0.0, &d);
                        ham.norm = self.norm_est;
                        taylor(&ham, psi, delta / 2.0, work);
                    }
                }
            }
        }
    }

    /// t → t + dt (dt of either sign); Rotating mode in `n_magnus` CF4 steps.
    pub fn advance(&mut self, dt: f64, n_magnus: usize) {
        let (mut psi, mut work) = (std::mem::take(&mut self.psi), std::mem::replace(&mut self.work, Work::new(0)));
        self.propagate(&mut psi, self.t, dt, n_magnus, &mut work);
        (self.psi, self.work) = (psi, work);
        self.t += dt;
    }

    /// N(t + dt) from a copy of the state (the run itself is unchanged).
    pub fn n_shifted(&self, dt: f64, n_magnus: usize) -> f64 {
        let mut psi = self.psi.clone();
        let mut work = Work::new(psi.len());
        self.propagate(&mut psi, self.t, dt, n_magnus, &mut work);
        let m = match self.mode {
            Mode::Lab => scar_direction(self.phi + self.h * (self.t + dt)),
            Mode::Rotating => scar_direction(self.phi),
        };
        let b = site_bloch(&psi, self.l);
        (0..self.l).map(|j| 0.5 * (1.0 - m[0] * b[0][j] - m[1] * b[1][j] - m[2] * b[2][j])).sum()
    }

    /// dN/dt from N at t ± δ, t ± 2δ (fourth-order centred difference).
    pub fn dn_dt_numeric(&self, delta: f64, n_magnus: usize) -> f64 {
        let f = |s: f64| self.n_shifted(s * delta, n_magnus);
        (-f(2.0) + 8.0 * f(1.0) - 8.0 * f(-1.0) + f(-2.0)) / (12.0 * delta)
    }

    /// Scar direction m̂ in the frame of the state at the current time (fixed at m̂(0) in the rotating frame).
    pub fn axis(&self) -> V3 {
        match self.mode {
            Mode::Lab => scar_direction(self.phi + self.h * self.t),
            Mode::Rotating => scar_direction(self.phi),
        }
    }

    /// Scar direction in the frame of the state, and the lab (λ = 1) dressings in that frame, at the current time.
    fn measurement_frame(&self) -> (V3, Vec<Dressing>) {
        let dress = match self.mode {
            Mode::Lab => self.dress.clone(),
            Mode::Rotating => self.dress.iter().map(|d| d.rotated_z(-self.h * self.t)).collect(),
        };
        (self.axis(), dress)
    }

    /// Flip parity pulse ψ ← (−1)^N ψ = Π_j (m̂·σ_j) ψ about the current m̂ (a π rotation of every spin about m̂, up to
    /// the phase i^L). N, every n_j and ⟨R_j⟩ are unchanged; the q = ±1 parts of H change sign under it, so P_lin, P_c1
    /// and D_lin change sign and P_c2 is unchanged. Applying it twice restores ψ.
    pub fn flip_parity(&mut self) {
        let m = self.axis();
        let u = |r: usize, s: usize| -> Amp {
            let mut acc = [0.0; 2];
            for (al, &x) in m.iter().enumerate() {
                let p = pauli(al, r, s);
                acc[0] += x * p[0];
                acc[1] += x * p[1];
            }
            acc
        };
        let u = [[u(0, 0), u(0, 1)], [u(1, 0), u(1, 1)]];
        for j in 0..self.l {
            let bit = 1usize << j;
            for s in (0..self.psi.len()).filter(|s| s & bit == 0) {
                let (up, down) = (self.psi[s], self.psi[s | bit]);
                for (r, i) in [(0, s), (1, s | bit)] {
                    let (x, y) = (cmul(u[r][0], up), cmul(u[r][1], down));
                    self.psi[i] = [x[0] + y[0], x[1] + y[1]];
                }
            }
        }
    }

    pub fn measure(&self) -> Snapshot {
        let l = self.l;
        let (m, dress) = self.measurement_frame();
        let f = Frame::new(m);
        let bloch = site_bloch(&self.psi, l);
        let sites: Vec<V3> = (0..l).map(|j| [bloch[0][j], bloch[1][j], bloch[2][j]]).collect();
        let site = |j: usize| -> V3 { sites[j] };
        let n: Vec<f64> = (0..l).map(|j| 0.5 * (1.0 - dot(m, site(j)))).collect();
        let nout = outer_flip_number(m);
        let field = if self.mode == Mode::Lab { self.h } else { 0.0 };
        let mut snap = Snapshot {
            t: self.t,
            n,
            p: vec![0.0; l],
            p_lin: vec![0.0; l],
            p_c1: vec![0.0; l],
            p_c2: vec![0.0; l],
            disc_lin: vec![0.0; l],
            energy: 0.5 * field * bloch[2].iter().sum::<f64>(),
            norm: norm(&self.psi),
            bloch,
        };
        for j in 0..l {
            let rho = singlet_outer_dm(&self.psi, l, j);
            let parts = split(&dress[j], &f);
            let pj: f64 = (0..4).map(|o| rho[o][o][0]).sum();
            snap.p[j] = pj;
            let k = |d: &Dressing| trace_product(&i_commutator(&d.scaled(self.lambda).matrix(), &nout), &rho);
            snap.p_lin[j] = k(&parts.lin);
            snap.p_c1[j] = k(&parts.c1);
            snap.p_c2[j] = k(&parts.c2);
            let [sl, _, _, sr] = bond_sites(l, j);
            let d = &dress[j];
            snap.disc_lin[j] = self.lambda * pj * (dot(cross(d.a, m), site(sr)) + dot(cross(d.b, m), site(sl)));
            snap.energy += trace_product(&parts.scaled(self.lambda).matrix(), &rho);
        }
        snap
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Second order in λ: sectors of 1, 2, 3 flips about m̂ (h = 0)

/// Complex sparse matrix in compressed rows.
pub struct Csr {
    pub rows: usize,
    start: Vec<usize>,
    col: Vec<u32>,
    val: Vec<Amp>,
}

impl Csr {
    fn from_triplets(rows: usize, mut t: Vec<(u32, u32, Amp)>) -> Self {
        t.sort_unstable_by_key(|&(r, c, _)| (r, c));
        let mut start = vec![0usize; rows + 1];
        let (mut col, mut val): (Vec<u32>, Vec<Amp>) = (Vec::with_capacity(t.len()), Vec::with_capacity(t.len()));
        let mut last: Option<(u32, u32)> = None;
        for (r, c, v) in t {
            if last == Some((r, c)) {
                let x = val.last_mut().unwrap();
                x[0] += v[0];
                x[1] += v[1];
            } else {
                col.push(c);
                val.push(v);
                start[r as usize + 1] = col.len();
                last = Some((r, c));
            }
        }
        for r in 0..rows {
            start[r + 1] = start[r + 1].max(start[r]);
        }
        Csr { rows, start, col, val }
    }

    /// out += A x.
    fn apply_add(&self, x: &[Amp], out: &mut [Amp]) {
        for (r, o) in out.iter_mut().enumerate().take(self.rows) {
            for k in self.start[r]..self.start[r + 1] {
                let p = cmul(self.val[k], x[self.col[k] as usize]);
                o[0] += p[0];
                o[1] += p[1];
            }
        }
    }

    /// Largest row sum of |A_rc|.
    fn row_norm(&self) -> f64 {
        (0..self.rows)
            .map(|r| (self.start[r]..self.start[r + 1]).map(|k| self.val[k][0].hypot(self.val[k][1])).sum::<f64>())
            .fold(0.0, f64::max)
    }
}

/// Bit masks of n flipped spins out of l, in increasing order, and their index.
pub fn sector(l: usize, n: usize) -> (Vec<u64>, HashMap<u64, u32>) {
    let mut states = Vec::new();
    match n {
        0 => states.push(0u64),
        1 => states.extend((0..l).map(|i| 1u64 << i)),
        2 => {
            for i in 0..l {
                for j in i + 1..l {
                    states.push(1u64 << i | 1u64 << j);
                }
            }
        }
        3 => {
            for i in 0..l {
                for j in i + 1..l {
                    for k in j + 1..l {
                        states.push(1u64 << i | 1u64 << j | 1u64 << k);
                    }
                }
            }
        }
        _ => panic!("sectors 0 … 3 only"),
    }
    let index = states.iter().enumerate().map(|(i, &s)| (s, i as u32)).collect();
    (states, index)
}

/// ⟨out|R_{j,j+1} ⊗ X|s⟩ for a basis state s (bits about m̂): the targets (state, amplitude).
pub fn bond_targets(l: usize, j: usize, x: &Mat4, s: u64) -> Vec<(u64, Amp)> {
    let [sl, s0, s1, sr] = bond_sites(l, j);
    let bit = |p: usize| ((s >> p) & 1) as usize;
    let (m0, m1) = (bit(s0), bit(s1));
    if m0 == m1 {
        return Vec::new(); // triplet: R = 0
    }
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    // ⟨s|in⟩: |s⟩ = (|0_j 1_{j+1}⟩ − |1_j 0_{j+1}⟩)/√2
    let r_in = if m0 == 0 { inv } else { -inv };
    let o = bit(sl) + 2 * bit(sr);
    let clear = s & !(1u64 << sl | 1u64 << s0 | 1u64 << s1 | 1u64 << sr);
    let mut out = Vec::with_capacity(8);
    for o2 in 0..4 {
        let v = x[o2][o];
        if v[0] == 0.0 && v[1] == 0.0 {
            continue;
        }
        let outer = clear | ((o2 & 1) as u64) << sl | ((o2 >> 1) as u64) << sr;
        out.push((outer | 1u64 << s1, [v[0] * r_in * inv, v[1] * r_in * inv]));
        out.push((outer | 1u64 << s0, [-v[0] * r_in * inv, -v[1] * r_in * inv]));
    }
    out
}

/// One (L, φ) of the perturbative calculation: H₀ in the sectors of 1, 2, 3 flips, V from 1 flip to 2 and 3 flips.
pub struct Pert {
    pub l: usize,
    h0: [Csr; 3],
    /// (bond, source in sector 1, target sector 2 or 3, target index, amplitude)
    v: Vec<(u32, u32, u8, u32, Amp)>,
    v21: Csr,
    v31: Csr,
    bound: f64,
    /// max |⟨0 flips|V|1 flip⟩| and max |q-violation of H₀| (both 0 up to round-off).
    pub checks: (f64, f64),
}

impl Pert {
    /// `dress`: lab dressings of every bond; m̂ the scar direction (fixed, h = 0).
    pub fn new(dress: &[Dressing], m: V3) -> Self {
        let l = dress.len();
        assert!((4..=64).contains(&l));
        let f = Frame::new(m);
        let (h0m, vm): (Vec<Mat4>, Vec<Mat4>) = dress
            .iter()
            .map(|d| {
                let p = split_frame(&d.to_frame(&f));
                (p.q0.matrix(), p.flips().matrix())
            })
            .unzip();
        let sectors: Vec<(Vec<u64>, HashMap<u64, u32>)> = (0..4).map(|n| sector(l, n)).collect();
        let mut q_viol = 0.0f64;
        let h0 = [1, 2, 3].map(|n| {
            let (states, index) = &sectors[n];
            let mut t = Vec::new();
            for (c, &s) in states.iter().enumerate() {
                for (j, x) in h0m.iter().enumerate() {
                    for (u, v) in bond_targets(l, j, x, s) {
                        match index.get(&u) {
                            Some(&r) => t.push((r, c as u32, v)),
                            None => q_viol = q_viol.max(v[0].hypot(v[1])),
                        }
                    }
                }
            }
            Csr::from_triplets(states.len(), t)
        });
        let mut v = Vec::new();
        let mut down = 0.0f64;
        let (mut t21, mut t31) = (Vec::new(), Vec::new());
        for (c, &s) in sectors[1].0.iter().enumerate() {
            for (j, x) in vm.iter().enumerate() {
                for (u, a) in bond_targets(l, j, x, s) {
                    match u.count_ones() {
                        2 => {
                            let r = sectors[2].1[&u];
                            v.push((j as u32, c as u32, 2u8, r, a));
                            t21.push((r, c as u32, a));
                        }
                        3 => {
                            let r = sectors[3].1[&u];
                            v.push((j as u32, c as u32, 3u8, r, a));
                            t31.push((r, c as u32, a));
                        }
                        _ => down = down.max(a[0].hypot(a[1])),
                    }
                }
            }
        }
        let v21 = Csr::from_triplets(sectors[2].0.len(), t21);
        let v31 = Csr::from_triplets(sectors[3].0.len(), t31);
        let vn = v21.row_norm().max(v31.row_norm());
        let bound = h0.iter().map(Csr::row_norm).fold(0.0, f64::max) + vn;
        // the sector-0 component of V|1 flip⟩ (must vanish: V annihilates the tower state)
        Pert { l, h0, v, v21, v31, bound, checks: (down, q_viol) }
    }

    pub fn sector_sizes(&self) -> [usize; 3] {
        [self.h0[0].rows, self.h0[1].rows, self.h0[2].rows]
    }

    /// out = H_aug y with H_aug = [[H₁, 0, 0], [V₂₁, H₂, 0], [V₃₁, 0, H₃]].
    fn apply(&self, y: &[Vec<Amp>; 3], out: &mut [Vec<Amp>; 3]) {
        for (o, (h, x)) in out.iter_mut().zip(self.h0.iter().zip(y)) {
            o.iter_mut().for_each(|a| *a = [0.0; 2]);
            h.apply_add(x, o);
        }
        self.v21.apply_add(&y[0], &mut out[1]);
        self.v31.apply_add(&y[0], &mut out[2]);
    }

    /// Initial (y₁, y₂, y₃) = (|k⟩, 0, 0).
    pub fn initial(&self, kick: usize) -> [Vec<Amp>; 3] {
        let [n1, n2, n3] = self.sector_sizes();
        let mut y = [vec![[0.0; 2]; n1], vec![[0.0; 2]; n2], vec![[0.0; 2]; n3]];
        y[0][kick] = [1.0, 0.0]; // sector 1 is ordered by the flipped site
        y
    }

    /// y ← e^{−iH_aug τ} y (Taylor to round-off).
    pub fn advance(&self, y: &mut [Vec<Amp>; 3], tau: f64) {
        let n_sub = (self.bound * tau.abs() / SUBSTEP_NORM).ceil().max(1.0) as usize;
        let tau = tau / n_sub as f64;
        let mut term = y.clone();
        let mut tmp = y.clone();
        for _ in 0..n_sub {
            for (t, x) in term.iter_mut().zip(y.iter()) {
                t.copy_from_slice(x);
            }
            for order in 1..=80 {
                self.apply(&term, &mut tmp);
                let f = tau / order as f64;
                let mut size = 0.0;
                for b in 0..3 {
                    for ((t, hx), p) in term[b].iter_mut().zip(&tmp[b]).zip(y[b].iter_mut()) {
                        *t = [hx[1] * f, -hx[0] * f];
                        p[0] += t[0];
                        p[1] += t[1];
                        size += t[0] * t[0] + t[1] * t[1];
                    }
                }
                if size <= 1e-34 {
                    break;
                }
                assert!(order < 80, "Taylor series did not converge");
            }
        }
    }

    /// (N₂, dN₂/dt, ‖y₁‖², ‖y₂‖², ‖y₃‖²) and the second-order production per bond P_j⁽²⁾ (Σ_j = dN₂/dt).
    pub fn measure(&self, y: &[Vec<Amp>; 3]) -> ([f64; 5], Vec<f64>) {
        let w: Vec<f64> = y.iter().map(|v| v.iter().map(|a| a[0] * a[0] + a[1] * a[1]).sum()).collect();
        let mut pj = vec![0.0; self.l];
        for &(j, c, sec, r, a) in &self.v {
            // −2 Im[conj(a y1_c) · y_r] × (n − 1)
            let vy = cmul(a, y[0][c as usize]);
            let z = cconj_mul(vy, y[sec as usize - 1][r as usize]);
            pj[j as usize] -= 2.0 * (sec as f64 - 1.0) * z[1];
        }
        let dn2: f64 = pj.iter().sum();
        ([w[1] + 2.0 * w[2], dn2, w[0], w[1], w[2]], pj)
    }
}

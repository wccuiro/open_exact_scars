//! Flip-conserving (λ = 0) dynamics in the sectors of N = 1 and N = 2 flips at h ≠ 0 (binary `magnon_h1`, tests
//! `tests/magnon_h1.rs`).
//!
//! Same model and frame as `flip_production` at λ = 0, `Mode::Rotating`: ψ_rot = e^{ihSᶻt} ψ, m̂ = m̂(φ) fixed, the
//! couplings rotate (D → D.rotated_z(−ht)), and H_rot(t) = Σ_j R_{j,j+1} ⊗ D_j^{q=0}(t) with D_j^{q=0} the charge-0
//! part about m̂(φ) in frame components (z′ = m̂): the z′ components of a and b, c′_{z′z′}, and the trace and
//! antisymmetric parts of the transverse block M of c′. All of them, including the two-body terms on the outer sites,
//! are kept, so the N = 2 sector is the exact interacting problem. H_rot(t) conserves N exactly; it is built here in
//! the basis of flip masks about m̂ (bit j = 1: site j flipped, as `flip_production::Pert`).
//!
//! Time dependence. rotated_z(−θ) is a trigonometric polynomial of degree ≤ 2 in θ = ht (a, b linear, c quadratic),
//! so H_rot(t) = Σ_k f_k(ht) H_k with f = (1, cos, sin, cos 2·, sin 2·). The H_k are the exact Fourier components,
//! taken from eight equally spaced angles (exact for degree ≤ 2). Period T = 2π/h.
//!
//! Time stepping: the commutator-free fourth-order Magnus scheme of `flip_production::Run` (same nodes and weights),
//! each exponential a Taylor series summed to round-off. At h = 0 a single exponential of the static H.
//!
//! Observables in the sector basis: n_j = Σ_{s ∋ j} |ψ_s|² (= (1 − m̂·⟨σ_j⟩)/2), R_j = ⟨R_{j,j+1}⟩ =
//! ½ Σ |ψ_{s(j=0, j+1=1)} − ψ_{s(j=1, j+1=0)}|² over the other sites (R is SU(2) invariant, so the frame does not
//! matter). Uniform couplings, N = 1: every outer pair is unflipped, so D_j^{q=0} acts as the scalar
//! g(θ) = (a + b)·m̂(φ + θ) + m̂(φ + θ)ᵀ c m̂(φ + θ) and H_rot(t) = g(ht) Σ_j R_{j,j+1}.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::flip_production::{
    bond_targets, scar_direction, sector, split_frame, Dressing, Frame, Mat4, CF4_C1, CF4_C2, CF4_W_EARLY, CF4_W_LATE,
};
use crate::trajectory::Amp;

/// Number of Fourier components of H_rot(t).
pub const NC: usize = 5;
const SUBSTEP_NORM: f64 = 4.0;
const TWO_PI: f64 = 2.0 * std::f64::consts::PI;

/// f_k(θ) = (1, cos θ, sin θ, cos 2θ, sin 2θ).
pub fn fourier_basis(theta: f64) -> [f64; NC] {
    [1.0, theta.cos(), theta.sin(), (2.0 * theta).cos(), (2.0 * theta).sin()]
}

#[inline]
fn cmul(a: Amp, b: Amp) -> Amp {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn abs2(a: Amp) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}

/// Frame (z′ = m̂(φ)) q = 0 matrices of every bond after the rotation of the couplings by −θ.
pub fn q0_matrices(dress: &[Dressing], phi: f64, theta: f64) -> Vec<Mat4> {
    let f = Frame::new(scar_direction(phi));
    dress.iter().map(|d| split_frame(&d.rotated_z(-theta).to_frame(&f)).q0.matrix()).collect()
}

/// The 4 × 4 identity on the outer pair (R_{j,j+1} ⊗ 1).
pub fn identity4() -> Mat4 {
    let mut m = [[[0.0; 2]; 4]; 4];
    for (o, row) in m.iter_mut().enumerate() {
        row[o] = [1.0, 0.0];
    }
    m
}

/// H_rot(t) restricted to the sector of n flips about m̂(φ).
pub struct MagnonSector {
    pub l: usize,
    pub n: usize,
    pub h: f64,
    pub phi: f64,
    /// Flip masks in the order of `flip_production::sector` (n = 2: (i, j), i < j, lexicographic).
    pub states: Vec<u64>,
    pub index: HashMap<u64, u32>,
    start: Vec<usize>,
    col: Vec<u32>,
    val: Vec<[Amp; NC]>,
    /// Largest amplitude of H_k leaving the sector (0 up to round-off).
    pub leak: f64,
}

impl MagnonSector {
    /// `dress`: lab dressings of every bond (`flip_production::bond_dressings`).
    pub fn new(dress: &[Dressing], h: f64, phi: f64, n: usize) -> Self {
        let l = dress.len();
        assert!((4..=64).contains(&l) && (n == 1 || n == 2));
        // Fourier components from 8 equally spaced angles
        let samples: Vec<(f64, Vec<Mat4>)> = (0..8)
            .map(|s| {
                let th = TWO_PI * s as f64 / 8.0;
                (th, q0_matrices(dress, phi, th))
            })
            .collect();
        let comps: Vec<Vec<Mat4>> = (0..NC)
            .map(|k| {
                let w0 = if k == 0 { 1.0 / 8.0 } else { 2.0 / 8.0 };
                (0..l)
                    .map(|j| {
                        let mut m = [[[0.0; 2]; 4]; 4];
                        for (th, mats) in &samples {
                            let w = w0 * fourier_basis(*th)[k];
                            for r in 0..4 {
                                for c in 0..4 {
                                    m[r][c][0] += w * mats[j][r][c][0];
                                    m[r][c][1] += w * mats[j][r][c][1];
                                }
                            }
                        }
                        m
                    })
                    .collect()
            })
            .collect();
        Self::from_components(l, h, phi, n, &comps)
    }

    /// Σ_j R_{j,j+1} restricted to the sector (static, h = 0).
    pub fn sum_r(l: usize, n: usize) -> Self {
        let id = identity4();
        let mut comps = vec![vec![[[[0.0; 2]; 4]; 4]; l]; NC];
        comps[0] = vec![id; l];
        Self::from_components(l, 0.0, 0.0, n, &comps)
    }

    fn from_components(l: usize, h: f64, phi: f64, n: usize, comps: &[Vec<Mat4>]) -> Self {
        let (states, index) = sector(l, n);
        let mut trip: Vec<(u32, u32, usize, Amp)> = Vec::new();
        let mut leak = 0.0f64;
        for (c, &s) in states.iter().enumerate() {
            for (k, comp) in comps.iter().enumerate() {
                for (j, x) in comp.iter().enumerate() {
                    for (u, v) in bond_targets(l, j, x, s) {
                        match index.get(&u) {
                            Some(&r) => trip.push((r, c as u32, k, v)),
                            None => leak = leak.max(v[0].hypot(v[1])),
                        }
                    }
                }
            }
        }
        trip.sort_unstable_by_key(|&(r, c, _, _)| (r, c));
        let rows = states.len();
        let mut start = vec![0usize; rows + 1];
        let (mut col, mut val): (Vec<u32>, Vec<[Amp; NC]>) = (Vec::new(), Vec::new());
        let mut last = None;
        for (r, c, k, v) in trip {
            if last != Some((r, c)) {
                col.push(c);
                val.push([[0.0; 2]; NC]);
                last = Some((r, c));
            }
            start[r as usize + 1] = col.len();
            let x = &mut val.last_mut().unwrap()[k];
            x[0] += v[0];
            x[1] += v[1];
        }
        for r in 0..rows {
            start[r + 1] = start[r + 1].max(start[r]);
        }
        MagnonSector { l, n, h, phi, states, index, start, col, val, leak }
    }

    pub fn dim(&self) -> usize {
        self.states.len()
    }

    /// f(ht): the coefficients of the H_k at time t.
    pub fn coeffs(&self, t: f64) -> [f64; NC] {
        fourier_basis(self.h * t)
    }

    /// Matrix values of Σ_k g_k H_k.
    pub fn values(&self, g: &[f64; NC]) -> Vec<Amp> {
        self.val
            .iter()
            .map(|v| {
                let mut a = [0.0; 2];
                for k in 0..NC {
                    a[0] += g[k] * v[k][0];
                    a[1] += g[k] * v[k][1];
                }
                a
            })
            .collect()
    }

    /// out = A x for the matrix with the given values.
    pub fn apply(&self, vals: &[Amp], x: &[Amp], out: &mut [Amp]) {
        for (r, o) in out.iter_mut().enumerate() {
            let mut acc = [0.0; 2];
            for i in self.start[r]..self.start[r + 1] {
                let p = cmul(vals[i], x[self.col[i] as usize]);
                acc[0] += p[0];
                acc[1] += p[1];
            }
            *o = acc;
        }
    }

    /// Largest row sum of |A_rc| (bounds the spectral radius).
    pub fn row_norm(&self, vals: &[Amp]) -> f64 {
        (0..self.dim())
            .map(|r| (self.start[r]..self.start[r + 1]).map(|i| vals[i][0].hypot(vals[i][1])).sum::<f64>())
            .fold(0.0, f64::max)
    }

    /// Dense matrix [row][col] of Σ_k g_k H_k.
    pub fn dense(&self, g: &[f64; NC]) -> Vec<Vec<Amp>> {
        let vals = self.values(g);
        let mut m = vec![vec![[0.0; 2]; self.dim()]; self.dim()];
        for (r, row) in m.iter_mut().enumerate() {
            for i in self.start[r]..self.start[r + 1] {
                row[self.col[i] as usize] = vals[i];
            }
        }
        m
    }

    /// psi ← e^{−iAτ} psi, Taylor series summed to round-off in substeps.
    fn expm(&self, vals: &[Amp], psi: &mut [Amp], tau: f64) {
        let bound = self.row_norm(vals);
        let n_sub = (bound * tau.abs() / SUBSTEP_NORM).ceil().max(1.0) as usize;
        let tau = tau / n_sub as f64;
        let mut term = psi.to_vec();
        let mut tmp = psi.to_vec();
        for _ in 0..n_sub {
            term.copy_from_slice(psi);
            for order in 1..=80 {
                self.apply(vals, &term, &mut tmp);
                let f = tau / order as f64;
                let mut size = 0.0;
                for ((t, hx), p) in term.iter_mut().zip(&tmp).zip(psi.iter_mut()) {
                    *t = [hx[1] * f, -hx[0] * f];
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

    /// psi(t0) → psi(t0 + dt) in `n_magnus` CF4 steps (one exponential if h = 0).
    pub fn evolve(&self, psi: &mut [Amp], t0: f64, dt: f64, n_magnus: usize) {
        if self.h == 0.0 {
            let vals = self.values(&self.coeffs(0.0));
            self.expm(&vals, psi, dt);
            return;
        }
        let delta = dt / n_magnus as f64;
        for s in 0..n_magnus {
            let ts = t0 + s as f64 * delta;
            let (f1, f2) = (self.coeffs(ts + CF4_C1 * delta), self.coeffs(ts + CF4_C2 * delta));
            for (w1, w2) in [(CF4_W_EARLY, CF4_W_LATE), (CF4_W_LATE, CF4_W_EARLY)] {
                let mut g = [0.0; NC];
                for k in 0..NC {
                    g[k] = w1 * f1[k] + w2 * f2[k];
                }
                let vals = self.values(&g);
                self.expm(&vals, psi, delta / 2.0);
            }
        }
    }

    /// Floquet monodromy U_F = U(T, 0), T = 2π/h, from `n_steps` CF4 steps; columns[c] = U_F |c⟩.
    pub fn monodromy(&self, n_steps: usize) -> Vec<Vec<Amp>> {
        assert!(self.h != 0.0);
        let period = TWO_PI / self.h;
        (0..self.dim())
            .into_par_iter()
            .map(|c| {
                let mut psi = vec![[0.0; 2]; self.dim()];
                psi[c] = [1.0, 0.0];
                self.evolve(&mut psi, 0.0, period, n_steps);
                psi
            })
            .collect()
    }

    /// Basis state with the given flipped sites.
    pub fn localized(&self, sites: &[usize]) -> Vec<Amp> {
        let mask = sites.iter().fold(0u64, |m, &s| m | 1u64 << s);
        let mut psi = vec![[0.0; 2]; self.dim()];
        psi[self.index[&mask] as usize] = [1.0, 0.0];
        psi
    }

    /// n_j for every site.
    pub fn occupations(&self, psi: &[Amp]) -> Vec<f64> {
        let mut n = vec![0.0; self.l];
        for (&s, a) in self.states.iter().zip(psi) {
            let w = abs2(*a);
            let mut m = s;
            while m != 0 {
                n[m.trailing_zeros() as usize] += w;
                m &= m - 1;
            }
        }
        n
    }

    /// R_j = ⟨R_{j,j+1}⟩ for every bond.
    pub fn singlets(&self, psi: &[Amp]) -> Vec<f64> {
        let l = self.l;
        let mut r = vec![0.0; l];
        for (i, &s) in self.states.iter().enumerate() {
            for (j, rj) in r.iter_mut().enumerate() {
                let (b0, b1) = (1u64 << j, 1u64 << ((j + 1) % l));
                if s & b0 != 0 && s & b1 == 0 {
                    let u = self.index[&(s ^ b0 ^ b1)] as usize;
                    let d = [psi[u][0] - psi[i][0], psi[u][1] - psi[i][1]];
                    *rj += 0.5 * abs2(d);
                }
            }
        }
        r
    }

    /// Σ_s |ψ_s|⁴.
    pub fn ipr(&self, psi: &[Amp]) -> f64 {
        psi.iter().map(|a| abs2(*a).powi(2)).sum()
    }

    /// N = 2: distribution of the ring distance d = 1 … L/2 between the two flips.
    pub fn pair_distances(&self, psi: &[Amp]) -> Vec<f64> {
        assert_eq!(self.n, 2);
        let l = self.l;
        let mut p = vec![0.0; l / 2 + 1];
        for (&s, a) in self.states.iter().zip(psi) {
            let i = s.trailing_zeros() as usize;
            let j = 63 - s.leading_zeros() as usize;
            let d = (j - i).min(l - (j - i));
            p[d] += abs2(*a);
        }
        p
    }
}

pub fn norm(psi: &[Amp]) -> f64 {
    psi.iter().map(|a| abs2(*a)).sum::<f64>().sqrt()
}

/// ‖U†U − 1‖_F of a matrix given by columns.
pub fn unitarity_defect(cols: &[Vec<Amp>]) -> f64 {
    let n = cols.len();
    (0..n)
        .into_par_iter()
        .map(|a| {
            let mut s = 0.0;
            for b in 0..n {
                let mut z = [0.0; 2];
                for (x, y) in cols[a].iter().zip(&cols[b]) {
                    // conj(x) y
                    z[0] += x[0] * y[0] + x[1] * y[1];
                    z[1] += x[0] * y[1] - x[1] * y[0];
                }
                if a == b {
                    z[0] -= 1.0;
                }
                s += abs2(z);
            }
            s
        })
        .sum::<f64>()
        .sqrt()
}

/// Writes a complex128 matrix (rows × cols, entry(r, c)) as a NumPy .npy file.
pub fn write_npy_c128(path: &Path, rows: usize, cols: usize, entry: impl Fn(usize, usize) -> Amp) {
    let mut header = format!("{{'descr': '<c16', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut w = BufWriter::new(File::create(path).unwrap());
    w.write_all(b"\x93NUMPY\x01\x00").unwrap();
    w.write_all(&(header.len() as u16).to_le_bytes()).unwrap();
    w.write_all(header.as_bytes()).unwrap();
    for r in 0..rows {
        for c in 0..cols {
            let z = entry(r, c);
            w.write_all(&z[0].to_le_bytes()).unwrap();
            w.write_all(&z[1].to_le_bytes()).unwrap();
        }
    }
}

//! Single-flip ("magnon") excitations above a uniform product state |n̂⟩^⊗L of the tower, for H_I alone (h = 0,
//! D = 0); binary `quasiparticle`, tests `tests/quasiparticle.rs`.
//!
//! Frame. The background spin points along n̂; e_z' = −n̂, e_x' ⟂ n̂ (the part of ẑ orthogonal to n̂, or x̂ if n̂ ∥ ẑ),
//! e_y' = e_z' × e_x'. Local basis |↓'⟩ = |n̂⟩, |↑'⟩ = (e_x'·σ)|n̂⟩, so σ^{x'}|↓'⟩ = |↑'⟩, σ^{y'}|↓'⟩ = −i|↑'⟩,
//! σ^{z'}|↓'⟩ = −|↓'⟩. For n̂ = −ẑ this is |↑'⟩ = S⁺|↓⟩; for n̂ = −x̂ it is |↑'⟩ = σᶻ|−⟩ = |+⟩. A one-magnon state is
//! |ψ⟩ = Σ_m ψ_m |m⟩', |m⟩' = site m flipped to |↑'⟩.
//!
//! Bond amplitudes. On a one-magnon state the bond term R_{j,j+1} ⊗ D_j (D_j the dressing on sites j − 1, j + 2, both
//! in |↓'⟩) gives s_j |s⟩_{j,j+1} ⊗ D_j|↓'↓'⟩, s_j = (ψ_j − ψ_{j+1})/√2, with w = e_x' − i e_y' and C_j[α][β] the c of
//! bond j (σ^β_{j−1} R σ^α_{j+2}):
//!   D_j|↓'↓'⟩ = g_j |↓'↓'⟩ + A^R_j |↓'↑'⟩ + A^L_j |↑'↓'⟩ + A^{LR}_j |↑'↑'⟩      (site j − 1 first)
//!   g_j    = (a + b)·n̂ + n̂ᵀ C_j n̂                     stays in the one-magnon sector
//!   A^R_j  = w·a − wᵀ C_j e_z',  A^L_j = w·b − e_z'ᵀ C_j w    → two magnons
//!   A^{LR}_j = wᵀ C_j w                               → three magnons
//! For n̂ = −ẑ: g = c_zz − a_z − b_z, A^R = (a_x − c_xz) − i(a_y − c_yz), A^L = (b_x − c_zx) − i(b_y − c_zy),
//! A^{LR} = c_xx − c_yy − i(c_xy + c_yx). Moments (`analytic_moments`, valid for L ≥ 7):
//!   P₁HP₁ = Σ_j (g_j/2)(|j⟩ − |j+1⟩)(⟨j| − ⟨j+1|),  ⟨H⟩ = Σ_j g_j |s_j|²
//!   ‖P₂Hψ‖² = ½ Σ_p [ |A^L_{p+1} s_{p+1} − A^R_{p−1} s_{p−1}|² + |A^R_p s_p − A^L_{p+1} s_{p+1}|² ]   (pairs at d = 1, 2)
//!   ‖P₃Hψ‖² = Σ_j |A^{LR}_j|² |s_j|²
//! Uniform couplings, |k⟩: ε(k) = g(1 − cos k), ΔE² = ½(1 − cos k)[|A^R − A^L e^{2ik}|² + |A^R − A^L e^{ik}|²]
//! + |A^{LR}|²(1 − cos k).

use rayon::prelude::*;

use crate::model::Params;
use crate::speed_limit::inner;
use crate::trajectory::{Amp, Hamiltonian};

type C = [f64; 2];

fn cmul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}
fn cconj(a: C) -> C {
    [a[0], -a[1]]
}
fn cabs2(a: C) -> f64 {
    a[0] * a[0] + a[1] * a[1]
}
fn csub(a: C, b: C) -> C {
    [a[0] - b[0], a[1] - b[1]]
}
fn cscale(a: C, s: f64) -> C {
    [a[0] * s, a[1] * s]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// Local frame of the background |n̂⟩ (see the module docs).
#[derive(Clone, Debug)]
pub struct Frame {
    pub n: [f64; 3],
    pub ex: [f64; 3],
    pub ey: [f64; 3],
    pub ez: [f64; 3],
    /// u = [|↑'⟩ |↓'⟩] in the (↑, ↓) basis: u[row][col], column 0 = |↑'⟩.
    pub u: [[C; 2]; 2],
}

impl Frame {
    pub fn new(n: [f64; 3]) -> Self {
        let nn = dot(n, n).sqrt();
        let n = n.map(|x| x / nn);
        let ez = n.map(|x| -x);
        // e_x': ẑ minus its n̂ component, or x̂ if n̂ ∥ ẑ
        let zp = [-n[2] * n[0], -n[2] * n[1], 1.0 - n[2] * n[2]];
        let zn = dot(zp, zp).sqrt();
        let ex = if zn > 1e-8 { zp.map(|x| x / zn) } else { [1.0, 0.0, 0.0] };
        let ey = cross(ez, ex);
        // |n̂⟩ = cos(θ/2)|↑⟩ + e^{iφ} sin(θ/2)|↓⟩
        let theta = n[2].clamp(-1.0, 1.0).acos();
        let phi = n[1].atan2(n[0]);
        let down = [[(theta / 2.0).cos(), 0.0], [(theta / 2.0).sin() * phi.cos(), (theta / 2.0).sin() * phi.sin()]];
        // (e·σ) = [[e_z, e_x − i e_y], [e_x + i e_y, −e_z]]
        let m = [[[ex[2], 0.0], [ex[0], -ex[1]]], [[ex[0], ex[1]], [-ex[2], 0.0]]];
        let up = [0, 1].map(|r| {
            let a = cmul(m[r][0], down[0]);
            let b = cmul(m[r][1], down[1]);
            [a[0] + b[0], a[1] + b[1]]
        });
        let u = [[up[0], down[0]], [up[1], down[1]]];
        Frame { n, ex, ey, ez, u }
    }

    /// Equatorial background n̂(φ) = (−cos φ, −sin φ, 0): the scar state |−⟩^⊗L precessed to phase φ (h t = φ).
    pub fn equatorial(phi: f64) -> Self {
        Self::new([-phi.cos(), -phi.sin(), 0.0])
    }

    /// w = e_x' − i e_y'.
    pub fn w(&self) -> [C; 3] {
        [0, 1, 2].map(|a| [self.ex[a], -self.ey[a]])
    }
}

/// (u^{⊗L})ψ, or (u†^{⊗L})ψ with `dagger` (frame basis → computational basis, and back).
pub fn rotate(psi: &[Amp], l: usize, frame: &Frame, dagger: bool) -> Vec<Amp> {
    let mut m = frame.u;
    if dagger {
        m = [[cconj(frame.u[0][0]), cconj(frame.u[1][0])], [cconj(frame.u[0][1]), cconj(frame.u[1][1])]];
    }
    let mut v = psi.to_vec();
    for j in 0..l {
        let bit = 1usize << j;
        let chunk = bit << 1;
        v.par_chunks_mut(chunk).for_each(|c| {
            for s in 0..bit {
                let (a0, a1) = (c[s], c[s | bit]);
                let n0 = cmul(m[0][0], a0);
                let n0b = cmul(m[0][1], a1);
                let n1 = cmul(m[1][0], a0);
                let n1b = cmul(m[1][1], a1);
                c[s] = [n0[0] + n0b[0], n0[1] + n0b[1]];
                c[s | bit] = [n1[0] + n1b[0], n1[1] + n1b[1]];
            }
        });
    }
    v
}

/// Index of the frame basis state with magnons (|↑'⟩, bit 0) exactly on `sites`, all other sites |↓'⟩ (bit 1).
pub fn flips_index(l: usize, sites: &[usize]) -> usize {
    let mut s = (1usize << l) - 1;
    for &j in sites {
        s &= !(1 << j);
    }
    s
}

/// The background |n̂⟩^⊗L.
pub fn background(l: usize, frame: &Frame) -> Vec<Amp> {
    let mut v = vec![[0.0; 2]; 1 << l];
    v[flips_index(l, &[])] = [1.0, 0.0];
    rotate(&v, l, frame, false)
}

/// Σ_m ψ_m |m⟩' in the computational basis.
pub fn magnon_state(l: usize, frame: &Frame, psi1: &[C]) -> Vec<Amp> {
    let mut v = vec![[0.0; 2]; 1 << l];
    for (m, &a) in psi1.iter().enumerate() {
        v[flips_index(l, &[m])] = a;
    }
    rotate(&v, l, frame, false)
}

/// Plane wave |k⟩ = L^{−1/2} Σ_j e^{ikj} |j⟩', k = 2πm/L (one-magnon coefficients).
pub fn plane_wave(l: usize, m: usize) -> Vec<C> {
    let k = 2.0 * std::f64::consts::PI * m as f64 / l as f64;
    let a = 1.0 / (l as f64).sqrt();
    (0..l).map(|j| [a * (k * j as f64).cos(), a * (k * j as f64).sin()]).collect()
}

/// Weight of ψ in each magnon-number sector of the frame: out[n] = Σ_{s: n flips} |⟨s|'ψ⟩|², n = 0 … L.
pub fn sector_weights(psi: &[Amp], l: usize, frame: &Frame) -> Vec<f64> {
    let r = rotate(psi, l, frame, true);
    let mut w = vec![0.0; l + 1];
    for (s, a) in r.iter().enumerate() {
        w[l - s.count_ones() as usize] += cabs2(*a);
    }
    w
}

/// One-magnon amplitudes ⟨m|'ψ⟩.
pub fn one_magnon_amplitudes(psi: &[Amp], l: usize, frame: &Frame) -> Vec<C> {
    let r = rotate(psi, l, frame, true);
    (0..l).map(|m| r[flips_index(l, &[m])]).collect()
}

/// (g_j, A^R_j, A^L_j, A^{LR}_j) of every bond j (see the module docs).
#[derive(Clone, Copy, Debug)]
pub struct BondAmps {
    pub g: f64,
    pub ar: C,
    pub al: C,
    pub alr: C,
}

pub fn bond_amplitudes(p: &Params, frame: &Frame) -> Vec<BondAmps> {
    assert!(p.periodic && p.dm == [0.0; 3], "one-magnon formulas: periodic ring, D = 0");
    let w = frame.w();
    let (n, ez) = (frame.n, frame.ez);
    let cdot = |a: [f64; 3]| -> C { [0, 1, 2].iter().fold([0.0, 0.0], |s, &i| [s[0] + w[i][0] * a[i], s[1] + w[i][1] * a[i]]) };
    (0..p.l)
        .map(|j| {
            let c = p.c_bond.as_ref().map_or(&p.c, |cb| &cb[j]);
            let cv = |v: [f64; 3]| -> [f64; 3] { [0, 1, 2].map(|a| dot(c[a], v)) }; // C v
            let ctv = |v: [f64; 3]| -> [f64; 3] { [0, 1, 2].map(|b| (0..3).map(|a| v[a] * c[a][b]).sum()) }; // Cᵀ v
            let g = dot(p.a, n) + dot(p.b, n) + dot(n, cv(n));
            let ar = csub(cdot(p.a), cdot(cv(ez)));
            let al = csub(cdot(p.b), cdot(ctv(ez)));
            // wᵀ C w = Σ_{αβ} w_α C[α][β] w_β
            let mut alr = [0.0, 0.0];
            for a in 0..3 {
                for b in 0..3 {
                    let t = cscale(cmul(w[a], w[b]), c[a][b]);
                    alr = [alr[0] + t[0], alr[1] + t[1]];
                }
            }
            BondAmps { g, ar, al, alr }
        })
        .collect()
}

/// Analytic moments of H_I on a one-magnon state: ⟨H⟩, ‖P₁Hψ‖², ‖P₂Hψ‖², ‖P₃Hψ‖² (ψ normalized; L ≥ 7).
#[derive(Clone, Copy, Debug, Default)]
pub struct Moments {
    pub energy: f64,
    pub p1: f64,
    pub p2: f64,
    pub p3: f64,
}

impl Moments {
    pub fn h2(&self) -> f64 {
        self.p1 + self.p2 + self.p3
    }
    pub fn delta_e(&self) -> f64 {
        (self.h2() - self.energy * self.energy).max(0.0).sqrt()
    }
}

pub fn analytic_moments(amps: &[BondAmps], psi1: &[C]) -> Moments {
    let l = psi1.len();
    let s: Vec<C> = (0..l).map(|j| cscale(csub(psi1[j], psi1[(j + 1) % l]), std::f64::consts::FRAC_1_SQRT_2)).collect();
    let energy = (0..l).map(|j| amps[j].g * cabs2(s[j])).sum();
    let h1 = one_magnon_matrix(amps);
    let p1 = (0..l)
        .map(|m| {
            let v = (0..l).fold([0.0, 0.0], |acc, n| {
                let t = cscale(psi1[n], h1[m * l + n]);
                [acc[0] + t[0], acc[1] + t[1]]
            });
            cabs2(v)
        })
        .sum();
    let (prev, next) = (|p: usize| (p + l - 1) % l, |p: usize| (p + 1) % l);
    let p2 = 0.5
        * (0..l)
            .map(|p| {
                let d1 = csub(cmul(amps[next(p)].al, s[next(p)]), cmul(amps[prev(p)].ar, s[prev(p)]));
                let d2 = csub(cmul(amps[p].ar, s[p]), cmul(amps[next(p)].al, s[next(p)]));
                cabs2(d1) + cabs2(d2)
            })
            .sum::<f64>();
    let p3 = (0..l).map(|j| cabs2(amps[j].alr) * cabs2(s[j])).sum();
    Moments { energy, p1, p2, p3 }
}

/// P₁H_IP₁ (real symmetric L × L, row-major) from the bond amplitudes: Σ_j (g_j/2)(|j⟩ − |j+1⟩)(⟨j| − ⟨j+1|).
pub fn one_magnon_matrix(amps: &[BondAmps]) -> Vec<f64> {
    let l = amps.len();
    let mut h = vec![0.0; l * l];
    for (j, a) in amps.iter().enumerate() {
        let k = (j + 1) % l;
        h[j * l + j] += a.g / 2.0;
        h[k * l + k] += a.g / 2.0;
        h[j * l + k] -= a.g / 2.0;
        h[k * l + j] -= a.g / 2.0;
    }
    h
}

/// Uniform closed forms for |k⟩ (all bonds equal): (ε(k), ΔE(k)).
pub fn uniform_dispersion(a: &BondAmps, k: f64) -> (f64, f64) {
    let one = 1.0 - k.cos();
    let e1 = [k.cos(), k.sin()];
    let e2 = [(2.0 * k).cos(), (2.0 * k).sin()];
    let var = 0.5 * one * (cabs2(csub(a.ar, cmul(a.al, e2))) + cabs2(csub(a.ar, cmul(a.al, e1)))) + cabs2(a.alr) * one;
    (a.g * one, var.sqrt())
}

/// Numerical moments of H on ψ (normalized): ⟨H⟩ and the sector weights of Hψ in the frame.
pub fn numeric_moments(ham: &Hamiltonian, psi: &[Amp], frame: &Frame) -> (f64, Vec<f64>) {
    let mut hpsi = vec![[0.0; 2]; psi.len()];
    ham.apply(psi, &mut hpsi);
    (inner(psi, &hpsi)[0], sector_weights(&hpsi, ham.l, frame))
}

/// P₁H_IP₁ (complex L × L, re and im row-major) from the full Hamiltonian.
pub fn one_magnon_matrix_numeric(ham: &Hamiltonian, frame: &Frame) -> (Vec<f64>, Vec<f64>) {
    let l = ham.l;
    let (mut re, mut im) = (vec![0.0; l * l], vec![0.0; l * l]);
    for n in 0..l {
        let mut e = vec![[0.0; 2]; l];
        e[n] = [1.0, 0.0];
        let v = magnon_state(l, frame, &e);
        let mut hv = vec![[0.0; 2]; v.len()];
        ham.apply(&v, &mut hv);
        for (m, a) in one_magnon_amplitudes(&hv, l, frame).into_iter().enumerate() {
            re[m * l + n] = a[0];
            im[m * l + n] = a[1];
        }
    }
    (re, im)
}

/// H_I only: the variant's couplings with h = 0 and D = 0.
pub fn h_i_params(base: Params) -> Params {
    Params { h: 0.0, dm: [0.0; 3], ..base }
}

/// G(z) = Σ_i w_i/(z − θ_i) at z = ω + iη; A(ω) = −Im G/π.
pub fn spectral_function(vals: &[f64], w: &[f64], omega: f64, eta: f64) -> f64 {
    vals.iter().zip(w).map(|(&e, &wi)| wi * eta / ((omega - e).powi(2) + eta * eta)).sum::<f64>() / std::f64::consts::PI
}

// ---------------------------------------------------------------------------------------------------------------
// Chebyshev expansion of the resolvent: the exact Lorentzian-broadened A(ω), no reorthogonalization.
//
// With H̃ = (H − b)/a (spectrum inside [−1, 1]) and z̃ = (z − b)/a,
//   ⟨ψ|(z − H)⁻¹|ψ⟩ = (2/(a s)) [μ₀/2 + Σ_{n≥1} μ_n wⁿ],   s = √(z̃² − 1), w = z̃ − s (the root with |w| < 1),
// μ_n = ⟨ψ|T_n(H̃)|ψ⟩ (real). Since |μ_n| ≤ ‖ψ‖² = 1, truncating after μ_N changes A = −Im G/π by at most
// 2|w|^{N+1} / (π a |s| (1 − |w|)). Lanczos with n steps instead resolves A only where its Gauss nodes are denser
// than η (node spacing ≈ π (E_max − E₀)/(2n) in the band centre), so at η ≪ bandwidth/n it is not converged.

/// Principal √p without cancellation: t = √((|x| + r)/2) is computed from a sum of positive numbers, the other
/// part as y/(2t). (√((r ± x)/2) for both parts loses all digits of one of them when p is nearly real, i.e. for
/// z̃² − 1 inside the band, and the error of w = z̃ − s is then amplified by wⁿ: 7e-12 in A at L = 10.)
fn csqrt(p: [f64; 2]) -> [f64; 2] {
    let (x, y) = (p[0], p[1]);
    if x == 0.0 && y == 0.0 {
        return [0.0, 0.0];
    }
    let t = ((x.abs() + x.hypot(y)) / 2.0).sqrt();
    if x >= 0.0 {
        [t, y / (2.0 * t)]
    } else {
        [y.abs() / (2.0 * t), t.copysign(y)]
    }
}

/// (s, w) for z̃: s = √(z̃² − 1) with the branch that makes |w| = |z̃ − s| < 1.
fn cheb_kernel(zt: [f64; 2]) -> ([f64; 2], [f64; 2]) {
    let z2 = cmul(zt, zt);
    let mut s = csqrt([z2[0] - 1.0, z2[1]]);
    let mut w = [zt[0] - s[0], zt[1] - s[1]];
    if w[0].hypot(w[1]) > 1.0 {
        s = [-s[0], -s[1]];
        w = [zt[0] - s[0], zt[1] - s[1]];
    }
    (s, w)
}

/// Number of moments N + 1 such that the truncation bound on A(ω) is below `tol` for every ω in `omegas`.
pub fn chebyshev_order(a: f64, b: f64, eta: f64, omegas: &[f64], tol: f64) -> usize {
    omegas
        .iter()
        .map(|&om| {
            let (s, w) = cheb_kernel([(om - b) / a, eta / a]);
            let (sa, wa) = (s[0].hypot(s[1]), w[0].hypot(w[1]));
            // 2 wa^{N+1} / (π a sa (1 − wa)) ≤ tol
            let n1 = (tol * std::f64::consts::PI * a * sa * (1.0 - wa) / 2.0).ln() / wa.ln();
            n1.ceil().max(1.0) as usize
        })
        .max()
        .unwrap()
}

/// μ_n = ⟨ψ|T_n(H̃)|ψ⟩ for n = 0 … n_mom − 1 (ψ normalized), two moments per H application:
/// μ_{2n} = 2⟨φ_n|φ_n⟩ − μ₀, μ_{2n+1} = 2⟨φ_{n+1}|φ_n⟩ − μ₁, φ_n = T_n(H̃)ψ.
pub fn chebyshev_moments(ham: &Hamiltonian, psi: &[Amp], a: f64, b: f64, n_mom: usize) -> Vec<f64> {
    let apply_t = |v: &[Amp], out: &mut Vec<Amp>| {
        ham.apply(v, out);
        out.par_iter_mut().zip(v.par_iter()).with_min_len(4096).for_each(|(o, x)| {
            o[0] = (o[0] - b * x[0]) / a;
            o[1] = (o[1] - b * x[1]) / a;
        });
    };
    let mut mu = vec![0.0; n_mom.max(2)];
    let mut prev: Vec<Amp> = psi.to_vec();
    let mut cur = vec![[0.0; 2]; psi.len()];
    apply_t(&prev, &mut cur);
    mu[0] = inner(psi, psi)[0];
    mu[1] = inner(psi, &cur)[0];
    let mut next = vec![[0.0; 2]; psi.len()];
    // now prev = φ_{n−1}, cur = φ_n with n = 1
    let mut n = 1;
    loop {
        if 2 * n < mu.len() {
            mu[2 * n] = 2.0 * inner(&cur, &cur)[0] - mu[0];
        }
        if 2 * n - 1 < mu.len() && n >= 1 {
            mu[2 * n - 1] = 2.0 * inner(&cur, &prev)[0] - mu[1];
        }
        if 2 * n + 1 >= mu.len() {
            break;
        }
        apply_t(&cur, &mut next);
        next.par_iter_mut().zip(prev.par_iter()).with_min_len(4096).for_each(|(o, p)| {
            o[0] = 2.0 * o[0] - p[0];
            o[1] = 2.0 * o[1] - p[1];
        });
        std::mem::swap(&mut prev, &mut cur);
        std::mem::swap(&mut cur, &mut next);
        n += 1;
    }
    mu.truncate(n_mom);
    // |μ_n| ≤ 1 holds only if the spectrum lies inside [b − a, b + a]; outside, T_n(H̃) grows exponentially
    let worst = mu.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(worst <= 1.0 + 1e-8, "Chebyshev moments exceed 1 ({worst}): spectral window too small");
    mu
}

/// G(ω + iη) = ⟨ψ|(z − H)⁻¹|ψ⟩ from the Chebyshev moments (Horner in w).
pub fn chebyshev_green(mu: &[f64], a: f64, b: f64, omega: f64, eta: f64) -> [f64; 2] {
    let (s, w) = cheb_kernel([(omega - b) / a, eta / a]);
    let mut acc = [0.0, 0.0];
    for &m in mu[1..].iter().rev() {
        acc = cmul(acc, w);
        acc[0] += m;
    }
    acc = cmul(acc, w);
    acc[0] += mu[0] / 2.0;
    // × 2/(a s)
    let sn = s[0] * s[0] + s[1] * s[1];
    let inv_s = [s[0] / sn, -s[1] / sn];
    let g = cmul(acc, inv_s);
    [2.0 * g[0] / a, 2.0 * g[1] / a]
}

/// Spectral bounds for the Chebyshev map: (a, b) with [E₀, E_max] ⊂ [b − a, b + a], from Lanczos extreme
/// eigenvalues widened by their residuals and a 1 % margin.
pub fn chebyshev_window(ham: &Hamiltonian) -> (f64, f64) {
    let (e0, emax, _, r0, rmax) = crate::speed_limit::extreme_eigenvalues(ham, 600, 1e-8);
    let (lo, hi) = (e0 - r0, emax + rmax);
    ((hi - lo) / 2.0 * 1.01, (hi + lo) / 2.0)
}

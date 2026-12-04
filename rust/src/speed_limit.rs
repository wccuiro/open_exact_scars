//! Speed limits of H = H_I + h Sᶻ_tot + H_DM (binary `speed_limit`, tests `tests/speed_limit.rs`).
//!
//! - [`Variant`]: the four Hamiltonians compared (uniform or random c, with or without the DM term D = (1, 1, 1)).
//! - [`local_terms`], [`split_one_site`], [`local_matrix`]: the local pieces of H (input of the Lieb–Robinson bounds).
//! - [`Lanczos`], [`tridiagonal_eigen`]: Lanczos with full reorthogonalization: extreme eigenvalues E₀, E_max of H
//!   and the autocorrelation ⟨ψ|e^{−iHt}|ψ⟩ from the Ritz values and first components (quantum speed limits).
//! - [`probe_states`]: the seven probe states of the QSL comparison.
//! - [`ScarCone`]: retarded commutator, local perturbation and singlet weights after one kick on the scar state.
//! - [`otoc_typical`], [`pauli_otoc`]: infinite-temperature OTOC by pure-state typicality and by the exact
//!   Heisenberg evolution in the Pauli basis.

use rayon::prelude::*;

use crate::initial;
use crate::liouville::{Liouvillian, Propagator, Sector};
use crate::model::{bond_terms, dm_bond_terms, Params};
use crate::pauli::Pauli;
use crate::trajectory::{product_amplitudes, reference_bloch, Amp, Hamiltonian, Rng, Trajectory};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Uniform,
    RandomC,
    UniformDm,
    RandomCDm,
}

impl Variant {
    pub const ALL: [Variant; 4] = [Variant::Uniform, Variant::RandomC, Variant::UniformDm, Variant::RandomCDm];

    pub fn name(self) -> &'static str {
        match self {
            Variant::Uniform => "uniform",
            Variant::RandomC => "random_c",
            Variant::UniformDm => "uniform_dm",
            Variant::RandomCDm => "random_c_dm",
        }
    }

    pub fn parse(s: &str) -> Self {
        Self::ALL.into_iter().find(|v| v.name() == s).unwrap_or_else(|| panic!("unknown variant {s}"))
    }

    /// The parameters: baseline, or random c of realization seed 1 (`Rng::new(1000 + L)`, as every other binary),
    /// plus D = (1, 1, 1) for the DM variants.
    pub fn params(self, l: usize) -> Params {
        let base = match self {
            Variant::Uniform | Variant::UniformDm => Params::baseline(l),
            Variant::RandomC | Variant::RandomCDm => Params::random_c(l, &mut Rng::new(1000 + l as u64)),
        };
        match self {
            Variant::UniformDm | Variant::RandomCDm => Params { dm: [1.0; 3], ..base },
            _ => base,
        }
    }
}

/// "IXYZ…" label of a string, site 0 first.
pub fn pauli_label(p: Pauli, l: usize) -> String {
    (0..l)
        .map(|j| match ((p.x >> j) & 1, (p.z >> j) & 1) {
            (0, 0) => 'I',
            (1, 0) => 'X',
            (1, 1) => 'Y',
            _ => 'Z',
        })
        .collect()
}

/// Number of sites a string acts on.
pub fn weight(p: Pauli) -> u32 {
    (p.x | p.z).count_ones()
}

/// The local pieces of H, (kind, bond, string, coefficient), not merged: kind "hI" = `bond_terms(p, j)`, "hDM" =
/// `dm_bond_terms(p, j)` (only if D ≠ 0), "sz" = (h/2) σᶻ_j. Their sum is `hamiltonian_terms(p)`.
pub fn local_terms(p: &Params) -> Vec<(&'static str, usize, Pauli, f64)> {
    let mut out = Vec::new();
    for j in 0..p.l {
        out.extend(bond_terms(p, j).into_iter().map(|(s, c)| ("hI", j, s, c)));
        if p.dm != [0.0; 3] {
            out.extend(dm_bond_terms(p, j).into_iter().map(|(s, c)| ("hDM", j, s, c)));
        }
        out.push(("sz", j, Pauli::single(2, j), p.h / 2.0));
    }
    out
}

/// Splits terms into (one-site strings, strings on two or more sites). For a bond term of H_I the one-site part is
/// Σ_α (a_α/4 σ^α_{j+2} + b_α/4 σ^α_{j−1}) (from the 1/4 of R).
pub fn split_one_site(terms: Vec<(Pauli, f64)>) -> (Vec<(Pauli, f64)>, Vec<(Pauli, f64)>) {
    terms.into_iter().partition(|&(p, _)| weight(p) == 1)
}

/// Σ c P restricted to `sites` (every string must act inside them) as a dense 2^k × 2^k matrix (re, im), row-major,
/// local bit i = site sites[i].
pub fn local_matrix(terms: &[(Pauli, f64)], sites: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let k = sites.len();
    let n = 1usize << k;
    let mask: u32 = sites.iter().map(|&s| 1u32 << s).sum();
    let to_global = |s: usize| -> u32 { (0..k).filter(|i| s >> i & 1 == 1).map(|i| 1u32 << sites[i]).sum() };
    let to_local = |g: u32| -> usize { (0..k).filter(|&i| g >> sites[i] & 1 == 1).map(|i| 1usize << i).sum() };
    let (mut re, mut im) = (vec![0.0; n * n], vec![0.0; n * n]);
    for &(p, c) in terms {
        assert_eq!((p.x | p.z) & !mask, 0, "string outside the given sites");
        for s in 0..n {
            let (g, phase) = p.apply(to_global(s));
            let t = to_local(g);
            let [pr, pi] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]][phase as usize];
            re[t * n + s] += c * pr;
            im[t * n + s] += c * pi;
        }
    }
    (re, im)
}

// ---------------------------------------------------------------------------------------------------------------
// State-vector helpers

/// ⟨a|b⟩.
pub fn inner(a: &[Amp], b: &[Amp]) -> Amp {
    a.iter().zip(b).fold([0.0, 0.0], |acc, (x, y)| [acc[0] + x[0] * y[0] + x[1] * y[1], acc[1] + x[0] * y[1] - x[1] * y[0]])
}

pub fn norm(a: &[Amp]) -> f64 {
    a.iter().map(|x| x[0] * x[0] + x[1] * x[1]).sum::<f64>().sqrt()
}

/// P|ψ⟩.
pub fn apply_pauli(p: Pauli, psi: &[Amp]) -> Vec<Amp> {
    let mut out = vec![[0.0; 2]; psi.len()];
    for (s, a) in psi.iter().enumerate() {
        let (t, k) = p.apply(s as u32);
        out[t as usize] = match k {
            0 => *a,
            1 => [-a[1], a[0]],
            2 => [-a[0], -a[1]],
            _ => [a[1], -a[0]],
        };
    }
    out
}

/// ⟨a|P|b⟩.
pub fn matrix_element(a: &[Amp], p: Pauli, b: &[Amp]) -> Amp {
    let mut acc = [0.0; 2];
    for (s, y) in b.iter().enumerate() {
        let (t, k) = p.apply(s as u32);
        let x = a[t as usize];
        // conj(x) · i^k · y
        let c = [x[0] * y[0] + x[1] * y[1], x[0] * y[1] - x[1] * y[0]];
        let c = match k {
            0 => c,
            1 => [-c[1], c[0]],
            2 => [-c[0], -c[1]],
            _ => [c[1], -c[0]],
        };
        acc[0] += c[0];
        acc[1] += c[1];
    }
    acc
}

/// ⟨a|σ^β_j|b⟩ for β = x, y, z (index 0, 1, 2) and every site j, in parallel over (j, β).
pub fn site_elements(a: &[Amp], b: &[Amp], l: usize) -> [Vec<Amp>; 3] {
    let v: Vec<Amp> = (0..3 * l).into_par_iter().map(|k| matrix_element(a, Pauli::single(k / l, k % l), b)).collect();
    [0, 1, 2].map(|beta| v[beta * l..(beta + 1) * l].to_vec())
}

/// ⟨R_{j,j+1}⟩ = (1 − Σ_δ ⟨σ^δ_j σ^δ_{j+1}⟩)/4 for j = 0 … L − 1 (bond (L − 1, 0) last, periodic).
pub fn singlet_weights(psi: &[Amp], l: usize) -> Vec<f64> {
    (0..l)
        .into_par_iter()
        .map(|j| {
            let k = (j + 1) % l;
            let corr: f64 = (0..3)
                .map(|d| matrix_element(psi, Pauli::single(d, j).times_disjoint(Pauli::single(d, k)), psi)[0])
                .sum();
            (1.0 - corr) / 4.0
        })
        .collect()
}

/// e^{−iHτ}|ψ⟩ (τ of either sign; Taylor substeps of `Trajectory::unitary`).
pub fn evolve(ham: &Hamiltonian, psi: Vec<Amp>, tau: f64) -> Vec<Amp> {
    if tau == 0.0 {
        return psi;
    }
    let mut traj = Trajectory::from_state(ham, psi, 0);
    traj.unitary(tau);
    traj.psi
}

/// Haar-random pure state (normalized complex Gaussian vector).
pub fn haar_state(l: usize, rng: &mut Rng) -> Vec<Amp> {
    let mut v: Vec<Amp> = (0..1usize << l).map(|_| [rng.gaussian(), rng.gaussian()]).collect();
    let n = norm(&v);
    v.iter_mut().for_each(|a| *a = [a[0] / n, a[1] / n]);
    v
}

// ---------------------------------------------------------------------------------------------------------------
// Probe states

/// The probe states of the QSL comparison, (name, state):
/// scar |−⟩^⊗L; kicked_scar_t0 = σᶻ_{L/2}|−⟩^⊗L; kicked_scar_t5 = σᶻ_{L/2} on the scar state precessed to t = 5;
/// neel_x |+−+−…⟩; neel_z |↑↓↑↓…⟩; bulk = `initial::bulk_product(ham, 1)`; tower_ghz (|↑…↑⟩ + |↓…↓⟩)/√2.
pub fn probe_states(ham: &Hamiltonian, p: &Params) -> Vec<(&'static str, Vec<Amp>)> {
    let l = p.l;
    let kick = Pauli::single(2, l / 2);
    let scar = product_amplitudes(&reference_bloch(l, p.h, 0.0, None));
    let kicked0 = apply_pauli(kick, &scar);
    let kicked5 = apply_pauli(kick, &product_amplitudes(&reference_bloch(l, p.h, 5.0, None)));
    let neel_x: Vec<[f64; 3]> = (0..l).map(|j| if j % 2 == 0 { [1.0, 0.0, 0.0] } else { [-1.0, 0.0, 0.0] }).collect();
    let neel_z: Vec<[f64; 3]> = (0..l).map(|j| if j % 2 == 0 { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] }).collect();
    let mut ghz = vec![[0.0; 2]; 1 << l];
    ghz[0] = [0.5f64.sqrt(), 0.0];
    ghz[(1 << l) - 1] = [0.5f64.sqrt(), 0.0];
    vec![
        ("scar", scar),
        ("kicked_scar_t0", kicked0),
        ("kicked_scar_t5", kicked5),
        ("neel_x", product_amplitudes(&neel_x)),
        ("neel_z", product_amplitudes(&neel_z)),
        ("bulk", initial::bulk_product(ham, 1).psi),
        ("tower_ghz", ghz),
    ]
}

// ---------------------------------------------------------------------------------------------------------------
// Lanczos

/// Lanczos with full reorthogonalization (two Gram–Schmidt passes against every stored vector): the Krylov vectors
/// stay orthonormal to round-off, so no ghost copies of converged Ritz values appear.
pub struct Lanczos<'a> {
    ham: &'a Hamiltonian,
    vecs: Vec<Vec<Amp>>,
    /// Diagonal of T.
    pub alpha: Vec<f64>,
    /// beta[k] couples vectors k and k + 1; the last entry is the norm of the residual of the last step.
    pub beta: Vec<f64>,
    /// The Krylov space is invariant (residual below 1e-7 of the largest entry of T): T is exact.
    pub exhausted: bool,
}

impl<'a> Lanczos<'a> {
    pub fn new(ham: &'a Hamiltonian, start: &[Amp]) -> Self {
        let n = norm(start);
        let v0 = start.iter().map(|a| [a[0] / n, a[1] / n]).collect();
        Lanczos { ham, vecs: vec![v0], alpha: vec![], beta: vec![], exhausted: false }
    }

    pub fn steps(&self) -> usize {
        self.alpha.len()
    }

    /// One step (does nothing once exhausted).
    pub fn step(&mut self) {
        if self.exhausted {
            return;
        }
        let k = self.alpha.len();
        let v = &self.vecs[k];
        let mut w = vec![[0.0; 2]; v.len()];
        self.ham.apply(v, &mut w);
        let a = inner(v, &w)[0];
        for _pass in 0..2 {
            for u in &self.vecs {
                let c = inner(u, &w);
                w.par_iter_mut().zip(u.par_iter()).with_min_len(4096).for_each(|(x, y)| {
                    x[0] -= c[0] * y[0] - c[1] * y[1];
                    x[1] -= c[0] * y[1] + c[1] * y[0];
                });
            }
        }
        let b = norm(&w);
        self.alpha.push(a);
        self.beta.push(b);
        // Breakdown: an invariant Krylov space (e.g. the tower) is left only through round-off, which H amplifies by
        // ≈ ‖H‖/β per step (the scar state at L = 8 has β = 1.4e-9 after its 9 tower vectors), so the test is relative
        // to the largest entry of T, not to machine precision.
        let scale = self.alpha.iter().chain(&self.beta).fold(1.0f64, |m, x| m.max(x.abs()));
        if b < 1e-7 * scale || self.vecs.len() == w.len() {
            self.exhausted = true;
        } else {
            self.vecs.push(w.iter().map(|x| [x[0] / b, x[1] / b]).collect());
        }
    }

    /// Ritz values (ascending), squared first components (spectral weights of the start vector) and the residual
    /// estimates β_m |z_{m−1,k}| (‖H y_k − θ_k y_k‖ for the Ritz vector y_k).
    pub fn ritz(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let m = self.alpha.len();
        let (vals, first, last) = tridiagonal_eigen(&self.alpha, &self.beta[..m - 1]);
        let b = if self.exhausted { 0.0 } else { self.beta[m - 1] };
        (vals, first.iter().map(|z| z * z).collect(), last.iter().map(|z| (b * z).abs()).collect())
    }
}

/// Eigenvalues (ascending) of the symmetric tridiagonal matrix with diagonal `d` and off-diagonal `e` (e[k] couples k
/// and k + 1), with the first and last components of the normalized eigenvectors. Implicit QL with Wilkinson shifts
/// (tqli), tracking only rows 0 and n − 1 of the eigenvector matrix: O(n²).
pub fn tridiagonal_eigen(d: &[f64], e: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = d.len();
    assert_eq!(e.len() + 1, n);
    let mut d = d.to_vec();
    let mut e: Vec<f64> = e.iter().copied().chain([0.0]).collect();
    let mut z = [vec![0.0; n], vec![0.0; n]]; // rows 0 and n − 1 of the eigenvector matrix
    z[0][0] = 1.0;
    z[1][n - 1] += 1.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            assert!(iter < 100, "tridiagonal QL did not converge");
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + r.copysign(g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut underflow = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for row in z.iter_mut() {
                    let f = row[i + 1];
                    row[i + 1] = s * row[i] + c * f;
                    row[i] = c * row[i] - s * f;
                }
            }
            if underflow {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap());
    (order.iter().map(|&k| d[k]).collect(), order.iter().map(|&k| z[0][k]).collect(), order.iter().map(|&k| z[1][k]).collect())
}

/// Extreme eigenvalues of H by Lanczos from a fixed Gaussian start vector (seed 0x51), checked every 25 steps until
/// the residual estimates of both extremes are below `tol` (or `max_steps`). Returns (E₀, E_max, steps, residual
/// of E₀, residual of E_max). With full reorthogonalization a residual r bounds the eigenvalue error by r (and by
/// r²/gap once the gap to the next Ritz value is resolved).
pub fn extreme_eigenvalues(ham: &Hamiltonian, max_steps: usize, tol: f64) -> (f64, f64, usize, f64, f64) {
    let mut rng = Rng::new(0x51);
    let start: Vec<Amp> = (0..1usize << ham.l).map(|_| [rng.gaussian(), rng.gaussian()]).collect();
    let mut lz = Lanczos::new(ham, &start);
    loop {
        lz.step();
        let m = lz.steps();
        if lz.exhausted || m >= max_steps || m % 25 == 0 {
            let (vals, _, res) = lz.ritz();
            let n = vals.len();
            let done = res[0] < tol && res[n - 1] < tol;
            if done || lz.exhausted || m >= max_steps {
                return (vals[0], vals[n - 1], m, res[0], res[n - 1]);
            }
        }
    }
}

/// Spectral data of ψ for the autocorrelation: Lanczos from ψ for `steps` steps (or until the Krylov space closes):
/// (Ritz values, weights). ⟨ψ|e^{−iHt}|ψ⟩ ≈ Σ_k w_k e^{−iθ_k t}, exact to all orders below 2·steps in t (Gauss
/// quadrature of the spectral measure).
pub fn spectral_measure(ham: &Hamiltonian, psi: &[Amp], steps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut lz = Lanczos::new(ham, psi);
    while lz.steps() < steps && !lz.exhausted {
        lz.step();
    }
    let (vals, w, _) = lz.ritz();
    (vals, w)
}

/// |Σ_k w_k e^{−iθ_k t}|².
pub fn fidelity(vals: &[f64], w: &[f64], t: f64) -> f64 {
    let (re, im) = vals.iter().zip(w).fold((0.0, 0.0), |(re, im), (&e, &w)| (re + w * (e * t).cos(), im - w * (e * t).sin()));
    re * re + im * im
}

// ---------------------------------------------------------------------------------------------------------------
// Scar light cone

/// One kick σ^α_{i0} on the scar state at t_kick, evolved with H: |ψ_k(t)⟩ = e^{−iHt} σ^α_{i0} |ψ₀(t_kick)⟩, next to
/// the exact scar state e^{−iHt}|ψ₀(t_kick)⟩ = e^{−iLht/2} |ψ₀(t_kick + t)⟩, ψ₀(t) = `product_amplitudes(reference_bloch)`
/// (each spin (|↑⟩ + e^{i(ht+π)}|↓⟩)/√2; e^{−ihSᶻt} adds e^{∓iht/2} to |↑⟩, |↓⟩, i.e. the global phase e^{−iLht/2}).
pub struct ScarCone<'a> {
    ham: &'a Hamiltonian,
    l: usize,
    h: f64,
    t_kick: f64,
    pub t: f64,
    pub psi: Vec<Amp>,
}

/// One time slice of [`ScarCone`]: per site j, G[β][j] = 2|Im⟨ψ₀(t)|σ^β_j|ψ_k(t)⟩| = |⟨ψ₀|[σ^β_j(t), σ^α_{i0}]|ψ₀⟩|,
/// delta[β][j] = ⟨ψ_k|σ^β_j|ψ_k⟩ − ⟨ψ₀|σ^β_j|ψ₀⟩, singlet[j] = ⟨ψ_k|R_{j,j+1}|ψ_k⟩.
pub struct ConeSlice {
    pub g: [Vec<f64>; 3],
    pub delta: [Vec<f64>; 3],
    pub singlet: Vec<f64>,
}

impl<'a> ScarCone<'a> {
    pub fn new(ham: &'a Hamiltonian, h: f64, i0: usize, alpha: usize, t_kick: f64) -> Self {
        let l = ham.l;
        let psi = apply_pauli(Pauli::single(alpha, i0), &product_amplitudes(&reference_bloch(l, h, t_kick, None)));
        ScarCone { ham, l, h, t_kick, t: 0.0, psi }
    }

    /// The exact scar state e^{−iHt}|ψ₀(t_kick)⟩ at the current t.
    pub fn reference(&self) -> Vec<Amp> {
        let (s, c) = (-(self.l as f64) * self.h * self.t / 2.0).sin_cos();
        product_amplitudes(&reference_bloch(self.l, self.h, self.t_kick + self.t, None))
            .into_iter()
            .map(|a| [c * a[0] - s * a[1], c * a[1] + s * a[0]])
            .collect()
    }

    pub fn advance(&mut self, dt: f64) {
        self.psi = evolve(self.ham, std::mem::take(&mut self.psi), dt);
        self.t += dt;
    }

    pub fn measure(&self) -> ConeSlice {
        let l = self.l;
        let reference = self.reference();
        let cross = site_elements(&reference, &self.psi, l);
        let own = site_elements(&self.psi, &self.psi, l);
        let (s, c) = (self.h * (self.t_kick + self.t)).sin_cos();
        let m0 = [-c, -s, 0.0];
        ConeSlice {
            g: [0, 1, 2].map(|b| cross[b].iter().map(|z| 2.0 * z[1].abs()).collect()),
            delta: [0, 1, 2].map(|b| own[b].iter().map(|z| z[0] - m0[b]).collect()),
            singlet: singlet_weights(&self.psi, l),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// OTOC

/// Re⟨ψ|σ^β_j A σ^β_j A|ψ⟩ for every j in `sites`, A = σ^α_{i0}(t) = U†σ^α_{i0}U, U = e^{−iHt}. For a Haar-random ψ
/// this estimates Re Tr(σ^β_j A σ^β_j A)/2^L, and C² = (1 − value)/2 = ‖[A, σ^β_j]‖²_F / (4·2^L). Steps:
/// v₀ = U†σ^α Uψ = Aψ; for each j, ⟨σ^α U σ^β_j ψ | U σ^β_j v₀⟩. Parallel over j.
pub fn otoc_typical(ham: &Hamiltonian, psi: &[Amp], t: f64, alpha: usize, i0: usize, beta: usize, sites: &[usize]) -> Vec<f64> {
    let a = Pauli::single(alpha, i0);
    let v0 = evolve(ham, apply_pauli(a, &evolve(ham, psi.to_vec(), t)), -t);
    sites
        .par_iter()
        .map(|&j| {
            let b = Pauli::single(beta, j);
            let x = apply_pauli(a, &evolve(ham, apply_pauli(b, psi), t));
            let w = evolve(ham, apply_pauli(b, &v0), t);
            inner(&x, &w)[0]
        })
        .collect()
}

/// Exact Heisenberg evolution of A = σ^α_{i0} in the full Pauli basis (γ = 0 Liouvillian with −dt):
/// A(t) = Σ_P a_P(t) P with Σ a_P² = 1. Returns, for each output time k·dt (k = 0 … steps), the site weights
/// w[j][γ] = Σ_{P: P_j = γ} a_P² (γ = 0, 1, 2, 3 for 1, x, y, z). Then C²_{αβ}(j) = Σ_{γ ∉ {0, β+1}} w[j][γ]. L ≤ 10.
pub fn pauli_otoc(p: &Params, alpha: usize, i0: usize, dt: f64, steps: usize) -> Vec<Vec<[f64; 4]>> {
    let l = p.l;
    let liou = Liouvillian::with_sector(p, Sector::full(l));
    let mut v = vec![0.0; liou.dim()];
    let a = Pauli::single(alpha, i0);
    v[a.x as usize | (a.z as usize) << l] = 1.0;
    let mut prop = Propagator::new(&liou, 0.0, -dt);
    let mut out = Vec::new();
    for k in 0..=steps {
        if k > 0 {
            prop.step(&mut v);
        }
        let mut w = vec![[0.0; 4]; l];
        for (code, &c) in v.iter().enumerate() {
            if c == 0.0 {
                continue;
            }
            let (x, z) = (code & ((1 << l) - 1), code >> l);
            for (j, wj) in w.iter_mut().enumerate() {
                let g = match ((x >> j) & 1, (z >> j) & 1) {
                    (0, 0) => 0,
                    (1, 0) => 1,
                    (1, 1) => 2,
                    _ => 3,
                };
                wj[g] += c * c;
            }
        }
        out.push(w);
    }
    out
}

/// C²_{αβ} from the site weights of [`pauli_otoc`]: the weight of the strings anticommuting with σ^β_j.
pub fn otoc_from_weights(w: &[f64; 4], beta: usize) -> f64 {
    (1..4).filter(|&g| g != beta + 1).map(|g| w[g]).sum()
}

//! The two exact references of CLAUDE.md. Run with `cargo test --release`.

use open_exact_scars::liouville::{Liouvillian, Magnetization, Propagator, Sector};
use open_exact_scars::model::{hamiltonian_terms, Params};
use open_exact_scars::trajectory::{
    coherences, random_direction, reference_bloch, Hamiltonian, JumpTrajectory, Rng, Trajectory,
};

/// Largest deviation of (m_x, m_y, m_z) from (−cos ht, −sin ht, 0) · e^(−2γt) up to t = 30.
fn deviation(p: &Params, gamma: f64) -> f64 {
    let liou = Liouvillian::new(p);
    let magnetization = Magnetization::new(&liou);
    let mut v = liou.initial_state();
    let dt = 0.1;
    let mut prop = Propagator::new(&liou, gamma, dt);
    let mut worst = 0.0f64;
    for step in 1..=300 {
        prop.step(&mut v);
        let t = step as f64 * dt;
        let decay = (-2.0 * gamma * t).exp();
        let [mx, my, mz] = magnetization.measure(&v);
        worst = worst.max((mx + (p.h * t).cos() * decay).abs()).max((my + (p.h * t).sin() * decay).abs()).max(mz.abs());
    }
    worst
}

/// γ = 0, full H: the state stays in the tower and the oscillations are perfect.
#[test]
fn reference_1_noiseless_oscillations_are_perfect() {
    assert!(deviation(&Params::baseline(6), 0.0) < 1e-10);
}

/// H_I = 0 with noise: independent spins, the oscillations decay as e^(−2γt).
#[test]
fn reference_2_free_spins_with_dephasing() {
    assert!(deviation(&Params::free_spins(4), 0.1) < 1e-11);
    assert!(deviation(&Params::free_spins(6), 0.1) < 1e-11);
}

/// H_I = 0 with noise, from a product state with random Bloch vectors: every spin precesses about z
/// and loses its transverse part as e^(−2γt), so m_x + i m_y = (m_x(0) + i m_y(0)) e^{iht} e^(−2γt)
/// and m_z stays constant.
#[test]
fn free_spins_from_a_random_product_state() {
    let p = Params::free_spins(5);
    let mut rng = Rng::new(7);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let liou = Liouvillian::new(&p);
    let magnetization = Magnetization::new(&liou);
    let mut v = liou.product_state(&n);
    let m0 = magnetization.measure(&v);
    let (gamma, dt) = (0.1, 0.1);
    let mut prop = Propagator::new(&liou, gamma, dt);
    let mut worst = 0.0f64;
    for step in 1..=300 {
        prop.step(&mut v);
        let t = step as f64 * dt;
        let (sin, cos) = (p.h * t).sin_cos();
        let decay = (-2.0 * gamma * t).exp();
        let [mx, my, mz] = magnetization.measure(&v);
        worst = worst
            .max((mx - (m0[0] * cos - m0[1] * sin) * decay).abs())
            .max((my - (m0[0] * sin + m0[1] * cos) * decay).abs())
            .max((mz - m0[2]).abs());
    }
    let mean = |a: usize| n.iter().map(|v| v[a]).sum::<f64>() / p.l as f64;
    assert!((0..3).all(|a| (m0[a] - mean(a)).abs() < 1e-14));
    assert!(worst < 1e-11, "deviation {worst:e}");
}

/// The full Pauli basis and the translation sector give the same site-averaged magnetization for the
/// translation-invariant baseline, from a product state that is not translation invariant.
#[test]
fn full_basis_matches_translation_sector() {
    let p = Params::baseline(5);
    let mut rng = Rng::new(3);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let (gamma, dt) = (0.05, 0.1);
    let orbits = Liouvillian::new(&p);
    let full = Liouvillian::with_sector(&p, Sector::full(p.l));
    let (m_orbits, m_full) = (Magnetization::new(&orbits), Magnetization::new(&full));
    let (mut v, mut w) = (orbits.product_state(&n), full.product_state(&n));
    let (mut prop_v, mut prop_w) = (Propagator::new(&orbits, gamma, dt), Propagator::new(&full, gamma, dt));
    let mut worst = 0.0f64;
    for _ in 0..200 {
        prop_v.step(&mut v);
        prop_w.step(&mut w);
        let (a, b) = (m_orbits.measure(&v), m_full.measure(&w));
        worst = (0..3).map(|i| (a[i] - b[i]).abs()).fold(worst, f64::max);
    }
    assert!(worst < 1e-11, "deviation {worst:e}");
}

/// Random c (no translation), γ = 0: the scar state still oscillates perfectly on every site.
#[test]
fn random_c_keeps_the_scar_oscillations() {
    let p = Params::random_c(6, &mut Rng::new(11));
    let liou = Liouvillian::new(&p);
    assert_eq!(liou.dim(), 1 << 12, "random c must use the full basis");
    let magnetization = Magnetization::new(&liou);
    let mut v = liou.initial_state();
    let mut prop = Propagator::new(&liou, 0.0, 0.1);
    let mut worst = 0.0f64;
    for step in 1..=300 {
        prop.step(&mut v);
        let (sin, cos) = (p.h * step as f64 * 0.1).sin_cos();
        let [x, y, z] = magnetization.per_site(&v);
        for j in 0..p.l {
            worst = worst.max((x[j] + cos).abs()).max((y[j] + sin).abs()).max(z[j].abs());
        }
    }
    assert!(worst < 1e-10, "deviation {worst:e}");
}

/// DM term D·Σ_j S_j × S_{j+1} with D = (1, 1, 1) on top of random c (periodic ring), γ = 0: the tower is still
/// annihilated (only by the sum over bonds), so the scar state oscillates perfectly; the term is present in H.
#[test]
fn dm_keeps_the_scar_oscillations() {
    let p0 = Params::random_c(6, &mut Rng::new(11));
    let p = Params { dm: [1.0, 1.0, 1.0], ..p0.clone() };
    assert_eq!(hamiltonian_terms(&p).len(), hamiltonian_terms(&p0).len() + 6 * 6, "DM strings missing");
    assert!(deviation(&p, 0.0) < 1e-10);
}

/// ⟨Σ_j R_{j,j+1}⟩ (singlet projectors on the ring): 0 on the scar state at any time of the γ = 0 evolution, and
/// Σ_j (1 − n_j·n_{j+1})/4 on a product state with Bloch vectors n_j (full basis and translation orbits).
#[test]
fn singlet_bonds() {
    use open_exact_scars::liouville::SingletBonds;
    let p = Params::random_c(6, &mut Rng::new(3));
    let liou = Liouvillian::new(&p);
    let r = SingletBonds::new(&liou, true);
    let mut v = liou.initial_state();
    let mut prop = Propagator::new(&liou, 0.0, 0.1);
    let mut worst = r.measure(&v).abs();
    for _ in 0..50 {
        prop.step(&mut v);
        worst = worst.max(r.measure(&v).abs());
    }
    assert!(worst < 1e-12, "scar: sum R = {worst:e}");
    let mut rng = Rng::new(21);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let exact: f64 = (0..p.l).map(|j| (1.0 - (0..3).map(|a| n[j][a] * n[(j + 1) % p.l][a]).sum::<f64>()) / 4.0).sum();
    for liou in [Liouvillian::new(&p), Liouvillian::new(&Params::baseline(6))] {
        let got = SingletBonds::new(&liou, true).measure(&liou.product_state(&n));
        assert!((got - exact).abs() < 1e-12, "product state: {got} against {exact}");
    }
}

/// Three-site (A, B), A + iB = (σˣ + iσʸ)^⊗3: on a product state ⟨A_j + iB_j⟩ = Π_k (n_x + i n_y) of the three sites
/// (full basis and translation orbits); scar at γ = 0 with random c: (−cos 3ht, −sin 3ht); free spins under xyz
/// noise (every Pauli at 4γ): the same times e^(−12γt).
#[test]
fn triple_coherence() {
    use open_exact_scars::liouville::TripleCoherence;
    use open_exact_scars::noise::Channel;
    let p = Params::random_c(6, &mut Rng::new(3));
    let mut rng = Rng::new(22);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let (mut re, mut im) = (0.0, 0.0);
    for j in 0..p.l {
        let (mut a, mut b) = (1.0, 0.0);
        for k in 0..3 {
            let m = n[(j + k) % p.l];
            (a, b) = (a * m[0] - b * m[1], a * m[1] + b * m[0]);
        }
        (re, im) = (re + a / p.l as f64, im + b / p.l as f64);
    }
    for liou in [Liouvillian::new(&p), Liouvillian::new(&Params::baseline(6))] {
        let [a, b] = TripleCoherence::new(&liou, true).measure(&liou.product_state(&n));
        assert!((a - re).abs() < 1e-12 && (b - im).abs() < 1e-12, "product state: ({a}, {b}) against ({re}, {im})");
    }
    // the same observables in the Floquet ρ (full basis) and state-vector codes, and the singlet sum in all three
    let singlets: f64 = (0..p.l).map(|j| (1.0 - (0..3).map(|a| n[j][a] * n[(j + 1) % p.l][a]).sum::<f64>()) / 4.0).sum();
    let r = open_exact_scars::floquet::product_state(&n);
    let psi = open_exact_scars::trajectory::product_amplitudes(&n);
    for (code, [a, b], sr) in [
        ("floquet ρ", open_exact_scars::floquet::triple(&r, p.l), open_exact_scars::floquet::singlet_sum(&r, p.l)),
        (
            "state vector",
            open_exact_scars::trajectory::triple_expectation(&psi, p.l),
            open_exact_scars::trajectory::singlet_sum(&psi, p.l),
        ),
    ] {
        assert!((a - re).abs() < 1e-12 && (b - im).abs() < 1e-12, "{code}: ({a}, {b}) against ({re}, {im})");
        assert!((sr - singlets).abs() < 1e-12, "{code}: sum R {sr} against {singlets}");
    }
    for (params, gamma) in [(p.clone(), 0.0), (Params::free_spins(6), 0.1)] {
        let mut liou = Liouvillian::new(&params);
        liou.set_channel(Channel::Xyz);
        let triple = TripleCoherence::new(&liou, true);
        let mut v = liou.initial_state();
        let dt = 0.1;
        let mut prop = Propagator::new(&liou, gamma, dt);
        let mut worst = 0.0f64;
        for step in 1..=100 {
            prop.step(&mut v);
            let t = step as f64 * dt;
            let decay = (-12.0 * gamma * t).exp();
            let [a, b] = triple.measure(&v);
            worst = worst.max((a + (3.0 * params.h * t).cos() * decay).abs()).max((b + (3.0 * params.h * t).sin() * decay).abs());
        }
        assert!(worst < 1e-10, "gamma = {gamma}: deviation {worst:e}");
    }
}

/// The matrix-free Hamiltonian part (full basis, used from L = 13) gives the same generator, norm bound
/// and evolution as the sparse matrix.
#[test]
fn matrix_free_matches_sparse() {
    let p = Params::random_c(6, &mut Rng::new(5));
    let sparse = Liouvillian::with_sector(&p, Sector::full(p.l));
    let free = Liouvillian::matrix_free(&p);
    assert!(free.is_matrix_free() && !sparse.is_matrix_free());
    let gamma = 0.3;
    let (a, b) = (sparse.dense(gamma), free.dense(gamma));
    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-14, "generator deviation {worst:e}");
    assert!((sparse.norm_bound(gamma) - free.norm_bound(gamma)).abs() < 1e-12);

    let mut rng = Rng::new(9);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let (mut v, mut w) = (sparse.product_state(&n), free.product_state(&n));
    let (mut prop_v, mut prop_w) = (Propagator::new(&sparse, gamma, 0.1), Propagator::new(&free, gamma, 0.1));
    let m = Magnetization::new(&sparse);
    let mut worst = 0.0f64;
    for _ in 0..100 {
        prop_v.step(&mut v);
        prop_w.step(&mut w);
        let (x, y) = (m.per_site(&v), m.per_site(&w));
        for a in 0..3 {
            worst = x[a].iter().zip(&y[a]).map(|(s, t)| (s - t).abs()).fold(worst, f64::max);
        }
    }
    assert!(worst < 1e-12, "deviation {worst:e}");
}

/// Damage D(τ) = Σ_j [1 − Re c_j] of one σᶻ kick on the scar state at phase φ (as in `single_flip`).
fn damage(p: &Params, phi: f64, kick: Option<usize>, taus: &[f64]) -> Vec<(f64, Vec<[f64; 2]>)> {
    let ham = Hamiltonian::new(p);
    let t0 = phi / p.h;
    let mut traj = Trajectory::product(&ham, &reference_bloch(p.l, p.h, t0, kick), 0);
    let mut tau = 0.0;
    taus.iter()
        .map(|&t| {
            if t > tau {
                traj.unitary(t - tau);
                tau = t;
            }
            let c = coherences(&traj.per_site(), p.h, t0 + tau);
            (c.iter().map(|c| 1.0 - c[0]).sum(), c)
        })
        .collect()
}

/// single_flip: D(0) = 2; with H_I = 0 D stays 2; without the kick every c_j stays 1 (full H, random c).
#[test]
fn single_flip_damage() {
    let taus = [0.0, 0.7, 3.1, 10.0];
    let full = Params::random_c(6, &mut Rng::new(13));
    for (d, _) in damage(&full, 0.0, Some(2), &taus[..1]).into_iter().chain(damage(&full, 1.3, Some(4), &taus[..1])) {
        assert!((d - 2.0).abs() < 1e-12, "D(0) = {d}");
    }
    for (d, _) in damage(&Params::free_spins(6), 2.0, Some(1), &taus) {
        assert!((d - 2.0).abs() < 1e-11, "free spins: D = {d}");
    }
    for (_, c) in damage(&full, 0.9, None, &taus) {
        let worst = c.iter().map(|c| (c[0] - 1.0).abs().max(c[1].abs())).fold(0.0, f64::max);
        assert!(worst < 1e-11, "no kick: |c_j − 1| = {worst:e}");
    }
    // with the kick and H_I ≠ 0 the damage does change
    let d = damage(&full, 0.0, Some(2), &taus);
    assert!((d[3].0 - 2.0).abs() > 1e-3);
}

/// Jump unravelling from the scar state: writing the reference-1 state down at the first kick (analytic
/// start) gives the same trajectory as evolving |−⟩^⊗L with H from t = 0.
#[test]
fn jump_analytic_start_matches_evolution() {
    let p = Params::random_c(6, &mut Rng::new(17));
    let ham = Hamiltonian::new(&p);
    let bloch = reference_bloch(p.l, p.h, 0.0, None);
    let mut worst = 0.0f64;
    for seed in 0..5 {
        let mut a = JumpTrajectory::new(&ham, p.h, 0.3, &bloch, true, seed);
        let mut b = JumpTrajectory::new(&ham, p.h, 0.3, &bloch, false, seed);
        for step in 1..=100 {
            let t = 0.1 * step as f64;
            a.advance_to(t);
            b.advance_to(t);
            let (x, y) = (a.per_site(), b.per_site());
            for k in 0..3 {
                worst = x[k].iter().zip(&y[k]).map(|(s, t)| (s - t).abs()).fold(worst, f64::max);
            }
        }
        assert!(a.kicks > 0 && a.kicks == b.kicks);
    }
    assert!(worst < 1e-11, "deviation {worst:e}");
}

/// Jump unravelling with H_I = 0: the trajectory average of m_x + i m_y is −e^{iht} e^(−2γt) (reference 2),
/// within the statistical error.
#[test]
fn jump_free_spins_decay() {
    let p = Params::free_spins(4);
    let ham = Hamiltonian::new(&p);
    let (gamma, n) = (0.1, 40000);
    let bloch = reference_bloch(p.l, p.h, 0.0, None);
    let mut trajs: Vec<JumpTrajectory> =
        (0..n).map(|k| JumpTrajectory::new(&ham, p.h, gamma, &bloch, true, 1000 + k as u64)).collect();
    let mut worst = 0.0f64;
    for step in 1..=20 {
        let t = 0.5 * step as f64;
        let (mut mx, mut my) = (0.0, 0.0);
        for traj in &mut trajs {
            traj.advance_to(t);
            let site = traj.per_site();
            mx += site[0].iter().sum::<f64>() / p.l as f64;
            my += site[1].iter().sum::<f64>() / p.l as f64;
        }
        let decay = (-2.0 * gamma * t).exp();
        let (sin, cos) = (p.h * t).sin_cos();
        worst = worst.max((mx / n as f64 + cos * decay).abs()).max((my / n as f64 + sin * decay).abs());
    }
    // one trajectory's m_x has spread ≤ 1, so the error of the mean is ≤ 1/√n = 0.005
    assert!(worst < 0.02, "deviation {worst:e}");
}

// ---------------------------------------------------------------------------------------------------------------
// Linear algebra, entanglement, operator statistics, noise channels (lean-data-plan.md, step 2)

use open_exact_scars::entanglement::{
    block_spectrum, block_spectrum_par, entropies, hermitian_eigenvalues, operator_stats, operator_weights,
    sym_eigenvalues,
};
use open_exact_scars::noise::Channel;

fn moments(eigs: &[f64]) -> [f64; 3] {
    [1, 2, 3].map(|k| eigs.iter().map(|e| e.powi(k)).sum())
}

/// Tr A, Tr A², Tr A³ of a dense real n × n matrix.
fn trace_moments(a: &[f64], n: usize) -> [f64; 3] {
    let mul = |x: &[f64], y: &[f64]| -> Vec<f64> {
        let mut z = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                let xik = x[i * n + k];
                for j in 0..n {
                    z[i * n + j] += xik * y[k * n + j];
                }
            }
        }
        z
    };
    let a2 = mul(a, a);
    let a3 = mul(&a2, a);
    let tr = |m: &[f64]| (0..n).map(|i| m[i * n + i]).sum::<f64>();
    [tr(a), tr(&a2), tr(&a3)]
}

#[test]
fn symmetric_eigenvalues_match_traces() {
    let mut rng = Rng::new(21);
    for n in [1, 2, 7, 60, 600] {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let x = rng.gaussian();
                a[i * n + j] = x;
                a[j * n + i] = x;
            }
        }
        let e = sym_eigenvalues(a.clone(), n);
        let (m, t) = (moments(&e), trace_moments(&a, n));
        for k in 0..3 {
            assert!((m[k] - t[k]).abs() < 1e-9 * (1.0 + t[k].abs()), "n = {n}, moment {}: {} vs {}", k + 1, m[k], t[k]);
        }
    }
}

#[test]
fn hermitian_eigenvalues_match_traces() {
    let mut rng = Rng::new(22);
    let n = 40;
    let (mut re, mut im) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..n {
        for j in 0..=i {
            let (x, y) = (rng.gaussian(), if i == j { 0.0 } else { rng.gaussian() });
            re[i * n + j] = x;
            re[j * n + i] = x;
            im[i * n + j] = y;
            im[j * n + i] = -y;
        }
    }
    let e = hermitian_eigenvalues(&re, &im, n);
    assert_eq!(e.len(), n);
    // moments of M = X + iY through the real embedding [[X, −Y], [Y, X]] (each eigenvalue twice)
    let n2 = 2 * n;
    let mut a = vec![0.0; n2 * n2];
    for i in 0..n {
        for j in 0..n {
            a[i * n2 + j] = re[i * n + j];
            a[(i + n) * n2 + j + n] = re[i * n + j];
            a[i * n2 + j + n] = -im[i * n + j];
            a[(i + n) * n2 + j] = im[i * n + j];
        }
    }
    let (m, t) = (moments(&e), trace_moments(&a, n2));
    for k in 0..3 {
        assert!((2.0 * m[k] - t[k]).abs() < 1e-9 * (1.0 + t[k].abs()));
    }
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
}

/// Dicke states: block entropies equal the exact formula, for blocks smaller and larger than half the chain.
#[test]
fn dicke_block_entropy() {
    let l = 8;
    for n in [0, 1, 3, 4] {
        let amp = binomial(l, n).powf(-0.5);
        let psi: Vec<[f64; 2]> =
            (0..1usize << l).map(|s| if s.count_ones() as usize == n { [amp, 0.0] } else { [0.0, 0.0] }).collect();
        for ell in 1..l {
            let exact: Vec<f64> = (0..=n).map(|k| binomial(ell, k) * binomial(l - ell, n - k) / binomial(l, n)).collect();
            let (s_exact, s2_exact) = entropies(&exact);
            let (s, s2) = entropies(&block_spectrum(&psi, l, ell));
            assert!((s - s_exact).abs() < 1e-12 && (s2 - s2_exact).abs() < 1e-12, "n = {n}, ℓ = {ell}");
            let (sp, s2p) = entropies(&block_spectrum_par(&psi, l, ell));
            assert!((sp - s).abs() < 1e-12 && (s2p - s2).abs() < 1e-12, "parallel path, n = {n}, ℓ = {ell}");
        }
    }
}

/// Product states and other low-rank ρ_A (many zero eigenvalues): entropy 0 for a product state, and the GHZ state
/// gives ln 2 for every block.
#[test]
fn low_rank_block_spectra() {
    let l = 10;
    let mut rng = Rng::new(35);
    let n: Vec<[f64; 3]> = (0..l).map(|_| random_direction(&mut rng)).collect();
    let p = Params::free_spins(l);
    let ham = Hamiltonian::new(&p);
    let traj = Trajectory::product(&ham, &n, 0);
    // the scar state as the trajectories build it (amplitudes with round-off imaginary parts ≈ 4e-17): its ℓ = 5
    // block once drove the Householder stage into underflow and NaN
    let scar = Trajectory::product(&ham, &vec![[-1.0, 0.0, 0.0]; l], 0);
    let mut ghz = vec![[0.0; 2]; 1 << l];
    ghz[0] = [0.5f64.sqrt(), 0.0];
    ghz[(1 << l) - 1] = [0.0, 0.5f64.sqrt()];
    for ell in 1..l {
        for psi in [&traj.psi, &scar.psi] {
            let (s, s2) = entropies(&block_spectrum(psi, l, ell));
            assert!(s.abs() < 1e-10 && s2.abs() < 1e-10, "product state, ℓ = {ell}: {s}");
        }
        let (s, s2) = entropies(&block_spectrum(&ghz, l, ell));
        let ln2 = 2f64.ln();
        assert!((s - ln2).abs() < 1e-10 && (s2 - ln2).abs() < 1e-10, "GHZ, ℓ = {ell}: {s}");
    }
}

/// A pure entangled ρ (random product state evolved with the full H, γ = 0): the operator entanglement of the exact
/// Pauli-basis ρ is twice the state entanglement of the same state evolved as a vector, for both entropies.
#[test]
fn operator_entanglement_of_a_pure_state() {
    let p = Params::random_c(6, &mut Rng::new(31));
    let mut rng = Rng::new(32);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let liou = Liouvillian::new(&p);
    assert!(liou.is_full());
    let mut v = liou.product_state(&n);
    let mut prop = Propagator::new(&liou, 0.0, 0.5);
    let ham = Hamiltonian::new(&p);
    let mut traj = Trajectory::product(&ham, &n, 0);
    for _ in 0..4 {
        prop.step(&mut v);
        traj.unitary(0.5);
    }
    for ell in [1, 2, 3] {
        let (s_op, s2_op) = entropies(&operator_weights(&v, p.l, ell));
        let (s, s2) = entropies(&block_spectrum(&traj.psi, p.l, ell));
        assert!(s > 0.1, "the state should be entangled (S = {s})");
        assert!((s_op - 2.0 * s).abs() < 1e-8 && (s2_op - 2.0 * s2).abs() < 1e-8, "ℓ = {ell}: {s_op} vs 2 × {s}");
    }
    let st = operator_stats(&v, p.l);
    assert!((st.purity - 1.0).abs() < 1e-10, "pure state: Tr ρ² = {}", st.purity);
    assert!((st.size.iter().sum::<f64>() - 1.0).abs() < 1e-12 && (st.support.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

/// σᶻ dephasing: d ln Tr ρ² / dt = −4γ ⟨n_xy⟩ with weights ∝ r_P² (H conserves Σ r_P²).
#[test]
fn purity_decay_identity() {
    let p = Params::random_c(6, &mut Rng::new(41));
    let liou = Liouvillian::new(&p);
    let gamma = 0.1;
    let mut v = liou.initial_state();
    let mut prop = Propagator::new(&liou, gamma, 0.5);
    let (h, mut fine) = (1e-4, Propagator::new(&liou, gamma, 1e-4));
    for _ in 0..3 {
        prop.step(&mut v);
        let st = operator_stats(&v, p.l);
        let mut w = v.clone();
        fine.step(&mut w);
        let rate = (operator_stats(&w, p.l).purity.ln() - st.purity.ln()) / h;
        assert!((rate + 4.0 * gamma * st.mean_nxy).abs() < 1e-3 * 4.0 * gamma * st.mean_nxy, "{rate} vs {}", -4.0 * gamma * st.mean_nxy);
    }
}

/// 2 × 2 complex matrices (re, im) for the single-spin reference of `channels_with_free_spins`; index 0 = |↑⟩.
type M2 = [[(f64, f64); 2]; 2];
const PAULI: [M2; 3] = [
    [[(0.0, 0.0), (1.0, 0.0)], [(1.0, 0.0), (0.0, 0.0)]],
    [[(0.0, 0.0), (0.0, -1.0)], [(0.0, 1.0), (0.0, 0.0)]],
    [[(1.0, 0.0), (0.0, 0.0)], [(0.0, 0.0), (-1.0, 0.0)]],
];
/// σ⁻ = |↓⟩⟨↑|
const LOWER: M2 = [[(0.0, 0.0), (0.0, 0.0)], [(1.0, 0.0), (0.0, 0.0)]];
fn mul(a: &M2, b: &M2) -> M2 {
    let cm = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let (u, w) = (cm(a[i][0], b[0][j]), cm(a[i][1], b[1][j]));
            (u.0 + w.0, u.1 + w.1)
        })
    })
}
/// a + c · b
fn add(a: &M2, b: &M2, c: f64) -> M2 {
    std::array::from_fn(|i| std::array::from_fn(|j| (a[i][j].0 + c * b[i][j].0, a[i][j].1 + c * b[i][j].1)))
}
fn scale(a: &M2, c: f64) -> M2 {
    add(&[[(0.0, 0.0); 2]; 2], a, c)
}
fn dagger(a: &M2) -> M2 {
    std::array::from_fn(|i| std::array::from_fn(|j| (a[j][i].0, -a[j][i].1)))
}

/// Free spins (H_I = 0) with each channel: every site follows its own single-spin Lindblad equation, built here from
/// the jump operators (independently of the rate tables in noise.rs), integrated with RK4 and compared with the exact
/// Lindbladian in the full basis.
#[test]
fn channels_with_free_spins() {
    let p = Params::free_spins(4);
    let mut rng = Rng::new(51);
    let n: Vec<[f64; 3]> = (0..p.l).map(|_| random_direction(&mut rng)).collect();
    let gamma = 0.2;
    for channel in [Channel::X, Channel::Y, Channel::Depolarizing, Channel::Depol, Channel::Xyz, Channel::Decay, Channel::Thermal { nbar: 0.5 }] {
        let mut liou = Liouvillian::with_sector(&p, Sector::full(p.l));
        liou.set_channel(channel);
        let magnetization = Magnetization::new(&liou);
        let mut v = liou.product_state(&n);
        let mut prop = Propagator::new(&liou, gamma, 0.5);
        // reference: one spin, dρ/dt = −i[(h/2)σᶻ, ρ] + Σ_k (L_k ρ L_k† − ½{L_k†L_k, ρ}) with the jump operators written
        // out here (not taken from noise.rs), integrated as a 2 × 2 complex matrix
        let jumps: Vec<M2> = match channel {
            Channel::X => vec![scale(&PAULI[0], gamma.sqrt())],
            Channel::Y => vec![scale(&PAULI[1], gamma.sqrt())],
            Channel::Depolarizing => PAULI.iter().map(|s| scale(s, (gamma / 2.0).sqrt())).collect(),
            Channel::Depol => PAULI.iter().map(|s| scale(s, (gamma / 3.0).sqrt())).collect(),
            Channel::Xyz => PAULI.iter().map(|s| scale(s, gamma.sqrt())).collect(),
            Channel::Decay => vec![scale(&LOWER, gamma.sqrt())],
            Channel::Thermal { nbar } => {
                vec![scale(&LOWER, (gamma * (nbar + 1.0)).sqrt()), scale(&dagger(&LOWER), (gamma * nbar).sqrt())]
            }
            Channel::Z => unreachable!(),
        };
        let ham = scale(&PAULI[2], p.h / 2.0);
        let deriv = |rho: &M2| -> M2 {
            let comm = add(&mul(&ham, rho), &mul(rho, &ham), -1.0);
            let mut d: M2 = std::array::from_fn(|i| std::array::from_fn(|j| (comm[i][j].1, -comm[i][j].0))); // −i[H, ρ]
            for lk in &jumps {
                let ld = dagger(lk);
                let ldl = mul(&ld, lk);
                d = add(&d, &mul(&mul(lk, rho), &ld), 1.0);
                d = add(&d, &add(&mul(&ldl, rho), &mul(rho, &ldl), 1.0), -0.5);
            }
            d
        };
        let mut rhos: Vec<M2> = n
            .iter()
            .map(|r| [[(0.5 + r[2] / 2.0, 0.0), (r[0] / 2.0, -r[1] / 2.0)], [(r[0] / 2.0, r[1] / 2.0), (0.5 - r[2] / 2.0, 0.0)]])
            .collect();
        let mut worst = 0.0f64;
        for _ in 0..6 {
            prop.step(&mut v);
            for rho in rhos.iter_mut() {
                let h = 1e-3;
                for _ in 0..500 {
                    let k1 = deriv(rho);
                    let k2 = deriv(&add(rho, &k1, h / 2.0));
                    let k3 = deriv(&add(rho, &k2, h / 2.0));
                    let k4 = deriv(&add(rho, &k3, h));
                    let k = add(&add(&k1, &k4, 1.0), &add(&k2, &k3, 1.0), 2.0);
                    *rho = add(rho, &k, h / 6.0);
                }
            }
            let site = magnetization.per_site(&v);
            for (j, rho) in rhos.iter().enumerate() {
                // ⟨σ^a⟩ = Tr(ρ σ^a): x = 2 Re ρ₀₁, y = −2 Im ρ₀₁, z = ρ₀₀ − ρ₁₁
                let r = [2.0 * rho[0][1].0, -2.0 * rho[0][1].1, rho[0][0].0 - rho[1][1].0];
                for a in 0..3 {
                    worst = worst.max((site[a][j] - r[a]).abs());
                }
            }
        }
        assert!(worst < 1e-10, "{channel:?}: deviation {worst:e}");
    }
}

/// Diffusive trajectories with σˣ dephasing and depolarizing noise against the exact ρ (full H, random c), within
/// the statistical error.
#[test]
fn diffusive_channels_match_exact() {
    let p = Params::random_c(4, &mut Rng::new(61));
    let ham = Hamiltonian::new(&p);
    let bloch = reference_bloch(p.l, p.h, 0.0, None);
    let (gamma, dt, n_traj) = (0.2, 0.02, 3000);
    for channel in [Channel::X, Channel::Depolarizing] {
        let mut liou = Liouvillian::new(&p);
        liou.set_channel(channel);
        let magnetization = Magnetization::new(&liou);
        let mut v = liou.initial_state();
        let mut prop = Propagator::new(&liou, gamma, 0.5);
        let mut trajs: Vec<Trajectory> = (0..n_traj)
            .map(|k| Trajectory::product(&ham, &bloch, 7000 + k as u64).with_jumps(channel.hermitian_jumps().unwrap()))
            .collect();
        for _ in 0..4 {
            prop.step(&mut v);
            for traj in trajs.iter_mut() {
                for _ in 0..25 {
                    traj.step(gamma, dt);
                }
            }
            let exact = magnetization.measure(&v);
            for a in 0..3 {
                let x: Vec<f64> = trajs.iter().map(|t| t.magnetization()[a]).collect();
                let mean = x.iter().sum::<f64>() / n_traj as f64;
                let sd = (x.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n_traj - 1) as f64).sqrt();
                let err = sd / (n_traj as f64).sqrt();
                assert!((mean - exact[a]).abs() < 5.0 * err + 2e-3, "{channel:?}, axis {a}: {mean} vs {} (σ = {err:.1e})", exact[a]);
            }
        }
    }
}

/// Floquet schedule: d = smallest divisor of L that is ≥ 4, layer ℓ starts blocks at k ≡ ℓ − 1 (mod d), every site
/// starts exactly one block per step (so it gets one field rotation).
#[test]
fn floquet_schedule() {
    use open_exact_scars::floquet::{layer_count, layer_starts};
    let sizes = [4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 26];
    assert_eq!(sizes.map(layer_count), [4, 5, 6, 7, 4, 5, 4, 7, 4, 6, 4, 4, 13]);
    assert_eq!(layer_starts(10, 5), [4, 9]);
    assert_eq!(layer_starts(14, 3), [2, 9]);
    for l in sizes {
        let d = layer_count(l);
        let mut starts: Vec<usize> = (1..=d).flat_map(|layer| layer_starts(l, layer)).collect();
        starts.sort();
        assert_eq!(starts, (0..l).collect::<Vec<_>>(), "L = {l}");
    }
}

/// Floquet step at γ = 0 from the scar state: every interaction gate is the identity on the tower and the uniform
/// field layer maps the tower onto itself, so reference 1 holds to round-off for any dt. ρ at L = 6 (6 layers) and
/// 8 (4); the state vector also at L = 10 (5 layers, 2 idle sites per layer) and 14 (7 layers, 3 idle sites).
#[test]
fn floquet_scar_oscillations_are_exact() {
    use open_exact_scars::floquet::{per_site, product_state, Floquet, FloquetTraj};
    use open_exact_scars::trajectory::{per_site_expectations, product_amplitudes};
    for l in [6, 8, 10, 14] {
        let p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
        let dt = 0.3;
        let f = (l <= 8).then(|| Floquet::new(&p, &Channel::Z, 0.0, dt));
        let ft = FloquetTraj::new(&p, &Channel::Xyz, 0.0, dt);
        let mut r = f.as_ref().map(|_| product_state(&vec![[-1.0, 0.0, 0.0]; l]));
        let mut psi = product_amplitudes(&vec![[-1.0, 0.0, 0.0]; l]);
        let mut rng = Rng::new(1);
        let mut worst = 0.0f64;
        for step in 1..=100 {
            ft.step(&mut psi, &mut rng);
            let mut sets = vec![per_site_expectations(&psi, l)];
            if let (Some(f), Some(r)) = (&f, &mut r) {
                f.step(r);
                sets.push(per_site(r, l));
            }
            let (sin, cos) = (p.h * step as f64 * dt).sin_cos();
            for [x, y, z] in sets {
                for j in 0..l {
                    worst = worst.max((x[j] + cos).abs()).max((y[j] + sin).abs()).max(z[j].abs());
                }
            }
        }
        assert!(worst < 1e-12, "L = {l}: deviation {worst:e}");
    }
}

/// Open chain (blocks k = 0 … L − 4 only): the γ = 0 scar is exact for any dt (state vector, L = 8, 9, 12, rotated
/// start), and every gate of `step_gates` equals the ring gate of the same block (same realization, 4 | L: same
/// layers, same folding), also for L = 48, beyond the 32 sites of the ring path.
#[test]
fn floquet_open_chain() {
    use open_exact_scars::floquet::{step_gates, FloquetTraj};
    use open_exact_scars::trajectory::{per_site_expectations, product_amplitudes};
    for l in [8, 9, 12] {
        let p = Params { periodic: false, ..Params::random_c(l, &mut Rng::new(1000 + l as u64)) };
        let (dt, phase) = (0.3, 0.7);
        let ft = FloquetTraj::new(&p, &Channel::Xyz, 0.0, dt);
        let mut psi = product_amplitudes(&vec![[-f64::cos(phase), -f64::sin(phase), 0.0]; l]);
        let mut rng = Rng::new(1);
        let mut worst = 0.0f64;
        for step in 1..=60 {
            ft.step(&mut psi, &mut rng);
            let [x, y, z] = per_site_expectations(&psi, l);
            let (sin, cos) = (phase + p.h * step as f64 * dt).sin_cos();
            for j in 0..l {
                worst = worst.max((x[j] + cos).abs()).max((y[j] + sin).abs()).max(z[j].abs());
            }
        }
        assert!(worst < 1e-12, "open L = {l}: deviation {worst:e}");
    }
    for l in [12, 16] {
        let ring = Params::random_c(l, &mut Rng::new(1000 + l as u64));
        let open = Params { periodic: false, ..ring.clone() };
        let ring_gates = step_gates(&ring, 0.1);
        let open_gates = step_gates(&open, 0.1);
        assert_eq!(open_gates.len(), l - 3);
        let mut matched = 0;
        for (k, w) in &open_gates {
            let (_, w_ring) = ring_gates.iter().find(|(kr, _)| kr == k).unwrap();
            let diff = w.iter().flatten().zip(w_ring.iter().flatten()).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).fold(0.0, f64::max);
            assert!(diff < 1e-15, "L = {l}, block {k}: {diff:e}");
            matched += 1;
        }
        // same order of application: the open list is the ring list without the blocks that wrap around
        let ring_order: Vec<usize> = ring_gates.iter().map(|g| g.0).filter(|&k| k + 3 < l).collect();
        assert_eq!(open_gates.iter().map(|g| g.0).collect::<Vec<_>>(), ring_order);
        assert_eq!(matched, l - 3);
    }
    let long = Params { periodic: false, ..Params::random_c(48, &mut Rng::new(1048)) };
    let gates = step_gates(&long, 0.1);
    assert_eq!(gates.len(), 45);
    for (_, w) in &gates {
        // unitary: W W† = 1
        for a in 0..16 {
            for b in 0..16 {
                let s = (0..16).fold([0.0, 0.0], |acc, c| {
                    let (x, y) = (w[a][c], w[b][c]);
                    [acc[0] + x[0] * y[0] + x[1] * y[1], acc[1] + x[1] * y[0] - x[0] * y[1]]
                });
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((s[0] - target).abs() < 1e-13 && s[1].abs() < 1e-13);
            }
        }
    }
}

/// Heisenberg picture of the Floquet step: Tr[A F(ρ)] = Tr[F†(A) ρ] for random coordinates with noise (xyz, γ = 0.2),
/// and at γ = 0 the adjoint undoes the step (unitary: F† F = 1). Random c, L = 6.
#[test]
fn floquet_adjoint_is_the_heisenberg_step() {
    use open_exact_scars::floquet::Floquet;
    let l = 6;
    let p = Params::random_c(l, &mut Rng::new(1006));
    let mut rng = Rng::new(7);
    let n = 1usize << (2 * l);
    let random = |rng: &mut Rng| -> Vec<f64> { (0..n).map(|_| rng.gaussian()).collect() };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    for gamma in [0.2, 0.0] {
        let f = Floquet::new(&p, &Channel::Xyz, gamma, 0.1);
        let fa = f.adjoint();
        let (a, r) = (random(&mut rng), random(&mut rng));
        let (mut fr, mut fa_a) = (r.clone(), a.clone());
        f.step(&mut fr);
        fa.step(&mut fa_a);
        let (lhs, rhs) = (dot(&a, &fr), dot(&fa_a, &r));
        assert!((lhs - rhs).abs() < 1e-10 * lhs.abs().max(1.0), "γ = {gamma}: {lhs} against {rhs}");
        if gamma == 0.0 {
            let mut back = fr.clone();
            fa.step(&mut back);
            let err = back.iter().zip(&r).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(err < 1e-12, "F† F r − r = {err:e}");
        }
    }
}

/// Floquet step with H_I = 0: only the exact single-site factor acts, so for any dt the transverse magnetization
/// decays as e^(−2γt) (σᶻ) or e^(−4γt) (xyz, jumps √γ σ^α), and m_z as 1 or e^(−4γt).
#[test]
fn floquet_free_spins_are_exact() {
    use open_exact_scars::floquet::{per_site, product_state, Floquet};
    let p = Params::free_spins(8);
    let (gamma, dt) = (0.1, 0.3);
    let n0 = [-0.6, 0.0, 0.8];
    for (channel, rate_xy, rate_z) in [(Channel::Z, 2.0, 0.0), (Channel::Xyz, 4.0, 4.0)] {
        let f = Floquet::new(&p, &channel, gamma, dt);
        let mut r = product_state(&vec![n0; p.l]);
        let mut worst = 0.0f64;
        for step in 1..=50 {
            f.step(&mut r);
            let t = step as f64 * dt;
            let (sin, cos) = (p.h * t).sin_cos();
            let (dxy, dz) = ((-rate_xy * gamma * t).exp(), (-rate_z * gamma * t).exp());
            let [x, y, z] = per_site(&r, p.l);
            for j in 0..p.l {
                worst = worst
                    .max((x[j] - n0[0] * cos * dxy).abs())
                    .max((y[j] - n0[0] * sin * dxy).abs())
                    .max((z[j] - n0[2] * dz).abs());
            }
        }
        assert!(worst < 1e-13, "{channel:?}: deviation {worst:e}");
    }
}

/// The Floquet evolution converges to the exact one (Taylor series of e^{𝓛t}) at first order in dt: random c, a
/// random product state, γ = 0.1, t = 1, σᶻ and xyz noise; error over all 4^L Pauli coordinates.
#[test]
fn floquet_converges_at_first_order() {
    use open_exact_scars::floquet::{product_state, Floquet};
    for l in [6, 8] {
        let p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
        let mut rng = Rng::new(11);
        let bloch: Vec<[f64; 3]> = (0..l).map(|_| random_direction(&mut rng)).collect();
        let gamma = 0.1;
        for channel in [Channel::Z, Channel::Xyz] {
            let mut liou = Liouvillian::with_sector(&p, Sector::full(l));
            liou.set_channel(channel);
            let mut exact = liou.product_state(&bloch);
            let mut prop = Propagator::new(&liou, gamma, 0.1);
            for _ in 0..10 {
                prop.step(&mut exact);
            }
            let error = |dt: f64| {
                let f = Floquet::new(&p, &channel, gamma, dt);
                let mut r = product_state(&bloch);
                for _ in 0..(1.0 / dt).round() as usize {
                    f.step(&mut r);
                }
                r.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            };
            let (e1, e2) = (error(0.02), error(0.01));
            assert!(e2 < 1e-2 && (0.45..0.55).contains(&(e2 / e1)), "L = {l}, {channel:?}: errors {e1:e}, {e2:e}");
        }
    }
}

/// Floquet trajectories average to the Floquet ρ of the same dt (no time-step error between them): L = 6 (6 layers)
/// and 8, random product state, γ = 0.2, dt = 0.25, xyz and σᶻ noise, 2000 trajectories, t ≤ 2.5; per-site ⟨σ^α_j⟩
/// against ρ in units of the standard error.
#[test]
fn floquet_trajectories_match_floquet_rho() {
    use open_exact_scars::floquet::{per_site, product_state, Floquet, FloquetTraj};
    use open_exact_scars::trajectory::{per_site_expectations, product_amplitudes};
    for (l, channel) in [(6, Channel::Xyz), (8, Channel::Z)] {
        let p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
        let mut rng = Rng::new(12);
        let bloch: Vec<[f64; 3]> = (0..l).map(|_| random_direction(&mut rng)).collect();
        let (gamma, dt, n) = (0.2, 0.25, 2000);
        let f = Floquet::new(&p, &channel, gamma, dt);
        let ft = FloquetTraj::new(&p, &channel, gamma, dt);
        let mut r = product_state(&bloch);
        let mut trajs: Vec<_> = (0..n).map(|k| (product_amplitudes(&bloch), Rng::new(500 + k as u64))).collect();
        let (mut sq, mut worst, mut count) = (0.0, 0.0f64, 0);
        for _ in 0..10 {
            f.step(&mut r);
            let exact = per_site(&r, l);
            let mut sum = [vec![0.0; l], vec![0.0; l], vec![0.0; l]];
            let mut sum2 = [vec![0.0; l], vec![0.0; l], vec![0.0; l]];
            for (psi, rng) in trajs.iter_mut() {
                ft.step(psi, rng);
                let m = per_site_expectations(psi, l);
                for a in 0..3 {
                    for j in 0..l {
                        sum[a][j] += m[a][j];
                        sum2[a][j] += m[a][j] * m[a][j];
                    }
                }
            }
            for a in 0..3 {
                for j in 0..l {
                    let mean = sum[a][j] / n as f64;
                    let var = sum2[a][j] / n as f64 - mean * mean;
                    if var < 1e-20 {
                        // the same in every trajectory (σᶻ after the first step: the noise is applied last)
                        assert!((mean - exact[a][j]).abs() < 1e-10, "L = {l}, {channel:?}: deterministic component off");
                        continue;
                    }
                    let se = (var / (n - 1) as f64).sqrt();
                    let z = (mean - exact[a][j]) / se;
                    sq += z * z;
                    worst = worst.max(z.abs());
                    count += 1;
                }
            }
        }
        let rms = (sq / count as f64).sqrt();
        assert!((0.7..1.3).contains(&rms) && worst < 5.0, "L = {l}, {channel:?}: rms {rms:.2}, max {worst:.2} standard errors");
    }
}

/// The new trajectory observables average to the Floquet ρ values: ⟨A⟩, ⟨B⟩ (three-site, triple_expectation) and the
/// singlet sum Σ_j ⟨R_{j,j+1}⟩ (singlet_sum) of `floquet_traj --triple 1 --sum-r 1`, scar state, xyz noise, L = 6.
#[test]
fn floquet_trajectories_match_rho_triple_and_singlets() {
    use open_exact_scars::floquet::{product_state, singlet_sum, triple, Floquet, FloquetTraj};
    use open_exact_scars::noise::Channel;
    use open_exact_scars::trajectory::{product_amplitudes, singlet_sum as psi_singlets, triple_expectation};
    let l = 6;
    let p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
    let bloch = vec![[-1.0, 0.0, 0.0]; l];
    let (gamma, dt, n) = (0.2, 0.25, 2000);
    let f = Floquet::new(&p, &Channel::Xyz, gamma, dt);
    let ft = FloquetTraj::new(&p, &Channel::Xyz, gamma, dt);
    let mut r = product_state(&bloch);
    let mut trajs: Vec<_> = (0..n).map(|k| (product_amplitudes(&bloch), Rng::new(900 + k as u64))).collect();
    let (mut sq, mut worst, mut count) = (0.0, 0.0f64, 0);
    for _ in 0..10 {
        f.step(&mut r);
        let [a, b] = triple(&r, l);
        let exact = [a, b, singlet_sum(&r, l)];
        let (mut sum, mut sum2) = ([0.0; 3], [0.0; 3]);
        for (psi, rng) in trajs.iter_mut() {
            ft.step(psi, rng);
            let [a, b] = triple_expectation(psi, l);
            for (k, x) in [a, b, psi_singlets(psi, l)].into_iter().enumerate() {
                sum[k] += x;
                sum2[k] += x * x;
            }
        }
        for k in 0..3 {
            let mean = sum[k] / n as f64;
            let se = ((sum2[k] / n as f64 - mean * mean) / (n - 1) as f64).sqrt();
            let z = (mean - exact[k]) / se;
            sq += z * z;
            worst = worst.max(z.abs());
            count += 1;
        }
    }
    let rms = (sq / count as f64).sqrt();
    assert!((0.5..1.5).contains(&rms) && worst < 5.0, "rms {rms:.2}, max {worst:.2} standard errors");
}

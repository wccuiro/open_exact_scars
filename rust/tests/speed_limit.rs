//! Checks of `speed_limit` (the speed-limit binary): local terms, analytic eigenvalues, the scar QSL, free spins,
//! Lanczos against dense eigenvalues, the typicality OTOC against the Heisenberg evolution in the Pauli basis.

use std::collections::BTreeMap;

use open_exact_scars::entanglement::{hermitian_eigenvalues, sym_eigenvalues};
use open_exact_scars::model::{bond_terms, dm_bond_terms, hamiltonian_terms, Params};
use open_exact_scars::pauli::Pauli;
use open_exact_scars::speed_limit::{self as sl, Variant};
use open_exact_scars::trajectory::{product_amplitudes, reference_bloch, Hamiltonian, Rng};

fn eigenvalues(terms: &[(Pauli, f64)], sites: &[usize]) -> Vec<f64> {
    let (re, im) = sl::local_matrix(terms, sites);
    hermitian_eigenvalues(&re, &im, 1 << sites.len())
}

#[test]
fn local_terms_reconstruct_h() {
    for v in Variant::ALL {
        for l in [6, 8] {
            let p = v.params(l);
            let mut sum: BTreeMap<Pauli, f64> = BTreeMap::new();
            for j in 0..l {
                let (one, int) = sl::split_one_site(bond_terms(&p, j));
                assert!(int.iter().all(|&(s, _)| sl::weight(s) >= 2));
                for (s, c) in one.into_iter().chain(int).chain(dm_bond_terms(&p, j)) {
                    *sum.entry(s).or_insert(0.0) += c;
                }
                *sum.entry(Pauli::single(2, j)).or_insert(0.0) += p.h / 2.0;
            }
            // the same through the exported pieces
            let mut exported: BTreeMap<Pauli, f64> = BTreeMap::new();
            for (_, _, s, c) in sl::local_terms(&p) {
                *exported.entry(s).or_insert(0.0) += c;
            }
            let h: BTreeMap<Pauli, f64> = hamiltonian_terms(&p).into_iter().collect();
            for map in [&sum, &exported] {
                let keys: std::collections::BTreeSet<Pauli> = map.keys().chain(h.keys()).copied().collect();
                for k in keys.into_iter().filter(|&k| k != Pauli::IDENTITY) {
                    let d = map.get(&k).unwrap_or(&0.0) - h.get(&k).unwrap_or(&0.0);
                    assert!(d.abs() < 1e-13, "{} L = {l}: {} off by {d}", v.name(), sl::pauli_label(k, l));
                }
            }
        }
    }
}

#[test]
fn analytic_local_eigenvalues() {
    let (l, j) = (8, 3);
    let sites = [j - 1, j, j + 1, j + 2];
    let p = Variant::UniformDm.params(l);
    let s3 = 3f64.sqrt();
    let full = eigenvalues(&bond_terms(&p, j), &sites);
    assert!((full[0] + 3.0).abs() < 1e-12 && (full[15] - (1.0 + 2.0 * s3)).abs() < 1e-12, "h_I: {full:?}");
    let (_, int) = sl::split_one_site(bond_terms(&p, j));
    let int = eigenvalues(&int, &sites);
    // h_I^int: −3 … 1 + 3√3/2
    assert!((int[0] + 3.0).abs() < 1e-12 && (int[15] - (1.0 + 1.5 * s3)).abs() < 1e-12, "h_I^int: {int:?}");
    let dm = eigenvalues(&dm_bond_terms(&p, j), &[j, j + 1]);
    for (e, x) in dm.iter().zip([-s3 / 2.0, 0.0, 0.0, s3 / 2.0]) {
        assert!((e - x).abs() < 1e-12, "h_DM: {dm:?}");
    }
}

#[test]
fn scar_qsl_is_exact() {
    for v in Variant::ALL {
        for l in [6, 8] {
            let p = v.params(l);
            let ham = Hamiltonian::new(&p);
            let scar = product_amplitudes(&reference_bloch(l, p.h, 0.0, None));
            let mut hpsi = vec![[0.0; 2]; scar.len()];
            ham.apply(&scar, &mut hpsi);
            let e = sl::inner(&scar, &hpsi)[0];
            let de = (sl::inner(&hpsi, &hpsi)[0] - e * e).sqrt();
            assert!(e.abs() < 1e-12, "{} L = {l}: E = {e}", v.name());
            assert!((de - p.h * (l as f64).sqrt() / 2.0).abs() < 1e-12, "{} L = {l}: dE = {de}", v.name());
            let (vals, w) = sl::spectral_measure(&ham, &scar, 300);
            assert!(vals.len() <= l + 1, "the scar state lives in the tower");
            for k in 0..=35 {
                let t = 0.1 * k as f64;
                let exact = (p.h * t / 2.0).cos().powi(2 * l as i32);
                assert!((sl::fidelity(&vals, &w, t) - exact).abs() < 1e-12, "{} L = {l} t = {t}", v.name());
            }
            let psi_t = sl::evolve(&ham, scar.clone(), 3.5);
            let o = sl::inner(&scar, &psi_t);
            let exact = (p.h * 3.5 / 2.0).cos().powi(2 * l as i32);
            assert!((o[0] * o[0] + o[1] * o[1] - exact).abs() < 1e-12);
        }
    }
}

#[test]
fn scar_reference_phase() {
    // e^{−iHt}|ψ₀(t_kick)⟩ equals ScarCone::reference with its global phase, for every variant
    for v in Variant::ALL {
        let l = 8;
        let p = v.params(l);
        let ham = Hamiltonian::new(&p);
        for tk in [0.0, 5.0] {
            let mut cone = sl::ScarCone::new(&ham, p.h, l / 2, 2, tk);
            let mut psi = product_amplitudes(&reference_bloch(l, p.h, tk, None));
            for _ in 0..7 {
                cone.advance(0.13);
                psi = sl::evolve(&ham, psi, 0.13);
                let r = cone.reference();
                let d = r.iter().zip(&psi).map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).fold(0.0, f64::max);
                assert!(d < 1e-12, "{} t_kick = {tk}: {d}", v.name());
            }
        }
    }
}

#[test]
fn free_spins_have_no_light_cone() {
    let l = 8;
    let p = Params::free_spins(l);
    let ham = Hamiltonian::new(&p);
    for (alpha, tk) in [(2, 0.0), (2, 5.0), (1, 0.0)] {
        let mut cone = sl::ScarCone::new(&ham, p.h, l / 2, alpha, tk);
        for _ in 0..10 {
            cone.advance(0.2);
            let s = cone.measure();
            for beta in 0..3 {
                for j in (0..l).filter(|&j| j != l / 2) {
                    assert!(s.g[beta][j] < 1e-13, "G = {} at j = {j}", s.g[beta][j]);
                    assert!(s.delta[beta][j].abs() < 1e-13);
                }
            }
        }
    }
    let mut rng = Rng::new(3);
    let psi = sl::haar_state(l, &mut rng);
    let sites: Vec<usize> = (0..l).collect();
    for (alpha, beta) in [(2, 2), (0, 0), (0, 2)] {
        let val = sl::otoc_typical(&ham, &psi, 1.3, alpha, l / 2, beta, &sites);
        for j in (0..l).filter(|&j| j != l / 2) {
            assert!(((1.0 - val[j]) / 2.0).abs() < 1e-13, "C² = {} at j = {j}", (1.0 - val[j]) / 2.0);
        }
    }
}

#[test]
fn lanczos_extremes_match_dense() {
    let l = 6;
    let sites: Vec<usize> = (0..l).collect();
    for v in Variant::ALL {
        let p = v.params(l);
        let dense = eigenvalues(&hamiltonian_terms(&p), &sites);
        let ham = Hamiltonian::new(&p);
        let (e0, emax, _, _, _) = sl::extreme_eigenvalues(&ham, 200, 1e-12);
        assert!((e0 - dense[0]).abs() < 1e-11, "{}: {e0} vs {}", v.name(), dense[0]);
        assert!((emax - dense[63]).abs() < 1e-11, "{}: {emax} vs {}", v.name(), dense[63]);
    }
}

#[test]
fn tridiagonal_eigen_matches_dense() {
    let mut rng = Rng::new(11);
    let n = 40;
    let d: Vec<f64> = (0..n).map(|_| rng.gaussian()).collect();
    let e: Vec<f64> = (0..n - 1).map(|_| rng.gaussian()).collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        a[i * n + i] = d[i];
        if i + 1 < n {
            a[i * n + i + 1] = e[i];
            a[(i + 1) * n + i] = e[i];
        }
    }
    let dense = sym_eigenvalues(a, n);
    let (vals, first, last) = sl::tridiagonal_eigen(&d, &e);
    for (x, y) in vals.iter().zip(&dense) {
        assert!((x - y).abs() < 1e-12);
    }
    // the components of normalized eigenvectors: Σ_k z_{0k}² = 1
    assert!((first.iter().map(|z| z * z).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((last.iter().map(|z| z * z).sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn typicality_otoc_matches_heisenberg() {
    let l = 6;
    let (dt, steps) = (0.1, 7);
    let t = dt * steps as f64;
    let sites: Vec<usize> = (0..l).collect();
    for v in Variant::ALL {
        let p = v.params(l);
        let ham = Hamiltonian::new(&p);
        for (alpha, beta) in [(2, 2), (0, 0), (2, 1)] {
            // average over the computational basis = the normalized trace
            let mut avg = vec![0.0; l];
            for s in 0..1usize << l {
                let mut psi = vec![[0.0; 2]; 1 << l];
                psi[s] = [1.0, 0.0];
                for (a, x) in avg.iter_mut().zip(sl::otoc_typical(&ham, &psi, t, alpha, l / 2, beta, &sites)) {
                    *a += x / (1 << l) as f64;
                }
            }
            let weights = sl::pauli_otoc(&p, alpha, l / 2, dt, steps);
            let total: f64 = weights[steps][0].iter().sum();
            assert!((total - 1.0).abs() < 1e-12, "Heisenberg evolution is unitary: {total}");
            for j in 0..l {
                let c2_typ = (1.0 - avg[j]) / 2.0;
                let c2_pauli = sl::otoc_from_weights(&weights[steps][j], beta);
                assert!((c2_typ - c2_pauli).abs() < 1e-12, "{} ({alpha}, {beta}) j = {j}: {c2_typ} vs {c2_pauli}", v.name());
            }
        }
    }
}

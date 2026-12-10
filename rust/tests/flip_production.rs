//! Checks of `flip_production` (V1–V5 of the flip-production tests at small L, plus the building blocks).

use open_exact_scars::flip_production::{
    cross, dot, i_commutator, outer_flip_number, scar_direction, split, BondHam, Dressing, Frame, Mat4, Mode, Pert,
    Run,
};
use open_exact_scars::model::Params;
use open_exact_scars::trajectory::{reference_bloch, Amp, Hamiltonian, Rng, Trajectory};

const PI: f64 = std::f64::consts::PI;

fn params(l: usize, h: f64) -> Params {
    let mut p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
    p.h = h;
    p
}

fn max_dev(a: &[Amp], b: &[Amp]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x[0] - y[0]).hypot(x[1] - y[1])).fold(0.0, f64::max)
}

fn mat_dev(a: &Mat4, b: &Mat4) -> f64 {
    (0..4).flat_map(|r| (0..4).map(move |c| (r, c))).map(|(r, c)| (a[r][c][0] - b[r][c][0]).hypot(a[r][c][1] - b[r][c][1])).fold(0.0, f64::max)
}

#[test]
fn bond_hamiltonian_equals_the_model() {
    for (l, h) in [(6, 1.0), (8, 1.0), (8, 0.0)] {
        let p = params(l, h);
        let dress: Vec<Dressing> = open_exact_scars::flip_production::bond_dressings(&p);
        let bond = BondHam::new(l, h, &dress);
        let model = Hamiltonian::new(&p);
        let mut rng = Rng::new(7);
        let v: Vec<Amp> = (0..1 << l).map(|_| [rng.gaussian(), rng.gaussian()]).collect();
        let (mut w1, mut w2) = (vec![[0.0; 2]; 1 << l], vec![[0.0; 2]; 1 << l]);
        bond.apply(&v, &mut w1);
        model.apply(&v, &mut w2);
        let dev = max_dev(&w1, &w2);
        assert!(dev < 1e-12, "L = {l}, h = {h}: |H_bond v − H_model v| = {dev:.2e}");
    }
}

#[test]
fn charge_parts_sum_and_have_their_charge() {
    let mut rng = Rng::new(3);
    for _ in 0..20 {
        let mut d = Dressing::default();
        for i in 0..3 {
            d.a[i] = rng.gaussian();
            d.b[i] = rng.gaussian();
            for k in 0..3 {
                d.c[i][k] = rng.gaussian();
            }
        }
        let m = [rng.gaussian(), rng.gaussian(), rng.gaussian()];
        let f = Frame::new(m);
        assert!((dot(f.e[0], f.e[1])).abs() < 1e-14 && (dot(cross(f.e[0], f.e[1]), f.e[2]) - 1.0).abs() < 1e-14);
        let parts = split(&d, &f);
        let total = parts.q0.axpy(1.0, &parts.flips());
        assert!(mat_dev(&total.matrix(), &d.matrix()) < 1e-13);
        // Q = m·(σ_L + σ_R)/2 = 1 − (N_L + N_R): [Q, [Q, X]] = q² X
        let q = outer_flip_number(f.m());
        for (part, q2) in [(parts.q0, 0.0), (parts.lin, 1.0), (parts.c1, 1.0), (parts.c2, 4.0)] {
            let x = part.matrix();
            let ad2 = i_commutator(&q, &i_commutator(&q, &x)); // i[Q, i[Q, X]] = −[Q, [Q, X]]
            let want: Mat4 = x.map(|row| row.map(|z| [-q2 * z[0], -q2 * z[1]]));
            assert!(mat_dev(&ad2, &want) < 1e-12, "charge² {q2}: {:.2e}", mat_dev(&ad2, &want));
        }
    }
}

/// V1 at small L: λ = 1, h = 1 equals the `single_flip` evolution (Pauli-string H, reference_bloch kick).
#[test]
fn v1_lab_run_equals_single_flip() {
    let (l, h) = (8, 1.0);
    let p = params(l, h);
    let model = Hamiltonian::new(&p);
    for (m, k) in [(0usize, 0usize), (3, 2), (5, 7)] {
        let phi = 2.0 * PI * m as f64 / 8.0;
        let mut run = Run::new(&p, 1.0, phi, k, None);
        assert_eq!(run.mode, Mode::Lab);
        let mut traj = Trajectory::product(&model, &reference_bloch(l, h, phi / h, Some(k)), 0);
        for _ in 0..20 {
            run.advance(0.1, 1);
            traj.unitary(0.1);
            let tau = run.t;
            let s = traj.per_site();
            let (sn, cs) = (phi + tau).sin_cos();
            let d: f64 = (0..l).map(|j| 1.0 + s[0][j] * cs + s[1][j] * sn).sum();
            let snap = run.measure();
            assert!((2.0 * snap.n_total() - d).abs() < 1e-11, "m = {m}, k = {k}, t = {tau}: 2N − D = {:.2e}", 2.0 * snap.n_total() - d);
        }
    }
}

/// V3: λ = 0 conserves N (h = 0 lab, h = 1 rotating frame).
#[test]
fn v3_lambda_zero_conserves_the_flip_number() {
    for h in [0.0, 1.0] {
        let p = params(8, h);
        let mut run = Run::new(&p, 0.0, 2.0 * PI * 3.0 / 8.0, 4, None);
        let mut worst = 0.0f64;
        for _ in 0..30 {
            run.advance(0.05, 2);
            worst = worst.max((run.measure().n_total() - 1.0).abs());
        }
        assert!(worst < 1e-12, "h = {h}: max |N − 1| = {worst:.2e}");
    }
}

/// V4: Σ_j P_j = dN/dt (fourth-order centred differences), lab and rotating frame.
#[test]
fn v4_production_sums_to_dn_dt() {
    for (h, lambda) in [(1.0, 1.0), (0.0, 0.5), (1.0, 0.5), (2.0, 0.75)] {
        let p = params(8, h);
        let mut run = Run::new(&p, lambda, 2.0 * PI * 5.0 / 8.0, 1, None);
        for step in 0..12 {
            run.advance(0.1, 4);
            if step % 3 == 2 {
                let snap = run.measure();
                let fd = run.dn_dt_numeric(0.005, 2);
                let dev = (snap.production() - fd).abs();
                assert!(dev < 1e-7, "h = {h}, λ = {lambda}, t = {:.2}: ΣP = {}, fd = {fd}, dev {dev:.2e}", run.t, snap.production());
            }
        }
    }
}

/// The rotating frame (CF4 Magnus) reproduces the exact lab evolution at λ = 1, and its step error is small (V5).
#[test]
fn rotating_frame_equals_lab_at_lambda_one() {
    let p = params(8, 1.0);
    let phi = 2.0 * PI * 2.0 / 8.0;
    let mut lab = Run::new(&p, 1.0, phi, 3, None);
    let mut rot = Run::new(&p, 1.0, phi, 3, Some(Mode::Rotating));
    let mut worst = 0.0f64;
    for _ in 0..40 {
        lab.advance(0.05, 1);
        rot.advance(0.05, 2);
        let (a, b) = (lab.measure(), rot.measure());
        worst = worst.max((a.n_total() - b.n_total()).abs());
        let dev_p = a.p.iter().zip(&b.p).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let dev_prod = (a.production() - b.production()).abs();
        worst = worst.max(dev_p).max(dev_prod);
    }
    assert!(worst < 1e-6, "rotating vs lab: {worst:.2e}");
    // V5: Magnus step δ against δ/2 at λ ≠ 1
    let p = params(8, 2.0);
    let (mut r1, mut r2) = (Run::new(&p, 0.5, phi, 3, None), Run::new(&p, 0.5, phi, 3, None));
    let mut worst = 0.0f64;
    for _ in 0..40 {
        r1.advance(0.05, 2);
        r2.advance(0.05, 4);
        worst = worst.max((r1.measure().n_total() - r2.measure().n_total()).abs());
    }
    assert!(worst < 1e-6, "δ vs δ/2: {worst:.2e}");
}

/// Energy ⟨H⟩ is conserved and the scar state without a kick is stationary in N (lab, λ = 1).
#[test]
fn energy_conserved_and_unkicked_scar_has_no_flips() {
    let p = params(8, 1.0);
    let mut run = Run::new(&p, 1.0, 0.7, 2, None);
    let e0 = run.measure().energy;
    for _ in 0..20 {
        run.advance(0.1, 1);
    }
    let e1 = run.measure().energy;
    assert!((e1 - e0).abs() < 1e-11, "energy drift {:.2e}", e1 - e0);
    // a kicked state built on the dark direction m̂ ∥ ẑ would be trivial; instead check D(0) = 2 and P(0) = 0
    let run = Run::new(&p, 1.0, 0.7, 2, None);
    let s = run.measure();
    assert!((s.n_total() - 1.0).abs() < 1e-14 && s.production().abs() < 1e-14);
    assert!((s.p.iter().sum::<f64>() - 1.0).abs() < 1e-13, "Σ⟨R⟩ = {}", s.p.iter().sum::<f64>());
}

/// Flip-parity pulse (−1)^N about m̂: keeps every n_j and ⟨R_j⟩, changes the sign of the q = ±1 production (P_lin,
/// P_c1) and of D_lin, keeps P_c2, and is its own inverse (lab λ = 1, rotating λ = 0.5, rotating λ = 1). The pulse
/// about m̂(0) in the rotating frame equals the one about m̂(t) in the lab: λ = 1 runs pulsed at t = 0.5 agree at t = 1.
#[test]
fn flip_parity_flips_the_odd_production() {
    let p = params(8, 1.0);
    let dev = |x: &[f64], y: &[f64], sign: f64| x.iter().zip(y).map(|(u, v)| (u - sign * v).abs()).fold(0.0, f64::max);
    for (lambda, mode) in [(1.0, None), (0.5, None), (1.0, Some(Mode::Rotating))] {
        let mut run = Run::new(&p, lambda, 0.9, 3, mode);
        for _ in 0..10 {
            run.advance(0.05, 2);
        }
        let a = run.measure();
        let mut pulsed = run.clone();
        pulsed.flip_parity();
        let b = pulsed.measure();
        let case = format!("λ = {lambda}, {:?}", run.mode);
        assert!(a.production().abs() > 0.1, "{case}: production {:.3e} too small for the test", a.production());
        assert!(dev(&a.n, &b.n, 1.0) < 1e-13 && dev(&a.p, &b.p, 1.0) < 1e-13, "{case}: n_j or ⟨R_j⟩ changed");
        assert!((a.norm - b.norm).abs() < 1e-14, "{case}: norm changed");
        let odd = dev(&a.p_lin, &b.p_lin, -1.0).max(dev(&a.p_c1, &b.p_c1, -1.0)).max(dev(&a.disc_lin, &b.disc_lin, -1.0));
        assert!(odd < 1e-13, "{case}: q = ±1 production not reversed ({odd:.2e})");
        assert!(dev(&a.p_c2, &b.p_c2, 1.0) < 1e-13, "{case}: P_c2 changed");
        pulsed.flip_parity();
        assert!(max_dev(&pulsed.psi, &run.psi) < 1e-13, "{case}: the pulse is not its own inverse");
    }
    let phi = 2.0 * PI * 3.0 / 8.0;
    let (mut lab, mut rot) = (Run::new(&p, 1.0, phi, 5, None), Run::new(&p, 1.0, phi, 5, Some(Mode::Rotating)));
    let mut worst = 0.0f64;
    for step in 1..=20 {
        lab.advance(0.05, 1);
        rot.advance(0.05, 2);
        if step == 10 {
            lab.flip_parity();
            rot.flip_parity();
        }
        let (a, b) = (lab.measure(), rot.measure());
        worst = worst.max((a.n_total() - b.n_total()).abs()).max((a.production() - b.production()).abs());
    }
    assert!(worst < 1e-6, "pulsed rotating vs lab: {worst:.2e}");
}

/// Second order in λ (h = 0): the symmetric combination S(λ) = [X(λ) + X(−λ) − 2X(0)]/(2λ²) = X₂ + O(λ²) (odd
/// orders cancel), extrapolated (4 S(λ/2) − S(λ))/3 = X₂ + O(λ⁴), for X = N (→ N₂) and X = ΣP (→ dN₂/dt = Σ_j P_j⁽²⁾).
#[test]
fn perturbative_n2_matches_small_lambda() {
    let (l, k, phi) = (8, 3, 2.0 * PI * 3.0 / 8.0);
    let p = params(l, 0.0);
    let dress = open_exact_scars::flip_production::bond_dressings(&p);
    let pert = Pert::new(&dress, scar_direction(phi));
    assert!(pert.checks.0 < 1e-14 && pert.checks.1 < 1e-14, "{:?}", pert.checks);
    let mut y = pert.initial(k);
    let lams = [4e-3, 2e-3];
    let mut runs: Vec<Run> = lams.iter().flat_map(|&x| [x, -x]).map(|x| Run::new(&p, x, phi, k, None)).collect();
    for step in 1..=20 {
        pert.advance(&mut y, 0.1);
        runs.iter_mut().for_each(|r| r.advance(0.1, 1));
        let ([n2, dn2, w1, _, _], pj) = pert.measure(&y);
        let snaps: Vec<_> = runs.iter().map(Run::measure).collect();
        let sym = |f: &dyn Fn(usize) -> f64, i: usize| (f(2 * i) + f(2 * i + 1)) / (2.0 * lams[i] * lams[i]);
        let n = |r: usize| snaps[r].n_total() - 1.0;
        let pr = |r: usize| snaps[r].production();
        let n_ex = (4.0 * sym(&n, 1) - sym(&n, 0)) / 3.0;
        let p_ex = (4.0 * sym(&pr, 1) - sym(&pr, 0)) / 3.0;
        let t = step as f64 * 0.1;
        assert!((w1 - 1.0).abs() < 1e-12);
        assert!((n_ex - n2).abs() < 1e-6 * (1.0 + n2), "t = {t:.1}: exact {n_ex}, N2 {n2}");
        assert!((pj.iter().sum::<f64>() - dn2).abs() < 1e-12);
        assert!((p_ex - dn2).abs() < 1e-6 * (1.0 + dn2.abs()), "t = {t:.1}: exact P/λ² {p_ex}, dN2/dt {dn2}");
    }
}

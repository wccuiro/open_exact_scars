//! Checks of the one-magnon analysis (`quasiparticle.rs`): annihilation of the backgrounds and of |k = 0⟩, analytic
//! against numerical moments for several backgrounds, P₁HP₁, Lanczos spectral function against a dense resolvent,
//! norm and energy conservation.

use open_exact_scars::entanglement::{hermitian_eigenvalues, sym_eigenvalues};
use open_exact_scars::model::Params;
use open_exact_scars::quasiparticle::{self as qp, Frame};
use open_exact_scars::speed_limit::{inner, norm, Lanczos};
use open_exact_scars::trajectory::{Amp, Hamiltonian, Rng, Trajectory};

fn variants(l: usize) -> Vec<(&'static str, Params)> {
    vec![
        ("uniform", qp::h_i_params(Params::baseline(l))),
        ("random_c", qp::h_i_params(Params::random_c(l, &mut Rng::new(1000 + l as u64)))),
    ]
}

fn frames() -> Vec<(&'static str, Frame)> {
    let s = 1.0 / 3f64.sqrt();
    vec![
        ("down", Frame::new([0.0, 0.0, -1.0])),
        ("up", Frame::new([0.0, 0.0, 1.0])),
        ("minus_x", Frame::equatorial(0.0)),
        ("phi5", Frame::equatorial(5.0)),
        ("phi2", Frame::equatorial(2.0)),
        ("generic", Frame::new([0.3, -0.5, 0.8])),
        ("n111", Frame::new([s, s, s])),
    ]
}

fn h_norm(ham: &Hamiltonian, psi: &[Amp]) -> f64 {
    let mut out = vec![[0.0; 2]; psi.len()];
    ham.apply(psi, &mut out);
    norm(&out)
}

#[test]
fn backgrounds_and_k0_are_annihilated() {
    for l in [8, 9] {
        for (name, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for (fname, f) in frames() {
                let bg = qp::background(l, &f);
                assert!((norm(&bg) - 1.0).abs() < 1e-13);
                let r = h_norm(&ham, &bg);
                assert!(r < 1e-12, "{name} L={l} {fname}: ‖H|n̂⟩‖ = {r:e}");
                let k0 = qp::magnon_state(l, &f, &qp::plane_wave(l, 0));
                let r = h_norm(&ham, &k0);
                assert!(r < 1e-12, "{name} L={l} {fname}: ‖H|k=0⟩‖ = {r:e}");
            }
        }
    }
}

#[test]
fn frame_conventions() {
    // |↑'⟩ = S⁺|↓⟩ = |↑⟩ above |⇓⟩, |↑'⟩ = σᶻ|−⟩ = |+⟩ above |−⟩
    let f = Frame::new([0.0, 0.0, -1.0]);
    assert!((f.u[0][0][0] - 1.0).abs() < 1e-15 && f.u[1][0][0].abs() < 1e-15 && (f.u[1][1][0] - 1.0).abs() < 1e-15);
    let f = Frame::equatorial(0.0);
    let r = std::f64::consts::FRAC_1_SQRT_2;
    // |−⟩ = (|↑⟩ − |↓⟩)/√2 (up to a global phase), |↑'⟩ = σᶻ|−⟩
    let (d, u) = ([f.u[0][1], f.u[1][1]], [f.u[0][0], f.u[1][0]]);
    let ph = [d[0][0] / r, d[0][1] / r]; // phase of the |↑⟩ component
    assert!((d[1][0] + ph[0] * r).abs() < 1e-14 && (d[1][1] + ph[1] * r).abs() < 1e-14);
    assert!((u[0][0] - d[0][0]).abs() < 1e-14 && (u[1][0] + d[1][0]).abs() < 1e-14);
}

#[test]
fn analytic_moments_match_exact() {
    for l in [8, 9, 10] {
        for (name, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for (fname, f) in frames() {
                let amps = qp::bond_amplitudes(&p, &f);
                // plane waves and a random one-magnon wave packet
                let mut rng = Rng::new(17 + l as u64);
                let mut packets: Vec<Vec<[f64; 2]>> = (0..l).map(|m| qp::plane_wave(l, m)).collect();
                let mut rnd: Vec<[f64; 2]> = (0..l).map(|_| [rng.gaussian(), rng.gaussian()]).collect();
                let nr = rnd.iter().map(|a| a[0] * a[0] + a[1] * a[1]).sum::<f64>().sqrt();
                rnd.iter_mut().for_each(|a| *a = [a[0] / nr, a[1] / nr]);
                packets.push(rnd);
                for (m, psi1) in packets.iter().enumerate() {
                    let psi = qp::magnon_state(l, &f, psi1);
                    let (e, w) = qp::numeric_moments(&ham, &psi, &f);
                    let an = qp::analytic_moments(&amps, psi1);
                    let rest: f64 = w.iter().enumerate().filter(|(n, _)| !(1..=3).contains(n)).map(|(_, x)| x).sum();
                    let tag = format!("{name} L={l} {fname} m={m}");
                    assert!((e - an.energy).abs() < 1e-12, "{tag}: ε {e} vs {}", an.energy);
                    assert!((w[1] - an.p1).abs() < 1e-12, "{tag}: P1 {} vs {}", w[1], an.p1);
                    assert!((w[2] - an.p2).abs() < 1e-12, "{tag}: P2 {} vs {}", w[2], an.p2);
                    assert!((w[3] - an.p3).abs() < 1e-12, "{tag}: P3 {} vs {}", w[3], an.p3);
                    assert!(rest < 1e-24, "{tag}: weight outside 1–3 magnons {rest:e}");
                    // ΔE² to 1e-12; ΔE itself where it is not zero (√ of round-off for exact eigenstates, n̂ ∥ (1,1,1))
                    let var_num = w.iter().sum::<f64>() - e * e;
                    let var_an = an.h2() - an.energy * an.energy;
                    assert!((var_num - var_an).abs() < 1e-12, "{tag}: ΔE² {var_num} vs {var_an}");
                    let de_num = var_num.max(0.0).sqrt();
                    if var_an > 1e-8 {
                        assert!((de_num - an.delta_e()).abs() < 1e-12, "{tag}: ΔE {de_num} vs {}", an.delta_e());
                    }
                    if name == "uniform" && m < l {
                        let k = 2.0 * std::f64::consts::PI * m as f64 / l as f64;
                        let (ecf, decf) = qp::uniform_dispersion(&amps[0], k);
                        assert!((ecf - e).abs() < 1e-12 && (decf * decf - var_num).abs() < 1e-12, "{tag}: closed form");
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_closed_forms() {
    // above |⇓⟩ and |−⟩ (C₃ about (1,1,1) maps ẑ → x̂): g = −1, |A^R|² = |A^L|² = 2, A^{LR} = 0;
    // ε(k) = cos k − 1, ΔE² = 2(1 − cos k)(2 − cos k − cos 2k)
    let p = qp::h_i_params(Params::baseline(12));
    for f in [Frame::new([0.0, 0.0, -1.0]), Frame::equatorial(0.0)] {
        let a = qp::bond_amplitudes(&p, &f)[0];
        assert!((a.g + 1.0).abs() < 1e-14);
        assert!((a.ar[0].powi(2) + a.ar[1].powi(2) - 2.0).abs() < 1e-14);
        assert!(a.alr[0].abs() + a.alr[1].abs() < 1e-14);
        for m in 0..12 {
            let k = 2.0 * std::f64::consts::PI * m as f64 / 12.0;
            let (e, de) = qp::uniform_dispersion(&a, k);
            assert!((e - (k.cos() - 1.0)).abs() < 1e-14);
            let v = 2.0 * (1.0 - k.cos()) * (2.0 - k.cos() - (2.0 * k).cos());
            assert!((de * de - v).abs() < 1e-13);
        }
    }
    // equatorial φ: g = 1 − 2(cos φ + sin φ), |A^R|² = 2 − sin 2φ; n̂ = ±(1,1,1)/√3: no leakage, g = 1 ± 2√3
    for phi in [0.3, 1.7, 5.0] {
        let a = qp::bond_amplitudes(&p, &Frame::equatorial(phi))[0];
        assert!((a.g - (1.0 - 2.0 * (phi.cos() + phi.sin()))).abs() < 1e-14);
        assert!((a.ar[0].powi(2) + a.ar[1].powi(2) - (2.0 - (2.0 * phi).sin())).abs() < 1e-14);
    }
    let s = 1.0 / 3f64.sqrt();
    for sign in [1.0, -1.0] {
        let a = qp::bond_amplitudes(&p, &Frame::new([sign * s, sign * s, sign * s]))[0];
        assert!((a.g - (1.0 + sign * 2.0 * 3f64.sqrt())).abs() < 1e-14);
        assert!(a.ar[0].abs() + a.ar[1].abs() + a.al[0].abs() + a.al[1].abs() < 1e-14);
    }
}

#[test]
fn one_magnon_matrix_matches_exact() {
    for l in [8, 10] {
        for (name, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for (fname, f) in frames() {
                let an = qp::one_magnon_matrix(&qp::bond_amplitudes(&p, &f));
                let (re, im) = qp::one_magnon_matrix_numeric(&ham, &f);
                let d = an.iter().zip(&re).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                let di = im.iter().map(|x| x.abs()).fold(0.0, f64::max);
                assert!(d < 1e-12 && di < 1e-12, "{name} L={l} {fname}: P1HP1 {d:e} {di:e}");
                let ea = sym_eigenvalues(an.clone(), l);
                let en = hermitian_eigenvalues(&re, &im, l);
                for (a, b) in ea.iter().zip(&en) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }
}

/// Dense (z − H)⁻¹ by Gaussian elimination with partial pivoting, one factorization for all right-hand sides;
/// returns ⟨b|(z − H)⁻¹|b⟩ for every b.
fn dense_green(ham: &Hamiltonian, bs: &[Vec<Amp>], z: [f64; 2]) -> Vec<[f64; 2]> {
    let n = bs[0].len();
    let nb = bs.len();
    let mut a = vec![[0.0f64; 2]; n * n]; // a[r * n + c]
    for c in 0..n {
        let mut e = vec![[0.0; 2]; n];
        e[c] = [1.0, 0.0];
        let mut hc = vec![[0.0; 2]; n];
        ham.apply(&e, &mut hc);
        for r in 0..n {
            a[r * n + c] = [-hc[r][0], -hc[r][1]];
        }
        a[c * n + c][0] += z[0];
        a[c * n + c][1] += z[1];
    }
    // x[r * nb + q]: row r of right-hand side q
    let mut x: Vec<[f64; 2]> = (0..n).flat_map(|r| bs.iter().map(move |b| b[r])).collect();
    let mul = |p: [f64; 2], q: [f64; 2]| [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]];
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&i, &j| {
                let (u, v) = (a[i * n + col], a[j * n + col]);
                (u[0] * u[0] + u[1] * u[1]).partial_cmp(&(v[0] * v[0] + v[1] * v[1])).unwrap()
            })
            .unwrap();
        if piv != col {
            for c in 0..n {
                a.swap(piv * n + c, col * n + c);
            }
            for q in 0..nb {
                x.swap(piv * nb + q, col * nb + q);
            }
        }
        let d = a[col * n + col];
        let dn = d[0] * d[0] + d[1] * d[1];
        let inv = [d[0] / dn, -d[1] / dn];
        let (top, bottom) = a.split_at_mut((col + 1) * n);
        let pivot_row = &top[col * n..];
        bottom.chunks_mut(n).enumerate().for_each(|(i, row)| {
            let f = mul(row[col], inv);
            if f[0] == 0.0 && f[1] == 0.0 {
                return;
            }
            for c in col..n {
                let t = mul(f, pivot_row[c]);
                row[c][0] -= t[0];
                row[c][1] -= t[1];
            }
            let r = col + 1 + i;
            for q in 0..nb {
                let t = mul(f, x[col * nb + q]);
                x[r * nb + q][0] -= t[0];
                x[r * nb + q][1] -= t[1];
            }
        });
    }
    for col in (0..n).rev() {
        let d = a[col * n + col];
        let dn = d[0] * d[0] + d[1] * d[1];
        for q in 0..nb {
            let mut s = x[col * nb + q];
            for c in col + 1..n {
                let t = mul(a[col * n + c], x[c * nb + q]);
                s[0] -= t[0];
                s[1] -= t[1];
            }
            x[col * nb + q] = mul(s, [d[0] / dn, -d[1] / dn]);
        }
    }
    bs.iter()
        .enumerate()
        .map(|(q, b)| {
            let xq: Vec<Amp> = (0..n).map(|r| x[r * nb + q]).collect();
            inner(b, &xq)
        })
        .collect()
}

#[test]
fn lanczos_and_chebyshev_spectral_function_match_dense() {
    for l in [8, 10] {
        for (name, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            let mut cases = Vec::new(); // (label, |k⟩, Ritz values, weights)
            for (fname, f) in [("down", Frame::new([0.0, 0.0, -1.0])), ("minus_x", Frame::equatorial(0.0)), ("phi5", Frame::equatorial(5.0))] {
                for m in [1, l / 4, l / 2] {
                    let psi = qp::magnon_state(l, &f, &qp::plane_wave(l, m));
                    let mut lz = Lanczos::new(&ham, &psi);
                    while !lz.exhausted {
                        lz.step();
                    }
                    let (vals, w, _) = lz.ritz();
                    cases.push((format!("{fname} m={m} (steps {})", lz.steps()), psi, vals, w));
                }
            }
            let rhs: Vec<Vec<Amp>> = cases.iter().map(|c| c.1.clone()).collect();
            let (ca, cb) = qp::chebyshev_window(&ham);
            let omegas = [-4.0, -1.3, -0.5, 0.0, 0.7, 2.5];
            let n_mom = qp::chebyshev_order(ca, cb, 0.05, &omegas, 1e-13);
            let mus: Vec<Vec<f64>> = rhs.iter().map(|psi| qp::chebyshev_moments(&ham, psi, ca, cb, n_mom)).collect();
            for eta in [0.05, 0.1] {
                for omega in [-4.0, -1.3, -0.5, 0.0, 0.7, 2.5] {
                    let g = dense_green(&ham, &rhs, [omega, eta]);
                    for (c, gq) in cases.iter().zip(&g) {
                        let a_dense = -gq[1] / std::f64::consts::PI;
                        let a_lz = qp::spectral_function(&c.2, &c.3, omega, eta);
                        assert!((a_dense - a_lz).abs() < 1e-12, "{name} L={l} {} η={eta} ω={omega}: {a_dense} vs {a_lz}", c.0);
                    }
                    for ((c, gq), mu) in cases.iter().zip(&g).zip(&mus) {
                        let gc = qp::chebyshev_green(mu, ca, cb, omega, eta);
                        let dev = (gc[0] - gq[0]).hypot(gc[1] - gq[1]) / std::f64::consts::PI;
                        assert!(dev < 1e-12, "{name} L={l} {} η={eta} ω={omega}: Chebyshev ({n_mom} moments) off by {dev}", c.0);
                    }
                }
            }
        }
    }
}

#[test]
fn norm_and_energy_conserved() {
    let l = 10;
    for (name, p) in variants(l) {
        let ham = Hamiltonian::new(&p);
        for f in [Frame::new([0.0, 0.0, -1.0]), Frame::equatorial(0.0), Frame::equatorial(5.0)] {
            let mut e1 = vec![[0.0; 2]; l];
            e1[l / 2] = [1.0, 0.0];
            let psi = qp::magnon_state(l, &f, &e1);
            let e0 = qp::numeric_moments(&ham, &psi, &f).0;
            let mut traj = Trajectory::from_state(&ham, psi, 0);
            for _ in 0..200 {
                traj.unitary(0.02);
            }
            let (e, _) = qp::numeric_moments(&ham, &traj.psi, &f);
            assert!((norm(&traj.psi) - 1.0).abs() < 1e-12, "{name}: norm");
            assert!((e - e0).abs() < 1e-12, "{name}: energy {e} vs {e0}");
        }
    }
}

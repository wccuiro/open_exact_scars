//! Checks of `magnon_h1` at small L: the N = 1, 2 sector evolution equals the full state vector (λ = 0, rotating
//! frame of `flip_production::Run`), the sectors are closed, the monodromy is unitary, and the uniform N = 1 sector is
//! g(φ + ht) Σ_j R_{j,j+1}.

use open_exact_scars::flip_production::{bond_dressings, scar_direction, Mode, Run};
use open_exact_scars::magnon_h1::{unitarity_defect, MagnonSector};
use open_exact_scars::model::Params;
use open_exact_scars::trajectory::{product_amplitudes, Rng};

const PI: f64 = std::f64::consts::PI;

fn params(random: bool, l: usize) -> Params {
    let mut p = if random { Params::random_c(l, &mut Rng::new(1000 + l as u64)) } else { Params::baseline(l) };
    p.h = 1.0;
    p
}

fn max_dev(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// Max |Δn_j|, |ΔR_j| between the sector and the full state vector, both from the same flipped sites, t ≤ t_max.
fn sector_vs_full(p: &Params, phi: f64, sites: &[usize], t_max: f64) -> f64 {
    let (l, dt, magnus) = (p.l, 0.05, 2);
    let mut run = Run::new(p, 0.0, phi, sites[0], Some(Mode::Rotating));
    let m0 = scar_direction(phi);
    let bloch: Vec<[f64; 3]> = (0..l).map(|j| if sites.contains(&j) { [-m0[0], -m0[1], -m0[2]] } else { m0 }).collect();
    run.psi = product_amplitudes(&bloch);
    let sec = MagnonSector::new(&bond_dressings(p), p.h, phi, sites.len());
    assert!(sec.leak < 1e-12, "sector leak {}", sec.leak);
    let mut psi = sec.localized(sites);
    let mut dev = 0.0f64;
    for s in 0..=(t_max / dt).round() as usize {
        if s > 0 {
            run.advance(dt, magnus);
            sec.evolve(&mut psi, (s - 1) as f64 * dt, dt, magnus);
        }
        let snap = run.measure();
        dev = dev.max(max_dev(&snap.n, &sec.occupations(&psi))).max(max_dev(&snap.p, &sec.singlets(&psi)));
    }
    dev
}

#[test]
fn one_and_two_flip_sectors_equal_the_full_evolution() {
    for random in [false, true] {
        let p = params(random, 8);
        for (m, sites) in [(0usize, vec![3usize]), (3, vec![6]), (1, vec![2, 3]), (5, vec![4, 6]), (6, vec![7, 0])] {
            let dev = sector_vs_full(&p, 2.0 * PI * m as f64 / 8.0, &sites, 1.5);
            assert!(dev < 1e-9, "random {random} m {m} sites {sites:?}: {dev:.2e}");
        }
    }
}

#[test]
fn monodromy_is_unitary() {
    for (random, n) in [(false, 1), (true, 1), (true, 2)] {
        let p = params(random, 8);
        let sec = MagnonSector::new(&bond_dressings(&p), p.h, 0.7, n);
        let u = sec.monodromy(200);
        assert!(unitarity_defect(&u) < 1e-10);
    }
}

#[test]
fn uniform_one_flip_sector_is_scalar_times_sum_r() {
    let l = 8;
    let p = params(false, l);
    let phi = 2.0 * PI * 3.0 / 8.0;
    let sec = MagnonSector::new(&bond_dressings(&p), p.h, phi, 1);
    let sum_r = MagnonSector::sum_r(l, 1);
    let one = sum_r.dense(&sum_r.coeffs(0.0));
    for t in [0.0, 0.4, 1.3, 2.9, 5.0] {
        // g(θ) = (a + b)·m̂ + m̂ᵀ c m̂ with m̂ = m̂(φ + θ)
        let m = scar_direction(phi + t);
        let mut g = 0.0;
        for a in 0..3 {
            g += (p.a[a] + p.b[a]) * m[a];
            for b in 0..3 {
                g += m[a] * p.c[a][b] * m[b];
            }
        }
        let h = sec.dense(&sec.coeffs(t));
        for r in 0..l {
            for c in 0..l {
                let d = (h[r][c][0] - g * one[r][c][0]).hypot(h[r][c][1] - g * one[r][c][1]);
                assert!(d < 1e-12, "t {t} ({r}, {c}): {d:.2e}");
            }
        }
    }
}

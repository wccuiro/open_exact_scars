//! λ = 0 (flip-conserving) dynamics at h = 1 in the sectors of N = 1 and N = 2 flips (module `magnon_h1`).
//!
//!   magnon_h1 validate [--magnus 2]
//!       V1 N = 1 sector against the full state vector (`flip_production::Run`, Mode::Rotating, λ = 0), L = 16;
//!       V2 N = 2 sector against the full state vector from two flips (k, k+1) and (k, k+2), L = 12;
//!       V3 Magnus step δ against δ/2 (L = 48) and unitarity of U_F; U uniform N = 1: H_rot(t) = g(φ + t) Σ_j R_j;
//!       max |amplitude| leaving the sector. validation.csv; exit 1 if a check fails.
//!   magnon_h1 floquet [--steps 400]
//!       U_F = U(2π, 0) at φ = 0: N = 1 uniform L = 48, random L = 16, 24, 48; N = 2 uniform L = 24, 48, random
//!       L = 24, 32: UF_N<n>_<variant>_L<L>.npy (entry [r][c] = ⟨r|U_F|c⟩, basis of `flip_production::sector`);
//!       the period average H̄ = H_0 (Havg_…npy) and the static h = 0 Hamiltonians at the 8 phases (H0_…_m<m>.npy)
//!       for the random cases. g_uniform.csv: g(θ) on a grid.
//!   magnon_h1 evolve [--dt 0.05] [--magnus 2] [--t1 8] [--t2 6]
//!       L = 48, 8 phases. N = 1 from one flip (uniform k = 24; random k = 24, 0, 12, 36), t ≤ t1; N = 2 from the
//!       pairs (24, 25) and (24, 26), t ≤ t2. mh1_N<n>_runs.csv (per time: sum_n, sum_R, sigma, ipr, norm, and for
//!       N = 2 mean_d, P_d1, P_d2), mh1_N<n>_bonds.csv (n of site j, R of bond (j, j+1)).
//!
//! Model: src/parameters.rs with h = 1; uniform = Params::baseline(L), random = Params::random_c(L, Rng::new(1000 + L)).
//! Output in data/magnon_h1/ (or --out).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;

use open_exact_scars::cli::Options;
use open_exact_scars::flip_production::{bond_dressings, dot, scar_direction, Dressing, Mode, Run};
use open_exact_scars::magnon_h1::{unitarity_defect, write_npy_c128, MagnonSector, NC};
use open_exact_scars::model::Params;
use open_exact_scars::trajectory::{product_amplitudes, Amp, Rng};

const PI: f64 = std::f64::consts::PI;
const VARIANTS: [&str; 2] = ["uniform", "random"];

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = argv.split_first() else {
        eprintln!("usage: magnon_h1 <validate|floquet|evolve> --key value ...");
        std::process::exit(2);
    };
    let rest = rest.to_vec();
    match cmd.as_str() {
        "validate" => validate(Options::parse_from(rest, &["magnus", "out"])),
        "floquet" => floquet(Options::parse_from(rest, &["steps", "out"])),
        "evolve" => evolve(Options::parse_from(rest, &["dt", "magnus", "t1", "t2", "out"])),
        _ => panic!("unknown subcommand {cmd}"),
    }
}

fn out_dir(args: &Options) -> PathBuf {
    let dir = args
        .str("out")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/magnon_h1"), PathBuf::from);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn params(variant: &str, l: usize) -> Params {
    let mut p = match variant {
        "uniform" => Params::baseline(l),
        "random" => Params::random_c(l, &mut Rng::new(1000 + l as u64)),
        _ => panic!("variant {variant}"),
    };
    p.h = 1.0;
    p
}

fn phase(m: usize) -> f64 {
    2.0 * PI * m as f64 / 8.0
}

fn max_dev(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------------------------------------------
// validate

struct Check {
    name: String,
    case: String,
    dev: f64,
    tol: f64,
}

/// Full state vector (λ = 0, rotating frame) against the sector, from the given flipped sites; max |Δn_j|, |ΔR_j|.
fn compare_full(p: &Params, phi: f64, sites: &[usize], t_max: f64, dt: f64, magnus: usize) -> (f64, f64) {
    let l = p.l;
    let mut run = Run::new(p, 0.0, phi, sites[0], Some(Mode::Rotating));
    let m0 = scar_direction(phi);
    let bloch: Vec<[f64; 3]> =
        (0..l).map(|j| if sites.contains(&j) { [-m0[0], -m0[1], -m0[2]] } else { m0 }).collect();
    run.psi = product_amplitudes(&bloch);
    let sec = MagnonSector::new(&bond_dressings(p), p.h, phi, sites.len());
    let mut psi = sec.localized(sites);
    let steps = (t_max / dt).round() as usize;
    let (mut dn, mut dr) = (0.0f64, 0.0f64);
    for s in 0..=steps {
        if s > 0 {
            run.advance(dt, magnus);
            sec.evolve(&mut psi, (s - 1) as f64 * dt, dt, magnus);
        }
        let snap = run.measure();
        dn = dn.max(max_dev(&snap.n, &sec.occupations(&psi)));
        dr = dr.max(max_dev(&snap.p, &sec.singlets(&psi)));
    }
    (dn, dr)
}

fn validate(args: Options) {
    let dir = out_dir(&args);
    let magnus = args.usize("magnus", 2);
    let dt = 0.05;
    let mut checks: Vec<Check> = Vec::new();
    let t0 = Instant::now();

    // V1: N = 1, L = 16
    let combos1: Vec<(&str, usize, usize)> = VARIANTS
        .iter()
        .flat_map(|&v| [(0, 0), (1, 5), (3, 8), (4, 8), (5, 11), (6, 13), (7, 3)].map(|(m, k)| (v, m, k)))
        .collect();
    let res1: Vec<_> = combos1
        .par_iter()
        .map(|&(v, m, k)| (v, m, k, compare_full(&params(v, 16), phase(m), &[k], 3.0, dt, magnus)))
        .collect();
    for (v, m, k, (dn, dr)) in res1 {
        let case = format!("L=16 {v} m={m} k={k} t<=3");
        checks.push(Check { name: "V1 n_j".into(), case: case.clone(), dev: dn, tol: 1e-8 });
        checks.push(Check { name: "V1 R_j".into(), case, dev: dr, tol: 1e-8 });
    }
    eprintln!("V1 done ({:.0} s)", t0.elapsed().as_secs_f64());

    // V2: N = 2, L = 12
    let combos2: Vec<(&str, usize, usize, usize)> = VARIANTS
        .iter()
        .flat_map(|&v| {
            [(0, 0), (3, 5), (6, 9), (1, 2)].into_iter().flat_map(move |(m, k)| [1, 2].map(|d| (v, m, k, d)))
        })
        .collect();
    let res2: Vec<_> = combos2
        .par_iter()
        .map(|&(v, m, k, d)| (v, m, k, d, compare_full(&params(v, 12), phase(m), &[k, (k + d) % 12], 3.0, dt, magnus)))
        .collect();
    for (v, m, k, d, (dn, dr)) in res2 {
        let case = format!("L=12 {v} m={m} pair=({k},{}) t<=3", (k + d) % 12);
        checks.push(Check { name: "V2 n_j".into(), case: case.clone(), dev: dn, tol: 1e-8 });
        checks.push(Check { name: "V2 R_j".into(), case, dev: dr, tol: 1e-8 });
    }
    eprintln!("V2 done ({:.0} s)", t0.elapsed().as_secs_f64());

    // V3a: Magnus step δ against δ/2, L = 48
    let combos3: Vec<(&str, usize, usize)> =
        VARIANTS.iter().flat_map(|&v| [(1, 0), (1, 3), (2, 0), (2, 5)].map(|(n, m)| (v, n, m))).collect();
    let res3: Vec<_> = combos3
        .par_iter()
        .map(|&(v, n, m)| {
            let p = params(v, 48);
            let sec = MagnonSector::new(&bond_dressings(&p), 1.0, phase(m), n);
            let sites: Vec<usize> = if n == 1 { vec![24] } else { vec![24, 25] };
            let t_max = if n == 1 { 8.0 } else { 6.0 };
            let (mut a, mut b) = (sec.localized(&sites), sec.localized(&sites));
            let steps = (t_max / dt).round() as usize;
            let (mut dn, mut dr) = (0.0f64, 0.0f64);
            for s in 0..steps {
                sec.evolve(&mut a, s as f64 * dt, dt, magnus);
                sec.evolve(&mut b, s as f64 * dt, dt, 2 * magnus);
                dn = dn.max(max_dev(&sec.occupations(&a), &sec.occupations(&b)));
                dr = dr.max(max_dev(&sec.singlets(&a), &sec.singlets(&b)));
            }
            (v, n, m, t_max, dn, dr, sec.leak)
        })
        .collect();
    for (v, n, m, t_max, dn, dr, leak) in res3 {
        let case = format!("L=48 N={n} {v} m={m} t<={t_max}: δ={} vs δ/2", dt / magnus as f64);
        checks.push(Check { name: "V3 Magnus n_j".into(), case: case.clone(), dev: dn, tol: 1e-8 });
        checks.push(Check { name: "V3 Magnus R_j".into(), case, dev: dr, tol: 1e-8 });
        checks.push(Check { name: "sector leak".into(), case: format!("L=48 N={n} {v} m={m}"), dev: leak, tol: 1e-12 });
    }
    eprintln!("V3a done ({:.0} s)", t0.elapsed().as_secs_f64());

    // V3b: U_F unitarity, and n_steps against 2 n_steps
    for (v, n, l) in [("random", 1, 48), ("uniform", 1, 48), ("random", 2, 24), ("uniform", 2, 24)] {
        let p = params(v, l);
        let sec = MagnonSector::new(&bond_dressings(&p), 1.0, 0.0, n);
        let (u1, u2) = (sec.monodromy(400), sec.monodromy(800));
        let diff: f64 = u1
            .iter()
            .zip(&u2)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2)))
            .sum::<f64>()
            .sqrt();
        let case = format!("L={l} N={n} {v}");
        checks.push(Check { name: "V3 U_F unitarity (400 steps)".into(), case: case.clone(), dev: unitarity_defect(&u1), tol: 1e-10 });
        checks.push(Check { name: "V3 U_F unitarity (800 steps)".into(), case: case.clone(), dev: unitarity_defect(&u2), tol: 1e-10 });
        checks.push(Check { name: "V3 ||U_F(400)-U_F(800)||_F".into(), case, dev: diff, tol: 1e-8 });
    }
    eprintln!("V3b done ({:.0} s)", t0.elapsed().as_secs_f64());

    // U: uniform N = 1, H_rot(t) = g(φ + t) Σ_j R_j
    let l = 48;
    let p = params("uniform", l);
    let sum_r = MagnonSector::sum_r(l, 1).dense(&[1.0, 0.0, 0.0, 0.0, 0.0]);
    let mut dev = 0.0f64;
    for m in 0..8 {
        let phi = phase(m);
        let sec = MagnonSector::new(&bond_dressings(&p), 1.0, phi, 1);
        for &t in &[0.0, 0.37, 1.1, 2.9, 4.4, 5.83] {
            let g = g_uniform(&p, phi + t);
            let hm = sec.dense(&sec.coeffs(t));
            for (r, row) in hm.iter().enumerate() {
                for (c, x) in row.iter().enumerate() {
                    dev = dev.max((x[0] - g * sum_r[r][c][0]).hypot(x[1] - g * sum_r[r][c][1]));
                }
            }
        }
    }
    checks.push(Check { name: "U H_rot = g(phi+t) sum R".into(), case: "L=48 uniform N=1, 8 phases, 6 times".into(), dev, tol: 1e-12 });

    let mut w = BufWriter::new(File::create(dir.join("validation.csv")).unwrap());
    writeln!(w, "check,case,max_dev,tol,pass").unwrap();
    let mut ok = true;
    for c in &checks {
        let pass = c.dev <= c.tol;
        ok &= pass;
        writeln!(w, "{},\"{}\",{:.3e},{:.0e},{}", c.name, c.case, c.dev, c.tol, pass).unwrap();
    }
    drop(w);
    // summary per check name
    let mut names: Vec<&str> = Vec::new();
    for c in &checks {
        if !names.contains(&c.name.as_str()) {
            names.push(&c.name);
        }
    }
    for nm in names {
        let mx = checks.iter().filter(|c| c.name == nm).map(|c| c.dev).fold(0.0, f64::max);
        let tol = checks.iter().find(|c| c.name == nm).unwrap().tol;
        println!("{nm:32} max {mx:.3e}  (tol {tol:.0e})");
    }
    println!("validation: {} ({:.0} s)", if ok { "PASS" } else { "FAIL" }, t0.elapsed().as_secs_f64());
    if !ok {
        std::process::exit(1);
    }
}

/// g(θ) = (a + b)·m̂(θ) + m̂(θ)ᵀ c m̂(θ) for uniform couplings.
fn g_uniform(p: &Params, theta: f64) -> f64 {
    let m = scar_direction(theta);
    let d = Dressing { a: p.a, b: p.b, c: p.c };
    let mc: f64 = (0..3).map(|al| m[al] * dot(d.c[al], m)).sum();
    dot([p.a[0] + p.b[0], p.a[1] + p.b[1], p.a[2] + p.b[2]], m) + mc
}

// ---------------------------------------------------------------------------------------------------------------
// floquet

fn write_dense(path: &Path, m: &[Vec<Amp>]) {
    write_npy_c128(path, m.len(), m.len(), |r, c| m[r][c]);
}

fn floquet(args: Options) {
    let dir = out_dir(&args);
    let n_steps = args.usize("steps", 400);
    let cases: [(usize, &str, usize); 8] = [
        (1, "uniform", 48),
        (1, "random", 16),
        (1, "random", 24),
        (1, "random", 48),
        (2, "uniform", 24),
        (2, "random", 24),
        (2, "random", 32),
        (2, "uniform", 48),
    ];
    for (n, v, l) in cases {
        let t0 = Instant::now();
        let p = params(v, l);
        let dress = bond_dressings(&p);
        let sec = MagnonSector::new(&dress, 1.0, 0.0, n);
        let u = sec.monodromy(n_steps);
        let defect = unitarity_defect(&u);
        let tag = format!("N{n}_{v}_L{l}");
        write_npy_c128(&dir.join(format!("UF_{tag}.npy")), sec.dim(), sec.dim(), |r, c| u[c][r]);
        let mut avg = [0.0; NC];
        avg[0] = 1.0;
        write_dense(&dir.join(format!("Havg_{tag}.npy")), &sec.dense(&avg));
        if v == "random" && (n == 1 || l == 24) {
            for m in 0..8 {
                let s0 = MagnonSector::new(&dress, 0.0, phase(m), n);
                write_dense(&dir.join(format!("H0_{tag}_m{m}.npy")), &s0.dense(&s0.coeffs(0.0)));
            }
        }
        println!("{tag}: dim {}, ||U†U−1||_F = {defect:.2e}, leak {:.1e} ({:.1} s)", sec.dim(), sec.leak, t0.elapsed().as_secs_f64());
    }
    let p = params("uniform", 48);
    let mut w = BufWriter::new(File::create(dir.join("g_uniform.csv")).unwrap());
    writeln!(w, "theta,g").unwrap();
    for i in 0..=720 {
        let th = 2.0 * PI * i as f64 / 720.0;
        writeln!(w, "{th:.10},{:.12e}", g_uniform(&p, th)).unwrap();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// evolve

struct Job {
    n: usize,
    variant: &'static str,
    init: &'static str,
    m: usize,
    sites: Vec<usize>,
    t_max: f64,
}

fn evolve(args: Options) {
    let dir = out_dir(&args);
    let (dt, magnus) = (args.f64("dt", 0.05), args.usize("magnus", 2));
    let (t1, t2) = (args.f64("t1", 8.0), args.f64("t2", 6.0));
    let l = 48;
    let mut jobs = Vec::new();
    for m in 0..8 {
        jobs.push(Job { n: 1, variant: "uniform", init: "single", m, sites: vec![24], t_max: t1 });
        for k in [24, 0, 12, 36] {
            jobs.push(Job { n: 1, variant: "random", init: "single", m, sites: vec![k], t_max: t1 });
        }
        for v in VARIANTS {
            jobs.push(Job { n: 2, variant: v, init: "adjacent", m, sites: vec![24, 25], t_max: t2 });
            jobs.push(Job { n: 2, variant: v, init: "nnn", m, sites: vec![24, 26], t_max: t2 });
        }
    }
    let t0 = Instant::now();
    let results: Vec<(String, String)> = jobs
        .par_iter()
        .map(|job| {
            let p = params(job.variant, l);
            let phi = phase(job.m);
            let sec = MagnonSector::new(&bond_dressings(&p), 1.0, phi, job.n);
            let mut psi = sec.localized(&job.sites);
            let center = job.sites.iter().sum::<usize>() as f64 / job.sites.len() as f64;
            let rel = |x: f64| -> f64 { (x - center + 1.5 * l as f64).rem_euclid(l as f64) - l as f64 / 2.0 };
            let k = job.sites[0];
            let (mut runs, mut bonds) = (String::new(), String::new());
            let steps = (job.t_max / dt).round() as usize;
            for s in 0..=steps {
                if s > 0 {
                    sec.evolve(&mut psi, (s - 1) as f64 * dt, dt, magnus);
                }
                let t = s as f64 * dt;
                let (n, r) = (sec.occupations(&psi), sec.singlets(&psi));
                let sum_n: f64 = n.iter().sum();
                let sigma = ((0..l).map(|j| rel(j as f64).powi(2) * n[j]).sum::<f64>() / sum_n).sqrt();
                let head = if job.n == 1 {
                    format!("{},{},{:.10},{}", job.variant, job.m, phi, k)
                } else {
                    format!("{},{},{},{:.10},{}", job.variant, job.init, job.m, phi, k)
                };
                runs += &format!(
                    "{head},{t:.4},{sum_n:.12e},{:.12e},{sigma:.10e},{:.10e},{:.15e}",
                    r.iter().sum::<f64>(),
                    sec.ipr(&psi),
                    open_exact_scars::magnon_h1::norm(&psi)
                );
                if job.n == 2 {
                    let pd = sec.pair_distances(&psi);
                    let mean_d: f64 = pd.iter().enumerate().map(|(d, w)| d as f64 * w).sum();
                    runs += &format!(",{mean_d:.10e},{:.10e},{:.10e}", pd[1], pd[2]);
                }
                runs.push('\n');
                for j in 0..l {
                    bonds += &format!("{head},{t:.4},{j},{:.10e},{:.10e}\n", n[j], r[j]);
                }
            }
            (runs, bonds)
        })
        .collect();
    for n in [1, 2] {
        let head = if n == 1 { "variant,m,phi,k" } else { "variant,init,m,phi,k" };
        let mut wr = BufWriter::new(File::create(dir.join(format!("mh1_N{n}_runs.csv"))).unwrap());
        let mut wb = BufWriter::new(File::create(dir.join(format!("mh1_N{n}_bonds.csv"))).unwrap());
        writeln!(wr, "{head},t,sum_n,sum_R,sigma,ipr,norm{}", if n == 2 { ",mean_d,P_d1,P_d2" } else { "" }).unwrap();
        writeln!(wb, "{head},t,j,n,R").unwrap();
        for (job, (runs, bonds)) in jobs.iter().zip(&results) {
            if job.n == n {
                wr.write_all(runs.as_bytes()).unwrap();
                wb.write_all(bonds.as_bytes()).unwrap();
            }
        }
    }
    println!("evolve: {} runs ({:.0} s)", jobs.len(), t0.elapsed().as_secs_f64());
}

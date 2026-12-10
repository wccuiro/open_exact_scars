//! Flip production after one σᶻ kick on the scar state (module `flip_production`): validation, exact runs with the
//! flip-changing couplings scaled by λ, and the second-order (λ²) calculation in the 1-, 2-, 3-flip sectors.
//!
//!   flip_production validate [--L 16] [--ref-sf single_flip_L16.csv] [--ref-qp dir] [--magnus 2]
//!       V1 λ = 1, h = 1 against single_flip (D and every c_j), V2 h = 0 against quasiparticle `evolve` (N, n_j, p_j),
//!       V3 λ = 0 conserves N, V4 Σ_j P_j = dN/dt (centred differences), V5 Magnus step δ against δ/2 (h = 1,
//!       λ = 0.25, 0.75) and the rotating frame against the lab at λ = 1. validation.csv; exit 1 if a check fails.
//!   flip_production evolve --tag A [--L 16] [--hs 1] [--lambdas 1] [--phases 8] [--sites all|0,4,8,12] [--t-max 3]
//!       [--dt 0.05] [--magnus 2] [--pulse t_p]
//!       fp_<tag>_runs.csv  (h, lambda, m, phi, k, t, N, sumP, P_lin, P_c1, P_c2, D_lin, sum_R, energy, norm)
//!       fp_<tag>_bonds.csv (h, lambda, m, k, t, j, r_site, r_bond, n, R, P_lin, P_c1, P_c2, D_lin): site j for n,
//!       bond (j, j+1) for the rest; r_site = j − k, r_bond = j + 1/2 − k, both wrapped to (−L/2, L/2];
//!       D_lin = λ⟨R⟩[(a × m̂)·⟨σ_R⟩ + (b × m̂)·⟨σ_L⟩] (the disconnected part of P_lin).
//!       --pulse t_p (a multiple of dt): every run splits at t_p into the control (pulsed = 0, every t) and a copy
//!       with the flip parity (−1)^N = Π_j m̂(t_p)·σ_j applied at t_p (pulsed = 1, t ≥ t_p; its row at t_p is after
//!       the pulse); both files then end with the columns t_pulse, pulsed.
//!   flip_production pert [--sizes 16,32,64] [--phases 8] [--sites 4] [--t-max 3] [--dt 0.05]
//!       h = 0: N − 1 = λ² N₂ + O(λ³); fp_pert_runs.csv (L, m, phi, k, t, N2, dN2dt, W2, W3),
//!       fp_pert_bonds.csv (L, m, k, t, j, r_bond, P2): kick sites 0, L/s, 2L/s, … (s = --sites).
//!
//! Model: src/parameters.rs with random c, seed 1 (Params::random_c, Rng::new(1000 + L)), DM off, periodic ring.
//! Output in data/flip_production/ (or --out). Runs in parallel over (h, λ, phase, kick site).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use rayon::prelude::*;

use open_exact_scars::cli::Options;
use open_exact_scars::flip_production::{bond_dressings, scar_direction, Mode, Pert, Run, Snapshot};
use open_exact_scars::model::Params;
use open_exact_scars::trajectory::Rng;

const PI: f64 = std::f64::consts::PI;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = argv.split_first() else {
        eprintln!("usage: flip_production <validate|evolve|pert> --key value ...");
        std::process::exit(2);
    };
    let rest = rest.to_vec();
    match cmd.as_str() {
        "validate" => validate(Options::parse_from(rest, &["L", "ref-sf", "ref-qp", "magnus", "out"])),
        "evolve" => evolve(Options::parse_from(
            rest,
            &["tag", "L", "hs", "lambdas", "phases", "sites", "t-max", "dt", "magnus", "pulse", "out"],
        )),
        "pert" => pert(Options::parse_from(rest, &["sizes", "phases", "sites", "t-max", "dt", "out"])),
        _ => panic!("unknown subcommand {cmd}"),
    }
}

fn out_dir(args: &Options) -> PathBuf {
    let dir = args.str("out").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data/flip_production"),
        PathBuf::from,
    );
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn csv(dir: &Path, name: &str) -> BufWriter<File> {
    BufWriter::new(File::create(dir.join(name)).unwrap())
}

/// The model of every run: random c of seed 1, field h.
fn params(l: usize, h: f64) -> Params {
    let mut p = Params::random_c(l, &mut Rng::new(1000 + l as u64));
    p.h = h;
    p
}

fn phase(m: usize, n_phases: usize) -> f64 {
    2.0 * PI * m as f64 / n_phases as f64
}

/// x wrapped to (−L/2, L/2].
fn wrap(x: f64, l: usize) -> f64 {
    let lf = l as f64;
    let mut y = x.rem_euclid(lf);
    if y > lf / 2.0 {
        y -= lf;
    }
    y
}

/// Output times: steps of dt to t_max.
fn steps(t_max: f64, dt: f64) -> usize {
    (t_max / dt).round() as usize
}

/// Evolves a run over the output grid and hands every snapshot to `f`.
fn sweep(run: &mut Run, n_steps: usize, dt: f64, magnus: usize, mut f: impl FnMut(&Snapshot)) {
    for step in 0..=n_steps {
        if step > 0 {
            run.advance(dt, magnus);
        }
        f(&run.measure());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// validate

struct Check {
    name: String,
    case: String,
    dev: f64,
    tol: f64,
}

fn validate(args: Options) {
    let dir = out_dir(&args);
    let l = args.usize("L", 16);
    let magnus = args.usize("magnus", 2);
    let (t_max, dt) = (3.0, 0.05);
    let n_steps = steps(t_max, dt);
    let start = Instant::now();
    let checks: Mutex<Vec<Check>> = Mutex::new(Vec::new());
    let push = |name: &str, case: String, dev: f64, tol: f64| {
        println!("  {name} {case}: max dev {dev:.3e} (tol {tol:.0e}) {}", if dev <= tol { "ok" } else { "FAIL" });
        checks.lock().unwrap().push(Check { name: name.into(), case, dev, tol });
    };

    // V1: λ = 1, h = 1 against single_flip (16 phases there: our m is its 2m)
    if let Some(path) = args.str("ref-sf") {
        let cases: Vec<(usize, usize)> = vec![(0, 0), (1, 5), (3, 8), (4, 8), (6, 13)];
        let want: HashMap<(usize, usize), ()> = cases.iter().map(|&(m, k)| ((2 * m, k), ())).collect();
        // (m′, k, round(10 τ)) → (D, re_c, im_c)
        let mut reference: HashMap<(usize, usize, i64), (f64, Vec<f64>, Vec<f64>)> = HashMap::new();
        let file = BufReader::new(File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}")));
        for line in file.lines().skip(1) {
            let line = line.unwrap();
            let f: Vec<&str> = line.split(',').collect();
            let (mm, k): (usize, usize) = (f[1].parse().unwrap(), f[3].parse().unwrap());
            let tau: f64 = f[4].parse().unwrap();
            if f[0].parse::<usize>().unwrap() != l || !want.contains_key(&(mm, k)) || tau > t_max + 1e-9 {
                continue;
            }
            let v: Vec<f64> = f[5..].iter().map(|x| x.parse().unwrap()).collect();
            reference.insert((mm, k, (tau * 10.0).round() as i64), (v[0], v[1..1 + l].to_vec(), v[1 + l..1 + 2 * l].to_vec()));
        }
        let p = params(l, 1.0);
        cases.par_iter().for_each(|&(m, k)| {
            let phi = phase(m, 8);
            let mut run = Run::new(&p, 1.0, phi, k, None);
            let (mut dev, mut count) = (0.0f64, 0);
            sweep(&mut run, n_steps, dt, magnus, |s| {
                let key = (2 * m, k, (s.t * 10.0).round() as i64);
                if (s.t * 10.0 - key.2 as f64).abs() > 1e-6 {
                    return;
                }
                let (d_ref, re_ref, im_ref) = &reference[&key];
                let (sn, cs) = (phi + s.t).sin_cos();
                dev = dev.max((2.0 * s.n_total() - d_ref).abs());
                for j in 0..l {
                    let (x, y) = (s.bloch[0][j], s.bloch[1][j]);
                    dev = dev.max((-(x * cs + y * sn) - re_ref[j]).abs()).max((-(y * cs - x * sn) - im_ref[j]).abs());
                }
                count += 1;
            });
            assert_eq!(count, 31, "V1: reference rows missing for m = {m}, k = {k}");
            push("V1", format!("m={m} k={k} (single_flip m={})", 2 * m), dev, 1e-8);
        });
    } else {
        println!("  V1 skipped (no --ref-sf)");
    }

    // V2: h = 0, λ = 1, φ = 0, kick at L/2 against quasiparticle evolve (minusx_z, random_c)
    if let Some(qp) = args.str("ref-qp") {
        let k = l / 2;
        let read = |name: &str| -> Vec<Vec<f64>> {
            let path = Path::new(qp).join(name);
            let file = BufReader::new(File::open(&path).unwrap_or_else(|e| panic!("cannot open {path:?}: {e}")));
            file.lines().skip(1).map(|x| x.unwrap().split(',').map(|v| v.parse().unwrap()).collect()).collect()
        };
        let summary: HashMap<i64, f64> =
            read(&format!("qp_evol_minusx_z_random_c_L{l}_summary.csv")).iter().map(|r| ((r[0] * 100.0).round() as i64, r[1])).collect();
        let sites: HashMap<(i64, usize), (f64, f64)> = read(&format!("qp_evol_minusx_z_random_c_L{l}.csv"))
            .iter()
            .map(|r| (((r[0] * 100.0).round() as i64, r[1] as usize), (r[2], r[6])))
            .collect();
        let mut run = Run::new(&params(l, 0.0), 1.0, 0.0, k, None);
        let (mut dev, mut count) = (0.0f64, 0);
        sweep(&mut run, n_steps, dt, magnus, |s| {
            let key = (s.t * 100.0).round() as i64;
            let Some(&n_ref) = summary.get(&key) else { return };
            dev = dev.max((s.n_total() - n_ref).abs());
            for j in 0..l {
                let (n, p) = sites[&(key, j)];
                dev = dev.max((s.n[j] - n).abs()).max((s.p[j] - p).abs());
            }
            count += 1;
        });
        assert_eq!(count, 31, "V2: reference rows missing");
        push("V2", format!("phi=0 k={k} h=0 (qp_evol_minusx_z_random_c_L{l})"), dev, 1e-8);
    } else {
        println!("  V2 skipped (no --ref-qp)");
    }

    // V3: λ = 0 conserves N; V5 and the rotating-frame check share the parallel loop
    let jobs: Vec<(&str, f64, f64, usize)> = vec![("V3", 0.0, 0.0, 3), ("V3", 1.0, 0.0, 6), ("V5", 1.0, 0.25, 2), ("V5", 1.0, 0.75, 5), ("V5rot", 1.0, 1.0, 1)];
    jobs.par_iter().for_each(|&(name, h, lambda, m)| {
        let p = params(l, h);
        let phi = phase(m, 8);
        let k = (3 * m) % l;
        match name {
            "V3" => {
                let mut run = Run::new(&p, lambda, phi, k, None);
                let (mut dev, mut dnorm, mut drel) = (0.0f64, 0.0f64, 0.0f64);
                sweep(&mut run, n_steps, dt, magnus, |s| {
                    let w = s.norm * s.norm;
                    dev = dev.max((s.n_total() - 1.0).abs());
                    dnorm = dnorm.max((w - 1.0).abs());
                    drel = drel.max((s.n_total() / w - 1.0).abs());
                });
                println!("    V3 h={h}: max |<psi|psi> - 1| = {dnorm:.3e}, max |N/<psi|psi> - 1| = {drel:.3e}");
                push("V3", format!("h={h} lambda=0 m={m} k={k} mode={:?}", run.mode), dev, 1e-12);
            }
            "V5" => {
                let (mut a, mut b) = (Run::new(&p, lambda, phi, k, None), Run::new(&p, lambda, phi, k, None));
                let mut dev = 0.0f64;
                for step in 1..=n_steps {
                    let _ = step;
                    a.advance(dt, magnus);
                    b.advance(dt, 2 * magnus);
                    let (sa, sb) = (a.measure(), b.measure());
                    dev = dev.max((sa.n_total() - sb.n_total()).abs()).max((sa.production() - sb.production()).abs());
                }
                push("V5", format!("h={h} lambda={lambda} m={m} k={k}: Magnus {magnus} vs {} steps per {dt}", 2 * magnus), dev, 1e-6);
            }
            _ => {
                let (mut a, mut b) = (Run::new(&p, 1.0, phi, k, None), Run::new(&p, 1.0, phi, k, Some(Mode::Rotating)));
                let mut dev = 0.0f64;
                for _ in 1..=n_steps {
                    a.advance(dt, magnus);
                    b.advance(dt, magnus);
                    let (sa, sb) = (a.measure(), b.measure());
                    dev = dev.max((sa.n_total() - sb.n_total()).abs()).max((sa.production() - sb.production()).abs());
                }
                push("V5", format!("h={h} lambda=1 m={m} k={k}: rotating frame (Magnus {magnus}) vs lab"), dev, 1e-6);
            }
        }
    });

    // V4: Σ_j P_j against dN/dt from centred differences at t = 0.5, 1.5, 2.5
    let v4: Vec<(f64, f64, usize)> = vec![(1.0, 1.0, 4), (0.0, 0.5, 7), (1.0, 0.5, 2)];
    v4.par_iter().for_each(|&(h, lambda, m)| {
        let p = params(l, h);
        let k = (5 * m + 1) % l;
        let mut run = Run::new(&p, lambda, phase(m, 8), k, None);
        let mut dev = 0.0f64;
        for step in 1..=50 {
            run.advance(dt, magnus);
            if step % 20 == 10 {
                let fd = run.dn_dt_numeric(0.005, 4);
                dev = dev.max((run.measure().production() - fd).abs());
            }
        }
        push("V4", format!("h={h} lambda={lambda} m={m} k={k} mode={:?}", run.mode), dev, 1e-6);
    });

    let checks = checks.into_inner().unwrap();
    let mut f = csv(&dir, "validation.csv");
    writeln!(f, "check,case,max_dev,tol,pass").unwrap();
    for c in &checks {
        writeln!(f, "{},\"{}\",{:.6e},{:.0e},{}", c.name, c.case, c.dev, c.tol, (c.dev <= c.tol) as u8).unwrap();
    }
    f.flush().unwrap();
    let failed = checks.iter().filter(|c| !(c.dev <= c.tol)).count();
    println!("validate L = {l}: {} checks, {failed} failed, {:.1} s", checks.len(), start.elapsed().as_secs_f64());
    if failed > 0 {
        std::process::exit(1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// evolve

fn evolve(args: Options) {
    let dir = out_dir(&args);
    let tag = args.str("tag").expect("--tag");
    let l = args.usize("L", 16);
    let hs = args.list("hs").unwrap_or_else(|| vec![1.0]);
    let lambdas = args.list("lambdas").unwrap_or_else(|| vec![1.0]);
    let n_phases = args.usize("phases", 8);
    let sites: Vec<usize> = match args.str("sites") {
        None | Some("all") => (0..l).collect(),
        Some(s) => s.split(',').map(|k| k.trim().parse().unwrap()).collect(),
    };
    let (t_max, dt, magnus) = (args.f64("t-max", 3.0), args.f64("dt", 0.05), args.usize("magnus", 2));
    let n_steps = steps(t_max, dt);
    // flip-parity pulse: (t_p, its step on the output grid)
    let pulse: Option<(f64, usize)> = args.str("pulse").map(|x| {
        let tp: f64 = x.parse().expect("--pulse t_p");
        let step = steps(tp, dt);
        assert!((step as f64 * dt - tp).abs() < 1e-9 && step <= n_steps, "--pulse {tp}: not a multiple of dt within t-max");
        (tp, step)
    });
    let mut runs: Vec<(f64, f64, usize, usize)> = Vec::new();
    for &h in &hs {
        for &lam in &lambdas {
            for m in 0..n_phases {
                runs.extend(sites.iter().map(|&k| (h, lam, m, k)));
            }
        }
    }
    let start = Instant::now();
    println!(
        "evolve {tag}: L = {l}, {} runs, t ≤ {t_max}, output step {dt}, {} threads{}",
        runs.len(),
        rayon::current_num_threads(),
        pulse.map_or(String::new(), |(tp, _)| format!(", flip-parity pulse at t = {tp}"))
    );
    let fr = Mutex::new(csv(&dir, &format!("fp_{tag}_runs.csv")));
    let fb = Mutex::new(csv(&dir, &format!("fp_{tag}_bonds.csv")));
    let extra_cols = if pulse.is_some() { ",t_pulse,pulsed" } else { "" };
    writeln!(fr.lock().unwrap(), "h,lambda,m,phi,k,t,N,sumP,P_lin,P_c1,P_c2,D_lin,sum_R,energy,norm{extra_cols}").unwrap();
    writeln!(fb.lock().unwrap(), "h,lambda,m,k,t,j,r_site,r_bond,n,R,P_lin,P_c1,P_c2,D_lin{extra_cols}").unwrap();
    let done = Mutex::new(0usize);
    let params_by_h: Vec<(f64, Params)> = hs.iter().map(|&h| (h, params(l, h))).collect();
    runs.par_iter().for_each(|&(h, lambda, m, k)| {
        let t0 = Instant::now();
        let p = &params_by_h.iter().find(|(x, _)| *x == h).unwrap().1;
        let phi = phase(m, n_phases);
        let mut run = Run::new(p, lambda, phi, k, None);
        let mut pulsed: Option<Run> = None;
        let (mut rows, mut brows) = (String::new(), String::new());
        // energy at the first row of each branch (0 control, 1 pulsed) and the largest drift from it
        let (mut e0, mut drift) = ([f64::NAN; 2], 0.0f64);
        let mut record = |s: &Snapshot, branch: usize| {
            let sum = |v: &[f64]| v.iter().sum::<f64>();
            if e0[branch].is_nan() {
                e0[branch] = s.energy;
            }
            drift = drift.max((s.energy - e0[branch]).abs());
            let extra = pulse.map_or(String::new(), |(tp, _)| format!(",{tp},{branch}"));
            rows += &format!(
                "{h},{lambda},{m},{phi:.10},{k},{:.4},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.15e}{extra}\n",
                s.t,
                s.n_total(),
                s.production(),
                sum(&s.p_lin),
                sum(&s.p_c1),
                sum(&s.p_c2),
                sum(&s.disc_lin),
                sum(&s.p),
                s.energy,
                s.norm
            );
            for j in 0..l {
                brows += &format!(
                    "{h},{lambda},{m},{k},{:.4},{j},{},{},{:.10e},{:.10e},{:.10e},{:.10e},{:.10e},{:.10e}{extra}\n",
                    s.t,
                    wrap(j as f64 - k as f64, l),
                    wrap(j as f64 + 0.5 - k as f64, l),
                    s.n[j],
                    s.p[j],
                    s.p_lin[j],
                    s.p_c1[j],
                    s.p_c2[j],
                    s.disc_lin[j]
                );
            }
        };
        for step in 0..=n_steps {
            if step > 0 {
                run.advance(dt, magnus);
                if let Some(r) = pulsed.as_mut() {
                    r.advance(dt, magnus);
                }
            }
            if pulse.is_some_and(|(_, ps)| ps == step) {
                let mut r = run.clone();
                r.flip_parity();
                pulsed = Some(r);
            }
            record(&run.measure(), 0);
            if let Some(r) = &pulsed {
                record(&r.measure(), 1);
            }
        }
        fr.lock().unwrap().write_all(rows.as_bytes()).unwrap();
        fb.lock().unwrap().write_all(brows.as_bytes()).unwrap();
        let mut d = done.lock().unwrap();
        *d += 1;
        if *d % 8 == 0 || *d == runs.len() {
            println!(
                "  {}/{} runs, {:.1} s (last: h = {h}, λ = {lambda}, m = {m}, k = {k}, {:?}, {:.1} s, energy drift {drift:.1e})",
                *d,
                runs.len(),
                start.elapsed().as_secs_f64(),
                run.mode,
                t0.elapsed().as_secs_f64()
            );
            fr.lock().unwrap().flush().unwrap();
            fb.lock().unwrap().flush().unwrap();
        }
    });
    fr.lock().unwrap().flush().unwrap();
    fb.lock().unwrap().flush().unwrap();
    println!("evolve {tag}: done, {:.1} s", start.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------------------------------------------
// pert

fn pert(args: Options) {
    let dir = out_dir(&args);
    let sizes: Vec<usize> = args.list("sizes").map_or(vec![16, 32, 64], |v| v.into_iter().map(|x| x as usize).collect());
    let n_phases = args.usize("phases", 8);
    let n_sites = args.usize("sites", 4);
    let (t_max, dt) = (args.f64("t-max", 3.0), args.f64("dt", 0.05));
    let n_steps = steps(t_max, dt);
    let mut fr = csv(&dir, "fp_pert_runs.csv");
    let mut fb = csv(&dir, "fp_pert_bonds.csv");
    writeln!(fr, "L,m,phi,k,t,N2,dN2dt,W2,W3").unwrap();
    writeln!(fb, "L,m,k,t,j,r_bond,P2").unwrap();
    for l in sizes {
        let start = Instant::now();
        let p = params(l, 0.0);
        let dress = bond_dressings(&p);
        let kicks: Vec<usize> = (0..n_sites).map(|i| i * l / n_sites).collect();
        let results: Vec<(String, String)> = (0..n_phases)
            .into_par_iter()
            .flat_map(|m| {
                let phi = phase(m, n_phases);
                let pert = Pert::new(&dress, scar_direction(phi));
                assert!(pert.checks.0 < 1e-12 && pert.checks.1 < 1e-12, "L = {l}, m = {m}: {:?}", pert.checks);
                let pert = std::sync::Arc::new(pert);
                kicks
                    .par_iter()
                    .map(|&k| {
                        let mut y = pert.initial(k);
                        let (mut rows, mut brows) = (String::new(), String::new());
                        for step in 0..=n_steps {
                            if step > 0 {
                                pert.advance(&mut y, dt);
                            }
                            let t = step as f64 * dt;
                            let ([n2, dn2, _, w2, w3], pj) = pert.measure(&y);
                            rows += &format!("{l},{m},{phi:.10},{k},{t:.4},{n2:.12e},{dn2:.12e},{w2:.12e},{w3:.12e}\n");
                            for (j, x) in pj.iter().enumerate() {
                                brows += &format!("{l},{m},{k},{t:.4},{j},{},{x:.10e}\n", wrap(j as f64 + 0.5 - k as f64, l));
                            }
                        }
                        (rows, brows)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        for (rows, brows) in results {
            fr.write_all(rows.as_bytes()).unwrap();
            fb.write_all(brows.as_bytes()).unwrap();
        }
        fr.flush().unwrap();
        fb.flush().unwrap();
        let sz = Pert::new(&dress, scar_direction(0.0)).sector_sizes();
        println!("pert L = {l}: sectors {sz:?}, {n_phases} phases × {n_sites} kicks, {:.1} s", start.elapsed().as_secs_f64());
    }
}

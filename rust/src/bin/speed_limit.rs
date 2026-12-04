//! Speed limits of H = H_I + h Sᶻ_tot + H_DM for the four variants uniform, random_c, uniform_dm, random_c_dm
//! (`speed_limit::Variant`). Subcommands (output CSV in --out, default ../data/speed_limit):
//!
//!   export-terms --sizes 4,6 [--variant all|<v>]     terms_<v>_L<L>.csv (string, coef: H), bond_terms_<v>_L<L>.csv
//!                (bond, kind = hI | hDM | sz, string, coef: the local pieces), states_<v>_L<L>.csv (the probe
//!                states, L ≤ 12)
//!   qsl-large --sizes 12,14,16 --variant <v> [--t-max 3.5] [--dt 0.01] [--krylov 300]
//!                qsl_summary_<v>_L<L>.csv (E, ΔE, E₀, E_max per probe state), qsl_trace_<v>_L<L>.csv (F(t), Bures angle)
//!   scar-cone --sizes 16 --variant <v> [--t-max 2.5] [--dt 0.02] [--alphas z,y] [--t-kicks 0,5]
//!                scar_cone_<v>_L<L>_tk<t_kick>.csv: retarded commutator G, local perturbation Δ, singlet weight
//!                (kick σ^α_{L/2}; α = y only at t_kick = 0)
//!   otoc-typ --L 14 --variant <v> [--t-max 1.8] [--nt 10] [--nrand 4] [--seed 7]
//!                otoc_typ_<v>_L<L>.csv: C_zz, C_xx (r, t) by Haar typicality, mean and standard error
//!   pauli-otoc --L 8 --variant <v> [--t-max 2.5] [--dt 0.05]
//!                otoc_pauli_<v>_L<L>.csv: exact C_{αβ}(r, t) from the Heisenberg evolution in the Pauli basis
//!
//! Sites: i0 = L/2, signed displacement r = j − i0 mapped to −L/2 … L/2 − 1.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use open_exact_scars::cli::Options;
use open_exact_scars::model::hamiltonian_terms;
use open_exact_scars::speed_limit::{self as sl, Variant};
use open_exact_scars::trajectory::{Hamiltonian, Rng};

const AXES: [&str; 3] = ["x", "y", "z"];

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = argv.split_first() else {
        eprintln!("usage: speed_limit <export-terms|qsl-large|scar-cone|otoc-typ|pauli-otoc> --key value ...");
        std::process::exit(2);
    };
    let rest = rest.to_vec();
    match cmd.as_str() {
        "export-terms" => export_terms(Options::parse_from(rest, &["L", "sizes", "variant", "out"])),
        "qsl-large" => qsl_large(Options::parse_from(rest, &["L", "sizes", "variant", "out", "t-max", "dt", "krylov"])),
        "scar-cone" => {
            scar_cone(Options::parse_from(rest, &["L", "sizes", "variant", "out", "t-max", "dt", "alphas", "t-kicks"]))
        }
        "otoc-typ" => otoc_typ(Options::parse_from(rest, &["L", "variant", "out", "t-max", "nt", "nrand", "seed"])),
        "pauli-otoc" => pauli_otoc(Options::parse_from(rest, &["L", "variant", "out", "t-max", "dt"])),
        _ => panic!("unknown subcommand {cmd}"),
    }
}

fn out_dir(args: &Options) -> PathBuf {
    let dir = PathBuf::from(args.str("out").unwrap_or("../data/speed_limit"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sizes(args: &Options) -> Vec<usize> {
    if let Some(list) = args.list("sizes") {
        list.into_iter().map(|x| x as usize).collect()
    } else {
        vec![args.usize("L", 12)]
    }
}

fn variants(args: &Options) -> Vec<Variant> {
    match args.str("variant").unwrap_or("all") {
        "all" => Variant::ALL.to_vec(),
        v => vec![Variant::parse(v)],
    }
}

fn csv(dir: &Path, name: &str) -> BufWriter<File> {
    BufWriter::new(File::create(dir.join(name)).unwrap())
}

/// Signed displacement of j from i0 on the ring, in −L/2 … L/2 − 1.
fn displacement(j: usize, i0: usize, l: usize) -> isize {
    ((j + l + l / 2 - i0) % l) as isize - (l / 2) as isize
}

fn axis(s: &str) -> usize {
    AXES.iter().position(|&a| a == s).unwrap_or_else(|| panic!("axis must be x, y or z, got {s}"))
}

fn export_terms(args: Options) {
    let dir = out_dir(&args);
    for v in variants(&args) {
        for l in sizes(&args) {
            let p = v.params(l);
            let mut f = csv(&dir, &format!("terms_{}_L{l}.csv", v.name()));
            writeln!(f, "string,coef").unwrap();
            for (s, c) in hamiltonian_terms(&p) {
                writeln!(f, "{},{c:.17e}", sl::pauli_label(s, l)).unwrap();
            }
            let mut f = csv(&dir, &format!("bond_terms_{}_L{l}.csv", v.name()));
            writeln!(f, "bond,kind,string,coef").unwrap();
            for (kind, j, s, c) in sl::local_terms(&p) {
                writeln!(f, "{j},{kind},{},{c:.17e}", sl::pauli_label(s, l)).unwrap();
            }
            if l <= 12 {
                let ham = Hamiltonian::new(&p);
                let states = sl::probe_states(&ham, &p);
                let mut f = csv(&dir, &format!("states_{}_L{l}.csv", v.name()));
                let names: Vec<String> = states.iter().flat_map(|(n, _)| [format!("{n}_re"), format!("{n}_im")]).collect();
                writeln!(f, "s,{}", names.join(",")).unwrap();
                for s in 0..1usize << l {
                    let row: Vec<String> =
                        states.iter().flat_map(|(_, psi)| [format!("{:.17e}", psi[s][0]), format!("{:.17e}", psi[s][1])]).collect();
                    writeln!(f, "{s},{}", row.join(",")).unwrap();
                }
            }
            println!("{} L = {l}: {} terms", v.name(), hamiltonian_terms(&p).len());
        }
    }
}

fn qsl_large(args: Options) {
    let dir = out_dir(&args);
    let (t_max, dt) = (args.f64("t-max", 3.5), args.f64("dt", 0.01));
    let krylov = args.usize("krylov", 300);
    let nt = (t_max / dt).round() as usize;
    for v in variants(&args) {
        for l in sizes(&args) {
            let start = Instant::now();
            let p = v.params(l);
            let ham = Hamiltonian::new(&p);
            let (e0, emax, steps, r0, rmax) = sl::extreme_eigenvalues(&ham, 800, 1e-9);
            println!(
                "{} L = {l}: E0 = {e0:.12}, Emax = {emax:.12} ({steps} Lanczos steps, residuals {r0:.1e}, {rmax:.1e}, {:.1} s)",
                v.name(),
                start.elapsed().as_secs_f64()
            );
            let mut summary = csv(&dir, &format!("qsl_summary_{}_L{l}.csv", v.name()));
            writeln!(
                summary,
                "L,variant,state,E,dE,E0,Emax,lanczos_steps,res_E0,res_Emax,krylov_steps,mean_check,F_tmax_krylov,F_tmax_direct,check_direct"
            )
            .unwrap();
            let mut trace = csv(&dir, &format!("qsl_trace_{}_L{l}.csv", v.name()));
            writeln!(trace, "L,variant,state,t,F,bures").unwrap();
            for (name, psi) in sl::probe_states(&ham, &p) {
                let mut hpsi = vec![[0.0; 2]; psi.len()];
                ham.apply(&psi, &mut hpsi);
                let e = sl::inner(&psi, &hpsi)[0];
                let de = (sl::inner(&hpsi, &hpsi)[0] - e * e).max(0.0).sqrt();
                let tol = 1e-8 * (emax - e0);
                assert!(e0 - tol <= e && e <= emax + tol, "{name}: E = {e} outside [{e0}, {emax}]");
                let (vals, w) = sl::spectral_measure(&ham, &psi, krylov);
                let mean: f64 = vals.iter().zip(&w).map(|(a, b)| a * b).sum();
                let f_krylov = sl::fidelity(&vals, &w, t_max);
                let psi_t = sl::evolve(&ham, psi.clone(), t_max);
                let o = sl::inner(&psi, &psi_t);
                let f_direct = o[0] * o[0] + o[1] * o[1];
                writeln!(
                    summary,
                    "{l},{},{name},{e:.15e},{de:.15e},{e0:.15e},{emax:.15e},{steps},{r0:.3e},{rmax:.3e},{},{:.3e},{f_krylov:.15e},{f_direct:.15e},{:.3e}",
                    v.name(),
                    vals.len(),
                    (mean - e).abs(),
                    (f_krylov - f_direct).abs()
                )
                .unwrap();
                assert!((f_krylov - f_direct).abs() < 1e-9, "{name}: Krylov F(t_max) off by {}", (f_krylov - f_direct).abs());
                for k in 0..=nt {
                    let t = k as f64 * dt;
                    let f = sl::fidelity(&vals, &w, t).min(1.0);
                    writeln!(trace, "{l},{},{name},{t:.4},{f:.15e},{:.15e}", v.name(), f.sqrt().acos()).unwrap();
                }
                println!(
                    "  {name:15} E = {e:9.4}, dE = {de:8.4}, Krylov {} steps, |F_K − F_direct|(t_max) = {:.1e}",
                    vals.len(),
                    (f_krylov - f_direct).abs()
                );
            }
            println!("  {:.1} s", start.elapsed().as_secs_f64());
        }
    }
}

fn scar_cone(args: Options) {
    let dir = out_dir(&args);
    let (t_max, dt) = (args.f64("t-max", 2.5), args.f64("dt", 0.02));
    let nt = (t_max / dt).round() as usize;
    let alphas: Vec<usize> = args.str("alphas").unwrap_or("z,y").split(',').map(axis).collect();
    let t_kicks = args.list("t-kicks").unwrap_or(vec![0.0, 5.0]);
    for v in variants(&args) {
        for l in sizes(&args) {
            let p = v.params(l);
            let ham = Hamiltonian::new(&p);
            let i0 = l / 2;
            for &tk in &t_kicks {
                let start = Instant::now();
                let mut f = csv(&dir, &format!("scar_cone_{}_L{l}_tk{tk}.csv", v.name()));
                writeln!(f, "L,variant,alpha,t_kick,t,j,r,Gx,Gy,Gz,Gmax,dx,dy,dz,singlet").unwrap();
                // σʸ only as a check at t_kick = 0
                for &alpha in alphas.iter().filter(|&&a| a == 2 || tk == 0.0) {
                    let mut cone = sl::ScarCone::new(&ham, p.h, i0, alpha, tk);
                    for k in 0..=nt {
                        if k > 0 {
                            cone.advance(dt);
                        }
                        let s = cone.measure();
                        for j in 0..l {
                            let g = [s.g[0][j], s.g[1][j], s.g[2][j]];
                            writeln!(
                                f,
                                "{l},{},{},{tk},{:.4},{j},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                                v.name(),
                                AXES[alpha],
                                k as f64 * dt,
                                displacement(j, i0, l),
                                g[0],
                                g[1],
                                g[2],
                                g.iter().fold(0.0f64, |m, &x| m.max(x)),
                                s.delta[0][j],
                                s.delta[1][j],
                                s.delta[2][j],
                                s.singlet[j]
                            )
                            .unwrap();
                        }
                    }
                }
                println!("{} L = {l} t_kick = {tk}: {:.1} s", v.name(), start.elapsed().as_secs_f64());
            }
        }
    }
}

fn otoc_typ(args: Options) {
    let dir = out_dir(&args);
    let l = args.usize("L", 14);
    let (t_max, nt, nrand) = (args.f64("t-max", 1.8), args.usize("nt", 10), args.usize("nrand", 4));
    let seed = args.usize("seed", 7) as u64;
    let i0 = l / 2;
    let sites: Vec<usize> = (0..l).collect();
    for v in variants(&args) {
        let start = Instant::now();
        let p = v.params(l);
        let ham = Hamiltonian::new(&p);
        let mut rng = Rng::new(seed * 7919 + l as u64);
        let states: Vec<_> = (0..nrand).map(|_| sl::haar_state(l, &mut rng)).collect();
        let mut f = csv(&dir, &format!("otoc_typ_{}_L{l}.csv", v.name()));
        writeln!(f, "L,variant,pair,t,j,r,C2,C2_err,C,C_err,nrand").unwrap();
        for k in 0..=nt {
            let t = t_max * k as f64 / nt as f64;
            for axis in [2, 0] {
                // value[sample][j]
                let values: Vec<Vec<f64>> = states.iter().map(|psi| sl::otoc_typical(&ham, psi, t, axis, i0, axis, &sites)).collect();
                for j in 0..l {
                    let c2: Vec<f64> = values.iter().map(|val| (1.0 - val[j]) / 2.0).collect();
                    let n = c2.len() as f64;
                    let mean = c2.iter().sum::<f64>() / n;
                    let err = if c2.len() > 1 {
                        (c2.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt()
                    } else {
                        f64::NAN
                    };
                    let c = mean.max(0.0).sqrt();
                    let c_err = if c > 0.0 { err / (2.0 * c) } else { err.sqrt() };
                    writeln!(
                        f,
                        "{l},{},{}{},{t:.4},{j},{},{mean:.6e},{err:.3e},{c:.6e},{c_err:.3e},{nrand}",
                        v.name(),
                        AXES[axis],
                        AXES[axis],
                        displacement(j, i0, l)
                    )
                    .unwrap();
                }
            }
            println!("{} L = {l}: t = {t:.2} ({:.1} s)", v.name(), start.elapsed().as_secs_f64());
        }
    }
}

fn pauli_otoc(args: Options) {
    let dir = out_dir(&args);
    let l = args.usize("L", 8);
    let (t_max, dt) = (args.f64("t-max", 2.5), args.f64("dt", 0.05));
    let steps = (t_max / dt).round() as usize;
    let i0 = l / 2;
    for v in variants(&args) {
        let start = Instant::now();
        let p = v.params(l);
        let mut f = csv(&dir, &format!("otoc_pauli_{}_L{l}.csv", v.name()));
        writeln!(f, "L,variant,pair,t,j,r,C2,C").unwrap();
        for alpha in 0..3 {
            let weights = sl::pauli_otoc(&p, alpha, i0, dt, steps);
            for (k, w) in weights.iter().enumerate() {
                for beta in 0..3 {
                    for (j, wj) in w.iter().enumerate() {
                        let c2 = sl::otoc_from_weights(wj, beta);
                        writeln!(
                            f,
                            "{l},{},{}{},{:.4},{j},{},{c2:.15e},{:.15e}",
                            v.name(),
                            AXES[alpha],
                            AXES[beta],
                            k as f64 * dt,
                            displacement(j, i0, l),
                            c2.max(0.0).sqrt()
                        )
                        .unwrap();
                    }
                }
            }
        }
        println!("{} L = {l}: {:.1} s", v.name(), start.elapsed().as_secs_f64());
    }
}

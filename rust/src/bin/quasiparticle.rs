//! One-magnon (quasiparticle) analysis of H_I alone (h = 0, D = 0) above uniform tower product states |n̂⟩^⊗L
//! (`quasiparticle.rs`). Variants uniform and random_c (seed 1, `Rng::new(1000 + L)`). Subcommands (CSV in --out,
//! default ../data/quasiparticle):
//!
//!   dispersion --sizes 8,12,16      qp_dispersion.csv (ε, ΔE and the 1-, 2-, 3-magnon weights of H|k⟩, numerical and
//!                                   analytic, every k, backgrounds down, minus_x, equatorial φ grid, phi5, ±(1,1,1)),
//!                                   qp_p1_spectrum.csv (eigenvalues of P₁HP₁), qp_bond_amps.csv
//!   spectral --sizes 12,14,16 [--steps 200]   qp_poles_L<L>.csv: Lanczos Ritz values and weights of |k⟩ (backgrounds
//!                                   down, minus_x, phi5); --steps 0 runs to an invariant Krylov space
//!   cheb --sizes 12,14,16 [--eta 0.05] [--tol 1e-13] [--omega-max 14] [--variants uniform,random_c]
//!                                   qp_cheb_L<L>.csv (Chebyshev moments μ_n of |k⟩: exact Lorentzian A(k, ω))
//!   terms --sizes 10,12             qp_terms_<variant>_L<L>.csv (string, coef: H_I) for the dense check in Python
//!   evolve --sizes 12,14,16 [--t-max 4] [--dt 0.02] [--phis 0.785,…]   qp_evol_<case>_<variant>_L<L>.csv (t, j, n, sx,
//!                                   sy, sz, p) and ..._summary.csv (t, N_mag, W0 … W3, W4plus, sum_p, norm, energy);
//!                                   cases down_magnon (S⁺_{L/2}|⇓⟩), minusx_{x,y,z} (σ^α_{L/2}|−⟩^⊗L), phi<φ>_z, n111_z, nm111_z
//!                                   (σᶻ_{L/2}|n̂(φ)⟩^⊗L, the magnon of that background)
//!
//! Magnon density n_j = (1 − n̂·⟨σ_j⟩)/2 in the frame of the background; p_j = ⟨R_{j,j+1}⟩.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use open_exact_scars::cli::Options;
use rayon::prelude::*;
use open_exact_scars::entanglement::{hermitian_eigenvalues, sym_eigenvalues};
use open_exact_scars::model::{hamiltonian_terms, Params};
use open_exact_scars::pauli::Pauli;
use open_exact_scars::quasiparticle::{self as qp, Frame};
use open_exact_scars::speed_limit::{apply_pauli, norm, pauli_label, singlet_weights, Lanczos};
use open_exact_scars::trajectory::{per_site_expectations, Hamiltonian, Rng, Trajectory};

const PI: f64 = std::f64::consts::PI;

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some((cmd, rest)) = argv.split_first() else {
        eprintln!("usage: quasiparticle <dispersion|spectral|terms|evolve> --key value ...");
        std::process::exit(2);
    };
    let rest = rest.to_vec();
    match cmd.as_str() {
        "dispersion" => dispersion(Options::parse_from(rest, &["sizes", "out"])),
        "spectral" => spectral(Options::parse_from(rest, &["sizes", "out", "steps", "backgrounds"])),
        "cheb" => cheb(Options::parse_from(rest, &["sizes", "out", "backgrounds", "eta", "tol", "omega-max", "variants"])),
        "terms" => terms(Options::parse_from(rest, &["sizes", "out"])),
        "evolve" => evolve(Options::parse_from(rest, &["sizes", "out", "t-max", "dt", "phis", "cases"])),
        _ => panic!("unknown subcommand {cmd}"),
    }
}

fn out_dir(args: &Options) -> PathBuf {
    let dir = PathBuf::from(args.str("out").unwrap_or("../data/quasiparticle"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn sizes(args: &Options, default: &[usize]) -> Vec<usize> {
    args.list("sizes").map_or(default.to_vec(), |v| v.into_iter().map(|x| x as usize).collect())
}

fn csv(dir: &Path, name: &str) -> BufWriter<File> {
    BufWriter::new(File::create(dir.join(name)).unwrap())
}

fn variants(l: usize) -> Vec<(&'static str, Params)> {
    vec![
        ("uniform", qp::h_i_params(Params::baseline(l))),
        ("random_c", qp::h_i_params(Params::random_c(l, &mut Rng::new(1000 + l as u64)))),
    ]
}

/// (name, frame, φ (NaN if not equatorial)).
fn background(name: &str) -> (Frame, f64) {
    let s = 1.0 / 3f64.sqrt();
    match name {
        "down" => (Frame::new([0.0, 0.0, -1.0]), f64::NAN),
        "minus_x" => (Frame::equatorial(0.0), 0.0),
        "n111" => (Frame::new([s, s, s]), f64::NAN),
        "nm111" => (Frame::new([-s, -s, -s]), f64::NAN),
        _ => {
            let phi: f64 = name.strip_prefix("phi").expect("background").parse().unwrap();
            (Frame::equatorial(phi), phi)
        }
    }
}

fn dispersion(args: Options) {
    let dir = out_dir(&args);
    let mut names: Vec<String> = vec!["down".into(), "minus_x".into(), "n111".into(), "nm111".into(), "phi5".into()];
    names.extend((1..32).map(|q| format!("phi{}", 2.0 * PI * q as f64 / 32.0)));
    let mut f = csv(&dir, "qp_dispersion.csv");
    writeln!(f, "variant,L,background,phi,nx,ny,nz,m,k,eps_num,eps_an,dE_num,dE_an,p1_num,p1_an,p2_num,p2_an,p3_num,p3_an,rest_num,g_mean,eps_cf,dE_cf").unwrap();
    let mut fs = csv(&dir, "qp_p1_spectrum.csv");
    writeln!(fs, "variant,L,background,phi,idx,eig_num,eig_an,max_dev_matrix").unwrap();
    let mut fb = csv(&dir, "qp_bond_amps.csv");
    writeln!(fb, "variant,L,background,phi,j,g,ar_re,ar_im,al_re,al_im,alr_re,alr_im").unwrap();
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    for l in sizes(&args, &[8, 12, 16]) {
        let t0 = Instant::now();
        for (vname, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for name in &names {
                let (fr, phi) = background(name);
                let amps = qp::bond_amplitudes(&p, &fr);
                let gm = amps.iter().map(|a| a.g).sum::<f64>() / l as f64;
                for (j, a) in amps.iter().enumerate() {
                    writeln!(fb, "{vname},{l},{name},{phi},{j},{},{},{},{},{},{},{}", a.g, a.ar[0], a.ar[1], a.al[0], a.al[1], a.alr[0], a.alr[1]).unwrap();
                }
                for m in 0..l {
                    let k = 2.0 * PI * m as f64 / l as f64;
                    let psi1 = qp::plane_wave(l, m);
                    let psi = qp::magnon_state(l, &fr, &psi1);
                    let (e, w) = qp::numeric_moments(&ham, &psi, &fr);
                    let an = qp::analytic_moments(&amps, &psi1);
                    let rest: f64 = w.iter().enumerate().filter(|(n, _)| !(1..=3).contains(n)).map(|(_, x)| x).sum();
                    let de = (w.iter().sum::<f64>() - e * e).max(0.0).sqrt();
                    let (ecf, decf) = if vname == "uniform" { qp::uniform_dispersion(&amps[0], k) } else { (f64::NAN, f64::NAN) };
                    worst.0 = worst.0.max((e - an.energy).abs());
                    worst.1 = worst.1.max((de - an.delta_e()).abs());
                    writeln!(
                        f,
                        "{vname},{l},{name},{phi},{},{},{},{m},{k},{e},{},{de},{},{},{},{},{},{},{},{rest},{gm},{ecf},{decf}",
                        fr.n[0], fr.n[1], fr.n[2], an.energy, an.delta_e(), w[1], an.p1, w[2], an.p2, w[3], an.p3
                    )
                    .unwrap();
                }
                let ma = qp::one_magnon_matrix(&amps);
                let (re, im) = qp::one_magnon_matrix_numeric(&ham, &fr);
                let dev = ma.iter().zip(&re).map(|(a, b)| (a - b).abs()).chain(im.iter().map(|x| x.abs())).fold(0.0, f64::max);
                worst.2 = worst.2.max(dev);
                let ea = sym_eigenvalues(ma, l);
                let en = hermitian_eigenvalues(&re, &im, l);
                for (i, (a, b)) in ea.iter().zip(&en).enumerate() {
                    writeln!(fs, "{vname},{l},{name},{phi},{i},{b},{a},{dev}").unwrap();
                }
            }
        }
        eprintln!("dispersion L={l}: {:.1} s", t0.elapsed().as_secs_f64());
    }
    eprintln!("max |ε_num − ε_an| = {:.2e}, max |ΔE_num − ΔE_an| = {:.2e}, max |P1HP1 num − an| = {:.2e}", worst.0, worst.1, worst.2);
}

fn spectral(args: Options) {
    let dir = out_dir(&args);
    let steps = args.usize("steps", 200);
    let bgs: Vec<String> = args.str("backgrounds").unwrap_or("down,minus_x,phi5").split(',').map(String::from).collect();
    for l in sizes(&args, &[12, 14, 16]) {
        let t0 = Instant::now();
        let tag = if steps == 0 { "_exhaust".to_string() } else if steps != 200 { format!("_steps{steps}") } else { String::new() };
        let mut f = csv(&dir, &format!("qp_poles_L{l}{tag}.csv"));
        writeln!(f, "variant,L,background,m,k,steps,exhausted,idx,theta,weight,residual").unwrap();
        for (vname, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for name in &bgs {
                let (fr, _) = background(name);
                for m in 0..l {
                    let k = 2.0 * PI * m as f64 / l as f64;
                    let psi = qp::magnon_state(l, &fr, &qp::plane_wave(l, m));
                    let mut lz = Lanczos::new(&ham, &psi);
                    while (steps == 0 || lz.steps() < steps) && !lz.exhausted {
                        lz.step();
                    }
                    let (vals, w, res) = lz.ritz();
                    for i in 0..vals.len() {
                        writeln!(f, "{vname},{l},{name},{m},{k},{},{},{i},{},{},{}", lz.steps(), lz.exhausted as u8, vals[i], w[i], res[i]).unwrap();
                    }
                }
                eprintln!("spectral L={l} {vname} {name}: {:.1} s", t0.elapsed().as_secs_f64());
            }
        }
    }
}

/// Chebyshev moments of |k⟩ for the exact Lorentzian-broadened A(k, ω) (`chebyshev_green`), enough moments for a
/// truncation error below --tol on |ω| ≤ --omega-max at broadening --eta (the smallest one used).
fn cheb(args: Options) {
    let dir = out_dir(&args);
    let eta = args.f64("eta", 0.05);
    let tol = args.f64("tol", 1e-13);
    let om_max = args.f64("omega-max", 14.0);
    let omegas: Vec<f64> = (0..=2800).map(|i| -om_max + 2.0 * om_max * i as f64 / 2800.0).collect();
    let bgs: Vec<String> = args.str("backgrounds").unwrap_or("down,minus_x,phi5").split(',').map(String::from).collect();
    for l in sizes(&args, &[12, 14, 16]) {
        let t0 = Instant::now();
        let mut f = csv(&dir, &format!("qp_cheb_L{l}.csv"));
        writeln!(f, "variant,L,background,m,k,a,b,eta_min,tol,n,mu").unwrap();
        let only: Option<Vec<String>> = args.str("variants").map(|s| s.split(',').map(String::from).collect());
        for (vname, p) in variants(l) {
            if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == vname)) {
                continue;
            }
            let ham = Hamiltonian::new(&p);
            let (a, b) = qp::chebyshev_window(&ham);
            let n_mom = qp::chebyshev_order(a, b, eta, &omegas, tol);
            eprintln!("cheb L={l} {vname}: window b ± a = {b:.4} ± {a:.4}, {n_mom} moments");
            for name in &bgs {
                let (fr, _) = background(name);
                // the k are independent: one per rayon task (a single H application at L ≤ 16 barely parallelizes)
                let mus: Vec<Vec<f64>> = (0..l)
                    .into_par_iter()
                    .map(|m| qp::chebyshev_moments(&ham, &qp::magnon_state(l, &fr, &qp::plane_wave(l, m)), a, b, n_mom))
                    .collect();
                for (m, mu) in mus.iter().enumerate() {
                    let k = 2.0 * PI * m as f64 / l as f64;
                    for (n, x) in mu.iter().enumerate() {
                        writeln!(f, "{vname},{l},{name},{m},{k},{a},{b},{eta},{tol},{n},{x:.17e}").unwrap();
                    }
                }
                eprintln!("cheb L={l} {vname} {name}: {:.1} s", t0.elapsed().as_secs_f64());
            }
        }
    }
}

fn terms(args: Options) {
    let dir = out_dir(&args);
    for l in sizes(&args, &[10, 12]) {
        for (vname, p) in variants(l) {
            let mut f = csv(&dir, &format!("qp_terms_{vname}_L{l}.csv"));
            writeln!(f, "string,coef").unwrap();
            for (s, c) in hamiltonian_terms(&p) {
                writeln!(f, "{},{c:.17e}", pauli_label(s, l)).unwrap();
            }
        }
    }
}

fn evolve(args: Options) {
    let dir = out_dir(&args);
    let t_max = args.f64("t-max", 4.0);
    let dt = args.f64("dt", 0.02);
    let n_steps = (t_max / dt).round() as usize;
    let phis = args.list("phis").unwrap_or_else(|| {
        let mut v: Vec<f64> = (1..8).map(|q| q as f64 * PI / 4.0).collect();
        v.push(5.0);
        v
    });
    // (case, background, kick axis)
    let mut cases: Vec<(String, String, usize)> = vec![
        ("down_magnon".into(), "down".into(), 0),
        ("minusx_x".into(), "minus_x".into(), 0),
        ("minusx_y".into(), "minus_x".into(), 1),
        ("minusx_z".into(), "minus_x".into(), 2),
        // control: n̂ ∥ ±(1,1,1), where |k⟩ is an exact eigenstate for uniform couplings (pure one-magnon cone)
        ("n111_z".into(), "n111".into(), 2),
        ("nm111_z".into(), "nm111".into(), 2),
    ];
    cases.extend(phis.iter().map(|phi| (format!("phi{phi:.4}_z"), format!("phi{phi}"), 2)));
    if let Some(sel) = args.str("cases") {
        let keep: Vec<&str> = sel.split(',').collect();
        cases.retain(|c| keep.contains(&c.0.as_str()));
    }
    for l in sizes(&args, &[12, 14, 16]) {
        let i0 = l / 2;
        for (vname, p) in variants(l) {
            let ham = Hamiltonian::new(&p);
            for (case, bg, axis) in &cases {
                let t0 = Instant::now();
                let (fr, _) = background(bg);
                let psi = apply_pauli(Pauli::single(*axis, i0), &qp::background(l, &fr));
                let mut traj = Trajectory::from_state(&ham, psi, 0);
                let mut f = csv(&dir, &format!("qp_evol_{case}_{vname}_L{l}.csv"));
                writeln!(f, "t,j,n,sx,sy,sz,p").unwrap();
                let mut fsum = csv(&dir, &format!("qp_evol_{case}_{vname}_L{l}_summary.csv"));
                writeln!(fsum, "t,N_mag,W0,W1,W2,W3,W4plus,sum_p,norm,energy").unwrap();
                let mut e0 = f64::NAN;
                let mut drift = (0.0f64, 0.0f64);
                for step in 0..=n_steps {
                    if step > 0 {
                        traj.unitary(dt);
                    }
                    let t = step as f64 * dt;
                    let [sx, sy, sz] = per_site_expectations(&traj.psi, l);
                    let pj = singlet_weights(&traj.psi, l);
                    let (e, _) = qp::numeric_moments(&ham, &traj.psi, &fr);
                    let w = qp::sector_weights(&traj.psi, l, &fr);
                    let nrm = norm(&traj.psi);
                    if step == 0 {
                        e0 = e;
                    }
                    drift = (drift.0.max((nrm - 1.0).abs()), drift.1.max((e - e0).abs()));
                    let mut nmag = 0.0;
                    for j in 0..l {
                        let n = 0.5 * (1.0 - (fr.n[0] * sx[j] + fr.n[1] * sy[j] + fr.n[2] * sz[j]));
                        nmag += n;
                        writeln!(f, "{t:.4},{j},{n:.12e},{:.12e},{:.12e},{:.12e},{:.12e}", sx[j], sy[j], sz[j], pj[j]).unwrap();
                    }
                    let w4: f64 = w[4..].iter().sum();
                    writeln!(
                        fsum,
                        "{t:.4},{nmag:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{w4:.12e},{:.12e},{nrm:.15e},{e:.15e}",
                        w[0], w[1], w[2], w[3], pj.iter().sum::<f64>()
                    )
                    .unwrap();
                }
                eprintln!(
                    "evolve L={l} {vname} {case}: E = {e0:.6}, max |norm − 1| = {:.1e}, max |E − E0| = {:.1e}, {:.1} s",
                    drift.0,
                    drift.1,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
    }
}

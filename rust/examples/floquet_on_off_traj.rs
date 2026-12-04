//! Pulsed depolarization trajectories on larger rings (e.g. L = 20) using `FloquetTraj`.
//! Uses window = 11 cycles (1.1 time units = t_e / 3 of continuous L=20, gamma=0.025, t_e=3.3),
//! verifies Phase 0 (cycles 1..=11, gamma=0) on 1 exact trajectory against (-cos ht, -sin ht, 0),
//! and then clones into n_traj trajectories for Phases 1..5+ through 1/e crossing.
//! Writes CSV with exact delta-method SEM on m_perp to $SCARS_DATA_DIR (or ../latex/presentation/data).
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;

use open_exact_scars::floquet::FloquetTraj;
use open_exact_scars::model::Params;
use open_exact_scars::noise::Channel;
use open_exact_scars::trajectory::{per_site_expectations, product_amplitudes, Amp, Rng};

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn measure_mperp(trajs: &[(Vec<Amp>, Rng)], l: usize) -> (f64, f64, f64, f64) {
    let n = trajs.len() as f64;
    let s = trajs
        .par_iter()
        .map(|(psi, _)| {
            let site = per_site_expectations(psi, l);
            let mx = site[0].iter().sum::<f64>() / l as f64;
            let my = site[1].iter().sum::<f64>() / l as f64;
            [mx, my, mx * mx, my * my, mx * my]
        })
        .reduce(
            || [0.0; 5],
            |mut a, b| {
                for (p, q) in a.iter_mut().zip(b) {
                    *p += q;
                }
                a
            },
        );
    let mx = s[0] / n;
    let my = s[1] / n;
    let dof = (n - 1.0).max(1.0);
    let var_mx = (s[2] / n - mx * mx).max(0.0) / dof;
    let var_my = (s[3] / n - my * my).max(0.0) / dof;
    let cov_xy = (s[4] / n - mx * my) / dof;
    let m_perp = mx.hypot(my);
    let err = if m_perp > 0.0 {
        (mx * mx * var_mx + my * my * var_my + 2.0 * mx * my * cov_xy)
            .max(0.0)
            .sqrt()
            / m_perp
    } else {
        var_mx.sqrt().hypot(var_my.sqrt())
    };
    (mx, my, m_perp, err)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let l: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(20);
    let n_traj: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(128);
    let dt = 0.1;
    let gamma = 0.025;
    let window: usize = 11; // t_e = 3.3 from existing continuous L=20, g=0.025 data -> window = t_e / 3 = 1.1

    let params = Params::random_c(l, &mut Rng::new(1000 + l as u64));
    let on = FloquetTraj::new(&params, &Channel::Xyz, gamma, dt);
    let off = FloquetTraj::new(&params, &Channel::Xyz, 0.0, dt);
    let mut psi_single = product_amplitudes(&vec![[-1.0, 0.0, 0.0]; l]);

    let out_dir = std::env::var_os("SCARS_DATA_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../latex/presentation/data"),
        PathBuf::from,
    );
    fs::create_dir_all(&out_dir).unwrap();

    let pulse_path = out_dir.join(format!("floquet_off_on_L{l}_g{gamma}.csv"));
    let mut pulse_csv = BufWriter::new(File::create(&pulse_path).unwrap());
    writeln!(pulse_csv, "cycle,t,gamma_previous,mx,my,m_perp,m_perp_err").unwrap();
    writeln!(pulse_csv, "0,0.000000,,-1.0000000000000e0,0.0000000000000e0,1.0000000000000e0,0.0000e0").unwrap();
    pulse_csv.flush().unwrap();

    let p_start = Instant::now();
    let mut dummy_rng = Rng::new(0x1234);
    for n in 1..=window {
        off.step_parallel(&mut psi_single, &mut dummy_rng);
        let site = per_site_expectations(&psi_single, l);
        let mx = site[0].iter().sum::<f64>() / l as f64;
        let my = site[1].iter().sum::<f64>() / l as f64;
        let amp = mx.hypot(my);
        let t = n as f64 * dt;
        let (sn, cs) = (params.h * t).sin_cos();
        assert!(
            (amp - 1.0).abs() < 1e-10 && (mx + cs).abs() < 1e-10 && (my + sn).abs() < 1e-10,
            "Phase 0 precession mismatch at cycle {n}: amp={amp}, mx={mx}, -cos={}",
            -cs
        );
        writeln!(pulse_csv, "{n},{t:.6},0,{mx:.13e},{my:.13e},{amp:.13e},0.0000e0").unwrap();
    }
    pulse_csv.flush().unwrap();
    println!("Phase 0 (cycles 1..={window}, gamma=0) verified in {:.1}s", p_start.elapsed().as_secs_f64());

    let base_pulse = mix(mix(mix(2u64) ^ l as u64) ^ gamma.to_bits());
    let mut trajs_pulse: Vec<(Vec<Amp>, Rng)> = (0..n_traj)
        .map(|k| (psi_single.clone(), Rng::new(base_pulse ^ mix(k as u64 + 1))))
        .collect();
    let inv_e = (-1.0f64).exp();
    let min_cycles = 6 * window; // 66 cycles (t=6.6): 3 full off windows + 3 on windows
    let max_cycles = 7 * window; // safety cap if 1/e takes slightly past t=6.6
    let mut pulse_cross: Option<usize> = None;

    for n in (window + 1)..=max_cycles {
        let phase = (n - 1) / window;
        let off_window = phase % 2 == 0;
        let (circuit, rate) = if off_window { (&off, 0.0) } else { (&on, gamma) };
        trajs_pulse.par_iter_mut().for_each(|(psi, rng)| circuit.step(psi, rng));
        let (mx, my, amp, err) = measure_mperp(&trajs_pulse, l);
        let t = n as f64 * dt;
        writeln!(pulse_csv, "{n},{t:.6},{rate},{mx:.13e},{my:.13e},{amp:.13e},{err:.4e}").unwrap();
        pulse_csv.flush().unwrap();
        if n % 5 == 0 || n == min_cycles {
            println!("  cycle {n:2} (t={t:.1}, rate={rate}): m_perp={amp:.4} +/- {err:.4} [{:.1}s]", p_start.elapsed().as_secs_f64());
        }
        if pulse_cross.is_none() && amp <= inv_e {
            pulse_cross = Some(n);
        }
        if pulse_cross.is_some() && n >= min_cycles {
            break;
        }
    }
    pulse_csv.flush().unwrap();
    println!(
        "Pulsed off-first L={l} (n_traj={n_traj}): 1/e crossing at cycle {:?} (t={:.1}) in {:.1}s -> {}",
        pulse_cross,
        pulse_cross.unwrap_or(max_cycles) as f64 * dt,
        p_start.elapsed().as_secs_f64(),
        pulse_path.display()
    );
}

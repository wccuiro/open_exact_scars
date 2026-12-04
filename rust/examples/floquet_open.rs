//! The Floquet circuit on the open chain (src/floquet.rs, `Params::periodic = false`; random c, realization
//! Rng::new(1000 · seed + L)), for the single-kick MPS runs (julia/single_kick_mps.jl):
//!   gates L dt [seed]: the gates of one noiseless step, in the order of application, as CSV
//!       L,dt,seed,gate,k,row,col,re,im      (sites k … k+3, local qubit q = site k + q = bit q of row/col, 0 = ↑)
//!   kick L dt cycles phase axis [site] [seed]: exact state vector (L ≤ 30) of one Pauli kick (axis 0 X, 1 Y, 2 Z;
//!       site default L/2) at age 0 on the product state with every spin along −(cos φ, sin φ, 0), then `cycles`
//!       noiseless steps; CSV  L,dt,phase,axis,cycle,t,site,mx,my,R  with R = ⟨R_{site,site+1}⟩ (NaN on the last
//!       site). The reference of the MPS code (same columns).
//! From rust/: cargo run --release --example floquet_open -- gates 48 0.1 > ../data/single_kick_mps/gates_L48_dt0.1.csv
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use open_exact_scars::floquet::{step_gates, FloquetTraj};
use open_exact_scars::model::Params;
use open_exact_scars::noise::Channel;
use open_exact_scars::trajectory::{per_site_expectations, product_amplitudes, Amp, Rng};

fn open_params(l: usize, seed: u64) -> Params {
    Params { periodic: false, ..Params::random_c(l, &mut Rng::new(1000 * seed + l as u64)) }
}

/// psi ← σ^axis_site psi, up to a global phase (Y = iXZ).
fn kick(psi: &mut [Amp], site: usize, axis: usize) {
    let bit = 1usize << site;
    if axis >= 1 {
        psi.par_iter_mut().enumerate().filter(|(s, _)| s & bit != 0).for_each(|(_, a)| *a = [-a[0], -a[1]]);
    }
    if axis <= 1 {
        psi.par_chunks_exact_mut(2 * bit).for_each(|pair| {
            let (up, down) = pair.split_at_mut(bit);
            up.swap_with_slice(down);
        });
    }
}

/// ⟨ψ|R_{j,j+1}|ψ⟩ = Σ_a |ψ(a) − ψ(b)|² / 2, a with site j up and j+1 down, b = a with both flipped (open chain).
fn singlet_weight(psi: &[Amp], j: usize) -> f64 {
    let (bj, bk) = (1usize << j, 1usize << (j + 1));
    (0..psi.len())
        .into_par_iter()
        .filter(|s| s & bj == 0 && s & bk != 0)
        .map(|a| {
            let b = a ^ bj ^ bk;
            let d = [psi[a][0] - psi[b][0], psi[a][1] - psi[b][1]];
            (d[0] * d[0] + d[1] * d[1]) / 2.0
        })
        .sum()
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize| -> f64 { args[i].parse().expect("numbers") };
    let mut csv = BufWriter::new(io::stdout().lock());
    match args.first().map(String::as_str) {
        Some("gates") => {
            assert!(args.len() == 3 || args.len() == 4, "usage: gates L dt [seed]");
            let (l, dt) = (num(1) as usize, num(2));
            let seed = if args.len() == 4 { num(3) as u64 } else { 1 };
            let gates = step_gates(&open_params(l, seed), dt);
            writeln!(csv, "L,dt,seed,gate,k,row,col,re,im")?;
            for (g, (k, w)) in gates.iter().enumerate() {
                for (row, values) in w.iter().enumerate() {
                    for (col, z) in values.iter().enumerate() {
                        writeln!(csv, "{l},{dt},{seed},{g},{k},{row},{col},{:.17e},{:.17e}", z[0], z[1])?;
                    }
                }
            }
            eprintln!("L = {l}, dt = {dt}, seed {seed}: {} gates per step", gates.len());
        }
        Some("kick") => {
            assert!((6..=8).contains(&args.len()), "usage: kick L dt cycles phase axis [site] [seed]");
            let (l, dt, cycles, phase, axis) = (num(1) as usize, num(2), num(3) as usize, num(4), num(5) as usize);
            let site = if args.len() >= 7 { num(6) as usize } else { l / 2 };
            let seed = if args.len() == 8 { num(7) as u64 } else { 1 };
            assert!(axis <= 2 && site < l);
            let floquet = FloquetTraj::new(&open_params(l, seed), &Channel::from_options(Some("xyz"), None, 1.0), 0.0, dt);
            let mut rng = Rng::new(1); // unused at γ = 0
            let mut psi = product_amplitudes(&vec![[-phase.cos(), -phase.sin(), 0.0]; l]);
            kick(&mut psi, site, axis);
            writeln!(csv, "L,dt,phase,axis,cycle,t,site,mx,my,R")?;
            for n in 0..=cycles {
                if n > 0 {
                    floquet.step_parallel(&mut psi, &mut rng);
                }
                let [mx, my, _] = per_site_expectations(&psi, l);
                for j in 0..l {
                    let r = if j + 1 < l { singlet_weight(&psi, j) } else { f64::NAN };
                    writeln!(csv, "{l},{dt},{phase:.12},{axis},{n},{:.8},{j},{:.15e},{:.15e},{r:.15e}", n as f64 * dt, mx[j], my[j])?;
                }
            }
            eprintln!("L = {l}, dt = {dt}, phase {phase}, axis {axis}, site {site}: {cycles} cycles");
        }
        _ => panic!("usage: floquet_open gates L dt [seed] | kick L dt cycles phase axis [site] [seed]"),
    }
    csv.flush()
}

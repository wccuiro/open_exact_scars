//! One depolarizing kick on |−⟩^⊗L at a random site k: σ^α_k with α = x, y, z (probability 1/3 each), then
//! evolution under H only (random c, seed 1). Output: singlet weight ⟨R_{j,j+1}⟩ = ‖R_{j,j+1} ψ‖² on every
//! bond of the ring against time, for each axis (the depolarizing result is the mean over the three).
//! From rust/: cargo run --release --example kjma_bond > ../data/kjma_bond.csv
//! Optional arguments (2026-11-28), in this order: L t_max dt site axes D, e.g. `-- 20 10 0.05 10 z 1,1,1`
//! (site −1 = the random site of the default run; axes any of x, y, z; D = DM vector of D·Σ_j S_j × S_{j+1}, or 0).
//! The defaults (16 12 0.05 −1 xyz 0) are the run of data/kjma_bond.csv.
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use open_exact_scars::model::Params;
use open_exact_scars::trajectory::{Amp, Hamiltonian, Rng, Trajectory};

/// psi ← σ^axis_site psi, up to a global phase (Y = iXZ).
fn kick(state: &mut Trajectory<'_>, site: usize, axis: char) {
    if axis == 'z' || axis == 'y' {
        state.flip(site);
    }
    if axis == 'x' || axis == 'y' {
        let bit = 1 << site;
        for pair in state.psi.chunks_exact_mut(2 * bit) {
            let (up, down) = pair.split_at_mut(bit);
            up.swap_with_slice(down);
        }
    }
}

/// ⟨ψ|R_{j,j+1}|ψ⟩ = Σ_a |ψ(a) − ψ(b)|² / 2, a with site j up and j+1 down, b = a with both flipped.
fn singlet_weight(psi: &[Amp], l: usize, j: usize) -> f64 {
    let (bj, bk) = (1usize << j, 1usize << ((j + 1) % l));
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
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or_else(|| default.to_string());
    let l: usize = arg(0, "16").parse().expect("L");
    let t_max: f64 = arg(1, "12").parse().expect("t_max");
    let dt: f64 = arg(2, "0.05").parse().expect("dt");
    let site: i64 = arg(3, "-1").parse().expect("site");
    let axes: Vec<char> = arg(4, "xyz").chars().collect();
    assert!(axes.iter().all(|a| "xyz".contains(*a)), "axes: any of x, y, z");
    let dm: Vec<f64> = arg(5, "0").split(',').map(|x| x.parse().expect("D")).collect();
    let dm = match dm.as_slice() {
        [d] if *d == 0.0 => [0.0; 3],
        [x, y, z] => [*x, *y, *z],
        _ => panic!("D: 0 or Dx,Dy,Dz"),
    };
    let params = Params { dm, ..Params::random_c(l, &mut Rng::new(1000 + l as u64)) };
    let ham = Hamiltonian::new(&params);
    let site = if site < 0 { (Rng::new(7).uniform() * l as f64) as usize % l } else { site as usize };
    eprintln!("L = {l}, kicked site {site}, axes {axes:?}, D = {dm:?}, t_max = {t_max}, dt = {dt}");
    let mut csv = BufWriter::new(io::stdout().lock());
    writeln!(csv, "L,kick_site,axis,t,bond,singlet")?;
    let steps = (t_max / dt).round() as usize;
    // decimals of t: 2 (the old files), more only if dt needs them (dt = 0.005: 3)
    let decimals = (2..10).find(|&d| (dt * 10f64.powi(d) - (dt * 10f64.powi(d)).round()).abs() < 1e-9).unwrap_or(10) as usize;
    for axis in axes {
        let mut state = Trajectory::new(&ham, 0); // |−⟩^⊗L
        kick(&mut state, site, axis);
        for step in 0..=steps {
            if step > 0 {
                state.unitary(dt);
            }
            let t = step as f64 * dt;
            for j in 0..l {
                writeln!(csv, "{l},{site},{axis},{t:.decimals$},{j},{:.12}", singlet_weight(&state.psi, l, j))?;
            }
        }
    }
    csv.flush()
}

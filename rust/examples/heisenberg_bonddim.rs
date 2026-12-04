//! Bond dimension of the two halves of a split ("meet in the middle") single-kick evolution, under the noiseless
//! Floquet circuit (src/floquet.rs; the channel `xyz` only labels the circuit, γ = 0):
//!   state:      |φ(τ)⟩ = U(τ) σᶻ_c |−⟩^⊗L (the kick perpendicular to the spin, D(0) = 2), Schrödinger picture;
//!   observable: A(τ) = U(τ)† A U(τ), Heisenberg picture (`Floquet::adjoint`, full Pauli basis, L ≤ 14 on 16 GB),
//!               for A = σˣ_c, R_{c−1,c} − 1/4 = −(XX + YY + ZZ)/4 on the bond c−1|c, and Σ_j σˣ_j.
//! ⟨A⟩ at age τ₁ + τ₂ is ⟨φ(τ₁)| A(τ₂) |φ(τ₁)⟩: the MPS of φ and the MPO of A each need the bond dimension of
//! their own half. Both are cut at the bond c−1|c next to the kicked site (block = sites 0 … ell − 1, c = ell): the
//! Schmidt spectrum of φ, and the operator Schmidt spectrum of A (normalized Pauli coordinates).
//!   chi_e = smallest number of Schmidt values whose discarded weight is ≤ e of the total (e = 1e-10, 1e-6, 1e-3).
//! On the ring the block has a second boundary, the bond L−1|0, at distance ell from c (left) and L − ell (right): the
//! numbers are those of one cut until the light cone reaches it. Σ_j σˣ_j has terms at both boundaries, so its rank
//! is about twice that of one cut (its terms add, their Schmidt ranks add).
//! From rust/: cargo run --release --example heisenberg_bonddim -- L dt cycles every ell [state_only] > out.csv
use std::io::{self, BufWriter, Write};
use std::time::Instant;

use rayon::prelude::*;

use open_exact_scars::entanglement::{block_spectrum_par, entropies, operator_weights};
use open_exact_scars::floquet::{Floquet, FloquetTraj};
use open_exact_scars::model::Params;
use open_exact_scars::noise::Channel;
use open_exact_scars::trajectory::{product_amplitudes, Rng};

/// Smallest number of the largest weights whose sum is ≥ (1 − eps) of the total.
fn chi(weights: &[f64], eps: f64) -> usize {
    let mut w: Vec<f64> = weights.iter().map(|&x| x.max(0.0)).collect();
    w.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let total: f64 = w.iter().sum();
    let mut kept = 0.0;
    for (k, x) in w.iter().enumerate() {
        kept += x;
        if total - kept <= eps * total {
            return k + 1;
        }
    }
    w.len()
}

fn row(csv: &mut impl Write, head: &str, weights: &[f64], chi_max: usize) -> io::Result<()> {
    let (s1, s2) = entropies(weights);
    writeln!(
        csv,
        "{head},{chi_max},{},{},{},{s1:.10},{s2:.10}",
        chi(weights, 1e-10),
        chi(weights, 1e-6),
        chi(weights, 1e-3)
    )
}

fn main() -> io::Result<()> {
    let args: Vec<f64> = std::env::args().skip(1).map(|a| a.parse().expect("numbers")).collect();
    assert!(args.len() == 5 || args.len() == 6, "usage: heisenberg_bonddim L dt cycles every ell [state_only]");
    let (l, dt, cycles, every, ell) = (args[0] as usize, args[1], args[2] as usize, args[3] as usize, args[4] as usize);
    let state_only = args.get(5).is_some_and(|&x| x != 0.0);
    assert!(ell >= 2 && ell < l && every >= 1);
    let c = ell; // kicked site and site of the observable: right of the cut ell−1|ell
    let params = Params::random_c(l, &mut Rng::new(1000 + l as u64));
    let channel = Channel::from_options(Some("xyz"), None, 1.0);
    eprintln!("L = {l}, dt = {dt}, {cycles} cycles, cut {}|{c}, every {every} cycles", c - 1);
    let mut csv = BufWriter::new(io::stdout().lock());
    writeln!(csv, "L,dt,cycle,t,object,ell,chi_max,chi_1e-10,chi_1e-6,chi_1e-3,S,S2")?;
    let start = Instant::now();

    // state: kick σᶻ_c on |−⟩^⊗L at phase 0
    let floquet = FloquetTraj::new(&params, &channel, 0.0, dt);
    let mut rng = Rng::new(1); // unused at γ = 0
    let mut psi = product_amplitudes(&vec![[-1.0, 0.0, 0.0]; l]);
    let bit = 1usize << c;
    psi.par_iter_mut().enumerate().filter(|(s, _)| s & bit != 0).for_each(|(_, a)| *a = [-a[0], -a[1]]);
    for n in 0..=cycles {
        if n > 0 {
            floquet.step_parallel(&mut psi, &mut rng);
        }
        if n % every == 0 {
            let head = format!("{l},{dt},{n},{:.4},state_kick_z,{ell}", n as f64 * dt);
            row(&mut csv, &head, &block_spectrum_par(&psi, l, ell), 1usize << ell.min(l - ell))?;
        }
    }
    csv.flush()?;
    eprintln!("state done, {:.1} s", start.elapsed().as_secs_f64());
    if state_only {
        return Ok(());
    }
    drop(psi);

    // observables, Heisenberg picture; coordinate index x | z << L (Y = both bits)
    let heisenberg = Floquet::new(&params, &channel, 0.0, dt).adjoint();
    let (b1, b2) = (1usize << (c - 1), 1usize << c);
    let observables: [(&str, Vec<(usize, f64)>); 3] = [
        ("op_x_local", vec![(b2, 1.0)]),
        ("op_R_minus_quarter", vec![(b1 | b2, -0.25), ((b1 | b2) | (b1 | b2) << l, -0.25), ((b1 | b2) << l, -0.25)]),
        ("op_x_sum", (0..l).map(|j| (1usize << j, 1.0)).collect()),
    ];
    for (name, terms) in observables {
        let mut a = vec![0.0; 1usize << (2 * l)];
        for (index, coef) in terms {
            a[index] += coef;
        }
        for n in 0..=cycles {
            if n > 0 {
                heisenberg.step(&mut a);
            }
            if n % every == 0 {
                let head = format!("{l},{dt},{n},{:.4},{name},{ell}", n as f64 * dt);
                row(&mut csv, &head, &operator_weights(&a, l, ell), 1usize << (2 * ell.min(l - ell)))?;
                csv.flush()?;
            }
        }
        eprintln!("{name} done, {:.1} s", start.elapsed().as_secs_f64());
    }
    Ok(())
}

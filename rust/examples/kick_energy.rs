//! One kick σ^axis_k on the scar state at time t_kick, H only before and after (random c, seed 1, optional DM term).
//! Before the kick the state is the exact precessing product state (reference 1, every spin along (−cos ht, −sin ht, 0);
//! H acts on the tower as h Sᶻ_tot with or without DM); at t_kick it is kicked and then evolved with e^{−iH dt}.
//! Per bond (j, j+1) and output time: the singlet weight ⟨R_{j,j+1}⟩, the local energy without the lifting term,
//! ⟨h^I_j⟩ (term of H_I on bond (j, j+1), sites j − 1 … j + 2, `model::bond_terms`) and ⟨h^DM_j⟩ = ⟨D·(S_j × S_{j+1})⟩
//! (`model::dm_bond_terms`), the norms ‖h^I_j ψ‖, ‖h^DM_j ψ‖, ‖(h^I_j + h^DM_j) ψ‖, and ⟨σᶻ_j⟩ of site j.
//! Checks (stderr): before the kick ⟨R⟩, ⟨h⟩, ‖h^I ψ‖ vanish and ‖h^DM_j ψ‖ = |D × m̂|/(2√2); at the kick
//! Σ_j ⟨h_j⟩ + (h/2) Σ_j ⟨σᶻ_j⟩ = ⟨ψ|H|ψ⟩, and that energy is conserved afterwards.
//! From rust/: cargo run --release --example kick_energy -- [L t_max dt site axis D t_kick] > out.csv
//! Defaults 20 5 0.01 10 z 0 0 (axis x, y or z; D = 0 or Dx,Dy,Dz; t_kick a multiple of dt).
//! Output: L,kick_site,axis,t_kick,t,bond,singlet,h_I,h_DM,nh_I,nh_DM,nh,sz.
//! (The first version, 2026-11-29, had only the kick at t = 0 and the columns L,kick_site,axis,t,bond,h_I,h_DM,sz;
//! with t_kick = 0 those columns are unchanged.)
use std::collections::BTreeMap;
use std::io::{self, BufWriter, Write};

use rayon::prelude::*;

use open_exact_scars::model::{bond_terms, dm_bond_terms, Params};
use open_exact_scars::pauli::Pauli;
use open_exact_scars::trajectory::{product_amplitudes, reference_bloch, Amp, Hamiltonian, Rng, Trajectory};

/// Pauli strings grouped by flip mask x: (x, [(z, coef · i^{n_y})]), so P|s⟩ = coef (−1)^{|z & s|} |s ^ x⟩.
type Groups = Vec<(usize, Vec<(usize, Amp)>)>;

fn grouped(terms: &[(Pauli, f64)]) -> Groups {
    let mut by_x: BTreeMap<usize, Vec<(usize, Amp)>> = BTreeMap::new();
    for &(p, h) in terms {
        let coef = [[h, 0.0], [0.0, h], [-h, 0.0], [0.0, -h]][(p.n_y() % 4) as usize];
        by_x.entry(p.x as usize).or_default().push((p.z as usize, coef));
    }
    by_x.into_iter().collect()
}

/// (h ψ)(t) = Σ_x Σ_terms coef (−1)^{|z & s|} ψ(s), s = t ^ x.
fn apply_at(psi: &[Amp], groups: &Groups, t: usize) -> Amp {
    let mut out = [0.0, 0.0];
    for (x, terms) in groups {
        let s = t ^ x;
        let (mut cr, mut ci) = (0.0, 0.0);
        for (z, c) in terms {
            let sign = if (z & s).count_ones() & 1 == 0 { 1.0 } else { -1.0 };
            cr += sign * c[0];
            ci += sign * c[1];
        }
        let [pr, pi] = psi[s];
        out[0] += cr * pr - ci * pi;
        out[1] += cr * pi + ci * pr;
    }
    out
}

/// For h^I (groups `gi`) and h^DM (`gd`) of one bond: [⟨h^I⟩, ⟨h^DM⟩, ‖h^I ψ‖², ‖h^DM ψ‖², ‖(h^I + h^DM) ψ‖²,
/// Im ⟨h^I⟩, Im ⟨h^DM⟩] in one pass over the amplitudes.
fn bond_measure(psi: &[Amp], gi: &Groups, gd: &Groups) -> [f64; 7] {
    (0..psi.len())
        .into_par_iter()
        .map(|t| {
            let (vi, vd) = (apply_at(psi, gi, t), apply_at(psi, gd, t));
            let [pr, pi] = psi[t];
            let vs = [vi[0] + vd[0], vi[1] + vd[1]];
            [
                pr * vi[0] + pi * vi[1],
                pr * vd[0] + pi * vd[1],
                vi[0] * vi[0] + vi[1] * vi[1],
                vd[0] * vd[0] + vd[1] * vd[1],
                vs[0] * vs[0] + vs[1] * vs[1],
                pr * vi[1] - pi * vi[0],
                pr * vd[1] - pi * vd[0],
            ]
        })
        .reduce(|| [0.0; 7], |a, b| std::array::from_fn(|k| a[k] + b[k]))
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

/// ⟨σᶻ_j⟩ for every site.
fn sz(psi: &[Amp], l: usize) -> Vec<f64> {
    (0..l)
        .map(|j| {
            psi.par_iter()
                .enumerate()
                .map(|(s, a)| if (s >> j) & 1 == 0 { 1.0 } else { -1.0 } * (a[0] * a[0] + a[1] * a[1]))
                .sum()
        })
        .collect()
}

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

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or_else(|| default.to_string());
    let l: usize = arg(0, "20").parse().expect("L");
    let t_max: f64 = arg(1, "5").parse().expect("t_max");
    let dt: f64 = arg(2, "0.01").parse().expect("dt");
    let site: usize = arg(3, "10").parse().expect("site");
    let axis: char = arg(4, "z").parse().expect("axis");
    assert!("xyz".contains(axis), "axis: x, y or z");
    let dm: Vec<f64> = arg(5, "0").split(',').map(|x| x.parse().expect("D")).collect();
    let dm = match dm.as_slice() {
        [d] if *d == 0.0 => [0.0; 3],
        [x, y, z] => [*x, *y, *z],
        _ => panic!("D: 0 or Dx,Dy,Dz"),
    };
    let t_kick: f64 = arg(6, "0").parse().expect("t_kick");
    let kick_step = (t_kick / dt).round() as usize;
    assert!((kick_step as f64 * dt - t_kick).abs() < 1e-9, "t_kick must be a multiple of dt");
    let params = Params { dm, ..Params::random_c(l, &mut Rng::new(1000 + l as u64)) };
    let ham = Hamiltonian::new(&params);
    let local: Vec<(Groups, Groups)> =
        (0..l).map(|j| (grouped(&bond_terms(&params, j)), grouped(&dm_bond_terms(&params, j)))).collect();
    eprintln!("L = {l}, kicked site {site}, axis {axis}, D = {dm:?}, t_kick = {t_kick}, t_max = {t_max}, dt = {dt}");

    let mut csv = BufWriter::new(io::stdout().lock());
    writeln!(csv, "L,kick_site,axis,t_kick,t,bond,singlet,h_I,h_DM,nh_I,nh_DM,nh,sz")?;
    let steps = (t_max / dt).round() as usize;
    // decimals of t: 2, more only if dt needs them
    let decimals = (2..10).find(|&d| (dt * 10f64.powi(d) - (dt * 10f64.powi(d)).round()).abs() < 1e-9).unwrap_or(10) as usize;
    let mut state: Option<Trajectory> = None;
    let (mut e0, mut drift, mut max_im) = (0.0, 0.0f64, 0.0f64);
    let (mut pre_zero, mut pre_dm) = (0.0f64, 0.0f64);
    for step in 0..=steps {
        let t = step as f64 * dt;
        if step == kick_step {
            let mut s = Trajectory::product(&ham, &reference_bloch(l, params.h, t, None), 0);
            kick(&mut s, site, axis);
            state = Some(s);
        } else if let Some(s) = state.as_mut() {
            s.unitary(dt);
        }
        let reference;
        let psi: &[Amp] = match &state {
            Some(s) => &s.psi,
            None => {
                reference = product_amplitudes(&reference_bloch(l, params.h, t, None));
                &reference
            }
        };
        let z = sz(psi, l);
        let mut e = params.h / 2.0 * z.iter().sum::<f64>();
        // before the kick: spins along m̂ = (−cos ht, −sin ht, 0), ‖h^DM_j ψ‖ = |D × m̂| / (2√2)
        let (sin, cos) = (params.h * t).sin_cos();
        let m = [-cos, -sin, 0.0];
        let dxm = [dm[1] * m[2] - dm[2] * m[1], dm[2] * m[0] - dm[0] * m[2], dm[0] * m[1] - dm[1] * m[0]];
        let nh_dm_tower = (dxm.iter().map(|x| x * x).sum::<f64>() / 8.0).sqrt();
        for (j, (gi, gd)) in local.iter().enumerate() {
            let r = singlet_weight(psi, l, j);
            let b = bond_measure(psi, gi, gd);
            max_im = max_im.max(b[5].abs()).max(b[6].abs());
            e += b[0] + b[1];
            let (nh_i, nh_dm, nh) = (b[2].sqrt(), b[3].sqrt(), b[4].sqrt());
            if state.is_none() {
                pre_zero = pre_zero.max(r.abs()).max(b[0].abs()).max(b[1].abs()).max(nh_i);
                pre_dm = pre_dm.max((nh_dm - nh_dm_tower).abs());
            }
            writeln!(
                csv,
                "{l},{site},{axis},{t_kick},{t:.decimals$},{j},{r:.12},{:.12},{:.12},{nh_i:.12},{nh_dm:.12},{nh:.12},{:.12}",
                b[0], b[1], z[j]
            )?;
        }
        if step == kick_step {
            let s = state.as_ref().unwrap();
            let mut h_psi = vec![[0.0; 2]; s.psi.len()];
            ham.apply(&s.psi, &mut h_psi);
            let e_h: f64 = s.psi.iter().zip(&h_psi).map(|(a, b)| a[0] * b[0] + a[1] * b[1]).sum();
            e0 = e;
            eprintln!("at the kick: E from the local terms = {e:.12}, <psi|H|psi> = {e_h:.12}, difference {:.1e}", e - e_h);
        } else if state.is_some() {
            drift = drift.max((e - e0).abs());
        }
    }
    if kick_step > 0 {
        eprintln!("before the kick: max |<R>|, |<h>|, ||h^I psi|| = {pre_zero:.1e}; max | ||h^DM psi|| - |D x m|/(2 sqrt 2) | = {pre_dm:.1e}");
    }
    eprintln!("after the kick: max |E(t) - E(t_kick)| = {drift:.1e}; max |Im <h_j>| = {max_im:.1e}");
    csv.flush()
}

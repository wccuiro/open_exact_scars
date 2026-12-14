//! Full exact diagonalization of the Lindbladian (LAPACK from Intel MKL, linked by build.rs).
//!
//!     cargo run --release --bin ed -- [--gamma 0.01] [--L 6 | --lmin 4 --lmax 6] [--seed 1] [--open 0|1]
//!                                     [--channel z|x|y|dep|xyz|decay|thermal] [--nbar 1] [--single-pair 0|1]
//!                                     [--init minus-x|neel|neel-x[,...]]
//!
//! --init: the initial state(s) for c_k, o_k, pw and the checks; a comma list (e.g. minus-x,neel) writes one CSV per
//! state from one diagonalization (file suffix _init<state>, none for minus-x; neel and neel-x need even L).
//!
//! --channel: the single-site noise (noise.rs; default σᶻ dephasing); the file name gets the channel suffix.
//!
//! Model coefficients: src/parameters.rs.
//!
//! H: baseline with random c, the realization of the `disorder` and `probes` binaries.
//! --single-pair 1: prepare a positive state with the strongest oscillating fidelity pair
//! and propagate it for two periods. Writes state.csv and fidelity.csv under data/single_pair/.
//!
//! γ > 0: 𝓛 is a dense real 4^L × 4^L matrix in the Pauli basis (coordinates r_P of ρ = 2^{−L} Σ r_P P);
//!   dgeev gives all eigenvalues λ and the right and left eigenvectors.
//! γ = 0: 𝓛 = −i[H, ·] is massively degenerate (every |E⟩⟨E| has λ = 0), so eigenvectors from a
//!   general solver are arbitrary mixtures. Instead H (2^L × 2^L) is diagonalized with zheevd, and the
//!   modes are |m⟩⟨n| with λ = −i(E_m − E_n).
//!
//! For every right eigenvector R (as a 2^L × 2^L matrix) with P = P_tower, Q = 1 − P:
//!   tower = ‖P R P‖ / ‖R‖,  mixed = √(‖P R Q‖² + ‖Q R P‖²) / ‖R‖,  bulk = ‖Q R Q‖ / ‖R‖
//! (Frobenius norms, tower² + mixed² + bulk² = 1), and for the left eigenvector U
//!   energy_overlap = |Tr(H U)| / (‖H‖ ‖U‖).
//!
//! --open 1: open chain (terms that leave 0 … L−1 dropped) instead of the periodic ring of parameters.rs.
//!
//! Output: data/spectrum_L<L>.csv (spectrum_open_L<L>.csv with --open 1) with columns
//!   L, gamma, re, im, tower, mixed, bulk, energy_overlap, oc_re, oc_im, oc_abs
//! (both γ = 0 and the chosen γ). oc = o_k c_k = ⟨⟨ρ₀|r_k⟩⟩⟨⟨l_k|ρ₀⟩⟩ for ρ₀ = |−⟩⟨−|^⊗L
//! in the biorthonormal eigenbasis ⟨⟨l_j|r_k⟩⟩ = δ_jk (Eq. (S5) of arXiv:2610.22223). Checks are printed.
//! Then pw0 … pwL: Pauli-weight histogram W_k(w) = Σ_{|P| = w} r_P² of the mode's part of ρ₀,
//! X_k = c_k R_k (2 Re(c_k R_k) for a complex pair; both rows of the pair carry the same values), r_P = Tr(X_k P),
//! |P| = number of non-identity sites. The steady-state row gives the histogram of ρ_ss (𝟙/2^L: W(0) = 1);
//! every other mode is traceless (W(0) = 0), so the histogram of ρ_ss + X_k is the sum of the two rows.
//! NaN at γ = 0. Check printed (channels without feed): Re λ = γ Σ_P d_P |v_P|² / Σ_P |v_P|² for every right
//! eigenvector v (the Hamiltonian part is antisymmetric); xyz noise: d_P = −4|P|, so Re λ = −4γ ⟨|P|⟩.
//! A failed check is reported after the CSV is written (exit status 1), so a long run keeps its data.
//!
//! Sizes: L ≤ 8. MKL is used through its ILP64 interface (64-bit integers, set at start and checked with a
//! pivoted dgetrf): at L = 8 the matrix has 4^16 = 2^32 elements, beyond the 2^31 − 1 of the LP64 interface.
//! Memory with both eigenvector sets: 3 · 8 · 16^L bytes (L = 7: 6.4 GB, L = 8: 103 GB).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use rayon::prelude::*;

use open_exact_scars::cli::Options;
use open_exact_scars::liouville::{Liouvillian, Propagator};
use open_exact_scars::noise::Channel;
use open_exact_scars::model::{hamiltonian_terms, Params};
use open_exact_scars::pauli::Pauli;
use open_exact_scars::tower;
use open_exact_scars::trajectory::Rng;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

const COL_MAJOR: i32 = 102;
const MKL_INTERFACE_ILP64: i32 = 1;

/// lapack_int of MKL's ILP64 interface (selected at run time by `use_ilp64`).
type LapackInt = i64;

extern "C" {
    fn LAPACKE_dgeev(
        layout: i32,
        jobvl: u8,
        jobvr: u8,
        n: LapackInt,
        a: *mut f64,
        lda: LapackInt,
        wr: *mut f64,
        wi: *mut f64,
        vl: *mut f64,
        ldvl: LapackInt,
        vr: *mut f64,
        ldvr: LapackInt,
    ) -> LapackInt;
    fn LAPACKE_zheevd(layout: i32, jobz: u8, uplo: u8, n: LapackInt, a: *mut C64, lda: LapackInt, w: *mut f64) -> LapackInt;
    fn LAPACKE_dgetrf(layout: i32, m: LapackInt, n: LapackInt, a: *mut f64, lda: LapackInt, ipiv: *mut LapackInt) -> LapackInt;
    fn MKL_Set_Interface_Layer(required: i32) -> i32;
    fn MKL_Get_Max_Threads() -> i32;
    fn MKL_Set_Num_Threads(n: i32);
}

/// Selects MKL's ILP64 interface (must come before any other MKL call) and checks that it is active:
/// dgetrf writes its pivot indices as 64-bit integers only under ILP64 (under LP64 the two 32-bit pivots
/// of this 2 × 2 matrix would land in ipiv[0]). Integer arguments passed by value cannot detect the mismatch.
fn use_ilp64() {
    let layer = unsafe { MKL_Set_Interface_Layer(MKL_INTERFACE_ILP64) };
    assert_eq!(layer, MKL_INTERFACE_ILP64, "MKL refused the ILP64 interface layer (returned {layer})");
    let mut a = [0.0, 1.0, 1.0, 0.0]; // [[0, 1], [1, 0]]: the first column needs a row swap
    let mut ipiv: [LapackInt; 2] = [-1, -1];
    let info = unsafe { LAPACKE_dgetrf(COL_MAJOR, 2, 2, a.as_mut_ptr(), 2, ipiv.as_mut_ptr()) };
    assert!(info == 0 && ipiv == [2, 2], "MKL ILP64 check failed: dgetrf info = {info}, ipiv = {ipiv:?} (expected [2, 2])");
}

/// i^k for k in 0..4, as (re, im).
const I_POW: [(f64, f64); 4] = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];

/// One mode: eigenvalue, weights, fidelity overlap o_k c_k with |−⟩⟨−|^⊗L,
/// min_θ Tr[(ρ_ss + α_max(θ) Re(e^{iθ} R_k)) Σ_j R_{j,j+1}], and spectral singlet contribution
/// cr = c_k Tr(R_k Σ_j R_{j,j+1}) (0 for the steady state, so Tr[(ρ_ss + c_k R_k) Σ R_{i,i+1}] = L/4 + cr).
struct Mode {
    re: f64,
    im: f64,
    tower: f64,
    mixed: f64,
    bulk: f64,
    energy: f64,
    oc_re: f64,
    oc_im: f64,
    oc_abs: f64,
    sum_r_min: f64,
    cr_re: f64,
    cr_im: f64,
    /// Pauli-weight histogram W_k(w), w = 0 … L, of X_k = c_k R_k (NaN at γ = 0)
    pw: Vec<f64>,
}

fn main() {
    let args = Options::parse(&["gamma", "L", "lmin", "lmax", "seed", "open", "channel", "nbar", "single-pair", "init"]);
    let inits: Vec<String> = args.str("init").unwrap_or("minus-x").split(',').map(str::to_string).collect();
    for (i, init) in inits.iter().enumerate() {
        assert!(["minus-x", "neel", "neel-x"].contains(&init.as_str()), "--init minus-x, neel or neel-x, got {init}");
        assert!(!inits[..i].contains(init), "--init lists {init} twice");
    }
    let channel = Channel::parse(args.str("channel").unwrap_or("z"), args.f64("nbar", 1.0));
    let open_chain = args.usize("open", 0) == 1;
    let gamma = args.f64("gamma", 0.01);
    let sizes = args.sizes(4, 6);
    let seed = args.usize("seed", 1) as u64;
    let single_pair = match args.usize("single-pair", 0) {
        0 => false,
        1 => true,
        _ => panic!("--single-pair expects 0 or 1"),
    };
    if single_pair {
        assert!(gamma.is_finite() && gamma > 0.0 && channel.feed() == 0.0,
            "single-pair preparation around I/d requires positive gamma and unital noise");
        assert!(inits.len() == 1, "--single-pair takes one --init");
    }
    assert!(*sizes.end() <= 8, "dense ED needs 3 · 8 · 16^L bytes (matrix and both eigenvector sets)");
    use_ilp64();
    let mut failures: Vec<String> = Vec::new();

    let data = std::env::var_os("SCARS_DATA_DIR")
        .map_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../data"), PathBuf::from);
    fs::create_dir_all(&data).expect("cannot create data/");

    for l in sizes {
        let start = Instant::now();
        let mut params = Params::random_c(l, &mut Rng::new(1000 * seed + l as u64));
        if open_chain {
            params.periodic = false;
        }
        let phi = tower::states(l);

        let mut liou = Liouvillian::new(&params);
        if channel != Channel::Z {
            liou.set_channel(channel);
        }
        let pair_dir = single_pair.then(|| {
            let boundary = if open_chain { "open" } else { "periodic" };
            let noise = args.str("channel").unwrap_or("z");
            data.join("single_pair").join(format!("{noise}_seed{seed}_{boundary}")).join(format!("L{l}_g{gamma}"))
        });
        // one diagonalization for every initial state
        let eig = dgeev(liou.dense(gamma), liou.dim(), true);
        let closed = closed_modes(&params, &phi);

        // γ = 0 cross-check at small L: the dense 𝓛 at γ = 0 has the spectrum −i(E_m − E_n)
        if l <= 5 {
            let (wr, wi, _, _) = dgeev(liou.dense(0.0), liou.dim(), false);
            let mut a: Vec<f64> = wi.clone();
            let mut b: Vec<f64> = closed.iter().map(|m| m.im).collect();
            a.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            let dev = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            let re = wr.iter().map(|x| x.abs()).fold(0.0, f64::max);
            println!("L = {l}: gamma = 0 cross-check, dense dgeev vs −i(E_m − E_n): largest |Δ Im λ| = {dev:.1e}, largest |Re λ| = {re:.1e}");
        }

        for (i_init, init) in inits.iter().enumerate() {
            // ρ₀ in the unnormalized Pauli coordinates r_P = Tr(ρ₀ P) (full basis: one string per orbit)
            let r0_raw = match init.as_str() {
                "minus-x" => liou.initial_state(),
                _ => {
                    assert!(l % 2 == 0, "--init {init} needs even L");
                    let bloch: Vec<[f64; 3]> = (0..l)
                        .map(|j| {
                            let s = if j % 2 == 0 { 1.0 } else { -1.0 };
                            if init == "neel" { [0.0, 0.0, s] } else { [s, 0.0, 0.0] }
                        })
                        .collect();
                    liou.product_state(&bloch)
                }
            };
            let Some((open, failed)) =
                open_modes(&params, &liou, &phi, gamma, &eig, &r0_raw, init, pair_dir.as_deref())
            else {
                continue;
            };
            failures.extend(failed.into_iter().map(|f| format!("L = {l}, init {init}: {f}")));

            // checks at γ > 0 (the same for every initial state): steady states, −2γL ≤ Re λ ≤ 0,
            // Σ λ = Tr 𝓛 = γ Σ_P diag(P) = γ L 4^(L−1) (d_x + d_y + d_z) (σᶻ dephasing: −γ L 4^L)
            if i_init == 0 {
                let max_re = open.iter().map(|m| m.re).fold(f64::MIN, f64::max);
                let zero_tol = 1e-10_f64.min(1e-2 * gamma);
                let n_zero = open.iter().filter(|m| m.re.hypot(m.im) < zero_tol).count();
                let min_re = open.iter().map(|m| m.re).fold(f64::MAX, f64::min);
                let trace: f64 = open.iter().map(|m| m.re).sum();
                let expected = gamma * l as f64 * 4f64.powi(l as i32 - 1) * channel.site_diag().iter().sum::<f64>();
                println!(
                    "L = {l}: gamma = {gamma}: max Re λ = {max_re:.1e}, {n_zero} eigenvalue(s) with |λ| < {zero_tol:.1e}, \
                     min Re λ / (2γL) = {:.4}, Σ Re λ / Tr 𝓛 = {:.12}",
                    min_re / (2.0 * gamma * l as f64),
                    trace / expected
                );
                let n_tower = open.iter().filter(|m| m.tower > 0.9).count();
                println!("L = {l}: {n_tower} modes with tower weight > 0.9 (the tower has (L + 1)² = {} coherences)", (l + 1) * (l + 1));
            }

            let init_sfx = if init == "minus-x" { String::new() } else { format!("_init{init}") };
            let name = format!("spectrum{}_L{l}{}{init_sfx}.csv", if open_chain { "_open" } else { "" }, channel.suffix());
            let mut csv = BufWriter::new(File::create(data.join(name)).unwrap());
            let pw_cols: String = (0..=l).map(|w| format!(",pw{w}")).collect();
            writeln!(csv, "L,gamma,re,im,tower,mixed,bulk,energy_overlap,oc_re,oc_im,oc_abs,sum_r_min,cr_re,cr_im{pw_cols}").unwrap();
            for (g, modes) in [(0.0, &closed), (gamma, &open)] {
                for m in modes.iter() {
                    let pw: String = m.pw.iter().map(|x| format!(",{x:.12e}")).collect();
                    writeln!(
                        csv,
                        "{l},{g},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.6e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e}{pw}",
                        m.re, m.im, m.tower, m.mixed, m.bulk, m.energy, m.oc_re, m.oc_im, m.oc_abs, m.sum_r_min, m.cr_re, m.cr_im
                    )
                    .unwrap();
                }
            }
        }
        println!("L = {l}: dimension {}, {:.1?}", liou.dim(), start.elapsed());
    }
    if !failures.is_empty() {
        for f in &failures {
            eprintln!("CHECK FAILED (CSV written anyway): {f}");
        }
        std::process::exit(1);
    }
}

/// γ = 0: modes |m⟩⟨n| from the eigenstates of H.
fn closed_modes(params: &Params, phi: &[Vec<f64>]) -> Vec<Mode> {
    let l = params.l;
    let n = 1usize << l;
    let terms = hamiltonian_terms(params);
    // dense H, column-major: H[t, s] += h i^k for P|s⟩ = i^k |t⟩
    let mut h = vec![C64::default(); n * n];
    for &(p, coef) in &terms {
        for s in 0..n as u32 {
            let (t, k) = p.apply(s);
            let (re, im) = I_POW[k as usize];
            let e = &mut h[s as usize * n + t as usize];
            e.re += coef * re;
            e.im += coef * im;
        }
    }
    let h_norm = h.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>().sqrt();
    let mut energies = vec![0.0; n];
    let info = unsafe {
        LAPACKE_zheevd(COL_MAJOR, b'V', b'U', n as LapackInt, h.as_mut_ptr(), n as LapackInt, energies.as_mut_ptr())
    };
    assert_eq!(info, 0, "zheevd failed");

    // tower weight of each eigenstate, Σ_n |⟨Φ_n|E⟩|²
    let w: Vec<f64> = (0..n)
        .map(|m| {
            let v = &h[m * n..(m + 1) * n];
            phi.iter()
                .map(|f| {
                    let (re, im) = f.iter().zip(v).fold((0.0, 0.0), |(a, b), (x, z)| (a + x * z.re, b + x * z.im));
                    re * re + im * im
                })
                .sum()
        })
        .collect();
    let scars: Vec<usize> = (0..n).filter(|&m| w[m] > 0.5).collect();
    let dev = w.iter().map(|x| x.min(1.0 - x)).fold(0.0, f64::max);
    let mut e_scar: Vec<f64> = scars.iter().map(|&m| energies[m]).collect();
    e_scar.sort_by(f64::total_cmp);
    let e_dev = e_scar
        .iter()
        .enumerate()
        .map(|(i, e)| (e - params.h * (i as f64 - l as f64 / 2.0)).abs())
        .fold(0.0, f64::max);
    println!(
        "L = {l}: H: {} eigenstates in the tower (expected {}), tower weights within {dev:.1e} of 0 or 1, \
         scar energies within {e_dev:.1e} of h(L/2 − n)",
        scars.len(),
        l + 1
    );

    // overlap of each eigenstate with |−⟩^⊗L: p_m = |⟨E_m|−⟩^⊗L|²
    let inv_sqrt_n = (n as f64).sqrt().recip();
    let p_minus: Vec<f64> = (0..n)
        .map(|m| {
            let v = &h[m * n..(m + 1) * n];
            let (re, im) = v.iter().enumerate().fold((0.0, 0.0), |(a, b), (s, z)| {
                let sgn = if (s as u32).count_ones() % 2 == 0 { inv_sqrt_n } else { -inv_sqrt_n };
                (a + sgn * z.re, b + sgn * z.im)
            });
            re * re + im * im
        })
        .collect();

    let mut modes = Vec::with_capacity(n * n);
    for a in 0..n {
        for b in 0..n {
            let (wa, wb) = (w[a], w[b]);
            let oc = p_minus[a] * p_minus[b];
            modes.push(Mode {
                re: 0.0,
                im: -(energies[a] - energies[b]),
                tower: (wa * wb).sqrt(),
                mixed: (wa * (1.0 - wb) + (1.0 - wa) * wb).max(0.0).sqrt(),
                bulk: ((1.0 - wa) * (1.0 - wb)).max(0.0).sqrt(),
                energy: if a == b { energies[a].abs() / h_norm } else { 0.0 },
                oc_re: oc,
                oc_im: 0.0,
                oc_abs: oc,
                sum_r_min: f64::NAN,
                cr_re: f64::NAN,
                cr_im: f64::NAN,
                pw: vec![f64::NAN; l + 1],
            });
        }
    }
    modes
}

#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn c_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

/// Solve small complex linear system A x = b (row-major m × m) by Gaussian elimination with partial pivoting.
fn solve_complex(mut a: Vec<(f64, f64)>, mut b: Vec<(f64, f64)>, m: usize) -> Vec<(f64, f64)> {
    for k in 0..m {
        let mut piv = k;
        let mut best = a[k * m + k].0.hypot(a[k * m + k].1);
        for i in (k + 1)..m {
            let v = a[i * m + k].0.hypot(a[i * m + k].1);
            if v > best {
                best = v;
                piv = i;
            }
        }
        assert!(best > 1e-13, "singular biorthogonality Gram matrix (pivot {best:.2e})");
        if piv != k {
            for j in k..m {
                a.swap(k * m + j, piv * m + j);
            }
            b.swap(k, piv);
        }
        let diag = a[k * m + k];
        for i in (k + 1)..m {
            let f = c_div(a[i * m + k], diag);
            for j in (k + 1)..m {
                let p = c_mul(f, a[k * m + j]);
                a[i * m + j].0 -= p.0;
                a[i * m + j].1 -= p.1;
            }
            let pb = c_mul(f, b[k]);
            b[i].0 -= pb.0;
            b[i].1 -= pb.1;
        }
    }
    let mut x = vec![(0.0, 0.0); m];
    for i in (0..m).rev() {
        let mut s = b[i];
        for j in (i + 1)..m {
            let p = c_mul(a[i * m + j], x[j]);
            s.0 -= p.0;
            s.1 -= p.1;
        }
        x[i] = c_div(s, a[i * m + i]);
    }
    x
}

/// Group indices whose eigenvalues lie within `tol` of each other.
fn eigenvalue_clusters(wr: &[f64], wi: &[f64], tol: f64) -> Vec<Vec<usize>> {
    let n = wr.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| wr[a].total_cmp(&wr[b]));
    let mut pos = vec![0usize; n];
    for (p, &idx) in order.iter().enumerate() {
        pos[idx] = p;
    }
    let mut visited = vec![false; n];
    let mut clusters = Vec::new();
    for &start in &order {
        if visited[start] {
            continue;
        }
        let mut cluster = vec![start];
        visited[start] = true;
        let mut head = 0;
        while head < cluster.len() {
            let u = cluster[head];
            head += 1;
            let p0 = pos[u];
            let mut p = p0;
            while p > 0 {
                p -= 1;
                let v = order[p];
                if (wr[u] - wr[v]).abs() > tol {
                    break;
                }
                if !visited[v] && (wr[u] - wr[v]).hypot(wi[u] - wi[v]) <= tol {
                    visited[v] = true;
                    cluster.push(v);
                }
            }
            let mut p = p0 + 1;
            while p < n {
                let v = order[p];
                if (wr[v] - wr[u]).abs() > tol {
                    break;
                }
                if !visited[v] && (wr[u] - wr[v]).hypot(wi[u] - wi[v]) <= tol {
                    visited[v] = true;
                    cluster.push(v);
                }
                p += 1;
            }
        }
        clusters.push(cluster);
    }
    clusters
}

/// γ > 0: all eigenpairs of the dense real 𝓛.
/// The modes at γ > 0 and the checks that failed (empty if all passed); None after a --single-pair run.
#[allow(clippy::too_many_arguments)]
fn open_modes(
    params: &Params, liou: &Liouvillian, phi: &[Vec<f64>], gamma: f64, eig: &Eig, r0_raw: &[f64], init: &str,
    pair_dir: Option<&std::path::Path>,
) -> Option<(Vec<Mode>, Vec<String>)> {
    let dim = liou.dim();
    let reps = &liou.sector.reps;
    let (wr, wi, vl, vr) = (&eig.0[..], &eig.1[..], &eig.2[..], &eig.3[..]);
    let mut h = vec![0.0; dim];
    for (p, coef) in hamiltonian_terms(params) {
        h[liou.sector.orbit(p)] = coef;
    }
    let h_norm = h.iter().map(|x| x * x).sum::<f64>().sqrt();

    // Hilbert–Schmidt-orthonormal Pauli coordinates of ρ₀ = |−⟩⟨−|^⊗L: r̃_P = 2^{−L/2} Tr(ρ₀ P), ‖r̃‖₂ = 1
    let scale = (1usize << params.l) as f64;
    let rho0: Vec<f64> = r0_raw.iter().map(|&x| x / scale.sqrt()).collect();

    // Extract complex eigenvector j: for a pair λ_j, λ_{j+1} = conj(λ_j) (wi[j] > 0) LAPACK stores
    // re in column j and im in column j + 1 (both for VR and VL, with u_j^H A = λ_j u_j^H).
    let get_col = |v: &[f64], j: usize| -> Vec<(f64, f64)> {
        if wi[j] == 0.0 {
            v[j * dim..(j + 1) * dim].iter().map(|&x| (x, 0.0)).collect()
        } else {
            let (c, sign) = if wi[j] > 0.0 { (j, 1.0) } else { (j - 1, -1.0) };
            (0..dim).map(|i| (v[c * dim + i], sign * v[(c + 1) * dim + i])).collect()
        }
    };

    // Indices of the XX, YY, ZZ Pauli strings on every bond (for Tr[R_k Σ_i R_{i,i+1}])
    let l = params.l;
    let n_bonds = if params.periodic { l } else { l - 1 };
    let ss_r_val = n_bonds as f64 / 4.0;
    let mut bond_pauli_idx = Vec::with_capacity(3 * n_bonds);
    for j in 0..n_bonds {
        let j2 = (j + 1) % l;
        let pair = (1u32 << j) | (1u32 << j2);
        bond_pauli_idx.push(liou.sector.orbit(Pauli { x: pair, z: 0 })); // XX
        bond_pauli_idx.push(liou.sector.orbit(Pauli { x: pair, z: pair })); // YY
        bond_pauli_idx.push(liou.sector.orbit(Pauli { x: 0, z: pair })); // ZZ
    }
    let zero_tol = 1e-10_f64.min(1e-2 * gamma);

    // Biorthonormal fidelity overlaps o_k c_k = ⟨⟨ρ₀|r_k⟩⟩ ⟨⟨l_k|ρ₀⟩⟩ (Eq. (S5) of arXiv:2610.22223)
    // and spectral singlet contributions cr_k = c_k Tr(R_k Σ_i R_{i,i+1}) (with ρ(t) = ρ_ss + Σ_{k≠0} c_k R_k e^{λ_k t}).
    // Within each degenerate eigenvalue cluster C, biorthonormalize left vectors via M_{ab} = u_a^H v_b.
    let clusters = eigenvalue_clusters(&wr, &wi, 1e-8);
    let n_deg = clusters.iter().filter(|c| c.len() > 1).count();
    let mut oc = vec![(0.0, 0.0); dim];
    let mut strongest_pair = None;
    let mut strongest_weight = 0.0;
    let mut cr = vec![(0.0, 0.0); dim];
    let mut c_mode = vec![(0.0, 0.0); dim];
    let mut min_overlap = f64::INFINITY;
    for cluster in &clusters {
        let m = cluster.len();
        let rights: Vec<Vec<(f64, f64)>> = cluster.iter().map(|&j| get_col(&vr, j)).collect();
        let lefts: Vec<Vec<(f64, f64)>> = cluster.iter().map(|&j| get_col(&vl, j)).collect();
        // o_a = r̃₀^H v_a (r̃₀ real), c_hat_a = u_a^H r̃₀ (conjugate u_a)
        let o_vec: Vec<(f64, f64)> = rights
            .iter()
            .map(|r| r.iter().zip(&rho0).fold((0.0, 0.0), |(a, b), (&z, &x)| (a + x * z.0, b + x * z.1)))
            .collect();
        let c_hat: Vec<(f64, f64)> = lefts
            .iter()
            .map(|u| u.iter().zip(&rho0).fold((0.0, 0.0), |(a, b), (&z, &x)| (a + x * z.0, b - x * z.1)))
            .collect();
        let mut gram = vec![(0.0, 0.0); m * m];
        for a in 0..m {
            for b in 0..m {
                // u_a^H v_b = Σ conj(u_a) * v_b
                let g = lefts[a].iter().zip(&rights[b]).fold((0.0, 0.0), |(re, im), (&u, &v)| {
                    (re + u.0 * v.0 + u.1 * v.1, im + u.0 * v.1 - u.1 * v.0)
                });
                gram[a * m + b] = g;
            }
        }
        if m == 1 {
            min_overlap = min_overlap.min(gram[0].0.hypot(gram[0].1));
        }
        let c_vec = solve_complex(gram, c_hat, m);
        for (idx, &j) in cluster.iter().enumerate() {
            oc[j] = c_mul(o_vec[idx], c_vec[idx]);
            c_mode[j] = c_vec[idx];
            let weight = oc[j].0.hypot(oc[j].1);
            if pair_dir.is_some() && wi[j] > 0.0 && wr[j] < 0.0 && weight > strongest_weight {
                strongest_pair = Some((j, c_vec[idx]));
                strongest_weight = weight;
            }
            if wr[j].hypot(wi[j]) >= zero_tol {
                // R_j = 2^{−L/2} Σ_P v_{j,P} P (traceless), so Tr(R_j Σ R_{i,i+1}) = −(2^{L/2}/4) Σ_{bonds} (v_XX + v_YY + v_ZZ)
                let (sx, sy) = bond_pauli_idx
                    .iter()
                    .fold((0.0, 0.0), |(a, b), &bi| (a + rights[idx][bi].0, b + rights[idx][bi].1));
                let tr_r = (-0.25 * scale.sqrt() * sx, -0.25 * scale.sqrt() * sy);
                cr[j] = c_mul(c_vec[idx], tr_r);
            }
        }
    }

    if let Some(dir) = pair_dir {
        let (j, c) = strongest_pair.expect("no oscillating pair with nonzero fidelity weight");
        let weighted: Vec<_> = get_col(&vr, j).into_iter().map(|z| c_mul(c, z)).collect();
        write_single_pair(liou, gamma, (wr[j], wi[j]), &weighted, oc[j], r0_raw, dir);
        return None;
    }

    // Verification 1: Σ_k o_k c_k = Tr(ρ₀²) = 1 (pure ρ₀) and L/4 + Σ_{k≠0} c_k Tr(R_k Σ R_{i,i+1}) = Tr(ρ₀ Σ R_{i,i+1})
    // (0 for a tower state such as |−⟩^⊗L, L/2 for the z-Néel state)
    let r0_singlet = ss_r_val - 0.25 * bond_pauli_idx.iter().map(|&bi| r0_raw[bi]).sum::<f64>();
    let (sum_re, sum_im) = oc.iter().fold((0.0, 0.0), |(a, b), &z| (a + z.0, b + z.1));
    let sum_err = (sum_re - 1.0).hypot(sum_im);
    let (cr_sum_re, cr_sum_im) = cr.iter().fold((0.0, 0.0), |(a, b), &z| (a + z.0, b + z.1));
    let cr_sum_err = (ss_r_val + cr_sum_re - r0_singlet).hypot(cr_sum_im);

    // Verification 2: spectral F(t) and ⟨Σ R_{i,i+1}⟩(t) vs exact time evolution of ρ₀
    let mut prop = Propagator::new(liou, gamma, 0.5);
    let mut v_t = r0_raw.to_vec();
    let mut max_f_err: f64 = 0.0;
    let mut max_f_im: f64 = 0.0;
    let mut max_r_err: f64 = 0.0;
    let mut max_r_im: f64 = 0.0;
    for step in 1..=10 {
        prop.step(&mut v_t);
        let t = 0.5 * step as f64;
        let f_exact: f64 = r0_raw.iter().zip(&v_t).map(|(&a, &b)| a * b).sum::<f64>() / scale;
        let r_exact: f64 = ss_r_val - 0.25 * bond_pauli_idx.iter().map(|&bi| v_t[bi]).sum::<f64>();
        let ((f_re, f_im), (r_re, r_im)) = (0..dim).fold(((0.0, 0.0), (ss_r_val, 0.0)), |((fa, fb), (ra, rb)), j| {
            let e_re = (wr[j] * t).exp() * (wi[j] * t).cos();
            let e_im = (wr[j] * t).exp() * (wi[j] * t).sin();
            let tf = c_mul(oc[j], (e_re, e_im));
            let tr = c_mul(cr[j], (e_re, e_im));
            ((fa + tf.0, fb + tf.1), (ra + tr.0, rb + tr.1))
        });
        max_f_err = max_f_err.max((f_re - f_exact).abs());
        max_f_im = max_f_im.max(f_im.abs());
        max_r_err = max_r_err.max((r_re - r_exact).abs());
        max_r_im = max_r_im.max(r_im.abs());
    }
    println!(
        "L = {}: overlap check (init {init}): {n_deg} degenerate cluster(s), min |u^H v| = {min_overlap:.3e}, \
         |Σ o_k c_k − 1| = {sum_err:.2e}, max |F_spec − F_exact| (t ≤ 5) = {max_f_err:.2e} (max |Im F| = {max_f_im:.2e})",
        params.l
    );
    println!(
        "L = {}: singlet check (init {init}, Tr(ρ₀ ΣR) = {r0_singlet:.6}): \
         |L/4 + Σ c_k Tr(R_k Σ R) − Tr(ρ₀ ΣR)| = {cr_sum_err:.2e}, \
         max |R_spec − R_exact| (t ≤ 5) = {max_r_err:.2e} (max |Im R| = {max_r_im:.2e})",
        params.l
    );
    let mut failed = Vec::new();
    if sum_err >= 1e-6 {
        failed.push(format!("Σ o_k c_k = ({sum_re}, {sum_im}) != 1"));
    }
    if max_f_err >= 1e-6 {
        failed.push(format!("spectral F(t) differs from exact evolution by {max_f_err:.2e}"));
    }
    if cr_sum_err >= 1e-6 {
        failed.push(format!(
            "L/4 + Σ c_k Tr(R_k Σ R) = ({}, {cr_sum_im}) != Tr(ρ₀ ΣR) = {r0_singlet}",
            ss_r_val + cr_sum_re
        ));
    }
    if max_r_err >= 1e-6 {
        failed.push(format!("spectral ⟨Σ R⟩(t) differs from exact evolution by {max_r_err:.2e}"));
    }

    // Pauli weight and dissipator diagonal (per unit of γ) of every string; the Rayleigh check needs a diagonal dissipator
    let weight: Vec<usize> = reps.iter().map(|p| (p.x | p.z).count_ones() as usize).collect();
    let diss: Vec<f64> = reps.iter().map(|p| liou.channel.diag(p.x, p.z)).collect();
    let diagonal = liou.channel.feed() == 0.0;

    let mkl_threads = unsafe { MKL_Get_Max_Threads() };
    unsafe { MKL_Set_Num_Threads(1) };
    let modes_dev: Vec<(Mode, f64)> = (0..dim)
        .into_par_iter()
        .map(|j| {
            let (right, left) = (get_col(&vr, j), get_col(&vl, j));
            // X_k = m Re(c_k v) in the orthonormal coordinates r̃ = 2^{−L/2} Tr(X P); r_P = 2^{L/2} r̃_P
            let m = if wi[j] == 0.0 { 1.0 } else { 2.0 };
            let c = c_mode[j];
            let mut pw = vec![0.0; l + 1];
            let (mut norm2, mut ray) = (0.0, 0.0);
            for (i, &v) in right.iter().enumerate() {
                let x = m * (c.0 * v.0 - c.1 * v.1);
                pw[weight[i]] += scale * x * x;
                let a2 = v.0 * v.0 + v.1 * v.1;
                norm2 += a2;
                ray += diss[i] * a2;
            }
            let dev = if diagonal { (wr[j] - gamma * ray / norm2).abs() / (1.0 + wr[j].hypot(wi[j])) } else { 0.0 };
            let is_zero = wr[j].hypot(wi[j]) < zero_tol;
            let (tower, mixed, bulk, sum_r_min) =
                weights_and_singlet(&right, reps, phi, &bond_pauli_idx, n_bonds, wi[j] == 0.0, is_zero);
            let (re, im) = left.iter().zip(&h).fold((0.0, 0.0), |(a, b), (u, x)| (a + x * u.0, b + x * u.1));
            let u_norm = left.iter().map(|u| u.0 * u.0 + u.1 * u.1).sum::<f64>().sqrt();
            (Mode {
                re: wr[j],
                im: wi[j],
                tower,
                mixed,
                bulk,
                energy: re.hypot(im) / (h_norm * u_norm),
                oc_re: oc[j].0,
                oc_im: oc[j].1,
                oc_abs: oc[j].0.hypot(oc[j].1),
                sum_r_min,
                cr_re: cr[j].0,
                cr_im: cr[j].1,
                pw,
            }, dev)
        })
        .collect();
    unsafe { MKL_Set_Num_Threads(mkl_threads) };
    let max_dev = modes_dev.iter().map(|x| x.1).fold(0.0, f64::max);
    let modes: Vec<Mode> = modes_dev.into_iter().map(|x| x.0).collect();
    if diagonal {
        println!("L = {l}: Pauli-weight check: max |Re λ − γ Σ_P d_P |v_P|²| / (1 + |λ|) = {max_dev:.2e}");
        if max_dev >= 1e-8 {
            failed.push(format!("Re λ differs from γ Σ_P d_P |v_P|² by {max_dev:.2e} (relative to 1 + |λ|)"));
        }
    }
    let sr_min = modes.iter().map(|m| m.sum_r_min).filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min);
    let sr_max = modes.iter().map(|m| m.sum_r_min).filter(|x| x.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    if sr_min.is_finite() {
        println!("L = {l}: min_θ Tr[(ρ_ss + α_max H_k(θ)) Σ R_{{i,i+1}}] range: [{sr_min:.6}, {sr_max:.6}] (ρ_ss = {:.4})", n_bonds as f64 / 4.0);
        if !(sr_min >= -1e-9 && sr_max <= n_bonds as f64 / 4.0 + 1e-9) {
            failed.push(format!("sum_r_min out of physical bounds [0, L/4]: [{sr_min}, {sr_max}]"));
        }
    }
    Some((modes, failed))
}

/// Smallest eigenvalue of H(θ) = (e^{iθ} M + e^{-iθ} M†)/2 for row-major n × n matrix M.
fn min_eig_hermitian_rot(m: &[(f64, f64)], n: usize, theta: f64, buf: &mut [C64], w: &mut [f64]) -> f64 {
    let (ct, st) = (theta.cos(), theta.sin());
    for s in 0..n {
        for t in 0..=s {
            let a = m[t * n + s]; // M[t, s]
            let b = m[s * n + t]; // M[s, t] -> M†[t, s] = conj(b) = (b.0, -b.1)
            // e^{iθ} a = (ct a.0 - st a.1) + i (st a.0 + ct a.1)
            // e^{-iθ} conj(b) = (ct b.0 - st b.1) + i (-st b.0 - ct b.1)
            buf[s * n + t] = C64 {
                re: 0.5 * (ct * (a.0 + b.0) - st * (a.1 + b.1)),
                im: 0.5 * (st * (a.0 - b.0) + ct * (a.1 - b.1)),
            };
        }
    }
    let info = unsafe {
        LAPACKE_zheevd(COL_MAJOR, b'N', b'U', n as LapackInt, buf.as_mut_ptr(), n as LapackInt, w.as_mut_ptr())
    };
    assert_eq!(info, 0, "zheevd failed in min_eig_hermitian_rot");
    w[0]
}

fn pauli_matrix(r: &[(f64, f64)], reps: &[Pauli], n: usize) -> Vec<(f64, f64)> {
    let mut m = vec![(0.0, 0.0); n * n]; // row-major, m[t * n + s] = ⟨t|R|s⟩
    for (&(a, b), p) in r.iter().zip(reps) {
        if a == 0.0 && b == 0.0 {
            continue;
        }
        for s in 0..n as u32 {
            let (t, k) = p.apply(s);
            let (c, d) = I_POW[k as usize];
            let e = &mut m[t as usize * n + s as usize];
            e.0 += a * c - b * d;
            e.1 += a * d + b * c;
        }
    }
    m
}

/// Prepare ρ = I/d + s(cR + h.c.) and evolve its real Pauli coordinates with the original generator.
fn write_single_pair(
    liou: &Liouvillian, gamma: f64, (re, im): (f64, f64), weighted: &[(f64, f64)],
    oc: (f64, f64), probe: &[f64], dir: &std::path::Path,
) {
    let l = liou.sector.l;
    let n = 1usize << l;
    let d = n as f64;
    let reps = &liou.sector.reps;
    assert_eq!(reps.len(), n * n, "single-pair preparation requires the full Pauli basis");
    let id = liou.sector.orbit(Pauli::IDENTITY);
    // ED uses P/√d. The propagator takes v_P = Tr(ρ P), and ρ = Σ v_P P/d.
    let mut state: Vec<_> = weighted.iter().map(|z| 2.0 * d.sqrt() * z.0).collect();
    assert!(state[id].abs() < 1e-10, "decaying pair has nonzero trace");
    let mut buf = vec![C64::default(); n * n];
    let mut w = vec![0.0; n];
    let mut min_eig = |v: &[f64]| {
        let coeffs: Vec<_> = v.iter().map(|&x| (x / d, 0.0)).collect();
        min_eig_hermitian_rot(&pauli_matrix(&coeffs, reps, n), n, 0.0, &mut buf, &mut w)
    };
    let h_min = min_eig(&state);
    assert!(h_min < 0.0);
    let s = 0.5 * (-1.0 / (d * h_min)).min(1.0);
    for x in &mut state {
        *x *= s;
    }
    state[id] += 1.0;

    fs::create_dir_all(dir).unwrap();
    let mut initial = BufWriter::new(File::create(dir.join("state.csv")).unwrap());
    writeln!(initial, "x_mask,z_mask,trace_rho_P").unwrap();
    for (p, x) in reps.iter().zip(&state) {
        writeln!(initial, "{},{},{x:.17e}", p.x, p.z).unwrap();
    }
    initial.flush().unwrap();

    let steps_per_period = 64;
    let dt = std::f64::consts::TAU / (im * steps_per_period as f64);
    let mut prop = Propagator::new(liou, gamma, dt);
    let mut out = BufWriter::new(File::create(dir.join("fidelity.csv")).unwrap());
    writeln!(out, "L,gamma,re,im,oc_re,oc_im,s,periods,t,fidelity,fidelity_pair,trace,min_eig").unwrap();
    for step in 0..=2 * steps_per_period {
        let t = step as f64 * dt;
        let periods = step as f64 / steps_per_period as f64;
        let f = probe.iter().zip(&state).map(|(p, x)| p * x).sum::<f64>() / d;
        let (sin, cos) = (im * t).sin_cos();
        let expected = 1.0 / d + 2.0 * s * (re * t).exp() * (oc.0 * cos - oc.1 * sin);
        let trace = state[id];
        let smallest = min_eig(&state);
        assert!((trace - 1.0).abs() < 1e-10 && smallest >= -1e-12 && (f - expected).abs() < 1e-10,
            "single-pair check failed at t={t}: trace={trace}, min eig={smallest}, F={f}, predicted={expected}");
        writeln!(out, "{l},{gamma},{re:.16e},{im:.16e},{:.16e},{:.16e},{s:.16e},{periods},{t:.16e},{f:.16e},{expected:.16e},{trace:.16e},{smallest:.16e}", oc.0, oc.1).unwrap();
        if step < 2 * steps_per_period {
            prop.step(&mut state);
        }
    }
    out.flush().unwrap();
    println!("single pair L={l}, gamma={gamma}, rate={}, s={s:.6}, wrote {}", -re, dir.display());
}

/// (tower, mixed, bulk) weights of R = Σ_P r_P P, plus min_θ Tr[(ρ_ss + α_max(θ) Re(e^{iθ} R)) Σ_i R_{i,i+1}].
fn weights_and_singlet(
    r: &[(f64, f64)],
    reps: &[Pauli],
    phi: &[Vec<f64>],
    bond_pauli_idx: &[usize],
    n_bonds: usize,
    is_real: bool,
    is_zero: bool,
) -> (f64, f64, f64, f64) {
    let n = phi[0].len();
    let m = pauli_matrix(r, reps, n);
    let abs2 = |z: (f64, f64)| z.0 * z.0 + z.1 * z.1;
    let total: f64 = m.iter().map(|&z| abs2(z)).sum();
    // B = Φ R (rows Φ_a), C = R Φ^T, A = Φ R Φ^T
    let mut b_norm = 0.0;
    let mut a_mat = vec![(0.0, 0.0); phi.len() * phi.len()];
    for (ia, fa) in phi.iter().enumerate() {
        let row: Vec<(f64, f64)> = (0..n)
            .map(|s| (0..n).fold((0.0, 0.0), |acc, t| (acc.0 + fa[t] * m[t * n + s].0, acc.1 + fa[t] * m[t * n + s].1)))
            .collect();
        b_norm += row.iter().map(|&z| abs2(z)).sum::<f64>();
        for (ib, fb) in phi.iter().enumerate() {
            a_mat[ia * phi.len() + ib] = row.iter().zip(fb).fold((0.0, 0.0), |acc, (z, x)| (acc.0 + x * z.0, acc.1 + x * z.1));
        }
    }
    let mut c_norm = 0.0;
    for fb in phi {
        for t in 0..n {
            let z = (0..n).fold((0.0, 0.0), |acc, s| (acc.0 + m[t * n + s].0 * fb[s], acc.1 + m[t * n + s].1 * fb[s]));
            c_norm += abs2(z);
        }
    }
    let a_norm: f64 = a_mat.iter().map(|&z| abs2(z)).sum();
    let mixed = (b_norm - a_norm) + (c_norm - a_norm);
    let bulk = total - b_norm - c_norm + a_norm;

    // Maximal physical state ρ(θ) = ρ_ss + α_max(θ) H_k(θ) ≽ 0, minimized over θ:
    // Tr[ρ(θ) Σ R_{i,i+1}] = n_bonds/4 + Re(e^{iθ} z) / (2^L |λ_min(H_k(θ))|),
    // where z = Tr(R_k Σ R_{i,i+1}) = −(2^L / 4) Σ_{bonds} (r_XX + r_YY + r_ZZ) for traceless R_k.
    let ss_val = n_bonds as f64 / 4.0;
    let sum_r_min = if is_zero {
        ss_val
    } else if n > 64 {
        f64::NAN
    } else {
        let (sx, sy) = bond_pauli_idx.iter().fold((0.0, 0.0), |(a, b), &idx| (a + r[idx].0, b + r[idx].1));
        let z = (-0.25 * n as f64 * sx, -0.25 * n as f64 * sy);
        if z.0.hypot(z.1) < 1e-13 {
            ss_val
        } else {
            let mut buf = vec![C64::default(); n * n];
            let mut w = vec![0.0; n];
            let eval = |theta: f64, buf: &mut [C64], w: &mut [f64]| -> f64 {
                let num = theta.cos() * z.0 - theta.sin() * z.1;
                if num >= 0.0 {
                    return ss_val;
                }
                let lmin = min_eig_hermitian_rot(&m, n, theta, buf, w);
                if lmin >= -1e-15 {
                    ss_val
                } else {
                    ss_val + num / (n as f64 * (-lmin))
                }
            };
            if is_real {
                let theta = if z.0 < 0.0 { 0.0 } else { std::f64::consts::PI };
                eval(theta, &mut buf, &mut w)
            } else {
                // Half-circle where Re(e^{iθ} z) < 0, centred at θ₀ = atan2(z.im, −z.re)
                let theta0 = z.1.atan2(-z.0);
                let n_grid = 31usize;
                let half = 0.48 * std::f64::consts::PI;
                let step = 2.0 * half / (n_grid - 1) as f64;
                let mut best_i = 0usize;
                let mut best_val = ss_val;
                for i in 0..n_grid {
                    let th = theta0 - half + i as f64 * step;
                    let v = eval(th, &mut buf, &mut w);
                    if v < best_val {
                        best_val = v;
                        best_i = i;
                    }
                }
                // Golden-section refinement around the best grid point
                let mut a_th = theta0 - half + (best_i.saturating_sub(1)) as f64 * step;
                let mut b_th = theta0 - half + (best_i + 1).min(n_grid - 1) as f64 * step;
                let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
                let mut c_th = b_th - gr * (b_th - a_th);
                let mut d_th = a_th + gr * (b_th - a_th);
                let mut fc = eval(c_th, &mut buf, &mut w);
                let mut fd = eval(d_th, &mut buf, &mut w);
                best_val = best_val.min(fc).min(fd);
                for _ in 0..12 {
                    if fc < fd {
                        b_th = d_th;
                        d_th = c_th;
                        fd = fc;
                        c_th = b_th - gr * (b_th - a_th);
                        fc = eval(c_th, &mut buf, &mut w);
                        best_val = best_val.min(fc);
                    } else {
                        a_th = c_th;
                        c_th = d_th;
                        fc = fd;
                        d_th = a_th + gr * (b_th - a_th);
                        fd = eval(d_th, &mut buf, &mut w);
                        best_val = best_val.min(fd);
                    }
                }
                best_val
            }
        }
    };

    ((a_norm / total).sqrt(), (mixed.max(0.0) / total).sqrt(), (bulk.max(0.0) / total).sqrt(), sum_r_min)
}

/// (Re λ, Im λ, left vectors, right vectors) of `dgeev` (LAPACK storage of complex pairs).
type Eig = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// All eigenvalues of a real column-major matrix, and the left and right eigenvectors if `vectors`.
fn dgeev(mut a: Vec<f64>, n: usize, vectors: bool) -> Eig {
    let (mut wr, mut wi) = (vec![0.0; n], vec![0.0; n]);
    let size = if vectors { n * n } else { 1 };
    let (mut vl, mut vr) = (vec![0.0; size], vec![0.0; size]);
    let job = if vectors { b'V' } else { b'N' };
    let ld = if vectors { n } else { 1 } as LapackInt;
    let info = unsafe {
        LAPACKE_dgeev(
            COL_MAJOR,
            job,
            job,
            n as LapackInt,
            a.as_mut_ptr(),
            n as LapackInt,
            wr.as_mut_ptr(),
            wi.as_mut_ptr(),
            vl.as_mut_ptr(),
            ld,
            vr.as_mut_ptr(),
            ld,
        )
    };
    assert_eq!(info, 0, "dgeev failed");
    (wr, wi, vl, vr)
}

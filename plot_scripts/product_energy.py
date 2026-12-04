"""Energy Tr(ρH) of product states such as |−−−+++−−−−−−⟩ (one character per site: +, −, 0, 1 or d).

+ and − are |±⟩ (along ±x), 0 and 1 are |↑⟩ and |↓⟩ (the code's bit convention), so the x-Néel is +-+-…, the z-Néel
0101…
d = |−⟩ after one depolarizing jump: σˣ, σʸ or σᶻ with weight 1/3 each, ρ_j = (1/3) Σ_α σ^α|−⟩⟨−|σ^α, Bloch vector
(1/3) x̂ (σˣ leaves |−⟩, σʸ and σᶻ turn it into |+⟩). The jumps of different d sites are independent, so ρ stays a
product state.

Reads H as Pauli strings (`hamiltonian --L <L>`, random c of seed 1, periodic ring; default data/hamiltonian_L<L>.csv).
Two independent evaluations: state vectors (2^L amplitudes, every Pauli string applied, bit j = 0 for ↑; each d site
gets σˣ, σʸ, σᶻ applied to the amplitudes and the 3^k pure states are averaged) and the product formula
Π_j ⟨σ^{α_j}⟩ with the Bloch vectors ±x̂, ±ẑ, x̂/3. Also prints the spread over the L translations of each pattern (the
random c make the energy depend on where the kicked sites sit).

    python plot_scripts/product_energy.py [--L 12] [--ham file] PATTERN ...
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BLOCH = {"+": (1, 0, 0), "-": (-1, 0, 0), "0": (0, 0, 1), "1": (0, 0, -1), "d": (1 / 3, 0, 0)}
SPINOR = {"+": (1, 1), "-": (1, -1), "0": (1, 0), "1": (0, 1)}  # amplitudes of ↑, ↓ (normalized below)
PAULI = {"X": (1, 0), "Y": (1, 1), "Z": (0, 1)}  # (x, z) bits of one site


def popcount(a):
    a = a.copy()
    n = np.zeros_like(a)
    while a.any():
        n += a & 1
        a >>= 1
    return n


def state_vector(pattern):
    """Pure product state: amplitude of basis state b = Π_j SPINOR[c_j][bit j]."""
    l = len(pattern)
    b = np.arange(2**l)
    psi = np.ones(2**l, dtype=complex)
    for j, c in enumerate(pattern):
        up, down = np.array(SPINOR[c]) / np.hypot(*SPINOR[c])
        psi *= np.where((b >> j) & 1, down, up)
    return psi


def apply_pauli(psi, x, z):
    """P ψ for P = i^{|x&z|} X^x Z^z: (Pψ)(b ^ x) = i^{|x&z|} (−1)^{|b&z|} ψ(b)."""
    b = np.arange(len(psi))
    out = np.empty_like(psi)
    out[b ^ x] = 1j ** bin(x & z).count("1") * (-1.0) ** popcount(b & z) * psi
    return out


def energy_vector(terms, pattern):
    """Σ coef ⟨ψ|P|ψ⟩, averaged over σˣ, σʸ, σᶻ applied to |−⟩ on every d site (3^k pure states)."""
    psi0 = state_vector(pattern.replace("d", "-"))
    sites = [j for j, c in enumerate(pattern) if c == "d"]
    e = []
    for axes in itertools.product("XYZ", repeat=len(sites)):
        psi = psi0
        for j, a in zip(sites, axes):
            psi = apply_pauli(psi, PAULI[a][0] << j, PAULI[a][1] << j)
        e.append(sum(coef * np.vdot(psi, apply_pauli(psi, x, z)).real for x, z, coef in terms))
    return np.mean(e)


def energy_product(strings, coefs, pattern):
    """Σ coef Π_j ⟨σ^{α_j}⟩ over the non-identity factors of every string."""
    axis = {"X": 0, "Y": 1, "Z": 2}
    return sum(coef * np.prod([BLOCH[c][axis[a]] for c, a in zip(pattern, s) if a != "I"])
               for s, coef in zip(strings, coefs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--ham", type=Path)
    args = ap.parse_args()
    ham = pd.read_csv(args.ham or REPO / "data" / f"hamiltonian_L{args.L}.csv")
    terms = []
    for s, coef in zip(ham.string, ham.coef):
        x = sum(1 << j for j, a in enumerate(s) if a in "XY")
        z = sum(1 << j for j, a in enumerate(s) if a in "ZY")
        terms.append((x, z, coef))
    for p in args.patterns:
        assert len(p) == args.L and set(p) <= set(BLOCH), f"pattern of {args.L} characters +, -, 0, 1 or d: {p}"
        e_vec = energy_vector(terms, p)
        e_prod = energy_product(ham.string, ham.coef, p)
        shifts = [energy_product(ham.string, ham.coef, p[k:] + p[:k]) for k in range(args.L)]
        print(f"|{p}>: E = {e_vec:+.6f} (state vector), {e_prod:+.6f} (product formula), "
              f"over the {args.L} translations {min(shifts):+.4f} ... {max(shifts):+.4f}, mean {np.mean(shifts):+.4f}")


if __name__ == "__main__":
    main()

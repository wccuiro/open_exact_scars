# Single depolarizing kick on the open chain, MPS (TEBD) with the Floquet circuit's 4-site gates
# (rust/examples/floquet_open.rs `gates`; src/floquet.rs, open chain: blocks k = 0 … L − 4, γ = 0, the field folded in).
#
# Start: every spin along −(cos φ, sin φ, 0), φ = 2π m / phases; Pauli kick on `site` (0-based, default L/2) at age 0,
# then the noiseless cycles. Depolarizing kick = X, Y, Z with weight 1/3 each. At a phase where X (spin along ±x) or Y
# (±y) acts as a phase, the other one gives the Z state (σʸ ∝ σᶻ on |±x⟩, σˣ ∝ σᶻ on |±y⟩): one run (Z, weight 2/3)
# plus the unkicked state (weight 1/3: R = 0, m on the clean orbit). Otherwise three runs. All runs of one phase advance
# together; the run stops when the depolarizing average of ⟨R⟩ on an end bond, (0, 1) or (L − 2, L − 1), exceeds
# --border, or at --tmax.
#
# Gates: each 4-site gate contracted with its 4 tensors, then split by three SVDs (cutoff = relative discarded weight
# per SVD, maxdim = χ_max), the center tensor renormalized. A layer's blocks are disjoint, so a layer is applied left to
# right or right to left, whichever starts at the orthogonality center. After every cycle one sweep measures ⟨σˣ_j⟩,
# ⟨σʸ_j⟩, ⟨R_{j,j+1}⟩ = ⟨singlet projector⟩ and the entanglement entropy S of every bond (center moved by exact SVDs).
#
# Output in --out:
#   profile_L<L>_m<m>_chi<χ>.csv  L,dt,phase_index,phase,axis,chi_max,cycle,t,site,mx,my,R,S,bond_dim
#       (R, S, bond_dim of the bond site|site+1; NaN / 0 on the last site)
#   summary_L<L>_m<m>_chi<χ>.csv  L,dt,phase_index,phase,axis,chi_max,cycle,t,max_bond,trunc_cycle,trunc_total,
#       S_max,R_end_avg,seconds   (trunc = summed discarded weight of the SVDs; R_end_avg = averaged ⟨R⟩ on the end bonds)
#
# julia --project=. single_kick_mps.jl --gates ../data/single_kick_mps/gates_L48_dt0.1.csv --phase-index 0
#       [--phases 8] [--chi 256] [--cutoff 1e-10] [--tmax 8] [--border 0.02] [--site L/2] [--axes auto | X,Y,Z,I]
#       [--blas-threads 2] [--max-hours 24] [--out ../data/single_kick_mps] [--precision 64 | 32] [--gpu 0 | 1]
#
# --precision 32: every tensor in ComplexF32 (state, gates, observables; the gates are read in double precision and
# rounded). --gpu 1: tensors on the GPU (CUDA.jl, NDTensors CUDA extension; SVD by cuSOLVER); needs the environment
# julia/gpu (julia --project=gpu …: this project plus CUDA). The output columns are the same: write such runs to their
# own --out directory. Defaults (64, 0) are the double-precision CPU path, unchanged.
const USE_GPU = let i = findfirst(==("--gpu"), ARGS)
    i !== nothing && i < length(ARGS) && ARGS[i+1] == "1"
end
if USE_GPU
    using CUDA
end
using ITensors, ITensorMPS, LinearAlgebra, Printf
using ITensors: NDTensors

function parse_args(argv)
    opts = Dict{String,String}()
    i = 1
    while i <= length(argv)
        startswith(argv[i], "--") || error("unexpected argument $(argv[i])")
        haskey(opts, argv[i][3:end]) && error("repeated option $(argv[i])")
        opts[argv[i][3:end]] = argv[i+1]
        i += 2
    end
    known = ["gates", "phase-index", "phases", "chi", "cutoff", "tmax", "border", "site", "axes", "blas-threads",
             "max-hours", "out", "precision", "gpu"]
    for k in keys(opts)
        k in known || error("unknown option --$k")
    end
    return opts
end

"""Gates of one step from the CSV of `floquet_open gates`: (L, dt, layers), a layer = [(n, W)] with n the 1-based
first site and W the 16 × 16 unitary (row = output; local bit q = site n + q, 0 = ↑). Layers in the order of
application; within a layer the blocks are disjoint and ascending."""
function read_gates(path)
    lines = readlines(path)
    header = split(lines[1], ',')
    col = Dict(h => i for (i, h) in enumerate(header))
    L, dt = 0, 0.0
    ks = Int[]
    mats = Matrix{ComplexF64}[]
    for line in lines[2:end]
        f = split(line, ',')
        L = parse(Int, f[col["L"]])
        dt = parse(Float64, f[col["dt"]])
        g = parse(Int, f[col["gate"]]) + 1
        if g > length(ks)
            push!(ks, parse(Int, f[col["k"]]))
            push!(mats, zeros(ComplexF64, 16, 16))
        end
        row, c = parse(Int, f[col["row"]]) + 1, parse(Int, f[col["col"]]) + 1
        mats[g][row, c] = complex(parse(Float64, f[col["re"]]), parse(Float64, f[col["im"]]))
    end
    layers = Vector{Vector{Tuple{Int,Matrix{ComplexF64}}}}()
    for (g, k) in enumerate(ks)
        if g == 1 || k < ks[g-1]
            push!(layers, Tuple{Int,Matrix{ComplexF64}}[])
        end
        push!(layers[end], (k + 1, mats[g]))
    end
    return L, dt, layers
end

gate_tensor(W, s, n) =
    ITensor(reshape(W, 2, 2, 2, 2, 2, 2, 2, 2), s[n]', s[n+1]', s[n+2]', s[n+3]', s[n], s[n+1], s[n+2], s[n+3])

"""Dense CPU copy of the ITensor t with element type elt."""
with_eltype(elt, t::ITensor) = ITensor(elt.(array(t, inds(t)...)), inds(t)...)

"""Scalar of a 0-index ITensor, also on the GPU (copied to the CPU first: no scalar indexing of device arrays)."""
scalar_value(t::ITensor) = scalar(NDTensors.cpu(t))

"""Product MPS of the single-site vectors v[n] (index 1 = ↑), orthogonality center at 1."""
function product_mps(s, v)
    L = length(s)
    links = [Index(1, "Link,l=$n") for n in 1:L-1]
    psi = MPS(L)
    for n in 1:L
        ind = n == 1 ? (s[n], links[1]) : n == L ? (links[L-1], s[n]) : (links[n-1], s[n], links[n])
        T = ITensor(ComplexF64, ind...)
        for b in 1:2
            if n == 1
                T[s[n]=>b, links[1]=>1] = v[n][b]
            elseif n == L
                T[links[L-1]=>1, s[n]=>b] = v[n][b]
            else
                T[links[n-1]=>1, s[n]=>b, links[n]=>1] = v[n][b]
            end
        end
        psi[n] = T
    end
    ITensorMPS.set_ortho_lims!(psi, 1:1)
    return psi
end

"""Applies the 4-site gate G on sites n … n+3 and splits it back (left to right if `rightward`: the center ends at
n + 3; else at n). Returns the summed discarded weight of the three SVDs."""
function apply_gate!(psi, s, G, n, rightward; cutoff, maxdim)
    L = length(psi)
    orthogonalize!(psi, rightward ? n : n + 3)
    phi = noprime(G * (psi[n] * psi[n+1] * psi[n+2] * psi[n+3]))
    err = 0.0
    if rightward
        left = n > 1 ? linkind(psi, n - 1) : nothing
        for m in n:n+2
            linds = left === nothing ? (s[m],) : (left, s[m])
            U, S, V, spec = svd(phi, linds...; cutoff, maxdim, lefttags = "Link,l=$m", righttags = "Link,l=$m")
            err += truncerror(spec)
            psi[m] = U
            left = commonind(U, S)
            phi = S * V
        end
        psi[n+3] = phi / norm(phi)
        ITensorMPS.set_ortho_lims!(psi, (n+3):(n+3))
    else
        right = n + 3 < L ? linkind(psi, n + 3) : nothing
        for m in n+3:-1:n+1
            rinds = right === nothing ? (s[m],) : (s[m], right)
            U, S, V, spec = svd(phi, uniqueinds(phi, rinds)...; cutoff, maxdim,
                                lefttags = "Link,l=$(m-1)", righttags = "Link,l=$(m-1)")
            err += truncerror(spec)
            psi[m] = V
            right = commonind(S, V)
            phi = U * S
        end
        psi[n] = phi / norm(phi)
        ITensorMPS.set_ortho_lims!(psi, n:n)
    end
    return err
end

function entropy_of(Sv)
    Sv = NDTensors.cpu(Sv)
    u = inds(Sv)[1]
    p = [abs2(Sv[i, i]) for i in 1:dim(u)]
    p ./= sum(p)
    return -sum(x -> x > 0 ? x * log(x) : 0.0, p)
end

"""One sweep from the end nearest the center: ⟨σˣ_j⟩, ⟨σʸ_j⟩, ⟨R_{j,j+1}⟩ and S of bond j (exact SVD moves).
Xops[j], Yops[j]: σˣ, σʸ on site j (same element type and device as the state)."""
function measure!(psi, s, Rops, Xops, Yops)
    L = length(psi)
    rightward = ITensorMPS.orthocenter(psi) <= L ÷ 2
    orthogonalize!(psi, rightward ? 1 : L)
    mx, my, R, S = zeros(L), zeros(L), fill(NaN, L), fill(NaN, L)
    expect1(T, j, O) = real(scalar_value(dag(prime(T, s[j])) * O * T))
    for j in (rightward ? (1:L) : (L:-1:1))
        T = psi[j]
        nrm = real(scalar_value(dag(T) * T))
        mx[j] = expect1(T, j, Xops[j]) / nrm
        my[j] = expect1(T, j, Yops[j]) / nrm
        if rightward && j < L
            T2 = T * psi[j+1]
            R[j] = real(scalar_value(dag(prime(T2, s[j], s[j+1])) * Rops[j] * T2)) / nrm
            linds = j == 1 ? (s[j],) : (commonind(psi[j-1], T), s[j])
            U, Sv, V = svd(T, linds...; lefttags = "Link,l=$j", righttags = "Link,l=$j")
            S[j] = entropy_of(Sv)
            psi[j] = U
            psi[j+1] = Sv * V * psi[j+1]
            ITensorMPS.set_ortho_lims!(psi, (j+1):(j+1))
        elseif !rightward && j > 1
            T2 = psi[j-1] * T
            R[j-1] = real(scalar_value(dag(prime(T2, s[j-1], s[j])) * Rops[j-1] * T2)) / nrm
            rinds = j == L ? (s[j],) : (s[j], commonind(T, psi[j+1]))
            U, Sv, V = svd(T, uniqueinds(T, rinds)...; lefttags = "Link,l=$(j-1)", righttags = "Link,l=$(j-1)")
            S[j-1] = entropy_of(Sv)
            psi[j] = V
            psi[j-1] = psi[j-1] * U * Sv
            ITensorMPS.set_ortho_lims!(psi, (j-1):(j-1))
        end
    end
    return mx, my, R, S
end

function main(argv)
    opts = parse_args(argv)
    L, dt, layers = read_gates(opts["gates"])
    nphases = parse(Int, get(opts, "phases", "8"))
    m = parse(Int, opts["phase-index"])
    phase = 2π * m / nphases
    chi = parse(Int, get(opts, "chi", "256"))
    cutoff = parse(Float64, get(opts, "cutoff", "1e-10"))
    tmax = parse(Float64, get(opts, "tmax", "8"))
    border = parse(Float64, get(opts, "border", "0.02"))
    site = parse(Int, get(opts, "site", string(L ÷ 2)))
    max_seconds = 3600 * parse(Float64, get(opts, "max-hours", "24"))
    outdir = get(opts, "out", joinpath(@__DIR__, "..", "data", "single_kick_mps"))
    BLAS.set_num_threads(parse(Int, get(opts, "blas-threads", "2")))
    precision = get(opts, "precision", "64")
    elt = Dict("64" => ComplexF64, "32" => ComplexF32)[precision]
    get(opts, "gpu", "0") in ("0", "1") || error("--gpu must be 0 or 1")
    gpu = USE_GPU
    gpu && CUDA.allowscalar(false)
    # element type and device of every tensor; the default path (64, CPU) keeps the tensors as built
    put(t) = elt == ComplexF64 && !gpu ? t : (gpu ? NDTensors.cu(with_eltype(elt, t)) : with_eltype(elt, t))
    mkpath(outdir)

    # distinct runs and their weights in the depolarizing average (the rest: unkicked, R = 0)
    trivial_x, trivial_y = abs(sin(phase)) < 1e-9, abs(cos(phase)) < 1e-9
    axes_opt = get(opts, "axes", "auto")
    runs = if axes_opt != "auto"
        [(a, 1 / 3) for a in split(axes_opt, ',')]
    elseif trivial_x || trivial_y
        [("Z", 2 / 3)]
    else
        [("X", 1 / 3), ("Y", 1 / 3), ("Z", 1 / 3)]
    end

    s = siteinds("S=1/2", L)
    theta = atan(-sin(phase), -cos(phase))
    v = [ComplexF64[1 / sqrt(2), cis(theta) / sqrt(2)] for _ in 1:L]
    singlet = ComplexF64[0, -1, 1, 0] / sqrt(2)   # index b1 + 2 b2 (+1), b = 0 ↑: (|↑↓⟩ − |↓↑⟩)/√2
    Rmat = singlet * singlet'
    Rops = [put(ITensor(reshape(Rmat, 2, 2, 2, 2), s[j]', s[j+1]', s[j], s[j+1])) for j in 1:L-1]
    Xops = [elt == ComplexF64 && !gpu ? op("X", s[j]) : put(op("X", s[j])) for j in 1:L]
    Yops = [elt == ComplexF64 && !gpu ? op("Y", s[j]) : put(op("Y", s[j])) for j in 1:L]
    Gs = [[(n, put(gate_tensor(W, s, n))) for (n, W) in layer] for layer in layers]
    psis = map(runs) do (axis, _)
        psi = product_mps(s, v)
        if axis != "I"
            psi[site+1] = noprime(op(axis, s[site+1]) * psi[site+1])
        end
        for j in 1:L
            psi[j] = put(psi[j])
        end
        ITensorMPS.set_ortho_lims!(psi, 1:1)   # still a product of unit vectors
        psi
    end

    tag = "L$(L)_m$(m)_chi$(chi)"
    prof = open(joinpath(outdir, "profile_$tag.csv"), "w")
    summ = open(joinpath(outdir, "summary_$tag.csv"), "w")
    println(prof, "L,dt,phase_index,phase,axis,chi_max,cycle,t,site,mx,my,R,S,bond_dim")
    println(summ, "L,dt,phase_index,phase,axis,chi_max,cycle,t,max_bond,trunc_cycle,trunc_total,S_max,R_end_avg,seconds")
    @printf(stderr, "L = %d, dt = %g, phase %d/%d = %.6f, runs %s, chi %d, cutoff %g, site %d, %s, %s\n",
            L, dt, m, nphases, phase, join(first.(runs), ","), chi, cutoff, site, elt, gpu ? "GPU" : "CPU")
    trunc_total = zeros(length(runs))
    start = time()
    ncycles = round(Int, tmax / dt)
    for cycle in 0:ncycles
        trunc_cycle = zeros(length(runs))
        if cycle > 0
            for (r, psi) in enumerate(psis)
                for layer in Gs
                    rightward = ITensorMPS.orthocenter(psi) <= L ÷ 2
                    for (n, G) in (rightward ? layer : reverse(layer))
                        trunc_cycle[r] += apply_gate!(psi, s, G, n, rightward; cutoff, maxdim = chi)
                    end
                end
            end
            trunc_total .+= trunc_cycle
        end
        t = cycle * dt
        results = map(psis) do psi
            measure!(psi, s, Rops, Xops, Yops)
        end
        for (r, (axis, _)) in enumerate(runs)
            mx, my, R, S = results[r]
            dims = linkdims(psis[r])
            for j in 1:L
                @printf(prof, "%d,%g,%d,%.12f,%s,%d,%d,%.4f,%d,%.12e,%.12e,%.12e,%.10f,%d\n", L, dt, m, phase, axis, chi,
                        cycle, t, j - 1, mx[j], my[j], R[j], S[j], j < L ? dims[j] : 0)
            end
        end
        # depolarizing average on the end bonds
        ends = [sum(w * results[r][3][b] for (r, (_, w)) in enumerate(runs)) for b in (1, L - 1)]
        R_end_avg = maximum(ends)
        seconds = time() - start
        for (r, (axis, _)) in enumerate(runs)
            @printf(summ, "%d,%g,%d,%.12f,%s,%d,%d,%.4f,%d,%.6e,%.6e,%.10f,%.6e,%.2f\n", L, dt, m, phase, axis, chi, cycle,
                    t, maximum(linkdims(psis[r])), trunc_cycle[r], trunc_total[r],
                    maximum(filter(!isnan, results[r][4])), R_end_avg, seconds)
        end
        flush(prof)
        flush(summ)
        if cycle % 5 == 0
            @printf(stderr, "cycle %d (t = %.2f): max bond %s, trunc %s, R_end %.2e, %.1f s\n", cycle, t,
                    join(maximum.(linkdims.(psis)), "/"), join((@sprintf("%.1e", x) for x in trunc_total), "/"),
                    R_end_avg, seconds)
        end
        if R_end_avg > border
            @printf(stderr, "stop: averaged R on an end bond %.3e > %g at t = %.2f\n", R_end_avg, border, t)
            break
        end
        if seconds > max_seconds
            @printf(stderr, "stop: wall time %.0f s at t = %.2f\n", seconds, t)
            break
        end
    end
    close(prof)
    close(summ)
    @printf(stderr, "done, %.1f s\n", time() - start)
end

main(ARGS)

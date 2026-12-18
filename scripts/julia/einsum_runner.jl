#!/usr/bin/env julia
# Path-forced Julia einsum runner for the cpueinsum corpus (OMEinsum.jl and TensorOperations.jl).
#
# Both arms compute **the same thing from the same operands** in the corpus's own
# `paths.<strategy>.path` contraction order so differences are execution differences,
# never optimizer differences:
#
#   * operands: `unit(i)` for row-major linear index `i`, matching `cpueinsum-bench` `elem.rs::unit`;
#   * contraction order: `paths.<strategy>.path` executed pairwise — `DynamicEinCode` for
#     `--arm omeinsum`, `TensorOperations.tensorcontract!` (with batch-slice support) for
#     `--arm tensoroperations`;
#   * isolation: only the selected arm's package is loaded dynamically; a missing package
#     emits declared `skipped` rows instead of crashing;
#   * real-campaign verify CSV (`--verify-csv`): emits `sum`, `sum_sq`, `max_abs`, `weighted`
#     (exact `campaign_toolkit.diagnostics` SplitMix64 weights), `status`, `tensor_file`
#     (row-major little-endian IEEE-754 `.f64` dumps strictly when `length(result) < full_tensor_below`),
#     and `output_elements`.
#
# Usage:
#   julia --project=scripts/julia scripts/julia/einsum_runner.jl \
#       --arm omeinsum --instances <corpus dir> --strategy opt_size --threads 1 \
#       --reps 5 --prime-ms 250 --csv <timing.csv> --verify-csv <verify.csv>

using JSON
using LinearAlgebra: BLAS
using Printf

const UNIT_GOLDEN = 0.6180339887498949
const SPLITMIX_GOLDEN = 0x9E3779B97F4A7C15

"""The deterministic datum the Rust harness fills its operands with (`elem.rs::unit`)."""
unit(i::Int) = begin
    x = (i + 0.5) * UNIT_GOLDEN
    (x - floor(x)) * 2.0 - 1.0
end

"""One SplitMix64 step, bit-identical to `campaign_toolkit.diagnostics.splitmix64`."""
function splitmix64(state::UInt64)
    z = state + SPLITMIX_GOLDEN
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    z ⊻ (z >> 31)
end

"""Fixed weight in [0, 1) for row-major linear index `i` (`campaign_toolkit.diagnostics.weight`)."""
weight(i::Int) = Float64(splitmix64(UInt64(i) * SPLITMIX_GOLDEN) >> 11) / 9007199254740992.0

"""Legacy weight matching `cpueinsum-rs` 124aa12d `diagnostics.rs::weight` (for `--diagnostics-csv`)."""
function legacy_weight(i::Int)
    z = UInt64(i) * SPLITMIX_GOLDEN
    z = (z ⊻ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ⊻ (z >> 27)) * 0x94D049BB133111EB
    z = z ⊻ (z >> 31)
    Float64(z >> 11) / 9007199254740992.0
end

"""Row-major strides of `dims`."""
function row_major_strides(dims::Vector{Int})
    n = length(dims)
    strides = ones(Int, n)
    for k in (n - 1):-1:1
        strides[k] = strides[k + 1] * dims[k + 1]
    end
    strides
end

"""An array whose element at row-major index `i` is `unit(i)`, axes in declaration order."""
function operand(dims::Vector{Int})
    isempty(dims) && return fill(unit(0))
    A = Array{Float64}(undef, dims...)
    strides = row_major_strides(dims)
    for I in CartesianIndices(A)
        lin = 0
        @inbounds for k in eachindex(dims)
            lin += (I[k] - 1) * strides[k]
        end
        A[I] = unit(lin)
    end
    A
end

parse_format(fmt::AbstractString) = begin
    parts = split(fmt, "->"; limit = 2)
    lhs = parts[1]
    rhs = length(parts) > 1 ? parts[2] : ""
    ([collect(Char, s) for s in split(lhs, ",")], collect(Char, rhs))
end

function output_element_count(operand_labels::Vector{Vector{Char}},
                              output_labels::Vector{Char},
                              shapes::Vector{Vector{Int}})
    dims = Dict{Char,Int}()
    for (lbls, sh) in zip(operand_labels, shapes)
        for (c, s) in zip(lbls, sh)
            dims[c] = s
        end
    end
    isempty(output_labels) && return 1
    prod(dims[c] for c in output_labels)
end

struct PairStep
    abs_i::Int
    abs_j::Int
    ix_i::Vector{Char}
    ix_j::Vector{Char}
    iy::Vector{Char}
end

"""Turn the corpus's positional pair path into pairwise steps (shared by both arms)."""
function build_steps(n_inputs::Int, path::Vector{Vector{Int}},
                     operand_labels::Vector{Vector{Char}}, output_labels::Vector{Char})
    available = collect(0:(n_inputs - 1))
    label_sets = Dict{Int,Vector{Char}}()
    for i in 0:(n_inputs - 1)
        label_sets[i] = operand_labels[i + 1]
    end

    nsteps = length(path)
    steps = Vector{PairStep}(undef, nsteps)
    for (step_idx, pair) in enumerate(path)
        a, b = pair[1], pair[2]
        i, j = a < b ? (a, b) : (b, a)
        abs_i, abs_j = available[i + 1], available[j + 1]
        deleteat!(available, j + 1)
        deleteat!(available, i + 1)

        ix_i = copy(label_sets[abs_i])
        ix_j = copy(label_sets[abs_j])
        is_final = step_idx == nsteps
        iy = if is_final
            copy(output_labels)
        else
            remaining = Set{Char}()
            for id in available
                union!(remaining, label_sets[id])
            end
            union!(remaining, output_labels)
            seen = Char[]
            for c in Iterators.flatten((ix_i, ix_j))
                if (c in remaining) && !(c in seen)
                    push!(seen, c)
                end
            end
            seen
        end
        steps[step_idx] = PairStep(abs_i, abs_j, ix_i, ix_j, iy)
        label_sets[n_inputs + step_idx - 1] = iy
        push!(available, n_inputs + step_idx - 1)
    end
    steps
end

# ---- Isolated dynamic package loading ----

function load_arm_backend(arm::String)
    if arm == "omeinsum"
        try
            @eval import OMEinsum
            return (true, "")
        catch
            return (false, "missing Julia package OMEinsum")
        end
    elseif arm == "tensoroperations"
        try
            @eval import TensorOperations
            return (true, "")
        catch
            return (false, "missing Julia package TensorOperations")
        end
    else
        error("unknown --arm $arm; expected omeinsum or tensoroperations")
    end
end

# ---- OMEinsum.jl execution ----

struct OMEinsumStep
    abs_i::Int
    abs_j::Int
    code::Any
end

function compile_omeinsum(steps::Vector{PairStep})
    [OMEinsumStep(s.abs_i, s.abs_j, Base.invokelatest(OMEinsum.DynamicEinCode, [s.ix_i, s.ix_j], s.iy))
     for s in steps]
end

function run_omeinsum(steps::Vector{OMEinsumStep}, operands::Vector{<:AbstractArray{Float64}})
    tensors = Vector{Any}(undef, length(operands) + length(steps))
    for (k, op) in enumerate(operands)
        tensors[k] = op
    end
    local result = operands[1]
    for (k, step) in enumerate(steps)
        result = Base.invokelatest(step.code, tensors[step.abs_i + 1], tensors[step.abs_j + 1])
        tensors[length(operands) + k] = result
    end
    result
end

# ---- TensorOperations.jl execution (path-forced via tensorcontract!) ----

function collapse_repeated_and_reduce(A::AbstractArray{Float64}, labels::Vector{Char}, keep::Set{Char})
    # Handle repeated labels (diagonal/trace) if present, then sum away labels not in `keep`.
    cur = Array(A)
    cur_labels = copy(labels)
    if length(unique(cur_labels)) != length(cur_labels)
        uniq = Char[]
        for c in cur_labels
            c in uniq || push!(uniq, c)
        end
        dim_map = Dict{Char,Int}()
        for (k, c) in enumerate(cur_labels)
            dim_map[c] = size(cur, k)
        end
        out = zeros(Float64, [dim_map[c] for c in uniq]...)
        pos_map = [findfirst(==(c), uniq) for c in cur_labels]
        for I in CartesianIndices(out)
            idx = ntuple(k -> I[pos_map[k]], length(cur_labels))
            out[I] = cur[idx...]
        end
        cur = out
        cur_labels = uniq
    end
    drop_dims = [k for (k, c) in enumerate(cur_labels) if !(c in keep)]
    if !isempty(drop_dims)
        cur = dropdims(sum(cur; dims = Tuple(drop_dims)); dims = Tuple(drop_dims))
        cur_labels = [c for c in cur_labels if c in keep]
    end
    (cur, cur_labels)
end

# Permute an operand's free axes into the output order `nonbatch_y`.
function permute_free(X::AbstractArray, free::Vector{Char}, nonbatch_y::Vector{Char})
    perm = Tuple(findfirst(==(c), free) for c in nonbatch_y)
    perm == ntuple(identity, length(perm)) ? X : permutedims(X, perm)
end

function contract_pair_tensorops(A_in::AbstractArray{Float64}, ix_i::Vector{Char},
                                 B_in::AbstractArray{Float64}, ix_j::Vector{Char},
                                 iy::Vector{Char})
    set_i = Set(ix_i)
    set_j = Set(ix_j)
    set_y = Set(iy)
    keep_i = union(intersect(set_i, set_j), intersect(set_i, set_y))
    keep_j = union(intersect(set_i, set_j), intersect(set_j, set_y))
    A, la = collapse_repeated_and_reduce(A_in, ix_i, keep_i)
    B, lb = collapse_repeated_and_reduce(B_in, ix_j, keep_j)

    sa = Set(la)
    sb = Set(lb)
    batch_labels = [c for c in iy if (c in sa) && (c in sb)]
    contract_labels = [c for c in la if (c in sb) && !(c in set_y)]
    free_a = [c for c in la if !(c in sb) && (c in set_y)]
    free_b = [c for c in lb if !(c in sa) && (c in set_y)]

    # A scalar operand (every label collapsed away) has no dimension for the backend to
    # dispatch on, so scale the other operand directly instead of contracting it. `.*`
    # unwraps a 0-dimensional result into a bare number, so that case keeps the array shape.
    if isempty(la) || isempty(lb)
        X, free = isempty(la) ? (B, lb) : (A, la)
        scalar = isempty(la) ? A[] : B[]
        isempty(iy) && return fill(X[] * scalar)
        return permute_free(X, free, iy) .* scalar
    end

    # Pure elementwise product (no contracted or single-sided free labels).
    if !isempty(batch_labels) && isempty(contract_labels) && isempty(free_a) && isempty(free_b)
        pa = Tuple(findfirst(==(c), la) for c in iy)
        pb = Tuple(findfirst(==(c), lb) for c in iy)
        Ap = pa == ntuple(identity, length(la)) ? A : permutedims(A, pa)
        Bp = pb == ntuple(identity, length(lb)) ? B : permutedims(B, pb)
        return Ap .* Bp
    end

    if isempty(batch_labels)
        pA = (Tuple(findfirst(==(c), la) for c in free_a),
              Tuple(findfirst(==(c), la) for c in contract_labels))
        pB = (Tuple(findfirst(==(c), lb) for c in contract_labels),
              Tuple(findfirst(==(c), lb) for c in free_b))
        combined = vcat(free_a, free_b)
        pAB = (Tuple(findfirst(==(c), combined) for c in iy), ())
        return Base.invokelatest(TensorOperations.tensorcontract, A, pA, false, B, pB, false, pAB)
    end

    # Batched contraction: slice along batch axes and apply TensorOperations.tensorcontract!
    dim_map = Dict{Char,Int}()
    for (k, c) in enumerate(la)
        dim_map[c] = size(A, k)
    end
    for (k, c) in enumerate(lb)
        dim_map[c] = size(B, k)
    end
    batch_dims = Tuple(dim_map[c] for c in batch_labels)
    nonbatch_y = [c for c in iy if !(c in batch_labels)]

    # Permute A -> (free_a..., contract_labels..., batch_labels...)
    # Permute B -> (contract_labels..., free_b..., batch_labels...)
    order_a = vcat(free_a, contract_labels, batch_labels)
    order_b = vcat(contract_labels, free_b, batch_labels)
    pa_full = Tuple(findfirst(==(c), la) for c in order_a)
    pb_full = Tuple(findfirst(==(c), lb) for c in order_b)
    Ap = pa_full == ntuple(identity, length(la)) ? A : permutedims(A, pa_full)
    Bp = pb_full == ntuple(identity, length(lb)) ? B : permutedims(B, pb_full)

    n_fa = length(free_a)
    n_c = length(contract_labels)
    n_fb = length(free_b)
    pA_slice = (ntuple(identity, n_fa), ntuple(k -> n_fa + k, n_c))
    pB_slice = (ntuple(identity, n_c), ntuple(k -> n_c + k, n_fb))
    combined_nb = vcat(free_a, free_b)
    pAB_slice = (Tuple(findfirst(==(c), combined_nb) for c in nonbatch_y), ())

    out_order = vcat(nonbatch_y, batch_labels)
    C_buf = Array{Float64}(undef, [dim_map[c] for c in out_order]...)
    colons_a = ntuple(_ -> Colon(), n_fa + n_c)
    colons_b = ntuple(_ -> Colon(), n_c + n_fb)
    colons_c = ntuple(_ -> Colon(), length(nonbatch_y))

    # The backend has no method for a 0-dimensional operand or a 0-dimensional `C`, and both
    # occur in the corpus: an operand, or the output, that carries only batch labels.
    C_scalar = isempty(nonbatch_y) ? Array{Float64}(undef) : nothing
    for I in CartesianIndices(batch_dims)
        bi = Tuple(I)
        if n_fa + n_c == 0
            # A's slice is the scalar `Ap[bi...]`; scaling B's slice is the same contraction.
            Cs = @view C_buf[colons_c..., bi...]
            Cs .= permute_free(@view(Bp[colons_b..., bi...]), free_b, nonbatch_y) .* Ap[bi...]
        elseif n_c + n_fb == 0
            Cs = @view C_buf[colons_c..., bi...]
            Cs .= permute_free(@view(Ap[colons_a..., bi...]), free_a, nonbatch_y) .* Bp[bi...]
        else
            As = @view Ap[colons_a..., bi...]
            Bs = @view Bp[colons_b..., bi...]
            Cs = isempty(nonbatch_y) ? C_scalar : @view C_buf[colons_c..., bi...]
            Base.invokelatest(TensorOperations.tensorcontract!, Cs, As, pA_slice, false, Bs, pB_slice, false, pAB_slice, true, false)
            if C_scalar !== nothing
                C_buf[bi...] = C_scalar[]
            end
        end
    end

    py = Tuple(findfirst(==(c), out_order) for c in iy)
    py == ntuple(identity, length(out_order)) ? C_buf : permutedims(C_buf, py)
end

function run_tensorops(steps::Vector{PairStep}, operands::Vector{<:AbstractArray{Float64}})
    tensors = Vector{Any}(undef, length(operands) + length(steps))
    for (k, op) in enumerate(operands)
        tensors[k] = op
    end
    local result = operands[1]
    for (k, step) in enumerate(steps)
        result = contract_pair_tensorops(tensors[step.abs_i + 1], step.ix_i,
                                         tensors[step.abs_j + 1], step.ix_j, step.iy)
        tensors[length(operands) + k] = result
    end
    result
end

# ---- Diagnostics and row-major tensor dumps ----

"""The four canonical real-campaign scalars, measured in row-major order."""
function diagnostics_canonical(out::AbstractArray{Float64})
    dims = collect(Int, size(out))
    s = 0.0; sq = 0.0; mx = 0.0; wr = 0.0
    if isempty(dims)
        x = out[]
        s = x; sq = x * x; mx = abs(x); wr = weight(0) * x
    else
        strides = row_major_strides(dims)
        for I in CartesianIndices(out)
            lin = 0
            @inbounds for k in eachindex(strides)
                lin += (I[k] - 1) * strides[k]
            end
            x = out[I]
            s += x; sq += x * x; mx = max(mx, abs(x)); wr += weight(lin) * x
        end
    end
    (s, sq, mx, wr)
end

"""Legacy six-value diagnostics matching `cpueinsum-rs` 124aa12d (`--diagnostics-csv`)."""
function diagnostics_legacy(out::AbstractArray{Float64})
    dims = collect(Int, size(out))
    s = 0.0; sq = 0.0; mx = 0.0; wr = 0.0
    if isempty(dims)
        x = out[]
        s = x; sq = x * x; mx = abs(x); wr = legacy_weight(0) * x
    else
        strides = row_major_strides(dims)
        for I in CartesianIndices(out)
            lin = 0
            @inbounds for k in eachindex(strides)
                lin += (I[k] - 1) * strides[k]
            end
            x = out[I]
            s += x; sq += x * x; mx = max(mx, abs(x)); wr += legacy_weight(lin) * x
        end
    end
    (s, 0.0, sq, mx, wr, 0.0)
end

"""Write row-major little-endian IEEE-754 float64 dump for outputs below `full_tensor_below`."""
function write_row_major_f64(path::AbstractString, out::AbstractArray{Float64})
    mkpath(dirname(path))
    dims = collect(Int, size(out))
    buf = Vector{Float64}(undef, length(out))
    if isempty(dims)
        buf[1] = out[]
    else
        strides = row_major_strides(dims)
        for I in CartesianIndices(out)
            lin = 0
            @inbounds for k in eachindex(strides)
                lin += (I[k] - 1) * strides[k]
            end
            @inbounds buf[lin + 1] = out[I]
        end
    end
    open(path, "w") do io
        for x in buf
            write(io, htol(x))
        end
    end
end

slug(s::AbstractString) = replace(strip(s), r"[^A-Za-z0-9._-]+" => "__")

"""Median of the samples, the statistic the timing policy declares."""
median_of(xs::Vector{Float64}) = begin
    s = sort(xs); n = length(s)
    isodd(n) ? s[(n + 1) ÷ 2] : 0.5 * (s[n ÷ 2] + s[n ÷ 2 + 1])
end

"""Warm up once (JIT compilation outside timing), prime for `prime_ms`, then `reps` timed calls."""
function timed(reps::Int, prime_ms::Int, f)
    f()
    if prime_ms > 0
        deadline = time() + prime_ms / 1000
        while time() < deadline
            f()
        end
    end
    samples = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        f()
        push!(samples, (time_ns() - t0) / 1e6)
    end
    samples
end

function argval(argv, flag, default = nothing)
    i = findfirst(==(flag), argv)
    i === nothing ? default : argv[i + 1]
end

function main(argv)
    arm = argval(argv, "--arm", "omeinsum")
    mode = argval(argv, "--mode", "run")
    instances_dir = argval(argv, "--instances")
    instances_dir === nothing && error("--instances DIR is required")
    strategy = argval(argv, "--strategy", "opt_size")
    threads = parse(Int, argval(argv, "--threads", "1"))
    reps = parse(Int, argval(argv, "--reps", "5"))
    prime_ms = parse(Int, argval(argv, "--prime-ms", "250"))
    csv = argval(argv, "--csv")
    verify_csv = argval(argv, "--verify-csv")
    diag_csv = argval(argv, "--diagnostics-csv")
    # The regime is the arm's own population label: two arms are two implementations, not one
    # regime with a provider column, and a shared label made `cpueinsum` the regime of arms that
    # link no cpueinsum at all. The recorder passes the descriptor's population label explicitly.
    regime = argval(argv, "--regime", arm)
    list_cells = "--list-cells" in argv
    family_arg = argval(argv, "--family")
    family_filter = family_arg === nothing ? nothing : Set(filter(!isempty, split(family_arg, ",")))
    default_ftb = parse(Int, get(ENV, "BENCH_FULL_TENSOR_BELOW", "0"))
    full_tensor_below = parse(Int, argval(argv, "--full-tensor-below", string(default_ftb)))

    BLAS.set_num_threads(threads)
    blas_threads = BLAS.get_num_threads()
    actual_threads = Threads.nthreads()
    # A thread budget is declared, not inherited (AGENTS.md): if either pool is not the declared
    # size, refuse the request rather than report the requested number as the effective one.
    # `--list-cells` executes nothing, so it is exempt.
    if !list_cells
        actual_threads == threads ||
            error("thread budget: Julia runs $actual_threads thread(s), the campaign declares " *
                  "$threads (JULIA_NUM_THREADS=$(get(ENV, "JULIA_NUM_THREADS", "unset"))); " *
                  "refusing to report the request as effective")
        blas_threads == threads ||
            error("thread budget: BLAS runs $blas_threads thread(s), the campaign declares " *
                  "$threads; refusing to report the request as effective")
    end

    available, skip_reason = load_arm_backend(arm)

    timing = IOBuffer()
    verify_buf = IOBuffer()
    diags = IOBuffer()
    print(timing, "regime,family,dtype,order,m,n,k,batch,row,threads,status,note,total_ms,per_item_us,samples_ms,rayon_threads,vendor_threads,case_m,case_n,case_k\n")
    print(verify_buf, "regime,family,dtype,order,m,n,k,batch,row,threads,status,note,sum,sum_sq,max_abs,weighted,tensor_file,output_elements\n")
    print(diags, "regime,family,dtype,m,n,k,batch,row,sum_re,sum_im,sum_sq,max_abs,weighted_re,weighted_im,status\n")

    # The grid this run enumerates: one cell per requested family the corpus declares at
    # `strategy` as float64. A requested family that is not executable is an error, never a
    # shorter grid: a suite declaration must name exactly the product the arm can measure
    # (scripts/julia/cells.py is the Python side of the same rule).
    files = sort(filter(f -> endswith(f, ".json"), readdir(instances_dir; join = true)))
    corpus = Dict{String, Any}()
    for file in files
        d = JSON.parsefile(file)
        corpus[String(d["name"])] = d
    end
    requested = family_filter === nothing ? Set(keys(corpus)) : family_filter
    executable = String[]
    dropped = Dict{String, String}()
    for name in sort(collect(requested))
        d = get(corpus, name, nothing)
        if d === nothing
            dropped[name] = "the corpus has no such instance"
        elseif get(d, "format_string", nothing) === nothing
            dropped[name] = "no format_string/shapes"
        elseif !haskey(get(d, "paths", Dict()), strategy) ||
               isempty(get(get(get(d, "paths", Dict()), strategy, Dict()), "path", []))
            dropped[name] = "the corpus declares no paths.$strategy"
        elseif String(get(d, "dtype", "")) != "float64"
            dropped[name] = "dtype $(get(d, "dtype", "?")) is not float64"
        else
            push!(executable, name)
        end
    end
    if !isempty(dropped)
        detail = join(["$k: $v" for (k, v) in sort(collect(dropped))], "; ")
        error("$(length(dropped)) requested family/families cannot be executed at paths.$strategy " *
              "by the $arm arm ($detail); refusing to run a smaller grid")
    end
    if list_cells
        for name in executable
            d = corpus[name]
            println("$(name),$(strategy),$(d["dtype"])")
        end
        return
    end
    if isempty(executable)
        error("no family to run: --family was not given and $instances_dir has no float64 " *
              "instance with a paths.$strategy entry")
    end

    for name in executable
        d = corpus[name]
        format = d["format_string"]
        shapes = [Vector{Int}(s) for s in d["shapes"]]
        paths = d["paths"]
        path = [Vector{Int}(p) for p in paths[strategy]["path"]]
        dtype = String(d["dtype"])

        (operand_labels, output_labels) = parse_format(format)
        length(operand_labels) == length(shapes) ||
            error("$name: the format string names $(length(operand_labels)) operands, the file declares $(length(shapes))")

        input_len = sum(prod(sh) for sh in shapes)
        out_elems = output_element_count(operand_labels, output_labels, shapes)

        if !available
            @printf(timing,
                "%s,%s,%s,,1,1,,1,%s,%d,skipped,%s,,,,%d,%d,%d,%d,%d\n",
                regime, name, dtype, strategy, threads, skip_reason,
                actual_threads, blas_threads, length(shapes), input_len, out_elems)
            @printf(verify_buf,
                "%s,%s,%s,,1,1,,1,%s,%d,skipped,%s,,,,,,%d\n",
                regime, name, dtype, strategy, threads, skip_reason, out_elems)
            @printf(diags,
                "%s,%s,%s,1,1,,1,%s,,,,,,,skipped\n",
                regime, name, dtype, strategy)
            println(stderr, "skipped $name $strategy ($arm): $skip_reason")
            continue
        end

        operands = [operand(sh) for sh in shapes]
        steps = build_steps(length(operands), path, operand_labels, output_labels)
        compiled = arm == "omeinsum" ? compile_omeinsum(steps) : steps
        exec_fn = arm == "omeinsum" ? (() -> run_omeinsum(compiled, operands)) : (() -> run_tensorops(compiled, operands))

        local result
        if mode == "verify"
            result = exec_fn()
            samples = Float64[]
        else
            samples = timed(reps, prime_ms, () -> (result = exec_fn()))
        end

        dg_canon = diagnostics_canonical(result)
        dg_leg = diagnostics_legacy(result)
        tensor_file = ""
        if verify_csv !== nothing && full_tensor_below > 0 && length(result) < full_tensor_below
            rel = "tensors/$(slug(regime))-$(slug(name))-$(slug(dtype))-$(slug(strategy))-$(threads)t.f64"
            write_row_major_f64(joinpath(dirname(abspath(verify_csv)), rel), result)
            tensor_file = rel
        end

        @printf(verify_buf,
            "%s,%s,%s,,1,1,,1,%s,%d,ok,,%.17e,%.17e,%.17e,%.17e,%s,%d\n",
            regime, name, dtype, strategy, threads,
            dg_canon[1], dg_canon[2], dg_canon[3], dg_canon[4],
            tensor_file, length(result))

        if !isempty(samples)
            med = median_of(samples)
            m = sum(samples) / length(samples)
            sd = length(samples) > 1 ? sqrt(sum((samples .- m) .^ 2) / (length(samples) - 1)) : 0.0
            total = med
            per_item = total * 1000.0
            @printf(timing,
                "%s,%s,%s,,1,1,,1,%s,%d,ok,,%.9f,%.9f,\"[%s]\",%d,%d,%d,%d,%d\n",
                regime, name, dtype, strategy, threads, total, per_item,
                join((@sprintf("%.12f", x) for x in samples), ","), actual_threads, blas_threads,
                length(shapes), input_len, length(result))
            println(stderr, "ok $name $strategy ($arm) $(round(med; digits = 4)) ms (sd $(round(sd; digits = 4)))")
        else
            println(stderr, "ok $name $strategy ($arm) verified ($(length(result)) elements)")
        end

        @printf(diags, "%s,%s,%s,1,1,,1,%s,%.17e,%.17e,%.17e,%.17e,%.17e,%.17e,ok\n",
            regime, name, dtype, strategy, dg_leg[1], dg_leg[2], dg_leg[3], dg_leg[4], dg_leg[5], dg_leg[6])
    end

    if csv !== nothing
        mkpath(dirname(abspath(csv)))
        write(csv, String(take!(timing)))
    end
    if verify_csv !== nothing
        mkpath(dirname(abspath(verify_csv)))
        write(verify_csv, String(take!(verify_buf)))
    end
    if diag_csv !== nothing
        mkpath(dirname(abspath(diag_csv)))
        write(diag_csv, String(take!(diags)))
    end
end

main(ARGS)

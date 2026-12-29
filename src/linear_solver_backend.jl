# Linear-solver backend selection for PowerFlows.
#
# PowerFlows consumes PowerNetworkMatrices' (PNM) cached linear solvers instead
# of depending on KLU.jl directly. Three backends are available:
#   - KLU (SuiteSparse, all platforms)
#   - AppleAccelerate (libSparse, macOS only; Int64-indexed matrices only)
#   - MKLPardiso (Intel MKL, x86_64 only; PNM's `MKLPardisoExt` extension,
#     loaded on `import Pardiso`)
#
# Every backend cache subtypes `PNM.LinearSolverCache` and shares PNM's
# solve!/full_factor!/numeric_refactor!/symbolic_factor!. The PowerFlows functions below
# forward to PNM and add the KLU lean-plan behavior.

"""Supertype for the polar NR/TR reuse cache (`PolarNRCache`, `power_flow_method.jl`).
Exists so `PowerFlowData` can type its `polar_nr_cache` slot as a two-member union:
the concrete type cannot be referenced there because of the construction cycle
`PolarNRCache → ACPowerFlowResidual → PowerFlowData`."""
abstract type AbstractNRCache end

# --- Backend-agnostic operations (forward to the owning PNM namespace) ---

symbolic_factor!(c::PNM.LinearSolverCache, A::SparseMatrixCSC) = PNM.symbolic_factor!(c, A)

# A lean reject is mostly a pivot the frozen order puts on an exact zero (a bus type differing
# from the plan's), which every later iterate of the solve repeats. Finish the solve on KLU's own
# pivot order; `_resume_lean!` re-enables the lean path at the next solve.
function numeric_refactor!(c::PNM.KLULinSolveCache, A::SparseMatrixCSC{Float64})
    PNM.numeric_refactor!(c, A)
    if PNM.KLUWrapper.has_lean_plan(c) && !PNM.KLUWrapper.lean_active(c)
        PNM.KLUWrapper.pause_lean!(c, true)
    end
    return c
end
numeric_refactor!(c::PNM.LinearSolverCache, A::SparseMatrixCSC) =
    PNM.numeric_refactor!(c, A)

# A full factorization always pivots afresh, bypassing a lean plan, and keeps the rest of that
# solve on the fresh KLU order.
function full_factor!(c::PNM.KLULinSolveCache, A::SparseMatrixCSC{Float64})
    PNM.symbolic_factor!(c, A)
    PNM.KLUWrapper.pivoted_factor!(c, A)
    PNM.KLUWrapper.has_lean_plan(c) && PNM.KLUWrapper.pause_lean!(c, true)
    return c
end
full_factor!(c::PNM.LinearSolverCache, A::SparseMatrixCSC) = PNM.full_factor!(c, A)

# The re-pivot guard in `_set_Δx_nr!`: a fresh pivot order on the kept symbolic analysis (the
# pattern has not changed), with the rest of that solve kept off the lean path.
_repivot!(c::PNM.KLULinSolveCache, A::SparseMatrixCSC{Float64}) =
    PNM.KLUWrapper.repivot!(c, A)

# KLU reuses the first factorization's pivot order; AA and Pardiso refactor from scratch.
_repivots(::PNM.KLULinSolveCache) = true
_repivots(::PNM.AAFactorCache) = false
_repivots(::PNM.PardisoLinSolveCache) = false

# After a bus-type or partition change, `klu_refactor` on the inherited pivot order can hit a zero
# pivot (a PV bus's |V| column holds a single -1 where a PQ bus's holds dP/dV, dQ/dV). Free only
# the Numeric: the next `numeric_refactor!` then runs a fresh `klu_factor` on the kept Symbolic,
# or, with a lean plan, a lean refactor whose pivot-ratio check falls back to `klu_factor`.
function _drop_numeric!(c::PNM.KLULinSolveCache)
    PNM.KLUWrapper.drop_numeric!(c)
    return
end
# These backends pivot afresh on every numeric factorization.
_drop_numeric!(::PNM.AAFactorCache) = nothing
_drop_numeric!(::PNM.PardisoLinSolveCache) = nothing

solve!(c::PNM.LinearSolverCache, b::StridedVecOrMat) = PNM.solve!(c, b)

"""Transpose solve `Aᵀ x = b` in place. KLU-only (AppleAccelerate has no
transpose solve)."""
tsolve!(c::PNM.KLULinSolveCache, b::StridedVecOrMat{Float64}) = PNM.tsolve!(c, b)

"""Buffers of the half solves on the LU factors of one cache: `cᵀ A⁻¹ b = w ⋅ v` with
`w = U⁻ᵀ c` and `v = L⁻¹ b`. Each half visits only the pivots that its sparse right-hand sides
reach. One pass solves `HALF_SOLVE_BLOCK` right-hand sides, the rows of `W` and `V`, which are zero
between passes. `solve` is empty (not built) or holds one entry; `reach` then holds one for `W` and
one for `V`. `pinv` is the inverse row permutation. Each cache owns one, so parallel workers do not
share it."""
mutable struct SelectedSolveCache
    extractor::PNM.KLUWrapper.LUFactorExtractor{J_INDEX_TYPE}
    solve::Vector{PNM.KLUWrapper.SelectedRowsSolve}
    reach::Vector{PNM.KLUWrapper.SelectedRowsWorkspace}
    pinv::Vector{Int}
    W::Matrix{Float64}
    V::Matrix{Float64}
end

function SelectedSolveCache()
    return SelectedSolveCache(
        PNM.KLUWrapper.LUFactorExtractor{J_INDEX_TYPE}(),
        PNM.KLUWrapper.SelectedRowsSolve[],
        PNM.KLUWrapper.SelectedRowsWorkspace[],
        Int[],
        zeros(0, 0),
        zeros(0, 0),
    )
end

"""`true` when `extract_lu_factors!` can read the factors of `c`."""
_has_one_block(c::PNM.KLULinSolveCache) =
    PNM.KLUWrapper.lean_active(c) || iszero(c.common[].btf)
_has_one_block(::PNM.LinearSolverCache) = false

"""Load the present factors of `c` into `sel`."""
function _load_factors!(
    sel::SelectedSolveCache, c::PNM.KLULinSolveCache{Float64, J_INDEX_TYPE},
)
    f = PNM.KLUWrapper.extract_lu_factors!(sel.extractor, c)
    if isempty(sel.solve) || sel.solve[1].f !== f
        s = PNM.KLUWrapper.SelectedRowsSolve(f, Int[])
        sel.solve = [s]
        sel.reach = [PNM.KLUWrapper.SelectedRowsWorkspace(s) for _ in 1:2]
        sel.pinv = invperm(f.p)
        sel.W = zeros(HALF_SOLVE_BLOCK, length(f.p))
        sel.V = zeros(HALF_SOLVE_BLOCK, length(f.p))
    end
    return
end

# One column with the entries of the columns `js` of `B`: the start of their common reach.
function _reach_seeds(B::SparseMatrixCSC{Float64, Int}, js::UnitRange{Int})
    r = first(SparseArrays.nzrange(B, first(js))):last(SparseArrays.nzrange(B, last(js)))
    # `_reach!` reads only the row indices, so they can repeat and exceed `size(B, 1)`. The
    # constructor rejects more entries than rows.
    return SparseMatrixCSC(
        max(size(B, 1), length(r)), 1, [1, length(r) + 1],
        SparseArrays.rowvals(B)[r], SparseArrays.nonzeros(B)[r])
end

"""Solve `Uᵀ w = c` for the columns `js` of `C`, in pivot order. Row `i` of `sel.W` holds the
solution of `js[i]`. Return the number of pivots reached, which `sel.reach[1].post_f` lists."""
function _upper_half_solve!(
    sel::SelectedSolveCache, C::SparseMatrixCSC{Float64, Int}, js::UnitRange{Int},
)::Int
    s, ws, W = sel.solve[1], sel.reach[1], sel.W
    rows, vals = SparseArrays.rowvals(s.f.U), SparseArrays.nonzeros(s.f.U)
    nr = PNM.KLUWrapper._reach!(
        ws, s.ut_colptr, s.ut_rowval, _reach_seeds(C, js), 1, s.qinv)
    for (c, j) in enumerate(js), i in SparseArrays.nzrange(C, j)
        W[c, s.qinv[SparseArrays.rowvals(C)[i]]] += SparseArrays.nonzeros(C)[i]
    end
    @inbounds for t in nr:-1:1
        k = ws.post_f[t]
        # The diagonal is the last entry of a column of U.
        r = SparseArrays.nzrange(s.f.U, k)
        for i in first(r):(last(r) - 1)
            row, u = rows[i], vals[i]
            @simd for c in 1:HALF_SOLVE_BLOCK
                W[c, k] -= u * W[c, row]
            end
        end
        u = vals[last(r)]
        @simd for c in 1:HALF_SOLVE_BLOCK
            W[c, k] /= u
        end
    end
    return nr
end

"""Solve `L v = b` for the columns `js` of `B`, in pivot order. Row `i` of `sel.V` holds the
solution of `js[i]`. Return the number of pivots reached, which `sel.reach[2].post_f` lists."""
function _lower_half_solve!(
    sel::SelectedSolveCache, B::SparseMatrixCSC{Float64, Int}, js::UnitRange{Int},
)::Int
    f, ws, V = sel.solve[1].f, sel.reach[2], sel.V
    rows, vals = SparseArrays.rowvals(f.L), SparseArrays.nonzeros(f.L)
    nr = PNM.KLUWrapper._reach!(
        ws, f.L.colptr, rows, _reach_seeds(B, js), 1, sel.pinv)
    for (c, j) in enumerate(js), i in SparseArrays.nzrange(B, j)
        k = sel.pinv[SparseArrays.rowvals(B)[i]]
        V[c, k] += SparseArrays.nonzeros(B)[i] / f.Rs[k]
    end
    @inbounds for t in nr:-1:1
        k = ws.post_f[t]
        # The unit diagonal is the first entry of a column of L.
        r = SparseArrays.nzrange(f.L, k)
        for i in (first(r) + 1):last(r)
            row, l = rows[i], vals[i]
            @simd for c in 1:HALF_SOLVE_BLOCK
                V[c, row] -= l * V[c, k]
            end
        end
    end
    return nr
end

"""`w ⋅ v` for row `c` of `sel.W`, over the `nu` pivots of the last upper half solve."""
function _half_dot(sel::SelectedSolveCache, nu::Int, c::Int, v::AbstractVector{Float64})
    acc = 0.0
    @inbounds for t in 1:nu
        k = sel.reach[1].post_f[t]
        acc += sel.W[c, k] * v[k]
    end
    return acc
end

"""Set the results of the last half solves, with `nu` and `nl` pivots, back to zero."""
function _clear_half_solves!(sel::SelectedSolveCache, nu::Int, nl::Int)
    sel.W[:, view(sel.reach[1].post_f, 1:nu)] .= 0.0
    sel.V[:, view(sel.reach[2].post_f, 1:nl)] .= 0.0
    return
end

"""1-norm condition-number estimate of the cached factorization of `A`, which must be the
matrix of the last `numeric_refactor!`. KLU-only (libklu's `klu_condest`); AppleAccelerate
exposes no condition estimate."""
condest!(c::PNM.KLULinSolveCache, A::SparseMatrixCSC{Float64}) = PNM.condest!(c, A)

# --- Backend resolution and construction ---

"""Resolve the active linear-solver backend tag.

Returns a PNM backend singleton: `PNM.KLUSolver()`, `PNM.AppleAccelerateLUSolver()`,
or `PNM.MKLPardisoSolver()`. When `override === nothing`, the platform default from
PNM's preference logic is used. Throws if AppleAccelerate is requested off an Apple
platform, if MKLPardiso is requested on a non-x86_64 architecture or without the
PNM `MKLPardisoExt` extension loaded (`import Pardiso`), or if `"Dense"` is
requested (PNM resolves it to a real backend tag, but PowerFlows has no DC linear
solver cache for it)."""
function resolve_linear_solver_backend(override::Union{Nothing, AbstractString})
    name = if isnothing(override)
        PNM._default_linear_solver()
    else
        String(override)
    end
    return _validate_linear_solver_backend(PNM.resolve_linear_solver(name))
end

_validate_linear_solver_backend(tag::PNM.KLUSolver) = tag

function _validate_linear_solver_backend(tag::PNM.AppleAccelerateLUSolver)
    Sys.isapple() ||
        error("AppleAccelerate backend requested but not on an Apple platform.")
    return tag
end

# Intel MKL is x86_64-only. On other architectures (notably Apple Silicon) it can never
# load, so give a definitive message rather than suggesting `import Pardiso`, which would
# not help. macOS on x86_64 (incl. CI under Rosetta) reports `:x86_64` and is allowed through.
function _validate_linear_solver_backend(tag::PNM.MKLPardisoSolver)
    if Sys.ARCH !== :x86_64
        error(
            "MKLPardiso backend requires an x86_64 platform with Intel MKL; it is " *
            "unavailable on $(Sys.ARCH) architectures (e.g. Apple Silicon). " *
            "Use the \"KLU\" or \"AppleAccelerateLU\" backend instead.",
        )
    elseif !PNM._has_mkl_pardiso_ext()
        error(
            "MKLPardiso backend requested but Pardiso.jl is not loaded. " *
            "Run `import Pardiso` to load PowerNetworkMatrices' MKLPardisoExt extension.",
        )
    end
    return tag
end

function _validate_linear_solver_backend(::PNM.DenseSolver)
    throw(
        ArgumentError(
            "linear_solver=\"Dense\" is not supported: PowerFlows has no DC linear " *
            "solver cache for it. Accepted backends are \"KLU\", \"AppleAccelerateLU\" " *
            "(macOS only), and \"MKLPardiso\" (x86_64 only, needs `import Pardiso`).",
        ),
    )
end

# No values snapshot: PowerFlows never reads it (`condest!` and `factorization_ok` get the matrix
# explicitly), so the per-refactor copy of `nonzeros(A)` is overhead. AppleAccelerate and
# MKLPardiso ignore the keyword.
"""Construct (without factorizing) the cache for backend `tag` over matrix `A`."""
make_linear_solver_cache(tag::PNM.LinearSolverType, A::SparseMatrixCSC) =
    PNM.make_linear_solver_cache(tag, A; snapshot_values = false)

# The polar Jacobian's pattern is fixed at construction (bus-type agnostic) and refactored a few
# times per solve, so skip KLU's per-refactor structural compare (about 20 us at 10k buses).
# With control rows the KLU factor is one block, so that the gains can read its factors.
_polar_jacobian_cache(::PNM.KLUSolver, A::SparseMatrixCSC{Float64}, data) =
    PNM.KLULinSolveCache(
        A; snapshot_values = false, check_pattern = false, btf = !_has_control_rows(data))
_polar_jacobian_cache(backend::PNM.LinearSolverType, A::SparseMatrixCSC{Float64}, data) =
    make_linear_solver_cache(backend, A)

"""Adapter: PowerFlows historically calls `solve_w_refinement(cache, A, b, eps)`
with a step-tolerance `eps`. Map onto PNM's residual-based refined solve."""
function solve_w_refinement(
    cache::PNM.LinearSolverCache,
    A::SparseMatrixCSC{Float64},
    b::Vector{Float64},
    refinement_eps::Float64,
)
    return PNM.solve_w_refinement(cache, A, b; tol = refinement_eps)
end

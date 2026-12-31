# Linear-solver backend selection for PowerFlows. PowerNetworkMatrices (PNM) holds the
# factorizations, their elimination orders and the backend rules. PowerFlows calls PNM's
# `factor!`, `solve!`, `remember_order!`, `start_sequence!` and `worker_cache` directly.

"""Supertype for the polar NR/TR reuse cache (`PolarNRCache`, `power_flow_method.jl`).
Exists so `PowerFlowData` can type its `polar_nr_cache` slot as a two-member union:
the concrete type cannot be referenced there because of the construction cycle
`PolarNRCache → ACPowerFlowResidual → PowerFlowData`."""
abstract type AbstractNRCache end

"""Resolve the linear-solver backend for `name`, or for the platform default when `name` is
`nothing`. PNM throws when the backend does not work on this computer. `"Dense"` is rejected:
PowerFlows has no solver cache for it."""
resolve_linear_solver_backend(::Nothing) = PNM.linear_solver_backend()

function resolve_linear_solver_backend(name::AbstractString)
    name == "Dense" && throw(
        ArgumentError(
            "linear_solver=\"Dense\" is not supported: PowerFlows has no DC linear " *
            "solver cache for it. Accepted backends are \"KLU\", \"AppleAccelerateLU\" " *
            "(macOS only), and \"MKLPardiso\" (x86_64 only, needs `import Pardiso`).",
        ),
    )
    return PNM.linear_solver_backend(name)
end

"""Half-solve workspace of one Newton cache, with the factor that it reads. Each vector holds
zero entries or one entry. Each Newton cache owns one, so parallel workers do not share it."""
struct ControlHalfSolves
    factor::Vector{PNM.LinearSolverCache}
    solves::Vector{PNM.HalfSolves{J_INDEX_TYPE}}
end

ControlHalfSolves() = ControlHalfSolves(
    PNM.LinearSolverCache[], PNM.HalfSolves{J_INDEX_TYPE}[])

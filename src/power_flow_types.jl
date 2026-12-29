"""An abstract supertype for all types of power flows.
Subtypes: [`AbstractACPowerFlow`](@ref), [`AbstractDCPowerFlow`](@ref), and
[`PSSEExportPowerFlow`](@ref). The last isn't a power flow in the usual sense, but it is 
implemented that way (with writing the export file as solving the power flow) for interface reasons."""
abstract type PowerFlowEvaluationModel end

"""An abstract supertype for all AC power flow solver/step strategies.
Subtypes: [`NewtonRaphsonACPowerFlow`](@ref), [`TrustRegionACPowerFlow`](@ref),
[`LevenbergMarquardtACPowerFlow`](@ref), [`RobustHomotopyPowerFlow`](@ref), and
[`GradientDescentACPowerFlow`](@ref).

The solver is orthogonal to the formulation; see [`AbstractACPowerFlow`](@ref),
[`ACPolarPowerFlow`](@ref), [`ACRectangularPowerFlow`](@ref).
"""
abstract type ACPowerFlowSolverType end

"""An abstract supertype for AC power flow evaluation models, parametrized by the
solver type `S <: ACPowerFlowSolverType`. Concrete subtypes select the *formulation*:
[`ACPolarPowerFlow`](@ref) uses the polar voltage state; a rectangular
formulation is provided separately. The solver and the
formulation are orthogonal."""
abstract type AbstractACPowerFlow{S <: ACPowerFlowSolverType} <: PowerFlowEvaluationModel end

"""An abstract supertype for the persistent per-solve caches stored in
`PowerFlowData.solver_cache[]`. Concrete subtypes ([`DCSolverCache`](@ref) for the DC/PTDF path,
`FastDecoupledCache` for the polar fast-decoupled solver) are type-disjoint, so the slot's type
discriminates which path populated it — no sentinel tag is needed and a cross-use is a plain
`MethodError` rather than a silent reuse."""
abstract type SolverCache end

"""The elimination order of one Jacobian structure. PNM holds the order in `cache`, a
linear-solver cache that never factors: each solver cache is its `PNM.worker_cache`.
[`_plan_at_solved!`](@ref) makes the order once, after the first converged serial step, on the
bus types the step started with (`bus_types`). An untried source has no bus types. `cache` and
`backend` are `nothing` without an order: untried, or a singular Jacobian."""
struct OrderSource
    bus_types::Vector{PSY.ACBusTypes.Value}
    backend::Union{Nothing, PNM.LinearSolverType}
    cache::Union{Nothing, PNM.LinearSolverCache}
end

OrderSource() = OrderSource(PSY.ACBusTypes.Value[], nothing, nothing)

_tried(order::OrderSource) = !isempty(order.bus_types)

"""Memoized AC-Jacobian sparse structure, stored in its OWN `PowerFlowData` field (not the shared
`solver_cache` slot): the NR/TR AC Jacobian and a [`SolverCache`](@ref) can both be live in one
solve — e.g. a FastDecoupled solve that hands off to NR uses a `FastDecoupledCache` *and* this
structure — so the two must not contend for a single slot. Cache key is the distributed-slack
slots the Ybus pattern lacks (`_extra_slack_slots`); see `_get_or_build_jacobian_structure`.
`matrix` and `area_data` are what the structure was built from, for the pattern check of
[`_inherit_jacobian_structure!`](@ref). `order` is the [`OrderSource`](@ref) of every polar NR
cache built on `structure`."""
struct ACJacobianStructureCache
    matrix::PNM.AC_Ybus_Matrix
    slack_slots::Vector{Tuple{Int, Int}}
    structure::SparseMatrixCSC{Float64, J_INDEX_TYPE}
    area_data::AreaInterchangeData
    order::OrderSource
end

# Centralized so the multi-line warning text can't drift between the two
# formulation constructors.
function _validate_slack_distribution_settings(
    distribute_slack_proportional_to_headroom::Bool,
    generator_slack_participation_factors,
    time_steps::Int,
)
    if distribute_slack_proportional_to_headroom &&
       !isnothing(generator_slack_participation_factors)
        error(
            "Cannot use both distribute_slack_proportional_to_headroom and generator_slack_participation_factors.",
        )
    end
    # This scenario can be handled fine from PSI, we just don't handle it in PF alone.
    if distribute_slack_proportional_to_headroom && time_steps > 1
        @warn(
            "distribute_slack_proportional_to_headroom with multiple time steps: " *
            "headroom (Pmax - Pset) is computed once from system data and applied " *
            "to all time steps. Time-varying active power limits and generator " *
            "setpoints are not supported.",
        )
    end
    return
end

# The fast-decoupled `FDDecoupled` variant (classic B′/B″ half-iterations) is polar-only — its
# half-steps don't span the rectangular/mixed state. Rejected at construction on the non-polar
# formulations so the misconfiguration fails immediately with a descriptive message. `FDDecoupled`
# and `FastDecoupledACPowerFlow` are defined later in this file; the reference resolves at call time.
function _reject_fd_decoupled_on_nonpolar(
    ::Type{ACSolver},
    formulation::String,
) where {
    ACSolver <: ACPowerFlowSolverType,
}
    if ACSolver <: FastDecoupledACPowerFlow{FDDecoupled}
        throw(
            ArgumentError(
                "$(ACSolver) is not supported by $(formulation): the FDDecoupled variant " *
                "(classic B′/B″ half-iterations) is polar-only. Use " *
                "FastDecoupledACPowerFlow{FDFixedJacobian, …} on this formulation, or run " *
                "FDDecoupled on ACPolarPowerFlow.",
            ),
        )
    end
    return
end

function _validate_n_threads(n_threads::Int)
    n_threads >= 1 || throw(ArgumentError("n_threads must be >= 1, got $n_threads."))
    return
end

# Every formulation and solver supports threads. The backend must be safe under concurrent
# factorization.
function _validate_threading_settings(params::SolutionParameters)
    _validate_n_threads(params.n_threads)
    params.n_threads == 1 && return
    _check_concurrent_factorization(resolve_linear_solver_backend(params.linear_solver))
    return
end

# Validated for NR/TR/LM/FastDecoupled: LM feeds the augmented rows through its
# normal-equations residual; FDFixedJacobian carries the border in the frozen augmented
# Jacobian; FDDecoupled corrects the tail via the bordered-Schur substep
# (`_fd_area_substep!`). Gradient Descent has no natural home for the border;
# RobustHomotopy is incompatible (its Hessian lacks exact curvature for the tie terms).
# Centralized so the formulation constructors cannot drift; the solver types are defined
# later in this file — references resolve at call time. Multi-period is allowed.
# Returns the (possibly floored) interchange_tolerance.
function _validate_area_interchange_settings(
    ::Type{ACSolver},
    net_interchange_control::Bool,
    interchange_tolerance::Float64,
) where {ACSolver <: ACPowerFlowSolverType}
    net_interchange_control || return interchange_tolerance
    if !(
        ACSolver <:
        Union{
            NewtonRaphsonACPowerFlow,
            TrustRegionACPowerFlow,
            LevenbergMarquardtACPowerFlow,
            FastDecoupledACPowerFlow,
        }
    )
        throw(
            ArgumentError(
                "net_interchange_control=true requires a NewtonRaphsonACPowerFlow, " *
                "TrustRegionACPowerFlow, LevenbergMarquardtACPowerFlow, " *
                "or FastDecoupledACPowerFlow solver; got " *
                "$(ACSolver). RobustHomotopyPowerFlow and GradientDescentACPowerFlow " *
                "are not supported.",
            ),
        )
    end
    if interchange_tolerance <= 0
        @warn(
            "interchange_tolerance=$(interchange_tolerance) is non-positive; flooring to " *
            "MIN_INTERCHANGE_TOLERANCE=$(MIN_INTERCHANGE_TOLERANCE).",
        )
        return MIN_INTERCHANGE_TOLERANCE
    end
    return interchange_tolerance
end

# Area interchange control is polar-only: reject immediately on the non-polar
# formulations regardless of solver. Centralized so the rejection message can't drift.
function _reject_area_interchange_on_nonpolar(
    net_interchange_control::Bool,
    formulation::String,
)
    net_interchange_control || return
    throw(
        ArgumentError(
            "net_interchange_control=true is not supported by $(formulation): Phase 1 " *
            "of area interchange control is polar-only. Use ACPolarPowerFlow.",
        ),
    )
end

"""
    NewtonRaphsonACPowerFlow <: ACPowerFlowSolverType

An [`ACPowerFlowSolverType`](@ref) corresponding to a basic Newton-Raphson iterative method.
The Newton step is taken verbatim at each iteration: no line search is performed.

Iwamoto step control can be enabled via `SolutionParameters(; iwamoto = true)` in
[`ACPowerFlow`](@ref). When enabled, each iteration checks whether the full Newton step
reduces the residual norm. If it does, the full step is accepted (overhead: 3 dot products).
If not, an optimal damping multiplier `μ` is computed by solving a cubic and the step
`x += μ·Δx` is applied instead, preventing divergence on ill-conditioned or
poorly-initialized systems.

Based on: Iwamoto & Tamura, "A Load Flow Calculation Method for Ill-Conditioned Power
Systems," IEEE Trans. PAS, 1981.

See also: [`ACPowerFlow`](@ref).
"""
struct NewtonRaphsonACPowerFlow <: ACPowerFlowSolverType end

"""
    TrustRegionACPowerFlow <: ACPowerFlowSolverType

An [`ACPowerFlowSolverType`](@ref) corresponding to the [Powell dogleg](https://en.wikipedia.org/wiki/Powell%27s_dog_leg_method) iterative method. 
This is a bit more robust than the basic Newton-Raphson method and comparably lightweight.

See also: [`ACPowerFlow`](@ref).
"""
struct TrustRegionACPowerFlow <: ACPowerFlowSolverType end

# Device control is validated for NR/TR/LM inner solvers (FD reuses stale B′/B″
# after tap moves; GD/Homotopy are unvalidated). The three formulation constructors
# call this, so they cannot drift.
_validate_device_control(::LockedControl, ::Type{<:ACPowerFlowSolverType}) = nothing
function _validate_device_control(
    ::DeviceControlMode,
    ::Type{ACSolver},
) where {ACSolver <: ACPowerFlowSolverType}
    return _require_control_solver(ACSolver)
end

_require_control_solver(::Type{NewtonRaphsonACPowerFlow}) = nothing
_require_control_solver(::Type{TrustRegionACPowerFlow}) = nothing
function _require_control_solver(::Type{ACSolver}) where {ACSolver <: ACPowerFlowSolverType}
    throw(
        ArgumentError(
            "device_control requires a NewtonRaphsonACPowerFlow, " *
            "TrustRegionACPowerFlow, or LevenbergMarquardtACPowerFlow solver; " *
            "got $(ACSolver). Other solvers are not " *
            "validated as control inner solvers (FastDecoupled would reuse " *
            "stale B′/B″ factorizations after tap moves). Use one of these solvers, or " *
            "give device_control = LockedControl().",
        ),
    )
end

"""
    LevenbergMarquardtACPowerFlow <: ACPowerFlowSolverType

An [`ACPowerFlowSolverType`](@ref) corresponding to the [Levenberg-Marquardt](https://en.wikipedia.org/wiki/Levenberg–Marquardt_algorithm) iterative method.
This is more robust than the basic Newton-Raphson method, but also more computationally
intensive. Due to the difficulty of tuning meta parameters, this method may occasionally
fail to converge where other methods would succeed.

Works with both the polar ([`ACPolarPowerFlow`](@ref)) and rectangular
([`ACRectangularPowerFlow`](@ref)) formulations.

Marquardt diagonal column scaling (`√λ·D` damping instead of `√λ·I`) can be
toggled via the `marquardt_scaling` keyword on the formulation constructor
(e.g. `ACRectangularPowerFlow(; marquardt_scaling = true|false)`), which is
folded into the stored `SolutionParameters`. Left unset, each formulation
constructor resolves its own default via `_default_marquardt_scaling`: **on**
for [`ACRectangularPowerFlow`](@ref) — whose state columns `(e, f, P_net, Q_net)`
are differently scaled, so identity damping is ill-conditioned — and **off**
for [`ACPolarPowerFlow`](@ref)/[`ACMixedPowerFlow`](@ref), leaving those
solvers numerically unchanged.

See also: [`ACPowerFlow`](@ref).
"""
struct LevenbergMarquardtACPowerFlow <: ACPowerFlowSolverType end

_validate_device_control(::ContinuousControl, ::Type{LevenbergMarquardtACPowerFlow}) =
    nothing
_validate_device_control(::DiscreteControl, ::Type{LevenbergMarquardtACPowerFlow}) =
    nothing

"""
    RobustHomotopyPowerFlow <: ACPowerFlowSolverType

An [`ACPowerFlowSolverType`](@ref) corresponding to a homotopy iterative method, based on the
paper [\"Improving the robustness of Newton-based power flow methods to cope with poor
initial points\"](https://ieeexplore.ieee.org/document/6666905). This is significantly more
robust than Newton-Raphson, but also slower by an order of magnitude or two.

See also: [`ACPowerFlow`](@ref).
"""
struct RobustHomotopyPowerFlow <: ACPowerFlowSolverType end

"""Abstract supertype for the [`FastDecoupledACPowerFlow`](@ref) iteration variants
([`FDDecoupled`](@ref), [`FDFixedJacobian`](@ref)). Carried as the first type parameter of the
solver so the iteration scheme is selected by multiple dispatch rather than a runtime flag."""
abstract type FDVariant end

"""Classic fast-decoupled variant: constant B′/B″ half-iterations.
Polar formulation only. See [`FDVariant`](@ref), [`FastDecoupledACPowerFlow`](@ref)."""
struct FDDecoupled <: FDVariant end

"""Frozen-Jacobian ("dishonest Newton") variant: the full per-formulation Jacobian is factored
once at `x0` and reused every iteration. Works with all three AC formulations.
See [`FDVariant`](@ref), [`FastDecoupledACPowerFlow`](@ref)."""
struct FDFixedJacobian <: FDVariant end

"""Abstract supertype for the B′/B″ construction scheme of the [`FDDecoupled`](@ref) variant
([`FDSchemeXB`](@ref), [`FDSchemeBX`](@ref)). Carried as the second type parameter of
[`FastDecoupledACPowerFlow`](@ref) and dispatched on during matrix assembly. Only meaningful for
[`FDDecoupled`](@ref)."""
abstract type FDScheme end

"""`XB` scheme: B′ neglects branch resistance, B″ keeps it. See [`FDScheme`](@ref)."""
struct FDSchemeXB <: FDScheme end

"""`BX` scheme: B″ neglects branch resistance, B′ keeps it. See [`FDScheme`](@ref)."""
struct FDSchemeBX <: FDScheme end

"""
    FastDecoupledACPowerFlow{V<:FDVariant, S<:FDScheme} <: ACPowerFlowSolverType
    FastDecoupledACPowerFlow  (bare: per-formulation defaults)

An [`ACPowerFlowSolverType`](@ref) implementing fixed-slope decoupled Newton-Raphson (the classic
fast decoupled power flow). Constant approximate
Jacobian factor(s) are built once and reused across all iterations *and* time steps, while the
exact mismatches are evaluated every iteration. This trades the quadratic convergence rate of
Newton-Raphson for a linear rate at a fraction of the per-iteration cost — ideal for repeated
solves, contingency screening, and as a cheap initializer for the exact-Newton family.

Works with all three AC formulations ([`ACPolarPowerFlow`](@ref),
[`ACRectangularPowerFlow`](@ref), [`ACMixedPowerFlow`](@ref)).

# Type parameters (the iteration options)
- `V <: FDVariant`: [`FDDecoupled`](@ref) (classic B′/B″ half-iterations; polar only) or
    [`FDFixedJacobian`](@ref) (frozen full-formulation Jacobian; all formulations). When the bare
    `FastDecoupledACPowerFlow` is used, the variant defaults per formulation: `FDDecoupled` for
    polar, `FDFixedJacobian` for rectangular/mixed.
- `S <: FDScheme`: B′/B″ scheme, [`FDSchemeXB`](@ref) (default) or [`FDSchemeBX`](@ref). Only
    meaningful for the [`FDDecoupled`](@ref) variant.

```julia
ACPowerFlow{FastDecoupledACPowerFlow}()                                   # per-formulation defaults
ACPowerFlow{FastDecoupledACPowerFlow{FDDecoupled, FDSchemeBX}}()          # explicit variant + scheme
ACRectangularPowerFlow{FastDecoupledACPowerFlow{FDFixedJacobian, FDSchemeXB}}()
```

# Settings (via `solution_parameters` and/or call kwargs)
- `handoff_solver`: [`NoHandoff`](@ref) (pure FD; default) or [`NewtonRaphsonACPowerFlow`](@ref) /
    [`TrustRegionACPowerFlow`](@ref) / [`LevenbergMarquardtACPowerFlow`](@ref) for final
    refinement to `tol`.
- `handoff_tol::Float64`: FD-stage exit ∞-norm when a handoff solver is configured.

See also: [`ACPowerFlow`](@ref), [`NewtonRaphsonACPowerFlow`](@ref).
"""
struct FastDecoupledACPowerFlow{V <: FDVariant, S <: FDScheme} <: ACPowerFlowSolverType end

"""The `SolutionParameters` `maxIterations` default for `ACSolver`, resolved by the
formulation constructors when the caller leaves it at `UNSET_MAX_ITERATIONS`."""
_default_max_iterations(::Type{<:ACPowerFlowSolverType}) = DEFAULT_NR_MAX_ITER
_default_max_iterations(::Type{<:FastDecoupledACPowerFlow}) = DEFAULT_FD_MAX_ITER

"""`params.maxIterations`, resolving `UNSET_MAX_ITERATIONS` to `ACSolver`'s default. An
explicit value is kept as-is."""
function _resolved_max_iterations(
    params::SolutionParameters,
    ::Type{ACSolver},
) where {ACSolver <: ACPowerFlowSolverType}
    params.maxIterations == UNSET_MAX_ITERATIONS || return params.maxIterations
    return _default_max_iterations(ACSolver)
end

"""The `SolutionParameters` `tol` default for formulation `F`, solver `ACSolver` and handoff
solver `handoff`. The formulation constructors use it when the caller leaves `tol` at
`UNSET_TOL`. The methods for pure B′/B″ fast decoupled are in fast_decoupled_method.jl."""
_default_tol(::Type, ::Type{<:ACPowerFlowSolverType}, ::Type) = DEFAULT_NR_TOL

"""Return `params.tol`. If it is `UNSET_TOL`, return the default of `F` and `ACSolver`."""
function _resolved_tol(
    params::SolutionParameters,
    ::Type{F},
    ::Type{ACSolver},
) where {F <: AbstractACPowerFlow, ACSolver <: ACPowerFlowSolverType}
    params.tol == UNSET_TOL || return params.tol
    return _default_tol(F, ACSolver, params.handoff_solver)
end

"""Return `params` with the defaults of formulation `F` and solver `ACSolver` for
`marquardt_scaling`, `maxIterations` and `tol`. An explicit `marquardt_scaling` stays."""
function _resolve_solver_defaults(
    params::SolutionParameters,
    ::Type{F},
    ::Type{ACSolver},
    marquardt_scaling::Union{Nothing, Bool},
) where {F <: AbstractACPowerFlow, ACSolver <: ACPowerFlowSolverType}
    return _override(
        params;
        marquardt_scaling = something(marquardt_scaling, _default_marquardt_scaling(F)),
        maxIterations = _resolved_max_iterations(params, ACSolver),
        tol = _resolved_tol(params, F, ACSolver),
    )
end

"""Alias for the classic decoupled fast power flow with the XB scheme,
[`FastDecoupledACPowerFlow`](@ref)`{`[`FDDecoupled`](@ref)`, `[`FDSchemeXB`](@ref)`}`. Use as a
solver type parameter, e.g. `ACPowerFlow{FastDecoupledXB}()`."""
const FastDecoupledXB = FastDecoupledACPowerFlow{FDDecoupled, FDSchemeXB}

"""Alias for the frozen-Jacobian fast decoupled power flow,
[`FastDecoupledACPowerFlow`](@ref)`{`[`FDFixedJacobian`](@ref)`, `[`FDSchemeXB`](@ref)`}` (the
scheme is nominal — the fixed-Jacobian variant builds no B′/B″). Works on all three formulations,
e.g. `ACRectangularPowerFlow{FastDecoupledFixed}()`."""
const FastDecoupledFixed = FastDecoupledACPowerFlow{FDFixedJacobian, FDSchemeXB}

"""
    GeneralizedAdmittanceACPowerFlow <: ACPowerFlowSolverType

Sparse generalized-admittance (PFPD) AC power flow: loads and generators are fixed shunts in the
non-slack admittance block and corrective nodal currents restore the exact power and PV
constraints by fixed-point iteration, reusing factorizations of `Yℓℓ` and its PQ block.
The `linear_solver` setting selects the backend: KLU, AppleAccelerateLU, or MKLPardiso.
The iteration is Anderson-accelerated, starts from stiffened PV shunts, and refreshes the shunts
from the current iterate as the mismatch falls, which makes it robust from a flat start.
Polar only. Supports `handoff_solver` ([`NewtonRaphsonACPowerFlow`](@ref),
[`TrustRegionACPowerFlow`](@ref), [`LevenbergMarquardtACPowerFlow`](@ref)) and `handoff_tol`.
Does not support reactive-power limits, distributed slack, discrete control, or area interchange.

Based on: Artoisenet & Verstraete, arXiv:2609.14132, 2026.
"""
struct GeneralizedAdmittanceACPowerFlow <: ACPowerFlowSolverType end

_default_max_iterations(::Type{GeneralizedAdmittanceACPowerFlow}) = DEFAULT_GA_MAX_ITER

_validate_solver_specific_settings(::Type{<:ACPowerFlowSolverType}, ::SolutionParameters,
    ::Any, ::Bool) = nothing

_solver_type(::AbstractACPowerFlow{S}) where {S <: ACPowerFlowSolverType} = S

_validate_q_limits_supported(::Type{<:ACPowerFlowSolverType}, ::Bool) = nothing

function _validate_q_limits_supported(::Type{GeneralizedAdmittanceACPowerFlow}, check::Bool)
    if check
        throw(
            ArgumentError(
                "GeneralizedAdmittanceACPowerFlow does not support check_reactive_power_limits=true " *
                "yet."),
        )
    end
    return
end

_reject_low_voltage_loads(::StrictConstantPower) = nothing
_reject_low_voltage_loads(m::ThresholdLoadModel) = throw(
    ArgumentError(
        "GeneralizedAdmittanceACPowerFlow does not support $(nameof(typeof(m))): its fixed point " *
        "reads the nominal loads. Use another solver, or set " *
        "SolutionParameters(; low_voltage_load_model = StrictConstantPower()).",
    ),
)

function _validate_solver_specific_settings(::Type{GeneralizedAdmittanceACPowerFlow},
    params::SolutionParameters, generator_slack_participation_factors,
    distribute_slack_proportional_to_headroom::Bool)
    _validate_q_limits_supported(
        GeneralizedAdmittanceACPowerFlow, params.check_reactive_power_limits)
    _reject_low_voltage_loads(params.low_voltage_load_model)
    if !isnothing(generator_slack_participation_factors) ||
       distribute_slack_proportional_to_headroom
        throw(
            ArgumentError(
                "GeneralizedAdmittanceACPowerFlow does not support distributed slack yet.",
            ),
        )
    end
    return
end

"""
    ACPowerFlow{ACSolver}(; kwargs...) where {ACSolver <: ACPowerFlowSolverType}
    ACPowerFlow(; kwargs...)

An evaluation model for a standard
[AC power flow](https://en.wikipedia.org/wiki/Power-flow_study#Power-flow_problem_formulation)
with the specified solver type.

# Arguments
- `ACSolver` (type parameter): The AC iterative solver tag, a subtype of [`ACPowerFlowSolverType`](@ref)
    (for example [`NewtonRaphsonACPowerFlow`](@ref), [`TrustRegionACPowerFlow`](@ref),
    [`LevenbergMarquardtACPowerFlow`](@ref), or [`RobustHomotopyPowerFlow`](@ref)).
    If not specified, defaults to [`NewtonRaphsonACPowerFlow`](@ref).
- `check_reactive_power_limits::Bool`: Whether to check reactive power limits during the power flow solution.
    Default is `false`.
- `q_limit_violation::QLimitViolationPolicy`: What to do when a generator Q is outside its limits
    after the final Q-limit solve. Two kinds count: a PV bus with Q outside its limits, and a held bus on the wrong side of its voltage setpoint. The REF bus is not checked. Default is [`WarnViolation`](@ref).
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: An optional exporter for the power flow results.
    If not `nothing`, it should be a [`PSSEExportPowerFlow`](@ref). Default is `nothing`.
- `calculate_loss_factors::Bool`: Whether to calculate loss factors during the power flow solution.
    Default is `false`.
- `calculate_voltage_stability_factors::Bool`: Whether to calculate voltage stability factors.
    Default is `false`.
- `generator_slack_participation_factors`: An optional parameter that specifies the participation
    factors for generator slack in the power flow solution. If `nothing`, all slack is picked up by
    the reference bus. If a `Dict{Tuple{DataType, String}, Float64}`, it should map
    `(component_type, component_name)` tuples to participation factors. If a `Vector` of such
    dictionaries, different participation factors can be used for different time steps. Default is `nothing`.
- `dc_warm_start::Bool`: Whether to factor the DC ABA matrix when `PowerFlowData` is built. A
    bad start always runs the DC stage, with this setting or not: a cold start (no converged
    earlier time step) takes the flat-start magnitudes (PV and REF at their setpoints, PQ at the
    mean setpoint of the island) and the DC angles, and a warm start with a large residual tries
    both. Without the stored factor, the stage factors the ABA for that solve. Default is `true`.
- `flat_start_stage::FlatStartStage`: The stage that runs to `handoff_tol` after the DC angles of
    a flat start, when the mismatch exceeds it. [`FlatStartStage`](@ref)`.GA` is a
    [`GeneralizedAdmittanceACPowerFlow`](@ref) stage, which helps large systems whose flat start
    fails. `FDNR` is a fast decoupled (XB) stage. A stage other than `NONE` implies
    `dc_warm_start`. With device control, each time step then also solves first with only the FACTS
    devices free (see `device_control`). Default is `FlatStartStage.NONE`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Network reductions to apply.
    Default is an empty vector. A `PNM.ZeroImpedanceBranchReduction` placed here is routed to
    PNM's dedicated zero-impedance step; set its `resistance_tolerance` to also merge
    near-zero-impedance branches that carry a tiny nonzero resistance (PSS/E-style).
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters, and with `net_interchange_control` both ends of each in-service
    AC branch that joins two areas. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Number of time steps to solve. Default is `1`.
- `time_step_names::Vector{String}`: Names for each time step. Default is an empty vector.
- `correct_bustypes::Bool`: Whether to automatically correct bus types based on available generation.
    Default is `false`.
- `device_control::DeviceControlMode`: How the solve treats controllable devices:
    [`LockedControl`](@ref), [`ContinuousControl`](@ref) or [`DiscreteControl`](@ref).
    Default is `LockedControl()`. A time step can solve in two stages: first with only the FACTS
    devices free and the taps, phase shifters and switched shunts at their data settings, then
    with all devices from that result. With a `flat_start_stage` the two stages run first. Otherwise
    they run only when the solve fails, before any area interchange is relaxed. A further attempt
    takes the gain of a shunt or FACTS device as positive.
- `net_interchange_control::Bool`: Whether to embed PSS/E-style per-area net-interchange
    control in the AC solve (polar formulation; NR/TR/LM/FastDecoupled solvers).
    Default is `false`.
- `interchange_tolerance::Float64`: PTOL analogue (pu); used for validation and reporting only —
    the embedded formulation targets each area's PDES exactly. Non-positive values are floored to
    `MIN_INTERCHANGE_TOLERANCE` with a warning. Default is `DEFAULT_INTERCHANGE_TOLERANCE`.
- `tie_definition::TieDefinition`: How area ties are identified. [`LinesOnly`](@ref)
    (PSS/E control code 1) counts tie flows; [`LinesAndLoads`](@ref) (control code 2) also
    counts each area's `out_of_area_loads`. Default is `LinesOnly()`.
- `solution_parameters::SolutionParameters`: The solve parameters — convergence targets,
    step-control limits, network controls and the linear-solver backend. Also the home of
    `check_reactive_power_limits`, `dc_warm_start`, `device_control`,
    `net_interchange_control`, `interchange_tolerance` and `tie_definition`, which remain
    accepted as keywords here and are folded into the stored parameters.
"""
struct ACPolarPowerFlow{ACSolver <: ACPowerFlowSolverType} <: AbstractACPowerFlow{ACSolver}
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    calculate_loss_factors::Bool
    calculate_voltage_stability_factors::Bool
    log_solver_diagnostics::Bool
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    flat_start_stage::FlatStartStage.Value
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
    solution_parameters::SolutionParameters
end

"""
    ACPowerFlow{ACSolver}(
        check_reactive_power_limits::Bool = false,
        exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
        calculate_loss_factors::Bool = false,
        generator_slack_participation_factors::Union{
            Nothing,
            Dict{Tuple{DataType, String}, Float64},
            Vector{Dict{Tuple{DataType, String}, Float64}},
        } = nothing,
    ) where {ACSolver <: ACPowerFlowSolverType}

An evaluation model for a standard 
[AC power flow](https://en.wikipedia.org/wiki/Power-flow_study#Power-flow_problem_formulation) 
with the specified solver type.


# Arguments
- `ACSolver` (type parameter): The AC iterative solver tag, a subtype of [`ACPowerFlowSolverType`](@ref)
    (for example [`NewtonRaphsonACPowerFlow`](@ref) or [`TrustRegionACPowerFlow`](@ref)).
    Default is [`NewtonRaphsonACPowerFlow`](@ref).
- `check_reactive_power_limits::Bool`: Whether to check reactive power limits during the power flow solution.
    Default is `false`.
- `q_limit_violation::QLimitViolationPolicy`: What to do when a generator Q is outside its limits
    after the final Q-limit solve. Two kinds count: a PV bus with Q outside its limits, and a held bus on the wrong side of its voltage setpoint. The REF bus is not checked. Default is [`WarnViolation`](@ref).
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: An optional exporter for the power flow results. 
    If not `nothing`, it should be a [`PSSEExportPowerFlow`](@ref).
- `calculate_loss_factors::Bool`: Whether to calculate loss factors during the power flow solution.
    Default is `false`.
- `generator_slack_participation_factors::Union{Nothing, Dict{Tuple{DataType, String}, Float64}, Vector{Dict{Tuple{DataType, String}, Float64}}}`:
    An optional parameter that specifies the participation factors for generator slack in the power flow solution.
    If `nothing`, all slack is picked up by the reference bus. If a `Dict`, it should map `(component_type, component_name)`
    tuples to participation factors. If a `Vector`, it should contain multiple such dictionaries, 
    allowing for different participation factors for different time steps.
"""
function ACPolarPowerFlow{ACSolver}(;
    check_reactive_power_limits::Union{Nothing, Bool} = nothing,
    q_limit_violation::Union{Nothing, QLimitViolationPolicy} = nothing,
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    calculate_loss_factors::Bool = false,
    calculate_voltage_stability_factors::Bool = false,
    log_solver_diagnostics::Bool = false,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    dc_warm_start::Union{Nothing, Bool} = nothing,
    flat_start_stage::FlatStartStage.Value = FlatStartStage.NONE,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
    device_control::Union{Nothing, DeviceControlMode} = nothing,
    net_interchange_control::Union{Nothing, Bool} = nothing,
    interchange_tolerance::Union{Nothing, Float64} = nothing,
    tie_definition::Union{Nothing, TieDefinition} = nothing,
    marquardt_scaling::Union{Nothing, Bool} = nothing,
    solution_parameters::SolutionParameters = SolutionParameters(),
) where {ACSolver <: ACPowerFlowSolverType}
    if calculate_loss_factors && ACSolver == LevenbergMarquardtACPowerFlow
        error("Loss factor calculation is not supported by the Levenberg-Marquardt solver.")
    end
    params = _apply_legacy_kwargs(
        solution_parameters;
        check_reactive_power_limits,
        q_limit_violation,
        dc_warm_start,
        device_control,
        net_interchange_control,
        interchange_tolerance,
        tie_definition,
    )
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    _validate_device_control(params.device_control, ACSolver)
    _validate_solver_specific_settings(
        ACSolver,
        params,
        generator_slack_participation_factors,
        distribute_slack_proportional_to_headroom,
    )
    _validate_threading_settings(params)
    # Returns the possibly-floored tolerance, so the stored parameters carry the value the
    # solve will actually use rather than the one the caller asked for.
    params = _override(
        params;
        interchange_tolerance = _validate_area_interchange_settings(
            ACSolver,
            params.net_interchange_control,
            params.interchange_tolerance,
        ),
    )
    params = _resolve_solver_defaults(params, ACPolarPowerFlow, ACSolver, marquardt_scaling)
    return ACPolarPowerFlow{ACSolver}(
        exporter,
        calculate_loss_factors,
        calculate_voltage_stability_factors,
        log_solver_diagnostics,
        generator_slack_participation_factors,
        flat_start_stage,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
        params,
    )
end

# Default constructor: ACPolarPowerFlow() defaults to NewtonRaphsonACPowerFlow solver
ACPolarPowerFlow(; kwargs...) = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; kwargs...)

"""`ACPowerFlow` is an alias for [`ACPolarPowerFlow`](@ref), kept for backward
compatibility with PowerSimulations.jl and external callers. It is a plain type
alias (no deprecation warning); polar remains the default AC formulation."""
const ACPowerFlow = ACPolarPowerFlow

"""The solve parameters attached to an evaluation model. DC models carry no parameters of
their own, so the fallback returns the defaults."""
get_solution_parameters(pf::AbstractACPowerFlow) = pf.solution_parameters
get_solution_parameters(::PowerFlowEvaluationModel) = SolutionParameters()

get_check_reactive_power_limits(pf::PowerFlowEvaluationModel) =
    get_solution_parameters(pf).check_reactive_power_limits
get_q_limit_violation(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).q_limit_violation
get_dc_warm_start(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).dc_warm_start ||
    get_flat_start_stage(pf) != FlatStartStage.NONE
get_distribute_slack_proportional_to_headroom(::PowerFlowEvaluationModel) = false
get_distribute_slack_proportional_to_headroom(pf::AbstractACPowerFlow) =
    pf.distribute_slack_proportional_to_headroom
get_slack_participation_factors(pf::AbstractACPowerFlow) =
    pf.generator_slack_participation_factors
get_network_reductions(pf::AbstractACPowerFlow) = pf.network_reductions
get_irreducible_components(pf::AbstractACPowerFlow) = pf.irreducible_components
get_time_steps(pf::AbstractACPowerFlow) = pf.time_steps
get_time_step_names(pf::AbstractACPowerFlow) = pf.time_step_names
get_correct_bustypes(pf::AbstractACPowerFlow) = pf.correct_bustypes
"""The solver-facing parameters of `pf` as a `NamedTuple`, ready to splat into a solver
call. Call-site keywords override these; see `solve_power_flow!`."""
get_solver_kwargs(pf::PowerFlowEvaluationModel) =
    solver_kwargs(get_solution_parameters(pf))

# Polar-only fields: the other formulations return the default.
get_flat_start_stage(::AbstractACPowerFlow) = FlatStartStage.NONE
get_flat_start_stage(pf::ACPolarPowerFlow) = pf.flat_start_stage
get_calculate_loss_factors(::AbstractACPowerFlow) = false
get_calculate_loss_factors(pf::ACPolarPowerFlow) = pf.calculate_loss_factors
get_calculate_voltage_stability_factors(::AbstractACPowerFlow) = false
get_calculate_voltage_stability_factors(pf::ACPolarPowerFlow) =
    pf.calculate_voltage_stability_factors
# Works on every AC formulation: the diagnostic needs only J (1st derivatives).
get_log_solver_diagnostics(::PowerFlowEvaluationModel) = false
get_log_solver_diagnostics(pf::AbstractACPowerFlow) = pf.log_solver_diagnostics

get_device_control(pf::AbstractACPowerFlow) = get_solution_parameters(pf).device_control
get_device_control(::PowerFlowEvaluationModel) = LockedControl()
get_low_voltage_load_model(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).low_voltage_load_model
get_low_voltage_load_model(::PowerFlowEvaluationModel) = StrictConstantPower()
get_band_target(pf::AbstractACPowerFlow) = get_solution_parameters(pf).band_target

get_net_interchange_control(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).net_interchange_control
get_net_interchange_control(::PowerFlowEvaluationModel) = false
get_interchange_tolerance(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).interchange_tolerance
get_interchange_tolerance(::PowerFlowEvaluationModel) = DEFAULT_INTERCHANGE_TOLERANCE
get_tie_definition(pf::AbstractACPowerFlow) =
    get_solution_parameters(pf).tie_definition
get_tie_definition(::PowerFlowEvaluationModel) = LinesOnly()
get_n_threads(pf::AbstractACPowerFlow) = get_solution_parameters(pf).n_threads

"""
    ACRectangularPowerFlow{ACSolver}(; kwargs...) where {ACSolver <: ACPowerFlowSolverType}
    ACRectangularPowerFlow(; kwargs...)

An evaluation model for the AC power flow solved with the bus power mismatch in
rectangular coordinates (MATPOWER's `newtonpf_S_cart`).

State per bus: PQ and PV `(eᵢ, fᵢ)`, REF `(P_netᵢ, Q_netᵢ)` with `(eᵢ, fᵢ)` fixed.
Rows per bus: PQ and REF `(ΔPᵢ, ΔQᵢ)` with `ΔSᵢ = Vᵢ·conj((Y_bus·V)ᵢ) − S_specᵢ`; PV
`(ΔPᵢ, |Vᵢ|² − V_setᵢ²)`. A PV bus's reactive power is recovered from the converged
voltages. Like the polar form, the rows do not change when all bus angles rotate together,
so Newton converges from a flat start.

`ACSolver` defaults to [`NewtonRaphsonACPowerFlow`](@ref). Supported solvers:
[`NewtonRaphsonACPowerFlow`](@ref), [`TrustRegionACPowerFlow`](@ref), and
[`LevenbergMarquardtACPowerFlow`](@ref). Robust Homotopy, Gradient Descent, and
Generalized Admittance operate on the polar formulation only and are rejected at
construction.

Unlike [`ACPolarPowerFlow`](@ref), this model has no
`calculate_voltage_stability_factors`, `calculate_loss_factors`, or `flat_start_stage`
options — those post-processing/start paths assume the polar state layout and have no
rectangular equivalent.

# Arguments
- `check_reactive_power_limits::Bool`: Default `false`.
- `q_limit_violation::QLimitViolationPolicy`: What to do when a generator Q is outside its limits
    after the final Q-limit solve. Two kinds count: a PV bus with Q outside its limits, and a held bus on the wrong side of its voltage setpoint. The REF bus is not checked. Default is [`WarnViolation`](@ref).
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: Default `nothing`.
- `generator_slack_participation_factors`: Same semantics as
    [`ACPolarPowerFlow`](@ref). Default `nothing`.
- `dc_warm_start::Bool`: Default `true`.
- `distribute_slack_proportional_to_headroom::Bool`: Default `false`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Default empty.
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Default `1`.
- `time_step_names::Vector{String}`: Default empty.
- `correct_bustypes::Bool`: Default `false`.
- `device_control::DeviceControlMode`: Default `LockedControl()`.
- `net_interchange_control::Bool`: Not supported on this formulation (area interchange control is polar-only);
    passing `true` throws `ArgumentError`. Default `false`.
- `solution_parameters::SolutionParameters`: The solve parameters; see
    [`SolutionParameters`](@ref).
"""
struct ACRectangularPowerFlow{ACSolver <: ACPowerFlowSolverType} <:
       AbstractACPowerFlow{ACSolver}
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    log_solver_diagnostics::Bool
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
    solution_parameters::SolutionParameters
end

function ACRectangularPowerFlow{ACSolver}(;
    check_reactive_power_limits::Union{Nothing, Bool} = nothing,
    q_limit_violation::Union{Nothing, QLimitViolationPolicy} = nothing,
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    dc_warm_start::Union{Nothing, Bool} = nothing,
    log_solver_diagnostics::Bool = false,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
    device_control::Union{Nothing, DeviceControlMode} = nothing,
    net_interchange_control::Union{Nothing, Bool} = nothing,
    interchange_tolerance::Union{Nothing, Float64} = nothing,
    tie_definition::Union{Nothing, TieDefinition} = nothing,
    marquardt_scaling::Union{Nothing, Bool} = nothing,
    solution_parameters::SolutionParameters = SolutionParameters(),
) where {ACSolver <: ACPowerFlowSolverType}
    if ACSolver <: Union{
        RobustHomotopyPowerFlow,
        GradientDescentACPowerFlow,
        GeneralizedAdmittanceACPowerFlow,
    }
        throw(
            ArgumentError(
                "$(ACSolver) is not supported by ACRectangularPowerFlow. " *
                "Robust Homotopy, Gradient Descent, and Generalized Admittance operate " *
                "on the polar formulation only. Use ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}, " *
                "{TrustRegionACPowerFlow}, or {LevenbergMarquardtACPowerFlow}, " *
                "or run the solver on ACPolarPowerFlow.",
            ),
        )
    end
    _reject_fd_decoupled_on_nonpolar(ACSolver, "ACRectangularPowerFlow")
    params = _apply_legacy_kwargs(
        solution_parameters;
        check_reactive_power_limits,
        q_limit_violation,
        dc_warm_start,
        device_control,
        net_interchange_control,
        interchange_tolerance,
        tie_definition,
    )
    _reject_area_interchange_on_nonpolar(
        params.net_interchange_control,
        "ACRectangularPowerFlow",
    )
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    _validate_device_control(params.device_control, ACSolver)
    _validate_threading_settings(params)
    params = _resolve_solver_defaults(
        params,
        ACRectangularPowerFlow,
        ACSolver,
        marquardt_scaling,
    )
    return ACRectangularPowerFlow{ACSolver}(
        exporter,
        generator_slack_participation_factors,
        log_solver_diagnostics,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
        params,
    )
end

ACRectangularPowerFlow(; kwargs...) =
    ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(; kwargs...)

"""
    ACMixedPowerFlow{ACSolver}(; kwargs...) where {ACSolver <: ACPowerFlowSolverType}
    ACMixedPowerFlow(; kwargs...)

An evaluation model for the AC power flow solved with the Mixed
Current-Power Balance (MCPB) formulation in rectangular coordinates.

State per bus: PQ `(eᵢ, fᵢ)` with the divided complex current balance
`(I_specᵢ − Y_bus·V)ᵢ / V̄ᵢ`, PV `(eᵢ, fᵢ)` with the real power balance plus
the `|Vᵢ|²` magnitude constraint, REF `(P_genᵢ, Q_genᵢ)` with `(eᵢ, fᵢ)` fixed.
There are 2 variables per bus, so the system size is `2n`.

`ACSolver` defaults to [`NewtonRaphsonACPowerFlow`](@ref). Supported solvers:
[`NewtonRaphsonACPowerFlow`](@ref), [`TrustRegionACPowerFlow`](@ref), and
[`LevenbergMarquardtACPowerFlow`](@ref). Robust Homotopy, Gradient Descent, and
Generalized Admittance are rejected at construction — they operate on the polar
formulation only.

Unlike [`ACPolarPowerFlow`](@ref), this model has no
`calculate_voltage_stability_factors`, `calculate_loss_factors`, or `flat_start_stage`
options — those post-processing/start paths assume the polar state layout and have no
mixed current-power equivalent.

# Arguments
- `check_reactive_power_limits::Bool`: Default `false`.
- `q_limit_violation::QLimitViolationPolicy`: What to do when a generator Q is outside its limits
    after the final Q-limit solve. Two kinds count: a PV bus with Q outside its limits, and a held bus on the wrong side of its voltage setpoint. The REF bus is not checked. Default is [`WarnViolation`](@ref).
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: Default `nothing`.
- `generator_slack_participation_factors`: Same semantics as
    [`ACPolarPowerFlow`](@ref). Default `nothing`.
- `dc_warm_start::Bool`: Default `true`.
- `distribute_slack_proportional_to_headroom::Bool`: Default `false`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Default empty.
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Default `1`.
- `time_step_names::Vector{String}`: Default empty.
- `correct_bustypes::Bool`: Default `false`.
- `device_control::DeviceControlMode`: Default `LockedControl()`.
- `net_interchange_control::Bool`: Not supported on this formulation (area interchange control is polar-only);
    passing `true` throws `ArgumentError`. Default `false`.
- `solution_parameters::SolutionParameters`: The solve parameters; see
    [`SolutionParameters`](@ref).
"""
struct ACMixedPowerFlow{ACSolver <: ACPowerFlowSolverType} <:
       AbstractACPowerFlow{ACSolver}
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    log_solver_diagnostics::Bool
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
    solution_parameters::SolutionParameters
end

function ACMixedPowerFlow{ACSolver}(;
    check_reactive_power_limits::Union{Nothing, Bool} = nothing,
    q_limit_violation::Union{Nothing, QLimitViolationPolicy} = nothing,
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    dc_warm_start::Union{Nothing, Bool} = nothing,
    log_solver_diagnostics::Bool = false,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
    device_control::Union{Nothing, DeviceControlMode} = nothing,
    net_interchange_control::Union{Nothing, Bool} = nothing,
    interchange_tolerance::Union{Nothing, Float64} = nothing,
    tie_definition::Union{Nothing, TieDefinition} = nothing,
    marquardt_scaling::Union{Nothing, Bool} = nothing,
    solution_parameters::SolutionParameters = SolutionParameters(),
) where {ACSolver <: ACPowerFlowSolverType}
    if ACSolver <: Union{
        RobustHomotopyPowerFlow,
        GradientDescentACPowerFlow,
        GeneralizedAdmittanceACPowerFlow,
    }
        throw(
            ArgumentError(
                "$(ACSolver) is not supported by ACMixedPowerFlow. " *
                "Robust Homotopy, Gradient Descent, and Generalized Admittance do not " *
                "operate on the mixed current-power formulation. Use " *
                "ACMixedPowerFlow{NewtonRaphsonACPowerFlow}, " *
                "{TrustRegionACPowerFlow}, or {LevenbergMarquardtACPowerFlow}, " *
                "or run the solver on ACPolarPowerFlow.",
            ),
        )
    end
    _reject_fd_decoupled_on_nonpolar(ACSolver, "ACMixedPowerFlow")
    params = _apply_legacy_kwargs(
        solution_parameters;
        check_reactive_power_limits,
        q_limit_violation,
        dc_warm_start,
        device_control,
        net_interchange_control,
        interchange_tolerance,
        tie_definition,
    )
    _reject_area_interchange_on_nonpolar(
        params.net_interchange_control,
        "ACMixedPowerFlow",
    )
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    _validate_device_control(params.device_control, ACSolver)
    _validate_threading_settings(params)
    params = _resolve_solver_defaults(params, ACMixedPowerFlow, ACSolver, marquardt_scaling)
    return ACMixedPowerFlow{ACSolver}(
        exporter,
        generator_slack_participation_factors,
        log_solver_diagnostics,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
        params,
    )
end

ACMixedPowerFlow(; kwargs...) =
    ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(; kwargs...)

"""An abstract supertype for all DC power flow evaluation models.
Subtypes: [`DCPowerFlow`](@ref), [`PTDFDCPowerFlow`](@ref), and [`vPTDFDCPowerFlow`](@ref)."""
abstract type AbstractDCPowerFlow <: PowerFlowEvaluationModel end

# only make sense for AC power flows, but convenient to have for code reuse reasons.
get_slack_participation_factors(pf::AbstractDCPowerFlow) =
    pf.generator_slack_participation_factors
get_distribute_slack_proportional_to_headroom(pf::AbstractDCPowerFlow) =
    pf.distribute_slack_proportional_to_headroom
get_calculate_loss_factors(::AbstractDCPowerFlow) = false
get_calculate_voltage_stability_factors(::AbstractDCPowerFlow) = false

# Getters for fields shared across DC power flow types
# (slightly duplicative: could create common supertype between AC and DC)
get_network_reductions(pf::AbstractDCPowerFlow) = pf.network_reductions
get_irreducible_components(pf::AbstractDCPowerFlow) = pf.irreducible_components
get_time_steps(pf::AbstractDCPowerFlow) = pf.time_steps
get_time_step_names(pf::AbstractDCPowerFlow) = pf.time_step_names
get_correct_bustypes(pf::AbstractDCPowerFlow) = pf.correct_bustypes

# the exporter field is not used in PowerFlows.jl, only in PowerSimulations.jl,
# which calls flatten_power_flow_evaluation_model then evaluates the two sequentially.
"""
    DCPowerFlow(; kwargs...)

An evaluation model for a standard DC power flow.

This provides a fast approximate solution to the AC power flow problem, by solving for the 
bus voltage angles under some simplifying assumptions (lossless lines, constant voltage 
magnitudes, etc.). Branch flows are then calculated from the voltage angles. For details, see 
[Wikipedia](https://en.wikipedia.org/wiki/Power-flow_study#DC_power_flow)
or section 4 of the [MATPOWER docs](https://matpower.org/docs/MATPOWER-manual-4.1.pdf).

# Arguments
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: An optional exporter for the power flow results.
    If not `nothing`, it should be a [`PSSEExportPowerFlow`](@ref). Default is `nothing`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Network reductions to apply.
    Default is an empty vector. A `PNM.ZeroImpedanceBranchReduction` placed here is routed to
    PNM's dedicated zero-impedance step; set its `resistance_tolerance` to also merge
    near-zero-impedance branches that carry a tiny nonzero resistance (PSS/E-style).
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Number of time steps to solve. Default is `1`.
- `time_step_names::Vector{String}`: Names for each time step. Default is an empty vector.
- `correct_bustypes::Bool`: Whether to automatically correct bus types based on available generation.
    Default is `false`.
- `lossy_flows::Bool`: Controls how branch flows and losses are computed after solving
    for bus angles. When `true`, flows are computed from the full π-model arc admittance
    matrices (`Y_ft`, `Y_tf`), giving asymmetric `P_from_to` and `P_to_from`; losses are
    then `P_from_to + P_to_from` (exact real-power balance). When `false` (default),
    flows are computed from the lossless `BA·θ` formula (symmetric), and losses are
    approximated as `R·P²`.
- `generator_slack_participation_factors`: An optional parameter that specifies the participation
    factors for generator slack in the power flow solution. Same semantics as [`ACPolarPowerFlow`](@ref).
    Default is `nothing`.
- `distribute_slack_proportional_to_headroom::Bool`: Whether to distribute the slack proportional to
    generator headroom. Default is `false`.
"""
struct DCPowerFlow <: AbstractDCPowerFlow
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
    lossy_flows::Bool
end

function DCPowerFlow(;
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
    lossy_flows::Bool = false,
)
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    return DCPowerFlow(
        exporter,
        generator_slack_participation_factors,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
        lossy_flows,
    )
end

"""
    PTDFDCPowerFlow(; kwargs...)

An evaluation model that calculates line flows using the Power Transfer Distribution Factor
Matrix.

This approximates the branch flows in the power grid, under some simplifying
assumptions (lossless lines, constant voltage magnitudes, etc.). In contrast to [`DCPowerFlow`](@ref), 
branch flows are computed directly from bus power injections, without use of the voltage 
angles. See section 4 of the [MATPOWER docs](https://matpower.org/docs/MATPOWER-manual-4.1.pdf) 
for details.

# Arguments
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: An optional exporter for the power flow results.
    If not `nothing`, it should be a [`PSSEExportPowerFlow`](@ref). Default is `nothing`.
- `calculate_loss_factors::Bool`: Whether to calculate DC loss factors after solving.
    Uses the approximation `∂Loss/∂P = 2 · PTDFᵀ · diag(R) · PTDF · P`. Default is `false`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Network reductions to apply.
    Default is an empty vector. A `PNM.ZeroImpedanceBranchReduction` placed here is routed to
    PNM's dedicated zero-impedance step; set its `resistance_tolerance` to also merge
    near-zero-impedance branches that carry a tiny nonzero resistance (PSS/E-style).
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Number of time steps to solve. Default is `1`.
- `time_step_names::Vector{String}`: Names for each time step. Default is an empty vector.
- `correct_bustypes::Bool`: Whether to automatically correct bus types based on available generation.
    Default is `false`.
- `generator_slack_participation_factors`: An optional parameter that specifies the participation
    factors for generator slack in the power flow solution. Same semantics as [`ACPolarPowerFlow`](@ref).
    Default is `nothing`.
- `distribute_slack_proportional_to_headroom::Bool`: Whether to distribute the slack proportional to
    generator headroom. Default is `false`.
"""
struct PTDFDCPowerFlow <: AbstractDCPowerFlow
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    calculate_loss_factors::Bool
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
end

function PTDFDCPowerFlow(;
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    calculate_loss_factors::Bool = false,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
)
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    return PTDFDCPowerFlow(
        exporter,
        calculate_loss_factors,
        generator_slack_participation_factors,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
    )
end

"""
    vPTDFDCPowerFlow(; kwargs...)

An evaluation model that calculates line flows using a virtual Power Transfer Distribution
Factor Matrix.

This is a replacement for the [`PTDFDCPowerFlow`](@ref) for large grids,
where creating and storing the full PTDF matrix would be infeasible or slow. See the
[PowerNetworkMatrices.jl docs](https://sienna-platform.github.io/PowerNetworkMatrices.jl/stable/) for details.

# Arguments
- `exporter::Union{Nothing, PowerFlowEvaluationModel}`: An optional exporter for the power flow results.
    If not `nothing`, it should be a [`PSSEExportPowerFlow`](@ref). Default is `nothing`.
- `calculate_loss_factors::Bool`: Whether to calculate DC loss factors after solving.
    Uses the approximation `∂Loss/∂P = 2 · PTDFᵀ · diag(R) · PTDF · P`. Default is `false`.
- `network_reductions::Vector{PNM.NetworkReduction}`: Network reductions to apply.
    Default is an empty vector. A `PNM.ZeroImpedanceBranchReduction` placed here is routed to
    PNM's dedicated zero-impedance step; set its `resistance_tolerance` to also merge
    near-zero-impedance branches that carry a tiny nonzero resistance (PSS/E-style).
- `irreducible_components::IS.ComponentSelector`: Components whose buses the radial, degree-two
    and zero-impedance reductions keep, such as a shunt or load to be outaged, a bus whose
    voltage is monitored, or a branch to be opened by a later network modification: a branch
    keeps both its ends, so the reductions keep its arc (parallel circuits on the same bus
    pair still share one arc). See `PNM.get_irreducible_bus_numbers` for the buses each
    component type keeps. Those reductions also always keep the AC terminals of VSC lines and
    interconnecting converters. A `PNM.WardReduction` ignores this selection and keeps only
    its study buses, so a selected component outside them is folded into the Ward equivalent.
    Default selects nothing.
- `time_steps::Int`: Number of time steps to solve. Default is `1`.
- `time_step_names::Vector{String}`: Names for each time step. Default is an empty vector.
- `correct_bustypes::Bool`: Whether to automatically correct bus types based on available generation.
    Default is `false`.
- `generator_slack_participation_factors`: An optional parameter that specifies the participation
    factors for generator slack in the power flow solution. Same semantics as [`ACPolarPowerFlow`](@ref).
    Default is `nothing`.
- `distribute_slack_proportional_to_headroom::Bool`: Whether to distribute the slack proportional to
    generator headroom. Default is `false`.
- `n_threads::Int`: Number of workers a caller that parallelizes over this model (e.g. a
    contingency analysis) may use. PowerFlows' own vPTDF solve does not read it. Must be
    `>= 1`. Default is `1`.
- `linear_solver::String`: Name of the sparse linear-solver backend, as for
    [`SolutionParameters`](@ref): it factors the virtual PTDF (`PNM.VirtualPTDF`) and the
    solve's own factorization, and a threaded caller's per-worker cores follow it. Unknown or
    unavailable backends error at construction. Default is the `PowerNetworkMatrices`
    platform default.
"""
struct vPTDFDCPowerFlow <: AbstractDCPowerFlow
    exporter::Union{Nothing, PowerFlowEvaluationModel}
    calculate_loss_factors::Bool
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    }
    distribute_slack_proportional_to_headroom::Bool
    network_reductions::Vector{PNM.NetworkReduction}
    irreducible_components::IS.ComponentSelector
    time_steps::Int
    time_step_names::Vector{String}
    correct_bustypes::Bool
    n_threads::Int
    linear_solver::String
end

function vPTDFDCPowerFlow(;
    exporter::Union{Nothing, PowerFlowEvaluationModel} = nothing,
    calculate_loss_factors::Bool = false,
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
        Vector{Dict{Tuple{DataType, String}, Float64}},
    } = nothing,
    distribute_slack_proportional_to_headroom::Bool = false,
    network_reductions::Vector{PNM.NetworkReduction} = PNM.NetworkReduction[],
    irreducible_components::IS.ComponentSelector = PSY.make_selector(),
    time_steps::Int = 1,
    time_step_names::Vector{String} = String[],
    correct_bustypes::Bool = false,
    n_threads::Int = 1,
    linear_solver::String = PNM._default_linear_solver(),
)
    _validate_slack_distribution_settings(
        distribute_slack_proportional_to_headroom,
        generator_slack_participation_factors,
        time_steps,
    )
    _validate_n_threads(n_threads)
    if linear_solver == "MKLPardiso"
        throw(
            ArgumentError(
                "vPTDFDCPowerFlow does not support linear_solver = \"MKLPardiso\". " *
                "Use PTDFDCPowerFlow or another linear_solver.",
            ),
        )
    end
    resolve_linear_solver_backend(linear_solver)
    return vPTDFDCPowerFlow(
        exporter,
        calculate_loss_factors,
        generator_slack_participation_factors,
        distribute_slack_proportional_to_headroom,
        network_reductions,
        irreducible_components,
        time_steps,
        time_step_names,
        correct_bustypes,
        n_threads,
        linear_solver,
    )
end

get_calculate_loss_factors(pf::PTDFDCPowerFlow) = pf.calculate_loss_factors
get_calculate_loss_factors(pf::vPTDFDCPowerFlow) = pf.calculate_loss_factors
get_n_threads(pf::vPTDFDCPowerFlow) = pf.n_threads
get_linear_solver(pf::vPTDFDCPowerFlow) = pf.linear_solver
get_lossy_flows(pf::DCPowerFlow) = pf.lossy_flows

# See also: PSSEExportPowerFlow in psse_export.jl

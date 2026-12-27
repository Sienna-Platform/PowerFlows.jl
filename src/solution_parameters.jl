"""
Selects which flows count toward an area's net interchange under `net_interchange_control`.
Subtypes: [`LinesOnly`](@ref), [`LinesAndLoads`](@ref).
"""
abstract type TieDefinition end

"""Net interchange counts tie flows only (PSS/E control code `AREAIN = 1`)."""
struct LinesOnly <: TieDefinition end

"""Net interchange counts tie flows and each area's `out_of_area_loads` (PSS/E control code
`AREAIN = 2`)."""
struct LinesAndLoads <: TieDefinition end

"""
What a Q-limit solve does after the final solve when a generator breaks its Q limits.
Two kinds count: a PV bus with Q outside its limits, and a bus the Q-limit loop holds at a
limit on the wrong side of its voltage setpoint (Q inside its limits). A VSC converter that
controls an AC voltage counts in the same way. The REF bus is not checked.
Subtypes: [`IgnoreViolation`](@ref), [`WarnViolation`](@ref), [`StrictViolation`](@ref).
"""
abstract type QLimitViolationPolicy end

"""Return the result with no Q-limit warning. [`get_exit_status`](@ref) reports the violation.
Converter capability violations always log a warning."""
struct IgnoreViolation <: QLimitViolationPolicy end

"""Return the result and log one `@warn` that names the buses. The check runs once per time
step, after the solve converges."""
struct WarnViolation <: QLimitViolationPolicy end

"""Throw an error that names the buses. The check runs once per time step, after the solve
converges."""
struct StrictViolation <: QLimitViolationPolicy end

"""
What a load does when the voltage of its bus falls below a threshold.
Subtypes: [`StrictConstantPower`](@ref), [`EllipticalLoadModel`](@ref),
[`ConstantImpedanceLoadModel`](@ref).
"""
abstract type LowVoltageLoadModel end

"""A low-voltage load model that changes the load below its threshold voltage `v_break`."""
abstract type ThresholdLoadModel <: LowVoltageLoadModel end

"""A load keeps its nominal power at any voltage. This is the default."""
struct StrictConstantPower <: LowVoltageLoadModel end

function _check_v_break(v_break::Float64)
    0.0 < v_break <= 1.0 || throw(
        ArgumentError("v_break must be above 0 and at most 1 pu, got $v_break."),
    )
    return v_break
end

"""
    EllipticalLoadModel(; v_break = 0.7)

The low-voltage load of PSS/E; `v_break` is the `PQBRAK` of a case file. Below `v_break`, the
current of a constant-power load follows an ellipse that is zero at `V = 0`:
`P = P0·u·√(4u − 3u²)` with `u = V/v_break`, and the same factor on `Q`. Below 0.5 pu, a
constant-current load does the same: `I = I0·√(2u − u²)` with `u = V/0.5`. The power and its slope
are continuous at both thresholds. The PSS/E manual gives the shape and not the equations.
"""
struct EllipticalLoadModel <: ThresholdLoadModel
    v_break::Float64
    EllipticalLoadModel(; v_break::Real = DEFAULT_LOAD_BREAK_VOLTAGE) =
        new(_check_v_break(Float64(v_break)))
end

"""
    ConstantImpedanceLoadModel(; v_break = 0.7)

Below `v_break`, a constant-power load becomes a constant-impedance load: `P = P0·(V/v_break)²`,
and the same factor on `Q`. The power is continuous at `v_break` and its slope is not. A
constant-current load does not change.
"""
struct ConstantImpedanceLoadModel <: ThresholdLoadModel
    v_break::Float64
    ConstantImpedanceLoadModel(; v_break::Real = DEFAULT_LOAD_BREAK_VOLTAGE) =
        new(_check_v_break(Float64(v_break)))
end

"""The [`LowVoltageLoadModel`](@ref) in a concrete form for the kernels: the voltages below which a
constant-power and a constant-current load change (0 for never), and the shape of the
constant-power load."""
struct LoadCut
    v_power::Float64
    v_current::Float64
    elliptical::Bool
end

"""Default [`SolutionParameters`](@ref) `handoff_solver`: the staged solver (fast decoupled or
generalized admittance) runs without a handoff. A singleton type, not `nothing`, keeps the
field concrete."""
struct NoHandoff end

"""
    SolutionParameters(; kwargs...)

The parameter set for a power flow solve: convergence targets, step-control limits,
the network controls to enforce, and the linear-solver backend.

This is the single parameter interface to PowerFlows. The same type carries parameters
chosen in Julia and parameters read from an industrial case file (see
[`read_solution_parameters`](@ref)), so a case can be solved with the settings it was
distributed with and exported back with the settings it was actually solved with.

Attach one to an evaluation model with the `solution_parameters` keyword:

```julia
pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
    solution_parameters = SolutionParameters(; tol = 1e-8, device_control = DiscreteControl()),
)
```

Every solver-facing field name matches the keyword the corresponding solver already
accepts, so a parameter may also be overridden per call — `solve_power_flow!(data; tol =
1e-8)` wins over the stored value for that solve only. The network-control fields
(`dc_warm_start`, `device_control`, `band_target`,
`net_interchange_control`, `interchange_tolerance`, `tie_definition`,
`low_voltage_load_model`, `model_dc_network`, `n_threads`) are read from the stored parameters. Most of them shape
`PowerFlowData` at construction time, so `solve_power_flow!` throws `ArgumentError` when a
call passes one of them. `check_reactive_power_limits` and `q_limit_violation` are re-read
on every Q-limit retry, so a per-call override takes effect.

# Convergence
- `tol::Float64`: the convergence threshold on the ∞-norm of the per-unit mismatch. If you do
  not set it, the formulation constructor uses the solver default. Pure B′/B″ fast decoupled
  without a handoff uses `DEFAULT_FD_TOL`. All other solvers use `DEFAULT_NR_TOL`.
- `maxIterations::Int`: iteration cap. Left unset, a formulation constructor (e.g.
  [`ACPolarPowerFlow`](@ref)) resolves it to the solver's own default —
  `DEFAULT_NR_MAX_ITER` for Newton-type solvers, `DEFAULT_FD_MAX_ITER` for fast decoupled.

# Network controls
- `check_reactive_power_limits::Bool`: enforce generator reactive limits by switching PV
  buses to PQ between solves. A VSC converter that controls an AC voltage obeys its limits too.
- `q_limit_violation::QLimitViolationPolicy`: what to do when a generator breaks its Q
  limits after the final Q-limit solve. [`IgnoreViolation`](@ref) returns the result,
  [`WarnViolation`](@ref) (the default) also logs a warning, and [`StrictViolation`](@ref)
  throws an error that names the buses and the reason. Two kinds count: a PV bus with Q outside its limits, and a held bus on the wrong side of its voltage setpoint. The REF bus is not checked.
- `dc_warm_start::Bool`: factor the DC ABA matrix when `PowerFlowData` is built. A bad start
  always runs the DC stage, with this setting or not: a cold start (no converged earlier time
  step) takes the flat-start magnitudes (PV and REF at their setpoints, PQ at the mean setpoint
  of the island) and the DC angles; a warm start with a large residual tries both and keeps each
  only when it lowers the residual. Without the stored factor, the stage factors the ABA.
- `device_control::DeviceControlMode`: how the solve treats controllable devices.
  [`LockedControl`](@ref) (the default) holds them at their data settings,
  [`ContinuousControl`](@ref) treats each one that regulates as continuous, and
  [`DiscreteControl`](@ref) solves continuously, then runs a discrete stage.
- `band_target::BandTarget`: target of a device whose regulated value starts out of its
  deadband. [`BandEdge`](@ref) (the default) regulates to the nearest band edge.
  [`BandMidpoint`](@ref) regulates to the band midpoint once the value leaves the band; the
  result then depends on the solve history.
- `net_interchange_control::Bool`: embed per-area net-interchange control in the solve.
- `interchange_tolerance::Float64`: interchange tolerance (pu), used for validation and
  reporting. Non-positive values are floored to `MIN_INTERCHANGE_TOLERANCE`.
- `tie_definition::TieDefinition`: how area ties are identified. [`LinesOnly`](@ref) counts
  tie flows; [`LinesAndLoads`](@ref) also counts each area's `out_of_area_loads`
  (PSS/E control code 2).
- `low_voltage_load_model::LowVoltageLoadModel`: what a load does below a threshold voltage.
  [`StrictConstantPower`](@ref) (the default) keeps the nominal load.
  [`EllipticalLoadModel`](@ref) reduces it as PSS/E does. [`ConstantImpedanceLoadModel`](@ref)
  makes it a constant impedance. The bus results give the load that the bus draws, and a solve
  that reduces a load logs a warning. A reduced load can hide a voltage collapse.
- `model_dc_network::Bool`: lower VSC/DC network equations into the joint AC–DC solve.

# Voltage validation
- `validate_voltage_magnitudes::Bool`, `vm_validation_range::MinMax`.

# Newton / trust region / Levenberg-Marquardt
- `refinement_threshold`, `refinement_eps`, `iwamoto`.
- `stop_at_fold`: stop at a fold signature of the Jacobian. With device control, a failed Newton
  solve then also skips the continuation fallback, so an infeasible case fails early.
- `factor`, `eta`, `autoscale`, `iwamoto_fallback`.
- `λ_0`, `marquardt_scaling::Bool`: Marquardt diagonal column scaling. The formulation
  constructor (e.g. [`ACRectangularPowerFlow`](@ref)) resolves its own default
  (`true` for rectangular + LM, `false` elsewhere) unless a `marquardt_scaling`
  keyword is given explicitly there.

# Fast decoupled
- `handoff_solver` (`NoHandoff` for pure FD), `handoff_tol`, `refreeze_on_stall`,
  `fd_non_divergent`, `fd_blowup`, `fd_dvlim`, `fd_vm_abort`, `fd_ndvfct`,
  `fd_max_step_halvings`.

# Robust homotopy
- `Δt_k`: continuation step size.

# Gradient descent (Adam)
- `learning_rate`, `beta1`, `beta2`, `epsilon`.

# Backend
- `linear_solver::String`: name of the sparse linear-solver backend. Defaults to the
  `PowerNetworkMatrices` preference default, resolved once at construction.

# Threading
- `n_threads::Int`: number of tasks that solve the time steps of a multi-period AC solve.
  The tasks take the steps one at a time from a shared counter, so a slow step delays only
  its own task. `1` (the default) solves the time steps in order on the calling thread.
  Every AC formulation and solver supports threads. Above `1`, the linear solver must be
  `"KLU"`; the constructor checks this. The results agree with a serial solve to within
  the solver tolerance. When the first step converges, the tasks use the serial solve's
  pivot order, and a first solve is bitwise equal to the serial solve.
  Julia needs at least that many threads (`--threads`) to show a speedup.

Per-call data (`x0`) is not a parameter and is not carried here — pass it at the call site.
"""
Base.@kwdef struct SolutionParameters
    # `UNSET_TOL` selects the solver default, as for `maxIterations`.
    tol::Float64 = UNSET_TOL
    # `UNSET_MAX_ITERATIONS` keeps each solver's own default: 50 for Newton-type solvers,
    # 150 for fast decoupled. A formulation constructor resolves it via
    # `_default_max_iterations`; a concrete `Int` (not `nothing`) keeps the field stable.
    maxIterations::Int = UNSET_MAX_ITERATIONS

    # Read through the `get_*` accessors — never splatted into a solver call.
    check_reactive_power_limits::Bool = false
    q_limit_violation::QLimitViolationPolicy = WarnViolation()
    dc_warm_start::Bool = true
    device_control::DeviceControlMode = LockedControl()
    band_target::BandTarget = BandEdge()
    net_interchange_control::Bool = false
    interchange_tolerance::Float64 = DEFAULT_INTERCHANGE_TOLERANCE
    tie_definition::TieDefinition = LinesOnly()
    low_voltage_load_model::LowVoltageLoadModel = StrictConstantPower()
    model_dc_network::Bool = true

    validate_voltage_magnitudes::Bool = DEFAULT_VALIDATE_VOLTAGES
    vm_validation_range::MinMax = DEFAULT_VALIDATION_RANGE

    refinement_threshold::Float64 = DEFAULT_REFINEMENT_THRESHOLD
    refinement_eps::Float64 = DEFAULT_REFINEMENT_EPS
    iwamoto::Bool = false
    stop_at_fold::Bool = false

    factor::Float64 = DEFAULT_TRUST_REGION_FACTOR
    eta::Float64 = DEFAULT_TRUST_REGION_ETA
    autoscale::Bool = DEFAULT_AUTOSCALE
    iwamoto_fallback::Bool = DEFAULT_IWAMOTO_FALLBACK

    λ_0::Float64 = DEFAULT_λ_0
    marquardt_scaling::Bool = false

    # `handoff_solver` is typed as `DataType`, not `ACPowerFlowSolverType`, because that
    # type is defined after this file in the include order; `_validate_handoff_solver`
    # checks the value anyway. Defaults to the `NoHandoff` sentinel (not `nothing`) so the
    # field stays concrete.
    handoff_solver::DataType = NoHandoff
    handoff_tol::Float64 = DEFAULT_FD_HANDOFF_TOL
    refreeze_on_stall::Bool = DEFAULT_FD_REFREEZE_ON_STALL
    fd_non_divergent::Bool = DEFAULT_FD_NON_DIVERGENT
    fd_blowup::Float64 = DEFAULT_FD_BLOWUP
    fd_dvlim::Float64 = DEFAULT_FD_DVLIM
    fd_vm_abort::Float64 = DEFAULT_FD_VM_ABORT
    fd_ndvfct::Float64 = DEFAULT_FD_NDVFCT
    fd_max_step_halvings::Int = DEFAULT_FD_MAX_STEP_HALVINGS

    Δt_k::Float64 = DEFAULT_Δt_k

    # Defaults mirror `AdamConfig`.
    learning_rate::Float64 = 0.01
    beta1::Float64 = 0.9
    beta2::Float64 = 0.999
    epsilon::Float64 = 1e-8

    linear_solver::String = PNM._default_linear_solver()

    n_threads::Int = 1
end

# Excluded from `get_solver_kwargs` so the kwargs surface a solver sees matches what it saw
# when these were separate struct fields on the evaluation model.
const _SOLUTION_PARAMETER_CONTROL_FIELDS = (
    :check_reactive_power_limits,
    :q_limit_violation,
    :dc_warm_start,
    :device_control,
    :band_target,
    :net_interchange_control,
    :interchange_tolerance,
    :tie_definition,
    :low_voltage_load_model,
    :model_dc_network,
    :n_threads,
)

const _SOLUTION_PARAMETER_SOLVER_FIELDS = Tuple(
    name for name in fieldnames(SolutionParameters) if
    !(name in _SOLUTION_PARAMETER_CONTROL_FIELDS)
)

"""
    solver_kwargs(params::SolutionParameters) -> NamedTuple

The solver-facing parameters as a `NamedTuple`, ready to splat into a solver call.
Network-control fields are excluded — those are read through their accessors.
"""
solver_kwargs(params::SolutionParameters) = NamedTuple{_SOLUTION_PARAMETER_SOLVER_FIELDS}(
    map(name -> getfield(params, name), _SOLUTION_PARAMETER_SOLVER_FIELDS),
)

"""
    _override(x, overrides::AbstractDict) -> typeof(x)

A copy of `x` with the named fields replaced. Generic over any struct type with a
`T(field_values...)` constructor. Used by the evaluation-model constructors to store a
validated value (a floored `interchange_tolerance`, say), to fold the legacy keyword
spellings in, and by `SolutionRecordValues`'s copy-with-overrides — without rebuilding the
struct by hand.
"""
function _override(x::T, overrides::AbstractDict) where {T}
    isempty(overrides) && return x
    values = map(fieldnames(T)) do name
        if haskey(overrides, name)
            overrides[name]
        else
            getfield(x, name)
        end
    end
    return T(values...)
end

_override(x; kwargs...) = _override(x, Dict{Symbol, Any}(kwargs))

"""
    _apply_legacy_kwargs(params; legacy_kwargs...) -> SolutionParameters

Fold the per-constructor control keywords (`check_reactive_power_limits`,
`device_control`, ...) into `params`. These remain supported spellings —
a `nothing` value means "not passed", so the stored parameter is kept.
"""
function _apply_legacy_kwargs(
    params::SolutionParameters;
    check_reactive_power_limits::Union{Nothing, Bool} = nothing,
    q_limit_violation::Union{Nothing, QLimitViolationPolicy} = nothing,
    dc_warm_start::Union{Nothing, Bool} = nothing,
    device_control::Union{Nothing, DeviceControlMode} = nothing,
    net_interchange_control::Union{Nothing, Bool} = nothing,
    interchange_tolerance::Union{Nothing, Float64} = nothing,
    tie_definition::Union{Nothing, TieDefinition} = nothing,
)
    legacy = (;
        check_reactive_power_limits,
        q_limit_violation,
        dc_warm_start,
        device_control,
        net_interchange_control,
        interchange_tolerance,
        tie_definition,
    )
    overrides = Dict{Symbol, Any}()
    for (name, value) in pairs(legacy)
        isnothing(value) || (overrides[name] = value)
    end
    return _override(params, overrides)
end

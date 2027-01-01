# Continuation power flow. A path point is `u = [x; λ]`: the polar state and the loading. Each
# step goes along the unit tangent `z` and is corrected in the plane normal to `z`, so the matrix
# stays regular at the nose, where the power flow Jacobian is singular.

const CONTINUATION_MAX_CORRECTIONS = 10
# Largest correction of a step, as a part of the change that the tangent predicts. The correction
# is of second order in the step, so a large one can end on another curve of solutions.
const CONTINUATION_MAX_CORRECTION_RATIO = 0.25
# A step that converges in this many iterations or fewer makes the next one longer.
const CONTINUATION_FAST_ITERATIONS = 2
# A step that needs this many iterations or more makes the next one shorter.
const CONTINUATION_SLOW_ITERATIONS = 5
const CONTINUATION_STEP_GROWTH = 1.5
const CONTINUATION_MAX_LOCATIONS = 50
# How close to zero an event function must be: the λ part of the tangent, or a loading.
const CONTINUATION_EVENT_TOL = 1e-9
const CONTINUATION_MIN_BRACKET = 1e-12

# Constant-power injections, one value per bus in per unit on the system base.
const ContinuationInjections =
    @NamedTuple{p_gen::Vector{Float64}, p_load::Vector{Float64}, q_load::Vector{Float64}}

"""
One solution on the path of a continuation power flow. Read it with [`get_transfer`](@ref),
[`get_bus_magnitude`](@ref), [`get_bus_angles`](@ref) and [`get_loading`](@ref).
"""
struct ContinuationPoint
    loading::Float64
    transfer::Float64  # MW, or NaN for a direction of the caller
    x::Vector{Float64}  # the polar state
    bus_magnitude::Vector{Float64}
    bus_angles::Vector{Float64}
end

"""
The path of a continuation power flow. Read it with [`get_points`](@ref), [`has_nose`](@ref),
[`get_nose`](@ref) and [`get_stop_reason`](@ref).
"""
struct ContinuationResults
    points::Vector{ContinuationPoint}
    nose::Union{Nothing, ContinuationPoint}
    stop_reason::Symbol
    base::ContinuationInjections
    direction::ContinuationInjections
    time_step::Int
end

"""
The power in MW that goes from the `source` to the `sink` at a [`ContinuationPoint`](@ref), in
addition to the base case. Only the paths of [`solve_continuation_power_flow`](@ref) have it.
"""
function get_transfer(point::ContinuationPoint)
    isnan(point.transfer) && throw(
        ArgumentError(
            "The path follows a direction, not a transfer from a source to a sink. Use " *
            "get_loading."),
    )
    return point.transfer
end

"""
The loading `λ` of a [`ContinuationPoint`](@ref). The injections are `base + λ * direction`.
"""
get_loading(point::ContinuationPoint) = point.loading

"""
    get_bus_magnitude(point::ContinuationPoint)

The voltage magnitudes in per unit, in the bus order of the `PowerFlowData`.
"""
get_bus_magnitude(point::ContinuationPoint) = point.bus_magnitude

"""
    get_bus_angles(point::ContinuationPoint)

The voltage angles in radians, in the bus order of the `PowerFlowData`.
"""
get_bus_angles(point::ContinuationPoint) = point.bus_angles

"""
    get_points(results::ContinuationResults)

Each [`ContinuationPoint`](@ref) in path order. The first is the base case.
"""
get_points(results::ContinuationResults) = results.points

"""
Why the path of a [`ContinuationResults`](@ref) ends:
- `:nose`: the first maximum of the loading, where the Jacobian is singular.
- `:target`: the loading `target`.
- `:full`: the base loading on the low-voltage branch, with `full_curve = true`.
- `:step_too_small`: the path needs a step shorter than `min_step`.
- `:max_points`: the path has `max_points` points.
"""
get_stop_reason(results::ContinuationResults) = results.stop_reason

"""
Whether the path of a [`ContinuationResults`](@ref) got to the nose, the first maximum of the
loading.
"""
has_nose(results::ContinuationResults) = !isnothing(results.nose)

"""
The [`ContinuationPoint`](@ref) at the nose. It is an error if the path stopped before the nose:
check [`has_nose`](@ref) first.
"""
function get_nose(results::ContinuationResults)
    has_nose(results) || throw(
        ArgumentError(
            "The path has no nose. It stopped before with the reason :$(results.stop_reason).",
        ),
    )
    return results.nose
end

# The equations of the path at one time step.
struct ContinuationProblem{D <: ACPowerFlowData, C <: PNM.LinearSolverCache}
    data::D
    time_step::Int
    base::ContinuationInjections
    direction::ContinuationInjections
    unit_transfer::Float64  # MW for a loading of 1, or NaN
    tol::Float64
    residual::ACPowerFlowResidual
    jacobian::ACPowerFlowJacobian
    # [J ∂F/∂λ; row], with every entry of the last column and row stored.
    bordered::SparseMatrixCSC{Float64, J_INDEX_TYPE}
    linear_solver::C
    residual_slope::Vector{Float64}  # ∂F/∂λ
    # Distance along the path: 1 / n_bus for angles and PQ magnitudes, 1 for λ, 0 for powers.
    weights::Vector{Float64}
end

# --- Checks ---

_check_continuation_formulation(::ACPolarPowerFlow) = nothing
_check_continuation_formulation(pf::AbstractACPowerFlow) = _refuse_continuation(
    string(nameof(typeof(pf))), "only ACPolarPowerFlow is supported")

_refuse_continuation(option::String, reason::String) =
    throw(ArgumentError("The continuation power flow does not support $option: $reason."))

function _check_continuation_data(data::ACPowerFlowData, time_step::Int)
    pf = get_pf(data)
    _check_continuation_formulation(pf)
    get_check_reactive_power_limits(pf) && _refuse_continuation(
        "check_reactive_power_limits",
        "the path does not switch a generator bus between PV and PQ")
    get_lcc_count(data) > 0 &&
        _refuse_continuation("LCC lines", "the path has no converter states")
    has_dc_network(get_dc_network(data)) &&
        _refuse_continuation("VSC lines", "the path has no converter states")
    n_controlled_areas(data) > 0 && _refuse_continuation(
        "net_interchange_control", "the path does not hold the area schedules")
    isnothing(get_controlled_devices(data)) || _refuse_continuation(
        "device_control", "taps, shunts and FACTS devices stay at their base settings")
    not_ref = view(get_bus_type(data), :, time_step) .!= PSY.ACBusTypes.REF
    iszero(get_bus_slack_participation_factors(data)[not_ref, time_step]) ||
        _refuse_continuation(
            "distributed slack (generator_slack_participation_factors or " *
            "distribute_slack_proportional_to_headroom)",
            "the reference bus must balance the system alone")
    return
end

function _check_continuation_settings(;
    target::Real, step::Real, min_step::Real, max_step::Real, max_points::Int,
)
    target > 0 && max_points > 0 || throw(
        ArgumentError(
            "target and max_points must be positive, got $target and $max_points."),
    )
    0 < min_step <= step <= max_step && isfinite(step) || throw(
        ArgumentError(
            "The steps must satisfy 0 < min_step <= step <= max_step, with a finite step, got " *
            "min_step = $min_step, step = $step, max_step = $max_step."),
    )
    return
end

# --- Injections along the path ---

_continuation_injections(data::ACPowerFlowData, time_step::Int) = (;
    p_gen = get_bus_active_power_injections(data)[:, time_step],
    p_load = get_bus_active_power_withdrawals(data)[:, time_step],
    q_load = get_bus_reactive_power_withdrawals(data)[:, time_step],
)

function _continuation_direction(direction::NamedTuple, data::ACPowerFlowData, ::Int)
    names = (:p_gen, :p_load, :q_load)
    n_buses = size(get_bus_type(data), 1)
    is_valid = values -> length(values) == n_buses && all(isfinite, values)
    issetequal(keys(direction), names) && all(is_valid, direction) || throw(
        ArgumentError(
            "direction must have the fields $names, each with one finite value for each of " *
            "the $n_buses buses."),
    )
    return map(values -> collect(Float64, values), direction[names])
end

# Active power of each available generator at the solved base case, as the outputs give it: the unit
# at a reference bus has its part of the solved power there.
function _base_generation(data::ACPowerFlowData, sys::PSY.System, time_step::Int)
    generation = IdDict{PSY.StaticInjection, Float64}()
    for (ix, devices) in enumerate(_row_devices(data, sys))
        isempty(devices) && continue
        powers = _row_active_power(
            data, devices, PSY.get_bus(first(devices)),
            get_bus_type(data)[ix, time_step] == PSY.ACBusTypes.REF,
            get_bus_active_power_injections(data)[ix, time_step], time_step)
        foreach((device, power) -> generation[device] = power, devices, powers)
    end
    return generation
end

# Constant power of a component at the base case, in per unit on the system base.
_base_injections(::AbstractACPowerFlow, component, generation) = throw(
    ArgumentError(
        "A $(nameof(typeof(component))) cannot be in the source or the sink. Use generators " *
        "and loads."))
_base_injections(::AbstractACPowerFlow, device::PSY.StaticInjection, generation) =
    (; p_gen = get(generation, device, 0.0), p_load = 0.0, q_load = 0.0)
_base_injections(pf::AbstractACPowerFlow, load::PSY.ElectricLoad, generation) = (;
    p_gen = 0.0,
    p_load = first(_load_active_power_parts(pf, load)),
    q_load = first(_load_reactive_power_parts(pf, load)),
)

# The bus row and base injections of each component that takes a part of the transfer: those that
# are available, in the power flow, and give or draw active power.
function _transfer_parts(
    data::ACPowerFlowData, sys::PSY.System, components, name::String,
    generation::IdDict{PSY.StaticInjection, Float64},
)
    nrd = get_network_reduction_data(data)
    removed_buses = _removed_buses(data, sys)
    parts = Tuple{Int, @NamedTuple{p_gen::Float64, p_load::Float64, q_load::Float64}}[]
    for component in components
        PSY.get_available(component) || continue
        base = _base_injections(get_pf(data), component, generation)
        base.p_gen + base.p_load > 0.0 || continue
        number = PSY.get_number(PSY.get_bus(component))
        number in removed_buses && continue
        ix = _get_bus_ix(
            get_bus_lookup(data), PNM.get_reverse_bus_search_map(nrd), number)
        push!(parts, (ix, base))
    end
    isempty(parts) && throw(
        ArgumentError(
            "No component of the $name is available and has a constant active power larger " *
            "than zero."),
    )
    return parts
end

# The direction of a transfer. A loading of 1 is a transfer equal to the load of the system: with
# this unit a small and a large transfer need a similar number of steps.
function _transfer_direction(
    data::ACPowerFlowData, sys::PSY.System, source, sink, time_step::Int,
)
    isdisjoint(map(objectid, collect(source)), map(objectid, collect(sink))) ||
        throw(ArgumentError("A component is in both the source and the sink."))
    direction = map(zero, _continuation_injections(data, time_step))
    load = sum(p -> max(p, 0.0), view(get_bus_active_power_withdrawals(data), :, time_step))
    unit = load > 0.0 ? load : 1.0
    generation = _base_generation(data, sys, time_step)
    # More generation and less load in the source, and the opposite in the sink.
    for (components, name, sign) in ((source, "source", 1), (sink, "sink", -1))
        parts = _transfer_parts(data, sys, components, name, generation)
        total = sum(base.p_gen + base.p_load for (_, base) in parts)
        for (ix, base) in parts
            direction.p_gen[ix] += sign * unit * base.p_gen / total
            direction.p_load[ix] -= sign * unit * base.p_load / total
            direction.q_load[ix] -= sign * unit * base.q_load / total
        end
    end
    return direction, unit * PSY.get_base_power(sys)
end

function _set_loading!(
    data::ACPowerFlowData, base::ContinuationInjections, direction::ContinuationInjections,
    λ::Float64, time_step::Int,
)
    @views begin
        get_bus_active_power_injections(data)[:, time_step] .=
            base.p_gen .+ λ .* direction.p_gen
        get_bus_active_power_withdrawals(data)[:, time_step] .=
            base.p_load .+ λ .* direction.p_load
        get_bus_reactive_power_withdrawals(data)[:, time_step] .=
            base.q_load .+ λ .* direction.q_load
    end
    return
end

# --- Equations ---

function ContinuationProblem(
    data::ACPowerFlowData, direction::ContinuationInjections, time_step::Int, tol::Real,
    unit_transfer::Float64 = NaN,
)
    parameters = get_solution_parameters(get_pf(data))
    residual = ACPowerFlowResidual(data, time_step)
    n = length(residual.Rv)
    weights = [zeros(n); 1.0]
    bus_types = view(get_bus_type(data), :, time_step)
    for (ix, bus_type) in enumerate(bus_types)
        bus_type == PSY.ACBusTypes.REF && continue
        weights[2 * ix] = 1 / length(bus_types)
        bus_type == PSY.ACBusTypes.PQ && (weights[2 * ix - 1] = 1 / length(bus_types))
    end
    residual_slope = zeros(n)
    _fill_residual_slope!(residual_slope, data, direction, time_step)
    jacobian = ACPowerFlowJacobian(data, residual, time_step)
    # Ones, because a concatenation drops the stored zeros of J.
    pattern = copy(jacobian.Jv)
    fill!(SparseArrays.nonzeros(pattern), 1.0)
    bordered = SparseMatrixCSC{Float64, J_INDEX_TYPE}(
        [pattern sparse(ones(n)); sparse(ones(1, n + 1))])
    return ContinuationProblem(
        data,
        time_step,
        _continuation_injections(data, time_step),
        direction,
        unit_transfer,
        # A point must also be a solved case for the model; see `set_continuation_point!`.
        Float64(min(tol, parameters.tol)),
        residual,
        jacobian,
        bordered,
        PNM.LinearSolverCache(
            resolve_linear_solver_backend(parameters.linear_solver), bordered),
        residual_slope,
        weights,
    )
end

# ∂F/∂λ at the voltages in `data`. The powers that the direction moves are states at a REF bus
# (P, Q) and at a PV bus (Q), so their rows do not depend on λ.
function _fill_residual_slope!(
    residual_slope::Vector{Float64}, data::ACPowerFlowData,
    direction::ContinuationInjections, time_step::Int,
)
    for (ix, bus_type) in enumerate(view(get_bus_type(data), :, time_step))
        bus_type == PSY.ACBusTypes.REF && continue
        # The part of a constant-power load that the bus draws at a low voltage.
        drawn =
            1 - first(_load_cut_factors(data.load_cut, data.bus_magnitude[ix, time_step]))
        residual_slope[2 * ix - 1] = drawn * direction.p_load[ix] - direction.p_gen[ix]
        if bus_type == PSY.ACBusTypes.PQ
            residual_slope[2 * ix] = drawn * direction.q_load[ix]
        end
    end
    return
end

# Evaluate the power flow residual at `u`. It also leaves `data` at `u`.
function _evaluate!(problem::ContinuationProblem, u::Vector{Float64})
    (; data, time_step, residual) = problem
    _set_loading!(data, problem.base, problem.direction, last(u), time_step)
    _refresh_residual_setpoints!(residual, data, time_step)
    residual(data, u[1:(end - 1)], time_step)
    return residual.Rv
end

# Solve [J ∂F/∂λ; row] y = rhs, with J at the last evaluated point. Returns `nothing` when the
# matrix is singular. KLU throws then; other backends return a `y` with a large residual.
function _solve_bordered(
    problem::ContinuationProblem, row::Vector{Float64}, rhs::Vector{Float64},
)
    (; bordered, linear_solver) = problem
    problem.jacobian(problem.data, problem.time_step)
    _fill_residual_slope!(
        problem.residual_slope, problem.data, problem.direction, problem.time_step)
    J = problem.jacobian.Jv
    values = SparseArrays.nonzeros(bordered)
    for column in axes(J, 2)
        from = SparseArrays.nzrange(J, column)
        to = SparseArrays.nzrange(bordered, column)
        copyto!(values, first(to), SparseArrays.nonzeros(J), first(from), length(from))
        values[last(to)] = row[column]
    end
    λ_column = SparseArrays.nzrange(bordered, size(bordered, 2))
    values[λ_column] .= [problem.residual_slope; last(row)]
    try
        PNM.factor!(linear_solver, bordered)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return nothing
    end
    y = copy(rhs)
    PNM.solve!(linear_solver, y)
    error_norm = norm(bordered * y .- rhs, 1)
    return error_norm <= DEFAULT_REFINEMENT_THRESHOLD * norm(rhs, 1) ? y : nothing
end

# --- Steps ---

# Unit tangent of the path at `u`, on the side of the tangent `previous`, or `nothing`.
function _tangent(
    problem::ContinuationProblem, u::Vector{Float64}, previous::Vector{Float64},
)
    _evaluate!(problem, u)
    rhs = [zeros(length(u) - 1); 1.0]
    z = _solve_bordered(problem, problem.weights .* previous, rhs)
    isnothing(z) && return nothing
    return z ./ sqrt(sum(problem.weights .* abs2.(z)))
end

# Whether the corrected step `change` stays near its prediction, for the angles and magnitudes.
# Their ratio has no unit and does not depend on the number of buses.
function _follows_tangent(
    problem::ContinuationProblem, change::Vector{Float64}, prediction::Vector{Float64},
)
    predicted = corrected = 0.0
    for i in 1:(length(change) - 1)
        iszero(problem.weights[i]) && continue
        predicted = max(predicted, abs(prediction[i]))
        corrected = max(corrected, abs(change[i] - prediction[i]))
    end
    return corrected <= CONTINUATION_MAX_CORRECTION_RATIO * predicted + problem.tol
end

# Go from `u0` along the tangent `z0`, and correct in the plane normal to `z0` with Newton.
# Returns the new point `u` and its tangent `z`, or `nothing` when the step fails.
function _take_step(
    problem::ContinuationProblem, u0::Vector{Float64}, z0::Vector{Float64},
    distance::Float64,
)
    row = problem.weights .* z0
    u = u0 .+ distance .* z0
    for iterations in 0:CONTINUATION_MAX_CORRECTIONS
        rhs = [.-_evaluate!(problem, u); distance - dot(row, u .- u0)]
        mismatch = norm(rhs, Inf)
        if mismatch < problem.tol
            # The base case has no distance, so it has no prediction.
            iszero(distance) || _follows_tangent(problem, u .- u0, distance .* z0) ||
                return nothing
            z = _tangent(problem, u, z0)
            isnothing(z) && return nothing
            return (; u, z, distance, iterations)
        end
        isfinite(mismatch) || return nothing
        Δu = _solve_bordered(problem, row, rhs)
        isnothing(Δu) && return nothing
        u .+= Δu
    end
    return nothing
end

# Shorten `step`, which starts at `u0`, to the point where `f(u, z)` crosses zero (regula falsi
# with the Illinois rule). Returns `nothing` when a step fails.
function _locate(
    f::F, problem::ContinuationProblem, u0::Vector{Float64}, z0::Vector{Float64},
    step::NamedTuple,
) where {F <: Function}
    low, f_low = 0.0, f(u0, z0)
    high, f_high = step.distance, f(step.u, step.z)
    kept = :none
    for _ in 1:CONTINUATION_MAX_LOCATIONS
        distance = (low * f_high - high * f_low) / (f_high - f_low)
        step = _take_step(problem, u0, z0, distance)
        isnothing(step) && return nothing
        f_step = f(step.u, step.z)
        if abs(f_step) < CONTINUATION_EVENT_TOL || high - low < CONTINUATION_MIN_BRACKET
            return step
        end
        if f_step * f_high > 0.0
            high, f_high = distance, f_step
            kept == :low && (f_low /= 2)
            kept = :low
        else
            low, f_low = distance, f_step
            kept == :high && (f_high /= 2)
            kept = :high
        end
    end
    return nothing
end

# Shorten `step` to the first event in it: the nose, then the loading that ends the path.
function _shorten_to_event(
    problem::ContinuationProblem, u0::Vector{Float64}, z0::Vector{Float64},
    step::NamedTuple, target::Float64, past_nose::Bool,
)
    if past_nose
        last(step.u) > 0.0 && return step, :none
        return _locate((u, z) -> last(u), problem, u0, z0, step), :full
    end
    event = :none
    if last(step.z) < 0.0
        step, event = _locate((u, z) -> last(z), problem, u0, z0, step), :nose
    end
    if !isnothing(step) && last(step.u) >= target
        step, event = _locate((u, z) -> last(u) - target, problem, u0, z0, step), :target
    end
    return step, event
end

# --- Path ---

function _continuation_point(problem::ContinuationProblem, u::Vector{Float64})
    (; data, time_step) = problem
    _evaluate!(problem, u)
    return ContinuationPoint(
        last(u),
        last(u) * problem.unit_transfer,
        u[1:(end - 1)],
        get_bus_magnitude(data)[:, time_step],
        get_bus_angles(data)[:, time_step],
    )
end

function _next_distance(distance::Float64, iterations::Int)
    iterations <= CONTINUATION_FAST_ITERATIONS && return CONTINUATION_STEP_GROWTH * distance
    iterations >= CONTINUATION_SLOW_ITERATIONS && return distance / 2
    return distance
end

function _trace_path(
    problem::ContinuationProblem, u::Vector{Float64}, z::Vector{Float64};
    target::Float64, full_curve::Bool, step::Float64, min_step::Float64, max_step::Float64,
    max_points::Int,
)
    points = [_continuation_point(problem, u)]
    nose = nothing
    results(stop_reason, nose) = ContinuationResults(
        points, nose, stop_reason, problem.base, problem.direction, problem.time_step)
    distance = step
    while length(points) < max_points
        full_step = _take_step(problem, u, z, distance)
        taken, event = full_step, :none
        if !isnothing(full_step)
            taken, event =
                _shorten_to_event(problem, u, z, full_step, target, !isnothing(nose))
        end
        if isnothing(taken)
            distance /= 2
            distance < min_step && return results(:step_too_small, nose)
            continue
        end
        (; u, z) = taken
        push!(points, _continuation_point(problem, u))
        if event == :nose
            nose = last(points)
            full_curve || return results(event, nose)
        elseif event != :none
            return results(event, nose)
        end
        distance = clamp(
            _next_distance(distance, full_step.iterations), min_step, max_step)
    end
    return results(:max_points, nose)
end

# The columns of `data` that the base solve and the path change.
_continuation_columns(data::ACPowerFlowData, time_step::Int) = map(
    get_field -> view(get_field(data), :, time_step),
    (
        get_bus_magnitude,
        get_bus_angles,
        get_bus_active_power_injections,
        get_bus_reactive_power_injections,
        get_bus_active_power_withdrawals,
        get_bus_reactive_power_withdrawals,
        get_arc_active_power_flow_from_to,
        get_arc_reactive_power_flow_from_to,
        get_arc_active_power_flow_to_from,
        get_arc_reactive_power_flow_to_from,
        get_arc_angle_differences,
    ),
)

"""
    solve_continuation_power_flow!(data::ACPowerFlowData; kwargs...) -> ContinuationResults

Solve the base case of `data` at one time step, then follow its solution as the injections grow
as `base + λ * direction`, from `λ = 0` to the first maximum of `λ` on the path (the nose).
The nose is located on the path, not taken as the last point that converged.

`data` holds the solved base case on return, and also when the path throws an error. When the base
case itself does not converge, the function throws and `data` keeps its inputs.

# Keyword Arguments
- `direction::NamedTuple`: the change of the injections for a unit of `λ`, as
  `(; p_gen, p_load, q_load)`. Each field has one value per bus, in the bus order of `data` and
  in per unit on the system base. It is required.
- `target::Real = Inf`: stop at this loading `λ` when the path gets there before the nose.
- `full_curve::Bool = false`: go past the nose, down to `λ = 0` on the low-voltage branch.
- `step::Real = 0.1`, `min_step::Real = 1e-7`, `max_step::Real = 0.5`: first, smallest and
  largest length of a step. A step that fails, or that has a large correction, is refused and
  becomes shorter, but not shorter than `min_step`. When that is not enough, the path ends with
  `:step_too_small`, and [`has_nose`](@ref) is `false` when the path did not get there. When the loading has
  more than one maximum along the path, a long step can pass over the first one.
- `max_points::Int = 500`: largest number of points.
- `tol::Real = 1e-9`: tolerance on the largest mismatch of a point, in per unit. A smaller `tol`
  of the model wins.
- `time_step::Int = 1`: the time step to solve.

# Limitations
- Constant-current and constant-impedance loads stay at their base values. A
  `low_voltage_load_model` that reduces the constant-power loads can move the nose or remove it.
- No generator limit, active or reactive, is checked.
- The function throws an `ArgumentError` for the rectangular and mixed formulations,
  `check_reactive_power_limits`, LCC and VSC lines, `net_interchange_control`,
  `device_control` with devices to control, and distributed slack.

See also [`solve_continuation_power_flow`](@ref), [`set_continuation_point!`](@ref) and
[`ContinuationResults`](@ref).
"""
function solve_continuation_power_flow!(
    data::ACPowerFlowData; direction::NamedTuple, kwargs...,
)
    return _follow_path!(data; kwargs...) do time_step
        (_continuation_direction(direction, data, time_step), NaN)
    end
end

# `get_direction(time_step)` gives the direction and the MW of a loading of 1, or NaN, from the
# solved base case. The target is in MW when the direction has them.
function _follow_path!(
    get_direction::F, data::ACPowerFlowData;
    target::Real = Inf,
    full_curve::Bool = false,
    step::Real = 0.1,
    min_step::Real = 1e-7,
    max_step::Real = 0.5,
    max_points::Int = 500,
    tol::Real = 1e-9,
    time_step::Int = 1,
) where {F <: Function}
    _check_continuation_data(data, time_step)
    _check_continuation_settings(; target, step, min_step, max_step, max_points)
    columns = _continuation_columns(data, time_step)
    saved = map(collect, columns)
    try
        solve_power_flow!(data; time_steps = [time_step]) ||
            error("The base case of the continuation power flow does not converge.")
        foreach(copyto!, saved, columns)
        direction, unit_transfer = get_direction(time_step)
        unit_loading = isnan(unit_transfer) ? 1.0 : unit_transfer
        problem = ContinuationProblem(data, direction, time_step, tol, unit_transfer)
        iszero(problem.residual_slope) && throw(
            ArgumentError("The direction changes no injection outside the reference bus."))
        # From the base case the path goes to larger loadings.
        x0 = calculate_x0(data, time_step)
        growing = [zeros(length(x0)); 1.0]
        base = _take_step(problem, [x0; 0.0], growing, 0.0)
        isnothing(base) && error(
            "The base case of the continuation power flow does not converge to $tol, or its " *
            "Jacobian is singular.")
        return _trace_path(
            problem, base.u, base.z; target = target / unit_loading, full_curve,
            step = Float64(step), min_step = Float64(min_step),
            max_step = Float64(max_step), max_points)
    finally
        foreach(copyto!, columns, saved)
    end
end

"""
    solve_continuation_power_flow(pf::AbstractACPowerFlow, sys::PSY.System; source, sink, kwargs...)

Increase the power that goes from `source` to `sink`, and follow the power flow solution of `sys`
to its nose: the largest transfer that the power flow equations allow. Return the
`PowerFlowData`, which holds the solved base case, and the [`ContinuationResults`](@ref). The
function does not change `sys`.

# Keyword Arguments
- `source`, `sink`: the generators and loads that change, such as the result of `get_components`.
  In the source the generators give more and the loads draw less. In the sink the generators give
  less and the loads draw more. Both are required.
- `target::Real = Inf`: stop at this transfer in MW when the path gets there before the nose.
- `step`, `min_step`, `max_step`: as in [`solve_continuation_power_flow!`](@ref). A transfer
  equal to the constant-power load of the system is a loading `λ` of 1.
- The others are those of [`solve_continuation_power_flow!`](@ref), without `direction`.

Each component takes a part of the transfer in proportion to its active power at the solved base
case, and a load keeps its power factor. Only the constant-power part of a load changes. A component has no part
when it is not available or its active power is not larger than zero. The reference bus supplies
the change of the losses.

# Examples
```julia
in_area(name) = x -> get_name(get_area(get_bus(x))) == name
data, path = solve_continuation_power_flow(
    ACPolarPowerFlow(), sys;
    source = get_components(in_area("1"), Generator, sys),
    sink = get_components(in_area("3"), StaticLoad, sys),
)
get_transfer(get_nose(path))  # the largest transfer in MW
[get_transfer(p) => minimum(get_bus_magnitude(p)) for p in get_points(path)]
```
"""
function solve_continuation_power_flow(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType}, sys::PSY.System;
    source, sink, kwargs...,
)
    haskey(kwargs, :direction) && throw(
        ArgumentError(
            "The source and the sink set the direction. Use solve_continuation_power_flow! " *
            "for another one."),
    )
    data = PowerFlowData(pf, sys)
    path = _follow_path!(data; kwargs...) do time_step
        _transfer_direction(data, sys, source, sink, time_step)
    end
    return data, path
end

# `data` with the Newton-Raphson solver, sharing every array. Newton-Raphson keeps a start that
# is already solved; other solvers can leave it for another solution.
function _with_newton_raphson(data::ACPowerFlowData)
    pf = get_pf(data)
    newton = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(
        map(name -> getfield(pf, name), fieldnames(typeof(pf)))...)
    fields = Base.tail(fieldnames(typeof(data)))
    return PowerFlowData(newton, map(name -> getfield(data, name), fields)...)
end

"""
    set_continuation_point!(data::ACPowerFlowData, results::ContinuationResults, k::Int) -> Bool

Leave `data` solved at point `k` of the path. Return whether the solve converged. `data` then
holds the injections, voltages and branch flows of that loading, and a new `solve_power_flow!`
starts from them. The `System` keeps its base injections. `data` must be the one that
[`solve_continuation_power_flow!`](@ref) used, or one built from the same case.

The function throws an `ArgumentError`, and does not change `data`, when `data` has an option that
[`solve_continuation_power_flow!`](@ref) does not support.
"""
function set_continuation_point!(
    data::ACPowerFlowData, results::ContinuationResults, k::Int,
)
    (; base, direction, time_step) = results
    point = results.points[k]
    _check_continuation_data(data, time_step)
    get_bus_magnitude(data)[:, time_step] .= point.bus_magnitude
    get_bus_angles(data)[:, time_step] .= point.bus_angles
    _set_loading!(data, base, direction, point.loading, time_step)
    update_data!(data, point.x, time_step)
    # A solve can start from an earlier time step that converged, and leave the branch of the point.
    earlier = view(get_converged(data), 1:(time_step - 1))
    saved = collect(earlier)
    fill!(earlier, false)
    try
        return solve_power_flow!(_with_newton_raphson(data); time_steps = [time_step])
    finally
        copyto!(earlier, saved)
    end
end

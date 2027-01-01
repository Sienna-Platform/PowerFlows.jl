# Re-resolve a branch device's owning transformer in `system` by name, rather than holding a reference,
# so the write lands in the PSS/E exporter's copy of the system, not the one enrollment read.
# Looked up under the concrete arity types, never abstract `PSY.ACTransmission`: a `Line`
# sharing the transformer's name would otherwise make the lookup ambiguous.
function _lookup_tap_transformer(system::PSY.System, name::String)
    tx = PSY.get_component(PSY.TwoWindingTransformer, system, name)
    isnothing(tx) || return tx
    return PSY.get_component(PSY.ThreeWindingTransformer, system, name)
end

# The circuit may sit on either arity, and `PSY.get_circuits` covers both (a 2W returns a
# 1-tuple). Bool predicate + accessor, not a `nothing`-returning resolver.
function _has_tap_circuit(system::PSY.System, d::ControlledBranch)
    tx = _lookup_tap_transformer(system, d.device_name)
    isnothing(tx) && return false
    return d.circuit_index <= length(PSY.get_circuits(tx))
end

function _tap_circuit(system::PSY.System, d::ControlledBranch)
    tx = _lookup_tap_transformer(system, d.device_name)
    return PSY.get_circuits(tx)[d.circuit_index]
end

function _write_branch_devices!(system::PSY.System, devices)
    for d in devices
        if !_has_tap_circuit(system, d)
            @warn "write_device_settings!: transformer \"$(d.device_name)\" not found in \
                the system; the solved setting $(d.current) for \"$(d.name)\" was NOT \
                written back."
            continue
        end
        _write_actuator!(_tap_circuit(system, d), d)
    end
    return
end

_write_actuator!(circuit::PSY.TransformerCircuit, d::ControlledBranch{TapRatio}) =
    PSY.set_tap!(circuit, d.current)
_write_actuator!(circuit::PSY.TransformerCircuit, d::ControlledBranch{PhaseAngle}) =
    PSY.set_alpha!(circuit, d.current)

"""
    write_device_settings!(system::PSY.System, data)

Write solved discrete-control device settings onto the components of `system`. These are tap
ratios and phase-shift angles on the owning `PSY.TransformerCircuit` (of either transformer
arity), and switched shunt settings on their devices. A FACTS device has no field for its solved
reactive output, so none is written. Do nothing when `data` has no controlled devices.

This function writes onto the private copy of the system that the PSS/E exporter holds. It is
internal to the PSS/E export. Do not call it on a user system: the system is an input to
PowerFlows. Use [`write_outputs`](@ref) to store results.

Skip with a warning when `get_time_steps(data) > 1`. A PSY component holds one scalar
setting and cannot represent a per-time-step schedule. Use
[`get_controlled_device_results`](@ref) for the settings at each step.
"""
function write_device_settings!(system::PSY.System, data)
    set = get_controlled_devices(data)
    isnothing(set) && return
    if get_time_steps(data) > 1
        @warn "write_device_settings!: skipped — a PSY component holds a single scalar and \
            cannot round-trip a per-time-step schedule. Use get_controlled_device_results \
            for per-time-step device settings." maxlog = 1
        return
    end
    _write_branch_devices!(system, set.voltage_taps)
    _write_branch_devices!(system, set.flow_taps)
    _write_branch_devices!(system, set.phase_shifters)
    for d in set.shunts
        sa = PSY.get_component(PSY.SwitchedAdmittance, system, d.name)
        if isnothing(sa)
            @warn "write_device_settings!: SwitchedAdmittance \"$(d.name)\" not found in \
                the system; its solved susceptance $(d.current) was NOT written back."
            continue
        end
        if d.psse_convention
            PSY.set_admittance_setting!(sa, d.current)
        else
            realizable = sum(d.block_n .* d.block_dB; init = 0.0)
            if abs(realizable - d.current) <= BOUNDS_TOLERANCE
                PSY.set_number_engaged!(sa, copy(d.block_n))
                PSY.set_admittance_setting!(sa, nothing)
            else
                PSY.set_number_engaged!(sa, zeros(Int, length(d.block_n)))
                PSY.set_admittance_setting!(sa, d.current)
            end
        end
    end
    return
end

"""
Solve the power flow for `pf` and `system`. The function does not change `system`.
Return the results in a dictionary of dataframes.

## Examples

```julia
res = solve_power_flow(pf, sys)
res = solve_power_flow(pf, sys, FlowReporting.BRANCH_FLOWS)
```
"""
function solve_power_flow(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    system::PSY.System;
    kwargs...,
)
    return solve_power_flow(pf, system, FlowReporting.ARC_FLOWS; kwargs...)
end

function solve_power_flow(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    system::PSY.System,
    flow_reporting::FlowReporting.Value;
    kwargs...,
)
    # df_results must be defined in the outer scope first to be visible for return
    df_results = Dict{String, DataFrames.DataFrame}()
    converged = false
    time_step = 1
    data = PowerFlowData(pf, system)

    converged = solve_power_flow!(data; kwargs...)

    if converged
        @info("PowerFlow solve converged, the results are exported in DataFrames")
        df_results = write_results(pf, system, data, time_step, flow_reporting)
    else
        df_results = missing
    end

    return df_results
end

# The AC solve models LCC and VSC lines through `data.lcc` and the DC network, so fixed LCC or
# VSC power in the data would count them a second time.
function _check_no_lcc_vsc_power(data::ACPowerFlowData)
    power = get_bus_lcc_vsc_power(data)
    idx = findfirst(!iszero, power)
    if isnothing(idx)
        return
    end
    (row, t) = Tuple(idx)
    bus = findfirst(==(row), get_bus_lookup(data))
    error(
        "ACPowerFlowData holds the fixed LCC/VSC power $(power[idx]) at bus $bus in time " *
        "step \"$(get_time_step_map(data)[t])\". The AC solve models LCC and VSC " *
        "lines itself, so bus_lcc_vsc_power must be zero for AC data. Generic HVDC " *
        "power belongs in bus_generic_hvdc_power.",
    )
end

_machine_label(machine::Tuple{DataType, String}) = "$(nameof(machine[1])) $(machine[2])"

function _machines_label(machines::Vector{Tuple{DataType, String}})
    if isempty(machines)
        return "no machine"
    end
    return join(_machine_label.(machines), ", ")
end

_unscheduled_bus_label(bus_number::Int, machines::Vector{Tuple{DataType, String}}) =
    "bus $bus_number ($(_machines_label(machines)))"

_unscheduled_bus_label(
    bus_number::Int,
    name::String,
    machines::Vector{Tuple{DataType, String}},
) = "bus $bus_number \"$name\" ($(_machines_label(machines)))"

# "1 PV or REF bus <qualifier>: <listing>", or the count of `n` buses, with "the first ..."
# once `listing` stops at `MAX_LISTED_SHOWN` buses.
_pv_ref_buses_head(n::Int, qualifier::String, listing::String) = _count_and_first(
    n, "1 PV or REF bus $qualifier", "$n PV or REF buses $qualifier", listing)

function _they_have(n::Int)
    if n == 1
        return "It has"
    end
    return "They have"
end

"""
The message of the error for an AC solve with unscheduled buses: the count, then the first
`MAX_LISTED_SHOWN` buses of `buses` with the machines that `record` lists for them.
When a shown bus has no machine, the message names the three ways a bus without one is PV or
REF.
"""
function _unscheduled_buses_message(
    buses::Vector{Int},
    record::Dict{Int, Vector{Tuple{DataType, String}}},
)
    n = length(buses)
    shown = first(buses, MAX_LISTED_SHOWN)
    listing = join((_unscheduled_bus_label(bus, record[bus]) for bus in shown), "; ")
    head = _pv_ref_buses_head(n, "without a voltage target", listing)
    message =
        "The AC power flow has $head. $(_they_have(n)) no voltage setpoint (remote " *
        "regulation or a machine at fixed reactive power); `load_outputs!` on an artifact " *
        "of the solved case supplies the magnitude."
    if any(bus -> isempty(record[bus]), shown)
        message *=
            " A bus with no machine ($(_type_list(LISTED_MACHINE_TYPES))) is " *
            "the key bus of an island, made REF, or " *
            "a PV bus that a device of another type regulates; set its `voltage_setpoint`."
    end
    return message
end

# The AC solve holds a PV or REF bus at its magnitude, so a bus without one cannot be solved.
function _check_scheduled_buses(data::ACPowerFlowData)
    buses = get_unscheduled_buses(data)
    isempty(buses) && return
    throw(ArgumentError(_unscheduled_buses_message(buses, data.unscheduled_buses)))
end

const _PER_CALL_CONTROL_FIELDS = (:check_reactive_power_limits, :q_limit_violation)
# `:pf` is absent on purpose: legacy calls pass it.
const _CONSTRUCTION_ONLY_SOLVE_KWARGS = (
    :threads,
    Tuple(
        k for k in _SOLUTION_PARAMETER_CONTROL_FIELDS if !(k in _PER_CALL_CONTROL_FIELDS)
    )...,
)

function _validate_solve_kwargs(pf::AbstractACPowerFlow, kwargs)
    for k in _CONSTRUCTION_ONLY_SOLVE_KWARGS
        haskey(kwargs, k) && throw(
            ArgumentError(
                "solve_power_flow! takes no `$k` keyword; set it with " *
                "`SolutionParameters` on the power flow model (`n_threads` sets the " *
                "worker count).",
            ),
        )
    end
    check_q = get(kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
    _validate_q_limits_supported(_solver_type(pf), check_q)
    return
end

"""
    solve_power_flow!(data::ACPowerFlowData; kwargs...)

Solve the multiperiod AC power flow problem for the given power flow data.

The bus types can be changed from PV to PQ if the reactive power limits are violated.
The power flow solver settings are taken from the `ACPowerFlow` object stored in `data`.

# Arguments
- [`data::ACPowerFlowData`](@ref ACPowerFlowData): The power flow data containing the grid information and initial conditions.
- `kwargs...`: Additional keyword arguments. If these overlap with those in the 
    `solution_parameters` of the `ACPowerFlow` object, the values in `kwargs` take precedence.

# Keyword Arguments
- `time_steps`: Specifies the time steps to solve. Defaults to sorting and collecting the keys of `get_time_step_map(data)`. The steps must be strictly increasing, or the function throws `ArgumentError`.

The number of tasks solving contiguous chunks of `time_steps` concurrently is the stored
`n_threads` of the model's [`SolutionParameters`](@ref).

The function throws an `ArgumentError` before it solves any time step when a PV or REF bus has
no voltage setpoint and no magnitude was supplied for it (see [`get_unscheduled_buses`](@ref)).
[`load_outputs!`](@ref) on an artifact of the solved case supplies it.
It throws the same way when a device has no active power (see
[`get_missing_active_power_inputs`](@ref)).

# Description
This function solves the AC power flow problem for each time step specified in `data`.
It preallocates memory for the results and iterates over the sorted time steps.
    For each time step, it calls the `_ac_power_flow` function to solve the power flow equations and updates the `data` object with the results.
    If the power flow converges, it updates the active and reactive power injections, as well as the voltage magnitudes and angles for different bus types (REF, PV, PQ), and calculates that time step's branch power flows.
    A failed time step is invalid as a whole.
    The function sets the whole column of injections, voltage magnitudes and angles to `NaN`, inputs included (REF magnitude and angle, PV magnitude, P at PV and PQ buses, Q at PQ buses).
    The function does not set the withdrawals to `NaN`. Shunt and FACTS control can leave their last applied susceptance in the constant-impedance reactive withdrawal.
    After a failed time step, only `data.converged`, `data.exit_status` and `data.iterations` are reliable.
    Every other field of that time step is undefined: flows, LCC, VSC and area-interchange state, and the controlled-device store.
    To re-solve, reset the start point and load the inputs again (for example, `clear_injection_data!`, then fill the injections and withdrawals).
    This does not reset the controlled-device store. A time step with controlled shunts or FACTS cannot be re-solved this way.
    [`get_exit_status`](@ref) tells a time step that converged inside its limits from one that converged with a limit violation.
    If the call throws during a solve, all its time steps have `converged = false` and the status `NOT_SOLVED`. This includes the time steps that the call solved before the error.
    Under `StrictViolation`, a time step with a violation keeps its solved values and has `converged = false`. The call throws after all time steps finish.

# Notes
- If the grid topology changes (e.g., tap positions of transformers or in-service status of branches), the admittance matrices `Yft` and `Ytf` must be updated before that time step's branch flows are computed.

# Examples
```julia
solve_power_flow!(data)
```
"""
function solve_power_flow!(
    data::ACPowerFlowData;
    kwargs...,
)
    pf = get_pf(data)
    _validate_solve_kwargs(pf, kwargs)
    _check_scheduled_buses(data)
    _check_active_power_inputs(data)
    merged_kwargs = merge(get_solver_kwargs(pf), NamedTuple(kwargs))
    merged_kwargs.maxIterations < 1 && error(
        "maxIterations must be >= 1, got $(merged_kwargs.maxIterations) for $(typeof(pf)).",
    )
    sorted_time_steps =
        get(merged_kwargs, :time_steps, sort(collect(keys(get_time_step_map(data)))))
    issorted(sorted_time_steps; lt = <=) ||
        throw(
            ArgumentError(
                "time_steps must be strictly increasing, got $sorted_time_steps.",
            ),
        )
    # This can be done from PSI by directly writing to `data`'s fields; we just don't
    # do it here in PF alone.
    if length(sorted_time_steps) > 1
        @warn(
            "Multi-period AC power flow: each time step is solved independently " *
            "using the same network data. Time-varying generator setpoints or " *
            "limits are not updated between time steps.",
            maxlog = 1,
        )
    end
    # preallocate results
    results = [
        ColumnResult(ExitStatus.NOT_SOLVED, QLimitViolation[]) for _ in sorted_time_steps
    ]
    validate_device_store_width(get_controlled_devices(data), get_time_steps(data))
    _check_no_lcc_vsc_power(data)
    data.exit_status[sorted_time_steps] .= ExitStatus.NOT_SOLVED
    n_work = min(get_n_threads(pf), length(sorted_time_steps))
    try
        if n_work > 1
            _solve_columns_threaded!(
                results, data, pf, sorted_time_steps, n_work, merged_kwargs)
        else
            backend =
                resolve_linear_solver_backend(get(merged_kwargs, :linear_solver, nothing))
            _solve_columns!(
                results, data, pf, sorted_time_steps,
                1:length(sorted_time_steps), backend, merged_kwargs; build_plan = true)
        end
    catch
        # The status of these steps is `NOT_SOLVED`: a flag of an earlier solve does not apply.
        data.converged[sorted_time_steps] .= false
        rethrow()
    end
    ts_converged = [_is_converged(r.status) for r in results]

    # Written after the solves: `improve_x0` reads `converged` as of entry.
    data.converged[sorted_time_steps] .= ts_converged
    data.exit_status[sorted_time_steps] .= [r.status for r in results]
    _warn_load_cut(data, sorted_time_steps[ts_converged])
    _warn_lcc_outside_range(data, sorted_time_steps[ts_converged], "solved")
    if !all(ts_converged)
        failed = sorted_time_steps[.!ts_converged]
        @error "AC power flow did not converge in $(length(failed)) of $(length(ts_converged)) time step(s): $failed"
    end
    _raise_strict_violations!(data, sorted_time_steps, results)

    return all(ts_converged)
end

"""Result of one time step solve: how it ended, and the Q-limit violations that
`StrictViolation` leaves for the caller to raise."""
struct ColumnResult
    status::ExitStatus.Value
    violations::Vector{QLimitViolation}
end

"""The positions of `steps` that one worker of a threaded solve claims. All workers share the
atomic counter `next`, and each iteration takes the next position from it. So a step goes to
the first free worker, and a slow step delays only its own worker.

Each claimed position is recorded in `taken`. The worker writes area results into its own copy
of the area data, and after the tasks finish, [`_merge_worker_area!`](@ref) uses `taken` to
copy those steps back into `data`. `taken` belongs to this worker alone: iterate each instance
from one task only."""
struct ClaimedPositions
    next::Threads.Atomic{Int}
    stop::Int
    taken::Vector{Int}
end
ClaimedPositions(next, stop) = ClaimedPositions(next, stop, Int[])

function Base.iterate(claims::ClaimedPositions, ::Nothing = nothing)
    pos = Threads.atomic_add!(claims.next, 1)
    if pos > claims.stop
        return nothing
    end
    push!(claims.taken, pos)
    return pos, nothing
end
Base.IteratorSize(::Type{ClaimedPositions}) = Base.SizeUnknown()

# `build_plan` is true on the serial driver and on the threaded head step: each builds the
# elimination order after its first converged step. A task never writes the shared order.
# A solve that raised an error leaves its caches in an unknown state. Drop them so that the
# next call rebuilds them. A worker holds its slot's refs, so this also clears the slot.
function _solve_columns!(
    results::Vector{ColumnResult},
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    steps::AbstractVector{Int},
    positions,
    backend::PNM.LinearSolverType,
    merged_kwargs::NamedTuple;
    build_plan::Bool,
)
    flows = Base.RefValue{ArcFlowScratch}()
    cd = get_controlled_devices(data)
    start_types = PSY.ACBusTypes.Value[]
    try
        for pos in positions
            t = steps[pos]
            # The reset writes the setpoint over a negative magnitude, so correct `data` first. The
            # layout of `x0` follows the bus types after the reset.
            _correct_negative_start!(data, t)
            _reset_q_limit_state!(data, t)
            build_plan && _snapshot_start_types!(start_types, data, t)
            kwargs = _correct_negative_x0(
                pf, data, t, get(merged_kwargs, :x0, nothing), merged_kwargs)
            results[pos] = _solve_column!(
                data, pf, t, flows, cd, merge(kwargs, (; make_order = build_plan)))
            build_plan && _settle_lean_plan!(
                pf, backend, data, t, _is_converged(results[pos].status), start_types)
        end
    catch
        data.polar_nr_cache[] = nothing
        data.solver_cache[] = nothing
        rethrow()
    end
    @debug "factorizations on this cache so far" factors = _factor_counts(data)
    return results
end

# Fetched after the solve, so a first solve's fresh polar cache lends its scratch instead of a
# second one being built.
function _column_arc_flows!(slot::Base.RefValue, data::ACPowerFlowData)
    arcs = get_arc_axis(data)
    if !isassigned(slot) || slot[].arcs !== arcs
        slot[] = _arc_flow_scratch(data.polar_nr_cache[], data)
    end
    return slot[]
end

_has_negative_voltage(data::ACPowerFlowData, time_step::Int)::Bool =
    any(<(0.0), view(data.bus_magnitude, :, time_step))

"""Write each bus with `V < 0` as `|V|` at `θ − π`, the same phasor. Return whether there was one.
The result is a start point and not yet a solution: a constant-current load is not even in `V`."""
function _mirror_negative_voltages!(
    Vm::AbstractVector{Float64}, θ::AbstractVector{Float64}, data::ACPowerFlowData,
)::Bool
    any(<(0.0), Vm) || return false
    negative = Vm .< 0.0
    Vm[negative] .*= -1
    θ[negative] .= rem2pi.(θ[negative] .- pi, RoundNearest)
    _align_angles_to_neighbors!(θ, negative, data)
    return true
end

function _mirror_negative_voltages!(data::ACPowerFlowData, time_step::Int)::Bool
    return _mirror_negative_voltages!(
        view(data.bus_magnitude, :, time_step), view(data.bus_angles, :, time_step), data)
end

"""Correct negative voltage magnitudes in the start that `data` holds, with a warning."""
function _correct_negative_start!(data::ACPowerFlowData, time_step::Int)
    _has_negative_voltage(data, time_step) || return
    _warn_negative_start(
        data, view(data.bus_magnitude, :, time_step), "PowerFlowData", time_step)
    _mirror_negative_voltages!(data, time_step)
    return
end

# Return the solver keywords with a corrected copy of `x0`.
# A rectangular or mixed `x0` holds `(e, f)`, which has no sign to correct.
_correct_negative_x0(
    ::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ::Int,
    x0,
    kwargs::NamedTuple,
) = kwargs

function _correct_negative_x0(
    ::ACPolarPowerFlow, data::ACPowerFlowData, time_step::Int, x0::Vector{Float64},
    kwargs::NamedTuple,
)
    bus_types = view(data.bus_type, :, time_step)
    # The solver setup reports a wrong length.
    length(x0) < 2 * length(bus_types) && return kwargs
    # Only a PQ bus holds `(V, θ)`. A PV bus holds `(Q, θ)` and a REF bus holds `(P, Q)`.
    any(
        ix -> bus_types[ix] == PSY.ACBusTypes.PQ && x0[2 * ix - 1] < 0.0,
        eachindex(bus_types),
    ) || return kwargs
    Vm = ones(length(bus_types))
    θ = data.bus_angles[:, time_step]
    for (ix, bt) in enumerate(bus_types)
        if bt == PSY.ACBusTypes.PQ
            Vm[ix] = x0[2 * ix - 1]
        end
        if bt != PSY.ACBusTypes.REF
            θ[ix] = x0[2 * ix]
        end
    end
    negative = findall(<(0.0), Vm)
    _warn_negative_start(data, Vm, "x0", time_step)
    _mirror_negative_voltages!(Vm, θ, data)
    corrected = copy(x0)
    for ix in negative
        corrected[2 * ix - 1] = Vm[ix]
        corrected[2 * ix] = θ[ix]
    end
    return merge(kwargs, (; x0 = corrected))
end

function _warn_negative_start(
    data::ACPowerFlowData, Vm::AbstractVector{Float64}, source::String, time_step::Int,
)
    negative = findall(<(0.0), Vm)
    buses = get_bus_axis(data)[first(negative, PF_MAX_LOG)]
    @warn "The start in $source for time step $time_step has a negative voltage magnitude at \
        $(length(negative)) bus(es), starting with $buses. The solve starts from the same \
        voltages with a positive magnitude and the angle moved by π." maxlog = PF_MAX_LOG
    return
end

# An angle can be past ±π in a large system. Take the turn of 2π that puts each bus of `pending`
# within π of a neighbor, so the angle difference of each arc stays right.
function _align_angles_to_neighbors!(
    θ::AbstractVector{Float64},
    pending::BitVector,
    data::ACPowerFlowData,
)
    lookup = get_bus_lookup(data)
    ends = [(lookup[from], lookup[to]) for (from, to) in get_arc_axis(data)]
    aligned = true
    while aligned
        aligned = false
        for (f, t) in ends
            pending[f] == pending[t] && continue
            ix, neighbor = f, t
            if pending[t]
                ix, neighbor = t, f
            end
            θ[ix] = θ[neighbor] + rem2pi(θ[ix] - θ[neighbor], RoundNearest)
            pending[ix] = false
            aligned = true
        end
    end
    return
end

"""Throw when a converged step of `data` holds a voltage magnitude that is not positive, or an angle
that is not finite. The solve rejects both, so `data` then changed after the solve."""
function _check_solved_voltages(data::ACPowerFlowData, time_step::Int)
    get_converged(data)[time_step] || return
    for (ix, bus) in enumerate(get_bus_axis(data))
        V, θ = data.bus_magnitude[ix, time_step], data.bus_angles[ix, time_step]
        V > 0.0 && isfinite(V) && isfinite(θ) || error(
            "Bus $bus holds the voltage $V pu at $θ rad in the converged time step $time_step. " *
            "An output needs a positive magnitude and a finite angle.",
        )
    end
    return
end
_check_solved_voltages(::PowerFlowData, ::Int) = nothing

function _is_above_voltage_floor(data::ACPowerFlowData, time_step::Int)::Bool
    return !any(<(MIN_VOLTAGE_MAGNITUDE), view(data.bus_magnitude, :, time_step))
end

# A low voltage solution of the network meets the tolerance too, so the user must see it.
function _warn_low_voltages(data::ACPowerFlowData, time_step::Int)
    Vm = view(data.bus_magnitude, :, time_step)
    any(<(LOW_VOLTAGE_WARNING), Vm) || return
    low = findall(<(LOW_VOLTAGE_WARNING), Vm)
    sort!(low; by = i -> Vm[i])
    buses = get_bus_axis(data)[first(low, PF_MAX_LOG)]
    @warn "Time step $time_step converged with a voltage magnitude below $LOW_VOLTAGE_WARNING pu \
        at $(length(low)) bus(es). It can be the low voltage solution of the network, which is \
        not an operating point. The lowest magnitude is $(minimum(Vm)) pu. Buses with the lowest \
        magnitudes: $buses."
    return
end

"""Whether every |V| of the step is at least `MIN_VOLTAGE_MAGNITUDE`. No setting turns
this check off."""
function _voltages_above_floor(data::ACPowerFlowData, time_step::Int)::Bool
    _is_above_voltage_floor(data, time_step) && return true
    Vm = view(data.bus_magnitude, :, time_step)
    low = findall(<(MIN_VOLTAGE_MAGNITUDE), Vm)
    buses = get_bus_axis(data)[first(low, PF_MAX_LOG)]
    @error "Time step $time_step met the tolerance with a voltage magnitude below the floor of " *
           "$MIN_VOLTAGE_MAGNITUDE pu and is reported not converged: $(length(low)) bus(es), " *
           "starting with $buses."
    return false
end

"""
    _voltages_in_band(pf, data, time_step, merged_kwargs) -> Bool

The rectangular form can meet `tol` at a non-physical root (a PQ |V| near 0 from a flat
start). A step with a published PQ |V| outside `vm_validation_range` is not converged.
`validate_voltage_magnitudes = false` turns the check off. Other formulations return `true`.
"""
_voltages_in_band(::AbstractACPowerFlow, ::ACPowerFlowData, ::Int, ::NamedTuple) = true

function _voltages_in_band(
    ::ACRectangularPowerFlow,
    data::ACPowerFlowData,
    time_step::Int,
    merged_kwargs::NamedTuple,
)
    merged_kwargs.validate_voltage_magnitudes || return true
    range = merged_kwargs.vm_validation_range
    n_out = 0
    @inbounds for i in axes(data.bus_magnitude, 1)
        data.bus_type[i, time_step] == PSY.ACBusTypes.PQ || continue
        vm = data.bus_magnitude[i, time_step]
        n_out += !(range.min <= vm <= range.max)
    end
    iszero(n_out) && return true
    _error_out_of_band(data, time_step, range, n_out)
    return false
end

@noinline function _error_out_of_band(
    data::ACPowerFlowData,
    time_step::Int,
    range::MinMax,
    n_out::Int,
)
    bus_numbers = get_bus_axis(data)
    out = Int[]
    vmin, vmax = Inf, -Inf
    for i in axes(data.bus_magnitude, 1)
        data.bus_type[i, time_step] == PSY.ACBusTypes.PQ || continue
        vm = data.bus_magnitude[i, time_step]
        vmin = min(vmin, vm)
        vmax = max(vmax, vm)
        if !(range.min <= vm <= range.max) && length(out) < PF_MAX_LOG
            push!(out, bus_numbers[i])
        end
    end
    @error "Time step $time_step met the tolerance at a non-physical root and is reported " *
           "not converged: |V| outside vm_validation_range $range at $n_out bus(es), " *
           "first $(length(out)): $out; checked |V| in [$vmin, $vmax]."
    return
end

_warn_voltage_collapse!(::AbstractACPowerFlow, ::ACPowerFlowData, ::Int) = return

function _warn_voltage_collapse!(
    ::AbstractACPowerFlow{NewtonRaphsonACPowerFlow},
    data::ACPowerFlowData,
    time_step::Int,
)
    return _warn_smallest_singular_value(data, time_step, "NewtonRaphsonACPowerFlow")
end

function _warn_voltage_collapse!(
    ::AbstractACPowerFlow{TrustRegionACPowerFlow},
    data::ACPowerFlowData,
    time_step::Int,
)
    return _warn_smallest_singular_value(data, time_step, "TrustRegionACPowerFlow")
end

# Reads only `data` of this worker and allocates its own Jacobian and buffers. The polar J is
# built from the voltages in `data`, for every formulation.
@noinline function _warn_smallest_singular_value(
    data::ACPowerFlowData,
    time_step::Int,
    solver_name::String,
)
    _, pv, pq = bus_type_idx(data, time_step)
    isempty(pq) && return
    if !(
        all(isfinite, view(data.bus_magnitude, :, time_step)) &&
        all(isfinite, view(data.bus_angles, :, time_step))
    )
        @warn "Time step $time_step did not converge ($solver_name). The final voltages " *
              "are not finite: the smallest singular value is not computed." maxlog =
            PF_MAX_LOG
        return
    end
    residual = ACPowerFlowResidual(data, time_step)
    J = ACPowerFlowJacobian(data, residual, time_step)
    J(data, time_step)
    pvpq = [pv; pq]
    rows, cols = _block_J_indices(pvpq, pq)
    try
        σ, _, right = _singular_value_decomposition(J.Jv[rows, cols], length(pvpq))
        weakest = get_bus_axis(data)[pq[argmax(abs.(right))]]
        @warn "Time step $time_step did not converge ($solver_name). Smallest singular " *
              "value sigma of the reduced Jacobian at the final voltages: $σ. Weakest bus: " *
              "$weakest. A sigma near zero indicates voltage collapse. A large sigma does not " *
              "exclude it, because the final voltages can be far from a solution." maxlog =
            PF_MAX_LOG
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        @warn "Time step $time_step did not converge ($solver_name). The Jacobian is " *
              "singular at the final voltages: sigma = 0. A sigma near zero indicates " *
              "voltage collapse." maxlog = PF_MAX_LOG
    end
    return
end

"""Solve one time step and write its column: voltages, injections, branch flows, and LCC flows
when the solve converges. Touches no other column of `data`. Returns a [`ColumnResult`](@ref).
`violations` holds the Q-limit violations under `StrictViolation`; the caller raises them."""
function _solve_column!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int,
    flows_slot::Base.RefValue,
    cd::Union{Nothing, ControlledDeviceSet},
    merged_kwargs::NamedTuple,
)
    Yft = data.power_network_matrix.arc_admittance_from_to
    Ytf = data.power_network_matrix.arc_admittance_to_from

    load_device_state!(cd, data, time_step)
    data.iterations[time_step] = 0
    _reset_solve_counters!(data, time_step)
    data.q_limit_rounds[time_step] = 0
    newton_converged =
        _ac_power_flow_with_area_relax!(data, pf, time_step; merged_kwargs...)
    # A loaded Q limit is the start of one solve only, also when that solve has no Q limits.
    data.q_limit_start[:, time_step] .= 0.0
    converged =
        newton_converged && _voltages_above_floor(data, time_step) &&
        _voltages_in_band(pf, data, time_step, merged_kwargs)
    status = ExitStatus.FAILED
    if converged
        status = ExitStatus.CONVERGED
    end
    violations = QLimitViolation[]
    if converged &&
       get(merged_kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
        violations = _q_limit_violations(data, time_step)
        if !isempty(violations)
            status = ExitStatus.CONVERGED_OUT_OF_BOUNDS
        end
        violations = _on_limit_violation(
            get(merged_kwargs, :q_limit_violation, get_q_limit_violation(pf)),
            violations, time_step)
    end
    save_device_state!(cd, data, time_step)
    converged && _warn_low_voltages(data, time_step)
    if converged && _warn_vsc_limit_violations(data, time_step)
        status = ExitStatus.CONVERGED_OUT_OF_BOUNDS
    end

    newton_converged || _warn_voltage_collapse!(pf, data, time_step)

    if OVERWRITE_NON_CONVERGED && !converged
        # A failed solve is invalid as a whole; see the `solve_power_flow!` docstring.
        data.bus_active_power_injections[:, time_step] .= NaN
        data.bus_reactive_power_injections[:, time_step] .= NaN
        data.bus_magnitude[:, time_step] .= NaN
        data.bus_angles[:, time_step] .= NaN
        # A flag of an earlier solve would make this column the start of the next time step.
        data.converged[time_step] = false
    elseif get_lcc_count(data) > 0 && converged
        # calculate branch flows for LCCs: their self-admittances may change.
        V =
            data.bus_magnitude[:, time_step] .*
            exp.(1im .* data.bus_angles[:, time_step])
        for (i, (bus_indices, self_admittances)) in
            enumerate(zip(data.lcc.bus_indices, data.lcc.branch_admittances))
            (rectifier_ix, inverter_ix) = bus_indices
            (rectifier_y, inverter_y) = self_admittances
            S_inverter = V[inverter_ix] * conj(inverter_y * V[inverter_ix])
            S_rectifier = V[rectifier_ix] * conj(rectifier_y * V[rectifier_ix])
            data.lcc.arc_active_power_flow_from_to[i, time_step] =
                real(S_rectifier)
            data.lcc.arc_reactive_power_flow_from_to[i, time_step] =
                imag(S_rectifier)
            data.lcc.arc_active_power_flow_to_from[i, time_step] =
                real(S_inverter)
            data.lcc.arc_reactive_power_flow_to_from[i, time_step] =
                imag(S_inverter)
        end
    end

    flows = _column_arc_flows!(flows_slot, data)
    (; fb_ix, tb_ix, Sft, Stf) = flows
    step_V = flows.V
    # PNM's structs use ComplexF32 and the System stores Float64. Flows computed again from the
    # System voltages differ from these flows by approximately 1e-4.
    _fill_flow_voltages!(step_V, data.polar_nr_cache[], data, time_step)
    mul!(Sft, Yft.data, step_V)
    mul!(Stf, Ytf.data, step_V)
    θ = view(data.bus_angles, :, time_step)
    @inbounds for k in eachindex(fb_ix, tb_ix)
        f = fb_ix[k]
        t = tb_ix[k]
        s_ft = step_V[f] * conj(Sft[k])
        s_tf = step_V[t] * conj(Stf[k])
        data.arc_active_power_flow_from_to[k, time_step] = real(s_ft)
        data.arc_reactive_power_flow_from_to[k, time_step] = imag(s_ft)
        data.arc_active_power_flow_to_from[k, time_step] = real(s_tf)
        data.arc_reactive_power_flow_to_from[k, time_step] = imag(s_tf)
        data.arc_angle_differences[k, time_step] = θ[f] - θ[t]
    end
    return ColumnResult(status, violations)
end

"""Solve `steps` on `n_work` tasks. Each task gets a `_column_worker` view of `data`, so its
Newton workspace and KLU factorization are its own. The workers' caches live in
`data.worker_slots`, so a repeated solve reuses them. The tasks take steps from a shared
counter (`ClaimedPositions`).

All workers must use the same elimination order. Two things give them that order: the polar
[`OrderSource`](@ref), and the first worker's cache, which seeds the caches of the other
workers. A rect/mixed cache holds its own order. When either is missing (`_head_needed`), a
serial head step makes it before the tasks start. The head step solves one step on the first
worker with `build_plan = true`. When that step does not converge, the order stays untried, the
tasks pivot on their own, and the next call runs the head step again.

The tasks run with `build_plan = false`, so they never write the order. A task that rebuilds
the memo for new slack slots cannot make its order, so the driver gives that memo to `data`
after the tasks finish. The next call's head step then makes it. Each worker merges the area
results of the steps it claimed."""
function _solve_columns_threaded!(
    results::Vector{ColumnResult},
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    steps::AbstractVector{Int},
    n_work::Int,
    merged_kwargs::NamedTuple,
)
    backend = _check_threadable(merged_kwargs)
    slots = _worker_slots!(data, n_work)
    workers = [_column_worker(data, steps, s) for s in slots]
    next = Threads.Atomic{Int}(1)
    claims = [ClaimedPositions(next, length(steps)) for _ in workers]
    if _head_needed(pf, data, slots[1])
        pos = Threads.atomic_add!(next, 1)
        push!(claims[1].taken, pos)
        _solve_columns!(
            results, workers[1], pf, steps, pos:pos, backend,
            merged_kwargs; build_plan = true)
    end
    _seed_workers!(data, workers, first(steps))
    @sync for i in eachindex(workers)
        Threads.@spawn _solve_columns!(
            results, workers[i], pf, steps, claims[i], backend,
            merged_kwargs; build_plan = false)
    end
    for i in eachindex(workers)
        _merge_worker_area!(data, workers[i], steps, claims[i].taken)
    end
    _adopt_rebuilt_memo!(data, workers)
    return results
end

function _adopt_rebuilt_memo!(data::ACPowerFlowData, workers::Vector{<:ACPowerFlowData})
    for worker in workers
        memo = worker.ac_jacobian_structure_cache[]
        if !isnothing(memo) && memo !== data.ac_jacobian_structure_cache[] &&
           !_slot_tried(memo)
            data.ac_jacobian_structure_cache[] = memo
            return
        end
    end
    return
end

function _head_needed(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    slot::WorkerSlot,
)
    if _USE_LEAN_LU[] && _plans_lean(pf) &&
       !_slot_tried(data.ac_jacobian_structure_cache[])
        return true
    end
    return isnothing(slot.polar_nr_cache[]) && isnothing(slot.solver_cache[])
end

function _worker_slots!(data::ACPowerFlowData, n::Int)
    slots = data.worker_slots
    while length(slots) < n
        push!(slots, WorkerSlot())
    end
    return view(slots, 1:n)
end

# `seed_step` sets only the initial column swaps of each worker. Each reuse starts a new
# sequence, so any step is correct.
function _seed_workers!(
    data::ACPowerFlowData,
    workers::Vector{<:ACPowerFlowData},
    seed_step::Int,
)
    seed = workers[1].polar_nr_cache[]
    # The head step may have built a new memo (new slack slots); everyone takes it.
    memo = workers[1].ac_jacobian_structure_cache[]
    isnothing(memo) || (data.ac_jacobian_structure_cache[] = memo)
    for i in 2:length(workers)
        worker = workers[i]
        isnothing(memo) || (worker.ac_jacobian_structure_cache[] = memo)
        _drop_stale_cache!(worker, memo)
        _seed_worker!(worker, worker.polar_nr_cache[], seed, memo, seed_step)
        _seed_rect_mixed!(worker, worker.solver_cache[], workers[1].solver_cache[])
    end
    return
end

"""A `PowerFlowData` sharing every time-indexed array of `data` (each task writes only its own
columns) with the slot's solver caches, a private `converged` with every step cleared (so
`improve_x0` never warm-starts from a step), and private copies of the state a solve
mutates outside its column: the controlled-device scratch, the network matrix when
taps are controlled, the LCC branch admittances, and the area-interchange data when it is active.
The worker shares `data`'s Jacobian-structure memo and its `solve_counters`, which are indexed by
time step. See [`SolutionParameters`](@ref)'s
`n_threads` for how results compare to a serial solve."""
function _column_worker(
    data::D,
    steps::AbstractVector{Int},
    slot::WorkerSlot,
) where {D <: ACPowerFlowData}
    converged = copy(data.converged)
    converged[steps] .= false
    cd = get_controlled_devices(data)
    fresh = (
        converged = converged,
        power_network_matrix = _worker_network_matrix(cd, data.power_network_matrix),
        lcc = _override(data.lcc; branch_admittances = copy(data.lcc.branch_admittances)),
        area_interchange = _worker_area_data(data.area_interchange),
        controlled_devices = _worker_devices(cd),
        solver_cache = slot.solver_cache,
        ac_jacobian_structure_cache = Base.RefValue{
            Union{Nothing, ACJacobianStructureCache},
        }(
            nothing,
        ),
        polar_nr_cache = slot.polar_nr_cache,
        worker_slots = WorkerSlot[],
    )
    args = map(f -> get(fresh, f, getfield(data, f)), fieldnames(D))
    worker = D(args...)
    # The worker matrix is a value copy of `data`'s, so the pattern is the same. The memo is
    # shared even when its order is not made: only the head step writes it.
    worker.ac_jacobian_structure_cache[] = data.ac_jacobian_structure_cache[]
    return worker
end

_worker_devices(::Nothing) = nothing
# The per-step stores and the three tap-entry tables stay shared: each step reads and
# writes only its own column, and the entries are read-only after `capture_tap_baseline!`.
function _worker_devices(cd::ControlledDeviceSet)
    return _override(cd;
        voltage_taps = deepcopy(cd.voltage_taps),
        flow_taps = deepcopy(cd.flow_taps),
        phase_shifters = deepcopy(cd.phase_shifters),
        shunts = deepcopy(cd.shunts),
        facts = deepcopy(cd.facts),
    )
end

# Controlled branch devices write only the Y-bus, `Yft` and `Ytf` values. Axes, lookups and the branch
# catalog stay shared: the catalog reaches the System's components, so a deepcopy would copy it.
_worker_network_matrix(::Nothing, matrix) = matrix
function _worker_network_matrix(cd::ControlledDeviceSet, matrix)
    if !_has_branch_devices(cd)
        return matrix
    end
    return _override(matrix;
        data = copy(matrix.data),
        arc_admittance_from_to = _copy_values(matrix.arc_admittance_from_to),
        arc_admittance_to_from = _copy_values(matrix.arc_admittance_to_from),
    )
end

_copy_values(::Nothing) = nothing
_copy_values(m::PNM.ArcAdmittanceMatrix) = _override(m; data = copy(m.data))

# A relax renumbers the working area set across all columns. Shared while inactive, so the
# workers keep hitting the memo, which keys on this object's identity.
function _worker_area_data(aid::AreaInterchangeData)
    if isempty(aid.pristine_areas)
        return aid
    end
    return deepcopy(aid)
end

"""Copy what post-processing reads for the steps the worker claimed back into `data`: the
`pristine_delta_p` and `delta_p` columns and the `relaxed` records. `positions` are the claimed
positions."""
function _merge_worker_area!(
    data::ACPowerFlowData,
    worker::ACPowerFlowData,
    steps::AbstractVector{Int},
    positions::AbstractVector{Int},
)
    aid = data.area_interchange
    isempty(aid.pristine_areas) && return
    worker_aid = worker.area_interchange
    for pos in positions
        t = steps[pos]
        @views aid.pristine_delta_p[:, t] .= worker_aid.pristine_delta_p[:, t]
        @views aid.delta_p[:, t] .= worker_aid.delta_p[:, t]
        if haskey(worker_aid.relaxed, t)
            aid.relaxed[t] = worker_aid.relaxed[t]
        else
            delete!(aid.relaxed, t)
        end
    end
    return
end

# Resolved again here: a per-call `linear_solver` overrides the one checked at construction.
function _check_threadable(merged_kwargs::NamedTuple)
    backend = resolve_linear_solver_backend(get(merged_kwargs, :linear_solver, nothing))
    _check_concurrent_factorization(backend)
    return backend
end

function _check_concurrent_factorization(backend::PNM.LinearSolverType)
    backend === PNM.linear_solver_backend("KLU") && return
    throw(
        ArgumentError(
            "n_threads > 1 requires the KLU linear solver; $(nameof(typeof(backend))) is not " *
            "verified safe under concurrent factorization. Pass linear_solver = \"KLU\" or " *
            "n_threads = 1.",
        ),
    )
end

function _solve_with_q_limits!(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    data::ACPowerFlowData,
    time_step::Int64;
    kwargs...,
)
    return _run_q_limit_rounds!(pf, data, time_step; kwargs...) &&
           _settle_gain_signs!(pf, data, time_step; kwargs...)
end

function _run_q_limit_rounds!(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    data::ACPowerFlowData,
    time_step::Int64;
    kwargs...,
)
    check_reactive_power_limits = get(
        kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
    converged = false
    returns = zeros(Int, size(data.bus_type, 1))

    for round in 1:MAX_REACTIVE_POWER_ITERATIONS
        # `x0` has the layout of the first bus types. A later round starts from the last solution.
        if isone(round)
            converged = _inner_solve!(pf, data, time_step; kwargs...)
        else
            converged = _inner_solve!(pf, data, time_step; _without_x0(kwargs)...)
        end
        check_reactive_power_limits && _count_q_limit_round!(data, time_step)
        # A moved shunt keeps its bus PV; the next round re-solves with the new value.
        converged && check_reactive_power_limits && round < MAX_REACTIVE_POWER_ITERATIONS &&
            _back_off_engine_shunts!(pf, data, time_step) && continue
        # The last round only flips, so a bus that chatters ends PQ at a limit, not PV outside it.
        allow_return = round < MAX_REACTIVE_POWER_ITERATIONS
        if !converged || !check_reactive_power_limits ||
           _apply_q_limits!(data, time_step, allow_return, returns)
            _log_q_limit_flips(data, time_step)
            return converged
        end
    end

    # Iteration cap reached: the last `_apply_q_limits!` flipped one or more PV buses to
    # PQ (and clamped their Q) without a follow-up solve, so `data`'s voltages no longer match
    # its bus types. Pin that final PV/PQ assignment and solve once more so the returned state is
    # self-consistent, then return THAT solve's actual convergence (not a forced `true`) — the
    # classic "fix-as-PQ after N iterations" resolution, rather than discarding a solution that
    # does converge.
    @warn(
        "reactive power limits still oscillating after $MAX_REACTIVE_POWER_ITERATIONS \
        iterations; pinning the final PV/PQ assignment and solving once more"
    )
    _count_q_limit_round!(data, time_step)
    converged = _inner_solve!(pf, data, time_step; _without_x0(kwargs)...)
    _log_q_limit_flips(data, time_step)
    return converged
end

# The value a row backs off to. A continuous device takes the exact value.
_backoff_level(
    ::ContinuousControl, d::AbstractControlledDevice, data::ACPowerFlowData, ts::Int,
    u_old::Float64, u_new::Float64,
) =
    u_new
function _backoff_level(
    ::DiscreteControl,
    d::ControlledSwitchedShunt,
    data::ACPowerFlowData,
    ts::Int,
    u_old::Float64,
    u_new::Float64,
)
    d.continuous && return u_new
    d.current = u_old
    return _pick_level_in_q_limits(d, data, ts, u_new)
end

"""Move each engine shunt row that
regulates its own PV bus until the generator Q of the bus is inside its limits, clamped to the row
rails. The bus holds `|V|`, so the generator Q changes by `Δu·|V|²` and no other bus changes. The
next Q-limit round carries the moved value as the held value of the row. Returns whether a row moved."""
function _back_off_engine_shunts!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
)::Bool
    (_engine_active(pf) && control_tail_length(data) > 0) || return false
    set = data.inner_control
    cd = data.controlled_devices
    moved = false
    for i in eachindex(cd.shunts)
        k = set.offsets.shunts + i
        # A pinned row that the PV-bus rule holds can back off on its grid. The next check keeps
        # only a shunt at its own PV bus.
        set.pinned[k, ts] && !_is_held(set, k, ts) && continue
        # The FACTS stage keeps each shunt at its data setting.
        (set.conflict_held[k] || set.facts_only[ts]) && continue
        row = set.rows[k]
        ix = row.terminal_ix
        (ix == row.regulated_ix &&
         data.bus_type[ix, ts] == PSY.ACBusTypes.PV) || continue
        q = data.bus_reactive_power_injections[ix, ts]
        q_min, q_max = data.bus_reactive_power_bounds[ix, ts]
        excess = q - clamp(q, q_min, q_max)
        abs(excess) <= BOUNDS_TOLERANCE && continue
        u_old = set.u[k, ts]
        u_new = clamp(u_old + excess / data.bus_magnitude[ix, ts]^2, row.u_lo, row.u_hi)
        u_new = _backoff_level(get_device_control(pf), cd.shunts[i], data, ts, u_old, u_new)
        abs(u_new - u_old) <= BOUNDS_TOLERANCE && continue
        set.u[k, ts] = u_new
        if set.pinned[k, ts]
            set.u_fix[k, ts] = u_new
        end
        data.bus_reactive_power_injections[ix, ts] +=
            (u_old - u_new) * data.bus_magnitude[ix, ts]^2
        moved = true
    end
    return moved
end

"""Log the number of buses and VSC converters of column `ts` that the Q-limit loop holds at a limit."""
function _log_q_limit_flips(data::ACPowerFlowData, ts::Int)
    n_flipped = count(view(data.q_limit_flipped, :, ts))
    iszero(n_flipped) ||
        @info "Q limits: $n_flipped bus(es) held at a reactive power limit" maxlog =
            PF_MAX_LOG
    dcn = get_dc_network(data)
    n_held = count(c -> !iszero(dcn.q_limit_side[c, ts]), 1:n_vsc_converters(dcn))
    iszero(n_held) ||
        @info "Q limits: $n_held VSC converter(s) held at a reactive power limit" maxlog =
            PF_MAX_LOG
    return
end

"""Buses of column `ts` that break the Q-limit contract, as `(bus number, Q, Qmin, Qmax, reason)`.
Two kinds count: a PV bus with Q outside its limits, and a bus held at a limit on the wrong
side of its voltage setpoint, with Q inside its limits. A VSC converter that controls an AC voltage
counts in the same way. Read-only."""
function _q_limit_violations(data::ACPowerFlowData, ts::Int)
    bus_numbers = get_bus_axis(data)
    violations = QLimitViolation[]
    for ix in axes(data.bus_type, 1)
        Q_gen = data.bus_reactive_power_injections[ix, ts]
        Q_min, Q_max = data.bus_reactive_power_bounds[ix, ts]
        outside = !(Q_min - BOUNDS_TOLERANCE <= Q_gen <= Q_max + BOUNDS_TOLERANCE)
        if data.bus_type[ix, ts] == PSY.ACBusTypes.PV && outside
            push!(violations,
                (bus_numbers[ix], Q_gen, Q_min, Q_max, "Q outside limits"))
        elseif _should_return_to_pv(data, ix, ts)
            push!(violations,
                (bus_numbers[ix], Q_gen, Q_min, Q_max,
                    "held at a limit on the wrong side of its setpoint"))
        end
    end
    dcn = get_dc_network(data)
    for c in 1:n_vsc_converters(dcn)
        entry = (dcn.converter_ac_bus_number[c], dcn.q_c[c, ts], dcn.q_min[c], dcn.q_max[c])
        if controls_ac_voltage(_converter_mode(dcn, c, ts)) &&
           !iszero(_exceeded_q_limit(dcn, c, ts))
            push!(violations, (entry..., "VSC converter Q outside limits"))
        elseif _should_return_to_ac_voltage(data, c, ts)
            push!(violations,
                (entry...,
                    "VSC converter held at a limit on the wrong side of its setpoint"))
        end
    end
    return violations
end

function _format_q_limit_violations(violations::Vector{QLimitViolation})
    shown = join(
        (
            "bus $(v[1]): $(v[5]), Q = $(v[2]), limits [$(v[3]), $(v[4])]" for
            v in first(violations, PF_MAX_LOG)
        ),
        "; ",
    )
    n_more = length(violations) - PF_MAX_LOG
    n_more > 0 && (shown *= "; and $n_more more")
    return shown
end

_on_limit_violation(::IgnoreViolation, violations::Vector{QLimitViolation}, ::Int) =
    QLimitViolation[]

function _on_limit_violation(::WarnViolation, violations::Vector{QLimitViolation}, ts::Int)
    isempty(violations) && return QLimitViolation[]
    @warn "Q limit violation after the final solve of time step $ts: " *
          _format_q_limit_violations(violations)
    return QLimitViolation[]
end

_on_limit_violation(::StrictViolation, violations::Vector{QLimitViolation}, ::Int) =
    violations

# Runs after the solve and the merge, so a strict violation marks its steps not converged
# and leaves the saved state of every column intact.
function _raise_strict_violations!(
    data::ACPowerFlowData,
    steps::AbstractVector{Int},
    results::Vector{ColumnResult},
)
    failed = findall(r -> !isempty(r.violations), results)
    isempty(failed) && return
    data.converged[steps[failed]] .= false
    error(
        "Q limit violation after the final solve: " *
        join(
            (
                "time step $(steps[p]): " *
                _format_q_limit_violations(results[p].violations)
                for p in failed
            ),
            "; ",
        ),
    )
end

"""Dispatch on `data.controlled_devices` so the discrete-control path is compiled only
for solves that carry a `ControlledDeviceSet`."""
function _ac_power_flow(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)
    _reset_q_limit_state!(data, time_step)
    _sync_fixed_magnitudes!(pf, data, time_step)
    if get(kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
        if isnothing(get(kwargs, :x0, nothing))
            _start_at_q_limits!(data, time_step)
        else
            # `x0` has the layout of the bus types in `data`, so no bus starts at a loaded limit.
            data.q_limit_start[:, time_step] .= 0.0
        end
    end
    return _ac_power_flow(data.controlled_devices, data, pf, time_step; kwargs...)
end

function _ac_power_flow(
    ::Nothing,
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)
    return _solve_with_q_limits!(pf, data, time_step; kwargs...)
end

function _ac_power_flow(
    cd::ControlledDeviceSet,
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)
    _clear_pins!(data, time_step)
    converged = _solve_with_q_limits!(pf, data, time_step; kwargs...)
    converged = _discrete_stage!(
        get_device_control(pf), converged, pf, data, time_step; kwargs...)
    _engine_active(pf) && _classify_facts_saturation!(cd, data, converged, time_step)
    return converged
end

"""Solve from the device settings of a loaded solution. The solve does not search for the settings
again: a new search calculates the gains with all devices held, and at a solution these can have the
wrong sign. With `DiscreteControl` the discrete tier starts with the loaded settings, so it still
corrects a device that leaves its band. Return `false` when the network has no solution near them."""
function _solve_from_loaded_settings!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)::Bool
    set = data.inner_control
    cd = data.controlled_devices
    _clear_pins!(data, time_step)
    _reset_q_limit_state!(data, time_step)
    _sync_fixed_magnitudes!(pf, data, time_step)
    if get(kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
        _start_at_q_limits!(data, time_step)
    end
    _reset_waiting!(set, time_step)
    set.latched[:, time_step] .= false
    set.has_gain[:, time_step] .= false
    _refresh_u0!(set, cd, time_step)
    for k in eachindex(set.rows)
        set.hold[k, time_step] = _structural_hold(data, set, k, time_step)
        _pin_band!(set, data, k, time_step)
    end
    _set_loaded_settings!(data, time_step)
    set.u_fix[:, time_step] .= view(set.u, :, time_step)
    _write_device_actuators!(cd, get_device_control(pf), data, time_step)
    return _solve_at_settings!(get_device_control(pf), pf, data, time_step; kwargs...)
end

# Put the loaded settings in `u`, inside the limits of each device, and the groups at the state of
# their members. A device without a loaded setting (the artifact does not list a device that has
# control only now) starts at its data setting, a FACTS device at its balance.
function _set_loaded_settings!(data::ACPowerFlowData, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    at_data = String[]
    clamped = String[]
    listed = .!isnan.(view(set.loaded_u, :, ts))
    for k in eachindex(set.rows)
        if !listed[k]
            set.u[k, ts] = set.u0[k, ts]
            continue
        end
        u = set.loaded_u[k, ts]
        u_lo, u_hi = _row_rails(data, k, ts)
        if !(u_lo - BOUNDS_TOLERANCE <= u <= u_hi + BOUNDS_TOLERANCE)
            push!(clamped, _control_device_name(cd, set, k))
            u = clamp(u, u_lo, u_hi)
        end
        set.u[k, ts] = u
    end
    balanced = _balance_missing_facts!(data, ts)
    for k in eachindex(set.rows)
        if !listed[k] && !(k in balanced)
            push!(at_data, _control_device_name(cd, set, k))
        end
    end
    for g in eachindex(set.groups)
        set.ξ[g, ts] = _group_state(data, g, k -> listed[k] || k in balanced, ts)
    end
    if !isempty(clamped)
        @warn "Time step $ts: $(length(clamped)) loaded settings are outside the limits of \
            their devices. Each starts at the limit: $(join(clamped, ", "))" maxlog =
            PF_MAX_LOG
    end
    if !isempty(at_data)
        @warn "Time step $ts: the loaded settings do not list $(length(at_data)) devices. \
            Each starts at its data setting: $(join(at_data, ", "))" maxlog = PF_MAX_LOG
    end
    return
end

# Limits of the actuator of row `k` at the start voltages.
function _row_rails(data::ACPowerFlowData, k::Int, ts::Int)::Tuple{Float64, Float64}
    set = data.inner_control
    row = set.rows[k]
    u_lo, u_hi, _, _ = _with_row_device(
        d -> _effective_rails(
            d, row, _terminal_vm(d, row, view(data.bus_magnitude, :, ts))),
        data.controlled_devices,
        set.offsets,
        k,
    )
    return u_lo, u_hi
end

# The state of group `g` at which its members have their start settings: the mean of the shares of
# their ranges, over the members that `has_start` accepts.
function _group_state(data::ACPowerFlowData, g::Int, has_start, ts::Int)::Float64
    set = data.inner_control
    total = 0.0
    n = 0
    for m in set.groups[g].members
        (has_start(m) && !_is_held(set, m, ts)) || continue
        u_lo, u_hi = _row_rails(data, m, ts)
        u0 = clamp(set.u0[m, ts], u_lo, u_hi)
        u = set.u[m, ts]
        range = u_hi - u0
        if u < u0
            range = u0 - u_lo
        end
        iszero(range) && continue
        total += (u - u0) / range
        n += 1
    end
    if iszero(n)
        return 0.5
    end
    return clamp(0.5 + total / (2 * n), 0.0, 1.0)
end

# A FACTS device without a loaded setting starts at the output that agrees with the loaded voltages.
# Return the rows of these devices.
function _balance_missing_facts!(data::ACPowerFlowData, ts::Int)::Vector{Int}
    set = data.inner_control
    balanced = Int[]
    missing_devices = String[]
    for (i, d) in enumerate(data.controlled_devices.facts)
        k = set.offsets.facts + i
        if isnan(set.loaded_u[k, ts]) && !set.waiting[k, ts] &&
           _has_vm_state(data, d.bus_ix, ts)
            set.u[k, ts] = _balancing_facts_output(
                data, d, k, ts, j -> !isnan(set.loaded_u[j, ts]))
            push!(balanced, k)
            push!(missing_devices, _control_device_name(data.controlled_devices, set, k))
        end
    end
    if !isempty(missing_devices)
        @warn "Time step $ts: the loaded settings do not list $(length(missing_devices)) FACTS \
            devices. Each starts at the output that agrees with the loaded voltages: \
            $(join(missing_devices, ", "))" maxlog = PF_MAX_LOG
    end
    return balanced
end

"""`_ac_power_flow` with later attempts that use the FACTS stage (see `_solve_facts_stage!`).
Each attempt starts from the start state of the time step, and only a failure starts the next one.
The first solve after a load of settings starts with `_solve_from_loaded_settings!`.

  - With a `flat_start_stage`: the stage with the signed gain, then the stage with the absolute gain,
    then the solve without the stage.
  - Otherwise: the solve without the stage, then the stage with the absolute gain. When both fail,
    the state is that of the first solve.

With `stop_at_fold` no attempt with the absolute gain runs."""
function _ac_power_flow_with_facts_stage!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)::Bool
    set = data.inner_control
    # `set` is empty without device control.
    if isempty(set.rows)
        return _ac_power_flow(data, pf, time_step; kwargs...)
    end
    start = _snapshot_state(data, time_step)
    if _has_loaded_settings(set, time_step)
        _try_loaded_settings!(data, pf, time_step, start; kwargs...) && return true
        # The later attempts of this call start without the loaded settings.
        start = _snapshot_state(data, time_step)
    end
    retry = !get(kwargs, :stop_at_fold, false)
    if get_flat_start_stage(pf) != FlatStartStage.NONE
        _solve_facts_stage!(data, pf, time_step; kwargs...) && return true
        _restore_stage_start!(data, time_step, start)
        # Only a shunt or FACTS row reads the absolute gain.
        if retry && length(set.rows) > set.offsets.shunts
            _solve_absolute_gain_stage!(data, pf, time_step; kwargs...) && return true
            _restore_stage_start!(data, time_step, start)
        end
        @info "Time step $time_step: the FACTS stage did not converge. The solve starts \
            again without it." maxlog = PF_MAX_LOG
        return _ac_power_flow(data, pf, time_step; kwargs...)
    end
    _ac_power_flow(data, pf, time_step; kwargs...) && return true
    retry || return false
    failed = _snapshot_state(data, time_step)
    hold = set.hold[:, time_step]
    rounds = data.q_limit_rounds[time_step]
    _restore_stage_start!(data, time_step, start)
    _solve_absolute_gain_stage!(data, pf, time_step; kwargs...) && return true
    _restore_state!(data, time_step, failed)
    _restore_settings!(data, time_step, failed)
    set.hold[:, time_step] .= hold
    data.q_limit_rounds[time_step] = rounds
    _write_device_actuators!(
        data.controlled_devices, get_device_control(pf), data, time_step)
    return false
end

# Try the settings of a loaded solution one time. On a failure, return to `start`.
function _try_loaded_settings!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64,
    start::ControlStateSnapshot;
    kwargs...,
)::Bool
    set = data.inner_control
    # `x0` holds its own settings. The start of the load stays.
    if !isnothing(get(kwargs, :x0, nothing))
        set.loaded_u[:, time_step] .= NaN
        return false
    end
    solved =
        _solve_from_loaded_settings!(data, pf, time_step; kwargs...) &&
        _is_above_voltage_floor(data, time_step) &&
        _has_normal_voltages(data, time_step)
    if solved
        _classify_facts_saturation!(data.controlled_devices, data, true, time_step)
    else
        _restore_stage_start!(data, time_step, start)
    end
    set.loaded_u[:, time_step] .= NaN
    return solved
end

# The FACTS stage with the gain of a shunt or FACTS device taken as positive.
function _solve_absolute_gain_stage!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)::Bool
    set = data.inner_control
    @info "Time step $time_step: the solve starts again with only the FACTS devices free, then \
        releases all devices. It takes the gain of a shunt or FACTS device as positive." maxlog =
        PF_MAX_LOG
    set.absolute_gain[time_step] = true
    try
        return _solve_facts_stage!(data, pf, time_step; kwargs...)
    finally
        set.absolute_gain[time_step] = false
    end
end

"""Solve with only the FACTS devices free, as PSS/E does: the taps, phase shifters and shunts stay
at their data settings. Then release them and solve from that state. A solve that ends below the
voltage floor failed: it is no start for the next one. A low voltage solution of the second solve
is a failure."""
function _solve_facts_stage!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)::Bool
    set = data.inner_control
    set.facts_only[time_step] = true
    try
        _ac_power_flow(data, pf, time_step; kwargs...) || return false
    finally
        set.facts_only[time_step] = false
    end
    _is_above_voltage_floor(data, time_step) || return false
    _resume_from_stage!(data, time_step)
    _ac_power_flow(data, pf, time_step; _without_x0(kwargs)...) || return false
    _is_above_voltage_floor(data, time_step) || return false
    _has_normal_voltages(data, time_step) && return true
    @warn "Time step $time_step: the solution of this attempt is a low voltage solution and is \
        rejected." maxlog = PF_MAX_LOG
    return false
end

function _restore_stage_start!(
    data::ACPowerFlowData,
    time_step::Int,
    start::ControlStateSnapshot,
)::Nothing
    _restore_state!(data, time_step, start)
    _restore_settings!(data, time_step, start)
    # The gains of a rejected solution do not hold at the start: the attempt calculates new ones.
    if !isempty(data.inner_control.rows)
        data.inner_control.resume[time_step] = false
    end
    data.q_limit_rounds[time_step] = 0
    load_device_state!(data.controlled_devices, data, time_step)
    return
end

function _restore_settings!(
    data::ACPowerFlowData,
    time_step::Int,
    snap::ControlStateSnapshot,
)::Nothing
    data.q_limit_start[:, time_step] .= snap.q_limit_start
    set = data.inner_control
    isempty(set.rows) && return
    set.u[:, time_step] .= snap.u
    set.u_fix[:, time_step] .= snap.u_fix
    set.ξ[:, time_step] .= snap.ξ
    set.loaded_u[:, time_step] .= snap.loaded_u
    return
end

# The next solve resumes from the stage. It returns each held bus to PV, so `q_limit_start` holds
# these buses at their limit again, as for a loaded solution.
function _resume_from_stage!(data::ACPowerFlowData, ts::Int)::Nothing
    for ix in axes(data.q_limit_flipped, 1)
        if data.q_limit_flipped[ix, ts]
            data.q_limit_start[ix, ts] = data.bus_magnitude[ix, ts]
        end
    end
    _reset_waiting!(data.inner_control, ts)
    data.inner_control.resume[ts] = true
    return
end

"""
    _ac_power_flow_with_area_relax!(data, pf, time_step; kwargs...) -> Bool

Wraps `_ac_power_flow` with greedy-relax handling for embedded area net-interchange
control: on non-convergence with areas still enrolled, de-enroll the worst-`|r_a|` area
and re-solve from the start of the time step (with the loaded device settings, if any); repeat until convergence or exhaustion. Exhaustion while still failing is genuine
network non-convergence plus a terminal diagnostic (`_report_area_interchange_failure`).
Relaxation is never silent: an `@error` at each de-enrollment and a solve-end summary;
converging after a relax still returns `true`.

Resets to the full pristine enrollment at the end of the time step
(`_restore_pristine_area_set!`), and puts back the Jacobian-structure memo saved before the
first de-enrollment, so a relax never carries over to the next step. The
never-enrolled short-circuit deliberately tests the PRISTINE set, not the WORKING one —
a previous time step's relax may have emptied the working set, and short-circuiting on it
would permanently disable area control for the rest of `data`'s lifetime.
"""
function _ac_power_flow_with_area_relax!(
    data::ACPowerFlowData,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    time_step::Int64;
    kwargs...,
)
    isempty(data.area_interchange.pristine_areas) &&
        return _ac_power_flow_with_facts_stage!(data, pf, time_step; kwargs...)
    full_memo = nothing
    delete!(data.area_interchange.relaxed, time_step)
    try
        aid = data.area_interchange
        relaxed_this_step = RelaxedAreaRecord[]
        start = _snapshot_state(data, time_step)
        # The FACTS stage runs before the first area is given up.
        converged = _ac_power_flow_with_facts_stage!(data, pf, time_step; kwargs...)
        while true
            converged && break
            iszero(n_controlled_areas(data)) && break
            gaps = _area_residual_gaps(data, time_step)
            gap, worst_ix = findmax(abs, gaps)
            area = data.area_interchange.areas[worst_ix]
            @error "Area interchange: Newton did not converge with area \"$(area.name)\" " *
                   "controlled (target PDES = $(area.pdes[time_step]), NI gap at the failed " *
                   "iterate = $gap); de-enrolling it and re-solving with the remaining " *
                   "$(n_controlled_areas(data) - 1) controlled area(s)."
            if isempty(relaxed_this_step)
                full_memo = data.ac_jacobian_structure_cache[]
            end
            push!(relaxed_this_step, RelaxedAreaRecord(area.name, area.pdes[time_step]))
            # A failed solve leaves its last iterate, which is no start for the next one.
            _restore_stage_start!(data, time_step, start)
            _deenroll_area!(data, worst_ix)
            # `delta_p` has one row less now.
            start = _snapshot_state(data, time_step)
            # `x0` has one more state than the system without the relaxed area.
            relaxed_kwargs = _without_x0(kwargs)
            converged =
                _has_loaded_settings(data.inner_control, time_step) &&
                _try_loaded_settings!(data, pf, time_step, start; relaxed_kwargs...)
            converged =
                converged || _ac_power_flow(data, pf, time_step; relaxed_kwargs...)
        end
        if !converged
            _report_area_interchange_failure(data, time_step)
            return converged
        end
        _sync_pristine_delta_p!(data, time_step)
        _warn_area_violations(data, time_step)
        isempty(relaxed_this_step) && return converged
        data.area_interchange.relaxed[time_step] = relaxed_this_step
        pristine_tail_of = Dict(a.name => a.tail_ix for a in aid.pristine_areas)
        relaxed_detail = join(
            (
                let tail_ix = pristine_tail_of[r.name],
                    ni_solved = _area_net_interchange(
                        aid.pristine_ties, aid.pristine_dc_ties,
                        aid.pristine_off_area_loads, tail_ix, data, time_step,
                    )

                    "$(r.name) (ni_solved=$(ni_solved), pdes=$(r.pdes), " *
                    "gap=$(ni_solved - r.pdes))"
                end
                for r in relaxed_this_step
            ),
            ", ",
        )
        @error "Area interchange: time step $time_step converged only after relaxing " *
               "$(length(relaxed_this_step)) area(s): $relaxed_detail. Their schedules " *
               "were infeasible given network/tie capacity."
        return converged
    finally
        _restore_pristine_area_set!(data, full_memo)
    end
end

"""Return each Q-limit-flipped bus of column `ts` to PV at its setpoint, then clear the
flip state. Return each held VSC converter to AC voltage control. Leaves `q_limit_rounds` alone."""
function _reset_q_limit_state!(data::ACPowerFlowData, ts::Int)
    for ix in axes(data.q_limit_flipped, 1)
        data.q_limit_flipped[ix, ts] || continue
        _return_to_pv!(data, ix, ts)
    end
    dcn = get_dc_network(data)
    for c in 1:n_vsc_converters(dcn)
        if !iszero(dcn.q_limit_side[c, ts])
            _return_to_ac_voltage!(data, c, ts)
        end
    end
    return
end

# Start the buses that a loaded solution leaves at a Q limit as PQ there. The Q-limit check returns
# them to PV when their voltage passes the setpoint. The start applies to one solve.
function _start_at_q_limits!(data::ACPowerFlowData, ts::Int)
    for ix in axes(data.q_limit_start, 1)
        vm = data.q_limit_start[ix, ts]
        if iszero(vm)
            continue
        end
        data.q_limit_start[ix, ts] = 0.0
        if data.bus_type[ix, ts] == PSY.ACBusTypes.PV
            q_min, q_max = data.bus_reactive_power_bounds[ix, ts]
            data.bus_type[ix, ts] = PSY.ACBusTypes.PQ
            data.q_limit_flipped[ix, ts] = true
            data.bus_magnitude[ix, ts] = vm
            q = data.bus_reactive_power_injections[ix, ts]
            if abs(q - q_max) < abs(q - q_min)
                data.bus_reactive_power_injections[ix, ts] = q_max
            else
                data.bus_reactive_power_injections[ix, ts] = q_min
            end
        end
    end
    return
end

function _return_to_pv!(data::ACPowerFlowData, ix::Int, ts::Int)
    data.bus_type[ix, ts] = PSY.ACBusTypes.PV
    data.bus_magnitude[ix, ts] = data.bus_voltage_setpoint[ix, ts]
    data.q_limit_flipped[ix, ts] = false
    return
end

_fixed_magnitude_types(::ACPolarPowerFlow) = (PSY.ACBusTypes.REF, PSY.ACBusTypes.PV)
_fixed_magnitude_types(::ACRectangularPowerFlow) = (PSY.ACBusTypes.REF,)
_fixed_magnitude_types(::ACMixedPowerFlow) = (PSY.ACBusTypes.REF,)

"""Set `bus_magnitude` of column `ts` to `bus_voltage_setpoint` at every bus whose magnitude the
formulation holds fixed. Rectangular and mixed leave PV and PQ as the `(e, f)` initial guess."""
function _sync_fixed_magnitudes!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
)::Nothing
    fixed = _fixed_magnitude_types(pf)
    for ix in axes(data.bus_type, 1)
        if data.bus_type[ix, ts] in fixed
            data.bus_magnitude[ix, ts] = data.bus_voltage_setpoint[ix, ts]
        end
    end
    return
end

function _any_pv_below_q_min(data::ACPowerFlowData, time_step::Int)::Bool
    for ix in axes(data.bus_type, 1)
        if data.bus_type[ix, time_step] == PSY.ACBusTypes.PV &&
           data.bus_reactive_power_injections[ix, time_step] <
           first(data.bus_reactive_power_bounds[ix, time_step]) - BOUNDS_TOLERANCE
            return true
        end
    end
    return false
end

"""Two-sided Q-limit check. A PV bus outside its Q range flips to PQ with Q clamped, and the flip is
recorded in `q_limit_flipped`. A flipped PQ bus returns to PV when its voltage moved past the
setpoint in the direction that its binding limit cannot hold, unless `allow_return` is false or
the bus returned `MAX_Q_LIMIT_RETURNS` times (`returns` counts them): buses that are close to each
other can return together and break their limits together in each round. The same rules apply to
the VSC converters that control an AC voltage (`_apply_converter_q_limits!`).
Returns `true` when no bus or converter changed."""
function _apply_q_limits!(
    data::ACPowerFlowData,
    time_step::Int64,
    allow_return::Bool = true,
    returns::Vector{Int} = zeros(Int, size(data.bus_type, 1)),
)
    within_limits = true
    # Two generators close to each other with different setpoints exchange a large reactive power in
    # a solve without limits. When both take their limits, the voltage can collapse. So the first
    # round changes only the buses below Q_min, and the exchange stops.
    lower_limits_first =
        data.q_limit_rounds[time_step] == 1 && _any_pv_below_q_min(data, time_step)
    for ix in axes(data.bus_type, 1)
        bt = data.bus_type[ix, time_step]
        Q_gen = data.bus_reactive_power_injections[ix, time_step]
        Q_min, Q_max = data.bus_reactive_power_bounds[ix, time_step]
        if bt == PSY.ACBusTypes.PV
            if !(Q_min - BOUNDS_TOLERANCE <= Q_gen <= Q_max + BOUNDS_TOLERANCE)
                within_limits = false
                if lower_limits_first && Q_gen > Q_max
                    continue
                end
                data.bus_type[ix, time_step] = PSY.ACBusTypes.PQ
                data.q_limit_flipped[ix, time_step] = true
                data.bus_reactive_power_injections[ix, time_step] =
                    clamp(Q_gen, Q_min, Q_max)
            end
        elseif allow_return && returns[ix] < MAX_Q_LIMIT_RETURNS &&
               _should_return_to_pv(data, ix, time_step)
            within_limits = false
            returns[ix] += 1
            _return_to_pv!(data, ix, time_step)
        end
    end
    # Keep this call on the left of `&&`: it must also run when a bus changed.
    return _apply_converter_q_limits!(data, time_step, allow_return, returns) &&
           within_limits
end

"""Whether bus `ix`, held PQ at a Q limit, sits on the side of its setpoint that the generator Q
can correct: at Qmax with |V| above the setpoint, or at Qmin with |V| below it, by more than
`BOUNDS_TOLERANCE`. A zero Q band never returns: the generator has no Q to move, so the bus would
flip back each round."""
function _should_return_to_pv(data::ACPowerFlowData, ix::Int, ts::Int)
    (data.bus_type[ix, ts] == PSY.ACBusTypes.PQ && data.q_limit_flipped[ix, ts]) ||
        return false
    Q_gen = data.bus_reactive_power_injections[ix, ts]
    Q_min, Q_max = data.bus_reactive_power_bounds[ix, ts]
    Q_max - Q_min > 2 * BOUNDS_TOLERANCE || return false
    vm = data.bus_magnitude[ix, ts]
    vset = data.bus_voltage_setpoint[ix, ts]
    at_max = Q_gen >= Q_max - BOUNDS_TOLERANCE && vm > vset + BOUNDS_TOLERANCE
    at_min = Q_gen <= Q_min + BOUNDS_TOLERANCE && vm < vset - BOUNDS_TOLERANCE
    return at_max || at_min
end

function bus_type_idx(
    data::ACPowerFlowData,
    time_step::Int64 = 1,
    bus_types::Tuple{Vararg{PSY.ACBusTypes.Value}} = (
        PSY.ACBusTypes.REF,
        PSY.ACBusTypes.PV,
        PSY.ACBusTypes.PQ,
    ),
)
    # Find indices for each bus type
    return [
        findall(==(bus_type), data.bus_type[:, time_step]) for bus_type in bus_types
    ]
end

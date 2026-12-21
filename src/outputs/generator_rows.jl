"""
The power of the machines of one type that a generator output lists, per unit on the system
base, as [`generator_output_rows`](@ref) returns it. `values` is `length(names) × n_time_steps`,
and `names` is sorted.
"""
struct GeneratorRows
    names::Vector{String}
    values::Matrix{Float64}
end

"""The sorted names of the machines of `rows`."""
get_names(rows::GeneratorRows) = rows.names

"""The power of the machines of `rows`: one row per name, one column per time step."""
get_values(rows::GeneratorRows) = rows.values

"""
    initial_bus_types(data::PowerFlowData, sys::PSY.System) -> Vector{PSY.ACBusTypes.Value}

The type of each bus of `data` when the solve starts, in the row order of `data`, recomputed
from `sys` with the rules of the data build ([`_start_bus_types`](@ref)): a SLACK bus
normalized to PV or PQ, the key bus of each island promoted to REF, a PV or REF bus without a
source demoted to PQ under `correct_bustypes`, a PV or REF bus without a regulating device
demoted to PQ, and the buses that a network reduction merged typed as their highest type.
The solve overwrites `get_bus_type(data)`: a Q-limit check switches a PV bus to PQ. The islands
are those that the data build used. Unlike the build, it does not warn about the buses demoted
for having no regulating device. It does log the other warnings of the build's bus type rules
again, on every call: a SLACK bus normalized to PQ, an island and its key bus made REF, a PV or
REF bus without a source under `correct_bustypes`, and a PQ bus with a generator. Each of those
warnings stops after `PF_MAX_LOG` (10) messages in a Julia session. [`write_outputs`](@ref)
calls it, and so does [`load_outputs!`](@ref) when the model holds machine datasets or a failed
solve left NaN injections, so for a parsed case they repeat those warnings of the build.
"""
function initial_bus_types(data::PowerFlowData, sys::PSY.System)
    nrd = get_network_reduction_data(data)
    pf = get_pf(data)
    return _start_bus_types(
        pf,
        get_bus_lookup(data),
        PNM.get_bus_reduction_map(nrd),
        PNM.get_reverse_bus_search_map(nrd),
        sys,
        get_correct_bustypes(data),
        _subnetworks(pf, sys, _island_matrix(data)),
    )
end

# The matrix of `data` that holds the islands of the Ybus that the data build used: that Ybus
# for AC data, and the ABA matrix built from it for DC data.
_island_matrix(data::ACPowerFlowData) = get_power_network_matrix(data)
_island_matrix(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData}) =
    get_aux_network_matrix(data)
_island_matrix(data::ABAPowerFlowData) = get_power_network_matrix(data)

"""
    generator_output_rows(::Type{T}, data::PowerFlowData, sys::PSY.System) -> Dict{DataType, GeneratorRows}
    generator_output_rows(::Type{T}, data::PowerFlowData, sys::PSY.System, start::Vector{PSY.ACBusTypes.Value})

For each device type, the available machines (`Generator`, `Storage`, `Source` and
`SynchronousCondenser`) at the buses that `data` keeps, and the power of output `T` of each at
each time step of `data`, per unit on the system base. [`PowerFlowGeneratorActivePower`](@ref)
and [`PowerFlowGeneratorReactivePower`](@ref) list the same machines. A `SynchronousCondenser`
has zero active power. The function does not write to `sys`.

`start` holds the start type of each bus row, as [`initial_bus_types`](@ref)`(data, sys)`
returns it; the three-argument form computes it. A caller that builds both outputs passes it,
so the start types are computed once.

Where the power of a bus row is a state of the solve at a time step, its machines share the
solved value. Elsewhere each machine holds the setpoint it contributes to the injections.

  - Q is a state at a row whose start type is PV or REF, so a bus that a Q-limit check
    switched from PV to PQ keeps the shares of the clamped Q.
    [`_split_reactive_power`](@ref) shares it: a machine that does not regulate keeps its
    setpoint, and the regulating machines share the rest.
  - P is a state at a REF row, at the slack bus of a controlled area whose schedule the solve
    enforces at the time step, and at a row where a device has a nonzero slack participation
    factor at the time step. [`_split_active_power`](@ref) shares it, with the participation
    factors of the time step. At the slack bus of a controlled area, the solved P adds the
    area's converged `ΔP_a`.

At a Q state row, the machines share Q in proportion to their split P where P is also a
state, and to their active power setpoints elsewhere. The machines at the buses that a network
reduction merged into one row share the value of that row. Data that was not solved holds the
start injections of the build, which the rows split by the same rules. A time step whose solve
failed holds NaN in every row.

The rows assume that the injections of `data` are those of the data build from `sys`. Throw an
`ArgumentError`, naming the bus and the time step, where the injection of a row whose power is
not a state differs from the power that the devices of the row add at the build, as when a
caller set the injections after the build (`clear_injection_data!`,
[`add_active_power!`](@ref), [`add_reactive_power!`](@ref)). DC data holds no reactive power,
so its `PowerFlowGeneratorReactivePower` rows throw an `ArgumentError`. Throw an
`ArgumentError` when `start` does not have one entry per bus row.
"""
function generator_output_rows(
    ::Type{T},
    data::PowerFlowData,
    sys::PSY.System,
) where {T <: PowerFlowGeneratorOutputType}
    return generator_output_rows(T, data, sys, initial_bus_types(data, sys))
end

function generator_output_rows(
    ::Type{T},
    data::PowerFlowData,
    sys::PSY.System,
    start::Vector{PSY.ACBusTypes.Value},
) where {T <: PowerFlowGeneratorOutputType}
    n_rows = length(get_bus_lookup(data))
    if length(start) != n_rows
        throw(
            ArgumentError(
                "$(entry_name(T)) rows need one start bus type per bus row of the power " *
                "flow data ($n_rows); got $(length(start)).",
            ),
        )
    end
    row_devices = _row_devices(data, sys)
    buses =
        PSY.ACBus[PSY.get_component(PSY.ACBus, sys, n) for n in bus_axis_labels(data, sys)]
    listed_rows = Tuple{Int, Vector{Int}}[]
    listed = PSY.StaticInjection[]
    for (ix, devices) in enumerate(row_devices)
        positions = _listed_positions(devices)
        if !isempty(positions)
            push!(listed_rows, (ix, positions))
            append!(listed, devices[positions])
        end
    end
    n_time_steps = length(get_time_step_map(data))
    values = Matrix{Float64}(undef, length(listed), n_time_steps)
    for t in 1:n_time_steps
        P_gen = _solved_bus_active_power(data, t)
        enforced_slack_rows = _enforced_area_slack_rows(data, t)
        offset = 0
        for (ix, positions) in listed_rows
            devices = row_devices[ix]
            splits_active =
                _active_power_is_state(start[ix]) || ix in enforced_slack_rows ||
                _row_participates_in_slack(data, devices, t)
            values[(offset + 1):(offset + length(positions)), t] .= _row_power(
                T,
                data,
                devices,
                positions,
                buses[ix],
                start[ix],
                splits_active,
                P_gen[ix],
                get_bus_reactive_power_injections(data)[ix, t],
                t,
            )
            offset += length(positions)
        end
    end
    return _generator_rows_by_type(listed, values)
end

function generator_output_rows(
    ::Type{PowerFlowGeneratorReactivePower},
    ::PowerFlowData{<:AbstractDCPowerFlow},
    ::PSY.System,
    ::Vector{PSY.ACBusTypes.Value},
)
    throw(
        ArgumentError(
            "$(entry_name(PowerFlowGeneratorReactivePower)) rows need the reactive power " *
            "of an AC power flow; a DC power flow holds none.",
        ),
    )
end

"""The positions in `devices` of the machines that the generator outputs list: the
`Generator`, `Storage`, `Source` and `SynchronousCondenser` devices."""
_listed_positions(devices::Vector{PSY.StaticInjection}) =
    findall(_is_listed_machine, devices)

"""The rows of `data` that are the slack bus of a controlled area whose schedule the solve
enforces at `time_step`: an area enrolled at the build that the relax loop did not de-enroll
at that step."""
function _enforced_area_slack_rows(data::PowerFlowData, time_step::Int)
    aid = get_area_interchange_data(data)
    relaxed_names = _relaxed_area_names(aid, time_step)
    return Set{Int}(
        area.slack_bus_ix for area in aid.pristine_areas if !(area.name in relaxed_names)
    )
end

"""The slack participation factor of `device` in `factors`, keyed by concrete type and name,
or 0.0 when `factors` gives it none."""
_slack_participation_factor(
    factors::Dict{Tuple{DataType, String}, Float64},
    device::PSY.StaticInjection,
) = get(factors, (typeof(device), PSY.get_name(device)), 0.0)

"""Whether a device of a row has a nonzero slack participation factor at `time_step`."""
function _row_participates_in_slack(
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    time_step::Int,
)
    gspf = get_computed_gspf(data)
    if isempty(gspf)
        return false
    end
    return any(d -> !iszero(_slack_participation_factor(gspf[time_step], d)), devices)
end

"""
The power of output `T` of the devices at `positions` of a row at `time_step`. Where the
quantity is a state of the row (P when `splits_active`, Q when `start` is PV or REF), their
shares of the solved power; elsewhere their setpoints, after
[`_check_built_injection`](@ref). NaN when the solve of the step failed, which leaves NaN in
the injections.
"""
function _row_power(
    ::Type{PowerFlowGeneratorActivePower},
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    positions::Vector{Int},
    bus::PSY.ACBus,
    ::PSY.ACBusTypes.Value,
    splits_active::Bool,
    P_gen::Float64,
    ::Float64,
    time_step::Int,
)
    if isnan(P_gen)
        return fill(NaN, length(positions))
    end
    if !splits_active
        _check_built_injection(
            PowerFlowGeneratorActivePower,
            data,
            devices,
            bus,
            P_gen,
            time_step,
        )
        return Float64[_active_start(devices[i]) for i in positions]
    end
    active_power = _row_active_power(data, devices, bus, splits_active, P_gen, time_step)
    return active_power[positions]
end

function _row_power(
    ::Type{PowerFlowGeneratorReactivePower},
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    positions::Vector{Int},
    bus::PSY.ACBus,
    start::PSY.ACBusTypes.Value,
    splits_active::Bool,
    P_gen::Float64,
    Q_gen::Float64,
    time_step::Int,
)
    if isnan(P_gen) || isnan(Q_gen)
        return fill(NaN, length(positions))
    end
    if !_reactive_power_is_state(start)
        _check_built_injection(
            PowerFlowGeneratorReactivePower,
            data,
            devices,
            bus,
            Q_gen,
            time_step,
        )
        return Float64[_reactive_start(devices[i]) for i in positions]
    end
    active_power = _row_active_power(data, devices, bus, splits_active, P_gen, time_step)
    reactive_power = _split_reactive_power(
        devices,
        active_power,
        Q_gen,
        bus,
        DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    return reactive_power[positions]
end

"""The power of output `T` that `devices`, the devices of one row, add to the injection of
the row at the data build (`_get_injections!`): the sum of the start values of those
that inject that power, a converter's DC power order included."""
function _built_injection(
    ::Type{PowerFlowGeneratorActivePower},
    pf::PowerFlowEvaluationModel,
    devices::Vector{PSY.StaticInjection},
)
    total = 0.0
    for device in devices
        if _injects_active_power(pf, device)
            total += _active_start(device)
        end
    end
    return total
end

function _built_injection(
    ::Type{PowerFlowGeneratorReactivePower},
    pf::PowerFlowEvaluationModel,
    devices::Vector{PSY.StaticInjection},
)
    total = 0.0
    for device in devices
        if _injects_reactive_power(pf, device)
            total += _reactive_start(device)
        end
    end
    return total
end

"""
Throw an `ArgumentError` when `injection`, the power of output `T` in `data` at a row where
that power is not a state at `time_step`, differs from the power that `devices`, the devices
of the row, add at the data build ([`_built_injection`](@ref)) by more than
`BUILT_INJECTION_TOLERANCE`. The rows of the machines there hold their setpoints in the
`System`, so they would not sum to the injection that the solve used. That happens when a
caller sets the injections after the build, for example with `clear_injection_data!` and
[`add_active_power!`](@ref) or [`add_reactive_power!`](@ref). Where P is not a state, the
solved P of the row is its injection.
"""
function _check_built_injection(
    ::Type{T},
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    bus::PSY.ACBus,
    injection::Float64,
    time_step::Int,
) where {T <: PowerFlowGeneratorOutputType}
    built = _built_injection(T, get_pf(data), devices)
    if abs(injection - built) > BUILT_INJECTION_TOLERANCE
        throw(
            ArgumentError(
                "$(entry_name(T)) rows of $(_bus_label(bus)) at time step $time_step: the " *
                "devices there add $built pu (system base) to the injection at the data " *
                "build from the System, but the injection in the power flow data is " *
                "$injection pu. The rows hold the System setpoints where the power is not " *
                "a state of the solve, so the injections must be those of the data build, " *
                "not injections set after it (for example with `$(_injection_setter(T))`).",
            ),
        )
    end
    return
end

"""The name of the function that adds to the injection of output `T` in power flow data:
[`add_active_power!`](@ref) or [`add_reactive_power!`](@ref)."""
_injection_setter(::Type{PowerFlowGeneratorActivePower}) = "add_active_power!"
_injection_setter(::Type{PowerFlowGeneratorReactivePower}) = "add_reactive_power!"

"""The active power of every device of a row at `time_step`, aligned with `devices`: the
split of the solved `P_gen` when `splits_active` ([`_split_active_power`](@ref), with the
participation factors of the step under distributed slack), else their setpoints."""
function _row_active_power(
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    bus::PSY.ACBus,
    splits_active::Bool,
    P_gen::Float64,
    time_step::Int,
)
    if !splits_active
        return Float64[_active_start(d) for d in devices]
    end
    gspf = get_computed_gspf(data)
    if isempty(gspf)
        return _split_active_power(
            devices,
            P_gen,
            nothing,
            bus,
            DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        )
    end
    return _split_active_power(
        devices,
        P_gen,
        gspf[time_step],
        bus,
        DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
end

"""The solved active power of each row of `data` at `time_step`: the bus injection, plus at
the slack bus of a controlled area the area's converged `ΔP_a`, which the solve applies to
the bus balance and not to the injection (see [`_area_beyond_limits`](@ref))."""
function _solved_bus_active_power(data::PowerFlowData, time_step::Int)
    P_gen = get_bus_active_power_injections(data)[:, time_step]
    aid = get_area_interchange_data(data)
    relaxed_names = _relaxed_area_names(aid, time_step)
    for area in aid.pristine_areas
        P_gen[area.slack_bus_ix] +=
            _solved_area_delta_p(aid, area, relaxed_names, time_step)
    end
    return P_gen
end

"""Per row of `data`, the available devices whose power its bus injections hold: those at
every bus that a network reduction merged into the row, in bus number order."""
function _row_devices(data::PowerFlowData, sys::PSY.System)
    nrd = get_network_reduction_data(data)
    bus_lookup = get_bus_lookup(data)
    reverse_bus_search_map = PNM.get_reverse_bus_search_map(nrd)
    removed_buses = _removed_buses(data, sys)
    bus_injectors = _build_bus_injector_map(get_pf(data), sys)
    row_devices = [PSY.StaticInjection[] for _ in 1:length(bus_lookup)]
    for bus_no in sort!([n for n in keys(bus_injectors) if !(n in removed_buses)])
        ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, bus_no)
        append!(row_devices[ix], bus_injectors[bus_no])
    end
    return row_devices
end

"""`devices` and their `values`, one row each, grouped by device type and sorted by name."""
function _generator_rows_by_type(
    devices::Vector{PSY.StaticInjection},
    values::Matrix{Float64},
)
    positions_by_type = Dict{DataType, Vector{Int}}()
    for (i, device) in enumerate(devices)
        push!(get!(Vector{Int}, positions_by_type, typeof(device)), i)
    end
    rows = Dict{DataType, GeneratorRows}()
    for (U, positions) in positions_by_type
        names = PSY.get_name.(devices[positions])
        order = sortperm(names)
        rows[U] = GeneratorRows(names[order], values[positions[order], :])
    end
    return rows
end

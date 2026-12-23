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
    initial_bus_types(data::PowerFlowData) -> Vector{PSY.ACBusTypes.Value}

The type of each bus row of `data` at the data build ([`_start_bus_types`](@ref)). It can differ
from `get_bus_type(data)` after a solve, since a Q-limit check switches a PV bus to PQ. See
[Setpoints and the Outputs Artifact](@ref).
"""
initial_bus_types(data::PowerFlowData) = data.start_bus_type

# The matrix of `data` that holds the islands of the Ybus that the data build used: that Ybus
# for AC data, and the ABA matrix built from it for DC data.
_island_matrix(data::PowerFlowData) = get_power_network_matrix(data)
_island_matrix(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData}) =
    get_aux_network_matrix(data)

"""
    generator_output_rows(::Type{T}, data::PowerFlowData, sys::PSY.System) -> Dict{DataType, GeneratorRows}
    generator_output_rows(::Type{T}, data::PowerFlowData, sys::PSY.System, start::Vector{PSY.ACBusTypes.Value})

The rows of output `T` ([`PowerFlowGeneratorActivePower`](@ref) or
[`PowerFlowGeneratorReactivePower`](@ref)) by device type: the power of each available
`Generator`, `Storage`, `Source` and `SynchronousCondenser` at a bus that `data` keeps, at each
time step of `data`, per unit on the system base. A machine holds its share of the solved power
where that power is a state of its bus row, and its setpoint elsewhere. A time step whose solve
failed holds NaN. The function does not write to `sys`. See
[Setpoints and the Outputs Artifact](@ref) for the split rules.

`start` holds the start type of each bus row, as [`initial_bus_types`](@ref) returns it; the
three-argument form computes it.

Throw an `ArgumentError`, naming the bus and the time step, where the injection of a row whose
power is not a state differs from the power that its devices add at the data build (injections
set after the build). Throw an `ArgumentError` for `PowerFlowGeneratorReactivePower` rows of DC
data, and when `start` does not have one entry per bus row.
"""
function generator_output_rows(
    ::Type{T},
    data::PowerFlowData,
    sys::PSY.System,
) where {T <: PowerFlowGeneratorOutputType}
    return generator_output_rows(T, data, sys, initial_bus_types(data))
end

function generator_output_rows(
    ::Type{T},
    data::PowerFlowData,
    sys::PSY.System,
    start::Vector{PSY.ACBusTypes.Value},
) where {T <: PowerFlowGeneratorOutputType}
    if !has_output(T, data)
        throw(
            ArgumentError(
                "$(entry_name(T)) rows need the reactive power of an AC power flow; a DC " *
                "power flow holds none.",
            ),
        )
    end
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
        positions = findall(_is_listed_machine, devices)
        if !isempty(positions)
            push!(listed_rows, (ix, positions))
            append!(listed, devices[positions])
        end
    end
    built = _built_injections(T, data, sys)
    n_time_steps = length(get_time_step_map(data))
    values = Matrix{Float64}(undef, length(listed), n_time_steps)
    P_gen = Vector{Float64}(undef, n_rows)
    for t in 1:n_time_steps
        enforced_slack_rows = _solved_bus_active_power!(P_gen, data, t)
        offset = 0
        for (ix, positions) in listed_rows
            devices = row_devices[ix]
            adjusted =
                ix in enforced_slack_rows || _row_participates_in_slack(data, devices, t)
            values[(offset + 1):(offset + length(positions)), t] .= _row_power(
                T,
                data,
                devices,
                positions,
                buses[ix],
                start[ix],
                adjusted,
                P_gen[ix],
                get_bus_reactive_power_injections(data)[ix, t],
                built[ix] + _supplied_power(T, data, devices, t),
                t,
            )
            offset += length(positions)
        end
    end
    return _generator_rows_by_type(listed, values)
end

# The slack participation factors of `time_step`, empty without distributed slack.
function _step_participation(data::PowerFlowData, time_step::Int)
    gspf = get_computed_gspf(data)
    if isempty(gspf)
        return Dict{Tuple{DataType, String}, Float64}()
    end
    return gspf[time_step]
end

"""Whether a device of a row has a nonzero slack participation factor at `time_step`."""
function _row_participates_in_slack(
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    time_step::Int,
)
    factors = _step_participation(data, time_step)
    if isempty(factors)
        return false
    end
    return any(d -> !iszero(get(factors, (typeof(d), PSY.get_name(d)), 0.0)), devices)
end

# The power that `add_active_power!` supplied for the null setpoints of the devices of a row.
function _supplied_power(
    ::Type{PowerFlowGeneratorActivePower},
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    time_step::Int,
)
    supplied = data.supplied_active_inputs
    total = 0.0
    isempty(supplied) && return total
    for device in devices
        key = (typeof(device), PSY.get_name(device))
        if haskey(supplied, key)
            total += supplied[key][time_step]
        end
    end
    return total
end

_supplied_power(
    ::Type{PowerFlowGeneratorReactivePower},
    ::PowerFlowData,
    ::Vector{PSY.StaticInjection},
    ::Int,
) = 0.0

# The power of a device where the power is a target of the solve.
_target_power(::Type{PowerFlowGeneratorActivePower}, data, device, time_step) =
    _input_active_power(data, device, time_step)
_target_power(::Type{PowerFlowGeneratorReactivePower}, data, device, time_step) =
    _reactive_start(device)

_row_injection(::Type{PowerFlowGeneratorActivePower}, P_gen, _) = P_gen
_row_injection(::Type{PowerFlowGeneratorReactivePower}, _, Q_gen) = Q_gen

"""
The power of output `T` of the devices at `positions` of a row at `time_step`. Where the
quantity is a state of the row for the writer (`_writer_power_is_state`), their shares of the
solved power; elsewhere their setpoints, after `_check_built_injection` against `built`, the
injection of the row at the data build. NaN when the solve of the step failed, which leaves NaN
in the injections.
"""
function _row_power(
    ::Type{T},
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    positions::Vector{Int},
    bus::PSY.ACBus,
    start::PSY.ACBusTypes.Value,
    adjusted::Bool,
    P_gen::Float64,
    Q_gen::Float64,
    built::Float64,
    time_step::Int,
) where {T <: PowerFlowGeneratorOutputType}
    injection = _row_injection(T, P_gen, Q_gen)
    if isnan(P_gen) || isnan(injection)
        return fill(NaN, length(positions))
    end
    if !_writer_power_is_state(T, start, adjusted)
        _check_built_injection(T, bus, injection, built, time_step)
        return Float64[_target_power(T, data, devices[i], time_step) for i in positions]
    end
    splits_active = _writer_power_is_state(PowerFlowGeneratorActivePower, start, adjusted)
    active_power = _row_active_power(data, devices, bus, splits_active, P_gen, time_step)
    return _split_row(T, devices, active_power, Q_gen, bus)[positions]
end

_split_row(
    ::Type{PowerFlowGeneratorActivePower},
    ::Vector{PSY.StaticInjection},
    active_power::Vector{Float64},
    ::Float64,
    ::PSY.ACBus,
) = active_power

_split_row(
    ::Type{PowerFlowGeneratorReactivePower},
    devices::Vector{PSY.StaticInjection},
    active_power::Vector{Float64},
    Q_gen::Float64,
    bus::PSY.ACBus,
) = _split_reactive_power(
    devices, active_power, Q_gen, bus, DEFAULT_MAX_REDISTRIBUTION_ITERATIONS)

# The injection of output `T` of each row at the data build from `sys`, a converter's DC power
# order included.
function _built_injections(
    ::Type{T},
    data::PowerFlowData,
    sys::PSY.System,
) where {T <: PowerFlowGeneratorOutputType}
    bus_lookup = get_bus_lookup(data)
    active = zeros(length(bus_lookup))
    reactive = zeros(length(bus_lookup))
    _get_injections!(
        get_pf(data),
        active,
        reactive,
        PSY.StaticInjection[],
        PSY.StaticInjection[],
        bus_lookup,
        PNM.get_reverse_bus_search_map(get_network_reduction_data(data)),
        _removed_buses(data, sys),
        sys,
    )
    return _row_injection(T, active, reactive)
end

function _check_built_injection(
    ::Type{T},
    bus::PSY.ACBus,
    injection::Float64,
    built::Float64,
    time_step::Int,
) where {T <: PowerFlowGeneratorOutputType}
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
        return Float64[_input_active_power(data, d, time_step) for d in devices]
    end
    return _split_active_power(
        devices,
        P_gen,
        _step_participation(data, time_step),
        bus,
        DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        Float64[_input_active_power(data, d, time_step) for d in devices],
    )
end

"""Write into `P_gen` the solved active power of each row of `data` at `time_step`: the bus
injection, plus at the slack bus of a controlled area the area's converged `ΔP_a`, which the
solve applies to the bus balance and not to the injection (see [`_area_beyond_limits`](@ref)).
Return the slack rows of the areas that stay enforced at the step."""
function _solved_bus_active_power!(
    P_gen::Vector{Float64},
    data::PowerFlowData,
    time_step::Int,
)
    P_gen .= view(get_bus_active_power_injections(data), :, time_step)
    aid = get_area_interchange_data(data)
    relaxed_names = _relaxed_area_names(aid, time_step)
    enforced_slack_rows = Set{Int}()
    for area in aid.pristine_areas
        P_gen[area.slack_bus_ix] +=
            _solved_area_delta_p(aid, area, relaxed_names, time_step)
        if !(area.name in relaxed_names)
            push!(enforced_slack_rows, area.slack_bus_ix)
        end
    end
    return enforced_slack_rows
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
        names = String[PSY.get_name(devices[i]) for i in positions]
        order = sortperm(names)
        rows[U] = GeneratorRows(names[order], values[positions[order], :])
    end
    return rows
end

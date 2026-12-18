"""
Bus names in `PowerFlowData` row order. After a network reduction, each row holds its
representative bus.
"""
function bus_axis_labels(data::PowerFlowData, sys::PSY.System)
    bus_lookup = get_bus_lookup(data)
    labels = Vector{String}(undef, length(bus_lookup))
    filled = falses(length(labels))
    for bus in PSY.get_components(PSY.ACBus, sys)
        row = get(bus_lookup, PSY.get_number(bus), 0)
        if !iszero(row)
            labels[row] = PSY.get_name(bus)
            filled[row] = true
        end
    end
    if !all(filled)
        row = findfirst(!, filled)
        number = findfirst(==(row), bus_lookup)
        error("Row $row of the power flow data (bus $number) has no ACBus in the system.")
    end
    return labels
end

"""
`PowerFlowData` rows of the buses that `labels` name (bus names or bus numbers). A bus that a
network reduction merged into another bus maps to the row of that representative bus. Throw an
error if a bus has no row. A bus has no row when the power flow network does not include it: a network
reduction removed it, or it is isolated or unavailable.
"""
function bus_row_index(data::PowerFlowData, sys::PSY.System, labels::Vector{String})
    (rows, _, has_row) = _bus_rows(data, sys, labels)
    i = findfirst(!, has_row)
    if !isnothing(i)
        error(_no_row_message(data, sys, labels[i]))
    end
    return rows
end

function _no_row_message(data::PowerFlowData, sys::PSY.System, label::String)
    (_, names) = IS.resolve_ids_and_names(sys, PSY.ACBus, [label])
    number = PSY.get_number(PSY.get_bus(sys, only(names)))
    return "Bus label \"$label\" (bus $(only(names)), number $number) has no row in the " *
           "power flow data: the power flow network does not include it (a network reduction removed " *
           "it, or it is isolated or unavailable)."
end

# The rows of `bus_row_index`, per label whether the bus is the representative of its row, and
# per label whether the bus has a row. The row of a bus without one is 0.
function _bus_rows(data::PowerFlowData, sys::PSY.System, labels::Vector{String})
    (_, names) = IS.resolve_ids_and_names(sys, PSY.ACBus, labels)
    bus_lookup = get_bus_lookup(data)
    nrd = get_network_reduction_data(data)
    rows = Vector{Int}(undef, length(names))
    is_representative = Vector{Bool}(undef, length(names))
    has_row = Vector{Bool}(undef, length(names))
    for (i, name) in enumerate(names)
        number = PSY.get_number(PSY.get_bus(sys, name))
        row_number = PNM.get_mapped_bus_number(nrd, number)
        has_row[i] = haskey(bus_lookup, row_number)
        rows[i] = get(bus_lookup, row_number, 0)
        is_representative[i] = has_row[i] && row_number == number
    end
    return (rows, is_representative, has_row)
end

"""
Per-branch flows on the system base for one output group. Each matrix is
`length(names) × n_time_steps`.
"""
struct BranchFlowRows
    names::Vector{String}
    P_from_to::Matrix{Float64}
    P_to_from::Matrix{Float64}
    P_losses::Matrix{Float64}
    Q_from_to::Matrix{Float64}
    Q_to_from::Matrix{Float64}
end

function BranchFlowRows(names::Vector{String}, n_time_steps::Int)
    n = length(names)
    return BranchFlowRows(
        names,
        zeros(n, n_time_steps),
        zeros(n, n_time_steps),
        zeros(n, n_time_steps),
        zeros(n, n_time_steps),
        zeros(n, n_time_steps),
    )
end

get_names(rows::BranchFlowRows) = rows.names

output_array(::Type{PowerFlowBranchActivePowerFromTo}, rows::BranchFlowRows) =
    rows.P_from_to
output_array(::Type{PowerFlowBranchActivePowerToFrom}, rows::BranchFlowRows) =
    rows.P_to_from
output_array(::Type{PowerFlowBranchActivePowerLoss}, rows::BranchFlowRows) = rows.P_losses
output_array(::Type{PowerFlowBranchReactivePowerFromTo}, rows::BranchFlowRows) =
    rows.Q_from_to
output_array(::Type{PowerFlowBranchReactivePowerToFrom}, rows::BranchFlowRows) =
    rows.Q_to_from

_branch_output_key(segment::PSY.ACTransmission) =
    ((typeof(segment), 1), PSY.get_name(segment))

function _branch_output_key(segment::PNM.ThreeWindingTransformerCircuit)
    transformer = PNM.get_transformer(segment)
    return (
        (typeof(transformer), PNM.get_winding_number(segment)),
        PSY.get_name(transformer),
    )
end

_arc_active_power_losses(losses::Matrix{Float64}, ::PowerFlowData, time_step::Int) =
    losses[:, time_step]

# AC data stores no arc losses; the AC traversal recomputes them from voltages.
function _arc_active_power_losses(::Nothing, data::PowerFlowData, time_step::Int)
    return get_arc_active_power_flow_from_to(data)[:, time_step] .+
           get_arc_active_power_flow_to_from(data)[:, time_step]
end

function _recomputed_branch_flow_entries(data::PowerFlowData, time_step::Int)
    return _all_branch_flow_entries(
        data,
        get_arc_active_power_flow_from_to(data)[:, time_step],
        get_arc_reactive_power_flow_from_to(data)[:, time_step],
        get_arc_active_power_flow_to_from(data)[:, time_step],
        get_arc_reactive_power_flow_to_from(data)[:, time_step],
        _arc_active_power_losses(get_arc_active_power_losses(data), data, time_step),
        time_step,
    )
end

# The `_branch_output_key` of each controlled branch circuit of AC data.
const _BranchOutputKey = Tuple{Tuple{DataType, Int}, String}
_controlled_branch_circuits(::PowerFlowData) = Set{_BranchOutputKey}()
function _controlled_branch_circuits(data::ACPowerFlowData)
    circuits = Set{_BranchOutputKey}()
    set = get_controlled_devices(data)
    if isnothing(set)
        return circuits
    end
    for devices in (set.voltage_taps, set.flow_taps, set.phase_shifters), d in devices
        push!(
            circuits,
            ((get_transformer_type(d), get_circuit_index(d)), get_transformer_name(d)),
        )
    end
    return circuits
end

_output_branch_flow_entries(data::PowerFlowData, time_step::Int) =
    _recomputed_branch_flow_entries(data, time_step)

# The recompute from the PSY component uses the PSY tap and angle, not the solved setting of a
# controlled device. A direct row of a controlled circuit takes the stored solved arc flows. Other
# rows keep the Float64 recompute: the stored flows use Float32 arc admittances. Direct entries
# come first in `_all_branch_flow_entries`, one per arc of the direct branch map.
function _output_branch_flow_entries(data::ACPowerFlowData, time_step::Int)
    entries = _recomputed_branch_flow_entries(data, time_step)
    controlled = _controlled_branch_circuits(data)
    if isempty(controlled)
        return entries
    end
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    arc_lookup = get_arc_lookup(data)
    for (k, arc) in enumerate(keys(PNM.get_direct_branch_map(nrd)))
        (entry, ix_arc) = entries[k]
        if !(_branch_output_key(entry.segment) in controlled)
            continue
        end
        IS.@assert_op ix_arc == arc_lookup[arc]
        P_from_to = get_arc_active_power_flow_from_to(data)[ix_arc, time_step]
        P_to_from = get_arc_active_power_flow_to_from(data)[ix_arc, time_step]
        entries[k] = (
            merge(
                entry,
                (
                    P_from_to = P_from_to,
                    P_to_from = P_to_from,
                    P_losses = P_from_to + P_to_from,
                    Q_from_to = get_arc_reactive_power_flow_from_to(data)[
                        ix_arc,
                        time_step,
                    ],
                    Q_to_from = get_arc_reactive_power_flow_to_from(data)[
                        ix_arc,
                        time_step,
                    ],
                ),
            ),
            ix_arc,
        )
    end
    return entries
end

_psy_actuator_value(circuit::PSY.TransformerCircuit, ::ControlledBranch{TapRatio}) =
    PSY.get_tap(circuit)
_psy_actuator_value(circuit::PSY.TransformerCircuit, ::ControlledBranch{PhaseAngle}) =
    PSY.get_alpha(circuit)

# A group row (parallel or series) recomputes its flow from the PSY component. A solved
# setting that differs from the PSY value would give a wrong flow, so the write errors.
_check_controls_in_groups(::PowerFlowData, ::PSY.System) = nothing
function _check_controls_in_groups(data::ACPowerFlowData, sys::PSY.System)
    set = get_controlled_devices(data)
    if isnothing(set)
        return
    end
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    direct_keys = Set(_branch_output_key(b) for b in values(PNM.get_direct_branch_map(nrd)))
    for devices in (set.voltage_taps, set.flow_taps, set.phase_shifters),
        (i, d) in enumerate(devices)

        name = get_transformer_name(d)
        circuit_index = get_circuit_index(d)
        if !_has_tap_circuit(sys, d)
            error(
                "Controlled device \"$(get_controlled_name(d))\" has no circuit $circuit_index " *
                "on a transformer named \"$name\" in the system.",
            )
        end
        transformer_type = typeof(_lookup_tap_transformer(sys, name))
        if ((transformer_type, circuit_index), name) in direct_keys
            continue
        end
        psy_value = _psy_actuator_value(_tap_circuit(sys, d), d)
        for t in 1:get_time_steps(data)
            final = stored_current(set, d, i, t)
            if abs(final - psy_value) > BOUNDS_TOLERANCE
                error(
                    "Controlled device \"$(get_controlled_name(d))\" sits in a parallel or " *
                    "series group, whose flow rows come from the PSY component. Its solved " *
                    "$(control_actuator(d)) $final at time step " *
                    "\"$(get_time_step_map(data)[t])\" differs from the PSY value " *
                    "$psy_value. Call `write_device_settings!` first (one time step only), " *
                    "or write the outputs from data without that reduction.",
                )
            end
        end
    end
    return
end

# Reduction equivalents (e.g. Ward) have no PSY branch. Their arcs either stand alone or
# share an arc with a real branch, whose row would then also carry the equivalent's flow.
function _check_branch_arcs(data::PowerFlowData)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    arc_lookup = get_arc_lookup(data)
    for arc in keys(PNM.get_added_arc_impedance_map(nrd))
        if haskey(arc_lookup, arc) || haskey(arc_lookup, reverse(arc))
            error(
                "Arc $arc holds a network-reduction equivalent with no PSY branch. " *
                "Branch outputs need a label axis for equivalents, which is not supported yet.",
            )
        end
    end
    for arc in keys(arc_lookup)
        if !(
            haskey(PNM.get_direct_branch_map(nrd), arc) ||
            haskey(PNM.get_parallel_branch_map(nrd), arc) ||
            haskey(PNM.get_series_branch_map(nrd), arc)
        )
            error(
                "Arc $arc has no PSY branch: it is a network-reduction equivalent. " *
                "Branch outputs need a label axis for equivalents, which is not supported yet.",
            )
        end
    end
    return
end

"""
Per-branch flows of all time steps, from the same traversal as `write_results` with
`FlowReporting.BRANCH_FLOWS`, grouped by `(component type, circuit index)`. A two-terminal
branch has circuit index 1. A `ThreeWindingTransformer` has one group per circuit index 1..3,
with rows named by the transformer. A direct row of a controlled transformer circuit holds the
solved arc flows. Throw an error if an arc has no PSY branch. The function does not check
controlled devices in parallel or series groups; `write_outputs` does.
"""
function branch_output_rows(data::PowerFlowData)
    _check_branch_arcs(data)
    n_time_steps = length(get_time_step_map(data))
    first_entries = _output_branch_flow_entries(data, 1)
    names = OrderedDict{Tuple{DataType, Int}, Vector{String}}()
    entry_keys = Vector{Tuple{DataType, Int}}(undef, length(first_entries))
    entry_rows = Vector{Int}(undef, length(first_entries))
    for (k, (entry, _)) in enumerate(first_entries)
        (key, name) = _branch_output_key(entry.segment)
        group_names = get!(Vector{String}, names, key)
        push!(group_names, name)
        entry_keys[k] = key
        entry_rows[k] = length(group_names)
    end
    groups = OrderedDict{Tuple{DataType, Int}, BranchFlowRows}(
        key => BranchFlowRows(group_names, n_time_steps) for (key, group_names) in names
    )
    # The traversal order of the PNM reduction maps is the same at every time step.
    slots = Tuple{BranchFlowRows, Int}[
        (groups[key], row) for (key, row) in zip(entry_keys, entry_rows)
    ]
    _write_branch_step!(slots, first_entries, 1)
    for t in 2:n_time_steps
        _write_branch_step!(slots, _output_branch_flow_entries(data, t), t)
    end
    return groups
end

function _write_branch_step!(
    slots::Vector{Tuple{BranchFlowRows, Int}},
    entries,
    time_step::Int,
)
    IS.@assert_op length(entries) == length(slots)
    for ((group, i), (entry, _)) in zip(slots, entries)
        group.P_from_to[i, time_step] = entry.P_from_to
        group.P_to_from[i, time_step] = entry.P_to_from
        group.P_losses[i, time_step] = entry.P_losses
        group.Q_from_to[i, time_step] = entry.Q_from_to
        group.Q_to_from[i, time_step] = entry.Q_to_from
    end
    return
end

"""
Label axis `"time_step"` with the time step names of `data`, in step order.
"""
function time_axis(data::PowerFlowData)
    time_step_map = get_time_step_map(data)
    return IS.LabelAxis("time_step", [time_step_map[i] for i in 1:length(time_step_map)])
end

"""
Time axis that starts at `initial_timestamp`, with one entry per time step of `data`.
"""
function time_axis(
    data::PowerFlowData,
    initial_timestamp::Dates.DateTime,
    resolution::Dates.FixedPeriod,
)
    return IS.TimeAxis(
        initial_timestamp,
        Dates.Millisecond(resolution),
        length(get_time_step_map(data)),
    )
end

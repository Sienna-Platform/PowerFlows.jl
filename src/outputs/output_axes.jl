"""
Bus names in `PowerFlowData` row order. After a network reduction, each row holds its
representative bus.
"""
function bus_axis_labels(data::PowerFlowData, sys::PSY.System)
    bus_lookup = get_bus_lookup(data)
    labels = Vector{String}(undef, length(bus_lookup))
    for bus in PSY.get_components(PSY.ACBus, sys)
        row = get(bus_lookup, PSY.get_number(bus), 0)
        if !iszero(row)
            labels[row] = PSY.get_name(bus)
        end
    end
    missing_row = findfirst(i -> !isassigned(labels, i), eachindex(labels))
    if !isnothing(missing_row)
        number = findfirst(==(missing_row), bus_lookup)
        error(
            "Row $missing_row of the power flow data (bus $number) has no ACBus in the system.",
        )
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
    (rows, _) = _bus_rows(data, sys, labels)
    i = findfirst(iszero, rows)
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

# The rows of `bus_row_index`, 0 for a bus without one, and per label whether the bus is the
# representative of its row.
function _bus_rows(data::PowerFlowData, sys::PSY.System, labels::Vector{String})
    (_, names) = IS.resolve_ids_and_names(sys, PSY.ACBus, labels)
    bus_lookup = get_bus_lookup(data)
    nrd = get_network_reduction_data(data)
    rows = Vector{Int}(undef, length(names))
    is_representative = Vector{Bool}(undef, length(names))
    for (i, name) in enumerate(names)
        number = PSY.get_number(PSY.get_bus(sys, name))
        row_number = PNM.get_mapped_bus_number(nrd, number)
        rows[i] = get(bus_lookup, row_number, 0)
        is_representative[i] = !iszero(rows[i]) && row_number == number
    end
    return (rows, is_representative)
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

_arc_active_power_losses(losses::Matrix{Float64}, time_step::Int) =
    view(losses, :, time_step)

# AC data stores no arc losses, and the AC traversal recomputes them from the voltages.
_arc_active_power_losses(::Nothing, ::Int) = Float64[]

# `_foreach_branch_flow_entry` over the flows that `data` stores at `time_step`.
function _foreach_recomputed_branch_flow_entry(
    f::F,
    data::PowerFlowData,
    time_step::Int,
) where {F <: Function}
    @views _foreach_branch_flow_entry(
        f,
        data,
        get_arc_active_power_flow_from_to(data)[:, time_step],
        get_arc_reactive_power_flow_from_to(data)[:, time_step],
        get_arc_active_power_flow_to_from(data)[:, time_step],
        get_arc_reactive_power_flow_to_from(data)[:, time_step],
        _arc_active_power_losses(get_arc_active_power_losses(data), time_step),
        time_step,
    )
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
with rows named by the transformer. A controlled transformer circuit's row comes from its solved
tap ratio or phase shift. Throw an error if an arc has no PSY branch.
"""
function branch_output_rows(data::PowerFlowData)
    _check_branch_arcs(data)
    n_time_steps = length(get_time_step_map(data))
    entries = BranchFlowEntry[]
    collect_entry! = (entry, _) -> push!(entries, entry)
    _foreach_recomputed_branch_flow_entry(collect_entry!, data, 1)
    names = OrderedDict{Tuple{DataType, Int}, Vector{String}}()
    entry_keys = Vector{Tuple{DataType, Int}}(undef, length(entries))
    entry_rows = Vector{Int}(undef, length(entries))
    for (k, entry) in enumerate(entries)
        (key, name) = _branch_output_key(entry.segment)::_BranchOutputKey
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
    _write_branch_step!(slots, entries, 1)
    for t in 2:n_time_steps
        empty!(entries)
        _foreach_recomputed_branch_flow_entry(collect_entry!, data, t)
        _write_branch_step!(slots, entries, t)
    end
    return groups
end

function _write_branch_step!(
    slots::Vector{Tuple{BranchFlowRows, Int}},
    entries::Vector{BranchFlowEntry},
    time_step::Int,
)
    IS.@assert_op length(entries) == length(slots)
    for ((group, i), entry) in zip(slots, entries)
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

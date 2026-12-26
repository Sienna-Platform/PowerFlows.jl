"""One control row of the inner engine. `device_index` indexes the device in its group vector of
`ControlledDeviceSet`. `terminal_ix` is the bus where a shunt or FACTS actuator injects (0 for
branch rows). `regulated_ix` is the regulated bus (0 for flow targets). `u_lo` and `u_hi` are the
static rails. Rails that depend on voltage are evaluated at the state."""
struct ControlRow
    device_index::Int
    terminal_ix::Int
    regulated_ix::Int
    y_lo::Float64
    y_hi::Float64
    u_lo::Float64
    u_hi::Float64
end

"""Rows that regulate one bus to one band. They share one coordinator state `ξ`. `members` are
row indices into `rows`, in ascending order. `tiers[j]` is the priority tier of `members[j]`: 2 for
a FACTS device, 3 for a continuous shunt (a lower tier moves first)."""
struct ControlGroup
    members::Vector{Int}
    tiers::Vector{Int}
end

"""State of the inner control engine. The tail state and tail residual row of row `row` are at
`tail_offset + tail_slot[row]`. All `[row, ts]` and `[bus, ts]` fields are shared by the
parallel time-step workers, so every write must name its `ts` column. `held[row, ts]` makes a row
an identity row. `dr` and `u_eval` hold the partials and the actuator value of the last residual
evaluation, which the Jacobian reads. `ε[ts]` is the smoothing of the kernel. `scratch` is the
solve column of the κ computation. `x_factor[ts]` is the state at which the last Newton
factor was built; κ is evaluated there. `pv_held` marks the rows that the PV-bus rule holds. `no_authority` marks the rows (also in `pv_held`) that
the gain check holds because `∂y/∂u` is zero; the refresh checks them again.
`ε_fixed[ts]` stops the hook from changing `ε[ts]`. `release_pending[ts]` is true until the hook
releases the rows. `ε_start` and `release_start` save the engine state at the start
of a Newton call, for the cold restart. `groups[g]` is a set of co-located rows (see
`ControlGroup`) and `ξ[g, ts]` is its coordinator. `row_group[row]` is the group of `row`, or 0.
`conflict_held[row]` marks a voltage tap or a discrete shunt that a conflict holds at `u0`. `u_slope[row, ts]` is
`∂u/∂ξ` of a group member at the last residual evaluation. `member_rails[:, row, ts]` holds
`(u_lo, u_hi, ∂u_lo/∂Vt, ∂u_hi/∂Vt)` of a group member at that evaluation, and `ξ_eval[g, ts]`
holds the `ξ` of that evaluation. `epsilon_continuations[ts]` counts the ε-continuation
fallbacks of the solve. `band_target` is fixed at build time. `latched[row, ts]` marks a row that
`BandMidpoint` moved to the band midpoint, and `latched_start` saves it for the cold restart.
`band_pinned[row, ts]` marks a row whose regulated bus the Q-limit loop flipped. Its band is the
point `band_pin[row, ts]`, the generator setpoint. `u_hold[row, ts]` is the value a held row keeps:
`u0`, or the value of the last Q-limit round in a later round.
`kappa_refresh[ts]` is true from the release of the rows until the hook computes κ again near the
solution, and `refresh_start` saves it for the cold restart. `pv_held_start`,
`no_authority_start`, `held_start` and `u_hold_start` save the row hold state for the cold
restart. `f_prev[ts]` is the lowest residual norm of the solve, while the rows wait for release.
`pinned[row, ts]` and `pin_level[row, ts]` pin a row to a level for the discrete tier, and
`group_pinned[g, ts]` and `group_pin[g, ts]` pin the coordinator of a group. A pinned row
has `r = u - level`. A pinned group member stays at its pin level.
`shared_buses` lists the units of each bus that more than one unit regulates, and
`waiting[row, ts]` marks a row that waits for another unit of its bus (see `_find_shared_buses`).
`ξ_hold[g, ts]` is the coordinator value that a held group keeps, and `ξ_hold_start` saves it for
the cold restart. `resume[ts]` makes the next engine solve start at the settings of the last one.
`tail_slot`, `groups`, `row_group`, `conflict_held` and `shared_buses` are fixed at build time."""
mutable struct InnerControlSet
    rows::Vector{ControlRow}
    offsets::GroupOffsets
    tail_slot::Vector{Int}
    u0::Matrix{Float64}
    κ::Matrix{Float64}
    u::Matrix{Float64}
    y::Matrix{Float64}
    tail_offset::Int
    kernel::InnerControlKernel
    held::Matrix{Bool}
    dr::Array{Float64, 3}
    u_eval::Matrix{Float64}
    ε::Vector{Float64}
    scratch::Matrix{Float64}
    pv_held::Matrix{Bool}
    no_authority::Matrix{Bool}
    ε_fixed::Vector{Bool}
    release_pending::Vector{Bool}
    ε_start::Vector{Float64}
    release_start::Vector{Bool}
    groups::Vector{ControlGroup}
    ξ::Matrix{Float64}
    conflict_held::Vector{Bool}
    row_group::Vector{Int}
    u_slope::Matrix{Float64}
    member_rails::Array{Float64, 3}
    ξ_eval::Matrix{Float64}
    epsilon_continuations::Vector{Int}
    band_target::BandTarget
    latched::Matrix{Bool}
    latched_start::Matrix{Bool}
    band_pinned::Matrix{Bool}
    band_pin::Matrix{Float64}
    u_hold::Matrix{Float64}
    x_factor::Vector{Vector{Float64}}
    kappa_refresh::Vector{Bool}
    refresh_start::Vector{Bool}
    f_prev::Vector{Float64}
    pv_held_start::Matrix{Bool}
    no_authority_start::Matrix{Bool}
    held_start::Matrix{Bool}
    u_hold_start::Matrix{Float64}
    pinned::Matrix{Bool}
    pin_level::Matrix{Float64}
    group_pinned::Matrix{Bool}
    group_pin::Matrix{Float64}
    shared_buses::Vector{Vector{Vector{Int}}}
    waiting::Matrix{Bool}
    resume::Vector{Bool}
    ξ_hold::Matrix{Float64}
    ξ_hold_start::Matrix{Float64}
end

"""An empty set: the engine is off."""
function InnerControlSet()
    return InnerControlSet(
        ControlRow[],
        GroupOffsets(0, 0, 0, 0, 0),
        Int[],
        zeros(0, 0),
        zeros(0, 0),
        zeros(0, 0),
        zeros(0, 0),
        0,
        SmoothedBoxMCP(),
        zeros(Bool, 0, 0),
        zeros(4, 0, 0),
        zeros(0, 0),
        Float64[],
        zeros(0, 0),
        zeros(Bool, 0, 0),
        zeros(Bool, 0, 0),
        Bool[],
        Bool[],
        Float64[],
        Bool[],
        ControlGroup[],
        zeros(0, 0),
        Bool[],
        Int[],
        zeros(0, 0),
        zeros(4, 0, 0),
        zeros(0, 0),
        Int[],
        BandEdge(),
        zeros(Bool, 0, 0),
        zeros(Bool, 0, 0),
        zeros(Bool, 0, 0),
        zeros(0, 0),
        zeros(0, 0),
        Vector{Vector{Float64}}(),
        Bool[],
        Bool[],
        Float64[],
        zeros(Bool, 0, 0),
        zeros(Bool, 0, 0),
        zeros(Bool, 0, 0),
        zeros(0, 0),
        zeros(Bool, 0, 0),
        zeros(0, 0),
        zeros(Bool, 0, 0),
        zeros(0, 0),
        Vector{Vector{Int}}[],
        zeros(Bool, 0, 0),
        Bool[],
        zeros(0, 0),
        zeros(0, 0),
    )
end

"""`true` when the solve of `pf` runs the inner control engine: a device control mode on a
Newton, trust-region or Levenberg-Marquardt solver."""
_engine_active(::PowerFlowEvaluationModel) = false
_engine_active(pf::AbstractACPowerFlow) = _engine_active(pf, get_device_control(pf))
function _engine_active(pf::AbstractACPowerFlow, mode::DeviceControlMode)
    return _controls_devices(mode) && _engine_solver(pf)
end

_engine_solver(::AbstractACPowerFlow) = false
_engine_solver(::AbstractACPowerFlow{NewtonRaphsonACPowerFlow}) = true
_engine_solver(::AbstractACPowerFlow{TrustRegionACPowerFlow}) = true
_engine_solver(::AbstractACPowerFlow{LevenbergMarquardtACPowerFlow}) = true

# A voltage tap regulates a bus; a flow tap or phase shifter regulates a branch flow.
_regulated_bus_ix(::BusVoltage, d::ControlledBranch) = d.controlled_ix
_regulated_bus_ix(::Union{ReactivePowerFlow, ActivePowerFlow}, ::ControlledBranch) = 0

function _control_row(i::Int, d::ControlledBranch)
    return ControlRow(
        i, 0, _regulated_bus_ix(regulated_quantity(d), d), d.band_lo, d.band_hi,
        d.p_min, d.p_max,
    )
end

function _control_row(i::Int, d::ControlledSwitchedShunt)
    return ControlRow(i, d.bus_ix, d.controlled_ix, d.vset_lo, d.vset_hi, d.b_min, d.b_max)
end

function _control_row(i::Int, d::ControlledFACTS)
    return ControlRow(i, d.bus_ix, d.controlled_ix, d.vset, d.vset, -d.rating, d.rating)
end

"""Rewrite column `ts` of `set.u0` from the held settings in `cd`. `add_switched_admittance!`
re-seeds `shunt_initial`, so a copy made at build time can go stale."""
function _refresh_u0!(set::InnerControlSet, cd::ControlledDeviceSet, ts::Int)
    for (i, d) in enumerate(cd.voltage_taps)
        set.u0[i, ts] = d.initial
    end
    for (i, d) in enumerate(cd.flow_taps)
        set.u0[set.offsets.flow_taps + i, ts] = d.initial
    end
    for (i, d) in enumerate(cd.phase_shifters)
        set.u0[set.offsets.phase_shifters + i, ts] = d.initial
    end
    for i in eachindex(cd.shunts)
        set.u0[set.offsets.shunts + i, ts] = cd.shunt_initial[i, ts]
    end
    for (i, d) in enumerate(cd.facts)
        set.u0[set.offsets.facts + i, ts] = d.initial
    end
    return
end

"""Band `(y_lo, y_hi)` that row `k` regulates to at time step `ts`: the midpoint for a latched row."""
function _row_band(set::InnerControlSet, k::Int, ts::Int)::Tuple{Float64, Float64}
    row = set.rows[k]
    if set.band_pinned[k, ts]
        return set.band_pin[k, ts], set.band_pin[k, ts]
    end
    if set.latched[k, ts]
        mid = (row.y_lo + row.y_hi) / 2
        return mid, mid
    end
    return row.y_lo, row.y_hi
end

"""Latch each unlatched, free row whose regulated value is out of band. Return `true` when a row
latched. `BandEdge` never latches. A held row (`pv_held`, which includes a conflicting tap and a
row without authority) never latches."""
_update_latches!(::BandEdge, ::InnerControlSet, ::Int) = false

function _update_latches!(::BandMidpoint, set::InnerControlSet, ts::Int)::Bool
    changed = false
    for (k, row) in enumerate(set.rows)
        y = set.y[k, ts]
        if !set.pv_held[k, ts] && !set.latched[k, ts] && (y < row.y_lo || y > row.y_hi)
            set.latched[k, ts] = true
            changed = true
        end
    end
    return changed
end

function _size_inner_control_set!(
    set::InnerControlSet,
    data,
    rows::Vector{ControlRow},
    offsets::GroupOffsets,
    kernel::InnerControlKernel,
)
    n_rows = length(rows)
    n_ts = size(data.bus_type, 2)
    set.rows = rows
    set.offsets = offsets
    set.tail_slot = collect(1:n_rows)
    set.u0 = zeros(n_rows, n_ts)
    set.κ = ones(n_rows, n_ts)
    set.u = zeros(n_rows, n_ts)
    set.y = zeros(n_rows, n_ts)
    set.tail_offset = control_tail_offset(data, get_dc_network(data))
    set.kernel = kernel
    set.held = zeros(Bool, n_rows, n_ts)
    set.dr = zeros(4, n_rows, n_ts)
    set.u_eval = zeros(n_rows, n_ts)
    set.ε = zeros(n_ts)
    set.scratch = zeros(0, n_ts)
    set.pv_held = zeros(Bool, n_rows, n_ts)
    set.no_authority = zeros(Bool, n_rows, n_ts)
    set.ε_fixed = zeros(Bool, n_ts)
    set.release_pending = zeros(Bool, n_ts)
    set.ε_start = zeros(n_ts)
    set.release_start = zeros(Bool, n_ts)
    set.groups = ControlGroup[]
    set.ξ = zeros(0, n_ts)
    set.conflict_held = zeros(Bool, n_rows)
    set.row_group = zeros(Int, n_rows)
    set.u_slope = zeros(n_rows, n_ts)
    set.member_rails = zeros(4, n_rows, n_ts)
    for (k, row) in enumerate(rows)
        set.member_rails[1, k, :] .= row.u_lo
        set.member_rails[2, k, :] .= row.u_hi
    end
    set.ξ_eval = zeros(0, n_ts)
    set.epsilon_continuations = zeros(Int, n_ts)
    set.latched = zeros(Bool, n_rows, n_ts)
    set.latched_start = zeros(Bool, n_rows, n_ts)
    set.band_pinned = zeros(Bool, n_rows, n_ts)
    set.band_pin = zeros(n_rows, n_ts)
    set.u_hold = zeros(n_rows, n_ts)
    set.kappa_refresh = zeros(Bool, n_ts)
    set.refresh_start = zeros(Bool, n_ts)
    set.f_prev = fill(Inf, n_ts)
    set.pv_held_start = zeros(Bool, n_rows, n_ts)
    set.no_authority_start = zeros(Bool, n_rows, n_ts)
    set.held_start = zeros(Bool, n_rows, n_ts)
    set.u_hold_start = zeros(n_rows, n_ts)
    set.pinned = zeros(Bool, n_rows, n_ts)
    set.pin_level = zeros(n_rows, n_ts)
    set.waiting = zeros(Bool, n_rows, n_ts)
    set.ξ_hold = zeros(0, n_ts)
    set.ξ_hold_start = zeros(0, n_ts)
    set.resume = zeros(Bool, n_ts)
    return
end

# Priority tier of a group member row: FACTS 2, continuous shunt 3.
function _row_tier(offs::GroupOffsets, k::Int)
    if k > offs.facts
        return 2
    end
    return 3
end

function _same_band(a::ControlRow, b::ControlRow)
    return abs(a.y_lo - b.y_lo) <= CONTROL_GROUP_BAND_TOL &&
           abs(a.y_hi - b.y_hi) <= CONTROL_GROUP_BAND_TOL
end

# Rows `cluster` regulate one bus to one band. Shunts and FACTS share a coordinator. A voltage
# tap gives way: it is held when any other row conflicts with it, and among taps only the tap
# with the first name stays free.
function _resolve_conflict!(groups, set::InnerControlSet, cd, cluster::Vector{Int})
    offs = set.offsets
    taps = Int[k for k in cluster if k <= offs.flow_taps]
    devs = Int[k for k in cluster if k > offs.shunts]
    if length(devs) >= 2
        push!(groups, ControlGroup(devs, Int[_row_tier(offs, k) for k in devs]))
    end
    free = 0
    if isempty(devs)
        free = taps[argmin([cd.voltage_taps[k].name for k in taps])]
    end
    for k in taps
        set.conflict_held[k] = k != free
    end
    return
end

# One discrete shunt per regulated bus. The shunt with the largest range regulates, then the first
# name. The others keep their data setting. Return the rows of `ks` that stay.
function _hold_extra_discrete_shunts!(set::InnerControlSet, data, ks::Vector{Int}, bus::Int)
    cd = data.controlled_devices
    offs = set.offsets
    shunts = Int[
        k for k in ks if
        offs.shunts < k <= offs.facts && !_is_continuous(cd.shunts[k - offs.shunts])
    ]
    if length(shunts) < 2
        return ks
    end
    shunt(k) = cd.shunts[k - offs.shunts]
    free =
        shunts[argmin([(shunt(k).b_min - shunt(k).b_max, shunt(k).name) for k in shunts])]
    held = filter(!=(free), shunts)
    set.conflict_held[held] .= true
    @warn "Bus $(get_bus_axis(data)[bus]) has more than one discrete switched shunt that \
        regulates it. $(shunt(free).name) regulates; the others keep their data setting: \
        $(join((shunt(k).name for k in held), ", "))."
    return setdiff(ks, held)
end

"""Find the groups of co-located rows. Two rows conflict when they regulate the same bus with
the same band. Two discrete shunts at one regulated bus always conflict, and only one regulates.
Flow rows never conflict. Set `set.conflict_held`."""
function _find_control_groups(set::InnerControlSet, data)::Vector{ControlGroup}
    cd = data.controlled_devices
    fill!(set.conflict_held, false)
    by_bus = Dict{Int, Vector{Int}}()
    for (k, row) in enumerate(set.rows)
        if !iszero(row.regulated_ix)
            push!(get!(Vector{Int}, by_bus, row.regulated_ix), k)
        end
    end
    groups = ControlGroup[]
    for b in sort!(collect(keys(by_bus)))
        ks = _hold_extra_discrete_shunts!(set, data, by_bus[b], b)
        taken = zeros(Bool, length(ks))
        for i in eachindex(ks)
            if taken[i]
                continue
            end
            cluster = Int[ks[i]]
            taken[i] = true
            for j in (i + 1):length(ks)
                if !taken[j] && _same_band(set.rows[ks[i]], set.rows[ks[j]])
                    push!(cluster, ks[j])
                    taken[j] = true
                end
            end
            if length(cluster) >= 2
                _resolve_conflict!(groups, set, cd, cluster)
            end
        end
    end
    sort!(groups; by = g -> first(g.members))
    return groups
end

# Number the tail slots in row order: one per row outside a group, one per group.
function _assign_tail_slots!(set::InnerControlSet)
    n = 0
    group_slot = zeros(Int, length(set.groups))
    for k in eachindex(set.rows)
        g = set.row_group[k]
        if iszero(g)
            n += 1
            set.tail_slot[k] = n
        else
            if iszero(group_slot[g])
                n += 1
                group_slot[g] = n
            end
            set.tail_slot[k] = group_slot[g]
        end
    end
    return
end

function _set_control_groups!(set::InnerControlSet, data)
    set.groups = _find_control_groups(set, data)
    fill!(set.row_group, 0)
    for (g, grp) in enumerate(set.groups), m in grp.members
        set.row_group[m] = g
    end
    set.ξ = fill(0.5, length(set.groups), size(set.u0, 2))
    set.ξ_eval = fill(0.5, length(set.groups), size(set.u0, 2))
    set.group_pinned = zeros(Bool, length(set.groups), size(set.u0, 2))
    set.group_pin = zeros(length(set.groups), size(set.u0, 2))
    set.ξ_hold = fill(0.5, length(set.groups), size(set.u0, 2))
    set.ξ_hold_start = fill(0.5, length(set.groups), size(set.u0, 2))
    _assign_tail_slots!(set)
    set.shared_buses = _find_shared_buses(set)
    return
end

function _fill_inner_control_set!(
    set::InnerControlSet,
    data,
    cd::ControlledDeviceSet,
    kernel::InnerControlKernel,
)
    rows = ControlRow[_control_row(i, d) for (i, d) in enumerate(cd.voltage_taps)]
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.flow_taps)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.phase_shifters)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.shunts)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.facts)))
    _size_inner_control_set!(set, data, rows, GroupOffsets(cd), kernel)
    _set_control_groups!(set, data)
    n_buses, n_ts = size(data.bus_type)
    # `state_tail_length` reads `set.rows`, so the solve column is sized after the rows are set.
    set.scratch = zeros(2 * n_buses + state_tail_length(data, get_dc_network(data)), n_ts)
    set.x_factor = [zeros(size(set.scratch, 1)) for _ in 1:n_ts]
    for ts in axes(data.bus_type, 2)
        _refresh_u0!(set, cd, ts)
    end
    set.u .= set.u0
    return
end

# No devices: the set stays empty.
_fill_inner_control_set!(::InnerControlSet, data, ::Nothing, ::InnerControlKernel) = nothing

"""Fill `data.inner_control` from the controlled devices when the engine is active for `pf`. Call it after the DC network is built, because the tail offset
depends on it."""
function build_inner_control_set!(data, pf)
    if _engine_active(pf)
        _fill_inner_control_set!(
            data.inner_control,
            data,
            data.controlled_devices,
            get_control_kernel(pf),
        )
        data.inner_control.band_target = get_band_target(pf)
    end
    return
end

"""`true` when `|V|` is a free state at bus `b`: a PQ bus."""
function _has_vm_state(data, b::Int, ts::Int)
    return data.bus_type[b, ts] == PSY.ACBusTypes.PQ
end

"""`true` when `θ` is a free state at bus `b`: any bus but the REF bus."""
function _has_angle_state(data, b::Int, ts::Int)
    return data.bus_type[b, ts] != PSY.ACBusTypes.REF
end

"""Number of distinct tail slots, which is the length of the control band of the state tail."""
control_tail_length(data) = maximum(data.inner_control.tail_slot; init = 0)

"""`x`-index offset of the control band: `[bus block][LCC][VSC]` come first."""
function control_tail_offset(data, dcn)
    return 2 * size(data.bus_type, 1) + 4 * size(data.lcc.p_set, 1) + vsc_tail_length(dcn)
end

"""Kernel of the row evaluation at time step `ts`. The continuation solves fix `ε` and need the
smoothed kernel. `set.kernel` is shared by parallel time steps, so a solve never assigns it."""
function _row_kernel(set::InnerControlSet, ts::Int)::InnerControlKernel
    if set.ε_fixed[ts]
        return SmoothedBoxMCP()
    end
    return set.kernel
end

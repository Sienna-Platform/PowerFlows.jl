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

"""Hold state of a control row at one time step. `ROW_HELD`: the PV-bus rule or a tap conflict
holds the row at `u_fix`. `ROW_NO_AUTHORITY`: the gain check holds the row at `u_fix` because
`∂y/∂u` is zero; the κ refresh checks it again."""
@enum ControlRowHold::Int8 ROW_FREE = 0 ROW_HELD = 1 ROW_NO_AUTHORITY = 2

"""State of the inner control engine. The tail state and tail residual row of row `row` are at
`tail_offset + tail_slot[row]`. All `[row, ts]` and `[bus, ts]` fields are shared by the
parallel time-step workers, so every write must name its `ts` column. `rows`, `offsets`,
`groups`, `row_group`, `tail_slot`, `tail_offset`, `tap_held` and `band_midpoint` are fixed at
build time. `band_midpoint` is true for the `BandMidpoint` target.

A row is fixed (`_row_fixed`) when it is pinned, when `release_pending[ts]` is true, or when
`hold[row, ts]` is not `ROW_FREE`. A fixed row is an identity row `r = u - u_fix[row, ts]`.
`hold` is the PV-bus rule, a tap conflict (`tap_held[row]` marks a voltage tap that a conflict
holds), or the gain check. `pinned[row, ts]` pins a row for the discrete tier and persists across
solves. `u_fix[row, ts]` is the value of a fixed row: `u0`, the value of the last Q-limit round
in a later round, or the pin level. The κ refresh rewrites it for the free,
unpinned rows. `group_pinned[g, ts]` pins the coordinator of a group at `ξ_fix[g, ts]`, which is
0.5 for an unpinned group.

`dr` and `u_eval` hold the partials and the actuator value of the last residual evaluation, which
the Jacobian reads. `ε[ts]` is the smoothing of the rows. `scratch` is the solve column of the κ
computation. `x_factor[ts]` is the state at which the last Newton factor was built; κ is
evaluated there. `release_pending[ts]` is true until the hook releases the rows. `release_start`
saves it at the start of a Newton call, for the cold restart. `groups[g]` is a set of co-located
rows (see `ControlGroup`) and `ξ[g, ts]` is its coordinator. `row_group[row]` is the group of
`row`, or 0. `u_slope[row, ts]` is `∂u/∂ξ` of a group member at the last residual evaluation.
`member_rails[:, row, ts]` holds `(u_lo, u_hi, ∂u_lo/∂Vt, ∂u_hi/∂Vt)` of a group member at that
evaluation, and `ξ_eval[g, ts]` holds the `ξ` of that evaluation. `epsilon_continuations[ts]`
counts the ε-continuation fallbacks of the solve. `latched[row, ts]` marks a row that
`BandMidpoint` moved to the band midpoint, and `latched_start` saves it for the cold restart.
`band_pinned[row, ts]` marks a row whose regulated bus the Q-limit loop flipped. Its band is the
point `band_pin[row, ts]`, the generator setpoint. `kappa_refresh[ts]` is true from the release
of the rows until the hook computes κ again near the solution, and `refresh_start` saves it for
the cold restart. `hold_start` and `u_fix_start` save the row hold state and the fixed values for
the cold restart. `f_prev[ts]` is the lowest residual norm of the solve, while the rows wait for
release.

The inner constructor leaves every field undefined. `_size_inner_control_set!` assigns each
field once."""
mutable struct InnerControlSet
    # Fixed at build time.
    rows::Vector{ControlRow}
    offsets::GroupOffsets
    groups::Vector{ControlGroup}
    row_group::Vector{Int}
    tail_slot::Vector{Int}
    tail_offset::Int
    tap_held::Vector{Bool}
    band_midpoint::Bool
    # Indexed [row, ts].
    u0::Matrix{Float64}
    κ::Matrix{Float64}
    u::Matrix{Float64}
    y::Matrix{Float64}
    u_eval::Matrix{Float64}
    u_slope::Matrix{Float64}
    dr::Array{Float64, 3}
    member_rails::Array{Float64, 3}
    hold::Matrix{ControlRowHold}
    hold_start::Matrix{ControlRowHold}
    pinned::Matrix{Bool}
    u_fix::Matrix{Float64}
    u_fix_start::Matrix{Float64}
    latched::Matrix{Bool}
    latched_start::Matrix{Bool}
    band_pinned::Matrix{Bool}
    band_pin::Matrix{Float64}
    # Indexed [group, ts].
    ξ::Matrix{Float64}
    ξ_eval::Matrix{Float64}
    group_pinned::Matrix{Bool}
    ξ_fix::Matrix{Float64}
    # Indexed [ts].
    ε::Vector{Float64}
    f_prev::Vector{Float64}
    release_pending::Vector{Bool}
    release_start::Vector{Bool}
    kappa_refresh::Vector{Bool}
    refresh_start::Vector{Bool}
    epsilon_continuations::Vector{Int}
    scratch::Matrix{Float64}
    x_factor::Vector{Vector{Float64}}

    # An empty set: the engine is off.
    function InnerControlSet()
        set = new()
        _size_inner_control_set!(
            set, ControlRow[], GroupOffsets(0, 0, 0, 0, 0), ControlGroup[], Bool[], 0, 0, 0,
            false,
        )
        return set
    end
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
latched. `BandEdge` never latches (`band_midpoint` is false). A held row (`_is_held`, which
includes a conflicting tap and a row without authority) never latches."""
function _update_latches!(set::InnerControlSet, ts::Int)::Bool
    if !set.band_midpoint
        return false
    end
    changed = false
    for (k, row) in enumerate(set.rows)
        y = set.y[k, ts]
        if !_is_held(set, k, ts) && !set.latched[k, ts] && (y < row.y_lo || y > row.y_hi)
            set.latched[k, ts] = true
            changed = true
        end
    end
    return changed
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
function _resolve_conflict!(
    groups, tap_held, offs::GroupOffsets, cd, cluster::Vector{Int},
)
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
        tap_held[k] = k != free
    end
    return
end

"""Find the groups of co-located rows. Two rows conflict when they regulate the same bus with
the same band. Flow rows never conflict. Return the groups and `tap_held`."""
function _find_control_groups(
    rows::Vector{ControlRow}, offsets::GroupOffsets, cd,
)::Tuple{Vector{ControlGroup}, Vector{Bool}}
    tap_held = zeros(Bool, length(rows))
    by_bus = Dict{Int, Vector{Int}}()
    for (k, row) in enumerate(rows)
        if !iszero(row.regulated_ix)
            push!(get!(Vector{Int}, by_bus, row.regulated_ix), k)
        end
    end
    groups = ControlGroup[]
    for b in sort!(collect(keys(by_bus)))
        ks = by_bus[b]
        taken = zeros(Bool, length(ks))
        for i in eachindex(ks)
            if taken[i]
                continue
            end
            cluster = Int[ks[i]]
            taken[i] = true
            for j in (i + 1):length(ks)
                if !taken[j] && _same_band(rows[ks[i]], rows[ks[j]])
                    push!(cluster, ks[j])
                    taken[j] = true
                end
            end
            if length(cluster) >= 2
                _resolve_conflict!(groups, tap_held, offsets, cd, cluster)
            end
        end
    end
    sort!(groups; by = g -> first(g.members))
    return groups, tap_held
end

# `row_group` and `tail_slot`. Number the tail slots in row order: one per row outside a group,
# one per group.
function _tail_slots(
    n_rows::Int, groups::Vector{ControlGroup},
)::Tuple{Vector{Int}, Vector{Int}}
    row_group = zeros(Int, n_rows)
    for (g, grp) in enumerate(groups), m in grp.members
        row_group[m] = g
    end
    tail_slot = zeros(Int, n_rows)
    group_slot = zeros(Int, length(groups))
    n = 0
    for k in 1:n_rows
        g = row_group[k]
        if iszero(g)
            n += 1
            tail_slot[k] = n
        else
            if iszero(group_slot[g])
                n += 1
                group_slot[g] = n
            end
            tail_slot[k] = group_slot[g]
        end
    end
    return row_group, tail_slot
end

"""Assign every field of `set`, once, by name. `n_x` is the length of the state vector."""
function _size_inner_control_set!(
    set::InnerControlSet,
    rows::Vector{ControlRow},
    offsets::GroupOffsets,
    groups::Vector{ControlGroup},
    tap_held::Vector{Bool},
    tail_offset::Int,
    n_x::Int,
    n_ts::Int,
    band_midpoint::Bool,
)
    n_rows = length(rows)
    n_groups = length(groups)
    row_group, tail_slot = _tail_slots(n_rows, groups)
    member_rails = zeros(4, n_rows, n_ts)
    for (k, row) in enumerate(rows)
        member_rails[1, k, :] .= row.u_lo
        member_rails[2, k, :] .= row.u_hi
    end
    # Build time.
    set.rows = rows
    set.offsets = offsets
    set.groups = groups
    set.row_group = row_group
    set.tail_slot = tail_slot
    set.tail_offset = tail_offset
    set.tap_held = tap_held
    set.band_midpoint = band_midpoint
    # [row, ts]
    set.u0 = zeros(n_rows, n_ts)
    set.κ = ones(n_rows, n_ts)
    set.u = zeros(n_rows, n_ts)
    set.y = zeros(n_rows, n_ts)
    set.u_eval = zeros(n_rows, n_ts)
    set.u_slope = zeros(n_rows, n_ts)
    set.dr = zeros(4, n_rows, n_ts)
    set.member_rails = member_rails
    set.hold = fill(ROW_FREE, n_rows, n_ts)
    set.hold_start = fill(ROW_FREE, n_rows, n_ts)
    set.pinned = zeros(Bool, n_rows, n_ts)
    set.u_fix = zeros(n_rows, n_ts)
    set.u_fix_start = zeros(n_rows, n_ts)
    set.latched = zeros(Bool, n_rows, n_ts)
    set.latched_start = zeros(Bool, n_rows, n_ts)
    set.band_pinned = zeros(Bool, n_rows, n_ts)
    set.band_pin = zeros(n_rows, n_ts)
    # [group, ts]
    set.ξ = fill(0.5, n_groups, n_ts)
    set.ξ_eval = fill(0.5, n_groups, n_ts)
    set.group_pinned = zeros(Bool, n_groups, n_ts)
    set.ξ_fix = fill(0.5, n_groups, n_ts)
    # [ts]
    set.ε = zeros(n_ts)
    set.f_prev = fill(Inf, n_ts)
    set.release_pending = zeros(Bool, n_ts)
    set.release_start = zeros(Bool, n_ts)
    set.kappa_refresh = zeros(Bool, n_ts)
    set.refresh_start = zeros(Bool, n_ts)
    set.epsilon_continuations = zeros(Int, n_ts)
    set.scratch = zeros(n_x, n_ts)
    set.x_factor = [zeros(n_x) for _ in 1:n_ts]
    return
end

function _fill_inner_control_set!(
    set::InnerControlSet,
    data,
    cd::ControlledDeviceSet,
    band_midpoint::Bool,
)
    rows = ControlRow[_control_row(i, d) for (i, d) in enumerate(cd.voltage_taps)]
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.flow_taps)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.phase_shifters)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.shunts)))
    append!(rows, (_control_row(i, d) for (i, d) in enumerate(cd.facts)))
    offsets = GroupOffsets(cd)
    groups, tap_held = _find_control_groups(rows, offsets, cd)
    n_control = maximum(last(_tail_slots(length(rows), groups)); init = 0)
    dcn = get_dc_network(data)
    n_buses, n_ts = size(data.bus_type)
    _size_inner_control_set!(
        set, rows, offsets, groups, tap_held, control_tail_offset(data, dcn),
        2 * n_buses + _state_tail_length(data, dcn, n_control), n_ts, band_midpoint,
    )
    for ts in 1:n_ts
        _refresh_u0!(set, cd, ts)
    end
    set.u .= set.u0
    return
end

# No devices: the set stays empty.
_fill_inner_control_set!(::InnerControlSet, data, ::Nothing, ::Bool) = nothing

"""Fill `data.inner_control` from the controlled devices when the engine is active for `pf`. Call it after the DC network is built, because the tail offset
depends on it."""
function build_inner_control_set!(data, pf)
    if _engine_active(pf)
        _fill_inner_control_set!(
            data.inner_control,
            data,
            data.controlled_devices,
            _is_band_midpoint(get_band_target(pf)),
        )
    end
    return
end

_is_band_midpoint(::BandEdge) = false
_is_band_midpoint(::BandMidpoint) = true

# A row that the PV-bus rule or a tap conflict holds, from the bus types of column `ts`.
function _structural_hold(data, set::InnerControlSet, k::Int, ts::Int)::ControlRowHold
    if _hold_device_row(data, set.rows[k], ts) || set.tap_held[k]
        return ROW_HELD
    end
    return ROW_FREE
end

_is_held(set::InnerControlSet, k::Int, ts::Int)::Bool = set.hold[k, ts] != ROW_FREE

"""`true` when row `k` is an identity row `r = u - u_fix`. `_is_held` leaves out the pin and the
pending release."""
function _row_fixed(set::InnerControlSet, k::Int, ts::Int)::Bool
    return set.pinned[k, ts] || set.release_pending[ts] || _is_held(set, k, ts)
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

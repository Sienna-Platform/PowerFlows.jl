"""One control row of the inner engine. `terminal_ix` is the bus where a shunt or FACTS actuator
injects (0 for branch rows). `regulated_ix` is the regulated bus (0 for flow targets). `u_lo` and `u_hi` are the
static rails. Rails that depend on voltage are evaluated at the state."""
struct ControlRow
    terminal_ix::Int
    regulated_ix::Int
    y_lo::Float64
    y_hi::Float64
    u_lo::Float64
    u_hi::Float64
end

"""Rows that regulate one bus to one band. They share one coordinator state `ξ`. `members` are
row indices into `rows`, in ascending order. The members move together, each in proportion to its
own range."""
struct ControlGroup
    members::Vector{Int}
end

"""Hold state of a control row at one time step. `ROW_HELD`: the PV-bus rule, a device
conflict or a waiting unit holds the row at `u_fix`. `ROW_NO_AUTHORITY`: the gain check holds the row at `u_fix` because
`∂y/∂u` is zero; the κ refresh checks it again."""
@enum ControlRowHold::Int8 ROW_FREE = 0 ROW_HELD = 1 ROW_NO_AUTHORITY = 2

"""State of the inner control engine.

**Goal.** For each controlled device, find the actuator value `u` (tap ratio, phase angle,
susceptance, or the current of a STATCOM) that keeps its regulated value `y` (bus voltage or
branch flow) in the band `[y_lo, y_hi]`. `u` moves from its start `u0` only as far as
necessary, and stays in its rails `[u_lo, u_hi]`.

**Method.** Each `u` is a state of the Newton solve, and each device adds one residual row:

    r = u - clamp(clamp(u0, min(a, b), max(a, b)), u_lo, u_hi)
    a = u + κ (y_lo - y),  b = u + κ (y_hi - y)

`κ` is the inverse of the gain `∂y/∂u`. At `r = 0`, `y` is in the band, or `u` is at a rail. See
[`eval_control_row`](@ref) for the smoothed row (`ε > 0`). Devices that regulate one bus to one band
form a [`ControlGroup`](@ref): they share one state `ξ` in [0, 1], and `ξ = 0.5` puts each
member at `u0`.

**Sequence of a solve.** A row starts fixed: it is the identity row `r = u - u_fix`. When the Newton
loop is near a solution, the engine computes `κ` from the Newton factor and releases the rows. It
computes `κ` a second time near the final solution.

A row is fixed (`_row_fixed`) when it is pinned, when `release_pending[ts]` is true, or when
`hold[row, ts]` is not `ROW_FREE`.

**Shared data.** The parallel time-step workers share all `[row, ts]`, `[group, ts]` and `[ts]`
fields, so every write must name its `ts` column.

Fixed at build time:
- `rows`, `offsets`: the control rows, and the row offset of each device family.
- `groups`, `row_group`: the groups, and the group of each row (0 for none).
- `tail_offset`, `tail_slot`: the state and the residual of `row` are at `tail_offset + tail_slot[row]`.
- `row_tie`: the area tie that holds the branch of each row (0 for none), an index into `ties` and
  `pristine_ties` of [`AreaInterchangeData`](@ref). An area relax keeps the order of `ties`.
- `conflict_held`: a voltage tap or a discrete shunt that a device conflict holds.
- `shared_buses`: the units of each bus section that more than one unit regulates (see `_find_shared_buses`).
- `band_midpoint`: true for the `BandMidpoint` target.

Actuator and row evaluation, `[row, ts]`:
- `u0`, `u`, `y`, `κ`: the start value, actuator, regulated value and inverse gain.
- `has_gain`: `κ` of the row is from this solve. `κ` only scales the row equation, so the next
  solves of a round keep it, and `_settle_gain_signs!` checks its sign at the solution.
- `dr`: `(∂r/∂u, ∂r/∂y, ∂r/∂u_lo, ∂r/∂u_hi)` at the last residual evaluation, indexed
  `[:, row, ts]`. The first is `∂r/∂ξ` for a group. The Jacobian reads it.
- `u_eval`: the actuator of the last residual evaluation. The Jacobian reads it.
- `u_slope`: `∂u/∂ξ` of a group member at that evaluation.
- `member_rails`: `(u_lo, u_hi, ∂u_lo/∂Vt, ∂u_hi/∂Vt)` of a group member at that evaluation, indexed
  `[:, row, ts]`.

Fixed rows, `[row, ts]`:
- `hold`: the PV-bus rule, a device conflict, a waiting row, or the gain check.
- `holds_voltage`: a FACTS row, or the first row of a FACTS group, that keeps its bus at the
  voltage `v_hold` while the rows wait for a release, as a PV bus does. Its output is free: a
  network that needs the device does not stand while the output is fixed, and the gains of the
  other rows then have the wrong sign. A device at a rail does not hold a voltage.
- `waiting`: a row that waits for another unit of its bus, at `u0` or at a rail.
- `pinned`: a pin of the discrete tier. It persists across solves.
- `u_fix`: the value of a fixed row: `u0`, the value of the last Q-limit round in a
  later round, the start output of a FACTS device after a flat start stage, or the pin level. The κ
  refresh rewrites it for the free, unpinned rows.
- `latched`: a row that `BandMidpoint` moved to the band midpoint.
- `band_pinned`, `band_pin`: a row whose regulated bus the Q-limit loop flipped. Its band is the
  point `band_pin`, the generator setpoint.

Groups, `[group, ts]`:
- `ξ`, `ξ_eval`: the group state, and its value at the last residual evaluation.
- `group_pinned`: a pinned group.
- `ξ_fix`: the value of a fixed group: the pin value, or 0.5 at the start of a solve.
  The κ refresh rewrites it for the unpinned groups.

Progress of the solve, `[ts]`:
- `ε`: the smoothing of the rows.
- `f_min`: the lowest residual norm of the solve, while the rows wait for release.
- `release_pending`: true until the engine releases the rows.
- `kappa_refresh`: true from the release until the second `κ` computation.
- `gain_check`: true from the start of a later Q-limit round that keeps its gains until its first
  accepted step, which shortens the gains `κ` that the new bus types made too long.
- `resume`: the next engine solve starts at the settings of the last one.
- `facts_only`: the first stage of the FACTS stage solve, which holds all rows but the FACTS rows.
- `absolute_gain`: a later attempt, which takes the gain of a shunt or FACTS row as positive.
- `loaded_u`: `[row, ts]`, the settings of a loaded solution, from which the next solve starts. NaN
  for a row without one.
- `epsilon_continuations`: the number of ε-continuation fallbacks of the solve.

The inner constructor leaves every field undefined. `_size_inner_control_set!` assigns each
field once."""
mutable struct InnerControlSet
    # Fixed at build time.
    rows::Vector{ControlRow}
    offsets::FamilyOffsets
    groups::Vector{ControlGroup}
    row_group::Vector{Int}
    tail_slot::Vector{Int}
    tail_offset::Int
    row_tie::Vector{Int}
    conflict_held::Vector{Bool}
    shared_buses::Vector{Vector{Vector{Int}}}
    band_midpoint::Bool
    # Indexed [row, ts].
    u0::Matrix{Float64}
    κ::Matrix{Float64}
    has_gain::Matrix{Bool}
    u::Matrix{Float64}
    y::Matrix{Float64}
    u_eval::Matrix{Float64}
    u_slope::Matrix{Float64}
    dr::Array{Float64, 3}
    member_rails::Array{Float64, 3}
    hold::Matrix{ControlRowHold}
    waiting::Matrix{Bool}
    holds_voltage::Matrix{Bool}
    pinned::Matrix{Bool}
    u_fix::Matrix{Float64}
    v_hold::Matrix{Float64}
    latched::Matrix{Bool}
    band_pinned::Matrix{Bool}
    band_pin::Matrix{Float64}
    # Indexed [group, ts].
    ξ::Matrix{Float64}
    ξ_eval::Matrix{Float64}
    group_pinned::Matrix{Bool}
    ξ_fix::Matrix{Float64}
    # Indexed [ts].
    ε::Vector{Float64}
    f_min::Vector{Float64}
    release_pending::Vector{Bool}
    kappa_refresh::Vector{Bool}
    gain_check::Vector{Bool}
    resume::Vector{Bool}
    facts_only::Vector{Bool}
    absolute_gain::Vector{Bool}
    loaded_u::Matrix{Float64}
    epsilon_continuations::Vector{Int}

    # An empty set: the engine is off.
    function InnerControlSet()
        set = new()
        _size_inner_control_set!(
            set, ControlRow[], FamilyOffsets(0, 0, 0, 0, 0), ControlGroup[], Bool[], 0,
            Int[], 0,
            false,
        )
        return set
    end
end

"""`true` when the solve of `pf` runs the inner control engine: a device control mode. The
formulation constructors reject a mode with a solver that the engine does not support."""
_engine_active(pf::PowerFlowEvaluationModel) = _controls_devices(get_device_control(pf))

# A voltage tap regulates a bus; a flow tap or phase shifter regulates a branch flow.
_regulated_bus_ix(::BusVoltage, d::ControlledBranch) = d.controlled_ix
_regulated_bus_ix(::Union{ReactivePowerFlow, ActivePowerFlow}, ::ControlledBranch) = 0

function _control_row(d::ControlledBranch)
    return ControlRow(
        0, _regulated_bus_ix(regulated_quantity(d), d), d.band_lo, d.band_hi,
        d.p_min, d.p_max,
    )
end

function _control_row(d::ControlledSwitchedShunt)
    return ControlRow(d.bus_ix, d.controlled_ix, d.vset_lo, d.vset_hi, d.b_min, d.b_max)
end

function _control_row(d::ControlledFACTS)
    return ControlRow(d.bus_ix, d.controlled_ix, d.vset, d.vset, -d.rating, d.rating)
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

# An empty set has no column.
_has_loaded_settings(set::InnerControlSet, ts::Int)::Bool =
    !isempty(set.rows) && any(!isnan, view(set.loaded_u, :, ts))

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
includes a conflicting tap and a row without authority) never latches. A group latches the row of
its first member, because the group row reads that band."""
function _update_latches!(set::InnerControlSet, ts::Int)::Bool
    if !set.band_midpoint
        return false
    end
    changed = false
    for (k, row) in enumerate(set.rows)
        y = set.y[k, ts]
        if !_is_held(set, k, ts) && (y < row.y_lo || y > row.y_hi)
            lead = k
            g = set.row_group[k]
            if !iszero(g)
                lead = first(set.groups[g].members)
            end
            if !set.latched[lead, ts]
                set.latched[lead, ts] = true
                changed = true
            end
        end
    end
    return changed
end

function _same_band(a::ControlRow, b::ControlRow)
    return abs(a.y_lo - b.y_lo) <= CONTROL_GROUP_BAND_TOL &&
           abs(a.y_hi - b.y_hi) <= CONTROL_GROUP_BAND_TOL
end

# Rows `cluster` regulate one bus to one band. Shunts and FACTS share a coordinator. A voltage
# tap gives way: it is held when any other row conflicts with it, and among taps only the tap
# with the first name stays free. The held tap does not act when the other device reaches its limit
# (issue #581).
# An offset counts the rows before a family: `taps` are voltage tap rows, `devs` are shunt
# and FACTS rows.
function _resolve_conflict!(
    groups::Vector{ControlGroup}, conflict_held::Vector{Bool}, offs::FamilyOffsets,
    cd::ControlledDeviceSet, cluster::Vector{Int},
)
    taps = Int[k for k in cluster if k <= offs.flow_taps]
    devs = Int[k for k in cluster if k > offs.shunts]
    if length(devs) >= 2
        push!(groups, ControlGroup(devs))
    end
    free = 0
    if isempty(devs)
        free = taps[argmin([cd.voltage_taps[k].name for k in taps])]
    end
    for k in taps
        conflict_held[k] = k != free
    end
    return
end

# One discrete shunt per regulated bus. The shunt with the largest range regulates, then the first
# name. The others keep their data setting. Return the rows of `ks` that stay.
function _hold_extra_discrete_shunts!(
    conflict_held::Vector{Bool}, offs::FamilyOffsets, cd::ControlledDeviceSet,
    ks::Vector{Int}, bus_number::Int,
)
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
    conflict_held[held] .= true
    @warn "Bus $bus_number has more than one discrete switched shunt that regulates it. \
        $(shunt(free).name) regulates; the others keep their data setting: \
        $(join((shunt(k).name for k in held), ", "))."
    return setdiff(ks, held)
end

"""Find the groups of co-located rows. Two rows conflict when they regulate the same bus with
the same band. Two discrete shunts at one regulated bus always conflict, and only one regulates.
Flow rows never conflict. Return the groups and `conflict_held`."""
function _find_control_groups(
    rows::Vector{ControlRow}, offsets::FamilyOffsets, cd::ControlledDeviceSet,
    bus_axis::Vector{Int},
)::Tuple{Vector{ControlGroup}, Vector{Bool}}
    conflict_held = zeros(Bool, length(rows))
    by_bus = Dict{Int, Vector{Int}}()
    for (k, row) in enumerate(rows)
        if !iszero(row.regulated_ix)
            push!(get!(Vector{Int}, by_bus, row.regulated_ix), k)
        end
    end
    groups = ControlGroup[]
    for b in sort!(collect(keys(by_bus)))
        ks = _hold_extra_discrete_shunts!(
            conflict_held, offsets, cd, by_bus[b], bus_axis[b])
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
                _resolve_conflict!(groups, conflict_held, offsets, cd, cluster)
            end
        end
    end
    sort!(groups; by = g -> first(g.members))
    return groups, conflict_held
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

"""Assign every field of `set`, once, by name."""
function _size_inner_control_set!(
    set::InnerControlSet,
    rows::Vector{ControlRow},
    offsets::FamilyOffsets,
    groups::Vector{ControlGroup},
    conflict_held::Vector{Bool},
    tail_offset::Int,
    bus_section::Vector{Int},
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
    set.row_tie = zeros(Int, n_rows)
    set.conflict_held = conflict_held
    set.shared_buses = _find_shared_buses(set, bus_section)
    set.band_midpoint = band_midpoint
    # [row, ts]
    set.u0 = zeros(n_rows, n_ts)
    set.κ = ones(n_rows, n_ts)
    set.has_gain = zeros(Bool, n_rows, n_ts)
    set.u = zeros(n_rows, n_ts)
    set.y = zeros(n_rows, n_ts)
    set.u_eval = zeros(n_rows, n_ts)
    set.u_slope = zeros(n_rows, n_ts)
    set.dr = zeros(4, n_rows, n_ts)
    set.member_rails = member_rails
    set.hold = fill(ROW_FREE, n_rows, n_ts)
    set.waiting = zeros(Bool, n_rows, n_ts)
    set.holds_voltage = zeros(Bool, n_rows, n_ts)
    set.pinned = zeros(Bool, n_rows, n_ts)
    set.u_fix = zeros(n_rows, n_ts)
    set.v_hold = zeros(n_rows, n_ts)
    set.latched = zeros(Bool, n_rows, n_ts)
    set.band_pinned = zeros(Bool, n_rows, n_ts)
    set.band_pin = zeros(n_rows, n_ts)
    # [group, ts]
    set.ξ = fill(0.5, n_groups, n_ts)
    set.ξ_eval = fill(0.5, n_groups, n_ts)
    set.group_pinned = zeros(Bool, n_groups, n_ts)
    set.ξ_fix = fill(0.5, n_groups, n_ts)
    # [ts]
    set.ε = zeros(n_ts)
    set.f_min = fill(Inf, n_ts)
    set.release_pending = zeros(Bool, n_ts)
    set.kappa_refresh = zeros(Bool, n_ts)
    set.gain_check = zeros(Bool, n_ts)
    set.resume = zeros(Bool, n_ts)
    set.facts_only = zeros(Bool, n_ts)
    set.absolute_gain = zeros(Bool, n_ts)
    set.loaded_u = fill(NaN, size(set.u))
    set.epsilon_continuations = zeros(Int, n_ts)
    return
end

function _fill_row_ties!(
    row_tie::Vector{Int},
    tie_of::Dict,
    devs::AbstractVector{<:ControlledBranch},
    off::Int,
)
    for (i, d) in enumerate(devs)
        row_tie[off + i] = get(tie_of, _tie_key(d.from_ix, d.to_ix), 0)
    end
    return
end

function _fill_inner_control_set!(
    set::InnerControlSet,
    data,
    cd::ControlledDeviceSet,
    band_midpoint::Bool,
)
    rows = ControlRow[_control_row(d) for d in cd.voltage_taps]
    append!(rows, (_control_row(d) for d in cd.flow_taps))
    append!(rows, (_control_row(d) for d in cd.phase_shifters))
    append!(rows, (_control_row(d) for d in cd.shunts))
    append!(rows, (_control_row(d) for d in cd.facts))
    offsets = FamilyOffsets(cd)
    groups, conflict_held = _find_control_groups(rows, offsets, cd, get_bus_axis(data))
    dcn = get_dc_network(data)
    n_ts = size(data.bus_type, 2)
    _size_inner_control_set!(
        set, rows, offsets, groups, conflict_held, control_tail_offset(data, dcn),
        _bus_sections(_uncontrolled_ybus(data.power_network_matrix.data, cd)), n_ts,
        band_midpoint,
    )
    tie_of = Dict(
        _tie_key(t.from_bus_ix, t.to_bus_ix) => k for
        (k, t) in enumerate(data.area_interchange.ties)
    )
    _fill_row_ties!(set.row_tie, tie_of, cd.voltage_taps, 0)
    _fill_row_ties!(set.row_tie, tie_of, cd.flow_taps, offsets.flow_taps)
    _fill_row_ties!(set.row_tie, tie_of, cd.phase_shifters, offsets.phase_shifters)
    for ts in 1:n_ts
        _refresh_u0!(set, cd, ts)
    end
    set.u .= set.u0
    return
end

# No devices: the set stays empty.
_fill_inner_control_set!(::InnerControlSet, data, ::Nothing, ::Bool) = nothing

"""Fill `data.inner_control` from the controlled devices when the engine is active for `pf`. Call it after the DC network is built, because the tail offset
depends on it, and after the area ties are enrolled."""
function build_inner_control_set!(data, pf::PowerFlowEvaluationModel)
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

# The first stage of the FACTS stage solve holds every row before the FACTS rows.
_stage_holds(set::InnerControlSet, k::Int, ts::Int)::Bool =
    set.facts_only[ts] && k <= set.offsets.facts

# A row that the PV-bus rule, a device conflict, another free unit of its bus or the FACTS stage
# holds, from the bus types of column `ts`.
function _structural_hold(data, set::InnerControlSet, k::Int, ts::Int)::ControlRowHold
    if _pv_bus_rule_holds(data, set.rows[k], ts) || set.conflict_held[k] ||
       set.waiting[k, ts] || _stage_holds(set, k, ts)
        return ROW_HELD
    end
    return ROW_FREE
end

_is_held(set::InnerControlSet, k::Int, ts::Int)::Bool = set.hold[k, ts] != ROW_FREE

"""`true` when row `k` is an identity row `r = u - u_fix`. `_is_held` leaves out the pin and the
pending release."""
function _row_fixed(set::InnerControlSet, k::Int, ts::Int)::Bool
    return set.pinned[k, ts] || _is_held(set, k, ts) ||
           (set.release_pending[ts] && !set.holds_voltage[k, ts])
end

"""`true` when row `k` is `r = y - v_hold`."""
function _row_holds_voltage(set::InnerControlSet, k::Int, ts::Int)::Bool
    return set.release_pending[ts] && set.holds_voltage[k, ts] && !set.pinned[k, ts] &&
           !_is_held(set, k, ts)
end

"""`true` when `|V|` is a free state at bus `b`: a PQ bus."""
function _has_vm_state(data, b::Int, ts::Int)
    return data.bus_type[b, ts] == PSY.ACBusTypes.PQ
end

"""`true` when `θ` is a free state at bus `b`: any bus but the REF bus."""
function _has_angle_state(data, b::Int, ts::Int)
    return data.bus_type[b, ts] != PSY.ACBusTypes.REF
end

"""Number of distinct tail slots, which is the length of the control tail of the state
vector."""
control_tail_length(data) = maximum(data.inner_control.tail_slot; init = 0)

"""`x`-index offset of the control tail: `[bus block][LCC][VSC]` come first."""
function control_tail_offset(data, dcn::DCNetwork)
    return 2 * size(data.bus_type, 1) + 4 * size(data.lcc.p_set, 1) + vsc_tail_length(dcn)
end

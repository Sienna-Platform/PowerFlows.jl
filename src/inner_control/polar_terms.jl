"""`true` when `data` holds control rows."""
function _has_control_rows(data)::Bool
    return !isempty(data.inner_control.rows)
end

# Reactive injection of the actuator is `−u·scale(|V_t|)` in the Q row of its terminal bus.
_injection_scale(::ControlledSwitchedShunt, Vt::Float64) = Vt * Vt
_injection_dscale(::ControlledSwitchedShunt, Vt::Float64) = 2 * Vt

function _injection_scale(d::ControlledFACTS, Vt::Float64)
    if d.svc
        return Vt * Vt
    end
    return Vt
end

function _injection_dscale(d::ControlledFACTS, Vt::Float64)
    if d.svc
        return 2 * Vt
    end
    return 1.0
end

# Rails of one row at terminal voltage `Vt`, and their derivatives with respect to `Vt`.
function _effective_rails(::ControlledSwitchedShunt, row::ControlRow, ::Float64)
    return row.u_lo, row.u_hi, 0.0, 0.0
end

function _effective_rails(d::ControlledFACTS, row::ControlRow, vmag::Float64)
    # same floor as `_facts_b_limit`; the rail is constant below it
    Vt = max(vmag, 1e-3)
    rail = d.q_cap / Vt
    drail = -d.q_cap / (Vt * Vt)
    if d.svc
        rail = d.q_cap / (Vt * Vt)
        drail = -2 * d.q_cap / (Vt * Vt * Vt)
    end
    if vmag < 1e-3
        drail = 0.0
    end
    u_lo, u_hi, dlo, dhi = row.u_lo, row.u_hi, 0.0, 0.0
    if rail < u_hi
        u_hi = rail
        dhi = drail
    end
    if -rail > u_lo
        u_lo = -rail
        dlo = -drail
    end
    return u_lo, u_hi, dlo, dhi
end

function _effective_rails(::ControlledBranch, row::ControlRow, ::Float64)
    return row.u_lo, row.u_hi, 0.0, 0.0
end

_terminal_vm(::Union{ControlledSwitchedShunt, ControlledFACTS}, row::ControlRow, Vm) =
    Vm[row.terminal_ix]
_terminal_vm(::ControlledBranch, ::ControlRow, Vm) = 0.0

_bus_voltage(s::PolarBusState, b::Int) = s.Vm[b] * cis(s.θ[b])

# Regulated quantity `y` of row `row` at actuator value `u`.
function _control_y(::Union{ControlledSwitchedShunt, ControlledFACTS}, bs, row, u)
    return bs.Vm[row.regulated_ix]
end

function _control_y(d::ControlledBranch, bs, row::ControlRow, u::Float64)
    return _control_y(regulated_quantity(d), d, bs, row, u)
end

_control_y(::BusVoltage, ::ControlledBranch, bs, row, ::Float64) = bs.Vm[row.regulated_ix]

function _control_y(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch, bs, ::ControlRow,
    u::Float64,
)
    Vf = _bus_voltage(bs, d.from_ix)
    Vt = _bus_voltage(bs, d.to_ix)
    _, _, If = _from_side_terms(d, Vf, Vt, u)
    return _flow_component(q, Vf * conj(If))
end

# Setting `u0` of a member, clamped to its rails of the last evaluation. At high voltage a
# rail can shrink below `u0`.
function _member_u0(set::InnerControlSet, m::Int, ts::Int)::Float64
    return clamp(set.u0[m, ts], set.member_rails[1, m, ts], set.member_rails[2, m, ts])
end

# `∂(_member_u0)/∂Vt` of member `m`: the slope of the rail that clamps it, else zero.
function _member_u0_slope(set::InnerControlSet, m::Int, ts::Int)::Float64
    if set.u0[m, ts] > set.member_rails[2, m, ts]
        return set.member_rails[4, m, ts]
    elseif set.u0[m, ts] < set.member_rails[1, m, ts]
        return set.member_rails[3, m, ts]
    end
    return 0.0
end

# Range of a member above (`up`) or below its setting `u0`, from the rails of the last evaluation.
function _member_range(set::InnerControlSet, m::Int, ts::Int, up::Bool)::Float64
    if set.pinned[m, ts]
        return 0.0
    end
    if up
        return max(set.member_rails[2, m, ts] - _member_u0(set, m, ts), 0.0)
    end
    return max(_member_u0(set, m, ts) - set.member_rails[1, m, ts], 0.0)
end

# `∂range/∂Vt` of member `m`; zero when the range is zero.
function _member_range_slope(set::InnerControlSet, m::Int, ts::Int, up::Bool)::Float64
    if iszero(_member_range(set, m, ts, up))
        return 0.0
    end
    du0 = _member_u0_slope(set, m, ts)
    if up
        return set.member_rails[4, m, ts] - du0
    end
    return du0 - set.member_rails[3, m, ts]
end

function _refresh_group_rails!(set::InnerControlSet, Vm, ts::Int, devs, off::Int)
    for (i, d) in enumerate(devs)
        k = off + i
        if !iszero(set.row_group[k])
            row = set.rows[k]
            lo, hi, dlo, dhi = _effective_rails(d, row, _terminal_vm(d, row, Vm))
            set.member_rails[1, k, ts] = lo
            set.member_rails[2, k, ts] = hi
            set.member_rails[3, k, ts] = dlo
            set.member_rails[4, k, ts] = dhi
        end
    end
    return
end

# Evaluate the voltage-dependent rails of the group members at the terminal voltages `Vm`.
function _refresh_member_rails!(set::InnerControlSet, cd::ControlledDeviceSet, Vm, ts::Int)
    _refresh_group_rails!(set, Vm, ts, cd.shunts, set.offsets.shunts)
    _refresh_group_rails!(set, Vm, ts, cd.facts, set.offsets.facts)
    return
end

# Summed range of the free members: all, the higher tiers of member `k`, its own tier, and the
# lower tiers.
function _group_range_sums(g::ControlGroup, k::Int, set::InnerControlSet, ts::Int, up::Bool)
    total = 0.0
    before = 0.0
    in_tier = 0.0
    after = 0.0
    for j in eachindex(g.members)
        mj = g.members[j]
        if !_is_held(set, mj, ts)
            r = _member_range(set, mj, ts, up)
            total += r
            if g.tiers[j] < g.tiers[k]
                before += r
            elseif g.tiers[j] == g.tiers[k]
                in_tier += r
            else
                after += r
            end
        end
    end
    return total, before, in_tier, after
end

# `ξ` above 0.5 raises the members; at exactly 0.5 the curve starts up when any member can rise.
function _group_moves_up(g::ControlGroup, ξ::Float64, set::InnerControlSet, ts::Int)::Bool
    if ξ > 0.5
        return true
    elseif ξ < 0.5
        return false
    end
    for m in g.members
        if !_is_held(set, m, ts) && _member_range(set, m, ts, true) > 0.0
            return true
        end
    end
    return false
end

"""Actuator `u_k(ξ)` of member `k` of group `g` and its slope `∂u_k/∂ξ`. At `ξ = 0.5` every
member is at `u0`. Moving away from 0.5, the tiers move in priority order, and each tier takes a
segment of width proportional to its summed range. Inside a tier the members move in proportion
to their range. A pinned member or a member that `_is_held` holds stays at `u_fix`. The slope
at a segment end belongs to the next segment.

The last tier that has range in the direction of motion continues with its slope past `ξ = 0`
and `ξ = 1`. The group row holds `ξ` in [0, 1] at a solution, so the members end inside their
rails. A clamp here would give the `ξ` column of the Jacobian no entry when a saturated group
must back off."""
function _group_member_actuator(
    g::ControlGroup, k::Int, ξ::Float64, set::InnerControlSet, ts::Int,
)::Tuple{Float64, Float64}
    m = g.members[k]
    if set.pinned[m, ts] || _is_held(set, m, ts)
        return set.u_fix[m, ts], 0.0
    end
    u0 = _member_u0(set, m, ts)
    up = _group_moves_up(g, ξ, set, ts)
    total, before, in_tier, after = _group_range_sums(g, k, set, ts, up)
    range_k = _member_range(set, m, ts, up)
    if iszero(range_k)
        return u0, 0.0
    end
    start = 0.5 * before / total
    width = 0.5 * in_tier / total
    p = abs(ξ - 0.5)
    last_tier = iszero(after)
    f = max((p - start) / width, 0.0)
    if !last_tier
        f = min(f, 1.0)
    end
    slope = 0.0
    if start <= p && (last_tier || p < start + width)
        slope = range_k / width
    end
    if up
        return u0 + f * range_k, slope
    end
    return u0 - f * range_k, slope
end

_member_position(g::ControlGroup, k::Int) = searchsortedfirst(g.members, k)

"""Direction and range sums of member `k` at `ξ`: `(up, total, before, in_tier, after)`. They do
not depend on the member `j` of `_group_member_voltage_slope`, so the caller computes them once
per member `k`."""
function _group_slope_sums(
    g::ControlGroup, k::Int, ξ::Float64, set::InnerControlSet, ts::Int,
)::Tuple{Bool, Float64, Float64, Float64, Float64}
    up = _group_moves_up(g, ξ, set, ts)
    total, before, in_tier, after = _group_range_sums(g, k, set, ts, up)
    return up, total, before, in_tier, after
end

"""`∂u_k/∂Vt_j`: slope of the actuator of member `k` with respect to the terminal voltage of
member `j`, through the voltage-dependent rail of `j`. Same segment rule as
`_group_member_actuator`. `sums` is `_group_slope_sums(g, k, ξ, set, ts)`."""
function _group_member_voltage_slope(
    g::ControlGroup, k::Int, j::Int, ξ::Float64, set::InnerControlSet, ts::Int,
    sums::Tuple{Bool, Float64, Float64, Float64, Float64},
)::Float64
    m = g.members[k]
    mj = g.members[j]
    if _is_held(set, m, ts) || _is_held(set, mj, ts)
        return 0.0
    end
    up, total, before, in_tier, after = sums
    range_k = _member_range(set, m, ts, up)
    base = 0.0
    if j == k
        base = _member_u0_slope(set, m, ts)
    end
    if iszero(range_k)
        return base
    end
    p = abs(ξ - 0.5)
    a = 2 * p * total - before
    last_tier = iszero(after)
    dc = 0.0
    if j == k
        dc = max(a / in_tier, 0.0)
        if !last_tier
            dc = min(dc, 1.0)
        end
    end
    if 0.0 <= a && (last_tier || a < in_tier)
        dbefore = 0.0
        din = 0.0
        if g.tiers[j] < g.tiers[k]
            dbefore = 1.0
        elseif g.tiers[j] == g.tiers[k]
            din = 1.0
        end
        dc += range_k * ((2 * p - dbefore) * in_tier - a * din) / (in_tier * in_tier)
    end
    if up
        return base + dc * _member_range_slope(set, mj, ts, up)
    end
    return base - dc * _member_range_slope(set, mj, ts, up)
end

# Actuator of row `k` at the state `x`: the tail state, or the member value of its group.
function _row_actuator(set::InnerControlSet, k::Int, x, ts::Int)::Float64
    ξ = x[set.tail_offset + set.tail_slot[k]]
    g = set.row_group[k]
    if iszero(g)
        return ξ
    end
    grp = set.groups[g]
    return first(_group_member_actuator(grp, _member_position(grp, k), ξ, set, ts))
end

# Not `_row_fixed`: a member pin does not fix the coordinator, `group_pinned` does.
function _group_fixed(set::InnerControlSet, g::ControlGroup, ts::Int)::Bool
    if set.release_pending[ts]
        return true
    end
    for m in g.members
        if !_is_held(set, m, ts)
            return false
        end
    end
    return true
end

function _add_group_injections!(F, Vm, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Δu = _row_actuator(set, k, x, ts) - set.u0[k, ts]
        F[2 * t] -= Δu * _injection_scale(d, Vm[t])
    end
    return
end

"""Add the change `u − u0` of each actuator to the reactive balance of its terminal bus."""
function _add_control_injections!(F, R::ACPowerFlowResidual, data, x, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    cd = data.controlled_devices
    Vm = R.bus_state.Vm
    _refresh_member_rails!(set, cd, Vm, ts)
    _add_group_injections!(F, Vm, set, x, ts, cd.shunts, set.offsets.shunts)
    _add_group_injections!(F, Vm, set, x, ts, cd.facts, set.offsets.facts)
    return
end

# Change of the from-side and to-side admittance terms from the base Y-bus (actuator `d.initial`).
function _branch_delta_terms(d::ControlledBranch, p::Float64)
    Y = _branch_terms(d, p)
    Y0 = _branch_terms(d, d.initial)
    return Y[1] - Y0[1], Y[2] - Y0[2], Y[3] - Y0[3]
end

# From-side and to-side currents of admittance terms `dYff`, `dYft`, `dYtf`. The same map takes
# the delta terms to the delta currents, and their `p`-derivatives to the current derivatives.
function _branch_currents(dYff, dYft, dYtf, Vf::ComplexF64, Vt::ComplexF64)
    return ComplexF64(dYff * Vf + dYft * Vt), ComplexF64(dYtf * Vf)
end

function _add_branch_group_injections!(F, bs::PolarBusState, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        p = x[set.tail_offset + set.tail_slot[off + i]]
        f, t = d.from_ix, d.to_ix
        Vf = _bus_voltage(bs, f)
        Vt = _bus_voltage(bs, t)
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        dIf, dIt = _branch_currents(dYff, dYft, dYtf, Vf, Vt)
        dSf = Vf * conj(dIf)
        dSt = Vt * conj(dIt)
        F[2 * f - 1] += real(dSf)
        F[2 * f] += imag(dSf)
        F[2 * t - 1] += real(dSt)
        F[2 * t] += imag(dSt)
    end
    return
end

"""Add the change of each controlled branch from the base Y-bus to the power balance of its
from and to buses. The base Y-bus holds each branch at `d.initial`, and the Y-bus is never
written during a solve."""
function _add_branch_control_injections!(F, R::ACPowerFlowResidual, data, x, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    cd = data.controlled_devices
    offs = set.offsets
    bs = R.bus_state
    _add_branch_group_injections!(F, bs, set, x, ts, cd.voltage_taps, 0)
    _add_branch_group_injections!(F, bs, set, x, ts, cd.flow_taps, offs.flow_taps)
    _add_branch_group_injections!(F, bs, set, x, ts, cd.phase_shifters, offs.phase_shifters)
    return
end

# The group row is written once, by the first member. Every member gets its own `y`, `u_eval`
# and `u_slope`.
function _add_member_row!(F, bs, set, x, ts, ε, d, k::Int, g::Int)
    grp = set.groups[g]
    row = set.rows[k]
    slot = set.tail_offset + set.tail_slot[k]
    ξ = x[slot]
    set.ξ_eval[g, ts] = ξ
    u, du = _group_member_actuator(grp, _member_position(grp, k), ξ, set, ts)
    y = _control_y(d, bs, row, u)
    set.y[k, ts] = y
    set.u_eval[k, ts] = u
    set.u_slope[k, ts] = du
    if k != first(grp.members)
        return
    end
    y_lo, y_hi = _row_band(set, k, ts)
    if set.group_pinned[g, ts] || _group_fixed(set, grp, ts)
        F[slot] = ξ - set.ξ_fix[g, ts]
        set.dr[1, k, ts] = 1.0
        set.dr[2, k, ts] = 0.0
    else
        r, dr_du, dr_dy, _, _ = eval_control_row(
            ξ, y, y_lo, y_hi, 0.0, 1.0, 0.5,
            set.κ[k, ts], ε,
        )
        F[slot] = r
        set.dr[1, k, ts] = dr_du
        set.dr[2, k, ts] = dr_dy
    end
    set.dr[3, k, ts] = 0.0
    set.dr[4, k, ts] = 0.0
    return
end

function _add_group_rows!(F, bs, set, x, ts, ε, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        g = set.row_group[k]
        if !iszero(g)
            _add_member_row!(F, bs, set, x, ts, ε, d, k, g)
            continue
        end
        row = set.rows[k]
        slot = set.tail_offset + set.tail_slot[k]
        u = x[slot]
        u0 = set.u0[k, ts]
        y = _control_y(d, bs, row, u)
        set.y[k, ts] = y
        set.u_eval[k, ts] = u
        if _row_fixed(set, k, ts)
            F[slot] = u - set.u_fix[k, ts]
            set.dr[1, k, ts] = 1.0
            set.dr[2, k, ts] = 0.0
            set.dr[3, k, ts] = 0.0
            set.dr[4, k, ts] = 0.0
        else
            u_lo, u_hi, _, _ = _effective_rails(d, row, _terminal_vm(d, row, bs.Vm))
            y_lo, y_hi = _row_band(set, k, ts)
            r, du, dy, dlo, dhi = eval_control_row(
                u, y, y_lo, y_hi, u_lo, u_hi, u0,
                set.κ[k, ts], ε,
            )
            F[slot] = r
            set.dr[1, k, ts] = du
            set.dr[2, k, ts] = dy
            set.dr[3, k, ts] = dlo
            set.dr[4, k, ts] = dhi
        end
    end
    return
end

"""Write the control rows into the residual `F` and the partials into `data.inner_control.dr`.
The injections of the same evaluation refresh `member_rails` before the rows read them."""
function _add_control_rows!(F, R::ACPowerFlowResidual, data, x, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    _add_all_group_rows!(F, R.bus_state, set, x, ts, data.controlled_devices)
    return
end

function _add_all_group_rows!(F, bs, set, x, ts::Int, cd::ControlledDeviceSet)
    ε = set.ε[ts]
    offs = set.offsets
    _add_group_rows!(F, bs, set, x, ts, ε, cd.voltage_taps, 0)
    _add_group_rows!(F, bs, set, x, ts, ε, cd.flow_taps, offs.flow_taps)
    _add_group_rows!(F, bs, set, x, ts, ε, cd.phase_shifters, offs.phase_shifters)
    _add_group_rows!(F, bs, set, x, ts, ε, cd.shunts, offs.shunts)
    _add_group_rows!(F, bs, set, x, ts, ε, cd.facts, offs.facts)
    return
end

"""Triplets `(rows, cols)` of the control entries of the polar Jacobian."""
function _create_jacobian_matrix_structure_control(data)
    set = data.inner_control
    rows = Int[]
    cols = Int[]
    if isempty(set.rows)
        return rows, cols
    end
    cd = data.controlled_devices
    offs = set.offsets
    for k in (offs.shunts + 1):length(set.rows)
        row = set.rows[k]
        c = set.tail_offset + set.tail_slot[k]
        t = row.terminal_ix
        g = set.row_group[k]
        if iszero(g)
            append!(rows, (2 * t, c, c, c))
            append!(cols, (c, c, 2 * row.regulated_ix - 1, 2 * t - 1))
        else
            # the group row has constant rails; the member rails of the group move the Q row
            push!(rows, 2 * t)
            push!(cols, c)
            for mj in set.groups[g].members
                push!(rows, 2 * t)
                push!(cols, 2 * set.rows[mj].terminal_ix - 1)
            end
            if k == first(set.groups[g].members)
                append!(rows, (c, c))
                append!(cols, (c, 2 * row.regulated_ix - 1))
            end
        end
    end
    _structure_branch_control!(rows, cols, set, cd.voltage_taps, 0)
    _structure_branch_control!(rows, cols, set, cd.flow_taps, offs.flow_taps)
    _structure_branch_control!(rows, cols, set, cd.phase_shifters, offs.phase_shifters)
    return rows, cols
end

# (from/to P and Q rows, u col), then the control row against its u col and the buses it reads.
function _structure_branch_control!(rows, cols, set, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        c = set.tail_offset + set.tail_slot[k]
        f, t = d.from_ix, d.to_ix
        append!(rows, (2 * f - 1, 2 * f, 2 * t - 1, 2 * t, c))
        append!(cols, (c, c, c, c, c))
        _structure_control_row!(rows, cols, regulated_quantity(d), c, set.rows[k], f, t)
    end
    return
end

function _structure_control_row!(rows, cols, ::BusVoltage, c, row::ControlRow, f, t)
    push!(rows, c)
    push!(cols, 2 * row.regulated_ix - 1)
    return
end

function _structure_control_row!(
    rows, cols, ::Union{ReactivePowerFlow, ActivePowerFlow}, c, ::ControlRow, f, t,
)
    append!(rows, (c, c, c, c))
    append!(cols, (2 * f - 1, 2 * f, 2 * t - 1, 2 * t))
    return
end

# The first member writes the group row. Every member adds its own terms, because two members
# can share a terminal bus. `_zero_group_slots!` clears the slots they add to.
function _set_member_jacobian!(Jv, Vm, set, data, ts, d, k::Int, g::Int)
    grp = set.groups[g]
    row = set.rows[k]
    c = set.tail_offset + set.tail_slot[k]
    t = row.terminal_ix
    Vt = Vm[t]
    if k == first(grp.members)
        reg = row.regulated_ix
        Jv[c, c] = set.dr[1, k, ts]
        Jv[c, 2 * reg - 1] = 0.0
        if _has_vm_state(data, reg, ts)
            Jv[c, 2 * reg - 1] = set.dr[2, k, ts]
        end
    end
    Jv[2 * t, c] += -_injection_scale(d, Vt) * set.u_slope[k, ts]
    if _has_vm_state(data, t, ts)
        Jv[2 * t, 2 * t - 1] +=
            -(set.u_eval[k, ts] - set.u0[k, ts]) * _injection_dscale(d, Vt)
    end
    kp = _member_position(grp, k)
    sums = _group_slope_sums(grp, kp, set.ξ_eval[g, ts], set, ts)
    for (j, mj) in enumerate(grp.members)
        tj = set.rows[mj].terminal_ix
        if _has_vm_state(data, tj, ts)
            Jv[2 * t, 2 * tj - 1] +=
                -_injection_scale(d, Vt) *
                _group_member_voltage_slope(grp, kp, j, set.ξ_eval[g, ts], set, ts, sums)
        end
    end
    return
end

# Clear the member column entries and the member voltage slots outside the Y-bus pattern, which
# the bus sweep does not rewrite. All groups clear before any group adds, because two groups can
# share a terminal bus.
function _zero_group_slots!(Jv, set::InnerControlSet, data)
    for grp in set.groups
        c = set.tail_offset + set.tail_slot[first(grp.members)]
        for m in grp.members
            tm = set.rows[m].terminal_ix
            Jv[2 * tm, c] = 0.0
            for mj in grp.members
                tj = set.rows[mj].terminal_ix
                if !(tj in data.neighbors[tm])
                    Jv[2 * tm, 2 * tj - 1] = 0.0
                end
            end
        end
    end
    return
end

function _set_group_jacobian!(Jv, Vm, set, data, ts, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        g = set.row_group[k]
        if !iszero(g)
            _set_member_jacobian!(Jv, Vm, set, data, ts, d, k, g)
            continue
        end
        row = set.rows[k]
        c = set.tail_offset + set.tail_slot[k]
        t = row.terminal_ix
        g = row.regulated_ix
        Vt = Vm[t]
        # The two Vm slots coincide when the actuator regulates its own bus, so zero first.
        Jv[c, 2 * g - 1] = 0.0
        Jv[c, 2 * t - 1] = 0.0
        Jv[c, c] = set.dr[1, k, ts]
        Jv[2 * t, c] = -_injection_scale(d, Vt)
        if _has_vm_state(data, g, ts)
            Jv[c, 2 * g - 1] += set.dr[2, k, ts]
        end
        if _has_vm_state(data, t, ts)
            _, _, dlo, dhi = _effective_rails(d, row, Vt)
            Jv[c, 2 * t - 1] += set.dr[3, k, ts] * dlo + set.dr[4, k, ts] * dhi
            Jv[2 * t, 2 * t - 1] +=
                -(set.u_eval[k, ts] - set.u0[k, ts]) * _injection_dscale(d, Vt)
        end
    end
    return
end

function _add_bus_partials!(Jv, data, ts, rp::Int, rq::Int, b::Int, dVm, dθ)
    if _has_vm_state(data, b, ts)
        Jv[rp, 2 * b - 1] += real(dVm)
        Jv[rq, 2 * b - 1] += imag(dVm)
    end
    if _has_angle_state(data, b, ts)
        Jv[rp, 2 * b] += real(dθ)
        Jv[rq, 2 * b] += imag(dθ)
    end
    return
end

# The bus sweep already wrote the Y-bus entries of the rows `rp`, `rq`, so the injection
# partials add to them.
function _set_branch_group_jacobian!(J::ACPowerFlowJacobian, set, data, ts, devs, off)
    Jv = J.Jv
    bs = J.bus_state
    for (i, d) in enumerate(devs)
        k = off + i
        c = set.tail_offset + set.tail_slot[k]
        p = set.u_eval[k, ts]
        f, t = d.from_ix, d.to_ix
        Vf = _bus_voltage(bs, f)
        Vt = _bus_voltage(bs, t)
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        dIf, dIt = _branch_currents(dYff, dYft, dYtf, Vf, Vt)
        dθf, dθt, dVmf, dVmt = _flow_partials_polar(Vf, Vt, dYff, dYft, dIf)
        eθt, eθf, eVmt, eVmf = _flow_partials_polar(Vt, Vf, zero(ComplexF64), dYtf, dIt)
        dYff_du, dYft_du, dYtf_du = _branch_dY(d, p)
        dIf_du, dIt_du = _branch_currents(dYff_du, dYft_du, dYtf_du, Vf, Vt)
        dSf_du = Vf * conj(dIf_du)
        dSt_du = Vt * conj(dIt_du)
        Jv[2 * f - 1, c] = real(dSf_du)
        Jv[2 * f, c] = imag(dSf_du)
        Jv[2 * t - 1, c] = real(dSt_du)
        Jv[2 * t, c] = imag(dSt_du)
        _add_bus_partials!(Jv, data, ts, 2 * f - 1, 2 * f, f, dVmf, dθf)
        _add_bus_partials!(Jv, data, ts, 2 * f - 1, 2 * f, t, dVmt, dθt)
        _add_bus_partials!(Jv, data, ts, 2 * t - 1, 2 * t, t, eVmt, eθt)
        _add_bus_partials!(Jv, data, ts, 2 * t - 1, 2 * t, f, eVmf, eθf)
        _set_branch_row_jacobian!(regulated_quantity(d), d, J, set, data, ts, k, c, p)
    end
    return
end

function _set_branch_row_jacobian!(
    ::BusVoltage, d::ControlledBranch, J, set, data, ts, k::Int, c::Int, p::Float64,
)
    g = set.rows[k].regulated_ix
    J.Jv[c, c] = set.dr[1, k, ts]
    J.Jv[c, 2 * g - 1] = 0.0
    if _has_vm_state(data, g, ts)
        J.Jv[c, 2 * g - 1] = set.dr[2, k, ts]
    end
    return
end

function _set_branch_row_jacobian!(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch, J, set, data, ts,
    k::Int, c::Int, p::Float64,
)
    Jv = J.Jv
    f, t = d.from_ix, d.to_ix
    Vf = _bus_voltage(J.bus_state, f)
    Vt = _bus_voltage(J.bus_state, t)
    Yff, Yft, If = _from_side_terms(d, Vf, Vt, p)
    dθf, dθt, dVmf, dVmt = _flow_partials_polar(Vf, Vt, Yff, Yft, If)
    dr_dy = set.dr[2, k, ts]
    dy_du = _flow_component(q, _explicit_dSf(d, Vf, Vt, p))
    Jv[c, c] = set.dr[1, k, ts] + dr_dy * dy_du
    for (b, dVm, dθ) in ((f, dVmf, dθf), (t, dVmt, dθt))
        Jv[c, 2 * b - 1] = 0.0
        Jv[c, 2 * b] = 0.0
        if _has_vm_state(data, b, ts)
            Jv[c, 2 * b - 1] = dr_dy * _flow_component(q, dVm)
        end
        if _has_angle_state(data, b, ts)
            Jv[c, 2 * b] = dr_dy * _flow_component(q, dθ)
        end
    end
    return
end

"""Write the control entries of the polar Jacobian. The bus sweep already wrote the
`(terminal Q row, Vm)` entry, so this adds to it."""
function _set_entries_for_control(data, J::ACPowerFlowJacobian, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    cd = data.controlled_devices
    Vm = J.bus_state.Vm
    offs = set.offsets
    _zero_group_slots!(J.Jv, set, data)
    _set_branch_group_jacobian!(J, set, data, ts, cd.voltage_taps, 0)
    _set_branch_group_jacobian!(J, set, data, ts, cd.flow_taps, offs.flow_taps)
    _set_branch_group_jacobian!(J, set, data, ts, cd.phase_shifters, offs.phase_shifters)
    _set_group_jacobian!(J.Jv, Vm, set, data, ts, cd.shunts, offs.shunts)
    _set_group_jacobian!(J.Jv, Vm, set, data, ts, cd.facts, offs.facts)
    return
end

"""Copy the control band of the state `x` into `set.u[:, ts]`. A group slot holds `ξ`, which goes
to `set.ξ[:, ts]`. Each member gets its actuator `u_k(ξ)`."""
function _write_control_tail!(set::InnerControlSet, x::AbstractVector{Float64}, ts::Int)
    for row in eachindex(set.rows)
        g = set.row_group[row]
        if !iszero(g)
            set.ξ[g, ts] = x[set.tail_offset + set.tail_slot[row]]
        end
        set.u[row, ts] = _row_actuator(set, row, x, ts)
    end
    return
end

"""`true` when the PV-bus rule holds the row at `u0`. At a PV or REF regulated bus `|V|` is
pinned. At a PV or REF terminal bus the Q row solves for the generator Q, so the actuator has
no effect on the voltage. A flow row (`regulated_ix == 0`) and a branch row (`terminal_ix == 0`)
fail the matching test."""
function _hold_device_row(data, row::ControlRow, ts::Int)::Bool
    regulated =
        !iszero(row.regulated_ix) &&
        _reactive_power_is_state(data.bus_type[row.regulated_ix, ts])
    terminal =
        !iszero(row.terminal_ix) &&
        _reactive_power_is_state(data.bus_type[row.terminal_ix, ts])
    return regulated || terminal
end

# Slots of the state that `_row_dydu` reads.
_bus_state_slots(::ACPowerFlowResidual, b::Int) = (2 * b - 1, 2 * b)

"""The device of row `row`, by the group ranges of `offs`."""
function _row_device(cd::ControlledDeviceSet, offs::GroupOffsets, row::Int)
    return _with_row_device(identity, cd, offs, row)
end

# Function barrier: `_row_device` returns a union of five device types, which inference widens
# to an abstract type. Each branch here calls `f` with one concrete device.
function _with_row_device(
    f::F,
    cd::ControlledDeviceSet,
    offs::GroupOffsets,
    row::Int,
) where {F}
    if row <= offs.flow_taps
        return f(cd.voltage_taps[row])
    elseif row <= offs.phase_shifters
        return f(cd.flow_taps[row - offs.flow_taps])
    elseif row <= offs.shunts
        return f(cd.phase_shifters[row - offs.phase_shifters])
    elseif row <= offs.facts
        return f(cd.shunts[row - offs.shunts])
    end
    return f(cd.facts[row - offs.facts])
end

function _row_state_slots(
    residual::ACPowerFlowResidual,
    data,
    set::InnerControlSet,
    row::Int,
)
    return _with_row_device(data.controlled_devices, set.offsets, row) do d
        return _row_state_slots(regulated_quantity(d), d, residual, set, row)
    end
end

function _row_state_slots(
    ::BusVoltage, d, residual::ACPowerFlowResidual, set::InnerControlSet, row::Int,
)
    return collect(Int, _bus_state_slots(residual, set.rows[row].regulated_ix))
end

function _row_state_slots(
    ::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch,
    residual::ACPowerFlowResidual, ::InnerControlSet, ::Int,
)
    return vcat(
        collect(Int, _bus_state_slots(residual, d.from_ix)),
        collect(Int, _bus_state_slots(residual, d.to_ix)),
    )
end

"""Change of the regulated quantity of row `row` per unit of its tail state, read from the
solution `z` of the transposed-adjoint solve. It is linear in `z`, plus a constant direct term."""
function _row_dydu(
    residual,
    data,
    set::InnerControlSet,
    row::Int,
    z::AbstractVector{Float64},
    ts::Int,
)::Float64
    return _with_row_device(data.controlled_devices, set.offsets, row) do d
        return _row_dydu(regulated_quantity(d), d, residual, data, set, row, z, ts)
    end
end

function _row_dydu(
    ::BusVoltage, d, residual, data, set::InnerControlSet, row::Int,
    z::AbstractVector{Float64}, ts::Int,
)::Float64
    cbus = set.rows[row].regulated_ix
    if !_has_vm_state(data, cbus, ts)
        return 0.0
    end
    return -_dVm_from_sol(residual, z, cbus, data, ts)
end

# `z = dx/du`, so the bus terms add.
function _row_dydu(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch,
    residual::ACPowerFlowResidual, data, set::InnerControlSet, row::Int,
    z::AbstractVector{Float64}, ts::Int,
)::Float64
    p = set.u[row, ts]
    f, t = d.from_ix, d.to_ix
    Vf = _bus_voltage(residual.bus_state, f)
    Vt = _bus_voltage(residual.bus_state, t)
    Yff, Yft, If = _from_side_terms(d, Vf, Vt, p)
    dθf, dθt, dVmf, dVmt = _flow_partials_polar(Vf, Vt, Yff, Yft, If)
    dS = _explicit_dSf(d, Vf, Vt, p)
    for (b, dVm, dθ) in ((f, dVmf, dθf), (t, dVmt, dθt))
        if _has_vm_state(data, b, ts)
            dS += dVm * z[2 * b - 1]
        end
        if _has_angle_state(data, b, ts)
            dS += dθ * z[2 * b]
        end
    end
    return _flow_component(q, ComplexF64(dS))
end

# Direct terms `d_i` of `_row_dydu`: its value at `z = 0`.
function _row_direct_terms(residual, data, set::InnerControlSet, rows::Vector{Int}, ts::Int)
    z = zeros(length(residual.Rv))
    d = Vector{Float64}(undef, length(rows))
    for (i, k) in enumerate(rows)
        d[i] = _row_dydu(residual, data, set, k, z, ts)
    end
    return d
end

# Sparse `n × m` matrix `B` of the coefficients `c_i` of `_row_dydu`, one column per row.
function _row_coefficients(
    residual, data, set::InnerControlSet, rows::Vector{Int}, d::Vector{Float64}, ts::Int,
)
    n = length(residual.Rv)
    z = zeros(n)
    I = Int[]
    J = Int[]
    V = Float64[]
    for (i, k) in enumerate(rows)
        for s in _row_state_slots(residual, data, set, k)
            z[s] = 1.0
            c = _row_dydu(residual, data, set, k, z, ts) - d[i]
            z[s] = 0.0
            if !iszero(c)
                push!(I, s)
                push!(J, i)
                push!(V, c)
            end
        end
    end
    return sparse(I, J, V, n, length(rows))
end

"""Fill `X[j, i] = c_iᵀ z_j` with `z_j = A⁻¹ e_{t_j}`, one forward solve per row,
`KLU_RHS_PER_PASS` rows at a time. With `full = false` fill only the diagonal, which is all the κ
computation reads. The discrete tier uses `full = true`."""
function _forward_rows!(
    X::Matrix{Float64},
    residual,
    data,
    set::InnerControlSet,
    rows::Vector{Int},
    cache,
    ts::Int;
    full::Bool = false,
)::Vector{Float64}
    d = _row_direct_terms(residual, data, set, rows, ts)
    buffer =
        Matrix{Float64}(undef, length(residual.Rv), min(length(rows), KLU_RHS_PER_PASS))
    for block in Iterators.partition(eachindex(rows), KLU_RHS_PER_PASS)
        Z = view(buffer, :, eachindex(block))
        fill!(Z, 0.0)
        for (c, j) in enumerate(block)
            Z[set.tail_offset + set.tail_slot[rows[j]], c] = 1.0
        end
        solve!(cache, Z)
        for (c, j) in enumerate(block)
            _count!(data, SENSITIVITY_SOLVES, ts)
            z = view(Z, :, c)
            columns = j:j
            if full
                columns = 1:length(rows)
            end
            for i in columns
                X[j, i] = _row_dydu(residual, data, set, rows[i], z, ts) - d[i]
            end
        end
    end
    return d
end

"""Fill all of `X` from one selected-rows transpose solve on the lean LU factors. Its diagonal
equals that of `_forward_rows!`. The factors are extracted, not recomputed."""
function _selected_adjoint!(
    X::Matrix{Float64},
    residual,
    data,
    set::InnerControlSet,
    rows::Vector{Int},
    cache::PNM.KLULinSolveCache{Float64, J_INDEX_TYPE},
    sel::SelectedSolveCache,
    ts::Int,
)::Vector{Float64}
    d = _row_direct_terms(residual, data, set, rows, ts)
    B = _row_coefficients(residual, data, set, rows, d, ts)
    f = PNM.KLUWrapper.extract_lu_factors!(sel.extractor, cache)
    t = Int[set.tail_offset + set.tail_slot[k] for k in rows]
    if isempty(sel.solve) || sel.solve[1].f !== f || sel.rows != t
        s = PNM.KLUWrapper.SelectedRowsSolve(f, t)
        ws = PNM.KLUWrapper.SelectedRowsWorkspace(s)
        empty!(sel.solve)
        empty!(sel.workspace)
        push!(sel.solve, s)
        push!(sel.workspace, ws)
        resize!(sel.rows, length(t))
        copyto!(sel.rows, t)
    end
    PNM.KLUWrapper.selected_tsolve!(X, sel.solve[1], B, sel.workspace[1])
    _count!(data, SENSITIVITY_SOLVES, ts)
    return d
end

function _adjoint_rows!(
    X::Matrix{Float64},
    residual::ACPowerFlowResidual,
    data,
    set::InnerControlSet,
    rows::Vector{Int},
    cache::PNM.KLULinSolveCache{Float64, J_INDEX_TYPE},
    sel::SelectedSolveCache,
    ts::Int;
    full::Bool = false,
)::Vector{Float64}
    if length(rows) >= SELECTED_SOLVE_MIN_ROWS && PNM.KLUWrapper.lean_active(cache)
        return _selected_adjoint!(X, residual, data, set, rows, cache, sel, ts)
    end
    return _forward_rows!(X, residual, data, set, rows, cache, ts; full = full)
end

function _adjoint_rows!(
    X::Matrix{Float64}, residual, data, set::InnerControlSet, rows::Vector{Int},
    cache, ::SelectedSolveCache, ts::Int; full::Bool = false,
)::Vector{Float64}
    return _forward_rows!(X, residual, data, set, rows, cache, ts; full = full)
end

# Rows that need a gain: each free row outside a group, and the first member of each group
# with a free member. A group shares the gain `dy/dξ` of its slot.
function _kappa_rows(set::InnerControlSet, ts::Int)::Vector{Int}
    rows = Int[]
    for k in eachindex(set.rows)
        g = set.row_group[k]
        if iszero(g)
            if !_is_held(set, k, ts) && !set.pinned[k, ts]
                push!(rows, k)
            end
        elseif k == first(set.groups[g].members) && !_group_all_held(set, g, ts) &&
               !set.group_pinned[g, ts]
            push!(rows, k)
        end
    end
    return rows
end

function _group_all_held(set::InnerControlSet, g::Int, ts::Int)::Bool
    for m in set.groups[g].members
        if !_is_held(set, m, ts)
            return false
        end
    end
    return true
end

"""Hold row `k`, and the group it belongs to, at its hold value for the rest of the solve: the
regulated value does not respond to the actuator, so no gain `κ` is usable. The refresh checks the
row again."""
function _hold_without_authority!(
    data, set::InnerControlSet, k::Int, dydu::Float64, ts::Int,
)
    y_lo, y_hi = _row_band(set, k, ts)
    @warn "engine: $(_control_device_name(data.controlled_devices, set, k)) has no authority \
        over its regulated value; it stays at its hold value" ts dydu y = set.y[k, ts] y_lo y_hi maxlog =
        PF_MAX_LOG
    IS.@assert_op set.release_pending[ts] == true
    g = set.row_group[k]
    if iszero(g)
        set.hold[k, ts] = ROW_NO_AUTHORITY
        return
    end
    for m in set.groups[g].members
        set.hold[m, ts] = ROW_NO_AUTHORITY
    end
    return
end

"""Write the gain `κ` of every released row from the factor in `linSolveCache`. Return `true`
when `κ` was written. With `step_ok == false` the factor is unusable and `κ` stays unchanged: a
fixed `κ` has the wrong sign for a row with `∂y/∂u < 0`. Every row is still held when this runs,
so the factor is of `J` with identity control rows. `linSolveCache` has no type annotation:
the LM workspace passes `step_ok = false`."""
function _compute_control_kappa!(
    residual,
    data,
    linSolveCache,
    step_ok::Bool,
    ts::Int,
)::Bool
    if !step_ok
        @debug "engine: no usable factor; rows stay held" ts
        return false
    end
    set = data.inner_control
    rows = _kappa_rows(set, ts)
    m = length(rows)
    if iszero(m)
        return true
    end
    X = Matrix{Float64}(undef, m, m)
    d = _adjoint_rows!(
        X, residual, data, set, rows, linSolveCache,
        _selected_cache(data, linSolveCache), ts,
    )
    for i in 1:m
        dydu = X[i, i] + d[i]
        if abs(dydu) < CONTROL_KAPPA_FLOOR
            _hold_without_authority!(data, set, rows[i], dydu, ts)
        else
            set.κ[rows[i], ts] = 1 / dydu
        end
    end
    for grp in set.groups
        for m in grp.members
            set.κ[m, ts] = set.κ[first(grp.members), ts]
        end
    end
    return true
end

function _control_device_name(cd::ControlledDeviceSet, set::InnerControlSet, k::Int)
    return _row_device(cd, set.offsets, k).name
end

"""Compute `κ` from a new local KLU factor of the Jacobian at the solved state. Every row is
still held. Return `false` when the Jacobian is singular."""
function _fresh_control_kappa!(pf, data, ts::Int; kwargs...)::Bool
    residual, J = _sensitivity_residual_jacobian(pf, data, ts)
    cache = try
        _local_state_factor!(J.Jv, data, ts)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        set = data.inner_control
        names = [
            _control_device_name(data.controlled_devices, set, k)
            for k in eachindex(set.rows) if !_is_held(set, k, ts)
        ]
        @error "engine: singular Jacobian at the solved state; cannot compute the control \
            gains" ts devices = names
        return false
    end
    return _compute_control_kappa!(residual, data, cache, true, ts)
end

"""Save the state `stateVector.x` at which a Newton factor is built, and the norm of its residual
`stateVector.r`, while the rows wait for release or for the gain refresh."""
function _save_factor_state!(data, stateVector, ts::Int)
    if _has_control_rows(data)
        set = data.inner_control
        if set.release_pending[ts] || set.kappa_refresh[ts]
            copyto!(stateVector.x_factor, stateVector.x)
            set.f_prev[ts] = min(set.f_prev[ts], norm(stateVector.r, Inf))
        end
    end
    return
end

# The factor is of J(x_factor); the residual state must be at the same point. `x` is restored
# afterwards. `stateVector` has no type annotation: LM passes its workspace with `step_ok = false`.
function _kappa_at_factor!(
    residual, data, linSolveCache, stateVector, x::Vector{Float64}, step_ok::Bool, ts::Int,
)::Bool
    set = data.inner_control
    if step_ok
        _write_control_tail!(set, stateVector.x_factor, ts)
        residual(data, stateVector.x_factor, ts)
    end
    done = _compute_control_kappa!(residual, data, linSolveCache, step_ok, ts)
    if step_ok
        residual(data, x, ts)
    end
    return done
end

# The held system pivot order fails the residual guard on the released system. A fresh factor
# costs less than a failed refactor plus a repivot. LM passes its workspace: no factor to drop.
_drop_numeric_on_release!(c::PNM.LinearSolverCache) = _drop_numeric!(c)
_drop_numeric_on_release!(::Any) = nothing

# Release the rows when this step has a usable factor and its residual stays within
# `CONTROL_RELEASE_GROWTH` of the lowest residual of the solve. A held start can be far from a
# solution: the gain `κ` of the far state has the wrong sign.
function _try_release_rows!(
    data, residual, linSolveCache, stateVector, x::Vector{Float64}, ts::Int,
)::Bool
    set = data.inner_control
    f = norm(residual.Rv, Inf)
    step_ok =
        _control_step_ok(stateVector, linSolveCache) &&
        f <= CONTROL_RELEASE_GROWTH * set.f_prev[ts]
    released = _kappa_at_factor!(
        residual, data, linSolveCache, stateVector, x, step_ok, ts)
    if isfinite(f)
        set.f_prev[ts] = min(set.f_prev[ts], f)
    end
    if released
        _drop_numeric_on_release!(linSolveCache)
        set.release_pending[ts] = false
        set.kappa_refresh[ts] = f >= CONTROL_KAPPA_REFRESH_NORM
    end
    return released
end

# Fix each unpinned group at its present coordinator. A group fixed at 0.5 would send its members
# back to `u0`, far from the solution, and each release from there asks for another refresh.
function _fix_groups_at_state!(set::InnerControlSet, ts::Int)
    for g in eachindex(set.groups)
        if !set.group_pinned[g, ts]
            set.ξ_fix[g, ts] = set.ξ[g, ts]
        end
    end
    return
end

# The first gain comes from a far state and can have the wrong sign. Hold every row at its
# present value, so that the next accepted step computes the gain again on a factor with held
# rows. A row without authority gets another check.
function _try_refresh_kappa!(
    data, residual, linSolveCache, stateVector, x::Vector{Float64}, ts::Int,
)::Bool
    set = data.inner_control
    if !(norm(residual.Rv, Inf) < CONTROL_KAPPA_REFRESH_NORM) ||
       !_control_step_ok(stateVector, linSolveCache)
        return false
    end
    _write_control_tail!(set, x, ts)
    for k in eachindex(set.rows)
        if set.hold[k, ts] == ROW_NO_AUTHORITY
            set.hold[k, ts] = _structural_hold(data, set, k, ts)
        end
        if !_is_held(set, k, ts) && !set.pinned[k, ts]
            set.u_fix[k, ts] = set.u[k, ts]
        end
    end
    _fix_groups_at_state!(set, ts)
    set.release_pending[ts] = true
    set.kappa_refresh[ts] = false
    return true
end

"""Hook that the Newton loops call after each accepted step. Return `true` when the rows were
released or `κ` was refreshed: the residual at `x` is then stale. `stateVector` has
no type annotation because LM passes its workspace."""
function _after_accepted_step!(
    data,
    residual,
    linSolveCache,
    stateVector,
    x::Vector{Float64},
    ts::Int,
)::Bool
    if !_has_control_rows(data)
        return false
    end
    set = data.inner_control
    changed = false
    if set.release_pending[ts]
        changed = _try_release_rows!(data, residual, linSolveCache, stateVector, x, ts)
    elseif set.kappa_refresh[ts]
        changed = _try_refresh_kappa!(data, residual, linSolveCache, stateVector, x, ts)
    end
    if !set.release_pending[ts]
        changed |= _update_latches!(set, ts)
    end
    _write_control_tail!(set, x, ts)
    return changed
end

"""Save the engine state at the start of a Newton call, for the cold restart."""
function _save_inner_control_start!(data, ts::Int)
    if !_has_control_rows(data)
        return
    end
    set = data.inner_control
    set.latched_start[:, ts] .= view(set.latched, :, ts)
    set.release_start[ts] = set.release_pending[ts]
    set.refresh_start[ts] = set.kappa_refresh[ts]
    set.hold_start[:, ts] .= view(set.hold, :, ts)
    set.u_fix_start[:, ts] .= view(set.u_fix, :, ts)
    set.ξ_fix_start[:, ts] .= view(set.ξ_fix, :, ts)
    return
end

"""Restore the engine state that `_save_inner_control_start!` saved."""
function _rearm_inner_control!(data, ts::Int)
    if !_has_control_rows(data)
        return
    end
    set = data.inner_control
    set.hold[:, ts] .= view(set.hold_start, :, ts)
    for k in eachindex(set.rows)
        if !set.pinned[k, ts]
            set.u_fix[k, ts] = set.u_fix_start[k, ts]
        end
    end
    for g in eachindex(set.groups)
        if !set.group_pinned[g, ts]
            set.ξ_fix[g, ts] = set.ξ_fix_start[g, ts]
        end
    end
    set.release_pending[ts] = set.release_start[ts]
    set.kappa_refresh[ts] = set.refresh_start[ts]
    set.f_prev[ts] = Inf
    set.latched[:, ts] .= view(set.latched_start, :, ts)
    return
end

"""Write `u` of the start state `x0` after the residual evaluation of `_restart_from!`, which
refreshes the member rails that a group actuator reads."""
function _write_inner_control_tail!(data, x0::Vector{Float64}, ts::Int)
    if _has_control_rows(data)
        _write_control_tail!(data.inner_control, x0, ts)
    end
    return
end

_write_device_actuators!(::Nothing, mode, data, ts::Int) = nothing

_snap_held_shunt!(::ContinuousControl, d) = nothing
function _snap_held_shunt!(::DiscreteControl, d)
    d.continuous || snap_to_discrete(d, d.current)
    return
end

"""Store the solved actuators in the device scratch. `save_device_state!` then copies them to the
per-time-step store that the results read."""
function _write_device_actuators!(
    cd::ControlledDeviceSet,
    mode::DeviceControlMode,
    data,
    ts::Int,
)::Nothing
    set = data.inner_control
    for (i, d) in enumerate(cd.voltage_taps)
        d.current = set.u[i, ts]
    end
    for (i, d) in enumerate(cd.flow_taps)
        d.current = set.u[set.offsets.flow_taps + i, ts]
    end
    for (i, d) in enumerate(cd.phase_shifters)
        d.current = set.u[set.offsets.phase_shifters + i, ts]
    end
    _sync_arc_admittances!(data, cd)
    for (i, d) in enumerate(cd.shunts)
        k = set.offsets.shunts + i
        d.current = set.u[k, ts]
        if set.pinned[k, ts] || _is_held(set, k, ts)
            _snap_held_shunt!(mode, d)
        end
    end
    for (i, d) in enumerate(cd.facts)
        u = set.u[set.offsets.facts + i, ts]
        vt = data.bus_magnitude[d.bus_ix, ts]
        # The STATCOM tail is the current `i_q`; the stored unit is the susceptance `b`.
        if d.svc
            d.current = u
        else
            d.current = u / max(vt, 1e-3)
        end
        d.b_lim = _facts_b_limit(d, vt)
        d.saturated = false
    end
    return
end

"""Classify the FACTS saturation of the final state of a time step. The Q-limit rounds and the
discrete tier call `_write_device_actuators!` on states that can still change."""
function _classify_facts_saturation!(
    cd::ControlledDeviceSet,
    data,
    ok::Bool,
    ts::Int,
)::Nothing
    for d in cd.facts
        d.saturated = ok && classify_facts_saturation!(d, measured_value(d, data, ts))
    end
    return
end

"""Pin the band of row `k` to the generator setpoint when the Q-limit loop flipped its regulated
bus. This applies to each row that regulates the bus: a shunt at the bus, a remote shunt, a FACTS
device or a voltage tap. The generator setpoint has priority over the band of the device, so the
device moves to bring the generator back inside its limits."""
function _pin_band!(set::InnerControlSet, data, k::Int, ts::Int)
    ix = set.rows[k].regulated_ix
    pinned = !iszero(ix) && data.q_limit_flipped[ix, ts]
    set.band_pinned[k, ts] = pinned
    if pinned
        set.band_pin[k, ts] = data.bus_voltage_setpoint[ix, ts]
    end
    return
end

# A group is pinned while it has free members and all of them are pinned. A Q-limit round can
# change `hold` between inner solves, so the pin can start or end.
function _refresh_group_pin!(set::InnerControlSet, g::Int, ts::Int)::Nothing
    free = Int[m for m in set.groups[g].members if !_is_held(set, m, ts)]
    pinned = !isempty(free) && all(m -> set.pinned[m, ts], free)
    if pinned && !set.group_pinned[g, ts]
        set.ξ_fix[g, ts] = set.ξ[g, ts]
    elseif !pinned
        set.ξ_fix[g, ts] = 0.5
    end
    set.group_pinned[g, ts] = pinned
    return
end

# A held discrete row that a Q-limit round moved stays on its grid. A row that did not move keeps
# its data value, also when it is off the grid.
_carried_hold(::ContinuousControl, d, u::Float64, u0::Float64) = u
function _carried_hold(::DiscreteControl, d, u::Float64, u0::Float64)::Float64
    if _is_continuous(d)
        return u
    elseif abs(u - u0) < _param_tol(d)
        return u0
    end
    return snap_to_discrete(d, u)
end

"""Run one counted Newton solve. When it ends with the rows still held, no accepted step had a
usable factor (always so for LM): compute `κ` at the solved state, release the rows and solve
again. Return `false` when a solve fails, so a held solution never counts as a result."""
function _newton_with_release!(pf, data, ts::Int; kwargs...)::Bool
    set = data.inner_control
    _count!(data, INNER_SOLVES, ts)
    ok = _newton_power_flow(pf, data, ts; kwargs...)
    if ok && set.release_pending[ts]
        _fresh_control_kappa!(pf, data, ts; kwargs...) || return false
        set.release_pending[ts] = false
        _update_latches!(set, ts)
        @debug "engine: rows not released; rerun with released rows" ts
        _count!(data, INNER_SOLVES, ts)
        ok = _newton_power_flow(pf, data, ts; kwargs...)
    end
    return ok
end

"""Start state of the rows of one solve: held at `u0`, or at the carried value of a Q-limit
round. The mode dispatch happens once, outside the row loop."""
function _hold_rows_at_start!(
    mode::DeviceControlMode, set, data, cd, ts::Int, carry::Bool,
)
    for k in eachindex(set.rows)
        set.hold[k, ts] = _structural_hold(data, set, k, ts)
        if set.pinned[k, ts]
            # The pin level stays.
        elseif carry
            # A later Q-limit round starts every row at the value of the last round. The row
            # equation keeps `u0`, so the solution set does not change.
            set.u_fix[k, ts] = _carried_hold(
                mode,
                _row_device(cd, set.offsets, k),
                set.u[k, ts],
                set.u0[k, ts],
            )
        else
            set.u_fix[k, ts] = set.u0[k, ts]
        end
        set.u[k, ts] = set.u_fix[k, ts]
        _pin_band!(set, data, k, ts)
    end
    return
end

"""Solve one time step with the inner control engine. The rows start held at `u0`, or at the
values of the last round in a later Q-limit round. The Newton hook releases them once a usable
factor gives `κ`."""
function _solve_with_inner_control!(pf, data, ts::Int; kwargs...)::Bool
    set = data.inner_control
    cd = data.controlled_devices
    _refresh_u0!(set, cd, ts)
    carry = !iszero(data.q_limit_rounds[ts]) || set.resume[ts]
    set.resume[ts] = false
    if !carry
        _start_waiting!(set, ts)
    end
    _hold_rows_at_start!(get_device_control(pf), set, data, cd, ts, carry)
    set.ξ[:, ts] .= 0.5
    for g in eachindex(set.groups)
        if !set.group_pinned[g, ts]
            set.ξ_fix[g, ts] = 0.5
        end
        _refresh_group_pin!(set, g, ts)
        set.ξ[g, ts] = set.ξ_fix[g, ts]
    end
    set.latched[:, ts] .= false
    set.release_pending[ts] = true
    set.kappa_refresh[ts] = false
    set.f_prev[ts] = Inf
    set.ε[ts] = 0.0
    pre = _snapshot_state(data, ts)
    # The κ refresh rewrites `u_fix` in the Newton loop. The continuation starts from the
    # rewritten holds. A failed solve restores `hold_start`.
    hold_start = set.u_fix[:, ts]
    ok = _solve_shared_buses!(pf, data, ts, pre; kwargs...)
    if !ok
        # A κ refresh in the continuation rewrote `u_fix` with mid-iterate values.
        set.u_fix[:, ts] .= hold_start
        set.u[:, ts] .= hold_start
    end
    _write_device_actuators!(cd, get_device_control(pf), data, ts)
    return ok
end

"""Run one Newton solve: through the engine when it is active and has rows, else plain."""
function _inner_solve!(pf, data, ts::Int; kwargs...)::Bool
    if _engine_active(pf) && control_tail_length(data) > 0
        return _solve_with_inner_control!(pf, data, ts; kwargs...)
    end
    return _newton_power_flow(pf, data, ts; kwargs...)
end

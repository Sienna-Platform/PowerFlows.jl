"""`true` when `data` holds control rows."""
function _has_control_rows(data::ACPowerFlowData)::Bool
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
    # `q_cap` limits Q. An SVC gives Q = u·Vt² (u is b), and a STATCOM gives Q = u·Vt (u is
    # a current).
    Vt = max(vmag, FACTS_VM_FLOOR)
    rail = d.q_cap / Vt
    drail = -d.q_cap / (Vt * Vt)
    if d.svc
        rail = d.q_cap / (Vt * Vt)
        drail = -2 * d.q_cap / (Vt * Vt * Vt)
    end
    if vmag < FACTS_VM_FLOOR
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
function _control_y(
    ::Union{ControlledSwitchedShunt, ControlledFACTS},
    bs,
    row::ControlRow,
    u,
)
    return bs.Vm[row.regulated_ix]
end

function _control_y(d::ControlledBranch, bs, row::ControlRow, u::Float64)
    return _control_y(regulated_quantity(d), d, bs, row, u)
end

_control_y(::BusVoltage, ::ControlledBranch, bs, row::ControlRow, ::Float64) =
    bs.Vm[row.regulated_ix]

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

function _refresh_family_member_rails!(
    set::InnerControlSet,
    Vm,
    ts::Int,
    devs::AbstractVector{<:AbstractControlledDevice},
    off::Int,
)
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
    _refresh_family_member_rails!(set, Vm, ts, cd.shunts, set.offsets.shunts)
    _refresh_family_member_rails!(set, Vm, ts, cd.facts, set.offsets.facts)
    return
end

# Total range of the free members of `g` above (`up`) or below their settings `u0`.
function _group_range(g::ControlGroup, set::InnerControlSet, ts::Int, up::Bool)::Float64
    total = 0.0
    for m in g.members
        if !_is_held(set, m, ts)
            total += _member_range(set, m, ts, up)
        end
    end
    return total
end

# `true` when the free members of `g` can move above (`up`) or below their settings `u0`. A range of
# rounding size (3 blocks of 0.1 against a setting of 0.3) gives the Jacobian a zero column.
_group_can_move(g::ControlGroup, set::InnerControlSet, ts::Int, up::Bool)::Bool =
    _group_range(g, set, ts, up) > BOUNDS_TOLERANCE

# Rails of `ξ`. A direction in which no member can move ends at 0.5: past it `ξ` moves nothing, so
# a regulating row there gives the Jacobian a zero column.
function _group_rails(
    g::ControlGroup,
    set::InnerControlSet,
    ts::Int,
)::Tuple{Float64, Float64}
    ξ_lo = 0.5
    ξ_hi = 0.5
    if _group_can_move(g, set, ts, false)
        ξ_lo = 0.0
    end
    if _group_can_move(g, set, ts, true)
        ξ_hi = 1.0
    end
    return ξ_lo, ξ_hi
end

# `ξ` above 0.5 raises the members. At exactly 0.5 the curve takes the side with the larger range:
# a gain from a very small range lets the group stay at its near rail.
function _group_moves_up(g::ControlGroup, ξ::Float64, set::InnerControlSet, ts::Int)::Bool
    if ξ == 0.5
        return _group_range(g, set, ts, true) >= _group_range(g, set, ts, false)
    end
    return ξ > 0.5
end

"""Actuator `u(ξ)` of member row `m` of group `g` and its slope `∂u/∂ξ`. At `ξ = 0.5` every member
is at `u0`. At `ξ = 0` and `ξ = 1` every member is at its rail, so each member moves in
proportion to its own range. A pinned member or a member that `_is_held` holds stays at `u_fix`.

The line continues past `ξ = 0` and `ξ = 1`. The group row holds `ξ` in [0, 1] at a solution, so
the members end inside their rails. A clamp here would give the `ξ` column of the Jacobian no
entry when a saturated group must back off."""
function _group_member_actuator(
    g::ControlGroup, m::Int, ξ::Float64, set::InnerControlSet, ts::Int,
)::Tuple{Float64, Float64}
    if set.pinned[m, ts] || _is_held(set, m, ts)
        return set.u_fix[m, ts], 0.0
    end
    up = _group_moves_up(g, ξ, set, ts)
    slope = 2 * _member_range(set, m, ts, up)
    Δu = abs(ξ - 0.5) * slope
    if set.release_pending[ts] && !set.holds_voltage[first(g.members), ts]
        # The group row is held, so the slope sets only the gain.
        slope = 2 * _member_range(set, m, ts, _group_moves_up(g, 0.5, set, ts))
    end
    if up
        return _member_u0(set, m, ts) + Δu, slope
    end
    return _member_u0(set, m, ts) - Δu, slope
end

"""`∂u/∂Vt`: slope of the actuator of member row `m` with respect to its terminal voltage,
through its voltage-dependent rails."""
function _group_member_voltage_slope(
    g::ControlGroup, m::Int, ξ::Float64, set::InnerControlSet, ts::Int,
)::Float64
    if set.pinned[m, ts] || _is_held(set, m, ts)
        return 0.0
    end
    up = _group_moves_up(g, ξ, set, ts)
    du = 2 * abs(ξ - 0.5) * _member_range_slope(set, m, ts, up)
    if up
        return _member_u0_slope(set, m, ts) + du
    end
    return _member_u0_slope(set, m, ts) - du
end

# Actuator of row `k` at the state `x`: the tail state, or the member value of its group.
function _row_actuator(set::InnerControlSet, k::Int, x::Vector{Float64}, ts::Int)::Float64
    ξ = x[set.tail_offset + set.tail_slot[k]]
    g = set.row_group[k]
    if iszero(g)
        return ξ
    end
    return first(_group_member_actuator(set.groups[g], k, ξ, set, ts))
end

_bus_state(R::ACPowerFlowResidual) = R.bus_state

# Add `dS` to the power rows of bus `b`.
function _add_power!(
    F::Vector{Float64}, ::ACPowerFlowResidual, data::ACPowerFlowData, b::Int, ts::Int,
    dS::ComplexF64,
)
    F[2 * b - 1] += real(dS)
    F[2 * b] += imag(dS)
    return
end

function _add_family_injections!(
    F::Vector{Float64}, R::Union{ACPowerFlowResidual, ACRectangularCIResidual},
    data::ACPowerFlowData, Vm, set::InnerControlSet, x::Vector{Float64}, ts::Int,
    devs::AbstractVector{<:AbstractControlledDevice}, off::Int,
)
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Δu = _row_actuator(set, k, x, ts) - set.u0[k, ts]
        _add_power!(F, R, data, t, ts, complex(0.0, -Δu * _injection_scale(d, Vm[t])))
    end
    return
end

"""Add the change `u − u0` of each shunt and FACTS actuator to the reactive balance of its terminal
bus, as `ΔS = V·conj(ΔI)` with `ΔI = j(u − u0)·V` (SVC, shunt) or `j(u − u0)·V/|V|` (STATCOM)."""
function _add_control_injections!(
    F::Vector{Float64}, R::Union{ACPowerFlowResidual, ACRectangularCIResidual},
    data::ACPowerFlowData, x::Vector{Float64}, ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    Vm = _bus_state(R).Vm
    _refresh_member_rails!(set, cd, Vm, ts)
    _add_family_injections!(F, R, data, Vm, set, x, ts, cd.shunts, set.offsets.shunts)
    _add_family_injections!(F, R, data, Vm, set, x, ts, cd.facts, set.offsets.facts)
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
function _branch_currents(
    dYff::ComplexF64,
    dYft::ComplexF64,
    dYtf::ComplexF64,
    Vf::ComplexF64,
    Vt::ComplexF64,
)
    return ComplexF64(dYff * Vf + dYft * Vt), ComplexF64(dYtf * Vf)
end

function _add_branch_family_injections!(
    F::Vector{Float64}, R::Union{ACPowerFlowResidual, ACRectangularCIResidual},
    data::ACPowerFlowData, bs, set::InnerControlSet, x::Vector{Float64}, ts::Int,
    devs::AbstractVector{<:AbstractControlledDevice}, off::Int,
)
    for (i, d) in enumerate(devs)
        p = x[set.tail_offset + set.tail_slot[off + i]]
        f, t = d.from_ix, d.to_ix
        Vf = _bus_voltage(bs, f)
        Vt = _bus_voltage(bs, t)
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        dIf, dIt = _branch_currents(dYff, dYft, dYtf, Vf, Vt)
        _add_power!(F, R, data, f, ts, ComplexF64(Vf * conj(dIf)))
        _add_power!(F, R, data, t, ts, ComplexF64(Vt * conj(dIt)))
    end
    return
end

"""Add the change of each controlled branch from the base Y-bus to the power balance of its
from and to buses: `ΔI_f = ΔY_ff·V_f + ΔY_ft·V_t`, `ΔI_t = ΔY_tf·V_f`. The base Y-bus holds each
branch at `d.initial`, and the Y-bus is never written during a solve."""
function _add_branch_control_injections!(
    F::Vector{Float64}, R::Union{ACPowerFlowResidual, ACRectangularCIResidual},
    data::ACPowerFlowData, x::Vector{Float64}, ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    offs = set.offsets
    bs = _bus_state(R)
    _add_branch_family_injections!(F, R, data, bs, set, x, ts, cd.voltage_taps, 0)
    _add_branch_family_injections!(F, R, data, bs, set, x, ts, cd.flow_taps, offs.flow_taps)
    _add_branch_family_injections!(
        F, R, data, bs, set, x, ts, cd.phase_shifters, offs.phase_shifters,
    )
    return
end

# The group row is written once, by the first member. Every member gets its own `y`, `u_eval`
# and `u_slope`.
function _add_member_row!(
    F::Vector{Float64},
    bs,
    set::InnerControlSet,
    x::Vector{Float64},
    ts::Int,
    ε::Float64,
    d::AbstractControlledDevice,
    k::Int,
    g::Int,
)
    grp = set.groups[g]
    row = set.rows[k]
    slot = set.tail_offset + set.tail_slot[k]
    ξ = x[slot]
    set.ξ_eval[g, ts] = ξ
    u, du = _group_member_actuator(grp, k, ξ, set, ts)
    y = _control_y(d, bs, row, u)
    set.y[k, ts] = y
    set.u_eval[k, ts] = u
    set.u_slope[k, ts] = du
    if k != first(grp.members)
        return
    end
    y_lo, y_hi = _row_band(set, k, ts)
    # Not `_row_fixed`: a member pin does not fix the coordinator, `group_pinned` does.
    if _row_holds_voltage(set, k, ts)
        F[slot] = y - set.v_hold[k, ts]
        set.dr[1, k, ts] = 0.0
        set.dr[2, k, ts] = 1.0
    elseif set.group_pinned[g, ts] || set.release_pending[ts] ||
           _group_all_held(set, g, ts)
        F[slot] = ξ - set.ξ_fix[g, ts]
        set.dr[1, k, ts] = 1.0
        set.dr[2, k, ts] = 0.0
    else
        ξ_lo, ξ_hi = _group_rails(grp, set, ts)
        r, dr_du, dr_dy, _, _ = eval_control_row(
            ξ, y, y_lo, y_hi, ξ_lo, ξ_hi, 0.5,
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

function _add_family_rows!(
    F::Vector{Float64},
    bs,
    set::InnerControlSet,
    x::Vector{Float64},
    ts::Int,
    ε::Float64,
    devs::AbstractVector{<:AbstractControlledDevice},
    off::Int,
)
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
        if _row_holds_voltage(set, k, ts)
            F[slot] = y - set.v_hold[k, ts]
            set.dr[1, k, ts] = 0.0
            set.dr[2, k, ts] = 1.0
            set.dr[3, k, ts] = 0.0
            set.dr[4, k, ts] = 0.0
        elseif _row_fixed(set, k, ts)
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
function _add_control_rows!(
    F::Vector{Float64},
    R::ACPowerFlowResidual,
    data::ACPowerFlowData,
    x::Vector{Float64},
    ts::Int,
)
    set = data.inner_control
    _add_all_family_rows!(F, R.bus_state, set, x, ts, data.controlled_devices)
    return
end

function _add_all_family_rows!(
    F::Vector{Float64},
    bs,
    set::InnerControlSet,
    x::Vector{Float64},
    ts::Int,
    cd::ControlledDeviceSet,
)
    ε = set.ε[ts]
    offs = set.offsets
    _add_family_rows!(F, bs, set, x, ts, ε, cd.voltage_taps, 0)
    _add_family_rows!(F, bs, set, x, ts, ε, cd.flow_taps, offs.flow_taps)
    _add_family_rows!(F, bs, set, x, ts, ε, cd.phase_shifters, offs.phase_shifters)
    _add_family_rows!(F, bs, set, x, ts, ε, cd.shunts, offs.shunts)
    _add_family_rows!(F, bs, set, x, ts, ε, cd.facts, offs.facts)
    return
end

"""Triplets `(rows, cols)` of the control entries of the polar Jacobian."""
function _create_jacobian_matrix_structure_control(data::ACPowerFlowData)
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
            # The group row has constant rails. The member rails move the Q row through the
            # terminal voltage, which the Y-bus pattern holds.
            push!(rows, 2 * t)
            push!(cols, c)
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
function _structure_branch_control!(
    rows::Vector{Int},
    cols::Vector{Int},
    set::InnerControlSet,
    devs::AbstractVector{<:AbstractControlledDevice},
    off::Int,
)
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

function _structure_control_row!(
    rows::Vector{Int},
    cols::Vector{Int},
    ::BusVoltage,
    c::Int,
    row::ControlRow,
    f::Int,
    t::Int,
)
    push!(rows, c)
    push!(cols, 2 * row.regulated_ix - 1)
    return
end

function _structure_control_row!(
    rows::Vector{Int}, cols::Vector{Int}, ::Union{ReactivePowerFlow, ActivePowerFlow},
    c::Int, ::ControlRow, f::Int, t::Int,
)
    append!(rows, (c, c, c, c))
    append!(cols, (2 * f - 1, 2 * f, 2 * t - 1, 2 * t))
    return
end

# The first member writes the group row. Every member adds its own terms, because two members
# can share a terminal bus. `_zero_group_slots!` clears the slots they add to.
function _set_member_jacobian!(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    Vm,
    set::InnerControlSet,
    data::ACPowerFlowData,
    ts::Int,
    d::AbstractControlledDevice,
    k::Int,
    g::Int,
)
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
        du_dVt = _group_member_voltage_slope(grp, k, set.ξ_eval[g, ts], set, ts)
        Jv[2 * t, 2 * t - 1] +=
            -(set.u_eval[k, ts] - set.u0[k, ts]) * _injection_dscale(d, Vt) -
            _injection_scale(d, Vt) * du_dVt
    end
    return
end

# Clear the member column entries, which the bus sweep does not rewrite. All groups clear before
# any group adds, because two members can share a terminal bus.
function _zero_group_slots!(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    set::InnerControlSet,
)
    for grp in set.groups, m in grp.members
        Jv[2 * set.rows[m].terminal_ix, set.tail_offset + set.tail_slot[m]] = 0.0
    end
    return
end

function _set_family_jacobian!(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    Vm,
    set::InnerControlSet,
    data::ACPowerFlowData,
    ts::Int,
    devs::AbstractVector{<:AbstractControlledDevice},
    off::Int,
)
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
        reg = row.regulated_ix
        Vt = Vm[t]
        # The two Vm slots coincide when the actuator regulates its own bus, so zero first.
        Jv[c, 2 * reg - 1] = 0.0
        Jv[c, 2 * t - 1] = 0.0
        Jv[c, c] = set.dr[1, k, ts]
        Jv[2 * t, c] = -_injection_scale(d, Vt)
        if _has_vm_state(data, reg, ts)
            Jv[c, 2 * reg - 1] += set.dr[2, k, ts]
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

function _add_bus_partials!(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    data::ACPowerFlowData,
    ts::Int,
    rp::Int,
    rq::Int,
    b::Int,
    dVm::ComplexF64,
    dθ::ComplexF64,
)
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
function _set_branch_family_jacobian!(
    J::ACPowerFlowJacobian,
    set::InnerControlSet,
    data::ACPowerFlowData,
    ts::Int,
    devs::AbstractVector{<:AbstractControlledDevice},
    off::Int,
)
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
        # `e*` are the partials of S_t. The call swaps the two ends, so the results come in
        # the order (t, f).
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
    ::BusVoltage, d::ControlledBranch, J::ACPowerFlowJacobian, set::InnerControlSet,
    data::ACPowerFlowData, ts::Int, k::Int, c::Int, p::Float64,
)
    reg = set.rows[k].regulated_ix
    J.Jv[c, c] = set.dr[1, k, ts]
    J.Jv[c, 2 * reg - 1] = 0.0
    if _has_vm_state(data, reg, ts)
        J.Jv[c, 2 * reg - 1] = set.dr[2, k, ts]
    end
    return
end

function _set_branch_row_jacobian!(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch,
    J::ACPowerFlowJacobian, set::InnerControlSet, data::ACPowerFlowData, ts::Int,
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
function _set_entries_for_control(data::ACPowerFlowData, J::ACPowerFlowJacobian, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    Vm = J.bus_state.Vm
    offs = set.offsets
    _zero_group_slots!(J.Jv, set)
    _set_branch_family_jacobian!(J, set, data, ts, cd.voltage_taps, 0)
    _set_branch_family_jacobian!(J, set, data, ts, cd.flow_taps, offs.flow_taps)
    _set_branch_family_jacobian!(J, set, data, ts, cd.phase_shifters, offs.phase_shifters)
    _set_family_jacobian!(J.Jv, Vm, set, data, ts, cd.shunts, offs.shunts)
    _set_family_jacobian!(J.Jv, Vm, set, data, ts, cd.facts, offs.facts)
    return
end

"""Copy the control tail of the state `x` into `set.u[:, ts]`. A group slot holds `ξ`, which
goes to `set.ξ[:, ts]`. Each member gets its actuator `u_k(ξ)`."""
function _read_control_tail!(set::InnerControlSet, x::AbstractVector{Float64}, ts::Int)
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
function _pv_bus_rule_holds(data::ACPowerFlowData, row::ControlRow, ts::Int)::Bool
    regulated =
        !iszero(row.regulated_ix) &&
        _reactive_power_is_state(data.bus_type[row.regulated_ix, ts])
    terminal =
        !iszero(row.terminal_ix) &&
        _reactive_power_is_state(data.bus_type[row.terminal_ix, ts])
    return regulated || terminal
end

"""The device of row `row`, by the row ranges of the families in `offs`."""
function _row_device(cd::ControlledDeviceSet, offs::FamilyOffsets, row::Int)
    return _with_row_device(identity, cd, offs, row)
end

# Function barrier: `_row_device` returns a union of five device types, which inference widens
# to an abstract type. Each branch here calls `f` with one concrete device.
function _with_row_device(
    f::F,
    cd::ControlledDeviceSet,
    offs::FamilyOffsets,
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

# Slots of the polar state that `_row_dydu` reads.
function _row_state_slots(data::ACPowerFlowData, set::InnerControlSet, row::Int)
    return _with_row_device(data.controlled_devices, set.offsets, row) do d
        return _row_state_slots(regulated_quantity(d), d, set, row)
    end
end

function _row_state_slots(
    ::BusVoltage, d::AbstractControlledDevice, set::InnerControlSet, row::Int,
)
    b = set.rows[row].regulated_ix
    return [2 * b - 1, 2 * b]
end

function _row_state_slots(
    ::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch, ::InnerControlSet,
    ::Int,
)
    f, t = d.from_ix, d.to_ix
    return [2 * f - 1, 2 * f, 2 * t - 1, 2 * t]
end

"""Change of the regulated quantity of row `row` per unit of its tail state, from the
forward solve `z = dx/du`. It is linear in `z`, plus a constant direct term."""
function _row_dydu(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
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
    ::BusVoltage, d::AbstractControlledDevice,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, row::Int,
    z::AbstractVector{Float64}, ts::Int,
)::Float64
    cbus = set.rows[row].regulated_ix
    if !_has_vm_state(data, cbus, ts)
        return 0.0
    end
    return -_dVm_from_sol(residual, z, cbus)
end

# `z = dx/du`, so the bus terms add.
function _row_dydu(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch,
    residual::ACPowerFlowResidual, data::ACPowerFlowData, set::InnerControlSet, row::Int,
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
function _row_direct_terms(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    set::InnerControlSet,
    rows::Vector{Int},
    ts::Int,
)
    z = zeros(length(residual.Rv))
    d = Vector{Float64}(undef, length(rows))
    for (i, k) in enumerate(rows)
        d[i] = _row_dydu(residual, data, set, k, z, ts)
    end
    return d
end

# Sparse `n × m` matrix `C` of the coefficients `c_i` of `_row_dydu`, one column per row.
function _row_coefficients(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, rows::Vector{Int}, d::Vector{Float64},
    ts::Int,
)
    n = length(residual.Rv)
    z = zeros(n)
    I = Int[]
    J = Int[]
    V = Float64[]
    for (i, k) in enumerate(rows)
        for s in _row_state_slots(data, set, k)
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

"""Fill the gains `dy/du` of `rows`, one forward solve per row, `KLU_RHS_PER_PASS` rows at a time. A
free row does not hold its actuator at `du = 1`, so its solution is divided by the `du` of the row."""
function _forward_gains!(
    gains::Vector{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    set::InnerControlSet,
    rows::Vector{Int},
    cache,
    ts::Int,
)::Nothing
    buffer =
        Matrix{Float64}(undef, length(residual.Rv), min(length(rows), KLU_RHS_PER_PASS))
    for block in Iterators.partition(eachindex(rows), KLU_RHS_PER_PASS)
        Z = view(buffer, :, eachindex(block))
        fill!(Z, 0.0)
        for (c, j) in enumerate(block)
            Z[set.tail_offset + set.tail_slot[rows[j]], c] = 1.0
        end
        PNM.solve!(cache, Z)
        for (c, j) in enumerate(block)
            _count!(data, SENSITIVITY_SOLVES, ts)
            z = view(Z, :, c)
            du = z[set.tail_offset + set.tail_slot[rows[j]]]
            if !isone(du)
                z ./= du
            end
            gains[j] = _row_dydu(residual, data, set, rows[j], z, ts)
        end
    end
    return
end

# The half solves of `sel` on the current factor of `cache`.
function _reload_half_solves!(
    sel::ControlHalfSolves,
    cache::PNM.LinearSolverCache,
)
    if !isempty(sel.factor) && sel.factor[1] === cache
        return PNM.reload!(sel.solves[1])
    end
    h = PNM.HalfSolves(cache)
    empty!(sel.factor)
    empty!(sel.solves)
    push!(sel.factor, cache)
    push!(sel.solves, h)
    return h
end

"""Fill `gains` as `_forward_gains!` does, from half solves on the LU factors. Each gain is
`d_i + c_iᵀ J⁻¹ b_i / b_iᵀ J⁻¹ b_i`. The divisor is 1 for a fixed row. Half solves on `L` and `U`
give it, so no row needs a full solve."""
function _half_solve_gains!(
    gains::Vector{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    set::InnerControlSet,
    rows::Vector{Int},
    cache::PNM.LinearSolverCache,
    sel::ControlHalfSolves,
    ts::Int,
)::Nothing
    d = _row_direct_terms(residual, data, set, rows, ts)
    C = _row_coefficients(residual, data, set, rows, d, ts)
    h = _reload_half_solves!(sel, cache)
    t = Int[set.tail_offset + set.tail_slot[k] for k in rows]
    B = sparse(t, 1:length(rows), 1.0, length(residual.Rv), length(rows))
    order = PNM.half_solve_order(h, B)
    B = B[:, order]
    C = C[:, order]
    all_fixed = all(k -> _row_fixed(set, k, ts), rows)
    for block in PNM.half_solve_blocks(length(rows))
        l = PNM.left_solve!(h, C, block)
        r = PNM.right_solve!(h, B, block)
        for j in block
            gains[order[j]] = dot(l, j, r, j)
        end
        all_fixed && continue
        l = PNM.left_solve!(h, B, block)
        for j in block
            gains[order[j]] /= dot(l, j, r, j)
        end
    end
    gains .+= d
    _count!(data, SENSITIVITY_SOLVES, ts)
    return
end

function _row_gains!(
    gains::Vector{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, rows::Vector{Int},
    cache::PNM.LinearSolverCache, sel::ControlHalfSolves, ts::Int,
)::Nothing
    if _uses_half_solves(rows, cache)
        _half_solve_gains!(gains, residual, data, set, rows, cache, sel, ts)
    else
        _forward_gains!(gains, residual, data, set, rows, cache, ts)
    end
    _regulated_facts_gains!(gains, residual, data, set, rows, cache, sel, ts)
    return
end

# The FACTS units that need a gain and have a voltage to move, one per regulated bus. Each is the
# row of the device, or the first row of its group.
function _regulating_facts_rows(data::ACPowerFlowData, set::InnerControlSet, ts::Int)
    found = Int[]
    buses = Set{Int}()
    for k in _kappa_rows(set, ts)
        bus = set.rows[k].regulated_ix
        if k > set.offsets.facts && _has_vm_state(data, bus, ts) && !(bus in buses)
            push!(found, k)
            push!(buses, bus)
        end
    end
    return found
end

# `true` when the FACTS unit of row `k` cannot move in one direction. A group is at a rail at an end
# of `ξ`.
function _is_at_facts_rail(data::ACPowerFlowData, set::InnerControlSet, k::Int, ts::Int)
    g = set.row_group[k]
    if iszero(g)
        value = set.u[k, ts]
        lo, hi = _row_rails(data, k, ts)
    else
        value = set.ξ[g, ts]
        lo, hi = _group_rails(set.groups[g], set, ts)
    end
    margin = FACTS_RAIL_MARGIN * (hi - lo)
    return value <= lo + margin || value >= hi - margin
end

# The gain of a FACTS device while the other FACTS devices hold their voltages. With the others
# fixed, a network that needs them is past its stability limit, and the gain has the wrong sign: the
# solve then leaves a correct solution. A device at a rail holds no voltage, so it counts as
# fixed for the others.
# Column `j` of `dy` and `du` is the response of the regulated voltages and of the devices to a
# change of row `j`. `dy / du` is the gain matrix with all of them fixed, also when the rows are
# free in the factor. The diagonal of the inverse of its regulating part gives the gains.
function _regulated_facts_gains!(
    gains::Vector{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, rows::Vector{Int},
    cache::PNM.LinearSolverCache, sel::ControlHalfSolves, ts::Int,
)::Nothing
    facts = _regulating_facts_rows(data, set, ts)
    m = length(facts)
    if m < 2 || isdisjoint(facts, rows)
        return
    end
    slots = [set.tail_offset + set.tail_slot[k] for k in facts]
    if _uses_half_solves(rows, cache)
        dy, du = _half_solve_responses(residual, data, set, facts, slots, cache, sel, ts)
    else
        dy, du = _full_solve_responses(residual, data, set, facts, slots, cache, ts)
    end
    _count!(data, SENSITIVITY_SOLVES, ts)
    fixed_gains = LinearAlgebra.lu(transpose(du); check = false)
    LinearAlgebra.issuccess(fixed_gains) || return
    G = transpose(fixed_gains \ transpose(dy))
    holds = findall(k -> !_is_at_facts_rail(data, set, k, ts), facts)
    isempty(holds) && return
    F = LinearAlgebra.lu(G[holds, holds]; check = false)
    LinearAlgebra.issuccess(F) || return
    inverse = LinearAlgebra.inv(F)
    for (i, k) in enumerate(facts)
        at = findfirst(==(k), rows)
        isnothing(at) && continue
        p = findfirst(==(i), holds)
        if isnothing(p)
            gain = G[i, i] - LinearAlgebra.dot(G[i, holds], F \ G[holds, i])
        else
            gain = 1 / inverse[p, p]
        end
        if isfinite(gain)
            gains[at] = gain
        end
    end
    return
end

_uses_half_solves(rows::Vector{Int}, cache::PNM.LinearSolverCache)::Bool =
    length(rows) >= HALF_SOLVE_MIN_ROWS && PNM.supports_half_solves(cache)

# Responses `dy` of the regulated quantities and `du` of the slots of the rows `facts` to a unit
# change of each of these rows.
function _full_solve_responses(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, facts::Vector{Int}, slots::Vector{Int},
    cache::PNM.LinearSolverCache, ts::Int,
)
    Z = zeros(length(residual.Rv), length(facts))
    for (j, t) in enumerate(slots)
        Z[t, j] = 1.0
    end
    PNM.solve!(cache, Z)
    dy = [
        _row_dydu(residual, data, set, k, view(Z, :, j), ts) for
        k in facts, j in eachindex(facts)
    ]
    return dy, Z[slots, :]
end

function _half_solve_responses(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, set::InnerControlSet, facts::Vector{Int}, slots::Vector{Int},
    cache::PNM.LinearSolverCache, sel::ControlHalfSolves, ts::Int,
)
    m = length(facts)
    d = _row_direct_terms(residual, data, set, facts, ts)
    h = _reload_half_solves!(sel, cache)
    B = sparse(slots, 1:m, 1.0, length(residual.Rv), m)
    order = PNM.half_solve_order(h, B)
    B = B[:, order]
    # The left sides of `dy` and of `du`.
    L = hcat(_row_coefficients(residual, data, set, facts, d, ts)[:, order], B)
    X = Matrix{Float64}(undef, 2 * m, m)
    for columns in PNM.half_solve_blocks(m)
        r = PNM.right_solve!(h, B, columns)
        for left in PNM.half_solve_blocks(2 * m)
            l = PNM.left_solve!(h, L, left)
            for j in columns, i in left
                X[i, j] = dot(l, i, r, j)
            end
        end
    end
    place = invperm(order)
    return X[place, place] .+ d, X[m .+ place, place]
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

_rows_without_gain(set::InnerControlSet, ts::Int) =
    filter!(k -> !set.has_gain[k, ts], _kappa_rows(set, ts))

function _group_all_held(set::InnerControlSet, g::Int, ts::Int)::Bool
    for m in set.groups[g].members
        if !_is_held(set, m, ts)
            return false
        end
    end
    return true
end

_regulates_own_bus(set::InnerControlSet, k::Int)::Bool =
    set.rows[k].terminal_ix == set.rows[k].regulated_ix

"""Hold row `k`, and the group it belongs to, at its hold value for the rest of the solve: the
regulated value does not respond to the actuator, or responds against the direction of a tap, so no
gain `κ` is usable. The refresh checks the row again. A FACTS device that a start stage can move goes
to its data setting."""
function _hold_without_authority!(
    data::ACPowerFlowData, set::InnerControlSet, k::Int, dydu::Float64, ts::Int,
)
    y_lo, y_hi = _row_band(set, k, ts)
    @warn "engine: $(_control_device_name(data.controlled_devices, set, k)) \
        $(_no_authority_reason(data, set, k, dydu)); it does not regulate" ts dydu y =
        set.y[k, ts] y_lo y_hi maxlog =
        PF_MAX_LOG
    IS.@assert_op set.release_pending[ts] == true
    set.hold[_unit_rows(set, k), ts] .= ROW_NO_AUTHORITY
    # The flat start stage gives a FACTS device alone at its bus another hold value.
    if k > set.offsets.facts && iszero(set.row_group[k]) && _regulates_own_bus(set, k)
        set.u_fix[k, ts] = set.u0[k, ts]
    end
    return
end

# PSS/E moves a voltage tap in the direction that the side of its regulated bus gives, also where
# the network responds the other way. There the tap ends at a limit, so it does not regulate. A
# direction of 0 is not known, and the sign of the gain then applies.
function _against_tap_direction(
    data::ACPowerFlowData,
    set::InnerControlSet,
    k::Int,
    dydu::Float64,
)
    return k <= set.offsets.flow_taps &&
           data.controlled_devices.voltage_taps[k].tap_direction * dydu < 0.0
end

# `true` when the gain `dy/du` gives row `k` no authority over its regulated value.
function _lacks_authority(
    data::ACPowerFlowData, set::InnerControlSet, k::Int, dydu::Float64,
)::Bool
    return abs(dydu) < CONTROL_KAPPA_FLOOR || _against_tap_direction(data, set, k, dydu)
end

function _no_authority_reason(
    data::ACPowerFlowData,
    set::InnerControlSet,
    k::Int,
    dydu::Float64,
)::String
    if _against_tap_direction(data, set, k, dydu)
        return "regulates a voltage that responds against the tap direction, which the arc end \
                or `regulated_bus_orientation` gives"
    end
    return "has no authority over its regulated value"
end

"""Write the gain `κ` of every released row from the factor in `linSolveCache`. Return `true`
when `κ` was written. With `step_ok == false` the factor is unusable and `κ` stays unchanged: a
fixed `κ` has the wrong sign for a row with `∂y/∂u < 0`. Every row is still held when this runs,
so the factor is of `J` with identity control rows. `linSolveCache` has no type annotation:
the LM workspace passes `step_ok = false`."""
function _compute_control_kappa!(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    linSolveCache,
    step_ok::Bool,
    ts::Int,
)::Bool
    set = data.inner_control
    rows = _rows_without_gain(set, ts)
    m = length(rows)
    if iszero(m)
        return true
    end
    if !step_ok
        @debug "engine: no usable factor; rows stay held" ts
        return false
    end
    gains = zeros(m)
    _row_gains!(
        gains, residual, data, set, rows, linSolveCache,
        _half_solves(data, linSolveCache), ts,
    )
    for i in 1:m
        dydu = gains[i]
        # Reactive power raises the voltage of a stable network. All other rows are fixed here, and
        # that network can be past its stability limit, so a shunt or FACTS gain can be negative.
        # Never in a first attempt: a solve that converges with the signed gain stays.
        if set.absolute_gain[ts] && rows[i] > set.offsets.shunts
            dydu = abs(dydu)
        end
        if _lacks_authority(data, set, rows[i], dydu)
            _hold_without_authority!(data, set, rows[i], dydu, ts)
        else
            set.κ[rows[i], ts] = 1 / dydu
            set.has_gain[rows[i], ts] = true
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
function _fresh_control_kappa!(
    pf::AbstractACPowerFlow, data::ACPowerFlowData, ts::Int,
)::Bool
    if isempty(_rows_without_gain(data.inner_control, ts))
        return true
    end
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
function _save_factor_state!(data::ACPowerFlowData, stateVector, ts::Int)
    if _has_control_rows(data)
        set = data.inner_control
        if set.release_pending[ts] || set.kappa_refresh[ts] || set.gain_check[ts]
            copyto!(stateVector.x_factor, stateVector.x)
            set.f_min[ts] = min(set.f_min[ts], norm(stateVector.r, Inf))
        end
    end
    return
end

# The factor is of J(x_factor); the residual state must be at the same point. `x` is restored
# afterwards. `stateVector` has no type annotation: LM passes its workspace with `step_ok = false`.
function _kappa_at_factor!(
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData, linSolveCache, stateVector, x::Vector{Float64}, step_ok::Bool,
    ts::Int,
)::Bool
    set = data.inner_control
    if step_ok
        _read_control_tail!(set, stateVector.x_factor, ts)
        residual(data, stateVector.x_factor, ts)
    end
    done = _compute_control_kappa!(residual, data, linSolveCache, step_ok, ts)
    if step_ok
        residual(data, x, ts)
    end
    return done
end

# Release the rows when this step has a usable factor and its residual stays within
# `CONTROL_RELEASE_GROWTH` of the lowest residual of the solve. A held start can be far from a
# solution: the gain `κ` of the far state has the wrong sign.
function _try_release_rows!(
    data::ACPowerFlowData,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    linSolveCache, stateVector, x::Vector{Float64}, ts::Int,
)::Bool
    set = data.inner_control
    f = norm(residual.Rv, Inf)
    step_ok =
        _has_usable_factor(stateVector, linSolveCache) &&
        f <= CONTROL_RELEASE_GROWTH * set.f_min[ts]
    released = _kappa_at_factor!(
        residual, data, linSolveCache, stateVector, x, step_ok, ts)
    if isfinite(f)
        set.f_min[ts] = min(set.f_min[ts], f)
    end
    if released
        set.holds_voltage[:, ts] .= false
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
function _try_hold_for_kappa_refresh!(
    data::ACPowerFlowData,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    linSolveCache, stateVector, x::Vector{Float64}, ts::Int,
)::Bool
    set = data.inner_control
    if !(norm(residual.Rv, Inf) < CONTROL_KAPPA_REFRESH_NORM) ||
       !_has_usable_factor(stateVector, linSolveCache)
        return false
    end
    _read_control_tail!(set, x, ts)
    for k in eachindex(set.rows)
        if set.hold[k, ts] == ROW_NO_AUTHORITY
            set.hold[k, ts] = _structural_hold(data, set, k, ts)
        end
        if !_is_held(set, k, ts) && !set.pinned[k, ts]
            set.u_fix[k, ts] = set.u[k, ts]
        end
    end
    _fix_groups_at_state!(set, ts)
    set.has_gain[:, ts] .= false
    set.release_pending[ts] = true
    set.kappa_refresh[ts] = false
    return true
end

# A later Q-limit round keeps `κ`, but a bus that went from PV to PQ makes the gains near it larger.
# Then `u + κ (y_lo - y)` passes a rail that the device does not need, and the row jumps between its
# rails. The factor of the first step has the new bus types and gives the present gains. That step did
# not use `κ`, because `y` was still at its solved value (a correction solve of the discrete tier can
# move `y` before). A gain that is smaller than before, or that has the other sign, is no reason for a
# jump: `κ` stays, and `_settle_gain_signs!` checks the sign.
function _shorten_kept_gains!(
    data::ACPowerFlowData,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    linSolveCache, stateVector, x::Vector{Float64}, ts::Int,
)::Bool
    set = data.inner_control
    set.gain_check[ts] = false
    rows = _kappa_rows(set, ts)
    if isempty(rows) || !_has_usable_factor(stateVector, linSolveCache)
        return false
    end
    gains = zeros(length(rows))
    _read_control_tail!(set, stateVector.x_factor, ts)
    residual(data, stateVector.x_factor, ts)
    _row_gains!(
        gains, residual, data, set, rows, linSolveCache,
        _half_solves(data, linSolveCache), ts,
    )
    changed = false
    for (k, dydu) in zip(rows, gains)
        if isfinite(dydu) && set.κ[k, ts] * dydu > CONTROL_KAPPA_MAX_RATIO
            set.κ[_unit_rows(set, k), ts] .= 1 / dydu
            changed = true
        end
    end
    residual(data, x, ts)
    return changed
end

"""The Newton loops call this after each accepted step. Return `true` when rows were
released, held for a new `κ` or latched, or when a `κ` changed: the residual at `x` is then stale. `stateVector`
has no type annotation because LM passes its workspace."""
function _update_control_rows!(
    data::ACPowerFlowData,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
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
    elseif set.gain_check[ts]
        changed = _shorten_kept_gains!(data, residual, linSolveCache, stateVector, x, ts)
    elseif set.kappa_refresh[ts]
        changed =
            _try_hold_for_kappa_refresh!(data, residual, linSolveCache, stateVector, x, ts)
    end
    if !set.release_pending[ts]
        changed |= _update_latches!(set, ts)
    end
    _read_control_tail!(set, x, ts)
    return changed
end

_snap_held_shunt!(::ContinuousControl, d::AbstractControlledDevice) = nothing
function _snap_held_shunt!(::DiscreteControl, d::AbstractControlledDevice)
    d.continuous || snap_to_discrete(d, d.current)
    return
end

"""Store the solved actuators in the device scratch. `save_device_state!` then copies them to the
per-time-step store that the results read."""
function _write_device_actuators!(
    cd::ControlledDeviceSet,
    mode::DeviceControlMode,
    data::ACPowerFlowData,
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
            d.current = u / max(vt, FACTS_VM_FLOOR)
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
    data::ACPowerFlowData,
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
function _pin_band!(set::InnerControlSet, data::ACPowerFlowData, k::Int, ts::Int)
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
_carried_hold(::ContinuousControl, d::AbstractControlledDevice, u::Float64, u0::Float64) = u
function _carried_hold(
    ::DiscreteControl,
    d::AbstractControlledDevice,
    u::Float64,
    u0::Float64,
)::Float64
    if _is_continuous(d)
        return u
    elseif abs(u - u0) < _param_tol(d)
        return u0
    end
    return snap_to_discrete(d, u)
end

"""Run one counted Newton solve. When it ends with the rows still held, no accepted step had a
usable factor (always so for LM): compute `κ` at the solved state, release the rows and solve
again. Return `false` when a solve fails. A solve that ends at a negative magnitude returns `true`
with the rows still held. That is no result: `_inner_solve!` mirrors the voltage and solves again,
and it rejects a second negative one."""
function _newton_with_release!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    set = data.inner_control
    _count!(data, INNER_SOLVES, ts)
    ok = _newton_power_flow(pf, data, ts; kwargs...)
    # A negative voltage gives wrong gains and is no start point: `_inner_solve!` then starts the
    # whole solve again from the positive form.
    if ok && set.release_pending[ts] && !_has_negative_voltage(data, ts)
        set.holds_voltage[:, ts] .= false
        _fresh_control_kappa!(pf, data, ts) || return false
        set.release_pending[ts] = false
        _update_latches!(set, ts)
        @debug "engine: rows not released; rerun with released rows" ts
        _count!(data, INNER_SOLVES, ts)
        ok = _newton_power_flow(pf, data, ts; _without_x0(kwargs)...)
    end
    return ok
end

"""Start state of the rows of one solve: held at `u0`, or at the carried value of a Q-limit
round. The mode dispatch happens once, outside the row loop."""
function _hold_rows_at_start!(
    mode::DeviceControlMode, set::InnerControlSet, data::ACPowerFlowData,
    cd::ControlledDeviceSet, ts::Int, carry::Bool,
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

# The rows start held, so the control tail of a start holds the hold values. Other values, such
# as those of a solution, give a first step that releases the rows at a wrong gain.
_hold_x0_controls(::InnerControlSet, ::Nothing, ::Int, kwargs) = kwargs
function _hold_x0_controls(set::InnerControlSet, x0::Vector{Float64}, ts::Int, kwargs)
    # The solver setup reports a wrong length.
    length(x0) < set.tail_offset + maximum(set.tail_slot; init = 0) && return kwargs
    held = copy(x0)
    _fill_control_tail!(held, set, ts)
    return merge(NamedTuple(kwargs), (; x0 = held))
end

# `true` when the lines from bus `ix` to buses that hold their own voltage are so strong that no output
# of a device moves its voltage. The imaginary part of their joint impedance is the gain of the device
# while these buses stay, and the limit is that of a row without authority.
function _neighbors_set_voltage(data::ACPowerFlowData, ix::Int, ts::Int)::Bool
    Y = data.power_network_matrix.data
    y = 0.0im
    for p in SparseArrays.nzrange(Y, ix)
        j = SparseArrays.rowvals(Y)[p]
        if j != ix && data.bus_type[j, ts] != PSY.ACBusTypes.PQ
            y -= Y[ix, j]
        end
    end
    return !iszero(y) && imag(inv(y)) < CONTROL_KAPPA_FLOOR
end

# Without a stored output, a FACTS device starts at the output that holds its bus: at the stored
# voltage when it is in the band, else at the middle of the band. An output of zero is no
# neutral start: a network that needs the device collapses in the first steps. A device that cannot
# move its voltage stays at its data setting, as a row without authority does. A group of FACTS
# devices starts in the same way, through its `ξ`. Shunt rows come before FACTS rows, so a unit
# with a FACTS first row holds only FACTS devices.
function _start_facts_at_band!(
    set::InnerControlSet, data::ACPowerFlowData, cd::ControlledDeviceSet, ts::Int,
    may_start::BitVector,
)
    starting = Int[
        k for k in (set.offsets.facts + 1):length(set.rows) if
        may_start[k] && k == first(_unit_rows(set, k)) && _starts_at_band(set, data, k, ts)
    ]
    for k in starting, m in _free_unit_rows(set, k, ts)
        row = set.rows[m]
        vm = data.bus_magnitude[row.terminal_ix, ts]
        if _regulates_own_bus(set, m) && !(row.y_lo <= vm <= row.y_hi) &&
           !_saturates_at_start(set, data, m, vm, ts)
            data.bus_magnitude[row.terminal_ix, ts] = (row.y_lo + row.y_hi) / 2
        end
    end
    for k in starting
        free = _free_unit_rows(set, k, ts)
        g = set.row_group[k]
        if iszero(g)
            d = cd.facts[k - set.offsets.facts]
            set.u_fix[k, ts] = _balancing_facts_output(data, d, k, ts)
            set.u[k, ts] = set.u_fix[k, ts]
        else
            share = sum(
                _balancing_facts_share(data, cd.facts[m - set.offsets.facts], m, ts)
                for m in free
            )
            set.ξ_fix[g, ts] = 0.5 + share / (2 * length(free))
            set.ξ[g, ts] = set.ξ_fix[g, ts]
        end
        set.v_hold[k, ts] = data.bus_magnitude[set.rows[k].terminal_ix, ts]
        set.holds_voltage[k, ts] =
            k in free && all(m -> _regulates_own_bus(set, m), free) &&
            !_is_at_facts_rail(data, set, k, ts)
    end
    return
end

# The unit of row `k` has free members, and each of them can move the voltage of its bus.
# `true` when the present voltage `vm` agrees with FACTS row `k` at the rail on its side of the band,
# as in a stored solution. The device is too small for the band.
function _saturates_at_start(
    set::InnerControlSet, data::ACPowerFlowData, k::Int, vm::Float64, ts::Int,
)::Bool
    u = _balancing_facts_output(
        data, data.controlled_devices.facts[k - set.offsets.facts], k, ts)
    u_lo, u_hi = _row_rails(data, k, ts)
    margin = FACTS_RAIL_MARGIN * (u_hi - u_lo)
    if vm < set.rows[k].y_lo
        return u >= u_hi - margin
    end
    return u <= u_lo + margin
end

function _starts_at_band(
    set::InnerControlSet, data::ACPowerFlowData, k::Int, ts::Int,
)::Bool
    free = _free_unit_rows(set, k, ts)
    return !isempty(free) && all(free) do m
        ix = set.rows[m].terminal_ix
        return !set.pinned[m, ts] && _has_vm_state(data, ix, ts) &&
               !_neighbors_set_voltage(data, ix, ts)
    end
end

"""Solve one time step with the inner control engine. The rows start held at `u0`, or at the
values of the last round in a later Q-limit round. The Newton hook releases them once a usable
factor gives `κ`."""
function _solve_with_inner_control!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    set = data.inner_control
    cd = data.controlled_devices
    _refresh_u0!(set, cd, ts)
    carry = !iszero(data.q_limit_rounds[ts]) || set.resume[ts]
    set.resume[ts] = false
    set.holds_voltage[:, ts] .= false
    if !carry
        _reset_waiting!(set, ts)
        set.latched[:, ts] .= false
    end
    # A later round keeps the outputs of the last one. But a device that the generator of its bus held
    # then has no output yet: it starts now, when a reactive limit frees the voltage of the bus.
    may_start = trues(length(set.rows))
    if carry
        may_start .= view(set.hold, :, ts) .== ROW_HELD
    end
    _hold_rows_at_start!(get_device_control(pf), set, data, cd, ts, carry)
    for g in eachindex(set.groups)
        ξ = set.ξ[g, ts]
        _refresh_group_pin!(set, g, ts)
        # A later round starts a group where the last one left it, like the other rows.
        if carry && !set.group_pinned[g, ts]
            set.ξ_fix[g, ts] = ξ
        end
        set.ξ[g, ts] = set.ξ_fix[g, ts]
    end
    # After the group loop, which puts each group at its data setting.
    if isnothing(get(kwargs, :x0, nothing))
        _start_facts_at_band!(set, data, cd, ts, may_start)
    end
    # A later round keeps the gains. But its bus types changed the gains near some buses, so when one
    # row has no gain, all rows get new ones.
    set.release_pending[ts] = !carry || !isempty(_rows_without_gain(set, ts))
    if set.release_pending[ts]
        set.has_gain[:, ts] .= false
    end
    set.kappa_refresh[ts] = false
    set.gain_check[ts] = !set.release_pending[ts]
    set.f_min[ts] = Inf
    set.ε[ts] = 0.0
    pre = _snapshot_state(data, ts)
    # The κ refresh rewrites `u_fix` in the Newton loop. The continuation starts from the
    # rewritten holds. A failed solve restores `hold_start`.
    hold_start = set.u_fix[:, ts]
    held_kwargs = _hold_x0_controls(set, get(kwargs, :x0, nothing), ts, kwargs)
    ok = _solve_shared_buses!(pf, data, ts, pre; held_kwargs...)
    if !ok
        # A κ refresh in the continuation rewrote `u_fix` with mid-iterate values.
        set.u_fix[:, ts] .= hold_start
        set.u[:, ts] .= hold_start
    end
    _write_device_actuators!(cd, get_device_control(pf), data, ts)
    return ok
end

"""Run one Newton solve: through the engine when it is active and has rows, else plain.
A polar solve can end at a voltage `V < 0` at `θ`, which is the phasor `|V|` at `θ − π`. Then solve
once more from that form. The Q-limit checks, the factors and the outputs read `|V|`."""
function _inner_solve!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    ok = _solve_engine_or_plain!(pf, data, ts; kwargs...)
    if ok && _mirror_negative_voltages!(data, ts)
        @debug "Time step $ts ended with a negative voltage magnitude"
        # A second negative root fails here. The next Q-limit round cannot start from it.
        return _solve_engine_or_plain!(pf, data, ts; _without_x0(kwargs)...) &&
               _voltages_above_floor(data, ts)
    end
    return ok
end

function _solve_engine_or_plain!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    if _engine_active(pf) && control_tail_length(data) > 0
        return _solve_with_inner_control!(pf, data, ts; kwargs...)
    end
    return _newton_power_flow(pf, data, ts; kwargs...)
end

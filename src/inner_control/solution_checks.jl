# Two checks of a converged engine solve. Each can start one more solve from the solved state.
# The first runs after each engine solve, the second once after the Q-limit loop.
#
# 1. Shared buses. Two free rows that regulate one bus to different bands can both be on the edge
#    branch of the kernel. Their Jacobian rows are then equal, and the matrix is singular. Buses that
#    a very small impedance joins give almost equal rows, so they count as one bus. So one
#    unit of the bus is free, and the other units wait at `u0`. A unit is a group or a row outside
#    a group. When the free unit reaches fixed rails, it is clamped there and the next unit is free.
#    A later unit whose band has no common value with that of the free unit cannot take the bus
#    while the free unit is in its band and can still move.
# 2. Gain signs. The gain `κ` comes from a state before the solution. When `∂y/∂u` changes its
#    sign after that, the row also accepts a wrong rail or the wrong band edge.

# A controlled branch can hold its two buses apart, so its transfer entries join no buses. Another
# branch between the same buses keeps its share of the entry.
function _remove_transfer!(Y::SparseMatrixCSC, devices::AbstractVector{<:ControlledBranch})
    nz = SparseArrays.nonzeros(Y)
    for d in devices
        _, y_ft, y_tf = _branch_terms(d, d.current)
        nz[d.nz_offsets[2]] -= y_ft
        nz[d.nz_offsets[3]] -= y_tf
    end
    return
end

function _uncontrolled_ybus(Y::SparseMatrixCSC, cd::ControlledDeviceSet)
    out = copy(Y)
    _remove_transfer!(out, cd.voltage_taps)
    _remove_transfer!(out, cd.flow_taps)
    _remove_transfer!(out, cd.phase_shifters)
    return out
end

"""Section of each bus: the lowest index of the buses that branches with `|y|` of at least
`CONTROL_SHARED_BUS_ADMITTANCE` join to it."""
function _bus_sections(Y::SparseMatrixCSC)::Vector{Int}
    parent = collect(1:size(Y, 1))
    rows, vals = SparseArrays.rowvals(Y), SparseArrays.nonzeros(Y)
    for c in axes(Y, 2), k in SparseArrays.nzrange(Y, c)
        if rows[k] < c && abs(vals[k]) >= CONTROL_SHARED_BUS_ADMITTANCE
            PNM.union_sets!(parent, rows[k], c)
        end
    end
    # The buses come in ascending order, so the first bus of a set is its lowest index.
    lowest = zeros(Int, length(parent))
    return map(eachindex(parent)) do b
        r = PNM.get_representative(parent, b)
        if iszero(lowest[r])
            lowest[r] = b
        end
        return lowest[r]
    end
end

# The rows of the unit of row `k`: the row, or its whole group.
function _unit_rows(set::InnerControlSet, k::Int)::Vector{Int}
    g = set.row_group[k]
    if iszero(g)
        return [k]
    end
    return set.groups[g].members
end

"""Units of the buses that more than one unit regulates, the narrowest band first. A FACTS device
has a zero-width band, so it leads. Units of equal width stay in row order. `bus_section[b]` is the
section of bus `b`: buses of one section count as one bus."""
function _find_shared_buses(
    set::InnerControlSet, bus_section::Vector{Int},
)::Vector{Vector{Vector{Int}}}
    by_bus = Dict{Int, Vector{Vector{Int}}}()
    for (k, row) in enumerate(set.rows)
        if iszero(row.regulated_ix) || set.conflict_held[k]
            continue
        end
        unit = _unit_rows(set, k)
        if k == first(unit)
            push!(get!(Vector{Vector{Int}}, by_bus, bus_section[row.regulated_ix]), unit)
        end
    end
    width(unit) = set.rows[first(unit)].y_hi - set.rows[first(unit)].y_lo
    return [
        sort(by_bus[b]; by = width) for
        b in sort!(collect(keys(by_bus))) if length(by_bus[b]) > 1
    ]
end

function _set_waiting!(set::InnerControlSet, unit::Vector{Int}, ts::Int)
    set.waiting[unit, ts] .= true
    set.u[unit, ts] .= view(set.u0, unit, ts)
    g = set.row_group[first(unit)]
    if !iszero(g)
        set.ξ[g, ts] = 0.5
    end
    return
end

function _reset_waiting!(set::InnerControlSet, ts::Int)
    # The first unit of each shared bus is free, and the other units wait at `u0`.
    set.waiting[:, ts] .= false
    for units in set.shared_buses, unit in Iterators.drop(units, 1)
        _set_waiting!(set, unit, ts)
    end
    return
end

# A waiting row at a rail that is not `u0`.
_is_clamped(set::InnerControlSet, k::Int, ts::Int) =
    set.waiting[k, ts] && abs(set.u[k, ts] - set.u0[k, ts]) > BOUNDS_TOLERANCE

_is_waiting(set::InnerControlSet, unit::Vector{Int}, ts::Int) = set.waiting[first(unit), ts]

# `true` when a row of the unit can move further: up for `dir > 0`, down for `dir < 0`. A row that
# another rule holds cannot move.
function _unit_can_move(
    set::InnerControlSet, data::ACPowerFlowData, unit::Vector{Int}, dir::Float64, ts::Int,
)::Bool
    Vm = view(data.bus_magnitude, :, ts)
    for k in unit
        row = set.rows[k]
        if _pv_bus_rule_holds(data, row, ts) || set.hold[k, ts] == ROW_NO_AUTHORITY ||
           set.pinned[k, ts]
            continue
        end
        d = _row_device(data.controlled_devices, set.offsets, k)
        u_lo, u_hi, _, _ = _effective_rails(d, row, _terminal_vm(d, row, Vm))
        if dir > 0.0 && set.u[k, ts] < u_hi - BOUNDS_TOLERANCE
            return true
        elseif dir < 0.0 && set.u[k, ts] > u_lo + BOUNDS_TOLERANCE
            return true
        end
    end
    return false
end

# The rail of a FACTS device with a reactive power limit moves with the terminal voltage, also when
# the current rating binds now. A clamp at the present rail could leave the device outside its limit
# after the next solve, so such a unit stays free at its rail.
_has_fixed_rails(::Union{ControlledSwitchedShunt, ControlledBranch}) = true
_has_fixed_rails(d::ControlledFACTS) = !isfinite(d.q_cap)
_has_fixed_rails(set::InnerControlSet, cd::ControlledDeviceSet, unit::Vector{Int}) =
    all(k -> _has_fixed_rails(_row_device(cd, set.offsets, k)), unit)

# `true` when a waiting unit is not at a solution of its row. A solution is `u0` with `y` in the
# band, or the rail that the unit moves to for this `y`. The direction needs the gain `κ`, so a
# unit that was never free in this solve must act when `y` is outside its band.
function _unit_must_act(
    set::InnerControlSet, data::ACPowerFlowData, unit::Vector{Int}, freed::Vector{Bool},
    ts::Int,
)::Bool
    y = data.bus_magnitude[set.rows[first(unit)].regulated_ix, ts]
    y_lo, y_hi = _row_band(set, first(unit), ts)
    κ = set.κ[first(unit), ts]
    if y < y_lo - BOUNDS_TOLERANCE
        return !freed[first(unit)] || _unit_can_move(set, data, unit, κ, ts)
    elseif y > y_hi + BOUNDS_TOLERANCE
        return !freed[first(unit)] || _unit_can_move(set, data, unit, -κ, ts)
    end
    at_edge = y < y_lo + BOUNDS_TOLERANCE || y > y_hi - BOUNDS_TOLERANCE
    return !at_edge &&
           any(k -> abs(set.u[k, ts] - set.u0[k, ts]) > BOUNDS_TOLERANCE, unit)
end

# `true` when `lead` keeps the bus from `unit`: it is free, holds `y` in its band and can move
# both ways, and no value is in both bands. A change of the free unit then only swaps the unit that
# is out of its band, without end.
function _keeps_bus(
    set::InnerControlSet, data::ACPowerFlowData, lead::Vector{Int}, unit::Vector{Int},
    ts::Int,
)::Bool
    if all(k -> _is_held(set, k, ts), lead)
        return false
    end
    y_lo, y_hi = _row_band(set, first(lead), ts)
    other_lo, other_hi = _row_band(set, first(unit), ts)
    y = data.bus_magnitude[set.rows[first(lead)].regulated_ix, ts]
    no_common_value =
        other_lo > y_hi + BOUNDS_TOLERANCE || other_hi < y_lo - BOUNDS_TOLERANCE
    in_band = y_lo - BOUNDS_TOLERANCE <= y <= y_hi + BOUNDS_TOLERANCE
    can_move() =
        _unit_can_move(set, data, lead, 1.0, ts) &&
        _unit_can_move(set, data, lead, -1.0, ts)
    return no_common_value && in_band && can_move()
end

# `true` when the waiting unit `units[j]` must act and no earlier unit keeps the bus.
function _takes_bus(
    set::InnerControlSet, data::ACPowerFlowData, units::Vector{Vector{Int}}, j::Int,
    freed::Vector{Bool}, ts::Int,
)::Bool
    unit = units[j]
    # A unit that a pin or the FACTS stage holds cannot use the bus.
    if !_is_waiting(set, unit, ts) ||
       all(k -> set.pinned[k, ts] || _stage_holds(set, k, ts), unit) ||
       !_unit_must_act(set, data, unit, freed, ts)
        return false
    end
    for lead in view(units, 1:(j - 1))
        if _keeps_bus(set, data, lead, unit, ts)
            names = [
                _control_device_name(data.controlled_devices, set, first(u)) for
                u in (lead, unit)
            ]
            @warn "engine: two devices regulate one bus to bands with no common value; the \
                first device keeps the bus" ts devices = names maxlog = PF_MAX_LOG
            return false
        end
    end
    return true
end

"""Select the free unit of each shared bus for the next solve. A waiting unit that must act
becomes the free unit. The present free unit is clamped when it is at fixed rails. Otherwise it
goes back to `u0`, because the band of the other unit is the tighter one on this side. Bands
without a common value can repeat the changes, so after `2n` changes for `n` units all units go
free and the kernel selects the solution. `moves[i]` counts the changes at bus `i`. `freed` marks the
rows that were free. Return `true` when a row changed."""
function _update_waiting!(
    set::InnerControlSet, data::ACPowerFlowData, moves::Vector{Int}, freed::Vector{Bool},
    ts::Int,
)::Bool
    changed = false
    for (i, units) in enumerate(set.shared_buses)
        for unit in units
            if !_is_waiting(set, unit, ts)
                freed[unit] .= true
            end
        end
        next = findfirst(
            j -> _takes_bus(set, data, units, j, freed, ts), eachindex(units))
        if isnothing(next)
            continue
        end
        changed = true
        moves[i] += 1
        if moves[i] > 2 * length(units)
            for unit in units
                set.waiting[unit, ts] .= false
            end
            continue
        end
        for unit in units
            if _is_waiting(set, unit, ts)
                continue
            elseif !_unit_can_move(set, data, unit, 1.0, ts) ||
                   !_unit_can_move(set, data, unit, -1.0, ts)
                set.waiting[unit, ts] .=
                    _has_fixed_rails(set, data.controlled_devices, unit)
            else
                _set_waiting!(set, unit, ts)
            end
        end
        set.waiting[units[next], ts] .= false
    end
    return changed
end

# Fix every row at its solved value. A row without a gain waits for the next release.
function _hold_at_solution!(set::InnerControlSet, data::ACPowerFlowData, ts::Int)
    for k in eachindex(set.rows)
        set.hold[k, ts] = _structural_hold(data, set, k, ts)
        if !set.pinned[k, ts]
            set.u_fix[k, ts] = set.u[k, ts]
        end
    end
    _fix_groups_at_state!(set, ts)
    set.release_pending[ts] = !isempty(_rows_without_gain(set, ts))
    if set.release_pending[ts]
        _hold_facts_voltages!(set, data, ts, true)
    end
    set.kappa_refresh[ts] = false
    set.f_min[ts] = Inf
    set.ε[ts] = 0.0
    return
end

# A row at `u0` with `y` in the band is a solution for each sign of `κ`.
function _needs_gain_sign(set::InnerControlSet, k::Int, ts::Int)::Bool
    y_lo, y_hi = _row_band(set, k, ts)
    y = set.y[k, ts]
    if y < y_lo - BOUNDS_TOLERANCE || y > y_hi + BOUNDS_TOLERANCE
        return true
    elseif y_hi - y_lo <= 2 * BOUNDS_TOLERANCE
        # Both band edges are one point, so each sign of `κ` gives the same solution.
        return false
    end
    return !_is_at_data_setting(set, k, ts)
end

# Residual and Jacobian at the solved state. A polar solve lends those of its Newton cache.
_state_residual_jacobian(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
    ::Nothing,
) =
    _sensitivity_residual_jacobian(pf, data, ts)

function _state_residual_jacobian(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
    entry::PolarNRCache,
)
    # The solved injections hold the slack shares. With the setpoints from before the solve, the
    # residual distributes the share of the REF bus again and writes the result to `data`.
    _refresh_residual_setpoints!(entry.residual, data, ts)
    entry.residual(data, _sensitivity_x0(entry.residual, data, ts), ts)
    entry.J(data, ts)
    return entry.residual, entry.J
end

"""Factor `Jv`, the Jacobian at the solved state. Its control rows differ from those of the
last Newton factor, so that factor does not apply. A polar KLU solve refactors its Newton
cache in place. Throw `SingularException` when the factor is singular."""
_state_factor!(Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE}, data::ACPowerFlowData, ts::Int) =
    _state_factor!(data.polar_nr_cache[], Jv, data, ts)

_state_factor!(
    ::Nothing,
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    data::ACPowerFlowData,
    ts::Int,
) =
    _local_state_factor!(Jv, data, ts)

function _state_factor!(
    entry::PolarNRCache,
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    data::ACPowerFlowData,
    ts::Int,
)
    # Only KLU tests its pivots, so another backend takes a local KLU factor.
    if entry.backend !== PNM.linear_solver_backend("KLU")
        return _local_state_factor!(Jv, data, ts)
    end
    c = entry.linSolveCache
    _start_sequence!(c, entry.order, view(data.bus_type, :, ts))
    _count!(data, NUMERIC_REFACTORS, ts)
    # The pivots of the order can put a zero on a held row. PNM then selects new ones.
    if _factor_or_singular!(c, Jv) == PNM.Pivoting.REPLACED
        _count!(data, NUMERIC_REFACTORS, ts)
        _count!(data, REPIVOTS, ts)
    end
    return c
end

function _local_state_factor!(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    data::ACPowerFlowData,
    ts::Int,
)
    # One block, for the half solves of the control gains.
    c = PNM.LinearSolverCache(PNM.linear_solver_backend("KLU"), Jv; single_block = true)
    _count!(data, SENSITIVITY_REFACTORS, ts)
    _factor_or_singular!(c, Jv)
    return c
end

# `factor!` reports a `NaN` or an `Inf` as an `ArgumentError`. The callers handle a singular
# factor.
function _factor_or_singular!(c::PNM.LinearSolverCache, Jv)
    try
        return PNM.factor!(c, Jv)
    catch e
        _is_failed_factor(e, Jv) || rethrow()
        throw(LinearAlgebra.SingularException(0))
    end
end

# The gains of `rows` at the solved state. A checked row outside a group is held. A checked group
# has its coordinator pinned: held members would have no slope `∂u/∂ξ`. Return `false` when the
# Jacobian is singular.
function _solution_gains!(
    gains::Vector{Float64}, pf::AbstractACPowerFlow, data::ACPowerFlowData,
    rows::Vector{Int},
    ts::Int,
)::Bool
    set = data.inner_control
    release_pending = set.release_pending[ts]
    hold = set.hold[:, ts]
    group_pinned = set.group_pinned[:, ts]
    dr = set.dr[:, :, ts]
    set.release_pending[ts] = false
    for k in rows
        g = set.row_group[k]
        if iszero(g)
            set.hold[k, ts] = ROW_HELD
        else
            set.group_pinned[g, ts] = true
        end
    end
    try
        residual, J = _state_residual_jacobian(pf, data, ts, data.polar_nr_cache[])
        cache = _state_factor!(J.Jv, data, ts)
        _row_gains!(
            gains, residual, data, set, rows, cache, _half_solves(data, cache), ts)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    finally
        set.release_pending[ts] = release_pending
        set.hold[:, ts] .= hold
        set.group_pinned[:, ts] .= group_pinned
        set.dr[:, :, ts] .= dr
    end
    return true
end

"""Rows whose gain `∂y/∂u` at the solved state has the opposite sign of `κ`. The gain holds only the
rows of the check: the other rows regulate as they do at the solution. A gain below
`CONTROL_KAPPA_FLOOR` has no usable sign. All rows that need a sign are returned when the Jacobian
is singular."""
function _rows_with_wrong_gain_sign(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
)::Vector{Int}
    set = data.inner_control
    rows = Int[k for k in _kappa_rows(set, ts) if _needs_gain_sign(set, k, ts)]
    append!(
        rows,
        (
            k for k in eachindex(set.rows) if
            iszero(set.row_group[k]) && _is_clamped(set, k, ts)
        ),
    )
    if isempty(rows)
        return rows
    end
    gains = zeros(length(rows))
    if !_solution_gains!(gains, pf, data, rows, ts)
        return rows
    end
    return Int[
        k for (i, k) in enumerate(rows) if
        abs(gains[i]) >= CONTROL_KAPPA_FLOOR && gains[i] * set.κ[k, ts] < 0.0
    ]
end

# The Jacobian of `S = V conj(Y V)` at the solution: `P` by the angles of the non-REF buses, `Q`
# by the magnitudes of the PQ buses. The terms of the devices and loads stay out: with the device
# susceptances, the sign does not separate low voltage solutions from sound ones.
function _network_jacobian(data::ACPowerFlowData, ts::Int)::SparseMatrixCSC{Float64, Int}
    Y = SparseMatrixCSC{ComplexF64, Int}(data.power_network_matrix.data)
    V = data.bus_magnitude[:, ts] .* cis.(data.bus_angles[:, ts])
    bus_type = view(data.bus_type, :, ts)
    θ = findall(!=(PSY.ACBusTypes.REF), bus_type)
    pq = findall(==(PSY.ACBusTypes.PQ), bus_type)
    current = Y * V
    diagonal(v) = SparseArrays.spdiagm(0 => v)
    V_unit = V ./ abs.(V)
    dS_dθ = im * diagonal(V) * conj(diagonal(current) - Y * diagonal(V))
    dS_dv =
        diagonal(V) * conj(Y * diagonal(V_unit)) +
        conj(diagonal(current)) * diagonal(V_unit)
    return [
        real(dS_dθ)[θ, θ] real(dS_dv)[θ, pq]
        imag(dS_dθ)[pq, θ] imag(dS_dv)[pq, pq]
    ]
end

"""`true` when the determinant of the network Jacobian at the solution is positive. One bus on the
low voltage side of its curve makes it negative. Limit: an even number of such buses keeps the
sign positive."""
function _has_normal_voltages(data::ACPowerFlowData, ts::Int)::Bool
    factor = LinearAlgebra.lu(_network_jacobian(data, ts); check = false)
    if !LinearAlgebra.issuccess(factor)
        return false
    end
    _, det_sign = LinearAlgebra.logabsdet(factor)
    return det_sign > 0
end

# `stop_at_fold` selects an early failure, so a failed Newton solve does not start the continuation.
function _newton_or_continuation!(
    pf::AbstractACPowerFlow, data::ACPowerFlowData, ts::Int, pre::ControlStateSnapshot;
    stop_at_fold::Bool = false, kwargs...,
)::Bool
    if _newton_with_release!(pf, data, ts; stop_at_fold = stop_at_fold, kwargs...)
        return true
    elseif stop_at_fold
        _reset_control_start!(data, ts, pre)
        return false
    end
    return _control_epsilon_continuation!(
        pf, data, ts, pre; kwargs...)
end

_without_x0(kwargs) = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:x0,)})

"""Solve, and solve again while a waiting unit of a shared bus must act. Return `false` when a
solve fails."""
function _solve_shared_buses!(
    pf::AbstractACPowerFlow, data::ACPowerFlowData, ts::Int, pre::ControlStateSnapshot;
    kwargs...,
)::Bool
    set = data.inner_control
    # A row that an earlier Q-limit round clamped has its gain already.
    freed = Bool[_is_clamped(set, k, ts) for k in eachindex(set.rows)]
    moves = zeros(Int, length(set.shared_buses))
    # Only the first solve starts from the caller's `x0`.
    chained = _without_x0(kwargs)
    ok = _newton_or_continuation!(pf, data, ts, pre; kwargs...)
    # A negative voltage gives wrong gains and is no start point: `_inner_solve!` then starts the
    # whole solve again from the positive form.
    while ok && !_has_negative_voltage(data, ts) &&
              _update_waiting!(set, data, moves, freed, ts)
        _hold_at_solution!(set, data, ts)
        ok = _newton_or_continuation!(pf, data, ts, pre; chained...)
    end
    return ok
end

function _is_at_data_setting(set::InnerControlSet, k::Int, ts::Int)::Bool
    g = set.row_group[k]
    if iszero(g)
        return abs(set.u[k, ts] - set.u0[k, ts]) <= BOUNDS_TOLERANCE
    end
    return abs(set.ξ[g, ts] - 0.5) <= BOUNDS_TOLERANCE
end

function _warn_wrong_sign_at_data_setting(data::ACPowerFlowData, rows::Vector{Int}, ts::Int)
    if isempty(rows)
        return
    end
    set = data.inner_control
    names = [_control_device_name(data.controlled_devices, set, k) for k in rows]
    @warn "engine: the gain of a device has the wrong sign at the solution; the device is at \
        its data setting and stays there" ts devices = names maxlog = PF_MAX_LOG
    return
end

"""Check the gain signs of the solution of the Q-limit loop. While one is wrong, run the loop
again from the solved settings, which computes `κ` there. A device whose sign is still wrong after
`CONTROL_GAIN_SIGN_RETRIES` loops has no consistent effect on its regulated value: it goes back to
its data setting and the loop runs again. A device that is at its data setting already needs no
more loops. Return `false` when a loop fails."""
function _settle_gain_signs!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    if !_engine_active(pf) || !_has_control_rows(data)
        return true
    end
    set = data.inner_control
    chained = _without_x0(kwargs)
    at_data = Int[]
    for retry in 0:(2 * CONTROL_GAIN_SIGN_RETRIES)
        wrong = _rows_with_wrong_gain_sign(pf, data, ts)
        if retry >= CONTROL_GAIN_SIGN_RETRIES
            at_data = filter(k -> _is_at_data_setting(set, k, ts), wrong)
            setdiff!(wrong, at_data)
        end
        if isempty(wrong)
            _warn_wrong_sign_at_data_setting(data, at_data, ts)
            return true
        end
        names = [_control_device_name(data.controlled_devices, set, k) for k in wrong]
        if retry >= CONTROL_GAIN_SIGN_RETRIES
            @warn "engine: the gain of a device changes its sign near the solution; the device \
                stays at its data setting" ts devices = names
            for k in wrong
                _set_waiting!(set, _unit_rows(set, k), ts)
            end
        else
            @debug "engine: wrong gain sign at the solution; solve again" ts devices = names
            if any(k -> set.waiting[k, ts], wrong)
                _reset_waiting!(set, ts)
            end
        end
        set.has_gain[wrong, ts] .= false
        set.resume[ts] = true
        if !_run_q_limit_rounds!(pf, data, ts; chained...)
            return false
        end
    end
    wrong = _rows_with_wrong_gain_sign(pf, data, ts)
    if all(k -> _is_at_data_setting(set, k, ts), wrong)
        _warn_wrong_sign_at_data_setting(data, wrong, ts)
        return true
    end
    @error "engine: the gain of a device still changes its sign; the control solution is not \
        valid:\n$(_control_table(data, ts))" ts
    return false
end

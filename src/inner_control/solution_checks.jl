# Two checks of a converged engine solve. Each can start one more solve from the solved state.
# The first runs after each engine solve, the second once after the Q-limit loop.
#
# 1. Shared buses. Two free rows that regulate one bus to different bands can both be on the edge
#    branch of the kernel. Their Jacobian rows are then equal, and the matrix is singular. So one
#    unit of the bus is free, and the other units wait at `u0`. A unit is a group or a row outside
#    a group. When the free unit reaches fixed rails, it is clamped there and the next unit is free.
# 2. Gain signs. The gain `κ` comes from a state before the solution. When `∂y/∂u` changes its
#    sign after that, the row also accepts a wrong rail or the wrong band edge.

"""Units of the buses that more than one unit regulates, the narrowest band first. A FACTS device
has a zero-width band, so it leads. Units of equal width stay in row order."""
function _find_shared_buses(set::InnerControlSet)::Vector{Vector{Vector{Int}}}
    by_bus = Dict{Int, Vector{Vector{Int}}}()
    for (k, row) in enumerate(set.rows)
        if iszero(row.regulated_ix) || set.conflict_held[k]
            continue
        end
        g = set.row_group[k]
        if iszero(g)
            push!(get!(Vector{Vector{Int}}, by_bus, row.regulated_ix), [k])
        elseif k == first(set.groups[g].members)
            push!(
                get!(Vector{Vector{Int}}, by_bus, row.regulated_ix), set.groups[g].members)
        end
    end
    width(unit) = set.rows[first(unit)].y_hi - set.rows[first(unit)].y_lo
    return [
        sort(by_bus[b]; by = width) for
        b in sort!(collect(keys(by_bus))) if length(by_bus[b]) > 1
    ]
end

"""`true` when a rule of the network holds row `k` at its hold value: the PV-bus rule, a device
conflict, or another free unit at the regulated bus."""
function _rule_holds_row(set::InnerControlSet, data, k::Int, ts::Int)::Bool
    return _hold_device_row(data, set.rows[k], ts) || set.conflict_held[k] ||
           set.waiting[k, ts]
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

function _start_waiting!(set::InnerControlSet, ts::Int)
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

# `true` when no row of the unit can move further: up for `dir > 0`, down for `dir < 0`. A row that
# another rule holds cannot move.
function _unit_at_rail(
    set::InnerControlSet, data, unit::Vector{Int}, dir::Float64, ts::Int,
)::Bool
    Vm = view(data.bus_magnitude, :, ts)
    for k in unit
        row = set.rows[k]
        if _hold_device_row(data, row, ts) || set.no_authority[k, ts] || set.pinned[k, ts]
            continue
        end
        d = _row_device(data.controlled_devices, set.offsets, k)
        u_lo, u_hi, _, _ = _effective_rails(d, row, _terminal_vm(d, row, Vm))
        if dir > 0.0 && set.u[k, ts] < u_hi - BOUNDS_TOLERANCE
            return false
        elseif dir < 0.0 && set.u[k, ts] > u_lo + BOUNDS_TOLERANCE
            return false
        end
    end
    return true
end

# The rail of a FACTS device moves with the terminal voltage. A clamp at the present rail could
# leave the device outside its limit after the next solve, so such a unit stays free at its rail.
function _has_fixed_rails(set::InnerControlSet, data, unit::Vector{Int}, ts::Int)::Bool
    Vm = view(data.bus_magnitude, :, ts)
    for k in unit
        d = _row_device(data.controlled_devices, set.offsets, k)
        row = set.rows[k]
        _, _, dlo, dhi = _effective_rails(d, row, _terminal_vm(d, row, Vm))
        if !iszero(dlo) || !iszero(dhi)
            return false
        end
    end
    return true
end

_unit_at_rail(set::InnerControlSet, data, unit::Vector{Int}, ts::Int) =
    _unit_at_rail(set, data, unit, 1.0, ts) || _unit_at_rail(set, data, unit, -1.0, ts)

# `true` when a waiting unit is not at a solution of its row. A solution is `u0` with `y` in the
# band, or the rail that the unit moves to for this `y`. The direction needs the gain `κ`, so a
# unit that was never free in this solve must act when `y` is outside its band.
function _unit_must_act(
    set::InnerControlSet, data, unit::Vector{Int}, freed::Vector{Bool}, y::Float64, ts::Int,
)::Bool
    y_lo, y_hi = _row_band(set, first(unit), ts)
    κ = set.κ[first(unit), ts]
    moved = maximum(k -> abs(set.u[k, ts] - set.u0[k, ts]), unit) > BOUNDS_TOLERANCE
    if y < y_lo - BOUNDS_TOLERANCE
        return !freed[first(unit)] || !_unit_at_rail(set, data, unit, κ, ts)
    elseif y > y_hi + BOUNDS_TOLERANCE
        return !freed[first(unit)] || !_unit_at_rail(set, data, unit, -κ, ts)
    end
    at_edge = y < y_lo + BOUNDS_TOLERANCE || y > y_hi - BOUNDS_TOLERANCE
    return moved && !at_edge
end

# Bookkeeping of one `_solve_shared_buses!` call: the changes at each shared bus, and the rows
# that were free.
struct SharedBusProgress
    moves::Vector{Int}
    freed::Vector{Bool}
end

"""Select the free unit of each shared bus for the next solve. A waiting unit that must act
becomes the free unit. The present free unit is clamped when it is at fixed rails. Otherwise it
goes back to `u0`, because the band of the other unit is the tighter one on this side. Bands
without a common value can repeat the changes, so after `2n` changes for `n` units all units go
free and the kernel selects the solution. Return `true` when a row changed."""
function _update_waiting!(
    set::InnerControlSet, data, progress::SharedBusProgress, ts::Int,
)::Bool
    changed = false
    for (i, units) in enumerate(set.shared_buses)
        y = data.bus_magnitude[set.rows[first(first(units))].regulated_ix, ts]
        for unit in units
            if !_is_waiting(set, unit, ts)
                progress.freed[unit] .= true
            end
        end
        next = findfirst(
            u ->
                _is_waiting(set, u, ts) && !any(k -> set.pinned[k, ts], u) &&
                    _unit_must_act(set, data, u, progress.freed, y, ts),
            units,
        )
        if isnothing(next)
            continue
        end
        changed = true
        progress.moves[i] += 1
        if progress.moves[i] > 2 * length(units)
            for unit in units
                set.waiting[unit, ts] .= false
            end
            continue
        end
        for unit in units
            if _is_waiting(set, unit, ts)
                continue
            elseif _unit_at_rail(set, data, unit, ts)
                set.waiting[unit, ts] .= _has_fixed_rails(set, data, unit, ts)
            else
                _set_waiting!(set, unit, ts)
            end
        end
        set.waiting[units[next], ts] .= false
    end
    return changed
end

# Hold every row at its solved value and wait for the next release, which computes `κ` again.
function _hold_at_solution!(set::InnerControlSet, data, ts::Int)
    for k in eachindex(set.rows)
        set.pv_held[k, ts] = _rule_holds_row(set, data, k, ts)
        set.no_authority[k, ts] = false
    end
    set.u_hold[:, ts] .= view(set.u, :, ts)
    set.held[:, ts] .= true
    set.ξ_hold[:, ts] .= view(set.ξ, :, ts)
    set.release_pending[ts] = true
    set.kappa_refresh[ts] = false
    set.f_prev[ts] = Inf
    set.ε[ts] = _initial_eps(set.kernel)
    return
end

# A row at `u0` with `y` in the band is a solution for each sign of `κ`.
function _needs_gain_sign(set::InnerControlSet, k::Int, ts::Int)::Bool
    y_lo, y_hi = _row_band(set, k, ts)
    y = set.y[k, ts]
    if y < y_lo - BOUNDS_TOLERANCE || y > y_hi + BOUNDS_TOLERANCE
        return true
    end
    g = set.row_group[k]
    if iszero(g)
        return abs(set.u[k, ts] - set.u0[k, ts]) > BOUNDS_TOLERANCE
    end
    return abs(set.ξ[g, ts] - 0.5) > BOUNDS_TOLERANCE
end

# Residual and Jacobian at the solved state. A polar solve lends those of its Newton cache.
function _state_residual_jacobian(pf::ACPolarPowerFlow, data, ts::Int)
    return _state_residual_jacobian(pf, data, ts, data.polar_nr_cache[])
end

function _state_residual_jacobian(pf, data, ts::Int)
    return _sensitivity_residual_jacobian(pf, data, ts)
end

function _state_residual_jacobian(pf, data, ts::Int, ::Nothing)
    return _sensitivity_residual_jacobian(pf, data, ts)
end

function _state_residual_jacobian(pf, data, ts::Int, entry::PolarNRCache)
    entry.residual(data, _sensitivity_x0(entry.residual, data, ts), ts)
    entry.J(data, ts)
    return entry.residual, entry.J
end

"""Factor of `Jv`, the Jacobian at the solved state with other control rows than the last Newton
factor. The Newton cache of a polar KLU solve refactors in place. Throw `SingularException` when
the factor is singular."""
function _state_factor!(::ACPowerFlowResidual, Jv, data, ts::Int)
    return _state_factor!(data.polar_nr_cache[], Jv, data, ts)
end

_state_factor!(residual, Jv, data, ts::Int) = _local_state_factor!(Jv, data, ts)

_state_factor!(::Union{Nothing, PolarNRCache}, Jv, data, ts::Int) =
    _local_state_factor!(Jv, data, ts)

function _state_factor!(entry::PolarNRCache{<:PNM.KLULinSolveCache}, Jv, data, ts::Int)
    c = entry.linSolveCache
    _resume_lean!(c)
    _align_lean_plan!(c, entry.lean, view(data.bus_type, :, ts))
    _count_numeric_refactor!(data, ts)
    try
        PNM.numeric_refactor!(c, Jv)
        PNM.is_factored(c) || throw(LinearAlgebra.SingularException(0))
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        # The pivot order of the last Newton factor can put a zero on a held row.
        _count_numeric_refactor!(data, ts)
        _count_repivot!(data, ts)
        _repivot!(c, Jv)
        PNM.is_factored(c) || throw(LinearAlgebra.SingularException(0))
    end
    return c
end

function _local_state_factor!(Jv, data, ts::Int)
    c = make_linear_solver_cache(resolve_linear_solver_backend("KLU"), Jv)
    symbolic_factor!(c, Jv)
    _count_sensitivity_refactor!(data, ts)
    numeric_refactor!(c, Jv)
    PNM.is_factored(c) || throw(LinearAlgebra.SingularException(0))
    return c
end

"""Rows whose gain `∂y/∂u` at the solved state has the opposite sign of `κ`. The gain is that of
`_compute_control_kappa!`: every row held. A gain below
`CONTROL_KAPPA_FLOOR` has no usable sign. All rows
that need a sign are returned when the Jacobian is singular."""
function _rows_with_wrong_gain_sign(pf, data, ts::Int)::Vector{Int}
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
    held = set.held[:, ts]
    dr = set.dr[:, :, ts]
    set.held[:, ts] .= true
    m = length(rows)
    X = Matrix{Float64}(undef, m, m)
    d = try
        residual, J = _state_residual_jacobian(pf, data, ts)
        cache = _state_factor!(residual, J.Jv, data, ts)
        _adjoint_rows!(
            X, residual, data, set, rows, cache, _selected_cache(data, cache), ts)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return rows
    finally
        set.held[:, ts] .= held
        set.dr[:, :, ts] .= dr
    end
    return Int[
        k for (i, k) in enumerate(rows) if
        abs(X[i, i] + d[i]) >= CONTROL_KAPPA_FLOOR &&
        (X[i, i] + d[i]) * set.κ[k, ts] < 0.0
    ]
end

function _newton_or_continuation!(pf, data, ts::Int, pre::ControlStateSnapshot; kwargs...)
    return _newton_with_release!(pf, data, ts; kwargs...) ||
           _control_epsilon_continuation!(pf, data, ts, pre; kwargs...)
end

"""Solve, and solve again while a waiting unit of a shared bus must act. Return `false` when a
solve fails."""
function _solve_shared_buses!(
    pf, data, ts::Int, pre::ControlStateSnapshot; kwargs...,
)::Bool
    set = data.inner_control
    # A row that an earlier Q-limit round clamped has its gain already.
    freed = Bool[_is_clamped(set, k, ts) for k in eachindex(set.rows)]
    progress = SharedBusProgress(zeros(Int, length(set.shared_buses)), freed)
    # Only the first solve starts from the caller's `x0`.
    chained = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:x0,)})
    ok = _newton_or_continuation!(pf, data, ts, pre; kwargs...)
    while ok && _update_waiting!(set, data, progress, ts)
        _hold_at_solution!(set, data, ts)
        ok = _newton_or_continuation!(pf, data, ts, pre; chained...)
    end
    return ok
end

"""Check the gain signs of the solution of the Q-limit loop. While one is wrong, run the loop
again from the solved settings, which computes `κ` there. Return `false` when a loop fails, or when
a sign is still wrong after `CONTROL_GAIN_SIGN_RETRIES` loops."""
function _settle_gain_signs!(pf, data, ts::Int; kwargs...)::Bool
    if !_engine_active(pf) || !_has_control_rows(data)
        return true
    end
    set = data.inner_control
    chained = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:x0,)})
    for retry in 0:CONTROL_GAIN_SIGN_RETRIES
        wrong = _rows_with_wrong_gain_sign(pf, data, ts)
        if isempty(wrong)
            return true
        end
        names = [_control_device_name(data.controlled_devices, set, k) for k in wrong]
        if retry == CONTROL_GAIN_SIGN_RETRIES
            @error "engine: the gain of a device changes its sign near the solution; the \
                control solution is not valid:\n$(_control_table(data, ts))" ts devices =
                names
            break
        end
        @debug "engine: wrong gain sign at the solution; solve again" ts devices = names
        if any(k -> set.waiting[k, ts], wrong)
            _start_waiting!(set, ts)
        end
        set.resume[ts] = true
        if !_run_q_limit_rounds!(pf, data, ts; chained...)
            break
        end
    end
    return false
end

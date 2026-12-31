# Levels of a device in sorted order. `_grid_levels` gives the levels of a shunt in chain
# order.
_grid(d::ControlledBranch) = sort(d.levels)
_grid(d::ControlledSwitchedShunt) = sort!(unique(_grid_levels(d)))

"""Rows of the discrete devices that are not held (`_is_held`). The tier chooses a level for
each."""
function _discrete_rows(set::InnerControlSet, data::ACPowerFlowData, ts::Int)::Vector{Int}
    rows = Int[]
    for k in eachindex(set.rows)
        d = _row_device(data.controlled_devices, set.offsets, k)
        if !_is_continuous(d) && !_is_held(set, k, ts)
            push!(rows, k)
        end
    end
    return rows
end

"""Pin row `row` at `level`: rails `u_lo = u_hi = level`, so `r = u - level`."""
function _pin_row!(set::InnerControlSet, row::Int, level::Float64, ts::Int)
    set.pinned[row, ts] = true
    set.u_fix[row, ts] = level
    return
end

"""Clear every pin of time step `ts`."""
function _clear_pins!(data::ACPowerFlowData, ts::Int)::Nothing
    if _has_control_rows(data)
        set = data.inner_control
        set.pinned[:, ts] .= false
        set.group_pinned[:, ts] .= false
        set.ξ_fix[:, ts] .= 0.5
    end
    return
end

# Rows of the discrete devices that are held (`_is_held`). A Q-limit round can free such a
# row, so the tier pins it at the held value.
function _discrete_held(set::InnerControlSet, data::ACPowerFlowData, ts::Int)::Vector{Int}
    held = Int[]
    for k in eachindex(set.rows)
        d = _row_device(data.controlled_devices, set.offsets, k)
        if !_is_continuous(d) && _is_held(set, k, ts)
            push!(held, k)
        end
    end
    return held
end

function _held_level(set::InnerControlSet, data::ACPowerFlowData, k::Int, ts::Int)::Float64
    return _carried_hold(
        DiscreteControl(),
        _row_device(data.controlled_devices, set.offsets, k),
        set.u[k, ts],
        set.u0[k, ts],
    )
end

# State that a failed tier or a failed pinned solve restores.
struct TierState
    snap::ControlStateSnapshot
    u::Vector{Float64}
    ξ::Vector{Float64}
    pinned::Vector{Bool}
    u_fix::Vector{Float64}
    group_pinned::Vector{Bool}
    ξ_fix::Vector{Float64}
    block_n::Vector{Vector{Int}}
    hold::Vector{ControlRowHold}
    band_pinned::Vector{Bool}
    band_pin::Vector{Float64}
    waiting::Vector{Bool}
end

function _save_tier(data::ACPowerFlowData, ts::Int)::TierState
    set = data.inner_control
    return TierState(
        _snapshot_state(data, ts),
        set.u[:, ts],
        set.ξ[:, ts],
        set.pinned[:, ts],
        set.u_fix[:, ts],
        set.group_pinned[:, ts],
        set.ξ_fix[:, ts],
        [copy(d.block_n) for d in data.controlled_devices.shunts],
        set.hold[:, ts],
        set.band_pinned[:, ts],
        set.band_pin[:, ts],
        set.waiting[:, ts],
    )
end

function _restore_pins!(set::InnerControlSet, st::TierState, ts::Int)
    # A pin overwrites `u_fix`, so a row pinned at the save or since then gets its saved value. The
    # κ refresh rewrites `u_fix` of the other rows, and that value stays.
    for k in eachindex(st.pinned)
        if st.pinned[k] || set.pinned[k, ts]
            set.u_fix[k, ts] = st.u_fix[k]
        end
    end
    set.pinned[:, ts] .= st.pinned
    set.group_pinned[:, ts] .= st.group_pinned
    set.ξ_fix[:, ts] .= st.ξ_fix
    set.hold[:, ts] .= st.hold
    set.band_pinned[:, ts] .= st.band_pinned
    set.band_pin[:, ts] .= st.band_pin
    set.waiting[:, ts] .= st.waiting
    return
end

function _restore_tier!(data::ACPowerFlowData, ts::Int, st::TierState)
    set = data.inner_control
    cd = data.controlled_devices
    _restore_state!(data, ts, st.snap)
    set.u[:, ts] .= st.u
    set.ξ[:, ts] .= st.ξ
    _restore_pins!(set, st, ts)
    _write_device_actuators!(cd, DiscreteControl(), data, ts)
    for (d, n) in zip(cd.shunts, st.block_n)
        d.block_n .= n
    end
    return
end

# Every pinned solve goes through the generator-limit path, like the engine solve: a pin moves
# generator Q, and a bus that flipped to PQ must be able to return to PV. The free rows start at
# the settings of the last solve.
function _tier_solve!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    data.inner_control.resume[ts] = true
    return _solve_with_q_limits!(pf, data, ts; _without_x0(kwargs)...)
end

# The tail slot of a grouped row holds `ξ`, not the level of the row. So its column of `G` solves
# for the derivative of the residual in the pin level. The residual is linear in that level.
function _level_column!(
    G::Matrix{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    set::InnerControlSet,
    rows::Vector{Int},
    j::Int,
    cache,
    d::Vector{Float64},
    ts::Int,
)::Nothing
    k = rows[j]
    level = set.u_fix[k, ts]
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    z = reshape(copy(residual.Rv), :, 1)
    set.u_fix[k, ts] = level + 1.0
    residual(data, x, ts)
    z .-= residual.Rv
    set.u_fix[k, ts] = level
    residual(data, x, ts)
    PNM.solve!(cache, z)
    _count!(data, SENSITIVITY_SOLVES, ts)
    for i in eachindex(rows)
        G[i, j] = _row_dydu(residual, data, set, rows[i], vec(z), ts)
        if i != j
            G[i, j] -= d[i]
        end
    end
    return
end

# Hold the coordinator of each group of `rows` at its solved value, so that `G` holds the gain of a
# discrete device alone, without the response of the continuous members.
function _freeze_groups!(set::InnerControlSet, rows::Vector{Int}, ts::Int)::Nothing
    for k in rows
        g = set.row_group[k]
        if !iszero(g)
            set.group_pinned[g, ts] = true
            set.ξ_fix[g, ts] = set.ξ[g, ts]
        end
    end
    return
end

"""Fill `G[i, j] = dy_i/du_j` for the rows of `G` from one factor of `Jv`. Return `false` when
the factor is singular."""
function _discrete_sensitivities!(
    G::Matrix{Float64},
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    Jv::SparseMatrixCSC{Float64},
    data::ACPowerFlowData,
    set::InnerControlSet,
    rows::Vector{Int},
    ts::Int,
)::Bool
    m = length(rows)
    X = Matrix{Float64}(undef, m, m)
    try
        c = _state_factor!(Jv, data, ts)
        d = _adjoint_rows!(
            X, residual, data, set, rows, c, _half_solves(data, c), ts; full = true)
        G .= transpose(X)
        for i in 1:m
            G[i, i] += d[i]
        end
        for (j, k) in enumerate(rows)
            if !iszero(set.row_group[k])
                _level_column!(G, residual, data, set, rows, j, c, d, ts)
            end
        end
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    return true
end

function _band_violation_at(y::Float64, y_lo::Float64, y_hi::Float64)::Float64
    return max(y_lo - y, y - y_hi, 0.0)
end

# Regulated value of row `k` at the final state for the actuator value `u`.
function _row_y(
    data::ACPowerFlowData,
    set::InnerControlSet,
    k::Int,
    u::Float64,
    ts::Int,
)::Float64
    d = _row_device(data.controlled_devices, set.offsets, k)
    return _measure(regulated_quantity(d), d, data, ts, u)
end

# Positions in `rows`, in the order that `_first_pin!` and `_failure_trials!` use: the gap
# to the nearest level, largest first, then the device name, then the row. The order never
# depends on the device vector.
function _tier_order(
    set::InnerControlSet,
    data::ACPowerFlowData,
    rows::Vector{Int},
    gap::Vector{Float64},
)
    cd = data.controlled_devices
    names = String[_row_device(cd, set.offsets, k).name for k in rows]
    return sortperm(collect(zip(-gap, names, rows)))
end

"""Pin each row at one of the two levels around its solved value. Take the devices in
`_tier_order`. Predict `y = y_now + Σ_j G[i, j]·(level_j − p_j)` for the levels chosen so
far. The level with the smaller band violation wins. For equal violations the nearer level
wins."""
function _first_pin!(
    set::InnerControlSet,
    G::Matrix{Float64},
    rows::Vector{Int},
    data::ACPowerFlowData,
    ts::Int,
)::Nothing
    cd = data.controlled_devices
    m = length(rows)
    p = Float64[set.u[k, ts] for k in rows]
    y = Float64[_row_y(data, set, k, p[i], ts) for (i, k) in enumerate(rows)]
    brackets = [
        _bracketing_levels(_row_device(cd, set.offsets, k), p[i])
        for (i, k) in enumerate(rows)
    ]
    gap = Float64[min(abs(p[i] - b[1]), abs(p[i] - b[2])) for (i, b) in enumerate(brackets)]
    chosen = copy(p)
    for i in _tier_order(set, data, rows, gap)
        lo, hi = brackets[i]
        if abs(p[i] - set.u0[rows[i], ts]) <
           _param_tol(_row_device(cd, set.offsets, rows[i]))
            # A device that barely moved keeps its data setting, also when it is off the grid.
            chosen[i] = set.u0[rows[i], ts]
            continue
        end
        y_lo, y_hi = _row_band(set, rows[i], ts)
        y_now = y[i]
        for j in 1:m
            y_now += G[i, j] * (chosen[j] - p[j])
        end
        v_lo = _band_violation_at(y_now + G[i, i] * (lo - p[i]), y_lo, y_hi)
        v_hi = _band_violation_at(y_now + G[i, i] * (hi - p[i]), y_lo, y_hi)
        level = hi
        if v_lo < v_hi || (v_lo == v_hi && abs(lo - p[i]) <= abs(hi - p[i]))
            level = lo
        end
        chosen[i] = level
    end
    for (i, k) in enumerate(rows)
        _pin_row!(set, k, chosen[i], ts)
    end
    return
end

function _other_level(d::AbstractControlledDevice, p::Float64, level::Float64)::Float64
    lo, hi = _bracketing_levels(d, p)
    if level == lo
        return hi
    end
    return lo
end

function _log_tier_failure(
    data::ACPowerFlowData,
    rows::Vector{Int},
    p::Vector{Float64},
    reason::String,
    ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    # With no free row, the tier only snaps the held rows: name these.
    if isempty(rows)
        rows = _discrete_held(set, data, ts)
        p = Float64[set.u[k, ts] for k in rows]
    end
    names = join(
        sort!(
            String[
                "$(_row_device(cd, set.offsets, k).name)=$(p[i])" for
                (i, k) in enumerate(rows)
            ],
        ),
        ", ",
    )
    @error "discrete control: $reason; time step not converged; devices (continuous \
        value): $names (time step $ts)"
    return
end

# Trial `j` moves the first `j` devices of the sorted order to their other bracket level. Keep
# the first trial that converges. Each trial starts from `start`, the state before the first tier
# solve. Return `false` with the pre-tier state `pre` restored when none does.
function _failure_trials!(
    pf::AbstractACPowerFlow, data::ACPowerFlowData, rows::Vector{Int}, p::Vector{Float64},
    first_levels::Vector{Float64}, start::TierState, pre::TierState, ts::Int; kwargs...,
)::Bool
    set = data.inner_control
    cd = data.controlled_devices
    gap = abs.(p .- first_levels)
    order = filter(_tier_order(set, data, rows, gap)) do i
        d = _row_device(cd, set.offsets, rows[i])
        return _other_level(d, p[i], first_levels[i]) != first_levels[i]
    end
    for j in 1:min(length(order), CONTROL_SNAP_MAX_TRIALS)
        _restore_tier!(data, ts, start)
        for (i, k) in enumerate(rows)
            level = first_levels[i]
            if i in view(order, 1:j)
                level = _other_level(_row_device(cd, set.offsets, k), p[i], level)
            end
            _pin_row!(set, k, level, ts)
        end
        if _tier_solve!(pf, data, ts; kwargs...)
            return true
        end
    end
    _restore_tier!(data, ts, pre)
    _log_tier_failure(data, rows, p, "no on-grid level set converges", ts)
    return false
end

# Violation of row `k` at the final state for its own pin level, against the full band.
function _pin_violation(
    data::ACPowerFlowData,
    set::InnerControlSet,
    k::Int,
    ts::Int,
)::Float64
    y = _row_y(data, set, k, set.u_fix[k, ts], ts)
    return _band_violation_at(y, set.rows[k].y_lo, set.rows[k].y_hi)
end

function _record_visits!(
    set::InnerControlSet,
    rows::Vector{Int},
    visited::Vector,
    data::ACPowerFlowData,
    ts::Int,
)
    for (i, k) in enumerate(rows)
        visited[i][set.u_fix[k, ts]] = _pin_violation(data, set, k, ts)
    end
    return
end

# The level that `cur` moves to: one level at a time toward the band, at most
# `DISCRETE_TIER_MAX_MOVES` levels. `gain` is `∂y/∂u` at the pinned state, where the continuous
# rows act. It stops at the first level whose predicted `y` is in band. It returns `cur` for a row
# in band. The band is that of the device, also at a bus whose generator is at a Q limit: the
# generator setpoint selects the first pin, but it never moves a device out of its own band.
function _corrected_level(
    set::InnerControlSet, d::AbstractControlledDevice, k::Int, data::ACPowerFlowData,
    gain::Float64, ts::Int,
)::Float64
    cur = set.u_fix[k, ts]
    y = _row_y(data, set, k, cur, ts)
    row = set.rows[k]
    viol = _band_violation_at(y, row.y_lo, row.y_hi)
    if viol <= DISCRETE_TIER_BAND_TOL
        return cur
    end
    edge = row.y_lo
    if y > row.y_hi
        edge = row.y_hi
    end
    step = Int(sign(gain * (edge - y)))
    if iszero(step)
        return cur
    end
    grid = _grid(d)
    tol = _param_tol(d)
    i = searchsortedfirst(grid, cur + tol)
    if step < 0
        i = searchsortedlast(grid, cur - tol)
    end
    level = cur
    for _ in 1:DISCRETE_TIER_MAX_MOVES
        if !(1 <= i <= length(grid))
            break
        end
        v = _band_violation_at(y + gain * (grid[i] - cur), row.y_lo, row.y_hi)
        if v >= viol
            break
        end
        level = grid[i]
        viol = v
        if v <= DISCRETE_TIER_BAND_TOL
            break
        end
        i += step
    end
    return level
end

"""Move each pinned device that is out of band toward the band, up to
`DISCRETE_TIER_MAX_MOVES` levels per pass and `DISCRETE_TIER_MAX_PASSES` passes. A device whose
move target was visited stays. `gains[i]` is `∂y/∂u` of `rows[i]` at the pinned state. A failed pass restores the last converged pins and state and
returns `false`."""
function _correct_pins!(
    pf::AbstractACPowerFlow, set::InnerControlSet, rows::Vector{Int},
    gains::Vector{Float64}, visited::Vector, data::ACPowerFlowData,
    ts::Int; kwargs...,
)::Bool
    cd = data.controlled_devices
    good = _save_tier(data, ts)
    frozen = zeros(Bool, length(rows))
    for _ in 1:DISCRETE_TIER_MAX_PASSES
        _record_visits!(set, rows, visited, data, ts)
        moved = false
        for (i, k) in enumerate(rows)
            # When the bus returned to PV, a step has no effect. A row that waits for another device
            # of its bus still takes steps: that device can be at its limit.
            if frozen[i] || _pv_bus_rule_holds(data, set.rows[k], ts)
                continue
            end
            level = _corrected_level(
                set, _row_device(cd, set.offsets, k), k, data, gains[i], ts)
            if level == set.u_fix[k, ts]
                continue
            elseif haskey(visited[i], level)
                frozen[i] = true
            else
                _pin_row!(set, k, level, ts)
                moved = true
            end
        end
        if !moved
            break
        end
        if !_tier_solve!(pf, data, ts; kwargs...)
            _restore_tier!(data, ts, good)
            return false
        end
        good = _save_tier(data, ts)
    end
    _record_visits!(set, rows, visited, data, ts)
    return true
end

"""Pin each device that visited two or more levels at the visited level with the smallest
violation. A tie keeps the current level."""
function _settle_brackets!(
    set::InnerControlSet, rows::Vector{Int}, visited::Vector, data::ACPowerFlowData, ts::Int,
)::Nothing
    for (i, k) in enumerate(rows)
        if length(visited[i]) < 2
            continue
        end
        best = set.u_fix[k, ts]
        best_v = visited[i][best]
        for (level, v) in sort!(collect(visited[i]))
            if v < best_v
                best = level
                best_v = v
            end
        end
        _pin_row!(set, k, best, ts)
    end
    return
end

"""Settle the brackets and solve. Keep the settled pins only when the solve converges and the
band violation of the rows is not larger than before. Otherwise restore the saved
state."""
function _settle_tier!(
    pf::AbstractACPowerFlow, set::InnerControlSet, rows::Vector{Int}, visited::Vector,
    data::ACPowerFlowData, ts::Int; kwargs...,
)::Nothing
    any(v -> length(v) >= 2, visited) || return
    good = _save_tier(data, ts)
    good_score = sum(k -> _pin_violation(data, set, k, ts), rows; init = 0.0)
    before = Float64[set.u_fix[k, ts] for k in rows]
    _settle_brackets!(set, rows, visited, data, ts)
    if before == Float64[set.u_fix[k, ts] for k in rows]
        return
    end
    if !_tier_solve!(pf, data, ts; kwargs...) ||
       sum(k -> _pin_violation(data, set, k, ts), rows; init = 0.0) > good_score
        _restore_tier!(data, ts, good)
    end
    return
end

function _warn_unreached_bands(data::ACPowerFlowData, rows::Vector{Int}, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    names = String[]
    for k in rows
        if _pin_violation(data, set, k, ts) > DISCRETE_TIER_BAND_TOL
            push!(names, _row_device(cd, set.offsets, k).name)
        end
    end
    if !isempty(names)
        @warn "discrete control: cannot reach band: $(join(sort!(names), ", ")) (time step $ts)"
    end
    return
end

"""Snap the discrete devices onto their grid after a converged engine solve. Pin each device at
a level around its solved value, solve, then move the devices that stay out of band. Continuous
rows stay free. Return `false` with the state from before the tier when no on-grid level set
converges."""
function _discrete_tier!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    set = data.inner_control
    rows = _discrete_rows(set, data, ts)
    held = _discrete_held(set, data, ts)
    if isempty(rows) && all(k -> _held_level(set, data, k, ts) == set.u[k, ts], held)
        return true
    end
    pre = _save_tier(data, ts)
    p = Float64[set.u[k, ts] for k in rows]
    for (i, k) in enumerate(rows)
        _pin_row!(set, k, p[i], ts)
    end
    for k in held
        _pin_row!(set, k, _held_level(set, data, k, ts), ts)
    end
    gains = zeros(length(rows))
    if !isempty(rows)
        _freeze_groups!(set, rows, ts)
        residual, J = _sensitivity_residual_jacobian(pf, data, ts)
        G = Matrix{Float64}(undef, length(rows), length(rows))
        if !_discrete_sensitivities!(G, residual, J.Jv, data, set, rows, ts)
            _restore_tier!(data, ts, pre)
            _log_tier_failure(data, rows, p, "singular Jacobian at the pinned state", ts)
            return false
        end
        foreach(g -> _refresh_group_pin!(set, g, ts), eachindex(set.groups))
        gains .= view(G, LinearAlgebra.diagind(G))
        _first_pin!(set, G, rows, data, ts)
    end
    first_levels = Float64[set.u_fix[k, ts] for k in rows]
    start = _save_tier(data, ts)
    if !_tier_solve!(pf, data, ts; kwargs...) &&
       !_failure_trials!(pf, data, rows, p, first_levels, start, pre, ts; kwargs...)
        return false
    end
    visited = [Dict{Float64, Float64}() for _ in rows]
    _correct_pins!(pf, set, rows, gains, visited, data, ts; kwargs...) ||
        @debug "discrete tier: a correction pass failed; kept the last converged pins" ts
    _settle_tier!(pf, set, rows, visited, data, ts; kwargs...)
    # A later solve can free a row that the PV rule held. The rule can also hold a row of `rows`.
    freed = filter(k -> !_is_held(set, k, ts), held)
    unheld = filter(k -> !_pv_bus_rule_holds(data, set.rows[k], ts), rows)
    _warn_unreached_bands(data, vcat(unheld, freed), ts)
    return true
end

# `DiscreteControl` runs the tier after the engine solve; the other modes return the solve.
function _discrete_stage!(
    ::DeviceControlMode,
    ok::Bool,
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    return ok
end

function _discrete_stage!(
    ::DiscreteControl,
    ok::Bool,
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int;
    kwargs...,
)::Bool
    if !ok || !_has_control_rows(data)
        return ok
    end
    return _discrete_tier!(pf, data, ts; kwargs...)
end

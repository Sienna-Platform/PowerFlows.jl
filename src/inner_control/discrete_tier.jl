_grid(d::ControlledBranch) = sort(d.levels)
_grid(d::ControlledSwitchedShunt) = sort!(unique(_grid_levels(d)))

"""Rows of `G`: the discrete devices outside a group that the PV-bus rule does not hold."""
function _discrete_rows(set::InnerControlSet, data, ts::Int)::Vector{Int}
    rows = Int[]
    for k in eachindex(set.rows)
        d = _row_device(data.controlled_devices, set.offsets, k)
        if !_is_continuous(d) && iszero(set.row_group[k]) && !set.pv_held[k, ts]
            push!(rows, k)
        end
    end
    return rows
end

# Discrete devices that share a tail slot with a group.
function _discrete_members(set::InnerControlSet, data, ts::Int)::Vector{Int}
    members = Int[]
    for k in eachindex(set.rows)
        d = _row_device(data.controlled_devices, set.offsets, k)
        if !_is_continuous(d) && !iszero(set.row_group[k]) && !set.pv_held[k, ts]
            push!(members, k)
        end
    end
    return members
end

"""Pin row `row` at `level`: rails `u_lo = u_hi = level`, so `r = u - level`."""
function _pin_row!(set::InnerControlSet, row::Int, level::Float64, ts::Int)
    set.pinned[row, ts] = true
    set.pin_level[row, ts] = level
    return
end

function _unpin_row!(set::InnerControlSet, row::Int, ts::Int)
    set.pinned[row, ts] = false
    return
end

"""Clear every pin of time step `ts`."""
function _clear_pins!(data, ts::Int)::Nothing
    if _has_control_rows(data)
        set = data.inner_control
        set.pinned[:, ts] .= false
        set.group_pinned[:, ts] .= false
    end
    return
end

# Pin each discrete group member at the nearer level. A group whose free members are all
# pinned gets its coordinator pinned at the solved `ξ`.
function _pin_members!(set::InnerControlSet, data, members::Vector{Int}, ts::Int)
    cd = data.controlled_devices
    for k in members
        d = _row_device(cd, set.offsets, k)
        u = set.u[k, ts]
        lo, hi = _bracketing_levels(d, u)
        level = hi
        if abs(u - lo) <= abs(u - hi)
            level = lo
        end
        _pin_row!(set, k, level, ts)
    end
    for (g, grp) in enumerate(set.groups)
        free = Int[m for m in grp.members if !set.pv_held[m, ts]]
        if !isempty(free) && all(m -> set.pinned[m, ts], free)
            set.group_pinned[g, ts] = true
            set.group_pin[g, ts] = set.ξ[g, ts]
        end
    end
    return
end

# State that a failed tier or a failed pinned solve restores.
struct TierState
    snap::ControlStateSnapshot
    u::Vector{Float64}
    ξ::Vector{Float64}
    pinned::Vector{Bool}
    pin_level::Vector{Float64}
    group_pinned::Vector{Bool}
    group_pin::Vector{Float64}
    block_n::Vector{Vector{Int}}
end

function _save_tier(data, ts::Int)::TierState
    set = data.inner_control
    return TierState(
        _snapshot_state(data, ts),
        set.u[:, ts],
        set.ξ[:, ts],
        set.pinned[:, ts],
        set.pin_level[:, ts],
        set.group_pinned[:, ts],
        set.group_pin[:, ts],
        [copy(d.block_n) for d in data.controlled_devices.shunts],
    )
end

function _restore_pins!(set::InnerControlSet, st::TierState, ts::Int)
    set.pinned[:, ts] .= st.pinned
    set.pin_level[:, ts] .= st.pin_level
    set.group_pinned[:, ts] .= st.group_pinned
    set.group_pin[:, ts] .= st.group_pin
    return
end

function _restore_tier!(data, ts::Int, st::TierState)
    set = data.inner_control
    cd = data.controlled_devices
    _restore_state!(data, ts, st.snap)
    set.u[:, ts] .= st.u
    set.ξ[:, ts] .= st.ξ
    _restore_pins!(set, st, ts)
    _write_device_actuators!(cd, DiscreteControl(), data, true, ts)
    for (d, n) in zip(cd.shunts, st.block_n)
        d.block_n .= n
    end
    return
end

# Every pinned solve goes through the generator-limit path, like the engine solve: a pin moves
# generator Q, and a bus that flipped to PQ must be able to return to PV.
function _tier_solve!(pf, data, ts::Int; kwargs...)::Bool
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
end

# Factor of `Jv`, the Jacobian at the pinned state. A pinned row is an identity row, so the last
# Newton factor does not match. The Newton cache of a polar solve refactors in place.
function _tier_factor!(residual::ACPowerFlowResidual, Jv, data, ts::Int)
    return _tier_factor!(residual, Jv, data, ts, data.polar_nr_cache[])
end

function _tier_factor!(residual, Jv, data, ts::Int)
    return _local_tier_factor!(Jv, data, ts)
end

function _tier_factor!(::ACPowerFlowResidual, Jv, data, ts::Int, entry::PolarNRCache)
    c = entry.linSolveCache
    PNM.numeric_refactor!(c, Jv)
    _count_numeric_refactor!(data, ts)
    if !PNM.is_factored(c)
        throw(LinearAlgebra.SingularException(0))
    end
    return c
end

function _tier_factor!(residual::ACPowerFlowResidual, Jv, data, ts::Int, ::Any)
    return _local_tier_factor!(Jv, data, ts)
end

function _local_tier_factor!(Jv, data, ts::Int)
    c = make_linear_solver_cache(resolve_linear_solver_backend("KLU"), Jv)
    symbolic_factor!(c, Jv)
    _count_sensitivity_refactor!(data, ts)
    numeric_refactor!(c, Jv)
    return c
end

"""Fill `G[i, j] = dy_i/du_j` for the rows of `G` from one factor of `Jv`. Return `false` when
the factor is singular."""
function _discrete_sensitivities!(
    G::Matrix{Float64},
    residual,
    Jv::SparseMatrixCSC{Float64},
    data,
    set::InnerControlSet,
    rows::Vector{Int},
    ts::Int,
)::Bool
    if isempty(rows)
        return true
    end
    c = try
        _tier_factor!(residual, Jv, data, ts)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    m = length(rows)
    X = Matrix{Float64}(undef, m, m)
    d = _adjoint_rows!(
        X, residual, data, set, rows, c, _selected_cache(data, c), ts; full = true)
    G .= transpose(X)
    for i in 1:m
        G[i, i] += d[i]
    end
    return true
end

function _band_violation_at(y::Float64, y_lo::Float64, y_hi::Float64)::Float64
    return max(y_lo - y, y - y_hi, 0.0)
end

# Regulated value of row `k` at the final state for the actuator value `u`.
function _row_y(data, set::InnerControlSet, k::Int, u::Float64, ts::Int)::Float64
    d = _row_device(data.controlled_devices, set.offsets, k)
    return _final_y(regulated_quantity(d), d, set.rows[k], data, ts, u)
end

# Rows in the order that the prediction rule and the failure rule use: the gap to the nearest
# level, largest first, then the device name, then the row. The order never depends on the
# device vector.
function _tier_order(set::InnerControlSet, data, rows::Vector{Int}, gap::Vector{Float64})
    cd = data.controlled_devices
    names = String[_row_device(cd, set.offsets, k).name for k in rows]
    return sortperm(collect(zip(-gap, names, rows)))
end

"""Pin each row at one of the two levels around its solved value. Take the levels in sorted
order. Predict `y = y_now + Σ_j G[i, j]·(level_j − p_j)` for the levels chosen so far. A level
in the band beats one outside it, then the nearer level wins, else the smaller violation."""
function _first_pin!(
    set::InnerControlSet,
    G::Matrix{Float64},
    rows::Vector{Int},
    data,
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

function _other_level(d, p::Float64, level::Float64)::Float64
    lo, hi = _bracketing_levels(d, p)
    if level == lo
        return hi
    end
    return lo
end

function _log_tier_failure(data, rows::Vector{Int}, p::Vector{Float64}, reason::String, ts)
    set = data.inner_control
    cd = data.controlled_devices
    names = join(
        sort!(
            String[
                "$(_row_device(cd, set.offsets, k).name)=$(p[i])" for
                (i, k) in enumerate(rows)
            ],
        ),
        ", ",
    )
    @error "discrete control: $reason; restored the continuous state; devices (continuous \
        value): $names (time step $ts)"
    return
end

# Trial `j` moves the first `j` devices of the sorted order to their other bracket level. Keep
# the first trial that converges. Return `false` with the pre-tier state restored when none does.
function _failure_trials!(
    pf, data, rows::Vector{Int}, p::Vector{Float64}, first_levels::Vector{Float64},
    pre::TierState, ts::Int; kwargs...,
)::Bool
    set = data.inner_control
    cd = data.controlled_devices
    moved = Int[
        i for (i, k) in enumerate(rows) if
        _other_level(_row_device(cd, set.offsets, k), p[i], first_levels[i]) !=
        first_levels[i]
    ]
    gap = abs.(p .- first_levels)
    order = Int[i for i in _tier_order(set, data, rows, gap) if i in moved]
    for j in 1:min(length(order), CONTROL_SNAP_MAX_TRIALS)
        _restore_state!(data, ts, pre.snap)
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
function _pin_violation(data, set::InnerControlSet, k::Int, ts::Int)::Float64
    y = _row_y(data, set, k, set.pin_level[k, ts], ts)
    return _band_violation_at(y, set.rows[k].y_lo, set.rows[k].y_hi)
end

function _record_visits!(set::InnerControlSet, rows, visited, data, ts::Int)
    for (i, k) in enumerate(rows)
        visited[i][set.pin_level[k, ts]] = _pin_violation(data, set, k, ts)
    end
    return
end

# The level that `cur` moves to, at most `DISCRETE_TIER_MAX_MOVES` steps toward the band edge,
# with the gain `κ` that the engine solve computed. It returns `cur` for a row in band.
function _corrected_level(set::InnerControlSet, d, k::Int, data, ts::Int)::Float64
    cur = set.pin_level[k, ts]
    y = _row_y(data, set, k, cur, ts)
    row = set.rows[k]
    edge = row.y_lo
    if y > row.y_hi
        edge = row.y_hi
    elseif y >= row.y_lo
        return cur
    end
    target = cur + set.κ[k, ts] * (edge - y)
    if iszero(target - cur)
        return cur
    end
    grid = _grid(d)
    level = cur
    for _ in 1:DISCRETE_TIER_MAX_MOVES
        i = argmin(abs.(grid .- level))
        nxt = grid[clamp(i + Int(sign(target - cur)), 1, length(grid))]
        if abs(nxt - target) < abs(level - target)
            level = nxt
        else
            break
        end
    end
    return level
end

"""Move each pinned device that is out of band toward the band, up to
`DISCRETE_TIER_MAX_MOVES` levels per pass and `DISCRETE_TIER_MAX_PASSES` passes. A device whose
move target was visited stays. A failed pass restores the last converged pins and state and
returns `false`."""
function _correct_pins!(
    pf, set::InnerControlSet, rows::Vector{Int}, visited, data, ts::Int; kwargs...,
)::Bool
    cd = data.controlled_devices
    good = _save_tier(data, ts)
    frozen = zeros(Bool, length(rows))
    for _ in 1:DISCRETE_TIER_MAX_PASSES
        _record_visits!(set, rows, visited, data, ts)
        moved = false
        for (i, k) in enumerate(rows)
            if frozen[i]
                continue
            end
            level = _corrected_level(set, _row_device(cd, set.offsets, k), k, data, ts)
            if level == set.pin_level[k, ts]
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
    set::InnerControlSet, rows::Vector{Int}, visited, data, ts::Int,
)::Nothing
    for (i, k) in enumerate(rows)
        if length(visited[i]) < 2
            continue
        end
        best = set.pin_level[k, ts]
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

function _warn_unreached_bands(data, rows::Vector{Int}, ts::Int)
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
function _discrete_tier!(pf, data, ts::Int; kwargs...)::Bool
    set = data.inner_control
    rows = _discrete_rows(set, data, ts)
    members = _discrete_members(set, data, ts)
    if isempty(rows) && isempty(members)
        return true
    end
    pre = _save_tier(data, ts)
    p = Float64[set.u[k, ts] for k in rows]
    for (i, k) in enumerate(rows)
        _pin_row!(set, k, p[i], ts)
    end
    _pin_members!(set, data, members, ts)
    if !isempty(rows)
        residual, J = _sensitivity_residual_jacobian(pf, data, ts)
        G = Matrix{Float64}(undef, length(rows), length(rows))
        if !_discrete_sensitivities!(G, residual, J.Jv, data, set, rows, ts)
            _restore_tier!(data, ts, pre)
            _log_tier_failure(data, rows, p, "singular Jacobian at the pinned state", ts)
            return false
        end
        _first_pin!(set, G, rows, data, ts)
    end
    first_levels = Float64[set.pin_level[k, ts] for k in rows]
    if !_tier_solve!(pf, data, ts; kwargs...) &&
       !_failure_trials!(pf, data, rows, p, first_levels, pre, ts; kwargs...)
        return false
    end
    visited = [Dict{Float64, Float64}() for _ in rows]
    _correct_pins!(pf, set, rows, visited, data, ts; kwargs...) ||
        @debug "discrete tier: a correction pass failed; kept the last converged pins" ts
    good = _save_tier(data, ts)
    before = Float64[set.pin_level[k, ts] for k in rows]
    _settle_brackets!(set, rows, visited, data, ts)
    if before != Float64[set.pin_level[k, ts] for k in rows] &&
       !_tier_solve!(pf, data, ts; kwargs...)
        _restore_tier!(data, ts, good)
    end
    _warn_unreached_bands(data, rows, ts)
    return true
end

# `DiscreteControl` runs the tier after the engine solve; the other modes return the solve.
function _discrete_stage!(::DeviceControlMode, ok::Bool, pf, data, ts::Int; kwargs...)::Bool
    return ok
end

function _discrete_stage!(::DiscreteControl, ok::Bool, pf, data, ts::Int; kwargs...)::Bool
    if !ok || !_has_control_rows(data)
        return ok
    end
    return _discrete_tier!(pf, data, ts; kwargs...)
end

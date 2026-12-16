# Counting wrapper around the inner solve: iteration counts are the repo's robust
# performance metric, and the continuation's cost IS its inner-solve count.
@inline function _ctrl_solve!(pf, data, ts::Int; kwargs...)
    _count_inner_solve!(data, ts)
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
end

# Scale-aware settle tolerance: 1e-5 absolute is 5e-5 relative for a 0.2-wide tap band
# but only 1e-6 relative for a 10 p.u. shunt; a relative floor lets wide-range devices
# settle in comparable pass counts. Sub-grid precision is wasted anyway — final values
# snap to discrete grids.
@inline function _param_tol(d)
    lo, hi = parameter_limits(d)
    return max(CONTROL_PARAM_TOL, CONTROL_PARAM_RTOL * (hi - lo))
end

# ── Linearized plant sensitivities ───────────────────────────────────────────────────────
# dy/dp via dx/dp = −J⁻¹·(∂F/∂p): one triangular solve per device against a Jacobian factored
# for this purpose, instead of a full nonlinear solve. Falls back to a finite-difference probe
# only when the base Jacobian is singular.

# Fallback sensitivity type for a singular base Jacobian; consumers dispatch on this vs
# `_SensitivityContext` rather than testing for absence.
struct FiniteDifferenceProbes end

abstract type AbstractSensitivityContext end

struct _SensitivityContext{C, R, JT, P} <: AbstractSensitivityContext
    lin_cache::C
    residual::R             # persisted; re-evaluated in place by _refresh_sensitivity_context!
    J::JT                   # persisted; re-evaluated in place by _refresh_sensitivity_context!
    rhs::Vector{Float64}    # ∂F/∂p scratch, refilled per device
    sol::Vector{Float64}    # J⁻¹·∂F/∂p scratch
    # Snapshot of bus_type at build time. A Q-limit PV→PQ flip after construction silently stales
    # `ACPowerFlowResidual`'s cached subnetwork/slack structure; `_refresh_sensitivity_context!`
    # checks this snapshot and forces a rebuild instead of reusing stale structure.
    bus_type::Vector{PSY.ACBusTypes.Value}
    probe::P                # StateVectorCache scratch for `_singular_base_solve!`
end

# Refresh one ControlledFACTS's voltage-dependent susceptance bound (`_facts_b_limit`) from the
# voltage at its terminal bus (the device current limit acts there), once per continuation pass, BEFORE this pass's damped
# target/clamp reads `parameter_limits`. A `frozen` device holds `b_lim` at its last refreshed
# value: it is never stepped again, so re-tracking voltage would only chatter the bound with no
# corresponding parameter move.
function _refresh_facts_limit!(d::ControlledFACTS, data, ts::Int, frozen::Bool)
    frozen && return d.b_lim
    d.b_lim = _facts_b_limit(d, data.bus_magnitude[d.bus_ix, ts])
    return d.b_lim
end

_is_continuous(::ControlledBranch) = false
_is_continuous(d::ControlledSwitchedShunt) = d.continuous
_is_continuous(::ControlledFACTS) = true

"""Solve the AC power flow with the device-control mode `mode`."""
function _run_device_control!(::LockedControl, pf, data, ts::Int; kwargs...)::Bool
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
end

# Snap a concrete device vector onto its discrete grid (continuous devices clamp),
# returning the pre-snap continuous values index-aligned with `devices` for the restore
# path. (Index alignment, not name keying: device names are only unique per concrete
# type, and a cross-family collision must not cross the stashed values.)
function _snap_device_group!(
    devices, data, ts::Int, dVdp::Vector{Float64}, offset::Int,
)
    cont = Vector{Float64}(undef, length(devices))
    for (i, d) in enumerate(devices)
        cont[i] = d.current
        if abs(d.current - d.initial) < _param_tol(d) && !_moved_off_grid(d)
            # Never moved (deadband-held or already regulated at enrollment): hold the
            # original setting. PSS/E keeps an in-band shunt at BINIT and an untouched
            # tap at its parsed ratio even when that value is off the discrete grid. A
            # back-off that moved a shunt off the grid by less than the tolerance still snaps.
            continue
        end
        y_now = measured_value(d, data, ts)
        b_old = d.current
        apply_parameter!(
            d, data, snap_to_discrete(d, data, ts, d.current, y_now, dVdp[offset + i]), ts)
        _track_generator_q!(d, data, ts, b_old)
    end
    return cont
end

_moved_off_grid(::ControlledBranch) = false
_moved_off_grid(::ControlledFACTS) = false
function _moved_off_grid(d::ControlledSwitchedShunt)
    (d.continuous || d.current == d.initial) && return false
    lo, hi = _bracketing_levels(d, d.current)
    return lo != hi
end

# A shunt on its own PV bus has its level set by the generator Q limits, so a flip to the
# other bracketing level has no meaning for it.
_flippable(d, data, ts::Int) = true
_flippable(d::ControlledSwitchedShunt, data, ts::Int) = !_regulates_own_pv_bus(d, data, ts)

# One snapped device whose level differs from its continuous value `p`.
struct _SnapMove{D}
    device::D
    p::Float64
    snapped::Float64
end

_snap_gap(m::_SnapMove) = abs(m.p - m.snapped)

# The other level around the continuous value `p` of a snapped gridded device.
function _other_level(m::_SnapMove)
    lo, hi = _bracketing_levels(m.device, m.p)
    if m.snapped == lo
        return hi
    end
    return lo
end

function _collect_snap_moves!(
    moves::Vector{_SnapMove}, devices, cont::Vector{Float64}, data, ts::Int,
)
    for (i, d) in enumerate(devices)
        _is_continuous(d) && continue
        _flippable(d, data, ts) || continue
        m = _SnapMove(d, cont[i], d.current)
        if _snap_gap(m) >= _param_tol(d) && !iszero(_other_level(m) - m.snapped)
            push!(moves, m)
        end
    end
    return
end

function _reset_group!(devices, cont::Vector{Float64}, data, ts::Int)
    for (i, d) in enumerate(devices)
        apply_parameter!(d, data, cont[i], ts)
    end
    return
end

function _name_value_pairs(devices, cont::Vector{Float64})
    return ["$(d.name)=$(cont[i])" for (i, d) in enumerate(devices)]
end

# Solve with the first `j` moves on their other level. Every other device keeps its snapped
# level. The solve restarts from the pre-snap state.
function _solve_flipped!(pf, data, moves, j::Int, ts::Int, pre; kwargs...)::Bool
    _restore_state!(data, ts, pre)
    for (i, m) in enumerate(moves)
        level = m.snapped
        if i <= j
            level = _other_level(m)
        end
        apply_parameter!(m.device, data, snap_to_discrete(m.device, level), ts)
    end
    return _ctrl_solve!(pf, data, ts; kwargs...)
end

# A snap can move the terminal voltage, which moves the FACTS bound. Refresh each bound at the
# snapped voltage. A device over its new bound is clamped and the network is solved again with
# the discrete devices held. The clamp solve moves the voltage and the bound again, so the pass
# repeats up to `CONTROL_FACTS_CLAMP_PASSES` times. If a solve fails, the snapped state stays and
# a warning names the devices. If a device is still over its bound after the last pass, a warning
# names it. Returns `true`: the snapped solve converged.
function _enforce_facts_limits!(
    pf,
    data,
    set::ControlledDeviceSet,
    ts::Int;
    kwargs...,
)::Bool
    pre = nothing
    held = Float64[]
    for _ in 1:CONTROL_FACTS_CLAMP_PASSES
        over = String[]
        for d in set.facts
            _refresh_facts_limit!(d, data, ts, false)
            abs(d.current) > d.b_lim && push!(over, d.name)
        end
        isempty(over) && return true
        if isnothing(pre)
            pre = _snapshot_state(data, ts)
            held = [d.current for d in set.facts]
        end
        for d in set.facts
            apply_parameter!(d, data, snap_to_discrete(d, d.current), ts)
        end
        if !_ctrl_solve!(pf, data, ts; kwargs...)
            for (d, b) in zip(set.facts, held)
                apply_parameter!(d, data, b, ts)
            end
            _restore_state!(data, ts, pre)
            @warn "discrete control: FACTS device(s) $(join(over, ", ")) exceed the bound at \
                the snapped voltage and the solve with the clamped devices failed (time step \
                $ts)"
            return true
        end
    end
    over = String[]
    for d in set.facts
        _refresh_facts_limit!(d, data, ts, false)
        abs(d.current) > d.b_lim && push!(over, d.name)
    end
    isempty(over) || @warn "discrete control: FACTS device(s) $(join(over, ", ")) still \
        exceed the bound after $CONTROL_FACTS_CLAMP_PASSES clamp passes (time step $ts)"
    return true
end

# Snap every discrete device onto its grid and solve. If that solve fails, flip the devices
# with the largest snap gap, one more per trial, to their other bracketing level (at most
# `CONTROL_SNAP_MAX_TRIALS` trials). The order depends on device data and names only. If no
# trial converges, restore the pre-snap continuous state and return `false`.
function snap_and_restore!(
    pf,
    data,
    set::ControlledDeviceSet,
    ts::Int,
    dVdp::Vector{Float64},
    offs::GroupOffsets;
    kwargs...,
)::Bool
    pre = _snapshot_state(data, ts)
    pre_block_n = [copy(d.block_n) for d in set.shunts]
    cont_taps = _snap_device_group!(set.voltage_taps, data, ts, dVdp, 0)
    cont_flow_taps = _snap_device_group!(set.flow_taps, data, ts, dVdp, offs.flow_taps)
    cont_phase_shifters =
        _snap_device_group!(set.phase_shifters, data, ts, dVdp, offs.phase_shifters)
    cont_shunts = _snap_device_group!(set.shunts, data, ts, dVdp, offs.shunts)
    cont_facts = _snap_device_group!(set.facts, data, ts, dVdp, offs.facts)
    _ctrl_solve!(pf, data, ts; kwargs...) &&
        return _enforce_facts_limits!(pf, data, set, ts; kwargs...)
    # The failed solve may have flipped PV buses; the flip list reads the bus types before it.
    _restore_state!(data, ts, pre)
    moves = _SnapMove[]
    _collect_snap_moves!(moves, set.voltage_taps, cont_taps, data, ts)
    _collect_snap_moves!(moves, set.flow_taps, cont_flow_taps, data, ts)
    _collect_snap_moves!(moves, set.phase_shifters, cont_phase_shifters, data, ts)
    _collect_snap_moves!(moves, set.shunts, cont_shunts, data, ts)
    sort!(moves; by = m -> (-_snap_gap(m), m.device.name))
    for j in 1:min(length(moves), CONTROL_SNAP_MAX_TRIALS)
        _solve_flipped!(pf, data, moves, j, ts, pre; kwargs...) &&
            return _enforce_facts_limits!(pf, data, set, ts; kwargs...)
    end
    _restore_state!(data, ts, pre)
    _reset_group!(set.voltage_taps, cont_taps, data, ts)
    _reset_group!(set.flow_taps, cont_flow_taps, data, ts)
    _reset_group!(set.phase_shifters, cont_phase_shifters, data, ts)
    _reset_group!(set.shunts, cont_shunts, data, ts)
    for (d, n) in zip(set.shunts, pre_block_n)
        d.block_n .= n
    end
    _reset_group!(set.facts, cont_facts, data, ts)
    names = join(
        vcat(
            _name_value_pairs(set.voltage_taps, cont_taps),
            _name_value_pairs(set.flow_taps, cont_flow_taps),
            _name_value_pairs(set.phase_shifters, cont_phase_shifters),
            _name_value_pairs(set.shunts, cont_shunts),
            _name_value_pairs(set.facts, cont_facts),
        ),
        ", ",
    )
    @error "discrete control could not find an on-grid snap that converges; \
        restored the continuous state; devices (continuous value): $names \
        (time step $ts)"
    return false
end

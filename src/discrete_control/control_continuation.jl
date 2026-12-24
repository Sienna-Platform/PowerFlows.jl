# Target slope of the local iteration map near the fixed point (0<m<1 ⇒ monotone,
# non-oscillatory). 0.5 trades settling speed for a 2× margin on the worst-case gain bound.
# It also bounds the relaxation factor itself: ω = (1−θ)/(1+gbound) ≤ 1−θ = 0.5.
const CONTROL_CONTRACTION = 0.5

# State a rolled-back trial must restore. `bus_type` is here because the inner solve's Q-limit
# logic makes one-way PV→PQ flips. An absent VSC or LCC subsystem is carried as empty vectors,
# which is what the capture/restore guards test.
struct ControlStateSnapshot
    vmag::Vector{Float64}
    vang::Vector{Float64}
    btype::Vector{PSY.ACBusTypes.Value}
    q_flipped::Vector{Bool}
    q_vset::Vector{Float64}
    pinj::Vector{Float64}
    qinj::Vector{Float64}
    dc_p::Vector{Float64}
    dc_q::Vector{Float64}
    dc_v::Vector{Float64}
    lcc_rectifier_tap::Vector{Float64}
    lcc_inverter_tap::Vector{Float64}
    lcc_rectifier_angle::Vector{Float64}
    lcc_inverter_angle::Vector{Float64}
    lcc_i_dc::Vector{Float64}
    area_dp::Vector{Float64}
end

@inline function _dc_state_cols(data, ts::Int)
    dcn = get_dc_network(data)
    if has_dc_network(dcn)
        return dcn.p_c[:, ts], dcn.q_c[:, ts], dcn.node_vdc[:, ts]
    end
    return Float64[], Float64[], Float64[]
end
@inline function _lcc_state_cols(data, ts::Int)
    if get_lcc_count(data) > 0
        lcc = data.lcc
        return lcc.rectifier.tap[:, ts], lcc.inverter.tap[:, ts],
        lcc.rectifier.thyristor_angle[:, ts], lcc.inverter.thyristor_angle[:, ts],
        lcc.i_dc[:, ts]
    end
    return Float64[], Float64[], Float64[], Float64[], Float64[]
end
@inline function _snapshot_state(data, ts::Int)
    dc_p, dc_q, dc_v = _dc_state_cols(data, ts)
    lcc_rt, lcc_it, lcc_ra, lcc_ia, lcc_idc = _lcc_state_cols(data, ts)
    return ControlStateSnapshot(
        data.bus_magnitude[:, ts],
        data.bus_angles[:, ts],
        data.bus_type[:, ts],
        data.q_limit_flipped[:, ts],
        data.q_limit_vset[:, ts],
        data.bus_active_power_injections[:, ts],
        data.bus_reactive_power_injections[:, ts],
        dc_p, dc_q, dc_v,
        lcc_rt, lcc_it, lcc_ra, lcc_ia, lcc_idc,
        data.area_interchange.delta_p[:, ts],
    )
end
@inline function _capture_state!(snap::ControlStateSnapshot, data, ts::Int)
    snap.vmag .= view(data.bus_magnitude, :, ts)
    snap.vang .= view(data.bus_angles, :, ts)
    snap.btype .= view(data.bus_type, :, ts)
    snap.q_flipped .= view(data.q_limit_flipped, :, ts)
    snap.q_vset .= view(data.q_limit_vset, :, ts)
    snap.pinj .= view(data.bus_active_power_injections, :, ts)
    snap.qinj .= view(data.bus_reactive_power_injections, :, ts)
    snap.area_dp .= view(data.area_interchange.delta_p, :, ts)
    if !isempty(snap.dc_v)
        dcn = get_dc_network(data)
        snap.dc_p .= view(dcn.p_c, :, ts)
        snap.dc_q .= view(dcn.q_c, :, ts)
        snap.dc_v .= view(dcn.node_vdc, :, ts)
    end
    if !isempty(snap.lcc_i_dc)
        lcc = data.lcc
        snap.lcc_rectifier_tap .= view(lcc.rectifier.tap, :, ts)
        snap.lcc_inverter_tap .= view(lcc.inverter.tap, :, ts)
        snap.lcc_rectifier_angle .= view(lcc.rectifier.thyristor_angle, :, ts)
        snap.lcc_inverter_angle .= view(lcc.inverter.thyristor_angle, :, ts)
        snap.lcc_i_dc .= view(lcc.i_dc, :, ts)
    end
    return
end
@inline function _restore_state!(data, ts::Int, snap::ControlStateSnapshot)
    data.bus_magnitude[:, ts] .= snap.vmag
    data.bus_angles[:, ts] .= snap.vang
    data.bus_type[:, ts] .= snap.btype
    data.q_limit_flipped[:, ts] .= snap.q_flipped
    data.q_limit_vset[:, ts] .= snap.q_vset
    data.bus_active_power_injections[:, ts] .= snap.pinj
    data.bus_reactive_power_injections[:, ts] .= snap.qinj
    _invalidate_newton_factor!(data.polar_nr_cache[])
    data.area_interchange.delta_p[:, ts] .= snap.area_dp
    if !isempty(snap.dc_v)
        dcn = get_dc_network(data)
        dcn.p_c[:, ts] .= snap.dc_p
        dcn.q_c[:, ts] .= snap.dc_q
        dcn.node_vdc[:, ts] .= snap.dc_v
    end
    if !isempty(snap.lcc_i_dc)
        lcc = data.lcc
        lcc.rectifier.tap[:, ts] .= snap.lcc_rectifier_tap
        lcc.inverter.tap[:, ts] .= snap.lcc_inverter_tap
        lcc.rectifier.thyristor_angle[:, ts] .= snap.lcc_rectifier_angle
        lcc.inverter.thyristor_angle[:, ts] .= snap.lcc_inverter_angle
        lcc.i_dc[:, ts] .= snap.lcc_i_dc
        # Re-derive phi/branch_admittances at the restored state.
        _update_ybus_lcc!(data, ts)
    end
    return
end

# Counting wrapper around the inner solve: iteration counts are the repo's robust
# performance metric, and the continuation's cost IS its inner-solve count.
@inline function _ctrl_solve!(pf, data, ts::Int; kwargs...)
    _count_inner_solve!(data, ts)
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
end

# Trial solves inside the regulation passes get a short iteration budget. The initial solve
# and the snap solves use the user's `maxIterations`.
@inline function _ctrl_trial_solve!(pf, data, ts::Int; kwargs...)
    max_iter = min(
        Int(get(kwargs, :maxIterations, DEFAULT_NR_MAX_ITER)),
        CONTROL_TRIAL_MAX_ITERATIONS,
    )
    return _ctrl_solve!(pf, data, ts; kwargs..., maxIterations = max_iter)
end

# Sign-corrected sigmoid law: orientation comes from the MEASURED dy/dp (not the
# device's primary/secondary wiring) so the closed-loop gain σ'(y)·dy/dp ≤ 0
# (negative feedback) regardless of wiring. `_sigmoid(lo,hi,…)` decreases in y when hi>lo.
# `y` is the regulated quantity: bus voltage, or the from-side reactive or active power flow.
# `Se` is the effective steepness (`_effective_steepness`).
@inline function _control_target(d, y::Float64, Se::Float64, dydp::Float64)
    lo, hi = parameter_limits(d)
    return if dydp > 0.0
        clamp(_sigmoid(lo, hi, Se, y, control_setpoint(d)), lo, hi)
    else
        clamp(_sigmoid(hi, lo, Se, y, control_setpoint(d)), lo, hi)
    end
end

# The steepness S divided by the scale of the regulated quantity, so S means the same for
# every quantity.
_effective_steepness(d, S::Float64, dydp::Float64) =
    S / _quantity_scale(regulated_quantity(d), d, dydp)

# Scale of the regulated quantity. A voltage is already in the unit that S assumes. A flow
# error is a fraction of the full-range authority |dy/dp|·(p_max − p_min) of the actuator.
# The floor keeps the scale positive for a device with a zero gain.
_quantity_scale(::BusVoltage, d, dydp::Float64) = 1.0
function _quantity_scale(::Union{ReactivePowerFlow, ActivePowerFlow}, d, dydp::Float64)
    lo, hi = parameter_limits(d)
    return max(abs(dydp) * (hi - lo), CONTROL_GAIN_FLOOR)
end

# Scale-aware settle tolerance: 1e-5 absolute is 5e-5 relative for a 0.2-wide tap band
# but only 1e-6 relative for a 10 p.u. shunt; a relative floor lets wide-range devices
# settle in comparable pass counts. Sub-grid precision is wasted anyway — final values
# snap to discrete grids.
@inline function _param_tol(d::AbstractControlledDevice)
    lo, hi = parameter_limits(d)
    return max(CONTROL_PARAM_TOL, CONTROL_PARAM_RTOL * (hi - lo))
end

# Settle tolerance of a device. A switched shunt settles within half its smallest block step,
# so a shunt that moves less than half a step is not left off the grid. Other devices use
# `_param_tol`: a half-step tolerance for taps stops the loop one tap step from the setpoint.
# Only the settle test uses it. A move applies down to `_param_tol`, so a small continuous move
# can still lead the snap to the next level.
_settle_tol(d::AbstractControlledDevice) = _param_tol(d)
function _settle_tol(d::ControlledSwitchedShunt)
    if d.continuous
        return _param_tol(d)
    end
    smallest = Inf
    for (n, dB) in zip(d.block_steps, d.block_dB)
        (n > 0 && !iszero(dB)) || continue
        smallest = min(smallest, abs(dB))
    end
    if isinf(smallest)
        return CONTROL_PARAM_TOL
    end
    return max(CONTROL_PARAM_TOL, 0.5 * smallest)
end

# Measure dy/dp (sensitivity of the regulated quantity to the parameter) by a small
# parameter perturbation. The probe is definitionally a temporary excursion: the full
# pre-probe state (incl. any Q-limit flips the probe solve caused) is restored afterward,
# which also makes the second re-converging solve unnecessary. `reliable=false` (the
# probe solve failed) ⇒ orientation unknown, so the caller freezes the device rather
# than stepping it with an unknown sign.
function _plant_sign(
    d, data, ts::Int, pf, snap::ControlStateSnapshot; kwargs...,
)::Tuple{Float64, Bool}
    p0 = current_parameter(d)
    y0 = measured_value(d, data, ts)
    _capture_state!(snap, data, ts)
    lo, hi = parameter_limits(d)
    δ = 1e-3 * (hi - lo)
    if δ <= 0.0
        δ = 1e-6
    end
    p1 = clamp(p0 + δ, lo, hi)
    p1 == p0 && (p1 = clamp(p0 - δ, lo, hi))
    h = p1 - p0
    apply_parameter!(d, data, p1, ts)
    ok = _ctrl_trial_solve!(pf, data, ts; kwargs...)
    y1 = measured_value(d, data, ts)
    apply_parameter!(d, data, p0, ts)
    _restore_state!(data, ts, snap)
    reliable = ok && !iszero(h)
    dVdp = 0.0
    if reliable
        dVdp = (y1 - y0) / h
    end
    return dVdp, reliable
end

# ── Linearized plant sensitivities ───────────────────────────────────────────────────────
# dy/dp via dx/dp = −J⁻¹·(∂F/∂p): one triangular solve per device against a Jacobian factored
# for this purpose, instead of a full nonlinear solve. Falls back to `_plant_sign`'s FD probe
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

# Wraps the polar Newton cache of the latest solve: `lin_cache` is its factor, one step before the
# converged state, and is never refactored here.
struct _NewtonSensitivityContext{C, R, JT} <: AbstractSensitivityContext
    lin_cache::C
    residual::R
    J::JT
    rhs::Vector{Float64}
    sol::Vector{Float64}
end

# Values-only refresh at a new converged base state: sparsity is topology-invariant, so a
# numeric refactor replaces a full rebuild — unless a PV↔PQ flip changed the persisted subnetwork
# layout (`_SensitivityContext.bus_type`) or the refactor went singular, in which case this
# returns `false` and the caller rebuilds fresh.
#
# `P_net`/`Q_net`/`P_net_set` and the constant-I/Z withdrawal vectors must be rebuilt from `data`
# before every `ctx.residual` evaluation: `_update_residual_values!`'s telescoping correction is
# only valid when the same residual object drives every evaluation, but `ctx.residual` runs once
# per pass while `data`'s voltage moves between passes via the joint solve's own residual object.
# `apply_parameter!` also writes shunt/FACTS moves directly into `data`, so the constant-I/Z
# vectors need the same re-sync.
# Shared bisection sub-step walk for the robust continuation applicators
# (`_continuation_to!`). The full move having failed, step from `start`
# toward `target` (each interpolated point clamped to `[lo, hi]`), growing the step on NR
# success and halving it on failure; give up below `MIN_LAMBDA_STEP`. On entry `snap` holds
# the converged state at `start` and the device/data sit at `start`. Leaves the system at the
# last converged iterate and returns `(reached, completed)`: the parameter reached (== `start`
# if nothing budged) and whether the full `[start, target]` interval was traversed.
function _bisection_walk!(d, data, ts::Int, start::Float64, target::Float64,
    lo::Float64, hi::Float64, pf, snap::ControlStateSnapshot; kwargs...)
    done = 0.0                       # fraction of [start, target] applied so far
    step = 0.5
    reached = start
    while done < 1.0
        trial = min(1.0, done + step)
        p = clamp(start + trial * (target - start), lo, hi)
        apply_parameter!(d, data, p, ts)
        if _ctrl_trial_solve!(pf, data, ts; kwargs...)
            done = trial
            reached = p
            _capture_state!(snap, data, ts)
            step = min(step * CONTROL_STEP_GROWTH, MAX_LAMBDA_STEP)
        else
            # Revert to the last converged parameter and state, not the failed trial.
            apply_parameter!(d, data, reached, ts)
            _restore_state!(data, ts, snap)
            step /= 2.0
            step < MIN_LAMBDA_STEP && return reached, false
        end
    end
    return reached, true
end

# Incremental robust applicator: walk the parameter from `start = d.current`
# toward `target` so NR stays converged.  The full move is tried FIRST (one
# inner solve in the common case); only if it fails does the walk fall back to
# bisection sub-stepping (via `_bisection_walk!`).  Returns `(reached, moved)`:
# the parameter actually reached (solver left converged there) and whether ANY
# sub-step was applied — a requested move that could not budge at all must not
# masquerade as a settled device.
function _continuation_to!(
    d, data, ts::Int, target::Float64, pf, snap::ControlStateSnapshot; kwargs...,
)
    start = current_parameter(d)
    abs(target - start) < _param_tol(d) && return start, true
    lo, hi = parameter_limits(d)
    _capture_state!(snap, data, ts)  # last converged state, restored on a failed trial
    clamped = clamp(target, lo, hi)  # no-op here (damped target is pre-clamped)
    # Full move first: the damped target is usually within the warm-started solver's
    # reach, so the common case costs ONE inner solve instead of a multi-sub-step walk.
    apply_parameter!(d, data, clamped, ts)
    _ctrl_trial_solve!(pf, data, ts; kwargs...) && return clamped, true
    apply_parameter!(d, data, start, ts)
    _restore_state!(data, ts, snap)
    # Bisection fallback: the full step failed, so retry from half the interval.
    reached, completed =
        _bisection_walk!(d, data, ts, start, target, lo, hi, pf, snap; kwargs...)
    completed && return reached, true
    if reached != start
        # Re-solve from the restored converged state (partial move applied).
        _ctrl_trial_solve!(pf, data, ts; kwargs...)
    end
    return reached, reached != start
end

# Adaptive under-relaxation. The damped iteration p ← p + ω·(σ(V(p)) − p) has local
# slope m = 1 + ω·(g′−1), g′ = σ′(V)·dV/dp ≤ 0 after sign correction. ω is chosen to
# keep m NON-negative (monotone, 0≤m<1, not merely |m|<1): m ≥ θ ⟹ ω ≤ (1−θ)/(1+|g′|).
# `_relaxation` uses the maximum slope |hi−lo|·Se/4, which holds at the setpoint. Away from
# the setpoint, `_local_relaxation` uses the sigmoid slope at the current value. The linear
# prediction covers at most (1 − θ) of the distance to the setpoint. This keeps the
# contraction margin when regulators are coupled. The oscillation freeze is the backstop.
@inline function _relaxation(d, Se::Float64, dVdp::Float64)
    lo, hi = parameter_limits(d)
    gbound = 0.25 * abs(hi - lo) * Se * abs(dVdp)
    # ω ≤ 1−θ = 0.5 for any gbound ≥ 0, so no additional cap is needed.
    return (1.0 - CONTROL_CONTRACTION) / (1.0 + gbound)
end

# Relaxation from the sigmoid slope at the current value. The guard shortens ω so the linear
# prediction (Δy = dv·step) covers at most (1 − θ) of the distance to the setpoint.
# Returns ω before the n_shared split.
@inline function _local_relaxation(
    d, Se::Float64, dv::Float64, yc::Float64, p_now::Float64, p_tgt::Float64,
)
    lo, hi = parameter_limits(d)
    e = control_setpoint(d) - yc
    w = exp(-abs(Se * e))
    slope = abs(hi - lo) * Se * w / (1.0 + w)^2
    ω = (1.0 - CONTROL_CONTRACTION) / (1.0 + slope * abs(dv))
    full = dv * (p_tgt - p_now)
    if !iszero(full) && sign(full) == sign(e) &&
       ω * abs(full) > (1.0 - CONTROL_CONTRACTION) * abs(e)
        ω = (1.0 - CONTROL_CONTRACTION) * abs(e / full)
    end
    return ω
end

# Freeze a device (PSS/E lock-and-continue): it holds its current parameter, counts as
# settled so it cannot stall the steepness ramp for healthy devices, and is reported.
function _freeze_device!(frozen::Vector{Bool}, idx::Int, d, ts::Int, reason::String)
    frozen[idx] = true
    @warn "discrete control: freezing device $(d.name) at parameter \
        $(current_parameter(d)) (time step $ts): $reason"
    return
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

# Per-pass refresh of every FACTS device's bound (function-barrier group wrapper, offset-
# indexed into the shared `frozen` bookkeeping — mirrors `_probe_device_signs!`).
function _refresh_facts_limits!(
    devices::Vector{ControlledFACTS}, offset::Int, data, ts::Int, frozen::Vector{Bool},
)
    for (i, d) in enumerate(devices)
        _refresh_facts_limit!(d, data, ts, frozen[offset + i])
    end
    return
end

_is_continuous(::ControlledBranch) = false
_is_continuous(d::ControlledSwitchedShunt) = d.continuous
_is_continuous(::ControlledFACTS) = true

# A continuous device takes the projected Newton target and no steepness ladder. A discrete
# device takes the sigmoid target with the steepness `S`.
function _target_and_relaxation(d, yc::Float64, p_now::Float64, S::Float64,
    dv::Float64, n_shared::Int)
    if _is_continuous(d)
        lo, hi = parameter_limits(d)
        p_tgt = clamp(p_now - (yc - control_setpoint(d)) / dv, lo, hi)
        return p_tgt, 1.0 / n_shared
    end
    Se = _effective_steepness(d, S, dv)
    p_tgt = _control_target(d, yc, Se, dv)
    ω =
        max(_local_relaxation(d, Se, dv, yc, p_now, p_tgt), _relaxation(d, Se, dv)) /
        n_shared
    return p_tgt, ω
end

# Compute the damped, sign-corrected target parameter for one device and advance its
# oscillation state. Returns `(p_new, yc, ok)`: `yc` is the pre-move regulated quantity (for a
# secant refresh); `ok=false` means the device was frozen (oscillation) or held in its deadband —
# do not move it. Shared by the sequential (`_step_device!`) and batched (`_batched_pass!`) paths.
function _damped_target!(
    d, idx::Int, data, ts::Int, S::Float64, frozen::Vector{Bool},
    dVdp::Vector{Float64}, osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
)
    yc = measured_value(d, data, ts)
    p_now = current_parameter(d)
    if _in_deadband(d, yc)
        # PSS/E deadband semantics: a device whose regulated quantity is inside its
        # band is held, not driven to the band midpoint.
        prev_sign[idx] = 0
        return p_now, yc, false
    end
    lo, hi = parameter_limits(d)
    tol_d = _settle_tol(d)
    dv = dVdp[idx]
    # Devices sharing a controlled bus split the correction: the per-device contraction
    # bound does not see the cross-coupling, and N co-located controllers stepping the
    # full error together have an in-phase gain ≈ N× the measured self-gain.
    p_tgt, ω = _target_and_relaxation(d, yc, p_now, S, dv, n_shared[idx])
    # Track sign reversals to detect within-stage oscillation. Sub-tolerance target
    # moves carry no direction information (grid/tolerance dither, not instability).
    s = 0
    if abs(p_tgt - p_now) >= tol_d
        s = Int(sign(p_tgt - p_now))
    end
    ps = prev_sign[idx]
    if !iszero(ps) && !iszero(s) && s != ps
        osc[idx] += 1
        if osc[idx] > CONTROL_OSCILLATION_LIMIT
            _freeze_device!(frozen, idx, d, ts,
                "oscillating ($(osc[idx]) direction reversals within a steepness stage)")
            return p_now, yc, false
        end
    end
    prev_sign[idx] = s
    return clamp(p_now + ω * (p_tgt - p_now), lo, hi), yc, true
end

# Freeze on a detected plant-gain sign reversal (OLTC reverse action) or a collapse below the
# effectiveness floor; otherwise accept the refreshed gain `g`. `dv` is the pre-refresh gain.
function _apply_gain_refresh!(d, idx::Int, data, ts::Int, frozen::Vector{Bool},
    dVdp::Vector{Float64}, dv::Float64, g::Float64)
    lo, hi = parameter_limits(d)
    if !iszero(dv) && !iszero(g) && sign(g) != sign(dv)
        _freeze_device!(frozen, idx, d, ts,
            "plant sensitivity changed sign along the trajectory (reverse action); \
            continuing would be positive feedback")
    elseif abs(g) * (hi - lo) < CONTROL_GAIN_FLOOR
        _freeze_device!(frozen, idx, d, ts,
            "plant sensitivity collapsed below the effectiveness floor \
            (|dy/dp|·range = $(abs(g) * (hi - lo)))")
    else
        dVdp[idx] = g
    end
    return
end

# Secant refresh gate: a measured Δy at or below solver noise carries no sign
# information — skip the refresh entirely (both the reverse-action freeze AND the
# effectiveness-floor freeze would be spurious on a noise sample).
function _maybe_refresh_gain!(d, idx::Int, data, ts::Int, frozen::Vector{Bool},
    dVdp::Vector{Float64}, dv::Float64, g::Float64, Δy::Float64)
    abs(Δy) < CONTROL_MEASUREMENT_FLOOR && return
    _apply_gain_refresh!(d, idx, data, ts, frozen, dVdp, dv, g)
    return
end

# One damped, sign-corrected proportional update of a single device (SEQUENTIAL path: apply +
# solve per device). Returns the magnitude of the parameter change actually applied (for the
# settling test); frozen and in-deadband devices return 0.0. The measured plant gain is refreshed
# by a secant update from the numbers the step just produced (zero extra solves).
function _step_device!(
    d,
    idx::Int,
    data,
    ts::Int,
    S::Float64,
    pf,
    scratch_snap::ControlStateSnapshot,
    frozen::Vector{Bool},
    dVdp::Vector{Float64},
    osc::Vector{Int},
    prev_sign::Vector{Int},
    n_shared::Vector{Int};
    kwargs...,
)::Float64
    frozen[idx] && return 0.0
    p_new, yc, ok =
        _damped_target!(d, idx, data, ts, S, frozen, dVdp, osc, prev_sign, n_shared)
    ok || return 0.0
    p_now = current_parameter(d)
    tol_d = _param_tol(d)
    dv = dVdp[idx]
    reached, moved = _continuation_to!(d, data, ts, p_new, pf, scratch_snap; kwargs...)
    if !moved && abs(p_new - p_now) >= tol_d
        # Inner solver rejects any movement — freeze rather than let a zero change look settled.
        _freeze_device!(frozen, idx, d, ts,
            "the inner solver rejects any parameter movement (requested \
            $(p_new - p_now))")
        return 0.0
    end
    Δp = reached - p_now
    if abs(Δp) >= tol_d
        Δy = measured_value(d, data, ts) - yc
        _maybe_refresh_gain!(d, idx, data, ts, frozen, dVdp, dv, Δy / Δp, Δy)
    end
    return abs(Δp)
end

# One device's plant sign: the linear sensitivity when a `ctx` is live (available on every AC
# formulation for every device family), else the FD probe (singular base).
_probe_one_sign(
    d, data, ts::Int, pf, scratch_snap::ControlStateSnapshot, ::FiniteDifferenceProbes;
    kwargs...,
) = _plant_sign(d, data, ts, pf, scratch_snap; kwargs...)
function _probe_one_sign(
    d, data, ts::Int, pf, scratch_snap::ControlStateSnapshot,
    ctx::AbstractSensitivityContext; kwargs...,
)
    dydp, ok = _linear_plant_sign(d, data, ts, ctx)
    ok && return dydp, true
    return _plant_sign(d, data, ts, pf, scratch_snap; kwargs...)
end

# Probe every device in a concrete vector (function barrier — no dynamic dispatch over the
# heterogeneous set), writing dy/dp at `offset + i`. Freeze probes that fail or whose full-range
# effect is below the gain floor (e.g. a PV-pinned bus, sensitivity 0) — stepping them would rail.
function _probe_device_signs!(
    devices, offset::Int, dVdp::Vector{Float64}, frozen::Vector{Bool},
    insensitive::Vector{Bool},
    ctx::Union{AbstractSensitivityContext, FiniteDifferenceProbes}, data, ts::Int, pf,
    scratch_snap::ControlStateSnapshot; kwargs...,
)
    for (i, d) in enumerate(devices)
        s, reliable = _probe_one_sign(d, data, ts, pf, scratch_snap, ctx; kwargs...)
        lo, hi = parameter_limits(d)
        if reliable && abs(s) * (hi - lo) >= CONTROL_GAIN_FLOOR
            dVdp[offset + i] = s
        else
            frozen[offset + i] = true
            insensitive[offset + i] = reliable
        end
    end
    return
end

# Probe again the devices that an earlier probe froze as insensitive (for example a PV-pinned bus
# whose generator has since hit a Q limit), and unfreeze those whose gain now clears the floor.
function _reprobe_insensitive!(
    devices, offset::Int, dVdp::Vector{Float64}, frozen::Vector{Bool},
    insensitive::Vector{Bool},
    ctx::Union{AbstractSensitivityContext, FiniteDifferenceProbes}, data, ts::Int, pf,
    scratch_snap::ControlStateSnapshot; kwargs...,
)
    for (i, d) in enumerate(devices)
        insensitive[offset + i] || continue
        s, reliable = _probe_one_sign(d, data, ts, pf, scratch_snap, ctx; kwargs...)
        lo, hi = parameter_limits(d)
        if reliable && abs(s) * (hi - lo) >= CONTROL_GAIN_FLOOR
            dVdp[offset + i] = s
            frozen[offset + i] = false
            insensitive[offset + i] = false
        end
    end
    return
end

# One proportional update over a concrete device vector; returns `true` iff every device
# in it settled (parameter change below its scale-aware tolerance). Same function-barrier
# + `offset` indexing.
function _step_device_group!(
    devices, offset::Int, data, ts::Int, S::Float64, pf,
    scratch_snap::ControlStateSnapshot,
    frozen::Vector{Bool}, dVdp::Vector{Float64}, osc::Vector{Int},
    prev_sign::Vector{Int}, n_shared::Vector{Int}; kwargs...,
)::Bool
    settled = true
    for (i, d) in enumerate(devices)
        g = _step_device!(
            d, offset + i, data, ts, S, pf, scratch_snap, frozen, dVdp, osc, prev_sign,
            n_shared; kwargs...)
        g >= _settle_tol(d) && (settled = false)
    end
    return settled
end

# ── Batched (Jacobi) pass ─────────────────────────────────────────────────────────────────
# Apply every device's damped target, then ONE joint inner solve (vs ~N sequential — the
# relaxation theory already models a pass as one damped joint update). Gains are refreshed
# analytically (a joint move corrupts the secant gain at co-located buses); a non-converged joint
# solve rolls the whole pass back and the caller falls to the sequential path.

# Continuous voltage devices that are free to move this pass, in `GroupOffsets` order.
function _collect_continuous!(
    devs::Vector{AbstractShuntControl}, idxs::Vector{Int}, devices, offset::Int, data,
    ts::Int, frozen::Vector{Bool},
)
    for (i, d) in enumerate(devices)
        (_is_continuous(d) && !frozen[offset + i]) || continue
        _in_deadband(d, measured_value(d, data, ts)) && continue
        push!(devs, d)
        push!(idxs, offset + i)
    end
    return
end

# Joint-step device states: free, clamped at a bound, or dropped for a non-finite step.
const JOINT_FREE = 0
const JOINT_AT_HI = 1
const JOINT_AT_LO = -1
const JOINT_DROPPED = 2

# Solve `G·Δp = −e` over the free devices by the minimum-norm least-squares solution
# `min ‖e + G·Δp‖²`. The pseudo-inverse splits the correction between devices on one controlled
# bus (equal rows of G), also when G is nearly singular. A device whose step leaves its limits
# is clamped and leaves the free set; the rest are solved again with the clamped move folded
# into the right-hand side.
function _solve_free_joint!(
    p_tgt::Vector{Float64}, state::Vector{Int}, devs::Vector{AbstractShuntControl},
    ts::Int,
    G::Matrix{Float64}, e::Vector{Float64},
    p_now::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64},
)
    while true
        ix = findall(==(JOINT_FREE), state)
        isempty(ix) && return
        p_tgt[ix] .= p_now[ix]
        rhs = e + G * (p_tgt - p_now)
        Gs = G[:, ix]
        if all(isfinite, Gs)
            Δ = -(LinearAlgebra.pinv(Gs; rtol = JOINT_PINV_RTOL) * rhs)
        else
            Δ = fill(NaN, length(ix))
        end
        clamped = false
        for (k, i) in enumerate(ix)
            p = p_now[i] + Δ[k]
            if !isfinite(p)
                @debug "discrete control: non-finite joint step, device dropped from the active set" device =
                    devs[i].name time_step = ts
                state[i] = JOINT_DROPPED
            elseif p > hi[i]
                p_tgt[i] = hi[i]
                state[i] = JOINT_AT_HI
                clamped = true
            elseif p < lo[i]
                p_tgt[i] = lo[i]
                state[i] = JOINT_AT_LO
                clamped = true
            else
                p_tgt[i] = p
            end
        end
        clamped || return
    end
end

# Release the clamped device whose gradient `Gᵀ(e + G·Δp)` points furthest into the bound it sits
# on: moving it inside its range lowers the error ‖e + G·Δp‖² the most. One device per pass,
# because a joint release can over-correct. Returns whether a device was released.
function _release_clamped!(
    state::Vector{Int}, G::Matrix{Float64}, e::Vector{Float64},
    p_tgt::Vector{Float64}, p_now::Vector{Float64},
)::Bool
    grad = G' * (e + G * (p_tgt - p_now))
    best = 0
    best_gain = CONTROL_RELEASE_TOL
    for i in eachindex(state)
        gain = 0.0
        if state[i] == JOINT_AT_HI
            gain = grad[i]
        elseif state[i] == JOINT_AT_LO
            gain = -grad[i]
        end
        if gain > best_gain
            best = i
            best_gain = gain
        end
    end
    iszero(best) && return false
    state[best] = JOINT_FREE
    return true
end

# Largest projected-gradient entry of `‖r‖²` over the active devices `act`: a gradient that
# points out of the box at a bound does not count.
function _box_ls_residual(
    G::Matrix{Float64}, r::Vector{Float64}, p::Vector{Float64},
    lo::Vector{Float64}, hi::Vector{Float64}, act::Vector{Bool},
)
    worst = 0.0
    for i in eachindex(p)
        act[i] || continue
        g = LinearAlgebra.dot(view(G, :, i), r)
        if (p[i] <= lo[i] && g > 0) || (p[i] >= hi[i] && g < 0)
            continue
        end
        worst = max(worst, abs(g))
    end
    return worst
end

# Projected cyclic coordinate descent on `min ‖e + G·(p − p_now)‖²` from the warm start `p`. It
# never raises the error, and it converges where the active set can cycle or stop early. Devices
# in `act == false` (dropped, or a non-finite column of G) stay at `p_now`. Returns whether the
# projected gradient reached `CONTROL_RELEASE_TOL`.
function _polish_box_ls!(
    p::Vector{Float64}, ts::Int, G::Matrix{Float64}, e::Vector{Float64},
    p_now::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64}, act::Vector{Bool},
)::Bool
    r = copy(e)
    for i in eachindex(p)
        act[i] || continue
        Δ = p[i] - p_now[i]
        r .+= view(G, :, i) .* Δ
    end
    h = [sum(abs2, view(G, :, i)) for i in eachindex(p)]
    for _ in 1:JOINT_POLISH_MAX_SWEEPS
        _box_ls_residual(G, r, p, lo, hi, act) <= CONTROL_RELEASE_TOL && return true
        for i in eachindex(p)
            (act[i] && h[i] > eps(Float64)) || continue
            g = LinearAlgebra.dot(view(G, :, i), r)
            new = clamp(p[i] - g / h[i], lo[i], hi[i])
            Δ = new - p[i]
            iszero(Δ) && continue
            for j in eachindex(r)
                r[j] += G[j, i] * Δ
            end
            p[i] = new
        end
    end
    pg = _box_ls_residual(G, r, p, lo, hi, act)
    pg <= CONTROL_RELEASE_TOL && return true
    @debug "discrete control: joint step polish hit the sweep cap" projected_gradient = pg time_step =
        ts
    return false
end

# Box-constrained least squares `min ‖e + G·Δp‖²` with `lo ≤ p_now + Δp ≤ hi`. An active set
# gives the warm start: solve the free devices, then release the clamped device that lowers the
# error most. `_polish_box_ls!` then finishes it. Returns `(p_tgt, converged)`.
function _joint_continuous_targets(
    devs::Vector{AbstractShuntControl}, ts::Int, G::Matrix{Float64}, e::Vector{Float64},
    p_now::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64},
)
    n = length(e)
    p_tgt = copy(p_now)
    state = fill(JOINT_FREE, n)
    stopped = false
    for _ in 1:(2n + 1)
        _solve_free_joint!(p_tgt, state, devs, ts, G, e, p_now, lo, hi)
        if !_release_clamped!(state, G, e, p_tgt, p_now)
            stopped = true
            break
        end
    end
    stopped || _solve_free_joint!(p_tgt, state, devs, ts, G, e, p_now, lo, hi)
    act = [state[i] != JOINT_DROPPED && all(isfinite, view(G, :, i)) for i in 1:n]
    converged = _polish_box_ls!(p_tgt, ts, G, e, p_now, lo, hi, act)
    return p_tgt, converged
end

# Joint step of every continuous voltage device (`G·Δp = −e`), applied without solving. Records
# pre-move parameters like `_apply_targets_group!`. Returns `(moved, unsettled)`.
function _apply_continuous_joint!(
    set::ControlledDeviceSet, offs::GroupOffsets, data, ts::Int, frozen::Vector{Bool},
    ctx::AbstractSensitivityContext, p_prev::Vector{Float64}, did_move::Vector{Bool},
)
    devs = AbstractShuntControl[]
    idxs = Int[]
    _collect_continuous!(devs, idxs, set.shunts, offs.shunts, data, ts, frozen)
    _collect_continuous!(devs, idxs, set.facts, offs.facts, data, ts, frozen)
    isempty(devs) && return false, false
    e = [measured_value(d, data, ts) - control_setpoint(d) for d in devs]
    maximum(abs, e) <= CONTROL_STAGE_TOL && return false, false
    G = _continuous_sensitivity_matrix(ctx, devs, data, ts)
    p_now = [current_parameter(d) for d in devs]
    lo = [parameter_limits(d)[1] for d in devs]
    hi = [parameter_limits(d)[2] for d in devs]
    p_tgt, converged = _joint_continuous_targets(devs, ts, G, e, p_now, lo, hi)
    any_moved = false
    unsettled = !converged
    for (k, d) in enumerate(devs)
        iszero(p_tgt[k] - p_now[k]) && continue
        p_prev[idxs[k]] = p_now[k]
        apply_parameter!(d, data, p_tgt[k], ts)
        did_move[idxs[k]] = true
        any_moved = true
        abs(p_tgt[k] - p_now[k]) >= _settle_tol(d) && (unsettled = true)
    end
    return any_moved, unsettled
end

# Apply every non-frozen device's damped target WITHOUT solving; record pre-move parameters in
# `p_prev`/`did_move` (indexed globally) for rollback and the post-solve gain refresh. Returns
# `(moved, unsettled)`: a move applies above `_param_tol`; a device is unsettled when its step
# reaches `_settle_tol`, as in `_step_device_group!`. Function-barrier per concrete device vector (no dynamic dispatch).
function _apply_targets_group!(
    devices, offset::Int, data, ts::Int, S::Float64, frozen::Vector{Bool},
    dVdp::Vector{Float64}, osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool},
)
    any_moved = false
    unsettled = false
    for (i, d) in enumerate(devices)
        idx = offset + i
        (frozen[idx] || _is_continuous(d)) && continue
        p_now = current_parameter(d)
        p_new, _, ok =
            _damped_target!(d, idx, data, ts, S, frozen, dVdp, osc, prev_sign, n_shared)
        (ok && abs(p_new - p_now) >= _param_tol(d)) || continue
        p_prev[idx] = p_now
        apply_parameter!(d, data, p_new, ts)
        did_move[idx] = true
        any_moved = true
        abs(p_new - p_now) >= _settle_tol(d) && (unsettled = true)
    end
    return any_moved, unsettled
end

# Undo an applied batched pass: restore each moved device's parameter (delta-based apply reverses
# the Y-bus/withdrawal edit). The caller also `_restore_state!`s V/θ/bustype/injections.
function _rollback_targets_group!(
    devices, offset::Int, data, ts::Int, p_prev::Vector{Float64}, did_move::Vector{Bool},
)
    for (i, d) in enumerate(devices)
        idx = offset + i
        did_move[idx] || continue
        apply_parameter!(d, data, p_prev[idx], ts)
    end
    return
end

# Analytic (coupling-free) gain refresh for the moved devices of one group, using a `ctx` built at
# the post-solve state. Same sign-reversal / gain-floor freeze policy as the secant refresh.
function _refresh_gains_group!(
    devices, offset::Int, data, ts::Int, frozen::Vector{Bool}, dVdp::Vector{Float64},
    did_move::Vector{Bool}, ctx::AbstractSensitivityContext,
)
    for (i, d) in enumerate(devices)
        idx = offset + i
        did_move[idx] || continue
        g, ok = _linear_plant_sign(d, data, ts, ctx)
        ok || continue
        _apply_gain_refresh!(d, idx, data, ts, frozen, dVdp, dVdp[idx], g)
    end
    return
end

# Post-solve gain refresh on the rebuilt context. A live context refreshes every moved device's
# gain and accepts; a singular fallback accepts nothing, so the caller rolls the pass back.
function _accept_refreshed_context!(
    ctx::AbstractSensitivityContext, set::ControlledDeviceSet, offs::GroupOffsets,
    data, ts::Int, frozen::Vector{Bool}, dVdp::Vector{Float64}, did_move::Vector{Bool},
)
    _refresh_gains_group!(set.voltage_taps, 0, data, ts, frozen, dVdp, did_move, ctx)
    _refresh_gains_group!(
        set.flow_taps, offs.flow_taps, data, ts, frozen, dVdp, did_move, ctx)
    _refresh_gains_group!(
        set.phase_shifters, offs.phase_shifters, data, ts, frozen, dVdp, did_move, ctx)
    _refresh_gains_group!(set.shunts, offs.shunts, data, ts, frozen, dVdp, did_move, ctx)
    _refresh_gains_group!(set.facts, offs.facts, data, ts, frozen, dVdp, did_move, ctx)
    return true
end
_accept_refreshed_context!(::FiniteDifferenceProbes, set, offs, data, ts,
    frozen, dVdp, did_move) = false

# One batched pass over every device group. Returns
# `(settled, converged, ctx)`: `converged=false` means the pass fully rolled back and the caller
# must run the sequential path instead. `ctx` is refreshed or rebuilt in place and carried into
# the next pass.
function _batched_pass!(
    set::ControlledDeviceSet, offs::GroupOffsets, data, ts::Int, S::Float64, pf,
    snap::ControlStateSnapshot, frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool},
    ctx::AbstractSensitivityContext; kwargs...,
)::Tuple{Bool, Bool, Union{AbstractSensitivityContext, FiniteDifferenceProbes}}
    fill!(did_move, false)
    _capture_state!(snap, data, ts)
    # A failed+rolled-back batched attempt must leave NO trace, so the sequential fallback is the
    # authoritative pass: snapshot the per-device bookkeeping `_damped_target!` mutates
    # (oscillation counter, direction, freezes) and restore it on rollback.
    osc0, prev0, frozen0 = copy(osc), copy(prev_sign), copy(frozen)
    moved, unsettled = _apply_targets_group!(set.voltage_taps, 0, data, ts, S, frozen,
        dVdp, osc, prev_sign, n_shared, p_prev, did_move)
    m, u = _apply_targets_group!(set.flow_taps, offs.flow_taps, data, ts, S, frozen, dVdp,
        osc, prev_sign, n_shared, p_prev, did_move)
    moved |= m
    unsettled |= u
    m, u = _apply_targets_group!(set.phase_shifters, offs.phase_shifters, data, ts, S,
        frozen, dVdp, osc, prev_sign, n_shared, p_prev, did_move)
    moved |= m
    unsettled |= u
    m, u = _apply_targets_group!(set.shunts, offs.shunts, data, ts, S, frozen, dVdp, osc,
        prev_sign, n_shared, p_prev, did_move)
    moved |= m
    unsettled |= u
    # FACTS branch: refresh each device's |V|-dependent susceptance bound from the voltage at
    # the start of this pass (no solve has run yet within this batched pass) before it moves.
    _refresh_facts_limits!(set.facts, offs.facts, data, ts, frozen)
    m, u = _apply_continuous_joint!(set, offs, data, ts, frozen, ctx, p_prev, did_move)
    moved |= m
    unsettled |= u
    # No device moved, so no solve is needed. The joint step can still report that it stopped
    # before its optimum.
    moved || return !unsettled, true, ctx
    if _ctrl_trial_solve!(pf, data, ts; kwargs...)
        refreshed = _refresh_or_rebuild_context(ctx, pf, data, ts; kwargs...)
        if _accept_refreshed_context!(
            refreshed, set, offs, data, ts, frozen, dVdp, did_move)
            return !unsettled, true, refreshed
        end
    end
    _rollback_targets_group!(set.voltage_taps, 0, data, ts, p_prev, did_move)
    _rollback_targets_group!(set.flow_taps, offs.flow_taps, data, ts, p_prev, did_move)
    _rollback_targets_group!(
        set.phase_shifters, offs.phase_shifters, data, ts, p_prev, did_move)
    _rollback_targets_group!(set.shunts, offs.shunts, data, ts, p_prev, did_move)
    _rollback_targets_group!(set.facts, offs.facts, data, ts, p_prev, did_move)
    _restore_state!(data, ts, snap)
    copyto!(osc, osc0)
    copyto!(prev_sign, prev0)
    copyto!(frozen, frozen0)
    # joint solve failed, or every rebuild attempt hit a singular Jacobian ⇒ sequential path
    return false, false, ctx
end

function _frozen_names(devices, offset::Int, frozen::Vector{Bool})
    return [d.name for (i, d) in enumerate(devices) if frozen[offset + i]]
end

function _count_controlled_buses!(counts::Dict{Int, Int}, devices)
    for d in devices
        _shares_bus(regulated_quantity(d)) || continue
        cix = controlled_bus_ix(d)
        counts[cix] = get(counts, cix, 0) + 1
    end
    return
end

function _fill_shared!(
    n_shared::Vector{Int}, offset::Int, counts::Dict{Int, Int}, devices,
)
    for (i, d) in enumerate(devices)
        _shares_bus(regulated_quantity(d)) || continue
        n_shared[offset + i] = counts[controlled_bus_ix(d)]
    end
    return
end

# Sequential update of every device group; returns whether all settled.
function _step_device_groups!(
    set::ControlledDeviceSet, offs::GroupOffsets, data, ts::Int, S::Float64, pf,
    scratch_snap::ControlStateSnapshot, frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int}; kwargs...,
)
    settled =
        _step_device_group!(set.voltage_taps, 0, data, ts, S, pf, scratch_snap, frozen,
            dVdp,
            osc, prev_sign, n_shared; kwargs...)
    settled &= _step_device_group!(set.flow_taps, offs.flow_taps, data, ts, S, pf,
        scratch_snap, frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    settled &=
        _step_device_group!(set.phase_shifters, offs.phase_shifters, data, ts, S, pf,
            scratch_snap, frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    settled &= _step_device_group!(set.shunts, offs.shunts, data, ts, S, pf, scratch_snap,
        frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    # FACTS branch: refresh each device's |V|-dependent susceptance bound from the CURRENT
    # measured voltage (post earlier moves in this same pass) before it is stepped.
    _refresh_facts_limits!(set.facts, offs.facts, data, ts, frozen)
    settled &= _step_device_group!(set.facts, offs.facts, data, ts, S, pf,
        scratch_snap, frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    return settled
end

# One continuation pass. Devices go through the batched (one-solve) path when enabled,
# `ctx` is live, and its joint solve converges; otherwise the sequential path. Returns
# `(settled, ctx)`; `ctx` may come back refreshed, rebuilt, or fallen back to
# `FiniteDifferenceProbes()`, which always goes sequential.
function _control_pass!(
    set::ControlledDeviceSet, offs::GroupOffsets, use_batched::Bool,
    data, ts::Int, S::Float64, pf, scratch_snap::ControlStateSnapshot,
    frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool},
    ctx::AbstractSensitivityContext; kwargs...,
)::Tuple{Bool, Union{AbstractSensitivityContext, FiniteDifferenceProbes}}
    if use_batched
        s, converged, ctx =
            _batched_pass!(set, offs, data, ts, S, pf, scratch_snap, frozen,
                dVdp, osc, prev_sign, n_shared, p_prev, did_move, ctx; kwargs...)
        converged && return s, ctx
    end
    settled = _step_device_groups!(set, offs, data, ts, S, pf, scratch_snap,
        frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    return settled, _refresh_or_rebuild_context(ctx, pf, data, ts; kwargs...)
end
function _control_pass!(
    set::ControlledDeviceSet, offs::GroupOffsets, use_batched::Bool,
    data, ts::Int, S::Float64, pf, scratch_snap::ControlStateSnapshot,
    frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool},
    ctx::FiniteDifferenceProbes; kwargs...,
)::Tuple{Bool, Union{AbstractSensitivityContext, FiniteDifferenceProbes}}
    settled = _step_device_groups!(set, offs, data, ts, S, pf, scratch_snap,
        frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    return settled, ctx
end

# Device parameters at one instant. `_restore_state!` does not restore them: a delta-based
# `apply_parameter!` also reverts the Y-bus and the shunt withdrawals.
struct DeviceSnapshot
    branch::Vector{Float64}
    shunt_b::Vector{Float64}
    shunt_n::Vector{Vector{Int}}
    facts_b::Vector{Float64}
    facts_lim::Vector{Float64}
end

function _snapshot_devices(set::ControlledDeviceSet)
    return DeviceSnapshot(
        vcat(
            [d.current for d in set.voltage_taps],
            [d.current for d in set.flow_taps],
            [d.current for d in set.phase_shifters],
        ),
        [d.current for d in set.shunts],
        [copy(d.block_n) for d in set.shunts],
        [d.current for d in set.facts],
        [d.b_lim for d in set.facts],
    )
end

function _restore_branches!(devices, vals::Vector{Float64}, k::Int, data, ts::Int)
    for d in devices
        k += 1
        apply_parameter!(d, data, vals[k], ts)
    end
    return k
end

function _restore_devices!(
    set::ControlledDeviceSet, data, ts::Int, snap::DeviceSnapshot,
)
    k = _restore_branches!(set.voltage_taps, snap.branch, 0, data, ts)
    k = _restore_branches!(set.flow_taps, snap.branch, k, data, ts)
    _restore_branches!(set.phase_shifters, snap.branch, k, data, ts)
    for (i, d) in enumerate(set.shunts)
        apply_parameter!(d, data, snap.shunt_b[i], ts)
        d.block_n .= snap.shunt_n[i]
    end
    for (i, d) in enumerate(set.facts)
        apply_parameter!(d, data, snap.facts_b[i], ts)
        d.b_lim = snap.facts_lim[i]
    end
    return
end

function _legacy_continuous_solve!(
    pf,
    data,
    ts::Int;
    snap::Bool,
    kwargs...,
)::Bool
    set = data.controlled_devices::ControlledDeviceSet
    # Same kwargs keys on every call, so the retry reuses the compiled regulation call tree.
    q_limits =
        get(kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
    with_q = (; kwargs..., check_reactive_power_limits = q_limits)
    without_q = (; kwargs..., check_reactive_power_limits = false)
    # `pre` is only restored. `scratch` is overwritten by every regulation.
    pre = _snapshot_state(data, ts)
    scratch = _snapshot_state(data, ts)
    first_ok = _ctrl_solve!(pf, data, ts; with_q...)
    if first_ok && !_colocated_shunt_flipped(data, set, ts)
        ok = _regulate_devices!(pf, data, set, ts, scratch; snap, with_q...)
        # A move of a remote device can flip a shunt's PV bus during regulation. Run the
        # back-off sequence once.
        if ok && _colocated_shunt_flipped(data, set, ts)
            kept = _snapshot_state(data, ts)
            kept_devices = _snapshot_devices(set)
            ok = _regulate_with_back_off!(
                pf, data, set, ts, pre, scratch, with_q, without_q; snap)
            if !ok
                @warn "discrete control: the back-off retry failed at time step $ts; \
                    keeping the first converged regulation"
                _restore_devices!(set, data, ts, kept_devices)
                _restore_state!(data, ts, kept)
                ok = true
            end
        end
    elseif q_limits
        # Bad starting device settings can make the Q-limited solve fail, and regulation
        # needs a converged start. Regulate without Q limits to get one. The Q limits then
        # move voltage, so regulate again with them. A shunt at a bus that the Q limits
        # flipped takes the same path, so that it backs off and its generator holds |V|.
        first_ok || @warn "discrete control: the initial solve with reactive power limits \
            did not converge at time step $ts; regulating devices without the limits, then \
            again with them"
        kept = _snapshot_state(data, ts)
        kept_devices = _snapshot_devices(set)
        ok = _regulate_with_back_off!(
            pf, data, set, ts, pre, scratch, with_q, without_q; snap)
        if first_ok && !ok
            @warn "discrete control: the back-off path failed at time step $ts; regulating \
                from the first converged state"
            _restore_devices!(set, data, ts, kept_devices)
            _restore_state!(data, ts, kept)
            ok = _regulate_devices!(pf, data, set, ts, scratch; snap, with_q...)
        end
    else
        return false
    end
    # Classify each FACTS endpoint against its voltage-dependent bound and setpoint (`saturated`
    # reported by `get_controlled_device_results`). The voltage is the final one from
    # `snap_and_restore!`, or from the last continuous solve when `snap` is false. `b_lim` and
    # `current` come from the last regulation pass, before the snap. The snap solve can move
    # voltage after that pass, so the
    # bound can be slightly stale. A failed solve leaves no valid voltage, so its devices are
    # not saturated.
    for d in set.facts
        d.saturated = ok && classify_facts_saturation!(d, measured_value(d, data, ts))
    end
    ok && _warn_out_of_band_shunts(set, data, ts)
    # Reported branch flows are computed from the arc-admittance matrices right after
    # this time step in `solve_power_flow!`; bring the moved branch devices' rows in
    # line with their final parameters so flows match the solved network.
    _sync_arc_admittances!(data, set)
    return ok
end

"""Warn for each switched shunt whose regulated voltage is outside its band."""
function _warn_out_of_band_shunts(set::ControlledDeviceSet, data, ts::Int)
    for d in set.shunts
        y = measured_value(d, data, ts)
        _in_deadband(d, y) && continue
        @warn "switched shunt $(d.name) at b = $(d.current) leaves the regulated voltage \
            $y outside [$(d.vset_lo), $(d.vset_hi)] at time step $ts" maxlog = PF_MAX_LOG
    end
    return
end

"""Regulate from `pre` without the Q limits, back off the shunts that regulate their own PV
bus, then regulate with the Q limits. Returns whether the last regulation converged."""
function _regulate_with_back_off!(
    pf, data, set::ControlledDeviceSet, ts::Int, pre::ControlStateSnapshot,
    scratch::ControlStateSnapshot, with_q::NamedTuple, without_q::NamedTuple;
    snap::Bool,
)::Bool
    _restore_state!(data, ts, pre)
    ok =
        _ctrl_solve!(pf, data, ts; without_q...) &&
        _regulate_devices!(pf, data, set, ts, scratch; snap, without_q...)
    if ok
        _back_off_colocated_shunts!(data, set, ts)
        ok =
            _ctrl_solve!(pf, data, ts; with_q...) &&
            _regulate_devices!(pf, data, set, ts, scratch; snap, with_q...)
    end
    return ok
end

"""Whether the Q limits flipped a bus to PQ whose own switched shunt regulates it."""
function _colocated_shunt_flipped(data, set::ControlledDeviceSet, ts::Int)
    return any(
        d -> d.bus_ix == d.controlled_ix && data.q_limit_flipped[d.bus_ix, ts], set.shunts)
end

"""Move each switched shunt that regulates its own PV bus until the generator Q of the bus is
inside its limits, clamped to the shunt range. A PV bus holds its voltage, so the move is
exact: the generator Q changes by `(b_old − b_new)·|V|²` and no other bus changes. Without
this, a capacitor that pushes its generator below Qmin flips the bus to PQ, and the
Q-limited solve can diverge."""
function _back_off_colocated_shunts!(data, set::ControlledDeviceSet, ts::Int)
    for d in set.shunts
        ix = d.bus_ix
        _regulates_own_pv_bus(d, data, ts) || continue
        q = data.bus_reactive_power_injections[ix, ts]
        q_min, q_max = data.bus_reactive_power_bounds[ix, ts]
        excess = q - clamp(q, q_min, q_max)
        abs(excess) <= BOUNDS_TOLERANCE && continue
        v2 = data.bus_magnitude[ix, ts]^2
        b_old = current_parameter(d)
        b_lo, b_hi = parameter_limits(d)
        b_new = clamp(b_old + excess / v2, b_lo, b_hi)
        apply_parameter!(d, data, b_new, ts)
        data.bus_reactive_power_injections[ix, ts] = q + (b_old - b_new) * v2
    end
    return
end

"""Run the steepness continuation from a converged state. When `snap` is true, also run the
snap/restore. Returns whether the final solve converged: the snapped one when `snap` is true,
else the last continuous one. `scratch_snap` is overwritten: every use captures
the state before reading it."""
function _regulate_devices!(
    pf,
    data,
    set::ControlledDeviceSet,
    ts::Int,
    scratch_snap::ControlStateSnapshot;
    snap::Bool,
    kwargs...,
)::Bool
    offs = GroupOffsets(set)
    n_dev = offs.total
    # Per-device state, indexed in parallel with [voltage_taps; flow_taps; phase_shifters; shunts;
    # facts]. dVdp: sign sets the negative-feedback orientation, magnitude drives ω; frozen
    # devices are held, not stepped.
    dVdp = zeros(n_dev)
    frozen = fill(false, n_dev)
    insensitive = fill(false, n_dev)
    osc = zeros(Int, n_dev)
    prev_sign = zeros(Int, n_dev)
    # Voltage devices sharing a controlled bus split the correction (ω / n_shared).
    n_shared = ones(Int, n_dev)
    counts = Dict{Int, Int}()
    _count_controlled_buses!(counts, set.voltage_taps)
    _count_controlled_buses!(counts, set.flow_taps)
    _count_controlled_buses!(counts, set.phase_shifters)
    _count_controlled_buses!(counts, set.shunts)
    _count_controlled_buses!(counts, set.facts)
    _fill_shared!(n_shared, 0, counts, set.voltage_taps)
    _fill_shared!(n_shared, offs.flow_taps, counts, set.flow_taps)
    _fill_shared!(n_shared, offs.phase_shifters, counts, set.phase_shifters)
    _fill_shared!(n_shared, offs.shunts, counts, set.shunts)
    _fill_shared!(n_shared, offs.facts, counts, set.facts)

    # `scratch_snap` is one buffer shared by the probe phase and the pass loop: those phases run
    # in sequence and are never simultaneously live.

    # Built once; every device probe below is a triangular solve against it.
    ctx = _newton_sensitivity_context(pf, data, ts; kwargs...)
    _probe_device_signs!(
        set.voltage_taps, 0, dVdp, frozen, insensitive, ctx, data, ts, pf, scratch_snap;
        kwargs...)
    _probe_device_signs!(
        set.flow_taps, offs.flow_taps, dVdp, frozen, insensitive, ctx, data, ts, pf,
        scratch_snap;
        kwargs...)
    _probe_device_signs!(
        set.phase_shifters, offs.phase_shifters, dVdp, frozen, insensitive, ctx, data, ts,
        pf,
        scratch_snap; kwargs...)
    _probe_device_signs!(
        set.shunts, offs.shunts, dVdp, frozen, insensitive, ctx, data, ts, pf, scratch_snap;
        kwargs...)
    _probe_device_signs!(
        set.facts, offs.facts, dVdp, frozen, insensitive, ctx, data, ts, pf, scratch_snap;
        kwargs...)
    if any(frozen)
        frozen_names = join(
            vcat(
                _frozen_names(set.voltage_taps, 0, frozen),
                _frozen_names(set.flow_taps, offs.flow_taps, frozen),
                _frozen_names(set.phase_shifters, offs.phase_shifters, frozen),
                _frozen_names(set.shunts, offs.shunts, frozen),
                _frozen_names(set.facts, offs.facts, frozen),
            ),
            ", ",
        )
        @warn "discrete control: $(count(frozen)) device(s) had an unreliable or \
            insensitive plant probe and were frozen at their current parameter \
            (time step $ts): $frozen_names"
    end

    # Per-stage pass budget + per-stage oscillation reset (a ramp legitimately reverses direction
    # once). Intermediate stages solve at CONTROL_STAGE_TOL; full tol only at the final stage and
    # snap/restore, and never looser than a user-supplied tol.
    user_tol = Float64(get(kwargs, :tol, DEFAULT_NR_TOL))
    p_prev = zeros(n_dev)
    did_move = fill(false, n_dev)
    S = INITIAL_CONTROL_STEEPNESS
    if !_has_discrete_device(set)
        S = MAX_CONTROL_STEEPNESS
    end
    regulation_complete = false
    while true
        # Retry promotion out of the FD-probe fallback once per stage: a singular base
        # Jacobian at an earlier converged state may factor cleanly at this one. No-op on
        # an already-live context.
        ctx = _maybe_repromote(ctx, pf, data, ts; kwargs...)
        if any(insensitive)
            _reprobe_insensitive!(
                set.voltage_taps, 0, dVdp, frozen, insensitive, ctx, data, ts, pf,
                scratch_snap; kwargs...)
            _reprobe_insensitive!(
                set.flow_taps, offs.flow_taps, dVdp, frozen, insensitive, ctx, data, ts, pf,
                scratch_snap; kwargs...)
            _reprobe_insensitive!(
                set.phase_shifters, offs.phase_shifters, dVdp, frozen, insensitive, ctx,
                data, ts, pf, scratch_snap; kwargs...)
            _reprobe_insensitive!(
                set.shunts, offs.shunts, dVdp, frozen, insensitive, ctx, data, ts, pf,
                scratch_snap; kwargs...)
            _reprobe_insensitive!(
                set.facts, offs.facts, dVdp, frozen, insensitive, ctx, data, ts, pf,
                scratch_snap; kwargs...)
        end
        stage_tol = user_tol
        if S < MAX_CONTROL_STEEPNESS
            stage_tol = max(user_tol, CONTROL_STAGE_TOL)
        end
        settled = false
        for _ in 1:MAX_CONTROL_PASSES_PER_STAGE
            # Recomputed every pass, not hoisted: `ctx` can be rebuilt within a stage, so a
            # stale `use_batched` could skip an available batched pass.
            ctx = _usable_context(ctx, pf, data, ts; kwargs...)
            use_batched = _supports_batched_refresh(ctx)
            settled, ctx = _control_pass!(
                set, offs, use_batched, data, ts, S, pf,
                scratch_snap,
                frozen, dVdp, osc, prev_sign, n_shared, p_prev, did_move, ctx;
                kwargs..., tol = stage_tol)
            settled && break
        end
        if S >= MAX_CONTROL_STEEPNESS
            regulation_complete = settled
            break
        end
        S = min(S * CONTROL_STEEPNESS_GROWTH, MAX_CONTROL_STEEPNESS)
        fill!(osc, 0)
        fill!(prev_sign, 0)
    end
    if !regulation_complete
        @warn "discrete control: the final steepness stage did not settle within \
            MAX_CONTROL_PASSES_PER_STAGE=$(MAX_CONTROL_PASSES_PER_STAGE) passes \
            (S=$S); regulation may be loose at time step $ts"
    end
    if !snap
        _ctrl_solve!(pf, data, ts; kwargs...) || return false
        return _enforce_facts_limits!(pf, data, set, ts; kwargs...)
    end
    return snap_and_restore!(pf, data, set, ts, dVdp, offs; kwargs...)
end

"""Solve the AC power flow with the device-control mode `mode`."""
function _run_device_control!(::LockedControl, pf, data, ts::Int; kwargs...)::Bool
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
end

function _run_device_control!(::ContinuousControl, pf, data, ts::Int; kwargs...)::Bool
    return _legacy_continuous_solve!(pf, data, ts; snap = false, kwargs...)
end

function _run_device_control!(::DiscreteControl, pf, data, ts::Int; kwargs...)::Bool
    return _legacy_continuous_solve!(pf, data, ts; snap = true, kwargs...)
end

function _has_discrete_device(set::ControlledDeviceSet)
    return any(!_is_continuous, set.voltage_taps) ||
           any(!_is_continuous, set.flow_taps) ||
           any(!_is_continuous, set.phase_shifters) ||
           any(!_is_continuous, set.shunts) ||
           any(!_is_continuous, set.facts)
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

"""Reporting family of a controlled device. Branch devices report the PSY object that actually
carries the control — the `TransformerCircuit` — not the owning transformer, so a 2W and a 3W
winding land in the same family."""
control_family(::ControlledBranch) = "TransformerCircuit"
control_family(::ControlledSwitchedShunt) = "SwitchedAdmittance"
control_family(::ControlledFACTS) = "FACTSControlDevice"

"""Quantity that a controlled device moves: the unit of its limits, `initial` and `final`
results. `"TapRatio"` is a ratio, `"PhaseAngle"` is in radians, `"Susceptance"` is in p.u. on
the system base."""
control_actuator(::ControlledBranch{TapRatio}) = "TapRatio"
control_actuator(::ControlledBranch{PhaseAngle}) = "PhaseAngle"
control_actuator(::AbstractShuntControl) = "Susceptance"

# Owning-component address, reported so a tap row resolves to its circuit for either arity
# (`PSY.get_circuits(device_name)[circuit_index]`). Families with no sub-component address
# report `missing` rather than a fabricated index.
_report_device_name(d::ControlledBranch) = d.device_name
_report_device_name(::ControlledSwitchedShunt) = missing
_report_device_name(::ControlledFACTS) = missing

_report_circuit_index(d::ControlledBranch) = d.circuit_index
_report_circuit_index(::ControlledSwitchedShunt) = missing
_report_circuit_index(::ControlledFACTS) = missing

"""
    get_controlled_device_results(data) -> DataFrames.DataFrame

Solved discrete-control device settings: one row per enrolled device per time step, with
its family, actuator, name, time step, control band, enrollment-time (`initial`) and solved
(`final`) parameter for that step. Every family reports its own per-time-step state.

The `actuator` column names the quantity that the device moves, which sets the unit of
`lower_limit`, `upper_limit`, `initial` and `final`: `"TapRatio"` (ratio), `"PhaseAngle"`
(radians) or `"Susceptance"` (p.u., system base). Shunt and FACTS rows report
`"Susceptance"`.

Tap rows are reported at the `PSY.TransformerCircuit` level and are identical in shape for
both transformer arities: `family` is `"TransformerCircuit"`, and `device_name` +
`circuit_index` address the owning circuit as `PSY.get_circuits(device_name)[circuit_index]`
(`circuit_index == 1` for a two-winding transformer). `name` is the control's own name,
which for a three-winding winding is suffixed per circuit. Non-transformer families leave
`device_name`/`circuit_index` `missing`.

For a single-time-step solve (`time_steps == 1`), [`update_exporter!`](@ref) applies the
solved settings to the PSS/E export. The system is never changed. For `time_steps > 1`, a PSY
component cannot hold a per-time-step schedule, so this DataFrame is the only place the full
per-step results are available. Returns an empty frame when the data was built without discrete control.
"""
function get_controlled_device_results(data)
    family = String[]
    name = String[]
    device_name = Union{String, Missing}[]
    circuit_index = Union{Int, Missing}[]
    actuator = String[]
    time_step = Int[]
    lower = Float64[]
    upper = Float64[]
    initial = Float64[]
    final = Float64[]
    delivered_q_mvar = Union{Float64, Missing}[]
    saturated = Bool[]
    set = get_controlled_devices(data)
    if !isnothing(set)
        for ts in 1:get_time_steps(data)
            for devices in (
                set.voltage_taps, set.flow_taps, set.phase_shifters, set.shunts, set.facts,
            )
                for (i, d) in enumerate(devices)
                    lo, hi = stored_parameter_limits(set, d, i, ts)
                    push!(family, control_family(d))
                    push!(name, d.name)
                    push!(device_name, _report_device_name(d))
                    push!(circuit_index, _report_circuit_index(d))
                    push!(actuator, control_actuator(d))
                    push!(time_step, ts)
                    push!(lower, lo)
                    push!(upper, hi)
                    push!(initial, stored_initial(set, d, i, ts))
                    push!(final, stored_current(set, d, i, ts))
                    push!(delivered_q_mvar, stored_delivered_q_mvar(set, d, i, data, ts))
                    push!(saturated, stored_saturated(set, d, i, ts))
                end
            end
        end
    end
    return DataFrames.DataFrame(
        "family" => family,
        "name" => name,
        "device_name" => device_name,
        "circuit_index" => circuit_index,
        "actuator" => actuator,
        "time_step" => time_step,
        "lower_limit" => lower,
        "upper_limit" => upper,
        "initial" => initial,
        "final" => final,
        "delivered_q_mvar" => delivered_q_mvar,
        "saturated" => saturated,
    )
end

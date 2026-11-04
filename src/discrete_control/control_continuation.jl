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
        data.bus_active_power_injections[:, ts],
        data.bus_reactive_power_injections[:, ts],
        dc_p, dc_q, dc_v,
        lcc_rt, lcc_it, lcc_ra, lcc_ia, lcc_idc,
    )
end
@inline function _capture_state!(snap::ControlStateSnapshot, data, ts::Int)
    snap.vmag .= view(data.bus_magnitude, :, ts)
    snap.vang .= view(data.bus_angles, :, ts)
    snap.btype .= view(data.bus_type, :, ts)
    snap.pinj .= view(data.bus_active_power_injections, :, ts)
    snap.qinj .= view(data.bus_reactive_power_injections, :, ts)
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
    data.bus_active_power_injections[:, ts] .= snap.pinj
    data.bus_reactive_power_injections[:, ts] .= snap.qinj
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
    cd = data.controlled_devices
    isnothing(cd) || (cd.inner_solves[] += 1)
    return _solve_with_q_limits!(pf, data, ts; kwargs...)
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
@inline function _param_tol(d)
    lo, hi = parameter_limits(d)
    return max(CONTROL_PARAM_TOL, CONTROL_PARAM_RTOL * (hi - lo))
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
    ok = _ctrl_solve!(pf, data, ts; kwargs...)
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

struct _SensitivityContext{C, R, JT, P}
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
    # n × k scratch for `_linear_plant_signs!` (k ≤ SENSITIVITY_BLOCK_SIZE): the blocked
    # right-hand sides, solved in place. Allocated once per context build.
    block::Matrix{Float64}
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
# (`_continuation_to!` and `_restore_one!`). The full move having failed, step from `start`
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
        if _ctrl_solve!(pf, data, ts; kwargs...)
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
    _ctrl_solve!(pf, data, ts; kwargs...) && return clamped, true
    apply_parameter!(d, data, start, ts)
    _restore_state!(data, ts, snap)
    # Bisection fallback: the full step failed, so retry from half the interval.
    reached, completed =
        _bisection_walk!(d, data, ts, start, target, lo, hi, pf, snap; kwargs...)
    completed && return reached, true
    if reached != start
        # Re-solve from the restored converged state (partial move applied).
        _ctrl_solve!(pf, data, ts; kwargs...)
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

# Refresh one ControlledFACTS's voltage-dependent susceptance bound (`_facts_b_limit`) from its
# measured controlled-bus voltage, once per continuation pass, BEFORE this pass's damped
# target/clamp reads `parameter_limits`. A `frozen` device holds `b_lim` at its last refreshed
# value: it is never stepped again, so re-tracking voltage would only chatter the bound with no
# corresponding parameter move.
function _refresh_facts_limit!(d::ControlledFACTS, data, ts::Int, frozen::Bool)
    frozen && return d.b_lim
    d.b_lim = _facts_b_limit(d, measured_value(d, data, ts))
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
    tol_d = _param_tol(d)
    dv = dVdp[idx]
    # Devices sharing a controlled bus split the correction: the per-device contraction
    # bound does not see the cross-coupling, and N co-located controllers stepping the
    # full error together have an in-phase gain ≈ N× the measured self-gain.
    Se = _effective_steepness(d, S, dv)
    p_tgt = _control_target(d, yc, Se, dv)
    ω =
        max(_local_relaxation(d, Se, dv, yc, p_now, p_tgt), _relaxation(d, Se, dv)) /
        n_shared[idx]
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

# Every device's plant sign: the linear sensitivity when a `ctx` is live (available on every AC
# formulation for every device family; solved in blocks), else the FD probe (singular base). A device
# whose linear probe has no analytic form falls back to the FD probe individually.
function _probe_signs(
    devices, data, ts::Int, pf, scratch_snap::ControlStateSnapshot,
    ::FiniteDifferenceProbes;
    kwargs...,
)
    s = zeros(length(devices))
    ok = fill(false, length(devices))
    for (i, d) in enumerate(devices)
        s[i], ok[i] = _plant_sign(d, data, ts, pf, scratch_snap; kwargs...)
    end
    return s, ok
end
function _probe_signs(
    devices, data, ts::Int, pf, scratch_snap::ControlStateSnapshot,
    ctx::_SensitivityContext; kwargs...,
)
    s = zeros(length(devices))
    ok = fill(false, length(devices))
    _linear_plant_signs!(s, ok, devices, eachindex(devices), data, ts, ctx)
    for (i, d) in enumerate(devices)
        ok[i] && continue
        s[i], ok[i] = _plant_sign(d, data, ts, pf, scratch_snap; kwargs...)
    end
    return s, ok
end

# Probe every device in a concrete vector (function barrier — no dynamic dispatch over the
# heterogeneous set), writing dy/dp at `offset + i`. Freeze probes that fail or whose full-range
# effect is below the gain floor (e.g. a PV-pinned bus, sensitivity 0) — stepping them would rail.
function _probe_device_signs!(
    devices, offset::Int, dVdp::Vector{Float64}, frozen::Vector{Bool},
    ctx::Union{_SensitivityContext, FiniteDifferenceProbes}, data, ts::Int, pf,
    scratch_snap::ControlStateSnapshot; kwargs...,
)
    signs, reliable = _probe_signs(devices, data, ts, pf, scratch_snap, ctx; kwargs...)
    for (i, d) in enumerate(devices)
        lo, hi = parameter_limits(d)
        if reliable[i] && abs(signs[i]) * (hi - lo) >= CONTROL_GAIN_FLOOR
            dVdp[offset + i] = signs[i]
        else
            frozen[offset + i] = true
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
        g >= _param_tol(d) && (settled = false)
    end
    return settled
end

# ── Batched (Jacobi) pass ─────────────────────────────────────────────────────────────────
# Apply every device's damped target, then ONE joint inner solve (vs ~N sequential — the
# relaxation theory already models a pass as one damped joint update). Gains are refreshed
# analytically (a joint move corrupts the secant gain at co-located buses); a non-converged joint
# solve rolls the whole pass back and the caller falls to the sequential path.

# Apply every non-frozen device's damped target WITHOUT solving; record pre-move parameters in
# `p_prev`/`did_move` (indexed globally) for rollback and the post-solve gain refresh. Returns
# whether any device moved. Function-barrier per concrete device vector (no dynamic dispatch).
function _apply_targets_group!(
    devices, offset::Int, data, ts::Int, S::Float64, frozen::Vector{Bool},
    dVdp::Vector{Float64}, osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool},
)
    any_moved = false
    for (i, d) in enumerate(devices)
        idx = offset + i
        frozen[idx] && continue
        p_now = current_parameter(d)
        p_new, _, ok =
            _damped_target!(d, idx, data, ts, S, frozen, dVdp, osc, prev_sign, n_shared)
        (ok && abs(p_new - p_now) >= _param_tol(d)) || continue
        p_prev[idx] = p_now
        apply_parameter!(d, data, p_new, ts)
        did_move[idx] = true
        any_moved = true
    end
    return any_moved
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

# `p_ref` is the parameter at this device's last gain refresh; `Inf` means none yet, or discarded
# by a context rebuild, which makes the comparison trivially true.
@inline function _gain_is_stale(d, p_ref::Float64)
    lo, hi = parameter_limits(d)
    return abs(current_parameter(d) - p_ref) > CONTROL_GAIN_REFRESH_MOVE * (hi - lo)
end

# Analytic (coupling-free) gain refresh for the stale moved devices of one group, using a `ctx` built at
# the post-solve state. Same sign-reversal / gain-floor freeze policy as the secant refresh.
function _refresh_gains_group!(
    devices, offset::Int, data, ts::Int, frozen::Vector{Bool}, dVdp::Vector{Float64},
    did_move::Vector{Bool}, gain_p::Vector{Float64}, ctx::_SensitivityContext,
)
    moved = [
        i for i in eachindex(devices) if
        did_move[offset + i] && _gain_is_stale(devices[i], gain_p[offset + i])
    ]
    g = zeros(length(devices))
    ok = fill(false, length(devices))
    _linear_plant_signs!(g, ok, devices, moved, data, ts, ctx)
    for i in moved
        idx = offset + i
        gain_p[idx] = current_parameter(devices[i])
        ok[i] || continue
        _apply_gain_refresh!(devices[i], idx, data, ts, frozen, dVdp, dVdp[idx], g[i])
    end
    return
end

# Post-solve gain refresh on the rebuilt context. A live context refreshes every moved device's
# gain and accepts; a singular fallback accepts nothing, so the caller rolls the pass back.
function _accept_refreshed_context!(
    ctx::_SensitivityContext, set::ControlledDeviceSet, offs::GroupOffsets,
    data, ts::Int, frozen::Vector{Bool}, dVdp::Vector{Float64}, did_move::Vector{Bool},
    gain_p::Vector{Float64},
)
    _refresh_gains_group!(
        set.voltage_taps,
        0,
        data,
        ts,
        frozen,
        dVdp,
        did_move,
        gain_p,
        ctx,
    )
    _refresh_gains_group!(
        set.flow_taps, offs.flow_taps, data, ts, frozen, dVdp, did_move, gain_p, ctx)
    _refresh_gains_group!(set.phase_shifters, offs.phase_shifters, data, ts, frozen, dVdp,
        did_move, gain_p, ctx)
    _refresh_gains_group!(
        set.shunts, offs.shunts, data, ts, frozen, dVdp, did_move, gain_p, ctx)
    _refresh_gains_group!(
        set.facts,
        offs.facts,
        data,
        ts,
        frozen,
        dVdp,
        did_move,
        gain_p,
        ctx,
    )
    return true
end
_accept_refreshed_context!(::FiniteDifferenceProbes, set, offs, data, ts,
    frozen, dVdp, did_move, gain_p) = false

# One batched pass over every device group. Returns
# `(settled, converged, ctx)`: `converged=false` means the pass fully rolled back and the caller
# must run the sequential path instead. `ctx` is refreshed or rebuilt in place and carried into
# the next pass.
function _batched_pass!(
    set::ControlledDeviceSet, offs::GroupOffsets, data, ts::Int, S::Float64, pf,
    snap::ControlStateSnapshot, frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool}, gain_p::Vector{Float64},
    ctx::_SensitivityContext; kwargs...,
)::Tuple{Bool, Bool, Union{_SensitivityContext, FiniteDifferenceProbes}}
    fill!(did_move, false)
    _capture_state!(snap, data, ts)
    # A failed+rolled-back batched attempt must leave NO trace, so the sequential fallback is the
    # authoritative pass: snapshot the per-device bookkeeping `_damped_target!` mutates
    # (oscillation counter, direction, freezes) and restore it on rollback.
    osc0, prev0, frozen0 = copy(osc), copy(prev_sign), copy(frozen)
    moved = _apply_targets_group!(set.voltage_taps, 0, data, ts, S, frozen, dVdp, osc,
        prev_sign, n_shared, p_prev, did_move)
    moved |=
        _apply_targets_group!(set.flow_taps, offs.flow_taps, data, ts, S, frozen, dVdp,
            osc, prev_sign, n_shared, p_prev, did_move)
    moved |= _apply_targets_group!(set.phase_shifters, offs.phase_shifters, data, ts, S,
        frozen, dVdp, osc, prev_sign, n_shared, p_prev, did_move)
    moved |= _apply_targets_group!(set.shunts, offs.shunts, data, ts, S, frozen, dVdp, osc,
        prev_sign, n_shared, p_prev, did_move)
    # FACTS branch: refresh each device's |V|-dependent susceptance bound from the voltage at
    # the start of this pass (no solve has run yet within this batched pass) before it moves.
    _refresh_facts_limits!(set.facts, offs.facts, data, ts, frozen)
    moved |= _apply_targets_group!(set.facts, offs.facts, data, ts, S, frozen, dVdp, osc,
        prev_sign, n_shared, p_prev, did_move)
    moved || return true, true, ctx       # nothing wanted to move ⇒ settled, no solve needed
    if _ctrl_solve!(pf, data, ts; kwargs...)
        refreshed = _refresh_or_rebuild_context(ctx, pf, data, ts; kwargs...)
        # A rebuild means a PV/PQ flip or a singular refactor: gains can jump with no device
        # moving far, so every gain is stale.
        refreshed === ctx || fill!(gain_p, Inf)
        if _accept_refreshed_context!(
            refreshed, set, offs, data, ts, frozen, dVdp, did_move, gain_p)
            return false, true, refreshed # moved + converged ⇒ not settled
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
    p_prev::Vector{Float64}, did_move::Vector{Bool}, gain_p::Vector{Float64},
    ctx::_SensitivityContext; kwargs...,
)::Tuple{Bool, Union{_SensitivityContext, FiniteDifferenceProbes}}
    if use_batched
        s, converged, ctx =
            _batched_pass!(set, offs, data, ts, S, pf, scratch_snap, frozen,
                dVdp, osc, prev_sign, n_shared, p_prev, did_move, gain_p, ctx; kwargs...)
        converged && return s, ctx
    end
    settled = _step_device_groups!(set, offs, data, ts, S, pf, scratch_snap,
        frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    return settled, ctx
end
function _control_pass!(
    set::ControlledDeviceSet, offs::GroupOffsets, use_batched::Bool,
    data, ts::Int, S::Float64, pf, scratch_snap::ControlStateSnapshot,
    frozen::Vector{Bool}, dVdp::Vector{Float64},
    osc::Vector{Int}, prev_sign::Vector{Int}, n_shared::Vector{Int},
    p_prev::Vector{Float64}, did_move::Vector{Bool}, gain_p::Vector{Float64},
    ctx::FiniteDifferenceProbes; kwargs...,
)::Tuple{Bool, Union{_SensitivityContext, FiniteDifferenceProbes}}
    settled = _step_device_groups!(set, offs, data, ts, S, pf, scratch_snap,
        frozen, dVdp, osc, prev_sign, n_shared; kwargs...)
    return settled, ctx
end

function _control_continuation!(
    pf,
    data,
    ts::Int;
    kwargs...,
)::Bool
    set = data.controlled_devices::ControlledDeviceSet
    set.inner_solves[] = 0
    set.symbolic_factors[] = 0
    set.numeric_refactors[] = 0
    # Same kwargs keys on every call, so the retry reuses the compiled regulation call tree.
    q_limits =
        get(kwargs, :check_reactive_power_limits, get_check_reactive_power_limits(pf))
    with_q = (; kwargs..., check_reactive_power_limits = q_limits)
    without_q = (; kwargs..., check_reactive_power_limits = false)
    pre = _snapshot_state(data, ts)
    if _ctrl_solve!(pf, data, ts; with_q...)
        ok = _regulate_devices!(pf, data, set, ts, pre; with_q...)
    elseif q_limits
        # Bad starting device settings can make the Q-limited solve fail, and regulation
        # needs a converged start. Regulate without Q limits to get one. The Q limits then
        # move voltage, so regulate again with them.
        @warn "discrete control: the initial solve with reactive power limits did not \
            converge at time step $ts; regulating devices without the limits, then \
            again with them"
        _restore_state!(data, ts, pre)
        ok =
            _ctrl_solve!(pf, data, ts; without_q...) &&
            _regulate_devices!(pf, data, set, ts, pre; without_q...) &&
            _ctrl_solve!(pf, data, ts; with_q...) &&
            _regulate_devices!(pf, data, set, ts, pre; with_q...)
    else
        return false
    end
    # Classify each FACTS endpoint against its voltage-dependent bound and setpoint (`saturated`
    # reported by `get_controlled_device_results` and written back to PSY). The voltage is the
    # final one from `snap_and_restore!`, but `b_lim` and `current` come from the last
    # regulation pass, before the snap. The snap solve can move voltage after that pass, so the
    # bound can be slightly stale. A failed solve leaves no valid voltage, so its devices are
    # not saturated.
    for d in set.facts
        d.saturated = ok && classify_facts_saturation!(d, measured_value(d, data, ts))
    end
    # Reported branch flows are computed from the arc-admittance matrices right after
    # this time step in `solve_power_flow!`; bring the moved branch devices' rows in
    # line with their final parameters so flows match the solved network.
    _sync_arc_admittances!(data, set)
    return ok
end

"""Run the steepness continuation and the snap/restore from a converged state. Returns
whether the final snapped solve converged. `scratch_snap` is overwritten: every use captures
the state before reading it."""
function _regulate_devices!(
    pf,
    data,
    set::ControlledDeviceSet,
    ts::Int,
    scratch_snap::ControlStateSnapshot;
    kwargs...,
)::Bool
    offs = GroupOffsets(set)
    n_dev = offs.total
    # Per-device state, indexed in parallel with [voltage_taps; flow_taps; phase_shifters; shunts;
    # facts]. dVdp: sign sets the negative-feedback orientation, magnitude drives ω; frozen
    # devices are held, not stepped.
    dVdp = zeros(n_dev)
    frozen = fill(false, n_dev)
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

    # `scratch_snap` is one buffer shared by the probe phase, the pass loop, and the post-loop
    # per-device restore: those phases run in sequence and are never simultaneously live. The
    # exception is `snap_and_restore!`'s `pre`, which allocates its own.

    # Built once; every device probe below is a triangular solve against it.
    ctx = _sensitivity_context(pf, data, ts; kwargs...)
    _probe_device_signs!(
        set.voltage_taps, 0, dVdp, frozen, ctx, data, ts, pf, scratch_snap; kwargs...)
    _probe_device_signs!(
        set.flow_taps, offs.flow_taps, dVdp, frozen, ctx, data, ts, pf, scratch_snap;
        kwargs...)
    _probe_device_signs!(
        set.phase_shifters, offs.phase_shifters, dVdp, frozen, ctx, data, ts, pf,
        scratch_snap; kwargs...)
    _probe_device_signs!(
        set.shunts, offs.shunts, dVdp, frozen, ctx, data, ts, pf, scratch_snap; kwargs...)
    _probe_device_signs!(
        set.facts, offs.facts, dVdp, frozen, ctx, data, ts, pf, scratch_snap; kwargs...)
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
    gain_p = fill(Inf, n_dev)
    S = INITIAL_CONTROL_STEEPNESS
    regulation_complete = false
    while true
        # Retry promotion out of the FD-probe fallback once per stage: a singular base
        # Jacobian at an earlier converged state may factor cleanly at this one. No-op on
        # an already-live context.
        ctx = _maybe_repromote(ctx, pf, data, ts; kwargs...)
        stage_tol = user_tol
        if S < MAX_CONTROL_STEEPNESS
            stage_tol = max(user_tol, CONTROL_STAGE_TOL)
        end
        settled = false
        for _ in 1:MAX_CONTROL_PASSES_PER_STAGE
            # Recomputed every pass, not hoisted: `ctx` can be rebuilt within a stage, so a
            # stale `use_batched` could skip an available batched pass.
            use_batched = _supports_batched_refresh(ctx)
            settled, ctx = _control_pass!(
                set, offs, use_batched, data, ts, S, pf,
                scratch_snap,
                frozen, dVdp, osc, prev_sign, n_shared, p_prev, did_move, gain_p, ctx;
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
    return snap_and_restore!(pf, data, set, ts, scratch_snap; kwargs...)
end

# Incremental λ-restore of one device from its snapped value toward the
# continuous value (used only if snapping made the system infeasible).  First
# probe is a SMALL step, matching `_continuation_to!`.
function _restore_one!(
    d, data, ts::Int, continuous::Float64, pf, snap::ControlStateSnapshot; kwargs...,
)::Bool
    snapped = current_parameter(d)
    if abs(continuous - snapped) < _param_tol(d)
        # No parameter to walk, but the solve can still fail (another device's snap
        # made the network infeasible): protect it like every other solve path so a
        # diverged iterate never leaks into the next device's "last converged" snapshot.
        _capture_state!(snap, data, ts)
        ok = _ctrl_solve!(pf, data, ts; kwargs...)
        ok || _restore_state!(data, ts, snap)
        return ok
    end
    lo, hi = parameter_limits(d)
    _capture_state!(snap, data, ts)  # last converged state, restored on a failed trial
    # Full move first, matching `_continuation_to!`.
    apply_parameter!(d, data, clamp(continuous, lo, hi), ts)
    _ctrl_solve!(pf, data, ts; kwargs...) && return true
    apply_parameter!(d, data, snapped, ts)
    _restore_state!(data, ts, snap)
    _, completed =
        _bisection_walk!(d, data, ts, snapped, continuous, lo, hi, pf, snap; kwargs...)
    completed || return false
    return _ctrl_solve!(pf, data, ts; kwargs...)
end

# Snap a concrete device vector onto its discrete grid (continuous devices clamp),
# returning the pre-snap continuous values index-aligned with `devices` for the restore
# path. (Index alignment, not name keying: device names are only unique per concrete
# type, and a cross-family collision must not cross the stashed values.)
function _snap_device_group!(devices, data, ts::Int)
    cont = Vector{Float64}(undef, length(devices))
    for (i, d) in enumerate(devices)
        cont[i] = d.current
        if abs(d.current - d.initial) < _param_tol(d)
            # Never moved (deadband-held or already regulated at enrollment): hold the
            # original setting. PSS/E keeps an in-band shunt at BINIT and an untouched
            # tap at its parsed ratio even when that value is off the discrete grid.
            continue
        end
        apply_parameter!(d, data, snap_to_discrete(d, d.current), ts)
    end
    return cont
end

# λ-restore a concrete device vector toward its stashed continuous value; returns `true`
# iff all restored to a converged state.
function _restore_device_group!(
    devices, data, ts::Int, cont::Vector{Float64}, pf,
    scratch_snap::ControlStateSnapshot; kwargs...,
)::Bool
    ok = true
    for (i, d) in enumerate(devices)
        ok &= _restore_one!(d, data, ts, cont[i], pf, scratch_snap; kwargs...)
    end
    return ok
end

function snap_and_restore!(
    pf,
    data,
    set::ControlledDeviceSet,
    ts::Int,
    scratch_snap::ControlStateSnapshot;
    kwargs...,
)::Bool
    # Last continuous converged state: the restore path must start from here, not from
    # whatever diverged iterate a failed post-snap solve leaves in `data`. Needs its OWN
    # buffer because it stays live across the `_restore_one!` calls below, which reuse
    # `scratch_snap`.
    pre = _snapshot_state(data, ts)
    cont_taps = _snap_device_group!(set.voltage_taps, data, ts)
    cont_flow_taps = _snap_device_group!(set.flow_taps, data, ts)
    cont_phase_shifters = _snap_device_group!(set.phase_shifters, data, ts)
    cont_shunts = _snap_device_group!(set.shunts, data, ts)
    cont_facts = _snap_device_group!(set.facts, data, ts)
    _ctrl_solve!(pf, data, ts; kwargs...) && return true
    _restore_state!(data, ts, pre)
    ok = _restore_device_group!(
        set.voltage_taps,
        data,
        ts,
        cont_taps,
        pf,
        scratch_snap;
        kwargs...,
    )
    ok &= _restore_device_group!(
        set.flow_taps, data, ts, cont_flow_taps, pf, scratch_snap; kwargs...)
    ok &= _restore_device_group!(
        set.phase_shifters, data, ts, cont_phase_shifters, pf, scratch_snap; kwargs...)
    ok &= _restore_device_group!(
        set.shunts, data, ts, cont_shunts, pf, scratch_snap; kwargs...)
    ok &= _restore_device_group!(
        set.facts, data, ts, cont_facts, pf, scratch_snap; kwargs...)
    if !ok
        names = join(
            vcat(
                [d.name for d in set.voltage_taps],
                [d.name for d in set.flow_taps],
                [d.name for d in set.phase_shifters],
                [d.name for d in set.shunts],
                [d.name for d in set.facts],
            ),
            ", ",
        )
        @error "discrete control could not restore feasibility after \
            snapping; devices: $names (time step $ts)"
        data.converged[ts] = false
        return false
    end
    return true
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

For a single-time-step solve (`time_steps == 1`), the solved settings are also written back
to the `PSY.System` by [`solve_and_store_power_flow!`](@ref) under active controls, and
applied to PSS/E exports by [`update_exporter!`](@ref) — see
[`write_device_settings!`](@ref). For `time_steps > 1`, a PSY component cannot hold a
per-time-step schedule, so this DataFrame is the only place the full per-step results
are available. Returns an empty frame when the data was built without discrete control.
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

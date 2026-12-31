# The complete start of a time step. `_restore_state!` returns the electrical state, for a
# rolled-back trial. `_restore_stage_start!` also returns the device settings, for a new attempt.
# `bus_type` is here because the Q-limit logic flips PV to PQ. An absent VSC, LCC or control
# subsystem is carried as empty vectors, which is what the restore guards test.
struct ControlStateSnapshot
    vmag::Vector{Float64}
    vang::Vector{Float64}
    btype::Vector{PSY.ACBusTypes.Value}
    q_flipped::Vector{Bool}
    pinj::Vector{Float64}
    qinj::Vector{Float64}
    dc_p::Vector{Float64}
    dc_q::Vector{Float64}
    dc_v::Vector{Float64}
    dc_q_side::Vector{Int8}
    lcc_rectifier_tap::Vector{Float64}
    lcc_inverter_tap::Vector{Float64}
    lcc_rectifier_angle::Vector{Float64}
    lcc_inverter_angle::Vector{Float64}
    lcc_i_dc::Vector{Float64}
    area_dp::Vector{Float64}
    latched::Vector{Bool}
    q_limit_start::Vector{Float64}
    u::Vector{Float64}
    u_fix::Vector{Float64}
    ξ::Vector{Float64}
    loaded_u::Vector{Float64}
    resume::Bool
end

@inline function _dc_state_cols(data::ACPowerFlowData, ts::Int)
    dcn = get_dc_network(data)
    if has_dc_network(dcn)
        return dcn.p_c[:, ts], dcn.q_c[:, ts], dcn.node_vdc[:, ts],
        dcn.q_limit_side[:, ts]
    end
    return Float64[], Float64[], Float64[], Int8[]
end
@inline function _lcc_state_cols(data::ACPowerFlowData, ts::Int)
    if get_lcc_count(data) > 0
        lcc = data.lcc
        return lcc.rectifier.tap[:, ts], lcc.inverter.tap[:, ts],
        lcc.rectifier.thyristor_angle[:, ts], lcc.inverter.thyristor_angle[:, ts],
        lcc.i_dc[:, ts]
    end
    return ntuple(_ -> Float64[], 5)
end
# An empty set has no time steps.
@inline function _latched_col(set::InnerControlSet, ts::Int)
    if isempty(set.rows)
        return Bool[]
    end
    return set.latched[:, ts]
end
@inline function _setting_cols(set::InnerControlSet, ts::Int)
    if isempty(set.rows)
        return Float64[], Float64[], Float64[], Float64[], false
    end
    return set.u[:, ts], set.u_fix[:, ts], set.ξ[:, ts], set.loaded_u[:, ts], set.resume[ts]
end
@inline function _snapshot_state(data::ACPowerFlowData, ts::Int)
    dc_p, dc_q, dc_v, dc_q_side = _dc_state_cols(data, ts)
    return ControlStateSnapshot(
        data.bus_magnitude[:, ts],
        data.bus_angles[:, ts],
        data.bus_type[:, ts],
        data.q_limit_flipped[:, ts],
        data.bus_active_power_injections[:, ts],
        data.bus_reactive_power_injections[:, ts],
        dc_p, dc_q, dc_v, dc_q_side,
        _lcc_state_cols(data, ts)...,
        data.area_interchange.delta_p[:, ts],
        _latched_col(data.inner_control, ts),
        data.q_limit_start[:, ts],
        _setting_cols(data.inner_control, ts)...,
    )
end
@inline function _restore_state!(data::ACPowerFlowData, ts::Int, snap::ControlStateSnapshot)
    data.bus_magnitude[:, ts] .= snap.vmag
    data.bus_angles[:, ts] .= snap.vang
    data.bus_type[:, ts] .= snap.btype
    data.q_limit_flipped[:, ts] .= snap.q_flipped
    data.bus_active_power_injections[:, ts] .= snap.pinj
    data.bus_reactive_power_injections[:, ts] .= snap.qinj
    _invalidate_newton_factor!(data.polar_nr_cache[])
    data.area_interchange.delta_p[:, ts] .= snap.area_dp
    if !isempty(snap.latched)
        data.inner_control.latched[:, ts] .= snap.latched
    end
    if !isempty(snap.dc_v)
        dcn = get_dc_network(data)
        dcn.p_c[:, ts] .= snap.dc_p
        dcn.q_c[:, ts] .= snap.dc_q
        dcn.node_vdc[:, ts] .= snap.dc_v
        dcn.q_limit_side[:, ts] .= snap.dc_q_side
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

const CONTROL_EPS_SCHEDULE = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)

function _reset_control_start!(data::ACPowerFlowData, ts::Int, pre::ControlStateSnapshot)
    set = data.inner_control
    _restore_state!(data, ts, pre)
    for k in eachindex(set.rows)
        set.hold[k, ts] = _structural_hold(data, set, k, ts)
    end
    set.u[:, ts] .= view(set.u_fix, :, ts)
    set.ξ[:, ts] .= view(set.ξ_fix, :, ts)
    set.has_gain[:, ts] .= false
    set.release_pending[ts] = true
    _hold_facts_voltages!(set, data, ts, false)
    set.kappa_refresh[ts] = false
    set.gain_check[ts] = false
    set.f_min[ts] = Inf
    set.ε[ts] = 0.0
    return
end

"""Fallback of `_solve_with_inner_control!` after a failed Newton solve. Solve with the smoothed
row at a fixed `ε` that falls from 1e-2 to 1e-8, each solve warm-started from the last. Then
solve once at `ε = 0`. On failure, log the control table of the last
iterate, restore `pre` and return `false`."""
function _control_epsilon_continuation!(
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
    pre::ControlStateSnapshot;
    kwargs...,
)::Bool
    set = data.inner_control
    set.epsilon_continuations[ts] += 1
    _reset_control_start!(data, ts, pre)
    # Only the first stage starts from the caller's `x0`; the next stages start from the last solution.
    chained = _without_x0(kwargs)
    stage_kwargs = kwargs
    for ε in CONTROL_EPS_SCHEDULE
        set.ε[ts] = ε
        if !_newton_with_release!(pf, data, ts; stage_kwargs...)
            return _fail_epsilon_continuation!(data, ts, pre, ε)
        end
        # Not a start point for the next stage: `_inner_solve!` then starts the whole solve again
        # from the positive form.
        if _has_negative_voltage(data, ts)
            return true
        end
        stage_kwargs = chained
    end
    set.ε[ts] = 0.0
    if !_newton_with_release!(pf, data, ts; stage_kwargs...)
        return _fail_epsilon_continuation!(data, ts, pre, 0.0)
    end
    return true
end

function _fail_epsilon_continuation!(
    data::ACPowerFlowData,
    ts::Int,
    pre::ControlStateSnapshot,
    ε::Float64,
)
    set = data.inner_control
    @error "engine: ε-continuation failed; control rows at the last iterate:\n$(_control_table(data, ts))" ts ε
    _reset_control_start!(data, ts, pre)
    return false
end

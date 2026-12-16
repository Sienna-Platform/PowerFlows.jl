"""Smoothing `ε` at the start of an engine solve: the smoothed kernel needs `CONTROL_EPS0`, the
semismooth kernel has no smoothing."""
_initial_eps(::SmoothedBoxMCP) = CONTROL_EPS0
_initial_eps(::SemismoothBoxMCP) = 0.0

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

const CONTROL_EPS_SCHEDULE = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)

function _reset_control_start!(data, ts::Int, pre::ControlStateSnapshot)
    set = data.inner_control
    _restore_state!(data, ts, pre)
    set.u[:, ts] .= view(set.u_hold, :, ts)
    set.ξ[:, ts] .= 0.5
    set.held[:, ts] .= true
    set.release_pending[ts] = true
    set.kappa_refresh[ts] = false
    set.f_prev[ts] = Inf
    set.latched[:, ts] .= false
    return
end

"""Fallback of `_solve_with_inner_control!` after a failed Newton solve. Solve with the smoothed
kernel at a fixed `ε` that falls from 1e-2 to 1e-8, each solve warm-started from the last. Then
solve once with the selected kernel and `ε = 0`. On failure, log the control table of the last
iterate, restore `pre` and return `false`."""
function _control_epsilon_continuation!(
    pf,
    data,
    ts::Int,
    pre::ControlStateSnapshot;
    kwargs...,
)::Bool
    set = data.inner_control
    set.epsilon_continuations[ts] += 1
    _reset_control_start!(data, ts, pre)
    # Only the first stage starts from the caller's `x0`; the next stages start from the last solution.
    chained = Base.structdiff(NamedTuple(kwargs), NamedTuple{(:x0,)})
    stage_kwargs = kwargs
    for ε in CONTROL_EPS_SCHEDULE
        set.ε[ts] = ε
        set.ε_fixed[ts] = true
        if !_newton_with_release!(pf, data, ts; stage_kwargs...)
            return _fail_epsilon_continuation!(data, ts, pre, ε)
        end
        stage_kwargs = chained
    end
    set.ε_fixed[ts] = false
    set.ε[ts] = 0.0
    if !_newton_with_release!(pf, data, ts; stage_kwargs...)
        return _fail_epsilon_continuation!(data, ts, pre, 0.0)
    end
    return true
end

function _fail_epsilon_continuation!(data, ts::Int, pre::ControlStateSnapshot, ε::Float64)
    set = data.inner_control
    set.ε_fixed[ts] = false
    @error "engine: ε-continuation failed; control rows at the last iterate:\n$(_control_table(data, ts))" ts ε
    _reset_control_start!(data, ts, pre)
    return false
end

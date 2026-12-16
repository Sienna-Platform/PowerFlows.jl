"""Smoothing `ε` at the start of an engine solve: the smoothed kernel needs `CONTROL_EPS0`, the
semismooth kernel has no smoothing."""
_initial_eps(::SmoothedBoxMCP) = CONTROL_EPS0
_initial_eps(::SemismoothBoxMCP) = 0.0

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
        _count_inner_solve!(data, ts)
        if !_newton_power_flow(pf, data, ts; stage_kwargs...)
            return _fail_epsilon_continuation!(data, ts, pre, ε)
        end
        stage_kwargs = chained
    end
    set.ε_fixed[ts] = false
    set.ε[ts] = 0.0
    _count_inner_solve!(data, ts)
    if !_newton_power_flow(pf, data, ts; stage_kwargs...)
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

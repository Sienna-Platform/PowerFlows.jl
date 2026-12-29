# Tolerance for "device did not move" and "same grid level", relative to the actuator range.
@inline function _param_tol(d::AbstractControlledDevice)
    lo, hi = parameter_limits(d)
    return max(CONTROL_PARAM_TOL, CONTROL_PARAM_RTOL * (hi - lo))
end

_is_continuous(::ControlledBranch) = false
_is_continuous(d::ControlledSwitchedShunt) = d.continuous
_is_continuous(::ControlledFACTS) = true

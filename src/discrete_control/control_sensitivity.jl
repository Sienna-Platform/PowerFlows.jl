# Per-formulation residual/Jacobian pairs and ∂S/∂p terms for the inner-control rows.

function _sensitivity_residual_jacobian(::ACPolarPowerFlow, data::ACPowerFlowData, ts::Int)
    residual = ACPowerFlowResidual(data, ts)
    # Not `initialize_power_flow_variables`: `improve_x0` would move x off the converged base.
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACPowerFlowJacobian(data, residual, ts)
    J(data, ts)
    return residual, J
end

_sensitivity_x0(::ACPowerFlowResidual, data::ACPowerFlowData, ts::Int) =
    calculate_x0(data, ts)

# ∂Y/∂p of the from-side terms (t = p·cis(α)); Y_tt = yt is p-independent (see `_branch_terms`).
function _branch_dY(d::ControlledBranch{TapRatio}, p::Float64)
    a = d.fixed
    dYff = -2.0 * d.yt / p^3
    dYft = d.yt * cis(a) / p^2
    dYtf = d.yt * cis(-a) / p^2
    return dYff, dYft, dYtf
end

# The phase-angle actuator moves α at a fixed ratio p, so |t| and Y_ff do not change.
function _branch_dY(d::ControlledBranch{PhaseAngle}, a::Float64)
    p = d.fixed
    dYff = 0.0 + 0.0im
    c = cis(a)
    dYft = -im * d.yt * c / p
    dYtf = im * d.yt * conj(c) / p
    return dYff, dYft, dYtf
end

# Explicit part of ∂S_f/∂p: V_f·conj(∂I_f/∂p) at fixed voltages.
function _explicit_dSf(d::ControlledBranch, Vf::ComplexF64, Vt::ComplexF64, p::Float64)
    dYff, dYft, dYtf = _branch_dY(d, p)
    dIf, _ = _branch_currents(dYff, dYft, dYtf, Vf, Vt)
    return Vf * conj(dIf)
end

# Polar: x[2b−1] is Vm directly, so dVm/dp = −sol[2b−1] (dx/dp = −J⁻¹·∂F/∂p).
_dVm_from_sol(
    ::ACPowerFlowResidual,
    sol::AbstractVector{Float64},
    cbus::Int,
) =
    -sol[2 * cbus - 1]

# ∂S_f/∂(θ_f, θ_t, Vm_f, Vm_t) in polar coordinates.
function _flow_partials_polar(
    Vf::ComplexF64, Vt::ComplexF64, Yff::ComplexF64, Yft::ComplexF64, If::ComplexF64,
)
    cross = Vf * conj(Yft * Vt)
    dθf = im * cross
    dθt = -im * cross
    dVmf = (Vf / abs(Vf)) * conj(If + Yff * Vf)
    dVmt = Vf * conj(Yft * Vt / abs(Vt))
    return dθf, dθt, dVmf, dVmt
end

# ∂S_f/∂(e_f, f_f, e_t, f_t) in rectangular coordinates, V = e + jf.
function _flow_partials_rect(
    Vf::ComplexF64, Yff::ComplexF64, Yft::ComplexF64, If::ComplexF64,
)
    de_f = conj(If) + Vf * conj(Yff)
    df_f = im * conj(If) - im * Vf * conj(Yff)
    de_t = Vf * conj(Yft)
    df_t = -im * Vf * conj(Yft)
    return de_f, df_f, de_t, df_t
end

# ── Rectangular CI and MCPB ───────────────────────────────────────────────────────────────

const _RectOrMixedResidual = Union{ACRectangularCIResidual, ACMixedCPBResidual}

function _sensitivity_x0(r::ACRectangularCIResidual, data::ACPowerFlowData, ts::Int)
    x = zeros(length(r.Rv))
    rect_initial_state!(x, data, r.bus_state_offset, ts)
    return x
end
function _sensitivity_x0(r::ACMixedCPBResidual, data::ACPowerFlowData, ts::Int)
    x = zeros(length(r.Rv))
    mixed_initial_state!(x, data, r.bus_state_offset, ts)
    return x
end

_state_offset(r::_RectOrMixedResidual, i::Int) = Int(r.bus_state_offset[i])

# Use `e_state`/`f_state`, the values the Jacobian was built from, so the terms and J stay
# consistent.
_bus_voltage(r::_RectOrMixedResidual, i::Int) = complex(r.e_state[i], r.f_state[i])

# dVm/dp = (e·de/dp + f·df/dp)/Vm from |V|² = e²+f², with dx/dp = −sol. `V_FLOOR2` matches the
# residuals' own guard — never binds at a converged base.
function _dVm_from_sol(
    r::_RectOrMixedResidual,
    sol::AbstractVector{Float64},
    cbus::Int,
)
    off = _state_offset(r, cbus)
    e, f = r.e_state[cbus], r.f_state[cbus]
    Vm = sqrt(max(e^2 + f^2, V_FLOOR2))
    return -(e * sol[off] + f * sol[off + 1]) / Vm
end

function _sensitivity_residual_jacobian(
    ::ACRectangularPowerFlow,
    data::ACPowerFlowData,
    ts::Int,
)
    residual = ACRectangularCIResidual(data, ts)
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACRectangularCIJacobian(data, residual, ts)
    return residual, J
end

function _sensitivity_residual_jacobian(::ACMixedPowerFlow, data::ACPowerFlowData, ts::Int)
    residual = ACMixedCPBResidual(data, ts)
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACMixedCPBJacobian(data, residual, ts)
    return residual, J
end

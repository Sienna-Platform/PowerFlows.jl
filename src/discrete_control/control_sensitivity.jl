# Analytic sensitivity for the discrete-control continuation: dy/dp from the factored power
# flow Jacobian instead of a finite-difference probe.

function _sensitivity_residual_jacobian(::ACPolarPowerFlow, data, ts::Int)
    residual = ACPowerFlowResidual(data, ts)
    # Not `initialize_power_flow_variables`: `improve_x0` would move x off the converged base.
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACPowerFlowJacobian(data, residual, ts)
    J(data, ts)
    return residual, J
end

# `pf` is always one of the three formulations below — every `AbstractACPowerFlow` subtype
# is one of them — so there is no broader fallback method here.
function _sensitivity_context(
    pf::Union{ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow},
    data,
    ts::Int;
    kwargs...,
)
    backend = resolve_linear_solver_backend(get(kwargs, :linear_solver, nothing))
    residual, J = _sensitivity_residual_jacobian(pf, data, ts)
    lin_cache =
        _nr_linear_solver_cache!(data, J, backend, residual.bus_slack_participation_factors)
    _count_sensitivity_refactor!(data, ts)
    try
        numeric_refactor!(lin_cache, J.Jv)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return FiniteDifferenceProbes()
    end
    n = length(residual.Rv)
    probe = StateVectorCache(ones(n), ones(n))
    _count_sensitivity_solve!(data, ts)
    _singular_base_solve!(probe, lin_cache, J) && return FiniteDifferenceProbes()
    # One registration per continuation — `_refresh_sensitivity_context!` reuses this
    # topology-invariant factorization on every batched pass without counting again.
    _count_symbolic_factor!(data, ts)
    return _SensitivityContext(
        lin_cache, residual, J, zeros(n), zeros(n), copy(view(data.bus_type, :, ts)), probe,
    )
end

# KLU throws on a singular matrix (caught above); AppleAccelerate/MKLPardiso silently return
# finite garbage instead. Reuse `_set_Δx_nr!`/`_do_refinement!`'s backend-agnostic
# relative-residual guard here on a synthetic probe solve rather than trusting only
# `SingularException`.
# `probe` is reused across calls: `r` holds the all-ones right-hand side, `Δx_nr` its solve.
function _singular_base_solve!(probe, lin_cache::PNM.LinearSolverCache, J)
    fill!(probe.r, 1.0)
    fill!(probe.Δx_nr, 1.0)
    solve!(lin_cache, probe.Δx_nr)
    residual = _do_refinement!(
        probe, J.Jv, lin_cache, DEFAULT_REFINEMENT_THRESHOLD, DEFAULT_REFINEMENT_EPS)
    return !isfinite(residual) || residual > DEFAULT_REFINEMENT_THRESHOLD
end

# Gates `use_batched`: only a live context (every formulation has a `_refresh_sensitivity_context!`
# method) supports the batched per-pass refresh; the FD-probe fallback does not.
_supports_batched_refresh(::FiniteDifferenceProbes) = false
_supports_batched_refresh(::AbstractSensitivityContext) = true

# Polar reuses the Newton factor of the latest solve: no factorization and no count. It needs the
# step to have been accepted and the numeric factor to be alive; otherwise the own-context path runs.
_newton_sensitivity_context(pf, data, ts::Int; kwargs...) =
    _sensitivity_context(pf, data, ts; kwargs...)

function _newton_sensitivity_context(pf::ACPolarPowerFlow, data, ts::Int; kwargs...)
    return _newton_sensitivity_context(
        data.polar_nr_cache[], pf, data, ts; kwargs...)
end

function _newton_sensitivity_context(
    ::Nothing, pf::ACPolarPowerFlow, data, ts::Int; kwargs...,
)
    return _sensitivity_context(pf, data, ts; kwargs...)
end

function _newton_sensitivity_context(
    cache::AbstractNRCache, pf::ACPolarPowerFlow, data, ts::Int; kwargs...,
)
    _newton_factor_usable(cache, data, ts) ||
        return _sensitivity_context(pf, data, ts; kwargs...)
    ctx = _wrap_newton_cache(cache)
    _newton_factor_accurate!(ctx, data, ts) ||
        return _sensitivity_context(pf, data, ts; kwargs...)
    return ctx
end

# Test-only: relative residual above which a borrowed lean factor is rejected.
const _NEWTON_FACTOR_GUARD_TOL = Ref(DEFAULT_REFINEMENT_THRESHOLD)

_skips_refinement(ctx::_NewtonSensitivityContext) = _skips_refinement(ctx.lin_cache)

# The lean factor has no residual check of its own (`_factor_solve_ok!` returns after the pivot
# check), and sensitivities read its solve as the answer. Probe one solve with the all-ones
# right-hand side and apply the `‖J·x − r‖/‖r‖` test of `_set_Δx_nr!`. Other backends already
# passed that test in the Newton step.
function _newton_factor_accurate!(ctx::_NewtonSensitivityContext, data, ts::Int)
    _skips_refinement(ctx) || return true
    fill!(ctx.rhs, 1.0)
    copyto!(ctx.sol, ctx.rhs)
    _count_sensitivity_solve!(data, ts)
    solve!(ctx.lin_cache, ctx.sol)
    residual = sum(abs, ctx.J.Jv * ctx.sol .- ctx.rhs) / sum(abs, ctx.rhs)
    return isfinite(residual) && residual <= _NEWTON_FACTOR_GUARD_TOL[]
end

# Retry promotion out of the FD-probe fallback once per continuation stage: the base Jacobian
# that was singular at an earlier converged state may factor cleanly at a later one, and
# without a retry a single singular stage locks the continuation into sequential passes
# forever. A live context is already promoted; no-op.
_maybe_repromote(ctx::AbstractSensitivityContext, pf, data, ts::Int; kwargs...) =
    _usable_context(ctx, pf, data, ts; kwargs...)
_maybe_repromote(::FiniteDifferenceProbes, pf, data, ts::Int; kwargs...) =
    _newton_sensitivity_context(pf, data, ts; kwargs...)

_sensitivity_x0(::ACPowerFlowResidual, data, ts::Int) = calculate_x0(data, ts)

# `ACPowerFlowJacobian`'s p-dependent fields are the SAME vectors as the residual's (passed by
# reference at construction), already current after `_refresh_residual_setpoints!`: nothing to do.
_refresh_jacobian_yb_caches!(J, data, ::ACPowerFlowResidual, ts::Int) = return

function _refresh_sensitivity_context!(ctx::AbstractSensitivityContext, data, ts::Int)::Bool
    view(data.bus_type, :, ts) == ctx.bus_type || return false
    residual = ctx.residual
    _refresh_residual_setpoints!(residual, data, ts) || return false
    _refresh_jacobian_yb_caches!(ctx.J, data, residual, ts)
    x = _sensitivity_x0(residual, data, ts)
    ctx.residual(data, x, ts)
    ctx.J(data, ts)
    _count_sensitivity_refactor!(data, ts)
    try
        numeric_refactor!(ctx.lin_cache, ctx.J.Jv)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    _count_sensitivity_solve!(data, ts)
    return !_singular_base_solve!(ctx.probe, ctx.lin_cache, ctx.J)
end

# The Newton cache was refilled and refactored by the solve that just ran: the wrapper stays
# valid while it is the same cache and its factor is accepted and alive. No factorization here.
function _refresh_sensitivity_context!(
    ctx::_NewtonSensitivityContext, data, ts::Int,
)::Bool
    return _refresh_newton_context(ctx, data.polar_nr_cache[], data, ts) &&
           _newton_factor_accurate!(ctx, data, ts)
end

_refresh_newton_context(::_NewtonSensitivityContext, ::Nothing, data, ts::Int) = false

function _refresh_newton_context(
    ctx::_NewtonSensitivityContext, cache::AbstractNRCache, data, ts::Int,
)
    return _wraps_newton_cache(ctx, cache) && _newton_factor_usable(cache, data, ts)
end

# A borrowed Newton factor dies when a solve fails or a rollback restores the state. An own
# context keeps its factor.
_context_alive(::_SensitivityContext, data, ts::Int) = true
function _context_alive(ctx::_NewtonSensitivityContext, data, ts::Int)
    return _refresh_newton_context(ctx, data.polar_nr_cache[], data, ts)
end

# The context to use now: the same one while its factor is alive, else a fresh one.
_usable_context(ctx::_SensitivityContext, pf, data, ts::Int; kwargs...) = ctx
_usable_context(ctx::FiniteDifferenceProbes, pf, data, ts::Int; kwargs...) = ctx
function _usable_context(ctx::_NewtonSensitivityContext, pf, data, ts::Int; kwargs...)
    _context_alive(ctx, data, ts) && return ctx
    return _newton_sensitivity_context(pf, data, ts; kwargs...)
end

# `_refresh_sensitivity_context!` refuses in-place reuse across a PV/PQ Q-limit flip (its
# baked-in subnetwork/slack layout goes stale) or a numeric refactor that turns singular.
# Rebuild fresh (a new base-state factorization, counted like any other) instead of leaving
# batching disabled for the rest of the continuation, as a stale `ctx` never replaced would.
# Only takes a live `ctx`; a `FiniteDifferenceProbes` fallback is retried by `_maybe_repromote`.
function _refresh_or_rebuild_context(
    ctx::AbstractSensitivityContext, pf, data, ts::Int; kwargs...,
)
    _refresh_sensitivity_context!(ctx, data, ts) && return ctx
    return _newton_sensitivity_context(pf, data, ts; kwargs...)
end

# ∂Y/∂p of the from-side terms (t = p·cis(α)); Y_tt = yt is p-independent (see `_branch_terms`).
_branch_dY(d::ControlledBranch) = _branch_dY(d, d.current)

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
function _explicit_dSf(d::ControlledBranch, Vf::ComplexF64, Vt::ComplexF64)
    return _explicit_dSf(d, Vf, Vt, d.current)
end

function _explicit_dSf(d::ControlledBranch, Vf::ComplexF64, Vt::ComplexF64, p::Float64)
    dYff, dYft, _ = _branch_dY(d, p)
    return Vf * conj(dYff * Vf + dYft * Vt)
end

# Row convention: F[2b−1] active, F[2b] reactive balance at bus b (see `_update_residual_values!`).
# Returns `false` when no analytic form exists here; caller then falls back to the FD probe.
function _dF_dp!(
    rhs::Vector{Float64},
    d::ControlledBranch,
    ::ACPowerFlowResidual,
    data,
    ts::Int,
)
    fill!(rhs, 0.0)
    f, t = d.from_ix, d.to_ix
    Vf = _polar_bus_voltage(data, f, ts)
    Vt = _polar_bus_voltage(data, t, ts)
    _, _, dYtf = _branch_dY(d)
    # ∂S_i/∂p = V_i·conj(Σ_k ∂Y_ik/∂p·V_k); only Y_ff,Y_ft (row f) and Y_tf (row t) change.
    dSf = _explicit_dSf(d, Vf, Vt)
    dSt = Vt * conj(dYtf * Vf)
    @inbounds begin
        rhs[2 * f - 1] = real(dSf)
        rhs[2 * f] = imag(dSf)
        rhs[2 * t - 1] = real(dSt)
        rhs[2 * t] = imag(dSt)
    end
    return true
end

function _dF_dp!(
    rhs::Vector{Float64},
    d::Union{ControlledSwitchedShunt, ControlledFACTS},
    ::ACPowerFlowResidual,
    data,
    ts::Int,
)
    fill!(rhs, 0.0)
    b = d.bus_ix
    Vm = data.bus_magnitude[b, ts]
    # Constant-Z reactive withdrawal w enters Q_net as −w·Vm²; apply_parameter! sets ∂w/∂susc = −1,
    # so ∂Q_net/∂susc = +Vm² and ∂F[2b]/∂susc = −∂Q_net/∂susc = −Vm² (reactive row only).
    @inbounds rhs[2 * b] = -Vm^2
    return true
end

# Polar: x[2b−1] is Vm directly, so dVm/dp = −sol[2b−1] (dx/dp = −J⁻¹·∂F/∂p).
_dVm_from_sol(
    ::ACPowerFlowResidual,
    sol::AbstractVector{Float64},
    cbus::Int,
    data,
    ts::Int,
) =
    -sol[2 * cbus - 1]

function _linear_plant_sign(d, data, ts::Int, ctx::AbstractSensitivityContext)
    _context_alive(ctx, data, ts) || return 0.0, false
    _dF_dp!(ctx.rhs, d, ctx.residual, data, ts) || return 0.0, false
    return _quantity_sensitivity(regulated_quantity(d), d, ctx, data, ts)
end

function _quantity_sensitivity(
    ::BusVoltage,
    d,
    ctx::AbstractSensitivityContext,
    data,
    ts::Int,
)
    cbus = controlled_bus_ix(d)
    # Voltage is a free state only at PQ (PV/REF pin it), so dVm/dp = 0 there by construction —
    # matches the FD probe's behavior and freezes the device via the caller's gain floor.
    if data.bus_type[cbus, ts] != PSY.ACBusTypes.PQ
        return 0.0, true
    end
    copyto!(ctx.sol, ctx.rhs)
    _count_sensitivity_solve!(data, ts)
    solve!(ctx.lin_cache, ctx.sol)        # sol = J⁻¹·(∂F/∂p)
    return _dVm_from_sol(ctx.residual, ctx.sol, cbus, data, ts), true
end

function _quantity_sensitivity(
    q::Union{ReactivePowerFlow, ActivePowerFlow},
    d,
    ctx::AbstractSensitivityContext,
    data,
    ts::Int,
)
    copyto!(ctx.sol, ctx.rhs)
    _count_sensitivity_solve!(data, ts)
    solve!(ctx.lin_cache, ctx.sol)        # sol = J⁻¹·(∂F/∂p)
    return _flow_component(q, _dSf_dp(d, ctx.residual, ctx.sol, data, ts)), true
end

# G[i, j] = ∂V_i/∂p_j for the continuous voltage devices `devs`: one solve per device column,
# every device's regulated voltage read from that one solution (dx/dp = −J⁻¹·∂F/∂p). A device on a
# non-PQ bus has no free voltage there, so its row is zero.
function _continuous_sensitivity_matrix(
    ctx::AbstractSensitivityContext, devs::Vector{AbstractShuntControl}, data, ts::Int,
)::Matrix{Float64}
    n = length(devs)
    G = zeros(n, n)
    cbuses = [controlled_bus_ix(d) for d in devs]
    for j in 1:n
        _dF_dp!(ctx.rhs, devs[j], ctx.residual, data, ts) ||
            error("no analytic ∂F/∂p for continuous device \"$(devs[j].name)\"")
        copyto!(ctx.sol, ctx.rhs)
        _count_sensitivity_solve!(data, ts)
        solve!(ctx.lin_cache, ctx.sol)
        for i in 1:n
            cbus = cbuses[i]
            if data.bus_type[cbus, ts] == PSY.ACBusTypes.PQ
                G[i, j] = _dVm_from_sol(ctx.residual, ctx.sol, cbus, data, ts)
            end
        end
    end
    return G
end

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

# ∂S_f/∂p = ∂S_f/∂Y·dY/∂p (explicit) + Σ ∂S_f/∂x_b·dx_b/dp, with dx/dp = −sol.
function _dSf_dp(
    d::ControlledBranch,
    ::ACPowerFlowResidual,
    sol::Vector{Float64},
    data,
    ts::Int,
)
    f, t = d.from_ix, d.to_ix
    Vf = _polar_bus_voltage(data, f, ts)
    Vt = _polar_bus_voltage(data, t, ts)
    Yff, Yft, If = _from_side_terms(d, Vf, Vt)
    dθf, dθt, dVmf, dVmt = _flow_partials_polar(Vf, Vt, Yff, Yft, If)
    dS = _explicit_dSf(d, Vf, Vt)
    dS += _polar_bus_term(data.bus_type[f, ts], sol, f, dVmf, dθf)
    dS += _polar_bus_term(data.bus_type[t, ts], sol, t, dVmt, dθt)
    return ComplexF64(dS)
end

# Vm is a free state only at PQ; θ at PQ and PV; REF carries neither (see `update_state!`).
function _polar_bus_term(
    bt::PSY.ACBusTypes.Value, sol::Vector{Float64}, b::Int, cVm::ComplexF64, cθ::ComplexF64,
)
    if bt == PSY.ACBusTypes.PQ
        return -(cVm * sol[2 * b - 1] + cθ * sol[2 * b])
    elseif bt == PSY.ACBusTypes.PV
        return -(cθ * sol[2 * b])
    end
    return 0.0 + 0.0im
end

# ── Rectangular CI and MCPB ───────────────────────────────────────────────────────────────
# Shared primitive: ΔI_i = ∂(Y_bus_eff·V)_i/∂p, from which each formulation's rows follow.
# Power rows (polar, rect, MCPB PV) take V_i·conj(ΔI_i); MCPB current rows take −ΔI_i.

const _RectOrMixedResidual = Union{ACRectangularCIResidual, ACMixedCPBResidual}

# `Y_bus_eff` must be rebuilt fresh from `data` each refresh, not re-folded onto the old copy —
# tap/shunt moves edit the source Y-bus and withdrawals in place. The structure check catches a
# `fold_zip_constant_z!`-inserted diagonal a plain `nonzeros` copy would silently misalign; on
# mismatch, fall back to FD probes.
function _refresh_residual_setpoints!(r::_RectOrMixedResidual, data, ts::Int)::Bool
    Y = data.power_network_matrix.data
    if SparseArrays.getcolptr(r.Y_bus_eff) != SparseArrays.getcolptr(Y) ||
       SparseArrays.rowvals(r.Y_bus_eff) != SparseArrays.rowvals(Y)
        return false
    end
    SparseArrays.nonzeros(r.Y_bus_eff) .= ComplexF64.(SparseArrays.nonzeros(Y))
    fold_zip_constant_z!(r.Y_bus_eff, data, ts)
    return true
end

# Unlike `ACPowerFlowJacobian`, these cache `Y_bus_eff`-derived values at construction, so a
# tap/shunt move leaves them stale — rerun the constructor's population steps against the refresh.
function _refresh_jacobian_yb_caches!(J, data, r::ACRectangularCIResidual, ts::Int)
    @inbounds for i in eachindex(J.Y_diag)
        J.Y_diag[i] = r.Y_bus_eff[i, i]
    end
    return
end
function _refresh_jacobian_yb_caches!(J, data, r::ACMixedCPBResidual, ts::Int)
    @inbounds for i in eachindex(J.Y_diag)
        J.Y_diag[i] = r.Y_bus_eff[i, i]
    end
    _populate_mixed_constant_yb_blocks!(
        J.Jv, r.Y_bus_eff, r.bus_state_offset, view(data.bus_type, :, ts))
    @inbounds for p in eachindex(J.offdiag_pv_y)
        J.offdiag_pv_y[p] = r.Y_bus_eff[J.offdiag_pv_i[p], J.offdiag_pv_k[p]]
    end
    return
end

function _sensitivity_x0(r::ACRectangularCIResidual, data, ts::Int)
    x = zeros(length(r.Rv))
    rect_initial_state!(x, data, r.bus_state_offset, ts)
    return x
end
function _sensitivity_x0(r::ACMixedCPBResidual, data, ts::Int)
    x = zeros(length(r.Rv))
    mixed_initial_state!(x, data, r.bus_state_offset, ts)
    return x
end

_state_offset(r::_RectOrMixedResidual, i::Int) = Int(r.bus_state_offset[i])

# Use `e_state`/`f_state`, the values the Jacobian was built from, so ∂F/∂p and J stay
# consistent.
_bus_voltage(r::_RectOrMixedResidual, i::Int) = complex(r.e_state[i], r.f_state[i])

# ── ∂I/∂p, per device family ──────────────────────────────────────────────────────────────
# The buses a parameter move touches, each with its `ΔI`. Formulation-free: this is the
# physics of the device, not of the residual. Returns a tuple so it stays stack-allocated.

# `apply_parameter!` writes `bus_reactive_..._withdrawals += current − b`, so ∂β_Q/∂p = −1, and
# `fold_zip_constant_z!` folds that as `Y_bb += complex(β_P, −β_Q)` ⇒ ∂Y_bb/∂p = +j ⇒ ΔI = j·V.
_dI_dp(d::Union{ControlledSwitchedShunt, ControlledFACTS}, r::_RectOrMixedResidual) =
    ((d.bus_ix, im * _bus_voltage(r, d.bus_ix)),)

function _dI_dp(d::ControlledBranch, r::_RectOrMixedResidual)
    f, t = d.from_ix, d.to_ix
    Vf, Vt = _bus_voltage(r, f), _bus_voltage(r, t)
    dYff, dYft, dYtf = _branch_dY(d)
    return ((f, dYff * Vf + dYft * Vt), (t, dYtf * Vf))
end

# ── ΔI → residual rows, per formulation ───────────────────────────────────────────────────

# F = V·conj(I) − S_spec: ΔP in slot 0, ΔQ in slot 1. A PV bus's second row is the `|V|²`
# constraint, which carries no p dependence.
function _stamp_dI!(
    rhs::Vector{Float64},
    r::ACRectangularCIResidual,
    i::Int,
    dI::ComplexF64,
    bt::PSY.ACBusTypes.Value,
)
    off = _state_offset(r, i)
    dS = _bus_voltage(r, i) * conj(dI)
    @inbounds rhs[off] = real(dS)
    if bt == PSY.ACBusTypes.PV
        @inbounds rhs[off + 1] = 0.0
    else
        @inbounds rhs[off + 1] = imag(dS)
    end
    return
end

# MCPB mixes three row conventions (`_update_mixed_cpb_residual_values!`):
#   PQ  — divided current balance, IMAG-first (rows swap; (e, f) columns do not).
#   PV  — real-power balance + `|V|²` row (p-independent; reactive injection cannot move either).
#   REF — current balance, real-first.
function _stamp_dI!(
    rhs::Vector{Float64},
    r::ACMixedCPBResidual,
    i::Int,
    dI::ComplexF64,
    bt::PSY.ACBusTypes.Value,
)
    off = _state_offset(r, i)
    @inbounds if bt == PSY.ACBusTypes.PV
        rhs[off] = real(_bus_voltage(r, i) * conj(dI))
        rhs[off + 1] = 0.0
    elseif bt == PSY.ACBusTypes.PQ
        rhs[off] = -imag(dI)
        rhs[off + 1] = -real(dI)
    else
        rhs[off] = -real(dI)
        rhs[off + 1] = -imag(dI)
    end
    return
end

# One body for both formulations: the device supplies ΔI, the formulation supplies the stamp.
function _dF_dp!(
    rhs::Vector{Float64},
    d,
    r::_RectOrMixedResidual,
    data,
    ts::Int,
)
    fill!(rhs, 0.0)
    bus_types = view(data.bus_type, :, ts)
    for (i, dI) in _dI_dp(d, r)
        _stamp_dI!(rhs, r, i, dI, bus_types[i])
    end
    return true
end

# dVm/dp = (e·de/dp + f·df/dp)/Vm from |V|² = e²+f², with dx/dp = −sol. `V_FLOOR2` matches the
# residuals' own guard — never binds at a converged base.
function _dVm_from_sol(
    r::_RectOrMixedResidual,
    sol::AbstractVector{Float64},
    cbus::Int,
    data,
    ts::Int,
)
    off = _state_offset(r, cbus)
    e, f = r.e_state[cbus], r.f_state[cbus]
    Vm = sqrt(max(e^2 + f^2, V_FLOOR2))
    return -(e * sol[off] + f * sol[off + 1]) / Vm
end

function _sensitivity_residual_jacobian(::ACRectangularPowerFlow, data, ts::Int)
    residual = ACRectangularCIResidual(data, ts)
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACRectangularCIJacobian(data, residual, ts)
    J(data, ts)
    return residual, J
end

function _sensitivity_residual_jacobian(::ACMixedPowerFlow, data, ts::Int)
    residual = ACMixedCPBResidual(data, ts)
    x = _sensitivity_x0(residual, data, ts)
    residual(data, x, ts)
    J = ACMixedCPBJacobian(data, residual, ts)
    J(data, ts)
    return residual, J
end

# Rect/mixed: (e, f) are free states at PQ and PV; REF slots hold (P, Q), so its voltage is fixed.
function _dSf_dp(
    d::ControlledBranch, r::_RectOrMixedResidual, sol::Vector{Float64}, data, ts::Int,
)
    f, t = d.from_ix, d.to_ix
    Vf, Vt = ComplexF64(_bus_voltage(r, f)), ComplexF64(_bus_voltage(r, t))
    Yff, Yft, If = _from_side_terms(d, Vf, Vt)
    de_f, df_f, de_t, df_t = _flow_partials_rect(Vf, Yff, Yft, If)
    dS = _explicit_dSf(d, Vf, Vt)
    dS += _rect_bus_term(data.bus_type[f, ts], sol, _state_offset(r, f), de_f, df_f)
    dS += _rect_bus_term(data.bus_type[t, ts], sol, _state_offset(r, t), de_t, df_t)
    return ComplexF64(dS)
end

function _rect_bus_term(
    bt::PSY.ACBusTypes.Value, sol::Vector{Float64}, off::Int, ce::ComplexF64, cf::ComplexF64,
)
    if bt == PSY.ACBusTypes.REF
        return 0.0 + 0.0im
    end
    return -(ce * sol[off] + cf * sol[off + 1])
end

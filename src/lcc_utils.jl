"""
    _calculate_ϕ_lcc(α::Float64, I_dc::Float64, x_t::Float64, Vm::Float64) -> Float64

Compute the phase angle ϕ for LCC converter calculations.
"""
function _calculate_ϕ_lcc(
    t::Float64,
    α::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
)::Float64
    # Commutation drop x_t·|I_dc| always REDUCES the DC voltage on both sides, hence abs(I_dc).
    # The inverter passes I_dc = −i_dc, so the outer sign(I_dc) flips only the convention
    # (cos ϕ_i < 0 ⇒ cos ϕ_i = −(cos γ − commutation)); a signed I_dc in the drop term would
    # non-physically ADD it on the inverter. The inverter dP helpers carry this sign via −xtr_i.
    raw = sign(I_dc) * (cos(α) - (x_t * abs(I_dc)) / (sqrt(2) * Vm * t))
    if raw < -1.0 || raw > 1.0
        @warn "LCC ϕ argument outside [-1, 1] (got $raw); clamping. \
               Derivative formulas in lcc_utils.jl are singular on this boundary \
               and the analytic Jacobian disagrees with the residual past it — \
               Newton-Raphson may struggle. Check α, I_dc, x_t, t, Vm." maxlog = 5
    end
    return acos(clamp(raw, -1.0, 1.0))
end

"""
    _lcc_overlap(w, I_dc, x_t, α) -> NamedTuple

Commutation overlap of a converter with `w = V·t`. The overlap starts at `a = |α|` and stops at
`d = α + u`, with `cos d = cos a − √2·x_t·I_dc/w`. `d` stops at π (`full = true`). The reactive
power is `Q = √6/π·I_dc·w·M`, and `∂Q/∂α = √6/π·I_dc·w·sin α·cot_m`. `M` is the mean of the sine
over the overlap interval of the cosine, so it goes to `sin a` when `x_t` goes to 0. `Q` is odd in `w`,
so it stays smooth at an iterate with a negative tap. With `ε = √2·x_t·I_dc/|w|`, `ρ` is the
part of `ε` that the overlap covers when it stops at π. Without full overlap, `ρ = 1`. The
half-sum `m = (a + d)/2` and the difference `δ = d − a` keep the formulas free of cancellation.
"""
@inline function _lcc_overlap(w::Float64, I_dc::Float64, x_t::Float64, α::Float64)
    a = abs(rem2pi(α, RoundNearest))
    ε = sqrt(2) * x_t * I_dc / abs(w)
    h = sin(a / 2)^2 + ε / 2
    full = h >= 1.0
    if full
        d = Float64(π)
        ρ = (1.0 + cos(a)) / ε
    else
        d = 2.0 * asin(sqrt(h))
        ρ = 1.0
    end
    δ = d - a
    sin_m, cos_m = sincos((a + d) / 2)
    M, cot_m = 0.0, 0.0
    if !iszero(sin_m)
        # g = (δ − sin δ)/sin(δ/2). The series replaces the difference at a small overlap.
        if δ < 1e-2
            g = δ^2 / 3 * (1.0 - δ^2 / 120)
        else
            g = (δ - sin(δ)) / sin(δ / 2)
        end
        M = ρ * (cos(δ / 2) * sin_m + g / (4 * sin_m))
        cot_m = ρ * cos_m / sin_m
    end
    return (; M, cot_m, a, d, sin_m, δ, ε, full)
end

"""
    _calculate_Q_lcc(t, I_dc, x_t, Vm, α) -> Float64

Reactive power that a converter absorbs, `Q = |P|·tan ϕ_o` with the commutation overlap of
[`_lcc_overlap`](@ref). It is positive at the rectifier (`α`) and at the inverter (`α` is the
extinction angle).
"""
function _calculate_Q_lcc(
    t::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
    α::Float64,
)::Float64
    iszero(I_dc) && return 0.0
    return SQRT6_DIV_PI * I_dc * Vm * t * _lcc_overlap(Vm * t, I_dc, x_t, α).M
end

"""
    _calculate_y_lcc(t, I_dc, x_t, Vm, ϕ, α) -> ComplexF64

Admittance of an LCC converter: `conj(y)·Vm² = P + jQ`, with `P = Vm·t·√6/π·I_dc·cos ϕ` and `Q`
from [`_calculate_Q_lcc`](@ref).
"""
function _calculate_y_lcc(
    t::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
    ϕ::Float64,
    α::Float64,
)::ComplexF64
    P = Vm * t * SQRT6_DIV_PI * I_dc * cos(ϕ)
    return complex(P, -_calculate_Q_lcc(t, I_dc, x_t, Vm, α)) / Vm^2
end

"""
    _calculate_dP_dV_lcc(t, I_dc, x_t, Vm, ϕ) -> Float64

True-ϕ derivative of `P_lcc = Vm · t · √6/π · I_dc · cos(ϕ(Vm, t, α))` with
respect to `Vm`. Two regimes:

  * Interior (ϕ unclamped): `∂ϕ/∂Vm = -∂raw/∂Vm / sin(ϕ)` is nonzero; the
    `sin(ϕ)` factor from the chain rule cancels the `-sin(ϕ)` from
    differentiating `cos(ϕ)`, giving the second (chain) term below.
  * Clamp (sin(ϕ) ≈ 0, i.e. ϕ ∈ {0, π}): ϕ is locally pinned (`∂ϕ/∂x = 0`)
    and the residual sees only the leading `Vm · cos(ϕ)` dependence on
    `Vm`. The chain term must be dropped — otherwise the analytic Jacobian
    disagrees with the residual at the clamp.

Caller passes `I_dc > 0` and the side-specific ϕ. Rectifier: `phi_r`.
Inverter: `phi_i` (already encodes the sign convention via
`_calculate_ϕ_lcc(-I_dc, …)`; positive `I_dc` is still passed here).
"""
function _calculate_dP_dV_lcc(
    t::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
    ϕ::Float64,
)::Float64
    leading = t * SQRT6_DIV_PI * I_dc * cos(ϕ)
    sin(ϕ) < LCC_sinϕ_TOLERANCE && return leading  # clamped: ∂ϕ/∂Vm = 0
    return leading + SQRT6_DIV_PI * I_dc^2 * x_t / (sqrt(2) * Vm)
end

"""
    _calculate_dP_dt_lcc(t, I_dc, x_t, Vm, ϕ) -> Float64

True-ϕ derivative of `P_lcc` with respect to the transformer tap `t`. Same
two-regime structure as `_calculate_dP_dV_lcc`: chain term only when
unclamped (`sin(ϕ) ≥ LCC_sinϕ_TOLERANCE`); leading `Vm · cos(ϕ)` term
always present.
"""
function _calculate_dP_dt_lcc(
    t::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
    ϕ::Float64,
)::Float64
    leading = Vm * SQRT6_DIV_PI * I_dc * cos(ϕ)
    sin(ϕ) < LCC_sinϕ_TOLERANCE && return leading  # clamped: ∂ϕ/∂t = 0
    return leading + SQRT6_DIV_PI * I_dc^2 * x_t / (sqrt(2) * t)
end

"""
    _calculate_dP_dα_lcc(t, I_dc, Vm, α, ϕ) -> Float64

True-ϕ derivative of `P_lcc` with respect to the firing/extinction angle
`α`, rectifier sign convention. In the interior, `∂ϕ/∂α = sin(α)/sin(ϕ)`
and combines with the `-sin(ϕ)` from differentiating `cos(ϕ)` to give the
closed form below (no `sin(ϕ)` in the result). At the clamp, `∂ϕ/∂α = 0`
and the true derivative is zero. Inverter callers must negate the helper output (the inverter ϕ
convention flips `∂ϕ_i/∂α_i`).
"""
function _calculate_dP_dα_lcc(
    t::Float64,
    I_dc::Float64,
    Vm::Float64,
    α::Float64,
    ϕ::Float64,
)::Float64
    sin(ϕ) < LCC_sinϕ_TOLERANCE && return 0.0
    return -Vm * t * SQRT6_DIV_PI * I_dc * sin(α)
end

"""
    _calculate_dQ_lcc(t, I_dc, x_t, Vm, α) -> (dQ_dV, dQ_dt, dQ_dα)

First partials of [`_calculate_Q_lcc`](@ref). The two converters use the same formula.
"""
function _calculate_dQ_lcc(
    t::Float64,
    I_dc::Float64,
    x_t::Float64,
    Vm::Float64,
    α::Float64,
)
    w = Vm * t
    KI = SQRT6_DIV_PI * I_dc
    o = _lcc_overlap(w, I_dc, x_t, α)
    dQ_dw = KI * (2 * o.M - sin(o.d))
    return (t * dQ_dw, Vm * dQ_dw, KI * w * sin(α) * o.cot_m)
end

"""
    _d2P_lcc(V, t, α, I_dc, ϕ, σ) -> NamedTuple

Second partials of the LCC active-power contribution `P_s = K·I·V·t·cos ϕ_s`
with respect to `(V_s, t_s, α_s)`. `σ = +1` rectifier, `σ = -1` inverter; `ϕ`
is the side-specific phase angle (its `cos` carries the side sign).

Interior regime: `cos ϕ_r = cos α − β/(Vt)` (inverter: `−cos α + β/(Vt)`), so
`P_s` is linear in `V·t` with an α-dependent coefficient. Clamp regime
(`sin ϕ < LCC_sinϕ_TOLERANCE`): `cos ϕ` is pinned at ±1, locally constant, so
the mixed `V–t` partial `K·I·cos ϕ` is the only survivor and all α-partials
vanish — matching the clamp-guarded first-derivative helpers.
"""
function _d2P_lcc(
    V::Float64,
    t::Float64,
    α::Float64,
    I_dc::Float64,
    ϕ::Float64,
    σ::Int,
)
    KI = SQRT6_DIV_PI * I_dc
    if sin(ϕ) < LCC_sinϕ_TOLERANCE
        return (VV = 0.0, tt = 0.0, Vt = KI * cos(ϕ), Vα = 0.0, tα = 0.0, αα = 0.0)
    end
    cα = cos(α)
    sα = sin(α)
    return (
        VV = 0.0,
        tt = 0.0,
        Vt = σ * KI * cα,
        Vα = -σ * KI * t * sα,
        tα = -σ * KI * V * sα,
        αα = -σ * KI * V * t * cα,
    )
end

"""
    _d2Q_lcc(V, t, α, x_t, I_dc) -> NamedTuple

Second partials of [`_calculate_Q_lcc`](@ref) with respect to `(V_s, t_s, α_s)`. The two
converters use the same formula. With a full overlap (`d = π`), `d` is constant.
"""
function _d2Q_lcc(
    V::Float64,
    t::Float64,
    α::Float64,
    x_t::Float64,
    I_dc::Float64,
)
    w = V * t
    KI = SQRT6_DIV_PI * I_dc
    o = _lcc_overlap(w, I_dc, x_t, α)
    if iszero(o.sin_m)
        return (VV = 0.0, tt = 0.0, Vt = 0.0, Vα = 0.0, tα = 0.0, αα = 0.0)
    end
    sin_a, cos_a = sincos(o.a)
    sin_d, cos_d = sincos(o.d)
    Q_w = KI * (2 * o.M - sin_d)
    if o.full
        Q_ww = 2 * KI * o.M / w
        Q_wα = 2 * KI * sin(α) * o.cot_m
        Q_αα = -KI * w * sin(2 * o.a) / o.ε
    else
        Q_ww = KI * (2 * o.M - 2 * sin_d + o.ε * cos_d / sin_d) / w
        Q_wα = KI * sin(α) * (2 * o.cot_m - cos_d / sin_d)
        Q_αα = KI * w * (cos_a * o.cot_m - sin_a * cos(o.δ / 2) / (o.sin_m * sin_d))
    end
    return (
        VV = t^2 * Q_ww,
        tt = V^2 * Q_ww,
        Vt = Q_w + w * Q_ww,
        Vα = t * Q_wα,
        tα = V * Q_wα,
        αα = Q_αα,
    )
end

"""
    _update_ybus_lcc!(data, time_step)

Recompute `data.lcc.rectifier.phi`, `data.lcc.inverter.phi`, and
`data.lcc.branch_admittances` for each LCC at `time_step`. Reads `|V|` at each
AC terminal from `data.bus_magnitude` (the polar convention). The
`(e_state, f_state)` method below covers the rectangular CI case where
`|V_state| = sqrt(e² + f²)` is used instead. It is the magnitude of the state that the
residual evaluates.
"""
# Recompute the phi angles and equivalent branch admittances for a SINGLE LCC `i` given its two
# AC-terminal magnitudes. Shared by the all-LCC `_update_ybus_lcc!` methods and by the sequential
# converter sub-solve (which only changes one converter's state per Newton step, so updating all
# converters there would be wasted work).
@inline function _update_ybus_lcc_one!(
    data::PowerFlowData,
    time_step::Int,
    i::Int,
    Vm_fb::Float64,
    Vm_tb::Float64,
)
    data.lcc.rectifier.phi[i, time_step] = _calculate_ϕ_lcc(
        data.lcc.rectifier.tap[i, time_step],
        data.lcc.rectifier.thyristor_angle[i, time_step],
        data.lcc.i_dc[i, time_step],
        data.lcc.rectifier.transformer_reactance[i],
        Vm_fb,
    )
    data.lcc.inverter.phi[i, time_step] = _calculate_ϕ_lcc(
        data.lcc.inverter.tap[i, time_step],
        data.lcc.inverter.thyristor_angle[i, time_step],
        -data.lcc.i_dc[i, time_step],
        data.lcc.inverter.transformer_reactance[i],
        Vm_tb,
    )
    rectifier_admittance = _calculate_y_lcc(
        data.lcc.rectifier.tap[i, time_step],
        data.lcc.i_dc[i, time_step],
        data.lcc.rectifier.transformer_reactance[i],
        Vm_fb,
        data.lcc.rectifier.phi[i, time_step],
        data.lcc.rectifier.thyristor_angle[i, time_step],
    )
    inverter_admittance = _calculate_y_lcc(
        data.lcc.inverter.tap[i, time_step],
        data.lcc.i_dc[i, time_step],
        data.lcc.inverter.transformer_reactance[i],
        Vm_tb,
        data.lcc.inverter.phi[i, time_step],
        data.lcc.inverter.thyristor_angle[i, time_step],
    )
    data.lcc.branch_admittances[i] = (rectifier_admittance, inverter_admittance)
    return
end

function _update_ybus_lcc!(data::PowerFlowData, time_step::Int64)
    for (i, (fb, tb)) in enumerate(data.lcc.bus_indices)
        _update_ybus_lcc_one!(
            data, time_step, i,
            data.bus_magnitude[fb, time_step],
            data.bus_magnitude[tb, time_step],
        )
    end
    return
end

"""
    _update_ybus_lcc!(data, time_step, e_state, f_state)

Rectangular variant: reads `|V|` at each AC terminal from
`sqrt(e_state[i]^2 + f_state[i]^2)` so the LCC math stays consistent with the
rectangular CI residual / Jacobian (which operate on `(e, f)` instead of
`(|V|, θ)`).
"""
function _update_ybus_lcc!(
    data::PowerFlowData,
    time_step::Int64,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
)
    for (i, (fb, tb)) in enumerate(data.lcc.bus_indices)
        _update_ybus_lcc_one!(
            data, time_step, i,
            sqrt(e_state[fb]^2 + f_state[fb]^2),
            sqrt(e_state[tb]^2 + f_state[tb]^2),
        )
    end
    return
end

"""
    _set_lcc_tail_residuals!(F, data, base_offset, time_step) [polar]
    _set_lcc_tail_residuals!(F, data, base_offset, time_step, e_state, f_state) [rect]

Write the 4 LCC tail residual rows (P-setpoint, DC-line balance, two α
limit constraints) for each LCC into `F`, starting at slot
`base_offset + 1`. The i-th LCC occupies slots `base_offset + 4(i-1) + 1
.. base_offset + 4i`. The polar method reads `|V|` from
`data.bus_magnitude`; the rectangular method reads `sqrt(e² + f²)` from
the (e, f) state, the state that the residual evaluates. Mirrors the two-method layout of
[`_update_ybus_lcc!`](@ref).
"""
function _set_lcc_tail_residuals!(
    F::AbstractVector{Float64},
    data::PowerFlowData,
    base_offset::Int,
    time_step::Int,
)
    @inbounds for i in 1:size(data.lcc.p_set, 1)
        (fb, tb) = data.lcc.bus_indices[i]
        _write_lcc_tail!(
            F, data, base_offset, time_step, i, fb, tb,
            data.bus_magnitude[fb, time_step],
            data.bus_magnitude[tb, time_step],
        )
    end
    return
end

function _set_lcc_tail_residuals!(
    F::AbstractVector{Float64},
    data::PowerFlowData,
    base_offset::Int,
    time_step::Int,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
)
    @inbounds for i in 1:size(data.lcc.p_set, 1)
        (fb, tb) = data.lcc.bus_indices[i]
        Vm_fb = sqrt(e_state[fb]^2 + f_state[fb]^2)
        Vm_tb = sqrt(e_state[tb]^2 + f_state[tb]^2)
        _write_lcc_tail!(F, data, base_offset, time_step, i, fb, tb, Vm_fb, Vm_tb)
    end
    return
end

"""
    _lcc_ac_active_powers(data, i, time_step, Vm_fb, Vm_tb) -> (P_lcc_from, P_lcc_to)

AC-side active power at LCC `i`'s two converter terminals, each signed as power flowing from
that AC bus INTO the DC link (rectifier `> 0` draws, inverter `< 0` receives), so the DC-line
balance reads `P_lcc_from + P_lcc_to = R·i_dc²`. Reads the tap/ϕ/i_dc state off `data.lcc`
(refreshed from the iterate earlier in `_update_residual_values!`). Shared by the LCC tail
residual and the area-interchange DC-tie residual so both evaluate the exact same expression.
"""
function _lcc_ac_active_powers(
    data::PowerFlowData,
    i::Int,
    time_step::Int,
    Vm_fb::Float64,
    Vm_tb::Float64,
)
    tap_r = data.lcc.rectifier.tap[i, time_step]
    tap_i = data.lcc.inverter.tap[i, time_step]
    phi_r = data.lcc.rectifier.phi[i, time_step]
    phi_i = data.lcc.inverter.phi[i, time_step]
    i_dc = data.lcc.i_dc[i, time_step]
    P_lcc_from = Vm_fb * tap_r * SQRT6_DIV_PI * i_dc * cos(phi_r)
    P_lcc_to = Vm_tb * tap_i * SQRT6_DIV_PI * i_dc * cos(phi_i)
    return (P_lcc_from, P_lcc_to)
end

"""
    _write_lcc_tail!(F, data, base_offset, time_step, i, fb, tb, Vm_fb, Vm_tb)

Write LCC `i`'s four tail residual rows (P-setpoint, DC-line balance, rectifier α-limit,
inverter α-limit) into `F`.
"""
@inline function _write_lcc_tail!(
    F::AbstractVector{Float64},
    data::PowerFlowData,
    base_offset::Int,
    time_step::Int,
    i::Int,
    fb::Int,
    tb::Int,
    Vm_fb::Float64,
    Vm_tb::Float64,
)
    offset_lcc = base_offset + (i - 1) * 4
    tap_r = data.lcc.rectifier.tap[i, time_step]
    tap_i = data.lcc.inverter.tap[i, time_step]
    i_dc = data.lcc.i_dc[i, time_step]
    (P_lcc_from, P_lcc_to) = _lcc_ac_active_powers(data, i, time_step, Vm_fb, Vm_tb)
    if iszero(i_dc)
        # 0-current converter (0-MW transfer setpoint): P_lcc ≡ 0, so the
        # P-setpoint and DC-line-balance equations are vacuous (0 = 0) and the
        # tap states are unconstrained. Pin the taps to their scheduled setting
        # instead so the converter's Jacobian block stays nonsingular. The
        # matching Jacobian assemblies write identity rows for these two slots.
        F[offset_lcc + 1] = tap_r - data.lcc.rectifier.tap_setpoint[i]
        F[offset_lcc + 2] = tap_i - data.lcc.inverter.tap_setpoint[i]
    else
        F[offset_lcc + 1] = if data.lcc.setpoint_at_rectifier[i]
            P_lcc_from - data.lcc.p_set[i, time_step]
        else
            -P_lcc_to - data.lcc.p_set[i, time_step]
        end
        F[offset_lcc + 2] =
            P_lcc_from + P_lcc_to - data.lcc.dc_line_resistance[i] * i_dc^2
    end
    F[offset_lcc + 3] =
        data.lcc.rectifier.thyristor_angle[i, time_step] -
        data.lcc.rectifier.thyristor_angle_setpoint[i, time_step]
    F[offset_lcc + 4] =
        data.lcc.inverter.thyristor_angle[i, time_step] -
        data.lcc.inverter.thyristor_angle_setpoint[i, time_step]
    return
end

"""
    _lcc_jacobian_scalars(data, i, time_step, Vm_fb, Vm_tb)

Precompute the scalar coefficients used by both the polar and the
rectangular LCC Jacobian assembly for LCC `i` at `time_step`. `Vm_fb` /
`Vm_tb` are the AC-side voltage magnitudes — polar reads them from
`data.bus_magnitude`; rectangular computes `sqrt(e² + f²)` from state.

The returned NamedTuple includes the tail-row × {tail-column, bus-V}
entries that are shared between formulations. These are computed via the
true-ϕ helpers (`_calculate_dP_dt_lcc`, `_calculate_dP_dα_lcc`,
`_calculate_dP_dV_lcc`), which apply the `sin(ϕ) → 0` boundary guard: in
the interior the algebraic identity makes the result equal to the
α-approximation form, and at the clamp the guard correctly drops the
chain term so the Jacobian matches the residual (which sees `∂ϕ/∂x = 0`
at the clamp).

The P-setpoint row `F_t_fb` depends on the rectifier-side state
(`V_fb, tap_r, α_r`) when `data.lcc.setpoint_at_rectifier[i]` and on the
inverter-side state (`V_tb, tap_i, α_i`) otherwise; the helper branches
on that flag and zeroes the inactive side so each assembly writes its
`F_t_fb` slots unconditionally.
"""
function _lcc_jacobian_scalars(
    data::PowerFlowData,
    i::Int,
    time_step::Int,
    Vm_fb::Float64,
    Vm_tb::Float64,
)
    i_dc = max(data.lcc.i_dc[i, time_step], 1e-9)
    setpoint_at_rect = data.lcc.setpoint_at_rectifier[i]
    tap_r = data.lcc.rectifier.tap[i, time_step]
    tap_i = data.lcc.inverter.tap[i, time_step]
    alpha_r = data.lcc.rectifier.thyristor_angle[i, time_step]
    alpha_i = data.lcc.inverter.thyristor_angle[i, time_step]
    phi_r = data.lcc.rectifier.phi[i, time_step]
    phi_i = data.lcc.inverter.phi[i, time_step]
    xtr_r = data.lcc.rectifier.transformer_reactance[i]
    xtr_i = data.lcc.inverter.transformer_reactance[i]
    # The inverter ϕ subtracts the commutation drop (cos ϕ_i = −(cos γ − comm)),
    # so ∂ϕ_i/∂{V,t} — and every commutation-chain term in the true-ϕ dP helpers — has
    # the opposite sign to the rectifier form the helpers assume. Each such term is linear
    # in x_t and x_t is absent from the leading/α terms, so passing −xtr_i flips exactly the
    # commutation-chain terms and nothing else.
    xtr_i_deriv = -xtr_i
    cos_alpha_r = cos(alpha_r)
    sin_alpha_r = sin(alpha_r)
    cos_alpha_i = cos(alpha_i)
    sin_alpha_i = sin(alpha_i)
    common_fb = Vm_fb * SQRT6_DIV_PI * i_dc
    common_tb = Vm_tb * SQRT6_DIV_PI * (-i_dc)
    common_tap_r = tap_r * SQRT6_DIV_PI * i_dc * cos_alpha_r
    common_tap_i = tap_i * SQRT6_DIV_PI * (-i_dc) * cos_alpha_i
    common_alpha_r = -common_fb * tap_r * sin_alpha_r
    common_alpha_i = -common_tb * tap_i * sin_alpha_i
    # True-ϕ derivatives of P_lcc_{from, to} for the tail × tail block. Inverter uses
    # xtr_i_deriv (= −xtr_i) so the commutation-chain term carries the inverter sign; the
    # leading `cos ϕ_i` term is x_t-free and stays correct (cos ϕ_i < 0). ∂P_lcc_to/∂α_i is
    # x_t-free too; its ϕ_i-convention sign flip is handled by negating the α helper below.
    dP_dV_fb = _calculate_dP_dV_lcc(tap_r, i_dc, xtr_r, Vm_fb, phi_r)
    dP_dV_tb = _calculate_dP_dV_lcc(tap_i, i_dc, xtr_i_deriv, Vm_tb, phi_i)
    dP_dt_fb = _calculate_dP_dt_lcc(tap_r, i_dc, xtr_r, Vm_fb, phi_r)
    dP_dt_tb = _calculate_dP_dt_lcc(tap_i, i_dc, xtr_i_deriv, Vm_tb, phi_i)
    dP_dα_fb = _calculate_dP_dα_lcc(tap_r, i_dc, Vm_fb, alpha_r, phi_r)
    # Negated: inverter ϕ_i ≈ π − α_i flips ∂ϕ_i/∂α_i vs the helper's rectifier form (see above).
    dP_dα_tb = -_calculate_dP_dα_lcc(tap_i, i_dc, Vm_tb, alpha_i, phi_i)
    (dQ_dV_fb, dQ_dt_fb, dQ_dα_fb) =
        _calculate_dQ_lcc(tap_r, i_dc, xtr_r, Vm_fb, alpha_r)
    (dQ_dV_tb, dQ_dt_tb, dQ_dα_tb) =
        _calculate_dQ_lcc(tap_i, i_dc, xtr_i, Vm_tb, alpha_i)
    return (
        i_dc = i_dc,
        tap_r = tap_r,
        tap_i = tap_i,
        cos_alpha_r = cos_alpha_r,
        sin_alpha_r = sin_alpha_r,
        cos_alpha_i = cos_alpha_i,
        sin_alpha_i = sin_alpha_i,
        common_fb = common_fb,
        common_tb = common_tb,
        common_tap_r = common_tap_r,
        common_tap_i = common_tap_i,
        common_alpha_r = common_alpha_r,
        common_alpha_i = common_alpha_i,
        # Side-specific dP/dx helpers (true-ϕ, with sin(ϕ) → 0 clamp guard
        # where applicable). Exposed so polar's bus-row entries — and
        # rect's tail × bus chain rules — can read pre-computed values
        # instead of re-calling the helpers.
        dP_dV_fb = dP_dV_fb,
        dP_dV_tb = dP_dV_tb,
        dP_dt_fb = dP_dt_fb,
        dP_dt_tb = dP_dt_tb,
        dP_dα_fb = dP_dα_fb,
        dP_dα_tb = dP_dα_tb,
        dQ_dV_fb = dQ_dV_fb,
        dQ_dV_tb = dQ_dV_tb,
        dQ_dt_fb = dQ_dt_fb,
        dQ_dt_tb = dQ_dt_tb,
        dQ_dα_fb = dQ_dα_fb,
        dQ_dα_tb = dQ_dα_tb,
        # Tail-row × tail-column / × bus-V block. The DC-line-balance row
        # F_t_tb = P_lcc_from + P_lcc_to − R·I_dc² depends on both sides, so
        # its entries are unconditional.
        d_Ft_tb_d_tap_r = dP_dt_fb,
        d_Ft_tb_d_tap_i = dP_dt_tb,
        d_Ft_tb_d_alpha_r = dP_dα_fb,
        d_Ft_tb_d_alpha_i = dP_dα_tb,
        # The P-setpoint row F_t_fb switches sides with the set point location:
        #   setpoint_at_rectifier:  F_t_fb = P_lcc_from − P_set  → (V_fb, tap_r, α_r)
        #   otherwise:              F_t_fb = −P_lcc_to  − P_set  → (V_tb, tap_i, α_i)
        # Both sides are exposed; the inactive side is zeroed so each assembly
        # can write every slot unconditionally and reset stale values on reuse.
        # The inverter-side entries negate the dP/dx derivatives because the
        # residual carries −P_lcc_to (dP_dα_tb is already sign-corrected above).
        d_Ft_fb_d_V_fb = setpoint_at_rect ? dP_dV_fb : 0.0,
        d_Ft_fb_d_tap_r = setpoint_at_rect ? dP_dt_fb : 0.0,
        d_Ft_fb_d_alpha_r = setpoint_at_rect ? dP_dα_fb : 0.0,
        d_Ft_fb_d_V_tb = setpoint_at_rect ? 0.0 : -dP_dV_tb,
        d_Ft_fb_d_tap_i = setpoint_at_rect ? 0.0 : -dP_dt_tb,
        d_Ft_fb_d_alpha_i = setpoint_at_rect ? 0.0 : -dP_dα_tb,
    )
end

"""
    _lcc_tail_jacobian_block(data, i, time_step, Vm_fb, Vm_tb) -> Matrix{Float64}

The 4×4 Jacobian of LCC `i`'s four tail residual rows (P-setpoint, DC-line balance, rectifier
α-limit, inverter α-limit; see [`_write_lcc_tail!`](@ref)) with respect to its four tail states
`[tap_r, tap_i, α_r, α_i]`, at fixed AC terminal magnitudes `Vm_fb`/`Vm_tb`. Used by the sequential
fast-decoupled LCC sub-solve ([`_fd_converter_substep!`](@ref)) to drive the converter control
equations to zero given the AC voltages — it is the tail×tail diagonal block of the unified
Jacobian. Requires `data.lcc.*.phi` to be current (call [`_update_ybus_lcc!`](@ref) first). The
zero-DC-current case (`i_dc == 0`) returns the identity, matching the tap-pinning branch of
`_write_lcc_tail!`.
"""
function _lcc_tail_jacobian_block(
    data::PowerFlowData,
    i::Int,
    time_step::Int,
    Vm_fb::Float64,
    Vm_tb::Float64,
)
    if iszero(data.lcc.i_dc[i, time_step])
        # 0-current converter: F = [tap_r - setpoint, tap_i - setpoint, α_r - min, α_i - min].
        return Matrix{Float64}(LinearAlgebra.I, 4, 4)
    end
    J = zeros(Float64, 4, 4)
    s = _lcc_jacobian_scalars(data, i, time_step, Vm_fb, Vm_tb)
    # Columns: 1 = tap_r, 2 = tap_i, 3 = α_r, 4 = α_i.
    # Row 1: P-setpoint (only the set-point side is non-zero; the scalars zero the inactive side).
    J[1, 1] = s.d_Ft_fb_d_tap_r
    J[1, 2] = s.d_Ft_fb_d_tap_i
    J[1, 3] = s.d_Ft_fb_d_alpha_r
    J[1, 4] = s.d_Ft_fb_d_alpha_i
    # Row 2: DC-line balance (P_lcc_from + P_lcc_to − R·I_dc²) — depends on both sides.
    J[2, 1] = s.d_Ft_tb_d_tap_r
    J[2, 2] = s.d_Ft_tb_d_tap_i
    J[2, 3] = s.d_Ft_tb_d_alpha_r
    J[2, 4] = s.d_Ft_tb_d_alpha_i
    # Rows 3,4: α-limit rows (α − α_min) — identity in the α columns.
    J[3, 3] = 1.0
    J[4, 4] = 1.0
    return J
end

"""
    _fd_converter_substep!(data, time_step; max_iter=20, tol=1e-10) -> Float64

Sequential AC–DC converter sub-solve for the fast-decoupled (`FDDecoupled`) path: holding the AC bus
voltages in `data.bus_magnitude` FIXED, Newton-iterate each LCC's four tail states
`[tap_r, tap_i, α_r, α_i]` until its four control residuals (P-setpoint, DC-line balance, α limits;
[`_write_lcc_tail!`](@ref)) fall below `tol`, refreshing `data.lcc.branch_admittances` via
[`_update_ybus_lcc!`](@ref) so the converter's equivalent injection at the AC terminals is current.
Each LCC is an independent 4×4 solve. Returns the final ‖tail residual‖∞ across all LCCs. This is
the per-AC-iteration converter solve of the sequential AC–DC method: given V it produces the DC
boundary conditions the AC half-steps then balance. The caller must copy the updated `data.lcc.*`
states back into the state vector's trailing slots before the next residual evaluation (the residual
reads those states from `x`).
"""
function _fd_converter_substep!(
    data::PowerFlowData,
    time_step::Int;
    max_iter::Int = 20,
    tol::Float64 = 1e-10,
)
    n = size(data.lcc.p_set, 1)
    worst = 0.0
    # `_write_lcc_tail!` writes LCC `i`'s 4 rows at the GLOBAL offset `(i-1)*4`, so `F` spans all
    # converters; the per-LCC Newton reads its own 4-row block.
    F = zeros(Float64, 4 * n)
    for i in 1:n
        (fb, tb) = data.lcc.bus_indices[i]
        Vm_fb = data.bus_magnitude[fb, time_step]
        Vm_tb = data.bus_magnitude[tb, time_step]
        off = 4 * (i - 1)
        resid_i = Inf
        for _ in 1:max_iter
            # Only converter `i`'s state changes here, so refresh just its phi/admittances.
            _update_ybus_lcc_one!(data, time_step, i, Vm_fb, Vm_tb)
            _write_lcc_tail!(F, data, 0, time_step, i, fb, tb, Vm_fb, Vm_tb)
            Fi = view(F, (off + 1):(off + 4))
            resid_i = norm(Fi, Inf)
            resid_i < tol && break
            J = _lcc_tail_jacobian_block(data, i, time_step, Vm_fb, Vm_tb)
            Δ = J \ (-Fi)
            data.lcc.rectifier.tap[i, time_step] += Δ[1]
            data.lcc.inverter.tap[i, time_step] += Δ[2]
            data.lcc.rectifier.thyristor_angle[i, time_step] += Δ[3]
            data.lcc.inverter.thyristor_angle[i, time_step] += Δ[4]
        end
        _update_ybus_lcc_one!(data, time_step, i, Vm_fb, Vm_tb)  # final converged converter state
        worst = max(worst, resid_i)
    end
    return worst
end

"""
    _write_lcc_state_to_x!(x, data, time_step)

Copy the per-LCC converter states (`tap_r, tap_i, α_r, α_i`) from `data.lcc.*` into the trailing
`4·n_lcc` slots of the state vector `x` — the inverse of the read the residual functor performs.
Used by the sequential converter sub-solve so `x` stays consistent with the freshly-solved
converter state before the next residual evaluation.
"""
function _write_lcc_state_to_x!(
    x::AbstractVector{Float64},
    data::PowerFlowData,
    time_step::Int,
)
    n = size(data.lcc.p_set, 1)
    # The LCC tail is anchored at 2·nbus in the [buses | LCC | VSC | area] layout, NOT the last
    # 4·n slots: a VSC and/or area tail can follow it. Mirrors the residual's read offset
    # (ac_power_flow_residual.jl: `lcc_end - 4·num_lcc` with `lcc_end = 2·nbus + 4·num_lcc`).
    base = 2 * size(data.bus_type, 1)
    @inbounds for i in 1:n
        off = base + 4 * (i - 1)
        x[off + 1] = data.lcc.rectifier.tap[i, time_step]
        x[off + 2] = data.lcc.inverter.tap[i, time_step]
        x[off + 3] = data.lcc.rectifier.thyristor_angle[i, time_step]
        x[off + 4] = data.lcc.inverter.thyristor_angle[i, time_step]
    end
    return
end

"""
Initialize the `arcs`, `names` and `bus_indices` fields of the LCCParameters structure in the PowerFlowData.
"""
function initialize_LCC_arcs_and_buses!(
    data::PowerFlowData,
    lccs::Vector{PSY.TwoTerminalLCCLine},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    lcc_arcs = PSY.get_arc.(lccs)
    nrd = get_network_reduction_data(data)
    data.lcc.names .= PSY.get_name.(lccs)
    for (i, arc) in enumerate(lcc_arcs)
        data.lcc.arcs[i] = PNM.get_arc_tuple(arc, nrd)
        data.lcc.bus_indices[i] = (
            _get_bus_ix(
                bus_lookup,
                reverse_bus_search_map,
                PSY.get_number(PSY.get_from(arc)),
            ),
            _get_bus_ix(
                bus_lookup,
                reverse_bus_search_map,
                PSY.get_number(PSY.get_to(arc)),
            ),
        )
    end
    return
end

function initialize_LCCParameters!(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    sys::PSY.System,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
)
    lccs = collect(
        PSY.get_available_components(
            x -> x.arc.from.number ∉ removed_buses && x.arc.to.number ∉ removed_buses,
            PSY.TwoTerminalLCCLine,
            sys,
        ),
    )
    isempty(lccs) && return

    initialize_LCC_arcs_and_buses!(data, lccs, bus_lookup, reverse_bus_search_map)

    base_power = PSY.get_base_power(sys, u"NU")
    for (i, lcc_branch) in enumerate(lccs)
        (P_from_to, P_to_from) = _lcc_scheduled_flows(lcc_branch, base_power)
        data.lcc.arc_active_power_flow_from_to[i, :] .= P_from_to
        data.lcc.arc_active_power_flow_to_from[i, :] .= P_to_from
    end
    return
end

# Terminal powers are withdrawals (positive = absorbed).
function _lcc_terminal_powers(setpoint_at_rectifier::Bool, p_set::Float64, R::Float64,
    I::Float64)
    if setpoint_at_rectifier
        return (p_set, R * I^2 - p_set)
    end
    return (p_set + R * I^2, -p_set)
end

function _lcc_terminal_powers(lcc::LCCParameters, l::Int, time_step::Int)
    return _lcc_terminal_powers(lcc.setpoint_at_rectifier[l], lcc.p_set[l, time_step],
        lcc.dc_line_resistance[l], lcc.i_dc[l, time_step])
end

# The DC formulations hold an LCC at the schedule the AC model solves to. Losses are the
# R·i_dc² of the DC line and the commutation resistances only, as in AC; neither model uses the
# LCC `loss` curve.
function _lcc_scheduled_flows(lcc::PSY.TwoTerminalLCCLine, base_power::Float64)
    (at_rectifier, p_set, i_dc, r_total) = _lcc_schedule(lcc, base_power)
    return _lcc_terminal_powers(at_rectifier, p_set, r_total, i_dc)
end

"""
    _lcc_order(lcc, base_power) -> LCCOrder

The order of `lcc` and its DC resistances, per unit on `scheduled_dc_voltage` and `base_power`.

  - POWER mode (PSS/E MDC=1): `|SETVL|` is the DC power at the rectifier when SETVL ≥ 0, else at
    the inverter.
  - CURRENT mode (MDC=2): the setpoint is the DC current.
  - A BLOCKED line transfers no power.
"""
function _lcc_order(lcc::PSY.TwoTerminalLCCLine, base_power::Float64)
    vdc = PSY.get_scheduled_dc_voltage(lcc)
    rcomp = _lcc_ohm_to_pu(PSY.get_compounding_resistance(lcc), vdc, base_power)
    rdc = _lcc_ohm_to_pu(PSY.get_r(lcc), vdc, base_power)
    # `N` bridges in series drop `2·N·Rc·I` volts.
    rc_r =
        2 * PSY.get_rectifier_bridges(lcc) *
        _lcc_ohm_to_pu(PSY.get_rectifier_rc(lcc), vdc, base_power)
    rc_i =
        2 * PSY.get_inverter_bridges(lcc) *
        _lcc_ohm_to_pu(PSY.get_inverter_rc(lcc), vdc, base_power)
    name = PSY.get_name(lcc)
    mode = PSY.get_control_mode(lcc)
    current_control = true
    at_rectifier = true
    value = 0.0
    if mode == PSY.LCCControlMode.POWER
        setpoint = _required_setpoint(
            PSY.get_power_transfer_setpoint(lcc, u"SU"), lcc, :power_transfer_setpoint,
        )
        current_control = false
        at_rectifier = setpoint >= 0.0
        value = abs(setpoint)
    elseif mode == PSY.LCCControlMode.CURRENT
        current = _required_setpoint(
            PSY.get_current_transfer_setpoint(lcc), lcc, :current_transfer_setpoint,
        )
        value = abs(current) * vdc / base_power
    end
    return LCCOrder(name, current_control, at_rectifier, value, rdc, rcomp, rc_r, rc_i)
end

"""
    _lcc_operating_point(order, v0, r_drop) -> (p_set, i_dc)

The solver values of `order` when the DC voltage at the inverter terminal is `v0 −
r_drop·I`. The schedule is `v0 = 1` with the compounding resistance. `p_set` is the AC-side
power of the converter that has the set point, so it includes the loss in its commutation
resistance.
"""
function _lcc_operating_point(o::LCCOrder, v0::Float64, r_drop::Float64)
    (r, rc) = _lcc_side_resistances(o, r_drop)
    if o.current_control
        return (v0 * o.value + (r + rc) * o.value^2, o.value)
    end
    v0 > 0.0 || error(
        "LCC \"$(o.name)\": the DC voltage is $v0 p.u. and must be positive. Check the \
        voltage, tap, and angle of the inverter.",
    )
    i_dc = _lcc_i_dc_from_p_set(r / v0, o.value / v0, o.name)
    return (o.value + rc * i_dc^2, i_dc)
end

# `r·I` is the rise of the voltage at the set-point side with the current. `rc` is the commutation
# resistance of that side, with its sign.
function _lcc_side_resistances(o::LCCOrder, r_drop::Float64)
    if o.at_rectifier
        return (o.line_resistance - r_drop, o.rectifier_resistance)
    end
    return (-r_drop, -o.inverter_resistance)
end

# `true` when `_lcc_operating_point` has a real current at the voltage `v0`.
function _lcc_has_current(o::LCCOrder, v0::Float64, r_drop::Float64)
    r = first(_lcc_side_resistances(o, r_drop))
    return v0 > 0.0 && (o.current_control || 1.0 + 4.0 * (r / v0) * (o.value / v0) >= 0.0)
end

"""
    _lcc_schedule(lcc, base_power) -> (at_rectifier, p_set, i_dc, r_total)

Map the setpoint of `lcc` to the solver values. The inverter holds the compounded voltage at its
schedule, `Vdi = 1 − rcomp·I`, so `Vdr = 1 + (rdc − rcomp)·I`. `r_total` is the DC line resistance
plus the commutation resistances of the two converters.
"""
function _lcc_schedule(lcc::PSY.TwoTerminalLCCLine, base_power::Float64)
    o = _lcc_order(lcc, base_power)
    (p_set, i_dc) = _lcc_operating_point(o, 1.0, o.compounding_resistance)
    r_total = o.line_resistance + o.rectifier_resistance + o.inverter_resistance
    return (o.at_rectifier, p_set, i_dc, r_total)
end

"""
    _lcc_i_dc_from_p_set(r, p, name) -> Float64

DC current of the LCC `name` that transfers the DC power `p` at a terminal voltage `1 + r·I`: the
root of `r·I² + I − p = 0` that goes to `p` when `r` goes to 0. `r` can be negative or zero.
"""
function _lcc_i_dc_from_p_set(r::Float64, p::Float64, name::String)
    discriminant = 1.0 + 4.0 * r * p
    if discriminant < 0.0
        error(
            "TwoTerminalLCCLine $name cannot transfer its power setpoint: no DC current gives " *
            "$p p.u. at the DC voltage 1 + ($r)·I p.u. Check the power setpoint, the " *
            "scheduled DC voltage and the compounding resistance.",
        )
    end
    return 2.0 * p / (1.0 + sqrt(discriminant))
end

# The solver has one bridge equation per converter, per unit on the scheduled DC voltage:
# `Vd = V·t·(√6/π)·cos α - (√3/π)·x·I`. The equation of `N` series bridges in volts is
# `Vd = N·((3√2/π)·E·cos α - (3/π)·Xc·I)` with `E = V·base_voltage·ratio/TAP`. The two factors
# below make them equal.
_lcc_tap_base(bridges::Int, base_kv::Float64, ratio::Float64, vdc_kv::Float64) =
    sqrt(3) * bridges * base_kv * ratio / vdc_kv

_lcc_commutation_reactance(
    xc_ohm::Float64, bridges::Int, vdc_kv::Float64, base_mva::Float64,
) = sqrt(3) * bridges * _lcc_ohm_to_pu(xc_ohm, vdc_kv, base_mva)

# DC voltage of a converter at the angle `α`, without its commutation resistance.
_lcc_dc_voltage(vm::Float64, tap::Float64, α::Float64, x_t::Float64, i_dc::Float64) =
    SQRT6_DIV_PI * (vm * tap * cos(α) - x_t * i_dc / sqrt(2))

# `true` when the rectifier of LCC `i` gives the voltage for the current `i_dc` and the power `p_set`,
# at its largest tap ratio and minimum angle.
function _rectifier_supplies(
    data::ACPowerFlowData, i::Int, p_set::Float64, i_dc::Float64, ts::Int,
)::Bool
    rec = data.lcc.rectifier
    # Without transformer data there is no tap range, so there is no voltage limit.
    iszero(rec.tap_base[i]) && return true
    p_r = first(
        _lcc_terminal_powers(
            data.lcc.order[i].at_rectifier, p_set, data.lcc.dc_line_resistance[i], i_dc,
        ))
    v_max = _lcc_dc_voltage(
        _lcc_start_magnitude(data, rec.bus[i], ts), rec.max_tap[i],
        rec.min_thyristor_angle[i], rec.transformer_reactance[i], i_dc)
    return p_r <= v_max * i_dc
end

"""
    _set_lcc_operating_point!(data, ts)

Set `p_set` and `i_dc` of each LCC for the DC voltage that the converter limits allow. The
order does not change.

  - The scheduled voltage is above the voltage at the minimum angle and the smallest tap setting:
    the DC voltage falls to that value.
  - The inverter angle is fixed (`γ_max = γ_min`) and the scheduled voltage is below the voltage at
    the largest tap setting: the DC voltage rises to that value. An angle with a range holds the
    schedule, also above its maximum.

  - The rectifier cannot supply the voltage at its minimum angle and smallest tap setting: the DC
    voltage falls to the value that the rectifier gives. When no current transfers the order then,
    the schedule stays.

The function uses the start voltages of time step `ts`. The solve does not update `p_set` and
`i_dc`.
"""
function _set_lcc_operating_point!(data::ACPowerFlowData, ts::Int)
    rec = data.lcc.rectifier
    inv = data.lcc.inverter
    for (i, o) in enumerate(data.lcc.order)
        (p_set, i_dc) = _lcc_operating_point(o, 1.0, o.compounding_resistance)
        x_i = inv.transformer_reactance[i]
        vm_i = _lcc_start_magnitude(data, inv.bus[i], ts)
        # The inverter voltage at a limit is `v0 − k·I`, the schedule `1 − (rcomp + R_c)·I`.
        k = SQRT6_DIV_PI * x_i / sqrt(2)
        drop = (o.compounding_resistance + o.inverter_resistance) * i_dc
        schedule = 1.0 - drop + k * i_dc
        v0 = min(
            schedule,
            _lcc_dc_voltage(
                vm_i, inv.max_tap[i], inv.min_thyristor_angle[i], x_i, 0.0),
        )
        if inv.max_thyristor_angle[i] <= inv.min_thyristor_angle[i]
            v0 = max(
                v0,
                _lcc_dc_voltage(
                    vm_i, inv.min_tap[i], inv.max_thyristor_angle[i], x_i, 0.0),
            )
        end
        if v0 != schedule && _lcc_has_current(o, v0, k - o.inverter_resistance)
            (p_new, i_new) = _lcc_operating_point(o, v0, k - o.inverter_resistance)
            if v0 < schedule || _rectifier_supplies(data, i, p_new, i_new, ts)
                (p_set, i_dc) = (p_new, i_new)
            end
        end
        if !_rectifier_supplies(data, i, p_set, i_dc, ts)
            # The rectifier voltage at its limit is `v_r − k_r·I`, and the line takes `R·I` of it.
            v_r = _lcc_dc_voltage(
                _lcc_start_magnitude(data, rec.bus[i], ts), rec.max_tap[i],
                rec.min_thyristor_angle[i], rec.transformer_reactance[i], 0.0)
            r_drop =
                SQRT6_DIV_PI * rec.transformer_reactance[i] / sqrt(2) +
                data.lcc.dc_line_resistance[i] - o.inverter_resistance
            if _lcc_has_current(o, v_r, r_drop)
                (p_set, i_dc) = _lcc_operating_point(o, v_r, r_drop)
            else
                (p_set, i_dc) = _lcc_operating_point(o, 1.0, o.compounding_resistance)
            end
        end
        data.lcc.p_set[i, ts] = p_set
        data.lcc.i_dc[i, ts] = i_dc
    end
    return
end

# Power and current of an LCC at the DC voltage of the inverter state.
function _lcc_point_from_state(
    o::LCCOrder, vm::Float64, tap::Float64, α::Float64, x_t::Float64,
)
    v0 = _lcc_dc_voltage(vm, tap, α, x_t, 0.0)
    return _lcc_operating_point(o, v0, SQRT6_DIV_PI * x_t / sqrt(2) - o.inverter_resistance)
end

# For each LCC and time step: `false` when a converter limit gave the DC voltage. A line without
# current has no DC voltage, so its next order starts at the schedule.
function _lcc_at_schedule(data::ACPowerFlowData)::Matrix{Bool}
    at_schedule = ones(Bool, size(data.lcc.i_dc))
    for ts in axes(at_schedule, 2), (i, o) in enumerate(data.lcc.order)
        i_dc = data.lcc.i_dc[i, ts]
        if !iszero(i_dc)
            # With current control, only the power is different at a limit.
            (p_schedule, i_schedule) =
                _lcc_operating_point(o, 1.0, o.compounding_resistance)
            at_schedule[i, ts] =
                isapprox(data.lcc.p_set[i, ts], p_schedule; atol = BOUNDS_TOLERANCE) &&
                isapprox(i_dc, i_schedule; atol = BOUNDS_TOLERANCE)
        end
    end
    return at_schedule
end

# A load with converter states keeps the DC voltage of the writer. The exception is a writer at its
# schedule (`at_schedule`) when the order or the line data changed after the write: they have their
# own voltage. A voltage that a limit gave does not depend on the order. `written` holds the bus
# magnitudes of the writer: the states belong to them, and a setpoint can differ from them.
function _set_lcc_operating_point_from_states!(
    data::ACPowerFlowData, ts::Int, written::AbstractVector{Float64},
    at_schedule::AbstractVector{Bool},
)
    inv = data.lcc.inverter
    p_before = data.lcc.p_set[:, ts]
    i_before = data.lcc.i_dc[:, ts]
    _set_lcc_operating_point!(data, ts)
    for (i, o) in enumerate(data.lcc.order)
        if iszero(i_before[i])
            data.lcc.p_set[i, ts] = p_before[i]
            data.lcc.i_dc[i, ts] = i_before[i]
            continue
        end
        vm = written[inv.bus[i]]
        x_i = inv.transformer_reactance[i]
        v_inv = _lcc_dc_voltage(vm, inv.tap[i, ts], inv.thyristor_angle[i, ts], x_i, 0.0)
        schedule = _lcc_operating_point(o, 1.0, o.compounding_resistance)
        slope =
            o.compounding_resistance + o.inverter_resistance -
            SQRT6_DIV_PI * x_i / sqrt(2)
        if isapprox(v_inv, 1.0 - slope * last(schedule); atol = BOUNDS_TOLERANCE)
            # `v_inv` alone can have two currents for one power.
            (p_set, i_dc) = schedule
        elseif at_schedule[i]
            continue
        else
            (p_set, i_dc) = _lcc_point_from_state(
                o, vm, inv.tap[i, ts], inv.thyristor_angle[i, ts], x_i)
        end
        data.lcc.p_set[i, ts] = p_set
        data.lcc.i_dc[i, ts] = i_dc
    end
    return
end

# The solve starts at the loaded Q-limit magnitudes only when it checks the Q limits.
function _lcc_start_magnitude(data::ACPowerFlowData, bus::Int, ts::Int)
    if get_check_reactive_power_limits(get_pf(data))
        return _start_magnitude(data, bus, ts)
    end
    return data.bus_magnitude[bus, ts]
end

"""Start each LCC at its tap setting in time step `ts`: compute the thyristor angles that transfer
the scheduled power at the present terminal voltages, inside the angle limits. A tap setting
outside its range starts at the nearest limit. The solve holds these angles, so the solved tap
differs from the tap setting by the factor of the start voltage to the solved voltage.

Angle limits: when the angle is at a limit, the tap moves. Above the maximum angle, the tap stops
at its largest setting, and then the angle goes above its maximum. The DC voltage follows
[`_set_lcc_operating_point!`](@ref)."""
function _set_lcc_angles_from_taps!(data::ACPowerFlowData, ts::Int)
    _set_lcc_operating_point!(data, ts)
    for i in axes(data.lcc.i_dc, 1)
        i_dc = data.lcc.i_dc[i, ts]
        if iszero(i_dc)
            continue
        end
        P_r, P_i = _lcc_terminal_powers(data.lcc, i, ts)
        for (converter, p) in ((data.lcc.rectifier, P_r), (data.lcc.inverter, -P_i))
            (tap, α) = _lcc_start_point(data, converter, i, ts, p, i_dc)
            converter.thyristor_angle_setpoint[i, ts] = α
            converter.thyristor_angle[i, ts] = α
            converter.tap[i, ts] = tap
        end
    end
    return
end

# `tap * |V| * cos(angle)` at which `converter` transfers `p` with the DC current `i_dc`.
function _lcc_required_voltage(
    converter::LCCConverterParameters, i::Int, p::Float64, i_dc::Float64,
)::Float64
    return p / (SQRT6_DIV_PI * i_dc) + converter.transformer_reactance[i] * i_dc / sqrt(2)
end

# Tap ratio and thyristor angle at which `converter` transfers `p` at the start voltage.
function _lcc_start_point(
    data::ACPowerFlowData, converter::LCCConverterParameters, i::Int, ts::Int, p::Float64,
    i_dc::Float64,
)
    V = _lcc_start_magnitude(data, converter.bus[i], ts)
    vd = _lcc_required_voltage(converter, i, p, i_dc)
    α_min = converter.min_thyristor_angle[i]
    # Without transformer data there is no tap setting: the angle is at its minimum.
    if iszero(converter.tap_base[i])
        return (vd / (V * cos(α_min)), α_min)
    end
    tap_start = clamp(converter.tap_setpoint[i], converter.min_tap[i], converter.max_tap[i])
    cos_α = vd / (V * tap_start)
    α_free = acos(clamp(cos_α, -1.0, 1.0))
    α = clamp(α_free, α_min, converter.max_thyristor_angle[i])
    # At an angle limit the tap transfers the scheduled power.
    tap = tap_start * max(cos_α, 0.0) / cos(α)
    if α_free > converter.max_thyristor_angle[i] && tap < converter.min_tap[i]
        tap = converter.min_tap[i]
        α = acos(clamp(cos_α * tap_start / tap, -1.0, 1.0))
    end
    return (tap, α)
end

# Start each converter with DC current at the tap that transfers the scheduled power at its angle
# setpoint and at the start voltages.
function _start_lcc_taps!(data::ACPowerFlowData, ts::Int)
    for i in axes(data.lcc.i_dc, 1)
        i_dc = data.lcc.i_dc[i, ts]
        if iszero(i_dc)
            continue
        end
        P_r, P_i = _lcc_terminal_powers(data.lcc, i, ts)
        for (converter, p) in ((data.lcc.rectifier, P_r), (data.lcc.inverter, -P_i))
            converter.tap[i, ts] =
                _lcc_required_voltage(converter, i, p, i_dc) / (
                    data.bus_magnitude[converter.bus[i], ts] *
                    cos(converter.thyristor_angle_setpoint[i, ts])
                )
        end
    end
    return
end

function _lcc_in_range(
    converter::LCCConverterParameters, i::Int, tap::Float64, α::Float64,
)
    angle_inside =
        converter.min_thyristor_angle[i] - BOUNDS_TOLERANCE <= α <=
        converter.max_thyristor_angle[i] + BOUNDS_TOLERANCE
    # Without transformer data the tap has no range.
    tap_inside =
        iszero(converter.tap_base[i]) ||
        converter.min_tap[i] - BOUNDS_TOLERANCE <= tap <=
        converter.max_tap[i] + BOUNDS_TOLERANCE
    return angle_inside && tap_inside
end

# One warning for all converters with current that `when` ("start", "solved") outside a range in
# `time_steps`, with the values of the first such time step. `tap` is a DC to AC ratio, so the
# report gives the tap setting, as the case file does.
function _warn_lcc_outside_range(
    data::ACPowerFlowData, time_steps::AbstractVector{Int}, when::String,
)
    outside = String[]
    for (i, name) in enumerate(data.lcc.names)
        for (side, converter) in
            (("rectifier", data.lcc.rectifier), ("inverter", data.lcc.inverter))
            steps = filter(time_steps) do ts
                return !iszero(data.lcc.i_dc[i, ts]) &&
                       !_lcc_in_range(
                    converter, i, converter.tap[i, ts], converter.thyristor_angle[i, ts])
            end
            if !isempty(steps)
                ts = first(steps)
                setting = converter.tap_base[i] / converter.tap[i, ts]
                α = rad2deg(converter.thyristor_angle[i, ts])
                push!(
                    outside,
                    "\"$name\" $side in $(length(steps)) time steps (tap setting \
         $(round(setting; digits = 4)), angle $(round(α; digits = 2)) degrees in \
         time step $ts)",
                )
            end
        end
    end
    if !isempty(outside)
        @warn "LCC converters $when outside their tap or thyristor angle range: \
            $(join(outside, ", "))."
    end
    return
end
_warn_lcc_outside_range(::PowerFlowData, ::AbstractVector{Int}, ::String) = nothing

# PowerSystems stores the LCC impedances in ohms. The DC line is per unit on
# `scheduled_dc_voltage^2 / base`.
_lcc_ohm_to_pu(z_ohm::Float64, base_kv::Float64, base_mva::Float64) =
    z_ohm * base_mva / base_kv^2

function initialize_LCCParameters!(
    data::ACPowerFlowData,
    sys::PSY.System,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
)
    lccs = collect(
        PSY.get_available_components(
            x -> x.arc.from.number ∉ removed_buses && x.arc.to.number ∉ removed_buses,
            PSY.TwoTerminalLCCLine,
            sys,
        ),
    )
    isempty(lccs) && return

    lcc_setpoint_at_rectifier = get_lcc_setpoint_at_rectifier(data)
    @assert length(lcc_setpoint_at_rectifier) == length(lccs)
    lcc_p_set = get_lcc_p_set(data)
    lcc_i_dc = get_lcc_i_dc(data)
    lcc_dc_line_resistance = get_lcc_dc_line_resistance(data)
    lcc_rectifier_tap = get_lcc_rectifier_tap(data)
    lcc_inverter_tap = get_lcc_inverter_tap(data)
    lcc_rectifier_delay_angle = get_lcc_rectifier_thyristor_angle(data)
    lcc_inverter_extinction_angle = get_lcc_inverter_thyristor_angle(data)

    lcc_rectifier_bus = get_lcc_rectifier_bus(data)
    lcc_inverter_bus = get_lcc_inverter_bus(data)
    lcc_rectifier_transformer_reactance = get_lcc_rectifier_transformer_reactance(data)
    lcc_inverter_transformer_reactance = get_lcc_inverter_transformer_reactance(data)
    lcc_rectifier_min_alpha = get_lcc_rectifier_min_thyristor_angle(data)
    lcc_inverter_min_gamma = get_lcc_inverter_min_thyristor_angle(data)

    initialize_LCC_arcs_and_buses!(data, lccs, bus_lookup, reverse_bus_search_map)

    lcc_arcs = PSY.get_arc.(lccs)

    base_power = PSY.get_base_power(sys, u"NU")
    data.lcc.order .= _lcc_order.(lccs, base_power)
    schedules = _lcc_schedule.(lccs, base_power)
    lcc_setpoint_at_rectifier .= getindex.(schedules, 1)
    lcc_p_set .= getindex.(schedules, 2) # only one direction is supported, no reverse flow possible
    lcc_i_dc .= getindex.(schedules, 3)
    lcc_dc_line_resistance .= getindex.(schedules, 4)
    vdc = PSY.get_scheduled_dc_voltage.(lccs)
    data.lcc.rectifier.tap_base .=
        _lcc_tap_base.(
            PSY.get_rectifier_bridges.(lccs), PSY.get_rectifier_base_voltage.(lccs),
            PSY.get_rectifier_transformer_ratio.(lccs), vdc,
        )
    data.lcc.inverter.tap_base .=
        _lcc_tap_base.(
            PSY.get_inverter_bridges.(lccs), PSY.get_inverter_base_voltage.(lccs),
            PSY.get_inverter_transformer_ratio.(lccs), vdc,
        )
    data.lcc.rectifier.min_tap .=
        data.lcc.rectifier.tap_base ./ [x.max for x in PSY.get_rectifier_tap_limits.(lccs)]
    data.lcc.inverter.min_tap .=
        data.lcc.inverter.tap_base ./ [x.max for x in PSY.get_inverter_tap_limits.(lccs)]
    data.lcc.rectifier.max_tap .=
        data.lcc.rectifier.tap_base ./ [x.min for x in PSY.get_rectifier_tap_limits.(lccs)]
    data.lcc.inverter.max_tap .=
        data.lcc.inverter.tap_base ./ [x.min for x in PSY.get_inverter_tap_limits.(lccs)]
    # Fixed tap targets used to pin the tap state for 0-current (0-MW) converters.
    data.lcc.rectifier.tap_setpoint .=
        data.lcc.rectifier.tap_base ./ PSY.get_rectifier_tap_setting.(lccs)
    data.lcc.inverter.tap_setpoint .=
        data.lcc.inverter.tap_base ./ PSY.get_inverter_tap_setting.(lccs)
    lcc_rectifier_tap .= data.lcc.rectifier.tap_setpoint
    lcc_inverter_tap .= data.lcc.inverter.tap_setpoint
    lcc_rectifier_bus .= [
        _get_bus_ix(bus_lookup, reverse_bus_search_map, x) for
        x in PSY.get_number.(PSY.get_from.(lcc_arcs))
    ]
    lcc_inverter_bus .= [
        _get_bus_ix(bus_lookup, reverse_bus_search_map, x) for
        x in PSY.get_number.(PSY.get_to.(lcc_arcs))
    ]
    lcc_rectifier_transformer_reactance .=
        _lcc_commutation_reactance.(
            PSY.get_rectifier_xc.(lccs), PSY.get_rectifier_bridges.(lccs), vdc, base_power,
        )
    lcc_inverter_transformer_reactance .=
        _lcc_commutation_reactance.(
            PSY.get_inverter_xc.(lccs), PSY.get_inverter_bridges.(lccs), vdc, base_power,
        )
    lcc_rectifier_min_alpha .=
        [x.min for x in PSY.get_rectifier_delay_angle_limits.(lccs)]
    lcc_inverter_min_gamma .=
        [x.min for x in PSY.get_inverter_extinction_angle_limits.(lccs)]
    data.lcc.rectifier.max_thyristor_angle .=
        [x.max for x in PSY.get_rectifier_delay_angle_limits.(lccs)]
    data.lcc.inverter.max_thyristor_angle .=
        [x.max for x in PSY.get_inverter_extinction_angle_limits.(lccs)]
    data.lcc.rectifier.thyristor_angle_setpoint .= lcc_rectifier_min_alpha
    data.lcc.inverter.thyristor_angle_setpoint .= lcc_inverter_min_gamma
    lcc_rectifier_delay_angle .= lcc_rectifier_min_alpha
    lcc_inverter_extinction_angle .= lcc_inverter_min_gamma
    # All time steps have the same voltages and orders here. Thus one time step gives them all,
    # and one set of warnings.
    _set_lcc_angles_from_taps!(data, 1)
    _warn_lcc_outside_range(data, 1:1, "start")
    without_tap = [
        name for (i, name) in enumerate(data.lcc.names) if
        any(c -> iszero(c.tap_base[i]), (data.lcc.rectifier, data.lcc.inverter))
    ]
    if !isempty(without_tap)
        @warn "LCCs with a converter without transformer data (zero bridges, base voltage or \
            ratio): $(join(without_tap, ", ")). It starts at its minimum thyristor angle."
    end
    for values in (lcc_p_set, lcc_i_dc, lcc_rectifier_tap, lcc_inverter_tap,
        lcc_rectifier_delay_angle, lcc_inverter_extinction_angle,
        data.lcc.rectifier.thyristor_angle_setpoint,
        data.lcc.inverter.thyristor_angle_setpoint)
        values .= values[:, 1]
    end
    return
end

"""
Add every available HVDC line of `hvdc_type` into `dest`, modeling each line as a fixed
injection/withdrawal at each terminal.
"""
function hvdc_fixed_injections!(
    dest::Matrix{Float64},
    hvdc_type::Type{<:PSY.TwoTerminalHVDC},
    sys::PSY.System,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
)
    for hvdc in PSY.get_available_components(hvdc_type, sys)
        arc = PSY.get_arc(hvdc)
        from_number = PSY.get_number(PSY.get_from(arc))
        to_number = PSY.get_number(PSY.get_to(arc))
        from_number in removed_buses && continue
        to_number in removed_buses && continue
        (P_net_from, P_net_to) = get_hvdc_injections(hvdc, sys)
        from_bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, from_number)
        to_bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, to_number)
        dest[from_bus_ix, :] .+= P_net_from
        dest[to_bus_ix, :] .+= P_net_to
    end
    return
end

lcc_vsc_fixed_injections!(
    ::ACPowerFlowData,
    ::PSY.System,
    ::Dict{Int, Int},
    ::Dict{Int, Int},
    ::Set{Int},
) = nothing

"""
Add the fixed LCC and two-terminal VSC bus injections of DC `data` to `bus_lcc_vsc_power`. AC
data models LCC and VSC in the solve, so its method adds nothing.
"""
function lcc_vsc_fixed_injections!(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    sys::PSY.System,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
)
    # Only two-terminal HVDC lines carry a fixed flow the DC formulations can inject; a
    # multi-terminal DC grid (InterconnectingConverter) has no fixed per-converter order for the
    # DC-slack terminal, so it is not modeled here — warn instead of silently dropping it.
    if !isempty(PSY.get_available_components(PSY.InterconnectingConverter, sys))
        @warn "The system contains InterconnectingConverter components: multi-terminal DC " *
              "networks are not modeled in DC power flow, and each converter's active_power is " *
              "applied as a fixed bus injection. Use an AC power flow for joint AC-DC results."
    end
    dest = get_bus_lcc_vsc_power(data)
    lcc = data.lcc
    for i in eachindex(lcc.bus_indices)
        (from_ix, to_ix) = lcc.bus_indices[i]
        @views dest[from_ix, :] .-= lcc.arc_active_power_flow_from_to[i, :]
        @views dest[to_ix, :] .-= lcc.arc_active_power_flow_to_from[i, :]
    end
    hvdc_fixed_injections!(
        dest,
        PSY.TwoTerminalVSCLine,
        sys,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
    )
    return
end

function initialize_generic_hvdc_flows!(
    data::PowerFlowData,
    sys::PSY.System,
    reverse_bus_search_map::Dict{Int, Int},
)
    for comp in PSY.get_available_components(PSY.TwoTerminalGenericHVDCLine, sys)
        (P_dc, P_loss, flow_reversed) = get_hvdc_power_loss(comp, sys)
        arc = PSY.get_arc(comp)
        arc_tuple = get_arc_tuple(arc, reverse_bus_search_map)
        if !flow_reversed
            data.generic_hvdc_flows[arc_tuple] = (P_dc, P_loss - P_dc)
        else
            data.generic_hvdc_flows[arc_tuple] = (P_loss - P_dc, P_dc)
        end
    end
end

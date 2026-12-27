# LCC closed form. With the tail pinned at α = α_min and γ = γ_min, each
# terminal's complex power is constant: P from the setpoint + DC-line balance, Q from
# `_calculate_Q_lcc`. The products (V·t) are |V|-independent, so the P+jQ withdrawals
# are fixed per time step and fold into the constant sP terms. Terminal powers are
# withdrawals (positive = absorbed).

function _ga_lcc_powers(setpoint_at_rectifier::Bool, p_set::Float64, R::Float64,
    I::Float64)
    if setpoint_at_rectifier
        return (p_set, R * I^2 - p_set)
    end
    return (p_set + R * I^2, -p_set)
end

function _ga_lcc_powers(lcc::LCCParameters, l::Int, time_step::Int)
    return _ga_lcc_powers(lcc.setpoint_at_rectifier[l], lcc.p_set[l, time_step],
        lcc.dc_line_resistance[l], lcc.i_dc[l, time_step])
end

function _ga_lcc_q(vt::Float64, I::Float64, x_t::Float64, α::Float64, P::Float64, l::Int,
    side::String)
    S = vt * SQRT6_DIV_PI * I
    if vt <= 0.0 || S^2 - P^2 < -GA_LCC_FEASIBILITY_TOL
        error(
            "GeneralizedAdmittanceACPowerFlow: LCC $l $side is infeasible: V·t = $vt, " *
            "|S| = $(abs(S)) < |P| = $(abs(P)). Check the commutation reactance, DC " *
            "current, and minimum firing/extinction angle.",
        )
    end
    return _calculate_Q_lcc(vt, I, x_t, 1.0, α)
end

function _ga_add_lcc_terms!(conv::GAConverterTerms, data::ACPowerFlowData, time_step::Int)
    for l in eachindex(data.lcc.bus_indices)
        I = get_lcc_i_dc(data)[l, time_step]
        if iszero(I)
            continue
        end
        P_r, P_i = _ga_lcc_powers(data.lcc, l, time_step)
        KI = SQRT6_DIV_PI * I
        x_r = get_lcc_rectifier_transformer_reactance(data)[l]
        x_i = get_lcc_inverter_transformer_reactance(data)[l]
        α_r = data.lcc.rectifier.thyristor_angle_setpoint[l, time_step]
        α_i = data.lcc.inverter.thyristor_angle_setpoint[l, time_step]
        vt_r = (P_r / KI + x_r * I / sqrt(2)) / cos(α_r)
        vt_i = (-P_i / KI + x_i * I / sqrt(2)) / cos(α_i)
        fb, tb = data.lcc.bus_indices[l]
        conv.p_lcc[fb] += P_r
        conv.q_lcc[fb] += _ga_lcc_q(vt_r, I, x_r, α_r, P_r, l, "rectifier")
        conv.p_lcc[tb] += P_i
        conv.q_lcc[tb] += _ga_lcc_q(vt_i, I, x_i, α_i, P_i, l, "inverter")
    end
    return
end

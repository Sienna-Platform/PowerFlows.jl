# The power or current order of an LCC and the DC resistances that set its DC voltages, per unit.
struct LCCOrder
    name::String
    current_control::Bool
    at_rectifier::Bool
    # DC current with current control, else DC power at the set-point side. 0 when blocked.
    value::Float64
    line_resistance::Float64
    compounding_resistance::Float64
    # Commutation resistance of all bridges of each converter.
    rectifier_resistance::Float64
    inverter_resistance::Float64
end

LCCOrder() = LCCOrder("", true, true, 0.0, 0.0, 0.0, 0.0, 0.0)

struct LCCConverterParameters
    bus::Vector{Int} # bus indices, not bus numbers.
    tap::Matrix{Float64}
    thyristor_angle::Matrix{Float64}
    phi::Matrix{Float64}
    transformer_reactance::Vector{Float64}
    min_thyristor_angle::Vector{Float64}
    max_thyristor_angle::Vector{Float64}
    # Angle that the solve holds while the tap moves: the minimum, or the angle of a loaded
    # solution (`load_outputs!`).
    thyristor_angle_setpoint::Matrix{Float64}
    # `tap` is the ratio of the DC to the AC voltage of the converter without load, per unit. It is
    # `tap_base / TAP` for the tap setting `TAP` of the transformer.
    tap_base::Vector{Float64}
    # `tap` at the largest tap setting of the transformer, `tap_base / TMX`.
    min_tap::Vector{Float64}
    # `tap` at the smallest tap setting, `tap_base / TMN`.
    max_tap::Vector{Float64}
    # `tap` at the scheduled tap setting, `tap_base / TAP` (time-invariant). Used to pin the
    # tap state when the converter carries no DC current (i_dc = 0, e.g. a 0-MW transfer
    # setpoint): P_lcc ≡ 0 makes the P-setpoint / DC-line-balance equations vacuous and the
    # tap states unconstrained, so they are replaced by `tap - tap_setpoint`.
    tap_setpoint::Vector{Float64}
end

LCCConverterParameters(n_time_steps::Int, n_lccs::Int) = LCCConverterParameters(
    zeros(Int, n_lccs),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs),
    zeros(Float64, n_lccs),
    zeros(Float64, n_lccs),
    zeros(Float64, n_lccs, n_time_steps),
    ones(Float64, n_lccs),
    zeros(Float64, n_lccs),
    zeros(Float64, n_lccs),
    zeros(Float64, n_lccs),
)

# TODO could add an lcc arc axis/arc lookup pair here and switch to matrices instead of vectors of dicts.
# or better yet, use an ArcAdmittanceMatrix from PNM. But this is fine for now: should only be a few LCCs.
struct LCCParameters
    # bus number pairs
    arcs::Vector{Tuple{Int, Int}}
    # all the following fields are ordered to match arcs:
    # Component names. An arc does not identify an LCC: parallel LCCs share one, and a
    # network reduction can map several LCCs onto one.
    names::Vector{String}
    # bus index pairs. Slightly redundant: matches zip(rectifier.bus, inverter.bus)
    bus_indices::Vector{Tuple{Int, Int}}
    # (y_ff, y_tt) admittance pairs
    branch_admittances::Vector{Tuple{ComplexF64, ComplexF64}}
    arc_active_power_flow_from_to::Matrix{Float64}
    arc_active_power_flow_to_from::Matrix{Float64}
    arc_reactive_power_flow_from_to::Matrix{Float64}
    arc_reactive_power_flow_to_from::Matrix{Float64}
    setpoint_at_rectifier::Vector{Bool}
    # AC-side active power of the converter that has the set point.
    p_set::Matrix{Float64}
    i_dc::Matrix{Float64}
    # DC line plus the commutation resistances of the two converters.
    dc_line_resistance::Vector{Float64}
    order::Vector{LCCOrder}
    rectifier::LCCConverterParameters
    inverter::LCCConverterParameters
end

LCCParameters(n_time_steps::Int, n_lccs::Int) = LCCParameters(
    fill((-1, -1), n_lccs),
    fill("", n_lccs),
    fill((-1, -1), n_lccs),
    fill((0, 0), n_lccs),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    falses(n_lccs),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs, n_time_steps),
    zeros(Float64, n_lccs),
    fill(LCCOrder(), n_lccs),
    LCCConverterParameters(n_time_steps, n_lccs),
    LCCConverterParameters(n_time_steps, n_lccs),
)

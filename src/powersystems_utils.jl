"""
Return the reactive power limits that should be used in power flow calculations and PSS/E
exports. Redirects to `PSY.get_reactive_power_limits` in all but special cases.
"""
get_reactive_power_limits_for_power_flow(gen::PSY.Device, units = u"SU") =
    PSY.get_reactive_power_limits(gen, units)

function get_reactive_power_limits_for_power_flow(
    gen::PSY.RenewableNonDispatch,
    units = u"SU",
)
    val = PSY.get_reactive_power(gen, units)
    return (min = val, max = val)
end

function get_reactive_power_limits_for_power_flow(
    gen::Union{PSY.Storage, PSY.HybridSystem},
    units = u"SU",
)
    limits = PSY.get_reactive_power_limits(gen, units)
    isnothing(limits) && return (min = -Inf, max = Inf)  # TODO decide on proper behavior in this case
    return limits
end

"""
Return the active power limits that should be used in power flow calculations and PSS/E
exports. Redirects to `PSY.get_active_power_limits` in all but special cases.
"""
get_active_power_limits_for_power_flow(gen::PSY.Device, units = u"SU") =
    PSY.get_active_power_limits(gen, units)

get_active_power_limits_for_power_flow(::PSY.Source, units = u"SU") =
    (min = -Inf, max = Inf)

function get_active_power_limits_for_power_flow(
    gen::PSY.SynchronousCondenser,
    units = u"SU",
)
    return (min = 0.0, max = 0.0)
end

function get_active_power_limits_for_power_flow(
    gen::PSY.RenewableNonDispatch,
    units = u"SU",
)
    val = PSY.get_active_power(gen, units)
    return (min = val, max = val)
end

get_active_power_limits_for_power_flow(gen::PSY.RenewableDispatch, units = u"SU") =
    (min = 0.0, max = PSY.get_rating(gen, units))

# TODO verify whether this is the correct behavior for Storage, (a) for redistribution and (b) for exporting
get_active_power_limits_for_power_flow(
    gen::Union{PSY.Storage, PSY.HybridSystem},
    units = u"SU",
) =
    (
        min = 0.0,
        max = _output_active_power_max(PSY.get_output_active_power_limits(gen, units)),
    )

# A HybridSystem without output limits is unbounded, like its missing reactive limits.
_output_active_power_max(::Nothing) = Inf
_output_active_power_max(limits) = limits.max

"""
Return the active and reactive power generation from a generator component.
It's pg=0 as default for synchronous condensers since there's no field in the component for active power.
"""
function get_active_and_reactive_power_from_generator(
    gen::PSY.SynchronousCondenser,
    units = u"SU",
)
    pg = 0.0
    qg = PSY.get_reactive_power(gen, units)
    return pg, qg
end

function get_active_and_reactive_power_from_generator(gen, units = u"SU")
    pg = PSY.get_active_power(gen, units)
    qg = PSY.get_reactive_power(gen, units)
    return pg, qg
end

function set_power_flow!(br::PSY.ACTransmission, flow::Complex)
    PSY.set_active_power_flow!(br, real(flow) * u"SU")
    PSY.set_reactive_power_flow!(br, imag(flow) * u"SU")
    return
end

function set_power_flow!(br::PNM.BranchesParallel, flow::Complex)
    for segment in br
        weight = PNM.compute_parallel_multiplier(br, PSY.get_name(segment))
        set_power_flow!(segment, flow * weight)
    end
    return
end

function set_power_flow!(br::PSY.TwoTerminalLCCLine, flow::Complex)
    PSY.set_active_power_flow!(br, real(flow) * u"SU")
    # TwoTerminalLCCLine does not have reactive power flow attributes (even though PFD has Q results)
    return
end

# Both transformer families store their flows on a `PSY.TransformerCircuit`; only the way to
# reach the circuit differs.
function _set_circuit_power_flow!(circuit::PSY.TransformerCircuit, flow::Complex)
    PSY.set_active_power_flow!(circuit, real(flow) * u"SU")
    PSY.set_reactive_power_flow!(circuit, imag(flow) * u"SU")
    return
end

set_power_flow!(br::PSY.TwoWindingTransformer, flow::Complex) =
    _set_circuit_power_flow!(PSY.get_circuit(br), flow)

set_power_flow!(winding::PNM.ThreeWindingTransformerCircuit, flow::Complex) =
    _set_circuit_power_flow!(PSY.get_circuit(winding), flow)

function set_voltage!(bus::PSY.ACBus, V::Complex)
    PSY.set_magnitude!(bus, abs(V) * u"CU")
    PSY.set_angle!(bus, angle(V))
    return
end

"""Return set of all bus numbers that must be PV: i.e. have an available generator."""
function must_be_PV(sys::System)
    gen_buses = Set{Int}()
    for gen in PSY.get_available_components(PSY.Generator, sys)
        push!(gen_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    # PSSe counts buses with switched shunts as PV, so we do the same here.
    for gen in PSY.get_available_components(PSY.SwitchedAdmittance, sys)
        push!(gen_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    for gen in PSY.get_available_components(PSY.SynchronousCondenser, sys)
        push!(gen_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    return gen_buses
end

"""Return set of all bus numbers that can be PV: i.e. have an available generator,
or certain voltage regulation devices."""
function can_be_PV(sys::System)
    pv_buses = must_be_PV(sys)
    for source in PSY.get_available_components(PSY.Source, sys)
        push!(pv_buses, PSY.get_number(PSY.get_bus(source)))
    end
    # Storage can also be considered PV (and are not Generator)
    for gen in PSY.get_available_components(PSY.Storage, sys)
        push!(pv_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    for hybrid in PSY.get_available_components(PSY.HybridSystem, sys)
        push!(pv_buses, PSY.get_number(PSY.get_bus(hybrid)))
    end
    return pv_buses
end

error_if_reversed(::PSY.TwoTerminalHVDC, ::Float64) = nothing

function error_if_reversed(hvdc::PSY.TwoTerminalLCCLine, P_dc::Float64)
    P_dc < 0 && throw(
        ArgumentError(
            "Power flow in $(PSY.summary(hvdc)) is reversed: active power flow " *
            "is $(PSY.get_active_power_flow(hvdc, u"NU")), negative. Please check your inputs.",
        ),
    )
end

_eval_loss_function(::PSY.Component, curve::PSY.InputOutputCurve, x::Float64) = curve(x)

_eval_loss_function(::PSY.Component, pwl::PSY.PiecewiseIncrementalCurve, x::Float64) =
    IS.InputOutputCurve(pwl)(x)

# The component-aware rebasing reads the system and component bases from `component`.
function _eval_loss_function(component::PSY.Component, curve::PSY.LossCurve, x::Float64)
    nu_curve = IS.convert_power_units(component, curve, u"NU")
    return _eval_loss_function(component, PSY.get_value_curve(nu_curve), x)
end

# Converter losses are functions of current. A kA curve becomes the MW curve at nominal DC
# voltage (|V| = 1 pu), P = V_dc * I.
_kA_to_mw_value_curve(::PSY.NaturalUnit, value_curve, v_dc) =
    IS.scale_x(value_curve, inv(v_dc))
_kA_to_mw_value_curve(
    ::Union{PSY.SystemBaseUnit, PSY.ComponentBaseUnit},
    value_curve,
    v_dc,
) =
    value_curve

_vsc_power_axis_loss(
    ::PSY.TwoTerminalVSCLine,
    curve::IS.LossCurve{T, U, typeof(u"MW")},
) where {T, U} =
    curve

function _vsc_power_axis_loss(
    line::PSY.TwoTerminalVSCLine,
    curve::IS.LossCurve{T, U, typeof(u"kA")},
) where {T, U}
    v_dc = PSY.get_rated_dc_voltage(line)
    v_dc > 0.0 || throw(
        ArgumentError(
            "TwoTerminalVSCLine $(PSY.get_name(line)) has a kA converter loss curve " *
            "but no rated_dc_voltage to convert its current axis.",
        ),
    )
    value_curve = _kA_to_mw_value_curve(U(), PSY.get_value_curve(curve), v_dc)
    return IS.LossCurve(value_curve, U(), u"MW")
end

# returns the tuple (P_dc, P_loss, flow_reversed), first two in natural units
function hvdc_power_loss_natural_units(hvdc::PSY.TwoTerminalHVDC, sys_base::Float64)
    P_dc = PSY.get_active_power_flow(hvdc, u"NU")
    error_if_reversed(hvdc, P_dc)
    flow_reversed = P_dc < 0
    P_dc = abs(P_dc)
    loss_curve = PSY.get_loss(hvdc)
    P_loss = _eval_loss_function(hvdc, loss_curve, P_dc)
    P_loss > P_dc && @warn "The loss curve of $(PSY.summary(hvdc)) " *
          "indicates the losses are greater than the transmitted power $P_dc. " *
          "Setting the loss equal to the transmitted power instead."
    P_loss < 0.0 && @warn "The loss curve of $(PSY.summary(hvdc)) " *
          "indicates negative losses for transmitted power $P_dc. " *
          "Setting the loss equal to zero instead."
    return (P_dc, clamp(P_loss, 0.0, P_dc), flow_reversed)
end

# VSC lines have separate converter losses on each end
function hvdc_power_loss_natural_units(hvdc::PSY.TwoTerminalVSCLine, sys_base::Float64)
    P_dc = PSY.get_active_power_flow(hvdc, u"NU")
    flow_reversed = P_dc < 0
    P_dc = abs(P_dc)
    # Sum losses from both converters
    loss_from = _eval_loss_function(
        hvdc,
        _vsc_power_axis_loss(hvdc, PSY.get_converter_loss_from(hvdc)),
        P_dc,
    )
    loss_to = _eval_loss_function(
        hvdc,
        _vsc_power_axis_loss(hvdc, PSY.get_converter_loss_to(hvdc)),
        P_dc,
    )
    P_loss = loss_from + loss_to
    P_loss > P_dc && @warn "The converter losses of $(PSY.summary(hvdc)) " *
          "indicate losses greater than the transmitted power $P_dc. " *
          "Setting the loss equal to the transmitted power instead."
    P_loss < 0.0 && @warn "The converter losses of $(PSY.summary(hvdc)) " *
          "indicate negative losses for transmitted power $P_dc. " *
          "Setting the loss equal to zero instead."
    return (P_dc, clamp(P_loss, 0.0, P_dc), flow_reversed)
end

function get_hvdc_power_loss(
    hvdc::PSY.TwoTerminalHVDC,
    sys::PSY.System,
)
    base_power = PSY.get_base_power(sys, u"NU")
    (P_dc, P_loss, flow_reversed) = hvdc_power_loss_natural_units(hvdc, base_power)
    return (P_dc / base_power, P_loss / base_power, flow_reversed)
end

# returns the tuple (P_net_from, P_net_to), both in natural units
function hvdc_injections_natural_units(hvdc::PSY.TwoTerminalHVDC, sys_base::Float64)
    P_dc, P_loss, flow_reversed = hvdc_power_loss_natural_units(hvdc, sys_base)
    P_received = P_dc - P_loss
    @assert P_received >= 0.0 - eps() && P_received <= P_dc + eps()
    # (from, to) net powers: reversed means from is receiving power.
    return flow_reversed ? (P_received, -P_dc) : (-P_dc, P_received)
end

function get_hvdc_injections(
    hvdc::PSY.TwoTerminalHVDC,
    sys::PSY.System,
)
    base_power = PSY.get_base_power(sys, u"NU")
    (P_from, P_to) = hvdc_injections_natural_units(hvdc, base_power)
    return (P_from / base_power, P_to / base_power)
end

# somewhat duplicative of code in PNM. But currently we're passing around just the reverse
# bus search map, rather than the full network reduction data.
function get_arc_tuple(arc::PSY.Arc, reverse_bus_search_map::Dict{Int, Int})
    from_bus, to_bus = PSY.get_number(PSY.get_from(arc)), PSY.get_number(PSY.get_to(arc))
    return (
        get(reverse_bus_search_map, from_bus, from_bus),
        get(reverse_bus_search_map, to_bus, to_bus),
    )
end

function convert_zip_to_constant_power!(p_load::AbstractArray{T, N},
    i_load::AbstractArray{T, N},
    z_load::AbstractArray{T, N},
    voltage_magnitude::T,
) where {T <: Real, N}
    # faster with broadcast fusion via @. ?
    p_load .+= voltage_magnitude .* i_load .+ voltage_magnitude^2 .* z_load
    i_load .= zero(T)
    z_load .= zero(T)
end

# The signed band [pmin, pmax] on a two-terminal component's flow (positive from → to) that its
# `operational_flow_limit` stores as four fields: from_to = (max(pmin, 0), max(pmax, 0)),
# to_from = (max(-pmax, 0), max(-pmin, 0)). A nonzero min with a nonzero max in the opposite
# direction is not one interval; its meaning is open (Sienna-Platform/SiennaSchemas#145).
_operational_flow_band(::Nothing, ::PSY.Component) = (min = -Inf, max = Inf)

function _operational_flow_band(limit::PSY.OperationalFlowLimit, component::PSY.Component)
    from_to = limit.from_to
    to_from = limit.to_from
    if (from_to.min > 0.0 && to_from.max > 0.0) || (to_from.min > 0.0 && from_to.max > 0.0)
        error(
            "$(typeof(component)) $(PSY.get_name(component)): operational_flow_limit " *
            "$(limit) has a minimum flow in one direction and a nonzero maximum in the " *
            "other, which is not one interval of flows.",
        )
    end
    if to_from.max > 0.0
        lower = -to_from.max
    else
        lower = from_to.min
    end
    if from_to.max > 0.0
        upper = from_to.max
    else
        upper = -to_from.min
    end
    return (min = lower, max = upper)
end

# `band` capped by one end's `rating`. A band that lies outside the rating errors.
function _cap_flow_band(band, rating::Float64, component::PSY.Component, end_label::String)
    limits = (min = max(band.min, -rating), max = min(band.max, rating))
    if limits.min > limits.max
        error(
            "$(typeof(component)) $(PSY.get_name(component)): operational flow band " *
            "[$(band.min), $(band.max)] lies outside the $(end_label) end rating $(rating).",
        )
    end
    return limits
end

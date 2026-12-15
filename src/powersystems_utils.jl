"""
Return the reactive power limits that should be used in power flow calculations and PSS/E
exports. Redirects to `PSY.get_reactive_power_limits` in all but special cases.
"""
get_reactive_power_limits_for_power_flow(gen::PSY.Device, units = u"SU") =
    PSY.get_reactive_power_limits(gen, units)

_zero_if_nothing(x::Float64) = x
_zero_if_nothing(::Nothing) = 0.0

function get_reactive_power_limits_for_power_flow(
    gen::PSY.RenewableNonDispatch,
    units = u"SU",
)
    val = _zero_if_nothing(PSY.get_reactive_power_setpoint(gen, units))
    return (min = val, max = val)
end

function get_reactive_power_limits_for_power_flow(gen::PSY.Storage, units = u"SU")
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
    val = _zero_if_nothing(PSY.get_active_power_setpoint(gen, units))
    return (min = val, max = val)
end

get_active_power_limits_for_power_flow(gen::PSY.RenewableDispatch, units = u"SU") =
    (min = 0.0, max = PSY.get_rating(gen, units))

# TODO verify whether this is the correct behavior for Storage, (a) for redistribution and (b) for exporting
get_active_power_limits_for_power_flow(gen::PSY.Storage, units = u"SU") =
    (min = 0.0, max = PSY.get_output_active_power_limits(gen, units).max)

# A setpoint is the input; an unset one (`nothing`) defaults to 0.0 clamped into the limits.
_setpoint_or_clamped(x::Float64, ::Any) = x
_setpoint_or_clamped(::Nothing, limits::NamedTuple) = clamp(0.0, limits.min, limits.max)
_setpoint_or_clamped(::Nothing, ::Nothing) = 0.0

"""
Return the active power input of an injector: its `active_power_setpoint`, or 0.0 clamped into
its power flow limits when the setpoint is `nothing`.
"""
get_active_power_input(gen::PSY.StaticInjection, units = u"SU") =
    _setpoint_or_clamped(
        PSY.get_active_power_setpoint(gen, units),
        get_active_power_limits_for_power_flow(gen, units),
    )

# A synchronous condenser has no active power field.
get_active_power_input(::PSY.SynchronousCondenser, units = u"SU") = 0.0

# The DC side power of an `InterconnectingConverter` is its active power input.
get_active_power_input(ic::PSY.InterconnectingConverter, units = u"SU") =
    _setpoint_or_clamped(
        PSY.get_dc_power_setpoint(ic, units),
        PSY.get_active_power_limits(ic, units),
    )

"""
Return the reactive power input of an injector: its `reactive_power_setpoint`, or 0.0 clamped
into its power flow limits when the setpoint is `nothing`.
"""
get_reactive_power_input(gen::PSY.StaticInjection, units = u"SU") =
    _setpoint_or_clamped(
        PSY.get_reactive_power_setpoint(gen, units),
        get_reactive_power_limits_for_power_flow(gen, units),
    )

set_active_power_input!(gen::PSY.StaticInjection, p::Float64) =
    PSY.set_active_power_setpoint!(gen, p * u"SU")

set_active_power_input!(ic::PSY.InterconnectingConverter, p::Float64) =
    PSY.set_dc_power_setpoint!(ic, p * u"SU")

set_reactive_power_input!(gen::PSY.StaticInjection, q::Float64) =
    PSY.set_reactive_power_setpoint!(gen, q * u"SU")

"""
Return the active and reactive power generation from a generator component.
"""
function get_active_and_reactive_power_from_generator(gen, units = u"SU")
    pg = get_active_power_input(gen, units)
    qg = get_reactive_power_input(gen, units)
    return pg, qg
end

"""Return set of all bus numbers that must be PV: i.e. have an available generator."""
function must_be_PV(sys::System)
    gen_buses = Set{Int}()
    for gen in PSY.get_available_components(PSY.Generator, sys)
        push!(gen_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    for gen in PSY.get_available_components(PSY.SynchronousCondenser, sys)
        push!(gen_buses, PSY.get_number(PSY.get_bus(gen)))
    end
    return gen_buses
end

_voltage_band_contains(::Nothing, ::Float64) = false
_voltage_band_contains(band, v::Float64) = band.min <= v <= band.max

_is_voltage_mode(sa::PSY.SwitchedAdmittance) =
    PSY.get_control_mode(sa) in (
        PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
    )
function _is_voltage_mode(fd::PSY.FACTSControlDevice)
    mode = PSY.get_control_mode(fd)
    return !isnothing(mode) && mode != PSY.FACTSOperationModes.OOS
end

_is_local_regulation(device) =
    _is_local_regulation(device, PSY.get_remote_regulated_bus(device))
_is_local_regulation(device, ::Nothing) = true
function _is_local_regulation(device, remote::PSY.ACBus)
    return PSY.get_number(remote) == PSY.get_number(PSY.get_bus(device))
end

_target_matches(sa::PSY.SwitchedAdmittance, bus_vset::Float64) =
    _voltage_band_contains(PSY.get_voltage_limits(sa), bus_vset)
# A FACTS device has no setpoint of its own: its target is the voltage setpoint of its bus.
_target_matches(::PSY.FACTSControlDevice, ::Float64) = true

_can_move_reactive_power(sa::PSY.SwitchedAdmittance) =
    any(!iszero, imag.(PSY.get_Y_increase(sa)) .* PSY.get_number_of_steps(sa))
_can_move_reactive_power(fd::PSY.FACTSControlDevice) =
    PSY.get_max_shunt_current(fd, u"SU") > 0.0 &&
    PSY.get_max_reactive_power(fd, u"SU") > 0.0

_target_description(sa::PSY.SwitchedAdmittance) =
    "voltage band $(PSY.get_voltage_limits(sa))"
_target_description(::PSY.FACTSControlDevice) = "the bus voltage setpoint as its target"

"""Return `true` if `device` is the voltage regulator of its own bus: voltage control mode,
device control on, local regulation, a target that matches `bus_vset`, and a reactive range
that is not zero."""
function _regulates_own_bus(
    device::PSY.StaticInjection,
    bus_vset::Float64,
    control_on::Bool,
)
    return control_on &&
           _is_voltage_mode(device) &&
           _is_local_regulation(device) &&
           _target_matches(device, bus_vset) &&
           _can_move_reactive_power(device)
end

function _bus_voltage_setpoint(bus::PSY.ACBus)
    return _bus_voltage_setpoint(bus, PSY.get_voltage_setpoint(bus))
end
_bus_voltage_setpoint(bus::PSY.ACBus, ::Nothing) = PSY.get_magnitude(bus, u"CU")
_bus_voltage_setpoint(::PSY.ACBus, vset::Float64) = vset

"""Return the buses that have a voltage regulator (`_regulates_own_bus`) among the switched
shunts and FACTS devices, each with its device, and a description of each device that is in voltage
mode with control on but does not match its bus."""
function _find_voltage_regulators(sys::System, control_on::Bool)
    regulated = Dict{Int, String}()
    unmatched = Dict{Int, String}()
    _scan_voltage_regulators!(regulated, unmatched, PSY.SwitchedAdmittance, sys, control_on)
    _scan_voltage_regulators!(regulated, unmatched, PSY.FACTSControlDevice, sys, control_on)
    return regulated, unmatched
end

function _scan_voltage_regulators!(
    regulated::Dict{Int, String},
    unmatched::Dict{Int, String},
    ::Type{T},
    sys::System,
    control_on::Bool,
) where {T}
    for device in PSY.get_available_components(T, sys)
        bus = PSY.get_bus(device)
        bus_vset = _bus_voltage_setpoint(bus)
        if _regulates_own_bus(device, bus_vset, control_on)
            regulated[PSY.get_number(bus)] = "$(typeof(device)) $(PSY.get_name(device))"
        elseif control_on && _is_voltage_mode(device) && _is_local_regulation(device)
            unmatched[PSY.get_number(bus)] =
                "$(typeof(device)) $(PSY.get_name(device)) has $(_target_description(device)), " *
                "but the bus voltage setpoint is $bus_vset, or the device has no reactive range."
        end
    end
    return
end

"""Return, for each bus with an available switched shunt, a note that names the shunts and
the rule under which they count as a voltage control device. Used in the no-source bus type messages."""
function _switched_shunt_notes(sys::System)
    names = Dict{Int, Vector{String}}()
    for sa in PSY.get_available_components(PSY.SwitchedAdmittance, sys)
        push!(get!(names, PSY.get_number(PSY.get_bus(sa)), String[]), PSY.get_name(sa))
    end
    return Dict(
        bus_no =>
            "The bus has no enabled voltage control device. Switched shunt(s) $(join(shunts, ", ")) " *
            "regulate only when control_discrete_devices = true and the shunt regulates voltage."
        for (bus_no, shunts) in names
    )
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
    return pv_buses
end

# The scheduled from→to DC flow of a line, from its setpoints.
_hvdc_flow_input(hvdc::PSY.TwoTerminalGenericHVDCLine, units) =
    PSY.get_active_power_setpoint(hvdc, units)

_hvdc_flow_input(hvdc::PSY.TwoTerminalLCCLine, units) =
    _zero_if_nothing(PSY.get_power_transfer_setpoint(hvdc, units))

# The setpoints are AC-side injections (positive supplies the AC network), so the from→to flow
# is minus the from order. With only a to order, the flow is that order; converter losses are
# not undone.
_vsc_flow_input(from::Float64, ::Any) = -from
_vsc_flow_input(::Nothing, to::Float64) = to
_vsc_flow_input(::Nothing, ::Nothing) = 0.0

_hvdc_flow_input(hvdc::PSY.TwoTerminalVSCLine, units) = _vsc_flow_input(
    PSY.get_dc_power_setpoint_from(hvdc, units),
    PSY.get_dc_power_setpoint_to(hvdc, units),
)

error_if_reversed(::PSY.TwoTerminalHVDC, ::Float64) = nothing

function error_if_reversed(hvdc::PSY.TwoTerminalLCCLine, P_dc::Float64)
    P_dc < 0 && throw(
        ArgumentError(
            "Power flow in $(PSY.summary(hvdc)) is reversed: active power flow " *
            "is $(P_dc), negative. Please check your inputs.",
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
    P_dc = _hvdc_flow_input(hvdc, u"NU")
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
    P_dc = _hvdc_flow_input(hvdc, u"NU")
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

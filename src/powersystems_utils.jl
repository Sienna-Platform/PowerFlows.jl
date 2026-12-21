_value_or_zero(::Nothing) = 0.0
_value_or_zero(value::Float64) = value

"""
Whether `device` has a reactive power setpoint. A null setpoint means the source gave none.
"""
_has_reactive_setpoint(device::PSY.StaticInjection) =
    !isnothing(PSY.get_reactive_power_setpoint(device, u"SU"))

"""
The reactive power setpoint of `device` in `units`, or 0.0 when it is null. Q is a state of
the solve at a PV or REF bus, so a device without a setpoint starts there at zero. At a PQ bus
Q is a target, and the data build rejects a null setpoint (see `_check_null_setpoints`).
"""
_reactive_start(device::PSY.StaticInjection, units = u"SU") =
    _value_or_zero(PSY.get_reactive_power_setpoint(device, units))

"""
Whether `device` has an active power setpoint. A null setpoint means the source gave none.
"""
_has_active_setpoint(device::PSY.StaticInjection) =
    !isnothing(PSY.get_active_power_setpoint(device, u"SU"))

"""
The active power setpoint of `device` in `units`, or 0.0 when it is null. P is a state of the
solve at a REF bus, so a device without a setpoint starts there at zero. At any other bus P is
a target, and the data build rejects a null setpoint (see `_check_null_setpoints`).
"""
_active_start(device::PSY.StaticInjection, units = u"SU") =
    _value_or_zero(PSY.get_active_power_setpoint(device, units))

_active_start(::PSY.SynchronousCondenser, units = u"SU") = 0.0

_has_active_setpoint(ic::PSY.InterconnectingConverter) =
    !isnothing(PSY.get_dc_power_setpoint(ic, u"SU"))

"""
The active power that `ic` injects at its AC bus when the power flow does not model the DC
network: its DC power order. The order is an input, so a converter without one (a converter
that is not in `DC_POWER` mode) is an error. Its power is an output of the DC network
solution, which the power flow does not compute.
"""
_active_start(ic::PSY.InterconnectingConverter, units = u"SU") =
    _converter_power_order(ic, PSY.get_dc_power_setpoint(ic, units))

_converter_power_order(::PSY.InterconnectingConverter, order::Float64) = order
function _converter_power_order(ic::PSY.InterconnectingConverter, ::Nothing)
    throw(
        ArgumentError(
            "InterconnectingConverter $(PSY.get_name(ic)) at " *
            "$(_bus_label(PSY.get_bus(ic))) has dc_control $(PSY.get_dc_control(ic)) and " *
            "no `dc_power_setpoint`. The power flow does not model the DC network, so the " *
            "converter power is an input: expected a `DC_POWER` converter with a " *
            "`dc_power_setpoint`, or a power flow that models the DC network.",
        ),
    )
end

# A null setpoint at a state row starts at 0.0, and the outputs artifact supplies its solved
# value. The artifact lists only these machine types.
_is_listed_machine(::PSY.StaticInjection) = false
_is_listed_machine(::PSY.Generator) = true
_is_listed_machine(::PSY.Storage) = true
_is_listed_machine(::PSY.Source) = true
_is_listed_machine(::PSY.SynchronousCondenser) = true

"""
Return the reactive power limits that should be used in power flow calculations and PSS/E
exports. Redirects to `PSY.get_reactive_power_limits` in all but special cases. A device
without reactive power limits is unbounded, `(min = -Inf, max = Inf)`.
"""
get_reactive_power_limits_for_power_flow(gen::PSY.Device, units = u"SU") =
    _limits_or_unbounded(PSY.get_reactive_power_limits(gen, units))

_limits_or_unbounded(limits::PSY.MinMax) = limits
_limits_or_unbounded(::Nothing) = (min = -Inf, max = Inf)

# A RenewableNonDispatch holds its reactive setpoint. Without one, a regulating unit lets Q
# float so that its bus holds its voltage, like storage without reactive limits.
function get_reactive_power_limits_for_power_flow(
    gen::PSY.RenewableNonDispatch,
    units = u"SU",
)
    _has_reactive_setpoint(gen) || return (min = -Inf, max = Inf)
    val = _reactive_start(gen, units)
    return (min = val, max = val)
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
    val = _active_start(gen, units)
    return (min = val, max = val)
end

get_active_power_limits_for_power_flow(gen::PSY.RenewableDispatch, units = u"SU") =
    (min = 0.0, max = PSY.get_rating(gen, units))

# TODO verify whether this is the correct behavior for Storage, (a) for redistribution and (b) for exporting
get_active_power_limits_for_power_flow(gen::PSY.Storage, units = u"SU") =
    (min = 0.0, max = PSY.get_output_active_power_limits(gen, units).max)

set_active_power_input!(gen::PSY.StaticInjection, p::Float64) =
    PSY.set_active_power_setpoint!(gen, p * u"SU")

set_active_power_input!(ic::PSY.InterconnectingConverter, p::Float64) =
    PSY.set_dc_power_setpoint!(ic, p * u"SU")

set_reactive_power_input!(gen::PSY.StaticInjection, q::Float64) =
    PSY.set_reactive_power_setpoint!(gen, q * u"SU")

"""
Return the active and reactive power generation from a generator component: its setpoints, or
0.0 for a null setpoint (see `_active_start` and `_reactive_start`).
"""
function get_active_and_reactive_power_from_generator(gen, units = u"SU")
    pg = _active_start(gen, units)
    qg = _reactive_start(gen, units)
    return pg, qg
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

"""Return the set of bus numbers that can be PV: those with an available device that injects
reactive power, and those that [`must_be_PV`](@ref) returns."""
function can_be_PV(sys::System)
    pv_buses = must_be_PV(sys)
    for device in
        PSY.get_available_components(_injects_reactive_power, PSY.StaticInjection, sys)
        push!(pv_buses, PSY.get_number(PSY.get_bus(device)))
    end
    return pv_buses
end

"""
    _regulates_voltage(device::PSY.StaticInjection) -> Bool

Whether `device`, which injects reactive power, holds the voltage of its bus: its
`reactive_power_setpoint` is null, or it regulates with a setpoint
([`_regulates_with_setpoint`](@ref)). A device that does not regulate holds its reactive power
setpoint.
"""
_regulates_voltage(device::PSY.StaticInjection) =
    !_has_reactive_setpoint(device) || _regulates_with_setpoint(device)

"""
    _regulates_with_setpoint(device::PSY.StaticInjection) -> Bool

Whether `device` regulates the voltage of its bus while it holds a reactive power setpoint:
its limits from [`get_reactive_power_limits_for_power_flow`](@ref) have `max > min`. A
`RenewableNonDispatch` takes those limits from its setpoint, so it does not. A `Source`, a
`Storage` and a `SynchronousCondenser` always do.
"""
_regulates_with_setpoint(device::PSY.StaticInjection) =
    _has_reactive_range(get_reactive_power_limits_for_power_flow(device, u"SU"))
_regulates_with_setpoint(::PSY.RenewableNonDispatch) = false
_regulates_with_setpoint(::PSY.Source) = true
_regulates_with_setpoint(::PSY.Storage) = true
_regulates_with_setpoint(::PSY.SynchronousCondenser) = true

_has_reactive_range(limits::PSY.MinMax) = limits.max > limits.min

_regulating_device(device::PSY.StaticInjection) =
    _injects_reactive_power(device) && _regulates_voltage(device)

"""
    regulating_buses(sys::PSY.System) -> Set{Int}

The numbers of the buses whose voltage an available device holds: a device that injects
reactive power and regulates ([`_regulates_voltage`](@ref)), or a switched admittance, which
PSS/E counts as PV. A PV or REF bus outside this set with an available device is PQ in the
power flow, unless it is the key bus of an island (see [`_start_bus_types`](@ref)).
"""
function regulating_buses(sys::System)
    buses = Set{Int}()
    for device in
        PSY.get_available_components(_regulating_device, PSY.StaticInjection, sys)
        push!(buses, PSY.get_number(PSY.get_bus(device)))
    end
    for sa in PSY.get_available_components(PSY.SwitchedAdmittance, sys)
        push!(buses, PSY.get_number(PSY.get_bus(sa)))
    end
    return buses
end

# The scheduled from→to DC flow of a line in natural units (MW), from its setpoints.
_hvdc_flow_input(hvdc::PSY.TwoTerminalGenericHVDCLine, ::Float64) =
    PSY.get_active_power_setpoint(hvdc, u"NU")

# POWER mode reads the signed transfer setpoint. CURRENT and BLOCKED modes read no power
# setpoint: they transfer the rectifier power that `_lcc_schedule` gives.
function _hvdc_flow_input(hvdc::PSY.TwoTerminalLCCLine, sys_base::Float64)
    if PSY.get_control_mode(hvdc) == PSY.LCCControlMode.POWER
        return _required_setpoint(
            PSY.get_power_transfer_setpoint(hvdc, u"NU"), hvdc, :power_transfer_setpoint,
        )
    end
    (_, p_set) = _lcc_schedule(hvdc, sys_base)
    return p_set * sys_base
end

# The setpoints are AC-side injections (positive supplies the AC network), so the from→to flow
# is minus the from order. With only a to order, the flow is that order; converter losses are
# not undone.
_vsc_flow_input(::PSY.TwoTerminalVSCLine, from::Float64, ::Any) = -from
_vsc_flow_input(::PSY.TwoTerminalVSCLine, ::Nothing, to::Float64) = to
function _vsc_flow_input(hvdc::PSY.TwoTerminalVSCLine, ::Nothing, ::Nothing)
    throw(
        ArgumentError(
            "TwoTerminalVSCLine $(PSY.get_name(hvdc)) has neither dc_power_setpoint_from " *
            "nor dc_power_setpoint_to, so its flow is not scheduled.",
        ),
    )
end

_hvdc_flow_input(hvdc::PSY.TwoTerminalVSCLine, ::Float64) = _vsc_flow_input(
    hvdc,
    PSY.get_dc_power_setpoint_from(hvdc, u"NU"),
    PSY.get_dc_power_setpoint_to(hvdc, u"NU"),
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
    P_dc = _hvdc_flow_input(hvdc, sys_base)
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
    P_dc = _hvdc_flow_input(hvdc, sys_base)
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

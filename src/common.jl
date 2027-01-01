_get_bus_ix(
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    bus_number::Int,
) =
    bus_lookup[get(reverse_bus_search_map, bus_number, bus_number)]

considers_reactive_power(::AbstractACPowerFlow{<:ACPowerFlowSolverType}) = true
considers_reactive_power(::AbstractDCPowerFlow) = false

_contributes_active_power(::PowerFlowEvaluationModel, source::PSY.StaticInjection) =
    contributes_active_power(source)
# A lowered DC network injects the converter power itself. The input `active_power` would
# count the same power again, so the converter gives no active power to the bus injection.
_contributes_active_power(pf::AbstractACPowerFlow, ::PSY.InterconnectingConverter) =
    !get_solution_parameters(pf).model_dc_network

_injects_active_power(pf::PowerFlowEvaluationModel, source::PSY.StaticInjection) =
    _contributes_active_power(pf, source) &&
    active_power_contribution_type(source) == PowerContributionType.INJECTION

_injects_reactive_power(source::PSY.StaticInjection) =
    contributes_reactive_power(source) &&
    reactive_power_contribution_type(source) == PowerContributionType.INJECTION

_injects_reactive_power(pf::PowerFlowEvaluationModel, source::PSY.StaticInjection) =
    considers_reactive_power(pf) && _injects_reactive_power(source)

# The value that `source` adds to its bus: its start value. A source with a null setpoint adds
# 0.0 and is collected in `null_setpoints`.
function _injection_value(
    source::PSY.StaticInjection,
    null_setpoints::Vector{PSY.StaticInjection},
    has_setpoint::F,
    start::G,
) where {F <: Function, G <: Function}
    if !has_setpoint(source)
        push!(null_setpoints, source)
        return 0.0
    end
    return start(source)
end

# A device with a null setpoint contributes zero here and is collected, so that the caller can
# test it against the bus types of the build.
function _get_injections!(
    pf::PowerFlowEvaluationModel,
    bus_active_power_injections::Vector{Float64},
    bus_reactive_power_injections::Vector{Float64},
    null_active_setpoints::Vector{PSY.StaticInjection},
    null_reactive_setpoints::Vector{PSY.StaticInjection},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    sys::PSY.System,
)
    for source in PSY.get_available_components(PSY.StaticInjection, sys)
        bus = PSY.get_bus(source)
        PSY.get_number(bus) in removed_buses && continue
        if _injects_active_power(pf, source)
            bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
            bus_active_power_injections[bus_ix] += _injection_value(
                source, null_active_setpoints, _has_active_setpoint, _active_start)
        end
        if _injects_reactive_power(pf, source)
            bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
            bus_reactive_power_injections[bus_ix] += _injection_value(
                source, null_reactive_setpoints, _has_reactive_setpoint, _reactive_start,
            )
        end
    end
    # note: we handle the injections/withdrawals from simple HVDCs elsewhere.
    return
end

_active_power_is_state(bus_type::PSY.ACBusTypes.Value) = bus_type == PSY.ACBusTypes.REF
_reactive_power_is_state(bus_type::PSY.ACBusTypes.Value) =
    bus_type == PSY.ACBusTypes.PV || bus_type == PSY.ACBusTypes.REF

_bus_label(name::String, number::Int) = "bus $name (number $number)"
_bus_label(bus::PSY.ACBus) = _bus_label(PSY.get_name(bus), PSY.get_number(bus))

_device_label(device::PSY.Component) =
    _machine_label((typeof(device), PSY.get_name(device)))

_device_at_bus(device::PSY.StaticInjection) =
    "$(_device_label(device)) at $(_bus_label(PSY.get_bus(device)))"

# `singular: listing` for one item, `plural: listing` for up to `MAX_LISTED_SHOWN` items, and
# `plural<separator>the first MAX_LISTED_SHOWN: listing` beyond that.
function _count_and_first(
    n::Int,
    singular::String,
    plural::String,
    listing::String;
    separator::String = ", ",
)
    if n == 1
        return "$singular: $listing"
    elseif n <= MAX_LISTED_SHOWN
        return "$plural: $listing"
    end
    return "$plural$(separator)the first $MAX_LISTED_SHOWN: $listing"
end

_null_setpoint_message(
    device::PSY.StaticInjection,
    bus_type::PSY.ACBusTypes.Value,
    field::String,
    reason::String,
) =
    "$(_device_at_bus(device)), which the power flow types as $(bus_type), has no " *
    "`$field`. $reason: set `$field`."

_null_setpoint_message(
    ic::PSY.InterconnectingConverter,
    ::PSY.ACBusTypes.Value,
    ::String,
    ::String,
) = _null_converter_order_message(ic)

"""
Apply the null setpoint rule to the devices that `_get_injections!` collected, with the bus
types of the build. A null setpoint starts at zero where the solve treats the value as a state
(P at a REF bus, Q at a PV or REF bus) and the device is a machine that the outputs artifact
lists. Elsewhere a null setpoint is an error. The data build does not apply the rule to P: it
records those devices with [`_record_null_active_inputs!`](@ref).
"""
function _check_null_setpoints(
    null_active_setpoints::Vector{PSY.StaticInjection},
    null_reactive_setpoints::Vector{PSY.StaticInjection},
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    for device in null_active_setpoints
        _throw_null_setpoint(
            _null_active_problem(
                device, bus_type, bus_lookup, reverse_bus_search_map),
        )
    end
    _check_null_reactive_setpoints(
        null_reactive_setpoints, bus_type, bus_lookup, reverse_bus_search_map)
    return
end

function _check_null_reactive_setpoints(
    devices::Vector{PSY.StaticInjection},
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    for device in devices
        _throw_null_setpoint(
            _null_setpoint_problem(device, _reactive_power_is_state,
                "reactive_power_setpoint", "Q", bus_type, bus_lookup,
                reverse_bus_search_map))
    end
    return
end

_throw_null_setpoint(::Nothing) = nothing
_throw_null_setpoint(problem::String) = throw(ArgumentError(problem))

"""
Record in `null_active_inputs` each device of `null_active_setpoints` whose active power the
solve needs as an input, with the message of its error. A caller can supply the power after the
build with [`add_active_power!`](@ref), so only the solve can tell that it is missing.
"""
function _record_null_active_inputs!(
    null_active_inputs::Dict{Tuple{DataType, String}, String},
    null_active_setpoints::Vector{PSY.StaticInjection},
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    for device in null_active_setpoints
        problem =
            _null_active_problem(device, bus_type, bus_lookup, reverse_bus_search_map)
        if !isnothing(problem)
            null_active_inputs[(typeof(device), PSY.get_name(device))] = problem
        end
    end
    return
end

_null_active_problem(
    device::PSY.StaticInjection,
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
) = _null_setpoint_problem(device, _active_power_is_state, "active_power_setpoint", "P",
    bus_type, bus_lookup, reverse_bus_search_map)

# The error message for the null setpoint of `device`, or `nothing` where the rule allows it.
function _null_setpoint_problem(
    device::PSY.StaticInjection,
    is_state::F,
    field::String,
    quantity::String,
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
) where {F <: Function}
    bus_ix = _get_bus_ix(
        bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_bus(device)))
    bt = bus_type[bus_ix]
    if !is_state(bt)
        return _null_setpoint_message(device, bt, field,
            "$quantity is a target of the power flow at a $(bt) bus")
    elseif !_is_listed_machine(device)
        return _null_setpoint_message(device, bt, field,
            "$quantity is a state of the power flow at a $(bt) bus, and a null " *
            "`$field` there is allowed only for a $(_type_list(LISTED_MACHINE_TYPES))")
    end
    return nothing
end

_is_enrolled_facts(::Nothing, ::PSY.FACTSControlDevice) = false
function _is_enrolled_facts(set::ControlledDeviceSet, fd::PSY.FACTSControlDevice)
    return any(d -> d.name == PSY.get_name(fd), set.facts)
end

# A FACTS in the device set is owned by the control set; any other FACTS in voltage mode is locked.
function _is_locked_facts(
    ::DeviceControlMode,
    controlled_devices::Union{Nothing, ControlledDeviceSet},
    fd::PSY.FACTSControlDevice,
)
    return !_is_enrolled_facts(controlled_devices, fd) && _is_voltage_mode(fd)
end

function _has_finite_headroom(::PSY.Source, range_k::Float64)
    return isfinite(range_k)
end

function _has_finite_headroom(source::PSY.StaticInjection, range_k::Float64)
    isfinite(range_k) && return true
    error(
        "$(typeof(source)) $(PSY.get_name(source)) has no finite active power limit, " *
        "so headroom distributed slack cannot weight it. Set its output active power " *
        "limits or use slack participation factors.",
    )
end

# Headroom is measured from the setpoint, so a machine without one cannot be weighted.
function _headroom_setpoint(source::PSY.StaticInjection)
    _has_active_setpoint(source) && return _active_start(source)
    throw(
        ArgumentError(
            "$(_device_at_bus(source)), a $(PSY.get_bustype(PSY.get_bus(source))) bus, " *
            "has no `active_power_setpoint`, which headroom distributed slack needs: it " *
            "weights each machine at a REF, PV or SLACK bus by its active power limit less " *
            "its `active_power_setpoint`. Set `active_power_setpoint`, or use slack " *
            "participation factors.",
        ),
    )
end

# A `Source` has no active power limits in the power flow, so `_has_finite_headroom` drops it
# and its setpoint is never weighed.
_headroom_setpoint(source::PSY.Source) = _active_start(source)

"""Compute per-bus active power range R_k = sum(P_max - P_setpoint) for generators at
REF/PV buses. Used for headroom-proportional distributed slack. A generator at such a bus
without an `active_power_setpoint` is an error.

Only writes to column 1: PF uses single-value active power limits and setpoints
(not time-varying). The caller copies column 1 to all time steps. For time-varying
headroom, compute slack weights in PSI."""
function _compute_bus_active_power_range!(
    pf::PowerFlowEvaluationModel,
    bus_active_power_range::Matrix{Float64},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    sys::PSY.System,
    generator_headroom::Union{Dict{Tuple{DataType, String}, Float64}, Nothing} = nothing,
)
    for source in PSY.get_available_components(PSY.StaticInjection, sys)
        _injects_active_power(pf, source) || continue
        bus = PSY.get_bus(source)
        PSY.get_number(bus) in removed_buses && continue
        # Raw PSY bustype, so SLACK must be listed explicitly: it normalizes to PV
        # (`_normalize_slack_bustype`) and an area slack is exactly the bus whose headroom
        # matters most. A SLACK bus that normalizes to PQ instead gets its range filtered
        # out downstream by `_build_bus_slack_participation_factors`.
        PSY.get_bustype(bus) ∈
        (PSY.ACBusTypes.REF, PSY.ACBusTypes.PV, PSY.ACBusTypes.SLACK) || continue
        limits = get_active_power_limits_for_power_flow(source)
        range_k = limits.max - _headroom_setpoint(source)
        range_k <= 0.0 && continue
        _has_finite_headroom(source, range_k) || continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        bus_active_power_range[bus_ix, 1] += range_k
        if !isnothing(generator_headroom)
            generator_headroom[(typeof(source), PSY.get_name(source))] = range_k
        end
    end
    return
end

# `admittance_setting` replaces the engaged blocks; it is a pure susceptance.
_switched_admittance(solved::Float64, ::Vector{Int}, ::Vector{Complex{Float64}}) =
    im * solved
# PSY defaults `number_engaged` to `Int[]` regardless of block count; that alone is legal (0 engaged).
function _switched_admittance(
    ::Nothing,
    engaged::Vector{Int},
    y_increase::Vector{Complex{Float64}},
)
    isempty(engaged) && return 0.0 + 0.0im
    length(engaged) == length(y_increase) || throw(
        DimensionMismatch(
            "SwitchedAdmittance has $(length(y_increase)) blocks but " *
            "number_engaged has $(length(engaged)) entries.",
        ),
    )
    return sum(engaged .* y_increase; init = 0.0 + 0.0im)
end

# A switched admittance is a constant impedance load.
# The ZIP inputs are for V = 1.0 p.u.
# At this voltage, S = V * conj(Y * V) gives P = G and Q = -B.
# The function returns the (P, Q) withdrawal.
function _switched_admittance_withdrawal(sa::PSY.SwitchedAdmittance)
    Y = _switched_admittance(
        PSY.get_admittance_setting(sa),
        PSY.get_number_engaged(sa),
        PSY.get_Y_increase(sa),
    )
    return (real(Y), -imag(Y))
end

# P0 * V^e is exactly the constant power (slot 1), current (2) or impedance (3) term for
# e = 0, 1, 2. Any other exponent has no ZIP equivalent, so it errors instead of an approximation.
function _exponential_zip_slot(load::PSY.ExponentialLoad, exponent::Float64)
    if iszero(exponent)
        return 1
    elseif exponent == 1.0
        return 2
    elseif exponent == 2.0
        return 3
    end
    error(
        "ExponentialLoad $(PSY.get_name(load)) has voltage exponent $(exponent) " *
        "(α = $(PSY.get_alpha(load)), β = $(PSY.get_beta(load))); power flow supports only " *
        "0 (constant power), 1 (constant current) and 2 (constant impedance).",
    )
end

function _exponential_zip_parts(
    load::PSY.ExponentialLoad,
    exponent::Float64,
    value::Float64,
)
    slot = _exponential_zip_slot(load, exponent)
    return ntuple(k -> ifelse(k == slot, value, 0.0), 3)
end

# Active power withdrawal of one load as (constant power, constant current, constant
# impedance) parts, system base, at V = 1 p.u.
_load_active_power_parts(
    ::PowerFlowEvaluationModel,
    l::Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad},
) = (
    PSY.get_constant_active_power(l, u"SU"),
    PSY.get_current_active_power(l, u"SU"),
    PSY.get_impedance_active_power(l, u"SU"),
)
# DC reads only the constant power withdrawals. P0 * V^e = P0 at V = 1 p.u., so every ZIP term
# of an ExponentialLoad is a constant power term there. Any exponent is valid.
_load_active_power_parts(::AbstractDCPowerFlow, l::PSY.ExponentialLoad) =
    (PSY.get_active_power(l, u"SU"), 0.0, 0.0)
_load_active_power_parts(::PowerFlowEvaluationModel, l::PSY.ExponentialLoad) =
    _exponential_zip_parts(l, PSY.get_alpha(l), PSY.get_active_power(l, u"SU"))
function _load_active_power_parts(::PowerFlowEvaluationModel, l::PSY.ElectricLoad)
    if !(
        contributes_active_power(l) &&
        active_power_contribution_type(l) == PowerContributionType.WITHDRAWAL
    )
        error(
            "$(typeof(l)) $(PSY.get_name(l)) has no active power withdrawal model for " *
            "power flow.",
        )
    end
    return (PSY.get_active_power(l, u"SU"), 0.0, 0.0)
end

# Reactive power withdrawal of one load as (constant power, constant current, constant
# impedance) parts, system base, at V = 1 p.u.
_load_reactive_power_parts(
    ::PowerFlowEvaluationModel,
    l::Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad},
) = (
    PSY.get_constant_reactive_power(l, u"SU"),
    PSY.get_current_reactive_power(l, u"SU"),
    PSY.get_impedance_reactive_power(l, u"SU"),
)
_load_reactive_power_parts(::PowerFlowEvaluationModel, l::PSY.ExponentialLoad) =
    _exponential_zip_parts(l, PSY.get_beta(l), PSY.get_reactive_power(l, u"SU"))
_load_reactive_power_parts(::PowerFlowEvaluationModel, l::PSY.ElectricLoad) =
    (PSY.get_reactive_power(l, u"SU"), 0.0, 0.0)

function _add_parts!(
    withdrawals::NTuple{3, Vector{Float64}},
    parts::NTuple{3, Float64},
    bus_ix::Int,
)
    for k in 1:3
        withdrawals[k][bus_ix] += parts[k]
    end
    return
end

function _add_exponential_load!(
    pf::AbstractDCPowerFlow,
    withdrawals::NTuple{3, Vector{Float64}},
    q::NTuple{3, Vector{Float64}},
    l::PSY.ExponentialLoad,
    bus_ix::Int,
)
    _add_parts!(withdrawals, _load_active_power_parts(pf, l), bus_ix)
    return
end

function _add_exponential_load!(
    pf::PowerFlowEvaluationModel,
    withdrawals::NTuple{3, Vector{Float64}},
    q::NTuple{3, Vector{Float64}},
    l::PSY.ExponentialLoad,
    bus_ix::Int,
)
    _add_parts!(withdrawals, _load_active_power_parts(pf, l), bus_ix)
    _add_parts!(q, _load_reactive_power_parts(pf, l), bus_ix)
    return
end

function _get_withdrawals!(
    pf::PowerFlowEvaluationModel,
    bus_active_power_withdrawals::Vector{Float64},
    bus_reactive_power_withdrawals::Vector{Float64},
    bus_active_power_constant_current_withdrawals::Vector{Float64},
    bus_reactive_power_constant_current_withdrawals::Vector{Float64},
    bus_active_power_constant_impedance_withdrawals::Vector{Float64},
    bus_reactive_power_constant_impedance_withdrawals::Vector{Float64},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    sys::PSY.System,
    controlled_devices::Union{Nothing, ControlledDeviceSet} = nothing,
)
    # constant power withdrawals
    for l in PSY.get_available_components(PSY.StaticInjection, sys)
        bus = PSY.get_bus(l)
        PSY.get_number(bus) in removed_buses && continue
        if contributes_active_power(l) &&
           active_power_contribution_type(l) == PowerContributionType.WITHDRAWAL
            bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
            bus_active_power_withdrawals[bus_ix] += PSY.get_active_power(l, u"SU")
        end
        if considers_reactive_power(pf) && contributes_reactive_power(l) &&
           reactive_power_contribution_type(l) == PowerContributionType.WITHDRAWAL
            bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
            bus_reactive_power_withdrawals[bus_ix] += PSY.get_reactive_power(l, u"SU")
        end
    end
    # handle StandardLoad: they have constant current and constant impedance withdrawals,
    # and the getter for constant power is named differently (get_constant_active_power)
    p = (
        bus_active_power_withdrawals,
        bus_active_power_constant_current_withdrawals,
        bus_active_power_constant_impedance_withdrawals,
    )
    q = (
        bus_reactive_power_withdrawals,
        bus_reactive_power_constant_current_withdrawals,
        bus_reactive_power_constant_impedance_withdrawals,
    )
    for l in PSY.get_available_components(
        Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad},
        sys,
    )
        bus = PSY.get_bus(l)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        _add_parts!(p, _load_active_power_parts(pf, l), bus_ix)
        _add_parts!(q, _load_reactive_power_parts(pf, l), bus_ix)
    end
    for l in PSY.get_available_components(PSY.ExponentialLoad, sys)
        bus = PSY.get_bus(l)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        _add_exponential_load!(pf, p, q, l, bus_ix)
    end
    # FixedAdmittance components are already included in the Ybus matrix.
    for sa in PSY.get_available_components(PSY.SwitchedAdmittance, sys)
        bus = PSY.get_bus(sa)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        (p_sa, q_sa) = _switched_admittance_withdrawal(sa)
        bus_active_power_constant_impedance_withdrawals[bus_ix] += p_sa
        bus_reactive_power_constant_impedance_withdrawals[bus_ix] += q_sa
    end
    for sc in PSY.get_available_components(PSY.SynchronousCondenser, sys)
        bus = PSY.get_bus(sc)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        bus_active_power_withdrawals[bus_ix] += PSY.get_active_power_losses(sc, u"SU")
        # reactive power handled already:
        # contributes_reactive_power(PSY.SynchronousCondenser) is true.
    end
    for pt in PSY.get_available_components(PSY.HydroPumpTurbine, sys)
        bus = PSY.get_bus(pt)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        bus_active_power_withdrawals[bus_ix] +=
            PSY.get_active_power_pump_setpoint(pt, u"SU")
    end
    return
end

function _get_reactive_power_bound!(
    bus_reactive_power_bounds::Vector{Tuple{Float64, Float64}},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    sys::PSY.System,
)
    for source in PSY.get_available_components(PSY.StaticInjection, sys)
        isa(source, PSY.ElectricLoad) && continue
        isa(source, PSY.FACTSControlDevice) && continue # FACTS devices.
        bus = PSY.get_bus(source)
        PSY.get_number(bus) in removed_buses && continue
        bus_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        reactive_power_limits = get_reactive_power_limits_for_power_flow(source)
        if !isinf(reactive_power_limits.min) && !isinf(reactive_power_limits.max)
            bus_reactive_power_bounds[bus_ix] = (
                bus_reactive_power_bounds[bus_ix][1] + reactive_power_limits.min,
                bus_reactive_power_bounds[bus_ix][2] + reactive_power_limits.max,
            )
        else
            @warn("Reactive Power Bounds at Bus $(PSY.get_name(bus)) set to (-Inf, Inf)")
            bus_reactive_power_bounds[bus_ix] = (-Inf, Inf)
        end
    end
    return
end

_has_voltage_setpoint(bus::PSY.ACBus) = !isnothing(PSY.get_voltage_setpoint(bus))

_member_buses(reduced_bus_nos::Set{Int}, bus_names::Dict{Int, String}, sys::PSY.System) =
    PSY.ACBus[PSY.get_component(PSY.ACBus, sys, bus_names[n]) for n in reduced_bus_nos]

# Whether a reduced node has a voltage setpoint: its representative `bus` or a member bus has one.
_node_has_voltage_setpoint(
    bus::PSY.ACBus,
    reduced_bus_nos::Set{Int},
    bus_names::Dict{Int, String},
    sys::PSY.System,
) =
    _has_voltage_setpoint(bus) ||
    any(_has_voltage_setpoint, _member_buses(reduced_bus_nos, bus_names, sys))

# The voltage setpoint of a reduced node: that of its representative `bus`, else that of the
# member bus that sets the node type: the highest start type in `per_bus_types` (REF before PV
# before PQ), then the lowest number. A node without one starts at 1.0.
function _node_voltage_setpoint(
    bus::PSY.ACBus,
    reduced_bus_nos::Set{Int},
    per_bus_types::Dict{Int, PSY.ACBusTypes.Value},
    bus_names::Dict{Int, String},
    sys::PSY.System,
)
    vset = PSY.get_voltage_setpoint(bus)
    if !isnothing(vset)
        return vset
    end
    members = filter!(_has_voltage_setpoint, _member_buses(reduced_bus_nos, bus_names, sys))
    if isempty(members)
        return 1.0
    end
    best = argmax(
        member -> (
            BUS_TYPE_PRIORITIES[per_bus_types[PSY.get_number(member)]],
            -PSY.get_number(member),
        ),
        members,
    )
    return PSY.get_voltage_setpoint(best)::Float64
end

"""
Add to each node of `unscheduled_buses` the `(type, name)` of the available machines at its
representative bus and at its member buses, sorted by type name and name.
"""
function _record_machines!(
    unscheduled_buses::Dict{Int, Vector{Tuple{DataType, String}}},
    reverse_bus_search_map::Dict{Int, Int},
    sys::PSY.System,
)
    isempty(unscheduled_buses) && return
    for machine in
        PSY.get_available_components(_is_listed_machine, PSY.StaticInjection, sys)
        bus_number = PSY.get_number(PSY.get_bus(machine))
        node = get(reverse_bus_search_map, bus_number, bus_number)
        haskey(unscheduled_buses, node) || continue
        push!(unscheduled_buses[node], (typeof(machine), PSY.get_name(machine)))
    end
    for machines in values(unscheduled_buses)
        sort!(machines; by = machine -> (nameof(machine[1]), machine[2]))
    end
    return
end

# DC power flow never reads magnitudes: they stay at the flat 1.0, and it records no
# unscheduled bus.
_set_bus_magnitudes!(
    ::AbstractDCPowerFlow,
    ::Vector{PSY.ACBusTypes.Value},
    ::Vector{Float64},
    ::Dict{Int, Vector{Tuple{DataType, String}}},
    ::Dict{Int, Int},
    ::Dict{Int, Set{Int}},
    ::Dict{Int, Int},
    ::Dict{Int, PSY.ACBusTypes.Value},
    ::Dict{Int, String},
    ::PSY.System,
) = nothing

"""
Set the start magnitudes of an AC build. A PV or REF node without a voltage setpoint (from its
representative bus or a member bus) starts at 1.0 and is added to `unscheduled_buses` with its
machines; an AC solve throws until its magnitude is supplied (see `mark_scheduled!`).
"""
function _set_bus_magnitudes!(
    ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_magnitude::Vector{Float64},
    unscheduled_buses::Dict{Int, Vector{Tuple{DataType, String}}},
    bus_lookup::Dict{Int, Int},
    bus_reduction_map::Dict{Int, Set{Int}},
    reverse_bus_search_map::Dict{Int, Int},
    per_bus_types::Dict{Int, PSY.ACBusTypes.Value},
    bus_names::Dict{Int, String},
    sys::PSY.System,
)
    for (bus_no, reduced_bus_nos) in bus_reduction_map
        ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, bus_no)
        bus_name = bus_names[bus_no]
        bus = PSY.get_component(PSY.ACBus, sys, bus_name)
        if _reactive_power_is_state(bus_type[ix]) &&
           !_node_has_voltage_setpoint(bus, reduced_bus_nos, bus_names, sys)
            unscheduled_buses[bus_no] = Tuple{DataType, String}[]
        end
        bus_vm = _node_voltage_setpoint(bus, reduced_bus_nos, per_bus_types, bus_names, sys)
        # prevent unfeasible starting values for voltage magnitude at PQ buses (for PV and REF buses we cannot do this):
        if bus_type[ix] == PSY.ACBusTypes.PQ &&
           bus_vm < BUS_VOLTAGE_MAGNITUDE_CUTOFF_MIN
            @warn(
                "Initial bus voltage magnitude of $bus_vm p.u. at PQ bus $bus_name is below the plausible minimum cut-off value of $BUS_VOLTAGE_MAGNITUDE_CUTOFF_MIN p.u. and has been set to $BUS_VOLTAGE_MAGNITUDE_CUTOFF_MIN p.u.",
                maxlog = PF_MAX_LOG,
            )
            bus_vm = BUS_VOLTAGE_MAGNITUDE_CUTOFF_MIN
        elseif bus_type[ix] == PSY.ACBusTypes.PQ &&
               bus_vm > BUS_VOLTAGE_MAGNITUDE_CUTOFF_MAX
            @warn(
                "Initial bus voltage magnitude of $bus_vm p.u. at PQ bus $bus_name is above the plausible maximum cut-off value of $BUS_VOLTAGE_MAGNITUDE_CUTOFF_MAX p.u. and has been set to $BUS_VOLTAGE_MAGNITUDE_CUTOFF_MAX p.u.",
                maxlog = PF_MAX_LOG,
            )
            bus_vm = BUS_VOLTAGE_MAGNITUDE_CUTOFF_MAX
        end
        bus_magnitude[ix] = bus_vm
    end
    _record_machines!(unscheduled_buses, reverse_bus_search_map, sys)
    return
end

# ensures that we don't error/warn for PV vs PQ bus types in DC power flow.
_considers_bustype(::AbstractACPowerFlow{<:ACPowerFlowSolverType}, ::PSY.ACBusTypes.Value) =
    true
_considers_bustype(::AbstractDCPowerFlow, bt::PSY.ACBusTypes.Value) =
    (bt == PSY.ACBusTypes.REF)

"""Voltage regulation is irrelevant to DC power flow, so the PQ demotion in
`_normalize_slack_bustype` warns only for AC evaluation models; DC demotes silently."""
function _warn_slack_demoted_to_pq(
    ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    bus_name::String,
)
    @warn(
        "SLACK-designated bus $bus_name has no in-service voltage-regulating " *
        "component; treating as PQ — it cannot serve as an area slack.",
        maxlog = PF_MAX_LOG,
    )
    return
end
_warn_slack_demoted_to_pq(::AbstractDCPowerFlow, ::String) = nothing

"""SLACK marks a bus for area-interchange redistribution (PSS/E ISW), not a formulation
bus type; normalize it at ingestion like PV/REF: PV if an available device at the bus regulates
its voltage (`regulating`, from [`regulating_buses`](@ref)), else PQ (DC demotes silently — see
`_warn_slack_demoted_to_pq`). A SLACK bus that normalizes to PQ cannot serve as an area slack;
the area-interchange enrollment guard then de-enrolls its area."""
function _normalize_slack_bustype(
    pf::PowerFlowEvaluationModel,
    bt::PSY.ACBusTypes.Value,
    bus_no::Int,
    bus_name::String,
    regulating::Set{Int},
)
    if bt != PSY.ACBusTypes.SLACK
        return bt
    end
    if bus_no in regulating
        return PSY.ACBusTypes.PV
    end
    _warn_slack_demoted_to_pq(pf, bus_name)
    return PSY.ACBusTypes.PQ
end

"""True if the reduced node of `bus_no` contains a bus of `buses`."""
function _node_has_bus(
    bus_no::Int,
    buses::Set{Int},
    bus_reduction_map::Dict{Int, Set{Int}},
    reverse_bus_search_map::Dict{Int, Int},
)
    rep = get(reverse_bus_search_map, bus_no, bus_no)
    merged = get(bus_reduction_map, rep, Set{Int}())
    return rep in buses || any(in(buses), merged)
end

"""
The warning for the PV or REF buses `demoted` that a build treats as PQ because none of their
available devices regulates voltage: the count, then the first `MAX_LISTED_SHOWN` buses.
"""
function _demoted_buses_message(demoted::Vector{Int}, bus_names::Dict{Int, String})
    n = length(demoted)
    shown = first(sort(demoted), MAX_LISTED_SHOWN)
    listing = join((_bus_label(bus_names[bus], bus) for bus in shown), "; ")
    head = _count_and_first(
        n,
        "1 PV or REF bus has available devices but none that regulates voltage, so the " *
        "power flow treats it as PQ",
        "$n PV or REF buses have available devices but none that regulates voltage, so " *
        "the power flow treats them as PQ",
        listing;
        separator = "; ",
    )
    return "$head. A device regulates when its `reactive_power_setpoint` is null or its " *
           "reactive power limits have max > min; a $(_type_list(ALWAYS_REGULATING_TYPES)) " *
           "always does."
end

"""Voltage regulation is irrelevant to DC power flow, so the demotion of PV or REF buses
without a regulating device warns only for AC evaluation models; DC demotes silently."""
function _warn_demoted_to_pq(
    ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    demoted::Vector{Int},
    bus_names::Dict{Int, String},
)
    isempty(demoted) && return
    @warn _demoted_buses_message(demoted, bus_names)
    return
end
_warn_demoted_to_pq(::AbstractDCPowerFlow, ::Vector{Int}, ::Dict{Int, String}) = nothing

function _initialize_bus_data!(
    pf::PowerFlowEvaluationModel,
    bus_type::Vector{PSY.ACBusTypes.Value},
    bus_magnitude::Vector{Float64},
    unscheduled_buses::Dict{Int, Vector{Tuple{DataType, String}}},
    bus_lookup::Dict{Int, Int},
    bus_reduction_map::Dict{Int, Set{Int}},
    reverse_bus_search_map::Dict{Int, Int},
    sys::PSY.System,
    correct_bustypes::Bool = false;
    subnetworks::Dict{Int, Set{Int}} = PNM.find_subnetworks(sys),
    controlled_devices::Union{Nothing, ControlledDeviceSet} = nothing,
)
    start = _start_bus_types(
        pf,
        bus_lookup,
        bus_reduction_map,
        reverse_bus_search_map,
        sys,
        correct_bustypes,
        subnetworks,
        controlled_devices,
    )
    bus_type .= start.bus_type
    _warn_demoted_to_pq(pf, start.demoted, start.bus_names)
    _set_bus_magnitudes!(
        pf,
        bus_type,
        bus_magnitude,
        unscheduled_buses,
        bus_lookup,
        bus_reduction_map,
        reverse_bus_search_map,
        start.per_bus_types,
        start.bus_names,
        sys,
    )
    return
end

"""
The types of the buses of the power flow data when the solve starts: `bus_type`, one per row
in the row order of `bus_lookup`, and `per_bus_types`, one per bus number before the merge of
a network reduction. Also `demoted`, the numbers of the buses made PQ for want of a regulating
device, and `bus_names`, the name of each bus by number. `_initialize_bus_data!` and
[`initial_bus_types`](@ref) share it.

A SLACK bus is normalized ([`_normalize_slack_bustype`](@ref)). The key bus of each island
other than the main one becomes REF. A PV or REF bus without an available device becomes PQ
when `correct_bustypes` is set, and is an error otherwise (a DC power flow checks only the REF
buses). A PV or REF bus whose available devices include none that regulates voltage
([`regulating_buses`](@ref)) becomes PQ whatever `correct_bustypes` says, and is `demoted`; the
key bus of an island, the main one included, keeps its type. The buses that a network reduction
merged into one row take the highest of their types, REF > PV > PQ.
"""
function _start_bus_types(
    pf::PowerFlowEvaluationModel,
    bus_lookup::Dict{Int, Int},
    bus_reduction_map::Dict{Int, Set{Int}},
    reverse_bus_search_map::Dict{Int, Int},
    sys::PSY.System,
    correct_bustypes::Bool,
    subnetworks::Dict{Int, Set{Int}},
    controlled_devices::Union{Nothing, ControlledDeviceSet},
)
    # correct/validate the bus types. We don't care about PV vs PQ for DC power flow,
    # but due to the network reduction logic, it's simpler to handle the bus types the same
    # for both AC and DC [and just not error/warn for DC PV vs PQ problems].
    subnetwork_keys = keys(subnetworks)
    # so that we don't warn if there's just 1 component.
    #
    # The main subnetwork's key is the one exempted from the REF promotion below, so it has
    # to be a bus that already IS a REF: a subnetwork with no REF of its own is keyed by an
    # arbitrary member, and exempting that one leaves it with no slack. Ranking on "is
    # already REF" first and the bus number last also makes the choice independent of Dict
    # iteration order, which is not stable across Julia versions and silently flipped this
    # on two equal-sized islands.
    system_ref_buses = Set(
        PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys) if
        PSY.get_bustype(b) == PSY.ACBusTypes.REF
    )
    main_ref_bus =
        argmax(x -> (x[1] in system_ref_buses, length(x[2]), -x[1]), subnetworks)[1]
    pv_buses = _pv_bus_sets(sys)
    control_on = _controls_devices(get_device_control(pf))
    enrolled_regulators = _enrolled_bus_regulators(controlled_devices, control_on)
    demoted = Int[]
    per_bus_types = Dict{Int, PSY.ACBusTypes.Value}()
    bus_names = Dict{Int, String}()
    unsourced = Dict{Int, Tuple{String, Float64}}()
    for bus in PSY.get_components(PSY.ACBus, sys)
        bt = PSY.get_bustype(bus)
        bus_no = PSY.get_number(bus)
        bus_name = PSY.get_name(bus)
        bus_names[bus_no] = bus_name
        bus_vset = _bus_voltage_setpoint(bus)
        local_regulators = _regulators_at(
            enrolled_regulators,
            _resolve_bus_ix(bus_lookup, reverse_bus_search_map, bus_no),
        )
        bt = _normalize_slack_bustype(pf, bt, bus_no, bus_name, pv_buses.regulating)
        if bus_no in subnetwork_keys && bus_no != main_ref_bus
            bt = PSY.ACBusTypes.REF
            @warn("Island detected, containing $(summary(bus)).", maxlog = PF_MAX_LOG)
            PSY.get_bustype(bus) != PSY.ACBusTypes.REF &&
                @warn(
                    "Treating $(summary(bus)) as REF bus for its subnetwork " *
                    "for the power flow.", maxlog = PF_MAX_LOG
                )
        elseif bt == PSY.ACBusTypes.PV && !(bus_no in pv_buses.possible) &&
               _has_matching_regulator(local_regulators, bus_vset)
            # A merged group with a source that regulates keeps PV regulation.
            if !_node_has_bus(
                bus_no, pv_buses.regulating, bus_reduction_map, reverse_bus_search_map,
            )
                label = _matching_regulator_label(local_regulators, bus_vset)
                _considers_bustype(pf, bt) &&
                    @info "No available sources at bus $bus_name of bus type 2 (PV). " *
                          "$label regulates it, so it is solved as PQ." maxlog = PF_MAX_LOG
                bt = PSY.ACBusTypes.PQ
            end
        elseif (bt == PSY.ACBusTypes.PV || bt == PSY.ACBusTypes.REF) &&
               !(bus_no in pv_buses.possible)
            if correct_bustypes
                _considers_bustype(pf, bt) &&
                    @warn "No available sources at bus $bus_name of " *
                          "bus type 2 (PV) or 3 (REF). Treating that bus as PQ for purposes of " *
                          "the power flow." *
                          _unsourced_regulator_note(
                              sys, control_on, controlled_devices, bus_no, bus_vset,
                          ) maxlog = PF_MAX_LOG
                bt = PSY.ACBusTypes.PQ
            elseif _considers_bustype(pf, bt)
                # A merge can put the bus with a source bus: decided after the merge.
                unsourced[bus_no] = (bus_name, bus_vset)
            end
        elseif (bt == PSY.ACBusTypes.PV || bt == PSY.ACBusTypes.REF) &&
               !(bus_no in pv_buses.regulating) && bus_no != main_ref_bus
            push!(demoted, bus_no)
            bt = PSY.ACBusTypes.PQ
        elseif bt == PSY.ACBusTypes.PQ && bus_no in pv_buses.forced &&
               _considers_bustype(pf, bt)
            @warn "Active generators found at bus $bus_name of bus" *
                  " type 1 (PQ), i.e. different than 2 (PV). Consider checking your data " *
                  "inputs." maxlog = PF_MAX_LOG
        end
        per_bus_types[bus_no] = bt
    end

    for (bus_no, (bus_name, bus_vset)) in unsourced
        if _node_has_bus(
            bus_no, pv_buses.possible, bus_reduction_map, reverse_bus_search_map,
        )
            # The sources of the node do not regulate, so nothing there holds the voltage.
            if bus_no != main_ref_bus &&
               !_node_has_bus(
                bus_no, pv_buses.regulating, bus_reduction_map, reverse_bus_search_map,
            )
                push!(demoted, bus_no)
                per_bus_types[bus_no] = PSY.ACBusTypes.PQ
            end
            continue
        end
        note =
            _unsourced_regulator_note(sys, control_on, controlled_devices, bus_no, bus_vset)
        throw(
            ArgumentError(
                "No available sources at bus $bus_name of bus type 2 " *
                "(PV) or 3 (REF). Please change the bus type to PQ.$note",
            ),
        )
    end

    bus_type = Vector{PSY.ACBusTypes.Value}(undef, length(bus_lookup))
    for (bus_no, reduced_bus_nos) in bus_reduction_map
        # pick the "highest" bus type among the reduced buses, where REF > PV > PQ.
        corrected_bus_types =
            [per_bus_types[reduced_bus_no] for reduced_bus_no in reduced_bus_nos]
        push!(corrected_bus_types, per_bus_types[bus_no])
        combined_bus_type = findmax(bt -> BUS_TYPE_PRIORITIES[bt], corrected_bus_types)[1]
        ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, bus_no)
        bus_type[ix] = combined_bus_type
    end
    return (
        bus_type = bus_type,
        demoted = demoted,
        per_bus_types = per_bus_types,
        bus_names = bus_names,
    )
end

handle_zip_loads!(
    ::PowerFlowData,
    ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
) = nothing

handle_zip_loads!(
    data::PowerFlowData,
    ::AbstractDCPowerFlow,
) = convert_zip_to_constant_power!(
    data.bus_active_power_withdrawals,
    data.bus_active_power_constant_current_withdrawals,
    data.bus_active_power_constant_impedance_withdrawals,
    1.0,
) # we could do same for reactive power fields, but it's DC so no need.

##############################################################################
# Matrix Methods #############################################################

"""Matrix multiplication A*x. Written this way because a VirtualPTDF
matrix does not store all of its entries: instead, it calculates
them (or retrieves them from cache), one element or one row at a time."""
function my_mul_mt(
    A::PNM.VirtualPTDF,
    x::Vector{Float64},
)
    y = zeros(length(A.axes[1]))
    for i in 1:length(A.axes[1])
        name_ = A.axes[1][i]
        y[i] = dot(A[name_, :], x)
    end
    return y
end

"""Similar to above: A*X where X is a matrix."""
function my_mul_mt(
    A::PNM.VirtualPTDF,
    X::Matrix{Float64},
)
    n_arcs = length(A.axes[1])
    n_ts = size(X, 2)
    Y = Matrix{Float64}(undef, n_arcs, n_ts)
    for (i, name_) in enumerate(A.axes[1])
        row_i = A[name_, :]
        mul!(view(Y, i, :), X', row_i)
    end
    return Y
end

"""In-place A*X → Y where X is a matrix. Pre-allocated Y avoids per-call allocation."""
function my_mul_mt!(
    Y::Matrix{Float64},
    A::PNM.VirtualPTDF,
    X::Matrix{Float64},
)
    for (i, arc) in enumerate(A.axes[1])
        mul!(view(Y, i, :), X', PNM.get_ptdf_row(A, arc))
    end
    return
end

function _add_gspf_to_ijv!(
    I::Vector{Int},
    J::Vector{Int},
    V::Vector{Float64},
    sys::System,
    gsp_factors::Dict{Tuple{DataType, String}, Float64},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    time_steps_iter::AbstractVector{<:Integer},
)
    for ((gen_type, gen_name), val) in gsp_factors
        val == 0.0 && continue
        gen = PSY.get_component(gen_type, sys, gen_name)
        isnothing(gen) && throw(ArgumentError("$gen_type $gen_name not found"))
        PSY.get_available(gen) || continue
        bus = PSY.get_bus(gen)
        PSY.get_number(bus) in removed_buses && continue
        bus_idx = _get_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        for time_step in time_steps_iter
            push!(I, bus_idx)
            push!(J, time_step)
            push!(V, val)
        end
    end
    return
end

"""
The slack participation `factors` keyed by the concrete type and the name of each component,
so that a device's factor is found under `(typeof(device), PSY.get_name(device))`. A key may
name its component with an abstract type, such as `PSY.ThermalGen`, which `PSY.get_component`
resolves. Throws an `ArgumentError` for a key that names no component of `sys`, whatever its
factor, and for two keys that name the same component. `resolved` caches the concrete key of
each input key across calls.
"""
function _concrete_participation_factors(
    sys::System,
    factors::Dict{Tuple{DataType, String}, Float64},
    resolved::Dict{Tuple{DataType, String}, Tuple{DataType, String}} =
    Dict{Tuple{DataType, String}, Tuple{DataType, String}}(),
)
    concrete = Dict{Tuple{DataType, String}, Float64}()
    for (input_key, val) in factors
        key = get!(resolved, input_key) do
            (gen_type, gen_name) = input_key
            gen = PSY.get_component(gen_type, sys, gen_name)
            if isnothing(gen)
                throw(
                    ArgumentError(
                        "Slack participation factor for $(nameof(gen_type)) $gen_name: the " *
                        "system has no such component.",
                    ),
                )
            end
            return (typeof(gen), PSY.get_name(gen))
        end
        if haskey(concrete, key)
            throw(
                ArgumentError(
                    "Slack participation factors name $(nameof(key[1])) $(key[2]) more " *
                    "than once; expected one factor per component.",
                ),
            )
        end
        concrete[key] = val
    end
    return concrete
end

function make_bus_slack_participation_factors!(
    data::PowerFlowData,
    sys::System,
    generator_slack_participation_factors_input::Dict{Tuple{DataType, String}, Float64},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    time_steps::Int,
    n_buses::Int,
    ::Matrix{PSY.ACBusTypes.Value},
)
    I = Int[]
    J = Int[]
    V = Float64[]

    factors =
        _concrete_participation_factors(sys, generator_slack_participation_factors_input)
    _add_gspf_to_ijv!(
        I,
        J,
        V,
        sys,
        factors,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        1:time_steps,
    )

    data.bus_slack_participation_factors .= sparse(I, J, V, n_buses, time_steps)
    append!(get_computed_gspf(data), repeat([factors], time_steps))
    return
end

function make_bus_slack_participation_factors!(
    data::PowerFlowData,
    sys::System,
    generator_slack_participation_factors_input::Vector{
        Dict{Tuple{DataType, String}, Float64},
    },
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
    time_steps::Int,
    n_buses::Int,
    bus_type::Matrix{PSY.ACBusTypes.Value},
)
    if length(generator_slack_participation_factors_input) == 1
        make_bus_slack_participation_factors!(
            data,
            sys,
            generator_slack_participation_factors_input[1],
            bus_lookup,
            reverse_bus_search_map,
            removed_buses,
            time_steps,
            n_buses,
            bus_type,
        )
        return
    end

    if length(generator_slack_participation_factors_input) > time_steps
        L = length(generator_slack_participation_factors_input)
        @warn(
            "slack_participation_factors has length $L which exceeds time_steps=$time_steps." *
            " Only the first $time_steps entries will be used.",
            maxlog = PF_MAX_LOG,
        )
    end

    if length(generator_slack_participation_factors_input) < time_steps
        throw(
            ArgumentError(
                "slack_participation_factors must have at least the same length as time_steps",
            ),
        )
    end
    resolved = Dict{Tuple{DataType, String}, Tuple{DataType, String}}()
    step_factors = [
        _concrete_participation_factors(sys, factors, resolved) for
        factors in generator_slack_participation_factors_input
    ]
    append!(get_computed_gspf(data), step_factors)

    # A sparse matrix constructor is used here, and the duplicates at the same locations are summed by default.
    # This way, the generator slack participation factors are aggregated per bus.
    I = Int[]
    J = Int[]
    V = Float64[]

    for (time_step, factors) in enumerate(step_factors)
        _add_gspf_to_ijv!(
            I,
            J,
            V,
            sys,
            factors,
            bus_lookup,
            reverse_bus_search_map,
            removed_buses,
            time_step:time_step,
        )
    end

    data.bus_slack_participation_factors .= sparse(I, J, V, n_buses, time_steps)
    return
end

function make_bus_slack_participation_factors!(
    data::PowerFlowData,
    ::System,
    ::Nothing,
    ::Dict{Int, Int},
    ::Dict{Int, Int},
    ::Set{Int},
    time_steps::Int,
    n_buses::Int,
    bus_type::Matrix{PSY.ACBusTypes.Value},
)
    I = Int[]
    J = Int[]
    V = Float64[]

    for time_step in 1:time_steps
        for (ix, bt) in enumerate(bus_type[:, time_step])
            bt == PSY.ACBusTypes.REF || continue
            push!(I, ix)
            push!(J, time_step)
            push!(V, 1.0)
        end
    end

    data.bus_slack_participation_factors .= sparse(I, J, V, n_buses, time_steps)
    return
end

"""Emit the out-of-range voltage-magnitude warning, shared by every validator."""
# @noinline: keep the rare `@warn`/logging codegen out of the per-iteration
# validators so it is compiled once, not duplicated into each hot scan.
@noinline function _warn_vm_out_of_range(
    num_outside_range::Int,
    range::MinMax,
    iter::Integer,
    bus_label::String,
)
    @warn "Iteration $iter: voltage magnitudes outside of range $range at " *
          "$num_outside_range $bus_label buses." maxlog = PF_MAX_LOG
    return
end

"""Precompute, once per solve, the `x`-offsets of PQ/PV buses for the per-bus
block (rectangular CI / mixed CPB) state layout. Bus types and the state
layout are invariant across NR/TR iterations, so this filtering is hoisted out
of the per-iteration validator. `offsets[i]` is the start of bus `i`'s block;
`(e, f) = (x[off], x[off + 1])`. REF is fixed and excluded here."""
function _pqpv_validate_offsets(
    bus_type::AbstractVector{PSY.ACBusTypes.Value},
    offsets::AbstractVector{<:Integer},
)
    validate_offsets = Int[]
    for (i, bt) in enumerate(bus_type)
        if bt == PSY.ACBusTypes.PQ || bt == PSY.ACBusTypes.PV
            push!(validate_offsets, Int(offsets[i]))
        end
    end
    return validate_offsets
end

"""Precompute, once per solve, the `x`-indices holding |V| for PQ buses in the
polar state layout (`x[2i-1]` = |V| of bus `i`). Bus types are invariant
across NR/TR iterations, so this filtering is hoisted out of the per-iteration
validator. Only PQ is checked (PV/REF have |V| pinned to a set-point)."""
_pq_validate_indices(bus_type::AbstractVector{PSY.ACBusTypes.Value}) =
    _pq_validate_indices!(Int[], bus_type)

function _pq_validate_indices!(
    validate_indices::Vector{Int},
    bus_type::AbstractVector{PSY.ACBusTypes.Value},
)
    empty!(validate_indices)
    for (i, bt) in enumerate(bus_type)
        bt == PSY.ACBusTypes.PQ && push!(validate_indices, 2 * i - 1)
    end
    return validate_indices
end

function validate_voltage_magnitudes(
    x::Vector{Float64},
    validate_indices::Vector{Int},
    range::MinMax,
    iter::Int64 = 1,
)
    num_outside_range = 0
    @inbounds for k in validate_indices
        vm = x[k]
        num_outside_range += (vm < range.min) | (vm > range.max)
    end
    num_outside_range > 0 &&
        _warn_vm_out_of_range(num_outside_range, range, iter, "PQ")
    return
end

"""Validate squared voltage magnitudes for the per-bus-block (rectangular CI /
mixed CPB) state layout, scanning the precomputed PQ/PV offset list
([`_pqpv_validate_offsets`](@ref)) instead of re-filtering all buses every
iteration. Unlike the polar check (PQ only), PV is included: `(e, f)` are
genuine state variables for PV here, so |V|² can drift out of range before the
`|V|²−V_set²` row pins it — a flagged PV iterate is a real diagnostic. REF is
fixed and was excluded at offset-precompute time."""
function _validate_squared_voltage_magnitudes(
    x::Vector{Float64},
    validate_offsets::Vector{Int},
    range::MinMax,
    iter::Int64,
)
    lo = range.min^2
    hi = range.max^2
    num_outside_range = 0
    @inbounds for o in validate_offsets
        v2 = x[o] * x[o] + x[o + 1] * x[o + 1]
        num_outside_range += (v2 < lo) | (v2 > hi)
    end
    num_outside_range > 0 &&
        _warn_vm_out_of_range(num_outside_range, range, iter, "PQ/PV")
    return
end

"""Weighted dot product of two vectors."""
function wdot(
    wx::Vector{Float64},
    x::Vector{Float64},
    wy::Vector{Float64},
    y::Vector{Float64},
)
    acc = 0.0
    @inbounds @simd for i in eachindex(x, y, wx, wy)
        acc += wx[i] * x[i] * wy[i] * y[i]
    end
    return acc
end

"""Weighted norm of two vectors."""
function wnorm(w::Vector{Float64}, x::Vector{Float64})
    acc = 0.0
    # Plain sum-of-abs2; PF magnitudes are O(1)–O(1e2), so LinearAlgebra's overflow-rescaling is unnecessary.
    @inbounds @simd for i in eachindex(w, x)
        acc += abs2(w[i] * x[i])
    end
    return sqrt(acc)
end
"""For pretty printing floats in debugging messages."""
siground(x::Float64) = round(x; sigdigits = 3)

signorm(x::Vector{Float64}; p::Real = 2) = siground(LinearAlgebra.norm(x, p))
print_signorms(x::Vector{Float64}; intro::String = "", ps::Vector{Float64} = [2]) =
    @info "$intro norm: " * join(["$(signorm(x; p = p)) [L$p]" for p in ps], ", ")

# Whether `Jv` has the sparsity pattern a factorization cache (fields `m`, `n`, `colptr`,
# `rowval`) was built for, so its symbolic factorization can be reused.
function _same_sparsity(cache, Jv::SparseMatrixCSC)
    return size(Jv, 1) == cache.m && size(Jv, 2) == cache.n &&
           Jv.colptr == cache.colptr && Jv.rowval == cache.rowval
end

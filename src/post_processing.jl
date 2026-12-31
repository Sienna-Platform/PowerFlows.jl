_counts_as_source(::PSY.StaticInjection) = true
_counts_as_source(::PSY.ElectricLoad) = false
# temporary workaround for FACTSControlDevice
_counts_as_source(::PSY.FACTSControlDevice) = false
# A lowered DC network sets the converter's power, so redistribution must not give it a share.
_counts_as_source(::PowerFlowEvaluationModel, source::PSY.StaticInjection) =
    _counts_as_source(source)
_counts_as_source(pf::AbstractACPowerFlow, x::PSY.InterconnectingConverter) =
    _contributes_active_power(pf, x)

function _is_available_source(x, bus::PSY.ACBus)
    return PSY.get_available(x) && PSY.get_bus(x) == bus && _counts_as_source(x)
end

"""Available non-load, non-FACTS injectors bucketed by bus number, built once so REF/PV
redistribution does not rescan every `StaticInjection` in `sys` per bus. The devices of each
bus are sorted by type name, then name, so that a split that breaks a tie by device order
gives the same device for any component order of `sys`, in the generator outputs and in
`update_system!` alike."""
function _build_bus_injector_map(pf::PowerFlowEvaluationModel, sys::PSY.System)
    bus_injectors = Dict{Int, Vector{PSY.StaticInjection}}()
    for x in PSY.get_available_components(PSY.StaticInjection, sys)
        _counts_as_source(pf, x) || continue
        bus_no = PSY.get_number(PSY.get_bus(x))
        push!(get!(() -> PSY.StaticInjection[], bus_injectors, bus_no), x)
    end
    for devices in values(bus_injectors)
        sort!(devices; by = d -> (nameof(typeof(d)), PSY.get_name(d)))
    end
    return bus_injectors
end

_bus_sources(bus::PSY.ACBus, bus_injectors::Dict{Int, Vector{PSY.StaticInjection}}) =
    get(bus_injectors, PSY.get_number(bus), PSY.StaticInjection[])

"""
    _holds_fixed_active_power(device::PSY.StaticInjection) -> Bool

Whether the active power of `device` at a REF bus is fixed, so the redistribution keeps it: the
DC power order of a converter whose DC network the power flow does not model, or the zero
active power of a `SynchronousCondenser`.
"""
_holds_fixed_active_power(::PSY.StaticInjection) = false
_holds_fixed_active_power(::PSY.InterconnectingConverter) = true
_holds_fixed_active_power(::PSY.SynchronousCondenser) = true

function _only_fixed_active_power_error(
    bus::PSY.ACBus,
    fixed::Vector{<:PSY.StaticInjection},
    fixed_power::Vector{Float64},
    P_gen::Float64,
)
    devices = join(
        ["$(_device_label(d)) ($p)" for (d, p) in zip(fixed, fixed_power)],
        ", ",
    )
    return ArgumentError(
        "Bus $(PSY.get_name(bus)) is a REF bus whose only devices have a fixed active " *
        "power: $devices. A converter holds its DC power order when the power flow does " *
        "not model the DC network, and a synchronous condenser holds zero, so no device " *
        "at the bus can take the rest of the solved injection, P = $P_gen. Expected " *
        "another source at the REF bus, or model the DC network.",
    )
end

"""Returns a dictionary of bus index to power contribution at that bus from FixedAdmittance
components, as a tuple of (active power, reactive power)."""
function _calculate_fixed_admittance_powers(
    sys::PSY.System,
    data::PowerFlowData,
    time_step::Int,
)
    busIxToFAPower = Dict{Int64, Tuple{Float64, Float64}}()
    for l in PSY.get_available_components(PSY.FixedAdmittance, sys)
        _with_bus_ix(data, l) do bus_ix
            Vm_squared = get_bus_magnitude(data)[bus_ix, time_step]^2
            sumSoFar = get(busIxToFAPower, bus_ix, (0.0, 0.0))
            y1, y2 = real(PSY.get_Y(l)), imag(PSY.get_Y(l))
            busIxToFAPower[bus_ix] =
                (sumSoFar[1] + y1 * Vm_squared, sumSoFar[2] - y2 * Vm_squared)
        end
    end
    return busIxToFAPower
end

"""Place the residual a split could not assign on the devices with headroom in its direction,
largest headroom first. `values` holds the powers of `devices` and `limits` their limits, both
aligned with `devices`; only `values` changes. When every device is at its limit, the
widest-range device takes the rest past its limit with a warning, so the powers keep summing to
the solved bus injection."""
function _place_residual!(
    values::Vector{Float64},
    limits::Vector{PSY.MinMax},
    residual::Float64,
    devices::Vector{<:PSY.StaticInjection},
    bus::PSY.ACBus,
    quantity::String,
)
    rooms = if residual > 0.0
        [lim.max - value for (value, lim) in zip(values, limits)]
    else
        [value - lim.min for (value, lim) in zip(values, limits)]
    end
    remaining = residual
    for i in sortperm(rooms; rev = true)
        room = rooms[i]
        room <= BOUNDS_TOLERANCE && break
        share = copysign(min(abs(remaining), room), residual)
        values[i] += share
        remaining -= share
        isapprox(remaining, 0.0; atol = ISAPPROX_ZERO_TOLERANCE) && return
    end
    # Every device is at its limit here: the loop either drained a device or stopped at one
    # with no room.
    i = argmax(j -> limits[j].max - limits[j].min, eachindex(limits))
    values[i] += remaining
    set_point = values[i]
    lim = limits[i]
    if !(lim.min - BOUNDS_TOLERANCE <= set_point <= lim.max + BOUNDS_TOLERANCE)
        @warn "Bus $(PSY.get_name(bus)): $quantity residual $remaining exceeds the devices' " *
              "limits; units at their limit: $(join(PSY.get_name.(devices), ", ")). " *
              "Unit $(PSY.get_name(devices[i])) set to $quantity = $set_point outside " *
              "[$(lim.min), $(lim.max)]." maxlog = PF_MAX_LOG
    end
    return
end

# A `Source` beside other devices keeps its setpoint, and the other devices share the rest of
# the bus power. `n_devices` counts the devices at the bus that may share it: for P the devices
# without a fixed active power, for Q the contributing devices that regulate.
_keeps_setpoint(::PSY.StaticInjection, n_devices::Int) = false
_keeps_setpoint(::PSY.Source, n_devices::Int) = n_devices > 1

_keeps_active_power(device::PSY.StaticInjection, n_devices::Int) =
    _holds_fixed_active_power(device) || _keeps_setpoint(device, n_devices)

# A device that does not regulate the voltage of its bus (`_regulates_voltage`) keeps its
# reactive power setpoint in the Q split.
_keeps_reactive_power(device::PSY.StaticInjection, n_devices::Int) =
    !contributes_reactive_power(device) || _keeps_setpoint(device, n_devices) ||
    !_regulates_voltage(device)

_regulates_reactive_power(device::PSY.StaticInjection) =
    contributes_reactive_power(device) && _regulates_voltage(device)

"""
    _keeps_null_reactive_setpoint(device::PSY.StaticInjection) -> Bool

Whether the write-back of the Q split leaves the null reactive power setpoint of `device`
null: `device` regulates through its null setpoint, and a written share would end that
([`_regulates_with_setpoint`](@ref)). Such a unit keeps regulating, and its share is not
written to the `System`.
"""
_keeps_null_reactive_setpoint(device::PSY.StaticInjection) =
    !_has_reactive_setpoint(device) && !_regulates_with_setpoint(device)

"""The indices of the devices at REF bus `bus` without a fixed active power
([`_holds_fixed_active_power`](@ref)), and the part of `P_gen` left for them. `start` holds the
input active power of `devices`. Errors when the devices with a fixed active power are the only
devices at the bus."""
function _split_fixed_active_power(
    devices::Vector{<:PSY.StaticInjection},
    P_gen::Float64,
    bus::PSY.ACBus,
    start::Vector{Float64},
)
    fixed = findall(_holds_fixed_active_power, devices)
    others = findall(!_holds_fixed_active_power, devices)
    if isempty(fixed)
        return others, P_gen
    end
    P_rest = P_gen - sum(start[fixed])
    if isempty(others)
        throw(_only_fixed_active_power_error(bus, devices[fixed], start[fixed], P_rest))
    end
    return others, P_rest
end

_in_device_order(values::Vector{Float64}, order::Vector{Int}) = values[invperm(order)]

"""The power of `sources`, the devices of `bus` that keep their setpoints while no other device
there shares `quantity`: each keeps its setpoint in `setpoints` as far as `residual`, the solved
power less the sum of the setpoints, allows, and [`_place_residual!`](@ref) places the residual
within `limits`."""
function _place_on_sources(
    sources::Vector{<:PSY.StaticInjection},
    setpoints::Vector{Float64},
    residual::Float64,
    limits::Vector{PSY.MinMax},
    bus::PSY.ACBus,
    quantity::String,
)
    values = copy(setpoints)
    if !isapprox(residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        _place_residual!(values, limits, residual, sources, bus, quantity)
    end
    return values
end

"""The active power of `sources`, the only devices of REF bus `bus` that share `P_gen`. With
slack participation factors on them, they share `P_gen` less their setpoints by the factors
(`_share_by_participation`). Otherwise each keeps its setpoint as far as `P_gen` allows
([`_place_on_sources`](@ref)); a `Source` has no active power limits in the power flow, so one
`Source` takes the whole difference."""
function _sources_active_power(
    sources::Vector{<:PSY.StaticInjection},
    setpoints::Vector{Float64},
    P_gen::Float64,
    participation::Union{Nothing, Dict{Tuple{DataType, String}, Float64}},
    bus::PSY.ACBus,
)
    factors = _participation_factors(participation, sources, bus)
    if !isempty(factors)
        return _share_by_participation(sources, setpoints, P_gen, factors, bus)
    end
    return _place_on_sources(
        sources,
        setpoints,
        P_gen - sum(setpoints),
        PSY.MinMax[get_active_power_limits_for_power_flow(d) for d in sources],
        bus,
        "P",
    )
end

"""
    _split_active_power(devices, P_gen, participation, bus, max_iterations, start) -> Vector{Float64}

Split the solved active power `P_gen` of `bus` across `devices`, the available devices at the
bus, by the P rules of [Setpoints and the Outputs Artifact](@ref). `participation` maps
`(component type, name)` to a slack participation factor, or is `nothing`. `start` holds the
input active power of `devices`, their start values by default. A residual beyond
the limits goes to the devices with headroom, and several `Source`s alone share the rest as
[`_sources_active_power`](@ref) does, so the result always sums to `P_gen`. Returns their
active power in per unit on the system base, aligned with `devices`. Writes nothing to the
`System`.
"""
function _split_active_power(
    devices::Vector{<:PSY.StaticInjection},
    P_gen::Float64,
    participation::Union{Nothing, Dict{Tuple{DataType, String}, Float64}},
    bus::PSY.ACBus,
    max_iterations::Int,
    start::Vector{Float64} = Float64[_active_start(d) for d in devices],
)
    others, P_rest = _split_fixed_active_power(devices, P_gen, bus, start)
    active_power = copy(start)
    n_others = length(others)
    kept = filter(i -> _keeps_setpoint(devices[i], n_others), others)
    sharing = filter(i -> !_keeps_setpoint(devices[i], n_others), others)
    if !isempty(kept)
        if isempty(sharing)
            active_power[kept] .= _sources_active_power(
                devices[kept],
                active_power[kept],
                P_rest,
                participation,
                bus,
            )
            return active_power
        end
        P_rest -= sum(active_power[kept])
        @warn(
            "Found sources and non-source devices at the same bus. Active power re-distribution is not well defined for this case. Source active power will remain unchanged and remaining active power will be re-distributed among non-source devices.",
            maxlog = PF_MAX_LOG,
        )
    end
    if isempty(sharing)
        error("No devices in bus $(PSY.get_name(bus))")
    end
    active_power[sharing] .= _share_active_power(
        devices[sharing],
        active_power[sharing],
        P_rest,
        participation,
        bus,
        max_iterations,
    )
    return active_power
end

function _share_active_power(
    devices::Vector{<:PSY.StaticInjection},
    active_power::Vector{Float64},
    P_gen::Float64,
    participation::Union{Nothing, Dict{Tuple{DataType, String}, Float64}},
    bus::PSY.ACBus,
    max_iterations::Int,
)
    if length(devices) == 1
        return [P_gen]
    end
    factors = _participation_factors(participation, devices, bus)
    if !isempty(factors)
        return _share_by_participation(devices, active_power, P_gen, factors, bus)
    end
    return _share_by_limits(devices, P_gen, bus, max_iterations)
end

_participation_factors(
    ::Nothing,
    ::Vector{<:PSY.StaticInjection},
    ::PSY.ACBus,
) = Pair{Int, Float64}[]

"""The positions in `devices` that have a slack participation factor, with their factors."""
function _participation_factors(
    participation::Dict{Tuple{DataType, String}, Float64},
    devices::Vector{<:PSY.StaticInjection},
    bus::PSY.ACBus,
)
    factors = Pair{Int, Float64}[]
    for (i, device) in enumerate(devices)
        key = (typeof(device), PSY.get_name(device))
        if haskey(participation, key)
            push!(factors, i => participation[key])
        end
    end
    if isempty(factors)
        @debug "No devices with slack factors for bus $(PSY.get_name(bus))"
    end
    return factors
end

function _share_by_participation(
    devices::Vector{<:PSY.StaticInjection},
    active_power::Vector{Float64},
    P_gen::Float64,
    factors::Vector{Pair{Int, Float64}},
    bus::PSY.ACBus,
)
    to_redistribute = P_gen - sum(active_power)
    sum_bus_factors = sum(last, factors)
    if iszero(sum_bus_factors)
        participants = join(
            [_device_label(devices[i]) for (i, _) in factors],
            ", ",
        )
        error(
            "Generator slack participation factors at REF bus $(PSY.get_name(bus)) sum to " *
            "zero across $(length(factors)) device(s) ($participants), so they cannot " *
            "absorb the slack P = $to_redistribute. Expected a nonzero sum of factors at " *
            "the bus.",
        )
    end
    shares = copy(active_power)
    for (i, factor) in factors
        shares[i] = active_power[i] + to_redistribute * factor / sum_bus_factors
    end
    return shares
end

function _share_by_limits(
    devices::Vector{<:PSY.StaticInjection},
    P_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
)
    order = sortperm(devices; by = x -> get_active_power_limits_for_power_flow(x).max)
    sorted = devices[order]
    limits = PSY.MinMax[get_active_power_limits_for_power_flow(d) for d in sorted]
    sum_basepower = sum([g.max for g in limits])
    if !isfinite(sum_basepower)
        unbounded = [
            "$(typeof(d)) $(PSY.get_name(d))" for
            (d, lim) in zip(sorted, limits) if !isfinite(lim.max)
        ]
        error(
            "Bus $(PSY.get_name(bus)): the devices $(join(unbounded, ", ")) have no " *
            "finite active power limit, so the proportional split of P = $P_gen is " *
            "undefined. Set their output active power limits or use slack " *
            "participation factors.",
        )
    end
    if iszero(sum_basepower)
        error(
            "Bus $(PSY.get_name(bus)): the active power limits of its devices sum to " *
            "$sum_basepower, so they cannot absorb P = $P_gen.",
        )
    end
    p = zeros(length(sorted))
    p_residual = P_gen
    units_at_limit = Vector{Int}()
    for (ix, d) in enumerate(sorted)
        p_limits = limits[ix]
        part_factor = p_limits.max / sum_basepower
        p_frac = P_gen * part_factor
        p_set_point = clamp(p_frac, p_limits.min, p_limits.max)
        if (p_frac >= p_limits.max - BOUNDS_TOLERANCE) ||
           (p_frac <= p_limits.min + BOUNDS_TOLERANCE)
            push!(units_at_limit, ix)
            @warn(
                "Unit $(PSY.get_name(d)) set at the limit $(p_set_point). P_max = $(p_limits.max) P_min = $(p_limits.min)",
                maxlog = PF_MAX_LOG,
            )
        end
        p[ix] = p_set_point
        p_residual -= p_set_point
    end

    if !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        @debug "Ref Bus voltage residual $p_residual"
        it = 0
        while !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            if length(units_at_limit) + 1 >= length(sorted)
                break
            end
            removed_power = sum(limits[ix].max for ix in units_at_limit; init = 0.0)
            free_capacity = sum_basepower - removed_power
            iszero(free_capacity) && error(
                "Bus $(PSY.get_name(bus)): the devices not at their limit have no active " *
                "power capacity to absorb the residual P = $p_residual.",
            )
            reallocated_p = 0.0
            for (ix, d) in enumerate(sorted)
                ix ∈ units_at_limit && continue
                p_limits = limits[ix]
                part_factor = p_limits.max / free_capacity
                current_p = p[ix]
                p_target = p_residual * part_factor + current_p
                p_set_point = clamp(p_target, p_limits.min, p_limits.max)
                if (p_target >= p_limits.max - BOUNDS_TOLERANCE) ||
                   (p_target <= p_limits.min + BOUNDS_TOLERANCE)
                    push!(units_at_limit, ix)
                    @warn(
                        "Unit $(PSY.get_name(d)) set at the limit $(p_set_point). P_max = $(p_limits.max) P_min = $(p_limits.min)",
                        maxlog = PF_MAX_LOG,
                    )
                end
                p[ix] = p_set_point
                reallocated_p += p_set_point - current_p
            end
            p_residual -= reallocated_p
            it += 1
            if it > max_iterations
                @warn(
                    "Maximum number of iterations for P-redistribution reached at bus $(PSY.get_name(bus)). Number of devices at P limit are: $(length(units_at_limit)) of $(length(sorted)) available devices",
                    maxlog = PF_MAX_LOG,
                )
                break
            end
        end
        if !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            _place_residual!(p, limits, p_residual, sorted, bus, "P")
        end
    end
    return _in_device_order(p, order)
end

"""
    _split_reactive_power(devices, active_power, Q_gen, bus, max_iterations) -> Vector{Float64}

Split the reactive power `Q_gen` of PV or REF bus `bus` across `devices`, the available devices
at the bus, by the Q rules of [Setpoints and the Outputs Artifact](@ref). `active_power` holds
their active power, aligned with `devices`, and its magnitude sets their shares. A device that contributes no
reactive power gets 0.0, and a device with no Q control (both Q limits zero) starts at its
setpoint, which a residual can move toward zero. A residual that the sharing devices cannot
take goes to the devices with headroom ([`_place_residual!`](@ref)); when every device keeps its
setpoint, the difference to `Q_gen` goes there too ([`_place_on_sources`](@ref)). So the result
always sums to `Q_gen`. Returns their reactive power in per unit on the system base, aligned
with `devices`. Writes nothing to the `System`. Throw an `ArgumentError` when `active_power`
does not have one value per device.
"""
function _split_reactive_power(
    devices::Vector{<:PSY.StaticInjection},
    active_power::Vector{Float64},
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
)
    @debug "Reactive Power Distribution $(PSY.get_name(bus))"
    if length(active_power) != length(devices)
        throw(
            ArgumentError(
                "Bus $(PSY.get_name(bus)): expected one active power per device, got " *
                "$(length(active_power)) values for $(length(devices)) devices.",
            ),
        )
    end
    reactive_power = zeros(length(devices))
    contributing = findall(contributes_reactive_power, devices)
    n_regulating = count(_regulates_reactive_power, devices)
    keeps = Bool[_keeps_reactive_power(devices[i], n_regulating) for i in contributing]
    kept = contributing[keeps]
    sharing = contributing[.!keeps]
    for i in kept
        reactive_power[i] = _reactive_start(devices[i])
    end
    if !isempty(kept)
        Q_kept = sum(reactive_power[kept])
        if isempty(sharing)
            reactive_power[kept] .= _place_on_sources(
                devices[kept],
                reactive_power[kept],
                Q_gen - Q_kept,
                PSY.MinMax[
                    get_reactive_power_limits_for_power_flow(d) for d in devices[kept]
                ],
                bus,
                "Q",
            )
            return reactive_power
        end
        Q_gen -= Q_kept
        if any(i -> _keeps_setpoint(devices[i], n_regulating), kept)
            @warn(
                "Found sources and non-source devices at the same bus. Reactive power re-distribution is not well defined for this case. Source reactive power will remain unchanged and remaining reactive power will be re-distributed among non-source devices.",
                maxlog = PF_MAX_LOG,
            )
        end
    end
    if isempty(sharing)
        error("No devices in bus $(PSY.get_name(bus))")
    end
    reactive_power[sharing] .= _share_reactive_power(
        devices[sharing],
        active_power[sharing],
        Q_gen,
        bus,
        max_iterations,
    )
    return reactive_power
end

_has_no_q_control(limits::PSY.MinMax) =
    isapprox(limits.max, 0.0; atol = BOUNDS_TOLERANCE) &&
    isapprox(limits.min, 0.0; atol = BOUNDS_TOLERANCE)

function _share_reactive_power(
    devices::Vector{<:PSY.StaticInjection},
    active_power::Vector{Float64},
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
)
    if length(devices) == 1
        @debug "Only one generator in the bus"
        q_limits = get_reactive_power_limits_for_power_flow(only(devices), u"SU")
        if !(q_limits.min - BOUNDS_TOLERANCE <= Q_gen <= q_limits.max + BOUNDS_TOLERANCE)
            @warn "Reactive power at ref bus is outside limits." maxlog = PF_MAX_LOG
        end
        return [Q_gen]
    end
    order = sortperm(devices; by = x -> get_reactive_power_limits_for_power_flow(x).max)
    sorted = devices[order]
    # A machine can absorb active power, so the magnitude sets its share.
    p = abs.(active_power[order])
    total_active_power = 0.0
    for (d, p_d) in zip(sorted, p)
        if PSY.get_available(d)
            total_active_power += p_d
        end
    end

    q = Float64[_reactive_start(d) for d in sorted]
    limits = PSY.MinMax[get_reactive_power_limits_for_power_flow(d) for d in sorted]

    if isapprox(total_active_power, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        @debug "Total Active Power Output at the bus is $(total_active_power). Using Unit's Base Power"
        free = findall(!_has_no_q_control, limits)
        if isempty(free)
            free = collect(eachindex(sorted))
            q .= 0.0
        end
        held = setdiff(eachindex(sorted), free)
        base_power = Float64[PSY.get_base_power(d, u"NU") for d in sorted[free]]
        q[free] .= (Q_gen - sum(q[held])) .* base_power ./ sum(base_power)
        return _in_device_order(q, order)
    end

    q_residual = Q_gen
    units_at_limit = Vector{Int}()

    for (ix, d) in enumerate(sorted)
        q_limits = limits[ix]
        if _has_no_q_control(q_limits)
            push!(units_at_limit, ix)
            @info(
                "Unit $(PSY.get_name(d)) has no Q control capability. Q_max = $(q_limits.max) Q_min = $(q_limits.min)",
                maxlog = PF_MAX_LOG,
            )
            q_residual -= q[ix]
            continue
        end

        fraction = p[ix] / total_active_power

        if iszero(fraction)
            q[ix] = 0.0
            continue
        else
            PSY.InfrastructureSystems.@assert_op fraction > 0
        end

        q_frac = Q_gen * fraction
        q_set_point = clamp(q_frac, q_limits.min, q_limits.max)

        if (q_frac >= q_limits.max - BOUNDS_TOLERANCE) ||
           (q_frac <= q_limits.min + BOUNDS_TOLERANCE)
            push!(units_at_limit, ix)
            @warn(
                "Unit $(PSY.get_name(d)) set at the limit $(q_set_point). Q_max = $(q_limits.max) Q_min = $(q_limits.min)",
                maxlog = PF_MAX_LOG,
            )
        end

        q[ix] = q_set_point
        q_residual -= q_set_point
    end

    if !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        it = 0
        while !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            if length(units_at_limit) + 1 >= length(sorted)
                @debug "At most one device not at the limit in Bus"
                break
            end
            removed_power = sum(p[units_at_limit])
            n_free = length(sorted) - length(units_at_limit)
            reallocated_q = 0.0
            for (ix, d) in enumerate(sorted)
                ix ∈ units_at_limit && continue
                q_limits = limits[ix]

                if removed_power < total_active_power
                    fraction = p[ix] / (total_active_power - removed_power)
                elseif isapprox(removed_power, total_active_power)
                    fraction = 1 / n_free
                else
                    error("Remove power can't be larger than the total active power")
                end

                if iszero(fraction)
                    continue
                else
                    PSY.InfrastructureSystems.@assert_op fraction > 0
                end
                current_q = q[ix]
                q_frac = q_residual * fraction
                q_set_point = clamp(q_frac + current_q, q_limits.min, q_limits.max)
                # Assign new capacity based on the limits and the fraction
                reallocated_q += q_set_point - current_q
                if ((q_frac + current_q) >= q_limits.max - BOUNDS_TOLERANCE) ||
                   ((q_frac + current_q) <= q_limits.min + BOUNDS_TOLERANCE)
                    push!(units_at_limit, ix)
                    @warn(
                        "Unit $(PSY.get_name(d)) set at the limit $(q_set_point). Q_max = $(q_limits.max) Q_min = $(q_limits.min)",
                        maxlog = PF_MAX_LOG,
                    )
                end

                q[ix] = q_set_point
            end
            q_residual -= reallocated_q
            if isapprox(q_residual, 0; atol = ISAPPROX_ZERO_TOLERANCE)
                break
            end
            it += 1
            if it > max_iterations
                @warn(
                    "Maximum number of iterations for Q-redistribution reached. Number of devices at Q limit are: $(length(units_at_limit)) of $(length(sorted)) available devices",
                    maxlog = PF_MAX_LOG,
                )
                break
            end
        end
    end

    if !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        _place_residual!(q, limits, q_residual, sorted, bus, "Q")
    end

    @assert isapprox(sum(q), Q_gen; atol = ISAPPROX_ZERO_TOLERANCE)

    return _in_device_order(q, order)
end

# Whether `sources`, the devices that share a bus power, are all `Source`s that keep their
# setpoints, so that the split has no device to give a difference to.
_only_setpoint_sources(sources::Vector{<:PSY.StaticInjection}) =
    !isempty(sources) && all(d -> _keeps_setpoint(d, length(sources)), sources)

_setpoints_listing(
    sources::Vector{<:PSY.StaticInjection},
    quantity::String,
    start::F,
) where {F <: Function} =
    join(["$(_device_label(d)) ($quantity = $(start(d)))" for d in sources], ", ")

"""Throw when the devices at REF bus `bus` without a fixed active power are several `Source`s
whose active power setpoints do not sum to the part of `P_gen` left for them within 0.001. The
redistribution keeps the setpoint of each such `Source`, so it has no device to give the
difference to. The reactive power is checked apart
([`_check_sources_supply_reactive_power`](@ref)), as a device with a fixed active power, such
as a condenser, can still share it."""
function _check_sources_supply_active_power(
    devices::Vector{<:PSY.StaticInjection},
    P_gen::Float64,
    bus::PSY.ACBus,
    start::Vector{Float64},
)
    others, P_rest = _split_fixed_active_power(devices, P_gen, bus, start)
    sources = devices[others]
    _only_setpoint_sources(sources) || return
    P_sources = sum(_active_start, sources)
    if isapprox(P_sources, P_rest; atol = 0.001)
        @warn(
            "Only sources share the active power at REF bus $(PSY.get_name(bus)) --- no " *
            "redistribution of active power will take place",
            maxlog = PF_MAX_LOG,
        )
        return
    end
    listed = _setpoints_listing(sources, "P", _active_start)
    error(
        "Sources do not match P requirements for REF bus $(PSY.get_name(bus)): $listed " *
        "sum to P = $P_sources, but the solved bus needs P = $P_rest from them. Every " *
        "device at the bus without a fixed active power is a Source that keeps its " *
        "setpoint, so expected the setpoints to sum to the solved P within 0.001.",
    )
end

"""Throw when the devices at `bus` that regulate are several `Source`s whose setpoints do not
sum to the solved `Q_gen`, less the setpoints of the units that do not regulate, within 0.001.
The redistribution keeps the setpoint of each such device, so it has no device to give the
difference to. `bus_type` is the type of `bus` in the solve."""
function _check_sources_supply_reactive_power(
    devices::Vector{<:PSY.StaticInjection},
    Q_gen::Float64,
    bus::PSY.ACBus,
    bus_type::PSY.ACBusTypes.Value,
)
    sources = filter(_regulates_reactive_power, devices)
    _only_setpoint_sources(sources) || return
    fixed = filter(d -> contributes_reactive_power(d) && !_regulates_voltage(d), devices)
    Q_fixed = sum(_reactive_start, fixed; init = 0.0)
    Q_sources = sum(_reactive_start, sources)
    if isapprox(Q_sources, Q_gen - Q_fixed; atol = 0.001)
        @warn(
            "Only sources regulate at $bus_type bus $(PSY.get_name(bus)) --- no " *
            "redistribution of reactive power will take place",
            maxlog = PF_MAX_LOG,
        )
        return
    end
    listed = _setpoints_listing(sources, "Q", _reactive_start)
    error(
        "Sources do not match Q requirements for $bus_type bus $(PSY.get_name(bus)): " *
        "$listed sum to Q = $Q_sources, but the solved Q of the bus is $Q_gen and the " *
        "units that do not regulate hold Q = $Q_fixed. Every device at the bus that " *
        "regulates is a Source that keeps its setpoint, so expected the setpoints to sum " *
        "to the solved Q less the Q of the units that do not regulate, within 0.001.",
    )
end

# Writes the share of each device that shares the bus Q, and the value of a device that keeps
# its setpoint only when the split moved it, which happens when no device at the bus shares.
# A unit that `_keeps_null_reactive_setpoint` is never written, so it keeps regulating.
function _set_reactive_power_split!(
    devices::Vector{<:PSY.StaticInjection},
    reactive_power::Vector{Float64},
)
    n_regulating = count(_regulates_reactive_power, devices)
    for (device, q) in zip(devices, reactive_power)
        if _writes_reactive_split(device, n_regulating, q)
            set_reactive_power_input!(device, q)
        end
    end
    return
end

_writes_reactive_split(device::PSY.StaticInjection, n_regulating::Int, q::Float64) =
    contributes_reactive_power(device) && !_keeps_null_reactive_setpoint(device) &&
    (!_keeps_reactive_power(device, n_regulating) || q != _reactive_start(device))

"""Write the split `active_power` of a solved bus P onto `devices`. A device that keeps its active
power is written only when the split moved it, and a device with a fixed active power is never
written."""
function _set_active_power_split!(
    devices::Vector{<:PSY.StaticInjection},
    active_power::Vector{Float64},
    start::Vector{Float64},
)
    n_others = count(!_holds_fixed_active_power, devices)
    for (device, p, p_start) in zip(devices, active_power, start)
        if _holds_fixed_active_power(device)
            continue
        end
        if !_keeps_active_power(device, n_others) || p != p_start
            set_active_power_input!(device, p)
        end
    end
    return
end

"""Write the split of the solved P and Q of REF bus `bus` (see [`_split_active_power`](@ref)
and [`_split_reactive_power`](@ref)) onto its devices. `participation` holds the slack
participation factors and `start` the input active power of the devices. A device that keeps its
active power is written only when the split moved it. A device that keeps its reactive power is written only when the split
moved it, and a unit that [`_keeps_null_reactive_setpoint`](@ref) keeps its null reactive
power setpoint. Throws, before writing, when `Source`s that keep their setpoints cannot supply
the solved P or Q ([`_check_sources_supply_active_power`](@ref),
[`_check_sources_supply_reactive_power`](@ref))."""
function _power_redistribution_ref(
    ::PSY.System,
    P_gen::Float64,
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
    participation::Dict{Tuple{DataType, String}, Float64} =
    Dict{Tuple{DataType, String}, Float64}(),
    start::Vector{Float64} =
    Float64[_active_start(d) for d in _bus_sources(bus, bus_injectors)],
)
    devices = _bus_sources(bus, bus_injectors)
    if isempty(_participation_factors(participation, devices, bus))
        _check_sources_supply_active_power(devices, P_gen, bus, start)
    end
    _check_sources_supply_reactive_power(devices, Q_gen, bus, PSY.ACBusTypes.REF)
    active_power =
        _split_active_power(devices, P_gen, participation, bus, max_iterations, start)
    _set_active_power_split!(devices, active_power, start)
    reactive_power =
        _split_reactive_power(devices, active_power, Q_gen, bus, max_iterations)
    _set_reactive_power_split!(devices, reactive_power)
    return
end

"""Write the split of the solved Q of PV bus `bus` (see [`_split_reactive_power`](@ref)) onto
its devices. The shares follow their active power setpoints. A device that
keeps its setpoint is written only when the split moved it, and a unit that
[`_keeps_null_reactive_setpoint`](@ref) keeps its null setpoint. Throws, before writing, when
`Source`s that keep their setpoints cannot supply the solved Q
([`_check_sources_supply_reactive_power`](@ref))."""
function _reactive_power_redistribution_pv(
    ::PSY.System,
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
)
    devices = filter(contributes_reactive_power, _bus_sources(bus, bus_injectors))
    _check_sources_supply_reactive_power(devices, Q_gen, bus, PSY.ACBusTypes.PV)
    active_power = Float64[_active_start(d) for d in devices]
    reactive_power =
        _split_reactive_power(devices, active_power, Q_gen, bus, max_iterations)
    _set_reactive_power_split!(devices, reactive_power)
    return
end

"""
    _solve_series_interior_voltages(segment_sequence, equivalent_arc, V_endpoints, nrd)

Solve for the complex voltages at the interior nodes of a series chain by constructing and
solving the tridiagonal system. Returns a `Vector{ComplexF64}` of length `n-1` where `n`
is the number of segments (i.e. one voltage per interior node).

# Method

Number the nodes in the series segment 0, 1, ..., n. Number the segments by
their concluding node: 1, 2, ... n. The currents in the segments are given by:

```math
\\begin{bmatrix} y^i_{ff} & y^i_{ft} \\\\ y^i_{tf} & y^i_{tt} \\end{bmatrix}
\\begin{bmatrix} V_{i-1} \\\\ V_i \\end{bmatrix} =
\\begin{bmatrix} I_{i-1, i} \\\\ I_{i, i-1} \\end{bmatrix}
```

where upper indices denote the segment number.

There are no loads or generators at the internal nodes, so ``I_{i, i+1} + I_{i, i-1} = 0``.
Substitute the above expressions for the currents and group by ``V_i``:

```math
y^i_{tf} V_{i-1} + (y_{tt}^i + y_{ff}^{i+1}) V_i + y_{ft}^{i+1} V_{i+1} = 0
```

For ``i = 1`` and ``i = n-1``, move the terms involving ``V_0`` and ``V_n`` (known) to
the other side. This gives a tridiagonal system for ``x = [V_1, \\ldots, V_{n-1}]``:

```math
A x = [-y^1_{tf} V_0, 0, \\ldots, 0, -y^{n}_{ft} V_n]
```

where ``A`` has diagonal entries ``y_{tt}^i + y_{ff}^{i+1}``, subdiagonal
entries ``y_{tf}^{i+1}``, and superdiagonal entries ``y_{ft}^i``.

In the implementation, ``y_{11}`` is used instead of ``y_{ff}``, ``y_{12}`` instead of
``y_{ft}``, etc.
"""
function _solve_series_interior_voltages(
    segment_sequence::PNM.BranchesSeries,
    equivalent_arc::Tuple{Int, Int},
    V_endpoints::Tuple{ComplexF64, ComplexF64},
    nrd::PNM.NetworkReductionData,
)
    chain_len = length(segment_sequence)
    nbuses = chain_len + 1
    d = zeros(ComplexF64, nbuses - 2)
    dl, du = zeros(ComplexF64, nbuses - 3), zeros(ComplexF64, nbuses - 3)
    b = zeros(ComplexF64, nbuses - 2)
    expected_from = equivalent_arc[1]
    y21_first, y12_last = zero(ComplexF64), zero(ComplexF64)
    for (i, segment) in enumerate(segment_sequence)
        (segment_from, segment_to) = PNM.get_arc_tuple(segment)
        reversed = (segment_from != expected_from)
        @assert (!reversed) || (segment_to == expected_from)
        if !reversed
            (y11, y12, y21, y22) = PNM.ybus_branch_entries(segment, nrd)
        else
            (y11, y12, y21, y22) = reverse(PNM.ybus_branch_entries(segment, nrd))
            (segment_from, segment_to) = (segment_to, segment_from)
        end
        if i != 1 && i != chain_len
            du[i - 1] += y12
            dl[i - 1] += y21
        end
        if i != 1
            d[i - 1] += y11
        else
            y21_first = y21
        end
        if i != chain_len
            d[i] += y22
        else
            y12_last = y12
        end
        expected_from = segment_to
    end
    A = LinearAlgebra.Tridiagonal(dl, d, du)
    b[1] -= y21_first * V_endpoints[1]
    b[end] -= y12_last * V_endpoints[2]
    return A \ b
end

"""
    _segment_flow_entry(segment, V_from, V_to, y)

Compute a `BranchFlowEntry` for a single segment given its endpoint voltages and its Y-bus
entries `y = (Y11, Y12, Y21, Y22)`. Returns the from-to and to-from complex power flows, plus
losses. For non-line segments, the reactive loss is the sum of the terminal reactive powers
from the complete branch admittance model.
"""
function _segment_flow_entry(
    segment::PSY.ACTransmission,
    V_from::ComplexF64,
    V_to::ComplexF64,
    y::NTuple{4, ComplexF64},
)
    (y11, y12, y21, y22) = y
    S_ft = V_from * conj(y11 * V_from + y12 * V_to)
    S_tf = V_to * conj(y21 * V_from + y22 * V_to)
    arc_tuple = PNM.get_arc_tuple(segment)
    return BranchFlowEntry((
        PNM.get_name(segment),
        arc_tuple[1],
        arc_tuple[2],
        real(S_ft),
        real(S_tf),
        real(S_ft) + real(S_tf),
        imag(S_ft),
        imag(S_tf),
        imag(S_ft) + imag(S_tf),
        segment,
    ))
end

"""
    _segment_flow_entry(segment::PSY.Line, V_from, V_to, y)

Compute a `BranchFlowEntry` for a transmission line using its endpoint voltages and its Y-bus
entries `y`. Terminal active and reactive powers use the complete line admittance model.
Active losses and reactive losses are reported from the series element, excluding line
charging and line-connected shunt contributions.
"""
function _segment_flow_entry(
    segment::PSY.Line,
    V_from::ComplexF64,
    V_to::ComplexF64,
    y::NTuple{4, ComplexF64},
)
    (y11, y12, y21, y22) = y
    S_ft = V_from * conj(y11 * V_from + y12 * V_to)
    S_tf = V_to * conj(y21 * V_from + y22 * V_to)
    S_ft_series = V_from * conj(y12 * (V_to - V_from))
    S_tf_series = V_to * conj(y21 * (V_from - V_to))
    arc_tuple = PNM.get_arc_tuple(segment)
    return BranchFlowEntry((
        PNM.get_name(segment),
        arc_tuple[1],
        arc_tuple[2],
        real(S_ft),
        real(S_tf),
        real(S_ft) + real(S_tf),
        imag(S_ft),
        imag(S_tf),
        imag(S_ft_series) + imag(S_tf_series),
        segment,
    ))
end

"""
    _append_segment_entries!(entries, member, V_from, V_to, from_bus, nrd)

Append `member`'s `BranchFlowEntry`(s) to `entries`, given the voltages at `member`'s own
bus pair in `from_bus`-first orientation. Dispatches on `member`'s kind: a plain branch
resolves directly; a nested parallel group recurses through [`_segment_group_flow_entries`](@ref).
"""
function _append_segment_entries!(
    entries::Vector{BranchFlowEntry},
    member::PSY.ACTransmission,
    V_from::ComplexF64,
    V_to::ComplexF64,
    ::Int,
    nrd::PNM.NetworkReductionData,
)
    push!(
        entries,
        _segment_flow_entry(member, V_from, V_to, PNM.ybus_branch_entries(member, nrd)),
    )
    return entries
end

function _append_segment_entries!(
    entries::Vector{BranchFlowEntry},
    member::PNM.AbstractBranchesParallel,
    V_from::ComplexF64,
    V_to::ComplexF64,
    from_bus::Int,
    nrd::PNM.NetworkReductionData,
)
    append!(entries, _segment_group_flow_entries(member, V_from, V_to, from_bus, nrd))
    return entries
end

function _append_segment_entries!(
    ::Vector{BranchFlowEntry},
    member::PNM.BranchesSeries,
    ::ComplexF64,
    ::ComplexF64,
    ::Int,
    ::PNM.NetworkReductionData,
)
    error(
        "Series chain $(PNM.get_name(member)) is nested inside another series chain or " *
        "group. Per-branch flow reporting cannot resolve its interior buses.",
    )
end

"""
    _segment_group_flow_entries(group, V_from, V_to, from_bus, nrd)

Per-branch `BranchFlowEntry`s for an aggregate that spans a single bus pair, given that
pair's voltages in the `from_bus`-first orientation. A member keyed the other way has its
voltages swapped, so anti-parallel members folded in by a bus merge are handled.
"""
function _segment_group_flow_entries(
    group::PNM.AbstractReductionAggregate,
    V_from::ComplexF64,
    V_to::ComplexF64,
    from_bus::Int,
    nrd::PNM.NetworkReductionData,
)
    entries = BranchFlowEntry[]
    for member in group
        (member_from, _) = PNM.get_arc_tuple(member, nrd)
        if member_from == from_bus
            (V_f, V_t) = (V_from, V_to)
        else
            (V_f, V_t) = (V_to, V_from)
        end
        _append_segment_entries!(entries, member, V_f, V_t, member_from, nrd)
    end
    return entries
end

"""
    _get_arc_endpoint_voltages(data, arc, time_step)

Look up the complex voltages at the two endpoints of an arc from the solved power flow data.
"""
function _get_arc_endpoint_voltages(
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
)
    # NRD arc tuples use reduced-network bus numbers, which are direct keys in bus_lookup.
    bus_lookup = get_bus_lookup(data)
    ix_from = bus_lookup[arc[1]]
    ix_to = bus_lookup[arc[2]]
    V_from =
        data.bus_magnitude[ix_from, time_step] *
        exp(im * data.bus_angles[ix_from, time_step])
    V_to =
        data.bus_magnitude[ix_to, time_step] *
        exp(im * data.bus_angles[ix_to, time_step])
    return (V_from, V_to)
end

# The key of a branch segment in the outputs: its component type with its circuit index, and
# its name. A two-terminal branch has circuit index 1.
const _BranchOutputKey = Tuple{Tuple{DataType, Int}, String}

_branch_output_key(segment::PSY.ACTransmission) =
    ((_transformer_type(segment), 1), PSY.get_name(segment))

_branch_output_key(segment::PNM.ThreeWindingTransformerCircuit) = (
    (_transformer_type(segment), PNM.get_winding_number(segment)),
    PSY.get_name(PNM.get_transformer(segment)),
)

_branch_output_key(d::ControlledBranch) =
    ((get_transformer_type(d), get_circuit_index(d)), get_transformer_name(d))

const _SolvedBranchTerms = Dict{_BranchOutputKey, NTuple{3, ComplexF64}}

# Read-only: data without controlled branch circuits shares it.
const NO_SOLVED_BRANCH_TERMS = _SolvedBranchTerms()

"""The Y-bus entries `(Y11, Y12, Y21)` of each controlled branch circuit at its solved setting
of `time_step`, keyed by `_branch_output_key`. The PSY component keeps its own tap and angle, so
the flow of a controlled circuit is computed from these entries. `Y22` does not depend on the
setting."""
_solved_branch_terms(::PowerFlowData, ::Int) = NO_SOLVED_BRANCH_TERMS
_solved_branch_terms(data::ACPowerFlowData, time_step::Int) =
    _solved_branch_terms(get_controlled_devices(data), time_step)
_solved_branch_terms(::Nothing, ::Int) = NO_SOLVED_BRANCH_TERMS

function _solved_branch_terms(set::ControlledDeviceSet, time_step::Int)
    terms = _SolvedBranchTerms()
    for devices in (set.voltage_taps, set.flow_taps, set.phase_shifters),
        (i, d) in enumerate(devices)

        (yff, yft, ytf) = _branch_terms(d, stored_current(set, d, i, time_step))
        terms[_branch_output_key(d)] = (yff + d.y_fr, yft, ytf)
    end
    return terms
end

function _solved_ybus_entries(
    segment::PSY.ACTransmission,
    nrd::PNM.NetworkReductionData,
    solved::_SolvedBranchTerms,
)
    y = PNM.ybus_branch_entries(segment, nrd)
    if isempty(solved)
        return y
    end
    key = _branch_output_key(segment)
    if haskey(solved, key)
        (y11, y12, y21) = solved[key]
        return (y11, y12, y21, y[4])
    end
    return y
end

# A line has no tap or phase angle, so it is never a controlled circuit.
_solved_ybus_entries(
    segment::PSY.Line,
    nrd::PNM.NetworkReductionData,
    ::_SolvedBranchTerms,
) = PNM.ybus_branch_entries(segment, nrd)

"""
    _compute_segment_flows(arc_entry, data, arc, time_step, solved) -> Vector{BranchFlowEntry}

Compute per-segment branch flow entries from arc-level data and endpoint voltages. A controlled
circuit takes its entries from `solved` ([`_solved_branch_terms`](@ref)). Dispatches on the arc
entry type (direct, 3WT, parallel, series).
"""
function _compute_segment_flows(
    arc_entry::Union{PSY.ACTransmission, PNM.ThreeWindingTransformerCircuit},
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
    solved::_SolvedBranchTerms,
)
    (V_from, V_to) = _get_arc_endpoint_voltages(data, arc, time_step)
    y = _solved_ybus_entries(arc_entry, get_network_reduction_data(data), solved)
    return [_segment_flow_entry(arc_entry, V_from, V_to, y)]
end

function _compute_segment_flows(
    arc_entry::PNM.AbstractBranchesParallel,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
    solved::_SolvedBranchTerms,
)
    nrd = get_network_reduction_data(data)
    entries = BranchFlowEntry[]
    for member in arc_entry
        # A member is not necessarily a physical branch: a degree-two reduction groups sibling
        # chains onto one arc, and a bus merge can fold an anti-parallel branch into a group.
        # Resolving each member in its own arc frame handles both, since the members of a group
        # all span the same bus pair.
        append!(
            entries,
            _compute_segment_flows(
                member,
                data,
                PNM.get_arc_tuple(member, nrd),
                time_step,
                solved,
            ),
        )
    end
    return entries
end

# Discrete control never enrolls a circuit inside a chain, since its interior buses leave the
# network, so the chain segments keep their PSY entries.
function _compute_segment_flows(
    arc_entry::PNM.BranchesSeries,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
    ::_SolvedBranchTerms,
)
    V_endpoints = _get_arc_endpoint_voltages(data, arc, time_step)
    nrd = get_network_reduction_data(data)
    x = _solve_series_interior_voltages(arc_entry, arc, V_endpoints, nrd)
    entries = BranchFlowEntry[]
    prev_bus_no = arc[1]
    prev_V = V_endpoints[1]
    for (i, segment) in enumerate(arc_entry)
        (segment_from, segment_to) = PNM.get_arc_tuple(segment)
        reversed = segment_from != prev_bus_no
        if reversed
            current_bus_no = segment_from
        else
            current_bus_no = segment_to
        end
        if i == length(arc_entry)
            current_V = V_endpoints[2]
        else
            current_V = x[i]
        end

        if reversed
            (V_from, V_to) = (current_V, prev_V)
        else
            (V_from, V_to) = (prev_V, current_V)
        end
        # A chain segment can itself be a group of arcs resolved onto the same bus pair,
        # whose members need not share the segment's orientation.
        _append_segment_entries!(entries, segment, V_from, V_to, segment_from, nrd)

        prev_bus_no = current_bus_no
        if i < length(arc_entry)
            prev_V = x[i]
        end
    end
    return entries
end

"""Push `(bus number, |V|, θ)` onto `rows` for each interior bus of the series chains of an arc.
Siblings in a parallel group can be chains too. θ continues from the from-bus of the arc."""
function _push_interior_buses!(
    rows,
    chain::PNM.BranchesSeries,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
)
    V_endpoints = _get_arc_endpoint_voltages(data, arc, time_step)
    x = _solve_series_interior_voltages(
        chain, arc, V_endpoints, get_network_reduction_data(data))
    bus_no = arc[1]
    V_prev = V_endpoints[1]
    θ = data.bus_angles[get_bus_lookup(data)[bus_no], time_step]
    # The last segment ends at the to-bus of the arc.
    for (V, segment) in zip(x, chain)
        (segment_from, segment_to) = PNM.get_arc_tuple(segment)
        if segment_from == bus_no
            bus_no = segment_to
        else
            bus_no = segment_from
        end
        θ += angle(V * conj(V_prev))
        push!(rows, (bus_no, abs(V), θ))
        V_prev = V
    end
    return
end

function _push_interior_buses!(
    rows,
    group::PNM.AbstractBranchesParallel,
    data::ACPowerFlowData,
    ::Tuple{Int, Int},
    time_step::Int,
)
    nrd = get_network_reduction_data(data)
    for member in group
        _push_interior_buses!(
            rows, member, data, PNM.get_arc_tuple(member, nrd), time_step)
    end
    return
end

_push_interior_buses!(
    rows,
    ::Union{PSY.ACTransmission, PNM.ThreeWindingTransformerCircuit},
    ::ACPowerFlowData,
    ::Tuple{Int, Int},
    ::Int,
) = nothing

_add_interior_buses!(
    ::DataFrames.DataFrame, ::ACPowerFlowData, ::Val{FlowReporting.ARC_FLOWS}, ::Int,
) = nothing

"""Add a row to `bus_df` for each bus that a degree-two reduction removed from the solve. The
reduced network has no injection at such a bus."""
function _add_interior_buses!(
    bus_df::DataFrames.DataFrame,
    data::ACPowerFlowData,
    ::Val{FlowReporting.BRANCH_FLOWS},
    time_step::Int,
)
    nrd = get_network_reduction_data(data)
    rows = Tuple{Int, Float64, Float64}[]
    for map in (PNM.get_series_branch_map(nrd), PNM.get_parallel_branch_map(nrd)),
        (arc, entry) in map

        _push_interior_buses!(rows, entry, data, arc, time_step)
    end
    for (bus_number, Vm, θ) in rows
        push!(
            bus_df,
            (; bus_number, Vm, θ, P_gen = 0.0, P_load = 0.0, P_net = 0.0, Q_gen = 0.0,
                Q_load = 0.0, Q_net = 0.0),
        )
    end
    DataFrames.sort!(bus_df, :bus_number)
    return
end

# The DC network works per unit on the system base and the line's DC voltage base, so its
# currents are per unit of `sys_base / V_dc` (MVA / kV = kA).
function _vsc_current_base_ka(line::PSY.TwoTerminalVSCLine, sys_base::Float64)
    v_dc_kv = PSY.get_rated_dc_voltage(line)
    v_dc_kv > 0.0 || throw(
        ArgumentError(
            "TwoTerminalVSCLine $(PSY.get_name(line)) has no rated_dc_voltage to express " *
            "its DC current in kA.",
        ),
    )
    return sys_base / v_dc_kv
end

# returns list of bus numbers: ABA case (use aux matrix to include reference bus)
function _get_buses(data::ABAPowerFlowData)
    return PNM.get_bus_axis(data.aux_network_matrix)
end

# returns list of bus numbers: PTDF and virtual PTDF case
function _get_buses(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData})
    return PNM.get_bus_axis(data.power_network_matrix)
end

empty_lcc_results() = DataFrames.DataFrame(;
    line_name = String[],
    bus_from = Int[],
    bus_to = Int[],
    rectifier_tap = Float64[],
    inverter_tap = Float64[],
    rectifier_delay_angle = Float64[],
    inverter_extinction_angle = Float64[],
    P_from_to = Float64[],
    P_to_from = Float64[],
    Q_from_to = Float64[],
    Q_to_from = Float64[],
    P_losses = Float64[],
    Q_losses = Float64[],
)

empty_vsc_results() = DataFrames.DataFrame(;
    line_name = String[],
    bus_from = Int[],
    bus_to = Int[],
    P_from_to = Float64[],
    P_to_from = Float64[],
    Q_from_to = Float64[],
    Q_to_from = Float64[],
    dc_current = Float64[],
    Vdc_from = Float64[],
    Vdc_to = Float64[],
    P_losses = Float64[],
    Q_losses = Float64[],
)

empty_mtdc_results() = DataFrames.DataFrame(;
    converter_name = String[],
    ac_bus = Int[],
    dc_bus = Int[],
    P_dc = Float64[],
    Q = Float64[],
    Vac = Float64[],
    Vdc = Float64[],
    mode = String[],
)

empty_mtdc_line_results() = DataFrames.DataFrame(;
    line_name = String[],
    dc_bus_from = Int[],
    dc_bus_to = Int[],
    dc_current = Float64[],
    P_losses = Float64[],
)

empty_area_interchange_results() = DataFrames.DataFrame(;
    area = String[],
    ni_solved = Float64[],
    pdes = Float64[],
    delta_p = Float64[],
    schedule_status = Symbol[],
    beyond_limits = Bool[],
)

"""
    _area_beyond_limits(sys, bus, p_bus_effective) -> Bool

Whether `p_bus_effective` (pu, the solved slack-bus injection) exceeds the in-service
machines' `active_power_limits` at `bus` — flag only, never clamp. A slack bus with no
in-service source returns `false` rather than throwing on an empty `sum`.

`p_bus_effective` is NOT `bus_active_power_injections` directly. `_setpq` refreshes that
field on every residual call, so it already carries this bus's distributed-slack share
(`slack_scalar * c_k`) — but deliberately NOT `ΔP_a`, which the residual applies straight
to `F` to stay exactly-once across a PV->PQ flip. The caller must therefore add the area's
converged `ΔP_a`, and only that, to get the machine's full solved output.
"""
function _area_beyond_limits(
    sys::PSY.System,
    bus::PSY.ACBus,
    p_bus_effective::Float64,
)
    devices =
        collect(
            PSY.get_components(x -> _is_available_source(x, bus), PSY.StaticInjection, sys),
        )
    isempty(devices) && return false
    limits = get_active_power_limits_for_power_flow.(devices)
    p_max = sum(l.max for l in limits)
    p_min = sum(l.min for l in limits)
    return !(p_min - BOUNDS_TOLERANCE <= p_bus_effective <= p_max + BOUNDS_TOLERANCE)
end

"""The names of the controlled areas that the relax loop de-enrolled at `time_step`."""
_relaxed_area_names(aid::AreaInterchangeData, time_step::Int) =
    Set{String}(r.name for r in get(aid.relaxed, time_step, RelaxedAreaRecord[]))

"""The converged `ΔP_a` of `area` at `time_step`, per unit on the system base: 0.0 for an area
in `relaxed_names`, which the relax loop de-enrolled at that step. An enforced area reads
`pristine_delta_p`, not the working `delta_p`, which a relaxed step resets."""
function _solved_area_delta_p(
    aid::AreaInterchangeData,
    area::ControlledArea,
    relaxed_names::Set{String},
    time_step::Int,
)
    if area.name in relaxed_names
        return 0.0
    end
    return aid.pristine_delta_p[area.tail_ix, time_step]
end

"""
    area_interchange_results_dataframe(sys, data, time_step) -> DataFrame

Per-controlled-area results row: net interchange achieved vs. targeted, the converged
`ΔP_a`, whether the schedule was `:enforced` or `:relaxed` by the greedy relax loop, and
whether the slack bus's TOTAL solved output (distributed-slack share + `ΔP_a`) fits its
machines' limits. One row per area enrolled at construction (`pristine_areas`); relaxed
rows report `delta_p = 0.0`. `ni_solved` is recomputed from the tie-flow and off-area load
kernels against the pristine lists (`_area_net_interchange`), not trusted off a stale
residual row, so it is correct for a relaxed area too; `ni_solved - pdes` is that area's
infeasibility certificate. An enforced row's `delta_p` reads `pristine_delta_p` (never the
WORKING `aid.delta_p`, which a relaxed step resets from `pristine_delta_p` at its end).
Powers in MW.
"""
function area_interchange_results_dataframe(
    sys::PSY.System,
    data::ACPowerFlowData,
    time_step::Int,
)
    aid = data.area_interchange
    isempty(aid.pristine_areas) && return empty_area_interchange_results()

    sys_basepower = PSY.get_base_power(sys)
    relaxed_names = _relaxed_area_names(aid, time_step)
    bus_axis = PNM.get_bus_axis(data.power_network_matrix)
    bus_of_number = Dict{Int, PSY.ACBus}(
        PSY.get_number(b) => b for b in PSY.get_components(PSY.ACBus, sys)
    )

    df = empty_area_interchange_results()
    for area in aid.pristine_areas
        ni_solved = _area_net_interchange(
            aid.pristine_ties, aid.pristine_dc_ties, aid.pristine_off_area_loads,
            area.tail_ix, data, time_step,
        )
        schedule_status = :enforced
        if area.name in relaxed_names
            schedule_status = :relaxed
        end
        delta_p_pu = _solved_area_delta_p(aid, area, relaxed_names, time_step)
        bus = bus_of_number[bus_axis[area.slack_bus_ix]]
        # The field already includes this bus's distributed-slack share; `delta_p_pu` is the
        # only missing term (0.0 for a relaxed area). See `_area_beyond_limits`'s docstring.
        p_bus_effective =
            data.bus_active_power_injections[area.slack_bus_ix, time_step] + delta_p_pu
        beyond_limits = _area_beyond_limits(sys, bus, p_bus_effective)
        push!(
            df,
            (
                area = area.name,
                ni_solved = sys_basepower * ni_solved,
                pdes = sys_basepower * area.pdes[time_step],
                delta_p = sys_basepower * delta_p_pu,
                schedule_status = schedule_status,
                beyond_limits = beyond_limits,
            ),
        )
    end
    return df
end

# Point-to-point `TwoTerminalVSCLine` results, one row per line. A line is the DC branch joining its two
# point-to-point nodes of the DC network.
# `P_losses` = P_from_to + P_to_from (converter + DC-line loss). Powers in MW/MVAr.
function vsc_results_dataframe(
    sys::PSY.System,
    data::ACPowerFlowData,
    dcn::DCNetwork,
    nrd::PNM.NetworkReductionData,
    sys_basepower::Float64,
    time_step::Int,
)
    df = empty_vsc_results()
    arc_to_lines = Dict{Tuple{Int, Int}, Vector{PSY.TwoTerminalVSCLine}}()
    for vsc in PSY.get_available_components(PSY.TwoTerminalVSCLine, sys)
        iszero(PSY.get_g(vsc)) && continue
        key = PNM.get_arc_tuple(PSY.get_arc(vsc), nrd)
        push!(get!(() -> PSY.TwoTerminalVSCLine[], arc_to_lines, key), vsc)
    end
    conv_at_node = Dict{Int, Int}()
    for c in 1:n_vsc_converters(dcn)
        node = dcn.converter_dc_node_ix[c]
        if dcn.node_number[node] == -1
            conv_at_node[node] = c
        end
    end
    rmap = PNM.get_reverse_bus_search_map(nrd)
    for b in 1:n_dc_branches(dcn)
        nf = dcn.branch_from[b]
        nt = dcn.branch_to[b]
        (dcn.node_number[nf] == -1 && dcn.node_number[nt] == -1) || continue
        cf = conv_at_node[nf]
        ct = conv_at_node[nt]
        from_number = dcn.converter_ac_bus_number[cf]
        to_number = dcn.converter_ac_bus_number[ct]
        arc = (get(rmap, from_number, from_number), get(rmap, to_number, to_number))
        vsc = popfirst!(arc_to_lines[arc])
        Vm_from = data.bus_magnitude[dcn.converter_ac_bus_ix[cf], time_step]
        Vdc_from = dcn.node_vdc[nf, time_step]
        Vdc_to = dcn.node_vdc[nt, time_step]
        push!(
            df,
            (
                line_name = PSY.get_name(vsc),
                bus_from = from_number,
                bus_to = to_number,
                P_from_to = sys_basepower * (-dcn.p_c[cf, time_step]),
                P_to_from = sys_basepower * (-dcn.p_c[ct, time_step]),
                # q_c is bus injection signed, so negate it for reactive power
                # flowing from the AC terminal into the VSC DC line.
                Q_from_to = -sys_basepower * dcn.q_c[cf, time_step],
                Q_to_from = -sys_basepower * dcn.q_c[ct, time_step],
                dc_current = -_vsc_pdc(dcn, cf, Vm_from, time_step) / Vdc_from *
                             _vsc_current_base_ka(vsc, sys_basepower),
                Vdc_from = Vdc_from,
                Vdc_to = Vdc_to,
                # p_c is bus-injection signed (sending end < 0), so the link loss is the negated sum
                # of both AC injections (equivalently P_from_to + P_to_from).
                P_losses = -sys_basepower *
                           (dcn.p_c[cf, time_step] + dcn.p_c[ct, time_step]),
                Q_losses = -sys_basepower *
                           (dcn.q_c[cf, time_step] + dcn.q_c[ct, time_step]),
            ),
        )
    end
    return df
end

# `InterconnectingConverter` (true MTDC AC↔DC interface) results, one row per converter.
# `P_dc` = DC-side power drawn (AC power + converter loss); powers in MW/MVAr, voltages in p.u.
function mtdc_results_dataframe(
    sys::PSY.System,
    data::ACPowerFlowData,
    dcn::DCNetwork,
    sys_basepower::Float64,
    time_step::Int,
)
    df = empty_mtdc_results()
    key_to_convs = Dict{Tuple{Int, Int}, Vector{Int}}()
    for c in 1:n_vsc_converters(dcn)
        node = dcn.converter_dc_node_ix[c]
        number = dcn.node_number[node]
        number == -1 && continue
        key = (dcn.converter_ac_bus_number[c], number)
        push!(get!(() -> Int[], key_to_convs, key), c)
    end
    isempty(key_to_convs) && return df
    for ic in PSY.get_available_components(PSY.InterconnectingConverter, sys)
        key = (PSY.get_number(PSY.get_bus(ic)), PSY.get_number(PSY.get_dc_bus(ic)))
        haskey(key_to_convs, key) || continue
        c = popfirst!(key_to_convs[key])
        Vac = data.bus_magnitude[dcn.converter_ac_bus_ix[c], time_step]
        Vdc = dcn.node_vdc[dcn.converter_dc_node_ix[c], time_step]
        push!(
            df,
            (
                converter_name = PSY.get_name(ic),
                ac_bus = key[1],
                dc_bus = key[2],
                P_dc = sys_basepower * _vsc_pdc(dcn, c, Vac, time_step),
                Q = sys_basepower * dcn.q_c[c, time_step],
                Vac = Vac,
                Vdc = Vdc,
                mode = string(_converter_mode(dcn, c, time_step)),
            ),
        )
    end
    return df
end

# `TModelHVDCLine` DC-branch results, one row per DC line. Steady-state DC current is g·ΔV_dc and the
# line loss is g·ΔV_dc² (I²r); powers in MW, current in kA.
function mtdc_line_results_dataframe(
    sys::PSY.System,
    dcn::DCNetwork,
    sys_basepower::Float64,
    time_step::Int,
)
    df = empty_mtdc_line_results()
    num_to_node = Dict{Int, Int}()
    for k in 1:n_dc_nodes(dcn)
        number = dcn.node_number[k]
        number == -1 && continue
        num_to_node[number] = k
    end
    isempty(num_to_node) && return df
    for dcline in PSY.get_available_components(PSY.TModelHVDCLine, sys)
        arc = PSY.get_arc(dcline)
        from_number = PSY.get_number(PSY.get_from(arc))
        to_number = PSY.get_number(PSY.get_to(arc))
        (haskey(num_to_node, from_number) && haskey(num_to_node, to_number)) || continue
        nf = num_to_node[from_number]
        nt = num_to_node[to_number]
        # Node voltages are per unit on the line's DC voltage base, so the conductance must be
        # too; the per-unit current is then in units of `sys_base / V_dc` (MVA / kV = kA).
        g = _tmodel_branch_g_pu(dcline, sys_basepower)
        dV = dcn.node_vdc[nf, time_step] - dcn.node_vdc[nt, time_step]
        v_dc_kv = PSY.get_base_voltage(PSY.get_from(arc))
        push!(
            df,
            (
                line_name = PSY.get_name(dcline),
                dc_bus_from = from_number,
                dc_bus_to = to_number,
                dc_current = g * dV * sys_basepower / v_dc_kv,
                P_losses = sys_basepower * g * dV * dV,
            ),
        )
    end
    return df
end

# Populate the three VSC/MTDC result tables from the solved DC network. No-op (leaves the empty
# frames from `_allocate_results_data`) when the system has no joint AC↔DC model.
function _add_vsc_results!(
    results::AbstractDict,
    sys::PSY.System,
    data::ACPowerFlowData,
    sys_basepower::Float64,
    time_step::Int,
)
    dcn = get_dc_network(data)
    has_dc_network(dcn) || return results
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    results["vsc_results"] =
        vsc_results_dataframe(sys, data, dcn, nrd, sys_basepower, time_step)
    results["mtdc_results"] =
        mtdc_results_dataframe(sys, data, dcn, sys_basepower, time_step)
    results["mtdc_line_results"] =
        mtdc_line_results_dataframe(sys, dcn, sys_basepower, time_step)
    return results
end

function lcc_results_dataframe(
    data::Union{ABAPowerFlowData, PTDFPowerFlowData, vPTDFPowerFlowData},
    lcc_names::Vector{String},
    sys_basepower::Float64,
    time_step::Int,
)
    get_lcc_count(data) == 0 && return empty_lcc_results()

    P_from_to = data.lcc.arc_active_power_flow_from_to[:, time_step]
    P_to_from = data.lcc.arc_active_power_flow_to_from[:, time_step]
    n_lccs = get_lcc_count(data)
    return DataFrames.DataFrame(;
        line_name = lcc_names,
        bus_from = first.(data.lcc.arcs),
        bus_to = last.(data.lcc.arcs),
        # TODO appropriate null values? NaNs? zeros? ones?
        rectifier_tap = zeros(n_lccs),
        inverter_tap = zeros(n_lccs),
        rectifier_delay_angle = zeros(n_lccs),
        inverter_extinction_angle = zeros(n_lccs),
        P_from_to = sys_basepower .* P_from_to,
        P_to_from = sys_basepower .* P_to_from,
        Q_from_to = zeros(n_lccs),
        Q_to_from = zeros(n_lccs),
        P_losses = zeros(n_lccs),
        Q_losses = zeros(n_lccs), # TODO  P_losses is nonzero. I am taking into account
        # the loss in the LCC, but I can't easily calculate it here. Would need to save it
        # during initialization, or change P_to_from to not simply equal -P_from_to.
    )
end

function lcc_results_dataframe(
    data::ACPowerFlowData,
    lcc_names::Vector{String},
    sys_basepower::Float64,
    time_step::Int,
)
    # could simply omit the key from the results dict instead.
    get_lcc_count(data) == 0 && return empty_lcc_results()

    # The data holds `tap_base / TAP`. The table gives the tap setting `TAP`.
    rectifier_tap = data.lcc.rectifier.tap_base ./ data.lcc.rectifier.tap[:, time_step]
    inverter_tap = data.lcc.inverter.tap_base ./ data.lcc.inverter.tap[:, time_step]
    rectifier_angle = data.lcc.rectifier.thyristor_angle[:, time_step]
    inverter_angle = data.lcc.inverter.thyristor_angle[:, time_step]
    P_from_to = data.lcc.arc_active_power_flow_from_to[:, time_step]
    P_to_from = data.lcc.arc_active_power_flow_to_from[:, time_step]
    Q_from_to = data.lcc.arc_reactive_power_flow_from_to[:, time_step]
    Q_to_from = data.lcc.arc_reactive_power_flow_to_from[:, time_step]

    lcc_df = DataFrames.DataFrame(;
        line_name = lcc_names,
        bus_from = first.(data.lcc.arcs),
        bus_to = last.(data.lcc.arcs),
        rectifier_tap = rectifier_tap,
        inverter_tap = inverter_tap,
        rectifier_delay_angle = rectifier_angle,
        inverter_extinction_angle = inverter_angle,
        P_from_to = sys_basepower .* P_from_to,
        P_to_from = sys_basepower .* P_to_from,
        Q_from_to = sys_basepower .* Q_from_to,
        Q_to_from = sys_basepower .* Q_to_from,
        P_losses = sys_basepower .* (P_from_to .+ P_to_from),
        Q_losses = sys_basepower .* (Q_from_to .+ Q_to_from),
    )
    return lcc_df
end

function _stamp_time_steps(build_frame::Function, n_time_steps::Int)
    return reduce(
        vcat,
        [
            DataFrames.insertcols!(build_frame(t), 1, :time_step => t) for
            t in 1:n_time_steps
        ],
    )
end

"""
    get_hvdc_results(sys::PSY.System, data::ACPowerFlowData)

Per-time-step HVDC results from a solved AC power flow, as a NamedTuple of DataFrames:
`lcc` ([`PowerSystems.TwoTerminalLCCLine`](@extref) lines), `vsc` (point-to-point
[`PowerSystems.TwoTerminalVSCLine`](@extref) lines), `mtdc_converters`
([`PowerSystems.InterconnectingConverter`](@extref)), and `mtdc_lines`
([`PowerSystems.TModelHVDCLine`](@extref) DC branches). Each table is the corresponding
single-time-step results frame with a `time_step` column prepended, concatenated over
`1:get_time_steps(data)`; a family absent from the system yields an empty table. Powers are in
MW/MVAr; currents in kA; voltages and taps in p.u.; angles in radians. `sys` is required because
component names are not stored in the solved data. Symmetric to
[`get_controlled_device_results`](@ref) for discrete-control devices.
"""
function get_hvdc_results(sys::PSY.System, data::ACPowerFlowData)
    sys_basepower = PSY.get_base_power(sys)
    dcn = get_dc_network(data)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    lcc_names = get_lcc_names(data)
    n = get_time_steps(data)
    return (
        lcc = _stamp_time_steps(
            t -> lcc_results_dataframe(data, lcc_names, sys_basepower, t), n),
        vsc = _stamp_time_steps(
            t -> vsc_results_dataframe(sys, data, dcn, nrd, sys_basepower, t), n),
        mtdc_converters = _stamp_time_steps(
            t -> mtdc_results_dataframe(sys, data, dcn, sys_basepower, t), n),
        mtdc_lines = _stamp_time_steps(
            t -> mtdc_line_results_dataframe(sys, dcn, sys_basepower, t), n),
    )
end

function _allocate_results_data(
    data::PowerFlowData,
    result::BranchFlowResults,
    lcc_names::Vector{String},
    buses::Vector{Int64},
    sys_basepower::Float64,
    bus_magnitude::Vector{Float64},
    bus_angles::Vector{Float64},
    P_gen_vect::Vector{Float64},
    Q_gen_vect::Vector{Float64},
    P_load_vect::Vector{Float64},
    Q_load_vect::Vector{Float64},
    time_step::Int,
)
    bus_df = DataFrames.DataFrame(;
        bus_number = buses,
        Vm = bus_magnitude,
        θ = bus_angles,
        P_gen = sys_basepower .* P_gen_vect,
        P_load = sys_basepower .* P_load_vect,
        P_net = sys_basepower .* (P_gen_vect - P_load_vect),
        Q_gen = sys_basepower .* Q_gen_vect,
        Q_load = sys_basepower .* Q_load_vect,
        Q_net = sys_basepower .* (Q_gen_vect - Q_load_vect),
    )
    DataFrames.sort!(bus_df, :bus_number)

    # Scale flows to system base in-place, then extract columns directly.
    result.flows .*= sys_basepower
    branch_df = DataFrames.DataFrame(;
        flow_name = result.names,
        bus_from = result.bus_from,
        bus_to = result.bus_to,
        P_from_to = result.flows[:, _COL_P_FROM_TO],
        Q_from_to = result.flows[:, _COL_Q_FROM_TO],
        P_to_from = result.flows[:, _COL_P_TO_FROM],
        Q_to_from = result.flows[:, _COL_Q_TO_FROM],
        P_losses = result.flows[:, _COL_P_LOSSES],
        Q_losses = result.flows[:, _COL_Q_LOSSES],
        angle_difference = result.angle_diff,
    )
    DataFrames.sort!(branch_df, [:bus_from, :bus_to])

    lcc_df = lcc_results_dataframe(
        data,
        lcc_names,
        sys_basepower,
        time_step,
    )

    get_lcc_count(data) > 0 && DataFrames.sort!(lcc_df, [:bus_from, :bus_to])

    return Dict(
        "bus_results" => bus_df,
        "flow_results" => branch_df,
        "lcc_results" => lcc_df,
        # VSC/MTDC tables are populated only on the AC joint-model path (`_add_vsc_results!`); the
        # empty frames keep the result-dict schema uniform across DC and VSC-free systems.
        "vsc_results" => empty_vsc_results(),
        "mtdc_results" => empty_mtdc_results(),
        "mtdc_line_results" => empty_mtdc_line_results(),
        "area_interchange_results" => empty_area_interchange_results(),
    )
end

function _post_process_flows(
    data::PowerFlowData,
    ::Val{FlowReporting.ARC_FLOWS},
    arc_P_from_to::Vector{Float64},
    arc_Q_from_to::Vector{Float64},
    arc_P_to_from::Vector{Float64},
    arc_Q_to_from::Vector{Float64},
    arc_P_losses::Vector{Float64},
    arc_Q_losses::Vector{Float64},
    arc_angle_diff::Vector{Float64};
    time_step::Int = 1,
)
    arc_lookup = get_arc_lookup(data)
    result = BranchFlowResults(length(arc_lookup))
    for (arc_tuple, ix) in arc_lookup
        push!(
            result,
            ArcFlowEntry((
                "$(arc_tuple[1])-$(arc_tuple[2])",
                arc_tuple[1],
                arc_tuple[2],
                arc_P_from_to[ix],
                arc_P_to_from[ix],
                arc_P_losses[ix],
                arc_Q_from_to[ix],
                arc_Q_to_from[ix],
                arc_Q_losses[ix],
            )),
        )
        result.angle_diff[result.count] = arc_angle_diff[ix]
    end
    return result
end

function _post_process_flows(
    data::PowerFlowData,
    ::Val{FlowReporting.BRANCH_FLOWS},
    arc_P_from_to::Vector{Float64},
    arc_Q_from_to::Vector{Float64},
    arc_P_to_from::Vector{Float64},
    arc_Q_to_from::Vector{Float64},
    arc_P_losses::Vector{Float64},
    arc_Q_losses::Vector{Float64},
    arc_angle_diff::Vector{Float64};
    time_step::Int = 1,
)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    # The direct maps carry each 3WT circuit on its star-point arc, so there is no separate
    # three-winding map to count or iterate.
    n_branches =
        length(keys(PNM.get_reverse_direct_branch_map(nrd))) +
        length(keys(PNM.get_reverse_parallel_branch_map(nrd))) +
        length(keys(PNM.get_reverse_series_branch_map(nrd)))
    result = BranchFlowResults(n_branches)
    _foreach_branch_flow_entry(
        data,
        arc_P_from_to,
        arc_Q_from_to,
        arc_P_to_from,
        arc_Q_to_from,
        arc_P_losses,
        time_step,
    ) do flow_entry, ix_arc
        push!(result, flow_entry)
        result.angle_diff[result.count] = arc_angle_diff[ix_arc]
    end
    @assert result.count == n_branches
    return result
end

"""Call `f(entry, ix_arc)` with the flow entry of each branch of every arc in the direct,
parallel and series branch maps, and the row of its arc in `get_arc_lookup(data)`."""
function _foreach_branch_flow_entry(
    f::F,
    data::PowerFlowData,
    arc_P_from_to::AbstractVector{Float64},
    arc_Q_from_to::AbstractVector{Float64},
    arc_P_to_from::AbstractVector{Float64},
    arc_Q_to_from::AbstractVector{Float64},
    arc_P_losses::AbstractVector{Float64},
    time_step::Int,
) where {F <: Function}
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    arc_lookup = get_arc_lookup(data)
    solved = _solved_branch_terms(data, time_step)
    # PERF: type instability.
    # if unrolled, inner call could be resolved at compile time in many cases.
    for map in [
        PNM.get_direct_branch_map(nrd),
        PNM.get_parallel_branch_map(nrd),
        PNM.get_series_branch_map(nrd),
    ]
        for (arc, entry) in map
            ix_arc = arc_lookup[arc]
            for flow_entry in _branch_flow_entries(
                entry,
                data,
                arc,
                solved,
                arc_lookup,
                arc_P_from_to,
                arc_Q_from_to,
                arc_P_to_from,
                arc_Q_to_from,
                arc_P_losses,
                time_step,
            )
                f(flow_entry, ix_arc)
            end
        end
    end
    return
end

"""Non-AC: distribute pre-computed arc-level flows to individual branches.
When `arc_P_losses` are provided (e.g. from lossy DC power flow), they are passed
through to `_distribute_arc_flows` instead of being recomputed as `R·P²`."""
function _branch_flow_entries(
    entry,
    data::PowerFlowData,
    arc::Tuple{Int, Int},
    ::_SolvedBranchTerms,
    arc_lookup::Dict{Tuple{Int, Int}, Int},
    arc_P_from_to::AbstractVector{Float64},
    arc_Q_from_to::AbstractVector{Float64},
    arc_P_to_from::AbstractVector{Float64},
    arc_Q_to_from::AbstractVector{Float64},
    arc_P_losses::AbstractVector{Float64},
    ::Int,
)
    ix_arc = arc_lookup[arc]
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    entries = BranchFlowEntry[]
    _distribute_arc_flows!(
        entries,
        entry,
        nrd,
        arc_P_from_to[ix_arc],
        arc_Q_from_to[ix_arc],
        arc_P_to_from[ix_arc],
        arc_Q_to_from[ix_arc],
        arc_P_losses[ix_arc],
    )
    return entries
end

"""AC: recompute per-segment flows from solved voltages using `_compute_segment_flows`."""
function _branch_flow_entries(
    entry,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    solved::_SolvedBranchTerms,
    ::Dict{Tuple{Int, Int}, Int},
    ::AbstractVector{Float64},
    ::AbstractVector{Float64},
    ::AbstractVector{Float64},
    ::AbstractVector{Float64},
    ::AbstractVector{Float64},
    time_step::Int,
)
    return _compute_segment_flows(entry, data, arc, time_step, solved)
end

"""Distribute pre-computed arc-level flows to individual branches for non-AC power flow,
pushing into the caller-supplied `entries`. Analogous to `_compute_segment_flows` for AC.
Uses the precomputed `arc_P_losses` (e.g. from lossy DC `P_ft + P_tf`) directly."""
function _distribute_arc_flows!(
    entries::Vector{BranchFlowEntry},
    arc_entry::PSY.ACTransmission,
    ::PNM.NetworkReductionData,
    P_from_to::Float64,
    Q_from_to::Float64,
    P_to_from::Float64,
    Q_to_from::Float64,
    arc_P_losses::Float64,
)
    arc_tuple = PNM.get_arc_tuple(arc_entry)
    push!(
        entries,
        BranchFlowEntry((
            PNM.get_name(arc_entry),
            arc_tuple[1],
            arc_tuple[2],
            P_from_to,
            P_to_from,
            arc_P_losses,
            Q_from_to,
            Q_to_from,
            0.0,
            arc_entry,
        )),
    )
    return entries
end

function _distribute_arc_flows!(
    entries::Vector{BranchFlowEntry},
    arc_entry::PNM.ThreeWindingTransformerCircuit,
    ::PNM.NetworkReductionData,
    P_from_to::Float64,
    Q_from_to::Float64,
    P_to_from::Float64,
    Q_to_from::Float64,
    arc_P_losses::Float64,
)
    arc_tuple = PNM.get_arc_tuple(arc_entry)
    push!(
        entries,
        BranchFlowEntry((
            PNM.get_name(arc_entry),
            arc_tuple[1],
            arc_tuple[2],
            P_from_to,
            P_to_from,
            arc_P_losses,
            Q_from_to,
            Q_to_from,
            0.0,
            arc_entry,
        )),
    )
    return entries
end

# Member shares (`m`, `c`) are computed in the group's own arc frame, so a member keyed the
# other way (`arc_tuple != group_arc`) has its ft/tf shares swapped before being labeled.
function _distribute_arc_flows!(
    entries::Vector{BranchFlowEntry},
    arc_entry::PNM.AbstractBranchesParallel,
    nrd::PNM.NetworkReductionData,
    P_from_to::Float64,
    Q_from_to::Float64,
    P_to_from::Float64,
    Q_to_from::Float64,
    arc_P_losses::Float64,
)
    group_arc = PNM.get_arc_tuple(arc_entry, nrd)
    for br in arc_entry
        m = PNM.compute_parallel_multiplier(arc_entry, br, nrd)
        c = PNM.compute_parallel_circulating_flow(arc_entry, nrd, br)
        P_ft = P_from_to * m + c
        P_tf = P_to_from * m - c
        Q_ft = Q_from_to * m
        Q_tf = Q_to_from * m
        if PNM.get_arc_tuple(br, nrd) != group_arc
            (P_ft, P_tf) = (P_tf, P_ft)
            (Q_ft, Q_tf) = (Q_tf, Q_ft)
        end
        _distribute_arc_flows!(entries, br, nrd, P_ft, Q_ft, P_tf, Q_tf, arc_P_losses * m)
    end
    return entries
end

# Series impedance of a chain segment, without shunts or impedance correction (the DC model).
# `PNM.equivalent_branch` of a parallel group throws for a lossy phase-shifting group, so the
# members are combined here.
function _series_impedance(segment::PSY.ACTransmission)::ComplexF64
    eb = PNM.equivalent_branch(segment)
    return complex(PNM.get_equivalent_r(eb), PNM.get_equivalent_x(eb))
end

_series_impedance(group::PNM.AbstractBranchesParallel)::ComplexF64 =
    inv(sum(inv(_series_impedance(member)) for member in group))

_series_impedance(chain::PNM.BranchesSeries)::ComplexF64 = sum(_series_impedance, chain)

_series_resistance(segment::PSY.ACTransmission) = real(_series_impedance(segment))

function _distribute_arc_flows!(
    entries::Vector{BranchFlowEntry},
    arc_entry::PNM.BranchesSeries,
    nrd::PNM.NetworkReductionData,
    P_from_to::Float64,
    Q_from_to::Float64,
    P_to_from::Float64,
    Q_to_from::Float64,
    arc_P_losses::Float64,
)
    total_resistance = sum(_series_resistance, arc_entry)
    for (segment, orientation) in zip(arc_entry, PNM.get_segment_orientations(arc_entry))
        P_ft = P_from_to
        Q_ft = Q_from_to
        P_tf = P_to_from
        Q_tf = Q_to_from
        if orientation == :ToFrom
            (P_ft, P_tf) = (P_tf, P_ft)
            (Q_ft, Q_tf) = (Q_tf, Q_ft)
        end
        # An equal split keeps the sum when the chain has no resistance.
        if iszero(total_resistance)
            segment_P_losses = arc_P_losses / length(arc_entry)
        else
            segment_P_losses =
                arc_P_losses * _series_resistance(segment) / total_resistance
        end
        _distribute_arc_flows!(
            entries,
            segment,
            nrd,
            P_ft,
            Q_ft,
            P_tf,
            Q_tf,
            segment_P_losses,
        )
    end
    return entries
end

function add_arc_name!(
    arc_names::Vector{String},
    arc_names_set::Set{String},
    arc_lookup::Dict{Tuple{Int, Int}, Int},
    arc::Tuple{Int, Int},
    arc_name::String,
)
    # we don't rely on the names being unique, but it could be confusing if they aren't.
    if FORCE_UNIQUE_NAMES
        @assert !(arc_name in arc_names_set) "Arc name collision detected: $arc_name"
        push!(arc_names_set, arc_name)
    end
    arc_names[arc_lookup[arc]] = arc_name
end

"""Return the names of the arcs in the power flow data. Each arc is named by its
from-to bus number pair, e.g. `"123-456"`."""
function get_arc_names(data::PowerFlowData)
    arc_lookup = get_arc_lookup(data)
    arc_names = fill("", length(arc_lookup))
    arc_names_set = Set(arc_names)
    for (arc, ix) in arc_lookup
        arc_name = "$(arc[1])-$(arc[2])"
        add_arc_name!(arc_names, arc_names_set, arc_lookup, arc, arc_name)
    end
    return arc_names
end

get_lcc_names(data::PowerFlowData) = data.lcc.names

"""
    write_results(
        data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
        sys::PSY.System,
    )

Returns a dictionary containing the DC power flow results. Each key corresponds
to the name of the considered time periods, storing a `DataFrame` with the power flow
results.

# Arguments:
- `data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData}`:
        PowerFlowData structure containing power flows and bus angles.
- `sys::PSY.System`:
        A [`PowerSystems.System`](@extref) object storing the system information.
"""
function write_results(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    sys::PSY.System,
    flow_reporting::FlowReporting.Value,
)
    @info("Voltages are exported in pu. Powers are exported in MW/MVAr.")
    @info(
        "Constant impedance and constant current loads are included in the results " *
        "export, by converting them to constant power loads at 1.0 p.u."
    )
    ### non time-dependent variables

    buses = _get_buses(data)
    if length(PSY.get_components(PSY.ThreeWindingTransformer, sys)) > 0
        @info "3-winding transformers included in the results export: bus-to-star flows " *
              "reported with names like 'TransformerName-primary', " *
              "'TransformerName-secondary', and 'TransformerName-tertiary'."
    end

    result_dict = Dict{String, Dict{String, DataFrames.DataFrame}}()
    for i in 1:length(get_time_step_map(data))
        flow_results = _post_process_flows(
            data,
            Val(flow_reporting),
            data.arc_active_power_flow_from_to[:, i],
            data.arc_reactive_power_flow_from_to[:, i],
            data.arc_active_power_flow_to_from[:, i],
            data.arc_reactive_power_flow_to_from[:, i],
            data.arc_active_power_losses[:, i],
            zeros(size(data.arc_reactive_power_flow_from_to[:, i])),
            data.arc_angle_differences[:, i],
        )

        temp_dict = _allocate_results_data(
            data,
            flow_results,
            get_lcc_names(data),
            buses,
            PSY.get_base_power(sys, u"NU"),
            data.bus_magnitude[:, i],
            data.bus_angles[:, i],
            data.bus_active_power_injections[:, i],
            data.bus_reactive_power_injections[:, i],
            data.bus_active_power_withdrawals[:, i],
            data.bus_reactive_power_withdrawals[:, i],
            i,
        )
        result_dict[get_time_step_map(data)[i]] = temp_dict
    end
    return result_dict
end

function _add_family_withdrawals!(
    Q_load_total::Vector{Float64}, data, devs, off::Int, time_step::Int,
)
    set = data.inner_control
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Q_load_total[t] -=
            (set.u[k, time_step] - set.u0[k, time_step]) *
            _injection_scale(d, data.bus_magnitude[t, time_step])
    end
    return
end

# The engine solves each shunt and FACTS row at a value that differs from the base Y-bus by
# `u − u0`. The device withdraws `−(u − u0)·scale` of reactive power on top of the base withdrawals.
# This reads `data` and does not change it.
function _add_solved_shunt_withdrawals!(
    Q_load_total::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int,
)
    if !_has_control_rows(data)
        return
    end
    set = data.inner_control
    cd = data.controlled_devices
    _add_family_withdrawals!(
        Q_load_total, data, cd.shunts, set.offsets.shunts, time_step)
    _add_family_withdrawals!(Q_load_total, data, cd.facts, set.offsets.facts, time_step)
    return
end

# Total withdrawal less the load cut, not the constant-power bucket alone: switched shunts and
# StandardLoad's constant-current/impedance terms live in the ZIP withdrawal buckets and are in the
# solved injections.
function _bus_load_powers(data::ACPowerFlowData, time_step::Int)
    load_cuts = _load_cuts(data, time_step)
    buses = axes(data.bus_magnitude, 1)
    P = [
        get_bus_active_power_total_withdrawals(data, ix, time_step) - first(load_cuts[ix])
        for ix in buses
    ]
    Q = [
        get_bus_reactive_power_total_withdrawals(data, ix, time_step) - last(load_cuts[ix])
        for ix in buses
    ]
    _add_solved_shunt_withdrawals!(Q, data, time_step)
    return P, Q
end

"""
    write_results(
        ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
        sys::PSY.System,
        data::ACPowerFlowData,
        time_step::Int64,
    ) -> Dict{String, DataFrames.DataFrame}

Returns a dictionary containing the AC power flow results.

Only single-period evaluation is supported at the moment for AC Power flows. The resulting
dictionary will therefore feature just one key linked to one `DataFrame`.

`P_load`/`Q_load` report total bus withdrawal: constant-power load, switched-shunt and
StandardLoad constant-current/impedance (ZIP) terms, and `FixedAdmittance` power. The
function does not change `data`.

With `FlowReporting.BRANCH_FLOWS`, `bus_results` also has a row for each bus that a degree-two
reduction removed from inside a series chain, so it can have more rows than the solved network has
buses. The row describes the reduced network. By default (`reduce_reactive_power_injectors = true`) the
reduction drops the susceptive shunts and the synchronous condensers of these buses, and then the
voltage and the powers of the row do not include them.

# Arguments:
- `::ACPowerFlow`:
        use ACPowerFlow() storing AC power flow results.
- `sys::PSY.System`:
        container storing the system information.
- `result::Vector{Float64}`:
        vector containing the results for one single time-period.
"""
function write_results(
    ::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    sys::PSY.System,
    data::ACPowerFlowData,
    time_step::Int64,
    flow_reporting::FlowReporting.Value,
)
    _check_solved_voltages(data, time_step)
    @info("Voltages are exported in pu. Powers are exported in MW/MVAr.")
    # NOTE: this may be different than get_bus_numbers(sys) if there's a network reduction!
    bus_numbers = PNM.get_bus_axis(data.power_network_matrix)

    if length(PSY.get_components(PSY.ThreeWindingTransformer, sys)) > 0
        @info "3-winding transformers included in the results export: bus-to-star flows " *
              "reported with names like 'TransformerName-primary', " *
              "'TransformerName-secondary', and 'TransformerName-tertiary'."
    end

    arc_active_power_losses =
        data.arc_active_power_flow_from_to[:, time_step] .+
        data.arc_active_power_flow_to_from[:, time_step]
    arc_reactive_power_losses =
        data.arc_reactive_power_flow_from_to[:, time_step] .+
        data.arc_reactive_power_flow_to_from[:, time_step]

    flow_results = _post_process_flows(
        data,
        Val(flow_reporting),
        data.arc_active_power_flow_from_to[:, time_step],
        data.arc_reactive_power_flow_from_to[:, time_step],
        data.arc_active_power_flow_to_from[:, time_step],
        data.arc_reactive_power_flow_to_from[:, time_step],
        arc_active_power_losses,
        arc_reactive_power_losses,
        data.arc_angle_differences[:, time_step];
        time_step = time_step,
    )

    P_load_total, Q_load_total = _bus_load_powers(data, time_step)
    # Add to the local totals only: a write to `data` changes a later solve.
    for (bus_ix, fa_power) in _calculate_fixed_admittance_powers(sys, data, time_step)
        P_load_total[bus_ix] += fa_power[1]
        Q_load_total[bus_ix] += fa_power[2]
    end

    results = _allocate_results_data(
        data,
        flow_results,
        get_lcc_names(data),
        bus_numbers,
        PSY.get_base_power(sys, u"NU"),
        data.bus_magnitude[:, time_step],
        data.bus_angles[:, time_step],
        data.bus_active_power_injections[:, time_step],
        data.bus_reactive_power_injections[:, time_step],
        P_load_total,
        Q_load_total,
        time_step,
    )
    _add_interior_buses!(
        results["bus_results"], data, Val(flow_reporting), time_step)
    _add_vsc_results!(results, sys, data, PSY.get_base_power(sys), time_step)
    results["area_interchange_results"] =
        area_interchange_results_dataframe(sys, data, time_step)
    return results
end

# Write onto `devices` the power that `add_active_power!` supplied for a null setpoint. A
# converter keeps its fields: its control mode, not a caller, gives it an order.
function _write_supplied_powers!(
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    time_step::Int,
)
    isempty(data.supplied_active_inputs) && return
    for device in devices
        if haskey(data.supplied_active_inputs, (typeof(device), PSY.get_name(device))) &&
           !_holds_fixed_active_power(device)
            set_active_power_input!(device, _input_active_power(data, device, time_step))
        end
    end
    return
end

# Write the solved P and Q of one AC bus row onto its `devices`. P is split at a REF bus and
# where the solve moved it (`adjusted`), and Q where it was a state at the start of the solve,
# which includes a PV bus that a Q limit switched to PQ.
function _write_solved_powers!(
    sys::PSY.System,
    data::ACPowerFlowData,
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
    bus::PSY.ACBus,
    row::Int,
    P_gen::Float64,
    adjusted::Bool,
    time_step::Int,
)
    devices = _bus_sources(bus, bus_injectors)
    start_type = initial_bus_types(data)[row]
    Q_gen = data.bus_reactive_power_injections[row, time_step]
    if _active_power_is_state(start_type)
        _power_redistribution_ref(
            sys,
            P_gen,
            Q_gen,
            bus,
            DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
            bus_injectors,
            _step_participation(data, time_step),
            Float64[_input_active_power(data, d, time_step) for d in devices],
        )
        return
    end
    if adjusted
        _write_adjusted_active_power!(data, devices, bus, P_gen, time_step)
    end
    if _reactive_power_is_state(start_type) && !isempty(devices)
        _reactive_power_redistribution_pv(
            sys, Q_gen, bus, DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors)
    end
    return
end

# DC data holds no reactive power, so the devices keep their reactive power setpoints.
function _write_solved_powers!(
    ::PSY.System,
    data::PowerFlowData{<:AbstractDCPowerFlow},
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
    bus::PSY.ACBus,
    row::Int,
    P_gen::Float64,
    adjusted::Bool,
    time_step::Int,
)
    if adjusted || _active_power_is_state(initial_bus_types(data)[row])
        devices = _bus_sources(bus, bus_injectors)
        _write_adjusted_active_power!(data, devices, bus, P_gen, time_step)
    end
    return
end

function _write_adjusted_active_power!(
    data::PowerFlowData,
    devices::Vector{PSY.StaticInjection},
    bus::PSY.ACBus,
    P_gen::Float64,
    time_step::Int,
)
    start = Float64[_input_active_power(data, d, time_step) for d in devices]
    active_power = _row_active_power(data, devices, bus, true, P_gen, time_step)
    _set_active_power_split!(devices, active_power, start)
    return
end

"""
     update_system!(sys::PSY.System, data::PowerFlowData; time_step = 1)

Write the solved machine powers of `data` onto `sys`: P at a REF bus and at each bus where
distributed slack or an enforced area moved it, and Q at each bus where it was a state at the
start of the solve, and each power that [`add_active_power!`](@ref) supplied for a null setpoint
of a machine. The machine shares are those of [`generator_output_rows`](@ref). A unit that
regulates through a null reactive power setpoint, and would stop regulating with one, keeps its
null setpoint ([`_keeps_null_reactive_setpoint`](@ref)), so the reactive power of the devices at
that bus in `sys` falls short of the solved Q by its share. DC data holds no reactive power, so
its write leaves the reactive power setpoints unchanged.

A bus voltage setpoint is a target, not a solved value, so this function does not write it. The
exporter keeps the solved voltages apart.

This function writes onto the private copy of the system that the PSS/E exporter
holds. It is internal to the PSS/E export. Do not call it on a user system: the system is
an input to PowerFlows. Use [`write_outputs`](@ref) to store results. This function assumes
that `data` was initialized from `sys` and solved with no further modification.
"""
function update_system!(sys::PSY.System, data::PowerFlowData; time_step = 1)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    if !isempty(PNM.get_reductions(nrd))
        error("update_system! does not support systems with network reductions.")
    end
    bus_injectors = _build_bus_injector_map(get_pf(data), sys)
    removed_buses = PNM.get_removed_buses(nrd)
    bus_lookup = get_bus_lookup(data)
    P_gen = Vector{Float64}(undef, length(bus_lookup))
    enforced_slack_rows = _solved_bus_active_power!(P_gen, data, time_step)
    for bus in PSY.get_components(PSY.ACBus, sys)
        # PNM records ISOLATED buses as removed. Unlike `_with_bus_ix`, merged buses are
        # not mapped to their surviving bus: see #564.
        bus_number = PSY.get_number(bus)
        bus_number in removed_buses && continue
        surviving_bus = PNM.get_mapped_bus_number(nrd, bus_number)
        if surviving_bus != bus_number
            error(
                "update_system! does not support bus $(PSY.get_name(bus)) " *
                "($(bus_number)), merged into bus $(surviving_bus) by a " *
                "zero-impedance branch.",
            )
        end
        if !haskey(bus_lookup, bus_number)
            error("Bus $(PSY.get_name(bus)) ($(bus_number)) is not in the power flow.")
        end
        row = bus_lookup[bus_number]
        devices = _bus_sources(bus, bus_injectors)
        adjusted =
            row in enforced_slack_rows ||
            _row_participates_in_slack(data, devices, time_step)
        _write_supplied_powers!(data, devices, time_step)
        _write_solved_powers!(
            sys, data, bus_injectors, bus, row, P_gen[row], adjusted, time_step)
    end
    return
end

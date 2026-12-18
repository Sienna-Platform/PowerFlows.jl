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
redistribution does not rescan every `StaticInjection` in `sys` per bus."""
function _build_bus_injector_map(pf::PowerFlowEvaluationModel, sys::PSY.System)
    bus_injectors = Dict{Int, Vector{PSY.StaticInjection}}()
    for x in PSY.get_available_components(PSY.StaticInjection, sys)
        _counts_as_source(pf, x) || continue
        bus_no = PSY.get_number(PSY.get_bus(x))
        push!(get!(() -> PSY.StaticInjection[], bus_injectors, bus_no), x)
    end
    return bus_injectors
end

_bus_sources(bus::PSY.ACBus, bus_injectors::Dict{Int, Vector{PSY.StaticInjection}}) =
    get(bus_injectors, PSY.get_number(bus), PSY.StaticInjection[])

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
            Vm_squared =
                if get_bus_type(data)[bus_ix, time_step] == PSY.ACBusTypes.PQ
                    get_bus_magnitude(data)[bus_ix, time_step]^2
                else # PV/REF bus, so V is known.
                    PSY.get_magnitude(PSY.get_bus(l), u"CU")^2
                end
            sumSoFar = get(busIxToFAPower, bus_ix, (0.0, 0.0))
            y1, y2 = real(PSY.get_Y(l)), imag(PSY.get_Y(l))
            busIxToFAPower[bus_ix] =
                (sumSoFar[1] + y1 * Vm_squared, sumSoFar[2] - y2 * Vm_squared)
        end
    end
    return busIxToFAPower
end

"""Give the residual a REF/PV bus's redistribution could not place to the devices with headroom
in its direction, largest headroom first. When every device is at its limit, the widest-range
device takes the rest past its limit with a warning: the converged injection is still written
back, so the stored device powers keep summing to the solved bus injection."""
function _assign_residual!(
    devices::Vector{<:PSY.StaticInjection},
    residual::Float64,
    get_power::Function,
    set_power!::Function,
    get_limits::Function,
    bus::PSY.ACBus,
    quantity::String,
)
    function headroom(d)
        lim = get_limits(d)
        if residual > 0.0
            return lim.max - get_power(d, u"SU")
        end
        return get_power(d, u"SU") - lim.min
    end
    remaining = residual
    rooms = headroom.(devices)
    for i in sortperm(rooms; rev = true)
        room = rooms[i]
        room <= BOUNDS_TOLERANCE && break
        d = devices[i]
        share = copysign(min(abs(remaining), room), residual)
        set_power!(d, (get_power(d, u"SU") + share) * u"SU")
        remaining -= share
        isapprox(remaining, 0.0; atol = ISAPPROX_ZERO_TOLERANCE) && return
    end
    # Every device is at its limit here: the loop either drained a device or stopped at one
    # with no room.
    device = argmax(d -> get_limits(d).max - get_limits(d).min, devices)
    set_point = get_power(device, u"SU") + remaining
    set_power!(device, set_point * u"SU")
    limits = get_limits(device)
    if !(limits.min - BOUNDS_TOLERANCE <= set_point <= limits.max + BOUNDS_TOLERANCE)
        @warn "Bus $(PSY.get_name(bus)): $quantity residual $remaining exceeds the devices' " *
              "limits; units at their limit: $(join(PSY.get_name.(devices), ", ")). " *
              "Unit $(PSY.get_name(device)) set to $quantity = $set_point outside " *
              "[$(limits.min), $(limits.max)]."
    end
    return
end

function _power_redistribution_ref(
    sys::PSY.System,
    P_gen::Float64,
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
    generator_slack_participation_factors::Union{
        Nothing,
        Dict{Tuple{DataType, String}, Float64},
    } = nothing;
    skip_reactive::Bool = false,
)
    devices_ = _bus_sources(bus, bus_injectors)
    all_devices = devices_

    sources = filter(x -> x isa PSY.Source, collect(devices_))
    non_source_devices = filter(x -> typeof(x) !== PSY.Source, collect(devices_))
    if length(sources) > 0 && length(non_source_devices) > 0
        P_gen -= sum(PSY.get_active_power.(sources, (u"SU",)))
        devices_ = setdiff(devices_, sources)
        @warn "Found sources and non-source devices at the same bus. Active power re-distribution is not well defined for this case. Source active power will remain unchanged and remaining active power will be re-distributed among non-source devices."
    elseif length(sources) > 1 && length(non_source_devices) == 0
        Psources = sum(PSY.get_active_power.(sources, (u"SU",)))
        Qsources = sum(PSY.get_reactive_power.(sources, (u"SU",)))
        if isapprox(Psources, P_gen; atol = 0.001) &&
           isapprox(Qsources, Q_gen; atol = 0.001)
            @warn "Only sources found at reference bus --- no redistribution of active or reactive power will take place"
            return
        else
            @warn "Total source P: $(Psources), Total source Q:$(Qsources) Bus P:$(P_gen), Bus Q:$(Q_gen)"
            error("Sources do not match P and/or Q requirements for reference bus.")
        end
    end
    if length(devices_) == 1
        device = first(devices_)
        PSY.set_active_power!(device, P_gen * u"SU")
        skip_reactive ||
            _reactive_power_redistribution_pv(
                sys,
                Q_gen,
                bus,
                max_iterations,
                bus_injectors,
            )
        return
    elseif length(devices_) > 1
        devices =
            sort(collect(devices_); by = x -> get_active_power_limits_for_power_flow(x).max)
    else
        error("No devices in bus $(PSY.get_name(bus))")
    end

    if !isnothing(generator_slack_participation_factors)
        devices_gspf = Dict()
        for ((t, n), f) in generator_slack_participation_factors
            c = PSY.get_component(t, sys, n)
            PSY.get_bus(c) == bus && c ∈ all_devices && (devices_gspf[c] = f)
        end

        if isempty(devices_gspf)
            @debug "No devices with slack factors for bus $(PSY.get_name(bus))"
        else
            to_redistribute = P_gen - sum(PSY.get_active_power.(all_devices, (u"SU",)))
            sum_bus_gspf = sum(values(devices_gspf))
            if iszero(sum_bus_gspf)
                error(
                    "Generator slack participation factors at REF bus $(PSY.get_name(bus)) " *
                    "sum to zero across $(length(devices_gspf)) device(s) " *
                    "($(join(PSY.get_name.(keys(devices_gspf)), ", "))); cannot absorb " *
                    "$(to_redistribute) MW of slack with zero total participation.",
                )
            end

            for (device, factor) in devices_gspf
                PSY.set_active_power!(
                    device,
                    (
                        PSY.get_active_power(device, u"SU") +
                        to_redistribute * factor / sum_bus_gspf
                    ) * u"SU",
                )
            end
            skip_reactive ||
                _reactive_power_redistribution_pv(
                    sys, Q_gen, bus, max_iterations, bus_injectors,
                )
            return
        end
    end

    sum_basepower = sum([g.max for g in get_active_power_limits_for_power_flow.(devices)])
    if !isfinite(sum_basepower)
        unbounded = [
            "$(typeof(d)) $(PSY.get_name(d))" for
            d in devices if !isfinite(get_active_power_limits_for_power_flow(d).max)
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
    p_residual = P_gen
    units_at_limit = Vector{Int}()
    for (ix, d) in enumerate(devices)
        p_limits = get_active_power_limits_for_power_flow(d)
        part_factor = p_limits.max / sum_basepower
        p_frac = P_gen * part_factor
        p_set_point = clamp(p_frac, p_limits.min, p_limits.max)
        if (p_frac >= p_limits.max - BOUNDS_TOLERANCE) ||
           (p_frac <= p_limits.min + BOUNDS_TOLERANCE)
            push!(units_at_limit, ix)
            @warn "Unit $(PSY.get_name(d)) set at the limit $(p_set_point). P_max = $(p_limits.max) P_min = $(p_limits.min)"
        end
        PSY.set_active_power!(d, p_set_point * u"SU")
        p_residual -= p_set_point
    end

    if !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        @debug "Ref Bus voltage residual $p_residual"
        it = 0
        while !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            if length(units_at_limit) + 1 >= length(devices)
                break
            end
            removed_power = sum(
                get_active_power_limits_for_power_flow(devices[ix]).max for
                ix in units_at_limit;
                init = 0.0,
            )
            free_capacity = sum_basepower - removed_power
            iszero(free_capacity) && error(
                "Bus $(PSY.get_name(bus)): the devices not at their limit have no active " *
                "power capacity to absorb the residual P = $p_residual.",
            )
            reallocated_p = 0.0
            for (ix, d) in enumerate(devices)
                ix ∈ units_at_limit && continue
                p_limits = get_active_power_limits_for_power_flow(d)
                part_factor = p_limits.max / free_capacity
                current_p = PSY.get_active_power(d, u"SU")
                p_target = p_residual * part_factor + current_p
                p_set_point = clamp(p_target, p_limits.min, p_limits.max)
                if (p_target >= p_limits.max - BOUNDS_TOLERANCE) ||
                   (p_target <= p_limits.min + BOUNDS_TOLERANCE)
                    push!(units_at_limit, ix)
                    @warn "Unit $(PSY.get_name(d)) set at the limit $(p_set_point). P_max = $(p_limits.max) P_min = $(p_limits.min)"
                end
                PSY.set_active_power!(d, p_set_point * u"SU")
                reallocated_p += p_set_point - current_p
            end
            p_residual -= reallocated_p
            it += 1
            if it > max_iterations
                @warn "Maximum number of iterations for P-redistribution reached at bus $(PSY.get_name(bus)). Number of devices at P limit are: $(length(units_at_limit)) of $(length(devices)) available devices"
                break
            end
        end
        if !isapprox(p_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            _assign_residual!(
                devices,
                p_residual,
                PSY.get_active_power,
                PSY.set_active_power!,
                get_active_power_limits_for_power_flow,
                bus,
                "P",
            )
        end
    end
    skip_reactive ||
        _reactive_power_redistribution_pv(sys, Q_gen, bus, max_iterations, bus_injectors)
    return
end

function _reactive_power_redistribution_pv(
    sys::PSY.System,
    Q_gen::Float64,
    bus::PSY.ACBus,
    max_iterations::Int,
    bus_injectors::Dict{Int, Vector{PSY.StaticInjection}},
)
    @debug "Reactive Power Distribution $(PSY.get_name(bus))"
    # Q_gen excludes devices with no reactive power (`_get_injections!`), so they get no share.
    devices_ = filter(contributes_reactive_power, _bus_sources(bus, bus_injectors))
    sources = filter(x -> typeof(x) == PSY.Source, collect(devices_))
    non_source_devices = filter(x -> typeof(x) !== PSY.Source, collect(devices_))
    if length(sources) > 0 && length(non_source_devices) > 0
        Q_gen -= sum(PSY.get_reactive_power.(sources, (u"SU",)))
        devices_ = setdiff(devices_, sources)
        @warn "Found sources and non-source devices at the same bus. Reactive power re-distribution is not well defined for this case. Source reactive power will remain unchanged and remaining reactive power will be re-distributed among non-source devices."
    elseif length(sources) > 1 && length(non_source_devices) == 0
        Qsources = sum(PSY.get_reactive_power.(sources, (u"SU",)))
        if isapprox(Qsources, Q_gen; atol = 0.001)
            @warn "Only sources found at PV bus --- no redistribution of reactive power will take place"
            return
        else
            @warn "Total source Q:$(Qsources), Bus Q:$(Q_gen)"
            error("Sources do not match Q requirements for PV bus.")
        end
    end
    if length(devices_) == 1
        @debug "Only one generator in the bus"
        q_limits = get_reactive_power_limits_for_power_flow(first(devices_), u"SU")
        if !(q_limits.min - BOUNDS_TOLERANCE <= Q_gen <= q_limits.max + BOUNDS_TOLERANCE)
            @warn "Reactive power at ref bus is outside limits."
        end
        PSY.set_reactive_power!(first(devices_), Q_gen * u"SU")
        return
    elseif length(devices_) > 1
        devices = sort(collect(devices_); by = x -> PSY.get_max_reactive_power(x, u"SU"))
    else
        error("No devices in bus $(PSY.get_name(bus))")
    end
    total_active_power = 0.0
    for d in devices
        if PSY.get_available(d) && !isa(d, PSY.SynchronousCondenser)
            total_active_power += PSY.get_active_power(d, u"SU")
        end
    end

    if isapprox(total_active_power, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        @debug "Total Active Power Output at the bus is $(total_active_power). Using Unit's Base Power"
        sum_basepower = sum(PSY.get_base_power.(devices, (u"NU",)))
        for d in devices
            part_factor = PSY.get_base_power(d, u"NU") / sum_basepower
            PSY.set_reactive_power!(d, Q_gen * part_factor * u"SU")
        end
        return
    end

    q_residual = Q_gen
    units_at_limit = Vector{Int}()

    for (ix, d) in enumerate(devices)
        q_limits = get_reactive_power_limits_for_power_flow(d)
        if isapprox(q_limits.max, 0.0; atol = BOUNDS_TOLERANCE) &&
           isapprox(q_limits.min, 0.0; atol = BOUNDS_TOLERANCE)
            push!(units_at_limit, ix)
            @info "Unit $(PSY.get_name(d)) has no Q control capability. Q_max = $(q_limits.max) Q_min = $(q_limits.min)"
            continue
        end

        fraction = PSY.get_active_power(d, u"SU") / total_active_power

        if fraction == 0.0
            PSY.set_reactive_power!(d, 0.0 * u"SU")
            continue
        else
            @assert fraction > 0
        end

        q_frac = Q_gen * fraction
        q_set_point = clamp(q_frac, q_limits.min, q_limits.max)

        if (q_frac >= q_limits.max - BOUNDS_TOLERANCE) ||
           (q_frac <= q_limits.min + BOUNDS_TOLERANCE)
            push!(units_at_limit, ix)
            @warn "Unit $(PSY.get_name(d)) set at the limit $(q_set_point). Q_max = $(q_limits.max) Q_min = $(q_limits.min)"
        end

        PSY.set_reactive_power!(d, q_set_point * u"SU")
        q_residual -= q_set_point
    end

    if !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        it = 0
        while !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
            if length(units_at_limit) + 1 >= length(devices)
                @debug "At most one device not at the limit in Bus"
                break
            end
            removed_power = sum(PSY.get_active_power.(devices[units_at_limit], (u"SU",)))
            n_free = length(devices) - length(units_at_limit)
            reallocated_q = 0.0
            for (ix, d) in enumerate(devices)
                ix ∈ units_at_limit && continue
                q_limits = get_reactive_power_limits_for_power_flow(d)

                if removed_power < total_active_power
                    fraction =
                        PSY.get_active_power(d, u"SU") /
                        (total_active_power - removed_power)
                elseif isapprox(removed_power, total_active_power)
                    fraction = 1 / n_free
                else
                    error("Remove power can't be larger than the total active power")
                end

                if fraction == 0.0
                    continue
                else
                    PSY.InfrastructureSystems.@assert_op fraction > 0
                end
                current_q = PSY.get_reactive_power(d, u"SU")
                q_frac = q_residual * fraction
                q_set_point = clamp(q_frac + current_q, q_limits.min, q_limits.max)
                # Assign new capacity based on the limits and the fraction
                reallocated_q += q_set_point - current_q
                if ((q_frac + current_q) >= q_limits.max - BOUNDS_TOLERANCE) ||
                   ((q_frac + current_q) <= q_limits.min + BOUNDS_TOLERANCE)
                    push!(units_at_limit, ix)
                    @warn "Unit $(PSY.get_name(d)) set at the limit $(q_set_point). Q_max = $(q_limits.max) Q_min = $(q_limits.min)"
                end

                PSY.set_reactive_power!(d, q_set_point * u"SU")
            end
            q_residual -= reallocated_q
            if isapprox(q_residual, 0; atol = ISAPPROX_ZERO_TOLERANCE)
                break
            end
            it += 1
            if it > max_iterations
                @warn "Maximum number of iterations for Q-redistribution reached. Number of devices at Q limit are: $(length(units_at_limit)) of $(length(devices)) available devices"
                break
            end
        end
    end

    if !isapprox(q_residual, 0.0; atol = ISAPPROX_ZERO_TOLERANCE)
        _assign_residual!(
            devices,
            q_residual,
            PSY.get_reactive_power,
            PSY.set_reactive_power!,
            get_reactive_power_limits_for_power_flow,
            bus,
            "Q",
        )
    end

    @assert isapprox(
        sum(PSY.get_reactive_power.(devices, (u"SU",))),
        Q_gen;
        atol = ISAPPROX_ZERO_TOLERANCE,
    )

    return
end

"""
    _solve_series_interior_voltages(segment_sequence, equivalent_arc, V_endpoints)

Solve for the complex voltages at the interior nodes of a series chain by constructing and
solving the tridiagonal system. Returns a `Vector{ComplexF64}` of length `n-1` where `n`
is the number of segments (i.e. one voltage per interior node). See the docstring of
[`_set_series_interior_voltages!`](@ref) for the mathematical derivation.
"""
function _solve_series_interior_voltages(
    segment_sequence::PNM.BranchesSeries,
    equivalent_arc::Tuple{Int, Int},
    V_endpoints::Tuple{ComplexF64, ComplexF64},
    nrd::PNM.NetworkReductionData,
)
    chain_len = PNM.length(segment_sequence)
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
    _set_series_interior_voltages!(sys, segment_sequence, equivalent_arc, V_endpoints, temp_bus_map)

Set the voltages at interior buses of a series chain from the solved interior voltages.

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
function _set_series_interior_voltages!(
    sys::PSY.System,
    segment_sequence::PNM.BranchesSeries,
    equivalent_arc::Tuple{Int, Int},
    V_endpoints::Tuple{ComplexF64, ComplexF64},
    temp_bus_map::Dict{Int, String},
    nrd::PNM.NetworkReductionData,
)
    x = _solve_series_interior_voltages(
        segment_sequence,
        equivalent_arc,
        V_endpoints,
        nrd,
    )
    prev_bus_no = equivalent_arc[1]
    for (i, segment) in enumerate(segment_sequence)
        (segment_from, segment_to) = PNM.get_arc_tuple(segment)
        reversed = segment_from != prev_bus_no
        current_bus_no = if reversed
            segment_from
        else
            segment_to
        end
        if i < length(segment_sequence)
            # Interior bus — set its voltage.
            current_bus = PSY.get_component(PSY.ACBus, sys, temp_bus_map[current_bus_no])
            set_voltage!(current_bus, x[i])
        end
        prev_bus_no = current_bus_no
    end
    return
end

"""
    _segment_flow_entry(segment, V_from, V_to, nrd)

Compute a `BranchFlowEntry` for a single segment given its endpoint voltages. Returns the
from-to and to-from complex power flows, plus losses. For non-line segments, the
reactive loss is the sum of the terminal reactive powers from the complete branch
admittance model.
"""
function _segment_flow_entry(
    segment::PSY.ACTransmission,
    V_from::ComplexF64,
    V_to::ComplexF64,
    nrd::PNM.NetworkReductionData,
)
    (y11, y12, y21, y22) = PNM.ybus_branch_entries(segment, nrd)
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
    _segment_flow_entry(segment::PSY.Line, V_from, V_to, nrd)

Compute a `BranchFlowEntry` for a transmission line using its endpoint voltages.
Terminal active and reactive powers use the complete line admittance model. Active
losses and reactive losses are reported from the series element, excluding line
charging and line-connected shunt contributions.
"""
function _segment_flow_entry(
    segment::PSY.Line,
    V_from::ComplexF64,
    V_to::ComplexF64,
    nrd::PNM.NetworkReductionData,
)
    (y11, y12, y21, y22) = PNM.ybus_branch_entries(segment, nrd)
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
    _set_group_interior_voltages!(sys, group, arc, V_endpoints, temp_bus_map, nrd)

Set interior bus voltages for every series chain held inside a parallel group. All members of
a group span the same bus pair, so each chain is solved from the group's endpoint voltages,
swapped for a member keyed the other way. A group of physical branches has no interior buses
and is a no-op.
"""
function _set_group_interior_voltages!(
    sys::PSY.System,
    group::PNM.AbstractBranchesParallel,
    arc::Tuple{Int, Int},
    V_endpoints::Tuple{ComplexF64, ComplexF64},
    temp_bus_map::Dict{Int, String},
    nrd::PNM.NetworkReductionData,
)
    for member in group
        member_arc = PNM.get_arc_tuple(member, nrd)
        V_member =
            member_arc[1] == arc[1] ? V_endpoints : (V_endpoints[2], V_endpoints[1])
        _set_group_interior_voltages!(
            sys,
            member,
            member_arc,
            V_member,
            temp_bus_map,
            nrd,
        )
    end
    return
end

function _set_group_interior_voltages!(
    sys::PSY.System,
    chain::PNM.BranchesSeries,
    arc::Tuple{Int, Int},
    V_endpoints::Tuple{ComplexF64, ComplexF64},
    temp_bus_map::Dict{Int, String},
    nrd::PNM.NetworkReductionData,
)
    _set_series_interior_voltages!(sys, chain, arc, V_endpoints, temp_bus_map, nrd)
    return
end

# A physical branch has no interior buses.
_set_group_interior_voltages!(
    ::PSY.System,
    ::PSY.ACTransmission,
    ::Tuple{Int, Int},
    ::Tuple{ComplexF64, ComplexF64},
    ::Dict{Int, String},
    ::PNM.NetworkReductionData,
) = nothing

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
    push!(entries, _segment_flow_entry(member, V_from, V_to, nrd))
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

"""Absolute tolerance between a recomputed and a stored from-side arc flow. The stored flow
multiplies by PNM's ComplexF32 arc admittances, so on a near-zero-impedance branch
(|y| ~ 1e6) their rounding alone exceeds a fixed 1e-3."""
function _stored_flow_atol(
    branch::PSY.ACTransmission,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
    nrd::PNM.NetworkReductionData,
)
    (V_from, V_to) = _get_arc_endpoint_voltages(data, arc, time_step)
    (y11, y12, _, _) = PNM.ybus_branch_entries(branch, nrd)
    return 1e-3 + eps(Float32) * abs(V_from) * (abs(y11 * V_from) + abs(y12 * V_to))
end

"""
    _compute_segment_flows(arc_entry, data, arc, time_step) -> Vector{BranchFlowEntry}

Compute per-segment branch flow entries from arc-level data and endpoint voltages.
Dispatches on the arc entry type (direct, 3WT, parallel, series).
"""
function _compute_segment_flows(
    arc_entry::Union{PSY.ACTransmission, PNM.ThreeWindingTransformerCircuit},
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
)
    (V_from, V_to) = _get_arc_endpoint_voltages(data, arc, time_step)
    return [_segment_flow_entry(arc_entry, V_from, V_to, get_network_reduction_data(data))]
end

function _compute_segment_flows(
    arc_entry::PNM.AbstractBranchesParallel,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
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
            ),
        )
    end
    return entries
end

function _compute_segment_flows(
    arc_entry::PNM.BranchesSeries,
    data::ACPowerFlowData,
    arc::Tuple{Int, Int},
    time_step::Int,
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

# Write the solved VSC / MTDC state back to the PSY components. VSC lines are keyed by
# reduction-mapped arc tuple, ICs by (AC bus number, DC bus number); parallel components sharing a
# key are consumed positionally (lowering and write-back iterate the same collections).
function _write_vsc_solution!(
    sys::PSY.System,
    data::ACPowerFlowData,
    nrd::PNM.NetworkReductionData,
    time_step::Int,
)
    dcn = get_dc_network(data)
    has_dc_network(dcn) || return
    _write_vsc_line_solution!(sys, data, dcn, nrd, time_step)
    _write_interconnecting_converter_solution!(sys, data, dcn, time_step)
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

function _write_vsc_line_solution!(
    sys::PSY.System,
    data::ACPowerFlowData,
    dcn::DCNetwork,
    nrd::PNM.NetworkReductionData,
    time_step::Int,
)
    arc_to_lines = Dict{Tuple{Int, Int}, Vector{PSY.TwoTerminalVSCLine}}()
    for vsc in PSY.get_available_components(PSY.TwoTerminalVSCLine, sys)
        # g == 0 lines are open DC links, not lowered into the DC network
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
    # remap the recorded (raw) terminal numbers like `get_arc_tuple` remaps the arc key
    rmap = PNM.get_reverse_bus_search_map(nrd)
    for b in 1:n_dc_branches(dcn)
        nf = dcn.branch_from[b]
        nt = dcn.branch_to[b]
        # MTDC (`TModelHVDCLine`) branches join real-numbered `DCBus` nodes; skip them here
        (dcn.node_number[nf] == -1 && dcn.node_number[nt] == -1) || continue
        cf = conv_at_node[nf]
        ct = conv_at_node[nt]
        from_number = dcn.converter_ac_bus_number[cf]
        to_number = dcn.converter_ac_bus_number[ct]
        arc = (get(rmap, from_number, from_number), get(rmap, to_number, to_number))
        vsc = popfirst!(arc_to_lines[arc])
        # from→to link flow = AC power drawn at the from terminal: −p_c_from
        PSY.set_active_power_flow!(vsc, -dcn.p_c[cf, time_step] * u"SU")
        PSY.set_reactive_power_from!(vsc, dcn.q_c[cf, time_step] * u"SU")
        PSY.set_reactive_power_to!(vsc, dcn.q_c[ct, time_step] * u"SU")
        Vm_from = data.bus_magnitude[dcn.converter_ac_bus_ix[cf], time_step]
        Vdc_from = dcn.node_vdc[nf, time_step]
        # the from converter injects −P_dc/V_dc into the line; dc_current is positive from→to
        PSY.set_dc_current!(
            vsc,
            -_vsc_pdc(dcn, cf, Vm_from, time_step) / Vdc_from *
            _vsc_current_base_ka(vsc, PSY.get_base_power(sys)),
        )
    end
    return
end

function _write_interconnecting_converter_solution!(
    sys::PSY.System,
    data::ACPowerFlowData,
    dcn::DCNetwork,
    time_step::Int,
)
    key_to_convs = Dict{Tuple{Int, Int}, Vector{Int}}()
    for c in 1:n_vsc_converters(dcn)
        node = dcn.converter_dc_node_ix[c]
        number = dcn.node_number[node]
        # point-to-point converters have no DCBus; handled via their DC branch above
        number == -1 && continue
        key = (dcn.converter_ac_bus_number[c], number)
        push!(get!(() -> Int[], key_to_convs, key), c)
    end
    isempty(key_to_convs) && return
    for ic in PSY.get_available_components(PSY.InterconnectingConverter, sys)
        key = (PSY.get_number(PSY.get_bus(ic)), PSY.get_number(PSY.get_dc_bus(ic)))
        # an IC whose AC bus was removed by network reduction is not lowered
        haskey(key_to_convs, key) || continue
        c = popfirst!(key_to_convs[key])
        Vm = data.bus_magnitude[dcn.converter_ac_bus_ix[c], time_step]
        # active_power is DC-side: positive = drawn from the DC bus into AC (P_dc = p_c + losses)
        PSY.set_active_power!(ic, _vsc_pdc(dcn, c, Vm, time_step) * u"SU")
    end
    return
end

"""
Updates system voltages and powers with power flow results
"""
function write_power_flow_solution!(
    sys::PSY.System,
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    data::ACPowerFlowData,
    max_iterations::Int,
    time_step::Int = 1,
)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))

    # getting bus by number is slow, O(n), so use names instead.
    temp_bus_map = Dict{Int, String}(
        PSY.get_number(b) => PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)
    )

    gspf = if isempty(get_computed_gspf(data))
        nothing
    else
        get_computed_gspf(data)[time_step]
    end
    bus_injectors = _build_bus_injector_map(pf, sys)

    # once redistribution is working again, could remove skip_redistribution.
    bus_lookup = get_bus_lookup(data)
    for (bus_number, reduced_buses) in PNM.get_bus_reduction_map(nrd)
        if length(reduced_buses) == 0
            # no reduction.
            bus_name = temp_bus_map[bus_number]
            bus = PSY.get_component(PSY.ACBus, sys, bus_name)
            ix = bus_lookup[bus_number]
            bustype = data.bus_type[ix, time_step] # may not be the same as bus.bustype!
            if _bustype_write_back_needed(PSY.get_bustype(bus), bustype)
                @warn "Changing system bus type at bus $(PSY.get_name(bus)) to match " *
                      "power flow bus type." maxlog = PF_MAX_LOG
                PSY.set_bustype!(bus, bustype)
            end
            if bustype == PSY.ACBusTypes.REF && !pf.skip_redistribution
                P_gen = data.bus_active_power_injections[ix, time_step]
                Q_gen = data.bus_reactive_power_injections[ix, time_step]
                _power_redistribution_ref(
                    sys,
                    P_gen,
                    Q_gen,
                    bus,
                    max_iterations,
                    bus_injectors,
                    gspf,
                )
            elseif bustype == PSY.ACBusTypes.PV
                Q_gen = data.bus_reactive_power_injections[ix, time_step]
                bus.angle = data.bus_angles[ix, time_step]
                # If the PV bus has a nonzero slack participation factor,
                # then not only reactive power but also active power could have been changed
                # in the power flow calculation. This requires the same
                # active and reactive power redistribution step as for the REF bus.
                if data.bus_slack_participation_factors[ix, time_step] != 0.0 &&
                   !pf.skip_redistribution
                    P_gen = data.bus_active_power_injections[ix, time_step]
                    _power_redistribution_ref(
                        sys,
                        P_gen,
                        Q_gen,
                        bus,
                        max_iterations,
                        bus_injectors,
                        gspf,
                    )
                elseif !pf.skip_redistribution
                    _reactive_power_redistribution_pv(
                        sys, Q_gen, bus, max_iterations, bus_injectors,
                    )
                end
            elseif bustype == PSY.ACBusTypes.PQ
                Vm = data.bus_magnitude[ix, time_step]
                θ = data.bus_angles[ix, time_step]
                PSY.set_magnitude!(bus, Vm * u"CU")
                PSY.set_angle!(bus, θ)
            end
        else
            @warn "Buses $reduced_buses were reduced into bus $bus_number: skipping reactive" *
                  " power redistribution and leaving voltage fields unchanged for those" *
                  " buses" maxlog = PF_MAX_LOG
        end
    end

    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    arc_lookup = get_arc_lookup(data)

    # Set flows for direct branches, which include each 3WT circuit on its star-point arc.
    # Assert that voltage-recomputed flows match pre-computed arc-level flows.
    for (arc, branch) in PNM.get_direct_branch_map(nrd)
        flow_entries = _compute_segment_flows(branch, data, arc, time_step)
        @assert length(flow_entries) == 1
        flow_entry = flow_entries[1]
        arc_ix = arc_lookup[arc]
        p_arc = data.arc_active_power_flow_from_to[arc_ix, time_step]
        q_arc = data.arc_reactive_power_flow_from_to[arc_ix, time_step]
        if !(
            isapprox(flow_entry.P_from_to, p_arc; atol = 1e-3) &&
            isapprox(flow_entry.Q_from_to, q_arc; atol = 1e-3)
        )
            atol = _stored_flow_atol(branch, data, arc, time_step, nrd)
            @assert isapprox(flow_entry.P_from_to, p_arc; atol) "Flow mismatch at " *
                                                                "arc $arc: recomputed P=$(flow_entry.P_from_to), stored P=$p_arc"
            @assert isapprox(flow_entry.Q_from_to, q_arc; atol) "Flow mismatch at " *
                                                                "arc $arc: recomputed Q=$(flow_entry.Q_from_to), stored Q=$q_arc"
        end
        set_power_flow!(branch, flow_entry.P_from_to + im * flow_entry.Q_from_to)
    end

    if get_lcc_count(data) > 0
        for (i, name) in enumerate(get_lcc_names(data))
            lcc = PSY.get_component(PSY.TwoTerminalLCCLine, sys, name)
            PSY.set_rectifier_tap_setting!(lcc, data.lcc.rectifier.tap[i, time_step])
            PSY.set_inverter_tap_setting!(lcc, data.lcc.inverter.tap[i, time_step])
            PSY.set_rectifier_delay_angle!(
                lcc,
                data.lcc.rectifier.thyristor_angle[i, time_step],
            )
            PSY.set_inverter_extinction_angle!(
                lcc,
                data.lcc.inverter.thyristor_angle[i, time_step],
            )
            PSY.set_active_power_flow!(
                lcc,
                data.lcc.arc_active_power_flow_from_to[i, time_step] * u"SU",
            )
        end
    end

    _write_vsc_solution!(sys, data, nrd, time_step)

    # Series branches: set interior bus voltages, then compute and set flows.
    bus_lookup = get_bus_lookup(data)
    for (equivalent_arc, segments) in PNM.get_series_branch_map(nrd)
        V_endpoints = _get_arc_endpoint_voltages(data, equivalent_arc, time_step)
        _set_series_interior_voltages!(
            sys,
            segments,
            equivalent_arc,
            V_endpoints,
            temp_bus_map,
            nrd,
        )
        flow_entries = _compute_segment_flows(segments, data, equivalent_arc, time_step)
        _apply_flow_entries!(flow_entries, segments)
    end

    # Parallel branches: compute individual flows and set on each branch. A group whose
    # members are series chains also owns interior buses, so those are set here too.
    for (equiv_arc, parallel_branches) in PNM.get_parallel_branch_map(nrd)
        _set_group_interior_voltages!(
            sys,
            parallel_branches,
            equiv_arc,
            _get_arc_endpoint_voltages(data, equiv_arc, time_step),
            temp_bus_map,
            nrd,
        )
        flow_entries = _compute_segment_flows(parallel_branches, data, equiv_arc, time_step)
        _apply_flow_entries!(flow_entries, parallel_branches)
    end
    return
end

"""
Store a DC power-flow solution into the system: bus angles, unit voltage
magnitudes, bus types, and redistributed active generation at REF buses and
any bus with a nonzero slack participation factor. Branch flows are not
written (the DC flow model differs from the voltage-recomputed AC flows;
use the `solve_power_flow` DataFrame output for DC flows).
"""
function write_power_flow_solution!(
    sys::PSY.System,
    pf::AbstractDCPowerFlow,
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    max_iterations::Int,
    time_step::Int = 1,
)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    temp_bus_map = Dict{Int, String}(
        PSY.get_number(b) => PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)
    )
    if isempty(get_computed_gspf(data))
        gspf = nothing
    else
        gspf = get_computed_gspf(data)[time_step]
    end
    bus_injectors = _build_bus_injector_map(pf, sys)
    bus_lookup = get_bus_lookup(data)
    for (bus_number, reduced_buses) in PNM.get_bus_reduction_map(nrd)
        if !iszero(length(reduced_buses))
            @warn "Buses $reduced_buses were reduced into bus $bus_number: leaving " *
                  "their fields unchanged." maxlog = PF_MAX_LOG
            continue
        end
        bus_name = temp_bus_map[bus_number]
        bus = PSY.get_component(PSY.ACBus, sys, bus_name)
        ix = bus_lookup[bus_number]
        bustype = data.bus_type[ix, time_step]
        if _bustype_write_back_needed(PSY.get_bustype(bus), bustype)
            @warn "Changing system bus type at bus $(PSY.get_name(bus)) to match " *
                  "power flow bus type." maxlog = PF_MAX_LOG
            PSY.set_bustype!(bus, bustype)
        end
        PSY.set_angle!(bus, data.bus_angles[ix, time_step])
        PSY.set_magnitude!(bus, 1.0 * u"CU")
        participates = !iszero(data.bus_slack_participation_factors[ix, time_step])
        redistribute =
            !pf.skip_redistribution &&
            (bustype == PSY.ACBusTypes.REF || participates)
        if redistribute
            P_gen = data.bus_active_power_injections[ix, time_step]
            Q_gen = data.bus_reactive_power_injections[ix, time_step]
            _power_redistribution_ref(
                sys,
                P_gen,
                Q_gen,
                bus,
                max_iterations,
                bus_injectors,
                gspf;
                skip_reactive = true,
            )
        end
    end
    return
end

"""Apply `BranchFlowEntry` results to branch objects. Entries and branches are matched
by iterating in the same order they were generated. Returns the number of entries consumed."""
function _apply_flow_entries!(
    entries::Vector{BranchFlowEntry},
    segment::PSY.ACTransmission,
    entry_ix::Int,
)
    entry = entries[entry_ix]
    @assert entry.name == PNM.get_name(segment)
    set_power_flow!(segment, entry.P_from_to + im * entry.Q_from_to)
    return entry_ix + 1
end

function _apply_flow_entries!(
    entries::Vector{BranchFlowEntry},
    segment::PNM.AbstractBranchesParallel,
    entry_ix::Int = 1,
)
    # Members are dispatched rather than assumed to be physical branches: a degree-two
    # reduction groups sibling chains onto one arc, and each chain contributes one entry per
    # segment, not one entry for itself.
    for member in segment
        entry_ix = _apply_flow_entries!(entries, member, entry_ix)
    end
    return entry_ix
end

function _apply_flow_entries!(
    entries::Vector{BranchFlowEntry},
    segments::PNM.BranchesSeries,
    entry_ix::Int = 1,
)
    for segment in segments
        entry_ix = _apply_flow_entries!(entries, segment, entry_ix)
    end
    return entry_ix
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
    relaxed_names =
        Set(r.name for r in get(aid.relaxed, time_step, RelaxedAreaRecord[]))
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
        delta_p_pu = 0.0
        if area.name in relaxed_names
            schedule_status = :relaxed
        else
            delta_p_pu = aid.pristine_delta_p[area.tail_ix, time_step]
        end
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

# Point-to-point `TwoTerminalVSCLine` results, one row per line. Mirrors the dcn→component mapping
# in `_write_vsc_line_solution!`: a line is the DC branch joining its two point-to-point nodes.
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

# `InterconnectingConverter` (true MTDC AC↔DC interface) results, one row per converter. Mirrors
# `_write_interconnecting_converter_solution!`. `P_dc` = DC-side power drawn (AC power + converter
# loss); powers in MW/MVAr, voltages in p.u.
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
                mode = string(dcn.converter_mode[c]),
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

    rectifier_tap = data.lcc.rectifier.tap[:, time_step]
    inverter_tap = data.lcc.inverter.tap[:, time_step]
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
    for (flow_entry, ix_arc) in _all_branch_flow_entries(
        data,
        arc_P_from_to,
        arc_Q_from_to,
        arc_P_to_from,
        arc_Q_to_from,
        arc_P_losses,
        time_step,
    )
        push!(result, flow_entry)
        result.angle_diff[result.count] = arc_angle_diff[ix_arc]
    end
    @assert result.count == n_branches
    return result
end

"""Per-branch flow entries for every arc in the direct, parallel and series branch maps, each
paired with the row of its arc in `get_arc_lookup(data)`."""
function _all_branch_flow_entries(
    data::PowerFlowData,
    arc_P_from_to::Vector{Float64},
    arc_Q_from_to::Vector{Float64},
    arc_P_to_from::Vector{Float64},
    arc_Q_to_from::Vector{Float64},
    arc_P_losses::Vector{Float64},
    time_step::Int,
)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    arc_lookup = get_arc_lookup(data)
    out = Tuple{BranchFlowEntry, Int}[]
    sizehint!(
        out,
        length(PNM.get_reverse_direct_branch_map(nrd)) +
        length(PNM.get_reverse_parallel_branch_map(nrd)) +
        length(PNM.get_reverse_series_branch_map(nrd)),
    )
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
                arc_lookup,
                arc_P_from_to,
                arc_Q_from_to,
                arc_P_to_from,
                arc_Q_to_from,
                arc_P_losses,
                time_step,
            )
                push!(out, (flow_entry, ix_arc))
            end
        end
    end
    return out
end

"""Non-AC: distribute pre-computed arc-level flows to individual branches.
When `arc_P_losses` are provided (e.g. from lossy DC power flow), they are passed
through to `_distribute_arc_flows` instead of being recomputed as `R·P²`."""
function _branch_flow_entries(
    entry,
    data::PowerFlowData,
    arc::Tuple{Int, Int},
    arc_lookup::Dict{Tuple{Int, Int}, Int},
    arc_P_from_to::Vector{Float64},
    arc_Q_from_to::Vector{Float64},
    arc_P_to_from::Vector{Float64},
    arc_Q_to_from::Vector{Float64},
    arc_P_losses::Vector{Float64},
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
    ::Dict{Tuple{Int, Int}, Int},
    ::Vector{Float64},
    ::Vector{Float64},
    ::Vector{Float64},
    ::Vector{Float64},
    ::Vector{Float64},
    time_step::Int,
)
    return _compute_segment_flows(entry, data, arc, time_step)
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
        m = PNM.compute_parallel_multiplier(arc_entry, br)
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
    n_segments = length(arc_entry)
    for (segment, orientation) in zip(arc_entry, PNM.get_segment_orientations(arc_entry))
        P_ft = P_from_to
        Q_ft = Q_from_to
        P_tf = P_to_from
        Q_tf = Q_to_from
        if orientation == :ToFrom
            (P_ft, P_tf) = (P_tf, P_ft)
            (Q_ft, Q_tf) = (Q_tf, Q_ft)
        end
        _distribute_arc_flows!(
            entries,
            segment,
            nrd,
            P_ft,
            Q_ft,
            P_tf,
            Q_tf,
            arc_P_losses / n_segments,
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

`P_load`/`Q_load` report total bus withdrawal, including switched-shunt and StandardLoad
constant-current/impedance (ZIP) terms, not just the constant-power load bucket.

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
    @info("Voltages are exported in pu. Powers are exported in MW/MVAr.")
    busIxToFAPower = _calculate_fixed_admittance_powers(sys, data, time_step)
    for (bus_ix, fa_power) in busIxToFAPower
        data.bus_active_power_withdrawals[bus_ix, time_step] += fa_power[1]
        data.bus_reactive_power_withdrawals[bus_ix, time_step] += fa_power[2]
    end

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

    # Total withdrawal, not the constant-power bucket alone: switched shunts and
    # StandardLoad's constant-current/impedance terms live in the ZIP withdrawal buckets and
    # are otherwise left out of P_load/Q_load, though they are in the solved injections.
    P_load_total = [
        get_bus_active_power_total_withdrawals(data, ix, time_step) for
        ix in eachindex(bus_numbers)
    ]
    Q_load_total = [
        get_bus_reactive_power_total_withdrawals(data, ix, time_step) for
        ix in eachindex(bus_numbers)
    ]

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
    _add_vsc_results!(results, sys, data, PSY.get_base_power(sys), time_step)
    results["area_interchange_results"] =
        area_interchange_results_dataframe(sys, data, time_step)
    return results
end

"""
     update_system!(sys::PSY.System, data::PowerFlowData; time_step = 1)

Modify the values in the given [`PowerSystems.System`](@extref) to correspond to the
given `PowerFlowData` such that if a new `PowerFlowData` is constructed from the resulting
system it is the same as `data`. See also [`write_power_flow_solution!`](@ref). NOTE this
assumes that `data` was initialized from `sys` and then solved with no further
modifications.
"""
function update_system!(sys::PSY.System, data::PowerFlowData; time_step = 1)
    nrd = PNM.get_network_reduction_data(get_power_network_matrix(data))
    if !isempty(PNM.get_reductions(nrd))
        error("update_system! does not support systems with network reductions.")
    end
    bus_injectors = _build_bus_injector_map(get_pf(data), sys)
    removed_buses = PNM.get_removed_buses(nrd)
    bus_lookup = get_bus_lookup(data)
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
        bus_index = bus_lookup[bus_number]
        bus_type = data.bus_type[bus_index, time_step]  # use this instead of bus.bustype to account for PV -> PQ
        if bus_type == PSY.ACBusTypes.REF
            # For REF bus, voltage and angle are fixed; update active and reactive
            P_gen = data.bus_active_power_injections[bus_index, time_step]
            Q_gen = data.bus_reactive_power_injections[bus_index, time_step]
            _power_redistribution_ref(
                sys,
                P_gen,
                Q_gen,
                bus,
                DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
                bus_injectors,
            )
        elseif bus_type == PSY.ACBusTypes.PV
            # For PV bus, active and voltage are fixed; update reactive and angle
            Q_gen = data.bus_reactive_power_injections[bus_index, time_step]
            _reactive_power_redistribution_pv(
                sys,
                Q_gen,
                bus,
                DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
                bus_injectors,
            )
            PSY.set_angle!(bus, data.bus_angles[bus_index, time_step])
        elseif bus_type == PSY.ACBusTypes.PQ
            # For PQ bus, active and reactive are fixed; update voltage and angle
            Vm = data.bus_magnitude[bus_index, time_step]
            PSY.set_magnitude!(bus, Vm * u"CU")
            PSY.set_angle!(bus, data.bus_angles[bus_index, time_step])
            # if it used to be a PV bus, also set the Q value -- unless correct_bustypes
            # demoted it to PQ for having no available source, in which case there is no
            # device left to redistribute reactive power onto.
            if bus.bustype == PSY.ACBusTypes.PV &&
               haskey(bus_injectors, PSY.get_number(bus))
                Q_gen = data.bus_reactive_power_injections[bus_index, time_step]
                _reactive_power_redistribution_pv(sys, Q_gen, bus,
                    DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors)
                # now both the Q and the Vm, Va are correct for this kind of buses
            end
        end
    end
end

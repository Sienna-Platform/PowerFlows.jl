# `removed_buses` from PNM covers merged/radial reductions. Topologically isolated buses are
# also out of the power flow — excluded from `bus_lookup` with no merge representative — but
# are not in that set, so a device (e.g. a load) still attached to one would KeyError in the
# `_get_*` device loops. Fold them in so those loops skip them like any other removed bus.
function _removed_buses(data::PowerFlowData, sys::PSY.System)
    nrd = get_network_reduction_data(data)
    bus_lookup = get_bus_lookup(data)
    return union(
        PNM.get_removed_buses(nrd),
        Set(
            PSY.get_number(b) for b in PSY.get_components(PSY.ACBus, sys) if
            !haskey(bus_lookup, PNM.get_mapped_bus_number(nrd, b))
        ),
    )
end

"""
Sets the fields of a PowerFlowData struct to match the given System.
"""
function initialize_power_flow_data!(
    data::PowerFlowData,
    pf::PowerFlowEvaluationModel,
    sys::System;
    correct_bustypes = false,
    subnetworks::Dict{Int, Set{Int}} = PNM.find_subnetworks(sys),
)
    nrd = get_network_reduction_data(data)
    reverse_bus_search_map = PNM.get_reverse_bus_search_map(nrd)
    bus_reduction_map = PNM.get_bus_reduction_map(nrd)
    bus_lookup = get_bus_lookup(data)
    n_buses = length(bus_lookup)
    removed_buses = _removed_buses(data, sys)

    # bus types and magnitudes; every angle starts at 0.0
    bus_type = Vector{PSY.ACBusTypes.Value}(undef, n_buses)
    bus_magnitude = ones(Float64, n_buses)
    _initialize_bus_data!(
        pf,
        bus_type,
        bus_magnitude,
        data.unscheduled_buses,
        bus_lookup,
        bus_reduction_map,
        reverse_bus_search_map,
        sys,
        correct_bustypes;
        subnetworks = subnetworks,
        controlled_devices = get_controlled_devices(data),
    )
    # initialize for all time steps, or just the first?
    data.bus_type[:, :] .= bus_type
    data.bus_angles .= 0.0
    data.bus_magnitude[:, :] .= bus_magnitude
    data.bus_voltage_setpoint[:, :] .= bus_magnitude
    data.start_bus_type .= bus_type
    # A bus without a voltage target holds NaN, so that a solve cannot take the start value 1.0
    # as its target.
    for bus in keys(data.unscheduled_buses)
        data.bus_voltage_setpoint[bus_lookup[bus], :] .= NaN
    end
    fill!(data.q_limit_flipped, false)
    fill!(data.q_limit_start, 0.0)

    # active, reactive power injections, withdrawals
    bus_active_power_injections = zeros(Float64, n_buses)
    bus_reactive_power_injections = zeros(Float64, n_buses)
    null_active_setpoints = PSY.StaticInjection[]
    null_reactive_setpoints = PSY.StaticInjection[]
    _get_injections!(
        pf,
        bus_active_power_injections,
        bus_reactive_power_injections,
        null_active_setpoints,
        null_reactive_setpoints,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        sys,
    )
    _record_null_active_inputs!(
        data.null_active_inputs,
        null_active_setpoints,
        bus_type,
        bus_lookup,
        reverse_bus_search_map,
    )
    _check_null_reactive_setpoints(
        null_reactive_setpoints,
        bus_type,
        bus_lookup,
        reverse_bus_search_map,
    )
    # Broadcast seeds every column from the snapshot; time-varying callers (PSI, prepare_ts_data!)
    # overwrite columns afterward. An unfilled column would solve as zero, not the snapshot.
    data.bus_active_power_injections .= bus_active_power_injections
    data.bus_reactive_power_injections .= bus_reactive_power_injections

    # bus active power range and per-generator headroom for headroom-proportional
    # distributed slack. generator_headroom is populated inside
    # _compute_bus_active_power_range! to avoid a second pass over the same components.
    generator_headroom = nothing
    if get_distribute_slack_proportional_to_headroom(pf)
        generator_headroom = Dict{Tuple{DataType, String}, Float64}()
        _compute_bus_active_power_range!(
            pf,
            data.bus_active_power_range,
            bus_lookup,
            reverse_bus_search_map,
            removed_buses,
            sys,
            generator_headroom,
        )
    end

    # active power withdrawals, constant current and impedance withdrawals
    bus_active_power_withdrawals = zeros(Float64, n_buses)
    bus_reactive_power_withdrawals = zeros(Float64, n_buses)
    bus_active_power_constant_current_withdrawals = zeros(Float64, n_buses)
    bus_reactive_power_constant_current_withdrawals = zeros(Float64, n_buses)
    bus_active_power_constant_impedance_withdrawals = zeros(Float64, n_buses)
    bus_reactive_power_constant_impedance_withdrawals = zeros(Float64, n_buses)
    _get_withdrawals!(
        pf,
        bus_active_power_withdrawals,
        bus_reactive_power_withdrawals,
        bus_active_power_constant_current_withdrawals,
        bus_reactive_power_constant_current_withdrawals,
        bus_active_power_constant_impedance_withdrawals,
        bus_reactive_power_constant_impedance_withdrawals,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        sys,
        get_controlled_devices(data),
    )
    data.bus_active_power_withdrawals .= bus_active_power_withdrawals
    data.bus_reactive_power_withdrawals .= bus_reactive_power_withdrawals
    # Constant-I/Z baselines are time-invariant; broadcast so the per-step control delta on
    # column `ts` keeps its baseline at `ts≥2`.
    data.bus_active_power_constant_current_withdrawals .=
        bus_active_power_constant_current_withdrawals
    data.bus_reactive_power_constant_current_withdrawals .=
        bus_reactive_power_constant_current_withdrawals
    data.bus_active_power_constant_impedance_withdrawals .=
        bus_active_power_constant_impedance_withdrawals
    data.bus_reactive_power_constant_impedance_withdrawals .=
        bus_reactive_power_constant_impedance_withdrawals

    # reactive power bounds
    bus_reactive_power_bounds = Vector{Tuple{Float64, Float64}}(undef, n_buses)
    for i in 1:n_buses
        bus_reactive_power_bounds[i] = (0.0, 0.0)
    end
    _get_reactive_power_bound!(
        bus_reactive_power_bounds,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        sys,
    )
    # Bounds are time-invariant but read per `time_step`; broadcast so PV→PQ Q-limit switching
    # fires at `ts≥2` (the matrix is otherwise `(-Inf, Inf)`).
    data.bus_reactive_power_bounds .= bus_reactive_power_bounds

    # bus/generator participation factors
    # remark: everything after the 3rd argument here is contained inside data.
    make_bus_slack_participation_factors!(
        data,
        sys,
        get_slack_participation_factors(pf),
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        length(get_time_step_map(data)),
        n_buses,
        data.bus_type,
    )
    # Headroom-proportional distributed slack: overwrite bus_slack_participation_factors
    # with R_k = P_max - P_setpoint values. This makes the standard distributed slack
    # machinery distribute slack proportional to headroom automatically.
    # The per-generator factors split the slack of a bus among its generators: the DC slack,
    # the generator rows, `update_system!`, and POM read them.
    if get_distribute_slack_proportional_to_headroom(pf)
        n_time_steps = length(get_time_step_map(data))
        for ix in 1:n_buses
            R_k = data.bus_active_power_range[ix, 1]
            R_k == 0.0 && continue
            for t in 1:n_time_steps
                data.bus_slack_participation_factors[ix, t] = R_k
            end
        end
        # Same Dict reference shared across time steps, but never mutated so this is fine.
        append!(get_computed_gspf(data), repeat([generator_headroom], n_time_steps))
    end
    # LCCs: initialize parameters. For DC power flow, this also writes the fixed flows to
    # data.lcc.arc_active_power_flow_from_to and data.lcc.arc_active_power_flow_to_from.
    initialize_LCCParameters!(data, sys, bus_lookup, reverse_bus_search_map, removed_buses)
    # VSC + multi-terminal DC: lower all DC components into the joint DCNetwork (AC path only;
    # the empty placeholder is left in place for DC power flow).
    initialize_DCNetwork!(data, sys, bus_lookup, reverse_bus_search_map, removed_buses)
    # LCCs and VSCs, DC only: accumulate net power into bus_lcc_vsc_power.
    lcc_vsc_fixed_injections!(data, sys, bus_lookup, reverse_bus_search_map, removed_buses)
    # generic HVDC lines: calculate fixed flows and save to generic_hvdc_flows.
    initialize_generic_hvdc_flows!(
        data,
        sys,
        reverse_bus_search_map,
    )
    # generic HVDC lines: accumulate net power into bus_generic_hvdc_power.
    hvdc_fixed_injections!(
        get_bus_generic_hvdc_power(data),
        PSY.TwoTerminalGenericHVDCLine,
        sys,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
    )
    # Phase shifters: precompute the DC per-arc flow offsets and paired bus
    # injections from stored circuit α.
    _populate_phase_shift_terms!(data)
    # ZIP Loads, DC only: convert constant current and impedance components to constant
    # powers via assuming V = 1.0 p.u.
    handle_zip_loads!(data, pf)
    # `PowerFlowData` is immutable but `area_interchange` is a mutable struct: `append!`
    # grows its Vector fields in place (mirroring `lcc`); `delta_p` (a Matrix) can't grow
    # rows in place, so it is reassigned wholesale from `build_area_interchange_data`.
    if get_net_interchange_control(pf)
        aid = build_area_interchange_data(pf, sys, data)
        append!(data.area_interchange.areas, aid.areas)
        append!(data.area_interchange.ties, aid.ties)
        append!(data.area_interchange.dc_ties, aid.dc_ties)
        append!(data.area_interchange.ni_scratch, aid.ni_scratch)
        data.area_interchange.delta_p = aid.delta_p
        append!(data.area_interchange.pristine_areas, aid.pristine_areas)
        append!(data.area_interchange.pristine_ties, aid.pristine_ties)
        append!(data.area_interchange.pristine_dc_ties, aid.pristine_dc_ties)
        data.area_interchange.pristine_delta_p = aid.pristine_delta_p
        append!(data.area_interchange.off_area_loads, aid.off_area_loads)
        append!(data.area_interchange.pristine_off_area_loads, aid.pristine_off_area_loads)
        _reject_controlled_area_ties(get_device_control(pf), data)
    end
    return data
end

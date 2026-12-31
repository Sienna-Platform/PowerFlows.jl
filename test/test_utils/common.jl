const SYSTEM_REIMPORT_COMPARISON_TOLERANCE = 1e-10
# PSS/E RAW numerics round-trip through Float32 (see `fastprint` in psse_export.jl),
# so a re-imported value can differ from the original by up to ~1 Float32 ULP (relative
# eps(Float32) ≈ 1.2e-7). This relative tolerance absorbs that with margin.
const SYSTEM_REIMPORT_RELATIVE_TOLERANCE = 1e-6
const POWERFLOW_COMPARISON_TOLERANCE = 3e-4  # TODO refine -- most comparisons can be made much tighter

power_flow_match_fn(
    a::T,
    b::T,
) where {T <: Union{AbstractFloat, AbstractArray{<:AbstractFloat}}} =
    isapprox(a, b; atol = POWERFLOW_COMPARISON_TOLERANCE) || IS.isequivalent(a, b)
power_flow_match_fn(a, b) = IS.isequivalent(a, b)

# TODO another temporary hack
"Create a version of the RTS_GMLC system that plays nice with the current implementation of AC power flow"
function create_pf_friendly_rts_gmlc()
    sys = build_system(PSISystems, "RTS_GMLC_DA_sys")
    remove_component!(sys, only(get_components(PSY.TwoTerminalHVDC, sys)))  # HVDC power flow not implemented yet
    # Modify some things so reactive power redistribution succeeds
    for (component_type, component_name, new_limits) in [
        (RenewableDispatch, "113_PV_1", (min = -30.0, max = 30.0))
        (ThermalStandard, "115_STEAM_3", (min = -50.0, max = 100.0))
        (ThermalStandard, "207_CT_1", (min = -70.0, max = 70.0))
        (RenewableDispatch, "215_PV_1", (min = -40.0, max = 40.0))
        (ThermalStandard, "307_CT_1", (min = -70.0, max = 70.0))
        (ThermalStandard, "315_CT_8", (min = 0.0, max = 80.0))
    ]
        set_reactive_power_limits!(
            get_component(component_type, sys, component_name),
            (min = new_limits.min * u"SU", max = new_limits.max * u"SU"),
        )
    end
    return sys
end

"Take RTS_GMLC_DA_sys and make some changes to it that are fully captured in the PowerFlowData(ACPowerFlow(), ...)"
function modify_rts_system!(sys::System)
    # For REF bus, voltage and angle are fixed; update active and reactive
    ref_bus = get_bus(sys, 113)  # "Arne"
    @assert get_bustype(ref_bus) == ACBusTypes.REF
    # NOTE: we are not testing the correctness of _power_redistribution_ref here, it is used on both sides of the test
    bus_injectors = PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys)
    PF._power_redistribution_ref(
        sys,
        2.4375,
        0.1875,
        ref_bus,
        PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        bus_injectors,
    )

    # For PV bus, active and voltage are fixed; update reactive
    pv_bus = get_bus(sys, 202)  # "Bacon"
    @assert get_bustype(pv_bus) == ACBusTypes.PV
    PF._reactive_power_redistribution_pv(
        sys,
        0.37267,
        pv_bus,
        PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        bus_injectors,
    )
end

"""Active power input of a device in system base: the load value for loads, else the start
value (the setpoint, or 0.0 when it is null)."""
_input_active_power(load::PSY.ElectricLoad) = PSY.get_active_power(load, u"SU")
_input_active_power(d::PSY.StaticInjection) = PF._active_start(d)

"""Reactive power input of a device in system base: the load value for loads, else the start
value (the setpoint, or 0.0 when it is null)."""
_input_reactive_power(load::PSY.ElectricLoad) = PSY.get_reactive_power(load, u"SU")
_input_reactive_power(d::PSY.StaticInjection) = PF._reactive_start(d)

"Make the same changes to the PowerFlowData that modify_rts_system! makes to the System"
function modify_rts_power_flow!(data::PowerFlowData)
    bus_lookup = PF.get_bus_lookup(data)
    # For REF bus, voltage and angle are fixed; update active and reactive
    data.bus_active_power_injections[bus_lookup[113]] = 2.4375
    data.bus_reactive_power_injections[bus_lookup[113]] = 0.1875

    # For PV bus, active and voltage are fixed; update reactive
    data.bus_reactive_power_injections[bus_lookup[202]] = 0.37267
end

function _system_generation_power(
    sys::System,
    bus_numbers::Vector{Int},
)
    bus_power = zeros(Float64, length(bus_numbers))
    generators = collect(get_components(Union{Generator, Source}, sys))
    gen_power = zeros(Float64, length(generators))
    bus_power .= [
        isempty(g) ? 0 : sum([get_active_power_setpoint(gg, u"NU") for gg in g]) for
        g in [
            get_components(
                x -> get_number(get_bus(x)) == i,
                Union{Generator, Source},
                sys,
            )
            for i in bus_numbers
        ]
    ]
    gen_power .= get_active_power_setpoint.(generators, (u"NU",))
    return bus_power, gen_power
end

function _check_distributed_slack_consistency(
    subnetworks::Dict{Int, Vector{Int}},
    result_bus_power::Vector{Float64},
    slack_participation_factors::Vector{Float64},
    original_bus_power::Vector{Float64},
)
    for (_, subnetwork_buses) in subnetworks
        subnetwork_factors = slack_participation_factors[subnetwork_buses]
        slack_provided =
            result_bus_power[subnetwork_buses] .- original_bus_power[subnetwork_buses]
        nnz = subnetwork_factors .!= 0.0

        @test all(isapprox.(slack_provided[.!nnz], 0.0, atol = 1e-6, rtol = 0))
        @test !any(isapprox.(slack_provided[nnz], 0.0, atol = 1e-6, rtol = 0))
        @test isapprox(
            slack_provided[nnz] ./ sum(slack_provided),
            subnetwork_factors[nnz] ./ sum(subnetwork_factors);
            atol = 1e-6,
            rtol = 0,
        )
    end
    return
end

function _check_ds_pf(
    pf::ACPowerFlow,
    sys::System,
    bus_slack_participation_factors::Vector{Float64},
    bus_numbers::Vector{Int},
    original_bus_power::Vector{Float64},
    original_gen_power::Vector{Float64},
    data_original_bus_power::Vector{Float64},
)
    res = solve_power_flow(pf, sys)

    data = PowerFlowData(pf, sys)
    subnetworks = PowerFlows._find_subnetworks_for_reference_buses(
        data.power_network_matrix.data,
        data.bus_type[:, 1],
    )

    _check_distributed_slack_consistency(
        subnetworks,
        res["bus_results"][:, :P_gen],
        bus_slack_participation_factors,
        original_bus_power,
    )

    @test data.bus_slack_participation_factors[:, 1] == bus_slack_participation_factors
    solve_power_flow!(data)
    # now check the slack power distribution logic
    _check_distributed_slack_consistency(
        subnetworks,
        data.bus_active_power_injections[:, 1],
        bus_slack_participation_factors,
        data_original_bus_power,
    )
    return
end

"""These functions are used to create simple components for the tests to have more compact code"""

"""
    _check_name(sys::System, name::String, component_type::DataType)
    Check if the name is unique in the system. If not, append a number to the name.
"""
function _check_name(sys::System, name::String, component_type::DataType)
    # Check if the name is unique
    check = true
    i = 1
    while check
        if has_component(sys, component_type, name)
            i += 1
            name = name * "_$i"
        else
            check = false
        end
    end
    return name
end

"""A copy of the c_sys14 test system, which a test may change."""
_c_sys14() =
    deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))

# The published IEEE 14-bus solution: bus number => (|V| in pu, angle in degrees).
const IEEE14_PUBLISHED_VOLTAGES = Dict(
    1 => (1.060, 0.0),
    2 => (1.045, -4.98),
    3 => (1.010, -12.72),
    4 => (1.019, -10.33),
    5 => (1.020, -8.78),
    6 => (1.070, -14.22),
    7 => (1.062, -13.37),
    8 => (1.090, -13.36),
    9 => (1.056, -14.94),
    10 => (1.051, -15.10),
    11 => (1.057, -14.79),
    12 => (1.055, -15.07),
    13 => (1.050, -15.16),
    14 => (1.036, -16.04),
)

"""
Start `data`, built from c_sys14, at the published IEEE 14-bus solution in every time step:
every bus angle and the magnitude of every PQ bus. The PV and REF magnitudes are the voltage
setpoints of the build, which equal the published ones.
"""
function _start_at_published_ieee14!(data::PowerFlowData)
    lookup = PF.get_bus_lookup(data)
    bus_type = PF.get_bus_type(data)
    for (bus, (magnitude, angle)) in IEEE14_PUBLISHED_VOLTAGES
        row = lookup[bus]
        PF.get_bus_angles(data)[row, :] .= deg2rad(angle)
        if bus_type[row, 1] == ACBusTypes.PQ
            PF.get_bus_magnitude(data)[row, :] .= magnitude
        end
    end
    return data
end

"""The row of `data` that holds bus number `bus_number`, or the bus named `bus_name` in `sys`."""
_row(data::PowerFlowData, bus_number::Int) = PF.get_bus_lookup(data)[bus_number]
_row(data::PowerFlowData, sys::System, bus_name::String) =
    _row(data, get_number(get_component(ACBus, sys, bus_name)))

"""An `ACBus` that no system holds, for a regulated bus that the network does not contain."""
function _make_detached_bus(number::Int)
    return ACBus(; input_basis = u"CU",
        number = number,
        name = "detached_bus_$number",
        available = true,
        bustype = ACBusTypes.PQ,
        voltage_setpoint = 1.0,
        voltage_limits = (min = 0.0, max = 2.0),
        base_voltage = 230.0,
    )
end

"""
    _add_simple_bus!(sys::System, number::Int, bus_type::ACBusTypes.Value, base_voltage::Number, voltage_magnitude::Float64=1.0)
    Simplified function to create and add a bus to the system with the given parameters.
"""
function _add_simple_bus!(
    sys::System,
    number::Int,
    bus_type::ACBusTypes.Value,
    base_voltage::Number,
    voltage_magnitude::Float64 = 1.0,
)
    bus = ACBus(; input_basis = u"CU",
        number = number,
        name = _check_name(sys, "bus_$number", ACBus),
        available = true,
        bustype = bus_type,
        voltage_setpoint = voltage_magnitude,
        voltage_limits = (min = 0.0, max = 2.0),
        base_voltage = Float64(base_voltage),
    )
    add_component!(sys, bus)
    return bus
end

"""
    _add_simple_load!(sys::System, bus::ACBus, active_power::Number, reactive_power::Number)
    Simplified function to create and add a load to the system with the given parameters.
"""
function _add_simple_load!(
    sys::System,
    bus::ACBus,
    active_power::Number,
    reactive_power::Number,
)
    load = PowerLoad(;
        name = _check_name(sys, "load_$(get_number(bus))", PowerLoad),
        available = true,
        bus = bus,
        active_power = Float64(active_power), # Per-unitized by device base_power
        reactive_power = Float64(reactive_power), # Per-unitized by device base_power
        base_power = 1.0, # MVA
        max_active_power = 100.0, # 10 MW per-unitized by device base_power
        max_reactive_power = 100.0, input_basis = u"CU",
    )

    add_component!(sys, load)
    return load
end

"""
    _add_simple_source!(sys::System, bus::ACBus, active_power::Number=0.0, reactive_power::Number=0.0)
    Simplified function to create and add a source to the system with the given parameters.
"""
function _add_simple_source!(
    sys::System,
    bus::ACBus,
    active_power::Number = 0.0,
    reactive_power::Number = 0.0,
)
    source = Source(;
        name = _check_name(sys, "source_$(get_number(bus))", Source),
        available = true,
        bus = bus,
        active_power_setpoint = Float64(active_power),
        reactive_power_setpoint = Float64(reactive_power),
        R_th = 1e-5,
        X_th = 1e-5, input_basis = u"CU",
    )
    add_component!(sys, source)
    return source
end

"""
    _add_simple_thermal_standard!(sys::System, bus::ACBus, active_power, reactive_power; name, p_max = 1.0, reactive_power_limits = (min = -1.0, max = 1.0))
    Simplified function to create and add a thermal standard generator to the system with the given parameters.
    A setpoint of `nothing` is a null setpoint.
"""
function _add_simple_thermal_standard!(
    sys::System,
    bus::ACBus,
    active_power::Union{Nothing, Float64},
    reactive_power::Union{Nothing, Float64};
    name::String = _check_name(sys, "thermal_standard_$(get_number(bus))", ThermalStandard),
    p_max::Float64 = 1.0,
    reactive_power_limits = (min = -1.0, max = 1.0),
)
    gen = ThermalStandard(;
        name = name,
        available = true,
        status = OperationalStates.ONLINE,
        bus = bus,
        active_power_setpoint = active_power,
        reactive_power_setpoint = reactive_power,
        rating = 1.0,
        active_power_limits = (min = 0.0, max = p_max),
        reactive_power_limits = reactive_power_limits,
        ramp_limits = nothing,
        operation_cost = ThermalGenerationCost(nothing),
        base_power = 100.0,
        time_limits = nothing,
        prime_mover_type = PrimeMovers.OT,
        fuel = ThermalFuels.OTHER,
        services = Device[],
        dynamic_injector = nothing,
        ext = Dict{String, Any}(), input_basis = u"CU",
    )
    add_component!(sys, gen)
    return gen
end

"""
    _add_simple_condenser!(sys::System, bus::ACBus, reactive_power::Float64; reactive_power_limits = (min = -0.5, max = 0.5))
    Simplified function to create and add a synchronous condenser to the system with the given parameters.
"""
function _add_simple_condenser!(
    sys::System,
    bus::ACBus,
    reactive_power::Float64;
    reactive_power_limits = (min = -0.5, max = 0.5),
)
    condenser = SynchronousCondenser(;
        name = _check_name(sys, "condenser_$(get_number(bus))", SynchronousCondenser),
        available = true,
        bus = bus,
        reactive_power_setpoint = reactive_power,
        rating = 1.0,
        reactive_power_limits = reactive_power_limits,
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, condenser)
    return condenser
end

"""
    _add_simple_renewable_non_dispatch!(sys::System, bus::ACBus, active_power, reactive_power)
    Simplified function to create and add a RenewableNonDispatch to the system with the given parameters.
    A setpoint of `nothing` is a null setpoint.
"""
function _add_simple_renewable_non_dispatch!(
    sys::System,
    bus::ACBus,
    active_power::Union{Nothing, Float64},
    reactive_power::Union{Nothing, Float64},
)
    renewable = RenewableNonDispatch(;
        name = _check_name(sys, "re_$(get_number(bus))", RenewableNonDispatch),
        available = true,
        bus = bus,
        active_power_setpoint = active_power,
        reactive_power_setpoint = reactive_power,
        rating = 1.0,
        prime_mover_type = PrimeMovers.WT,
        power_factor_setpoint = 1.0,
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, renewable)
    return renewable
end

"""Fix the reactive power of `gen` at `q`: both reactive power limits and the setpoint."""
function _fix_reactive_power!(gen::StaticInjection, q::Float64)
    set_reactive_power_limits!(gen, (min = q * u"SU", max = q * u"SU"))
    set_reactive_power_setpoint!(gen, q * u"SU")
    return gen
end

"""The message of the `ArgumentError` that `f` throws, or "" when it throws none."""
function _argument_error_message(f::Function)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return sprint(showerror, e)
    end
    return ""
end

"""The active power that row `row` of `data` generates at time step `t` for its solved
voltages: its injection into the network by the Ybus, plus its withdrawals."""
function _generation_from_voltages(data::PowerFlowData, row::Int, t::Int)
    V = PF.get_bus_magnitude(data)[:, t] .* cis.(PF.get_bus_angles(data)[:, t])
    Y = ComplexF64.(PNM.get_data(PF.get_power_network_matrix(data)))
    return real(V[row] * conj((Y * V)[row])) +
           PF.get_bus_active_power_total_withdrawals(data, row, t)
end

"""The degree-two network reduction that keeps the buses of reactive power injectors."""
_degree_two() = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
    reduce_reactive_power_injectors = false,
)]

"""Power flow data of `pf` on `sys` whose second time step has 10% more withdrawal."""
function _two_step_data(pf, sys::System)
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    PF.get_bus_reactive_power_withdrawals(data)[:, 2] .*= 1.1
    return data
end

"""`_two_step_data`, solved."""
function _solved_two_step_data(pf, sys::System)
    data = _two_step_data(pf, sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    return data
end

"""Power flow data of `pf` on `sys` whose last time step has ten times the withdrawal, so that
its AC solve fails and logs the failure."""
function _divergent_step_data(pf, sys::System)
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data)[:, end] .*= 10.0
    PF.get_bus_reactive_power_withdrawals(data)[:, end] .*= 10.0
    @test_logs(
        (:error, r"did not converge in"),
        match_mode = :any,
        min_level = Logging.Error,
        solve_power_flow!(data)
    )
    return data
end

"""
    _add_simple_line!(sys::System, bus1::ACBus, bus2::ACBus, r::Float64=1e-3, x::Float64=1e-3, b::Float64=0.0)
    Simplified function to create and add a line to the system with the given parameters.
"""
function _add_simple_line!(
    sys::System,
    bus1::ACBus,
    bus2::ACBus,
    r::Float64 = 1e-3,
    x::Float64 = 1e-3,
    b::Float64 = 0.0,
)
    line = Line(;
        name = _check_name(sys, "line_$(get_number(bus1))_$(get_number(bus2))", Line),
        available = true,
        arc = Arc(; from = bus1, to = bus2),
        r = r,
        x = x,
        b = (from = b / 2, to = b / 2),
        rating = 1.0,
        angle_limits = (min = -pi / 2, max = pi / 2), input_basis = u"CU",
    )
    add_component!(sys, line)
    return line
end

"""
    _add_simple_transformer_3w!(sys, bus_p, bus_s, bus_t, star_number; kwargs...)
    Creates a ThreeWindingTransformer with its own star ACBus (auto-added, plus 3 star
    Arcs). star_number must be unused; terminal buses must already exist.
    available_tertiary=false by default (2-winding-equivalent).
"""
function _add_simple_transformer_3w!(
    sys::System,
    bus_p::ACBus,
    bus_s::ACBus,
    bus_t::ACBus,
    star_number::Int;
    r_primary::Float64 = 0.01,
    x_primary::Float64 = 0.08,
    r_secondary::Float64 = 0.01,
    x_secondary::Float64 = 0.06,
    r_tertiary::Float64 = 0.01,
    x_tertiary::Float64 = 0.05,
    available_tertiary::Bool = false,
)
    star_bus = _add_simple_bus!(sys, star_number, ACBusTypes.PQ, get_base_voltage(bus_p))
    function _star_circuit(bus::ACBus, r::Float64, x::Float64, avail::Bool)
        return TransformerCircuit(;
            available = avail,
            arc = Arc(; from = bus, to = star_bus),
            r = r,
            x = x,
            rating = 1.0,
            base_power = 100.0, input_basis = u"CU",
        )
    end
    xfmr = ThreeWindingTransformer(;
        name = _check_name(
            sys,
            "xfmr3w_$(get_number(bus_p))_$(get_number(bus_s))_$(get_number(bus_t))",
            ThreeWindingTransformer),
        primary_circuit = _star_circuit(bus_p, r_primary, x_primary, true),
        secondary_circuit = _star_circuit(bus_s, r_secondary, x_secondary, true),
        tertiary_circuit = _star_circuit(bus_t, r_tertiary, x_tertiary, available_tertiary),
        star_bus = star_bus, input_basis = u"CU",
    )
    add_component!(sys, xfmr)
    return xfmr
end

"""
    Simplified function to create and add a standard load to the system with the given parameters.
"""
function _add_simple_zip_load!(
    sys::System,
    bus::ACBus;
    constant_power_active_power::Float64 = 0.0,
    constant_power_reactive_power::Float64 = 0.0,
    constant_current_active_power::Float64 = 0.0,
    constant_current_reactive_power::Float64 = 0.0,
    constant_impedance_active_power::Float64 = 0.0,
    constant_impedance_reactive_power::Float64 = 0.0,
)
    zip_load = StandardLoad(;
        name = _check_name(sys, "zip_load_$(get_number(bus))", StandardLoad),
        available = true,
        bus = bus,
        base_power = 10.0,
        constant_active_power = constant_power_active_power,
        constant_reactive_power = constant_power_reactive_power,
        current_active_power = constant_current_active_power,
        current_reactive_power = constant_current_reactive_power,
        impedance_active_power = constant_impedance_active_power,
        impedance_reactive_power = constant_impedance_reactive_power,
        max_constant_active_power = 0.0,
        max_constant_reactive_power = 0.0,
        max_impedance_active_power = 0.0,
        max_impedance_reactive_power = 0.0,
        max_current_active_power = 0.0,
        max_current_reactive_power = 0.0, input_basis = u"CU",
    )
    add_component!(sys, zip_load)
    return zip_load
end

function _add_simple_vsc!(
    sys,
    bus1::ACBus,
    bus2::ACBus;
    active_power_flow::Float64 = 0.5,
    loss_coefficient::Float64 = 0.01,
)
    vsc = TwoTerminalVSCLine(;
        name = _check_name(
            sys,
            "VSC_$(get_number(bus1))_$(get_number(bus2))",
            TwoTerminalVSCLine,
        ),
        available = true,
        arc = Arc(bus1, bus2),
        rating = 1.0,
        g = 0.0,
        reactive_power_setpoint_from = 0.0,
        dc_control_from = PSY.VSCDCControlModes.DC_POWER,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_power_setpoint_from = -active_power_flow,
        power_factor_setpoint_from = 1.0,
        converter_loss_from = LossCurve(LinearCurve(loss_coefficient), NaturalUnit()),
        max_dc_current_from = 1.0,
        rating_from = 1.0,
        reactive_power_limits_from = (min = -1.0, max = 1.0),
        power_factor_weighting_fraction_from = 0.0,
        voltage_limits_from = (min = 0.9, max = 1.1),
        reactive_power_setpoint_to = 0.0,
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_power_setpoint_to = 0.0,
        power_factor_setpoint_to = 1.0,
        converter_loss_to = LossCurve(LinearCurve(loss_coefficient), NaturalUnit()),
        max_dc_current_to = 1.0,
        rating_to = 1.0,
        reactive_power_limits_to = (min = -1.0, max = 1.0),
        power_factor_weighting_fraction_to = 0.0,
        voltage_limits_to = (min = 0.9, max = 1.1), input_basis = u"CU",
    )
    add_component!(sys, vsc)
    return vsc
end

function _add_simple_lcc!(
    sys,
    bus1::ACBus,
    bus2::ACBus,
    r::Float64,
    xr::Float64,
    xi::Float64,
)
    # `r`, `xr`, and `xi` are per unit; PowerSystems stores the LCC impedances in ohms.
    base_mva = get_base_power(sys, u"NU")
    lcc = TwoTerminalLCCLine(;
        name = "LCC",
        available = true,
        arc = Arc(bus1, bus2),
        r = r * 800.0^2 / base_mva,
        control_mode = PSY.LCCControlMode.POWER,
        power_transfer_setpoint = 0.5,  # 50 MW
        scheduled_dc_voltage = 800.0,
        rectifier_bridges = 1,
        rectifier_delay_angle_limits = (min = 0.0, max = π / 2),
        rectifier_rc = 0.0,
        rectifier_xc = xr * 230.0^2 / base_mva,
        rectifier_base_voltage = 230.0,
        inverter_bridges = 1,
        # Keep operation conditions off the clamp.
        inverter_extinction_angle_limits = (min = deg2rad(17), max = π / 2),
        inverter_rc = 0.0,
        inverter_xc = xi * 230.0^2 / base_mva,
        inverter_base_voltage = 230.0,
        switch_mode_voltage = 0.0,
        compounding_resistance = 0.0,
        min_compounding_voltage = 0.0,
        rectifier_transformer_ratio = 1.0,
        rectifier_tap_setting = 1.0,
        rectifier_tap_limits = (min = 0.5, max = 1.5),
        rectifier_tap_step = 0.05,
        rectifier_capacitor_reactance = 0.0,
        inverter_transformer_ratio = 1.0,
        inverter_tap_setting = 1.0,
        inverter_tap_limits = (min = 0.5, max = 1.5),
        inverter_tap_step = 0.05,
        inverter_capacitor_reactance = 0.0,
        rating = 1.0,
        reactive_power_limits_from = (min = 0.0, max = 0.0),
        reactive_power_limits_to = (min = 0.0, max = 0.0), input_basis = u"CU",
    )
    add_component!(sys, lcc)
    return lcc
end

function prepare_ts_data!(data::PowerFlowData, time_steps::Int64 = 24)
    injections = CSV.read(
        joinpath(TEST_DATA_DIR, "c_sys14_injections.csv"),
        DataFrame;
        header = 0,
    )
    withdrawals = CSV.read(
        joinpath(TEST_DATA_DIR, "c_sys14_withdrawals.csv"),
        DataFrame;
        header = 0,
    )
    # allocate data from csv
    injs = Matrix(injections)
    withs = Matrix(withdrawals)

    data.bus_active_power_injections .= deepcopy(injs[:, 1:time_steps])
    data.bus_active_power_withdrawals .= deepcopy(withs[:, 1:time_steps])
    # The CSVs carry ACTIVE power only. The scenario every consumer of this helper was
    # calibrated against has reactive power at the system snapshot for t=1 and ZERO for t>=2
    # (historically an artifact of column-1-only seeding; `initialize_power_flow_data!` now
    # seeds every column from the snapshot, so the zeros must be explicit). FDDecoupled's
    # Q-limit outer loop does not converge on all 24 steps with snapshot Q load everywhere.
    if time_steps > 1
        data.bus_reactive_power_injections[:, 2:end] .= 0.0
        data.bus_reactive_power_withdrawals[:, 2:end] .= 0.0
    end
    return
end

"""Build a minimal 3-bus system with one `TwoWindingTransformer` (VOLTAGE control) and one
`SwitchedAdmittance` for testing `build_controlled_device_set`."""
function _make_tap_shunt_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    _add_simple_load!(sys, b3, 0.1, 0.05)
    # Line between buses 1 and 3 so the network is connected.
    _add_simple_line!(sys, b1, b3, 1e-2, 1e-2, 0.0)
    tap_arc = Arc(; from = b1, to = b2)
    tx = TwoWindingTransformer(;
        name = "tap_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = tap_arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            regulated_bus = b2,
            tap_ratio_limits = (min = 0.9, max = 1.1),
            controlled_voltage_limits = (min = 1.0, max = 1.0), input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    sa = SwitchedAdmittance(;
        name = "shunt_3",
        available = true,
        bus = b3,
        number_engaged = [0],
        number_of_steps = [4],
        Y_increase = [0.0 + 0.05im],
        voltage_limits = (min = 0.9, max = 1.1),
        control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
    )
    add_component!(sys, sa)
    return sys
end

"""Build a 3-bus system with one `TwoWindingTransformer` (VOLTAGE control) and one
`SwitchedAdmittance`, designed so the AC base case converges cleanly.

Bus 2 carries a significant load (0.5 pu on 100 MVA base) through a low-impedance
transformer from the REF bus, so that the tap is the sole voltage-support mechanism
for that bus.  Bus 3 is separately connected to the REF bus via a line and hosts the
shunt.  Buses 2 and 3 are decoupled (both see the REF bus but not each other), so
shunt adjustments do not perturb the tap-controlled bus and vice-versa.

The tap has full authority over bus 2 (dV/dp ≈ -1.04) and V₂ = vset = 1.0 is
reachable at tap ≈ 0.973, well inside [0.9, 1.1], so the damped steepness ramp
runs to completion and the continuation regulates the controlled bus into the
vset deadband before snapping.  Integration tests on this fixture assert both
convergence AND tight voltage proximity (within one discrete tap spacing)."""
function _make_solvable_tap_shunt_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    # Significant load so the base case converges with a non-trivial solution.
    load2 = PowerLoad(;
        name = "load_2",
        available = true,
        bus = b2,
        active_power = 0.5,
        reactive_power = 0.25,
        base_power = 100.0,
        max_active_power = 100.0,
        max_reactive_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, load2)
    load3 = PowerLoad(;
        name = "load_3",
        available = true,
        bus = b3,
        active_power = 0.05,
        reactive_power = 0.025,
        base_power = 100.0,
        max_active_power = 100.0,
        max_reactive_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, load3)
    # Bus 3 connected to REF bus; decoupled from bus 2.
    _add_simple_line!(sys, b1, b3, 1e-2, 1e-2, 0.0)
    tap_arc = Arc(; from = b1, to = b2)
    tx = TwoWindingTransformer(;
        name = "tap_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = tap_arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            regulated_bus = b2,
            tap_ratio_limits = (min = 0.9, max = 1.1),
            controlled_voltage_limits = (min = 1.0, max = 1.0), input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    sa = SwitchedAdmittance(;
        name = "shunt_3",
        available = true,
        bus = b3,
        number_engaged = [0],
        number_of_steps = [4],
        Y_increase = [0.0 + 0.05im],
        voltage_limits = (min = 0.9, max = 1.1),
        control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
    )
    add_component!(sys, sa)
    return sys
end

"""Build a 3-bus system with one `TwoWindingTransformer` whose circuit regulates the reactive
power flow at its from bus (`REACTIVE_POWER_FLOW`) by moving its tap ratio.

REF(1) ─tap─ PQ(2); REF(1) ─line─ PQ(3); PQ(3) ─line─ PQ(2). The loop lets the tap drive a
circulating reactive flow, so the from-bus flow responds to the ratio. At the default
`tap = 1.02` the from-bus flow is outside the target band `q_band` (p.u. on the circuit base,
100 MVA), and the band is reachable inside `tap_ratio_limits = (0.9, 1.1)`."""
function _make_flow_tap_system(;
    q_band = (min = 0.29, max = 0.31),
    tap = 1.02,
    circuit_base_power = 100.0,
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_mp_load!(sys, b2, 0.5, 0.25)
    _add_mp_load!(sys, b3, 0.05, 0.025)
    _add_simple_line!(sys, b1, b3, 1e-2, 1e-2, 0.0)
    _add_simple_line!(sys, b3, b2, 1e-2, 5e-2, 0.0)
    tx = TwoWindingTransformer(;
        name = "flow_tap_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = Arc(; from = b1, to = b2),
            r = 0.01,
            x = 0.10,
            tap = tap,
            rating = 1.0,
            base_power = circuit_base_power,
            control_objective = PSY.TransformerControlObjective.REACTIVE_POWER_FLOW,
            tap_ratio_limits = (min = 0.9, max = 1.1),
            controlled_reactive_power_flow_limits = q_band,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

"""Build a 3-bus loop with one `TwoWindingTransformer` whose circuit regulates the active power
flow at its from bus (`ACTIVE_POWER_FLOW`) by moving its phase-shift angle.

REF(1) ─xfmr─ PQ(2); REF(1) ─line─ PQ(3); PQ(3) ─line─ PQ(2). The loop splits the bus-2 load
between the transformer and the path through bus 3, so the angle sets the transformer flow.
The ratio `tap` stays fixed. At α = 0 the from-bus flow is outside the target band `p_band`
(p.u. on the circuit base, 100 MVA), and the band is reachable inside
`phase_angle_limits = ±30°`."""
function _make_phase_shifter_system(;
    p_band = (min = 0.95, max = 1.05),
    alpha = 0.0,
    tap = 1.05,
    circuit_base_power = 100.0,
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_mp_load!(sys, b2, 0.6, 0.1)
    _add_mp_load!(sys, b3, 0.2, 0.05)
    _add_simple_line!(sys, b1, b3, 1e-2, 5e-2, 0.0)
    _add_simple_line!(sys, b3, b2, 1e-2, 5e-2, 0.0)
    tx = TwoWindingTransformer(;
        name = "phase_shifter_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = Arc(; from = b1, to = b2),
            r = 0.01,
            x = 0.10,
            tap = tap,
            alpha = alpha,
            rating = 1.0,
            base_power = circuit_base_power,
            control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
            phase_angle_limits = (min = -pi / 6, max = pi / 6),
            controlled_active_power_flow_limits = p_band,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

"""Build a 2-bus system with a weak PQ bus regulated by a `FACTSControlDevice` (SVC/STATCOM).

REF(1) ─line(x=0.10)─ PQ(2); bus 2 carries a reactive load that pulls its voltage below
1.0 p.u. The SVC at bus 2 (`voltage_setpoint=1.0`) injects reactive power to hold the bus.
`max_shunt_current` (MVA at unity voltage) sets the reactive capability; a small value forces
the SVC to saturate at its susceptance limit before reaching the setpoint."""
function _make_svc_system(;
    max_shunt_current::Float64 = 100.0,
    control_mode = PSY.FACTSOperationModes.NML,
    reactive_load::Float64 = 0.4,
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    load2 = PowerLoad(;
        name = "load_2",
        available = true,
        bus = b2,
        active_power = 0.2,
        reactive_power = reactive_load,
        base_power = 100.0,
        max_active_power = 100.0,
        max_reactive_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, load2)
    PSY.set_voltage_setpoint!(b2, 1.0)
    svc = FACTSControlDevice(;
        name = "svc_2",
        available = true,
        bus = b2,
        control_mode = control_mode,
        input_basis = u"CU",
    )
    # `max_shunt_current` is stored in device base; the constructor kwarg takes a raw CU
    # value, so set it through the units-aware setter to honor the caller's MVA input.
    set_max_shunt_current!(svc, max_shunt_current * u"MVA")
    add_component!(sys, svc)
    return sys
end

"""Build a 3-bus system with a STATCOM at bus 2 that regulates the remote bus 3 (FCREG), so the
terminal voltage differs from the regulated voltage. `max_shunt_current` is the MVA rating at
unity voltage."""
function _make_remote_statcom_system(; max_shunt_current::Float64 = 25.0)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.15, 0.0)
    _add_mp_load!(sys, b3, 0.40, 0.35)
    PSY.set_voltage_setpoint!(b3, 1.02)
    statcom = FACTSControlDevice(;
        name = "statcom_2_reg_3",
        available = true,
        bus = b2,
        remote_regulated_bus = b3,
        control_mode = PSY.FACTSOperationModes.NML,
        shunt_control_type = PSY.FACTSShuntControlType.STATCOM,
        input_basis = u"CU",
    )
    set_max_shunt_current!(statcom, max_shunt_current * u"MVA")
    set_max_reactive_power!(statcom, 9999.0 * u"MVA")
    add_component!(sys, statcom)
    return sys
end

"""Add a `base_power = 100.0` `PowerLoad` (named `load_<busno>`) to the multiperiod fixtures."""
function _add_mp_load!(
    sys::System,
    bus::ACBus,
    active_power::Float64,
    reactive_power::Float64,
)
    load = PowerLoad(;
        name = "load_$(get_number(bus))",
        available = true,
        bus = bus,
        active_power = active_power,
        reactive_power = reactive_power,
        base_power = 100.0,
        max_active_power = 100.0,
        max_reactive_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, load)
    return load
end

"""Add a CONTINUOUS_VOLTAGE `SwitchedAdmittance` (named `shunt_<busno>`) regulating `bus`. The
narrow `admittance_limits` band (±5e-4 around 1.0) settles the continuous continuation tight to
the setpoint. `Y` is the FIXED susceptance, folded in as an always-fully-engaged block (nonzero
= a constant-Z baseline, "b0"); the second block is the CONTINUOUS_VOLTAGE-adjustable one."""
function _add_cv_shunt!(sys::System, bus::ACBus; Y = 0.0 + 0.0im)
    sa = SwitchedAdmittance(;
        name = "shunt_$(get_number(bus))",
        available = true,
        bus = bus,
        number_engaged = [1, 0],
        number_of_steps = [1, 12],
        Y_increase = [Y, 0.0 + 0.1im],
        voltage_limits = (min = 0.9995, max = 1.0005),
        control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
    )
    add_component!(sys, sa)
    return sa
end

"""Build a 2-bus system (REF—PQ) with one CONTINUOUS_VOLTAGE `SwitchedAdmittance` regulating the
PQ bus, for multiperiod discrete-control tests. The base-case load pulls bus 2 below the setpoint;
`_set_multiperiod_shunt_loads!` scales it per step so the required susceptance differs at each step.
`shunt_Y` sets the shunt's FIXED susceptance (nonzero = a constant-Z "b0" baseline)."""
function _make_multiperiod_shunt_system(; shunt_Y = 0.0 + 0.0im)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    _add_mp_load!(sys, b2, 0.2, 0.3)
    _add_cv_shunt!(sys, b2; Y = shunt_Y)
    return sys
end

"""Overwrite `data`'s per-time-step withdrawals for the 2-bus multiperiod fixtures.
`initialize_power_flow_data!` only populates column 1 from the system, so columns
`2:n` start at zero; this replicates the active-power withdrawal unchanged across
steps and scales the reactive withdrawal by `q_scale(t)` per step, so the controlled
device must settle at a DIFFERENT setting at each time step."""
function _set_multiperiod_loads!(data, n::Int, q_scale)
    base_p = copy(data.bus_active_power_withdrawals[:, 1])
    base_q = copy(data.bus_reactive_power_withdrawals[:, 1])
    for t in 1:n
        data.bus_active_power_withdrawals[:, t] .= base_p
        data.bus_reactive_power_withdrawals[:, t] .= base_q .* q_scale(t)
    end
    return
end

_shunt_step_q_scale(t::Int) = 0.8 + 0.2 * t
_facts_step_q_scale(t::Int) = 0.6 + 0.3 * t
_tap_step_q_scale(t::Int) = 0.8 + 0.2 * t

function _set_multiperiod_shunt_loads!(data, n::Int)
    return _set_multiperiod_loads!(data, n, _shunt_step_q_scale)
end

"""Network index of the regulated bus (PSY bus number 2) in the 2-bus
`_make_multiperiod_*_system` fixtures."""
function _regulated_bus_index(data)
    return PF.get_bus_lookup(data)[2]
end

"""`_make_multiperiod_shunt_system` with a nonzero FIXED shunt susceptance (`Y = 0.0 + 0.2im`), a
constant-Z "b0" baseline `_get_withdrawals!` folds into `bus_reactive_power_constant_impedance_withdrawals`.
Regression fixture for the bug where `initialize_power_flow_data!` seeded that baseline only into
column 1, so `ts≥2` silently lost it."""
function _make_multiperiod_shunt_system_with_baseline()
    return _make_multiperiod_shunt_system(; shunt_Y = 0.0 + 0.2im)
end

"""Replicate column 1's injections and withdrawals into every time-step column, producing an
IDENTICAL operating-point snapshot at each step. `initialize_power_flow_data!` seeds these (and the
reactive-power bounds) only into column 1; this fills the load/generation columns but deliberately
LEAVES the bounds untouched, so a multiperiod solve exercises the per-step bounds seeding."""
function _replicate_col1_to_all_steps!(data, n::Int)
    for t in 2:n
        data.bus_active_power_injections[:, t] .= data.bus_active_power_injections[:, 1]
        data.bus_reactive_power_injections[:, t] .= data.bus_reactive_power_injections[:, 1]
        data.bus_active_power_withdrawals[:, t] .= data.bus_active_power_withdrawals[:, 1]
        data.bus_reactive_power_withdrawals[:, t] .=
            data.bus_reactive_power_withdrawals[:, 1]
    end
    return
end

"""Independent single-time-step solve of `sys` (built with `pf`) at multiperiod step `t`'s load:
scale column 1's reactive withdrawal by `_shunt_step_q_scale(t)`. The gold-standard per-step parity
oracle — column 1 keeps its correctly-initialized baseline, only the load moves to step `t`."""
function _solve_single_ts_at_step(sys, pf, t::Int)
    data = PowerFlowData(pf, sys)
    data.bus_reactive_power_withdrawals[:, 1] .*= _shunt_step_q_scale(t)
    solve_power_flow!(data)
    return data
end

function _solve_shunt_single_ts_at_step(t::Int)
    return _solve_single_ts_at_step(
        _make_multiperiod_shunt_system_with_baseline(),
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl()),
        t,
    )
end

"""Build a 3-bus system (REF—PV—PQ) combining both control mechanisms: a PV-bus generator
with TIGHT reactive limits (so heavier steps force a PV→PQ Q-limit switch) and a
CONTINUOUS_VOLTAGE `SwitchedAdmittance` regulating the PQ bus. Exercises
`device_control = PF.DiscreteControl()` together with `check_reactive_power_limits = true` in a
multiperiod solve."""
function _make_multiperiod_qlimit_shunt_system(; q_max = -0.003)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.1, 0.0)
    set_reactive_power_limits!(gen, (min = -0.02 * u"SU", max = q_max * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.10, 0.0)
    _add_mp_load!(sys, b3, 0.2, 0.3)
    _add_cv_shunt!(sys, b3)
    return sys
end

"""`_solve_single_ts_at_step` for `_make_multiperiod_qlimit_shunt_system` with BOTH
`device_control` and `check_reactive_power_limits` — the parity oracle for the
combined-mode multiperiod test."""
function _solve_qlimit_shunt_single_ts_at_step(t::Int)
    return _solve_single_ts_at_step(
        _make_multiperiod_qlimit_shunt_system(),
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            device_control = PF.DiscreteControl(), check_reactive_power_limits = true),
        t,
    )
end

"""Build a 2-bus system (REF—PQ) with a `FACTSControlDevice` in explicit SVC mode
(`shunt_control_type = SVC`) regulating the weak PQ bus, for multiperiod
discrete-control tests. `max_shunt_current = 100.0` gives the SVC ample susceptance
headroom so it never saturates identically across time steps; the base-case load
pulls bus 2 below `voltage_setpoint = 1.0` and `_set_multiperiod_facts_loads!` then
scales it per time step so the SVC settles at a DIFFERENT susceptance at each step."""
function _make_multiperiod_facts_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    _add_mp_load!(sys, b2, 0.2, 0.3)
    PSY.set_voltage_setpoint!(b2, 1.0)
    svc = FACTSControlDevice(;
        name = "svc_2",
        available = true,
        bus = b2,
        control_mode = PSY.FACTSOperationModes.NML,
        shunt_control_type = PSY.FACTSShuntControlType.SVC,
        input_basis = u"CU",
    )
    # `max_shunt_current` is stored in device base; the constructor kwarg takes a raw CU
    # value, so set it through the units-aware setter to honor the MVA input.
    set_max_shunt_current!(svc, 100.0 * u"MVA")
    add_component!(sys, svc)
    return sys
end

function _set_multiperiod_facts_loads!(data, n::Int)
    return _set_multiperiod_loads!(data, n, _facts_step_q_scale)
end

"""Build a 2-bus system (REF—PQ) with one voltage-controlling `TwoWindingTransformer` regulating
the PQ bus, for multiperiod discrete-control tests (reset-to-baseline tap design). Mirrors
`_make_solvable_tap_shunt_system`'s impedance (r=0.01, x=0.10) and base load (0.5+j0.25) so
the tap has full authority over bus 2; the explicit control fields (`tap_limits`,
`number_of_tap_positions`, `regulated_bus`, bus `voltage_setpoint`) pin a fine tap grid
(31 positions over [0.85, 1.15]) so `_set_multiperiod_tap_loads!`'s per-step reactive-load
scaling drives the required tap to a DIFFERENT discrete position at each time step."""
function _make_multiperiod_tap_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_mp_load!(sys, b2, 0.5, 0.25)
    tap_arc = Arc(; from = b1, to = b2)
    tx = TwoWindingTransformer(;
        name = "tap_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = tap_arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            tap_ratio_limits = (min = 0.85, max = 1.15),
            number_of_tap_positions = 31,
            regulated_bus = b2,
            controlled_voltage_limits = (min = 1.0, max = 1.0),
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

"""Overwrite `data`'s per-time-step withdrawals for `_make_multiperiod_tap_system`.
Column `t` equals `_set_single_tap_load!(data1, t)` exactly (both scale by
`_tap_step_q_scale`), so each multi-ts step can be checked against an independent
single-time-step solve at the same load (the gold-standard reset-to-baseline parity
check)."""
function _set_multiperiod_tap_loads!(data, n::Int)
    return _set_multiperiod_loads!(data, n, _tap_step_q_scale)
end

"""Set a SINGLE-time-step `data`'s (built with `time_steps=1`) column-1 withdrawal to the
SAME load `_set_multiperiod_tap_loads!` assigns to multi-ts column `t` — the load level an
independent single-time-step solve must reproduce for the gold-standard parity check."""
function _set_single_tap_load!(data, t::Int)
    data.bus_reactive_power_withdrawals[:, 1] .*= _tap_step_q_scale(t)
    return
end

"""Build a 2-bus system with an API-convention `SwitchedAdmittance` (empty `initial_status`,
not the parser's zeroed-status BINIT marker) at a weak PQ bus, tuned so the controlled solve
snaps the shunt to a NONZERO, non-saturated block count (`block_n = [3]` of 4 available steps)
while landing inside the [vswlo, vswhi] deadband — exercising the PRIMARY (realizable) branch
of `PowerFlows.write_device_settings!`, not the never-snapped or unrealizable fallback."""
function _make_shunt_snap_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    load2 = PowerLoad(;
        name = "load_2",
        available = true,
        bus = b2,
        active_power = 0.2,
        reactive_power = 0.28,
        base_power = 100.0,
        max_active_power = 100.0,
        max_reactive_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, load2)
    sa = SwitchedAdmittance(;
        name = "shunt_2",
        available = true,
        bus = b2,
        number_engaged = Int[],
        number_of_steps = [4],
        Y_increase = [0.0 + 0.05im],
        voltage_limits = (min = 0.98, max = 1.02),
        control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
    )
    add_component!(sys, sa)
    return sys
end

"""Build a 3-bus system with one voltage-controlling `TwoWindingTransformer` whose controllability is set
through the FIRST-CLASS PSY fields (`tap_limits`, `number_of_tap_positions`, `regulated_bus`,
bus `voltage_setpoint`) — no `ext` scrape — to exercise the post-#1684 builder path. The tap (b1→b2)
remotely regulates b3."""
function _make_field_controlled_tap_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b2, b3, 1e-2, 1e-2, 0.0)
    tx = TwoWindingTransformer(;
        name = "tap_1_2",
        circuit = TransformerCircuit(;
            available = true,
            arc = Arc(; from = b1, to = b2),
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            tap_ratio_limits = (min = 0.85, max = 1.15),
            number_of_tap_positions = 17,
            regulated_bus = b3,
            regulated_bus_orientation = PSY.TransformerRegulationOrientation.TO,
            controlled_voltage_limits = (min = 1.02, max = 1.02),
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

"""Build the IEEE 14-bus system (`PSB.PSITestSystems, "c_sys14"`) with every `PowerLoad`
scaled by `load_scale`. Used for testing reactive power control logic: switched shunt and
FACTS device adjustment."""
function _make_ieee14_scaled_load_system(load_scale::Float64 = 1.4)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for load in get_components(PowerLoad, sys)
        set_active_power!(load, get_active_power(load, u"SU") * load_scale * u"SU")
        set_reactive_power!(load, get_reactive_power(load, u"SU") * load_scale * u"SU")
    end
    return sys
end

"""Build the issue 562 reproducer: `matpower_case14_sys` plus a 150 Mvar continuous capacitor at
each of the PV buses 2, 3 and 6."""
function _make_issue562_system()
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
    for b in (2, 3, 6)
        add_component!(
            sys,
            SwitchedAdmittance(;
                name = "cap$b",
                available = true,
                bus = get_bus(sys, b),
                number_engaged = [1],
                number_of_steps = [1],
                Y_increase = [1.5im],
                voltage_limits = (min = 0.95, max = 1.10),
                control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
            ),
        )
    end
    return sys
end

"""Add a continuous shunt `FACTSControlDevice` (SVC/STATCOM-style) at `bus_number` targeting
`voltage_setpoint`."""
function _add_facts_shunt!(
    sys,
    bus_number::Int;
    voltage_setpoint::Float64 = 1.0,
    max_shunt_current::Float64 = 100.0,
    name::String = "facts_$bus_number",
)
    b = get_bus(sys, bus_number)
    PSY.set_voltage_setpoint!(b, voltage_setpoint)
    facts = FACTSControlDevice(;
        name = name,
        available = true,
        bus = b,
        control_mode = PSY.FACTSOperationModes.NML,
        input_basis = u"CU",
    )
    # `max_shunt_current` is stored in device base; the constructor kwarg takes a raw CU
    # value, so set it through the units-aware setter to honor the caller's MVA input.
    set_max_shunt_current!(facts, max_shunt_current * u"MVA")
    add_component!(sys, facts)
    return facts
end

"""Add a discrete `SwitchedAdmittance` (PSS/E-style block-switched capacitor bank) at
`bus_number`, built from `n_steps` blocks of `mvar_per_step` MVar each so the total capacity
(`n_steps * mvar_per_step` MVar) doesn't saturate. `voltage_setpoint` becomes the midpoint of
a narrow `admittance_limits` deadband (`± deadband`, in p.u.) — narrow enough that the
discrete continuation drives the bus close to `voltage_setpoint` rather than stopping as soon
as voltage enters a wide PSS/E-style VSWLO/VSWHI band."""
function _add_switched_shunt!(
    sys,
    bus_number::Int;
    voltage_setpoint::Float64 = 1.0,
    n_steps::Int = 60,
    mvar_per_step::Float64 = 1.0,
    deadband::Float64 = 0.001,
    name::String = "shunt_$bus_number",
)
    base_power = get_base_power(sys)
    b = get_bus(sys, bus_number)
    sa = SwitchedAdmittance(;
        name = name,
        available = true,
        bus = b,
        number_engaged = [0],
        number_of_steps = [n_steps],
        Y_increase = [0.0 + (mvar_per_step / base_power) * im],
        voltage_limits = (
            min = voltage_setpoint - deadband,
            max = voltage_setpoint + deadband,
        ),
        control_mode = SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
    )
    add_component!(sys, sa)
    return sa
end

"""The PSS/E 14-bus case with voltage control on winding 2 of its three-winding transformer. The
case file sets `COD = 1` on that winding but names no controlled bus, so the parser disables the
control; here the winding regulates its star bus."""
function _psse14_controlled_tap_system()
    sys = deepcopy(
        PSB.build_system(PSB.PSSEParsingTestSystems, "psse_14_tap_correction_test_system"),
    )
    transformer = only(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    circuit = PSY.get_circuits(transformer)[2]
    PSY.set_regulated_bus!(circuit, PSY.get_star_bus(transformer))
    PSY.set_control_objective!(circuit, PSY.TransformerControlObjective.VOLTAGE)
    return sys
end

"""Build a 4-bus system for the snap failure path. REF(1) feeds a Q-limited PV bus (2) that
feeds a PQ bus with heavy Q load and the culprit shunt (levels `[0, 3]`). REF(1) also feeds a PQ
bus with the innocent shunt (ten 0.05 steps). Snapping the culprit to level 0 makes the solve
diverge. `culprit_first` gives the culprit the lower bus number, so its shunt sorts first."""
function _make_snap_failure_system(; culprit_first::Bool)
    culprit_number = 4
    innocent_number = 3
    if culprit_first
        culprit_number = 3
        innocent_number = 4
    end
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    culprit_bus = _add_simple_bus!(sys, culprit_number, ACBusTypes.PQ, 230, 1.0)
    innocent_bus = _add_simple_bus!(sys, innocent_number, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    set_reactive_power_limits!(gen, (min = -0.5 * u"SU", max = 0.5 * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, culprit_bus, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, culprit_bus, 50.0, 150.0)
    _add_simple_line!(sys, b1, innocent_bus, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, innocent_bus, 50.0, 35.0)
    _add_switched_shunt!(
        sys, culprit_number; n_steps = 1, mvar_per_step = 300.0, deadband = 0.02)
    _add_switched_shunt!(
        sys, innocent_number; n_steps = 10, mvar_per_step = 5.0, deadband = 0.005)
    return sys
end

"""Build a 4-bus system where the transformer's FROM bus is the controlled bus,
exercising the from-side control orientation (the plant-sign probe must measure the
opposite dV/dp sign to the usual to-side wiring).

Topology: REF(1) ─line─ PQ(2) ─tap─ PQ(3); REF(1) ─line─ PQ(4).
Bus 2 is both the FROM bus of the tap and the controlled bus (set via `regulated_bus`).
The tap has real authority over bus 2 voltage through the impedance seen by bus 2."""
function _make_primary_controlled_tap_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.3, 0.15)
    _add_simple_load!(sys, b3, 0.1, 0.05)
    _add_simple_load!(sys, b4, 0.05, 0.025)
    # Line feeds bus 2 from REF.
    _add_simple_line!(sys, b1, b2, 1e-2, 5e-2, 0.0)
    # Bus 4 connected to REF (keeps network connected after b3 has only the tap).
    _add_simple_line!(sys, b1, b4, 1e-2, 1e-2, 0.0)
    tap_arc = Arc(; from = b2, to = b3)
    tx = TwoWindingTransformer(;
        name = "tap_2_3",
        circuit = TransformerCircuit(;
            available = true,
            arc = tap_arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            tap_ratio_limits = (min = 0.9, max = 1.1),
            controlled_voltage_limits = (min = 1.0, max = 1.0),
            regulated_bus = b2, input_basis = u"CU",  # controlled bus = bus 2 (FROM) → primary
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

function simple_lcc_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.1)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.1)
    _add_simple_load!(sys, b2, 10, 5)
    _add_simple_load!(sys, b3, 60, 20)
    _add_simple_line!(sys, b1, b2, 5e-3, 5e-3, 1e-3)
    _add_simple_line!(sys, b1, b3, 5e-3, 5e-3, 1e-3)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    lcc = _add_simple_lcc!(sys, b2, b3, 0.05, 0.05, 0.08)
    return sys, lcc
end

"""Validate that `data.arc_angle_differences` matches θ_from − θ_to for every arc
at each time step in `time_steps`."""
function validate_arc_angle_differences(data::PowerFlowData, time_steps::Vector{Int})
    arc_axis = PF.get_arc_axis(data)
    bus_lookup = PF.get_bus_lookup(data)
    for t in time_steps
        for (arc_ix, arc) in enumerate(arc_axis)
            from_ix = bus_lookup[first(arc)]
            to_ix = bus_lookup[last(arc)]
            expected = data.bus_angles[from_ix, t] - data.bus_angles[to_ix, t]
            @test isapprox(data.arc_angle_differences[arc_ix, t], expected; atol = 1e-12)
        end
    end
end

"""Validate that DC branch losses equal R * flow^2 for every row in the results DataFrame.
Computes expected losses directly from the DataFrame's P_from_to column, avoiding
arc ordering issues between internal data arrays and the sorted DataFrame."""
function validate_dc_branch_losses(
    data::PowerFlowData,
    results::Dict,
    base_power::Float64,
    time_steps::Vector{Int},
)
    # Build a lookup from (bus_from, bus_to) -> resistance.
    Rs = PF._get_arc_resistances(data)
    arc_axis = PF.get_arc_axis(data)
    r_lookup = Dict{Tuple{Int, Int}, Float64}()
    for (ix, arc) in enumerate(arc_axis)
        r_lookup[(first(arc), last(arc))] = Rs[ix]
    end

    for t in time_steps
        flow_df = results[string(t)]["flow_results"]
        for row in eachrow(flow_df)
            r = r_lookup[(row[:bus_from], row[:bus_to])]
            flow_pu = row[:P_from_to] / base_power
            expected_loss_mw = r * flow_pu^2 * base_power
            @test isapprox(row[:P_losses], expected_loss_mw; atol = 1e-6)
        end
    end
end

function power_flow_with_units(
    sys::PSY.System,
    T::Type{<:PF.ACPowerFlow},
)
    results = solve_power_flow(T(; correct_bustypes = true), sys)
    if "1" in keys(results)
        first_line_flow = results["1"]["flow_results"][1, :]
    else
        first_line_flow = results["flow_results"][1, :]
    end
    return (first_line_flow[:flow_name], first_line_flow[:P_from_to])
end

function power_flow_with_units(
    sys::PSY.System,
    T::Type{<:PF.AbstractDCPowerFlow},
)
    results =
        solve_power_flow(T(; correct_bustypes = true), sys, PF.FlowReporting.ARC_FLOWS)
    if "1" in keys(results)
        first_line_flow = results["1"]["flow_results"][1, :]
    else
        first_line_flow = results["flow_results"][1, :]
    end
    return (first_line_flow[:flow_name], first_line_flow[:P_from_to])
end

# Reconstruct the polar state vector from solved `data` (REF→(P,Q),
# PV→(Q,θ), PQ→(Vm,θ)). Restored from the removed `legacy_pf.jl`: PR #370
# deleted that file (the duplicate matrix-based NR implementation) but this is
# a pure data→state-format helper, unrelated to the legacy solver, and #370
# left its callers in `test_solve_power_flow.jl`.
function _calc_x(
    data::PowerFlows.ACPowerFlowData,
    time_step::Int64,
)
    n_buses = first(size(data.bus_type))
    x = zeros(Float64, 2 * n_buses)
    bus_types = view(data.bus_type, :, time_step)
    for (ix, bt) in enumerate(bus_types)
        if bt == PSY.ACBusTypes.REF
            x[2 * ix - 1] =
                data.bus_active_power_injections[ix, time_step] -
                data.bus_active_power_withdrawals[ix, time_step]
            x[2 * ix] =
                data.bus_reactive_power_injections[ix, time_step] -
                data.bus_reactive_power_withdrawals[ix, time_step]
        elseif bt == PSY.ACBusTypes.PV
            x[2 * ix - 1] =
                data.bus_reactive_power_injections[ix, time_step] -
                data.bus_reactive_power_withdrawals[ix, time_step]
            x[2 * ix] = data.bus_angles[ix, time_step]
        elseif bt == PSY.ACBusTypes.PQ
            x[2 * ix - 1] = data.bus_magnitude[ix, time_step]
            x[2 * ix] = data.bus_angles[ix, time_step]
        end
    end
    return x
end

# Reuse an existing same-orientation Arc between two buses if present, else make and add one.
# Orientation is significant and must match: a VSC/HVDC line's from/to terminals carry distinct
# controls, so an Arc oriented to->from must NOT be reused (it would swap the converter terminals).
# A correctly-oriented parallel Arc is created instead; sharing only applies to a same-oriented branch.
"""Where a branch's stored power flow lives: transformer flows sit on the
`PSY.TransformerCircuit`; every other branch holds its own."""
flow_holder(br::PSY.ACBranch) = br
flow_holder(br::PSY.TwoWindingTransformer) = PSY.get_circuit(br)

function _get_or_make_arc(sys, from_bus, to_bus)
    existing = PSY.get_components(
        a -> PSY.get_from(a) === from_bus && PSY.get_to(a) === to_bus,
        PSY.Arc,
        sys,
    )
    isempty(existing) || return first(existing)
    arc = PSY.Arc(; from = from_bus, to = to_bus)
    PSY.add_component!(sys, arc)
    return arc
end

# Add a voltage-controlling transformer between two existing AC buses (mirrors the
# transformer block in `_make_tap_shunt_system`), for fixtures that need a controlled
# device layered on top of an otherwise-fixed system (e.g. a VSC system).
function _add_control_tap!(sys, from_bus, to_bus; name = "tap_ctrl")
    tap_arc = _get_or_make_arc(sys, from_bus, to_bus)
    tx = PSY.TwoWindingTransformer(;
        name = name,
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = tap_arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.VOLTAGE,
            regulated_bus = to_bus,
            tap_ratio_limits = (min = 0.9, max = 1.1),
            controlled_voltage_limits = (min = 1.0, max = 1.0), input_basis = u"CU",
        ), input_basis = u"CU",
    )
    PSY.add_component!(sys, tx)
    return tx
end

# ── Shared VSC test builders ────────────────────────────────────────────────────────────────────

const VSC_SOLUTION_PARAMETERS =
    SolutionParameters(; model_dc_network = true, tol = PF.DEFAULT_NR_TOL)

# Pure B′/B″ FD has the default `DEFAULT_FD_TOL`. NR-parity tests need the Newton tolerance.
const FD_PARITY_PARAMETERS = SolutionParameters(; tol = PF.DEFAULT_NR_TOL)

# One point-to-point VSC line between the first two PQ buses of c_sys14: from = DC-voltage control
# (DC slack), to = (P, Q) control. Extra `TwoTerminalVSCLine` fields pass through `vsc_kwargs...`
# (last-wins, so callers may override the defaults below, e.g. capability limits).
# `g` is the DC-line conductance in S and `rated_dc_voltage` the DC voltage base in kV.
"""Put a VSC terminal's AC-voltage target on its bus `voltage_setpoint` (the line no longer
stores it). `nothing` leaves the bus untouched."""
function _set_vsc_ac_targets!(
    from_bus, to_bus; ac_voltage_setpoint_from = nothing, ac_voltage_setpoint_to = nothing,
)
    if !isnothing(ac_voltage_setpoint_from)
        PSY.set_voltage_setpoint!(from_bus, ac_voltage_setpoint_from)
    end
    if !isnothing(ac_voltage_setpoint_to)
        PSY.set_voltage_setpoint!(to_bus, ac_voltage_setpoint_to)
    end
    return
end

function _build_vsc_pq_system(;
    g = 1 / 32.0,
    rated_dc_voltage = 400.0,
    p_set = 0.4,
    q_set = 0.1,
    vdc = 1.05,
    q_set_from = 0.05,
    name = "vsc_i1",
    set_system_base = false,
    ac_voltage_setpoint_from = nothing,
    ac_voltage_setpoint_to = nothing,
    vsc_kwargs...,
)
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    pq = sort!(
        collect(
            PSY.get_components(
                b -> PSY.get_bustype(b) == PSY.ACBusTypes.PQ,
                PSY.ACBus,
                sys,
            ),
        );
        by = PSY.get_number,
    )
    from_bus = pq[1]
    to_bus = pq[2]
    _set_vsc_ac_targets!(from_bus, to_bus; ac_voltage_setpoint_from, ac_voltage_setpoint_to)
    arc = _get_or_make_arc(sys, from_bus, to_bus)
    vsc = PSY.TwoTerminalVSCLine(;
        name = name,
        available = true,
        arc = arc,
        rating = 2.0,
        g = g,
        # from: DC-voltage control (slack), reactive setpoint
        dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_from = 1.0,
        dc_voltage_setpoint_from = vdc,
        rated_dc_voltage = rated_dc_voltage,
        reactive_power_setpoint_from = q_set_from,
        # to: power control (P, Q)
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_to = 1.0,
        dc_power_setpoint_to = p_set,
        reactive_power_setpoint_to = q_set,
        vsc_kwargs..., input_basis = u"CU",
    )
    PSY.add_component!(sys, vsc)
    return sys
end

# 3-terminal MTDC on c_sys14: DCBus nodes + InterconnectingConverter (AC↔DC) + TModelHVDCLine DC
# branches. ic1 = DC-voltage slack (1.05), ic2/ic3 = power orders.
# The setpoint keyword an `InterconnectingConverter`'s DC control mode holds: the DC power order
# for `DC_POWER`. A DC-voltage converter takes its target from its DC bus `voltage_setpoint`.
function _ic_dc_setpoint_kwargs(dc_control, setpoint::Float64)
    if dc_control == PSY.VSCDCControlModes.DC_POWER
        return (dc_power_setpoint = setpoint,)
    end
    return NamedTuple()
end

# The DC bus voltage target in per unit: the setpoint of a DC-voltage converter, else 1.0.
function _ic_dc_bus_voltage(dc_control, setpoint::Float64)
    if dc_control == PSY.VSCDCControlModes.DC_VOLTAGE
        return setpoint
    end
    return 1.0
end

function _build_mtdc_system()
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    pq = sort!(
        collect(
            PSY.get_components(
                b -> PSY.get_bustype(b) == PSY.ACBusTypes.PQ,
                PSY.ACBus,
                sys,
            ),
        );
        by = PSY.get_number,
    )
    ac = pq[1:3]
    configs = (
        (dc_control = PSY.VSCDCControlModes.DC_VOLTAGE, dc_setpoint = 1.05),
        (dc_control = PSY.VSCDCControlModes.DC_POWER, dc_setpoint = 0.30),
        (dc_control = PSY.VSCDCControlModes.DC_POWER, dc_setpoint = 0.20),
    )
    dcbuses = PSY.DCBus[]
    for k in 1:3
        dcb = PSY.DCBus(; input_basis = u"CU",
            number = 100 + k,
            name = "dc$k",
            available = true,
            voltage_setpoint = _ic_dc_bus_voltage(
                configs[k].dc_control,
                configs[k].dc_setpoint,
            ),
            voltage_limits = (min = 0.8, max = 1.2),
            base_voltage = 230.0,
        )
        PSY.add_component!(sys, dcb)
        push!(dcbuses, dcb)
    end
    for k in 1:3
        ic = PSY.InterconnectingConverter(;
            name = "ic$k",
            available = true,
            bus = ac[k],
            dc_bus = dcbuses[k],
            rating = 3.0,
            active_power_limits = (min = -3.0, max = 3.0),
            base_power = 100.0,
            dc_control = configs[k].dc_control,
            ac_control = PSY.VSCACControlModes.AC_REACTIVE_POWER,
            power_factor_setpoint = 1.0,
            reactive_power_setpoint = 0.0,
            _ic_dc_setpoint_kwargs(
                configs[k].dc_control,
                configs[k].dc_setpoint,
            )..., input_basis = u"CU",
        )
        PSY.add_component!(sys, ic)
    end
    # DC branches dc1–dc2 and dc2–dc3
    for (a, c) in ((1, 2), (2, 3))
        arc = PSY.Arc(; from = dcbuses[a], to = dcbuses[c])
        PSY.add_component!(sys, arc)
        dcl = PSY.TModelHVDCLine(;
            name = "dcline$(a)$(c)",
            available = true,
            arc = arc,
            base_current = 100.0,
            r = 0.01 * 230.0^2 / 100.0, # 0.01 pu on the 230 kV DC base and 100 MVA
            l = 0.0,
            c = 0.0,
            input_basis = u"CU",
        )
        PSY.add_component!(sys, dcl)
    end
    return sys
end

"""Put `ic1` of `_build_mtdc_system`, its DC-voltage converter, under a DC power order of
`order` (system base). A power flow that does not model the DC network takes the power of every
converter as an input."""
function _set_ic1_power_order!(sys::PSY.System, order::Float64)
    ic1 = PSY.get_component(PSY.InterconnectingConverter, sys, "ic1")
    PSY.set_dc_control!(ic1, PSY.VSCDCControlModes.DC_POWER)
    PSY.set_dc_power_setpoint!(ic1, order * u"SU")
    return sys
end

"""Two-area version of c_sys14: buses 1-5 -> Area1, buses 6-14 -> Area2. Boundary crosses
exactly three branches (Trans1 4-9, Trans2 5-6, Trans3 4-7) -- small and hand-checkable."""
function _make_two_area_system()
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    area1 = PSY.Area(; name = "Area1", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area2 = PSY.Area(; name = "Area2", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, area1)
    PSY.add_component!(sys, area2)
    area1_buses = Set(1:5)
    for bus in PSY.get_components(PSY.ACBus, sys)
        if PSY.get_number(bus) in area1_buses
            PSY.set_area!(bus, area1)
        else
            PSY.set_area!(bus, area2)
        end
    end
    return sys
end

"""Three-area variant of _make_two_area_system(): peels bus 9 off Area2 into singleton
Area3 (bus 9 has boundary degree 4: Trans1, Line11, Line12, Line16). Full boundary set:
Trans1, Trans2, Trans3, Line11, Line12, Line16."""
function _make_three_area_system()
    sys = _make_two_area_system()
    area3 = PSY.Area(; name = "Area3", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, area3)
    bus9 = PSY.get_component(PSY.ACBus, sys, "Bus 9")
    PSY.set_area!(bus9, area3)
    return sys
end

"""Two electrically disconnected islands, each with its own REF bus; area Span owns one
non-REF bus in each (bus2 SLACK w/ generator in island 1, bus4 PQ w/ load in island 2) so
it genuinely spans both -- exercises enrollment guard 4 via the real production path, not
a fabricated dict."""
function _make_two_island_spanning_area_system()
    sys = System(100.0)
    home1 = PSY.Area(; name = "Home1", scheduled_net_interchange = 0.0, input_basis = u"CU")
    home2 = PSY.Area(; name = "Home2", scheduled_net_interchange = 0.0, input_basis = u"CU")
    span = PSY.Area(; name = "Span", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, home1)
    PSY.add_component!(sys, home2)
    PSY.add_component!(sys, span)

    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230)
    # Build as PV first, then promote via the `set_bustype!` setter (mirrors this file's
    # own `_set_slack!` idiom) once the bus has its generator.
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230)
    PSY.set_area!(b1, home1)
    PSY.set_area!(b2, span)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.1, 0.0)
    _add_simple_line!(sys, b1, b2)
    PSY.set_bustype!(b2, ACBusTypes.SLACK)

    b3 = _add_simple_bus!(sys, 3, ACBusTypes.REF, 230)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230)
    PSY.set_area!(b3, home2)
    PSY.set_area!(b4, span)
    _add_simple_source!(sys, b3, 0.0, 0.0)
    _add_simple_load!(sys, b4, 0.05, 0.025)
    _add_simple_line!(sys, b3, b4)

    return sys
end

# ── G2 (area interchange x DC-line ties): comprehensive validation fixture ─────────────────

"""Comprehensive fixture (area interchange x DC-line ties): single AC island; Area1 (bus1
REF) never enrolls, Area2/Area3 enroll via SLACK buses 2/3. Boundary ties: LCC (bus10-11),
VSC (bus12-13), controlled tap+shunt (bus4-6), breaker (bus5-7), ThreeWindingTransformer (bus8-9).
lcc_metered_end picks rectifier- vs inverter-metered DC tie.
"""
function _comprehensive_area_dc_fixture(; lcc_metered_end::String = "from")
    sys = System(100.0)
    area1 = PSY.Area(; name = "Area1", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area2 = PSY.Area(; name = "Area2", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area3 = PSY.Area(; name = "Area3", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, area1)
    PSY.add_component!(sys, area2)
    PSY.add_component!(sys, area3)

    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230)
    b5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230)
    b6 = _add_simple_bus!(sys, 6, ACBusTypes.PQ, 230)
    b7 = _add_simple_bus!(sys, 7, ACBusTypes.PQ, 230)
    b8 = _add_simple_bus!(sys, 8, ACBusTypes.PQ, 230)
    b9 = _add_simple_bus!(sys, 9, ACBusTypes.PQ, 230)
    b10 = _add_simple_bus!(sys, 10, ACBusTypes.PQ, 230)
    b11 = _add_simple_bus!(sys, 11, ACBusTypes.PQ, 230)
    b12 = _add_simple_bus!(sys, 12, ACBusTypes.PQ, 230)
    b13 = _add_simple_bus!(sys, 13, ACBusTypes.PQ, 230)

    PSY.set_area!(b1, area1)
    PSY.set_area!(b2, area2)
    PSY.set_area!(b3, area3)
    PSY.set_area!(b4, area1)
    PSY.set_area!(b5, area2)
    PSY.set_area!(b6, area2)
    PSY.set_area!(b7, area3)
    PSY.set_area!(b8, area1)
    PSY.set_area!(b9, area2)
    PSY.set_area!(b10, area1)
    PSY.set_area!(b11, area3)
    PSY.set_area!(b12, area2)
    PSY.set_area!(b13, area3)

    _add_simple_source!(sys, b1, 0.0, 0.0)
    # Slack-capable machines in Area2/Area3 (distributed-slack element): promote to SLACK
    # AFTER adding the generator, same idiom as `_make_two_island_spanning_area_system`.
    _add_simple_thermal_standard!(sys, b2, 0.1, 0.0)
    _add_simple_thermal_standard!(sys, b3, 0.1, 0.0)
    PSY.set_bustype!(b2, ACBusTypes.SLACK)
    PSY.set_bustype!(b3, ACBusTypes.SLACK)

    _add_simple_load!(sys, b4, 0.05, 0.02)
    _add_simple_load!(sys, b5, 0.05, 0.02)
    _add_simple_load!(sys, b7, 0.05, 0.02)
    _add_simple_load!(sys, b9, 0.05, 0.02)
    _add_simple_load!(sys, b10, 10.0, 5.0)   # LCC hub load, mirrors simple_lcc_system's b2
    _add_simple_load!(sys, b11, 60.0, 20.0)  # LCC hub load, mirrors simple_lcc_system's b3

    # Interior/tie AC lines (default r=x=1e-3 unless noted).
    _add_simple_line!(sys, b1, b4)                     # Area1 interior
    _add_simple_line!(sys, b1, b2)                     # Area1/Area2 AC tie
    _add_simple_line!(sys, b2, b5)                     # Area2 interior
    _add_simple_line!(sys, b1, b8)                     # Area1 interior (3W primary hub)
    _add_simple_line!(sys, b3, b7)                     # Area3 interior
    _add_simple_line!(sys, b7, b13)                    # Area3 interior (VSC to-side hub)
    _add_simple_line!(sys, b2, b12)                    # Area2 interior (VSC from-side hub)
    _add_simple_line!(sys, b1, b10, 5e-3, 5e-3, 1e-3)  # Area1 interior, LCC from-side hub
    _add_simple_line!(sys, b3, b11, 5e-3, 5e-3, 1e-3)  # Area3 interior, LCC to-side hub

    _add_control_tap!(sys, b4, b6)
    _add_switched_shunt!(sys, 6)

    # DiscreteControlledACBranch (closed breaker) as a series-FACTS-style AC tie.
    arc57 = Arc(; from = b5, to = b7)
    PSY.add_component!(sys, arc57)
    sw = PSY.DiscreteControlledACBranch(;
        name = "series_facts_tie",
        available = true,
        arc = arc57,
        r = 0.01,
        x = 0.05,
        rating = 1.0,
        discrete_branch_type = PSY.DiscreteControlledBranchType.BREAKER,
        branch_status = PSY.DiscreteControlledBranchStatus.CLOSED, input_basis = u"CU",
    )
    PSY.add_component!(sys, sw)

    # Three-winding transformer: primary Area1 (b8), secondary Area2 (b9); tertiary
    # disabled (dummy bus = b8, unused -- mirrors `_make_3w_boundary_fixture`).
    xfmr = _add_simple_transformer_3w!(sys, b8, b9, b8, 99)
    PSY.set_area!(PSY.get_star_bus(xfmr), area1)

    # LCC bus10<->bus11: angle limits retuned off _add_simple_lcc!'s defaults (rectifier min
    # 15deg, inverter min 20deg). _write_lcc_tail! pins alpha_r/alpha_i to the CONFIGURED
    # .min angle unconditionally -- no off-clamp point exists to tune into.
    lcc = _add_simple_lcc!(sys, b10, b11, 0.05, 0.05, 0.08)
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(15.0), max = π / 2))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(20.0), max = π / 2))
    if lcc_metered_end == "to"
        PSY.get_ext(lcc)["metered_end"] = "to"
    end

    # VSC: bus 12 (Area2) <-> bus 13 (Area3). AC-solve-compatible control config (mirrors
    # `_build_vsc_pq_system` -- see docstring for why `_add_simple_vsc!` is wrong here).
    vsc = TwoTerminalVSCLine(;
        name = "VSC_area_tie",
        available = true,
        arc = Arc(; from = b12, to = b13),
        rating = 2.0,
        g = 1 / 32.0,
        dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_from = 1.0,
        dc_voltage_setpoint_from = 1.05,
        rated_dc_voltage = 400.0,
        reactive_power_setpoint_from = 0.02,
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_to = 1.0,
        dc_power_setpoint_to = 0.2,
        reactive_power_setpoint_to = 0.05, input_basis = u"CU",
    )
    PSY.add_component!(sys, vsc)

    _set_schedule!(sys, "Area1", -0.5)
    _set_schedule!(sys, "Area2", 0.3)
    _set_schedule!(sys, "Area3", 0.2)

    return sys
end

"""Give Area3 a schedule no platform can meet, for the greedy-relax tests. Returns the target.

Area3's only variable-flow tie is the Area2<->Area3 breaker (`x = 0.05`), so its transfer
ceiling is near `V_f * V_t / x` ≈ 20 pu; a 20 pu target sat ON the ceiling and was
platform-dependent (converged on x86_64, capped out on arm64). Do NOT weaken the breaker to
lower the ceiling — it is also Area2's tie, and fixed-Jacobian Fast Decoupled then cannot meet
Area2's 0.3 pu. Do NOT raise the target much further — beyond roughly 100 pu the solve
collapses entirely."""
function _make_area3_schedule_infeasible!(sys::System)
    target = 30.0
    _set_schedule!(sys, "Area1", -(0.3 + target))
    _set_schedule!(sys, "Area3", target)
    return target
end

"""Solve and assert that `area_name`'s infeasible schedule was relaxed, loudly, and that the
solve still converged. Returns the captured log records.

Deliberately does NOT assert WHICH area is de-enrolled first or how many are: the greedy rule
picks `findmax(abs, gaps)` at a NON-CONVERGED iterate, where gaps measure divergence, not
infeasibility -- a feasible area can show the larger gap (Area2 at 0.3 pu measured 54.0 vs
Area3's 49.3). Pinning the order is what made these tests platform-dependent."""
function _assert_schedule_relaxed(data, area_name::String; time_step::Int = 1)
    logs, converged = Test.collect_test_logs(; min_level = Logging.Warn) do
        solve_power_flow!(data)
    end
    @test converged
    @test haskey(data.area_interchange.relaxed, time_step)
    @test area_name in [r.name for r in data.area_interchange.relaxed[time_step]]
    # Relaxation is never silent: an Error-level record must name the relaxed area.
    @test any(
        r ->
            r.level == Logging.Error &&
                occursin("Area interchange:", string(r.message)) &&
                occursin(area_name, string(r.message)),
        logs,
    )
    return logs
end

function _without_lean(f)
    PF._USE_LEAN_LU[] = false
    try
        return f()
    finally
        PF._USE_LEAN_LU[] = true
    end
end

# The stored KKT rows, and the same rows with `κ` computed again at the solved state with every
# row held.
function _stored_and_fresh_kkt_rows(pf, data, ts::Int)
    set = data.inner_control
    stored = PF._kkt_rows(data, ts)
    saved = (copy(set.κ), copy(set.hold), set.release_pending[ts])
    set.release_pending[ts] = true
    fresh = try
        @test PF._fresh_control_kappa!(pf, data, ts)
        PF._kkt_rows(data, ts)
    finally
        set.κ .= saved[1]
        set.hold .= saved[2]
        set.release_pending[ts] = saved[3]
    end
    return stored, fresh
end

# A wrong stored sign of `κ` can drive a device to the wrong limit with a zero residual.
function _kappa_sign_violations(stored, fresh)
    return String[
        "$(r.name) κ sign" for (s, r) in zip(stored, fresh) if sign(s.κ) != sign(r.κ)
    ]
end

"""Names of the control rows whose exact kernel residual is above `tol` or not finite at the final state."""
function control_residual_violations(pf, data, ts::Int; tol::Float64)
    stored, fresh = _stored_and_fresh_kkt_rows(pf, data, ts)
    out = _kappa_sign_violations(stored, fresh)
    for r in stored
        res = PF.eval_control_row(r.u, r.y, r.y_lo,
            r.y_hi, r.u_lo, r.u_hi, r.u0, r.κ, 0.0)[1]
        # `clamp` can hide a NaN value of `y`.
        if !(abs(res) <= tol) || isnan(r.y)
            push!(out, r.name)
        end
    end
    return out
end

function _q_limited_shunt_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    set_reactive_power_limits!(gen, (min = -0.5 * u"SU", max = 0.5 * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b3, 50.0, 150.0)
    _add_switched_shunt!(sys, 3; n_steps = 10, mvar_per_step = 20.0, deadband = 0.02)
    return sys
end

"""Names of the controlled devices whose solved setting is more than `tol` outside its limits at
the final state."""
function controls_outside_limits(data, ts::Int; tol::Float64 = 1e-6)
    set = data.inner_control
    Vm = view(data.bus_magnitude, :, ts)
    out = String[]
    for k in eachindex(set.rows)
        d = PF._row_device(data.controlled_devices, set.offsets, k)
        row = set.rows[k]
        u_lo, u_hi, _, _ = PF._effective_rails(d, row, PF._terminal_vm(d, row, Vm))
        if !(u_lo - tol <= set.u[k, ts] <= u_hi + tol)
            push!(out, d.name)
        end
    end
    return out
end

# A cache that records the pivots that each factorization used.
struct PivotRecorder{C <: PNM.LinearSolverCache} <: PNM.LinearSolverCache
    inner::C
    used::Vector{PNM.Pivoting.Value}
end
PivotRecorder(inner::PNM.LinearSolverCache) = PivotRecorder(inner, PNM.Pivoting.Value[])

Base.size(c::PivotRecorder) = size(c.inner)
Base.eltype(c::PivotRecorder) = eltype(c.inner)
PNM.is_factored(c::PivotRecorder) = PNM.is_factored(c.inner)
PNM.solve!(c::PivotRecorder, b::StridedVecOrMat) = PNM.solve!(c.inner, b)

function PNM.factor!(c::PivotRecorder, A::SparseMatrixCSC)
    used = PNM.factor!(c.inner, A)
    push!(c.used, used)
    return used
end

function PNM.start_sequence!(c::PivotRecorder; fresh::Bool = false)
    PNM.start_sequence!(c.inner; fresh)
    return c
end

# The arrays that a solve reads and writes, to repeat a solve from the same inputs.
const _SOLVE_STATE = (
    :bus_magnitude, :bus_angles, :bus_active_power_injections,
    :bus_reactive_power_injections, :bus_active_power_withdrawals,
    :bus_reactive_power_withdrawals,
)
solve_state(data) = map(f -> copy(getproperty(data, f)), _SOLVE_STATE)
function set_solve_state!(data, state)
    foreach((f, v) -> copyto!(getproperty(data, f), v), _SOLVE_STATE, state)
    return
end

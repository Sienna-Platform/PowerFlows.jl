# A null setpoint starts at 0.0 where the solve treats the quantity as a state (P at a REF bus,
# Q at a PV or REF bus) and is an error where the quantity is a target.

_c_sys14() =
    deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))

_row(data::PowerFlowData, bus_number::Int) = PF.get_bus_lookup(data)[bus_number]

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

function _test_message_contains(message::String, parts)
    for part in parts
        @test occursin(part, message)
    end
    return
end

function _add_unit!(
    sys::System,
    bus::ACBus,
    name::String,
    active_power,
    reactive_power;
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
        active_power_limits = (min = 0.0, max = 1.0),
        reactive_power_limits = reactive_power_limits,
        ramp_limits = nothing,
        operation_cost = ThermalGenerationCost(nothing),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, gen)
    return gen
end

# A `LogicalGenerationUnit` injects power but is none of the machine types that the outputs
# artifact lists (`Generator`, `Storage`, `Source`, `SynchronousCondenser`), and `can_be_PV`
# does not count it.
function _add_logical_unit!(sys::System, bus::ACBus, active_power, reactive_power)
    unit = LogicalGenerationUnit(;
        name = "logical_unit",
        available = true,
        status = OperationalStates.ONLINE,
        bus = bus,
        active_power_setpoint = active_power,
        reactive_power_setpoint = reactive_power,
        rating = 1.0,
        prime_mover_type = PrimeMovers.CC,
        fuel = ThermalFuels.NATURAL_GAS,
        active_power_limits = (min = 0.0, max = 1.0),
        reactive_power_limits = (min = -1.0, max = 1.0),
        ramp_limits = nothing,
        power_trajectory = nothing,
        time_limits = nothing,
        start_time_limits = nothing,
        start_types = 1,
        operation_cost = ThermalGenerationCost(nothing),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, unit)
    return unit
end

# The REF unit of c_sys14 without an active power setpoint. Its lower limit is above 0.0, so the
# tests show that the start value 0.0 does not depend on the limits.
function _sys14_null_ref_p()
    sys = _c_sys14()
    gen = get_component(ThermalStandard, sys, "Bus1")
    set_active_power_limits!(gen, (min = 0.5 * u"SU", max = 3.332 * u"SU"))
    set_active_power_setpoint!(gen, nothing)
    return sys, gen
end

@testset "a null Q at a PV bus starts at 0.0 and the bus Q bound is the unit's limits" begin
    sys = _c_sys14()
    gen = get_component(ThermalStandard, sys, "Bus2")
    set_reactive_power_limits!(gen, (min = 0.1 * u"SU", max = 0.5 * u"SU"))
    set_reactive_power_setpoint!(gen, nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test data.bus_reactive_power_injections[ix, 1] === 0.0
    @test data.bus_active_power_injections[ix, 1] ≈ 0.4
    @test data.bus_reactive_power_bounds[ix, 1][1] ≈ 0.1
    @test data.bus_reactive_power_bounds[ix, 1][2] ≈ 0.5
    @test solve_power_flow!(data)
    @test data.bus_magnitude[ix, 1] ≈ 1.045
end

@testset "a null-Q unit beside a unit without reactive limits leaves the bus unbounded" begin
    sys = _c_sys14()
    set_reactive_power_setpoint!(get_component(ThermalStandard, sys, "Bus2"), nothing)
    _add_unit!(
        sys,
        get_bus(sys, 2),
        "no_limits",
        0.1,
        0.05;
        reactive_power_limits = nothing,
    )
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test data.bus_reactive_power_bounds[ix, 1] == (-Inf, Inf)
    @test data.bus_reactive_power_injections[ix, 1] ≈ 0.05
end

@testset "a RenewableNonDispatch without Q has unbounded reactive limits" begin
    sys = _c_sys14()
    re = RenewableNonDispatch(;
        name = "re_2",
        available = true,
        bus = get_bus(sys, 2),
        active_power_setpoint = 0.2,
        reactive_power_setpoint = nothing,
        rating = 1.0,
        prime_mover_type = PrimeMovers.WT,
        power_factor_setpoint = 1.0,
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, re)
    @test PF.get_reactive_power_limits_for_power_flow(re) == (min = -Inf, max = Inf)
    limits = PF.get_active_power_limits_for_power_flow(re)
    @test limits.min ≈ 0.2
    @test limits.max ≈ 0.2
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test data.bus_reactive_power_bounds[ix, 1] == (-Inf, Inf)
    @test data.bus_reactive_power_injections[ix, 1] ≈ 0.42
    set_reactive_power_setpoint!(re, 0.1 * u"SU")
    limits = PF.get_reactive_power_limits_for_power_flow(re)
    @test limits.min ≈ 0.1
    @test limits.max ≈ 0.1
    set_active_power_setpoint!(re, nothing)
    @test PF.get_active_power_limits_for_power_flow(re) == (min = 0.0, max = 0.0)
end

@testset "a null P at the REF bus starts at 0.0" begin
    sys, _ = _sys14_null_ref_p()
    for pf in (ACPowerFlow(), DCPowerFlow())
        data = PowerFlowData(pf, sys)
        ix = _row(data, 1)
        @test data.bus_type[ix, 1] == ACBusTypes.REF
        @test data.bus_active_power_injections[ix, 1] === 0.0
    end
    @test solve_power_flow!(PowerFlowData(ACPowerFlow(), sys))
end

@testset "a null Q at a PQ bus is an error naming the device, the bus and the field" begin
    sys = _c_sys14()
    _add_unit!(sys, get_bus(sys, 4), "pq_unit", 0.1, nothing)
    message = _argument_error_message(() -> PowerFlowData(ACPowerFlow(), sys))
    _test_message_contains(
        message,
        ("ThermalStandard", "pq_unit", "(number 4)", "PQ", "reactive_power_setpoint"),
    )
    # A DC power flow does not read Q.
    data = PowerFlowData(DCPowerFlow(), sys)
    @test data.bus_active_power_injections[_row(data, 4), 1] ≈ 0.1
end

@testset "a null P at a PV bus is an error naming the device, the bus and the field" begin
    sys = _c_sys14()
    set_active_power_setpoint!(get_component(ThermalStandard, sys, "Bus6"), nothing)
    for pf in (ACPowerFlow(), DCPowerFlow())
        message = _argument_error_message(() -> PowerFlowData(pf, sys))
        _test_message_contains(
            message,
            ("ThermalStandard", "Bus6", "(number 6)", "PV", "active_power_setpoint"),
        )
    end
end

@testset "a null Q at a SLACK bus that normalizes to PQ is an error" begin
    sys = _c_sys14()
    bus = get_bus(sys, 4)
    set_bustype!(bus, ACBusTypes.SLACK)
    unit = _add_logical_unit!(sys, bus, 0.1, 0.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test data.bus_type[_row(data, 4), 1] == ACBusTypes.PQ
    set_reactive_power_setpoint!(unit, nothing)
    message = _argument_error_message(() -> PowerFlowData(ACPowerFlow(), sys))
    _test_message_contains(
        message,
        (
            "LogicalGenerationUnit",
            "logical_unit",
            "(number 4)",
            "PQ",
            "reactive_power_setpoint",
        ),
    )
    @test get_bustype(bus) == ACBusTypes.SLACK
end

@testset "a null setpoint at a state row is an error for a device outside the listed types" begin
    sys = _c_sys14()
    unit = _add_logical_unit!(sys, get_bus(sys, 2), 0.1, nothing)
    message = _argument_error_message(() -> PowerFlowData(ACPowerFlow(), sys))
    _test_message_contains(
        message,
        (
            "LogicalGenerationUnit",
            "logical_unit",
            "(number 2)",
            "PV",
            "reactive_power_setpoint",
            "Generator, Storage, Source or SynchronousCondenser",
        ),
    )
    set_reactive_power_setpoint!(unit, 0.0 * u"SU")
    set_bus!(unit, get_bus(sys, 1))
    set_active_power_setpoint!(unit, nothing)
    message = _argument_error_message(() -> PowerFlowData(DCPowerFlow(), sys))
    _test_message_contains(
        message,
        (
            "LogicalGenerationUnit",
            "logical_unit",
            "(number 1)",
            "REF",
            "active_power_setpoint",
        ),
    )
end

@testset "_get_injections! takes an override in place of a setpoint" begin
    sys = _c_sys14()
    gen = get_component(ThermalStandard, sys, "Bus2")
    set_reactive_power_setpoint!(gen, nothing)
    _add_unit!(sys, get_bus(sys, 2), "beside", 0.1, 0.05)
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    nrd = PF.get_network_reduction_data(data)
    n = length(PF.get_bus_lookup(data))
    function injections(active_overrides, reactive_overrides)
        p = zeros(n)
        q = zeros(n)
        null_p = PSY.StaticInjection[]
        null_q = PSY.StaticInjection[]
        PF._get_injections!(
            pf, p, q, null_p, null_q,
            PF.get_bus_lookup(data),
            PNM.get_reverse_bus_search_map(nrd),
            PF._removed_buses(data, sys),
            sys;
            active_overrides = active_overrides,
            reactive_overrides = reactive_overrides,
        )
        return p, q, null_p, null_q
    end
    ix = _row(data, 2)
    p, q, null_p, null_q = injections(PF.NO_OVERRIDES, PF.NO_OVERRIDES)
    @test p ≈ data.bus_active_power_injections[:, 1]
    @test q ≈ data.bus_reactive_power_injections[:, 1]
    @test isempty(null_p)
    @test null_q == PSY.StaticInjection[gen]
    key = (ThermalStandard, "Bus2")
    p, q, null_p, null_q = injections(
        PF.InjectionOverrides(key => 0.77),
        PF.InjectionOverrides(key => 0.33),
    )
    @test p[ix] ≈ 0.77 + 0.1
    @test q[ix] ≈ 0.33 + 0.05
    @test isempty(null_q)
    others = setdiff(1:n, ix)
    @test p[others] ≈ data.bus_active_power_injections[others, 1]
    @test q[others] ≈ data.bus_reactive_power_injections[others, 1]
end

@testset "headroom slack with a null P at the REF bus is an error naming the machine" begin
    pf = ACPowerFlow(; distribute_slack_proportional_to_headroom = true)
    sys, _ = _sys14_null_ref_p()
    message = _argument_error_message(() -> PowerFlowData(pf, sys))
    _test_message_contains(
        message,
        ("ThermalStandard", "Bus1", "(number 1)", "active_power_setpoint", "headroom"),
    )
    data = PowerFlowData(pf, _c_sys14())
    expected = Dict(1 => 3.332 - 2.0, 2 => 1.4 - 0.4, 3 => 1.0, 6 => 1.0, 8 => 1.0)
    for bus_number in 1:14
        @test data.bus_active_power_range[_row(data, bus_number), 1] ≈
              get(expected, bus_number, 0.0)
    end
    headroom = first(PF.get_computed_gspf(data))
    @test headroom[(ThermalStandard, "Bus1")] ≈ 3.332 - 2.0
    @test headroom[(ThermalStandard, "Bus2")] ≈ 1.4 - 0.4
end

@testset "get_active_and_reactive_power_from_generator reads a null P as 0.0" begin
    _, gen = _sys14_null_ref_p()
    pg, qg = PF.get_active_and_reactive_power_from_generator(gen)
    @test pg === 0.0
    @test qg ≈ -0.169
    pg, qg = PF.get_active_and_reactive_power_from_generator(gen, u"NU")
    @test pg === 0.0
    @test qg ≈ -16.9
end

# PowerSystems requires a reactive setpoint under AC_REACTIVE_POWER, so only an AC-voltage end
# can lack one.
@testset "a VSC end without a reactive setpoint holds 0.0 clamped into its limits" begin
    function q_set_to(limits)
        sys = _build_vsc_pq_system(;
            q_set = nothing,
            ac_control_to = PSY.VSCACControlModes.AC_VOLTAGE,
            ac_voltage_setpoint_to = 1.0,
            reactive_power_limits_to = limits,
        )
        data = PowerFlowData(
            ACPowerFlow(; solution_parameters = VSC_SOLUTION_PARAMETERS),
            sys,
        )
        dcn = PF.get_dc_network(data)
        return dcn.q_set[only(findall(==("vsc_i1 (to)"), dcn.converter_name)), 1]
    end
    @test q_set_to((min = 0.1, max = 0.5)) ≈ 0.1
    @test q_set_to((min = -0.5, max = 0.5)) === 0.0
end

@testset "a converter without a DC power order is an error when the DC network is not modeled" begin
    sys = _build_mtdc_system()
    ic1 = get_component(InterconnectingConverter, sys, "ic1")
    bus_number = get_number(get_bus(ic1))
    pf_no_dc = ACPowerFlow(;
        solution_parameters = SolutionParameters(; model_dc_network = false),
    )
    for pf in (pf_no_dc, DCPowerFlow())
        message = _argument_error_message(() -> PowerFlowData(pf, sys))
        _test_message_contains(
            message,
            (
                "InterconnectingConverter",
                "ic1",
                "(number $bus_number)",
                "dc_power_setpoint",
            ),
        )
    end
    data = PowerFlowData(ACPowerFlow(), sys)
    @test PF.n_vsc_converters(PF.get_dc_network(data)) == 3
end

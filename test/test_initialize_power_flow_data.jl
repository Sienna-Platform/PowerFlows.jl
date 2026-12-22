# A null setpoint starts at 0.0 where the solve treats the quantity as a state (P at a REF bus,
# Q at a PV or REF bus). Where the quantity is a target, a null Q is an error at the build, and a
# null P is an error at the solve unless a caller supplied the power. A PV or REF bus whose
# devices all hold a fixed reactive power is PQ.

function _test_message_contains(message::String, parts)
    for part in parts
        @test occursin(part, message)
    end
    return
end

# A `LogicalGenerationUnit` injects power but is none of the machine types that the outputs
# artifact lists (`Generator`, `Storage`, `Source`, `SynchronousCondenser`).
function _add_logical_unit!(
    sys::System,
    bus::ACBus,
    active_power,
    reactive_power;
    reactive_power_limits = (min = -1.0, max = 1.0),
)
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
        reactive_power_limits = reactive_power_limits,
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
    _add_simple_thermal_standard!(sys, get_bus(sys, 2), 0.1, 0.05;
        name = "no_limits", reactive_power_limits = nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test data.bus_reactive_power_bounds[ix, 1] == (-Inf, Inf)
    @test data.bus_reactive_power_injections[ix, 1] ≈ 0.05
end

@testset "a RenewableNonDispatch without Q has unbounded reactive limits" begin
    sys = _c_sys14()
    re = _add_simple_renewable_non_dispatch!(sys, get_bus(sys, 2), 0.2, nothing)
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
    _add_simple_thermal_standard!(sys, get_bus(sys, 4), 0.1, nothing; name = "pq_unit")
    message = _argument_error_message(() -> PowerFlowData(ACPowerFlow(), sys))
    _test_message_contains(
        message,
        ("ThermalStandard", "pq_unit", "(number 4)", "PQ", "reactive_power_setpoint"),
    )
    # A DC power flow does not read Q.
    data = PowerFlowData(DCPowerFlow(), sys)
    @test data.bus_active_power_injections[_row(data, 4), 1] ≈ 0.1
end

@testset "a null P at a PV bus is a solve error naming the device, the bus and the field" begin
    sys = _c_sys14()
    set_active_power_setpoint!(get_component(ThermalStandard, sys, "Bus6"), nothing)
    for pf in (ACPowerFlow(), DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        @test data.bus_active_power_injections[_row(data, 6), 1] === 0.0
        message = _argument_error_message(() -> solve_power_flow!(data))
        _test_message_contains(
            message,
            ("ThermalStandard", "Bus6", "(number 6)", "PV", "active_power_setpoint"),
        )
    end
end

@testset "a null Q makes a SLACK bus PV, where a device outside the listed types is an error" begin
    sys = _c_sys14()
    bus = get_bus(sys, 4)
    set_bustype!(bus, ACBusTypes.SLACK)
    unit = _add_logical_unit!(
        sys,
        bus,
        0.1,
        0.0;
        reactive_power_limits = (min = 0.0, max = 0.0),
    )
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
            "PV",
            "reactive_power_setpoint",
            "Generator, Storage, Source or SynchronousCondenser",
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
    data = PowerFlowData(DCPowerFlow(), sys)
    message = _argument_error_message(() -> solve_power_flow!(data))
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
    _add_simple_thermal_standard!(sys, get_bus(sys, 2), 0.1, 0.05; name = "beside")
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

@testset "headroom slack builds with a REF Source without a P setpoint" begin
    # A Source has no active power limits in the power flow, so headroom never weights it.
    sys = _c_sys14()
    source = _add_simple_source!(sys, get_bus(sys, 1), 0.0, 0.0)
    set_active_power_setpoint!(source, nothing)
    data =
        PowerFlowData(ACPowerFlow(; distribute_slack_proportional_to_headroom = true), sys)
    @test data.bus_active_power_range[_row(data, 1), 1] ≈ 3.332 - 2.0
    headroom = first(PF.get_computed_gspf(data))
    @test !haskey(headroom, (Source, get_name(source)))
    @test headroom[(ThermalStandard, "Bus1")] ≈ 3.332 - 2.0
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

@testset "a converter without a DC power order is a solve error when the DC network is not modeled" begin
    sys = _build_mtdc_system()
    ic1 = get_component(InterconnectingConverter, sys, "ic1")
    bus_number = get_number(get_bus(ic1))
    pf_no_dc = ACPowerFlow(;
        solution_parameters = SolutionParameters(; model_dc_network = false),
    )
    for pf in (pf_no_dc, DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        message = _argument_error_message(() -> solve_power_flow!(data))
        _test_message_contains(
            message,
            (
                "InterconnectingConverter",
                "ic1",
                "(number $bus_number)",
                "DC_VOLTAGE",
                "dc_power_setpoint",
                "add_active_power!",
            ),
        )
        @test !occursin("ic2", message)
    end
    data = PowerFlowData(ACPowerFlow(), sys)
    @test PF.n_vsc_converters(PF.get_dc_network(data)) == 3
    @test isempty(PF.get_missing_active_power_inputs(data))
    @test solve_power_flow!(data)
end

# The power that a caller supplies for `ic1`, which has no order, gives the solution of the same
# System with that power as the order of `ic1`.
@testset "a supplied converter power solves like the same DC power order" begin
    order = -0.45
    no_dc = SolutionParameters(; model_dc_network = false)
    for pf in (
        ACPowerFlow(; solution_parameters = no_dc),
        DCPowerFlow(),
        PTDFDCPowerFlow(),
        vPTDFDCPowerFlow(),
    )
        expected = PowerFlowData(pf, _set_ic1_power_order!(_build_mtdc_system(), order))
        solve_power_flow!(expected)

        sys = _build_mtdc_system()
        ic1 = get_component(InterconnectingConverter, sys, "ic1")
        data = PowerFlowData(pf, sys)
        PF.add_active_power!(data, ic1, [order])
        solve_power_flow!(data)
        @test all(data.converged)
        @test data.bus_angles ≈ expected.bus_angles
        @test data.arc_active_power_flow_from_to ≈ expected.arc_active_power_flow_from_to
        @test data.bus_active_power_injections ≈ expected.bus_active_power_injections
        @test isnothing(get_dc_power_setpoint(ic1, u"SU"))
    end
end

@testset "a supplied power of a null-P machine solves like the same setpoint" begin
    for pf in (ACPowerFlow(), DCPowerFlow())
        expected_sys = _c_sys14()
        set_active_power_setpoint!(
            get_component(ThermalStandard, expected_sys, "Bus6"), 0.2 * u"SU")
        expected = PowerFlowData(pf, expected_sys)
        solve_power_flow!(expected)

        sys = _c_sys14()
        gen = get_component(ThermalStandard, sys, "Bus6")
        set_active_power_setpoint!(gen, nothing)
        data = PowerFlowData(pf, sys)
        PF.add_active_power!(data, gen, [0.2])
        solve_power_flow!(data)
        @test all(data.converged)
        @test data.bus_angles ≈ expected.bus_angles
    end
end

@testset "clear_injection_data! makes a supplied active power missing again" begin
    sys = _build_mtdc_system()
    ic1 = get_component(InterconnectingConverter, sys, "ic1")
    ic2 = get_component(InterconnectingConverter, sys, "ic2")
    data = PowerFlowData(DCPowerFlow(; time_steps = 2), sys)
    missing_ic1 = [(InterconnectingConverter, "ic1")]
    @test PF.get_missing_active_power_inputs(data) == missing_ic1
    PF.add_active_power!(data, ic2, [0.3, 0.3])
    @test PF.get_missing_active_power_inputs(data) == missing_ic1
    @test_throws DimensionMismatch PF.add_active_power!(data, ic1, [0.1])
    @test PF.get_missing_active_power_inputs(data) == missing_ic1
    PF.add_active_power!(data, ic1, [0.1, 0.2])
    @test isempty(PF.get_missing_active_power_inputs(data))
    PF.clear_injection_data!(data)
    @test PF.get_missing_active_power_inputs(data) == missing_ic1
    @test_throws ArgumentError solve_power_flow!(data)
end

@testset "the solve error names every device without an active power" begin
    sys = _c_sys14()
    for name in ("Bus3", "Bus6")
        set_active_power_setpoint!(get_component(ThermalStandard, sys, name), nothing)
    end
    data = PowerFlowData(DCPowerFlow(), sys)
    message = _argument_error_message(() -> solve_power_flow!(data))
    _test_message_contains(message, ("2 devices", "Bus3", "Bus6"))
end

"""The messages of the warnings that `f` logs, and the value of `f`."""
function _warning_messages(f::Function)
    logs, value = Test.collect_test_logs(f; min_level = Logging.Warn)
    return String[string(log.message) for log in logs if log.level == Logging.Warn], value
end

_demotion_warnings(messages::Vector{String}) =
    filter(message -> occursin("none that regulates voltage", message), messages)

# A storage unit whose reactive limits are both `q`, with Q setpoint `q`: by the generic rule
# it would hold a fixed reactive power.
function _add_fixed_storage!(sys::System, bus::ACBus, q::Float64)
    storage = EnergyReservoirStorage(;
        name = "storage_$(get_number(bus))",
        available = true,
        bus = bus,
        prime_mover_type = PrimeMovers.BA,
        storage_technology_type = StorageTech.OTHER_CHEM,
        storage_capacity = 1.0,
        storage_level_limits = (min = 0.0, max = 1.0),
        initial_storage_capacity_level = 0.5,
        rating = 1.0,
        active_power_setpoint = 0.0,
        input_active_power_limits = (min = 0.0, max = 1.0),
        output_active_power_limits = (min = 0.0, max = 1.0),
        efficiency = (in = 1.0, out = 1.0),
        reactive_power_setpoint = q,
        reactive_power_limits = (min = q, max = q),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, storage)
    return storage
end

# A synchronous condenser whose reactive limits are both `q`, with Q setpoint `q`.
_add_fixed_condenser!(sys::System, bus::ACBus, q::Float64) =
    _add_simple_condenser!(sys, bus, q; reactive_power_limits = (min = q, max = q))

@testset "_regulates_voltage: a null Q or a Q range regulates; Source, Storage and condensers always" begin
    sys = _c_sys14()
    gen = get_component(ThermalStandard, sys, "Bus6")
    @test PF._regulates_voltage(gen)
    _fix_reactive_power!(gen, 0.1)
    @test !PF._regulates_voltage(gen)
    set_reactive_power_setpoint!(gen, nothing)
    @test PF._regulates_voltage(gen)
    unlimited = _add_simple_thermal_standard!(sys, get_bus(sys, 6), 0.1, 0.0;
        reactive_power_limits = nothing)
    @test PF._regulates_voltage(unlimited)
    @test PF._regulates_voltage(_add_simple_source!(sys, get_bus(sys, 6), 0.0, 0.05))
    re = _add_simple_renewable_non_dispatch!(sys, get_bus(sys, 6), 0.2, 0.0)
    @test !PF._regulates_voltage(re)
    set_reactive_power_setpoint!(re, nothing)
    @test PF._regulates_voltage(re)
    @test PF._regulates_voltage(_add_fixed_storage!(sys, get_bus(sys, 6), 0.05))
    @test PF._regulates_voltage(_add_fixed_condenser!(sys, get_bus(sys, 6), 0.05))
end

@testset "a PV bus with a fixed storage unit, condenser or Source, or a unit with a Q range, stays PV" begin
    make_unavailable!(unit) = set_available!(unit, false)
    fix_q!(unit) = _fix_reactive_power!(unit, 0.1)
    for (prepare_bus6_unit!, add_device!) in (
        (make_unavailable!, (sys, bus) -> _add_fixed_storage!(sys, bus, 0.05)),
        (make_unavailable!, (sys, bus) -> _add_fixed_condenser!(sys, bus, 0.05)),
        (make_unavailable!, (sys, bus) -> _add_simple_source!(sys, bus, 0.0, 0.05)),
        (fix_q!, (sys, bus) -> _add_simple_thermal_standard!(sys, bus, 0.1, 0.0)),
    )
        sys = _c_sys14()
        prepare_bus6_unit!(get_component(ThermalStandard, sys, "Bus6"))
        add_device!(sys, get_bus(sys, 6))
        messages, data = _warning_messages(() -> PowerFlowData(ACPowerFlow(), sys))
        @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PV
        @test isempty(_demotion_warnings(messages))
    end
end

@testset "the PV and REF buses of c_sys14 and c_sys5 keep their types" begin
    pf = ACPowerFlow(; correct_bustypes = false)
    for name in ("c_sys14", "c_sys5")
        sys = PSB.build_system(PSB.PSITestSystems, name; add_forecasts = false)
        messages, data = _warning_messages(() -> PowerFlowData(pf, sys))
        @test isempty(_demotion_warnings(messages))
        for bus in get_components(ACBus, sys)
            @test data.bus_type[_row(data, get_number(bus)), 1] == get_bustype(bus)
        end
        @test count(==(ACBusTypes.REF), data.bus_type[:, 1]) == 1
    end
end

@testset "a PV bus whose only machine has a fixed Q is PQ, with one warning naming it" begin
    sys = _c_sys14()
    _fix_reactive_power!(get_component(ThermalStandard, sys, "Bus6"), 0.1)
    pf = ACPowerFlow(; correct_bustypes = false)
    messages, data = _warning_messages(() -> PowerFlowData(pf, sys))
    ix = _row(data, 6)
    @test data.bus_type[ix, 1] == ACBusTypes.PQ
    @test data.bus_reactive_power_injections[ix, 1] ≈ 0.1
    warnings = _demotion_warnings(messages)
    @test length(warnings) == 1
    _test_message_contains(only(warnings), ("1 PV or REF bus", "Bus 6 (number 6)"))
    @test solve_power_flow!(data)
    @test get_bustype(get_bus(sys, 6)) == ACBusTypes.PV

    _fix_reactive_power!(get_component(ThermalStandard, sys, "Bus8"), 0.05)
    messages, data = _warning_messages(() -> PowerFlowData(pf, sys))
    @test data.bus_type[_row(data, 8), 1] == ACBusTypes.PQ
    warnings = _demotion_warnings(messages)
    @test length(warnings) == 1
    _test_message_contains(
        only(warnings),
        ("2 PV or REF buses", "Bus 6 (number 6)", "Bus 8 (number 8)"),
    )

    messages, data = _warning_messages(() -> PowerFlowData(DCPowerFlow(), sys))
    @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PQ
    @test isempty(_demotion_warnings(messages))
end

@testset "a PV bus with no available device is an error, or PQ under correct_bustypes" begin
    sys = _c_sys14()
    set_available!(get_component(ThermalStandard, sys, "Bus6"), false)
    message = _argument_error_message(
        () -> PowerFlowData(ACPowerFlow(; correct_bustypes = false), sys),
    )
    _test_message_contains(message, ("No available sources", "Bus 6"))
    messages, data = _warning_messages(
        () -> PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys),
    )
    @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PQ
    @test isempty(_demotion_warnings(messages))
end

@testset "a REF bus whose only machine has a fixed Q stays REF, unscheduled without a setpoint" begin
    sys = _c_sys14()
    swing = _fix_reactive_power!(get_component(ThermalStandard, sys, "Bus1"), 0.0)
    @test get_reactive_power_setpoint(swing, u"SU") == 0.0
    messages, data = _warning_messages(() -> PowerFlowData(ACPowerFlow(), sys))
    @test data.bus_type[_row(data, 1), 1] == ACBusTypes.REF
    @test isempty(_demotion_warnings(messages))
    @test isempty(PF.get_unscheduled_buses(data))

    set_voltage_setpoint!(get_bus(sys, 1), nothing)
    messages, data = _warning_messages(() -> PowerFlowData(ACPowerFlow(), sys))
    @test data.bus_type[_row(data, 1), 1] == ACBusTypes.REF
    @test isempty(_demotion_warnings(messages))
    @test PF.get_unscheduled_buses(data) == [1]
    @test data.unscheduled_buses[1] == [(ThermalStandard, "Bus1")]
end

@testset "a PV bus holding only a LogicalGenerationUnit is PV when it regulates, else PQ" begin
    sys = _c_sys14()
    set_available!(get_component(ThermalStandard, sys, "Bus6"), false)
    unit = _add_logical_unit!(sys, get_bus(sys, 6), 0.1, 0.0)
    pf = ACPowerFlow(; correct_bustypes = false)
    data = PowerFlowData(pf, sys)
    @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PV
    set_reactive_power_limits!(unit, (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    messages, data = _warning_messages(() -> PowerFlowData(pf, sys))
    @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PQ
    _test_message_contains(only(_demotion_warnings(messages)), ("Bus 6 (number 6)",))
end

@testset "a SLACK bus with only fixed machines is PQ and its area does not enroll" begin
    pf = ACPolarPowerFlow(; net_interchange_control = true)
    sys = _make_two_area_system()
    _set_slack!(sys, "Bus 6")
    data = PowerFlowData(pf, sys)
    area = only(PF.get_area_interchange_data(data).areas)
    @test area.name == "Area2"
    @test area.slack_bus_ix == _row(data, 6)

    _fix_reactive_power!(get_component(ThermalStandard, sys, "Bus6"), 0.1)
    data = @test_logs(
        (
            :warn,
            r"Area \"Area2\": SLACK bus Bus 6 has no in-service voltage-regulating component",
        ),
        match_mode = :any,
        PowerFlowData(pf, sys),
    )
    @test data.bus_type[_row(data, 6), 1] == ACBusTypes.PQ
    @test isempty(PF.get_area_interchange_data(data).areas)
end

@testset "initial_bus_types repeats the start bus types of the build without warning" begin
    sys = _c_sys14()
    _fix_reactive_power!(get_component(ThermalStandard, sys, "Bus6"), 0.1)
    start = Dict(
        1 => ACBusTypes.REF,
        2 => ACBusTypes.PV,
        3 => ACBusTypes.PV,
        8 => ACBusTypes.PV,
    )
    for pf in (ACPowerFlow(), DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        expected = Vector{ACBusTypes.Value}(undef, 14)
        for bus_number in 1:14
            expected[_row(data, bus_number)] = get(start, bus_number, ACBusTypes.PQ)
        end
        @test PF.get_bus_type(data)[:, 1] == expected
        types = @test_logs min_level = Logging.Warn PF.initial_bus_types(data, sys)
        @test types == expected
        PF.get_bus_type(data)[_row(data, 2), 1] = ACBusTypes.PQ
        @test PF.initial_bus_types(data, sys) == expected
    end
end

const _GEN_Q = PF.PowerFlowGeneratorReactivePower
const _GEN_P = PF.PowerFlowGeneratorActivePower

function _solved_data(pf, sys)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    return data
end

_names_by_type(groups) = Dict(U => PF.get_names(rows) for (U, rows) in groups)

function _values(groups, ::Type{U}, name::String) where {U}
    rows = groups[U]
    return PF.get_values(rows)[findfirst(==(name), PF.get_names(rows)), :]
end

_value(groups, ::Type{U}, name::String) where {U} = only(_values(groups, U, name))

# A REF bus 1, a PQ bus 2 with a load, and a PV bus 3. The REF unit has limits (0, 5) and a
# Q range, unless `ref_units = false`.
function _small_system(; ref_units::Bool = true)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, 1.0)
    if ref_units
        _add_simple_thermal_standard!(
            sys,
            b1,
            0.5,
            0.0;
            name = "ref",
            p_max = 5.0,
            reactive_power_limits = (min = -5.0, max = 5.0),
        )
    end
    _add_simple_load!(sys, b2, 50.0, 10.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    return sys, b1, b2, b3
end

@testset "both outputs list every available machine, a condenser with zero active power" begin
    sys = _c_sys14()
    bus3 = get_component(ACBus, sys, "Bus 3")
    bus4 = get_component(ACBus, sys, "Bus 4")
    _add_simple_condenser!(sys, bus3, 0.1)
    _add_simple_thermal_standard!(sys, bus4, 0.1, 0.05; name = "pq_unit")
    offline = _add_simple_thermal_standard!(sys, bus3, 0.1, 0.0; name = "offline")
    set_available!(offline, false)
    data = _solved_data(ACPowerFlow(), sys)
    q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
    p_groups = PF.generator_output_rows(_GEN_P, data, sys)

    expected = Dict(
        ThermalStandard =>
            ["Bus1", "Bus2", "Bus3", "Bus6", "Bus8", "pq_unit"],
        SynchronousCondenser => ["condenser_3"],
    )
    @test _names_by_type(q_groups) == expected
    @test _names_by_type(p_groups) == expected
    @test _value(p_groups, SynchronousCondenser, "condenser_3") == 0.0

    @testset "a machine at a PQ bus writes its setpoints" begin
        @test _value(p_groups, ThermalStandard, "pq_unit") == 0.1
        @test _value(q_groups, ThermalStandard, "pq_unit") == 0.05
    end
end

@testset "a PV bus shares its solved Q among regulating machines less the fixed setpoints" begin
    for (with_fixed, Q_bus, expected) in (
        (true, 6.0, Dict("A" => 2.0, "A2" => 1.0, "B" => 3.0)),
        (false, 3.0, Dict("A" => 2.0, "A2" => 1.0)),
    )
        sys, _, _, b3 = _small_system()
        _add_simple_thermal_standard!(
            sys,
            b3,
            2.0,
            nothing;
            name = "A",
            p_max = 3.0,
            reactive_power_limits = (min = -10.0, max = 10.0),
        )
        _add_simple_thermal_standard!(
            sys,
            b3,
            1.0,
            nothing;
            name = "A2",
            p_max = 3.0,
            reactive_power_limits = (min = -10.0, max = 10.0),
        )
        if with_fixed
            _add_simple_thermal_standard!(
                sys,
                b3,
                1.0,
                3.0;
                name = "B",
                p_max = 3.0,
                reactive_power_limits = (min = 3.0, max = 3.0),
            )
        end
        data = PowerFlowData(ACPowerFlow(), sys)
        PF.get_bus_reactive_power_injections(data)[_row(data, sys, "bus_3"), 1] = Q_bus
        q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
        p_groups = PF.generator_output_rows(_GEN_P, data, sys)
        for (name, q) in expected
            @test isapprox(_value(q_groups, ThermalStandard, name), q; atol = 1e-12)
        end
        @test _value(p_groups, ThermalStandard, "A") == 2.0
        @test _value(p_groups, ThermalStandard, "A2") == 1.0
    end
end

@testset "a REF bus splits its P by participation factors, else by maximum active power" begin
    sys, b1, _, _ = _small_system(; ref_units = false)
    _add_simple_thermal_standard!(sys, b1, nothing, 0.0; name = "R1")
    _add_simple_thermal_standard!(sys, b1, nothing, 0.0; name = "R2", p_max = 3.0)
    _add_simple_thermal_standard!(
        sys,
        get_component(ACBus, sys, "bus_3"),
        0.2,
        0.0;
        name = "pv",
    )
    factors = Dict{Tuple{DataType, String}, Float64}(
        (ThermalStandard, "R1") => 2.0,
        (ThermalGen, "R2") => 1.0,
    )
    for (pf, expected) in (
        (ACPowerFlow(; generator_slack_participation_factors = factors), [0.8, 0.4]),
        (ACPowerFlow(), [0.3, 0.9]),
    )
        data = PowerFlowData(pf, sys)
        PF.get_bus_active_power_injections(data)[_row(data, sys, "bus_1"), 1] = 1.2
        p_groups = PF.generator_output_rows(_GEN_P, data, sys)
        @test isapprox(_value(p_groups, ThermalStandard, "R1"), expected[1]; atol = 1e-12)
        @test isapprox(_value(p_groups, ThermalStandard, "R2"), expected[2]; atol = 1e-12)
    end
end

@testset "a REF machine with a fixed Q and no P setpoint writes its share of the solved P" begin
    sys, b1, _, b3 = _small_system(; ref_units = false)
    _add_simple_thermal_standard!(sys, b1, 0.2, 0.0; name = "R")
    _add_simple_thermal_standard!(
        sys,
        b1,
        nothing,
        0.3;
        name = "F",
        reactive_power_limits = (min = 0.3, max = 0.3),
    )
    _add_simple_thermal_standard!(sys, b3, 0.2, 0.0; name = "pv")
    data = _solved_data(ACPowerFlow(), sys)
    row = _row(data, sys, "bus_1")
    P_bus = PF.get_bus_active_power_injections(data)[row, 1]
    Q_bus = PF.get_bus_reactive_power_injections(data)[row, 1]
    p_groups = PF.generator_output_rows(_GEN_P, data, sys)
    q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
    @test P_bus > 0.1
    @test isapprox(_value(p_groups, ThermalStandard, "F"), P_bus / 2; atol = 1e-12)
    @test isapprox(_value(p_groups, ThermalStandard, "R"), P_bus / 2; atol = 1e-12)
    @test _value(q_groups, ThermalStandard, "F") == 0.3
    @test isapprox(_value(q_groups, ThermalStandard, "R"), Q_bus - 0.3; atol = 1e-12)
end

@testset "a PV machine with a nonzero participation factor writes its share of the solved P" begin
    sys = _c_sys14()
    factors = Dict{Tuple{DataType, String}, Float64}(
        (ThermalStandard, "Bus1") => 1.0,
        (ThermalStandard, "Bus2") => 2.0,
    )
    data = _solved_data(ACPowerFlow(; generator_slack_participation_factors = factors), sys)
    p_groups = PF.generator_output_rows(_GEN_P, data, sys)
    p1 = _value(p_groups, ThermalStandard, "Bus1")
    p2 = _value(p_groups, ThermalStandard, "Bus2")
    @test isapprox(p2, _generation_from_voltages(data, _row(data, sys, "Bus 2"), 1);
        atol = 1e-5)
    @test !isapprox(p2, 0.4; atol = 1e-3)
    # The slack goes to Bus1 and Bus2 in the proportion 1:2 of their factors.
    @test isapprox(p2 - 0.4, 2 * (p1 - 2.0); atol = 1e-9)
    @test _value(p_groups, ThermalStandard, "Bus3") == 0.0
end

@testset "a participation factor that a time step adds makes that step's P a share" begin
    sys = _c_sys14()
    step_factors = [
        Dict{Tuple{DataType, String}, Float64}((ThermalStandard, "Bus1") => 1.0),
        Dict{Tuple{DataType, String}, Float64}(
            (ThermalStandard, "Bus1") => 1.0,
            (ThermalStandard, "Bus3") => 1.0,
        ),
    ]
    pf = ACPowerFlow(; time_steps = 2, generator_slack_participation_factors = step_factors)
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    @test solve_power_flow!(data)
    p3 = _values(PF.generator_output_rows(_GEN_P, data, sys), ThermalStandard, "Bus3")
    @test p3[1] ==
          get_active_power_setpoint(get_component(ThermalStandard, sys, "Bus3"), u"SU")
    @test isapprox(p3[2], _generation_from_voltages(data, _row(data, sys, "Bus 3"), 2);
        atol = 1e-5)
    @test !isapprox(p3[2], p3[1]; atol = 1e-3)
end

@testset "the machines of buses that a network reduction merged share the row's power" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "case11_network_reductions"))
    # A radial reduction merges leaf bus 8, a PQ bus, into PV bus 1.
    bus8 = only(b for b in get_components(ACBus, sys) if get_number(b) == 8)
    @test get_bustype(bus8) == ACBusTypes.PQ
    _add_simple_thermal_standard!(sys, bus8, 0.1, 0.05)
    pf =
        ACPolarPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    data = _solved_data(pf, sys)
    @test PNM.get_bus_reduction_map(PF.get_network_reduction_data(data))[1] == Set([8])
    q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
    p_groups = PF.generator_output_rows(_GEN_P, data, sys)
    merged = ["generator-1-1", "generator-1-2", "thermal_standard_8"]
    @test merged ⊆ PF.get_names(q_groups[ThermalStandard])
    @test _names_by_type(p_groups) == _names_by_type(q_groups)
    row = PF.get_bus_lookup(data)[1]
    @test isapprox(
        sum(_value(q_groups, ThermalStandard, name) for name in merged),
        PF.get_bus_reactive_power_injections(data)[row, 1];
        atol = 1e-9,
    )
    @test _value(p_groups, ThermalStandard, "thermal_standard_8") == 0.1
end

@testset "the Q residual of a REF bus of fixed units goes to the first unit by type and name" begin
    # The passes swap both the insertion order and the setpoints, so only the name decides
    # which unit takes the residual.
    for units in ((("alpha", 0.1), ("zeta", 0.2)), (("zeta", 0.1), ("alpha", 0.2)))
        sys, b1, _, b3 = _small_system(; ref_units = false)
        for (name, q) in units
            _add_simple_thermal_standard!(
                sys,
                b1,
                0.3,
                q;
                name = name,
                reactive_power_limits = (min = q, max = q),
            )
        end
        zeta_q = Dict(units)["zeta"]
        _add_simple_thermal_standard!(sys, b3, 0.2, 0.0; name = "pv")
        data = _solved_data(ACPowerFlow(), sys)
        Q_bus = PF.get_bus_reactive_power_injections(data)[_row(data, sys, "bus_1"), 1]
        @test !isapprox(Q_bus, 0.3; atol = 1e-3)
        q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
        @test isapprox(
            _value(q_groups, ThermalStandard, "alpha"),
            Q_bus - zeta_q;
            atol = 1e-9,
        )
        @test _value(q_groups, ThermalStandard, "zeta") == zeta_q

        PF.update_system!(sys, data)
        alpha = get_component(ThermalStandard, sys, "alpha")
        zeta = get_component(ThermalStandard, sys, "zeta")
        @test isapprox(
            get_reactive_power_setpoint(alpha, u"SU"),
            Q_bus - zeta_q;
            atol = 1e-9,
        )
        @test get_reactive_power_setpoint(zeta, u"SU") == zeta_q
    end
end

@testset "generator rows need one start bus type per row" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(), sys)
    start = PF.initial_bus_types(data)[1:(end - 1)]
    @test_throws r"one start bus type per bus row .* \(14\); got 13" PF.generator_output_rows(
        _GEN_P, data, sys, start)
end

@testset "rows of DC data and of data before a solve" begin
    sys = _c_sys14()
    ac_names = _names_by_type(
        PF.generator_output_rows(_GEN_P, PowerFlowData(ACPowerFlow(), sys), sys),
    )
    # A DC power flow is lossless, so the REF unit supplies the loads less the other units.
    swing = get_component(ThermalStandard, sys, "Bus1")
    lossless_swing =
        sum(get_active_power(l, u"SU") for l in get_components(PowerLoad, sys)) - sum(
            get_active_power_setpoint(g, u"SU") for
            g in get_components(ThermalStandard, sys) if get_name(g) != "Bus1"
        )
    @test !isapprox(lossless_swing, get_active_power_setpoint(swing, u"SU"); atol = 1e-3)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        solve_power_flow!(data)
        p_groups = PF.generator_output_rows(_GEN_P, data, sys)
        @test _names_by_type(p_groups) == ac_names
        @test isapprox(_value(p_groups, ThermalStandard, "Bus1"), lossless_swing;
            atol = 1e-9)
        @test _value(p_groups, ThermalStandard, "Bus2") == 0.4
        @test_throws r"DC power flow" PF.generator_output_rows(_GEN_Q, data, sys)
    end
    # Before a solve, every machine of c_sys14 is alone at its bus, so each row holds the
    # setpoint that the machine contributes to the start injection.
    unsolved = PowerFlowData(ACPowerFlow(), sys)
    p_groups = PF.generator_output_rows(_GEN_P, unsolved, sys)
    q_groups = PF.generator_output_rows(_GEN_Q, unsolved, sys)
    for gen in get_components(ThermalStandard, sys)
        name = get_name(gen)
        @test _value(p_groups, ThermalStandard, name) ==
              get_active_power_setpoint(gen, u"SU")
        @test _value(q_groups, ThermalStandard, name) ==
              get_reactive_power_setpoint(gen, u"SU")
    end
end

@testset "a REF bus splits P with the supplied power of a converter without an order" begin
    sys = _build_mtdc_system()
    ref = only(get_components(b -> get_bustype(b) == ACBusTypes.REF, ACBus, sys))
    ic1 = get_component(InterconnectingConverter, sys, "ic1")
    set_bus!(ic1, ref)
    data = PowerFlowData(DCPowerFlow(), sys)
    PF.add_active_power!(data, ic1, [-0.15])
    PF.add_active_power!(data, ic1, [-0.05])
    solve_power_flow!(data)
    row = PF.get_bus_lookup(data)[get_number(ref)]
    at_ref = [
        (typeof(d), get_name(d)) for
        d in get_available_components(PF._is_listed_machine, StaticInjection, sys) if
        get_bus(d) == ref
    ]
    groups = PF.generator_output_rows(_GEN_P, data, sys)
    machines = sum(_value(groups, T, name) for (T, name) in at_ref)
    @test isapprox(
        machines - 0.2, PF.get_bus_active_power_injections(data)[row, 1]; atol = 1e-9)
end

@testset "the Q split does not need a power factor" begin
    sys = _c_sys14()
    unit = _add_simple_renewable_non_dispatch!(sys, get_bus(sys, 2), 0.1, nothing)
    set_power_factor_setpoint!(unit, nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    groups = PF.generator_output_rows(_GEN_Q, data, sys)
    total =
        _value(groups, ThermalStandard, "Bus2") +
        _value(groups, RenewableNonDispatch, get_name(unit))
    row = PF.get_bus_lookup(data)[2]
    @test isapprox(total, PF.get_bus_reactive_power_injections(data)[row, 1]; atol = 1e-9)
end

@testset "the Q split accepts a machine that absorbs active power beside one that supplies it" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.02)
    _add_simple_source!(sys, b1)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1)
    _add_simple_thermal_standard!(sys, b2, 0.4, nothing; name = "supplies")
    _add_simple_thermal_standard!(sys, b2, -0.1, nothing; name = "absorbs")
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    row = PF.get_bus_lookup(data)[2]
    Q_bus = PF.get_bus_reactive_power_injections(data)[row, 1]
    groups = PF.generator_output_rows(_GEN_Q, data, sys)
    @test isapprox(_value(groups, ThermalStandard, "supplies"), 0.8 * Q_bus; atol = 1e-9)
    @test isapprox(_value(groups, ThermalStandard, "absorbs"), 0.2 * Q_bus; atol = 1e-9)
    @test isdir(write_outputs(joinpath(mktempdir(), "artifact"), data, sys))
end

@testset "write_outputs writes the power that a caller supplied for a null P" begin
    for pf in (ACPowerFlow(; time_steps = 2), DCPowerFlow(; time_steps = 2))
        sys = _c_sys14()
        gen = get_component(ThermalStandard, sys, "Bus6")
        set_active_power_setpoint!(gen, nothing)
        data = PowerFlowData(pf, sys)
        PF.add_active_power!(data, gen, [0.2, 0.1])
        solve_power_flow!(data)
        rows = PF.generator_output_rows(_GEN_P, data, sys)[ThermalStandard]
        i = findfirst(==("Bus6"), PF.get_names(rows))
        @test PF.get_values(rows)[i, :] == [0.2, 0.1]
        @test isdir(write_outputs(joinpath(mktempdir(), "artifact"), data, sys))
        # Other changes of the injections after the build are still an error.
        data.bus_active_power_injections[PF.get_bus_lookup(data)[6], 1] += 0.05
        @test_throws ArgumentError PF.generator_output_rows(_GEN_P, data, sys)
    end
end

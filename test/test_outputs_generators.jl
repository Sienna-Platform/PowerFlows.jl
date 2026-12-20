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

# The sum of the listed values of the devices at each row of `data`.
function _row_sums(groups, data, sys)
    sums = zeros(length(PF.get_bus_lookup(data)), length(PF.get_time_step_map(data)))
    for (U, rows) in groups
        for (i, name) in enumerate(PF.get_names(rows))
            bus = get_bus(get_component(U, sys, name))
            sums[PF.get_bus_lookup(data)[get_number(bus)], :] .+= PF.get_values(rows)[i, :]
        end
    end
    return sums
end

# Generation at row `ix` from the solved voltages: the injection Re(V conj(Y V)) plus the bus
# withdrawals.
function _generation_from_voltages(data, ix::Int, t::Int)
    V = PF.get_bus_magnitude(data)[:, t] .* cis.(PF.get_bus_angles(data)[:, t])
    Y = ComplexF64.(PNM.get_data(PF.get_power_network_matrix(data)))
    return real(V[ix] * conj((Y * V)[ix])) +
           PF.get_bus_active_power_total_withdrawals(data, ix, t)
end

function _add_machine!(
    sys::System,
    bus::ACBus,
    name::String;
    p::Union{Nothing, Float64},
    q::Union{Nothing, Float64},
    p_max::Float64,
    q_limits::NamedTuple{(:min, :max), Tuple{Float64, Float64}},
)
    gen = ThermalStandard(;
        name = name,
        available = true,
        status = OperationalStates.ONLINE,
        bus = bus,
        active_power_setpoint = p,
        reactive_power_setpoint = q,
        rating = 10.0,
        active_power_limits = (min = 0.0, max = p_max),
        reactive_power_limits = q_limits,
        ramp_limits = nothing,
        operation_cost = ThermalGenerationCost(nothing),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, gen)
    return gen
end

# A REF bus 1, a PQ bus 2 with a load, and a PV bus 3. The REF unit has limits (0, 5) and a
# Q range, unless `ref_units = false`.
function _small_system(; ref_units::Bool = true)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, 1.0)
    if ref_units
        _add_machine!(sys, b1, "ref"; p = 0.5, q = 0.0, p_max = 5.0,
            q_limits = (min = -5.0, max = 5.0))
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
    add_component!(
        sys,
        SynchronousCondenser(;
            name = "condenser_3",
            available = true,
            bus = bus3,
            reactive_power_setpoint = 0.1,
            rating = 1.0,
            reactive_power_limits = (min = -0.5, max = 0.5),
            base_power = 100.0,
            input_basis = u"CU",
        ),
    )
    _add_machine!(sys, bus4, "pq_unit"; p = 0.1, q = 0.05, p_max = 1.0,
        q_limits = (min = -1.0, max = 1.0))
    offline = _add_machine!(sys, bus3, "offline"; p = 0.1, q = 0.0, p_max = 1.0,
        q_limits = (min = -1.0, max = 1.0))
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
        _add_machine!(sys, b3, "A"; p = 2.0, q = nothing, p_max = 3.0,
            q_limits = (min = -10.0, max = 10.0))
        _add_machine!(sys, b3, "A2"; p = 1.0, q = nothing, p_max = 3.0,
            q_limits = (min = -10.0, max = 10.0))
        if with_fixed
            _add_machine!(sys, b3, "B"; p = 1.0, q = 3.0, p_max = 3.0,
                q_limits = (min = 3.0, max = 3.0))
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
    _add_machine!(sys, b1, "R1"; p = nothing, q = 0.0, p_max = 1.0,
        q_limits = (min = -1.0, max = 1.0))
    _add_machine!(sys, b1, "R2"; p = nothing, q = 0.0, p_max = 3.0,
        q_limits = (min = -1.0, max = 1.0))
    _add_machine!(sys, get_component(ACBus, sys, "bus_3"), "pv"; p = 0.2, q = 0.0,
        p_max = 1.0, q_limits = (min = -1.0, max = 1.0))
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
    _add_machine!(sys, b1, "R"; p = 0.2, q = 0.0, p_max = 1.0,
        q_limits = (min = -1.0, max = 1.0))
    _add_machine!(sys, b1, "F"; p = nothing, q = 0.3, p_max = 1.0,
        q_limits = (min = 0.3, max = 0.3))
    _add_machine!(sys, b3, "pv"; p = 0.2, q = 0.0, p_max = 1.0,
        q_limits = (min = -1.0, max = 1.0))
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
            _add_machine!(sys, b1, name; p = 0.3, q = q, p_max = 1.0,
                q_limits = (min = q, max = q))
        end
        zeta_q = Dict(units)["zeta"]
        _add_machine!(sys, b3, "pv"; p = 0.2, q = 0.0, p_max = 1.0,
            q_limits = (min = -1.0, max = 1.0))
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
    start = PF.initial_bus_types(data, sys)[1:(end - 1)]
    @test_throws r"one start bus type per bus row .* \(14\); got 13" PF.generator_output_rows(
        _GEN_P, data, sys, start)
end

@testset "an enforced area slack writes its share of the solved P" begin
    sys = _three_area_transfer_fixture(; slack_area3 = true)
    data = _solved_data(
        ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; net_interchange_control = true),
        sys,
    )
    @test !isempty(PF.get_area_interchange_data(data).pristine_areas)
    p_sums = _row_sums(PF.generator_output_rows(_GEN_P, data, sys), data, sys)
    for bus_name in ("Bus 6", "Bus 9")
        row = _row(data, sys, bus_name)
        @test isapprox(p_sums[row, 1], _generation_from_voltages(data, row, 1); atol = 1e-5)
        @test !isapprox(p_sums[row, 1], PF.get_bus_active_power_injections(data)[row, 1];
            atol = 1e-3)
    end
end

@testset "a bus that a Q-limit check switched to PQ writes the clamped Q" begin
    sys = _c_sys14()
    data = _solved_data(ACPowerFlow(; check_reactive_power_limits = true), sys)
    row = _row(data, sys, "Bus 8")
    @test PF.get_bus_type(data)[row, 1] == ACBusTypes.PQ
    q = _value(PF.generator_output_rows(_GEN_Q, data, sys), ThermalStandard, "Bus8")
    @test isapprox(q, 0.24; atol = 1e-9)
    @test !iszero(q)
end

@testset "a PV bus holding only fixed Sources writes rows that sum to the solved Q" begin
    sys, _, _, b3 = _small_system()
    _add_simple_source!(sys, b3, 0.1, 0.05)
    _add_simple_source!(sys, b3, 0.1, 0.02)
    for source in get_components(Source, sys)
        @test get_reactive_power_limits(source, u"SU") == (min = 0.0, max = 0.0)
    end
    data = _solved_data(ACPowerFlow(), sys)
    row = _row(data, sys, "bus_3")
    Q_bus = PF.get_bus_reactive_power_injections(data)[row, 1]
    @test !isapprox(Q_bus, 0.07; atol = 1e-3)
    q_groups = PF.generator_output_rows(_GEN_Q, data, sys)
    @test isapprox(sum(PF.get_values(q_groups[Source])), Q_bus; atol = 1e-9)
end

@testset "on c_sys14 the machine Q at each PV and REF bus sums to the solved bus Q" begin
    sys = _c_sys14()
    data = _solved_data(ACPowerFlow(), sys)
    q_sums = _row_sums(PF.generator_output_rows(_GEN_Q, data, sys), data, sys)
    for bus_name in ("Bus 1", "Bus 2", "Bus 3", "Bus 6", "Bus 8")
        row = _row(data, sys, bus_name)
        @test isapprox(q_sums[row, 1], PF.get_bus_reactive_power_injections(data)[row, 1];
            atol = 1e-9)
    end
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

@testset "rows of a time step that did not converge hold NaN" begin
    sys = _c_sys14()
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 10.0
    PF.get_bus_reactive_power_withdrawals(data)[:, 2] .*= 10.0
    @test_logs(
        (:error, r"did not converge in"),
        match_mode = :any,
        min_level = Logging.Error,
        solve_power_flow!(data)
    )
    @test PF.get_converged(data) == [true, false]
    for T in (_GEN_P, _GEN_Q)
        for rows in values(PF.generator_output_rows(T, data, sys))
            @test all(isfinite, PF.get_values(rows)[:, 1])
            @test all(isnan, PF.get_values(rows)[:, 2])
        end
    end
end

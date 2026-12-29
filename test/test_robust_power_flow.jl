@testset "test robust homotopy power flow" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    sys2 = deepcopy(sys)
    pf_hom = ACPowerFlow{PF.RobustHomotopyPowerFlow}()
    data_hom = PowerFlowData(pf_hom, sys)
    # infologger = ConsoleLogger(stderr, Logging.Info)
    # with_logger(infologger) do; solve_power_flow!(data_hom; pf = pf_hom); end;
    solve_power_flow!(data_hom; pf = pf_hom)

    pf_nr = ACPowerFlow()
    data_nr = PowerFlowData(pf_nr, sys2)
    solve_power_flow!(data_nr; pf = pf_nr)
    @test isapprox(data_nr.bus_angles, data_hom.bus_angles; atol = 1e-4)
    @test isapprox(data_nr.bus_magnitude, data_hom.bus_magnitude; atol = 1e-6)
end

# Build the case5_2_lcc HVDC system, optionally flipping every LCC's transfer
# setpoint negative so the P-setpoint is metered at the inverter
# (`setpoint_at_rectifier = false`). The inverter case exercises the
# side-aware branch of both the LCC Jacobian and the homotopy Hessian.
function _case5_lcc_system(; setpoint_at_inverter::Bool = false)
    raw_path = joinpath(TEST_DATA_DIR, "case5_2_lcc.raw")
    sys = system_from_openapi(PFP.PowerModelsData(raw_path); runchecks = false)
    if setpoint_at_inverter
        for lcc in get_components(PSY.TwoTerminalLCCLine, sys)
            set_power_transfer_setpoint!(
                lcc,
                (-abs(get_power_transfer_setpoint(lcc, u"CU"))) * u"CU",
            )
        end
    end
    return sys
end

@testset "RobustHomotopy on LCC HVDC system: matches NR ($(label))" for (
    label,
    setpoint_at_inverter,
) in (
    ("setpoint at rectifier", false),
    ("setpoint at inverter", true),
)
    sys = _case5_lcc_system(; setpoint_at_inverter)
    sys2 = deepcopy(sys)
    pf_hom = ACPowerFlow{PF.RobustHomotopyPowerFlow}()
    data_hom = PowerFlowData(pf_hom, sys)
    solve_power_flow!(data_hom; pf = pf_hom)
    @test all(data_hom.converged)
    # Confirm the parametrization actually toggles the setpoint side.
    @test all(data_hom.lcc.setpoint_at_rectifier .== !setpoint_at_inverter)

    pf_nr = ACPowerFlow()
    data_nr = PowerFlowData(pf_nr, sys2)
    solve_power_flow!(data_nr; pf = pf_nr)
    @test all(data_nr.converged)

    @test isapprox(data_nr.bus_angles, data_hom.bus_angles; atol = 1e-4)
    @test isapprox(data_nr.bus_magnitude, data_hom.bus_magnitude; atol = 1e-6)
    @test isapprox(data_nr.lcc.rectifier.tap, data_hom.lcc.rectifier.tap; atol = 1e-4)
    @test isapprox(data_nr.lcc.inverter.tap, data_hom.lcc.inverter.tap; atol = 1e-4)
    @test isapprox(
        data_nr.lcc.rectifier.thyristor_angle,
        data_hom.lcc.rectifier.thyristor_angle;
        atol = 1e-4,
    )
    @test isapprox(
        data_nr.lcc.inverter.thyristor_angle,
        data_hom.lcc.inverter.thyristor_angle;
        atol = 1e-4,
    )
end

@testset "test robust homotopy power flow with headroom-proportional slack" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    sys2 = deepcopy(sys)
    pf_hom = ACPowerFlow{PF.RobustHomotopyPowerFlow}(;
        distribute_slack_proportional_to_headroom = true,
    )
    data_hom = PowerFlowData(pf_hom, sys)
    solve_power_flow!(data_hom; pf = pf_hom)

    pf_nr = ACPowerFlow(; distribute_slack_proportional_to_headroom = true)
    data_nr = PowerFlowData(pf_nr, sys2)
    solve_power_flow!(data_nr; pf = pf_nr)
    @test isapprox(data_nr.bus_angles, data_hom.bus_angles; atol = 1e-4)
    @test isapprox(data_nr.bus_magnitude, data_hom.bus_magnitude; atol = 1e-6)
end

@testset "flat-start stages: DC warm start on a cold start, GA before the DC angles" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    count_logs(logs, pattern) = count(l -> occursin(pattern, string(l.message)), logs)
    function solve_logged!(data, pf)
        return Test.collect_test_logs(; min_level = Logging.Debug) do
            return solve_power_flow!(data; pf = pf)
        end
    end
    function flat_data(pf)
        data = PowerFlowData(pf, sys)
        data.bus_angles .= 0.0
        return data
    end
    dc_taken = "DC power flow angles"
    ga_ran = "Generalized-admittance flat start:"

    # The flat start's residual is below the LARGE_RESIDUAL gate, so only flatness triggers DC.
    pf_default = ACPowerFlow()
    data = flat_data(pf_default)
    residual = PF.ACPowerFlowResidual(data, 1)
    residual(data, PF.calculate_x0(data, 1), 1)
    @test PF._is_flat_start(residual, data, 1)
    @test !PF._large_residual(residual)
    logs, ok = solve_logged!(data, pf_default)
    @test ok
    @test count_logs(logs, dc_taken) == 1
    residual(data, PF.calculate_x0(data, 1), 1)
    @test !PF._is_flat_start(residual, data, 1)
    # Zeroed angles with the REF kept at a case-file angle are flat too.
    data_ref = flat_data(pf_default)
    ref = findfirst(==(PSY.ACBusTypes.REF), data_ref.bus_type[:, 1])
    data_ref.bus_angles[ref, 1] = 0.3
    residual_ref = PF.ACPowerFlowResidual(data_ref, 1)
    residual_ref(data_ref, PF.calculate_x0(data_ref, 1), 1)
    @test PF._is_flat_start(residual_ref, data_ref, 1)

    # Without the stored factor, a cold start still takes the DC angles: it factors the ABA for
    # that solve.
    pf_off = ACPowerFlow(; dc_warm_start = false)
    data_off = flat_data(pf_off)
    @test isnothing(PF.get_aux_network_matrix(data_off))
    logs, ok = solve_logged!(data_off, pf_off)
    @test ok
    @test count_logs(logs, dc_taken) == 1
    @test isapprox(data.bus_magnitude, data_off.bus_magnitude; atol = 1e-8)
    @test isapprox(data.bus_angles, data_off.bus_angles; atol = 1e-8)

    # A `flat_start_stage` implies the DC warm start. GA runs once, from the DC angles.
    pf_ga_only =
        ACPowerFlow(; dc_warm_start = false, flat_start_stage = PF.FlatStartStage.GA)
    @test PF.get_dc_warm_start(pf_ga_only)
    logs, ok = solve_logged!(flat_data(pf_ga_only), pf_ga_only)
    @test ok
    @test count_logs(logs, ga_ran) == 1
    @test count_logs(logs, "DC power flow angles: cold start") == 1

    # `converged` is read as of entry, so a first multi-period solve starts every step flat.
    pf_ga = ACPowerFlow(; flat_start_stage = PF.FlatStartStage.GA, time_steps = 3)
    data_ts = flat_data(pf_ga)
    data_ts.bus_active_power_withdrawals[:, 2:3] .*= 1.05
    logs, ok = solve_logged!(data_ts, pf_ga)
    @test ok
    @test count_logs(logs, ga_ran) == 3

    # A re-solve warm-starts every step from a converged earlier one: no GA.
    data_ts.bus_active_power_withdrawals .*= 1.02
    logs, ok = solve_logged!(data_ts, pf_ga)
    @test ok
    @test count_logs(logs, ga_ran) == 0

    # A solved, non-flat start with no converged earlier step (a re-solve) skips GA too.
    fill!(data_ts.converged, false)
    data_ts.bus_active_power_withdrawals .*= 1.05
    residual = PF.ACPowerFlowResidual(data_ts, 1)
    residual(data_ts, PF.calculate_x0(data_ts, 1), 1)
    @test norm(residual.Rv, Inf) > PF.get_solution_parameters(pf_ga).handoff_tol
    logs, ok = solve_logged!(data_ts, pf_ga)
    @test ok
    @test count_logs(logs, ga_ran) == 0
end

# A series capacitor in a loop between two REF buses. The DC angles are wrong by more than 90° on
# some buses, and GA is right: no branch has an angle above 90°, so no block turns.
@testset "GA start: wrong DC angles do not turn a correct GA solution" begin
    sys = System(100.0)
    types = (ACBusTypes.REF, ACBusTypes.PV, ACBusTypes.PQ, ACBusTypes.PQ, ACBusTypes.REF,
        ACBusTypes.PV)
    vm = (1.074, 1.058, 1.0, 1.0, 1.028, 1.041)
    buses = [_add_simple_bus!(sys, i, types[i], 230, vm[i]) for i in 1:6]
    foreach(i -> _add_simple_source!(sys, buses[i], 0.0, 0.0), (1, 2, 5, 6))
    for (f, t, r, x) in ((1, 2, 0.0014, 0.0442), (2, 3, 0.0018, 0.0231),
        (1, 4, 0.0044, 0.1648), (2, 4, 0.0136, 0.2218), (3, 4, 0.0016, -0.1067),
        (4, 5, 0.0078, 0.2053), (4, 6, 0.0019, 0.0751))
        _add_simple_line!(sys, buses[f], buses[t], r, x, 0.0)
    end
    data = PowerFlowData(ACPowerFlow(; flat_start_stage = PF.FlatStartStage.GA), sys)
    for (bus, p_gen, p_load, q_load) in ((2, 0.0, 0.11, -0.01), (3, 0.38, 0.19, 0.14),
        (4, 0.35, 0.0, -0.08), (5, 0.0, 0.55, 0.28))
        row = _row(data, bus)
        data.bus_active_power_injections[row, 1] = p_gen
        data.bus_active_power_withdrawals[row, 1] = p_load
        data.bus_reactive_power_withdrawals[row, 1] = q_load
    end
    @test solve_power_flow!(data)
    @test data.bus_magnitude[[_row(data, 3), _row(data, 4)], 1] ≈ [1.077, 1.096] atol = 1e-3
end

@testset "GA start: without a PQ bus the DC start stays" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.3, 0.0)
    data = PowerFlowData(ACPowerFlow(; flat_start_stage = PF.FlatStartStage.GA), sys)
    data.bus_active_power_injections[_row(data, 2), 1] = 2.0
    @test solve_power_flow!(data)
    @test data.bus_angles[_row(data, 2), 1] ≈ asin(0.6) atol = 1e-6
end

@testset "a start with a non-finite or zero |V| throws" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow),
        vm in (NaN, 0.0)

        data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(), sys)
        # The polar solve takes the magnitude of a PV bus from its setpoint, so use a PQ bus.
        row = findfirst(==(ACBusTypes.PQ), data.bus_type[:, 1])
        data.bus_magnitude[row, 1] = vm
        @test_throws ArgumentError solve_power_flow!(data)
    end
end

# REF bus 1 and PQ bus 2: with one non-REF bus, every start of this system looks flat.
function _two_bus_warm_start_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1)
    _add_simple_load!(sys, b2, 40.0, 10.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1)
    return sys
end

@testset "a start that meets the tolerance is not replaced ($(nameof(F)))" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow,
)
    data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(), _two_bus_warm_start_system())
    @test solve_power_flow!(data)
    vm, va = copy(data.bus_magnitude), copy(data.bus_angles)
    data.converged .= false
    @test solve_power_flow!(data)
    @test data.iterations == [0]
    @test isapprox(data.bus_magnitude, vm; atol = 1e-12)
    @test isapprox(data.bus_angles, va; atol = 1e-12)
end

@testset "a point that is not flat keeps its start when the residual gets worse" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    # A large residual at one bus, from a start that is the solution elsewhere.
    row = PF.get_bus_lookup(data)[14]
    data.converged .= false
    data.bus_active_power_withdrawals[row, 1] += 400.0
    residual = PF.ACPowerFlowResidual(data, 1)
    x0 = PF.calculate_x0(data, 1)
    residual(data, x0, 1)
    @test PF._large_residual(residual)
    @test !PF._is_flat_start(residual, data, 1)
    before = sum(abs, residual.Rv)
    PF._dc_warm_start!(x0, pf, data, residual, 1, nothing)
    residual(data, x0, 1)
    @test sum(abs, residual.Rv) <= before
end

@testset "a loose handoff_tol does not skip the DC angles without GA" begin
    pf = ACPowerFlow(; solution_parameters = SolutionParameters(; handoff_tol = 1.0e3))
    data = PowerFlowData(
        pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    @test_logs (:info, r"DC power flow angles: cold start") match_mode = :any min_level =
        Logging.Info solve_power_flow!(data)
end

@testset "a start with an invalid voltage magnitude is an error" begin
    for vm in (NaN, Inf, 0.0)
        data = PowerFlowData(ACPowerFlow(), _two_bus_warm_start_system())
        data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] = vm
        @test_throws r"no usable start: bus 2" solve_power_flow!(data)
    end
end

@testset "a network with only REF buses solves for the power of each bus" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.02)
    _add_simple_source!(sys, b1)
    _add_simple_load!(sys, b1, 40.0, 10.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    @test isapprox(data.bus_active_power_injections[1, 1], 0.4; atol = 1e-9)
    @test isapprox(data.bus_reactive_power_injections[1, 1], 0.1; atol = 1e-9)
end

@testset "the DC start counts constant-current and constant-impedance loads" begin
    function dc_start_angles(; kwargs...)
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
        _add_simple_zip_load!(sys, b2; kwargs...)
        data = PowerFlowData(ACPowerFlow(), sys)
        @test PF._dc_power_flow_fallback!(data, 1)
        return data.bus_angles[:, 1]
    end
    expected = dc_start_angles(; constant_power_active_power = 60.0)
    @test minimum(expected) < -0.05
    @test dc_start_angles(; constant_current_active_power = 60.0) ≈ expected
    @test dc_start_angles(; constant_impedance_active_power = 60.0) ≈ expected
end

@testset "the DC start adds a schedule surplus to the loads" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.5, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.1, 0.0)
    _add_simple_load!(sys, b3, 100.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 1.0, 0.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    row = PF.get_bus_lookup(data)
    for (p_gen, θ_3) in ((1.2, -0.12), (0.7, -0.15 - 0.1))
        data.bus_active_power_injections[row[2], 1] = p_gen
        @test PF._dc_power_flow_fallback!(data, 1)
        θ = data.bus_angles[:, 1]
        @test θ[row[3]] ≈ θ_3 atol = 1e-9
    end
end

# The REF bus takes the export of bus 2. The small load at bus 3 must not take it in the DC start.
@testset "the DC start leaves an export to the REF bus" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.05, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.3, 0.0)
    _add_simple_load!(sys, b3, 20.0, 4.0)
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow), p_gen in (3.0, 5.0)
        data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(), sys)
        data.bus_active_power_injections[_row(data, 2), 1] = p_gen
        @test solve_power_flow!(data)
        @test data.bus_magnitude[_row(data, 3), 1] ≈ 0.986 atol = 1e-3
    end
end

# Each DC line carries 0.5 pu from bus 2 to bus 3. The LCC line has no DC resistance.
_add_dc_line!(sys, b2, b3, ::Type{TwoTerminalLCCLine}) =
    _add_simple_lcc!(sys, b2, b3, 0.0, 0.05, 0.08)

function _add_dc_line!(sys, b2, b3, ::Type{TwoTerminalVSCLine})
    vsc = TwoTerminalVSCLine(;
        name = "vsc",
        available = true,
        arc = Arc(b2, b3),
        rating = 1.0,
        g = 1 / 32, # 50 pu on 400 kV and 100 MVA
        rated_dc_voltage = 400.0,
        reactive_power_setpoint_from = 0.0,
        dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_voltage_setpoint_from = 1.0,
        power_factor_setpoint_from = 1.0,
        reactive_power_setpoint_to = 0.0,
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_power_setpoint_to = 0.5,
        power_factor_setpoint_to = 1.0, input_basis = u"CU",
    )
    add_component!(sys, vsc)
    return vsc
end

# Active power that each converter takes from bus 2 and gives to bus 3.
_dc_line_powers(::Type{TwoTerminalLCCLine}) = (0.5, 0.5)
# The DC line loses power: v (the far DC voltage) solves v * 50 * (1 - v) = 0.5.
_dc_line_powers(::Type{TwoTerminalVSCLine}) = (50 * (1 - (1 + sqrt(0.96)) / 2), 0.5)

@testset "the DC start includes the power of a $(nameof(L))" for L in (
    TwoTerminalLCCLine, TwoTerminalVSCLine,
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.1, 0.0)
    _add_simple_line!(sys, b1, b3, 0.0, 0.2, 0.0)
    _add_simple_load!(sys, b2, 20.0, 0.0)
    _add_simple_load!(sys, b3, 30.0, 0.0)
    _add_dc_line!(sys, b2, b3, L)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test PF._dc_power_flow_fallback!(data, 1)
    p_from, p_to = _dc_line_powers(L)
    B = [10.0 0.0; 0.0 5.0]
    θ = B \ [-0.2 - p_from, -0.3 + p_to]
    rows = [_row(data, 2), _row(data, 3)]
    @test data.bus_angles[rows, 1] ≈ θ atol = 1e-9
end

@testset "GA start: a flipped block turns back to the DC angles" begin
    sys = PSB.build_system(PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    x = PF.calculate_x0(data, 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    residual(data, x, 1)
    θ = copy(residual.bus_state.θ)
    row = PF.get_bus_lookup(data)
    # Buses 6 and 9 to 14 hang on the transformers at buses 4 and 5.
    block = [row[b] for b in (6, 9, 10, 11, 12, 13, 14)]
    x_flipped = copy(x)
    x_flipped[2 .* block] .+= π
    residual(data, x_flipped, 1)
    @test PF._turn_flipped_blocks!(x_flipped, data, residual, θ, 1) == 1
    @test cis.(x_flipped[2 .* block]) ≈ cis.(x[2 .* block]) atol = 1e-9
    residual(data, x, 1)
    @test PF._turn_flipped_blocks!(copy(x), data, residual, θ, 1) == 0
end

# A series capacitor (x < 0) joins the REF bus to the rest. From DC angles with no flow on the
# capacitor, GA puts that block on the wrong side.
@testset "GA start: the solve turns a flipped block back" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 0.95)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.1)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.1)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, -0.13)
    _add_simple_line!(sys, b2, b3, 0.0, 0.03)
    _add_simple_line!(sys, b3, b4, 0.0, 0.08)
    pf = ACPowerFlow(; flat_start_stage = PF.FlatStartStage.GA)
    data = PowerFlowData(pf, sys)
    rows = [_row(data, i) for i in 2:4]
    data.bus_active_power_injections[rows[2], 1] = 2.0
    data.bus_active_power_withdrawals[rows[3], 1] = 0.6
    data.bus_reactive_power_withdrawals[rows[3], 1] = -0.4
    residual = PF.ACPowerFlowResidual(data, 1)
    x0 = PF._enhanced_flat_start(PF.calculate_x0(data, 1), data, residual, 1)
    x0[2 .* rows] .= deg2rad.([0.0, -3.4, -12.6])
    residual(data, x0, 1)
    @test_logs (:info, r"turned 1 block") match_mode = :any min_level = Logging.Info PF._ga_start!(
        x0, pf, data, residual, 1)
    # The angle across the capacitor is near -0.13 * 1.4 rad, not that angle minus pi.
    @test all(θ -> -0.25 < θ < -0.1, x0[2 .* rows])
end

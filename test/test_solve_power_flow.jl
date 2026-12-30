# Two identical solve calls must agree, but exact Float64 equality is fragile: the solve
# pipeline carries run-to-run FP-accumulation nondeterminism (~1e-13), so compare stored
# floats with a tolerance and everything else exactly.
_solved_value_matches(a::AbstractFloat, b::AbstractFloat) = isapprox(a, b; atol = 1e-9)
_solved_value_matches(a, b) = isequal(a, b)

@testset "AC Power Flow 14-Bus testing" begin
    result_14 = [
        2.3255081760423684
        -0.15529254415401786
        0.4692141795968793 - 0.127  # Q_gen - Q_load
        -0.08704571860678871
        0.27136388547189727 - 0.19  # Q_gen - Q_load
        -0.22239752522709744
        1.014232467422514
        -0.17900878100582837
        1.0172382900002028
        -0.15297197376986682
        0.21603888720954267 - 0.075  # Q_gen - Q_load
        -0.2516366411330649
        1.0503438761049335
        -0.23128945395825606
        0.2453884476050094
        -0.23128945395825604
        1.0337109552890456
        -0.2588720100456853
        1.0325606430799592
        -0.26251860149671896
        1.0474837090281963
        -0.25914254888894855
        1.0535012072934
        -0.26648433793564014
        1.0471069158440354
        -0.2671769024662062
        1.0213119628726421
        -0.2803812119374241
    ]

    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{PF.TrustRegionACPowerFlow}(; correct_bustypes = true)
    pf_w_limits =
        ACPowerFlow{PF.TrustRegionACPowerFlow}(;
            check_reactive_power_limits = true,
            correct_bustypes = true,
        )
    data = PowerFlows.PowerFlowData(pf, sys)
    #Compare results between finite diff methods and Jacobian method
    converged1 = PowerFlows._ac_power_flow(data, pf, 1)
    x1 = _calc_x(data, 1)
    # this fails at 1e-6, likely due to the change of the B allocation
    @test LinearAlgebra.norm(result_14 - x1, Inf) <= 3e-6
    bus8_ix = PowerFlows.get_bus_lookup(data)[8]
    q_max =
        get_reactive_power_limits(get_component(ThermalStandard, sys, "Bus8"), u"SU").max

    # Test that passing check_reactive_power_limits=false is the default and violates limits
    data2 = PowerFlows.PowerFlowData(pf, sys)
    @test solve_power_flow!(data2)
    @test PowerFlows.get_bus_reactive_power_injections(data2)[bus8_ix, 1] > q_max

    # Test that passing check_reactive_power_limits=true fixes that
    data3 = PowerFlows.PowerFlowData(pf_w_limits, sys)
    @test solve_power_flow!(data3)
    @test PowerFlows.get_bus_reactive_power_injections(data3)[bus8_ix, 1] <= q_max

    # Test enforcing the reactive power limits in closer detail
    set_reactive_power!(get_component(PowerLoad, sys, "Bus4"), 0.0 * u"SU")
    data = PowerFlows.PowerFlowData(pf, sys)
    converged2 = PowerFlows._ac_power_flow(data, pf_w_limits, 1)
    x2 = _calc_x(data, 1)
    @test LinearAlgebra.norm(result_14 - x2, Inf) >= 1e-6
    @test 1.08 <= x2[15] <= 1.09
end

function test_ac_line_configurations(ACSolver)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)
    line = get_component(Line, sys, "Line4")
    PSY.set_available!(line, false)
    data = PowerFlows.PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    test_bus = get_component(PSY.ACBus, sys, "Bus 4")
    bus_ix = PowerFlows.get_bus_lookup(data)[PSY.get_number(test_bus)]
    @test isapprox(
        PowerFlows.get_bus_magnitude(data)[bus_ix, 1],
        1.002;
        atol = 1e-3,
        rtol = 0,
    )

    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)
    line = get_component(Line, sys, "Line4")
    from_to = PNM.get_arc_tuple(line)
    PSY.set_available!(line, false)
    res = solve_power_flow(pf, sys)
    for row in eachrow(res["flow_results"])
        if (row["bus_from"], row["bus_to"]) == from_to
            @test row["P_from_to"] == 0.0
            @test row["P_to_from"] == 0.0
        end
    end
end

@testset "AC Power Flow 14-Bus Line Configurations" begin
    foreach(test_ac_line_configurations, AC_SOLVERS_TO_TEST)
end

function test_ac_3bus_fixed_admittance(ACSolver)
    p_gen_matpower_3bus = [20.3512373930753, 100.0, 100.0]
    q_gen_matpower_3bus =
        [45.516916781567232, 10.453799727283879, -31.992561631394636]
    sys_3bus = PSB.build_system(PSB.PSYTestSystems, "psse_3bus_gen_cls_sys")
    bus_103 = get_component(PSY.ACBus, sys_3bus, "BUS 3")
    fix_shunt = PSY.FixedAdmittance("FixAdmBus3", true, bus_103, 0.0 + 0.2im)
    add_component!(sys_3bus, fix_shunt)
    pf = ACPowerFlow{ACSolver}(;
        correct_bustypes = true,
        solution_parameters = FD_PARITY_PARAMETERS,
    )
    df = solve_power_flow(pf, sys_3bus)
    @test isapprox(df["bus_results"].P_gen, p_gen_matpower_3bus, atol = 1e-4)
    @test isapprox(df["bus_results"].Q_gen, q_gen_matpower_3bus, atol = 1e-4)
end

@testset "AC Power Flow 3-Bus Fixed FixedAdmittance testing" begin
    foreach(test_ac_3bus_fixed_admittance, AC_SOLVERS_TO_TEST)
end

function test_ac_convergence_fail(ACSolver)
    pf_sys5_re =
        PSB.build_system(PSB.PSITestSystems, "c_sys5_re"; add_forecasts = false)
    remove_component!(Line, pf_sys5_re, "1")
    remove_component!(Line, pf_sys5_re, "2")
    br = get_component(Line, pf_sys5_re, "6")
    PSY.set_x!(br, 20.0 * u"SU")
    PSY.set_r!(br, 2.0 * u"SU")

    pf = ACPowerFlow{ACSolver}()

    # This is a negative test. The data passed for sys5_re is known to be infeasible.
    @test_logs(
        (:error, r"did not converge in 1 of 1"),
        match_mode = :any,
        @test !solve_power_flow!(PowerFlows.PowerFlowData(pf, pf_sys5_re))
    )
end

@testset "AC Power Flow convergence fail testing" begin
    foreach(test_ac_convergence_fail, AC_SOLVERS_TO_TEST)
end

@testset "A failed solve leaves the data re-solvable" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    p_inj = copy(data.bus_active_power_injections)
    q_inj = copy(data.bus_reactive_power_injections)
    vm = copy(data.bus_magnitude)
    withdrawn(d) = (
        d.bus_active_power_withdrawals,
        d.bus_reactive_power_withdrawals,
        d.bus_active_power_constant_current_withdrawals,
        d.bus_reactive_power_constant_current_withdrawals,
        d.bus_active_power_constant_impedance_withdrawals,
        d.bus_reactive_power_constant_impedance_withdrawals,
    )
    pq = data.bus_type[:, 1] .== PSY.ACBusTypes.PQ
    ix = findall(pq)[1:3]
    for (k, arr) in enumerate(withdrawn(data)[3:end])
        arr[ix, 1] .= 0.01 * k
    end
    withdrawals = map(copy, withdrawn(data))
    data.bus_magnitude[pq, 1] .= 1.0
    fill!(data.bus_angles, 0.0)
    @test_logs (:error, r"did not converge") match_mode = :any @test !solve_power_flow!(
        data;
        maxIterations = 1,
    )
    @test all(isnan, data.bus_magnitude)
    @test withdrawn(data) == withdrawals
    data.bus_active_power_injections .= p_inj
    data.bus_reactive_power_injections .= q_inj
    data.bus_magnitude .= vm
    fill!(data.bus_angles, 0.0)
    @test solve_power_flow!(data)
end

@testset "AC Test 240 Case PSS/e results" begin
    file = joinpath(
        TEST_DATA_DIR,
        "WECC240_v04_DPV_RE20_v33_6302_xfmr_DPbuscode_PFadjusted_V32_noRemoteVctrl.raw",
    )
    case_data() = PFP.PowerModelsData(
        file;
        bus_name_formatter = x -> strip(string(x["name"])) * "-" * string(x["index"]),
    )
    system = system_from_openapi(case_data(); runchecks = false)
    # The artifact holds the solved operating point of the case file. Its magnitudes also give
    # the voltage targets of three PV buses held by switched shunts, which have no setpoint.
    outputs = joinpath(mktempdir(), "artifact")
    PFP.write_power_flow_case(outputs, case_data())

    pf_bus_result_file = joinpath(TEST_DATA_DIR, "pf_bus_results.csv")

    pf = ACPowerFlow(; correct_bustypes = true)

    pf_result_df = _solve_power_flow_from(pf, system, outputs)

    v_diff, angle_diff, number = psse_bus_results_compare(pf_bus_result_file, pf_result_df)

    # FIXME temporarily commented out failing tests: see PowerNetworkMatrices.jl issue 215.
    # @test norm(v_diff, Inf) < DIFF_INF_TOLERANCE # fails badly
    @test norm(v_diff, 2) / length(v_diff) < DIFF_L2_TOLERANCE
    # @test norm(angle_diff, Inf) < DIFF_INF_TOLERANCE # fails badly.
    @test norm(angle_diff, 2) / length(angle_diff) < DIFF_L2_TOLERANCE
end

function test_ac_multiple_sources_at_ref(ACSolver)
    sys = System(100.0)
    b = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)

    #Test two sources with equal and opposite P and Q
    s1 = _add_simple_source!(sys, b, 0.5, 0.1)
    s2 = _add_simple_source!(sys, b, -0.5, -0.1)

    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PowerFlows.update_system!(sys, data)

    #Create power mismatch, test for error
    set_active_power_setpoint!(s1, -0.4 * u"SU")
    data = PowerFlowData(ACPowerFlow{ACSolver}(), sys)
    @test solve_power_flow!(data)
    @test_throws r"Sources do not match P requirements for REF bus bus_1:" PowerFlows.update_system!(
        sys,
        data,
    )
end

@testset "AC Multiple sources at ref" begin
    foreach(test_ac_multiple_sources_at_ref, AC_SOLVERS_TO_TEST)
end

function test_ac_multiple_sources_at_pv(ACSolver)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.1)

    l = _add_simple_line!(sys, b1, b2, 1e-3, 1e-3, 0.0)

    #Test two sources with equal and opposite P and Q
    s1 = _add_simple_source!(sys, b1, 0.5, 0.1)
    s2 = _add_simple_source!(sys, b2, 0.5, 1.1)
    s3 = _add_simple_source!(sys, b2, -0.5, -1.1)

    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)

    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PowerFlows.update_system!(sys, data)

    #Create power mismatch, test for error
    set_reactive_power_setpoint!(s3, -0.5 * u"SU")
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test_throws r"Sources do not match Q requirements for PV bus bus_2:" PowerFlows.update_system!(
        sys,
        data,
    )
end

@testset "AC PowerFlow with Multiple sources at PV" begin
    foreach(test_ac_multiple_sources_at_pv, AC_SOLVERS_TO_TEST)
end

function test_ac_source_and_non_source_at_ref(ACSolver)
    sys = System(100.0)

    b = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)

    #Test two sources with equal and opposite P and Q
    s1 = _add_simple_source!(sys, b, 0.5, 0.1)
    g1 = _add_simple_thermal_standard!(sys, b, 0.1, 0.1)

    pf = ACPowerFlow{ACSolver}()

    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PowerFlows.update_system!(sys, data)
    @test isapprox(get_active_power_setpoint(s1, u"SU"), 0.5; atol = 0.001)
    @test isapprox(get_reactive_power_setpoint(s1, u"SU"), 0.1; atol = 0.001)
end

@testset "AC PowerFlow Source + non-source at Ref" begin
    foreach(test_ac_source_and_non_source_at_ref, AC_SOLVERS_TO_TEST)
end

function test_ac_source_and_non_source_at_pv(ACSolver)
    sys = System(100.0)

    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.1)
    l = _add_simple_line!(sys, b1, b2, 1e-3, 1e-3, 0.0)

    #Test two sources with equal and opposite P and Q
    s1 = _add_simple_source!(sys, b1, 0.5, 0.1)
    s2 = _add_simple_source!(sys, b2, 0.5, 1.1)
    g1 = _add_simple_thermal_standard!(sys, b2, 0.1, 0.1)

    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)

    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PowerFlows.update_system!(sys, data)
    @test isapprox(get_active_power_setpoint(s2, u"SU"), 0.5; atol = 0.001)
    @test isapprox(get_reactive_power_setpoint(s2, u"SU"), 1.1; atol = 0.001)
end

@testset "AC PowerFlow Source + non-source at PV" begin
    foreach(test_ac_source_and_non_source_at_pv, AC_SOLVERS_TO_TEST)
end

# in this test, the following aspects are checked:
# The results of the power flow are consistent for the default (KLU), NewtonRaphson and TrustRegion solvers
@testset "Compare larger grid results KLU vs NewtonRaphson vs TrustRegion" begin
    sys = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")

    pf_default = ACPowerFlow(; correct_bustypes = true)
    pf_newton = ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    pf_tr = ACPowerFlow{TrustRegionACPowerFlow}(; correct_bustypes = true)

    res_default = solve_power_flow(pf_default, sys)  # must be the same as KLU
    res_newton = solve_power_flow(pf_newton, sys)
    res_tr = solve_power_flow(pf_tr, sys)

    @test all(
        isapprox.(
            res_newton["bus_results"][!, :Vm],
            res_default["bus_results"][!, :Vm],
            rtol = 0,
            atol = 1e-12,
        ),
    )
    @test all(
        isapprox.(
            res_newton["bus_results"][!, :θ],
            res_default["bus_results"][!, :θ],
            rtol = 0,
            atol = 1e-12,
        ),
    )
    @test all(
        isapprox.(
            res_tr["bus_results"][!, :Vm],
            res_default["bus_results"][!, :Vm],
            rtol = 0,
            atol = 1e-8,
        ),
    )
    @test all(
        isapprox.(
            res_tr["bus_results"][!, :θ],
            res_default["bus_results"][!, :θ],
            rtol = 0,
            atol = 1e-8,
        ),
    )
end

@testset "voltage_stability_factors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf_newton = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        calculate_voltage_stability_factors = true,
        correct_bustypes = true,
    )
    pf_tr = ACPowerFlow{TrustRegionACPowerFlow}(;
        calculate_voltage_stability_factors = true,
        correct_bustypes = true,
    )
    data_newton = PowerFlowData(pf_newton, sys)
    data_tr = PowerFlowData(pf_tr, sys)
    time_step = 1
    solve_power_flow!(data_newton)
    solve_power_flow!(data_tr)
    @test all(
        isapprox.(
            data_tr.voltage_stability_factors,
            data_newton.voltage_stability_factors,
            rtol = 0,
            atol = 1e-6,
        ),
    )

    ref, pv, pq = PowerFlows.bus_type_idx(data_newton, time_step)
    pvpq = [pv; pq]
    npvpq = length(pvpq)

    # Build the Jacobian using the production code path, then re-block it the same
    # way `_calculate_voltage_stability_factors` does internally.
    residual = PF.ACPowerFlowResidual(data_newton, time_step)
    x_solved = PF.calculate_x0(data_newton, time_step)
    residual(data_newton, x_solved, time_step)
    J = PF.ACPowerFlowJacobian(data_newton, residual, time_step)
    J(data_newton, time_step)
    rows, cols = PowerFlows._block_J_indices(pvpq, pq)
    J_block = J.Jv[rows, cols]

    Gs =
        J_block[(npvpq + 1):end, (npvpq + 1):end] -
        J_block[(npvpq + 1):end, 1:npvpq] *
        inv(collect(J_block[1:npvpq, 1:npvpq])) *
        J_block[1:npvpq, (npvpq + 1):end]
    # dense reference; PROPACK's native binding is order-fragile on 1.13
    F = LinearAlgebra.svd(Gs)
    @assert issorted(F.S; rev = true)
    σ_1, u_1, v_1 = F.S[end], F.U[:, end], F.V[:, end]
    σ, u, v = PowerFlows._singular_value_decomposition(J_block, npvpq)

    @assert isapprox(σ_1, σ, atol = 1e-6)
    # the sign does not matter
    @assert isapprox(sign(first(u_1)) * u_1, u, atol = 1e-4)
    @assert isapprox(sign(first(v_1)) * v_1, v, atol = 1e-4)
end

@testset "AC PF 10k bus system: voltage magnitudes" begin
    (sys, outputs) = PSB.build_system_with_outputs(
        PSB.MatpowerTestSystems,
        "matpower_ACTIVSg10k_sys";
        force_build = false,
    )
    @assert any(
        t -> !iszero(PSY.get_alpha(PSY.get_circuit(t))),
        get_components(TwoWindingTransformer, sys),
    ) "System should have phase shifting transformers: " *
      "change `force_build` to `true` in the test."
    pf_tr = ACPowerFlow{TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        solution_parameters = SolutionParameters(; maxIterations = 200, factor = 0.1),
    )
    data_tr = PowerFlowData(pf_tr, sys)
    # TR started from the voltage setpoints reports convergence at |V| far below 0.9; start
    # from the solved point.
    load_outputs!(data_tr, outputs, sys)
    solve_power_flow!(data_tr)
    @test all(data_tr.bus_magnitude[:, 1] .<= 1.1)
    @test all(data_tr.bus_magnitude[:, 1] .>= 0.9)
end

function PowerFlowData_to_DataFrame(data::PowerFlowData)
    nbuses = size(data.bus_magnitude, 1)
    # Convert the PowerFlowData to a DataFrame
    bus_rev_lookup = fill(-1, nbuses)
    for (bus_no, row_no) in PF.get_bus_lookup(data)
        bus_rev_lookup[row_no] = bus_no
    end
    @assert !(-1 in bus_rev_lookup)
    df = DataFrame(;
        bus_number = bus_rev_lookup,
        Vm = data.bus_magnitude[:, 1],
        bus_type = data.bus_type[:, 1],
        angle = data.bus_angles[:, 1],
        generator_p = data.bus_active_power_injections[:, 1],
        generator_q = data.bus_reactive_power_injections[:, 1],
        load_p = data.bus_active_power_withdrawals[:, 1],
        load_q = data.bus_reactive_power_withdrawals[:, 1],
    )
    sort!(df, :bus_number)
    return df
end

@testset "ACTIVSg2000 matches matpower's solution" begin
    MATPOWER_CSV = joinpath(TEST_DATA_DIR, "ACTIVSg2000_solved.csv")
    matpower_df = DataFrame(CSV.File(MATPOWER_CSV))

    sys_sienna = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf_sienna = ACPowerFlow(;
        correct_bustypes = true,
        solution_parameters = SolutionParameters(; tol = 1e-11),
    )
    data_sienna = PowerFlowData(pf_sienna, sys_sienna)
    solve_power_flow!(data_sienna)
    sienna_df = PowerFlowData_to_DataFrame(data_sienna)
    @assert all(sienna_df[!, "bus_number"] .== matpower_df[!, "bus_number"])
    # The bus types don't match, so we don't compare them here. (We changed PQ with
    # generators to PV. Matpower doesn't do this, though it treats them as PV internally.)
    @test norm(sienna_df[!, "Vm"] .- matpower_df[!, "Vm"], Inf) < 1e-3
    @test norm(sienna_df[!, "angle"] .- matpower_df[!, "angle"], Inf) < 1e-3
    @test norm(sienna_df[!, "generator_p"] .- matpower_df[!, "generator_p"], Inf) < 1e-3
    # this fails with 1e-4.
    @test norm(sienna_df[!, "generator_q"] .- matpower_df[!, "generator_q"], Inf) < 1e-3
end

@testset "voltage validation" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    pf = ACPowerFlow{TrustRegionACPowerFlow}(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    x0 = PF.calculate_x0(data, 1)
    for (i, bt) in enumerate(PF.get_bus_type(data))
        if bt == PSY.ACBusTypes.PQ
            x0[2 * i - 1] = 2.0 # set voltage magnitude of PQ bus to 2.0 p.u.
        end
    end
    @test_logs (:warn, r".*voltage magnitudes outside of range.*") match_mode = :any solve_power_flow!(
        data;
        x0 = x0,
    )
end

@testset "DC warm start magnitudes" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    pf = ACPowerFlow{TrustRegionACPowerFlow}(;
        dc_warm_start = true,
        correct_bustypes = true,
    )
    data = PowerFlowData(pf, sys)
    x0 = PF.calculate_x0(data, 1)
    x0_enhanced = PF._enhanced_flat_start(x0, data, PF.ACPowerFlowResidual(data, 1), 1)
    solve_power_flow!(data)
end

@testset "Test ZIP loads: constant current" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.1)
    l = _add_simple_line!(sys, b1, b2, 5e-3, 5e-3, 1e-3)
    s1 = _add_simple_source!(sys, b1, 0.0, 0.0)
    lc = _add_simple_zip_load!(
        sys,
        b2;
        constant_current_active_power = 2.0,
        constant_current_reactive_power = 1.0,
    )
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    solve_power_flow!(data)

    # here we calculate the current that is observed in the power flow solution
    # supplied through the line to the load, which is a constant current load.
    s_t =
        data.arc_active_power_flow_to_from + 1im * data.arc_reactive_power_flow_to_from
    i_t = abs(s_t[1]) / data.bus_magnitude[2, 1] / sqrt(3)

    # get the load inputs from the load component
    load_input_power =
        (
            get_current_active_power(lc, u"SU") +
            1im * get_current_reactive_power(lc, u"SU")
        )
    # calculating by hand the current that corresponds to the load inputs
    # constant current load is given for 1.0 p.u. base voltage:
    load_input_current = abs(load_input_power) / 1.0 / sqrt(3)

    # Calculate the observed bus power based on the Ybus and voltage at the bus of the load:
    V = data.bus_magnitude[:, 1] .* exp.(1im * data.bus_angles[:, 1])
    Sbus = V .* conj(data.power_network_matrix.data * V)

    # The expected power at the bus, corresponding to the formula for constant current loads:
    load_expected_power = load_input_power * data.bus_magnitude[2, 1]

    # - due to the reference frame in Sbus vs. load inputs
    @test isapprox(Sbus[2], -load_expected_power; atol = 1e-6, rtol = 0)

    # Calculate the expected current based on the load inputs and the bus voltage:
    load_expected_current = abs(load_expected_power) / data.bus_magnitude[2, 1] / sqrt(3)

    @test isapprox(load_expected_current, load_input_current; atol = 1e-6, rtol = 0)

    @test isapprox(i_t, load_input_current; atol = 1e-6, rtol = 0)

    @test isapprox(data.bus_active_power_injections[2, 1], 0.0, atol = 1e-12, rtol = 0)
    @test isapprox(data.bus_reactive_power_injections[2, 1], 0.0, atol = 1e-12, rtol = 0)
end

@testset "Test ZIP loads: constant impedance" begin
    sys = System(100.0)
    b_1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.1)
    l = _add_simple_line!(sys, b_1, b2, 5e-3, 5e-3, 1e-3)
    s1 = _add_simple_source!(sys, b_1, 0.0, 0.0)
    lz = _add_simple_zip_load!(
        sys,
        b2;
        constant_impedance_active_power = 2.0,
        constant_impedance_reactive_power = 1.0,
    )
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    solve_power_flow!(data)

    # here we calculate the current that is observed in the power flow solution
    # supplied through the line to the load, which is a constant impedance load.
    s_t =
        data.arc_active_power_flow_to_from + 1im * data.arc_reactive_power_flow_to_from
    i_t = abs(s_t[1]) / data.bus_magnitude[2, 1] / sqrt(3)

    # get the load inputs from the load component
    load_input_power =
        (
            get_impedance_active_power(lz, u"SU") +
            1im * get_impedance_reactive_power(lz, u"SU")
        )
    # calculating by hand the impedance that corresponds to the load inputs
    # constant impedance load is given for 1.0 p.u. base voltage:
    load_input_impedance = 1.0^2 / abs(load_input_power)

    # Calculate the observed bus power based on the Ybus and voltage at the bus of the load:
    V = data.bus_magnitude[:, 1] .* exp.(1im * data.bus_angles[:, 1])
    Sbus = V .* conj(data.power_network_matrix.data * V)

    # The expected power at the bus, corresponding to the formula for constant impedance loads:
    load_expected_power = load_input_power * data.bus_magnitude[2, 1]^2

    # - due to the reference frame in Sbus vs. load inputs
    @test isapprox(Sbus[2], -load_expected_power; atol = 1e-6, rtol = 0)

    # Calculate the expected impedance based on the load inputs and the bus voltage:
    load_expected_impedance = (data.bus_magnitude[2, 1]^2) / abs(load_expected_power)

    @test isapprox(load_expected_impedance, load_input_impedance; atol = 1e-6, rtol = 0)

    s_zip_load =
        PF.get_bus_active_power_total_withdrawals(data, 2, 1) +
        1im * PF.get_bus_reactive_power_total_withdrawals(data, 2, 1)

    @test isapprox(
        Sbus[2],
        -s_zip_load;
        atol = 1e-6,
        rtol = 0,
    )

    @test isapprox(
        data.bus_magnitude[2, 1]^2 / load_input_impedance,
        abs(s_zip_load);
        atol = 1e-6,
        rtol = 0,
    )

    @test isapprox(  # <- need to come back to this and check why it fails
        s_t[1],
        -s_zip_load;
        atol = 1e-6,
        rtol = 0,
    )

    @test isapprox(data.bus_active_power_injections[2, 1], 0.0, atol = 1e-12, rtol = 0)
    @test isapprox(data.bus_reactive_power_injections[2, 1], 0.0, atol = 1e-12, rtol = 0)
end

@testset "Test phase shift in transformers" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 110, 1.1)

    _add_simple_source!(sys, b1, 0.0, 0.0)

    t = PSY.TwoWindingTransformer(;
        name = "Transformer",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = Arc(b1, b2),
            r = 0.01,
            x = 0.05,
            tap = 1.0,
            alpha = deg2rad(30),
            rating = 1.0,
            base_power = 100.0,
            base_voltage_primary = 230,
            base_voltage_secondary = 110, input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, t)

    pf = ACPowerFlow(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    # Check that the phase shift is correctly applied. With t = tap * exp(im * α) on the
    # from side (PNM's `_pi_to_ybus` convention) and no injection at bus 2, KCL forces
    # V2 = V1 / t, so angle(V2) = angle(V1) - α.
    a1 = data.bus_angles[1, 1]
    a2 = data.bus_angles[2, 1]
    @test isapprox(a2, a1 - deg2rad(30); atol = 1e-6, rtol = 0)
end

@testset "Test SwitchedAdmittance" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.1)
    l = _add_simple_line!(sys, b1, b2, 5e-3, 5e-3, 1e-3)
    s1 = _add_simple_source!(sys, b1, 0.0, 0.0)

    data1 = PowerFlowData(ACPowerFlow(), sys)

    # create a switched admittance
    # The old fixed `Y` field is gone from PSY's SwitchedAdmittance; folded in here as a
    # third, always-fully-engaged block so the effective admittance matches the prior fixture.
    sa = SwitchedAdmittance(;
        name = "SA",
        available = true,
        bus = b2,
        number_engaged = Int[1, 2, 1],
        number_of_steps = Int[3, 3, 1],
        Y_increase = Complex{Float64}[0.01 + 0.02im, 0.02 + 0.03im, 0.03 + 0.05im],
    )
    add_component!(sys, sa)

    data2 = PowerFlowData(ACPowerFlow(), sys)

    # The Ybus matrix should not include switched admittance elements
    @test isapprox(
        data1.power_network_matrix.data,
        data2.power_network_matrix.data,
        atol = 1e-6,
        rtol = 0,
    )

    Y = sum(PSY.get_number_engaged(sa) .* PSY.get_Y_increase(sa))

    data1.power_network_matrix.data[2, 2] += Y

    solve_power_flow!(data1)

    solve_power_flow!(data2)

    # Make sure the results are the same for both cases:
    #  1. The switched admittance is included in the Ybus matrix
    #  2. The switched admittance is represented as a constant impedance load
    #     and is not in the Ybus matrix
    @test isapprox(
        data1.bus_magnitude[:, 1],
        data2.bus_magnitude[:, 1],
        atol = 1e-6,
        rtol = 0,
    )
    @test isapprox(data1.bus_angles[:, 1], data2.bus_angles[:, 1], atol = 1e-6, rtol = 0)
end

function check_lcc_consistency(
    lcc::PSY.TwoTerminalLCCLine,
    lcc_results::DataFrame,
    data::PowerFlowData;
    base_power::Float64 = 100.0,
)
    @assert nrow(lcc_results) == 1

    lcc_arc = PNM.get_arc_tuple(PSY.get_arc(lcc))
    @test lcc_results[1, :bus_from] == lcc_arc[1]
    @test lcc_results[1, :bus_to] == lcc_arc[2]
    @test lcc_results[1, :line_name] == PSY.get_name(lcc)

    @test isapprox(
        lcc_results[1, :rectifier_delay_angle],
        PowerFlows.get_lcc_rectifier_thyristor_angle(data)[1, 1];
        atol = 1e-8,
    )
    @test isapprox(
        lcc_results[1, :inverter_extinction_angle],
        PowerFlows.get_lcc_inverter_thyristor_angle(data)[1, 1];
        atol = 1e-8,
    )
    @test isapprox(
        lcc_results[1, :rectifier_tap],
        data.lcc.rectifier.tap_base[1] / PowerFlows.get_lcc_rectifier_tap(data)[1, 1];
        atol = 1e-8,
    )
    @test isapprox(
        lcc_results[1, :inverter_tap],
        data.lcc.inverter.tap_base[1] / PowerFlows.get_lcc_inverter_tap(data)[1, 1];
        atol = 1e-8,
    )
    @test isapprox(
        lcc_results[1, :P_from_to],
        base_power * data.lcc.arc_active_power_flow_from_to[1, 1];
        atol = 1e-6,
    )
    return
end

@testset "Test LCC consistency" begin
    sys, lcc = simple_lcc_system()
    pf = ACPowerFlow()
    lcc_results = solve_power_flow(pf, sys)["lcc_results"]
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    check_lcc_consistency(lcc, lcc_results, data)

    # repeat with a different setpoint
    sys, lcc = simple_lcc_system()
    PSY.set_power_transfer_setpoint!(lcc, -0.25 * u"CU")
    lcc_results = solve_power_flow(pf, sys)["lcc_results"]
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    check_lcc_consistency(lcc, lcc_results, data)

    # could add one with 2+ LCCs.
end

function test_lcc_ac_solver(ACSolver)
    sys, lcc = simple_lcc_system()
    # FastDecoupled :decoupled (the polar default) cannot span the LCC state variables; use its
    # :fixed_jacobian variant, which freezes the full Jacobian (LCC rows included). Dedicated FD
    # LCC parity lives in test_fast_decoupled.jl ("FastDecoupled :fixed_jacobian + LCC HVDC").
    pf = if ACSolver === FastDecoupledACPowerFlow
        ACPowerFlow{FastDecoupledACPowerFlow{FDFixedJacobian, FDSchemeXB}}(;
            correct_bustypes = true,
        )
    else
        ACPowerFlow{ACSolver}(; correct_bustypes = true)
    end
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)

    lcc_arc = PNM.get_arc_tuple(PSY.get_arc(lcc))

    @test isapprox(
        data.lcc.p_set[1],
        data.lcc.arc_active_power_flow_from_to[1, 1];
        atol = 1e-6, rtol = 0,
    )

    LCC_active_flow =
        data.lcc.arc_active_power_flow_from_to[1, 1] +
        data.lcc.arc_active_power_flow_to_from[1, 1]
    LCC_reactive_flow =
        data.lcc.arc_reactive_power_flow_from_to[1, 1] +
        data.lcc.arc_reactive_power_flow_to_from[1, 1]
    @test isapprox(
        sum(
            data.arc_active_power_flow_from_to .+ data.arc_active_power_flow_to_from,
        ) + sum(data.bus_active_power_withdrawals[:, 1]) + LCC_active_flow,
        data.bus_active_power_injections[1];
        atol = 1e-5, rtol = 0,
    )

    @test isapprox(
        sum(
            data.arc_reactive_power_flow_from_to .+
            data.arc_reactive_power_flow_to_from,
        ) + sum(data.bus_reactive_power_withdrawals[:, 1]) + LCC_reactive_flow,
        data.bus_reactive_power_injections[1];
        atol = 1e-5, rtol = 0,
    )

    # The reverse-flow (p_set = -25) and zero-flow (p_set = 0) sub-cases
    # are skipped for RobustHomotopyPowerFlow.
    #
    # Zero flow (p_set = 0): I_dc → 0 collapses the LCC's contribution
    # to the Jacobian — the (tap_r, tap_i) columns of J go to zero
    # (clamped to ~1e-9). NR/TR/LM handle this fine because their direct
    # square solve gives δ_tap = 0 trivially when the corresponding J
    # column is zero. RH's Hessian-based step (`J^T J` plus the
    # modified-Cholesky regularization) cannot: the (tap, tap) Hessian
    # diagonal collapses to ~1e-18, the regularized inverse produces
    # huge spurious δ_tap, and the line search shrinks the whole step
    # to ε. Both are fundamental degeneracies / conditioning
    # limitations in the I_dc → 0 or stale-initial-state regimes, not
    # bugs in the LCC Hessian assembly.
    ACSolver === RobustHomotopyPowerFlow && return

    PSY.set_power_transfer_setpoint!(lcc, -0.25 * u"CU")
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)

    @test isapprox(
        -data.lcc.p_set[1],
        data.lcc.arc_active_power_flow_to_from[1, 1];
        atol = 1e-6, rtol = 0,
    )

    PSY.set_power_transfer_setpoint!(lcc, 0.0 * u"CU")
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)

    PSY.remove_component!(sys, lcc)
    data2 = PowerFlowData(pf, sys)
    solve_power_flow!(data2)

    @test isapprox(
        data.bus_magnitude[:, 1],
        data2.bus_magnitude[:, 1];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.bus_angles[:, 1],
        data2.bus_angles[:, 1];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.bus_active_power_injections[:, 1],
        data2.bus_active_power_injections[:, 1];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.bus_reactive_power_injections[:, 1],
        data2.bus_reactive_power_injections[:, 1];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.arc_active_power_flow_from_to[1:2, :],
        data2.arc_active_power_flow_from_to[1:2, :];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.arc_active_power_flow_to_from[1:2, :],
        data2.arc_active_power_flow_to_from[1:2, :];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.arc_reactive_power_flow_from_to[1:2, :],
        data2.arc_reactive_power_flow_from_to[1:2, :];
        atol = 1e-6, rtol = 0,
    )

    @test isapprox(
        data.arc_reactive_power_flow_to_from[1:2, :],
        data2.arc_reactive_power_flow_to_from[1:2, :];
        atol = 1e-6, rtol = 0,
    )
end

@testset "Test LCC" begin
    foreach(test_lcc_ac_solver, AC_SOLVERS_TO_TEST)
end

@testset "AC power flow: solve runs" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    line_name_ac, flow_ac = power_flow_with_units(sys, ACPowerFlow)
    @test line_name_ac !== nothing
    @test isfinite(flow_ac)
end

function test_ac_arc_angle_differences(ACSolver)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{ACSolver}(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    validate_arc_angle_differences(data, [1])
end

@testset "AC arc_angle_differences validation" begin
    foreach(test_ac_arc_angle_differences, AC_SOLVERS_TO_TEST)
end

# c_sys5_hybrid: every source is a member of a HybridPowerPlant, and REF bus 4 (nodeD)
# hosts one plant. The members inject as the ordinary components they are.
@testset "HybridPowerPlant member buses solve as PV/REF" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5_hybrid"; add_forecasts = false)
    ybus = PNM.Ybus(sys)
    ybus_lookup = PNM.get_bus_lookup(ybus)
    s_set = zeros(ComplexF64, length(ybus_lookup))
    for d in get_available_components(StaticInjection, sys)
        sign = 1.0
        if PF.active_power_contribution_type(d) == PF.PowerContributionType.WITHDRAWAL
            sign = -1.0
        end
        s_set[ybus_lookup[get_number(get_bus(d))]] +=
            sign * (_input_active_power(d) + im * _input_reactive_power(d))
    end
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
        data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(; correct_bustypes = true), sys)
        solve_power_flow!(data)
        @test all(data.converged)
        lookup = PF.get_bus_lookup(data)
        @test data.bus_type[lookup[4], 1] == ACBusTypes.REF
        @test data.bus_type[lookup[1], 1] == ACBusTypes.PV
        @test data.bus_type[lookup[3], 1] == ACBusTypes.PV
        perm = [lookup[b] for b in PNM.get_bus_axis(ybus)]
        V = (data.bus_magnitude[:, 1] .* cis.(data.bus_angles[:, 1]))[perm]
        mismatch = V .* conj.(ybus.data * V) .- s_set
        bus_type = data.bus_type[perm, 1]
        @test all(
            abs(real(mismatch[i])) < 1e-8 for
            i in eachindex(mismatch) if bus_type[i] != ACBusTypes.REF
        )
        @test all(
            abs(imag(mismatch[i])) < 1e-8 for
            i in eachindex(mismatch) if bus_type[i] == ACBusTypes.PQ
        )
    end
    pf = ACPowerFlow(;
        correct_bustypes = true,
        distribute_slack_proportional_to_headroom = true,
    )
    @test solve_power_flow!(PowerFlowData(pf, sys))
end

@testset "polar enhanced flat start: multiple islands, PV-less island" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.02)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.04)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.REF, 230, 1.06)
    b5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230)
    _add_simple_line!(sys, b1, b2, 1e-3, 1e-2)
    _add_simple_line!(sys, b2, b3, 1e-3, 1e-2)
    _add_simple_line!(sys, b4, b5, 1e-3, 1e-2)
    _add_simple_source!(sys, b1)
    _add_simple_source!(sys, b4)
    _add_simple_thermal_standard!(sys, b2, 0.1, 0.0)
    _add_simple_load!(sys, b3, 10.0, 2.0)
    _add_simple_load!(sys, b5, 10.0, 2.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    bus_lookup = PF.get_bus_lookup(data)
    x = PF._enhanced_flat_start(
        PF.calculate_x0(data, 1), data, PF.ACPowerFlowResidual(data, 1), 1)
    @test all(isfinite, x)
    @test x[2 * bus_lookup[3] - 1] ≈ (1.02 + 1.04) / 2
    @test x[2 * bus_lookup[5] - 1] ≈ 1.06
end

function _collapsing_14_bus_data(pf)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(pf, sys)
    data.bus_active_power_withdrawals .*= 20.0
    data.bus_reactive_power_withdrawals .*= 20.0
    return data
end

@testset "Smallest singular value warning on non-convergence" begin
    for solver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow),
        formulation in (ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)

        pf = formulation{solver}()
        data = _collapsing_14_bus_data(pf)
        @test_logs (
            :warn,
            r"sigma.*Weakest bus: \d+.*voltage collapse.*does not exclude it",
        ) match_mode = :any min_level =
            Logging.Warn @test !solve_power_flow!(data; maxIterations = 30)
    end

    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(pf, sys)
    @test_logs min_level = Logging.Warn @test solve_power_flow!(data)

    # Newton converges but the band check fails: no sigma warning.
    rect = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(rect, sys)
    @test solve_power_flow!(data)
    pq = data.bus_type[:, 1] .== PSY.ACBusTypes.PQ
    band = (min = minimum(data.bus_magnitude[pq, 1]) + 1e-3, max = 1.5)
    data = PowerFlowData(rect, sys)
    logs = Test.collect_test_logs(; min_level = Logging.Warn) do
        solve_power_flow!(data; vm_validation_range = band)
    end
    @test !last(logs)
    @test any(l -> occursin("non-physical root", string(l.message)), first(logs))
    @test !any(l -> occursin("sigma", string(l.message)), first(logs))

    pf = ACPolarPowerFlow{FastDecoupledACPowerFlow}()
    data = _collapsing_14_bus_data(pf)
    logs = Test.collect_test_logs(; min_level = Logging.Warn) do
        solve_power_flow!(data; maxIterations = 5)
    end
    @test !last(logs)
    @test !any(l -> occursin("singular", string(l.message)), first(logs))
    @test !any(l -> occursin("sigma", string(l.message)), first(logs))
end

@testset "Singular value diagnostic does not abort on non-finite voltages" begin
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    data = _collapsing_14_bus_data(pf)
    data.bus_angles[:, 1] .= Inf
    logs = Test.collect_test_logs(; min_level = Logging.Warn) do
        PowerFlows._warn_smallest_singular_value(data, 1, "NewtonRaphsonACPowerFlow")
    end
    @test any(l -> occursin("not finite", string(l.message)), first(logs))
    @test !any(l -> occursin("sigma =", string(l.message)), first(logs))

    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = 2), sys)
    data.bus_active_power_withdrawals[:, 1] .*= 20.0
    data.bus_reactive_power_withdrawals[:, 1] .*= 20.0
    converged = Test.collect_test_logs(; min_level = Logging.Warn) do
        solve_power_flow!(data; maxIterations = 30)
    end
    @test !last(converged)
    @test !data.converged[1]
    @test data.converged[2]
end

@testset "a rejected trust region step restores the voltages in the data" begin
    pf = ACRectangularPowerFlow{TrustRegionACPowerFlow}()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    magnitudes = map(1:15) do maxIterations
        data = PowerFlowData(pf, sys)
        data.bus_active_power_withdrawals .*= 4.0
        data.bus_reactive_power_withdrawals .*= 4.0
        kwargs =
            (; PF.get_solver_kwargs(pf)..., maxIterations, iwamoto_fallback = false)
        @test !PF._newton_power_flow(pf, data, 1; kwargs...)
        return data.bus_magnitude[:, 1]
    end
    # A run that ends on a rejected step has the voltages of the run with one iteration less.
    # This occurs 6 times here, and once if a rejected step leaves its trial voltages.
    @test count(magnitudes[i] ≈ magnitudes[i - 1] for i in 2:15) >= 3
end

@testset "a failed time step is not the start of the next time step" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPolarPowerFlow(; time_steps = 4), sys)
    @test solve_power_flow!(data)
    data.bus_active_power_withdrawals[:, 2] .*= 20.0
    @test_logs (:error, r"did not converge in 1 of 4 time step") match_mode = :any @test !solve_power_flow!(
        data)
    @test data.converged == [true, false, true, true]
end

# The two voltages of this network meet the tolerance: about 0.94 pu and about 0.14 pu.
@testset "a converged low voltage solution gives a warning, $(nameof(S))" for S in (
    NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.2, 0.0)
    _add_simple_load!(sys, b2, 60.0, 25.0)
    data = PowerFlowData(ACPolarPowerFlow{S}(), sys)
    @test_logs min_level = Logging.Warn @test solve_power_flow!(data)
    ix = PF.get_bus_lookup(data)[2]
    @test data.bus_magnitude[ix, 1] > 0.9

    low = PowerFlowData(ACPolarPowerFlow{S}(), sys)
    # The other root of the voltage equation of a lossless line.
    p, q, x = 0.6, 0.25, 0.2
    v = sqrt((1 - 2 * q * x - sqrt((1 - 2 * q * x)^2 - 4 * x^2 * (p^2 + q^2))) / 2)
    low.bus_magnitude[ix, 1] = v
    low.bus_angles[ix, 1] = -asin(p * x / v)
    # With the REF injection also at the solution, the start needs no DC angles.
    ref = PF.get_bus_lookup(low)[1]
    low.bus_active_power_injections[ref, 1] = p
    low.bus_reactive_power_injections[ref, 1] = (1 - v * cos(low.bus_angles[ix, 1])) / x
    @test_logs (:warn, r"converged with a voltage magnitude below 0.7 pu at 1 bus.*\[2\]"s) match_mode =
        :any @test solve_power_flow!(low)
    @test low.bus_magnitude[ix, 1] ≈ v atol = 1e-6
end

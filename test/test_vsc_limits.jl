# Post-solve VSC capability-limit warning: the solve enforces only the Q limits of the converters
# that control an AC voltage, so a converged solve outside the other limits must emit one
# consolidated `@warn` per time step.

@testset "VSC limit warning: Q setpoint outside reactive limits (NR and TR)" begin
    for solver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
        sys = _build_vsc_pq_system(;
            name = "vsc_limits",
            q_set = 0.4,
            reactive_power_limits_to = (min = -0.1, max = 0.1),
        )
        data = PowerFlowData(
            ACPowerFlow{solver}(; solution_parameters = VSC_SOLUTION_PARAMETERS),
            sys,
        )
        converged = @test_logs (:warn, r"Q = .* outside") match_mode = :any begin
            solve_power_flow!(data)
        end
        @test converged
        @test get_exit_status(data) == [ExitStatus.CONVERGED_OUT_OF_BOUNDS]
        # the ControlPQ converter pins its (violating) setpoint
        dcn = PF.get_dc_network(data)
        @test isapprox(dcn.q_c[2, 1], 0.4; atol = 1e-7)
    end
end

@testset "VSC limit warning: apparent power exceeds s_max" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        q_set = 0.1,
        rating_to = 0.3,
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    converged = @test_logs (:warn, r"S = .* exceeds s_max") match_mode = :any begin
        solve_power_flow!(data)
    end
    @test converged
end

@testset "VSC limit warning: P setpoint outside active limits" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        rating_to = 0.2,
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    converged = @test_logs (:warn, r"P = .* outside") match_mode = :any begin
        solve_power_flow!(data)
    end
    @test converged
end

@testset "VSC limit warning: silent when the solution is within capability" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        q_set = 0.1,
        rating_to = 2.0,
        reactive_power_limits_to = (min = -0.5, max = 0.5),
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    # @test_logs with no patterns: asserts no Warn-or-above output
    converged = @test_logs min_level = Logging.Warn solve_power_flow!(data)
    @test converged
end

# ── Q limits of the converters that control an AC voltage ───────────────────────────────────────

const _VSC_NEWTON_FORMULATIONS = (
    ACPolarPowerFlow{NewtonRaphsonACPowerFlow},
    ACPolarPowerFlow{TrustRegionACPowerFlow},
    ACRectangularPowerFlow{NewtonRaphsonACPowerFlow},
    ACMixedPowerFlow{NewtonRaphsonACPowerFlow},
)

_vsc_limit_model(PF_T; check = true, kwargs...) = PF_T(;
    check_reactive_power_limits = check,
    solution_parameters = VSC_SOLUTION_PARAMETERS,
    kwargs...,
)

# The "to" converter controls the voltage of its bus. It needs approximately 0.76 p.u. for 1.05.
_vsc_vac_system(; vset = 1.05, q_lim = 0.05, kwargs...) = _build_vsc_pq_system(;
    ac_control_to = PSY.VSCACControlModes.AC_VOLTAGE,
    ac_voltage_setpoint_to = vset,
    reactive_power_limits_to = (min = -q_lim, max = q_lim),
    kwargs...,
)

function _solved_vsc_data(pf, sys)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    return data
end

function _test_same_vsc_solution(data, reference; atol = 1e-6)
    dcn, dcn_ref = PF.get_dc_network(data), PF.get_dc_network(reference)
    @test isapprox(data.bus_magnitude, reference.bus_magnitude; atol)
    @test isapprox(data.bus_angles, reference.bus_angles; atol)
    @test isapprox(dcn.p_c, dcn_ref.p_c; atol)
    @test isapprox(dcn.q_c, dcn_ref.q_c; atol)
    @test isapprox(dcn.node_vdc, dcn_ref.node_vdc; atol)
    return
end

@testset "VSC Q limits: a converter at its limit gives the limit Q ($PF_T, V = $vset)" for PF_T in
                                                                                           (
        _VSC_NEWTON_FORMULATIONS...,
        ACPolarPowerFlow{FastDecoupledACPowerFlow{PF.FDFixedJacobian, PF.FDSchemeXB}},
        ACRectangularPowerFlow{FastDecoupledACPowerFlow},
    ),
    (vset, q) in ((1.05, 0.05), (0.99, -0.05))

    data = _solved_vsc_data(_vsc_limit_model(PF_T), _vsc_vac_system(; vset))
    # Independent reference: the converter controls Q, with the limit as its setpoint. The
    # generators obey their Q limits in the two solves.
    reference = _solved_vsc_data(
        _vsc_limit_model(ACPowerFlow), _build_vsc_pq_system(; q_set = q),
    )
    _test_same_vsc_solution(data, reference)
    @test PF.get_dc_network(data).q_c[2, 1] ≈ q atol = 1e-7
    @test get_exit_status(data) == [ExitStatus.CONVERGED]
end

@testset "VSC Q limits: limits off holds the voltage and warns" begin
    data = PowerFlowData(_vsc_limit_model(ACPowerFlow; check = false), _vsc_vac_system())
    @test_logs (:warn, r"Q = .* outside") match_mode = :any solve_power_flow!(data)
    dcn = PF.get_dc_network(data)
    @test data.bus_magnitude[dcn.converter_ac_bus_ix[2], 1] ≈ 1.05 atol = 1e-7
    @test dcn.q_c[2, 1] > 0.5
    @test all(iszero, dcn.q_limit_side)
    @test get_exit_status(data) == [ExitStatus.CONVERGED_OUT_OF_BOUNDS]
    violation = only(
        filter(v -> occursin("VSC converter Q outside", v[5]),
            PF._q_limit_violations(data, 1)),
    )
    @test violation[1] == dcn.converter_ac_bus_number[2]
end

@testset "VSC Q limits: limits of (0, 0) are no limits" begin
    data = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), _vsc_vac_system(; q_lim = 0.0))
    dcn = PF.get_dc_network(data)
    @test data.bus_magnitude[dcn.converter_ac_bus_ix[2], 1] ≈ 1.05 atol = 1e-7
    @test all(iszero, dcn.q_limit_side)
end

# The two converters break their limits together. With both held, the "to" voltage falls below its
# setpoint at the low limit, so this converter returns and holds it.
@testset "VSC Q limits: a converter returns to voltage control ($PF_T)" for PF_T in
                                                                            _VSC_NEWTON_FORMULATIONS
    vac_from = (;
        ac_control_from = PSY.VSCACControlModes.AC_VOLTAGE,
        ac_voltage_setpoint_from = 1.04,
        reactive_power_limits_from = (min = -0.05, max = 0.05),
    )
    data = _solved_vsc_data(
        _vsc_limit_model(PF_T), _vsc_vac_system(; vset = 1.01, q_lim = 0.2, vac_from...))
    dcn = PF.get_dc_network(data)
    @test data.q_limit_rounds == [4]
    @test dcn.q_limit_side[:, 1] == [1, 0]
    @test data.bus_magnitude[dcn.converter_ac_bus_ix[2], 1] ≈ 1.01 atol = 1e-7
    reference = _solved_vsc_data(
        _vsc_limit_model(ACPowerFlow),
        _vsc_vac_system(; vset = 1.01, q_lim = 0.0, q_set_from = 0.05))
    _test_same_vsc_solution(data, reference)
end

function _vsc_three_step_data(PF_T, n_threads)
    params = SolutionParameters(;
        tol = PF.DEFAULT_NR_TOL, linear_solver = "KLU", n_threads,
        check_reactive_power_limits = true)
    data = PowerFlowData(
        PF_T(; time_steps = 3, solution_parameters = params),
        _vsc_vac_system(; vset = 1.02))
    for (t, scale) in enumerate((1.6, 1.0, -0.5))
        data.bus_reactive_power_withdrawals[:, t] .*= scale
    end
    return data
end

@testset "VSC Q limits: each time step has its own held state ($PF_T)" for PF_T in
                                                                           _VSC_NEWTON_FORMULATIONS
    serial = _vsc_three_step_data(PF_T, 1)
    @test solve_power_flow!(serial)
    dcn = PF.get_dc_network(serial)
    @test dcn.q_limit_side[2, :] == [1, 0, -1]
    @test dcn.q_c[2, [1, 3]] ≈ [0.05, -0.05] atol = 1e-7
    @test serial.bus_magnitude[dcn.converter_ac_bus_ix[2], 2] ≈ 1.02 atol = 1e-7

    threaded = _vsc_three_step_data(PF_T, 2)
    @test solve_power_flow!(threaded)
    @test PF.get_dc_network(threaded).q_limit_side == dcn.q_limit_side
    _test_same_vsc_solution(threaded, serial)

    # The next solve starts without the held state: with other loads, no step is at a limit.
    withdrawals = threaded.bus_reactive_power_withdrawals
    withdrawals[:, 1] .= withdrawals[:, 2]
    withdrawals[:, 3] .= withdrawals[:, 2]
    @test solve_power_flow!(threaded)
    @test all(iszero, PF.get_dc_network(threaded).q_limit_side)
    ix = dcn.converter_ac_bus_ix[2]
    @test threaded.bus_magnitude[ix, :] ≈ fill(1.02, 3) atol = 1e-7
    # A solve with the limits off also clears it.
    @test solve_power_flow!(serial; check_reactive_power_limits = false)
    @test all(iszero, dcn.q_limit_side)
end

@testset "VSC Q limits: Jacobian of the held state matches finite differences ($PF_T)" for PF_T in
                                                                                           _VSC_NEWTON_FORMULATIONS
    pf = _vsc_limit_model(PF_T)
    loss = PSY.LossCurve(
        PSY.QuadraticCurve(0.005, 0.01, 0.002), PSY.NaturalUnit(), u"kA")
    data = _solved_vsc_data(pf, _vsc_vac_system(; converter_loss_to = loss))
    @test PF.get_dc_network(data).q_limit_side[:, 1] == [0, 1]
    residual, jac, x = PF.initialize_power_flow_variables(pf, data, 1)
    residual(data, x, 1)
    jac(data, 1)
    verify_jacobian_asymptotic(residual, data, jac.Jv, x, 1; label = "VSC held $PF_T")
end

@testset "VSC Q limits: generalized-admittance start" begin
    data = _solved_vsc_data(
        _vsc_limit_model(ACPowerFlow; flat_start_stage = PF.FlatStartStage.GA),
        _vsc_vac_system())
    reference = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), _vsc_vac_system())
    _test_same_vsc_solution(data, reference)
    ix = PF.get_dc_network(data).converter_ac_bus_ix[2]
    @test ix in PF._ga_partition(data, 1).q_ix
    PF._reset_q_limit_state!(data, 1)
    @test ix in PF._ga_partition(data, 1).v_ix
end

# The target is the setpoint of the remote bus, and the converter applies it at its own terminal.
@testset "VSC Q limits: a target from a remote regulated bus" begin
    sys = _vsc_vac_system(; vset = 1.0)
    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_i1")
    remote = PSY.get_component(PSY.ACBus, sys, "Bus 9")
    PSY.set_voltage_setpoint!(remote, 1.05)
    PSY.set_remote_regulated_bus_to!(vsc, remote)
    data =
        @test_logs (:warn, r"regulates the voltage of the remote bus 9") match_mode = :any _solved_vsc_data(
            _vsc_limit_model(ACPowerFlow), sys)
    @test PF.get_dc_network(data).vac_set[2, 1] == 1.05
    reference = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), _vsc_vac_system())
    _test_same_vsc_solution(data, reference)
    # The own bus as regulated bus is local control.
    own = PSY.get_to(PSY.get_arc(vsc))
    @test_logs min_level = Logging.Warn PF._vsc_voltage_target(vsc, own, own)
    @test_logs min_level = Logging.Warn PF._vsc_voltage_target(vsc, own, nothing)
end

@testset "VSC Q limits: an explicit (0, 0) range of an interconnecting converter is a limit" begin
    sys = _build_mtdc_system()
    ic = PSY.get_component(PSY.InterconnectingConverter, sys, "ic2")
    PSY.set_ac_control!(ic, PSY.VSCACControlModes.AC_VOLTAGE)
    PSY.set_voltage_setpoint!(PSY.get_bus(ic), 1.05)
    PSY.set_reactive_power_limits!(ic, (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    data = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), sys)
    dcn = PF.get_dc_network(data)
    c = only(findall(!iszero, dcn.q_limit_side[:, 1]))
    @test abs(dcn.q_c[c, 1]) < 1e-7
end

@testset "VSC Q limits: multi-terminal network with a droop converter" begin
    sys = _build_mtdc_system()
    ics = [PSY.get_component(PSY.InterconnectingConverter, sys, "ic$k") for k in 1:3]
    for ic in ics[1:2]
        PSY.set_ac_control!(ic, PSY.VSCACControlModes.AC_VOLTAGE)
        PSY.set_reactive_power_limits!(ic, (min = -0.05 * u"SU", max = 0.05 * u"SU"))
        PSY.set_voltage_setpoint!(PSY.get_bus(ic), 1.05)
    end
    PSY.set_dc_control!(ics[2], PSY.VSCDCControlModes.DC_VOLTAGE_DROOP)
    PSY.set_dc_voltage_droop!(ics[2], 0.05)
    data = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), sys)
    dcn = PF.get_dc_network(data)
    c1, c2 = (findfirst(==("ic$k"), dcn.converter_name) for k in 1:2)
    # The held converter keeps its DC voltage. The droop converter controls Q and is never held.
    @test dcn.converter_mode[c1] == PF.ControlVdcQ
    @test dcn.node_vdc[dcn.converter_dc_node_ix[c1], 1] ≈ 1.05 atol = 1e-7
    @test dcn.q_limit_side[[c1, c2], 1] == [1, 0]
    @test dcn.q_c[[c1, c2], 1] ≈ [0.05, 0.0] atol = 1e-7
    table = PF.mtdc_results_dataframe(sys, data, dcn, 100.0, 1)
    row = only(filter(r -> r.converter_name == "ic1", eachrow(table)))
    @test row.mode == "ControlVdc"
    @test row.Q ≈ 5.0 atol = 1e-5
end

@testset "VSC Q limits: write, load and solve again" begin
    pf = _vsc_limit_model(ACPowerFlow)
    sys = _vsc_vac_system()
    source = _solved_vsc_data(pf, sys)
    dir = write_outputs(joinpath(mktempdir(), "artifact"), source, sys)
    target = PowerFlowData(pf, sys)
    load_outputs!(target, dir, sys)
    @test solve_power_flow!(target)
    @test PF.get_dc_network(target).q_limit_side == PF.get_dc_network(source).q_limit_side
    _test_same_vsc_solution(target, source)
end

@testset "VSC Q limits: a state snapshot keeps the held converters" begin
    data = _solved_vsc_data(_vsc_limit_model(ACPowerFlow), _vsc_vac_system())
    snapshot = PF._snapshot_state(data, 1)
    PF._reset_q_limit_state!(data, 1)
    @test all(iszero, PF.get_dc_network(data).q_limit_side)
    PF._restore_state!(data, 1, snapshot)
    @test PF.get_dc_network(data).q_limit_side[:, 1] == [0, 1]
end

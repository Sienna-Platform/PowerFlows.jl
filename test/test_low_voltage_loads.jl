# Power that a load `P0 + k·V` draws at voltage `V`, from its current: the reference for the solver.
_drawn(::PF.StrictConstantPower, P0, k, V) = P0 + k * V
function _drawn(m::PF.EllipticalLoadModel, P0, k, V)
    I_power = P0 / V
    if V < m.v_break
        u = V / m.v_break
        I_power = P0 / m.v_break * sqrt(4u - 3u^2)
    end
    I_const = k
    if V < 0.5
        u = V / 0.5
        I_const = k * sqrt(1 - (1 - u)^2)
    end
    return V * (I_power + I_const)
end
_drawn(m::PF.ConstantImpedanceLoadModel, P0, k, V) =
    P0 * min(V / m.v_break, 1.0)^2 + k * V

const LOW_VOLTAGE_MODELS =
    (PF.EllipticalLoadModel(), PF.ConstantImpedanceLoadModel(; v_break = 0.75))

const LOW_VOLTAGE_FORMULATIONS = (
    (ACPolarPowerFlow, PF.ACPowerFlowResidual, PF.ACPowerFlowJacobian),
    (ACRectangularPowerFlow, PF.ACRectangularCIResidual,
        PF.ACRectangularCIJacobian),
    (ACMixedPowerFlow, PF.ACMixedCPBResidual, PF.ACMixedCPBJacobian),
)

# REF 1 ── PQ 2 ── PV 3, a load with all three ZIP parts at each bus. `v` is the setpoint of the REF
# and the PV bus.
function _low_voltage_system(; v = 1.0, scale = 1.0)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, v)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, v)
    _add_simple_line!(sys, b1, b2, 0.02, 0.25, 0.02)
    _add_simple_line!(sys, b2, b3, 0.03, 0.4, 0.02)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b3, 0.2, 0.0)
    for (b, s) in ((b1, 1.0), (b2, 8.0), (b3, 1.0))
        _add_simple_zip_load!(sys, b;
            constant_power_active_power = 1.0 * s * scale,
            constant_power_reactive_power = 0.5 * s * scale,
            constant_current_active_power = 0.3 * s * scale,
            constant_current_reactive_power = 0.2 * s * scale,
            constant_impedance_active_power = 0.1,
            constant_impedance_reactive_power = 0.05)
    end
    return sys
end

_low_voltage_params(m; kwargs...) = PF.SolutionParameters(;
    low_voltage_load_model = m, vm_validation_range = (min = 0.0, max = 2.0), kwargs...,
)

# Largest difference between `V·conj(Y·V)` and generation less the drawn load.
function _low_voltage_mismatch(m, data)
    Vm = data.bus_magnitude[:, 1]
    V = Vm .* cis.(data.bus_angles[:, 1])
    S = V .* conj.(ComplexF64.(data.power_network_matrix.data) * V)
    P =
        _drawn.(Ref(m), data.bus_active_power_withdrawals[:, 1],
            data.bus_active_power_constant_current_withdrawals[:, 1], Vm)
    Q =
        _drawn.(Ref(m), data.bus_reactive_power_withdrawals[:, 1],
            data.bus_reactive_power_constant_current_withdrawals[:, 1], Vm)
    P .+= data.bus_active_power_constant_impedance_withdrawals[:, 1] .* Vm .^ 2
    Q .+= data.bus_reactive_power_constant_impedance_withdrawals[:, 1] .* Vm .^ 2
    gen =
        complex.(
            data.bus_active_power_injections[:, 1], data.bus_reactive_power_injections[
                :,
                1,
            ])
    return maximum(abs, S .- (gen .- complex.(P, Q))), P, Q
end

@testset "low-voltage load curves" begin
    for m in (LOW_VOLTAGE_MODELS..., PF.StrictConstantPower()),
        V in (0.05, 0.2, 0.4, 0.499, 0.501, 0.6, 0.69, 0.71, 0.8, 1.0)

        a, da, b, db = PF._load_cut_factors(PF.LoadCut(m), V)
        @test 1 - a ≈ _drawn(m, 1.0, 0.0, V) atol = 1e-12
        @test V - b ≈ _drawn(m, 0.0, 1.0, V) atol = 1e-12
        h = 1e-7
        ap, _, bp, _ = PF._load_cut_factors(PF.LoadCut(m), V + h)
        am, _, bm, _ = PF._load_cut_factors(PF.LoadCut(m), V - h)
        @test da ≈ (ap - am) / 2h atol = 1e-5
        @test db ≈ (bp - bm) / 2h atol = 1e-5
    end
    for m in LOW_VOLTAGE_MODELS
        # No load and no slope at V = 0. The drawn load depends on |V|.
        @test PF._load_cut_factors(PF.LoadCut(m), 0.0)[1:3] == (1.0, 0.0, 0.0)
        a, da, _, _ = PF._load_cut_factors(PF.LoadCut(m), 0.2)
        @test all(PF._load_cut_factors(PF.LoadCut(m), -0.2)[1:2] .≈ (a, -da))
    end
    V_minus_b(V) = V - PF._load_cut_factors(PF.LoadCut(PF.EllipticalLoadModel()), V)[3]
    @test V_minus_b(-0.2) ≈ V_minus_b(0.2)
    # The ellipse is C1 at both thresholds. The constant impedance is only continuous.
    ellipse = PF.EllipticalLoadModel()
    @test all(<(1e-6), abs.(PF._load_cut_factors(PF.LoadCut(ellipse), 0.7 - 1e-9)[1:2]))
    @test all(<(1e-6), abs.(PF._load_cut_factors(PF.LoadCut(ellipse), 0.5 - 1e-9)[3:4]))
    @test PF._load_cut_factors(PF.LoadCut(PF.ConstantImpedanceLoadModel()), 0.7 - 1e-9)[1] <
          1e-8
    for T in (PF.EllipticalLoadModel, PF.ConstantImpedanceLoadModel), v in (0.0, -0.1, 1.1)
        @test_throws ArgumentError T(; v_break = v)
    end
end

@testset "low-voltage loads: Jacobian matches finite differences" begin
    for (F, R, J) in LOW_VOLTAGE_FORMULATIONS,
        m in LOW_VOLTAGE_MODELS,
        v2 in (0.3, 0.6, 0.9)

        pf = F{NewtonRaphsonACPowerFlow}(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, _low_voltage_system(; v = 0.65))
        ix = PF.get_bus_lookup(data)[2]
        data.bus_magnitude[ix, 1] = v2
        data.bus_angles[:, 1] .= [0.0, -0.2, 0.1]
        residual = R(data, 1)
        x0 = PF.calculate_x0(data, 1)
        h = 1e-6
        Jfd = reduce(hcat, map(eachindex(x0)) do j
            step = zeros(length(x0))
            step[j] = h
            residual(data, x0 + step, 1)
            Rp = copy(residual.Rv)
            residual(data, x0 - step, 1)
            return (Rp - residual.Rv) / 2h
        end)
        residual(data, x0, 1)
        jac = J(data, residual, 1)
        jac(data, 1)
        @testset "$(nameof(F)), $(nameof(typeof(m))), V = $v2" begin
            @test maximum(abs, Matrix(jac.Jv) - Jfd) <= 1e-6 * max(1.0, maximum(abs, Jfd))
        end
    end
end

@testset "low-voltage loads: constant impedance matches the closed form" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b1, b2, 0.02, 0.4, 0.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_zip_load!(sys, b2;
        constant_power_active_power = 12.0, constant_power_reactive_power = 6.0)
    m = PF.ConstantImpedanceLoadModel()
    data = PowerFlowData(
        ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m; tol = 1e-11)),
        sys)
    @test solve_power_flow!(data)
    Y_line = 1 / complex(0.02, 0.4)
    Y_load = complex(1.2, -0.6) / 0.7^2
    V2 = Y_line / (Y_line + Y_load)
    @test abs(V2) < 0.7
    @test data.bus_magnitude[:, 1] ≈ [1.0, abs(V2)] atol = 1e-8
    @test data.bus_angles[:, 1] ≈ [0.0, angle(V2)] atol = 1e-8
end

@testset "low-voltage loads: every formulation and solver agrees" begin
    models = [
        ACPolarPowerFlow{NewtonRaphsonACPowerFlow},
        ACPolarPowerFlow{TrustRegionACPowerFlow},
        ACPolarPowerFlow{LevenbergMarquardtACPowerFlow},
        ACPolarPowerFlow{RobustHomotopyPowerFlow},
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow},
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow},
    ]
    # `v = 0.65` also puts the REF and the PV bus below the threshold.
    for m in LOW_VOLTAGE_MODELS, (v, scale) in ((1.0, 1.6), (0.65, 0.5))
        sys = _low_voltage_system(; v = v, scale = scale)
        solved = map(models) do F
            data = PowerFlowData(F(; solution_parameters = _low_voltage_params(m)), sys)
            @testset "$F, $(nameof(typeof(m))), v = $v" begin
                @test @test_logs (:warn, r"reduced the load") match_mode = :any solve_power_flow!(
                    data)
                @test first(_low_voltage_mismatch(m, data)) < 1e-7
            end
            return data
        end
        @test solved[1].bus_magnitude[PF.get_bus_lookup(solved[1])[2], 1] < m.v_break
        for data in solved[2:end]
            for f in (:bus_magnitude, :bus_angles, :bus_active_power_injections,
                :bus_reactive_power_injections)
                @test getfield(data, f) ≈ getfield(solved[1], f) atol = 1e-6
            end
        end
    end
end

# Solve `time_steps` from `x0` without the correction of the start, so that the solve itself ends at
# the negative root. Return whether each step converged.
function _solve_uncorrected!(data, x0; time_steps = [1])
    pf = PF.get_pf(data)
    kwargs = merge(PF.get_solver_kwargs(pf), (; x0))
    flows = Base.RefValue{PF.ArcFlowScratch}()
    logs, ok = Test.collect_test_logs(; min_level = Logging.Debug) do
        all(time_steps) do t
            PF._reset_q_limit_state!(data, t)
            result = PF._solve_column!(
                data, pf, t, flows, PF.get_controlled_devices(data), kwargs)
            data.exit_status[t] = result.status
            return PF._is_converged(result.status)
        end
    end
    # Each step must end negative before the last solve.
    @test all(time_steps) do t
        any(l -> l.message == "Time step $t ended with a negative voltage magnitude", logs)
    end
    return ok
end

@testset "a root with a negative voltage magnitude is written as its mirror" begin
    sys = _low_voltage_system(; scale = 0.2)
    for m in (PF.StrictConstantPower(), LOW_VOLTAGE_MODELS...)
        pf = ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, sys)
        # Constant power and constant impedance only: (−V, θ + π) is then the same state.
        data.bus_active_power_constant_current_withdrawals .= 0.0
        data.bus_reactive_power_constant_current_withdrawals .= 0.0
        @test solve_power_flow!(data)
        ix = PF.get_bus_lookup(data)[2]
        V, θ = data.bus_magnitude[ix, 1], data.bus_angles[ix, 1]
        x0 = PF.calculate_x0(data, 1)
        x0[2 * ix - 1] *= -1
        x0[2 * ix] += pi
        @test _solve_uncorrected!(data, x0)
        @test data.bus_magnitude[ix, 1] ≈ V
        @test data.bus_angles[ix, 1] ≈ θ
    end
    # With a constant-current load that keeps its sign, the mirror is only a start point: the second
    # solve goes on to the solution.
    for m in (PF.StrictConstantPower(), PF.ConstantImpedanceLoadModel(; v_break = 0.75))
        pf = ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, _low_voltage_system())
        @test solve_power_flow!(data)
        ix = PF.get_bus_lookup(data)[2]
        V, θ = data.bus_magnitude[ix, 1], data.bus_angles[ix, 1]
        x0 = PF.calculate_x0(data, 1)
        x0[2 * ix - 1] = -0.95
        x0[2 * ix] = pi
        @test _solve_uncorrected!(data, x0)
        @test data.bus_magnitude[ix, 1] ≈ V
        @test data.bus_angles[ix, 1] ≈ θ
    end
end

@testset "low-voltage loads: a case with no solution at constant power converges" begin
    sys = _low_voltage_system(; scale = 2.0)
    strict = PowerFlowData(
        ACPolarPowerFlow(;
            solution_parameters = _low_voltage_params(PF.StrictConstantPower()),
        ),
        sys)
    ok =
        @test_logs (:error, r"did not converge") match_mode = :any solve_power_flow!(strict)
    @test !ok
    # A fixed shunt is not a load: the results report it in full.
    bus = PSY.get_component(ACBus, sys, "bus_2")
    PSY.add_component!(sys, PSY.FixedAdmittance("shunt", true, bus, 0.01 + 0.03im))
    for m in LOW_VOLTAGE_MODELS
        pf = ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        ix = PF.get_bus_lookup(data)[2]
        @test data.bus_magnitude[ix, 1] < m.v_break
        shunt = conj(0.01 + 0.03im) * data.bus_magnitude[ix, 1]^2
        # The bus results give the load that the bus draws.
        _, P, Q = _low_voltage_mismatch(m, data)
        P[ix] += real(shunt)
        Q[ix] += imag(shunt)
        res = PF.write_results(pf, sys, data, 1, PF.FlowReporting.ARC_FLOWS)["bus_results"]
        @test res.P_load ≈ 100 .* P atol = 1e-6
        @test res.Q_load ≈ 100 .* Q atol = 1e-6
    end
end

@testset "low-voltage loads: off-area load of the net interchange" begin
    load = PF.OffAreaLoad("load", 1, -1.0, 1, [0.2], [0.1], [0.08])
    for m in (LOW_VOLTAGE_MODELS..., PF.StrictConstantPower()), V in (0.3, 0.6, 0.9)
        p(v) = PF._off_area_load_active_power(PF.LoadCut(m), load, [v], 1)
        @test p(V) ≈ -(_drawn(m, 0.2, 0.1, V) + 0.08 * V^2)
        @test PF._off_area_load_dV(PF.LoadCut(m), load, [V], 1) ≈
              (p(V + 1e-6) - p(V - 1e-6)) / 2e-6 atol =
            1e-6
    end
end

@testset "low-voltage loads: residual and Jacobian do not allocate" begin
    for (F, R, J) in LOW_VOLTAGE_FORMULATIONS,
        m in (LOW_VOLTAGE_MODELS..., PF.StrictConstantPower())

        pf = F{NewtonRaphsonACPowerFlow}(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, _low_voltage_system(; v = 0.65))
        residual = R(data, 1)
        x0 = PF.calculate_x0(data, 1)
        residual(data, x0, 1)
        jac = J(data, residual, 1)
        jac(data, 1)
        @test iszero(@allocated residual(data, x0, 1))
        @test iszero(@allocated jac(data, 1))
    end
end

@testset "low-voltage loads: settings" begin
    ellipse = _low_voltage_params(PF.EllipticalLoadModel())
    @test_throws ArgumentError ACPolarPowerFlow{GeneralizedAdmittanceACPowerFlow}(;
        solution_parameters = ellipse)
    data = PowerFlowData(ACPolarPowerFlow(), _low_voltage_system(; scale = 0.1))
    @test_throws ArgumentError solve_power_flow!(
        data; low_voltage_load_model = PF.EllipticalLoadModel())
    # A locked FACTS device would lose its reactive power as a load does.
    sys = _low_voltage_system(; scale = 0.1)
    fd = _add_facts_shunt!(sys, 2)
    data = PowerFlowData(ACPolarPowerFlow(; solution_parameters = ellipse), sys)
    @test_throws ArgumentError PF.add_reactive_power!(data, fd, [0.1])
    PF.add_reactive_power!(data, fd, [0.0])
    # A PQBRAK above zero selects the ellipse, and zero selects the constant power.
    for (m, pqbrak, read_back) in (
        (PF.StrictConstantPower(), 0.0, PF.StrictConstantPower()),
        (
            PF.EllipticalLoadModel(; v_break = 0.6),
            0.6,
            PF.EllipticalLoadModel(; v_break = 0.6),
        ),
        (
            PF.ConstantImpedanceLoadModel(; v_break = 0.8),
            0.8,
            PF.EllipticalLoadModel(; v_break = 0.8),
        ),
    )
        values =
            PF.solution_record_values(ACPolarPowerFlow(), _low_voltage_params(m), 100.0)
        @test values.pqbrak == pqbrak
        @test PF.solution_parameters(values, 100.0).low_voltage_load_model == read_back
    end
end

# The solved values of the buses, the branches and the features.
function _solved_state(data)
    dcn = PF.get_dc_network(data)
    aid = data.area_interchange
    net_interchange = map(aid.pristine_areas) do area
        PF._area_net_interchange(aid.pristine_ties, aid.pristine_dc_ties,
            aid.pristine_off_area_loads, area.tail_ix, data, 1)
    end
    lcc = data.lcc
    return map(
        copy,
        (;
            data.bus_magnitude, data.bus_angles, data.bus_active_power_injections,
            data.bus_reactive_power_injections, data.arc_active_power_flow_from_to,
            data.arc_active_power_flow_to_from, data.arc_reactive_power_flow_from_to,
            data.arc_reactive_power_flow_to_from, data.arc_angle_differences,
            rectifier_tap = lcc.rectifier.tap, inverter_tap = lcc.inverter.tap,
            rectifier_angle = lcc.rectifier.thyristor_angle,
            inverter_angle = lcc.inverter.thyristor_angle, dcn.p_c, dcn.q_c, dcn.node_vdc,
            aid.delta_p, net_interchange,
            device_settings = PF.get_controlled_device_results(data).final,
            data.exit_status,
        ),
    )
end

function _check_same_state(data, expected)
    actual = _solved_state(data)
    @test all(>(0.0), actual.bus_magnitude)
    @test actual.exit_status == expected.exit_status
    for name in filter(!=(:exit_status), keys(expected))
        @testset "$name" begin
            @test actual[name] ≈ expected[name] atol = 1e-8
        end
    end
    return
end

# Solve the data of `make`, then solve `time_steps` again from a start with `buses` at (−V, θ + π):
# once with the correction of the start, and once without it. The start is that of the first of the
# `time_steps`.
function _check_mirrored_solve(make, buses; time_steps = [1])
    data = make()
    @test solve_power_flow!(data)
    expected = _solved_state(data)
    ixs = [PF.get_bus_lookup(data)[b] for b in buses]
    x0 = PF.calculate_x0(data, first(time_steps))
    for ix in ixs
        x0[2 * ix - 1] *= -1
        x0[2 * ix] += pi
    end
    given = copy(x0)
    @test_logs (:warn, r"start in x0 .* negative voltage magnitude") match_mode = :any @test solve_power_flow!(
        data; x0, time_steps)
    @test x0 == given
    _check_same_state(data, expected)
    @test _solve_uncorrected!(data, x0; time_steps)
    _check_same_state(data, expected)
    return
end

# Each solve of this solver converges to a negative voltage.
struct _NegativeRootSolver <: PF.ACPowerFlowSolverType end
function PF._newton_power_flow(
    ::ACPolarPowerFlow{_NegativeRootSolver}, data::PF.ACPowerFlowData, ts::Int; kwargs...,
)
    data.bus_magnitude[findfirst(==(ACBusTypes.PQ), data.bus_type[:, ts]), ts] = -1.0
    return true
end

@testset "review fixes: solver" begin
    @testset "a negative voltage with an LCC" begin
        _check_mirrored_solve(
            () -> PowerFlowData(ACPolarPowerFlow(), first(simple_lcc_system())), (2, 3))
    end

    @testset "a negative voltage with a VSC line" begin
        _check_mirrored_solve(
            () -> PowerFlowData(ACPolarPowerFlow(), _build_vsc_pq_system()), (4, 5, 7))
    end

    @testset "a negative voltage with a DC network" begin
        _check_mirrored_solve(
            () -> PowerFlowData(ACPolarPowerFlow(), _build_mtdc_system()), (4, 5, 7))
    end

    @testset "a negative voltage with area interchange" begin
        pf = ACPolarPowerFlow(; net_interchange_control = true)
        _check_mirrored_solve(
            () -> PowerFlowData(pf, _three_area_transfer_fixture()), (4, 5, 7))
    end

    @testset "a negative voltage with a switched shunt and a FACTS device" begin
        _check_mirrored_solve(
            () -> PowerFlowData(_engine_pf(), _engine_fixture()), (9, 14))
    end

    @testset "a negative voltage with a tap and a shunt, $(nameof(typeof(mode)))" for mode in
                                                                                      (
        PF.ContinuousControl(), PF.DiscreteControl())
        pf = ACPolarPowerFlow(; device_control = mode)
        _check_mirrored_solve(
            () -> PowerFlowData(pf, _make_solvable_tap_shunt_system()), (2, 3))
    end

    # The devices of one bus act in turn, each with its own solve.
    @testset "a negative voltage at a bus with two devices, $(nameof(typeof(mode)))" for mode in
                                                                                         (
        PF.ContinuousControl(), PF.DiscreteControl())
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 14)
        _add_switched_shunt!(sys, 14; voltage_setpoint = 1.0, deadband = 0.0)
        pf = ACPolarPowerFlow(; device_control = mode)
        _check_mirrored_solve(() -> PowerFlowData(pf, sys), (14,))
    end

    @testset "a negative voltage in a stage of the ε-continuation, $(nameof(typeof(mode)))" for mode in
                                                                                                (
        PF.ContinuousControl(), PF.DiscreteControl())
        sys = _make_ieee14_scaled_load_system(1.1)
        _add_facts_shunt!(sys, 14; max_shunt_current = 5.0)
        _add_switched_shunt!(sys, 14; n_steps = 8, mvar_per_step = 5.0, deadband = 0.0)
        pf = ACPolarPowerFlow(; device_control = mode)
        make = () -> PowerFlowData(pf, sys)
        _check_mirrored_solve(make, (4,))
        # The start must reach the ε-continuation, or the test does not cover it.
        data = make()
        @test solve_power_flow!(data)
        x0 = PF.calculate_x0(data, 1)
        ix = PF.get_bus_lookup(data)[4]
        x0[2 * ix - 1] *= -1
        x0[2 * ix] += pi
        @test _solve_uncorrected!(data, x0)
        @test data.inner_control.epsilon_continuations[1] > 0
    end

    @testset "a second negative root fails the step" begin
        sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
        pf = ACPolarPowerFlow{_NegativeRootSolver}()
        data = PowerFlowData(pf, sys)
        @test_logs (:error, r"below the floor") match_mode = :any @test !PF._inner_solve!(
            pf, data, 1)
    end

    @testset "a negative voltage with distributed slack" begin
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
        ref_generator = first(
            get_components(
                g -> get_bustype(get_bus(g)) == ACBusTypes.REF, ThermalStandard, sys),
        )
        set_active_power_setpoint!(ref_generator, 20.0u"MW")
        pf = ACPolarPowerFlow(;
            correct_bustypes = true, distribute_slack_proportional_to_headroom = true)
        _check_mirrored_solve(() -> PowerFlowData(pf, sys), (4, 5, 7))
    end

    @testset "a negative voltage with TrustRegionACPowerFlow" begin
        sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
        pf = ACPolarPowerFlow{TrustRegionACPowerFlow}()
        _check_mirrored_solve(() -> PowerFlowData(pf, sys), (4, 5, 7))
    end

    # `x0` applies to each solved step, so a solve of one step gives one negative step.
    @testset "a negative voltage with time steps $time_steps, n_threads = $n_threads" for (
        time_steps, n_threads) in (
        ([1, 2, 3], 1),
        ([1, 2, 3], 2),
        ([2], 1),
    )
        sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
        pf = ACPolarPowerFlow(;
            time_steps = 3, solution_parameters = SolutionParameters(; n_threads))
        make = () -> begin
            data = PowerFlowData(pf, sys)
            prepare_ts_data!(data, 3)
            return data
        end
        _check_mirrored_solve(make, (4, 5, 7); time_steps)
    end

    @testset "two buses with a negative voltage magnitude" begin
        sys = _low_voltage_system(; scale = 0.2)
        bus_3 = PSY.get_component(ACBus, sys, "bus_3")
        bus_4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0)
        _add_simple_line!(sys, bus_3, bus_4, 0.02, 0.2, 0.0)
        _add_simple_load!(sys, bus_4, 0.2, 0.1)
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        data.bus_active_power_constant_current_withdrawals .= 0.0
        data.bus_reactive_power_constant_current_withdrawals .= 0.0
        @test solve_power_flow!(data)
        ixs = [PF.get_bus_lookup(data)[b] for b in (2, 4)]
        V = data.bus_magnitude[ixs, 1]
        x0 = PF.calculate_x0(data, 1)
        for ix in ixs
            x0[2 * ix - 1] *= -1
            x0[2 * ix] += pi
        end
        @test _solve_uncorrected!(data, x0)
        @test data.bus_magnitude[ixs, 1] ≈ V
    end

    @testset "the factors of a mirrored solution" begin
        sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
        for kwargs in ((;), (; check_reactive_power_limits = true))
            data = PowerFlowData(
                ACPolarPowerFlow(; correct_bustypes = true,
                    calculate_loss_factors = true,
                    calculate_voltage_stability_factors = true, kwargs...), sys)
            @test solve_power_flow!(data)
            V, θ = copy(data.bus_magnitude), copy(data.bus_angles)
            loss = copy(data.loss_factors)
            stability = copy(data.voltage_stability_factors)
            x0 = PF.calculate_x0(data, 1)
            for ix in findall(==(ACBusTypes.PQ), data.bus_type[:, 1])[1:3]
                x0[2 * ix - 1] *= -1
                x0[2 * ix] += pi
            end
            @test _solve_uncorrected!(data, x0)
            @test data.bus_magnitude ≈ V
            @test data.bus_angles ≈ θ
            @test data.loss_factors ≈ loss
            @test data.voltage_stability_factors ≈ stability
        end
    end

    @testset "a mirrored bus past π keeps the angle of its neighbors" begin
        # Five lines at about 50 degrees each, then two PQ buses.
        sys = System(100.0)
        buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
        _add_simple_source!(sys, first(buses), 0.0, 0.0)
        for n in 2:6
            push!(buses, _add_simple_bus!(sys, n, ACBusTypes.PV, 230, 1.0))
            _add_simple_source!(sys, last(buses), 0.0, 0.0)
        end
        for n in 7:8
            push!(buses, _add_simple_bus!(sys, n, ACBusTypes.PQ, 230, 1.0))
        end
        for (from, to) in zip(buses[1:(end - 1)], buses[2:end])
            _add_simple_line!(sys, from, to, 0.0, 0.4, 0.0)
        end
        _add_simple_load!(sys, buses[6], 180.0, 0.0)
        _add_simple_load!(sys, buses[8], 10.0, 0.0)
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        x0 = PF.calculate_x0(data, 1)
        ixs = [PF.get_bus_lookup(data)[n] for n in 1:8]
        for (n, ix) in enumerate(ixs[2:end])
            x0[2 * ix] = -0.86 * min(n, 5)
        end
        @test solve_power_flow!(data; x0 = x0)
        V, θ = copy(data.bus_magnitude), copy(data.bus_angles)
        differences = copy(data.arc_angle_differences)
        @test minimum(θ) < -pi
        x0 = PF.calculate_x0(data, 1)
        for ix in ixs[7:8]
            x0[2 * ix - 1] *= -1
            x0[2 * ix] += pi
        end
        @test _solve_uncorrected!(data, x0)
        @test data.bus_magnitude ≈ V
        @test data.bus_angles ≈ θ
        @test data.arc_angle_differences ≈ differences
    end

    @testset "a start with a negative voltage in the data, $F" for F in (
        ACPolarPowerFlow, ACRectangularPowerFlow{NewtonRaphsonACPowerFlow})
        sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
        data = PowerFlowData(F(), sys)
        @test solve_power_flow!(data)
        V, θ = copy(data.bus_magnitude), copy(data.bus_angles)
        ixs = [PF.get_bus_lookup(data)[b] for b in (2, 4, 5)]
        data.bus_magnitude[ixs, 1] .*= -1
        data.bus_angles[ixs, 1] .+= pi
        @test_logs (:warn, r"start in PowerFlowData .*negative voltage magnitude at 3 bus") match_mode =
            :any @test solve_power_flow!(
            data)
        @test data.bus_magnitude ≈ V
        @test data.bus_angles ≈ θ
        # The corrected start is the solution.
        @test data.iterations[1] <= 1
    end

    # A solve returns a bus that a Q limit switched to PV first. Its slot of `x0` then holds Q.
    @testset "a negative Q in x0 is not a negative voltage, n_threads = $n_threads" for n_threads in
                                                                                        (
        1,
        2,
    )
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        for g in PSY.get_components(PSY.ThermalStandard, sys)
            PSY.set_reactive_power_limits!(g, (min = -0.01u"SU", max = 0.05u"SU"))
        end
        pf = ACPolarPowerFlow(;
            time_steps = 3, check_reactive_power_limits = true, correct_bustypes = true,
            solution_parameters = SolutionParameters(; n_threads))
        make = () -> begin
            data = PowerFlowData(pf, sys)
            prepare_ts_data!(data, 3)
            return data
        end
        data = make()
        solve_power_flow!(data)
        ix = findfirst(view(data.q_limit_flipped, :, 3))
        @test !isnothing(ix)
        x0 = PF.calculate_x0(make(), 1)
        x0[2 * ix - 1] = -0.1
        logs, _ = Test.collect_test_logs(; min_level = Logging.Warn) do
            solve_power_flow!(data; x0)
        end
        @test !any(l -> occursin("negative voltage", string(l.message)), logs)

        # The correction reads the bus types: after the reset the slot holds Q and stays.
        data = make()
        solve_power_flow!(data)
        correct(d) = PF._correct_negative_x0(pf, d, 3, x0, (; x0)).x0[2 * ix - 1]
        @test correct(data) == 0.1
        PF._reset_q_limit_state!(data, 3)
        @test correct(data) == -0.1

        # The reset writes the setpoint over a negative magnitude and keeps the flipped angle, so
        # the correction of the data comes first.
        data = make()
        @test solve_power_flow!(data)
        V, θ = copy(data.bus_magnitude), copy(data.bus_angles)
        data.bus_magnitude[ix, 3] *= -1
        data.bus_angles[ix, 3] += pi
        @test_logs (:warn, r"start in PowerFlowData for time step 3 has a negative") match_mode =
            :any @test solve_power_flow!(
            data)
        @test data.bus_magnitude ≈ V
        @test data.bus_angles ≈ θ
    end

    @testset "an output rejects a negative voltage magnitude" begin
        sys = _low_voltage_system(; scale = 0.2)
        pf = ACPolarPowerFlow()
        data = PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        ix = PF.get_bus_lookup(data)[2]
        for (field, value) in ((data.bus_magnitude, -0.9), (data.bus_angles, NaN))
            saved = field[ix, 1]
            field[ix, 1] = value
            @test_throws "Bus 2 holds the voltage" PF.write_outputs(mktempdir(), data, sys)
            @test_throws "Bus 2 holds the voltage" PF.write_results(
                pf, sys, data, 1, PF.FlowReporting.ARC_FLOWS)
            exporter = PF.PSSEExporter(sys, :v35, mktempdir())
            @test_throws "Bus 2 holds the voltage" PF.update_exporter!(exporter, data)
            field[ix, 1] = saved
        end
        @test PF.write_outputs(mktempdir(), data, sys) isa AbstractString
    end

    @testset "a zero voltage magnitude is not a solution" begin
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        _add_simple_line!(sys, b1, b2, 0.02, 0.4, 0.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_zip_load!(sys, b2;
            constant_power_active_power = 1.0, constant_power_reactive_power = 0.5)
        params = _low_voltage_params(PF.EllipticalLoadModel())
        for (F, x_b2) in (
            (ACPolarPowerFlow, [0.02]),
            (ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}, [0.02, 0.0]),
        )
            data = PowerFlowData(F(; solution_parameters = params), sys)
            x0 = PF.calculate_x0(data, 1)
            x0[3:(2 + length(x_b2))] .= x_b2
            ok =
                @test_logs (:error, r"floor of 0.0001 pu") match_mode = :any solve_power_flow!(
                    data; x0 = x0)
            @test !ok
        end
    end

    @testset "the constant-current draw depends on |V| below zero" begin
        cut = PF.LoadCut(PF.EllipticalLoadModel())
        drawn(V) = V - PF._load_cut_factors(cut, V)[3]
        for V in (0.5, -0.5)
            @test drawn(V - 1e-9) ≈ drawn(V + 1e-9) atol = 1e-6
        end
        for V in (-0.9, -0.3)
            @test drawn(V) ≈ drawn(-V)
            h = 1e-7
            db = PF._load_cut_factors(cut, V)[4]
            @test db ≈
                  (
                PF._load_cut_factors(cut, V + h)[3] -
                PF._load_cut_factors(cut, V - h)[3]
            ) / 2h atol = 1e-5
        end
    end

    @testset "one load-cut warning for each solve" begin
        for n_threads in (1, 2)
            params = _low_voltage_params(PF.EllipticalLoadModel(); n_threads)
            data = PowerFlowData(
                ACPolarPowerFlow(; time_steps = 12, solution_parameters = params),
                _low_voltage_system(; scale = 1.6))
            logs, _ = Test.collect_test_logs() do
                @test solve_power_flow!(data)
                @test solve_power_flow!(data)
            end
            cut_logs = [l.message for l in logs if occursin("reduced the load", l.message)]
            @test length(cut_logs) == 2
            @test occursin("12 of 12 time step(s)", first(cut_logs))
        end
    end

    @testset "a locked FACTS device on a removed bus is skipped" begin
        sys = _low_voltage_system(; scale = 0.1)
        _add_simple_bus!(sys, 4, ACBusTypes.ISOLATED, 230)
        fd = _add_facts_shunt!(sys, 4)
        params = _low_voltage_params(PF.EllipticalLoadModel())
        data = PowerFlowData(ACPolarPowerFlow(; solution_parameters = params), sys)
        @test isnothing(PF.add_reactive_power!(data, fd, [0.1]))
    end

    @testset "the generalized admittance message names the setting" begin
        @test_throws "SolutionParameters(; low_voltage_load_model = StrictConstantPower())" ACPolarPowerFlow{
            GeneralizedAdmittanceACPowerFlow,
        }(;
            solution_parameters = _low_voltage_params(PF.EllipticalLoadModel()))
    end
end

# The load records of a raw file: `(PL, QL)` summed by bus number.
function _raw_nominal_loads(raw_path)
    lines = readlines(raw_path)
    first_line = findfirst(l -> occursin("Begin Load Data", l), lines)
    last_line = findfirst(l -> occursin("End of Load Data", l), lines)
    loads = Dict{Int, Tuple{Float64, Float64}}()
    for line in lines[(first_line + 1):(last_line - 1)]
        startswith(line, "@!") && continue
        fields = strip.(split(line, ','))
        bus = parse(Int, fields[1])
        P, Q = get(loads, bus, (0.0, 0.0))
        loads[bus] = (P + parse(Float64, fields[6]), Q + parse(Float64, fields[7]))
    end
    return loads
end

# REF 1 ── PQ 2 with only a constant-current load, which solves below 0.5 pu.
function _constant_current_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b1, b2, 0.02, 0.25, 0.02)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_zip_load!(sys, b2;
        constant_current_active_power = 30.0, constant_current_reactive_power = 15.0)
    return sys
end

# Solve, export, and give the PSS/E load model warnings with the exported raw path.
_export_solved(m, scale) = _export_solved_system(m, _low_voltage_system(; scale = scale))

function _export_solved_system(m, sys)
    pf = ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m))
    data = PowerFlowData(pf, sys)
    @test_logs min_level = Logging.Error solve_power_flow!(data)
    exporter = PSSEExporter(sys, :v35, mktempdir(); write_comments = true)
    PF.update_exporter!(exporter, data)
    logs, _ = Test.collect_test_logs(; min_level = Logging.Warn) do
        write_export(exporter, "case")
    end
    warnings = [l.message for l in logs if occursin("PQBRAK", l.message)]
    raw_path, _ = PF.get_psse_export_paths(joinpath(exporter.export_dir, "case"))
    return sys, warnings, raw_path
end

@testset "review fixes: outputs and export" begin
    for (m, scale, n_buses) in (
        (PF.StrictConstantPower(), 1.6, 0),
        (PF.ConstantImpedanceLoadModel(), 1.6, 1),
        (PF.ConstantImpedanceLoadModel(), 1.0, 0),
        (PF.EllipticalLoadModel(), 1.6, 0),
    )
        @testset "$(nameof(typeof(m))), scale = $scale" begin
            sys, warnings, raw_path = _export_solved(m, scale)
            if iszero(n_buses)
                @test isempty(warnings)
            else
                @test length(warnings) == 1
                @test occursin("$n_buses bus", only(warnings))
                @test occursin(string(nameof(typeof(m))), only(warnings))
            end
            loads = _raw_nominal_loads(raw_path)
            for load in PSY.get_components(PSY.StandardLoad, sys)
                bus = PSY.get_number(PSY.get_bus(load))
                @test loads[bus][1] ≈ PSY.get_constant_active_power(load, u"NU") rtol = 1e-6
                @test loads[bus][2] ≈ PSY.get_constant_reactive_power(load, u"NU") rtol =
                    1e-6
            end
        end
    end
    @testset "StrictConstantPower, a constant-current load below 0.5 pu" begin
        _, warnings, raw_path = _export_solved_system(
            PF.StrictConstantPower(), _constant_current_system())
        @test length(warnings) == 1
        @test occursin("1 bus", only(warnings))
        @test occursin("0.5 pu", only(warnings))
        @test occursin("PQBRAK=0.0,", read(raw_path, String))
    end
    for pqbrak in (-0.1, 1.1, NaN)
        values = PF.SolutionRecordValues(; pqbrak = pqbrak)
        @test_throws ArgumentError PF.solution_parameters(values, 100.0)
        @test_throws "GENERAL record field PQBRAK is $pqbrak" PF.solution_parameters(
            values, 100.0)
        @test_throws "0 to 1" PF.solution_parameters(values, 100.0)
    end
end

@testset "the default model exports PQBRAK = 0 and reads back" begin
    sys, warnings, raw_path = _export_solved(PF.StrictConstantPower(), 1.6)
    @test isempty(warnings)
    @test occursin("PQBRAK=0.0,", read(raw_path, String))
    params = PF.read_solution_parameters(raw_path)
    @test params.low_voltage_load_model == PF.StrictConstantPower()
    V2 = map((SolutionParameters(), params)) do p
        data = PowerFlowData(ACPolarPowerFlow(; solution_parameters = p), sys)
        @test solve_power_flow!(data)
        return data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
    end
    @test V2[1] < 0.7
    @test V2[2] ≈ V2[1]
end

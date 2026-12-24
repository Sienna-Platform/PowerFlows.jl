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

@testset "a root with a negative voltage magnitude is not a solution" begin
    sys = _low_voltage_system(; scale = 0.2)
    for m in (PF.StrictConstantPower(), LOW_VOLTAGE_MODELS...)
        pf = ACPolarPowerFlow(; solution_parameters = _low_voltage_params(m))
        data = PowerFlowData(pf, sys)
        # Constant power and constant impedance only: a constant-current load has no mirror root.
        data.bus_active_power_constant_current_withdrawals .= 0.0
        data.bus_reactive_power_constant_current_withdrawals .= 0.0
        ok = solve_power_flow!(data)
        @test ok
        x0 = PF.calculate_x0(data, 1)
        ix = PF.get_bus_lookup(data)[2]
        x0[2 * ix - 1] *= -1
        x0[2 * ix] += pi
        ok = @test_logs (:error, r"not positive") match_mode = :any solve_power_flow!(
            data; x0 = x0)
        @test !ok
        @test PF.get_exit_status(data) == [PF.ExitStatus.FAILED]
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
    # PQBRAK of a case file selects the ellipse, and the export writes it back.
    for (m, pqbrak) in (
        (PF.StrictConstantPower(), 0.7),
        (PF.EllipticalLoadModel(; v_break = 0.6), 0.6),
        (PF.ConstantImpedanceLoadModel(; v_break = 0.8), 0.8),
    )
        values =
            PF.solution_record_values(ACPolarPowerFlow(), _low_voltage_params(m), 100.0)
        @test values.pqbrak == pqbrak
        @test PF.solution_parameters(values, 100.0).low_voltage_load_model ==
              PF.EllipticalLoadModel(; v_break = pqbrak)
    end
    @test PF.solution_parameters(
        PF.SolutionRecordValues(; pqbrak = 0.0), 100.0).low_voltage_load_model ==
          PF.StrictConstantPower()
end

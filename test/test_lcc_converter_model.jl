# Two fixed-voltage buses joined by one LCC, with the data in ohms and kV of a PSS/E record.
function _psse_lcc_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.05)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.REF, 230, 1.03)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    lcc = _add_simple_lcc!(sys, b1, b2, 0.0, 0.0, 0.0)
    PSY.set_r!(lcc, 10.0)
    PSY.set_scheduled_dc_voltage!(lcc, 400.0)
    PSY.set_power_transfer_setpoint!(lcc, 5.0 * u"SU")
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(40)))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(40)))
    for prefix in ("rectifier", "inverter")
        set!(name, value) =
            getproperty(PSY, Symbol("set_$(prefix)_$(name)!"))(lcc, value)
        set!("bridges", 2)
        set!("rc", 0.3)
        set!("xc", 20.0)
        set!("base_voltage", 230.0)
        set!("transformer_ratio", 0.8)
        set!("tap_setting", 1.0125)
    end
    return sys, lcc
end

# P (MW) and Q (Mvar) at the AC side of a converter from the ohm and kV equations. `V_ideal` is the
# DC voltage before the loss in the commutation resistance, kV, and `I` the DC current, kA.
function _psse_converter_power(V_ideal, I, V_ac)
    N, Xc = 2, 20.0
    E = V_ac * 230.0 * 0.8 / 1.0125
    cos_a = (V_ideal + N * 3 * Xc * I / π) / (N * 3 * sqrt(2) / π * E)
    a = acos(cos_a)
    u = acos(cos_a - sqrt(2) * Xc * I / E) - a
    P = V_ideal * I
    tan_ϕ =
        (2u + sin(2a) - sin(2 * (a + u))) / (cos(2a) - cos(2 * (a + u)))
    return (a = a, P = P, Q = P * tan_ϕ)
end

@testset "LCC solution follows the ohm and kV equations, $F" for F in (
        ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow),
    rcomp in (0.0, 7.0, 10.0),
    setvl in (500.0, -500.0)

    sys, lcc = _psse_lcc_system()
    PSY.set_compounding_resistance!(lcc, rcomp)
    PSY.set_power_transfer_setpoint!(lcc, setvl / 100 * u"SU")
    # Fixed-point iteration on the voltages in kV: Vdi + I·RCOMP = VSCHD, Vdr = Vdi + I·RDC.
    I, Vdr, Vdi = 0.0, 400.0, 400.0
    for _ in 1:100
        if setvl > 0
            I = setvl / Vdr
        else
            I = -setvl / Vdi
        end
        Vdi = 400.0 - rcomp * I
        Vdr = Vdi + 10.0 * I
    end
    Rc = 2 * 2 * 0.3
    rectifier = _psse_converter_power(Vdr + Rc * I, I, 1.05)
    inverter = _psse_converter_power(Vdi - Rc * I, I, 1.03)
    if rcomp == 10.0 && setvl > 0
        @test Vdr ≈ 400.0
        @test I ≈ 500.0 / 400.0
    end

    data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(), sys)
    @test data.lcc.i_dc[1, 1] * 100 / 400.0 ≈ I
    PF._set_lcc_angles_from_taps!(data, 1)
    @test data.lcc.rectifier.thyristor_angle[1, 1] ≈ rectifier.a
    @test data.lcc.inverter.thyristor_angle[1, 1] ≈ inverter.a
    @test solve_power_flow!(data)
    @test 100 * data.lcc.arc_active_power_flow_from_to[1, 1] ≈ rectifier.P atol = 1e-5
    @test 100 * data.lcc.arc_active_power_flow_to_from[1, 1] ≈ -inverter.P atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_from_to[1, 1] ≈ rectifier.Q atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_to_from[1, 1] ≈ inverter.Q atol = 1e-5

    dc = PowerFlowData(DCPowerFlow(), sys)
    @test 100 * dc.lcc.arc_active_power_flow_from_to[1, 1] ≈ rectifier.P
    @test 100 * dc.lcc.arc_active_power_flow_to_from[1, 1] ≈ -inverter.P
end

@testset "LCC current control holds the current with a compounding resistance" begin
    sys, lcc = _psse_lcc_system()
    PSY.set_control_mode!(lcc, PSY.LCCControlMode.CURRENT)
    PSY.set_current_transfer_setpoint!(lcc, 1.2)
    PSY.set_compounding_resistance!(lcc, 7.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test data.lcc.i_dc[1, 1] ≈ 1.2 * 400.0 / 100
    @test solve_power_flow!(data)
    Vdi = 400.0 - 7.0 * 1.2
    Rc = 2 * 2 * 0.3
    @test 100 * data.lcc.arc_active_power_flow_from_to[1, 1] ≈
          (Vdi + (10.0 + Rc) * 1.2) * 1.2 atol = 1e-5
    @test 100 * data.lcc.arc_active_power_flow_to_from[1, 1] ≈ -(Vdi - Rc * 1.2) * 1.2 atol =
        1e-5
end

@testset "LCC power setpoint above the maximum of the compounded line is an error" begin
    sys, lcc = _psse_lcc_system()
    # Inverter power (400 − 10.0·I)·I has its maximum 4000 MW.
    PSY.set_compounding_resistance!(lcc, 10.0)
    PSY.set_power_transfer_setpoint!(lcc, -45.0 * u"SU")
    @test_throws r"TwoTerminalLCCLine LCC cannot transfer" PowerFlowData(ACPowerFlow(), sys)
    @test_throws r"TwoTerminalLCCLine LCC cannot transfer" PowerFlowData(DCPowerFlow(), sys)
end

# `Q = P·tan ϕ_o` in extended precision, where the closed form has no visible cancellation.
function _reference_lcc_q(t, I_dc, x_t, V, α)
    t, I_dc, x_t, V, α = big.((t, I_dc, x_t, V, α))
    K = sqrt(big(6)) / π
    w = V * t
    iszero(x_t) && return K * I_dc * w * sin(α)
    d = acos(max(cos(α) - sqrt(big(2)) * x_t * I_dc / w, big(-1)))
    return K / (4 * sqrt(big(2)) * x_t) * w^2 * (2 * (d - α) + sin(2α) - sin(2d))
end

@testset "LCC reactive power and its partials, x_t = $x_t, α = $α" for x_t in (
        0.0, 1e-12, 1e-9, 1e-6, 1e-4, 0.05, 0.3, 2.5),
    α in (0.01, 0.1, 0.3, 0.6)

    (V, t, I_dc) = (0.95, 1.2, 1.5)
    f(δ) = _reference_lcc_q(t + δ[2], I_dc, x_t, V + δ[1], α + δ[3])
    h = big(1e-15)
    e(i) = [h * (i == j) for j in 1:3]
    @test PF._calculate_Q_lcc(t, I_dc, x_t, V, α) ≈ f(zeros(3)) atol = 1e-12
    dQ = PF._calculate_dQ_lcc(t, I_dc, x_t, V, α)
    d2Q = PF._d2Q_lcc(V, t, α, x_t, I_dc)
    hessian = (
        d2Q.VV, d2Q.Vt, d2Q.Vα,
        d2Q.Vt, d2Q.tt, d2Q.tα,
        d2Q.Vα, d2Q.tα, d2Q.αα,
    )
    for i in 1:3
        @test dQ[i] ≈ (f(e(i)) - f(-e(i))) / 2h atol = 1e-11
        for j in 1:3
            fd =
                (f(e(i) + e(j)) - f(e(i) - e(j)) - f(e(j) - e(i)) + f(-e(i) - e(j))) /
                4h^2
            @test hessian[3 * (i - 1) + j] ≈ fd atol = 1e-9 rtol = 1e-9
        end
    end
    y = PF._calculate_y_lcc(t, I_dc, x_t, V, 0.4, α)
    @test conj(y) * V^2 ≈
          V * t * PF.SQRT6_DIV_PI * I_dc * cos(0.4) + 1im * f(zeros(3))
    # Q is odd in the tap: a solver iterate can have a negative one.
    @test PF._calculate_Q_lcc(-t, I_dc, x_t, V, α) ==
          -PF._calculate_Q_lcc(t, I_dc, x_t, V, α)
    @test PF._calculate_dQ_lcc(-t, I_dc, x_t, V, α)[2] == dQ[2]
end

@testset "LCC residual and Jacobian allocate 0 bytes, $F" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)
    sys, _ = simple_lcc_system()
    pf = F{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    residual, jac, x0 = PF.initialize_power_flow_variables(pf, data, 1)
    evaluate!(residual, jac, data, x0) = (residual(data, x0, 1); jac(data, 1); nothing)
    evaluate!(residual, jac, data, x0)
    @test iszero(@allocated evaluate!(residual, jac, data, x0))
end

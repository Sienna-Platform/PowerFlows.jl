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
function _psse_converter_power(V_ideal, I, V_ac; TAP = 1.0125)
    N, Xc = 2, 20.0
    E = V_ac * 230.0 * 0.8 / TAP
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

@testset "LCC tap at its largest setting, angle above its maximum, $F, $S, TMX = $tmx" for F in
                                                                                           (
        ACPolarPowerFlow, ACRectangularPowerFlow),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow),
    tmx in (1.0125, 1.02)

    sys, lcc = _psse_lcc_system()
    for set! in (PSY.set_rectifier_delay_angle_limits!,
        PSY.set_inverter_extinction_angle_limits!)
        set!(lcc, (min = deg2rad(5), max = deg2rad(10)))
    end
    PSY.set_rectifier_tap_limits!(lcc, (min = 0.9, max = tmx))
    PSY.set_inverter_tap_limits!(lcc, (min = 0.9, max = tmx))
    I = 500.0 / 400.0
    for _ in 1:100
        I = 500.0 / (400.0 + 10.0 * I)
    end
    Rc = 2 * 2 * 0.3
    rectifier = _psse_converter_power(400.0 + (10.0 + Rc) * I, I, 1.05; TAP = tmx)
    inverter = _psse_converter_power(400.0 - Rc * I, I, 1.03; TAP = tmx)
    @test rectifier.a > deg2rad(10) && inverter.a > deg2rad(10)

    data = PowerFlowData(F{S}(), sys)
    PF._set_lcc_angles_from_taps!(data, 1)
    @test solve_power_flow!(data)
    for (converter, expected) in
        ((data.lcc.rectifier, rectifier), (data.lcc.inverter, inverter))
        @test converter.thyristor_angle[1, 1] ≈ expected.a
        @test converter.tap_base[1] / converter.tap[1, 1] ≈ tmx
    end
    @test 100 * data.lcc.arc_reactive_power_flow_from_to[1, 1] ≈ rectifier.Q atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_to_from[1, 1] ≈ inverter.Q atol = 1e-5
end

# Inverter power order, rectifier power order (MW) and current order (kA).
@testset "LCC DC voltage that the inverter cannot reach, $F, $S, $order" for F in (
        ACPolarPowerFlow, ACRectangularPowerFlow),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow),
    order in (500.0, -500.0, 1.2)

    sys, lcc = _psse_lcc_system()
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(70)))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(35), max = deg2rad(40)))
    PSY.set_inverter_tap_setting!(lcc, 1.1)
    PSY.set_inverter_tap_limits!(lcc, (min = 1.1, max = 1.5))
    current = order == 1.2
    if current
        PSY.set_control_mode!(lcc, PSY.LCCControlMode.CURRENT)
        PSY.set_current_transfer_setpoint!(lcc, order)
    else
        PSY.set_power_transfer_setpoint!(lcc, order / 100 * u"SU")
    end
    # Independent values in kV and kA. The inverter is at γ = 35° and tap setting 1.1.
    Rc = 2 * 2 * 0.3
    E_i = 1.03 * 230.0 * 0.8 / 1.1
    inverter_voltage(I) =
        2 * (3 * sqrt(2) / π * E_i * cos(deg2rad(35)) - 3 * 20.0 * I / π) + Rc * I
    I, Vdi = 1.2, 400.0
    for _ in 1:100
        Vdi = inverter_voltage(I)
        if !current && order > 0
            I = order / (Vdi + 10.0 * I)
        elseif !current
            I = -order / Vdi
        end
    end
    @test Vdi < 400.0
    rectifier = _psse_converter_power(Vdi + (10.0 + Rc) * I, I, 1.05)
    inverter = _psse_converter_power(Vdi - Rc * I, I, 1.03; TAP = 1.1)
    @test inverter.a ≈ deg2rad(35)

    data = PowerFlowData(F{S}(), sys)
    PF._set_lcc_angles_from_taps!(data, 1)
    @test solve_power_flow!(data)
    @test data.lcc.i_dc[1, 1] * 100 / 400.0 ≈ I
    @test data.lcc.rectifier.thyristor_angle[1, 1] ≈ rectifier.a
    @test data.lcc.inverter.thyristor_angle[1, 1] ≈ inverter.a
    @test data.lcc.inverter.tap_base[1] / data.lcc.inverter.tap[1, 1] ≈ 1.1
    @test 100 * data.lcc.arc_active_power_flow_from_to[1, 1] ≈ rectifier.P atol = 1e-5
    @test 100 * data.lcc.arc_active_power_flow_to_from[1, 1] ≈ -inverter.P atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_from_to[1, 1] ≈ rectifier.Q atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_to_from[1, 1] ≈ inverter.Q atol = 1e-5

    loaded = PowerFlowData(F{S}(), sys)
    load_outputs!(loaded, write_outputs(mktempdir(), data, sys), sys)
    @test loaded.lcc.i_dc ≈ data.lcc.i_dc
    @test loaded.lcc.p_set ≈ data.lcc.p_set
end

# The inverter angle is fixed, so only the tap holds the voltage, and it is at its largest setting.
@testset "LCC DC voltage rises above the schedule, $F, $S" for F in (
        ACPolarPowerFlow, ACRectangularPowerFlow),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)

    sys, lcc = _psse_lcc_system()
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(70)))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(10), max = deg2rad(10)))
    PSY.set_inverter_tap_limits!(lcc, (min = 0.9, max = 1.0125))
    # Independent values in kV and kA. The inverter is at γ = 10° and tap setting 1.0125.
    Rc = 2 * 2 * 0.3
    E_i = 1.03 * 230.0 * 0.8 / 1.0125
    I, Vdi = 1.2, 400.0
    for _ in 1:100
        Vdi = 2 * (3 * sqrt(2) / π * E_i * cos(deg2rad(10)) - 3 * 20.0 * I / π) + Rc * I
        I = 500.0 / (Vdi + 10.0 * I)
    end
    @test Vdi > 400.0
    rectifier = _psse_converter_power(Vdi + (10.0 + Rc) * I, I, 1.05)
    inverter = _psse_converter_power(Vdi - Rc * I, I, 1.03)
    @test inverter.a ≈ deg2rad(10)

    data = PowerFlowData(F{S}(), sys)
    PF._set_lcc_angles_from_taps!(data, 1)
    @test solve_power_flow!(data)
    @test data.lcc.i_dc[1, 1] * 100 / 400.0 ≈ I
    @test data.lcc.rectifier.thyristor_angle[1, 1] ≈ rectifier.a
    @test data.lcc.inverter.thyristor_angle[1, 1] ≈ inverter.a
    @test data.lcc.inverter.tap_base[1] / data.lcc.inverter.tap[1, 1] ≈ 1.0125
    @test 100 * data.lcc.arc_reactive_power_flow_from_to[1, 1] ≈ rectifier.Q atol = 1e-5
    @test 100 * data.lcc.arc_reactive_power_flow_to_from[1, 1] ≈ inverter.Q atol = 1e-5
end

# Both converters are below the scheduled voltage, and the rectifier is the limit: the reduced
# voltage mode of PSS/E, which the model does not have. The schedule stays.
@testset "LCC schedule stays when the rectifier is the limit" begin
    sys, lcc = _psse_lcc_system()
    PSY.set_scheduled_dc_voltage!(lcc, 800.0)
    data = PowerFlowData(ACPowerFlow(), sys)
    i_dc = data.lcc.i_dc[1, 1]
    PF._set_lcc_operating_point!(data, 1)
    @test data.lcc.i_dc[1, 1] == i_dc
end

@testset "LCC flat start holds the tap settings, $F" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)
    sys, _ = _psse_lcc_system()
    data = PowerFlowData(F{NewtonRaphsonACPowerFlow}(), sys)
    @test solve_power_flow!(data)
    for converter in (data.lcc.rectifier, data.lcc.inverter)
        @test converter.tap_base[1] / converter.tap[1, 1] ≈ 1.0125
        @test converter.thyristor_angle[1, 1] > converter.min_thyristor_angle[1]
    end
end

@testset "LCC tap setting outside its range starts at the limit" begin
    sys, lcc = _psse_lcc_system()
    PSY.set_rectifier_tap_limits!(lcc, (min = 0.9, max = 0.99))
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    rec = data.lcc.rectifier
    @test rec.tap_base[1] / rec.tap[1, 1] ≈ 0.99
end

@testset "LCC without a point inside its ranges warns, and the export has the solved tap" begin
    sys, lcc = _psse_lcc_system()
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(10)))
    PSY.set_rectifier_tap_limits!(lcc, (min = 0.9, max = 1.05))
    data = @test_logs (:warn, r"start outside their") match_mode = :any PowerFlowData(
        ACPowerFlow(), sys)
    @test_logs (:warn, r"solved outside.*LCC.*rectifier") match_mode = :any @test(
        solve_power_flow!(data))
    rec = data.lcc.rectifier
    solved = rec.tap_base[1] / rec.tap[1, 1]
    @test solved ≈ 1.05
    exporter = PSSEExporter(sys, :v35, mktempdir())
    PF.update_exporter!(exporter, data)
    exported = only(get_components(PSY.TwoTerminalLCCLine, exporter.system))
    @test PSY.get_rectifier_tap_setting(exported) ≈ solved
    @test PSY.get_rectifier_tap_setting(lcc) == 1.0125
end

@testset "LCC converter without transformer data starts at the minimum angle" begin
    sys, lcc = _psse_lcc_system()
    PSY.set_rectifier_bridges!(lcc, 0)
    data = @test_logs (:warn, r"without transformer data") match_mode = :any PowerFlowData(
        ACPowerFlow(), sys)
    rec = data.lcc.rectifier
    @test isfinite(rec.tap[1, 1])
    @test rec.thyristor_angle[1, 1] == rec.min_thyristor_angle[1]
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

@testset "LCC reactive power is finite without current or overlap, α = $α" for α in
                                                                               (0.0, 0.3)
    (V, t) = (0.95, 1.2)
    for (I_dc, x_t) in ((0.0, 0.05), (0.0, 0.0), (1e-12, 0.05), (1.5, 0.0))
        @test PF._calculate_Q_lcc(t, I_dc, x_t, V, α) ≈
              PF.SQRT6_DIV_PI * I_dc * V * t * sin(α) atol = 1e-12
        @test all(isfinite, PF._calculate_dQ_lcc(t, I_dc, x_t, V, α))
        @test all(isfinite, PF._d2Q_lcc(V, t, α, x_t, I_dc))
    end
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

@testset "LCC range warning and DC voltage check" begin
    sys, _ = _psse_lcc_system()
    data = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = 12), sys)
    rec = data.lcc.rectifier
    rec.thyristor_angle .= rec.min_thyristor_angle[1]
    rec.tap .= rec.max_tap[1]
    @test_logs PF._warn_lcc_outside_range(data, 1:12, "start")
    # One warning for all time steps.
    rec.tap[:, 3:12] .*= 2
    @test_logs (:warn, Regex("start outside.*$(data.lcc.names[1]).*in 10 time steps")) begin
        PF._warn_lcc_outside_range(data, 1:12, "start")
    end
    order = PF.LCCOrder("line", false, true, 1.0, 0.01, 0.0, 0.0, 0.0)
    @test_throws r"line.*must be positive" PF._lcc_operating_point(order, 0.0, 0.0)
end

# The largest tap ratio gives about 80 % of the scheduled DC voltage.
@testset "LCC start: the rectifier limits the DC voltage" begin
    sys, _ = _psse_lcc_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    schedule = PowerFlowData(pf, sys)
    currents = map((1.0, 0.98, 0.96)) do v_rectifier
        data = PowerFlowData(pf, sys)
        rec, inv = data.lcc.rectifier, data.lcc.inverter
        for (c, start) in ((rec, schedule.lcc.rectifier), (inv, schedule.lcc.inverter))
            needed = start.tap[1, 1] * cos(start.thyristor_angle[1, 1])
            c.max_tap .= 0.8 * needed / cos(c.min_thyristor_angle[1])
            c.min_tap .= 0.5 .* c.max_tap
            c.tap_setpoint .= c.max_tap
        end
        data.bus_magnitude[rec.bus[1], 1] = v_rectifier
        PF._set_lcc_angles_from_taps!(data, 1)
        # Each start is inside the ranges, at the limit of the rectifier or of the inverter.
        p, i_dc = data.lcc.p_set[1, 1], data.lcc.i_dc[1, 1]
        @test PF._rectifier_supplies(data, 1, p * (1 - 1e-9), i_dc, 1)
        @test all(
            c -> PF._lcc_in_range(c, 1, c.tap[1, 1], c.thyristor_angle[1, 1]),
            (rec, inv),
        )
        return i_dc
    end
    # The current grows as the voltage falls. It does not jump back to the schedule.
    @test issorted(currents)
    @test first(currents) > 1.15 * schedule.lcc.i_dc[1, 1]
    @test last(currents) < 1.2 * first(currents)
end

@testset "a candidate DC voltage without a real current keeps the schedule" begin
    sys, _ = _psse_lcc_system()
    data = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    inv = data.lcc.inverter
    data.lcc.order[1] = PF.LCCOrder("line", false, true, 0.5, 0.01, 0.0, 0.0, 0.0)
    inv.transformer_reactance[1] = 0.3 * sqrt(2) / PF.SQRT6_DIV_PI
    data.bus_magnitude[inv.bus[1], 1] =
        0.5 / (PF.SQRT6_DIV_PI * inv.max_tap[1] * cos(inv.min_thyristor_angle[1]))
    PF._set_lcc_operating_point!(data, 1)
    @test data.lcc.p_set[1, 1] ≈ 0.5
    @test data.lcc.i_dc[1, 1] ≈ 1.0 / (1.0 + sqrt(1.02))
end

# The states of the writer belong to its order. After a change of the order, the DC voltage must be
# the schedule and not the voltage that the old states give.
@testset "a load with LCC states keeps the schedule when the order changed" begin
    sys, lcc = simple_lcc_system()
    PSY.set_scheduled_dc_voltage!(lcc, 400.0)
    PSY.set_r!(lcc, 10.0)
    PSY.set_inverter_xc!(lcc, 40.0)
    PSY.set_power_transfer_setpoint!(lcc, 5.0 * u"SU")
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)

    same = PowerFlowData(pf, sys)
    load_outputs!(same, dir, sys)
    @test same.lcc.i_dc ≈ source.lcc.i_dc

    PSY.set_power_transfer_setpoint!(lcc, 2.5 * u"SU")
    fresh = PowerFlowData(pf, sys)
    @test solve_power_flow!(fresh)
    loaded = PowerFlowData(pf, sys)
    load_outputs!(loaded, dir, sys)
    @test loaded.lcc.i_dc ≈ fresh.lcc.i_dc
    @test solve_power_flow!(loaded)
    @test loaded.bus_magnitude ≈ fresh.bus_magnitude atol = 1e-6
end

# The converter states of the writer do not tell if a limit gave the DC voltage when the line had no
# current or when its data changed. The artifact holds it.
@testset "a load with LCC states gives the solution of the changed line, $label" for (
    label, written!, changed!) in (
    ("order from zero",
        lcc -> PSY.set_power_transfer_setpoint!(lcc, 0.0 * u"SU"),
        lcc -> PSY.set_power_transfer_setpoint!(lcc, 5.0 * u"SU")),
    ("negative order from zero",
        lcc -> PSY.set_power_transfer_setpoint!(lcc, 0.0 * u"SU"),
        lcc -> PSY.set_power_transfer_setpoint!(lcc, -5.0 * u"SU")),
    ("compounding resistance",
        lcc -> nothing,
        lcc -> PSY.set_compounding_resistance!(lcc, 10.0)),
    ("commutation reactance",
        lcc -> nothing,
        lcc -> PSY.set_inverter_xc!(lcc, 24.0)),
)
    sys, lcc = _psse_lcc_system()
    written!(lcc)
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)
    changed!(lcc)
    fresh = PowerFlowData(pf, sys)
    @test solve_power_flow!(fresh)
    loaded = PowerFlowData(pf, sys)
    load_outputs!(loaded, dir, sys)
    # The load holds the angles of the writer, a fresh solve those of the tap settings.
    @test loaded.lcc.i_dc ≈ fresh.lcc.i_dc rtol = 1e-8
    @test loaded.lcc.p_set ≈ fresh.lcc.p_set rtol = 1e-8
    @test solve_power_flow!(loaded)
    # The angle decides the reactive power and the tap, not the transferred power.
    @test loaded.lcc.arc_active_power_flow_from_to ≈ fresh.lcc.arc_active_power_flow_from_to rtol =
        1e-6
    @test loaded.lcc.arc_active_power_flow_to_from ≈ fresh.lcc.arc_active_power_flow_to_from rtol =
        1e-6
end

# The states of the writer belong to its bus voltages. After a change of a setpoint, the DC voltage
# must be the schedule and not the voltage that the old tap gives at the new setpoint.
@testset "a load with LCC states keeps the schedule when a setpoint changed" begin
    voltages = ((1.05, 1.04), (1.05, 0.98), (0.98, 1.05))
    for bus_type in (ACBusTypes.PV, ACBusTypes.REF), bus in ("bus_1", "bus_2"),
        (v_write, v_load) in voltages

        sys, lcc = _psse_lcc_system()
        PSY.set_bustype!(get_component(ACBus, sys, "bus_2"), bus_type)
        b = get_component(ACBus, sys, bus)
        PSY.set_voltage_setpoint!(b, v_write)
        pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
        source = PowerFlowData(pf, sys)
        @test solve_power_flow!(source)
        dir = write_outputs(mktempdir(), source, sys)
        PSY.set_voltage_setpoint!(b, v_load)
        fresh = PowerFlowData(pf, sys)
        @test solve_power_flow!(fresh)
        loaded = PowerFlowData(pf, sys)
        load_outputs!(loaded, dir, sys)
        @test loaded.lcc.i_dc ≈ fresh.lcc.i_dc rtol = 1e-8
        @test solve_power_flow!(loaded)
        @test loaded.bus_magnitude ≈ fresh.bus_magnitude atol = 1e-6
    end
end

# At the start voltages of the writer, the inverter is at its largest tap setting, so the DC voltage
# is not the schedule. At the solved voltages the limit does not apply. The load must still give the
# operating point of the writer.
@testset "a load with LCC states keeps a DC voltage that a limit set at the start" begin
    sys, lcc = _psse_lcc_system()
    b2 = get_component(ACBus, sys, "bus_2")
    PSY.set_bustype!(b2, ACBusTypes.PQ)
    for source in get_components(x -> get_bus(x) == b2, Source, sys)
        PSY.set_available!(source, false)
    end
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(70)))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(10), max = deg2rad(10)))
    PSY.set_inverter_tap_limits!(lcc, (min = 0.9, max = 1.0125))
    for order in (1.0, 2.0), v_start in (1.0, 1.06)
        PSY.set_power_transfer_setpoint!(lcc, order * u"SU")
        PSY.set_voltage_setpoint!(b2, v_start)
        pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
        source = PowerFlowData(pf, sys)
        source.bus_magnitude[PF.get_bus_lookup(source)[2], 1] = v_start
        order_data = source.lcc.order[1]
        scheduled =
            last(
                PF._lcc_operating_point(
                    order_data, 1.0, order_data.compounding_resistance),
            )
        PF._set_lcc_angles_from_taps!(source, 1)
        @test !isapprox(source.lcc.i_dc[1, 1], scheduled; rtol = 1e-3)
        @test solve_power_flow!(source)
        dir = write_outputs(mktempdir(), source, sys)
        loaded = PowerFlowData(pf, sys)
        load_outputs!(loaded, dir, sys)
        @test loaded.lcc.i_dc ≈ source.lcc.i_dc rtol = 1e-8
        @test solve_power_flow!(loaded)
        @test loaded.bus_magnitude ≈ source.bus_magnitude atol = 1e-8
    end
end

# With a commutation drop above the DC voltage, one inverter state has two currents for one power.
@testset "a load with LCC states keeps the current of the schedule when two currents fit" begin
    sys, lcc = simple_lcc_system()
    PSY.set_scheduled_dc_voltage!(lcc, 400.0)
    PSY.set_r!(lcc, 10.0)
    PSY.set_inverter_xc!(lcc, 600.0)
    PSY.set_power_transfer_setpoint!(lcc, 5.0 * u"SU")
    data = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    k = PF.SQRT6_DIV_PI * data.lcc.inverter.transformer_reactance[1] / sqrt(2)
    scheduled = copy(data.lcc.i_dc)
    @test k * scheduled[1] > 1.0
    PF._set_lcc_operating_point_from_states!(data, 1, data.bus_magnitude[:, 1], [true])
    @test data.lcc.i_dc == scheduled
end

@testset "a load with LCC states works after a failed solve" begin
    sys, lcc = _psse_lcc_system()
    data = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    @test solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)
    failed = PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    failed.bus_magnitude .= NaN
    failed.bus_angles .= NaN
    load_outputs!(failed, dir, sys)
    @test solve_power_flow!(failed)
    @test failed.bus_magnitude ≈ data.bus_magnitude atol = 1e-6
end

# An incomplete rectifier record has no tap range. It does not limit the DC voltage.
@testset "LCC start: a rectifier without transformer data" begin
    function start(bridges)
        sys, lcc = simple_lcc_system()
        PSY.set_rectifier_transformer_ratio!(lcc, 3.5)
        PSY.set_inverter_transformer_ratio!(lcc, 2.0)
        PSY.set_inverter_tap_limits!(lcc, (min = 0.9, max = 1.1))
        PSY.set_rectifier_bridges!(lcc, bridges)
        data = PowerFlowData(ACPowerFlow(), sys)
        PF._set_lcc_angles_from_taps!(data, 1)
        return data
    end
    complete, incomplete = start(1), start(0)
    inv = incomplete.lcc.inverter
    @test inv.tap[1, 1] <= inv.max_tap[1] + PF.BOUNDS_TOLERANCE
    @test incomplete.lcc.i_dc[1, 1] ≈ complete.lcc.i_dc[1, 1]
end

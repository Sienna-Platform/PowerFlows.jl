const IEEE14_FACTS_RAW = joinpath(TEST_DATA_DIR, "14_bus.raw")

"""Build the IEEE 14-bus system (PSS/E `14_bus.raw`) with a `FACTSControlDevice` at bus 14
(`control_mode=NML`). Reused by discrete-control / reactive-power-control tests.

`stress` scales every `StandardLoad`'s ZIP P/Q components (the PSS/E parser's load type);
`shunt9_off` disables the bus-9 fixed shunt so the FACTS device carries more of the
reactive burden. `svc`/`shunt_control_type` selects the SVC vs STATCOM reactive-limit law;
`remote_bus_number` sets FCREG (0 ⇒ local/sending-bus regulation). `vset` becomes the
`voltage_setpoint` of the regulated bus."""
function build_ieee14_facts_system(;
    remote_bus_number::Int = 0,
    shmx_mva::Float64 = 25.0,
    mva_cap::Float64 = 9999.0,
    svc::Bool = false,
    vset::Float64 = 1.0,
    stress::Float64 = 1.0,
    shunt9_off::Bool = false,
)
    sys = system_from_openapi(PFP.PowerModelsData(IEEE14_FACTS_RAW); runchecks = false)
    if !isone(stress)
        for load in get_components(StandardLoad, sys)
            set_constant_active_power!(
                load, get_constant_active_power(load, u"SU") * stress * u"SU")
            set_constant_reactive_power!(
                load, get_constant_reactive_power(load, u"SU") * stress * u"SU")
            set_impedance_active_power!(
                load, get_impedance_active_power(load, u"SU") * stress * u"SU")
            set_impedance_reactive_power!(
                load, get_impedance_reactive_power(load, u"SU") * stress * u"SU")
            set_current_active_power!(
                load, get_current_active_power(load, u"SU") * stress * u"SU")
            set_current_reactive_power!(
                load, get_current_reactive_power(load, u"SU") * stress * u"SU")
        end
    end
    if shunt9_off
        for fa in get_components(PSY.FixedAdmittance, sys)
            get_number(get_bus(fa)) == 9 && set_available!(fa, false)
        end
    end
    shunt_control_type = PSY.FACTSShuntControlType.STATCOM
    if svc
        shunt_control_type = PSY.FACTSShuntControlType.SVC
    end
    remote_bus = nothing
    if !iszero(remote_bus_number)
        remote_bus = get_bus(sys, remote_bus_number)
    end
    PSY.set_voltage_setpoint!(something(remote_bus, get_bus(sys, 14)), vset)
    facts = FACTSControlDevice(;
        name = "facts_14",
        available = true,
        bus = get_bus(sys, 14),
        control_mode = PSY.FACTSOperationModes.NML,
        shunt_control_type = shunt_control_type,
        remote_regulated_bus = remote_bus, input_basis = u"CU",
    )
    # `max_shunt_current`/`max_reactive_power` are stored in device base; the constructor
    # kwargs take a raw CU value, so set them through the units-aware setters to honor the
    # caller's MVA input.
    set_max_shunt_current!(facts, shmx_mva * u"MVA")
    set_max_reactive_power!(facts, mva_cap * u"MVA")
    add_component!(sys, facts)
    return sys
end

@testset "discrete control: FACTS enrolled by default (no experimental flag)" begin
    sys = build_ieee14_facts_system()
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlows.PowerFlowData(pf, sys)
    set = PowerFlows.get_controlled_devices(data)
    @test !isnothing(set)
    @test length(set.facts) == 1
end

@testset "FACTS remote FCREG regulation targets the remote bus" begin
    sys = build_ieee14_facts_system(; remote_bus_number = 13)   # device at 14, regulates 13
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlows.PowerFlowData(pf, sys)
    set = PowerFlows.get_controlled_devices(data)
    f = only(set.facts)
    bl = PowerFlows.get_bus_lookup(data)
    @test PowerFlows.controlled_bus_ix(f) == bl[13]   # remote, not the device's own bus 14
    @test PowerFlows.controlled_bus_ix(f) != f.bus_ix
end

@testset "discrete control: pf field defaults" begin
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
        @test PF.get_device_control(F()) === PF.LockedControl()
        @test PF.get_device_control(F(; device_control = PF.DiscreteControl())) ===
              PF.DiscreteControl()
    end
    @test PF.get_device_control(DCPowerFlow()) === PF.LockedControl()
    @test PF.get_control_kernel(PF.ACPolarPowerFlow()) === PF.SemismoothBoxMCP()
    @test_throws ArgumentError PF.ACPolarPowerFlow{PF.GradientDescentACPowerFlow}(;
        device_control = PF.ContinuousControl(),
    )
end

@testset "discrete control: build set" begin
    sys = _make_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    bus_lookup = PF.get_bus_lookup(data)
    ybus = data.power_network_matrix
    set = PowerFlows.build_controlled_device_set(sys, bus_lookup, ybus)
    @test set isa PowerFlows.ControlledDeviceSet
    @test length(set.voltage_taps) == 1
    @test length(set.shunts) == 1
    t = set.voltage_taps[1]
    @test 0.9 <= t.p_min < t.p_max <= 1.1
    @test t.controlled_ix == t.to_ix
    @test t.setpoint > 0.0
    @test t.setpoint == 1.0
    s = set.shunts[1]
    @test length(s.block_n) == length(s.block_dB)
    @test s.b_min <= 0.0 <= s.b_max
    @test s.b_min == 0.0
    @test s.b_max == 0.2
    @test s.current == 0.0
    @test s.vset == (0.9 + 1.1) / 2
end

@testset "discrete control: per-ts store width validation" begin
    sys = _make_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    # Default n_time_steps=1: matches single-ts data, rejects any other horizon.
    set = PowerFlows.build_controlled_device_set(
        sys,
        PF.get_bus_lookup(data),
        data.power_network_matrix,
    )
    @test PowerFlows.store_time_steps(set) == 1
    @test PowerFlows.validate_device_store_width(set, 1) === nothing
    @test_throws ErrorException PowerFlows.validate_device_store_width(set, 3)
    # No discrete control enrolled: validation is a dispatched no-op.
    @test PowerFlows.validate_device_store_width(nothing, 3) === nothing
end

@testset "discrete control: MODSW gating" begin
    function _build(mode)
        sys = _make_tap_shunt_system()
        sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
        PSY.set_control_mode!(sa, mode)
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        return PowerFlows.build_controlled_device_set(
            sys, PF.get_bus_lookup(data), data.power_network_matrix)
    end

    # FIXED (locked): shunt not enrolled; tap unaffected.
    set0 = _build(PSY.SwitchedAdmittanceControlMode.FIXED)
    @test length(set0.shunts) == 0
    @test length(set0.voltage_taps) == 1

    # DISCRETE_VOLTAGE: enrolled, continuous == false.
    set1 = _build(PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE)
    @test length(set1.shunts) == 1
    @test set1.shunts[1].continuous == false

    # CONTINUOUS_VOLTAGE: enrolled, continuous == true.
    set2 = _build(PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    @test length(set2.shunts) == 1
    @test set2.shunts[1].continuous == true

    # Remote reactive-power / remote-device control modes: unsupported ⇒ the shunt is
    # de-enrolled with a warning and stays locked (PSS/E posture); never an error.
    unsupported = (
        PSY.SwitchedAdmittanceControlMode.DISCRETE_REACTIVE_PLANT,
        PSY.SwitchedAdmittanceControlMode.DISCRETE_REACTIVE_VSC,
        PSY.SwitchedAdmittanceControlMode.DISCRETE_ADMITTANCE_REMOTE,
    )
    for mode in unsupported
        setm = @test_logs (:warn, r"not supported") match_mode = :any _build(mode)
        @test length(setm.shunts) == 0
        @test length(setm.voltage_taps) == 1   # the tap is unaffected by the bad shunt record
    end
end

@testset "discrete control: warn-and-lock on unresolvable controlled bus" begin
    # A remote controlled-bus number that does not exist in the network must
    # de-enroll the device with a warning, not abort PowerFlowData construction.
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_regulated_bus!(PSY.get_circuit(tx), _make_detached_bus(99))   # no bus 99
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = @test_logs (:warn, r"controlled bus 99") match_mode = :any (
        PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    )
    @test length(set.voltage_taps) == 0
    @test length(set.shunts) == 1   # the shunt still enrolls
end

@testset "discrete control: a voltage-controlled circuit without regulated_bus is an error" begin
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    # PSY validates `regulated_bus` when the component is added; the setter does not.
    PSY.set_regulated_bus!(PSY.get_circuit(tx), nothing)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    message =
        "TwoWindingTransformer \"$(PSY.get_name(tx))\" (circuit 1) is voltage-controlled " *
        "but has no regulated_bus. Set regulated_bus on the circuit."
    build() = PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    @test_throws ArgumentError build()
    @test_throws message build()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = DiscreteControl())
    @test_throws message PowerFlowData(pf, sys)
end

@testset "discrete control: tap reads first-class control fields" begin
    # The builder reads regulated_bus (controlled bus), control_limits (ratio band),
    # number_of_tap_positions, and controlled_quantity_limits (VMI/VMA) off the PSY circuit.
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_regulated_bus!(PSY.get_circuit(tx), get_bus(sys, 3))
    PSY.set_tap_ratio_limits!(PSY.get_circuit(tx), (min = 0.88, max = 1.12))
    PSY.set_number_of_tap_positions!(PSY.get_circuit(tx), 25)
    # A degenerate band pins the regulation target to a single voltage.
    PSY.set_controlled_voltage_limits!(PSY.get_circuit(tx), (min = 1.03, max = 1.03))
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    bl = PF.get_bus_lookup(data)
    set = PowerFlows.build_controlled_device_set(
        sys, bl, data.power_network_matrix)
    @test length(set.voltage_taps) == 1
    t = set.voltage_taps[1]
    @test t.controlled_ix == bl[3]
    @test t.p_min ≈ 0.88
    @test t.p_max ≈ 1.12
    @test length(t.levels) == 25
    @test t.setpoint ≈ 1.03
    @test t.band_lo ≈ 1.03
    @test t.band_hi ≈ 1.03
end

@testset "discrete control: regulated_bus_orientation does not change the controlled bus" begin
    # PSS/E CONT1<0 maps to the FROM orientation. The orientation names the regulation side;
    # the controlled bus is still `regulated_bus`.
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_regulated_bus!(PSY.get_circuit(tx), get_bus(sys, 3))
    PSY.set_regulated_bus_orientation!(
        PSY.get_circuit(tx), PSY.TransformerRegulationOrientation.FROM)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    bl = PF.get_bus_lookup(data)
    set = PowerFlows.build_controlled_device_set(
        sys, bl, data.power_network_matrix)
    @test length(set.voltage_taps) == 1
    @test set.voltage_taps[1].controlled_ix == bl[3]
end

@testset "discrete control: implausible vset locks the device" begin
    # An API-built shunt whose admittance_limits hold actual susceptance bounds
    # (per the PSY docstring) would yield a garbage voltage setpoint; the builder
    # must de-enroll it with a warning instead of regulating |V| toward ~0.
    sys = _make_tap_shunt_system()
    sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
    PSY.set_voltage_limits!(sa, (min = -0.3, max = 0.3))
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = @test_logs (:warn, r"voltage setpoint") match_mode = :any (
        PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    )
    @test length(set.shunts) == 0
end

@testset "discrete control: PSS/E parser shunt convention (admittance_setting = BINIT)" begin
    # A set `admittance_setting` marks a case read in as already solved: it holds the TOTAL
    # in-service admittance, so the reachable range is spanned by the blocks alone (base 0)
    # and the control baseline sits at the solved value.
    sys = _make_tap_shunt_system()
    sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE)
    PSY.set_admittance_setting!(sa, 0.1)   # BINIT = 0.1 p.u. (two of the four 0.05 blocks in)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    s = set.shunts[1]
    @test s.b_min == 0.0
    @test s.b_max ≈ 0.2
    @test s.current ≈ 0.1        # baseline at BINIT, inside the reachable range
end

@testset "discrete control: shunt controlled bus (remote_regulated_bus)" begin
    function _shunt(remote_bus_number = nothing)
        sys = _make_tap_shunt_system()
        sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
        isnothing(remote_bus_number) ||
            PSY.set_remote_regulated_bus!(sa, get_bus(sys, remote_bus_number))
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        bl = PF.get_bus_lookup(data)
        set = PowerFlows.build_controlled_device_set(
            sys, bl, data.power_network_matrix)
        return set.shunts[1], bl
    end

    # remote_regulated_bus set ⇒ remote controlled bus.
    s_remote, bl = _shunt(2)
    @test s_remote.controlled_ix == bl[2]

    # remote_regulated_bus nothing (default) ⇒ falls back to the shunt's local bus (3).
    s_local, bl2 = _shunt()
    @test s_local.controlled_ix == bl2[3]
end

@testset "discrete control: shunt invariant validation (warn-and-lock)" begin
    # The all-off susceptance (0.0) outside [b_min, b_max]: warn, device de-enrolled.
    r1 = @test_logs (:warn, r"outside") match_mode = :any PowerFlows._validate_shunt(
        "bad_shunt",
        0.1, # b_min — above 0.0, so the all-off point is unreachable
        0.2, # b_max
        [4],
        [0.05],
    )
    @test r1 == false
    # Zero-step block with nonzero dB: malformed metadata → warn + false.
    r2 = @test_logs (:warn, r"zero steps") match_mode = :any PowerFlows._validate_shunt(
        "bad_shunt2",
        0.0,  # b_min
        0.2,  # b_max
        [0],  # zero steps
        [0.05], # nonzero dB — malformed
    )
    @test r2 == false
    # b_min == b_max (no controllable range): warn + false.
    r3 = @test_logs (:warn, r"no controllable") match_mode = :any (
        PowerFlows._validate_shunt("no_range", 0.0, 0.0, [0], [0.0])
    )
    @test r3 == false
    # Valid case — true, no logs.
    @test PowerFlows._validate_shunt("ok_shunt", 0.0, 0.2, [4], [0.05]) == true
end

@testset "discrete control: tap invariant validation (warn-and-lock)" begin
    # p_min > p_max (malformed): warn + false.
    r1 = @test_logs (:warn, r"exceeds") match_mode = :any (
        PowerFlows._validate_tap("bad_tap", 1.1, 0.9, 33)
    )
    @test r1 == false
    # p_min == p_max (no controllable range): warn + false.
    r2 = @test_logs (:warn, r"no controllable") match_mode = :any (
        PowerFlows._validate_tap("no_range", 1.0, 1.0, 33)
    )
    @test r2 == false
    # ntp < 2: a degenerate/locked changer must NOT become an active 33-level
    # controller; it is de-enrolled with a warning.
    r3 = @test_logs (:warn, r"fewer than 2 tap positions") match_mode = :any (
        PowerFlows._validate_tap("one_pos", 0.9, 1.1, 1)
    )
    @test r3 == false
    # Valid case — true.
    @test PowerFlows._validate_tap("ok_tap", 0.9, 1.1, 33) == true
end

@testset "tap ratio band comes from tap_limits" begin
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    circuit = PSY.get_circuit(tx)
    PSY.set_tap_ratio_limits!(circuit, (min = 0.9, max = 1.1))
    md = PowerFlows._circuit_metadata(
        PowerFlows.ControlledVoltageTap, circuit, "ControlledVoltageTap", 1,
        "TwoWindingTransformer \"$(PSY.get_name(tx))\" (circuit 1)")
    @test md.pmin ≈ 0.9
    @test md.pmax ≈ 1.1
end

@testset "out-of-band initial tap ratio de-enrolls with a warning" begin
    sys = _make_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_tap!(PSY.get_circuit(tx), 1.5)   # far outside any [0.9, 1.1]-class band
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data =
        @test_logs (:warn, r"outside the tap-ratio band") match_mode = :any PowerFlowData(
            pf,
            sys,
        )
    set = PowerFlows.get_controlled_devices(data)
    @test isnothing(set) || isempty(set.voltage_taps)
end

@testset "discrete control: sigmoid law" begin
    # The raw sigmoid: midpoint at x = xset, saturating to hi (x ≪ xset) and
    # lo (x ≫ xset) when called as _sigmoid(lo, hi, ...) with hi > lo.
    S = 100.0
    @test PowerFlows._sigmoid(0.9, 1.1, S, 1.0, 1.0) ≈ 1.0 atol = 1e-9
    @test PowerFlows._sigmoid(0.9, 1.1, S, 1.5, 1.0) ≈ 0.9 atol = 1e-6
    @test PowerFlows._sigmoid(0.9, 1.1, S, 0.5, 1.0) ≈ 1.1 atol = 1e-6
    # Swapped limits give the increasing orientation.
    @test PowerFlows._sigmoid(1.1, 0.9, S, 1.5, 1.0) ≈ 1.1 atol = 1e-6
end

@testset "discrete control: negative-feedback orientation" begin
    # The effective control law `_control_target` must produce negative feedback:
    # sign(d target / dV) opposite to sign(dV/dp), so the closed-loop gain
    # g' = σ'(V)·dV/dp ≤ 0 for ANY device wiring — the orientation comes solely
    # from the measured plant sensitivity, for both signs of dV/dp.
    S = 100.0
    δ = 0.02
    tap = PowerFlows.ControlledVoltageTap("tp", 1, 2, 2, 1.0, 1.0, 1.0,
        1.0 / (0.01 + 0.1im), 0.0im, 0.0, 0.9, 1.1,
        collect(range(0.9, 1.1; length = 33)), (1, 2, 3, 4), 1.0, 1.0, "tp", 1,
        PSY.TwoWindingTransformer)
    remote = PowerFlows.ControlledVoltageTap("ts", 1, 2, 1, 1.0, 1.0, 1.0,
        1.0 / (0.01 + 0.1im), 0.0im, 0.0, 0.9, 1.1,
        collect(range(0.9, 1.1; length = 33)), (1, 2, 3, 4), 1.0, 1.0, "ts", 1,
        PSY.TwoWindingTransformer)
    shunt = PowerFlows.ControlledSwitchedShunt("sh", 3, 3, 1.0, 0.95, 1.05,
        [4], [0.05], 0.0, 0.2, zeros(Int, 1), false, 0.0, 0.0, false)
    for d in (tap, remote, shunt)
        vset = PowerFlows.control_setpoint(d)
        for dVdp in (1.0, -1.0)
            up = PowerFlows._control_target(d, vset + δ, S, dVdp)
            dn = PowerFlows._control_target(d, vset - δ, S, dVdp)
            # negative feedback: the slope in V and dV/dp have opposite signs.
            @test (up - dn) * dVdp <= 0.0
        end
    end
end

@testset "discrete control: relaxation yields monotone slope" begin
    # `_relaxation` must keep the damped fixed-point map slope NON-NEGATIVE
    # (monotone, no oscillation) for the worst-case gain. The slope is
    # m = 1 + ω·(g'−1) with g' ≤ 0 and |g'| ≤ gbound = 0.25|hi-lo|·S·|dVdp|, so
    # m ≥ 0 iff ω·(1+gbound) ≤ 1. (A negative slope is what previously made the
    # iterate alternate every step and tripped the oscillation-freeze detector.)
    d = PowerFlows.ControlledVoltageTap("t", 1, 2, 2, 1.0, 1.0, 1.0, 1.0 / (0.01 + 0.1im),
        0.0im, 0.0, 0.9, 1.1, collect(range(0.9, 1.1; length = 33)),
        (1, 2, 3, 4), 1.0, 1.0, "t", 1, PSY.TwoWindingTransformer)
    lo, hi = PowerFlows.parameter_limits(d)
    for S in (1.0e2, 1.0e3, 5.0e3), dVdp in (-5.0, -1.0, -0.1, 0.1, 1.0, 5.0)
        ω = PowerFlows._relaxation(d, S, dVdp)
        gbound = 0.25 * abs(hi - lo) * S * abs(dVdp)
        # ω = (1−θ)/(1+gbound) ≤ 1−θ = 0.5 by construction (no separate cap).
        @test 0.0 < ω <= 1.0 - PowerFlows.CONTROL_CONTRACTION
        @test ω * (1.0 + gbound) <= 1.0 + 1e-12   # ⇒ map slope m ≥ 0 (monotone)
    end
end

@testset "discrete control: local relaxation" begin
    d = PowerFlows.ControlledVoltageTap("t", 1, 2, 2, 1.0, 1.0, 1.0, 1.0 / (0.01 + 0.1im),
        0.0im, 0.0, 0.9, 1.1, collect(range(0.9, 1.1; length = 33)),
        (1, 2, 3, 4), 1.0, 1.0, "t", 1, PSY.TwoWindingTransformer)
    vset = PowerFlows.control_setpoint(d)
    # At the setpoint the sigmoid slope is at its maximum, so both functions agree.
    ω = PowerFlows._local_relaxation(d, 100.0, 1.0, vset, 1.0, 1.001)
    @test isapprox(ω, PowerFlows._relaxation(d, 100.0, 1.0))
    # Far from the setpoint the slope is zero, so ω is the largest allowed value.
    ω = PowerFlows._local_relaxation(d, 100.0, 1.0, vset + 0.6, 1.0, 1.001)
    @test isapprox(ω, 1.0 - PowerFlows.CONTROL_CONTRACTION)
    # The linear step would pass 1 − θ of the distance to the setpoint, so ω shortens.
    dv = 20.0
    yc = vset + 0.5
    ω = PowerFlows._local_relaxation(d, 10.0, dv, yc, 1.0, 0.9)
    @test ω < 1.0 - PowerFlows.CONTROL_CONTRACTION
    @test isapprox(
        dv * ω * (0.9 - 1.0),
        (1.0 - PowerFlows.CONTROL_CONTRACTION) * (vset - yc),
    )
end

@testset "discrete control: ramp completes, tight regulation" begin
    # After the monotone-convergence fix the steepness ramp runs to completion
    # (no oscillation freeze at the initial steepness), so the controlled bus is
    # regulated to within one discrete tap step — previously it stalled ~5e-3 off
    # and only passed under a much looser +1e-2 tolerance.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    t = data.controlled_devices.voltage_taps[1]
    @test t.current in t.levels
    spacing = (t.p_max - t.p_min) / (length(t.levels) - 1)
    @test abs(data.bus_magnitude[t.controlled_ix, 1] - t.setpoint) < spacing
end

@testset "continuous control: the tap is not snapped to a level" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test PF._legacy_continuous_solve!(pf, data, 1; snap = false)
    t = data.controlled_devices.voltage_taps[1]
    @test !any(l -> isapprox(l, t.current; atol = 1e-6), t.levels)
    @test t.p_min <= t.current <= t.p_max
    spacing = (t.p_max - t.p_min) / (length(t.levels) - 1)
    @test abs(data.bus_magnitude[t.controlled_ix, 1] - t.setpoint) < spacing
end

@testset "discrete control: continuous shunt not grid-pinned" begin
    sys = _make_solvable_tap_shunt_system()
    sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    sh = data.controlled_devices.shunts[1]
    @test sh.continuous == true
    # final susceptance stays within the controllable band (continuous, not snapped).
    @test sh.b_min - 1e-9 <= sh.current <= sh.b_max + 1e-9
end

@testset "discrete control: snap" begin
    d = PowerFlows.ControlledVoltageTap("t", 1, 2, 2, 1.0, 1.0, 1.0, 1.0 + 0im,
        0.0im, 0.0, 0.9, 1.1, collect(range(0.9, 1.1; length = 5)),
        (1, 2, 3, 4), 1.0, 1.0, "t", 1, PSY.TwoWindingTransformer)  # levels: 0.9,0.95,1.0,1.05,1.1
    @test PowerFlows.snap_to_discrete(d, 1.03) == 1.05
    @test PowerFlows.snap_to_discrete(d, 1.20) == 1.1   # clamp
    block_dB_sh_snap = [0.05]
    sh = PowerFlows.ControlledSwitchedShunt("s", 3, 3, 1.0, 0.95, 1.05,
        [4], block_dB_sh_snap, 0.0, 0.2,
        zeros(Int, length(block_dB_sh_snap)),
        false, 0.0, 0.0, false)  # reachable: 0,0.05,0.10,0.15,0.20
    @test PowerFlows.snap_to_discrete(sh, 0.12) == 0.10
    @test sh.block_n == [2]
    block_dB_sh2 = [0.1, 0.02]
    sh2 = PowerFlows.ControlledSwitchedShunt("s2", 3, 3, 1.0, 0.95, 1.05,
        [2, 3], block_dB_sh2, 0.0, 0.26,
        zeros(Int, length(block_dB_sh2)),
        false, 0.0, 0.0, false)  # PSS/E cumulative chain: blocks activate in listed order
    # Chain totals: 0.1, 0.2 (block 1), then 0.22, 0.24, 0.26 (block 2).
    # 0.16 (= 1×0.1 + 3×0.02 with block 1 partially on) is NOT physically reachable;
    # nearest chain point to 0.17 is 0.2.
    @test PowerFlows.snap_to_discrete(sh2, 0.17) == 0.2
    @test sh2.block_n == [2, 0]
end

@testset "mixed-sign shunt snap reaches both chain sides" begin
    d = PowerFlows.ControlledSwitchedShunt(
        "mixed", 1, 1, 1.0, 0.95, 1.05,
        [1, 1],                 # one reactor step, one capacitor step
        [-0.5, 0.5],            # reactor listed first (RAW convention)
        -0.5, 0.5,              # envelope
        [0, 0], false, 0.0, 0.0, false)
    @test PowerFlows.snap_to_discrete(d, 0.45) == 0.5    # capacitive side reachable
    @test PowerFlows.snap_to_discrete(d, -0.45) == -0.5  # reactive side reachable
    @test iszero(PowerFlows.snap_to_discrete(d, 0.1))    # neutral still nearest
    @test (@allocated PowerFlows.snap_to_discrete(d, 0.45)) == 0
end

@testset "discrete control: continuous shunt no snap" begin
    # continuous == true ⇒ snap_to_discrete returns the clamped continuous value,
    # NOT the nearest reachable block grid point.
    block_dB = [0.05]
    cont = PowerFlows.ControlledSwitchedShunt("c", 3, 3, 1.0, 0.95, 1.05,
        [4], block_dB, 0.0, 0.2, zeros(Int, length(block_dB)), true, 0.0, 0.0, false)
    # 0.12 is between grid points 0.10 and 0.15; continuous must return it unchanged.
    @test PowerFlows.snap_to_discrete(cont, 0.12) == 0.12
    # clamped at the rails.
    @test PowerFlows.snap_to_discrete(cont, 0.30) == 0.2
    @test PowerFlows.snap_to_discrete(cont, -0.10) == 0.0
    # sanity: the discrete twin DOES snap 0.12 → 0.10.
    disc = PowerFlows.ControlledSwitchedShunt("d", 3, 3, 1.0, 0.95, 1.05,
        [4], block_dB, 0.0, 0.2, zeros(Int, length(block_dB)), false, 0.0, 0.0, false)
    @test PowerFlows.snap_to_discrete(disc, 0.12) == 0.10
end

@testset "taps write absolute entries from the captured baseline" begin
    T = 6
    pf = ACPolarPowerFlow(; time_steps = T, device_control = PF.DiscreteControl(),
        solution_parameters = SolutionParameters(; linear_solver = "KLU"))
    data = PowerFlowData(pf, _make_multiperiod_tap_system())
    _set_multiperiod_tap_loads!(data, T)
    set = PF.get_controlled_devices(data)
    A = data.power_network_matrix.data
    Yft = data.power_network_matrix.arc_admittance_from_to.data
    Ytf = data.power_network_matrix.arc_admittance_to_from.data
    @test !isempty(set.ybus_entries.nz)
    @test !isempty(set.ft_entries.nz) && !isempty(set.tf_entries.nz)
    # Compare written values to written values, so every check below is bitwise.
    PF.load_device_state!(set, data, 1)
    y0, ft0, tf0 = copy(A.nzval), copy(Yft.nzval), copy(Ytf.nzval)

    # An apply followed by a revert restores the entries bitwise.
    d = set.voltage_taps[1]
    PF.apply_parameter!(d, data, d.initial + 0.0123, 1)
    @test A.nzval != y0
    PF.apply_parameter!(d, data, d.initial, 1)
    @test A.nzval == y0

    # A step start returns every tap to `initial` and rewrites all three matrices.
    @test solve_power_flow!(data)
    @test any(set.voltage_tap_current .!= [d.initial for d in set.voltage_taps])
    PF.apply_parameter!(d, data, d.initial + 0.01, 1)
    PF.load_device_state!(set, data, 1)
    @test all(d -> d.current == d.initial, set.voltage_taps)
    @test A.nzval == y0
    @test Yft.nzval == ft0
    @test Ytf.nzval == tf0

    # The same inputs give the same bits on every repeat: no drift across solves.
    _set_multiperiod_tap_loads!(data, T)
    @test solve_power_flow!(data)
    first_vm = copy(data.bus_magnitude)
    first_y = copy(A.nzval)
    for _ in 1:3
        _set_multiperiod_tap_loads!(data, T)
        @test solve_power_flow!(data)
        @test data.bus_magnitude == first_vm
        @test A.nzval == first_y
    end

    # Capture works at any tap ratio.
    PF.load_device_state!(set, data, 1)
    PF.apply_parameter!(d, data, d.initial + 0.02, 1)
    moved = copy(A.nzval)
    PF.capture_tap_baseline!(set, data.power_network_matrix)
    PF.apply_parameter!(d, data, d.initial + 0.02, 1)
    @test A.nzval == moved
    PF.apply_parameter!(d, data, d.initial, 1)
    @test A.nzval ≈ y0

    # A tap that is not in the data's device set is refused.
    @test_throws ErrorException PF.apply_parameter!(deepcopy(d), data, d.initial, 1)
end

@testset "discrete control: in-place Ybus == rebuild" begin
    sys = _make_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    ybus = data.power_network_matrix
    set = PF.get_controlled_devices(data)
    @test length(set.voltage_taps) == 1
    d = set.voltage_taps[1]

    # Verify nz_offsets are now real (not all-ones stub).
    A = ybus.data
    fix = d.from_ix
    tix = d.to_ix
    @test A[fix, fix] ≈ A.nzval[d.nz_offsets[1]]
    @test A[fix, tix] ≈ A.nzval[d.nz_offsets[2]]
    @test A[tix, fix] ≈ A.nzval[d.nz_offsets[3]]
    @test A[tix, tix] ≈ A.nzval[d.nz_offsets[4]]

    # Apply a new tap ratio in-place and compare against a fresh rebuild.
    newtap = 1.05
    PowerFlows.apply_parameter!(d, data, newtap, 1)
    after = copy(A)

    # Rebuild reference: mutate sys, build fresh data2.
    txs = collect(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_tap!(PSY.get_circuit(txs[1]), newtap)
    data2 = PowerFlowData(ACPolarPowerFlow(), sys)
    A2 = data2.power_network_matrix.data
    @test after ≈ A2

    # Parallel-branch variant: a Line paralleling the transformer aggregates
    # contributions in the same (fix,tix) off-diagonal slots. The write must keep
    # the parallel branch's contribution.
    @testset "discrete control: in-place Ybus == rebuild (parallel branch)" begin
        sys2 = _make_tap_shunt_system()
        txs2 = collect(PSY.get_components(PSY.TwoWindingTransformer, sys2))
        arc2 = PSY.get_arc(txs2[1])
        from_bus = PSY.get_from(arc2)
        to_bus = PSY.get_to(arc2)
        # Add a Line with distinct r,x so the off-diagonal slot accumulates two
        # different values (not a zero-sum cancellation of contributions).
        _add_simple_line!(sys2, from_bus, to_bus, 0.05, 0.15, 0.0)
        data2 =
            PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys2)
        ybus2 = data2.power_network_matrix
        set2 = PF.get_controlled_devices(data2)
        @test length(set2.voltage_taps) == 1
        d2 = set2.voltage_taps[1]
        newtap2 = 1.05
        PowerFlows.apply_parameter!(d2, data2, newtap2, 1)
        after2 = copy(ybus2.data)
        # Rebuild reference.
        PSY.set_tap!(PSY.get_circuit(txs2[1]), newtap2)
        data2r = PowerFlowData(ACPolarPowerFlow(), sys2)
        @test after2 ≈ data2r.power_network_matrix.data
    end

    # Zero-allocation check: nzval writes only, no heap traffic.
    let
        f() = PowerFlows.apply_parameter!(d, data, 1.05, 1)
        f()                       # warm-up: force specialization
        @test (@allocated f()) == 0
    end
end

@testset "discrete control: PowerFlowData wiring" begin
    sys = _make_tap_shunt_system()
    # Default (device_control = PF.LockedControl()): controlled_devices is nothing.
    data_off = PowerFlowData(ACPolarPowerFlow(), sys)
    @test isnothing(data_off.controlled_devices)

    # Enabled: controlled_devices is a ControlledDeviceSet with expected contents.
    data_on = PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    @test data_on.controlled_devices isa PowerFlows.ControlledDeviceSet
    @test length(data_on.controlled_devices.voltage_taps) == 1
    @test length(data_on.controlled_devices.shunts) == 1
end

@testset "discrete control: disabled == baseline" begin
    sys = _make_tap_shunt_system()
    a = PowerFlowData(ACPolarPowerFlow(), sys)
    b = PowerFlowData(ACPolarPowerFlow(; device_control = PF.LockedControl()), sys)
    @test isnothing(a.controlled_devices)
    @test isnothing(b.controlled_devices)
end

@testset "discrete control: tap+shunt converges (NR)" begin
    # _make_solvable_tap_shunt_system has V_2 ~0.968 at tap=1.0; the tap has
    # full authority (dV/dp ≈ -1.04) and V_2 = vset = 1.0 is reachable at
    # tap ≈ 0.973, well inside [0.9, 1.1].  The damped steepness-homotopy
    # controller must drive the controlled bus into the vset deadband.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    t = data.controlled_devices.voltage_taps[1]
    @test t.current in t.levels
    @test abs(data.bus_magnitude[t.controlled_ix, 1] - t.setpoint) <=
          (t.p_max - t.p_min) / length(t.levels) + 1e-2
end

@testset "discrete control: primary-controlled tap orientation (NR)" begin
    # Exercises from-side (primary) control: the controlled bus is the tap's FROM
    # bus, so the measured plant sensitivity dV/dp has the opposite sign to the
    # usual to-side wiring, and `_control_target` must pick the orientation that
    # keeps the closed-loop gain negative. The to-side tests do NOT cover this.
    sys = _make_primary_controlled_tap_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    t = data.controlled_devices.voltage_taps[1]
    # The controlled bus is the tap's FROM bus (set via regulated_bus = bus 2).
    @test t.controlled_ix == t.from_ix
    @test t.current in t.levels
    @test abs(data.bus_magnitude[t.controlled_ix, 1] - t.setpoint) <=
          (t.p_max - t.p_min) / length(t.levels) + 1e-2
end

@testset "discrete control: snap + restore" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    t = data.controlled_devices.voltage_taps[1]
    @test t.current in t.levels
    @test all(data.converged)
end

@testset "discrete control: refactor is no-op (disabled path)" begin
    # Verify that _ac_power_flow with no controlled devices routes through
    # _solve_with_q_limits! unchanged (pure code-motion regression check).
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPolarPowerFlow()
    data1 = PowerFlowData(pf, sys)
    data2 = PowerFlowData(pf, sys)
    @test isnothing(data1.controlled_devices)
    converged1 = solve_power_flow!(data1)
    converged2 = solve_power_flow!(data2)
    @test converged1
    @test converged2
    @test all(isapprox.(data1.bus_magnitude, data2.bus_magnitude; atol = 1e-12))
    @test all(isapprox.(data1.bus_angles, data2.bus_angles; atol = 1e-12))
end

@testset "discrete control: NR vs TR" begin
    # Same solvable fixture solved with NR and TR; the continuation engine must
    # drive the controlled bus into the strict vset deadband for both solvers.
    sys_nr = _make_solvable_tap_shunt_system()
    pf_nr =
        ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data_nr = PowerFlowData(pf_nr, sys_nr)
    solve_power_flow!(data_nr)
    @test all(data_nr.converged)
    t_nr = data_nr.controlled_devices.voltage_taps[1]
    @test t_nr.current in t_nr.levels
    @test abs(data_nr.bus_magnitude[t_nr.controlled_ix, 1] - t_nr.setpoint) <=
          (t_nr.p_max - t_nr.p_min) / length(t_nr.levels) + 1e-2

    sys_tr = _make_solvable_tap_shunt_system()
    pf_tr =
        ACPolarPowerFlow{TrustRegionACPowerFlow}(; device_control = PF.DiscreteControl())
    data_tr = PowerFlowData(pf_tr, sys_tr)
    solve_power_flow!(data_tr)
    @test all(data_tr.converged)
    t_tr = data_tr.controlled_devices.voltage_taps[1]
    @test t_tr.current in t_tr.levels
    @test abs(data_tr.bus_magnitude[t_tr.controlled_ix, 1] - t_tr.setpoint) <=
          (t_tr.p_max - t_tr.p_min) / length(t_tr.levels) + 1e-2

    # Both solvers must agree on the controlled-bus voltage within a tight tolerance.
    @test isapprox(
        data_nr.bus_magnitude[t_nr.controlled_ix, 1],
        data_tr.bus_magnitude[t_tr.controlled_ix, 1];
        atol = 1e-4,
    )
end

@testset "discrete control: formulation-agnostic" begin
    # The outer continuation loop reads data.bus_magnitude[controlled_ix, ts]
    # after each inner solve.  For the solvable fixture the controlled bus is PQ,
    # so bus_magnitude is updated on every residual call for all three
    # formulations (polar: _update_residual_values!, rectangular CI:
    # rect_update_data!, mixed CPB: mixed_update_data!).  All three must
    # converge and satisfy the strict vset deadband.
    formulations = (
        ACPolarPowerFlow{NewtonRaphsonACPowerFlow},
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow},
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow},
    )
    vmags = Float64[]
    for F in formulations
        sys = _make_solvable_tap_shunt_system()
        pf = F(; device_control = PF.DiscreteControl())
        data = PowerFlowData(pf, sys)
        solve_power_flow!(data)
        @test all(data.converged)
        t = data.controlled_devices.voltage_taps[1]
        @test t.current in t.levels
        @test abs(data.bus_magnitude[t.controlled_ix, 1] - t.setpoint) <=
              (t.p_max - t.p_min) / length(t.levels) + 1e-2
        push!(vmags, data.bus_magnitude[t.controlled_ix, 1])
    end
    # All three formulations must agree on the regulated voltage.
    @test maximum(vmags) - minimum(vmags) < 1e-4
end

@testset "discrete control: SVC holds weak bus to setpoint (NR)" begin
    # Ample reactive capability (100 MVA ⇒ b_lim = 1.0 p.u.): the SVC must inject
    # reactive power to drive the weak PQ bus up to its voltage_setpoint (1.0 p.u.).
    sys = _make_svc_system(; max_shunt_current = 100.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    f = data.controlled_devices.facts[1]
    @test abs(data.bus_magnitude[f.controlled_ix, 1] - f.vset) <= 5e-3
    # Regulating, not saturated at a susceptance limit.
    @test -f.b_lim < f.current < f.b_lim
end

@testset "discrete control: co-located SVCs split the correction" begin
    sys = _make_svc_system(; max_shunt_current = 100.0)
    bus = only(b for b in get_components(ACBus, sys) if get_number(b) == 2)
    svc = FACTSControlDevice(; name = "svc_2b", available = true, bus = bus,
        control_mode = PSY.FACTSOperationModes.NML, input_basis = u"CU")
    set_max_shunt_current!(svc, 100.0 * u"MVA")
    add_component!(sys, svc)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    fs = data.controlled_devices.facts
    @test length(fs) == 2
    @test fs[1].current ≈ fs[2].current rtol = 1e-3
    @test abs(data.bus_magnitude[fs[1].controlled_ix, 1] - fs[1].vset) <= 5e-3
end

@testset "discrete control: SVC clamps at reactive limit (NR)" begin
    # Tight reactive capability (5 MVA ⇒ b_lim = 0.05 p.u.) cannot supply the
    # bus's reactive deficit: the SVC saturates at b_lim and the bus stays below
    # setpoint — the homotopy equivalent of the PV→PQ Q-limit release.
    sys = _make_svc_system(; max_shunt_current = 5.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    f = data.controlled_devices.facts[1]
    @test data.bus_magnitude[f.controlled_ix, 1] < f.vset - 1e-3
    @test isapprox(f.current, f.b_lim; atol = 1e-3)
end

@testset "FACTS classification: regulating device is not saturated; results carry Q" begin
    # Ample capability: the device reaches setpoint with headroom, so it is not saturated
    # and never freezes short of both its limit and its setpoint.
    sys = _make_svc_system(; max_shunt_current = 100.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    f = data.controlled_devices.facts[1]
    @test !f.saturated
    at_setpoint = abs(data.bus_magnitude[f.controlled_ix, 1] - f.vset) <= 5e-3
    at_limit = abs(f.current) >= (1.0 - 1e-2) * f.b_lim
    @test at_setpoint || at_limit          # converged to setpoint OR genuinely at the bound
    @test !(f.saturated && at_setpoint)    # never both
    res = PowerFlows.get_controlled_device_results(data)
    frow = only(eachrow(res[res.family .== "FACTSControlDevice", :]))
    @test frow.saturated == false
    @test frow.actuator == "Susceptance"
    v_local = data.bus_magnitude[f.bus_ix, 1]
    @test frow.delivered_q_mvar ≈ f.current * v_local^2 * f.base_mva
    # Neutral columns for non-FACTS devices stay rectangular (no FACTS-only leakage).
    @test all(ismissing, res[res.family .!= "FACTSControlDevice", :delivered_q_mvar])
end

@testset "FACTS classification: clamped device is saturated and warns" begin
    # Tight capability cannot hold the setpoint: the device pins at b_lim off setpoint and is
    # reported saturated with a warning.
    sys = _make_svc_system(; max_shunt_current = 5.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test_logs (:warn, r"saturated") match_mode = :any solve_power_flow!(data)
    f = data.controlled_devices.facts[1]
    @test f.saturated
    res = PowerFlows.get_controlled_device_results(data)
    frow = only(eachrow(res[res.family .== "FACTSControlDevice", :]))
    @test frow.saturated == true
end

@testset "remote-regulating STATCOM respects terminal current" begin
    sys = _make_remote_statcom_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    d = only(data.controlled_devices.facts)
    @test d.bus_ix != d.controlled_ix
    v_term = data.bus_magnitude[d.bus_ix, 1]
    @test abs(d.current) * v_term <= d.rating * (1 + 1e-6)
end

@testset "discrete control: tap reads first-class PSY fields (#1684)" begin
    # Controllability set via the first-class PSY 5.12 fields (no ext); the builder
    # reads them directly.
    sys = _make_field_controlled_tap_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    t = data.controlled_devices.voltage_taps[1]
    @test t.p_min ≈ 0.85
    @test t.p_max ≈ 1.15
    @test length(t.levels) == 17
    @test t.setpoint ≈ 1.02
    # regulated_bus = bus 3 ⇒ remote controlled bus, not the to-bus.
    @test t.controlled_ix == PNM.get_bus_lookup(data.power_network_matrix)[3]
end

@testset "discrete control: construction guards" begin
    # Only NR/TR inner solvers are validated for the continuation.
    @test_throws ArgumentError ACPolarPowerFlow{LevenbergMarquardtACPowerFlow}(;
        device_control = PF.DiscreteControl())
    @test_throws ArgumentError ACPolarPowerFlow{FastDecoupledACPowerFlow}(;
        device_control = PF.DiscreteControl())
    @test_throws ArgumentError ACRectangularPowerFlow{LevenbergMarquardtACPowerFlow}(;
        device_control = PF.DiscreteControl())
    @test_throws ArgumentError ACMixedPowerFlow{LevenbergMarquardtACPowerFlow}(;
        device_control = PF.DiscreteControl())
    # Construction is permissive: every device family supports time_steps>1 (taps via
    # reset-to-baseline), so a multi-step solver builds without inspecting the device mix.
    @test ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), time_steps = 2) isa ACPolarPowerFlow
    # NR/TR with a single time step construct fine.
    @test ACPolarPowerFlow{TrustRegionACPowerFlow}(;
        device_control = PF.DiscreteControl()) isa ACPolarPowerFlow
    # LCC systems are supported: the continuation checkpoint covers the LCC tail state.
    lcc_sys, _ = simple_lcc_system()
    @test PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl()), lcc_sys) isa PowerFlowData
    @test PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl(), time_steps = 2), lcc_sys,
    ) isa PowerFlowData
    # Tap-controlled transformers support multiple time steps via the reset-to-baseline
    # design (each step resets the shared Y-bus to the tap's enrollment value before
    # regulating): construction succeeds and the solve converges.
    tap_sys = _make_tap_shunt_system()
    tap_data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl(), time_steps = 2),
        tap_sys)
    @test tap_data isa PowerFlowData
    @test solve_power_flow!(tap_data)
    # A shunt-ONLY (no taps) set supports multiple time steps and does NOT throw.
    shunt_sys = _make_multiperiod_shunt_system()
    @test PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl(), time_steps = 2),
        shunt_sys,
    ) isa PowerFlowData
end

@testset "discrete control: FACTS enrolls without a flag; taps/shunts unaffected" begin
    sys = _make_svc_system(; max_shunt_current = 100.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test length(data.controlled_devices.facts) == 1
end

@testset "discrete control: arc-admittance rows synced to final parameters" begin
    # Reported branch flows are computed from arc_admittance_from_to/to_from AFTER the
    # time-step loop; the post-continuation sync must bring the moved devices' rows in
    # line with their final tap, exactly matching a fresh rebuild at that tap.
    sys = _make_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    set = PF.get_controlled_devices(data)
    d = set.voltage_taps[1]
    newtap = 1.05
    PowerFlows.apply_parameter!(d, data, newtap, 1)
    PowerFlows._sync_arc_admittances!(data, set)
    # Rebuild reference at the new tap.
    txs = collect(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_tap!(PSY.get_circuit(txs[1]), newtap)
    data2 = PowerFlowData(ACPolarPowerFlow(), sys)
    @test data.power_network_matrix.arc_admittance_from_to.data ≈
          data2.power_network_matrix.arc_admittance_from_to.data
    @test data.power_network_matrix.arc_admittance_to_from.data ≈
          data2.power_network_matrix.arc_admittance_to_from.data
    # Idempotency: a second sync with no parameter change is a no-op.
    PowerFlows._sync_arc_admittances!(data, set)
    @test data.power_network_matrix.arc_admittance_from_to.data ≈
          data2.power_network_matrix.arc_admittance_from_to.data
end

@testset "discrete control: reported flows match a rebuild at the snapped tap" begin
    # End-to-end parity: solve with control, then rebuild the system at the solver's
    # final tap and re-solve WITHOUT control — voltages AND reported branch flows must
    # agree, proving the flow computation saw the same network as the inner solver.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    t = data.controlled_devices.voltage_taps[1]
    sh = data.controlled_devices.shunts[1]
    # Rebuild: same system with the tap fixed at the solved position and the shunt's
    # solved susceptance as a fixed admittance baseline.
    txs = collect(PSY.get_components(PSY.TwoWindingTransformer, sys))
    PSY.set_tap!(PSY.get_circuit(txs[1]), t.current)
    # data_ref is built WITHOUT device control, so the VOLTAGE objective is
    # inert: this is a plain solve of the snapped network.
    sas = collect(PSY.get_components(PSY.SwitchedAdmittance, sys))
    PSY.set_admittance_setting!(sas[1], sh.current)
    data_ref = PowerFlowData(ACPolarPowerFlow(), sys)
    solve_power_flow!(data_ref)
    @test all(data_ref.converged)
    @test all(isapprox.(data.bus_magnitude, data_ref.bus_magnitude; atol = 1e-6))
    @test all(
        isapprox.(
            data.arc_active_power_flow_from_to,
            data_ref.arc_active_power_flow_from_to;
            atol = 1e-5,
        ),
    )
    @test all(
        isapprox.(
            data.arc_reactive_power_flow_from_to,
            data_ref.arc_reactive_power_flow_from_to;
            atol = 1e-5,
        ),
    )
end

@testset "discrete control: solved device settings surface" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    df = PowerFlows.get_controlled_device_results(data)
    @test size(df, 1) == 2
    tap_row = df[df.family .== "TransformerCircuit", :]
    @test tap_row.name == ["tap_1_2"]
    # A 2W transformer's control lives on its single circuit, addressed the same way a 3W
    # winding is: `PSY.get_circuits(device_name)[circuit_index]`.
    @test tap_row.device_name == ["tap_1_2"]
    @test tap_row.circuit_index == [1]
    @test tap_row.actuator == ["TapRatio"]
    @test df[df.family .== "SwitchedAdmittance", :actuator] == ["Susceptance"]
    @test tap_row.initial == [1.0]
    t = data.controlled_devices.voltage_taps[1]
    @test tap_row.final == [t.current]
    @test tap_row.lower_limit == [t.p_min]
    @test tap_row.upper_limit == [t.p_max]
    # Disabled path: empty frame with the same schema.
    data_off = PowerFlowData(ACPolarPowerFlow(), _make_tap_shunt_system())
    df_off = PowerFlows.get_controlled_device_results(data_off)
    @test size(df_off, 1) == 0
    @test names(df_off) ==
          ["family", "name", "device_name", "circuit_index", "actuator", "time_step",
        "lower_limit", "upper_limit", "initial", "final", "delivered_q_mvar", "saturated"]
end

@testset "discrete control: shunt deadband semantics" begin
    # In-band voltages hold the device (PSS/E VSWLO/VSWHI semantics); out-of-band do not.
    sh = PowerFlows.ControlledSwitchedShunt("s", 3, 3, 1.0, 0.95, 1.05,
        [4], [0.05], 0.0, 0.2, zeros(Int, 1), false, 0.0, 0.0, false)
    @test PowerFlows._in_deadband(sh, 1.0)
    @test PowerFlows._in_deadband(sh, 0.96)
    @test !PowerFlows._in_deadband(sh, 0.94)
    @test !PowerFlows._in_deadband(sh, 1.06)
    # Taps carry a VMI/VMA band and are held anywhere inside it.
    tap = PowerFlows.ControlledVoltageTap("t", 1, 2, 2, 1.0, 0.98, 1.02, 1.0 + 0im,
        0.0im, 0.0, 0.9, 1.1, collect(range(0.9, 1.1; length = 5)),
        (1, 2, 3, 4), 1.0, 1.0, "t", 1, PSY.TwoWindingTransformer)
    @test PowerFlows._in_deadband(tap, 1.0)
    @test PowerFlows._in_deadband(tap, 0.99)
    @test !PowerFlows._in_deadband(tap, 0.97)
    @test !PowerFlows._in_deadband(tap, 1.03)
    # Scale-aware settle tolerance: wide-range devices get a relative floor.
    @test PowerFlows._param_tol(tap) ≈
          max(PowerFlows.CONTROL_PARAM_TOL, PowerFlows.CONTROL_PARAM_RTOL * 0.2)
    wide = PowerFlows.ControlledSwitchedShunt("w", 3, 3, 1.0, 0.95, 1.05,
        [10], [1.0], 0.0, 10.0, zeros(Int, 1), false, 0.0, 0.0, false)
    @test PowerFlows._param_tol(wide) ≈ PowerFlows.CONTROL_PARAM_RTOL * 10.0
end

@testset "discrete control: settle tolerance is half the shunt step" begin
    d = PowerFlows.ControlledSwitchedShunt("s", 3, 3, 1.0, 0.95, 1.05,
        [4], [0.05], 0.0, 0.2, zeros(Int, 1), false, 0.0, 0.0, false)
    @test PowerFlows._settle_tol(d) ≈ 0.025
    # Zero-dB and zero-step blocks do not set the tolerance.
    placeholder = PowerFlows.ControlledSwitchedShunt("z", 3, 3, 1.0, 0.95, 1.05,
        [4, 3, 0], [0.05, 0.0, 0.01], 0.0, 0.2, zeros(Int, 3), false, 0.0, 0.0, false)
    @test PowerFlows._settle_tol(placeholder) ≈ 0.025
    tap = PowerFlows.ControlledVoltageTap("t", 1, 2, 2, 1.0, 0.98, 1.02, 1.0 + 0im,
        0.0im, 0.0, 0.9, 1.1, collect(range(0.9, 1.1; length = 5)),
        (1, 2, 3, 4), 1.0, 1.0, "t", 1, PSY.TwoWindingTransformer)
    @test PowerFlows._settle_tol(tap) == PowerFlows._param_tol(tap)
end

@testset "discrete control: inner-solve budget regression" begin
    # Iteration counts (not wall-clock) are the robust performance metric. With
    # full-step-first continuation, single-solve probes, and per-stage budgets, the
    # 2-device solvable fixture regulates in 33 inner solves; the pre-fix engine needed >500
    # (16-sub-step walks per move, 2 solves per probe). The bound is the measured count + 20%.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    n = PowerFlows.get_control_inner_solve_count(data)
    @test 0 < n <= 40
    # Disabled path reports zero.
    data_off = PowerFlowData(ACPolarPowerFlow(), sys)
    solve_power_flow!(data_off)
    @test PowerFlows.get_control_inner_solve_count(data_off) == 0
end

@testset "discrete control: solved tap moves to a discrete level" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    levels = data.controlled_devices.voltage_taps[1].levels
    @test solve_power_flow!(data)
    res = PowerFlows.get_controlled_device_results(data)
    row = only(eachrow(res[res.family .== "TransformerCircuit", :]))
    @test row.final != row.initial   # the fixture regulates away from tap = 1.0
    @test row.final in levels
end

@testset "discrete control: write-back survives a Line sharing the transformer's name" begin
    # write_device_settings! re-resolves a tap's owning transformer by name; looking it up
    # under the abstract PSY.ACTransmission (rather than the concrete arity types) throws
    # "More than one ... ACTransmission with name ..." the moment a Line shares that name.
    sys = _make_solvable_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    tap_name = PSY.get_name(tx)
    b2 = PSY.get_component(ACBus, sys, "bus_2")
    b3 = PSY.get_component(ACBus, sys, "bus_3")
    # A new arc (bus_2 <-> bus_3, not previously connected), so this only adds a name
    # collision, not a parallel line group on an existing arc.
    add_component!(
        sys,
        Line(; name = tap_name, available = true,
            arc = Arc(; from = b2, to = b3),
            r = 0.1, x = 0.1, b = (from = 0.0, to = 0.0), rating = 1.0,
            angle_limits = (min = -pi / 2, max = pi / 2), input_basis = u"CU"),
    )
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PowerFlows.write_device_settings!(sys, data)
    d = only(data.controlled_devices.voltage_taps)
    @test d.current != d.initial
    @test PSY.get_tap(PSY.get_circuit(tx)) == d.current
end

@testset "write-back round-trips the API shunt convention" begin
    sys = _make_tap_shunt_system()
    sa = first(PSY.get_components(PSY.SwitchedAdmittance, sys))
    # A nonzero `number_engaged` marks the API convention (no `admittance_setting` override,
    # the total comes from the engaged blocks), as opposed to a case read in as solved.
    # One block already switched on at enrollment; the fixture's wide deadband holds the
    # shunt here (it never re-snaps), so this also exercises the never-snapped realizability
    # guard: block_n stays [0] while d.current reflects the pre-activated block.
    PSY.set_number_engaged!(sa, [1])
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows.solve_power_flow!(data)
    PowerFlows.write_device_settings!(sys, data)
    solved =
        PowerFlows.current_parameter(first(PowerFlows.get_controlled_devices(data).shunts))
    # Re-enrolling from the written-back system must reproduce the solved susceptance,
    # not double-count it.
    data2 = PowerFlowData(pf, sys)
    d2 = first(PowerFlows.get_controlled_devices(data2).shunts)
    @test PowerFlows.current_parameter(d2) ≈ solved atol = 1e-9
end

@testset "controlled solve snaps a switched shunt to a nonzero block count" begin
    # _make_shunt_snap_system's weak bus needs 3 of 4 discrete steps to reach the deadband.
    sys = _make_shunt_snap_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)
    d = first(PowerFlows.get_controlled_devices(data).shunts)
    @test !iszero(sum(d.block_n))
    res = PowerFlows.get_controlled_device_results(data)
    row = only(eachrow(res[res.family .== "SwitchedAdmittance", :]))
    @test row.final ≈ d.current atol = 1e-9
    PowerFlows.write_device_settings!(sys, data)
    sa = only(PSY.get_components(PSY.SwitchedAdmittance, sys))
    @test PSY.get_number_engaged(sa) == d.block_n
    @test isnothing(PSY.get_admittance_setting(sa))
end

@testset "sub-noise secant samples do not freeze devices" begin
    sys = _make_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows._solve_with_q_limits!(pf, data, ts)
    set = PowerFlows.get_controlled_devices(data)
    d = first(set.voltage_taps)
    frozen = [false]
    dVdp = [0.05]
    # A sign-flipped but sub-floor sample must be ignored: gain unchanged, not frozen.
    PowerFlows._maybe_refresh_gain!(
        d,
        1,
        data,
        ts,
        frozen,
        dVdp,
        0.05,
        -5.0e-6 / 2.0e-5,
        5.0e-6,
    )
    @test !frozen[1]
    @test dVdp[1] == 0.05
end

@testset "discrete control: analytic sensitivity is available on every AC formulation" begin
    # Every formulation must reach the analytic path and earn batched passes via a
    # `_refresh_residual_setpoints!`/`_refresh_jacobian_yb_caches!` pair that re-syncs its caches.
    for pf in (
        ACPolarPowerFlow(; device_control = PF.DiscreteControl()),
        ACRectangularPowerFlow(; device_control = PF.DiscreteControl()),
        ACMixedPowerFlow(; device_control = PF.DiscreteControl()),
    )
        data = PowerFlowData(pf, _make_solvable_tap_shunt_system())
        PowerFlows._solve_with_q_limits!(pf, data, 1)
        ctx = PowerFlows._sensitivity_context(pf, data, 1)
        @test PowerFlows._supports_batched_refresh(ctx)
    end
    # Singular-base fallback ⇒ no batching, and the predicate must not throw.
    @test !PowerFlows._supports_batched_refresh(PowerFlows.FiniteDifferenceProbes())
end

@testset "discrete control: analytic sensitivity agrees across AC formulations" begin
    # `∂F/∂p` uses three different row/sign conventions per formulation (polar power balance;
    # rectangular `V·conj(I) − S_spec` power mismatch (ΔP, ΔQ); MCPB mixes imag-first PQ, PV power, and
    # real-first REF rows) — a sign error there would silently invert a control's feedback
    # while still clearing the `CONTROL_GAIN_FLOOR` gate. Assert against the FD probe AND
    # across formulations.
    for build in (_make_solvable_tap_shunt_system, build_lcc_control_system)
        reference = nothing
        for pf in (
            ACPolarPowerFlow(; device_control = PF.DiscreteControl()),
            ACRectangularPowerFlow(; device_control = PF.DiscreteControl()),
            ACMixedPowerFlow(; device_control = PF.DiscreteControl()),
        )
            data = PowerFlowData(pf, build())
            PowerFlows._solve_with_q_limits!(pf, data, 1)
            set = data.controlled_devices
            ctx = PowerFlows._sensitivity_context(pf, data, 1)
            @test PowerFlows._supports_batched_refresh(ctx)
            snap = PowerFlows._snapshot_state(data, 1)
            gains = Dict{String, Float64}()
            for devices in (set.voltage_taps, set.shunts, set.facts)
                for d in devices
                    lin, ok_lin = PowerFlows._linear_plant_sign(d, data, 1, ctx)
                    fd, ok_fd = PowerFlows._plant_sign(d, data, 1, pf, snap)
                    @test ok_lin && ok_fd
                    @test sign(lin) == sign(fd)
                    @test isapprox(lin, fd; rtol = 1e-2)
                    gains[d.name] = lin
                end
            end
            @test !isempty(gains)
            if isnothing(reference)
                reference = gains       # polar runs first and is the already-validated path
            else
                @test keys(gains) == keys(reference)
                for (name, g) in gains
                    # Looser than the shunt's ~1e-16: a tap touches two buses and the three
                    # Jacobians differ structurally, so the linear solve rounds differently
                    # (measured worst case ~6e-11).
                    @test isapprox(g, reference[name]; rtol = 1e-6)
                end
            end
        end
    end
end

@testset "discrete control: linearized plant sensitivity matches FD probe" begin
    # The linearized sensitivity dy/dp = (−J⁻¹ ∂F/∂p)[Vm(controlled)] must agree with the
    # finite-difference probe in SIGN and magnitude (the FD probe carries O(δ) truncation, so
    # the linear form is if anything more accurate). A sign error here would silently invert a
    # control's feedback direction — the highest-consequence P2 failure mode.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    PowerFlows._solve_with_q_limits!(pf, data, 1)   # converge base case only
    set = data.controlled_devices
    ctx = PowerFlows._sensitivity_context(pf, data, 1)
    @test PowerFlows._supports_batched_refresh(ctx)
    scratch_snap = PowerFlows._snapshot_state(data, 1)
    for d in (set.voltage_taps[1], set.shunts[1])
        lin, ok_lin = PowerFlows._linear_plant_sign(d, data, 1, ctx)
        fd, ok_fd = PowerFlows._plant_sign(d, data, 1, pf, scratch_snap)
        @test ok_lin && ok_fd
        @test sign(lin) == sign(fd)
        @test isapprox(lin, fd; rtol = 1e-2)
    end
end

@testset "discrete control: sensitivities add no symbolic factorization" begin
    # The sensitivity context wraps the Newton factor of the `PolarNRCache` and counts no build
    # of its own. The only counted build is the first `_ctrl_solve!`'s KLU symbolic factorization.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
    @test PowerFlows.get_control_symbolic_factor_count(data) == 1
    @test PowerFlows.get_control_inner_solve_count(data) > 1
end

@testset "discrete control: batched refresh rebuilds after a bus-type flip" begin
    # `_refresh_sensitivity_context!` refuses to reuse a ctx whose bus-type snapshot has gone
    # stale (a Q-limit PV<->PQ flip invalidates its baked-in subnetwork/slack layout) but never
    # replaces `ctx` itself; `_refresh_or_rebuild_context` must rebuild fresh instead.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows.solve_power_flow!(data)
    ctx = PowerFlows._sensitivity_context(pf, data, ts)
    @test PowerFlows._supports_batched_refresh(ctx)
    # Simulate a Q-limit-driven flip elsewhere in the network (bus 2, a PQ bus in this fixture).
    bus2_ix = PowerFlows.get_bus_lookup(data)[2]
    data.bus_type[bus2_ix, ts] = PSY.ACBusTypes.PV
    @test !PowerFlows._refresh_sensitivity_context!(ctx, data, ts)   # refuses reuse, as designed
    rebuilt = PowerFlows._refresh_or_rebuild_context(ctx, pf, data, ts)
    @test PowerFlows._supports_batched_refresh(rebuilt)
    @test rebuilt !== ctx                        # a genuinely fresh context, not the stale one
end

@testset "discrete control: batched passes keep inner solves ~flat in device count" begin
    # P3 does one inner solve per PASS (not per device). On a set of decoupled controlled
    # feeders the inner-solve count must stay ~flat as the device count grows — the sequential
    # path would scale it ~linearly. Build K feeders (REF ─tap─ PQ-load, REF ─line─ PQ-shunt).
    function _feeders(K)
        sys = System(100.0)
        ref = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        _add_simple_source!(sys, ref, 0.0, 0.0)
        for k in 1:K
            bl = _add_simple_bus!(sys, 2k, ACBusTypes.PQ, 230, 1.0)
            bs = _add_simple_bus!(sys, 2k + 1, ACBusTypes.PQ, 230, 1.0)
            add_component!(
                sys,
                PowerLoad(; name = "l$k", available = true, bus = bl,
                    active_power = 0.5, reactive_power = 0.25, base_power = 100.0,
                    max_active_power = 100.0, max_reactive_power = 100.0,
                    input_basis = u"CU"),
            )
            add_component!(
                sys,
                PowerLoad(; name = "s$k", available = true, bus = bs,
                    active_power = 0.05, reactive_power = 0.025, base_power = 100.0,
                    max_active_power = 100.0, max_reactive_power = 100.0,
                    input_basis = u"CU"),
            )
            _add_simple_line!(sys, ref, bs, 1e-2, 1e-2, 0.0)
            add_component!(
                sys,
                TwoWindingTransformer(; name = "t$k",
                    circuit = TransformerCircuit(; available = true,
                        arc = Arc(; from = ref, to = bl), r = 0.01, x = 0.10,
                        tap = 1.0, rating = 1.0, base_power = 100.0,
                        control_objective = PSY.TransformerControlObjective.VOLTAGE,
                        regulated_bus = bl,
                        controlled_voltage_limits = (min = 0.9, max = 1.1),
                        tap_ratio_limits = (min = 0.9, max = 1.1),
                        input_basis = u"CU"), input_basis = u"CU"),
            )
            add_component!(
                sys,
                SwitchedAdmittance(; name = "sh$k", available = true,
                    bus = bs, number_engaged = [0], number_of_steps = [4],
                    Y_increase = [0.0 + 0.05im],
                ),
            )
        end
        return sys
    end
    function _inner(K)
        pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
        data = PowerFlowData(pf, _feeders(K))
        solve_power_flow!(data)
        @test all(data.converged)
        return PowerFlows.get_control_inner_solve_count(data)
    end
    n1, n8 = _inner(1), _inner(8)   # 2 vs 16 devices
    # Batched: n8 ≈ n1 (one solve/pass, flat). Sequential would give n8 ≳ 8·n1. Allow generous
    # headroom for the extra per-pass work while still failing loudly if batching regresses.
    @test n8 < 2 * n1 + 20
end

@testset "discrete control: batched pass stays active across an organic Q-limit flip" begin
    # `build_ieee14_facts_system(stress=1.1, shmx_mva=10.0)`: bus 6 is still PV after the
    # UNMOVED-device base solve (Q-limits alone don't flip it yet), but flips PQ once the FACTS
    # device's continuation moves the network enough — an organic, mid-continuation flip, not
    # one manufactured by hand-editing `data.bus_type`. A one-time `ctx.bus_type` snapshot would
    # let this flip silently disable batching for the rest of the continuation.
    sys0 = build_ieee14_facts_system(; stress = 1.1, shmx_mva = 10.0)
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(),
        check_reactive_power_limits = true,
    )
    data0 = PowerFlowData(pf, sys0)
    ts = 1
    @test PowerFlows._solve_with_q_limits!(pf, data0, ts)   # base solve only, no continuation
    bl = PowerFlows.get_bus_lookup(data0)
    bus6_ix = bl[6]
    @test data0.bus_type[bus6_ix, ts] == PSY.ACBusTypes.PV   # not yet flipped

    sys = build_ieee14_facts_system(; stress = 1.1, shmx_mva = 10.0)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test all(data.converged)
    @test data.bus_type[bus6_ix, ts] == PSY.ACBusTypes.PQ    # flipped DURING the continuation

    # The REBUILT (post-flip) context's analytic gain must still agree with the FD-probe
    # oracle (the sequential path's own sign/magnitude source) — the same cross-check other
    # tests apply to the original context, here applied after the flip and rebuild.
    ctx = PowerFlows._sensitivity_context(pf, data, ts)
    @test PowerFlows._supports_batched_refresh(ctx)
    facts = only(data.controlled_devices.facts)
    scratch_snap = PowerFlows._snapshot_state(data, ts)
    lin, ok_lin = PowerFlows._linear_plant_sign(facts, data, ts, ctx)
    fd, ok_fd = PowerFlows._plant_sign(facts, data, ts, pf, scratch_snap)
    @test ok_lin && ok_fd
    @test sign(lin) == sign(fd)
    @test isapprox(lin, fd; rtol = 1e-2)
end

@testset "linear plant sign matches FD probe at PV controlled bus" begin
    sys = _make_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    # Converge the base state, then build the sensitivity context the probes use.
    @test PowerFlows._solve_with_q_limits!(pf, data, ts)
    ctx = PowerFlows._sensitivity_context(pf, data, ts)
    @test PowerFlows._supports_batched_refresh(ctx)
    set = PowerFlows.get_controlled_devices(data)
    for d in set.shunts
        cbus = PowerFlows.controlled_bus_ix(d)
        # Force the controlled bus PV (the must_be_PV production case).
        original_bt = data.bus_type[cbus, ts]
        data.bus_type[cbus, ts] = PSY.ACBusTypes.PV
        s_lin, ok = PowerFlows._linear_plant_sign(d, data, ts, ctx)
        data.bus_type[cbus, ts] = original_bt
        @test ok
        # Voltage at a PV bus is pinned: the true sensitivity is exactly zero.
        @test iszero(s_lin)
    end
end

@testset "_bracketing_levels" begin
    block_dB = [0.5]
    d = PowerFlows.ControlledSwitchedShunt(
        "s", 3, 3, 1.0, 0.95, 1.05, [2], block_dB, 0.0, 1.0,
        zeros(Int, 1), false, 0.0, 0.0, false)
    @test PowerFlows._bracketing_levels(d, 0.7) == (0.5, 1.0)
    @test PowerFlows._bracketing_levels(d, 0.5) == (0.5, 0.5)
end

@testset "snap holds never-moved off-grid devices" begin
    sys = _make_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows._solve_with_q_limits!(pf, data, ts)
    set = PowerFlows.get_controlled_devices(data)
    d = first(set.shunts)
    # Simulate a deadband-held device whose baseline is OFF the prefix chain: current
    # equals initial (never moved) and sits between two chain points.
    off_chain = d.initial + 0.4 * minimum(abs, d.block_dB)
    d.initial = off_chain
    PowerFlows.apply_parameter!(d, data, off_chain, ts)
    PowerFlows._snap_device_group!([d], data, ts, zeros(1), 0)
    @test PowerFlows.current_parameter(d) == off_chain   # held, not snapped
end

@testset "probe restores VSC DC-network state" begin
    # A VSC system passes the construction guard (only LCC is rejected), so it can enter the
    # continuation with a controlled tap. `_read_vsc_state!` writes the solver iterate into
    # dcn.p_c/q_c/node_vdc on every residual evaluation; a probe that fails to restore them
    # would leak a diverged DC state into the next warm start.
    #
    # The "to" converter must NOT pin P via DC_POWER for this to be observable: with a fixed P
    # setpoint, p_c/node_vdc are pure DC-side algebra (P_from + P_to = losses(Vdc), Vdc[slack]
    # fixed) and are exactly invariant to any AC-only perturbation regardless of restore
    # correctness. Giving the "to" converter AC-voltage control (ControlPVac: P pinned, Q free)
    # makes q_c a genuine AC-network-coupled unknown — moving under a nearby tap probe and
    # needing a real restore — while p_c/node_vdc stay checked too (they should never move).
    sys = _build_vsc_pq_system(;
        ac_control_to = PSY.VSCACControlModes.AC_VOLTAGE,
        ac_voltage_setpoint_to = 1.0,
    )
    pq = sort!(
        collect(
            PSY.get_components(
                b -> PSY.get_bustype(b) == PSY.ACBusTypes.PQ,
                PSY.ACBus,
                sys,
            ),
        );
        by = PSY.get_number,
    )
    _add_control_tap!(sys, pq[2], pq[3])   # incident to the AC-voltage-controlled VSC bus
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        device_control = PF.DiscreteControl(),
        solution_parameters = VSC_SOLUTION_PARAMETERS,
    )
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows._solve_with_q_limits!(pf, data, ts)
    dcn = PowerFlows.get_dc_network(data)
    @test PowerFlows.has_dc_network(dcn)
    pre_p = copy(dcn.p_c[:, ts])
    pre_q = copy(dcn.q_c[:, ts])
    pre_v = copy(dcn.node_vdc[:, ts])
    set = PowerFlows.get_controlled_devices(data)
    @test !isempty(set.voltage_taps)
    d = first(set.voltage_taps)
    scratch_snap = PowerFlows._snapshot_state(data, ts)
    PowerFlows._plant_sign(d, data, ts, pf, scratch_snap)   # probe solves, then must restore
    @test dcn.p_c[:, ts] == pre_p
    @test dcn.node_vdc[:, ts] == pre_v
    @test dcn.q_c[:, ts] == pre_q
end

@testset "continuation reuses symbolic factorization and bounded inner solves" begin
    # Task 13(b): the sensitivity context (residual + Jacobian + numeric refactor) must be
    # built ONCE per continuation and REFRESHED (values only) thereafter, not rebuilt from
    # scratch on every converged batched pass. `get_control_symbolic_factor_count` is the
    # regression metric: a full `_sensitivity_context` build counts, a values-only
    # `_refresh_sensitivity_context!` does not.
    sys = _make_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)
    @test PowerFlows.get_control_symbolic_factor_count(data) <= 2
    n_inner = PowerFlows.get_control_inner_solve_count(data)
    @test 0 < n_inner < 200
end

@testset "STATCOM |V|-dependent limit: Q_solved ≈ V·Imax at saturation" begin
    # Deep-sag case (+60% load, bus-9 shunt OOS — the calibrated 14-bus stress anchor) with an
    # undersized current limit: this system's PV buses give bus 14 enough native support that
    # a ~6.5 Mvar-capable device (shmx_mva=15) already reaches vset unsaturated (verified by a
    # direct sweep of shmx_mva at this stress point) — shmx_mva=5 is comfortably below that
    # natural need, so the STATCOM saturates at its |V|-dependent current bound before reaching
    # vset. `_facts_b_limit`'s STATCOM branch is current-limited: |Q| <= V·Imax ⇒ b <= Imax/V,
    # so at saturation Q = b_lim·V² = (Imax/V)·V² = V·Imax exactly (mva_cap=9999, non-binding).
    sys = build_ieee14_facts_system(;
        shmx_mva = 5.0, mva_cap = 9999.0, vset = 1.0, stress = 1.6, shunt9_off = true)
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlows.PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)
    @test all(data.converged)
    res = PowerFlows.get_controlled_device_results(data)
    row = only(eachrow(res[res.family .== "FACTSControlDevice", :]))
    bl = PowerFlows.get_bus_lookup(data)
    v14 = data.bus_magnitude[bl[14], 1]
    base_mva = PSY.get_base_power(sys)
    q_mvar = row.final * v14^2 * base_mva
    f = only(data.controlled_devices.facts)
    @test isapprox(row.final, f.b_lim; atol = 1e-3)   # riding the |V|-dependent limit
    @test data.bus_magnitude[f.controlled_ix, 1] < f.vset - 1e-3   # setpoint unreached
    @test isapprox(q_mvar, v14 * 5.0; atol = 0.5)   # Q ≈ V·Imax at the current limit
end

@testset "STATCOM riding its limit converges without oscillation chatter" begin
    # Regression for the chatter-freeze guard: refreshing `b_lim` from the measured voltage
    # every pass must not itself induce direction reversals in the damped target (a "b_lim
    # chases V, V chases b_lim" feedback loop) — the device should settle cleanly against its
    # limit, never trip `CONTROL_OSCILLATION_LIMIT`, and stay well under the per-stage pass
    # budget (`MAX_CONTROL_PASSES_PER_STAGE` per steepness stage). Same saturating fixture as
    # the test above.
    sys = build_ieee14_facts_system(;
        shmx_mva = 5.0, mva_cap = 9999.0, vset = 1.0, stress = 1.6, shunt9_off = true)
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlows.PowerFlowData(pf, sys)
    tl = Test.TestLogger(; min_level = Logging.Warn)
    converged = Logging.with_logger(tl) do
        PowerFlows.solve_power_flow!(data)
    end
    @test converged
    @test all(data.converged)
    @test !any(occursin("oscillat", r.message) for r in tl.logs)
    n_inner = PowerFlows.get_control_inner_solve_count(data)
    @test 0 < n_inner < 300
end

@testset "discrete control: _maybe_repromote retries the FD-probe fallback" begin
    # `_maybe_repromote` is the per-stage retry that gets a continuation out of the
    # `FiniteDifferenceProbes` fallback once the base Jacobian stops being singular. This
    # system's base Jacobian is nonsingular, so a manually-constructed `FiniteDifferenceProbes()`
    # must be promoted back to a live `_SensitivityContext`.
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    ts = 1
    @test PowerFlows._solve_with_q_limits!(pf, data, ts)

    promoted =
        PowerFlows._maybe_repromote(PowerFlows.FiniteDifferenceProbes(), pf, data, ts)
    @test PowerFlows._supports_batched_refresh(promoted)

    # A live context is already promoted: no-op, same object back.
    ctx = PowerFlows._sensitivity_context(pf, data, ts)
    @test PowerFlows._supports_batched_refresh(ctx)
    @test PowerFlows._maybe_repromote(ctx, pf, data, ts) === ctx
end

function _q_limited_shunt_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    set_reactive_power_limits!(gen, (min = -0.5 * u"SU", max = 0.5 * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b3, 50.0, 150.0)
    _add_switched_shunt!(sys, 3; n_steps = 10, mvar_per_step = 20.0, deadband = 0.02)
    return sys
end

@testset "discrete control: Q-limited start that only converges once devices move" begin
    # REF(1) ─weak line─ PV(2, |Q| ≤ 0.5) ─ PQ(3, heavy Q load + switched shunt). At the
    # initial shunt setting the Q-limited solve diverges, so regulation must start from a
    # solve without Q limits and enforce them only after the shunt has moved.
    no_control = PowerFlowData(
        ACPolarPowerFlow(; check_reactive_power_limits = true),
        _q_limited_shunt_system(),
    )
    @test !with_logger(NullLogger()) do
        solve_power_flow!(no_control)
    end
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data = PowerFlowData(pf, _q_limited_shunt_system())
    @test_logs (:warn, r"regulating devices without the limits") match_mode = :any solve_power_flow!(
        data)
    @test all(data.converged)
    gen_ix = PowerFlows.get_bus_lookup(data)[2]
    q_min, q_max = data.bus_reactive_power_bounds[gen_ix, 1]
    @test q_min - 1e-6 <= data.bus_reactive_power_injections[gen_ix, 1] <= q_max + 1e-6
    @test only(data.controlled_devices.shunts).current > 0
    bus_ix_3 = PowerFlows.get_bus_lookup(data)[3]
    v3 = data.bus_magnitude[bus_ix_3, 1]
    @test 0.98 <= v3 <= 1.02
    @test only(data.controlled_devices.shunts).current ≈ 1.6 atol = 1e-9

    # The Q limits move voltage, so the FACTS device regulates again with them. It ends at
    # its setpoint or is reported saturated. Its bound is within `CONTROL_FACTS_LIMIT_RTOL` of
    # the bound at the final voltage.
    sys = _q_limited_shunt_system()
    _add_facts_shunt!(sys, 3; max_shunt_current = 20.0)
    data = PowerFlowData(pf, sys)
    @test_logs (:warn, r"regulating devices without the limits") match_mode = :any solve_power_flow!(
        data)
    @test all(data.converged)
    f = only(data.controlled_devices.facts)
    vmag = PowerFlows.measured_value(f, data, 1)
    @test isapprox(
        f.b_lim,
        PowerFlows._facts_b_limit(f, vmag);
        rtol = PowerFlows.CONTROL_FACTS_LIMIT_RTOL,
    )
    @test f.saturated || abs(vmag - f.vset) <= PowerFlows.CONTROL_FACTS_SETPOINT_BAND
end

@testset "discrete control: a failed solve does not report FACTS saturation" begin
    # Without the switched shunt, a 50 MVA STATCOM cannot hold the heavy Q load, so the
    # Q-limited solve fails and leaves NaN voltages.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    set_reactive_power_limits!(gen, (min = -0.5 * u"SU", max = 0.5 * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b3, 50.0, 200.0)
    _add_facts_shunt!(sys, 3; max_shunt_current = 50.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data = PowerFlowData(pf, sys)
    tl = Test.TestLogger(; min_level = Logging.Warn)
    converged = Logging.with_logger(tl) do
        solve_power_flow!(data)
    end
    @test !converged
    f = only(data.controlled_devices.facts)
    @test isnan(PowerFlows.measured_value(f, data, 1))
    @test !f.saturated
    res = PowerFlows.get_controlled_device_results(data)
    @test !only(res[res.family .== "FACTSControlDevice", :saturated])
    @test !any(occursin("saturated", r.message) for r in tl.logs)
end

@testset "discrete control: FACTS regulation without Q limits settles" begin
    sys = _q_limited_shunt_system()
    _add_facts_shunt!(sys, 3; max_shunt_current = 20.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = false,
        device_control = PF.DiscreteControl(),
    )
    data = PowerFlowData(pf, sys)
    tl = Test.TestLogger(; min_level = Logging.Warn)
    converged = Logging.with_logger(tl) do
        solve_power_flow!(data)
    end
    @test converged
    @test all(data.converged)
    f = only(data.controlled_devices.facts)
    vmag = PowerFlows.measured_value(f, data, 1)
    @test f.saturated || abs(vmag - f.vset) <= PowerFlows.CONTROL_FACTS_SETPOINT_BAND
    @test f.saturated || abs(vmag - f.vset) <= 1e-6
    @test !any(occursin("did not settle", r.message) for r in tl.logs)
end

# ── Flow-regulating transformer circuits ─────────────────────────────────────────────────
# `_make_flow_tap_system`: REACTIVE_POWER_FLOW moves the ratio. `_make_phase_shifter_system`:
# ACTIVE_POWER_FLOW moves the angle. Both measure the flow at the from bus, into the circuit.

const FLOW_FIXTURES = (
    ("reactive-flow tap", _make_flow_tap_system),
    ("active-flow phase shifter", _make_phase_shifter_system),
)

const FLOW_FORMULATIONS = (
    ACPolarPowerFlow{NewtonRaphsonACPowerFlow},
    ACRectangularPowerFlow{NewtonRaphsonACPowerFlow},
    ACMixedPowerFlow{NewtonRaphsonACPowerFlow},
)

function _flow_device(set)
    if !isempty(set.flow_taps)
        return only(set.flow_taps)
    end
    return only(set.phase_shifters)
end

function _solve_flow_fixture(F, build; kwargs...)
    sys = build(; kwargs...)
    pf = F(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    return pf, sys, data, _flow_device(data.controlled_devices)
end

@testset "flow control: enrollment reads the first-class circuit fields" begin
    # Reactive-flow tap: the actuator is the ratio, the circuit's α stays fixed.
    sys = _make_flow_tap_system(; circuit_base_power = 50.0)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    @test isempty(set.voltage_taps) && isempty(set.phase_shifters)
    d = only(set.flow_taps)
    # The band is 0.18..0.20 p.u. on the 50 MVA circuit base: 0.09..0.10 p.u. on the 100 MVA
    # system base.
    @test d.band_lo ≈ 0.145
    @test d.band_hi ≈ 0.155
    @test d.setpoint ≈ 0.15
    @test d.p_min ≈ 0.9
    @test d.p_max ≈ 1.1
    @test length(d.levels) == 33
    @test d.controlled_ix == d.from_ix
    @test d.fixed ≈ 0.0
    @test d.current ≈ 1.02
    @test d.initial ≈ 1.02
    @test PowerFlows.control_family(d) == "TransformerCircuit"
    @test PowerFlows.regulated_quantity(d) === PowerFlows.ReactivePowerFlow()

    # Active-flow phase shifter: the actuator is α, the ratio stays fixed.
    sys = _make_phase_shifter_system(; alpha = 0.1, circuit_base_power = 50.0)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    @test isempty(set.voltage_taps) && isempty(set.flow_taps)
    d = only(set.phase_shifters)
    @test d.band_lo ≈ 0.475
    @test d.band_hi ≈ 0.525
    @test d.setpoint ≈ 0.5
    @test d.p_min ≈ -pi / 6
    @test d.p_max ≈ pi / 6
    @test length(d.levels) == 33
    @test d.levels[1] ≈ d.p_min
    @test d.levels[end] ≈ d.p_max
    @test d.controlled_ix == d.from_ix
    @test d.fixed ≈ 1.05
    @test d.current ≈ 0.1
    @test d.initial ≈ 0.1
    @test PowerFlows.regulated_quantity(d) === PowerFlows.ActivePowerFlow()
end

@testset "flow control: warn-and-lock on bad control data" begin
    # PSY rejects a reversed band at construction, so each case edits the circuit after the add.
    function _enroll_edited(build, edit!)
        sys = build()
        edit!(PSY.get_circuit(first(PSY.get_components(PSY.TwoWindingTransformer, sys))))
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        return PowerFlows.build_controlled_device_set(
            sys, PF.get_bus_lookup(data), data.power_network_matrix)
    end
    for (build, band_field, start!, start_msg) in (
        (
            _make_flow_tap_system, :controlled_reactive_power_flow_limits,
            c -> PSY.set_tap!(c, 1.5), r"outside the tap-ratio band",
        ),
        (
            _make_phase_shifter_system, :controlled_active_power_flow_limits,
            c -> PSY.set_alpha!(c, 1.0), r"outside the phase-angle band",
        ),
    )
        # A reversed band is not ordered: warn, lock.
        set =
            @test_logs (:warn, r"not finite and ordered") match_mode = :any _enroll_edited(
                build, c -> setproperty!(c, band_field, (min = 0.3, max = 0.2)))
        @test isempty(set.flow_taps) && isempty(set.phase_shifters)
        # A non-finite band: warn, lock.
        set =
            @test_logs (:warn, r"not finite and ordered") match_mode = :any _enroll_edited(
                build, c -> setproperty!(c, band_field, (min = -Inf, max = 1.0)))
        @test isempty(set.flow_taps) && isempty(set.phase_shifters)
        # An initial actuator value outside the actuator band: warn, lock.
        set = @test_logs (:warn, start_msg) match_mode = :any _enroll_edited(build, start!)
        @test isempty(set.flow_taps) && isempty(set.phase_shifters)
        # A missing target band is an error, not a silent skip.
        @test_throws ErrorException _enroll_edited(
            build, c -> setproperty!(c, band_field, nothing))
    end
    # The phase-angle position count follows the same rule as the tap ratio.
    @test (@test_logs (:warn, r"fewer than 2 tap positions") match_mode = :any (
        PowerFlows._validate_tap("ps", -0.5, 0.5, 1, PowerFlows.PhaseAngle())
    )) == false
    @test PowerFlows._validate_tap("ps", -0.5, 0.5, 33, PowerFlows.PhaseAngle()) == true
end

@testset "flow control: arc-admittance derivative matches a finite difference" begin
    # `_branch_dY` is the analytic ∂Y/∂p of the from-side terms (ff, ft, tf) that feeds both
    # `_dF_dp!` and `_dI_dp`. A sign error would invert the sensitivity silently.
    for (name, build) in FLOW_FIXTURES
        sys = build()
        data = PowerFlowData(ACPolarPowerFlow(), sys)
        set = PowerFlows.build_controlled_device_set(
            sys, PF.get_bus_lookup(data), data.power_network_matrix)
        d = _flow_device(set)
        p0 = d.p_min + 0.37 * (d.p_max - d.p_min)
        h = 1e-6
        d.current = p0
        analytic = PowerFlows._branch_dY(d)
        plus = PowerFlows._branch_terms(d, p0 + h)
        minus = PowerFlows._branch_terms(d, p0 - h)
        for k in 1:3
            @test isapprox(
                analytic[k],
                (plus[k] - minus[k]) / (2h);
                atol = 1e-6,
                rtol = 1e-6,
            )
        end
    end
    # The voltage tap keeps its derivative.
    sys = _make_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    set = PowerFlows.build_controlled_device_set(
        sys, PF.get_bus_lookup(data), data.power_network_matrix)
    d = only(set.voltage_taps)
    d.current = 1.03
    h = 1e-6
    plus = PowerFlows._branch_terms(d, 1.03 + h)
    minus = PowerFlows._branch_terms(d, 1.03 - h)
    for (k, a) in enumerate(PowerFlows._branch_dY(d))
        @test isapprox(a, (plus[k] - minus[k]) / (2h); atol = 1e-6, rtol = 1e-6)
    end
end

@testset "flow control: NR converges, holds the band, reports matching flows" begin
    for (name, build) in FLOW_FIXTURES
        pf, sys, data, d = _solve_flow_fixture(
            ACPolarPowerFlow{NewtonRaphsonACPowerFlow}, build)
        @test all(data.converged)
        @test d.current in d.levels
        @test d.current != d.initial     # the fixture band is not met at the initial value
        ctx = PowerFlows._sensitivity_context(pf, data, 1)
        dydp, ok = PowerFlows._linear_plant_sign(d, data, 1, ctx)
        @test ok
        spacing = (d.p_max - d.p_min) / (length(d.levels) - 1)
        y = PowerFlows.measured_value(d, data, 1)
        slack = abs(dydp) * spacing + 1e-3
        @test d.band_lo - slack <= y <= d.band_hi + slack
        # Reported branch flows come from the synced arc-admittance rows.
        row = PowerFlows.get_arc_lookup(data)[(1, 2)]
        reported_p = data.arc_active_power_flow_from_to[row, 1]
        reported_q = data.arc_reactive_power_flow_from_to[row, 1]
        S = PowerFlows._from_side_flow(d, data, 1)
        @test reported_p ≈ real(S) atol = 1e-6
        @test reported_q ≈ imag(S) atol = 1e-6
    end
end

@testset "flow control: NR vs TR and formulation parity" begin
    for (name, build) in FLOW_FIXTURES
        results = Tuple{Float64, Float64}[]
        for F in (ACPolarPowerFlow{TrustRegionACPowerFlow}, FLOW_FORMULATIONS...)
            _, _, data, d = _solve_flow_fixture(F, build)
            @test all(data.converged)
            @test d.current in d.levels
            push!(results, (d.current, PowerFlows.measured_value(d, data, 1)))
        end
        for (current, y) in results
            @test current ≈ results[1][1] atol = 1e-9
            @test y ≈ results[1][2] atol = 1e-4
        end
    end
end

@testset "flow control: linearized plant sensitivity matches FD probe" begin
    # Mirrors the voltage-tap test on all three formulations. The flow arms add explicit
    # ∂S_f/∂Y and state partials, so a wrong partial shows up here.
    for (name, build) in FLOW_FIXTURES
        gains = Float64[]
        for F in FLOW_FORMULATIONS
            pf = F(; device_control = PF.DiscreteControl())
            data = PowerFlowData(pf, build())
            @test PowerFlows._solve_with_q_limits!(pf, data, 1)
            d = _flow_device(data.controlled_devices)
            ctx = PowerFlows._sensitivity_context(pf, data, 1)
            @test PowerFlows._supports_batched_refresh(ctx)
            snap = PowerFlows._snapshot_state(data, 1)
            lin, ok_lin = PowerFlows._linear_plant_sign(d, data, 1, ctx)
            fd, ok_fd = PowerFlows._plant_sign(d, data, 1, pf, snap)
            @test ok_lin && ok_fd
            @test sign(lin) == sign(fd)
            @test isapprox(lin, fd; rtol = 1e-2)
            push!(gains, lin)
        end
        @test all(g -> isapprox(g, gains[1]; rtol = 1e-6), gains)
    end
end

@testset "flow control: a flow already inside the band holds the device" begin
    # Fixture flows at the initial setting: 0.014 p.u. reactive (tap 1.02), 0.309 p.u. active
    # (ratio 1.05).
    for (build, band_kw, band) in (
        (_make_flow_tap_system, :q_band, (min = -0.02, max = 0.04)),
        (_make_phase_shifter_system, :p_band, (min = 0.25, max = 0.35)),
    )
        _, _, data, d = _solve_flow_fixture(
            ACPolarPowerFlow{NewtonRaphsonACPowerFlow}, build; (band_kw => band,)...)
        @test all(data.converged)
        @test d.current == d.initial
        @test d.band_lo <= PowerFlows.measured_value(d, data, 1) <= d.band_hi
    end
end

@testset "flow control: direct device kernels" begin
    d = PowerFlows.ControlledBranch{PowerFlows.PhaseAngle, PowerFlows.ActivePowerFlow}(
        "ps", 1, 2, 1, 0.5, 0.4, 0.6, 1.0 / (0.01 + 0.1im), 0.0im, 1.0,
        -0.5, 0.5, collect(range(-0.5, 0.5; length = 5)), (1, 2, 3, 4),
        0.0, 0.0, "ps", 1, PSY.TwoWindingTransformer)
    @test PowerFlows.control_setpoint(d) == 0.5
    @test PowerFlows._in_deadband(d, 0.45)
    @test !PowerFlows._in_deadband(d, 0.61)
    @test PowerFlows._complex_tap(d, 0.2) ≈ cis(0.2)
    @test PowerFlows.snap_to_discrete(d, 0.3) == 0.25
    @test PowerFlows.parameter_limits(d) == (-0.5, 0.5)
    t = PowerFlows.ControlledBranch{PowerFlows.TapRatio, PowerFlows.ReactivePowerFlow}(
        "ft", 1, 2, 1, 0.1, 0.0, 0.2, 1.0 / (0.01 + 0.1im), 0.0im, 0.3,
        0.9, 1.1, collect(range(0.9, 1.1; length = 5)), (1, 2, 3, 4),
        1.0, 1.0, "ft", 1, PSY.TwoWindingTransformer)
    @test PowerFlows._complex_tap(t, 1.05) ≈ 1.05 * cis(0.3)
    @test PowerFlows.regulated_quantity(t) === PowerFlows.ReactivePowerFlow()
end

@testset "flow control: large initial error settles within the solve budget" begin
    # The default bands start 0.29 p.u. (reactive) and 0.69 p.u. (active) from the target.
    # The error is a fraction of the actuator authority, so S works as it does for a voltage.
    for (name, build) in FLOW_FIXTURES
        pf, sys, data, d = _solve_flow_fixture(
            ACPolarPowerFlow{NewtonRaphsonACPowerFlow}, build)
        @test all(data.converged)
        @test PowerFlows.get_control_inner_solve_count(data) <= 40
        ctx = PowerFlows._sensitivity_context(pf, data, 1)
        dydp, _ = PowerFlows._linear_plant_sign(d, data, 1, ctx)
        spacing = (d.p_max - d.p_min) / (length(d.levels) - 1)
        y = PowerFlows.measured_value(d, data, 1)
        slack = abs(dydp) * spacing / 2 + 1e-3
        @test d.band_lo - slack <= y <= d.band_hi + slack
    end
end

@testset "flow control: write-back sets the actuator on the circuit" begin
    sys = _make_flow_tap_system()
    circuit = PSY.get_circuit(first(PSY.get_components(PSY.TwoWindingTransformer, sys)))
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    d = only(data.controlled_devices.flow_taps)
    @test d.current != d.initial
    PowerFlows.write_device_settings!(sys, data)
    @test PSY.get_tap(circuit) == d.current
    @test iszero(PSY.get_alpha(circuit))

    sys = _make_phase_shifter_system()
    circuit = PSY.get_circuit(first(PSY.get_components(PSY.TwoWindingTransformer, sys)))
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    d = only(data.controlled_devices.phase_shifters)
    @test !iszero(d.current)
    PowerFlows.write_device_settings!(sys, data)
    @test PSY.get_alpha(circuit) == d.current
    @test PSY.get_tap(circuit) ≈ 1.05
    # Re-enrolling from the written-back system starts at the solved angle.
    data2 = PowerFlowData(pf, sys)
    @test only(data2.controlled_devices.phase_shifters).initial == d.current
end

@testset "flow control: results carry one circuit row per flow device" begin
    for (name, build) in FLOW_FIXTURES
        _, _, data, d =
            _solve_flow_fixture(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}, build)
        df = PowerFlows.get_controlled_device_results(data)
        rows = df[df.family .== "TransformerCircuit", :]
        @test size(rows, 1) == 1
        @test rows.name == [d.name]
        @test rows.device_name == [d.device_name]
        @test rows.circuit_index == [1]
        expected = Dict(
            "reactive-flow tap" => "TapRatio",
            "active-flow phase shifter" => "PhaseAngle",
        )
        @test rows.actuator == [expected[name]]
        @test rows.initial == [d.initial]
        @test rows.final == [d.current]
        @test rows.lower_limit == [d.p_min]
        @test rows.upper_limit == [d.p_max]
    end
end

@testset "sensitivity refactors are counted" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 14; voltage_setpoint = 1.0)
    _add_switched_shunt!(sys, 13)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test PF.get_control_sensitivity_solve_count(data) > 0
    @test PF.get_control_repivot_count(data) <= PF.get_control_numeric_refactor_count(data)

    # Rectangular keeps its own sensitivity context, so it still factors.
    sys_rect = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys_rect, 14; voltage_setpoint = 1.0)
    _add_switched_shunt!(sys_rect, 13)
    pf_rect = ACRectangularPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data_rect = PowerFlowData(pf_rect, sys_rect)
    @test solve_power_flow!(data_rect)
    @test PF.get_control_sensitivity_refactor_count(data_rect) > 0
    @test PF.get_control_sensitivity_refactor_count(data_rect) <=
          PF.get_control_inner_solve_count(data_rect)
end

_is_finite_difference(::PF.FiniteDifferenceProbes) = true
_is_finite_difference(::Any) = false

@testset "polar sensitivities reuse the Newton factorization" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(),
        solution_parameters = SolutionParameters(; linear_solver = "KLU"),
    )
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test PF.get_control_sensitivity_refactor_count(data) == 0
end

@testset "polar sensitivities fall back when the Newton factor is dropped" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(),
        solution_parameters = SolutionParameters(; linear_solver = "KLU"),
    )
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    PF._drop_numeric!(data.polar_nr_cache[].linSolveCache)
    @test !PNM.is_factored(data.polar_nr_cache[].linSolveCache)
    n0 = PF.get_control_sensitivity_refactor_count(data)
    ctx = PF._newton_sensitivity_context(pf, data, 1; linear_solver = "KLU")
    @test PF.get_control_sensitivity_refactor_count(data) == n0 + 1
    @test !_is_finite_difference(ctx)
end

@testset "polar sensitivities fall back when the lean Newton factor fails the residual guard" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    # Only KLU has a lean plan.
    pf = ACPolarPowerFlow(;
        solution_parameters = SolutionParameters(; linear_solver = "KLU"),
    )
    data = PowerFlowData(pf, sys)
    # The first solve builds the lean plan; the second runs on it.
    @test solve_power_flow!(data)
    data.bus_active_power_withdrawals .*= 1.01
    data.bus_reactive_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    cache = data.polar_nr_cache[]
    @test PF._skips_refinement(cache.linSolveCache)
    # The guard accepts the factor at the default tolerance.
    ctx = PF._newton_sensitivity_context(pf, data, 1; linear_solver = "KLU")
    @test PF._wraps_newton_cache(ctx, cache)
    # A negative tolerance fails every residual: the own factor is built.
    n0 = PF.get_control_sensitivity_refactor_count(data)
    PF._NEWTON_FACTOR_GUARD_TOL[] = -1.0
    try
        ctx = PF._newton_sensitivity_context(pf, data, 1; linear_solver = "KLU")
    finally
        PF._NEWTON_FACTOR_GUARD_TOL[] = PF.DEFAULT_REFINEMENT_THRESHOLD
    end
    @test ctx isa PF._SensitivityContext
    @test PF.get_control_sensitivity_refactor_count(data) == n0 + 1
end

@testset "solve counters count without device control and reset per time step" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    pf = ACPolarPowerFlow()
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test PF.get_control_numeric_refactor_count(data) > 0
    @test PF.get_control_inner_solve_count(data) == 0
    data.solve_counters.numeric_refactors[1] = 10^6
    solve_power_flow!(data)
    @test PF.get_control_numeric_refactor_count(data) < 10^6
end

function _shunt_levels(d)
    levels = Float64[0.0]
    for positive in (true, false)
        total = 0.0
        for k in eachindex(d.block_steps)
            on_side = positive == (d.block_dB[k] > 0.0)
            on_side || continue
            for _ in 1:d.block_steps[k]
                total += d.block_dB[k]
                push!(levels, total)
            end
        end
    end
    return levels
end

function _snap_failure_run(; culprit_first::Bool)
    sys = _make_snap_failure_system(; culprit_first = culprit_first)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true, device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    set = PowerFlows.get_controlled_devices(data)
    for d in set.shunts
        b = if maximum(d.block_dB) > 1.0
            1.4647
        else
            0.373
        end
        PowerFlows.apply_parameter!(d, data, b, 1)
    end
    @test with_logger(NullLogger()) do
        PowerFlows._solve_with_q_limits!(pf, data, 1)
    end
    offs = PowerFlows.GroupOffsets(set)
    ok = with_logger(NullLogger()) do
        PowerFlows.snap_and_restore!(
            pf, data, set, 1, zeros(offs.total), offs;
            check_reactive_power_limits = true)
    end
    return ok, set, data
end

@testset "snap failure path is order-independent and on-grid" begin
    on_grid(d) =
        d.continuous || abs(d.current - d.initial) < 1e-9 ||
        any(abs(d.current - lv) < 1e-9 for lv in _shunt_levels(d))
    okA, setA, dataA = _snap_failure_run(; culprit_first = true)
    okB, setB, dataB = _snap_failure_run(; culprit_first = false)
    @test okA && okB
    # The chattering bus ends held at a Q limit (reported), never PV outside its limits.
    q_inside(v) = v[3] - PF.BOUNDS_TOLERANCE <= v[2] <= v[4] + PF.BOUNDS_TOLERANCE
    @test all(q_inside, PF._q_limit_violations(dataA, 1))
    @test all(q_inside, PF._q_limit_violations(dataB, 1))
    @test all(on_grid, setA.shunts) && all(on_grid, setB.shunts)
    @test sort([d.current for d in setA.shunts]) ≈ sort([d.current for d in setB.shunts])
end

@testset "coupled continuous devices settle in few passes" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13; voltage_setpoint = 1.0)
    _add_facts_shunt!(sys, 14; voltage_setpoint = 1.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data = PowerFlowData(pf, sys)
    set = data.controlled_devices
    @test solve_power_flow!(data)
    # The Newton factor is one step before the converged state: allow one more pass than an exact factor.
    @test PF.get_control_inner_solve_count(data) <= 6
    @test all(
        abs(data.bus_magnitude[d.controlled_ix, 1] - d.vset) <= 1e-6 for d in set.facts
    )
end

@testset "issue 562 reproducer converges with control and Q limits" begin
    pf = PF.ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PF.PowerFlowData(pf, _make_issue562_system())
    @test PF.solve_power_flow!(data)
    for d in data.controlled_devices.shunts
        ix = d.bus_ix
        q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
        # Each capacitor backs off, so its generator holds the bus voltage inside its Q limits.
        @test d.current < 1.5
        @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
        @test q_min - PF.BOUNDS_TOLERANCE <= data.bus_reactive_power_injections[ix, 1] <=
              q_max + PF.BOUNDS_TOLERANCE
    end
end

@testset "issue 562: a smaller capacitor backs off only as far as its generator needs" begin
    sys = _make_issue562_system()
    for b in (2, 3, 6)
        set_Y_increase!(get_component(SwitchedAdmittance, sys, "cap$b"), [0.6im])
    end
    pf = PF.ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PF.PowerFlowData(pf, sys)
    @test PF.solve_power_flow!(data)
    # Reference values: the 1.5 p.u. fixture backs cap3 and cap6 off to the same values, and
    # cap2 keeps 0.6 p.u. because its generator is inside its limits there.
    expected = Dict("cap2" => 0.6, "cap3" => 0.246209, "cap6" => 0.16442)
    for d in data.controlled_devices.shunts
        ix = d.bus_ix
        q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
        @test d.current ≈ expected[d.name] atol = 1e-5
        @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
        @test q_min - PF.BOUNDS_TOLERANCE <= data.bus_reactive_power_injections[ix, 1] <=
              q_max + PF.BOUNDS_TOLERANCE
    end
end

@testset "issue 562 discrete: the snap keeps a co-located shunt generator inside its Q limits" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
    for b in (2, 3, 6)
        add_component!(
            sys,
            SwitchedAdmittance(;
                name = "cap$b",
                available = true,
                bus = get_bus(sys, b),
                number_engaged = [5],
                number_of_steps = [5],
                Y_increase = [0.3im],
                voltage_limits = (min = 0.95, max = 1.10),
                control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
            ),
        )
    end
    pf = PF.ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PF.PowerFlowData(pf, sys)
    @test PF.solve_power_flow!(data)
    for d in data.controlled_devices.shunts
        ix = d.bus_ix
        q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
        @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
        @test q_min - PF.BOUNDS_TOLERANCE <= data.bus_reactive_power_injections[ix, 1] <=
              q_max + PF.BOUNDS_TOLERANCE
        @test 0.95 <= data.bus_magnitude[ix, 1] <= 1.10
    end
    cap6 = only(d for d in data.controlled_devices.shunts if d.name == "cap6")
    @test iszero(cap6.current)
end

@testset "a one-block shunt moves for a continuous step below half its block" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    add_component!(
        sys,
        SwitchedAdmittance(;
            name = "s14",
            available = true,
            bus = get_bus(sys, 14),
            number_engaged = [0],
            number_of_steps = [1],
            Y_increase = [0.4im],
            voltage_limits = (min = 0.90, max = 1.10),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ),
    )
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    d = only(data.controlled_devices.shunts)
    @test d.current ≈ 0.4
    @test 0.90 <= data.bus_magnitude[d.controlled_ix, 1] <= 1.10
end

# Shunts with no solve behind them, for the joint-step kernels that read only `name`.
function _placeholder_shunts(n::Int)
    return PowerFlows.AbstractShuntControl[
        PowerFlows.ControlledSwitchedShunt(
            "p$i", 3, 3, 1.0, 0.95, 1.05, [1], [0.5], 0.0, 0.5,
            zeros(Int, 1), true, 0.0, 0.0, false)
        for i in 1:n
    ]
end

@testset "joint continuous step releases a clamped device that can lower the error" begin
    G = [1.0 0.9; 0.9 1.0]
    e = [-0.65, -0.30]
    p_now = [0.0, 0.0]
    lo = [0.0, 0.0]
    hi = [1.0, 1.0]
    devs = _placeholder_shunts(2)
    p, _ = PowerFlows._joint_continuous_targets(devs, 1, G, e, p_now, lo, hi)
    # Reference: grid minimum of the box-constrained least-squares error.
    grid = 0.0:0.01:1.0
    best = argmin([sum(abs2, e + G * [x, y]) for x in grid, y in grid])
    ref = [grid[best[1]], grid[best[2]]]
    @test p ≈ ref atol = 0.01
    # Exact: device 2 stays at 0; device 1 minimizes (p − 0.65)² + (0.9p − 0.3)².
    @test p ≈ [0.92 / 1.81, 0.0] atol = 1e-9
end

@testset "joint continuous step reaches the box KKT point on a 5x5 case" begin
    G = [0.97 -0.35 -1.66 -2.13 0.96; -0.35 1.52 -0.51 0.58 -2.06;
        -1.66 -0.51 6.16 5.65 -1.39; -2.13 0.58 5.65 6.86 -3.65;
        0.96 -2.06 -1.39 -3.65 5.07]
    e = [-0.54, -0.36, 1.88, 1.98, 1.46]
    p_now = [0.0, 1.0, 0.0, 1.0, 0.0]
    lo = zeros(5)
    hi = ones(5)
    p, converged = PowerFlows._joint_continuous_targets(
        _placeholder_shunts(5), 1, G, e, p_now, lo, hi)
    err(x) = sum(abs2, e + G * (x - p_now))
    @test converged
    @test all(lo .<= p .<= hi)
    @test err(p) <= 8.8335
    g = G' * (e + G * (p - p_now))
    for i in 1:5
        if p[i] <= lo[i]
            @test g[i] >= -1e-6
        elseif p[i] >= hi[i]
            @test g[i] <= 1e-6
        else
            @test abs(g[i]) <= 1e-6
        end
    end
    # Reference: long projected-gradient run with step 1/‖GᵀG‖.
    step = 1 / opnorm(G' * G)
    q = copy(p_now)
    for _ in 1:100_000
        q = clamp.(q - step * (G' * (e + G * (q - p_now))), lo, hi)
    end
    @test err(p) ≈ err(q) atol = 1e-8
end

@testset "joint continuous step solves again after the last release" begin
    G = [2.78 -1.46 0.79; -1.46 1.46 -0.83; 0.79 -0.83 0.70]
    e = [-0.344, 1.0196, 1.4254]
    p_now = [1.0, 1.0, 0.0]
    lo = zeros(3)
    hi = ones(3)
    p, _ = PowerFlows._joint_continuous_targets(
        _placeholder_shunts(3), 1, G, e, p_now, lo, hi)
    err(x) = sum(abs2, e + G * (x - p_now))
    # Reference: grid minimum of the box-constrained least-squares error.
    grid = 0.0:0.01:1.0
    best = minimum(err([x, y, z]) for x in grid, y in grid, z in grid)
    @test all(lo .<= p .<= hi)
    @test err(p) <= best + 1e-9
end

@testset "a failed snap restores the shunt block counts" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    add_component!(
        sys,
        SwitchedAdmittance(;
            name = "s14",
            available = true,
            bus = get_bus(sys, 14),
            number_engaged = [0],
            number_of_steps = [1],
            Y_increase = [0.4im],
            voltage_limits = (min = 0.90, max = 1.10),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ),
    )
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    set = data.controlled_devices
    d = only(set.shunts)
    PF.apply_parameter!(d, data, 0.1, 1)
    d.block_n .= 1
    offs = PF.GroupOffsets(set)
    # No solve can reach this tolerance, so every snap trial fails.
    logs, ok = Test.collect_test_logs() do
        PF.snap_and_restore!(
            pf, data, set, 1, zeros(offs.total), offs; maxIterations = 1,
            tol = 1e-300)
    end
    @test !ok
    @test d.current ≈ 0.1
    @test d.block_n == [1]
end

@testset "a FACTS device over its bound at the snapped voltage is clamped" begin
    sys = _make_svc_system(; max_shunt_current = 5.0)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    set = data.controlled_devices
    f = only(set.facts)
    PF.apply_parameter!(f, data, 0.2, 1)
    @test PF._enforce_facts_limits!(pf, data, set, 1)
    @test abs(f.current) <= f.b_lim + 1e-12
    @test f.b_lim ≈ PF._facts_b_limit(f, data.bus_magnitude[f.bus_ix, 1])
end

@testset "a snap on a PV bus updates the generator Q for later shunts" begin
    pf = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PF.PowerFlowData(pf, _make_issue562_system())
    d = first(data.controlled_devices.shunts)
    ix = d.bus_ix
    @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
    q0 = data.bus_reactive_power_injections[ix, 1]
    PF._track_generator_q!(d, data, 1, d.current + 0.1)
    @test data.bus_reactive_power_injections[ix, 1] ≈ q0 + 0.1 * data.bus_magnitude[ix, 1]^2
end

@testset "joint continuous step splits a correction between devices on one bus" begin
    # Devices 1 and 2 share a controlled bus: equal rows and columns of G.
    e = [-0.1, -0.1, -0.05]
    p_now = zeros(3)
    lo = fill(-10.0, 3)
    hi = fill(10.0, 3)
    devs = _placeholder_shunts(3)
    for ε in (0.0, 1e-15)
        G = [0.5 0.5 0.1; 0.5 0.5 0.1; 0.1 0.1 0.3]
        G[1, 2] += ε
        p, _ = PowerFlows._joint_continuous_targets(devs, 1, G, e, p_now, lo, hi)
        @test p[1] ≈ p[2] atol = 1e-6
        @test G * p ≈ -e atol = 1e-6
    end
end

@testset "discrete shunt grid keeps its top level" begin
    for (steps, dB) in ((6, 0.3), (20, 0.05))
        b_max = sum(max.([steps] .* [dB], 0.0); init = 0.0)
        d = PowerFlows.ControlledSwitchedShunt(
            "s", 3, 3, 1.0, 0.95, 1.05, [steps], [dB], 0.0, b_max,
            zeros(Int, 1), false, 0.0, 0.0, false)
        @test PowerFlows._bracketing_levels(d, b_max) == (b_max, b_max)
        @test PowerFlows.snap_to_discrete(d, b_max) == b_max
        @test d.block_n == [steps]
        @test maximum(PowerFlows._grid_levels(d)) == b_max
    end
end

@testset "a small back-off leaves a discrete shunt on its grid" begin
    sys = _make_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    d = first(data.controlled_devices.shunts)
    level = PowerFlows._grid_levels(d)[2]
    d.initial = level
    PowerFlows.apply_parameter!(d, data, level - 1e-6, 1)
    @test abs(d.current - d.initial) < PowerFlows._param_tol(d)
    PowerFlows._snap_device_group!([d], data, 1, zeros(1), 0)
    @test d.current == level
end

@testset "the snap flip list leaves out a shunt on its own PV bus" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
    add_component!(
        sys,
        SwitchedAdmittance(;
            name = "cap2",
            available = true,
            bus = get_bus(sys, 2),
            number_engaged = [5],
            number_of_steps = [5],
            Y_increase = [0.3im],
            voltage_limits = (min = 0.95, max = 1.10),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ),
    )
    pf = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PF.PowerFlowData(pf, sys)
    d = only(data.controlled_devices.shunts)
    @test data.bus_type[d.bus_ix, 1] == PSY.ACBusTypes.PV
    cont = [d.current - 0.15]
    moves = PF._SnapMove[]
    PF._collect_snap_moves!(moves, [d], cont, data, 1)
    @test isempty(moves)
    data.bus_type[d.bus_ix, 1] = PSY.ACBusTypes.PQ
    PF._collect_snap_moves!(moves, [d], cont, data, 1)
    @test length(moves) == 1
end

@testset "FACTS with a non-positive max_reactive_power is not enrolled" begin
    sys = build_ieee14_facts_system()
    facts = only(PSY.get_components(PSY.FACTSControlDevice, sys))
    set_max_reactive_power!(facts, 0.0u"MVA")
    pf = ACPowerFlow(; device_control = PF.ContinuousControl())
    data = @test_logs(
        (:warn, r"max_reactive_power must be positive"),
        match_mode = :any,
        PowerFlows.PowerFlowData(pf, sys),
    )
    @test isnothing(PowerFlows.get_controlled_devices(data))
end

@testset "FACTS with a rejected setpoint injects the same Q in every control mode" begin
    q_at_bus = Dict{String, Float64}()
    for (label, mode) in (
        ("locked", PF.LockedControl()),
        ("continuous", PF.ContinuousControl()),
        ("discrete", PF.DiscreteControl()),
    )
        sys = build_ieee14_facts_system(; vset = 5.0)
        fd = only(get_components(PSY.FACTSControlDevice, sys))
        data = PowerFlowData(ACPolarPowerFlow(; device_control = mode), sys)
        bus_ix = PF.get_bus_lookup(data)[14]
        q_at_bus[label] = PF.get_bus_reactive_power_withdrawals(data)[bus_ix, 1]
    end
    @test q_at_bus["continuous"] ≈ q_at_bus["locked"]
    @test q_at_bus["discrete"] ≈ q_at_bus["locked"]
end

# REF(1) -PS- PQ(2) -line- PV(4) -line- PQ(3) -tap- REF(1). The PV generator at bus 4 has tight Q limits.
function _make_flow_pv_system(; q_limits = (min = -0.05, max = 0.05))
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b4, 0.2, 0.0)
    set_reactive_power_limits!(
        gen,
        (min = q_limits.min * u"SU", max = q_limits.max * u"SU"),
    )
    _add_mp_load!(sys, b2, 0.5, 0.25)
    _add_mp_load!(sys, b3, 0.3, 0.2)
    _add_simple_line!(sys, b2, b4, 1e-2, 5e-2, 0.0)
    _add_simple_line!(sys, b3, b4, 1e-2, 5e-2, 0.0)
    _add_simple_line!(sys, b2, b3, 1e-2, 1e-1, 0.0)
    add_component!(
        sys,
        TwoWindingTransformer(;
            name = "ps_1_2",
            circuit = TransformerCircuit(;
                available = true, arc = Arc(; from = b1, to = b2),
                r = 0.01, x = 0.10, tap = 1.0, alpha = 0.0, rating = 1.0,
                base_power = 100.0,
                control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
                phase_angle_limits = (min = -pi / 6, max = pi / 6),
                controlled_active_power_flow_limits = (min = 0.45, max = 0.55),
                input_basis = u"CU",
            ), input_basis = u"CU",
        ),
    )
    add_component!(
        sys,
        TwoWindingTransformer(;
            name = "tap_1_3",
            circuit = TransformerCircuit(;
                available = true, arc = Arc(; from = b1, to = b3),
                r = 0.01, x = 0.10, tap = 1.0, rating = 1.0, base_power = 100.0,
                control_objective = PSY.TransformerControlObjective.REACTIVE_POWER_FLOW,
                tap_ratio_limits = (min = 0.9, max = 1.1),
                controlled_reactive_power_flow_limits = (min = 0.14, max = 0.16),
                input_basis = u"CU",
            ), input_basis = u"CU",
        ),
    )
    return sys
end

function _check_flow_pv_solve(mode, q_limits, binds, quantized)
    pf = ACPolarPowerFlow(; device_control = mode, check_reactive_power_limits = true)
    data = PowerFlowData(pf, _make_flow_pv_system(; q_limits = q_limits))
    @test solve_power_flow!(data)
    @test all(data.converged)
    set = data.controlled_devices
    ctx = PowerFlows._sensitivity_context(pf, data, 1)
    for d in (only(set.phase_shifters), only(set.flow_taps))
        y = PowerFlows.measured_value(d, data, 1)
        dydp, ok = PowerFlows._linear_plant_sign(d, data, 1, ctx)
        @test ok
        slack = 1e-6
        if quantized
            slack += abs(dydp) * (d.p_max - d.p_min) / (length(d.levels) - 1)
        end
        @test d.band_lo - slack <= y <= d.band_hi + slack
        @test d.p_min <= d.current <= d.p_max
        @test d.current != d.initial
    end
    ix = PF.get_bus_lookup(data)[4]
    q = data.bus_reactive_power_injections[ix, 1]
    @test q_limits.min - PF.BOUNDS_TOLERANCE <= q <= q_limits.max + PF.BOUNDS_TOLERANCE
    if binds
        @test data.bus_type[ix, 1] == PSY.ACBusTypes.PQ
        @test q ≈ q_limits.max atol = 1e-6
    else
        @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
    end
    return data
end

@testset "flow devices and a Q-limited PV bus solve together" begin
    for (mode, quantized) in ((PF.ContinuousControl(), false), (PF.DiscreteControl(), true))
        _check_flow_pv_solve(mode, (min = -0.05, max = 0.05), true, quantized)
        _check_flow_pv_solve(mode, (min = -1.0, max = 1.0), false, quantized)
    end
end

# A sensitivity context with a fixed gain matrix.
struct _FixedGainContext <: PF.AbstractSensitivityContext
    G::Matrix{Float64}
end
PF._continuous_sensitivity_matrix(
    ctx::_FixedGainContext, ::Vector{PF.AbstractShuntControl}, data, ::Int) = ctx.G

@testset "a batched pass that moves no device keeps an unsettled joint step" begin
    sys = _make_ieee14_scaled_load_system(1.0)
    _add_facts_shunt!(sys, 13)
    _add_facts_shunt!(sys, 14)
    pf = ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    set = data.controlled_devices
    @test length(set.facts) == 2
    # Device 1 is at its target. Device 2 is far from its target and its gain is close to zero,
    # so the joint step moves neither and stops before its optimum.
    set.facts[1].vset = PF.measured_value(set.facts[1], data, 1)
    set.facts[2].vset = PF.measured_value(set.facts[2], data, 1) - 0.5
    offs = PF.GroupOffsets(set)
    n = length(set.facts)
    pass(G) = PF._batched_pass!(
        set, offs, data, 1, 1.0, pf, PF._snapshot_state(data, 1), fill(false, n),
        zeros(n),
        zeros(Int, n), zeros(Int, n), ones(Int, n), zeros(n), fill(false, n),
        _FixedGainContext(G))
    before = [d.current for d in set.facts]
    settled, solved, _ = pass([10.0 0.0; 0.0 1.4e-8])
    @test [d.current for d in set.facts] == before
    @test solved
    @test !settled
    # With both devices at their targets, the pass is settled.
    set.facts[2].vset = PF.measured_value(set.facts[2], data, 1)
    settled, solved, _ = pass([10.0 0.0; 0.0 1.4e-8])
    @test solved
    @test settled
end

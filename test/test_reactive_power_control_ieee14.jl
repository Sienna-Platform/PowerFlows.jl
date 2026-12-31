# Reference values below are transcribed from a university power-systems assignment
# (Cañizares, ECE 662 Project 1: Power Flow & Short Circuits — IEEE 14-bus system), part 1.c:
# all P/Q loads increased 40%, solved with generator reactive-power limits enforced. See
# scratchwork/prototyping/reactive-power-tests/reactive-power-devices-solution.md for the
# full transcription (part c, "Table 1: Bus voltage results for different placements of the
# capacitor bank").
#
# The reference solver enforces Q-limits by hand-converting each candidate bus to a PV bus at
# 1.0 pu (their "treat as PV" hint); here that maps onto our `FACTSControlDevice`. It reports
# the required capacitor sizes as 24 MVar (Bus 14) and 18.35 MVar (Bus 13, "clamps to 18 or
# 19" once discretized into blocks) -- our own network reproduces the base voltage profile
# very closely (see the "baseline" testset), but the required-MVar figure is a more sensitive
# derived quantity, so its match is looser than the voltage match.

const IEEE14_NO_CAP_V = Dict(  # Table 1, "No Capacitor" column
    4 => 0.9344,
    7 => 0.9480,
    8 => 0.9907,
    9 => 0.9206,
    10 => 0.9167,
    14 => 0.8959,
    6 => 0.9657,
    11 => 0.9353,
    12 => 0.9404,
    13 => 0.9311,
)
const IEEE14_CAP14_V = Dict(  # Table 1, "Capacitor Placement in Bus 14" column
    4 => 0.9631,
    7 => 0.9983,
    8 => 1.039,
    9 => 0.9827,
    10 => 0.9787,
    14 => 1.00,
    6 => 1.0230,
    11 => 0.9953,
    12 => 1.0044,
    13 => 1.00,
)
const IEEE14_CAP13_V = Dict(  # Table 1, "Capacitor Placement in Bus 13" column
    4 => 0.9559,
    7 => 0.9816,
    8 => 1.023,
    9 => 0.9606,
    10 => 0.9595,
    14 => 0.9502,
    6 => 1.0187,
    11 => 0.9834,
    12 => 1.0025,
    13 => 1.00,
)
const IEEE14_CAP_BUS14_MVAR = 24.0
const IEEE14_CAP_BUS13_MVAR = 18.35

# Generators/synchronous condensers the reference reports as pinned at Q_max ("(H)") once
# Q-limits are enforced under the 40% load increase -- Buses 6 and 8 are the synchronous
# condensers (P_gen = 0), Buses 2 and 3 are the two PV generators. The slack (Bus 1) is never
# Q-limit-checked at all (`_apply_q_limits!` only inspects `ACBusTypes.PV` buses), so it's
# intentionally excluded here.
const IEEE14_PV_QMAX_MVAR = Dict(2 => 50.0, 3 => 40.0, 6 => 24.0, 8 => 24.0)

# Tolerances shared across multiple testsets below (each used in >1 spot; genuine one-offs are
# left as inline literals).
const IEEE14_BASELINE_TABLE_ATOL = 0.01  # system-wide voltage match, no device present
const IEEE14_ELSEWHERE_TABLE_ATOL = 0.02  # system-wide voltage match, with a device present
const FACTS_BUS_VOLTAGE_ATOL = 5e-3  # tight: continuous FACTS device, at its own bus
const SHUNT_BUS_VOLTAGE_ATOL = 0.01  # one discrete step looser: switched shunt, at its own bus
const BUS14_MVAR_ATOL = 3.0  # delivered MVar vs reference's 24 MVar (Bus 14 matches closely)
const BUS13_MVAR_RTOL = 0.25  # coarse plain-MVar comparison (Bus 13 is sensitivity-amplified)
const BLOCK_INTEGER_ATOL = 1e-6  # switched-shunt susceptance snaps to an integer block count

_ieee14_solve(sys, pf) = begin
    data = PowerFlowData(pf, sys)
    converged = solve_power_flow!(data)
    (data, converged)
end

_bus_v(data, bus_lookup, bus_number) = data.bus_magnitude[bus_lookup[bus_number], 1]

# reactive power from a control device, in NU: b * |V|^2 * sys_base_power.
_shunt_mvar(dev, data, bus_lookup, bus_number, base_power) =
    dev.current * _bus_v(data, bus_lookup, bus_number)^2 * base_power

"""Voltage at `bus_number` with NO control device installed (Q-limits still enforced), used
below as the baseline half of a local dV/dQ sensitivity estimate."""
function _ieee14_uncontrolled_voltage(bus_number::Int)
    sys = _make_ieee14_scaled_load_system(1.4)
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data, converged = _ieee14_solve(sys, pf)
    @assert converged
    return _bus_v(data, PF.get_bus_lookup(data), bus_number)
end

"""Predict the MVar the reference solution would need at `bus_number`, using OUR solver's own
local dV/dQ sensitivity there (measured from `v_baseline_ours -> v_final_ours` for `q_mvar_ours`
MVar delivered), applied to the REFERENCE's reported (larger) voltage deficit
`1.0 - v_baseline_ref`.

This exists because Bus 13's required-MVar figure is a much more sensitive derived quantity
than voltage: our own uncontrolled baseline voltage there differs from the reference's
reported baseline by only ~0.003 pu, but Bus 13 has a steep local dV/dQ, so that small
baseline gap alone accounts for most of the difference between our measured MVar and the
reference's reported MVar. This way, we can keep a tighter tolerance."""
function _predict_reference_mvar(
    bus_number::Int,
    v_baseline_ours,
    v_final_ours,
    q_mvar_ours,
)
    dVdQ = (v_final_ours - v_baseline_ours) / q_mvar_ours
    v_baseline_ref = IEEE14_NO_CAP_V[bus_number]
    return (1.0 - v_baseline_ref) / dVdQ
end

@testset "reactive power control: IEEE-14 heavy-load baseline (no device)" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data, converged = _ieee14_solve(sys, pf)
    @test converged
    bus_lookup = PF.get_bus_lookup(data)

    # without any control device, Bus 14 sags below 0.9 pu.
    @test _bus_v(data, bus_lookup, 14) < 0.9

    # check our voltage numbers match the reference.
    for (bus, vref) in IEEE14_NO_CAP_V
        @test isapprox(
            _bus_v(data, bus_lookup, bus),
            vref;
            atol = IEEE14_BASELINE_TABLE_ATOL,
        )
    end

    # check that we get the same buses PV -> PQ switched as the reference.
    base = get_base_power(sys)
    for (bus, qmax) in IEEE14_PV_QMAX_MVAR
        ix = bus_lookup[bus]
        @test data.bus_type[ix, 1] == ACBusTypes.PQ
        @test isapprox(data.bus_reactive_power_injections[ix, 1] * base, qmax; atol = 1e-3)
    end
    @test data.bus_type[bus_lookup[1], 1] == ACBusTypes.REF
end

@testset "reactive power control: FACTS device at Bus 14 -> V=1.0" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 14; voltage_setpoint = 1.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data, converged = _ieee14_solve(sys, pf)
    @test converged
    bus_lookup = PF.get_bus_lookup(data)

    # very tight voltage tolerance at the controlled bus; loose tolerance on MVar.
    @test isapprox(_bus_v(data, bus_lookup, 14), 1.0; atol = FACTS_BUS_VOLTAGE_ATOL)
    facts = only(data.controlled_devices.facts)
    q_mvar = _shunt_mvar(facts, data, bus_lookup, 14, get_base_power(sys))
    @test isapprox(q_mvar, IEEE14_CAP_BUS14_MVAR; atol = BUS14_MVAR_ATOL)

    # moderate voltage tolerance elsewhere
    for (bus, vref) in IEEE14_CAP14_V
        @test isapprox(
            _bus_v(data, bus_lookup, bus),
            vref;
            atol = IEEE14_ELSEWHERE_TABLE_ATOL,
        )
    end
end

@testset "reactive power control: switched shunt at Bus 14 -> V=1.0, clamped MVar" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_switched_shunt!(sys, 14; voltage_setpoint = 1.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data, converged = _ieee14_solve(sys, pf)
    @test converged
    bus_lookup = PF.get_bus_lookup(data)

    # One discrete (1 MVar) step of tolerance on top of the FACTS device's continuous
    # tolerance.
    @test isapprox(_bus_v(data, bus_lookup, 14), 1.0; atol = SHUNT_BUS_VOLTAGE_ATOL)

    shunt = only(data.controlled_devices.shunts)
    # The switched susceptance itself lands on an integer number of 1-MVar blocks (the
    # "clamps to a discrete value" behavior) -- note this is `b * base_power`, not the
    # delivered Q = b * |V|^2 * base_power, since V isn't exactly 1.0 p.u.
    blocks_mvar = shunt.current * get_base_power(sys)
    @test isapprox(blocks_mvar, round(blocks_mvar); atol = BLOCK_INTEGER_ATOL)
    q_mvar = _shunt_mvar(shunt, data, bus_lookup, 14, get_base_power(sys))
    # Delivered MVar should still land close to the reference's continuous 24 MVar requirement.
    @test isapprox(q_mvar, IEEE14_CAP_BUS14_MVAR; atol = BUS14_MVAR_ATOL)
end

@testset "reactive power control: FACTS device at Bus 13 -> V=1.0" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13; voltage_setpoint = 1.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data, converged = _ieee14_solve(sys, pf)
    @test converged
    bus_lookup = PF.get_bus_lookup(data)

    @test isapprox(_bus_v(data, bus_lookup, 13), 1.0; atol = FACTS_BUS_VOLTAGE_ATOL)
    facts = only(data.controlled_devices.facts)
    q_mvar = _shunt_mvar(facts, data, bus_lookup, 13, get_base_power(sys))

    # Coarse comparison on plain MVar.
    @test isapprox(q_mvar, IEEE14_CAP_BUS13_MVAR; rtol = BUS13_MVAR_RTOL)

    # Finer comparison on sensitivity-corrected value (one-off tolerance: this check only
    # appears once, since the switched-shunt version below rounds to a block instead).
    v_baseline_ours = _ieee14_uncontrolled_voltage(13)
    predicted_ref_mvar =
        _predict_reference_mvar(13, v_baseline_ours, _bus_v(data, bus_lookup, 13), q_mvar)
    @test isapprox(predicted_ref_mvar, IEEE14_CAP_BUS13_MVAR; atol = 1.0)

    for (bus, vref) in IEEE14_CAP13_V
        @test isapprox(
            _bus_v(data, bus_lookup, bus),
            vref;
            atol = IEEE14_ELSEWHERE_TABLE_ATOL,
        )
    end
end

@testset "reactive power control: switched shunt at Bus 13 -> clamps near 18-19 MVar" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0)
    pf = ACPolarPowerFlow(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
    )
    data, converged = _ieee14_solve(sys, pf)
    @test converged
    bus_lookup = PF.get_bus_lookup(data)

    @test isapprox(_bus_v(data, bus_lookup, 13), 1.0; atol = SHUNT_BUS_VOLTAGE_ATOL)

    shunt = only(data.controlled_devices.shunts)
    blocks_mvar = shunt.current * get_base_power(sys)
    @test isapprox(blocks_mvar, round(blocks_mvar); atol = BLOCK_INTEGER_ATOL)
    q_mvar = _shunt_mvar(shunt, data, bus_lookup, 13, get_base_power(sys))
    # Coarse comparison on plain MVar.
    @test isapprox(q_mvar, IEEE14_CAP_BUS13_MVAR; rtol = BUS13_MVAR_RTOL)

    # Same sensitivity correction here can't be as tight because shunt clamps to nearest block.
    v_baseline_ours = _ieee14_uncontrolled_voltage(13)
    predicted_ref_mvar =
        _predict_reference_mvar(13, v_baseline_ours, _bus_v(data, bus_lookup, 13), q_mvar)
    @test round(predicted_ref_mvar) in (18.0, 19.0)
end

@testset "Q-limit retries keep the PV setpoint exact (rect and mixed)" begin
    tol = 1e-9
    for pf in (
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = SolutionParameters(; tol),
            check_reactive_power_limits = true,
        ),
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = SolutionParameters(; tol),
            check_reactive_power_limits = true,
        ),
    )
        sys = _make_ieee14_scaled_load_system(1.4)
        data = PowerFlowData(pf, sys)
        vset_before = copy(PF.get_bus_voltage_setpoint(data))
        n_pv_before = count(==(ACBusTypes.PV), data.bus_type[:, 1])
        @test solve_power_flow!(data)
        @test count(==(ACBusTypes.PV), data.bus_type[:, 1]) < n_pv_before
        @test PF.get_bus_voltage_setpoint(data) == vset_before
        for i in findall(==(ACBusTypes.PV), data.bus_type[:, 1])
            @test abs(data.bus_magnitude[i, 1] - vset_before[i, 1]) <= tol
        end
    end
end

# In polar form, the state of a PV bus is Q and the state of a PQ bus is |V|. So `x0` is a start for
# the first round only.
@testset "x0 gives the same solution when a bus reaches its Q limit, $(nameof(F))" for F in
                                                                                       (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow,
)
    function limited_data(pf)
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 0.9)
        b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1)
        _add_simple_thermal_standard!(
            sys, b2, 0.0, 0.0; reactive_power_limits = (min = -0.05, max = 2.0))
        _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
        _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
        _add_mp_load!(sys, b3, 0.3, 0.3)
        return PowerFlowData(pf, sys)
    end
    limits_off = F{NewtonRaphsonACPowerFlow}()
    limits_on = F{NewtonRaphsonACPowerFlow}(; check_reactive_power_limits = true)
    start = limited_data(limits_off)
    @test solve_power_flow!(start)
    x0 = PF.initialize_power_flow_variables(limits_off, start, 1)[3]

    reference = limited_data(limits_on)
    @test solve_power_flow!(reference)
    i = PF.get_bus_lookup(reference)[2]
    @test reference.bus_type[i, 1] == ACBusTypes.PQ
    data = limited_data(limits_on)
    @test solve_power_flow!(data; x0 = copy(x0))
    @test data.bus_magnitude ≈ reference.bus_magnitude atol = 1e-6

    # A loaded solution starts bus 2 at its limit, but `x0` has the state of a PV bus.
    loaded = limited_data(limits_on)
    copyto!(loaded.bus_magnitude, reference.bus_magnitude)
    copyto!(loaded.bus_angles, reference.bus_angles)
    copyto!(
        loaded.bus_reactive_power_injections, reference.bus_reactive_power_injections)
    loaded.q_limit_start[i, 1] = reference.bus_magnitude[i, 1]
    @test solve_power_flow!(loaded; x0 = copy(x0))
    @test loaded.bus_magnitude ≈ reference.bus_magnitude atol = 1e-6
end

@testset "the first Q-limit round changes the buses below Q_min before those above Q_max" begin
    data =
        PowerFlowData(ACPolarPowerFlow(), PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    low, high = findall(==(ACBusTypes.PV), data.bus_type[:, 1])[1:2]
    data.bus_reactive_power_injections[low, 1] =
        data.bus_reactive_power_bounds[low, 1][1] - 1
    data.bus_reactive_power_injections[high, 1] =
        data.bus_reactive_power_bounds[high, 1][2] + 1
    data.q_limit_rounds[1] = 1
    @test !PF._apply_q_limits!(data, 1)
    @test data.bus_type[[low, high], 1] == [ACBusTypes.PQ, ACBusTypes.PV]
    data.q_limit_rounds[1] = 2
    @test !PF._apply_q_limits!(data, 1)
    @test data.bus_type[high, 1] == ACBusTypes.PQ
end

@testset "Q-limit check returns a flipped bus to PV" begin
    data =
        PowerFlowData(ACPolarPowerFlow(), PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    ix = first(findall(==(ACBusTypes.PV), data.bus_type[:, 1]))
    data.bus_type[ix, 1] = ACBusTypes.PQ
    data.q_limit_flipped[ix, 1] = true
    data.bus_voltage_setpoint[ix, 1] = 1.02
    data.bus_magnitude[ix, 1] = 1.03
    data.bus_reactive_power_injections[ix, 1] = data.bus_reactive_power_bounds[ix, 1][2]
    @test !hasfield(typeof(data), :q_limit_vset)
    @test !PF._apply_q_limits!(data, 1)
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test !data.q_limit_flipped[ix, 1]
    @test data.bus_magnitude[ix, 1] == 1.02

    # A bus that used all its returns stays at the limit.
    returns = zeros(Int, size(data.bus_type, 1))
    returns[ix] = PF.MAX_Q_LIMIT_RETURNS
    data.bus_type[ix, 1] = ACBusTypes.PQ
    data.q_limit_flipped[ix, 1] = true
    data.bus_magnitude[ix, 1] = 1.03
    PF._apply_q_limits!(data, 1, true, returns)
    @test data.bus_type[ix, 1] == ACBusTypes.PQ

    data.q_limit_rounds[1] = 3
    data.bus_type[ix, 1] = ACBusTypes.PQ
    data.q_limit_flipped[ix, 1] = true
    data.bus_voltage_setpoint[ix, 1] = 1.02
    PF._reset_q_limit_state!(data, 1)
    @test !any(view(data.q_limit_flipped, :, 1))
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test data.bus_magnitude[ix, 1] == 1.02
    @test PF.get_q_limit_round_count(data, 1) == 3
    solve_power_flow!(data)
    @test PF.get_q_limit_round_count(data, 1) == 0
end

@testset "flipped bus returns to PV in a later inner solve" begin
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data = PowerFlowData(pf, _make_ieee14_scaled_load_system(1.4))
    @test PF._solve_with_q_limits!(pf, data, 1)
    flipped = findall(data.q_limit_flipped[:, 1])
    @test !isempty(flipped)
    base = PowerFlowData(pf, _make_ieee14_scaled_load_system(1.0))
    @test PF._solve_with_q_limits!(pf, base, 1)
    r1 = PF.get_q_limit_round_count(data, 1)
    @test r1 >= 2
    data.bus_active_power_withdrawals[:, 1] ./= 1.4
    data.bus_reactive_power_withdrawals[:, 1] ./= 1.4
    @test PF._solve_with_q_limits!(pf, data, 1)
    # Bus 8 exceeds its Q limit even at the base load, so it stays flipped; the others return.
    @test data.bus_type[:, 1] == base.bus_type[:, 1]
    @test data.q_limit_flipped[:, 1] == base.q_limit_flipped[:, 1]
    @test count(data.q_limit_flipped[:, 1]) < length(flipped)
    @test PF.get_q_limit_round_count(data, 1) > r1
end

@testset "flipped bus returns to PV in a later solve_power_flow! call" begin
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data = PowerFlowData(pf, _make_ieee14_scaled_load_system(1.4))
    @test solve_power_flow!(data)
    flipped = findall(data.q_limit_flipped[:, 1])
    @test !isempty(flipped)
    base = PowerFlowData(pf, _make_ieee14_scaled_load_system(1.0))
    @test solve_power_flow!(base)
    data.bus_active_power_withdrawals[:, 1] ./= 1.4
    data.bus_reactive_power_withdrawals[:, 1] ./= 1.4
    @test solve_power_flow!(data)
    @test data.bus_type[:, 1] == base.bus_type[:, 1]
    @test count(data.q_limit_flipped[:, 1]) < length(flipped)
end

@testset "round-off at the setpoint does not return a flipped bus to PV" begin
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data = PowerFlowData(pf, _make_ieee14_scaled_load_system(1.4))
    @test solve_power_flow!(data)
    ix = findfirst(data.q_limit_flipped[:, 1])
    vset = data.bus_voltage_setpoint[ix, 1]
    for (side, limit) in ((1, 2), (-1, 1))
        data.bus_reactive_power_injections[ix, 1] =
            data.bus_reactive_power_bounds[ix, 1][limit]
        data.bus_magnitude[ix, 1] = vset + side * 1e-9
        @test !PF._should_return_to_pv(data, ix, 1)
        data.bus_magnitude[ix, 1] = vset + side * 1e-4
        @test PF._should_return_to_pv(data, ix, 1)
        data.bus_magnitude[ix, 1] = vset - side * 1e-4
        @test !PF._should_return_to_pv(data, ix, 1)
    end
end

@testset "reactive limit policy" begin
    v = PF.QLimitViolation[
        (3, 0.6, -0.1, 0.5, "Q outside limits"),
        (4, 0.5, -0.1, 0.5, "held at a limit on the wrong side of its setpoint"),
    ]
    @test_logs @test isempty(PF._on_limit_violation(PF.IgnoreViolation(), v, 1))
    @test_logs (:warn, r"time step 1: bus 3") PF._on_limit_violation(
        PF.WarnViolation(), v, 1)
    @test isempty(PF._on_limit_violation(PF.WarnViolation(), PF.QLimitViolation[], 1))
    @test PF._on_limit_violation(PF.StrictViolation(), v, 1) === v
    for policy in (PF.IgnoreViolation(), PF.WarnViolation(), PF.StrictViolation())
        @test_logs @test isempty(PF._on_limit_violation(policy, PF.QLimitViolation[], 1))
    end
end

# Collapsing every generator Q range to its midpoint gives each generator a zero Q band.
function _make_ieee14_collapsed_q_system()
    sys = deepcopy(PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys"))
    for gen in get_components(get_available, ThermalStandard, sys)
        lim = get_reactive_power_limits(gen, u"SU")
        mid = (lim.min + lim.max) / 2
        set_reactive_power_limits!(gen, (min = mid * u"SU", max = mid * u"SU"))
    end
    return sys
end

# A radial chain of PV buses behind a heavy far-end load. Each Q-limit round flips only the
# buses that violate now, so saturation walks toward the source and outlasts the round cap.
function _make_qlimit_cascade_system(; n_buses::Int = 16)
    sys = System(100.0)
    buses = [
        _add_simple_bus!(
            sys, i,
            i == 1 ? ACBusTypes.REF : (i == n_buses ? ACBusTypes.PQ : ACBusTypes.PV),
            230, 1.0,
        ) for i in 1:n_buses
    ]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in 2:(n_buses - 1)
        gen = _add_simple_thermal_standard!(sys, buses[i], 0.0, 0.0)
        set_reactive_power_limits!(gen, (min = -0.02 * u"SU", max = 0.02 * u"SU"))
    end
    for i in 1:(n_buses - 1)
        _add_simple_line!(sys, buses[i], buses[i + 1], 0.0, 0.02, 0.0)
    end
    _add_simple_load!(sys, buses[n_buses], 30.0, 50.0)
    return sys
end

@testset "zero Q band stays PQ without oscillation" begin
    sys = _make_ieee14_collapsed_q_system()
    data = PowerFlowData(ACPolarPowerFlow(; check_reactive_power_limits = true), sys)
    @test solve_power_flow!(data)
    @test PF.get_q_limit_round_count(data, 1) < PF.MAX_REACTIVE_POWER_ITERATIONS
    @test all(!=(ACBusTypes.PV), data.bus_type[:, 1])
end

@testset "the exit status of each time step" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for n_threads in (1, 2)
        params = SolutionParameters(; linear_solver = "KLU", n_threads = n_threads)
        pf = ACPolarPowerFlow(; time_steps = 3, solution_parameters = params)
        data = PowerFlowData(pf, sys)
        @test all(==(ExitStatus.NOT_SOLVED), get_exit_status(data))
        _replicate_col1_to_all_steps!(data, 3)
        # No solution exists at this load.
        data.bus_active_power_withdrawals[:, 2] .*= 100.0
        with_logger(() -> solve_power_flow!(data; time_steps = [1, 2]), NullLogger())
        @test get_exit_status(data) ==
              [ExitStatus.CONVERGED, ExitStatus.FAILED, ExitStatus.NOT_SOLVED]
        @test data.converged == [true, false, false]
    end
    dc = PowerFlowData(DCPowerFlow(), sys)
    @test get_exit_status(dc) == [ExitStatus.NOT_SOLVED]
    solve_power_flow!(dc)
    @test get_exit_status(dc) == [ExitStatus.CONVERGED]
end

@testset "q-limit violation after the round cap (#557)" begin
    sys = _make_qlimit_cascade_system()
    make(policy) = PowerFlowData(
        ACPolarPowerFlow(;
            check_reactive_power_limits = true,
            q_limit_violation = policy,
        ),
        sys,
    )
    d_ignore = make(PF.IgnoreViolation())
    logs, ok = Test.collect_test_logs(() -> solve_power_flow!(d_ignore))
    @test ok
    @test PF.get_q_limit_round_count(d_ignore, 1) == PF.MAX_REACTIVE_POWER_ITERATIONS + 1
    @test get_exit_status(d_ignore) == [ExitStatus.CONVERGED_OUT_OF_BOUNDS]
    @test all(d_ignore.converged)
    @test any(
        l -> l.level == Logging.Warn && occursin("still oscillating", l.message),
        logs,
    )
    @test !any(
        l ->
            l.level == Logging.Warn && occursin(r"Q.*limit", l.message) &&
                !occursin("still oscillating", l.message), logs)

    d_warn = make(PF.WarnViolation())
    logs, ok = Test.collect_test_logs(() -> solve_power_flow!(d_warn))
    @test ok
    names = [string(v[1]) for v in PF._q_limit_violations(d_warn, 1)]
    @test !isempty(names)
    @test any(l -> l.level == Logging.Warn && occursin(first(names), l.message), logs)
    @test get_exit_status(d_warn) == [ExitStatus.CONVERGED_OUT_OF_BOUNDS]

    d_strict = make(PF.StrictViolation())
    d_strict.converged[1] = true
    # Strict throws and names the buses and the step; it marks the step not converged and
    # does not fill the column with NaN.
    @test_throws Regex("time step 1: bus $(first(names))") solve_power_flow!(d_strict)
    @test !d_strict.converged[1]
    @test get_exit_status(d_strict) == [ExitStatus.CONVERGED_OUT_OF_BOUNDS]
    @test !any(isnan, d_strict.bus_magnitude)

    # Only the violating steps lose `converged`; the other steps keep their state.
    v = PF.QLimitViolation[(3, 0.6, -0.1, 0.5, "Q outside limits")]
    d_steps = PowerFlowData(
        ACPolarPowerFlow(; time_steps = 2, check_reactive_power_limits = true), sys)
    d_steps.converged .= true
    @test_throws Regex("time step 2: bus 3") PF._raise_strict_violations!(
        d_steps, [1, 2],
        [
            PF.ColumnResult(PF.ExitStatus.CONVERGED, PF.QLimitViolation[]),
            PF.ColumnResult(PF.ExitStatus.CONVERGED_OUT_OF_BOUNDS, v),
        ])
    @test d_steps.converged == [true, false]

    # A per-call policy overrides the stored one.
    d_override = make(PF.WarnViolation())
    @test_throws Regex(first(names)) solve_power_flow!(
        d_override; q_limit_violation = PF.StrictViolation())
end

@testset "Q-limit return to PV needs a voltage strictly past the setpoint" begin
    data =
        PowerFlowData(ACPolarPowerFlow(), PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    ix = first(findall(==(ACBusTypes.PV), data.bus_type[:, 1]))
    Q_min, Q_max = data.bus_reactive_power_bounds[ix, 1]
    vset = 1.02
    data.bus_type[ix, 1] = ACBusTypes.PQ
    data.q_limit_flipped[ix, 1] = true
    data.bus_voltage_setpoint[ix, 1] = vset

    data.bus_reactive_power_injections[ix, 1] = Q_max
    data.bus_magnitude[ix, 1] = vset
    @test !PF._should_return_to_pv(data, ix, 1)
    data.bus_magnitude[ix, 1] = vset + 1e-5
    @test PF._should_return_to_pv(data, ix, 1)

    data.bus_reactive_power_injections[ix, 1] = Q_min
    data.bus_magnitude[ix, 1] = vset
    @test !PF._should_return_to_pv(data, ix, 1)
    data.bus_magnitude[ix, 1] = vset - 1e-5
    @test PF._should_return_to_pv(data, ix, 1)
end

@testset "flipped PV bus uses updated setpoint on re-solve" begin
    for pf in (
        ACPolarPowerFlow(; check_reactive_power_limits = true),
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
            check_reactive_power_limits = true),
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(; check_reactive_power_limits = true),
    )
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
        data = PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        flipped = findall(data.q_limit_flipped[:, 1])
        @test !isempty(flipped)
        ix = first(flipped)
        bus_number = PF.get_bus_axis(data)[ix]
        bus = first(
            b for
            b in PSY.get_components(PSY.ACBus, sys) if PSY.get_number(b) == bus_number
        )
        new_vset = data.bus_voltage_setpoint[ix, 1] - 0.05
        PF.set_bus_voltage_setpoint!(data, bus, [new_vset])
        @test solve_power_flow!(data)
        @test data.bus_voltage_setpoint[ix, 1] == new_vset
        @test data.bus_type[ix, 1] == ACBusTypes.PV
        @test isapprox(data.bus_magnitude[ix, 1], new_vset; atol = 1e-6)
    end
end

@testset "a solve without Q limits uses up the loaded Q limit starts" begin
    pf = ACPolarPowerFlow(; check_reactive_power_limits = false)
    data = PowerFlowData(pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    data.q_limit_start .= 1.02
    @test solve_power_flow!(data)
    @test all(iszero, data.q_limit_start)
end

@testset "clear_injection_data! clears Q-limit flips and keeps PV/REF setpoints" begin
    pf = ACPolarPowerFlow(; check_reactive_power_limits = true)
    data = PowerFlowData(pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    start_types = copy(data.bus_type)
    @test solve_power_flow!(data)
    @test any(data.q_limit_flipped[:, 1])
    data.bus_magnitude[:, 1] .= NaN
    data.q_limit_start .= 1.02
    PF.clear_injection_data!(data)
    @test !any(data.q_limit_flipped)
    @test all(iszero, data.q_limit_start)
    @test data.bus_type == start_types
    for ix in axes(data.bus_type, 1)
        if data.bus_type[ix, 1] == ACBusTypes.PQ
            @test data.bus_magnitude[ix, 1] == 1.0
        else
            @test data.bus_magnitude[ix, 1] == data.bus_voltage_setpoint[ix, 1]
        end
    end
end

@testset "set_bus_voltage_setpoint! moves the solved magnitude (every solver)" begin
    for pf in (
        ACPolarPowerFlow(),
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(),
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(),
        ACPolarPowerFlow{FastDecoupledACPowerFlow}(),
        ACPolarPowerFlow{GeneralizedAdmittanceACPowerFlow}(),
        ACPolarPowerFlow{RobustHomotopyPowerFlow}(),
    )
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
        data = PowerFlowData(pf, sys)
        buses = Dict(PF.get_bus_axis(data)[ix] => ix for ix in axes(data.bus_type, 1))
        targets = Dict{Int, Float64}()
        for b in PSY.get_components(PSY.ACBus, sys)
            ix = buses[PSY.get_number(b)]
            if data.bus_type[ix, 1] in (ACBusTypes.PV, ACBusTypes.REF)
                targets[ix] = data.bus_voltage_setpoint[ix, 1] + 0.01
                PF.set_bus_voltage_setpoint!(data, b, [targets[ix]])
            end
        end
        @test solve_power_flow!(data)
        for (ix, vset) in targets
            @test isapprox(data.bus_magnitude[ix, 1], vset; atol = 1e-6)
        end
    end
end

@testset "set_bus_voltage_setpoint! rejects a wrong length" begin
    data =
        PowerFlowData(ACPolarPowerFlow(), PSB.build_system(PSB.PSITestSystems, "c_sys14"))
    bus = first(
        PSY.get_components(PSY.ACBus, PSB.build_system(PSB.PSITestSystems, "c_sys14")),
    )
    @test_throws DimensionMismatch PF.set_bus_voltage_setpoint!(data, bus, [1.0, 1.0])
end

@testset "a DC solve that throws does not keep the status of an earlier solve" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        solve_power_flow!(data)
        @test_throws Exception solve_power_flow!(data; linear_solver = "Dense")
        @test get_exit_status(data) == [ExitStatus.NOT_SOLVED]
        @test PF.get_converged(data) == [false]
    end
end

@testset "a solve that throws leaves the status and the converged flag in agreement" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPolarPowerFlow(), sys)
    @test solve_power_flow!(data)
    @test_throws Exception solve_power_flow!(data; linear_solver = "NotASolver")
    @test get_exit_status(data) == [ExitStatus.NOT_SOLVED]
    @test PF.get_converged(data) == [false]
    @test solve_power_flow!(data)
end

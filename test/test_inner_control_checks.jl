const _CHECK_FORMULATIONS = (ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)

function _add_band_shunt!(sys, bus_number::Int, name::String, band; b_max::Float64 = 1.0)
    add_component!(
        sys,
        SwitchedAdmittance(;
            name = name,
            available = true,
            bus = get_bus(sys, bus_number),
            number_engaged = [0],
            number_of_steps = [1],
            Y_increase = [b_max * im],
            voltage_limits = (min = band[1], max = band[2]),
            control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
        ),
    )
    return
end

# REF(1) feeds PQ bus 2 through a weak line. `q_load` pulls bus 2 below every band used here.
function _shared_bus_system(q_load::Float64)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
    _add_mp_load!(sys, b2, 0.5, q_load)
    return sys
end

_continuous_pf(F; kwargs...) =
    F{NewtonRaphsonACPowerFlow}(; device_control = PF.ContinuousControl(), kwargs...)

# Solve with the shunts `(name, band, b_max)` on bus 2. Return the data, |V| at bus 2 and the
# susceptance of each shunt by name.
function _solve_shared_bus(F, q_load::Float64, shunts)
    sys = _shared_bus_system(q_load)
    for (name, band, b_max) in shunts
        _add_band_shunt!(sys, 2, name, band; b_max = b_max)
    end
    data = PowerFlowData(_continuous_pf(F), sys)
    @test solve_power_flow!(data)
    @test isempty(controls_outside_limits(data, 1))
    @test iszero(data.inner_control.epsilon_continuations[1])
    u = Dict(d.name => d.current for d in data.controlled_devices.shunts)
    return data, data.bus_magnitude[PF.get_bus_lookup(data)[2], 1], u
end

@testset "shared bus: one device leads and the other stays at its start value" begin
    # (bands of a and b, the device that must act, the band edge that it reaches)
    cases = (
        ("nested", (0.98, 1.02), (0.97, 1.03), "a", 0.98),
        ("one common edge", (0.98, 1.0), (0.98, 1.05), "a", 0.98),
        ("partial overlap", (0.95, 1.0), (0.98, 1.05), "b", 0.98),
    )
    for F in _CHECK_FORMULATIONS, (label, band_a, band_b, leader, edge) in cases
        @testset "$label $(nameof(F))" begin
            data, v, u = _solve_shared_bus(F, 0.6, (("a", band_a, 1.0), ("b", band_b, 1.0)))
            bands = Dict("a" => band_a, "b" => band_b)
            _, v_alone, u_alone =
                _solve_shared_bus(F, 0.6, ((leader, bands[leader], 1.0),))
            other = only(setdiff(("a", "b"), (leader,)))
            @test v ≈ edge atol = 1e-6
            @test v ≈ v_alone atol = 1e-8
            @test u[leader] ≈ u_alone[leader] atol = 1e-6
            @test abs(u[other]) <= 1e-10
        end
    end
end

@testset "shared bus: a very small impedance joins two buses" begin
    # Bus 4 hangs on bus 2. Only the tie of 0.001 p.u. makes one shared bus.
    for (x_tie, n_shared) in ((1e-3, 1), (0.05, 0))
        sys = _shared_bus_system(0.6)
        bus4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230.0)
        _add_simple_line!(sys, PSY.get_bus(sys, 2), bus4, 0.0, x_tie)
        _add_band_shunt!(sys, 2, "a", (0.98, 1.0))
        _add_band_shunt!(sys, 4, "b", (0.97, 1.01))
        data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
        set = data.inner_control
        @test length(set.shared_buses) == n_shared
        @test solve_power_flow!(data)
        if n_shared == 1
            follower = only(k for k in eachindex(set.rows) if set.waiting[k, 1])
            @test set.u[follower, 1] == set.u0[follower, 1]
            @test all(
                0.98 - 1e-6 .<=
                data.bus_magnitude[
                    [PF.get_bus_lookup(data)[b] for b in (2, 4)], 1] .<= 1.0 + 1e-6,
            )
        end
    end
end

@testset "shared bus: the second device helps when the first is at its rail" begin
    for F in _CHECK_FORMULATIONS
        data, v, u = _solve_shared_bus(
            F, 0.6, (("a", (0.98, 1.02), 0.1), ("b", (0.97, 1.03), 1.0)))
        @test u["a"] ≈ 0.1 atol = 1e-6
        @test v ≈ 0.97 atol = 1e-6
        @test 0.0 < u["b"] < 1.0
    end
end

# Two shunts share the lower band edge, and one shunt cannot reach it. Before the clamp, trust
# region failed on this case and a free pair met the edge with any split of the two shunts.
@testset "shared bus: a device at its rail is clamped there" begin
    for F in _CHECK_FORMULATIONS, S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
        sys = _shared_bus_system(1.2)
        _add_band_shunt!(sys, 2, "a", (0.98, 1.0))
        _add_band_shunt!(sys, 2, "b", (0.98, 1.05))
        data = PowerFlowData(F{S}(; device_control = PF.ContinuousControl()), sys)
        @test solve_power_flow!(data)
        @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 0.98 atol = 1e-6
        u = Dict(d.name => d.current for d in data.controlled_devices.shunts)
        @test u["a"] ≈ 1.0 atol = 1e-9
        @test 0.0 < u["b"] < 1.0
        set = data.inner_control
        clamped = only(k for k in eachindex(set.rows) if PF._is_clamped(set, k, 1))
        set.κ[clamped, 1] = -set.κ[clamped, 1]
        @test clamped in PF._rows_with_wrong_gain_sign(PF.get_pf(data), data, 1)
    end
end

# Bands [0.95, 1.0] and [0.98, 1.05]: "a" leads and cannot reach 0.95 alone. When "b" then brings
# the bus to 0.98, "a" is inside its band and must go back to its start value.
@testset "shared bus: a clamped device in its band goes back to its start value" begin
    for F in _CHECK_FORMULATIONS
        _, v, u = _solve_shared_bus(
            F, 0.6, (("a", (0.95, 1.0), 0.1), ("b", (0.98, 1.05), 1.0)))
        @test v ≈ 0.98 atol = 1e-6
        @test abs(u["a"]) <= 1e-10
        @test 0.0 < u["b"] < 1.0
    end
end

@testset "shared bus: a FACTS device leads a shunt" begin
    for F in _CHECK_FORMULATIONS
        sys = _shared_bus_system(0.6)
        _add_band_shunt!(sys, 2, "b", (0.97, 1.03))
        _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0)
        data = PowerFlowData(_continuous_pf(F), sys)
        @test solve_power_flow!(data)
        @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 1.0 atol = 1e-6
        @test abs(only(data.controlled_devices.shunts).current) <= 1e-10
        @test only(data.controlled_devices.facts).current > 0.1
        @test iszero(data.inner_control.epsilon_continuations[1])
    end
end

@testset "shared bus: a tap and a shunt with different bands" begin
    for F in _CHECK_FORMULATIONS
        sys = _make_multiperiod_tap_system()
        _add_band_shunt!(sys, 2, "b", (0.97, 1.03))
        data = PowerFlowData(_continuous_pf(F), sys)
        @test solve_power_flow!(data)
        @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 1.0 atol = 1e-6
        @test abs(only(data.controlled_devices.shunts).current) <= 1e-10
        @test iszero(data.inner_control.epsilon_continuations[1])
    end
end

# The plan of the pivot order for the next steps is built with the waiting rows held.
@testset "shared bus: later time steps give the same solution as a single step" begin
    for F in _CHECK_FORMULATIONS
        sys = _shared_bus_system(0.6)
        _add_band_shunt!(sys, 2, "a", (0.98, 1.0); b_max = 0.1)
        _add_band_shunt!(sys, 2, "b", (0.98, 1.05))
        params = SolutionParameters(; linear_solver = "KLU")
        single = PowerFlowData(_continuous_pf(F; solution_parameters = params), sys)
        @test solve_power_flow!(single)
        data = PowerFlowData(
            _continuous_pf(F; time_steps = 4, solution_parameters = params), sys)
        _replicate_col1_to_all_steps!(data, 4)
        @test solve_power_flow!(data)
        @test iszero(sum(data.inner_control.epsilon_continuations))
        for t in 1:4
            @test data.bus_magnitude[:, t] ≈ single.bus_magnitude[:, 1] atol = 1e-8
            @test data.inner_control.u[:, t] ≈ single.inner_control.u[:, 1] atol = 1e-6
        end
    end
end

@testset "shared bus: bands without a common value end at one of the bands" begin
    _, v, u = _solve_shared_bus(
        ACPolarPowerFlow, 0.6, (("a", (0.93, 0.96), 1.0), ("b", (0.99, 1.02), 1.0)))
    @test v ≈ 0.93 atol = 1e-6
    @test abs(u["b"]) <= 1e-10
end

@testset "gain sign check finds a gain with the wrong sign" begin
    for F in _CHECK_FORMULATIONS
        data, _, _ = _solve_shared_bus(F, 0.6, (("a", (0.98, 1.02), 1.0),))
        pf = PF.get_pf(data)
        set = data.inner_control
        hold = copy(set.hold)
        dr = copy(set.dr)
        @test isempty(PF._rows_with_wrong_gain_sign(pf, data, 1))
        set.κ[1, 1] = -set.κ[1, 1]
        @test PF._rows_with_wrong_gain_sign(pf, data, 1) == [1]
        @test set.hold == hold
        @test !set.release_pending[1]
        @test set.dr == dr
    end
end

# Two banks that are fully engaged below their band: the shared state has no room to move up.
@testset "a group at its rail does not make the Jacobian singular" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    for name in ("a", "b")
        sa = _add_switched_shunt!(
            sys, 14; voltage_setpoint = 1.1, deadband = 0.0, n_steps = 1, name = name)
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        PSY.set_number_engaged!(sa, [1])
    end
    for F in _CHECK_FORMULATIONS
        data = PowerFlowData(F(; device_control = PF.ContinuousControl()), sys)
        set = data.inner_control
        @test only(set.groups).members == [1, 2]
        @test_logs min_level = Logging.Warn @test solve_power_flow!(data)
        @test set.y[1, 1] < set.rows[1].y_lo
        @test set.u[:, 1] ≈ [row.u_hi for row in set.rows]
        @test set.ξ[1, 1] ≈ 0.5
    end
end

@testset "a device without a consistent gain stays at its data setting" begin
    data, _, _ = _solve_shared_bus(ACPolarPowerFlow, 0.6, (("a", (0.98, 1.02), 1.0),))
    set = data.inner_control
    @test abs(set.u[1, 1] - set.u0[1, 1]) > 1e-3
    PF._set_waiting!(set, [1], 1)
    set.resume[1] = true
    @test PF._run_q_limit_rounds!(PF.get_pf(data), data, 1)
    @test isapprox(set.u[1, 1], set.u0[1, 1]; atol = 1e-12)
    @test isempty(PF._rows_with_wrong_gain_sign(PF.get_pf(data), data, 1))
end

# Without the check, trust region ends here at 1.49 and 1.52 pu with both shunts at their upper
# rail, because the gain at the release was negative. The band is [0.964, 0.985].
@testset "a wrong gain sign does not give a solution on the wrong rail" begin
    band = (0.9642332887430107, 0.9854215437901154)
    sys = deepcopy(PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys"))
    for b in (4, 5)
        _add_band_shunt!(sys, b, "cap$b", band; b_max = 2.6260630148281336)
    end
    for (F, S) in (
        (ACPolarPowerFlow, TrustRegionACPowerFlow),
        (ACMixedPowerFlow, NewtonRaphsonACPowerFlow),
    )
        pf = F{S}(;
            device_control = PF.ContinuousControl(),
            check_reactive_power_limits = true, correct_bustypes = true,
            solution_parameters = SolutionParameters(; linear_solver = "KLU"))
        data = PowerFlowData(pf, sys)
        data.bus_active_power_withdrawals .*= 2.354590086385108
        data.bus_reactive_power_withdrawals .*= 2.354590086385108
        @test solve_power_flow!(data)
        for d in data.controlled_devices.shunts
            @test band[1] - 1e-6 <= data.bus_magnitude[d.bus_ix, 1] <= band[2] + 1e-6
        end
    end
end

# The gain refresh held a group at its start value. The solve then left the solution at each
# refresh and did not converge.
@testset "two shunts with one band solve like one shunt of their total size" begin
    band = (0.97, 0.98)
    for F in _CHECK_FORMULATIONS, q_load in (0.4, 0.7, 1.0)
        single, v_one, u_one = _solve_shared_bus(F, q_load, (("a", band, 1.0),))
        two, v_two, u_two =
            _solve_shared_bus(F, q_load, (("a", band, 0.5), ("b", band, 0.5)))
        @test length(two.inner_control.groups) == 1
        @test v_two ≈ v_one atol = 1e-8
        @test u_two["a"] + u_two["b"] ≈ u_one["a"] atol = 1e-6
        @test u_two["a"] ≈ u_two["b"] atol = 1e-8
        @test two.iterations[1] <= single.iterations[1] + 2
    end
end

# Two shunts with 0.5 p.u. in service and `headroom` left on bus `bus_number`.
function _add_shunts_near_rail!(sys, bus_number::Int, headroom::Float64)
    for name in ("a", "b")
        add_component!(
            sys,
            SwitchedAdmittance(;
                name = name,
                available = true,
                bus = get_bus(sys, bus_number),
                number_engaged = [1, 0],
                number_of_steps = [1, 1],
                Y_increase = [0.5im, headroom * im],
                voltage_limits = (min = 0.98, max = 1.02),
                control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
            ),
        )
    end
    return
end

@testset "a shunt group near its upper rail moves down, $(nameof(F)), headroom $headroom" for F in
                                                                                              _CHECK_FORMULATIONS,
    headroom in (1e-4, 1e-3, 5e-3)

    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1)
    _add_simple_line!(sys, b1, b2, 0.0, 0.18, 0.0)
    _add_shunts_near_rail!(sys, 2, headroom)
    data = PowerFlowData(_continuous_pf(F), sys)
    @test solve_power_flow!(data)
    @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 1.02 atol = 1e-6

    # Round 1 holds bus 2 at 0.9, so the group goes to its upper rail. Then the generator reaches
    # its lower limit, the voltage rises, and the group must move down from that rail.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 0.9)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1)
    _add_simple_thermal_standard!(
        sys, b2, 0.0, 0.0; reactive_power_limits = (min = -0.1, max = 2.0))
    _add_simple_line!(sys, b1, b2, 0.0, 0.1, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.05, 0.0)
    _add_shunts_near_rail!(sys, 3, headroom)
    data = PowerFlowData(_continuous_pf(F; check_reactive_power_limits = true), sys)
    @test solve_power_flow!(data)
    @test data.q_limit_rounds[1] > 1
    @test data.bus_magnitude[PF.get_bus_lookup(data)[3], 1] ≈ 1.02 atol = 1e-6
end

# 3 * 0.1 > 0.3, so two full banks have a headroom of 5.6e-17. The group must stay at that rail.
@testset "a shunt group with a headroom of rounding size stays at its rail, $(nameof(F))" for F in
                                                                                              _CHECK_FORMULATIONS
    sys = _shared_bus_system(1.0)
    for name in ("a", "b")
        sa = SwitchedAdmittance(;
            name = name,
            available = true,
            bus = get_bus(sys, 2),
            number_engaged = [3],
            number_of_steps = [3],
            Y_increase = [0.1im],
            voltage_limits = (min = 0.98, max = 1.02),
            control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
        )
        PSY.set_admittance_setting!(sa, 0.3)
        add_component!(sys, sa)
    end
    data = PowerFlowData(_continuous_pf(F), sys)
    shunts = data.controlled_devices.shunts
    @test all(d -> 0.0 < d.b_max - d.initial < 1e-15, shunts)
    @test solve_power_flow!(data)
    @test all(d -> isapprox(d.current, 0.3; atol = 1e-6), shunts)
end

# The FACTS limit is a current, so its susceptance limit moves with the voltage. The shunt starts to
# help after the FACTS device is at that limit, and both stay inside their limits.
@testset "shared bus: no setting ends outside its limits" begin
    for F in _CHECK_FORMULATIONS, svc_mva in (5.0, 20.0), q_load in (0.3, 0.6, 1.2, -0.3)
        sys = _shared_bus_system(q_load)
        _add_band_shunt!(sys, 2, "b", (0.97, 1.03))
        _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0, max_shunt_current = svc_mva)
        data = PowerFlowData(_continuous_pf(F), sys)
        @test solve_power_flow!(data)
        @test isempty(controls_outside_limits(data, 1))
    end
end

# One device more or less than a full block must not change a gain.
@testset "the gains do not depend on the block of right-hand sides" begin
    sys = deepcopy(PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys"))
    for b in (4, 5, 7, 9, 10, 14)
        _add_band_shunt!(sys, b, "cap$b", (1.03, 1.05))
    end
    for F in _CHECK_FORMULATIONS
        pf = _continuous_pf(F)
        data = PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        set = data.inner_control
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        cache = PF._local_state_factor!(J.Jv, data, 1)
        function gain(rows)
            gains = zeros(length(rows))
            PF._forward_gains!(gains, residual, data, set, rows, cache, 1)
            return gains
        end
        one_by_one = [only(gain([k])) for k in eachindex(set.rows)]
        @test all(!iszero, one_by_one)
        for m in (PF.KLU_RHS_PER_PASS - 1):length(set.rows)
            @test gain(collect(1:m)) ≈ one_by_one[1:m] rtol = 1e-12
        end
        # The half solves on the LU factors give the same gains.
        gains = zeros(length(set.rows))
        PF._half_solve_gains!(
            gains, residual, data, set, collect(eachindex(set.rows)), cache,
            PF.ControlHalfSolves(), 1)
        @test gains ≈ one_by_one rtol = 1e-12
    end
end

# A row that leaves the held branch puts a zero on a pivot of the last factor. The fold monitor must
# not read that as a singular Jacobian.
@testset "a control row that changes its branch is not a fold" begin
    data, _, _ = _solve_shared_bus(ACPolarPowerFlow, 0.6, (("a", (0.98, 1.02), 1.0),))
    pf = PF.get_pf(data)
    set = data.inner_control
    set.release_pending[1] = true
    residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
    cache = PF._local_state_factor!(J.Jv, data, 1)
    set.release_pending[1] = false
    residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
    slot = set.tail_offset + set.tail_slot[1]
    @test iszero(J.Jv[slot, slot])
    @test abs(det(Matrix(J.Jv))) > 1e-6
    @test PNM.factor!(cache, J.Jv) == PNM.Pivoting.REPLACED
    state = PF.SolverDiagnosticsState(size(J.Jv, 1))
    set.release_pending[1] = true
    # `J_held` is `J`: keep the values of `J` for the diagnostic call.
    values_J = copy(SparseArrays.nonzeros(J.Jv))
    _, J_held = PF._sensitivity_residual_jacobian(pf, data, 1)
    cache = PF._local_state_factor!(J_held.Jv, data, 1)
    copyto!(SparseArrays.nonzeros(J.Jv), values_J)
    @test !PF.run_solver_diagnostics!(
        state, "test", residual, J, data, 1, cache, false, true)
end

@testset "stop_at_fold skips the continuation of a case without a solution" begin
    sys = _shared_bus_system(5.0)
    _add_band_shunt!(sys, 2, "a", (0.98, 1.02); b_max = 0.1)
    for F in _CHECK_FORMULATIONS, stop in (false, true)
        params = SolutionParameters(; linear_solver = "KLU", stop_at_fold = stop)
        data = PowerFlowData(_continuous_pf(F; solution_parameters = params), sys)
        @test !with_logger(() -> solve_power_flow!(data), NullLogger())
        # Without `stop_at_fold`, the start with only the FACTS devices free also tries it.
        @test data.inner_control.epsilon_continuations[1] == 2 * Int(!stop)
    end
end

@testset "shared bus: an SVC stays inside its reactive power limit when a shunt raises the voltage" begin
    # (setpoint of the SVC, its reactive power limit in MVA, band of the shunt, load)
    cases = (
        (1.0, 19.0, (0.99, 1.03), 1.2),
        (1.0, 19.5, (0.985, 1.03), 1.2),
        (1.07, 22.0, (1.05, 1.10), 1.2),
    )
    for F in _CHECK_FORMULATIONS, (vset, q_cap, band, q_load) in cases
        sys = _shared_bus_system(q_load)
        _add_band_shunt!(sys, 2, "shunt", band; b_max = 2.0)
        svc = _add_facts_shunt!(sys, 2; voltage_setpoint = vset, max_shunt_current = 20.0)
        PSY.set_max_reactive_power!(svc, q_cap * u"MVA")
        PSY.set_shunt_control_type!(svc, PSY.FACTSShuntControlType.SVC)
        data = PowerFlowData(_continuous_pf(F), sys)
        @testset "$(nameof(F)), limit $q_cap MVA" begin
            @test solve_power_flow!(data)
            @test isempty(controls_outside_limits(data, 1))
            V = data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
            @test V ≈ band[1] atol = 1e-6
            # The SVC is at the lower of its reactive power limit and its rating.
            @test only(data.controlled_devices.facts).current * V^2 ≈
                  min(q_cap / 100, 0.2 * V^2) atol = 1e-6
        end
    end
end

@testset "shared bus: a pinned member does not keep its group from acting" begin
    sys = _shared_bus_system(0.3)
    _add_band_shunt!(sys, 2, "narrow", (0.995, 1.005); b_max = 0.05)
    _add_band_shunt!(sys, 2, "continuous", (0.99, 1.01))
    discrete = _add_switched_shunt!(
        sys, 2; voltage_setpoint = 1.0, deadband = 0.01, n_steps = 20,
        mvar_per_step = 5.0, name = "discrete")
    PSY.set_control_mode!(
        discrete, PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE)
    data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    @test solve_power_flow!(data)
    set = data.inner_control
    members = only(set.groups).members
    pinned = only(
        k for k in members if
        !PF._is_continuous(PF._row_device(data.controlled_devices, set.offsets, k)))
    data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] = 0.95
    for (pins, released) in (([pinned], true), (members, false))
        set.waiting[:, 1] .= false
        set.waiting[members, 1] .= true
        set.pinned[:, 1] .= false
        set.pinned[pins, 1] .= true
        set.u[members, 1] .= set.u0[members, 1]
        PF._update_waiting!(
            set, data, zeros(Int, length(set.shared_buses)),
            fill(false, length(set.rows)), 1)
        @test set.waiting[first(members), 1] == !released
    end
end

@testset "discrete tier: a group member that did not move keeps an off-grid data setting" begin
    sys = _make_ieee14_scaled_load_system(1.0)
    discrete = _add_switched_shunt!(
        sys, 13; deadband = 0.2, n_steps = 1, mvar_per_step = 10.0, name = "discrete")
    PSY.set_admittance_setting!(discrete, 0.04)
    continuous = _add_switched_shunt!(
        sys, 13; deadband = 0.2, n_steps = 1, mvar_per_step = 10.0, name = "continuous",
    )
    PSY.set_control_mode!(
        continuous, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    @test length(data.inner_control.groups) == 1
    @test solve_power_flow!(data)
    d = only(d for d in data.controlled_devices.shunts if d.name == "discrete")
    @test d.current == d.initial
end

@testset "a solve from the solution as x0 converges, load $scale, $(nameof(typeof(mode)))" for scale in
                                                                                               (
        1.0, 1.1),
    mode in (PF.ContinuousControl(), PF.DiscreteControl())

    # The two devices share a bus, so one variable ξ moves both.
    sys = _make_ieee14_scaled_load_system(scale)
    _add_facts_shunt!(sys, 14; max_shunt_current = 5.0)
    _add_switched_shunt!(sys, 14; n_steps = 8, mvar_per_step = 5.0, deadband = 0.0)
    data = PowerFlowData(ACPolarPowerFlow(; device_control = mode), sys)
    @test solve_power_flow!(data)
    V, u = copy(data.bus_magnitude), copy(data.inner_control.u)
    x0 = PF.calculate_x0(data, 1)
    given = copy(x0)
    @test solve_power_flow!(data; x0)
    @test x0 == given
    @test data.bus_magnitude ≈ V
    @test data.inner_control.u ≈ u atol = 1e-8
    @test iszero(data.inner_control.epsilon_continuations[1])
end

@testset "a tap that responds against its direction stays at its setting" begin
    data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.ContinuousControl()),
        _make_solvable_tap_shunt_system(),
    )
    set = data.inner_control
    tap = only(data.controlled_devices.voltage_taps)
    # The regulated bus is on the other side: a higher ratio must lower its voltage.
    @test tap.tap_direction == -1.0
    @test PF._against_tap_direction(data, set, 1, 0.1)
    @test !PF._against_tap_direction(data, set, 1, -0.1)
    # The rule applies to voltage taps only.
    @test !PF._against_tap_direction(data, set, set.offsets.shunts + 1, -0.1)
    tap.tap_direction = 1.0
    @test PF._against_tap_direction(data, set, 1, -0.1)
    tap.tap_direction = 0.0
    @test !PF._against_tap_direction(data, set, 1, 0.1)
    @test !PF._against_tap_direction(data, set, 1, -0.1)

    # A bus that is not an end of the arc is on the side that the circuit states.
    circuit = PSY.get_circuit(
        only(get_components(PSY.TwoWindingTransformer, _make_solvable_tap_shunt_system())),
    )
    for (side, direction) in (("FROM", 1.0), ("TO", -1.0), ("UNDEFINED", 0.0))
        PSY.set_regulated_bus_orientation!(
            circuit, getproperty(PSY.TransformerRegulationOrientation, Symbol(side)))
        @test PF._tap_direction(circuit, 1, 2, 3) == direction
        @test PF._tap_direction(circuit, 1, 2, 1) == 1.0
        @test PF._tap_direction(circuit, 1, 2, 2) == -1.0
    end
end

@testset "tap 2-3 regulates bus $regulated, orientation $side" for (
    regulated,
    side,
    regulates,
) in (
    (4, "UNDEFINED", true),
    (4, "FROM", true),
    (4, "TO", false),
    (3, "UNDEFINED", true),
    (3, "FROM", true),
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2, b3, b4 = [_add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0) for i in 2:4]
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b3, 30.0, 10.0)
    _add_simple_load!(sys, b4, 30.0, 15.0)
    for (from, to) in ((b1, b2), (b1, b3), (b2, b4))
        _add_simple_line!(sys, from, to, 0.01, 0.1, 0.0)
    end
    target = 0.97
    if regulated == 3
        target = 0.985
    end
    circuit = PSY.TransformerCircuit(;
        available = true,
        arc = PSY.Arc(; from = b2, to = b3),
        r = 0.01,
        x = 0.1,
        tap = 1.0,
        rating = 1.0,
        base_power = 100.0,
        control_objective = PSY.TransformerControlObjective.VOLTAGE,
        regulated_bus = get_bus(sys, regulated),
        regulated_bus_orientation = getproperty(
            PSY.TransformerRegulationOrientation, Symbol(side)),
        tap_ratio_limits = (min = 0.9, max = 1.1),
        controlled_voltage_limits = (min = target, max = target),
        input_basis = u"CU",
    )
    add_component!(
        sys, PSY.TwoWindingTransformer(; name = "tap", circuit, input_basis = u"CU"))
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.ContinuousControl()), sys)
    logs, converged = Test.collect_test_logs(; min_level = Logging.Warn) do
        solve_power_flow!(data)
    end
    @test converged
    V = data.bus_magnitude[PF.get_bus_lookup(data)[regulated], 1]
    tap = only(data.controlled_devices.voltage_taps)
    @test isapprox(V, target; atol = 1e-6) == regulates
    @test (tap.current == 1.0) == !regulates
    @test any(l -> occursin("against the tap direction", string(l.message)), logs) ==
          !regulates
end

# The generator at bus 3 reaches its limit after the first round, so a second round runs.
@testset "a reactive limit round keeps the band midpoint, $(nameof(F))" for F in
                                                                            _CHECK_FORMULATIONS
    function solve_case(q_max)
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, 1.0)
        _add_simple_source!(sys, b1)
        _add_simple_thermal_standard!(
            sys, b3, 0.2, 0.0; reactive_power_limits = (min = -1.0, max = q_max))
        _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
        _add_simple_line!(sys, b2, b3, 0.01, 0.2, 0.0)
        _add_mp_load!(sys, b2, 0.5, 0.3)
        _add_band_shunt!(sys, 2, "a", (0.97, 1.01))
        data = PowerFlowData(
            _continuous_pf(F; check_reactive_power_limits = true,
                solution_parameters = SolutionParameters(; band_target = PF.BandMidpoint())), sys)
        @test solve_power_flow!(data)
        ix = PF.get_bus_lookup(data)
        return data, data.bus_magnitude[ix[2], 1],
        data.bus_reactive_power_injections[ix[3], 1]
    end
    _, _, q = solve_case(1.0)
    data, v, _ = solve_case(q - 0.02)
    @test data.q_limit_rounds[1] == 2
    @test v ≈ 0.99 atol = 1e-6
end

# The generator at bus 2 holds the voltage near the shunt in the first round and is at its limit in
# the second. The gain of the shunt is then 4 times the kept gain, and `κ` must follow.
@testset "a bus at its Q limit makes a kept gain larger, $(nameof(F))" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.007)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.036)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1)
    _add_simple_thermal_standard!(
        sys, b2, 0.0, 0.0; reactive_power_limits = (min = -0.06, max = 0.153))
    _add_simple_line!(sys, b1, b2, 0.01, 0.1564, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.05, 0.0)
    _add_mp_load!(sys, b3, 0.2, 0.7019)
    _add_band_shunt!(sys, 3, "cap", (0.98, 1.02); b_max = 1.5)
    pf = F(; device_control = PF.ContinuousControl(), check_reactive_power_limits = true)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    @test data.q_limit_rounds[1] == 2
    @test data.bus_magnitude[PF.get_bus_lookup(data)[3], 1] ≈ 0.98 atol = 1e-6
    @test PF.get_numeric_refactor_count(data, 1) <= 12
end

@testset "a later Q-limit round keeps the gains, $(nameof(typeof(mode)))" for mode in (
    PF.ContinuousControl(), PF.DiscreteControl())
    sensitivity_solves = map(((0.1, 2), (0.3, 3))) do (q_max, rounds)
        pf = ACPolarPowerFlow(;
            device_control = mode, check_reactive_power_limits = true,
            correct_bustypes = true)
        data = PowerFlowData(pf, _engine_fixture())
        pv = findall(==(ACBusTypes.PV), data.bus_type[:, 1])
        data.bus_reactive_power_bounds[pv, 1] .= Ref((-0.1, q_max))
        @test solve_power_flow!(data)
        @test data.q_limit_rounds[1] == rounds
        solves = data.solve_counters.counts[PF.SENSITIVITY_SOLVES, 1]
        @test isempty(control_residual_violations(pf, data, 1; tol = 1e-8))
        # Each later round checks the size of the kept gains one time.
        return solves - 2 * (rounds - 1)
    end
    # Only the first round and the final sign check calculate gains. A FACTS device that ends on
    # its target needs no sign at the check.
    @test sensitivity_solves == (5, 4)
end

# The tap has |y| above the tie threshold, but it holds its two buses apart. A line beside it
# does not, so it still makes one shared bus.
@testset "shared bus: a controlled branch does not join its buses" begin
    for (tie, n_shared) in ((false, 0), (true, 1))
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
        _add_mp_load!(sys, b3, 0.5, 0.2)
        tie && _add_simple_line!(sys, b2, b3, 0.0, 0.0015, 0.0)
        add_component!(
            sys,
            TwoWindingTransformer(;
                name = "tap",
                circuit = TransformerCircuit(;
                    available = true,
                    arc = Arc(; from = b2, to = b3),
                    r = 0.0,
                    x = 0.0015,
                    tap = 1.0,
                    rating = 1.0,
                    base_power = 100.0,
                    tap_ratio_limits = (min = 0.9, max = 1.1),
                    regulated_bus = b3,
                    controlled_voltage_limits = (min = 1.03, max = 1.04),
                    control_objective = PSY.TransformerControlObjective.VOLTAGE,
                    input_basis = u"CU",
                ),
                input_basis = u"CU",
            ),
        )
        _add_band_shunt!(sys, 2, "cap", (0.98, 1.0))
        data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
        @test length(data.inner_control.shared_buses) == n_shared
        if !tie
            @test solve_power_flow!(data)
            @test sum(data.iterations) <= 8
        end
    end
end

# Three FACTS devices on a weak corridor. The solve with the signed gain fails: the gain of one
# device with the others fixed is negative. The network data must not depend on rounding, because
# each linear solver rounds differently.
# REF(1) ─ PQ(2) ─ ... ─ PQ(5) with FACTS devices at buses 2, 3 and 4: without them the network has
# no solution. `r(s)` scales a value by a factor in `1 ± s`. `n_split` devices share the rating at
# each FACTS bus, as one group.
function _facts_chain(r; n_split::Int = 1)
    sys = System(100.0)
    buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in 2:5
        push!(buses, _add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0))
    end
    for (i, x) in enumerate((0.3, 0.26, 0.18, 0.18))
        _add_simple_line!(sys, buses[i], buses[i + 1], 0.005, x * r(0.01), 0.0)
    end
    for (i, (p, q)) in enumerate(((0.1, 0.17), (0.24, 0.25), (0.02, 0.44), (0.32, 0.34)))
        _add_mp_load!(sys, buses[i + 1], p * r(0.01), q * r(0.01))
    end
    for (bus, setpoint, max_current) in
        ((2, 1.002, 500.0), (3, 1.025, 500.0), (4, 0.982, 50.0))
        target = setpoint * r(0.001)
        for n in 1:n_split
            _add_facts_shunt!(
                sys, bus; voltage_setpoint = target,
                max_shunt_current = max_current / n_split, name = "facts_$(bus)_$n")
        end
    end
    return sys
end

@testset "a negative gain of a FACTS device with the others fixed is not a wrong rail" begin
    sys = _facts_chain(Returns(1.0))
    data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    @test solve_power_flow!(data)
    @test isempty(
        control_residual_violations(_continuous_pf(ACPolarPowerFlow), data, 1; tol = 1e-8),
    )
    ix = PF.get_bus_lookup(data)
    @test data.bus_magnitude[ix[2], 1] ≈ 1.002 atol = 1e-6
    @test data.bus_magnitude[ix[3], 1] ≈ 1.025 atol = 1e-6
end

@testset "FACTS devices: flat and stored starts reach the normal voltages ($(nameof(F)), $(nameof(S)))" for F in
                                                                                                            (
        ACPolarPowerFlow,
        ACRectangularPowerFlow,
    ),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow),
    n_split in (1, 2)

    rng = Random.MersenneTwister(636)
    r(s) = 1 + s * (2 * rand(rng) - 1)
    pf(; kw...) =
        F{S}(; device_control = PF.ContinuousControl(), correct_bustypes = true, kw...)
    for _ in 1:10
        sys = _facts_chain(r; n_split = n_split)
        flat = PowerFlowData(pf(), sys)
        @test solve_power_flow!(flat)
        # No attempt fails, and the last bus has a second solution at about 0.2 pu.
        @test PF.get_inner_solve_count(flat, 1) == 1
        @test all(>(0.8), flat.bus_magnitude)
        # A start on the solution stays there.
        stored = PowerFlowData(pf(), sys)
        stored.bus_magnitude .= flat.bus_magnitude
        stored.bus_angles .= flat.bus_angles
        PF._start_facts_from_balance!(stored, 1)
        @test solve_power_flow!(stored)
        @test PF.get_iterations(stored)[1] <= 2
        @test isapprox(stored.bus_magnitude, flat.bus_magnitude; atol = 1e-6)
    end
end

@testset "a smoothing retry keeps the start of a FACTS group" begin
    pf = _continuous_pf(ACPolarPowerFlow)
    data = PowerFlowData(pf, _facts_chain(Returns(1.0); n_split = 2))
    @test solve_power_flow!(data)
    set = data.inner_control
    set.ξ_fix[:, 1] .= 0.7
    PF._reset_control_start!(data, 1, PF._snapshot_state(data, 1))
    @test all(==(0.7), set.ξ[:, 1])
    @test all(==(0.7), set.ξ_fix[:, 1])
end

# Bus 3 has a generator with a small reactive range, so the FACTS device there holds the voltage
# only after the generator reaches its limit.
function _facts_at_generator_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    _add_simple_line!(sys, b1, b3, 0.01, 0.8, 0.0)
    _add_mp_load!(sys, b2, 0.2, 0.4)
    _add_mp_load!(sys, b3, 0.3, 3.0)
    _add_simple_thermal_standard!(
        sys, b3, 0.1, 0.0; reactive_power_limits = (min = -0.05, max = 0.05))
    _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0, max_shunt_current = 600.0)
    _add_facts_shunt!(sys, 3; voltage_setpoint = 1.0, max_shunt_current = 600.0)
    return sys
end

@testset "a FACTS device starts at its balance when a limit frees its bus ($(nameof(F)), $(nameof(S)))" for F in
                                                                                                            (
        ACPolarPowerFlow,
        ACRectangularPowerFlow,
    ),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)

    pf = F{S}(;
        device_control = PF.ContinuousControl(), check_reactive_power_limits = true)
    data = PowerFlowData(pf, _facts_at_generator_system())
    @test solve_power_flow!(data)
    # From an output of zero, the rectangular solve ended at -169 degrees.
    at_generator = PF.get_bus_lookup(data)[3]
    @test -0.3 < data.bus_angles[at_generator, 1] < 0.0
    @test data.bus_magnitude[at_generator, 1] ≈ 1.0 atol = 1e-6
    @test only(PF.get_iterations(data)) <= 4
end

@testset "a second solve keeps the voltage of a FACTS device at its rail" begin
    data = PowerFlowData(
        _continuous_pf(ACPolarPowerFlow), _make_svc_system(; max_shunt_current = 5.0))
    @test solve_power_flow!(data)
    set = data.inner_control
    voltages = copy(data.bus_magnitude)
    @test PF._is_at_facts_rail(data, set, set.offsets.facts + 1, 1)
    @test solve_power_flow!(data)
    @test data.bus_magnitude ≈ voltages atol = 1e-8
    @test only(PF.get_iterations(data)) <= 1
end

@testset "a target without width needs no gain sign" begin
    sys = _shared_bus_system(0.6)
    _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0)
    data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    @test solve_power_flow!(data)
    set = data.inner_control
    @test abs(set.u[1, 1] - set.u0[1, 1]) > 0.1
    set.y[1, 1] = 1.0
    @test !PF._needs_gain_sign(set, 1, 1)
    set.y[1, 1] = 1.001
    @test PF._needs_gain_sign(set, 1, 1)
end

# The shunt leads, and no voltage is in both bands. Turns of the two devices end with both free
# and Newton fails.
@testset "shared bus: a device does not take the bus from a target that is met" begin
    for F in _CHECK_FORMULATIONS
        sys = _shared_bus_system(0.6)
        _add_band_shunt!(sys, 2, "b", (1.0301, 1.0301))
        _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0318)
        data = PowerFlowData(_continuous_pf(F), sys)
        @test_logs (:warn, r"no common value") match_mode = :any @test solve_power_flow!(
            data,
        )
        @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 1.0301 atol = 1e-6
        @test abs(only(data.controlled_devices.facts).current) <= 1e-10
    end
end

# REF(1) ─ PQ(2) ─ PQ(3) ─ ... with continuous devices. `facts` holds `(bus, setpoint, max
# current)` and `shunts` holds `(bus, band, susceptance)`.
function _radial_system(x, loads, facts, shunts)
    sys = System(100.0)
    buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in eachindex(x)
        push!(buses, _add_simple_bus!(sys, i + 1, ACBusTypes.PQ, 230, 1.0))
        _add_simple_line!(sys, buses[i], buses[i + 1], 0.005, x[i], 0.0)
        _add_mp_load!(sys, buses[i + 1], loads[i]...)
    end
    for (bus, setpoint, max_current) in facts
        _add_facts_shunt!(
            sys, bus; voltage_setpoint = setpoint, max_shunt_current = max_current)
    end
    for (bus, band, b) in shunts
        _add_band_shunt!(sys, bus, "s$bus", band; b_max = b)
    end
    return sys
end

@testset "a start stage that frees a voltage hold gives Newton the new row, $stage" for (
    stage, x, loads, facts) in (
    (PF.FlatStartStage.GA, (0.38, 0.19), ((0.15, 0.27), (0.12, 0.28)),
        ((2, 0.99, 24.0), (3, 1.0, 12.0))),
    (PF.FlatStartStage.FDNR, (0.39, 0.06), ((0.18, 0.38), (0.17, 0.16)),
        ((2, 1.01, 9.0), (3, 1.03, 19.0))),
)
    pf = ACPolarPowerFlow(;
        device_control = PF.ContinuousControl(), flat_start_stage = stage)
    data = PowerFlowData(pf, _radial_system(x, loads, facts, ()))
    @test solve_power_flow!(data)
    # A first step with the old row takes five iterations.
    @test only(PF.get_iterations(data)) <= 2
end

function _flat_start_system()
    return _radial_system(
        (0.38670655567881573, 0.06012659675014774),
        ((0.4179463584427958, 0.4810264263235723),
            (0.3471009268965432, -0.09410477244827736)),
        ((2, 1.049, 500.0), (3, 0.972, 500.0)),
        ((2, (1.0165011318494634, 1.0165011318494634), -0.2),
            (3, (1.0159884136937463, 1.0159884136937463), 2.0)))
end

_ga_control_pf(;
    time_steps::Int = 1, n_threads::Int = 1, stage = PF.FlatStartStage.GA,
) = ACPolarPowerFlow(;
    device_control = PF.ContinuousControl(), flat_start_stage = stage,
    check_reactive_power_limits = true, time_steps = time_steps,
    solution_parameters = SolutionParameters(;
        linear_solver = "KLU", n_threads = n_threads))

# From a flat start with all devices free, the solve fails. The stage reaches the solution of the
# start that needs no stage.
@testset "flat start: the first stage holds all devices but FACTS" begin
    sys = _flat_start_system()
    # This solve also needs the gain check with the other devices free: with every row held in
    # the check, it fails.
    reference = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    @test solve_power_flow!(reference)
    data = PowerFlowData(_ga_control_pf(), sys)
    @test solve_power_flow!(data)
    @test data.bus_magnitude ≈ reference.bus_magnitude atol = 1e-6
    @test !any(data.inner_control.facts_only)
    @test !any(data.inner_control.resume)
    # A second solve of the same data starts again from the stage and ends at the same point.
    @test solve_power_flow!(data)
    @test data.bus_magnitude ≈ reference.bus_magnitude atol = 1e-6
    for n_threads in (1, 2)
        steps = PowerFlowData(_ga_control_pf(; time_steps = 2, n_threads = n_threads), sys)
        _replicate_col1_to_all_steps!(steps, 2)
        @test solve_power_flow!(steps)
        for t in 1:2
            @test steps.bus_magnitude[:, t] ≈ reference.bus_magnitude[:, 1] atol = 1e-6
        end
        @test !any(steps.inner_control.facts_only)
    end
end

@testset "FDNR flat start with two FACTS devices gives the GA solution" begin
    sys = _radial_system(
        (0.1, 0.1, 0.1), ((0.5, 0.3), (0.6, 0.3), (0.4, 0.2)),
        ((2, 1.03, 500.0), (4, 1.02, 500.0)), ())
    reference = PowerFlowData(_ga_control_pf(), sys)
    @test solve_power_flow!(reference)
    for n_threads in (1, 2)
        pf = _ga_control_pf(;
            time_steps = 2, n_threads = n_threads, stage = PF.FlatStartStage.FDNR)
        data = PowerFlowData(pf, sys)
        _replicate_col1_to_all_steps!(data, 2)
        @test_logs (:info, r"Fast decoupled flat start") match_mode =
            :any min_level = Logging.Info @test solve_power_flow!(data)
        for t in 1:2
            @test data.bus_magnitude[:, t] ≈ reference.bus_magnitude[:, 1] atol = 1e-6
            @test data.bus_angles[:, t] ≈ reference.bus_angles[:, 1] atol = 1e-6
        end
    end
end

@testset "a rejected FDNR start keeps the start and the device settings" begin
    sys = _radial_system(
        (0.4, 0.1), ((0.4, 0.5), (0.35, -0.1)), ((2, 1.049, 500.0),),
        ((3, (1.0, 1.0), 2.0),))
    pf = _ga_control_pf(; stage = PF.FlatStartStage.FDNR)
    data = PowerFlowData(pf, sys)
    data.bus_active_power_withdrawals .*= 20
    data.bus_reactive_power_withdrawals .*= 20
    set = data.inner_control
    PF._hold_rows_at_start!(
        PF.ContinuousControl(), set, data, data.controlled_devices, 1, false)
    set.release_pending[1] = true
    x0 = PF.calculate_x0(data, 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    residual(data, x0, 1)
    before = (copy(x0), copy(set.u), copy(set.u_fix), copy(set.ξ), copy(set.ξ_fix),
        copy(data.bus_type), copy(data.bus_magnitude), copy(data.bus_angles))
    PF._fdnr_start!(x0, pf, data, residual, 1)
    @test (x0, set.u, set.u_fix, set.ξ, set.ξ_fix,
        data.bus_type, data.bus_magnitude, data.bus_angles) == before
end

@testset "flat start: without FACTS devices the first stage is a locked solve" begin
    sys = _shared_bus_system(0.6)
    _add_band_shunt!(sys, 2, "a", (0.98, 1.02))
    reference = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    @test solve_power_flow!(reference)
    data = PowerFlowData(_ga_control_pf(), sys)
    @test solve_power_flow!(data)
    @test data.bus_magnitude ≈ reference.bus_magnitude atol = 1e-6
    @test PF.get_inner_solve_count(data) > PF.get_inner_solve_count(reference)
end

@testset "a FACTS device that carries the voltages of a chain solves in one attempt" begin
    sys = _radial_system(
        (0.246597, 0.090048), ((0.0003, 0.440802), (0.558651, 0.367219)),
        ((2, 1.029, 50.0), (3, 0.979, 500.0)), ((2, (1.031326, 1.041326), 2.0),))
    data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    logger = TestLogger()
    @test with_logger(() -> solve_power_flow!(data), logger)
    @test !any(l -> occursin("starts again", string(l.message)), logger.logs)
    @test isempty(
        control_residual_violations(_continuous_pf(ACPolarPowerFlow), data, 1; tol = 1e-8),
    )
    @test data.bus_magnitude[PF.get_bus_lookup(data)[3], 1] ≈ 0.979 atol = 1e-6
    # The stage with only the FACTS devices free, which a failed solve would run, agrees.
    pf = _continuous_pf(ACPolarPowerFlow)
    staged = PowerFlowData(pf, sys)
    @test PF._solve_absolute_gain_stage!(staged, pf, 1)
    @test staged.bus_magnitude ≈ data.bus_magnitude atol = 1e-6
end

# Both solutions of the two-bus case in closed form, from the entries of the Y-bus: `|V|²` is a root
# of `u² + (2 Re(z conj(s)) - |E|²) u + |z s|²`. The shunt stays in its band at both of them.
@testset "the stage rejects the low voltage solution of a two-bus case" begin
    sys = _shared_bus_system(0.6)
    _add_band_shunt!(sys, 2, "a", (0.1, 1.1))
    for (root, normal) in ((1.0, true), (-1.0, false))
        data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
        pf = PF.get_pf(data)
        ref, ix = (PF.get_bus_lookup(data)[n] for n in 1:2)
        Y = data.power_network_matrix.data
        z = 1 / ComplexF64(Y[ix, ix])
        E = -z * Y[ix, ref]
        drop = z * conj(0.5 + 0.6im)
        half_b = abs2(E) / 2 - real(drop)
        u = half_b + root * sqrt(half_b^2 - abs2(drop))
        V = conj((u + drop) / E)
        data.bus_magnitude[ix, 1] = abs(V)
        data.bus_angles[ix, 1] = angle(V)
        # With the REF injection also at the solution, the start needs no DC angles.
        S_ref = conj(Y[ref, ref] + Y[ref, ix] * V)
        data.bus_active_power_injections[ref, 1] = real(S_ref)
        data.bus_reactive_power_injections[ref, 1] = imag(S_ref)
        logs, accepted = Test.collect_test_logs(; min_level = Logging.Warn) do
            PF._solve_facts_stage!(data, pf, 1; PF.get_solver_kwargs(pf)...)
        end
        @test accepted == normal
        @test data.bus_magnitude[ix, 1] ≈ abs(V) atol = 1e-6
        @test PF._has_normal_voltages(data, 1) == normal
        @test any(l -> occursin("low voltage solution", string(l.message)), logs) == !normal
    end
end

# Without the support of the FACTS devices, this network has no solution. So the start stage must
# hold their buses at the setpoints and give the devices the output that this needs.
@testset "a start stage lets the FACTS devices regulate, $stage, $(nameof(S))" for stage in
                                                                                   (
        PF.FlatStartStage.GA, PF.FlatStartStage.FDNR),
    S in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)

    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.01635)
    b2, b3, b4 = (_add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0) for i in 2:4)
    _add_simple_source!(sys, b1)
    _add_simple_line!(sys, b1, b2, 0.005, 0.22093, 0.0)
    _add_simple_line!(sys, b1, b3, 0.005, 0.31189, 0.0)
    _add_simple_line!(sys, b3, b4, 0.005, 0.3497, 0.0)
    _add_simple_load!(sys, b2, 19.6, 26.6)
    _add_simple_load!(sys, b3, 47.3, 33.6)
    _add_simple_load!(sys, b4, 48.2, 35.8)
    _add_facts_shunt!(sys, 2; voltage_setpoint = 0.98443, max_shunt_current = 30.0)
    _add_facts_shunt!(sys, 4; voltage_setpoint = 1.02086, max_shunt_current = 500.0)
    pf = ACPolarPowerFlow{S}(;
        device_control = PF.ContinuousControl(), flat_start_stage = stage)
    data = PowerFlowData(pf, sys)
    @test_logs min_level = Logging.Warn @test solve_power_flow!(data)
    # The first solve of the two-stage attempt and the solve with all devices free.
    @test PF.get_inner_solve_count(data, 1) == 2
    ix = PF.get_bus_lookup(data)
    @test data.bus_magnitude[ix[3], 1] ≈ 0.9209 atol = 1e-3
    @test rad2deg(data.bus_angles[ix[4], 1]) ≈ -28.99 atol = 0.01
end

# The generator at bus 2 reaches its limit, so the FACTS device gets authority over bus 4, and bus 2
# returns to PV. The device then keeps its output. At zero, the generator would pass its limit again.
@testset "a remote FACTS device keeps its output when it loses authority" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    b3, b4 = (_add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0) for i in 3:4)
    _add_simple_source!(sys, b1)
    _add_simple_thermal_standard!(
        sys, b2, 0.3, 0.0; reactive_power_limits = (min = -0.2, max = 0.2))
    _add_simple_line!(sys, b1, b2, 0.005, 0.1, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.05, 0.0)
    _add_simple_line!(sys, b2, b4, 0.005, 0.05, 0.0)
    _add_simple_load!(sys, b2, 50.0, 40.0)
    _add_simple_load!(sys, b4, 50.0, 20.0)
    facts = _add_facts_shunt!(sys, 3; voltage_setpoint = 1.0, max_shunt_current = 500.0)
    PSY.set_remote_regulated_bus!(facts, b4)
    pf = _continuous_pf(ACPolarPowerFlow; check_reactive_power_limits = true)
    data = PowerFlowData(pf, sys)
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    @test isempty(PF._q_limit_violations(data, 1))
    ix = PF.get_bus_lookup(data)[2]
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test data.bus_magnitude[ix, 1] ≈ 1.0 atol = 1e-8
end

# The GA stage and the residual must describe the same network: the loads that a low voltage reduces
# and the output of the held devices, at each voltage.
@testset "the GA stage has the bus powers of the residual, $(nameof(typeof(model)))" for model in
                                                                                         (
    PF.StrictConstantPower(), PF.EllipticalLoadModel(), PF.ConstantImpedanceLoadModel(),
)
    sys = _shared_bus_system(0.6)
    b2 = get_bus(sys, 2)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.2, 0.0)
    _add_simple_zip_load!(sys, b3;
        constant_power_active_power = 3.0, constant_power_reactive_power = 1.0,
        constant_current_active_power = 2.0, constant_current_reactive_power = 1.5,
        constant_impedance_active_power = 1.0, constant_impedance_reactive_power = 0.5)
    _add_band_shunt!(sys, 2, "a", (0.98, 1.02))
    _add_facts_shunt!(sys, 3; voltage_setpoint = 1.0, max_shunt_current = 50.0)
    data = PowerFlowData(
        _continuous_pf(ACPolarPowerFlow;
            solution_parameters = SolutionParameters(; low_voltage_load_model = model),
        ), sys)
    set = data.inner_control
    set.release_pending[1] = true
    set.u[:, 1] .= set.u0[:, 1] .+ (0.2, 0.3)
    set.u_fix[:, 1] .= set.u[:, 1]
    part = PF.GAPartition(data, 1, Dict{Int, Float64}())
    np = PF.GANodalPower(data, part, PF.GAConverterTerms(3), 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    Y = data.power_network_matrix.data
    for vm in (1.0, 0.65, 0.4, 0.2)
        x = PF.calculate_x0(data, 1)
        x[2 .* part.q_ix .- 1] .= vm
        residual(data, x, 1)
        V = data.bus_magnitude[:, 1] .* cis.(data.bus_angles[:, 1])
        S_network = V .* conj.(Y * V)
        for (j, ix) in enumerate(part.l_ix)
            S = complex(residual.Rv[2 * ix - 1], residual.Rv[2 * ix]) - S_network[ix]
            @test PF._ga_s(np, j, vm) ≈ S atol = 1e-10
        end
    end
end

# The devices of 7 and 37 MVA cannot hold their setpoints. The solution has them at their limits.
@testset "the stage continues with a FACTS device at its limit, $stage" for stage in (
    PF.FlatStartStage.GA, PF.FlatStartStage.FDNR,
)
    sys = _radial_system(
        (0.36226308795587636, 0.18714617628662833),
        (
            (0.8373671929949342, 0.6807537748723654),
            (1.1134284932096847, 0.2732452693641036),
        ),
        ((3, 1.0369, 7.008), (2, 1.0384, 37.28)), ())
    pf = _continuous_pf(ACPolarPowerFlow; flat_start_stage = stage,
        solution_parameters = SolutionParameters(;
            low_voltage_load_model = PF.ConstantImpedanceLoadModel()))
    data = PowerFlowData(pf, sys)
    set = data.inner_control
    PF._hold_rows_at_start!(
        PF.ContinuousControl(), set, data, data.controlled_devices, 1, false)
    set.release_pending[1] = true
    x = PF.calculate_x0(data, 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    residual(data, x, 1)
    hold = copy(set.hold)
    PF._start_stage!(x, pf, data, residual, 1)
    @test sort(set.u_fix[:, 1]) ≈ [0.07008, 0.3728] atol = 1e-6
    @test set.hold == hold
end

# The same network with the device at bus 4 split in two, and with a small shunt at its side. The
# devices of a bus share one coordinator, and together they hold the bus in the stage.
@testset "a start stage lets the devices of one bus regulate, $label, $stage" for (
        label,
        add!,
    ) in (
        (
            "two FACTS",
            sys -> _add_facts_shunt!(
                sys, 4; voltage_setpoint = 1.02086, max_shunt_current = 250.0,
                name = "second"),
        ),
        (
            "FACTS and shunt",
            sys -> _add_band_shunt!(
                sys, 4, "small", (1.02086, 1.02086); b_max = 0.01),
        )),
    stage in (PF.FlatStartStage.GA, PF.FlatStartStage.FDNR)

    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.01635)
    b2, b3, b4 = (_add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0) for i in 2:4)
    _add_simple_source!(sys, b1)
    _add_simple_line!(sys, b1, b2, 0.005, 0.22093, 0.0)
    _add_simple_line!(sys, b1, b3, 0.005, 0.31189, 0.0)
    _add_simple_line!(sys, b3, b4, 0.005, 0.3497, 0.0)
    _add_simple_load!(sys, b2, 19.6, 26.6)
    _add_simple_load!(sys, b3, 47.3, 33.6)
    _add_simple_load!(sys, b4, 48.2, 35.8)
    _add_facts_shunt!(sys, 2; voltage_setpoint = 0.98443, max_shunt_current = 30.0)
    _add_facts_shunt!(sys, 4; voltage_setpoint = 1.02086, max_shunt_current = 250.0)
    add!(sys)
    data =
        PowerFlowData(_continuous_pf(ACPolarPowerFlow; flat_start_stage = stage), sys)
    @test length(data.inner_control.groups) == 1
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    @test PF.get_inner_solve_count(data, 1) == 2
    @test data.bus_magnitude[PF.get_bus_lookup(data)[3], 1] ≈ 0.9209 atol = 1e-3
end

# sin(δ) = 0.9 at V = 1. The FACTS device holds the only PQ bus.
@testset "GA solves a network without a free voltage" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1)
    _add_simple_line!(sys, b1, b2, 0.0, 0.5, 0.0)
    _add_simple_load!(sys, b2, 180.0, 0.0)
    _add_facts_shunt!(sys, 2; max_shunt_current = 400.0)
    data = PowerFlowData(_ga_control_pf(), sys)
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    ix = PF.get_bus_lookup(data)[2]
    @test data.bus_magnitude[ix, 1] ≈ 1.0 atol = 1e-6
    @test data.bus_angles[ix, 1] ≈ -asin(0.9) atol = 1e-4
end

# The first solve of each stage ends with a negative magnitude. That attempt fails, and the next
# solve does not start from it.
@testset "a stage that ends below the voltage floor goes to the next attempt" begin
    sys = _shared_bus_system(0.6)
    _add_band_shunt!(sys, 2, "a", (0.98, 1.02))
    data = PowerFlowData(_ga_control_pf(), sys)
    signature = Tuple{typeof(PF.get_pf(data)), typeof(data), Int}
    abstract_signature = Tuple{PF.AbstractACPowerFlow, PF.ACPowerFlowData, Int}
    @eval PF function _inner_solve!(
        pf::$(typeof(PF.get_pf(data))), data::$(typeof(data)), ts::Int; kwargs...,
    )
        ok = invoke(_inner_solve!, $abstract_signature, pf, data, ts; kwargs...)
        if data.inner_control.facts_only[ts]
            data.bus_magnitude[2, ts] = -0.02
        end
        return ok
    end
    try
        @test with_logger(() -> Base.invokelatest(solve_power_flow!, data), NullLogger())
    finally
        # A method with keywords has a second method for calls that pass them.
        for (f, types) in (
            (PF._inner_solve!, signature),
            (Core.kwcall,
                Tuple{NamedTuple, typeof(PF._inner_solve!), signature.parameters...}),
        )
            Base.delete_method(Base.invokelatest(which, f, types))
        end
    end
    @test minimum(data.bus_magnitude) > 0.9
end

# The start is the solution in its mirrored form, `-|V|` at `θ + π`, and the rows are held.
@testset "held rows that end at a negative magnitude are not released" begin
    data, _, _ = _solve_shared_bus(ACPolarPowerFlow, 0.6, (("a", (0.98, 1.02), 1.0),))
    pf = PF.get_pf(data)
    set = data.inner_control
    x0 = PF.calculate_x0(data, 1)
    x0[3] = -x0[3]
    x0[4] += π
    # The rows are held at their solved settings, so this start needs no step.
    set.u_fix[:, 1] .= set.u[:, 1]
    set.release_pending[1] = true
    @test with_logger(NullLogger()) do
        PF._newton_with_release!(pf, data, 1; PF.get_solver_kwargs(pf)..., x0 = x0)
    end
    @test data.bus_magnitude[2, 1] < 0.0
    @test set.release_pending[1]
end

# The shunt is at the PV bus of a generator that is over its reactive power limit.
@testset "the FACTS stage keeps a shunt at its own PV bus at its data setting" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    set_reactive_power_limits!(gen, (min = -0.5 * u"SU", max = 0.5 * u"SU"))
    _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
    _add_mp_load!(sys, b2, 0.2, 1.2)
    _add_band_shunt!(sys, 2, "s", (0.98, 1.02); b_max = 2.0)
    data = PowerFlowData(
        _continuous_pf(ACPolarPowerFlow; check_reactive_power_limits = true), sys)
    pf = PF.get_pf(data)
    set = data.inner_control
    set.facts_only[1] = true
    @test PF._ac_power_flow(data, pf, 1; PF.get_solver_kwargs(pf)...)
    @test iszero(set.u[1, 1])
    set.facts_only[1] = false
    @test PF._solve_facts_stage!(data, pf, 1; PF.get_solver_kwargs(pf)...)
    @test set.u[1, 1] > 0.1
end

@testset "a waiting shunt does not take the bus while the FACTS stage holds it" begin
    sys = _shared_bus_system(0.6)
    _add_band_shunt!(sys, 2, "b", (0.97, 1.03))
    _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0)
    data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    set = data.inner_control
    units = only(set.shared_buses)
    PF._reset_waiting!(set, 1)
    data.bus_magnitude[2, 1] = 0.9
    freed = zeros(Bool, length(set.rows))
    @test PF._takes_bus(set, data, units, 2, freed, 1)
    set.facts_only[1] = true
    @test !PF._takes_bus(set, data, units, 2, freed, 1)
end

# Two shunts of one band make a group. Its gain is `∂y/∂ξ` of the coordinator.
@testset "gain sign check of a group of devices" begin
    for F in _CHECK_FORMULATIONS
        band = (0.97, 0.98)
        data, _, _ = _solve_shared_bus(F, 0.7, (("a", band, 0.5), ("b", band, 0.5)))
        pf = PF.get_pf(data)
        set = data.inner_control
        members = only(set.groups).members
        k = first(members)
        @test abs(set.ξ[1, 1] - 0.5) > 0.05
        gains = zeros(1)
        @test PF._solution_gains!(gains, pf, data, [k], 1)
        @test !any(set.group_pinned)
        @test isempty(PF._rows_with_wrong_gain_sign(pf, data, 1))
        # Finite difference: the coordinator fixed at two values.
        ξ, h = set.ξ[1, 1], 1e-4
        set.group_pinned[1, 1] = true
        y = map((ξ - h, ξ + h)) do value
            set.ξ_fix[1, 1] = value
            @test PF._newton_power_flow(pf, data, 1; PF.get_solver_kwargs(pf)...)
            return data.bus_magnitude[set.rows[k].regulated_ix, 1]
        end
        set.group_pinned[1, 1] = false
        @test gains[1] ≈ (y[2] - y[1]) / (2h) rtol = 1e-3
        set.κ[members, 1] .*= -1
        @test k in PF._rows_with_wrong_gain_sign(pf, data, 1)
    end
end

# Active power balance of the published injections against the network flows of the voltages.
function _active_power_imbalance(data::PF.ACPowerFlowData)
    V = data.bus_magnitude[:, 1] .* cis.(data.bus_angles[:, 1])
    P = real.(V .* conj.(data.power_network_matrix.data * V))
    injected = [
        data.bus_active_power_injections[i, 1] -
        PF.get_bus_active_power_total_withdrawals(data, i, 1) +
        PF.get_bus_total_hvdc_power(data, i, 1) for i in eachindex(P)
    ]
    return maximum(abs, injected .- P)
end

@testset "the solution checks keep the slack shares, REF factor $ref_factor" for ref_factor in
                                                                                 (1.0, 0.0)
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_band_shunt!(sys, 9, "a", (1.05, 1.06))
    generators = sort!(
        collect(get_components(ThermalStandard, sys));
        by = g -> get_number(get_bus(g)),
    )
    factors = [ref_factor, 2.0, 3.0, 4.0, 5.0]
    pf = _continuous_pf(
        ACPolarPowerFlow;
        generator_slack_participation_factors = Dict(
            (ThermalStandard, get_name(g)) => f for (g, f) in zip(generators, factors)
        ),
    )
    data = PowerFlowData(pf, sys)
    ix = [PF.get_bus_lookup(data)[get_number(get_bus(g))] for g in generators]
    setpoints = data.bus_active_power_injections[ix, 1]
    # The second solve starts at the published injections.
    for _ in 1:2
        @test solve_power_flow!(data)
        @test !iszero(only(data.controlled_devices.shunts).current)
        slack = data.bus_active_power_injections[ix, 1] .- setpoints
        @test sum(slack) > 1.0
        @test slack ≈ sum(slack) .* factors ./ sum(factors) atol = 1e-8
        @test _active_power_imbalance(data) < 1e-8
    end
end

@testset "the solution checks keep the power of a DC line at the REF bus" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_band_shunt!(sys, 9, "a", (1.05, 1.06))
    add_component!(
        sys,
        TwoTerminalGenericHVDCLine(;
            name = "dc",
            available = true,
            active_power_setpoint = 0.1,
            arc = _get_or_make_arc(sys, get_bus(sys, 1), get_bus(sys, 9)),
            rating = 1.0,
            reactive_power_limits_from = (min = 0.0, max = 0.0),
            reactive_power_limits_to = (min = 0.0, max = 0.0),
            input_basis = u"CU",
        ),
    )
    data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
    @test solve_power_flow!(data)
    @test !iszero(only(data.controlled_devices.shunts).current)
    @test _active_power_imbalance(data) < 1e-8
end

# A six-bus chain with three FACTS devices that the network needs and two shunts with a band
# between them. `facts` is (bus, setpoint, rating in MVA), `bands` is (bus, band).
function _facts_and_shunt_chain(x, loads, facts, bands)
    sys = System(100.0)
    buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in 2:6
        push!(buses, _add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0))
        _add_simple_line!(sys, buses[i - 1], buses[i], 0.005, x[i - 1], 0.0)
        _add_mp_load!(sys, buses[i], loads[i - 1]...)
    end
    for (bus, vset, mva) in facts
        _add_facts_shunt!(sys, bus; voltage_setpoint = vset, max_shunt_current = mva)
    end
    for (bus, band) in bands
        _add_band_shunt!(sys, bus, "s$bus", band)
    end
    return sys
end

# Without the voltage holds, the first system accepts its shunts at their data setting. The second
# one takes 227 iterations after a load of its own solution.
const _HELD_GAIN_SYSTEMS = (
    (
        [0.1292, 0.2558, 0.1856, 0.2752, 0.1944],
        [(0.0039, 0.3532), (0.293, 0.2017), (0.2418, 0.2881), (0.2172, 0.2253),
            (0.2339, 0.1985)],
        [(2, 1.0099, 60.0), (3, 0.984, 500.0), (6, 1.0033, 500.0)],
        [(4, (0.9575, 0.9875)), (5, (0.994, 1.0254))],
    ),
    (
        [0.1641, 0.2177, 0.283, 0.2506, 0.3422],
        [(0.1348, 0.1111), (0.0605, 0.1818), (0.1962, 0.4327), (0.2947, 0.1498),
            (0.1681, 0.1167)],
        [(3, 1.0181, 500.0), (4, 0.9822, 500.0), (6, 1.0082, 500.0)],
        [(2, (0.9569, 0.9698)), (5, (0.9815, 1.0064))],
    ),
)

@testset "FACTS devices hold their buses at each gain calculation ($(nameof(F)))" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow)
    pf = _continuous_pf(F)
    for parts in _HELD_GAIN_SYSTEMS
        sys = _facts_and_shunt_chain(parts...)
        data = PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        set = data.inner_control
        for k in 1:(set.offsets.facts)
            band = set.rows[k]
            # A shunt at zero can leave its bus above the band.
            @test set.y[k, 1] >= band.y_lo - 1e-6
            @test set.y[k, 1] <= band.y_hi + 1e-6 || iszero(set.u[k, 1])
            @test set.κ[k, 1] > 0.0
        end
        loaded = PowerFlowData(pf, sys)
        load_outputs!(loaded, write_outputs(mktempdir(), data, sys), sys)
        @test solve_power_flow!(loaded)
        @test only(PF.get_iterations(loaded)) <= 2
        @test PF.get_inner_solve_count(loaded, 1) == 1
    end
end

@testset "one FACTS unit holds a bus; the others take its gain" begin
    sys = _facts_chain(Returns(1.0))
    b3 = PSY.get_bus(sys, 3)
    b9 = _add_simple_bus!(sys, 9, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b3, b9, 0.0, 0.0, 0.0)
    for f in collect(get_components(FACTSControlDevice, sys))
        PSY.get_number(PSY.get_bus(f)) == 3 && remove_component!(sys, f)
    end
    _add_facts_shunt!(
        sys, 3; voltage_setpoint = 1.025, max_shunt_current = 20.0, name = "a_small")
    _add_facts_shunt!(
        sys, 9; voltage_setpoint = 1.02, max_shunt_current = 500.0, name = "b_big")
    pf = _continuous_pf(ACPolarPowerFlow)
    data = PowerFlowData(pf, sys)
    data.bus_active_power_withdrawals .*= 0.6
    data.bus_reactive_power_withdrawals .*= 0.6
    @test solve_power_flow!(data)
    set = data.inner_control
    names = [d.name for d in data.controlled_devices.facts]
    small = set.offsets.facts + findfirst(==("a_small"), names)
    big = set.offsets.facts + findfirst(==("b_big"), names)
    @test PF._is_at_facts_rail(data, set, small, 1)
    # Both units free and without a gain.
    set.hold[[small, big], 1] .= PF.ROW_FREE
    set.pinned[[small, big], 1] .= false
    set.has_gain[:, 1] .= false
    set.release_pending[1] = true
    PF._hold_facts_voltages!(set, data, 1, true)
    @test !set.holds_voltage[small, 1]
    @test set.holds_voltage[big, 1]
    residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
    @test PF._compute_control_kappa!(
        residual, data, PF._local_state_factor!(J.Jv, data, 1), true, 1)
    @test set.hold[small, 1] == PF.ROW_FREE
    @test set.κ[small, 1] == set.κ[big, 1] > 0.0
end

@testset "a remote FACTS device holds its regulated bus; none holds a generator bus" begin
    data = PowerFlowData(
        _continuous_pf(ACPolarPowerFlow),
        _make_remote_statcom_system(;
            max_shunt_current = 500.0))
    @test solve_power_flow!(data)
    set = data.inner_control
    k = set.offsets.facts + 1
    set.release_pending[1] = true
    PF._hold_facts_voltages!(set, data, 1, false)
    @test !set.holds_voltage[k, 1]
    PF._hold_facts_voltages!(set, data, 1, false, true)
    @test set.holds_voltage[k, 1]
    @test set.v_hold[k, 1] == data.bus_magnitude[set.rows[k].regulated_ix, 1]
    data.bus_type[set.rows[k].regulated_ix, 1] = ACBusTypes.PV
    PF._hold_facts_voltages!(set, data, 1, false, true)
    @test !set.holds_voltage[k, 1]
end

# Generator bus 2 and FACTS bus 3 merge. The FACTS row regulates to the generator setpoint after the
# generator reaches its reactive limit.
function _merged_setpoint_system(vg::Float64)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, vg)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.0, 0.0)
    _add_mp_load!(sys, b2, 0.3, 0.8)
    _add_simple_thermal_standard!(
        sys, b2, 0.1, 0.0; reactive_power_limits = (min = -0.05, max = 0.05))
    _add_facts_shunt!(sys, 3; voltage_setpoint = 1.0, max_shunt_current = 300.0)
    return sys
end

@testset "a FACTS start reads the band that the row regulates to ($(nameof(F)))" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow)
    data = PowerFlowData(
        _continuous_pf(F; check_reactive_power_limits = true),
        _merged_setpoint_system(1.05))
    @test solve_power_flow!(data)
    @test only(PF.get_iterations(data)) <= 3
    @test only(data.inner_control.v_hold) == 1.05
end

@testset "a FACTS bus behind a series capacitor is not set by its neighbors" begin
    for (r, x, expected) in ((0.005, -0.05, false), (0.05, 1e-6, true))
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_line!(sys, b1, b2, r, x, 0.0)
        _add_mp_load!(sys, b2, 0.3, 0.5)
        _add_facts_shunt!(sys, 2; voltage_setpoint = 1.02, max_shunt_current = 500.0)
        data = PowerFlowData(_continuous_pf(ACPolarPowerFlow), sys)
        ix = only(data.controlled_devices.facts).bus_ix
        @test PF._neighbors_set_voltage(data, ix, 1) == expected
    end
end

# Two FACTS devices on a merged bus with two setpoints: the second unit waits for the first.
@testset "a waiting FACTS device without a loaded setting starts at its data setting" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.4, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.0, 0.0)
    _add_mp_load!(sys, b2, 0.3, 0.8)
    _add_facts_shunt!(sys, 2; voltage_setpoint = 1.0, max_shunt_current = 300.0)
    _add_facts_shunt!(sys, 3; voltage_setpoint = 1.02, max_shunt_current = 300.0)
    pf = _continuous_pf(ACPolarPowerFlow)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    data = PowerFlowData(pf, sys)
    load_outputs!(data, write_outputs(mktempdir(), source, sys), sys)
    set = data.inner_control
    waiting = findfirst(view(source.inner_control.waiting, :, 1))
    set.loaded_u[waiting, 1] = NaN
    @test solve_power_flow!(data)
    @test set.u[:, 1] ≈ source.inner_control.u[:, 1] atol = 1e-6
end

# Two PV buses that a load left at their reactive limits, each with a shunt that has one step of
# 0.1. The loaded settings are off the grid.
@testset "a solve from loaded settings pins the band of a bus at its reactive limit" begin
    sys = System(100.0)
    buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in 2:3
        push!(buses, _add_simple_bus!(sys, i, ACBusTypes.PV, 230, 1.0))
    end
    _add_simple_line!(sys, buses[1], buses[2], 0.01, 0.2, 0.0)
    _add_simple_line!(sys, buses[2], buses[3], 0.01, 0.1, 0.0)
    for (i, q) in ((2, 0.33), (3, 0.41))
        _add_mp_load!(sys, buses[i], 0.2, q)
        _add_simple_thermal_standard!(
            sys, buses[i], 0.1, 0.0; reactive_power_limits = (min = -0.02, max = 0.02))
        add_component!(sys,
            SwitchedAdmittance(;
                name = "s$i", available = true, bus = buses[i], number_engaged = [0],
                number_of_steps = [8], Y_increase = [0.1im],
                voltage_limits = (min = 0.9, max = 1.1),
                control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE))
    end
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PowerFlowData(pf, sys)
    data.inner_control.loaded_u[:, 1] .= [0.44, 0.24]
    data.q_limit_start[2:3, 1] .= 0.999
    data.bus_reactive_power_injections[2:3, 1] .= 0.02
    @test solve_power_flow!(data)
    @test data.inner_control.u[:, 1] ≈ [0.5, 0.2]
end

@testset "a step without a solution reports the holds of its first attempt" begin
    pf = ACPolarPowerFlow(;
        device_control = PF.DiscreteControl(), check_reactive_power_limits = true)
    data = PowerFlowData(pf, _make_shunt_snap_system())
    data.bus_reactive_power_withdrawals[2, 1] = 3.2
    first_attempt = PowerFlowData(pf, _make_shunt_snap_system())
    first_attempt.bus_reactive_power_withdrawals[2, 1] = 3.2
    with_logger(NullLogger()) do
        @test !PF._ac_power_flow(first_attempt, pf, 1; stop_at_fold = true)
        @test !solve_power_flow!(data)
    end
    set = data.inner_control
    @test set.hold[:, 1] == first_attempt.inner_control.hold[:, 1]
    @test data.q_limit_rounds[1] == first_attempt.q_limit_rounds[1]
    @test [d.current for d in data.controlled_devices.shunts] == set.u[:, 1]
end

function _tier_pf(; kwargs...)
    return PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl(), kwargs...)
end

_tier_on_grid(d::PF.ControlledSwitchedShunt) =
    d.continuous || any(abs(d.current - lv) < 1e-9 for lv in PF._grid(d))
_tier_on_grid(d::PF.ControlledBranch) = any(abs(d.current - lv) < 1e-9 for lv in d.levels)

function _tier_ieee14_data(pf)
    sys = _make_ieee14_scaled_load_system(1.4)
    for bus in (9, 10, 13, 14)
        _add_switched_shunt!(sys, bus; deadband = 0.0)
    end
    return PF.PowerFlowData(pf, sys)
end

_klu_pf() = _tier_pf(; solution_parameters = PF.SolutionParameters(; linear_solver = "KLU"))

function _add_step_shunt!(sys, bus_number::Int, name::String, band, b_step, n_steps::Int)
    add_component!(
        sys,
        SwitchedAdmittance(;
            name = name,
            available = true,
            bus = get_bus(sys, bus_number),
            number_engaged = [0],
            number_of_steps = [n_steps],
            Y_increase = [b_step * im],
            voltage_limits = (min = band[1], max = band[2]),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ),
    )
    return
end

# REF(1) feeds `n_pq` PQ buses in a star. A phase shifter joins each of the first `n_shifters`
# pairs of consecutive PQ buses.
function _phase_shifter_star(n_pq::Int, n_shifters::Int)
    sys = System(100.0)
    buses = [_add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    for i in 2:(n_pq + 1)
        push!(buses, _add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0))
        _add_mp_load!(sys, buses[i], 0.1, 0.03)
        _add_simple_line!(sys, buses[1], buses[i], 0.01, 0.1, 0.0)
    end
    for j in 1:n_shifters
        add_component!(
            sys,
            TwoWindingTransformer(;
                name = "ps$j",
                circuit = TransformerCircuit(;
                    available = true,
                    arc = Arc(; from = buses[j + 1], to = buses[j + 2]),
                    r = 0.01,
                    x = 0.1,
                    rating = 1.0,
                    base_power = 100.0,
                    control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
                    phase_angle_limits = (min = -pi / 6, max = pi / 6),
                    controlled_active_power_flow_limits = (min = 0.02, max = 0.03),
                    input_basis = u"CU",
                ),
                input_basis = u"CU",
            ),
        )
    end
    return sys
end

# The lean plan exists only after the first converged solve; the second solve uses it.
function _solved_lean_data()
    data = _tier_ieee14_data(_klu_pf())
    @test with_logger(NullLogger()) do
        solve_power_flow!(data)
    end
    data.bus_active_power_withdrawals .*= 1.01
    @test with_logger(NullLogger()) do
        solve_power_flow!(data)
    end
    return data
end

# First levels one grid step from the solved settings, and a continuous value `p` between the two,
# nearer to the solved setting. So each row has another bracket level that a trial can move to.
function _neighbour_trial(data, rows)
    set = data.inner_control
    p = Float64[]
    first_levels = Float64[]
    for k in rows
        grid = PF._grid(PF._row_device(data.controlled_devices, set.offsets, k))
        g = argmin(abs.(grid .- set.u[k, 1]))
        other = grid[min(g + 1, length(grid))]
        if g == length(grid)
            other = grid[g - 1]
        end
        push!(p, set.u[k, 1] + 0.4 * (other - set.u[k, 1]))
        push!(first_levels, other)
    end
    return p, first_levels
end

# Pin every row of `G` at its solved value, as tier Step 1 does.
function _pinned_tier_state(data)
    set = data.inner_control
    rows = PF._discrete_rows(set, data, 1)
    for k in rows
        PF._pin_row!(set, k, set.u[k, 1], 1)
    end
    return set, rows
end

# Dense `G` from the half solves of the tier. Return `false` when the factor is singular.
function _gain_matrix!(G, residual, Jv, data, set, rows, ts)
    gains = try
        PF._discrete_sensitivities(residual, Jv, data, set, rows, ts)
    catch e
        e isa LinearAlgebra.SingularException || rethrow()
        return false
    end
    h = gains.h
    for js in PNM.half_solve_blocks(length(rows))
        r = PNM.right_solve!(h, gains.B, js)
        for is in PNM.half_solve_blocks(length(rows))
            l = PNM.left_solve!(h, gains.C, is)
            for j in js, i in is
                G[i, j] = dot(l, i, r, j)
            end
        end
    end
    for i in eachindex(rows)
        G[i, i] += gains.d[i]
    end
    return true
end

@testset "discrete tier" begin
    # Six shifters give more right-hand-side entries than the system has rows.
    @testset "dense reach: more seed entries than rows" begin
        data = PF.PowerFlowData(_tier_pf(), _phase_shifter_star(7, 6))
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        @test all(_tier_on_grid, data.controlled_devices.phase_shifters)
    end

    @testset "a discrete device that waits on a shared bus section moves" begin
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
        _add_simple_line!(sys, b2, b3, 0.0, 0.001, 0.0)
        _add_mp_load!(sys, b2, 0.3, 0.25)
        _add_step_shunt!(sys, 2, "coarse", (0.985, 0.995), 0.4, 1)
        _add_step_shunt!(sys, 3, "fine", (0.98, 1.0), -0.02, 20)
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test length(data.inner_control.shared_buses) == 1
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        u = Dict(d.name => d.current for d in data.controlled_devices.shunts)
        @test u["fine"] ≈ -0.14 atol = 1e-9
        v3 = data.bus_magnitude[PF.get_bus_lookup(data)[3], 1]
        @test v3 ≈ 0.9967 atol = 1e-4
    end

    # The tap regulates its own supply side and feeds an unloaded bus, so its gain is rounding
    # noise. It waits for the shunt of that bus, and the tier releases it.
    @testset "a released tap without authority stays at its data setting" begin
        sys = System(100.0)
        b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
        b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
        b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_line!(sys, b1, b2, 0.01, 0.082, 0.0)
        _add_mp_load!(sys, b2, 0.5, 0.31)
        add_component!(
            sys,
            TwoWindingTransformer(;
                name = "tap",
                circuit = TransformerCircuit(;
                    available = true,
                    arc = Arc(; from = b2, to = b3),
                    r = 0.0,
                    x = 0.00249,
                    tap = 1.0,
                    rating = 1.0,
                    base_power = 100.0,
                    tap_ratio_limits = (min = 0.9, max = 1.1),
                    number_of_tap_positions = 33,
                    regulated_bus = b2,
                    controlled_voltage_limits = (min = 1.043, max = 1.063),
                    control_objective = PSY.TransformerControlObjective.VOLTAGE,
                    input_basis = u"CU",
                ),
                input_basis = u"CU",
            ),
        )
        _add_step_shunt!(sys, 2, "cap", (0.9827, 0.9867), 0.05, 20)
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test length(data.inner_control.shared_buses) == 1
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        @test only(data.controlled_devices.voltage_taps).current == 1.0
        lookup = PF.get_bus_lookup(data)
        @test data.bus_magnitude[lookup[3], 1] ≈ data.bus_magnitude[lookup[2], 1] atol =
            1e-6
    end

    @testset "LM: Q-limited shunt on grid, generator inside its limits" begin
        pf = PF.ACPolarPowerFlow{PF.LevenbergMarquardtACPowerFlow}(;
            device_control = PF.DiscreteControl(),
            check_reactive_power_limits = true,
        )
        data = PF.PowerFlowData(pf, _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        gen_ix = PF.get_bus_lookup(data)[2]
        q_min, q_max = data.bus_reactive_power_bounds[gen_ix, 1]
        @test q_min - 1e-6 <= data.bus_reactive_power_injections[gen_ix, 1] <= q_max + 1e-6
        @test _tier_on_grid(only(data.controlled_devices.shunts))
    end

    # The generator at bus 2 reaches its limit, so the shunt gets a first level. That level lets the
    # generator hold bus 2 again, and more shunt steps cannot change the voltage there.
    @testset "a shunt stays when its regulated bus returns to PV" begin
        function solve_case(band; x0 = nothing)
            sys = System(100.0)
            b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
            b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
            b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
            _add_simple_source!(sys, b1)
            _add_simple_thermal_standard!(
                sys, b2, 0.0, 0.0; reactive_power_limits = (min = -1.0, max = 0.5))
            _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
            _add_simple_line!(sys, b2, b3, 0.01, 0.05, 0.0)
            _add_mp_load!(sys, b2, 0.3, 0.7)
            sa = _add_switched_shunt!(sys, 3; mvar_per_step = 2.0)
            PSY.set_voltage_limits!(sa, band)
            PSY.set_remote_regulated_bus!(sa, b2)
            pf = _tier_pf(; check_reactive_power_limits = true)
            data = PF.PowerFlowData(pf, sys)
            if x0 === :data
                x0 = PF.initialize_power_flow_variables(pf, data, 1)[3]
                data = PF.PowerFlowData(pf, sys)
            end
            logger = Test.TestLogger(; min_level = Logging.Warn)
            @test with_logger(logger) do
                if isnothing(x0)
                    solve_power_flow!(data)
                else
                    solve_power_flow!(data; x0 = x0)
                end
            end
            warned = any(l -> occursin("cannot reach band", string(l.message)), logger.logs)
            return data, only(data.controlled_devices.shunts).current, warned
        end
        for band in ((min = 1.01, max = 1.03), (min = 0.95, max = 0.98))
            data, u, warned = solve_case(band)
            i = PF.get_bus_lookup(data)[2]
            @test data.bus_type[i, 1] == ACBusTypes.PV
            @test data.bus_magnitude[i, 1] ≈ 1.0 atol = 1e-8
            @test u ≈ 0.24 atol = 0.021
            @test !warned
            with_x0, u_x0, _ = solve_case(band; x0 = :data)
            @test u_x0 ≈ u atol = 1e-9
            @test with_x0.bus_magnitude ≈ data.bus_magnitude atol = 1e-6
        end
    end

    @testset "Q-limited shunt: on grid, in band, generator inside its limits" begin
        data = PF.PowerFlowData(
            _tier_pf(; check_reactive_power_limits = true),
            _q_limited_shunt_system(),
        )
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        gen_ix = PF.get_bus_lookup(data)[2]
        q_min, q_max = data.bus_reactive_power_bounds[gen_ix, 1]
        @test q_min - 1e-6 <= data.bus_reactive_power_injections[gen_ix, 1] <= q_max + 1e-6
        v3 = data.bus_magnitude[PF.get_bus_lookup(data)[3], 1]
        @test 0.98 <= v3 <= 1.02
        @test only(data.controlled_devices.shunts).current ≈ 1.6 atol = 1e-9
    end

    @testset "pinned rows are cleared at the start of each solve" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        @test all(set.pinned[:, 1])
        PF._clear_pins!(data, 1)
        @test !any(set.pinned[:, 1])
        @test !any(set.group_pinned[:, 1])
    end

    @testset "pinned rows are skipped by the kappa and KKT row lists" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        @test isempty(PF._kappa_rows(set, 1))
        @test isempty(PF._kkt_rows(data, 1))
        set.pinned[1, 1] = false
        @test PF._kappa_rows(set, 1) == [1]
    end

    @testset "PSS/E 14 taps: devices on grid, in band or named in the warning" begin
        sys = _psse14_controlled_tap_system()
        data = PF.PowerFlowData(_tier_pf(), sys)
        tl = Test.TestLogger(; min_level = Logging.Warn)
        @test Logging.with_logger(tl) do
            solve_power_flow!(data)
        end
        warned = join((string(r.message) for r in tl.logs), "\n")
        set = data.inner_control
        cd = data.controlled_devices
        @test length(cd.voltage_taps) == 1
        @test !isempty(PF._discrete_rows(set, data, 1))
        for k in PF._discrete_rows(set, data, 1)
            d = PF._row_device(cd, set.offsets, k)
            @test _tier_on_grid(d)
            y = PF._row_y(data, set, k, d.current, 1)
            row = set.rows[k]
            in_band =
                row.y_lo - PF.DISCRETE_TIER_BAND_TOL <= y <=
                row.y_hi + PF.DISCRETE_TIER_BAND_TOL
            @test in_band || occursin(d.name, warned)
        end
    end

    @testset "snap failure system: the result does not depend on the device order" begin
        results = map((true, false)) do culprit_first
            sys = _make_snap_failure_system(; culprit_first = culprit_first)
            data = PF.PowerFlowData(
                _tier_pf(; check_reactive_power_limits = true), sys)
            ok = with_logger(NullLogger()) do
                solve_power_flow!(data)
            end
            settings = sort([
                (d.b_max, d.initial, d.current) for d in data.controlled_devices.shunts
            ])
            (ok, all(_tier_on_grid, data.controlled_devices.shunts), settings)
        end
        @test all(r -> r[1] && r[2], results)
        @test results[1][3] == results[2][3]
    end

    # The pinned solves of the tier keep the latch of the continuous shunt.
    @testset "BandMidpoint: the tier keeps a continuous device at the midpoint" begin
        V = map((PF.ContinuousControl(), PF.DiscreteControl())) do mode
            sys = System(100.0)
            b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
            _add_simple_source!(sys, b1, 0.0, 0.0)
            for (i, name, n, step) in ((2, "cont", 1, 100.0), (3, "disc", 20, 2.0))
                b = _add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0)
                _add_simple_line!(sys, b1, b, 0.01, 0.2, 0.0)
                _add_simple_load!(sys, b, 50.0, 30.0)
                _add_switched_shunt!(sys, i; voltage_setpoint = 0.99, deadband = 0.02,
                    n_steps = n, mvar_per_step = step, name = name)
            end
            PSY.set_control_mode!(get_component(SwitchedAdmittance, sys, "cont"),
                PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
            pf = PF.ACPolarPowerFlow(; device_control = mode,
                solution_parameters = PF.SolutionParameters(;
                    band_target = PF.BandMidpoint()))
            data = PF.PowerFlowData(pf, sys)
            @test with_logger(() -> solve_power_flow!(data), NullLogger())
            data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
        end
        @test V[1] ≈ 0.99 atol = 1e-6
        @test V[2] ≈ V[1] atol = 1e-6
    end

    @testset "BandMidpoint: a loaded solution drops the latch of an earlier solve" begin
        function make_system(q_load)
            sys = System(100.0)
            b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
            _add_simple_source!(sys, b1, 0.0, 0.0)
            for (i, q) in ((2, q_load), (3, 30.0))
                b = _add_simple_bus!(sys, i, ACBusTypes.PQ, 230, 1.0)
                _add_simple_line!(sys, b1, b, 0.01, 0.2, 0.0)
                _add_simple_load!(sys, b, 50.0, q)
            end
            _add_switched_shunt!(sys, 2; voltage_setpoint = 0.99, deadband = 0.02,
                n_steps = 1, mvar_per_step = 100.0, name = "cont")
            PSY.set_control_mode!(get_component(SwitchedAdmittance, sys, "cont"),
                PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
            _add_facts_shunt!(sys, 3; voltage_setpoint = 1.0)
            return sys
        end
        pf = PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl(),
            solution_parameters = PF.SolutionParameters(;
                band_target = PF.BandMidpoint()))
        solve(data) = with_logger(() -> solve_power_flow!(data), NullLogger())
        low = make_system(2.0)
        source = PF.PowerFlowData(pf, low)
        @test solve(source)
        dir = PF.write_outputs(joinpath(mktempdir(), "low"), source, low)
        reused = PF.PowerFlowData(pf, make_system(30.0))
        @test solve(reused)
        @test any(reused.inner_control.latched)
        reused.bus_reactive_power_withdrawals .= source.bus_reactive_power_withdrawals
        fresh = PF.PowerFlowData(pf, low)
        for data in (reused, fresh)
            with_logger(() -> PF.load_outputs!(data, dir, low), NullLogger())
            @test solve(data)
        end
        @test reused.bus_magnitude ≈ fresh.bus_magnitude atol = 1e-8
        @test reused.inner_control.u ≈ fresh.inner_control.u atol = 1e-8
    end

    @testset "selected-row G matches per-row solves" begin
        data = _solved_lean_data()
        set, rows = _pinned_tier_state(data)
        pf = _klu_pf()
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        m = length(rows)
        @test m >= PF.HALF_SOLVE_MIN_ROWS
        G = zeros(m, m)
        @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)
        F = lu(SparseMatrixCSC{Float64, Int}(J.Jv))
        n = length(residual.Rv)
        t = [set.tail_offset + set.tail_slot[k] for k in rows]
        @test allunique(t)
        d = [PF._row_dydu(residual, data, set, k, zeros(n), 1) for k in rows]
        G_ref = zeros(m, m)
        for j in 1:m
            e = zeros(n)
            e[t[j]] = 1.0
            z = F \ e
            for i in 1:m
                G_ref[i, j] = PF._row_dydu(residual, data, set, rows[i], z, 1)
                if i != j
                    G_ref[i, j] -= d[i]
                end
            end
        end
        @test G ≈ G_ref rtol = 1e-8
        c = PF._state_factor!(J.Jv, data, 1)
        @test PNM.supports_half_solves(c)
        gains_half = zeros(m)
        gains_forward = zeros(m)
        PF._half_solve_gains!(
            gains_half, residual, data, set, rows, c, PF._half_solves(data, c), 1)
        PF._forward_gains!(gains_forward, residual, data, set, rows, c, 1)
        @test gains_half ≈ gains_forward rtol = 1e-8
        @test gains_half ≈ diag(G_ref) rtol = 1e-8
    end

    @testset "counters follow the path" begin
        data = _solved_lean_data()
        set, rows = _pinned_tier_state(data)
        pf = _klu_pf()
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        m = length(rows)
        G = zeros(m, m)
        refactors = PF.get_sensitivity_refactor_count(data, 1)
        solves = PF.get_sensitivity_solve_count(data, 1)
        @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)
        c = data.polar_nr_cache[].linSolveCache
        @test m >= PF.HALF_SOLVE_MIN_ROWS
        @test PNM.supports_half_solves(c)
        expected = 1
        @test PF.get_sensitivity_refactor_count(data, 1) == refactors
        @test PF.get_sensitivity_solve_count(data, 1) == solves + expected
        first_solve = data.polar_nr_cache[].half_solves.solves[1]
        @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)
        @test data.polar_nr_cache[].half_solves.solves[1] === first_solve
    end

    @testset "rect and mixed use a local factor" begin
        for F in (PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
            pf = F(; device_control = PF.DiscreteControl())
            data = _tier_ieee14_data(pf)
            @test with_logger(NullLogger()) do
                solve_power_flow!(data)
            end
            set, rows = _pinned_tier_state(data)
            residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
            m = length(rows)
            G = zeros(m, m)
            refactors = PF.get_sensitivity_refactor_count(data, 1)
            solves = PF.get_sensitivity_solve_count(data, 1)
            @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)
            @test PF.get_sensitivity_refactor_count(data, 1) == refactors + 1
            @test PF.get_sensitivity_solve_count(data, 1) == solves + 1
        end
    end

    @testset "a second solve does not depend on the first" begin
        function _scaled_data()
            return PF.PowerFlowData(_tier_pf(), _psse14_controlled_tap_system())
        end
        function _scale_loads!(data)
            data.bus_active_power_withdrawals[:, 1] .*= 1.1
            data.bus_reactive_power_withdrawals[:, 1] .*= 1.1
        end
        data = _scaled_data()
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        _scale_loads!(data)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        data2 = _scaled_data()
        _scale_loads!(data2)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data2)
        end
        s1, s2 = data.inner_control, data2.inner_control
        @test any(s1.pinned[:, 1])
        @test s1.pinned[:, 1] == s2.pinned[:, 1]
        for k in findall(s1.pinned[:, 1])
            @test s1.u_fix[k, 1] == s2.u_fix[k, 1]
        end
        @test maximum(abs, data.bus_magnitude[:, 1] .- data2.bus_magnitude[:, 1]) < 1e-6
        @test maximum(abs, s1.u[:, 1] .- s2.u[:, 1]) < 1e-6
    end

    @testset "stale pins from an earlier solve do not reach the next relaxed attempt" begin
        function _solve_loaded(data, scale)
            data.bus_reactive_power_withdrawals[:, 1] .*= scale
            return with_logger(NullLogger()) do
                solve_power_flow!(data)
            end
        end
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test _solve_loaded(data, 1.0)
        set = data.inner_control
        for k in PF._discrete_rows(set, data, 1)
            d = PF._row_device(data.controlled_devices, set.offsets, k)
            PF._pin_row!(set, k, last(PF._grid(d)), 1)
        end
        @test any(set.pinned[:, 1])
        data2 = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test _solve_loaded(data2, 1.0)
        @test _solve_loaded(data, 0.7)
        @test _solve_loaded(data2, 0.7)
        @test data.inner_control.u[:, 1] == data2.inner_control.u[:, 1]
        @test data.bus_magnitude[:, 1] == data2.bus_magnitude[:, 1]
    end

    @testset "an off-grid held shunt value is written back unsnapped" begin
        sys = _q_limited_shunt_system()
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        d = only(data.controlled_devices.shunts)
        d.current = 0.5 * minimum(abs, filter(!iszero, PF._grid(d)))
        PF.snap_to_discrete(d, d.current)
        PF.write_device_settings!(sys, data)
        sa = only(PSY.get_components(PSY.SwitchedAdmittance, sys))
        @test PSY.get_number_engaged(sa) == zeros(Int, length(d.block_n))
        @test PSY.get_admittance_setting(sa) == d.current
    end

    @testset "a failed pinned solve restores the state" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        saved = PF._save_tier(data, 1)
        vm = copy(data.bus_magnitude[:, 1])
        set.pinned[1, 1] = false
        data.bus_magnitude[:, 1] .= 0.5
        PF._restore_tier!(data, 1, saved)
        @test data.bus_magnitude[:, 1] == vm
        @test set.pinned[1, 1]
    end

    @testset "a restore gives a row pinned after the save its hold value again" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        set.pinned[1, 1] = false
        hold = set.u_fix[1, 1]
        saved = PF._save_tier(data, 1)
        PF._pin_row!(set, 1, hold + 0.05, 1)
        PF._restore_tier!(data, 1, saved)
        @test !set.pinned[1, 1]
        @test set.u_fix[1, 1] == hold
    end

    @testset "_corrected_level steps one level and stops at the first in-band level" begin
        data = _tier_ieee14_data(_tier_pf())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        cd = data.controlled_devices
        k = first(PF._discrete_rows(set, data, 1))
        d = PF._row_device(cd, set.offsets, k)
        grid = PF._grid(d)
        @test length(grid) >= 3
        r = set.rows[k]
        function _level(cur, s, lo_frac, hi_frac)
            PF._pin_row!(set, k, cur, 1)
            y = PF._row_y(data, set, k, cur, 1)
            set.rows[k] = PF.ControlRow(
                r.terminal_ix, r.regulated_ix,
                y + min(lo_frac * s, hi_frac * s), y + max(lo_frac * s, hi_frac * s),
                r.u_lo, r.u_hi,
            )
            return PF._corrected_level(set, d, k, data, 1.0, 1)
        end
        # The target is within half a level of `cur`; the next level is in band.
        @test _level(grid[2], grid[3] - grid[2], 0.3, 1.5) == grid[3]
        # `cur` is off the grid: the first level toward the band is the nearest one.
        s1 = grid[2] - grid[1]
        @test _level(grid[2] - 0.05 * s1, s1, 0.04, 0.2) == grid[2]
        # The band lies inside one step: a move makes the violation worse, so `cur` stays.
        @test _level(grid[2], grid[3] - grid[2], 0.05, 0.1) == grid[2]
        set.rows[k] = r
    end

    @testset "a carried hold snaps to the grid under DiscreteControl only" begin
        data = _tier_ieee14_data(_tier_pf())
        d = first(data.controlled_devices.shunts)
        grid = PF._grid(d)
        off = (grid[1] + grid[2]) / 2 + 0.1 * (grid[2] - grid[1])
        snapped = PF._carried_hold(PF.DiscreteControl(), d, off, grid[1])
        @test snapped in grid
        @test PF._carried_hold(PF.ContinuousControl(), d, off, grid[1]) == off
        # A row that did not move keeps its off-grid data value.
        @test PF._carried_hold(PF.DiscreteControl(), d, off, off) == off
    end

    @testset "a carried hold of a row that barely moved returns the data value" begin
        data = _tier_ieee14_data(_tier_pf())
        d = first(data.controlled_devices.shunts)
        u0 = first(PF._grid(d))
        drift = u0 + 0.5 * PF._param_tol(d)
        @test PF._carried_hold(PF.DiscreteControl(), d, drift, u0) == u0
    end

    @testset "the tier pins a held row with no authority on its grid" begin
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        k = first(PF._discrete_rows(set, data, 1))
        d = PF._row_device(data.controlled_devices, set.offsets, k)
        grid = PF._grid(d)
        set.u0[k, 1] = grid[1]
        set.u[k, 1] = (grid[1] + grid[2]) / 2 + 0.1 * (grid[2] - grid[1])
        set.hold[k, 1] = PF.ROW_NO_AUTHORITY
        @test k in PF._discrete_held(set, data, 1)
        PF._clear_pins!(data, 1)
        with_logger(NullLogger()) do
            PF._discrete_tier!(pf, data, 1)
        end
        @test set.pinned[k, 1]
        @test any(isapprox(set.u_fix[k, 1], lv; atol = 1e-12) for lv in grid)
    end

    @testset "the tier snaps an off-grid row when every discrete row is held" begin
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        ks = PF._discrete_rows(set, data, 1)
        for j in ks
            set.hold[j, 1] = PF.ROW_NO_AUTHORITY
        end
        k = first(ks)
        grid = PF._grid(PF._row_device(data.controlled_devices, set.offsets, k))
        set.u0[k, 1] = grid[1]
        set.u[k, 1] = (grid[1] + grid[2]) / 2 + 0.1 * (grid[2] - grid[1])
        @test isempty(PF._discrete_rows(set, data, 1))
        @test with_logger(NullLogger()) do
            PF._discrete_tier!(pf, data, 1)
        end
        @test any(isapprox(set.u[k, 1], lv; atol = 1e-12) for lv in grid)
        name = PF._row_device(data.controlled_devices, set.offsets, k).name
        set.hold[k, 1] = PF.ROW_NO_AUTHORITY
        @test_logs (:error, Regex("$name=")) match_mode = :any PF._log_tier_failure(
            data, Int[], Float64[], "test", 1)
    end

    @testset "the tier factor does not need the last Newton factor" begin
        data = _solved_lean_data()
        set, rows = _pinned_tier_state(data)
        residual, J = PF._sensitivity_residual_jacobian(_klu_pf(), data, 1)
        entry = data.polar_nr_cache[]
        PNM.start_sequence!(entry.linSolveCache; fresh = true)
        c = PF._state_factor!(J.Jv, data, 1)
        @test PNM.is_factored(c)
    end
end

# Bank of 5 x 0.1 pu and a continuous shunt of 0.02 pu at bus 2, with one common band.
function _grouped_bank_system(vmin::Float64, vmax::Float64)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
    _add_simple_load!(sys, b2, 50.0, 17.0)
    setpoint = (vmin + vmax) / 2
    deadband = (vmax - vmin) / 2
    bank = _add_switched_shunt!(
        sys, 2; voltage_setpoint = setpoint, deadband = deadband, n_steps = 5,
        mvar_per_step = 10.0, name = "bank",
    )
    cont = _add_switched_shunt!(
        sys, 2; voltage_setpoint = setpoint, deadband = deadband, n_steps = 1,
        mvar_per_step = 2.0, name = "cont",
    )
    PSY.set_control_mode!(cont, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    return sys, bank
end

@testset "discrete tier: grouped discrete shunt" begin
    function solve_bank(vmin, vmax; initial = 0.0, formulation = PF.ACPolarPowerFlow)
        sys, bank = _grouped_bank_system(vmin, vmax)
        PSY.set_admittance_setting!(bank, initial)
        data = PF.PowerFlowData(
            formulation(; device_control = PF.DiscreteControl()), sys)
        @test length(data.inner_control.groups) == 1
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        d = only(x for x in data.controlled_devices.shunts if x.name == "bank")
        return d.current, data.bus_magnitude[PF.get_bus_lookup(data)[2], 1]
    end

    @testset "the tier moves the bank until the voltage is in band" begin
        for formulation in
            (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
            u, v = solve_bank(0.985, 1.00; formulation = formulation)
            @test u ≈ 0.2 atol = 1e-9
            @test 0.985 <= v <= 1.00
        end
    end

    @testset "the gain of a grouped bank does not include the continuous member" begin
        for cont_mvar in (2.0, 60.0)
            sys, _ = _grouped_bank_system(0.985, 1.00)
            cont = PSY.get_component(PSY.SwitchedAdmittance, sys, "cont")
            PSY.set_Y_increase!(cont, [cont_mvar / 100 * im])
            pf = PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl())
            data = PF.PowerFlowData(pf, sys)
            @test with_logger(NullLogger()) do
                solve_power_flow!(data)
            end
            set, rows = _pinned_tier_state(data)
            PF._freeze_groups!(set, rows, 1)
            residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
            G = zeros(1, 1)
            @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)
            # dV/db of this bus, independent of the range of the continuous shunt.
            @test G[1, 1] ≈ 0.213 atol = 1e-3
        end
    end

    @testset "the continuous member moves while the bank is pinned" begin
        sys, _ = _grouped_bank_system(0.985, 1.00)
        cont = PSY.get_component(PSY.SwitchedAdmittance, sys, "cont")
        PSY.set_Y_increase!(cont, [0.2im])
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        d = Dict(x.name => x.current for x in data.controlled_devices.shunts)
        @test d["bank"] ≈ 0.1 atol = 1e-9
        @test 0.0 < d["cont"] < 0.2
        @test data.bus_magnitude[PF.get_bus_lookup(data)[2], 1] ≈ 0.985 atol = 1e-6
    end

    @testset "an off-grid bank in band keeps its data setting" begin
        u, v = solve_bank(0.9, 1.1; initial = 0.14)
        @test u ≈ 0.14 atol = 1e-9
        @test 0.9 <= v <= 1.1
    end
end

@testset "discrete tier: G of a grouped row and other discrete rows" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13)
    _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
    _add_switched_shunt!(sys, 9; deadband = 0.0)
    _add_switched_shunt!(sys, 14; deadband = 0.0)
    pf = _tier_pf()
    data = PF.PowerFlowData(pf, sys)
    @test with_logger(NullLogger()) do
        solve_power_flow!(data)
    end
    set, rows = _pinned_tier_state(data)
    @test count(k -> !iszero(set.row_group[k]), rows) == 1
    @test length(rows) > 1
    PF._freeze_groups!(set, rows, 1)
    residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
    m = length(rows)
    G = zeros(m, m)
    @test _gain_matrix!(G, residual, J.Jv, data, set, rows, 1)

    # Reference: chord Newton with the groups held, so only the pin level moves.
    x0 = PF._sensitivity_x0(residual, data, 1)
    residual(data, x0, 1)
    J(data, 1)
    F = lu(SparseMatrixCSC{Float64, Int}(J.Jv))
    function y_at(j, level)
        base = set.u_fix[rows[j], 1]
        set.u_fix[rows[j], 1] = level
        x = copy(x0)
        for _ in 1:40
            residual(data, x, 1)
            x .-= F \ residual.Rv
        end
        residual(data, x, 1)
        @test norm(residual.Rv, Inf) < 1e-9
        y = [PF._row_y(data, set, k, set.u_fix[k, 1], 1) for k in rows]
        set.u_fix[rows[j], 1] = base
        return y
    end
    h = 1e-5
    for j in 1:m
        level = set.u_fix[rows[j], 1]
        @test G[:, j] ≈ (y_at(j, level + h) - y_at(j, level - h)) / 2h rtol = 1e-4
    end
end

@testset "discrete tier: member pinning and failure trials" begin
    @testset "the tier pins a discrete group member on its grid" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        members = filter(k -> !iszero(set.row_group[k]), PF._discrete_rows(set, data, 1))
        @test !isempty(members)
        for k in members
            d = PF._row_device(data.controlled_devices, set.offsets, k)
            @test set.pinned[k, 1]
            @test _tier_on_grid(d)
        end
        @test !set.group_pinned[1, 1]
    end

    @testset "_refresh_group_pin! unpins a group whose free members are held" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
        data = PF.PowerFlowData(_tier_pf(), sys)
        set = data.inner_control
        ms = collect(set.groups[1].members)
        set.hold[ms, 1] .= PF.ROW_FREE
        set.pinned[ms, 1] .= true
        set.group_pinned[1, 1] = true
        PF._refresh_group_pin!(set, 1, 1)
        @test set.group_pinned[1, 1]
        set.hold[ms, 1] .= PF.ROW_HELD
        PF._refresh_group_pin!(set, 1, 1)
        @test !set.group_pinned[1, 1]
        @test set.ξ_fix[1, 1] == 0.5
        # Members freed by a Q-limit round and all pinned: the group is pinned.
        set.hold[ms, 1] .= PF.ROW_FREE
        PF._refresh_group_pin!(set, 1, 1)
        @test set.group_pinned[1, 1]
    end

    @testset "_failure_trials! keeps the first converging level set" begin
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        pre = PF._save_tier(data, 1)
        nearest = Float64[set.u[k, 1] for k in rows]
        p, first_levels = _neighbour_trial(data, rows)
        @test first_levels != nearest
        ok = with_logger(NullLogger()) do
            PF._failure_trials!(pf, data, rows, p, first_levels, pre, pre, 1)
        end
        @test ok
        @test count(set.u_fix[k, 1] != first_levels[i] for (i, k) in enumerate(rows)) ==
              1
        @test all(
            set.u_fix[k, 1] in (nearest[i], first_levels[i]) for
            (i, k) in enumerate(rows)
        )
    end

    @testset "_failure_trials! names the group members in the failure log" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
        data = PF.PowerFlowData(_tier_pf(), sys)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        members = filter(k -> !iszero(set.row_group[k]), PF._discrete_rows(set, data, 1))
        @test !isempty(members)
        name = PF._row_device(data.controlled_devices, set.offsets, first(members)).name
        pre = PF._save_tier(data, 1)
        p = Float64[set.u[k, 1] for k in members]
        ok = @test_logs (:error, Regex(name)) PF._failure_trials!(
            _tier_pf(), data, members, p, set.u_fix[members, 1], pre, pre, 1,
        )
        @test !ok
        k = first(members)
        r = set.rows[k]
        PF._pin_row!(set, k, set.u[k, 1], 1)
        y = PF._row_y(data, set, k, set.u_fix[k, 1], 1)
        set.rows[k] = PF.ControlRow(
            r.terminal_ix, r.regulated_ix, y + 1.0, y + 2.0, r.u_lo,
            r.u_hi,
        )
        @test_logs (:warn, Regex(name)) PF._warn_unreached_bands(data, members, 1)
    end

    @testset "one of two discrete shunts at a bus regulates" begin
        for (step_a, step_b, free, held) in (
                (5.0, 10.0, "shunt_b", "shunt_a"),
                (10.0, 5.0, "shunt_a", "shunt_b"),
                (5.0, 5.0, "shunt_a", "shunt_b"),
            ),
            mode in (PF.DiscreteControl(), PF.ContinuousControl())

            sys = _make_ieee14_scaled_load_system(1.4)
            for (name, step, deadband) in
                (("shunt_a", step_a, 0.01), ("shunt_b", step_b, 0.02))
                _add_switched_shunt!(
                    sys, 13; voltage_setpoint = 1.08, deadband = deadband, n_steps = 6,
                    mvar_per_step = step,
                    name = name,
                )
            end
            data =
                @test_logs (:warn, Regex("$free regulates.*$held", "s")) match_mode = :any begin
                    PF.PowerFlowData(_tier_pf(; device_control = mode), sys)
                end
            @test isempty(data.inner_control.groups)
            @test isempty(data.inner_control.shared_buses)
            @test with_logger(NullLogger()) do
                solve_power_flow!(data)
            end
            d = Dict(x.name => x for x in data.controlled_devices.shunts)
            @test d[held].current == d[held].initial
            @test d[free].current > d[free].initial
            on_grid = any(l -> isapprox(l, d[free].current; atol = 1e-9), PF._grid(d[free]))
            @test on_grid || mode == PF.ContinuousControl()
            @test isempty(controls_outside_limits(data, 1))
        end
    end

    @testset "_failure_trials! restarts every trial from the saved pin levels" begin
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        all_rows = PF._discrete_rows(set, data, 1)
        held, rows = first(all_rows), all_rows[2:end]
        level0 = set.u[held, 1]
        pre = PF._save_tier(data, 1)
        PF._pin_row!(set, held, level0, 1)
        p, first_levels = _neighbour_trial(data, rows)
        for (i, k) in enumerate(rows)
            PF._pin_row!(set, k, first_levels[i], 1)
        end
        start = PF._save_tier(data, 1)
        # A failed first solve left a moved level on the held row.
        set.u_fix[held, 1] = level0 + 0.5
        solves = PF.get_inner_solve_count(data)
        ok = with_logger(NullLogger()) do
            PF._failure_trials!(pf, data, rows, p, first_levels, start, pre, 1)
        end
        @test ok
        @test PF.get_inner_solve_count(data) > solves
        @test set.u_fix[held, 1] == level0
    end

    @testset "_failure_trials! restores the pre-tier state when no trial converges" begin
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        pre = PF._save_tier(data, 1)
        u0 = copy(set.u[:, 1])
        vm0 = copy(data.bus_magnitude[:, 1])
        p, first_levels = _neighbour_trial(data, rows)
        data.bus_active_power_withdrawals .*= 100.0
        solves = PF.get_inner_solve_count(data)
        ok = with_logger(NullLogger()) do
            PF._failure_trials!(pf, data, rows, p, first_levels, pre, pre, 1)
        end
        @test !ok
        @test PF.get_inner_solve_count(data) > solves
        @test set.u[:, 1] == u0
        @test data.bus_magnitude[:, 1] == vm0
    end
end

@testset "engine: a device with a persistent wrong gain sign goes to its data setting" begin
    data = _tier_ieee14_data(PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl()))
    set = data.inner_control
    # A row that regulates, so it is away from its data setting.
    k = 3
    # The check is wrong for every loop. After the retries the device goes to its data setting,
    # and the wrong sign there needs no more loops.
    checks = Ref(0)
    signature = Tuple{typeof(data.pf), typeof(data), Int}
    @eval PF _rows_with_wrong_gain_sign(
        ::$(typeof(data.pf)), data::$(typeof(data)), ts::Int,
    ) = ($checks[] += 1; [$k])
    try
        @test_logs (:warn, r"its data setting and stays there") match_mode = :any begin
            @test Base.invokelatest(solve_power_flow!, data)
        end
    finally
        Base.delete_method(
            Base.invokelatest(which, PF._rows_with_wrong_gain_sign, signature))
    end
    @test checks[] == PF.CONTROL_GAIN_SIGN_RETRIES + 2
    @test set.waiting[k, 1]
    @test set.u[k, 1] ≈ set.u0[k, 1] atol = 1e-12
end

@testset "discrete tier: failure paths" begin
    function solved_ieee14()
        pf = _tier_pf()
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        return pf, data
    end

    function tier_error_log(f)
        tl = Test.TestLogger(; min_level = Logging.Error)
        ok = Logging.with_logger(f, tl)
        return ok,
        join((string(r.message) for r in tl.logs if r.level == Logging.Error), "\n")
    end

    @testset "no level set converges: false, @error names every device, state restored" begin
        pf, data = solved_ieee14()
        set = data.inner_control
        shunts = data.controlled_devices.shunts
        data.bus_active_power_withdrawals .*= 100.0
        vm0 = copy(data.bus_magnitude[:, 1])
        va0 = copy(data.bus_angles[:, 1])
        u0 = copy(set.u[:, 1])
        pinned0 = copy(set.pinned[:, 1])
        current0 = [d.current for d in shunts]
        ok, msg = tier_error_log() do
            PF._discrete_tier!(pf, data, 1)
        end
        @test !ok
        @test occursin("no on-grid level set converges", msg)
        for d in shunts
            @test occursin(d.name, msg)
            @test _tier_on_grid(d)
        end
        @test [d.current for d in shunts] == current0
        @test data.bus_magnitude[:, 1] == vm0
        @test data.bus_angles[:, 1] == va0
        @test set.u[:, 1] == u0
        @test set.pinned[:, 1] == pinned0
    end

    @testset "singular pinned Jacobian: false, @error names every device, state restored" begin
        pf, data = solved_ieee14()
        set = data.inner_control
        shunts = data.controlled_devices.shunts
        data.bus_magnitude[:, 1] .= 0.0
        va0 = copy(data.bus_angles[:, 1])
        u0 = copy(set.u[:, 1])
        pinned0 = copy(set.pinned[:, 1])
        current0 = [d.current for d in shunts]
        ok, msg = tier_error_log() do
            PF._discrete_tier!(pf, data, 1)
        end
        @test !ok
        @test occursin("singular Jacobian at the pinned state", msg)
        for d in shunts
            @test occursin(d.name, msg)
        end
        @test [d.current for d in shunts] == current0
        @test all(iszero, data.bus_magnitude[:, 1])
        @test data.bus_angles[:, 1] == va0
        @test set.u[:, 1] == u0
        @test set.pinned[:, 1] == pinned0
    end

    @testset "a failed engine solve leaves a discrete shunt on grid at its initial value" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        d = only(data.controlled_devices.shunts)
        data.bus_active_power_withdrawals .*= 100.0
        ok = with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        @test !ok
        @test d.current == d.initial
        @test _tier_on_grid(d)
    end

    @testset "_correct_pins! restores the last converged pins when a pass fails" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        pf = _tier_pf()
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        k = only(rows)
        PF._pin_row!(set, k, set.u[k, 1], 1)
        r = set.rows[k]
        y = PF._row_y(data, set, k, set.u_fix[k, 1], 1)
        set.rows[k] = PF.ControlRow(
            r.terminal_ix, r.regulated_ix, y + 1.0, y + 2.0, r.u_lo,
            r.u_hi,
        )
        level0 = set.u_fix[k, 1]
        vm0 = copy(data.bus_magnitude[:, 1])
        u0 = copy(set.u[:, 1])
        data.bus_active_power_withdrawals .*= 100.0
        visited = [Dict{Float64, Float64}() for _ in rows]
        ok = with_logger(NullLogger()) do
            PF._correct_pins!(pf, set, rows, [0.1], visited, data, 1)
        end
        @test !ok
        @test set.u_fix[k, 1] == level0
        @test set.pinned[k, 1]
        @test data.bus_magnitude[:, 1] == vm0
        @test set.u[:, 1] == u0
        @test only(data.controlled_devices.shunts).current == level0
    end

    # A row that waits for another device of its bus is held too. That device can be at its limit, so
    # the row must still move toward its band.
    @testset "_correct_pins! moves a row that waits for another device" begin
        pf = _tier_pf()
        data = PF.PowerFlowData(pf, _q_limited_shunt_system())
        @test solve_power_flow!(data)
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        k = only(rows)
        low = first(PF._grid(only(data.controlled_devices.shunts)))
        PF._pin_row!(set, k, low, 1)
        @test PF._tier_solve!(pf, data, 1)
        @test PF._pin_violation(data, set, k, 1) > PF.DISCRETE_TIER_BAND_TOL
        set.waiting[k, 1] = true
        set.hold[k, 1] = PF.ROW_HELD
        visited = [Dict{Float64, Float64}() for _ in rows]
        @test PF._correct_pins!(pf, set, rows, [0.1], visited, data, 1)
        @test set.u_fix[k, 1] > low
    end

    @testset "_settle_brackets! pins the visited level with the smallest violation" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        k = only(rows)
        cur = set.u_fix[k, 1]
        grid = PF._grid(only(data.controlled_devices.shunts))
        other = first(l for l in grid if l != cur)
        PF._settle_brackets!(set, rows, [Dict(cur => 0.2)], data, 1)
        @test set.u_fix[k, 1] == cur
        PF._settle_brackets!(set, rows, [Dict(cur => 0.2, other => 0.1)], data, 1)
        @test set.u_fix[k, 1] == other
        PF._settle_brackets!(set, rows, [Dict(cur => 0.1, other => 0.1)], data, 1)
        @test set.u_fix[k, 1] == other
    end

    @testset "_settle_tier! restores the saved state when the settled pins regulate worse" begin
        pf = _tier_pf()
        data = PF.PowerFlowData(pf, _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        rows = PF._discrete_rows(set, data, 1)
        k = only(rows)
        cur = set.u_fix[k, 1]
        saved = PF._save_tier(data, 1)
        # Solved violation of each level.
        solved = Dict{Float64, Float64}()
        for l in PF._grid(only(data.controlled_devices.shunts))
            PF._pin_row!(set, k, l, 1)
            @test with_logger(NullLogger()) do
                PF._tier_solve!(pf, data, 1)
            end
            solved[l] = PF._pin_violation(data, set, k, 1)
            PF._restore_tier!(data, 1, saved)
        end
        other = argmax(l -> solved[l], collect(keys(solved)))
        @test solved[other] > solved[cur]
        # The stored scores claim `other` is perfect.
        vm0 = copy(data.bus_magnitude[:, 1])
        with_logger(NullLogger()) do
            PF._settle_tier!(
                pf,
                set,
                rows,
                [Dict(cur => 0.2, other => 0.0)],
                data,
                1,
            )
        end
        @test set.u_fix[k, 1] == cur
        @test data.bus_magnitude[:, 1] == vm0
        @test only(data.controlled_devices.shunts).current == cur
    end

    @testset "_restore_tier! restores the row flags of the saved state" begin
        pf, data = solved_ieee14()
        set = data.inner_control
        saved = PF._save_tier(data, 1)
        flags = (:band_pinned,)
        hold0 = copy(set.hold[:, 1])
        before = [copy(getfield(set, f)[:, 1]) for f in flags]
        pin0 = copy(set.band_pin[:, 1])
        set.hold[:, 1] .= PF.ROW_NO_AUTHORITY
        for f in flags
            getfield(set, f)[:, 1] .= .!getfield(set, f)[:, 1]
        end
        set.band_pin[:, 1] .= 7.0
        PF._restore_tier!(data, 1, saved)
        @test set.hold[:, 1] == hold0
        for (f, b) in zip(flags, before)
            @test getfield(set, f)[:, 1] == b
        end
        @test set.band_pin[:, 1] == pin0
    end

    @testset "a numerically singular local factor is an error of _discrete_sensitivities" begin
        pf = PF.ACRectangularPowerFlow(; device_control = PF.DiscreteControl())
        data = _tier_ieee14_data(pf)
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set, rows = _pinned_tier_state(data)
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        Jv = copy(J.Jv)
        fill!(Jv.nzval, 0.0)
        G = zeros(length(rows), length(rows))
        @test !_gain_matrix!(G, residual, Jv, data, set, rows, 1)
    end
end

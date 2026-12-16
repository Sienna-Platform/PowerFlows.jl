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

# Pin every row of `G` at its solved value, as tier Step 1 does.
function _pinned_tier_state(data)
    set = data.inner_control
    rows = PF._discrete_rows(set, data, 1)
    for k in rows
        PF._pin_row!(set, k, set.u[k, 1], 1)
    end
    return set, rows
end

@testset "discrete tier" begin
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
        PF._unpin_row!(set, 1, 1)
        @test PF._kappa_rows(set, 1) == [1]
    end

    for name in ("psse_14_tap_correction_test_system",)
        @testset "$name: devices on grid, in band or named in the warning" begin
            sys = deepcopy(PSB.build_system(PSB.PSSEParsingTestSystems, name))
            data = PF.PowerFlowData(_tier_pf(), sys)
            tl = Test.TestLogger(; min_level = Logging.Warn)
            @test Logging.with_logger(tl) do
                solve_power_flow!(data)
            end
            warned = join((string(r.message) for r in tl.logs), "\n")
            set = data.inner_control
            cd = data.controlled_devices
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
                (d.initial, d.current) for d in data.controlled_devices.shunts
            ])
            (ok, settings)
        end
        @test results[1][1] == results[2][1]
        @test results[1][2] == results[2][2]
    end

    @testset "selected-row G matches per-row solves" begin
        data = _solved_lean_data()
        set, rows = _pinned_tier_state(data)
        pf = _klu_pf()
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        m = length(rows)
        @test m >= PF.SELECTED_SOLVE_MIN_ROWS
        G = zeros(m, m)
        @test PF._discrete_sensitivities!(G, residual, J.Jv, data, set, rows, 1)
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
        c = PF._tier_factor!(residual, J.Jv, data, 1)
        @test PNM.KLUWrapper.lean_active(c)
        if PNM.KLUWrapper.lean_active(c)
            X_s = zeros(m, m)
            X_p = zeros(m, m)
            PF._selected_adjoint!(
                X_s, residual, data, set, rows, c, PF._selected_cache(data, c), 1)
            PF._plain_adjoint_full!(X_p, residual, data, set, rows, c, 1)
            @test X_s ≈ X_p rtol = 1e-8
            f = PNM.KLUWrapper.extract_lu_factors!(
                data.polar_nr_cache[].selected.extractor,
                c,
            )
            @test f.L * f.U ≈ Matrix(J.Jv)[f.p, f.q]
        end
    end

    @testset "counters follow the path" begin
        data = _solved_lean_data()
        set, rows = _pinned_tier_state(data)
        pf = _klu_pf()
        residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
        m = length(rows)
        G = zeros(m, m)
        counters = data.solve_counters
        refactors = counters.sensitivity_refactors[1]
        solves = counters.sensitivity_solves[1]
        @test PF._discrete_sensitivities!(G, residual, J.Jv, data, set, rows, 1)
        c = data.polar_nr_cache[].linSolveCache
        @test m >= PF.SELECTED_SOLVE_MIN_ROWS
        @test PNM.KLUWrapper.lean_active(c)
        expected = 1
        @test counters.sensitivity_refactors[1] == refactors
        @test counters.sensitivity_solves[1] == solves + expected
        first_solve = data.polar_nr_cache[].selected.solve[1]
        @test PF._discrete_sensitivities!(G, residual, J.Jv, data, set, rows, 1)
        @test data.polar_nr_cache[].selected.solve[1] === first_solve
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
            counters = data.solve_counters
            refactors = counters.sensitivity_refactors[1]
            solves = counters.sensitivity_solves[1]
            @test PF._discrete_sensitivities!(G, residual, J.Jv, data, set, rows, 1)
            @test counters.sensitivity_refactors[1] == refactors + 1
            @test counters.sensitivity_solves[1] == solves + m
        end
    end

    @testset "a second solve does not depend on the first" begin
        function _scaled_data()
            sys = deepcopy(
                PSB.build_system(
                    PSB.PSSEParsingTestSystems, "psse_14_tap_correction_test_system"),
            )
            return PF.PowerFlowData(_tier_pf(), sys)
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
        @test s1.pinned[:, 1] == s2.pinned[:, 1]
        for k in findall(s1.pinned[:, 1])
            @test s1.pin_level[k, 1] == s2.pin_level[k, 1]
        end
        @test maximum(abs, data.bus_magnitude[:, 1] .- data2.bus_magnitude[:, 1]) < 1e-6
        @test maximum(abs, s1.u[:, 1] .- s2.u[:, 1]) < 1e-6
    end

    @testset "a failed pinned solve restores the state" begin
        data = PF.PowerFlowData(_tier_pf(), _q_limited_shunt_system())
        @test with_logger(NullLogger()) do
            solve_power_flow!(data)
        end
        set = data.inner_control
        saved = PF._save_tier(data, 1)
        vm = copy(data.bus_magnitude[:, 1])
        PF._unpin_row!(set, 1, 1)
        data.bus_magnitude[:, 1] .= 0.5
        PF._restore_tier!(data, 1, saved)
        @test data.bus_magnitude[:, 1] == vm
        @test set.pinned[1, 1]
    end
end

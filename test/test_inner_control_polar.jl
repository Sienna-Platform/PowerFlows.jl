@testset "inner control polar" begin
    @testset "control tail is appended after the VSC tail" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 3)
        _add_switched_shunt!(sys, 9)
        data = PF.PowerFlowData(
            PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl()),
            sys,
        )
        dcn = PF.get_dc_network(data)
        @test PF.control_tail_length(data) == 2
        @test PF.control_tail_offset(data, dcn) == 2 * 14
        @test PF.area_tail_offset(data, dcn) == 2 * 14 + 2
        x0 = PF.calculate_x0(data, 1)
        @test length(x0) == 2 * 14 + PF.state_tail_length(data, dcn)
        cd = data.controlled_devices
        @test x0[2 * 14 + 1] == cd.shunt_initial[1, 1]
        @test x0[2 * 14 + 2] == only(cd.facts).initial
        for pf in (
            PF.ACPolarPowerFlow(; device_control = PF.LockedControl()),
            PF.ACRectangularPowerFlow(; device_control = PF.LockedControl()),
        )
            @test PF.control_tail_length(PF.PowerFlowData(pf, sys)) == 0
        end
    end
    function _engine_data(kernel; facts_bus = 3, shunt_bus = 9)
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, facts_bus)
        _add_switched_shunt!(sys, shunt_bus)
        pf = PF.ACPolarPowerFlow(;
            device_control = PF.ContinuousControl(),
            solution_parameters = PF.SolutionParameters(; control_kernel = kernel),
        )
        return PF.PowerFlowData(pf, sys)
    end

    function _fd_jacobian_error(data, x0, ts)
        residual = PF.ACPowerFlowResidual(data, ts)
        J = PF.ACPowerFlowJacobian(data, residual, ts)
        n = length(x0)
        h = 1e-6
        Jfd = zeros(n, n)
        for j in 1:n
            xp = copy(x0)
            xm = copy(x0)
            xp[j] += h
            xm[j] -= h
            residual(data, xp, ts)
            Rp = copy(residual.Rv)
            residual(data, xm, ts)
            Rm = copy(residual.Rv)
            Jfd[:, j] = (Rp - Rm) / (2h)
        end
        residual(data, x0, ts)
        J(data, ts)
        Ja = Matrix(J.Jv)
        return maximum(abs.(Ja - Jfd)) / max(1.0, maximum(abs.(Jfd)))
    end

    @testset "engine: Jacobian matches finite differences" begin
        for kernel in (PF.SmoothedBoxMCP(), PF.SemismoothBoxMCP())
            data = _engine_data(kernel)
            set = PF.get_inner_control(data)
            set.ε[1] = 1e-4
            Random.seed!(7)
            x0 = PF.calculate_x0(data, 1)
            x0 .+= 1e-3 .* randn(length(x0))
            @test _fd_jacobian_error(data, x0, 1) <= 1e-6
            set.held[:, 1] .= true
            @test _fd_jacobian_error(data, x0, 1) <= 1e-6
        end
    end

    @testset "engine: Jacobian matches finite differences with a binding FACTS rail" begin
        for kernel in (PF.SmoothedBoxMCP(), PF.SemismoothBoxMCP()),
            svc in (true, false),
            u_facts in (0.25, 0.35)

            data = _engine_data(kernel; facts_bus = 9, shunt_bus = 13)
            set = PF.get_inner_control(data)
            facts = only(data.controlled_devices.facts)
            facts.svc = svc
            facts.q_cap = 0.3
            set.ε[1] = 1e-4
            Random.seed!(7)
            x0 = PF.calculate_x0(data, 1)
            x0 .+= 1e-3 .* randn(length(x0))
            x0[set.tail_offset + set.tail_slot[set.offsets.facts + 1]] = u_facts
            @test _fd_jacobian_error(data, x0, 1) <= 1e-6
        end
    end

    @testset "engine: Jacobian matches finite differences with branch rows" begin
        function _ieee14_tap_system()
            sys = _make_ieee14_scaled_load_system(1.4)
            _add_control_tap!(sys, PSY.get_bus(sys, 6), PSY.get_bus(sys, 12))
            return sys
        end
        for (label, make_sys) in (
                ("voltage tap", _make_multiperiod_tap_system),
                ("tap at a generator bus", _ieee14_tap_system),
                ("flow tap", _make_flow_tap_system),
                ("phase shifter", _make_phase_shifter_system),
            ),
            kernel in (PF.SmoothedBoxMCP(), PF.SemismoothBoxMCP())

            pf = PF.ACPolarPowerFlow(;
                device_control = PF.ContinuousControl(),
                solution_parameters = PF.SolutionParameters(; control_kernel = kernel),
            )
            data = PF.PowerFlowData(pf, make_sys())
            set = PF.get_inner_control(data)
            @test !isempty(set.rows)
            set.ε[1] = 1e-4
            Random.seed!(11)
            x0 = PF.calculate_x0(data, 1)
            x0 .+= 1e-3 .* randn(length(x0))
            @testset "$label, $(typeof(kernel))" begin
                @test _fd_jacobian_error(data, x0, 1) <= 1e-6
                # A band edge near y gives ∂r/∂y ≈ 1, so the flow terms of the row have weight.
                set.band_pinned[:, 1] .= true
                set.band_pin[:, 1] .= set.y[:, 1] .+ 0.03
                @test _fd_jacobian_error(data, x0, 1) <= 1e-6
                set.held[:, 1] .= true
                @test _fd_jacobian_error(data, x0, 1) <= 1e-6
            end
        end
    end

    @testset "engine: build leaves the withdrawal array unchanged" begin
        data = _engine_data(PF.SmoothedBoxMCP())
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 3)
        _add_switched_shunt!(sys, 9)
        locked = PF.PowerFlowData(
            PF.ACPolarPowerFlow(; device_control = PF.LockedControl()), sys)
        @test data.bus_reactive_power_constant_impedance_withdrawals ==
              locked.bus_reactive_power_constant_impedance_withdrawals
    end

    @testset "engine: no-row gate" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        data = PF.PowerFlowData(
            PF.ACPolarPowerFlow(; device_control = PF.LockedControl()), sys)
        @test !PF._has_control_rows(data)
        residual = PF.ACPowerFlowResidual(data, 1)
        residual(data, PF.calculate_x0(data, 1), 1)
        @test all(isfinite, residual.Rv)
    end
end

function _engine_fixture(; facts_bus = 14, shunt_bus = 9)
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, facts_bus)
    sa = _add_switched_shunt!(sys, shunt_bus; voltage_setpoint = 1.03, deadband = 0.0)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    return sys
end

function _engine_pf(; solver = PF.NewtonRaphsonACPowerFlow, kernel = PF.SmoothedBoxMCP(),
    kwargs...)
    return PF.ACPolarPowerFlow{solver}(;
        device_control = PF.ContinuousControl(),
        solution_parameters = PF.SolutionParameters(; control_kernel = kernel, kwargs...),
    )
end

function _engine_vm(sys)
    pf = _engine_pf()
    data = PF.PowerFlowData(pf, sys)
    @test PF.solve_power_flow!(data)
    return copy(data.bus_magnitude[:, 1])
end

@testset "inner control polar engine solve" begin
    @testset "engine: device results report the solved actuators" begin
        data = PF.PowerFlowData(_engine_pf(), _engine_fixture())
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        res = PF.get_controlled_device_results(data)
        cd = data.controlled_devices
        shunt = only(cd.shunts)
        @test shunt.current ≈ set.u[set.offsets.shunts + 1, 1] atol = 1e-10
        facts = only(cd.facts)
        vt = data.bus_magnitude[facts.bus_ix, 1]
        u = set.u[set.offsets.facts + 1, 1]
        if facts.svc
            @test facts.current ≈ u atol = 1e-10
        else
            @test facts.current ≈ u / vt atol = 1e-10
        end
        @test facts.saturated ==
              PF.classify_facts_saturation!(
            facts,
            data.bus_magnitude[facts.controlled_ix, 1],
        )
        @test res.final[1] ≈ set.u[set.offsets.shunts + 1, 1] atol = 1e-10
        @test res.final[2] ≈ facts.current atol = 1e-10
        @test res.family[1] != res.family[2]
    end

    @testset "locked control with devices is a plain Newton solve" begin
        pf = PF.ACPolarPowerFlow(; device_control = PF.LockedControl())
        sys = _engine_fixture()
        data0 = PF.PowerFlowData(pf, sys)
        ybus = data0.power_network_matrix
        set = PF._build_controlled_devices(PF.ContinuousControl(), _engine_pf(), sys, ybus)
        data = PF.make_and_initialize_power_flow_data(
            pf, sys, ybus, nothing; controlled_devices = set,
            neighbors = PF.get_neighbor(data0))
        before = [d.current for d in data.controlled_devices.shunts]
        @test PF._solve_with_q_limits!(pf, data, 1)
        @test before == [d.current for d in data.controlled_devices.shunts]
        facts_before = [d.current for d in data.controlled_devices.facts]
        @test PF._solve_with_q_limits!(pf, data, 1)
        @test facts_before == [d.current for d in data.controlled_devices.facts]
        @test PF.control_tail_length(data) == 0
    end
end

function _kappa_data(; kwargs...)
    pf = _engine_pf(; linear_solver = "KLU", kwargs...)
    data = PF.PowerFlowData(pf, _engine_fixture())
    @test PF.solve_power_flow!(data)
    # The lean plan exists only after the first converged solve; a second solve uses it.
    data.bus_active_power_withdrawals .*= 1.01
    @test PF.solve_power_flow!(data)
    return pf, data
end

@testset "inner control polar engine start and holds" begin
    Vm_ref = _engine_vm(_engine_fixture())

    @testset "engine: a start that solves the held system still regulates" begin
        pf = _engine_pf()
        data = PF.PowerFlowData(pf, _engine_fixture())
        data.inner_control.held[:, 1] .= true
        @test PF._newton_power_flow(pf, data, 1)
        ok = PF._solve_with_inner_control!(pf, data, 1)
        @test ok
        @test data.solve_counters.inner_solves[1] == 2
        @test data.solve_counters.sensitivity_refactors[1] == 1
        @test maximum(abs, data.bus_magnitude[:, 1] .- Vm_ref) <= 1e-5
    end

    @testset "engine: a re-solve with no accepted step meets the exact setpoint" begin
        sys0 = _make_ieee14_scaled_load_system(1.4)
        data0 = PF.PowerFlowData(PF.ACPolarPowerFlow(), sys0)
        @test PF.solve_power_flow!(data0)
        v13 = data0.bus_magnitude[13, 1]
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13; voltage_setpoint = v13 + 5e-4)
        data = PF.PowerFlowData(_engine_pf(), sys)
        @test PF.solve_power_flow!(data)
        @test PF.solve_power_flow!(data)
        @test abs(data.bus_magnitude[13, 1] - (v13 + 5e-4)) <= 1e-8
    end

    @testset "engine: device at a PV terminal holds u0" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        sa = _add_switched_shunt!(sys, 6; deadband = 0.0)
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        PSY.set_remote_regulated_bus!(sa, PSY.get_bus(sys, 12))
        data = PF.PowerFlowData(_engine_pf(), sys)
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        @test set.pv_held[1, 1]
        @test abs(set.u[1, 1] - set.u0[1, 1]) <= 1e-10
        locked = PF.PowerFlowData(PF.ACPolarPowerFlow(), sys)
        @test PF.solve_power_flow!(locked)
        @test data.bus_reactive_power_injections[6, 1] ≈
              locked.bus_reactive_power_injections[6, 1] atol = 1e-8
    end

    @testset "engine: device on a PV bus holds u0" begin
        data = PF.PowerFlowData(_engine_pf(), _make_issue562_system())
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        @test !isempty(set.rows)
        for row in eachindex(set.rows)
            @test abs(set.u[row, 1] - set.u0[row, 1]) <= 1e-10
        end
    end

    @testset "engine: STATCOM respects its terminal current" begin
        sys = _make_remote_statcom_system()
        data = PF.PowerFlowData(_engine_pf(), sys)
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        d = only(data.controlled_devices.facts)
        @test abs(set.u[1, 1]) <= d.rating * (1 + 1e-9)
    end

    @testset "engine: a time step starts from its own u0" begin
        sys = _engine_fixture()
        pf = PF.ACPolarPowerFlow(;
            device_control = PF.ContinuousControl(), time_steps = 2)
        data = PF.PowerFlowData(pf, sys)
        PF.solve_power_flow!(data; time_steps = [1])
        set = data.inner_control
        @test any(abs.(set.u[:, 1] .- set.u0[:, 1]) .> 1e-8)
        dcn = PF.get_dc_network(data)
        band = PF.control_tail_offset(data, dcn) .+ (1:PF.control_tail_length(data))
        x0 = PF.calculate_x0(data, 2)
        newx0 = PF._previous_solution_start(x0, data, 1)
        @test newx0[band] == data.inner_control.u0[:, 2]
    end

    @testset "engine: voltage dydu is zero at a PV bus" begin
        pf, data = _kappa_data()
        c = data.polar_nr_cache[]
        set = data.inner_control
        cbus = set.rows[1].regulated_ix
        saved = data.bus_type[cbus, 1]
        data.bus_type[cbus, 1] = PSY.ACBusTypes.PV
        n = length(c.residual.Rv)
        @test PF._row_dydu(c.residual, data, set, 1, ones(n), 1) == 0.0
        data.bus_type[cbus, 1] = saved
    end
end

@testset "inner control polar kappa" begin
    @testset "engine: κ waits when the factor is dropped" begin
        pf, data = _kappa_data()
        c = data.polar_nr_cache[]
        κ_before = copy(data.inner_control.κ[:, 1])
        PF._drop_numeric!(c.linSolveCache)
        step_ok = PF._control_step_ok(c.stateVector, c.linSolveCache)
        @test !PF._compute_control_kappa!(c.residual, data, c.linSolveCache, step_ok, 1)
        @test data.inner_control.κ[:, 1] == κ_before
    end

    @testset "engine: κ waits when the factor is kept but rejected" begin
        pf, data = _kappa_data()
        c = data.polar_nr_cache[]
        κ_before = copy(data.inner_control.κ[:, 1])
        c.stateVector.last_step_ok[] = false
        @test PNM.is_factored(c.linSolveCache)
        step_ok = PF._control_step_ok(c.stateVector, c.linSolveCache)
        @test !step_ok
        @test !PF._compute_control_kappa!(c.residual, data, c.linSolveCache, step_ok, 1)
        @test data.inner_control.κ[:, 1] == κ_before
        c.stateVector.last_step_ok[] = true
        step_ok = PF._control_step_ok(c.stateVector, c.linSolveCache)
        @test PF._compute_control_kappa!(c.residual, data, c.linSolveCache, step_ok, 1)
    end

    @testset "engine: selected and plain κ solves agree" begin
        pf, data = _kappa_data()
        c = data.polar_nr_cache[]
        set = data.inner_control
        rows = Int[k for k in eachindex(set.rows) if !set.pv_held[k, 1]]
        m = length(rows)
        X_p = Matrix{Float64}(undef, m, m)
        PF._plain_adjoint!(X_p, c.residual, data, set, rows, c.linSolveCache, 1)
        @test PNM.KLUWrapper.lean_active(c.linSolveCache)
        X_s = Matrix{Float64}(undef, m, m)
        PF._selected_adjoint!(
            X_s, c.residual, data, set, rows, c.linSolveCache, c.selected, 1)
        @test diag(X_s) ≈ diag(X_p) rtol = 1e-8
        f = PNM.KLUWrapper.extract_lu_factors!(c.selected.extractor, c.linSolveCache)
        @test Matrix(f.L * f.U) ≈ Matrix(c.J.Jv)[f.p, f.q]
        @test all(==(1.0), f.Rs)
        first_solve = c.selected.solve[1]
        PF._selected_adjoint!(
            X_s, c.residual, data, set, rows, c.linSolveCache, c.selected, 1)
        @test c.selected.solve[1] === first_solve
        @test c.selected.extractor.factors === f
    end

    @testset "engine: a new lean plan rebuilds the selected solve" begin
        pf, data = _kappa_data()
        c = data.polar_nr_cache[]
        set = data.inner_control
        rows = Int[k for k in eachindex(set.rows) if !set.pv_held[k, 1]]
        m = length(rows)
        X_p = Matrix{Float64}(undef, m, m)
        PF._plain_adjoint!(X_p, c.residual, data, set, rows, c.linSolveCache, 1)
        X_s = Matrix{Float64}(undef, m, m)
        PF._selected_adjoint!(
            X_s, c.residual, data, set, rows, c.linSolveCache, c.selected, 1)
        old_f = c.selected.solve[1].f
        # A new lean plan changes the factor identity: the cached solve is stale.
        slot = PF.LeanPlanSlot()
        PF._build_lean_plan!(slot, c.J.Jv, 1)
        @test slot.valid
        PNM.KLUWrapper.set_lean_plan!(c.linSolveCache, slot.plan)
        PNM.numeric_refactor!(c.linSolveCache, c.J.Jv)
        PF._selected_adjoint!(
            X_s, c.residual, data, set, rows, c.linSolveCache, c.selected, 1)
        @test c.selected.solve[1].f === c.selected.extractor.factors
        @test c.selected.solve[1].f !== old_f
        @test diag(X_s) ≈ diag(X_p) rtol = 1e-8
    end
end

@testset "inner control polar re-arm" begin
    Vm_ref = _engine_vm(_engine_fixture())
    @testset "engine: re-arm restores the start state of a Newton call" begin
        pf = _engine_pf()
        data = PF.PowerFlowData(pf, _engine_fixture())
        set = data.inner_control
        PF._refresh_u0!(set, data.controlled_devices, 1)
        set.u[:, 1] .= view(set.u0, :, 1)
        for k in eachindex(set.rows)
            set.pv_held[k, 1] = PF._hold_device_row(data, set.rows[k], 1)
        end
        set.held[:, 1] .= true
        set.release_pending[1] = true
        set.ε[1] = PF.CONTROL_EPS0
        x0 = PF.calculate_x0(data, 1)
        held, u = copy(set.held[:, 1]), copy(set.u[:, 1])
        ε, pending = set.ε[1], set.release_pending[1]
        PF._save_inner_control_start!(data, 1)
        @test PF._newton_power_flow(pf, data, 1)
        PF._rearm_inner_control!(data, 1)
        PF._write_inner_control_tail!(data, x0, 1)
        @test set.held[:, 1] == held
        @test set.u[:, 1] == u
        @test set.ε[1] == ε
        @test set.release_pending[1] == pending
        @test PF._newton_power_flow(pf, data, 1)
        @test maximum(abs, data.bus_magnitude[:, 1] .- Vm_ref) <= 1e-5
    end
end

@testset "inner control polar re-arm hold state" begin
    pf = _engine_pf()
    data = PF.PowerFlowData(pf, _engine_fixture())
    set = data.inner_control
    set.pv_held[:, 1] .= false
    set.no_authority[:, 1] .= false
    set.held[:, 1] .= true
    set.u_hold[:, 1] .= 0.25
    PF._save_inner_control_start!(data, 1)
    set.pv_held[:, 1] .= true
    set.no_authority[:, 1] .= true
    set.held[:, 1] .= false
    set.u_hold[:, 1] .= 0.75
    PF._rearm_inner_control!(data, 1)
    @test !any(view(set.pv_held, :, 1))
    @test !any(view(set.no_authority, :, 1))
    @test all(view(set.held, :, 1))
    @test all(==(0.25), view(set.u_hold, :, 1))
end

@testset "inner control polar area relax" begin
    @testset "engine: κ survives an area relax" begin
        function relax_status(device_control)
            sys = _weak_tie_three_area_fixture()
            area1 = only(
                a for a in PSY.get_components(PSY.Area, sys) if PSY.get_name(a) == "Area1"
            )
            bus4 = _add_simple_bus!(sys, 4, PSY.ACBusTypes.PQ, 230)
            PSY.set_area!(bus4, area1)
            _add_simple_load!(sys, bus4, 0.05, 0.02)
            # dVm/db is about x = 0.01, above the authority floor of the engine (0.001).
            _add_simple_line!(sys, PSY.get_bus(sys, 1), bus4, 1e-3, 1e-2)
            sa = _add_switched_shunt!(sys, 4; deadband = 0.0)
            PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
            pf = PF.ACPolarPowerFlow{PF.NewtonRaphsonACPowerFlow}(;
                net_interchange_control = true, device_control = device_control)
            data = PF.PowerFlowData(pf, sys)
            return with_logger(NullLogger()) do
                PF.solve_power_flow!(data), data
            end
        end
        ok_locked, _ = relax_status(PF.LockedControl())
        ok_engine, data = relax_status(PF.ContinuousControl())
        @test ok_engine && ok_locked
        @test !isempty(get(data.area_interchange.relaxed, 1, []))
        @test PF.control_tail_length(data) == 1
        @test !data.inner_control.pv_held[1, 1]
        @test data.inner_control.κ[1, 1] != 1.0
        @test length(data.inner_control.scratch[:, 1]) >=
              2 * size(data.bus_type, 1) + PF.control_tail_length(data)
    end
end

function _limit_pf(; device_control = PF.LockedControl(), check = true)
    return PF.ACPolarPowerFlow(;
        solution_parameters = PF.SolutionParameters(;
            check_reactive_power_limits = check,
            device_control = device_control,
        ),
    )
end

# Root check of the control rows at the final state of `data`: a free row with `y` strictly inside
# its band sits at `u0`; a moved row off its rails has `y` at the band edge that its gain `κ`
# points to. `κ` is computed again at the solved state with every row held, so a wrong stored
# sign shows as a mismatch.
function _control_root_violations(pf, data, ts::Int; tol = 1e-6)
    set = data.inner_control
    stored = PF._kkt_rows(data, ts)
    saved = (copy(set.κ), copy(set.held), copy(set.pv_held), copy(set.no_authority))
    set.held .= true
    fresh = try
        @test PF._fresh_control_kappa!(pf, data, ts)
        PF._kkt_rows(data, ts)
    finally
        set.κ .= saved[1]
        set.held .= saved[2]
        set.pv_held .= saved[3]
        set.no_authority .= saved[4]
    end
    bad = String[]
    for (s, r) in zip(stored, fresh)
        sign(s.κ) == sign(r.κ) || push!(bad, "$(r.name) κ sign")
        moved = abs(r.u - r.u0) > tol
        railed = abs(r.u - r.u_lo) <= tol || abs(r.u - r.u_hi) <= tol
        inside = r.y_lo + tol < r.y < r.y_hi - tol
        if inside && moved && !railed
            push!(bad, r.name)
        elseif moved && !railed
            up = r.u > r.u0
            edge = if (r.κ > 0.0) == up
                r.y_lo
            else
                r.y_hi
            end
            abs(r.y - edge) <= tol || push!(bad, r.name)
        end
    end
    return bad
end

@testset "inner control polar generator limits" begin
    function issue562(Y)
        sys = _make_issue562_system()
        for b in (2, 3, 6)
            set_Y_increase!(get_component(SwitchedAdmittance, sys, "cap$b"), [Y * im])
        end
        return sys
    end

    @testset "engine: issue 562 converges" begin
        # The 1.5 p.u. fixture needs the epsilon continuation of a later task; 1.0 p.u. is the
        # largest capacitor that one Newton solve reaches.
        pf = _limit_pf(; device_control = PF.ContinuousControl())
        data = PF.PowerFlowData(pf, issue562(1.0))
        @test PF.solve_power_flow!(data)
        @test PF.get_q_limit_round_count(data, 1) >= 1
    end

    @testset "engine: a Q-limit round starts at the settings of the last round" begin
        sys = _engine_fixture(; facts_bus = 3, shunt_bus = 9)
        pf = _limit_pf(; device_control = PF.ContinuousControl())
        data = PF.PowerFlowData(pf, sys)
        @test PF.solve_power_flow!(data)
        @test PF.get_q_limit_round_count(data, 1) == 2
        @test only(d.current for d in data.controlled_devices.shunts) ≈ 0.2894994811 atol =
            1e-8
        @test only(d.current for d in data.controlled_devices.facts) ≈ 0.2252536235 atol =
            1e-8
        # The gain sign check adds one refactor.
        @test PF.get_control_numeric_refactor_count(data) <= 9
        @test !isempty(PF._kkt_rows(data, 1))
        @test isempty(_control_root_violations(pf, data, 1))
    end

    @testset "engine: generators stay PV and the shunts back off" begin
        for Y in (0.6, 1.0)
            pf = _limit_pf(; device_control = PF.ContinuousControl())
            data = PF.PowerFlowData(pf, issue562(Y))
            @test PF.solve_power_flow!(data)
            for d in data.controlled_devices.shunts
                ix = d.bus_ix
                q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
                @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
                @test q_min - 1e-6 <= data.bus_reactive_power_injections[ix, 1] <=
                      q_max + 1e-6
            end
        end
    end

    @testset "engine: a release drops the numeric factor, so no repivot" begin
        data = PF.PowerFlowData(
            _limit_pf(; device_control = PF.ContinuousControl()),
            _engine_fixture(),
        )
        @test PF.solve_power_flow!(data)
        @test PF.get_q_limit_round_count(data, 1) >= 1
        @test iszero(PF.get_control_repivot_count(data))
        @test only(d.current for d in data.controlled_devices.shunts) ≈ 0.34209309005 atol =
            1e-9
    end

    @testset "ContinuousControl keeps discrete-data shunts off the grid" begin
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
        results = Dict{Any, Vector{Float64}}()
        for mode in (PF.ContinuousControl(), PF.DiscreteControl())
            data = PF.PowerFlowData(_limit_pf(; device_control = mode), deepcopy(sys))
            @test PF.solve_power_flow!(data)
            results[typeof(mode)] = [d.current for d in data.controlled_devices.shunts]
        end
        discrete = results[PF.DiscreteControl]
        @test all(lv -> any(isapprox(lv, g; atol = 1e-9) for g in 0.0:0.3:1.5), discrete)
        @test any(
            v -> !any(isapprox(v, g; atol = 1e-6) for g in 0.0:0.3:1.5),
            results[PF.ContinuousControl],
        )
    end

    @testset "engine: no devices and Q limits off" begin
        pf = _limit_pf(; device_control = PF.ContinuousControl(), check = false)
        data = PF.PowerFlowData(pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"))
        @test PF.solve_power_flow!(data)
        @test PF.get_q_limit_round_count(data, 1) == 0
    end
end

function _zero_width_voltage_bands!(sys)
    data = PF.PowerFlowData(
        PF.ACPolarPowerFlow(;
            device_control = PF.ContinuousControl(),
            correct_bustypes = true,
        ),
        sys,
    )
    for d in data.controlled_devices.voltage_taps
        m = (d.band_lo + d.band_hi) / 2
        PSY.set_controlled_voltage_limits!(PF._tap_circuit(sys, d), (min = m, max = m))
    end
    return sys
end

function _psse14_tap_system()
    sys = _psse14_controlled_tap_system()
    return _zero_width_voltage_bands!(sys)
end

@testset "inner control polar branch rows" begin
    @testset "engine: voltage and flow taps reach the band edge" begin
        # Plain Newton diverges from the 1.0 target of the PSS/E case, so it runs with trust region.
        for (label, make_sys, solver) in (
            ("PSS/E 14 taps", _psse14_tap_system, PF.TrustRegionACPowerFlow),
            (
                "flow tap",
                () -> _make_flow_tap_system(; q_band = (min = 0.30, max = 0.30)),
                PF.NewtonRaphsonACPowerFlow,
            ),
            (
                "phase shifter",
                () -> _make_phase_shifter_system(; p_band = (min = 1.0, max = 1.0)),
                PF.NewtonRaphsonACPowerFlow,
            ),
        )
            @testset "$label" begin
                sys = make_sys()
                pf = PF.ACPolarPowerFlow{solver}(;
                    device_control = PF.ContinuousControl(), correct_bustypes = true)
                data = PF.PowerFlowData(pf, sys)
                @test PF.solve_power_flow!(data)
                set = PF.get_inner_control(data)
                cd = data.controlled_devices
                n_checked = 0
                for k in eachindex(set.rows)
                    d = PF._row_device(cd, set.offsets, k)
                    row = set.rows[k]
                    u = set.u[k, 1]
                    if row.y_lo == row.y_hi && row.u_lo < u < row.u_hi
                        @test isapprox(
                            PF._measure(PF.regulated_quantity(d), d, data, 1), row.y_lo;
                            atol = 1e-6)
                        n_checked += 1
                    end
                end
                @test n_checked >= 1
                # The solved actuators on the locked system reproduce the engine state. The
                # Y-bus and arc admittances are ComplexF32, and the engine adds a Float64
                # actuator change to the Float32 base, so the agreement is at Float32 precision.
                sys_locked = make_sys()
                PF.write_device_settings!(sys_locked, data)
                data_locked = PF.PowerFlowData(
                    PF.ACPolarPowerFlow(;
                        device_control = PF.LockedControl(), correct_bustypes = true),
                    sys_locked,
                )
                @test PF.solve_power_flow!(data_locked)
                @test isapprox(
                    data.bus_magnitude, data_locked.bus_magnitude; atol = 1e-6)
                @test isapprox(data.bus_angles, data_locked.bus_angles; atol = 1e-6)
                for f in (
                    :arc_active_power_flow_from_to, :arc_reactive_power_flow_from_to,
                    :arc_active_power_flow_to_from, :arc_reactive_power_flow_to_from,
                )
                    @test isapprox(
                        getfield(data, f), getfield(data_locked, f); rtol = 1e-4,
                        atol = 1e-5)
                end
            end
        end
    end

    @testset "engine: Y-bus is not written during a solve" begin
        for make_sys in (_make_multiperiod_tap_system, _make_flow_tap_system,
            _make_phase_shifter_system)
            data = PF.PowerFlowData(
                PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl()),
                make_sys(),
            )
            PF.load_device_state!(data.controlled_devices, data, 1)
            nz0 = copy(data.power_network_matrix.data.nzval)
            @test PF.solve_power_flow!(data)
            @test data.power_network_matrix.data.nzval == nz0
        end
    end

    @testset "engine: multiperiod taps differ and each step starts from its own u0" begin
        time_steps = 3
        pf = PF.ACPolarPowerFlow{PF.NewtonRaphsonACPowerFlow}(;
            device_control = PF.ContinuousControl(), time_steps = time_steps)
        data = PF.PowerFlowData(pf, _make_multiperiod_tap_system())
        _set_multiperiod_tap_loads!(data, time_steps)
        @test PF.solve_power_flow!(data)
        @test all(data.converged)
        set = PF.get_inner_control(data)
        d = only(data.controlled_devices.voltage_taps)
        @test length(unique(round.(set.u[1, :]; digits = 6))) >= 2
        @test set.u0[1, 2] == d.initial
    end
end

function _two_facts_system()
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13; max_shunt_current = 100.0, name = "facts_a")
    _add_facts_shunt!(sys, 13; max_shunt_current = 50.0, name = "facts_b")
    return sys
end

@testset "inner control polar groups" begin
    for kernel in (PF.SmoothedBoxMCP(), PF.SemismoothBoxMCP())
        @testset "engine: two FACTS on one bus share one coordinator ($(nameof(typeof(kernel))))" begin
            data = PF.PowerFlowData(_engine_pf(; kernel = kernel), _two_facts_system())
            set = data.inner_control
            offs = set.offsets
            r1, r2 = offs.facts + 1, offs.facts + 2
            @test PF.solve_power_flow!(data)
            @test PF.control_tail_length(data) == 1
            @test set.tail_slot[r1] == set.tail_slot[r2]
            ix13 = PF.get_bus_lookup(data)[13]
            @test abs(data.bus_magnitude[ix13, 1] - 1.0) <= 1e-6
            rating1, rating2 = set.rows[r1].u_hi, set.rows[r2].u_hi
            @test set.u[r1, 1] / set.u[r2, 1] ≈ rating1 / rating2 rtol = 1e-6
            @test 0.0 <= set.ξ[1, 1] <= 1.0
            @test !iszero(set.u[r1, 1])
        end
    end

    @testset "engine: grouped FACTS keep their q_cap rail" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        for name in ("fa", "fb")
            f = _add_facts_shunt!(
                sys, 13; voltage_setpoint = 1.10, max_shunt_current = 10.0, name = name,
            )
            PSY.set_max_reactive_power!(f, 6.0u"MVA")
        end
        data = PF.PowerFlowData(_engine_pf(), sys)
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        ix13 = PF.get_bus_lookup(data)[13]
        Vt = data.bus_magnitude[ix13, 1]
        for (i, d) in enumerate(data.controlled_devices.facts)
            @test set.u[set.offsets.facts + i, 1] * Vt <= d.q_cap + 1e-6
        end
    end

    # ξ past 0 or 1 is where a saturated group backs off: its column must not be zero.
    @testset "engine: group Jacobian matches finite differences" begin
        @testset "ξ = $ξ" for ξ in (0.7, 1.05, -0.05)
            data = PF.PowerFlowData(_engine_pf(), _two_facts_system())
            set = data.inner_control
            set.held[:, 1] .= false
            set.ε[1] = 1e-3
            x0 = PF.calculate_x0(data, 1)
            slot = set.tail_offset + 1
            x0[slot] = ξ
            residual = PF.ACPowerFlowResidual(data, 1)
            J = PF.ACPowerFlowJacobian(data, residual, 1)
            h = 1e-6
            n = length(x0)
            Jfd = zeros(n, n)
            for j in 1:n
                xp = copy(x0)
                xm = copy(x0)
                xp[j] += h
                xm[j] -= h
                residual(data, xp, 1)
                Rp = copy(residual.Rv)
                residual(data, xm, 1)
                Rm = copy(residual.Rv)
                Jfd[:, j] = (Rp - Rm) / (2h)
            end
            residual(data, x0, 1)
            J(data, 1)
            @test maximum(abs.(Matrix(J.Jv) - Jfd)) / max(1.0, maximum(abs.(Jfd))) <= 1e-5
            @test any(!iszero, J.Jv[:, slot])
        end
    end

    @testset "engine: group Jacobian repeats on non-adjacent terminals" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        f = _add_facts_shunt!(sys, 13)
        PSY.set_max_reactive_power!(f, 30.0u"MVA")
        sa = _add_switched_shunt!(sys, 10; voltage_setpoint = 1.0, deadband = 0.0)
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        PSY.set_remote_regulated_bus!(sa, PSY.get_bus(sys, 13))
        data = PF.PowerFlowData(_engine_pf(), sys)
        set = data.inner_control
        set.held[:, 1] .= false
        set.ε[1] = 1e-3
        lookup = PF.get_bus_lookup(data)
        @test !(lookup[13] in data.neighbors[lookup[10]])
        x0 = PF.calculate_x0(data, 1)
        x0[set.tail_offset + 1] = 0.9
        x0[2 * lookup[13] - 1] = 1.05
        residual = PF.ACPowerFlowResidual(data, 1)
        J = PF.ACPowerFlowJacobian(data, residual, 1)
        h = 1e-6
        n = length(x0)
        Jfd = zeros(n, n)
        for j in 1:n
            xp = copy(x0)
            xm = copy(x0)
            xp[j] += h
            xm[j] -= h
            residual(data, xp, 1)
            Rp = copy(residual.Rv)
            residual(data, xm, 1)
            Rm = copy(residual.Rv)
            Jfd[:, j] = (Rp - Rm) / (2h)
        end
        residual(data, x0, 1)
        for _ in 1:3
            J(data, 1)
            @test maximum(abs.(Matrix(J.Jv) - Jfd)) / max(1.0, maximum(abs.(Jfd))) <= 1e-5
        end
    end

    @testset "engine: _group_member_actuator tiers and held members" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
        sa = PSY.get_component(PSY.SwitchedAdmittance, sys, "shunt_13")
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        data = PF.PowerFlowData(_engine_pf(), sys)
        set = data.inner_control
        rs, rf = set.offsets.shunts + 1, set.offsets.facts + 1
        grp = only(set.groups)
        @test grp.members == [rs, rf]
        @test grp.tiers == [3, 2]
        ks, kf = 1, 2
        up_f = set.rows[rf].u_hi - set.u0[rf, 1]
        up_s = set.rows[rs].u_hi - set.u0[rs, 1]
        w_f = 0.5 * up_f / (up_f + up_s)
        @test PF._group_member_actuator(grp, ks, 1.0, set, 1)[1] ≈ set.rows[rs].u_hi
        @test PF._group_member_actuator(grp, kf, 1.0, set, 1)[1] ≈ set.rows[rf].u_hi
        @test PF._group_member_actuator(grp, kf, 0.5 + w_f, set, 1)[1] ≈ set.rows[rf].u_hi
        @test PF._group_member_actuator(grp, ks, 0.5 + w_f, set, 1)[1] ≈ set.u0[rs, 1]
        for k in (ks, kf)
            @test PF._group_member_actuator(grp, k, 0.5, set, 1)[1] ≈
                  set.u0[grp.members[k], 1]
        end
        set.pv_held[rf, 1] = true
        for ξ in (0.0, 0.3, 0.5, 0.9, 1.0)
            @test PF._group_member_actuator(grp, kf, ξ, set, 1) == (set.u0[rf, 1], 0.0)
        end
        @test PF._group_member_actuator(grp, ks, 1.0, set, 1)[1] ≈ set.rows[rs].u_hi
    end

    @testset "engine: the last tier continues past the ends of ξ" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 13; voltage_setpoint = 1.0, deadband = 0.0)
        sa = PSY.get_component(PSY.SwitchedAdmittance, sys, "shunt_13")
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        data = PF.PowerFlowData(_engine_pf(), sys)
        set = data.inner_control
        rs, rf = set.offsets.shunts + 1, set.offsets.facts + 1
        grp = only(set.groups)
        ks, kf = 1, 2
        up_f = set.rows[rf].u_hi - set.u0[rf, 1]
        up_s = set.rows[rs].u_hi - set.u0[rs, 1]
        # The shunt tier moves last: its segment ends at ξ = 1 and continues with its slope.
        slope_s = up_s / (0.5 * up_s / (up_f + up_s))
        u_s, du_s = PF._group_member_actuator(grp, ks, 1.0, set, 1)
        @test u_s ≈ set.rows[rs].u_hi
        @test du_s ≈ slope_s
        u_s, du_s = PF._group_member_actuator(grp, ks, 1.05, set, 1)
        @test u_s ≈ set.rows[rs].u_hi + 0.05 * slope_s
        @test du_s ≈ slope_s
        # The FACTS tier ends before ξ = 1, so it stays at its rail.
        u_f, du_f = PF._group_member_actuator(grp, kf, 1.05, set, 1)
        @test u_f ≈ set.rows[rf].u_hi
        @test iszero(du_f)
        for k in (ks, kf)
            u_end, du_end = PF._group_member_actuator(grp, k, 0.0, set, 1)
            u_past, du_past = PF._group_member_actuator(grp, k, -0.05, set, 1)
            @test du_past ≈ du_end
            @test u_past ≈ u_end - 0.05 * du_end
        end
        @test any(k -> !iszero(PF._group_member_actuator(grp, k, 0.0, set, 1)[2]), (ks, kf))
    end

    @testset "engine: a tap that shares a band with a shunt is held" begin
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_control_tap!(sys, PSY.get_bus(sys, 13), PSY.get_bus(sys, 14))
        data0 = PF.PowerFlowData(_engine_pf(), sys)
        r_tap = 1
        PSY.set_controlled_voltage_limits!(
            PF._tap_circuit(sys, only(data0.controlled_devices.voltage_taps)),
            (min = 1.04, max = 1.04),
        )
        reg = data0.inner_control.rows[r_tap].regulated_ix
        bus_number = PF.get_bus_axis(data0)[reg]
        sa = _add_switched_shunt!(
            sys, bus_number; voltage_setpoint = 1.04, deadband = 0.0,
            mvar_per_step = 5.0)
        PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
        data = PF.PowerFlowData(_engine_pf(), sys)
        set = data.inner_control
        r_shunt = set.offsets.shunts + 1
        @test set.conflict_held[r_tap]
        @test set.tail_slot[r_tap] != set.tail_slot[r_shunt]
        @test PF.solve_power_flow!(data)
        @test abs(set.u[r_tap, 1] - set.u0[r_tap, 1]) <= 1e-10
        @test abs(data.bus_magnitude[reg, 1] - set.rows[r_tap].y_lo) <= 1e-6
    end
end

# Central finite-difference slope dVm/dtap of the regulated bus of voltage-tap row `k`, from two
# locked-control solves at the solved tap.
function _tap_fd_slope(sys, data, k)
    d = PF._row_device(data.controlled_devices, data.inner_control.offsets, k)
    u = data.inner_control.u[k, 1]
    h = 1e-4
    vm = Float64[]
    for t in (u - h, u + h)
        s = deepcopy(sys)
        PSY.set_tap!(PF._tap_circuit(s, d), t)
        ld = PF.PowerFlowData(
            PF.ACPolarPowerFlow(;
                correct_bustypes = true,
                device_control = PF.LockedControl(),
            ),
            s,
        )
        @test PF.solve_power_flow!(ld; tol = 1e-10)
        push!(vm, ld.bus_magnitude[data.inner_control.rows[k].regulated_ix, 1])
    end
    return (vm[2] - vm[1]) / 2h
end

@testset "control residual at the final state" begin
    @testset "KKT: a converged engine case is certified and a moved voltage is caught" begin
        pf = PF.ACPolarPowerFlow{PF.TrustRegionACPowerFlow}(;
            device_control = PF.ContinuousControl(),
            correct_bustypes = true,
        )
        data = PF.PowerFlowData(pf, _psse14_tap_system())
        @test PF.solve_power_flow!(data; tol = 1e-8)
        set = data.inner_control
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
        edge = findall(
            k ->
                set.rows[k].u_lo < set.u[k, 1] < set.rows[k].u_hi &&
                    abs(set.u[k, 1] - set.u0[k, 1]) > 1e-6 && iszero(set.row_group[k]),
            eachindex(set.rows),
        )
        @test !isempty(edge)
        row = first(edge)
        d = PF._row_device(data.controlled_devices, set.offsets, row)
        data.bus_magnitude[set.rows[row].regulated_ix, 1] += 0.01
        v = control_residual_violations(data, 1; tol = 1e-8)
        @test d.name in v
    end

    @testset "KKT: a converged flow row at its band edge is certified" begin
        data = PF.PowerFlowData(
            _engine_pf(),
            _make_phase_shifter_system(; p_band = (min = 1.0, max = 1.0)),
        )
        @test PF.solve_power_flow!(data; tol = 1e-8)
        row = first(data.inner_control.offsets.phase_shifters .+ (1:1))
        @test abs(data.inner_control.κ[row, 1]) < 1
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
    end

    @testset "KKT: a tap with authority is certified at a rail" begin
        kappas = Float64[]
        fd_slopes = Float64[]
        held = Bool[]
        for (make_sys, solver) in (
            (_make_primary_controlled_tap_system, PF.NewtonRaphsonACPowerFlow),
            (
                () -> _psse14_controlled_tap_system(),
                PF.TrustRegionACPowerFlow,
            ),
        )
            sys = deepcopy(make_sys())
            pf = PF.ACPolarPowerFlow{solver}(;
                device_control = PF.ContinuousControl(),
                correct_bustypes = true,
            )
            data0 = PF.PowerFlowData(pf, sys)
            for d in data0.controlled_devices.voltage_taps
                PSY.set_controlled_voltage_limits!(
                    PF._tap_circuit(sys, d), (min = 1.2, max = 1.2))
            end
            data = PF.PowerFlowData(pf, sys)
            @test PF.solve_power_flow!(data; tol = 1e-8)
            set = data.inner_control
            for k in 1:(set.offsets.flow_taps)
                push!(held, set.pv_held[k, 1])
                if set.pv_held[k, 1]
                    continue
                end
                at_rail = min(
                    abs(set.u[k, 1] - set.rows[k].u_lo),
                    abs(set.u[k, 1] - set.rows[k].u_hi),
                )
                @test at_rail <= 1e-8
                push!(kappas, set.κ[k, 1])
                push!(fd_slopes, _tap_fd_slope(sys, data, k))
            end
            # A tap without authority stays held; the KKT check reports it.
            held_names = [
                PF._control_device_name(data.controlled_devices, set, k) for
                k in 1:(set.offsets.flow_taps) if set.pv_held[k, 1]
            ]
            @test issubset(control_residual_violations(data, 1; tol = 1e-8), held_names)
        end
        @test all(<(0.0), kappas)
        @test sign.(kappas) == sign.(fd_slopes)
        # The primary-controlled tap has no first-order authority over its bus: it stays held.
        @test held == [true, false]
    end

    @testset "engine: ε-continuation converges from the restored state" begin
        # Fixture: load scale 1.4, FACTS at bus 13, switched shunt at bus 14 (default sizes).
        # With a cap of 4 iterations the solve and every continuation stage fail. The
        # continuation does not rescue a solve that fails under a tight cap.
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 13)
        _add_switched_shunt!(sys, 14)
        pf = PF.ACPolarPowerFlow(;
            device_control = PF.ContinuousControl(),
            solution_parameters = PF.SolutionParameters(;
                control_kernel = PF.SemismoothBoxMCP(),
            ),
        )
        data = PF.PowerFlowData(pf, sys)
        pre = PF._snapshot_state(data, 1)
        failed = Ref(true)
        @test_logs (:error, r"ε-continuation failed") match_mode = :any min_level =
            Logging.Error (failed[] = PF.solve_power_flow!(data; maxIterations = 4))
        @test !failed[]
        # A failed continuation leaves the hold start, not a κ-refreshed mid-iterate value.
        @test data.inner_control.u[:, 1] == data.inner_control.u0[:, 1]
        @test data.inner_control.u_hold[:, 1] == data.inner_control.u0[:, 1]
        @test !all(view(data.inner_control.pv_held, :, 1))
        @test PF._control_epsilon_continuation!(pf, data, 1, pre)
        @test data.inner_control.epsilon_continuations[1] == 2
        @test !data.inner_control.ε_fixed[1]
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
    end

    @testset "engine: a solve that fails plain is rescued by the ε-continuation, $(nameof(typeof(kernel)))" for kernel in
                                                                                                                (
        PF.SmoothedBoxMCP(),
        PF.SemismoothBoxMCP(),
    )
        # Fixture: load scale 1.4, FACTS at bus 13, switched shunt at bus 14. A cap of 5
        # iterations is too tight for the plain solve; the continuation stages start warm.
        function rescued(max_iter)
            sys = _make_ieee14_scaled_load_system(1.4)
            _add_facts_shunt!(sys, 13)
            _add_switched_shunt!(sys, 14)
            data = PF.PowerFlowData(_engine_pf(; kernel = kernel), sys)
            ok = with_logger(NullLogger()) do
                PF.solve_power_flow!(data; maxIterations = max_iter)
            end
            return ok, data
        end
        ok, data = rescued(5)
        set = data.inner_control
        @test ok
        @test set.epsilon_continuations[1] == 1
        @test !set.ε_fixed[1]
        @test iszero(set.ε[1])
        for (k, row) in enumerate(set.rows)
            @test row.u_lo - 1e-9 <= set.u[k, 1] <= row.u_hi + 1e-9
        end
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
        # A solve with a loose cap needs no continuation and reaches the same state.
        ok_ref, ref = rescued(50)
        @test ok_ref
        @test iszero(ref.inner_control.epsilon_continuations[1])
        @test data.bus_magnitude ≈ ref.bus_magnitude atol = 1e-6
        @test data.bus_angles ≈ ref.bus_angles atol = 1e-6
        @test set.u[:, 1] ≈ ref.inner_control.u[:, 1] atol = 1e-6
    end

    @testset "engine: ε-continuation start resets the group coordinator" begin
        data = PF.PowerFlowData(_engine_pf(), _two_facts_system())
        set = data.inner_control
        @test !isempty(set.groups)
        pre = PF._snapshot_state(data, 1)
        set.ξ[:, 1] .= 7.0
        PF._reset_control_start!(data, 1, pre)
        @test all(==(0.5), view(set.ξ, :, 1))
    end

    @testset "engine: ε-continuation start re-holds the rows and clears the latches" begin
        data = PF.PowerFlowData(_engine_pf(), _two_facts_system())
        set = data.inner_control
        pre = PF._snapshot_state(data, 1)
        set.held[:, 1] .= false
        set.latched[:, 1] .= true
        set.release_pending[1] = false
        PF._reset_control_start!(data, 1, pre)
        @test all(view(set.held, :, 1))
        @test !any(view(set.latched, :, 1))
        @test set.release_pending[1]
        # A failed solve after the release leaves that state; the continuation must recover.
        set.held[:, 1] .= false
        set.latched[:, 1] .= true
        set.release_pending[1] = false
        @test PF._control_epsilon_continuation!(_engine_pf(), data, 1, pre)
        @test !set.release_pending[1]
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
    end

    @testset "engine: ε-continuation releases the rows after stages that take no step" begin
        pf = _engine_pf()
        sys = _make_ieee14_scaled_load_system(1.4)
        _add_facts_shunt!(sys, 3)
        _add_switched_shunt!(sys, 9)
        data = PF.PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        set = data.inner_control
        # Held at the solved values, every stage converges with 0 iterations.
        set.u_hold[:, 1] .= set.u[:, 1]
        pre = PF._snapshot_state(data, 1)
        PF._reset_control_start!(data, 1, pre)
        set.ε[1] = 1e-2
        set.ε_fixed[1] = true
        @test PF._newton_power_flow(pf, data, 1)
        @test set.release_pending[1]
        set.ε_fixed[1] = false
        @test PF._control_epsilon_continuation!(pf, data, 1, pre)
        @test !set.release_pending[1]
        @test view(set.held, :, 1) == view(set.pv_held, :, 1)
        @test isempty(control_residual_violations(data, 1; tol = 1e-8))
    end

    @testset "engine: ε-continuation start recomputes pv_held and clears no_authority" begin
        data = PF.PowerFlowData(_engine_pf(), _two_facts_system())
        set = data.inner_control
        pre = PF._snapshot_state(data, 1)
        expected = [
            PF._hold_device_row(data, set.rows[k], 1) || set.conflict_held[k] for
            k in eachindex(set.rows)
        ]
        set.pv_held[:, 1] .= .!expected
        set.no_authority[:, 1] .= true
        PF._reset_control_start!(data, 1, pre)
        @test view(set.pv_held, :, 1) == expected
        @test !any(view(set.no_authority, :, 1))
    end
end

@testset "inner control polar no authority" begin
    @testset "engine: rows with no authority over a bolted bus stay held" begin
        data = PF.PowerFlowData(
            PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl()),
            build_lcc_control_system(),
        )
        @test PF.solve_power_flow!(data)
        set = data.inner_control
        @test all(view(set.pv_held, :, 1))
        @test view(set.u, :, 1) == view(set.u_hold, :, 1)
    end
end

PF._control_step_ok(::Val{:ok}, _) = true

@testset "inner control polar refresh keeps structural hold" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13)
    sa = _add_switched_shunt!(sys, 10; voltage_setpoint = 1.0, deadband = 0.0)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    PSY.set_remote_regulated_bus!(sa, PSY.get_bus(sys, 13))
    data = PF.PowerFlowData(_engine_pf(), sys)
    set = data.inner_control
    lookup = PF.get_bus_lookup(data)
    data.bus_type[lookup[10], 1] = PSY.ACBusTypes.PV
    pinned = [PF._hold_device_row(data, row, 1) for row in set.rows]
    @test any(pinned) && !all(pinned)
    set.pv_held[:, 1] .= pinned
    PF._hold_without_authority!(data, set, findfirst(!, pinned), 0.0, 1)
    @test all(view(set.no_authority, :, 1))
    @test PF._try_refresh_kappa!(
        data, (; Rv = zeros(1)), nothing, Val(:ok), PF.calculate_x0(data, 1), 1,
    )
    @test !any(view(set.no_authority, :, 1))
    @test collect(view(set.pv_held, :, 1)) == pinned
end

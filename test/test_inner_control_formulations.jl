function _form_fixture(; facts_bus = 14, shunt_bus = 9)
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, facts_bus)
    sa = _add_switched_shunt!(sys, shunt_bus; voltage_setpoint = 1.03, deadband = 0.0)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    return sys
end

function _form_two_facts_system()
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 13; max_shunt_current = 100.0, name = "facts_a")
    _add_facts_shunt!(sys, 13; max_shunt_current = 50.0, name = "facts_b")
    return sys
end

# A shunt at bus 10 regulates bus 13, which is not adjacent: the group rows share a coordinator
# and the terminals of its members have no Y-bus entry.
function _form_split_group_system()
    sys = _make_ieee14_scaled_load_system(1.4)
    f = _add_facts_shunt!(sys, 13)
    PSY.set_max_reactive_power!(f, 30.0u"MVA")
    sa = _add_switched_shunt!(sys, 10; voltage_setpoint = 1.0, deadband = 0.0)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    PSY.set_remote_regulated_bus!(sa, PSY.get_bus(sys, 13))
    return sys
end

function _form_generator_tap_system()
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_control_tap!(sys, PSY.get_bus(sys, 6), PSY.get_bus(sys, 12))
    return sys
end

function _form_issue562_system()
    sys = _make_issue562_system()
    for b in (2, 3, 6)
        set_Y_increase!(get_component(SwitchedAdmittance, sys, "cap$b"), [1.0im])
    end
    return sys
end

function _form_psse14_tap_system()
    sys = deepcopy(
        PSB.build_system(PSB.PSSEParsingTestSystems, "psse_14_tap_correction_test_system"),
    )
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

function _form_pf(
    F;
    solver = PF.NewtonRaphsonACPowerFlow,
    kernel = PF.SmoothedBoxMCP(),
    check = false,
    kwargs...,
)
    return F{solver}(;
        device_control = PF.ContinuousControl(),
        solution_parameters = PF.SolutionParameters(;
            control_kernel = kernel,
            check_reactive_power_limits = check,
        ),
        kwargs...,
    )
end

# Residual, Jacobian and a central-difference Jacobian at `x0`; returns the scaled maximum error.
function _form_fd_error(data, x0, ts, ::Type{R}, ::Type{J}) where {R, J}
    residual = R(data, ts)
    residual(data, x0, ts)
    jac = J(data, residual, ts)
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
    jac(data, ts)
    return maximum(abs.(Matrix(jac.Jv) - Jfd)) / max(1.0, maximum(abs.(Jfd)))
end

@testset "inner control rectangular Jacobian" begin
    @testset "engine: rect and mixed Jacobian match finite differences" begin
        cases = (
            ("FACTS and shunt", _form_fixture),
            ("two FACTS group", _form_two_facts_system),
            ("non-adjacent group", _form_split_group_system),
            ("voltage tap", _make_multiperiod_tap_system),
            ("tap at a generator bus", _form_generator_tap_system),
            ("flow tap", _make_flow_tap_system),
            ("phase shifter", _make_phase_shifter_system),
        )
        formulations = (
            (
                PF.ACRectangularPowerFlow,
                PF.ACRectangularCIResidual,
                PF.ACRectangularCIJacobian,
            ),
            (PF.ACMixedPowerFlow, PF.ACMixedCPBResidual, PF.ACMixedCPBJacobian),
        )
        for (label, make_sys) in cases,
            kernel in (PF.SmoothedBoxMCP(), PF.SemismoothBoxMCP()),
            (F, R, J) in formulations

            data = PF.PowerFlowData(_form_pf(F; kernel = kernel), make_sys())
            set = PF.get_inner_control(data)
            @test !isempty(set.rows)
            set.ε[1] = 1e-4
            Random.seed!(11)
            x0 = PF.calculate_x0(data, 1)
            x0 .+= 1e-3 .* randn(length(x0))
            if label == "two FACTS group" || label == "non-adjacent group"
                x0[set.tail_offset + 1] = 0.7
            end
            @testset "$label, $(nameof(F)), $(typeof(kernel))" begin
                @test _form_fd_error(data, x0, 1, R, J) <= 1e-6
                set.held[:, 1] .= true
                @test _form_fd_error(data, x0, 1, R, J) <= 1e-6
            end
        end
    end

    @testset "engine: group Jacobian repeats on non-adjacent terminals" begin
        data = PF.PowerFlowData(
            _form_pf(PF.ACRectangularPowerFlow), _form_split_group_system(),
        )
        set = data.inner_control
        set.held[:, 1] .= false
        set.ε[1] = 1e-3
        lookup = PF.get_bus_lookup(data)
        @test !(lookup[13] in data.neighbors[lookup[10]])
        x0 = PF.calculate_x0(data, 1)
        x0[set.tail_offset + 1] = 0.9
        residual = PF.ACRectangularCIResidual(data, 1)
        residual(data, x0, 1)
        J = PF.ACRectangularCIJacobian(data, residual, 1)
        J(data, 1)
        first_values = copy(J.Jv.nzval)
        for _ in 1:3
            J(data, 1)
            @test J.Jv.nzval == first_values
        end
    end

    @testset "engine: the engine off leaves the control entries empty" begin
        data = PF.PowerFlowData(
            PF.ACRectangularPowerFlow(; device_control = PF.LockedControl()),
            _form_fixture(),
        )
        residual = PF.ACRectangularCIResidual(data, 1)
        x0 = Vector{Float64}(undef, length(residual.Rv))
        PF.rect_initial_state!(x0, data, residual.bus_state_offset, 1)
        residual(data, x0, 1)
        J = PF.ACRectangularCIJacobian(data, residual, 1)
        @test isempty(J.control_nz)
        @test PF.control_tail_length(data) == 0
        mixed = PF.PowerFlowData(
            PF.ACMixedPowerFlow(; device_control = PF.LockedControl()), _form_fixture(),
        )
        mresidual = PF.ACMixedCPBResidual(mixed, 1)
        mx0 = Vector{Float64}(undef, length(mresidual.Rv))
        PF.mixed_initial_state!(mx0, mixed, mresidual.bus_state_offset, 1)
        mresidual(mixed, mx0, 1)
        @test isempty(PF.ACMixedCPBJacobian(mixed, mresidual, 1).control_nz)
    end
end

@testset "inner control rectangular engine solve" begin
    cases = (
        ("FACTS and shunt", _form_fixture, PF.NewtonRaphsonACPowerFlow, false),
        ("two FACTS group", _form_two_facts_system, PF.NewtonRaphsonACPowerFlow, false),
        ("issue 562", _form_issue562_system, PF.NewtonRaphsonACPowerFlow, true),
        ("PSS/E 14 taps", _form_psse14_tap_system, PF.TrustRegionACPowerFlow, false),
        (
            "tap at a generator bus",
            _form_generator_tap_system,
            PF.NewtonRaphsonACPowerFlow,
            true,
        ),
        (
            "flow tap",
            () -> _make_flow_tap_system(; q_band = (min = 0.30, max = 0.30)),
            PF.NewtonRaphsonACPowerFlow,
            false,
        ),
        (
            "phase shifter",
            () -> _make_phase_shifter_system(; p_band = (min = 1.0, max = 1.0)),
            PF.NewtonRaphsonACPowerFlow,
            false,
        ),
    )
    @testset "engine parity: rect and mixed vs polar" begin
        for (label, make_sys, solver, check) in cases,
            F in (PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)

            @testset "$label, $(nameof(F)), $(nameof(solver))" begin
                kw = (; correct_bustypes = true)
                polar = PF.PowerFlowData(
                    _form_pf(PF.ACPolarPowerFlow; solver, check, kw...), make_sys(),
                )
                rect = PF.PowerFlowData(
                    _form_pf(F; solver, check, kw...),
                    make_sys(),
                )
                @test PF.control_tail_length(rect) == PF.control_tail_length(polar) > 0
                # TR with the control rows needs 35 to 94 iterations here; the default cap is 50.
                @test PF.solve_power_flow!(polar; maxIterations = 200)
                @test PF.solve_power_flow!(rect; maxIterations = 200)
                Vm_polar = polar.bus_magnitude[:, 1]
                Vm_rect = rect.bus_magnitude[:, 1]
                @test maximum(abs, Vm_rect .- Vm_polar) <= 1e-6
                u_polar = polar.inner_control.u[:, 1]
                u_rect = rect.inner_control.u[:, 1]
                @test maximum(abs, u_rect .- u_polar) <= 1e-6
            end
        end
    end

    @testset "engine: PV and REF reactive power match polar" begin
        for make_sys in (_form_generator_tap_system, _form_fixture),
            F in (PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)

            kw = (; correct_bustypes = true)
            polar = PF.PowerFlowData(_form_pf(PF.ACPolarPowerFlow; kw...), make_sys())
            other = PF.PowerFlowData(_form_pf(F; kw...), make_sys())
            @test PF.solve_power_flow!(polar; maxIterations = 200)
            @test PF.solve_power_flow!(other; maxIterations = 200)
            @test maximum(
                abs,
                other.bus_reactive_power_injections[:, 1] .-
                polar.bus_reactive_power_injections[:, 1],
            ) <= 1e-6
            @test maximum(
                abs,
                other.bus_active_power_injections[:, 1] .-
                polar.bus_active_power_injections[:, 1],
            ) <= 1e-6
        end
    end

    @testset "engine: TR matches NR on the rectangular formulation" begin
        nr = PF.PowerFlowData(_form_pf(PF.ACRectangularPowerFlow), _form_fixture())
        tr = PF.PowerFlowData(
            _form_pf(PF.ACRectangularPowerFlow; solver = PF.TrustRegionACPowerFlow),
            _form_fixture(),
        )
        @test PF.solve_power_flow!(nr)
        @test PF.solve_power_flow!(tr)
        @test maximum(abs, nr.bus_magnitude[:, 1] .- tr.bus_magnitude[:, 1]) <= 1e-6
    end

    @testset "engine: TR matches NR on the mixed formulation" begin
        nr = PF.PowerFlowData(_form_pf(PF.ACMixedPowerFlow), _form_fixture())
        tr = PF.PowerFlowData(
            _form_pf(PF.ACMixedPowerFlow; solver = PF.TrustRegionACPowerFlow),
            _form_fixture(),
        )
        @test PF.solve_power_flow!(nr)
        @test PF.solve_power_flow!(tr)
        @test maximum(abs, nr.bus_magnitude[:, 1] .- tr.bus_magnitude[:, 1]) <= 1e-6
    end

    @testset "engine: the control tail reads its own period, $(nameof(F))" for (
        F, R, fill!,
    ) in (
        (PF.ACRectangularPowerFlow, PF.ACRectangularCIResidual, PF._rect_fill_state!),
        (PF.ACMixedPowerFlow, PF.ACMixedCPBResidual, PF._mixed_fill_state!),
    )
        for make_sys in (_make_multiperiod_tap_system, _form_two_facts_system)
            data = PF.PowerFlowData(_form_pf(F; time_steps = 2), make_sys())
            set = data.inner_control
            residual = R(data, 1)
            set.u[:, 1] .= set.u0[:, 1] .+ 0.01
            set.u[:, 2] .= set.u0[:, 2] .+ 0.02
            set.ξ[:, 1] .= 0.3
            set.ξ[:, 2] .= 0.6
            x = zeros(length(residual.Rv))
            fill!(x, data, residual.bus_state_offset, 2, 1)
            for row in eachindex(set.rows)
                g = set.row_group[row]
                slot = set.tail_offset + set.tail_slot[row]
                if iszero(g)
                    @test x[slot] == set.u[row, 2]
                elseif row == first(set.groups[g].members)
                    @test x[slot] == set.ξ[g, 2]
                end
            end
        end
    end
end

function _form_dydu(data, pf, row)
    set = data.inner_control
    set.held[:, 1] .= true
    residual, J = PF._sensitivity_residual_jacobian(pf, data, 1)
    F = lu(SparseMatrixCSC{Float64, Int}(J.Jv))
    e = zeros(size(J.Jv, 1))
    e[set.tail_offset + set.tail_slot[row]] = 1.0
    return PF._row_dydu(residual, data, set, row, F \ e, 1)
end

@testset "inner control rectangular dydu" begin
    @testset "engine: rect and mixed dydu match polar dydu" begin
        for F in (PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow),
            (label, make_sys) in (
                ("flow tap", _make_flow_tap_system),
                ("phase shifter", _make_phase_shifter_system),
                ("FACTS and shunt", _form_fixture),
            )

            @testset "$label, $(nameof(F))" begin
                pf_polar = _form_pf(PF.ACPolarPowerFlow)
                pf_rect = _form_pf(F)
                polar = PF.PowerFlowData(pf_polar, make_sys())
                rect = PF.PowerFlowData(pf_rect, make_sys())
                @test PF.solve_power_flow!(polar)
                @test PF.solve_power_flow!(rect)
                for row in eachindex(polar.inner_control.rows)
                    dp = _form_dydu(polar, pf_polar, row)
                    dr = _form_dydu(rect, pf_rect, row)
                    if iszero(dp)
                        @test iszero(dr)
                    else
                        @test isapprox(dr, dp; rtol = 1e-6)
                    end
                end
            end
        end
    end
end

@testset "inner control Levenberg-Marquardt" begin
    @testset "engine: NR, TR and LM agree" begin
        for (label, make_sys) in (
            ("FACTS and shunt", _form_fixture),
            ("issue 562", _form_issue562_system),
        )
            @testset "$label" begin
                solvers = (
                    PF.NewtonRaphsonACPowerFlow,
                    PF.TrustRegionACPowerFlow,
                    PF.LevenbergMarquardtACPowerFlow,
                )
                datas = [
                    PF.PowerFlowData(
                        _form_pf(PF.ACPolarPowerFlow; solver, check = true),
                        make_sys(),
                    ) for solver in solvers
                ]
                oks = [PF.solve_power_flow!(data) for data in datas]
                data_nr, data_tr, data_lm = datas
                Vm_nr = data_nr.bus_magnitude[:, 1]
                Vm_tr = data_tr.bus_magnitude[:, 1]
                Vm_lm = data_lm.bus_magnitude[:, 1]
                @test all(oks)
                @test maximum(abs, Vm_lm .- Vm_nr) <= 1e-6
                @test maximum(abs, Vm_tr .- Vm_nr) <= 1e-6
                @test sign.(data_lm.inner_control.κ[:, 1]) ==
                      sign.(data_nr.inner_control.κ[:, 1])
            end
        end
    end

    @testset "LM with discrete control is rejected" begin
        @test_throws ArgumentError PF.ACPolarPowerFlow{PF.LevenbergMarquardtACPowerFlow}(;
            device_control = PF.DiscreteControl(),
        )
    end
end

function _band_target_system(setpoint::Float64, deadband::Float64)
    sys = _make_ieee14_scaled_load_system(1.4)
    sa = _add_switched_shunt!(sys, 9; voltage_setpoint = setpoint, deadband = deadband)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    return sys
end

function _band_target_solve(F, target, sys)
    pf = F{PF.NewtonRaphsonACPowerFlow}(;
        device_control = PF.ContinuousControl(),
        solution_parameters = PF.SolutionParameters(; band_target = target),
    )
    data = PF.PowerFlowData(pf, sys)
    @test PF.get_band_target(pf) === target
    @test data.inner_control.band_target === target
    @test PF.solve_power_flow!(data)
    return data, data.bus_magnitude[PF.get_bus_lookup(data)[9], 1]
end

@testset "deadband target option" begin
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
        @testset "$(nameof(F))" begin
            # The voltage starts at 1.0145, below the band [1.03, 1.07].
            _, v_edge =
                _band_target_solve(F, PF.BandEdge(), _band_target_system(1.05, 0.02))
            data_mid, v_mid =
                _band_target_solve(F, PF.BandMidpoint(), _band_target_system(1.05, 0.02))
            @test abs(v_edge - 1.03) <= 1e-6
            @test abs(v_mid - 1.05) <= 1e-6
            @test all(data_mid.inner_control.latched[:, 1])

            # The voltage starts in the band [0.95, 1.05]: both targets hold `u0`.
            for target in (PF.BandEdge(), PF.BandMidpoint())
                data, v = _band_target_solve(F, target, _band_target_system(1.0, 0.05))
                set = data.inner_control
                @test set.u[:, 1] == set.u0[:, 1]
                @test !any(set.latched[:, 1])
                @test 0.95 <= v <= 1.05
            end
        end
    end
end

# κ of the first release (the Newton hook) against κ recomputed at the state of that factor.
function _form_release_kappa(F, make_sys)
    pf = _form_pf(F)
    data = PF.PowerFlowData(pf, make_sys())
    @test PF._solve_with_inner_control!(pf, data, 1)
    set = data.inner_control
    fresh = PF.PowerFlowData(pf, make_sys())
    residual, _ = PF._sensitivity_residual_jacobian(pf, fresh, 1)
    x0 = set.x_factor[1]
    for i in axes(fresh.bus_type, 1)
        if fresh.bus_type[i, 1] != PSY.ACBusTypes.REF
            off = PF._state_offset(residual, i)
            fresh.bus_magnitude[i, 1] = hypot(x0[off], x0[off + 1])
            fresh.bus_angles[i, 1] = atan(x0[off + 1], x0[off])
        end
    end
    fset = fresh.inner_control
    fset.held[:, 1] .= true
    fset.pv_held[:, 1] .= set.pv_held[:, 1]
    fset.u[:, 1] .= set.u_hold[:, 1]
    fset.ξ[:, 1] .= 0.5
    fset.ε[1] = PF.CONTROL_EPS0
    @test PF._fresh_control_kappa!(pf, fresh, 1)
    return set.κ[:, 1], fset.κ[:, 1]
end

@testset "inner control release kappa" begin
    @testset "engine: κ of the Newton hook uses the state of its factor, $(nameof(F))" for F in
                                                                                           (
        PF.ACRectangularPowerFlow,
        PF.ACMixedPowerFlow,
    )
        hook, fresh = _form_release_kappa(F, _form_fixture)
        @test !isempty(hook)
        # The hook computes κ near the solution from a factor with held rows.
        for k in eachindex(hook)
            @test isapprox(hook[k], fresh[k]; rtol = 1e-8)
        end
    end
end

@testset "engine: issue 562 capacitors back off and keep their buses PV" begin
    # Reference values: the legacy back-off solves this fixture to the same capacitor values.
    expected = Dict("cap2" => 0.765755, "cap3" => 0.246209, "cap6" => 0.16442)
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow),
        S in (PF.NewtonRaphsonACPowerFlow, PF.TrustRegionACPowerFlow)

        pf = F{S}(;
            device_control = PF.ContinuousControl(), check_reactive_power_limits = true,
        )
        data = PF.PowerFlowData(pf, _make_issue562_system())
        @test PF.solve_power_flow!(data)
        for d in data.controlled_devices.shunts
            ix = d.bus_ix
            q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
            @test d.current ≈ expected[d.name] atol = 1e-5
            @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
            @test q_min - PF.BOUNDS_TOLERANCE <=
                  data.bus_reactive_power_injections[ix, 1] <=
                  q_max + PF.BOUNDS_TOLERANCE
        end
    end
end

function _form_multikind_system()
    sys = _form_fixture()
    _add_control_tap!(sys, PSY.get_bus(sys, 6), PSY.get_bus(sys, 12))
    return sys
end

@testset "inner control multi-kind parity with Q limits" begin
    @testset "ContinuousControl: rect and mixed match polar, $(nameof(F))" for F in
                                                                               (
        PF.ACRectangularPowerFlow,
        PF.ACMixedPowerFlow,
    )
        kw = (; correct_bustypes = true)
        polar = PF.PowerFlowData(
            _form_pf(PF.ACPolarPowerFlow; check = true, kw...), _form_multikind_system(),
        )
        other = PF.PowerFlowData(
            _form_pf(F; check = true, kw...), _form_multikind_system(),
        )
        @test length(polar.controlled_devices.voltage_taps) == 1
        @test PF.control_tail_length(other) == PF.control_tail_length(polar) > 0
        @test PF.solve_power_flow!(polar; maxIterations = 200)
        @test PF.solve_power_flow!(other; maxIterations = 200)
        @test PF.get_q_limit_round_count(polar, 1) >= 2
        @test PF.get_q_limit_round_count(other, 1) == PF.get_q_limit_round_count(polar, 1)
        @test other.bus_type[:, 1] == polar.bus_type[:, 1]
        @test maximum(abs, other.bus_magnitude[:, 1] .- polar.bus_magnitude[:, 1]) <= 1e-6
        @test maximum(abs, other.bus_angles[:, 1] .- polar.bus_angles[:, 1]) <= 1e-6
        @test maximum(abs, other.inner_control.u[:, 1] .- polar.inner_control.u[:, 1]) <=
              1e-6
        @test maximum(
            abs,
            other.bus_reactive_power_injections[:, 1] .-
            polar.bus_reactive_power_injections[:, 1],
        ) <= 1e-6
        @test maximum(
            abs,
            other.arc_active_power_flow_from_to[:, 1] .-
            polar.arc_active_power_flow_from_to[:, 1],
        ) <= 1e-6
        @test isempty(control_residual_violations(other, 1; tol = 1e-6))
    end

    @testset "DiscreteControl: rect and mixed match polar, $(nameof(F))" for F in (
        PF.ACRectangularPowerFlow,
        PF.ACMixedPowerFlow,
    )
        mk(G) = PF.PowerFlowData(
            G{PF.NewtonRaphsonACPowerFlow}(;
                device_control = PF.DiscreteControl(),
                correct_bustypes = true,
                solution_parameters = PF.SolutionParameters(;
                    check_reactive_power_limits = true,
                ),
            ),
            _form_multikind_system(),
        )
        polar = mk(PF.ACPolarPowerFlow)
        other = mk(F)
        @test PF.solve_power_flow!(polar; maxIterations = 200)
        @test PF.solve_power_flow!(other; maxIterations = 200)
        @test other.bus_type[:, 1] == polar.bus_type[:, 1]
        @test maximum(abs, other.bus_magnitude[:, 1] .- polar.bus_magnitude[:, 1]) <= 1e-6
        res_polar = PF.get_controlled_device_results(polar)
        res_other = PF.get_controlled_device_results(other)
        @test !isempty(res_polar)
        @test isequal(res_other.device_name, res_polar.device_name)
        @test maximum(abs, res_other.final .- res_polar.final) <= 1e-5
    end
end

@testset "inner control Levenberg-Marquardt with branch rows" begin
    cases = (
        ("FACTS and shunt", _form_fixture, false),
        ("multi-kind, Q limits", _form_multikind_system, true),
        ("PSS/E 14 taps", _form_psse14_tap_system, false),
        ("generator tap, Q limits", _form_generator_tap_system, true),
    )
    @testset "$label, $(nameof(F))" for (label, make_sys, check) in cases,
        F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)

        kw = (; correct_bustypes = true)
        ref = PF.PowerFlowData(
            _form_pf(PF.ACPolarPowerFlow; check, kw...), make_sys(),
        )
        lm = PF.PowerFlowData(
            _form_pf(F; solver = PF.LevenbergMarquardtACPowerFlow, check, kw...),
            make_sys(),
        )
        @test PF.control_tail_length(lm) == PF.control_tail_length(ref) > 0
        @test PF.solve_power_flow!(ref; maxIterations = 200)
        # Known defect: LM with control rows on rectangular and mixed needs several hundred
        # iterations on this system, while LockedControl LM converges in 200. The rectangular
        # testset below checks the log; mixed returns false.
        slow = label == "PSS/E 14 taps" && F != PF.ACPolarPowerFlow
        logger = current_logger()
        if slow
            logger = NullLogger()
        end
        ok = with_logger(logger) do
            return PF.solve_power_flow!(lm; maxIterations = 200)
        end
        if F == PF.ACMixedPowerFlow && slow
            @test_broken ok
            @test_broken maximum(
                abs,
                lm.inner_control.u[:, 1] .- ref.inner_control.u[:, 1],
            ) <=
                         1e-5
        else
            @test ok
            @test lm.bus_type[:, 1] == ref.bus_type[:, 1]
            dVm = maximum(abs, lm.bus_magnitude[:, 1] .- ref.bus_magnitude[:, 1])
            du = maximum(abs, lm.inner_control.u[:, 1] .- ref.inner_control.u[:, 1])
            @test dVm <= 1e-5
            @test du <= 1e-5
            @test sign.(lm.inner_control.κ[:, 1]) == sign.(ref.inner_control.κ[:, 1])
        end
    end
end

# LM has no usable factor inside its loop. A failed first solve then ran the ε-continuation with
# the rows held, and the held solution counted as converged.
@testset "inner control LM continuation releases the rows, rectangular" begin
    kw = (; correct_bustypes = true)
    ref = PF.PowerFlowData(
        _form_pf(PF.ACPolarPowerFlow; kw...), _form_psse14_tap_system(),
    )
    lm = PF.PowerFlowData(
        _form_pf(
            PF.ACRectangularPowerFlow;
            solver = PF.LevenbergMarquardtACPowerFlow, kw...,
        ),
        _form_psse14_tap_system(),
    )
    @test PF.solve_power_flow!(ref; maxIterations = 200)
    @test_logs (:error, r"didn't coverge") match_mode = :any @test(
        PF.solve_power_flow!(lm; maxIterations = 200)
    )
    @test maximum(abs, lm.bus_magnitude[:, 1] .- ref.bus_magnitude[:, 1]) <= 1e-5
    @test maximum(abs, lm.inner_control.u[:, 1] .- ref.inner_control.u[:, 1]) <= 1e-5
end

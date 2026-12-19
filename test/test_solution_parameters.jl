@testset "solver_kwargs exposes solver parameters and hides the controls" begin
    kwargs = PF.solver_kwargs(SolutionParameters())
    # `maxIterations` is a static field of the returned NamedTuple; an unresolved value
    # reports the sentinel, resolved to a solver's default by the model constructor.
    @test kwargs.maxIterations == PF.UNSET_MAX_ITERATIONS
    @test kwargs.tol == PF.UNSET_TOL
    @test kwargs.validate_voltage_magnitudes == PF.DEFAULT_VALIDATE_VOLTAGES
    @test kwargs.λ_0 == PF.DEFAULT_λ_0
    @test kwargs.Δt_k == PF.DEFAULT_Δt_k

    # Network controls are read through their accessors, never splatted into a solver.
    for field in (
        :check_reactive_power_limits,
        :dc_warm_start,
        :device_control,
        :control_kernel,
        :net_interchange_control,
        :interchange_tolerance,
        :tie_definition,
        :model_dc_network,
    )
        @test !haskey(kwargs, field)
    end

    @test PF.solver_kwargs(SolutionParameters(; maxIterations = 7)).maxIterations == 7
end

@testset "SolutionParameters reaches the model and its accessors" begin
    params = SolutionParameters(;
        tol = 1e-7,
        maxIterations = 12,
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
        dc_warm_start = false,
    )
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = params)

    @test PF.get_solver_kwargs(pf).tol == 1e-7
    @test PF.get_solver_kwargs(pf).maxIterations == 12

    # DC models carry no parameters of their own, so the accessors fall back to defaults.
    @test PF.get_solution_parameters(DCPowerFlow()) == SolutionParameters()
    @test PF.get_device_control(DCPowerFlow()) === PF.LockedControl()
end

@testset "Legacy keywords still configure a model" begin
    # The named keywords remain a supported spelling and fold into the stored parameters.
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
        dc_warm_start = false,
    )
    @test PF.get_check_reactive_power_limits(pf)
    @test PF.get_device_control(pf) === PF.DiscreteControl()
    @test !PF.get_dc_warm_start(pf)

    # An explicit keyword wins over `solution_parameters`.
    pf_mixed = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(; device_control = PF.DiscreteControl()),
        device_control = PF.LockedControl(),
    )
    @test PF.get_device_control(pf_mixed) === PF.LockedControl()
end

@testset "check_reactive_power_limits overrides per call" begin
    # `_solve_with_q_limits!` must read the per-call override, not just the stored parameter.
    # c_sys14 bus 8's Q violates its limit unless the flag is honored.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    bt0 = copy(data.bus_type[:, 1])
    @test PF.solve_power_flow!(data; check_reactive_power_limits = true)
    flips = findall(data.bus_type[:, 1] .!= bt0)
    @test !isempty(flips)
    for i in flips
        bt0[i] == PSY.ACBusTypes.PV || continue
        q = data.bus_reactive_power_injections[i, 1]
        (qmin, qmax) = data.bus_reactive_power_bounds[i, 1]
        @test qmin - 1e-6 <= q <= qmax + 1e-6
    end
end

@testset "Parameter validation still runs against the solver type" begin
    # Discrete control is NR/TR/LM only.
    @test_throws ArgumentError ACPolarPowerFlow{PF.FastDecoupledACPowerFlow}(;
        solution_parameters = SolutionParameters(; device_control = PF.DiscreteControl()),
    )
    # Area interchange is polar only.
    @test_throws ArgumentError ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(; net_interchange_control = true),
    )
    # Only the two PSS/E tie definitions are valid.
    @test_throws MethodError ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(;
            net_interchange_control = true,
            tie_definition = :loads_only,
        ),
    )
    # A non-positive interchange tolerance is floored, and the model stores the floored
    # value rather than the one the caller asked for.
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(;
            net_interchange_control = true,
            interchange_tolerance = -1.0,
        ),
    )
    @test PF.get_interchange_tolerance(pf) == PF.MIN_INTERCHANGE_TOLERANCE
end

@testset "maxIterations < 1 errors loudly instead of silently non-converging" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    @test_throws ErrorException PF.solve_power_flow!(data; maxIterations = -1)
end

@testset "tol resolves to the solver default" begin
    _tol(F, S; kwargs...) =
        PF.get_solver_kwargs(
            F{S}(; solution_parameters = SolutionParameters(; kwargs...)),
        ).tol
    @test _tol(ACPolarPowerFlow, PF.FastDecoupledXB) == PF.DEFAULT_FD_TOL
    @test _tol(ACPolarPowerFlow, PF.FastDecoupledACPowerFlow) == PF.DEFAULT_FD_TOL
    @test _tol(ACPolarPowerFlow, PF.FastDecoupledFixed) == PF.DEFAULT_NR_TOL
    @test _tol(ACRectangularPowerFlow, PF.FastDecoupledACPowerFlow) == PF.DEFAULT_NR_TOL
    @test _tol(ACPolarPowerFlow, NewtonRaphsonACPowerFlow) == PF.DEFAULT_NR_TOL
    @test _tol(ACPolarPowerFlow, PF.FastDecoupledXB;
        handoff_solver = NewtonRaphsonACPowerFlow) == PF.DEFAULT_NR_TOL
    @test _tol(ACPolarPowerFlow, PF.FastDecoupledXB; tol = 1e-8) == 1e-8
end

@testset "q_limit_violation reaches the field for every formulation" begin
    @test PF.get_q_limit_violation(PF.ACPolarPowerFlow()) === PF.WarnViolation()
    @test !haskey(PF.solver_kwargs(SolutionParameters()), :q_limit_violation)
    for F in (PF.ACPolarPowerFlow, PF.ACRectangularPowerFlow, PF.ACMixedPowerFlow)
        pf = F(; q_limit_violation = PF.StrictViolation())
        @test PF.get_q_limit_violation(pf) === PF.StrictViolation()
        @test PF.get_solution_parameters(pf).q_limit_violation === PF.StrictViolation()
    end
end

@testset "solve_power_flow! rejects construction-only keywords" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PF.PowerFlowData(ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    for (k, v) in (
        :dc_warm_start => false,
        :device_control => PF.DiscreteControl(),
        :control_kernel => PF.SemismoothBoxMCP(),
        :band_target => PF.BandMidpoint(),
        :net_interchange_control => true,
        :interchange_tolerance => 1e-3,
        :tie_definition => PF.LinesOnly(),
        :model_dc_network => false,
        :n_threads => 2,
        :threads => 2,
    )
        @test_throws ArgumentError PF.solve_power_flow!(data; k => v)
    end
    @test PF.solve_power_flow!(data; q_limit_violation = PF.StrictViolation())
end

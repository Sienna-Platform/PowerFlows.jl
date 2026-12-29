const _THREADED_FIELDS = (
    :bus_magnitude, :bus_angles, :bus_type,
    :bus_active_power_injections, :bus_reactive_power_injections,
    :arc_active_power_flow_from_to, :arc_reactive_power_flow_from_to,
    :arc_active_power_flow_to_from, :arc_reactive_power_flow_to_from,
    :arc_angle_differences, :converged, :iterations,
)

# Threading refuses every backend but KLU, whatever the platform default.
_klu(n_threads = 1) = SolutionParameters(; linear_solver = "KLU", n_threads)
const _KLU = _klu()

function _threaded_data(build, time_steps, n_threads, perturb!)
    data = build(time_steps, n_threads)
    perturb!(data)
    return data
end

function _test_threads_bitwise(build, time_steps, perturb!; resolve::Bool)
    serial = _threaded_data(build, time_steps, 1, perturb!)
    @test solve_power_flow!(serial)
    resolve && @test solve_power_flow!(serial)
    for n_threads in (2, 4, 16)
        threaded = _threaded_data(build, time_steps, n_threads, perturb!)
        @test solve_power_flow!(threaded)
        resolve && @test solve_power_flow!(threaded)
        for f in _THREADED_FIELDS
            @test isequal(getfield(serial, f), getfield(threaded, f))
        end
        dc_s, dc_t = PF.get_dc_network(serial), PF.get_dc_network(threaded)
        for f in (:p_c, :q_c, :node_vdc)
            @test isequal(getfield(dc_s, f), getfield(dc_t, f))
        end
    end
end

@testset "threaded time steps equal the serial solve: c_sys14 T=24" begin
    for ACSolver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
        build = function (T, n_threads)
            sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
            return PowerFlowData(
                ACPowerFlow{ACSolver}(;
                    time_steps = T, solution_parameters = _klu(n_threads)),
                sys,
            )
        end
        # Re-solve from the converged state too: every step starts at its own solution.
        _test_threads_bitwise(build, 24, d -> prepare_ts_data!(d, 24); resolve = true)
    end
end

@testset "iterations per time step" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = 2, solution_parameters = _KLU),
        sys,
    )
    @test solve_power_flow!(data)
    @test all(>(0), PowerFlows.get_iterations(data))
    # From the converged state every step starts within tolerance.
    @test solve_power_flow!(data)
    @test all(iszero, PowerFlows.get_iterations(data))
end

@testset "threaded time steps equal the serial solve: ACTIVSg2000 T=8" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    build = function (T, n_threads)
        pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T, correct_bustypes = true,
            solution_parameters = _klu(n_threads))
        return PowerFlowData(pf, sys)
    end
    perturb! = function (data)
        for t in 1:size(data.bus_active_power_withdrawals, 2)
            data.bus_active_power_withdrawals[:, t] .*= 1.0 + 0.002 * t
            data.bus_reactive_power_withdrawals[:, t] .*= 1.0 + 0.002 * t
        end
    end
    _test_threads_bitwise(build, 8, perturb!; resolve = true)
end

# Workers share the DC network: the GA flat start must not restore other workers' columns.
@testset "threaded time steps equal the serial solve: GA flat start with VSC" begin
    build = function (T, n_threads)
        params = SolutionParameters(;
            linear_solver = "KLU", model_dc_network = true, n_threads)
        pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T, flat_start_stage = PF.FlatStartStage.GA,
            solution_parameters = params)
        return PowerFlowData(pf, _build_vsc_system())
    end
    perturb! = function (data)
        for t in 1:size(data.bus_active_power_withdrawals, 2)
            data.bus_active_power_withdrawals[:, t] .*= 1.0 + 0.02 * t
            data.bus_reactive_power_withdrawals[:, t] .*= 1.0 + 0.02 * t
        end
    end
    _test_threads_bitwise(build, 8, perturb!; resolve = false)
end

@testset "threaded time steps: time_steps subset and n_threads > steps" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf =
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = 24, solution_parameters = _KLU)
    serial = PowerFlowData(pf, sys)
    prepare_ts_data!(serial, 24)
    pf8 = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        time_steps = 24, solution_parameters = _klu(8))
    threaded = PowerFlowData(pf8, sys)
    prepare_ts_data!(threaded, 24)
    steps = [2, 5, 6, 11, 20]
    @test solve_power_flow!(serial; time_steps = steps)
    @test solve_power_flow!(threaded; time_steps = steps)
    @test isequal(serial.bus_magnitude, threaded.bus_magnitude)
    @test isequal(serial.converged, threaded.converged)
    @test count(threaded.converged) == length(steps)
end

@testset "time steps must be strictly increasing" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 2, solution_parameters = _klu(2)),
        sys,
    )
    @test_throws ArgumentError solve_power_flow!(data; time_steps = [1, 1])
    serial = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 2, solution_parameters = _KLU),
        sys,
    )
    @test_throws ArgumentError solve_power_flow!(serial; time_steps = [1, 1])
    @test_throws ArgumentError solve_power_flow!(serial; time_steps = [2, 1])
end

@testset "threaded time steps refuse a per-call non-KLU backend" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    plain = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 2, solution_parameters = _klu(2)),
        sys,
    )
    # AppleAccelerateLU resolves only on Apple. test_threaded_ac_power_flow.jl checks the
    # backend tags on every platform.
    if Sys.isapple()
        @test_throws r"requires the KLU" solve_power_flow!(
            plain; linear_solver = "AppleAccelerateLU")
    end
    @test_throws r"n_threads" solve_power_flow!(plain; threads = 2)
end

# Steps go to whichever task is free, so repeat the threaded solve: every run must equal the
# serial one, whatever order the tasks took the steps in.
@testset "threaded time steps: the step schedule never changes a result" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    function profiled(n_threads)
        pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 12, correct_bustypes = true,
            solution_parameters = _klu(n_threads))
        data = PowerFlowData(pf, sys)
        for t in 1:12
            data.bus_active_power_withdrawals[:, t] .*= 1.0 + 0.01 * cos(1.3 * t)
        end
        return data
    end
    serial = profiled(1)
    @test solve_power_flow!(serial)
    for _ in 1:5
        threaded = profiled(4)
        @test solve_power_flow!(threaded)
        for f in _THREADED_FIELDS
            @test isequal(getfield(serial, f), getfield(threaded, f))
        end
    end
end

@testset "a failed head leaves the slot open and tasks never write it" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    capped = SolutionParameters(; linear_solver = "KLU", n_threads = 4, maxIterations = 1)
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 8,
            solution_parameters = capped,
        ),
        sys,
    )
    prepare_ts_data!(data, 8)
    @test !with_logger(() -> solve_power_flow!(data), NullLogger())
    memo = data.ac_jacobian_structure_cache[]
    @test !PF._slot_tried(memo)
    @test !any(data.converged)
    # Workers ran on plain KLU.
    for s in data.worker_slots
        c = s.polar_nr_cache[]
        isnothing(c) && continue
        @test isnothing(c.order.cache)
    end
end

function _failing_first_step(sys, n_threads)
    params = SolutionParameters(; linear_solver = "KLU", n_threads = n_threads)
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 8,
            solution_parameters = params,
        ),
        sys,
    )
    prepare_ts_data!(data, 8)
    data.bus_active_power_withdrawals[:, 1] .*= 50.0
    return data
end

const _FAILING_HEAD_SYS =
    PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)

@testset "a failed head step hands the remaining steps to the tasks" begin
    data = _failing_first_step(_FAILING_HEAD_SYS, 4)
    @test !with_logger(() -> solve_power_flow!(data), NullLogger())
    @test !data.converged[1]
    @test all(data.converged[2:8])
    # The head claimed one step and it failed, so nothing built the plan.
    @test !PF._slot_tried(data.ac_jacobian_structure_cache[])
    for s in data.worker_slots
        c = s.polar_nr_cache[]
        isnothing(c) && continue
        @test isnothing(c.order.cache)
    end
    # The tasks ran on plain KLU, so they equal a serial solve on plain KLU to rounding: a
    # worker reuses its residual and factorization across its own steps only.
    serial = _failing_first_step(_FAILING_HEAD_SYS, 1)
    @test !_without_lean(() -> with_logger(() -> solve_power_flow!(serial), NullLogger()))
    @test isapprox(
        data.bus_magnitude[:, 2:8], serial.bus_magnitude[:, 2:8]; rtol = 0, atol = 1e-12)
    @test isapprox(
        data.bus_angles[:, 2:8], serial.bus_angles[:, 2:8]; rtol = 0, atol = 1e-12)
end

@testset "the next call runs the head again" begin
    data = _failing_first_step(_FAILING_HEAD_SYS, 4)
    # A failed step overwrites its injections with NaN; `prepare_ts_data!` restores only
    # the active ones.
    q1 = copy(data.bus_reactive_power_injections[:, 1])
    @test !with_logger(() -> solve_power_flow!(data), NullLogger())
    @test !PF._slot_tried(data.ac_jacobian_structure_cache[])
    # Restore the inputs of step 1 and start it from the solution of step 2.
    prepare_ts_data!(data, 8)
    data.bus_reactive_power_injections[:, 1] .= q1
    data.bus_magnitude[:, 1] .= data.bus_magnitude[:, 2]
    data.bus_angles[:, 1] .= data.bus_angles[:, 2]
    @test solve_power_flow!(data)
    @test all(data.converged)
    order = data.ac_jacobian_structure_cache[].order
    @test PF._tried(order)
    @test !isnothing(order.cache)
end

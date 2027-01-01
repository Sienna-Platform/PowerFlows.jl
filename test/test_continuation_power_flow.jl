# In the tests that use `_cpf_grow` the loading of a case is `1 + λ`: every load and every generator
# outside the reference bus grows by that factor.

const _CPF_X = 0.2

"""A source at 1.0 pu that feeds a load of 1 pu and `q_load` through a line of reactance 0.2."""
function _cpf_two_bus_system(q_load::Float64)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 1.0)
    _add_simple_load!(sys, b2, 100.0, 100.0 * q_load)
    _add_simple_line!(sys, b1, b2, 0.0, _CPF_X, 0.0)
    return sys
end

"""The same line and active load, with a generator that holds the load bus at 1.0 pu."""
function _cpf_pv_load_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230.0)
    _add_simple_source!(sys, b1)
    _add_simple_load!(sys, b2, 100.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, _CPF_X, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    return sys
end

"""Loading and load voltage at the nose of `_cpf_two_bus_system`, with `E = 1` and `P = 1`."""
function _cpf_two_bus_nose(q_load::Float64)
    φ = atan(q_load)
    return (
        loading = cos(φ) / (1 + sin(φ)) / (2 * _CPF_X),
        voltage = 1 / sqrt(2 * (1 + sin(φ))),
    )
end

_cpf_14_bus_system() = build_system(PSITestSystems, "c_sys14"; add_forecasts = false)

_cpf_model(; kwargs...) = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; kwargs...)

"""The base injections at `time_step`, without the generators of the reference bus."""
function _cpf_growth(data, time_step::Int)
    growth = PF._continuation_injections(data, time_step)
    growth.p_gen[PF.get_bus_type(data)[:, time_step] .== ACBusTypes.REF] .= 0.0
    return growth
end

"""The path of a case in which the whole load and generation grow."""
function _cpf_grow(pf, sys::System; kwargs...)
    data = PowerFlowData(pf, sys)
    path = solve_continuation_power_flow!(
        data; direction = _cpf_growth(data, 1), kwargs...)
    return data, path
end

"""Whether a plain solve converges with every load, and every generator outside the reference bus,
scaled by `loading`."""
function _cpf_plain_solve(pf, sys::System, loading::Float64)
    data = PowerFlowData(pf, sys)
    not_ref = PF.get_bus_type(data)[:, 1] .!= ACBusTypes.REF
    PF.get_bus_active_power_injections(data)[not_ref, 1] .*= loading
    PF.get_bus_active_power_withdrawals(data) .*= loading
    PF.get_bus_reactive_power_withdrawals(data) .*= loading
    return with_logger(() -> solve_power_flow!(data), NullLogger())
end

const _CPF_COLUMN_GETTERS = (
    get_bus_magnitude,
    get_bus_angles,
    PF.get_bus_active_power_injections,
    PF.get_bus_reactive_power_injections,
    PF.get_bus_active_power_withdrawals,
    PF.get_bus_reactive_power_withdrawals,
    PF.get_bus_active_power_constant_current_withdrawals,
    PF.get_bus_reactive_power_constant_impedance_withdrawals,
    PF.get_arc_active_power_flow_from_to,
    PF.get_arc_reactive_power_flow_from_to,
    PF.get_arc_active_power_flow_to_from,
    PF.get_arc_reactive_power_flow_to_from,
    PF.get_arc_angle_differences,
)
_cpf_snapshot(data) = map(get_field -> copy(get_field(data)), _CPF_COLUMN_GETTERS)

# AppleAccelerate does not repeat a solve bit for bit.
_cpf_same(a, b) = all(isapprox.(a, b; atol = 1e-12))

@testset "continuation: nose of a two-bus system" begin
    for q_load in (0.0, 0.5, -0.3)
        loading, voltage = _cpf_two_bus_nose(q_load)
        _, path = _cpf_grow(_cpf_model(), _cpf_two_bus_system(q_load))
        @test get_stop_reason(path) == :nose
        @test isapprox(1 + get_loading(get_nose(path)), loading; atol = 1e-8)
        @test isapprox(get_bus_magnitude(get_nose(path))[2], voltage; atol = 1e-8)
        @test get_nose(path) === last(get_points(path))
        @test issorted([get_loading(p) for p in get_points(path)])
    end
end

@testset "continuation: a generator holds the voltage of the load bus" begin
    # P = sin(θ) / X, so the nose is at θ = 90 degrees.
    _, path = _cpf_grow(_cpf_model(), _cpf_pv_load_system())
    @test get_stop_reason(path) == :nose
    @test isapprox(1 + get_loading(get_nose(path)), 5.0; atol = 1e-8)
    @test get_bus_magnitude(get_nose(path))[2] == 1.0
end

@testset "continuation: full curve" begin
    _, path = _cpf_grow(_cpf_model(), _cpf_two_bus_system(0.5); full_curve = true)
    @test get_stop_reason(path) == :full
    @test isapprox(
        1 + get_loading(get_nose(path)), _cpf_two_bus_nose(0.5).loading; atol = 1e-8)
    @test isapprox(get_loading(last(get_points(path))), 0.0; atol = 1e-8)
    # The base load has two solutions: V² = (1 - 2QX ± sqrt(1 - 4QX - 4P²X²)) / 2.
    root = sqrt(1 - 4 * 0.5 * _CPF_X - 4 * _CPF_X^2)
    v_high, v_low = (sqrt((1 - 2 * 0.5 * _CPF_X + s * root) / 2) for s in (1, -1))
    @test isapprox(get_bus_magnitude(first(get_points(path)))[2], v_high; atol = 1e-8)
    @test isapprox(get_bus_magnitude(last(get_points(path)))[2], v_low; atol = 1e-8)
end

@testset "continuation: nose and target of the 14-bus system" begin
    sys, pf = _cpf_14_bus_system(), _cpf_model()
    _, path = _cpf_grow(pf, sys)
    @test get_stop_reason(path) == :nose
    nose = get_loading(get_nose(path))
    @test _cpf_plain_solve(pf, sys, 1 + nose - 0.001)
    @test !_cpf_plain_solve(pf, sys, 1 + nose + 0.001)

    # Any real number is a target, and a target close to the nose is not skipped.
    for target in (1, 0.999 * nose)
        _, path = _cpf_grow(pf, sys; target)
        @test get_stop_reason(path) == :target
        @test isapprox(get_loading(last(get_points(path))), target; atol = 1e-8)
        @test !has_nose(path)
        @test_throws r"has no nose.*:target"s get_nose(path)
    end
end

"""Data of `c_sys14` with more PV buses and given injections, for one of the two cases of a step that
can reach another branch of the curve. Returns the data and the direction."""
function _cpf_two_branch_case(case::Symbol)
    if case == :high
        pv = [2, 3, 4, 5, 6, 8, 9, 11]
        v = [1.026, 1.015, 1.037, 0.992, 1.019, 0.93, 1.006, 0.982]
        p_load = [0, 305, 1326, 673, 107, 158, 0, 0, 415, 127, 49, 86, 190, 210]
        q_load = [0, 179, 267, -55, 23, 106, 0, 0, 234, 82, 25, 23, 82, 70]
        direction = (
            p_gen = [0, 0, 0, 371, 0, 0, 662, 13, 0, 570, 0, 0, 0, 190],
            p_load = [0, 132, 160, 235, 0, 0, 0, 222, 364, 0, 0, 0, 153, 0],
            q_load = [0, 16, 0, 0, 80, 0, 0, 0, 207, -4, 176, 0, 0, 0],
        )
    else
        pv = [2, 3, 6, 8, 9, 11, 14]
        v = [1.042, 0.982, 0.978, 0.983, 1.018, 0.988, 0.989]
        p_load = [0, 118, 513, 260, 41, 61, 0, 0, 161, 49, 19, 33, 74, 81]
        q_load = [0, 69, 103, -21, 9, 41, 0, 0, 90, 32, 10, 9, 32, 27]
        direction = (
            p_gen = [0, 792, 0, 0, 0, 0, 102, 774, 84, 0, 0, 0, 388, 0],
            p_load = [0, 32, 41, 156, 204, 0, 324, 0, 143, 326, 0, 202, 0, 0],
            q_load = [0, -61, 46, 0, 0, 203, 136, 56, 0, 0, 0, 0, 0, 169],
        )
    end
    data = PowerFlowData(_cpf_model(), _cpf_14_bus_system())
    data.start_bus_type[pv] .= ACBusTypes.PV
    PF.get_bus_type(data)[pv, 1] .= ACBusTypes.PV
    get_bus_magnitude(data)[pv, 1] .= v
    PF.get_bus_voltage_setpoint(data)[pv, 1] .= v
    PF.get_bus_active_power_withdrawals(data)[:, 1] .= p_load ./ 1000
    PF.get_bus_reactive_power_withdrawals(data)[:, 1] .= q_load ./ 1000
    return data, map(values -> values ./ 1000, direction)
end

@testset "continuation: a long step stays on its branch" begin
    # A path with other equations and very small steps gives these values within 1e-4.
    for (case, step, max_step, loading) in
        ((:high, 0.1, 0.5, 13.050408), (:low, 1.0, 1.0, 4.975918))
        data, direction = _cpf_two_branch_case(case)
        path = solve_continuation_power_flow!(data; direction, step, max_step)
        @test get_stop_reason(path) == :nose
        @test isapprox(get_loading(get_nose(path)), loading; atol = 1e-6)
    end
end

@testset "continuation: the default min_step reaches a sharp nose" begin
    # A direction 1000 times smaller makes the turn at the nose shorter compared with the steps, as
    # many more buses do. The smaller `tol` keeps the error of the points below that turn.
    scale = 1000
    data, direction = _cpf_two_branch_case(:high)
    path = solve_continuation_power_flow!(
        data; direction = map(values -> values ./ scale, direction),
        step = 0.1 * scale, max_step = 0.5 * scale, tol = 1e-11)
    @test get_stop_reason(path) == :nose
    @test isapprox(get_loading(last(get_points(path))) / scale, 13.050408; atol = 1e-6)
end

@testset "continuation: direction chosen by the caller" begin
    sys = _cpf_two_bus_system(0.0)
    # The load grows by 2 pu for a unit of λ, so the nose at 2.5 pu is at λ = 0.75.
    direction = (p_gen = [0.0, 0.0], p_load = [0.0, 2.0], q_load = [0.0, 0.0])
    _, path = _cpf_grow(_cpf_model(), sys; direction)
    @test isapprox(get_loading(get_nose(path)), 0.75; atol = 1e-8)
    # Generation at the load bus that grows at the same rate as the load cancels it in part.
    direction = (p_gen = [0.0, 1.0], p_load = [0.0, 2.0], q_load = [0.0, 0.0])
    _, path = _cpf_grow(_cpf_model(), sys; direction)
    @test isapprox(get_loading(get_nose(path)), 1.5; atol = 1e-8)

    for bad in (
        (p_gen = [0.0, 0.0], p_load = [0.0, 2.0]),
        (p_gen = [0.0], p_load = [0.0, 2.0], q_load = [0.0, 0.0]),
        (p_gen = [0.0, 0.0], p_load = [0.0, NaN], q_load = [0.0, 0.0]),
        # Only the reference bus changes, and it takes any power.
        (p_gen = [0.0, 0.0], p_load = [2.0, 0.0], q_load = [0.0, 0.0]),
    )
        message = _argument_error_message() do
            _cpf_grow(_cpf_model(), sys; direction = bad)
        end
        @test occursin("direction", message)
    end
end

@testset "continuation: limit of the transfer from a source to a sink" begin
    sys = _cpf_two_bus_system(0.5)
    source, sink = get_components(Source, sys), get_components(PowerLoad, sys)
    loading, voltage = _cpf_two_bus_nose(0.5)
    _, path = solve_continuation_power_flow(_cpf_model(), sys; source, sink)
    # The base case has 100 MW.
    @test get_transfer(first(get_points(path))) == 0.0
    @test get_transfer(get_nose(path)) ≈ 100 * (loading - 1) atol = 1e-6
    @test get_bus_magnitude(get_nose(path))[2] ≈ voltage atol = 1e-8
    _, path = solve_continuation_power_flow(_cpf_model(), sys; source, sink, target = 20)
    @test get_stop_reason(path) == :target
    @test get_transfer(last(get_points(path))) ≈ 20 atol = 1e-6

    # A transfer to one small load does not need many points.
    sys = _cpf_14_bus_system()
    _, path = solve_continuation_power_flow(
        _cpf_model(), sys; source = get_components(ThermalStandard, sys),
        sink = get_components(l -> get_number(get_bus(l)) == 14, StaticLoad, sys))
    @test has_nose(path)
    @test length(get_points(path)) < 25
end

@testset "continuation: each component takes its part of the transfer" begin
    sys = _cpf_14_bus_system()
    at_buses(numbers...) = x -> get_number(get_bus(x)) in numbers
    base = PowerFlowData(_cpf_model(), sys)
    @test solve_power_flow!(base)
    p_gen, p_load, q_load = (
        base_values[:, 1] for base_values in (
            PF.get_bus_active_power_injections(base),
            PF.get_bus_active_power_withdrawals(base),
            PF.get_bus_reactive_power_withdrawals(base))
    )
    not_ref = PF.get_bus_type(base)[:, 1] .!= ACBusTypes.REF
    # The change of each bus for a transfer of 30 MW, which is 0.3 pu.
    function change(source, sink)
        data, path =
            solve_continuation_power_flow(_cpf_model(), sys; source, sink, target = 30.0)
        @test set_continuation_point!(data, path, length(get_points(path)))
        return (
            p_gen = (PF.get_bus_active_power_injections(data)[:, 1] .- p_gen) .* not_ref,
            p_load = PF.get_bus_active_power_withdrawals(data)[:, 1] .- p_load,
            q_load = PF.get_bus_reactive_power_withdrawals(data)[:, 1] .- q_load,
        )
    end
    units = get_components(ThermalStandard, sys)
    unit = get_components(at_buses(2), ThermalStandard, sys)
    loads = get_components(at_buses(9, 14), StaticLoad, sys)
    in_sink = in.(1:14, Ref((_row(base, 9), _row(base, 14))))
    load_part = 0.3 .* in_sink ./ sum(p_load[in_sink])

    # The unit at the reference bus has no set point: its base power is the solved one.
    from_units = change(units, loads)
    @test from_units.p_gen ≈ 0.3 .* p_gen ./ sum(p_gen) .* not_ref atol = 1e-9
    @test from_units.p_load ≈ load_part .* p_load atol = 1e-9
    @test from_units.q_load ≈ load_part .* q_load atol = 1e-9

    # A load in the source takes less power, and a generator in the sink gives less power.
    from_loads = change(loads, unit)
    @test from_loads.p_load ≈ -load_part .* p_load atol = 1e-9
    @test from_loads.p_gen ≈ -0.3 .* (1:14 .== _row(base, 2)) atol = 1e-9

    # A component that is not available has no part.
    set_available!(only(get_components(at_buses(14), StaticLoad, sys)), false)
    p_load[_row(base, 14)] = 0.0
    @test change(units, loads).p_load ≈ 0.3 .* (1:14 .== _row(base, 9)) atol = 1e-9
end

@testset "continuation: loads without a part of the transfer" begin
    sys = _cpf_two_bus_system(0.0)
    bus = get_component(ACBus, sys, "bus_2")
    source = get_components(Source, sys)
    # A load that gives 20 MW leaves 80 MW at the bus. It stays constant.
    _add_simple_load!(sys, bus, -20.0, 0.0)
    _, path = solve_continuation_power_flow(
        _cpf_model(), sys; source, sink = get_components(PowerLoad, sys))
    @test get_transfer(get_nose(path)) ≈ 250 - 80 atol = 1e-6

    # Only the constant-power part of a load grows: 10 MW here.
    zip_load = _add_simple_zip_load!(
        sys, bus; constant_power_active_power = 1.0,
        constant_impedance_reactive_power = 1.0)
    data, path = solve_continuation_power_flow(
        _cpf_model(), sys; source, sink = [zip_load], target = 10.0)
    @test set_continuation_point!(data, path, length(get_points(path)))
    @test PF.get_bus_active_power_withdrawals(data)[2, 1] ≈ 0.8 + 0.1 + 0.1 atol = 1e-9
end

@testset "continuation: source and sink that have no meaning" begin
    sys = _cpf_14_bus_system()
    units, loads = get_components(ThermalStandard, sys), get_components(StaticLoad, sys)
    idle = get_components(
        g -> get_number(get_bus(g)) == 3, ThermalStandard, sys)
    lines = get_components(Line, sys)
    for (kwargs, text) in (
        ((; source = ThermalStandard[], sink = loads), "source"),
        ((; source = units, sink = idle), "sink"),
        ((; source = units, sink = Iterators.flatten((loads, units))), "both"),
        ((; source = lines, sink = loads), "Line"),
        ((; source = units, sink = loads, direction = nothing), "direction"),
    )
        message = _argument_error_message() do
            solve_continuation_power_flow(_cpf_model(), sys; kwargs...)
        end
        @test occursin(text, message)
    end
    # A path with a direction of the caller has no transfer.
    _, path = _cpf_grow(_cpf_model(), sys)
    @test_throws r"source.*sink" get_transfer(get_nose(path))
end

@testset "continuation: constant-impedance loads stay at the base" begin
    sys = _cpf_two_bus_system(0.0)
    _add_simple_zip_load!(
        sys, get_component(ACBus, sys, "bus_2"); constant_impedance_reactive_power = 1.0)
    _, path = _cpf_grow(_cpf_model(), sys)
    # A shunt reactor of 0.1 pu: Thevenin voltage and reactance both scale by 1 / (1 + 0.1 X).
    k = 1 / (1 + 0.1 * _CPF_X)
    @test isapprox(1 + get_loading(get_nose(path)), k^2 / (2 * k * _CPF_X); atol = 1e-8)
end

@testset "continuation: set_continuation_point!" begin
    data, path =
        _cpf_grow(_cpf_model(), _cpf_14_bus_system(); full_curve = true)
    row = _row(data, 14)
    base_load = PF.get_bus_active_power_withdrawals(data)[row, 1]
    for k in reverse(eachindex(get_points(path)))
        point = get_points(path)[k]
        @test set_continuation_point!(data, path, k)
        @test isapprox(
            PF.get_bus_active_power_withdrawals(data)[row, 1],
            (1 + get_loading(point)) * base_load; atol = 1e-12)
        # The second solve starts from `data`: it holds the whole case of the point.
        for _ in 1:2
            @test isapprox(
                get_bus_magnitude(data)[:, 1], get_bus_magnitude(point); atol = 1e-8)
            @test isapprox(get_bus_angles(data)[:, 1], get_bus_angles(point); atol = 1e-8)
            @test solve_power_flow!(data)
        end
    end
end

@testset "continuation: an earlier time step does not change the branch of a point" begin
    data = PowerFlowData(_cpf_model(; time_steps = 2), _cpf_two_bus_system(0.5))
    path = solve_continuation_power_flow!(
        data; direction = _cpf_growth(data, 2), time_step = 2, full_curve = true)
    k = length(get_points(path))
    # Time step 1 has the same injections, solved on the high-voltage branch.
    PF._set_loading!(data, path.base, path.direction, get_loading(get_points(path)[k]), 1)
    @test solve_power_flow!(data; time_steps = [1], tol = 1e-13)
    @test set_continuation_point!(data, path, k)
    @test isapprox(
        get_bus_magnitude(data)[:, 2], get_bus_magnitude(get_points(path)[k]); atol = 1e-8)
    @test all(PF.get_converged(data))
end

@testset "continuation: set_continuation_point! refuses data with a refused option" begin
    sys = _cpf_14_bus_system()
    _, path = _cpf_grow(_cpf_model(), sys)
    data = PowerFlowData(_cpf_model(; check_reactive_power_limits = true), sys)
    inputs, bus_types = _cpf_snapshot(data), copy(PF.get_bus_type(data))
    message = _argument_error_message() do
        set_continuation_point!(data, path, length(get_points(path)))
    end
    @test occursin("check_reactive_power_limits", message)
    @test _cpf_snapshot(data) == inputs
    @test PF.get_bus_type(data) == bus_types
end

@testset "continuation: a singular matrix fails the step" begin
    # KLU throws on a singular matrix, and AppleAccelerate returns finite values.
    klu = SolutionParameters(; linear_solver = "KLU")
    for pf in (_cpf_model(), _cpf_model(; solution_parameters = klu))
        data = PowerFlowData(pf, _cpf_two_bus_system(0.5))
        direction = _cpf_growth(data, 1)
        problem = PF.ContinuationProblem(data, direction, 1, 1e-9)
        PF._evaluate!(problem, [PF.calculate_x0(data, 1); 0.0])
        row = [0.0, 0.0, 0.0, 0.0, 1.0]
        y = PF._solve_bordered(problem, row, ones(5))
        copied_row = [Vector(problem.jacobian.Jv[3, :]); problem.residual_slope[3]]
        @test isnothing(PF._solve_bordered(problem, copied_row, row))
        # The next solve does not depend on the failed one.
        matrix = [problem.jacobian.Jv problem.residual_slope; row']
        for solution in (y, PF._solve_bordered(problem, row, ones(5)))
            @test isapprox(matrix * solution, ones(5); atol = 1e-12)
        end
    end
end

@testset "continuation: a point does not depend on the solver of the model" begin
    sys = _cpf_two_bus_system(0.5)
    _, reference = _cpf_grow(_cpf_model(), sys; full_curve = true)
    # This solver does not keep a start that is already solved.
    pf = ACPolarPowerFlow{RobustHomotopyPowerFlow}()
    data, path = _cpf_grow(pf, sys; full_curve = true)
    @test isapprox(
        get_loading(get_nose(path)), get_loading(get_nose(reference)); atol = 1e-8)
    # The last point is on the lower branch, which a solve from a flat start misses.
    @test set_continuation_point!(data, path, length(get_points(path)))
    @test isapprox(
        get_bus_magnitude(data)[2, 1], get_bus_magnitude(last(get_points(reference)))[2];
        atol = 1e-8)
end

@testset "continuation: data returns to the base case" begin
    sys = _cpf_14_bus_system()
    pf = _cpf_model(; time_steps = 2)
    base = PowerFlowData(pf, sys)
    @test solve_power_flow!(base; time_steps = [2])
    data = PowerFlowData(pf, sys)
    path = solve_continuation_power_flow!(
        data; direction = _cpf_growth(data, 2), time_step = 2)
    @test get_stop_reason(path) == :nose
    @test _cpf_same(_cpf_snapshot(data), _cpf_snapshot(base))
    @test PF.get_bus_type(data) == PF.get_bus_type(base)

    # An error after the base solve: the base case comes back too.
    data = PowerFlowData(pf, sys)
    direction = (p_gen = zeros(14), p_load = fill(Inf, 14), q_load = zeros(14))
    @test_throws ArgumentError solve_continuation_power_flow!(
        data;
        direction,
        time_step = 2,
    )
    @test _cpf_same(_cpf_snapshot(data), _cpf_snapshot(base))

    # A base case that does not converge: the inputs come back, not the NaN of the failed solve.
    data = PowerFlowData(_cpf_model(), sys)
    PF.get_bus_active_power_withdrawals(data) .*= 100.0
    inputs = _cpf_snapshot(data)
    with_logger(NullLogger()) do
        @test_throws "base case" solve_continuation_power_flow!(
            data; direction = _cpf_growth(data, 1))
    end
    @test _cpf_snapshot(data) == inputs
    @test !PF.get_converged(data)[1]
end

@testset "continuation: early stops" begin
    sys = _cpf_two_bus_system(0.0)
    _, path = _cpf_grow(_cpf_model(), sys; max_points = 3)
    @test get_stop_reason(path) == :max_points
    @test length(get_points(path)) == 3
    @test !has_nose(path)

    for kwargs in (
        (; step = 1.0),
        (; step = Inf, max_step = Inf),
        (; min_step = 0.0),
        (; target = 0.0),
        (; max_points = 0),
    )
        @test_throws ArgumentError _cpf_grow(_cpf_model(), sys; kwargs...)
    end
end

@testset "continuation: loads that change at a low voltage" begin
    # Below `v_break` the load is an impedance, so the loading has no maximum.
    v_break = 0.9
    model(low_voltage_load_model) = _cpf_model(;
        solution_parameters = PF.SolutionParameters(; low_voltage_load_model))
    _, path = _cpf_grow(
        model(ConstantImpedanceLoadModel(; v_break)), _cpf_two_bus_system(0.0);
        target = 9.0)
    @test get_stop_reason(path) == :target
    @test !has_nose(path)
    conductance = (1 + 9.0) / v_break^2
    @test minimum(get_bus_magnitude(last(get_points(path)))) ≈
          1 / sqrt(1 + (_CPF_X * conductance)^2) atol = 1e-8
    # Few points show that the corrections have the slope of the reduced load.
    @test length(get_points(path)) < 60

    # The last point is a solution of the plain power flow with the same loads.
    data, path = _cpf_grow(
        model(EllipticalLoadModel(; v_break)), _cpf_two_bus_system(0.3); target = 3.0,
        full_curve = true)
    point = last(get_points(path))
    @test minimum(get_bus_magnitude(point)) < v_break
    @test set_continuation_point!(data, path, length(get_points(path)))
    @test get_bus_magnitude(data)[:, 1] ≈ get_bus_magnitude(point) atol = 1e-6
end

@testset "continuation: refused options" begin
    sys = _cpf_14_bus_system()
    factors = Dict(
        (ThermalStandard, get_name(g)) => 1.0 for g in get_components(ThermalStandard, sys))
    lcc_system = _cpf_two_bus_system(0.0)
    b2 = get_component(ACBus, lcc_system, "bus_2")
    b3 = _add_simple_bus!(lcc_system, 3, ACBusTypes.PQ, 230.0)
    _add_simple_line!(lcc_system, b2, b3, 0.0, _CPF_X, 0.0)
    _add_simple_lcc!(lcc_system, b2, b3, 0.05, 0.05, 0.08)
    tap_system = _make_solvable_tap_shunt_system()
    for (text, pf, case) in (
        ("ACRectangularPowerFlow", ACRectangularPowerFlow(), sys),
        ("ACMixedPowerFlow", ACMixedPowerFlow(), sys),
        (
            "check_reactive_power_limits",
            _cpf_model(; check_reactive_power_limits = true),
            sys,
        ),
        ("device_control", _cpf_model(; device_control = ContinuousControl()), tap_system),
        ("device_control", _cpf_model(; device_control = DiscreteControl()), tap_system),
        ("slack", _cpf_model(; generator_slack_participation_factors = factors), sys),
        ("LCC", _cpf_model(), lcc_system),
        ("VSC", _cpf_model(), _build_vsc_pq_system()),
        ("net_interchange_control", _cpf_model(; net_interchange_control = true),
            _three_area_transfer_fixture()),
    )
        @test occursin(text, _argument_error_message(() -> _cpf_grow(pf, case)))
    end
end

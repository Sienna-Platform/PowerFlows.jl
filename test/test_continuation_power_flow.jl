# In these tests the loading of a case is `1 + λ`: the default direction scales every load and
# every generator outside the reference bus by that factor.

const _CPF_X = 0.2

"""A source at 1.0 pu that feeds a load of 1 pu and `q_load` through a line of reactance 0.2."""
function _cpf_two_bus_system(q_load::Float64)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1)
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

_cpf_ieee14() = system_from_openapi(
    PFP.PowerModelsData(joinpath(TEST_DATA_DIR, "14_bus.raw")); runchecks = false)

_cpf_model(; kwargs...) = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; kwargs...)

"""Data of `pf` on `sys` with every load, and every generator outside the reference, scaled by
`loading`."""
function _cpf_scaled_data(pf, sys::System, loading::Float64)
    data = PowerFlowData(pf, sys)
    not_ref = PF.get_bus_type(data)[:, 1] .!= ACBusTypes.REF
    PF.get_bus_active_power_injections(data)[not_ref, 1] .*= loading
    PF.get_bus_active_power_withdrawals(data) .*= loading
    PF.get_bus_reactive_power_withdrawals(data) .*= loading
    return data
end

"""Whether a plain solve at `loading` converges."""
function _cpf_plain_solve(pf, sys::System, loading::Float64)
    data = _cpf_scaled_data(pf, sys, loading)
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
    for (q_load, loading, voltage) in (
        (0.0, 2.5, 0.7071067811865476),
        (0.5, 1.5450849718747373, 0.5877852522924731),
        (-0.3, _cpf_two_bus_nose(-0.3)...),
    )
        _, path = solve_continuation_power_flow(_cpf_model(), _cpf_two_bus_system(q_load))
        @test get_stop_reason(path) == :nose
        @test isapprox(1 + get_loading(get_nose(path)), loading; atol = 1e-8)
        @test isapprox(get_bus_magnitude(get_nose(path))[2], voltage; atol = 1e-8)
        @test get_nose(path) === last(get_points(path))
        @test issorted([get_loading(p) for p in get_points(path)])
    end
end

@testset "continuation: a generator holds the voltage of the load bus" begin
    # P = sin(θ) / X, so the nose is at θ = 90 degrees.
    _, path = solve_continuation_power_flow(_cpf_model(), _cpf_pv_load_system())
    @test get_stop_reason(path) == :nose
    @test isapprox(1 + get_loading(get_nose(path)), 5.0; atol = 1e-8)
    @test get_bus_magnitude(get_nose(path))[2] == 1.0
end

@testset "continuation: full curve" begin
    _, path = solve_continuation_power_flow(
        _cpf_model(), _cpf_two_bus_system(0.5); full_curve = true)
    @test get_stop_reason(path) == :full
    @test isapprox(1 + get_loading(get_nose(path)), 1.5450849718747373; atol = 1e-8)
    @test isapprox(get_loading(last(get_points(path))), 0.0; atol = 1e-8)
    # The base load has two solutions: V² = (1 - 2QX ± sqrt(1 - 4QX - 4P²X²)) / 2.
    root = sqrt(1 - 4 * 0.5 * _CPF_X - 4 * _CPF_X^2)
    v_high, v_low = (sqrt((1 - 2 * 0.5 * _CPF_X + s * root) / 2) for s in (1, -1))
    @test isapprox(get_bus_magnitude(first(get_points(path)))[2], v_high; atol = 1e-8)
    @test isapprox(get_bus_magnitude(last(get_points(path)))[2], v_low; atol = 1e-8)
end

@testset "continuation: target loading" begin
    sys = _cpf_ieee14()
    # Any real number is a loading.
    _, path = solve_continuation_power_flow(_cpf_model(), sys; target = 1)
    @test get_stop_reason(path) == :target
    @test !has_nose(path)
    @test_throws r"has no nose.*:target"s get_nose(path)
    last_point = last(get_points(path))
    @test isapprox(get_loading(last_point), 1.0; atol = 1e-8)
    data = _cpf_scaled_data(_cpf_model(), sys, 2.0)
    @test solve_power_flow!(data)
    @test isapprox(
        get_bus_magnitude(data)[:, 1],
        get_bus_magnitude(last_point);
        atol = 1e-7,
    )
    @test isapprox(get_bus_angles(data)[:, 1], get_bus_angles(last_point); atol = 1e-7)

    # A target close to the nose is not skipped.
    _, path = solve_continuation_power_flow(_cpf_model(), sys)
    _, near = solve_continuation_power_flow(
        _cpf_model(), sys; target = 0.999 * get_loading(get_nose(path)))
    @test get_stop_reason(near) == :target
    @test isapprox(
        get_loading(last(get_points(near))),
        0.999 * get_loading(get_nose(path));
        atol = 1e-8,
    )
end

@testset "continuation: plain solves confirm the nose of 14_bus.raw" begin
    sys = _cpf_ieee14()
    pf = _cpf_model()
    _, path = solve_continuation_power_flow(pf, sys)
    @test get_stop_reason(path) == :nose
    nose = 1 + get_loading(get_nose(path))
    @test _cpf_plain_solve(pf, sys, nose - 0.001)
    @test !_cpf_plain_solve(pf, sys, nose + 0.001)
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
    sys = build_system(PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(_cpf_model(), sys)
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
    for (case, loading) in ((:high, 13.050408), (:low, 4.975918))
        for (step, max_step) in
            ((0.1, 0.5), (0.02, 0.02), (0.3, 0.5), (0.5, 0.5), (1.0, 1.0))
            data, direction = _cpf_two_branch_case(case)
            path = solve_continuation_power_flow!(
                data; direction, step, max_step, max_points = 1000)
            @test get_stop_reason(path) == :nose
            @test isapprox(get_loading(get_nose(path)), loading; atol = 1e-6)
            @test get_loading(get_nose(path)) ==
                  maximum(get_loading(p) for p in get_points(path))
        end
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
    _, path = solve_continuation_power_flow(_cpf_model(), sys; direction)
    @test isapprox(get_loading(get_nose(path)), 0.75; atol = 1e-8)
    # Generation at the load bus that grows at the same rate as the load cancels it in part.
    direction = (p_gen = [0.0, 1.0], p_load = [0.0, 2.0], q_load = [0.0, 0.0])
    _, path = solve_continuation_power_flow(_cpf_model(), sys; direction)
    @test isapprox(get_loading(get_nose(path)), 1.5; atol = 1e-8)

    for bad in (
        (p_gen = [0.0, 0.0], p_load = [0.0, 2.0]),
        (p_gen = [0.0], p_load = [0.0, 2.0], q_load = [0.0, 0.0]),
        (p_gen = [0.0, 0.0], p_load = [0.0, NaN], q_load = [0.0, 0.0]),
        # Only the reference bus changes, and it takes any power.
        (p_gen = [0.0, 0.0], p_load = [2.0, 0.0], q_load = [0.0, 0.0]),
    )
        message = _argument_error_message() do
            solve_continuation_power_flow(_cpf_model(), sys; direction = bad)
        end
        @test occursin("direction", message)
    end
end

@testset "continuation: constant-current and constant-impedance loads stay at the base" begin
    sys = _cpf_two_bus_system(0.0)
    bus = get_component(ACBus, sys, "bus_2")
    _add_simple_zip_load!(sys, bus; constant_impedance_reactive_power = 1.0)
    data, path = solve_continuation_power_flow(_cpf_model(), sys)
    # A shunt reactor of 0.1 pu: Thevenin voltage and reactance both scale by 1 / (1 + 0.1 X).
    k = 1 / (1 + 0.1 * _CPF_X)
    @test isapprox(1 + get_loading(get_nose(path)), k^2 / (2 * k * _CPF_X); atol = 1e-8)
    for k in eachindex(get_points(path))
        @test set_continuation_point!(data, path, k)
        @test get_bus_magnitude(data)[:, 1] == get_bus_magnitude(get_points(path)[k])
    end
end

@testset "continuation: set_continuation_point!" begin
    data, path =
        solve_continuation_power_flow(_cpf_model(), _cpf_ieee14(); full_curve = true)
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
    path = solve_continuation_power_flow!(data; time_step = 2, full_curve = true)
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
    sys = _cpf_ieee14()
    _, path = solve_continuation_power_flow(_cpf_model(), sys)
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
        direction = PF._continuation_direction(nothing, data, 1)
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
    _, reference = solve_continuation_power_flow(_cpf_model(), sys; full_curve = true)
    # These two solvers do not keep a start that is already solved.
    for solver in (RobustHomotopyPowerFlow, GeneralizedAdmittanceACPowerFlow)
        data, path =
            solve_continuation_power_flow(
                ACPolarPowerFlow{solver}(),
                sys;
                full_curve = true,
            )
        @test isapprox(
            get_loading(get_nose(path)),
            get_loading(get_nose(reference));
            atol = 1e-8,
        )
        # The last point is on the lower branch, which a solve from a flat start misses.
        @test set_continuation_point!(data, path, length(get_points(path)))
        @test isapprox(
            get_bus_magnitude(data)[2, 1],
            get_bus_magnitude(last(get_points(reference)))[2];
            atol = 1e-8)
    end
end

@testset "continuation: data returns to the base case" begin
    sys = _cpf_ieee14()
    pf = _cpf_model(; time_steps = 2)
    base = PowerFlowData(pf, sys)
    @test solve_power_flow!(base; time_steps = [2])
    data = PowerFlowData(pf, sys)
    path = solve_continuation_power_flow!(data; time_step = 2)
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
        @test_throws "base case" solve_continuation_power_flow!(data)
    end
    @test _cpf_snapshot(data) == inputs
    @test !PF.get_converged(data)[1]
end

@testset "continuation: early stops" begin
    sys = _cpf_two_bus_system(0.0)
    _, path = solve_continuation_power_flow(_cpf_model(), sys; max_points = 3)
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
        @test_throws ArgumentError solve_continuation_power_flow(
            _cpf_model(),
            sys;
            kwargs...,
        )
    end
end

@testset "continuation: loads that change at a low voltage" begin
    # Below `v_break` the load is an impedance, so the loading has no maximum.
    v_break = 0.9
    model(low_voltage_load_model) = _cpf_model(;
        solution_parameters = PF.SolutionParameters(; low_voltage_load_model))
    sys = _cpf_two_bus_system(0.0)
    pf = model(ConstantImpedanceLoadModel(; v_break))
    data, path = solve_continuation_power_flow(pf, sys; target = 9.0)
    @test get_stop_reason(path) == :target
    @test !has_nose(path)
    conductance = (1 + 9.0) / v_break^2
    @test minimum(get_bus_magnitude(last(get_points(path)))) ≈
          1 / sqrt(1 + (_CPF_X * conductance)^2) atol = 1e-8
    # Few points show that the corrections have the slope of the reduced load.
    @test length(get_points(path)) < 60
    # Each point is a solution of the plain power flow with the same loads.
    for pf in (pf, model(EllipticalLoadModel(; v_break)))
        data, path = solve_continuation_power_flow(
            pf, _cpf_two_bus_system(0.3); target = 3.0, full_curve = true)
        @test any(point -> minimum(get_bus_magnitude(point)) < v_break, get_points(path))
        for k in eachindex(get_points(path))
            @test with_logger(() -> set_continuation_point!(data, path, k), NullLogger())
            @test get_bus_magnitude(data)[:, 1] ≈ get_bus_magnitude(get_points(path)[k]) atol =
                1e-6
        end
    end
end

@testset "continuation: refused options" begin
    refusal(pf, sys) = _argument_error_message(() -> solve_continuation_power_flow(pf, sys))
    sys = _cpf_ieee14()
    @test occursin("ACRectangularPowerFlow", refusal(ACRectangularPowerFlow(), sys))
    @test occursin("ACMixedPowerFlow", refusal(ACMixedPowerFlow(), sys))
    @test occursin(
        "check_reactive_power_limits",
        refusal(_cpf_model(; check_reactive_power_limits = true), sys),
    )
    for device_control in (ContinuousControl(), DiscreteControl())
        @test occursin(
            "device_control",
            refusal(_cpf_model(; device_control), _make_solvable_tap_shunt_system()))
    end
    factors = Dict(
        (ThermalStandard, get_name(g)) => 1.0 for
        g in get_components(ThermalStandard, sys)
    )
    @test occursin(
        "slack", refusal(
            _cpf_model(; generator_slack_participation_factors = factors),
            sys,
        ))

    lcc_system = _cpf_two_bus_system(0.0)
    b2 = get_component(ACBus, lcc_system, "bus_2")
    b3 = _add_simple_bus!(lcc_system, 3, ACBusTypes.PQ, 230.0)
    _add_simple_line!(lcc_system, b2, b3, 0.0, _CPF_X, 0.0)
    _add_simple_lcc!(lcc_system, b2, b3, 0.05, 0.05, 0.08)
    @test occursin("LCC", refusal(_cpf_model(), lcc_system))
    @test occursin("VSC", refusal(_cpf_model(), _build_vsc_pq_system()))
    @test occursin(
        "net_interchange_control",
        refusal(
            _cpf_model(; net_interchange_control = true), _three_area_transfer_fixture()))
end

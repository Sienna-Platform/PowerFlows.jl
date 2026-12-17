# Post-solve VSC capability-limit warning: limits are lowered but not enforced, so a converged
# solve outside capability must emit one consolidated `@warn` per time step.

@testset "VSC limit warning: Q setpoint outside reactive limits (NR and TR)" begin
    for solver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
        sys = _build_vsc_pq_system(;
            name = "vsc_limits",
            q_set = 0.4,
            reactive_power_limits_to = (min = -0.1, max = 0.1),
        )
        data = PowerFlowData(
            ACPowerFlow{solver}(; solution_parameters = VSC_SOLUTION_PARAMETERS),
            sys,
        )
        converged = @test_logs (:warn, r"Q = .* outside") match_mode = :any begin
            solve_power_flow!(data)
        end
        @test converged
        # the ControlPQ converter pins its (violating) setpoint
        dcn = PF.get_dc_network(data)
        @test isapprox(dcn.q_c[2, 1], 0.4; atol = 1e-7)
    end
end

@testset "VSC limit warning: apparent power exceeds s_max" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        q_set = 0.1,
        rating_to = 0.3,
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    converged = @test_logs (:warn, r"S = .* exceeds s_max") match_mode = :any begin
        solve_power_flow!(data)
    end
    @test converged
end

@testset "VSC limit warning: P setpoint outside active limits" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        rating_to = 0.2,
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    converged = @test_logs (:warn, r"P = .* outside") match_mode = :any begin
        solve_power_flow!(data)
    end
    @test converged
end

function _vsc_ofl_system(from_to, to_from)
    return _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        rating_from = 1.0,
        rating_to = 1.0,
        operational_flow_limit = (from_to = from_to, to_from = to_from),
    )
end

_vsc_ofl_data(sys) = PowerFlowData(
    ACPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = VSC_SOLUTION_PARAMETERS),
    sys,
)

# Bands are on the AC injection: from → to flow is withdrawn at from, injected at to. Each
# limit is how the parsers store a signed flow band [pmin, pmax]:
# from_to = (max(pmin, 0), max(pmax, 0)), to_from = (max(-pmax, 0), max(-pmin, 0)).
@testset "VSC active-power band follows operational_flow_limit ($label)" for (
    label,
    from_to,
    to_from,
    p_min,
    p_max,
) in (
    # to_from.max exceeds the converter ratings, so the ratings bind that direction.
    (
        "rating_binds",
        (min = 0.0, max = 0.3),
        (min = 0.0, max = 1.5),
        [-0.3, -1.0],
        [1.0, 0.3],
    ),
    # A minimum flow from → to: flow band [0.1, 0.6].
    ("min_flow", (min = 0.1, max = 0.6), (min = 0.0, max = 0.0), [-0.6, 0.1], [-0.1, 0.6]),
)
    dcn = PF.get_dc_network(_vsc_ofl_data(_vsc_ofl_system(from_to, to_from)))
    @test dcn.p_min == p_min
    @test dcn.p_max == p_max
end

@testset "VSC limit warning: P flow above operational_flow_limit" begin
    # The to converter injects p_set = 0.4, i.e. 0.4 flows from → to: above from_to.max.
    data = _vsc_ofl_data(_vsc_ofl_system((min = 0.0, max = 0.3), (min = 0.0, max = 1.5)))
    converged = @test_logs (:warn, r"P = .* outside") match_mode = :any begin
        solve_power_flow!(data)
    end
    @test converged
end

@testset "VSC operational_flow_limit that is not one band errors ($label)" for (
    label,
    from_to,
    to_from,
) in (
    # A minimum from → to alongside a nonzero maximum to → from: two intervals.
    ("disjoint", (min = 0.1, max = 0.6), (min = 0.0, max = 0.4)),
    # A minimum flow above the converter ratings 1.0.
    ("min_above_rating", (min = 1.2, max = 1.5), (min = 0.0, max = 0.0)),
)
    @test_throws ErrorException _vsc_ofl_data(_vsc_ofl_system(from_to, to_from))
end

@testset "VSC limit warning: silent when the solution is within capability" begin
    sys = _build_vsc_pq_system(;
        name = "vsc_limits",
        p_set = 0.4,
        q_set = 0.1,
        rating_to = 2.0,
        reactive_power_limits_to = (min = -0.5, max = 0.5),
    )
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = VSC_SOLUTION_PARAMETERS,
        ),
        sys,
    )
    # @test_logs with no patterns: asserts no Warn-or-above output
    converged = @test_logs min_level = Logging.Warn solve_power_flow!(data)
    @test converged
end

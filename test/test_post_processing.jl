function _count_branches(sys)
    two_arc_branches = length(
        get_available_components(
            x -> !isa(x, ThreeWindingTransformer),
            ACTransmission,
            sys,
        ),
    )
    # Availability is per-circuit, so count available circuits.
    three_arc_branches = sum(
        t -> count(get_available, get_circuits(t)),
        get_components(ThreeWindingTransformer, sys);
        init = 0,
    )
    return two_arc_branches + three_arc_branches
end

"""Compare two flow DataFrames by joining on flow_name, so row ordering doesn't matter."""
function _compare_flow_dataframes(
    full_branch_df,
    reduced_branch_df;
    atol = 1e-6,
    skip_cols = String["angle_difference", "P_losses", "Q_losses"],
)
    @test size(full_branch_df, 1) == size(reduced_branch_df, 1)
    # Join on flow_name so we compare the same branch regardless of sort order.
    joined = DataFrames.innerjoin(full_branch_df, reduced_branch_df;
        on = :flow_name, makeunique = true)
    @test size(joined, 1) == size(full_branch_df, 1)
    for col in names(full_branch_df)
        col == "flow_name" && continue
        # Angle differences and losses across series-reduced branches are
        # inherently different because the reduction changes the network topology.
        col in skip_cols && continue
        col_full = col
        col_reduced = "$(col)_1"
        for row in eachrow(joined)
            @test isapprox(row[col_full], row[col_reduced]; atol = atol)
        end
    end
end

@testset "DC power flow arc/branch flow reporting" begin
    sys = build_system(PSITestSystems, "case10_radial_series_reductions")
    pf_data_full = PF.PowerFlowData(
        DCPowerFlow(),
        sys,
    )
    pf_data_reduced = PF.PowerFlowData(
        DCPowerFlow(; network_reductions = NetworkReduction[DegreeTwoReduction()]),
        sys,
    )
    res_full_branch =
        solve_power_flow(pf_data_full, sys, PF.FlowReporting.BRANCH_FLOWS)["1"]["flow_results"]
    res_full_arc =
        solve_power_flow(pf_data_full, sys, PF.FlowReporting.ARC_FLOWS)["1"]["flow_results"]
    res_reduced_branch =
        solve_power_flow(pf_data_reduced, sys, PF.FlowReporting.BRANCH_FLOWS)["1"]["flow_results"]
    res_reduced_arc =
        solve_power_flow(pf_data_reduced, sys, PF.FlowReporting.ARC_FLOWS)["1"]["flow_results"]
    n_arcs = length(get_components(Arc, sys))
    @test size(res_full_arc)[1] == n_arcs

    n_branches = _count_branches(sys)
    @test size(res_full_branch)[1] == n_branches

    @test size(res_reduced_arc)[1] < n_arcs
    @test size(res_reduced_branch)[1] == n_branches

    _compare_flow_dataframes(res_full_branch, res_reduced_branch)
end

@testset "AC power flow arc reporting with/without degree-2 reduction" begin
    sys = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf_unreduced = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(; correct_bustypes = true)
    pf = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )],
    )
    results_unreduced = solve_power_flow(pf_unreduced, sys, PF.FlowReporting.ARC_FLOWS)
    results_reduced = solve_power_flow(pf, sys, PF.FlowReporting.ARC_FLOWS)
    data = PF.PowerFlowData(pf, sys)
    nrd = PNM.get_network_reduction_data(PF.get_power_network_matrix(data))
    for arc in keys(PNM.get_direct_branch_map(nrd))
        arc_name = "$(arc[1])-$(arc[2])"
        df_unreduced =
            filter(row -> row.flow_name == arc_name, results_unreduced["flow_results"])
        df_reduced =
            filter(row -> row.flow_name == arc_name, results_reduced["flow_results"])
        @test size(df_unreduced, 1) == 1
        @test size(df_reduced, 1) == 1
        @test isapprox(
            df_unreduced[1, :P_from_to],
            df_reduced[1, :P_from_to];
            atol = 1e-2,
            rtol = 1e-5,
        )
        @test isapprox(
            df_unreduced[1, :Q_from_to],
            df_reduced[1, :Q_from_to];
            atol = 1e-2,
            rtol = 1e-5,
        )
    end
end

@testset "AC power flow branch reporting with/without degree-2 reduction" begin
    sys = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf_unreduced = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(; correct_bustypes = true)
    pf = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        # Same rationale as the arc-reporting testset below: protect
        # reactive-injector hosts so the reduced network is physics-equivalent
        # and flow parity at MW/MVAr-scale tolerances is meaningful.
        network_reductions = PNM.NetworkReduction[
            PNM.DegreeTwoReduction(; reduce_reactive_power_injectors = false),
        ],
    )
    results_unreduced = solve_power_flow(pf_unreduced, sys, PF.FlowReporting.BRANCH_FLOWS)
    results_reduced = solve_power_flow(pf, sys, PF.FlowReporting.BRANCH_FLOWS)
    _compare_flow_dataframes(
        results_unreduced["flow_results"],
        results_reduced["flow_results"];
        atol = 1e-2,
    )
end

@testset "_solve_series_interior_voltages: KCL at interior nodes" begin
    # Use the 2k-bus system which has series branches after degree-2 reduction.
    # Verify that at each interior node, the solved voltages satisfy KCL (zero
    # net current injection).
    sys = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )],
    )
    data = PF.PowerFlowData(pf, sys)
    PF.solve_power_flow!(data)

    nrd = PNM.get_network_reduction_data(PF.get_power_network_matrix(data))
    bus_lookup = PF.get_bus_lookup(data)
    n_tested = 0

    for (equivalent_arc, segments) in PNM.get_series_branch_map(nrd)
        (ix_from, ix_to) = (bus_lookup[equivalent_arc[1]], bus_lookup[equivalent_arc[2]])
        V0 = data.bus_magnitude[ix_from, 1] * exp(im * data.bus_angles[ix_from, 1])
        Vn = data.bus_magnitude[ix_to, 1] * exp(im * data.bus_angles[ix_to, 1])
        x = PF._solve_series_interior_voltages(segments, equivalent_arc, (V0, Vn), nrd)
        all_V = vcat([V0], x, [Vn])

        # At each interior node k (1 <= k <= n-1), the total current must be zero:
        # I_in_from_left + I_in_from_right = 0
        chain = collect(segments)
        expected_from = equivalent_arc[1]
        for k in 1:(length(chain) - 1)
            seg_left = chain[k]
            seg_right = chain[k + 1]
            # Get y-parameters oriented along the chain direction
            (sf_l, _) = PNM.get_arc_tuple(seg_left)
            rev_l = sf_l != expected_from
            (_, _, y21_l, y22_l) = if rev_l
                reverse(PNM.ybus_branch_entries(seg_left, nrd))
            else
                PNM.ybus_branch_entries(seg_left, nrd)
            end
            # Current into node k from the left segment (to-side of segment k)
            I_from_left = y21_l * all_V[k] + y22_l * all_V[k + 1]

            next_from =
                rev_l ? PNM.get_arc_tuple(seg_left)[1] :
                PNM.get_arc_tuple(seg_left)[2]
            (sf_r, _) = PNM.get_arc_tuple(seg_right)
            rev_r = sf_r != next_from
            (y11_r, y12_r, _, _) = if rev_r
                reverse(PNM.ybus_branch_entries(seg_right, nrd))
            else
                PNM.ybus_branch_entries(seg_right, nrd)
            end
            # Current into node k from the right segment (from-side of segment k+1)
            I_from_right = y11_r * all_V[k + 1] + y12_r * all_V[k + 2]

            # KCL: net current at interior node = 0
            @test abs(I_from_left + I_from_right) < 1e-10
            n_tested += 1

            expected_from = next_from
        end
    end
    @test n_tested > 0
end

@testset "_compute_segment_flows consistency" begin
    # Verify that _compute_segment_flows returns entries consistent with arc-level flows
    # for direct and parallel branches. Series branches (including parallel-within-series)
    # are covered by the integration test above.
    sys = build_system(MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = PF.ACPowerFlow{PF.TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )],
    )
    data = PF.PowerFlowData(pf, sys)
    PF.solve_power_flow!(data)

    nrd = PNM.get_network_reduction_data(PF.get_power_network_matrix(data))
    arc_lookup = PF.get_arc_lookup(data)
    solved = PF._solved_branch_terms(data, 1)

    # Test direct branches: single entry matching arc flow.
    # Tolerance is 1e-3 because Float32 matrix entries with large admittances (~10k)
    # introduce rounding errors around 1e-4.
    for (arc, branch) in PNM.get_direct_branch_map(nrd)
        entries = PF._compute_segment_flows(branch, data, arc, 1, solved)
        @test length(entries) == 1
        arc_ix = arc_lookup[arc]
        @test isapprox(
            entries[1].P_from_to,
            data.arc_active_power_flow_from_to[arc_ix, 1];
            atol = 1e-3,
        )
        @test isapprox(
            entries[1].Q_from_to,
            data.arc_reactive_power_flow_from_to[arc_ix, 1];
            atol = 1e-3,
        )
    end

    # Test parallel branches: individual segment flows should sum to arc flow
    for (arc, parallel) in PNM.get_parallel_branch_map(nrd)
        entries = PF._compute_segment_flows(parallel, data, arc, 1, solved)
        @test length(entries) == PNM.length(parallel)
        arc_ix = arc_lookup[arc]
        total_P_ft = sum(e.P_from_to for e in entries)
        total_Q_ft = sum(e.Q_from_to for e in entries)
        @test isapprox(
            total_P_ft,
            data.arc_active_power_flow_from_to[arc_ix, 1];
            atol = 1e-3,
        )
        @test isapprox(
            total_Q_ft,
            data.arc_reactive_power_flow_from_to[arc_ix, 1];
            atol = 1e-3,
        )
    end
end

@testset "update_system! after correct_bustypes demotes a source-less PV bus to PQ" begin
    # Bus 2 is declared PV but has no available generator, so `correct_bustypes` demotes it
    # to PQ in `data.bus_type` without touching `bus.bustype`. `update_system!` must not try
    # to redistribute reactive power onto a device that doesn't exist.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 10.0, 2.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)

    pf = PF.ACPowerFlow{PF.NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    @test PF.solve_power_flow!(data)
    @test isnothing(PF.update_system!(sys, data))
    @test get_bustype(get_component(ACBus, sys, "bus_2")) == ACBusTypes.PV
end

function _ref_bus_with_units(limits)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 10.0, 2.0)
    gens = map(limits) do (lo, hi)
        g = _add_simple_thermal_standard!(sys, b1, 0.1, 0.0)
        PSY.set_active_power_limits!(g, (min = lo * u"SU", max = hi * u"SU"))
        return g
    end
    return sys, b1, gens
end

@testset "REF redistribution accumulates clamped deltas across passes" begin
    # Pass 1 clamps the third unit at P_min; pass 2 clamps the second at P_min, so the
    # residual must shrink by the clamped deltas, not the requested ones.
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.15, 0.3), (0.4, 0.5)])
    P_gen = 1.0
    PF._power_redistribution_ref(
        sys, P_gen, 0.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    p = get_active_power_setpoint.(gens, (u"SU",))
    @test isapprox(sum(p), P_gen; atol = 1e-9)
    for (g, pg) in zip(gens, p)
        lim = get_active_power_limits(g, u"SU")
        @test lim.min - 1e-9 <= pg <= lim.max + 1e-9
    end
end

@testset "REF/PV redistribution with every unit at its limit warns and keeps the balance" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.0, 2.0)])
    bus_injectors = PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys)
    @test_logs (:warn, r"P residual .* exceeds") match_mode = :any PF._power_redistribution_ref(
        sys, -0.3, 0.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors,
    )
    @test isapprox(sum(get_active_power_setpoint.(gens, (u"SU",))), -0.3; atol = 1e-9)
    # The widest-range unit takes the residual.
    @test isapprox(get_active_power_setpoint(gens[2], u"SU"), -0.3; atol = 1e-9)

    set_active_power_setpoint!.(gens, (0.5 * u"SU",))
    @test_logs (:warn, r"Q residual .* exceeds") match_mode = :any PF._reactive_power_redistribution_pv(
        sys, 3.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors,
    )
    @test isapprox(sum(get_reactive_power_setpoint.(gens, (u"SU",))), 3.0; atol = 1e-9)
end

@testset "Q redistribution with Q_gen = 0 resets every unit" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.0, 1.0)])
    set_active_power_setpoint!.(gens, (0.5 * u"SU",))
    set_reactive_power_setpoint!.(gens, (0.7 * u"SU",))
    PF._reactive_power_redistribution_pv(
        sys, 0.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test all(isapprox.(get_reactive_power_setpoint.(gens, (u"SU",)), 0.0; atol = 1e-9))
end

@testset "REF redistribution errors when no device can absorb P" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 0.0), (0.0, 0.0)])
    @test_throws ErrorException PF._power_redistribution_ref(
        sys, 0.1, 0.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
end

@testset "a residual spills over to the next unit with headroom without a warning" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.0, 0.3)])
    values = [0.9, 0.0]
    limits = PSY.MinMax[PF.get_active_power_limits_for_power_flow(g) for g in gens]
    @test_logs PF._place_residual!(values, limits, 0.35, gens, b1, "P")
    @test isapprox(values, [0.95, 0.3]; atol = 1e-9)
end

@testset "PV redistribution beside a Source without Q gives the other units the bus Q" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.02)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 10.0, 2.0)
    _add_simple_source!(sys, b1)
    gen = _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    source = Source(;
        name = "pv_source",
        available = true,
        bus = b2,
        active_power_setpoint = 0.0,
        reactive_power_setpoint = nothing,
        reactive_power_limits = (min = 0.1, max = 0.5),
        R_th = 1e-5,
        X_th = 1e-5,
        input_basis = u"CU",
    )
    add_component!(sys, source)
    PF._reactive_power_redistribution_pv(
        sys, 0.4, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test isapprox(get_reactive_power_setpoint(gen, u"SU"), 0.4; atol = 1e-9)
    @test isnothing(get_reactive_power_setpoint(source, u"SU"))
end

# A REF bus feeding a load over a line, with an `InterconnectingConverter` under a DC power
# order of 0.3 per unit at the REF bus.
function _ref_bus_with_converter()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 50.0, 10.0)
    dc_bus = PSY.DCBus(; input_basis = u"CU",
        number = 101,
        name = "dc1",
        available = true,
        voltage_limits = (min = 0.8, max = 1.2),
        base_voltage = 230.0,
    )
    PSY.add_component!(sys, dc_bus)
    converter = PSY.InterconnectingConverter(;
        name = "ic1",
        available = true,
        bus = b1,
        dc_bus = dc_bus,
        rating = 3.0,
        active_power_limits = (min = -3.0, max = 3.0),
        base_power = 100.0,
        dc_control = PSY.VSCDCControlModes.DC_POWER,
        ac_control = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        reactive_power_setpoint = 0.0,
        dc_power_setpoint = 0.3,
        input_basis = u"CU",
    )
    PSY.add_component!(sys, converter)
    return sys, b1, converter
end

const _NO_DC_NETWORK_PF = PF.ACPowerFlow{PF.NewtonRaphsonACPowerFlow}(;
    solution_parameters = SolutionParameters(; model_dc_network = false),
)
const _CONVERTER_ORDER_PFS = (_NO_DC_NETWORK_PF, DCPowerFlow())

@testset "update_system! keeps the DC power order of a converter at a REF bus ($(nameof(typeof(pf))))" for pf in
                                                                                                           _CONVERTER_ORDER_PFS
    # The DC network is not modeled, so the converter's order is a bus injection. The other
    # device at the REF bus takes the solved injection less that order.
    sys, b1, converter = _ref_bus_with_converter()
    thermal = _add_simple_thermal_standard!(sys, b1, 0.1, 0.0)
    data = PF.PowerFlowData(pf, sys)
    PF.solve_power_flow!(data)
    P_gen = data.bus_active_power_injections[PF.get_bus_lookup(data)[1], 1]
    @test isnothing(PF.update_system!(sys, data))
    @test PSY.get_dc_power_setpoint(converter, u"SU") == 0.3
    @test isapprox(PSY.get_active_power_setpoint(thermal, u"SU"), P_gen - 0.3; atol = 1e-9)
    @test !isapprox(PSY.get_active_power_setpoint(thermal, u"SU"), 0.1; atol = 1e-3)
end

@testset "REF redistribution errors when a converter's DC power order is the only injector" begin
    sys, b1, _ = _ref_bus_with_converter()
    bus_injectors = PF._build_bus_injector_map(_NO_DC_NETWORK_PF, sys)
    redistribute() = PF._power_redistribution_ref(
        sys, 0.5, 0.0, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors,
    )
    @test_throws ArgumentError redistribute()
    @test_throws r"bus_1.*InterconnectingConverter ic1.*0\.3" redistribute()
end

# A PV bus with thermal units at the given active power setpoints, all with Q limits
# (-1, 1) on the system base.
function _pv_bus_with_units(active_powers::Vector{Float64})
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    gens = PSY.StaticInjection[
        _add_simple_thermal_standard!(sys, b2, p, 0.0) for p in active_powers
    ]
    return sys, b2, gens
end

_setpoints(devices) = [
    (
        PSY.get_active_power_setpoint(d, u"SU"),
        PSY.get_reactive_power_setpoint(d, u"SU"),
    ) for d in devices
]

function _fix_reactive_power!(gen::StaticInjection, q::Float64)
    PSY.set_reactive_power_limits!(gen, (min = q * u"SU", max = q * u"SU"))
    PSY.set_reactive_power_setpoint!(gen, q * u"SU")
    return gen
end

@testset "split_reactive_power sums to Q_gen" begin
    active_power = [0.2, 0.3, 0.5]
    sys, b2, gens = _pv_bus_with_units(active_power)
    Q_gen = 0.6
    q = PF._split_reactive_power(
        gens, active_power, Q_gen, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, Q_gen .* active_power ./ sum(active_power); atol = 1e-12)
    @test isapprox(sum(q), Q_gen; atol = 1e-12)

    # The first unit stops at its limit, and the others share the rest by active power.
    PSY.set_reactive_power_limits!(gens[1], (min = -0.05 * u"SU", max = 0.05 * u"SU"))
    q =
        @test_logs (:warn, r"set at the limit 0\.05") match_mode = :any PF._split_reactive_power(
            gens, active_power, Q_gen, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        )
    rest = Q_gen - 0.05
    @test isapprox(q[1], 0.05; atol = 1e-12)
    @test isapprox(
        q[2:3],
        rest .* active_power[2:3] ./ sum(active_power[2:3]);
        atol = 1e-12,
    )
    @test isapprox(sum(q), Q_gen; atol = 1e-12)
end

@testset "split_reactive_power keeps the Q of a unit with no Q control and sums to Q_gen" begin
    active_power = [0.2, 0.3, 0.5]
    sys, b2, gens = _pv_bus_with_units(active_power)
    PSY.set_reactive_power_limits!(gens[1], (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    PSY.set_reactive_power_setpoint!(gens[1], 0.05 * u"SU")
    Q_gen = 0.6
    q = PF._split_reactive_power(
        gens, active_power, Q_gen, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test q[1] == 0.05
    @test isapprox(
        q[2:3],
        (Q_gen - 0.05) .* active_power[2:3] ./ sum(active_power[2:3]);
        atol = 1e-12,
    )
    @test isapprox(sum(q), Q_gen; atol = 1e-12)
end

@testset "split_reactive_power: a fixed unit keeps its setpoint and the regulating unit takes the rest" begin
    active_power = [0.5, 0.5]
    sys, b2, gens = _pv_bus_with_units(active_power)
    PSY.set_reactive_power_limits!(gens[1], (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    PSY.set_reactive_power_setpoint!(gens[1], 0.05 * u"SU")
    PSY.set_reactive_power_limits!(gens[2], (min = -0.02 * u"SU", max = 0.02 * u"SU"))
    # gens[1] does not regulate, so it holds 0.05 and gens[2] takes Q_gen - 0.05 past its limit.
    q =
        @test_logs (:warn, r"outside limits") match_mode = :any PF._split_reactive_power(
            gens, active_power, 0.0, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        )
    @test isapprox(q, [0.05, -0.05]; atol = 1e-12)
end

@testset "split_reactive_power moves a condenser with no Q range toward its zero range" begin
    sys, b2, gens = _pv_bus_with_units([0.5])
    PSY.set_reactive_power_limits!(gens[1], (min = -0.02 * u"SU", max = 0.02 * u"SU"))
    condenser = SynchronousCondenser(;
        name = "condenser_2",
        available = true,
        bus = b2,
        reactive_power_setpoint = 0.05,
        rating = 0.5,
        reactive_power_limits = (min = 0.0, max = 0.0),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, condenser)
    devices = PSY.StaticInjection[condenser, gens[1]]
    # A condenser always regulates, so it shares. Q_gen = 0 leaves a residual of -0.05 after its
    # setpoint, which lies 0.05 above its range: more room than the 0.02 of the thermal unit, so
    # the condenser takes the whole residual.
    q = PF._split_reactive_power(
        devices, [0.0, 0.5], 0.0, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.0, 0.0]; atol = 1e-12)
end

@testset "split_reactive_power: regulating units share the solved Q less the fixed setpoints" begin
    sys, b2, gens = _pv_bus_with_units([2.0, 1.0, 1.0])
    for gen in gens
        PSY.set_reactive_power_limits!(gen, (min = -10.0 * u"SU", max = 10.0 * u"SU"))
    end
    PSY.set_reactive_power_setpoint!(gens[1], nothing)
    PSY.set_reactive_power_setpoint!(gens[2], nothing)
    _fix_reactive_power!(gens[3], 3.0)
    q = PF._split_reactive_power(
        gens, [2.0, 1.0, 1.0], 6.0, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [2.0, 1.0, 3.0]; atol = 1e-12)
    q = PF._split_reactive_power(
        gens[1:2], [2.0, 1.0], 3.0, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [2.0, 1.0]; atol = 1e-12)
end

@testset "split_reactive_power: a fixed unit without active power keeps its setpoint" begin
    sys, b2, gens = _pv_bus_with_units([0.5, 0.0])
    _fix_reactive_power!(gens[2], 0.2)
    q = PF._split_reactive_power(
        gens, [0.5, 0.0], 0.6, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.4, 0.2]; atol = 1e-12)

    # Without active power at the bus, the regulating units share the rest by base power.
    sys, b2, gens = _pv_bus_with_units([0.0, 0.0, 0.0])
    _fix_reactive_power!(gens[3], 0.2)
    q = PF._split_reactive_power(
        gens, [0.0, 0.0, 0.0], 1.0, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.4, 0.4, 0.2]; atol = 1e-12)

    # A regulating unit with no Q control holds its setpoint in the base-power share too.
    sys, b2, gens = _pv_bus_with_units([0.0, 0.0])
    PSY.set_reactive_power_limits!(gens[1], (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    PSY.set_reactive_power_setpoint!(gens[1], nothing)
    q = PF._split_reactive_power(
        gens, [0.0, 0.0], 0.6, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.0, 0.6]; atol = 1e-12)
end

@testset "a REF machine with a fixed Q and no P setpoint keeps its P share and its Q" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.0, 1.0)])
    _fix_reactive_power!(gens[2], 0.3)
    PSY.set_active_power_setpoint!(gens[2], nothing)
    devices = PSY.StaticInjection[gens...]
    P_gen, Q_gen = 1.0, 0.5
    p = PF._split_active_power(
        devices, P_gen, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.5, 0.5]; atol = 1e-12)
    q = PF._split_reactive_power(
        devices, p, Q_gen, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.2, 0.3]; atol = 1e-12)

    PF._power_redistribution_ref(
        sys, P_gen, Q_gen, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test isapprox(get_active_power_setpoint(gens[2], u"SU"), 0.5; atol = 1e-12)
    @test get_reactive_power_setpoint(gens[2], u"SU") == 0.3
    @test isapprox(get_active_power_setpoint(gens[1], u"SU"), 0.5; atol = 1e-12)
    @test isapprox(get_reactive_power_setpoint(gens[1], u"SU"), 0.2; atol = 1e-12)
end

@testset "the REF redistribution writes the solved Q to a key bus whose unit has a fixed Q" begin
    # The key bus of an island stays REF without a regulating unit, so its unit takes the
    # solved Q past its fixed value.
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0)])
    _fix_reactive_power!(gens[1], 0.2)
    @test_logs (:warn, r"Q residual .* exceeds") match_mode = :any PF._power_redistribution_ref(
        sys, 0.6, 0.5, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test isapprox(get_active_power_setpoint(gens[1], u"SU"), 0.6; atol = 1e-12)
    @test isapprox(get_reactive_power_setpoint(gens[1], u"SU"), 0.5; atol = 1e-12)
end

@testset "a Source beside only fixed units takes the bus Q less their setpoints" begin
    sys, b2, gens = _pv_bus_with_units([0.5])
    _fix_reactive_power!(gens[1], 0.2)
    source = _add_simple_source!(sys, b2, 0.0, 0.0)
    for (devices, active_power, expected) in (
        (PSY.StaticInjection[gens[1], source], [0.5, 0.0], [0.2, 0.3]),
        (PSY.StaticInjection[source, gens[1]], [0.0, 0.5], [0.3, 0.2]),
    )
        q = PF._split_reactive_power(
            devices, active_power, 0.5, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        )
        @test isapprox(q, expected; atol = 1e-12)
    end
    PF._reactive_power_redistribution_pv(
        sys, 0.5, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test get_reactive_power_setpoint(gens[1], u"SU") == 0.2
    @test isapprox(get_reactive_power_setpoint(source, u"SU"), 0.3; atol = 1e-12)
end

@testset "the REF redistribution keeps the active power of a condenser" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0)])
    condenser = SynchronousCondenser(;
        name = "condenser_1",
        available = true,
        bus = b1,
        reactive_power_setpoint = 0.0,
        rating = 0.5,
        reactive_power_limits = (min = -0.5, max = 0.5),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, condenser)
    p = PF._split_active_power(
        PSY.StaticInjection[condenser, gens[1]], 0.4, nothing, b1,
        PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test p == [0.0, 0.4]
    PF._power_redistribution_ref(
        sys, 0.4, 0.1, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
    )
    @test isapprox(get_active_power_setpoint(gens[1], u"SU"), 0.4; atol = 1e-12)
end

# A REF bus with two Sources (P 0.3 and -0.1, Q 0.1 each) and a condenser at Q 0.3.
function _ref_bus_with_sources_and_condenser()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    sources =
        [_add_simple_source!(sys, b1, 0.3, 0.1), _add_simple_source!(sys, b1, -0.1, 0.1)]
    condenser = SynchronousCondenser(;
        name = "condenser_1",
        available = true,
        bus = b1,
        reactive_power_setpoint = 0.3,
        rating = 1.0,
        reactive_power_limits = (min = -1.0, max = 1.0),
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, condenser)
    return sys, b1, sources, condenser
end

@testset "a condenser beside Sources at a REF bus takes the bus Q less their setpoints" begin
    for (Q_gen, expected) in ((0.6, 0.4), (0.2, 0.0))
        sys, b1, sources, condenser = _ref_bus_with_sources_and_condenser()
        for (devices, p, q) in (
            (
                PSY.StaticInjection[sources..., condenser],
                [0.3, -0.1, 0.0],
                [0.1, 0.1, expected],
            ),
            (
                PSY.StaticInjection[condenser, sources...],
                [0.0, 0.3, -0.1],
                [expected, 0.1, 0.1],
            ),
        )
            active_power = PF._split_active_power(
                devices, 0.2, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
            )
            @test isapprox(active_power, p; atol = 1e-12)
            @test isapprox(
                PF._split_reactive_power(
                    devices, active_power, Q_gen, b1,
                    PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
                ),
                q;
                atol = 1e-12,
            )
        end
        PF._power_redistribution_ref(
            sys, 0.2, Q_gen, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
            PF._build_bus_injector_map(_TEST_INJECTOR_PF, sys),
        )
        @test isapprox(
            get_reactive_power_setpoint(condenser, u"SU"),
            expected;
            atol = 1e-12,
        )
        @test get_reactive_power_setpoint.(sources, (u"SU",)) == [0.1, 0.1]
        written = get_reactive_power_setpoint.([sources..., condenser], (u"SU",))
        @test isapprox(sum(written), Q_gen; atol = 1e-12)
    end
end

@testset "split_reactive_power leaves the System unchanged" begin
    active_power = [0.2, 0.3, 0.5]
    sys, b2, gens = _pv_bus_with_units(active_power)
    PSY.set_reactive_power_setpoint!(gens[1], nothing)
    PSY.set_reactive_power_limits!(gens[2], (min = -0.05 * u"SU", max = 0.05 * u"SU"))
    before = _setpoints(gens)
    q = PF._split_reactive_power(
        gens, active_power, 0.6, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(sum(q), 0.6; atol = 1e-12)
    @test isequal(_setpoints(gens), before)
    p = PF._split_active_power(
        gens,
        1.4,
        nothing,
        b2,
        PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(sum(p), 1.4; atol = 1e-12)
    @test isequal(_setpoints(gens), before)
end

@testset "split_active_power follows participation factors" begin
    sys, b1, gens = _ref_bus_with_units([(0.0, 1.0), (0.0, 1.0)])
    PSY.set_active_power_setpoint!(gens[1], 0.2 * u"SU")
    PSY.set_active_power_setpoint!(gens[2], 0.3 * u"SU")
    devices = PSY.StaticInjection[gens...]
    before = _setpoints(devices)
    participation = Dict{Tuple{DataType, String}, Float64}(
        (ThermalStandard, PSY.get_name(gens[1])) => 1.0,
        (ThermalStandard, PSY.get_name(gens[2])) => 3.0,
    )
    P_gen = 1.0
    p = PF._split_active_power(
        devices, P_gen, participation, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    # The slack P_gen - (0.2 + 0.3) = 0.5 goes 1:3 on top of each unit's setpoint.
    @test isapprox(p, [0.2 + 0.5 * 1 / 4, 0.3 + 0.5 * 3 / 4]; atol = 1e-12)
    @test isapprox(sum(p), P_gen; atol = 1e-12)
    @test isequal(_setpoints(devices), before)

    # Without factors the split follows the active power limits, which are equal here.
    p = PF._split_active_power(
        devices, P_gen, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.5, 0.5]; atol = 1e-12)

    zero_participation = Dict{Tuple{DataType, String}, Float64}(
        (ThermalStandard, PSY.get_name(gens[1])) => 0.0,
    )
    @test_throws r"bus_1.*ThermalStandard thermal_standard_1" PF._split_active_power(
        devices, P_gen, zero_participation, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
end

@testset "split_active_power keeps a converter's DC power order" begin
    sys, b1, converter = _ref_bus_with_converter()
    thermal = _add_simple_thermal_standard!(sys, b1, 0.1, 0.0)
    devices = PSY.StaticInjection[converter, thermal]
    p = PF._split_active_power(
        devices, 0.5, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.3, 0.5 - 0.3]; atol = 1e-12)
    @test PSY.get_dc_power_setpoint(converter, u"SU") == 0.3
    @test PSY.get_active_power_setpoint(thermal, u"SU") == 0.1
end

# Two Sources, the only devices at PV bus 2, with Q setpoints 0.1 and 0.2 and no reactive
# power limits.
function _sources_only_pv_bus()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    sources = PSY.StaticInjection[
        _add_simple_source!(sys, b2, 0.5, 0.1),
        _add_simple_source!(sys, b2, -0.5, 0.2),
    ]
    for source in sources
        PSY.set_reactive_power_limits!(source, nothing)
    end
    return sys, b2, sources
end

@testset "split_reactive_power places the residual on Sources that are the only devices" begin
    sys, b2, sources = _sources_only_pv_bus()
    active_power = [0.5, -0.5]
    before = _setpoints(sources)
    # Without limits the first Source takes the whole residual 0.5 - 0.3.
    q = PF._split_reactive_power(
        sources, active_power, 0.5, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.3, 0.2]; atol = 1e-12)
    @test isapprox(sum(q), 0.5; atol = 1e-12)
    @test isequal(_setpoints(sources), before)

    # Sources that supply the bus Q keep their setpoints.
    q = PF._split_reactive_power(
        sources, active_power, 0.3, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(q, [0.1, 0.2]; atol = 1e-12)

    # Each Source takes its headroom (0.15 and 0.05), and the first, of equal range, takes the
    # remaining 0.3 past its limit.
    for source in sources
        PSY.set_reactive_power_limits!(source, (min = -0.25 * u"SU", max = 0.25 * u"SU"))
    end
    q =
        @test_logs (:warn, r"Bus bus_2: Q residual .* exceeds") match_mode = :any PF._split_reactive_power(
            sources, active_power, 0.8, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
        )
    @test isapprox(q, [0.55, 0.25]; atol = 1e-12)
    @test isapprox(sum(q), 0.8; atol = 1e-12)
end

@testset "split_active_power places the residual on Sources that are the only devices" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    sources = PSY.StaticInjection[
        _add_simple_source!(sys, b1, 0.5, 0.1),
        _add_simple_source!(sys, b1, -0.2, 0.2),
    ]
    before = _setpoints(sources)
    # A Source has no active power limits in the power flow, so the first takes the residual.
    p = PF._split_active_power(
        sources, 0.6, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.8, -0.2]; atol = 1e-12)
    p = PF._split_active_power(
        sources, 0.3, nothing, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.5, -0.2]; atol = 1e-12)

    # With participation factors, the Sources share the residual 0.6 - 0.3 by them.
    participation = Dict{Tuple{DataType, String}, Float64}(
        (Source, PSY.get_name(sources[1])) => 1.0,
        (Source, PSY.get_name(sources[2])) => 3.0,
    )
    p = PF._split_active_power(
        sources, 0.6, participation, b1, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(p, [0.5 + 0.3 / 4, -0.2 + 0.3 * 3 / 4]; atol = 1e-12)
    @test isequal(_setpoints(sources), before)
end

@testset "the PV redistribution errors when Sources disagree with the bus Q" begin
    sys, b2, sources = _sources_only_pv_bus()
    bus_injectors = PF._build_bus_injector_map(ACPowerFlow(), sys)
    before = _setpoints(sources)
    result =
        @test_throws r"Sources do not match Q requirements for PV bus bus_2:" PF._reactive_power_redistribution_pv(
            sys, 0.5, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors,
        )
    message = sprint(showerror, result.value)
    @test occursin("Source source_2 (Q = 0.1)", message)
    @test occursin("Source source_2_2 (Q = 0.2)", message)
    @test occursin(r"sum to Q = 0\.3", message)
    @test occursin("solved Q of the bus is 0.5", message)
    @test isequal(_setpoints(sources), before)

    # Sources that supply the bus Q keep their setpoints, which the export does not write.
    PF._reactive_power_redistribution_pv(
        sys, 0.3, b2, PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS, bus_injectors,
    )
    @test isequal(_setpoints(sources), before)

    @test_throws r"Sources do not match Q requirements for REF bus bus_2:" PF._check_sources_supply_reactive_power(
        sources, 0.5, b2, ACBusTypes.REF,
    )

    # A unit that does not regulate holds its Q, so the Sources must supply the rest.
    thermal = _fix_reactive_power!(_add_simple_thermal_standard!(sys, b2, 0.1, 0.0), 0.3)
    devices = PSY.StaticInjection[sources..., thermal]
    @test isnothing(
        PF._check_sources_supply_reactive_power(devices, 0.6, b2, ACBusTypes.PV),
    )
    result =
        @test_throws r"Sources do not match Q requirements for PV bus bus_2:" PF._check_sources_supply_reactive_power(
            devices, 0.5, b2, ACBusTypes.PV,
        )
    @test occursin("do not regulate hold Q = 0.3", sprint(showerror, result.value))
end

# A PV bus with a thermal unit (P 0.3, Q range) and a `RenewableNonDispatch` without a Q
# setpoint (P 0.2), which regulates through unbounded reactive limits.
function _pv_bus_with_regulating_renewable()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.02)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 10.0, 20.0)
    thermal = _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    renewable = RenewableNonDispatch(;
        name = "re_2",
        available = true,
        bus = b2,
        active_power_setpoint = 0.2,
        reactive_power_setpoint = nothing,
        rating = 1.0,
        prime_mover_type = PrimeMovers.PVe,
        power_factor_setpoint = 1.0,
        base_power = 100.0,
        input_basis = u"CU",
    )
    add_component!(sys, renewable)
    return sys, b2, thermal, renewable
end

@testset "update_system! leaves a RenewableNonDispatch without a Q setpoint regulating" begin
    sys, b2, thermal, renewable = _pv_bus_with_regulating_renewable()
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    ix = PF.get_bus_lookup(data)[2]
    Q_gen = data.bus_reactive_power_injections[ix, 1]
    @test !isapprox(Q_gen, 0.0; atol = 1e-3)
    shares = PF._split_reactive_power(
        PSY.StaticInjection[thermal, renewable], [0.3, 0.2], Q_gen, b2,
        PF.DEFAULT_MAX_REDISTRIBUTION_ITERATIONS,
    )
    @test isapprox(shares, Q_gen .* [0.3, 0.2] ./ 0.5; atol = 1e-9)

    PF.update_system!(sys, data)
    @test isnothing(get_reactive_power_setpoint(renewable, u"SU"))
    @test PF.get_reactive_power_limits_for_power_flow(renewable) == (min = -Inf, max = Inf)
    @test PF._regulates_voltage(renewable)
    @test isapprox(get_reactive_power_setpoint(thermal, u"SU"), shares[1]; atol = 1e-9)
    rebuilt = PowerFlowData(pf, sys)
    @test rebuilt.bus_type[ix, 1] == ACBusTypes.PV
    @test rebuilt.bus_reactive_power_bounds[ix, 1] == (-Inf, Inf)

    # The PSS/E exporter writes back onto its own copy of the system, so the unit keeps its
    # unbounded limits there and exports as regulating, not fixed at its share.
    sys, b2, thermal, renewable = _pv_bus_with_regulating_renewable()
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    exporter = PF.PSSEExporter(sys, :v33, mktempdir())
    PF.update_exporter!(exporter, data)
    exported = get_component(RenewableNonDispatch, exporter.system, "re_2")
    @test isnothing(get_reactive_power_setpoint(exported, u"SU"))
    @test PF._compute_reactive_power_limits(exporter, exported, nothing, 100.0) ==
          (min = -Inf, max = Inf)
    @test isnothing(get_reactive_power_setpoint(renewable, u"SU"))
end

@testset "a device without reactive limits is unbounded in the power flow" begin
    sys, b2, gens = _pv_bus_with_units([0.5])
    PSY.set_reactive_power_limits!(gens[1], nothing)
    @test PF.get_reactive_power_limits_for_power_flow(gens[1]) == (min = -Inf, max = Inf)
    @test PF.get_reactive_power_limits_for_power_flow(gens[1], u"NU") ==
          (min = -Inf, max = Inf)
end

@testset "AC write_results: Q_load includes switched-shunt withdrawal" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    pq_buses = sort(
        collect(get_components(x -> get_bustype(x) == ACBusTypes.PQ, ACBus, sys));
        by = get_number,
    )
    b = last(pq_buses)
    add_component!(
        sys,
        SwitchedAdmittance(; name = "sa_test", available = true, bus = b,
            number_engaged = [1], number_of_steps = [1], Y_increase = [0.0 + 0.2im]),
    )

    res = solve_power_flow(ACPowerFlow(), sys)
    bus_df = res["bus_results"]
    fl = res["flow_results"]
    row = only(eachrow(filter(:bus_number => ==(get_number(b)), bus_df)))
    p_br =
        sum(fl.P_from_to[fl.bus_from .== get_number(b)]; init = 0.0) +
        sum(fl.P_to_from[fl.bus_to .== get_number(b)]; init = 0.0)
    q_br =
        sum(fl.Q_from_to[fl.bus_from .== get_number(b)]; init = 0.0) +
        sum(fl.Q_to_from[fl.bus_to .== get_number(b)]; init = 0.0)
    # Q_net must balance against the branch flows leaving the bus; before the fix, Q_load
    # omitted the shunt's withdrawal and this residual was off by ~-B*Vm^2*base_power.
    @test isapprox(row.P_net, p_br; atol = 1e-3)
    @test isapprox(row.Q_net, q_br; atol = 1e-3)
end

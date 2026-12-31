function flows_from_dataframe(flow_results_df::DataFrame,
    arc_lookup::Dict{Tuple{Int, Int}, Int},
    direction::Symbol = :P_from_to,
)
    flows = fill(NaN, length(arc_lookup))
    for row in eachrow(flow_results_df)
        flows[arc_lookup[(row.bus_from, row.bus_to)]] = row[direction]
    end
    @assert !any(isnan.(flows))
    return flows
end

@testset "SINGLE PERIOD power flows evaluation: ABA, PTDF, VirtualPTDF" begin
    # get system
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)

    # get indices
    buses = collect(PSY.get_components(PSY.ACBus, sys))

    # get sorted indices for branches
    branches = collect(PSY.get_available_components(PSY.ACBranch, sys))
    from_bus = [PSY.get_number(PSY.get_arc(x).from) for x in branches]

    # get reference values: flows and angles.
    # See issue 210: would be better to compare against external program.
    data = PowerFlowData(DCPowerFlow(; correct_bustypes = true), sys)
    power_injections =
        deepcopy(data.bus_active_power_injections - data.bus_active_power_withdrawals)
    matrix_data = lu(data.power_network_matrix.data) # LU factorization of ABA
    aux_network_matrix = deepcopy(data.aux_network_matrix)    # BA matrix

    valid_ix = setdiff(
        1:length(power_injections),
        PNM.get_ref_bus_position(data.aux_network_matrix),
    )
    ref_bus_angles = deepcopy(data.bus_angles)
    ref_flow_values = deepcopy(data.arc_active_power_flow_from_to)

    ref_bus_angles[valid_ix] = matrix_data \ power_injections[valid_ix]
    ref_flow_values = transpose(aux_network_matrix.data) * ref_bus_angles

    basepower = PSY.get_base_power(sys, u"NU")
    arc_lookup = PF.get_arc_lookup(data)
    # CASE 1: ABA and BA matrices
    solved_data_ABA = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    ABA_branch_flows = solved_data_ABA["1"]["flow_results"]
    @test isapprox(
        1 / basepower .* flows_from_dataframe(ABA_branch_flows, arc_lookup, :P_from_to),
        ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(
        1 / basepower .* flows_from_dataframe(ABA_branch_flows, arc_lookup, :P_to_from),
        -ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(solved_data_ABA["1"]["bus_results"].θ, ref_bus_angles, atol = 1e-6)

    # CASE 2: PTDF and ABA MATRICES
    solved_data_PTDF = solve_power_flow(
        PTDFDCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    PTDF_branch_flows = solved_data_PTDF["1"]["flow_results"]
    @test isapprox(
        1 / basepower .* flows_from_dataframe(PTDF_branch_flows, arc_lookup, :P_from_to),
        ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(
        1 / basepower .* flows_from_dataframe(PTDF_branch_flows, arc_lookup, :P_to_from),
        -ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(solved_data_PTDF["1"]["bus_results"].θ, ref_bus_angles, atol = 1e-6)

    # CASE 3: VirtualPTDF and ABA MATRICES
    solved_data_vPTDF = solve_power_flow(
        vPTDFDCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    vPTDF_branch_flows = solved_data_vPTDF["1"]["flow_results"]
    @test isapprox(
        1 / basepower .* flows_from_dataframe(vPTDF_branch_flows, arc_lookup, :P_from_to),
        ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(
        1 / basepower .* flows_from_dataframe(vPTDF_branch_flows, arc_lookup, :P_to_from),
        -ref_flow_values,
        atol = 1e-6,
    )
    @test isapprox(solved_data_vPTDF["1"]["bus_results"].θ, ref_bus_angles, atol = 1e-6)
end

# The taps can carry the schedule, so AC and DC transfer the same power.
function _wide_tap_lcc_system()
    sys, lcc = simple_lcc_system()
    set_rectifier_tap_limits!(lcc, (min = 0.2, max = 1.5))
    set_inverter_tap_limits!(lcc, (min = 0.2, max = 1.5))
    return sys, lcc
end

@testset "DC power flow with an LCC" begin
    # DC holds the LCC at the schedule AC solves to (transfer_setpoint), so its terminal
    # powers equal AC's.
    sys, lcc = _wide_tap_lcc_system()
    @assert get_base_power(sys, u"NU") == 100.0 "Test system base power changed."
    ac = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    @test solve_power_flow!(ac)
    @test ac.lcc.arc_active_power_flow_from_to[1, 1] ≈
          get_power_transfer_setpoint(lcc, u"SU")
    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        results =
            solve_power_flow(T(; correct_bustypes = true), sys, PF.FlowReporting.ARC_FLOWS)
        lcc_df = results["1"]["lcc_results"]
        @test isapprox(
            lcc_df[1, :P_from_to],
            100.0 * ac.lcc.arc_active_power_flow_from_to[1, 1];
            atol = 1e-6,
        )
        @test isapprox(
            lcc_df[1, :P_to_from],
            100.0 * ac.lcc.arc_active_power_flow_to_from[1, 1];
            atol = 1e-6,
        )
    end
end

@testset "DC power flow with a current-mode LCC" begin
    # PSS/E MDC=2: 62.5 A (0.0625 kA) at VSCHD = 800 kV holds the inverter at 50 MW and the rectifier at
    # 50 MW + R·I² (I = 0.5 pu, R = 0.05 pu on the system base).
    sys, lcc = _wide_tap_lcc_system()
    set_control_mode!(lcc, PSY.LCCControlMode.CURRENT)
    set_current_transfer_setpoint!(lcc, 0.0625)
    ac = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    @test solve_power_flow!(ac)
    @test ac.lcc.i_dc[1, 1] ≈ 0.5
    @test ac.lcc.arc_active_power_flow_from_to[1, 1] ≈ 0.5125 atol = 1e-6
    @test ac.lcc.arc_active_power_flow_to_from[1, 1] ≈ -0.5 atol = 1e-6
    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        results =
            solve_power_flow(T(; correct_bustypes = true), sys, PF.FlowReporting.ARC_FLOWS)
        lcc_df = results["1"]["lcc_results"]
        @test lcc_df[1, :P_from_to] ≈ 51.25 atol = 1e-6
        @test lcc_df[1, :P_to_from] ≈ -50.0 atol = 1e-6
    end
end

@testset "DC power flow with an LCC: i_dc initialization edge cases" begin
    sys, lcc = _wide_tap_lcc_system()
    PSY.set_r!(lcc, 0.0)

    # In the normalized initialization equation R * I_dc^2 + I_dc - P_set = 0,
    # zero resistance reduces to I_dc = P_set.
    PSY.set_power_transfer_setpoint!(lcc, 0.25 * u"CU")
    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        data = PowerFlowData(T(; correct_bustypes = true), sys)
        @test !isnan(data.lcc.i_dc[1, 1])
        @test isapprox(data.lcc.i_dc[1, 1], data.lcc.p_set[1, 1]; atol = 1e-12)
    end

    # Zero setpoint should also initialize safely (no NaN).
    PSY.set_power_transfer_setpoint!(lcc, 0.0 * u"CU")
    data = PowerFlowData(DCPowerFlow(; correct_bustypes = true), sys)
    @test !isnan(data.lcc.i_dc[1, 1])
    @test iszero(data.lcc.i_dc[1, 1])
end

# TODO LCC DC test case with nonzero loss.

@testset "DC power flow: solve runs" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        line_name, flow = power_flow_with_units(sys, T)
        @test line_name !== nothing
        @test isfinite(flow)
    end
end

function set_zip_load_in_mva!(sys::PSY.System, tp::Tuple{Float64, Float64, Float64})
    load = only(get_components(StandardLoad, sys))
    set_zip_loads_active_power!(load, tp)
end

function set_zip_loads_active_power!(
    load::StandardLoad,
    tp::Tuple{Float64, Float64, Float64},
)
    set_constant_active_power!(load, tp[1] * u"MW")
    set_impedance_active_power!(load, tp[2] * u"MW")
    set_current_active_power!(load, tp[3] * u"MW")
end

@testset "DC power flow: StandardLoad" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    # change all loads to StandardLoad
    dc_baseline = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    load = first(get_components(PowerLoad, sys))
    P = PSY.get_active_power(load, u"NU")
    println("original load draws: ", P, " MVA")
    remove_component!(sys, load)
    new_load = PSY.StandardLoad(;
        name = get_name(load),
        available = true,
        bus = PSY.get_bus(load),
        base_power = PSY.get_base_power(load, u"NU"),
        constant_active_power = 0.0,
        constant_reactive_power = 0.0,
        impedance_active_power = 0.0,
        impedance_reactive_power = 0.0,
        current_active_power = 0.0,
        current_reactive_power = 0.0,
        max_constant_active_power = PSY.get_max_active_power(load, u"NU"),
        max_constant_reactive_power = PSY.get_max_reactive_power(load, u"NU"),
        max_impedance_active_power = PSY.get_max_active_power(load, u"NU"),
        max_impedance_reactive_power = PSY.get_max_reactive_power(load, u"NU"),
        max_current_active_power = PSY.get_max_active_power(load, u"NU"),
        max_current_reactive_power = PSY.get_max_reactive_power(load, u"NU"),
        input_basis = u"CU",
    )
    add_component!(sys, new_load)
    set_zip_load_in_mva!(sys, (0.0, P, 0.0))
    impedance_solved = solve_power_flow(DCPowerFlow(), sys, PF.FlowReporting.ARC_FLOWS)
    set_zip_load_in_mva!(sys, (0.0, 0.0, P))
    current_solved = solve_power_flow(DCPowerFlow(), sys, PF.FlowReporting.ARC_FLOWS)

    @test isapprox(
        dc_baseline["1"]["bus_results"],
        impedance_solved["1"]["bus_results"],
        atol = 1e-6,
    )
    @test isapprox(
        dc_baseline["1"]["bus_results"],
        current_solved["1"]["bus_results"],
        atol = 1e-6,
    )

    set_zip_load_in_mva!(sys, (P * 0.2, P * 0.3, P * 0.5))
    combined_solved = solve_power_flow(DCPowerFlow(), sys, PF.FlowReporting.ARC_FLOWS)
    @test isapprox(
        dc_baseline["1"]["bus_results"],
        combined_solved["1"]["bus_results"],
        atol = 1e-6,
    )
end

@testset "DC arc_angle_differences validation" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        data = PowerFlowData(T(; correct_bustypes = true), sys)
        solve_power_flow!(data)
        validate_arc_angle_differences(data, [1])
    end

    # DataFrame column check
    results = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    @test :angle_difference in propertynames(results["1"]["flow_results"])
end

@testset "DC branch losses estimation" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    base_power = PSY.get_base_power(sys, u"NU")

    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        data = PowerFlowData(T(; correct_bustypes = true), sys)
        results = solve_power_flow(data, sys, PF.FlowReporting.ARC_FLOWS)

        # P_losses should be non-negative and non-trivially zero.
        flow_df = results["1"]["flow_results"]
        @test all(flow_df[!, :P_losses] .>= 0.0)
        @test any(flow_df[!, :P_losses] .> 0.0)

        # Q_losses must remain zero for DC.
        @test all(flow_df[!, :Q_losses] .== 0.0)

        # Validate P_losses = R * flow^2 (scaled by base_power).
        validate_dc_branch_losses(data, results, base_power, [1])
    end
end

@testset "DC arc active power losses: loss = r * flow^2" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)

    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        data = PowerFlowData(T(; correct_bustypes = true), sys)
        solve_power_flow!(data)

        # The field should be populated after solve.
        @test !isnothing(data.arc_active_power_losses)
        losses = data.arc_active_power_losses

        # Recompute expected losses from resistances and flows.
        Rs = PF._get_arc_resistances(data)
        expected = Rs .* data.arc_active_power_flow_from_to .^ 2
        @test isapprox(losses, expected; atol = 1e-12)

        # Losses must be non-negative.
        @test all(losses .>= 0.0)
    end
end

@testset "DC power flow: slack bus balances active power on imbalanced systems" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    # Introduce a deliberate imbalance by scaling one load up.
    load = first(get_components(PSY.PowerLoad, sys))
    set_active_power!(load, 2.0 * get_active_power(load, u"SU") * u"SU")

    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        results =
            solve_power_flow(T(; correct_bustypes = true), sys, PF.FlowReporting.ARC_FLOWS)
        bus_results = results["1"]["bus_results"]
        total_gen = sum(bus_results.P_gen)
        total_load = sum(bus_results.P_load)
        total_net = sum(bus_results.P_net)

        # The slack bus should absorb the imbalance so total generation matches total load.
        @test isapprox(total_gen, total_load; atol = 1e-6)
        @test isapprox(total_net, 0.0; atol = 1e-6)

        # The reference bus (bus 1 in c_sys14) P_gen must differ from the original setpoint.
        ref_gen = bus_results[bus_results.bus_number .== 1, :P_gen][1]
        @test !iszero(ref_gen)
    end
end

@testset "DC branch-level losses with BRANCH_FLOWS reporting" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    base_power = PSY.get_base_power(sys, u"NU")

    for T in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        results = solve_power_flow(
            T(; correct_bustypes = true),
            sys,
            PF.FlowReporting.BRANCH_FLOWS,
        )
        flow_df = results["1"]["flow_results"]

        # P_losses column must exist and be non-negative.
        @test :P_losses in propertynames(flow_df)
        @test all(flow_df[!, :P_losses] .>= 0.0)
        @test any(flow_df[!, :P_losses] .> 0.0)

        # Q_losses must be zero for DC.
        @test all(flow_df[!, :Q_losses] .== 0.0)
    end
end

@testset "DC solve parity across barrier rewiring" begin
    # Guards the function-barrier refactor (_run_aba_solve!/_run_ptdf_solve!/
    # _run_vptdf_solve!): a repeated solve on the same `data` must reuse the
    # cached factorization/scratch and reproduce the same flows. DC solves are
    # FP-nondeterministic at ~1e-13, so compare with isapprox, never ==.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        solve_power_flow!(data)
        flows_before = copy(data.arc_active_power_flow_from_to)
        solve_power_flow!(data)
        @test isapprox(data.arc_active_power_flow_from_to, flows_before; atol = 1e-10)
    end
end

# `(aba_matrix, run!)` for a DC-family `data`, dispatched on its concrete type rather than
# an `isa`/ternary chain on `pf`.
_dc_test_pieces(data::PF.ABAPowerFlowData) = (data.power_network_matrix, PF._run_aba_solve!)
_dc_test_pieces(data::PF.PTDFPowerFlowData) = (data.aux_network_matrix, PF._run_ptdf_solve!)
_dc_test_pieces(data::PF.vPTDFPowerFlowData) =
    (data.aux_network_matrix, PF._run_vptdf_solve!)

@testset "DC solver_cache slot is concrete through _dc_solve!" begin
    # `_dc_solve!` dispatches on the solver-cache slot's concrete type instead of returning
    # `(cache, scratch)` from the abstract `RefValue{Union{Nothing,SolverCache}}` slot.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        backend = PF.resolve_linear_solver_backend(nothing)
        aba_matrix, run! = _dc_test_pieces(data)
        rt_empty = Base.return_types(
            PF._dc_solve!,
            (typeof(data), typeof(data.solver_cache[]), typeof(backend),
                typeof(aba_matrix), typeof(run!)),
        )
        @test rt_empty == [Nothing]
        solve_power_flow!(data)
        rt_built = Base.return_types(
            PF._dc_solve!,
            (typeof(data), typeof(data.solver_cache[]), typeof(backend),
                typeof(aba_matrix), typeof(run!)),
        )
        @test rt_built == [Nothing]
    end
end

@testset "DC solve factors ABA once, with the solve backend" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    expected = Dict{String, DataType}("KLU" => PF.PNM.KLULinSolveCache{Float64, Int64})
    if PF.PNM._has_apple_accelerate_backend()
        expected["AppleAccelerateLU"] = PF.PNM.AAFactorCache{Float64}
    end
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow()),
        (name, cache_type) in expected

        data = PowerFlowData(pf, sys)
        aba_matrix, _ = _dc_test_pieces(data)
        @test !PF.PNM.is_factorized(aba_matrix)
        solve_power_flow!(data; linear_solver = name)
        cache = data.solver_cache[].cache
        @test typeof(cache) == cache_type
        solve_power_flow!(data; linear_solver = name)
        @test data.solver_cache[].cache === cache
    end
end

@testset "Switching linear_solver backend on the same data errors" begin
    # Only meaningful where a second backend exists alongside KLU (AppleAccelerate, macOS only).
    if Sys.isapple()
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        data = PowerFlowData(DCPowerFlow(), sys)
        solve_power_flow!(data; linear_solver = "KLU")
        @test_throws ErrorException solve_power_flow!(
            data;
            linear_solver = "AppleAccelerateLU",
        )
    end
end

@testset "\"Dense\" linear_solver is rejected up front, not a MethodError mid-solve" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    @test_throws ArgumentError PF.resolve_linear_solver_backend("Dense")
    data = PowerFlowData(DCPowerFlow(), sys)
    @test_throws ArgumentError solve_power_flow!(data; linear_solver = "Dense")
end

@testset "vPTDF DC flows come from the angle solve, on one island and on two" begin
    for sys in (
        PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false),
        _make_two_island_system(),
    )
        vdata = PowerFlowData(vPTDFDCPowerFlow(; calculate_loss_factors = true), sys)
        solve_power_flow!(vdata)
        aba = PowerFlowData(DCPowerFlow(), sys)
        solve_power_flow!(aba)
        @test isapprox(
            vdata.arc_active_power_flow_from_to,
            aba.arc_active_power_flow_from_to;
            atol = 1e-10,
        )
        @test isempty(PNM.get_cache(vdata.power_network_matrix))
        ptdf = PowerFlowData(PTDFDCPowerFlow(; calculate_loss_factors = true), sys)
        solve_power_flow!(ptdf)
        @test isapprox(vdata.loss_factors, ptdf.loss_factors; atol = 1e-10)
    end
end

@testset "vPTDFDCPowerFlow linear_solver" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)

    @test PF.get_linear_solver(vPTDFDCPowerFlow(; linear_solver = "KLU")) == "KLU"
    @test PF.get_linear_solver(vPTDFDCPowerFlow()) == PNM._default_linear_solver()
    @test_throws ErrorException vPTDFDCPowerFlow(; linear_solver = "NotASolver")
    @test_throws ArgumentError vPTDFDCPowerFlow(; linear_solver = "Dense")

    default_data = PowerFlowData(vPTDFDCPowerFlow(), sys)
    klu_data = PowerFlowData(vPTDFDCPowerFlow(; linear_solver = "KLU"), sys)
    solve_power_flow!(default_data)
    solve_power_flow!(klu_data)
    @test isapprox(
        klu_data.arc_active_power_flow_from_to,
        default_data.arc_active_power_flow_from_to;
        atol = 1e-9,
    )
    @test isapprox(klu_data.bus_angles, default_data.bus_angles; atol = 1e-9)
    # The wrappers forward `linear_solver = nothing`, which falls back to the model's setting.
    @test PF._vptdf_linear_solver(klu_data, nothing) == "KLU"
    @test PF._vptdf_linear_solver(klu_data, "KLU") == "KLU"
end

@testset "DC power flow: a pocket joined only by zero susceptance" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    zero_x = ("Line1", "Line2", "Line11")
    for name in zero_x
        line = PSY.get_component(PSY.Line, sys, name)
        PSY.set_x!(line, 0.0 * PSY.u"SU")
        PSY.set_r!(line, 0.05 * PSY.u"SU")
    end
    # With these reactances the factorization accepts the singular matrix.
    rng = Random.MersenneTwister(3)
    for line in PSY.get_components(PSY.Line, sys)
        PSY.get_name(line) in zero_x && continue
        PSY.set_x!(line, (0.02 + 0.2 * rand(rng)) * PSY.u"SU")
    end
    @test_throws PF.UngroundedDCNetworkError solve_power_flow(DCPowerFlow(), sys)
    # The PTDF matrices reject the network when they are built.
    for pf in (PF.PTDFDCPowerFlow(), PF.vPTDFDCPowerFlow())
        @test_throws LinearAlgebra.SingularException solve_power_flow(pf, sys)
    end
    # The message names buses of the pocket.
    err = try
        solve_power_flow(DCPowerFlow(), sys)
    catch e
        e
    end
    @test !isempty(err.buses)
    @test occursin(string(first(err.buses)), sprint(showerror, err))
    # The AC network is valid: only the DC start is not possible.
    data = PF.PowerFlowData(ACPowerFlow(), sys)
    @test !PF._dc_power_flow_fallback!(data, 1)
end

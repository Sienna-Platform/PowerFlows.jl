@testset "Lossy DCLF: default matches explicit lossy_flows=false" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    default_result = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    explicit_false = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true, lossy_flows = false),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    # Tight isapprox rather than exact `==`: the default and explicit-false
    # paths are numerically equivalent but the sparse linear-algebra backend
    # is not bit-deterministic across solves (~1e-13 noise).
    @test isapprox(
        default_result["1"]["flow_results"].P_from_to,
        explicit_false["1"]["flow_results"].P_from_to;
        atol = TIGHT_TOLERANCE,
    )
end

@testset "Lossy DCLF: lossy_flows=true gives different and asymmetric flows" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    lossless = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    lossy = solve_power_flow(
        DCPowerFlow(; correct_bustypes = true, lossy_flows = true),
        sys,
        PF.FlowReporting.ARC_FLOWS,
    )
    # Flows should differ (c_sys14 has nonzero resistance).
    @test lossless["1"]["flow_results"].P_from_to != lossy["1"]["flow_results"].P_from_to
    # Lossy model reports asymmetric flows: P_to_from != -P_from_to
    lossy_flows = lossy["1"]["flow_results"]
    @test lossy_flows.P_to_from != -lossy_flows.P_from_to
    # Loss conservation: P_from_to + P_to_from ≈ P_losses
    @test isapprox(
        lossy_flows.P_from_to .+ lossy_flows.P_to_from,
        lossy_flows.P_losses;
        atol = 1e-6,
    )
    # Lossless model still has symmetric flows.
    lossless_flows = lossless["1"]["flow_results"]
    @test lossless_flows.P_to_from == -lossless_flows.P_from_to
end

@testset "Lossy DCLF: arc_lossy_admittance fields" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)

    # Without lossy_flows: arc admittance fields should be nothing.
    data_no_loss = PowerFlowData(DCPowerFlow(; correct_bustypes = true), sys)
    @test isnothing(data_no_loss.arc_lossy_admittance_from_to)
    @test isnothing(data_no_loss.arc_lossy_admittance_to_from)

    # With lossy_flows: arc admittance fields should be set.
    data_lossy =
        PowerFlowData(DCPowerFlow(; correct_bustypes = true, lossy_flows = true), sys)
    @test !isnothing(data_lossy.arc_lossy_admittance_from_to)
    @test !isnothing(data_lossy.arc_lossy_admittance_to_from)
end

@testset "Lossy DCLF: multi-period" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        DCPowerFlow(;
            correct_bustypes = true,
            lossy_flows = true,
            time_steps = 3,
        ),
        sys,
    )
    # Replicate time step 1 data (injections/withdrawals) to all time steps.
    for col in 2:3
        data.bus_active_power_injections[:, col] .=
            data.bus_active_power_injections[:, 1]
        data.bus_active_power_withdrawals[:, col] .=
            data.bus_active_power_withdrawals[:, 1]
    end
    solve_power_flow!(data)
    # All time steps should produce identical results (same system state).
    @test isapprox(data.arc_active_power_flow_from_to[:, 1],
        data.arc_active_power_flow_from_to[:, 2])
    @test isapprox(data.arc_active_power_flow_from_to[:, 1],
        data.arc_active_power_flow_from_to[:, 3])
end

@testset "Lossy DCLF: AC and PTDF data have no lossy admittances" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    ac_data = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    @test isnothing(ac_data.arc_lossy_admittance_from_to)
    ptdf_data = PowerFlowData(PTDFDCPowerFlow(; correct_bustypes = true), sys)
    @test isnothing(ptdf_data.arc_lossy_admittance_from_to)
end

function _build_arc_flow_map(data::PowerFlowData, sys::PSY.System)
    arc_tuples = PNM.get_arc_axis(data.aux_network_matrix)
    p_from_to = data.arc_active_power_flow_from_to[:, 1] .* PSY.get_base_power(sys, u"NU")
    p_to_from = data.arc_active_power_flow_to_from[:, 1] .* PSY.get_base_power(sys, u"NU")
    p_losses = data.arc_active_power_losses[:, 1] .* PSY.get_base_power(sys, u"NU")
    return Dict(
        arc => (
            P_from_to = p_from_to[ix],
            P_to_from = p_to_from[ix],
            P_losses = p_losses[ix],
        ) for (ix, arc) in enumerate(arc_tuples)
    )
end

function _compare_arc_flows_to_psse_csv(
    data::PowerFlowData,
    sys::PSY.System,
    psse_csv_path::String;
    atol::Float64 = 1e-6,
    rtol::Float64 = 2e-6,
)
    @test isfile(psse_csv_path)
    psse_df = CSV.read(psse_csv_path, DataFrame)
    arc_map = _build_arc_flow_map(data, sys)

    @test nrow(psse_df) == length(arc_map)

    for row in eachrow(psse_df)
        from_bus = row[Symbol("FromBus#")]
        to_bus = row[Symbol("ToBus#")]
        p_ij = row[Symbol("Pij(MW)")]
        p_ji = row[Symbol("Pji(MW)")]
        p_loss = row[Symbol("Ploss(MW)")]

        if haskey(arc_map, (from_bus, to_bus))
            arc = arc_map[(from_bus, to_bus)]
            @test isapprox(arc.P_from_to, p_ij; atol = atol, rtol = rtol)
            @test isapprox(arc.P_to_from, p_ji; atol = atol, rtol = rtol)
            @test isapprox(arc.P_losses, p_loss; atol = atol, rtol = rtol)
        elseif haskey(arc_map, (to_bus, from_bus))
            arc = arc_map[(to_bus, from_bus)]
            @test isapprox(arc.P_from_to, p_ji; atol = atol, rtol = rtol)
            @test isapprox(arc.P_to_from, p_ij; atol = atol, rtol = rtol)
            @test isapprox(arc.P_losses, p_loss; atol = atol, rtol = rtol)
        else
            @test false
        end
    end
end

@testset "Lossy DCLF: exported 2-area RAW arc flows match PSS/e results" begin
    export_dir = joinpath(TEST_DATA_DIR, "2area-5-bus-system", "export_1_1")
    raw_path = joinpath(export_dir, "export_1_1.raw")
    @test isfile(raw_path)

    sys = system_from_openapi(PFP.PowerModelsData(raw_path); runchecks = false)
    data = PowerFlowData(
        DCPowerFlow(; correct_bustypes = true, lossy_flows = true),
        sys,
    )

    psse_csv_path = joinpath(
        TEST_DATA_DIR,
        "2area-5-bus-system",
        "export_1_1_psse_dcpf_results.csv",
    )

    solve_power_flow!(data)
    _compare_arc_flows_to_psse_csv(data, sys, psse_csv_path; atol = 1e-6, rtol = 2e-6)
end

# Buses 1 and 2 carry injections. Bus 3 is bare, so `DegreeTwoReduction` merges L13 and L23
# into one chain. L23 is stored 2 -> 3, so it runs against the chain direction.
function _reversed_segment_chain_system()
    sys = PSY.System(100.0)
    buses = Dict{Int, PSY.ACBus}()
    for (number, bustype) in
        ((1, PSY.ACBusTypes.REF), (2, PSY.ACBusTypes.PQ), (3, PSY.ACBusTypes.PQ))
        b = PSY.ACBus(; input_basis = u"CU",
            number = number,
            name = "b$number",
            available = true,
            bustype = bustype,
            angle = 0.0,
            magnitude = 1.0,
            voltage_limits = (min = 0.9, max = 1.1),
            base_voltage = 230.0,
        )
        PSY.add_component!(sys, b)
        buses[number] = b
    end
    for (name, from, to, r, x) in (("L13", 1, 3, 0.02, 0.10), ("L23", 2, 3, 0.03, 0.12))
        arc = PSY.Arc(; from = buses[from], to = buses[to])
        PSY.add_component!(sys, arc)
        PSY.add_component!(
            sys,
            PSY.Line(;
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = arc,
                r = r,
                x = x,
                b = (from = 0.0, to = 0.0),
                rating = 4.0,
                angle_limits = (min = -pi, max = pi), input_basis = u"CU",
            ),
        )
    end
    PSY.add_component!(
        sys,
        PSY.PowerLoad(;
            name = "load2",
            available = true,
            bus = buses[2],
            active_power = 1.0,
            reactive_power = 0.2,
            base_power = 100.0,
            max_active_power = 1.0,
            max_reactive_power = 0.2, input_basis = u"CU",
        ),
    )
    PSY.add_component!(
        sys,
        PSY.ThermalStandard(;
            name = "gen1",
            available = true,
            status = PSY.OperationalStates.ONLINE,
            bus = buses[1],
            active_power = 1.05,
            reactive_power = 0.25,
            rating = 5.0,
            active_power_limits = (min = 0.0, max = 5.0),
            reactive_power_limits = (min = -5.0, max = 5.0),
            ramp_limits = nothing,
            operation_cost = PSY.ThermalGenerationCost(nothing),
            base_power = 100.0,
            time_limits = nothing,
            prime_mover_type = PSY.PrimeMovers.OT,
            fuel = PSY.ThermalFuels.OTHER, input_basis = u"CU",
        ),
    )
    return sys
end

@testset "Lossy DCLF: reversed series segment swaps from/to flows" begin
    sys = _reversed_segment_chain_system()
    reductions() = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
        reduce_reactive_power_injectors = false,
    )]
    nrd = PNM.get_network_reduction_data(PNM.Ybus(sys; network_reductions = reductions()))
    chain = only(values(PNM.get_series_branch_map(nrd)))
    orientations = PNM.get_segment_orientations(chain)
    # Guard: the fixture must contain a reversed segment, or the test passes vacuously.
    @test :ToFrom in orientations

    pf() = DCPowerFlow(; lossy_flows = true, network_reductions = reductions())
    arc_flows =
        solve_power_flow(pf(), sys, PF.FlowReporting.ARC_FLOWS)["1"]["flow_results"]
    branch_flows =
        solve_power_flow(pf(), sys, PF.FlowReporting.BRANCH_FLOWS)["1"]["flow_results"]
    @test size(arc_flows, 1) == 1
    arc_P_from_to = only(arc_flows.P_from_to)
    arc_P_to_from = only(arc_flows.P_to_from)
    # The lossy arc flows are asymmetric, so negation and swap give different values.
    @test !isapprox(arc_P_to_from, -arc_P_from_to; atol = 1e-8)

    for (segment, orientation) in zip(chain, orientations)
        row =
            only(eachrow(branch_flows[branch_flows.flow_name .== PNM.get_name(segment), :]))
        if orientation == :ToFrom
            @test isapprox(row.P_from_to, arc_P_to_from; atol = TIGHT_TOLERANCE)
            @test isapprox(row.P_to_from, arc_P_from_to; atol = TIGHT_TOLERANCE)
        else
            @test isapprox(row.P_from_to, arc_P_from_to; atol = TIGHT_TOLERANCE)
            @test isapprox(row.P_to_from, arc_P_to_from; atol = TIGHT_TOLERANCE)
        end
    end
end

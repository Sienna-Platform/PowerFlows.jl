_flow_row_name(::Type{<:PSY.ACTransmission}, name::String, ::Int) = name
_flow_row_name(::Type{<:PSY.ThreeWindingTransformer}, name::String, circuit::Int) =
    "$(name)_winding_$(circuit)"

# Compare every branch output row with the `write_results` BRANCH_FLOWS row of the same name.
function _test_rows_match_flow_results(rows, flow_results, base_power, time_step)
    by_name = Dict(r.flow_name => r for r in eachrow(flow_results))
    n_rows = 0
    for ((U, circuit), group) in rows
        for (i, name) in enumerate(PF.get_names(group))
            r = by_name[_flow_row_name(U, name, circuit)]
            @test isapprox(
                PF.output_array(PF.PowerFlowBranchActivePowerFromTo, group)[i, time_step],
                r.P_from_to / base_power;
                atol = 1e-9,
            )
            @test isapprox(
                PF.output_array(PF.PowerFlowBranchActivePowerToFrom, group)[i, time_step],
                r.P_to_from / base_power;
                atol = 1e-9,
            )
            @test isapprox(
                PF.output_array(PF.PowerFlowBranchActivePowerLoss, group)[i, time_step],
                r.P_losses / base_power;
                atol = 1e-9,
            )
            @test isapprox(
                PF.output_array(PF.PowerFlowBranchReactivePowerFromTo, group)[i, time_step],
                r.Q_from_to / base_power;
                atol = 1e-9,
            )
            @test isapprox(
                PF.output_array(PF.PowerFlowBranchReactivePowerToFrom, group)[i, time_step],
                r.Q_to_from / base_power;
                atol = 1e-9,
            )
            n_rows += 1
        end
    end
    @test n_rows == size(flow_results, 1)
end

_is_three_winding(::Type{<:PSY.ThreeWindingTransformer}) = true
_is_three_winding(::Type) = false

@testset "bus axis labels round-trip, c_sys14 AC" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    labels = PF.bus_axis_labels(data, sys)
    @test length(labels) == length(PSY.get_components(PSY.ACBus, sys))
    @test PF.bus_row_index(data, sys, labels) == 1:length(labels)
    numbers = [string(PSY.get_number(PSY.get_bus(sys, l))) for l in labels]
    @test PF.bus_row_index(data, sys, numbers) == 1:length(labels)
    @test_throws ArgumentError PF.bus_row_index(data, sys, ["no such bus"])

    solve_power_flow!(data)
    rows = PF.branch_output_rows(data)
    res = write_results(pf, sys, data, 1, PF.FlowReporting.BRANCH_FLOWS)
    _test_rows_match_flow_results(
        rows, res["flow_results"], PSY.get_base_power(sys, u"NU"), 1)
end

@testset "branch output rows with 3WT and parallel lines, AC and DC" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    pf = ACPowerFlow{PF.TrustRegionACPowerFlow}(; correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    rows = PF.branch_output_rows(data)
    three_winding = [k for k in keys(rows) if _is_three_winding(k[1])]
    @test sort(last.(three_winding)) == [1, 2, 3]
    res = write_results(pf, sys, data, 1, PF.FlowReporting.BRANCH_FLOWS)
    _test_rows_match_flow_results(
        rows, res["flow_results"], PSY.get_base_power(sys, u"NU"), 1)

    pf_dc = PF.DCPowerFlow(; time_steps = 2)
    data_dc = PowerFlowData(pf_dc, sys)
    PF.get_bus_active_power_injections(data_dc)[:, 2] .*= 0.5
    solve_power_flow!(data_dc)
    rows_dc = PF.branch_output_rows(data_dc)
    res_dc = write_results(data_dc, sys, PF.FlowReporting.BRANCH_FLOWS)
    for t in 1:2
        _test_rows_match_flow_results(
            rows_dc, res_dc["$t"]["flow_results"], PSY.get_base_power(sys, u"NU"), t)
    end
    group = first(values(rows_dc))
    @test PF.output_array(PF.PowerFlowBranchActivePowerFromTo, group)[:, 2] !=
          PF.output_array(PF.PowerFlowBranchActivePowerFromTo, group)[:, 1]
end

@testset "bus axis after degree-two reduction" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    pf = ACPowerFlow{PF.TrustRegionACPowerFlow}(;
        correct_bustypes = true,
        network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )],
    )
    data = PowerFlowData(pf, sys)
    bus_lookup = PF.get_bus_lookup(data)
    labels = PF.bus_axis_labels(data, sys)
    @test Set(labels) ==
          Set(PSY.get_name(PSY.get_bus(sys, n)) for n in keys(bus_lookup))
    @test PF.bus_row_index(data, sys, labels) == 1:length(labels)
    reduced = [
        PSY.get_name(b) for
        b in PSY.get_components(PSY.ACBus, sys) if !haskey(bus_lookup, PSY.get_number(b))
    ]
    @test !isempty(reduced)
    @test_throws ErrorException PF.bus_row_index(data, sys, [first(reduced)])

    all_labels = sort!([PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)])
    (rows, is_representative, has_row) = PF._bus_rows(data, sys, all_labels)
    @test length(rows) == length(is_representative) == length(has_row) == length(all_labels)
    for (i, label) in enumerate(all_labels)
        @test has_row[i] == !(label in reduced)
        @test iszero(rows[i]) == !has_row[i]
    end
    @test count(!, has_row) == length(reduced)

    solve_power_flow!(data)
    rows = PF.branch_output_rows(data)
    res = write_results(pf, sys, data, 1, PF.FlowReporting.BRANCH_FLOWS)
    _test_rows_match_flow_results(
        rows, res["flow_results"], PSY.get_base_power(sys, u"NU"), 1)
end

@testset "time axis" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(PF.DCPowerFlow(; time_steps = 3), sys)
    axis = PF.time_axis(data)
    @test IS.axis_name(axis) == "time_step"
    @test IS.get_labels(axis) == ["1", "2", "3"]
    t0 = Dates.DateTime(2024, 1, 1)
    axis = PF.time_axis(data, t0, Dates.Hour(1))
    @test IS.get_initial_timestamp(axis) == t0
    @test IS.get_resolution(axis) == Dates.Millisecond(Dates.Hour(1))
    @test IS.axis_length(axis) == 3
end

@testset "branch output rows reject a Ward equivalent on a branch arc" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = PF.DCPowerFlow(;
        network_reductions = PNM.NetworkReduction[PNM.WardReduction([1, 2, 3, 4, 5])],
    )
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test_throws "network-reduction equivalent" PF.branch_output_rows(data)
end

@testset "controlled branch circuits are keyed by transformer type" begin
    sys = _make_flow_tap_system()
    line = PSY.get_component(PSY.Line, sys, "line_1_3")
    PSY.set_name!(sys, line, "flow_tap_1_2")
    data = PowerFlowData(ACPowerFlow(; control_discrete_devices = true), sys)
    controlled = keys(PF._solved_branch_terms(data, 1))
    @test Set(controlled) == Set([((PSY.TwoWindingTransformer, 1), "flow_tap_1_2")])
    @test !(((PSY.Line, 1), "flow_tap_1_2") in controlled)
end

const _LOADED_INPUT_TYPES = (
    PF.PowerFlowActivePowerInjection,
    PF.PowerFlowReactivePowerInjection,
    PF.PowerFlowActivePowerWithdrawal,
    PF.PowerFlowReactivePowerWithdrawal,
    PF.PowerFlowActivePowerConstantCurrentWithdrawal,
    PF.PowerFlowReactivePowerConstantCurrentWithdrawal,
    PF.PowerFlowActivePowerConstantImpedanceWithdrawal,
    PF.PowerFlowReactivePowerConstantImpedanceWithdrawal,
    PF.PowerFlowHVDCNetPower,
)

function _solved_two_step_data(pf, sys)
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    PF.get_bus_reactive_power_withdrawals(data)[:, 2] .*= 1.1
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    return data
end

function _test_load_round_trip(pf, sys)
    data = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), data, sys)

    data2 = PowerFlowData(pf, sys)
    @test load_outputs!(data2, dir, sys) === data2
    for T in _LOADED_INPUT_TYPES
        @test PF.output_array(T, data2) == PF.output_array(T, data)
    end
    bus_type = PF.get_bus_type(data2)
    for t in 1:2
        non_ref = bus_type[:, t] .!= PSY.ACBusTypes.REF
        pq = bus_type[:, t] .== PSY.ACBusTypes.PQ
        @test PF.get_bus_angles(data2)[non_ref, t] == PF.get_bus_angles(data)[non_ref, t]
        @test PF.get_bus_magnitude(data2)[pq, t] == PF.get_bus_magnitude(data)[pq, t]
    end

    solve_power_flow!(data2)
    @test all(PF.get_converged(data2))
    @test all(PF.get_iterations(data2) .<= 1)
    @test isapprox(PF.get_bus_angles(data2), PF.get_bus_angles(data); atol = 1e-8)
    @test isapprox(PF.get_bus_magnitude(data2), PF.get_bus_magnitude(data); atol = 1e-8)
    return
end

@testset "load_outputs! round trip, AC polar, 2 steps on c_sys14" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    _test_load_round_trip(ACPowerFlow(; time_steps = 2), sys)
end

@testset "load_outputs! round trip on a degree-two reduced network" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    pf = ACPowerFlow(;
        time_steps = 2,
        network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )],
    )
    @test length(PF.get_bus_lookup(PowerFlowData(pf, sys))) <
          length(PSY.get_components(PSY.ACBus, sys))
    _test_load_round_trip(pf, sys)
end

@testset "load_outputs! with injections = false keeps the injection arrays" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))

    data2 = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data2) .= 7.0
    load_outputs!(data2, reader, sys; model = "model", injections = false)
    @test all(==(7.0), PF.get_bus_active_power_withdrawals(data2))
    non_ref = PF.get_bus_type(data2)[:, 1] .!= PSY.ACBusTypes.REF
    @test PF.get_bus_angles(data2)[non_ref, :] == PF.get_bus_angles(data)[non_ref, :]
end

@testset "load_outputs! round trip, DC" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = DCPowerFlow(; time_steps = 2)
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)

    data2 = PowerFlowData(pf, sys)
    PF.get_bus_reactive_power_withdrawals(data2) .= 7.0
    load_outputs!(data2, dir, sys)
    @test PF.get_bus_active_power_withdrawals(data2) ==
          PF.get_bus_active_power_withdrawals(data)
    @test all(iszero, PF.get_bus_reactive_power_withdrawals(data2))
end

function _load_state(data)
    arrays = [
        copy(PF.output_array(T, data)) for
        T in
        (_LOADED_INPUT_TYPES..., PF.PowerFlowVoltageAngle, PF.PowerFlowVoltageMagnitude)
    ]
    return (arrays, copy(PF.get_bus_type(data)))
end

# A load that throws leaves `data` as it was; NaN compares equal to NaN.
function _test_failed_load_keeps_data(pattern, data, source, sys; kwargs...)
    before = _load_state(data)
    @test_throws pattern load_outputs!(data, source, sys; kwargs...)
    @test isequal(_load_state(data), before)
    return
end

@testset "load_outputs! errors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), data, sys)

    other = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
    @test_throws r"model model axis ACBus .*id \d+" load_outputs!(
        PowerFlowData(ACPowerFlow(; time_steps = 2), other), dir, other)

    @test_throws r"model nope" load_outputs!(PowerFlowData(pf, sys), dir, sys;
        model = "nope")

    data3 = PowerFlowData(ACPowerFlow(; time_steps = 3), sys)
    @test_throws r"2 time steps.*3" load_outputs!(data3, dir, sys)

    _test_failed_load_keeps_data(r"no execution axis, but execution = 2",
        PowerFlowData(pf, sys), dir, sys; execution = 2)

    # A model without the reactive withdrawal dataset.
    reader = IS.open_outputs_reader(dir)
    doc = IS.get_document(reader)
    model = only(IS.get_models(doc))
    missing_entry = "PowerFlowReactivePowerWithdrawal"
    filter!(d -> IS.get_entry_type(d) != missing_entry, IS.get_datasets(model))
    _test_failed_load_keeps_data(r"Model model .*no PowerFlowReactivePowerWithdrawal",
        PowerFlowData(pf, sys), reader, sys)

    failed = PF.get_time_step_map(data)[2]
    divergent = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    PF.get_bus_active_power_withdrawals(divergent)[:, 2] .*= 10.0
    PF.get_bus_reactive_power_withdrawals(divergent)[:, 2] .*= 10.0
    @test_logs(
        (:error, r"did not converge in"),
        match_mode = :any,
        min_level = Logging.Error,
        solve_power_flow!(divergent)
    )
    @test PF.get_converged(divergent) == [true, false]
    dir_failed = write_outputs(mktempdir(), divergent, sys)
    _test_failed_load_keeps_data(Regex("NaN.*$failed"), PowerFlowData(pf, sys),
        dir_failed, sys)
end

@testset "load_outputs! errors when an input dataset misses a bus row" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    reduced = PowerFlowData(
        ACPowerFlow(;
            time_steps = 2,
            network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
                reduce_reactive_power_injectors = false,
            )],
        ),
        sys,
    )
    solve_power_flow!(reduced)
    dir = write_outputs(mktempdir(), reduced, sys)
    full = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    @test length(PF.get_bus_lookup(reduced)) < length(PF.get_bus_lookup(full))
    _test_failed_load_keeps_data(r"PowerFlowActivePowerInjection .*no value for bus",
        full, dir, sys)
end

@testset "load_outputs! with several models needs `model`" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    models = IS.get_models(IS.get_document(reader))
    model = only(models)
    push!(
        models,
        IS.OutputsModel(;
            name = "other",
            model_type = IS.get_model_type(model),
            source_data_uuid = IS.get_source_data_uuid(model),
            supports_realized_values_post_calculation = false,
            settings = IS.get_settings(model),
            axes = IS.get_axes(model),
            datasets = IS.get_datasets(model),
        ),
    )
    _test_failed_load_keeps_data(r"models \[.model., .other.\].*Give the model to load",
        PowerFlowData(pf, sys), reader, sys)
    data2 = PowerFlowData(pf, sys)
    load_outputs!(data2, reader, sys; model = "model")
    @test PF.get_bus_active_power_withdrawals(data2) ==
          PF.get_bus_active_power_withdrawals(data)
end

@testset "load_outputs! rebuilds LCC power from the target data" begin
    sys = deepcopy(
        PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false),
    )
    hvdc = PSY.TwoTerminalGenericHVDCLine(;
        name = "generic_hvdc_4_5",
        available = true,
        active_power_flow = 0.3,
        arc = PSY.Arc(PSY.get_bus(sys, 4), PSY.get_bus(sys, 5)),
        rating = 100.0,
        reactive_power_limits_from = (min = 0.0, max = 0.0),
        reactive_power_limits_to = (min = 0.0, max = 0.0),
        base_power = 100.0, input_basis = u"CU",
    )
    PSY.add_component!(sys, hvdc)
    dc = PowerFlowData(DCPowerFlow(), sys)
    lcc_power = PF._lcc_vsc_fixed_power(dc, sys)
    @test !all(iszero, lcc_power)
    solve_power_flow!(dc)
    dir = write_outputs(mktempdir(), dc, sys)
    reader = IS.open_outputs_reader(dir)
    (hvdc_row, _) = IS.read_dataset(reader, "model", "PowerFlowHVDCNetPower", "ACBus")
    @test hvdc_row == PF.get_bus_hvdc_net_power(dc) .- lcc_power
    @test !all(iszero, hvdc_row)

    # DC → DC: the target adds its own LCC power back and solves to the same angles.
    dc2 = PowerFlowData(DCPowerFlow(), sys)
    load_outputs!(dc2, dir, sys)
    @test PF.get_bus_hvdc_net_power(dc2) == PF.get_bus_hvdc_net_power(dc)
    solve_power_flow!(dc2)
    @test isapprox(PF.get_bus_angles(dc2), PF.get_bus_angles(dc); atol = 1e-10)

    # DC → AC: the AC solve models the LCC itself, so the row adds no LCC power. The DC
    # artifact has no reactive rows; take them from the System so that the operating points
    # agree and REF P can be compared.
    ac_ref = PowerFlowData(ACPowerFlow(), sys)
    reactive = [copy(PF.output_array(T, ac_ref)) for T in PF.REACTIVE_INPUT_TYPES]
    solve_power_flow!(ac_ref)
    ac = PowerFlowData(ACPowerFlow(), sys)
    @test_logs (:warn, r"guess") match_mode = :any load_outputs!(ac, dir, sys)
    @test PF.get_bus_hvdc_net_power(ac) == PF.get_bus_hvdc_net_power(ac_ref)
    @test !all(iszero, PF.get_bus_hvdc_net_power(ac))
    for (T, values) in zip(PF.REACTIVE_INPUT_TYPES, reactive)
        PF.output_array(T, ac) .= values
    end
    solve_power_flow!(ac)
    @test all(PF.get_converged(ac))
    ref = PF.get_bus_type(ac)[:, 1] .== PSY.ACBusTypes.REF
    @test isapprox(
        PF.get_bus_active_power_injections(ac)[ref, 1],
        PF.get_bus_active_power_injections(ac_ref)[ref, 1];
        atol = 1e-6,
    )

    # AC → DC: the AC row has no LCC power; the DC target adds its own.
    dc3 = PowerFlowData(DCPowerFlow(), sys)
    load_outputs!(dc3, write_outputs(mktempdir(), ac_ref, sys), sys)
    @test PF.get_bus_hvdc_net_power(dc3) ==
          PF.get_bus_hvdc_net_power(PowerFlowData(DCPowerFlow(), sys))
end

@testset "load_outputs! from a full network into radial-reduced data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    full = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    full_lookup = PF.get_bus_lookup(full)
    pf = ACPowerFlow(;
        time_steps = 2,
        network_reductions = PNM.NetworkReduction[PNM.RadialReduction()],
    )
    reduced = PowerFlowData(pf, sys)
    reverse_map = PNM.get_reverse_bus_search_map(PF.get_network_reduction_data(reduced))
    @test !isempty(reverse_map)
    # Distinct withdrawals on the merged buses, so that the sum on their row shows.
    for (k, number) in enumerate(sort!(collect(keys(reverse_map))))
        PF.get_bus_active_power_withdrawals(full)[full_lookup[number], :] .+= 0.01k
    end
    solve_power_flow!(full)
    @test all(PF.get_converged(full))
    dir = write_outputs(mktempdir(), full, sys)

    @test load_outputs!(reduced, dir, sys) === reduced
    lookup = PF.get_bus_lookup(reduced)
    for T in _LOADED_INPUT_TYPES
        for (number, row) in lookup
            merged = [n for (n, r) in reverse_map if r == number]
            expected =
                PF.output_array(T, full)[full_lookup[number], :] .+
                sum((PF.output_array(T, full)[full_lookup[n], :] for n in merged);
                    init = zeros(2))
            @test PF.output_array(T, reduced)[row, :] ≈ expected
        end
    end
    representative = only(unique(values(reverse_map)))
    # The representative bus is PV, so its angle is seeded from its own label only.
    @test PF.get_bus_type(reduced)[lookup[representative], 1] == PSY.ACBusTypes.PV
    @test PF.get_bus_angles(reduced)[lookup[representative], :] ==
          PF.get_bus_angles(full)[full_lookup[representative], :]
    solve_power_flow!(reduced)
    @test all(PF.get_converged(reduced))
end

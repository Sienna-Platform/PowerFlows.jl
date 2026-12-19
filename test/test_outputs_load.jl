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
    @test !any(PF.get_converged(data2))
    @test all(iszero, PF.get_iterations(data2))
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

@testset "load_outputs! rejects a document that breaks the power convention" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = _solved_two_step_data(ACPowerFlow(; time_steps = 2), sys)
    dir = write_outputs(mktempdir(), data, sys)
    path = joinpath(dir, "outputs.json")
    text = read(path, String)
    @test occursin("\"nodal\"", text)
    write(path, replace(text, "\"nodal\"" => "\"bogus\""))
    target = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    @test_throws Exception load_outputs!(target, dir, sys)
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

@testset "load_outputs! resets the solve state of solved data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    dir = write_outputs(mktempdir(), _solved_two_step_data(pf, sys), sys)
    for injections in (true, false)
        target = _solved_two_step_data(pf, sys)
        @test all(>(0), PF.get_iterations(target))
        load_outputs!(target, dir, sys; injections = injections)
        @test !any(PF.get_converged(target))
        @test all(iszero, PF.get_iterations(target))
    end

    # A load that changes no injections, voltages or LCC state keeps the solve state.
    reader = IS.open_outputs_reader(dir)
    model = only(IS.get_models(IS.get_document(reader)))
    voltage_entries = ("PowerFlowVoltageAngle", "PowerFlowVoltageMagnitude")
    filter!(d -> !(IS.get_entry_type(d) in voltage_entries), IS.get_datasets(model))
    unchanged = _solved_two_step_data(pf, sys)
    iterations = copy(PF.get_iterations(unchanged))
    load_outputs!(unchanged, reader, sys; injections = false)
    @test all(PF.get_converged(unchanged))
    @test PF.get_iterations(unchanged) == iterations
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

@testset "load_outputs! folds the ZIP rows of an AC artifact into DC data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    load = first(PSY.get_components(PSY.PowerLoad, sys))
    max_p = PSY.get_max_active_power(load, u"NU")
    max_q = PSY.get_max_reactive_power(load, u"NU")
    PSY.remove_component!(sys, load)
    PSY.add_component!(
        sys,
        PSY.StandardLoad(;
            name = PSY.get_name(load),
            available = true,
            bus = PSY.get_bus(load),
            base_power = PSY.get_base_power(load, u"NU"),
            constant_active_power = 0.0,
            constant_reactive_power = 0.0,
            impedance_active_power = 0.1,
            impedance_reactive_power = 0.02,
            current_active_power = 0.05,
            current_reactive_power = 0.01,
            max_constant_active_power = max_p,
            max_constant_reactive_power = max_q,
            max_impedance_active_power = max_p,
            max_impedance_reactive_power = max_q,
            max_current_active_power = max_p,
            max_current_reactive_power = max_q,
            input_basis = u"CU",
        ),
    )
    ac = PowerFlowData(ACPowerFlow(), sys)
    @test !iszero(sum(PF.get_bus_active_power_constant_impedance_withdrawals(ac)))
    solve_power_flow!(ac)
    dir = write_outputs(mktempdir(), ac, sys)

    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        ref = PowerFlowData(pf, sys)
        dc = PowerFlowData(pf, sys)
        load_outputs!(dc, dir, sys)
        @test isapprox(
            PF.get_bus_active_power_withdrawals(dc),
            PF.get_bus_active_power_withdrawals(ref),
        )
        @test all(iszero, PF.get_bus_active_power_constant_current_withdrawals(dc))
        @test all(iszero, PF.get_bus_active_power_constant_impedance_withdrawals(dc))
    end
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
    _test_failed_load_keeps_data(Regex("did not converge.*$failed"), PowerFlowData(pf, sys),
        dir_failed, sys)
    _test_failed_load_keeps_data(Regex("NaN.*$failed"), PowerFlowData(pf, sys),
        dir_failed, sys; allow_unconverged = true)
end

@testset "load_outputs! rejects an artifact of data that was never solved" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    unsolved = PowerFlowData(pf, sys)
    @test !any(PF.get_converged(unsolved))
    dir = write_outputs(mktempdir(), unsolved, sys)
    _test_failed_load_keeps_data(r"did not converge", PowerFlowData(pf, sys), dir, sys)
    data = PowerFlowData(pf, sys)
    load_outputs!(data, dir, sys; allow_unconverged = true)
    @test PF.get_bus_active_power_withdrawals(data) ==
          PF.get_bus_active_power_withdrawals(unsolved)
end

@testset "load_outputs! rejects injections for data with controlled susceptance" begin
    sys = _make_tap_shunt_system()
    pf = ACPowerFlow(; control_discrete_devices = true)
    data = PowerFlowData(pf, sys)
    @test !isempty(PF.get_controlled_devices(data).shunts)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    dir = write_outputs(mktempdir(), data, sys)

    target = PowerFlowData(pf, sys)
    _test_failed_load_keeps_data(r"switched shunts.*discrete control", target, dir, sys)
    @test load_outputs!(target, dir, sys; injections = false) === target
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

@testset "load_outputs! errors when a voltage dataset misses a seeded row" begin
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
    _test_failed_load_keeps_data(
        r"PowerFlowVoltageAngle of model model has no value for bus .* at time step",
        full, dir, sys; injections = false)
end

@testset "load_outputs! errors when the base power differs" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    settings = IS.get_settings(only(IS.get_models(IS.get_document(reader))))
    base = PSY.get_base_power(sys, u"NU")
    settings["base_power"] = 2 * base
    _test_failed_load_keeps_data(
        Regex("base_power $(2 * base), but the system has base_power $base"),
        PowerFlowData(pf, sys), reader, sys)
    delete!(settings, "base_power")
    _test_failed_load_keeps_data(r"no base_power setting",
        PowerFlowData(pf, sys), reader, sys)
end

function _converter_mtdc_system()
    sys = _build_mtdc_system()
    for (name, p) in (("ic2", 0.3), ("ic3", 0.2))
        ic = PSY.get_component(PSY.InterconnectingConverter, sys, name)
        PSY.set_dc_power_setpoint!(ic, p * u"SU")
    end
    return sys
end

@testset "load_outputs! keeps the converter power out of the injection row" begin
    sys = _converter_mtdc_system()
    # The DC formulations do not model the DC network, so every converter needs a power order.
    sys_dc = _set_ic1_power_order!(deepcopy(sys), 0.0)
    pf_ac = ACPowerFlow(; time_steps = 2)
    pf_dc = DCPowerFlow(; time_steps = 2)
    row = PF.PowerFlowActivePowerInjection
    ac_ref = PowerFlowData(pf_ac, sys)
    dc_ref = PowerFlowData(pf_dc, sys_dc)
    converter_power = PF.output_array(row, dc_ref) .- PF.output_array(row, ac_ref)
    @test !iszero(converter_power)

    dc = PowerFlowData(pf_dc, sys_dc)
    solve_power_flow!(dc)
    dir = write_outputs(mktempdir(), dc, sys_dc)
    ac = PowerFlowData(pf_ac, sys)
    load_outputs!(ac, dir, sys)
    # The DC solve rewrites the REF row, so compare the other rows.
    non_ref = PF.get_bus_type(ac_ref)[:, 1] .!= PSY.ACBusTypes.REF
    @test PF.output_array(row, ac)[non_ref, :] ≈ PF.output_array(row, ac_ref)[non_ref, :]
    dc2 = PowerFlowData(pf_dc, sys_dc)
    load_outputs!(dc2, dir, sys_dc)
    @test PF.output_array(row, dc2)[non_ref, :] ≈ PF.output_array(row, dc_ref)[non_ref, :]

    # Converter power that differs per time step stays out of the row.
    stepped = PowerFlowData(pf_dc, sys_dc)
    ic = PSY.get_component(PSY.InterconnectingConverter, sys_dc, "ic2")
    PF.add_active_power!(stepped, ic, [0.1, 0.4])
    @test PF.get_bus_converter_active_power(stepped) !=
          PF.get_bus_converter_active_power(dc_ref)
    dir_stepped = write_outputs(mktempdir(), stepped, sys_dc)
    ac_stepped = PowerFlowData(pf_ac, sys)
    load_outputs!(ac_stepped, dir_stepped, sys; allow_unconverged = true)
    @test PF.output_array(row, ac_stepped)[non_ref, :] ≈
          PF.output_array(row, ac_ref)[non_ref, :]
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

@testset "load_outputs! keeps the LCC power of the target data" begin
    sys = deepcopy(
        PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false),
    )
    hvdc = PSY.TwoTerminalGenericHVDCLine(;
        name = "generic_hvdc_4_5",
        available = true,
        active_power_setpoint = 0.3,
        arc = PSY.Arc(PSY.get_bus(sys, 4), PSY.get_bus(sys, 5)),
        rating = 100.0,
        reactive_power_limits_from = (min = 0.0, max = 0.0),
        reactive_power_limits_to = (min = 0.0, max = 0.0),
        base_power = 100.0, input_basis = u"CU",
    )
    PSY.add_component!(sys, hvdc)
    dc = PowerFlowData(DCPowerFlow(), sys)
    @test !all(iszero, PF.get_bus_lcc_vsc_power(dc))
    # The lossless generic line at 0.3 per unit withdraws 0.3 at bus 4 and injects it at bus 5.
    lookup = PF.get_bus_lookup(dc)
    generic = zeros(size(PF.get_bus_lcc_vsc_power(dc)))
    generic[lookup[4], :] .= -0.3
    generic[lookup[5], :] .= 0.3
    solve_power_flow!(dc)
    dir = write_outputs(mktempdir(), dc, sys)
    reader = IS.open_outputs_reader(dir)
    (hvdc_row, _) = IS.read_dataset(reader, "model", "PowerFlowHVDCNetPower__ACBus")
    @test isapprox(hvdc_row, generic; atol = 1e-12)

    # DC → DC: the target keeps its own LCC power and solves to the same angles.
    dc2 = PowerFlowData(DCPowerFlow(), sys)
    lcc_power = copy(PF.get_bus_lcc_vsc_power(dc2))
    load_outputs!(dc2, dir, sys)
    @test PF.get_bus_generic_hvdc_power(dc2) == hvdc_row
    @test PF.get_bus_lcc_vsc_power(dc2) == lcc_power
    solve_power_flow!(dc2)
    @test isapprox(PF.get_bus_angles(dc2), PF.get_bus_angles(dc); atol = 1e-10)

    # DC → AC: the AC solve models the LCC itself, so the AC data holds no LCC power. The DC
    # artifact has no reactive rows; take them from the System so that the operating points
    # agree and REF P can be compared.
    ac_ref = PowerFlowData(ACPowerFlow(), sys)
    reactive = [copy(PF.output_array(T, ac_ref)) for T in PF.REACTIVE_INPUT_TYPES]
    solve_power_flow!(ac_ref)
    ac = PowerFlowData(ACPowerFlow(), sys)
    @test_logs (:warn, r"guess") match_mode = :any load_outputs!(ac, dir, sys)
    @test PF.get_bus_generic_hvdc_power(ac) == hvdc_row
    @test all(iszero, PF.get_bus_lcc_vsc_power(ac))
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

    # AC → DC: the AC row holds the generic power only; the DC target keeps its own LCC power.
    dc3 = PowerFlowData(DCPowerFlow(), sys)
    load_outputs!(dc3, write_outputs(mktempdir(), ac_ref, sys), sys)
    @test isapprox(PF.get_bus_generic_hvdc_power(dc3), generic; atol = 1e-12)
    @test PF.get_bus_lcc_vsc_power(dc3) == lcc_power
end

function _degree_two_pair()
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    full = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    reduced = PowerFlowData(
        ACPowerFlow(;
            time_steps = 2,
            network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
                reduce_reactive_power_injectors = false,
            )],
        ),
        sys,
    )
    full_lookup = PF.get_bus_lookup(full)
    removed = [n for n in keys(full_lookup) if !haskey(PF.get_bus_lookup(reduced), n)]
    @test !isempty(removed)
    return (sys, full, reduced, full_lookup, removed)
end

function _zero_rows!(data, rows)
    for T in _LOADED_INPUT_TYPES
        PF.output_array(T, data)[rows, :] .= 0.0
    end
    return
end

@testset "load_outputs! voltages from a full network skip buses a reduction removed" begin
    (sys, full, reduced, full_lookup, removed) = _degree_two_pair()
    solve_power_flow!(full)
    @test all(PF.get_converged(full))
    dir = write_outputs(mktempdir(), full, sys)

    @test load_outputs!(reduced, dir, sys; injections = false) === reduced
    lookup = PF.get_bus_lookup(reduced)
    bus_type = PF.get_bus_type(reduced)
    for (number, row) in lookup, t in 1:2
        full_row = full_lookup[number]
        if bus_type[row, t] != PSY.ACBusTypes.REF
            @test PF.get_bus_angles(reduced)[row, t] == PF.get_bus_angles(full)[full_row, t]
        end
        if bus_type[row, t] == PSY.ACBusTypes.PQ
            @test PF.get_bus_magnitude(reduced)[row, t] ==
                  PF.get_bus_magnitude(full)[full_row, t]
        end
    end
end

@testset "load_outputs! voltages skip a bus that is isolated or unavailable" begin
    for make_inactive! in (
        bus -> PSY.set_bustype!(bus, PSY.ACBusTypes.ISOLATED),
        bus -> PSY.set_available!(bus, false),
    )
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        anchor = PSY.get_component(PSY.ACBus, sys, "Bus 1")
        extra = _add_simple_bus!(sys, 999, PSY.ACBusTypes.PQ, PSY.get_base_voltage(anchor))
        line = _add_simple_line!(sys, anchor, extra)
        pf = ACPowerFlow(; time_steps = 2)
        full = PowerFlowData(pf, sys)
        @test haskey(PF.get_bus_lookup(full), 999)
        solve_power_flow!(full)
        @test all(PF.get_converged(full))
        dir = write_outputs(mktempdir(), full, sys)

        PSY.set_available!(line, false)
        make_inactive!(extra)
        target = PowerFlowData(pf, sys)
        @test !haskey(PF.get_bus_lookup(target), 999)
        @test load_outputs!(target, dir, sys; injections = false) === target
    end
end

@testset "load_outputs! voltage rows outside the network" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    anchor = PSY.get_component(PSY.ACBus, sys, "Bus 1")
    extra = _add_simple_bus!(sys, 999, PSY.ACBusTypes.PQ, PSY.get_base_voltage(anchor))
    line = _add_simple_line!(sys, anchor, extra)
    pf = ACPowerFlow(; time_steps = 2)
    full = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(full)[PF.get_bus_lookup(full)[999], :] .= 0.05
    solve_power_flow!(full)
    dir = write_outputs(mktempdir(), full, sys)

    PSY.set_available!(line, false)
    PSY.set_available!(extra, false)
    target = PowerFlowData(pf, sys)
    @test load_outputs!(target, dir, sys; injections = false) === target
    lookup = PF.get_bus_lookup(target)
    full_lookup = PF.get_bus_lookup(full)
    bus_type = PF.get_bus_type(target)
    for (number, row) in lookup, t in 1:2
        if bus_type[row, t] != PSY.ACBusTypes.REF
            @test PF.get_bus_angles(target)[row, t] ==
                  PF.get_bus_angles(full)[full_lookup[number], t]
        end
    end

    fresh = PowerFlowData(pf, sys)
    _test_failed_load_keeps_data(
        r"PowerFlowActivePowerWithdrawal .*nonzero value 0\.05.*bus \"[^\"]*\".*no row",
        fresh, dir, sys,
    )
end

@testset "load_outputs! does not read a qualified dataset" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    model = only(IS.get_models(IS.get_document(reader)))
    angle = only(
        d for d in IS.get_datasets(model) if
        IS.get_entry_type(d) == "PowerFlowVoltageAngle"
    )
    IS.get_qualifiers(angle)["bound"] = "lower"
    _test_failed_load_keeps_data(r"no PowerFlowVoltageAngle dataset on ACBus",
        PowerFlowData(pf, sys), reader, sys; injections = false)

    pq = only(
        d for d in IS.get_datasets(model) if
        IS.get_entry_type(d) == "PowerFlowActivePowerWithdrawal"
    )
    IS.get_qualifiers(pq)["power"] = "active"
    _test_failed_load_keeps_data(r"no PowerFlowActivePowerWithdrawal dataset on ACBus",
        PowerFlowData(pf, sys), reader, sys)
end

@testset "load_outputs! inputs at buses a reduction removed must be zero" begin
    (sys, full, reduced, full_lookup, removed) = _degree_two_pair()
    rows = [full_lookup[n] for n in removed]
    _zero_rows!(full, rows)
    solve_power_flow!(full)
    dir = write_outputs(mktempdir(), full, sys)
    @test load_outputs!(reduced, dir, sys) === reduced

    PF.get_bus_active_power_withdrawals(full)[first(rows), 1] = 0.05
    dir = write_outputs(mktempdir(), full, sys)
    _test_failed_load_keeps_data(
        r"PowerFlowActivePowerWithdrawal .*nonzero value .*no row",
        reduced, dir, sys,
    )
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

function _lcc_state(data)
    return [copy(PF.output_array(T, data)) for T in PF.LCC_OUTPUT_TYPES]
end

@testset "load_outputs! warm-starts the LCC state" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    source = PowerFlowData(pf, sys)
    solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)

    target = PowerFlowData(pf, sys)
    @test _lcc_state(target) != _lcc_state(source)
    load_outputs!(target, dir, sys)
    @test _lcc_state(target) == _lcc_state(source)
    @test PF.get_bus_angles(target) == PF.get_bus_angles(source)
    @test PF.get_bus_magnitude(target) == PF.get_bus_magnitude(source)
    solve_power_flow!(target)
    @test all(iszero, PF.get_iterations(target))
    @test isapprox(PF.get_bus_angles(target), PF.get_bus_angles(source); atol = 1e-10)

    # injections = false still loads the LCC state.
    target = PowerFlowData(pf, sys)
    load_outputs!(target, dir, sys; injections = false)
    @test _lcc_state(target) == _lcc_state(source)

    # A DC artifact holds no LCC state: the System start values stay.
    dc = PowerFlowData(DCPowerFlow(; time_steps = 2), sys)
    solve_power_flow!(dc)
    ac = PowerFlowData(pf, sys)
    before = _lcc_state(ac)
    @test_logs (:warn, r"guess") match_mode = :any load_outputs!(
        ac, write_outputs(mktempdir(), dc, sys), sys)
    @test _lcc_state(ac) == before

    # The LCC datasets of an AC artifact do not change DC data: the load ends in the same state
    # as a load of the artifact without them.
    no_lcc = mktempdir()
    cp(dir, no_lcc; force = true)
    path = joinpath(no_lcc, "outputs.json")
    document = JSON3.read(read(path, String), Dict{String, Any})
    lcc_entries = PF.entry_name.(PF.LCC_OUTPUT_TYPES)
    filter!(d -> !(d["entry_type"] in lcc_entries), document["models"][1]["datasets"])
    write(path, JSON3.write(document))
    dc_pf = DCPowerFlow(; time_steps = 2)
    dc_full = PowerFlowData(dc_pf, sys)
    dc_lcc_start = _lcc_state(dc_full)
    load_outputs!(dc_full, dir, sys)
    dc_stripped = PowerFlowData(dc_pf, sys)
    load_outputs!(dc_stripped, no_lcc, sys)
    @test isequal(_load_state(dc_full), _load_state(dc_stripped))
    @test _lcc_state(dc_full) == dc_lcc_start
end

@testset "load_outputs! maps the LCC state by name" begin
    sys = system_from_openapi(
        PFP.PowerModelsData(joinpath(TEST_DATA_DIR, "case5_2_lcc.raw"));
        runchecks = false,
    )
    pf = ACPowerFlow(; time_steps = 2)
    source = PowerFlowData(pf, sys)
    solve_power_flow!(source)
    @test all(PF.get_converged(source))
    @test PF.get_lcc_count(source) == 2
    # The two LCCs differ, so a copy by position gives wrong values.
    @test any(a -> a[1, :] != a[2, :], _lcc_state(source))

    names = copy(PF.get_lcc_names(source))
    expected = _lcc_state(source)

    # An artifact with the LCC rows in reverse order. A copy of `data` is unsafe (it holds
    # factorization handles), so reverse `source` in place.
    reverse!(PF.get_lcc_names(source))
    for T in PF.LCC_OUTPUT_TYPES
        reverse!(PF.output_array(T, source); dims = 1)
    end
    dir = write_outputs(mktempdir(), source, sys)

    target = PowerFlowData(pf, sys)
    @test PF.get_lcc_names(target) == names
    @test PF.get_lcc_names(source) == reverse(names)
    load_outputs!(target, dir, sys)
    @test _lcc_state(target) == expected
    for (T, array) in zip(PF.LCC_OUTPUT_TYPES, expected), (i, name) in enumerate(names)
        j = findfirst(==(name), PF.get_lcc_names(source))
        @test PF.output_array(T, target)[i, :] == PF.output_array(T, source)[j, :]
        @test PF.output_array(T, target)[i, :] == array[i, :]
    end
end

@testset "load_outputs! LCC state errors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    source = PowerFlowData(pf, sys)
    solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)

    # Names that differ from the target's LCC names.
    target = PowerFlowData(pf, sys)
    PF.get_lcc_names(target)[1] = "other_lcc"
    before = (_lcc_state(target), _load_state(target))
    @test_throws r"differ from the LCCs.*other_lcc" load_outputs!(target, dir, sys)
    @test isequal((_lcc_state(target), _load_state(target)), before)

    # A partial set of the four datasets.
    partial = mktempdir()
    cp(dir, partial; force = true)
    path = joinpath(partial, "outputs.json")
    document = JSON3.read(read(path, String), Dict{String, Any})
    filter!(
        d -> d["entry_type"] != "PowerFlowLCCRectifierTap",
        document["models"][1]["datasets"],
    )
    write(path, JSON3.write(document))
    target = PowerFlowData(pf, sys)
    before = (_lcc_state(target), _load_state(target))
    @test_throws r"some but not all LCC state rows.*PowerFlowLCCRectifierTap" load_outputs!(
        target, partial, sys)
    @test isequal((_lcc_state(target), _load_state(target)), before)
end

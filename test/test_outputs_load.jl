function _injection_state(data)
    return [
        copy(array) for array in (
            PF.get_bus_active_power_injections(data),
            PF.get_bus_reactive_power_injections(data),
            PF.get_bus_active_power_withdrawals(data),
            PF.get_bus_reactive_power_withdrawals(data),
            PF.get_bus_active_power_constant_current_withdrawals(data),
            PF.get_bus_reactive_power_constant_current_withdrawals(data),
            PF.get_bus_active_power_constant_impedance_withdrawals(data),
            PF.get_bus_reactive_power_constant_impedance_withdrawals(data),
            PF.get_bus_generic_hvdc_power(data),
            PF.get_bus_lcc_vsc_power(data),
        )
    ]
end

# `starts_at_solution`: every machine whose power is a state of the solve has no setpoint for it,
# so the load gives it its solved power and the solve takes no iteration. Otherwise the machines
# keep their setpoints, the load leaves the injections alone, and the solve takes one iteration
# to move the power of the machines that regulate.
function _test_load_round_trip(pf, sys; starts_at_solution::Bool)
    data = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), data, sys)

    data2 = _two_step_data(pf, sys)
    injections = _injection_state(data2)
    @test load_outputs!(data2, dir, sys) === data2
    @test !any(PF.get_converged(data2))
    @test all(iszero, PF.get_iterations(data2))
    if starts_at_solution
        for (loaded, expected) in zip(_injection_arrays(data2), _injection_arrays(data))
            @test isapprox(loaded, expected; atol = 1e-9)
        end
        @test _injection_state(data2)[3:end] == injections[3:end]
    else
        @test _injection_state(data2) == injections
    end
    bus_type = PF.get_bus_type(data2)
    for t in 1:2
        non_ref = bus_type[:, t] .!= PSY.ACBusTypes.REF
        pq = bus_type[:, t] .== PSY.ACBusTypes.PQ
        @test PF.get_bus_angles(data2)[non_ref, t] == PF.get_bus_angles(data)[non_ref, t]
        @test PF.get_bus_magnitude(data2)[pq, t] == PF.get_bus_magnitude(data)[pq, t]
    end

    # The load changed no row whose power is not a state, so the loaded data writes again.
    @test isdir(write_outputs(mktempdir(), data2, sys))

    solve_power_flow!(data2)
    @test all(PF.get_converged(data2))
    if starts_at_solution
        @test all(iszero, PF.get_iterations(data2))
    else
        @test all(==(1), PF.get_iterations(data2))
    end
    @test isapprox(PF.get_bus_angles(data2), PF.get_bus_angles(data); atol = 1e-8)
    @test isapprox(PF.get_bus_magnitude(data2), PF.get_bus_magnitude(data); atol = 1e-8)
    return
end

@testset "load_outputs! round trip, AC polar, 2 steps on c_sys14" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    _test_load_round_trip(ACPowerFlow(; time_steps = 2), sys; starts_at_solution = false)
end

@testset "load_outputs! round trip on a degree-two reduced network" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    pf = ACPowerFlow(; time_steps = 2, network_reductions = _degree_two())
    @test length(PF.get_bus_lookup(PowerFlowData(pf, sys))) <
          length(PSY.get_components(PSY.ACBus, sys))
    _test_load_round_trip(pf, sys; starts_at_solution = true)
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

const _VOLTAGE_ENTRIES = ("PowerFlowVoltageAngle", "PowerFlowVoltageMagnitude")

# A reader of the artifact at `dir` whose model lists no dataset of an entry type that
# satisfies `predicate`.
function _reader_without(dir, predicate)
    reader = IS.open_outputs_reader(dir)
    filter!(
        d -> !predicate(IS.get_entry_type(d)),
        IS.get_datasets(only(IS.get_models(IS.get_document(reader)))),
    )
    return reader
end

@testset "load_outputs! resets the solve state of solved data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    dir = write_outputs(mktempdir(), _solved_two_step_data(pf, sys), sys)
    target = _solved_two_step_data(pf, sys)
    @test all(>(0), PF.get_iterations(target))
    load_outputs!(target, dir, sys)
    @test !any(PF.get_converged(target))
    @test all(iszero, PF.get_iterations(target))

    # A load that changes no voltages or LCC state keeps the solve state.
    reader = _reader_without(dir, in(_VOLTAGE_ENTRIES))
    unchanged = _solved_two_step_data(pf, sys)
    iterations = copy(PF.get_iterations(unchanged))
    load_outputs!(unchanged, reader, sys)
    @test all(PF.get_converged(unchanged))
    @test PF.get_iterations(unchanged) == iterations
end

function _lcc_state(data)
    return [copy(PF.output_array(T, data)) for T in PF.LCC_STATE_TYPES]
end

function _load_state(data)
    arrays = vcat(
        _injection_state(data),
        [
            copy(PF.get_bus_angles(data)),
            copy(PF.get_bus_magnitude(data)),
            copy(PF.get_bus_voltage_setpoint(data)),
        ],
        _lcc_state(data),
    )
    return (arrays, copy(PF.get_bus_type(data)), copy(data.filled_buses))
end

# A load that throws an error that matches `pattern`, with a message that holds each text of
# `holds`, leaves `data` as it was; NaN compares equal to NaN. Returns the message.
function _test_failed_load_keeps_data(pattern, data, source, sys; holds = String[],
    kwargs...)
    before = _load_state(data)
    ex = @test_throws pattern load_outputs!(data, source, sys; kwargs...)
    message = sprint(showerror, ex.value)
    for text in holds
        @test occursin(text, message)
    end
    @test isequal(_load_state(data), before)
    return message
end

@testset "load_outputs! errors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), data, sys)

    # The machine rows are checked against the System first, so that the error names the
    # machine. Without them, the component check of the bus axis fails.
    other = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
    @test_throws r"lists ThermalStandard Bus\d+, which the System does not hold" load_outputs!(
        PowerFlowData(ACPowerFlow(; time_steps = 2), other), dir, other)
    @test_throws r"model model axis ACBus .*id \d+" load_outputs!(
        PowerFlowData(ACPowerFlow(; time_steps = 2), other),
        _reader_without(dir, startswith("PowerFlowGenerator")), other)

    @test_throws r"model nope" load_outputs!(PowerFlowData(pf, sys), dir, sys;
        model = "nope")

    data3 = PowerFlowData(ACPowerFlow(; time_steps = 3), sys)
    @test_throws r"2 time steps.*3" load_outputs!(data3, dir, sys)

    _test_failed_load_keeps_data(r"no execution axis, but execution = 2",
        PowerFlowData(pf, sys), dir, sys; execution = 2)

    failed = PF.get_time_step_map(data)[2]
    divergent = _divergent_step_data(pf, sys)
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
    PF.get_bus_angles(data) .= 0.1
    PF.get_bus_magnitude(data) .= 0.9
    load_outputs!(data, dir, sys; allow_unconverged = true)
    bus_type = PF.get_bus_type(data)[:, 1]
    non_ref = bus_type .!= PSY.ACBusTypes.REF
    pq = bus_type .== PSY.ACBusTypes.PQ
    @test PF.get_bus_angles(data)[non_ref, :] == PF.get_bus_angles(unsolved)[non_ref, :]
    @test PF.get_bus_magnitude(data)[pq, :] == PF.get_bus_magnitude(unsolved)[pq, :]
end

@testset "load_outputs! loads voltages into data with controlled susceptance" begin
    sys = _make_tap_shunt_system()
    pf = ACPowerFlow(; device_control = PF.DiscreteControl())
    data = PowerFlowData(pf, sys)
    @test !isempty(PF.get_controlled_devices(data).shunts)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    dir = write_outputs(mktempdir(), data, sys)

    target = PowerFlowData(pf, sys)
    injections = _injection_state(target)
    @test load_outputs!(target, dir, sys) === target
    non_ref = PF.get_bus_type(target)[:, 1] .!= PSY.ACBusTypes.REF
    @test PF.get_bus_angles(target)[non_ref, :] == PF.get_bus_angles(data)[non_ref, :]
    pq = PF.get_bus_type(target)[:, 1] .== PSY.ACBusTypes.PQ
    @test PF.get_bus_magnitude(target)[pq, :] == PF.get_bus_magnitude(data)[pq, :]
    @test _injection_state(target) == injections
end

@testset "load_outputs! errors when a voltage dataset misses a seeded row" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    reduced =
        PowerFlowData(
            ACPowerFlow(; time_steps = 2, network_reductions = _degree_two()),
            sys,
        )
    solve_power_flow!(reduced)
    dir = write_outputs(mktempdir(), reduced, sys)
    full = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    @test length(PF.get_bus_lookup(reduced)) < length(PF.get_bus_lookup(full))
    _test_failed_load_keeps_data(
        r"PowerFlowVoltageAngle of model model has no value for bus .* at time step",
        full, dir, sys)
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
    non_ref = PF.get_bus_type(data2)[:, 1] .!= PSY.ACBusTypes.REF
    @test PF.get_bus_angles(data2)[non_ref, :] == PF.get_bus_angles(data)[non_ref, :]
end

@testset "load_outputs! voltages from a full network skip buses a reduction removed" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    full = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    reduced =
        PowerFlowData(
            ACPowerFlow(; time_steps = 2, network_reductions = _degree_two()),
            sys,
        )
    full_lookup = PF.get_bus_lookup(full)
    @test any(n -> !haskey(PF.get_bus_lookup(reduced), n), keys(full_lookup))
    solve_power_flow!(full)
    @test all(PF.get_converged(full))
    dir = write_outputs(mktempdir(), full, sys)

    @test load_outputs!(reduced, dir, sys) === reduced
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
        @test load_outputs!(target, dir, sys) === target
        full_lookup = PF.get_bus_lookup(full)
        bus_type = PF.get_bus_type(target)
        for (number, row) in PF.get_bus_lookup(target), t in 1:2
            if bus_type[row, t] != PSY.ACBusTypes.REF
                @test PF.get_bus_angles(target)[row, t] ==
                      PF.get_bus_angles(full)[full_lookup[number], t]
            end
        end
    end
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
        PowerFlowData(pf, sys), reader, sys)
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
    solve_power_flow!(full)
    @test all(PF.get_converged(full))
    dir = write_outputs(mktempdir(), full, sys)

    @test load_outputs!(reduced, dir, sys) === reduced
    lookup = PF.get_bus_lookup(reduced)
    representative = only(unique(values(reverse_map)))
    # The representative bus is PV, so its angle is seeded from its own label only.
    @test PF.get_bus_type(reduced)[lookup[representative], 1] == PSY.ACBusTypes.PV
    @test PF.get_bus_angles(reduced)[lookup[representative], :] ==
          PF.get_bus_angles(full)[full_lookup[representative], :]
    solve_power_flow!(reduced)
    @test all(PF.get_converged(reduced))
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
    # The machines hold P and Q setpoints, so their power starts from them, and the solve takes
    # one iteration to move it.
    solve_power_flow!(target)
    @test all(PF.get_converged(target))
    @test all(==(1), PF.get_iterations(target))
    @test isapprox(PF.get_bus_angles(target), PF.get_bus_angles(source); atol = 1e-8)

    # A DC artifact holds no LCC state: the start values stay.
    dc = PowerFlowData(DCPowerFlow(; time_steps = 2), sys)
    solve_power_flow!(dc)
    ac = PowerFlowData(pf, sys)
    before = _lcc_state(ac)
    load_outputs!(ac, write_outputs(mktempdir(), dc, sys), sys)
    @test _lcc_state(ac) == before

    # The LCC datasets of an AC artifact do not change DC data: the load ends in the same state
    # as a load of the artifact without them.
    no_lcc = _reader_without(dir, in(PF.entry_name.(PF.LCC_OUTPUT_TYPES)))
    dc_pf = DCPowerFlow(; time_steps = 2)
    dc_full = PowerFlowData(dc_pf, sys)
    dc_lcc_start = _lcc_state(dc_full)
    load_outputs!(dc_full, dir, sys)
    dc_stripped = PowerFlowData(dc_pf, sys)
    load_outputs!(dc_stripped, no_lcc, sys)
    @test isequal(_load_state(dc_full), _load_state(dc_stripped))
    @test _lcc_state(dc_full) == dc_lcc_start
end

@testset "load_outputs! without LCC datasets starts the angles at a Q-limited magnitude" begin
    pf = ACPowerFlow(; check_reactive_power_limits = true)
    sys = _make_ieee14_scaled_load_system(1.4)
    limited = PowerFlowData(pf, sys)
    @test solve_power_flow!(limited)
    number = minimum(
        n for (n, ix) in PF.get_bus_lookup(limited) if limited.q_limit_flipped[ix, 1]
    )
    bus = PSY.get_bus(sys, number)
    other = PSY.get_bus(sys, 14)
    _add_simple_lcc!(sys, bus, other, 0.01, 0.05, 0.05)
    # These ratios keep the angles of the taps inside their limits.
    lcc = only(get_components(PSY.TwoTerminalLCCLine, sys))
    PSY.set_rectifier_transformer_ratio!(lcc, 2.9)
    PSY.set_inverter_transformer_ratio!(lcc, 3.1)
    # A solved case gives the reactive power of a generator at its limit.
    for gen in get_components(x -> get_number(get_bus(x)) == number, ThermalStandard, sys)
        set_reactive_power_setpoint!(gen, get_reactive_power_limits(gen, u"SU").max * u"SU")
    end
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    ix = PF.get_bus_lookup(source)[number]
    @test source.q_limit_flipped[ix, 1]
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    reader = _reader_without(dir, in(PF.entry_name.(PF.LCC_OUTPUT_TYPES)))
    @test_logs (:warn, r"holds no LCC state") match_mode = :any load_outputs!(
        target, reader, sys)

    # The angles of the taps at the solved voltages.
    reference = PowerFlowData(pf, sys)
    copyto!(PF.get_bus_magnitude(reference), PF.get_bus_magnitude(source))
    PF._set_lcc_angles_from_taps!(reference, 1)
    for side in (:rectifier, :inverter)
        angle = getproperty(target.lcc, side).thyristor_angle_setpoint
        @test angle ≈ getproperty(reference.lcc, side).thyristor_angle_setpoint
    end
end

@testset "load_outputs! that reads no dataset leaves the LCC state" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    data = _solved_two_step_data(pf, sys)
    reader = _reader_without(write_outputs(mktempdir(), data, sys), _ -> true)
    before = _load_state(data)
    load_outputs!(data, reader, sys)
    @test isequal(_load_state(data), before)
end

@testset "load_outputs! that fails in the LCC state leaves data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    dir = write_outputs(mktempdir(), _solved_two_step_data(pf, sys), sys)
    data = PowerFlowData(pf, sys)
    # A power order that no DC current can supply.
    data.lcc.order[1] = PF.LCCOrder("line", false, false, 1.0e6, 0.01, 0.0, 0.0, 0.0)
    _test_failed_load_keeps_data(r"cannot transfer its power setpoint", data, dir, sys)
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
    for T in PF.LCC_STATE_TYPES
        reverse!(PF.output_array(T, source); dims = 1)
    end
    dir = write_outputs(mktempdir(), source, sys)

    target = PowerFlowData(pf, sys)
    @test PF.get_lcc_names(target) == names
    @test PF.get_lcc_names(source) == reverse(names)
    load_outputs!(target, dir, sys)
    @test _lcc_state(target) == expected
    for (T, array) in zip(PF.LCC_STATE_TYPES, expected), (i, name) in enumerate(names)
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
    _test_failed_load_keeps_data(r"differ from the LCCs.*other_lcc", target, dir, sys)

    # A partial set of the LCC datasets.
    _test_failed_load_keeps_data(
        r"some but not all LCC state rows.*PowerFlowLCCRectifierTap",
        PowerFlowData(pf, sys), _reader_without(dir, ==("PowerFlowLCCRectifierTap")), sys)
end

@testset "load_outputs! resets a NaN voltage column to the build start" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    dir = write_outputs(mktempdir(), _solved_two_step_data(pf, sys), sys)
    reader = _reader_without(dir, in(_VOLTAGE_ENTRIES))

    target = PowerFlowData(pf, sys)
    PF.get_bus_angles(target)[:, 2] .= 0.1
    PF.get_bus_angles(target)[4, 2] = NaN
    PF.get_bus_magnitude(target)[:, 2] .= 0.97
    PF.get_bus_magnitude(target)[3, 2] = NaN
    @test !any(==(0.97), PF.get_bus_voltage_setpoint(target)[:, 2])
    column_1 =
        (copy(PF.get_bus_angles(target)[:, 1]), copy(PF.get_bus_magnitude(target)[:, 1]))
    load_outputs!(target, reader, sys)
    @test all(iszero, PF.get_bus_angles(target)[:, 2])
    @test PF.get_bus_magnitude(target)[:, 2] == PF.get_bus_voltage_setpoint(target)[:, 2]
    @test (PF.get_bus_angles(target)[:, 1], PF.get_bus_magnitude(target)[:, 1]) == column_1
end

@testset "load_outputs! after a failed solve leaves no NaN and keeps the PV setpoint" begin
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    pv_bus = first(
        b for b in PSY.get_components(PSY.ACBus, sys) if
        PSY.get_bustype(b) == PSY.ACBusTypes.PV
    )
    @test PSY.get_voltage_setpoint(pv_bus) != 1.03
    PSY.set_voltage_setpoint!(pv_bus, 1.03)
    ref_bus = only(
        b for b in PSY.get_components(PSY.ACBus, sys) if
        PSY.get_bustype(b) == PSY.ACBusTypes.REF
    )
    pf = ACPowerFlow(; time_steps = 2)
    source = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), source, sys)

    failed = _divergent_step_data(pf, sys)
    @test PF.get_converged(failed) == [true, false]
    @test all(isnan, PF.get_bus_magnitude(failed)[:, 2])
    @test all(isnan, PF.get_bus_reactive_power_injections(failed)[:, 2])
    solved_step_1 = [array[:, 1] for array in _injection_arrays(failed)]

    load_outputs!(failed, dir, sys)
    @test !any(isnan, PF.get_bus_angles(failed))
    @test !any(isnan, PF.get_bus_magnitude(failed))
    lookup = PF.get_bus_lookup(failed)
    pv_row = lookup[PSY.get_number(pv_bus)]
    ref_row = lookup[PSY.get_number(ref_bus)]
    @test PF.get_bus_type(failed)[pv_row, 2] == PSY.ACBusTypes.PV
    @test PF.get_bus_magnitude(failed)[pv_row, 2] == 1.03
    @test PF.get_bus_magnitude(failed)[ref_row, 2] == PSY.get_voltage_setpoint(ref_bus)
    @test PF.get_bus_angles(failed)[ref_row, 2] == 0.0
    bus_type = PF.get_bus_type(failed)[:, 2]
    non_ref = bus_type .!= PSY.ACBusTypes.REF
    pq = bus_type .== PSY.ACBusTypes.PQ
    @test PF.get_bus_angles(failed)[non_ref, 2] == PF.get_bus_angles(source)[non_ref, 2]
    @test PF.get_bus_magnitude(failed)[pq, 2] == PF.get_bus_magnitude(source)[pq, 2]

    # The failed solve left NaN in the injections of step 2; the load rebuilds them from the
    # System, so the step solves again once its withdrawals are those of `source`.
    built = PowerFlowData(pf, sys)
    for (loaded, expected, solved) in
        zip(_injection_arrays(failed), _injection_arrays(built), solved_step_1)
        @test loaded[:, 2] == expected[:, 2]
        @test loaded[:, 1] == solved
    end
    PF.get_bus_active_power_withdrawals(failed)[:, 2] .=
        PF.get_bus_active_power_withdrawals(source)[:, 2]
    PF.get_bus_reactive_power_withdrawals(failed)[:, 2] .=
        PF.get_bus_reactive_power_withdrawals(source)[:, 2]
    solve_power_flow!(failed)
    @test all(PF.get_converged(failed))
    @test isapprox(PF.get_bus_angles(failed), PF.get_bus_angles(source); atol = 1e-8)
    @test isapprox(PF.get_bus_magnitude(failed), PF.get_bus_magnitude(source); atol = 1e-8)
end

@testset "load_outputs! prefers PowerFlowVoltage* over Voltage*" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    power_flow_entries = (
        (200, "PowerFlowVoltageAngle", "Angle", IS.NU, "rad", "aux_variables"),
        (300, "PowerFlowVoltageMagnitude", "Voltage", IS.CU, "", "aux_variables"),
    )
    for entries in (
        (_POM_VOLTAGE_ENTRIES..., power_flow_entries...),
        (power_flow_entries..., _POM_VOLTAGE_ENTRIES...),
    )
        (dir, names) = _write_pom_voltage_artifact(mktempdir(), sys; entries = entries)
        data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
        rows = PF.bus_row_index(data, sys, names)
        bus_type = PF.get_bus_type(data)
        load_outputs!(data, dir, sys; execution = 2)
        i_ref =
            only(
                i for (i, row) in enumerate(rows) if bus_type[row, 1] == PSY.ACBusTypes.REF
            )
        for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
            if bus_type[row, t] != PSY.ACBusTypes.REF
                @test PF.get_bus_angles(data)[row, t] ==
                      _pom_value(200, 2, t, i) - _pom_value(200, 2, t, i_ref)
            end
            if bus_type[row, t] == PSY.ACBusTypes.PQ
                @test PF.get_bus_magnitude(data)[row, t] == _pom_value(300, 2, t, i)
            end
        end
    end
end

@testset "load_outputs! errors on two unqualified datasets of one entry" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    (dir, _) = _write_pom_voltage_artifact(mktempdir(), sys; subsets = ("", "rest"))
    _test_failed_load_keeps_data(
        r"2 VoltageAngle datasets on ACBus without qualifiers.*Expected one",
        PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys), dir, sys;
        execution = 2)
end

const _GENERATOR_Q_ENTRY = "PowerFlowGeneratorReactivePower"
const _GENERATOR_P_ENTRY = "PowerFlowGeneratorActivePower"
const _ListedValues = Vector{Pair{Tuple{DataType, String}, Vector{Float64}}}

_thermal(sys, name::String) = PSY.get_component(PSY.ThermalStandard, sys, name)

function _generator_datasets!(datasets, values, axes, axis_data, sys, time_ax, entry, kind,
    subset, listed::_ListedValues, unit_system)
    for U in unique(first(first(p)) for p in listed)
        of_type = [p for p in listed if first(first(p)) == U]
        names = [last(first(p)) for p in of_type]
        (ids, _) = IS.resolve_ids_and_names(sys, U, names)
        type_name = string(nameof(U))
        axis = IS.ComponentAxis([IS.ComponentAxisColumn(type_name)], length(names), subset)
        push!(axes, axis)
        axis_data[("model", IS.axis_name(axis))] = IS.AxisData(
            reshape(Vector{Int64}(ids), 1, :),
            reshape(copy(names), 1, :),
        )
        name = "$(entry)__$(type_name)"
        push!(
            datasets,
            IS.dataset_descriptor(name, entry, IS.OutputAxis[time_ax, axis];
                quantity_kind = kind, unit_system = unit_system, natural_units = ""),
        )
        push!(values, name => permutedims(reduce(hcat, last.(of_type))))
    end
    return
end

# A parser-style artifact of `sys`: one `power_flow` model from another producer that holds
# only the machine datasets, one per entry and device type. `reactive` and `active` give each
# listed device its values, one per time step.
function _write_generator_artifact(
    dir,
    sys,
    n_steps::Int;
    reactive::_ListedValues = _ListedValues(),
    active::_ListedValues = _ListedValues(),
    unit_system = IS.SU,
)
    time_ax = IS.LabelAxis("time_step", string.(1:n_steps))
    axes = IS.OutputAxis[time_ax]
    axis_data = Dict{Tuple{String, String}, IS.AxisData}()
    datasets = IS.OutputDataset[]
    values = Pair{String, Matrix{Float64}}[]
    _generator_datasets!(datasets, values, axes, axis_data, sys, time_ax,
        _GENERATOR_Q_ENTRY, "ReactivePower", "reactive_power", reactive, unit_system)
    _generator_datasets!(datasets, values, axes, axis_data, sys, time_ax,
        _GENERATOR_P_ENTRY, "ActivePower", "active_power", active, unit_system)
    uuid = string(PSY.get_system_uuid(sys))
    bundle = IS.system_bundle_dirname(uuid)
    model = IS.OutputsModel(;
        name = "model",
        model_type = "power_flow",
        source_data_uuid = uuid,
        supports_realized_values_post_calculation = false,
        settings = Dict{String, Any}(
            "base_power" => PSY.get_base_power(sys, u"NU"),
            "network_resolution" => "nodal",
        ),
        axes = axes,
        datasets = datasets,
        tables = IS.OutputTable[],
    )
    doc = IS.OutputsDocument(
        "power_flow",
        IS.ProducerInfo("PowerFlowFileParser", "test", "julia $(VERSION)"),
        Dict(uuid => bundle),
        [model],
    )
    writer = IS.open_outputs_writer(dir, doc; axis_data = axis_data,
        check = PowerOutputSchemas.check_power_convention)
    try
        for (name, array) in values
            IS.write_values!(writer, "model", name, array)
        end
        PSY.to_file(sys, joinpath(dir, bundle))
        IS.finalize!(writer; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(writer)
        rethrow()
    end
    return dir
end

@testset "load_outputs! skips the row of a machine with a setpoint" begin
    sys = _c_sys14()
    PSY.set_reactive_power_setpoint!(_thermal(sys, "Bus2"), nothing)
    fixed = _add_simple_thermal_standard!(
        sys, PSY.get_component(PSY.ACBus, sys, "Bus 2"), 0.1, 0.07)
    fixed_q = PSY.get_reactive_power_setpoint(fixed, u"SU")
    bus3_q = PSY.get_reactive_power_setpoint(_thermal(sys, "Bus3"), u"SU")
    # A NaN in a row that the load skips is not an error.
    dir = _write_generator_artifact(mktempdir(), sys, 2;
        reactive = _ListedValues([
            (PSY.ThermalStandard, "Bus2") => [0.3, 0.35],
            (PSY.ThermalStandard, PSY.get_name(fixed)) => [0.9, NaN],
            (PSY.ThermalStandard, "Bus3") => [0.6, 0.65],
        ]),
        active = _ListedValues([(PSY.ThermalStandard, "Bus2") => [0.9, NaN]]))
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    before = _injection_state(data)
    (bus2, bus3) = (_row(data, sys, "Bus 2"), _row(data, sys, "Bus 3"))
    @test load_outputs!(data, dir, sys) === data
    reactive = PF.get_bus_reactive_power_injections(data)
    @test reactive[bus3, :] == [bus3_q, bus3_q]
    @test isapprox(reactive[bus2, :], [0.3, 0.35] .+ fixed_q; atol = 1e-12)
    after = _injection_state(data)
    after[2][bus2, :] .= before[2][bus2, :]
    @test after == before
end

@testset "load_outputs! starts a machine without a reactive power setpoint at its row" begin
    sys = _c_sys14()
    PSY.set_reactive_power_setpoint!(_thermal(sys, "Bus3"), nothing)
    pf = ACPowerFlow(; time_steps = 2)
    dir = _write_generator_artifact(mktempdir(), sys, 2;
        reactive = _ListedValues([(PSY.ThermalStandard, "Bus3") => [0.25, 0.27]]))
    data = _solved_two_step_data(pf, sys)
    before = _injection_state(data)
    row = _row(data, sys, "Bus 3")
    load_outputs!(data, dir, sys)
    @test PF.get_bus_reactive_power_injections(data)[row, :] == [0.25, 0.27]
    after = _injection_state(data)
    after[2][row, :] .= before[2][row, :]
    @test after == before
    # The loaded injections have not been solved.
    @test !any(PF.get_converged(data))
    @test all(iszero, PF.get_iterations(data))

    dir = _write_generator_artifact(mktempdir(), sys, 2;
        reactive = _ListedValues([(PSY.ThermalStandard, "Bus3") => [0.25, NaN]]))
    _test_failed_load_keeps_data(
        ArgumentError,
        PowerFlowData(pf, sys),
        dir,
        sys;
        holds = ["NaN", "time step \"$(PF.get_time_step_map(data)[2])\"",
            "ThermalStandard Bus3",
            "Bus 3", _GENERATOR_Q_ENTRY],
    )
end

@testset "load_outputs! starts a swing machine without an active power setpoint at its row" begin
    sys = _c_sys14()
    PSY.set_active_power_setpoint!(_thermal(sys, "Bus1"), nothing)
    pf = ACPowerFlow(; time_steps = 2)
    dir = _write_generator_artifact(mktempdir(), sys, 2;
        active = _ListedValues([(PSY.ThermalStandard, "Bus1") => [2.5, 2.6]]))
    data = PowerFlowData(pf, sys)
    load_outputs!(data, dir, sys)
    @test PF.get_bus_active_power_injections(data)[_row(data, sys, "Bus 1"), :] ==
          [2.5, 2.6]

    dir = _write_generator_artifact(mktempdir(), sys, 2;
        active = _ListedValues([(PSY.ThermalStandard, "Bus2") => [0.4, 0.4]]))
    _test_failed_load_keeps_data(
        ArgumentError,
        PowerFlowData(pf, sys),
        dir,
        sys;
        holds = [
            "ThermalStandard Bus1",
            "Bus 1",
            "active_power_setpoint",
            _GENERATOR_P_ENTRY,
        ],
    )
end

@testset "load_outputs! errors when a machine without a reactive power setpoint has no row" begin
    sys = _c_sys14()
    PSY.set_reactive_power_setpoint!(_thermal(sys, "Bus3"), nothing)
    dir = _write_generator_artifact(mktempdir(), sys, 1;
        reactive = _ListedValues([(PSY.ThermalStandard, "Bus2") => [0.3]]))
    _test_failed_load_keeps_data(
        ArgumentError,
        PowerFlowData(ACPowerFlow(), sys),
        dir,
        sys;
        holds = [
            "ThermalStandard Bus3",
            "Bus 3",
            "reactive_power_setpoint",
            _GENERATOR_Q_ENTRY,
        ],
    )
end

@testset "load_outputs! counts the machines without a reactive power setpoint that have no row" begin
    sys = _c_sys14()
    bus2 = PSY.get_component(PSY.ACBus, sys, "Bus 2")
    listed = _add_simple_thermal_standard!(sys, bus2, 0.1, 0.05)
    _add_simple_thermal_standard!(sys, bus2, 0.1, 0.05)
    for gen in PSY.get_components(PSY.ThermalStandard, sys)
        if gen !== listed
            PSY.set_reactive_power_setpoint!(gen, nothing)
        end
    end
    dir = _write_generator_artifact(mktempdir(), sys, 1;
        reactive = _ListedValues([(PSY.ThermalStandard, PSY.get_name(listed)) => [0.3]]))
    message =
        _test_failed_load_keeps_data(ArgumentError, PowerFlowData(ACPowerFlow(), sys),
            dir, sys;
            holds = [
                "6 devices",
                "the first 5:",
                "reactive_power_setpoint",
                _GENERATOR_Q_ENTRY,
            ])
    @test count(r"ThermalStandard \S+ at bus", message) == 5
end

# The missing-row error applies only to an entry that the model holds: a model with voltages
# only, or a DC model (no reactive power), leaves the machines at their build start.
@testset "load_outputs! keeps the build start of a machine whose power the model does not list" begin
    sys = _c_sys14()
    for gen in PSY.get_components(PSY.ThermalStandard, sys)
        PSY.set_reactive_power_setpoint!(gen, nothing)
    end
    pf = ACPowerFlow(; time_steps = 2)
    voltages_only = _reader_without(
        write_outputs(mktempdir(), _solved_two_step_data(pf, sys), sys),
        startswith("PowerFlowGenerator"))
    dc_dir = write_outputs(
        mktempdir(), _solved_two_step_data(DCPowerFlow(; time_steps = 2), sys), sys)
    for source in (voltages_only, dc_dir)
        data = _two_step_data(pf, sys)
        rows = [
            _row(data, sys, PSY.get_name(PSY.get_bus(gen))) for
            gen in PSY.get_components(PSY.ThermalStandard, sys)
        ]
        before = _injection_state(data)
        @test all(iszero, PF.get_bus_reactive_power_injections(data)[rows, :])
        @test load_outputs!(data, source, sys) === data
        @test _injection_state(data) == before
    end
end

@testset "load_outputs! ignores the rows of power that the solve does not take from a machine" begin
    sys = _c_sys14()
    bus1 = PSY.get_component(PSY.ACBus, sys, "Bus 1")
    at_pq = _add_simple_thermal_standard!(
        sys, PSY.get_component(PSY.ACBus, sys, "Bus 4"), 0.1, 0.05)
    _add_simple_condenser!(sys, bus1, 0.1)
    extra_bus =
        _add_simple_bus!(sys, 999, PSY.ACBusTypes.PQ, PSY.get_base_voltage(bus1))
    line = _add_simple_line!(sys, bus1, extra_bus)
    isolated = _add_simple_thermal_standard!(sys, extra_bus, 0.1, 0.05)
    PSY.set_available!(line, false)
    PSY.set_bustype!(extra_bus, PSY.ACBusTypes.ISOLATED)
    names = [PSY.get_name(at_pq), PSY.get_name(isolated)]
    # A machine at a PQ bus, a condenser at the REF bus (it injects no active power), and a
    # machine at an isolated bus.
    dir = _write_generator_artifact(mktempdir(), sys, 1;
        reactive = _ListedValues(
            [
                [(PSY.ThermalStandard, n) => [0.2] for n in names];
                (PSY.SynchronousCondenser, "condenser_1") => [0.3]
            ],
        ),
        active = _ListedValues(
            [
                [(PSY.ThermalStandard, n) => [0.4] for n in names];
                (PSY.SynchronousCondenser, "condenser_1") => [0.7]
            ],
        ))
    data = PowerFlowData(ACPowerFlow(), sys)
    @test !haskey(PF.get_bus_lookup(data), 999)
    before = _injection_state(data)
    @test load_outputs!(data, dir, sys) === data
    @test _injection_state(data) == before
end

@testset "load_outputs! errors on the row of a machine that is unavailable or not in the System" begin
    sys = _c_sys14()
    bus2 = PSY.get_component(PSY.ACBus, sys, "Bus 2")
    offline = _add_simple_thermal_standard!(sys, bus2, 0.1, 0.05)
    PSY.set_available!(offline, false)
    removed = _add_simple_thermal_standard!(sys, bus2, 0.1, 0.05)
    for (device, reason) in ((offline, "unavailable"), (removed, "does not hold"))
        dir = _write_generator_artifact(mktempdir(), sys, 1;
            active = _ListedValues([
                (PSY.ThermalStandard, PSY.get_name(device)) => [0.2],
            ]))
        if device === removed
            PSY.remove_component!(sys, removed)
        end
        _test_failed_load_keeps_data(
            ArgumentError,
            PowerFlowData(ACPowerFlow(), sys),
            dir,
            sys;
            holds = ["ThermalStandard $(PSY.get_name(device))", reason, _GENERATOR_P_ENTRY],
        )
    end
end

@testset "load_outputs! errors on a machine dataset that is not on the system base" begin
    sys = _c_sys14()
    dir = _write_generator_artifact(mktempdir(), sys, 1;
        reactive = _ListedValues([(PSY.ThermalStandard, "Bus2") => [0.1]]),
        unit_system = IS.CU)
    _test_failed_load_keeps_data(
        ArgumentError,
        PowerFlowData(ACPowerFlow(), sys),
        dir,
        sys;
        holds = ["PowerFlowGeneratorReactivePower__ThermalStandard", "CU", "SU"],
    )
end

@testset "load_outputs! reads the one unqualified machine dataset of a device type" begin
    sys = _c_sys14()
    PSY.set_reactive_power_setpoint!(_thermal(sys, "Bus3"), nothing)
    dir = _write_generator_artifact(mktempdir(), sys, 1;
        reactive = _ListedValues([(PSY.ThermalStandard, "Bus3") => [0.25]]))
    function with_copy(qualifiers)
        reader = IS.open_outputs_reader(dir)
        model = only(IS.get_models(IS.get_document(reader)))
        dataset = only(IS.get_datasets(model))
        axes = IS.OutputAxis[
            IS.get_axis(reader, "model", name) for name in IS.get_axis_names(dataset)
        ]
        push!(
            IS.get_datasets(model),
            IS.dataset_descriptor("copy", _GENERATOR_Q_ENTRY, axes;
                quantity_kind = "ReactivePower", unit_system = IS.SU,
                qualifiers = qualifiers),
        )
        return (reader, dataset)
    end
    pf = ACPowerFlow()

    # Beside a qualified dataset of the entry, the unqualified one loads.
    (reader, _) = with_copy(Dict("bound" => "lower"))
    data = PowerFlowData(pf, sys)
    load_outputs!(data, reader, sys)
    @test PF.get_bus_reactive_power_injections(data)[_row(data, sys, "Bus 3"), 1] == 0.25

    (reader, _) = with_copy(Dict{String, String}())
    _test_failed_load_keeps_data(
        r"2 PowerFlowGeneratorReactivePower datasets on ThermalStandard without qualifiers.*Expected one",
        PowerFlowData(pf, sys), reader, sys)

    # An entry that the model holds only with qualifiers is an error, not a missing dataset.
    (reader, dataset) = with_copy(Dict("bound" => "lower"))
    IS.get_qualifiers(dataset)["bound"] = "upper"
    _test_failed_load_keeps_data(
        r"no PowerFlowGeneratorReactivePower dataset on ThermalStandard without qualifiers",
        PowerFlowData(pf, sys), reader, sys)
end

function _generator_values(dir)
    reader = IS.open_outputs_reader(dir)
    model = only(IS.get_models(IS.get_document(reader)))
    return Dict(
        IS.get_name(d) => first(IS.read_dataset(Float64, reader, "model", IS.get_name(d)))
        for
        d in IS.get_datasets(model) if
        startswith(IS.get_entry_type(d), "PowerFlowGenerator")
    )
end

@testset "load_outputs! round trip of machines without setpoints starts at the solution" begin
    sys = _c_sys14()
    for gen in PSY.get_components(PSY.ThermalStandard, sys)
        PSY.set_reactive_power_setpoint!(gen, nothing)
    end
    PSY.set_active_power_setpoint!(_thermal(sys, "Bus1"), nothing)
    pf = ACPowerFlow(; time_steps = 2)
    solved = _solved_two_step_data(pf, sys)
    dir = write_outputs(mktempdir(), solved, sys)

    data = _two_step_data(pf, sys)
    @test !isapprox(_injection_arrays(data)[2], _injection_arrays(solved)[2]; atol = 1e-6)
    load_outputs!(data, dir, sys)
    for (loaded, expected) in zip(_injection_arrays(data), _injection_arrays(solved))
        @test isapprox(loaded, expected; atol = 1e-9)
    end
    # The loaded data writes the same machine rows again.
    written = _generator_values(dir)
    rewritten = _generator_values(write_outputs(mktempdir(), data, sys))
    @test Set(keys(rewritten)) == Set(keys(written))
    for (name, values) in written
        @test isapprox(rewritten[name], values; atol = 1e-9)
    end
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    @test all(iszero, PF.get_iterations(data))
    @test isapprox(PF.get_bus_angles(data), PF.get_bus_angles(solved); atol = 1e-10)
    @test isapprox(PF.get_bus_magnitude(data), PF.get_bus_magnitude(solved); atol = 1e-10)

    # DC data takes the active power of the swing machine and no reactive power.
    dc = PowerFlowData(DCPowerFlow(; time_steps = 2), sys)
    before = _injection_state(dc)
    ref = _row(dc, sys, "Bus 1")
    load_outputs!(dc, dir, sys)
    @test isapprox(PF.get_bus_active_power_injections(dc)[ref, :],
        PF.get_bus_active_power_injections(solved)[ref, :]; atol = 1e-9)
    after = _injection_state(dc)
    after[1][ref, :] .= before[1][ref, :]
    @test after == before
end

# The REF angle of `source` is set before its solve, so the solve holds it there and the
# artifact holds the solution shifted by it.
function _solved_with_ref_angles(pf, sys, ref_angles::Dict{Int, Float64})
    source = PowerFlowData(pf, sys)
    for (bus_number, angle) in ref_angles
        PF.get_bus_angles(source)[_row(source, bus_number), :] .= angle
    end
    solve_power_flow!(source)
    @test all(PF.get_converged(source))
    return source
end

@testset "load_outputs! takes the angles of each island relative to its own REF angle" begin
    sys = _make_two_island_system()
    for pf in (ACPowerFlow(), DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        solution = _solved_with_ref_angles(pf, sys, Dict{Int, Float64}())
        source = _solved_with_ref_angles(pf, sys, Dict(1 => 0.2, 4 => -0.3))
        islands = (
            [_row(source, n) for n in 1:3] => 0.2,
            [_row(source, n) for n in 4:6] => -0.3,
        )
        for (rows, angle) in islands
            @test isapprox(PF.get_bus_angles(source)[rows, :],
                PF.get_bus_angles(solution)[rows, :] .+ angle; atol = 1e-9)
        end
        dir = write_outputs(mktempdir(), source, sys)

        data = PowerFlowData(pf, sys)
        load_outputs!(data, dir, sys)
        @test PF.get_bus_angles(data)[_row(data, 1), 1] == 0.0
        @test PF.get_bus_angles(data)[_row(data, 4), 1] == 0.0
        @test isapprox(PF.get_bus_angles(data), PF.get_bus_angles(solution); atol = 1e-9)
    end

    # DC data of a System without a REF bus has no REF row: the angles load as the artifact
    # holds them.
    sys = _c_sys14()
    pf = DCPowerFlow()
    source = _solved_with_ref_angles(pf, sys, Dict(1 => 0.2))
    dir = write_outputs(mktempdir(), source, sys)
    PSY.set_bustype!(PSY.get_component(PSY.ACBus, sys, "Bus 1"), PSY.ACBusTypes.PV)
    data = PowerFlowData(pf, sys)
    @test !any(==(PSY.ACBusTypes.REF), PF.get_bus_type(data))
    load_outputs!(data, dir, sys)
    @test PF.get_bus_angles(data) == PF.get_bus_angles(source)
end

@testset "load_outputs! errors when the angle dataset has no row for a REF bus" begin
    sys = _c_sys14()
    (dir, _) = _write_pom_voltage_artifact(mktempdir(), sys; skip = ("Bus 1",))
    data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
    @test PF.get_bus_type(data)[_row(data, sys, "Bus 1"), 1] == PSY.ACBusTypes.REF
    _test_failed_load_keeps_data(
        ArgumentError,
        data,
        dir,
        sys;
        holds = ["VoltageAngle", "decision_model", "REF bus \"Bus 1\""],
        execution = 2,
    )
end

@testset "load_outputs! sets the voltage target of a bus without a setpoint at each time step" begin
    sys = _c_sys14()
    PSY.set_voltage_setpoint!(PSY.get_bus(sys, 2), nothing)
    (dir, names) = _write_pom_voltage_artifact(mktempdir(), sys)
    data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
    @test PF.get_unscheduled_buses(data) == [2]
    warning = r"1 PV or REF bus from the magnitudes of model decision_model: bus 2\."
    # The model holds no machine Q, so other warnings can come first.
    @test_logs (:warn, warning) match_mode = :any min_level = Logging.Warn load_outputs!(
        data, dir, sys; execution = 2)
    row = _row(data, 2)
    i = findfirst(==("Bus 2"), names)
    for t in 1:_POM_HORIZON
        @test PF.get_bus_magnitude(data)[row, t] == _pom_value(100, 2, t, i)
        @test PF.get_bus_voltage_setpoint(data)[row, t] == _pom_value(100, 2, t, i)
    end
    @test isempty(PF.get_unscheduled_buses(data))
end

@testset "load_outputs! errors when a bus without a setpoint has no magnitude" begin
    sys = _c_sys14()
    pf = ACPowerFlow(; time_steps = _POM_HORIZON)
    PSY.set_voltage_setpoint!(PSY.get_bus(sys, 2), nothing)
    (dir, _) = _write_pom_voltage_artifact(mktempdir(), sys;
        entries = (_POM_VOLTAGE_ENTRIES[2],), skip = ("Bus 2",))
    data = PowerFlowData(pf, sys)
    @test PF.get_unscheduled_buses(data) == [2]
    _test_failed_load_keeps_data(ArgumentError, data, dir, sys;
        holds = ["decision_model", "row in its VoltageMagnitude dataset",
            "1 PV or REF bus without a voltage setpoint: bus 2 \"Bus 2\" (ThermalStandard Bus2)",
        ], execution = 2)
    @test PF.get_unscheduled_buses(data) == [2]

    (dir, _) = _write_pom_voltage_artifact(mktempdir(), sys;
        entries = (_POM_VOLTAGE_ENTRIES[1],))
    _test_failed_load_keeps_data(ArgumentError, data, dir, sys;
        holds = ["decision_model", "no voltage magnitude dataset",
            "bus 2 \"Bus 2\" (ThermalStandard Bus2)"], execution = 2)
    @test PF.get_unscheduled_buses(data) == [2]
end

@testset "load_outputs! errors on a NaN angle at a REF bus" begin
    sys = _c_sys14()
    (dir, _) = _write_pom_voltage_artifact(mktempdir(), sys; nan = ("Bus 1",))
    data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
    @test PF.get_bus_type(data)[_row(data, sys, "Bus 1"), 1] == PSY.ACBusTypes.REF
    _test_failed_load_keeps_data(
        r"Dataset VoltageAngle of model decision_model holds NaN at time step .* for bus \"Bus 1\"",
        data, dir, sys; execution = 2)
end

@testset "load_outputs! keeps a power that a caller supplied for a null P" begin
    sys = _c_sys14()
    solved = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(solved)
    dir = write_outputs(joinpath(mktempdir(), "artifact"), solved, sys)
    gen = get_component(ThermalStandard, sys, "Bus6")
    set_active_power_setpoint!(gen, nothing)

    data = PowerFlowData(ACPowerFlow(), sys)
    @test_throws "Bus6" load_outputs!(data, dir, sys)
    PF.add_active_power!(data, gen, [0.2])
    before = copy(PF.get_bus_active_power_injections(data))
    load_outputs!(data, dir, sys)
    @test PF.get_bus_active_power_injections(data) == before
    @test solve_power_flow!(data)

    # The load rebuilds a NaN column from the System, which has no power for the device.
    PF.get_bus_active_power_injections(data)[:, 1] .= NaN
    @test_throws "Bus6" load_outputs!(data, dir, sys)
end

@testset "load_outputs! warns that it rebuilds the injections of a failed step" begin
    sys = _c_sys14()
    solved = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(solved)
    dir = write_outputs(joinpath(mktempdir(), "artifact"), solved, sys)
    data = PowerFlowData(ACPowerFlow(), sys)
    built = copy(PF.get_bus_active_power_injections(data))
    PF.get_bus_active_power_injections(data)[:, 1] .= NaN
    @test_logs (:warn, r"time steps \[1\] again from the System") match_mode = :any min_level =
        Logging.Warn load_outputs!(data, dir, sys)
    @test PF.get_bus_active_power_injections(data) ≈ built
end

# The start that `load_outputs!` gives `target` for the stored voltages of the solved `source`.
function _start_from_stored_voltages!(target, source)
    copyto!(PF.get_bus_magnitude(target), PF.get_bus_magnitude(source))
    copyto!(PF.get_bus_angles(target), PF.get_bus_angles(source))
    copyto!(target.q_limit_start, PF.get_bus_magnitude(source))
    PF._start_from_loaded_voltages!(
        target, zeros(Bool, 0, 0), copy(PF.get_bus_reactive_power_injections(target)))
    return target
end

@testset "a generator that the stored solution leaves at a Q limit starts there" begin
    pf = ACPowerFlow(; check_reactive_power_limits = true)
    sys = _make_ieee14_scaled_load_system(1.4)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    limited = findall(view(source.q_limit_flipped, :, 1))
    @test !isempty(limited)

    target = PowerFlowData(pf, sys)
    copyto!(
        PF.get_bus_reactive_power_injections(target),
        PF.get_bus_reactive_power_injections(source),
    )
    _start_from_stored_voltages!(target, source)
    @test findall(!iszero, view(target.q_limit_start, :, 1)) == limited
    @test solve_power_flow!(target)
    @test PF.get_q_limit_round_count(target, 1) == 1
    @test PF.get_bus_type(target) == PF.get_bus_type(source)
    @test isapprox(PF.get_bus_magnitude(target), PF.get_bus_magnitude(source); atol = 1e-8)
    @test all(iszero, target.q_limit_start)

    # A PV bus with a Q inside its limits does not start as limited.
    inside = PowerFlowData(pf, sys)
    q = PF.get_bus_reactive_power_injections(inside)
    copyto!(q, PF.get_bus_reactive_power_injections(source))
    ix = first(limited)
    q[ix, 1] = sum(inside.bus_reactive_power_bounds[ix, 1]) / 2
    _start_from_stored_voltages!(inside, source)
    @test iszero(inside.q_limit_start[ix, 1])
end

@testset "load_outputs! keeps the voltage of a radial converter bus" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_line!(sys, b2, b4, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 0.2, 0.05)
    add_component!(
        sys,
        TwoTerminalVSCLine(;
            name = "vsc", available = true, arc = _get_or_make_arc(sys, b3, b4),
            rating = 2.0, g = 1 / 32.0, rated_dc_voltage = 400.0,
            dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
            ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
            power_factor_setpoint_from = 1.0, dc_voltage_setpoint_from = 1.05,
            reactive_power_setpoint_from = 0.3,
            dc_control_to = PSY.VSCDCControlModes.DC_POWER,
            ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
            power_factor_setpoint_to = 1.0, dc_power_setpoint_to = 0.4,
            reactive_power_setpoint_to = 0.2, input_basis = u"CU",
        ),
    )
    source = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(source)
    dir = write_outputs(joinpath(mktempdir(), "artifact"), source, sys)
    target = PowerFlowData(ACPowerFlow(), sys)
    load_outputs!(target, dir, sys)
    @test isapprox(PF.get_bus_magnitude(target), PF.get_bus_magnitude(source); atol = 1e-8)
    @test isapprox(PF.get_bus_angles(target), PF.get_bus_angles(source); atol = 1e-8)
end

function _with_scaled_second_step!(data)
    data.bus_active_power_withdrawals[:, 2] .*= 0.95
    data.bus_reactive_power_withdrawals[:, 2] .*= 0.9
    return data
end

# A restart does not search for the device settings again, and it ends at the same solution.
@testset "a load of a solution with controls starts at its device settings, $mode, $(nameof(S))" for mode in
                                                                                                     (
        PF.DiscreteControl(), PF.ContinuousControl()),
    S in (PF.NewtonRaphsonACPowerFlow, PF.TrustRegionACPowerFlow)

    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 14)
    _add_switched_shunt!(
        sys, 9; voltage_setpoint = 1.03, deadband = 0.02, n_steps = 10, mvar_per_step = 5.0,
    )
    _add_switched_shunt!(
        sys, 13; voltage_setpoint = 1.02, deadband = 0.02, n_steps = 10, mvar_per_step = 2.0,
    )
    pf = ACPolarPowerFlow{S}(;
        device_control = mode, check_reactive_power_limits = true, time_steps = 2)
    build() = _with_scaled_second_step!(PowerFlowData(pf, sys))
    source = build()
    @test solve_power_flow!(source)
    set = source.inner_control
    @test maximum(abs, set.u .- set.u0) > 0.01
    dir = write_outputs(mktempdir(), source, sys)

    restart = build()
    load_outputs!(restart, dir, sys)
    @test restart.inner_control.loaded_u == set.u
    @test solve_power_flow!(restart)
    @test all(isnan, restart.inner_control.loaded_u)
    @test all(<=(3), PF.get_inner_solve_count(restart, t) for t in 1:2)
    @test all(PF.get_inner_solve_count(restart, t) >= 1 for t in 1:2)
    @test isapprox(restart.inner_control.u, set.u; atol = 1e-6)
    @test isapprox(restart.bus_magnitude, source.bus_magnitude; atol = 1e-6)

    # With another load, the settings are only a start: the devices still regulate.
    changed = build()
    load_outputs!(changed, dir, sys)
    changed.bus_reactive_power_withdrawals .*= 0.6
    fresh = build()
    fresh.bus_reactive_power_withdrawals .*= 0.6
    @test solve_power_flow!(changed)
    @test solve_power_flow!(fresh)
    # A discrete device can stay on another step that is also in its band.
    for (k, row) in enumerate(set.rows), t in 1:2
        y = changed.bus_magnitude[row.regulated_ix, t]
        in_band = row.y_lo - 1e-6 <= y <= row.y_hi + 1e-6
        @test in_band ||
              isapprox(
            changed.inner_control.u[k, t],
            fresh.inner_control.u[k, t];
            atol = 1e-6,
        )
    end

    # A load without settings removes those of an earlier load.
    load_outputs!(restart, dir, sys)
    load_outputs!(restart, _reader_without(dir, ==("PowerFlowControlSetting")), sys)
    @test all(isnan, restart.inner_control.loaded_u)
    @test solve_power_flow!(restart)

    # A device without a listed setting starts at its data setting.
    _add_switched_shunt!(
        sys, 10; voltage_setpoint = 1.03, deadband = 0.06, n_steps = 5, mvar_per_step = 2.0,
    )
    more = build()
    load_outputs!(more, dir, sys)
    @test count(isnan, view(more.inner_control.loaded_u, :, 1)) == 1
    @test_logs (:warn, r"do not list 1 devices") match_mode = :any min_level =
        Logging.Warn begin
        @test solve_power_flow!(more)
    end
end

@testset "a FACTS device that the loaded settings do not list starts at its balance" begin
    sys = _make_remote_statcom_system(; max_shunt_current = 100.0)
    _add_switched_shunt!(
        sys, 2; voltage_setpoint = 1.0, deadband = 0.4, n_steps = 5, mvar_per_step = 2.0,
    )
    pf = ACPowerFlow(; device_control = PF.ContinuousControl())
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    set = source.inner_control
    facts = set.offsets.facts + 1
    @test abs(set.u[facts, 1]) > 1e-2
    target = PowerFlowData(pf, sys)
    load_outputs!(target, write_outputs(mktempdir(), source, sys), sys)
    target.inner_control.loaded_u[facts, 1] = NaN
    @test_logs (:warn, r"do not list 1 FACTS") match_mode = :any min_level = Logging.Warn begin
        @test solve_power_flow!(target)
    end
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(target.inner_control.u, set.u; atol = 1e-6)
end

@testset "the FACTS balance counts the converters and the load cut at the bus" begin
    sys = _build_vsc_pq_system(; q_set_from = 0.25)
    vsc = only(PSY.get_components(PSY.TwoTerminalVSCLine, sys))
    bus = PSY.get_from(PSY.get_arc(vsc))
    other = PSY.get_to(PSY.get_arc(vsc))
    _add_facts_shunt!(sys, PSY.get_number(bus); max_shunt_current = 5000.0)
    _add_simple_lcc!(sys, bus, other, 0.01, 0.1, 0.1)
    model = PF.ConstantImpedanceLoadModel(; v_break = 0.9)
    pf = ACPowerFlow(;
        device_control = PF.ContinuousControl(),
        solution_parameters = PF.SolutionParameters(; low_voltage_load_model = model),
    )
    data = PowerFlowData(pf, sys)
    set = data.inner_control
    ix = only(data.controlled_devices.facts).bus_ix
    data.bus_magnitude[ix, 1] = 0.7
    dcn = PF.get_dc_network(data)
    converters = findall(==(ix), dcn.converter_ac_bus_ix)
    @test !iszero(sum(dcn.q_c[converters, 1]))
    @test !iszero(data.bus_reactive_power_withdrawals[ix, 1])
    PF._update_ybus_lcc!(data, 1)
    k = set.offsets.facts + 1
    x = PF.calculate_x0(data, 1)
    x[set.tail_offset + set.tail_slot[k]] =
        PF._balancing_facts_output(data, only(data.controlled_devices.facts), k, 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    residual(data, x, 1)
    @test abs(residual.Rv[2 * ix]) <= 1e-8
end

@testset "time steps with an LCC and a FACTS device at one bus start alike" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    _add_facts_shunt!(sys, 14; max_shunt_current = 20.0)
    _add_simple_lcc!(sys, PSY.get_bus(sys, 14), PSY.get_bus(sys, 13), 0.01, 0.1, 0.1)
    pf = ACPowerFlow(; time_steps = 2, device_control = PF.ContinuousControl())
    data = PowerFlowData(pf, sys)
    @test all(solve_power_flow!(data))
    @test PF.get_iterations(data)[1] == PF.get_iterations(data)[2]
    @test data.bus_magnitude[:, 1] == data.bus_magnitude[:, 2]
end

@testset "the FACTS balance takes the withdrawals at the start magnitude" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230, 1.01)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_zip_load!(
        sys, b2;
        constant_current_reactive_power = 10.0,
        constant_impedance_reactive_power = 20.0,
    )
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    ix = PF.get_bus_lookup(data)[2]
    q = data.bus_reactive_power_injections[ix, 1]
    data.q_limit_start[ix, 1] = data.bus_magnitude[ix, 1]
    data.bus_magnitude[ix, 1] = 0.89
    @test PF._balancing_reactive_injection(data, ix, 1) ≈ q atol = 1e-8
end

@testset "a FACTS device starts at the output that balances its bus" begin
    pf = ACPowerFlow(; device_control = PF.ContinuousControl())
    sys = _make_remote_statcom_system(; max_shunt_current = 100.0)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    @test abs(source.inner_control.u[1, 1]) > 1e-2

    target = _start_from_stored_voltages!(PowerFlowData(pf, sys), source)
    @test isapprox(target.inner_control.u, source.inner_control.u; atol = 1e-6)
    @test solve_power_flow!(target)
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(PF.get_bus_magnitude(target), PF.get_bus_magnitude(source); atol = 1e-8)
end

@testset "FACTS devices that share a regulated bus start at their common share, same bus = $same" for same in
                                                                                                      (
    false, true)
    pf = ACPowerFlow(; device_control = PF.ContinuousControl())
    sys = _make_remote_statcom_system(; max_shunt_current = 100.0)
    b3 = PSY.get_bus(sys, 3)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b4, b3, 0.01, 0.15, 0.0)
    if same
        b4 = PSY.get_bus(only(get_components(FACTSControlDevice, sys)))
    end
    second = FACTSControlDevice(;
        name = "statcom_4_reg_3",
        available = true,
        bus = b4,
        remote_regulated_bus = b3,
        control_mode = PSY.FACTSOperationModes.NML,
        shunt_control_type = PSY.FACTSShuntControlType.STATCOM,
        input_basis = u"CU",
    )
    set_max_shunt_current!(second, 50.0 * u"MVA")
    set_max_reactive_power!(second, 9999.0 * u"MVA")
    add_component!(sys, second)
    source = PowerFlowData(pf, sys)
    @test length(only(source.inner_control.groups).members) == 2
    @test solve_power_flow!(source)
    @test abs(source.inner_control.ξ[1, 1] - 0.5) > 1e-2

    target = _start_from_stored_voltages!(PowerFlowData(pf, sys), source)
    @test isapprox(target.inner_control.ξ, source.inner_control.ξ; atol = 1e-6)

    # One listed device keeps its output. The other one gives the rest of the balance.
    missed = PowerFlowData(pf, sys)
    load_outputs!(missed, write_outputs(mktempdir(), source, sys), sys)
    set = missed.inner_control
    rows = set.offsets.facts .+ (1:2)
    set.loaded_u[rows, 1] .= source.inner_control.u[rows, 1]
    set.u[rows, 1] .= source.inner_control.u[rows, 1]
    set.loaded_u[rows[2], 1] = NaN
    @test PF._balance_missing_facts!(missed, 1) == [rows[2]]
    @test set.u[rows[2], 1] ≈ source.inner_control.u[rows[2], 1] atol = 1e-6
    if same
        # A listed device that gives half of its output: the other one gives the rest.
        u_1, u_2 = source.inner_control.u[rows, 1]
        set.loaded_u[rows, 1] .= (NaN, u_2 / 2)
        set.u[rows, 1] .= (0.0, u_2 / 2)
        PF._balance_missing_facts!(missed, 1)
        @test set.u[rows[1], 1] ≈ u_1 + u_2 / 2 atol = 1e-6
    end

    @test solve_power_flow!(target)
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(PF.get_bus_magnitude(target), PF.get_bus_magnitude(source); atol = 1e-8)
end

@testset "a dead-end bus starts at the voltage that makes its current zero" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_line!(sys, b2, b3, 0.01, 0.1, 0.0)
    _add_simple_load!(sys, b2, 50.0, 20.0)
    source = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(source)
    stale = PowerFlowData(ACPowerFlow(), sys)
    copyto!(PF.get_bus_angles(stale), PF.get_bus_angles(source))
    copyto!(PF.get_bus_magnitude(stale), PF.get_bus_magnitude(source))
    ix = PF.get_bus_lookup(stale)[3]
    PF.get_bus_magnitude(stale)[ix, 1] = 1.2
    PF._start_from_loaded_voltages!(
        stale, zeros(Bool, 0, 0), copy(PF.get_bus_reactive_power_injections(stale)))
    @test isapprox(PF.get_bus_magnitude(stale), PF.get_bus_magnitude(source); atol = 1e-8)
    @test isapprox(PF.get_bus_angles(stale), PF.get_bus_angles(source); atol = 1e-8)
end

# Reference: the equations of `N` series bridges in volts and ohms.
@testset "LCC converters at their tap settings draw the Q of the bridge equations" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 138, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 138, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_lcc!(sys, b1, b2, 0.0, 0.0, 0.0)
    lcc = only(get_components(PSY.TwoTerminalLCCLine, sys))
    (N, Xc, E, ratio, Vdc, P) = (2, 0.633, 138.0, 0.13, 42.2, 150.0)
    PSY.set_power_transfer_setpoint!(lcc, P / 100 * u"SU")
    PSY.set_scheduled_dc_voltage!(lcc, Vdc)
    PSY.set_rectifier_delay_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(30)))
    PSY.set_inverter_extinction_angle_limits!(lcc, (min = deg2rad(5), max = deg2rad(30)))
    for (prefix, tap) in (("rectifier", 1.0), ("inverter", 1.025))
        set!(name, value) =
            getproperty(PSY, Symbol("set_$(prefix)_$(name)!"))(lcc, value)
        set!("bridges", N)
        set!("xc", Xc)
        set!("base_voltage", E)
        set!("transformer_ratio", ratio)
        set!("tap_setting", tap)
    end
    data = PowerFlowData(ACPowerFlow(), sys)
    PF._set_lcc_angles_from_taps!(data, 1)
    I = P / Vdc
    for (converter, tap) in ((data.lcc.rectifier, 1.0), (data.lcc.inverter, 1.025))
        t, α = converter.tap[1, 1], converter.thyristor_angle[1, 1]
        @test converter.tap_base[1] / t ≈ tap
        Vd0 = N * 3 * sqrt(2) / π * E * ratio / tap
        @test cos(α) ≈ (Vdc + N * 3 / π * Xc * I) / Vd0
        ϕ = PF._calculate_ϕ_lcc(
            t, α, data.lcc.i_dc[1, 1], converter.transformer_reactance[1], 1.0)
        @test cos(ϕ) ≈ Vdc / Vd0
    end
end

@testset "a load does not read a tap ratio as a phase angle, $mode" for mode in (
    PF.DiscreteControl(), PF.ContinuousControl())
    sys = _make_flow_tap_system()
    pf = ACPolarPowerFlow(; device_control = mode)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)

    circuit = PSY.get_circuit(only(get_components(TwoWindingTransformer, sys)))
    PSY.set_control_objective!(circuit, PSY.TransformerControlObjective.ACTIVE_POWER_FLOW)
    PSY.set_phase_angle_limits!(circuit, (min = -pi / 6, max = pi / 6))
    PSY.set_controlled_active_power_flow_limits!(
        circuit, (min = -5.0u"SU", max = 0.0u"SU"))
    changed, fresh = PowerFlowData(pf, sys), PowerFlowData(pf, sys)
    load_outputs!(changed, dir, sys)
    @test all(isnan, changed.inner_control.loaded_u)
    @test solve_power_flow!(changed)
    @test solve_power_flow!(fresh)
    @test changed.inner_control.u ≈ fresh.inner_control.u atol = 1e-6
end

function _without_entry(dir, entry)
    return _reader_without(dir, ==(entry))
end

@testset "load_outputs! takes the Q-limit start from the stored Q" begin
    pf = ACPowerFlow(; check_reactive_power_limits = true)
    sys = _make_ieee14_scaled_load_system(1.4)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    limited = findall(view(source.q_limit_flipped, :, 1))
    @test !isempty(limited)
    dir = write_outputs(mktempdir(), source, sys)
    function test_start(target, reader)
        load_outputs!(target, reader, sys)
        @test findall(!iszero, view(target.q_limit_start, :, 1)) == limited
        @test solve_power_flow!(target)
        @test PF.get_q_limit_round_count(target, 1) == 1
        @test PF.get_bus_type(target) == PF.get_bus_type(source)
    end
    # The System holds Q setpoints that are not the stored Q.
    test_start(PowerFlowData(pf, sys), IS.open_outputs_reader(dir))
    # Data that already holds the limited buses as PQ.
    test_start(source, IS.open_outputs_reader(dir))
    # No machine Q: the balance at the loaded voltages decides.
    @test_logs (:warn, r"holds no reactive power") match_mode = :any min_level =
        Logging.Warn test_start(
        PowerFlowData(pf, sys),
        _without_entry(dir, "PowerFlowGeneratorReactivePower"),
    )
end

@testset "the Q-limit estimate of a load reads the device settings, $device" for device in
                                                                                 (
    :tap, :shunt, :facts)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    gen = _add_simple_thermal_standard!(sys, b3, 0.2, 0.0)
    set_reactive_power_limits!(gen, (min = -0.05u"SU", max = 0.05u"SU"))
    _add_mp_load!(sys, b2, 0.5, 0.7)
    _add_simple_line!(sys, b1, b2, 1e-2, 1e-1, 0.0)
    _add_simple_line!(sys, b2, b3, 1e-2, 5e-2, 0.0)
    if device == :tap
        add_component!(
            sys,
            TwoWindingTransformer(;
                name = "tap_1_3",
                circuit = TransformerCircuit(;
                    available = true, arc = Arc(; from = b1, to = b3), r = 0.01, x = 0.10,
                    tap = 1.0, rating = 1.0, base_power = 100.0,
                    control_objective = PSY.TransformerControlObjective.REACTIVE_POWER_FLOW,
                    tap_ratio_limits = (min = 0.9, max = 1.1),
                    controlled_reactive_power_flow_limits = (min = 0.05, max = 0.07),
                    input_basis = u"CU",
                ),
                input_basis = u"CU",
            ),
        )
    elseif device == :shunt
        _add_switched_shunt!(sys, 3; voltage_setpoint = 0.99, deadband = 0.002)
    else
        _add_facts_shunt!(sys, 3; voltage_setpoint = 0.99)
    end
    pf = ACPolarPowerFlow(;
        device_control = PF.ContinuousControl(), check_reactive_power_limits = true)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    ix = PF.get_bus_lookup(source)[3]
    set = source.inner_control
    @test isapprox(source.bus_reactive_power_injections[ix, 1], 0.05; atol = 1e-8)
    @test abs(only(set.u) - only(set.u0)) > 1e-2
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    load_outputs!(target, _without_entry(dir, "PowerFlowGeneratorReactivePower"), sys)
    q =
        PF._balancing_reactive_injection(target, ix, 1) -
        PF._loaded_facts_injection(target, ix, 1)
    @test isapprox(q, source.bus_reactive_power_injections[ix, 1]; atol = 1e-6)
    @test solve_power_flow!(target)
    @test PF.get_q_limit_round_count(target, 1) == 1
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(target.bus_magnitude, source.bus_magnitude; atol = 1e-8)
end

@testset "the Q-limit estimate reads the start of a shunt that a caller changed" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 1e-2, 1e-1, 0.0)
    _add_mp_load!(sys, b2, 0.5, 0.7)
    shunt = _add_switched_shunt!(sys, 2; voltage_setpoint = 0.99, deadband = 0.002)
    data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.ContinuousControl()), sys)
    set = data.inner_control
    set.loaded_u[:, 1] .= 0.2
    @test isapprox(PF._loaded_control_injection(data, 2, 1), 0.2; atol = 1e-12)
    PF.clear_injection_data!(data)
    PF.add_switched_admittance!(data, shunt, [0.05])
    set.loaded_u[:, 1] .= 0.2
    @test isapprox(PF._loaded_control_injection(data, 2, 1), 0.15; atol = 1e-12)
end

@testset "the Q-limit estimate takes the FACTS limit at the loaded voltage" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 1e-2, 1e-1, 0.0)
    facts = _add_facts_shunt!(sys, 2)
    set_max_reactive_power!(facts, 20.0 * u"MVA")
    data = PowerFlowData(
        ACPolarPowerFlow(; device_control = PF.ContinuousControl()), sys)
    data.q_limit_start[2, 1] = 0.8
    data.inner_control.loaded_u[:, 1] .= -0.25
    @test isapprox(PF._loaded_facts_injection(data, 2, 1), -0.2; atol = 1e-12)
end

@testset "a solve with x0 keeps the start of a load" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.005, 0.38, 0.0)
    _add_simple_line!(sys, b2, b3, 0.005, 0.2, 0.0)
    _add_mp_load!(sys, b2, 0.9, 0.9)
    _add_mp_load!(sys, b3, 0.5, 0.5)
    _add_facts_shunt!(sys, 3; voltage_setpoint = 1.02, max_shunt_current = 500.0)
    pf = ACPolarPowerFlow(; device_control = PF.ContinuousControl())
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    target = PowerFlowData(pf, sys)
    load_outputs!(target, write_outputs(mktempdir(), source, sys), sys)
    @test solve_power_flow!(target; x0 = PF.calculate_x0(target, 1))
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(target.bus_magnitude, source.bus_magnitude; atol = 1e-6)
end

@testset "load_outputs! keeps the setpoint of a bus that a solve held at a Q limit" begin
    pf = ACPowerFlow(; check_reactive_power_limits = true)
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_simple_lcc!(sys, PSY.get_bus(sys, 8), PSY.get_bus(sys, 14), 0.01, 0.1, 0.1)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    ix = PF.get_bus_lookup(source)[8]
    @test source.q_limit_flipped[ix, 1]
    # As a case file: no LCC state.
    reader = _without_entry(write_outputs(mktempdir(), source, sys), "PowerFlowLCCTap")
    filter!(
        d -> !startswith(IS.get_entry_type(d), "PowerFlowLCC"),
        IS.get_datasets(only(IS.get_models(IS.get_document(reader)))),
    )
    fresh = PowerFlowData(pf, sys)
    load_outputs!(fresh, reader, sys)
    load_outputs!(source, reader, sys)
    @test source.bus_magnitude == fresh.bus_magnitude
    @test source.lcc.rectifier.thyristor_angle_setpoint ==
          fresh.lcc.rectifier.thyristor_angle_setpoint
    @test solve_power_flow!(fresh)
    @test solve_power_flow!(source)
    @test isapprox(source.bus_magnitude, fresh.bus_magnitude; atol = 1e-8)
end

@testset "load_outputs! does not take a shared slack as the REF base point, $F" for F in (
    ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    PSY.set_active_power_setpoint!(
        PSY.get_component(PSY.ThermalStandard, sys, "Bus1"), nothing)
    factors = Dict{Tuple{DataType, String}, Float64}(
        (PSY.ThermalStandard, "Bus1") => 1.0, (PSY.ThermalStandard, "Bus2") => 2.0)
    pf = F{NewtonRaphsonACPowerFlow}(; generator_slack_participation_factors = factors)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    target = PowerFlowData(pf, sys)
    load_outputs!(target, write_outputs(mktempdir(), source, sys), sys)
    @test solve_power_flow!(target)
    @test isapprox(
        target.bus_active_power_injections, source.bus_active_power_injections;
        atol = 1e-6)
    @test isapprox(target.bus_angles, source.bus_angles; atol = 1e-7)
end

@testset "load_outputs! keeps the base of a shared slack, $case" for case in (
    "supplied power", "solved data", "DC, PQ participant")
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    bus1 = PSY.get_component(PSY.ThermalStandard, sys, "Bus1")
    PSY.set_active_power_setpoint!(bus1, nothing)
    second = "Bus2"
    if case == "DC, PQ participant"
        second = "gen4"
        _add_simple_thermal_standard!(sys, PSY.get_bus(sys, 4), 0.4, 0.0; name = second)
    end
    factors = Dict{Tuple{DataType, String}, Float64}(
        (PSY.ThermalStandard, "Bus1") => 1.0, (PSY.ThermalStandard, second) => 2.0)
    pf = ACPowerFlow(; generator_slack_participation_factors = factors)
    if case == "DC, PQ participant"
        pf = DCPowerFlow(; generator_slack_participation_factors = factors)
    end
    function new_data()
        data = PowerFlowData(pf, sys)
        if case == "supplied power"
            PF.add_active_power!(data, bus1, [2.0])
        end
        return data
    end
    source = new_data()
    solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)
    target = new_data()
    if case == "solved data"
        target = source
    end
    expected = copy(source.bus_active_power_injections)
    angles = copy(source.bus_angles)
    load_outputs!(target, dir, sys)
    solve_power_flow!(target)
    @test isapprox(target.bus_active_power_injections, expected; atol = 1e-6)
    @test isapprox(target.bus_angles, angles; atol = 1e-7)
end

@testset "load_outputs! starts each area at its stored ΔP" begin
    sys = _three_area_transfer_fixture(; slack_area3 = true)
    pf = ACPolarPowerFlow(; net_interchange_control = true)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dp = copy(source.area_interchange.delta_p)
    @test !all(iszero, dp)
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    target.area_interchange.delta_p .= 7.0
    load_outputs!(target, dir, sys)
    @test isapprox(target.area_interchange.delta_p, dp; atol = 1e-8)
    load_outputs!(target, _without_entry(dir, "PowerFlowGeneratorActivePower"), sys)
    @test all(iszero, target.area_interchange.delta_p)

    # A power that a caller supplies is not a part of ΔP.
    gen9 = PSY.get_component(PSY.ThermalStandard, sys, "Bus9Gen")
    PSY.set_active_power_setpoint!(gen9, nothing)
    source = PowerFlowData(pf, sys)
    PF.add_active_power!(source, gen9, [0.1])
    @test solve_power_flow!(source)
    target = PowerFlowData(pf, sys)
    PF.add_active_power!(target, gen9, [0.1])
    load_outputs!(target, write_outputs(mktempdir(), source, sys), sys)
    @test isapprox(
        target.area_interchange.delta_p, source.area_interchange.delta_p; atol = 1e-8)

    # Also for a machine with a setpoint, and in data that holds its own solution.
    PSY.set_active_power_setpoint!(gen9, 0.1u"SU")
    source = PowerFlowData(pf, sys)
    PF.add_active_power!(source, gen9, [0.2])
    @test solve_power_flow!(source)
    dp = copy(source.area_interchange.delta_p)
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    PF.add_active_power!(target, gen9, [0.2])
    load_outputs!(target, dir, sys)
    @test isapprox(target.area_interchange.delta_p, dp; atol = 1e-8)
    load_outputs!(source, dir, sys)
    @test solve_power_flow!(source)
    @test iszero(only(PF.get_iterations(source)))
end

@testset "a load of a shunt group starts at the stored group state" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.2, 0.0)
    _add_mp_load!(sys, b2, 0.5, 0.6)
    for (name, mvar) in (("s1", 60.0), ("s2", 40.0))
        shunt = _add_switched_shunt!(
            sys, 2; voltage_setpoint = 1.0, deadband = 0.002, n_steps = 1,
            mvar_per_step = mvar, name = name,
        )
        PSY.set_control_mode!(
            shunt, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    end
    pf = ACPowerFlow(; device_control = PF.ContinuousControl())
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    @test abs(source.inner_control.ξ[1, 1] - 0.5) > 1e-2
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    load_outputs!(target, dir, sys)
    @test solve_power_flow!(target)
    @test only(PF.get_iterations(target)) <= 2
    @test isapprox(target.inner_control.u, source.inner_control.u; atol = 1e-6)

    # A loaded setting outside the limits of its device starts at the limit.
    load_outputs!(target, dir, sys)
    target.inner_control.loaded_u[1, 1] = 10.0
    @test_logs (:warn, r"outside the limits") match_mode = :any min_level = Logging.Warn begin
        @test solve_power_flow!(target)
    end

    locked = PowerFlowData(ACPowerFlow(), sys)
    @test_logs (:warn, r"does not use the settings of 2 devices") match_mode = :any min_level =
        Logging.Warn load_outputs!(locked, dir, sys)
end

@testset "load_outputs! restores the converter states of a DC network" begin
    sys = _build_vsc_pq_system(;
        ac_control_to = PSY.VSCACControlModes.AC_VOLTAGE,
        ac_voltage_setpoint_to = 1.05,
    )
    pf = ACPowerFlow(; time_steps = 2, solution_parameters = VSC_SOLUTION_PARAMETERS)
    source = PowerFlowData(pf, sys)
    solve_power_flow!(source)
    solved = PF.get_dc_network(source)
    dir = write_outputs(mktempdir(), source, sys)

    target = PowerFlowData(pf, sys)
    load_outputs!(target, dir, sys)
    loaded = PF.get_dc_network(target)
    @test loaded.p_c == solved.p_c
    @test loaded.q_c == solved.q_c
    @test loaded.node_vdc == solved.node_vdc

    # An artifact without converter states, as from a case file.
    reader = _reader_without(dir, startswith("PowerFlowConverter"))
    target = PowerFlowData(pf, sys)
    @test_logs (:warn, r"no converter states.*vsc_i1 \(from\)") match_mode = :any begin
        load_outputs!(target, reader, sys)
    end
    loaded = PF.get_dc_network(target)
    @test loaded.p_c ≈ solved.p_c atol = 1e-6
    @test loaded.node_vdc ≈ solved.node_vdc atol = 1e-6

    # Solved data holds the Q of its AC-voltage converter. The load takes it back.
    @test loaded.q_set != solved.q_c
    load_outputs!(source, reader, sys)
    @test solved.q_c == solved.q_set

    _test_failed_load_keeps_data(
        r"does not hold one dataset of each of",
        PowerFlowData(pf, sys),
        _reader_without(dir, ==("PowerFlowConverterDCVoltage")), sys)
end

@testset "load_outputs! rejects a converter dataset that is not on the system base" begin
    sys = _build_vsc_pq_system()
    pf = ACPowerFlow(; solution_parameters = VSC_SOLUTION_PARAMETERS)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)
    path = joinpath(dir, "outputs.json")
    document = IS.JSON.parsefile(path)
    for dataset in only(document["models"])["datasets"]
        if dataset["entry_type"] == "PowerFlowConverterActivePower"
            dataset["unit_system"] = "NATURAL_UNITS"
            dataset["units"] = "MW"
        end
    end
    write(path, IS.JSON.json(document))
    _test_failed_load_keeps_data(
        ArgumentError, PowerFlowData(pf, sys), dir, sys;
        holds = ["PowerFlowConverterActivePower", "NU", "SU"],
    )
end

# The DC lines of `_build_mtdc_system` meet at a hub node without a converter.
function _build_star_mtdc_system()
    sys = _build_mtdc_system()
    for line in collect(PSY.get_components(PSY.TModelHVDCLine, sys))
        PSY.remove_component!(sys, line)
    end
    dcbuses = sort!(collect(PSY.get_components(PSY.DCBus, sys)); by = PSY.get_number)
    hub = PSY.DCBus(; input_basis = u"CU",
        number = 104, name = "hub", available = true, voltage_setpoint = 1.0,
        voltage_limits = (min = 0.8, max = 1.2), base_voltage = 230.0)
    PSY.add_component!(sys, hub)
    for (k, dcbus) in enumerate(dcbuses)
        arc = PSY.Arc(; from = dcbus, to = hub)
        PSY.add_component!(sys, arc)
        PSY.add_component!(sys,
            PSY.TModelHVDCLine(;
                name = "spoke$k", available = true, arc = arc, base_current = 100.0,
                r = 0.01 * 230.0^2 / 100.0, l = 0.0, c = 0.0, input_basis = u"CU"))
    end
    return sys
end

@testset "load_outputs! sets the DC nodes without a converter" begin
    sys = _build_star_mtdc_system()
    pf = ACPowerFlow(; solution_parameters = VSC_SOLUTION_PARAMETERS)
    source = PowerFlowData(pf, sys)
    @test solve_power_flow!(source)
    dir = write_outputs(mktempdir(), source, sys)
    target = PowerFlowData(pf, sys)
    dcn = PF.get_dc_network(target)
    p_set = copy(dcn.p_set)
    dcn.p_set .*= 0.3
    @test solve_power_flow!(target)
    dcn.p_set .= p_set
    load_outputs!(target, dir, sys)
    @test isapprox(dcn.node_vdc, PF.get_dc_network(source).node_vdc; atol = 1e-10)
end

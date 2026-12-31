_outputs_model(reader) = IS.get_model(reader, "model")

_dataset_entries(reader) = Set(IS.get_entry_type.(IS.get_datasets(_outputs_model(reader))))

_dataset_name(entry::String, component_type) = "$(entry)__$(component_type)"
_dataset_name(::Type{T}, component_type) where {T <: PF.PowerFlowOutputType} =
    _dataset_name(PF.entry_name(T), component_type)

_branch_datasets(reader) = [
    d for d in IS.get_datasets(_outputs_model(reader)) if
    startswith(IS.get_entry_type(d), "PowerFlowBranch")
]

# The slice of a branch dataset that holds circuit `circuit`.
_circuit_slice(::Type{<:PSY.ThreeWindingTransformer}, values, circuit::Int) =
    values[circuit, :, :]
_circuit_slice(::Type{<:PSY.ACTransmission}, values, ::Int) = values

# Every dataset is named `<entry type>__<component type>`, or by its entry type alone without a
# component axis, and carries no qualifiers or annotations.
function _test_dataset_identity(reader)
    model = _outputs_model(reader)
    for d in IS.get_datasets(model)
        types = IS.component_column_types(model, d)
        if IS.get_entry_type(d) == "PowerFlowConverged"
            @test IS.get_name(d) == "PowerFlowConverged"
            @test isempty(types)
        else
            @test length(types) == 1
            @test IS.get_name(d) == _dataset_name(IS.get_entry_type(d), only(only(types)))
        end
        @test isempty(IS.get_qualifiers(d))
        @test isempty(IS.get_annotations(d))
    end
end

function _check_power_convention(dir)
    document = JSON.parsefile(joinpath(dir, "outputs.json"); dicttype = Dict{String, Any})
    return PowerOutputSchemas.check_power_convention(document)
end

# Each branch dataset row, found by name on its axis, equals the `branch_output_rows` row.
# A branch with no row in a circuit group must hold zero flow.
function _test_branch_datasets(reader, data)
    groups = PF.branch_output_rows(data)
    n_datasets = 0
    for U in unique(first.(keys(groups)))
        component_type = string(nameof(U))
        labels = vec(IS.get_labels(IS.read_axis_data(reader, "model", component_type)))
        @test issorted(labels)
        for T in PF.BRANCH_OUTPUT_TYPES
            if PF.has_output(T, data)
                (values, _) =
                    IS.read_dataset(reader, "model", _dataset_name(T, component_type))
                for circuit in PF._branch_circuits(U)
                    slice = _circuit_slice(U, values, circuit)
                    expected = zeros(size(slice))
                    if haskey(groups, (U, circuit))
                        group = groups[(U, circuit)]
                        for (i, name) in enumerate(PF.get_names(group))
                            expected[findfirst(==(name), labels), :] =
                                PF.output_array(T, group)[i, :]
                        end
                    end
                    @test slice == expected
                end
                n_datasets += 1
            end
        end
    end
    @test n_datasets == length(_branch_datasets(reader))
end

# Each branch entry holds one `ThreeWindingTransformer` dataset on [time, transformer, winding],
# and the model has one `winding` label axis.
function _winding_axis_layout(reader)
    model = _outputs_model(reader)
    time_name = IS.axis_name(first(IS.get_axes(model)))
    winding_axes = [a for a in IS.get_axes(model) if IS.axis_name(a) == "winding"]
    length(winding_axes) == 1 || return false
    IS.get_labels(only(winding_axes)) == ["primary", "secondary", "tertiary"] ||
        return false
    datasets = [
        d for d in _branch_datasets(reader) if
        ["ThreeWindingTransformer"] in IS.component_column_types(model, d)
    ]
    isempty(datasets) && return false
    entries = IS.get_entry_type.(datasets)
    allunique(entries) || return false
    return all(
        d -> IS.get_axis_names(d) == [time_name, "ThreeWindingTransformer", "winding"],
        datasets,
    )
end

_generator_datasets(reader) = [
    d for d in IS.get_datasets(_outputs_model(reader)) if
    startswith(IS.get_entry_type(d), "PowerFlowGenerator")
]

_axis_labels(reader, axis) = vec(IS.get_labels(IS.read_axis_data(reader, "model", axis)))

# Each generator dataset is the `generator_output_rows` group of its entry and device type, on
# the component axis `<device type>__<subset>` that lists the names of the group.
function _test_generator_datasets(reader, data, sys)
    model = _outputs_model(reader)
    time_name = IS.axis_name(first(IS.get_axes(model)))
    n_datasets = 0
    for T in PF.GENERATOR_OUTPUT_TYPES
        if PF.has_output(T, data)
            for (U, rows) in PF.generator_output_rows(T, data, sys)
                axis = "$(nameof(U))__$(PF.axis_subset(T))"
                name = _dataset_name(T, nameof(U))
                descriptor =
                    only(d for d in IS.get_datasets(model) if IS.get_name(d) == name)
                @test IS.get_axis_names(descriptor) == [time_name, axis]
                @test IS.get_quantity_kind(descriptor) == PF.quantity_kind(T)
                @test IS.get_unit_system(descriptor) == IS.SU
                @test _axis_labels(reader, axis) == PF.get_names(rows)
                (values, axis_names) = IS.read_dataset(reader, "model", name)
                @test axis_names == [axis, time_name]
                @test isequal(values, PF.get_values(rows))
                n_datasets += 1
            end
        end
    end
    @test n_datasets == length(_generator_datasets(reader))
end

function _machine_setpoints(sys)
    return Dict(
        (nameof(typeof(g)), PSY.get_name(g)) => (
            PSY.get_active_power_setpoint(g, u"SU"),
            PSY.get_reactive_power_setpoint(g, u"SU"),
        ) for g in PSY.get_components(PSY.Generator, sys)
    )
end

@testset "write_outputs, AC polar, 2 steps on c_sys14" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    @test isnothing(_check_power_convention(dir))
    for T in PF.BUS_OUTPUT_TYPES
        if PF.has_output(T, data)
            (values, axis_names) =
                IS.read_dataset(reader, "model", _dataset_name(T, "ACBus"))
            @test values == PF.output_array(T, data)
            @test axis_names == ["ACBus", "time_step"]
        end
    end
    @test _dataset_entries(reader) == Set([
        "PowerFlowVoltageMagnitude",
        "PowerFlowVoltageAngle",
        "PowerFlowLoadActivePower",
        "PowerFlowLoadReactivePower",
        "PowerFlowBranchActivePowerFromTo",
        "PowerFlowBranchActivePowerToFrom",
        "PowerFlowBranchActivePowerLoss",
        "PowerFlowBranchReactivePowerFromTo",
        "PowerFlowBranchReactivePowerToFrom",
        "PowerFlowGeneratorActivePower",
        "PowerFlowGeneratorReactivePower",
        "PowerFlowConverged",
    ])
    (converged, _) = IS.read_dataset(reader, "model", "PowerFlowConverged")
    @test converged == [true, true]
    stats = IS.read_table(reader, "model", "solver_stats")
    @test stats.iterations == PF.get_iterations(data)
    @test stats.converged == [true, true]
    @test stats.time_step == [PF.get_time_step_map(data)[t] for t in 1:2]
    settings = IS.get_settings(IS.get_model(reader, "model"))
    @test settings["base_power"] == PSY.get_base_power(sys, u"NU")
    @test settings["network_resolution"] == "nodal"
    @test settings["formulation"] == "ACPolarPowerFlow"
    @test settings["solver"] == "NewtonRaphsonACPowerFlow"
    @test settings["time_step_count"] == 2
    @test IS.get_status(IS.get_document(reader)) ==
          IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    _test_branch_datasets(reader, data)
    _test_dataset_identity(reader)

    IS.validate_components(reader, "model", sys.data)
    source_data_uuid = IS.get_source_data_uuid(IS.get_model(reader, "model"))
    bundle = joinpath(dir, IS.system_bundle_dirname(source_data_uuid))
    IS.validate_components(reader, "model", PSY.from_file(bundle).data)
    @test source_data_uuid == string(PSY.get_system_uuid(sys))

    @test_throws ArgumentError write_outputs(dir, data, sys)
end

@testset "write_outputs writes QG and PG of every available machine of AC data" begin
    sys = _c_sys14()
    _add_simple_source!(sys, PSY.get_component(PSY.ACBus, sys, "Bus 2"), 0.0, 0.1)
    setpoints = _machine_setpoints(sys)
    n_time_steps = PF.PF_MAX_LOG + 2
    data = PowerFlowData(ACPowerFlow(; time_steps = n_time_steps), sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 1.1
    solve_power_flow!(data)
    dir = mktempdir()
    (logs, _) = Test.collect_test_logs(; min_level = Logging.Warn) do
        write_outputs(dir, data, sys)
    end
    @test count(
        r -> occursin("Found sources and non-source devices", string(r.message)),
        logs,
    ) == PF.PF_MAX_LOG
    @test isnothing(_check_power_convention(dir))

    reader = IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    @test Set(IS.get_name.(_generator_datasets(reader))) == Set([
        "PowerFlowGeneratorReactivePower__ThermalStandard",
        "PowerFlowGeneratorReactivePower__Source",
        "PowerFlowGeneratorActivePower__ThermalStandard",
        "PowerFlowGeneratorActivePower__Source",
    ])
    machines = ["Bus1", "Bus2", "Bus3", "Bus6", "Bus8"]
    @test _axis_labels(reader, "ThermalStandard__reactive_power") == machines
    @test _axis_labels(reader, "ThermalStandard__active_power") == machines
    (p, _) =
        IS.read_dataset(reader, "model", "PowerFlowGeneratorActivePower__ThermalStandard")
    @test size(p) == (5, n_time_steps)
    # Bus1 is the REF unit, which supplies the extra withdrawal of step 2.
    @test p[1, 2] > p[1, 1]
    # A Source beside a regulating unit keeps its setpoints.
    (source_q, _) =
        IS.read_dataset(reader, "model", "PowerFlowGeneratorReactivePower__Source")
    @test source_q == fill(0.1, 1, n_time_steps)
    _test_generator_datasets(reader, data, sys)
    _test_dataset_identity(reader)
    IS.validate_components(reader, "model", sys.data)
    @test _machine_setpoints(sys) == setpoints
end

@testset "write_outputs throws for injections that did not come from the System" begin
    @testset "active power at a PV bus" begin
        sys = _c_sys14()
        data = PowerFlowData(ACPowerFlow(), sys)
        PF.add_active_power!(
            data,
            PSY.get_component(PSY.ThermalStandard, sys, "Bus2"),
            [0.1],
        )
        solve_power_flow!(data)
        dir = mktempdir()
        @test_throws r"bus Bus 2 \(number 2\) at time step 1.* 0\.4 .* 0\.5 .*`add_active_power!`" write_outputs(
            dir, data, sys)
        @test isempty(readdir(dir))
    end
    @testset "reactive power at a PQ bus" begin
        sys = _c_sys14()
        unit = _add_simple_thermal_standard!(
            sys, PSY.get_component(PSY.ACBus, sys, "Bus 4"), 0.1, 0.05)
        data = PowerFlowData(ACPowerFlow(), sys)
        PF.add_reactive_power!(data, unit, [0.02])
        solve_power_flow!(data)
        @test_throws r"bus Bus 4 \(number 4\) at time step 1.* 0\.05 .* 0\.07 .*`add_reactive_power!`" write_outputs(
            mktempdir(), data, sys)
    end
end

# c_sys14 with the thermal unit at `bus_name` out of service and two Sources there.
function _sources_only_bus_system(bus_name::String, thermal_name::String)
    sys = _c_sys14()
    PSY.set_available!(PSY.get_component(PSY.ThermalStandard, sys, thermal_name), false)
    bus = PSY.get_component(PSY.ACBus, sys, bus_name)
    _add_simple_source!(sys, bus, 0.2, 0.1)
    _add_simple_source!(sys, bus, 0.2, 0.1)
    return sys
end

@testset "write_outputs splits the power of a bus that holds only Sources" begin
    @testset "at a PV bus" begin
        sys = _sources_only_bus_system("Bus 2", "Bus2")
        data = _solved_two_step_data(ACPowerFlow(; time_steps = 2), sys)
        reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
        for axis in ("Source__reactive_power", "Source__active_power")
            @test _axis_labels(reader, axis) == ["source_2", "source_2_2"]
        end
        (q, _) = IS.read_dataset(reader, "model", "PowerFlowGeneratorReactivePower__Source")
        row = _row(data, sys, "Bus 2")
        @test vec(sum(q; dims = 1)) ≈ PF.get_bus_reactive_power_injections(data)[row, :] atol =
            1e-9
        (p, _) = IS.read_dataset(reader, "model", "PowerFlowGeneratorActivePower__Source")
        @test p == fill(0.2, 2, 2)
        _test_generator_datasets(reader, data, sys)
    end
    @testset "at a REF bus" begin
        sys = _sources_only_bus_system("Bus 1", "Bus1")
        data = _solved_two_step_data(ACPowerFlow(; time_steps = 2), sys)
        reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
        row = _row(data, sys, "Bus 1")
        for (axis, name, bus_values) in (
            ("Source__reactive_power", "PowerFlowGeneratorReactivePower__Source",
                PF.get_bus_reactive_power_injections(data)),
            ("Source__active_power", "PowerFlowGeneratorActivePower__Source",
                PF.get_bus_active_power_injections(data)),
        )
            @test _axis_labels(reader, axis) == ["source_1", "source_1_2"]
            (values, _) = IS.read_dataset(reader, "model", name)
            @test vec(sum(values; dims = 1)) ≈ bus_values[row, :] atol = 1e-9
        end
        _test_generator_datasets(reader, data, sys)
    end
end

@testset "write_outputs splits Q across devices without reactive power limits" begin
    sys = _c_sys14()
    bus2 = PSY.get_component(PSY.ACBus, sys, "Bus 2")
    unlimited = [
        PSY.get_component(PSY.ThermalStandard, sys, "Bus2"),
        PSY.get_component(PSY.ThermalStandard, sys, "Bus3"),
        _add_simple_thermal_standard!(sys, bus2, 0.2, 0.0),
    ]
    for device in unlimited
        PSY.set_reactive_power_limits!(device, nothing)
    end
    data = _solved_two_step_data(ACPowerFlow(; time_steps = 2), sys)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    (q, _) =
        IS.read_dataset(reader, "model", "PowerFlowGeneratorReactivePower__ThermalStandard")
    labels = _axis_labels(reader, "ThermalStandard__reactive_power")
    for (bus_name, names) in
        (("Bus 2", PSY.get_name.(unlimited[[1, 3]])), ("Bus 3", ["Bus3"]))
        rows = [findfirst(==(name), labels) for name in names]
        @test vec(sum(q[rows, :]; dims = 1)) ≈
              PF.get_bus_reactive_power_injections(data)[
            _row(data, sys, bus_name),
            :,
        ] atol =
            1e-9
    end
    _test_generator_datasets(reader, data, sys)
end

@testset "write_outputs on c_ramp_test, whose REF bus units have no reactive power limits" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_ramp_test")
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    @test _axis_labels(reader, "ThermalStandard__reactive_power") == ["Alta", "Park City"]
    (q, _) =
        IS.read_dataset(reader, "model", "PowerFlowGeneratorReactivePower__ThermalStandard")
    @test sum(q) ≈ only(PF.get_bus_reactive_power_injections(data)) atol = 1e-9
    _test_generator_datasets(reader, data, sys)
end

@testset "write_outputs writes the clamped Q of a bus that a Q-limit check switched to PQ" begin
    sys = _c_sys14()
    pf = ACPowerFlow(; check_reactive_power_limits = true)
    limited = PowerFlowData(pf, sys)
    @test solve_power_flow!(limited)
    row = _row(limited, sys, "Bus 8")
    @test PF.get_bus_type(limited)[row, 1] == PSY.ACBusTypes.PQ
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), limited, sys))
    (q, _) =
        IS.read_dataset(reader, "model", "PowerFlowGeneratorReactivePower__ThermalStandard")
    bus8 = findfirst(==("Bus8"), _axis_labels(reader, "ThermalStandard__reactive_power"))
    @test isapprox(q[bus8, 1], 0.24; atol = 1e-9)

    @testset "a unit without reactive power limits keeps its bus PV" begin
        PSY.set_reactive_power_limits!(
            PSY.get_component(PSY.ThermalStandard, sys, "Bus8"),
            nothing,
        )
        data =
            @test_logs (:warn, r"Reactive Power Bounds at Bus Bus 8 set to \(-Inf, Inf\)") match_mode =
                :any PowerFlowData(pf, sys)
        @test solve_power_flow!(data)
        @test PF.get_bus_type(data)[row, 1] == PSY.ACBusTypes.PV
        reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
        (q, _) = IS.read_dataset(
            reader, "model", "PowerFlowGeneratorReactivePower__ThermalStandard")
        labels = _axis_labels(reader, "ThermalStandard__reactive_power")
        @test q[findfirst(==("Bus8"), labels), 1] ≈
              PF.get_bus_reactive_power_injections(data)[row, 1] atol = 1e-9
    end
end

@testset "write_outputs with a time axis" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    solve_power_flow!(data)
    @test IS.get_labels(PF.time_axis(data)) == ["1", "2"]
    start = DateTime(2024, 1, 1)
    dir = write_outputs(mktempdir(), data, sys, start, Hour(1))
    reader = IS.open_outputs_reader(dir)
    (_, axis_names) =
        IS.read_dataset(reader, "model", "PowerFlowVoltageAngle__ACBus")
    @test axis_names == ["ACBus", "time"]
    @test IS.get_timestamps(IS.read_axis_data(reader, "model", "time")) ==
          [start, start + Hour(1)]

    dir_day = write_outputs(mktempdir(), data, sys, start, Day(1))
    reader_day = IS.open_outputs_reader(dir_day)
    @test IS.get_timestamps(IS.read_axis_data(reader_day, "model", "time")) ==
          [start, start + Day(1)]
    result = @test_throws MethodError write_outputs(mktempdir(), data, sys, start, Month(1))
    @test result.value.f === write_outputs
end

@testset "write_outputs settings name the solver, tolerance and iteration cap" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPolarPowerFlow{TrustRegionACPowerFlow}(;
        solution_parameters = SolutionParameters(; tol = 1e-7, maxIterations = 17),
    )
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    settings = IS.get_settings(IS.get_model(reader, "model"))
    @test settings["formulation"] == "ACPolarPowerFlow"
    @test settings["solver"] == "TrustRegionACPowerFlow"
    @test settings["tolerance"] == 1e-7
    @test settings["max_iterations"] == 17

    dc = PowerFlowData(PTDFDCPowerFlow(), sys)
    solve_power_flow!(dc)
    reader_dc = IS.open_outputs_reader(write_outputs(mktempdir(), dc, sys))
    settings_dc = IS.get_settings(IS.get_model(reader_dc, "model"))
    @test settings_dc["solver"] == "PTDFDCPowerFlow"
    @test !haskey(settings_dc, "tolerance")
    @test !haskey(settings_dc, "max_iterations")
end

@testset "write_outputs writes loss and voltage stability factors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        ACPowerFlow(;
            time_steps = 2,
            calculate_loss_factors = true,
            calculate_voltage_stability_factors = true,
        ),
        sys,
    )
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)
    @test isnothing(_check_power_convention(dir))
    reader = IS.open_outputs_reader(dir)
    (loss, _) = IS.read_dataset(reader, "model", "PowerFlowLossFactors__ACBus")
    @test loss == PF.get_loss_factors(data)
    (stability, _) =
        IS.read_dataset(reader, "model", "PowerFlowVoltageStabilityFactors__ACBus")
    @test stability == PF.get_voltage_stability_factors(data)
end

@testset "write_outputs errors for an available 3W circuit that a reduction removed" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    pf = ACPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test !haskey(
        PF.branch_output_rows(data),
        (PSY.ThreeWindingTransformer, 2),
    )
    @test_throws r"Circuit 2 of ThreeWindingTransformer \"HV-LV-MV-i_1\" is available.*network reduction" write_outputs(
        mktempdir(), data, sys)
end

@testset "write_outputs, DC with a three-winding transformer" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    data = PowerFlowData(DCPowerFlow(; time_steps = 2), sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 0.5
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    @test isnothing(_check_power_convention(dir))
    @test _dataset_entries(reader) == Set([
        "PowerFlowVoltageAngle",
        "PowerFlowBranchActivePowerFromTo",
        "PowerFlowBranchActivePowerToFrom",
        "PowerFlowBranchActivePowerLoss",
        "PowerFlowGeneratorActivePower",
        "PowerFlowConverged",
    ])
    _test_generator_datasets(reader, data, sys)
    (angles, _) = IS.read_dataset(reader, "model", "PowerFlowVoltageAngle__ACBus")
    @test angles == PF.get_bus_angles(data)
    (converged, _) = IS.read_dataset(reader, "model", "PowerFlowConverged")
    @test converged == [true, true]
    @test _winding_axis_layout(reader)
    _test_branch_datasets(reader, data)
    _test_dataset_identity(reader)
    IS.validate_components(reader, "model", sys.data)
end

@testset "write_outputs, DC, a three-winding transformer with an unavailable circuit" begin
    sys_open =
        deepcopy(PSB.build_system(PSB.PSSEParsingTestSystems, "pti_frankenstein_20_sys"))
    tx = first(PSY.get_components(PSY.ThreeWindingTransformer, sys_open))
    PSY.set_available!(PSY.get_circuits(tx)[3], false)
    data_open = PowerFlowData(DCPowerFlow(), sys_open)
    solve_power_flow!(data_open)
    @test !haskey(
        PF.branch_output_rows(data_open),
        (PSY.ThreeWindingTransformer, 3),
    )
    reader_open = IS.open_outputs_reader(write_outputs(mktempdir(), data_open, sys_open))
    @test _winding_axis_layout(reader_open)
    _test_dataset_identity(reader_open)
    _test_branch_datasets(reader_open, data_open)
end

@testset "write_outputs with a step that did not converge" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = _divergent_step_data(ACPowerFlow(; time_steps = 2), sys)
    @test PF.get_converged(data) == [true, false]
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    (converged, _) = IS.read_dataset(reader, "model", "PowerFlowConverged")
    @test converged == [true, false]
    @test IS.read_table(reader, "model", "solver_stats").converged == [true, false]
    @test IS.get_status(IS.get_document(reader)) ==
          IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
    # The generator rows of the step that did not converge are NaN.
    for name in (
        "PowerFlowGeneratorReactivePower__ThermalStandard",
        "PowerFlowGeneratorActivePower__ThermalStandard",
    )
        (values, _) = IS.read_dataset(reader, "model", name)
        @test all(isfinite, values[:, 1])
        @test all(isnan, values[:, 2])
    end
end

# On Windows `ispath` is true for a dangling link, so the bundle guard throws first.
@testset "write_outputs marks the run FAILED when the bundle write throws" begin
    if !Sys.iswindows()
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        data = PowerFlowData(ACPowerFlow(), sys)
        solve_power_flow!(data)
        dir = mktempdir()
        bundle =
            joinpath(dir, IS.system_bundle_dirname(string(PSY.get_system_uuid(sys))))
        # A dangling link passes the bundle guard (`ispath` is false) and makes `mkpath` fail.
        symlink(joinpath(dir, "missing"), bundle)
        @test_throws Base.IOError write_outputs(dir, data, sys)
        doc = IS.read_outputs_document(joinpath(dir, "outputs.json"))
        @test IS.get_status(doc) == IS.Simulation.RunStatus.FAILED
    end
end

@testset "write_outputs errors when the system bundle directory already exists" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(), sys)
    solve_power_flow!(data)
    dir = mktempdir()
    write_outputs(dir, data, sys)
    rm(joinpath(dir, "outputs.json"))
    rm(joinpath(dir, "outputs.h5"))
    @test_throws ArgumentError write_outputs(dir, data, sys)
    @test !isfile(joinpath(dir, "outputs.json"))
end

@testset "write_outputs writes the LCC state of AC data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    solve_power_flow!(data)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    labels = vec(IS.get_labels(IS.read_axis_data(reader, "model", "TwoTerminalLCCLine")))
    @test labels == PF.get_lcc_names(data)
    for T in PF.LCC_OUTPUT_TYPES
        (values, _) =
            IS.read_dataset(reader, "model", _dataset_name(T, "TwoTerminalLCCLine"))
        @test values == PF.output_array(T, data)
    end
    _test_dataset_identity(reader)
end

@testset "write_outputs writes no LCC state for DC data" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    data = PowerFlowData(DCPowerFlow(), sys)
    solve_power_flow!(data)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    @test !any(PF.has_output(T, data) for T in PF.LCC_OUTPUT_TYPES)
    model = _outputs_model(reader)
    @test !any(
        d -> ["TwoTerminalLCCLine"] in IS.component_column_types(model, d),
        IS.get_datasets(model),
    )
end

@testset "write_outputs, an AC direct-branch row follows the solved tap" begin
    sys = _make_solvable_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    results = PF.get_controlled_device_results(data)
    tap_result = only(eachrow(results[results.family .== "TransformerCircuit", :]))
    @test tap_result.final != tap_result.initial
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    labels = vec(IS.get_labels(IS.read_axis_data(reader, "model", "TwoWindingTransformer")))
    row = findfirst(==("tap_1_2"), labels)
    ix = PF.get_arc_lookup(data)[(1, 2)]
    for (T, stored) in (
        (PF.PowerFlowBranchActivePowerFromTo, PF.get_arc_active_power_flow_from_to(data)),
        (PF.PowerFlowBranchActivePowerToFrom, PF.get_arc_active_power_flow_to_from(data)),
        (PF.PowerFlowBranchReactivePowerFromTo,
            PF.get_arc_reactive_power_flow_from_to(data)),
        (PF.PowerFlowBranchReactivePowerToFrom,
            PF.get_arc_reactive_power_flow_to_from(data)),
    )
        (values, _) =
            IS.read_dataset(reader, "model", _dataset_name(T, "TwoWindingTransformer"))
        @test values[row, 1] ≈ stored[ix, 1] atol = 1e-6
    end
    (losses, _) = IS.read_dataset(
        reader, "model", "PowerFlowBranchActivePowerLoss__TwoWindingTransformer")
    @test losses[row, 1] ≈
          PF.get_arc_active_power_flow_from_to(data)[ix, 1] +
          PF.get_arc_active_power_flow_to_from(data)[ix, 1] atol = 1e-6

    # At the PSY tap the row would differ from the one written.
    tx = PSY.get_component(PSY.TwoWindingTransformer, sys, "tap_1_2")
    (V_from, V_to) = PF._get_arc_endpoint_voltages(data, (1, 2), 1)
    nrd = PF.get_network_reduction_data(data)
    at_psy_tap = PF._segment_flow_entry(tx, V_from, V_to, PNM.ybus_branch_entries(tx, nrd))
    (values, _) = IS.read_dataset(
        reader, "model", "PowerFlowBranchActivePowerFromTo__TwoWindingTransformer")
    @test abs(at_psy_tap.P_from_to - values[row, 1]) > 1e-3
end

@testset "write_outputs, AC rows of a parallel group follow the solved tap" begin
    sys = _make_solvable_tap_shunt_system()
    b1 = PSY.get_component(PSY.ACBus, sys, "bus_1")
    b2 = PSY.get_component(PSY.ACBus, sys, "bus_2")
    _add_simple_line!(sys, b1, b2, 1e-2, 1e-1, 0.0)
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.DiscreteControl()), sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    nrd = PF.get_network_reduction_data(data)
    @test haskey(PNM.get_parallel_branch_map(nrd), (1, 2))
    results = PF.get_controlled_device_results(data)
    tap_result = only(eachrow(results[results.family .== "TransformerCircuit", :]))
    @test tap_result.final != tap_result.initial
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))

    function row_value(T, U, name)
        type_name = string(nameof(U))
        labels = vec(IS.get_labels(IS.read_axis_data(reader, "model", type_name)))
        (values, _) = IS.read_dataset(reader, "model", _dataset_name(T, type_name))
        return values[findfirst(==(name), labels), 1]
    end
    ix = PF.get_arc_lookup(data)[(1, 2)]
    for (T, stored) in (
        (PF.PowerFlowBranchActivePowerFromTo, PF.get_arc_active_power_flow_from_to(data)),
        (PF.PowerFlowBranchActivePowerToFrom, PF.get_arc_active_power_flow_to_from(data)),
        (PF.PowerFlowBranchReactivePowerFromTo,
            PF.get_arc_reactive_power_flow_from_to(data)),
        (PF.PowerFlowBranchReactivePowerToFrom,
            PF.get_arc_reactive_power_flow_to_from(data)),
    )
        group_flow =
            row_value(T, PSY.TwoWindingTransformer, "tap_1_2") +
            row_value(T, PSY.Line, "line_1_2")
        @test group_flow ≈ stored[ix, 1] atol = 1e-6
    end

    # At the PSY tap the transformer row would differ from the one written.
    tx = PSY.get_component(PSY.TwoWindingTransformer, sys, "tap_1_2")
    (V_from, V_to) = PF._get_arc_endpoint_voltages(data, (1, 2), 1)
    at_psy_tap = PF._segment_flow_entry(tx, V_from, V_to, PNM.ybus_branch_entries(tx, nrd))
    written = row_value(
        PF.PowerFlowBranchActivePowerFromTo, PSY.TwoWindingTransformer, "tap_1_2")
    @test abs(at_psy_tap.P_from_to - written) > 1e-3
end

# REF 1 ── PQ 2 with a ZIP load at bus 2. At `scale = 1.6` the ellipse solves below 0.7 pu, and a
# constant power has no solution.
function _low_voltage_load_system(scale)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_line!(sys, b1, b2, 0.02, 0.25, 0.02)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_zip_load!(sys, b2;
        constant_power_active_power = 8.0 * scale,
        constant_power_reactive_power = 4.0 * scale,
        constant_current_active_power = 2.4 * scale,
        constant_current_reactive_power = 1.6 * scale,
        constant_impedance_active_power = 0.1,
        constant_impedance_reactive_power = 0.05)
    return sys
end

_read_bus_datasets(dir, types) = map(
    T -> first(
        IS.read_dataset(
            IS.open_outputs_reader(dir), "model", _dataset_name(T, "ACBus")),
    ),
    types,
)

const LOAD_TYPES = (PF.PowerFlowLoadActivePower, PF.PowerFlowLoadReactivePower)

@testset "write_outputs writes the load that each bus draws" begin
    for (m, scale, reduced) in (
        (PF.EllipticalLoadModel(), 1.6, true),
        (PF.StrictConstantPower(), 0.5, false),
    )
        sys = _low_voltage_load_system(scale)
        params = PF.SolutionParameters(;
            low_voltage_load_model = m, vm_validation_range = (min = 0.0, max = 2.0))
        pf = ACPolarPowerFlow(; solution_parameters = params, time_steps = 2)
        data = PowerFlowData(pf, sys)
        PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 0.5
        @test solve_power_flow!(data)
        P_before = copy(PF.get_bus_active_power_withdrawals(data))
        dir = write_outputs(mktempdir(), data, sys)
        @test PF.get_bus_active_power_withdrawals(data) == P_before
        @test isnothing(_check_power_convention(dir))
        P, Q = _read_bus_datasets(dir, LOAD_TYPES)
        ix = PF.get_bus_lookup(data)[2]
        nominal_P = PF.get_bus_active_power_total_withdrawals(data, ix, 1)
        nominal_Q = PF.get_bus_reactive_power_total_withdrawals(data, ix, 1)
        if reduced
            @test data.bus_magnitude[ix, 1] < 0.7
            @test P[ix, 1] < nominal_P
            @test Q[ix, 1] < nominal_Q
        else
            @test P[ix, 1] == nominal_P
            @test Q[ix, 1] == nominal_Q
        end
        for t in 1:2
            res = PF.write_results(
                pf, sys, data, t, PF.FlowReporting.ARC_FLOWS)["bus_results"]
            @test 100 .* P[:, t] ≈ res.P_load
            @test 100 .* Q[:, t] ≈ res.Q_load
        end

        loaded = PowerFlowData(pf, sys)
        load_outputs!(loaded, dir, sys)
        @test loaded.bus_magnitude ≈ data.bus_magnitude
        @test PF.get_bus_active_power_withdrawals(loaded) ==
              PF.get_bus_active_power_withdrawals(PowerFlowData(pf, sys))
    end
end

const LOAD_REDUCTION_TYPES =
    (PF.PowerFlowLoadActivePowerReduction, PF.PowerFlowLoadReactivePowerReduction)

# Solve with `scales[t]` on the constant-power load of time step `t`, and write the artifact.
function _written_reductions(m, scale; scales = [1.0, 1.0])
    sys = _low_voltage_load_system(scale)
    params = PF.SolutionParameters(;
        low_voltage_load_model = m, vm_validation_range = (min = 0.0, max = 2.0))
    pf = ACPolarPowerFlow(; solution_parameters = params, time_steps = length(scales))
    data = PowerFlowData(pf, sys)
    PF.get_bus_active_power_withdrawals(data) .*= scales'
    PF.get_bus_reactive_power_withdrawals(data) .*= scales'
    # A failed time step logs errors.
    @test_logs min_level = Logging.Error match_mode = :any solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)
    @test isnothing(_check_power_convention(dir))
    return data, dir, sys
end

# The bus magnitudes that `load_outputs!` reads from the artifact.
function _loaded_magnitudes(data, dir, sys)
    loaded = PowerFlowData(PF.get_pf(data), sys)
    load_outputs!(loaded, dir, sys)
    return loaded.bus_magnitude
end

_has_reduction_datasets(dir) = count(
    in(string.(nameof.(LOAD_REDUCTION_TYPES))),
    _dataset_entries(IS.open_outputs_reader(dir)),
)

@testset "write_outputs writes the load reduction of each bus" begin
    data, dir, sys = _written_reductions(PF.EllipticalLoadModel(), 1.6)
    @test all(data.converged)
    @test _loaded_magnitudes(data, dir, sys) ≈ data.bus_magnitude
    @test _has_reduction_datasets(dir) == 2
    ix = PF.get_bus_lookup(data)[2]
    for (drawn, reduction, total) in zip(
        _read_bus_datasets(dir, LOAD_TYPES),
        _read_bus_datasets(dir, LOAD_REDUCTION_TYPES),
        (
            PF.get_bus_active_power_total_withdrawals,
            PF.get_bus_reactive_power_total_withdrawals,
        ),
    )
        @test all(>(0), reduction[ix, :])
        @test iszero(reduction[setdiff(axes(reduction, 1), ix), :])
        for t in 1:2, i in axes(reduction, 1)
            @test drawn[i, t] + reduction[i, t] ≈ total(data, i, t)
        end
    end

    @testset "only one time step has a reduction" begin
        data, dir, _ =
            _written_reductions(PF.EllipticalLoadModel(), 1.6; scales = [1.0, 0.2])
        ix = PF.get_bus_lookup(data)[2]
        for reduction in _read_bus_datasets(dir, LOAD_REDUCTION_TYPES)
            @test reduction[ix, 1] > 0
            @test iszero(reduction[:, 2])
        end
    end

    @testset "a failed time step holds NaN" begin
        data, dir, _ =
            _written_reductions(PF.EllipticalLoadModel(), 1.6; scales = [1.0, 10.0])
        @test data.converged == [true, false]
        for reduction in _read_bus_datasets(dir, LOAD_REDUCTION_TYPES)
            @test all(isnan, reduction[:, 2])
            @test !any(isnan, reduction[:, 1])
        end
    end

    @testset "no reduction, no dataset: $(nameof(typeof(m)))" for m in (
        PF.EllipticalLoadModel(), PF.StrictConstantPower(),
    )
        data, dir, sys = _written_reductions(m, 1.0)
        @test all(data.converged)
        @test iszero(_has_reduction_datasets(dir))
        @test _loaded_magnitudes(data, dir, sys) ≈ data.bus_magnitude
    end

    dc = PowerFlowData(DCPowerFlow(), _low_voltage_load_system(1.6))
    @test !any(T -> PF.has_output(T, dc), (LOAD_TYPES..., LOAD_REDUCTION_TYPES...))
end

# The settings of a solved and written `pf` on c_sys14, after the schema check of the document.
function _written_settings(pf)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)
    @test isnothing(_check_power_convention(dir))
    reader =
        IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    return IS.get_settings(IS.get_model(reader, "model"))
end

# A field is at its key, or at keys with that prefix.
_has_setting(settings, name::Symbol) = any(
    k -> k == PF._setting_key(name) || startswith(k, PF._setting_key(name) * "_"),
    keys(settings),
)

function _test_expected_settings(settings, expected)
    for (key, value) in expected
        @testset "$key" begin
            @test get(settings, key, missing) == value
        end
    end
end

@testset "write_outputs writes every setting of an AC polar model" begin
    params = PF.SolutionParameters(;
        tol = 1e-7,
        maxIterations = 17,
        q_limit_violation = PF.IgnoreViolation(),
        band_target = PF.BandMidpoint(),
        tie_definition = PF.LinesAndLoads(),
        low_voltage_load_model = PF.EllipticalLoadModel(; v_break = 0.6),
        vm_validation_range = (min = 0.5, max = Inf),
        iwamoto = true,
        linear_solver = "KLU",
    )
    settings = _written_settings(
        ACPowerFlow(;
            solution_parameters = params,
            correct_bustypes = true,
            check_reactive_power_limits = true,
            flat_start_stage = PF.FlatStartStage.GA,
            network_reductions = PNM.NetworkReduction[PNM.DegreeTwoReduction(;
                reduce_reactive_power_injectors = false,
            )],
        ),
    )
    _test_expected_settings(
        settings,
        (
            "formulation" => "ACPolarPowerFlow",
            "solver" => "NewtonRaphsonACPowerFlow",
            "tolerance" => 1e-7,
            "max_iterations" => 17,
            "q_limit_violation" => "IgnoreViolation",
            "band_target" => "BandMidpoint",
            "tie_definition" => "LinesAndLoads",
            "low_voltage_load_model" => "EllipticalLoadModel",
            "low_voltage_load_model_v_break" => 0.6,
            "vm_validation_range_min" => 0.5,
            "vm_validation_range_max" => "Inf",
            "iwamoto" => true,
            "linear_solver" => "KLU",
            "handoff_solver" => "NoHandoff",
            "correct_bustypes" => true,
            "check_reactive_power_limits" => true,
            "flat_start_stage" => "GA",
            "network_reductions" => "DegreeTwoReduction",
            "network_reductions_DegreeTwoReduction_reduce_reactive_power_injectors" =>
                false,
            "irreducible_components" => "[]",
        ),
    )
    for name in fieldnames(PF.SolutionParameters)
        @test _has_setting(settings, name)
    end
    # A `nothing` value has no key, and the exporter is not a setting.
    @test !haskey(settings, "generator_slack_participation_factors")
    @test !haskey(settings, "exporter")
end

@testset "write_outputs writes the settings of rectangular and fast decoupled models" begin
    participation = Dict((ThermalStandard, "Bus1") => 1.0)
    settings = _written_settings(
        ACRectangularPowerFlow(; generator_slack_participation_factors = participation),
    )
    @test settings["formulation"] == "ACRectangularPowerFlow"
    @test settings["generator_slack_participation_factors"] == "1 entries"
    @test settings["marquardt_scaling"] == true

    settings = _written_settings(ACPowerFlow{PF.FastDecoupledACPowerFlow}())
    @test settings["fd_variant"] == "FDDecoupled"
    @test settings["fd_scheme"] == "FDSchemeXB"
end

@testset "write_outputs writes the settings of a DC model" begin
    settings = _written_settings(DCPowerFlow(; lossy_flows = true))
    _test_expected_settings(
        settings,
        (
            "formulation" => "DCPowerFlow",
            "solver" => "DCPowerFlow",
            "lossy_flows" => true,
            "correct_bustypes" => false,
            "network_reductions" => "",
        ),
    )
    @test !haskey(settings, "tolerance")
    for name in fieldnames(DCPowerFlow)
        if !(name in (:exporter, :generator_slack_participation_factors))
            @test _has_setting(settings, name)
        end
    end
end

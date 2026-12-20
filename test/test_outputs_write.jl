import PowerOutputSchemas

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
    document = JSON.parse(
        read(joinpath(dir, "outputs.json"), String);
        dicttype = Dict{String, Any},
    )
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

function _divergent_step_data(sys)
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    PF.get_bus_active_power_withdrawals(data)[:, 2] .*= 10.0
    PF.get_bus_reactive_power_withdrawals(data)[:, 2] .*= 10.0
    @test_logs(
        (:error, r"did not converge in"),
        match_mode = :any,
        min_level = Logging.Error,
        solve_power_flow!(data)
    )
    return data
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
    @test isdisjoint(
        _dataset_entries(reader),
        ("PowerFlowLossFactors", "PowerFlowVoltageStabilityFactors"),
    )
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
    reloaded = PSY.from_file(bundle)
    IS.validate_components(reader, "model", reloaded.data)
    PSY.set_system_uuid!(reloaded, Base.UUID(source_data_uuid))
    @test PSY.get_system_uuid(reloaded) == PSY.get_system_uuid(sys)

    @test_throws ArgumentError write_outputs(dir, data, sys)
end

@testset "write_outputs with a time axis" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; time_steps = 2), sys)
    solve_power_flow!(data)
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
    PF.get_bus_active_power_injections(data)[:, 2] .*= 0.5
    solve_power_flow!(data)
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    @test isnothing(_check_power_convention(dir))
    entries = _dataset_entries(reader)
    for name in (
        "PowerFlowVoltageMagnitude",
        "PowerFlowReactivePowerInjection",
        "PowerFlowReactivePowerWithdrawal",
        "PowerFlowReactivePowerConstantCurrentWithdrawal",
        "PowerFlowReactivePowerConstantImpedanceWithdrawal",
        "PowerFlowBranchReactivePowerFromTo",
        "PowerFlowBranchReactivePowerToFrom",
    )
        @test !(name in entries)
    end
    (angles, _) = IS.read_dataset(reader, "model", "PowerFlowVoltageAngle__ACBus")
    @test angles == PF.get_bus_angles(data)
    (converged, _) = IS.read_dataset(reader, "model", "PowerFlowConverged")
    @test converged == [true, true]
    @test _winding_axis_layout(reader)
    _test_branch_datasets(reader, data)
    _test_dataset_identity(reader)
    IS.validate_components(reader, "model", sys.data)
end

@testset "write_outputs, DC, three-winding transformers on PSS/E systems" begin
    sys = PSB.build_system(PSB.PSSEParsingTestSystems, "pti_case16_complete_sys")
    @test length(PSY.get_components(PSY.ThreeWindingTransformer, sys)) == 2
    data = PowerFlowData(DCPowerFlow(), sys)
    solve_power_flow!(data)
    reader = IS.open_outputs_reader(write_outputs(mktempdir(), data, sys))
    _test_branch_datasets(reader, data)
    IS.validate_components(reader, "model", sys.data)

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
    for T in PF.BRANCH_OUTPUT_TYPES
        if PF.has_output(T, data_open)
            (values, axis_names) = IS.read_dataset(
                reader_open, "model", _dataset_name(T, "ThreeWindingTransformer"))
            @test axis_names == ["winding", "ThreeWindingTransformer", "time_step"]
            @test all(iszero, values[3, :, :])
            for circuit in 1:2
                group =
                    PF.branch_output_rows(data_open)[(PSY.ThreeWindingTransformer, circuit)]
                labels = vec(
                    IS.get_labels(
                        IS.read_axis_data(reader_open, "model", "ThreeWindingTransformer"),
                    ),
                )
                for (i, name) in enumerate(PF.get_names(group))
                    @test values[circuit, findfirst(==(name), labels), :] ==
                          PF.output_array(T, group)[i, :]
                end
            end
        end
    end
    _test_dataset_identity(reader_open)
    _test_branch_datasets(reader_open, data_open)
end

@testset "write_outputs with a step that did not converge" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = _divergent_step_data(sys)
    @test PF.get_converged(data) == [true, false]
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    (converged, _) = IS.read_dataset(reader, "model", "PowerFlowConverged")
    @test converged == [true, false]
    @test IS.read_table(reader, "model", "solver_stats").converged == [true, false]
    @test IS.get_status(IS.get_document(reader)) ==
          IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED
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

_hvdc_row(dir) = first(
    IS.read_dataset(
        IS.open_outputs_reader(dir), "model",
        _dataset_name(PF.PowerFlowHVDCNetPower, "ACBus"),
    ),
)

# The HVDC row holds the generic two-terminal HVDC power only. Neither system has a
# TwoTerminalGenericHVDCLine, so the row is zero at every bus and step.
@testset "write_outputs, the DC HVDC row ignores a VSC changed after the build" begin
    sys = _build_vsc_system()
    @test isempty(PSY.get_components(PSY.TwoTerminalGenericHVDCLine, sys))
    data = PowerFlowData(DCPowerFlow(), sys)
    solve_power_flow!(data)
    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_test")
    PSY.set_dc_power_setpoint_from!(vsc, -0.2u"SU")
    row = _hvdc_row(write_outputs(mktempdir(), data, sys))
    @test row == zeros(size(row))
end

@testset "write_outputs, the DC HVDC row ignores LCC power that a caller writes" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    @test isempty(PSY.get_components(PSY.TwoTerminalGenericHVDCLine, sys))
    data = PowerFlowData(DCPowerFlow(), sys)
    @test !all(iszero, PF.get_bus_lcc_vsc_power(data))
    # Power flow in the loop replaces the LCC power with an optimized flow: here 80 % of it.
    PF.get_bus_lcc_vsc_power(data) .*= 0.8
    solve_power_flow!(data)
    row = _hvdc_row(write_outputs(mktempdir(), data, sys))
    @test row == zeros(size(row))

    # The solve counts the LCC power once: moved into the injection row, it gives the same
    # angles.
    moved = PowerFlowData(DCPowerFlow(), sys)
    PF.get_bus_active_power_injections(moved) .+= 0.8 .* PF.get_bus_lcc_vsc_power(moved)
    PF.get_bus_lcc_vsc_power(moved) .= 0.0
    solve_power_flow!(moved)
    @test isapprox(PF.get_bus_angles(moved), PF.get_bus_angles(data); atol = 1e-10)
end

# The recompute of a direct-branch row from the PSY component, as before the solved arc flows.
_recomputed_entries(data, time_step) =
    PF._recomputed_branch_flow_entries(data, time_step)

@testset "write_outputs, AC direct-branch rows hold the solved arc flows of a moved tap" begin
    sys = _make_solvable_tap_shunt_system()
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true), sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    results = PF.get_controlled_device_results(data)
    tap_result = only(eachrow(results[results.family .== "TransformerCircuit", :]))
    @test tap_result.final != tap_result.initial
    dir = write_outputs(mktempdir(), data, sys)

    reader = IS.open_outputs_reader(dir)
    arc_lookup = PF.get_arc_lookup(data)
    ix = arc_lookup[(1, 2)]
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
        labels =
            vec(IS.get_labels(IS.read_axis_data(reader, "model", "TwoWindingTransformer")))
        @test values[findfirst(==("tap_1_2"), labels), 1] == stored[ix, 1]
    end
    (losses, _) = IS.read_dataset(
        reader, "model", "PowerFlowBranchActivePowerLoss__TwoWindingTransformer")
    @test only(losses) ==
          PF.get_arc_active_power_flow_from_to(data)[ix, 1] +
          PF.get_arc_active_power_flow_to_from(data)[ix, 1]

    (entry, _) = only(
        filter(
            e -> PSY.get_name(e[1].segment) == "tap_1_2",
            _recomputed_entries(data, 1),
        ),
    )
    @test abs(entry.P_from_to - PF.get_arc_active_power_flow_from_to(data)[ix, 1]) > 1e-3
end

@testset "write_outputs errors for a moved tap in a parallel group" begin
    sys = _make_solvable_tap_shunt_system()
    b1 = PSY.get_component(PSY.ACBus, sys, "bus_1")
    b2 = PSY.get_component(PSY.ACBus, sys, "bus_2")
    _add_simple_line!(sys, b1, b2, 1e-2, 1e-1, 0.0)
    data = PowerFlowData(ACPolarPowerFlow(; control_discrete_devices = true), sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    @test !isempty(PNM.get_parallel_branch_map(PF.get_network_reduction_data(data)))
    @test_throws r"\"tap_1_2\" sits in a parallel or series group.*time step" write_outputs(
        mktempdir(), data, sys)
    PF.write_device_settings!(sys, data)
    @test write_outputs(mktempdir(), data, sys) isa String
end

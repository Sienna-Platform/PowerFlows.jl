import PowerOutputSchemas

# POM-style decision artifact: Julia axes (horizon, ACBus, execution); angles (and optionally
# magnitudes) in `variables`, the nine bus input rows in `aux_variables`.
const _POM_EXECUTIONS = 2
const _POM_HORIZON = 3
const _POM_INPUT_TYPES = (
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

# Value of dataset number `k` for the bus at sorted position `i`; independent of write order.
_pom_value(k, e, t, i) = k + 0.01e + 0.001t + 1e-4i

function _write_pom_artifact(
    dir,
    sys;
    inputs::Bool = false,
    magnitudes::Bool = false,
    pf_voltages::Bool = false,
    shuffle_buses::Bool = false,
    reversed::Bool = false,
    input_types = _POM_INPUT_TYPES,
    value = _pom_value,
)
    sorted = sort!([PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)])
    names = if shuffle_buses
        Random.shuffle(Random.MersenneTwister(1), sorted)
    else
        sorted
    end
    position = Dict(name => i for (i, name) in enumerate(sorted))
    (ids, _) = IS.resolve_ids_and_names(sys, PSY.ACBus, names)
    bus_axis = IS.ComponentAxis([IS.ComponentAxisColumn("ACBus")], length(names))
    exec_axis = IS.ExecutionAxis(Dates.DateTime(2024, 1, 1), Dates.Day(1), _POM_EXECUTIONS)
    horizon_axis = IS.HorizonAxis(Dates.Hour(1), _POM_HORIZON)
    # Descriptor axes are in file order, the reverse of the Julia order.
    dataset_axes = if reversed
        IS.OutputAxis[exec_axis, horizon_axis, bus_axis]
    else
        IS.OutputAxis[exec_axis, bus_axis, horizon_axis]
    end

    datasets = IS.OutputDataset[]
    entries = Pair{Int, String}[]
    function add!(k, container, entry, kind, unit_system, natural)
        name = "$(entry)__ACBus"
        descriptor = IS.dataset_descriptor(name, entry, dataset_axes;
            quantity_kind = kind, unit_system = unit_system, natural_units = natural,
            annotations = Dict("container" => container))
        push!(datasets, descriptor)
        push!(entries, k => name)
        return
    end
    add!(0, "variables", "VoltageAngle", "Angle", IS.NU, "rad")
    if magnitudes
        add!(100, "variables", "VoltageMagnitude", "Voltage", IS.CU, "")
    end
    if pf_voltages
        add!(200, "aux_variables", "PowerFlowVoltageAngle", "Angle", IS.NU, "rad")
        add!(300, "aux_variables", "PowerFlowVoltageMagnitude", "Voltage", IS.CU, "")
    end
    if inputs
        for (k, T) in enumerate(_POM_INPUT_TYPES)
            if !(T in input_types)
                continue
            end
            add!(k, "aux_variables", PF.entry_name(T), PF.quantity_kind(T),
                PF.output_unit_system(T), PF.natural_units(T))
        end
    end

    uuid = string(PSY.get_system_uuid(sys))
    bundle = IS.system_bundle_dirname(uuid)
    model = IS.OutputsModel(;
        name = "decision_model",
        model_type = "decision",
        source_data_uuid = uuid,
        supports_realized_values_post_calculation = false,
        settings = Dict{String, Any}(
            "base_power" => PSY.get_base_power(sys, u"NU"),
            "network_resolution" => "nodal",
        ),
        axes = IS.OutputAxis[exec_axis, horizon_axis, bus_axis],
        datasets = datasets,
        tables = IS.OutputTable[],
    )
    doc = IS.OutputsDocument(
        "single",
        IS.ProducerInfo("POM", "test", "julia $(VERSION)"),
        Dict(uuid => bundle),
        [model],
    )
    axis_data = Dict(
        ("decision_model", "ACBus") => IS.AxisData(
            reshape(Vector{Int64}(ids), 1, :),
            reshape(copy(names), 1, :),
        ),
    )
    writer = IS.open_outputs_writer(dir, doc; axis_data = axis_data,
        check = PowerOutputSchemas.check_power_convention)
    try
        for (k, name) in entries, e in 1:_POM_EXECUTIONS
            slice = [value(k, e, t, position[name]) for t in 1:_POM_HORIZON,
                     name in names]
            if reversed
                slice = permutedims(slice)
            end
            IS.write_execution!(writer, "decision_model", name, slice, e)
        end
        PSY.to_file(sys, joinpath(dir, bundle))
        IS.finalize!(writer; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(writer)
        rethrow()
    end
    return dir
end

function _pom_data(sys)
    return PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
end

function _pom_rows(data, sys)
    sorted = sort!([PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)])
    return (sorted, PF.bus_row_index(data, sys, sorted))
end

# Exact angle (non-REF rows) and input values of execution `e`, joined by bus name.
function _test_pom_values(data, rows, e; inputs::Bool)
    bus_type = PF.get_bus_type(data)
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] != PSY.ACBusTypes.REF
            @test PF.get_bus_angles(data)[row, t] == _pom_value(0, e, t, i)
        end
        if inputs
            for (k, T) in enumerate(_POM_INPUT_TYPES)
                @test PF.output_array(T, data)[row, t] == _pom_value(k, e, t, i)
            end
        end
    end
    return
end

function _pom_state(data)
    return [
        copy(PF.output_array(T, data)) for T in (
            _POM_INPUT_TYPES...,
            PF.PowerFlowVoltageAngle,
            PF.PowerFlowVoltageMagnitude,
        )
    ]
end

@testset "load_outputs! from a decision artifact: angles only" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    dir = _write_pom_artifact(mktempdir(), sys)
    data = _pom_data(sys)
    (sorted, rows) = _pom_rows(data, sys)
    bus_type = PF.get_bus_type(data)
    angles_before = copy(PF.get_bus_angles(data))
    magnitudes_before = copy(PF.get_bus_magnitude(data))
    withdrawals_before = copy(PF.get_bus_active_power_withdrawals(data))

    @test load_outputs!(data, dir, sys; execution = 2, injections = false) === data
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] == PSY.ACBusTypes.REF
            @test PF.get_bus_angles(data)[row, t] == angles_before[row, t]
        else
            @test PF.get_bus_angles(data)[row, t] == _pom_value(0, 2, t, i)
        end
    end
    @test PF.get_bus_magnitude(data) == magnitudes_before
    @test PF.get_bus_active_power_withdrawals(data) == withdrawals_before

    # A DC-like source (angles only) loads without error; execution 1 gives its own values.
    data1 = _pom_data(sys)
    load_outputs!(data1, dir, sys; execution = 1, injections = false)
    _test_pom_values(data1, rows, 1; inputs = false)
end

@testset "load_outputs! from a decision artifact: injections" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    angles_only = _write_pom_artifact(mktempdir(), sys)
    data = _pom_data(sys)
    before = _pom_state(data)
    @test_throws r"PowerFlowActivePowerInjection" load_outputs!(
        data, angles_only, sys; execution = 2)
    @test isequal(_pom_state(data), before)

    dir = _write_pom_artifact(mktempdir(), sys; inputs = true, shuffle_buses = true)
    (sorted, rows) = _pom_rows(data, sys)
    load_outputs!(data, dir, sys; execution = 2)
    _test_pom_values(data, rows, 2; inputs = true)
end

@testset "load_outputs! reads a bus dataset stored with the axes reversed" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    normal = _pom_data(sys)
    reversed = _pom_data(sys)
    load_outputs!(normal, _write_pom_artifact(mktempdir(), sys; inputs = true), sys;
        execution = 2)
    load_outputs!(
        reversed,
        _write_pom_artifact(mktempdir(), sys; inputs = true, reversed = true),
        sys;
        execution = 2,
    )
    (_, rows) = _pom_rows(normal, sys)
    _test_pom_values(normal, rows, 2; inputs = true)
    _test_pom_values(reversed, rows, 2; inputs = true)
    @test isequal(_pom_state(reversed), _pom_state(normal))
end

@testset "load_outputs! loads VoltageMagnitude into PQ rows only" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    dir = _write_pom_artifact(mktempdir(), sys; magnitudes = true)
    data = _pom_data(sys)
    (sorted, rows) = _pom_rows(data, sys)
    bus_type = PF.get_bus_type(data)
    before = copy(PF.get_bus_magnitude(data))
    load_outputs!(data, dir, sys; execution = 2, injections = false)
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] == PSY.ACBusTypes.PQ
            @test PF.get_bus_magnitude(data)[row, t] == _pom_value(100, 2, t, i)
        else
            @test PF.get_bus_magnitude(data)[row, t] == before[row, t]
        end
    end
end

# Active rows (scaled by 1 + 0.01e for execution e) and angles of a solved DC power flow of
# `sys`; reactive rows left out.
function _dc_style_artifact(
    sys,
    data;
    input_types = _POM_INPUT_TYPES[[1, 3, 5, 7, 9]],
    nan_angle::Bool = false,
)
    dc = PowerFlowData(DCPowerFlow(; time_steps = _POM_HORIZON), sys)
    solve_power_flow!(dc)
    (_, rows) = _pom_rows(data, sys)
    function value(k, e, t, i)
        if !iszero(k)
            return (1 + 0.01e) * PF.output_array(_POM_INPUT_TYPES[k], data)[rows[i], t]
        end
        if nan_angle
            return NaN
        end
        return PF.get_bus_angles(dc)[rows[i], t]
    end
    return _write_pom_artifact(mktempdir(), sys; inputs = true, input_types, value)
end

const _REACTIVE_PAIRS = (
    PF.PowerFlowReactivePowerWithdrawal => PF.PowerFlowActivePowerWithdrawal,
    PF.PowerFlowReactivePowerConstantCurrentWithdrawal =>
        PF.PowerFlowActivePowerConstantCurrentWithdrawal,
    PF.PowerFlowReactivePowerConstantImpedanceWithdrawal =>
        PF.PowerFlowActivePowerConstantImpedanceWithdrawal,
)

@testset "load_outputs! guesses reactive rows from a DC-style artifact" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = _pom_data(sys)
    base = copy(PF.output_array(PF.PowerFlowActivePowerWithdrawal, data))
    dir = _dc_style_artifact(sys, data)

    @test_logs (:warn, r"decision_model.*guess.*factor 0\.95,") match_mode = :any load_outputs!(
        data, dir, sys; execution = 2)
    @test PF.output_array(PF.PowerFlowActivePowerWithdrawal, data) ≈ 1.02 .* base
    factor = tan(acos(0.95))
    for (q, p) in _REACTIVE_PAIRS
        @test PF.output_array(q, data) == factor .* PF.output_array(p, data)
    end
    @test all(iszero, PF.output_array(PF.PowerFlowReactivePowerInjection, data))

    data1 = _pom_data(sys)
    @test_logs (:warn, r"decision_model.*guess.*factor 1\.0,") match_mode = :any load_outputs!(
        data1, dir, sys; reactive_power_factor = 1)
    @test PF.output_array(PF.PowerFlowActivePowerWithdrawal, data1) ≈ 1.01 .* base
    for (q, _) in _REACTIVE_PAIRS
        @test all(iszero, PF.output_array(q, data1))
    end

    before = _pom_state(data1)
    for bad in (0.0, 1.5)
        @test_throws ArgumentError load_outputs!(
            data1, dir, sys; reactive_power_factor = bad)
        @test isequal(_pom_state(data1), before)
    end

    # Some but not all reactive rows: malformed.
    partial = _dc_style_artifact(sys, data;
        input_types = _POM_INPUT_TYPES[[1, 3, 4, 5, 7, 9]])
    data2 = _pom_data(sys)
    before = _pom_state(data2)
    @test_throws r"declares some but not all reactive input rows.*PowerFlowReactivePowerInjection" load_outputs!(
        data2, partial, sys)
    @test isequal(_pom_state(data2), before)

    # A failed load logs no guess warning.
    nan_dir = _dc_style_artifact(sys, data; nan_angle = true)
    data3 = _pom_data(sys)
    before = _pom_state(data3)
    @test_logs min_level = Logging.Warn @test_throws r"NaN" load_outputs!(
        data3, nan_dir, sys)
    @test isequal(_pom_state(data3), before)

    solve_power_flow!(data)
    @test PF.get_converged(data) isa BitVector
    @test length(PF.get_converged(data)) == _POM_HORIZON
    @test all(PF.get_converged(data))
    @test all(isfinite, PF.get_bus_magnitude(data))
    @test all(isfinite, PF.get_bus_angles(data))
end

@testset "load_outputs! prefers PowerFlowVoltage* over Voltage*" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    dir = _write_pom_artifact(mktempdir(), sys; magnitudes = true, pf_voltages = true)
    data = _pom_data(sys)
    (_, rows) = _pom_rows(data, sys)
    bus_type = PF.get_bus_type(data)
    load_outputs!(data, dir, sys; execution = 2, injections = false)
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] != PSY.ACBusTypes.REF
            @test PF.get_bus_angles(data)[row, t] == _pom_value(200, 2, t, i)
        end
        if bus_type[row, t] == PSY.ACBusTypes.PQ
            @test PF.get_bus_magnitude(data)[row, t] == _pom_value(300, 2, t, i)
        end
    end
end

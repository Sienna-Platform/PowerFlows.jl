import PowerOutputSchemas

# POM-style decision artifact: Julia axes (horizon, ACBus, execution), with the POM entries
# `VoltageAngle` and `VoltageMagnitude` in `variables`.
const _POM_EXECUTIONS = 2
const _POM_HORIZON = 3

# Value of dataset number `k` for the bus at sorted position `i`; independent of write order.
_pom_value(k, e, t, i) = k + 0.01e + 0.001t + 1e-4i

function _write_pom_voltage_artifact(dir, sys)
    names = sort!([PSY.get_name(b) for b in PSY.get_components(PSY.ACBus, sys)])
    (ids, _) = IS.resolve_ids_and_names(sys, PSY.ACBus, names)
    bus_axis = IS.ComponentAxis([IS.ComponentAxisColumn("ACBus")], length(names))
    exec_axis = IS.ExecutionAxis(Dates.DateTime(2024, 1, 1), Dates.Day(1), _POM_EXECUTIONS)
    horizon_axis = IS.HorizonAxis(Dates.Hour(1), _POM_HORIZON)
    # Descriptor axes are in file order, the reverse of the Julia order.
    dataset_axes = IS.OutputAxis[exec_axis, bus_axis, horizon_axis]
    entries = (
        (0, "VoltageAngle", "Angle", IS.NU, "rad"),
        (100, "VoltageMagnitude", "Voltage", IS.CU, ""),
    )
    datasets = [
        IS.dataset_descriptor("$(entry)__ACBus", entry, dataset_axes;
            quantity_kind = kind, unit_system = unit_system, natural_units = natural,
            annotations = Dict("container" => "variables"))
        for (_, entry, kind, unit_system, natural) in entries
    ]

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
        for (k, entry, _, _, _) in entries, e in 1:_POM_EXECUTIONS
            slice = [_pom_value(k, e, t, i) for t in 1:_POM_HORIZON, i in eachindex(names)]
            IS.write_execution!(writer, "decision_model", "$(entry)__ACBus", slice, e)
        end
        PSY.to_file(sys, joinpath(dir, bundle))
        IS.finalize!(writer; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(writer)
        rethrow()
    end
    return (dir, names)
end

@testset "load_outputs! loads an artifact with the POM voltage names" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    (dir, names) = _write_pom_voltage_artifact(mktempdir(), sys)
    data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
    rows = PF.bus_row_index(data, sys, names)
    bus_type = PF.get_bus_type(data)
    angles_before = copy(PF.get_bus_angles(data))
    magnitudes_before = copy(PF.get_bus_magnitude(data))
    withdrawals_before = copy(PF.get_bus_active_power_withdrawals(data))

    @test load_outputs!(data, dir, sys; execution = 2) === data
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] == PSY.ACBusTypes.REF
            @test PF.get_bus_angles(data)[row, t] == angles_before[row, t]
        else
            @test PF.get_bus_angles(data)[row, t] == _pom_value(0, 2, t, i)
        end
        if bus_type[row, t] == PSY.ACBusTypes.PQ
            @test PF.get_bus_magnitude(data)[row, t] == _pom_value(100, 2, t, i)
        else
            @test PF.get_bus_magnitude(data)[row, t] == magnitudes_before[row, t]
        end
    end
    @test PF.get_bus_active_power_withdrawals(data) == withdrawals_before
end

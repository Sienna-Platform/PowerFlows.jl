const OUTPUTS_MODEL_NAME = "model"
const POWER_FLOW_MODEL_TYPE = "power_flow"
const WINDING_AXIS_NAME = "winding"
const WINDING_LABELS = ["primary", "secondary", "tertiary"]
const SOLVER_STATS_TABLE = "solver_stats"

const BUS_OUTPUT_TYPES = (
    PowerFlowVoltageMagnitude,
    PowerFlowVoltageAngle,
    PowerFlowActivePowerInjection,
    PowerFlowReactivePowerInjection,
    PowerFlowActivePowerWithdrawal,
    PowerFlowReactivePowerWithdrawal,
    PowerFlowActivePowerConstantCurrentWithdrawal,
    PowerFlowReactivePowerConstantCurrentWithdrawal,
    PowerFlowActivePowerConstantImpedanceWithdrawal,
    PowerFlowReactivePowerConstantImpedanceWithdrawal,
    PowerFlowHVDCNetPower,
    PowerFlowLossFactors,
    PowerFlowVoltageStabilityFactors,
)

const BRANCH_OUTPUT_TYPES = (
    PowerFlowBranchActivePowerFromTo,
    PowerFlowBranchActivePowerToFrom,
    PowerFlowBranchActivePowerLoss,
    PowerFlowBranchReactivePowerFromTo,
    PowerFlowBranchReactivePowerToFrom,
)

const LCC_OUTPUT_TYPES = (
    PowerFlowLCCRectifierTap,
    PowerFlowLCCInverterTap,
    PowerFlowLCCRectifierThyristorAngle,
    PowerFlowLCCInverterThyristorAngle,
)

_branch_circuits(::Type{<:PSY.ThreeWindingTransformer}) = 1:3
_branch_circuits(::Type{<:PSY.ACTransmission}) = 1:1

# The `winding` axis follows the transformer axis of a three-winding transformer dataset.
_winding_axes(::Type{<:PSY.ThreeWindingTransformer}) =
    IS.OutputAxis[IS.LabelAxis(WINDING_AXIS_NAME, WINDING_LABELS)]
_winding_axes(::Type{<:PSY.ACTransmission}) = IS.OutputAxis[]

# Sorted union of the row names of every circuit group of each branch type, so that the axis
# does not depend on the order of the PNM reduction maps.
function _branch_axis_names(groups)
    names = Dict{DataType, Set{String}}()
    for ((U, _), rows) in groups
        union!(get!(Set{String}, names, U), get_names(rows))
    end
    return sort!(
        [U => sort!(collect(n)) for (U, n) in names];
        by = p -> string(nameof(first(p))),
    )
end

# A branch with no row in the circuit group gets zero flow only when the circuit is
# unavailable: an open winding carries no flow. An available circuit with no row lost its arc
# to a network reduction, so its flow is not in the data.
function _check_circuit_without_row(
    sys::PSY.System,
    ::Type{U},
    name::String,
    circuit::Int,
) where {U <: PSY.ACTransmission}
    transformer = PSY.get_component(U, sys, name)
    if PSY.get_available(PSY.get_circuits(transformer)[circuit])
        error(
            "Circuit $circuit of $(nameof(U)) \"$name\" is available but has no flow in the power " *
            "flow data: a network reduction removed its arc. Write the outputs from data " *
            "without that reduction.",
        )
    end
    return
end

function _aligned_branch_array(
    ::Type{T},
    sys::PSY.System,
    groups,
    key::Tuple{DataType, Int},
    names::Vector{String},
    n_time_steps::Int,
) where {T <: PowerFlowBranchOutputType}
    aligned = zeros(length(names), n_time_steps)
    covered = falses(length(names))
    row_of = Dict(name => i for (i, name) in enumerate(names))
    if haskey(groups, key)
        rows = groups[key]
        source = output_array(T, rows)
        for (i, name) in enumerate(get_names(rows))
            aligned[row_of[name], :] .= @view source[i, :]
            covered[row_of[name]] = true
        end
    end
    for (i, name) in enumerate(names)
        if !covered[i]
            _check_circuit_without_row(sys, first(key), name, last(key))
        end
    end
    return aligned
end

# One slice per circuit along the first dimension, matching the `winding` axis, for a
# three-winding transformer.
function _branch_array(
    ::Type{T},
    sys::PSY.System,
    groups,
    ::Type{U},
    names::Vector{String},
    n_time_steps::Int,
) where {T <: PowerFlowBranchOutputType, U <: PSY.ThreeWindingTransformer}
    circuits = _branch_circuits(U)
    array = zeros(length(circuits), length(names), n_time_steps)
    for circuit in circuits
        array[circuit, :, :] .=
            _aligned_branch_array(T, sys, groups, (U, circuit), names, n_time_steps)
    end
    return array
end

_branch_array(
    ::Type{T},
    sys::PSY.System,
    groups,
    ::Type{U},
    names::Vector{String},
    n_time_steps::Int,
) where {T <: PowerFlowBranchOutputType, U <: PSY.ACTransmission} =
    _aligned_branch_array(T, sys, groups, (U, 1), names, n_time_steps)

# `PowerFlowHVDCNetPower` holds the generic two-terminal HVDC power only. DC data also holds
# the fixed LCC and VSC injections there; the target data rebuilds those from its own model.
_written_bus_array(::Type{T}, data::PowerFlowData, ::PSY.System) where {T} =
    output_array(T, data)
_written_bus_array(T::Type{PowerFlowHVDCNetPower}, data::PowerFlowData, sys::PSY.System) =
    output_array(T, data) .- _lcc_vsc_fixed_power(data, sys)
# The artifact row `PowerFlowActivePowerInjection` excludes InterconnectingConverter power. The
# data row holds it only when the model counts converters as injections.
_written_bus_array(
    T::Type{PowerFlowActivePowerInjection},
    data::PowerFlowData,
    sys::PSY.System,
) = output_array(T, data) .- get_bus_converter_active_power(data)

# The fixed LCC and VSC bus injections that DC `data` holds in `bus_hvdc_net_power`. Zero for
# AC data, which models LCC and VSC in the solve.
function _lcc_vsc_fixed_power(data::PowerFlowData, sys::PSY.System)
    fixed = zeros(size(get_bus_hvdc_net_power(data)))
    lcc_vsc_fixed_injections!(
        fixed,
        data,
        sys,
        get_bus_lookup(data),
        PNM.get_reverse_bus_search_map(get_network_reduction_data(data)),
        _removed_buses(data, sys),
    )
    return fixed
end

_solver_name(::AbstractACPowerFlow{S}) where {S} = string(nameof(S))
_solver_name(pf::AbstractDCPowerFlow) = string(nameof(typeof(pf)))

# Tolerance and iteration cap of the solve. A DC solve is direct and has neither.
function _solver_settings(pf::AbstractACPowerFlow)
    params = get_solver_kwargs(pf)
    return Dict{String, Any}(
        "solver" => _solver_name(pf),
        "tolerance" => params.tol,
        "max_iterations" => params.maxIterations,
    )
end
_solver_settings(pf::AbstractDCPowerFlow) =
    Dict{String, Any}("solver" => _solver_name(pf))

_dataset_name(::Type{T}) where {T <: PowerFlowOutputType} = entry_name(T)
_dataset_name(::Type{T}, component_type::String) where {T <: PowerFlowOutputType} =
    "$(entry_name(T))__$(component_type)"

function _output_descriptor(
    ::Type{T},
    name::String,
    axes::Vector{IS.OutputAxis},
) where {T <: PowerFlowOutputType}
    return IS.dataset_descriptor(
        name,
        entry_name(T),
        axes;
        quantity_kind = quantity_kind(T),
        unit_system = output_unit_system(T),
        natural_units = natural_units(T),
        dtype = output_dtype(T),
    )
end

function _component_axis(sys::PSY.System, ::Type{U}, labels::Vector{String}) where {U}
    (ids, _) = IS.resolve_ids_and_names(sys, U, labels)
    axis = IS.ComponentAxis(
        [IS.ComponentAxisColumn(string(nameof(U)))],
        length(labels),
    )
    axis_data = IS.AxisData(
        reshape(Vector{Int64}(ids), 1, :),
        reshape(copy(labels), 1, :),
    )
    return (axis, axis_data)
end

function _solver_stats_table(n_time_steps::Int)
    return IS.OutputTable(
        SOLVER_STATS_TABLE,
        n_time_steps,
        [
            IS.OutputColumn("time_step", "str"),
            IS.OutputColumn("converged", "bool"),
            IS.OutputColumn("iterations", "i64"),
        ],
    )
end

"""
    write_outputs(dir, data, sys)
    write_outputs(dir, data, sys, initial_timestamp, resolution)

Write the solved `data` as an outputs artifact in `dir`: `outputs.json`, `outputs.h5`, and the
bundle of `sys`. The artifact has one model `"model"` of type `"power_flow"`. It holds the bus
voltages, the bus input rows, the branch flows per concrete branch type, the loss and voltage
stability factors when `data` holds them, the LCC taps and thyristor angles of AC data with
LCCs, the per-step `PowerFlowConverged` flag, and the
`solver_stats` table. Each dataset is named `<entry type>__<component type>`, and
`PowerFlowConverged` by its entry type. The branch entries of a `ThreeWindingTransformer` are one
dataset with a `winding` axis after the transformer axis, one slice per circuit. A slice of an
unavailable circuit is zero. Power values are on the system base. `PowerFlowHVDCNetPower` holds the
generic two-terminal HVDC power only, without the LCC and VSC power. `PowerFlowActivePowerInjection`
excludes the InterconnectingConverter power. The model settings name
the formulation and the solver, and for AC data the tolerance and the iteration cap.

Without `initial_timestamp` and `resolution`, the time axis is the label axis `"time_step"`
with the time step names of `data`. PowerAnalytics cannot read that form yet. With them, the
time axis is a `TimeAxis`. `resolution` is a `Dates.FixedPeriod`; calendar periods (`Month`,
`Year`) are not supported.

The call writes values as stored: system base (SU), component base (CU), and radians. A step that
did not converge has `PowerFlowConverged` false. A non-converged AC solve sets only the bus
voltages, the angles, the active and reactive power injections, and the branch flows computed from
them to NaN. The withdrawals, the ZIP rows, and the HVDC and LCC state keep their last values. Data
that was never solved writes the System state with `PowerFlowConverged` false. `load_outputs!`
refuses unconverged steps unless `allow_unconverged = true`, and errors on NaN values. A reader of
this artifact for injections needs the nine bus input rows. DC data has no reactive power and no
voltage magnitude outputs.

The HVDC row holds the generic two-terminal HVDC power only. The write subtracts the fixed LCC
power from build time and the VSC power from `sys` at write time. The row is correct only while
`bus_hvdc_net_power` holds that same LCC and VSC power. A caller that refills it with other LCC or
VSC values, for example optimized flows, gets a wrong row.

AC `write_results` adds the fixed-admittance power into `bus_*_power_withdrawals` with `+=`. Do not
call `write_outputs` on data that AC `write_results` already used.

A branch that a network reduction (radial, Ward, and others) removed has no row on its axis,
because the solved data does not hold its flow. Throw an `ArgumentError` when `dir` already holds
an artifact or the bundle directory of `sys`. Throw an error when a reduction removed an available
circuit of a three-winding transformer and another circuit of the same transformer kept its row,
because the missing circuit then needs a value and zero would be false. Throw an error when a
controlled device in a parallel or series group has a solved setting that differs from its PSY
value. AC rows of direct branches hold the solved arc flows. Return `dir`.
"""
function write_outputs(dir::AbstractString, data::PowerFlowData, sys::PSY.System)
    return _write_outputs(dir, data, sys, time_axis(data))
end

function write_outputs(
    dir::AbstractString,
    data::PowerFlowData,
    sys::PSY.System,
    initial_timestamp::Dates.DateTime,
    resolution::Dates.FixedPeriod,
)
    return _write_outputs(dir, data, sys, time_axis(data, initial_timestamp, resolution))
end

function _write_outputs(
    dir::AbstractString,
    data::PowerFlowData,
    sys::PSY.System,
    time_ax::IS.OutputAxis,
)
    model_axes = IS.OutputAxis[time_ax]
    axis_data = Dict{Tuple{String, String}, IS.AxisData}()
    datasets = IS.OutputDataset[]
    dataset_values = Pair{String, AbstractArray}[]

    function add_dataset!(T, name, axes, array)
        push!(datasets, _output_descriptor(T, name, axes))
        push!(dataset_values, name => array)
        return
    end

    function add_component_axis!(axis, axis_datum)
        push!(model_axes, axis)
        axis_data[(OUTPUTS_MODEL_NAME, IS.axis_name(axis))] = axis_datum
        return
    end

    (bus_axis, bus_axis_data) =
        _component_axis(sys, PSY.ACBus, bus_axis_labels(data, sys))
    add_component_axis!(bus_axis, bus_axis_data)
    for T in BUS_OUTPUT_TYPES
        if has_output(T, data)
            add_dataset!(
                T,
                _dataset_name(T, string(nameof(PSY.ACBus))),
                IS.OutputAxis[time_ax, bus_axis],
                _written_bus_array(T, data, sys),
            )
        end
    end

    _check_controls_in_groups(data, sys)
    groups = branch_output_rows(data)
    n_time_steps = length(get_time_step_map(data))
    for (U, names) in _branch_axis_names(groups)
        (axis, axis_datum) = _component_axis(sys, U, names)
        add_component_axis!(axis, axis_datum)
        winding_axes = _winding_axes(U)
        for winding_axis in winding_axes
            if !any(a -> IS.axis_name(a) == IS.axis_name(winding_axis), model_axes)
                push!(model_axes, winding_axis)
            end
        end
        for T in BRANCH_OUTPUT_TYPES
            if has_output(T, data)
                add_dataset!(
                    T,
                    _dataset_name(T, string(nameof(U))),
                    IS.OutputAxis[time_ax, axis, winding_axes...],
                    _branch_array(T, sys, groups, U, names, n_time_steps),
                )
            end
        end
    end

    if has_output(first(LCC_OUTPUT_TYPES), data)
        (lcc_axis, lcc_axis_data) =
            _component_axis(sys, PSY.TwoTerminalLCCLine, collect(get_lcc_names(data)))
        add_component_axis!(lcc_axis, lcc_axis_data)
        for T in LCC_OUTPUT_TYPES
            add_dataset!(
                T,
                _dataset_name(T, string(nameof(PSY.TwoTerminalLCCLine))),
                IS.OutputAxis[time_ax, lcc_axis],
                output_array(T, data),
            )
        end
    end

    converged = get_converged(data)
    add_dataset!(
        PowerFlowConverged,
        _dataset_name(PowerFlowConverged),
        IS.OutputAxis[time_ax],
        Vector{Bool}(converged),
    )

    uuid = string(PSY.get_system_uuid(sys))
    bundle = IS.system_bundle_dirname(uuid)
    model = IS.OutputsModel(;
        name = OUTPUTS_MODEL_NAME,
        model_type = POWER_FLOW_MODEL_TYPE,
        source_data_uuid = uuid,
        supports_realized_values_post_calculation = false,
        settings = merge(
            Dict{String, Any}(
                "base_power" => PSY.get_base_power(sys, u"NU"),
                "network_resolution" => "nodal",
                "formulation" => string(nameof(typeof(get_pf(data)))),
                "time_step_count" => n_time_steps,
            ),
            _solver_settings(get_pf(data)),
        ),
        axes = model_axes,
        datasets = datasets,
        tables = [_solver_stats_table(n_time_steps)],
    )
    producer =
        IS.ProducerInfo("PowerFlows", string(pkgversion(PowerFlows)), "julia $(VERSION)")
    doc = IS.OutputsDocument("power_flow", producer, Dict(uuid => bundle), [model])

    if ispath(joinpath(dir, bundle))
        throw(ArgumentError("system bundle $(joinpath(dir, bundle)) already exists"))
    end
    writer = IS.open_outputs_writer(
        dir,
        doc;
        axis_data = axis_data,
        check = PowerOutputSchemas.check_power_convention,
    )
    try
        for (name, array) in dataset_values
            IS.write_values!(writer, OUTPUTS_MODEL_NAME, name, array)
        end
        time_step_map = get_time_step_map(data)
        IS.write_table!(
            writer,
            OUTPUTS_MODEL_NAME,
            SOLVER_STATS_TABLE,
            (
                time_step = [time_step_map[t] for t in 1:n_time_steps],
                converged = Vector{Bool}(converged),
                iterations = Vector{Int64}(get_iterations(data)),
            ),
        )
        PSY.to_file(sys, joinpath(dir, bundle))
        IS.finalize!(writer; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(writer)
        rethrow()
    end
    return dir
end

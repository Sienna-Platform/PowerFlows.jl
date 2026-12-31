const OUTPUTS_MODEL_NAME = "model"
const POWER_FLOW_MODEL_TYPE = "power_flow"
const POWER_FLOW_PRODUCER = "PowerFlows"
const WINDING_AXIS_NAME = "winding"
const CONVERTER_AXIS_NAME = "vsc_converter"
const CONTROLLED_DEVICE_AXIS_NAME = "controlled_device"
const WINDING_LABELS = ["primary", "secondary", "tertiary"]
const SOLVER_STATS_TABLE = "solver_stats"

const BUS_OUTPUT_TYPES = (
    PowerFlowVoltageMagnitude,
    PowerFlowVoltageAngle,
    PowerFlowLossFactors,
    PowerFlowVoltageStabilityFactors,
    PowerFlowLoadActivePower,
    PowerFlowLoadReactivePower,
    PowerFlowLoadActivePowerReduction,
    PowerFlowLoadReactivePowerReduction,
)

const BRANCH_OUTPUT_TYPES = (
    PowerFlowBranchActivePowerFromTo,
    PowerFlowBranchActivePowerToFrom,
    PowerFlowBranchActivePowerLoss,
    PowerFlowBranchReactivePowerFromTo,
    PowerFlowBranchReactivePowerToFrom,
)

const LCC_STATE_TYPES = (
    PowerFlowLCCRectifierTap,
    PowerFlowLCCInverterTap,
    PowerFlowLCCRectifierThyristorAngle,
    PowerFlowLCCInverterThyristorAngle,
)
const LCC_OUTPUT_TYPES = (LCC_STATE_TYPES..., PowerFlowLCCAtSchedule)

const CONVERTER_OUTPUT_TYPES = (
    PowerFlowConverterActivePower,
    PowerFlowConverterReactivePower,
    PowerFlowConverterDCVoltage,
)

const GENERATOR_OUTPUT_TYPES = (
    PowerFlowGeneratorReactivePower,
    PowerFlowGeneratorActivePower,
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

# The position in `names` of each row of the circuit group `key` (empty without the group), after
# `_check_circuit_without_row` for each name without a row.
function _circuit_rows(
    sys::PSY.System,
    groups,
    key::Tuple{DataType, Int},
    names::Vector{String},
)
    rows = Int[]
    if haskey(groups, key)
        row_of = Dict(name => i for (i, name) in enumerate(names))
        rows = Int[row_of[name] for name in get_names(groups[key])]
    end
    covered = falses(length(names))
    covered[rows] .= true
    for (i, name) in enumerate(names)
        if !covered[i]
            _check_circuit_without_row(sys, first(key), name, last(key))
        end
    end
    return rows
end

function _fill_circuit!(
    dest::AbstractMatrix{Float64},
    ::Type{T},
    groups,
    key::Tuple{DataType, Int},
    rows::Vector{Int},
) where {T <: PowerFlowBranchOutputType}
    if haskey(groups, key)
        source = output_array(T, groups[key])
        for t in axes(dest, 2), (i, row) in enumerate(rows)
            dest[row, t] = source[i, t]
        end
    end
    return dest
end

# One slice per circuit along the first dimension, matching the `winding` axis, for a
# three-winding transformer. `circuit_rows` holds the `_circuit_rows` of each circuit.
function _branch_array(
    ::Type{T},
    groups,
    ::Type{U},
    circuit_rows::Vector{Vector{Int}},
    n_names::Int,
    n_time_steps::Int,
) where {T <: PowerFlowBranchOutputType, U <: PSY.ThreeWindingTransformer}
    circuits = _branch_circuits(U)
    array = zeros(length(circuits), n_names, n_time_steps)
    for circuit in circuits
        _fill_circuit!(
            view(array, circuit, :, :), T, groups, (U, circuit), circuit_rows[circuit])
    end
    return array
end

_branch_array(
    ::Type{T},
    groups,
    ::Type{U},
    circuit_rows::Vector{Vector{Int}},
    n_names::Int,
    n_time_steps::Int,
) where {T <: PowerFlowBranchOutputType, U <: PSY.ACTransmission} = _fill_circuit!(
    zeros(n_names, n_time_steps), T, groups, (U, 1), only(circuit_rows))

_solver_name(::AbstractACPowerFlow{S}) where {S} = string(nameof(S))
_solver_name(pf::AbstractDCPowerFlow) = string(nameof(typeof(pf)))

# Readers use these keys for the two fields.
const _SETTING_KEYS = (tol = "tolerance", maxIterations = "max_iterations")

_setting_key(name::Symbol) = string(get(_SETTING_KEYS, name, name))

# The settings of an outputs document are flat: the schema does not permit an object, an array,
# or null. A struct gives its type name at `key` and each field at `<key>_<field>`.
function _add_setting!(settings::Dict{String, Any}, key::String, value)
    settings[key] = string(nameof(typeof(value)))
    for name in fieldnames(typeof(value))
        _add_setting!(settings, "$(key)_$(name)", getfield(value, name))
    end
    return settings
end

_add_setting!(settings::Dict{String, Any}, ::String, ::Nothing) = settings

function _add_setting!(
    settings::Dict{String, Any},
    key::String,
    value::Union{Integer, AbstractString},
)
    settings[key] = value
    return settings
end

# JSON has no Inf and no NaN.
function _add_setting!(settings::Dict{String, Any}, key::String, value::AbstractFloat)
    if isfinite(value)
        settings[key] = value
    else
        settings[key] = string(value)
    end
    return settings
end

function _add_setting!(settings::Dict{String, Any}, key::String, value::Union{Symbol, Enum})
    settings[key] = string(value)
    return settings
end

function _add_setting!(settings::Dict{String, Any}, key::String, value::Type)
    settings[key] = string(nameof(value))
    return settings
end

# Large data: only the number of entries.
function _add_setting!(
    settings::Dict{String, Any},
    key::String,
    value::Union{AbstractArray, AbstractDict},
)
    settings[key] = "$(length(value)) entries"
    return settings
end

function _add_setting!(
    settings::Dict{String, Any},
    key::String,
    value::Vector{PNM.NetworkReduction},
)
    settings[key] = join((nameof(typeof(r)) for r in value), ",")
    for reduction in value, name in fieldnames(typeof(reduction))
        _add_setting!(
            settings,
            "$(key)_$(nameof(typeof(reduction)))_$(name)",
            getfield(reduction, name),
        )
    end
    return settings
end

function _add_setting!(
    settings::Dict{String, Any},
    key::String,
    value::NamedTuple,
)
    for (name, entry) in pairs(value)
        _add_setting!(settings, "$(key)_$(name)", entry)
    end
    return settings
end

function _add_setting!(
    settings::Dict{String, Any},
    key::String,
    value::IS.ComponentSelector,
)
    settings[key] = IS.get_name(value)
    return settings
end

# Each parameter keeps its own name, without a prefix.
function _add_setting!(
    settings::Dict{String, Any},
    ::String,
    params::SolutionParameters,
)
    for name in fieldnames(SolutionParameters)
        _add_setting!(settings, _setting_key(name), getfield(params, name))
    end
    return settings
end

# The fast decoupled variant and scheme are type parameters of the solver, not fields.
_add_solver_variant!(settings::Dict{String, Any}, ::PowerFlowEvaluationModel) = settings

function _add_solver_variant!(
    settings::Dict{String, Any},
    pf::AbstractACPowerFlow{S},
) where {S <: FastDecoupledACPowerFlow}
    _add_setting!(settings, "fd_variant", _fd_variant_from_solver(S, pf))
    _add_setting!(settings, "fd_scheme", _fd_scheme_from_solver(S))
    return settings
end

function _model_settings(pf::PowerFlowEvaluationModel)
    settings = Dict{String, Any}(
        "formulation" => string(nameof(typeof(pf))),
        "solver" => _solver_name(pf),
    )
    for name in fieldnames(typeof(pf))
        # The exporter does not change the result.
        if name !== :exporter
            _add_setting!(settings, _setting_key(name), getfield(pf, name))
        end
    end
    return _add_solver_variant!(settings, pf)
end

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

function _component_axis(
    sys::PSY.System,
    ::Type{U},
    labels::Vector{String},
    subset::String = "",
) where {U}
    (ids, _) = IS.resolve_ids_and_names(sys, U, labels)
    axis = IS.ComponentAxis(
        [IS.ComponentAxisColumn(string(nameof(U)))],
        length(labels),
        subset,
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
bundle of `sys`. The artifact has one model `"model"` of type `"power_flow"` with the bus
voltages, the load that each bus of AC data draws ([`PowerFlowLoadActivePower`](@ref),
[`PowerFlowLoadReactivePower`](@ref)), the part that the low-voltage load model removes from that
load ([`PowerFlowLoadActivePowerReduction`](@ref), [`PowerFlowLoadReactivePowerReduction`](@ref),
only when a converged time step has a reduction), the branch flows, the loss and voltage stability factors
when `data` holds them, the
LCC state of AC data, the converter states of a DC network, the machine rows of [`generator_output_rows`](@ref), the per-step
`PowerFlowConverged` flag, and the `solver_stats` table. Values are written as stored: system
base (SU), component base (CU), and radians. A time step whose AC solve failed writes the NaN
that the solve left in the voltages, the injections and the flows, and the last LCC state. Data
that was never solved writes the System state with `PowerFlowConverged` false. The call does
not write to `sys`. Return `dir`.

The model settings hold `base_power`, `network_resolution`, `formulation`, `solver`,
`time_step_count`, each field of the evaluation model of `data` except `exporter`, and, for AC
data, each field of its [`SolutionParameters`](@ref) (`tol` as `tolerance`, `maxIterations` as
`max_iterations`), plus `fd_variant` and `fd_scheme` for fast decoupled. A struct gives its type
name at the field name and each of its fields at `<field>_<subfield>`. A `nothing` value has no
key. `Inf` and `NaN` are strings. A vector or dictionary gives only its number of entries, as
`"<n> entries"`; `network_reductions` gives the reduction names. The settings come from the
model: keyword arguments of a solve call (for example `tol`, or `linear_solver` of a DC solve)
are not stored in `data`, so the settings do not show them.

Without `initial_timestamp` and `resolution`, the time axis is the label axis `"time_step"` with
the time step names of `data`; PowerAnalytics cannot read that form yet. With them, the time
axis is a `TimeAxis`, and `resolution` is a `Dates.FixedPeriod`: calendar periods (`Month`,
`Year`) are not supported.

See [Power Flow Overview for Developers](@ref) for the datasets and
[Setpoints and the Outputs Artifact](@ref) for the machine rows.

Throw an `ArgumentError` when `dir` already holds an artifact or the bundle directory of `sys`,
and when the injections of `data` differ from those of the data build from `sys` at a row where
the machine rows hold setpoints. Throw an error when a network reduction removed an available
circuit of a three-winding transformer and another circuit of it kept its row.
Throw an error when a converged time step holds a voltage magnitude that is not positive.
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
    foreach(t -> _check_solved_voltages(data, t), axes(get_bus_magnitude(data), 2))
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
                output_array(T, data),
            )
        end
    end

    branch_groups = branch_output_rows(data)
    n_time_steps = length(get_time_step_map(data))
    for (U, names) in _branch_axis_names(branch_groups)
        circuit_rows = Vector{Int}[
            _circuit_rows(sys, branch_groups, (U, circuit), names) for
            circuit in _branch_circuits(U)
        ]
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
                    _branch_array(
                        T, branch_groups, U, circuit_rows, length(names), n_time_steps),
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

    if has_output(first(CONVERTER_OUTPUT_TYPES), data)
        converter_axis =
            IS.LabelAxis(CONVERTER_AXIS_NAME, get_dc_network(data).converter_name)
        push!(model_axes, converter_axis)
        for T in CONVERTER_OUTPUT_TYPES
            add_dataset!(
                T,
                _dataset_name(T),
                IS.OutputAxis[time_ax, converter_axis],
                output_array(T, data),
            )
        end
    end

    if has_output(PowerFlowControlSetting, data)
        setting_axis = IS.LabelAxis(CONTROLLED_DEVICE_AXIS_NAME, _setting_labels(data))
        push!(model_axes, setting_axis)
        add_dataset!(
            PowerFlowControlSetting,
            _dataset_name(PowerFlowControlSetting),
            IS.OutputAxis[time_ax, setting_axis],
            output_array(PowerFlowControlSetting, data),
        )
    end

    start = initial_bus_types(data)
    for T in GENERATOR_OUTPUT_TYPES
        if has_output(T, data)
            generator_groups = generator_output_rows(T, data, sys, start)
            for U in sort!(collect(keys(generator_groups)); by = nameof)
                rows = generator_groups[U]
                (axis, axis_datum) =
                    _component_axis(sys, U, get_names(rows), axis_subset(T))
                add_component_axis!(axis, axis_datum)
                add_dataset!(
                    T,
                    _dataset_name(T, string(nameof(U))),
                    IS.OutputAxis[time_ax, axis],
                    get_values(rows),
                )
            end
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
                "time_step_count" => n_time_steps,
            ),
            _model_settings(get_pf(data)),
        ),
        axes = model_axes,
        datasets = datasets,
        tables = [_solver_stats_table(n_time_steps)],
    )
    producer =
        IS.ProducerInfo(
            POWER_FLOW_PRODUCER,
            string(pkgversion(PowerFlows)),
            "julia $(VERSION)",
        )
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

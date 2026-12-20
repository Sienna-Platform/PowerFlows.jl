# In order of precedence: the PowerFlows entry, then the POM entry.
const VOLTAGE_ANGLE_ENTRIES = ("PowerFlowVoltageAngle", "VoltageAngle")
const VOLTAGE_MAGNITUDE_ENTRIES = ("PowerFlowVoltageMagnitude", "VoltageMagnitude")
const LOADED_VOLTAGE_TOLERANCE = 1e-9

# Datasets are found by entry type and component axis, never by name or qualifier: the writers
# of an artifact (PowerFlows, POM) each name their datasets by their own rule.
_is_component_dataset(
    model::IS.OutputsModel,
    dataset::IS.OutputDataset,
    entry::String,
    ::Type{U},
) where {U} =
    IS.get_entry_type(dataset) == entry &&
    IS.component_column_types(model, dataset) == [[string(nameof(U))]]

_entry_datasets(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    filter(
        d -> _is_component_dataset(model, d, entry, U) && isempty(IS.get_qualifiers(d)),
        IS.get_datasets(model),
    )

# True when the model has a dataset of `entry` on `U`, whatever its qualifiers.
_declares_entry(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    any(d -> _is_component_dataset(model, d, entry, U), IS.get_datasets(model))

_has_entry_dataset(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    !isempty(_entry_datasets(model, entry, U))

function _entry_dataset_name(model::IS.OutputsModel, entry::String, ::Type{U}) where {U}
    found = _entry_datasets(model, entry, U)
    if isempty(found)
        error(
            "Model $(IS.get_name(model)) has no $entry dataset on $(nameof(U)) without " *
            "qualifiers. The power flow data needs it.",
        )
    elseif length(found) > 1
        error(
            "Model $(IS.get_name(model)) has $(length(found)) $entry datasets on " *
            "$(nameof(U)) without qualifiers: $(IS.get_name.(found)). Expected one.",
        )
    end
    return IS.get_name(only(found))
end

_seeds_angle(bus_type::PSY.ACBusTypes.Value) = bus_type != PSY.ACBusTypes.REF
_seeds_magnitude(bus_type::PSY.ACBusTypes.Value) = bus_type == PSY.ACBusTypes.PQ

function _outputs_model_name(reader::IS.OutputsReader, model::String)
    if !isempty(model)
        IS.get_model(reader, model)
        return model
    end
    models = IS.list_models(reader)
    if length(models) != 1
        error(
            "The artifact at $(IS.get_directory(reader)) has the models $models. " *
            "Give the model to load with the `model` keyword.",
        )
    end
    return only(models)
end

# The values are stored on the system base of the model, and the load does not convert them.
function _check_base_power(reader::IS.OutputsReader, model_name::String, sys::PSY.System)
    settings = IS.get_settings(IS.get_model(reader, model_name))
    if !haskey(settings, "base_power")
        error(
            "Model $model_name of the artifact at $(IS.get_directory(reader)) has no " *
            "base_power setting. The load cannot check the system base of its values.",
        )
    end
    artifact_base = Float64(settings["base_power"])
    system_base = PSY.get_base_power(sys, u"NU")
    if !isapprox(artifact_base, system_base; rtol = 1e-12)
        error(
            "Model $model_name has base_power $artifact_base, but the system has " *
            "base_power $system_base. The load does not convert values between bases.",
        )
    end
    return
end

const BusAxisCache =
    Dict{String, Tuple{Vector{String}, Vector{Int}, Vector{Bool}, Vector{Bool}}}

# Values of `entry` on its one `U` axis as a `n_labels × n_time_steps` matrix, and the name of
# that axis. `axis_labels(axis_name)` gives the labels of the axis; `noun` names a label in errors.
function _read_component_matrix(
    axis_labels::Function,
    reader::IS.OutputsReader,
    model_name::String,
    entry::String,
    ::Type{U},
    noun::String,
    data::PowerFlowData,
    execution::Int,
) where {U}
    axis_of(name) = IS.get_axis(reader, model_name, name)
    model = IS.get_model(reader, model_name)
    dataset_name = _entry_dataset_name(model, entry, U)
    selection = Colon()
    if any(name -> IS.is_append_axis(axis_of(name)),
        IS.get_axis_names(IS.get_dataset(model, dataset_name)))
        selection = execution
    elseif execution != 1
        error(
            "Dataset $entry of model $model_name has no execution axis, " *
            "but execution = $execution.",
        )
    end
    (values, axis_names) = IS.read_dataset(
        Float64, reader, model_name, dataset_name;
        execution = selection,
    )
    component_dims = findall(name -> IS.takes_axis_data(axis_of(name)), axis_names)
    if ndims(values) != 2 || length(component_dims) != 1
        error(
            "Dataset $entry of model $model_name has the axes $axis_names after the " *
            "execution selection. Expected one $noun axis and one time axis.",
        )
    end
    component_dim = only(component_dims)
    matrix = values::Matrix{Float64}
    if component_dim == 2
        matrix = permutedims(matrix)
    end
    n_steps = length(get_time_step_map(data))
    if size(matrix, 2) != n_steps
        error(
            "Dataset $entry of model $model_name has $(size(matrix, 2)) time steps, " *
            "but the power flow data has $n_steps time steps.",
        )
    end
    axis_name = axis_names[component_dim]
    n_labels = length(axis_labels(axis_name))
    if n_labels != size(matrix, 1)
        error(
            "Dataset $entry of model $model_name has $(size(matrix, 1)) $noun entries, " *
            "but its axis $axis_name has $n_labels labels.",
        )
    end
    return (matrix, axis_name)
end

# Values as a `n_labels × n_time_steps` matrix, with the label, the `PowerFlowData` row, and
# whether the bus is the representative of that row, for each matrix row. `bus_axes` holds the
# resolved bus axes of one `load_outputs!` call, by axis name.
function _read_bus_dataset(
    bus_axes::BusAxisCache,
    reader::IS.OutputsReader,
    model_name::String,
    entry::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    (matrix, axis_name) = _read_component_matrix(
        reader, model_name, entry, PSY.ACBus, "bus", data, execution,
    ) do name
        (axis_labels, _, _) = get!(bus_axes, name) do
            labels_of_axis = vec(IS.get_labels(IS.read_axis_data(reader, model_name, name)))
            (axis_rows, axis_is_representative, axis_has_row) =
                _bus_rows(data, sys, labels_of_axis)
            return (labels_of_axis, axis_rows, axis_is_representative, axis_has_row)
        end
        return axis_labels
    end
    (labels, rows, is_representative, has_row) = bus_axes[axis_name]
    return (matrix, labels, rows, is_representative, has_row)
end

function _check_loaded_value(value::Float64, entry, model_name, data, t::Int, label)
    if isnan(value)
        error(
            "Dataset $entry of model $model_name holds NaN at time step " *
            "\"$(get_time_step_map(data)[t])\" for bus \"$label\".",
        )
    end
    return
end

# The LCC state of `T` as a `n_lcc × n_time_steps` matrix in the row order of `data`. The labels
# of the dataset must be the LCC names of `data`, in any order.
function _read_lcc_state(
    ::Type{T},
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
) where {T <: PowerFlowLCCOutputType}
    entry = entry_name(T)
    labels = String[]
    (matrix, _) = _read_component_matrix(
        reader, model_name, entry, PSY.TwoTerminalLCCLine, "LCC", data, execution,
    ) do name
        append!(labels, vec(IS.get_labels(IS.read_axis_data(reader, model_name, name))))
        return labels
    end
    n_steps = size(matrix, 2)
    names = get_lcc_names(data)
    absent = setdiff(names, labels)
    extra = setdiff(labels, names)
    if !isempty(absent) || !isempty(extra) || length(labels) != length(names)
        error(
            "Dataset $entry of model $model_name has LCC labels that differ from the LCCs " *
            "of the power flow data. Missing: $(collect(absent)). Extra: $(collect(extra)).",
        )
    end
    row_of = Dict(name => i for (i, name) in enumerate(names))
    buffer = zeros(length(names), n_steps)
    for t in 1:n_steps, (i, label) in enumerate(labels)
        value = matrix[i, t]
        if isnan(value)
            error(
                "Dataset $entry of model $model_name holds NaN at time step " *
                "\"$(get_time_step_map(data)[t])\" for LCC \"$label\".",
            )
        end
        buffer[row_of[label], t] = value
    end
    return buffer
end

# The LCC state buffers paired with their `data` arrays. Empty when `data` has no LCC state or
# the model holds none of it. A model that holds only some of the four datasets throws.
function _read_lcc_states(
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
)
    if !has_output(first(LCC_OUTPUT_TYPES), data)
        return Pair{Matrix{Float64}, Matrix{Float64}}[]
    end
    missing_types = filter(
        T -> !_has_entry_dataset(model, entry_name(T), PSY.TwoTerminalLCCLine),
        LCC_OUTPUT_TYPES,
    )
    if length(missing_types) == length(LCC_OUTPUT_TYPES)
        return Pair{Matrix{Float64}, Matrix{Float64}}[]
    elseif !isempty(missing_types)
        error(
            "Model $model_name declares some but not all LCC state rows. " *
            "It has no $(join(entry_name.(missing_types), ", ")) dataset on TwoTerminalLCCLine.",
        )
    end
    return [
        output_array(T, data) => _read_lcc_state(T, reader, model_name, data, execution)
        for T in LCC_OUTPUT_TYPES
    ]
end

# Seeded values and, per entry, the index of the label that seeded it (0: not seeded). Only the
# representative bus of a row seeds it: a merged radial leaf does not share its voltage.
function _read_bus_voltage(
    bus_axes::BusAxisCache,
    seeds::Function,
    entry::String,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    (values, labels, rows, is_representative, has_row) =
        _read_bus_dataset(bus_axes, reader, model_name, entry, data, sys, execution)
    bus_type = get_bus_type(data)
    buffer = zeros(size(bus_type))
    first_label = zeros(Int, size(bus_type))
    for t in axes(values, 2), (i, row) in enumerate(rows)
        if !has_row[i] || !is_representative[i] || !seeds(bus_type[row, t])
            continue
        end
        value = values[i, t]
        _check_loaded_value(value, entry, model_name, data, t, labels[i])
        j = first_label[row, t]
        if iszero(j)
            first_label[row, t] = i
            buffer[row, t] = value
        elseif abs(value - values[j, t]) > LOADED_VOLTAGE_TOLERANCE
            error(
                "Dataset $entry of model $model_name: buses \"$(labels[j])\" and " *
                "\"$(labels[i])\" map to one power flow row but differ at time step " *
                "\"$(get_time_step_map(data)[t])\" ($(values[j, t]) and $value).",
            )
        end
    end
    for t in axes(first_label, 2), row in axes(first_label, 1)
        if seeds(bus_type[row, t]) && iszero(first_label[row, t])
            error(
                "Dataset $entry of model $model_name has no value for bus " *
                "\"$(bus_axis_labels(data, sys)[row])\" at time step " *
                "\"$(get_time_step_map(data)[t])\". Every row that the dataset seeds " *
                "needs one.",
            )
        end
    end
    return (buffer, first_label)
end

function _push_bus_voltage!(
    voltages,
    bus_axes::BusAxisCache,
    dest::Matrix{Float64},
    seeds::Function,
    entries,
    model::IS.OutputsModel,
    reader,
    model_name,
    data,
    sys,
    execution,
)
    i = findfirst(entry -> _declares_entry(model, entry, PSY.ACBus), entries)
    if isnothing(i)
        return
    end
    (buffer, first_label) =
        _read_bus_voltage(
            bus_axes,
            seeds,
            entries[i],
            reader,
            model_name,
            data,
            sys,
            execution,
        )
    push!(voltages, (dest, buffer, first_label))
    return
end

# A power flow model that PowerFlows wrote must hold the `solver_stats` table; a missing one means
# a damaged artifact. A power flow model from another producer (a parsed case) makes no
# convergence claim, so a missing table is fine, but a table it holds is checked. A model of
# another type (a POM artifact) makes no convergence claim either.
function _check_converged(reader::IS.OutputsReader, model_name::String)
    model_type = IS.get_model_type(IS.get_model(reader, model_name))
    if model_type != POWER_FLOW_MODEL_TYPE
        return
    end
    if !(SOLVER_STATS_TABLE in IS.list_tables(reader, model_name))
        if IS.get_package(IS.get_producer(IS.get_document(reader))) == POWER_FLOW_PRODUCER
            error(
                "Model $model_name of the artifact at $(IS.get_directory(reader)) has the type " *
                "\"$POWER_FLOW_MODEL_TYPE\" but holds no `$SOLVER_STATS_TABLE` table.",
            )
        end
        return
    end
    stats = IS.read_table(reader, model_name, SOLVER_STATS_TABLE)
    failed = stats.time_step[.!stats.converged]
    if !isempty(failed)
        error(
            "Model $model_name of the artifact at $(IS.get_directory(reader)) did not " *
            "converge at the time steps $(collect(failed)). Use " *
            "`allow_unconverged = true` to load it.",
        )
    end
    return
end

"""
    load_outputs!(data, source, sys; model = "", execution = 1, allow_unconverged = false)

Load the start voltages and the LCC state of `data` from an outputs artifact. `source` is the
artifact directory or an `IS.OutputsReader`. `model` names the model to load. With the default
`""`, the artifact must hold exactly one model. The component axes of the model must agree with
`sys` (`IS.validate_components`).

The call finds each dataset by its entry type and its component axis, not by its name. It reads
only a dataset with no qualifiers whose one component axis holds the component type (`ACBus` for
voltages, `TwoTerminalLCCLine` for LCC state). A voltage entry that the model holds only with
qualifiers is an error, not a missing dataset.

The time steps of the model must agree with the time steps of `data`. For a decision model,
`execution` selects the execution, and its horizon steps become the time steps. The call does
not keep the timestamps.

The call never changes the injection or withdrawal arrays of `data`. Before the voltage datasets
load, each time step column of `data` that holds a NaN voltage resets to the start of the data
build ([`reset_nan_voltages!`](@ref)): angle 0, and the magnitude the build gave each bus, which
is the voltage setpoint at a PV or REF bus.

The voltage angles (`PowerFlowVoltageAngle`, else `VoltageAngle`) go into the non-REF rows. The
voltage magnitudes (`PowerFlowVoltageMagnitude`, else `VoltageMagnitude`) go into the PQ rows.
Only the label of the representative bus of a reduced row sets its voltage. Voltage datasets may
hold buses that the power flow network does not include (a network reduction removed them, or they
are isolated or unavailable). Such a label has no row and is skipped. When the model has no
voltage dataset, the voltages of `data` do not change, except for the NaN reset above.

An AC `data` with LCCs also takes the LCC taps and thyristor angles (`PowerFlowLCCRectifierTap`,
..., `PowerFlowLCCInverterThyristorAngle`). They are the start state of the solve. The labels of
these datasets must be the LCC names of `data`. The call leaves the LCC state of `data` unchanged
when the model holds none of the four datasets, or `data` is DC or has no LCC. A model with only
some of the four throws an error.

The call does not load or restore bus types. A PV bus that a solve with
`check_reactive_power_limits` changed to PQ stays PQ.

The call reads the `solver_stats` table first. It throws an error when any step did not converge.
A model of type `\"power_flow\"` that PowerFlows wrote must hold the table, else the call throws an
error. A `\"power_flow\"` model from another producer, such as a parsed case file, carries no
convergence claim and needs no table, but a table it holds is checked. A model of another type (a
POM artifact) makes no convergence claim and is not checked. `allow_unconverged = true`
disables this check. A failed step has
`PowerFlowConverged` false and can hold NaN.

When the call loads voltages or LCC state, it sets `get_converged(data)` to false and
`get_iterations(data)` to 0 for all steps. The loaded state has not been solved.

Throw an error for a NaN value, a voltage dataset with no value for a row it seeds, a `base_power`
that differs from `sys`, a mismatch in the time steps, or `execution != 1` for a model without an
execution axis. An error leaves `data` unchanged. Return `data`.
"""
function load_outputs!(
    data::PowerFlowData,
    source::AbstractString,
    sys::PSY.System;
    model::String = "",
    execution::Int = 1,
    allow_unconverged::Bool = false,
)
    return load_outputs!(
        data,
        IS.open_outputs_reader(
            source;
            check = PowerOutputSchemas.check_power_convention,
        ),
        sys;
        model = model,
        execution = execution,
        allow_unconverged = allow_unconverged,
    )
end

function load_outputs!(
    data::PowerFlowData,
    reader::IS.OutputsReader,
    sys::PSY.System;
    model::String = "",
    execution::Int = 1,
    allow_unconverged::Bool = false,
)
    model_name = _outputs_model_name(reader, model)
    IS.validate_components(reader, model_name, sys.data)
    _check_base_power(reader, model_name, sys)
    if !allow_unconverged
        _check_converged(reader, model_name)
    end
    outputs_model = IS.get_model(reader, model_name)
    # Read and check everything before the first change to `data`, so that an error leaves
    # `data` as it was.
    bus_axes = BusAxisCache()
    voltages = Tuple{Matrix{Float64}, Matrix{Float64}, Matrix{Int}}[]
    _push_bus_voltage!(voltages, bus_axes, get_bus_angles(data), _seeds_angle,
        VOLTAGE_ANGLE_ENTRIES, outputs_model, reader, model_name, data, sys, execution)
    if has_output(PowerFlowVoltageMagnitude, data)
        _push_bus_voltage!(voltages, bus_axes, get_bus_magnitude(data), _seeds_magnitude,
            VOLTAGE_MAGNITUDE_ENTRIES, outputs_model, reader, model_name, data, sys,
            execution)
    end
    lcc_states = _read_lcc_states(outputs_model, reader, model_name, data, execution)

    reset_nan_voltages!(data)
    for (dest, buffer, first_label) in voltages
        for i in eachindex(dest, buffer, first_label)
            if !iszero(first_label[i])
                dest[i] = buffer[i]
            end
        end
    end
    for (dest, buffer) in lcc_states
        copyto!(dest, buffer)
    end
    if !isempty(voltages) || !isempty(lcc_states)
        fill!(get_converged(data), false)
        fill!(get_iterations(data), 0)
    end
    return data
end

# In order of precedence: the PowerFlows entry, then the POM entry.
const VOLTAGE_ANGLE_ENTRIES = ("PowerFlowVoltageAngle", "VoltageAngle")
const VOLTAGE_MAGNITUDE_ENTRIES = ("PowerFlowVoltageMagnitude", "VoltageMagnitude")
const LOADED_VOLTAGE_TOLERANCE = 1e-9
# A solved case file gives the reactive power of a generator at a limit within 0.1 Mvar.
const STORED_POWER_TOLERANCE = 1e-3

# Datasets are found by entry type and component axis, never by name or qualifier: the writers
# of an artifact (PowerFlows, POM) each name their datasets by their own rule. A component type
# is named as in the axis: `string(nameof(U))`.
_is_component_dataset(
    model::IS.OutputsModel,
    dataset::IS.OutputDataset,
    entry::String,
    type_name::String,
) =
    IS.get_entry_type(dataset) == entry &&
    IS.component_column_types(model, dataset) == [[type_name]]

_entry_datasets(model::IS.OutputsModel, entry::String, type_name::String) =
    filter(
        d ->
            _is_component_dataset(model, d, entry, type_name) &&
                isempty(IS.get_qualifiers(d)),
        IS.get_datasets(model),
    )

# True when the model has a dataset of `entry` on `U`, whatever its qualifiers.
_declares_entry(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    any(
        d -> _is_component_dataset(model, d, entry, string(nameof(U))),
        IS.get_datasets(model),
    )

function _entry_dataset_name(model::IS.OutputsModel, entry::String, type_name::String)
    found = _entry_datasets(model, entry, type_name)
    if isempty(found)
        error(
            "Model $(IS.get_name(model)) has no $entry dataset on $type_name without " *
            "qualifiers. The power flow data needs it.",
        )
    elseif length(found) > 1
        error(
            "Model $(IS.get_name(model)) has $(length(found)) $entry datasets on " *
            "$type_name without qualifiers: $(IS.get_name.(found)). Expected one.",
        )
    end
    return IS.get_name(only(found))
end

# The row that the loaded angle of each row is relative to, per time step: the first REF row of
# its island in row order, which the AC solve takes as the reference of the island. 0 for a row
# whose island has no REF row.
function _island_reference_rows(data::PowerFlowData)
    bus_type = get_bus_type(data)
    bus_lookup = get_bus_lookup(data)
    reference = zeros(Int, size(bus_type))
    for buses in values(_island_buses(_island_matrix(data)))
        rows = sort!([bus_lookup[bus] for bus in buses])
        for t in axes(bus_type, 2)
            ref_row = 0
            for row in rows
                if bus_type[row, t] == PSY.ACBusTypes.REF
                    ref_row = row
                    break
                end
            end
            reference[rows, t] .= ref_row
        end
    end
    return reference
end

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

const BusAxisCache = Dict{String, Tuple{Vector{String}, Vector{Int}, Vector{Bool}}}

_axis_labels(reader::IS.OutputsReader, model_name::String, axis_name::String) =
    vec(IS.get_labels(IS.read_axis_data(reader, model_name, axis_name)))

# Values of `entry` on its one `U` axis as a `n_labels × n_time_steps` matrix, and the name of
# that axis. `noun` names a label in errors.
function _read_component_matrix(
    ::Type{E},
    reader::IS.OutputsReader,
    model_name::String,
    entry::String,
    ::Type{U},
    noun::String,
    data::PowerFlowData,
    execution::Int,
) where {E, U}
    axis_of(name) = IS.get_axis(reader, model_name, name)
    model = IS.get_model(reader, model_name)
    dataset_name = _entry_dataset_name(model, entry, string(nameof(U)))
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
        E, reader, model_name, dataset_name;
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
    matrix = values::Matrix{E}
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
    n_labels = length(_axis_labels(reader, model_name, axis_name))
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
        Float64, reader, model_name, entry, PSY.ACBus, "bus", data, execution,
    )
    (labels, rows, is_representative) = get!(bus_axes, axis_name) do
        labels_of_axis = _axis_labels(reader, model_name, axis_name)
        return (labels_of_axis, _bus_rows(data, sys, labels_of_axis)...)
    end
    return (matrix, labels, rows, is_representative)
end

function _check_loaded_value(
    value::Union{Float64, Bool},
    entry,
    model_name,
    data,
    t,
    noun,
    label,
)
    if isnan(value)
        error(
            "Dataset $entry of model $model_name holds NaN at time step " *
            "\"$(get_time_step_map(data)[t])\" for $noun \"$label\".",
        )
    end
    return
end

# The LCC state of `T` as a `n_lcc × n_time_steps` matrix in the row order of `data`. The labels
# of the dataset must be the LCC names of `data`, in any order. `E` is its element type.
function _read_lcc_state(
    ::Type{E},
    ::Type{T},
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
) where {E, T <: PowerFlowLCCOutputType}
    entry = entry_name(T)
    (matrix, axis_name) = _read_component_matrix(
        E, reader, model_name, entry, PSY.TwoTerminalLCCLine, "LCC", data, execution,
    )
    labels = _axis_labels(reader, model_name, axis_name)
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
    buffer = zeros(E, length(names), n_steps)
    for t in 1:n_steps, (i, label) in enumerate(labels)
        _check_loaded_value(matrix[i, t], entry, model_name, data, t, "LCC", label)
        buffer[row_of[label], t] = matrix[i, t]
    end
    return buffer
end

# The LCC state arrays of `data`, each with its values and every entry to write. Empty when
# `data` has no LCC state or the model holds none of it. A model that holds only some of the LCC
# datasets throws.
function _read_lcc_states(
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
)
    states = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    if !has_output(first(LCC_OUTPUT_TYPES), data)
        return states
    end
    missing_types = filter(
        T -> isempty(_entry_datasets(model, entry_name(T), "TwoTerminalLCCLine")),
        LCC_OUTPUT_TYPES,
    )
    if length(missing_types) == length(LCC_OUTPUT_TYPES)
        names = get_lcc_names(data)
        if !isempty(names)
            @warn "Model $model_name holds no LCC state. LCCs $(join(names, ", ")) start \
                from their tap settings."
        end
        return states
    elseif !isempty(missing_types)
        error(
            "Model $model_name declares some but not all LCC state rows. " *
            "It has no $(join(entry_name.(missing_types), ", ")) dataset on TwoTerminalLCCLine.",
        )
    end
    for T in LCC_STATE_TYPES
        buffer = _read_lcc_state(Float64, T, reader, model_name, data, execution)
        push!(states, (output_array(T, data), buffer, trues(size(buffer))))
    end
    return states
end

function _warn_unused_settings(
    reader::IS.OutputsReader,
    model_name::String,
    reason::String,
)
    labels = IS.get_axis(reader, model_name, CONTROLLED_DEVICE_AXIS_NAME).labels
    @warn "load_outputs! does not use the settings of $(length(labels)) devices in model " *
          "$model_name, because $reason: $(join(labels, ", "))" maxlog = PF_MAX_LOG
    return
end

# The converter states of the DC network of `data`, each array with its values and the entries to
# write. Empty when `data` has no DC network or the model holds none of the converter datasets.
function _read_converter_states(
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
)
    states = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    if !has_output(first(CONVERTER_OUTPUT_TYPES), data)
        return states
    end
    dcn = get_dc_network(data)
    found = map(CONVERTER_OUTPUT_TYPES) do T
        return filter(IS.get_datasets(model)) do d
            return IS.get_entry_type(d) == entry_name(T) && isempty(IS.get_qualifiers(d))
        end
    end
    if all(isempty, found)
        @warn "Model $model_name has no converter states. Each converter starts at its " *
              "setpoints: $(join(dcn.converter_name, ", "))."
        return states
    elseif any(f -> length(f) != 1, found) || execution != 1
        error(
            "Model $model_name does not hold one dataset of each of " *
            "$(join(entry_name.(CONVERTER_OUTPUT_TYPES), ", ")) for execution $execution.",
        )
    end
    labels = IS.get_axis(reader, model_name, CONVERTER_AXIS_NAME).labels
    names = dcn.converter_name
    if !issetequal(labels, names) || length(labels) != length(names)
        error(
            "Model $model_name has converter labels that differ from the converters of the " *
            "power flow data. Missing: $(setdiff(names, labels)). " *
            "Extra: $(setdiff(labels, names)).",
        )
    end
    rows = Int[findfirst(==(name), labels) for name in names]
    n_steps = length(get_time_step_map(data))
    foreach(CONVERTER_OUTPUT_TYPES, found) do T, datasets
        return _check_unit_system(T, only(datasets), model_name)
    end
    p, q, v = map(found) do datasets
        (values, axis_names) = IS.read_dataset(
            Float64, reader, model_name, IS.get_name(only(datasets)))
        if size(values) != (length(names), n_steps) ||
           first(axis_names) != CONVERTER_AXIS_NAME
            error(
                "A converter dataset of model $model_name has the axes $axis_names and the " *
                "size $(size(values)). Expected $(length(names)) converters and $n_steps " *
                "time steps.",
            )
        end
        for t in 1:n_steps, (i, label) in enumerate(labels)
            _check_loaded_value(
                values[i, t], "converter state", model_name, data, t, "converter", label,
            )
        end
        return values[rows, :]
    end
    push!(states, (dcn.p_c, p, trues(size(p))))
    push!(states, (dcn.q_c, q, trues(size(q))))
    node_vdc = similar(dcn.node_vdc)
    node_vdc[dcn.converter_dc_node_ix, :] .= v
    # The DC current balance gives the nodes without a converter.
    conv = unique(dcn.converter_dc_node_ix)
    free = setdiff(axes(dcn.G_dc, 1), conv)
    node_vdc[free, :] .=
        -(dcn.G_dc[free, free] \ (dcn.G_dc[free, conv] * node_vdc[conv, :]))
    push!(states, (dcn.node_vdc, node_vdc, trues(size(node_vdc))))
    return states
end

# The start settings of the controlled devices of `data`, with every entry to write. Empty when
# `data` has no controlled device. NaN gives the start at the data setting: for a device that the
# model does not list, and for each device when the model has no settings or no voltages of their
# solution. So the settings of an earlier load do not stay.
function _read_control_settings(
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    execution::Int,
    has_magnitudes::Bool,
)
    settings = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    entry = entry_name(PowerFlowControlSetting)
    found = filter(d -> IS.get_entry_type(d) == entry, IS.get_datasets(model))
    if !has_output(PowerFlowControlSetting, data)
        if !isempty(found)
            _warn_unused_settings(reader, model_name,
                "the power flow data controls no device")
        end
        return settings
    end
    buffer = fill(NaN, size(output_array(PowerFlowControlSetting, data)))
    push!(settings, (data.inner_control.loaded_u, buffer, trues(size(buffer))))
    if isempty(found)
        return settings
    elseif !has_magnitudes
        _warn_unused_settings(reader, model_name,
            "it has no voltage magnitudes of their solution")
        return settings
    elseif length(found) > 1
        error("Model $model_name has $(length(found)) $entry datasets. Expected one.")
    end
    (values, axis_names) =
        IS.read_dataset(Float64, reader, model_name, IS.get_name(only(found)))
    n_steps = length(get_time_step_map(data))
    axis = IS.get_axis(reader, model_name, CONTROLLED_DEVICE_AXIS_NAME)
    if execution != 1 || size(values) != (length(axis.labels), n_steps) ||
       first(axis_names) != CONTROLLED_DEVICE_AXIS_NAME
        error(
            "Dataset $entry of model $model_name has the axes $axis_names and the size " *
            "$(size(values)) for execution $execution. Expected execution 1 with " *
            "$(length(axis.labels)) devices and $n_steps time steps.",
        )
    end
    row_of = Dict(label => i for (i, label) in enumerate(axis.labels))
    for (k, label) in enumerate(_setting_labels(data))
        if haskey(row_of, label)
            buffer[k, :] .= view(values, row_of[label], :)
        end
    end
    return settings
end

const GENERATOR_ENTRIES = map(entry_name, GENERATOR_OUTPUT_TYPES)

# The machines that the datasets of one generator entry list, by device type, each in the order
# of its dataset's component axis. `declared` is false when the model holds no dataset of the
# entry.
struct ListedMachines
    declared::Bool
    by_type::Vector{Pair{DataType, Vector{PSY.StaticInjection}}}
end

# The device type names of the datasets of `entry`, whatever their qualifiers.
function _generator_type_names(model::IS.OutputsModel, model_name::String, entry::String)
    type_names = Set{String}()
    for dataset in IS.get_datasets(model)
        if IS.get_entry_type(dataset) != entry
            continue
        end
        types = IS.component_column_types(model, dataset)
        if length(types) != 1 || length(only(types)) != 1
            throw(
                ArgumentError(
                    "Dataset $(IS.get_name(dataset)) of model $model_name has the component " *
                    "columns $types. Expected one component axis of one device type.",
                ),
            )
        end
        push!(type_names, only(only(types)))
    end
    return sort!(collect(type_names))
end

function _injection_types_by_name(sys::PSY.System)
    types = Dict{String, DataType}()
    for T in PSY.get_existing_device_types(sys)
        if T <: PSY.StaticInjection
            get!(types, string(nameof(T)), T)
        end
    end
    return types
end

function _check_unit_system(
    ::Type{T},
    dataset::IS.OutputDataset,
    model_name::String,
) where {T <: PowerFlowOutputType}
    found = IS.get_unit_system(dataset)
    if found != output_unit_system(T)
        throw(
            ArgumentError(
                "Dataset $(IS.get_name(dataset)) of model $model_name holds $(entry_name(T)) " *
                "in $found. Expected $(output_unit_system(T)).",
            ),
        )
    end
    return
end

function _component_axis_labels(
    reader::IS.OutputsReader,
    model_name::String,
    dataset::IS.OutputDataset,
)
    axis_name = only(
        name for name in IS.get_axis_names(dataset) if
        IS.takes_axis_data(IS.get_axis(reader, model_name, name))
    )
    return _axis_labels(reader, model_name, axis_name)
end

# Rule 1 of `load_outputs!`: the device that a listed row names must be a device of the System,
# and available.
function _listed_device(
    ::Type{T},
    types_by_name::Dict{String, DataType},
    type_name::String,
    label::String,
    sys::PSY.System,
    model_name::String,
) where {T <: PowerFlowGeneratorOutputType}
    if haskey(types_by_name, type_name)
        device = PSY.get_component(types_by_name[type_name], sys, label)
        if !isnothing(device)
            if !PSY.get_available(device)
                throw(
                    ArgumentError(
                        "$(entry_name(T)) of model $model_name lists " *
                        "$(_device_at_bus(device)), which the System marks unavailable. " *
                        "Expected an available device: the power flow takes no power from " *
                        "an unavailable one.",
                    ),
                )
            end
            return device
        end
    end
    throw(
        ArgumentError(
            "$(entry_name(T)) of model $model_name lists $type_name $label, which the System " *
            "does not hold. Expected a device of the System.",
        ),
    )
end

function _listed_machines(
    ::Type{T},
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    sys::PSY.System,
    types_by_name::Dict{String, DataType},
) where {T <: PowerFlowGeneratorOutputType}
    entry = entry_name(T)
    type_names = _generator_type_names(model, model_name, entry)
    by_type = Pair{DataType, Vector{PSY.StaticInjection}}[]
    for type_name in type_names
        dataset = IS.get_dataset(model, _entry_dataset_name(model, entry, type_name))
        _check_unit_system(T, dataset, model_name)
        devices = PSY.StaticInjection[
            _listed_device(T, types_by_name, type_name, label, sys, model_name) for
            label in _component_axis_labels(reader, model_name, dataset)
        ]
        if !isempty(devices)
            push!(by_type, typeof(first(devices)) => devices)
        end
    end
    return ListedMachines(!isempty(type_names), by_type)
end

# The machines of both generator entries, with rule 1 applied to every listed row.
function _read_listed_machines(
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    sys::PSY.System,
)
    types_by_name = Dict{String, DataType}()
    if any(d -> IS.get_entry_type(d) in GENERATOR_ENTRIES, IS.get_datasets(model))
        types_by_name = _injection_types_by_name(sys)
    end
    return (
        reactive = _listed_machines(PowerFlowGeneratorReactivePower, model, reader,
            model_name, sys, types_by_name),
        active = _listed_machines(PowerFlowGeneratorActivePower, model, reader,
            model_name, sys, types_by_name),
    )
end

_injects(::Type{PowerFlowGeneratorActivePower}, pf, device::PSY.StaticInjection) =
    _injects_active_power(pf, device)
_injects(::Type{PowerFlowGeneratorReactivePower}, pf, device::PSY.StaticInjection) =
    _injects_reactive_power(pf, device)

_start(::Type{PowerFlowGeneratorActivePower}, device::PSY.StaticInjection) =
    _active_start(device)
_start(::Type{PowerFlowGeneratorReactivePower}, device::PSY.StaticInjection) =
    _reactive_start(device)

_power_is_state(::Type{PowerFlowGeneratorActivePower}, bus_type::PSY.ACBusTypes.Value) =
    _active_power_is_state(bus_type)
_power_is_state(::Type{PowerFlowGeneratorReactivePower}, bus_type::PSY.ACBusTypes.Value) =
    _reactive_power_is_state(bus_type)

# Whether the generator rows of the writer split the solved power of output `T` of a row. Unlike
# the loader (`_power_is_state`), the writer also splits the solved P of a row that the solve
# `adjusted`: the slack row of an enforced area, or a row with a slack participation factor.
_writer_power_is_state(
    ::Type{PowerFlowGeneratorActivePower},
    bus_type::PSY.ACBusTypes.Value,
    adjusted::Bool,
) = _active_power_is_state(bus_type) || adjusted
_writer_power_is_state(
    ::Type{PowerFlowGeneratorReactivePower},
    bus_type::PSY.ACBusTypes.Value,
    ::Bool,
) = _reactive_power_is_state(bus_type)

_has_setpoint(::Type{PowerFlowGeneratorActivePower}, device::PSY.StaticInjection) =
    _has_active_setpoint(device)
_has_setpoint(::Type{PowerFlowGeneratorReactivePower}, device::PSY.StaticInjection) =
    _has_reactive_setpoint(device)

_setpoint_field(::Type{PowerFlowGeneratorActivePower}) = "active_power_setpoint"
_setpoint_field(::Type{PowerFlowGeneratorReactivePower}) = "reactive_power_setpoint"

function _device_row(data::PowerFlowData, device::PSY.StaticInjection)
    nrd = get_network_reduction_data(data)
    return _get_bus_ix(
        get_bus_lookup(data),
        PNM.get_reverse_bus_search_map(nrd),
        PSY.get_number(PSY.get_bus(device)),
    )
end

# Rules 2 to 4 of `load_outputs!`, in order: the load takes the listed value of `device` only
# when its bus is in the power flow network, the power flow takes that power from its type, the
# power is a state of the solve at the start type of its row, and `device` has no setpoint for
# it. The System value of a machine with a setpoint takes precedence over the artifact.
function _applies_listed_value(
    ::Type{T},
    data::PowerFlowData,
    device::PSY.StaticInjection,
    start::Vector{PSY.ACBusTypes.Value},
    removed_buses::Set{Int},
) where {T <: PowerFlowGeneratorOutputType}
    if PSY.get_number(PSY.get_bus(device)) in removed_buses ||
       !_injects(T, get_pf(data), device)
        return false
    end
    return _power_is_state(T, start[_device_row(data, device)]) && !_has_setpoint(T, device)
end

# The listed values that the load takes: the row and the value per time step of each device, keyed
# by `(typeof(device), get_name(device))`, per unit on the system base.
const LoadedPowers =
    OrderedDict{Tuple{DataType, String}, @NamedTuple{row::Int, values::Vector{Float64}}}

# Rule 5 of `load_outputs!`: the listed values that the load takes, and the entries of the rows
# that they change. A NaN in a value that the load takes throws; a
# NaN in a row that it skips does not.
function _read_generator_powers(
    ::Type{T},
    listed::ListedMachines,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    start::Vector{PSY.ACBusTypes.Value},
    removed_buses::Set{Int},
    execution::Int,
) where {T <: PowerFlowGeneratorOutputType}
    entry = entry_name(T)
    time_steps = get_time_step_map(data)
    n_steps = length(time_steps)
    loaded = LoadedPowers()
    changed = falses(length(start), n_steps)
    for (U, devices) in listed.by_type
        (matrix, _) =
            _read_component_matrix(
                Float64, reader, model_name, entry, U, "device", data, execution)
        for (i, device) in enumerate(devices)
            if !_applies_listed_value(T, data, device, start, removed_buses)
                continue
            end
            row = _device_row(data, device)
            for t in 1:n_steps
                value = matrix[i, t]
                if isnan(value)
                    throw(
                        ArgumentError(
                            "$entry of model $model_name holds NaN at time step " *
                            "\"$(time_steps[t])\" for $(_device_at_bus(device)), which " *
                            "has no `$(_setpoint_field(T))`. Expected a solved value: the " *
                            "load takes it as the start value of the device.",
                        ),
                    )
                end
            end
            loaded[(U, PSY.get_name(device))] = (row = row, values = matrix[i, :])
            changed[row, :] .= true
        end
    end
    return (loaded, changed)
end

# The devices with a null setpoint at a state row that the model does not list, when the model
# lists the entry at all: their start value would be 0.0, which is no solved value. A model
# without the entry makes no claim about them, so they keep that build start.
function _check_listed_null_setpoints(
    ::Type{T},
    listed::ListedMachines,
    null_setpoints::Vector{PSY.StaticInjection},
    data::PowerFlowData,
    start::Vector{PSY.ACBusTypes.Value},
    model_name::String,
) where {T <: PowerFlowGeneratorOutputType}
    if !listed.declared || isempty(null_setpoints)
        return
    end
    entry = entry_name(T)
    field = _setpoint_field(T)
    missing_rows = sort(
        null_setpoints;
        by = d -> (
            PSY.get_number(PSY.get_bus(d)),
            string(nameof(typeof(d))),
            PSY.get_name(d),
        ),
    )
    n = length(missing_rows)
    if n == 1
        device = only(missing_rows)
        throw(
            ArgumentError(
                "$(_device_at_bus(device)), which the power flow types as " *
                "$(start[_device_row(data, device)]) at the start of the solve, has no " *
                "`$field`, and model $model_name lists no $entry for it. Its power is a " *
                "start value of the solve there: expected a row for it in the $entry " *
                "dataset on $(nameof(typeof(device))), or a `$field`.",
            ),
        )
    end
    listing = join(
        (
            "$(_device_at_bus(d)) ($(start[_device_row(data, d)]))" for
            d in first(missing_rows, MAX_LISTED_SHOWN)
        ),
        "; ",
    )
    head = "$n devices have no `$field`, and model $model_name lists no $entry for them"
    throw(
        ArgumentError(
            "$(_count_and_first(n, head, head, listing; separator = "; ")). The power of " *
            "each is a start value of the solve at the start type of its bus (in " *
            "parentheses): expected a row for each in the $entry dataset of its device " *
            "type, or a `$field`.",
        ),
    )
end

# The injections of every row at each time step: `built`, the sum of the setpoints, plus the
# `loaded` values. The load takes a value only for a device with a null setpoint, which adds 0.0
# to `built`, so no device counts twice.
function _add_loaded_powers(built::Vector{Float64}, loaded::LoadedPowers, n_steps::Int)
    injections = repeat(built, 1, n_steps)
    for (row, powers) in values(loaded)
        @views injections[row, :] .+= powers
    end
    return injections
end

# The P and Q injections of every row at each time step, summed as the data build sums them, with
# the listed values in place of the start values of their devices. Applies the null setpoint rule
# of the build with the start types, and throws for a device with a null setpoint at a state row
# that a listed entry does not list. `active_writes` holds the P entries that the load writes.
function _rebuilt_injections(
    data::PowerFlowData,
    sys::PSY.System,
    model_name::String,
    start::Vector{PSY.ACBusTypes.Value},
    removed_buses::Set{Int},
    listed::NamedTuple{(:reactive, :active), Tuple{ListedMachines, ListedMachines}},
    active::LoadedPowers,
    reactive::LoadedPowers,
    active_writes::BitMatrix,
)
    bus_lookup = get_bus_lookup(data)
    reverse_bus_search_map =
        PNM.get_reverse_bus_search_map(get_network_reduction_data(data))
    built_active = zeros(length(start))
    built_reactive = zeros(length(start))
    null_active_setpoints = PSY.StaticInjection[]
    null_reactive_setpoints = PSY.StaticInjection[]
    _get_injections!(
        get_pf(data),
        built_active,
        built_reactive,
        null_active_setpoints,
        null_reactive_setpoints,
        bus_lookup,
        reverse_bus_search_map,
        removed_buses,
        sys,
    )
    # A power that a caller supplied stays in `data` where the load does not write its row.
    filter!(null_active_setpoints) do d
        key = (typeof(d), PSY.get_name(d))
        is_supplied =
            haskey(data.supplied_active_inputs, key) &&
            !any(view(active_writes, _device_row(data, d), :))
        return !haskey(active, key) && !is_supplied
    end
    filter!(d -> !haskey(reactive, (typeof(d), PSY.get_name(d))), null_reactive_setpoints)
    _check_null_setpoints(
        null_active_setpoints,
        null_reactive_setpoints,
        start,
        bus_lookup,
        reverse_bus_search_map,
    )
    _check_listed_null_setpoints(PowerFlowGeneratorReactivePower, listed.reactive,
        null_reactive_setpoints, data, start, model_name)
    _check_listed_null_setpoints(PowerFlowGeneratorActivePower, listed.active,
        null_active_setpoints, data, start, model_name)
    n_steps = length(get_time_step_map(data))
    return (
        _add_loaded_powers(built_active, active, n_steps),
        _add_loaded_powers(built_reactive, reactive, n_steps),
    )
end

_device_key(device::PSY.StaticInjection) = (typeof(device), PSY.get_name(device))

# The `T` power of each row, `[row, ts]`, that the artifact holds: the sum of the data build, with
# each machine at its stored value. NaN for a row without a machine, or with a machine that has no
# stored value.
function _stored_bus_power(
    ::Type{T},
    listed::ListedMachines,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
) where {T <: PowerFlowGeneratorOutputType}
    stored = Dict{Tuple{DataType, String}, Vector{Float64}}()
    for (U, devices) in listed.by_type
        (matrix, _) = _read_component_matrix(
            Float64, reader, model_name, entry_name(T), U, "device", data, execution)
        for (i, device) in enumerate(devices)
            stored[_device_key(device)] = matrix[i, :]
        end
    end
    total = repeat(_built_injections(T, data, sys), 1, length(get_time_step_map(data)))
    for (row, devices) in enumerate(_row_devices(data, sys))
        machines = filter(
            d -> _is_listed_machine(d) && _injects(T, get_pf(data), d), devices)
        if isempty(machines) || !all(d -> haskey(stored, _device_key(d)), machines)
            total[row, :] .= NaN
            continue
        end
        for device in machines
            total[row, :] .+= stored[_device_key(device)] .- _start(T, device)
        end
    end
    return total
end

# The stored P of a slack bus of a controlled area holds the `ΔP` of its area. So the load starts
# each area there, and at 0.0 without a stored value: the `ΔP` of an earlier solve does not stay.
# `injections` holds the active power injections after the load: a caller can set its own.
function _read_area_delta_p(
    injections::Matrix{Float64},
    listed::ListedMachines,
    reader::IS.OutputsReader,
    model_name::String,
    data::ACPowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    loaded = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    aid = data.area_interchange
    if isempty(aid.pristine_areas)
        return loaded
    end
    stored = _stored_bus_power(PowerFlowGeneratorActivePower, listed, reader, model_name,
        data, sys, execution)
    delta_p = zeros(size(aid.delta_p))
    for area in aid.pristine_areas, t in axes(delta_p, 2)
        row = area.slack_bus_ix
        if !isnan(stored[row, t])
            delta_p[area.tail_ix, t] = stored[row, t] - injections[row, t]
        end
    end
    for dest in (aid.delta_p, aid.pristine_delta_p)
        push!(loaded, (dest, delta_p, trues(size(delta_p))))
    end
    return loaded
end

_read_area_delta_p(
    ::Matrix{Float64},
    ::ListedMachines,
    ::IS.OutputsReader,
    ::String,
    ::PowerFlowData,
    ::PSY.System,
    ::Int,
) = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]

# The AC solve ignores a factor at a PQ bus. The DC solve shares over each row with a factor.
_takes_slack(::ACPowerFlowData, bus_type::PSY.ACBusTypes.Value) =
    bus_type == PSY.ACBusTypes.PV
_takes_slack(::PowerFlowData, bus_type::PSY.ACBusTypes.Value) =
    bus_type != PSY.ACBusTypes.REF

# Under distributed slack, the solved P of a REF machine holds its share of the slack. As the base
# point of the next solve, that share would count twice. So a REF row that shares the slack with
# another bus keeps the base of the data build: the load drops its value and does not write it.
function _drop_shared_slack_power!(
    active::LoadedPowers,
    changed::BitMatrix,
    data::PowerFlowData,
)
    factors = data.bus_slack_participation_factors
    if iszero(SparseArrays.nnz(factors))
        return
    end
    types = initial_bus_types(data)
    bus_lookup = get_bus_lookup(data)
    # `true` for the rows of an island where another bus takes a part of the slack.
    shares = falses(size(factors))
    for buses in values(_island_buses(_island_matrix(data)))
        rows = [bus_lookup[bus] for bus in buses]
        for t in axes(factors, 2)
            shares[rows, t] .= any(
                row -> _takes_slack(data, types[row]) && !iszero(factors[row, t]), rows,
            )
        end
    end
    for powers in values(active)
        for t in eachindex(powers.values)
            if !iszero(factors[powers.row, t]) && shares[powers.row, t]
                powers.values[t] = 0.0
                changed[powers.row, t] = false
            end
        end
    end
    return
end

_nan_columns(values::Matrix{Float64}) =
    [any(isnan, view(values, :, t)) for t in axes(values, 2)]

# The injection arrays of `data` that the load writes, each with its rebuilt values and the
# entries to write: the rows where a listed value applies, and every row of a time step whose
# column holds a NaN (a failed solve leaves NaN in its whole column). Empty when the model lists
# no machine entry and no injection column holds a NaN.
function _read_generator_injections(
    listed::NamedTuple{(:reactive, :active), Tuple{ListedMachines, ListedMachines}},
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    injections = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    targets = [
        T => output_injections for (T, output_injections) in (
            PowerFlowGeneratorReactivePower => get_bus_reactive_power_injections(data),
            PowerFlowGeneratorActivePower => get_bus_active_power_injections(data),
        ) if has_output(T, data)
    ]
    nan_columns = Dict(T => _nan_columns(array) for (T, array) in targets)
    if !listed.reactive.declared && !listed.active.declared &&
       !any(any, values(nan_columns))
        return injections
    end
    start = initial_bus_types(data)
    removed_buses = _removed_buses(data, sys)
    (reactive, reactive_changed) = _read_generator_powers(
        PowerFlowGeneratorReactivePower,
        listed.reactive,
        reader,
        model_name,
        data,
        start,
        removed_buses,
        execution,
    )
    (active, active_changed) = _read_generator_powers(
        PowerFlowGeneratorActivePower,
        listed.active,
        reader,
        model_name,
        data,
        start,
        removed_buses,
        execution,
    )
    _drop_shared_slack_power!(active, active_changed, data)
    changed = Dict(
        PowerFlowGeneratorReactivePower => reactive_changed,
        PowerFlowGeneratorActivePower => active_changed,
    )
    writes = Dict(T => changed[T] .| permutedims(nan_columns[T]) for (T, _) in targets)
    (rebuilt_active, rebuilt_reactive) = _rebuilt_injections(
        data, sys, model_name, start, removed_buses, listed, active, reactive,
        writes[PowerFlowGeneratorActivePower])
    if any(any, values(nan_columns))
        failed = [
            time_step for time_step in eachindex(first(values(nan_columns))) if
            any(columns -> columns[time_step], values(nan_columns))
        ]
        @warn "load_outputs! sums the injections of the time steps $failed again from the " *
              "System, because a failed solve left NaN there. Injections that a caller set " *
              "for these time steps are lost: set them again before the solve."
    end
    rebuilt = Dict(
        PowerFlowGeneratorReactivePower => rebuilt_reactive,
        PowerFlowGeneratorActivePower => rebuilt_active,
    )
    for (T, dest) in targets
        if any(writes[T])
            push!(injections, (dest, rebuilt[T], writes[T]))
        end
    end
    return injections
end

# The values at the entries where `reads` holds and, per entry, the index of the label that gave
# it (0: none). Only the representative bus of a row gives its value: a merged radial leaf does
# not share its voltage.
function _read_bus_voltage(
    bus_axes::BusAxisCache,
    reads::BitMatrix,
    entry::String,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    (values, labels, rows, is_representative) =
        _read_bus_dataset(bus_axes, reader, model_name, entry, data, sys, execution)
    buffer = zeros(size(reads))
    first_label = zeros(Int, size(reads))
    for t in axes(values, 2), (i, row) in enumerate(rows)
        if !is_representative[i] || !reads[row, t]
            continue
        end
        value = values[i, t]
        _check_loaded_value(value, entry, model_name, data, t, "bus", labels[i])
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
    return (buffer, first_label)
end

# Every row that the dataset seeds needs a value, and so does every REF row that the angles of
# its island load relative to.
function _check_read_rows(
    first_label::Matrix{Int},
    seeds::BitMatrix,
    reference::Matrix{Int},
    entry::String,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
)
    for t in axes(first_label, 2), row in axes(first_label, 1)
        if !iszero(first_label[row, t])
            continue
        elseif seeds[row, t]
            error(
                "Dataset $entry of model $model_name has no value for bus " *
                "\"$(bus_axis_labels(data, sys)[row])\" at time step " *
                "\"$(get_time_step_map(data)[t])\". Every row that the dataset seeds " *
                "needs one.",
            )
        elseif reference[row, t] == row
            throw(
                ArgumentError(
                    "Dataset $entry of model $model_name has no value for REF bus " *
                    "\"$(bus_axis_labels(data, sys)[row])\" at time step " *
                    "\"$(get_time_step_map(data)[t])\". The load takes the angles of the " *
                    "island of that bus relative to its angle.",
                ),
            )
        end
    end
    return
end

# Each seeded value becomes its difference to the value of its reference row (0: none). A
# reference row is not seeded, so its value stays as read.
function _take_relative_to_reference!(
    buffer::Matrix{Float64},
    seeds::BitMatrix,
    reference::Matrix{Int},
)
    for t in axes(buffer, 2), row in axes(buffer, 1)
        ref = reference[row, t]
        if seeds[row, t] && !iszero(ref)
            buffer[row, t] -= buffer[ref, t]
        end
    end
    return
end

# The angles go into the non-REF rows, each as its difference to the angle of the reference row
# of its island (`_island_reference_rows`).
function _push_bus_angle!(
    voltages,
    bus_axes::BusAxisCache,
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    i = findfirst(entry -> _declares_entry(model, entry, PSY.ACBus), VOLTAGE_ANGLE_ENTRIES)
    if isnothing(i)
        return
    end
    entry = VOLTAGE_ANGLE_ENTRIES[i]
    seeds = .!_active_power_is_state.(get_bus_type(data))
    reference = _island_reference_rows(data)
    is_reference = reference .== axes(reference, 1)
    (buffer, first_label) = _read_bus_voltage(
        bus_axes, seeds .| is_reference, entry, reader, model_name, data, sys, execution,
    )
    _check_read_rows(first_label, seeds, reference, entry, model_name, data, sys)
    _take_relative_to_reference!(buffer, seeds, reference)
    push!(voltages, (get_bus_angles(data), buffer, seeds))
    return
end

# Every bus of `targets` needs a magnitude: `first_label` gives, per entry, the label that holds
# it (0: none). `missing_what` says what the model lacks.
function _check_voltage_targets(
    targets::Vector{Int},
    first_label::Matrix{Int},
    missing_what::String,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
)
    bus_lookup = get_bus_lookup(data)
    absent = filter(bus -> any(iszero, view(first_label, bus_lookup[bus], :)), targets)
    if isempty(absent)
        return
    end
    labels = bus_axis_labels(data, sys)
    n = length(absent)
    shown = first(absent, MAX_LISTED_SHOWN)
    listing = join(
        (
            _unscheduled_bus_label(
                bus,
                labels[bus_lookup[bus]],
                data.unscheduled_buses[bus],
            )
            for bus in shown
        ),
        "; ",
    )
    head = _pv_ref_buses_head(n, "without a voltage setpoint", listing)
    throw(
        ArgumentError(
            "Model $model_name has no $missing_what for $head. The load takes the " *
            "voltage target of such a bus from its magnitude in the artifact, so each " *
            "needs one.",
        ),
    )
end

# The magnitudes go into the PQ rows, as start values, and into both the magnitude and the
# voltage setpoint of the rows of `targets` (the buses without a voltage setpoint), as the
# voltage targets of the solve. All go into `q_limit_start`: the converter states belong to them,
# and `_keep_starts_at_q_limits!` takes the ones that count for the solve. Return false when the
# model has no magnitude dataset.
function _push_bus_magnitude!(
    voltages,
    bus_axes::BusAxisCache,
    targets::Vector{Int},
    model::IS.OutputsModel,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
)
    # A bus that a solve held at a Q limit returns to PV with the load.
    seeds = .!(_reactive_power_is_state.(get_bus_type(data)) .| data.q_limit_flipped)
    target_rows = falses(size(seeds))
    bus_lookup = get_bus_lookup(data)
    for bus in targets
        target_rows[bus_lookup[bus], :] .= true
    end
    i = findfirst(
        entry -> _declares_entry(model, entry, PSY.ACBus),
        VOLTAGE_MAGNITUDE_ENTRIES,
    )
    if isnothing(i)
        no_label = zeros(Int, size(seeds))
        _check_voltage_targets(targets, no_label,
            "voltage magnitude dataset ($(join(VOLTAGE_MAGNITUDE_ENTRIES, " or ")) on ACBus)",
            model_name, data, sys)
        return false
    end
    entry = VOLTAGE_MAGNITUDE_ENTRIES[i]
    writes = seeds .| target_rows
    (buffer, first_label) = _read_bus_voltage(
        bus_axes, trues(size(seeds)), entry, reader, model_name, data, sys, execution,
    )
    _check_voltage_targets(targets, first_label, "row in its $entry dataset", model_name,
        data, sys)
    _check_read_rows(first_label, seeds, zeros(Int, size(seeds)), entry, model_name, data,
        sys)
    push!(voltages, (get_bus_magnitude(data), buffer, writes))
    push!(voltages, (data.q_limit_start, buffer, trues(size(buffer))))
    if !isempty(targets)
        push!(voltages, (get_bus_voltage_setpoint(data), buffer, target_rows))
    end
    return true
end

# Keep the loaded magnitude of a PV bus only when its generators are at a Q limit. The stored Q
# decides, not the System setpoint. The side of the voltage setpoint does
# not count: a generator that regulates a remote bus can be on each side. With the settings of a
# solution of this package, a bus at its setpoint was a PV bus. Without a stored Q (NaN), a bus off
# its setpoint takes the Q that balances it at the loaded voltages.
function _keep_starts_at_q_limits!(
    data::ACPowerFlowData,
    ts::Int,
    stored_q::Matrix{Float64},
)
    own_solution = _has_loaded_settings(data.inner_control, ts)
    at_setpoint(ix) = isapprox(
        data.q_limit_start[ix, ts], data.bus_voltage_setpoint[ix, ts];
        atol = BOUNDS_TOLERANCE)
    bus_q = stored_q[:, ts]
    # Before the loop below: the balance of a bus reads the `q_limit_start` of its neighbors.
    balanced = filter(
        ix ->
            isnan(bus_q[ix]) && data.bus_type[ix, ts] == PSY.ACBusTypes.PV &&
                !iszero(data.q_limit_start[ix, ts]) && !at_setpoint(ix),
        axes(data.q_limit_start, 1),
    )
    # The estimate is the Q of the generators alone, so the FACTS devices of the bus count too.
    for ix in balanced
        bus_q[ix] =
            _balancing_reactive_injection(data, ix, ts) -
            _loaded_facts_injection(data, ix, ts)
    end
    for ix in axes(data.q_limit_start, 1)
        q = bus_q[ix]
        q_min, q_max = data.bus_reactive_power_bounds[ix, ts]
        at_limit =
            q >= q_max - STORED_POWER_TOLERANCE || q <= q_min + STORED_POWER_TOLERANCE
        if data.bus_type[ix, ts] != PSY.ACBusTypes.PV || !at_limit ||
           (own_solution && at_setpoint(ix))
            data.q_limit_start[ix, ts] = 0.0
        else
            # The solve takes the limit nearer to the injection. Move the injection only when it
            # is nearer to the other limit than the stored Q.
            q_data = data.bus_reactive_power_injections[ix, ts]
            upper = abs(q - q_max) < abs(q - q_min)
            if upper != (abs(q_data - q_max) < abs(q_data - q_min))
                data.bus_reactive_power_injections[ix, ts] = ifelse(upper, q_max, q_min)
            end
        end
    end
    filter!(ix -> !iszero(data.q_limit_start[ix, ts]), balanced)
    if !isempty(balanced)
        numbers = get_bus_axis(data)[balanced]
        @warn "Time step $ts: the model holds no reactive power for $(length(balanced)) buses \
            that start at a reactive power limit, as their loaded voltages show: \
            $(_bus_numbers_label(numbers))" maxlog = PF_MAX_LOG
    end
    return
end

# Reactive injection that balances bus `ix` at the start voltages, with the converters at the bus,
# the part of the load that a low voltage cuts, and the loaded settings of the branches and shunts.
function _balancing_reactive_injection(data::ACPowerFlowData, ix::Int, ts::Int)
    vm = _start_magnitude(data, ix, ts)
    V = _start_voltage(data, ix, ts)
    Yii = data.power_network_matrix.data[ix, ix]
    return imag(V * conj(_transfer_current(data, ix, ts) + Yii * V)) +
           get_bus_reactive_power_total_withdrawals(data, ix, ts, vm) -
           last(_bus_load_cut(data, vm, ix, ts)) -
           _converter_reactive_injection(data, ix, ts, vm) -
           _loaded_control_injection(data, ix, ts)
end

# Reactive power that the controlled branches and shunts inject at bus `ix` because their loaded
# settings differ from the data settings. The Y-bus and the withdrawals hold the data settings.
function _loaded_control_injection(data::ACPowerFlowData, ix::Int, ts::Int)::Float64
    # `controlled_devices` is `nothing` without device control.
    if isempty(data.inner_control.rows)
        return 0.0
    end
    cd = data.controlled_devices
    offs = data.inner_control.offsets
    return _loaded_family_injection(data, cd.voltage_taps, 0, ix, ts) +
           _loaded_family_injection(data, cd.flow_taps, offs.flow_taps, ix, ts) +
           _loaded_family_injection(data, cd.phase_shifters, offs.phase_shifters, ix, ts) +
           _loaded_family_injection(data, cd.shunts, offs.shunts, ix, ts)
end

# The same for the FACTS devices. `_balancing_facts_output` counts them itself.
function _loaded_facts_injection(data::ACPowerFlowData, ix::Int, ts::Int)::Float64
    set = data.inner_control
    if isempty(set.rows)
        return 0.0
    end
    return _loaded_family_injection(
        data, data.controlled_devices.facts, set.offsets.facts, ix, ts)
end

function _loaded_family_injection(
    data::ACPowerFlowData, devs::AbstractVector{<:AbstractControlledDevice}, off::Int,
    ix::Int, ts::Int,
)::Float64
    set = data.inner_control
    vm = _start_magnitude(data, ix, ts)
    q = 0.0
    for (i, d) in enumerate(devs)
        k = off + i
        if _is_terminal(d, ix) && !isnan(set.loaded_u[k, ts])
            u_lo, u_hi, _, _ = _effective_rails(d, set.rows[k], vm)
            u = clamp(set.loaded_u[k, ts], u_lo, u_hi)
            # A caller can change the start of a shunt after the build, before `u0` follows.
            u0 = stored_initial(data.controlled_devices, d, i, ts)
            q += _loaded_injection(data, d, u, u0, ix, ts)
        end
    end
    return q
end

_is_terminal(d::ControlledBranch, ix::Int) = ix == d.from_ix || ix == d.to_ix
_is_terminal(d::AbstractControlledDevice, ix::Int) = ix == d.bus_ix

function _loaded_injection(
    data::ACPowerFlowData, d::AbstractControlledDevice, u::Float64, u0::Float64,
    ix::Int, ts::Int,
)::Float64
    return (u - u0) * _injection_scale(d, _start_magnitude(data, ix, ts))
end

function _loaded_injection(
    data::ACPowerFlowData, d::ControlledBranch, u::Float64, ::Float64, ix::Int, ts::Int,
)::Float64
    Vf = _start_voltage(data, d.from_ix, ts)
    Vt = _start_voltage(data, d.to_ix, ts)
    dIf, dIt = _branch_currents(_branch_delta_terms(d, u)..., Vf, Vt)
    if ix == d.from_ix
        return -imag(Vf * conj(dIf))
    end
    return -imag(Vt * conj(dIt))
end

_start_voltage(data::ACPowerFlowData, ix::Int, ts::Int)::ComplexF64 =
    _start_magnitude(data, ix, ts) * cis(data.bus_angles[ix, ts])

function _start_magnitude(data::ACPowerFlowData, ix::Int, ts::Int)
    if iszero(data.q_limit_start[ix, ts])
        return data.bus_magnitude[ix, ts]
    end
    return data.q_limit_start[ix, ts]
end

# Current from bus `ix` into the network, without the term of its own voltage.
function _transfer_current(data::ACPowerFlowData, ix::Int, ts::Int)
    # The Y-bus pattern is symmetric: the entries of column `ix` give the neighbors.
    Y = data.power_network_matrix.data
    current = 0.0im
    for p in SparseArrays.nzrange(Y, ix)
        j = SparseArrays.rowvals(Y)[p]
        if j != ix
            current += Y[ix, j] * _start_voltage(data, j, ts)
        end
    end
    return current
end

# A bus with one neighbor and no injection, such as the star point of a transformer with one winding
# in service, has the voltage that makes its current zero. A case file can hold another value.
function _set_dead_end_voltages!(data::ACPowerFlowData, ts::Int)
    Y = data.power_network_matrix.data
    # A converter or a controlled device injects without an entry in the bus injections.
    has_device = falses(size(data.bus_type, 1))
    has_device[data.lcc.rectifier.bus] .= true
    has_device[data.lcc.inverter.bus] .= true
    has_device[get_dc_network(data).converter_ac_bus_ix] .= true
    has_device[.!iszero.(view(data.bus_generic_hvdc_power, :, ts))] .= true
    for row in data.inner_control.rows
        if !iszero(row.terminal_ix)
            has_device[row.terminal_ix] = true
        end
    end
    for ix in axes(data.bus_type, 1)
        injects =
            has_device[ix] || !iszero(data.bus_active_power_injections[ix, ts]) ||
            !iszero(data.bus_reactive_power_injections[ix, ts]) ||
            !iszero(get_bus_active_power_total_withdrawals(data, ix, ts)) ||
            !iszero(get_bus_reactive_power_total_withdrawals(data, ix, ts))
        n_neighbors = count(
            p ->
                SparseArrays.rowvals(Y)[p] != ix &&
                    !iszero(SparseArrays.nonzeros(Y)[p]),
            SparseArrays.nzrange(Y, ix),
        )
        if data.bus_type[ix, ts] != PSY.ACBusTypes.PQ || injects || n_neighbors != 1
            continue
        end
        V = -_transfer_current(data, ix, ts) / Y[ix, ix]
        data.bus_magnitude[ix, ts] = abs(V)
        data.bus_angles[ix, ts] = angle(V)
    end
    return
end

function _facts_reactive_range(d::ControlledFACTS, row::ControlRow, vm::Float64)::Float64
    u_lo, u_hi, _, _ = _effective_rails(d, row, vm)
    return (u_hi - u_lo) * _injection_scale(d, vm)
end

# Output of FACTS device `d` of row `k` that balances its bus, inside its rating. The devices at
# one bus share the balance in proportion to their ranges. A device whose row `is_fixed` accepts
# keeps its output `u`, and the others share the rest.
function _balancing_facts_output(
    data::ACPowerFlowData, d::ControlledFACTS, k::Int, ts::Int, is_fixed = Returns(false),
)
    ix = d.bus_ix
    vm = _start_magnitude(data, ix, ts)
    q =
        _balancing_reactive_injection(data, ix, ts) -
        data.bus_reactive_power_injections[ix, ts]
    set = data.inner_control
    total = 0.0
    for (i, other) in enumerate(data.controlled_devices.facts)
        j = set.offsets.facts + i
        if other.bus_ix != ix
            continue
        elseif is_fixed(j)
            q -= set.u[j, ts] * _injection_scale(other, vm)
        elseif !set.waiting[j, ts]
            total += _facts_reactive_range(other, set.rows[j], vm)
        end
    end
    u_lo, u_hi, _, _ = _effective_rails(d, set.rows[k], vm)
    if iszero(total)
        return u_lo
    end
    share = _facts_reactive_range(d, set.rows[k], vm) / total
    return clamp(share * q / _injection_scale(d, vm), u_lo, u_hi)
end

# Reactive power that the converters at bus `ix` inject at the magnitude `vm`: VSC converters give
# their state, and LCC terminals draw the Q of their state.
function _converter_reactive_injection(
    data::ACPowerFlowData, ix::Int, ts::Int, vm::Float64,
)::Float64
    dcn = get_dc_network(data)
    q = 0.0
    for (c, bus) in enumerate(dcn.converter_ac_bus_ix)
        if bus == ix
            q += dcn.q_c[c, ts]
        end
    end
    for converter in (data.lcc.rectifier, data.lcc.inverter)
        for (i, bus) in enumerate(converter.bus)
            if bus == ix
                q -= _calculate_Q_lcc(
                    converter.tap[i, ts], data.lcc.i_dc[i, ts],
                    converter.transformer_reactance[i], vm,
                    converter.thyristor_angle[i, ts])
            end
        end
    end
    return q
end

# Position of the balance output of FACTS row `k` in its range: -1 at the lower rail, 0 at `u0`, 1
# at the upper rail.
function _balancing_facts_share(
    data::ACPowerFlowData, d::ControlledFACTS, k::Int, ts::Int,
)::Float64
    set = data.inner_control
    u = _balancing_facts_output(data, d, k, ts)
    vm = _start_magnitude(data, d.bus_ix, ts)
    u_lo, u_hi, _, _ = _effective_rails(d, set.rows[k], vm)
    return _range_share(u, set.u0[k, ts], u_lo, u_hi)
end

# Place of `u` in the range from `u0` to its rail: -1 at `u_lo`, 0 at `u0`, 1 at `u_hi`.
function _range_share(u::Float64, u0::Float64, u_lo::Float64, u_hi::Float64)::Float64
    if u > u0
        return (u - u0) / (u_hi - u0)
    elseif u < u0
        return (u - u0) / (u0 - u_lo)
    end
    return 0.0
end

# A case file holds no FACTS output. Start each device at the output that balances its bus. The
# devices of a group start at the mean of their shares.
function _start_facts_from_balance!(data::ACPowerFlowData, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    # The loaded solution gives no device settings: drop those of an earlier solve of `data`.
    _reset_waiting!(set, ts)
    set.latched[:, ts] .= false
    set.u[:, ts] .= set.u0[:, ts]
    set.ξ[:, ts] .= 0.5
    for (i, d) in enumerate(data.controlled_devices.facts)
        k = set.offsets.facts + i
        # A bus that starts at a reactive limit has no generator that holds it.
        if set.waiting[k, ts] || !(
            data.bus_type[d.bus_ix, ts] == PSY.ACBusTypes.PQ ||
            !iszero(data.q_limit_start[d.bus_ix, ts])
        )
            continue
        end
        g = set.row_group[k]
        if iszero(g)
            set.u[k, ts] = _balancing_facts_output(data, d, k, ts)
        else
            set.ξ[g, ts] +=
                _balancing_facts_share(data, d, k, ts) /
                (2 * length(set.groups[g].members))
        end
        set.resume[ts] = true
    end
    return
end

# The solve holds the thyristor angles at their setpoints.
function _hold_loaded_lcc_angles!(data::PowerFlowData)
    for converter in (data.lcc.rectifier, data.lcc.inverter)
        converter.thyristor_angle_setpoint .= converter.thyristor_angle
    end
    return
end

# The values that `array` of `data` has after the load, from `start`.
function _after_load(loaded, array::Matrix{Float64}, start::Matrix{Float64} = array)
    values = copy(start)
    for (dest, buffer, writes) in loaded
        if dest === array
            values .= ifelse.(writes, buffer, values)
        end
    end
    return values
end

# The bus magnitudes of the writer. A bus without a loaded magnitude has the value of `start`.
function _written_magnitudes(magnitudes::AbstractArray, start::AbstractArray)
    return ifelse.(iszero.(magnitudes), start, magnitudes)
end

# The load computes the DC state from the converter states after it writes them. Do the
# calculation before, so that an error leaves `data` unchanged.
function _check_loaded_lcc_states(data::ACPowerFlowData, loaded)
    inv = data.lcc.inverter
    # The load resets the NaN of a failed solve before it writes.
    start = copy(data.bus_magnitude)
    _reset_nan_magnitudes!(start, data.bus_voltage_setpoint)
    vm = _written_magnitudes(
        _after_load(loaded, data.q_limit_start),
        _after_load(loaded, data.bus_magnitude, start),
    )
    tap = _after_load(loaded, inv.tap)
    α = _after_load(loaded, inv.thyristor_angle)
    i_dc = _after_load(loaded, data.lcc.i_dc)
    for ts in axes(vm, 2), (i, o) in enumerate(data.lcc.order)
        if !iszero(i_dc[i, ts])
            _lcc_point_from_state(
                o, vm[inv.bus[i], ts], tap[i, ts], α[i, ts],
                inv.transformer_reactance[i])
        end
    end
    return
end

# What a stored voltage solution implies for the states that it does not hold. `at_schedule` is empty
# when the load gives no LCC states.
function _start_from_loaded_voltages!(
    data::ACPowerFlowData,
    at_schedule::Matrix{Bool},
    stored_q::Matrix{Float64},
)
    for ts in axes(data.bus_magnitude, 2)
        written = _written_magnitudes(
            view(data.q_limit_start, :, ts), view(data.bus_magnitude, :, ts))
        # The balance of a bus counts its converters, at the loaded magnitudes and then at the start.
        _start_lcc_from_loaded!(data, ts, at_schedule, written)
        _keep_starts_at_q_limits!(data, ts, stored_q)
        _set_dead_end_voltages!(data, ts)
        _start_lcc_from_loaded!(data, ts, at_schedule, written)
        _start_facts_from_balance!(data, ts)
    end
    if isempty(at_schedule)
        _warn_lcc_outside_range(data, axes(data.bus_magnitude, 2), "start")
    end
    return
end

function _start_lcc_from_loaded!(
    data::ACPowerFlowData, ts::Int, at_schedule::Matrix{Bool}, written,
)
    if iszero(get_lcc_count(data))
        return
    end
    if isempty(at_schedule)
        _set_lcc_angles_from_taps!(data, ts)
    else
        _set_lcc_operating_point_from_states!(data, ts, written, view(at_schedule, :, ts))
    end
    _update_ybus_lcc!(data, ts)
    return
end

function _bus_numbers_label(buses::Vector{Int})
    if length(buses) == 1
        return "bus $(only(buses))"
    end
    return "buses $(join(buses, ", "))"
end

# The warning of a load that sets the voltage targets of `buses` (row order) from the magnitudes
# of model `model_name`: the count, then the first `MAX_LISTED_SHOWN` bus numbers.
function _voltage_targets_message(buses::Vector{Int}, model_name::String)
    n = length(buses)
    head = _pv_ref_buses_head(
        n, "from the magnitudes of model $model_name",
        _bus_numbers_label(first(buses, MAX_LISTED_SHOWN)),
    )
    return "load_outputs! sets the voltage targets of $head. $(_they_have(n)) no voltage " *
           "setpoint (remote regulation or a machine at fixed reactive power). PowerFlows " *
           "does not model remote regulation, so the solve holds each such bus at its " *
           "magnitude."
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

Load the start state of a power flow into `data` from an outputs artifact: the voltages, the voltage targets of the PV and REF buses without a voltage setpoint, the LCC state, the converter states of a DC network, the settings of the controlled devices, and the solved power of the machines that `sys` gives no setpoint for.
A setpoint in `sys` takes precedence over the artifact.
See [Setpoints and the Outputs Artifact](@ref) for the rules of each dataset.

# Arguments

  - `data::PowerFlowData`: the data to load into.
  - `source`: the artifact directory, or an `IS.OutputsReader`.
  - `sys::PSY.System`: the system of `data`. The component axes of the model must agree with it (`IS.validate_components`). The call never changes it.
  - `model::String`: the model to load. With the default `""`, the artifact must hold exactly one model.
  - `execution::Int`: for a decision model, the execution whose horizon steps become the time steps. The time steps of the model must agree with those of `data`.
  - `allow_unconverged::Bool`: skip the convergence check of the `solver_stats` table. The call checks the table of a `"power_flow"` model, which a model that PowerFlows wrote must hold. It does not check a model of another type, such as a POM artifact.

The call finds each dataset by its entry type and its component axis, not by its name, and reads only a dataset without qualifiers.
It does not read the load datasets (`PowerFlowLoadActivePower`, `PowerFlowLoadReactivePower`,
`PowerFlowLoadActivePowerReduction`, `PowerFlowLoadReactivePowerReduction`): a drawn load and its
reduction are results, not inputs. An artifact with or without them loads.
It does not change the withdrawals of `data` or `sys`. It changes a bus type only to return a bus that a solve held at a Q limit to PV.
When it loads voltages, LCC state or converter states, or changes injections, it sets `get_converged(data)` to false and `get_iterations(data)` to 0 for all steps.
Return `data`.

# Throws

  - An error for a time step that did not converge, a `"power_flow"` model from PowerFlows without a `solver_stats` table, a `base_power` that differs from `sys`, time steps that differ from those of `data`, `execution != 1` for a model without an execution axis, a NaN value that the call takes, a voltage dataset with no value for a row it seeds, LCC labels that differ from the LCCs of `data`, and a model with only some of the LCC datasets. The same applies to the converter labels and the converter datasets.
  - An error for a voltage entry, or a machine entry on a device type, that the model holds only with qualifiers, and for more than one dataset without qualifiers of an entry that the call reads.
  - An `ArgumentError` for a machine row of a device that `sys` does not hold or marks unavailable, a NaN in a machine value that the call takes, a missing machine row where the model holds the entry, and a machine or converter dataset in another unit system than PowerFlows writes.
  - An `ArgumentError` for an angle dataset with no value for the REF bus of an island, and for a PV or REF bus without a voltage setpoint that the model gives no magnitude for.

An error leaves `data` unchanged, its voltage setpoints and scheduled buses included.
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
    outputs_model = IS.get_model(reader, model_name)
    # The machine rows are checked against the System before its components, so that the error
    # for a row of a machine the System does not hold names the machine.
    listed = _read_listed_machines(outputs_model, reader, model_name, sys)
    IS.validate_components(reader, model_name, sys.data)
    _check_base_power(reader, model_name, sys)
    if !allow_unconverged
        _check_converged(reader, model_name)
    end
    # Read and check everything before the first change to `data`, so that an error leaves
    # `data` as it was.
    bus_axes = BusAxisCache()
    # The voltage, LCC and injection arrays of `data` that the load writes, each with its values
    # and the entries to write.
    loaded = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    _push_bus_angle!(
        loaded,
        bus_axes,
        outputs_model,
        reader,
        model_name,
        data,
        sys,
        execution,
    )
    # The recorded buses are marked scheduled below only when their magnitudes are written here.
    targets = Int[]
    has_magnitudes = false
    if has_output(PowerFlowVoltageMagnitude, data)
        targets = _recorded_buses(data)
        has_magnitudes =
            _push_bus_magnitude!(loaded, bus_axes, targets, outputs_model, reader,
                model_name,
                data, sys, execution)
    end
    lcc_states = _read_lcc_states(outputs_model, reader, model_name, data, execution)
    append!(loaded, lcc_states)
    at_schedule = zeros(Bool, 0, 0)
    if !isempty(lcc_states)
        at_schedule = _read_lcc_state(
            Bool, PowerFlowLCCAtSchedule, reader, model_name, data, execution)
    end
    converter_states =
        _read_converter_states(outputs_model, reader, model_name, data, execution)
    append!(loaded, converter_states)
    append!(loaded,
        _read_generator_injections(listed, reader, model_name, data, sys, execution))
    append!(loaded,
        _read_control_settings(
            outputs_model, reader, model_name, data, execution, has_magnitudes))
    append!(loaded,
        _read_area_delta_p(
            _after_load(loaded, get_bus_active_power_injections(data)),
            listed.active, reader, model_name, data, sys, execution))
    stored_q = zeros(0, 0)
    if has_magnitudes
        stored_q = _stored_bus_power(PowerFlowGeneratorReactivePower, listed.reactive,
            reader, model_name, data, sys, execution)
    end

    if has_magnitudes && !isempty(lcc_states)
        _check_loaded_lcc_states(data, loaded)
    end
    # A solve can leave buses at a Q limit as PQ. The load is a new start, so they are PV again.
    if !isempty(loaded)
        _reset_all_q_limit_states!(data)
    end
    reset_nan_voltages!(data)
    for (dest, buffer, writes) in loaded
        dest .= ifelse.(writes, buffer, dest)
    end
    for bus in targets
        mark_scheduled!(data, bus)
    end
    if !isempty(lcc_states)
        _hold_loaded_lcc_angles!(data)
    end
    if has_magnitudes
        _share_jumper_setpoints!(data)
        # Before the FACTS devices, which balance the converters too.
        dcn = get_dc_network(data)
        if isempty(converter_states) && has_dc_network(dcn)
            for t in axes(data.bus_magnitude, 2)
                _start_dc_network!(dcn, view(data.bus_magnitude, :, t), t)
            end
        end
        _start_from_loaded_voltages!(data, at_schedule, stored_q)
    end
    if !isempty(loaded)
        fill!(get_converged(data), false)
        fill!(get_exit_status(data), ExitStatus.NOT_SOLVED)
        fill!(get_iterations(data), 0)
    end
    if !isempty(targets)
        @warn _voltage_targets_message(targets, model_name)
    end
    return data
end

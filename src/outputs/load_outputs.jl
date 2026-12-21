# In order of precedence: the PowerFlows entry, then the POM entry.
const VOLTAGE_ANGLE_ENTRIES = ("PowerFlowVoltageAngle", "VoltageAngle")
const VOLTAGE_MAGNITUDE_ENTRIES = ("PowerFlowVoltageMagnitude", "VoltageMagnitude")
const LOADED_VOLTAGE_TOLERANCE = 1e-9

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

_has_entry_dataset(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    !isempty(_entry_datasets(model, entry, string(nameof(U))))

_entry_dataset_name(model::IS.OutputsModel, entry::String, ::Type{U}) where {U} =
    _entry_dataset_name(model, entry, string(nameof(U)))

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

_seeds_angle(bus_type::PSY.ACBusTypes.Value) = bus_type != PSY.ACBusTypes.REF
_seeds_magnitude(bus_type::PSY.ACBusTypes.Value) = bus_type == PSY.ACBusTypes.PQ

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

const GENERATOR_ENTRIES = map(entry_name, GENERATOR_OUTPUT_TYPES)

# The machines that the datasets of one generator entry list, by device type, each in the order
# of its dataset's component axis. `declared` is false when the model holds no dataset of the
# entry.
struct ListedMachines
    declared::Bool
    by_type::Vector{Pair{DataType, Vector{PSY.StaticInjection}}}
end

_device_at_bus(device::PSY.StaticInjection) =
    "$(nameof(typeof(device))) $(PSY.get_name(device)) at $(_bus_label(PSY.get_bus(device)))"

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
    for device in PSY.get_components(PSY.StaticInjection, sys)
        T = typeof(device)
        get!(types, string(nameof(T))) do
            return T
        end
    end
    return types
end

function _check_generator_unit_system(
    ::Type{T},
    dataset::IS.OutputDataset,
    model_name::String,
) where {T <: PowerFlowGeneratorOutputType}
    found = IS.get_unit_system(dataset)
    if found != output_unit_system(T)
        throw(
            ArgumentError(
                "Dataset $(IS.get_name(dataset)) of model $model_name holds $(entry_name(T)) " *
                "in $found. Expected per unit on the system base " *
                "($(output_unit_system(T))).",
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
    return vec(IS.get_labels(IS.read_axis_data(reader, model_name, axis_name)))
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
        _check_generator_unit_system(T, dataset, model_name)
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

_power_is_state(::Type{PowerFlowGeneratorActivePower}, bus_type::PSY.ACBusTypes.Value) =
    _active_power_is_state(bus_type)
_power_is_state(::Type{PowerFlowGeneratorReactivePower}, bus_type::PSY.ACBusTypes.Value) =
    _reactive_power_is_state(bus_type)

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

# Rule 5 of `load_outputs!`: the listed values that the load takes, one dictionary per time step,
# and the entries of the rows that they change. A NaN in a value that the load takes throws; a
# NaN in a row that it skips does not.
function _read_generator_overrides(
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
    overrides = [InjectionOverrides() for _ in 1:n_steps]
    changed = falses(length(start), n_steps)
    for (U, devices) in listed.by_type
        (matrix, _) = _read_component_matrix(
            reader, model_name, entry, U, "device", data, execution,
        ) do name
            return vec(IS.get_labels(IS.read_axis_data(reader, model_name, name)))
        end
        for (i, device) in enumerate(devices)
            if !_applies_listed_value(T, data, device, start, removed_buses)
                continue
            end
            row = _device_row(data, device)
            key = (U, PSY.get_name(device))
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
                overrides[t][key] = value
                changed[row, t] = true
            end
        end
    end
    return (overrides, changed)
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
    shown = first(missing_rows, MAX_MISSING_MACHINE_ROWS_SHOWN)
    listing = join(
        ("$(_device_at_bus(d)) ($(start[_device_row(data, d)]))" for d in shown),
        "; ",
    )
    if n > length(shown)
        separator = "; the first $(length(shown)): "
    else
        separator = ": "
    end
    throw(
        ArgumentError(
            "$n devices have no `$field`, and model $model_name lists no $entry for " *
            "them$separator$listing. The power of each is a start value of the solve at " *
            "the start type of its bus (in parentheses): expected a row for each in the " *
            "$entry dataset of its device type, or a `$field`.",
        ),
    )
end

# The P and Q injections of every row at each time step in `steps`, summed as the data build
# sums them, with the listed values in place of the start values of their devices; zero at the
# other steps. Applies the null setpoint rule of the build with the start types, and throws for
# a device with a null setpoint at a state row that a listed entry does not list. The listed
# devices are the same at every step, so step 1 is always summed for these checks.
function _rebuilt_injections(
    data::PowerFlowData,
    sys::PSY.System,
    model_name::String,
    start::Vector{PSY.ACBusTypes.Value},
    removed_buses::Set{Int},
    listed::NamedTuple{(:reactive, :active), Tuple{ListedMachines, ListedMachines}},
    active::Vector{InjectionOverrides},
    reactive::Vector{InjectionOverrides},
    steps::Vector{Bool},
)
    pf = get_pf(data)
    bus_lookup = get_bus_lookup(data)
    reverse_bus_search_map =
        PNM.get_reverse_bus_search_map(get_network_reduction_data(data))
    n_rows = length(start)
    rebuilt_active = zeros(n_rows, length(active))
    rebuilt_reactive = zeros(n_rows, length(reactive))
    active_column = zeros(n_rows)
    reactive_column = zeros(n_rows)
    null_active_setpoints = PSY.StaticInjection[]
    null_reactive_setpoints = PSY.StaticInjection[]
    for t in axes(rebuilt_active, 2)
        if t != 1 && !steps[t]
            continue
        end
        fill!(active_column, 0.0)
        fill!(reactive_column, 0.0)
        empty!(null_active_setpoints)
        empty!(null_reactive_setpoints)
        _get_injections!(
            pf,
            active_column,
            reactive_column,
            null_active_setpoints,
            null_reactive_setpoints,
            bus_lookup,
            reverse_bus_search_map,
            removed_buses,
            sys;
            active_overrides = active[t],
            reactive_overrides = reactive[t],
        )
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
        rebuilt_active[:, t] .= active_column
        rebuilt_reactive[:, t] .= reactive_column
    end
    return (rebuilt_active, rebuilt_reactive)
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
    start = initial_bus_types(data, sys)
    removed_buses = _removed_buses(data, sys)
    (reactive, reactive_changed) = _read_generator_overrides(
        PowerFlowGeneratorReactivePower,
        listed.reactive,
        reader,
        model_name,
        data,
        start,
        removed_buses,
        execution,
    )
    (active, active_changed) = _read_generator_overrides(
        PowerFlowGeneratorActivePower,
        listed.active,
        reader,
        model_name,
        data,
        start,
        removed_buses,
        execution,
    )
    changed = Dict(
        PowerFlowGeneratorReactivePower => reactive_changed,
        PowerFlowGeneratorActivePower => active_changed,
    )
    writes = Dict(T => changed[T] .| permutedims(nan_columns[T]) for (T, _) in targets)
    steps = [any(w -> any(view(w, :, t)), values(writes)) for t in eachindex(active)]
    (rebuilt_active, rebuilt_reactive) = _rebuilt_injections(
        data, sys, model_name, start, removed_buses, listed, active, reactive, steps)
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
    (values, labels, rows, is_representative, has_row) =
        _read_bus_dataset(bus_axes, reader, model_name, entry, data, sys, execution)
    buffer = zeros(size(reads))
    first_label = zeros(Int, size(reads))
    for t in axes(values, 2), (i, row) in enumerate(rows)
        if !has_row[i] || !is_representative[i] || !reads[row, t]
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

# `reference` gives, per entry, the row whose value the loaded value is relative to (0: none).
function _push_bus_voltage!(
    voltages,
    bus_axes::BusAxisCache,
    dest::Matrix{Float64},
    seeds::BitMatrix,
    reference::Matrix{Int},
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
    is_reference = reference .== axes(reference, 1)
    (buffer, first_label) = _read_bus_voltage(
        bus_axes,
        seeds .| is_reference,
        entries[i],
        reader,
        model_name,
        data,
        sys,
        execution,
    )
    _check_read_rows(first_label, seeds, reference, entries[i], model_name, data, sys)
    _take_relative_to_reference!(buffer, seeds, reference)
    push!(voltages, (dest, buffer, seeds))
    return
end

function _target_bus_label(
    bus::Int,
    name::String,
    machines::Vector{Tuple{DataType, String}},
)
    if isempty(machines)
        return "bus $bus \"$name\" (no machine)"
    end
    return "bus $bus \"$name\" ($(join(_machine_label.(machines), ", ")))"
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
    shown = first(absent, MAX_UNSCHEDULED_BUSES_SHOWN)
    listing = join(
        (
            _target_bus_label(bus, labels[bus_lookup[bus]], data.unscheduled_buses[bus])
            for bus in shown
        ),
        "; ",
    )
    if n == 1
        head = "1 PV or REF bus without a voltage setpoint: $listing"
    elseif n <= MAX_UNSCHEDULED_BUSES_SHOWN
        head = "$n PV or REF buses without a voltage setpoint: $listing"
    else
        head =
            "$n PV or REF buses without a voltage setpoint, the first " *
            "$(length(shown)): $listing"
    end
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
# voltage targets of the solve.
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
    seeds = _seeds_magnitude.(get_bus_type(data))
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
        return
    end
    entry = VOLTAGE_MAGNITUDE_ENTRIES[i]
    writes = seeds .| target_rows
    (buffer, first_label) =
        _read_bus_voltage(bus_axes, writes, entry, reader, model_name, data, sys, execution)
    _check_voltage_targets(targets, first_label, "row in its $entry dataset", model_name,
        data, sys)
    _check_read_rows(first_label, seeds, zeros(Int, size(seeds)), entry, model_name, data,
        sys)
    push!(voltages, (get_bus_magnitude(data), buffer, writes))
    if !isempty(targets)
        push!(voltages, (get_bus_voltage_setpoint(data), buffer, target_rows))
    end
    return
end

# The warning of a load that sets the voltage targets of `buses` (row order) from the magnitudes
# of model `model_name`: the count, then the first `MAX_UNSCHEDULED_BUSES_SHOWN` bus numbers.
function _voltage_targets_message(buses::Vector{Int}, model_name::String)
    n = length(buses)
    shown = join(first(buses, MAX_UNSCHEDULED_BUSES_SHOWN), ", ")
    source = "from the magnitudes of model $model_name"
    if n == 1
        head = "the voltage target of 1 PV or REF bus $source: bus $shown. It has"
        held = "the bus at that magnitude"
    elseif n <= MAX_UNSCHEDULED_BUSES_SHOWN
        head = "the voltage targets of $n PV or REF buses $source: buses $shown. They have"
        held = "each bus at its magnitude"
    else
        head =
            "the voltage targets of $n PV or REF buses $source, the first " *
            "$MAX_UNSCHEDULED_BUSES_SHOWN: buses $shown. They have"
        held = "each bus at its magnitude"
    end
    return "load_outputs! sets $head no voltage setpoint (remote regulation or a machine " *
           "at fixed reactive power). PowerFlows does not model remote regulation, so the " *
           "solve holds $held."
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

Load the start state of a power flow into `data` from an outputs artifact: the voltages, the voltage targets of the PV and REF buses without a voltage setpoint, the LCC state, and the solved power of the machines that the `System` gives no setpoint for.
`source` is the artifact directory or an `IS.OutputsReader`.
`model` names the model to load.
With the default `""`, the artifact must hold exactly one model.
The component axes of the model must agree with `sys` (`IS.validate_components`).
The call never changes `sys`.

The call finds each dataset by its entry type and its component axis, not by its name.
It reads only a dataset with no qualifiers whose one component axis holds the component type (`ACBus` for voltages, `TwoTerminalLCCLine` for LCC state, a device type for machine values).
A voltage entry, or a machine entry on a device type, that the model holds only with qualifiers is an error, not a missing dataset.
More than one such dataset for an entry that the call reads is an error.

The time steps of the model must agree with the time steps of `data`.
For a decision model, `execution` selects the execution, and its horizon steps become the time steps.
The call does not keep the timestamps.

The call never changes the withdrawal arrays of `data`.
Before the voltage datasets load, each time step column of `data` that holds a NaN voltage resets ([`reset_nan_voltages!`](@ref)): angle 0, and the current voltage setpoint of each bus.

The voltage angles (`PowerFlowVoltageAngle`, else `VoltageAngle`) go into the non-REF rows.
Each loaded angle is its difference, in the artifact, to the angle of the first REF row of its island in row order, which the AC solve takes as the reference of the island.
The build holds every REF angle at 0.0, and the call does not change it, so the angles of an artifact with another REF angle load shifted by that angle.
A REF angle that a caller set in `data` before the call stays, and the loaded angles do not follow it.
DC data anchors each island on the subnetwork key of its ABA matrix: the REF bus with the lowest number, which is also the first REF row.
With two REF buses in one island, the second keeps the angle that `data` holds, 0.0 after the build.
An island without a REF row (DC data of a `System` without a REF bus) takes the angles of the artifact as they are.
The voltage magnitudes (`PowerFlowVoltageMagnitude`, else `VoltageMagnitude`) go into the PQ rows.
Only the label of the representative bus of a reduced row sets its voltage.
Voltage datasets may hold buses that the power flow network does not include (a network reduction removed them, or they are isolated or unavailable).
Such a label has no row and is skipped.
The magnitude of a PV or REF bus with a voltage setpoint stays that setpoint, whatever the artifact holds.

A PV or REF bus without a voltage setpoint ([`get_unscheduled_buses`](@ref)) takes its voltage target from the artifact on every call.
Such a bus has no setpoint because of remote regulation, which PowerFlows does not model, or a machine at fixed reactive power.
The call writes its magnitude at every time step into both `bus_magnitude` and `bus_voltage_setpoint`, which the rectangular and mixed solves read, and marks the bus scheduled ([`mark_scheduled!`](@ref)).
For a reduced node, the magnitude is that of its representative bus.
The call then logs one warning with the number of these buses and the first five bus numbers.
A model that gives no magnitude for such a bus, in its magnitude dataset or because it has none, throws an `ArgumentError` that names the bus and its machines.
DC data has no such bus.
When the model has no voltage dataset and `data` has no such bus, the voltages of `data` do not change, except for the NaN reset above.

An AC `data` with LCCs also takes the LCC taps and thyristor angles (`PowerFlowLCCRectifierTap`, ..., `PowerFlowLCCInverterThyristorAngle`).
They are the start state of the solve.
The labels of these datasets must be the LCC names of `data`.
The call leaves the LCC state of `data` unchanged when the model holds none of the four datasets, or `data` is DC or has no LCC.
A model with only some of the four throws an error.

The machine entries `PowerFlowGeneratorReactivePower` (Q) and `PowerFlowGeneratorActivePower` (P) hold one dataset per device type, in per unit on the system base.
The call checks each listed row with these rules, in order:

 1. A device that `sys` does not hold, or marks unavailable, throws an `ArgumentError` that names it.
 2. A device at a bus that the power flow network does not include, or of a type that the power flow takes no such power from (a `SynchronousCondenser` for P, any device for Q in DC data), is skipped.
 3. A Q row at a row whose start type ([`initial_bus_types`](@ref)) is not PV or REF, or a P row at a row whose start type is not REF, is skipped.
    There the power is a target of the solve, not a start value.
 4. A device with a setpoint for that power is skipped: the System value takes precedence over the artifact.
    At a state row that setpoint is a start value, which the solve moves.
 5. Otherwise the listed value is the start value of the device in the injection sum of its row.

A NaN in a value that rule 5 takes throws an `ArgumentError`.
A NaN in a skipped row is ignored.
When the model holds an entry, every device at a state row of that entry without a setpoint for its power needs a row in it.
Else the call throws an `ArgumentError` that names the device, its bus and the entry; for several devices, it gives their number and names at most five of them.
The error applies only to an entry that the model holds.
A model without the entry, such as an artifact with voltages only (POM) or a DC artifact (which holds no Q), loads without that error.
The devices then keep their start value of the build, 0.0.
That power is still a state of the solve, so the solve reaches the same solution from a start farther from it.

The call sums the injections of each row again, with the filters of the data build and each value that rule 5 takes in place of the start value of its device.
That sum replaces the P or Q injection of each row and time step where rule 5 took a value, so the rows where the power is not a state of the solve keep their injections.
It also replaces the whole column of a time step whose P or Q injections hold a NaN (a failed solve leaves them), so that the loaded data solves again.
The other injections of `data` do not change.
The rebuilt sums come from the `System`, not from `data`.
So, at the rows where rule 5 took a value, and in every row of a column that a failed solve left with NaN, they replace the injections that a caller set after the build (from time series, or by POM).

After the load of an artifact of the same case, an AC polar solve starts at its solution when the REF angles of `data` are 0.0, as the build leaves them, and no machine that takes a share of a solved power in [`write_outputs`](@ref) has a setpoint for that power.
The REF angle of the artifact does not matter, since the angles load relative to it.
A machine that keeps its setpoint in the split writes that setpoint as its row, so it does not move the start.
A machine that takes a share and has a setpoint starts from its setpoint, and the solve moves it.

The call does not load or restore bus types.
A PV bus that a solve with `check_reactive_power_limits` changed to PQ stays PQ, and its machines take their Q rows by its start type.

The call reads the `solver_stats` table first.
It throws an error when any step did not converge.
A model of type `\"power_flow\"` that PowerFlows wrote must hold the table, else the call throws an error.
A `\"power_flow\"` model from another producer, such as a parsed case file, carries no convergence claim and needs no table, but a table it holds is checked.
A model of another type (a POM artifact) makes no convergence claim and is not checked.
`allow_unconverged = true` disables this check.
A failed step has `PowerFlowConverged` false and can hold NaN.

When the call loads voltages or LCC state, or changes injections, it sets `get_converged(data)` to false and `get_iterations(data)` to 0 for all steps.
The loaded state has not been solved.

Throw an error for a NaN value that the call takes or that the angles of an island load relative to, a voltage dataset with no value for a row it seeds, a `base_power` that differs from `sys`, a mismatch in the time steps, or `execution != 1` for a model without an execution axis.
Throw an `ArgumentError` for an angle dataset with no value for the REF row of an island, which names its bus.
Throw an `ArgumentError` for a PV or REF bus without a voltage setpoint that the model gives no magnitude for, which names the bus and its machines.
Throw an `ArgumentError` for a machine dataset that is not in per unit on the system base, and for the cases of the rules above.
An error leaves `data` unchanged, its voltage setpoints and scheduled buses included.
Return `data`.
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
    bus_type = get_bus_type(data)
    voltages = Tuple{Matrix{Float64}, Matrix{Float64}, BitMatrix}[]
    _push_bus_voltage!(voltages, bus_axes, get_bus_angles(data), _seeds_angle.(bus_type),
        _island_reference_rows(data), VOLTAGE_ANGLE_ENTRIES, outputs_model, reader,
        model_name, data, sys, execution)
    # A DC build records no bus without a voltage setpoint, so `targets` is empty for DC data.
    targets = _recorded_buses(data)
    if has_output(PowerFlowVoltageMagnitude, data)
        _push_bus_magnitude!(voltages, bus_axes, targets, outputs_model, reader, model_name,
            data, sys, execution)
    end
    lcc_states = _read_lcc_states(outputs_model, reader, model_name, data, execution)
    injections =
        _read_generator_injections(listed, reader, model_name, data, sys, execution)

    reset_nan_voltages!(data)
    for (dest, buffer, writes) in voltages
        for i in eachindex(dest, buffer, writes)
            if writes[i]
                dest[i] = buffer[i]
            end
        end
    end
    for (dest, buffer) in lcc_states
        copyto!(dest, buffer)
    end
    for (dest, buffer, writes) in injections
        dest[writes] .= buffer[writes]
    end
    for bus in targets
        mark_scheduled!(data, bus)
    end
    if !isempty(voltages) || !isempty(lcc_states) || !isempty(injections)
        fill!(get_converged(data), false)
        fill!(get_iterations(data), 0)
    end
    if !isempty(targets)
        @warn _voltage_targets_message(targets, model_name)
    end
    return data
end

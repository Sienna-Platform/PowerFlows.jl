const BUS_INPUT_TYPES = (
    PowerFlowActivePowerInjection,
    PowerFlowReactivePowerInjection,
    PowerFlowActivePowerWithdrawal,
    PowerFlowReactivePowerWithdrawal,
    PowerFlowActivePowerConstantCurrentWithdrawal,
    PowerFlowReactivePowerConstantCurrentWithdrawal,
    PowerFlowActivePowerConstantImpedanceWithdrawal,
    PowerFlowReactivePowerConstantImpedanceWithdrawal,
    PowerFlowHVDCNetPower,
)

const REACTIVE_INPUT_TYPES = filter(_is_reactive, BUS_INPUT_TYPES)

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

_check_no_off_area_loads(::PowerFlowData) = nothing
function _check_no_off_area_loads(data::ACPowerFlowData)
    loads = get_pristine_off_area_loads(get_area_interchange_data(data))
    if !isempty(loads)
        error(
            "The power flow data has $(length(loads)) off-area load records " *
            "(first: \"$(get_off_area_load_name(first(loads)))\"). Bus rows cannot rebuild per-load " *
            "off-area records, so the call cannot load injections. Use `injections = false`.",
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

# The full input array of `T`: every row gets a value, and labels on one row add.
function _read_bus_input(
    ::Type{T},
    bus_axes::BusAxisCache,
    reader::IS.OutputsReader,
    model_name::String,
    data::PowerFlowData,
    sys::PSY.System,
    execution::Int,
) where {T <: PowerFlowBusInputType}
    entry = entry_name(T)
    (values, labels, rows, _, has_row) =
        _read_bus_dataset(bus_axes, reader, model_name, entry, data, sys, execution)
    buffer = zeros(size(output_array(T, data)))
    covered = falses(size(buffer, 1))
    for t in axes(values, 2), (i, row) in enumerate(rows)
        value = values[i, t]
        _check_loaded_value(value, entry, model_name, data, t, labels[i])
        if !has_row[i]
            if !iszero(value)
                error(
                    "Dataset $entry of model $model_name holds the nonzero value $value " *
                    "at time step \"$(get_time_step_map(data)[t])\" for bus \"$(labels[i])\", " *
                    "which has no row in the power flow data (the power flow network does not include it: a " *
                    "network reduction removed it, or it is isolated or unavailable).",
                )
            end
            continue
        end
        buffer[row, t] += value
        covered[row] = true
    end
    if !all(covered)
        bus = bus_axis_labels(data, sys)[findfirst(!, covered)]
        error(
            "Dataset $entry of model $model_name has no value for bus \"$bus\". " *
            "Every bus row of the power flow data needs one.",
        )
    end
    return buffer
end

# Inverse of `_written_bus_array`: data that counts converters as injections also holds their
# power in the active injection row.
_loaded_bus_array!(::Type, buffer::Matrix{Float64}, ::PowerFlowData, ::PSY.System) = buffer

function _loaded_bus_array!(
    ::Type{PowerFlowActivePowerInjection},
    buffer::Matrix{Float64},
    data::PowerFlowData,
    sys::PSY.System,
)
    buffer .+= get_bus_converter_active_power(data)
    return buffer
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

_reactive_guess(
    ::Type{PowerFlowReactivePowerInjection},
    active::Dict{DataType, Matrix{Float64}},
    ::Float64,
) = zero(active[PowerFlowActivePowerInjection])
_reactive_guess(
    ::Type{PowerFlowReactivePowerWithdrawal},
    active::Dict{DataType, Matrix{Float64}},
    tan_angle::Float64,
) = tan_angle .* active[PowerFlowActivePowerWithdrawal]
_reactive_guess(
    ::Type{PowerFlowReactivePowerConstantCurrentWithdrawal},
    active::Dict{DataType, Matrix{Float64}},
    tan_angle::Float64,
) = tan_angle .* active[PowerFlowActivePowerConstantCurrentWithdrawal]
_reactive_guess(
    ::Type{PowerFlowReactivePowerConstantImpedanceWithdrawal},
    active::Dict{DataType, Matrix{Float64}},
    tan_angle::Float64,
) = tan_angle .* active[PowerFlowActivePowerConstantImpedanceWithdrawal]

_check_no_controlled_susceptance(::Nothing) = nothing
function _check_no_controlled_susceptance(set::ControlledDeviceSet)
    if !isempty(set.shunts) || !isempty(set.facts)
        error(
            "The power flow data has $(length(set.shunts)) switched shunts and " *
            "$(length(set.facts)) FACTS devices under discrete control. The per-bus " *
            "reactive constant-impedance row holds their solved susceptance, and the load " *
            "cannot recover it from that row. Use `injections = false`.",
        )
    end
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

# True when `data` needs the reactive rows and the model declares none of them. A model that
# declares only some of them is malformed and throws.
function _guesses_reactive(model::IS.OutputsModel, data::PowerFlowData)
    if !all(T -> has_output(T, data), REACTIVE_INPUT_TYPES)
        return false
    end
    missing_types =
        filter(
            T -> !_has_entry_dataset(model, entry_name(T), PSY.ACBus),
            REACTIVE_INPUT_TYPES,
        )
    if isempty(missing_types)
        return false
    elseif length(missing_types) < length(REACTIVE_INPUT_TYPES)
        error(
            "Model $(IS.get_name(model)) declares some but not all reactive input rows. " *
            "It has no $(join(entry_name.(missing_types), ", ")) dataset on ACBus.",
        )
    end
    return true
end

"""
    load_outputs!(data, source, sys; model = "", execution = 1, injections = true,
        reactive_power_factor = 0.95, allow_unconverged = false)

Load the bus inputs and the start voltages of `data` from an outputs artifact. `source` is the
artifact directory or an `IS.OutputsReader`. `model` names the model to load. With the default
`""`, the artifact must hold exactly one model. The component axes of the model must agree with
`sys` (`IS.validate_components`).

The call finds each dataset by its entry type and its component axis, not by its name. It reads
only a dataset with no qualifiers whose one component axis holds the component type (`ACBus` for
bus rows, `TwoTerminalLCCLine` for LCC state). Throw an error when the model has no such dataset
or more than one for an entry that the call needs. A voltage entry that the model holds only with
qualifiers is an error, not a missing dataset.

The time steps of the model must agree with the time steps of `data`. For a decision model,
`execution` selects the execution, and its horizon steps become the time steps. The call does
not keep the timestamps.

With `injections = true`, the call clears the injection data of `data` and copies the bus input
datasets (`PowerFlowActivePowerInjection`, ..., `PowerFlowHVDCNetPower`) into it. Every input
that `data` uses must be in the model and must give a value for every bus row of `data`. Values
on buses that one reduced row represents add. A bus of the dataset that the power flow network
does not include (a network reduction removed it, or it is isolated or unavailable) has no row. Its
value must be zero. A POM artifact needs the nine per-bus input rows
for this. `PowerFlowHVDCNetPower` holds the generic two-terminal HVDC power only, and the call
copies it into `bus_generic_hvdc_power`. The fixed LCC and VSC power of DC `data`
(`bus_lcc_vsc_power`) does not change.
When `data` counts InterconnectingConverters as injections, the call also adds their power
to `PowerFlowActivePowerInjection`, because the artifact row excludes it.
With `injections = true`, voltage columns of `data` that hold NaN also reset to a flat start
(angle 0, magnitude 1) before the voltage datasets load. With `injections = false`, the
injection arrays do not change and the call loads voltages only.

A DC model writes only the active rows. If `data` needs the reactive rows and the model has none
of them, the call guesses them and logs a warning after the load. Each reactive withdrawal is
its active withdrawal times `tan(acos(reactive_power_factor))`. The reactive injection is zero.
`reactive_power_factor` (default 0.95, lagging) must be in (0, 1]. If the model has some but not
all reactive rows, the call throws an error. If the model has all of them, the call ignores
`reactive_power_factor`. The AC solve can fail on a guessed input.

The voltage angles (`PowerFlowVoltageAngle`, else `VoltageAngle`) go into the non-REF rows. The
voltage magnitudes (`PowerFlowVoltageMagnitude`, else `VoltageMagnitude`) go into the PQ rows.
Only the label of the representative bus of a reduced row sets its voltage. Voltage datasets may
hold buses that the power flow network does not include (a network reduction removed them, or they
are isolated or unavailable). Such a label has no row and is skipped. Input datasets keep their
error for these buses unless the value is zero. When the model has
no voltage dataset, the voltages of `data` do not change, except for the NaN reset above.

An AC `data` with LCCs also takes the LCC taps and thyristor angles (`PowerFlowLCCRectifierTap`,
..., `PowerFlowLCCInverterThyristorAngle`), whatever `injections` is. They are the start state of
the solve. The labels of these datasets must be the LCC names of `data`. The call leaves the LCC
state of `data` unchanged when the model holds none of the four datasets, or `data` is DC or has no
LCC. A model with only some of the four throws an error.

The call does not load or restore bus types. A PV bus that a solve with
`check_reactive_power_limits` changed to PQ stays PQ.

The call reads the `solver_stats` table first. It throws an error when any step did not converge.
A model of type `\"power_flow\"` that PowerFlows wrote must hold the table, else the call throws an
error. A `\"power_flow\"` model from another producer, such as a parsed case file, carries no
convergence claim and needs no table, but a table it holds is checked. A model of another type (a
POM artifact) makes no convergence claim and is not checked. `allow_unconverged = true`
disables this check. A failed step has
`PowerFlowConverged` false and can hold NaN.

With `injections = true`, the call throws an error when `data` has switched shunts or FACTS
devices under discrete control. The reactive constant-impedance row holds their solved
susceptance, and the load cannot recover it from the per-bus row.

When the call changes injections, voltages or LCC state, it sets `get_converged(data)` to false
and `get_iterations(data)` to 0 for all steps. The loaded state has not been solved.

Throw an error for a NaN value, a missing input dataset, a missing row, a bus
that no row covers, a voltage dataset with no value for a row it seeds, a `base_power` that differs
from `sys`, off-area load records in `data` with `injections = true`, a `reactive_power_factor` outside (0, 1], a mismatch in the time steps, or
`execution != 1` for a model without an execution axis. An error leaves `data` unchanged. Return `data`.
"""
function load_outputs!(
    data::PowerFlowData,
    source::AbstractString,
    sys::PSY.System;
    model::String = "",
    execution::Int = 1,
    injections::Bool = true,
    reactive_power_factor::Real = 0.95,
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
        injections = injections,
        reactive_power_factor = reactive_power_factor,
        allow_unconverged = allow_unconverged,
    )
end

function load_outputs!(
    data::PowerFlowData,
    reader::IS.OutputsReader,
    sys::PSY.System;
    model::String = "",
    execution::Int = 1,
    injections::Bool = true,
    reactive_power_factor::Real = 0.95,
    allow_unconverged::Bool = false,
)
    reactive_power_factor = Float64(reactive_power_factor)
    if !(0.0 < reactive_power_factor <= 1.0)
        throw(
            ArgumentError(
                "reactive_power_factor must be in (0, 1], got $reactive_power_factor.",
            ),
        )
    end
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
    inputs = Pair{Matrix{Float64}, Matrix{Float64}}[]
    guess = false
    if injections
        _check_no_off_area_loads(data)
        _check_no_controlled_susceptance(get_controlled_devices(data))
        guess = _guesses_reactive(outputs_model, data)
        tan_angle = tan(acos(reactive_power_factor))
        active = Dict{DataType, Matrix{Float64}}()
        for T in BUS_INPUT_TYPES
            if !has_output(T, data)
                continue
            end
            if guess && _is_reactive(T)
                buffer = _reactive_guess(T, active, tan_angle)
            else
                buffer = _read_bus_input(
                    T, bus_axes, reader, model_name, data, sys, execution)
                active[T] = buffer
            end
            push!(inputs, output_array(T, data) => _loaded_bus_array!(T, buffer, data, sys))
        end
    end
    voltages = Tuple{Matrix{Float64}, Matrix{Float64}, Matrix{Int}}[]
    _push_bus_voltage!(voltages, bus_axes, get_bus_angles(data), _seeds_angle,
        VOLTAGE_ANGLE_ENTRIES, outputs_model, reader, model_name, data, sys, execution)
    if has_output(PowerFlowVoltageMagnitude, data)
        _push_bus_voltage!(voltages, bus_axes, get_bus_magnitude(data), _seeds_magnitude,
            VOLTAGE_MAGNITUDE_ENTRIES, outputs_model, reader, model_name, data, sys,
            execution)
    end
    lcc_states = _read_lcc_states(outputs_model, reader, model_name, data, execution)

    if injections
        converter_power = copy(get_bus_converter_active_power(data))
        clear_injection_data!(data)
        copyto!(get_bus_converter_active_power(data), converter_power)
        for (dest, buffer) in inputs
            copyto!(dest, buffer)
        end
        # The DC solve reads only constant power, so fold the ZIP rows as the data build does.
        handle_zip_loads!(data, get_pf(data))
    end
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
    if injections || !isempty(voltages) || !isempty(lcc_states)
        fill!(get_converged(data), false)
        fill!(get_iterations(data), 0)
    end
    if injections && guess
        @warn "Model $model_name has no reactive power rows. The reactive values are a " *
              "guess: reactive withdrawals use power factor $reactive_power_factor, " *
              "reactive injections are zero."
    end
    return data
end

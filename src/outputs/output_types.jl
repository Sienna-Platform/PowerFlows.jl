"""
Supertype of the dataset types of an outputs artifact. Each concrete type is one dataset entry,
named by `entry_name`. The methods on the type give its descriptor and its values:

  - `quantity_kind`: the quantity kind of the dataset, for example `"ActivePower"`.
  - `output_unit_system`: the unit system of the stored values (SU, CU, or NU).
  - `natural_units`: the unit of an NU dataset, for example `"rad"`; empty otherwise.
  - `output_dtype`: the stored element type, `"f64"` or `"bool"`.
  - `has_output`: true when the `PowerFlowData` holds the values of the type.
  - `output_array`: the values in `PowerFlowData` (bus types) or in `BranchFlowRows`
    (branch types).
  - `axis_subset`: for a generator type, the subset of its component axis, which names the
    axis `<device type>__<subset>`, as the file parser names it.

The subgroups set the axes: [`PowerFlowBusOutputType`](@ref) (time × bus),
[`PowerFlowBranchOutputType`](@ref) (time × branch, with a winding axis for a three-winding transformer),
[`PowerFlowLCCOutputType`](@ref) (time × LCC),
[`PowerFlowConverterOutputType`](@ref) (time × converter),
[`PowerFlowGeneratorOutputType`](@ref) (time × device, one dataset per device type), and
[`PowerFlowStepOutputType`](@ref) (time only).
"""
abstract type PowerFlowOutputType end

"""
Outputs with one value per bus and time step.
"""
abstract type PowerFlowBusOutputType <: PowerFlowOutputType end

"""
The part of the load that the low-voltage load model removes. The artifact holds these datasets
only when a converged time step has a reduction.
"""
abstract type PowerFlowLoadReductionOutputType <: PowerFlowBusOutputType end

"""
Outputs with one value per branch and time step. A `ThreeWindingTransformer` has one dataset
with a `winding` axis (primary, secondary, tertiary).
"""
abstract type PowerFlowBranchOutputType <: PowerFlowOutputType end

"""
Outputs with one value per `TwoTerminalLCCLine` and time step: the LCC taps and thyristor
angles, which are state variables of the AC solve, and the origin of the DC voltage.
`load_outputs!` reads them back as the start state of the solve.
"""
abstract type PowerFlowLCCOutputType <: PowerFlowOutputType end

"""
Outputs with one value per converter of the DC network and time step: the converter states of
the AC solve. `load_outputs!` reads them back as the start state of the solve.
"""
abstract type PowerFlowConverterOutputType <: PowerFlowOutputType end

"""
Outputs with one value per device and time step: the power of the machines that
[`generator_output_rows`](@ref) lists, with one dataset per device type.
"""
abstract type PowerFlowGeneratorOutputType <: PowerFlowOutputType end

"""
Outputs with one value per time step.
"""
abstract type PowerFlowStepOutputType <: PowerFlowOutputType end

struct PowerFlowVoltageMagnitude <: PowerFlowBusOutputType end
struct PowerFlowVoltageAngle <: PowerFlowBusOutputType end
struct PowerFlowLossFactors <: PowerFlowBusOutputType end
struct PowerFlowVoltageStabilityFactors <: PowerFlowBusOutputType end
"""
Active power that the load of each bus draws at the solved voltage, per unit on the system base.
A positive value is a withdrawal. It includes each withdrawal that the data holds: the ZIP loads,
the switched admittances and their change under device control, and other fixed withdrawals. It
applies the reduction of the low-voltage load model. It does not include a fixed admittance. AC
data only. A time step whose solve failed holds NaN.
"""
struct PowerFlowLoadActivePower <: PowerFlowBusOutputType end
"""
Reactive counterpart of [`PowerFlowLoadActivePower`](@ref). It also includes the reactive power of
a locked FACTS device, with the sign of a withdrawal.
"""
struct PowerFlowLoadReactivePower <: PowerFlowBusOutputType end
"""
Active power that the low-voltage load model removes from the load of each bus at the solved
voltage, per unit on the system base. A positive value is a reduction: the nominal load is
[`PowerFlowLoadActivePower`](@ref) plus this value. A time step whose solve failed holds NaN.
"""
struct PowerFlowLoadActivePowerReduction <: PowerFlowLoadReductionOutputType end
"""
Reactive counterpart of [`PowerFlowLoadActivePowerReduction`](@ref).
"""
struct PowerFlowLoadReactivePowerReduction <: PowerFlowLoadReductionOutputType end

struct PowerFlowBranchActivePowerFromTo <: PowerFlowBranchOutputType end
struct PowerFlowBranchActivePowerToFrom <: PowerFlowBranchOutputType end
struct PowerFlowBranchActivePowerLoss <: PowerFlowBranchOutputType end
struct PowerFlowBranchReactivePowerFromTo <: PowerFlowBranchOutputType end
struct PowerFlowBranchReactivePowerToFrom <: PowerFlowBranchOutputType end

"Internal ratio `tap_base / TAP` of the rectifier transformer of each LCC (`get_lcc_rectifier_tap`).
The results tables give the tap setting `TAP`."
struct PowerFlowLCCRectifierTap <: PowerFlowLCCOutputType end
"Internal ratio `tap_base / TAP` of the inverter transformer of each LCC (`get_lcc_inverter_tap`).
The results tables give the tap setting `TAP`."
struct PowerFlowLCCInverterTap <: PowerFlowLCCOutputType end
"Setting of each device that the solve controls: the ratio or the angle (rad) of a transformer
circuit, or the susceptance (per unit) of a shunt or FACTS device. `load_outputs!` reads it back as
the start of the next solve."
struct PowerFlowControlSetting <: PowerFlowOutputType end

"Rectifier thyristor angle of each LCC (`get_lcc_rectifier_thyristor_angle`), in radians."
struct PowerFlowLCCRectifierThyristorAngle <: PowerFlowLCCOutputType end
"Inverter thyristor angle of each LCC (`get_lcc_inverter_thyristor_angle`), in radians."
struct PowerFlowLCCInverterThyristorAngle <: PowerFlowLCCOutputType end
"`false` when a converter limit gave the DC voltage of an LCC with current, else `true`. The converter
states alone do not tell it when the order or the data of the line change."
struct PowerFlowLCCAtSchedule <: PowerFlowLCCOutputType end

"Active power that each converter injects at its AC bus, per unit on the system base."
struct PowerFlowConverterActivePower <: PowerFlowConverterOutputType end
"Reactive power that each converter injects at its AC bus, per unit on the system base."
struct PowerFlowConverterReactivePower <: PowerFlowConverterOutputType end
"Voltage of the DC node of each converter, per unit on the DC base voltage."
struct PowerFlowConverterDCVoltage <: PowerFlowConverterOutputType end

"Active power of each machine that [`generator_output_rows`](@ref) lists, per unit on the system base."
struct PowerFlowGeneratorActivePower <: PowerFlowGeneratorOutputType end
"Reactive power of each machine that [`generator_output_rows`](@ref) lists, per unit on the system base."
struct PowerFlowGeneratorReactivePower <: PowerFlowGeneratorOutputType end

struct PowerFlowConverged <: PowerFlowStepOutputType end

entry_name(::Type{T}) where {T <: PowerFlowOutputType} = string(nameof(T))

natural_units(::Type{<:PowerFlowOutputType}) = ""
output_dtype(::Type{<:PowerFlowOutputType}) = "f64"
output_dtype(::Type{PowerFlowConverged}) = "bool"
output_dtype(::Type{PowerFlowLCCAtSchedule}) = "bool"

quantity_kind(::Type{PowerFlowVoltageMagnitude}) = "Voltage"
quantity_kind(::Type{PowerFlowVoltageAngle}) = "Angle"
quantity_kind(::Type{PowerFlowLoadActivePower}) = "ActivePower"
quantity_kind(::Type{PowerFlowLoadReactivePower}) = "ReactivePower"
quantity_kind(::Type{PowerFlowLoadActivePowerReduction}) = "ActivePower"
quantity_kind(::Type{PowerFlowLoadReactivePowerReduction}) = "ReactivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerFromTo}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerToFrom}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerLoss}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchReactivePowerFromTo}) = "ReactivePower"
quantity_kind(::Type{PowerFlowBranchReactivePowerToFrom}) = "ReactivePower"
quantity_kind(::Type{PowerFlowLossFactors}) = "Fraction"
quantity_kind(::Type{PowerFlowVoltageStabilityFactors}) = "Fraction"
quantity_kind(::Type{PowerFlowLCCRectifierTap}) = "Dimensionless"
quantity_kind(::Type{PowerFlowLCCInverterTap}) = "Dimensionless"
quantity_kind(::Type{PowerFlowLCCRectifierThyristorAngle}) = "Angle"
quantity_kind(::Type{PowerFlowLCCInverterThyristorAngle}) = "Angle"
quantity_kind(::Type{PowerFlowLCCAtSchedule}) = "Dimensionless"
quantity_kind(::Type{PowerFlowConverterActivePower}) = "ActivePower"
quantity_kind(::Type{PowerFlowConverterReactivePower}) = "ReactivePower"
quantity_kind(::Type{PowerFlowConverterDCVoltage}) = "Voltage"
quantity_kind(::Type{PowerFlowGeneratorActivePower}) = "ActivePower"
quantity_kind(::Type{PowerFlowGeneratorReactivePower}) = "ReactivePower"
quantity_kind(::Type{PowerFlowConverged}) = "Dimensionless"
quantity_kind(::Type{PowerFlowControlSetting}) = "Dimensionless"

output_unit_system(::Type{<:PowerFlowBranchOutputType}) = IS.SU
output_unit_system(::Type{<:PowerFlowGeneratorOutputType}) = IS.SU
output_unit_system(::Type{<:PowerFlowConverterOutputType}) = IS.SU
output_unit_system(::Type{PowerFlowConverterDCVoltage}) = IS.CU
output_unit_system(::Type{PowerFlowLoadActivePower}) = IS.SU
output_unit_system(::Type{PowerFlowLoadReactivePower}) = IS.SU
output_unit_system(::Type{<:PowerFlowLoadReductionOutputType}) = IS.SU
output_unit_system(::Type{PowerFlowVoltageMagnitude}) = IS.CU
output_unit_system(::Type{PowerFlowVoltageAngle}) = IS.NU
output_unit_system(::Type{PowerFlowLossFactors}) = IS.NU
output_unit_system(::Type{PowerFlowVoltageStabilityFactors}) = IS.NU
output_unit_system(::Type{PowerFlowConverged}) = IS.NU
output_unit_system(::Type{PowerFlowControlSetting}) = IS.NU
output_unit_system(::Type{<:PowerFlowLCCOutputType}) = IS.NU

natural_units(::Type{PowerFlowVoltageAngle}) = "rad"
natural_units(::Type{PowerFlowLossFactors}) = "1"
natural_units(::Type{PowerFlowVoltageStabilityFactors}) = "1"
natural_units(::Type{PowerFlowConverged}) = "1"
natural_units(::Type{PowerFlowControlSetting}) = "1"
natural_units(::Type{PowerFlowLCCRectifierTap}) = "1"
natural_units(::Type{PowerFlowLCCInverterTap}) = "1"
natural_units(::Type{PowerFlowLCCRectifierThyristorAngle}) = "rad"
natural_units(::Type{PowerFlowLCCInverterThyristorAngle}) = "rad"
natural_units(::Type{PowerFlowLCCAtSchedule}) = "1"

output_array(::Type{PowerFlowVoltageMagnitude}, data::PowerFlowData) =
    get_bus_magnitude(data)
output_array(::Type{PowerFlowVoltageAngle}, data::PowerFlowData) = get_bus_angles(data)
output_array(::Type{PowerFlowLoadActivePower}, data::ACPowerFlowData) =
    first(_bus_load_powers(data))
output_array(::Type{PowerFlowLoadReactivePower}, data::ACPowerFlowData) =
    last(_bus_load_powers(data))

output_array(::Type{PowerFlowControlSetting}, data::ACPowerFlowData) = data.inner_control.u

# The labels of the `controlled_device` axis. A name is unique for its component type only. A circuit
# also has its actuator, because its setting is a ratio or an angle.
_setting_label(d::ControlledBranch) =
    "$(nameof(d.transformer_type))__$(d.device_name)__$(d.circuit_index)__$(control_actuator(d))"
_setting_label(d::ControlledSwitchedShunt) = "SwitchedAdmittance__$(d.name)"
_setting_label(d::ControlledFACTS) = "FACTSControlDevice__$(d.name)"
function _setting_labels(data::ACPowerFlowData)::Vector{String}
    set = data.inner_control
    return String[
        _with_row_device(_setting_label, data.controlled_devices, set.offsets, k) for
        k in eachindex(set.rows)
    ]
end

# `(P, Q)` load matrices, bus × time step.
function _bus_load_powers(data::ACPowerFlowData)
    P = similar(get_bus_magnitude(data))
    Q = similar(P)
    for t in axes(P, 2)
        P[:, t], Q[:, t] = _bus_load_powers(data, t)
    end
    return P, Q
end
output_array(::Type{PowerFlowLoadActivePowerReduction}, data::ACPowerFlowData) =
    first(_load_reductions(data))
output_array(::Type{PowerFlowLoadReactivePowerReduction}, data::ACPowerFlowData) =
    last(_load_reductions(data))

# `(δP, δQ)` matrices, bus × time step. A time step without a converged solve holds NaN.
function _load_reductions(data::ACPowerFlowData)
    δP = fill(NaN, size(get_bus_magnitude(data)))
    δQ = copy(δP)
    for t in axes(δP, 2)
        get_converged(data)[t] || continue
        cuts = _load_cuts(data, t)
        δP[:, t] .= first.(cuts)
        δQ[:, t] .= last.(cuts)
    end
    return δP, δQ
end

output_array(::Type{PowerFlowConverterActivePower}, data::PowerFlowData) =
    get_dc_network(data).p_c
output_array(::Type{PowerFlowConverterReactivePower}, data::PowerFlowData) =
    get_dc_network(data).q_c
function output_array(::Type{PowerFlowConverterDCVoltage}, data::PowerFlowData)
    dcn = get_dc_network(data)
    return dcn.node_vdc[dcn.converter_dc_node_ix, :]
end
output_array(::Type{PowerFlowLCCRectifierTap}, data::PowerFlowData) =
    get_lcc_rectifier_tap(data)
output_array(::Type{PowerFlowLCCInverterTap}, data::PowerFlowData) =
    get_lcc_inverter_tap(data)
output_array(::Type{PowerFlowLCCRectifierThyristorAngle}, data::PowerFlowData) =
    get_lcc_rectifier_thyristor_angle(data)
output_array(::Type{PowerFlowLCCInverterThyristorAngle}, data::PowerFlowData) =
    get_lcc_inverter_thyristor_angle(data)
output_array(::Type{PowerFlowLCCAtSchedule}, data::ACPowerFlowData) = _lcc_at_schedule(data)
output_array(T::Type{PowerFlowLossFactors}, data::PowerFlowData) =
    _stored_matrix(T, get_loss_factors(data))
output_array(T::Type{PowerFlowVoltageStabilityFactors}, data::PowerFlowData) =
    _stored_matrix(T, get_voltage_stability_factors(data))

_stored_matrix(::Type, factors::Matrix{Float64}) = factors
function _stored_matrix(T::Type, ::Nothing)
    error(
        "$(entry_name(T)) was not computed; enable it on the power flow formulation " *
        "(calculate_loss_factors or calculate_voltage_stability_factors).",
    )
end

_is_stored(::AbstractMatrix{Float64}) = true
_is_stored(::Nothing) = false

_holds_values(::Type{<:PowerFlowOutputType}, ::PowerFlowData) = true
_holds_values(::Type{PowerFlowLossFactors}, data::PowerFlowData) =
    _is_stored(get_loss_factors(data))
_holds_values(::Type{PowerFlowVoltageStabilityFactors}, data::PowerFlowData) =
    _is_stored(get_voltage_stability_factors(data))
# A DC solve has no load model. A NaN of a failed step does not count as a reduction.
_holds_values(::Type{<:PowerFlowLoadReductionOutputType}, ::PowerFlowData) = false
function _holds_values(
    ::Type{<:PowerFlowLoadReductionOutputType}, data::ACPowerFlowData,
)
    return any(
        _has_load_cut(data, t)
        for t in axes(data.bus_magnitude, 2) if get_converged(data)[t]
    )
end
_holds_values(::Type{PowerFlowControlSetting}, ::PowerFlowData) = false
_holds_values(::Type{PowerFlowControlSetting}, data::ACPowerFlowData) =
    _has_control_rows(data)
_holds_values(::Type{<:PowerFlowConverterOutputType}, data::PowerFlowData) =
    has_dc_network(get_dc_network(data))
_holds_values(::Type{<:PowerFlowLCCOutputType}, data::PowerFlowData) =
    get_lcc_count(data) > 0

# A DC power flow has no reactive power, a fixed voltage magnitude and no LCC solve state (taps
# and thyristor angles).
_needs_ac(::Type{<:PowerFlowOutputType}) = false
_needs_ac(::Type{PowerFlowVoltageMagnitude}) = true
_needs_ac(::Type{PowerFlowControlSetting}) = true
_needs_ac(::Type{PowerFlowLoadActivePower}) = true
_needs_ac(::Type{PowerFlowLoadReactivePower}) = true
_needs_ac(::Type{<:PowerFlowLoadReductionOutputType}) = true
_needs_ac(::Type{PowerFlowBranchReactivePowerFromTo}) = true
_needs_ac(::Type{PowerFlowBranchReactivePowerToFrom}) = true
_needs_ac(::Type{PowerFlowGeneratorReactivePower}) = true
_needs_ac(::Type{<:PowerFlowLCCOutputType}) = true
_needs_ac(::Type{<:PowerFlowConverterOutputType}) = true

has_output(::Type{T}, data::PowerFlowData) where {T <: PowerFlowOutputType} =
    _holds_values(T, data) && (considers_reactive_power(get_pf(data)) || !_needs_ac(T))

axis_subset(::Type{PowerFlowGeneratorActivePower}) = "active_power"
axis_subset(::Type{PowerFlowGeneratorReactivePower}) = "reactive_power"

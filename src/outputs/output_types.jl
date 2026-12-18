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

The subgroups set the axes: [`PowerFlowBusOutputType`](@ref) (time × bus),
[`PowerFlowBusInputType`](@ref) (the bus inputs that `load_outputs!` reads back),
[`PowerFlowBranchOutputType`](@ref) (time × branch, with a winding axis for a three-winding transformer),
[`PowerFlowLCCOutputType`](@ref) (time × LCC), and
[`PowerFlowStepOutputType`](@ref) (time only).
"""
abstract type PowerFlowOutputType end

"""
Outputs with one value per bus and time step.
"""
abstract type PowerFlowBusOutputType <: PowerFlowOutputType end

"""
Bus outputs that are also power flow inputs. `load_outputs!` copies them into the injection
data of a `PowerFlowData`.
"""
abstract type PowerFlowBusInputType <: PowerFlowBusOutputType end

"""
Outputs with one value per branch and time step. A `ThreeWindingTransformer` has one dataset
with a `winding` axis (primary, secondary, tertiary).
"""
abstract type PowerFlowBranchOutputType <: PowerFlowOutputType end

"""
Outputs with one value per `TwoTerminalLCCLine` and time step: the LCC taps and thyristor
angles, which are state variables of the AC solve. `load_outputs!` reads them back as the start
state of the solve.
"""
abstract type PowerFlowLCCOutputType <: PowerFlowOutputType end

"""
Outputs with one value per time step.
"""
abstract type PowerFlowStepOutputType <: PowerFlowOutputType end

struct PowerFlowVoltageMagnitude <: PowerFlowBusOutputType end
struct PowerFlowVoltageAngle <: PowerFlowBusOutputType end
struct PowerFlowActivePowerInjection <: PowerFlowBusInputType end
struct PowerFlowReactivePowerInjection <: PowerFlowBusInputType end
struct PowerFlowActivePowerWithdrawal <: PowerFlowBusInputType end
struct PowerFlowReactivePowerWithdrawal <: PowerFlowBusInputType end
struct PowerFlowActivePowerConstantCurrentWithdrawal <: PowerFlowBusInputType end
struct PowerFlowReactivePowerConstantCurrentWithdrawal <: PowerFlowBusInputType end
struct PowerFlowActivePowerConstantImpedanceWithdrawal <: PowerFlowBusInputType end
struct PowerFlowReactivePowerConstantImpedanceWithdrawal <: PowerFlowBusInputType end
struct PowerFlowHVDCNetPower <: PowerFlowBusInputType end
struct PowerFlowLossFactors <: PowerFlowBusOutputType end
struct PowerFlowVoltageStabilityFactors <: PowerFlowBusOutputType end

struct PowerFlowBranchActivePowerFromTo <: PowerFlowBranchOutputType end
struct PowerFlowBranchActivePowerToFrom <: PowerFlowBranchOutputType end
struct PowerFlowBranchActivePowerLoss <: PowerFlowBranchOutputType end
struct PowerFlowBranchReactivePowerFromTo <: PowerFlowBranchOutputType end
struct PowerFlowBranchReactivePowerToFrom <: PowerFlowBranchOutputType end

"Rectifier transformer tap of each LCC (`get_lcc_rectifier_tap`), dimensionless."
struct PowerFlowLCCRectifierTap <: PowerFlowLCCOutputType end
"Inverter transformer tap of each LCC (`get_lcc_inverter_tap`), dimensionless."
struct PowerFlowLCCInverterTap <: PowerFlowLCCOutputType end
"Rectifier thyristor angle of each LCC (`get_lcc_rectifier_thyristor_angle`), in radians."
struct PowerFlowLCCRectifierThyristorAngle <: PowerFlowLCCOutputType end
"Inverter thyristor angle of each LCC (`get_lcc_inverter_thyristor_angle`), in radians."
struct PowerFlowLCCInverterThyristorAngle <: PowerFlowLCCOutputType end

struct PowerFlowConverged <: PowerFlowStepOutputType end

entry_name(::Type{T}) where {T <: PowerFlowOutputType} = string(nameof(T))

natural_units(::Type{<:PowerFlowOutputType}) = ""
output_dtype(::Type{<:PowerFlowOutputType}) = "f64"
output_dtype(::Type{PowerFlowConverged}) = "bool"

quantity_kind(::Type{PowerFlowVoltageMagnitude}) = "Voltage"
quantity_kind(::Type{PowerFlowVoltageAngle}) = "Angle"
quantity_kind(::Type{PowerFlowActivePowerInjection}) = "ActivePower"
quantity_kind(::Type{PowerFlowActivePowerWithdrawal}) = "ActivePower"
quantity_kind(::Type{PowerFlowActivePowerConstantCurrentWithdrawal}) = "ActivePower"
quantity_kind(::Type{PowerFlowActivePowerConstantImpedanceWithdrawal}) = "ActivePower"
quantity_kind(::Type{PowerFlowHVDCNetPower}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerFromTo}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerToFrom}) = "ActivePower"
quantity_kind(::Type{PowerFlowBranchActivePowerLoss}) = "ActivePower"
quantity_kind(::Type{PowerFlowReactivePowerInjection}) = "ReactivePower"
quantity_kind(::Type{PowerFlowReactivePowerWithdrawal}) = "ReactivePower"
quantity_kind(::Type{PowerFlowReactivePowerConstantCurrentWithdrawal}) = "ReactivePower"
quantity_kind(::Type{PowerFlowReactivePowerConstantImpedanceWithdrawal}) = "ReactivePower"
quantity_kind(::Type{PowerFlowBranchReactivePowerFromTo}) = "ReactivePower"
quantity_kind(::Type{PowerFlowBranchReactivePowerToFrom}) = "ReactivePower"
quantity_kind(::Type{PowerFlowLossFactors}) = "Fraction"
quantity_kind(::Type{PowerFlowVoltageStabilityFactors}) = "Fraction"
quantity_kind(::Type{PowerFlowLCCRectifierTap}) = "Dimensionless"
quantity_kind(::Type{PowerFlowLCCInverterTap}) = "Dimensionless"
quantity_kind(::Type{PowerFlowLCCRectifierThyristorAngle}) = "Angle"
quantity_kind(::Type{PowerFlowLCCInverterThyristorAngle}) = "Angle"
quantity_kind(::Type{PowerFlowConverged}) = "Dimensionless"

output_unit_system(::Type{<:PowerFlowBusInputType}) = IS.SU
output_unit_system(::Type{<:PowerFlowBranchOutputType}) = IS.SU
output_unit_system(::Type{PowerFlowVoltageMagnitude}) = IS.CU
output_unit_system(::Type{PowerFlowVoltageAngle}) = IS.NU
output_unit_system(::Type{PowerFlowLossFactors}) = IS.NU
output_unit_system(::Type{PowerFlowVoltageStabilityFactors}) = IS.NU
output_unit_system(::Type{PowerFlowConverged}) = IS.NU
output_unit_system(::Type{<:PowerFlowLCCOutputType}) = IS.NU

natural_units(::Type{PowerFlowVoltageAngle}) = "rad"
natural_units(::Type{PowerFlowLossFactors}) = "1"
natural_units(::Type{PowerFlowVoltageStabilityFactors}) = "1"
natural_units(::Type{PowerFlowConverged}) = "1"
natural_units(::Type{PowerFlowLCCRectifierTap}) = "1"
natural_units(::Type{PowerFlowLCCInverterTap}) = "1"
natural_units(::Type{PowerFlowLCCRectifierThyristorAngle}) = "rad"
natural_units(::Type{PowerFlowLCCInverterThyristorAngle}) = "rad"

output_array(::Type{PowerFlowVoltageMagnitude}, data::PowerFlowData) =
    get_bus_magnitude(data)
output_array(::Type{PowerFlowVoltageAngle}, data::PowerFlowData) = get_bus_angles(data)
output_array(::Type{PowerFlowActivePowerInjection}, data::PowerFlowData) =
    get_bus_active_power_injections(data)
output_array(::Type{PowerFlowReactivePowerInjection}, data::PowerFlowData) =
    get_bus_reactive_power_injections(data)
output_array(::Type{PowerFlowActivePowerWithdrawal}, data::PowerFlowData) =
    get_bus_active_power_withdrawals(data)
output_array(::Type{PowerFlowReactivePowerWithdrawal}, data::PowerFlowData) =
    get_bus_reactive_power_withdrawals(data)
output_array(::Type{PowerFlowActivePowerConstantCurrentWithdrawal}, data::PowerFlowData) =
    get_bus_active_power_constant_current_withdrawals(data)
output_array(::Type{PowerFlowReactivePowerConstantCurrentWithdrawal}, data::PowerFlowData) =
    get_bus_reactive_power_constant_current_withdrawals(data)
output_array(::Type{PowerFlowActivePowerConstantImpedanceWithdrawal}, data::PowerFlowData) =
    get_bus_active_power_constant_impedance_withdrawals(data)
output_array(
    ::Type{PowerFlowReactivePowerConstantImpedanceWithdrawal},
    data::PowerFlowData,
) = get_bus_reactive_power_constant_impedance_withdrawals(data)
output_array(::Type{PowerFlowHVDCNetPower}, data::PowerFlowData) =
    get_bus_generic_hvdc_power(data)
output_array(::Type{PowerFlowLCCRectifierTap}, data::PowerFlowData) =
    get_lcc_rectifier_tap(data)
output_array(::Type{PowerFlowLCCInverterTap}, data::PowerFlowData) =
    get_lcc_inverter_tap(data)
output_array(::Type{PowerFlowLCCRectifierThyristorAngle}, data::PowerFlowData) =
    get_lcc_rectifier_thyristor_angle(data)
output_array(::Type{PowerFlowLCCInverterThyristorAngle}, data::PowerFlowData) =
    get_lcc_inverter_thyristor_angle(data)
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

has_output(::Type{<:PowerFlowOutputType}, data::PowerFlowData) = true
has_output(::Type{PowerFlowLossFactors}, data::PowerFlowData) =
    _is_stored(get_loss_factors(data))
has_output(::Type{PowerFlowVoltageStabilityFactors}, data::PowerFlowData) =
    _is_stored(get_voltage_stability_factors(data))

# The LCC taps and thyristor angles are AC solve state.
has_output(::Type{<:PowerFlowLCCOutputType}, data::PowerFlowData{<:AbstractACPowerFlow}) =
    get_lcc_count(data) > 0
has_output(::Type{<:PowerFlowLCCOutputType}, ::PowerFlowData{<:AbstractDCPowerFlow}) =
    false

_is_reactive(::Type{<:PowerFlowOutputType}) = false
_is_reactive(::Type{PowerFlowReactivePowerInjection}) = true
_is_reactive(::Type{PowerFlowReactivePowerWithdrawal}) = true
_is_reactive(::Type{PowerFlowReactivePowerConstantCurrentWithdrawal}) = true
_is_reactive(::Type{PowerFlowReactivePowerConstantImpedanceWithdrawal}) = true
_is_reactive(::Type{PowerFlowBranchReactivePowerFromTo}) = true
_is_reactive(::Type{PowerFlowBranchReactivePowerToFrom}) = true

# A DC power flow has no reactive power and a fixed voltage magnitude.
has_output(::Type{PowerFlowVoltageMagnitude}, ::PowerFlowData{<:AbstractDCPowerFlow}) =
    false
has_output(
    ::Type{T},
    ::PowerFlowData{<:AbstractDCPowerFlow},
) where {T <: Union{PowerFlowBusInputType, PowerFlowBranchOutputType}} = !_is_reactive(T)

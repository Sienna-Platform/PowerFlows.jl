"Selects how the AC solve treats controllable devices (taps, phase shifters, shunts, FACTS)."
abstract type DeviceControlMode end

"Devices stay at their data settings."
struct LockedControl <: DeviceControlMode end

"All devices are continuous. No discrete stage runs."
struct ContinuousControl <: DeviceControlMode end

"A continuous solve runs first, then a discrete stage."
struct DiscreteControl <: DeviceControlMode end

abstract type InnerControlKernel end
struct SmoothedBoxMCP <: InnerControlKernel end
struct SemismoothBoxMCP <: InnerControlKernel end
struct ActiveSetControl <: InnerControlKernel end

@enum ControlRowMode AT_MIN REG_LO HOLD_DB REG_HI AT_MAX

_controls_devices(::LockedControl) = false
_controls_devices(::DeviceControlMode) = true

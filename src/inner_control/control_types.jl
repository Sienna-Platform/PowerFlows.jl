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

"""Selects the target of a controlled value that starts out of its deadband."""
abstract type BandTarget end

"""Hold the device in the band and regulate to the nearest band edge. The default."""
struct BandEdge <: BandTarget end

"""Hold the device while the value is in the band. After the value leaves the band, regulate to
the band midpoint. The result depends on the solve history: a device that latched stays on the
midpoint until the solve ends."""
struct BandMidpoint <: BandTarget end

_controls_devices(::LockedControl) = false
_controls_devices(::DeviceControlMode) = true

"""Reporting family of a controlled device. Branch devices report the PSY object that actually
carries the control — the `TransformerCircuit` — not the owning transformer, so a 2W and a 3W
winding land in the same family."""
control_family(::ControlledBranch) = "TransformerCircuit"
control_family(::ControlledSwitchedShunt) = "SwitchedAdmittance"
control_family(::ControlledFACTS) = "FACTSControlDevice"

"""Quantity that a controlled device moves: the unit of its limits, `initial` and `final`
results. `"TapRatio"` is a ratio, `"PhaseAngle"` is in radians, `"Susceptance"` is in p.u. on
the system base."""
control_actuator(::ControlledBranch{TapRatio}) = "TapRatio"
control_actuator(::ControlledBranch{PhaseAngle}) = "PhaseAngle"
control_actuator(::AbstractShuntControl) = "Susceptance"

# Owning-component address, reported so a tap row resolves to its circuit for either arity
# (`PSY.get_circuits(device_name)[circuit_index]`). Families with no sub-component address
# report `missing` rather than a fabricated index.
_report_device_name(d::ControlledBranch) = d.device_name
_report_device_name(::ControlledSwitchedShunt) = missing
_report_device_name(::ControlledFACTS) = missing

_report_circuit_index(d::ControlledBranch) = d.circuit_index
_report_circuit_index(::ControlledSwitchedShunt) = missing
_report_circuit_index(::ControlledFACTS) = missing

"""
    get_controlled_device_results(data) -> DataFrames.DataFrame

Solved control device settings: one row per enrolled device per time step, with its family,
actuator, name, time step, actuator limits (`lower_limit`, `upper_limit`), enrollment-time
(`initial`) and solved (`final`) parameter for that step. The limits are not the control band.
Every family reports its own per-time-step state.

The `actuator` column names the quantity that the device moves, which sets the unit of
`lower_limit`, `upper_limit`, `initial` and `final`: `"TapRatio"` (ratio), `"PhaseAngle"`
(radians) or `"Susceptance"` (p.u., system base). Shunt and FACTS rows report
`"Susceptance"`.

Tap rows are reported at the `PSY.TransformerCircuit` level and are identical in shape for
both transformer arities: `family` is `"TransformerCircuit"`, and `device_name` +
`circuit_index` address the owning circuit as `PSY.get_circuits(device_name)[circuit_index]`
(`circuit_index == 1` for a two-winding transformer). `name` is the control's own name,
which for a three-winding winding is suffixed per circuit. Non-transformer families leave
`device_name`/`circuit_index` `missing`.

For a single-time-step solve (`time_steps == 1`), [`update_exporter!`](@ref) applies the
solved settings to the PSS/E export. The system is never changed. For `time_steps > 1`, a PSY
component cannot hold a per-time-step schedule, so this DataFrame is the only place the full
per-step results are available. Returns an empty frame when the data was built with
`LockedControl`. Under `ContinuousControl` or `DiscreteControl`, the frame holds the rows of
every enrolled family, FACTS included.
"""
function get_controlled_device_results(data::PowerFlowData)
    cols = (
        family = String[],
        name = String[],
        device_name = Union{String, Missing}[],
        circuit_index = Union{Int, Missing}[],
        actuator = String[],
        time_step = Int[],
        lower = Float64[],
        upper = Float64[],
        initial = Float64[],
        final = Float64[],
        delivered_q_mvar = Union{Float64, Missing}[],
        saturated = Bool[],
    )
    set = get_controlled_devices(data)
    if !isnothing(set)
        for ts in 1:get_time_steps(data)
            _append_family_results!(cols, set, set.voltage_taps, data, ts)
            _append_family_results!(cols, set, set.flow_taps, data, ts)
            _append_family_results!(cols, set, set.phase_shifters, data, ts)
            _append_family_results!(cols, set, set.shunts, data, ts)
            _append_family_results!(cols, set, set.facts, data, ts)
        end
    end
    return DataFrames.DataFrame(
        "family" => cols.family,
        "name" => cols.name,
        "device_name" => cols.device_name,
        "circuit_index" => cols.circuit_index,
        "actuator" => cols.actuator,
        "time_step" => cols.time_step,
        "lower_limit" => cols.lower,
        "upper_limit" => cols.upper,
        "initial" => cols.initial,
        "final" => cols.final,
        "delivered_q_mvar" => cols.delivered_q_mvar,
        "saturated" => cols.saturated,
    )
end

# Function barrier: `devices` has a concrete type here, so the per-device calls dispatch statically.
function _append_family_results!(
    cols::NamedTuple,
    set::ControlledDeviceSet,
    devices::Vector,
    data::ACPowerFlowData,
    ts::Int,
)
    for (i, d) in enumerate(devices)
        lo, hi = stored_parameter_limits(set, d, i, ts)
        push!(cols.family, control_family(d))
        push!(cols.name, d.name)
        push!(cols.device_name, _report_device_name(d))
        push!(cols.circuit_index, _report_circuit_index(d))
        push!(cols.actuator, control_actuator(d))
        push!(cols.time_step, ts)
        push!(cols.lower, lo)
        push!(cols.upper, hi)
        push!(cols.initial, stored_initial(set, d, i, ts))
        push!(cols.final, stored_current(set, d, i, ts))
        push!(cols.delivered_q_mvar, stored_delivered_q_mvar(set, d, i, data, ts))
        push!(cols.saturated, stored_saturated(set, d, i, ts))
    end
    return
end

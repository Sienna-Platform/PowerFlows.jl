# Setpoints and the Outputs Artifact

```@meta
CurrentModule = PowerFlows
```

PowerFlows reads its inputs from a [`PowerSystems.System`](@extref) and keeps the solved values in a [`PowerFlowData`](@ref).
The `System` holds inputs only: the network, the limits and the setpoints.
A solve, [`write_outputs`](@ref) and [`load_outputs!`](@ref) never change it.
Solved values live in an outputs artifact, a directory that [`write_outputs`](@ref) writes and [`load_outputs!`](@ref) reads.
The file parser (PowerFlowFileParser) writes the same voltage and machine datasets for a parsed case, so a parsed case loads the same way.

This page explains which values are inputs, which are solved, and how the artifact carries the solved ones.
The docstrings of [`write_outputs`](@ref) and [`load_outputs!`](@ref) give their arguments and errors.

## A power is a state or a target

The type of a bus at the start of the solve decides which powers the solve finds:

| Power | State of the solve at | Target of the solve at |
|:----- |:--------------------- |:---------------------- |
| P     | a REF bus             | a PV or PQ bus         |
| Q     | a PV or REF bus       | a PQ bus               |

A state is an unknown: its setpoint is only a start value, and the solve moves it.
A target is an input: the solve holds it.
Distributed slack and an enforced area interchange also move P, at the buses with a slack participation factor and at the slack bus of an enforced area.
The data build and the loader still treat that P as a target, so those machines need an `active_power_setpoint`, and the loader takes no PG row for them.
The writer treats it as a state and splits the solved P there (see below).
[`initial_bus_types`](@ref) gives the start type of each bus, which the writer and the loader both use.

## A null setpoint

A machine's `active_power_setpoint` or `reactive_power_setpoint` can be null (`nothing`): the source gave no value.
A null setpoint is never replaced by a default.

  - Where the power is a state, a null setpoint starts at 0.0, and the solve finds the value.
    [`load_outputs!`](@ref) replaces that start with the machine's row in an artifact.
  - Where Q is a target, a null setpoint is an error at data build.
    The `ArgumentError` names the device, its bus, the bus type and the field.
  - Where P is a target, a null setpoint is an error at the solve, unless a caller supplied the power with [`add_active_power!`](@ref) after the build.
    [`get_missing_active_power_inputs`](@ref) lists the devices that still need a power.
    An `InterconnectingConverter` outside `DC_POWER` mode is such a device when the power flow does not model the DC network.
  - Where the power is a state, a null setpoint is allowed only for the machine types that the artifact lists: `Generator`, `Storage`, `Source` and `SynchronousCondenser`.
    Another device type with a null setpoint there is an error, as at a target.

So in a parsed case a null `reactive_power_setpoint` marks a machine that holds a voltage, and a null `active_power_setpoint` marks a swing machine at the REF bus.

Headroom distributed slack (`distribute_slack_proportional_to_headroom`) weights each machine at a REF, PV or SLACK bus by its active power limit less its `active_power_setpoint`.
A machine there with a null `active_power_setpoint` is an error at data build.
A `Source` has no active power limits in the power flow, so it is never weighted and needs no setpoint.

## Which buses hold their voltage

A device regulates the voltage of its bus when it is available, injects reactive power, and has a null `reactive_power_setpoint` or reactive power limits that are absent or have `max > min`.
A `Source`, a `Storage` and a `SynchronousCondenser` always regulate.
A `RenewableNonDispatch` with a `reactive_power_setpoint` never does: the power flow takes its reactive power limits from that setpoint.
A switched shunt or a FACTS device does not make its bus PV.
With `device_control = ContinuousControl()` or `DiscreteControl()`, a PV bus whose only voltage control is such a device is solved as PQ, and the device regulates its voltage.

A PV or REF bus with available devices but none that regulates becomes PQ, whatever `correct_bustypes` says.
No reactive power is unknown there.
The key bus of each island is never made PQ this way.
An AC data build logs one warning with the number of these buses and at most five of them, for example:

```text
1 PV or REF bus has available devices but none that regulates voltage, so the power flow treats it as PQ: bus Bus 6 (number 6). A device regulates when its `reactive_power_setpoint` is null or its reactive power limits have max > min; a Source, Storage or SynchronousCondenser always does.
```

A DC data build changes the same buses without a warning, since a DC solve ignores voltage.
A PV or REF bus with no available source, that is, no device that injects reactive power, and no shunt or FACTS device that regulates it under `ContinuousControl()` or `DiscreteControl()`, is an error, unless `correct_bustypes = true` makes it PQ; a DC build checks only the REF buses.
A SLACK bus (the area slack, PSS/E ISW) becomes PV when a device there regulates, and PQ otherwise.

## Buses without a voltage setpoint

A PV or REF bus is held at the `voltage_setpoint` of the bus, whichever device regulates it.
A bus can lack one, because its machine regulates a remote bus or holds a fixed reactive power.
PowerFlows does not model remote regulation.

An AC data build records each such bus with the machines at it ([`get_unscheduled_buses`](@ref)) and starts its magnitude at 1.0 and its voltage target at NaN.
A node that a network reduction merged has a setpoint when its representative bus or any member bus has one.
An AC solve with such a bus still unfilled throws an `ArgumentError` before it solves any time step, for example:

```text
The AC power flow has 1 PV or REF bus without a voltage target: bus 2 (ThermalStandard Bus2). It has no voltage setpoint (remote regulation or a machine at fixed reactive power); `load_outputs!` on an artifact of the solved case supplies the magnitude.
```

The message gives the number of buses and names at most five.
When a bus it names has no machine (Generator, Storage, Source or SynchronousCondenser), it adds that such a bus is the key bus of an island, made REF, or a PV bus that a device of another type regulates, and asks for its `voltage_setpoint`.

[`load_outputs!`](@ref) fills these buses on every call.
It writes the artifact magnitude of each, at every time step, into both the magnitude and the voltage setpoint of `data`, since the rectangular and mixed solves read the second.
For a merged node, the magnitude is that of its representative bus.
It marks each bus scheduled ([`mark_scheduled!`](@ref)), which throws while a time step has no target, and logs one warning per call, for example:

```text
load_outputs! sets the voltage targets of 1 PV or REF bus from the magnitudes of model model: bus 2. It has no voltage setpoint (remote regulation or a machine at fixed reactive power). PowerFlows does not model remote regulation, so the solve holds each such bus at its magnitude.
```

The warning gives the number of buses and at most five bus numbers, in row order.
A model with no magnitude for such a bus, in its magnitude dataset or because it has no magnitude dataset, throws an `ArgumentError` that names the bus and its machines.
A DC build records no such bus: a DC solve never reads magnitudes.

## What `write_outputs` writes for the machines

[`write_outputs`](@ref) writes `PowerFlowGeneratorReactivePower` (QG) and `PowerFlowGeneratorActivePower` (PG), one dataset per machine type, in per unit on the system base.
Both list every available `Generator`, `Storage`, `Source` and `SynchronousCondenser` at a bus that the power flow network keeps.
The artifact holds no bus injection rows.
For AC data it holds the load that each bus draws at the solved voltage, in `PowerFlowLoadActivePower__ACBus` and `PowerFlowLoadReactivePower__ACBus` ([`write_outputs`](@ref)).
A drawn load is a result and not an input, so [`load_outputs!`](@ref) does not read it.
When the low-voltage load model reduced a load in a converged time step, the artifact also holds the reduction, in `PowerFlowLoadActivePowerReduction__ACBus` and `PowerFlowLoadReactivePowerReduction__ACBus` ([Loads at Low Voltage](@ref)).
[`load_outputs!`](@ref) does not read them.

The row of a machine holds its share of the solved power where that power is a state of its bus at the time step, and the setpoint it gave the injections elsewhere.
P is a state at a REF bus, at the slack bus of an area whose schedule the solve enforces at the time step, and at a bus where a device has a nonzero slack participation factor at the time step.
Q is a state at a bus whose start type is PV or REF.
A bus that a Q-limit check switched from PV to PQ keeps the shares of its clamped Q, and the artifact does not record the switch.

The machines of one bus share its solved power by these rules:

  - Q: a device that does not regulate keeps its setpoint, and so does a `Source` beside other regulating devices.
    The regulating devices share the rest, in proportion to the magnitude of their active power within their limits, or to their base power when the bus has no active power.
  - P: a converter's DC power order and a condenser's zero stay as they are, and a `Source` beside other devices keeps its setpoint.
    Under distributed slack, the devices with a participation factor take the part of the rest beyond the setpoints of all the sharing devices, in proportion to their factors, on top of their own setpoints, and the others keep their setpoints.
    Otherwise the other devices share the rest in proportion to their maximum active power.
  - The machines of the buses that a network reduction merged into one row share the power of that row.
  - A split breaks a tie by device order: by bus number for a merged row, then by type name, then by name, so the rows do not depend on the order of the `System` components.

A DC solve writes PG by the same rules and writes no QG.
A time step whose AC solve failed writes NaN in every machine row, since a failed AC solve leaves NaN injections.

The rows assume that the injections of `data` are those of the data build from the `System`.
Where the power of a bus is not a state, the writer compares the injection of `data` with the sum of the setpoints of the devices there.
A difference above 1e-6 pu throws an `ArgumentError` that names the entry, the bus and the time step, before anything is written.
This happens when a caller changes the injections after the build, for example with [`add_active_power!`](@ref) or [`add_reactive_power!`](@ref).
A power that [`add_active_power!`](@ref) supplied for a null `active_power_setpoint` is an exception: the writer knows it and writes it as the row of the machine.

## What `load_outputs!` takes from an artifact

| Artifact dataset              | Used for                                                                                               |
|:----------------------------- |:------------------------------------------------------------------------------------------------------ |
| bus voltage angle (VA)        | start angle of each non-REF bus, relative to the REF angle of its island                               |
| bus voltage magnitude (VM)    | start magnitude of each PQ bus; voltage target of a PV or REF bus without a setpoint                   |
| QG of a machine               | start Q of a machine without a `reactive_power_setpoint` at a PV or REF bus; Q limit state of a PV bus |
| PG of a machine               | start P of a machine without an `active_power_setpoint` at a REF bus; start ΔP of a controlled area    |
| LCC taps and thyristor angles | start state of each LCC                                                                                |
| LCC at its schedule           | new DC voltage of an LCC whose order or line data changed, unless a limit gave the voltage             |
| converter states (P, Q, V DC) | start state of each converter of a DC network                                                          |
| device settings               | start setting of each controlled tap, phase shifter, shunt and FACTS device                            |

An artifact of a case file does not hold every state. The loader derives these start values from the loaded values:

  - A PV bus whose machines have their reactive power at a limit starts PQ at that limit, when the solve enforces reactive limits. The stored QG rows of the bus decide, also for a machine with a setpoint. The Q-limit check returns the bus to PV when its voltage passes the setpoint. With device settings in the artifact, a bus at its voltage setpoint stays PV.
  - When the model has no QG row for a machine of the bus, and the loaded magnitude differs from the voltage setpoint, the reactive power that balances the bus decides. The loader logs a warning with the bus numbers.
  - A controlled area starts at the `ΔP` that the stored PG rows of its slack bus give. Without these rows it starts at 0.0.
  - An LCC starts at its tap settings, with the thyristor angles that transfer the scheduled power (see [Line-Commutated Converter (LCC) Implementations](@ref)). This applies when the artifact holds no LCC state.
  - A FACTS device that the device control moves starts at the reactive power that balances its bus, inside its rating.
  - Each converter of a DC network starts at its setpoints, and its active power and DC voltage agree with the loaded voltages. The load logs a warning.
  - A bus with one neighbor and no device starts at the voltage that makes its current zero. The star point of a transformer with one winding in service is such a bus.

A setpoint in the `System` takes precedence over the artifact for the start power of its machine. It does not decide the Q limit state or the `ΔP` of an area.
Under distributed slack, the loader takes no stored P for a REF bus that shares the slack with a PV bus, or, in DC data, with any other bus. That P holds a share of the slack, which the solve adds again.
A load also returns each bus and converter that an earlier solve held at a Q limit to voltage control.
A PV or REF bus with a voltage setpoint keeps it, and a machine with a setpoint keeps it.
Only the representative bus of a row that a network reduction merged gives the voltage of that row, and the loader skips a bus that the power flow network does not include.
The labels of the LCC datasets must be the LCC names of `data`, and a model holds all LCC datasets or none.
The same rules apply to the converter datasets.

The loader checks each machine row by these rules, in order:

 1. A device that the `System` does not hold, or marks unavailable, throws an `ArgumentError` that names it.
 2. A device at a bus outside the power flow network, or of a type that the power flow takes no such power from, is skipped.
    A condenser has no P, and DC data has no Q.
 3. A Q row at a bus whose start type is not PV or REF, or a P row at a bus whose start type is not REF, is skipped.
    There the power is a target.
 4. A device with a setpoint for that power is skipped.
 5. Otherwise the row is the start value of the device.

A NaN in a row that rule 5 takes throws an `ArgumentError`; a NaN in a skipped row is ignored.
When the model holds an entry, every machine without a setpoint for that power, at a bus where the power is a state, needs a row in it.
Else an `ArgumentError` names the device, its bus and the entry.
A model without the entry loads, and those machines keep their start of 0.0: a voltage-only artifact has neither entry, and a DC artifact has no QG.

The data build holds every REF angle at 0.0.
The loader takes each non-REF angle as its difference, in the artifact, to the angle of the first REF bus of its island in row order, so an artifact solved with another REF angle loads shifted.
A REF angle that `data` already holds stays, and the other angles do not follow it.
So the loaded angles are the solution only while the REF angles of `data` are 0.0.
An island without a REF bus, in DC data of a `System` without one, takes the angles of the artifact as they are.

Before it writes, the loader resets each time step that a failed AC solve left with NaN voltages: angle 0.0, and the voltage setpoint as magnitude.
It also sums the injections again from the `System`, with the loaded machine values in place, at each bus where rule 5 took a value and in each time step whose injections hold NaN.
There the sums replace any injection that a caller set after the build, from time series or by POM.
The loader logs one warning with the time steps that a failed solve left with NaN injections: set those injections again before the solve.
A power that [`add_active_power!`](@ref) supplied for a null setpoint stays where the load does not write its row; where the load writes it, the null setpoint is an error.
The LCC taps and angles, the converter and DC node states, and the area `ΔP` of such a time step also return to their start values.
So data whose AC solve failed solves again after a load.
The loader does not change the withdrawals or the `System`. It changes a bus type only to return a bus that a solve held at a Q limit to PV.

After the load of an artifact that PowerFlows wrote for the same case, a polar AC solve starts at its solution when the REF angles of `data` are 0.0 and no machine that takes a share of a solved power has a setpoint for that power.
With device control, the next solve starts at the device settings of the artifact and does not search for them again. Devices that regulate one bus start at the group state that these settings give. A setting outside the limits of its device starts at the limit. A device that the artifact does not list starts at its data setting, a FACTS device at its balance. The solve logs a warning with the names in both cases. A load into data that controls no device, or without magnitudes, logs a warning with the names of the stored devices. `DiscreteControl()` still moves a device that leaves its band, so the settings are only a start when the case changed after the write. When this start fails, the solve starts again from the data settings.
If a device setting in the `System` changes after the write, the result depends on the device. A discrete device with `DiscreteControl()` keeps the setting of the artifact, rounded to a step, while its value is in the band. Each other device returns to its setting in the `System` when its value can stay in the band there. To start a discrete device at its changed setting, do not load the artifact.
If the control objective of a circuit changes between a tap ratio and a phase angle, the loader does not use the setting of the artifact for that circuit.
A case file and an artifact without device settings start each controlled device at its data setting, except a FACTS device.
A machine that keeps its setpoint in the split, such as a unit without reactive power control or a `Source` beside other devices, writes that setpoint as its row, so it does not move the start.
A machine that takes a share and has a setpoint starts from its setpoint, so the solve takes at least one iteration to move it.
Under distributed slack or an enforced area, the machines that share the P of a bus other than REF always have setpoints, so the solve moves them unless the share is zero.
This holds for polar solves; a rectangular or mixed solve meets the PV magnitudes to its tolerance, so a reload can take an iteration.

## Related reading

  - [The area slack machine in the outputs artifact](@ref) for the row of an area slack machine.
  - [Power Flow Overview for Developers](@ref) for the datasets of the artifact.

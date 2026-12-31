# Device Control in the Newton Solve

PowerFlows.jl supports three families of controlled devices: **regulating transformer
circuits** (tap changers and phase shifters), **switched (stepping) shunts**, and **shunt FACTS
devices** (SVC/STATCOM). This page explains how the Newton solve moves these devices, what the
control rows and their kernel are, how a device treats its deadband, how the discrete tier puts
discrete devices on their grid, and how to check the result.

## What and why

Commercial power flow tools (PSS/E, PSLF) simulate control devices as part of the steady-state
solution. A tap-changing transformer adjusts its ratio to regulate a bus voltage. A switched
shunt switches reactive admittance blocks in or out for the same purpose. Without these devices
the solved voltages can differ materially from what a commercial tool reports.

`device_control` selects the treatment:

  - `LockedControl()` keeps every device at its data setting. This is the default.
  - `ContinuousControl()` treats every device that regulates as continuous. No discrete stage runs.
  - `DiscreteControl()` runs the continuous solve first, then the discrete tier.

Both control modes use the same engine. The engine is formulation-agnostic: it works for
[`ACPolarPowerFlow`](@ref), [`ACRectangularPowerFlow`](@ref) and [`ACMixedPowerFlow`](@ref).

## The engine

Each controlled device is one **control row**. The actuator `u` of the row (a tap ratio, a phase
angle, a susceptance, a STATCOM current) is a state of the Newton iteration, in the *control
tail* after the bus, LCC and VSC states. The row adds one equation `r(u, y) = 0` to the residual.
`y` is the regulated value: a bus voltage, or the active or reactive flow of a branch. The
Jacobian carries the partial derivatives of the row and the effect of `u` on the power balance.
So the Newton iteration solves for the actuators and the bus voltages together. The Y-bus is
never written during a solve: a branch device adds its change from the base Y-bus to the power
balance of its two buses.

Five rules complete the picture:

  - **Held rows.** A row starts held at its data setting `u0`. The Newton hook releases the rows
    after the first accepted step that gives a usable factor. The factor gives the gain `κ` of
    each row, the inverse of `∂y/∂u` (see [The kernel](@ref discrete-control-kernel)).
    A later reactive limit round keeps the gains of the last round. A generator bus that became PQ
    makes the gains near it larger, so the first step of the round reads the present gains from its
    factor and corrects each `κ` that is more than two times too large. With such a `κ`, a device can
    jump from limit to limit. The check reads one device at a time. Several devices that act on the
    same voltages can still jump together; the solve then uses its second path, the ε-continuation.
  - **PV buses.** A device that regulates a PV or REF bus, or sits on one, has no authority over
    the voltage. The PV-bus rule holds its row at `u0`.
  - **Groups.** Shunts and FACTS devices that regulate one bus to one band share one coordinator
    state `ξ`. The members move together, each in proportion to its own range. Of several voltage
    taps on one bus, only the tap with the first name stays free.
  - **Discrete shunts on one bus.** When two or more discrete shunts regulate one bus, only the
    shunt with the largest range regulates. The others keep their data setting, and a warning names
    them. This rule is the same in `ContinuousControl` and `DiscreteControl`. It is a modeling
    choice.
  - **Generator limits.** Generator reactive power limits stay in the outer loop
    (`check_reactive_power_limits`). The engine runs inside each round of that loop.
    After the last round, the `q_limit_violation` keyword selects what happens if a generator
    still breaks its limits: no message ([`IgnoreViolation`](@ref PowerFlows.IgnoreViolation)),
    a warning ([`WarnViolation`](@ref PowerFlows.WarnViolation), the default), or an error
    ([`StrictViolation`](@ref PowerFlows.StrictViolation)).
    [`get_exit_status`](@ref PowerFlows.get_exit_status) then returns `CONVERGED_OUT_OF_BOUNDS`.

If the Newton solve fails, the engine falls back to an ε-continuation: it solves with the
smoothed rows (`ε > 0`) at a fixed `ε` that falls from `1e-2` to `1e-8`, then once at
`ε = 0`. If that fails too, the solve returns `false` and an `@error` prints the control rows
of the last iterate.

## [The kernel](@id discrete-control-kernel)

The row is a box complementarity condition. With `a = u + κ(y_lo − y)` and `b = u + κ(y_hi − y)`
the residual is `r = u − clamp(clamp(u0, min(a, b), max(a, b)), u_lo, u_hi)`. The rails `u_lo` and
`u_hi` are the actuator limits (a FACTS rail depends on the terminal voltage). The row reads:

  - `u` is at `u0` when `y` can stay in the band `[y_lo, y_hi]` with `u = u0`;
  - `u` moves to the value that puts `y` on the nearest band edge when `u0` leaves the band;
  - `u` sits on a rail when the rail stops it first.

The engine solves at `ε = 0`, which uses the exact `clamp` and its generalized derivative. The
ε-continuation fallback solves at `ε > 0`, which replaces `min`, `max` and `clamp` with smooth
functions of width `ε`.

## Band-edge semantics

A device that regulates inside a deadband holds its setting while the regulated value is in the
band. This is the PSS/E behavior. When the value starts out of the band, the device regulates to
the nearest band edge. `band_target` of `SolutionParameters` selects the alternative:

  - `BandEdge()` is the default. The device regulates to the nearest band edge.
  - `BandMidpoint()` regulates to the band midpoint after the value leaves the band. The device
    latches on the midpoint until the solve ends.

The `BandMidpoint` target depends on the solution path. A device latches when the value is out of
band at the start of a release, so the result can differ with the start point. `BandEdge` has no
such dependence, so it is the default.

## The discrete tier

`DiscreteControl()` runs `_discrete_tier!` after a converged engine solve. The tier puts each
discrete device (switched shunt, voltage tap, flow tap, phase shifter) on its grid. Continuous
rows stay free throughout. Every solve of the tier goes through the generator-limit path, like the
engine solve. The steps are:

 1. **Pin.** Each discrete row is pinned at its solved value: the row becomes `r = u − level`.
    A discrete member of a group is pinned in the same way, and the continuous members stay free.
 2. **Sensitivities.** One factorization of the Jacobian at the pinned state gives the gains
    `G[i, j] = ∂y_i/∂u_j` of the discrete rows. PowerFlows builds no dense `G`: the first pin
    reads the entries from half solves on `L` and `U` (PowerNetworkMatrices `HalfSolves`). The
    group coordinator is frozen, so a discrete member of a group has the gain of the device alone.
 3. **First pin.** Take the devices in order of the gap to the nearest level, largest first, and
    break ties by name. Each device takes one of the two grid levels around its solved value. The
    prediction `y_now + Σ_j G[i, j](level_j − p_j)` picks the level. The
    level with the smaller band violation wins. For equal violations the nearer level wins. A device
    that barely moved from its data setting keeps that setting, also when it is off the grid. Then
    one engine solve runs.
 4. **Correct.** A device that is out of band moves up to three grid steps toward the band, for up
    to ten passes. A device does not move to a level that it already visited. A device whose bus
    returned to PV stays at its level. A device that becomes free during the tier is not corrected.
    The correction uses the band of the device, also at a bus whose generator is at a reactive
    limit. There, the generator setpoint selects only the first pin.
 5. **Settle.** A device that visited two levels is pinned at the visited level with the smaller
    violation.
 6. **Check.** The tier warns once ("cannot reach band") with the names of the devices that stay
    out of band at the final state. It does not name a device that the PV-bus rule holds.

If the first pinned solve fails, the failure rule applies. The devices are sorted by the gap to
their level, largest first. Trial `j` moves the first `j` devices to their other bracket level,
for at most `CONTROL_SNAP_MAX_TRIALS` trials. The first trial that converges stays. If none
converges, or if the pinned Jacobian is singular, the tier restores the state from before the
tier, logs one `@error` with the device names and the continuous values, and returns `false`.
A solve is never reported converged with a device off the grid, except a device that keeps its data
setting (step 3).

## The KKT check

At the final state, the control rows must satisfy their complementarity conditions. The internal
function `_kkt_rows` lists the free rows with their actuator, rails, regulated value and band. It
skips rows that the PV-bus rule holds and rows that the discrete tier pins, and it lists a group
once, on its coordinator. A row passes when the exact kernel residual is zero within a tolerance.
The tier checks its pinned rows itself, in Step 6.

## [Scope and guards](@id discrete-control-guards)

`device_control = PF.ContinuousControl()` or `PF.DiscreteControl()` is validated at construction
and rejected with an `ArgumentError` for combinations that are not supported:

  - **Solvers:** `NewtonRaphsonACPowerFlow`, `TrustRegionACPowerFlow` and
    `LevenbergMarquardtACPowerFlow` for both modes. FastDecoupled factors B′/B″
    once and would silently reuse them after a device move. GD and Homotopy are not validated.

`time_steps > 1` is supported for every device family (see
[Multiperiod solves](@ref discrete-control-multiperiod)).

Per-device data problems (unresolvable controlled buses, degenerate tap/step ranges,
unsupported shunt control modes, implausible voltage setpoints) do not abort construction: the
device is de-enrolled with a `@warn` and stays at its current setting. This is the same *warn and
lock* posture that PSS/E takes for bad control data.
A device that lacks a field its control law requires (a target or actuator band, or the
`regulated_bus` of a voltage-controlled circuit) is an error.

`ControlledFACTS` needs no flag: it enrolls unless `device_control` is `LockedControl()`. Its
metadata sourcing caveats are in
[Metadata sourcing](@ref discrete-control-metadata).

## [Remote voltage control](@id discrete-control-remote)

A device can regulate the voltage of a bus that is not its own. PowerFlows supports this for some
devices only. The table gives the support and what you see where it is missing.

| Device                                                           | Remote bus               | Effect of the missing support                                                                                                                                                                                                                                                                                                                                      |
|:---------------------------------------------------------------- |:------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Generator, storage, source, synchronous condenser                | Not supported            | The solve holds the *own* bus of the machine, at a magnitude from [`load_outputs!`](@ref). Without one, it throws an `ArgumentError`, so the case cannot start flat from its own data. The regulated bus is not held at its setpoint, and several plants do not share reactive power.                                                                              |
| VSC converter (line or `InterconnectingConverter`)               | Not supported, a warning | The converter holds its *own* AC bus at the setpoint of the remote bus. The remote bus is not held. For example, with a target of 1.03 pu for the next bus, the converter bus is at 1.03 pu and the target bus at 0.988 pu, and the solve reports convergence. The construction gives a warning. Remove the remote bus from the converter to regulate its own bus. |
| Transformer tap, `SwitchedAdmittance`, `FACTSControlDevice`      | Supported in the solve   | See the limits below.                                                                                                                                                                                                                                                                                                                                              |
| `SwitchedAdmittance` that regulates the output of another device | Not supported            | A warning at construction. The shunt stays at its setting.                                                                                                                                                                                                                                                                                                         |

For the devices that support a remote bus, these limits apply:

  - **The flat start stage does not let them regulate.** With `flat_start_stage` set to `GA` or
    `FDNR`, the FACTS devices that regulate their own bus hold it in the stage, alone or together
    with the other devices there. Every other device stays at its setting, which is often zero. If
    the network needs its support, the stage works on a network without a solution, and the solve can
    fail or converge at a low voltage.
  - **A generator has priority.** While the regulated bus is a PV or REF bus, the device has no
    authority. A device that holds its output there does not return to its data setting.
  - **A device on a PV or REF bus is held.** Its reactive power has no effect there. If it is the
    discrete shunt with the largest range for a remote bus, the smaller shunts of that bus stay held
    too, and the bus can stay out of its band.

The first limit also applies to a bus that only continuous shunts regulate. These are the
results of 600 random 4-bus networks that need reactive support at the end of a line, with
Newton-Raphson and `ContinuousControl`. *Solved* counts the solutions with all voltages above
0.7 pu, and *low* the solves that report convergence below that voltage.

| Device at the last bus            | No stage: solved / low | `GA`: solved / low | `FDNR`: solved / low |
|:--------------------------------- |:---------------------- |:------------------ |:-------------------- |
| One FACTS device, own bus         | 530 / 5                | 530 / 5            | 530 / 5              |
| One FACTS device, remote bus      | 530 / 5                | 414 / 13           | 515 / 4              |
| Two FACTS devices, own bus        | 530 / 5                | 530 / 5            | 530 / 5              |
| Continuous shunt that starts at 0 | 484 / 3                | 312 / 39           | 464 / 8              |

So keep `flat_start_stage = FlatStartStage.NONE` (the default) for a network that depends on such a
device, unless the default start fails. In each case, examine the lowest voltage of a converged
solution.

## [Multiperiod solves](@id discrete-control-multiperiod)

Each time step regulates independently. `ControlledDeviceSet` carries a per-time-step store (one
column per step). The engine state (`u`, `ξ`, the held, pinned and latched flags) has one column
per time step, and every write names its column, so parallel time steps do not share mutable
state. The tier clears the pins of a time step at the start of its solve, so a solve never
depends on an earlier solve of the same `data`. Branch flows are computed inside the time-step
loop, so every step's flows reflect that step's actuator positions.

The solve never writes to the `System`, for one time step or many.
[`get_controlled_device_results`](@ref) reports the setting of each device at each time step, one row per device per time step (`time_step` column).

One multiperiod-specific behavior:

  - **Same-snapshot seeding:** time-invariant inputs (constant-power,
    constant-current, and constant-impedance withdrawals, injections, reactive
    limits) are seeded into every column from the system snapshot; callers with
    time-varying data overwrite columns before solving.

## Device abstraction

Two abstract families sit under `AbstractControlledDevice`:

  - `AbstractBranchControl`: devices that act on a branch. `ControlledBranch{A, Q}` is a
    regulating `PSY.TransformerCircuit` of either transformer arity.
  - `AbstractShuntControl`: devices that act on the bus reactive withdrawal.
    `ControlledSwitchedShunt` is a voltage-controlling `SwitchedAdmittance`. `ControlledFACTS` is
    an SVC or STATCOM.

The runtime container is `ControlledDeviceSet`, which holds one concretely typed `Vector` per
family. Traversal iterates each vector separately, so no dynamic dispatch occurs.

`ControlledBranch{A, Q}` has two type parameters. The actuator `A` is the quantity that the
device moves. `TapRatio` moves the ratio and keeps the phase shift fixed. `PhaseAngle` moves the
phase-shift angle α and keeps the ratio fixed. The quantity `Q` is what the device regulates:
`BusVoltage`, `ReactivePowerFlow` or `ActivePowerFlow`. Three combinations exist, and each has its
own vector in `ControlledDeviceSet`:

| Circuit objective     | Actuator `A` | Quantity `Q`        | Vector           |
|:--------------------- |:------------ |:------------------- |:---------------- |
| `VOLTAGE`             | `TapRatio`   | `BusVoltage`        | `voltage_taps`   |
| `REACTIVE_POWER_FLOW` | `TapRatio`   | `ReactivePowerFlow` | `flow_taps`      |
| `ACTIVE_POWER_FLOW`   | `PhaseAngle` | `ActivePowerFlow`   | `phase_shifters` |

The alias `ControlledVoltageTap` names the voltage-regulating combination. The family order in
every per-device bookkeeping vector is `voltage_taps`, `flow_taps`, `phase_shifters`, `shunts`,
`facts`. The complex tap is built in one place, `_complex_tap`, and matches PowerNetworkMatrices'
stamping `t = p·e^{iα}`. The field `fixed` holds the part of the tap that the actuator does not
move: α for `TapRatio`, the ratio for `PhaseAngle`.

A discrete shunt snaps onto the PSS/E block-activation chains. Capacitor blocks (positive step)
switch on in listed order, and reactor blocks (negative step) switch on in listed order in a
separate chain. Both chains start from the all-off base. The realizable totals are zero, the
prefix sums of the capacitor steps, and the prefix sums of the reactor steps. For blocks
`[-0.1, +0.2]` with one step each, the totals are `0`, `-0.1` and `+0.2`. `block_n` records
the per-block step counts of the pinned level, which `write_device_settings!` writes back.
A continuous device (a continuous-mode shunt, a FACTS device) clamps instead of snapping.

## [Metadata sourcing](@id discrete-control-metadata)

Every device parameter is read from a first-class field on the PSY component
that owns it. The data lives on the objects, so a control parameter that a
component does not model is not sourced from anywhere else — it takes a
documented default, or the device is de-enrolled.

### `PSY.TransformerCircuit` → `ControlledVoltageTap`

The control objective lives on the circuit, not the transformer, so candidates
are collected per circuit and only those with
`get_control_objective(circuit) == VOLTAGE` enroll as a `ControlledVoltageTap`. This is uniform across
arities: a two-winding transformer contributes its single circuit, and a
three-winding transformer contributes each available circuit independently — it
may regulate on one winding while the other two are fixed. The other two
regulating objectives are described [below](@ref discrete-control-flow-circuits).

| Parameter      | First-class field on the circuit                |
|:-------------- |:----------------------------------------------- |
| Controlled bus | `regulated_bus` (required)                      |
| Orientation    | `regulated_bus_orientation` (UNDEFINED/FROM/TO) |
| Tap ratio min  | `tap_ratio_limits.min`                          |
| Tap ratio max  | `tap_ratio_limits.max`                          |
| Tap positions  | `number_of_tap_positions`                       |
| Voltage band   | `controlled_voltage_limits` (VMI/VMA)           |

The controlled bus is `regulated_bus`; a circuit without one is an error that names
the transformer. The tap is held anywhere inside the VMA/VMI band. On an excursion it
regulates to the nearest band edge, or to the midpoint with `BandMidpoint` — the same posture as
a switched shunt's VSWLO/VSWHI. The discrete tap levels are `range(p_min, p_max; length=NTP)`,
collected once at construction. The phase shift is taken from
`PSY.get_alpha(circuit)`. Setpoints outside `[0.5, 1.5]` p.u. de-enroll the device
with a warning.

The direction of a voltage tap is fixed: a higher ratio raises the voltage on the `from` side of the
circuit and lowers it on the other side. `regulated_bus_orientation` gives the side of a regulated bus
that is not an end of the arc. If it is `UNDEFINED`, the response of the network gives the direction. A tap whose bus responds in the opposite direction does not regulate and
stays at its setting, with a warning.

Results follow the same circuit-level shape for both arities — see
[`get_controlled_device_results`](@ref), whose `device_name` and `circuit_index`
columns address the owning circuit as
`PSY.get_circuits(device_name)[circuit_index]`.

Every `TransformerCircuit` row shares one `family`, so the `actuator` column names
the quantity the device moves. It sets the unit of `lower_limit`, `upper_limit`,
`initial` and `final`:

| `actuator`    | Device                                     | Unit              |
|:------------- |:------------------------------------------ |:----------------- |
| `TapRatio`    | voltage tap, reactive-flow tap             | ratio             |
| `PhaseAngle`  | phase shifter                              | radians           |
| `Susceptance` | `SwitchedAdmittance`, `FACTSControlDevice` | p.u., system base |

### [`PSY.TransformerCircuit` flow objectives](@id discrete-control-flow-circuits)

A circuit with `control_objective == REACTIVE_POWER_FLOW` regulates the
reactive-power flow at its from (winding-1) bus by moving its tap ratio. A
circuit with `control_objective == ACTIVE_POWER_FLOW` regulates the
active-power flow at its from bus by moving its phase-shift angle α. Both follow
PSS/E `COD = 2` and `COD = 3`.

| Parameter       | `REACTIVE_POWER_FLOW`                                       | `ACTIVE_POWER_FLOW`                                       |
|:--------------- |:----------------------------------------------------------- |:--------------------------------------------------------- |
| Actuator band   | `tap_ratio_limits` (ratio)                                  | `phase_angle_limits` (radians)                            |
| Target band     | `controlled_reactive_power_flow_limits` (p.u., system base) | `controlled_active_power_flow_limits` (p.u., system base) |
| Positions       | `number_of_tap_positions`                                   | `number_of_tap_positions`                                 |
| Measuring point | from bus, positive into the transformer                     | from bus, positive into the transformer                   |
| Regulated bus   | not used (`regulated_bus` is ignored)                       | not used (`regulated_bus` is ignored)                     |
| Starts from     | `PSY.get_tap(circuit)`                                      | `PSY.get_alpha(circuit)`                                  |

The solver reads the two flow bands with `PSY.get_controlled_reactive_power_flow_limits(circuit, u"SU")`
and the matching active-power getter, so the band is on the system base whatever
the circuit's own `base_power` is. The device regulates to the nearest band edge, or to the midpoint
with `BandMidpoint`. The discrete
levels are `range(p_min, p_max; length=NTP)`. A missing band is an error. A band
that is not finite or not ordered, an actuator band with `p_min ≥ p_max`, fewer than two
positions, or an initial actuator value outside the actuator band de-enroll the
device with a warning.

The measured flow is `S_f = V_f·conj(Y_ff·V_f + Y_ft·V_t)`, with the from-side shunt
included in `Y_ff`. The analytic sensitivity `dS_f/dp` adds the explicit change of
`Y_ff`, `Y_ft` and the response of the two terminal voltages. The flow families do not
share a controlled bus, so they never split the correction.

The solve does not write the solved setting to the `System`.
The per-branch flows of [`write_outputs`](@ref) and `write_results` use the solved setting of each controlled circuit, alone or in a parallel group.
For a single-time-step solve, [`update_exporter!`](@ref) writes it to the private copy of the `System` that the PSS/E exporter holds, with `PSY.set_tap!` for a `TapRatio` device and `PSY.set_alpha!` for a `PhaseAngle` device.

### `SwitchedAdmittance` → `ControlledSwitchedShunt`

| Parameter         | Source                                                                                                           |
|:----------------- |:---------------------------------------------------------------------------------------------------------------- |
| Control mode      | `get_control_mode`: locked ⇒ skipped; discrete and continuous enroll; unsupported modes warn + lock              |
| Controlled bus    | `remote_regulated_bus` (`nothing` ⇒ own bus)                                                                     |
| Voltage setpoint  | midpoint of `get_voltage_limits` — the VSWLO/VSWHI band for parsed systems                                       |
| Susceptance range | spanned by the blocks: `[Σ min(steps·dB, 0), Σ max(steps·dB, 0)]` (plus the fixed base for API-built components) |
| Block structure   | `get_number_of_steps`, `get_Y_increase`, `get_number_engaged`                                                    |

`SwitchedAdmittance` has no fixed base admittance. The current baseline is
`get_admittance_setting` when set (PSS/E `BINIT`, a case read in as solved);
otherwise `Σ number_engaged · Y_increase`. If the baseline is outside the
range of the blocks, the build gives a warning and extends the range to include it.
The controller then starts from the susceptance that the network holds.
The range includes this value because a smaller range would make the reported setting differ from
the network. So a continuous shunt can move outside the range of its blocks. The warning says
that the initial susceptance "lies outside the block-reachable range".

### `FACTSControlDevice` → `ControlledFACTS`

A `FACTSControlDevice` in a non-out-of-service control mode enrolls, unless `device_control` is
`LockedControl()`, as a *continuous* shunt: it varies a symmetric
susceptance `b` to hold its regulated bus at that bus's `voltage_setpoint`, injecting
`Q = b·|V|²`. Under `LockedControl()` the device does not enroll. It is a constant reactive power:
the value that `add_reactive_power!` gives, else zero.

| Parameter          | First-class field                            |
|:------------------ |:-------------------------------------------- |
| Regulated bus      | `remote_regulated_bus` (`nothing` ⇒ own bus) |
| Voltage setpoint   | `voltage_setpoint` of the regulated bus      |
| Shunt current cap  | `max_shunt_current` (MVA at unity voltage)   |
| Reactive power cap | `max_reactive_power` (MVA)                   |
| Device class       | `shunt_control_type` (SVC / STATCOM)         |

`max_shunt_current` is the PSS/E `SHMX` shunt *current* capability, **not** a
reactive-power limit. The series-branch current `IMX` and `RMPCT` are not
modeled and are out of scope.
The component has no field for the delivered `Q`; [`get_controlled_device_results`](@ref) reports it.

**Voltage-dependent limit.** The effective susceptance bound `b ∈ [−b_lim, b_lim]`
depends on the terminal voltage `V` of the device. With `ContinuousControl()` or
`DiscreteControl()`, the Newton iteration evaluates it at each residual and carries its
derivative in the Jacobian,
with `rating = SHMX/S_base` and `q_cap = max_reactive_power/S_base`:

  - **SVC** (susceptance-limited): `b_lim = min(rating, q_cap/V²)`
  - **STATCOM** (current-limited): `b_lim = min(rating/V, q_cap/V²)`

so a STATCOM's reactive capability falls off linearly with voltage (`Q ≈ V·SHMX`
at the current limit) while an SVC's falls off as `V²`. At the bound the control row
holds `b` there, the analogue of the PV→PQ Q-limit release.

**Saturation reporting.** After the solve each FACTS device is classified: one
pinned at `b_lim` while its regulated bus remains off its `voltage_setpoint` is
flagged `saturated = true` (with a warning). `get_controlled_device_results`
carries that flag plus `delivered_q_mvar = b·|V|²·S_base` on the FACTS rows.
Neither is written to the `System` or to the PSS/E export.

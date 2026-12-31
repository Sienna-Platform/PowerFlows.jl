# Device Control in the Newton Solve

PowerFlows.jl supports three families of controlled devices: **regulating transformer
circuits** (tap changers and phase shifters), **switched (stepping) shunts**, and **shunt FACTS
devices** (SVC/STATCOM). This page explains how the Newton solve moves these devices, what the
control rows and their kernel are, how a device treats its deadband, how the continuation loop
sets discrete devices, and how to check the result.

## What and why

Commercial power flow tools (PSS/E, PSLF) simulate control devices as part of the steady-state
solution. A tap-changing transformer adjusts its ratio to regulate a bus voltage. A switched
shunt switches reactive admittance blocks in or out for the same purpose. Without these devices
the solved voltages can differ materially from what a commercial tool reports.

`device_control` selects the treatment:

  - `LockedControl()` keeps every device at its data setting. This is the default.
  - `ContinuousControl()` treats every device that regulates as continuous. No discrete stage runs.
  - `DiscreteControl()` moves the devices in an outer loop around the solve, then puts each
    discrete device on its grid (see
    [Discrete control by continuation](@ref discrete-control-continuation)).

`ContinuousControl()` uses the engine inside Newton. The engine is formulation-agnostic: it works for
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
    each row, a number with the sign of `∂y/∂u` (see [The kernel](@ref discrete-control-kernel)).
  - **PV buses.** A device that regulates a PV or REF bus, or sits on one, has no authority over
    the voltage. The PV-bus rule holds its row at `u0`.
  - **Groups.** Shunts and FACTS devices that regulate one bus to one band share one coordinator
    state `ξ`. The members move together, each in proportion to its own range. Of several voltage
    taps on one bus, only the tap with the first name stays free.
  - **Discrete shunts on one bus.** When two or more discrete shunts regulate one bus, only the
    shunt with the largest range regulates. The others keep their data setting, and a warning names
    them. This is a modeling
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

## [Discrete control by continuation](@id discrete-control-continuation)

`DiscreteControl()` does not use the engine rows. `_control_continuation!` calls the solver as
a black box. Between the solves it changes the Y-bus entries of the tap devices and the
susceptance withdrawals of the shunt and FACTS devices.

### The sigmoid control law

The continuous target for each device is a sigmoid function of the regulated
quantity ``y`` (the controlled-bus voltage magnitude, or the from-bus reactive or
active power flow of a flow-regulating circuit, in per unit on the system base):

```math
\sigma(\ell, h, S, y, y_\text{set}) = \frac{h - \ell}{1 + e^{S(y - y_\text{set})}} + \ell
```

The steepness ``S`` controls how closely the smooth sigmoid approximates the
step function.

```@eval
using Markdown, PowerFlows
Markdown.parse(
    "It starts at `INITIAL_CONTROL_STEEPNESS = $(PowerFlows.INITIAL_CONTROL_STEEPNESS)` and is " *
    "ramped by `CONTROL_STEEPNESS_GROWTH = $(PowerFlows.CONTROL_STEEPNESS_GROWTH)` after each " *
    "settling phase, up to `MAX_CONTROL_STEEPNESS = $(PowerFlows.MAX_CONTROL_STEEPNESS)` " *
    "(values from paper equation 10 / thesis).",
)
```

The ramp happens only after the devices have settled at the current ``S``, so the
solver is never asked to handle a stiff sigmoid before the network state is
compatible with it.

#### Plant-sign orientation and gain tracking

The orientation of the control law comes **entirely from the measured plant
sensitivity**, not from the device's wiring. `_plant_sign` measures
``dy/dp`` by a small parameter perturbation at the converged base point (one
inner solve per device; the full pre-probe state — voltages, bus types, and
injections — is restored afterward, so a probe can never permanently flip a
marginal generator PV→PQ). `_control_target` then evaluates the sigmoid with
its limits ordered so the closed-loop gain ``\sigma'(y)\cdot dy/dp`` is
non-positive (negative feedback): measured ``dy/dp > 0`` selects the
decreasing orientation ``(\ell, h) = (p_\min, p_\max)``; measured
``dy/dp \le 0`` selects the increasing orientation ``(h, \ell)``. There is no
stored flip flag and no wiring-based (primary/secondary) orientation logic.

The gain is not frozen at its probed value: every accepted step refreshes it
with a **secant estimate** from the parameter/response pair the step just
produced (zero extra solves). Three conditions freeze a device at its current
parameter with a warning (PSS/E lock-and-continue): a failed probe solve
(orientation unknown), a full-range effectiveness below `CONTROL_GAIN_FLOOR`
(e.g. a PV-pinned controlled bus, which probes exactly 0 — stepping it would
slam the parameter to a rail with no feedback), and a detected **sign
reversal** of the sensitivity along the trajectory (OLTC reverse action —
continuing would be positive feedback). Devices sharing a controlled bus
split the correction (``\omega / n_\text{shared}``), since N co-located
controllers stepping the full error together have an in-phase gain ≈ N× the
measured self-gain.

### The continuation engine

The outer loop `_control_continuation!` runs a steepness ladder of ~7 stages,
each with its own budget of `MAX_CONTROL_PASSES_PER_STAGE = 20` passes. Each
pass:

 1. Computes the sigmoid target ``p^*`` for every device given the current
    regulated quantity and steepness ``S``.
 2. Applies an **adaptive under-relaxation** step
    ``p \leftarrow p + \omega(p^* - p)``.
 3. Applies each update via `_continuation_to!`, the incremental robust
    applicator.

**Under-relaxation.** The damped iteration ``p \leftarrow p + \omega(p^* - p)`` has
local slope ``m = 1 + \omega(g' - 1)``, where ``g' = \sigma'(y)\cdot dy/dp \le 0``
after sign correction. The factor ``\omega`` is chosen to keep ``m`` non-negative
(monotone, ``0 \le m < 1``) with target ``m \ge \theta``, i.e.

```math
\omega \leq \frac{1 - \theta}{1 + |g'|}
```

where `CONTROL_CONTRACTION = 0.5` is the contraction target ``\theta`` and ``g'`` is
the closed-loop gain bound ``|h - \ell| \cdot S/4 \cdot |dy/dp|``
(the maximum sigmoid derivative times the plant gain). This bound holds at the
setpoint, where the sigmoid is steepest. Away from the setpoint the sigmoid is
flatter, so `_local_relaxation` computes the same bound from the sigmoid slope at
the current regulated value, and ``\omega`` is the larger of the two. The local
value is shortened so the linear prediction covers at most ``1-\theta`` of the
distance to the setpoint. Both
formulas cap ``\omega \le 1-\theta = 0.5``, so far from the setpoint ``\omega`` can
reach 0.5. The guarantee is conditional on the plant gain measured at the base
point remaining representative along the trajectory, and the oscillation
safeguard below is the backstop — it is a safeguard, not an unconditional
convergence proof.

**Deadband.** A switched shunt whose controlled voltage is anywhere inside its
parsed `[VSWLO, VSWHI]` band is held, not driven toward the band midpoint —
the PSS/E semantics. A transformer circuit has the same posture: it is held while
its regulated quantity (voltage or from-bus flow) is anywhere inside the
`[VMI, VMA]` band, and it regulates toward the band midpoint on an excursion.
Other device families carry a point setpoint (the parser
persists no band for them) and always regulate.

**Scale of the regulated quantity.** The steepness ``S`` is dimensionless for every
quantity. A voltage error enters the sigmoid as it is. A flow error is first
expressed as a fraction of the actuator's full-range authority
``|dy/dp|\cdot(p_\max - p_\min)``: the sigmoid and the relaxation bound use
``S/\text{scale}`` in place of ``S``, with scale 1 for a voltage. For a flow device
the closed-loop gain bound is then ``0.25\,S``, whatever the flow units and the
actuator range are.

**Incremental applicator.** `_continuation_to!` tries the full damped move
first — in the common case one warm-started inner solve accepts it. Only when
that fails does it fall back to bisection sub-stepping (starting at half the
interval, growing by `CONTROL_STEP_GROWTH = 1.5` on success and halving on
failure). If the step falls below `MIN_LAMBDA_STEP = 1e-3` the parameter stays
at the last converged point; a device that could not move at all despite a
requested move is frozen with a warning rather than counted as settled.
Intermediate steepness stages solve at a relaxed tolerance
(`CONTROL_STAGE_TOL = 1e-6`); the final stage and the snap/restore solves use
the full tolerance. `get_inner_solve_count(data)` reports the
continuation's inner-solve count — the metric its performance is measured by.

**Settling and steepness ramp.** A pass is considered settled when every device
moves by less than its scale-aware tolerance
``\max(10^{-5},\ 10^{-4}\cdot(p_\max - p_\min))``. Each steepness stage has
its own budget of `MAX_CONTROL_PASSES_PER_STAGE = 20` passes, so a
slow-settling early stage cannot starve the stiffer later stages; ``S`` is
advanced when the stage settles (or its budget runs out). If the final stage
does not settle, an honest `@warn` is emitted (regulation may be loose); the
solver does not claim failure on account of steepness alone.

**Oscillation safeguard.** If the direction of a device's parameter update
reverses sign more than `CONTROL_OSCILLATION_LIMIT = 3` times **within one
steepness stage** (the counter and direction memory reset at each ramp, since
a ramp legitimately reverses the update direction once; sub-tolerance moves
carry no direction information), the device is frozen at its current parameter
with a `@warn`. Frozen devices count as settled — one locked device does not
block the steepness ramp for the healthy ones. This mirrors the PSS/E behavior
of locking oscillating adjustments after a fixed iteration count.

### Snap and feasibility restoration

After the continuous outer loop converges (or reaches its iteration limit),
`snap_and_restore!` discretizes every device:

  - **Branch device.** The continuous parameter is snapped to the nearest value in the
    pre-computed `levels` vector (a uniform grid of `NTP` positions from
    `p_min` to `p_max`, a ratio for `TapRatio` and an angle for `PhaseAngle`).
  - **Shunt.** The target susceptance is snapped to the nearest point of the
    PSS/E block-activation chains: capacitor blocks switch on in listed order, and
    reactor blocks switch on in listed order in a separate chain. The realizable
    totals are zero and the prefix sums of each chain. `block_n` records
    the chosen per-block step counts, and `snap_to_discrete` makes no heap
    allocations. (Continuous devices — continuous-mode shunts, FACTS — clamp
    instead of snapping.)

After snapping all devices, the inner solver is called on the discretized
network. If it converges, the procedure is complete. If not, each device is
individually restored toward its pre-snap continuous value using the same
bisection sub-stepping as `_continuation_to!` (`_restore_one!`). If any
device cannot be restored to a converged state, `data.converged[ts] = false`
is set and an `@error` is emitted with the device names; no non-physical
solution is silently returned.

#### State checkpoint and rollback during continuation

The outer loop maintains a checkpoint at the beginning of each continuation
attempt: V/θ, `bus_type`, the two bus injection columns, and, for systems
carrying HVDC, the VSC DC-network columns and the LCC converter columns
(per-time-step taps, thyristor angles, and DC current). It does not cover
Ybus tap entries, shunt/FACTS withdrawal vectors, or device parameters — those
are restored separately, at the call sites, by `apply_parameter!` resetting
each device to its pre-attempt value. The orientation-probe phase
(`_plant_sign`) captures and restores this checkpoint unconditionally on
every control-enabled solve, not only when an attempt fails; when a
continuation attempt itself fails to converge, the checkpoint is restored to
roll back the bus/DC-network/LCC mutations the attempt made. When the
checkpoint is restored, the derived LCC caches (`phi`, `branch_admittances`)
are re-derived from the restored converter parameters at the restored
network state, rather than snapshotted.

## The KKT check

At the final state, the control rows must satisfy their complementarity conditions. The internal
function `_kkt_rows` lists the free rows with their actuator, rails, regulated value and band. It
skips rows that the PV-bus rule holds, and it lists a group once, on its coordinator. A row
passes when the exact kernel residual is zero within a tolerance.

## [Scope and guards](@id discrete-control-guards)

`device_control = PF.ContinuousControl()` or `PF.DiscreteControl()` is validated at construction
and rejected with an `ArgumentError` for combinations that are not supported:

  - **Solvers:** `NewtonRaphsonACPowerFlow`, `TrustRegionACPowerFlow` and
    `LevenbergMarquardtACPowerFlow` for `ContinuousControl`. `DiscreteControl` takes the first
    two only. FastDecoupled factors B′/B″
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

## [Multiperiod solves](@id discrete-control-multiperiod)

Each time step regulates independently. `ControlledDeviceSet` carries a per-time-step store (one
column per step). The engine state (`u`, `ξ`, the held, pinned and latched flags) has one column
per time step, and every write names its column, so parallel time steps do not share mutable
state. Branch flows are computed inside the time-step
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
the per-block step counts of the solved level, which `write_device_settings!` writes back.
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
the transformer. The tap is held anywhere inside the VMA/VMI band and regulates
toward its midpoint on an excursion — the same posture as a switched shunt's
VSWLO/VSWHI. The discrete tap levels are `range(p_min, p_max; length=NTP)`,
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
the circuit's own `base_power` is. The setpoint is the band midpoint. The discrete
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
depends on the terminal voltage `V` of the device. With `ContinuousControl()`, the Newton
iteration evaluates it at each
residual and carries its derivative in the Jacobian,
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

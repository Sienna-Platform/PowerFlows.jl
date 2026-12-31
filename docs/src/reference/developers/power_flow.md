# Power Flow Overview for Developers

```@meta
CurrentModule = PowerFlows
```

`PowerFlows.jl` solves steady-state power flow on a [`PowerSystems.System`](@extref).
The public API is built around [`PowerFlowEvaluationModel`](@ref) values (what problem
to solve) and, for AC cases, an [`ACPowerFlowSolverType`](@ref) (how to solve it).
See [Evaluation Models vs. Solver Algorithms](@ref) for that split and for the three
AC formulations ([`ACPolarPowerFlow`](@ref), [`ACRectangularPowerFlow`](@ref),
[`ACMixedPowerFlow`](@ref)).

AC solves use sparse Jacobians factorized with [KLU.jl](https://github.com/JuliaSparse/KLU.jl).
The initial guess comes from the current bus setpoints in `sys`. On a cold start, the
`dc_warm_start` option (on by default) replaces it with DC power flow angles and per-island
PQ magnitudes when that lowers the residual.
[`load_outputs!`](@ref) replaces the start values that the `System` does not fix with the solved state of an outputs artifact.

## Two standalone usage modes

Most callers use one of the following patterns.

### 1. Solve and return results (`solve_power_flow`)

[`solve_power_flow`](@ref) reads injections and setpoints from `sys`, runs the
selected evaluation model, and returns a `Dict` of `DataFrame`s (`"bus_results"`,
`"flow_results"`, and `"lcc_results"` when LCC HVDC is present). The `System` is
not modified.

```@example dev_pf
using PowerFlows
using PowerSystems
using PowerSystemCaseBuilder

sys = build_system(PSITestSystems, "c_sys14"; runchecks = false)
pf = ACPowerFlow()
```

```@example dev_pf
results = solve_power_flow(pf, sys)
results["bus_results"]
```

For DC formulations, pass a [`FlowReporting`](@ref) mode so branch flows use the
same arc basis as the rest of the package:

```@example dev_pf
keys(solve_power_flow(DCPowerFlow(), sys, FlowReporting.ARC_FLOWS))
```

### 2. Solve a `PowerFlowData` and write outputs

`solve_power_flow` builds a [`PowerFlowData`](@ref) from `sys` for each call.
To reuse the data, or to keep the solved state, build it yourself.
`solve_power_flow!` solves it in place and returns `true` or `false` for convergence, which is useful in scripts and validation loops.
[`write_outputs`](@ref) saves the solved data.
[`load_outputs!`](@ref) reads back its voltages, its LCC state, the voltage targets of the PV and REF buses without a voltage setpoint, and the power of the machines without a setpoint, as a start point.
[Setpoints and the Outputs Artifact](@ref) explains which values are inputs and which are solved.

```@example dev_pf
data = PowerFlows.PowerFlowData(pf, sys)
converged = PowerFlows.solve_power_flow!(data)
```

Solver tolerances and iteration limits can be passed as keyword arguments (for example
`tol`, `maxIterations`); configuration such as `time_steps`, `network_reductions`,
and `correct_bustypes` belongs on the evaluation model constructor. PowerFlows never
writes results into `sys`.

Typical uses: checking AC feasibility after a scheduling step, or batch validation
when you already have a `System` in memory.

### What the outputs artifact holds

[`write_outputs`](@ref) writes one model `"model"` of type `"power_flow"`.
Its settings hold the fields of the evaluation model, and for AC data each solution parameter, such as `tolerance`, `max_iterations`, and `device_control`.
The settings are flat: `low_voltage_load_model` holds the model name, and `low_voltage_load_model_v_break` holds its threshold.
They do not show the keyword arguments of a solve call; [`write_outputs`](@ref) gives the full rules.
Each dataset is named `<entry type>__<component type>`, on the time axis and one component axis:

  - `PowerFlowVoltageMagnitude__ACBus` and `PowerFlowVoltageAngle__ACBus`, on the `ACBus` axis, and the loss and voltage stability factors when the data holds them.
  - `PowerFlowLoadActivePower__ACBus` and `PowerFlowLoadReactivePower__ACBus`, the load that each bus of AC data draws at the solved voltage, in per unit on the system base.
  - `PowerFlowLoadActivePowerReduction__ACBus` and `PowerFlowLoadReactivePowerReduction__ACBus`, the part that the low-voltage load model removes from that load, in per unit on the system base. They exist only when a converged time step has a reduction.
  - The branch flows and losses, one dataset per entry and branch type, on the axis of that branch type; a `ThreeWindingTransformer` dataset adds a `winding` axis, one slice per circuit, zero for an unavailable circuit.
    A branch that a network reduction removed has no row, since the solved data does not hold its flow.
    The row of a controlled transformer circuit comes from its solved tap ratio or phase shift, not from the PSY component.
  - The LCC taps and thyristor angles of AC data, and whether the DC voltage is the scheduled one, on the `TwoTerminalLCCLine` axis.
  - The active power, reactive power and DC voltage of each converter of a DC network, on the `vsc_converter` axis.
  - The settings of the devices that the solve controls, on the `controlled_device` axis.
  - `PowerFlowGeneratorReactivePower__<machine type>`, on the axis `<machine type>__reactive_power`.
  - `PowerFlowGeneratorActivePower__<machine type>`, on the axis `<machine type>__active_power`.

The converter datasets and the device settings are on a label axis, so their names are the entry type alone.

`PowerFlowConverged` is on the time axis only, and the `solver_stats` table holds the convergence and iteration count of each step.
The artifact holds no bus injection rows.

The two machine entries hold power in per unit on the system base, one dataset per machine type, with the machine names sorted, as the file parser writes them.
Both list every available `Generator`, `Storage`, `Source` and `SynchronousCondenser` at a bus that the power flow network keeps ([`generator_output_rows`](@ref)).
The row of a machine holds its share of the solved power where that power is a state of the solve at its bus, and its setpoint elsewhere.
A time step whose AC solve failed holds NaN in every machine row.
DC data writes `PowerFlowGeneratorActivePower` only, and no voltage magnitudes or reactive flows.
[Setpoints and the Outputs Artifact](@ref) gives the rules of the rows and of the loader.

## Capabilities relevant to developers

  - **AC formulations** — polar power balance (default), rectangular power balance, and
    mixed current–power balance ([`ACMixedPowerFlow`](@ref)).
  - **AC solvers** — Newton–Raphson, trust region, Levenberg–Marquardt; robust homotopy
    and gradient descent on polar only.
  - **DC** — bus-angle DC, PTDF, and virtual PTDF; multi-period DC is supported.
  - **HVDC** — LCC line-commutated converters on all three AC formulations; VSC/HVDC
    models per package tests and docs.
  - **Post-processing** — optional reactive-power limit enforcement, PSS/e export via
    [`PSSEExportPowerFlow`](@ref), loss and voltage-stability factors (polar only).

For formulation and solver selection at scale, see
[How to choose an AC formulation and solver](@ref choose-ac-formulation-and-solver).

## Power flow in the loop ([PowerSimulations.jl](https://sienna-platform.github.io/PowerSimulations.jl/stable/))

There is a third integration pattern that does **not** call `solve_power_flow` from
user code directly, but still exercises the same solvers inside `PowerFlows.jl`.

In production-cost, unit commitment, and economic-dispatch workflows,
[PowerSimulations.jl](https://sienna-platform.github.io/PowerSimulations.jl/stable/)
(PSI) can run an AC (or DC) power
flow **after each optimization interval** while a simulation is executing. This is
often called *power flow in the loop* (or *in-the-loop* PF).

### How PSI wires it

 1. You pass a [`PowerFlowEvaluationModel`](@ref) (for example
    [`ACPowerFlow`](@ref) with an optional [`PSSEExportPowerFlow`](@ref) exporter)
    into a PSI [`NetworkModel`](@extref PowerSimulations.NetworkModel) via the
    `power_flow_evaluation` keyword.
 2. During `build!` / `execute!`, PSI constructs a [`PowerFlowData`](@ref) container
    (see `make_power_flow_container` in the source) and maps UC/ED decision variables
    (dispatch, load, storage, etc.) into PF injection data for each time step.
 3. At the appropriate point in the simulation, PSI calls `solve_power_flow!` on
    that container — the same in-place solve used internally by standalone AC
    solves — then copies voltages, angles, and branch flows into **auxiliary variables**
    on the optimization results (for example `PowerFlowVoltageMagnitude__ACBus`,
    `PowerFlowBranchActivePowerFromTo__Line`).

So from a `PowerFlows.jl` maintainer's perspective, in-the-loop usage is still
`PowerFlowEvaluationModel` + `solve_power_flow!` on `PowerFlowData`; PSI owns the
scheduling, input mapping, and exposure of results to the simulation interface.

### Why it matters for PF development

  - Changes to residual/Jacobian setup, multi-period behavior, LCC handling, or
    convergence reporting can surface in PSI simulations even when standalone
    `solve_power_flow` tests still pass.
  - PSI currently rejects some PF options in this path (for example network
    reductions on in-the-loop containers); see `check_network_reduction` in
    PowerSimulations.
  - The UC stage still optimizes over its own network model (commonly PTDF); the
    in-loop AC solve is a **post-optimization evaluation** on the committed dispatch,
    not a feedback loop into the MILP/LP. PSI `use_slacks` on the network model
    refers to slack variables in the **optimization** formulation, not to AC/PTDF
    reconciliation.

### Learn more in PowerSimulations

PSI documents the end-to-end workflow (template setup, auxiliary variables, comparing
PTDF UC flows to AC in-loop flows) in its tutorial
[Running Power Flow In The Loop with Unit Commitment](@extref uc-inloop-pf).

Standalone PF examples and formulation trade-offs remain in the
[Solving a Power Flow](@ref) tutorial and the Explanation pages (for example
[Evaluation Models vs. Solver Algorithms](@ref)).

## Related reading

  - [Evaluation Models vs. Solver Algorithms](@ref)
  - [Mixed Current-Power Balance Formulation](@ref)
  - [Line-Commutated Converter (LCC) Implementations](@ref)
  - [Public API](@ref) — evaluation models and `solve_*` entry points

# Loads at Low Voltage

A constant-power load draws more current as its voltage falls: ``I = P_0/V``. Real loads do not do
this at a very low voltage, and a stressed case can have no solution because of it. Commercial tools
reduce the load below a threshold voltage. `PowerFlows.jl` does the same when you select a low-voltage
load model.

## Select a model

```julia
params = SolutionParameters(; low_voltage_load_model = EllipticalLoadModel(; v_break = 0.7))
pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = params)
```

| Model                                   | Constant-power load below `v_break`                   | Constant-current load                                   |
|:--------------------------------------- |:----------------------------------------------------- |:------------------------------------------------------- |
| [`StrictConstantPower`](@ref) (default) | ``P_0``                                               | does not change                                         |
| [`EllipticalLoadModel`](@ref)           | ``P_0\, u\sqrt{4u - 3u^2}``, with ``u = V/v_{break}`` | ``I_0\sqrt{2u - u^2}`` below 0.5 pu, with ``u = V/0.5`` |
| [`ConstantImpedanceLoadModel`](@ref)    | ``P_0\, u^2``                                         | does not change                                         |

The same factor applies to the reactive power. A constant-impedance load never changes.

`EllipticalLoadModel` is the model of PSS/E, where `v_break` is the solution parameter `PQBRAK`.
[`read_solution_parameters`](@ref) selects it with the `PQBRAK` of the case file, and the PSS/E export
writes `v_break` back. A `PQBRAK` of zero selects `StrictConstantPower`. A `PQBRAK` below 0 or above 1
throws an `ArgumentError`.

PSS/E has two rules for a low voltage:

  - It reduces a constant-power load below `PQBRAK`. At a voltage of 0.0, the load draws no current.
  - It reduces a constant-current load below 0.5 pu. At a voltage of 0.0, the load draws no current.

The shape of these curves between the threshold and zero is the choice of PowerFlows. It was not
compared with a PSS/E solution.

The PSS/E file always holds the nominal load. A PSS/E reader reduces that load again, so a reduced
load in the file would be reduced two times. After an AC solve with the default model, the export
writes `PQBRAK = 0`. The reader then never reduces a constant-power load. It still reduces a
constant-current load below 0.5 pu. An export without a solve writes the format default,
`PQBRAK = 0.7`.

The export logs one warning when the file does not give the result of the solve:

  - `StrictConstantPower`: a bus with a constant-current load is below 0.5 pu.
  - `ConstantImpedanceLoadModel`: a bus with a constant-power load is below `v_break`, or a bus with a
    constant-current load is below 0.5 pu.

The export does not warn for `EllipticalLoadModel`.

The equation of `EllipticalLoadModel`
is the ellipse that is zero at ``V = 0`` and meets the nominal load with the same value and the
same slope. The slope of `ConstantImpedanceLoadModel` jumps at `v_break`, so Newton can need more
iterations near the threshold.

## Read the result

  - The `P_load` and `Q_load` columns give the load that each bus draws, not the nominal load.
  - A solve that reduces a load logs a warning with the total reduction and the buses.
  - [`write_outputs`](@ref) writes the reduction of each bus and time step, in per unit on the system
    base. The datasets are
    [`PowerFlowLoadActivePowerReduction`](@ref PowerFlows.PowerFlowLoadActivePowerReduction) and
    [`PowerFlowLoadReactivePowerReduction`](@ref PowerFlows.PowerFlowLoadReactivePowerReduction).
    A positive value is a reduction. The nominal load is the drawn load plus the reduction. A failed
    time step holds NaN. The artifact holds these datasets only when a converged time step has a
    reduction, so never with `StrictConstantPower`.

!!! warning
    
    A solution with a reduced load does not serve the full demand. It can hide a voltage collapse. Keep
    the default model for a loadability or PV-curve study.

## Limits

  - [`GeneralizedAdmittanceACPowerFlow`](@ref) does not support a low-voltage load model.
  - The rectangular formulation rejects a solution with a PQ voltage outside `vm_validation_range`, which
    starts at 0.5 pu. Lower it for a case with lower voltages.
  - A FACTS device that no device control enrolls cannot hold a reactive power with a low-voltage load
    model. The solve would reduce it as a load, so `PowerFlows.jl` throws an error.
  - Each constant-power withdrawal counts as a load. This includes the losses of a synchronous condenser.

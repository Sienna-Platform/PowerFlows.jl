# Internal - Solvers and Utilities

```@meta
CurrentModule = PowerFlows
DocTestSetup  = quote
    using PowerFlows
end
```

## Iterative Methods

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "power_flow_method.jl",
    "elimination_order.jl",
    "minimum_fill_order.jl",
    "bus_rotation.jl",
    "gradient_descent_ac_power_flow.jl",
]
```

## Fast/Fixed Decoupled Newton-Raphson

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "fast_decoupled_matrices.jl",
    "fast_decoupled_method.jl",
    "staged_handoff.jl",
]
```

## Robust Homotopy Method

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "RobustHomotopy/homotopy_hessian.jl",
    "RobustHomotopy/robust_homotopy_method.jl",
]
```

## Levenberg-Marquardt Method

```@autodocs
Modules = [PowerFlows]
Public = true
Private = true
Pages = [
    "levenberg-marquardt.jl",
]
```

## Discrete Control Devices

```@autodocs
Modules = [PowerFlows]
Public = true
Private = true
Pages = [
    "discrete_control/controlled_devices.jl",
    "discrete_control/control_metadata.jl",
    "inner_control/results.jl",
]
```

## In-Newton Control Engine

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "inner_control/control_types.jl",
    "inner_control/control_rows.jl",
    "inner_control/kernels.jl",
    "inner_control/polar_terms.jl",
    "inner_control/control_table.jl",
    "inner_control/epsilon_continuation.jl",
    "inner_control/solution_checks.jl",
    "inner_control/rect_mixed_terms.jl",
    "inner_control/discrete_tier.jl",
]
```

# Linear Algebra Backends

## Robust Homotopy

```@autodocs
Modules = [PowerFlows]
Public = true
Private = true
Pages = [
    "RobustHomotopy/HessianSolver/cholesky_solver.jl",
    "RobustHomotopy/HessianSolver/fixed_structure_CHOLMOD.jl",
]
```

## Newton-Raphson

```@autodocs
Modules = [PowerFlows]
Public = true
Private = true
Pages = [
    "linear_solver_backend.jl",
    "LinearSolverCache/klu_linear_solver.jl",
    "LinearSolverCache/linear_solver_cache.jl",
]
```

## Solver Diagnostics

```@autodocs
Modules = [PowerFlows]
Public = true
Private = true
Pages = [
    "residual_condition_diagnostics.jl",
]
```

# Misc.

## PSSE Export

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "psse_export.jl",
    "psse_solution_records.jl",
]
```

## Post-Processing

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "post_processing.jl",
]
```

## Power Systems Utilities

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "powersystems_utils.jl",
]
```

## Common Utilities and Definitions

```@autodocs
Modules = [PowerFlows]
Public = false
Private = true
Pages = [
    "common.jl",
    "definitions.jl",
    "psi_utils.jl",
]
```

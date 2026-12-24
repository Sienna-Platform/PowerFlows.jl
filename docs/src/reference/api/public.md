# Public API

```@meta
CurrentModule = PowerFlows
DocTestSetup  = quote
    using PowerFlows
end
```

## Power Flow Evaluation Models and AC Solvers

For a conceptual overview, see
[Evaluation Models vs. Solver Algorithms](@ref).

```@autodocs
Modules = [PowerFlows]
Public = true
Private = false
Pages = [
    "power_flow_types.jl",
    "solution_parameters.jl",
]
```

## Flow Reporting

`FlowReporting` is bound to a module by `@scoped_enum`, which the `Public = true` filter
over `definitions.jl` below does not collect, so it is registered here by name.

```@docs
FlowReporting
```

## Solving Power Flows

```@autodocs
Modules = [PowerFlows]
Public = true
Private = false
Pages = [
    "definitions.jl",
    "solve_dc_power_flow.jl",
    "solve_ac_power_flow.jl",
    "ac_power_flow_residual.jl",
    "ac_power_flow_jacobian.jl",
    "rectangular_ci_setup.jl",
    "rectangular_ci_power_flow_residual.jl",
    "rectangular_ci_power_flow_jacobian.jl",
    "power_flow_method.jl",
    "gradient_descent_ac_power_flow.jl",
    "post_processing.jl"
]
```

## Continuation Power Flow

```@autodocs
Modules = [PowerFlows]
Public = true
Private = false
Pages = [
    "continuation_power_flow.jl",
]
```

## PSSE Export

```@autodocs
Modules = [PowerFlows]
Public = true
Private = false
Pages = [
    "psse_export.jl",
    "psse_solution_records.jl",
]
```

## Outputs Artifact

```@autodocs
Modules = [PowerFlows]
Public = true
Private = false
Pages = [
    "outputs/write_outputs.jl",
    "outputs/load_outputs.jl",
]
```

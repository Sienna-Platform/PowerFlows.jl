# Folds, Voltage Collapse, and Solver Diagnostics

An AC power flow can fail to converge because of a poor starting point — a
*numerical* difficulty, addressed by robust solvers such as
[`TrustRegionACPowerFlow`](@ref), [`LevenbergMarquardtACPowerFlow`](@ref), or
[`RobustHomotopyPowerFlow`](@ref) — or because the requested operating point
**has no solution**, a *physical* limit no solver can overcome. The second case
is a **fold**. This page explains the term and the per-iteration diagnostics
that recognize it.

## What is a fold?

Write the power flow equations as $F(x; p) = 0$, where $x$ collects the bus
voltage states and $p$ is a scalar that *stresses* the system — typically total
load. At light loading there is a well-behaved high-voltage solution and a
second, lower-voltage one; as $p$ increases the two drift toward each other.
Plotting a bus voltage magnitude against $p$ traces the **PV (nose) curve**:

```text
 |V|
  │   ── high-voltage (operable) branch
  │ ╱                       ╲
  │╱                          ● ← fold / nose: the two branches meet
  │                         ╱     (maximum loadability p*)
  │   ── low-voltage branch
  └────────────────────────────── p (loading)
                            p*
```

At the **fold** (the nose, loading $p^*$) the two solutions coalesce and, for
$p > p^*$, vanish: no (real) power flow solution exists. Mathematically this is
a **saddle-node bifurcation**, whose defining feature is that the Jacobian
$J = \partial F / \partial x$ becomes **singular** — its smallest eigenvalue
passes through zero. The fold is the classical static **voltage-collapse** limit.

## Why a fold breaks the solver

Newton-type methods solve a linear system with $J$ at every iteration. Near the
fold $J$ becomes ill-conditioned and finally singular: the step
$\Delta x = -J^{-1} F$ blows up and the iteration diverges, or the solver
crosses onto the **low-voltage branch** and "converges" to a physically
meaningless solution. Both look like ordinary non-convergence, but more
iterations or a more robust solver cannot help — the operating point is
infeasible. Recognizing the fold lets you report *"past the loadability
limit"* instead of returning a bad root or burning the iteration budget.

## How PowerFlows.jl detects a fold

The smallest-magnitude eigenvalue of the Jacobian is the standard proximity
indicator: it tends to zero at the fold, and its real part changes sign when an
iterate crosses onto the other branch.

PowerFlows.jl computes this eigenvalue on the bus-voltage **Schur complement**
$S$ of the Jacobian — the bus block left after projecting out the LCC/HVDC
converter states (with no converters, $S = J$). $S$ is never formed or
factorized: inverse iteration (KrylovKit) finds the largest-magnitude
eigenvalue $\mu$ of $S^{-1}$ through a factorization of the *full* $J$ — each
Arnoldi matvec is one back-solve — and reports $\lambda_{\min}(S) = 1/\mu$. The
per-iteration cost is one numeric refactorization of $J$ plus the eigensolve,
shared by the log line and the bail-out. (LM keeps a small dedicated KLU factor
of $J$, since its solver factorizes the augmented least-squares system
instead.) Because $J$ is non-symmetric, $\lambda_{\min}$ may be complex; the
fold signal is the sign of its real part.

Two opt-in settings expose this. Both are off by default and add cost only when
enabled.

### `log_solver_diagnostics` — observe the approach

A constructor keyword on the formulation. Each iteration emits an `@info` line
with $\lVert F\rVert_\infty$ (and the bus/equation where it is attained), the
condition estimate $\hat\kappa(J)$, $\lambda_{\min}(S)$, the monitored
$\operatorname{sign}(\det J)$, and the residual contraction ratio. Watching
$\lambda_{\min}(S)$ shrink toward zero is a direct view of an iterate nearing a
fold.

```julia
pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; log_solver_diagnostics = true)
solve_power_flow(pf, sys)
# [ Info: NR iter 3: ‖F‖_∞ = 0.04211 at bus 8 (Q), κ̂(J) = 1830.0,
#         λ_min(S) = 0.5217 (|λ_min| = 0.5217), sign(det J) = +, contraction = 0.231
```

$\hat\kappa(J)$ is available only on the KLU backend; other backends print
`n/a`. Pin `linear_solver = "KLU"` in `solution_parameters` if you need it on
platforms whose default is AppleAccelerate.

### `stop_at_fold` — abort at the fold

Passed through `solution_parameters`. The solver stops as soon as it sees a fold
signature — $\operatorname{sign}(\det J)$ flips between iterations, or the
Jacobian is outright singular — and returns *not converged* with a warning,
rather than continuing toward divergence or the low-voltage branch.

$\det J$ is not formed. The monitor borders $J$ as $M = \begin{pmatrix} J & b \\
c^{\mathsf T} & d\end{pmatrix}$ for fixed generic $b$, $c$, $d$, so that
$g = 1/(d - c^{\mathsf T}J^{-1}b) = \det J / \det M$. Since $\det M$ is a fixed
smooth function, *flips* of $\operatorname{sign}(g)$ are flips of
$\operatorname{sign}(\det J)$, and $g$ costs one back-solve against the
factorization that iteration already has. A flip of $g$ can also come from
$\det M$ crossing zero, which says nothing about $J$; two independent borderings
separate the cases, since a genuine singularity of $J$ flips both on the same
step while a degenerate bordering flips only its own. The degenerate one is
re-picked and the solve continues.

```julia
pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
    solution_parameters = SolutionParameters(; stop_at_fold = true))
data = PowerFlowData(pf, sys)
converged = solve_power_flow!(data)   # false at a fold, with a voltage-collapse warning
```

`stop_at_fold` is supported by [`NewtonRaphsonACPowerFlow`](@ref),
[`TrustRegionACPowerFlow`](@ref), and [`LevenbergMarquardtACPowerFlow`](@ref),
on every AC formulation (polar, rectangular, and mixed-CPB, with or without
HVDC).

## Follow the solution to the nose

A solve that fails does not tell how far the fold is.
[`solve_continuation_power_flow`](@ref) answers that question: it starts from the solved base case and follows that solution as the power from a source to a sink increases, up to the nose.

The source and the sink are generators and loads of the system.
In the source the generators give more power, and in the sink the loads draw more.
A generator in the sink gives less, and a load in the source draws less.
Each component takes a part of the transfer in proportion to its active power at the solved base case, and a load keeps its power factor.
The reference bus supplies the change of the losses.
In a large transfer these can be high, and then the network around the reference bus can set the limit.

One call follows one path.
For another transfer, or for the system after an outage, call the function again.

The injections at a loading $\lambda$ are `base + λ * direction`.
The direction comes from the source and the sink, and a loading of 1 is a transfer equal to the constant-power load of the system.
[`solve_continuation_power_flow!`](@ref) takes another `direction`, with a value for each bus.
With a `low_voltage_load_model`, the load of the path is the nominal load: at a low voltage the bus draws less.

Each step has a predictor and a corrector.
The predictor goes along the tangent of the path.
The corrector solves the power flow equations together with one more equation, which fixes the distance along the tangent (pseudo-arclength continuation):

```math
\begin{pmatrix} J & \partial F / \partial \lambda \\ c^{\mathsf T} & d \end{pmatrix}
\begin{pmatrix} \Delta x \\ \Delta \lambda \end{pmatrix} = -\begin{pmatrix} F \\ g \end{pmatrix}
```

This matrix stays regular at the fold, where $J$ is singular.
So the path goes through the nose, and the nose is located where the $\lambda$ part of the tangent changes sign.

A long step can end on another solution of the same equations.
So a step is refused, and tried again with half the length, when the corrector changes a voltage magnitude or angle by more than a quarter of the largest change that the tangent predicts for them.
This makes such a change of solution unlikely, but it is not a proof.

The keywords `step` and `max_step` set the distance between the points.
The nose is located inside its step, so in general its loading does not depend on that distance.
It does in two cases: when a step ends on another solution, and when the loading has more than one maximum along the path and a step passes over the first one.
Use a smaller `step` and `max_step` to check a result.
The path can also stop before the nose: then [`has_nose`](@ref) is `false`, and [`get_stop_reason`](@ref) gives the reason.

This example moves power from all the generators to all the loads, so the load of the whole system grows:

```julia
using PowerFlows, PowerSystems, PowerSystemCaseBuilder
sys = build_system(PSITestSystems, "c_sys14"; add_forecasts = false)
data, path = solve_continuation_power_flow(
    ACPolarPowerFlow(), sys;
    source = get_components(Generator, sys),
    sink = get_components(StaticLoad, sys),
)
[(get_transfer(p), get_bus_magnitude(p)[14]) for p in get_points(path)]
```

The loads draw 259 MW in the base case.
The path has 12 points; these are six of them:

| Transfer (MW) | Voltage of bus 14 |           |
|:------------- |:----------------- |:--------- |
| 0.0           | 1.0213            | base case |
| 119.3         | 0.9943            |           |
| 328.1         | 0.9390            |           |
| 571.7         | 0.8526            |           |
| 776.8         | 0.7075            |           |
| 784.9         | 0.6764            | nose      |

`data` holds the base case after the call.
[`set_continuation_point!`](@ref) moves it to a point of the path, with the injections, voltages and branch flows of that loading:

```julia
set_continuation_point!(data, path, length(get_points(path)))
```

The nose is the limit of the power flow equations alone: the path does not check generator limits, so the real limit can be lower.
[`solve_continuation_power_flow!`](@ref) lists the options that it does not support.

## Caveats

  - The sign-flip test is a **practical signature, not a rigorous bifurcation
    test**: it stops a solve wandering into a collapse region; it does not
    certify the exact loadability limit.
    [`solve_continuation_power_flow`](@ref) locates the fold itself, without generator limits.
  - The per-iteration cost is justified on hard or near-collapse cases — not
    something to leave on for routine, well-conditioned solves.
  - A `stop_at_fold` abort returns `false` like any other non-convergence; the
    distinguishing detail is the fold/voltage-collapse warning in the log.

## See also

[`NewtonRaphsonACPowerFlow`](@ref), [`TrustRegionACPowerFlow`](@ref),
[`LevenbergMarquardtACPowerFlow`](@ref), [`RobustHomotopyPowerFlow`](@ref),
[`solve_continuation_power_flow`](@ref),
[Evaluation Models vs. Solver Algorithms](@ref),
[How to choose an AC formulation and solver](@ref choose-ac-formulation-and-solver).

# LCC Second Derivatives (Hessian Blocks)

```@meta
CurrentModule = PowerFlows
```

This page derives the second derivatives needed to extend the
[`RobustHomotopyPowerFlow`](@ref) Hessian assembly (and the spectral-radius
diagnostic) to systems with LCC HVDC lines. It is a companion to
[lcc_model.md](lcc_model.md), which lays out the residual and Jacobian rows.

The homotopy Hessian computes

```math
H(x) = t_k \left( J(x)^\top J(x) + \sum_k F_k(x)\, \nabla^2 F_k(x) \right) + (1-t_k)\, \text{diag}(\mathbb{1}_{\text{PQ }V}).
```

The `J^\top J` term and the network-only `∑ F_k ∇² F_k` block are already
handled by [`_update_hessian_matrix_values!`](@ref) in `homotopy_hessian.jl`. The
missing piece is the LCC contribution to `∑ F_k ∇² F_k`. This page enumerates
those contributions.

## Notation and setup

For one LCC, write the rectifier-side and inverter-side AC variables as
`(V_r, t_r, α_r)` and `(V_i, t_i, α_i)`, and let

```math
K := \frac{\sqrt{6}}{\pi}, \qquad
\beta_s := \frac{x_s\, I_{dc}}{\sqrt{2}} \quad (s \in \{r, i\}),
```

with `I_dc > 0` the (constant during the solve) DC-line current magnitude and
`x_s` the side-`s` transformer reactance. Define the `arccos` arguments

```math
u_r(V_r, t_r, \alpha_r) = \cos\alpha_r - \frac{\beta_r}{V_r\, t_r},
\qquad
u_i(V_i, t_i, \alpha_i) = -\cos\alpha_i - \frac{\beta_i}{V_i\, t_i}.
```

(`u_i` differs from `u_r` only by the sign convention — the helper
`_calculate_ϕ_lcc` is called with `-I_dc` on the inverter, which flips the
overall sign of the bracket.) Then `cos\phi_s = u_s` and
`\sin\phi_s = \sqrt{1 - u_s^2} \ge 0` strictly in the interior.

All formulas below are the **interior** formulas (`\sin\phi_s` bounded away
from 0). The clamp regime is handled in [a separate section](#clamp-regime).

## First derivatives of `u_s`

Useful intermediate quantities (rectifier shown; inverter differs only in
sign of `α` terms):

```math
\begin{aligned}
\frac{\partial u_r}{\partial V_r} &= \frac{\beta_r}{V_r^2 t_r}, &
\frac{\partial u_r}{\partial t_r} &= \frac{\beta_r}{V_r\, t_r^2}, &
\frac{\partial u_r}{\partial \alpha_r} &= -\sin\alpha_r, \\
\frac{\partial u_i}{\partial V_i} &= \frac{\beta_i}{V_i^2 t_i}, &
\frac{\partial u_i}{\partial t_i} &= \frac{\beta_i}{V_i\, t_i^2}, &
\frac{\partial u_i}{\partial \alpha_i} &= +\sin\alpha_i.
\end{aligned}
```

Second derivatives of `u_s`:

```math
\begin{aligned}
\frac{\partial^2 u_s}{\partial V_s^2} &= -\frac{2\beta_s}{V_s^3 t_s}, &
\frac{\partial^2 u_s}{\partial t_s^2} &= -\frac{2\beta_s}{V_s\, t_s^3}, &
\frac{\partial^2 u_s}{\partial V_s\,\partial t_s} &= -\frac{\beta_s}{V_s^2 t_s^2}, \\
\frac{\partial^2 u_r}{\partial \alpha_r^2} &= -\cos\alpha_r, &
\frac{\partial^2 u_i}{\partial \alpha_i^2} &= +\cos\alpha_i, &
\frac{\partial^2 u_s}{\partial V_s\,\partial \alpha_s} = \frac{\partial^2 u_s}{\partial t_s\,\partial \alpha_s} &= 0.
\end{aligned}
```

(Sign of `\partial^2 u/\partial V \partial t`: `\partial u/\partial V = \beta/(V^2 t)`, so `\partial^2 u/\partial V \partial t = \beta/V^2 \cdot \partial(1/t)/\partial t = -\beta/(V^2 t^2)`. Easy to miss.)

## Active power: closed form and Hessian

In the interior, the chain term in the `dP/d·` Jacobians cancels exactly
against the leading factor, and `P_s` reduces to a particularly clean form:

```math
P_r = V_r t_r\, K I_{dc} \cos\phi_r = K I_{dc}\,(V_r t_r \cos\alpha_r - \beta_r),
\qquad
P_i = K I_{dc}\,(-V_i t_i \cos\alpha_i - \beta_i).
```

That is, `P_s` is **linear in the bilinear coordinate `V_s t_s`** with an
`α_s`-dependent coefficient, plus a constant. So its Hessian has only three
non-zero entries (one mixed `V·t` term and the pure `α·α`, `V·α`, `t·α`
terms):

**Rectifier (`P_r`):**

```math
\begin{aligned}
\frac{\partial^2 P_r}{\partial V_r^2} = \frac{\partial^2 P_r}{\partial t_r^2} &= 0, \\
\frac{\partial^2 P_r}{\partial V_r\,\partial t_r} &= K I_{dc} \cos\alpha_r, \\
\frac{\partial^2 P_r}{\partial V_r\,\partial \alpha_r} &= -K I_{dc}\, t_r \sin\alpha_r, \\
\frac{\partial^2 P_r}{\partial t_r\,\partial \alpha_r} &= -K I_{dc}\, V_r \sin\alpha_r, \\
\frac{\partial^2 P_r}{\partial \alpha_r^2} &= -K I_{dc}\, V_r t_r \cos\alpha_r.
\end{aligned}
```

**Inverter (`P_i`):** same shape, opposite sign on every entry (since
`P_i = -K I_{dc} (V_i t_i \cos\alpha_i + \beta_i)`):

```math
\begin{aligned}
\frac{\partial^2 P_i}{\partial V_i^2} = \frac{\partial^2 P_i}{\partial t_i^2} &= 0, \\
\frac{\partial^2 P_i}{\partial V_i\,\partial t_i} &= -K I_{dc} \cos\alpha_i, \\
\frac{\partial^2 P_i}{\partial V_i\,\partial \alpha_i} &= +K I_{dc}\, t_i \sin\alpha_i, \\
\frac{\partial^2 P_i}{\partial t_i\,\partial \alpha_i} &= +K I_{dc}\, V_i \sin\alpha_i, \\
\frac{\partial^2 P_i}{\partial \alpha_i^2} &= +K I_{dc}\, V_i t_i \cos\alpha_i.
\end{aligned}
```

## Reactive power: derivation and Hessian

The reactive power includes the commutation overlap (see [lcc_model.md](lcc_model.md)). It has
the same form at the rectifier and at the inverter, with the extinction angle as `\alpha_i`. With
`w := V_s t_s` and the overlap end angle `d`,

```math
\cos d = \cos\alpha_s - \varepsilon, \qquad \varepsilon := \frac{2\beta_s}{w}, \qquad
Q_s = \frac{K I_{dc}\, w}{4\,\varepsilon}\, W, \qquad W := 2(d - \alpha_s) + \sin 2\alpha_s - \sin 2d .
```

The first partials follow from `\partial d/\partial w = -\varepsilon/(w \sin d)` and
`\partial d/\partial \alpha_s = \sin\alpha_s/\sin d`:

```math
\begin{aligned}
\frac{\partial Q_s}{\partial w} &= \frac{2 Q_s}{w} - K I_{dc} \sin d, \\
\frac{\partial Q_s}{\partial \alpha_s}
&= \frac{K I_{dc}\, w}{\varepsilon} \sin\alpha_s\,(\sin d - \sin\alpha_s)
= K I_{dc}\, w \sin\alpha_s \cot m, \qquad m := \frac{\alpha_s + d}{2} .
\end{aligned}
```

The last form uses `\varepsilon = \cos\alpha_s - \cos d = 2 \sin m \sin(\delta/2)` with
`\delta := d - \alpha_s`. It has no cancellation for a small overlap. The same identity gives

```math
Q_s = K I_{dc}\, w \left[\cos\tfrac{\delta}{2} \sin m + \frac{\delta - \sin\delta}{4 \sin m \sin(\delta/2)}\right],
```

which goes to `K I_{dc} w \sin\alpha_s` when `x_s` goes to zero. The code uses these forms.

Differentiating once more:

```math
\begin{aligned}
\frac{\partial^2 Q_s}{\partial w^2}
&= \frac{2 Q_s}{w^2} - \frac{2 K I_{dc} \sin d}{w} + \frac{K I_{dc}\,\varepsilon \cot d}{w}, \\
\frac{\partial^2 Q_s}{\partial w\,\partial \alpha_s}
&= K I_{dc} \sin\alpha_s\,(2 \cot m - \cot d), \\
\frac{\partial^2 Q_s}{\partial \alpha_s^2}
&= K I_{dc}\, w \left[\cos\alpha_s \cot m - \frac{\sin\alpha_s \cos(\delta/2)}{\sin m \sin d}\right].
\end{aligned}
```

The chain rule for `w = V_s t_s` gives the block in the solver coordinates:

```math
\begin{aligned}
\frac{\partial^2 Q_s}{\partial V_s^2} &= t_s^2 \frac{\partial^2 Q_s}{\partial w^2}, &
\frac{\partial^2 Q_s}{\partial t_s^2} &= V_s^2 \frac{\partial^2 Q_s}{\partial w^2}, &
\frac{\partial^2 Q_s}{\partial V_s\,\partial t_s}
&= \frac{\partial Q_s}{\partial w} + w \frac{\partial^2 Q_s}{\partial w^2}, \\
\frac{\partial^2 Q_s}{\partial V_s\,\partial \alpha_s}
&= t_s \frac{\partial^2 Q_s}{\partial w\,\partial \alpha_s}, &
\frac{\partial^2 Q_s}{\partial t_s\,\partial \alpha_s}
&= V_s \frac{\partial^2 Q_s}{\partial w\,\partial \alpha_s}.
\end{aligned}
```

## Hessian contributions per residual row

Per LCC, the residual rows that depend on LCC state and contribute to
`∑_k F_k \nabla^2 F_k` are:

| Row                                           | What it contains                                   | `\nabla^2 F_k` (LCC block)                                          |
|:--------------------------------------------- |:-------------------------------------------------- |:------------------------------------------------------------------- |
| `F_{P, f_b}` (bus-`f_b` active power balance) | adds `+P_r(V_r, t_r, \alpha_r)` to the network sum | `\nabla^2 P_r`                                                      |
| `F_{Q, f_b}` (bus-`f_b` reactive balance)     | adds `+Q_r(V_r, t_r, \alpha_r)`                    | `\nabla^2 Q_r`                                                      |
| `F_{P, t_b}` (bus-`t_b` active power balance) | adds `+P_i(V_i, t_i, \alpha_i)`                    | `\nabla^2 P_i`                                                      |
| `F_{Q, t_b}` (bus-`t_b` reactive balance)     | adds `+Q_i(V_i, t_i, \alpha_i)`                    | `\nabla^2 Q_i`                                                      |
| `F_{t_r}` (setpoint constraint)               | `\pm P_{r\text{ or }i} - P_{\text{set}}`           | `\pm \nabla^2 P_{r\text{ or }i}` (sign per `setpoint_at_rectifier`) |
| `F_{t_i}` (DC line balance)                   | `P_r + P_i - R_{dc} I_{dc}^2`                      | `\nabla^2 P_r + \nabla^2 P_i`                                       |
| `F_{\alpha_r}`, `F_{\alpha_i}`                | `\alpha_s - \alpha_{s,\min}` (linear)              | `0`                                                                 |

So the additive contribution to the Hessian from LCC `\ell` is

```math
\begin{aligned}
H_\ell &= F_{P, f_b}\, \nabla^2 P_r \;+\; F_{Q, f_b}\, \nabla^2 Q_r \\
       &\quad + F_{P, t_b}\, \nabla^2 P_i \;+\; F_{Q, t_b}\, \nabla^2 Q_i \\
       &\quad + F_{t_r}\, \nabla^2 P_{r\text{ or }i}^{\;(\pm)} \;+\; F_{t_i}\,(\nabla^2 P_r + \nabla^2 P_i).
\end{aligned}
```

Each `\nabla^2 P_s` and `\nabla^2 Q_s` has support only on its own
side's `(V_s, t_s, \alpha_s)` columns/rows — the rectifier block and the
inverter block of a single LCC do not share any second-derivative entries
(they share **no** state variables, only constants like `I_{dc}` and
`R_{dc}`, which are not differentiated). The two sides are therefore
combined as a block-diagonal pair within each LCC's 6×6 LCC-state block.

## Sparsity pattern of the LCC Hessian block

For LCC `\ell` with rectifier-side bus `f_b` and inverter-side bus `t_b`,
the state coordinates touched are

```math
(V_{f_b}, \theta_{f_b}, V_{t_b}, \theta_{t_b}, t_r, t_i, \alpha_r, \alpha_i).
```

The Hessian contributions above touch only `V_{f_b}, t_r, \alpha_r` and
`V_{t_b}, t_i, \alpha_i` (the `\theta` coordinates do not appear in any
LCC residual). The added sparse structure is therefore two 3×3 dense
blocks (one per side), embedded into the global Hessian at the
appropriate row/column indices:

  - **Rectifier block:** rows/cols `\{V_{f_b}, t_r, \alpha_r\}` →
    `\partial^2 (\text{linear comb of } P_r, Q_r)`.
  - **Inverter block:** rows/cols `\{V_{t_b}, t_i, \alpha_i\}` →
    `\partial^2 (\text{linear comb of } P_i, Q_i)`.

The new structural entries needed for the LCC Hessian are
`(V_{f_b}, t_r)`, `(V_{f_b}, \alpha_r)`, `(t_r, t_r)`, `(t_r, \alpha_r)`,
`(\alpha_r, \alpha_r)` (and symmetric), plus the analogous inverter
block on `(V_{t_b}, t_i, \alpha_i)`. None of these come from
*network-only* rows of `J` (which have no `t` or `\alpha` columns at all).
But the Jacobian has two other categories of rows that do:

 1. **LCC bus rows** (`P_{f_b}`, `Q_{f_b}`, `P_{t_b}`, `Q_{t_b}`): these
    carry the LCC self-admittance contributions and thus have nonzero
    entries in all of `V`, `t`, and `\alpha` for the relevant side.
 2. **LCC tail rows** (`F_{t_r}`, `F_{t_i}`, `F_{\alpha_r}`,
    `F_{\alpha_i}`): the `F_t` rows depend on `V` (via the chain rule
    through `P_{lcc,from/to}`) and on `t`, `\alpha`; the `F_\alpha` rows
    contain only the unit entry `\partial F_{\alpha_s}/\partial \alpha_s = 1`.

So when `J^\top J` is formed, the columns `V_{f_b}`, `t_r`, `\alpha_r`
all share the LCC bus rows and the `F_{t_r}` / `F_{t_i}` tail rows as
common nonzero positions, which gives `J^\top J` structural entries at
every pairwise combination of those three columns — exactly the
slots the LCC Hessian needs. Same on the inverter side. The
**sparsity pattern of `J^\top J` therefore already covers the LCC
Hessian block** without needing additional structural fill, provided
`A_plus_eq_BT_B!`'s structural-zero preservation continues to hold (it
asserts `colptr` and `rowval` equality on each call). The numeric
updates from `_update_hessian_lcc_contributions!` go into existing
slots.

## Clamp regime

`P_s` and `Q_s` have separate limits.

When `\sin\phi_s <` `LCC_sinϕ_TOLERANCE`, the residual treats `\phi_s` as locally pinned and the
`P_s` helpers drop the chain term. `P_s` becomes linear in `(V_s, t_s)` with no `α`-dependence
(since `\cos\phi_s = \pm 1` constant): the *only* non-zero second partial is
`\partial^2 P_s / \partial V_s \partial t_s = \pm K I_{dc}`.

When `\cos\alpha_s - \varepsilon < -1`, the overlap end angle stays at `d = \pi`. Then
`Q_s = \frac{K I_{dc} w}{4\varepsilon}(2(\pi - \alpha_s) + \sin 2\alpha_s)` is quadratic in `w`, and

```math
\frac{\partial^2 Q_s}{\partial w^2} = \frac{2 Q_s}{w^2}, \qquad
\frac{\partial^2 Q_s}{\partial w\,\partial \alpha_s} = -\frac{2 K I_{dc}}{\varepsilon} \sin^2\alpha_s, \qquad
\frac{\partial^2 Q_s}{\partial \alpha_s^2} = -\frac{K I_{dc}\, w}{\varepsilon} \sin 2\alpha_s .
```

## Side comparison

A compact side-by-side reference for the most error-prone entries:

| Entry                                           | Rectifier (`s = r`)              | Inverter (`s = i`)               |
|:----------------------------------------------- |:-------------------------------- |:-------------------------------- |
| `\partial u_s/\partial \alpha_s`                | `-\sin\alpha_r`                  | `+\sin\alpha_i`                  |
| `\partial^2 u_s/\partial \alpha_s^2`            | `-\cos\alpha_r`                  | `+\cos\alpha_i`                  |
| `\partial^2 P_s/\partial V_s \partial t_s`      | `+K I_{dc} \cos\alpha_r`         | `-K I_{dc} \cos\alpha_i`         |
| `\partial^2 P_s/\partial V_s \partial \alpha_s` | `-K I_{dc} t_r \sin\alpha_r`     | `+K I_{dc} t_i \sin\alpha_i`     |
| `\partial^2 P_s/\partial t_s \partial \alpha_s` | `-K I_{dc} V_r \sin\alpha_r`     | `+K I_{dc} V_i \sin\alpha_i`     |
| `\partial^2 P_s/\partial \alpha_s^2`            | `-K I_{dc} V_r t_r \cos\alpha_r` | `+K I_{dc} V_i t_i \cos\alpha_i` |
| every second partial of `Q_s`                   | same formula both sides          | same formula both sides          |

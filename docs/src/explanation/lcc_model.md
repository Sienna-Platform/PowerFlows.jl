# Line-Commutated Converter (LCC) Implementations

## Implementations in PSSE

In real-world operation, on-load tap changers (OLTCs) adjust transformer taps so that the converter reaches its minimum firing or extinction angle limits (`α_min` or `γ_min`). The objective is to reduce the firing/extinction angle to minimize reactive power (Q) demand.

As OLTCs operate typically over several seconds, the thyristor angles act as fast control. First, the thyristor angles respond to fast power flow changes. Afterwards, the OLTCs are adjusted to keep maintaining the power set point while also minimizing the thyristor angles.

In PSSE, the control using OLTCs is ignored in power flow calculations. Instead, PSSE adjusts the thyristor angles to represent the fast control.
PSSE solves for the rectifier firing angle (`α`) such that `Idc = Iset`, and for the inverter extinction angle (`γ`) such that `Udc = Uset`.
The solver adjusts `α` and `γ` automatically to satisfy these setpoints and only switches control mode if a limit is violated.

OLTC actions are not represented in the load-flow process because they operate on a slower time scale (seconds). The rationale is to provide a starting point for dynamic simulations. The tap positions can be set manually.

For safe operation and to avoid commutation failure, the rectifier should normally operate close to its minimum firing angle (`α_min`) with a small safety margin. Overly broad firing angle settings should be avoided. For example, setting max firing angle to `90°` is too permissive. A narrower range encourages PSSE to adjust taps appropriately.

In PSSE, the variable `VSched` (scheduled DC voltage) represents the DC voltage reference, not the AC-side voltage. If `VSched` is set too low, the inverter will use unnecessarily large extinction angles (`γ`) to transfer power.

Power flow calculation in PSSE often fails to converge with LCC. In this case, it can help to first run the Gauss-Seidel algorithm, then Newton will also converge in PSSE.

## Implementation in Sienna

We implement the control logic of LCC based on the principle of starting at the tap settings, maintaining the thyristor angles inside their limits, and using transformer tap adjustments for active power control where the tap setting cannot transfer the power. This control principle is better suited for representing realistic steady-state grid conditions.

The AC power flow calculation in Sienna is modified to directly solve for tap steps and thyristor angles of the LCC system. To this end, the state vector, the Jacobian matrix, the residuals are modified. The state vector is extended by 4 additional variables for each LCC system, namely 2 for tap positions and 2 for thyristor angles of the rectifier and inverter sides of the LCC system. The Jacobian matrix is extended by additional terms that represent the relevant partial derivatives. The residuals are extended by 4 terms per LCC system to match the additional state variables. The first two account for the active power set point and active power balance in the LCC system using the tap steps. The other two residual terms hold the thyristor angles at their targets. This approach follows the method in Panosyan, A. (2010). Modeling of Advanced Power Transmission System Controllers (PhD dissertation).

LCC extensions are implemented for all three AC formulations —
[`ACPolarPowerFlow`](@ref), [`ACRectangularPowerFlow`](@ref), and
[`ACMixedPowerFlow`](@ref) — with the same true-`φ` derivation in each code path;
see [Mixed Current-Power Balance Formulation](@ref) for mixed-formulation parity
notes.

The active power for a rectifier or inverter is calculated as $P = V t \frac{\sqrt{6}}{\pi} I_{dc} \cos(\phi)$, where $V$ is the magnitude of AC voltage at the terminal, $I_{dc}$ is the DC current in the LCC system (positive for flow direction rectifier to inverter, and vice versa), and $\phi$ is the angle between AC voltage and current.

The state $t$ is not the tap setting itself. It is the ratio of the no-load DC voltage of the converter to the AC voltage, per unit, and it holds the number of bridges and the transformer ratio:

```math
t = \frac{\sqrt{3}\, N\, V_{base}\, k}{V_{dc} \, a}, \qquad x = \sqrt{3}\, N\, X_c \frac{S_{base}}{V_{dc}^2}
```

where $N$ is the number of bridges in series, $V_{base}$ the base voltage of the converter transformer, $k$ its ratio, $a$ the tap setting, $V_{dc}$ the scheduled DC voltage, and $X_c$ the commutating reactance of one bridge in ohms. The results tables report the tap setting $a$.

Each converter starts at its tap setting. A solve from a `System`, and [`load_outputs!`](@ref) of a solution without converter states, use the same rule. The angles that transfer the scheduled power at the start voltages, inside their limits, take the place of the minimum angles as the target of the solve. When no angle inside its limits can transfer the power at the tap setting, the angle stays at the limit and the tap moves.

The solve holds these angles, so it always has a tap that transfers the power. The product of the tap ratio ``t`` and the AC voltage ``V`` is fixed, and ``t`` is proportional to ``1/a``. Thus ``a_{solved} / a_{start} = V_{solved} / V_{start}``, where ``a_{start}`` is the tap setting, or the moved tap when the angle stayed at a limit. A flat start stage keeps the angles and changes only the taps. A solve gives a warning when a solved tap or angle is outside its range. The PSS/E export writes the solved tap settings.

### Converter limits

Two rules apply at the converter limits, at the start voltages:

  - **Angle above its maximum.** An angle is at its maximum and the tap is at its largest setting
    (`TMX`): the tap stays there, and the angle goes above its maximum.
  - **DC voltage.** The inverter cannot give the scheduled voltage at its minimum angle and smallest
    tap setting (`TMN`): the DC voltage falls to the value that it gives there. If the inverter angle
    is fixed (``\gamma_{max} = \gamma_{min}``) and the tap is at `TMX`, the DC voltage can also rise
    above the schedule. When the rectifier cannot supply the DC voltage at its minimum angle and
    `TMN`, the DC voltage falls to the value that the rectifier gives. The order does not change, so
    the DC current changes.

A load of a solution with converter states takes the DC voltage from the loaded inverter state, so an
unchanged system solves again at once. The load does not apply the converter limits again. If the
order or the line data changed after the write and the line was at its schedule, the load computes a
new DC voltage with these limits. If you change only the tap or angle limits, solve without the load.

The DC voltage and the angle targets hold the values of the start voltages: the solve does not update
them.

The angle that gives the active power is

```math
\phi = \arccos\left(\operatorname{sign}(I_{dc})\left(\cos(\alpha) - \frac{x |I_{dc}|}{\sqrt{2} t V}\right)\right)
```

where, by convention, we flip the sign of $I_{dc}$ on the inverter side. The net effect of the flip is an overall negation of the $\arccos$ argument at the inverter, which is what produces the negative signs on the $\partial P_i/\partial\cdot$ rows in the Jacobian below.

In the equation above, the variable $\alpha$ represents the thyristor angle. The active and reactive powers for a converter station are

```math
\begin{aligned}
P &= V t \frac{\sqrt{6}}{\pi} I_{dc} \cos(\phi) = V t \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha) - \frac{\sqrt{3}}{\pi} x I_{dc}^2 \\
Q &= |P| \tan(\phi_o), \qquad \tan(\phi_o) = \frac{2u + \sin 2\alpha - \sin 2(\alpha + u)}{\cos 2\alpha - \cos 2(\alpha + u)}
\end{aligned}
```

The second form of $P$ is for the rectifier. The inverter $P$ has the opposite sign.

The commutation overlap $u$ sets the reactive power. With $w = V t$, the overlap ends at the angle $d = \alpha + u$:

```math
\cos d = \cos \alpha - \frac{\sqrt{2}\, x I_{dc}}{w}, \qquad
Q = \frac{\sqrt{6}}{\pi} \frac{w^2}{4 \sqrt{2}\, x} \left(2 (d - \alpha) + \sin 2\alpha - \sin 2d\right)
```

A converter absorbs $Q$ at both ends. The inverter uses its extinction angle in the place of $\alpha$. When $x$ goes to zero, $Q$ goes to $\frac{\sqrt{6}}{\pi} I_{dc} w \sin \alpha$. When $\cos d$ would be less than $-1$, $d$ stays at $\pi$.

## DC line and schedule

Each converter with $N$ series bridges has the DC voltage

```math
\begin{aligned}
V_{dr} &= N_r \left(\frac{3\sqrt{2}}{\pi} E_r \cos \alpha_r - \frac{3}{\pi} X_{c,r} I_{dc} - 2 R_{c,r} I_{dc}\right) \\
V_{di} &= N_i \left(\frac{3\sqrt{2}}{\pi} E_i \cos \alpha_i - \frac{3}{\pi} X_{c,i} I_{dc} + 2 R_{c,i} I_{dc}\right)
\end{aligned}
```

so its commutation resistance $R_c$ adds $2 N R_c$ ohms in series with the resistance of the DC line. The total of the line and the two converters is $R_{dc}$ in the equations below. All DC values are per unit on the scheduled DC voltage $V_{SCHD}$.

The inverter holds the compounded voltage: $V_{di} + R_{comp} I_{dc} = 1$. With the line resistance $R_{line}$, the setpoint $p$ gives the DC current:

  - Power control at the rectifier: $(R_{line} - R_{comp}) I_{dc}^2 + I_{dc} - p = 0$.
  - Power control at the inverter: $-R_{comp} I_{dc}^2 + I_{dc} - p = 0$.
  - Current control: $I_{dc}$ is the setpoint.

The setpoint is the DC power at the converter terminal. The AC-side power $P_{\text{set}}$ also includes the loss in the commutation resistance of that converter: $p + 2 N_r R_{c,r} I_{dc}^2$ at the rectifier and $p - 2 N_i R_{c,i} I_{dc}^2$ at the inverter. A setpoint that no DC current can transfer is an error.

## Jacobian and residuals

The relevant non-zero entries in the Jacobian matrix for the rectifier (r) and inverter (i) sides are:

```math
\begin{aligned}
\frac{\partial P_r}{\partial V_r} &= t_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial Q_r}{\partial V_r} &= t_r \left(\frac{2 Q_r}{V_r t_r} - \frac{\sqrt{6}}{\pi} I_{dc} \sin d_r\right) \\
\frac{\partial Q_r}{\partial t_r} &= V_r \left(\frac{2 Q_r}{V_r t_r} - \frac{\sqrt{6}}{\pi} I_{dc} \sin d_r\right) \\
\frac{\partial Q_r}{\partial \alpha_r} &= \frac{\sqrt{6}}{\pi} \frac{(V_r t_r)^2}{\sqrt{2}\, x_r} \sin \alpha_r \left(\sin d_r - \sin \alpha_r\right) \\
\frac{\partial P_r}{\partial t_r} &= V_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial P_r}{\partial \alpha_r} &= -V_r \frac{\sqrt{6}}{\pi} I_{dc} t_r \sin(\alpha_r) \\
\frac{\partial P_i}{\partial V_i} &= -t_i \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_i) \\
\frac{\partial P_i}{\partial t_i} &= -V_i \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_i) \\
\frac{\partial P_i}{\partial \alpha_i} &= V_i \frac{\sqrt{6}}{\pi} I_{dc} t_i \sin(\alpha_i) \\
\frac{\partial Q_i}{\partial V_i} &= t_i \left(\frac{2 Q_i}{V_i t_i} - \frac{\sqrt{6}}{\pi} I_{dc} \sin d_i\right) \\
\frac{\partial Q_i}{\partial t_i} &= V_i \left(\frac{2 Q_i}{V_i t_i} - \frac{\sqrt{6}}{\pi} I_{dc} \sin d_i\right) \\
\frac{\partial Q_i}{\partial \alpha_i} &= \frac{\sqrt{6}}{\pi} \frac{(V_i t_i)^2}{\sqrt{2}\, x_i} \sin \alpha_i \left(\sin d_i - \sin \alpha_i\right) \\
\frac{\partial F_{t_i}}{\partial V_i} &= t_i \frac{\sqrt{6}}{\pi} (-I_{dc}) \cos(\alpha_i) \\
\frac{\partial F_{t_r}}{\partial t_r} &= V_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial F_{t_r}}{\partial \alpha_r} &= -V_r \frac{\sqrt{6}}{\pi} I_{dc} t_r \sin(\alpha_r) \\
\frac{\partial F_{t_i}}{\partial t_i} &= V_i \frac{\sqrt{6}}{\pi} (-I_{dc}) \cos(\alpha_i) \\
\frac{\partial F_{t_r}}{\partial V_r} &= t_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial F_{t_i}}{\partial V_r} &= t_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial F_{t_i}}{\partial t_r} &= V_r \frac{\sqrt{6}}{\pi} I_{dc} \cos(\alpha_r) \\
\frac{\partial F_{t_i}}{\partial \alpha_i} &= -V_i \frac{\sqrt{6}}{\pi} (-I_{dc}) t_i \sin(\alpha_i) \\
\frac{\partial F_{t_i}}{\partial \alpha_r} &= -V_r \frac{\sqrt{6}}{\pi} I_{dc} t_r \sin(\alpha_r) \\
\frac{\partial F_{\alpha_r}}{\partial \alpha_r} &= 1 \\
\frac{\partial F_{\alpha_i}}{\partial \alpha_i} &= 1
\end{aligned}
```

The residuals are defined as follows:

```math
\begin{aligned}
F_{t_r} &= P_r - P_{\text{set}, r} \\
F_{t_i} &= P_r + P_i - R_{dc} I_{dc}^2 \\
F_{\alpha_r} &= \alpha_r - \alpha_{r, \text{set}} \\
F_{\alpha_i} &= \alpha_i - \alpha_{i, \text{set}}
\end{aligned}
```

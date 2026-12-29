const MAX_INIT_RESIDUAL = 10.0
const BOUNDS_TOLERANCE = 1e-6
const INFINITE_BOUND = 1e6 # used as default when a branch has rating 0.0, as implied by the PSSE Manual
const MAX_REACTIVE_POWER_ITERATIONS = 10
# Returns to PV of one bus in one Q-limit loop. After them the bus stays at its limit.
const MAX_Q_LIMIT_RETURNS = 3

# (bus number, Q, Qmin, Qmax, reason)
const QLimitViolation = Tuple{Int, Float64, Float64, Float64, String}

# Discrete control device λ-continuation outer loop.
# Pass budget PER STEEPNESS STAGE (each of the ~7 stages settles independently; one
# global budget let a slow early stage starve the stiff later ones).
const MAX_CONTROL_PASSES_PER_STAGE = 20
const CONTROL_PARAM_TOL = 1e-5
# Relative floor of the settle tolerance: tol_d = max(CONTROL_PARAM_TOL, RTOL·range).
const CONTROL_PARAM_RTOL = 1e-4
# A device whose full parameter range moves the regulated quantity by less than this
# (|dy/dp|·(hi−lo), e.g. p.u. voltage) is ineffective: freeze it instead of letting the
# steep sigmoid slam it to a rail with no feedback (PV-pinned controlled buses probe 0).
const CONTROL_GAIN_FLOOR = 1e-4
# Inner-solve tolerance for intermediate steepness stages (full accuracy only matters at
# the final stage and in snap/restore); a tighter user tolerance is respected there.
const CONTROL_STAGE_TOL = 1e-6
# |Δy| below this is solver noise (intermediate stages converge only to
# CONTROL_STAGE_TOL=1e-6): skip the secant gain refresh — a noise-signed sample must not
# trip the reverse-action freeze.
const CONTROL_MEASUREMENT_FLOOR = 1e-5
const MIN_LAMBDA_STEP = 1e-3
const MAX_LAMBDA_STEP = 1.0
const CONTROL_STEP_GROWTH = 1.5
const INITIAL_CONTROL_STEEPNESS = 1.0e2   # paper eq.10: start (S−λ_S)≈100
const MAX_CONTROL_STEEPNESS = 5.0e3       # paper: full S≈5000
const CONTROL_STEEPNESS_GROWTH = 2.0
const CONTROL_OSCILLATION_LIMIT = 3
# Post-solve saturation classification band for a continuous FACTS device: |V−vset| within
# this is "at setpoint". A device pinned at its V-dependent susceptance bound with |V−vset|
# above this is reported saturated (the homotopy analogue of a PV→PQ Q-limit release). Matches
# the codebase's "setpoint unreached" threshold used elsewhere in the reactive-control tests.
const CONTROL_FACTS_SETPOINT_BAND = 1e-3
# Lowest terminal |V| in the FACTS susceptance limit. The limit is constant below it.
const FACTS_VM_FLOOR = 1e-3
# "At the |b| bound" tolerance for the same classification, RELATIVE to the bound: the final
# clamped `current` can sit a small fraction below the last-refreshed `b_lim` (the bound is
# refreshed from the final voltage after the last clamp), so an absolute settle tolerance is
# too tight to recognize a saturated device. A regulating device sits well below the bound.
const CONTROL_FACTS_LIMIT_RTOL = 2e-2
# Voltage setpoints outside this band are treated as data errors and lock the device
# (an API-built component with an implausible `voltage_limits` band would otherwise
# silently drive |V| toward a garbage setpoint).
const CONTROL_VSET_MIN = 0.5
const CONTROL_VSET_MAX = 1.5
const DEFAULT_MAX_REDISTRIBUTION_ITERATIONS = 10

# Area interchange control (PSS/E-style embedded formulation).
const DEFAULT_INTERCHANGE_TOLERANCE = 0.05
const MIN_INTERCHANGE_TOLERANCE = 0.02
const AREA_SLACK_ABSORPTION_LIMIT = 0.9
const FLAT_ANGLE_TOL = 1e-12 # angle spread of a flat rectangular/mixed start, radians
const LARGE_RESIDUAL = 10 # threshold for "bad initial guess": default
# norm(residual, 1)/length(residual) > 10.

const ISAPPROX_ZERO_TOLERANCE = 1e-6
# Largest difference, in per unit on the system base, between the injection of a row in the
# data and the power its devices add at the data build, where the generator outputs write
# setpoints.
const BUILT_INJECTION_TOLERANCE = 1e-6

# Lower bound on |V|² (e² + f²) where a term divides by |V|²
const V_FLOOR2 = 1e-16

# FIXME really belongs in PowerFlowFileParser
const PSSE_EXPORT_METADATA_EXTENSION = "_export_metadata.json"

const LCC_sinϕ_TOLERANCE = 1e-8 # if sin(ϕ) < this, treat dQ/dV as zero to avoid singularity in Jacobian
const LCC_SMALL_ANGLE_THRESHOLD = deg2rad(5) # warn if converged LCC thyristor angle α_r/α_i falls outside (this, π/2 − this)

# Fixed-point iteration for the sending-end DC power of a VSC line ordered at its receiving end.
const VSC_SENDING_POWER_TOL_MW = 1e-9
const VSC_SENDING_POWER_MAX_ITER = 100

const DEFAULT_NR_MAX_ITER = 50 # default maxIterations for the NR power flow
"""`SolutionParameters.maxIterations` value for "unset": the formulation constructor replaces
it with the solver default."""
const UNSET_MAX_ITERATIONS = -1
const DEFAULT_NR_TOL = 1e-9 # default tolerance for the NR power flow
"""The `SolutionParameters.tol` value for "unset". The formulation constructor replaces it with
the solver default."""
const UNSET_TOL = -1.0
const DEFAULT_REFINEMENT_THRESHOLD = 5e-2 # do refinement if relative error > 5%.
const DEFAULT_REFINEMENT_MAX_ITER = 10 # how many times to try iterative refinement
const DEFAULT_REFINEMENT_EPS = 1e-6 # when to stop iterative refinement.
const NR_SINGULAR_SCALING = 1e-6 # scaling factor in fallback method for singular Jacobian

# Iwamoto step control constants
const IWAMOTO_MU_MIN = 0.0 # minimum step multiplier (zero permits "no step" when all damped steps worsen the residual)
const IWAMOTO_MU_MAX = 1.0 # maximum step multiplier
const IWAMOTO_DEGENERACY_TOL = 1e-30 # near-zero tolerance for degenerate cubic/quadratic
const IWAMOTO_MAX_REVERTS = 3 # consecutive reverted steps before early termination
# only used for trust region.
const DEFAULT_TRUST_REGION_ETA = 1e-4 # if actual improvement/predicted improvement
# is < eta, then reject the step Δx, shrink the trust region, and try again.
const DEFAULT_TRUST_REGION_FACTOR = 1.0 # controls starting size of trust region
# improvement factor cutoffs for updating size of trust region.
const HALVE_TRUST_REGION = 0.1
const MAX_DOUBLE_TRUST_REGION = 0.5
const DOUBLE_TRUST_REGION = 0.9
const DEFAULT_TRUST_REGION_DELTA_MAX_FACTOR = 10.0 # δ_max = factor * δ_0 (Nocedal & Wright §4.1)
const DEFAULT_AUTOSCALE = false # correct for scaling of the system
# typically converges in fewer iteration without autoscaling.
const DEFAULT_IWAMOTO_FALLBACK = true # when a trust region step is rejected, try Iwamoto damping

const PF_MAX_LOG = 10
# The most buses or devices that a message lists after their count.
const MAX_LISTED_SHOWN = 5

# The machine types that the outputs artifact lists, and the device types that always regulate
# the voltage of their bus.
const LISTED_MACHINE_TYPES =
    (PSY.Generator, PSY.Storage, PSY.Source, PSY.SynchronousCondenser)
const ALWAYS_REGULATING_TYPES = (PSY.Source, PSY.Storage, PSY.SynchronousCondenser)
# only used for Levenberg-Maquardt
const DEFAULT_λ_0 = 1e-5
# Upper bound on the LM damping factor μ. μ only grows on rejected steps, so
# hitting this cap is a divergence signal — the solver aborts with an error.
const DEFAULT_μ_MAX = 1e8

# Fast/Fixed Decoupled Newton-Raphson (FDNR) defaults.
const DEFAULT_FD_MAX_ITER = 150 # FD-stage iteration cap (linear rate needs more, cheaper iterations than NR's 50)
const DEFAULT_FD_HANDOFF_TOL = 1e-3 # FD-stage exit ∞-norm when handing off (≈0.1 MW/MVAr on 100 MVA base)
# Pure B′/B″ FD converges only linearly. Thus 1e-3 pu (about 0.1 MW/MVAr on 100 MVA) is the default.
# Use a handoff solver for a tighter tolerance.
const DEFAULT_FD_TOL = 1e-3
const DEFAULT_FD_SCHEME = :XB # B′/B″ scheme: :XB (Stott–Alsac) default; :BX (van Amerongen)
const DEFAULT_FD_REFREEZE_ON_STALL = true # :fixed_jacobian only: refactor a stale frozen J at the cycle start when its step fails
const DEFAULT_FD_NON_DIVERGENT = true # non-divergent backtracking; on by default (pure-FD default mode)
const DEFAULT_FD_NDVFCT = 0.99 # non-divergent improvement factor (accept a half-step only if it reduces the mismatch)
const DEFAULT_FD_MAX_STEP_HALVINGS = 10 # ≤10 inner mismatch calculations (step factor down to ~0.002)
const DEFAULT_FD_BLOWUP = 5.0 # largest unscaled per-half-step |Δθ| (rad) / |ΔV/V| abort threshold
const DEFAULT_FD_DVLIM = 0.99 # uniform ΔV-vector scale-down so largest applied |ΔV| ≤ this, + ΔV/V ≤ −1 guard
"""
Warn-once threshold for branch reactance `|x|` in the fast/fixed-decoupled methods.
"""
const FD_LOW_REACTANCE_WARNING = 1e-3 # warn: a branch |x| (pu) below this makes B′/B″ ill-conditioned ⇒ slow :decoupled convergence

const DEFAULT_Δt_k = 0.2

const AC_PF_KW = []

const BUS_VOLTAGE_MAGNITUDE_CUTOFF_MIN = 0.8
const BUS_VOLTAGE_MAGNITUDE_CUTOFF_MAX = 1.2

const TIs = Union{Int32, Int64}
# Int64 on Apple so AppleAccelerate's libSparse (Int64-only `columnStarts` ABI)
# can factor the AC Jacobian natively; Int32 elsewhere (KLU only).
# `@static` resolves the platform branch at lowering time so `INDEX_TYPE` const-folds
# to a single concrete type per build (verifiable with `code_lowered`).
const INDEX_TYPE = @static if Sys.isapple()
    Int64
else
    Int32
end
const J_INDEX_TYPE = INDEX_TYPE
const REC_INDEX_TYPE = INDEX_TYPE

# LCC line-commutated-converter scaling factor: the fundamental component of the
# AC-side current per unit DC current is `(√6/π)·t·I_dc`. Used in `lcc_utils.jl`,
# `ac_power_flow_residual.jl`, `ac_power_flow_jacobian.jl`, and the rectangular
# CI counterparts.
const SQRT6_DIV_PI = sqrt(6) / π
# Feasibility tolerance for the GA LCC closed form: |S| = (V·t)·K·I must be ≥ |P|
# up to this slack; below it, `cos φ` would exceed 1 and the operating point is infeasible.
const GA_LCC_FEASIBILITY_TOL = 1e-12
# Newton iteration cap for the VSC DC substep in each GA iteration.
const GA_DC_MAX_ITER = 3
const DEFAULT_GA_MAX_ITER = 500 # generalized-admittance fixed-point iteration cap
const GA_DIVERGENCE_FACTOR = 1e3 # stage diverged when gap > factor × best gap since a refresh
# Inductive shunt added at each PV bus, as a fraction of that bus's own network admittance
# |Y_kk|. Flat-start q0 can be off by tens of p.u. at stiffly tied PV buses, which makes the
# plain fixed point repel; the shunt lowers the PV driving-point impedance and restores
# contraction without changing the solution. The value is empirical; no derivation fixes it.
const GA_PV_STIFFNESS_FRACTION = 0.5
const GA_ANDERSON_DEPTH = 5 # Anderson-mixing history length over the corrective currents
# Refresh the shunts from the iterate each time the per-bus gap falls by this factor.
const GA_REFRESH_DROP = 10.0
# A stall is GA_STALL_ITERATIONS iterations without a GA_STALL_GAIN relative gap gain. It
# refreshes the shunts with PV stiffness max(GA_RESTIFFEN_GROWTH × current,
# GA_RESTIFFEN_FLOOR × GA_PV_STIFFNESS_FRACTION), capped at GA_PV_STIFFNESS_FRACTION.
# A gap-drop refresh sets it to zero.
const GA_STALL_ITERATIONS = 40
const GA_STALL_GAIN = 0.1
const GA_RESTIFFEN_FLOOR = 0.1
const GA_RESTIFFEN_GROWTH = 4.0
const GA_STAGNATION_WINDOW = 20 # iterations per stagnation check (only with a handoff)
const GA_STAGNATION_RATIO = 0.1 # minimum relative per-bus-gap improvement per window
const GA_CONSISTENCY_FACTOR = 10.0 # no-handoff case: gap ≤ tol but residual > factor·tol ⇒ bug

# voltage validation
const DEFAULT_VALIDATE_VOLTAGES = true
const MinMax = NamedTuple{(:min, :max), Tuple{Float64, Float64}}
const DEFAULT_VALIDATION_RANGE = (min = 0.5, max = 1.5)
# The DVLIM guard can leave |V| at 0.01·|V|. The floor is the validation minimum, above that.
const DEFAULT_FD_VM_ABORT = DEFAULT_VALIDATION_RANGE.min
# const MAX_INDS_TO_PRINT = 10

const FACTS_MODE_MAP = Dict(
    PSY.FACTSOperationModes.OOS => 0,
    PSY.FACTSOperationModes.NML => 1,
    PSY.FACTSOperationModes.BYP => 2,
)

const OVERWRITE_NON_CONVERGED = true # overwrite non-converged time steps with NaN values

# Adam / gradient descent power flow
const ADAM_BACKTRACK_FACTOR = 0.5
const ADAM_MAX_BACKTRACKS = 10
const DEFAULT_GD_MAX_ITER = 10_000

# robust homotopy method constants
const β = 10.0^-3
const INSUFFICIENT_CHANGE_IN_X = 10^(-11)
const GRAD_ZERO = 2 * eps()
# cholesky solver specific
const VTypes = SparseArrays.CHOLMOD.VRealTypes
const ITypes = SparseArrays.CHOLMOD.ITypes

# force arc names to be unique when reporting power flow results.
const FORCE_UNIQUE_NAMES = true

# SLACK is intentionally absent: `_normalize_slack_bustype` resolves it to PV/PQ at
# ingestion, so a KeyError here means a SLACK bus leaked past normalization.
const BUS_TYPE_PRIORITIES = Dict{PSY.ACBusTypes.Value, Int}(
    PSY.ACBusTypes.REF => 3,
    PSY.ACBusTypes.PV => 2,
    PSY.ACBusTypes.PQ => 1,
)

const PSSE_DEFAULT_EXPORT_NAME = "export"
const PSSE_EXPORT_SUPPORTED_VERSIONS = [:v33, :v35]

IS.@scoped_enum(
    FlowReporting,
    ARC_FLOWS = 0,
    BRANCH_FLOWS = 1,
)
@doc "
  FlowReporting

  Enumeration describing the type of flows reported in power flow results.

  Values
  - ARC_FLOWS = 0: Report total flows corresponding to arcs.
  - BRANCH_FLOWS = 1: Report flows for individual branches.
 " FlowReporting

IS.@scoped_enum(
    ExitStatus,
    NOT_SOLVED = 0,
    CONVERGED = 1,
    CONVERGED_OUT_OF_BOUNDS = 2,
    FAILED = 3,
)
@doc "
  ExitStatus

  Enumeration describing how the solve of a time step ended. See `get_exit_status`.

  Values
  - NOT_SOLVED = 0: No solve finished for the time step, or the call that solved it threw.
  - CONVERGED = 1: The solve converged and the check found no limit violation.
  - CONVERGED_OUT_OF_BOUNDS = 2: The solve converged, and a generator reactive power limit or a VSC
    converter limit is violated.
  - FAILED = 3: The solve did not converge.
 " ExitStatus

_is_converged(status::ExitStatus.Value) =
    status == ExitStatus.CONVERGED || status == ExitStatus.CONVERGED_OUT_OF_BOUNDS

# Bordered fold monitor (`stop_at_fold`, see `residual_condition_diagnostics.jl`).
# The monitor is g = 1/(d − cᵀJ⁻¹b) = det(J)/det(M) for the bordered matrix
# M = [J b; cᵀ d]; sign(g) tracks sign(det J) up to the constant sign(det M).
const FOLD_BORDER_D = 0.0 # the (n+1, n+1) entry `d` of the bordering
const FOLD_MAX_BORDER_REPICKS = 3 # re-picks of (b, c) after a degenerate (pole) event
# det J = 0 flips sign(g) on every bordering at the same step, while a degenerate
# bordering (det M = 0) flips only its own. Two is enough to tell those apart; each
# costs one back-solve per iteration.
const FOLD_N_BORDERINGS = 2
# Stride of the deterministic bordering vectors: v[i] = sin(i * k * stride). Irrational
# so the samples never fall into a short cycle, whatever the state size.
const FOLD_BORDER_STRIDE = 0.7390851332151607

# Right-hand sides per solve of the control gains. `klu_solve` splits a wider block into passes of
# 4 columns, so 4 is its natural width. The width changes the speed only, not the gains.
const KLU_RHS_PER_PASS = 4
# More solves after a wrong sign of the control-row gain κ at the solution.
const CONTROL_GAIN_SIGN_RETRIES = 2
# Floor on `|∂y/∂u|` in the control-row gain κ.
const CONTROL_KAPPA_FLOOR = 1e-3
# The gain κ is computed again once at the first accepted step with a residual below this norm.
const CONTROL_KAPPA_REFRESH_NORM = 1e-2
# The rows do not release at a step whose residual grew more than this factor.
const CONTROL_RELEASE_GROWTH = 1e3
# Two control rows on one bus conflict when their bands match within this tolerance.
const CONTROL_GROUP_BAND_TOL = 1e-9
# The control gains of fewer rows than this use forward solves.
const HALF_SOLVE_MIN_ROWS = 4

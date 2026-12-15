"""
Benchmark suite for reactive-power and discrete control. Reports counts (Newton iterations,
factorizations) next to wall time, because the timer is noisy.

Usage, from the repository root:
    julia --project=test scripts/benchmarks/control_case_suite.jl
    julia --project=test scripts/benchmarks/control_case_suite.jl qlimit <out.md>
    julia --project=test scripts/benchmarks/control_case_suite.jl bakeoff <out.md>
    SELF_CHECK=1 julia --project=test -e 'include("scripts/benchmarks/control_case_suite.jl"); run_suite(; cases = ["ieee14_controlled"], reps = 1)'

`q_binding` counts the PV buses that the Q-limit loop turned to PQ. Each count is the median over the reps.
"""

using PowerFlows, PowerSystems, PowerSystemCaseBuilder
using Logging, Printf, Random, SparseArrays, Statistics
import PowerSystems: @u_str
import PowerNetworkMatrices as PNM

const PF = PowerFlows
const PSY = PowerSystems
const PSB = PowerSystemCaseBuilder

const SUITE_CONFIGS = (
    ("plain", (;)),
    ("qlim", (; check_reactive_power_limits = true)),
    ("ctrl", (; device_control = PF.DiscreteControl())),
    ("ctrl+qlim", (; device_control = PF.DiscreteControl(), check_reactive_power_limits = true)),
    ("cont", (; device_control = PF.ContinuousControl())),
    ("cont+qlim", (; device_control = PF.ContinuousControl(), check_reactive_power_limits = true)),
)

const SUITE_COUNT_FIELDS = (
    :q_binding, :inner_solves, :nr_iterations, :numeric_refactors, :sensitivity_refactors,
    :factorizations, :sensitivity_solves, :repivots,
)

# The engine configs run only when a caller names them.
const DEFAULT_CONFIGS = ("plain", "qlim", "ctrl", "ctrl+qlim")

const QUIET = ConsoleLogger(devnull, Logging.Info)

# ---------- system builders ----------
"c_sys14 at 1.4x load + switched shunt @14 + FACTS @13."
function build_ieee14_controlled()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for load in get_components(PowerLoad, sys)
        set_active_power!(load, get_active_power(load, u"SU") * 1.4 * u"SU")
        set_reactive_power!(load, get_reactive_power(load, u"SU") * 1.4 * u"SU")
    end
    b14 = get_bus(sys, 14)
    add_component!(sys, SwitchedAdmittance(; name = "shunt_14", available = true, bus = b14,
        number_engaged = [0], number_of_steps = [60],
        Y_increase = [0.0 + (1.0 / get_base_power(sys)) * im],
        voltage_limits = (min = 0.999, max = 1.001),
        control_mode = SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE))
    b13 = get_bus(sys, 13)
    PSY.set_voltage_setpoint!(b13, 1.0)
    facts = FACTSControlDevice(; name = "facts_13", available = true, bus = b13,
        control_mode = PSY.FACTSOperationModes.NML,
        reactive_power_required = 100.0, input_basis = u"CU")
    set_max_shunt_current!(facts, 100.0 * u"MVA")
    add_component!(sys, facts)
    return sys
end

"""Issue #562 reproducer: matpower_case14_sys + three continuous caps at PV buses 2, 3, 6.
`y` is the cap size in p.u.; 1.5 is 150 Mvar."""
function build_issue562(y::Float64 = 1.5)
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
    for b in (2, 3, 6)
        add_component!(sys, SwitchedAdmittance(; name = "cap$b", available = true,
            bus = get_bus(sys, b), number_engaged = [1], number_of_steps = [1],
            Y_increase = [y * im], voltage_limits = (min = 0.95, max = 1.10),
            control_mode = SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE))
    end
    return sys
end

build_case(::Val{:ieee14_controlled}) = build_ieee14_controlled()
build_case(::Val{:issue562}) = build_issue562()
build_case(::Val{:matpower_ACTIVSg10k_sys}) =
    PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg10k_sys")
build_case(::Val{:Base_Eastern_Interconnect_515GW}) =
    PSB.build_system(PSB.PSSEParsingTestSystems, "Base_Eastern_Interconnect_515GW")
build_case(::Val{:psse_ACTIVSg2000_sys}) =
    PSB.build_system(PSB.PSSEParsingTestSystems, "psse_ACTIVSg2000_sys")
build_case(::Val{:pti_modified_case25_v35_sys}) =
    PSB.build_system(PSB.PSSEParsingTestSystems, "pti_modified_case25_v35_sys")
build_case(::Val{:psse_14_tap_correction_test_system}) =
    PSB.build_system(PSB.PSSEParsingTestSystems, "psse_14_tap_correction_test_system")

const CASE_KEYS = (
    "ieee14_controlled", "issue562", "matpower_ACTIVSg10k_sys",
    "Base_Eastern_Interconnect_515GW", "psse_ACTIVSg2000_sys",
    "pti_modified_case25_v35_sys", "psse_14_tap_correction_test_system",
)

function build_case(key::String)
    key in CASE_KEYS ||
        throw(ArgumentError("unknown case \"$key\"; valid keys: $(join(CASE_KEYS, ", "))"))
    return build_case(Val(Symbol(key)))
end

# Extra formulation keywords per case.
case_kwargs(::String) = (;)
case_kwargs(key::String, ::Val{true}) = (; correct_bustypes = true)
needs_bustype_fix(key::String) =
    key in ("psse_ACTIVSg2000_sys", "matpower_ACTIVSg10k_sys", "Base_Eastern_Interconnect_515GW")

# ---------- Q-limit tightening ----------
const Q_LIMIT_GENERATOR_TYPES = (
    PSY.ThermalStandard, PSY.ThermalMultiStart, PSY.RenewableDispatch,
    PSY.HydroDispatch, PSY.HydroTurbine, PSY.SynchronousCondenser,
)

"""
    tighten_q_limits!(sys, α)

For every available generator with a finite Q range `[qmin, qmax]` and midpoint `m`, set the
range to `[m − α(m − qmin), m + α(qmax − m)]`. `α = 1` changes nothing. Return the number of
generators changed. Apply it to a `deepcopy` of a PSB system.
"""
function tighten_q_limits!(sys::PSY.System, α::Float64)
    n = 0
    for T in Q_LIMIT_GENERATOR_TYPES
        for g in PSY.get_components(PSY.get_available, T, sys)
            lim = PSY.get_reactive_power_limits(g, u"SU")
            isnothing(lim) && continue
            (isfinite(lim.min) && isfinite(lim.max)) || continue
            m = (lim.min + lim.max) / 2
            PSY.set_reactive_power_limits!(g,
                (min = (m - α * (m - lim.min)) * u"SU", max = (m + α * (lim.max - m)) * u"SU"))
            n += 1
        end
    end
    return n
end

# ---------- runs ----------
# Every static load kind has its own power fields, so each kind has its own getter and setter.
const _STANDARD_LOAD_KINDS = Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad}

load_powers(l::PSY.StaticLoad) =
    (PSY.get_active_power(l, u"SU"), PSY.get_reactive_power(l, u"SU"))
load_powers(l::_STANDARD_LOAD_KINDS) = (
    PSY.get_constant_active_power(l, u"SU"), PSY.get_constant_reactive_power(l, u"SU"),
    PSY.get_impedance_active_power(l, u"SU"), PSY.get_impedance_reactive_power(l, u"SU"),
    PSY.get_current_active_power(l, u"SU"), PSY.get_current_reactive_power(l, u"SU"),
)

function set_load_powers!(l::PSY.StaticLoad, v, factor::Float64)
    PSY.set_active_power!(l, v[1] * factor * u"SU")
    PSY.set_reactive_power!(l, v[2] * factor * u"SU")
    return
end

function set_load_powers!(l::_STANDARD_LOAD_KINDS, v, factor::Float64)
    PSY.set_constant_active_power!(l, v[1] * factor * u"SU")
    PSY.set_constant_reactive_power!(l, v[2] * factor * u"SU")
    PSY.set_impedance_active_power!(l, v[3] * factor * u"SU")
    PSY.set_impedance_reactive_power!(l, v[4] * factor * u"SU")
    PSY.set_current_active_power!(l, v[5] * factor * u"SU")
    PSY.set_current_reactive_power!(l, v[6] * factor * u"SU")
    return
end

load_base(sys::PSY.System) = [(l, load_powers(l)) for l in PSY.get_components(PSY.StaticLoad, sys)]

function scale_loads!(sys::PSY.System, base, factor::Float64)
    for (load, powers) in base
        set_load_powers!(load, powers, factor)
    end
    return
end

function one_run(sys, kw)
    pf = PF.ACPolarPowerFlow(; kw...)
    data = PF.PowerFlowData(pf, sys)
    pv0 = data.bus_type[:, 1] .== PSY.ACBusTypes.PV
    wall = @elapsed ok = PF.solve_power_flow!(data)
    q_binding = count(pv0 .& (data.bus_type[:, 1] .== PSY.ACBusTypes.PQ))
    num = PF.get_control_numeric_refactor_count(data)
    sens = PF.get_control_sensitivity_refactor_count(data)
    return (;
        ok, q_binding, wall_ms = 1e3 * wall,
        inner_solves = PF.get_control_inner_solve_count(data),
        nr_iterations = sum(data.iterations),
        numeric_refactors = num, sensitivity_refactors = sens, factorizations = num + sens,
        sensitivity_solves = PF.get_control_sensitivity_solve_count(data),
        repivots = PF.get_control_repivot_count(data),
    )
end

"""
    run_suite(; cases, configs, alphas = (1.0,), reps = 5)

Run each case under each config and each Q-limit tightening `α`. Return one `NamedTuple` per
row with the fields `case, config, alpha, ok, q_binding, wall_ms, inner_solves, nr_iterations,
numeric_refactors, sensitivity_refactors, factorizations, sensitivity_solves, repivots`. Counts
and `wall_ms` are medians over `reps`; `ok` is `true` when every rep converged. Each rep scales
the loads by ±1% so a warm start does not converge in 0 iterations.
"""
function run_suite(; cases = CASE_KEYS, configs = DEFAULT_CONFIGS, alphas = (1.0,), reps = 5)
    rows = NamedTuple[]
    for key in cases
        base_sys = build_case(String(key))
        for α in alphas
            sys = deepcopy(base_sys)
            isone(α) || tighten_q_limits!(sys, Float64(α))
            base = load_base(sys)
            extra = if needs_bustype_fix(String(key))
                case_kwargs(String(key), Val(true))
            else
                case_kwargs(String(key))
            end
            for (label, kw0) in SUITE_CONFIGS
                label in configs || continue
                kw = merge(kw0, extra)
                rng = Random.MersenneTwister(1234)
                runs = with_logger(QUIET) do
                    scale_loads!(sys, base, 1.0)
                    one_run(sys, kw)
                    [begin
                        scale_loads!(sys, base, 1 + 0.01 * (2 * rand(rng) - 1))
                        one_run(sys, kw)
                    end for _ in 1:reps]
                end
                median_counts = NamedTuple(
                    k => round(Int, median([getfield(r, k) for r in runs])) for
                    k in SUITE_COUNT_FIELDS
                )
                row = merge(
                    (; case = String(key), config = label, alpha = Float64(α)),
                    (; ok = all(r.ok for r in runs)),
                    median_counts,
                    (; wall_ms = median([r.wall_ms for r in runs])),
                )
                push!(rows, row)
                @printf("%-34s %-10s a=%.2f ok=%-5s qbind=%5d wall=%10.2f ms NRit=%6d num=%6d sens=%6d fact=%6d sols=%6d repiv=%4d\n",
                    row.case, row.config, row.alpha, row.ok, row.q_binding, row.wall_ms,
                    row.nr_iterations, row.numeric_refactors, row.sensitivity_refactors,
                    row.factorizations, row.sensitivity_solves, row.repivots)
                flush(stdout)
            end
        end
    end
    return rows
end

# ---------- generator Q-limit study ----------
const STUDY_CASES = (
    "matpower_ACTIVSg10k_sys", "Base_Eastern_Interconnect_515GW",
    "psse_ACTIVSg2000_sys", "issue562",
)
const STUDY_CONFIGS = (
    ("plain", (;)),
    ("qlim", (; check_reactive_power_limits = true)),
    ("cont+qlim",
        (; device_control = PF.ContinuousControl(), check_reactive_power_limits = true)),
)

has_devices(key::String) = key in (
    "ieee14_controlled", "issue562", "psse_ACTIVSg2000_sys", "Base_Eastern_Interconnect_515GW",
)
runs_config(key::String, label::String) = has_devices(key) || !startswith(label, "cont")

# issue562 runs at 1.0 p.u.: the 1.5 p.u. variant does not converge before the epsilon continuation.
build_study_case(key::String) = build_study_case(Val(Symbol(key)), key)
build_study_case(::Val{:issue562}, ::String) = build_issue562(1.0)
build_study_case(::Val, key::String) = build_case(key)

"Jacobian of the final state of `data`, rebuilt so that it never lags the solve."
function _final_jacobian(data, ts)
    residual = PF.ACPowerFlowResidual(data, ts)
    residual(data, PF.calculate_x0(data, ts), ts)
    J = PF.ACPowerFlowJacobian(data, residual, ts)
    J(data, ts)
    return J.Jv
end

"Fill statistics `(factor_nnz, factor_flops)` of one fresh KLU factorization of `Jv`."
function _factor_fill(Jv)
    c = PNM.KLULinSolveCache(Jv; snapshot_values = false, check_pattern = false)
    PNM.full_factor!(c, Jv)
    st = PNM.KLUWrapper._factor_stats(c)
    finalize(c)
    return (; factor_nnz = st.lnz + st.unz + st.nzoff, factor_flops = st.flops)
end

"Buses with a Q range that sit at a limit. Buses without generators have the range (0, 0)."
function _count_q_binding(data)
    n = 0
    for ix in axes(data.bus_type, 1)
        q_min, q_max = data.bus_reactive_power_bounds[ix, 1]
        q = data.bus_reactive_power_injections[ix, 1]
        q_max - q_min > 2 * PF.BOUNDS_TOLERANCE || continue
        at_min = isfinite(q_min) && q <= q_min + PF.BOUNDS_TOLERANCE
        at_max = isfinite(q_max) && q >= q_max - PF.BOUNDS_TOLERANCE
        n += Int(at_min || at_max)
    end
    return n
end

function _study_data(sys, kw)
    pf = PF.ACPolarPowerFlow{PF.NewtonRaphsonACPowerFlow}(; kw...)
    return PF.PowerFlowData(pf, sys)
end

function _first_run(sys, kw)
    data = _study_data(sys, kw)
    ok = PF.solve_power_flow!(data)
    num = PF.get_control_numeric_refactor_count(data)
    sens = PF.get_control_sensitivity_refactor_count(data)
    fill = if ok
        Jv = _final_jacobian(data, 1)
        merge((; jac_nnz = nnz(Jv)), _factor_fill(Jv))
    else
        (; jac_nnz = 0, factor_nnz = 0, factor_flops = 0)
    end
    return merge(
        (;
            ok, q_binding = _count_q_binding(data),
            outer_rounds = PF.get_q_limit_round_count(data, 1),
            inner_solves = PF.get_control_inner_solve_count(data),
            nr_iterations = sum(data.iterations),
            numeric_refactors = num, sensitivity_refactors = sens, factorizations = num + sens,
            repivots = PF.get_control_repivot_count(data),
        ),
        fill,
    )
end

function _timed_run(sys, kw)
    data = _study_data(sys, kw)
    return 1e3 * @elapsed PF.solve_power_flow!(data)
end

const STUDY_COLUMNS = (
    :case, :scale, :alpha, :config, :ok, :q_binding, :outer_rounds, :inner_solves,
    :nr_iterations, :numeric_refactors, :sensitivity_refactors, :factorizations, :repivots,
    :jac_nnz, :factor_nnz, :factor_flops, :wall_ms,
)

function write_study_markdown(path::AbstractString, rows, columns = STUDY_COLUMNS)
    open(path, "w") do io
        println(io, "| ", join(columns, " | "), " |")
        println(io, "|", repeat(" --- |", length(columns)))
        for r in rows
            println(io, "| ", join((getfield(r, c) for c in columns), " | "), " |")
        end
    end
    return
end

"""
    qlimit_study(; cases, scales = (0.4, 1.0, 1.2), alphas = (1.0, 0.6, 0.3), reps = 5, out = "")

Run the Q-limit outer loop on each case, load scale, Q-limit tightening `alpha` and config. Return one `NamedTuple` per row with the fields `case, scale,
alpha, config, ok, q_binding, outer_rounds, inner_solves, nr_iterations, numeric_refactors,
sensitivity_refactors, factorizations, repivots, jac_nnz, factor_nnz, factor_flops, wall_ms`.
Counts and the fill statistics come from the first run on a fresh `data`; `wall_ms` is the
median of `reps` runs with ±1% load perturbation. Print the table, and write it as Markdown to
`out` when `out` is not empty.
"""
function qlimit_study(;
    cases = STUDY_CASES,
    scales = (0.4, 1.0, 1.2),
    alphas = (1.0, 0.6, 0.3),
    reps = 5,
    out::AbstractString = "",
)
    rows = NamedTuple[]
    for key in cases
        base_sys = build_study_case(String(key))
        for α in alphas
            sys = deepcopy(base_sys)
            isone(α) || tighten_q_limits!(sys, Float64(α))
            base = load_base(sys)
            extra = if needs_bustype_fix(String(key))
                case_kwargs(String(key), Val(true))
            else
                case_kwargs(String(key))
            end
            for scale in scales, (label, kw0) in STUDY_CONFIGS
                runs_config(String(key), label) || continue
                kw = merge(kw0, extra)
                rng = Random.MersenneTwister(1234)
                row = with_logger(QUIET) do
                    scale_loads!(sys, base, Float64(scale))
                    first = _first_run(sys, kw)
                    walls = [begin
                        scale_loads!(sys, base,
                            Float64(scale) * (1 + 0.01 * (2 * rand(rng) - 1)))
                        _timed_run(sys, kw)
                    end for _ in 1:reps]
                    merge(
                        (; case = String(key), scale = Float64(scale), alpha = Float64(α),
                            config = label),
                        first, (; wall_ms = median(walls)),
                    )
                end
                push!(rows, row)
                @printf("%-32s s=%.1f a=%.1f %-15s ok=%-5s qbind=%5d rounds=%3d NRit=%5d fact=%5d jac=%8d lu=%9d flops=%12.4g wall=%9.1f ms\n",
                    row.case, row.scale, row.alpha, row.config, row.ok, row.q_binding,
                    row.outer_rounds, row.nr_iterations, row.factorizations, row.jac_nnz,
                    row.factor_nnz, Float64(row.factor_flops), row.wall_ms)
                flush(stdout)
            end
        end
    end
    isempty(out) || write_study_markdown(out, rows)
    return rows
end

# ---------- kernel bake-off ----------
const BAKEOFF_CASES = (
    "ieee14_controlled", "issue562", "psse_ACTIVSg2000_sys",
    "pti_modified_case25_v35_sys", "psse_14_tap_correction_test_system",
)
const BAKEOFF_KERNELS = (
    ("smoothed", PF.SmoothedBoxMCP()),
    ("semismooth", PF.SemismoothBoxMCP()),
    ("active_set", PF.ActiveSetControl()),
)
const BAKEOFF_SOLVERS = (
    ("NR", PF.NewtonRaphsonACPowerFlow),
    ("TR", PF.TrustRegionACPowerFlow),
    ("LM", PF.LevenbergMarquardtACPowerFlow),
)
const BAKEOFF_FORMULATIONS = (
    ("polar", PF.ACPolarPowerFlow),
    ("rectangular", PF.ACRectangularPowerFlow),
    ("mixed", PF.ACMixedPowerFlow),
)
const BAKEOFF_COLUMNS = (
    :case, :kernel, :solver, :formulation, :ok, :nr_iterations, :numeric_refactors,
    :sensitivity_refactors, :factorizations, :repivots, :lean_rejects, :kkt_violations,
    :fallback_ran, :bounces, :tr_lm_rejects, :wall_ms,
)

"""Counts of the mode flips and of the step rejections that follow a flip. The wrappers below
fill it while `active` is true, so only the first run of a row is traced."""
mutable struct BakeoffTrace
    active::Bool
    mode_changes::Vector{Int}
    flipped::Bool
    tr_lm_rejects::Int
end

const TRACE = BakeoffTrace(false, Int[], false, 0)

function start_trace!(n_rows::Int)
    TRACE.mode_changes = zeros(Int, n_rows)
    TRACE.flipped = false
    TRACE.tr_lm_rejects = 0
    TRACE.active = true
    return
end

function stop_trace!()
    TRACE.active = false
    return
end

function note_flips!(before, after)
    TRACE.flipped = before != after
    for k in eachindex(before)
        TRACE.mode_changes[k] += Int(before[k] != after[k])
    end
    return
end

function note_rejection!()
    if TRACE.flipped
        TRACE.tr_lm_rejects += 1
        TRACE.flipped = false
    end
    return
end

# More specific methods than the ones in `src/`: they record, then call the original method.
function PF._after_accepted_step!(
    data::PF.ACPowerFlowData,
    residual,
    linSolveCache,
    stateVector,
    x::Vector{Float64},
    ts::Int,
    iteration::Int,
    tol::Float64,
)::Bool
    original = Tuple{Any, Any, Any, Any, Vector{Float64}, Int, Int, Float64}
    if !TRACE.active || !PF._has_control_rows(data)
        return invoke(PF._after_accepted_step!, original, data, residual, linSolveCache,
            stateVector, x, ts, iteration, tol)
    end
    before = data.inner_control.mode[:, ts]
    changed = invoke(PF._after_accepted_step!, original, data, residual, linSolveCache,
        stateVector, x, ts, iteration, tol)
    note_flips!(before, data.inner_control.mode[:, ts])
    return changed
end

# One method per formulation: each is more specific than the union-typed method in `src/`.
for (R, Jt) in (
    (:ACPowerFlowResidual, :ACPowerFlowJacobian),
    (:ACRectangularCIResidual, :ACRectangularCIJacobian),
    (:ACMixedCPBResidual, :ACMixedCPBJacobian),
)
    @eval begin
        function PF._trust_region_step(
            time_step::Int,
            stateVector::PF.StateVectorCache,
            linSolveCache::PNM.LinearSolverCache,
            residual::PF.$R,
            J::PF.$Jt,
            data::PF.ACPowerFlowData,
            delta::Float64,
            delta_max::Float64,
            eta::Float64,
            autoscale::Bool,
            iwamoto_fallback::Bool,
        )::Tuple{Float64, Bool}
            original = Tuple{Int, PF.StateVectorCache, PNM.LinearSolverCache,
                Union{PF.ACPowerFlowResidual, PF.ACRectangularCIResidual,
                    PF.ACMixedCPBResidual},
                Union{PF.ACPowerFlowJacobian, PF.ACRectangularCIJacobian,
                    PF.ACMixedCPBJacobian},
                PF.ACPowerFlowData, Float64, Float64, Float64, Bool, Bool}
            result = invoke(PF._trust_region_step, original, time_step, stateVector,
                linSolveCache, residual, J, data, delta, delta_max, eta, autoscale,
                iwamoto_fallback)
            if TRACE.active && !last(result)
                note_rejection!()
            end
            return result
        end

        function PF.update_damping_factor!(
            x::Vector{Float64},
            residual::PF.$R,
            J::PF.$Jt,
            data::PF.ACPowerFlowData,
            μ::Float64,
            time_step::Int,
            ws::PF.LMWorkspace,
            previous_step_accepted::Bool,
        )
            original = Tuple{Vector{Float64},
                Union{PF.ACPowerFlowResidual, PF.ACRectangularCIResidual,
                    PF.ACMixedCPBResidual},
                Union{PF.ACPowerFlowJacobian, PF.ACRectangularCIJacobian,
                    PF.ACMixedCPBJacobian},
                PF.ACPowerFlowData, Float64, Int, PF.LMWorkspace, Bool}
            result = invoke(PF.update_damping_factor!, original, x, residual, J, data, μ,
                time_step, ws, previous_step_accepted)
            if TRACE.active && !last(result)
                note_rejection!()
            end
            return result
        end
    end
end

# Same test as `control_residual_violations` in `test/test_utils/common.jl`.
function kkt_violations(data, ts::Int, tol::Float64)
    n = 0
    for r in PF._kkt_rows(data, ts)
        res = PF.eval_control_row(PF.SemismoothBoxMCP(), PF.HOLD_DB, r.u, r.y, r.y_lo,
            r.y_hi, r.u_lo, r.u_hi, r.u0, r.κ, 0.0)[1]
        n += Int(abs(res) > tol * max(1.0, abs(r.κ)))
    end
    return n
end

function _bakeoff_params(kw0, extra, kernel)
    return merge(kw0, extra, (; control_kernel = kernel))
end

function _bakeoff_first_run(F, S, sys, kw)
    pf = F{S}(; kw...)
    data = PF.PowerFlowData(pf, sys)
    start_trace!(length(data.inner_control.rows))
    ok = try
        PF.solve_power_flow!(data)
    finally
        stop_trace!()
    end
    num = PF.get_control_numeric_refactor_count(data)
    sens = PF.get_control_sensitivity_refactor_count(data)
    return (;
        ok, nr_iterations = sum(data.iterations),
        numeric_refactors = num, sensitivity_refactors = sens, factorizations = num + sens,
        repivots = PF.get_control_repivot_count(data),
        lean_rejects = PF._lean_counts(data).rejects,
        kkt_violations = kkt_violations(data, 1, PF.get_solution_parameters(pf).tol),
        fallback_ran = any(>(0), data.inner_control.epsilon_continuations),
        bounces = count(>(2), TRACE.mode_changes),
        tr_lm_rejects = TRACE.tr_lm_rejects,
    )
end

function _bakeoff_timed_run(F, S, sys, kw)
    data = PF.PowerFlowData(F{S}(; kw...), sys)
    return 1e3 * @elapsed PF.solve_power_flow!(data)
end

"""
    kernel_bakeoff(; cases = BAKEOFF_CASES, reps = 5, out = "")

Run the `cont+qlim` config of `run_suite` on each case for each kernel, solver (NR, TR, LM) and
formulation (polar, rectangular, mixed). Return one `NamedTuple` per row with the fields
`case, kernel, solver, formulation, ok, nr_iterations, numeric_refactors,
sensitivity_refactors, factorizations, repivots, lean_rejects, kkt_violations, fallback_ran,
bounces, tr_lm_rejects, wall_ms`. Counts come from the first run on a fresh `data`; `wall_ms`
is the median of `reps` runs with ±1% load perturbation. `bounces` counts the rows whose
`set.mode` changes more than 2 times in the solve. `tr_lm_rejects` counts the TR and LM step
rejections that follow a step that changed a mode. Print the table, and write it as Markdown to
`out` when `out` is not empty.
"""
function kernel_bakeoff(;
    cases = BAKEOFF_CASES,
    reps = 5,
    out::AbstractString = "",
)
    kw0 = only(kw for (label, kw) in SUITE_CONFIGS if label == "cont+qlim")
    rows = NamedTuple[]
    for key in cases
        sys = build_study_case(String(key))
        base = load_base(sys)
        extra = if needs_bustype_fix(String(key))
            case_kwargs(String(key), Val(true))
        else
            case_kwargs(String(key))
        end
        for (kernel_label, kernel) in BAKEOFF_KERNELS,
            (solver_label, S) in BAKEOFF_SOLVERS,
            (form_label, F) in BAKEOFF_FORMULATIONS

            kw = _bakeoff_params(kw0, extra, kernel)
            rng = Random.MersenneTwister(1234)
            row = with_logger(QUIET) do
                scale_loads!(sys, base, 1.0)
                first = _bakeoff_first_run(F, S, sys, kw)
                walls = [begin
                    scale_loads!(sys, base, 1 + 0.01 * (2 * rand(rng) - 1))
                    _bakeoff_timed_run(F, S, sys, kw)
                end for _ in 1:reps]
                merge(
                    (; case = String(key), kernel = kernel_label, solver = solver_label,
                        formulation = form_label),
                    first, (; wall_ms = median(walls)),
                )
            end
            push!(rows, row)
            @printf("%-32s %-10s %-2s %-11s ok=%-5s NRit=%5d fact=%5d repiv=%3d lrej=%3d kkt=%2d fb=%-5s bounce=%3d rej=%3d wall=%9.1f ms\n",
                row.case, row.kernel, row.solver, row.formulation, row.ok, row.nr_iterations,
                row.factorizations, row.repivots, row.lean_rejects, row.kkt_violations,
                row.fallback_ran, row.bounces, row.tr_lm_rejects, row.wall_ms)
            flush(stdout)
        end
    end
    isempty(out) || write_study_markdown(out, rows, BAKEOFF_COLUMNS)
    return rows
end

# ---------- self-check ----------
function q_ranges(sys::PSY.System)
    out = Dict{String, NamedTuple}()
    for T in Q_LIMIT_GENERATOR_TYPES
        for g in PSY.get_components(PSY.get_available, T, sys)
            lim = PSY.get_reactive_power_limits(g, u"SU")
            isnothing(lim) && continue
            (isfinite(lim.min) && isfinite(lim.max)) || continue
            out[PSY.get_name(g)] = lim
        end
    end
    return out
end

function self_check()
    sys = build_ieee14_controlled()
    r0 = q_ranges(sys)
    @assert !isempty(r0)
    s1 = deepcopy(sys)
    @assert tighten_q_limits!(s1, 1.0) == length(r0)
    r1 = q_ranges(s1)
    @assert all(r1[k].min ≈ r0[k].min && r1[k].max ≈ r0[k].max for k in keys(r0))
    s2 = deepcopy(sys)
    tighten_q_limits!(s2, 0.5)
    r2 = q_ranges(s2)
    for k in keys(r0)
        m = (r0[k].min + r0[k].max) / 2
        @assert r2[k].min ≈ m - 0.5 * (m - r0[k].min)
        @assert r2[k].max ≈ m + 0.5 * (r0[k].max - m)
    end
    println("tighten_q_limits! self-check passed ($(length(r0)) generators)")
    return
end

haskey(ENV, "SELF_CHECK") && self_check()

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        run_suite()
    elseif first(ARGS) == "qlimit" && length(ARGS) == 2
        qlimit_study(; out = ARGS[2])
    elseif first(ARGS) == "bakeoff" && length(ARGS) == 2
        kernel_bakeoff(; out = ARGS[2])
    else
        error("usage: control_case_suite.jl [qlimit|bakeoff <out.md>]; got $(join(ARGS, " "))")
    end
end

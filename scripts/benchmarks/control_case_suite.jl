"""
Benchmark suite for reactive-power and discrete control. Reports counts (Newton iterations,
factorizations) next to wall time, because the timer is noisy.

Usage, from the repository root:
    julia --project=test scripts/benchmarks/control_case_suite.jl
    SELF_CHECK=1 julia --project=test -e 'include("scripts/benchmarks/control_case_suite.jl"); run_suite(; cases = ["ieee14_controlled"], reps = 1)'

`q_binding` counts the PV buses that the Q-limit loop turned to PQ. Each count is the median over the reps.
"""

using PowerFlows, PowerSystems, PowerSystemCaseBuilder
using Logging, Printf, Random, Statistics
import PowerSystems: @u_str

const PF = PowerFlows
const PSY = PowerSystems
const PSB = PowerSystemCaseBuilder

const SUITE_CONFIGS = (
    ("plain", (;)),
    ("qlim", (; check_reactive_power_limits = true)),
    ("ctrl", (; control_discrete_devices = true)),
    ("ctrl+qlim", (; control_discrete_devices = true, check_reactive_power_limits = true)),
)

const SUITE_COUNT_FIELDS = (
    :q_binding, :inner_solves, :nr_iterations, :numeric_refactors, :sensitivity_refactors,
    :factorizations, :sensitivity_solves, :repivots,
)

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

"Issue #562 reproducer: matpower_case14_sys + three 150 Mvar continuous caps at PV buses 2, 3, 6."
function build_issue562()
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_case14_sys")
    for b in (2, 3, 6)
        add_component!(sys, SwitchedAdmittance(; name = "cap$b", available = true,
            bus = get_bus(sys, b), number_engaged = [1], number_of_steps = [1],
            Y_increase = [1.5im], voltage_limits = (min = 0.95, max = 1.10),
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
function scale_loads!(sys::PSY.System, base, factor::Float64)
    for (load, (p, q)) in base
        PSY.set_active_power!(load, p * factor * u"SU")
        PSY.set_reactive_power!(load, q * factor * u"SU")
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
function run_suite(; cases = CASE_KEYS, configs = first.(SUITE_CONFIGS), alphas = (1.0,), reps = 5)
    rows = NamedTuple[]
    for key in cases
        base_sys = build_case(String(key))
        for α in alphas
            sys = deepcopy(base_sys)
            isone(α) || tighten_q_limits!(sys, Float64(α))
            base = [(l, (PSY.get_active_power(l, u"SU"), PSY.get_reactive_power(l, u"SU")))
                    for l in PSY.get_components(PSY.PowerLoad, sys)]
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
    run_suite()
end

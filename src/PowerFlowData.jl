abstract type PowerFlowContainer end

"""
Trait signifying whether the `PowerFlowContainer` can represent multi-period data. Must be
implemented for all concrete subtypes.
"""
supports_multi_period(x::PowerFlowContainer) =
    throw(
        IS.NotImplementedError(
            "supports_multi_period must be implemented for $(typeof(x))"),
    )

"A `PowerFlowContainer` that represents its data as a `PSY.System`."
abstract type SystemPowerFlowContainer <: PowerFlowContainer end

get_system(container::SystemPowerFlowContainer) = container.system

"""Solver-cache refs one threaded time-step worker keeps between calls, so a repeated solve
reuses its Newton workspace instead of rebuilding it."""
struct WorkerSlot
    solver_cache::Base.RefValue{Union{Nothing, SolverCache}}
    polar_nr_cache::Base.RefValue{Union{Nothing, AbstractNRCache}}
end
WorkerSlot() = WorkerSlot(
    Base.RefValue{Union{Nothing, SolverCache}}(nothing),
    Base.RefValue{Union{Nothing, AbstractNRCache}}(nothing),
)

# Row indices of `SolveCounters.counts`.
const INNER_SOLVES = 1
const SYMBOLIC_FACTORS = 2
const NUMERIC_REFACTORS = 3
const SENSITIVITY_REFACTORS = 4
const SENSITIVITY_SOLVES = 5
const REPIVOTS = 6
const N_SOLVE_COUNTERS = 6

"""Per-time-step solve counts: counts, not wall-clock. `counts[counter, ts]` holds one count, with
the time step as the column index, so parallel workers write only the columns of their own time
steps. `_solve_column!` resets a column only when its time step solves, so after a partial
`time_steps` call the one-argument accessors sum each step's latest solve. See
[`get_inner_solve_count`](@ref) and the other accessors."""
struct SolveCounters
    counts::Matrix{Int}
end
SolveCounters(n_time_steps::Int) = SolveCounters(zeros(Int, N_SOLVE_COUNTERS, n_time_steps))

@inline function _count!(data, counter::Int, ts::Int)
    data.solve_counters.counts[counter, ts] += 1
    return
end

_solve_count(data, counter::Int) = sum(view(data.solve_counters.counts, counter, :))
_solve_count(data, counter::Int, ts::Int) = data.solve_counters.counts[counter, ts]

@inline function _count_q_limit_round!(data, ts::Int)
    data.q_limit_rounds[ts] += 1
    return
end

"""Number of inner solves of the Q-limit loop in time step `ts`, summed over every
`_solve_with_q_limits!` call of the last attempt of `ts`. An area-relax retry restarts the count.
0 with Q limits off."""
function get_q_limit_round_count(data, ts::Int)
    return data.q_limit_rounds[ts]
end

function _reset_solve_counters!(data, ts::Int)
    data.solve_counters.counts[:, ts] .= 0
    if _has_control_rows(data)
        data.inner_control.epsilon_continuations[ts] = 0
    end
    return
end

"""
    get_inner_solve_count(data)
    get_inner_solve_count(data, ts)

Number of inner Newton, TR, and LM solves inside `_solve_with_inner_control!` and
`_control_epsilon_continuation!`, including the discrete-tier solves. 0 when the inner control engine
does not run.

See `SolveCounters` for the reset rule.
"""
get_inner_solve_count(data) = _solve_count(data, INNER_SOLVES)
get_inner_solve_count(data, ts::Int) = _solve_count(data, INNER_SOLVES, ts)

"""
    get_symbolic_factor_count(data)
    get_symbolic_factor_count(data, ts)

Number of symbolic factorizations of the AC Newton cache (polar, rectangular, mixed) and of
the discrete-tier and gain factors. It excludes the singular-Jacobian fallback, Levenberg-Marquardt damped
factorizations, Fast Decoupled, Generalized Admittance, DC power flow, and diagnostics.

See `SolveCounters` for the reset rule.
"""
get_symbolic_factor_count(data) = _solve_count(data, SYMBOLIC_FACTORS)
get_symbolic_factor_count(data, ts::Int) = _solve_count(data, SYMBOLIC_FACTORS, ts)

"""
    get_numeric_refactor_count(data)
    get_numeric_refactor_count(data, ts)

Number of numeric refactorization attempts of the main AC Newton path (`_set_Δx_nr!`, polar
`_state_factor!`). It excludes the singular-Jacobian fallback, Levenberg-Marquardt damped
factorizations, Fast Decoupled, Generalized Admittance, DC power flow, and diagnostics.

See `SolveCounters` for the reset rule.
"""
get_numeric_refactor_count(data) = _solve_count(data, NUMERIC_REFACTORS)
get_numeric_refactor_count(data, ts::Int) = _solve_count(data, NUMERIC_REFACTORS, ts)

"""
    get_sensitivity_refactor_count(data)
    get_sensitivity_refactor_count(data, ts)

Number of discrete-tier and gain factorizations.

See `SolveCounters` for the reset rule.
"""
get_sensitivity_refactor_count(data) = _solve_count(data, SENSITIVITY_REFACTORS)
get_sensitivity_refactor_count(data, ts::Int) =
    _solve_count(data, SENSITIVITY_REFACTORS, ts)

"""
    get_sensitivity_solve_count(data)
    get_sensitivity_solve_count(data, ts)

Number of discrete-tier and gain `solve!` calls.

See `SolveCounters` for the reset rule.
"""
get_sensitivity_solve_count(data) = _solve_count(data, SENSITIVITY_SOLVES)
get_sensitivity_solve_count(data, ts::Int) = _solve_count(data, SENSITIVITY_SOLVES, ts)

"""
    get_repivot_count(data)
    get_repivot_count(data, ts)

Number of factorizations of the main AC Newton path that were repeated or replaced their pivots
(a repeated step in `_set_Δx_nr!`, polar `_state_factor!`). Each also counts in the numeric
refactor count.

See `SolveCounters` for the reset rule.
"""
get_repivot_count(data) = _solve_count(data, REPIVOTS)
get_repivot_count(data, ts::Int) = _solve_count(data, REPIVOTS, ts)

"""
    PowerFlowData{M <: PNM.PowerNetworkMatrix, N <: Union{PNM.PowerNetworkMatrix, Nothing}}

Structure containing all the data required for the evaluation of the power
flows and angles, as well as these ones.

All fields starting with `bus_` are ordered according to `bus_lookup`, and all fields
starting with `arc_` are ordered according to `arc_lookup`: one row per bus/arc,
one column per time period. Here, buses should be understood as \"buses remaining, after
the network reduction.\" Similarly, we use \"arcs\" instead of \"branches\" to distinguish
between network elements (post-reduction) and system objects (pre-reduction).

Generally, do not construct this directly. Instead, use one of the later constructors to
pass in a [`PowerFlowEvaluationModel`](@ref) and a [`PowerSystems.System`](@extref).
`aux\\_network\\_matrix` and `power\\_network\\_matrix` will then be set to the appropriate
matrices that are needed for computing that type of power flow. See also [`ACPowerFlowData`](@ref),
[`ABAPowerFlowData`](@ref), [`PTDFPowerFlowData`](@ref), and [`vPTDFPowerFlowData`](@ref):
these are all aliases for [`PowerFlowData`](@ref)`{N, M}` with specific `N`,`M`, that are used for
the respective type of power flow evaluations.

# Fields:
- `bus_active_power_injections::Matrix{Float64}`:
        matrix containing the bus active power injections.
- `bus_reactive_power_injections::Matrix{Float64}`:
        matrix containing the bus reactive power injections.
- `bus_active_power_withdrawals::Matrix{Float64}`:
        matrix containing the bus reactive power withdrawals.
- `bus_reactive_power_withdrawals::Matrix{Float64}`:
        matrix containing the bus reactive power withdrawals.
- `bus_active_power_constant_current_withdrawals::Matrix{Float64}`:
        matrix containing the bus active power constant current
        withdrawals.
- `bus_reactive_power_constant_current_withdrawals::Matrix{Float64}`:
        matrix containing the bus reactive power constant current
        withdrawals.
- `bus_active_power_constant_impedance_withdrawals::Matrix{Float64}`:
        matrix containing the bus active power constant impedance
        withdrawals.
- `bus_reactive_power_constant_impedance_withdrawals::Matrix{Float64}`:
        matrix containing the bus reactive power constant impedance
        withdrawals.
- `load_cut::LoadCut`:
        what a load does below its threshold voltage, from the
        `low_voltage_load_model` of the solution parameters.
- `bus_reactive_power_bounds::Matrix{Float64}`:
        matrix containing upper and lower bounds for the reactive supply at each
        bus at each time period.
- `bus_type::Matrix{PSY.ACBusTypes.Value}`:
        matrix containing type of buses present in the system.
- `bus_magnitude::Matrix{Float64}`:
        solved bus voltage magnitudes.
- `bus_voltage_setpoint::Matrix{Float64}`:
        REF and PV voltage setpoints for every formulation. Never written by a solve.
        `set_bus_voltage_setpoint!` writes it. NaN at a bus of `unscheduled_buses` until its
        target is supplied.
- `unscheduled_buses::Dict{Int, Vector{Tuple{DataType, String}}}`:
        the PV and REF buses that have no voltage setpoint, each with the
        `(type, name)` of the available machines at it. Filled at build; a reduced node is
        keyed by its representative bus and lists the machines of all its member buses.
        Their magnitude starts at 1.0 and their `bus_voltage_setpoint` at NaN, and an AC
        solve throws until each is marked scheduled. [`load_outputs!`](@ref) writes the magnitude of the artifact into
        `bus_magnitude` and `bus_voltage_setpoint` of each and marks it scheduled. See
        [`get_unscheduled_buses`](@ref).
- `filled_buses::Set{Int}`:
        the buses of `unscheduled_buses` whose magnitude has been supplied, by
        [`load_outputs!`](@ref) or through [`mark_scheduled!`](@ref).
- `null_active_inputs::Dict{Tuple{DataType, String}, String}`:
        the `(type, name)` of each device whose active power the solve needs as an input and
        whose setpoint is null, with the message of its error. Filled at build. A solve throws
        until [`add_active_power!`](@ref) supplies the power of each. See
        [`get_missing_active_power_inputs`](@ref).
- `supplied_active_inputs::Dict{Tuple{DataType, String}, Vector{Float64}}`:
        the power per time step, per unit on the system base, of each device of
        `null_active_inputs` that has been supplied since the build or the last
        [`clear_injection_data!`](@ref).
- `start_bus_type::Vector{PSY.ACBusTypes.Value}`:
        the type of each bus row at the data build. A solve can switch `bus_type` from PV to
        PQ, but it never writes this vector.
- `bus_angles::Matrix{Float64}`:
        matrix containing the bus voltage angles.
- `arc_active_power_flow_from_to::Matrix{Float64}`:
        matrix containing the active power flows measured at the `from` bus.
- `arc_reactive_power_flow_from_to::Matrix{Float64}`:
        matrix containing the reactive power flows measured at the `from` bus.
- `arc_active_power_flow_to_from::Matrix{Float64}`:
        matrix containing the active power flows measured at the `to` bus.
- `arc_reactive_power_flow_to_from::Matrix{Float64}`:
        matrix containing the reactive power flows measured at the `to` bus.
- `arc_angle_differences::Matrix{Float64}`:
        matrix containing the voltage angle difference (θ_from − θ_to) across each arc.
- `generic_hvdc_flows::Dict{Tuple{Int, Int}, Tuple{Float64, Float64}}`:
        dictionary mapping each generic HVDC line (represented as a tuple of the from and to bus
        numbers) to a tuple of `(P_from_to, P_to_from)` active power flows.
- `bus_generic_hvdc_power::Matrix{Float64}`:
        "(b, t)" matrix containing the net power injections of the generic two-terminal HVDC
        lines (`TwoTerminalGenericHVDCLine`) at each bus, for every formulation.
        b: number of buses, t: number of time period.
- `bus_lcc_vsc_power::Matrix{Float64}`:
        "(b, t)" matrix containing the fixed net power injections of the LCC and two-terminal
        VSC lines at each bus. DC formulations hold these lines as fixed injections. It is zero
        for AC data, whose solve models them; an AC solve throws when it is not.
        The solve reads the sum of both arrays through [`get_bus_total_hvdc_power`](@ref).
- `bus_phase_shift_injections::Vector{Float64}`:
        length-`b` vector of DC phase-shifter injections (`+b·α` at the from bus, `−b·α`
        at the to bus of each shifted arc); time-invariant, zero on α-free systems.
- `arc_phase_shift_flow_offsets::Vector{Float64}`:
        length-`n_arcs` vector of `b_eq·α_eq` per arc, subtracted from the DC flow;
        time-invariant, zero for non-shifted arcs.
- `time_step_map::Dict{Int, S}`:
        dictionary mapping the number of the time periods (corresponding to the
        column number of the previously mentioned matrices) and their names.
- `power_network_matrix::M`:
        matrix used for the evaluation of either the power flows or bus angles,
        depending on the method considered.
- `aux_network_matrix::N`:
        matrix used for the evaluation of either the power flows or bus angles,
        depending on the method considered. It is `nothing` for AC data: a type that changes
        with the settings or the network makes Julia compile the solver two times.
- `ba_matrix::SparseMatrixCSC{Float64, Int}`:
        the BA matrix (bus × arc) of the virtual PTDF method. It is 0×0 for the other methods.
- `dc_start_factor`:
        the factor of the ABA matrix for the DC start of an AC solve. It is `nothing` when
        `PowerFlowData` does not build it.
- `neighbors::Vector{Set{Int}}`: Vector with the sets of adjacent buses.
- `solve_counters::SolveCounters`: per-time-step counts of solves and factorizations.
- `q_limit_start::Matrix{Float64}`: per `[bus, ts]`, the `|V|` of a loaded solution at each PV bus that
        it leaves at a Q limit. Zero at the other buses. A solve that enforces Q
        limits starts such a bus PQ at that limit.
- `q_limit_flipped::Matrix{Bool}`: per `[bus, ts]`, the PV buses that the Q-limit check flipped
        to PQ. Their voltage setpoint stays in `bus_voltage_setpoint`. `0 × 0` for DC data.
- `q_limit_rounds::Vector{Int}`: per time step, the number of inner solves of the Q-limit loop.
"""
struct PowerFlowData{
    T <: PowerFlowEvaluationModel,
    M <: PNM.PowerNetworkMatrix,
    N <: Union{PNM.PowerNetworkMatrix, Nothing},
} <: PowerFlowContainer
    pf::T
    bus_active_power_injections::Matrix{Float64}
    bus_reactive_power_injections::Matrix{Float64}
    bus_active_power_withdrawals::Matrix{Float64}
    bus_reactive_power_withdrawals::Matrix{Float64}
    bus_active_power_constant_current_withdrawals::Matrix{Float64}
    bus_reactive_power_constant_current_withdrawals::Matrix{Float64}
    bus_active_power_constant_impedance_withdrawals::Matrix{Float64}
    bus_reactive_power_constant_impedance_withdrawals::Matrix{Float64}
    load_cut::LoadCut
    bus_reactive_power_bounds::Matrix{Tuple{Float64, Float64}}
    bus_slack_participation_factors::SparseMatrixCSC{Float64, Int}
    bus_active_power_range::Matrix{Float64}
    computed_generator_slack_participation_factors::Vector{
        Dict{Tuple{DataType, String}, Float64},
    }
    bus_type::Matrix{PSY.ACBusTypes.Value}
    bus_magnitude::Matrix{Float64}
    # REF and PV voltage setpoint for every formulation; `bus_magnitude` holds the solved |V|.
    bus_voltage_setpoint::Matrix{Float64}
    unscheduled_buses::Dict{Int, Vector{Tuple{DataType, String}}}
    filled_buses::Set{Int}
    null_active_inputs::Dict{Tuple{DataType, String}, String}
    supplied_active_inputs::Dict{Tuple{DataType, String}, Vector{Float64}}
    start_bus_type::Vector{PSY.ACBusTypes.Value}
    bus_angles::Matrix{Float64}
    arc_active_power_flow_from_to::Matrix{Float64}
    arc_reactive_power_flow_from_to::Matrix{Float64}
    arc_active_power_flow_to_from::Matrix{Float64}
    arc_reactive_power_flow_to_from::Matrix{Float64}
    arc_angle_differences::Matrix{Float64}
    generic_hvdc_flows::Dict{Tuple{Int, Int}, Tuple{Float64, Float64}}
    bus_generic_hvdc_power::Matrix{Float64}
    bus_lcc_vsc_power::Matrix{Float64}
    # DC phase-shifter terms (time-invariant: α is a stored circuit angle, not a per-step
    # control variable). `+b·α` at the from bus / `−b·α` at the to bus of each shifted arc;
    # zero on α-free systems. See `_populate_phase_shift_terms!`.
    bus_phase_shift_injections::Vector{Float64}
    # `b_eq·α_eq` per arc, subtracted from the DC flow (`f = b·Δθ − b·α`); zero for
    # non-shifted arcs.
    arc_phase_shift_flow_offsets::Vector{Float64}
    time_step_map::Dict{Int, String}
    power_network_matrix::M
    aux_network_matrix::N
    # Signed arc-bus incidence (rows = arcs; +1 from-bus, -1 to-bus), built once from
    # `PNM.IncidenceMatrix`. Used by DC solves for Δθ = A·θ; `nothing` for AC/vPTDF.
    arc_bus_incidence::Union{SparseMatrixCSC{Int8, Int}, Nothing}
    # The BA matrix (bus × arc) of the vPTDF method, whose `power_network_matrix` stores no
    # matrix; 0×0 for the other methods.
    ba_matrix::SparseMatrixCSC{Float64, Int}
    # The factor of the ABA matrix for the DC start of an AC solve (`dc_warm_start`).
    dc_start_factor::Union{Nothing, PNM.LinearSolverCache}
    neighbors::Vector{Set{Int}}
    converged::BitVector
    # Written after the solves, from the results of the workers.
    exit_status::Vector{ExitStatus.Value}
    iterations::Vector{Int}
    solve_counters::SolveCounters
    # `[bus, ts]`: PV buses flipped to PQ by the Q-limit check.
    # `Matrix{Bool}`, not `BitMatrix`: parallel time steps write neighbouring entries.
    q_limit_flipped::Matrix{Bool}
    q_limit_start::Matrix{Float64}
    q_limit_rounds::Vector{Int}
    loss_factors::Union{Matrix{Float64}, Nothing}
    voltage_stability_factors::Union{Matrix{Float64}, Nothing}
    arc_active_power_losses::Union{Matrix{Float64}, Nothing}
    lcc::LCCParameters
    # PSS/E-style embedded area net-interchange control (see `area_interchange/area_types.jl`).
    # Always present, empty `areas`/`ties` when control is off (mirrors `lcc` with zero LCCs).
    area_interchange::AreaInterchangeData
    # All PSY DC components (point-to-point VSC, multi-terminal DC) lowered into one DC network and
    # solved jointly with the AC buses. Held behind a `Ref` (like `solver_cache`) so the immutable
    # struct can receive the fully-built network after the system is scanned in
    # `initialize_DCNetwork!`. Empty `DCNetwork()` for systems with no DC components.
    dc_network::Base.RefValue{DCNetwork}
    arc_lossy_admittance_from_to::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing}
    arc_lossy_admittance_to_from::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing}
    # Filled on first solve: `DCSolverCache`, `FastDecoupledCache`, `FDFixedJacobianCache`, or
    # `RectMixedNRCache`.
    solver_cache::Base.RefValue{Union{Nothing, SolverCache}}
    controlled_devices::Union{Nothing, ControlledDeviceSet}
    inner_control::InnerControlSet
    # Memoized NR/TR AC-Jacobian sparse structure. Its OWN slot (not `solver_cache`) because the
    # AC Jacobian and a `solver_cache` entry can both be live in one solve (FastDecoupled handing
    # off to NR), so they must not contend. Lazily populated; see `_get_or_build_jacobian_structure`.
    ac_jacobian_structure_cache::Base.RefValue{Union{Nothing, ACJacobianStructureCache}}
    # Persistent polar NR/TR reuse cache (a `PolarNRCache`, defined in `power_flow_method.jl`).
    # Holds the residual, Jacobian, linear-solver cache (with its symbolic factorization), and
    # state-vector buffers so the Q-limit retry loop and the multi-period time-step loop skip
    # reconstructing these structure-invariant objects on every `_newton_power_flow` call. Its own
    # slot so it never contends with a DC/FD `solver_cache`. Typed as the `AbstractNRCache` forward
    # supertype because `PolarNRCache` is defined later, in `power_flow_method.jl`.
    polar_nr_cache::Base.RefValue{Union{Nothing, AbstractNRCache}}
    # One slot for each threaded time-step worker. The slots stay between calls, so a repeated
    # solve reuses them. The data of a worker holds no slots.
    worker_slots::Vector{WorkerSlot}
end

# aliases for specific type parameter combinations.
"""A type alias for a `PowerFlowData` struct whose type parameters are
configured for an AC power flow method (`ACPolarPowerFlow` or
`ACRectangularPowerFlow`, i.e. any `AbstractACPowerFlow`)."""
const ACPowerFlowData = PowerFlowData{
    <:AbstractACPowerFlow,
    PNM.AC_Ybus_Matrix,
    Nothing,
}
get_metadata_matrix(pfd::ACPowerFlowData) = pfd.power_network_matrix

"""A type alias for a `PowerFlowData` struct whose type parameters
are configured for the `PTDFDCPowerFlow` method ."""
const PTDFPowerFlowData = PowerFlowData{
    PTDFDCPowerFlow,
    PNM.DC_PTDF_Matrix,
    PNM.DC_ABA_Matrix_Unfactorized,
}

"""A type alias for a `PowerFlowData` struct whose type parameters
are configured for the `vPTDFDCPowerFlow` method."""
const vPTDFPowerFlowData = PowerFlowData{
    vPTDFDCPowerFlow,
    <:PNM.DC_vPTDF_Matrix,
    PNM.DC_ABA_Matrix_Unfactorized,
}
get_metadata_matrix(pfd::Union{PTDFPowerFlowData, vPTDFPowerFlowData}) =
    pfd.power_network_matrix

"""A type alias for a `PowerFlowData` struct whose type parameters
are configured for the `DCPowerFlow` method."""
const ABAPowerFlowData = PowerFlowData{
    DCPowerFlow,
    PNM.DC_ABA_Matrix_Unfactorized,
    PNM.DC_BA_Matrix,
}
get_metadata_matrix(pfd::ABAPowerFlowData) = pfd.aux_network_matrix

# true getters for fields:
get_pf(pfd::PowerFlowData) = pfd.pf
get_bus_active_power_injections(pfd::PowerFlowData) = pfd.bus_active_power_injections
get_bus_reactive_power_injections(pfd::PowerFlowData) = pfd.bus_reactive_power_injections
get_bus_active_power_withdrawals(pfd::PowerFlowData) = pfd.bus_active_power_withdrawals
get_bus_active_power_constant_current_withdrawals(pfd::PowerFlowData) =
    pfd.bus_active_power_constant_current_withdrawals
get_bus_active_power_constant_impedance_withdrawals(pfd::PowerFlowData) =
    pfd.bus_active_power_constant_impedance_withdrawals
get_bus_reactive_power_withdrawals(pfd::PowerFlowData) = pfd.bus_reactive_power_withdrawals
get_bus_reactive_power_constant_current_withdrawals(pfd::PowerFlowData) =
    pfd.bus_reactive_power_constant_current_withdrawals
get_bus_reactive_power_constant_impedance_withdrawals(pfd::PowerFlowData) =
    pfd.bus_reactive_power_constant_impedance_withdrawals
get_bus_reactive_power_bounds(pfd::PowerFlowData) = pfd.bus_reactive_power_bounds
get_bus_generic_hvdc_power(pfd::PowerFlowData) = pfd.bus_generic_hvdc_power
get_bus_lcc_vsc_power(pfd::PowerFlowData) = pfd.bus_lcc_vsc_power
get_bus_phase_shift_injections(pfd::PowerFlowData) = pfd.bus_phase_shift_injections
get_arc_phase_shift_flow_offsets(pfd::PowerFlowData) = pfd.arc_phase_shift_flow_offsets
get_generic_hvdc_flows(pfd::PowerFlowData) = pfd.generic_hvdc_flows
get_bus_slack_participation_factors(pfd::PowerFlowData) =
    pfd.bus_slack_participation_factors
get_bus_type(pfd::PowerFlowData) = pfd.bus_type
get_bus_magnitude(pfd::PowerFlowData) = pfd.bus_magnitude
get_bus_voltage_setpoint(pfd::PowerFlowData) = pfd.bus_voltage_setpoint

# The buses of `unscheduled_buses`, filled or not, in row order.
function _recorded_buses(data::PowerFlowData)
    bus_lookup = get_bus_lookup(data)
    buses = collect(keys(data.unscheduled_buses))
    sort!(buses; by = bus -> bus_lookup[bus])
    return buses
end

"""
    get_unscheduled_buses(data::PowerFlowData) -> Vector{Int}

The PV and REF buses of `data` that have no voltage setpoint and whose magnitude has not been
supplied, by [`load_outputs!`](@ref) or through [`mark_scheduled!`](@ref), in row order. An AC
solve throws while any remain.
"""
function get_unscheduled_buses(data::PowerFlowData)
    return filter(bus -> bus ∉ data.filled_buses, _recorded_buses(data))
end

"""
    mark_scheduled!(data::PowerFlowData, bus_number::Int)

Record that the voltage target of `bus_number`, a bus of `data.unscheduled_buses`, has been
written into `bus_voltage_setpoint`, so that an AC solve accepts the bus, and copy the target
into `bus_magnitude`. [`load_outputs!`](@ref) calls it for every such bus. A bus can be marked
again when a later load replaces its target. A bus outside the record, or one whose target is
still NaN at a time step, is an `ArgumentError`.
"""
function mark_scheduled!(data::PowerFlowData, bus_number::Int)
    if !haskey(data.unscheduled_buses, bus_number)
        throw(ArgumentError(_not_recorded_message(bus_number, data.unscheduled_buses)))
    end
    row = get_bus_lookup(data)[bus_number]
    target = view(get_bus_voltage_setpoint(data), row, :)
    if any(isnan, target)
        throw(
            ArgumentError(
                "mark_scheduled!: bus $bus_number has no voltage target at time step " *
                "$(findfirst(isnan, target)). Write its magnitude into " *
                "`bus_voltage_setpoint` at every time step first.",
            ),
        )
    end
    view(get_bus_magnitude(data), row, :) .= target
    push!(data.filled_buses, bus_number)
    return
end

function _not_recorded_message(
    bus_number::Int,
    record::Dict{Int, Vector{Tuple{DataType, String}}},
)
    recorded = sort!(collect(keys(record)))
    n = length(recorded)
    listing = _count_and_first(
        n, "1 bus", "$n buses", string(first(recorded, MAX_LISTED_SHOWN)))
    return "mark_scheduled!: bus $bus_number is not a PV or REF bus without a voltage " *
           "setpoint in this PowerFlowData, so it has no magnitude to supply. The record " *
           "holds $listing. A reduced node is recorded under its representative bus."
end

"""
    get_missing_active_power_inputs(data::PowerFlowData) -> Vector{Tuple{DataType, String}}

The `(type, name)` of each device whose active power the solve needs as an input, whose setpoint
is null, and whose power [`add_active_power!`](@ref) has not supplied since the build or the last
[`clear_injection_data!`](@ref), sorted by type and name. A solve throws while any remain.
"""
function get_missing_active_power_inputs(data::PowerFlowData)
    devices = [
        device for device in keys(data.null_active_inputs) if
        !haskey(data.supplied_active_inputs, device)
    ]
    sort!(devices; by = _machine_label)
    return devices
end

function _record_supplied_active_power!(
    data::PowerFlowData,
    device::PSY.StaticInjection,
    power::AbstractVector{Float64},
)
    isempty(data.null_active_inputs) && return
    key = (typeof(device), PSY.get_name(device))
    if haskey(data.null_active_inputs, key)
        supplied = get!(data.supplied_active_inputs, key) do
            zeros(length(power))
        end
        supplied .+= power
    end
    return
end

"""The active power that `device` gives the injections of `data` at `time_step`, per unit on the
system base: the power that [`add_active_power!`](@ref) supplied for its null setpoint, else its
start value."""
function _input_active_power(
    data::PowerFlowData,
    device::PSY.StaticInjection,
    time_step::Int,
)
    supplied = data.supplied_active_inputs
    if !isempty(supplied)
        key = (typeof(device), PSY.get_name(device))
        if haskey(supplied, key)
            return supplied[key][time_step]
        end
    end
    return _active_start(device)
end

# A missing input would solve as 0.0 and move its power to the reference bus.
function _check_active_power_inputs(data::PowerFlowData)
    devices = get_missing_active_power_inputs(data)
    isempty(devices) && return
    n = length(devices)
    listing = join(
        (data.null_active_inputs[d] for d in first(devices, MAX_LISTED_SHOWN)), " ")
    throw(
        ArgumentError(
            _count_and_first(n, "1 device has no active power",
                "$n devices have no active power", listing) *
            " A caller can also supply the power with `add_active_power!`.",
        ),
    )
end

get_bus_angles(pfd::PowerFlowData) = pfd.bus_angles
get_arc_active_power_flow_from_to(pfd::PowerFlowData) =
    pfd.arc_active_power_flow_from_to
get_arc_reactive_power_flow_from_to(pfd::PowerFlowData) =
    pfd.arc_reactive_power_flow_from_to
get_arc_active_power_flow_to_from(pfd::PowerFlowData) =
    pfd.arc_active_power_flow_to_from
get_arc_reactive_power_flow_to_from(pfd::PowerFlowData) =
    pfd.arc_reactive_power_flow_to_from
get_arc_angle_differences(pfd::PowerFlowData) = pfd.arc_angle_differences
get_time_step_map(pfd::PowerFlowData) = pfd.time_step_map
get_power_network_matrix(pfd::PowerFlowData) = pfd.power_network_matrix
get_aux_network_matrix(pfd::PowerFlowData) = pfd.aux_network_matrix

get_neighbor(pfd::PowerFlowData) = pfd.neighbors
supports_multi_period(::PowerFlowData) = true
get_converged(pfd::PowerFlowData) = pfd.converged
"""
    get_exit_status(data::PowerFlowData)

Return the [`ExitStatus`](@ref) of each time step of `data`.

The AC solve checks the VSC converter limits, and the generator reactive power limits when
`check_reactive_power_limits` is true. A violation gives `CONVERGED_OUT_OF_BOUNDS`, and
`data.converged` stays true. Under [`StrictViolation`](@ref) a generator violation gives the same
status, `data.converged` is false, and the solve throws. The DC solve checks no limits. A controlled
device that does not reach its band does not change the status.
"""
get_exit_status(pfd::PowerFlowData) = pfd.exit_status
"""Iterations per time step of the latest AC solve, summed over every iterative solve that step
ran (Q-limit and area-interchange passes). 0 for a start already within tolerance and
for DC power flows."""
get_iterations(pfd::PowerFlowData) = pfd.iterations
get_loss_factors(pfd::PowerFlowData) = pfd.loss_factors
get_voltage_stability_factors(pfd::PowerFlowData) = pfd.voltage_stability_factors
get_arc_active_power_losses(pfd::PowerFlowData) = pfd.arc_active_power_losses
get_controlled_devices(pfd::PowerFlowData) = pfd.controlled_devices
get_inner_control(pfd::PowerFlowData) = pfd.inner_control

# Field getter for expanded slack participation factors (one dict per time step)
# Named "computed" to distinguish from the user-supplied pf.generator_slack_participation_factors
get_computed_gspf(pfd::PowerFlowData) = pfd.computed_generator_slack_participation_factors

# Delegating getters: delegate to the stored PowerFlowEvaluationModel
get_calculate_loss_factors(pfd::PowerFlowData) = get_calculate_loss_factors(pfd.pf)
get_calculate_voltage_stability_factors(pfd::PowerFlowData) =
    get_calculate_voltage_stability_factors(pfd.pf)
get_log_solver_diagnostics(pfd::PowerFlowData) = get_log_solver_diagnostics(pfd.pf)
get_network_reductions(pfd::PowerFlowData) = get_network_reductions(pfd.pf)
"""
    get_time_steps(pfd::PowerFlowData)

Number of time steps configured on the embedded [`PowerFlowEvaluationModel`](@ref).
"""
get_time_steps(pfd::PowerFlowData) = get_time_steps(pfd.pf)
get_time_step_names(pfd::PowerFlowData) = get_time_step_names(pfd.pf)
get_correct_bustypes(pfd::PowerFlowData) = get_correct_bustypes(pfd.pf)

# LCC getters.
get_lcc_setpoint_at_rectifier(pfd::PowerFlowData) = pfd.lcc.setpoint_at_rectifier
get_lcc_p_set(pfd::PowerFlowData) = pfd.lcc.p_set
get_lcc_dc_line_resistance(pfd::PowerFlowData) = pfd.lcc.dc_line_resistance
get_lcc_rectifier_tap(pfd::PowerFlowData) = pfd.lcc.rectifier.tap
get_lcc_inverter_tap(pfd::PowerFlowData) = pfd.lcc.inverter.tap
get_lcc_rectifier_thyristor_angle(pfd::PowerFlowData) = pfd.lcc.rectifier.thyristor_angle
get_lcc_inverter_thyristor_angle(pfd::PowerFlowData) = pfd.lcc.inverter.thyristor_angle
get_lcc_rectifier_phi(pfd::PowerFlowData) = pfd.lcc.rectifier.phi
get_lcc_inverter_phi(pfd::PowerFlowData) = pfd.lcc.inverter.phi
get_lcc_rectifier_bus(pfd::PowerFlowData) = pfd.lcc.rectifier.bus
get_lcc_inverter_bus(pfd::PowerFlowData) = pfd.lcc.inverter.bus
get_lcc_rectifier_transformer_reactance(pfd::PowerFlowData) =
    pfd.lcc.rectifier.transformer_reactance
get_lcc_inverter_transformer_reactance(pfd::PowerFlowData) =
    pfd.lcc.inverter.transformer_reactance
get_lcc_rectifier_min_thyristor_angle(pfd::PowerFlowData) =
    pfd.lcc.rectifier.min_thyristor_angle
get_lcc_inverter_min_thyristor_angle(pfd::PowerFlowData) =
    pfd.lcc.inverter.min_thyristor_angle
get_lcc_i_dc(pfd::PowerFlowData) = pfd.lcc.i_dc
get_dc_network(pfd::PowerFlowData) = pfd.dc_network[]
# pseudo getter.
get_lcc_count(data::PowerFlowData) = length(data.lcc.rectifier.bus)

get_area_interchange_data(pfd::PowerFlowData) = pfd.area_interchange
n_controlled_areas(pfd::PowerFlowData) = n_controlled_areas(pfd.area_interchange)

# auxiliary getters for the fields of PowerNetworkMatrices we're storing:
# most things we patch through to calls on the metadata matrix:
"""
    get_bus_lookup(pfd::PowerFlowData)

Bus number → row index lookup for matrices stored in `pfd` (via the metadata
[`PowerNetworkMatrices`](https://sienna-platform.github.io/PowerNetworkMatrices.jl/stable/)
matrix). Use this when mapping device buses from a [`PowerSystems.System`](@extref)
onto [`PowerFlowData`](@ref) injection and withdrawal arrays.
"""
get_bus_lookup(pfd::PowerFlowData) = PNM.get_bus_lookup(get_metadata_matrix(pfd))
get_bus_axis(pfd::PowerFlowData) = PNM.get_bus_axis(get_metadata_matrix(pfd))
get_arc_lookup(pfd::PowerFlowData) = PNM.get_arc_lookup(get_metadata_matrix(pfd))
get_arc_axis(pfd::PowerFlowData) = PNM.get_arc_axis(get_metadata_matrix(pfd))
get_network_reduction_data(pfd::PowerFlowData) =
    PNM.get_network_reduction_data(get_metadata_matrix(pfd))
get_valid_ix(pdf::PowerFlowData) = Not(PNM.get_ref_bus_position(get_metadata_matrix(pdf)))

# the ybus matrix itself doesn't have an arc axis, so we have to special-case it.
get_arc_lookup(pfd::ACPowerFlowData) =
    PNM.get_arc_lookup(pfd.power_network_matrix.arc_admittance_from_to)
get_arc_axis(pfd::ACPowerFlowData) =
    PNM.get_arc_axis(pfd.power_network_matrix.arc_admittance_from_to)

# used for shifting angles relative to REF bus after DC solve.
subnetwork_axes(data::PTDFPowerFlowData) = data.aux_network_matrix.subnetwork_axes
subnetwork_axes(data::vPTDFPowerFlowData) = data.aux_network_matrix.subnetwork_axes
subnetwork_axes(data::ABAPowerFlowData) = data.power_network_matrix.subnetwork_axes
subnetwork_axes(data::ACPowerFlowData) = data.power_network_matrix.subnetwork_axes

# so we can initialize things to the correct size inside the below constructor.
# No `PowerFlowData` instance, so can't call get_arc_axis or similar to get the size.
arc_count(::AbstractACPowerFlow,
    power_network_matrix::PNM.PowerNetworkMatrix,
    ::Union{PNM.PowerNetworkMatrix, Nothing}) = length(PNM.get_arc_axis(power_network_matrix.arc_admittance_from_to))
bus_count(::AbstractACPowerFlow,
    power_network_matrix::PNM.PowerNetworkMatrix,
    ::Union{PNM.PowerNetworkMatrix, Nothing}) = length(PNM.get_bus_axis(power_network_matrix))

arc_count(::Union{PTDFDCPowerFlow, vPTDFDCPowerFlow},
    power_network_matrix::PNM.PowerNetworkMatrix,
    ::Union{PNM.PowerNetworkMatrix, Nothing}) =
    length(PNM.get_arc_axis(power_network_matrix))
bus_count(::Union{PTDFDCPowerFlow, vPTDFDCPowerFlow},
    power_network_matrix::PNM.PowerNetworkMatrix,
    ::Union{PNM.PowerNetworkMatrix, Nothing}) =
    length(PNM.get_bus_axis(power_network_matrix))

arc_count(::DCPowerFlow,
    power_network_matrix::PNM.PowerNetworkMatrix,
    aux_network_matrix::Union{PNM.PowerNetworkMatrix, Nothing}) =
    length(PNM.get_arc_axis(aux_network_matrix))
bus_count(::DCPowerFlow,
    power_network_matrix::PNM.PowerNetworkMatrix,
    aux_network_matrix::Union{PNM.PowerNetworkMatrix, Nothing}) =
    length(PNM.get_bus_axis(aux_network_matrix))

_make_arc_active_power_losses(::AbstractDCPowerFlow, n_arcs, n_time_steps) =
    zeros(n_arcs, n_time_steps)
_make_arc_active_power_losses(::PowerFlowEvaluationModel, n_arcs, n_time_steps) = nothing

_make_q_limit_flipped(::AbstractACPowerFlow, n_buses, n_time_steps) =
    fill(false, n_buses, n_time_steps)
_make_q_limit_flipped(::PowerFlowEvaluationModel, n_buses, n_time_steps) =
    fill(false, 0, 0)

"""
Sets the two `PowerNetworkMatrix` fields and a few others (`time_steps`, `time_step_map`),
then creates arrays of default values (usually zeros) for the rest.
"""
function PowerFlowData(
    pf::T,
    power_network_matrix::M,
    aux_network_matrix::N,
    n_lccs::Int;
    neighbors = Vector{Set{Int}}(),
    arc_lossy_admittance_from_to::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing} = nothing,
    arc_lossy_admittance_to_from::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing} = nothing,
    arc_bus_incidence::Union{SparseMatrixCSC{Int8, Int}, Nothing} = nothing,
    ba_matrix::SparseMatrixCSC{Float64, Int} = spzeros(Float64, Int, 0, 0),
    dc_start_factor::Union{Nothing, PNM.LinearSolverCache} = nothing,
    controlled_devices::Union{Nothing, ControlledDeviceSet} = nothing,
) where {
    T <: PowerFlowEvaluationModel,
    M <: PNM.PowerNetworkMatrix,
    N <: Union{PNM.PowerNetworkMatrix, Nothing},
}
    n_time_steps = get_time_steps(pf)
    time_step_names = get_time_step_names(pf)
    if n_time_steps != 0
        if length(time_step_names) == 0
            time_step_names = [string(i) for i in 1:n_time_steps]
        elseif length(time_step_names) != n_time_steps
            error("time_step_names field must have same length as n_time_steps")
        end
    end
    time_step_map = Dict(zip([i for i in 1:n_time_steps], time_step_names))

    n_buses = bus_count(pf, power_network_matrix, aux_network_matrix)
    n_arcs = arc_count(pf, power_network_matrix, aux_network_matrix)
    calculate_loss_factors = get_calculate_loss_factors(pf)
    calculate_voltage_stability_factors = get_calculate_voltage_stability_factors(pf)

    lcc_parameters = LCCParameters(n_time_steps, n_lccs)
    q_limit_flipped = _make_q_limit_flipped(pf, n_buses, n_time_steps)
    return PowerFlowData(
        pf,
        zeros(n_buses, n_time_steps), # bus_active_power_injections
        zeros(n_buses, n_time_steps), # bus_reactive_power_injections
        zeros(n_buses, n_time_steps), # bus_active_power_withdrawals
        zeros(n_buses, n_time_steps), # bus_reactive_power_withdrawals
        zeros(n_buses, n_time_steps), # bus_active_power_constant_current_withdrawals
        zeros(n_buses, n_time_steps), # bus_reactive_power_constant_current_withdrawals
        zeros(n_buses, n_time_steps), # bus_active_power_constant_impedance_withdrawals
        zeros(n_buses, n_time_steps), # bus_reactive_power_constant_impedance_withdrawals
        LoadCut(get_low_voltage_load_model(pf)), # load_cut
        fill((-Inf, Inf), (n_buses, n_time_steps)), # bus_reactive_power_bounds
        spzeros(n_buses, n_time_steps), # bus_slack_participation_factors
        zeros(n_buses, n_time_steps), # bus_active_power_range
        Vector{Dict{Tuple{DataType, String}, Float64}}(), # computed_generator_slack_participation_factors
        fill(PSY.ACBusTypes.PQ, (n_buses, n_time_steps)), # bus_type
        ones(n_buses, n_time_steps), # bus_magnitude
        ones(n_buses, n_time_steps), # bus_voltage_setpoint
        Dict{Int, Vector{Tuple{DataType, String}}}(), # unscheduled_buses
        Set{Int}(), # filled_buses
        Dict{Tuple{DataType, String}, String}(), # null_active_inputs
        Dict{Tuple{DataType, String}, Vector{Float64}}(), # supplied_active_inputs
        fill(PSY.ACBusTypes.PQ, n_buses), # start_bus_type
        zeros(n_buses, n_time_steps), # bus_angles
        zeros(n_arcs, n_time_steps), # arc_active_power_flow_from_to
        zeros(n_arcs, n_time_steps), # arc_reactive_power_flow_from_to
        zeros(n_arcs, n_time_steps), # arc_active_power_flow_to_from
        zeros(n_arcs, n_time_steps), # arc_reactive_power_flow_to_from
        zeros(n_arcs, n_time_steps), # arc_angle_differences
        Dict{Tuple{Int, Int}, Tuple{Float64, Float64}}(), # generic_hvdc_flows
        zeros(n_buses, n_time_steps), # bus_generic_hvdc_power
        zeros(n_buses, n_time_steps), # bus_lcc_vsc_power
        zeros(n_buses), # bus_phase_shift_injections
        zeros(n_arcs), # arc_phase_shift_flow_offsets
        time_step_map,
        power_network_matrix,
        aux_network_matrix,
        arc_bus_incidence,
        ba_matrix,
        dc_start_factor,
        neighbors,
        falses(n_time_steps), # converged
        fill(ExitStatus.NOT_SOLVED, n_time_steps), # exit_status
        zeros(Int, n_time_steps), # iterations
        SolveCounters(n_time_steps), # solve_counters
        q_limit_flipped,
        zeros(size(q_limit_flipped)), # q_limit_start
        zeros(Int, n_time_steps), # q_limit_rounds
        calculate_loss_factors ? zeros(n_buses, n_time_steps) : nothing, # loss_factors
        calculate_voltage_stability_factors ? zeros(n_buses, n_time_steps) : nothing, # voltage_stability_factors
        _make_arc_active_power_losses(pf, n_arcs, n_time_steps), # arc_active_power_losses
        lcc_parameters,
        AreaInterchangeData(
            ControlledArea[],
            AreaTie[],
            DCTie[],
            get_interchange_tolerance(pf),
            Float64[],
            zeros(Float64, 0, n_time_steps),
            ControlledArea[],
            AreaTie[],
            DCTie[],
            zeros(Float64, 0, n_time_steps),
            Dict{Int, Vector{RelaxedAreaRecord}}(),
            OffAreaLoad[],
            OffAreaLoad[],
            Vector{Int}[],
        ), # area_interchange (populated in initialize_power_flow_data!)
        Base.RefValue{DCNetwork}(DCNetwork()), # dc_network (built in initialize_DCNetwork!)
        arc_lossy_admittance_from_to,
        arc_lossy_admittance_to_from,
        Base.RefValue{Union{Nothing, SolverCache}}(nothing), # solver_cache (lazily populated)
        controlled_devices,
        InnerControlSet(), # inner_control (built in make_and_initialize_power_flow_data)
        Base.RefValue{Union{Nothing, ACJacobianStructureCache}}(nothing), # ac_jacobian_structure_cache
        Base.RefValue{Union{Nothing, AbstractNRCache}}(nothing), # polar_nr_cache (lazily populated)
        WorkerSlot[], # worker_slots
    )
end

"""Total HVDC net power injection at a bus that the solve reads: the generic two-terminal HVDC
power plus the fixed LCC and VSC power. AC data holds no fixed LCC or VSC power
(`_check_no_lcc_vsc_power`), so its total is the generic HVDC power."""
@inline function get_bus_total_hvdc_power(pfd::PowerFlowData, ix::Int, time_step::Int)
    return pfd.bus_generic_hvdc_power[ix, time_step] + pfd.bus_lcc_vsc_power[ix, time_step]
end

@inline get_bus_total_hvdc_power(pfd::ACPowerFlowData, ix::Int, time_step::Int) =
    pfd.bus_generic_hvdc_power[ix, time_step]

# The scheduled active power balance of a bus row: injections less constant power withdrawals,
# plus the HVDC power.
@inline _scheduled_active_power_balance(pfd::PowerFlowData, ix::Int, time_step::Int) =
    pfd.bus_active_power_injections[ix, time_step] -
    pfd.bus_active_power_withdrawals[ix, time_step] +
    get_bus_total_hvdc_power(pfd, ix, time_step)

# The balance that a DC solve reads, with the phase-shifter injection.
@inline _net_active_power_injection(pfd::PowerFlowData, ix::Int, time_step::Int) =
    _scheduled_active_power_balance(pfd, ix, time_step) +
    pfd.bus_phase_shift_injections[ix]

# The DC start of an AC solve counts the ZIP loads at the voltage magnitudes of the start.
@inline _net_active_power_injection(pfd::ACPowerFlowData, ix::Int, time_step::Int) =
    pfd.bus_active_power_injections[ix, time_step] -
    get_bus_active_power_total_withdrawals(pfd, ix, time_step) +
    get_bus_total_hvdc_power(pfd, ix, time_step) +
    pfd.bus_phase_shift_injections[ix]

"""Total active power withdrawn at a bus, including the ZIP terms: the constant-power
withdrawal plus the constant-current and constant-impedance withdrawals evaluated at the
bus's current voltage magnitude. This is the `P_load_total` that `ACPowerFlowResidual`
forms `P_net` from, so state and data must both be built from it rather than from
`bus_active_power_withdrawals` alone."""
@inline function get_bus_active_power_total_withdrawals(
    pfd::PowerFlowData,
    ix::Int,
    time_step::Int,
)
    return pfd.bus_active_power_withdrawals[ix, time_step] +
           pfd.bus_active_power_constant_current_withdrawals[ix, time_step] *
           pfd.bus_magnitude[ix, time_step] +
           pfd.bus_active_power_constant_impedance_withdrawals[ix, time_step] *
           pfd.bus_magnitude[ix, time_step]^2
end

"""Total reactive power withdrawn at a bus, including the ZIP terms. The reactive
counterpart of [`get_bus_active_power_total_withdrawals`](@ref). `vm` is the voltage
magnitude of the ZIP terms."""
@inline function get_bus_reactive_power_total_withdrawals(
    pfd::PowerFlowData,
    ix::Int,
    time_step::Int,
    vm::Float64 = pfd.bus_magnitude[ix, time_step],
)
    return pfd.bus_reactive_power_withdrawals[ix, time_step] +
           pfd.bus_reactive_power_constant_current_withdrawals[ix, time_step] * vm +
           pfd.bus_reactive_power_constant_impedance_withdrawals[ix, time_step] * vm^2
end

"""Withdrawals excluding the constant-impedance term, which rectangular/mixed fold into
`Y_bus_eff` (`fold_zip_constant_z!`) instead of carrying in the state."""
function get_bus_active_power_non_impedance_withdrawals(
    pfd::PowerFlowData,
    ix::Int,
    time_step::Int,
)
    return pfd.bus_active_power_withdrawals[ix, time_step] +
           pfd.bus_active_power_constant_current_withdrawals[ix, time_step] *
           pfd.bus_magnitude[ix, time_step]
end

function get_bus_reactive_power_non_impedance_withdrawals(
    pfd::PowerFlowData,
    ix::Int,
    time_step::Int,
)
    return pfd.bus_reactive_power_withdrawals[ix, time_step] +
           pfd.bus_reactive_power_constant_current_withdrawals[ix, time_step] *
           pfd.bus_magnitude[ix, time_step]
end

_clear_off_area_loads!(::PowerFlowData) = nothing

_reset_all_q_limit_states!(::PowerFlowData) = nothing
function _reset_all_q_limit_states!(pfd::ACPowerFlowData)
    for ts in axes(pfd.q_limit_flipped, 2)
        _reset_q_limit_state!(pfd, ts)
    end
    fill!(pfd.q_limit_start, 0.0)
    fill!(pfd.inner_control.loaded_u, NaN)
    return
end

"""
    reset_nan_voltages!(data::PowerFlowData)

Reset each time step column of `data` that holds a NaN voltage to a start value.
An angle column resets to 0.0. A magnitude column resets to the current voltage setpoints
(`bus_voltage_setpoint`): the voltage setpoint of a PV or REF bus as built or as last written by
a caller, 1.0 for a bus without a setpoint (see [`get_unscheduled_buses`](@ref)) until
[`load_outputs!`](@ref) or a caller writes one, and the start magnitude of a PQ bus. A failed
AC solve leaves NaN in the whole column of its time step.

The function also returns the LCC taps and angles, the VSC converter and DC node states, and the
area slack powers of such a column to their start values.
"""
function reset_nan_voltages!(data::PowerFlowData)
    angles = get_bus_angles(data)
    magnitudes = get_bus_magnitude(data)
    setpoints = get_bus_voltage_setpoint(data)
    failed = [t for t in axes(magnitudes, 2) if any(isnan, view(magnitudes, :, t))]
    for t in axes(angles, 2)
        if any(isnan, view(angles, :, t))
            angles[:, t] .= 0.0
        end
    end
    _reset_nan_magnitudes!(magnitudes, setpoints)
    # The start values of these states read the magnitudes above.
    foreach(t -> _reset_solver_states!(data, t), failed)
    return
end

_reset_solver_states!(::PowerFlowData, ::Int) = nothing
# The Newton states that are not bus voltages. A failed solve leaves its last iterate in them.
function _reset_solver_states!(data::ACPowerFlowData, ts::Int)
    data.area_interchange.delta_p[:, ts] .= 0.0
    if get_lcc_count(data) > 0
        for converter in (data.lcc.rectifier, data.lcc.inverter)
            converter.tap[:, ts] .= converter.tap_setpoint
            converter.thyristor_angle[:, ts] .=
                view(converter.thyristor_angle_setpoint, :, ts)
        end
        _start_lcc_taps!(data, ts)
        _update_ybus_lcc!(data, ts)
    end
    dcn = get_dc_network(data)
    if has_dc_network(dcn)
        _start_dc_network!(dcn, view(data.bus_magnitude, :, ts), ts)
    end
    return
end

function _reset_nan_magnitudes!(magnitudes::Matrix{Float64}, setpoints::Matrix{Float64})
    for t in axes(magnitudes, 2)
        if any(isnan, view(magnitudes, :, t))
            for row in axes(magnitudes, 1)
                # NaN marks a bus without a voltage target.
                magnitudes[row, t] =
                    ifelse(isnan(setpoints[row, t]), 1.0, setpoints[row, t])
            end
        end
    end
    return
end

"""
    clear_injection_data!(pfd::PowerFlowData)

Set the injections and the withdrawals of `pfd` to zero, so that a caller can add new ones. Also
change each bus that a Q limit switched to PQ back to PV, reset the NaN voltages that a failed solve left ([`reset_nan_voltages!`](@ref)), the off-area
loads and the FACTS state, and forget the active powers that [`add_active_power!`](@ref)
supplied.
"""
function clear_injection_data!(pfd::PowerFlowData)
    pfd.bus_active_power_injections .= 0.0
    pfd.bus_reactive_power_injections .= 0.0
    pfd.bus_active_power_withdrawals .= 0.0
    pfd.bus_active_power_constant_current_withdrawals .= 0.0
    pfd.bus_active_power_constant_impedance_withdrawals .= 0.0
    pfd.bus_reactive_power_withdrawals .= 0.0
    pfd.bus_reactive_power_constant_current_withdrawals .= 0.0
    pfd.bus_reactive_power_constant_impedance_withdrawals .= 0.0
    empty!(pfd.supplied_active_inputs)
    _reset_all_q_limit_states!(pfd)
    reset_nan_voltages!(pfd)
    _clear_off_area_loads!(pfd)
    _reset_facts_state!(get_controlled_devices(pfd))
    return
end

function _calculate_neighbors(
    Yb::PNM.Ybus{
        Tuple{Vector{Int64}, Vector{Int64}},
        Tuple{Dict{Int64, Int64}, Dict{Int64, Int64}},
    },
)
    I, J, V = SparseArrays.findnz(Yb.data)
    neighbors = [Set{Int}([i]) for i in 1:length(Yb.axes[1])]
    for nz in eachindex(V)
        push!(neighbors[I[nz]], J[nz])
        push!(neighbors[J[nz]], I[nz])
    end
    return neighbors
end

# A DegreeTwoReduction that reduces reactive-power injectors folds away shunts and
# synchronous condensers, discarding the reactive injections the AC solution depends
# on; the default of `true` is only safe for DC power flow.
_assert_ac_reduction_supported(::PNM.NetworkReduction) = nothing
function _assert_ac_reduction_supported(nr::PNM.DegreeTwoReduction)
    PNM.get_reduce_reactive_power_injectors(nr) || return
    throw(
        IS.ConflictingInputsError(
            "DegreeTwoReduction with `reduce_reactive_power_injectors = true` is not \
             supported with AC power flow: reducing reactive-power injectors (e.g. a \
             shunt FixedAdmittance or a SynchronousCondenser) discards reactive \
             injections the AC solution depends on. Pass \
             `DegreeTwoReduction(; reduce_reactive_power_injectors = false)` instead.",
        ),
    )
end

# NOTE: remove this once network reductions are fully implemented
function network_reduction_message(
    nrs::Vector{PNM.NetworkReduction},
    m::PowerFlowEvaluationModel,
)
    if m isa ACPowerFlow && any(isa.(nrs, (PNM.WardReduction,)))
        throw(
            IS.NotImplementedError(
                "Ward reduction with AC power flow is not supported yet.",
            ),
        )
    end
    if m isa ACPowerFlow
        foreach(_assert_ac_reduction_supported, nrs)
    end
    if m isa AbstractDCPowerFlow && any(isa.(nrs, (PNM.WardReduction,)))
        @warn "Use Ward reduction with DC power flow with caution. Branch flows for branches in parallel with equivalent branches added by Ward reduction may be incorrect."
    end
    if any(isa.(nrs, (PNM.DegreeTwoReduction,)))
        @warn "Degree 2 network reductions mis-report branch power flows, but bus voltage results are correct. Use with caution."
    end
    return
end

function make_and_initialize_power_flow_data(
    pf::PowerFlowEvaluationModel,
    sys::PSY.System,
    power_network_matrix::M,
    aux_network_matrix::N;
    neighbors = Vector{Set{Int}}(),
    arc_lossy_admittance_from_to::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing} = nothing,
    arc_lossy_admittance_to_from::Union{SparseMatrixCSC{YBUS_ELTYPE, Int}, Nothing} = nothing,
    arc_bus_incidence::Union{SparseMatrixCSC{Int8, Int}, Nothing} = nothing,
    ba_matrix::SparseMatrixCSC{Float64, Int} = spzeros(Float64, Int, 0, 0),
    dc_start_factor::Union{Nothing, PNM.LinearSolverCache} = nothing,
    controlled_devices::Union{Nothing, ControlledDeviceSet} = nothing,
    subnetworks::Dict{Int, Set{Int}} = PNM.find_subnetworks(sys),
) where {M <: PNM.PowerNetworkMatrix, N <: Union{PNM.PowerNetworkMatrix, Nothing}}
    if isnothing(controlled_devices) && _controls_devices(get_device_control(pf))
        @warn "device_control is not LockedControl, but no controlled_devices were supplied \
            to make_and_initialize_power_flow_data — device control will NOT \
            run. Construct via PowerFlowData(pf, sys), or pass a ControlledDeviceSet \
            built with build_controlled_device_set." maxlog = 1
    end
    removed_buses =
        PNM.get_removed_buses(PNM.get_network_reduction_data(power_network_matrix))
    lcc_filter =
        lcc ->
            PSY.get_number(PSY.get_from(PSY.get_arc(lcc))) ∉ removed_buses &&
                PSY.get_number(PSY.get_to(PSY.get_arc(lcc))) ∉ removed_buses
    n_lccs = length(PSY.get_available_components(lcc_filter, PSY.TwoTerminalLCCLine, sys))
    data = PowerFlowData(
        pf,
        power_network_matrix,
        aux_network_matrix,
        n_lccs;
        neighbors = neighbors,
        arc_lossy_admittance_from_to = arc_lossy_admittance_from_to,
        arc_lossy_admittance_to_from = arc_lossy_admittance_to_from,
        arc_bus_incidence = arc_bus_incidence,
        ba_matrix = ba_matrix,
        dc_start_factor = dc_start_factor,
        controlled_devices = controlled_devices,
    )
    @assert length(data.lcc.setpoint_at_rectifier) == n_lccs
    initialize_power_flow_data!(
        data,
        pf,
        sys;
        correct_bustypes = get_correct_bustypes(pf),
        subnetworks = subnetworks,
    )
    build_inner_control_set!(data, pf)
    return data
end

# The components whose buses every network reduction keeps for `pf`: those `pf` selects, the
# converter AC terminals whatever the solve mode, and the area ties under area control.
function _irreducible_component_selector(pf::PowerFlowEvaluationModel)
    selector = PSY.make_selector(_dc_converter_selector(), get_irreducible_components(pf))
    if get_net_interchange_control(pf)
        return PSY.make_selector(
            selector, PSY.make_selector(_joins_two_areas, PSY.ACTransmission))
    end
    return selector
end

# `PNM.find_subnetworks(sys)` builds a second, default Ybus only to find the islands; a matrix
# already built stores them, keyed by reference bus. A reduced matrix has reduced bus axes, so
# reductions keep the `sys` path.
function _subnetworks(
    pf::PowerFlowEvaluationModel,
    sys::PSY.System,
    matrix::PNM.PowerNetworkMatrix,
)
    if !isempty(get_network_reductions(pf))
        return PNM.find_subnetworks(sys)
    end
    return _island_buses(matrix)
end

_island_buses(ybus::PNM.Ybus) =
    Dict{Int, Set{Int}}(k => Set(first(ax)) for (k, ax) in ybus.subnetwork_axes)

# An ABA matrix leaves the reference bus of each island out of the island's axis.
_island_buses(aba::PNM.ABA_Matrix) =
    Dict{Int, Set{Int}}(k => push!(Set(first(ax)), k) for (k, ax) in aba.subnetwork_axes)

# Build the signed arc-bus incidence from PNM's `IncidenceMatrix`, permuted to align its rows/cols
# with `metadata_matrix`'s axes (= `get_arc_axis(data)`/`get_bus_lookup(data)` at solve time);
# the explicit permutation guards against PNM axis drift. `Int8` entries match PNM.
function _signed_arc_bus_incidence(ybus::PNM.Ybus, metadata_matrix::PNM.PowerNetworkMatrix)
    inc = PNM.IncidenceMatrix(ybus)
    arc_lookup = PNM.get_arc_lookup(inc)
    bus_lookup = PNM.get_bus_lookup(inc)
    arc_perm = [arc_lookup[arc] for arc in PNM.get_arc_axis(metadata_matrix)]
    bus_perm = [bus_lookup[bus] for bus in PNM.get_bus_axis(metadata_matrix)]
    return inc.data[arc_perm, bus_perm]
end

# Build the controlled-device set for a solve, or `nothing` when device control is locked or the
# system has no enrollable devices. Taps support time_steps>1 via reset-to-baseline
# (`load_device_state!` resets the shared Y-bus to `d.initial` before each step).
function _build_controlled_devices(
    pf::AbstractACPowerFlow,
    sys::PSY.System,
    power_network_matrix,
)
    return _build_controlled_devices(get_device_control(pf), pf, sys, power_network_matrix)
end

_build_controlled_devices(::LockedControl, pf, sys, power_network_matrix) = nothing

function _build_controlled_devices(::DeviceControlMode, pf, sys, power_network_matrix)
    n_time_steps = get_time_steps(pf)
    nrd = PNM.get_network_reduction_data(power_network_matrix)
    set = build_controlled_device_set(
        sys,
        PNM.get_bus_lookup(power_network_matrix),
        power_network_matrix;
        reverse_bus_search_map = PNM.get_reverse_bus_search_map(nrd),
        n_time_steps = n_time_steps,
    )
    if isempty(set)
        return nothing
    end
    return set
end

"""
    PowerFlowData(
        pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
        sys::PSY.System
    ) -> ACPowerFlowData{<:ACPowerFlowSolverType}

Creates the structure for an AC power flow calculation, given the
[`PowerSystems.System`](@extref) `sys`. Configuration options like `time_steps`,
`time_step_names`, `network_reductions`, and `correct_bustypes` are taken from the
[`AbstractACPowerFlow`](@ref) object (either [`ACPolarPowerFlow`](@ref) or
[`ACRectangularPowerFlow`](@ref)).

Calling this function will not evaluate the power flows and angles. This version is
used to solve AC power flows and returns an [`ACPowerFlowData`](@ref) object.

# Arguments:
- `pf::AbstractACPowerFlow`:
        the settings for the AC power flow solver, including `time_steps`, `time_step_names`,
        `network_reductions`, and `correct_bustypes`.
- `sys::PSY.System`:
        A [`PowerSystems.System`](@extref) object that represents the power
        grid under consideration.

WARNING: functions for the evaluation of the multi-period AC PF still to be implemented.
"""
function PowerFlowData(
    pf::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    sys::PSY.System,
)
    network_reductions = get_network_reductions(pf)
    network_reduction_message(network_reductions, pf)
    power_network_matrix = PNM.Ybus(
        sys;
        network_reductions = _area_network_reductions(pf, sys),
        irreducible_components = _irreducible_component_selector(pf),
        make_arc_admittance_matrices = true,
        include_constant_impedance_loads = false,
    )
    neighbors = _calculate_neighbors(power_network_matrix)

    # The ABA drops one REF bus per island: a network of one-bus islands has nothing to factor.
    n_ref = length(PNM.get_ref_bus_position(power_network_matrix))
    dc_start_factor = nothing
    if get_dc_warm_start(pf) && n_ref < size(power_network_matrix, 1)
        aba_matrix = PNM.ABA_Matrix(power_network_matrix)
        # An AC network can have a singular ABA: it has no DC start then.
        if isempty(_ungrounded_buses(aba_matrix))
            dc_start_factor =
                _dc_initial_cache(PNM.linear_solver_backend("KLU"), aba_matrix)
        end
    end

    controlled_devices = _build_controlled_devices(pf, sys, power_network_matrix)

    return make_and_initialize_power_flow_data(
        pf,
        sys,
        power_network_matrix,
        nothing;
        neighbors = neighbors,
        dc_start_factor = dc_start_factor,
        controlled_devices = controlled_devices,
        subnetworks = _subnetworks(pf, sys, power_network_matrix),
    )
end

# DC Power Flow Data based on ABA and BA matrices
"""
    PowerFlowData(
        pf::DCPowerFlow,
        sys::PSY.System
    ) -> ABAPowerFlowData

Creates a `PowerFlowData` structure configured for a standard DC power flow calculation,
given the [`PowerSystems.System`](@extref) `sys`. Configuration options like
`time_steps`, `time_step_names`, `network_reductions`, and `correct_bustypes` are taken
from the [`DCPowerFlow`](@ref) object.

Calling this function will not evaluate the power flows and angles.
Note that first input is of type [`DCPowerFlow`](@ref): this version is
used to solve DC power flows, and returns an [`ABAPowerFlowData`](@ref) object.

# Arguments:
- [`pf::DCPowerFlow`](@ref PowerFlows.DCPowerFlow):
        Run a DC power flow: internally, store the ABA matrix as `power_network_matrix` and
        the BA matrix as `aux_network_matrix`. Configuration options are taken from this object.
- `sys::PSY.System`:
        A [`PowerSystems.System`](@extref) object that represents the power
        grid under consideration.
"""
function PowerFlowData(
    pf::DCPowerFlow,
    sys::PSY.System,
)
    network_reductions = get_network_reductions(pf)
    network_reduction_message(network_reductions, pf)
    ybus = PNM.Ybus(
        sys;
        network_reductions = network_reductions,
        irreducible_components = _irreducible_component_selector(pf),
        make_arc_admittance_matrices = pf.lossy_flows,
    )
    power_network_matrix = PNM.ABA_Matrix(ybus)
    aux_network_matrix = PNM.BA_Matrix(ybus)
    # `get_arc_axis(data)`/`get_bus_lookup(data)` read the BA (metadata) matrix for this method.
    arc_bus_incidence = _signed_arc_bus_incidence(ybus, aux_network_matrix)

    if pf.lossy_flows
        # Reorder rows of the arc admittance matrices to match the BA matrix arc
        # axis ordering (which is what get_arc_axis(data) returns at solve time).
        ba_arcs = PNM.get_arc_axis(aux_network_matrix)
        ybus_arc_lookup = PNM.get_arc_lookup(ybus.arc_admittance_from_to)
        perm = [ybus_arc_lookup[arc] for arc in ba_arcs]
        arc_lossy_from_to = ybus.arc_admittance_from_to.data[perm, :]
        arc_lossy_to_from = ybus.arc_admittance_to_from.data[perm, :]
    else
        arc_lossy_from_to = nothing
        arc_lossy_to_from = nothing
    end

    return make_and_initialize_power_flow_data(
        pf,
        sys,
        power_network_matrix,
        aux_network_matrix;
        arc_lossy_admittance_from_to = arc_lossy_from_to,
        arc_lossy_admittance_to_from = arc_lossy_to_from,
        arc_bus_incidence = arc_bus_incidence,
        subnetworks = _subnetworks(pf, sys, ybus),
    )
end

# DC Power Flow Data with PTDF matrix
"""
    PowerFlowData(
        pf::PTDFDCPowerFlow,
        sys::PSY.System
    ) -> PTDFPowerFlowData

Creates a `PowerFlowData` structure configured for a Partial Transfer
Distribution Factor Matrix DC power flow calculation, given the
[`PowerSystems.System`](@extref) `sys`. Configuration options like
`time_steps`, `time_step_names`, `network_reductions`, and `correct_bustypes` are taken
from the [`PTDFDCPowerFlow`](@ref) object.

Calling this function will not evaluate the power flows and angles.
Note that first input is of type [`PTDFDCPowerFlow`](@ref): this version is used to solve
DC power flows via the Power Transfer Distribution Factor (PTDF) matrix. This function
returns a [`PTDFPowerFlowData`](@ref) object.

# Arguments:
- [`pf::PTDFDCPowerFlow`](@ref PowerFlows.PTDFDCPowerFlow):
        Run a DC power flow with PTDF matrix: internally, store the PTDF matrix
        as `power_network_matrix` and the ABA matrix as `aux_network_matrix`.
        Configuration options are taken from this object.
- `sys::PSY.System`:
        A [`PowerSystems.System`](@extref) object that represents the power
        grid under consideration.
"""
function PowerFlowData(
    pf::PTDFDCPowerFlow,
    sys::PSY.System,
)
    network_reductions = get_network_reductions(pf)
    network_reduction_message(network_reductions, pf)
    # get the network matrices
    ybus = PNM.Ybus(
        sys;
        network_reductions = network_reductions,
        irreducible_components = _irreducible_component_selector(pf),
    )
    power_network_matrix = PNM.PTDF(ybus)
    aux_network_matrix = PNM.ABA_Matrix(ybus)
    # `get_arc_axis(data)`/`get_bus_lookup(data)` read the PTDF (metadata) matrix for this method.
    arc_bus_incidence = _signed_arc_bus_incidence(ybus, power_network_matrix)
    return make_and_initialize_power_flow_data(
        pf,
        sys,
        power_network_matrix,
        aux_network_matrix;
        arc_bus_incidence = arc_bus_incidence,
        subnetworks = _subnetworks(pf, sys, ybus),
    )
end

# DC Power Flow Data with virtual PTDF matrix
"""
    PowerFlowData(
        pf::vPTDFDCPowerFlow,
        sys::PSY.System
    ) -> vPTDFPowerFlowData

Creates a `PowerFlowData` structure configured for a virtual Partial Transfer
Distribution Factor Matrix DC power flow calculation, given the
[`PowerSystems.System`](@extref) `sys`. Configuration options like
`time_steps`, `time_step_names`, `network_reductions`, and `correct_bustypes` are taken
from the [`vPTDFDCPowerFlow`](@ref) object.

Calling this function will not evaluate the power flows and angles.
Note that first input is of type [`vPTDFDCPowerFlow`](@ref): this version is used to solve
DC power flows using a virtual Power Transfer Distribution Factor (PTDF) matrix. This
function returns a [`vPTDFPowerFlowData`](@ref) object.

# Arguments:
- [`pf::vPTDFDCPowerFlow`](@ref vPTDFDCPowerFlow):
        Run a virtual PTDF power flow: internally, store the virtual PTDF matrix as
        `power_network_matrix` and the ABA matrix as `aux_network_matrix`.
        Configuration options are taken from this object.
- `sys::PSY.System`:
        A [`PowerSystems.System`](@extref) object that represents the power
        grid under consideration.
"""
function PowerFlowData(
    pf::vPTDFDCPowerFlow,
    sys::PSY.System,
)
    network_reductions = get_network_reductions(pf)
    network_reduction_message(network_reductions, pf)

    # get the network matrices
    ybus = PNM.Ybus(
        sys;
        network_reductions = network_reductions,
        irreducible_components = _irreducible_component_selector(pf),
    )
    # evaluates an empty virtual PTDF
    power_network_matrix = PNM.VirtualPTDF(ybus; linear_solver = get_linear_solver(pf))
    aux_network_matrix = PNM.ABA_Matrix(ybus)

    return make_and_initialize_power_flow_data(
        pf,
        sys,
        power_network_matrix,
        aux_network_matrix;
        ba_matrix = PNM.BA_Matrix(ybus).data,
        subnetworks = _subnetworks(pf, sys, ybus),
    )
end

"""Compute arc angle differences for all arcs and all time steps, looking up
bus indices from the arc axis and bus lookup stored in `data`. Used by DC solvers."""
function _compute_arc_angle_differences_from_data!(
    data::PowerFlowData{T, M, N},
) where {
    T <: PowerFlowEvaluationModel,
    M <: PNM.PowerNetworkMatrix,
    N <: Union{PNM.PowerNetworkMatrix, Nothing},
}
    arcs = get_arc_axis(data)
    bus_lookup = get_bus_lookup(data)
    fb_ix = [bus_lookup[bus_no] for bus_no in first.(arcs)]
    tb_ix = [bus_lookup[bus_no] for bus_no in last.(arcs)]
    @views data.arc_angle_differences .=
        data.bus_angles[fb_ix, :] .- data.bus_angles[tb_ix, :]
    return
end

"""
Create an appropriate `PowerFlowContainer` for the given `PowerFlowEvaluationModel` and initialize it from the given `PSY.System`.

Configuration options like `time_steps`, `time_step_names`, `network_reductions`, and
`correct_bustypes` are taken from the `PowerFlowEvaluationModel` object.

# Arguments:
- `pfem::PowerFlowEvaluationModel`: power flow model to construct a container for (e.g., `DCPowerFlow()`)
- `sys::PSY.System`: the [PowerSystems.System](@extref) from which to initialize the
    power flow container
"""
function make_power_flow_container end

make_power_flow_container(
    pfem::AbstractACPowerFlow{<:ACPowerFlowSolverType},
    sys::PSY.System,
) = PowerFlowData(pfem, sys)

make_power_flow_container(pfem::DCPowerFlow, sys::PSY.System) =
    PowerFlowData(pfem, sys)

make_power_flow_container(pfem::PTDFDCPowerFlow, sys::PSY.System) =
    PowerFlowData(pfem, sys)

make_power_flow_container(pfem::vPTDFDCPowerFlow, sys::PSY.System) =
    PowerFlowData(pfem, sys)

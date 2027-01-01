"""
    DCSolverCache{M, B, C, S} <: SolverCache

DC/PTDF persistent cache stored in `data.solver_cache[]`. The factored network matrix `matrix`
and the `backend` form the invalidation key (rebuild when either changes); `cache` is the actual
factorization and `scratch` the per-solve buffers. Subtypes [`SolverCache`](@ref) so it is
type-disjoint from the AC `FastDecoupledCache` that shares the same slot (no sentinel tag needed).
"""
struct DCSolverCache{M, B, C, S} <: SolverCache
    matrix::M
    backend::B
    cache::C
    scratch::S
end

# Per-solve scratch + network-fixed precomputes, reused across time steps and repeated
# solves. Parametrized on `A` (arc-bus incidence) so it stays concrete after the
# function-barrier dispatch.
struct DCSolveScratch{A}
    power_injections::Matrix{Float64}
    p_inj::Matrix{Float64}
    rs::Vector{Float64}
    arc_bus_incidence::A
    # Resolved non-ref bus rows. `get_valid_ix` returns `Not(ref)`, which re-materializes
    # a fresh index vector (~16 KB/call on 2000 buses) on every gather/scatter; store once.
    valid_ix::Vector{Int}
    # Pre-computed from/to bus indices for arc angle differences (avoids per-call allocation)
    fb_ix::Vector{Int}
    tb_ix::Vector{Int}
end

"""
    _make_dc_scratch(data::PowerFlowData) -> DCSolveScratch

Build the `DCSolveScratch` a DC solve reuses across time steps: the injection work
buffers, plus the topology-fixed precomputes (non-reference bus rows, per-arc from/to bus
indices, per-arc equivalent resistances, and the arc-bus incidence). Built once per network
matrix because everything but the work buffers depends only on the topology, not on the
injections that change between steps.
"""
function _make_dc_scratch(data::PowerFlowData)
    n_buses = size(data.bus_active_power_injections, 1)
    valid_ix = collect(1:n_buses)[get_valid_ix(data)]  # resolve Not(ref) → Vector{Int}
    n_ts = size(data.bus_active_power_injections, 2)
    # Pre-compute from/to bus indices for arc angle differences
    arcs = get_arc_axis(data)
    bus_lookup = get_bus_lookup(data)
    fb_ix = [bus_lookup[bus_no] for bus_no in first.(arcs)]
    tb_ix = [bus_lookup[bus_no] for bus_no in last.(arcs)]
    return DCSolveScratch(
        similar(data.bus_active_power_injections),
        Matrix{Float64}(undef, length(valid_ix), n_ts),
        _get_arc_resistances(data),
        data.arc_bus_incidence,
        valid_ix,
        fb_ix,
        tb_ix,
    )
end

"""
    UngroundedDCNetworkError(buses)

The ABA matrix is singular: `buses` have no path to a reference bus through arcs with a
nonzero susceptance.
"""
struct UngroundedDCNetworkError <: Exception
    buses::Vector{Int}
end

function Base.showerror(io::IO, e::UngroundedDCNetworkError)
    shown = join(first(e.buses, 10), ", ")
    print(io, "DC power flow: $(length(e.buses)) buses have no path to a reference bus ")
    print(io, "through branches with a nonzero susceptance (x != 0), for example: $shown.")
    return
end

# The buses of the islands of the ABA matrix that have no tie to a reference bus. A tie is a
# column with a nonzero sum: the reference columns are not in the matrix. A factorization does
# not always detect such a singular matrix, and then it returns wrong angles.
function _ungrounded_buses(aba_matrix::PNM.ABA_Matrix)::Vector{Int}
    M = aba_matrix.data
    rows = SparseArrays.rowvals(M)
    values = SparseArrays.nonzeros(M)
    island = collect(axes(M, 2))
    tied = falses(size(M, 2))
    for j in axes(M, 2)
        total = 0.0
        magnitude = 0.0
        for e in SparseArrays.nzrange(M, j)
            total += values[e]
            magnitude += abs(values[e])
            if !iszero(values[e])
                a = _island_root!(island, j)
                island[a] = _island_root!(island, rows[e])
            end
        end
        tied[j] = abs(total) > length(SparseArrays.nzrange(M, j)) * eps() * magnitude
    end
    grounded = falses(size(M, 2))
    for j in axes(M, 2)
        if tied[j]
            grounded[_island_root!(island, j)] = true
        end
    end
    buses = aba_matrix.axes[1]
    return [buses[j] for j in axes(M, 2) if !grounded[_island_root!(island, j)]]
end

# Union-find with path halving.
function _island_root!(island::Vector{Int}, i::Int)::Int
    while island[i] != i
        island[i] = island[island[i]]
        i = island[i]
    end
    return i
end

function _dc_initial_cache(backend, aba_matrix::PNM.ABA_Matrix)
    buses = _ungrounded_buses(aba_matrix)
    isempty(buses) || throw(UngroundedDCNetworkError(buses))
    M = aba_matrix.data
    cache = PNM.LinearSolverCache(backend, M)
    PNM.factor!(cache, M)
    return cache
end

# Dispatch on the solver-cache slot's concrete type and run the solve inside each arm, so
# no value read from the abstract `RefValue{Union{Nothing,SolverCache}}` slot crosses a
# return boundary as `Any`. `run!` is one of `_run_ptdf_solve!`/`_run_vptdf_solve!`/
# `_run_aba_solve!`, passed as a plain (non-stored) function argument.
_dc_solve!(data, ::Nothing, backend, aba_matrix, run!::F) where {F} =
    _dc_build_cache_and_solve!(data, backend, aba_matrix, _make_dc_scratch(data), run!)

function _dc_solve!(data, entry::DCSolverCache, backend, aba_matrix, run!::F) where {F}
    M = aba_matrix.data
    if entry.matrix === M && typeof(entry.backend) === typeof(backend)
        run!(data, entry.cache, entry.scratch)
        return nothing
    end
    if typeof(entry.backend) !== typeof(backend)
        error(
            "DC solve backend changed from $(typeof(entry.backend)) to $(typeof(backend)) " *
            "on the same PowerFlowData. Construct a new PowerFlowData to switch backends.",
        )
    end
    # Matrix changed under the same backend; scratch is topology-fixed and reused as-is.
    return _dc_build_cache_and_solve!(data, backend, aba_matrix, entry.scratch, run!)
end

function _dc_build_cache_and_solve!(
    data,
    backend,
    aba_matrix,
    scratch::DCSolveScratch,
    run!::F,
) where {F}
    cache = _dc_initial_cache(backend, aba_matrix)
    data.solver_cache[] = DCSolverCache(aba_matrix.data, backend, cache, scratch)
    run!(data, cache, scratch)
    return nothing
end

_convert_to_range(ix::Integer) = ix:ix
_convert_to_range(::Colon) = Colon()

# PERF: cache ref-to-bus-indices dict.
"""
    _shift_angles_to_stored_reference!(data, time_steps = :)

The DC solve computes angles relative to 0 at each subnetwork's ref bus; if the
subnetwork's ref bus has nonzero angle, shift the angles accordingly.
"""
function _shift_angles_to_stored_reference!(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData, ACPowerFlowData},
    time_steps::Union{Colon, Integer} = Colon(),
)
    # normalize a scalar index to a range: in-place broadcasting cannot assign
    # through the zero-dimensional view that scalar indexing produces.
    timestep_range = _convert_to_range(time_steps)
    bus_lookup = get_bus_lookup(data)
    for (ref_bus, ax) in subnetwork_axes(data)
        ref_row = bus_lookup[ref_bus]
        θ_ref = @view data.bus_angles[ref_row, timestep_range]
        all(iszero, θ_ref) && continue
        for bus in first(ax)
            bus == ref_bus && continue
            @views data.bus_angles[bus_lookup[bus], timestep_range] .+= θ_ref
        end
    end
end

function _net_active_power_injections!(
    power_injections::Matrix{Float64},
    data::PowerFlowData,
)
    for t in axes(power_injections, 2), ix in axes(power_injections, 1)
        power_injections[ix, t] = _net_active_power_injection(data, ix, t)
    end
    return
end

# Function barriers: `scratch`/`cache` come out of a `Ref{Any}`, so these typed workers
# let Julia specialize the body on concrete types — one dynamic dispatch at the boundary.
function _run_ptdf_solve!(
    data::PTDFPowerFlowData,
    solver_cache::PNM.LinearSolverCache,
    scratch::DCSolveScratch,
)
    power_injections = scratch.power_injections
    _net_active_power_injections!(power_injections, data)
    mul!(
        data.arc_active_power_flow_from_to,
        transpose(data.power_network_matrix.data),
        power_injections,
    )
    data.arc_active_power_flow_from_to .-= data.arc_phase_shift_flow_offsets
    @. data.arc_active_power_flow_to_from = -data.arc_active_power_flow_from_to
    # HVDC flows stored separately and already calculated: see initialize_power_flow_data!
    valid_ix = scratch.valid_ix
    p_inj = scratch.p_inj
    @views p_inj .= power_injections[valid_ix, :]
    PNM.solve!(solver_cache, p_inj)
    @views data.bus_angles[valid_ix, :] .= p_inj
    _shift_angles_to_stored_reference!(data)
    mul!(data.arc_angle_differences, scratch.arc_bus_incidence, data.bus_angles)
    @. data.arc_active_power_losses = scratch.rs * data.arc_active_power_flow_from_to^2
    data.converged .= true
    data.exit_status .= ExitStatus.CONVERGED
    _adjust_dc_slack_injections!(data, power_injections)
    if get_calculate_loss_factors(data)
        data.loss_factors .= dc_loss_factors(data, scratch.rs)
    end
    return
end

function _run_vptdf_solve!(
    data::vPTDFPowerFlowData,
    solver_cache::PNM.LinearSolverCache,
    scratch::DCSolveScratch,
)
    power_injections = scratch.power_injections
    _net_active_power_injections!(power_injections, data)
    valid_ix = scratch.valid_ix
    p_inj = scratch.p_inj
    @views p_inj .= power_injections[valid_ix, :]
    PNM.solve!(solver_cache, p_inj)
    @views data.bus_angles[valid_ix, :] .= p_inj
    _shift_angles_to_stored_reference!(data)
    # Flows from the one angle solve, as in `_run_aba_solve!`: PTDF rows would cost one
    # single-RHS solve per arc.
    mul!(
        data.arc_active_power_flow_from_to,
        transpose(data.ba_matrix),
        data.bus_angles,
    )
    data.arc_active_power_flow_from_to .-= data.arc_phase_shift_flow_offsets
    @. data.arc_active_power_flow_to_from = -data.arc_active_power_flow_from_to
    # HVDC flows stored separately and already calculated: see initialize_power_flow_data!
    # Use pre-cached fb_ix/tb_ix to avoid per-call allocation
    @views data.arc_angle_differences .=
        data.bus_angles[scratch.fb_ix, :] .- data.bus_angles[scratch.tb_ix, :]
    @. data.arc_active_power_losses = scratch.rs * data.arc_active_power_flow_from_to^2
    data.converged .= true
    data.exit_status .= ExitStatus.CONVERGED
    _adjust_dc_slack_injections!(data, power_injections)
    if get_calculate_loss_factors(data)
        data.loss_factors .= _vptdf_loss_factors(data, scratch.rs, solver_cache, valid_ix)
    end
    return
end

function _run_aba_solve!(
    data::ABAPowerFlowData,
    solver_cache::PNM.LinearSolverCache,
    scratch::DCSolveScratch,
)
    power_injections = scratch.power_injections
    _net_active_power_injections!(power_injections, data)
    valid_ix = scratch.valid_ix
    p_inj = scratch.p_inj
    @views p_inj .= power_injections[valid_ix, :]
    PNM.solve!(solver_cache, p_inj)
    @views data.bus_angles[valid_ix, :] .= p_inj
    _shift_angles_to_stored_reference!(data)

    if !isnothing(data.arc_lossy_admittance_from_to)
        # DC assumption: all bus voltage magnitudes are 1.0 p.u., so V = e^(jθ).
        V = @. exp(1im * data.bus_angles)
        # Explicit dots (not `@.`) because the RHS embeds a matrix-vector product
        # (`admittance * V`), which `@.` would wrongly broadcast as element-wise.
        Sft = V[scratch.fb_ix, :] .* conj.(data.arc_lossy_admittance_from_to * V)
        Stf = V[scratch.tb_ix, :] .* conj.(data.arc_lossy_admittance_to_from * V)
        @. data.arc_active_power_flow_from_to = real(Sft)
        @. data.arc_active_power_flow_to_from = real(Stf)
        @. data.arc_active_power_losses =
            data.arc_active_power_flow_from_to + data.arc_active_power_flow_to_from
    else
        mul!(
            data.arc_active_power_flow_from_to,
            transpose(data.aux_network_matrix.data),
            data.bus_angles,
        )
        data.arc_active_power_flow_from_to .-= data.arc_phase_shift_flow_offsets
        @. data.arc_active_power_flow_to_from = -data.arc_active_power_flow_from_to
        @. data.arc_active_power_losses =
            scratch.rs * data.arc_active_power_flow_from_to^2
    end
    # Δθ = A·θ via cached signed incidence, replacing the per-call fb_ix/tb_ix rebuild
    # in `_compute_arc_angle_differences_from_data!` (~0.38 MB/call).
    mul!(data.arc_angle_differences, scratch.arc_bus_incidence, data.bus_angles)
    data.converged .= true
    data.exit_status .= ExitStatus.CONVERGED
    _adjust_dc_slack_injections!(data, power_injections)
    return
end

"""
    _distribute_dc_slack!(data)

Distribute each subnetwork's active-power imbalance across its participating
buses (including the reference bus) in proportion to `bus_slack_participation_factors`,
writing the result into `bus_active_power_injections`. No-op unless the user configured
distributed slack (explicit factors or headroom mode), detected via a
non-empty `computed_generator_slack_participation_factors`.
"""
function _distribute_dc_slack!(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
)
    isempty(get_computed_gspf(data)) && return
    bus_lookup = get_bus_lookup(data)
    spf = data.bus_slack_participation_factors
    n_time_steps = size(data.bus_active_power_injections, 2)
    for (ref_bus, ax) in subnetwork_axes(data)
        rows = [bus_lookup[ref_bus]]
        append!(rows, [bus_lookup[bus_number] for bus_number in first(ax)])
        for t in 1:n_time_steps
            sum_factor = 0.0
            for r in rows
                f = spf[r, t]
                if f < 0.0
                    throw(
                        ArgumentError(
                            "slack_participation_factors cannot be negative",
                        ),
                    )
                end
                sum_factor += f
            end
            if iszero(sum_factor)
                throw(
                    ArgumentError(
                        "sum of slack_participation_factors per subnetwork cannot be zero",
                    ),
                )
            end
            imbalance = 0.0
            for r in rows
                imbalance += _scheduled_active_power_balance(data, r, t)
            end
            for r in rows
                f = spf[r, t]
                iszero(f) && continue
                data.bus_active_power_injections[r, t] -= imbalance * f / sum_factor
            end
        end
    end
    return
end

"""
    _adjust_dc_slack_injections!(
        data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
        power_injections::Matrix{Float64},
    )

After a DC power-flow solve, the reference bus of each subnetwork is excluded from the
linear system and its injection is left at the original generator setpoint. This
function closes the active-power balance per subnetwork by subtracting the total
subnetwork imbalance from the reference-bus injection. The imbalance is computed from
`bus_active_power_injections - bus_active_power_withdrawals + get_bus_total_hvdc_power`
over all buses in the subnetwork (including the reference bus). The optional
`power_injections` matrix is updated in lockstep so that downstream optional
post-processing, such as DC loss factors, uses the balanced injection vector.
"""
function _adjust_dc_slack_injections!(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    power_injections::Matrix{Float64},
)
    bus_lookup = get_bus_lookup(data)
    n_time_steps = size(data.bus_active_power_injections, 2)
    for (ref_bus, ax) in subnetwork_axes(data)
        ref_row = bus_lookup[ref_bus]
        subnetwork_buses = first(ax)
        for t in 1:n_time_steps
            imbalance = 0.0
            for bus in subnetwork_buses
                row = bus_lookup[bus]
                imbalance += _scheduled_active_power_balance(data, row, t)
            end
            # Include the reference bus itself so the imbalance is the total subnetwork
            # imbalance; subtracting it from the reference-bus injection closes the balance.
            imbalance += _scheduled_active_power_balance(data, ref_row, t)
            data.bus_active_power_injections[ref_row, t] -= imbalance
            power_injections[ref_row, t] -= imbalance
        end
    end
    return
end

# A call that throws must not keep the status of an earlier solve.
function _mark_not_solved!(data::PowerFlowData)
    fill!(get_converged(data), false)
    fill!(get_exit_status(data), ExitStatus.NOT_SOLVED)
    return
end

"""
    solve_power_flow!(data::PTDFPowerFlowData)
Evaluates the PTDF power flow and writes the result to the fields of the
[`PTDFPowerFlowData`](@ref) structure.

This function modifies the following fields of `data`, setting them to the computed values:
- `data.bus_angles`: the bus angles for each bus in the system.
- `data.branch_active_power_flow_from_to`: the active power flow from the "from" bus to the "to" bus of each branch
- `data.branch_active_power_flow_to_from`: the active power flow from the "to" bus to the "from" bus of each branch

Additionally, it sets `data.converged` to `true`, indicating that the power flow calculation was successful.
"""
function solve_power_flow!(
    data::PTDFPowerFlowData;
    linear_solver::Union{Nothing, AbstractString} = nothing,
)
    _mark_not_solved!(data)
    _check_active_power_inputs(data)
    _distribute_dc_slack!(data)
    backend = resolve_linear_solver_backend(linear_solver)
    _dc_solve!(
        data,
        data.solver_cache[],
        backend,
        data.aux_network_matrix,
        _run_ptdf_solve!,
    )
    return
end

# The user-facing wrappers forward `linear_solver = nothing`, which must fall back to the model's
# setting, not to the platform default.
_vptdf_linear_solver(::vPTDFPowerFlowData, linear_solver::AbstractString) = linear_solver
_vptdf_linear_solver(data::vPTDFPowerFlowData, ::Nothing) =
    get_linear_solver(get_pf(data))

"""
    solve_power_flow!(data::vPTDFPowerFlowData)

Evaluates the virtual PTDF power flow and writes the results to the fields
of the [`vPTDFPowerFlowData`](@ref) structure.


This function modifies the following fields of `data`, setting them to the computed values:
- `data.bus_angles`: the bus angles for each bus in the system.
- `data.branch_active_power_flow_from_to`: the active power flow from the "from" bus to the "to" bus of each branch
- `data.branch_active_power_flow_to_from`: the active power flow from the "to" bus to the "from" bus of each branch

Additionally, it sets `data.converged` to `true`, indicating that the power flow calculation was successful.
"""
function solve_power_flow!(
    data::vPTDFPowerFlowData;
    linear_solver::Union{Nothing, AbstractString} = nothing,
)
    _mark_not_solved!(data)
    _check_active_power_inputs(data)
    _distribute_dc_slack!(data)
    backend = resolve_linear_solver_backend(_vptdf_linear_solver(data, linear_solver))
    _dc_solve!(
        data,
        data.solver_cache[],
        backend,
        data.aux_network_matrix,
        _run_vptdf_solve!,
    )
    return
end

# TODO: solve just for some lines with vPTDF

"""
    solve_power_flow!(data::ABAPowerFlowData)

Evaluates the DC power flow and writes the results (branch flows) to the fields
of the [`ABAPowerFlowData`](@ref) structure.


This function modifies the following fields of `data`, setting them to the computed values:
- `data.bus_angles`: the bus angles for each bus in the system.
- `data.branch_active_power_flow_from_to`: the active power flow from the "from" bus to the "to" bus of each branch
- `data.branch_active_power_flow_to_from`: the active power flow from the "to" bus to the "from" bus of each branch

Additionally, it sets `data.converged` to `true`, indicating that the power flow calculation was successful.

# Loss estimation

Losses are estimated differently depending on whether lossy flows are enabled
(`DCPowerFlow(; lossy_flows = true)`):

- **Lossless (default):** Flows are estimated from `BA' * θ` and losses are approximated as
  `Rₖ * Pₖ²` (the classical DC loss approximation).
- **Lossy:** Flows are computed from the arc admittance matrices to match PSS/e's DCPF
  formulation: `Sft = V_f * conj(Y_ft * V)`, `Stf = V_t * conj(Y_tf * V)`. Losses are
  then `Pft + Ptf` (the exact real-power balance across each arc).
"""
function solve_power_flow!(
    data::ABAPowerFlowData;
    linear_solver::Union{Nothing, AbstractString} = nothing,
)
    _mark_not_solved!(data)
    _check_active_power_inputs(data)
    _distribute_dc_slack!(data)
    backend = resolve_linear_solver_backend(linear_solver)
    _dc_solve!(
        data,
        data.solver_cache[],
        backend,
        data.power_network_matrix,
        _run_aba_solve!,
    )
    return
end

# SINGLE PERIOD ##############################################################

"""
    solve_power_flow(
        pf::T,
        sys::PSY.System,
        flow_reporting::FlowReporting.Value = FlowReporting.ARC_FLOWS,
    ) where T <: AbstractDCPowerFlow


Evaluates the provided DC power flow method `pf` on the [PowerSystems.System](@extref) `sys`,
returning a dictionary of `DataFrame`s containing the calculated flows and bus angles.
The `flow_reporting` input determines if flows are reported for arcs (`FlowReporting.ARC_FLOWS`,
the default) or for branches (`FlowReporting.BRANCH_FLOWS`).

Configuration options like `time_steps`, `time_step_names`, `network_reductions`, and
`correct_bustypes` should be set on the power flow object (e.g., `DCPowerFlow(; time_steps=2)`).

# Example
```julia
using PowerFlows, PowerSystemCaseBuilder
sys = build_system(PSITestSystems, "c_sys5")
d = solve_power_flow(DCPowerFlow(), sys, FlowReporting.ARC_FLOWS)
display(d["1"]["flow_results"])
display(d["1"]["bus_results"])
```
"""
function solve_power_flow(
    pf::T,
    sys::PSY.System,
    flow_reporting::FlowReporting.Value = FlowReporting.ARC_FLOWS;
    linear_solver::Union{Nothing, AbstractString} = nothing,
) where {T <: AbstractDCPowerFlow}
    data = PowerFlowData(pf, sys)
    solve_power_flow!(data; linear_solver)
    return write_results(data, sys, flow_reporting)
end

# MULTI PERIOD ###############################################################

"""
    solve_power_flow(
        data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
        sys::PSY.System,
        flow_reporting::FlowReporting.Value,
    )

Evaluates the power flows on the system's branches by means of the method associated with
the `PowerFlowData` structure `data`, which can be one of `PTDFPowerFlowData`,
`vPTDFPowerFlowData`, or `ABAPowerFlowData`.
Returns a dictionary of `DataFrame`s, each containing the flows and bus voltages for
the input `PSY.System` at that time step.
The `flow_reporting` argument determines if flows are reported for arcs (`FlowReporting.ARC_FLOWS`)
or for branches (`FlowReporting.BRANCH_FLOWS`).

# Arguments:
- `data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData}`:
        `PowerFlowData` structure containing the system's data per each time_step
        considered, as well as the associated matrix for the power flow.
- `sys::PSY.System`:
        container gathering the system data.
- `flow_reporting::FlowReporting.Value`:
        Format for reporting flows

Note that `data` must have been created from the [`PowerSystems.System`](@extref)
`sys` using one of the [`PowerFlowData`](@ref) constructors.

# Example
```julia
using PowerFlows, PowerSystemCaseBuilder
sys = build_system(PSITestSystems, "c_sys14")
data = PowerFlowData(PTDFDCPowerFlow(; time_steps = 2), sys)
d = solve_power_flow(data, sys, FlowReporting.ARC_FLOWS)
display(d["2"]["flow_results"])
```
"""
function solve_power_flow(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
    sys::PSY.System,
    flow_reporting::FlowReporting.Value;
    linear_solver::Union{Nothing, AbstractString} = nothing,
)
    solve_power_flow!(data; linear_solver)
    return write_results(data, sys, flow_reporting)
end

"""
    _get_arc_resistances(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData}) -> Vector{Float64}

Look up the equivalent resistance of each arc from the network reduction data via
`PNM.arc_dc_resistance`, which is total on lossy shifted parallel groups (unlike
[`_get_arc_branch_params`](@ref)'s single-π extraction, which throws on them).
"""
function _get_arc_resistances(
    data::Union{PTDFPowerFlowData, vPTDFPowerFlowData, ABAPowerFlowData},
)
    nrd = get_network_reduction_data(data)
    return [PNM.arc_dc_resistance(nrd, arc) for arc in get_arc_axis(data)]
end

"""
    dc_loss_factors(
        data::Union{PTDFPowerFlowData, vPTDFPowerFlowData},
    ) -> Matrix{Float64}

Compute the gradient of total system active power losses with respect to
bus injections using the DC power flow approximation, from the actual solved arc flows:

    ∂Loss/∂P = 2 · PTDFᵀ · diag(R) · f

where `f = data.arc_active_power_flow_from_to` is the α-corrected solved flow (equal to
`PTDF·P` only on α-free systems).

# Arguments
- `data::Union{PTDFPowerFlowData, vPTDFPowerFlowData}`: solved power flow data containing
  the PTDF matrix and the solved arc flows.
- `Rs::Vector{Float64}`: per-arc equivalent resistances, in `get_arc_axis(data)` order. The
  solve path passes `scratch.rs`, which [`_make_dc_scratch`](@ref) builds once per network
  matrix; recomputing it here would re-derive every reduced arc's equivalent on every solve.
  The one-argument form computes it via [`_get_arc_resistances`](@ref) for callers outside a
  solve.

# Returns
- `Matrix{Float64}`: loss factor matrix of size `(num_buses, num_timesteps)`, where each
  entry `[i, t]` is the marginal change in total system losses per unit injection at bus `i`
  in time step `t`.
"""
function dc_loss_factors(data::PTDFPowerFlowData, Rs::Vector{Float64})
    ptdf_t = data.power_network_matrix.data
    # Right-associated to avoid forming a dense buses×buses intermediate.
    return 2 .* (ptdf_t * (Rs .* data.arc_active_power_flow_from_to))
end

function dc_loss_factors(data::vPTDFPowerFlowData, Rs::Vector{Float64})
    valid_ix = collect(1:length(get_bus_axis(data)))[get_valid_ix(data)]
    return _vptdf_loss_factors(
        data,
        Rs,
        _dc_aba_factor(data, data.solver_cache[]),
        valid_ix,
    )
end

# The DC solve keeps its factorization of the aux ABA matrix in the solver-cache slot.
# Without a solve, factor once with the default backend.
_dc_aba_factor(::vPTDFPowerFlowData, entry::DCSolverCache) = entry.cache
function _dc_aba_factor(data::vPTDFPowerFlowData, ::Nothing)
    return _dc_initial_cache(
        resolve_linear_solver_backend(get_linear_solver(data.pf)),
        data.aux_network_matrix,
    )
end

# `PTDFᵀ w = B⁻¹ BA w` on the non-reference buses (the REF-relative PTDF has zero reference
# columns), so one ABA solve replaces a PTDF row per arc.
function _vptdf_loss_factors(
    data::vPTDFPowerFlowData,
    Rs::Vector{Float64},
    solver_cache::PNM.LinearSolverCache,
    valid_ix::Vector{Int},
)
    result = data.ba_matrix * (2.0 .* Rs .* data.arc_active_power_flow_from_to)
    rhs = result[valid_ix, :]
    PNM.solve!(solver_cache, rhs)
    fill!(result, 0.0)
    result[valid_ix, :] .= rhs
    return result
end

# Convenience form for callers without a solve scratch in hand (tests, ad-hoc queries). The
# solve path passes `scratch.rs`, which is built once per network matrix — calling this inside a
# solve would re-sweep every arc's equivalent on every solve.
dc_loss_factors(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData}) =
    dc_loss_factors(data, _get_arc_resistances(data))

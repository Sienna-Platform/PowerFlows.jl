_log_initial_residual(residual) =
    @info "Initial residual size: " *
          "$(norm(residual.Rv, 2)) L2, " *
          "$(norm(residual.Rv, Inf)) L∞"

improve_x0(
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
) = improve_x0!(calculate_x0(data, time_step), pf, data, residual, time_step)

# `x0` holds `calculate_x0(data, time_step)` on entry and the chosen start on return.
function improve_x0!(x0::Vector{Float64},
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    _check_start_magnitudes(data, time_step)
    residual(data, x0, time_step)
    prev = findlast(@view(data.converged[1:(time_step - 1)]))
    if !isnothing(prev)
        newx0 = _previous_solution_start(x0, data, prev, time_step)
        _pick_better_x0(x0, newx0, time_step, residual, data, "previous converged solution")
    end
    # Warn on the given start: the start stage may replace it.
    _large_residual(residual) && _warn_large_initial_residual(residual, data, time_step)
    _dc_warm_start!(x0, pf, data, residual, time_step, prev)
    return x0
end

_large_residual(residual) = sum(abs, residual.Rv) > LARGE_RESIDUAL * length(residual.Rv)

# The System stores no operating point, and Newton never starts from a bad point. A cold start
# (no converged earlier step) always takes the smart flat-start magnitudes (PV and REF at their
# setpoints, PQ at the mean setpoint of the island) and then the DC angles. A warm start (after a
# converged step, a contingency off a solved base, a loaded solution) with a large residual tries
# both and keeps each only if it lowers the residual. A start that already meets the tolerance
# stays: an island with one non-REF bus always looks flat. `dc_warm_start = false` only means that the
# factor of the ABA is not stored: the stage then factors it for this solve.
function _dc_warm_start!(
    x0::Vector{Float64},
    pf::AbstractACPowerFlow,
    data::ACPowerFlowData,
    residual,
    time_step::Int64,
    prev::Union{Nothing, Int64},
)
    params = get_solution_parameters(pf)
    large = _large_residual(residual)
    cold = isnothing(prev) && _is_flat_start(residual, data, time_step)
    if !(cold || large) || norm(residual.Rv, Inf) <= params.tol
        @debug "skipping DC warm start"
        return
    end
    newx0 = _enhanced_flat_start(x0, data, residual, time_step)
    if cold
        copyto!(x0, newx0)
        residual(data, x0, time_step)
    else
        _pick_better_x0(x0, newx0, time_step, residual, data, "flat-start magnitudes")
    end
    # Every bus is a REF bus: there is no angle to solve for.
    _has_non_ref_bus(data) || return
    # A flat start puts zero angle across each phase shifter, which the residual sees as a
    # large false flow. The DC angles include the phase shift.
    _dc_power_flow_fallback!(data, time_step) || return
    copyto!(newx0, x0)
    _set_dc_angles!(newx0, data, residual, time_step)
    if cold
        copyto!(x0, newx0)
        residual(data, x0, time_step)
        @info "DC power flow angles: cold start"
        _start_stage!(x0, pf, data, residual, time_step)
        return
    end
    # The DC solve overwrote `data`'s angles: re-establish `_pick_better_x0`'s precondition.
    residual(data, x0, time_step)
    _pick_better_x0(x0, newx0, time_step, residual, data, "DC power flow angles")
    return
end

_has_non_ref_bus(data::ACPowerFlowData) =
    length(PNM.get_ref_bus_position(get_power_network_matrix(data))) <
    size(get_power_network_matrix(data), 1)

# A failed solve leaves NaN in its time step. Newton never starts from it, nor from a zero or infinite |V|.
function _check_start_magnitudes(data::ACPowerFlowData, time_step::Int64)
    vm = view(data.bus_magnitude, :, time_step)
    ix = findfirst(v -> !(isfinite(v) && v > 0.0), vm)
    if !isnothing(ix)
        throw(
            ArgumentError(
                "Time step $(get_time_step_map(data)[time_step]) has no usable start: bus " *
                "$(get_bus_axis(data)[ix]) has voltage magnitude $(vm[ix]). A failed solve " *
                "writes NaN into its time step: call `clear_injection_data!` and set the " *
                "injections again, call `load_outputs!`, or build a new PowerFlowData.",
            ),
        )
    end
    return
end

_start_stage!(x0, ::AbstractACPowerFlow, data, residual, time_step) = nothing

# The middle stage of a flat start.
function _start_stage!(
    x0::Vector{Float64},
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    stage = get_flat_start_stage(pf)
    if stage == FlatStartStage.GA
        _ga_start!(x0, pf, data, residual, time_step)
    elseif stage == FlatStartStage.FDNR
        _fdnr_start!(x0, pf, data, residual, time_step)
    end
    return
end

# GA finds the voltages for the DC angles. It can leave a block of buses, or the REF bus alone, on
# the wrong side of a branch (an angle of 180° minus the right one). Turn these blocks back to the
# DC angles, and let GA settle again.
function _ga_start!(
    x0::Vector{Float64},
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    # Without a PQ bus, GA cannot run: the DC start stays.
    _, _, pq = bus_type_idx(data, time_step)
    isempty(pq) && return
    θ_dc = copy(residual.bus_state.θ)
    _ga_step!(x0, pf, data, residual, time_step)
    x_first = copy(x0)
    n_blocks = _turn_flipped_blocks!(x0, data, residual, θ_dc, time_step)
    if n_blocks > 0
        @info "Generalized-admittance flat start: turned $n_blocks block(s) of buses back"
        residual(data, x0, time_step)
        _ga_step!(x0, pf, data, residual, time_step)
        # The turned blocks and the second stage can end above the first GA result.
        _pick_stage_start!(x0, x_first, data, residual, time_step,
            "first generalized-admittance flat start")
    end
    return
end

# One GA stage from `x0`. `x0` takes the result if it lowers the residual.
function _ga_step!(
    x0::Vector{Float64},
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    params = get_solution_parameters(pf)
    norm(residual.Rv, Inf) > params.handoff_tol || return
    backend = resolve_linear_solver_backend(params.linear_solver)
    newx0 = _run_start_stage(x0, data, residual, time_step) do x
        _ga_flat_start(x, data, residual, time_step, params.handoff_tol, backend)
    end
    _pick_stage_start!(x0, newx0, data, residual, time_step,
        "generalized-admittance flat start")
    return
end

# One fast decoupled stage from the voltages of `data`. `x0` takes the result if it lowers the
# residual. The taps, phase shifters and shunts stay held. A free FACTS device holds the voltage of
# its bus. The stage solves the DC converters, but `x0` takes only |V|, θ and the FACTS outputs.
function _fdnr_start!(
    x0::Vector{Float64},
    pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    params = get_solution_parameters(pf)
    norm(residual.Rv, Inf) > params.handoff_tol || return
    newx0 = _run_start_stage(x0, data, residual, time_step) do x
        _fdnr_flat_start(x, data, residual, params, time_step)
    end
    _pick_stage_start!(x0, newx0, data, residual, time_step, "fast decoupled flat start")
    return
end

# `x` with the voltages of the stage, or `x` when B′ or B″ does not factor.
function _fdnr_flat_start(
    x::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    params::SolutionParameters,
    time_step::Int64,
)
    newx = copy(x)
    ok, vm, θ = _fdnr_voltages(data, params, time_step)
    ok || return newx
    for (ix, bus_type) in enumerate(view(data.bus_type, :, time_step))
        bus_type == PSY.ACBusTypes.REF && continue
        newx[2 * ix] = θ[ix]
        if bus_type == PSY.ACBusTypes.PQ
            newx[2 * ix - 1] = vm[ix]
        end
    end
    return _close_explicit_state(newx, data, residual, time_step)
end

# Run `stage`, a function of the start `x`, and return its result. Devices that end at a limit do not
# hold their bus, as a generator at its reactive limit: the stage runs again with them held there.
function _run_start_stage(
    stage::F,
    x0::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    ts::Int,
)::Vector{Float64} where {F}
    set = data.inner_control
    x = copy(x0)
    free = Int[m for k in _stage_holders(data, ts) for m in _free_unit_rows(set, k, ts)]
    u_fix = Float64[set.u_fix[m, ts] for m in free]
    try
        while true
            _eval_stage_start!(x, data, residual, ts)
            newx = stage(x)
            _eval_stage_start!(newx, data, residual, ts)
            at_limit =
                filter(k -> _is_at_stage_limit(newx, data, k, ts), _stage_holders(data, ts))
            isempty(at_limit) && return newx
            for k in at_limit
                slot = set.tail_offset + set.tail_slot[k]
                x[slot] = newx[slot]
                for m in _free_unit_rows(set, k, ts)
                    set.u_fix[m, ts] = set.u[m, ts]
                    set.hold[m, ts] = ROW_HELD
                end
            end
        end
    finally
        for (m, u) in zip(free, u_fix)
            set.hold[m, ts] = ROW_FREE
            set.u_fix[m, ts] = u
        end
    end
end

# `x0` takes `newx0` when the residual is lower there. Each point has its own device start, which
# `_eval_stage_start!` also writes into `data`.
function _pick_stage_start!(
    x0::Vector{Float64},
    newx0::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
    stage::String,
)
    _eval_stage_start!(newx0, data, residual, time_step)
    new_size = sum(abs, residual.Rv)
    _eval_stage_start!(x0, data, residual, time_step)
    if new_size < sum(abs, residual.Rv)
        @info "success: $stage yields smaller residual"
        copyto!(x0, newx0)
        _eval_stage_start!(x0, data, residual, time_step)
        # A unit that ends at a limit cannot hold its voltage. The first Jacobian reads the rows that
        # the residual wrote, so the residual runs again with the new rows.
        at_limit = filter(
            k ->
                data.inner_control.holds_voltage[k, time_step] &&
                    _is_at_stage_limit(x0, data, k, time_step),
            _stage_holders(data, time_step),
        )
        if !isempty(at_limit)
            data.inner_control.holds_voltage[at_limit, time_step] .= false
            residual(data, x0, time_step)
        end
    end
    return
end

# The free rows of the unit of row `k`: the members of its group, or the row alone.
_free_unit_rows(set::InnerControlSet, k::Int, ts::Int) =
    filter(m -> !_is_held(set, m, ts), _unit_rows(set, k))

# The control units that hold their bus in a start stage, each as the row of its first free FACTS
# device. All free devices of the unit are at the PQ bus that they regulate.
function _stage_holders(data::ACPowerFlowData, ts::Int)::Vector{Int}
    set = data.inner_control
    if isempty(set.rows)
        return Int[]
    end
    is_facts(k) = k > set.offsets.facts
    return Int[
        k for k in (set.offsets.facts + 1):length(set.rows) if
        !_is_held(set, k, ts) && !set.pinned[k, ts] &&
        data.bus_type[set.rows[k].terminal_ix, ts] == PSY.ACBusTypes.PQ &&
        all(m -> _regulates_own_bus(set, m), _free_unit_rows(set, k, ts)) &&
        k == first(filter(is_facts, _free_unit_rows(set, k, ts)))
    ]
end

# Each unit takes the reactive power mismatch of its bus, inside its limits.
function _close_stage_holders!(
    x::Vector{Float64}, residual::ACPowerFlowResidual, data::ACPowerFlowData, ts::Int,
)
    set = data.inner_control
    for k in _stage_holders(data, ts)
        ix = set.rows[k].terminal_ix
        vm = data.bus_magnitude[ix, ts]
        slot = set.tail_offset + set.tail_slot[k]
        lo, hi = _stage_limits(data, k, ts)
        g = set.row_group[k]
        if iszero(g)
            d = data.controlled_devices.facts[k - set.offsets.facts]
            value = x[slot] + residual.Rv[2 * ix] / _injection_scale(d, vm)
        else
            value = _group_coordinator(data, g, residual.Rv[2 * ix], vm, ts)
        end
        x[slot] = clamp(value, lo, hi)
    end
    return
end

# The coordinator `ξ` of group `g` that adds the reactive power `dq` to its present output.
function _group_coordinator(
    data::ACPowerFlowData,
    g::Int,
    dq::Float64,
    vm::Float64,
    ts::Int,
)
    set = data.inner_control
    group = set.groups[g]
    up, down = 0.0, 0.0
    for m in group.members
        _is_held(set, m, ts) && continue
        scale = _with_row_device(
            d -> _injection_scale(d, vm), data.controlled_devices, set.offsets, m)
        dq += scale * (set.u[m, ts] - _member_u0(set, m, ts))
        up += scale * _member_range(set, m, ts, true)
        down += scale * _member_range(set, m, ts, false)
    end
    if dq > 0.0
        return 0.5 + 0.5 * dq / max(up, eps())
    end
    return 0.5 + 0.5 * dq / max(down, eps())
end

# Limits of the control variable of the unit of row `k`: the actuator, or the coordinator of a group.
function _stage_limits(data::ACPowerFlowData, k::Int, ts::Int)::Tuple{Float64, Float64}
    set = data.inner_control
    g = set.row_group[k]
    if !iszero(g)
        return _group_rails(set.groups[g], set, ts)
    end
    d = data.controlled_devices.facts[k - set.offsets.facts]
    vm = data.bus_magnitude[set.rows[k].terminal_ix, ts]
    lo, hi, _, _ = _effective_rails(d, set.rows[k], vm)
    return lo, hi
end

function _is_at_stage_limit(
    x::Vector{Float64},
    data::ACPowerFlowData,
    k::Int,
    ts::Int,
)::Bool
    lo, hi = _stage_limits(data, k, ts)
    set = data.inner_control
    return !(lo < x[set.tail_offset + set.tail_slot[k]] < hi)
end

# Newton starts with the rows held: hold the units of the stage at their values in `x`.
function _hold_units_at_start!(x::Vector{Float64}, data::ACPowerFlowData, ts::Int)
    set = data.inner_control
    for k in _stage_holders(data, ts)
        value = x[set.tail_offset + set.tail_slot[k]]
        g = set.row_group[k]
        if iszero(g)
            set.u_fix[k, ts] = value
            set.u[k, ts] = value
        else
            set.ξ_fix[g, ts] = value
            set.ξ[g, ts] = value
            for m in _free_unit_rows(set, k, ts)
                set.u[m, ts] =
                    first(_group_member_actuator(set.groups[g], m, value, set, ts))
            end
        end
    end
    return
end

# `(ok, |V|, θ)` of the stage. `data` keeps its state and its solver cache. The stage has no area
# interchange (as GA). `ok` is `false` when B′ or B″ does not factor.
function _fdnr_voltages(
    data::ACPowerFlowData,
    params::SolutionParameters,
    time_step::Int64,
)
    start = _snapshot_state(data, time_step)
    # A view with its own cache slot and no controlled area: the other time steps can share both.
    data = _override(data;
        solver_cache = Base.RefValue{Union{Nothing, SolverCache}}(nothing),
        area_interchange = _override(data.area_interchange;
            areas = ControlledArea[], ties = AreaTie[], dc_ties = DCTie[],
            off_area_loads = OffAreaLoad[]))
    for k in _stage_holders(data, time_step)
        row = data.inner_control.rows[k]
        data.bus_type[row.regulated_ix, time_step] = PSY.ACBusTypes.PV
        data.bus_magnitude[row.regulated_ix, time_step] =
            first(_row_band(data.inner_control, k, time_step))
    end
    try
        residual, x = _eval_polar_residual(data, time_step)
        sv = StateVectorCache(x, residual.Rv)
        cache = _get_or_build_fd_cache!(data, time_step, FDSchemeXB(),
            _fd_backend_id(params.linear_solver), params.linear_solver)
        pqdata = _get_pq_data!(cache, data, time_step, params.linear_solver)
        converged, iters = _fd_decoupled_stage!(
            sv, cache, pqdata, residual, data, time_step;
            solver_name = "Fast decoupled flat start", stage_tol = params.handoff_tol,
            params.maxIterations,
            stop_on_stall = true,
            # A file can set NONDIV off. The stage then stops at BLOWUP on large systems.
            fd_non_divergent = true,
            params.fd_blowup, params.fd_dvlim, params.fd_vm_abort, params.fd_ndvfct,
            params.fd_max_step_halvings, params.validate_voltage_magnitudes,
            params.vm_validation_range,
        )
        @info "Fast decoupled flat start: converged = $converged after $iters iterations."
        return true, data.bus_magnitude[:, time_step], data.bus_angles[:, time_step]
    catch e
        _is_failed_factor(e, get_power_network_matrix(data).data) || rethrow()
        @warn "Fast decoupled flat start: B′ or B″ is singular. The start stays."
        return false, Float64[], Float64[]
    finally
        _restore_state!(data, time_step, start)
    end
end

# Close the REF and PV rows of `x`, and the Q row of each bus with a free FACTS device.
function _close_explicit_state(
    x::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    residual(data, x, time_step)
    sv = StateVectorCache(x, residual.Rv)
    _sync_explicit_state!(sv, residual, data, time_step)
    _close_stage_holders!(sv.x, residual, data, time_step)
    return sv.x
end

# Evaluate the residual at `x` with the FACTS devices held at their values in `x`, after the start
# taps of the LCC converters for these voltages go into `x`.
function _eval_stage_start!(
    x::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    time_step::Int64,
)
    _hold_units_at_start!(x, data, time_step)
    residual(data, x, time_step)
    if !isempty(data.lcc.bus_indices)
        _start_lcc_taps!(data, time_step)
        _write_lcc_state_to_x!(x, data, time_step)
        residual(data, x, time_step)
    end
    return
end

# Buses belong to different blocks when, across a branch, both the angle and its drift from `θ_dc`
# differ by more than 90°. A large drift alone can mean that the DC angles are wrong. Turn each
# block to the drift of its larger neighbor, the strongest branch first, then shift each island so
# that its REF bus keeps its angle. Return the number of blocks.
function _turn_flipped_blocks!(
    x::Vector{Float64},
    data::ACPowerFlowData,
    residual::ACPowerFlowResidual,
    θ_dc::Vector{Float64},
    time_step::Int64,
)
    ybus = get_power_network_matrix(data).data
    rows = SparseArrays.rowvals(ybus)
    values_y = SparseArrays.nonzeros(ybus)
    θ = residual.bus_state.θ
    drift = θ .- θ_dc
    n = length(drift)
    parent = collect(1:n)
    cuts = Tuple{Float64, Int, Int}[]
    for j in 1:n, k in SparseArrays.nzrange(ybus, j)
        i = rows[k]
        (i < j && !iszero(values_y[k])) || continue
        if cos(drift[i] - drift[j]) >= 0.0 || cos(θ[i] - θ[j]) >= 0.0
            PNM.union_sets!(parent, j, i)
        else
            push!(cuts, (Float64(abs(values_y[k])), i, j))
        end
    end
    filter!(
        c -> PNM.get_representative(parent, c[2]) != PNM.get_representative(parent, c[3]),
        cuts,
    )
    isempty(cuts) && return 0
    members = Dict{Int, Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], members, PNM.get_representative(parent, i)), i)
    end
    n_blocks = 0
    for (_, i, j) in sort!(cuts; by = first, rev = true)
        a, b = PNM.get_representative(parent, i), PNM.get_representative(parent, j)
        a == b && continue
        turn = rem2pi(drift[i] - drift[j], RoundNearest)
        if length(members[a]) < length(members[b])
            a, b, turn = b, a, -turn
        end
        drift[members[b]] .+= turn
        append!(members[a], members[b])
        parent[b] = a
        n_blocks += 1
    end
    for (ref_ix, buses) in residual.subnetworks
        drift[buses] .-= drift[ref_ix]
    end
    for (ix, bt) in enumerate(view(data.bus_type, :, time_step))
        bt == PSY.ACBusTypes.REF && continue
        x[2 * ix] = θ_dc[ix] + drift[ix]
    end
    return n_blocks
end

# Polar state: θ sits in the second slot of each PV and PQ bus.
function _set_dc_angles!(
    x::Vector{Float64},
    data::ACPowerFlowData,
    ::ACPowerFlowResidual,
    time_step::Int64,
)
    bus_types = view(data.bus_type, :, time_step)
    for (ix, bt) in enumerate(bus_types)
        bt == PSY.ACBusTypes.REF && continue
        x[2 * ix] = data.bus_angles[ix, time_step]
    end
    return
end

# Rectangular/mixed state: rotate each PV and PQ `(e, f)` onto the DC angle, keeping |V|.
function _set_dc_angles!(
    x::Vector{Float64},
    data::ACPowerFlowData,
    residual::Union{ACRectangularCIResidual, ACMixedCPBResidual},
    time_step::Int64,
)
    bus_types = view(data.bus_type, :, time_step)
    for (ix, bt) in enumerate(bus_types)
        bt == PSY.ACBusTypes.REF && continue
        off = Int(residual.bus_state_offset[ix])
        Vm = hypot(x[off], x[off + 1])
        θ = data.bus_angles[ix, time_step]
        x[off] = Vm * cos(θ)
        x[off + 1] = Vm * sin(θ)
    end
    return
end

# Every island's non-REF buses at one angle: the start of a case with no solved point, whose REF
# may keep a case-file angle. Reads the angles of the last iterate `residual` evaluated.
function _is_flat_start(
    residual::ACPowerFlowResidual,
    data::ACPowerFlowData,
    time_step::Int64,
)
    θ = residual.bus_state.θ
    bus_types = view(data.bus_type, :, time_step)
    for buses in values(residual.subnetworks)
        seen = false
        θ_flat = 0.0
        for ix in buses
            bus_types[ix] == PSY.ACBusTypes.REF && continue
            if !seen
                seen = true
                θ_flat = θ[ix]
            elseif θ[ix] != θ_flat
                return false
            end
        end
    end
    return true
end

# Rectangular/mixed: the angle of a bus is `atan(f, e)` of its voltage state.
function _is_flat_start(
    residual::Union{ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    time_step::Int64,
)
    bus_types = view(data.bus_type, :, time_step)
    for buses in values(residual.subnetworks)
        seen = false
        θ_flat = 0.0
        for ix in buses
            bus_types[ix] == PSY.ACBusTypes.REF && continue
            θ = atan(residual.f_state[ix], residual.e_state[ix])
            if !seen
                seen = true
                θ_flat = θ
            elseif abs(θ - θ_flat) > FLAT_ANGLE_TOL
                return false
            end
        end
    end
    return true
end

# `improve_x0!` compares candidate starts only after a converged earlier step; on a cold start
# `_fused_x0!` decides whether a start stage runs.
function _x0_has_no_candidates(
    ::ACPolarPowerFlow,
    data::ACPowerFlowData,
    time_step::Int64,
)
    return !any(@view(data.converged[1:(time_step - 1)]))
end

function _warn_large_initial_residual(residual, data::ACPowerFlowData, time_step::Int64)
    # Tail rows (LCC/VSC/area) are not bus quantities: let the resolver label the index.
    lg_res, ix = findmax(abs, residual.Rv)
    lg_res_rounded = round(lg_res; sigdigits = 3)
    @warn "Initial guess provided results in a large initial residual of $lg_res_rounded. " *
          "Largest residual at $(_describe_residual_entry(residual, data, time_step, ix))"
    return
end

"""Rectangular analog of the polar [`improve_x0`](@ref): base flat start →
previous-converged-timestep warm start → DC warm start (gated on `get_dc_warm_start(pf)`) →
large-residual warning."""
function improve_x0(pf::ACRectangularPowerFlow,
    data::ACPowerFlowData,
    residual::ACRectangularCIResidual,
    time_step::Int64,
)
    _check_start_magnitudes(data, time_step)
    x0 = Vector{Float64}(undef, length(residual.Rv))
    rect_initial_state!(
        x0, data, residual.bus_state_offset, time_step,
    )
    residual(data, x0, time_step)
    prev = findlast(@view(data.converged[1:(time_step - 1)]))
    if !isnothing(prev)
        newx0 = copy(x0)
        _rect_fill_state!(newx0, data, residual.bus_state_offset, time_step, prev)
        _pick_better_x0(x0, newx0, time_step, residual, data, "previous converged solution")
    end
    _dc_warm_start!(x0, pf, data, residual, time_step, prev)
    if sum(abs, residual.Rv) > LARGE_RESIDUAL * length(residual.Rv)
        lg_res, ix = findmax(abs.(residual.Rv))
        lg_res_rounded = round(lg_res; sigdigits = 3)
        @warn "Initial guess provided results in a large initial residual of " *
              "$lg_res_rounded (rectangular residual index $ix)."
    end
    return x0
end

"""MCPB analog of the rectangular [`improve_x0`](@ref): base flat start (via
[`mixed_initial_state!`](@ref)) → previous-converged-timestep warm start (via
[`_mixed_fill_state!`](@ref)) → DC warm start (gated on `get_dc_warm_start(pf)`) →
large-residual warning."""
function improve_x0(pf::ACMixedPowerFlow,
    data::ACPowerFlowData,
    residual::ACMixedCPBResidual,
    time_step::Int64,
)
    _check_start_magnitudes(data, time_step)
    x0 = Vector{Float64}(undef, length(residual.Rv))
    mixed_initial_state!(
        x0, data, residual.bus_state_offset, time_step,
    )
    residual(data, x0, time_step)
    prev = findlast(@view(data.converged[1:(time_step - 1)]))
    if !isnothing(prev)
        newx0 = copy(x0)
        _mixed_fill_state!(newx0, data, residual.bus_state_offset, time_step, prev)
        _pick_better_x0(x0, newx0, time_step, residual, data, "previous converged solution")
    end
    _dc_warm_start!(x0, pf, data, residual, time_step, prev)
    if sum(abs, residual.Rv) > LARGE_RESIDUAL * length(residual.Rv)
        lg_res, ix = findmax(abs.(residual.Rv))
        lg_res_rounded = round(lg_res; sigdigits = 3)
        @warn "Initial guess provided results in a large initial residual of " *
              "$lg_res_rounded (mixed current/power-balance residual index $ix)."
    end
    return x0
end

"""Replace `x0` by `newx0` when `newx0` has the smaller 1-norm residual; returns whether it did.
Requires `data` and `residual.Rv` to hold the evaluation at `x0` on entry, and leaves them
holding the evaluation at the returned `x0`, so neither point is evaluated twice."""
function _pick_better_x0(x0::Vector{Float64},
    newx0::Vector{Float64},
    time_step::Int64,
    residual::Union{ACPowerFlowResidual, ACRectangularCIResidual, ACMixedCPBResidual},
    data::ACPowerFlowData,
    improvement_method::String,
)
    residualSize = sum(abs, residual.Rv)
    residual(data, newx0, time_step)
    if sum(abs, residual.Rv) < residualSize
        @info "success: $improvement_method yields smaller residual"
        copyto!(x0, newx0)
        return true
    end
    @debug "no improvement from $improvement_method"
    residual(data, x0, time_step)
    return false
end

"""Calculate x0 from data."""
function calculate_x0(data::ACPowerFlowData,
    time_step::Int64)
    n_buses = size(data.bus_type, 1)
    dcn = get_dc_network(data)
    x0 = Vector{Float64}(undef,
        2 * n_buses + state_tail_length(data, dcn))
    # update_state! fills the area tail from `data.area_interchange.delta_p` (0.0 for a
    # freshly enrolled area -> genuine flat start; the last-solved ΔP_a for a warm re-solve).
    update_state!(x0, data, time_step)
    return x0
end

"""Use state variables from a previous converged time step (`prev`) as a
candidate starting point."""
function _previous_solution_start(
    x0::Vector{Float64},
    data::ACPowerFlowData,
    prev::Int64,
    time_step::Int64,
)
    newx0 = copy(x0)
    update_state!(newx0, data, prev, time_step)
    # The control tail always comes from the solving time step.
    control_tail =
        control_tail_offset(data, get_dc_network(data)) .+ (1:control_tail_length(data))
    copyto!(view(newx0, control_tail), view(x0, control_tail))
    return newx0
end

function _enhanced_flat_start(
    x0::Vector{Float64},
    data::ACPowerFlowData,
    ::ACPowerFlowResidual,
    time_step::Int64,
)
    newx0 = copy(x0)
    bus_lookup = get_bus_lookup(data)
    bus_types = view(data.bus_type, :, time_step)
    for subnetwork_bus_axes in values(data.power_network_matrix.subnetwork_axes)
        members = [bus_lookup[ix] for ix in subnetwork_bus_axes[1]]
        ref = [i for i in members if bus_types[i] == PSY.ACBusTypes.REF]
        pv = [i for i in members if bus_types[i] == PSY.ACBusTypes.PV]
        pq = [i for i in members if bus_types[i] == PSY.ACBusTypes.PQ]
        if !isempty(ref)
            ref_bus_angle = sum(data.bus_angles[ref, time_step]) / length(ref)
            if !iszero(ref_bus_angle)
                newx0[2 .* vcat(pv, pq)] .= ref_bus_angle
            end
        end
        sources = vcat(pv, ref)
        (isempty(pq) || isempty(sources)) && continue
        newx0[2 .* pq .- 1] .= sum(data.bus_magnitude[sources, time_step]) / length(sources)
    end
    return newx0
end

"""Rectangular/MCPB analog of [`_enhanced_flat_start`](@ref): per subnetwork,
set PV/PQ bus angles to the mean REF-bus angle and PQ magnitudes to the mean PV and REF
setpoint magnitude, written back as `(e, f) = (Vm·cosθ, Vm·sinθ)`. PV buses
keep their setpoint magnitude (only the angle changes); REF `(P, Q)` blocks are
left as in `x0`. Uses `residual.subnetworks` (ref-bus index → member bus indices)
for the partition. Identical for the rectangular and MCPB layouts (both use 2-slot
`(e, f)` PV/PQ blocks)."""
function _enhanced_flat_start(
    x0::Vector{Float64},
    data::ACPowerFlowData,
    residual::Union{ACRectangularCIResidual, ACMixedCPBResidual},
    time_step::Int64,
)
    newx0 = copy(x0)
    bus_types = view(data.bus_type, :, time_step)
    for (_, members) in residual.subnetworks
        ref = [i for i in members if bus_types[i] == PSY.ACBusTypes.REF]
        pv = [i for i in members if bus_types[i] == PSY.ACBusTypes.PV]
        pq = [i for i in members if bus_types[i] == PSY.ACBusTypes.PQ]
        (isempty(pv) && isempty(pq)) && continue
        ref_angle =
            if isempty(ref)
                0.0
            else
                sum(data.bus_angles[r, time_step] for r in ref) / length(ref)
            end
        sources = vcat(pv, ref)
        pq_vm = 0.0
        if !isempty(sources)
            pq_vm = sum(data.bus_magnitude[s, time_step] for s in sources) / length(sources)
        end
        for i in pv
            off = Int(residual.bus_state_offset[i])
            θ = ref_angle != 0.0 ? ref_angle : data.bus_angles[i, time_step]
            Vm = data.bus_magnitude[i, time_step]
            newx0[off] = Vm * cos(θ)
            newx0[off + 1] = Vm * sin(θ)
        end
        for i in pq
            off = Int(residual.bus_state_offset[i])
            θ = ref_angle != 0.0 ? ref_angle : data.bus_angles[i, time_step]
            Vm = data.bus_magnitude[i, time_step]
            if !isempty(sources)
                Vm = pq_vm
            end
            newx0[off] = Vm * cos(θ)
            newx0[off + 1] = Vm * sin(θ)
        end
    end
    return newx0
end

const _DC_FALLBACK_LOCK = ReentrantLock()

# The factored ABA of the DC start: the one built with `PowerFlowData` (`dc_warm_start`), else one
# factored for this solve.
_dc_start_factor(data::ACPowerFlowData) = _dc_start_factor(data.dc_start_factor, data)
_dc_start_factor(factor::PNM.LinearSolverCache, ::ACPowerFlowData) = factor
_dc_start_factor(::Nothing, data::ACPowerFlowData) =
    _dc_initial_cache(
        PNM.linear_solver_backend("KLU"),
        PNM.ABA_Matrix(get_power_network_matrix(data)),
    )

"""When solving AC power flows, if the initial guess has large residual, we run a DC power
flow as a fallback. This runs a DC power flow on `data::ACPowerFlowData` for the given
`time_step`, and writes the solution to `data.bus_angles`. Returns `false`, and writes nothing,
when the ABA matrix is singular."""
function _dc_power_flow_fallback!(data::ACPowerFlowData, time_step::Int)
    # dev note: for DC, we can efficiently solve for all time_steps at once, and we want branch
    # flows. For AC fallback, we're only interested in the current time_step, and no branch flows
    solver_cache = try
        _dc_start_factor(data)
    catch e
        e isa Union{LinearAlgebra.SingularException, UngroundedDCNetworkError} ||
            rethrow()
        @warn "DC start skipped in time step $time_step: the ABA matrix is singular."
        return false
    end
    valid_ix = get_valid_ix(data)
    rows = axes(data.bus_active_power_injections, 1)[valid_ix]
    p_bus =
        [_net_active_power_injection(data, ix, time_step) for ix in axes(data.bus_type, 1)]
    _add_converter_power!(p_bus, data, time_step)
    _spread_surplus!(p_bus, data, time_step)
    p_inj = keepat!(p_bus, rows)
    # Threaded time-step workers share the factored ABA, and a KLU solve writes its numeric
    # workspace. One global lock is enough: the fallback runs only on a cold start or a large
    # residual.
    @lock _DC_FALLBACK_LOCK PNM.solve!(solver_cache, p_inj)
    ref_ix = findall(==(PSY.ACBusTypes.REF), view(data.bus_type, :, time_step))
    θ_ref = data.bus_angles[ref_ix, time_step]
    data.bus_angles[valid_ix, time_step] .= p_inj
    # The reduced solve is referenced to 0 at each ref bus, but the AC solve holds each
    # ref bus fixed at its stored angle: shift the warm start onto the AC reference so
    # arcs incident to a ref bus with nonzero stored angle don't start with a spurious
    # angle difference. Only this column — others may hold solved AC states.
    _shift_angles_to_stored_reference!(data, time_step)
    _hold_swing_angles!(data, solver_cache, rows, ref_ix, θ_ref, time_step)
    return true
end

# A schedule covers the losses, which the DC model does not have, so the REF bus of a large island
# absorbs that surplus. One bus then takes several GW, and the angles turn by more than a full
# circle. Add the surplus to the loads of the island instead, up to `DC_START_LOSS_SHARE` of the
# load. A REF bus that supplies power stays.
function _spread_surplus!(p_bus::Vector{Float64}, data::ACPowerFlowData, time_step::Int)
    bus_lookup = get_bus_lookup(data)
    for island_axes in values(get_power_network_matrix(data).subnetwork_axes)
        surplus, load = 0.0, 0.0
        for bus in first(island_axes)
            ix = bus_lookup[bus]
            surplus += p_bus[ix]
            # The output of a REF bus is a result of the last solve, not a schedule.
            if data.bus_type[ix, time_step] == PSY.ACBusTypes.REF
                surplus -= data.bus_active_power_injections[ix, time_step]
            end
            load += _dc_start_load(data, ix, time_step)
        end
        if surplus > 0.0 && load > 0.0
            surplus = min(surplus, DC_START_LOSS_SHARE * load)
            for bus in first(island_axes)
                ix = bus_lookup[bus]
                p_bus[ix] -= surplus * _dc_start_load(data, ix, time_step) / load
            end
        end
    end
    return
end

# The AC equations hold the LCC and VSC lines, so their power is not in the bus injections.
function _add_converter_power!(
    p_bus::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int,
)
    lcc = data.lcc
    for (i, (from_ix, to_ix)) in enumerate(lcc.bus_indices)
        p_from, p_to = _lcc_terminal_powers(lcc, i, time_step)
        p_bus[from_ix] -= p_from
        p_bus[to_ix] -= p_to
    end
    dcn = get_dc_network(data)
    for (c, ix) in enumerate(dcn.converter_ac_bus_ix)
        p_bus[ix] += dcn.p_c[c, time_step]
    end
    return
end

_dc_start_load(data::ACPowerFlowData, ix::Int, time_step::Int) =
    max(get_bus_active_power_total_withdrawals(data, ix, time_step), 0.0)

# The ABA keeps one REF bus per island and solves for the angles of the others. That REF bus then
# supplies the full imbalance of the island, for example the losses that the schedule covers. A
# weak connection can turn the network by more than a full circle. The AC solve holds every REF
# angle, so find the power of each other REF bus that puts it at its stored angle.
function _hold_swing_angles!(
    data::ACPowerFlowData,
    solver_cache::PNM.LinearSolverCache,
    rows::AbstractVector{Int},
    ref_ix::Vector{Int},
    θ_ref::Vector{Float64},
    time_step::Int,
)
    held = findall(in(ref_ix), rows)
    if !isempty(held)
        response = zeros(length(rows), length(held))
        for (j, k) in enumerate(held)
            response[k, j] = 1.0
        end
        @lock _DC_FALLBACK_LOCK PNM.solve!(solver_cache, response)
        θ = view(data.bus_angles, rows, time_step)
        gap = [θ_ref[findfirst(==(rows[k]), ref_ix)] - θ[k] for k in held]
        θ .+= response * (response[held, :] \ gap)
    end
    data.bus_angles[ref_ix, time_step] .= θ_ref
    return
end

"""
    _initialize_residual_x0(pf::ACPolarPowerFlow, data, time_step; kwargs...)
        -> (residual, x0_computed)

Build the polar residual and the (warm-started, validated) initial state vector WITHOUT
constructing the formulation Jacobian. Shared by `initialize_power_flow_variables` (which
adds the Jacobian) and by the fast-decoupled `:decoupled` driver, whose B′/B″ half-steps never use
the formulation Jacobian — that driver only materializes `J` when a handoff solver or loss/voltage-
stability factors are requested, so building it eagerly here would waste a full sparse-Jacobian
allocation + evaluation per solve (and per time step in multi-period runs).
"""
function _initialize_residual_x0(pf::ACPolarPowerFlow,
    data::ACPowerFlowData,
    time_step::Int64;
    x0::Union{Vector{Float64}, Nothing} = nothing,
    validate_voltage_magnitudes::Bool = DEFAULT_VALIDATE_VOLTAGES,
    vm_validation_range::MinMax = DEFAULT_VALIDATION_RANGE,
    _ignored...,
)
    residual = ACPowerFlowResidual(data, time_step)
    if isnothing(x0)
        x0_computed = improve_x0(pf, data, residual, time_step)
    else
        x0_computed = copy(x0)
        @warn "Using caller-provided x0; skipping improve_x0."
        residual(data, x0_computed, time_step)
    end
    _log_initial_residual(residual)

    validate_voltage_magnitudes && PowerFlows.validate_voltage_magnitudes(
        x0_computed,
        residual.validate_indices,
        vm_validation_range,
        0,
    )
    return residual, x0_computed
end

function initialize_power_flow_variables(pf::ACPolarPowerFlow{T},
    data::ACPowerFlowData,
    time_step::Int64;
    x0::Union{Vector{Float64}, Nothing} = nothing,
    validate_voltage_magnitudes::Bool = DEFAULT_VALIDATE_VOLTAGES,
    vm_validation_range::MinMax = DEFAULT_VALIDATION_RANGE,
    _ignored...,
) where {T <: ACPowerFlowSolverType}
    residual, x0_computed = _initialize_residual_x0(
        pf, data, time_step; x0, validate_voltage_magnitudes, vm_validation_range,
    )

    J = ACPowerFlowJacobian(data, residual, time_step)
    J(data, time_step)

    return residual, J, x0_computed
end

function initialize_power_flow_variables(pf::ACRectangularPowerFlow{T},
    data::ACPowerFlowData,
    time_step::Int64;
    x0::Union{Vector{Float64}, Nothing} = nothing,
    validate_voltage_magnitudes::Bool = DEFAULT_VALIDATE_VOLTAGES,
    vm_validation_range::MinMax = DEFAULT_VALIDATION_RANGE,
    _ignored...,
) where {T <: ACPowerFlowSolverType}
    residual = ACRectangularCIResidual(data, time_step)
    if isnothing(x0)
        x0_computed = improve_x0(pf, data, residual, time_step)
    else
        x0_computed = copy(x0)
        @warn "Using caller-provided x0; skipping improve_x0."
        residual(data, x0_computed, time_step)
    end
    _log_initial_residual(residual)
    J = ACRectangularCIJacobian(data, residual, time_step)
    return residual, J, x0_computed
end

function initialize_power_flow_variables(pf::ACMixedPowerFlow{T},
    data::ACPowerFlowData,
    time_step::Int64;
    x0::Union{Vector{Float64}, Nothing} = nothing,
    validate_voltage_magnitudes::Bool = DEFAULT_VALIDATE_VOLTAGES,
    vm_validation_range::MinMax = DEFAULT_VALIDATION_RANGE,
    _ignored...,
) where {T <: ACPowerFlowSolverType}
    residual = ACMixedCPBResidual(data, time_step)
    if isnothing(x0)
        x0_computed = improve_x0(pf, data, residual, time_step)
    else
        x0_computed = copy(x0)
        @warn "Using caller-provided x0; skipping improve_x0."
        residual(data, x0_computed, time_step)
    end
    _log_initial_residual(residual)
    J = ACMixedCPBJacobian(data, residual, time_step)
    return residual, J, x0_computed
end

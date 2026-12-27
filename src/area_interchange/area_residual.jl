# Polar residual for embedded PSS/E-style area net-interchange control:
# the tie-flow kernel and the tail writer for the `r_a = NI_a - PDES_a` residual rows. The
# ΔP_a <-> slack-bus P-balance coupling lives in `ac_power_flow_residual.jl` (same seam as
# the distributed-slack `P_slack` term); this file only covers the tie-flow/NI side.

"""
    _tie_admittances(tie, ybus_nzval) -> (g11, b11, g12, b12, g21, b21, g22, b22)

Read `tie`'s corridor admittances from the aggregate Y-bus 2×2 block through
`tie.nz_offsets`. A controlled branch is at its initial actuator value here
([`_add_tie_branch_changes!`](@ref) adds its change). The DIAGONAL reads (`o[1]`/`o[4]`)
subtract the cached `tie.diag_pollution` correction to recover the corridor's own self-term — see `AreaTie`'s
docstring for the derivation. One shared read so the residual kernel and the Jacobian
partials always differentiate identical values.
"""
function _tie_admittances(
    tie::AreaTie,
    ybus_nzval::Vector{YBUS_ELTYPE},
)
    o = tie.nz_offsets
    y11 = ybus_nzval[o[1]] - tie.diag_pollution[1]
    y12 = ybus_nzval[o[2]]
    y21 = ybus_nzval[o[3]]
    y22 = ybus_nzval[o[4]] - tie.diag_pollution[2]
    return (
        real(y11), imag(y11), real(y12), imag(y12),
        real(y21), imag(y21), real(y22), imag(y22),
    )
end

"""
    _tie_metered_active_power(tie, Vm_f, θ_f, Vm_t, θ_t, ybus_nzval) -> Float64

Active power flowing out of `tie`'s METERED end. Admittances are read via `_tie_admittances`
(diagonal-pollution-corrected — see that function's docstring).

Metered at `from`: `P_m = Vf² g11 + Vf·Vt·(g12·cos(θf−θt) + b12·sin(θf−θt))`.
Metered at `to` swaps roles: `P_m = Vt² g22 + Vt·Vf·(g21·cos(θt−θf) + b21·sin(θt−θf))`.
"""
function _tie_metered_active_power(
    tie::AreaTie,
    Vm_f::Float64,
    θ_f::Float64,
    Vm_t::Float64,
    θ_t::Float64,
    ybus_nzval::Vector{YBUS_ELTYPE},
)
    (g11, b11, g12, b12, g21, b21, g22, b22) = _tie_admittances(tie, ybus_nzval)
    if tie.metered_from
        sinΔθ, cosΔθ = sincos(θ_f - θ_t)
        return Vm_f^2 * g11 + Vm_f * Vm_t * (g12 * cosΔθ + b12 * sinΔθ)
    end
    sinΔθ, cosΔθ = sincos(θ_t - θ_f)
    return Vm_t^2 * g22 + Vm_t * Vm_f * (g21 * cosΔθ + b21 * sinΔθ)
end

# Tails of the metered area and of the other area.
function _tie_tails(tie::AreaTie)
    if tie.metered_from
        return tie.from_area_tail, tie.to_area_tail
    end
    return tie.to_area_tail, tie.from_area_tail
end

# Whether the from bus of `d` is the metered end of its tie. The two can have opposite directions.
function _metered_at_from(tie::AreaTie, d::ControlledBranch)
    if tie.metered_from
        return d.from_ix == tie.from_bus_ix
    end
    return d.from_ix == tie.to_bus_ix
end

function _add_tie_branch_group!(
    ni::Vector{Float64},
    ties::Vector{AreaTie},
    data::ACPowerFlowData,
    u::Matrix{Float64},
    time_step::Int,
    devs::AbstractVector{<:ControlledBranch},
    off::Int,
)
    row_tie = data.inner_control.row_tie
    for (i, d) in enumerate(devs)
        k = off + i
        iszero(row_tie[k]) && continue
        tie = ties[row_tie[k]]
        Vf = _polar_bus_voltage(data, d.from_ix, time_step)
        Vt = _polar_bus_voltage(data, d.to_ix, time_step)
        dYff, dYft, dYtf = _branch_delta_terms(d, u[k, time_step])
        dIf, dIt = _branch_currents(dYff, dYft, dYtf, Vf, Vt)
        dP = real(Vt * conj(dIt))
        if _metered_at_from(tie, d)
            dP = real(Vf * conj(dIf))
        end
        metered_tail, other_tail = _tie_tails(tie)
        iszero(metered_tail) || (ni[metered_tail] += dP)
        iszero(other_tail) || (ni[other_tail] -= dP)
    end
    return
end

"""
    _add_tie_branch_changes!(ni, ties, data, u, time_step)

Add to `ni` the change of the metered power of each controlled branch on a tie, from the base
Y-bus to the actuator values `u[row, time_step]`. The Y-bus holds each branch at `d.initial`
during and after a solve, so `_tie_metered_active_power` never includes this change.
"""
function _add_tie_branch_changes!(
    ni::Vector{Float64},
    ties::Vector{AreaTie},
    data::ACPowerFlowData,
    u::Matrix{Float64},
    time_step::Int,
)
    _has_control_rows(data) || return
    cd = data.controlled_devices
    offs = data.inner_control.offsets
    _add_tie_branch_group!(ni, ties, data, u, time_step, cd.voltage_taps, 0)
    _add_tie_branch_group!(ni, ties, data, u, time_step, cd.flow_taps, offs.flow_taps)
    _add_tie_branch_group!(
        ni, ties, data, u, time_step, cd.phase_shifters, offs.phase_shifters)
    return
end

"""
    _dc_tie_metered_active_power(data, dcn, tie, Vm, time_step) -> Float64

Active power flowing out of `tie`'s METERED end over the DC link — the DC-line analogue of
`_tie_metered_active_power`. For an LCC the metered terminal's `_lcc_ac_active_powers` value
is already "power into the DC link" signed (rectifier `from` `> 0`, inverter `to` `< 0`), so
it is returned as-is. For a VSC the converter's `P_c` state is bus-injection signed (into the
AC bus), so power leaving the area is its negation.
"""
function _dc_tie_metered_active_power(
    data::ACPowerFlowData,
    dcn::DCNetwork,
    tie::DCTie,
    Vm::AbstractVector{Float64},
    time_step::Int,
)
    if tie.kind == DC_TIE_LCC
        (P_from, P_to) =
            _lcc_ac_active_powers(data, tie.lcc_ix, time_step, Vm[tie.from_bus_ix],
                Vm[tie.to_bus_ix])
        if tie.metered_from
            return P_from
        end
        return P_to
    end
    if tie.metered_from
        return -dcn.p_c[tie.from_conv_ix, time_step]
    end
    return -dcn.p_c[tie.to_conv_ix, time_step]
end

"""
    _off_area_load_active_power(cut, load, Vm, time_step) -> Float64

Signed `NI_a` term of one off-area load at the current voltage of its bus:
`sign * (P_P + P_I * |V| + P_Z * |V|^2)`, less the part that `cut` removes. The one kernel every NI evaluation uses, so the
residual, the results table and the diagnostics always agree.
"""
function _off_area_load_active_power(
    cut::LoadCut,
    load::OffAreaLoad,
    Vm::AbstractVector{Float64},
    time_step::Int,
)
    V = Vm[load.bus_ix]
    a, _, b, _ = _load_cut_factors(cut, V)
    return load.sign * (
        load.p_constant_power[time_step] * (1 - a) +
        load.p_constant_current[time_step] * (V - b) +
        load.p_constant_impedance[time_step] * V^2
    )
end

"""
    _set_area_tail_residuals!(F, u, data, area_off, time_step)

Write the area-interchange residual rows `F[area_off + a] = NI_a - PDES_a` for every
enrolled controlled area. Sign convention: the metered side's controlled area (if any)
gets `+P_m`, the other side's (if controlled) gets `-P_m`; an off-area load adds its
signed term (`_off_area_load_active_power`). `u` holds the actuators of the controlled
branches: `u_eval` in a residual evaluation, `u` for a stored state. The voltages come from
`data.bus_magnitude`/`data.bus_angles`, already updated in place earlier in
`_update_residual_values!`.
"""
function _set_area_tail_residuals!(
    F::Vector{Float64},
    u::Matrix{Float64},
    data::ACPowerFlowData,
    area_off::Int,
    time_step::Int,
)
    aid = data.area_interchange
    ni = aid.ni_scratch
    fill!(ni, 0.0)
    Vm = view(data.bus_magnitude, :, time_step)
    θ = view(data.bus_angles, :, time_step)
    ybus_nzval = SparseArrays.nonzeros(data.power_network_matrix.data)
    @inbounds for tie in aid.ties
        f = tie.from_bus_ix
        t = tie.to_bus_ix
        P_m = _tie_metered_active_power(tie, Vm[f], θ[f], Vm[t], θ[t], ybus_nzval)
        if tie.metered_from
            metered_tail = tie.from_area_tail
            other_tail = tie.to_area_tail
        else
            metered_tail = tie.to_area_tail
            other_tail = tie.from_area_tail
        end
        iszero(metered_tail) || (ni[metered_tail] += P_m)
        iszero(other_tail) || (ni[other_tail] -= P_m)
    end
    _add_tie_branch_changes!(ni, aid.ties, data, u, time_step)
    if !isempty(aid.dc_ties)
        dcn = get_dc_network(data)
        @inbounds for tie in aid.dc_ties
            P_conv = _dc_tie_metered_active_power(data, dcn, tie, Vm, time_step)
            if tie.metered_from
                metered_tail = tie.from_area_tail
                other_tail = tie.to_area_tail
            else
                metered_tail = tie.to_area_tail
                other_tail = tie.from_area_tail
            end
            iszero(metered_tail) || (ni[metered_tail] += P_conv)
            iszero(other_tail) || (ni[other_tail] -= P_conv)
        end
    end
    @inbounds for load in aid.off_area_loads
        ni[load.area_tail] +=
            _off_area_load_active_power(data.load_cut, load, Vm, time_step)
    end
    @inbounds for area in aid.areas
        F[area_off + area.tail_ix] = ni[area.tail_ix] - area.pdes[time_step]
    end
    return
end

# Greedy relax loop primitives; the loop control flow lives at the driver seam
# (`_ac_power_flow_with_area_relax!` in `solve_ac_power_flow.jl`).

"""
    _area_residual_gaps(data, time_step) -> Vector{Float64}

`r_a = NI_a - PDES_a` for every CURRENTLY enrolled (working) controlled area — the SAME
kernel `_set_area_tail_residuals!` uses inside the Newton residual, run against a scratch
vector sized to just the area tail (offset `0`) so it can be called standalone after a
solve returns, converged or not.
"""
function _area_residual_gaps(data::ACPowerFlowData, time_step::Int)
    n = n_controlled_areas(data)
    gaps = zeros(n)
    iszero(n) && return gaps
    _set_area_tail_residuals!(gaps, data.inner_control.u, data, 0, time_step)
    return gaps
end

"""
    _area_net_interchange(ties, dc_ties, off_area_loads, tail_ix, data, time_step) -> Float64

Net interchange for the area at `tail_ix`, computed directly from the tie-flow and
off-area load kernels at `data`'s current bus state — independent of whether that area is
still in `data.area_interchange.areas`. Used by the results table to report an achieved NI
for a relaxed area (pass `aid.pristine_ties`/`pristine_dc_ties`/`pristine_off_area_loads`
with its PRISTINE `tail_ix`). The three lists must come from the SAME snapshot (all
pristine or all working).
"""
function _area_net_interchange(
    ties::Vector{AreaTie},
    dc_ties::Vector{DCTie},
    off_area_loads::Vector{OffAreaLoad},
    tail_ix::Int,
    data::ACPowerFlowData,
    time_step::Int,
)
    Vm = view(data.bus_magnitude, :, time_step)
    θ = view(data.bus_angles, :, time_step)
    ybus_nzval = SparseArrays.nonzeros(data.power_network_matrix.data)
    ni = 0.0
    @inbounds for tie in ties
        (tie.from_area_tail == tail_ix || tie.to_area_tail == tail_ix) || continue
        f = tie.from_bus_ix
        t = tie.to_bus_ix
        P_m = _tie_metered_active_power(tie, Vm[f], θ[f], Vm[t], θ[t], ybus_nzval)
        metered_tail = tie.from_area_tail
        other_tail = tie.to_area_tail
        if !tie.metered_from
            metered_tail = tie.to_area_tail
            other_tail = tie.from_area_tail
        end
        metered_tail == tail_ix && (ni += P_m)
        other_tail == tail_ix && (ni -= P_m)
    end
    if _has_control_rows(data)
        changes = zeros(length(data.area_interchange.pristine_areas))
        _add_tie_branch_changes!(changes, ties, data, data.inner_control.u, time_step)
        ni += changes[tail_ix]
    end
    if !isempty(dc_ties)
        dcn = get_dc_network(data)
        @inbounds for tie in dc_ties
            (tie.from_area_tail == tail_ix || tie.to_area_tail == tail_ix) || continue
            P_conv = _dc_tie_metered_active_power(data, dcn, tie, Vm, time_step)
            metered_tail = tie.from_area_tail
            other_tail = tie.to_area_tail
            if !tie.metered_from
                metered_tail = tie.to_area_tail
                other_tail = tie.from_area_tail
            end
            metered_tail == tail_ix && (ni += P_conv)
            other_tail == tail_ix && (ni -= P_conv)
        end
    end
    @inbounds for load in off_area_loads
        load.area_tail == tail_ix || continue
        ni += _off_area_load_active_power(data.load_cut, load, Vm, time_step)
    end
    return ni
end

"""
    _restore_pristine_area_set!(data, memo)

Reset the WORKING `areas`/`ties`/`dc_ties`/`ni_scratch`/`delta_p` to the full PRISTINE
enrollment at the end of a time step. Relax decisions are per time step, never permanent.
Return at once when the set is already full.

Put `memo` back as the Jacobian-structure memo. The caller saves `memo` before the first
de-enrollment, so it fits the full set. Clear the NR cache. Neither cache key sees a
tail-size change made in place on the same `AreaInterchangeData` object. In-place mutation
is the only option: `PowerFlowData` is immutable, so `data.area_interchange` cannot be
reassigned.
"""
function _restore_pristine_area_set!(
    data::ACPowerFlowData,
    memo::Union{Nothing, ACJacobianStructureCache},
)
    aid = data.area_interchange
    length(aid.areas) == length(aid.pristine_areas) && return
    empty!(aid.areas)
    append!(aid.areas, aid.pristine_areas)
    empty!(aid.ties)
    append!(aid.ties, aid.pristine_ties)
    empty!(aid.dc_ties)
    append!(aid.dc_ties, aid.pristine_dc_ties)
    empty!(aid.off_area_loads)
    append!(aid.off_area_loads, aid.pristine_off_area_loads)
    resize!(aid.ni_scratch, length(aid.areas))
    aid.delta_p = copy(aid.pristine_delta_p)
    data.ac_jacobian_structure_cache[] = memo
    data.polar_nr_cache[] = nothing
    return
end

"""
    _sync_pristine_delta_p!(data, time_step)

Write the WORKING `delta_p[:, time_step]` (one row per CURRENTLY enrolled area, keyed by its
renumbered working `tail_ix`) back into `pristine_delta_p[:, time_step]` (keyed by the area's
never-changing PRISTINE `tail_ix`, looked up by name), once a time step's solve converges.
The persistent mirror is what the NEXT time step's warm start reseeds from,
so a later time step's warm start recovers THIS time step's converged `ΔP_a` for every area
that survived. A relaxed area's row is left untouched — it has no converged `ΔP_a` to record;
the results table reports `delta_p = 0.0` for it directly, not from this mirror.
"""
function _sync_pristine_delta_p!(data::ACPowerFlowData, time_step::Int)
    aid = data.area_interchange
    pristine_tail_of = Dict(area.name => area.tail_ix for area in aid.pristine_areas)
    @inbounds for area in aid.areas
        aid.pristine_delta_p[pristine_tail_of[area.name], time_step] =
            aid.delta_p[area.tail_ix, time_step]
    end
    return
end

"""
    _deenroll_area!(data, drop_tail_ix) -> ControlledArea

Remove the WORKING area at `drop_tail_ix` from `data.area_interchange` (greedy relax):
the surviving areas' `tail_ix` are renumbered contiguously
(the state vector has no room for gaps), `ties`/`dc_ties` referencing the dropped tail are
translated to `0` (uncontrolled — the kernel already skips a zero tail), the dropped
area's `off_area_loads` records leave the working set, and `delta_p` is
rebuilt at the new (smaller) size with each survivor's row carried over from its OLD
`tail_ix`, for every time step column (so OTHER time steps' already-converged mirrors are
not corrupted by a de-enrollment that only THIS time step's relax loop decided on).

Invalidates the Jacobian-structure/NR-factorization caches for the reason documented on
`_restore_pristine_area_set!`. The dropped `ControlledArea`'s `pdes` vector (all time
steps) survives on it, shared with the pristine record and unaffected by the renumbering.
"""
function _deenroll_area!(data::ACPowerFlowData, drop_tail_ix::Int)
    aid = data.area_interchange
    dropped = aid.areas[drop_tail_ix]
    old_to_new = zeros(Int, length(aid.areas))
    new_areas = ControlledArea[]
    for area in aid.areas
        area.tail_ix == drop_tail_ix && continue
        new_tail = length(new_areas) + 1
        old_to_new[area.tail_ix] = new_tail
        push!(new_areas, ControlledArea(area.name, area.slack_bus_ix, area.pdes, new_tail))
    end
    function _translate(old_tail::Int)
        iszero(old_tail) && return 0
        return old_to_new[old_tail]
    end
    new_ties = [
        AreaTie(
            tie.from_bus_ix, tie.to_bus_ix, tie.nz_offsets, tie.metered_from,
            _translate(tie.from_area_tail), _translate(tie.to_area_tail),
            tie.diag_pollution,
        ) for tie in aid.ties
    ]
    new_dc_ties = [
        DCTie(
            tie.kind, tie.lcc_ix, tie.from_conv_ix, tie.to_conv_ix,
            tie.from_bus_ix, tie.to_bus_ix, tie.metered_from,
            _translate(tie.from_area_tail), _translate(tie.to_area_tail),
        ) for tie in aid.dc_ties
    ]
    new_off_area_loads = [
        OffAreaLoad(
            load.name, _translate(load.area_tail), load.sign, load.bus_ix,
            load.p_constant_power, load.p_constant_current, load.p_constant_impedance,
        ) for load in aid.off_area_loads if load.area_tail != drop_tail_ix
    ]
    n_ts = size(aid.delta_p, 2)
    new_delta_p = zeros(length(new_areas), n_ts)
    for area in aid.areas
        area.tail_ix == drop_tail_ix && continue
        new_delta_p[old_to_new[area.tail_ix], :] .= aid.delta_p[area.tail_ix, :]
    end
    empty!(aid.areas)
    append!(aid.areas, new_areas)
    empty!(aid.ties)
    append!(aid.ties, new_ties)
    empty!(aid.dc_ties)
    append!(aid.dc_ties, new_dc_ties)
    empty!(aid.off_area_loads)
    append!(aid.off_area_loads, new_off_area_loads)
    resize!(aid.ni_scratch, length(new_areas))
    aid.delta_p = new_delta_p
    data.ac_jacobian_structure_cache[] = nothing
    data.polar_nr_cache[] = nothing
    return dropped
end

"""
    _warn_area_violations(data, time_step)

Solve-end diagnostic: `@warn` for any CURRENTLY enrolled (working) area
whose achieved NI still misses its target by more than `data.area_interchange.tolerance`
after a converged solve. Defensive — the area residual row is driven to ~0 by the same
Newton tolerance as every other row, so this should not normally fire.
"""
function _warn_area_violations(data::ACPowerFlowData, time_step::Int)
    aid = data.area_interchange
    gaps = _area_residual_gaps(data, time_step)
    for area in aid.areas
        gap = gaps[area.tail_ix]
        abs(gap) > aid.tolerance || continue
        pdes = area.pdes[time_step]
        @warn "Area interchange: area \"$(area.name)\" achieved NI = " *
              "$(pdes + gap) misses its target PDES = $pdes by $gap " *
              "(tolerance $(aid.tolerance))."
    end
    return
end

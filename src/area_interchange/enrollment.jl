# Enrollment: derive the surviving `ControlledArea`/`AreaTie` set for embedded PSS/E-style
# net-interchange control from a `PSY.System` + `PowerFlowData`, applying the enrollment
# guards below. Runs once at `PowerFlowData` construction, gated on
# `get_net_interchange_control(pf)` (see `initialize_power_flow_data!`).

# Group system buses by PSY area name; a bus with `area === nothing` is excluded (never
# SLACK-eligible or REF/island-membership relevant to any area).
function _buses_by_area(sys::PSY.System)
    grouped = Dict{String, Vector{PSY.ACBus}}()
    for bus in PSY.get_components(PSY.ACBus, sys)
        area = PSY.get_area(bus)
        isnothing(area) && continue
        push!(get!(grouped, PSY.get_name(area), PSY.ACBus[]), bus)
    end
    return grouped
end

_area_slack_buses(buses::Vector{PSY.ACBus}) =
    filter(b -> PSY.get_bustype(b) == PSY.ACBusTypes.SLACK, buses)

# Resolved (post-reduction), deduplicated bus indices for a set of PSY buses. A bus that
# was removed by network reduction with no surviving parent is silently skipped here —
# callers that must react to an individually UNRESOLVABLE bus (the area's own SLACK bus,
# guard 2) resolve that one bus directly instead.
function _resolved_bus_ixs(
    buses::Vector{PSY.ACBus},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    ixs = Int[]
    for bus in buses
        ix = _resolve_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
        isnothing(ix) && continue
        push!(ixs, ix)
    end
    return unique(ixs)
end

# Bus index -> electrical island id (its subnetwork's REF bus index), for every bus in the
# reduced network. Mirrors `_find_subnetworks_for_reference_buses` (used at residual
# construction time) so area/island membership (guards 3-4) matches exactly what the solve
# itself will see.
function _bus_island_map(data::ACPowerFlowData)
    bus_type = view(data.bus_type, :, 1)
    subnetworks =
        _find_subnetworks_for_reference_buses(data.power_network_matrix.data, bus_type)
    island = Dict{Int, Int}()
    for (ref_ix, members) in subnetworks
        for m in members
            island[m] = ref_ix
        end
    end
    return island
end

_record_schedule!(::Dict{String, Float64}, ::String, ::Nothing) = nothing
_record_schedule!(pdes::Dict{String, Float64}, name::String, value::Float64) =
    pdes[name] = value

# Net-interchange target per PSY area name, in system base. An area with a `nothing`
# schedule has no entry: it is valid data and means "no interchange control".
function _area_pdes(sys::PSY.System)
    pdes = Dict{String, Float64}()
    for area in PSY.get_components(PSY.Area, sys)
        _record_schedule!(
            pdes,
            PSY.get_name(area),
            PSY.get_scheduled_net_interchange(area, u"SU"),
        )
    end
    return pdes
end

# Guards 1, 1b, 2, 3, 4, 6: resolve area `name`'s SLACK bus and validate it in isolation
# (guards that don't need cross-area tie information). Returns the resolved SLACK bus
# index for a surviving candidate, or `0` for a de-enrolled/uncontrolled area (every branch
# below either emits the guard's `@warn` or is the silent rule-1 zero-SLACK case).
function _area_slack_candidate(
    name::String,
    buses::Vector{PSY.ACBus},
    data::ACPowerFlowData,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    island_of::Dict{Int, Int},
)
    slacks = _area_slack_buses(buses)
    isempty(slacks) && return 0
    if length(slacks) > 1
        @warn "Area \"$name\": $(length(slacks)) SLACK buses \
            ($(join(sort(PSY.get_name.(slacks)), ", "))); an area must have exactly one \
            area slack (PSS/E ISW). De-enrolling."
        return 0
    end
    slack_bus = only(slacks)
    slack_ix =
        _resolve_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(slack_bus))
    if isnothing(slack_ix)
        @warn "Area \"$name\": SLACK bus $(PSY.get_name(slack_bus)) was removed by \
            network reduction with no surviving parent; an area slack must resolve to a \
            real network bus. De-enrolling."
        return 0
    end
    if data.bus_type[slack_ix, 1] == PSY.ACBusTypes.PQ
        @warn "Area \"$name\": SLACK bus $(PSY.get_name(slack_bus)) has no in-service \
            voltage-regulating component (normalized to PQ); an area slack must be able \
            to regulate voltage. De-enrolling."
        return 0
    end
    resolved = _resolved_bus_ixs(buses, bus_lookup, reverse_bus_search_map)
    ref_pos = findfirst(ix -> data.bus_type[ix, 1] == PSY.ACBusTypes.REF, resolved)
    if !isnothing(ref_pos)
        ref_ix = resolved[ref_pos]
        ref_bus = first(
            b for b in buses if
            _resolve_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(b)) ==
            ref_ix
        )
        @warn "Area \"$name\": contains the network reference bus \
            $(PSY.get_name(ref_bus)); an area holding REF cannot be embedded \
            net-interchange-controlled (its angle is fixed, not a redistribution \
            target). De-enrolling."
        return 0
    end
    islands = unique(island_of[ix] for ix in resolved)
    if length(islands) > 1
        @warn "Area \"$name\": buses span $(length(islands)) electrical \
            islands/subnetworks; an embedded-controlled area must lie within a single \
            island. De-enrolling."
        return 0
    end
    # Guard 6 runs here (before guard 5's zero-tie pass in `build_area_interchange_data`)
    # because tie enumeration needs the surviving candidate set that guard 6 helps produce;
    # an area failing both is reported via this guard's slack-absorption message, not
    # guard 5's, since it never reaches the tie pass.
    w_a = sum(data.bus_slack_participation_factors[ix, 1] for ix in resolved)
    if w_a > AREA_SLACK_ABSORPTION_LIMIT
        @warn "Area \"$name\": area buses hold a slack-participation weight of \
            $(round(w_a; digits = 4)) (limit $AREA_SLACK_ABSORPTION_LIMIT); embedding \
            net-interchange control here would starve system-wide distributed slack. \
            De-enrolling."
        return 0
    end
    return slack_ix
end

# An area with a SLACK bus but no schedule would otherwise be a candidate, so say why it
# does not enroll. An area without a SLACK bus stays silent, as in rule 1.
function _report_unscheduled_area(name::String, buses::Vector{PSY.ACBus})
    isempty(_area_slack_buses(buses)) && return
    @info "Area \"$name\": no scheduled net interchange; the area is not \
        net-interchange-controlled and floats with the system swing."
    return
end

# Guard 5: `tied[i]` is whether candidate `candidate_names[i]` was referenced by >=1
# provisional tie. A real "zero in-service ties" area is, by construction, topologically
# disconnected from the rest of the network, which the REF-per-island invariant
# (`_bus_island_map`) rejects before this guard would ever run.
function _warn_zero_tie_areas(candidate_names::Vector{String}, tied::BitVector)
    for (i, name) in enumerate(candidate_names)
        tied[i] && continue
        @warn "Area \"$name\": zero in-service ties to any other area; an embedded \
            net-interchange-controlled area must exchange power with the rest of the \
            network. De-enrolling."
    end
    return
end

# `AreaTie.diag_pollution` is a CONSTANT cached at tie-build time (aggregate Y-bus diagonal
# minus the sum of the corridor's OWN member primitives). It stays exact under a controlled
# tap ON the corridor itself (the tap's own delta cancels against the live diagonal read),
# but a device that is NOT a corridor member and mutates a tie-endpoint diagonal after
# enrollment silently makes the cached constant stale. Fenced limitation: warn-only, not
# de-enrollment.
_tie_touches(bus_ix::Int, tie::AreaTie) =
    bus_ix == tie.from_bus_ix || bus_ix == tie.to_bus_ix
_tie_corridor_member(fix::Int, tix::Int, tie::AreaTie) =
    (fix == tie.from_bus_ix && tix == tie.to_bus_ix) ||
    (fix == tie.to_bus_ix && tix == tie.from_bus_ix)

# Guard 7a: a ratio-moving transformer circuit incident to a tie endpoint bus, but between a
# DIFFERENT bus pair than that tie's own corridor.
function _warn_tap_pollution_hazard(
    label::String, tap_name::String, fix::Int, tix::Int, tie::AreaTie,
)
    _tie_corridor_member(fix, tix, tie) && return
    (_tie_touches(fix, tie) || _tie_touches(tix, tie)) || return
    @warn "$label \"$tap_name\": incident to the tie between reduced-\
        network buses $(tie.from_bus_ix) and $(tie.to_bus_ix) without being a member of \
        its corridor; its tap movement mutates that tie endpoint's Y-bus diagonal, which \
        the cached `diag_pollution` correction cannot track live. Net-interchange \
        tracking for this tie assumes this tap holds its enrollment-time value."
    return
end

# Guard 7b: a switchable `PSY.SwitchedAdmittance` sitting at a tie endpoint bus (shunts are
# never corridor members — they attach at one bus, not a bus pair — so any incidence is a
# hazard). The current discrete-control path moves shunts through the constant-Z
# reactive-withdrawal slot, not the Y-bus, but the shunt's enrollment-time admittance IS
# stamped into the endpoint diagonal and folded into `diag_pollution` — so any path that
# restamps the Y-bus for it (future implicit embedding, external mutation) goes stale.
function _warn_shunt_pollution_hazard(sa, bix::Int, tie::AreaTie)
    _tie_touches(bix, tie) || return
    @warn "SwitchedAdmittance \"$(PSY.get_name(sa))\": sits at a tie endpoint (reduced-\
        network buses $(tie.from_bus_ix) and $(tie.to_bus_ix)); its stamped admittance is \
        folded into that tie's cached `diag_pollution` constant, which cannot track a \
        Y-bus restamp. Net-interchange tracking for this tie assumes this shunt holds \
        its enrollment-time value."
    return
end

# Component-level PSY scan (availability-filtered), independent of whether
# `build_controlled_device_set` has run yet or in what order — so this guard can't miss a
# hazard because discrete-control metadata doesn't exist yet at this point in construction.
function _warn_diag_pollution_hazards(
    sys::PSY.System,
    ties::Vector{AreaTie},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    isempty(ties) && return
    for (name, _, circuit, _, _) in _controlled_circuit_candidates(sys)
        T = _circuit_control(PSY.get_control_objective(circuit))
        _moves_diagonal(T) || continue
        arc = PSY.get_arc(circuit)
        fix = _resolve_bus_ix(
            bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_from(arc)))
        tix = _resolve_bus_ix(
            bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_to(arc)))
        (isnothing(fix) || isnothing(tix)) && continue
        for tie in ties
            _warn_tap_pollution_hazard(_control_label(T), name, fix, tix, tie)
        end
    end
    for sa in PSY.get_available_components(PSY.SwitchedAdmittance, sys)
        PSY.get_control_mode(sa) == PSY.SwitchedAdmittanceControlMode.FIXED && continue
        bix = _resolve_bus_ix(
            bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_bus(sa)))
        isnothing(bix) && continue
        for tie in ties
            _warn_shunt_pollution_hazard(sa, bix, tie)
        end
    end
    return
end

_tie_key(fix::Int, tix::Int) = (min(fix, tix), max(fix, tix))

function _tail_at(bus_ix::Int, tie::AreaTie)
    if bus_ix == tie.from_bus_ix
        return tie.from_area_tail
    end
    return tie.to_area_tail
end

function _tie_area_label(tail::Int, areas::Vector{ControlledArea})
    if iszero(tail)
        return "an uncontrolled area"
    end
    return "area \"$(areas[tail].name)\""
end

function _add_export_band!(lo::Vector{Float64}, hi::Vector{Float64}, tail::Int, a, b)
    iszero(tail) && return
    lo[tail] += a
    hi[tail] += b
    return
end

# Number of in-service branch arcs in each tie corridor, as `build_area_ties` enumerates them.
function _corridor_member_counts(
    sys::PSY.System,
    tie_of::Dict{Tuple{Int, Int}, Int},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    counts = zeros(Int, length(tie_of))
    for branch in PSY.get_available_components(PSY.ACTransmission, sys)
        _tie_in_service(branch) || continue
        for (arc, _) in _tie_arcs(branch)
            fix = _resolve_bus_ix(
                bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_from(arc)))
            tix = _resolve_bus_ix(
                bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_to(arc)))
            (isnothing(fix) || isnothing(tix)) && continue
            k = get(tie_of, _tie_key(fix, tix), 0)
            iszero(k) || (counts[k] += 1)
        end
    end
    return counts
end

function _only_phase_shifter_ties(
    tail::Int,
    ties::Vector{AreaTie},
    dc_ties::Vector{DCTie},
    n_members::Vector{Int},
    n_shifters::Vector{Int},
)
    any(t -> t.from_area_tail == tail || t.to_area_tail == tail, dc_ties) && return false
    found = false
    for (k, tie) in enumerate(ties)
        (tie.from_area_tail == tail || tie.to_area_tail == tail) || continue
        n_shifters[k] == n_members[k] || return false
        found = true
    end
    return found
end

# Guard 8: a phase shifter in a tie corridor regulates a flow that the area schedule also
# constrains. PSS/E accepts the combination, so both checks only warn. The band sum ignores
# tie losses.
function _warn_phase_shifter_ties(
    sys::PSY.System,
    ties::Vector{AreaTie},
    dc_ties::Vector{DCTie},
    areas::Vector{ControlledArea},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
)
    isempty(ties) && return
    tie_of = Dict(_tie_key(t.from_bus_ix, t.to_bus_ix) => k for (k, t) in enumerate(ties))
    n_shifters = zeros(Int, length(ties))
    # Per-area export band: a from-bus flow is an export of the from-bus area.
    band_lo = zeros(length(areas))
    band_hi = zeros(length(areas))
    for (name, _, circuit, _, _) in _controlled_circuit_candidates(sys)
        T = _circuit_control(PSY.get_control_objective(circuit))
        _is_phase_shifter(T) || continue
        arc = PSY.get_arc(circuit)
        fix = _resolve_bus_ix(
            bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_from(arc)))
        tix = _resolve_bus_ix(
            bus_lookup, reverse_bus_search_map, PSY.get_number(PSY.get_to(arc)))
        (isnothing(fix) || isnothing(tix)) && continue
        k = get(tie_of, _tie_key(fix, tix), 0)
        iszero(k) && continue
        tie = ties[k]
        label = _control_label(T)
        band = _target_band(ActivePowerFlow(), circuit, label)
        n_shifters[k] += 1
        from_tail = _tail_at(fix, tie)
        to_tail = _tail_at(tix, tie)
        _add_export_band!(band_lo, band_hi, from_tail, band.min, band.max)
        _add_export_band!(band_lo, band_hi, to_tail, -band.max, -band.min)
        @warn "$label \"$name\": a member of the tie between \
            $(_tie_area_label(from_tail, areas)) and $(_tie_area_label(to_tail, areas)). \
            Its active-power flow band [$(band.min), $(band.max)] p.u. and the area \
            net-interchange schedule both constrain this flow and can conflict."
    end
    any(!iszero, n_shifters) || return
    n_members = _corridor_member_counts(sys, tie_of, bus_lookup, reverse_bus_search_map)
    for area in areas
        a = area.tail_ix
        _only_phase_shifter_ties(a, ties, dc_ties, n_members, n_shifters) || continue
        pdes = area.pdes[1]
        band_lo[a] <= pdes <= band_hi[a] && continue
        @warn "Area \"$(area.name)\": every tie is a phase shifter with a flow band. The \
            scheduled net interchange PDES = $(pdes) p.u. lies outside the sum of the \
            bands [$(band_lo[a]), $(band_hi[a])] p.u. The schedule cannot be met and the \
            phase shifters will saturate."
    end
    return
end

# Rule 9 (runs last): per island, uncontrolled areas (no SLACK, or de-enrolled by any
# guard) whose scheduled PDES is nonzero. Exactly one names it via `@info` — met implicitly
# by tie-cancellation when the island's schedules sum to zero; two or more names all via
# `@warn` — only the combined net is pinned, individual schedules are unenforceable.
function _report_unenforceable_schedules(
    area_names::Vector{String},
    enrolled_set::Set{String},
    buses_by_area::Dict{String, Vector{PSY.ACBus}},
    pdes::Dict{String, Float64},
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    island_of::Dict{Int, Int},
)
    island_groups = Dict{Int, Vector{String}}()
    for name in area_names
        name in enrolled_set && continue
        area_pdes = get(pdes, name, 0.0)
        iszero(area_pdes) && continue
        resolved =
            _resolved_bus_ixs(buses_by_area[name], bus_lookup, reverse_bus_search_map)
        for ix in resolved
            isle = get(island_of, ix, 0)
            push!(get!(island_groups, isle, String[]), name)
        end
    end
    for isle in sort!(collect(keys(island_groups)))
        names = sort!(unique(island_groups[isle]))
        if length(names) == 1
            @info "Area \"$(only(names))\" is not embedded net-interchange-controlled \
                but has a nonzero scheduled interchange; the tie-cancellation identity \
                (Σ NI_a = 0) meets its schedule implicitly only when the island's \
                schedules sum to zero."
        else
            @warn "Areas $(join(names, ", ")) are not embedded net-interchange-controlled \
                but have nonzero scheduled interchange; only their combined net is \
                pinned by the tie-cancellation identity — the individual schedules are \
                unenforceable and deviations land on the island's REF/distributed slack. \
                Possibly a missing SLACK designation."
        end
    end
    return
end

_host_area_name(area::PSY.Area, ::String, load::PSY.ElectricLoad, bus::PSY.ACBus) =
    PSY.get_name(area)
function _host_area_name(
    ::Nothing,
    owner::String,
    load::PSY.ElectricLoad,
    bus::PSY.ACBus,
)
    error(
        "Area \"$owner\" lists load \"$(PSY.get_name(load))\" as an off-area load, but \
        the load's bus $(PSY.get_name(bus)) has no area. An off-area load must connect \
        to a bus in another area.",
    )
end

"""
    build_off_area_loads(pf, sys, data, tail_of) -> Vector{OffAreaLoad}

Build the off-area load terms of `NI_a` from each `PSY.Area`'s `out_of_area_loads`.
`tail_of` maps each enrolled area name to its pristine `tail_ix`. The ZIP parts come from
the same per-load split that fills the bus withdrawal matrices. The load counts
as an export of the bus area to the owning area: the bus area exports it, the owner imports it.
"""
function build_off_area_loads(
    pf::AbstractACPowerFlow,
    sys::PSY.System,
    data::ACPowerFlowData,
    tail_of::Dict{String, Int},
)
    bus_lookup = get_bus_lookup(data)
    nrd = get_network_reduction_data(data)
    reverse_bus_search_map = PNM.get_reverse_bus_search_map(nrd)
    removed_buses = PNM.get_removed_buses(nrd)
    n_time_steps = size(get_bus_type(data), 2)
    records = OffAreaLoad[]
    for area in PSY.get_components(PSY.Area, sys)
        owner = PSY.get_name(area)
        for load in PSY.get_out_of_area_loads(area)
            bus = PSY.get_bus(load)
            bus_area = _host_area_name(PSY.get_area(bus), owner, load, bus)
            if bus_area == owner
                error(
                    "Area \"$owner\" lists load \"$(PSY.get_name(load))\" as an \
                    off-area load, but the load's bus $(PSY.get_name(bus)) is in that \
                    same area. An off-area load must connect to a bus in another area.",
                )
            end
            if PSY.get_bustype(bus) == PSY.ACBusTypes.ISOLATED
                @warn "Area \"$owner\": off-area load \"$(PSY.get_name(load))\" is at \
                    ISOLATED bus $(PSY.get_name(bus)); the load is skipped."
                continue
            end
            bus_ix =
                _resolve_bus_ix(bus_lookup, reverse_bus_search_map, PSY.get_number(bus))
            if isnothing(bus_ix) || PSY.get_number(bus) in removed_buses
                error(
                    "Area \"$owner\": off-area load \"$(PSY.get_name(load))\" is at bus \
                    $(PSY.get_name(bus)), which is not in the reduced network.",
                )
            end
            parts = (0.0, 0.0, 0.0)
            if PSY.get_available(load)
                parts = _load_active_power_parts(pf, load)
            end
            p_constant_power = fill(parts[1], n_time_steps)
            p_constant_current = fill(parts[2], n_time_steps)
            p_constant_impedance = fill(parts[3], n_time_steps)
            for (area_name, sign) in ((owner, -1.0), (bus_area, 1.0))
                tail = get(tail_of, area_name, 0)
                iszero(tail) && continue
                push!(
                    records,
                    OffAreaLoad(
                        PSY.get_name(load),
                        tail,
                        sign,
                        bus_ix,
                        copy(p_constant_power),
                        copy(p_constant_current),
                        copy(p_constant_impedance),
                    ),
                )
            end
        end
    end
    return records
end

_tie_off_area_loads(::LinesOnly, pf, sys, data, tail_of) = OffAreaLoad[]
_tie_off_area_loads(::LinesAndLoads, pf, sys, data, tail_of) =
    build_off_area_loads(pf, sys, data, tail_of)

"""
    build_area_interchange_data(pf, sys, data) -> AreaInterchangeData

Derive the enrolled `ControlledArea`/`AreaTie` set for embedded PSS/E-style
net-interchange control from `sys`, applying the enrollment guards in
order. Called once, at `PowerFlowData` construction, gated on
`get_net_interchange_control(pf)`; see `initialize_power_flow_data!` for how the result
populates `data.area_interchange`.
"""
function build_area_interchange_data(
    pf::AbstractACPowerFlow,
    sys::PSY.System,
    data::ACPowerFlowData,
)
    bus_lookup = get_bus_lookup(data)
    nrd = get_network_reduction_data(data)
    reverse_bus_search_map = PNM.get_reverse_bus_search_map(nrd)
    buses_by_area = _buses_by_area(sys)
    island_of = _bus_island_map(data)
    pdes = _area_pdes(sys)

    area_names = sort!(collect(keys(buses_by_area)))
    slack_ix_of = Dict{String, Int}()
    for name in area_names
        if !haskey(pdes, name)
            _report_unscheduled_area(name, buses_by_area[name])
            continue
        end
        slack_ix = _area_slack_candidate(
            name,
            buses_by_area[name],
            data,
            bus_lookup,
            reverse_bus_search_map,
            island_of,
        )
        iszero(slack_ix) && continue
        slack_ix_of[name] = slack_ix
    end

    # Guard 5 (zero in-service ties): needs the FULL cross-area tie set, so candidates are
    # first mapped to arbitrary distinct provisional ids (sorted-by-name order) purely to
    # detect tie incidence. The final `tail_ix` numbering (assigned below, after this guard
    # drops zero-tie areas) must stay contiguous 1..n over the SURVIVING set; rather than
    # re-scanning every branch a second time (and double-emitting any unresolvable-bus
    # warning `build_area_ties` logs along the way), the provisional ties' tail fields are
    # translated in place — a dropped candidate's tie can't exist (having >=1 tie is
    # exactly what keeps it from being dropped), so every translated tail stays consistent.
    ybus = get_power_network_matrix(data)
    candidate_names = sort!(collect(keys(slack_ix_of)))
    provisional_map = Dict{Int, Int}()
    for (i, name) in enumerate(candidate_names)
        for ix in _resolved_bus_ixs(buses_by_area[name], bus_lookup, reverse_bus_search_map)
            provisional_map[ix] = i
        end
    end
    (provisional_ties, provisional_dc_ties) = build_area_ties(
        sys, bus_lookup, ybus, nrd, provisional_map, data.lcc, get_dc_network(data))
    tied = falses(length(candidate_names))
    for tie in provisional_ties
        iszero(tie.from_area_tail) || (tied[tie.from_area_tail] = true)
        iszero(tie.to_area_tail) || (tied[tie.to_area_tail] = true)
    end
    for tie in provisional_dc_ties
        iszero(tie.from_area_tail) || (tied[tie.from_area_tail] = true)
        iszero(tie.to_area_tail) || (tied[tie.to_area_tail] = true)
    end
    _warn_zero_tie_areas(candidate_names, tied)
    enrolled_names = String[]
    final_tail = zeros(Int, length(candidate_names))
    for (i, name) in enumerate(candidate_names)
        tied[i] || continue
        push!(enrolled_names, name)
        final_tail[i] = length(enrolled_names)
    end
    function _translate_tail(old_tail::Int)
        iszero(old_tail) && return 0
        return final_tail[old_tail]
    end
    ties = [
        AreaTie(
            tie.from_bus_ix,
            tie.to_bus_ix,
            tie.nz_offsets,
            tie.metered_from,
            _translate_tail(tie.from_area_tail),
            _translate_tail(tie.to_area_tail),
            tie.diag_pollution,
        ) for tie in provisional_ties
    ]
    dc_ties = [
        DCTie(
            tie.kind,
            tie.lcc_ix,
            tie.from_conv_ix,
            tie.to_conv_ix,
            tie.from_bus_ix,
            tie.to_bus_ix,
            tie.metered_from,
            _translate_tail(tie.from_area_tail),
            _translate_tail(tie.to_area_tail),
        ) for tie in provisional_dc_ties
    ]
    _warn_diag_pollution_hazards(sys, ties, bus_lookup, reverse_bus_search_map)

    n_time_steps = size(data.bus_type, 2)
    areas = [
        ControlledArea(name, slack_ix_of[name], fill(pdes[name], n_time_steps), tail_ix) for
        (tail_ix, name) in enumerate(enrolled_names)
    ]
    _warn_phase_shifter_ties(sys, ties, dc_ties, areas, bus_lookup, reverse_bus_search_map)

    enrolled_set = Set(enrolled_names)
    _report_unenforceable_schedules(
        area_names,
        enrolled_set,
        buses_by_area,
        pdes,
        bus_lookup,
        reverse_bus_search_map,
        island_of,
    )

    tail_of = Dict(name => i for (i, name) in enumerate(enrolled_names))
    off_area_loads = _tie_off_area_loads(get_tie_definition(pf), pf, sys, data, tail_of)

    return AreaInterchangeData(
        areas,
        ties,
        dc_ties,
        get_interchange_tolerance(pf),
        zeros(length(areas)),
        zeros(length(areas), n_time_steps),
        copy(areas),
        copy(ties),
        copy(dc_ties),
        zeros(length(areas), n_time_steps),
        Dict{Int, Vector{RelaxedAreaRecord}}(),
        off_area_loads,
        copy(off_area_loads),
    )
end

"""
    has_off_area_load(data::ACPowerFlowData, load_name::String) -> Bool

Whether `load_name` has at least one off-area load record in `data` (see
[`OffAreaLoad`](@ref)). A load has no record when neither of its areas is enrolled, or
when `tie_definition` is [`LinesOnly`](@ref).
"""
function has_off_area_load(data::ACPowerFlowData, load_name::String)
    return any(
        load.name == load_name for load in data.area_interchange.pristine_off_area_loads
    )
end

"""
    set_off_area_load_power!(data, load_name, time_step, p_constant_power,
        p_constant_current, p_constant_impedance)

Set the active power parts of off-area load `load_name` for `time_step` on every record of
that load. Values are pu system base at 1 pu voltage, positive for a withdrawal, like
`bus_active_power_withdrawals`. Call it each time step, together with the write to the bus
withdrawal arrays, so the net interchange and the bus balance use the same load. Errors
when `load_name` has no record; gate on [`has_off_area_load`](@ref).
"""
function set_off_area_load_power!(
    data::ACPowerFlowData,
    load_name::String,
    time_step::Int,
    p_constant_power::Float64,
    p_constant_current::Float64,
    p_constant_impedance::Float64,
)
    found = false
    # Working records share their vectors with the pristine ones, so this covers both.
    for load in data.area_interchange.pristine_off_area_loads
        load.name == load_name || continue
        load.p_constant_power[time_step] = p_constant_power
        load.p_constant_current[time_step] = p_constant_current
        load.p_constant_impedance[time_step] = p_constant_impedance
        found = true
    end
    found || error(
        "Off-area load \"$load_name\" has no record in the area interchange data. " *
        "Check `has_off_area_load` first.",
    )
    return
end

function _clear_off_area_loads!(data::ACPowerFlowData)
    # Working records share their vectors with the pristine ones, so this covers both.
    for load in data.area_interchange.pristine_off_area_loads
        load.p_constant_power .= 0.0
        load.p_constant_current .= 0.0
        load.p_constant_impedance .= 0.0
    end
    return
end

"""
    has_controlled_area(data::ACPowerFlowData, area_name::String) -> Bool

Whether the PSY area `area_name` is enrolled for net-interchange control in `data` (see
[`ControlledArea`](@ref)). An area that has no schedule, or no tie, is not enrolled.
"""
function has_controlled_area(data::ACPowerFlowData, area_name::String)
    return any(area.name == area_name for area in data.area_interchange.pristine_areas)
end

"""
    set_scheduled_net_interchange!(data::ACPowerFlowData, area_name::String,
        time_step::Int, pdes::Float64)

Set the net-interchange target of the enrolled area `area_name` at `time_step`. `pdes` is pu
system base, positive for export. The value replaces the one read from the PSY `Area` at
construction. Call it before the solve of `time_step`. Errors when `area_name` is not
enrolled; gate on [`has_controlled_area`](@ref). This function is not exported. It is a
different function from `PowerSystems.set_scheduled_net_interchange!`.
"""
function set_scheduled_net_interchange!(
    data::ACPowerFlowData,
    area_name::String,
    time_step::Int,
    pdes::Float64,
)
    found = false
    # Working records share their vector with the pristine one, so this covers both.
    for area in data.area_interchange.pristine_areas
        area.name == area_name || continue
        area.pdes[time_step] = pdes
        found = true
    end
    found || error(
        "Area \"$area_name\" is not enrolled in the area interchange data. " *
        "Check `has_controlled_area` first.",
    )
    return
end

# A controlled branch on an enrolled tie moves with the actuator. The area residual and its
# Jacobian read the base Y-bus, so they never see the moved branch.
function _tie_has_branch(tie::AreaTie, d::ControlledBranch)
    return (tie.from_bus_ix == d.from_ix && tie.to_bus_ix == d.to_ix) ||
           (tie.from_bus_ix == d.to_ix && tie.to_bus_ix == d.from_ix)
end

function _controlled_branch_on_tie(
    ties::Vector{AreaTie}, devs::AbstractVector{<:AbstractControlledDevice},
)::Bool
    for d in devs, tie in ties
        _tie_has_branch(tie, d) && return true
    end
    return false
end

_reject_controlled_area_ties(::LockedControl, ::ACPowerFlowData) = nothing

function _reject_controlled_area_ties(mode::DeviceControlMode, data::ACPowerFlowData)
    cd = get_controlled_devices(data)
    isnothing(cd) && return
    ties = data.area_interchange.ties
    if _controlled_branch_on_tie(ties, cd.voltage_taps) ||
       _controlled_branch_on_tie(ties, cd.flow_taps) ||
       _controlled_branch_on_tie(ties, cd.phase_shifters)
        throw(
            ArgumentError(
                "net_interchange_control=true cannot combine with $(nameof(typeof(mode))): " *
                "a controlled branch is an enrolled area tie, and the area residual does " *
                "not include the controlled-branch change. Use LockedControl, or turn " *
                "net_interchange_control off.",
            ),
        )
    end
    return
end

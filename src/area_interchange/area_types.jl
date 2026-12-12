# Area interchange control (PSS/E-style embedded formulation) runtime data types.
# One new state `ΔP_a` and one residual row `r_a = NI_a − PDES_a` per controlled area,
# appended as a tail after the VSC tail — mirrors the LCC/VSC tail pattern.

"""
A PSY `Area` enrolled for embedded net-interchange control.

# Fields
- `name::String`: PSY area name.
- `slack_bus_ix::Int`: reduced-network bus index of the area slack (PSS/E ISW).
- `pdes::Vector{Float64}`: net interchange target per time step, pu system base, positive for
  export. The working and pristine records of one area share this vector. Use
  [`set_scheduled_net_interchange!`](@ref) to update it.
- `tail_ix::Int`: 1-based slot in the area tail.
"""
struct ControlledArea
    name::String
    slack_bus_ix::Int
    pdes::Vector{Float64}
    tail_ix::Int
end

"""
An AC branch whose endpoints straddle a controlled-area boundary (or touch one).

# Fields
- `from_bus_ix::Int`, `to_bus_ix::Int`: reduced-network bus indices.
- `nz_offsets::NTuple{4, Int}`: Ybus `nzval` offsets `Y11,Y12,Y21,Y22`.
- `metered_from::Bool`: metered end is the `from` bus.
- `from_area_tail::Int`: `tail_ix` of the controlled area owning the `from` bus; `0` = uncontrolled.
- `to_area_tail::Int`: `tail_ix` of the controlled area owning the `to` bus; `0` = uncontrolled.
- `diag_pollution::NTuple{2, ComplexF64}`: `(from, to)` correction so the kernel can recover
  the corridor's OWN self-admittance from the aggregate Y-bus diagonal, which sums EVERY
  branch/shunt incident at that bus, not just this tie's members. Cached once at tie-build
  time as `ybus_diag − Σ_{corridor members} y11/y22_primitive`; live evaluation then does
  `ybus_nzval[o[1]] − diag_pollution[1]` (and the `to`-side analog). This keeps flows exact
  under a controlled tap ON the corridor (the tap's own delta cancels against the live
  diagonal read, so live−constant stays exact) while still being exact for any static
  topology; a non-member device mutating an endpoint diagonal is out of scope and fenced by
  an enrollment-time `@warn` (see `enrollment.jl`), not corrected here.
"""
struct AreaTie
    from_bus_ix::Int
    to_bus_ix::Int
    nz_offsets::NTuple{4, Int}
    metered_from::Bool
    from_area_tail::Int
    to_area_tail::Int
    diag_pollution::NTuple{2, ComplexF64}
end

"""Which converter model backs a [`DCTie`](@ref). `Int8`-backed, mirroring `VSCControlMode`
(`vsc_parameters.jl`): use-site code dispatches on it by equality (`tie.kind == DC_TIE_LCC`),
never `isa`/`<:`, keeping `DCTie` a single concrete struct."""
@enum DCTieKind::Int8 DC_TIE_LCC = 1 DC_TIE_VSC = 2

"""
A converter whose AC bus sits in one controlled area while its DC counterpart terminal sits
in another — the DC-line analogue of `AreaTie`, carrying converter identity instead of a
Y-bus block: a DC converter's AC-side active-power injection (from `_lcc_ac_active_powers`,
or a VSC converter's `P_c` tail state) is what enters `NI_a`, not a branch flow read off Ybus.

Scope: `PSY.TwoTerminalLCCLine` and point-to-point `PSY.TwoTerminalVSCLine` only.
`PSY.InterconnectingConverter` (multi-terminal DC) is NOT enumerated — pairing a converter
with "the" other-area counterpart terminal is ambiguous on an N-terminal DC subnet (unlike a
point-to-point line's unambiguous from/to) and needs its own union-find-style traversal.

# Fields
- `kind::DCTieKind`: `DC_TIE_LCC` or `DC_TIE_VSC`.
- `lcc_ix::Int`: 1-based index into `data.lcc.*` (`data.lcc.bus_indices[lcc_ix] ==
  (from_bus_ix, to_bus_ix)`, rectifier="from"/inverter="to" always, independent of
  `setpoint_at_rectifier`); `0` when `kind == DC_TIE_VSC`.
- `from_conv_ix::Int`, `to_conv_ix::Int`: `DCNetwork` converter indices (`dcn.p_c`/`q_c` row)
  for the VSC line's from/to sides; both `0` when `kind == DC_TIE_LCC`.
- `from_bus_ix::Int`, `to_bus_ix::Int`: reduced-network AC bus indices of the two terminals.
- `metered_from::Bool`: metered end is the `from` terminal (mirrors `AreaTie`/`_metered_from`
  — same `ext["metered_end"]` convention, defaulting to `from`).
- `from_area_tail::Int`, `to_area_tail::Int`: owning-area tail indices; `0` = uncontrolled,
  exactly like `AreaTie`. A DC tie whose in-area terminal is that area's own SLACK bus is
  still emitted — `NI_a` and the bus's own power-balance row are independent residual rows,
  so there is no double-count to guard against.
"""
struct DCTie
    kind::DCTieKind
    lcc_ix::Int
    from_conv_ix::Int
    to_conv_ix::Int
    from_bus_ix::Int
    to_bus_ix::Int
    metered_from::Bool
    from_area_tail::Int
    to_area_tail::Int
end

"""
One off-area load term of `NI_a` (PSS/E AREAIN=2). A load that area `o` owns at a bus in area
`b` counts as an export of `b` to `o`: `b` exports it (`sign = +1.0`) and `o` imports it
(`sign = -1.0`); only enrolled areas get an entry. The term adds
`sign * (P_P + P_I * |V| + P_Z * |V|^2)` to `NI_a`.

# Fields
- `name::String`: PSY load name. A load owned by one area at a bus of another has one record
  per enrolled area, all with this name. Use [`set_off_area_load_power!`](@ref) to update them.
- `area_tail::Int`: `tail_ix` of the enrolled area. Pristine in `pristine_off_area_loads`,
  working in `off_area_loads` (see `AreaInterchangeData`).
- `sign::Float64`: `+1.0` for the area of the load's bus, `-1.0` for the owning area.
- `bus_ix::Int`: reduced-network index of the load's bus.
- `p_constant_power::Vector{Float64}`, `p_constant_current::Vector{Float64}`,
  `p_constant_impedance::Vector{Float64}`: active power ZIP parts per time step, pu system
  base at 1 pu voltage. All zero for an unavailable load. `clear_injection_data!` sets
  these to zero. A caller that rewrites `bus_active_power_withdrawals[:, t]` must also call
  [`set_off_area_load_power!`](@ref) for that load, or `NI_a` and the bus balance disagree.
  Each record owns its vectors; the working and pristine records of one load share them.
"""
struct OffAreaLoad
    name::String
    area_tail::Int
    sign::Float64
    bus_ix::Int
    p_constant_power::Vector{Float64}
    p_constant_current::Vector{Float64}
    p_constant_impedance::Vector{Float64}
end

"""
A controlled area that the greedy relax loop de-enrolled
mid-solve because its interchange schedule proved unenforceable given the network/tie
capacity at a failed Newton iterate. Recorded per time step on
`AreaInterchangeData.relaxed` so the results table (`post_processing.jl`) can still report
it after it drops out of the WORKING `areas` (`pdes` is otherwise unavailable once an area
has been de-enrolled).

# Fields
- `name::String`: PSY area name — matches a `pristine_areas` entry by name.
- `pdes::Float64`: the area's net-interchange target at that time step, pu system base — unaffected
  by relaxation or by any tail renumbering a de-enrollment does to OTHER areas.
"""
struct RelaxedAreaRecord
    name::String
    pdes::Float64
end

"""
    AreaInterchangeData

Holds the enrolled controlled areas and their ties for embedded net-interchange control.
Always present on [`PowerFlowData`](@ref) — empty vectors when control is off, mirroring
`data.lcc` with zero LCCs (no `Union{Nothing}` sentinel).

# Fields
- `areas::Vector{ControlledArea}`, `ties::Vector{AreaTie}`: the WORKING (currently
  enrolled) set — what the residual/Jacobian tail actually sees. The greedy relax loop
  shrinks these mid-solve on a non-converged time step; see
  `pristine_areas`/`pristine_ties` below for the set this is derived from.
- `dc_ties::Vector{DCTie}`: DC-line (LCC/VSC) ties, enumerated alongside `ties` by
  `build_area_ties` and consumed by the residual/Jacobian/relax machinery exactly like
  `ties`. Empty on any system with no cross-area DC converter (zero behavior change for
  AC-only systems).
- `tolerance::Float64`: interchange convergence tolerance.
- `ni_scratch::Vector{Float64}`: pre-allocated per-area net-interchange accumulator, length
  `length(areas)`, reused every residual evaluation by `_set_area_tail_residuals!` (see
  `area_residual.jl`) to avoid a per-iteration allocation on the hot path.
- `delta_p::Matrix{Float64}`: per-area, per-time-step `ΔP_a` mirror, sized
  `(length(areas), n_time_steps)`. Unlike `ni_scratch` this is NOT reset every call —
  `_update_residual_values!` writes the last-evaluated `ΔP_a` into it on every residual
  evaluation, and `update_state!` reads it back to seed a warm re-solve's `x0`; the
  per-time-step column keeps a multi-period `data`'s warm starts independent.
- `pristine_areas::Vector{ControlledArea}`, `pristine_ties::Vector{AreaTie}`,
  `pristine_dc_ties::Vector{DCTie}`: the FULL enrolled set as originally built by
  `build_area_interchange_data`, never mutated. Greedy relax shrinks only the WORKING set,
  for the rest of the CURRENT time step's attempts; `_restore_pristine_area_set!` resets the
  working set from these at the end of the time step. Also the only source for a relaxed
  area's achieved net interchange in the results table, since its tail is translated to `0`
  out of the WORKING `ties` the moment it is de-enrolled.
- `pristine_delta_p::Matrix{Float64}`: persistent, PRISTINE-`tail_ix`-indexed mirror of
  `delta_p` — its row layout never changes under de-enrollment renumbering, so it survives
  across time steps. `_restore_pristine_area_set!` reseeds the working `delta_p` from it;
  `_sync_pristine_delta_p!` writes back into it once a time step's solve converges.
- `relaxed::Dict{Int, Vector{RelaxedAreaRecord}}`: per-time-step record of areas relaxed
  away that time step (absent/empty = none), keyed by `time_step` so a multi-period
  `data`'s relax decisions stay independent.
- `off_area_loads::Vector{OffAreaLoad}`, `pristine_off_area_loads::Vector{OffAreaLoad}`:
  off-area load terms from `build_off_area_loads`, WORKING and PRISTINE sets, keyed by the
  matching `tail_ix` exactly like `ties`/`pristine_ties`. A de-enrolled area's records leave
  the working set. Empty unless `tie_definition` is [`LinesAndLoads`](@ref).
"""
mutable struct AreaInterchangeData
    areas::Vector{ControlledArea}
    ties::Vector{AreaTie}
    dc_ties::Vector{DCTie}
    tolerance::Float64
    ni_scratch::Vector{Float64}
    delta_p::Matrix{Float64}
    pristine_areas::Vector{ControlledArea}
    pristine_ties::Vector{AreaTie}
    pristine_dc_ties::Vector{DCTie}
    pristine_delta_p::Matrix{Float64}
    relaxed::Dict{Int, Vector{RelaxedAreaRecord}}
    off_area_loads::Vector{OffAreaLoad}
    pristine_off_area_loads::Vector{OffAreaLoad}
end

n_controlled_areas(aid::AreaInterchangeData) = length(aid.areas)
get_pristine_off_area_loads(aid::AreaInterchangeData) = aid.pristine_off_area_loads
get_off_area_load_name(load::OffAreaLoad) = load.name

"""Length of the area-interchange state/residual tail: one `ΔP_a` per enrolled area."""
area_tail_length(aid::AreaInterchangeData) = length(aid.areas)

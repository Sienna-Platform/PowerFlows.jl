abstract type AbstractControlledDevice end
abstract type AbstractBranchControl <: AbstractControlledDevice end
abstract type AbstractShuntControl <: AbstractControlledDevice end

"""Quantity that a branch device moves."""
abstract type BranchActuator end
"""The device moves the tap ratio. The phase shift stays fixed."""
struct TapRatio <: BranchActuator end
"""The device moves the phase-shift angle. The tap ratio stays fixed."""
struct PhaseAngle <: BranchActuator end

"""Quantity that a branch device regulates."""
abstract type ControlledQuantity end
"""The voltage magnitude at the controlled bus."""
struct BusVoltage <: ControlledQuantity end
"""The reactive-power flow into the branch at the from bus."""
struct ReactivePowerFlow <: ControlledQuantity end
"""The active-power flow into the branch at the from bus."""
struct ActivePowerFlow <: ControlledQuantity end

"""Transformer circuit that moves one actuator `A` to regulate one quantity `Q`.
`nz_offsets` are the 4 cached `nzval` linear indices of the (from,to)x(from,to) Y-bus
block. The control orientation is NOT stored: it comes from the measured plant sensitivity
dy/dp (see `_control_target`), which is correct for any wiring of the controlled bus.
`setpoint` is the midpoint of the target band `[band_lo, band_hi]`. `fixed` is the part of the
complex tap that the actuator does not move: the phase shift for `TapRatio`, the ratio for
`PhaseAngle`. `y_fr` is the from-side shunt. It does not depend on the actuator."""
mutable struct ControlledBranch{A <: BranchActuator, Q <: ControlledQuantity} <:
               AbstractBranchControl
    name::String
    from_ix::Int
    to_ix::Int
    controlled_ix::Int
    setpoint::Float64
    band_lo::Float64                 # VMI/VMA deadband: held anywhere inside
    band_hi::Float64
    yt::ComplexF64                   # 1/(r+jx)
    y_fr::ComplexF64                 # from-side shunt admittance
    fixed::Float64
    p_min::Float64
    p_max::Float64
    levels::Vector{Float64}          # discrete actuator positions
    nz_offsets::NTuple{4, Int}       # nzval idx for Y11,Y12,Y21,Y22
    initial::Float64                 # enrollment-time actuator value (reporting)
    current::Float64
    # Address of the circuit in a `PSY.System`, for the results rows and for the PSS/E export's
    # private copy of the system. A regulating circuit lives on a `PSY.TransformerCircuit`, and
    # under psy6 that circuit may belong to either arity, so `name` alone (which is suffixed per
    # circuit for a 3W) cannot resolve it. `PSY.get_circuits(parent)[circuit_index]` can, for both.
    device_name::String
    circuit_index::Int
    transformer_type::DataType       # concrete PSY type of the parent; names are unique per type
end

"""Voltage-controlling tap transformer."""
const ControlledVoltageTap = ControlledBranch{TapRatio, BusVoltage}

"""Voltage-controlling switched shunt, snapped onto the PSS/E cumulative
block-activation chain (blocks switch on in listed order, off in reverse)."""
mutable struct ControlledSwitchedShunt <: AbstractShuntControl
    name::String
    bus_ix::Int
    controlled_ix::Int
    vset::Float64
    vset_lo::Float64                 # VSWLO/VSWHI deadband: held anywhere inside
    vset_hi::Float64
    block_steps::Vector{Int}         # number_of_steps per block
    block_dB::Vector{Float64}        # imag(Y_increase) per block
    b_min::Float64
    b_max::Float64
    block_n::Vector{Int}             # per-block step counts of the last snap (reporting)
    continuous::Bool                 # MODSW==2 ⇒ continuous regulation (no discrete snap)
    initial::Float64                 # enrollment-time susceptance (reporting)
    current::Float64                 # current total susceptance b
    psse_convention::Bool            # true ⇒ PSS/E parser convention (Y=BINIT total,
    # initial_status zeroed); false ⇒ PSY API convention (Y is the fixed base,
    # initial_status meaningful). Determines how write_device_settings! sources Y/status.
end

"""Continuous shunt SVC/STATCOM (`FACTSControlDevice`). Holds `vset` at `controlled_ix`
(the regulated bus, possibly remote via FCREG) by varying a symmetric shunt susceptance
`b ∈ [-b_lim, b_lim]` (negative = inductive, positive = capacitive); the injected reactive
power is `b·|V|²`. Applied through the constant-Z reactive-withdrawal slot (never the
Y-bus), so a step does not invalidate a fast-decoupled B″ factorization. `svc` selects the
limit law (`_facts_b_limit`); `b_lim` is the current effective |b| bound, refreshed each
outer iteration from the measured terminal bus voltage. At a susceptance limit the clamp
holds it there — the homotopy equivalent of the PV→PQ Q-limit release."""
mutable struct ControlledFACTS <: AbstractShuntControl
    name::String
    bus_ix::Int
    controlled_ix::Int
    vset::Float64
    svc::Bool          # true ⇒ SVC (susceptance-bounded); false ⇒ STATCOM (current-limited)
    rating::Float64    # SHMX/base_mva: SVC susceptance-at-unity bound, STATCOM current limit
    q_cap::Float64     # independent MVA ceiling/base_mva (get_max_reactive_power)
    b_lim::Float64     # current effective |b| bound (refreshed per iteration)
    base_mva::Float64  # system base, to report delivered Q (b·|V|²) in MVA
    initial::Float64   # enrollment-time susceptance (reporting)
    current::Float64   # current susceptance b
    saturated::Bool    # post-solve classification: held at the V-dependent |b| bound, off setpoint
end

"""The `nzval` entries of one matrix that controlled branch devices write, sorted by `nz`.
Entry `e` holds `rest[e]` plus term `k` of `_branch_terms` of branch device `i` at its current
actuator value, summed over `(i, k) in terms[e]`. `i` is the branch index of `_branch_term`.
`rest[e]` is the entry minus the terms of all controlled branch devices. Every write is
absolute, so a write never depends on the value it replaces."""
struct TapEntries
    nz::Vector{Int}
    rest::Vector{ComplexF64}
    terms::Vector{Vector{Tuple{Int, Int}}}  # (branch index, index into `_branch_terms`)
end
TapEntries() = TapEntries(Int[], ComplexF64[], Vector{Tuple{Int, Int}}[])

struct ControlledDeviceSet
    voltage_taps::Vector{ControlledVoltageTap}
    flow_taps::Vector{ControlledBranch{TapRatio, ReactivePowerFlow}}
    phase_shifters::Vector{ControlledBranch{PhaseAngle, ActivePowerFlow}}
    shunts::Vector{ControlledSwitchedShunt}
    facts::Vector{ControlledFACTS}
    # Per-time-step scalar state [device, ts]; `load_device_state!`/`save_device_state!` swap it
    # in/out of the device scratch. Branch devices mutate the SHARED Y-bus, so each step instead
    # returns every branch device to `d.initial` and rewrites the device entries.
    shunt_current::Matrix{Float64}
    # The value the deadband hold compares `current` with. `add_switched_admittance!` sets it.
    shunt_initial::Matrix{Float64}
    shunt_block_n::Matrix{Vector{Int}}
    facts_current::Matrix{Float64}
    facts_b_lim::Matrix{Float64}
    facts_saturated::Matrix{Bool}
    voltage_tap_current::Matrix{Float64}
    flow_tap_current::Matrix{Float64}
    phase_shifter_current::Matrix{Float64}
    # The Y-bus, `Yft` and `Ytf` entries the branch devices write. Filled by
    # `capture_tap_baseline!`.
    ybus_entries::TapEntries
    ft_entries::TapEntries
    tf_entries::TapEntries
end
function ControlledDeviceSet(
    voltage_taps::Vector{ControlledVoltageTap},
    flow_taps::Vector{ControlledBranch{TapRatio, ReactivePowerFlow}},
    phase_shifters::Vector{ControlledBranch{PhaseAngle, ActivePowerFlow}},
    shunts::Vector{ControlledSwitchedShunt},
    facts::Vector{ControlledFACTS},
    n_time_steps::Int = 1,
)
    shunt_current = [d.current for d in shunts, _ in 1:n_time_steps]
    shunt_initial = [d.initial for d in shunts, _ in 1:n_time_steps]
    shunt_block_n = [copy(d.block_n) for d in shunts, _ in 1:n_time_steps]
    facts_current = [d.current for d in facts, _ in 1:n_time_steps]
    facts_b_lim = [d.b_lim for d in facts, _ in 1:n_time_steps]
    facts_saturated = [d.saturated for d in facts, _ in 1:n_time_steps]
    voltage_tap_current = [d.current for d in voltage_taps, _ in 1:n_time_steps]
    flow_tap_current = [d.current for d in flow_taps, _ in 1:n_time_steps]
    phase_shifter_current = [d.current for d in phase_shifters, _ in 1:n_time_steps]
    return ControlledDeviceSet(
        voltage_taps,
        flow_taps,
        phase_shifters,
        shunts,
        facts,
        shunt_current,
        shunt_initial,
        shunt_block_n,
        facts_current,
        facts_b_lim,
        facts_saturated,
        voltage_tap_current,
        flow_tap_current,
        phase_shifter_current,
        TapEntries(),
        TapEntries(),
        TapEntries(),
    )
end
function Base.isempty(s::ControlledDeviceSet)
    return isempty(s.voltage_taps) &&
           isempty(s.flow_taps) &&
           isempty(s.phase_shifters) &&
           isempty(s.shunts) &&
           isempty(s.facts)
end

"""`true` when the set holds a device that edits the Y-bus."""
function _has_branch_devices(s::ControlledDeviceSet)
    return !(isempty(s.voltage_taps) && isempty(s.flow_taps) && isempty(s.phase_shifters))
end

"""Index offsets of each device group in the per-device bookkeeping vectors. The group
order is `voltage_taps, flow_taps, phase_shifters, shunts, facts`, so the voltage_taps offset is 0."""
struct GroupOffsets
    flow_taps::Int
    phase_shifters::Int
    shunts::Int
    facts::Int
    total::Int
end
function GroupOffsets(set::ControlledDeviceSet)
    flow_taps = length(set.voltage_taps)
    phase_shifters = flow_taps + length(set.flow_taps)
    shunts = phase_shifters + length(set.phase_shifters)
    facts = shunts + length(set.shunts)
    return GroupOffsets(flow_taps, phase_shifters, shunts, facts, facts + length(set.facts))
end

"""Load the persisted state of time step `ts` into the device scratch that
`_legacy_continuous_solve!` mutates. Shunt and FACTS state is a plain scalar swap. Branch devices
return to `d.initial` and the device entries of the Y-bus and the arc rows are rewritten.
Every step then regulates from the same network, with no round-off carried over from earlier
steps."""
function load_device_state!(set::ControlledDeviceSet, data, ts::Int)
    for (i, d) in enumerate(set.shunts)
        d.current = set.shunt_current[i, ts]
        d.initial = set.shunt_initial[i, ts]
        d.block_n .= set.shunt_block_n[i, ts]
    end
    for (i, d) in enumerate(set.facts)
        d.current = set.facts_current[i, ts]
        d.b_lim = set.facts_b_lim[i, ts]
        d.saturated = set.facts_saturated[i, ts]
    end
    _has_branch_devices(set) || return
    _reset_to_initial!(set.voltage_taps)
    _reset_to_initial!(set.flow_taps)
    _reset_to_initial!(set.phase_shifters)
    pnm = data.power_network_matrix
    _write_entries!(pnm.data.nzval, set.ybus_entries, set)
    _sync_arc_admittances!(data, set)
    return
end
load_device_state!(::Nothing, data, ts::Int) = nothing

function _reset_to_initial!(devices::Vector{<:ControlledBranch})
    for d in devices
        d.current = d.initial
    end
    return
end

"""Persist the device scratch for time step `ts` into the per-ts store after `_legacy_continuous_solve!`
runs for that step. Branch devices persist their converged position for reporting; the next
`load_device_state!` resets the Y-bus to baseline before the next step regulates."""
function save_device_state!(set::ControlledDeviceSet, data, ts::Int)
    for (i, d) in enumerate(set.shunts)
        set.shunt_current[i, ts] = d.current
        set.shunt_block_n[i, ts] .= d.block_n
    end
    for (i, d) in enumerate(set.facts)
        set.facts_current[i, ts] = d.current
        set.facts_b_lim[i, ts] = d.b_lim
        set.facts_saturated[i, ts] = d.saturated
    end
    for (i, d) in enumerate(set.voltage_taps)
        set.voltage_tap_current[i, ts] = d.current
    end
    for (i, d) in enumerate(set.flow_taps)
        set.flow_tap_current[i, ts] = d.current
    end
    for (i, d) in enumerate(set.phase_shifters)
        set.phase_shifter_current[i, ts] = d.current
    end
    return
end
save_device_state!(::Nothing, data, ts::Int) = nothing

# `clear_injection_data!` zeroes the constant impedance slot that holds the FACTS susceptance,
# and no writer adds it back, so every FACTS controller restarts from its enrollment state.
function _reset_facts_state!(set::ControlledDeviceSet)
    for (i, d) in enumerate(set.facts)
        d.current = d.initial
        d.b_lim = d.rating
        d.saturated = false
        set.facts_current[i, :] .= d.initial
        set.facts_b_lim[i, :] .= d.rating
        set.facts_saturated[i, :] .= false
    end
    return
end
_reset_facts_state!(::Nothing) = nothing

"""Width (number of time steps) of the per-time-step device store; all store matrices share
it by construction."""
store_time_steps(set::ControlledDeviceSet) = size(set.shunt_current, 2)

"""Guard the per-ts store width against the data horizon at the solve seam: without it a set built
for a different horizon would only surface as a `BoundsError` deep inside the solve."""
function validate_device_store_width(set::ControlledDeviceSet, n_time_steps::Int)
    width = store_time_steps(set)
    if width != n_time_steps
        error(
            "ControlledDeviceSet per-time-step store has width $width but the " *
            "PowerFlowData horizon is $n_time_steps time steps. Rebuild the set with " *
            "`build_controlled_device_set(...; n_time_steps = $n_time_steps)`.",
        )
    end
    return
end
validate_device_store_width(::Nothing, ::Int) = nothing

controlled_bus_ix(d::AbstractControlledDevice) = d.controlled_ix
get_transformer_name(d::ControlledBranch) = d.device_name
get_transformer_type(d::ControlledBranch) = d.transformer_type
get_circuit_index(d::ControlledBranch) = d.circuit_index

# Results reporting reads the PERSISTED per-ts store, not the live device scalar (which
# reflects only the solve loop's last-processed time step once time_steps>1). Dispatch, not
# an `isa` branch, over the mixed device loop.
stored_current(set::ControlledDeviceSet, ::ControlledVoltageTap, i::Int, ts::Int) =
    set.voltage_tap_current[i, ts]
stored_current(
    set::ControlledDeviceSet,
    ::ControlledBranch{TapRatio, ReactivePowerFlow},
    i::Int,
    ts::Int,
) = set.flow_tap_current[i, ts]
stored_current(
    set::ControlledDeviceSet,
    ::ControlledBranch{PhaseAngle, ActivePowerFlow},
    i::Int,
    ts::Int,
) = set.phase_shifter_current[i, ts]
stored_current(set::ControlledDeviceSet, ::ControlledSwitchedShunt, i::Int, ts::Int) =
    set.shunt_current[i, ts]

stored_initial(::ControlledDeviceSet, d::AbstractControlledDevice, ::Int, ::Int) = d.initial
stored_initial(set::ControlledDeviceSet, ::ControlledSwitchedShunt, i::Int, ts::Int) =
    set.shunt_initial[i, ts]
stored_current(set::ControlledDeviceSet, ::ControlledFACTS, i::Int, ts::Int) =
    set.facts_current[i, ts]

# Result columns meaningful only for FACTS; taps/shunts report the neutral value so the
# frame stays rectangular.
stored_delivered_q_mvar(
    ::ControlledDeviceSet,
    ::AbstractControlledDevice,
    ::Int,
    data,
    ::Int,
) =
    missing
stored_delivered_q_mvar(
    set::ControlledDeviceSet, d::ControlledFACTS, i::Int, data, ts::Int,
) = delivered_q_mvar(set.facts_current[i, ts], data.bus_magnitude[d.bus_ix, ts], d.base_mva)
stored_saturated(::ControlledDeviceSet, ::AbstractControlledDevice, ::Int, ::Int) = false
stored_saturated(set::ControlledDeviceSet, ::ControlledFACTS, i::Int, ts::Int) =
    set.facts_saturated[i, ts]

# FACTS's |b| bound is voltage-dependent and refreshed per-ts (`b_lim`); taps/shunts have a
# fixed parameter range, so their stored limits equal `parameter_limits(d)` regardless of ts.
stored_parameter_limits(::ControlledDeviceSet, d::AbstractControlledDevice, ::Int, ::Int) =
    parameter_limits(d)
stored_parameter_limits(set::ControlledDeviceSet, ::ControlledFACTS, i::Int, ts::Int) =
    (-set.facts_b_lim[i, ts], set.facts_b_lim[i, ts])

parameter_limits(d::ControlledBranch) = (d.p_min, d.p_max)
parameter_limits(d::ControlledSwitchedShunt) = (d.b_min, d.b_max)
parameter_limits(d::ControlledFACTS) = (-d.b_lim, d.b_lim)
current_parameter(d::AbstractControlledDevice) = d.current

# The continuation drives `measured_value(d, data, ts)` toward `control_setpoint(d)`.
# `_measure` is the only quantity-specific seam: the rest of the continuation engine does not
# know what the device regulates.
measured_value(d::AbstractControlledDevice, data, ts::Int) =
    _measure(regulated_quantity(d), d, data, ts)
_measure(::BusVoltage, d, data, ts::Int) = data.bus_magnitude[controlled_bus_ix(d), ts]
_measure(q::Union{ReactivePowerFlow, ActivePowerFlow}, d, data, ts::Int) =
    _flow_component(q, _from_side_flow(d, data, ts))

_flow_component(::ReactivePowerFlow, S::ComplexF64) = imag(S)
_flow_component(::ActivePowerFlow, S::ComplexF64) = real(S)

control_setpoint(d::AbstractShuntControl) = d.vset
control_setpoint(d::ControlledBranch) = d.setpoint

"""The quantity that a device regulates, as a dispatch tag."""
regulated_quantity(::ControlledBranch{A, Q}) where {A, Q} = Q()
regulated_quantity(::AbstractShuntControl) = BusVoltage()

# Devices that regulate a bus voltage split the correction when they share the bus.
_shares_bus(::BusVoltage) = true
_shares_bus(::Union{ReactivePowerFlow, ActivePowerFlow}) = false

"""`S_f = V_f·conj(I_f)` terms: the effective `Y_ff` (with the from-side shunt), `Y_ft` and `I_f`."""
function _from_side_terms(d::ControlledBranch, Vf::ComplexF64, Vt::ComplexF64)
    return _from_side_terms(d, Vf, Vt, d.current)
end

function _from_side_terms(d::ControlledBranch, Vf::ComplexF64, Vt::ComplexF64, p::Float64)
    Yff, Yft, _ = _branch_terms(d, p)
    Yff += d.y_fr
    return Yff, Yft, Yff * Vf + Yft * Vt
end

_polar_bus_voltage(data, ix::Int, ts::Int) =
    ComplexF64(data.bus_magnitude[ix, ts] * cis(data.bus_angles[ix, ts]))

"""Complex power into the branch at the from bus, at the applied actuator value `d.current`.
The power is on the system base."""
function _from_side_flow(d::ControlledBranch, data, ts::Int)
    Vf = _polar_bus_voltage(data, d.from_ix, ts)
    Vt = _polar_bus_voltage(data, d.to_ix, ts)
    _, _, If = _from_side_terms(d, Vf, Vt)
    return Vf * conj(If)
end

# Seam: future implicit embedding dispatches here. Never called by the outer loop.
stamp_control!(d::AbstractControlledDevice, args...) =
    error("implicit embedding not implemented for $(typeof(d))")

# PSS/E deadband semantics: the device is held while the regulated quantity is anywhere INSIDE
# its band — [VSWLO, VSWHI] for a switched shunt, [VMI, VMA] (the circuit's controlled
# voltage or flow limits) for a transformer circuit; only excursions outside trigger a move.
# Families with a point setpoint and no parsed band always regulate.
_in_deadband(::AbstractControlledDevice, ::Float64) = false
_in_deadband(d::ControlledSwitchedShunt, y::Float64) = d.vset_lo <= y <= d.vset_hi
_in_deadband(d::ControlledBranch, y::Float64) = d.band_lo <= y <= d.band_hi

function _nz_index(A::SparseArrays.SparseMatrixCSC, row::Int, col::Int)
    @inbounds for k in SparseArrays.nzrange(A, col)
        A.rowval[k] == row && return k
    end
    error("Ybus has no stored entry at ($row,$col); structural zero")
end

function _ybus_block_offsets(ybus, i::Int, j::Int)
    A = ybus.data
    return (
        _nz_index(A, i, i),
        _nz_index(A, i, j),
        _nz_index(A, j, i),
        _nz_index(A, j, j),
    )
end

# The complex tap t = ratio·e^{iα}. `p` is the actuator value; `d.fixed` is the other part.
_complex_tap(d::ControlledBranch{TapRatio}, p::Float64) = p * cis(d.fixed)
_complex_tap(d::ControlledBranch{PhaseAngle}, a::Float64) = d.fixed * cis(a)

# Rewrites Y11/Y12/Y21 from the device entries of `data`'s device set, so the contributions of
# parallel branches and of other devices at the same bus are kept. Y22 = Yt is independent of
# the actuator. A write is absolute: an apply followed by a revert restores the entry bitwise.
function apply_parameter!(d::ControlledBranch, data, p::Float64, ::Int)
    set = get_controlled_devices(data)
    nzval = data.power_network_matrix.data.nzval
    d.current = p
    for k in 1:3
        _write_entry!(nzval, set.ybus_entries, _tap_entry(set, d, k), set)
    end
    return
end

# The device group of `d` in `set` and the branch-index offset of that group. Branch indices
# follow the group order `voltage_taps, flow_taps, phase_shifters` of `GroupOffsets`.
_branch_group(set::ControlledDeviceSet, ::ControlledVoltageTap) = (set.voltage_taps, 0)
_branch_group(set::ControlledDeviceSet, ::ControlledBranch{TapRatio, ReactivePowerFlow}) =
    (set.flow_taps, length(set.voltage_taps))
_branch_group(set::ControlledDeviceSet, ::ControlledBranch{PhaseAngle, ActivePowerFlow}) =
    (set.phase_shifters, length(set.voltage_taps) + length(set.flow_taps))

# Term `k` of `_branch_terms` of branch device `i` of `set`, at its current actuator value.
function _branch_term(set::ControlledDeviceSet, i::Int, k::Int)::ComplexF64
    n_taps = length(set.voltage_taps)
    if i <= n_taps
        d = set.voltage_taps[i]
        return _branch_terms(d, d.current)[k]
    end
    n_flow = n_taps + length(set.flow_taps)
    if i <= n_flow
        d = set.flow_taps[i - n_taps]
        return _branch_terms(d, d.current)[k]
    end
    d = set.phase_shifters[i - n_flow]
    return _branch_terms(d, d.current)[k]
end

# Index in `set.ybus_entries` of Y-bus term `k` of `d`. `d` must be a branch device of `set`:
# the write reads the actuator value of every device in the entry from `set`.
function _tap_entry(set::ControlledDeviceSet, d::ControlledBranch, k::Int)
    entries = set.ybus_entries
    devices, offset = _branch_group(set, d)
    nz = d.nz_offsets[k]
    e = searchsortedfirst(entries.nz, nz)
    if e <= length(entries.nz) && entries.nz[e] == nz
        for (i, j) in entries.terms[e]
            g = i - offset
            j == k && 1 <= g <= length(devices) && devices[g] === d && return e
        end
    end
    error(
        "$(_control_label(typeof(d))) \"$(d.name)\" is not a captured device of the device " *
        "set of this data. Use a device from `get_controlled_devices(data)`, or call " *
        "`capture_tap_baseline!`.",
    )
end

function _write_entry!(
    nzval::AbstractVector,
    entries::TapEntries,
    e::Int,
    set::ControlledDeviceSet,
)
    v = entries.rest[e]
    for (i, k) in entries.terms[e]
        v += _branch_term(set, i, k)
    end
    nzval[entries.nz[e]] = v
    return
end

function _write_entries!(
    nzval::AbstractVector,
    entries::TapEntries,
    set::ControlledDeviceSet,
)
    for e in eachindex(entries.nz)
        _write_entry!(nzval, entries, e, set)
    end
    return
end
_write_entries!(Y::PNM.ArcAdmittanceMatrix, entries::TapEntries, set::ControlledDeviceSet) =
    _write_entries!(Y.data.nzval, entries, set)
_write_entries!(::Nothing, ::TapEntries, ::ControlledDeviceSet) = nothing

# Delta-update (`+=`, not `=`): `_get_withdrawals!` accumulates all constant-Z devices on
# this bus into one slot, so overwriting would drop co-located contributions. Only
# susceptance is controlled. Raising the
# (capacitive) susceptance lowers the bus's reactive withdrawal, injecting Q and raising the
# voltage. Shared by switched shunts and FACTS shunt compensators.
function apply_parameter!(d::AbstractShuntControl, data, b::Float64, ts::Int)
    data.bus_reactive_power_constant_impedance_withdrawals[d.bus_ix, ts] +=
        d.current - b
    d.current = b
    return
end

@inline function _sigmoid(lo::Float64, hi::Float64, S::Float64,
    x::Float64, xset::Float64)
    return (hi - lo) / (1.0 + exp(S * (x - xset))) + lo
end

function snap_to_discrete(d::ControlledBranch, p::Float64)
    pc = clamp(p, d.p_min, d.p_max)
    best = d.levels[1]
    @inbounds for lv in d.levels
        abs(lv - pc) < abs(best - pc) && (best = lv)
    end
    return best
end

# PSS/E mixed banks: capacitor blocks (dB>0) switch on cumulatively in listed order,
# reactor blocks (dB<0) likewise — two independent chains stepping away from the
# all-off base, NOT one serial chain, so a mixed bank reaches both signs. Realizable
# totals = {0} ∪ {capacitor prefixes} ∪ {reactor prefixes}. Same-sign banks
# reduce to the previous single-chain walk. O(Σ steps), allocation-free.
function snap_to_discrete(d::ControlledSwitchedShunt, b::Float64)
    d.continuous && return clamp(b, d.b_min, d.b_max)
    target = clamp(b, d.b_min, d.b_max)
    best = 0.0
    best_steps = 0
    best_positive = true
    @inbounds for positive in (true, false)
        prefix = 0.0
        steps_taken = 0
        for k in eachindex(d.block_steps, d.block_dB)
            dB = d.block_dB[k]
            on_side = if positive
                dB > 0.0
            else
                dB < 0.0
            end
            on_side || continue
            for s in 1:d.block_steps[k]
                total = _block_level(prefix, s, dB)
                steps_taken += 1
                if abs(total - target) < abs(best - target)
                    best = total
                    best_steps = steps_taken
                    best_positive = positive
                end
            end
            prefix += d.block_steps[k] * dB
        end
    end
    # Record the winning side's prefix in block_n; the other side's blocks are 0.
    fill!(d.block_n, 0)
    remaining = best_steps
    @inbounds for k in eachindex(d.block_steps)
        dB = d.block_dB[k]
        on_winning_side = if best_positive
            dB > 0.0
        else
            dB < 0.0
        end
        if on_winning_side
            n = min(remaining, d.block_steps[k])
            d.block_n[k] = n
            remaining -= n
        end
    end
    return best
end

# Level after `s` steps of a block of step `dB`, when the earlier blocks of the chain total
# `prefix`. The last level of a chain equals `b_max` (or `b_min`) bit for bit: enrollment sums
# `steps .* dB` in the same order.
_block_level(prefix::Float64, s::Int, dB::Float64) = prefix + s * dB

# The two adjacent grid levels around `p`: `lo <= p <= hi`, `lo == hi` when `p` is on the
# grid. Outside the grid both ends are the nearest level.
function _bracketing_levels(d::ControlledBranch, p::Float64)
    pc = clamp(p, d.p_min, d.p_max)
    lo = -Inf
    hi = Inf
    @inbounds for lv in d.levels
        if lv <= pc && lv > lo
            lo = lv
        end
        if lv >= pc && lv < hi
            hi = lv
        end
    end
    return _close_bracket(lo, hi)
end

function _bracketing_levels(d::ControlledSwitchedShunt, b::Float64)
    target = clamp(b, d.b_min, d.b_max)
    lo = -Inf
    hi = Inf
    @inbounds for positive in (true, false)
        prefix = 0.0
        for k in eachindex(d.block_steps, d.block_dB)
            dB = d.block_dB[k]
            on_side = if positive
                dB > 0.0
            else
                dB < 0.0
            end
            on_side || continue
            for s in 1:d.block_steps[k]
                total = _block_level(prefix, s, dB)
                if total <= target && total > lo
                    lo = total
                end
                if total >= target && total < hi
                    hi = total
                end
            end
            prefix += d.block_steps[k] * dB
        end
    end
    # The all-off level 0 is always realizable.
    if 0.0 <= target && 0.0 > lo
        lo = 0.0
    end
    if 0.0 >= target && 0.0 < hi
        hi = 0.0
    end
    return _close_bracket(lo, hi)
end

function _close_bracket(lo::Float64, hi::Float64)
    if isinf(lo)
        lo = hi
    end
    if isinf(hi)
        hi = lo
    end
    return lo, hi
end

_band_bounds(d::ControlledBranch) = (d.band_lo, d.band_hi)
_band_bounds(d::ControlledSwitchedShunt) = (d.vset_lo, d.vset_hi)

function _band_violation(d, y::Float64)
    lo, hi = _band_bounds(d)
    return max(lo - y, y - hi, 0.0)
end

# Choose between the two levels around `p` by the band violation of the predicted
# regulated quantity `y_now + g·(level − p)`. In-band beats out-of-band; ties go to the
# nearer level.
function _pick_level(d, p::Float64, y_now::Float64, g::Float64)
    lo, hi = _bracketing_levels(d, p)
    lo == hi && return lo
    p_lo, p_hi = parameter_limits(d)
    pc = clamp(p, p_lo, p_hi)
    v_lo = _band_violation(d, y_now + g * (lo - pc))
    v_hi = _band_violation(d, y_now + g * (hi - pc))
    if v_lo < v_hi
        return lo
    elseif v_hi < v_lo
        return hi
    end
    if abs(lo - pc) <= abs(hi - pc)
        return lo
    end
    return hi
end

function snap_to_discrete(d::ControlledBranch, p::Float64, y_now::Float64, g::Float64)
    return _pick_level(d, p, y_now, g)
end

function snap_to_discrete(
    d::ControlledSwitchedShunt, b::Float64, y_now::Float64, g::Float64,
)
    d.continuous && return clamp(b, d.b_min, d.b_max)
    # The two-argument method sets `block_n` for the chosen level, which is on the grid.
    return snap_to_discrete(d, _pick_level(d, b, y_now, g))
end

# A shunt that regulates its own PV bus has no voltage gain: the bus holds |V|. Its only
# effect is the generator Q, Q(level) = q + (b_now − level)·|V|².
function _regulates_own_pv_bus(d::ControlledSwitchedShunt, data, ts::Int)
    return d.bus_ix == d.controlled_ix &&
           data.bus_type[d.bus_ix, ts] == PSY.ACBusTypes.PV
end

function _grid_levels(d::ControlledSwitchedShunt)
    levels = [0.0]
    for positive in (true, false)
        prefix = 0.0
        for k in eachindex(d.block_steps, d.block_dB)
            dB = d.block_dB[k]
            (dB > 0.0) == positive && !iszero(dB) || continue
            for s in 1:d.block_steps[k]
                push!(levels, _block_level(prefix, s, dB))
            end
            prefix += d.block_steps[k] * dB
        end
    end
    return levels
end

# The level nearest `b` among the levels that keep the generator Q inside its limits. If no
# level does, the level with the smallest Q excess.
function _pick_level_in_q_limits(d::ControlledSwitchedShunt, data, ts::Int, b::Float64)
    ix = d.bus_ix
    q = data.bus_reactive_power_injections[ix, ts]
    q_min, q_max = data.bus_reactive_power_bounds[ix, ts]
    v2 = data.bus_magnitude[ix, ts]^2
    target = clamp(b, d.b_min, d.b_max)
    best = target
    best_excess = Inf
    best_dist = Inf
    for lv in _grid_levels(d)
        q_lv = q + (d.current - lv) * v2
        excess = max(q_min - q_lv, q_lv - q_max, 0.0)
        if excess <= BOUNDS_TOLERANCE
            excess = 0.0
        end
        dist = abs(lv - target)
        if excess < best_excess || (excess == best_excess && dist < best_dist)
            best = lv
            best_excess = excess
            best_dist = dist
        end
    end
    return best
end

# After a snap moves a shunt on its own PV bus, the generator Q moves by `(b_old − b_new)·|V|²`.
# Later shunts on the same bus then pick levels against the updated Q.
_track_generator_q!(d, data, ts::Int, b_old::Float64) = nothing
function _track_generator_q!(d::ControlledSwitchedShunt, data, ts::Int, b_old::Float64)
    _regulates_own_pv_bus(d, data, ts) || return
    data.bus_reactive_power_injections[d.bus_ix, ts] +=
        (b_old - d.current) * data.bus_magnitude[d.bus_ix, ts]^2
    return
end

# Snap with the bus state. A shunt on its own PV bus picks by the generator Q limits.
function snap_to_discrete(d, data, ts::Int, p::Float64, y_now::Float64, g::Float64)
    return snap_to_discrete(d, p, y_now, g)
end

function snap_to_discrete(
    d::ControlledSwitchedShunt, data, ts::Int, b::Float64, y_now::Float64, g::Float64,
)
    if d.continuous || !_regulates_own_pv_bus(d, data, ts)
        return snap_to_discrete(d, b, y_now, g)
    end
    return snap_to_discrete(d, _pick_level_in_q_limits(d, data, ts, b))
end

# Effective |b| bound at the measured terminal bus voltage (Q = b·V²). SVC is
# susceptance-bounded at `rating`, with an independent MVA ceiling `q_cap` that tightens the
# bound as |Q|=b·V² approaches q_cap. STATCOM is current-limited (|Q|<=V·I_max => b<=I_max/V),
# subject to the same MVA ceiling.
function _facts_b_limit(d::ControlledFACTS, vmag::Float64)
    v = max(vmag, 1e-3)
    if d.svc
        return min(d.rating, d.q_cap / v^2)
    else
        return min(d.rating / v, d.q_cap / v^2)
    end
end

# Continuous devices: no discrete grid, just clamp into the refreshed voltage-dependent band.
snap_to_discrete(d::ControlledFACTS, b::Float64) = clamp(b, -d.b_lim, d.b_lim)
snap_to_discrete(d::ControlledFACTS, b::Float64, ::Float64, ::Float64) =
    snap_to_discrete(d, b)

# Delivered reactive power Q = b·|V|² in MVA, evaluated at the device's own (sending) bus
# voltage `vmag` — the susceptance sits there, not at the regulated bus (which may be remote).
# The 3-arg form takes an explicit susceptance so results-reporting can read a stored
# (possibly non-live, past-time-step) value without touching `d.current`.
delivered_q_mvar(b::Float64, vmag::Float64, base_mva::Float64) = b * vmag^2 * base_mva
delivered_q_mvar(d::ControlledFACTS, vmag::Float64) =
    delivered_q_mvar(d.current, vmag, d.base_mva)

# Post-solve classification of one FACTS endpoint against its final (voltage-dependent) bound
# and setpoint. `saturated` = pinned at the |b| bound while off setpoint — the device cannot
# supply the bus's reactive deficit (the homotopy analogue of a PV→PQ Q-limit release). A
# device that reaches setpoint with headroom, or is at its limit AND at setpoint (exactly
# enough), is not saturated. Mutates `d.saturated`; returns it. `@warn`s only on genuine
# saturation so it stays quiet on the common regulating case.
function classify_facts_saturation!(d::ControlledFACTS, vmag::Float64)
    at_limit = abs(d.current) >= (1.0 - CONTROL_FACTS_LIMIT_RTOL) * d.b_lim
    at_setpoint = abs(vmag - d.vset) <= CONTROL_FACTS_SETPOINT_BAND
    d.saturated = at_limit && !at_setpoint
    if d.saturated
        law = d.svc ? "SVC" : "STATCOM"
        @warn "ControlledFACTS \"$(d.name)\" saturated: |V−vset|=$(abs(vmag - d.vset)) at \
            its $law susceptance limit (|b|=$(abs(d.current)) ≥ b_lim=$(d.b_lim)); the bus \
            cannot be held to $(d.vset)."
    end
    return d.saturated
end

# The parameter-dependent from-side arc-admittance terms (ff, ft, tf) of a branch device;
# the tt term (= yt) is tap-independent.
@inline function _branch_terms(d::ControlledBranch, p::Float64)
    t = _complex_tap(d, p)
    return (d.yt / abs2(t), -d.yt / conj(t), -d.yt / t)
end

"""Capture the device entries: the Y-bus, `Yft` and `Ytf` entries the branch devices write,
each split into its device terms and the `rest`. The devices can be at any actuator value. The
set builder calls it. A caller that edits an entry a branch device writes (a contingency) must
call it again before the next solve; otherwise the next write reverts the edit."""
function capture_tap_baseline!(set::ControlledDeviceSet, ybus::PNM.Ybus)::Nothing
    Yft = ybus.arc_admittance_from_to
    Ytf = ybus.arc_admittance_to_from
    terms = (
        ybus = Dict{Int, Vector{Tuple{Int, Int}}}(),
        ft = Dict{Int, Vector{Tuple{Int, Int}}}(),
        tf = Dict{Int, Vector{Tuple{Int, Int}}}(),
    )
    _collect_branch_terms!(terms, set.voltage_taps, 0, Yft, Ytf)
    _collect_branch_terms!(terms, set.flow_taps, length(set.voltage_taps), Yft, Ytf)
    _collect_branch_terms!(
        terms, set.phase_shifters, length(set.voltage_taps) + length(set.flow_taps), Yft,
        Ytf,
    )
    _capture_entries!(set.ybus_entries, ybus.data.nzval, terms.ybus, set)
    _capture_entries!(set.ft_entries, Yft, terms.ft, set)
    _capture_entries!(set.tf_entries, Ytf, terms.tf, set)
    return
end

function _collect_branch_terms!(
    terms,
    devices::Vector{<:ControlledBranch},
    offset::Int,
    Yft,
    Ytf,
)
    for (g, d) in enumerate(devices)
        i = offset + g
        ft_slots, tf_slots = _tap_arc_slots(d.name, d.from_ix, d.to_ix, Yft, Ytf)
        for k in 1:3
            push!(get!(Vector{Tuple{Int, Int}}, terms.ybus, d.nz_offsets[k]), (i, k))
            iszero(ft_slots[k]) ||
                push!(get!(Vector{Tuple{Int, Int}}, terms.ft, ft_slots[k]), (i, k))
            iszero(tf_slots[k]) ||
                push!(get!(Vector{Tuple{Int, Int}}, terms.tf, tf_slots[k]), (i, k))
        end
    end
    return
end
capture_tap_baseline!(::Nothing, ::PNM.Ybus) = nothing

function _capture_entries!(
    entries::TapEntries,
    nzval::AbstractVector,
    terms_by_nz::Dict{Int, Vector{Tuple{Int, Int}}},
    set::ControlledDeviceSet,
)
    empty!(entries.nz)
    empty!(entries.rest)
    empty!(entries.terms)
    for nz in sort!(collect(keys(terms_by_nz)))
        terms = terms_by_nz[nz]
        rest = ComplexF64(nzval[nz])
        for (i, k) in terms
            rest -= _branch_term(set, i, k)
        end
        push!(entries.nz, nz)
        push!(entries.rest, rest)
        push!(entries.terms, terms)
    end
    return
end
_capture_entries!(entries::TapEntries, Y::PNM.ArcAdmittanceMatrix, terms_by_nz, set) =
    _capture_entries!(entries, Y.data.nzval, terms_by_nz, set)
_capture_entries!(::TapEntries, ::Nothing, terms_by_nz, set) = nothing

# `(ft_slots, tf_slots)` of a tap: entry k is the `nzval` index in `Yft` (`Ytf`) of term k of
# `_branch_terms` (ff, ft, tf), or 0 when that matrix does not store the term. The tt term
# (= yt) is tap-independent and has no slot. The arc is stored in the normal orientation, or
# reversed (the from/to roles of the terms swap). All zero when the arc matrices are not
# built or the arc row is missing.
_tap_arc_slots(::String, ::Int, ::Int, ::Nothing, ::Nothing) = ((0, 0, 0), (0, 0, 0))
function _tap_arc_slots(
    name::String,
    d_from_ix::Int,
    d_to_ix::Int,
    Yft::PNM.ArcAdmittanceMatrix,
    Ytf::PNM.ArcAdmittanceMatrix,
)
    bus_axis = PNM.get_bus_axis(Yft)
    arc_row = PNM.get_arc_lookup(Yft)
    fb = bus_axis[d_from_ix]
    tb = bus_axis[d_to_ix]
    r = get(arc_row, (fb, tb), 0)
    if !iszero(r)
        ff = _nz_index(Yft.data, r, d_from_ix)
        ft = _nz_index(Yft.data, r, d_to_ix)
        tf = _nz_index(Ytf.data, r, d_from_ix)
        return ((ff, ft, 0), (0, 0, tf))
    end
    r = get(arc_row, (tb, fb), 0)
    if iszero(r)
        @warn "discrete control: arc ($fb, $tb) of device \"$name\" not found \
            in the arc-admittance axes; reported flows on that branch reflect its \
            original parameter."
        return ((0, 0, 0), (0, 0, 0))
    end
    ff = _nz_index(Ytf.data, r, d_from_ix)
    ft = _nz_index(Ytf.data, r, d_to_ix)
    tf = _nz_index(Yft.data, r, d_from_ix)
    return ((0, 0, tf), (ff, ft, 0))
end

"""Rewrite the arc-admittance rows of every branch device at its current actuator value, so the
branch flows reported by `solve_power_flow!` match the network the voltages were solved on.
Shunt-side devices never touch the arc matrices. No-op when the arc admittance matrices were not
built."""
function _sync_arc_admittances!(data, set::ControlledDeviceSet)
    pnm = data.power_network_matrix
    _write_entries!(pnm.arc_admittance_from_to, set.ft_entries, set)
    _write_entries!(pnm.arc_admittance_to_from, set.tf_entries, set)
    return
end

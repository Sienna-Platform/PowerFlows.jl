# Rectangular terms of the inner control engine. They mirror `polar_terms.jl`: the polar row
# code reads the bus state through `bs.Vm` and `_bus_voltage(bs, b)`, so `RectBusState` lets the
# rows run unchanged on the `(e, f)` state.

"""`|V|` of each bus from the `(e, f)` state of the last residual evaluation."""
struct RectMagnitudes
    e::Vector{Float64}
    f::Vector{Float64}
end

Base.getindex(m::RectMagnitudes, i::Int) = hypot(m.e[i], m.f[i])

"""Bus state of the rectangular residual, as the polar row code reads it."""
struct RectBusState
    e::Vector{Float64}
    f::Vector{Float64}
    Vm::RectMagnitudes
end

function RectBusState(e::Vector{Float64}, f::Vector{Float64})
    return RectBusState(e, f, RectMagnitudes(e, f))
end

_bus_voltage(s::RectBusState, b::Int) = complex(s.e[b], s.f[b])

# A PV bus's second row is the `|V|²` pin. It takes no actuator term.
function _q_row_weight(bt::PSY.ACBusTypes.Value)::Float64
    if bt == PSY.ACBusTypes.PV
        return 0.0
    end
    return 1.0
end

# Add `dS` to the power rows of the bus at `off`, with the weight of its second row.
function _accumulate_dS!(F, off::Int, bt::PSY.ACBusTypes.Value, dS::ComplexF64)
    F[off] += real(dS)
    F[off + 1] += _q_row_weight(bt) * imag(dS)
    return
end

function _add_group_injections_rect!(F, R, bus_types, Vm, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Δu = _row_actuator(set, k, x, ts) - set.u0[k, ts]
        F[_state_offset(R, t) + 1] -=
            _q_row_weight(bus_types[t]) * Δu * _injection_scale(d, Vm[t])
    end
    return
end

"""Add the change `u − u0` of each shunt and FACTS actuator to the reactive row of its terminal
bus, as `ΔS = V·conj(ΔI)` with `ΔI = j(u − u0)·V` (SVC, shunt) or `j(u − u0)·V/|V|` (STATCOM)."""
function _add_control_injections_rect!(F, R::ACRectangularCIResidual, data, x, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    Vm = RectMagnitudes(R.e_state, R.f_state)
    bus_types = view(data.bus_type, :, ts)
    _refresh_member_rails!(set, cd, Vm, ts)
    _add_group_injections_rect!(
        F,
        R,
        bus_types,
        Vm,
        set,
        x,
        ts,
        cd.shunts,
        set.offsets.shunts,
    )
    _add_group_injections_rect!(
        F,
        R,
        bus_types,
        Vm,
        set,
        x,
        ts,
        cd.facts,
        set.offsets.facts,
    )
    return
end

function _add_branch_group_injections_rect!(F, R, bus_types, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        p = x[set.tail_offset + set.tail_slot[off + i]]
        f, t = d.from_ix, d.to_ix
        Vf = _bus_voltage(R, f)
        Vt = _bus_voltage(R, t)
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        _accumulate_dS!(
            F, _state_offset(R, f), bus_types[f],
            ComplexF64(Vf * conj(dYff * Vf + dYft * Vt)),
        )
        _accumulate_dS!(
            F, _state_offset(R, t), bus_types[t], ComplexF64(Vt * conj(dYtf * Vf)),
        )
    end
    return
end

"""Add the change of each controlled branch from the base Y-bus to the power rows of its from and
to buses: `ΔI_f = ΔY_ff·V_f + ΔY_ft·V_t`, `ΔI_t = ΔY_tf·V_f`. The Y-bus is never written during a
solve."""
function _add_branch_control_injections_rect!(
    F, R::ACRectangularCIResidual, data, x, ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    offs = set.offsets
    bus_types = view(data.bus_type, :, ts)
    _add_branch_group_injections_rect!(F, R, bus_types, set, x, ts, cd.voltage_taps, 0)
    _add_branch_group_injections_rect!(
        F, R, bus_types, set, x, ts, cd.flow_taps, offs.flow_taps,
    )
    _add_branch_group_injections_rect!(
        F, R, bus_types, set, x, ts, cd.phase_shifters, offs.phase_shifters,
    )
    return
end

"""Write the control rows into the residual `F` and the partials into `data.inner_control.dr`.
The regulated `y` of a device row is `|V|` at `regulated_ix`. The kernel type is only known at
run time, so the call passes heap objects only and reads `ε` inside; this keeps the dynamic call
from allocating."""
function _add_control_rows_rect!(
    F, bs::RectBusState, set, x, ts::Int, kernel::InnerControlKernel,
    cd::ControlledDeviceSet,
)
    # The injections of the same evaluation refresh `member_rails` before the rows read them.
    ε = set.ε[ts]
    offs = set.offsets
    _add_group_rows!(F, bs, set, x, ts, kernel, ε, cd.voltage_taps, 0)
    _add_group_rows!(F, bs, set, x, ts, kernel, ε, cd.flow_taps, offs.flow_taps)
    _add_group_rows!(F, bs, set, x, ts, kernel, ε, cd.phase_shifters, offs.phase_shifters)
    _add_group_rows!(F, bs, set, x, ts, kernel, ε, cd.shunts, offs.shunts)
    _add_group_rows!(F, bs, set, x, ts, kernel, ε, cd.facts, offs.facts)
    return
end

"""Function barrier of the rectangular residual: the kernel type is only known at run time."""
function _add_control_terms_rect!(F, R::ACRectangularCIResidual, data, x, ts::Int)
    _add_control_injections_rect!(F, R, data, x, ts)
    _add_branch_control_injections_rect!(F, R, data, x, ts)
    set = data.inner_control
    bs = RectBusState(R.e_state, R.f_state)
    _add_control_rows_rect!(
        F,
        bs,
        set,
        x,
        ts,
        _row_kernel(set, ts),
        data.controlled_devices,
    )
    return
end

# ── Jacobian ──────────────────────────────────────────────────────────────────────────────
# The pattern and the value setter walk the control rows in the same order: shunts and FACTS
# first, then the voltage taps, flow taps and phase shifters. Each emits its entries in the same
# sequence, and the setter reads `control_nz` with a cursor.

function _push_control_pair!(rows, cols, r::Int, c0::Int)
    append!(rows, (r, r))
    append!(cols, (c0, c0 + 1))
    return
end

# `(P,e) (P,f) (Q,e) (Q,f)`, the order of `_bump_block!`.
function _push_control_block!(rows, cols, r0::Int, c0::Int)
    _push_control_pair!(rows, cols, r0, c0)
    _push_control_pair!(rows, cols, r0 + 1, c0)
    return
end

function _structure_device_control_rect!(rows, cols, residual, set, k::Int)
    row = set.rows[k]
    c = set.tail_offset + set.tail_slot[k]
    ot = _state_offset(residual, row.terminal_ix)
    og = _state_offset(residual, row.regulated_ix)
    g = set.row_group[k]
    push!(rows, ot + 1)
    push!(cols, c)
    _push_control_pair!(rows, cols, ot + 1, ot)
    if iszero(g)
        push!(rows, c)
        push!(cols, c)
        _push_control_pair!(rows, cols, c, og)
        _push_control_pair!(rows, cols, c, ot)
    else
        grp = set.groups[g]
        for mj in grp.members
            _push_control_pair!(
                rows, cols, ot + 1, _state_offset(residual, set.rows[mj].terminal_ix),
            )
        end
        if k == first(grp.members)
            push!(rows, c)
            push!(cols, c)
            _push_control_pair!(rows, cols, c, og)
        end
    end
    return
end

function _structure_control_row_rect!(::BusVoltage, rows, cols, residual, c, row, of, ot)
    push!(rows, c)
    push!(cols, c)
    _push_control_pair!(rows, cols, c, _state_offset(residual, row.regulated_ix))
    return
end

function _structure_control_row_rect!(
    ::Union{ReactivePowerFlow, ActivePowerFlow}, rows, cols, residual, c, row, of, ot,
)
    push!(rows, c)
    push!(cols, c)
    _push_control_pair!(rows, cols, c, of)
    _push_control_pair!(rows, cols, c, ot)
    return
end

function _structure_branch_control_rect!(rows, cols, residual, set, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        c = set.tail_offset + set.tail_slot[k]
        of = _state_offset(residual, d.from_ix)
        ot = _state_offset(residual, d.to_ix)
        append!(rows, (of, of + 1, ot, ot + 1))
        append!(cols, (c, c, c, c))
        _push_control_block!(rows, cols, of, of)
        _push_control_block!(rows, cols, of, ot)
        _push_control_block!(rows, cols, ot, ot)
        _push_control_block!(rows, cols, ot, of)
        _structure_control_row_rect!(
            regulated_quantity(d), rows, cols, residual, c, set.rows[k], of, ot,
        )
    end
    return
end

"""Triplets `(rows, cols)` of the control entries of the rectangular Jacobian. The `u` column of
a row is `set.tail_offset + set.tail_slot[row]`."""
function _create_jacobian_matrix_structure_control_rect(data, residual)
    set = data.inner_control
    rows = Int[]
    cols = Int[]
    if isempty(set.rows)
        return rows, cols
    end
    cd = data.controlled_devices
    offs = set.offsets
    for k in (offs.shunts + 1):length(set.rows)
        _structure_device_control_rect!(rows, cols, residual, set, k)
    end
    _structure_branch_control_rect!(rows, cols, residual, set, cd.voltage_taps, 0)
    _structure_branch_control_rect!(rows, cols, residual, set, cd.flow_taps, offs.flow_taps)
    _structure_branch_control_rect!(
        rows, cols, residual, set, cd.phase_shifters, offs.phase_shifters,
    )
    return rows, cols
end

function _in_y_pattern(Y::SparseMatrixCSC, i::Int, j::Int)::Bool
    if i == j
        return true
    end
    rv = SparseArrays.rowvals(Y)
    for k in SparseArrays.nzrange(Y, j)
        if rv[k] == i
            return true
        end
    end
    return false
end

"""`(nz, own)` of the control triplets. `nz[i]` is the `nonzeros(Jv)` index of entry `i`. An entry
is owned when the Y-bus sweep never writes it: a tail row or column, or a bus entry outside the
Y-bus pattern. The setter zeroes owned entries and adds into all of them. An entry in a REF
column holds no `(e, f)` state, so the setter adds 0 there and never zeroes the slack
cross-terms."""
function _build_control_nz_cache(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    rows::Vector{Int},
    cols::Vector{Int},
    residual::ACRectangularCIResidual,
    bus_types::AbstractVector{PSY.ACBusTypes.Value},
)
    nz = Vector{Int}(undef, length(rows))
    own = Vector{Bool}(undef, length(rows))
    tb = residual.total_bus_state
    for i in eachindex(rows)
        nz[i] = _jv_nz_index(Jv, rows[i], cols[i])
        if rows[i] > tb || cols[i] > tb
            own[i] = true
        else
            bus_r = (rows[i] + 1) >> 1
            bus_c = (cols[i] + 1) >> 1
            own[i] =
                bus_types[bus_c] != PSY.ACBusTypes.REF &&
                !_in_y_pattern(residual.Y_bus_eff, bus_r, bus_c)
        end
    end
    return nz, own
end

@inline function _bump!(Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, v::Float64)::Int
    Jvnz[nz[n]] += v
    return n + 1
end

# Entries `(·, e)` and `(·, f)` of one bus. A REF bus holds `(P, Q)`, not `(e, f)`.
@inline function _bump_ef!(
    Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, bt::PSY.ACBusTypes.Value,
    ve::Float64, vf::Float64,
)::Int
    if bt != PSY.ACBusTypes.REF
        Jvnz[nz[n]] += ve
        Jvnz[nz[n + 1]] += vf
    end
    return n + 2
end

# `1/|V|`, so `∂|V|/∂e = e/|V|`. The residual reads `|V|` without a floor. The partial is 0 at `V = 0`.
@inline function _inv_vm(e::Float64, f::Float64)::Float64
    Vm = hypot(e, f)
    if iszero(Vm)
        return 0.0
    end
    return inv(Vm)
end

# `v` is the partial with respect to `|V|`.
@inline function _bump_vm!(
    Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, bt::PSY.ACBusTypes.Value,
    e::Float64, f::Float64, v::Float64,
)::Int
    w = v * _inv_vm(e, f)
    return _bump_ef!(Jvnz, nz, n, bt, w * e, w * f)
end

# Rows `(P, Q)` of one bus against the `(e, f)` of one bus, weighted by `qw` in the Q row.
@inline function _bump_block!(
    Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, qw::Float64,
    bt_col::PSY.ACBusTypes.Value, ce::ComplexF64, cf::ComplexF64,
)::Int
    if bt_col != PSY.ACBusTypes.REF
        Jvnz[nz[n]] += real(ce)
        Jvnz[nz[n + 1]] += real(cf)
        Jvnz[nz[n + 2]] += qw * imag(ce)
        Jvnz[nz[n + 3]] += qw * imag(cf)
    end
    return n + 4
end

function _set_device_control_rect!(
    Jvnz,
    nz,
    n::Int,
    set,
    bus_types,
    e,
    f,
    ts,
    d,
    k::Int,
)::Int
    row = set.rows[k]
    t = row.terminal_ix
    reg = row.regulated_ix
    et, ft = e[t], f[t]
    Vt = hypot(et, ft)
    sc = _injection_scale(d, Vt)
    dsc = _injection_dscale(d, Vt)
    qw = _q_row_weight(bus_types[t])
    Δu = set.u_eval[k, ts] - set.u0[k, ts]
    g = set.row_group[k]
    if iszero(g)
        n = _bump!(Jvnz, nz, n, -qw * sc)
        n = _bump_vm!(Jvnz, nz, n, bus_types[t], et, ft, -qw * Δu * dsc)
        n = _bump!(Jvnz, nz, n, set.dr[1, k, ts])
        n = _bump_vm!(Jvnz, nz, n, bus_types[reg], e[reg], f[reg], set.dr[2, k, ts])
        _, _, dlo, dhi = _effective_rails(d, row, Vt)
        n = _bump_vm!(
            Jvnz, nz, n, bus_types[t], et, ft,
            set.dr[3, k, ts] * dlo + set.dr[4, k, ts] * dhi,
        )
        return n
    end
    grp = set.groups[g]
    n = _bump!(Jvnz, nz, n, -qw * sc * set.u_slope[k, ts])
    n = _bump_vm!(Jvnz, nz, n, bus_types[t], et, ft, -qw * Δu * dsc)
    kp = _member_position(grp, k)
    sums = _group_slope_sums(grp, kp, set.ξ_eval[g, ts], set, ts)
    for (j, mj) in enumerate(grp.members)
        tj = set.rows[mj].terminal_ix
        slope = _group_member_voltage_slope(grp, kp, j, set.ξ_eval[g, ts], set, ts, sums)
        n = _bump_vm!(Jvnz, nz, n, bus_types[tj], e[tj], f[tj], -qw * sc * slope)
    end
    if k == first(grp.members)
        n = _bump!(Jvnz, nz, n, set.dr[1, k, ts])
        n = _bump_vm!(Jvnz, nz, n, bus_types[reg], e[reg], f[reg], set.dr[2, k, ts])
    end
    return n
end

function _set_device_group_rect!(Jvnz, nz, n::Int, set, bus_types, e, f, ts, devs, off)::Int
    for (i, d) in enumerate(devs)
        n = _set_device_control_rect!(Jvnz, nz, n, set, bus_types, e, f, ts, d, off + i)
    end
    return n
end

function _set_branch_row_rect!(
    ::BusVoltage, Jvnz, nz, n::Int, set, bus_types, k::Int, ts, d, e, f, p, partials,
)::Int
    reg = set.rows[k].regulated_ix
    n = _bump!(Jvnz, nz, n, set.dr[1, k, ts])
    return _bump_vm!(Jvnz, nz, n, bus_types[reg], e[reg], f[reg], set.dr[2, k, ts])
end

function _set_branch_row_rect!(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, Jvnz, nz, n::Int, set, bus_types, k::Int,
    ts, d, e, f, p, partials,
)::Int
    de_f, df_f, de_t, df_t, dSf_du = partials
    dr_dy = set.dr[2, k, ts]
    n = _bump!(Jvnz, nz, n, set.dr[1, k, ts] + dr_dy * _flow_component(q, dSf_du))
    n = _bump_ef!(
        Jvnz, nz, n, bus_types[d.from_ix],
        dr_dy * _flow_component(q, de_f), dr_dy * _flow_component(q, df_f),
    )
    return _bump_ef!(
        Jvnz, nz, n, bus_types[d.to_ix],
        dr_dy * _flow_component(q, de_t), dr_dy * _flow_component(q, df_t),
    )
end

function _set_branch_control_rect!(
    Jvnz,
    nz,
    n::Int,
    set,
    bus_types,
    e,
    f,
    ts,
    d,
    k::Int,
)::Int
    p = set.u_eval[k, ts]
    fb, tb = d.from_ix, d.to_ix
    Vf = complex(e[fb], f[fb])
    Vt = complex(e[tb], f[tb])
    dYff, dYft, dYtf = _branch_delta_terms(d, p)
    a1, a2, a3, a4 = _flow_partials_rect(Vf, dYff, dYft, dYff * Vf + dYft * Vt)
    b1, b2, b3, b4 = _flow_partials_rect(Vt, zero(ComplexF64), dYtf, dYtf * Vf)
    _, _, dYtf_du = _branch_dY(d, p)
    dSf_du = ComplexF64(_explicit_dSf(d, Vf, Vt, p))
    dSt_du = ComplexF64(Vt * conj(dYtf_du * Vf))
    qf = _q_row_weight(bus_types[fb])
    qt = _q_row_weight(bus_types[tb])
    n = _bump!(Jvnz, nz, n, real(dSf_du))
    n = _bump!(Jvnz, nz, n, qf * imag(dSf_du))
    n = _bump!(Jvnz, nz, n, real(dSt_du))
    n = _bump!(Jvnz, nz, n, qt * imag(dSt_du))
    n = _bump_block!(Jvnz, nz, n, qf, bus_types[fb], a1, a2)
    n = _bump_block!(Jvnz, nz, n, qf, bus_types[tb], a3, a4)
    n = _bump_block!(Jvnz, nz, n, qt, bus_types[tb], b1, b2)
    n = _bump_block!(Jvnz, nz, n, qt, bus_types[fb], b3, b4)
    Yff, Yft, If = _from_side_terms(d, Vf, Vt, p)
    de_f, df_f, de_t, df_t = _flow_partials_rect(Vf, Yff, Yft, If)
    return _set_branch_row_rect!(
        regulated_quantity(d), Jvnz, nz, n, set, bus_types, k, ts, d, e, f, p,
        (de_f, df_f, de_t, df_t, dSf_du),
    )
end

function _set_branch_group_rect!(Jvnz, nz, n::Int, set, bus_types, e, f, ts, devs, off)::Int
    for (i, d) in enumerate(devs)
        n = _set_branch_control_rect!(Jvnz, nz, n, set, bus_types, e, f, ts, d, off + i)
    end
    return n
end

"""Write the control entries of the rectangular Jacobian, after the Y-bus sweep and the LCC and
VSC tails. Owned entries are zeroed first; every entry then adds. `e_state` and `f_state` are the
state of the last residual evaluation, with `dr`, `u_eval`, `u_slope` and `ξ_eval`."""
function _set_entries_for_control_rect!(
    Jvnz::Vector{Float64},
    control_nz::Vector{Int},
    control_own::Vector{Bool},
    data,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    offs = set.offsets
    bus_types = view(data.bus_type, :, ts)
    for i in eachindex(control_nz)
        if control_own[i]
            Jvnz[control_nz[i]] = 0.0
        end
    end
    n = 1
    n = _set_device_group_rect!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.shunts,
        offs.shunts,
    )
    n = _set_device_group_rect!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.facts, offs.facts,
    )
    n = _set_branch_group_rect!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.voltage_taps, 0,
    )
    n = _set_branch_group_rect!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.flow_taps,
        offs.flow_taps,
    )
    _set_branch_group_rect!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.phase_shifters,
        offs.phase_shifters,
    )
    return
end

# ── Mixed formulation ─────────────────────────────────────────────────────────────────────
# The state layout is the rectangular one, so the control rows and the tail entries are shared.
# Only the bus rows differ. An actuator adds the network current `ΔI` at a bus, and each row
# convention takes it its own way, as `_stamp_dI!` does: a PQ bus has the divided current balance,
# imaginary part first; a REF bus has the current balance, real part first; a PV bus has the
# real-power row `real(V·conj(ΔI))` and nothing in its `|V|²` row.

function _accumulate_dI_mixed!(
    F, off::Int, bt::PSY.ACBusTypes.Value, V::ComplexF64, dI::ComplexF64,
)
    if bt == PSY.ACBusTypes.PV
        F[off] += real(V * conj(dI))
    elseif bt == PSY.ACBusTypes.PQ
        F[off] -= imag(dI)
        F[off + 1] -= real(dI)
    else
        F[off] -= real(dI)
        F[off + 1] -= imag(dI)
    end
    return
end

# `w = scale/|V|²`: the current of the reactive injection `−Δu·scale` is `ΔI = j·Δu·w·V`.
function _injection_weight(d, V::ComplexF64)::Float64
    return _injection_scale(d, abs(V)) / max(abs2(V), V_FLOOR2)
end

function _device_dI(d, V::ComplexF64, Δu::Float64)::ComplexF64
    return im * Δu * _injection_weight(d, V) * V
end

function _add_group_injections_mixed!(F, bs, offs, bus_types, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Δu = _row_actuator(set, k, x, ts) - set.u0[k, ts]
        V = ComplexF64(_bus_voltage(bs, t))
        _accumulate_dI_mixed!(F, Int(offs[t]), bus_types[t], V, _device_dI(d, V, Δu))
    end
    return
end

"""Add the change `u − u0` of each shunt and FACTS actuator to the rows of its terminal bus, as
the current `ΔI = j(u − u0)·V` (SVC, shunt) or `j(u − u0)·V/|V|` (STATCOM)."""
function _add_control_injections_mixed!(F, bs::RectBusState, offs, data, x, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    bus_types = view(data.bus_type, :, ts)
    _refresh_member_rails!(set, cd, bs.Vm, ts)
    _add_group_injections_mixed!(
        F, bs, offs, bus_types, set, x, ts, cd.shunts, set.offsets.shunts,
    )
    _add_group_injections_mixed!(
        F, bs, offs, bus_types, set, x, ts, cd.facts, set.offsets.facts,
    )
    return
end

function _add_branch_group_injections_mixed!(F, bs, offs, bus_types, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        p = x[set.tail_offset + set.tail_slot[off + i]]
        f, t = d.from_ix, d.to_ix
        Vf = ComplexF64(_bus_voltage(bs, f))
        Vt = ComplexF64(_bus_voltage(bs, t))
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        _accumulate_dI_mixed!(
            F, Int(offs[f]), bus_types[f], Vf, ComplexF64(dYff * Vf + dYft * Vt),
        )
        _accumulate_dI_mixed!(F, Int(offs[t]), bus_types[t], Vt, ComplexF64(dYtf * Vf))
    end
    return
end

"""Add the change of each controlled branch from the base Y-bus to the rows of its from and to
buses: `ΔI_f = ΔY_ff·V_f + ΔY_ft·V_t`, `ΔI_t = ΔY_tf·V_f`. The Y-bus is never written during a
solve."""
function _add_branch_control_injections_mixed!(F, bs::RectBusState, offs, data, x, ts::Int)
    set = data.inner_control
    cd = data.controlled_devices
    bus_types = view(data.bus_type, :, ts)
    _add_branch_group_injections_mixed!(
        F, bs, offs, bus_types, set, x, ts, cd.voltage_taps, 0,
    )
    _add_branch_group_injections_mixed!(
        F, bs, offs, bus_types, set, x, ts, cd.flow_taps, set.offsets.flow_taps,
    )
    _add_branch_group_injections_mixed!(
        F, bs, offs, bus_types, set, x, ts, cd.phase_shifters, set.offsets.phase_shifters,
    )
    return
end

function _accumulate_device_dI!(dIr, dIi, e, f, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        k = off + i
        t = set.rows[k].terminal_ix
        Δu = _row_actuator(set, k, x, ts) - set.u0[k, ts]
        dI = _device_dI(d, ComplexF64(e[t], f[t]), Δu)
        dIr[t] += real(dI)
        dIi[t] += imag(dI)
    end
    return
end

function _accumulate_branch_dI!(dIr, dIi, e, f, set, x, ts, devs, off)
    for (i, d) in enumerate(devs)
        p = x[set.tail_offset + set.tail_slot[off + i]]
        f_ix, t_ix = d.from_ix, d.to_ix
        Vf = ComplexF64(e[f_ix], f[f_ix])
        Vt = ComplexF64(e[t_ix], f[t_ix])
        dYff, dYft, dYtf = _branch_delta_terms(d, p)
        dIf = dYff * Vf + dYft * Vt
        dIt = dYtf * Vf
        dIr[f_ix] += real(dIf)
        dIi[f_ix] += imag(dIf)
        dIr[t_ix] += real(dIt)
        dIi[t_ix] += imag(dIt)
    end
    return
end

"""Add the current that each actuator adds to the base Y-bus current at its buses, in the
convention of the residual rows: `ΔI = Y_bus-delta·V` for a branch, `ΔI = j(u − u0)·scale/|V|²·V`
for a shunt or FACTS device. The finalizers add it to `Y·V` before they recover the bus power."""
function _add_control_delta_currents!(
    dIr::Vector{Float64}, dIi::Vector{Float64},
    data, e::Vector{Float64}, f::Vector{Float64}, x::Vector{Float64}, ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    offs = set.offsets
    _refresh_member_rails!(set, cd, RectMagnitudes(e, f), ts)
    _accumulate_device_dI!(dIr, dIi, e, f, set, x, ts, cd.shunts, offs.shunts)
    _accumulate_device_dI!(dIr, dIi, e, f, set, x, ts, cd.facts, offs.facts)
    _accumulate_branch_dI!(dIr, dIi, e, f, set, x, ts, cd.voltage_taps, 0)
    _accumulate_branch_dI!(dIr, dIi, e, f, set, x, ts, cd.flow_taps, offs.flow_taps)
    _accumulate_branch_dI!(
        dIr, dIi, e, f, set, x, ts, cd.phase_shifters, offs.phase_shifters,
    )
    return
end

"""Function barrier of the mixed residual: the kernel type is only known at run time. The control
rows are the rectangular ones."""
function _add_control_terms_mixed!(
    F, e_state::Vector{Float64}, f_state::Vector{Float64},
    bus_state_offset::Vector{REC_INDEX_TYPE}, data, x, ts::Int,
)
    set = data.inner_control
    bs = RectBusState(e_state, f_state)
    _add_control_injections_mixed!(F, bs, bus_state_offset, data, x, ts)
    _add_branch_control_injections_mixed!(F, bs, bus_state_offset, data, x, ts)
    _add_control_rows_rect!(
        F, bs, set, x, ts, _row_kernel(set, ts), data.controlled_devices,
    )
    return
end

function _structure_device_control_mixed!(rows, cols, residual, set, k::Int)
    row = set.rows[k]
    c = set.tail_offset + set.tail_slot[k]
    ot = _state_offset(residual, row.terminal_ix)
    og = _state_offset(residual, row.regulated_ix)
    g = set.row_group[k]
    append!(rows, (ot, ot + 1))
    append!(cols, (c, c))
    _push_control_block!(rows, cols, ot, ot)
    if iszero(g)
        push!(rows, c)
        push!(cols, c)
        _push_control_pair!(rows, cols, c, og)
        _push_control_pair!(rows, cols, c, ot)
    else
        grp = set.groups[g]
        for mj in grp.members
            _push_control_block!(
                rows, cols, ot, _state_offset(residual, set.rows[mj].terminal_ix),
            )
        end
        if k == first(grp.members)
            push!(rows, c)
            push!(cols, c)
            _push_control_pair!(rows, cols, c, og)
        end
    end
    return
end

"""Triplets `(rows, cols)` of the control entries of the mixed Jacobian. The `u` column of a row
is `set.tail_offset + set.tail_slot[row]`. The branch and tail entries are the rectangular ones."""
function _create_jacobian_matrix_structure_control_mixed(data, residual)
    set = data.inner_control
    rows = Int[]
    cols = Int[]
    if isempty(set.rows)
        return rows, cols
    end
    cd = data.controlled_devices
    offs = set.offsets
    for k in (offs.shunts + 1):length(set.rows)
        _structure_device_control_mixed!(rows, cols, residual, set, k)
    end
    _structure_branch_control_rect!(rows, cols, residual, set, cd.voltage_taps, 0)
    _structure_branch_control_rect!(rows, cols, residual, set, cd.flow_taps, offs.flow_taps)
    _structure_branch_control_rect!(
        rows, cols, residual, set, cd.phase_shifters, offs.phase_shifters,
    )
    return rows, cols
end

_bus_of_state(offsets::Vector{REC_INDEX_TYPE}, s::Int) = searchsortedlast(offsets, s)

"""`(nz, reset, base)` of the control triplets. `nz[i]` is the `nonzeros(Jv)` index of entry `i`.
The setter adds into every entry. A reset entry returns to `base[i]` first: the Y-bus sweep does
not rewrite it, so it is a tail entry, an entry outside the Y-bus pattern (base 0) or a constant
PQ/REF off-diagonal block. The sweep rewrites the others: a diagonal block, a PV off-diagonal
entry and a REF column. Read `base` before the first Jacobian update."""
function _build_control_nz_cache_mixed(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    rows::Vector{Int},
    cols::Vector{Int},
    residual::ACMixedCPBResidual,
    bus_types::AbstractVector{PSY.ACBusTypes.Value},
)
    nz = Vector{Int}(undef, length(rows))
    reset = Vector{Bool}(undef, length(rows))
    base = Vector{Float64}(undef, length(rows))
    tb = residual.total_bus_state
    Jvnz = SparseArrays.nonzeros(Jv)
    for i in eachindex(rows)
        nz[i] = _jv_nz_index(Jv, rows[i], cols[i])
        base[i] = Jvnz[nz[i]]
        if rows[i] > tb || cols[i] > tb
            reset[i] = true
        else
            bus_r = _bus_of_state(residual.bus_state_offset, rows[i])
            bus_c = _bus_of_state(residual.bus_state_offset, cols[i])
            reset[i] =
                bus_types[bus_c] != PSY.ACBusTypes.REF &&
                bus_r != bus_c &&
                !(
                    bus_types[bus_r] == PSY.ACBusTypes.PV &&
                    _in_y_pattern(residual.Y_bus_eff, bus_r, bus_c)
                )
        end
    end
    return nz, reset, base
end

# `(row 0, row 1)` of a bus for the derivative `cI = ∂ΔI/∂x` of the current `dI` that enters the
# bus with voltage `V`. `dV` is `∂V/∂x`: only a PV row holds `V` outside `ΔI`.
@inline function _mixed_row_pair(
    bt::PSY.ACBusTypes.Value, V::ComplexF64, dI::ComplexF64, dV::ComplexF64,
    cI::ComplexF64,
)
    if bt == PSY.ACBusTypes.PV
        return real(dV * conj(dI) + V * conj(cI)), 0.0
    elseif bt == PSY.ACBusTypes.PQ
        return -imag(cI), -real(cI)
    end
    return -real(cI), -imag(cI)
end

# Two entries: the rows of one bus against one tail column.
@inline function _bump_dI_col!(
    Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, bt::PSY.ACBusTypes.Value,
    V::ComplexF64, dI::ComplexF64, cI::ComplexF64,
)::Int
    r0, r1 = _mixed_row_pair(bt, V, dI, zero(ComplexF64), cI)
    Jvnz[nz[n]] += r0
    Jvnz[nz[n + 1]] += r1
    return n + 2
end

# Rows of one bus against the `(e, f)` of one bus, in the order of `_bump_block!`. `same` is true
# when the column bus is the row bus. A REF column holds no `(e, f)` state.
@inline function _bump_dI_block!(
    Jvnz::Vector{Float64}, nz::Vector{Int}, n::Int, bt_row::PSY.ACBusTypes.Value,
    bt_col::PSY.ACBusTypes.Value, same::Bool, V::ComplexF64, dI::ComplexF64,
    cIe::ComplexF64, cIf::ComplexF64,
)::Int
    if bt_col != PSY.ACBusTypes.REF
        dVe = zero(ComplexF64)
        dVf = zero(ComplexF64)
        if same
            dVe = complex(1.0, 0.0)
            dVf = complex(0.0, 1.0)
        end
        e0, e1 = _mixed_row_pair(bt_row, V, dI, dVe, cIe)
        f0, f1 = _mixed_row_pair(bt_row, V, dI, dVf, cIf)
        Jvnz[nz[n]] += e0
        Jvnz[nz[n + 1]] += f0
        Jvnz[nz[n + 2]] += e1
        Jvnz[nz[n + 3]] += f1
    end
    return n + 4
end

# `∂(w·V)/∂e` and `∂(w·V)/∂f` at a terminal, with `w = scale/max(|V|², V_FLOOR2)`. Below the
# floor the denominator is constant.
function _weighted_voltage_partials(d, e::Float64, f::Float64)
    V = complex(e, f)
    Vm = hypot(e, f)
    raw = e * e + f * f
    D = max(raw, V_FLOOR2)
    sc = _injection_scale(d, Vm)
    w = sc / D
    dw = _injection_dscale(d, Vm) * _inv_vm(e, f) / D
    dD = 0.0
    if raw > V_FLOOR2
        dD = 2 * sc / (D * D)
    end
    return w + V * (dw - dD) * e, im * w + V * (dw - dD) * f
end

function _set_device_control_mixed!(
    Jvnz, nz, n::Int, set, bus_types, e, f, ts, d, k::Int,
)::Int
    row = set.rows[k]
    t = row.terminal_ix
    reg = row.regulated_ix
    bt = bus_types[t]
    V = ComplexF64(complex(e[t], f[t]))
    Δu = set.u_eval[k, ts] - set.u0[k, ts]
    dI = _device_dI(d, V, Δu)
    g_u = ComplexF64(im * _injection_weight(d, V) * V)
    de, df = _weighted_voltage_partials(d, e[t], f[t])
    cIe = ComplexF64(im * Δu * de)
    cIf = ComplexF64(im * Δu * df)
    g = set.row_group[k]
    if iszero(g)
        n = _bump_dI_col!(Jvnz, nz, n, bt, V, dI, g_u)
        n = _bump_dI_block!(Jvnz, nz, n, bt, bt, true, V, dI, cIe, cIf)
        n = _bump!(Jvnz, nz, n, set.dr[1, k, ts])
        n = _bump_vm!(Jvnz, nz, n, bus_types[reg], e[reg], f[reg], set.dr[2, k, ts])
        _, _, dlo, dhi = _effective_rails(d, row, abs(V))
        return _bump_vm!(
            Jvnz, nz, n, bt, e[t], f[t], set.dr[3, k, ts] * dlo + set.dr[4, k, ts] * dhi,
        )
    end
    grp = set.groups[g]
    n = _bump_dI_col!(Jvnz, nz, n, bt, V, dI, g_u * set.u_slope[k, ts])
    n = _bump_dI_block!(Jvnz, nz, n, bt, bt, true, V, dI, cIe, cIf)
    kp = _member_position(grp, k)
    sums = _group_slope_sums(grp, kp, set.ξ_eval[g, ts], set, ts)
    for (j, mj) in enumerate(grp.members)
        tj = set.rows[mj].terminal_ix
        slope = _group_member_voltage_slope(grp, kp, j, set.ξ_eval[g, ts], set, ts, sums)
        w = slope * _inv_vm(e[tj], f[tj])
        n = _bump_dI_block!(
            Jvnz, nz, n, bt, bus_types[tj], false, V, dI,
            ComplexF64(g_u * w * e[tj]), ComplexF64(g_u * w * f[tj]),
        )
    end
    if k == first(grp.members)
        n = _bump!(Jvnz, nz, n, set.dr[1, k, ts])
        n = _bump_vm!(Jvnz, nz, n, bus_types[reg], e[reg], f[reg], set.dr[2, k, ts])
    end
    return n
end

function _set_device_group_mixed!(
    Jvnz,
    nz,
    n::Int,
    set,
    bus_types,
    e,
    f,
    ts,
    devs,
    off,
)::Int
    for (i, d) in enumerate(devs)
        n = _set_device_control_mixed!(Jvnz, nz, n, set, bus_types, e, f, ts, d, off + i)
    end
    return n
end

function _set_branch_control_mixed!(
    Jvnz, nz, n::Int, set, bus_types, e, f, ts, d, k::Int,
)::Int
    p = set.u_eval[k, ts]
    fb, tb = d.from_ix, d.to_ix
    bf, bt = bus_types[fb], bus_types[tb]
    Vf = complex(e[fb], f[fb])
    Vt = complex(e[tb], f[tb])
    dYff, dYft, dYtf = _branch_delta_terms(d, p)
    dIf = ComplexF64(dYff * Vf + dYft * Vt)
    dIt = ComplexF64(dYtf * Vf)
    dYff_du, dYft_du, dYtf_du = _branch_dY(d, p)
    n = _bump_dI_col!(
        Jvnz, nz, n, bf, ComplexF64(Vf), dIf, ComplexF64(dYff_du * Vf + dYft_du * Vt),
    )
    n = _bump_dI_col!(Jvnz, nz, n, bt, ComplexF64(Vt), dIt, ComplexF64(dYtf_du * Vf))
    zero_c = zero(ComplexF64)
    n = _bump_dI_block!(
        Jvnz, nz, n, bf, bf, true, ComplexF64(Vf), dIf, ComplexF64(dYff),
        ComplexF64(im * dYff),
    )
    n = _bump_dI_block!(
        Jvnz, nz, n, bf, bt, false, ComplexF64(Vf), dIf, ComplexF64(dYft),
        ComplexF64(im * dYft),
    )
    n = _bump_dI_block!(Jvnz, nz, n, bt, bt, true, ComplexF64(Vt), dIt, zero_c, zero_c)
    n = _bump_dI_block!(
        Jvnz, nz, n, bt, bf, false, ComplexF64(Vt), dIt, ComplexF64(dYtf),
        ComplexF64(im * dYtf),
    )
    Yff, Yft, If = _from_side_terms(d, Vf, Vt, p)
    de_f, df_f, de_t, df_t = _flow_partials_rect(Vf, Yff, Yft, If)
    dSf_du = ComplexF64(_explicit_dSf(d, Vf, Vt, p))
    return _set_branch_row_rect!(
        regulated_quantity(d), Jvnz, nz, n, set, bus_types, k, ts, d, e, f, p,
        (de_f, df_f, de_t, df_t, dSf_du),
    )
end

function _set_branch_group_mixed!(
    Jvnz,
    nz,
    n::Int,
    set,
    bus_types,
    e,
    f,
    ts,
    devs,
    off,
)::Int
    for (i, d) in enumerate(devs)
        n = _set_branch_control_mixed!(Jvnz, nz, n, set, bus_types, e, f, ts, d, off + i)
    end
    return n
end

"""Write the control entries of the mixed Jacobian, after the Y-bus sweep and the LCC and VSC
tails. Reset entries return to their base value first; every entry then adds. `e_state` and
`f_state` are the state of the last residual evaluation, with `dr`, `u_eval`, `u_slope` and
`ξ_eval`."""
function _set_entries_for_control_mixed!(
    Jvnz::Vector{Float64},
    control_nz::Vector{Int},
    control_reset::Vector{Bool},
    control_base::Vector{Float64},
    data,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    ts::Int,
)
    set = data.inner_control
    cd = data.controlled_devices
    offs = set.offsets
    bus_types = view(data.bus_type, :, ts)
    for i in eachindex(control_nz)
        if control_reset[i]
            Jvnz[control_nz[i]] = control_base[i]
        end
    end
    n = 1
    n = _set_device_group_mixed!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.shunts,
        offs.shunts,
    )
    n = _set_device_group_mixed!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.facts, offs.facts,
    )
    n = _set_branch_group_mixed!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.voltage_taps, 0,
    )
    n = _set_branch_group_mixed!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.flow_taps,
        offs.flow_taps,
    )
    _set_branch_group_mixed!(
        Jvnz, control_nz, n, set, bus_types, e_state, f_state, ts, cd.phase_shifters,
        offs.phase_shifters,
    )
    return
end

# ── Sensitivities ─────────────────────────────────────────────────────────────────────────

function _row_dydu(
    ::BusVoltage, d, residual::_RectOrMixedResidual, data, set::InnerControlSet,
    row::Int, z::AbstractVector{Float64}, ts::Int,
)::Float64
    cbus = set.rows[row].regulated_ix
    if !_has_vm_state(data, cbus, ts)
        return 0.0
    end
    return -_dVm_from_sol(residual, z, cbus, data, ts)
end

# `z = dx/du`, so the bus terms add (`_rect_bus_term` subtracts: its `sol` is `−dx/dp`). A REF bus
# holds `(P, Q)`, not `(e, f)`.
function _rect_flow_bus_term(
    bt::PSY.ACBusTypes.Value, z::AbstractVector{Float64}, off::Int, ce::ComplexF64,
    cf::ComplexF64,
)::ComplexF64
    if bt == PSY.ACBusTypes.REF
        return 0.0 + 0.0im
    end
    return ce * z[off] + cf * z[off + 1]
end

function _row_dydu(
    q::Union{ReactivePowerFlow, ActivePowerFlow}, d::ControlledBranch,
    residual::_RectOrMixedResidual, data, set::InnerControlSet, row::Int,
    z::AbstractVector{Float64}, ts::Int,
)::Float64
    p = set.u[row, ts]
    f, t = d.from_ix, d.to_ix
    Vf = _bus_voltage(residual, f)
    Vt = _bus_voltage(residual, t)
    Yff, Yft, If = _from_side_terms(d, Vf, Vt, p)
    de_f, df_f, de_t, df_t = _flow_partials_rect(Vf, Yff, Yft, If)
    dS = ComplexF64(_explicit_dSf(d, Vf, Vt, p))
    dS += _rect_flow_bus_term(
        data.bus_type[f, ts], z, _state_offset(residual, f), de_f, df_f,
    )
    dS += _rect_flow_bus_term(
        data.bus_type[t, ts], z, _state_offset(residual, t), de_t, df_t,
    )
    return _flow_component(q, dS)
end

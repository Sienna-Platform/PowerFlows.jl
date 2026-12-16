_control_family_name(::ControlledSwitchedShunt) = "shunt"

function _control_family_name(d::ControlledFACTS)
    if d.svc
        return "SVC"
    end
    return "STATCOM"
end

_control_family_name(::ControlledBranch{TapRatio, BusVoltage}) = "voltage tap"
_control_family_name(::ControlledBranch{TapRatio, ReactivePowerFlow}) = "flow tap"
_control_family_name(::ControlledBranch{TapRatio, ActivePowerFlow}) = "flow tap"
_control_family_name(::ControlledBranch{PhaseAngle}) = "phase shifter"

# Regulated quantity of row `row` at the final state of `data`, for the actuator value `u`.
_final_y(::BusVoltage, ::Any, row::ControlRow, data, ts::Int, ::Float64) =
    data.bus_magnitude[row.regulated_ix, ts]

function _final_y(
    q::Union{ReactivePowerFlow, ActivePowerFlow},
    d::ControlledBranch,
    ::ControlRow,
    data,
    ts::Int,
    u::Float64,
)
    Vf = _polar_bus_voltage(data, d.from_ix, ts)
    Vt = _polar_bus_voltage(data, d.to_ix, ts)
    _, _, If = _from_side_terms(d, Vf, Vt, u)
    return _flow_component(q, Vf * conj(If))
end

"""One row of the KKT check: the device, the actuator `u`, the rails, the regulated value `y`
and its band, all at the final state. A group appears once, on its coordinator `ξ`."""
struct KKTRow
    name::String
    family::String
    u::Float64
    u0::Float64
    u_lo::Float64
    u_hi::Float64
    y::Float64
    y_lo::Float64
    y_hi::Float64
    κ::Float64
end

function _kkt_row(data, k::Int, u::Float64, u0::Float64, grouped::Bool, ts::Int)
    set = data.inner_control
    d = _row_device(data.controlled_devices, set.offsets, k)
    row = set.rows[k]
    u_lo, u_hi = 0.0, 1.0
    if !grouped
        Vm = view(data.bus_magnitude, :, ts)
        u_lo, u_hi, _, _ = _effective_rails(d, row, _terminal_vm(d, row, Vm))
    end
    y = _final_y(regulated_quantity(d), d, row, data, ts, u)
    y_lo, y_hi = _row_band(set, k, ts)
    return KKTRow(
        d.name, _control_family_name(d), u, u0, u_lo, u_hi, y, y_lo, y_hi, set.κ[k, ts],
    )
end

"""The rows that the KKT check covers: each free row outside a group, and each group with a free
member (on `ξ`, rails `[0, 1]`, `u0 = 0.5`)."""
function _kkt_rows(data, ts::Int)::Vector{KKTRow}
    set = data.inner_control
    out = KKTRow[]
    for k in eachindex(set.rows)
        g = set.row_group[k]
        if iszero(g)
            if (!set.pv_held[k, ts] || set.no_authority[k, ts]) && !set.pinned[k, ts]
                push!(out, _kkt_row(data, k, set.u[k, ts], set.u0[k, ts], false, ts))
            end
        elseif k == first(set.groups[g].members) &&
               (!_group_all_pv_held(set, g, ts) || set.no_authority[k, ts]) &&
               !set.group_pinned[g, ts]
            push!(out, _kkt_row(data, k, set.ξ[g, ts], 0.5, true, ts))
        end
    end
    return out
end

"""Text table of the control rows at the final state: name, family, `u`, rails, `y` and band."""
function _control_table(data, ts::Int)::String
    io = IOBuffer()
    for r in _kkt_rows(data, ts)
        println(
            io,
            "  $(r.name) ($(r.family)): u=$(r.u) rails=[$(r.u_lo), $(r.u_hi)] ",
            "y=$(r.y) band=[$(r.y_lo), $(r.y_hi)]",
        )
    end
    return String(take!(io))
end

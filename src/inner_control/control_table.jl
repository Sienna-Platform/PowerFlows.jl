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

function _kkt_row(
    data::ACPowerFlowData,
    k::Int,
    u::Float64,
    u0::Float64,
    grouped::Bool,
    ts::Int,
)
    set = data.inner_control
    d = _row_device(data.controlled_devices, set.offsets, k)
    row = set.rows[k]
    u_lo, u_hi = 0.0, 1.0
    if !grouped
        Vm = view(data.bus_magnitude, :, ts)
        u_lo, u_hi, _, _ = _effective_rails(d, row, _terminal_vm(d, row, Vm))
    end
    y = _measure(regulated_quantity(d), d, data, ts, u)
    y_lo, y_hi = _row_band(set, k, ts)
    return KKTRow(
        d.name, _control_family_name(d), u, u0, u_lo, u_hi, y, y_lo, y_hi, set.κ[k, ts],
    )
end

"""The rows that the KKT check covers: each free row outside a group, and each group with a free
member (on `ξ`, rails `[0, 1]`, `u0 = 0.5`)."""
function _kkt_rows(data::ACPowerFlowData, ts::Int)::Vector{KKTRow}
    set = data.inner_control
    out = KKTRow[]
    for k in eachindex(set.rows)
        g = set.row_group[k]
        if iszero(g)
            if set.hold[k, ts] != ROW_HELD && !set.pinned[k, ts]
                push!(out, _kkt_row(data, k, set.u[k, ts], set.u0[k, ts], false, ts))
            end
        elseif k == first(set.groups[g].members) &&
               (!_group_all_held(set, g, ts) || set.hold[k, ts] == ROW_NO_AUTHORITY) &&
               !set.group_pinned[g, ts]
            push!(out, _kkt_row(data, k, set.ξ[g, ts], 0.5, true, ts))
        end
    end
    return out
end

"""Text table of the rows and groups that the KKT check covers (`_kkt_rows`), at the present
state: name, family, `u` (`ξ` for a group), rails, `y` and band."""
function _control_table(data::ACPowerFlowData, ts::Int)::String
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

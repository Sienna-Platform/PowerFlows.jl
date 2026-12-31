"""Partitions the polar state vector's variables based on what physical quantity each 
represents. Returns a `NamedTuple`, with the 4 keys `Va`, `Vm`, `P`, and `Q`. The 4 values 
are vectors of length equal to the number of buses, with `NaN`s in the positions where that 
physical quantity is not part of the state vector for that bus. Any LCC/VSC/area tail is 
ignored. (Currently not intended for use in spots where performance is critical.)"""
function partition_state(x::Vector{Float64},
    bus_types::AbstractVector{PSY.ACBusTypes.Value},
)
    # usually, bus_types will be data.bus_type[:, time_step]
    nbuses = length(bus_types)
    if length(x) != 2 * nbuses
        @warn "partition_state: `x` carries a non-bus tail (LCC/VSC/area interchange); \
               only the leading $(2 * nbuses) bus entries are partitioned."
    end
    (Vms, Vas, Ps, Qs) = (fill(NaN, nbuses) for _ in 1:4)
    for i in 1:nbuses
        if bus_types[i] == PSY.ACBusTypes.REF
            Ps[i] = x[2 * i - 1]
            Qs[i] = x[2 * i]
        elseif bus_types[i] == PSY.ACBusTypes.PQ
            Vms[i] = x[2 * i - 1]
            Vas[i] = x[2 * i]
        elseif bus_types[i] == PSY.ACBusTypes.PV
            Qs[i] = x[2 * i - 1]
            Vas[i] = x[2 * i]
        end
    end
    return (Va = Vas, Vm = Vms, P = Ps, Q = Qs)
end

"""
Length of the shared non-bus state tail (LCC + VSC + control + area interchange), identical across
polar/rectangular/mixed formulations. The ONLY place the tail composition is defined — every
state/residual sizing site calls this.
"""
function state_tail_length(data::ACPowerFlowData, dcn::DCNetwork)
    return _state_tail_length(data, dcn, control_tail_length(data))
end

# `n_control` is the length of the control tail.
# The inner control set calls this while it is built.
function _state_tail_length(data::ACPowerFlowData, dcn::DCNetwork, n_control::Int)
    return 4 * size(data.lcc.p_set, 1) + vsc_tail_length(dcn) + n_control +
           area_tail_length(data.area_interchange)
end

"""
1-based `x`-index offset for the area-interchange tail in the polar state/residual layout:
`ΔP_a` for tail slot `tail_ix` lives at `x[area_tail_offset(data, dcn) + tail_ix]`; residual
row `r_a` at the same index.
"""
function area_tail_offset(data::ACPowerFlowData, dcn::DCNetwork)
    return control_tail_offset(data, dcn) + control_tail_length(data)
end

"""Write the control tail of `x` from column `time_step`: the held setting `u` of each inner-engine
row, or `ξ` for a group slot. Return the number of slots written."""
function _fill_control_tail!(x::Vector{Float64}, set::InnerControlSet, time_step::Int)
    n = 0
    for row in eachindex(set.rows)
        g = set.row_group[row]
        slot = set.tail_offset + set.tail_slot[row]
        if iszero(g)
            x[slot] = set.u[row, time_step]
            n += 1
        elseif row == first(set.groups[g].members)
            x[slot] = set.ξ[g, time_step]
            n += 1
        end
    end
    return n
end

"""Update state vector based on values of fields of data.

The REF/PV power slots hold the *net* injection `P_gen - P_load_total`, where
`P_load_total` includes the constant-current and constant-impedance ZIP terms evaluated at
the bus's current voltage magnitude (see [`get_bus_active_power_total_withdrawals`](@ref)) —
matching how `ACPowerFlowResidual` forms `P_net`/`Q_net`. The REF active power slot also
includes the fixed power of the DC lines. Inverse of [`update_data!`](@ref).

The values come from `time_step`. The layout of `x` follows the bus types of `layout_time_step`,
which is the time step that the solve uses.
"""
function update_state!(x::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int64,
    layout_time_step::Int64 = time_step,
)
    # I really only need access to 3 classes of fields of data:
    # bus types, bus power contributions [inj/widthdrawal], and bus voltages
    dcn = get_dc_network(data)
    @assert length(x) ==
            2 * size(data.bus_type, 1) + state_tail_length(data, dcn)
    state_variable_count = 1
    for (ix, b) in enumerate(view(data.bus_type, :, layout_time_step))
        if b == PSY.ACBusTypes.REF
            x[state_variable_count] =
                data.bus_active_power_injections[ix, time_step] -
                get_bus_active_power_total_withdrawals(data, ix, time_step) +
                get_bus_total_hvdc_power(data, ix, time_step)
            x[state_variable_count + 1] =
                data.bus_reactive_power_injections[ix, time_step] -
                get_bus_reactive_power_total_withdrawals(data, ix, time_step)
            state_variable_count += 2
        elseif b == PSY.ACBusTypes.PV
            x[state_variable_count] =
                data.bus_reactive_power_injections[ix, time_step] -
                get_bus_reactive_power_total_withdrawals(data, ix, time_step)
            x[state_variable_count + 1] = data.bus_angles[ix, time_step]
            state_variable_count += 2
        elseif b == PSY.ACBusTypes.PQ
            x[state_variable_count] = data.bus_magnitude[ix, time_step]
            x[state_variable_count + 1] = data.bus_angles[ix, time_step]
            state_variable_count += 2
        else
            throw(ArgumentError("$b not recognized as a bustype"))
        end
    end
    @assert state_variable_count - 1 == size(data.bus_type, 1) * 2
    for i in axes(data.lcc.p_set, 1)
        x[state_variable_count] = data.lcc.rectifier.tap[i, time_step]
        x[state_variable_count + 1] = data.lcc.inverter.tap[i, time_step]
        x[state_variable_count + 2] = data.lcc.rectifier.thyristor_angle[i, time_step]
        x[state_variable_count + 3] = data.lcc.inverter.thyristor_angle[i, time_step]
        state_variable_count += 4
    end
    # VSC tail: per converter (P_c, Q_c), then per DC node V_dc. Mirrors `_read_vsc_state!`.
    nconv = n_vsc_converters(dcn)
    for c in 1:nconv
        x[state_variable_count] = dcn.p_c[c, time_step]
        x[state_variable_count + 1] = dcn.q_c[c, time_step]
        state_variable_count += 2
    end
    for k in 1:n_dc_nodes(dcn)
        x[state_variable_count] = dcn.node_vdc[k, time_step]
        state_variable_count += 1
    end
    state_variable_count += _fill_control_tail!(x, data.inner_control, time_step)
    # Area-interchange tail (ΔP_a): mirrored on `delta_p` every residual evaluation and
    # read back here (time-step indexed, like the LCC/VSC tails above) so a warm re-solve
    # resumes from the converged ΔP_a instead of resetting to 0.
    for tail_ix in 1:n_controlled_areas(data.area_interchange)
        x[state_variable_count] = data.area_interchange.delta_p[tail_ix, time_step]
        state_variable_count += 1
    end
    @assert state_variable_count - 1 == length(x)
end

"""Update the fields of data based on the values of the state vector.

At REF/PV buses the bus injections are recovered by adding back the total withdrawals,
including the constant-current and constant-impedance ZIP terms at the bus's voltage
magnitude. At a REF bus, the fixed power of the DC lines is subtracted. PQ magnitudes are
written before they are read for any ZIP term, because a bus's ZIP withdrawal depends only on
its own magnitude and REF/PV magnitudes are fixed setpoints.
Inverse of [`update_state!`](@ref).
"""
function update_data!(data::ACPowerFlowData,
    x::Vector{Float64},
    time_step::Int64,
)
    # same as above. I really only need access to 3 classes of fields of data:
    # bus types, bus power contributions [inj/widthdrawal], and bus voltage [angle/mag]
    if state_tail_length(data, get_dc_network(data)) > 0
        @warn "update_data!: the LCC/VSC/area-interchange tail of `x` is not written back \
               to `data`; those fields keep their previous values."
    end
    bus_types = view(data.bus_type, :, time_step)
    for (ix, bt) in enumerate(bus_types)
        # PERF: try indexing outside of the call and passing references, instead of indexing
        #       inside the call and passing index + vectors.
        # 3 case if-else with Val(constant) is faster than 1 case with Val(bt)
        if bt == PSY.ACBusTypes.REF
            _set_state_variables_at_bus(ix, x, data, time_step, Val(PSY.ACBusTypes.REF))
        elseif bt == PSY.ACBusTypes.PV
            _set_state_variables_at_bus(ix, x, data, time_step, Val(PSY.ACBusTypes.PV))
        elseif bt == PSY.ACBusTypes.PQ
            _set_state_variables_at_bus(ix, x, data, time_step, Val(PSY.ACBusTypes.PQ))
        end
    end
end

# dispatching on Val for performance reasons.
function _set_state_variables_at_bus(
    ix::Int,
    StateVector::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int64,
    ::Val{PSY.ACBusTypes.REF})
    # When bustype == REFERENCE PSY.Bus, state variables are Active and Reactive Power Generated
    data.bus_active_power_injections[ix, time_step] =
        StateVector[2 * ix - 1] +
        get_bus_active_power_total_withdrawals(data, ix, time_step) -
        get_bus_total_hvdc_power(data, ix, time_step)
    data.bus_reactive_power_injections[ix, time_step] =
        StateVector[2 * ix] +
        get_bus_reactive_power_total_withdrawals(data, ix, time_step)
end

function _set_state_variables_at_bus(
    ix::Int,
    StateVector::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int64,
    ::Val{PSY.ACBusTypes.PV})
    # When bustype == PV PSY.Bus, state variables are Reactive Power Generated and Voltage Angle
    data.bus_reactive_power_injections[ix, time_step] =
        StateVector[2 * ix - 1] +
        get_bus_reactive_power_total_withdrawals(data, ix, time_step)
    data.bus_angles[ix, time_step] = StateVector[2 * ix]
end

function _set_state_variables_at_bus(
    ix::Int,
    x::Vector{Float64},
    data::ACPowerFlowData,
    time_step::Int64,
    ::Val{PSY.ACBusTypes.PQ})
    # When bustype == PQ PSY.Bus, state variables are Voltage Magnitude and Voltage Angle
    data.bus_magnitude[ix, time_step] = x[2 * ix - 1]
    data.bus_angles[ix, time_step] = x[2 * ix]
end

# could dispatch on val, and/or combine with update_data!.
"""Update `P_net` and `Q_net` based on the values of the state vector."""
function update_net_power!(P_net::Vector{Float64},
    Q_net::Vector{Float64},
    x::Vector{Float64},
    bus_types::AbstractVector{PSY.ACBusTypes.Value},
)
    # usually, bus_types will be data.bus_type[:, time_step]
    for (ix, bt) in enumerate(bus_types)
        if bt == PSY.ACBusTypes.REF
            P_net[ix] = x[2 * ix - 1]
            Q_net[ix] = x[2 * ix]
        elseif bt == PSY.ACBusTypes.PV
            Q_net[ix] = x[2 * ix - 1]
        end
    end
    return
end

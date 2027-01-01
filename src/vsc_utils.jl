# Lowering of PSY DC components into a `DCNetwork`, plus the converter physics kernels.
#
# I0 implements the isolated-2-node lowering of `TwoTerminalVSCLine` (point-to-point VSC). The
# multi-terminal lowering (`InterconnectingConverter`/`DCBus`/`TModelHVDCLine`) is added in M2 and
# produces the same `DCNetwork`, so all downstream residual/Jacobian kernels are written once.

# Extract `(a, b, c)` from a converter-loss curve so `P_loss = a + b·I_c + c·I_c²`. Linear curves
# have `c = 0`. Dispatch on the function-data type — no `isa` branching.
function _loss_coefficients(curve::PSY.LinearCurve)
    fd = PSY.get_function_data(curve)
    return (PSY.get_constant_term(fd), PSY.get_proportional_term(fd), 0.0)
end

function _loss_coefficients(curve::PSY.QuadraticCurve)
    fd = PSY.get_function_data(curve)
    return (
        PSY.get_constant_term(fd),
        PSY.get_proportional_term(fd),
        PSY.get_quadratic_term(fd),
    )
end

function _loss_coefficients(curve::PSY.LossCurve)
    return _loss_coefficients(PSY.get_value_curve(curve))
end

# Map the PSY per-terminal DC-side / AC-side control enums to a `DCNetwork` control mode.
function _vsc_control_mode(dc_control, ac_control)
    if dc_control == PSY.VSCDCControlModes.DC_VOLTAGE_DROOP
        return ControlPVdcDroop
    end
    is_dc_voltage = dc_control == PSY.VSCDCControlModes.DC_VOLTAGE
    is_ac_voltage = ac_control == PSY.VSCACControlModes.AC_VOLTAGE
    if is_dc_voltage && is_ac_voltage
        return ControlVdcQ
    elseif is_dc_voltage
        return ControlVdc
    elseif is_ac_voltage
        return ControlPVac
    end
    return ControlPQ
end

# Point-to-point VSC lines eligible for joint AC↔DC modeling: both AC endpoints survive network
# reduction, and the DC link has nonzero conductance. A `g == 0` line is an open DC link, which
# makes `_build_G_dc` singular (no DC path for a DC-power setpoint) and the joint solve infeasible;
# such a line is excluded with a warning and left out of the AC solve (as before VSC support).
function _available_vsc_lines(sys::PSY.System, removed_buses::Set{Int})
    endpoints_kept =
        l ->
            PSY.get_number(PSY.get_from(PSY.get_arc(l))) ∉ removed_buses &&
                PSY.get_number(PSY.get_to(PSY.get_arc(l))) ∉ removed_buses
    lines =
        collect(PSY.get_available_components(endpoints_kept, PSY.TwoTerminalVSCLine, sys))
    for line in lines
        if iszero(PSY.get_g(line))
            @warn "VSC line $(PSY.get_name(line)) has zero DC conductance (g = 0), an open DC " *
                  "link that cannot be solved as a joint AC-DC model; it is ignored in the AC " *
                  "power flow. Set a nonzero `g` to model it jointly."
        end
    end
    return filter(line -> !iszero(PSY.get_g(line)), lines)
end

_has_dc_conductance(line::PSY.TwoTerminalVSCLine) = !iszero(PSY.get_g(line))

# The VSC / MTDC converters whose AC buses network reduction must keep. Passed to PNM as
# `irreducible_components`, which keeps the arc buses of a VSC line and the bus of an interconnecting
# converter — a reduced-away terminal would silently drop that converter from the joint AC↔DC
# model. Skips `g == 0` VSC lines (not modeled jointly).
function _dc_converter_selector()
    return PSY.make_selector(
        PSY.make_selector(_has_dc_conductance, PSY.TwoTerminalVSCLine),
        PSY.make_selector(PSY.InterconnectingConverter),
    )
end

# Union-find connected components over DC branches; validate each connected DC subnet has at least
# one slack node (or is wholly droop-controlled). Fails fast naming the offending subnet.
function _validate_dc_slacks(dcn::DCNetwork)
    nn = n_dc_nodes(dcn)
    iszero(nn) && return
    parent = collect(1:nn)
    function find(i)
        while parent[i] != i
            parent[i] = parent[parent[i]]
            i = parent[i]
        end
        return i
    end
    for b in 1:n_dc_branches(dcn)
        parent[find(dcn.branch_from[b])] = find(dcn.branch_to[b])
    end
    node_has_droop = falses(nn)
    for c in 1:n_vsc_converters(dcn)
        dcn.converter_mode[c] == ControlPVdcDroop &&
            (node_has_droop[dcn.converter_dc_node_ix[c]] = true)
    end
    comps = Dict{Int, Bool}()  # root → anchored?
    for k in 1:nn
        r = find(k)
        anchored = get(comps, r, false) || dcn.node_is_slack[k] || node_has_droop[k]
        comps[r] = anchored
    end
    for (r, anchored) in comps
        if !anchored
            members = [dcn.node_number[k] for k in 1:nn if find(k) == r]
            error(
                "DC subnet containing DC node(s) $(members) has no V_dc-controlling (slack) or " *
                "droop converter; the DC voltages are undetermined. Set one converter to DC-voltage " *
                "control or droop.",
            )
        end
    end
    return
end

# How far a converter's AC-voltage target may sit from a regulated bus's setpoint and still count
# as the same target.
const VSC_VAC_SETPOINT_TOLERANCE = 1e-6

# The same DC-side control with the AC side switched from |V_ac| to Q_c.
function _reactive_power_mode(m::VSCControlMode)
    if m == ControlPVac
        return ControlPQ
    elseif m == ControlVdcQ
        return ControlVdc
    end
    return m
end

# The control mode at time step `t`: a converter held at a Q limit does not control |V_ac|.
function _converter_mode(dcn::DCNetwork, c::Int, t::Int)
    mode = dcn.converter_mode[c]
    if iszero(dcn.q_limit_side[c, t])
        return mode
    end
    return _reactive_power_mode(mode)
end

function _converter_q_target(dcn::DCNetwork, c::Int, t::Int)
    side = dcn.q_limit_side[c, t]
    if side > 0
        return dcn.q_max[c]
    elseif side < 0
        return dcn.q_min[c]
    end
    return dcn.q_set[c, t]
end

# An AC-voltage-controlling converter (ControlPVac/ControlVdcQ) pins |V_ac| at its bus. At a PV/REF
# bus the magnitude is already regulated, so the pin row would be constant in the state (a singular
# Jacobian). When the converter's target equals the bus setpoint in the data at construction,
# lowering demotes the converter to its reactive-power mode: Q stays at its setpoint and the bus's
# generators supply the rest. A different target is an infeasible conflict and errors. Two
# AC-voltage converters on one PQ bus duplicate the pin row, which is the same singularity.
# Lowering fails fast and names the bus. Later writes to `bus_magnitude` are not re-checked.
function _resolve_vsc_ac_controls!(
    dcn::DCNetwork,
    bus_types::AbstractVector,
    bus_magnitude::AbstractMatrix{Float64},
)
    vac_pinned = Set{Int}()
    demoted = String[]
    for c in 1:n_vsc_converters(dcn)
        controls_ac_voltage(dcn.converter_mode[c]) || continue
        ix = dcn.converter_ac_bus_ix[c]
        number = dcn.converter_ac_bus_number[c]
        if bus_types[ix] != PSY.ACBusTypes.PQ
            for t in axes(bus_magnitude, 2)
                v_bus = bus_magnitude[ix, t]
                v_conv = dcn.vac_set[c, t]
                if abs(v_conv - v_bus) > VSC_VAC_SETPOINT_TOLERANCE
                    error(
                        "A VSC converter at bus $(number) ($(bus_types[ix])) uses AC-voltage " *
                        "control with setpoint $(v_conv) p.u., but the bus already regulates " *
                        "its magnitude at $(v_bus) p.u. (time step $(t)). Make the setpoints " *
                        "equal, or use reactive-power control for this converter.",
                    )
                end
            end
            dcn.converter_mode[c] = _reactive_power_mode(dcn.converter_mode[c])
            push!(
                demoted,
                "$(dcn.converter_name[c]) (bus $(number), Q = $(dcn.q_set[c, 1]) p.u.)",
            )
            continue
        end
        if ix in vac_pinned
            error(
                "Two VSC converters both use AC-voltage control at bus $(number); duplicate " *
                "|V_ac| pins make the Jacobian singular (or the setpoints infeasible). Use " *
                "reactive-power control for one of them.",
            )
        end
        push!(vac_pinned, ix)
    end
    if !isempty(demoted)
        @warn "VSC converters use AC-voltage control at a PV or REF bus: " *
              "$(join(demoted, ", ")). The bus already holds its voltage, so each converter " *
              "holds this Q and the generators supply the rest. If the generators reach " *
              "their reactive limits, the bus does not hold its voltage."
    end
    return
end

# Two InterconnectingConverters on the same AC bus would both contend for control of that bus's
# voltage/injection with no defined arbitration — a conflict we can't resolve. ICs may share a DC
# bus (a normal MTDC topology), but not an AC bus. Fail fast at lowering, naming the bus.
function _validate_ic_ac_buses(sys::PSY.System, removed_buses::Set{Int})
    seen = Set{Int}()
    for ic in PSY.get_available_components(PSY.InterconnectingConverter, sys)
        bus_number = PSY.get_number(PSY.get_bus(ic))
        bus_number in removed_buses && continue
        if bus_number in seen
            error(
                "Multiple InterconnectingConverters share AC bus $(bus_number); parallel " *
                "converters on one AC bus would contend for control of the bus voltage, which is " *
                "not supported. Place each converter on its own AC bus (converters may still " *
                "share a DC bus).",
            )
        end
        push!(seen, bus_number)
    end
    return
end

# The limit that Q of converter `c` exceeds, as in `DCNetwork.q_limit_side`.
function _exceeded_q_limit(dcn::DCNetwork, c::Int, t::Int)
    if dcn.q_c[c, t] > dcn.q_max[c] + BOUNDS_TOLERANCE
        return Int8(1)
    elseif dcn.q_c[c, t] < dcn.q_min[c] - BOUNDS_TOLERANCE
        return Int8(-1)
    end
    return Int8(0)
end

# The converter form of `_should_return_to_pv`.
function _should_return_to_ac_voltage(data::ACPowerFlowData, c::Int, t::Int)
    dcn = get_dc_network(data)
    dcn.q_max[c] - dcn.q_min[c] > 2 * BOUNDS_TOLERANCE || return false
    side = dcn.q_limit_side[c, t]
    excess = data.bus_magnitude[dcn.converter_ac_bus_ix[c], t] - dcn.vac_set[c, t]
    return side * excess > BOUNDS_TOLERANCE
end

function _return_to_ac_voltage!(data::ACPowerFlowData, c::Int, t::Int)
    dcn = get_dc_network(data)
    dcn.q_limit_side[c, t] = 0
    data.bus_magnitude[dcn.converter_ac_bus_ix[c], t] = dcn.vac_set[c, t]
    return
end

# The converter part of `_apply_q_limits!`. Only one converter controls the voltage of a bus,
# and only at a PQ bus, so `returns` has one count per bus for generators and converters.
function _apply_converter_q_limits!(
    data::ACPowerFlowData,
    t::Int,
    allow_return::Bool,
    returns::Vector{Int},
)
    dcn = get_dc_network(data)
    within_limits = true
    for c in 1:n_vsc_converters(dcn)
        ix = dcn.converter_ac_bus_ix[c]
        if controls_ac_voltage(_converter_mode(dcn, c, t))
            side = _exceeded_q_limit(dcn, c, t)
            if !iszero(side)
                within_limits = false
                dcn.q_limit_side[c, t] = side
                dcn.q_c[c, t] = _converter_q_target(dcn, c, t)
            end
        elseif allow_return && returns[ix] < MAX_Q_LIMIT_RETURNS &&
               _should_return_to_ac_voltage(data, c, t)
            within_limits = false
            returns[ix] += 1
            _return_to_ac_voltage!(data, c, t)
        end
    end
    return within_limits
end

# The solver enforces only the Q limits of the converters that control an AC voltage, and only with
# `check_reactive_power_limits`. Warn one time per time step about the limits that the solution
# violates. Return `true` when a limit is violated.
function _warn_vsc_limit_violations(data::ACPowerFlowData, time_step::Int64)::Bool
    dcn = get_dc_network(data)
    if !has_dc_network(dcn)
        return false
    end
    violations = String[]
    for c in 1:n_vsc_converters(dcn)
        bus = dcn.converter_ac_bus_number[c]
        P = dcn.p_c[c, time_step]
        Q = dcn.q_c[c, time_step]
        _push_vsc_range_violation!(violations, bus, "Q", Q, dcn.q_min[c], dcn.q_max[c])
        _push_vsc_range_violation!(violations, bus, "P", P, dcn.p_min[c], dcn.p_max[c])
        S = sqrt(P^2 + Q^2)
        if S > dcn.s_max[c] + BOUNDS_TOLERANCE
            push!(
                violations,
                "converter at bus $bus: S = $S exceeds s_max = $(dcn.s_max[c])",
            )
        end
    end
    if !isempty(violations)
        @warn(
            "Converter capability limit violations at time step $time_step " *
            "(the solve did not enforce these limits):\n" *
            join(violations, "\n")
        )
    end
    return !isempty(violations)
end

function _push_vsc_range_violation!(
    violations::Vector{String},
    bus::Int,
    quantity::String,
    value::Float64,
    lo::Float64,
    hi::Float64,
)
    if value < lo - BOUNDS_TOLERANCE || value > hi + BOUNDS_TOLERANCE
        push!(violations, "converter at bus $bus: $quantity = $value outside [$lo, $hi]")
    end
    return
end

# Build the dense DC nodal conductance matrix from the branch list.
function _build_G_dc(n_node::Int, branch_from::Vector{Int}, branch_to::Vector{Int},
    branch_g::Vector{Float64})
    G = zeros(Float64, n_node, n_node)
    for b in eachindex(branch_from)
        f = branch_from[b]
        t = branch_to[b]
        g = branch_g[b]
        G[f, f] += g
        G[t, t] += g
        G[f, t] -= g
        G[t, f] -= g
    end
    return G
end

"""
    initialize_DCNetwork!(data, sys, bus_lookup, reverse_bus_search_map, removed_buses)

Scan `sys` for DC components, lower them into a single [`DCNetwork`](@ref), and store it on `data`.
Handles point-to-point `TwoTerminalVSCLine` (each → 2 converters + 2 DC nodes + 1 DC branch). A
system with no DC components leaves the empty `DCNetwork()` placeholder in place. The joint AC↔DC
tail model is AC-only; for DC power flow the VSC stays a fixed-power injection (see
`lcc_vsc_fixed_injections!`), so this is a no-op on non-AC data.
"""
function initialize_DCNetwork!(
    ::PowerFlowData,
    ::PSY.System,
    ::Dict{Int, Int},
    ::Dict{Int, Int},
    ::Set{Int},
)
    return
end

# Reactive-power limits: `InterconnectingConverter` carries them as `Union{Nothing, MinMax}`.
_q_limits(x) = (x.min, x.max)
_q_limits(::Nothing) = (-Inf, Inf)

# (0.0, 0.0) is the "unspecified" default of `TwoTerminalVSCLine`, not a real range.
function _line_q_limits(x::NamedTuple)
    if iszero(x.min) && iszero(x.max)
        return (min = -Inf, max = Inf)
    end
    return x
end

# Mutable accumulator for the converters/nodes/branches discovered while scanning the system.
# Setpoints are scalar (time-invariant) here and expanded to (n_conv, n_time) matrices at the end.
Base.@kwdef struct _DCNetworkBuilder
    ac_bus_ix::Vector{Int} = Int[]
    dc_node_ix::Vector{Int} = Int[]
    mode::Vector{VSCControlMode} = VSCControlMode[]
    ac_bus_number::Vector{Int} = Int[]
    name::Vector{String} = String[]
    loss_a::Vector{Float64} = Float64[]
    loss_b::Vector{Float64} = Float64[]
    loss_c::Vector{Float64} = Float64[]
    s_max::Vector{Float64} = Float64[]
    q_min::Vector{Float64} = Float64[]
    q_max::Vector{Float64} = Float64[]
    p_min::Vector{Float64} = Float64[]
    p_max::Vector{Float64} = Float64[]
    droop_k::Vector{Float64} = Float64[]
    p_set::Vector{Float64} = Float64[]
    q_set::Vector{Float64} = Float64[]
    vac_set::Vector{Float64} = Float64[]
    vdc_set::Vector{Float64} = Float64[]
    node_is_slack::Vector{Bool} = Bool[]
    node_number::Vector{Int} = Int[]
    branch_from::Vector{Int} = Int[]
    branch_to::Vector{Int} = Int[]
    branch_g::Vector{Float64} = Float64[]
    dc_node_of_number::Dict{Int, Int} = Dict{Int, Int}()
end

function _new_dc_node!(b::_DCNetworkBuilder, number::Int)
    push!(b.node_is_slack, false)
    push!(b.node_number, number)
    return length(b.node_is_slack)
end

# Get (or register) the DC node index for a `DCBus`, keyed by its number so shared buses merge.
function _dc_node!(b::_DCNetworkBuilder, dc_bus)
    number = PSY.get_number(dc_bus)
    return get!(b.dc_node_of_number, number) do
        _new_dc_node!(b, number)
    end
end

# Append one converter; splits the overloaded `dc_set` into `vdc_set`/`p_set` by mode and marks its
# DC node a slack when it pins V_dc.
function _push_converter!(
    b::_DCNetworkBuilder,
    name::String,
    ac_bus_ix::Int,
    ac_bus_number::Int,
    dc_node_ix::Int,
    dc_control,
    ac_control,
    droop::Float64,
    loss_curve::PSY.LossCurve,
    s_max::Float64,
    p_lim,
    q_lim,
    dc_set::Float64,
    ac_set::Float64,
    q_set::Float64,
)
    mode = _vsc_control_mode(dc_control, ac_control)
    if mode == ControlPVdcDroop && ac_control == PSY.VSCACControlModes.AC_VOLTAGE
        @warn "DC_VOLTAGE_DROOP with AC_VOLTAGE control is not supported; the AC side of " *
              "converter $(name) is treated as reactive-power control (Q pinned at its " *
              "setpoint)."
    end
    # A V_dc target ≤ 0 makes the DC-KCL term P_dc/V_dc non-finite at the seed.
    if uses_vdc_setpoint(mode) && !(dc_set > 0.0)
        error(
            "VSC converter $(name) controls its DC voltage ($(mode)) but its dc_voltage_setpoint is " *
            "$(dc_set); a DC-voltage setpoint must be > 0 p.u.",
        )
    end
    push!(b.ac_bus_ix, ac_bus_ix)
    push!(b.dc_node_ix, dc_node_ix)
    push!(b.mode, mode)
    push!(b.ac_bus_number, ac_bus_number)
    push!(b.name, name)
    (la, lb, lc) = _loss_coefficients(loss_curve)
    push!(b.loss_a, la)
    push!(b.loss_b, lb)
    push!(b.loss_c, lc)
    push!(b.s_max, s_max)
    push!(b.p_min, p_lim.min)
    push!(b.p_max, p_lim.max)
    (qmin, qmax) = _q_limits(q_lim)
    push!(b.q_min, qmin)
    push!(b.q_max, qmax)
    push!(b.droop_k, droop)
    push!(b.q_set, q_set)
    push!(b.vac_set, ac_set)
    if uses_vdc_setpoint(mode)
        push!(b.vdc_set, dc_set)
        push!(b.p_set, 0.0)
    else
        push!(b.vdc_set, 1.0)
        push!(b.p_set, dc_set)
    end
    fixes_dc_voltage(mode) && (b.node_is_slack[dc_node_ix] = true)
    return length(b.ac_bus_ix)
end

# A converter has no active-power band of its own: its MVA rating bounds P in both directions.
_symmetric_limits(rating::Float64) = (min = -rating, max = rating)

_vsc_start_setpoint(setpoint::Float64, ::NamedTuple) = setpoint
_vsc_start_setpoint(::Nothing, limits::NamedTuple) = clamp(0.0, limits.min, limits.max)

# `dc_set` of `_push_converter!`: the DC voltage target (per unit) when the mode holds V_dc, else
# the DC power order (system per unit).
function _vsc_dc_set_from(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_from(line), PSY.get_ac_control_from(line))
    if uses_vdc_setpoint(mode)
        return _required_setpoint(
            PSY.get_dc_voltage_setpoint_from(line), line, :dc_voltage_setpoint_from,
        )
    end
    return _required_setpoint(
        PSY.get_dc_power_setpoint_from(line, u"SU"), line, :dc_power_setpoint_from,
    )
end

function _vsc_dc_set_to(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_to(line), PSY.get_ac_control_to(line))
    if uses_vdc_setpoint(mode)
        return _required_setpoint(
            PSY.get_dc_voltage_setpoint_to(line), line, :dc_voltage_setpoint_to,
        )
    end
    return _required_setpoint(
        PSY.get_dc_power_setpoint_to(line, u"SU"), line, :dc_power_setpoint_to,
    )
end

# `q_set` of `_push_converter!`. Where the mode holds |V_ac|, Q is a state and the setpoint is
# only its start value, which `_start_dc_network!` clamps. `_resolve_vsc_ac_controls!` can change
# that mode later. In every other mode the second row is `Q_c - Q_set`, a target. A
# power-factor target has no fixed Q, except at unity, where Q is zero at any P.
function _vsc_q_set(
    line::PSY.Component,
    mode::VSCControlMode,
    ac_control::PSY.VSCACControlModes.Value,
    power_factor::Union{Nothing, Float64},
    setpoint,
    limits::NamedTuple,
    field::Symbol,
)
    if controls_ac_voltage(mode)
        return _vsc_start_setpoint(setpoint, limits)
    end
    if ac_control == PSY.VSCACControlModes.AC_POWER_FACTOR && isnothing(setpoint)
        return _power_factor_q_set(line, power_factor)
    end
    return _required_setpoint(setpoint, line, field)
end

function _power_factor_q_set(
    line::PSY.Component,
    power_factor::Union{Nothing, Float64},
)
    if power_factor == 1.0
        return 0.0
    end
    throw(
        ArgumentError(
            "$(_device_label(line)) has a converter with ac_control AC_POWER_FACTOR and " *
            "power factor $power_factor. The AC power flow models this mode only at power " *
            "factor 1.0. Set a reactive power setpoint for the converter, or use " *
            "AC_REACTIVE_POWER or AC_VOLTAGE.",
        ),
    )
end

function _vsc_q_set_from(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_from(line), PSY.get_ac_control_from(line))
    return _vsc_q_set(
        line, mode,
        PSY.get_ac_control_from(line),
        PSY.get_power_factor_setpoint_from(line),
        PSY.get_reactive_power_setpoint_from(line, u"SU"),
        _line_q_limits(PSY.get_reactive_power_limits_from(line, u"SU")),
        :reactive_power_setpoint_from,
    )
end

function _vsc_q_set_to(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_to(line), PSY.get_ac_control_to(line))
    return _vsc_q_set(
        line, mode,
        PSY.get_ac_control_to(line),
        PSY.get_power_factor_setpoint_to(line),
        PSY.get_reactive_power_setpoint_to(line, u"SU"),
        _line_q_limits(PSY.get_reactive_power_limits_to(line, u"SU")),
        :reactive_power_setpoint_to,
    )
end

# Remote regulation has no model: the converter holds its own bus `own` at the setpoint of its
# regulated bus.
_vsc_voltage_target(device::PSY.Component, own::PSY.ACBus, ::Nothing) =
    _regulated_voltage_target(device, own)

function _vsc_voltage_target(device::PSY.Component, own::PSY.ACBus, remote::PSY.ACBus)
    if PSY.get_number(remote) != PSY.get_number(own)
        @warn "$(_device_label(device)) regulates the voltage of the remote bus \
            $(PSY.get_number(remote)). PowerFlows does not model this: the converter holds its own \
            bus $(PSY.get_number(own)) at the voltage setpoint of the remote bus. Remove the \
            remote bus to regulate bus $(PSY.get_number(own)) at its own setpoint." maxlog =
            PF_MAX_LOG
    end
    return _regulated_voltage_target(device, remote)
end

# `ac_set` of `_push_converter!`: the AC voltage target (per unit) when the mode holds |V_ac|. The
# other modes never read it.
function _vsc_ac_set_from(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_from(line), PSY.get_ac_control_from(line))
    if controls_ac_voltage(mode)
        return _vsc_voltage_target(
            line,
            PSY.get_from(PSY.get_arc(line)), PSY.get_remote_regulated_bus_from(line),
        )
    end
    return 1.0
end

function _vsc_ac_set_to(line::PSY.TwoTerminalVSCLine)
    mode = _vsc_control_mode(PSY.get_dc_control_to(line), PSY.get_ac_control_to(line))
    if controls_ac_voltage(mode)
        return _vsc_voltage_target(
            line, PSY.get_to(PSY.get_arc(line)), PSY.get_remote_regulated_bus_to(line),
        )
    end
    return 1.0
end

# An `InterconnectingConverter` takes its DC voltage target from the `voltage_setpoint` of its DC
# bus; the solver works per unit of the DC bus base voltage. The AC target is the regulated bus
# `voltage_setpoint`, already per unit.
function _converter_dc_set(ic::PSY.InterconnectingConverter)
    mode = _vsc_control_mode(PSY.get_dc_control(ic), PSY.get_ac_control(ic))
    if uses_vdc_setpoint(mode)
        dc_bus = PSY.get_dc_bus(ic)
        return _required_setpoint(
            PSY.get_voltage_setpoint(dc_bus, u"CU"), dc_bus, :voltage_setpoint,
        )
    end
    return _required_setpoint(PSY.get_dc_power_setpoint(ic, u"SU"), ic, :dc_power_setpoint)
end

function _converter_ac_set(ic::PSY.InterconnectingConverter)
    mode = _vsc_control_mode(PSY.get_dc_control(ic), PSY.get_ac_control(ic))
    if controls_ac_voltage(mode)
        return _vsc_voltage_target(
            ic, PSY.get_bus(ic), PSY.get_remote_regulated_bus(ic),
        )
    end
    return 1.0
end

# `q_set` of an `InterconnectingConverter`, with the rules of a VSC line terminal. A reactive power
# control without a setpoint holds the value nearest to 0 inside the limits, and goes into `unset`.
function _converter_q_set!(unset::Vector{String}, ic::PSY.InterconnectingConverter)
    ac_control = PSY.get_ac_control(ic)
    mode = _vsc_control_mode(PSY.get_dc_control(ic), ac_control)
    setpoint = PSY.get_reactive_power_setpoint(ic, u"SU")
    (lo, hi) = _q_limits(PSY.get_reactive_power_limits(ic, u"SU"))
    if isnothing(setpoint) && !controls_ac_voltage(mode) &&
       ac_control != PSY.VSCACControlModes.AC_POWER_FACTOR
        push!(unset, PSY.get_name(ic))
        return clamp(0.0, lo, hi)
    end
    return _vsc_q_set(
        ic, mode, ac_control, PSY.get_power_factor_setpoint(ic), setpoint,
        (min = lo, max = hi), :reactive_power_setpoint,
    )
end

# Lower point-to-point `TwoTerminalVSCLine`: 2 implicit DC nodes + 2 converters + 1 DC branch.
function _lower_vsc_lines!(
    b::_DCNetworkBuilder,
    lines,
    bus_lookup,
    reverse_bus_search_map,
    sys_base::Float64,
)
    for line in lines
        arc = PSY.get_arc(line)
        from_number = PSY.get_number(PSY.get_from(arc))
        to_number = PSY.get_number(PSY.get_to(arc))
        from_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, from_number)
        to_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, to_number)
        nf = _new_dc_node!(b, -1)
        nt = _new_dc_node!(b, -1)
        _push_converter!(
            b, "$(PSY.get_name(line)) (from)", from_ix, from_number, nf,
            PSY.get_dc_control_from(line), PSY.get_ac_control_from(line),
            _droop_pu(
                PSY.get_dc_voltage_droop_from(line), PSY.get_rated_dc_voltage(line),
                sys_base, line,
            ),
            IS.convert_power_units(
                line,
                _vsc_power_axis_loss(line, PSY.get_converter_loss_from(line)),
                u"SU",
            ),
            PSY.get_rating_from(line, u"SU"),
            _symmetric_limits(PSY.get_rating_from(line, u"SU")),
            _line_q_limits(PSY.get_reactive_power_limits_from(line, u"SU")),
            _vsc_dc_set_from(line),
            _vsc_ac_set_from(line),
            _vsc_q_set_from(line),
        )
        _push_converter!(
            b, "$(PSY.get_name(line)) (to)", to_ix, to_number, nt,
            PSY.get_dc_control_to(line), PSY.get_ac_control_to(line),
            _droop_pu(
                PSY.get_dc_voltage_droop_to(line), PSY.get_rated_dc_voltage(line),
                sys_base, line,
            ),
            IS.convert_power_units(
                line,
                _vsc_power_axis_loss(line, PSY.get_converter_loss_to(line)),
                u"SU",
            ),
            PSY.get_rating_to(line, u"SU"),
            _symmetric_limits(PSY.get_rating_to(line, u"SU")),
            _line_q_limits(PSY.get_reactive_power_limits_to(line, u"SU")),
            _vsc_dc_set_to(line),
            _vsc_ac_set_to(line),
            _vsc_q_set_to(line),
        )
        push!(b.branch_from, nf)
        push!(b.branch_to, nt)
        push!(b.branch_g, _vsc_branch_g_pu(line, sys_base))
    end
    return
end

# PowerSystems stores the DC-voltage droop gain in kV/MW; the droop row
# `(V_dc - V_set) - k * P_c` works per unit of the DC voltage base and the system base.
function _droop_pu(k_kv_per_mw::Float64, v_dc_kv, sys_base::Float64, device)
    iszero(k_kv_per_mw) && return 0.0
    if isnothing(v_dc_kv) || !(v_dc_kv > 0.0)
        throw(
            ArgumentError(
                "$(typeof(device)) $(PSY.get_name(device)) has a DC-voltage droop of " *
                "$(k_kv_per_mw) kV/MW but no DC base voltage to convert it to per unit.",
            ),
        )
    end
    return k_kv_per_mw * sys_base / v_dc_kv
end

# PowerSystems stores DC-line impedances in natural units (siemens, ohms). The DC network works
# per unit on the system base and the line's DC voltage base, so the impedance base is
# `V_dc^2 / sys_base` (kV^2 / MVA = ohm).
function _vsc_branch_g_pu(line::PSY.TwoTerminalVSCLine, sys_base::Float64)
    g_siemens = PSY.get_g(line)
    iszero(g_siemens) && return 0.0
    v_dc_kv = PSY.get_rated_dc_voltage(line)
    if !(v_dc_kv > 0.0)
        throw(
            ArgumentError(
                "TwoTerminalVSCLine $(PSY.get_name(line)) has a DC conductance of " *
                "$(g_siemens) S but no rated_dc_voltage to convert it to per unit.",
            ),
        )
    end
    return g_siemens * v_dc_kv^2 / sys_base
end

# A zero-resistance line is a hard short; it gets a large per-unit conductance instead.
function _tmodel_branch_g_pu(dcline::PSY.TModelHVDCLine, sys_base::Float64)
    r_ohm = PSY.get_r(dcline)
    # Checked before the r = 0 shortcut: the kA current result divides by this base too.
    v_dc_kv = PSY.get_base_voltage(PSY.get_from(PSY.get_arc(dcline)))
    if isnothing(v_dc_kv) || !(v_dc_kv > 0.0)
        throw(
            ArgumentError(
                "TModelHVDCLine $(PSY.get_name(dcline))'s from DCBus has no base_voltage " *
                "to convert its series resistance and current to per unit.",
            ),
        )
    end
    iszero(r_ohm) && return 1.0e6
    return v_dc_kv^2 / (r_ohm * sys_base)
end

# Lower the multi-terminal DC model: `InterconnectingConverter` (AC↔DC) on `DCBus` nodes joined by
# `TModelHVDCLine` DC branches.
function _lower_mtdc!(
    b::_DCNetworkBuilder,
    sys,
    bus_lookup,
    reverse_bus_search_map,
    removed_buses,
)
    sys_base = PSY.get_base_power(sys)
    unset_q = String[]
    for ic in PSY.get_available_components(PSY.InterconnectingConverter, sys)
        bus_number = PSY.get_number(PSY.get_bus(ic))
        bus_number in removed_buses && continue
        ac_ix = _get_bus_ix(bus_lookup, reverse_bus_search_map, bus_number)
        node = _dc_node!(b, PSY.get_dc_bus(ic))
        _push_converter!(
            b, PSY.get_name(ic), ac_ix, bus_number, node,
            PSY.get_dc_control(ic), PSY.get_ac_control(ic),
            _droop_pu(
                PSY.get_dc_voltage_droop(ic), PSY.get_base_voltage(PSY.get_dc_bus(ic)),
                sys_base, ic,
            ),
            PSY.get_loss_function(ic, u"SU"),
            PSY.get_rating(ic, u"SU"), PSY.get_active_power_limits(ic, u"SU"),
            PSY.get_reactive_power_limits(ic, u"SU"), _converter_dc_set(ic),
            _converter_ac_set(ic), _converter_q_set!(unset_q, ic),
        )
    end
    if !isempty(unset_q)
        @warn "InterconnectingConverters have no `reactive_power_setpoint`: " *
              "$(join(unset_q, ", ")). Each one holds the reactive power nearest to 0 " *
              "inside its limits."
    end
    for dcline in PSY.get_available_components(PSY.TModelHVDCLine, sys)
        arc = PSY.get_arc(dcline)
        nf = _dc_node!(b, PSY.get_from(arc))
        nt = _dc_node!(b, PSY.get_to(arc))
        # steady-state DC: only series resistance matters (l, c dropped).
        push!(b.branch_from, nf)
        push!(b.branch_to, nt)
        push!(b.branch_g, _tmodel_branch_g_pu(dcline, sys_base))
    end
    return
end

function initialize_DCNetwork!(
    data::ACPowerFlowData,
    sys::PSY.System,
    bus_lookup::Dict{Int, Int},
    reverse_bus_search_map::Dict{Int, Int},
    removed_buses::Set{Int},
)
    # A system that has a DC network should model it, so this is ON by default — the DC equipment is
    # solved as part of the power flow. A sequential decoupled DC warm-start (see
    # `_vsc_warm_start!`) seeds the joint AC↔DC Newton for robustness. The escape hatch
    # `solution_parameters = SolutionParameters(; model_dc_network = false)` restores the
    # historical DC-ignored behavior. Read off the model directly, not merged kwargs — this
    # runs during `PowerFlowData` construction, before any call-site keyword exists.
    get_solution_parameters(get_pf(data)).model_dc_network || return

    vsc_lines = _available_vsc_lines(sys, removed_buses)
    # Count only converters whose AC bus survives network reduction: if reduction removed every
    # interconnecting converter, the multi-terminal DC grid has no AC interface left and is ignored
    # entirely (rather than lowering converter-less DC lines into an unanchored subnet).
    has_ic = any(
        ic -> PSY.get_number(PSY.get_bus(ic)) ∉ removed_buses,
        PSY.get_available_components(PSY.InterconnectingConverter, sys),
    )
    (isempty(vsc_lines) && !has_ic) && return

    has_ic && _validate_ic_ac_buses(sys, removed_buses)

    b = _DCNetworkBuilder()
    _lower_vsc_lines!(
        b, vsc_lines, bus_lookup, reverse_bus_search_map, PSY.get_base_power(sys),
    )
    has_ic && _lower_mtdc!(b, sys, bus_lookup, reverse_bus_search_map, removed_buses)

    n_time = size(data.bus_active_power_injections, 2)
    n_conv = length(b.ac_bus_ix)
    n_node = length(b.node_is_slack)
    expand(v) = repeat(reshape(v, :, 1), 1, n_time)
    p_set = expand(b.p_set)
    q_set = expand(b.q_set)
    vac_set = expand(b.vac_set)
    vdc_set = expand(b.vdc_set)

    G_dc = _build_G_dc(n_node, b.branch_from, b.branch_to, b.branch_g)

    dcn = DCNetwork(;
        converter_ac_bus_ix = b.ac_bus_ix,
        converter_dc_node_ix = b.dc_node_ix,
        converter_mode = b.mode,
        converter_ac_bus_number = b.ac_bus_number,
        converter_name = b.name,
        loss_a = b.loss_a,
        loss_b = b.loss_b,
        loss_c = b.loss_c,
        s_max = b.s_max,
        q_min = b.q_min,
        q_max = b.q_max,
        p_min = b.p_min,
        p_max = b.p_max,
        droop_k = b.droop_k,
        p_set,
        q_set,
        vac_set,
        vdc_set,
        p_c = copy(p_set),
        q_c = copy(q_set),
        q_limit_side = zeros(Int8, n_conv, n_time),
        node_is_slack = b.node_is_slack,
        node_number = b.node_number,
        node_vdc = ones(n_node, n_time),
        branch_from = b.branch_from,
        branch_to = b.branch_to,
        branch_g = b.branch_g,
        G_dc,
    )
    _validate_dc_slacks(dcn)
    _resolve_vsc_ac_controls!(dcn, view(data.bus_type, :, 1), data.bus_magnitude)
    data.dc_network[] = dcn
    # Seed converter/DC-node states with a sequential decoupled DC solve (AC voltages held fixed) so
    # the joint AC↔DC Newton starts from a consistent DC operating point: the robustness of a
    # sequential AC–DC initializer, without giving up the single-Jacobian solve.
    for t in 1:n_time
        _start_dc_network!(dcn, view(data.bus_magnitude, :, t), t)
    end
    return
end

# Put the DC network of time step `t` at its setpoints. Each DC node starts at the target of a
# DC voltage or droop converter on it, else at 1.0. A converter in power control has only a
# placeholder target.
function _start_dc_network!(dcn::DCNetwork, vm::AbstractVector{Float64}, t::Int)
    # No converter is at a Q limit at its setpoints.
    dcn.q_limit_side[:, t] .= 0
    dcn.p_c[:, t] .= view(dcn.p_set, :, t)
    dcn.q_c[:, t] .= view(dcn.q_set, :, t)
    dcn.node_vdc[:, t] .= 1.0
    for c in 1:n_vsc_converters(dcn)
        mode = dcn.converter_mode[c]
        if uses_vdc_setpoint(mode)
            dcn.node_vdc[dcn.converter_dc_node_ix[c], t] = dcn.vdc_set[c, t]
        end
        if controls_ac_voltage(mode)
            dcn.q_c[c, t] = clamp(dcn.q_set[c, t], dcn.q_min[c], dcn.q_max[c])
        end
    end
    _vsc_warm_start!(dcn, vm, t)
    return
end

# Every time step.
function _vsc_warm_start!(dcn::DCNetwork, vm::AbstractMatrix{Float64})
    for t in axes(vm, 2)
        _vsc_warm_start!(dcn, view(vm, :, t), t)
    end
    return
end

# DC-KCL residual block: writes I_dc = G_dc * V_dc into F[base+1 : base+nnode].
function _dc_kcl_residual!(
    F::AbstractVector{Float64},
    base::Int,
    dcn::DCNetwork,
    nnode::Int,
    time_step::Int,
)
    G = dcn.G_dc
    @inbounds for k in 1:nnode
        acc = 0.0
        for jnode in 1:nnode
            acc += G[k, jnode] * dcn.node_vdc[jnode, time_step]
        end
        F[base + k] = acc
    end
    return
end

# Warm-start residual for the VSC tail with AC voltages FIXED: per converter the active/Vdc control
# row `r1` and a reactive row (`_vsc_warm_q_row`: `Q_c − q_set` pin, or a hold for AC-voltage
# modes whose true row constrains the fixed AC voltage); per DC node the DC-KCL row.
# `y`-ordering: [(P_c, Q_c) per converter; V_dc per node].

# AC-voltage converters get Q_c from the AC side; the DC warm start must hold it, not reset it.
function _vsc_warm_q_row(dcn::DCNetwork, c::Int, time_step::Int)
    if controls_ac_voltage(_converter_mode(dcn, c, time_step))
        return 0.0
    end
    return dcn.q_c[c, time_step] - _converter_q_target(dcn, c, time_step)
end
function _vsc_warm_residual!(
    F::Vector{Float64},
    dcn::DCNetwork,
    Vm::AbstractVector{Float64},
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    @inbounds for c in 1:nconv
        node = dcn.converter_dc_node_ix[c]
        mode = _converter_mode(dcn, c, time_step)
        P = dcn.p_c[c, time_step]
        Vdc = dcn.node_vdc[node, time_step]
        F[2 * c - 1] = _vsc_r1(mode, dcn, c, P, Vdc, time_step)
        F[2 * c] = _vsc_warm_q_row(dcn, c, time_step)
    end
    base = 2 * nconv
    _dc_kcl_residual!(F, base, dcn, nnode, time_step)
    @inbounds for c in 1:nconv
        node = dcn.converter_dc_node_ix[c]
        ix = dcn.converter_ac_bus_ix[c]
        Vdc = dcn.node_vdc[node, time_step]
        F[base + node] += _vsc_pdc(dcn, c, Vm[ix], time_step) / Vdc
    end
    return
end

# Dense tail×tail Jacobian of `_vsc_warm_residual!` (AC voltages fixed).
function _vsc_warm_jacobian!(
    J::Matrix{Float64},
    dcn::DCNetwork,
    Vm::AbstractVector{Float64},
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    base = 2 * nconv
    fill!(J, 0.0)
    G = dcn.G_dc
    @inbounds for k in 1:nnode, j in 1:nnode
        J[base + k, base + j] += G[k, j]
    end
    @inbounds for c in 1:nconv
        node = dcn.converter_dc_node_ix[c]
        ix = dcn.converter_ac_bus_ix[c]
        mode = _converter_mode(dcn, c, time_step)
        pc = 2 * c - 1
        qc = 2 * c
        vk = base + node
        Vdc = dcn.node_vdc[node, time_step]
        J[pc, pc] = _vsc_dr1_dP(mode, dcn, c)
        J[pc, vk] = _vsc_dr1_dVdc(mode)
        J[qc, qc] = 1.0
        (Pdc, dP, dQ, _) = _vsc_pdc_derivatives(dcn, c, Vm[ix], time_step)
        J[vk, pc] += dP / Vdc
        J[vk, qc] += dQ / Vdc
        J[vk, vk] += -Pdc / (Vdc * Vdc)
    end
    return
end

# Sequential decoupled DC initializer: Newton-solve the VSC tail (converter P_c,Q_c + node V_dc) for
# fixed AC voltages, writing the result into the network's state mirrors. Used to seed the joint
# AC↔DC solve. Best-effort — a partial solve still improves the starting point.
function _vsc_warm_start!(
    dcn::DCNetwork,
    Vm::AbstractVector{Float64},
    time_step::Int;
    max_iter::Int = 30,
    tol::Float64 = 1.0e-10,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    n = 2 * nconv + nnode
    iszero(n) && return
    y = Vector{Float64}(undef, n)
    @inbounds for c in 1:nconv
        y[2 * c - 1] = dcn.p_c[c, time_step]
        y[2 * c] = dcn.q_c[c, time_step]
    end
    @inbounds for k in 1:nnode
        y[2 * nconv + k] = dcn.node_vdc[k, time_step]
    end
    F = Vector{Float64}(undef, n)
    J = Matrix{Float64}(undef, n, n)
    function write_back!(z)
        @inbounds for c in 1:nconv
            dcn.p_c[c, time_step] = z[2 * c - 1]
            dcn.q_c[c, time_step] = z[2 * c]
        end
        @inbounds for k in 1:nnode
            dcn.node_vdc[k, time_step] = z[2 * nconv + k]
        end
        return
    end
    y_finite = copy(y)
    for _ in 1:max_iter
        write_back!(y)
        _vsc_warm_residual!(F, dcn, Vm, time_step)
        if !all(isfinite, F)
            @debug "VSC warm start stopped on a non-finite residual" time_step
            y .= y_finite
            break
        end
        y_finite .= y
        norm(F) < tol && break
        _vsc_warm_jacobian!(J, dcn, Vm, time_step)
        # LAPACK throws ArgumentError on Inf/NaN input (e.g. an iterate reaching V_dc = 0).
        all(isfinite, J) || break
        # The warm-start is best-effort: a singular/ill-conditioned tail must never abort the solve,
        # so on any linear-solve failure we keep the best seed so far and let the joint Newton run.
        local Δ
        try
            Δ = J \ F
        catch e
            e isa LinearAlgebra.SingularException || rethrow()
            break
        end
        all(isfinite, Δ) || break
        y .-= Δ
    end
    write_back!(y)
    return
end

# ──────────────────────────────────────────────────────────────────────────────────────────────
# Converter physics kernels (shared across formulations; polar uses |V_ac| = bus_magnitude).
#
# Sign convention: P_c is the active power the converter INJECTS into its AC bus. The converter
# draws `P_dc = P_c + P_loss` from its DC node, so the DC current it injects into the node is
# −P_dc/V_dc. DC-KCL at node k: Σ_j G_dc[k,j]·V_dc[j] + Σ_{c on k} P_dc_c/V_dc[k] = 0.
# ──────────────────────────────────────────────────────────────────────────────────────────────

# DC power drawn from the node by converter `c` (= AC injection + converter losses).
function _vsc_pdc(dcn::DCNetwork, c::Int, Vm_ac::Float64, time_step::Int)
    P = dcn.p_c[c, time_step]
    Q = dcn.q_c[c, time_step]
    Ic = sqrt(max(P * P + Q * Q, V_FLOOR2)) / sqrt(max(Vm_ac * Vm_ac, V_FLOOR2))
    Ploss = dcn.loss_a[c] + dcn.loss_b[c] * Ic + dcn.loss_c[c] * Ic * Ic
    return P + Ploss
end

# First control row (active-power / V_dc), branching on the control mode.
function _vsc_r1(mode::VSCControlMode, dcn, c, P, Vdc, t)
    if mode == ControlVdc || mode == ControlVdcQ
        return Vdc - dcn.vdc_set[c, t]
    elseif mode == ControlPVdcDroop
        return (Vdc - dcn.vdc_set[c, t]) - dcn.droop_k[c] * P
    end
    return P - dcn.p_set[c, t]  # ControlPQ, ControlPVac
end

# Second control row (reactive power / |V_ac|²). The AC-voltage row uses raw |V_ac|² (floor-free,
# like the rectangular PV pin) for a consistent derivative.
function _vsc_r2(mode::VSCControlMode, dcn, c, Q, Vac, t)
    if controls_ac_voltage(mode)
        return Vac * Vac - dcn.vac_set[c, t]^2
    end
    return Q - _converter_q_target(dcn, c, t)
end

# Copy the solved VSC tail (converter P_c, Q_c; node V_dc) from the network's state mirrors into
# the state vector at `vsc_off` — the exact inverse of `_read_vsc_state!` (same offset argument).
# Used by the FD sequential converter sub-solve so `x` stays consistent before the next residual
# evaluation. The VSC tail sits at `2·nbus + 4·n_lcc` in the [buses | LCC | VSC | area] layout, so
# the caller passes that offset; it is NOT the last tail block when an area tail follows.
function _write_vsc_state_to_x!(
    x::AbstractVector{Float64},
    dcn::DCNetwork,
    vsc_off::Int,
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    @inbounds for c in 1:nconv
        x[vsc_off + 2 * c - 1] = dcn.p_c[c, time_step]
        x[vsc_off + 2 * c] = dcn.q_c[c, time_step]
    end
    @inbounds for k in 1:n_dc_nodes(dcn)
        x[vsc_off + 2 * nconv + k] = dcn.node_vdc[k, time_step]
    end
    return
end

# Read the VSC tail of the state vector into the network's solved-state mirrors.
function _read_vsc_state!(dcn::DCNetwork, x::Vector{Float64}, vsc_off::Int, time_step::Int)
    nconv = n_vsc_converters(dcn)
    @inbounds for c in 1:nconv
        dcn.p_c[c, time_step] = x[vsc_off + 2 * c - 1]
        dcn.q_c[c, time_step] = x[vsc_off + 2 * c]
    end
    @inbounds for k in 1:n_dc_nodes(dcn)
        dcn.node_vdc[k, time_step] = x[vsc_off + 2 * nconv + k]
    end
    return
end

# Add each converter's (P_c, Q_c) AC injection to the polar bus power-balance rows.
function _apply_vsc_bus_injections_polar!(
    F::Vector{Float64},
    dcn::DCNetwork,
    time_step::Int,
)
    @inbounds for c in 1:n_vsc_converters(dcn)
        ix = dcn.converter_ac_bus_ix[c]
        F[2 * ix - 1] -= dcn.p_c[c, time_step]
        F[2 * ix] -= dcn.q_c[c, time_step]
    end
    return
end

"""
Write the VSC tail residual rows: 2 control rows per converter, then 1 DC-KCL row per DC node.
`Vm` is the per-bus voltage magnitude (polar). `vsc_off` is the index just before the VSC tail.
"""
function _set_vsc_tail_residuals!(
    F::Vector{Float64},
    dcn::DCNetwork,
    Vm::AbstractVector{Float64},
    vsc_off::Int,
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    @inbounds for c in 1:nconv
        ix = dcn.converter_ac_bus_ix[c]
        node = dcn.converter_dc_node_ix[c]
        mode = _converter_mode(dcn, c, time_step)
        P = dcn.p_c[c, time_step]
        Q = dcn.q_c[c, time_step]
        Vdc = dcn.node_vdc[node, time_step]
        F[vsc_off + 2 * c - 1] = _vsc_r1(mode, dcn, c, P, Vdc, time_step)
        F[vsc_off + 2 * c] = _vsc_r2(mode, dcn, c, Q, Vm[ix], time_step)
    end
    base = vsc_off + 2 * nconv
    _dc_kcl_residual!(F, base, dcn, nnode, time_step)
    @inbounds for c in 1:nconv
        node = dcn.converter_dc_node_ix[c]
        ix = dcn.converter_ac_bus_ix[c]
        Vdc = dcn.node_vdc[node, time_step]
        F[base + node] += _vsc_pdc(dcn, c, Vm[ix], time_step) / Vdc
    end
    return
end

# ── Jacobian derivative helpers (branch on the control mode) ──────────────────────────────────
#
# Each converter contributes two control rows: r1 (active-power / V_dc, see `_vsc_r1`) and r2
# (reactive-power / |V_ac|², see `_vsc_r2`). The helpers below return the partials of r1/r2 (and of
# the DC-side loss term P_dc) w.r.t. the states (P_c, Q_c, V_dc, |V_ac|); `_set_entries_for_vsc`
# places them in the Jacobian. The values depend only on the control mode (plus |V_ac| for the
# AC-voltage and loss terms), so each helper is a small branch on the mode, not method dispatch.

# ∂r1/∂P_c: 1 for the P-control modes, minus the droop gain for droop, 0 for the V_dc-control modes.
function _vsc_dr1_dP(mode::VSCControlMode, dcn, c)
    if mode == ControlVdc || mode == ControlVdcQ
        return 0.0
    elseif mode == ControlPVdcDroop
        return -dcn.droop_k[c]
    end
    return 1.0  # ControlPQ, ControlPVac
end

# ∂r1/∂V_dc: 1 for the V_dc-control and droop modes, 0 otherwise.
function _vsc_dr1_dVdc(mode::VSCControlMode)
    if fixes_dc_voltage(mode) || mode == ControlPVdcDroop
        return 1.0
    end
    return 0.0
end

# ∂r2/∂Q_c: 0 when the row pins AC voltage, else 1.
function _vsc_dr2_dQ(mode::VSCControlMode)
    if controls_ac_voltage(mode)
        return 0.0
    end
    return 1.0
end

# ∂r2/∂|V_ac|: 2·|V_ac| when the row pins AC voltage, else 0.
function _vsc_dr2_dVm(mode::VSCControlMode, Vm)
    if controls_ac_voltage(mode)
        return 2.0 * Vm
    end
    return 0.0
end

# P_dc and its derivatives w.r.t. (P_c, Q_c, |V_ac|). Returns `(P_dc, ∂/∂P_c, ∂/∂Q_c, ∂/∂|V_ac|)`;
# P_dc matches `_vsc_pdc`, computed here from the same `I_c` so the Jacobian path needs one call, not
# two. Off-P derivatives are nonzero only when the converter has losses.
function _vsc_pdc_derivatives(dcn::DCNetwork, c::Int, Vm_ac::Float64, time_step::Int)
    P = dcn.p_c[c, time_step]
    Q = dcn.q_c[c, time_step]
    Vmf = sqrt(max(Vm_ac * Vm_ac, V_FLOOR2))
    # Floor S² with V_FLOOR2 (mirroring |V_ac|²) so the apparent-power magnitude never reaches the
    # P/S, Q/S singularity at S = 0. Inside the floor region the residual's I_c saturates while
    # these derivatives stay bounded (|P/S| ≤ 1) — a benign inconsistency confined to S ≤ 1e-8.
    S = sqrt(max(P * P + Q * Q, V_FLOOR2))
    Ic = S / Vmf
    Ploss = dcn.loss_a[c] + dcn.loss_b[c] * Ic + dcn.loss_c[c] * Ic * Ic
    dloss_dIc = dcn.loss_b[c] + 2.0 * dcn.loss_c[c] * Ic
    dIc_dP = (P / S) / Vmf
    dIc_dQ = (Q / S) / Vmf
    dIc_dVm = -Ic / Vmf
    return (P + Ploss, 1.0 + dloss_dIc * dIc_dP, dloss_dIc * dIc_dQ, dloss_dIc * dIc_dVm)
end

# ── Rectangular / MCPB kernels ──────────────────────────────────────────────────────────────

# Add each converter's (P_c, Q_c) injection to the rectangular bus power-mismatch rows. A PV
# bus's second row is the |V|² pin, so Q_c enters only at PQ and REF buses.
function _apply_vsc_bus_injections_rect!(
    F::Vector{Float64},
    dcn::DCNetwork,
    bus_state_offset::AbstractVector,
    bus_types::AbstractVector,
    time_step::Int,
)
    @inbounds for c in 1:n_vsc_converters(dcn)
        ix = dcn.converter_ac_bus_ix[c]
        off = Int(bus_state_offset[ix])
        F[off] -= dcn.p_c[c, time_step]
        if bus_types[ix] != PSY.ACBusTypes.PV
            F[off + 1] -= dcn.q_c[c, time_step]
        end
    end
    return
end

# VSC tail residual rows for rectangular/MCPB: identical layout to polar, but |V_ac| = √(e²+f²).
function _set_vsc_tail_residuals_rect!(
    F::Vector{Float64},
    dcn::DCNetwork,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    vsc_off::Int,
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    @inbounds for c in 1:nconv
        ix = dcn.converter_ac_bus_ix[c]
        node = dcn.converter_dc_node_ix[c]
        mode = _converter_mode(dcn, c, time_step)
        Vm = sqrt(e_state[ix]^2 + f_state[ix]^2)
        P = dcn.p_c[c, time_step]
        Q = dcn.q_c[c, time_step]
        Vdc = dcn.node_vdc[node, time_step]
        F[vsc_off + 2 * c - 1] = _vsc_r1(mode, dcn, c, P, Vdc, time_step)
        F[vsc_off + 2 * c] = _vsc_r2(mode, dcn, c, Q, Vm, time_step)
    end
    base = vsc_off + 2 * nconv
    _dc_kcl_residual!(F, base, dcn, nnode, time_step)
    @inbounds for c in 1:nconv
        node = dcn.converter_dc_node_ix[c]
        ix = dcn.converter_ac_bus_ix[c]
        Vm = sqrt(e_state[ix]^2 + f_state[ix]^2)
        Vdc = dcn.node_vdc[node, time_step]
        F[base + node] += _vsc_pdc(dcn, c, Vm, time_step) / Vdc
    end
    return
end

# MCPB bus injection. PQ buses use divided current with imag-first row order (the two current
# slots swapped); REF uses real-first current rows. PV rows are (real-power balance, |V|²
# pin): the converter enters the power balance as its injection P_c and must not touch the pin
# row (Q_c has no bus row at a PV bus — the generator absorbs it).
function _apply_vsc_bus_injections_mixed!(
    F::Vector{Float64},
    dcn::DCNetwork,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    bus_state_offset::AbstractVector,
    bus_types::AbstractVector,
    time_step::Int,
)
    @inbounds for c in 1:n_vsc_converters(dcn)
        ix = dcn.converter_ac_bus_ix[c]
        off = Int(bus_state_offset[ix])
        e = e_state[ix]
        f = f_state[ix]
        D = max(e * e + f * f, V_FLOOR2)
        P = dcn.p_c[c, time_step]
        Q = dcn.q_c[c, time_step]
        Ir = (P * e + Q * f) / D
        Ii = (P * f - Q * e) / D
        bt = bus_types[ix]
        if bt == PSY.ACBusTypes.PQ
            F[off] += Ii
            F[off + 1] += Ir
        elseif bt == PSY.ACBusTypes.PV
            F[off] -= P
        else  # REF
            F[off] += Ir
            F[off + 1] += Ii
        end
    end
    return
end

# VSC Jacobian bus entries for the mixed rows: imag-first current rows at PQ buses, and the
# power and pin rows at PV buses.
# [`_set_vsc_tail_entries_rect!`](@ref) writes the control and DC-KCL tail rows.
function _set_entries_for_vsc_mixed!(
    Jvnz::Vector{Float64},
    diag_base_nz::Matrix{Int},
    vsc_nz::VSCJacobianNZCache,
    dcn::DCNetwork,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    bus_types::AbstractVector,
    time_step::Int,
)
    conv = vsc_nz.conv
    @inbounds for c in 1:n_vsc_converters(dcn)
        ix = dcn.converter_ac_bus_ix[c]
        e = e_state[ix]
        f = f_state[ix]
        D = max(e * e + f * f, V_FLOOR2)
        P = dcn.p_c[c, time_step]
        Q = dcn.q_c[c, time_step]
        num_r = P * e + Q * f
        num_i = P * f - Q * e
        D2 = D * D
        dIr_de = (P * D - num_r * 2.0 * e) / D2
        dIr_df = (Q * D - num_r * 2.0 * f) / D2
        dIi_de = (-Q * D - num_i * 2.0 * e) / D2
        dIi_df = (P * D - num_i * 2.0 * f) / D2
        bt = bus_types[ix]
        if bt == PSY.ACBusTypes.REF
            # REF bus: e,f are fixed and columns off/off+1 are the (P_gen, Q_gen) states — the
            # converter couples to neither (skip the diag block). The current-injection
            # derivatives w.r.t. (P_c, Q_c) still apply: MCPB's REF rows are current balance.
            Jvnz[conv[1, c]] = e / D
            Jvnz[conv[2, c]] = f / D
            Jvnz[conv[3, c]] = f / D
            Jvnz[conv[4, c]] = -e / D
        elseif bt == PSY.ACBusTypes.PV
            # PV rows are (real-power balance, |V|² pin): the converter contributes −P_c to
            # the power row (constant in e,f — no diag coupling) and nothing to the pin row.
            Jvnz[conv[1, c]] = -1.0
            Jvnz[conv[2, c]] = 0.0
            Jvnz[conv[3, c]] = 0.0
            Jvnz[conv[4, c]] = 0.0
        else  # PQ
            # imag-first: F[off] = Ii, F[off+1] = Ir
            Jvnz[diag_base_nz[1, ix]] += dIi_de
            Jvnz[diag_base_nz[2, ix]] += dIi_df
            Jvnz[diag_base_nz[3, ix]] += dIr_de
            Jvnz[diag_base_nz[4, ix]] += dIr_df
            Jvnz[conv[1, c]] = f / D
            Jvnz[conv[2, c]] = -e / D
            Jvnz[conv[3, c]] = e / D
            Jvnz[conv[4, c]] = f / D
        end
    end
    _set_vsc_tail_entries_rect!(Jvnz, vsc_nz, dcn, e_state, f_state, bus_types, time_step)
    return
end

# Control + DC-KCL tail rows of the VSC Jacobian in the Cartesian layouts (rectangular and MCPB):
# the rows are formulation-agnostic; their bus columns are the `(e, f)` states, absent at REF.
function _set_vsc_tail_entries_rect!(
    Jvnz::Vector{Float64},
    vsc_nz::VSCJacobianNZCache,
    dcn::DCNetwork,
    e_state::Vector{Float64},
    f_state::Vector{Float64},
    bus_types::AbstractVector,
    time_step::Int,
)
    nconv = n_vsc_converters(dcn)
    nnode = n_dc_nodes(dcn)
    G = dcn.G_dc
    conv = vsc_nz.conv
    node = vsc_nz.node
    branch = vsc_nz.branch
    @inbounds for b in 1:n_dc_branches(dcn)
        f = dcn.branch_from[b]
        t = dcn.branch_to[b]
        Jvnz[branch[2 * b - 1]] = G[f, t]
        Jvnz[branch[2 * b]] = G[t, f]
    end
    @inbounds for k in 1:nnode
        Jvnz[node[k]] = G[k, k]
    end
    # Pre-zero the ∂KCL/∂(e,f) loss-coupling slots before accumulating: two converters can share
    # BOTH the DC node and the AC bus (parallel converters), in which case `sparse` merged their
    # structural slots into one — an `=` write would clobber the first converter's contribution.
    @inbounds for c in 1:nconv
        Jvnz[conv[12, c]] = 0.0
        Jvnz[conv[13, c]] = 0.0
    end
    @inbounds for c in 1:nconv
        ix = dcn.converter_ac_bus_ix[c]
        k = dcn.converter_dc_node_ix[c]
        mode = _converter_mode(dcn, c, time_step)
        e = e_state[ix]
        f = f_state[ix]
        Vm = sqrt(max(e * e + f * f, V_FLOOR2))
        Vdc = dcn.node_vdc[k, time_step]
        bt = bus_types[ix]
        Jvnz[conv[5, c]] = _vsc_dr1_dP(mode, dcn, c)
        Jvnz[conv[6, c]] = _vsc_dr1_dVdc(mode)
        Jvnz[conv[7, c]] = _vsc_dr2_dQ(mode)
        if controls_ac_voltage(mode)
            Jvnz[conv[8, c]] = 2.0 * e
            Jvnz[conv[9, c]] = 2.0 * f
        else
            Jvnz[conv[8, c]] = 0.0
            Jvnz[conv[9, c]] = 0.0
        end
        (Pdc, dP, dQ, dVm) = _vsc_pdc_derivatives(dcn, c, Vm, time_step)
        Jvnz[conv[10, c]] = dP / Vdc
        Jvnz[conv[11, c]] = dQ / Vdc
        if bt != PSY.ACBusTypes.REF
            # ∂KCL/∂(e,f) loss coupling — accumulated (shared-slot safe); zero at REF (e,f fixed).
            Jvnz[conv[12, c]] += (dVm * e / Vm) / Vdc
            Jvnz[conv[13, c]] += (dVm * f / Vm) / Vdc
        end
        Jvnz[node[k]] += -Pdc / (Vdc * Vdc)
    end
    return
end

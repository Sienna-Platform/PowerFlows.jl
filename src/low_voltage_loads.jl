# Load cut: the part of the nominal ZIP load that a bus does not draw at a low voltage. The kernels
# keep the nominal load, and the functions here add the cut to the rows of the buses below the
# threshold. Every `_*_load_cut_*!` function has a method for `StrictConstantPower` that does nothing,
# and takes arrays, not `data`: a dynamic call on `data`, a large immutable struct, allocates.

# PSS/E reduces a constant-current load below this voltage. It is not a setting there.
const CONSTANT_CURRENT_BREAK_VOLTAGE = 0.5

_load_cut_threshold(m::EllipticalLoadModel) = max(m.v_break, CONSTANT_CURRENT_BREAK_VOLTAGE)
_load_cut_threshold(m::ConstantImpedanceLoadModel) = m.v_break

"""Load cut at voltage `V`, as factors `(a, da, b, db)`: a load `P0 + k·V` loses `P0·a + k·b`, and
`da`, `db` are the slopes of `a`, `b` with respect to `V`. The drawn load depends on `|V|`: a polar
iterate can pass through `V < 0`, and a load of zero there gives a false solution."""
function _load_cut_factors(m::EllipticalLoadModel, V::Float64)::NTuple{4, Float64}
    a, da, b, db = 0.0, 0.0, 0.0, 0.0
    if abs(V) < m.v_break
        # I/I_break = √(4u − 3u²): zero at u = 0, and it meets the 1/u curve at u = 1 with the
        # same slope.
        u = abs(V) / m.v_break
        s = sqrt(u)
        r = sqrt(4 - 3 * u)
        a = 1 - u * s * r
        da = -sign(V) * 6 * s * (1 - u) / (r * m.v_break)
    end
    if abs(V) < CONSTANT_CURRENT_BREAK_VOLTAGE
        # I/I0 = √(2u − u²): zero at u = 0, and it meets I0 at u = 1 with zero slope.
        u = abs(V) / CONSTANT_CURRENT_BREAK_VOLTAGE
        s = sqrt(u)
        r = sqrt(2 - u)
        b = V - abs(V) * s * r
        db = 1 - sign(V) * s * (3 - 2 * u) / r
    end
    return a, da, b, db
end

_load_cut_factors(::StrictConstantPower, ::Float64) = (0.0, 0.0, 0.0, 0.0)

function _load_cut_factors(m::ConstantImpedanceLoadModel, V::Float64)::NTuple{4, Float64}
    u = V / m.v_break
    if abs(u) >= 1
        return 0.0, 0.0, 0.0, 0.0
    end
    return 1 - u^2, -2 * u / m.v_break, 0.0, 0.0
end

"""`(δP, δQ)` that bus `ix` does not draw at voltage `V`, from the constant-power withdrawals
`P0`, `Q0` and the constant-current withdrawals `Pi`, `Qi`."""
@inline function _bus_load_cut(m, V::Float64, P0, Q0, Pi, Qi, ix::Int, ts::Int)
    a, _, b, _ = _load_cut_factors(m, V)
    return P0[ix, ts] * a + Pi[ix, ts] * b, Q0[ix, ts] * a + Qi[ix, ts] * b
end

"""Slopes of [`_bus_load_cut`](@ref) with respect to `V`."""
@inline function _bus_load_cut_slope(m, V::Float64, P0, Q0, Pi, Qi, ix::Int, ts::Int)
    _, da, _, db = _load_cut_factors(m, V)
    return P0[ix, ts] * da + Pi[ix, ts] * db, Q0[ix, ts] * da + Qi[ix, ts] * db
end

_load_arrays(data::ACPowerFlowData) = (
    data.bus_active_power_withdrawals,
    data.bus_reactive_power_withdrawals,
    data.bus_active_power_constant_current_withdrawals,
    data.bus_reactive_power_constant_current_withdrawals,
)

"""`(δP, δQ)` of bus `ix` at the voltage in `data`. Not for a hot path."""
_load_cut_at(data::ACPowerFlowData, ix::Int, ts::Int)::Tuple{Float64, Float64} =
    _load_cut_at(get_low_voltage_load_model(get_pf(data)), data, ix, ts)
_load_cut_at(::StrictConstantPower, ::ACPowerFlowData, ::Int, ::Int) = (0.0, 0.0)
_load_cut_at(m::ThresholdLoadModel, data::ACPowerFlowData, ix::Int, ts::Int) =
    _bus_load_cut(m, data.bus_magnitude[ix, ts], _load_arrays(data)..., ix, ts)

# Polar: rows (ΔP, ΔQ) at every bus. At PV and REF buses the P and Q states are net of the nominal
# load too, so the injections that the solve writes back need no correction.
_subtract_load_cut!(::StrictConstantPower, args...) = nothing
function _subtract_load_cut!(m::ThresholdLoadModel, F, Vm, P0, Q0, Pi, Qi, ts::Int)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(Vm)
        if Vm[ix] < v_max
            δP, δQ = _bus_load_cut(m, Vm[ix], P0, Q0, Pi, Qi, ix, ts)
            F[2 * ix - 1] -= δP
            F[2 * ix] -= δQ
        end
    end
    return
end

_subtract_load_cut_slope!(::StrictConstantPower, args...) = nothing
function _subtract_load_cut_slope!(
    m::ThresholdLoadModel, Jvnz, diag_jnz, bus_type, Vm, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(Vm)
        if Vm[ix] < v_max && bus_type[ix, ts] == PSY.ACBusTypes.PQ
            dP, dQ = _bus_load_cut_slope(m, Vm[ix], P0, Q0, Pi, Qi, ix, ts)
            Jvnz[diag_jnz[1, ix]] -= dP
            Jvnz[diag_jnz[2, ix]] -= dQ
        end
    end
    return
end

# Rectangular: a PV bus has no ΔQ row.
_subtract_load_cut_rect!(::StrictConstantPower, args...) = nothing
function _subtract_load_cut_rect!(
    m::ThresholdLoadModel, F, offsets, bus_type, e, f, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(e)
        Vm = hypot(e[ix], f[ix])
        if Vm < v_max
            δP, δQ = _bus_load_cut(m, Vm, P0, Q0, Pi, Qi, ix, ts)
            F[offsets[ix]] -= δP
            if bus_type[ix, ts] != PSY.ACBusTypes.PV
                F[offsets[ix] + 1] -= δQ
            end
        end
    end
    return
end

_subtract_load_cut_slope_rect!(::StrictConstantPower, args...) = nothing
function _subtract_load_cut_slope_rect!(
    m::ThresholdLoadModel, Jvnz, diag_nz, bus_type, e, f, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(e)
        Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
        if Vm < v_max && bus_type[ix, ts] != PSY.ACBusTypes.REF
            dP, dQ = _bus_load_cut_slope(m, Vm, P0, Q0, Pi, Qi, ix, ts)
            Jvnz[diag_nz[1, ix]] -= dP * e[ix] / Vm
            Jvnz[diag_nz[2, ix]] -= dP * f[ix] / Vm
            if bus_type[ix, ts] == PSY.ACBusTypes.PQ
                Jvnz[diag_nz[3, ix]] -= dQ * e[ix] / Vm
                Jvnz[diag_nz[4, ix]] -= dQ * f[ix] / Vm
            end
        end
    end
    return
end

# Mixed: the PQ and PV rows, and their Jacobian blocks, read the net power from `P_eff`, `Q_eff`.
_add_load_cut_mixed!(::StrictConstantPower, args...) = nothing
function _add_load_cut_mixed!(
    m::ThresholdLoadModel, P_eff, Q_eff, e, f, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(e)
        Vm = hypot(e[ix], f[ix])
        if Vm < v_max
            δP, δQ = _bus_load_cut(m, Vm, P0, Q0, Pi, Qi, ix, ts)
            P_eff[ix] += δP
            Q_eff[ix] += δQ
        end
    end
    return
end

# Mixed: a REF bus takes its net power from the state, so its current rows get the cut directly.
_add_ref_load_cut_mixed!(::StrictConstantPower, args...) = nothing
function _add_ref_load_cut_mixed!(
    m::ThresholdLoadModel, F, offsets, bus_type, e, f, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(e)
        if bus_type[ix, ts] == PSY.ACBusTypes.REF
            Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
            if Vm < v_max
                δP, δQ = _bus_load_cut(m, Vm, P0, Q0, Pi, Qi, ix, ts)
                F[offsets[ix]] += (δP * e[ix] + δQ * f[ix]) / Vm^2
                F[offsets[ix] + 1] += (δP * f[ix] - δQ * e[ix]) / Vm^2
            end
        end
    end
    return
end

# Mixed: `∂P_eff/∂V` of the cut enters the same entries as the constant-current load. The PQ rows are
# imaginary first.
_add_load_cut_slope_mixed!(::StrictConstantPower, args...) = nothing
function _add_load_cut_slope_mixed!(
    m::ThresholdLoadModel, Jvnz, diag_nz, bus_type, e, f, P0, Q0, Pi, Qi, ts::Int,
)
    v_max = _load_cut_threshold(m)
    @inbounds for ix in eachindex(e)
        Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
        if Vm < v_max && bus_type[ix, ts] != PSY.ACBusTypes.REF
            dP, dQ = _bus_load_cut_slope(m, Vm, P0, Q0, Pi, Qi, ix, ts)
            de, df = e[ix] / Vm, f[ix] / Vm
            if bus_type[ix, ts] == PSY.ACBusTypes.PV
                Jvnz[diag_nz[1, ix]] -= dP * de
                Jvnz[diag_nz[2, ix]] -= dP * df
            else
                imag_row = (dP * f[ix] - dQ * e[ix]) / Vm^2
                real_row = (dP * e[ix] + dQ * f[ix]) / Vm^2
                Jvnz[diag_nz[1, ix]] += imag_row * de
                Jvnz[diag_nz[2, ix]] += imag_row * df
                Jvnz[diag_nz[3, ix]] += real_row * de
                Jvnz[diag_nz[4, ix]] += real_row * df
            end
        end
    end
    return
end

_warn_load_cut(::StrictConstantPower, ::ACPowerFlowData, ::Int) = nothing
"""Log the total load cut of a solved time step and its largest buses. A solution with a load cut
can hide a voltage collapse, so the message is a warning."""
function _warn_load_cut(m::ThresholdLoadModel, data::ACPowerFlowData, ts::Int)
    cuts = [_load_cut_at(m, data, ix, ts) for ix in axes(data.bus_magnitude, 1)]
    cut_buses = findall(c -> c != (0.0, 0.0), cuts)
    isempty(cut_buses) && return
    sort!(cut_buses; by = ix -> hypot(cuts[ix]...), rev = true)
    bus_numbers = get_bus_axis(data)
    shown = join(
        (
            "bus $(bus_numbers[ix]) (V = $(round(data.bus_magnitude[ix, ts]; digits = 3)))"
            for
            ix in first(cut_buses, PF_MAX_LOG)
        ),
        ", ",
    )
    P_cut, Q_cut = sum(first, cuts), sum(last, cuts)
    @warn "Time step $ts: $(nameof(typeof(m))) reduced the load of $(length(cut_buses)) bus(es) \
        below its threshold voltage by P = $(round(P_cut; digits = 4)) pu and \
        Q = $(round(Q_cut; digits = 4)) pu. Largest: $shown." maxlog = PF_MAX_LOG
    return
end

_check_locked_facts_power(::StrictConstantPower, ::PSY.FACTSControlDevice, _) = nothing
# The withdrawals hold this power, so the load cut would take a part of it.
function _check_locked_facts_power(
    m::ThresholdLoadModel, fd::PSY.FACTSControlDevice, q::AbstractVector{Float64},
)
    all(iszero, q) || throw(
        ArgumentError(
            "FACTSControlDevice $(PSY.get_name(fd)): $(nameof(typeof(m))) does not support a " *
            "locked FACTS device with a reactive power. Use StrictConstantPower() or a device " *
            "control mode that enrolls it.",
        ),
    )
    return
end

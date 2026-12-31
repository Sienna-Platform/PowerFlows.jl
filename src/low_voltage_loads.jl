# Load cut: the part of the nominal ZIP load that a bus does not draw at a low voltage. The kernels
# keep the nominal load, and the functions here add the cut to the rows of the buses below the
# threshold. `data.load_cut` is concrete, so the kernels make no dynamic call.

# PSS/E reduces a constant-current load below this voltage. It is not a setting there.
const CONSTANT_CURRENT_BREAK_VOLTAGE = 0.5

LoadCut(::StrictConstantPower) = LoadCut(0.0, 0.0, false)
LoadCut(m::EllipticalLoadModel) = LoadCut(m.v_break, CONSTANT_CURRENT_BREAK_VOLTAGE, true)
LoadCut(m::ConstantImpedanceLoadModel) = LoadCut(m.v_break, 0.0, false)

# No bus is below the threshold with `StrictConstantPower`, where it is zero.
_threshold(cut::LoadCut) = max(cut.v_power, cut.v_current)

"""Load cut at voltage `V`, as factors `(a, da, b, db)`: a load `P0 + k·V` loses `P0·a + k·b`, and
`da`, `db` are the slopes of `a`, `b` with respect to `V`. The drawn load depends on `|V|`: a polar
iterate can pass through `V < 0`, and a load of zero there gives a false solution."""
function _load_cut_factors(cut::LoadCut, V::Float64)::NTuple{4, Float64}
    a, da, b, db = 0.0, 0.0, 0.0, 0.0
    if abs(V) < cut.v_power
        u = abs(V) / cut.v_power
        if cut.elliptical
            # I/I_break = √(4u − 3u²): zero at u = 0, and it meets the 1/u curve at u = 1 with the
            # same slope.
            s = sqrt(u)
            r = sqrt(4 - 3 * u)
            a = 1 - u * s * r
            da = -sign(V) * 6 * s * (1 - u) / (r * cut.v_power)
        else
            a = 1 - u^2
            da = -sign(V) * 2 * u / cut.v_power
        end
    end
    if cut.v_current > 0 && V < cut.v_current
        # I/I0 = √(2u − u²): zero at u = 0, and it meets I0 at u = 1 with zero slope.
        # u = 1 below −v_current keeps the draw k·|V|.
        u = min(abs(V) / cut.v_current, 1.0)
        s = sqrt(u)
        r = sqrt(2 - u)
        b = V - abs(V) * s * r
        db = 1 - sign(V) * s * (3 - 2 * u) / r
    end
    return a, da, b, db
end

# `(P, Q)` of the loads of bus `ix`, with the factors `a` (constant power) and `b` (current).
@inline function _zip_load(data::ACPowerFlowData, ix::Int, ts::Int, a::Float64, b::Float64)
    return data.bus_active_power_withdrawals[ix, ts] * a +
           data.bus_active_power_constant_current_withdrawals[ix, ts] * b,
    data.bus_reactive_power_withdrawals[ix, ts] * a +
    data.bus_reactive_power_constant_current_withdrawals[ix, ts] * b
end

"""`(δP, δQ)` that bus `ix` does not draw at voltage `V`."""
@inline function _bus_load_cut(data::ACPowerFlowData, V::Float64, ix::Int, ts::Int)
    a, _, b, _ = _load_cut_factors(data.load_cut, V)
    return _zip_load(data, ix, ts, a, b)
end

"""Slopes of [`_bus_load_cut`](@ref) with respect to `V`."""
@inline function _bus_load_cut_slope(data::ACPowerFlowData, V::Float64, ix::Int, ts::Int)
    _, da, _, db = _load_cut_factors(data.load_cut, V)
    return _zip_load(data, ix, ts, da, db)
end

"""`(δP, δQ)` of bus `ix` at the voltage in `data`."""
_load_cut_at(data::ACPowerFlowData, ix::Int, ts::Int) =
    _bus_load_cut(data, data.bus_magnitude[ix, ts], ix, ts)

# Polar: rows (ΔP, ΔQ) at every bus. At PV and REF buses the P and Q states are net of the nominal
# load too, so the injections that the solve writes back need no correction.
function _subtract_load_cut!(
    F::AbstractVector{Float64},
    Vm::AbstractVector{Float64},
    data::ACPowerFlowData,
    ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(Vm)
        if Vm[ix] < v_max
            δP, δQ = _bus_load_cut(data, Vm[ix], ix, ts)
            F[2 * ix - 1] -= δP
            F[2 * ix] -= δQ
        end
    end
    return
end

function _subtract_load_cut_slope!(
    Jvnz::AbstractVector{Float64}, diag_jnz::AbstractMatrix{<:Integer},
    Vm::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    # Only a PQ bus has |V| as a state.
    @inbounds for ix in eachindex(Vm)
        if Vm[ix] < v_max && data.bus_type[ix, ts] == PSY.ACBusTypes.PQ
            dP, dQ = _bus_load_cut_slope(data, Vm[ix], ix, ts)
            Jvnz[diag_jnz[1, ix]] -= dP
            Jvnz[diag_jnz[2, ix]] -= dQ
        end
    end
    return
end

# Rectangular: a PV bus has no ΔQ row.
function _subtract_load_cut_rect!(
    F::AbstractVector{Float64}, offsets::AbstractVector{<:Integer},
    e::AbstractVector{Float64}, f::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(e)
        Vm = hypot(e[ix], f[ix])
        if Vm < v_max
            δP, δQ = _bus_load_cut(data, Vm, ix, ts)
            F[offsets[ix]] -= δP
            if data.bus_type[ix, ts] != PSY.ACBusTypes.PV
                F[offsets[ix] + 1] -= δQ
            end
        end
    end
    return
end

function _subtract_load_cut_slope_rect!(
    Jvnz::AbstractVector{Float64}, diag_nz::AbstractMatrix{<:Integer},
    e::AbstractVector{Float64}, f::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(e)
        Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
        if Vm < v_max && data.bus_type[ix, ts] != PSY.ACBusTypes.REF
            dP, dQ = _bus_load_cut_slope(data, Vm, ix, ts)
            Jvnz[diag_nz[1, ix]] -= dP * e[ix] / Vm
            Jvnz[diag_nz[2, ix]] -= dP * f[ix] / Vm
            if data.bus_type[ix, ts] == PSY.ACBusTypes.PQ
                Jvnz[diag_nz[3, ix]] -= dQ * e[ix] / Vm
                Jvnz[diag_nz[4, ix]] -= dQ * f[ix] / Vm
            end
        end
    end
    return
end

# Mixed: the PQ and PV rows, and their Jacobian blocks, read the net power from `P_eff`, `Q_eff`.
function _add_load_cut_mixed!(
    P_eff::AbstractVector{Float64}, Q_eff::AbstractVector{Float64},
    e::AbstractVector{Float64}, f::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(e)
        Vm = hypot(e[ix], f[ix])
        if Vm < v_max
            δP, δQ = _bus_load_cut(data, Vm, ix, ts)
            P_eff[ix] += δP
            Q_eff[ix] += δQ
        end
    end
    return
end

# Mixed: a REF bus takes its net power from the state, so its current rows get the cut directly.
function _add_ref_load_cut_mixed!(
    F::AbstractVector{Float64}, offsets::AbstractVector{<:Integer},
    e::AbstractVector{Float64}, f::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(e)
        if data.bus_type[ix, ts] == PSY.ACBusTypes.REF
            Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
            if Vm < v_max
                δP, δQ = _bus_load_cut(data, Vm, ix, ts)
                F[offsets[ix]] += (δP * e[ix] + δQ * f[ix]) / Vm^2
                F[offsets[ix] + 1] += (δP * f[ix] - δQ * e[ix]) / Vm^2
            end
        end
    end
    return
end

# Mixed: `∂P_eff/∂V` of the cut enters the same entries as the constant-current load. The PQ rows are
# imaginary first.
function _add_load_cut_slope_mixed!(
    Jvnz::AbstractVector{Float64}, diag_nz::AbstractMatrix{<:Integer},
    e::AbstractVector{Float64}, f::AbstractVector{Float64}, data::ACPowerFlowData, ts::Int,
)
    v_max = _threshold(data.load_cut)
    iszero(v_max) && return
    @inbounds for ix in eachindex(e)
        Vm = sqrt(max(e[ix]^2 + f[ix]^2, V_FLOOR2))
        if Vm < v_max && data.bus_type[ix, ts] != PSY.ACBusTypes.REF
            dP, dQ = _bus_load_cut_slope(data, Vm, ix, ts)
            de, df = e[ix] / Vm, f[ix] / Vm
            if data.bus_type[ix, ts] == PSY.ACBusTypes.PV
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

_load_cuts(data::ACPowerFlowData, ts::Int) =
    [_load_cut_at(data, ix, ts) for ix in axes(data.bus_magnitude, 1)]

function _has_load_cut(data::ACPowerFlowData, ts::Int)
    return any(
        ix -> _load_cut_at(data, ix, ts) != (0.0, 0.0), axes(data.bus_magnitude, 1))
end

"""Log one summary of the load cuts of the solved time steps `steps`. A solution with a load cut
can hide a voltage collapse, so the message is a warning."""
function _warn_load_cut(data::ACPowerFlowData, steps::AbstractVector{Int})
    iszero(_threshold(data.load_cut)) && return
    n_cut, worst_ts, worst_size = 0, 0, 0.0
    for ts in steps
        any(<(_threshold(data.load_cut)), view(data.bus_magnitude, :, ts)) || continue
        _has_load_cut(data, ts) || continue
        cuts = _load_cuts(data, ts)
        n_cut += 1
        total = hypot(sum(first, cuts), sum(last, cuts))
        if total >= worst_size
            worst_ts, worst_size = ts, total
        end
    end
    iszero(n_cut) && return
    _log_load_cut(data, worst_ts, n_cut, length(steps))
    return
end

# A separate function, so that the closures do not box the variables of the loop above.
function _log_load_cut(data::ACPowerFlowData, worst_ts::Int, n_cut::Int, n_steps::Int)
    cuts = _load_cuts(data, worst_ts)
    cut_buses = findall(!=((0.0, 0.0)), cuts)
    sort!(cut_buses; by = ix -> hypot(cuts[ix]...), rev = true)
    bus_numbers = get_bus_axis(data)
    shown = join(
        (
            "bus $(bus_numbers[ix]) (V = $(round(data.bus_magnitude[ix, worst_ts]; digits = 3)))"
            for
            ix in first(cut_buses, PF_MAX_LOG)
        ),
        ", ",
    )
    P_cut, Q_cut = sum(first, cuts), sum(last, cuts)
    @warn "$(nameof(typeof(get_low_voltage_load_model(get_pf(data))))) reduced the load in $n_cut of $n_steps time step(s). \
        The largest reduction is in time step $worst_ts: $(length(cut_buses)) bus(es) below the threshold voltage, \
        P = $(round(P_cut; digits = 4)) pu and Q = $(round(Q_cut; digits = 4)) pu. Largest: $shown."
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

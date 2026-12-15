# Smoothed max/min of two (value, gradient) pairs. The gradient tracks (u, y, u_lo, u_hi).
@inline function _smooth_max(
    xv::Float64, xg::NTuple{4, Float64}, yv::Float64, yg::NTuple{4, Float64}, ε::Float64,
)
    d = xv - yv
    s = sqrt(d * d + 4 * ε)
    w = 0.5
    if !iszero(s)
        w = 0.5 * (1 + d / s)
    end
    return (xv + yv + s) / 2, w .* xg .+ (1 - w) .* yg
end

@inline function _smooth_min(
    xv::Float64, xg::NTuple{4, Float64}, yv::Float64, yg::NTuple{4, Float64}, ε::Float64,
)
    d = xv - yv
    s = sqrt(d * d + 4 * ε)
    w = 0.5
    if !iszero(s)
        w = 0.5 * (1 - d / s)
    end
    return (xv + yv - s) / 2, w .* xg .+ (1 - w) .* yg
end

"""
    eval_control_row(kernel, mode, u, y, y_lo, y_hi, u_lo, u_hi, u0, κ, ε)

Return `(r, ∂r/∂u, ∂r/∂y, ∂r/∂u_lo, ∂r/∂u_hi)` of the complementarity row of one
controller. `κ` has the sign of `∂y/∂u`. The base residual is
`u - clamp(clamp(u0, min(a, b), max(a, b)), u_lo, u_hi)` with
`a = u + κ(y_lo - y)` and `b = u + κ(y_hi - y)`.
"""
function eval_control_row(
    ::SmoothedBoxMCP, ::ControlRowMode,
    u::Float64, y::Float64, y_lo::Float64, y_hi::Float64,
    u_lo::Float64, u_hi::Float64, u0::Float64, κ::Float64, ε::Float64,
)
    ga = (1.0, -κ, 0.0, 0.0)
    a = u + κ * (y_lo - y)
    b = u + κ * (y_hi - y)
    lo, glo = _smooth_min(a, ga, b, ga, ε)
    hi, ghi = _smooth_max(a, ga, b, ga, ε)
    zero4 = (0.0, 0.0, 0.0, 0.0)
    v, gv = _smooth_max(u0, zero4, lo, glo, ε)
    inner, ginner = _smooth_min(v, gv, hi, ghi, ε)
    w, gw = _smooth_max(inner, ginner, u_lo, (0.0, 0.0, 1.0, 0.0), ε)
    outer, gouter = _smooth_min(w, gw, u_hi, (0.0, 0.0, 0.0, 1.0), ε)
    return (
        u - outer,
        1.0 - gouter[1],
        -gouter[2],
        -gouter[3],
        -gouter[4],
    )
end

function eval_control_row(
    ::SemismoothBoxMCP, ::ControlRowMode,
    u::Float64, y::Float64, y_lo::Float64, y_hi::Float64,
    u_lo::Float64, u_hi::Float64, u0::Float64, κ::Float64, ε::Float64,
)
    a = u + κ * (y_lo - y)
    b = u + κ * (y_hi - y)
    lo = min(a, b)
    hi = max(a, b)
    inner = clamp(u0, lo, hi)
    if inner < u_lo
        return (u - u_lo, 1.0, 0.0, -1.0, 0.0)
    elseif inner > u_hi
        return (u - u_hi, 1.0, 0.0, 0.0, -1.0)
    elseif u0 < lo || u0 > hi
        # inner is an edge of the band: ∂inner/∂u = 1, ∂inner/∂y = -κ
        return (u - inner, 0.0, κ, 0.0, 0.0)
    end
    return (u - inner, 1.0, 0.0, 0.0, 0.0)
end

function eval_control_row(
    ::ActiveSetControl, m::ControlRowMode,
    u::Float64, y::Float64, y_lo::Float64, y_hi::Float64,
    u_lo::Float64, u_hi::Float64, u0::Float64, κ::Float64, ε::Float64,
)
    if m == AT_MIN
        return (u - u_lo, 1.0, 0.0, -1.0, 0.0)
    elseif m == REG_LO
        return (κ * (y - y_lo), 0.0, κ, 0.0, 0.0)
    elseif m == HOLD_DB
        return (u - u0, 1.0, 0.0, 0.0, 0.0)
    elseif m == REG_HI
        return (κ * (y - y_hi), 0.0, κ, 0.0, 0.0)
    end
    return (u - u_hi, 1.0, 0.0, 0.0, -1.0)
end

"""
    next_mode(m, u, y, y_lo, y_hi, u_lo, u_hi, u0, κ)

Primal and dual mode update of `ActiveSetControl`, called after an accepted Newton step.
"""
function next_mode(
    m::ControlRowMode,
    u::Float64, y::Float64, y_lo::Float64, y_hi::Float64,
    u_lo::Float64, u_hi::Float64, u0::Float64, κ::Float64,
)
    if m == HOLD_DB
        # a setpoint beyond a rail holds `u` on the rail, as the other kernels do
        if u0 > u_hi
            return AT_MAX
        elseif u0 < u_lo
            return AT_MIN
        end
        if y > y_hi
            return REG_HI
        elseif y < y_lo
            return REG_LO
        end
        return HOLD_DB
    elseif m == AT_MAX
        # leave the rail when the regulated edge e is passed: κ(y_e - y) < 0
        if κ > 0
            if κ * (y_lo - y) < 0
                return REG_LO
            end
        elseif κ * (y_hi - y) < 0
            return REG_HI
        end
        return AT_MAX
    elseif m == AT_MIN
        if κ > 0
            if κ * (y_hi - y) > 0
                return REG_HI
            end
        elseif κ * (y_lo - y) > 0
            return REG_LO
        end
        return AT_MIN
    end
    # REG_LO and REG_HI
    if u > u_hi
        return AT_MAX
    elseif u < u_lo
        return AT_MIN
    end
    a = u + κ * (y_lo - y)
    b = u + κ * (y_hi - y)
    if u_lo <= u0 <= u_hi && min(a, b) < u0 < max(a, b)
        return HOLD_DB
    end
    return m
end

"""
    update_control_modes!(set, kernel, x, ts) -> Bool

Apply `next_mode` to every row after an accepted step or at a converged state. Return `true` when a mode changed. Only
`ActiveSetControl` has modes. The rails are the effective rails of the last residual
evaluation, `set.rails`.
"""
function update_control_modes!(
    set::InnerControlSet, ::ActiveSetControl, x::AbstractVector{Float64}, ts::Int,
)
    changed = false
    for (k, row) in enumerate(set.rows)
        g = set.row_group[k]
        if !iszero(g) && k != first(set.groups[g].members)
            continue
        end
        u = x[set.tail_offset + set.tail_slot[k]]
        u_lo, u_hi, u0 = set.rails[1, k, ts], set.rails[2, k, ts], set.u0[k, ts]
        if !iszero(g)
            u_lo, u_hi, u0 = 0.0, 1.0, 0.5
        end
        m = next_mode(
            set.mode[k, ts], u, set.y[k, ts], row.y_lo, row.y_hi, u_lo, u_hi, u0,
            set.κ[k, ts],
        )
        if m != set.mode[k, ts]
            set.mode[k, ts] = m
            changed = true
        end
        if !iszero(g)
            for j in set.groups[g].members
                set.mode[j, ts] = m
            end
        end
    end
    return changed
end

update_control_modes!(::InnerControlSet, ::InnerControlKernel, x, ts::Int) = false

# Smoothed max/min of two (value, gradient) pairs. The gradient tracks (u, y, u_lo, u_hi). The
# value is the winning branch plus `2ε/(s + |d|)`, which equals `(s - |d|)/2` without the
# cancellation of `s` against `|d|` for a large `d`.
@inline function _smooth_max(
    xv::Float64, xg::NTuple{4, Float64}, yv::Float64, yg::NTuple{4, Float64}, ε::Float64,
)
    d = xv - yv
    s = hypot(d, 2 * sqrt(ε))
    w = 0.5
    delta = 0.0
    if !iszero(s)
        w = 0.5 * (1 + d / s)
        delta = 2 * ε / (s + abs(d))
    end
    return max(xv, yv) + delta, w .* xg .+ (1 - w) .* yg
end

@inline function _smooth_min(
    xv::Float64, xg::NTuple{4, Float64}, yv::Float64, yg::NTuple{4, Float64}, ε::Float64,
)
    d = xv - yv
    s = hypot(d, 2 * sqrt(ε))
    w = 0.5
    delta = 0.0
    if !iszero(s)
        w = 0.5 * (1 - d / s)
        delta = 2 * ε / (s + abs(d))
    end
    return min(xv, yv) - delta, w .* xg .+ (1 - w) .* yg
end

"""
    eval_control_row(kernel, u, y, y_lo, y_hi, u_lo, u_hi, u0, κ, ε)

Return `(r, ∂r/∂u, ∂r/∂y, ∂r/∂u_lo, ∂r/∂u_hi)` of the complementarity row of one
controller. `κ` has the sign of `∂y/∂u`. The base residual is
`u - clamp(clamp(u0, min(a, b), max(a, b)), u_lo, u_hi)` with
`a = u + κ(y_lo - y)` and `b = u + κ(y_hi - y)`.
"""
function eval_control_row(
    ::SmoothedBoxMCP,
    u::Float64, y::Float64, y_lo::Float64, y_hi::Float64,
    u_lo::Float64, u_hi::Float64, u0::Float64, κ::Float64, ε::Float64,
)
    a = u + κ * (y_lo - y)
    b = u + κ * (y_hi - y)
    if iszero(ε) && a == b
        # A zero-width band has no interior branch, and the smooth max and min split the tie
        # in half. Take the edge branch of the semismooth kernel.
        return eval_control_row(
            SemismoothBoxMCP(), u, y, y_lo, y_hi, u_lo, u_hi, u0, κ, ε,
        )
    end
    ga = (1.0, -κ, 0.0, 0.0)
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
    ::SemismoothBoxMCP,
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
    elseif u0 < lo || u0 > hi || lo >= hi
        # inner is an edge of the band: ∂inner/∂u = 1, ∂inner/∂y = -κ. A zero-width band has
        # no interior branch.
        return (u - inner, 0.0, κ, 0.0, 0.0)
    end
    return (u - inner, 1.0, 0.0, 0.0, 0.0)
end

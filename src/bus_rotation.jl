"""Rotation of the bus columns of a rectangular Jacobian into the frame of the bus voltage.

Let `V = e + jf`, `c = e / |V|` and `s = f / |V|`. The step `(de, df)` of a bus is
`(c dv - s dw, s dv + c dw)`. `dv` is the change along the voltage. `dw` is the change
across it. The system `J dx = r` becomes `(J R) y = r` with `dx = R y`. `R` is block
diagonal. In exact arithmetic the step does not change. The strong entries of `J R` stay on
the same pairs at every angle, so one elimination order serves all periods. A rejection of
the order stays possible, but it is rare.

`matrix` holds the values of `J R` on the pattern of `J`. A factorization of `matrix` needs
the `c` and `s` of its own values. [`_rotate_values!`](@ref) writes them, and a chord step
rotates back with them. A bus is not rotated in three cases: it is a REF bus (its columns
are `P` and `Q`), its voltage is zero or not finite, or its two columns have different
patterns. `usable` and the pair arrays depend on the pattern only, so workers share them.
"""
mutable struct BusRotation
    active::Bool
    usable::Vector{Bool}
    pair_start::Vector{Int}
    pair_e::Vector{Int}
    pair_f::Vector{Int}
    is_ref::Vector{Bool}
    rotates::Vector{Bool}
    c::Vector{Float64}
    s::Vector{Float64}
    matrix::SparseMatrixCSC{Float64, J_INDEX_TYPE}
end

# Test/bench switch: `false` leaves the bus columns of a rectangular solve unrotated.
const _USE_BUS_ROTATION = Ref(true)

"""A rotation that does nothing: polar, mixed CPB, or a rectangular cache with no order."""
function BusRotation()
    return BusRotation(
        false, Bool[], Int[1], Int[], Int[], Bool[], Bool[], Float64[], Float64[],
        SparseMatrixCSC{Float64, J_INDEX_TYPE}(
            0, 0, J_INDEX_TYPE[1], J_INDEX_TYPE[], Float64[]),
    )
end

"""The active rotation of the bus blocks `(2i - 1, 2i)` of `Jv`. It finds the entries of the
two columns of each bus once."""
function BusRotation(
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    bus_type::AbstractVector{PSY.ACBusTypes.Value},
)
    n_bus = length(bus_type)
    rows = SparseArrays.rowvals(Jv)
    usable = Vector{Bool}(undef, n_bus)
    pair_start = Vector{Int}(undef, n_bus + 1)
    pair_e = Int[]
    pair_f = Int[]
    for i in 1:n_bus
        pair_start[i] = length(pair_e) + 1
        e = SparseArrays.nzrange(Jv, 2i - 1)
        f = SparseArrays.nzrange(Jv, 2i)
        usable[i] = length(e) == length(f)
        for k in eachindex(e)
            if usable[i] && rows[e[k]] != rows[f[k]]
                usable[i] = false
            end
        end
        if usable[i]
            append!(pair_e, e)
            append!(pair_f, f)
        end
    end
    pair_start[n_bus + 1] = length(pair_e) + 1
    is_ref = Bool[t == PSY.ACBusTypes.REF for t in bus_type]
    return BusRotation(
        true, usable, pair_start, pair_e, pair_f, is_ref, falses(n_bus),
        ones(n_bus), zeros(n_bus), _with_own_values(Jv),
    )
end

_with_own_values(A::SparseMatrixCSC{Float64, J_INDEX_TYPE}) = SparseMatrixCSC(
    size(A)..., SparseArrays.getcolptr(A), SparseArrays.rowvals(A),
    copy(SparseArrays.nonzeros(A)))

"""A rotation for a worker: the pattern arrays are shared, the values are private."""
function _worker_rotation(rotation::BusRotation)
    return BusRotation(
        rotation.active, rotation.usable, rotation.pair_start, rotation.pair_e,
        rotation.pair_f, copy(rotation.is_ref), copy(rotation.rotates), copy(rotation.c),
        copy(rotation.s), _with_own_values(rotation.matrix),
    )
end

function _set_ref_buses!(
    rotation::BusRotation,
    bus_type::AbstractVector{PSY.ACBusTypes.Value},
)
    if rotation.active
        for i in eachindex(bus_type)
            rotation.is_ref[i] = bus_type[i] == PSY.ACBusTypes.REF
        end
    end
    return
end

"""Write `J R` into `rotation.matrix` for the voltages in the state `x`. Keep `c` and `s`.
`Jv` does not change. Return the matrix that `factor!` gets: `J R`, or `Jv` for an inactive
rotation."""
function _rotate_values!(
    rotation::BusRotation,
    Jv::SparseMatrixCSC{Float64, J_INDEX_TYPE},
    x::Vector{Float64},
)
    rotation.active || return Jv
    vals = SparseArrays.nonzeros(Jv)
    out = SparseArrays.nonzeros(rotation.matrix)
    n_bus = length(rotation.usable)
    if length(x) < 2 * n_bus || length(rotation.c) != n_bus ||
       length(rotation.s) != n_bus || length(rotation.rotates) != n_bus ||
       length(rotation.is_ref) != n_bus || length(rotation.pair_start) != n_bus + 1 ||
       length(vals) != length(out)
        error("The rotation does not fit the state or the Jacobian.")
    end
    colptr = SparseArrays.getcolptr(Jv)
    @inbounds for i in 1:n_bus
        e = x[2i - 1]
        f = x[2i]
        m = sqrt(e * e + f * f)
        rotate = rotation.usable[i] && !rotation.is_ref[i] && isfinite(m) && !iszero(m)
        rotation.rotates[i] = rotate
        if rotate
            c = e / m
            s = f / m
            rotation.c[i] = c
            rotation.s[i] = s
            for k in rotation.pair_start[i]:(rotation.pair_start[i + 1] - 1)
                p = rotation.pair_e[k]
                q = rotation.pair_f[k]
                out[p] = c * vals[p] + s * vals[q]
                out[q] = c * vals[q] - s * vals[p]
            end
        else
            for k in colptr[2i - 1]:(colptr[2i + 1] - 1)
                out[k] = vals[k]
            end
        end
    end
    tail = Int(colptr[2 * n_bus + 1])
    copyto!(out, tail, vals, tail, length(vals) - tail + 1)
    return rotation.matrix
end

"""Rotate the step `y` of `(J R) y = r` back to `dx = R y`. Use the `c` and `s` of
the last [`_rotate_values!`](@ref)."""
function _unrotate_step!(rotation::BusRotation, step::Vector{Float64})
    if rotation.active
        n_bus = length(rotation.rotates)
        if length(step) < 2 * n_bus || length(rotation.c) != n_bus ||
           length(rotation.s) != n_bus
            error("The rotation does not fit the step.")
        end
        @inbounds for i in 1:n_bus
            if rotation.rotates[i]
                y1 = step[2i - 1]
                y2 = step[2i]
                step[2i - 1] = rotation.c[i] * y1 - rotation.s[i] * y2
                step[2i] = rotation.s[i] * y1 + rotation.c[i] * y2
            end
        end
    end
    return
end

const _REUSED_PIVOTS = PNM.Pivoting.REUSED

# A grid of `side^2` buses with two columns each, as a column pattern. Bus `i` owns the
# columns `2i - 1, 2i`. Each slot is one column that couples to the buses of `touch[k]`.
function _bus_pattern(edges, n_bus::Int, touch::Vector{Vector{Int}} = Vector{Int}[])
    n = 2 * n_bus + length(touch)
    I = Int[]
    J = Int[]
    add!(i, j) = (push!(I, i); push!(J, j))
    for b in 1:n_bus, r in (2b - 1, 2b), c in (2b - 1, 2b)
        add!(r, c)
    end
    for (a, b) in edges, r in (2a - 1, 2a), c in (2b - 1, 2b)
        add!(r, c)
        add!(c, r)
    end
    for (k, buses) in enumerate(touch)
        s = 2 * n_bus + k
        add!(s, s)
        for b in buses, c in (2b - 1, 2b)
            add!(s, c)
            add!(c, s)
        end
    end
    return SparseArrays.sparse(I, J, true, n, n)
end

function _grid_edges(side::Int)
    edges = Tuple{Int, Int}[]
    id(x, y) = (y - 1) * side + x
    for y in 1:side, x in 1:side
        x < side && push!(edges, (id(x, y), id(x + 1, y)))
        y < side && push!(edges, (id(x, y), id(x, y + 1)))
    end
    return edges
end

function _bus_blocks(n_bus::Int, n_slots::Int)
    blocks = [[2b - 1, 2b] for b in 1:n_bus]
    for k in 1:n_slots
        push!(blocks, [2 * n_bus + k])
    end
    return blocks
end

# Entries of L and U of a symmetric-pattern elimination in `order`, from the definition.
function _fill_count(pattern, order::Vector{Int})
    n = size(pattern, 1)
    adjacent = [Set{Int}() for _ in 1:n]
    rows = SparseArrays.rowvals(pattern)
    for j in 1:n, e in SparseArrays.nzrange(pattern, j)
        i = rows[e]
        if i != j
            push!(adjacent[i], j)
            push!(adjacent[j], i)
        end
    end
    done = falses(n)
    total = n
    for v in order
        later = [u for u in adjacent[v] if !done[u]]
        total += 2 * length(later)
        for a in later, b in later
            a != b && push!(adjacent[a], b)
        end
        done[v] = true
    end
    return total
end

# Fillers of delayed block `s` from the definition: the neighbors that are not delayed and
# the delayed neighbors of lower index.
function _fillers(pattern, blocks, delayed, s::Int)
    block_of = zeros(Int, size(pattern, 1))
    for (b, columns) in enumerate(blocks), c in columns
        block_of[c] = b
    end
    rows = SparseArrays.rowvals(pattern)
    neighbors = Set{Int}()
    for j in 1:size(pattern, 2), e in SparseArrays.nzrange(pattern, j)
        a, b = block_of[rows[e]], block_of[j]
        a == s && b != s && push!(neighbors, b)
        b == s && a != s && push!(neighbors, a)
    end
    return [u for u in neighbors if !(u in delayed) || u < s]
end

function _block_positions(order, blocks)
    block_of = zeros(Int, length(order))
    for (b, columns) in enumerate(blocks), c in columns
        block_of[c] = b
    end
    position = Dict{Int, Int}()
    for (i, c) in enumerate(order)
        get!(position, block_of[c], i)
    end
    return position
end

function _check_order(pattern, blocks, delayed)
    order = PF.elimination_order(pattern, blocks, delayed)
    n = size(pattern, 1)
    @test sort(order) == 1:n
    for columns in blocks
        at = [findfirst(==(c), order) for c in columns]
        @test at == first(at):(first(at) + length(columns) - 1)
        @test order[at] == columns
    end
    position = _block_positions(order, blocks)
    for s in delayed
        fillers = _fillers(pattern, blocks, delayed, s)
        isempty(fillers) && continue
        @test all(f -> position[f] < position[s], fillers)
    end
    return order
end

@testset "elimination order: permutation, adjacent bus columns, delayed slots" begin
    side = 12
    n_bus = side^2
    rng = Random.MersenneTwister(7)
    touch = [sort(unique(rand(rng, 1:n_bus, 3))) for _ in 1:25]
    pattern = _bus_pattern(_grid_edges(side), n_bus, touch)
    blocks = _bus_blocks(n_bus, length(touch))
    delayed = collect((n_bus + 1):(n_bus + length(touch)))
    _check_order(pattern, blocks, delayed)
    _check_order(pattern, blocks, Int[])
end

@testset "elimination order: fill against AMD and against slots at the end" begin
    side = 14
    n_bus = side^2
    rng = Random.MersenneTwister(11)
    # A control row couples a bus and a neighbor of it: a device and the bus it regulates.
    touch = [(b = rand(rng, 1:(n_bus - 1)); [b, b + 1]) for _ in 1:40]
    n_slots = length(touch)
    pattern = _bus_pattern(_grid_edges(side), n_bus, touch)
    blocks = _bus_blocks(n_bus, n_slots)
    delayed = collect((n_bus + 1):(n_bus + n_slots))
    n = size(pattern, 1)

    ours = _fill_count(pattern, PF.elimination_order(pattern, blocks, delayed))
    amd = _fill_count(pattern, PNM.amd_order(pattern))
    last_columns = (n - n_slots + 1):n
    at_end = _fill_count(
        pattern,
        vcat([c for c in PNM.amd_order(pattern) if c <= n - n_slots],
            collect(last_columns)))
    @test ours < at_end

    plain_pattern = _bus_pattern(_grid_edges(side), n_bus)
    plain = _fill_count(plain_pattern,
        PF.elimination_order(plain_pattern, _bus_blocks(n_bus, 0)))
    plain_amd = _fill_count(plain_pattern, PNM.amd_order(plain_pattern))
    @test plain <= 1.1 * plain_amd
    # AMD alone can leave a slot without a pivot: the delay costs some fill.
    @test ours <= 1.5 * amd
end

function _couple(pattern, pairs)
    n = size(pattern, 1)
    I = [p[k] for p in pairs for k in (1, 2)]
    J = [p[3 - k] for p in pairs for k in (1, 2)]
    return pattern .| SparseArrays.sparse(I, J, true, n, n)
end

@testset "elimination order: delayed blocks that depend on each other" begin
    # Block 1 is a bus. Slot 2 touches only slot 3, and slot 3 also touches the bus.
    pattern = _bus_pattern(Tuple{Int, Int}[], 1, [Int[], [1]])
    pattern = _couple(pattern, [(3, 4)])
    blocks = _bus_blocks(1, 2)
    order = _check_order(pattern, blocks, [2, 3])
    position = _block_positions(order, blocks)
    @test position[3] > position[2]
    @test position[3] > position[1]

    # A chain of three delayed blocks, 2 - 3 - 4. Only the last one touches the bus.
    pattern = _bus_pattern(Tuple{Int, Int}[], 1, [Int[], Int[], [1]])
    pattern = _couple(pattern, [(3, 4), (4, 5)])
    blocks = _bus_blocks(1, 3)
    order = _check_order(pattern, blocks, [2, 3, 4])
    position = _block_positions(order, blocks)
    @test position[2] < position[3] < position[4]
    @test position[1] < position[4]
end

@testset "elimination order: random graphs, delayed blocks, several components" begin
    for seed in 1:20
        rng = Random.MersenneTwister(seed)
        n_bus = rand(rng, 3:40)
        edges = [(a, b) for a in 1:n_bus for b in (a + 1):n_bus if rand(rng) < 2.0 / n_bus]
        n_slots = rand(rng, 0:8)
        touch = [sort(unique(rand(rng, 1:n_bus, rand(rng, 0:3)))) for _ in 1:n_slots]
        pattern = _bus_pattern(edges, n_bus, touch)
        n = size(pattern, 1)
        # Random slot-to-slot couplings, as in groups of controls.
        extra_i, extra_j = Int[], Int[]
        for a in 1:n_slots, b in (a + 1):n_slots
            if rand(rng) < 0.3
                push!(extra_i, 2 * n_bus + a, 2 * n_bus + b)
                push!(extra_j, 2 * n_bus + b, 2 * n_bus + a)
            end
        end
        pattern = pattern .| SparseArrays.sparse(extra_i, extra_j, true, n, n)
        blocks = _bus_blocks(n_bus, n_slots)
        delayed = shuffle(rng, collect((n_bus + 1):(n_bus + n_slots)))
        _check_order(pattern, blocks, delayed)
    end
end

@testset "elimination order: small and degenerate inputs" begin
    # Size 1.
    one_block = SparseArrays.sparse([1], [1], true, 1, 1)
    @test PF.elimination_order(one_block, [[1]]) == [1]
    @test PF.elimination_order(one_block, [[1]], [1]) == [1]
    # One bus with two slots.
    pattern = _bus_pattern(Tuple{Int, Int}[], 1, [[1], [1]])
    order = _check_order(pattern, _bus_blocks(1, 2), [2, 3])
    @test order == [1, 2, 3, 4]
    # Slots with no bus are ordinary blocks.
    pattern = _bus_pattern(Tuple{Int, Int}[], 1, [Int[], Int[]])
    @test sort(PF.elimination_order(pattern, _bus_blocks(1, 2), [2, 3])) == 1:4
    # Two components.
    pattern = _bus_pattern([(1, 2), (3, 4)], 4, [[1], [4]])
    _check_order(pattern, _bus_blocks(4, 2), [5, 6])
    # Errors.
    @test_throws ArgumentError PF.elimination_order(pattern, [[1, 2]], Int[])
    @test_throws ArgumentError PF.elimination_order(
        one_block, [[1], [1]], Int[])
    @test_throws ArgumentError PF.elimination_order(one_block, [[1]], [1, 1])
    @test_throws DimensionMismatch PF.elimination_order(
        SparseArrays.sparse([1], [1], true, 2, 1), [[1]], Int[])
end

# The slot rows are identity rows in the build matrix, as in the power flow. A released row
# has a zero diagonal and couples to its buses.
function _slot_matrices(pattern, n_bus, n_slots, rng)
    n = size(pattern, 1)
    rows = SparseArrays.rowvals(pattern)
    build = SparseArrays.SparseMatrixCSC{Float64, Int}(
        n, n, copy(pattern.colptr), copy(rows), zeros(length(rows)))
    released = copy(build)
    slot_start = 2 * n_bus
    for j in 1:n, e in SparseArrays.nzrange(pattern, j)
        i = rows[e]
        value = randn(rng)
        in_slot_row = i > slot_start
        if i == j && in_slot_row
            SparseArrays.nonzeros(build)[e] = 1.0
            SparseArrays.nonzeros(released)[e] = 0.0
        elseif i == j
            SparseArrays.nonzeros(build)[e] = 4.0 + abs(value)
            SparseArrays.nonzeros(released)[e] = 4.0 + abs(value)
        elseif in_slot_row
            SparseArrays.nonzeros(build)[e] = 0.0
            SparseArrays.nonzeros(released)[e] = 0.5 + abs(value)
        else
            SparseArrays.nonzeros(build)[e] = 0.3 * value
            SparseArrays.nonzeros(released)[e] = 0.3 * value
        end
    end
    return build, released
end

@testset "elimination order: released rows with a zero diagonal reuse the pivots" begin
    side = 10
    n_bus = side^2
    rng = Random.MersenneTwister(3)
    touch = [sort(unique(rand(rng, 1:n_bus, 3))) for _ in 1:30]
    n_slots = length(touch)
    pattern = _bus_pattern(_grid_edges(side), n_bus, touch)
    blocks = _bus_blocks(n_bus, n_slots)
    delayed = collect((n_bus + 1):(n_bus + n_slots))
    build, released = _slot_matrices(pattern, n_bus, n_slots, rng)
    backend = PNM.linear_solver_backend("KLU")
    b = randn(rng, size(build, 1))

    cache = PNM.LinearSolverCache(backend, build)
    PNM.remember_order!(
        cache, build; last_columns = PF.elimination_order(pattern, blocks, delayed))
    held = PNM.worker_cache(cache)
    PNM.start_sequence!(held)
    @test PNM.factor!(held, build) == _REUSED_PIVOTS
    PNM.start_sequence!(held)
    @test PNM.factor!(held, released) == _REUSED_PIVOTS
    x = PNM.solve!(held, copy(b))
    @test isapprox(Matrix(released) * x, b; atol = 1e-8)
end

# Dense matrix on the columns of `_bus_pattern`. Each slot `(r, t)` has its row at bus `r`
# and its column at bus `t`; its diagonal is zero. A bus of degree `d` has a diagonal block
# of size about `1.5 (d + 1)`, so the inverse does not decay below the test tolerance.
function _slot_dense(n_bus, edges, slots, rng)
    n = 2 * n_bus + length(slots)
    A = zeros(n, n)
    degree = zeros(n_bus)
    for (a, b) in edges
        degree[a] += 1
        degree[b] += 1
    end
    for b in 1:n_bus
        A[(2b - 1):(2b), (2b - 1):(2b)] = randn(rng, 2, 2) + 1.5 * (degree[b] + 1) * I
    end
    for (a, b) in edges
        A[(2a - 1):(2a), (2b - 1):(2b)] = randn(rng, 2, 2)
        A[(2b - 1):(2b), (2a - 1):(2a)] = randn(rng, 2, 2)
    end
    for (k, (r, t)) in enumerate(slots)
        A[2 * n_bus + k, 2r - 1] = 1.0
        A[2t, 2 * n_bus + k] = -1.0
    end
    return A
end

# The pivot of each slot after the columns before it in the order of `elimination_order`:
# `a_ss - A_sE inv(A_EE) A_Es`.
function _slot_pivots(A, n_bus, n_slots)
    n = size(A, 1)
    pattern = SparseArrays.sparse(A .!= 0) .| SparseArrays.sparse(1:n, 1:n, true, n, n)
    blocks = _bus_blocks(n_bus, n_slots)
    delayed = collect((n_bus + 1):(n_bus + n_slots))
    order = PF.elimination_order(pattern, blocks, delayed)
    pivots = Float64[]
    for k in 1:n_slots
        s = 2 * n_bus + k
        before = order[1:(findfirst(==(s), order) - 1)]
        push!(pivots, abs(A[s, s] - dot(A[s, before], A[before, before] \ A[before, s])))
    end
    return pivots, order
end

@testset "elimination order: a remote slot has a nonzero pivot" begin
    rng = Random.MersenneTwister(1)
    # Remote ends of a path, and two leaves of a star.
    path = [(i, i + 1) for i in 1:9]
    pivots, _ = _slot_pivots(_slot_dense(10, path, [(1, 10)], rng), 10, 1)
    @test only(pivots) > 1e-9
    star = [(1, i) for i in 2:8]
    pivots, _ = _slot_pivots(_slot_dense(8, star, [(2, 3)], rng), 8, 1)
    @test only(pivots) > 1e-9
    # Random trees and trees with loops: one remote slot each.
    for extra in (0, 3), seed in 1:60
        rng = Random.MersenneTwister(seed)
        n_bus = 14
        edges = [(i, rand(rng, 1:(i - 1))) for i in 2:n_bus]
        for _ in 1:extra
            a, b = rand(rng, 1:n_bus), rand(rng, 1:n_bus)
            a != b && push!(edges, (a, b))
        end
        slots = [(rand(rng, 1:n_bus), rand(rng, 1:n_bus))]
        pivots, _ = _slot_pivots(_slot_dense(n_bus, edges, slots, rng), n_bus, 1)
        @test only(pivots) > 1e-12
    end
end

@testset "elimination order: a local slot keeps its place, two components" begin
    # A local slot touches two adjacent buses: it comes directly after the later of them.
    rng = Random.MersenneTwister(2)
    path = [(i, i + 1) for i in 1:9]
    A = _slot_dense(10, path, [(4, 5)], rng)
    pivots, order = _slot_pivots(A, 10, 1)
    @test only(pivots) > 1e-9
    blocks = _bus_blocks(10, 1)
    position = _block_positions(order, blocks)
    @test position[11] == maximum(position[b] for b in (4, 5)) + 2
    # Two components 1-2 and 3-4. The slot touches buses 1 and 4: it follows both.
    pattern = _bus_pattern([(1, 2), (3, 4)], 4, [[1, 4]])
    blocks = _bus_blocks(4, 1)
    order = _check_order(pattern, blocks, [5])
    position = _block_positions(order, blocks)
    @test all(position[5] > position[b] for b in 1:4)
    # A third component stays out of the claim: only the touched components come before.
    pattern = _bus_pattern([(1, 2), (3, 4), (5, 6)], 6, [[1, 4]])
    blocks = _bus_blocks(6, 1)
    order = _check_order(pattern, blocks, [7])
    position = _block_positions(order, blocks)
    @test all(position[7] > position[b] for b in 1:4)
end

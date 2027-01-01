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

_node_graph(edges, n::Int) = SparseArrays.sparse(
    [e[k] for e in edges for k in (1, 2)], [e[3 - k] for e in edges for k in (1, 2)],
    true, n, n)

_expand_buses(order) = [2b - k for b in order for k in (1, 0)]

# The greedy minimum fill order from the definition: count the missing edges of each node.
function _exact_minimum_fill(graph)
    n = size(graph, 1)
    adjacent = [Set(SparseArrays.findnz(graph[:, i])[1]) for i in 1:n]
    left = Set(1:n)
    order = Int[]
    while !isempty(left)
        missing_edges(v) =
            count(((a, b),) -> a < b && !(b in adjacent[a]),
                Iterators.product(adjacent[v], adjacent[v]))
        v = argmin(v -> (missing_edges(v), v), left)
        for a in adjacent[v]
            union!(adjacent[a], adjacent[v])
            delete!(adjacent[a], a)
            delete!(adjacent[a], v)
        end
        delete!(left, v)
        push!(order, v)
    end
    return order
end

@testset "elimination order: fill against exact minimum fill and slots at the end" begin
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
    buses_only = _bus_pattern(_grid_edges(side), n_bus)
    bus_order = PF.elimination_order(buses_only, _bus_blocks(n_bus, 0))
    at_end = _fill_count(pattern, vcat(bus_order, (n - n_slots + 1):n))
    @test ours < at_end

    bus_reference =
        _expand_buses(_exact_minimum_fill(_node_graph(_grid_edges(side), n_bus)))
    reference = _fill_count(buses_only, bus_reference)
    @test _fill_count(buses_only, bus_order) <= 1.1 * reference
end

@testset "minimum fill order: permutations and fill on random graphs" begin
    ours, reference = 0, 0
    for seed in 1:40
        rng = Random.MersenneTwister(seed)
        n = rand(rng, 1:60)
        edges = [(a, b) for a in 1:n for b in (a + 1):n if rand(rng) < 3.0 / n]
        graph = _node_graph(edges, n)
        order = PF.minimum_fill_order(graph)
        @test sort(order) == 1:n
        @test order == PF.minimum_fill_order(graph)
        pattern = _bus_pattern(edges, n)
        ours += _fill_count(pattern, _expand_buses(order))
        reference += _fill_count(pattern, _expand_buses(_exact_minimum_fill(graph)))
    end
    @test ours <= 1.03 * reference
    # A tree and a cycle: no fill, and one new edge for each eliminated node.
    path = _node_graph([(i, i + 1) for i in 1:29], 30)
    @test _fill_count(path .| LinearAlgebra.I(30), PF.minimum_fill_order(path)) ==
          30 + 2 * 29
    # Equal nodes: a complete graph.
    full = SparseArrays.sparse(trues(12, 12))
    @test sort(PF.minimum_fill_order(full)) == 1:12
    # Several components, one node without neighbors, and no nodes.
    @test sort(PF.minimum_fill_order(_node_graph([(1, 2), (4, 5)], 5))) == 1:5
    @test isempty(PF.minimum_fill_order(SparseArrays.spzeros(Bool, 0, 0)))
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

@testset "minimum fill order: dense nodes go last" begin
    # A grid of 2500 nodes and one node joined to 800 of them: above 10 sqrt(n).
    n = 2501
    edges = vcat(_grid_edges(50), [(b, n) for b in 1:800])
    # The dense node has the lowest index, so its place does not come from the index.
    renumber(i) = mod1(i + 1, n)
    graph = _node_graph([(renumber(a), renumber(b)) for (a, b) in edges], n)
    order = PF.minimum_fill_order(graph)
    @test sort(order) == 1:n
    @test last(order) == 1
end

@testset "minimum fill order: the graph is square" begin
    @test_throws DimensionMismatch PF.minimum_fill_order(SparseArrays.sparse(trues(2, 3)))
    @test_throws DimensionMismatch PF.minimum_fill_order(SparseArrays.sparse(trues(3, 2)))
end

@testset "elimination order: a delayed neighbor in another subtree" begin
    # A star with center bus 1. Slot 1 touches bus 2. The row of slot 2 couples to slot 1 and
    # its column to bus 3. The two buses lie in different subtrees below the center.
    rng = Random.MersenneTwister(5)
    A = _slot_dense(4, [(1, 2), (1, 3), (1, 4)], [(2, 2), (3, 3)], rng)
    s5, s6 = 9, 10
    A[s5, :] .= 0.0
    A[:, s5] .= 0.0
    A[s6, :] .= 0.0
    A[:, s6] .= 0.0
    A[s5, 3] = 1.0
    A[3, s5] = -1.0
    A[s6, s5] = 1.0
    A[6, s6] = -1.0
    pivots, _ = _slot_pivots(A, 4, 2)
    @test all(>(1e-9), pivots)
end

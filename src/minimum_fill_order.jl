"""
    minimum_fill_order(graph::SparseMatrixCSC) -> Vector{Int}

An elimination order of the nodes of `graph` with little fill. `graph` is symmetric, and its
diagonal does not count. The order depends on `graph` only.

Each step eliminates the node with the lowest score: an approximation of the new edges between
its neighbors, divided by the number of equal nodes that it stands for. Of two nodes with the
same score, the one that changed last goes first. The start score of a node is its degree: a
node of degree 1 and a node with no fill have the same score.

A node with more than `max(16, 10 sqrt(n))` neighbors goes last, after all other nodes, in
the order of its index. The other nodes get the order of the graph without these nodes.

The score is the approximate minimum mean local fill of Rothberg and Eisenstat (1998), on the
quotient graph of Amestoy, Davis and Duff (1996). An eliminated node becomes an element, which
stands for the clique of its neighbors, so the memory does not grow with the fill. Nodes with
equal neighbors are merged before the first step (Ashcraft, 1995) and in each step.
"""
function minimum_fill_order(graph::SparseMatrixCSC)::Vector{Int}
    size(graph, 1) == size(graph, 2) ||
        throw(DimensionMismatch("graph must be square; got $(size(graph))"))
    dense = _dense_nodes(graph)
    if isempty(dense)
        return _sparse_order(graph)
    end
    keep = setdiff(1:size(graph, 1), dense)
    return vcat(keep[_sparse_order(graph[keep, keep])], dense)
end

# The nodes with more neighbors than the dense limit of AMD. Each elimination of a neighbor
# reads all neighbors of such a node, so the time grows with the square of its degree.
function _dense_nodes(graph::SparseMatrixCSC)::Vector{Int}
    n = size(graph, 1)
    limit = max(16, floor(Int, 10 * sqrt(n)))
    rows = SparseArrays.rowvals(graph)
    return findall(
        j -> count(e -> rows[e] != j, SparseArrays.nzrange(graph, j)) > limit, 1:n)
end

function _sparse_order(graph::SparseMatrixCSC)::Vector{Int}
    q = QuotientGraph(graph)
    n = length(q.weight)
    _merge_equal_columns!(q)
    for i in n:-1:1
        if !iszero(q.weight[i])
            _set_score!(q, i, q.degree[i])
        end
    end
    order = Int[]
    sizehint!(order, n)
    while length(order) < n
        pivot = _pop_lowest!(q)
        _eliminate!(q, pivot)
        node = pivot
        while !iszero(node)
            push!(order, node)
            node = q.next_merged[node]
        end
    end
    return order
end

# The slot `start[i]:(start[i] + n_adjacent[i] - 1)` of `adjacent` holds the elements of the
# node `i` first, then its other neighbors. The slot never grows: a new element takes the
# place of the pivot or of an older element.
struct QuotientGraph
    start::Vector{Int}
    n_elements::Vector{Int}
    n_adjacent::Vector{Int}
    adjacent::Vector{Int}
    # The number of nodes that `i` stands for. Zero when `i` is merged into another node or
    # eliminated.
    weight::Vector{Int}
    next_merged::Vector{Int}
    last_merged::Vector{Int}
    # The nodes of element `e` are `members[first_member[e]:last_member[e]]`.
    members::Vector{Int}
    first_member::Vector{Int}
    last_member::Vector{Int}
    absorbed::Vector{Bool}
    # The weight of an element, and of its part outside the present clique.
    size::Vector{Int}
    outside::Vector{Int}
    outside_stamp::Vector{Int}
    # A limit of the weight of the neighbors. During a step: of those outside the clique.
    degree::Vector{Int}
    # Twice the pairs of neighbors that the older elements of a node connect, and the weight
    # of its neighbors that are in no element.
    connected::Vector{Int}
    direct::Vector{Int}
    # `mark[i] == stamp[]` marks a set of nodes. A new stamp empties the set.
    mark::Vector{Int}
    stamp::Base.RefValue{Int}
    hash::Vector{UInt}
    clique::Vector{Int}
    n_left::Base.RefValue{Int}
    # The nodes by score: a doubly linked list for each bucket, the last change first.
    score::Vector{Int}
    first_node::Vector{Int}
    next_node::Vector{Int}
    previous_node::Vector{Int}
    lowest::Base.RefValue{Int}
end

function QuotientGraph(graph::SparseMatrixCSC)
    n = size(graph, 1)
    rows = SparseArrays.rowvals(graph)
    start = Vector{Int}(undef, n)
    degree = Vector{Int}(undef, n)
    adjacent = Int[]
    sizehint!(adjacent, length(rows))
    for j in 1:n
        start[j] = length(adjacent) + 1
        for e in SparseArrays.nzrange(graph, j)
            if rows[e] != j
                push!(adjacent, rows[e])
            end
        end
        degree[j] = length(adjacent) + 1 - start[j]
    end
    return QuotientGraph(
        start, zeros(Int, n), copy(degree), adjacent, ones(Int, n), zeros(Int, n),
        collect(1:n), sizehint!(Int[], 4 * n), zeros(Int, n), zeros(Int, n),
        fill(false, n), zeros(Int, n), zeros(Int, n), zeros(Int, n), degree,
        zeros(Int, n), zeros(Int, n), zeros(Int, n), Ref(0), zeros(UInt, n), Int[],
        Ref(n), zeros(Int, n), zeros(Int, _bucket(n, typemax(Int))), zeros(Int, n),
        zeros(Int, n), Ref(1),
    )
end

# A bucket holds one score up to `n`, and a range of scores above it. The buckets above `n`
# are wide, so `_pop_lowest!` searches them.
function _bucket(n::Int, score::Int)::Int
    if score <= n
        return score + 1
    end
    return n + 2 + min(n, div(score - n, max(1, div(n, 8))))
end

function _set_score!(q::QuotientGraph, i::Int, score::Int)
    b = _bucket(length(q.weight), score)
    @inbounds begin
        head = q.first_node[b]
        q.score[i] = score
        q.next_node[i] = head
        q.previous_node[i] = 0
        if !iszero(head)
            q.previous_node[head] = i
        end
        q.first_node[b] = i
    end
    q.lowest[] = min(q.lowest[], b)
    return
end

function _remove!(q::QuotientGraph, i::Int)
    @inbounds begin
        before, after = q.previous_node[i], q.next_node[i]
        if iszero(before)
            q.first_node[_bucket(length(q.weight), q.score[i])] = after
        else
            q.next_node[before] = after
        end
        if !iszero(after)
            q.previous_node[after] = before
        end
    end
    return
end

function _pop_lowest!(q::QuotientGraph)::Int
    b = q.lowest[]
    while iszero(q.first_node[b])
        b += 1
    end
    q.lowest[] = b
    best = q.first_node[b]
    if b > length(q.weight) + 1
        i = q.next_node[best]
        while !iszero(i)
            if q.score[i] < q.score[best]
                best = i
            end
            i = q.next_node[i]
        end
    end
    _remove!(q, best)
    return best
end

# Eliminate `pivot`: its neighbors become the element `pivot`. Their degrees and scores
# change, and nodes with equal neighbors merge.
function _eliminate!(q::QuotientGraph, pivot::Int)
    clique_weight = _collect_clique!(q, pivot)
    q.n_left[] -= q.weight[pivot]
    q.weight[pivot] = 0
    q.size[pivot] = clique_weight
    q.first_member[pivot] = length(q.members) + 1
    append!(q.members, q.clique)
    q.last_member[pivot] = length(q.members)
    _measure_outside!(q)
    for i in q.clique
        _remove!(q, i)
        _update_node!(q, i, pivot)
    end
    _merge_equal_nodes!(q)
    for i in q.clique
        if !iszero(q.weight[i])
            _set_score!(q, i, _fill_score!(q, i, clique_weight))
        end
    end
    return
end

# The score of node `i` of the present clique, and its new degree. The fill counts twice the
# pairs of neighbors with at least one outside the clique, without the connected pairs.
function _fill_score!(q::QuotientGraph, i::Int, clique_weight::Int)::Int
    w = q.weight[i]
    d = q.degree[i]
    fill = d * (d - 1 + 2 * clique_weight) - q.connected[i] - 2 * w * q.direct[i]
    if d + clique_weight > q.n_left[]
        d = q.n_left[] - w
        inside = clique_weight - w
        fill = min(fill, d * (d - 1) - inside * (inside - 1))
        q.degree[i] = d
    else
        q.degree[i] = d + clique_weight - w
    end
    return max(1, div(fill, w))
end

# The neighbors of `pivot` go to `q.clique`, marked with the present stamp. The elements of
# `pivot` are absorbed. Returns the weight of the clique.
function _collect_clique!(q::QuotientGraph, pivot::Int)
    empty!(q.clique)
    q.stamp[] += 1
    q.mark[pivot] = q.stamp[]
    total = 0
    first_entry = q.start[pivot]
    last_element = first_entry + q.n_elements[pivot] - 1
    @inbounds for k in first_entry:last_element
        e = q.adjacent[k]
        q.absorbed[e] && continue
        q.absorbed[e] = true
        for m in q.first_member[e]:q.last_member[e]
            total += _add_to_clique!(q, q.members[m])
        end
    end
    @inbounds for k in (last_element + 1):(first_entry + q.n_adjacent[pivot] - 1)
        total += _add_to_clique!(q, q.adjacent[k])
    end
    return total
end

@inline function _add_to_clique!(q::QuotientGraph, i::Int)
    @inbounds if iszero(q.weight[i]) || q.mark[i] == q.stamp[]
        return 0
    end
    @inbounds q.mark[i] = q.stamp[]
    push!(q.clique, i)
    return @inbounds q.weight[i]
end

# `q.outside[e]` is the weight of element `e` without the clique, for each element of the
# nodes of the clique.
function _measure_outside!(q::QuotientGraph)
    stamp = q.stamp[]
    @inbounds for i in q.clique
        for k in q.start[i]:(q.start[i] + q.n_elements[i] - 1)
            e = q.adjacent[k]
            q.absorbed[e] && continue
            if q.outside_stamp[e] != stamp
                q.outside_stamp[e] = stamp
                q.outside[e] = q.size[e]
            end
            q.outside[e] -= q.weight[i]
        end
    end
    return
end

# Drop the absorbed elements and the nodes that the clique connects from the slot of `i`, and
# add the element `pivot`. An element inside the clique is absorbed too.
function _update_node!(q::QuotientGraph, i::Int, pivot::Int)
    adjacent = q.adjacent
    stamp = q.stamp[]
    first_entry = q.start[i]
    last_element = first_entry + q.n_elements[i] - 1
    last_entry = first_entry + q.n_adjacent[i] - 1
    next = first_entry
    in_elements = 0
    connected = 0
    hash = UInt(pivot)
    @inbounds for k in first_entry:last_element
        e = adjacent[k]
        q.absorbed[e] && continue
        x = q.outside[e]
        if iszero(x)
            q.absorbed[e] = true
            continue
        end
        in_elements += x
        connected += x * (2 * q.size[e] - x - 1)
        hash += UInt(e)
        adjacent[next] = e
        next += 1
    end
    first_direct = next
    direct = 0
    @inbounds for k in (last_element + 1):last_entry
        j = adjacent[k]
        if iszero(q.weight[j]) || q.mark[j] == stamp
            continue
        end
        direct += q.weight[j]
        hash += UInt(j)
        adjacent[next] = j
        next += 1
    end
    next <= last_entry ||
        error("minimum_fill_order: the graph is not symmetric at node $i.")
    @inbounds adjacent[next] = adjacent[first_direct]
    @inbounds adjacent[first_direct] = pivot
    q.n_elements[i] = first_direct - first_entry + 1
    q.n_adjacent[i] = next - first_entry + 1
    q.hash[i] = hash
    if q.degree[i] < in_elements + direct
        # A neighbor in two elements counted twice, so the connected pairs are not known.
        q.connected[i] = 0
        q.direct[i] = 0
    else
        q.degree[i] = in_elements + direct
        q.connected[i] = connected
        q.direct[i] = direct
    end
    return
end

# Node `i` stands for `j` from now on.
function _merge!(q::QuotientGraph, i::Int, j::Int)
    q.weight[i] += q.weight[j]
    q.weight[j] = 0
    q.next_merged[q.last_merged[i]] = j
    q.last_merged[i] = q.last_merged[j]
    return
end

# Nodes of the clique with the same elements and the same other neighbors stay equal until
# their elimination, so one node stands for all of them.
function _merge_equal_nodes!(q::QuotientGraph)
    clique = q.clique
    sort!(clique; by = i -> q.hash[i])
    @inbounds for a in eachindex(clique)
        i = clique[a]
        iszero(q.weight[i]) && continue
        marked = false
        for b in (a + 1):length(clique)
            j = clique[b]
            q.hash[j] == q.hash[i] || break
            if iszero(q.weight[j]) || q.n_adjacent[j] != q.n_adjacent[i] ||
               q.n_elements[j] != q.n_elements[i]
                continue
            end
            if !marked
                _mark_slot!(q, i)
                marked = true
            end
            if _slot_is_marked(q, j)
                _merge!(q, i, j)
            end
        end
    end
    return
end

# Merge adjacent nodes with the same neighbors before the first step.
function _merge_equal_columns!(q::QuotientGraph)
    n = length(q.weight)
    for i in 1:n
        q.hash[i] = UInt(i)
        for k in q.start[i]:(q.start[i] + q.n_adjacent[i] - 1)
            q.hash[i] += UInt(q.adjacent[k])
        end
    end
    for i in 1:n
        iszero(q.weight[i]) && continue
        marked = false
        for k in q.start[i]:(q.start[i] + q.n_adjacent[i] - 1)
            j = q.adjacent[k]
            if j < i || iszero(q.weight[j]) || q.hash[j] != q.hash[i] ||
               q.n_adjacent[j] != q.n_adjacent[i]
                continue
            end
            if !marked
                _mark_slot!(q, i)
                q.mark[i] = q.stamp[]
                marked = true
            end
            if _slot_is_marked(q, j)
                _merge!(q, i, j)
            end
        end
    end
    for i in 1:n
        q.degree[i] = 0
        for k in q.start[i]:(q.start[i] + q.n_adjacent[i] - 1)
            q.degree[i] += q.weight[q.adjacent[k]]
        end
    end
    return
end

function _mark_slot!(q::QuotientGraph, i::Int)
    q.stamp[] += 1
    @inbounds for k in q.start[i]:(q.start[i] + q.n_adjacent[i] - 1)
        q.mark[q.adjacent[k]] = q.stamp[]
    end
    return
end

function _slot_is_marked(q::QuotientGraph, j::Int)
    @inbounds for k in q.start[j]:(q.start[j] + q.n_adjacent[j] - 1)
        q.mark[q.adjacent[k]] == q.stamp[] || return false
    end
    return true
end

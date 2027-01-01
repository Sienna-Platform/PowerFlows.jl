"""
    elimination_order(pattern, blocks, delayed = Int[]) -> Vector{Int}

Make the order of the columns of the square sparse matrix `pattern` for an LU factorization.
Only the structure of `pattern` counts. The order is complete: give it to
`PNM.remember_order!` as `last_columns`.

`blocks[b]` holds the columns of block `b`. The blocks partition `1:size(pattern, 1)`. The
columns of one block stay adjacent, in the order of `blocks[b]`. The function orders the
graph of the blocks, not the columns. It applies `minimum_fill_order`, then takes the postorder
of the elimination tree of that order.

`delayed` lists blocks whose diagonal entry can be zero. Such a block has no pivot until the
blocks that fill its diagonal are eliminated. These fillers are its neighbors that are not
delayed, and its delayed neighbors of lower index. A delayed block comes directly after its
anchor: the lowest common ancestor of its ordinary neighbors in the elimination tree. The
diagonal of the block can be nonzero only when a row bus and a column bus of the block are
connected inside the eliminated set, and this is true from the anchor on. When the neighbors
lie in several components, the anchor is the last root of these components. A delayed
neighbor of lower index counts with its anchor as one more ordinary neighbor. A delayed block
with no filler is an ordinary block: it has no neighbor that is not delayed and no delayed
neighbor of lower index.

With several delayed blocks, the rule does not guarantee a nonzero pivot. For example, two
blocks can share one column bus while a third block separates them. `PNM.factor!` then takes
another pivot.

The time is near linear in the number of entries of `pattern` for a network.
"""
function elimination_order(
    pattern::SparseMatrixCSC,
    blocks::AbstractVector{<:AbstractVector{<:Integer}},
    delayed::AbstractVector{<:Integer} = Int[],
)::Vector{Int}
    n = size(pattern, 1)
    size(pattern, 2) == n ||
        throw(DimensionMismatch("pattern must be square; got $(size(pattern))"))
    n_blocks = length(blocks)
    block_of = _block_of(n, blocks)
    graph = _block_graph(pattern, block_of, n_blocks)
    declared = _delayed_flags(n_blocks, delayed)
    fills = _delayed_with_fillers(declared, graph)
    ordinary = findall(!, fills)
    order, parent = _order_blocks(graph, ordinary)
    block_order = _insert_delayed(graph, order, parent, fills)
    columns = Int[]
    sizehint!(columns, n)
    for b in block_order
        append!(columns, blocks[b])
    end
    return columns
end

# `block_of[c]` is the block that holds column `c`. Each column is in one block.
function _block_of(n::Int, blocks)::Vector{Int}
    block_of = zeros(Int, n)
    for (b, columns) in enumerate(blocks), c in columns
        if !(1 <= c <= n) || !iszero(block_of[c])
            throw(ArgumentError("blocks: column $c is outside 1:$n or in two blocks"))
        end
        block_of[c] = b
    end
    missing_column = findfirst(iszero, block_of)
    if !isnothing(missing_column)
        throw(ArgumentError("blocks: column $missing_column is in no block"))
    end
    return block_of
end

function _delayed_flags(n_blocks::Int, delayed)::BitVector
    flags = falses(n_blocks)
    for s in delayed
        if !(1 <= s <= n_blocks) || flags[s]
            throw(ArgumentError("delayed: block $s is outside 1:$n_blocks or listed twice"))
        end
        flags[s] = true
    end
    return flags
end

# The symmetric graph of the blocks, without self loops.
function _block_graph(pattern::SparseMatrixCSC, block_of::Vector{Int}, n_blocks::Int)
    rows = SparseArrays.rowvals(pattern)
    from = Int[]
    to = Int[]
    sizehint!(from, 2 * SparseArrays.nnz(pattern))
    sizehint!(to, 2 * SparseArrays.nnz(pattern))
    for j in axes(pattern, 2)
        bj = block_of[j]
        for e in SparseArrays.nzrange(pattern, j)
            bi = block_of[rows[e]]
            if bi != bj
                push!(from, bi, bj)
                push!(to, bj, bi)
            end
        end
    end
    return sparse(from, to, true, n_blocks, n_blocks, |)
end

# `true` for a delayed block that has a filler: a neighbor that is not delayed, or a delayed
# neighbor of lower index.
function _delayed_with_fillers(declared::BitVector, graph::SparseMatrixCSC)::BitVector
    fills = falses(length(declared))
    rows = SparseArrays.rowvals(graph)
    for s in findall(declared)
        for e in SparseArrays.nzrange(graph, s)
            u = rows[e]
            if !declared[u] || u < s
                fills[s] = true
                break
            end
        end
    end
    return fills
end

# The minimum fill order of the blocks in `keep`, in the block numbers of `graph`, and the parent of
# each position in the elimination tree (zero for a root).
function _order_blocks(graph::SparseMatrixCSC, keep::Vector{Int})
    if length(keep) <= 1
        return copy(keep), zeros(Int, length(keep))
    end
    if length(keep) == size(graph, 1)
        sub = graph
    else
        sub = graph[keep, keep]
    end
    perm = minimum_fill_order(sub)
    order, parent = _postordered(sub, perm)
    return keep[order], parent
end

# `perm` after the postorder of its elimination tree, and the parent of each new position
# (zero for a root). The postorder keeps the fill and puts each subtree in one run. A parent
# comes after its children.
function _postordered(graph::SparseMatrixCSC, perm::Vector{Int})
    m = length(perm)
    inverse = invperm(perm)
    rows = SparseArrays.rowvals(graph)
    parent = zeros(Int, m)
    ancestor = zeros(Int, m)
    for k in 1:m
        for e in SparseArrays.nzrange(graph, perm[k])
            r = inverse[rows[e]]
            while !iszero(r) && r < k
                next = ancestor[r]
                ancestor[r] = k
                if iszero(next)
                    parent[r] = k
                end
                r = next
            end
        end
    end
    first_child = zeros(Int, m)
    next_sibling = zeros(Int, m)
    for j in m:-1:1
        p = parent[j]
        if !iszero(p)
            next_sibling[j] = first_child[p]
            first_child[p] = j
        end
    end
    post = Vector{Int}(undef, m)
    stack = Int[]
    k = 0
    for root in 1:m
        iszero(parent[root]) || continue
        push!(stack, root)
        while !isempty(stack)
            p = last(stack)
            c = first_child[p]
            if iszero(c)
                pop!(stack)
                k += 1
                post[k] = p
            else
                first_child[p] = next_sibling[c]
                push!(stack, c)
            end
        end
    end
    new_position = invperm(post)
    new_parent = zeros(Int, m)
    for k in 1:m
        if !iszero(parent[k])
            new_parent[new_position[k]] = new_position[parent[k]]
        end
    end
    return perm[post], new_parent
end

# The lowest common ancestor of positions `x` and `y`. The positions of two components have
# no common ancestor: the later root stands for them.
function _common_ancestor(parent::Vector{Int}, root::Vector{Int}, x::Int, y::Int)::Int
    if root[x] != root[y]
        return max(root[x], root[y])
    end
    while x != y
        if x < y
            x = parent[x]
        else
            y = parent[y]
        end
    end
    return x
end

# `order` with each block in `fills` directly after its anchor.
function _insert_delayed(
    graph::SparseMatrixCSC,
    order::Vector{Int},
    parent::Vector{Int},
    fills::BitVector,
)::Vector{Int}
    late = findall(fills)
    position = zeros(Int, length(fills))
    for (i, b) in enumerate(order)
        position[b] = i
    end
    root = zeros(Int, length(order))
    for k in length(order):-1:1
        if iszero(parent[k])
            root[k] = k
        else
            root[k] = root[parent[k]]
        end
    end
    rows = SparseArrays.rowvals(graph)
    anchor = zeros(Int, length(fills))
    for s in late
        a = 0
        for e in SparseArrays.nzrange(graph, s)
            u = rows[e]
            if !fills[u]
                p = position[u]
            elseif u < s
                p = anchor[u]
            else
                continue
            end
            if iszero(a)
                a = p
            else
                a = _common_ancestor(parent, root, a, p)
            end
        end
        anchor[s] = a
    end
    # A block of lower index comes first when two share an anchor.
    late_order = sort(late; by = s -> (anchor[s], s))
    result = Int[]
    sizehint!(result, length(order) + length(late))
    next = 1
    for (i, b) in enumerate(order)
        push!(result, b)
        while next <= length(late_order) && anchor[late_order[next]] == i
            push!(result, late_order[next])
            next += 1
        end
    end
    return result
end

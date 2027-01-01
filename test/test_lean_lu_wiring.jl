const _LEAN_KLU = SolutionParameters(; linear_solver = "KLU")
const _REUSED = PNM.Pivoting.REUSED

function _lean_sys14_data(; T = 1, n_threads = 1, kwargs...)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T,
            solution_parameters = SolutionParameters(; linear_solver = "KLU", n_threads),
            kwargs...),
        sys,
    )
    T > 1 && prepare_ts_data!(data, T)
    return data
end

_order(data) = data.ac_jacobian_structure_cache[].order

# Make the order on a converged solve, then put the state back so the next solve runs
# every Newton step on that order.
function _settled_order!(data)
    vm0, va0 = copy(data.bus_magnitude), copy(data.bus_angles)
    with_logger(() -> solve_power_flow!(data), NullLogger())
    copyto!(data.bus_magnitude, vm0)
    copyto!(data.bus_angles, va0)
    data.polar_nr_cache[] = nothing
    return _order(data)
end

# A twin with the same settings makes the order, so `data` starts from its own untouched
# state on the order it inherits.
function _on_settled_order(make = _lean_sys14_data; kwargs...)
    twin = make(; (k => v for (k, v) in kwargs if k != :solution_parameters)...)
    order = _settled_order!(twin)
    data = make(; kwargs...)
    PF._inherit_jacobian_structure!(data, twin)
    return data, order
end

# The first step makes the order and moves the polar cache onto it. The second solve runs on
# it.
function _ordered_cache_data(; kwargs...)
    data = _lean_sys14_data(; kwargs...)
    @test solve_power_flow!(data)
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    return data
end
@testset "order: polar NR on KLU matches a solve without an order" begin
    for kw in (
        (; check_reactive_power_limits = true, correct_bustypes = true),
        (; generator_slack_participation_factors = nothing),
    )
        lean = _lean_sys14_data(; T = 24, kw...)
        @test solve_power_flow!(lean)
        klu = _lean_sys14_data(; T = 24, kw...)
        @test _without_lean(() -> solve_power_flow!(klu))

        @test !isnothing(_order(lean).cache)
        @test !PF._tried(_order(klu))
        counts = PF._factor_counts(lean)
        @test counts.reused > 0
        @test iszero(counts.replaced) && iszero(counts.retries)
        @test lean.converged == klu.converged
        @test lean.bus_type == klu.bus_type
        @test isapprox(lean.bus_magnitude, klu.bus_magnitude; atol = 1e-8)
        @test isapprox(lean.bus_angles, klu.bus_angles; atol = 1e-8)
    end
end

@testset "order: one order per Jacobian structure" begin
    data = _lean_sys14_data(; T = 4)
    types = data.bus_type[:, 1]
    @test solve_power_flow!(data)
    order = _order(data)
    @test PF._tried(order)
    @test order.bus_types == types
    held = order.cache

    # A rebuilt polar cache on the same structure takes the order, and never makes it again.
    # The load change keeps the warm start from converging without a factorization.
    data.polar_nr_cache[] = nothing
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    @test _order(data) === order
    @test order.cache === held
    @test iszero(PF._factor_counts(data).fresh)
end

@testset "order: the solve that makes the order moves its cache onto it" begin
    data = _lean_sys14_data()
    @test solve_power_flow!(data)
    entry = data.polar_nr_cache[]
    @test entry.order === _order(data)
    PNM.start_sequence!(entry.linSolveCache)
    @test PNM.factor!(entry.linSolveCache, entry.J.Jv) == _REUSED
end

@testset "order: threaded time steps share the parent's order" begin
    data = _lean_sys14_data(; T = 24, n_threads = 4)
    @test solve_power_flow!(data)
    order = _order(data)
    @test PF._tried(order)
    held = order.cache
    @test solve_power_flow!(data)
    @test _order(data) === order
    @test order.cache === held

    worker = PF._column_worker(data, 1:24, PF.WorkerSlot())
    @test worker.ac_jacobian_structure_cache[].order === order
    @test isnothing(worker.polar_nr_cache[])

    for s in data.worker_slots
        @test s.polar_nr_cache[].order === order
    end
    @test PF._slot_tried(data.ac_jacobian_structure_cache[])
end

@testset "order: a condition estimate of a factorization on the order" begin
    data = _ordered_cache_data()
    cache = data.polar_nr_cache[].linSolveCache
    Jv = data.polar_nr_cache[].J.Jv
    PNM.start_sequence!(cache)
    @test PNM.factor!(cache, Jv) == _REUSED
    @test isfinite(PF._diag_condest(cache, Jv))
    # The estimate does not change the factorization.
    b = collect(1.0:size(Jv, 1))
    x = PNM.solve!(cache, copy(b))
    PF._diag_condest(cache, Jv)
    @test PNM.solve!(cache, copy(b)) == x
end

# Solve `T` periods in which the first PV bus is the REF in the second one.
function _ref_swap_data(; T = 3, swap = true, n_threads = 1)
    data = _lean_sys14_data(; T, n_threads)
    @test solve_power_flow!(data)
    k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_type[k, 2] = PSY.ACBusTypes.REF
    # Without the swap: the order says that the bus is a REF bus already.
    if !swap
        _order(data).bus_types[k] = PSY.ACBusTypes.REF
    end
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    return data, k
end

@testset "order: a bus that moves to REF and back swaps its columns" begin
    data, k = _ref_swap_data()
    @test iszero(PF._factor_counts(data).replaced)
    @test iszero(PF._factor_counts(data).retries)

    # The same periods without the swap: PNM selects new pivots, same solution.
    plain, _ = _ref_swap_data(; swap = false)
    @test PF._factor_counts(plain).replaced > 0
    @test isapprox(plain.bus_magnitude, data.bus_magnitude; atol = 1e-8)
    @test isapprox(plain.bus_angles, data.bus_angles; atol = 1e-8)

    # A repeated start of a sequence, with and without a swap, allocates nothing.
    entry = data.polar_nr_cache[]
    start!(c, o, types) = @allocated PF._start_sequence!(c, o, types)
    for bus_type in (PSY.ACBusTypes.PV, PSY.ACBusTypes.REF)
        types = data.bus_type[:, 1]
        types[k] = bus_type
        start!(entry.linSolveCache, entry.order, types)
        @test iszero(start!(entry.linSolveCache, entry.order, types))
    end
end

@testset "order: a REF swap gives equal results on 1 and 8 tasks" begin
    one, _ = _ref_swap_data(; T = 8, n_threads = 1)
    eight, _ = _ref_swap_data(; T = 8, n_threads = 8)
    @test eight.converged == one.converged
    @test isapprox(eight.bus_magnitude, one.bus_magnitude; atol = 1e-10)
    @test isapprox(eight.bus_angles, one.bus_angles; atol = 1e-10)
    again, _ = _ref_swap_data(; T = 8, n_threads = 8)
    @test again.bus_magnitude == eight.bus_magnitude
    @test again.bus_angles == eight.bus_angles
end

@testset "order: no order without the test switch" begin
    data = _lean_sys14_data()
    _without_lean(() -> solve_power_flow!(data))
    @test !PF._tried(_order(data))
end

@testset "order: a same-pattern copy inherits the base's order" begin
    base = _lean_sys14_data()
    @test solve_power_flow!(base)
    work = _lean_sys14_data()
    @test work.power_network_matrix !== base.power_network_matrix
    PF._inherit_jacobian_structure!(work, base)
    @test _order(work) === _order(base)
    work.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(work)
    @test iszero(PF._factor_counts(work).fresh)

    # A copy of an untried memo makes its own order and leaves the base's untried.
    fresh = _lean_sys14_data()
    _without_lean(() -> solve_power_flow!(fresh))
    other = _lean_sys14_data()
    PF._inherit_jacobian_structure!(other, fresh)
    @test solve_power_flow!(other)
    @test PF._tried(_order(other))
    @test !PF._tried(_order(fresh))

    sys5 = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
    c5 = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = _LEAN_KLU), sys5)
    @test_throws ErrorException PF._inherit_jacobian_structure!(c5, base)
end

@testset "order: a singular order Jacobian is warned every time" begin
    J = SparseArrays.sparse(
        PF.J_INDEX_TYPE[1, 2, 1, 2], PF.J_INDEX_TYPE[1, 1, 2, 2], [1.0, 0.0, 0.0, 0.0])
    cache = PNM.LinearSolverCache(PNM.linear_solver_backend("KLU"), J)
    for _ in 1:2
        warned = (:warn, r"Jacobian of the elimination order is singular")
        @test_logs warned @test !PF._remember_order!(
            cache, J, 1, [1, 2], [PSY.ACBusTypes.PQ], PF.CROSSED)
    end
end

@testset "order: a tried order skips the residual and Jacobian builds" begin
    data = _lean_sys14_data()
    @test solve_power_flow!(data)
    memo = data.ac_jacobian_structure_cache[]
    @test PF._tried(memo.order)
    pf = PF.get_pf(data)
    types = data.bus_type[:, 1]
    backend = PNM.linear_solver_backend("KLU")
    PF._settle_lean_plan!(pf, backend, data, 1, true, types)
    @test (@allocated PF._settle_lean_plan!(pf, backend, data, 1, true, types)) == 0
    @test data.ac_jacobian_structure_cache[] === memo
end

@testset "order: the order is made once, after the first converged step" begin
    data = _lean_sys14_data(; T = 4)
    @test solve_power_flow!(data)
    order = _order(data)
    @test PF._tried(order)
    @test order.bus_types == data.bus_type[:, 1]
    held = order.cache
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    @test order.cache === held
    @test iszero(PF._factor_counts(data).replaced)
    @test PF._factor_counts(data).reused > 0

    # A step that did not converge leaves the order untried.
    capped = SolutionParameters(; linear_solver = "KLU", maxIterations = 1)
    failed = _lean_sys14_data(; solution_parameters = capped)
    @test !with_logger(() -> solve_power_flow!(failed), NullLogger())
    @test !PF._tried(_order(failed))
end

@testset "lean LU: an LCC system settles the same order, serial and threaded alike" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc")
    function lcc_data(n_threads)
        pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = 3, correct_bustypes = true,
            solution_parameters = SolutionParameters(; linear_solver = "KLU", n_threads))
        return PowerFlowData(pf, sys)
    end
    serial = lcc_data(1)
    threaded = lcc_data(2)
    for data in (serial, threaded)
        @test solve_power_flow!(data)
    end
    @test threaded.bus_magnitude == serial.bus_magnitude
    @test threaded.bus_angles == serial.bus_angles
end

# A KLU cache that reports reused pivots and solves wrongly until a fresh sequence starts.
struct _DamagedCache{C <: PNM.LinearSolverCache} <: PNM.LinearSolverCache
    inner::C
    damaged::Base.RefValue{Bool}
end

Base.size(c::_DamagedCache) = size(c.inner)
Base.eltype(c::_DamagedCache) = eltype(c.inner)
PNM.is_factored(c::_DamagedCache) = PNM.is_factored(c.inner)

function PNM.factor!(c::_DamagedCache, A::PF.SparseMatrixCSC)
    used = PNM.factor!(c.inner, A)
    c.damaged[] && return _REUSED
    return used
end

function PNM.solve!(c::_DamagedCache, b::StridedVecOrMat)
    PNM.solve!(c.inner, b)
    c.damaged[] && (b .*= 3)
    return b
end

function PNM.start_sequence!(c::_DamagedCache; fresh::Bool = false)
    fresh && (c.damaged[] = false)
    PNM.start_sequence!(c.inner; fresh)
    return c
end

@testset "order: a poor step on reused pivots is repeated on new pivots" begin
    data = _lean_sys14_data()
    residual = PF.ACPowerFlowResidual(data, 1)
    J = PF.ACPowerFlowJacobian(data, residual, 1)
    x0 = PF.calculate_x0(data, 1)
    residual(data, x0, 1)
    J(data, 1)
    sv = PF.StateVectorCache(x0, residual.Rv)
    klu = PNM.LinearSolverCache(PNM.linear_solver_backend("KLU"), J.Jv)
    cache = _DamagedCache(klu, Ref(true))
    @test PF._factor_solve_ok!(
        sv, J, cache, PF.DEFAULT_REFINEMENT_THRESHOLD, PF.DEFAULT_REFINEMENT_EPS)
    @test isapprox(J.Jv * sv.Δx_nr, sv.r; rtol = 1e-8)
    @test PF._factor_counts(sv.factors[]).retries == 1
end

@testset "order: a solve with a poor step reaches the same solution ($S)" for S in (
    NewtonRaphsonACPowerFlow,
    TrustRegionACPowerFlow,
)
    function solve(damaged::Bool)
        data = _lean_sys14_data()
        residual = PF.ACPowerFlowResidual(data, 1)
        J = PF.ACPowerFlowJacobian(data, residual, 1)
        x0 = PF.calculate_x0(data, 1)
        residual(data, x0, 1)
        J(data, 1)
        sv = PF.StateVectorCache(x0, residual.Rv)
        klu = PNM.LinearSolverCache(PNM.linear_solver_backend("KLU"), J.Jv)
        cache = _DamagedCache(klu, Ref(damaged))
        converged, iterations = PF._run_power_flow_method(
            1, sv, cache, residual, J, data, S; tol = 1e-9, maxIterations = 50)
        return converged, iterations, copy(sv.x), PF._factor_counts(sv.factors[]).retries
    end
    converged, iterations, x, retries = solve(false)
    @test converged && iterations > 1 && iszero(retries)
    converged_d, iterations_d, x_d, retries_d = solve(true)
    @test converged_d && iterations_d == iterations && isone(retries_d)
    @test isapprox(x_d, x; atol = 1e-10)
end

@testset "order: every step on reused pivots is checked" begin
    # With a negative threshold every residual check fails.
    never = SolutionParameters(; linear_solver = "KLU", refinement_threshold = -1.0)
    ordered, _ = _on_settled_order(; solution_parameters = never)
    @test_logs (:warn, r"Jacobian is singular") match_mode = :any solve_power_flow!(
        ordered)
    counts = PF._factor_counts(ordered)
    @test counts.reused > 0 && counts.retries > 0
end

@testset "order: FD and GA handoffs run on the structure's order" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    function staged(S, handoff = NewtonRaphsonACPowerFlow)
        params = SolutionParameters(;
            linear_solver = "KLU", handoff_solver = handoff, handoff_tol = 1e-2)
        return PowerFlowData(ACPowerFlow{S}(; solution_parameters = params), sys)
    end
    nr = _lean_sys14_data()
    @test solve_power_flow!(nr)

    fd = staged(PF.FastDecoupledXB)
    vm0, va0 = copy(fd.bus_magnitude), copy(fd.bus_angles)
    function resolve!()
        copyto!(fd.bus_magnitude, vm0)
        copyto!(fd.bus_angles, va0)
        @test solve_power_flow!(fd)
    end
    @test solve_power_flow!(fd)
    @test PF._tried(_order(fd))
    before = fd.solver_cache[].handoff[]
    @test isapprox(fd.bus_magnitude, nr.bus_magnitude; atol = 1e-9, rtol = 0)
    @test isapprox(fd.bus_angles, nr.bus_angles; atol = 1e-9, rtol = 0)
    # The next solve replaces the cache once by one on the order.
    reused = PF._factor_counts(fd).reused
    resolve!()
    kept = fd.solver_cache[].handoff[]
    @test kept.structure !== before.structure && kept.cache !== before.cache
    resolve!()
    @test fd.solver_cache[].handoff[].cache === kept.cache
    @test PF._factor_counts(fd).reused > reused
    @test iszero(PF._factor_counts(fd).replaced)

    # A reuse starts a new sequence, so the cache holds no factorization.
    @test PNM.is_factored(kept.cache)
    PF._handoff_linear_cache!(fd.solver_cache[], PF.get_pf(fd), fd, nothing, 1, "KLU")
    @test !PNM.is_factored(kept.cache)

    ga = staged(GeneralizedAdmittanceACPowerFlow)
    @test solve_power_flow!(ga)
    @test PF._tried(_order(ga))
    @test isapprox(ga.bus_magnitude, nr.bus_magnitude; atol = 1e-9, rtol = 0)

    for (handoff, ordered) in ((NewtonRaphsonACPowerFlow, true), (PF.NoHandoff, false))
        data = staged(PF.FastDecoupledXB, handoff)
        solve_power_flow!(data)
        @test PF._slot_tried(data.ac_jacobian_structure_cache[]) == ordered
    end
end

function _lean_rm_data(F; T = 1, n_threads = 1, params = (;), kwargs...)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(
        F{NewtonRaphsonACPowerFlow}(;
            time_steps = T, correct_bustypes = true,
            solution_parameters = SolutionParameters(;
                linear_solver = "KLU", n_threads, params...),
            kwargs...),
        sys,
    )
    n = size(data.bus_type, 1)
    profile = [1 + 0.02 * cos(0.7 * i + 1.3 * t) for i in 1:n, t in 1:T]
    data.bus_active_power_withdrawals .*= profile
    data.bus_reactive_power_withdrawals .*= profile
    return data
end

@testset "order: rectangular and mixed NR on KLU match a solve without an order" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow),
        kw in ((;), (; check_reactive_power_limits = true))

        lean = _lean_rm_data(F; T = 24, kw...)
        @test solve_power_flow!(lean)
        klu = _lean_rm_data(F; T = 24, kw...)
        @test _without_lean(() -> solve_power_flow!(klu))
        @test !isempty(lean.solver_cache[].order_types)
        @test isempty(klu.solver_cache[].order_types)
        counts = PF._factor_counts(lean)
        @test counts.reused > 0
        @test iszero(counts.replaced) && iszero(counts.retries)
        @test lean.converged == klu.converged
        @test lean.bus_type == klu.bus_type
        @test isapprox(lean.bus_magnitude, klu.bus_magnitude; atol = 1e-10)
        @test isapprox(lean.bus_angles, klu.bus_angles; atol = 1e-10)
    end
end

@testset "order: rectangular and mixed keep the order across PV and PQ changes" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        data = _lean_rm_data(F)
        @test solve_power_flow!(data)
        cache = data.solver_cache[]
        k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
        klu = _lean_rm_data(F)
        @test _without_lean(() -> solve_power_flow!(klu))
        for type in (PSY.ACBusTypes.PQ, PSY.ACBusTypes.PV)
            data.bus_type[k, 1] = type
            data.bus_active_power_withdrawals .*= 1.01
            before = PF._factor_counts(cache)
            @test solve_power_flow!(data)
            @test data.solver_cache[] === cache
            after = PF._factor_counts(cache)
            @test after.fresh == before.fresh
            @test after.reused > before.reused
            @test after.replaced == before.replaced
            klu.bus_type[k, 1] = type
            klu.bus_active_power_withdrawals .*= 1.01
            @test _without_lean(() -> solve_power_flow!(klu))
        end
        @test isapprox(data.bus_magnitude, klu.bus_magnitude; atol = 1e-10)
        @test isapprox(data.bus_angles, klu.bus_angles; atol = 1e-10)
    end
end

@testset "order: a change of the REF buses is not an order of the same types" begin
    pv, pq, ref = PSY.ACBusTypes.PV, PSY.ACBusTypes.PQ, PSY.ACBusTypes.REF
    @test PF._same_ref_buses([ref, pv, pq], [ref, pq, pv])
    @test !PF._same_ref_buses([ref, pv, pq], [pv, pv, pq])
    @test !PF._same_ref_buses([ref, pv], [ref, pv, pq])
    @test !PF._same_ref_buses([ref, pv], PSY.ACBusTypes.Value[])
end

# A 2x2 block per bus, as in the rect and mixed Jacobians. `blocks[i]` holds
# `(j11, j12, j21, j22)`. Bus 1 couples to each other bus with a full off-diagonal block.
function _block_jacobian(blocks)
    n = 2 * length(blocks)
    rows, cols, vals = PF.J_INDEX_TYPE[], PF.J_INDEX_TYPE[], Float64[]
    for (i, (j11, j12, j21, j22)) in enumerate(blocks)
        for (r, c, v) in ((1, 1, j11), (1, 2, j12), (2, 1, j21), (2, 2, j22))
            push!(rows, 2i - 2 + r)
            push!(cols, 2i - 2 + c)
            push!(vals, v)
        end
    end
    for i in 2:length(blocks), r in 1:2, c in 1:2
        append!(rows, [r, 2i - 2 + c])
        append!(cols, [2i - 2 + c, r])
        append!(vals, [0.5, 0.5])
    end
    return SparseArrays.sparse(rows, cols, vals, n, n)
end

@testset "order: a bus pivots on the strong pair of its own equations" begin
    blocks = [
        [1.0 0.0; 0.0 1.0],     # REF: diagonal
        [0.1 5.0; -4.0 0.2],    # strong entries off the diagonal
        [5.0 0.1; 0.2 -4.0],    # strong entries on the diagonal
        [0.0 3.0; 2.0 0.0],
    ]
    # A neighbor row holds a larger entry, and a last column stands for a control slot.
    A = zeros(9, 9)
    for (i, b) in enumerate(blocks)
        A[(2i - 1):(2i), (2i - 1):(2i)] = b
    end
    A[6, 3] = 50.0
    A[9, 9] = 1.0
    Jv = SparseArrays.SparseMatrixCSC{Float64, PF.J_INDEX_TYPE}(SparseArrays.sparse(A))
    columns = [5, 6, 3, 4, 9, 1, 2, 7, 8]
    ref, pv, pq = PSY.ACBusTypes.REF, PSY.ACBusTypes.PV, PSY.ACBusTypes.PQ
    types = [ref, pq, pq, pv]
    @test PF._pivot_rows(Jv, columns, types, PF.BY_VALUE) == [5, 6, 4, 3, 9, 1, 2, 8, 7]
    # The pair of a polar or rotated bus does not depend on the values.
    @test PF._pivot_rows(Jv, columns, types, PF.CROSSED) == [6, 5, 4, 3, 9, 1, 2, 8, 7]
end

function _resistive_data(F; ratio = 2.0, T = 12)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for (i, line) in enumerate(PSY.get_components(PSY.Line, sys))
        if isodd(i)
            PSY.set_r!(line, ratio * PSY.get_x(line, u"SU") * u"SU")
        end
    end
    data = PowerFlowData(
        F{NewtonRaphsonACPowerFlow}(;
            time_steps = T, correct_bustypes = true,
            solution_parameters = SolutionParameters(; linear_solver = "KLU")),
        sys,
    )
    n = size(data.bus_type, 1)
    profile = [1 + 0.02 * cos(0.7 * i + 1.3 * t) for i in 1:n, t in 1:T]
    data.bus_active_power_withdrawals .*= profile
    data.bus_reactive_power_withdrawals .*= profile
    return data
end

@testset "order: resistive buses (R/X above 1) keep the order" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        data = _resistive_data(F)
        @test solve_power_flow!(data)
        counts = PF._factor_counts(data)
        @test counts.reused > 0
        @test iszero(counts.replaced) && iszero(counts.retries)
        klu = _resistive_data(F)
        @test _without_lean(() -> solve_power_flow!(klu))
        @test isapprox(data.bus_magnitude, klu.bus_magnitude; atol = 1e-10)
        @test isapprox(data.bus_angles, klu.bus_angles; atol = 1e-10)
    end
end

# A cache that reports the first factorization as a replacement of the order.
struct _RejectingCache{C <: PNM.LinearSolverCache} <: PNM.LinearSolverCache
    inner::C
    pending::Base.RefValue{Bool}
end

Base.size(c::_RejectingCache) = size(c.inner)
Base.eltype(c::_RejectingCache) = eltype(c.inner)
PNM.is_factored(c::_RejectingCache) = PNM.is_factored(c.inner)
PNM.solve!(c::_RejectingCache, b::StridedVecOrMat) = PNM.solve!(c.inner, b)

function PNM.factor!(c::_RejectingCache, A::PF.SparseMatrixCSC)
    used = PNM.factor!(c.inner, A)
    if c.pending[]
        c.pending[] = false
        return PNM.Pivoting.REPLACED
    end
    return used
end

function PNM.start_sequence!(c::_RejectingCache; swapped_columns = (), fresh::Bool = false)
    PNM.start_sequence!(c.inner; swapped_columns, fresh)
    return c
end

@testset "order: a rejected rectangular order is tried again in the next solve" begin
    data = _lean_rm_data(ACRectangularPowerFlow)
    @test solve_power_flow!(data)
    old = data.solver_cache[]
    rejecting = _RejectingCache(old.linSolveCache, Ref(true))
    data.solver_cache[] = PF.RectMixedNRCache(
        old.colptr, old.rowval, old.m, old.n, old.backend, rejecting,
        old.stateVector, old.order_types, old.order_tried,
    )
    cache = data.solver_cache[]
    function solve_again()
        data.bus_active_power_withdrawals .*= 1.01
        before = PF._factor_counts(cache)
        @test solve_power_flow!(data)
        return before, PF._factor_counts(cache)
    end
    before, after = solve_again()
    @test after.replaced == before.replaced + 1
    @test after.fresh == before.fresh
    # The next solve keeps the order and its pivots pass.
    before, after = solve_again()
    @test after.replaced == before.replaced
    @test after.fresh == before.fresh
    @test after.reused > before.reused
end

@testset "order: rectangular and mixed workers and copies share the seed's order" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        threaded = _lean_rm_data(F; T = 24, n_threads = 2)
        @test solve_power_flow!(threaded)
        @test count(s -> !isnothing(s.solver_cache[]), threaded.worker_slots) > 1
        @test !PF._head_needed(
            PF.get_pf(threaded), threaded, threaded.worker_slots[1])
        a, b = (s.solver_cache[] for s in threaded.worker_slots)
        @test !isempty(a.order_types) && b.order_types == a.order_types
        serial = _lean_rm_data(F; T = 24)
        @test solve_power_flow!(serial)
        @test threaded.converged == serial.converged
        @test isapprox(threaded.bus_magnitude, serial.bus_magnitude; atol = 1e-10)
        @test isapprox(threaded.bus_angles, serial.bus_angles; atol = 1e-10)

        work = _lean_rm_data(F; T = 24)
        PF._inherit_jacobian_structure!(work, serial)
        @test work.solver_cache[].order_types == serial.solver_cache[].order_types
        work.bus_active_power_withdrawals .*= 1.01
        @test solve_power_flow!(work)
        @test PF._factor_counts(work).reused > 0
        @test iszero(PF._factor_counts(work).fresh)
    end
end

@testset "order: a Q-limit flip on the first step still makes it, on the start types" begin
    q = (; check_reactive_power_limits = true, correct_bustypes = true)
    data = _lean_sys14_data(; T = 3, q...)
    # Force a flip: a PV bus with a zero reactive band.
    k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    for t in 1:3
        data.bus_reactive_power_bounds[k, t] = (0.0, 0.0)
    end
    start = data.bus_type[:, 1]
    @test with_logger(() -> solve_power_flow!(data), NullLogger())
    @test data.bus_type[k, 1] == PSY.ACBusTypes.PQ
    order = _order(data)
    @test PF._tried(order) && !isnothing(order.cache)
    @test order.bus_types == start
    @test iszero(PF._factor_counts(data).replaced)
    klu = _lean_sys14_data(; T = 3, q...)
    for t in 1:3
        klu.bus_reactive_power_bounds[k, t] = (0.0, 0.0)
    end
    @test _without_lean(() -> with_logger(() -> solve_power_flow!(klu), NullLogger()))
    @test data.bus_type == klu.bus_type
    @test isapprox(data.bus_magnitude, klu.bus_magnitude; atol = 1e-8)
end

@testset "order: a converged 0-iteration step makes the order from the stored state" begin
    kw = (; generator_slack_participation_factors = nothing)
    data = _lean_sys14_data(; kw...)
    @test solve_power_flow!(data)
    fresh = _lean_sys14_data(; kw...)
    # The solved injections too: the stored state then meets the tolerance as it stands.
    for field in (:bus_magnitude, :bus_angles, :bus_active_power_injections,
        :bus_reactive_power_injections)
        copyto!(getfield(fresh, field), getfield(data, field))
    end
    @test solve_power_flow!(fresh)
    @test iszero(PF.get_iterations(fresh)[1])
    @test PF._tried(_order(fresh)) && !isnothing(_order(fresh).cache)
end

@testset "order: the order is made on the Jacobian at the solved state" begin
    data = _lean_sys14_data()
    @test solve_power_flow!(data)
    order = _order(data)
    J = data.polar_nr_cache[].J.Jv
    residual = PF.ACPowerFlowResidual(data, 1)
    solved = PF.ACPowerFlowJacobian(data, residual, 1)
    solved(data, 1)
    backend = PNM.linear_solver_backend("KLU")
    made = PNM.LinearSolverCache(backend, solved.Jv)
    PNM.remember_order!(made, solved.Jv)
    held = PNM.worker_cache(order.cache)
    b = collect(1.0:size(J, 1))
    @test PNM.factor!(made, solved.Jv) == PNM.factor!(held, solved.Jv) == _REUSED
    # The code orders the bus blocks, so its columns differ from the default order's.
    @test isapprox(PNM.solve!(held, copy(b)), PNM.solve!(made, copy(b)); rtol = 1e-8)
end

@testset "lean LU: control slots after their fillers, $(nameof(typeof(mode)))" for mode in (
    PF.ContinuousControl(), PF.DiscreteControl())
    pf = ACPolarPowerFlow(;
        device_control = mode, check_reactive_power_limits = true,
        correct_bustypes = true,
        solution_parameters = _LEAN_KLU)
    data = PowerFlowData(pf, _engine_fixture())
    pv = findall(==(ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_reactive_power_bounds[pv, 1] .= Ref((-0.1, 0.3))
    @test solve_power_flow!(data)
    @test PF.control_tail_length(data) == 2
    # The first solve has no order during its steps, so it can replace pivots.
    first_counts = PF._factor_counts(data)
    # The rows change between held, regulating and at a limit. No state has a zero pivot.
    withdrawals = copy(data.bus_reactive_power_withdrawals)
    for scale in (0.6, 0.9, 1.2)
        data.bus_reactive_power_withdrawals .= scale .* withdrawals
        @test solve_power_flow!(data)
    end
    counts = PF._factor_counts(data)
    @test counts.reused > first_counts.reused
    @test counts.replaced == first_counts.replaced
end

@testset "lean LU: many control slots keep the pivots" begin
    sys = _make_ieee14_scaled_load_system(1.0)
    # Each shunt has its own band, so each has its own slot.
    n_slots = 201
    for k in 1:n_slots
        add_component!(
            sys,
            SwitchedAdmittance(;
                name = "shunt_$k",
                available = true,
                bus = get_bus(sys, 14),
                number_engaged = [1],
                number_of_steps = [1],
                Y_increase = [0.001im],
                voltage_limits = (min = 0.95 + 1e-4 * k, max = 1.10),
                control_mode = PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE,
            ),
        )
    end
    pf = ACPolarPowerFlow(;
        device_control = PF.ContinuousControl(), solution_parameters = _LEAN_KLU)
    data = PowerFlowData(pf, sys)
    @test PF.control_tail_length(data) == n_slots
    @test solve_power_flow!(data)
    first_counts = PF._factor_counts(data)
    withdrawals = copy(data.bus_reactive_power_withdrawals)
    for scale in (0.6, 0.9, 1.2)
        data.bus_reactive_power_withdrawals .= scale .* withdrawals
        @test solve_power_flow!(data)
    end
    counts = PF._factor_counts(data)
    @test counts.reused > first_counts.reused
    @test counts.replaced == first_counts.replaced
end

function _without_rotation(f)
    PF._USE_BUS_ROTATION[] = false
    try
        return f()
    finally
        PF._USE_BUS_ROTATION[] = true
    end
end

_rotation(data) = data.solver_cache[].stateVector.rotation

# Bus 1 is REF, buses 2 and 3 are PQ and PV, bus 4 has zero voltage, bus 5 has columns of
# different patterns, and bus 6 has a voltage that is not finite.
function _rotation_fixture()
    n_bus = 6
    n = 2 * n_bus
    rows, cols, vals = Int[], Int[], Float64[]
    rng = MersenneTwister(7)
    for i in 1:n_bus, j in 1:n_bus
        i == j || abs(i - j) <= 2 || continue
        for r in 1:2, c in 1:2
            i == 3 && j == 5 && c == 2 && r == 2 && continue
            push!(rows, 2i - 2 + r)
            push!(cols, 2j - 2 + c)
            push!(vals, randn(rng) + 6.0 * (i == j && r == c))
        end
    end
    Jv = SparseMatrixCSC{Float64, PF.J_INDEX_TYPE}(
        SparseArrays.sparse(rows, cols, vals, n, n))
    types = [PSY.ACBusTypes.REF, PSY.ACBusTypes.PQ, PSY.ACBusTypes.PV,
        PSY.ACBusTypes.PQ, PSY.ACBusTypes.PQ, PSY.ACBusTypes.PQ]
    x = [3.0, 4.0, 0.8, 0.6, 0.3, -1.1, 0.0, 0.0, 1.0, 0.2, NaN, 1.0]
    return Jv, types, x
end

@testset "rotation: a step on the rotated matrix equals the step on the original" begin
    Jv, types, x = _rotation_fixture()
    rotation = PF.BusRotation(Jv, types)
    before = copy(SparseArrays.nonzeros(Jv))
    M = PF._rotate_values!(rotation, Jv, x)
    @test SparseArrays.nonzeros(Jv) == before
    @test M.colptr == Jv.colptr && M.rowval == Jv.rowval
    # REF, zero voltage, different patterns and a non-finite voltage: no rotation.
    @test rotation.usable == [true, true, true, true, false, true]
    @test rotation.rotates == [false, true, true, false, false, false]
    for bus in (1, 4, 5, 6), col in (2bus - 1, 2bus)
        @test M[:, col] == Jv[:, col]
    end
    @test M[:, 3] != Jv[:, 3]
    r = collect(1.0:size(Jv, 1))
    y = Matrix(M) \ r
    PF._unrotate_step!(rotation, y)
    @test isapprox(y, Matrix(Jv) \ r; rtol = 1e-12)
    # A chord step: the iterate moved, but the factor keeps its own `c` and `s`.
    lu = LinearAlgebra.lu(Matrix(M))
    moved = x .+ 0.3
    r2 = reverse(r)
    y2 = lu \ r2
    PF._unrotate_step!(rotation, y2)
    @test isapprox(y2, Matrix(Jv) \ r2; rtol = 1e-12)
    PF._rotate_values!(rotation, Jv, moved)
    @test rotation.rotates == [false, true, true, true, false, false]
    inactive = PF.BusRotation()
    z = copy(r)
    PF._unrotate_step!(inactive, z)
    @test z == r
    @test PF._rotate_values!(inactive, Jv, x) === Jv
end

@testset "rotation: no allocation when a rotation is warm" begin
    Jv, types, x = _rotation_fixture()
    rotation = PF.BusRotation(Jv, types)
    y = ones(size(Jv, 1))
    PF._rotate_values!(rotation, Jv, x)
    PF._unrotate_step!(rotation, y)
    @test iszero(@allocated PF._rotate_values!(rotation, Jv, x))
    @test iszero(@allocated PF._unrotate_step!(rotation, y))
end

@testset "rotation: the rotated solve equals the unrotated solve" begin
    for kw in ((;), (; check_reactive_power_limits = true))
        rot = _lean_rm_data(ACRectangularPowerFlow; T = 24, kw...)
        @test solve_power_flow!(rot)
        @test _rotation(rot).active
        flat = _lean_rm_data(ACRectangularPowerFlow; T = 24, kw...)
        @test _without_rotation(() -> solve_power_flow!(flat))
        @test !_rotation(flat).active
        @test rot.bus_type == flat.bus_type
        @test PF.get_iterations(rot) == PF.get_iterations(flat)
        @test isapprox(rot.bus_magnitude, flat.bus_magnitude; atol = 1e-10)
        @test isapprox(rot.bus_angles, flat.bus_angles; atol = 1e-10)
        counts = PF._factor_counts(rot)
        @test counts.reused > 0
        @test iszero(counts.replaced) && iszero(counts.retries)
    end
    # The mixed formulation does not rotate.
    mixed = _lean_rm_data(ACMixedPowerFlow; T = 4)
    @test solve_power_flow!(mixed)
    @test !_rotation(mixed).active
end

@testset "rotation: workers rotate with their own values" begin
    threaded = _lean_rm_data(ACRectangularPowerFlow; T = 24, n_threads = 2)
    @test solve_power_flow!(threaded)
    a, b = (s.solver_cache[].stateVector.rotation for s in threaded.worker_slots)
    @test a.active && b.active
    @test a !== b && a.matrix !== b.matrix && a.c !== b.c
    @test a.usable === b.usable
    serial = _lean_rm_data(ACRectangularPowerFlow; T = 24)
    @test solve_power_flow!(serial)
    @test isapprox(threaded.bus_magnitude, serial.bus_magnitude; atol = 1e-10)
    @test isapprox(threaded.bus_angles, serial.bus_angles; atol = 1e-10)
end

@testset "order: a REF bus that moves with its slack share keeps the order" begin
    function moved_data()
        data = _lean_rm_data(ACRectangularPowerFlow; T = 4)
        ref = findfirst(==(PSY.ACBusTypes.REF), data.bus_type[:, 1])
        pv = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
        for t in (2, 4)
            data.bus_type[ref, t] = PSY.ACBusTypes.PV
            data.bus_type[pv, t] = PSY.ACBusTypes.REF
            data.bus_slack_participation_factors[ref, t] = 0.0
            data.bus_slack_participation_factors[pv, t] = 1.0
        end
        return data
    end
    data = moved_data()
    @test solve_power_flow!(data)
    @test _rotation(data).active
    counts = PF._factor_counts(data)
    @test counts.reused > 0
    @test iszero(counts.fresh) && iszero(counts.replaced) && iszero(counts.retries)
    plain = moved_data()
    @test _without_lean(() -> solve_power_flow!(plain))
    @test isempty(plain.solver_cache[].order_types)
    @test data.bus_type == plain.bus_type
    @test isapprox(data.bus_magnitude, plain.bus_magnitude; atol = 1e-10)
    @test isapprox(data.bus_angles, plain.bus_angles; atol = 1e-10)
    # Without the rotation the solve pivots afresh when the REF buses differ.
    unrotated = moved_data()
    @test _without_rotation(() -> solve_power_flow!(unrotated))
    @test PF._factor_counts(unrotated).fresh > 0
end

@testset "rotation: a large angle shift keeps the order" begin
    T = 12
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    function shifted_data()
        pf = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T, correct_bustypes = true,
            solution_parameters = SolutionParameters(; linear_solver = "KLU"))
        data = PowerFlowData(pf, sys)
        n = size(data.bus_type, 1)
        profile = [1 + 0.02 * sin(0.9t + 0.4i) for i in 1:n, t in 1:T]
        data.bus_active_power_withdrawals .*= profile
        data.bus_reactive_power_withdrawals .*= profile
        data.bus_angles .+= 1.5
        return data
    end
    function solve_twice!(data)
        @test solve_power_flow!(data)
        # The next solve starts from the periods solved before.
        data.bus_active_power_withdrawals .*= 1.01
        @test solve_power_flow!(data)
        return PF._factor_counts(data)
    end
    data = shifted_data()
    counts = solve_twice!(data)
    @test counts.reused > 0
    @test iszero(counts.replaced) && iszero(counts.retries)
    flat = shifted_data()
    flat_counts = _without_rotation(() -> solve_twice!(flat))
    # Without the rotation the order does not hold at this angle.
    @test flat_counts.replaced > 0
    @test isapprox(data.bus_magnitude, flat.bus_magnitude; atol = 1e-9)
    @test isapprox(data.bus_angles, flat.bus_angles; atol = 1e-9)
end

# Every control row is held in the build of the order, so a row of a delayed slot is zero
# off its diagonal.
@testset "order: rectangular and mixed solves with control rows keep the order" begin
    T = 16
    profile = [1 + 0.1 * sin(0.9t) for t in 1:T]'
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        pf = F{NewtonRaphsonACPowerFlow}(;
            time_steps = T, device_control = PF.ContinuousControl(),
            solution_parameters = SolutionParameters(; linear_solver = "KLU"))
        data = PowerFlowData(pf, _make_multiperiod_tap_system())
        P0 = data.bus_active_power_withdrawals[:, 1]
        Q0 = data.bus_reactive_power_withdrawals[:, 1]
        for r in 1:3
            data.bus_active_power_withdrawals .= P0 .* profile .* (1 + 0.01r)
            data.bus_reactive_power_withdrawals .= Q0 .* profile .* (1 + 0.01r)
            @test solve_power_flow!(data)
        end
        @test data.solver_cache[].order_tried
        counts = PF._factor_counts(data)
        @test counts.reused > 0
        @test iszero(counts.replaced)
    end
end

function _rect_klu_data(make, params)
    pf = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
        correct_bustypes = true,
        solution_parameters = SolutionParameters(; linear_solver = "KLU", params...))
    return PowerFlowData(pf, make())
end

@testset "rotation: LCC and VSC systems solve as without it" begin
    lcc_sys() = system_from_openapi(
        PFP.PowerModelsData(joinpath(TEST_DATA_DIR, "case5_2_lcc.raw"));
        runchecks = false)
    vsc_sys() = _build_vsc_pq_system(; g = 1 / 32.0, p_set = 0.4, q_set = 0.1, vdc = 1.05)
    for (make, params) in (
        (lcc_sys, (; validate_voltage_magnitudes = false)),
        (vsc_sys, (; model_dc_network = true, tol = PF.DEFAULT_NR_TOL)),
    )
        rot = _rect_klu_data(make, params)
        @test solve_power_flow!(rot)
        flat = _rect_klu_data(make, params)
        @test _without_rotation(() -> solve_power_flow!(flat))
        @test _rotation(rot).active
        @test any(_rotation(rot).rotates)
        @test PF.get_iterations(rot) == PF.get_iterations(flat)
        @test isapprox(rot.bus_magnitude, flat.bus_magnitude; atol = 1e-9)
        @test isapprox(rot.bus_angles, flat.bus_angles; atol = 1e-9)
    end
end

@testset "order: a backend that holds no order gets none and no rotation" begin
    @test PF._plans_order(PNM.linear_solver_backend("KLU"))
    @test !PF._plans_order(PNM.linear_solver_backend("SparseQR"))
    if Sys.isapple()
        for F in (ACPolarPowerFlow, ACRectangularPowerFlow)
            pf = F{NewtonRaphsonACPowerFlow}(;
                time_steps = 2, correct_bustypes = true,
                solution_parameters = SolutionParameters(;
                    linear_solver = "AppleAccelerateLU"))
            data = PowerFlowData(
                pf,
                PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
            @test solve_power_flow!(data)
            @test !PF._slot_tried(data.ac_jacobian_structure_cache[])
            if F === ACRectangularPowerFlow
                @test !_rotation(data).active
            end
        end
    end
end

# A solar bus holds no voltage at night: it is a PQ bus then, and a PV bus by day.
@testset "order: solar buses that change type keep the order ($(nameof(F)), $first_hour h)" for F in
                                                                                                (
        ACPolarPowerFlow,
        ACRectangularPowerFlow,
    ),
    first_hour in (0, 12)

    function solar_day()
        data = _lean_rm_data(F; T = 8)
        pv = findall(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
        for t in 1:8, i in pv[1:2:end]
            sun = max(0.0, sinpi((mod(first_hour + 3 * (t - 1), 24) - 6) / 12))
            data.bus_active_power_injections[i, t] *= sun
            if sun < 1e-9
                data.bus_type[i, t] = PSY.ACBusTypes.PQ
                data.bus_reactive_power_injections[i, t] = 0.0
            end
        end
        return data
    end
    data = solar_day()
    @test solve_power_flow!(data)
    @test iszero(PF._factor_counts(data).replaced)
    plain = solar_day()
    @test _without_lean(() -> solve_power_flow!(plain))
    @test isapprox(data.bus_magnitude, plain.bus_magnitude; atol = 1e-10)
    @test isapprox(data.bus_angles, plain.bus_angles; atol = 1e-10)
end

@testset "order: a solve with reactive limits makes the order at its start point" begin
    data = _lean_rm_data(ACPolarPowerFlow; T = 1, check_reactive_power_limits = true)
    @test solve_power_flow!(data)
    counts = PF._factor_counts(data)
    @test counts.reused > 0
    @test iszero(counts.fresh)
end

@testset "order: a change of the linear solver back to KLU makes the order again" begin
    data = _lean_rm_data(ACRectangularPowerFlow; T = 4)
    @test solve_power_flow!(data; linear_solver = "SparseQR")
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data; linear_solver = "KLU")
    @test !isempty(data.solver_cache[].order_types)
    @test _rotation(data).active
    @test iszero(PF._factor_counts(data).fresh)
end

@testset "order: a per-call reactive limit keyword makes the order at the start point" begin
    stored = _lean_rm_data(ACPolarPowerFlow; T = 1, check_reactive_power_limits = true)
    @test solve_power_flow!(stored)
    per_call = _lean_rm_data(ACPolarPowerFlow; T = 1)
    @test solve_power_flow!(per_call; check_reactive_power_limits = true)
    @test PF._factor_counts(per_call) == PF._factor_counts(stored)
end

@testset "order: a 0-iteration rectangular or mixed step makes the cache and order" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        data = _lean_rm_data(F; T = 2)
        @test solve_power_flow!(data)
        data.solver_cache[] = nothing
        @test solve_power_flow!(data; time_steps = [1])
        @test iszero(data.iterations[1])
        @test data.solver_cache[] isa PF.RectMixedNRCache
        @test !isempty(data.solver_cache[].order_types)
    end
end

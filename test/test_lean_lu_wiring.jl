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
function _ref_exchange_data(; T = 3, exchange = true, n_threads = 1)
    data = _lean_sys14_data(; T, n_threads)
    @test solve_power_flow!(data)
    k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_type[k, 2] = PSY.ACBusTypes.REF
    # Without the exchange: the order says that the bus is a REF bus already.
    if !exchange
        _order(data).bus_types[k] = PSY.ACBusTypes.REF
    end
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    return data, k
end

@testset "order: a bus that moves to REF and back exchanges its columns" begin
    data, k = _ref_exchange_data()
    @test iszero(PF._factor_counts(data).replaced)
    @test iszero(PF._factor_counts(data).retries)

    # The same periods without the exchange: PNM selects new pivots, same solution.
    plain, _ = _ref_exchange_data(; exchange = false)
    @test PF._factor_counts(plain).replaced > 0
    @test isapprox(plain.bus_magnitude, data.bus_magnitude; atol = 1e-8)
    @test isapprox(plain.bus_angles, data.bus_angles; atol = 1e-8)

    # A repeated start of a sequence, with and without an exchange, allocates nothing.
    entry = data.polar_nr_cache[]
    start!(c, o, types) = @allocated PF._start_sequence!(c, o, types)
    for bus_type in (PSY.ACBusTypes.PV, PSY.ACBusTypes.REF)
        types = data.bus_type[:, 1]
        types[k] = bus_type
        start!(entry.linSolveCache, entry.order, types)
        @test iszero(start!(entry.linSolveCache, entry.order, types))
    end
end

@testset "order: a REF exchange gives equal results on 1 and 8 tasks" begin
    one, _ = _ref_exchange_data(; T = 8, n_threads = 1)
    eight, _ = _ref_exchange_data(; T = 8, n_threads = 8)
    @test eight.converged == one.converged
    @test isapprox(eight.bus_magnitude, one.bus_magnitude; atol = 1e-10)
    @test isapprox(eight.bus_angles, one.bus_angles; atol = 1e-10)
    again, _ = _ref_exchange_data(; T = 8, n_threads = 8)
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
        @test_logs warned @test !PF._remember_order!(cache, J, 1)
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

@testset "order: rectangular and mixed pivot afresh off the order's bus types" begin
    for F in (ACRectangularPowerFlow, ACMixedPowerFlow)
        data = _lean_rm_data(F)
        @test solve_power_flow!(data)
        cache = data.solver_cache[]
        k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
        data.bus_type[k, 1] = PSY.ACBusTypes.PQ
        data.bus_active_power_withdrawals .*= 1.01
        before = PF._factor_counts(cache)
        @test solve_power_flow!(data)
        @test data.solver_cache[] === cache
        @test PF._factor_counts(cache).fresh == before.fresh + 1
        data.bus_type[k, 1] = PSY.ACBusTypes.PV
        data.bus_active_power_withdrawals .*= 1.01
        after = PF._factor_counts(cache)
        @test solve_power_flow!(data)
        @test data.solver_cache[] === cache
        @test PF._factor_counts(cache).fresh == after.fresh
        @test PF._factor_counts(cache).reused > after.reused
        @test iszero(PF._factor_counts(cache).replaced)
    end
end

@testset "order: a rejected rectangular order is not used again" begin
    data = _lean_rm_data(ACRectangularPowerFlow)
    @test solve_power_flow!(data)
    cache = data.solver_cache[]
    @test !cache.rejected
    # As after a run whose first factorization replaced the order.
    cache.stateVector.factors[].first_use = PNM.Pivoting.REPLACED
    for _ in 1:2
        data.bus_active_power_withdrawals .*= 1.01
        fresh = PF._factor_counts(cache).fresh
        @test solve_power_flow!(data)
        @test cache.rejected
        @test PF._factor_counts(cache).fresh == fresh + 1
    end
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
    @test PNM.solve!(held, copy(b)) == PNM.solve!(made, copy(b))
end

@testset "lean LU: control slots last, $(nameof(typeof(mode)))" for mode in (
    PF.ContinuousControl(), PF.DiscreteControl())
    pf = ACPolarPowerFlow(;
        device_control = mode, check_reactive_power_limits = true,
        correct_bustypes = true,
        solution_parameters = _LEAN_KLU)
    data = PowerFlowData(pf, _engine_fixture())
    pv = findall(==(ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_reactive_power_bounds[pv, 1] .= Ref((-0.1, 0.3))
    @test solve_power_flow!(data)
    @test PF.control_tail_length(data) == PF._n_last_slots(data) == 2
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

@testset "lean LU: many control slots keep the AMD order" begin
    sys = _make_ieee14_scaled_load_system(1.0)
    # Each shunt has its own band, so each has its own slot.
    for k in 1:(PF.MAX_LAST_SLOTS + 1)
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
    data = PowerFlowData(ACPolarPowerFlow(; device_control = PF.ContinuousControl()), sys)
    @test PF.control_tail_length(data) > PF.MAX_LAST_SLOTS
    @test iszero(PF._n_last_slots(data))
end

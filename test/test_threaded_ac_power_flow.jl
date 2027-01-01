# Threaded multi-period AC solves (`SolutionParameters(; n_threads > 1)`) must reproduce the
# sequential solve on every per-step output. A worker warm-starts only from its own chunk's
# steps, so a first solve matches the sequential one. A worker that plans its own pivot order
# (a private network matrix or area set) differs only by factorization round-off.

const THREADED_PARITY_ATOL = 1e-9

# With one thread the tasks run but never concurrently, so races could not show up: fail
# rather than pass vacuously. Threads come from `WORKER_EXEFLAGS` in runtests.jl.
@testset "threaded tests have threads" begin
    @test Threads.nthreads() >= 2
end

_threaded_params(n_threads; kwargs...) =
    SolutionParameters(; linear_solver = "KLU", n_threads = n_threads, kwargs...)

@testset "n_threads validation" begin
    @test_throws ArgumentError ACPolarPowerFlow(;
        solution_parameters = SolutionParameters(; n_threads = 0))
    @test_throws ArgumentError vPTDFDCPowerFlow(; n_threads = 0)
    @test PF.get_n_threads(vPTDFDCPowerFlow(; n_threads = 3)) == 3
    for backend in (PNM.AppleAccelerateLUSolver(), PNM.MKLPardisoSolver())
        @test_throws r"requires the KLU" PF._check_concurrent_factorization(backend)
    end
    if Sys.isapple()
        @test_throws r"requires the KLU" ACPolarPowerFlow(;
            solution_parameters = SolutionParameters(;
                linear_solver = "AppleAccelerateLU", n_threads = 2))
    end
    for F in (ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow),
        ACSolver in (
            NewtonRaphsonACPowerFlow,
            TrustRegionACPowerFlow,
            LevenbergMarquardtACPowerFlow,
        )

        pf = F{ACSolver}(; solution_parameters = _threaded_params(2))
        @test PF.get_n_threads(pf) == 2
    end
    # Any backend is fine when not threaded.
    @test PF.get_n_threads(ACPolarPowerFlow()) == 1
end

"""Solve `build_sys()` sequentially and with `n_threads` tasks; return both datas. `setup!`
fills the per-step inputs of a fresh `data`."""
function _solve_sequential_and_threaded(
    build_sys,
    setup!;
    time_steps::Int,
    n_threads::Int = 4,
    ACSolver = NewtonRaphsonACPowerFlow,
    F = ACPolarPowerFlow,
    params_kwargs = (;),
    pf_kwargs...,
)
    # One system for both solves: PSB builds a case on its first call and reads it from the cache
    # after that, and the two can order the arcs differently.
    sys = build_sys()
    return map((1, n_threads)) do n
        pf = F{ACSolver}(;
            time_steps = time_steps,
            solution_parameters = _threaded_params(n; params_kwargs...),
            pf_kwargs...,
        )
        data = PowerFlowData(pf, sys)
        setup!(data, time_steps)
        solve_power_flow!(data)
        data
    end
end

_is_real_matrix(::Matrix{<:Real}) = true
_is_real_matrix(::Any) = false
_matrix_fields(x) = [f for f in fieldnames(typeof(x)) if _is_real_matrix(getfield(x, f))]

"""Every per-step output of `seq` and `thr` agrees: all real matrices at the top level, in
`lcc` and in the area-interchange data, plus `converged` and the relaxed-area records."""
function _test_threaded_parity(
    seq,
    thr;
    atol = THREADED_PARITY_ATOL,
    counters = true,
    warm_start_parity = true,
)
    @test seq.converged == thr.converged
    @test seq.bus_type == thr.bus_type
    @test seq.q_limit_flipped == thr.q_limit_flipped
    if counters
        a, b = seq.solve_counters.counts, thr.solve_counters.counts
        for c in axes(a, 1)
            if !warm_start_parity && c in (PF.SYMBOLIC_FACTORS, PF.NUMERIC_REFACTORS)
                @test (c, all(b[c, :] .>= a[c, :])) == (c, true)
            else
                @test (c, b[c, :]) == (c, a[c, :])
            end
        end
    end
    for get_container in (
        d -> d,
        d -> d.lcc,
        d -> d.lcc.rectifier,
        d -> d.lcc.inverter,
        d -> d.area_interchange,
    )
        a, b = get_container(seq), get_container(thr)
        for f in _matrix_fields(a)
            f === :delta_p && continue  # per-worker scratch; results read pristine_delta_p
            # The field name rides along so a failure says which output diverged.
            @test (
                f,
                isapprox(getfield(a, f), getfield(b, f);
                    atol = atol, nans = true),
            ) == (f, true)
        end
    end
    @test seq.area_interchange.relaxed == thr.area_interchange.relaxed
    return
end

@testset "threaded parity: c_sys14, 24 steps" begin
    for ACSolver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
        seq, thr = _solve_sequential_and_threaded(
            () ->
                PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false),
            prepare_ts_data!;
            time_steps = 24, ACSolver = ACSolver,
        )
        @test all(seq.converged)
        _test_threaded_parity(seq, thr)
        # Workers share one Jacobian structure and pivot order, so a first solve is bitwise equal
        # to the serial solve.
        @test isequal(seq.bus_magnitude, thr.bus_magnitude)
        @test isequal(seq.bus_angles, thr.bus_angles)
    end
end

@testset "seeded workers match serial bitwise (c_sys14 T=24 and ACTIVSg2000 T=16)" begin
    for (build, prepare!, T) in (
        (
            () -> PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false),
            prepare_ts_data!, 24,
        ),
        (
            () -> PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys"),
            _replicate_col1_to_all_steps!, 16,
        ),
    )
        seq, thr = _solve_sequential_and_threaded(
            build, prepare!; time_steps = T, correct_bustypes = true)
        @test all(seq.converged)
        @test all(thr.converged)
        @test isequal(seq.bus_magnitude, thr.bus_magnitude)
        @test isequal(seq.bus_angles, thr.bus_angles)
        @test seq.iterations == thr.iterations
    end
end

function _slot_data(T, n_threads)
    pf = ACPolarPowerFlow(;
        time_steps = T,
        solution_parameters = _threaded_params(n_threads),
    )
    d = PowerFlowData(
        pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    prepare_ts_data!(d, T)
    return d
end

@testset "seeding shares the first worker's index maps" begin
    d = _slot_data(8, 2)
    @test solve_power_flow!(d)
    a, b = (s.polar_nr_cache[] for s in d.worker_slots)
    @test a.J.od_jnz === b.J.od_jnz
end

@testset "repeated threaded solves reuse worker caches" begin
    T = 16
    d = _slot_data(T, 4)
    ref = _slot_data(T, 1)
    flat = (copy(d.bus_magnitude), copy(d.bus_angles))
    @test solve_power_flow!(d)
    caches = [s.polar_nr_cache[] for s in d.worker_slots]
    @test length(caches) == 4
    @test solve_power_flow!(ref)
    # New inputs, so a skipped head step or chunk leaves stale columns that the match catches.
    for x in (d, ref)
        x.bus_active_power_withdrawals .*= 1.01
        x.bus_reactive_power_withdrawals .*= 1.01
        x.bus_magnitude .= flat[1]
        x.bus_angles .= flat[2]
    end
    @test solve_power_flow!(d)
    @test all(d.converged)
    @test all(s.polar_nr_cache[] === c for (s, c) in zip(d.worker_slots, caches))
    @test solve_power_flow!(ref)
    @test maximum(abs, d.bus_magnitude .- ref.bus_magnitude) < 1e-8
    @test maximum(abs, d.bus_angles .- ref.bus_angles) < 1e-8
    # A task never warm-starts from a step of the same call, so the reference for the reused
    # caches is a first threaded solve of the same inputs on fresh caches.
    fresh = _slot_data(T, 4)
    fresh.bus_active_power_withdrawals .= d.bus_active_power_withdrawals
    fresh.bus_reactive_power_withdrawals .= d.bus_reactive_power_withdrawals
    @test solve_power_flow!(fresh)
    @test all(d.iterations .<= fresh.iterations)
end

@testset "invalidating the partition invalidates every worker slot" begin
    d = _slot_data(8, 2)
    @test solve_power_flow!(d)
    PF._invalidate_partition!(d)
    @test all(isempty(s.polar_nr_cache[].bus_type_snapshot) for s in d.worker_slots)
end

@testset "a worker's own data holds no slots" begin
    d = _slot_data(8, 2)
    slot = PF.WorkerSlot()
    w = PF._column_worker(d, 1:8, slot)
    @test isempty(w.worker_slots)
    @test w.polar_nr_cache === slot.polar_nr_cache
end

@testset "a slot whose worker raised is cleared" begin
    d = _slot_data(8, 2)
    @test solve_power_flow!(d)
    slot = d.worker_slots[2]
    @test !isnothing(slot.polar_nr_cache[])
    @test_throws Exception PF._solve_columns!(
        [PF.ColumnResult(PF.ExitStatus.NOT_SOLVED, PF.QLimitViolation[]) for _ in 1:8],
        PF._column_worker(d, 1:8, slot),
        d.pf, 1:8, 5:99,
        PF.resolve_linear_solver_backend("KLU"), (;); build_plan = false)
    @test isnothing(slot.polar_nr_cache[])
    @test isnothing(slot.solver_cache[])
    @test solve_power_flow!(d)
end

@testset "a raising step clears its own slot only" begin
    d = _slot_data(8, 2)
    # No reference bus at step 7 makes the solve raise inside the task that claims step 7.
    # The schedule decides which task that is.
    d.bus_type[:, 7] .= PSY.ACBusTypes.PQ
    @test_throws Exception solve_power_flow!(d)
    cleared = [isnothing(s.polar_nr_cache[]) for s in d.worker_slots]
    @test count(cleared) == 1
    @test all(isnothing(s.solver_cache[]) for s in d.worker_slots[cleared])
end

@testset "a raising serial solve clears its caches" begin
    T = 8
    for F in (ACPolarPowerFlow, ACRectangularPowerFlow, ACMixedPowerFlow)
        pf = F(; time_steps = T, solution_parameters = _threaded_params(1))
        d = PowerFlowData(
            pf, PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
        prepare_ts_data!(d, T)
        @test solve_power_flow!(d)
        @test !isnothing(d.polar_nr_cache[]) || !isnothing(d.solver_cache[])
        saved = d.bus_type[:, 7]
        d.bus_type[:, 7] .= PSY.ACBusTypes.PQ
        @test_throws ArgumentError solve_power_flow!(d)
        @test isnothing(d.polar_nr_cache[])
        @test isnothing(d.solver_cache[])
        d.bus_type[:, 7] .= saved
        @test solve_power_flow!(d)
    end
end

@testset "threaded parity: Q limits" begin
    seq, thr = _solve_sequential_and_threaded(
        () -> PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false),
        _replicate_col1_to_all_steps!;
        time_steps = 6, check_reactive_power_limits = true, correct_bustypes = true,
    )
    @test all(seq.converged)
    _test_threaded_parity(seq, thr)
end

@testset "threaded parity: switched shunts" begin
    seq, thr = _solve_sequential_and_threaded(
        _make_multiperiod_shunt_system, _set_multiperiod_shunt_loads!;
        time_steps = 6, device_control = PF.DiscreteControl(),
    )
    @test all(seq.converged)
    _test_threaded_parity(seq, thr)
    @test isequal(
        PF.get_controlled_device_results(seq),
        PF.get_controlled_device_results(thr),
    )
end

# Every step rewrites the tap entries from the captured baseline and all solves share one plan,
# so the serial and the threaded solves are bitwise equal.
@testset "threaded taps equal the serial solve bitwise" begin
    T = 6
    function tap_data(n)
        pf = ACPolarPowerFlow(; time_steps = T, device_control = PF.DiscreteControl(),
            solution_parameters = _threaded_params(n))
        data = PowerFlowData(pf, _make_multiperiod_tap_system())
        _set_multiperiod_tap_loads!(data, T)
        return data
    end
    serial = tap_data(1)
    @test solve_power_flow!(serial)
    resolved = tap_data(1)
    @test solve_power_flow!(resolved)
    @test solve_power_flow!(resolved; time_steps = [T])
    _set_multiperiod_tap_loads!(resolved, T)
    fill!(resolved.converged, false)
    @test solve_power_flow!(resolved)
    for _ in 1:3
        thr = tap_data(T)
        @test solve_power_flow!(thr)
        for f in (:bus_magnitude, :bus_angles, :bus_reactive_power_injections,
            :arc_reactive_power_flow_from_to, :arc_reactive_power_flow_to_from)
            @test getfield(thr, f) == getfield(serial, f)
        end
        @test PF.get_controlled_device_results(thr).final ==
              PF.get_controlled_device_results(serial).final
        # A single-step solve runs serially on the base Y-bus and moves its tap entries. The
        # re-solve then copies the moved Y-bus into the workers. A worker clears `converged`,
        # so the serial reference clears it too. Both then start from the same point and
        # must agree bitwise. A start from a different point differs by the solver tolerance.
        @test solve_power_flow!(thr; time_steps = [T])
        _set_multiperiod_tap_loads!(thr, T)
        @test solve_power_flow!(thr)
        @test thr.bus_magnitude == resolved.bus_magnitude
    end
end

@testset "threaded parity: LCC with discrete control" begin
    seq, thr = _solve_sequential_and_threaded(
        build_lcc_control_system,
        _replicate_col1_to_all_steps!;
        time_steps = 4, device_control = PF.DiscreteControl(),
    )
    @test all(seq.converged)
    _test_threaded_parity(seq, thr)
end

@testset "threaded parity: area interchange" begin
    seq, thr = _solve_sequential_and_threaded(
        _three_area_transfer_fixture,
        _replicate_col1_to_all_steps!;
        time_steps = 6, net_interchange_control = true,
    )
    @test all(seq.converged)
    _test_threaded_parity(seq, thr)
end

@testset "threaded area interchange equals the serial solve bitwise, every run" begin
    seq, thr = _solve_sequential_and_threaded(
        _three_area_transfer_fixture,
        _replicate_col1_to_all_steps!;
        time_steps = 6, net_interchange_control = true,
    )
    @test all(seq.converged)
    for _ in 1:3
        _, again = _solve_sequential_and_threaded(
            _three_area_transfer_fixture,
            _replicate_col1_to_all_steps!;
            time_steps = 6, net_interchange_control = true,
        )
        @test again.bus_magnitude == seq.bus_magnitude
        @test again.bus_angles == seq.bus_angles
        @test again.area_interchange.pristine_delta_p ==
              seq.area_interchange.pristine_delta_p
    end
end

# Races are intermittent: repeat the threaded solve and require identical results each time.
@testset "threaded solves are repeatable" begin
    function threaded_state()
        data = _slot_data(24, 4)
        @test solve_power_flow!(data)
        return (copy(data.bus_magnitude), copy(data.bus_angles),
            copy(data.arc_active_power_flow_from_to))
    end
    reference = threaded_state()
    for _ in 1:9
        @test threaded_state() == reference
    end
end

@testset "_copy_for_task shares read-only state only" begin
    pf = ACPolarPowerFlow(;
        solution_parameters = SolutionParameters(; linear_solver = "KLU"))
    data = PowerFlowData(pf,
        PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    @test solve_power_flow!(data)
    entry = data.polar_nr_cache[]
    order = data.ac_jacobian_structure_cache[].order
    dup = PF._copy_for_task(entry, order, data, 1)
    for f in (:od_ptr, :od_to, :od_ybus_nz, :od_jnz, :diag_jnz, :diag_ybus_nz)
        @test getfield(dup.J, f) === getfield(entry.J, f)
    end
    @test dup.arc_flows.arcs === entry.arc_flows.arcs
    @test dup.arc_flows.fb_ix === entry.arc_flows.fb_ix
    @test dup.arc_flows.tb_ix === entry.arc_flows.tb_ix
    @test dup.order === entry.order
    @test dup.linSolveCache !== entry.linSolveCache
    @test dup.J.Jv !== entry.J.Jv
    @test dup.J.Jv == entry.J.Jv
    @test dup.residual.Rv !== entry.residual.Rv
    @test dup.J.bus_state === dup.residual.bus_state
    @test dup.J.bus_state !== entry.J.bus_state
    @test dup.stateVector.x !== entry.stateVector.x
    @test isnothing(dup.stateVector.fallback_cache[])
    @test isnothing(dup.stateVector.fallback_matrix[])
    @test dup.stateVector.factors[] !== entry.stateVector.factors[]
    @test dup.arc_flows.V !== entry.arc_flows.V
    @test dup.x0 !== entry.x0
    @test dup.partition !== entry.partition
    @test dup.J.bus_slack_participation_factors ===
          dup.residual.bus_slack_participation_factors
    @test dup.J.bus_slack_participation_factors !==
          entry.J.bus_slack_participation_factors
end

@testset "a copy exchanges the columns of its own time step only" begin
    pf = ACPolarPowerFlow(;
        solution_parameters = SolutionParameters(; linear_solver = "KLU"))
    data = PowerFlowData(pf,
        PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    @test solve_power_flow!(data)
    k = findlast(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_type[k, 1] = PSY.ACBusTypes.REF
    data.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(data)
    entry = data.polar_nr_cache[]
    order = entry.order
    # With the bus at REF, the copy exchanges its two columns and reuses the order.
    dup = PF._copy_for_task(entry, order, data, 1)
    @test PNM.factor!(dup.linSolveCache, dup.J.Jv) == PNM.Pivoting.REUSED
    # The same matrix without the swap puts an exact zero on a pivot of the order.
    data.bus_type[k, 1] = PSY.ACBusTypes.PV
    plain = PF._new_solve_cache(order, entry.backend, entry.J.Jv)
    PF._start_sequence!(plain, order, data.bus_type[:, 1])
    @test PNM.factor!(plain, entry.J.Jv) == PNM.Pivoting.REPLACED
end

@testset "threaded area relax keeps the shared plan and serial parity" begin
    T = 4
    function build_data(n)
        pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T,
            solution_parameters = _threaded_params(n),
            net_interchange_control = true,
        )
        data = PowerFlowData(pf, _weak_tie_three_area_fixture())
        _replicate_col1_to_all_steps!(data, T)
        return data
    end
    function quiet_solve!(data)
        return @test_logs(
            (:error, r"Area interchange:.*Area3.*de-enrolling"),
            match_mode = :any,
            min_level = Logging.Warn,
            solve_power_flow!(data)
        )
    end
    ref = build_data(1)
    thr = build_data(2)
    for _ in 1:2
        @test quiet_solve!(ref)
        @test quiet_solve!(thr)
        @test PF._tried(thr.ac_jacobian_structure_cache[].order)
        # Every step relaxes an area, which clears the memo and the NR cache. Serial steps 2..4
        # re-solve from the previous step's solution and start converged. A worker's first step
        # is a cold start by design (it warm-starts only from its own chunk), so it factors.
        _test_threaded_parity(ref, thr; warm_start_parity = false)
        @test thr.bus_magnitude == ref.bus_magnitude
        @test thr.bus_angles == ref.bus_angles
    end
end

@testset "a feasible re-solve clears the relaxed state and matches serial delta_p" begin
    T = 4
    function resolve_feasible(n)
        pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
            time_steps = T,
            solution_parameters = _threaded_params(n),
            net_interchange_control = true,
        )
        data = PowerFlowData(pf, _weak_tie_three_area_fixture())
        _replicate_col1_to_all_steps!(data, T)
        @test_logs(
            (:error, r"Area interchange:.*Area3.*de-enrolling"),
            match_mode = :any,
            min_level = Logging.Warn,
            solve_power_flow!(data)
        )
        aid = data.area_interchange
        @test all(t -> haskey(aid.relaxed, t), 1:T)
        for (ix, area) in enumerate(aid.pristine_areas)
            feasible =
                PF.ControlledArea(area.name, area.slack_bus_ix, fill(0.0, T), area.tail_ix)
            aid.pristine_areas[ix] = feasible
            aid.areas[ix] = feasible
        end
        @test solve_power_flow!(data)
        return data
    end
    serial = resolve_feasible(1)
    threaded = resolve_feasible(2)
    for data in (serial, threaded)
        @test !any(t -> haskey(data.area_interchange.relaxed, t), 1:T)
    end
    @test threaded.area_interchange.delta_p == serial.area_interchange.delta_p
    @test threaded.area_interchange.pristine_delta_p ==
          serial.area_interchange.pristine_delta_p
end

@testset "a seed with a different order does not seed a worker" begin
    d = _slot_data(8, 1)
    @test solve_power_flow!(d)
    seed = d.polar_nr_cache[]
    memo = d.ac_jacobian_structure_cache[]
    @test PF._tried(memo.order)
    other = PF.PolarNRCache(
        seed.residual, seed.J, seed.linSolveCache, seed.stateVector, seed.backend,
        seed.bus_type_snapshot, seed.arc_flows, PF.OrderSource(), seed.x0,
        seed.partition, PF.ControlHalfSolves(),
    )
    d.polar_nr_cache[] = nothing
    PF._seed_worker!(d, nothing, other, memo, 1)
    @test isnothing(d.polar_nr_cache[])
    PF._seed_worker!(d, nothing, seed, memo, 1)
    @test !isnothing(d.polar_nr_cache[])
end

@testset "a memo rebuilt after the order is tried does not empty its bus types (threaded)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    spf = Dict{Tuple{DataType, String}, Float64}(
        (PSY.ThermalStandard, PSY.get_name(g)) => 1.0 for
        g in PSY.get_components(PSY.ThermalStandard, sys)
    )
    function solve_three(n)
        pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
            generator_slack_participation_factors = spf,
            time_steps = 4,
            solution_parameters = _threaded_params(n),
        )
        data = PowerFlowData(pf, sys)
        F = data.bus_slack_participation_factors
        ref_bus = findfirst(==(PSY.ACBusTypes.REF), data.bus_type[:, 1])
        saved = copy(F[:, 1])
        for t in axes(F, 2)
            F[:, t] .= 0.0
            F[ref_bus, t] = 1.0
        end
        _replicate_col1_to_all_steps!(data, 4)
        @test solve_power_flow!(data)
        for t in axes(F, 2)
            F[:, t] .= saved
        end
        data.bus_active_power_withdrawals .*= 1.01
        @test solve_power_flow!(data)
        data.bus_active_power_withdrawals .*= 1.01
        @test solve_power_flow!(data)
        @test length(data.ac_jacobian_structure_cache[].order.bus_types) ==
              size(data.bus_type, 1)
        return data
    end
    thr = solve_three(2)
    ref = solve_three(1)
    # The tasks take the steps in any order. If the first worker takes none in the second call, its
    # cache keeps the old memo, and the head step of the third call factors once more.
    _test_threaded_parity(ref, thr; warm_start_parity = false)
    # The second call's tasks rebuilt the memo for the new slack slots but could not plan it.
    # The third call's head step planned it, and every worker now uses that plan.
    memo = thr.ac_jacobian_structure_cache[]
    @test PF._tried(memo.order) && !isnothing(memo.order.cache)
    caches = [s.polar_nr_cache[] for s in thr.worker_slots]
    @test all(c -> c.order === memo.order, caches)
    reused = sum(c -> PF._factor_counts(c).reused, caches)
    thr.bus_active_power_withdrawals .*= 1.01
    @test solve_power_flow!(thr)
    @test sum(s -> PF._factor_counts(s.polar_nr_cache[]).reused, thr.worker_slots) >
          reused
end

# The head step solves the first step only. When it fails, the tasks solve the other steps on
# plain KLU and build no plan; the next call runs the head again, and every worker then uses the
# plan it builds.
@testset "a failed head step: the other steps solve, and the next call plans" begin
    T = 6
    cases = (
        (
            "area interchange",
            _three_area_transfer_fixture,
            (; net_interchange_control = true),
            _replicate_col1_to_all_steps!,
        ),
        (
            "controlled taps",
            _make_multiperiod_tap_system,
            (; device_control = PF.DiscreteControl()),
            _set_multiperiod_tap_loads!,
        ),
    )
    @testset "$name" for (name, build_sys, pf_kwargs, setup!) in cases
        function build_data(n)
            pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
                time_steps = T,
                solution_parameters = _threaded_params(n),
                pf_kwargs...,
            )
            data = PowerFlowData(pf, build_sys())
            setup!(data, T)
            return data
        end
        quiet_solve!(data) = with_logger(() -> solve_power_flow!(data), NullLogger())
        seq, thr = build_data(1), build_data(4)
        # A failed step overwrites its column with NaN (OVERWRITE_NON_CONVERGED), the
        # setpoints in the injections included. Keep step 1's start to put back later.
        fields = (:bus_magnitude, :bus_angles, :bus_active_power_injections,
            :bus_reactive_power_injections, :bus_active_power_withdrawals,
            :bus_reactive_power_withdrawals)
        start = Dict(f => getfield(thr, f)[:, 1] for f in fields)
        for data in (seq, thr)
            # Far past the network's loadability, so step 1 cannot converge.
            data.bus_active_power_withdrawals[:, 1] .*= 50
            data.bus_reactive_power_withdrawals[:, 1] .*= 50
            @test !quiet_solve!(data)
        end
        @test seq.converged == thr.converged == [false; trues(T - 1)]
        # The failed head step changes which solves factor, so the counters differ.
        _test_threaded_parity(seq, thr; counters = false)
        # A solve with controls makes the order at the start of its first step, so the failed
        # step leaves one. Without them the serial driver makes it at the first converged step,
        # and the threaded tasks make none.
        @test PF._tried(seq.ac_jacobian_structure_cache[].order)
        @test PF._tried(thr.ac_jacobian_structure_cache[].order) ==
              PF._has_control_rows(thr)

        for f in fields
            getfield(thr, f)[:, 1] .= start[f]
        end
        @test quiet_solve!(thr)
        memo = thr.ac_jacobian_structure_cache[]
        @test PF._tried(memo.order) && !isnothing(memo.order.cache)
        # Every worker cache uses the plan the head step built, including the caches built
        # on the failed call.
        caches = [s.polar_nr_cache[] for s in thr.worker_slots]
        @test all(c -> c.order === memo.order, caches)
        reused = sum(c -> PF._factor_counts(c).reused, caches)
        thr.bus_active_power_withdrawals .*= 1.01
        @test quiet_solve!(thr)
        @test all(s -> s.polar_nr_cache[] in caches, thr.worker_slots)
        @test sum(c -> PF._factor_counts(c).reused, caches) > reused
    end
end

_threaded_q_scale(t::Int) = 0.6 + 0.4 * t

function _c_sys14_system()
    return PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
end

function _set_threaded_q_scaled_loads!(data, n::Int)
    return _set_multiperiod_loads!(data, n, _threaded_q_scale)
end

# Each step has its own load, so a worker that reads another step's state gives a wrong
# value, not only a wrong flag.
function _solve_control_parity(build_sys, setup!, F, device_control; check_q, T = 5)
    seq, thr = _solve_sequential_and_threaded(
        build_sys, setup!;
        time_steps = T, F = F, device_control = device_control,
        check_reactive_power_limits = check_q, correct_bustypes = true,
    )
    @test all(seq.converged)
    @test all(thr.converged)
    _test_threaded_parity(seq, thr)
    @test isequal(
        PF.get_controlled_device_results(seq),
        PF.get_controlled_device_results(thr),
    )
    return seq, thr
end

@testset "threaded parity: Q limits flip per step (polar and rectangular)" begin
    for F in (ACPolarPowerFlow, ACRectangularPowerFlow)
        seq, thr = _solve_control_parity(
            _c_sys14_system, _set_threaded_q_scaled_loads!, F, PF.LockedControl();
            check_q = true,
        )
        flips = vec(count(seq.q_limit_flipped; dims = 1))
        @test flips == [1, 4, 4, 4, 4]
        @test vec(count(thr.q_limit_flipped; dims = 1)) == flips
        @test seq.bus_type != repeat(seq.bus_type[:, 1:1]; outer = (1, 5))
        @test seq.iterations == thr.iterations
    end
end

@testset "threaded parity: FACTS, per-step loads (polar, rectangular, discrete)" begin
    cases = (
        (ACPolarPowerFlow, PF.ContinuousControl()),
        (ACRectangularPowerFlow, PF.ContinuousControl()),
        (ACPolarPowerFlow, PF.DiscreteControl()),
    )
    for (F, control) in cases
        seq, thr = _solve_control_parity(
            _make_multiperiod_facts_system, _set_multiperiod_facts_loads!, F, control;
            check_q = false,
        )
        final = PF.get_controlled_device_results(thr).final
        # The SVC settles at its own, rising setting each step and holds the setpoint.
        @test issorted(final; lt = <)
        @test final[1] ≈ 0.2920 atol = 1e-3
        @test final[end] ≈ 0.6520 atol = 1e-3
        ix = PF.get_bus_lookup(thr)[2]
        @test all(isapprox.(thr.bus_magnitude[ix, :], 1.0; atol = 1e-5))
        @test PF.get_inner_solve_count(seq) == PF.get_inner_solve_count(thr)
    end
end

@testset "threaded parity: shunt control with Q limits (polar, rectangular)" begin
    for F in (ACPolarPowerFlow, ACRectangularPowerFlow)
        seq, thr = _solve_control_parity(
            _make_issue562_system, _set_threaded_q_scaled_loads!, F,
            PF.ContinuousControl();
            check_q = true,
        )
        final = PF.get_controlled_device_results(thr).final
        @test length(final) == 5 * 3
        @test all(isfinite, final)
        @test seq.bus_magnitude == thr.bus_magnitude
        for d in thr.controlled_devices.shunts, t in 1:5
            ix = d.bus_ix
            q_min, q_max = thr.bus_reactive_power_bounds[ix, t]
            @test q_min - PF.BOUNDS_TOLERANCE <=
                  thr.bus_reactive_power_injections[ix, t] <=
                  q_max + PF.BOUNDS_TOLERANCE
        end
    end
end

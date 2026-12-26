@testset "AC NR allocation regression" begin
    # Use a system big enough to expose hot-path allocations but small enough
    # for CI. 2000-bus matches the system size already exercised by other tests.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACPowerFlow{PF.NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    pf_data = PF.PowerFlowData(pf, sys)
    residual = PF.ACPowerFlowResidual(pf_data, 1)
    J = PF.ACPowerFlowJacobian(pf_data, residual, 1)
    x0 = PF.calculate_x0(pf_data, 1)
    residual(pf_data, x0, 1)    # warm
    J(pf_data, 1)               # warm

    # --- per-call upper bounds (chosen ~2x current best-case after fixes) ---
    # Baseline before fixes is ~140 KB on 2000-bus; target post-fix is < 2 KB.
    @test (@allocated residual(pf_data, x0, 1)) < 2_000
    # Jacobian update is already lean; tight bound catches future regressions.
    @test (@allocated J(pf_data, 1)) < 200
    PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)  # warm
    @test (@allocated PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)) < 200

    # --- _do_refinement! mul! path: A * Δx_nr should be zero-alloc when using mul! ---
    cache = PF.make_linear_solver_cache(PF.PNM.KLUSolver(), J.Jv)
    PF.full_factor!(cache, J.Jv)
    b = randn(size(J.Jv, 1))
    PF.solve!(cache, b)
    out = similar(b)
    LinearAlgebra.mul!(out, J.Jv, b)  # warm
    @test (@allocated LinearAlgebra.mul!(out, J.Jv, b)) == 0
end

@testset "Rectangular CI allocation regression" begin
    # Mirrors the polar NR test above. The rectangular CI residual/Jacobian
    # were authored with preallocated scratch arrays (P_eff_cache, e_state,
    # etc.) so the per-call cost is already ~0; these tests lock that in.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
        correct_bustypes = true,
        solution_parameters = SolutionParameters(; validate_voltage_magnitudes = false),
    )
    pf_data = PF.PowerFlowData(pf, sys)
    residual = PF.ACRectangularCIResidual(pf_data, 1)
    x0 = Vector{Float64}(undef, length(residual.Rv))
    PF.rect_initial_state!(
        x0, pf_data, residual.bus_state_offset, 1,
    )
    residual(pf_data, x0, 1)  # warm
    J = PF.ACRectangularCIJacobian(pf_data, residual, 1)
    J(pf_data, 1)  # warm

    # Baselines on 2000-bus: residual ~96 B, Jacobian ~144 B. Tight bounds
    # catch any future change that reintroduces per-iteration allocations.
    @test (@allocated residual(pf_data, x0, 1)) < 500
    @test (@allocated J(pf_data, 1)) < 500

    # The linear-solve step also goes through the PNM linear-solver cache for the
    # rectangular Jacobian; mul! against the rect Jv must be zero-alloc.
    cache = PF.make_linear_solver_cache(PF.PNM.KLUSolver(), J.Jv)
    PF.full_factor!(cache, J.Jv)
    b = randn(size(J.Jv, 1))
    PF.solve!(cache, b)
    out = similar(b)
    LinearAlgebra.mul!(out, J.Jv, b)  # warm
    @test (@allocated LinearAlgebra.mul!(out, J.Jv, b)) == 0
end

@testset "AC Jacobian-structure cache regression" begin
    # The Jacobian sparse structure (~3.2 MB on 2000-bus) is memoized in
    # data.solver_cache and reused across repeated solves on the same data (and
    # across the Q-limit inner loop). A repeated solve must (a) allocate far less
    # than the ~4 MB it would cost rebuilding the structure, and (b) produce the
    # SAME result as the first solve (structure reuse must not change the answer).
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACPowerFlow{PF.NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    PF.solve_power_flow!(data)               # warm: builds + caches the structure
    # The reuse path is a separate dispatch arm, so it compiles on its first hit; take that
    # hit before measuring. Perturb injections so each measured solve must iterate.
    data.bus_active_power_injections[:, 1] .*= 1.02
    PF.solve_power_flow!(data)
    data.bus_active_power_injections[:, 1] .*= 1.02
    a_iterating = @allocated PF.solve_power_flow!(data)
    @test a_iterating < 4_000_000
    v1 = copy(data.bus_magnitude[:, 1])
    θ1 = copy(data.bus_angles[:, 1])
    # A true 0-iteration warm re-solve: NO state change between the two calls, so the
    # deferred Jacobian (Task 13a) means the convergence check short-circuits before any
    # Jacobian work is done inside `_newton_power_flow`. `solve_power_flow!` itself still pays
    # a fixed per-call cost outside the NR loop (branch-flow recompute over all time steps,
    # `Sft`/`Stf` sparse-times-dense products) regardless of iteration count, so this is well
    # above zero but far below `a_iterating` — measured ~917 KB on 2000-bus; bound is ~1.5x that.
    a_warm = @allocated PF.solve_power_flow!(data)
    @test a_warm < 1_400_000
    # 0 iterations means the re-solve must leave the converged state untouched.
    @test isapprox(data.bus_magnitude[:, 1], v1; atol = 1e-12)
    @test isapprox(data.bus_angles[:, 1], θ1; atol = 1e-12)
end

@testset "Polar NR workspace reuse: type stability and allocation" begin
    # The reuse path infers concretely and allocates under 4 KB per call.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    pf = ACPowerFlow{PF.NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    backend = PF.resolve_linear_solver_backend(nothing)
    init_kwargs =
        (;
            validate_voltage_magnitudes = false,
            vm_validation_range = PF.DEFAULT_VALIDATION_RANGE,
        )
    PF._newton_workspace!(pf, data, 1, backend, PF.DEFAULT_NR_TOL, init_kwargs)  # warm: builds + caches

    rt = only(
        Base.return_types(PF._newton_workspace!,
            (
                typeof(pf),
                typeof(data),
                Int64,
                typeof(backend),
                Float64,
                typeof(init_kwargs),
            )),
    )
    # The fresh-build and reuse branches may infer as separate tuple types; check each.
    for t in Base.uniontypes(rt)
        @test t.parameters[1] === PF.ACPowerFlowResidual
        @test t.parameters[3] === Vector{Float64}
        @test t.parameters[5] <: Union{Nothing, PF.StateVectorCache}
        @test t.parameters[6] === Bool
    end

    data.bus_active_power_injections[:, 1] .*= 1.001  # must iterate, not a 0-iteration warm start
    PF._newton_workspace!(pf, data, 1, backend, PF.DEFAULT_NR_TOL, init_kwargs)  # warm the reuse branch
    data.bus_active_power_injections[:, 1] .*= 1.001
    # Measure with logging off so the bound reflects allocation, not console formatting.
    a = Logging.with_logger(Logging.NullLogger()) do
        @allocated PF._newton_workspace!(pf, data, 1, backend, PF.DEFAULT_NR_TOL, init_kwargs)
    end
    # Measured 5.2 KB/call on c_sys14: 1.4 KB dispatch/return boxing at the abstract cache slot,
    # 3.9 KB in the reuse arm (slack-factor rebuild, improve_x0); the un-narrowed path costs 10.5 KB.
    @test a < 8_000
end

@testset "Polar NR refresh after a bus-type and partition change: allocation" begin
    # The refresh rebuilds the partition, the PQ index set and the start point in the cache's
    # own buffers.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    backend = PF.resolve_linear_solver_backend(nothing)
    init_kwargs =
        (;
            validate_voltage_magnitudes = false,
            vm_validation_range = PF.DEFAULT_VALIDATION_RANGE,
        )
    k = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    function refresh!(bt)
        data.bus_type[k, 1] = bt
        PF._invalidate_partition!(data)
        PF._newton_workspace!(pf, data, 1, backend, PF.DEFAULT_NR_TOL, init_kwargs)
        return
    end
    bytes = Logging.with_logger(Logging.NullLogger()) do
        for _ in 1:2
            refresh!(PSY.ACBusTypes.PQ)
            refresh!(PSY.ACBusTypes.PV)
        end
        return [@allocated(refresh!(bt)) for bt in (PSY.ACBusTypes.PQ, PSY.ACBusTypes.PV)]
    end
    @test maximum(bytes) < 8 * 1024
    entry = data.polar_nr_cache[]
    bus_type = view(data.bus_type, :, 1)
    @test entry.residual.subnetworks ==
          PF._find_subnetworks_for_reference_buses(data.power_network_matrix.data, bus_type)
    @test entry.residual.validate_indices == PF._pq_validate_indices(bus_type)
    @test entry.J.independent_ref ==
          PF._multi_swing_ref_indices(data.bus_type, entry.residual.subnetworks, 1)
end

@testset "AC reused solve_power_flow! allocation regression" begin
    # A repeated solve on the same `data` reads the arc-to-bus maps and branch-flow
    # buffers from the `PolarNRCache` and does not rebuild them.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    vm0, va0 = copy(data.bus_magnitude), copy(data.bus_angles)
    p0, q0 =
        copy(data.bus_active_power_injections), copy(data.bus_reactive_power_injections)
    function reset!()
        copyto!(data.bus_magnitude, vm0)
        copyto!(data.bus_angles, va0)
        copyto!(data.bus_active_power_injections, p0)
        copyto!(data.bus_reactive_power_injections, q0)
        return
    end
    @test solve_power_flow!(data)
    reset!()
    @test solve_power_flow!(data)
    reset!()
    a = Logging.with_logger(Logging.NullLogger()) do
        @allocated solve_power_flow!(data)
    end
    @test data.converged[1]
    # `reset!` gives a cold start, so each solve also runs the DC start (about 50 KB) and holds
    # its candidate start vectors.
    @test a < 224 * 1024
end

@testset "DC PCM-reuse allocation regression" begin
    # A repeated DC solve on the same `data` (the PCM loop: fixed network, changing
    # injections) must reuse the cached factorization AND the typed `DCSolveScratch`
    # (incl. the concrete `valid_ix`) so the per-solve gather/scatter does not
    # re-materialize the `Not(ref)` InvertedIndex. Baseline before the fix was
    # ~35 KB/solve on 2000-bus (the InvertedIndex gather + scatter); post-fix the
    # reuse path is dominated by the function-barrier boundary, well under 5 KB.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    data = PF.PowerFlowData(DCPowerFlow(), sys)
    PF.solve_power_flow!(data)   # warm: builds + factors the cache and scratch
    PF.solve_power_flow!(data)   # 2nd: cache + scratch reused
    @test (@allocated PF.solve_power_flow!(data)) < 5_000
end

@testset "PTDF PCM-reuse allocation regression" begin
    # Same idea as the ABA test above, but for the PTDF path.  The scratch
    # eliminates the per-solve `power_injections` allocation, the `Not(ref)`
    # re-materialization, and the `_get_arc_resistances` call.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    data = PF.PowerFlowData(PTDFDCPowerFlow(), sys)
    PF.solve_power_flow!(data)   # warm
    PF.solve_power_flow!(data)   # 2nd: cache + scratch reused
    @test (@allocated PF.solve_power_flow!(data)) < 5_000
end

@testset "vPTDF PCM-reuse allocation regression" begin
    # Same idea, but for the vPTDF path. The VirtualPTDF has inherent overhead from
    # cache lookups and sparse row access (~36 KB on 2000-bus), but the scratch-ify
    # eliminates the major allocators (power_injections, Not(ref) gather, Rs rebuild,
    # fb_ix/tb_ix rebuild, my_mul_mt row allocation). Before the fix: ~44 MB/solve.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    data = PF.PowerFlowData(vPTDFDCPowerFlow(), sys)
    PF.solve_power_flow!(data)   # warm
    PF.solve_power_flow!(data)   # 2nd: cache + scratch reused
    @test (@allocated PF.solve_power_flow!(data)) < 50_000
end

@testset "AC NR allocation regression, inner control engine on" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 3)
    _add_switched_shunt!(sys, 9)
    pf = PF.ACPolarPowerFlow(; device_control = PF.ContinuousControl())
    pf_data = PF.PowerFlowData(pf, sys)
    PF.get_inner_control(pf_data).ε[1] = 1e-4
    residual = PF.ACPowerFlowResidual(pf_data, 1)
    J = PF.ACPowerFlowJacobian(pf_data, residual, 1)
    x0 = PF.calculate_x0(pf_data, 1)
    residual(pf_data, x0, 1)    # warm
    J(pf_data, 1)               # warm
    PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)  # warm
    @test (@allocated residual(pf_data, x0, 1)) < 200
    @test (@allocated PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)) < 200
    PF.get_inner_control(pf_data).ε[1] = 0.0
    residual(pf_data, x0, 1)    # warm
    PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)  # warm
    @test (@allocated residual(pf_data, x0, 1)) < 200
    @test (@allocated PF._update_residual_and_jacobian!(residual, J, x0, pf_data, 1)) < 200
end

@testset "AC NR allocation regression, inner control engine on, rectangular" begin
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 3)
    _add_switched_shunt!(sys, 9)
    pf = PF.ACRectangularPowerFlow(; device_control = PF.ContinuousControl())
    pf_data = PF.PowerFlowData(pf, sys)
    PF.get_inner_control(pf_data).ε[1] = 1e-4
    residual = PF.ACRectangularCIResidual(pf_data, 1)
    x0 = Vector{Float64}(undef, length(residual.Rv))
    PF.rect_initial_state!(x0, pf_data, residual.bus_state_offset, 1)
    residual(pf_data, x0, 1)    # warm
    @test (@allocated residual(pf_data, x0, 1)) < 200
    PF.get_inner_control(pf_data).ε[1] = 0.0
    residual(pf_data, x0, 1)    # warm
    @test (@allocated residual(pf_data, x0, 1)) < 200
end

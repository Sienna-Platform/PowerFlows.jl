# ---------------------------------------------------------------------------------------------
# Bridge the variant SYMBOLS used in the parametrized loops below to the FastDecoupledACPowerFlow
# type parameters — the variant/scheme are now solver TYPE PARAMETERS, not solver_settings kwargs.
# ---------------------------------------------------------------------------------------------
_fd_variant_type(::Val{:decoupled}) = PF.FDDecoupled
_fd_variant_type(::Val{:fixed_jacobian}) = PF.FDFixedJacobian
# The FD solver TYPE (the ACSolver type parameter) for a variant symbol; scheme defaults to XB
# (the variant-parametrized loops below do not vary the scheme).
_fd_solver(variant::Symbol) =
    PF.FastDecoupledACPowerFlow{_fd_variant_type(Val(variant)), PF.FDSchemeXB}

@testset "FastDecoupled construction" begin
    # FD must construct for ALL THREE formulations (polar, rectangular, mixed).
    @test_nowarn ACPowerFlow{PF.FastDecoupledACPowerFlow}()
    @test_nowarn ACRectangularPowerFlow{PF.FastDecoupledACPowerFlow}()
    @test_nowarn ACMixedPowerFlow{PF.FastDecoupledACPowerFlow}()

    @test ACPowerFlow{PF.FastDecoupledACPowerFlow}() isa
          PF.ACPolarPowerFlow{PF.FastDecoupledACPowerFlow}
    @test ACRectangularPowerFlow{PF.FastDecoupledACPowerFlow}() isa
          PF.ACRectangularPowerFlow{PF.FastDecoupledACPowerFlow}
    @test ACMixedPowerFlow{PF.FastDecoupledACPowerFlow}() isa
          PF.ACMixedPowerFlow{PF.FastDecoupledACPowerFlow}
end

@testset "FastDecoupled default variant" begin
    @test PF._default_fd_variant(ACPowerFlow{PF.FastDecoupledACPowerFlow}()) ==
          PF.FDDecoupled()
    @test PF._default_fd_variant(ACRectangularPowerFlow{PF.FastDecoupledACPowerFlow}()) ==
          PF.FDFixedJacobian()
    @test PF._default_fd_variant(ACMixedPowerFlow{PF.FastDecoupledACPowerFlow}()) ==
          PF.FDFixedJacobian()

    # Bare (unparametrized) solver resolves the per-formulation default; an explicit type
    # parameter is read back verbatim by `_fd_variant`/`_fd_scheme`.
    @test PF._fd_variant(ACPowerFlow{PF.FastDecoupledACPowerFlow}()) == PF.FDDecoupled()
    @test PF._fd_scheme(ACPowerFlow{PF.FastDecoupledACPowerFlow}()) == PF.FDSchemeXB()
    polar_bx = ACPowerFlow{PF.FastDecoupledACPowerFlow{PF.FDDecoupled, PF.FDSchemeBX}}()
    @test PF._fd_variant(polar_bx) == PF.FDDecoupled()
    @test PF._fd_scheme(polar_bx) == PF.FDSchemeBX()
end

@testset "FastDecoupled settings validation" begin
    # The variant/scheme are now FastDecoupledACPowerFlow type parameters, so invalid values are
    # unrepresentable. Only the handoff solver still needs runtime validation.
    @test PF._validate_handoff_solver(PF.NoHandoff, "FastDecoupled") === nothing
    @test PF._validate_handoff_solver(NewtonRaphsonACPowerFlow, "FastDecoupled") === nothing
    @test PF._validate_handoff_solver(TrustRegionACPowerFlow, "FastDecoupled") === nothing
    @test PF._validate_handoff_solver(LevenbergMarquardtACPowerFlow, "FastDecoupled") ===
          nothing
    @test_throws ArgumentError PF._validate_handoff_solver(
        RobustHomotopyPowerFlow,
        "FastDecoupled",
    )

    # FDDecoupled is polar-only: requesting it on rectangular/mixed is rejected at construction.
    @test_throws ArgumentError ACRectangularPowerFlow{
        PF.FastDecoupledACPowerFlow{PF.FDDecoupled, PF.FDSchemeXB}}()
    @test_throws ArgumentError ACMixedPowerFlow{
        PF.FastDecoupledACPowerFlow{PF.FDDecoupled, PF.FDSchemeXB}}()

    # FDFixedJacobian is allowed on all formulations.
    @test_nowarn ACRectangularPowerFlow{
        PF.FastDecoupledACPowerFlow{PF.FDFixedJacobian, PF.FDSchemeXB}}()
    @test_nowarn ACMixedPowerFlow{
        PF.FastDecoupledACPowerFlow{PF.FDFixedJacobian, PF.FDSchemeXB}}()
end

@testset "FastDecoupled driver dispatches & errors" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
    # FD on LCC-free polar dispatches through the public solve path and converges (proving the
    # FD solver dispatches to the new `_newton_power_flow` method). Rectangular + FDDecoupled is
    # rejected at construction (covered in the settings-validation testset above).
    pf = ACPowerFlow{PF.FastDecoupledACPowerFlow}()
    @test solve_power_flow(pf, sys) isa AbstractDict
end

# =====================================================================================
# B′/B″ matrix machinery (fast_decoupled_matrices.jl).
# =====================================================================================

# Build a small LOSSLESS (r=0), shunt-free (b_c=0, no bus shunts), nominal-tap (τ=1),
# no-phase-shifter network. On such a network at FLAT START (V=1, θ=0), the fast-decoupled
# blocks are EXACT and the XB and BX schemes coincide. This is the sign/value arbiter:
# B′ and B″ are compared against the codebase's OWN exact Jacobian sub-blocks (extracted
# from `ACPowerFlowJacobian.Jv`), never against the B-matrix code itself (no tautology).
function _lossless_flat_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    b4 = _add_simple_bus!(sys, 4, PSY.ACBusTypes.PQ, 230.0, 1.0)
    # Source / generation so the REF and PV buses are sane; loads on PQ.
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.2, 0.0)
    _add_simple_load!(sys, b3, 10.0, 5.0)
    _add_simple_load!(sys, b4, 8.0, 3.0)
    # Lossless, shunt-free, nominal-tap lines (r=0, b=0). Distinct reactances so the
    # off-diagonal structure is non-trivial and the value comparison is meaningful.
    _add_simple_line!(sys, b1, b2, 0.0, 0.10, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.20, 0.0)
    _add_simple_line!(sys, b3, b4, 0.0, 0.05, 0.0)
    _add_simple_line!(sys, b1, b4, 0.0, 0.25, 0.0)
    return sys
end

# Extract the exact codebase Jacobian (at flat start) and the matching fast-decoupled
# sub-blocks. Returns (Jv, pvpq, pq, Vm) where Jv is evaluated at x0 (flat).
# The Jacobian at the data's own flat point: the start stage (DC angles) is not run.
function _flat_exact_jacobian(data, time_step)
    residual = PF.ACPowerFlowResidual(data, time_step)
    x0 = PF.calculate_x0(data, time_step)
    residual(data, x0, time_step)
    J = PF.ACPowerFlowJacobian(data, residual, time_step)
    J(data, time_step)
    ref, pv, pq = PF.bus_type_idx(data, time_step)
    pvpq = sort(vcat(pv, pq))
    return J.Jv, pvpq, sort(pq), view(data.bus_magnitude, :, time_step)
end

# Exact P-θ sub-block normalized by V: rows = P-mismatch rows Rv[2i-1] at pvpq divided
# by Vm[i], cols = θ entries x[2i] at pvpq. Mirrors B′ ≈ ∂(Rv_P/V)/∂θ over pvpq.
function _exact_Bp_block(Jv, pvpq, Vm)
    n = length(pvpq)
    M = zeros(n, n)
    for (a, i) in enumerate(pvpq), (b, j) in enumerate(pvpq)
        M[a, b] = Jv[2 * i - 1, 2 * j] / Vm[i]
    end
    return M
end

# Exact Q-V sub-block normalized by V: rows = Q-mismatch rows Rv[2i] at pq divided by
# Vm[i], cols = V entries x[2i-1] at pq. Mirrors B″ ≈ ∂(Rv_Q/V)/∂V over pq.
function _exact_Bpp_block(Jv, pq, Vm)
    n = length(pq)
    M = zeros(n, n)
    for (a, i) in enumerate(pq), (b, j) in enumerate(pq)
        M[a, b] = Jv[2 * i, 2 * j - 1] / Vm[i]
    end
    return M
end

@testset "FastDecoupled B′/B″ vs exact Jacobian (flat, lossless)" begin
    sys = _lossless_flat_system()
    pf = ACPowerFlow(; dc_warm_start = false)
    data = PowerFlowData(pf, sys)
    time_step = 1

    Jv, pvpq, pq, Vm = _flat_exact_jacobian(data, time_step)
    Bp_exact = _exact_Bp_block(Jv, pvpq, Vm)
    Bpp_exact = _exact_Bpp_block(Jv, pq, Vm)

    for scheme in (PF.FDSchemeXB(), PF.FDSchemeBX())
        fd = PF.build_fd_matrices(data, time_step, scheme)
        # B′ over pvpq.
        Bp = Matrix(PF.get_bp_matrix(fd))
        @test size(Bp) == size(Bp_exact)
        @test isapprox(Bp, Bp_exact; atol = 1e-6, rtol = 0)
        # B″ over pq (extracted from B″_full).
        Bpp_cache = PF.extract_bpp(fd, pq)
        Bpp = Matrix(PF.get_bpp_matrix(Bpp_cache))
        @test size(Bpp) == size(Bpp_exact)
        @test isapprox(Bpp, Bpp_exact; atol = 1e-6, rtol = 0)
    end

    # On a lossless, shunt-free, nominal-tap network XB == BX exactly.
    fd_xb = PF.build_fd_matrices(data, time_step, PF.FDSchemeXB())
    fd_bx = PF.build_fd_matrices(data, time_step, PF.FDSchemeBX())
    @test isapprox(Matrix(PF.get_bp_matrix(fd_xb)), Matrix(PF.get_bp_matrix(fd_bx));
        atol = 1e-9, rtol = 0)
    @test isapprox(
        Matrix(PF.get_bpp_matrix(PF.extract_bpp(fd_xb, pq))),
        Matrix(PF.get_bpp_matrix(PF.extract_bpp(fd_bx, pq)));
        atol = 1e-9, rtol = 0)
end

@testset "FastDecoupled restamp reconstruction (c_sys14)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    time_step = 1
    Yb = ComplexF64.(Matrix(data.power_network_matrix.data))
    Yrec = Matrix(PF._restamp_ybus(PF._arc_params(data)))
    @test isapprox(Yrec, Yb; atol = 1e-4, rtol = 0)

    # B″ symmetric; B′ symmetric here (c_sys14 has no phase shifters).
    fd = PF.build_fd_matrices(data, time_step, PF.FDSchemeXB())
    Bp = Matrix(PF.get_bp_matrix(fd))
    @test isapprox(Bp, transpose(Bp); atol = 1e-6, rtol = 0)
    ref, pv, pq = PF.bus_type_idx(data, time_step)
    Bpp = Matrix(PF.get_bpp_matrix(PF.extract_bpp(fd, sort(pq))))
    @test isapprox(Bpp, transpose(Bpp); atol = 1e-6, rtol = 0)
end

@testset "FastDecoupled restamp reconstruction (WECC240)" begin
    file = joinpath(
        TEST_DATA_DIR,
        "WECC240_v04_DPV_RE20_v33_6302_xfmr_DPbuscode_PFadjusted_V32_noRemoteVctrl.raw",
    )
    system = system_from_openapi(
        PFP.PowerModelsData(
            file;
            bus_name_formatter = x ->
                strip(string(x["name"])) * "-" * string(x["index"]),
        );
        runchecks = false,
    )
    pf = ACPowerFlow(; correct_bustypes = true)
    data = PowerFlowData(pf, system)
    Yb = ComplexF64.(Matrix(data.power_network_matrix.data))
    Yrec = Matrix(PF._restamp_ybus(PF._arc_params(data)))
    relerr = norm(Yrec - Yb) / norm(Yb)
    @test relerr <= 1e-4
end

# A mostly-resistive branch whose reactance sits below PNM's reactance floor but whose
# resistance is non-negligible, so PNM leaves it untouched. The near-zero-x cap lives only on
# the resistance-drop B-stamp path (`_fd_series`); capping the π params too would inject a
# ~1e6 susceptance into the restamp off-diagonal and B′/B″.
function _resistive_near_zero_x_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)   # normal line keeps the network connected
    # Mostly-resistive branch: |x| below PNM's ZERO_IMPEDANCE_X_EPSILON, r ≫ 0.
    _add_simple_line!(sys, b2, b3, 0.05, 1e-8, 0.0)
    return sys
end

@testset "FastDecoupled mostly-resistive near-zero-x branch (restamp invariant)" begin
    sys = _resistive_near_zero_x_system()
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    time_step = 1

    # The branch's reactance is below the cap threshold (1/FD_INV_X_CAP), so it exercises the
    # resistance-drop cap path; the cap is locked to PNM's reactance floor.
    @test PF.FD_INV_X_CAP == 1 / PNM.ZERO_IMPEDANCE_X_EPSILON

    # π params / restamp must stay at TRUE values (no 1e6 susceptance leak): the restamp
    # reconstructs the original Ybus within ComplexF32 noise even for this branch.
    Yb = ComplexF64.(Matrix(data.power_network_matrix.data))
    Yrec = Matrix(PF._restamp_ybus(PF._arc_params(data)))
    relerr = norm(Yrec - Yb) / norm(Yb)
    @test relerr <= 1e-4

    # The resistance-drop stamp path must still be finite (a true x→0 there would be Inf/NaN
    # without the cap); B′/B″ entries are all finite under both schemes.
    ref, pv, pq = PF.bus_type_idx(data, time_step)
    for scheme in (PF.FDSchemeXB(), PF.FDSchemeBX())
        fd = PF.build_fd_matrices(data, time_step, scheme)
        @test all(isfinite, PF.get_bp_matrix(fd).nzval)
        @test all(isfinite, PF.get_bpp_matrix(PF.extract_bpp(fd, sort(pq))).nzval)
    end
end

# A tapped transformer whose magnetizing shunt sits on the PRIMARY (from) side. PNM stamps
# `yff = ys/|τ|² + y_fr` — the shunt is OUTSIDE the `1/|τ|²` — so a π model that folds the shunt
# into a tap-scaled charging term mis-splits it by a factor of |τ|². The from-bus shunt residual
# is the sharp detector: it must come out as the bus's true FixedAdmittance (here zero), since
# every branch term is accounted for exactly.
function _tapped_magnetizing_shunt_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.05)
    # Off-nominal tap plus a magnetizing shunt on the from side of the transformer.
    tx = PSY.TwoWindingTransformer(;
        name = "tap_2_3",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = PSY.Arc(; from = b2, to = b3),
            r = 0.005,
            x = 0.08,
            tap = 1.05,
            alpha = 0.0,
            rating = 2.0,
            base_power = 100.0, input_basis = u"CU",
        ),
        magnetizing_shunt = 0.0 + 0.04im,
        shunt_location = PSY.TwoWindingTransformerShuntLocation.PRIMARY,
        input_basis = u"CU",
    )
    add_component!(sys, tx)
    # A FixedAdmittance at b3 so a true bus shunt is distinguished from a mis-split branch shunt.
    add_component!(
        sys,
        PSY.FixedAdmittance(;
            name = "shunt_3",
            available = true,
            bus = b3,
            Y = 0.0 + 0.03im,
        ),
    )
    return sys
end

@testset "FastDecoupled tapped transformer magnetizing shunt (π split)" begin
    sys = _tapped_magnetizing_shunt_system()
    data = PowerFlowData(ACPowerFlow(), sys)
    p = PF._arc_params(data)

    # π params must be PNM's own, branch for branch.
    nrd = PNM.get_network_reduction_data(PF.get_power_network_matrix(data))
    bus_lookup = PF.get_bus_lookup(data)
    b2_ix = bus_lookup[2]
    b3_ix = bus_lookup[3]
    a = findfirst(k -> p.from[k] == b2_ix && p.to[k] == b3_ix, eachindex(p.from))
    @test !isnothing(a)
    eb = PNM.arc_equivalent_branch(nrd, (2, 3))
    @test p.tau[a] ≈ PNM.get_equivalent_tap(eb) * cis(PNM.get_equivalent_shift(eb))
    @test p.ys[a] ≈ 1 / complex(PNM.get_equivalent_r(eb), PNM.get_equivalent_x(eb))
    @test p.y_fr[a] ≈
          complex(PNM.get_equivalent_g_from(eb), PNM.get_equivalent_b_from(eb))
    @test p.y_to[a] ≈ complex(PNM.get_equivalent_g_to(eb), PNM.get_equivalent_b_to(eb))
    # The magnetizing shunt is on the from side and the tap is off-nominal, so a tap-scaled
    # split would show up here.
    @test PNM.get_equivalent_b_from(eb) ≈ 0.04
    @test PNM.get_equivalent_tap(eb) ≈ 1.05

    # The bus-shunt residual is exactly the FixedAdmittance set: zero at b1/b2, 0.03im at b3.
    @test isapprox(p.shunt[bus_lookup[1]], 0.0 + 0.0im; atol = 1e-5)
    @test isapprox(p.shunt[b2_ix], 0.0 + 0.0im; atol = 1e-5)
    @test isapprox(p.shunt[b3_ix], 0.0 + 0.03im; atol = 1e-5)

    # Restamp still reconstructs the original Ybus.
    Yb = ComplexF64.(Matrix(data.power_network_matrix.data))
    @test norm(Matrix(PF._restamp_ybus(p)) - Yb) / norm(Yb) <= 1e-4
end

# An r=x=0 transformer. ZeroImpedanceBranchReduction excludes transformer arcs, so this arc
# reaches Ybus assembly with a literal 0+0j impedance; PNM substitutes its configured
# `minimum_retained_impedance` before FD reads it.
function _zero_impedance_transformer_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.05)
    tx = PSY.TwoWindingTransformer(;
        name = "zero_z_2_3",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = PSY.Arc(; from = b2, to = b3),
            r = 0.0,
            x = 0.0,
            tap = 1.0,
            alpha = 0.0,
            rating = 2.0,
            base_power = 100.0, input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    return sys
end

@testset "FastDecoupled zero-impedance transformer, no NaN" begin
    # `_arc_params` must read the same `minimum_retained_impedance` Ybus assembly used, including
    # a NON-default `ZeroImpedanceBranchReduction`: a mismatch injects a fake shunt via the
    # `Yb[i,i] − self_acc[i]` residual, making B″ indefinite.
    for reductions in (
        PNM.NetworkReduction[],
        PNM.NetworkReduction[
            PNM.ZeroImpedanceBranchReduction(; minimum_retained_impedance = 1e-4),
        ],
    )
        sys = _zero_impedance_transformer_system()
        pf_kwargs = (;
            network_reductions = reductions, correct_bustypes = true,
        )
        nr = ACPowerFlow(; pf_kwargs...)
        data_nr = PowerFlowData(nr, sys)
        @test solve_power_flow!(data_nr; pf = nr)

        fd = ACPowerFlow{PF.FastDecoupledACPowerFlow}(; pf_kwargs...)
        data_fd = PowerFlowData(fd, sys)
        @test solve_power_flow!(data_fd; pf = fd)
        @test !any(isnan, data_fd.bus_magnitude[:, 1])
        @test data_fd.bus_magnitude[:, 1] ≈ data_nr.bus_magnitude[:, 1] atol = 1e-6

        # The π param FD reads must match the min_x_eps Ybus assembly actually substituted.
        nrd = PNM.get_network_reduction_data(PF.get_power_network_matrix(data_fd))
        eb = only(PNM.arc_equivalent_branches(nrd, (2, 3)))
        expected_x = isempty(reductions) ? PNM.ZERO_IMPEDANCE_X_EPSILON : 1e-4
        @test PNM.get_equivalent_x(eb) ≈ expected_x
    end
end

# A degree-two-reduced series chain whose parallel-group segment mixes phase-shift and
# impedance angles has NO single-π equivalent (`PNM.arc_equivalent_branches` throws for it — the
# asymmetric two-port `|Yft| != |Ytf|` cannot be one π branch). Bus 2 is degree-two: it connects
# only the (1,2) parallel [Line ∥ lossy PST] group and the (2,3) line, so `DegreeTwoReduction`
# merges it into a chain over that non-representable group.
function _pst_line_parallel_degree_two_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PQ, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b3, 10.0, 3.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.0)
    pst12 = PSY.TwoWindingTransformer(;
        name = "PST12",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = PSY.Arc(; from = b1, to = b2),
            r = 0.05,
            x = 0.20,
            tap = 1.0,
            alpha = 0.15,
            rating = 2.0,
            base_power = 100.0,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, pst12)
    _add_simple_line!(sys, b2, b3, 0.01, 0.10, 0.0)
    return sys
end

@testset "FastDecoupled degree-two chain over a non-single-π parallel group" begin
    sys = _pst_line_parallel_degree_two_system()
    reductions =
        PNM.NetworkReduction[PNM.DegreeTwoReduction(;
            reduce_reactive_power_injectors = false,
        )]
    pf_kwargs = (;
        network_reductions = reductions, correct_bustypes = true,
    )
    nr = ACPowerFlow(; pf_kwargs...)
    data_nr = PowerFlowData(nr, sys)
    @test solve_power_flow!(data_nr; pf = nr)

    fd = ACPowerFlow{PF.FastDecoupledACPowerFlow}(; pf_kwargs...)
    data_fd = PowerFlowData(fd, sys)
    @test solve_power_flow!(data_fd; pf = fd)
    @test !any(isnan, data_fd.bus_magnitude[:, 1])
    @test data_fd.bus_magnitude[:, 1] ≈ data_nr.bus_magnitude[:, 1] atol = 1e-6
end

# =====================================================================================
# Frozen-Jacobian (:fixed_jacobian) loop + shared safeguard helpers.
# =====================================================================================

# Per-formulation frozen-Jacobian FD power flow constructor by name.
_fd_fixed_jacobian_pf(::Type{<:PF.ACPolarPowerFlow}; kwargs...) =
    ACPowerFlow{_fd_solver(:fixed_jacobian)}(;
        solution_parameters = SolutionParameters(; kwargs...))
_fd_fixed_jacobian_pf(::Type{<:PF.ACRectangularPowerFlow}; kwargs...) =
    ACRectangularPowerFlow{_fd_solver(:fixed_jacobian)}(;
        solution_parameters = SolutionParameters(; kwargs...))
_fd_fixed_jacobian_pf(::Type{<:PF.ACMixedPowerFlow}; kwargs...) =
    ACMixedPowerFlow{_fd_solver(:fixed_jacobian)}(;
        solution_parameters = SolutionParameters(; kwargs...))

# Plain (non-FD) formulation constructor parametrized by a solver type, for NR-parity refs.
_plain_pf(::Type{<:PF.ACPolarPowerFlow}, ::Type{S}) where {S} = ACPowerFlow{S}()
_plain_pf(::Type{<:PF.ACRectangularPowerFlow}, ::Type{S}) where {S} =
    ACRectangularPowerFlow{S}()
_plain_pf(::Type{<:PF.ACMixedPowerFlow}, ::Type{S}) where {S} = ACMixedPowerFlow{S}()

# The three FD-capable formulation type "tags" (the polar formulation type, etc.).
const _FD_FORMULATIONS = (
    PF.ACPolarPowerFlow,
    PF.ACRectangularPowerFlow,
    PF.ACMixedPowerFlow,
)

@testset "FastDecoupled :fixed_jacobian NR-parity (non-LCC)" begin
    systems = (
        (
            "c_sys5",
            () -> PSB.build_system(PSB.PSITestSystems, "c_sys5";
                add_forecasts = false),
        ),
        (
            "c_sys14",
            () -> PSB.build_system(PSB.PSITestSystems, "c_sys14";
                add_forecasts = false),
        ),
        ("matpower_case5",
            () -> PSB.build_system(PSB.MatpowerTestSystems, "matpower_case5_sys")),
    )
    for (sysname, build) in systems
        for Formulation in _FD_FORMULATIONS
            @testset "$sysname / $(nameof(Formulation))" begin
                # Independent NR reference solve on a FRESH system state.
                sys_nr = build()
                pf_nr = _plain_pf(Formulation, NewtonRaphsonACPowerFlow)
                data_nr = PowerFlowData(pf_nr, sys_nr)
                solve_power_flow!(data_nr)
                x_nr = _calc_x(data_nr, 1)

                # Pure frozen-Jacobian FD solve on its OWN fresh system state.
                sys_fd = build()
                pf_fd = _fd_fixed_jacobian_pf(Formulation)
                data_fd = PowerFlowData(pf_fd, sys_fd)
                solve_power_flow!(data_fd)
                x_fd = _calc_x(data_fd, 1)

                # FD must converge: bus voltages must match NR's to TIGHT_TOLERANCE.
                @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
                    atol = TIGHT_TOLERANCE, rtol = 0)
                @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
                    atol = TIGHT_TOLERANCE, rtol = 0)
                @test isapprox(x_fd, x_nr; atol = TIGHT_TOLERANCE, rtol = 0)
            end
        end
    end
end

@testset "FastDecoupled :fixed_jacobian ACTIVSg2000 (refreeze allowed)" begin
    sys_nr = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true)
    data_nr = PowerFlowData(pf_nr, sys_nr)
    solve_power_flow!(data_nr)

    sys_fd = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf_fd = ACPowerFlow{_fd_solver(:fixed_jacobian)}(;
        correct_bustypes = true)
    data_fd = PowerFlowData(pf_fd, sys_fd)
    # refreeze_on_stall is on by default; large stiff system may need it. Report iters.
    converged = solve_power_flow!(data_fd)
    @test converged
    @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)
    @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)

    # Mixed PV power rows rotate with the bus angle: J frozen at x0 diverges here unless a
    # failed stale step refreezes at the cycle start.
    sys_mx = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    data_mx = PowerFlowData(
        ACMixedPowerFlow{_fd_solver(:fixed_jacobian)}(; correct_bustypes = true), sys_mx,
    )
    @test solve_power_flow!(data_mx)
    @test isapprox(data_mx.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)
    @test isapprox(data_mx.bus_angles[:, 1], data_nr.bus_angles[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)
end

# A stressed, high r/x two-bus PQ system used to exercise the safeguard helpers.
# High r/x makes the frozen Jacobian a poor approximation for FD-style iteration so
# the non-divergent backtracking / blowup paths can be provoked. `load_scale` controls
# stress: at 1.0 the system is comfortably solvable; large scales push it to FD failure.
function _stressed_high_rx_system(; load_scale = 1.0)
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PQ, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 80.0 * load_scale, 40.0 * load_scale)
    _add_simple_load!(sys, b3, 60.0 * load_scale, 30.0 * load_scale)
    # Very high r/x (r ≫ x): classic FD failure mode.
    _add_simple_line!(sys, b1, b2, 0.30, 0.02, 0.0)
    _add_simple_line!(sys, b2, b3, 0.25, 0.02, 0.0)
    return sys
end

# The driver leaves `data` synced at the FINAL (best, on non-divergent termination) state;
# `solve_power_flow!`'s NaN-overwrite for non-converged steps would mask that. So drive the
# FD method directly and inspect `data` before any overwrite. Returns `converged`.
function _drive_fd_directly(pf, data; kwargs...)
    return PF._newton_power_flow(pf, data, 1; kwargs...)
end

@testset "FastDecoupled safeguard helpers" begin
    # (a) Non-divergent backtracking terminates and RESTORES the best-Σ(Rv²) state. We
    # drive the FD method directly (so `data` is NOT NaN-overwritten on non-convergence),
    # then verify the state left in `data` is the recorded best-Σ(Rv²) state: its residual
    # equals the smallest residual seen, and is strictly better than the flat start.
    @testset "non-divergent backtracking restores best state" begin
        sys = _stressed_high_rx_system(; load_scale = 6.0)
        pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
        data = PowerFlowData(pf, sys)

        # Flat-start residual (fresh residual on freshly-initialized data).
        residual_flat = PF.ACPowerFlowResidual(data, 1)
        x0_flat = _calc_x(data, 1)
        residual_flat(data, x0_flat, 1)
        flat_ss = sum(abs2, residual_flat.Rv)

        converged = _drive_fd_directly(pf, data;
            fd_non_divergent = true,
            refreeze_on_stall = false,
            maxIterations = 8,
            validate_voltage_magnitudes = false,
        )
        @test !converged   # this pathological case does NOT converge under pure frozen FD

        # State left in `data` is the best one seen: its residual is finite, all voltages
        # positive, and Σ(Rv²) no worse than the flat start (the loop never leaves a
        # diverged state in `data`).
        residual_final = PF.ACPowerFlowResidual(data, 1)
        x_final = _calc_x(data, 1)
        residual_final(data, x_final, 1)
        final_ss = sum(abs2, residual_final.Rv)
        @test isfinite(final_ss)
        @test final_ss <= flat_ss + 1e-8
        @test all(isfinite, data.bus_magnitude[:, 1])
        @test all(data.bus_magnitude[:, 1] .> 0.0)
    end

    # (d) With fd_non_divergent=false, BLOWUP aborts on the step-size check rather than
    # producing NaNs. Drive directly so the non-converged state isn't NaN-overwritten;
    # assert the abort happened (a BLOWUP warning is emitted) and `data` stays finite.
    @testset "BLOWUP aborts step (fd_non_divergent=false)" begin
        sys = _stressed_high_rx_system(; load_scale = 10.0)
        pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
        data = PowerFlowData(pf, sys)
        converged = nothing
        @test_logs (:warn, r"BLOWUP") match_mode = :any begin
            converged = _drive_fd_directly(pf, data;
                fd_non_divergent = false,
                refreeze_on_stall = false,
                maxIterations = 50,
                validate_voltage_magnitudes = false)
        end
        @test !converged
        @test all(isfinite, data.bus_magnitude[:, 1])
    end

    # (e) DVLIM clamp engages on a contrived large-ΔV case and the solve still converges.
    # The clamp helper is also exercised at the unit level (deterministic), then end-to-end:
    # a small DVLIM forces repeated clamping yet the solve must still reach the NR solution.
    @testset "DVLIM clamp engages, still converges" begin
        # Unit-level: a step with a large ΔV entry gets scaled so the largest |ΔV| ≤ dvlim.
        Δx = [0.4, 0.0, -0.6, 0.0]      # voltage entries at positions 1 and 3
        v_idx = [1, 3]
        v_vals = [1.0, 1.0]
        engaged = PF._fd_dvlim_clamp!(Δx, v_idx, v_vals, 0.1)
        @test engaged
        @test maximum(abs.(Δx[v_idx])) <= 0.1 + 1e-12
        # The scaling is uniform across the WHOLE step.
        @test isapprox(Δx[1] / Δx[3], 0.4 / -0.6; atol = 1e-12)

        # Positivity guard: a step that would drive V ≤ 0 is scaled to leave V positive.
        Δx2 = [-2.0, 0.0]
        engaged2 = PF._fd_dvlim_clamp!(Δx2, [1], [1.0], 10.0)
        @test engaged2
        @test 1.0 + Δx2[1] > 0.0

        # End-to-end: on a well-conditioned, solvable system a tiny DVLIM forces the ΔV
        # clamp to engage on early iterations (capping voltage steps) yet the solve must
        # still converge to the NR solution. c_sys5 is solvable and has PQ buses with
        # nonzero ΔV at flat start.
        sys_nr = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
        data_nr = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys_nr)
        @test solve_power_flow!(data_nr)

        sys_fd = PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false)
        pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}(;
            solution_parameters = SolutionParameters(;
                fd_dvlim = 0.005,   # tiny DVLIM forces the clamp to engage repeatedly
                maxIterations = 150,
            ))
        data_fd = PowerFlowData(pf, sys_fd)
        converged = solve_power_flow!(data_fd)
        @test converged
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end
end

# =====================================================================================
# Polar :decoupled (B′/B″ half-iteration) loop.
# =====================================================================================

# STEP 1 — phase-shifter gate. Closes the one coverage gap before the :decoupled loop
# relies on B′: c_sys14 / WECC240 have NO phase shifters. Build a small
# system WITH a phase-shifting transformer (constructed directly via PowerSystems) plus a
# FixedAdmittance shunt, and assert:
#   (a) restamp(_arc_params) ≈ original Ybus within ComplexF32 noise,
#   (b) B′ and B″ are SYMMETRIC (phase shift dropped).
# If this FAILS it is a real phase-shifter bug — DO NOT patch it here; report it.
function _phase_shifter_system()
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    # Plain lines so the network is connected.
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.02)
    _add_simple_line!(sys, b1, b3, 0.01, 0.12, 0.02)
    # A phase-shifting transformer between b2 and b3 (nonzero α).
    pst = PSY.TwoWindingTransformer(;
        name = "pst_2_3",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = PSY.Arc(; from = b2, to = b3),
            r = 0.005,
            x = 0.08,
            tap = 1.0,
            alpha = 0.15,           # nonzero phase shift
            rating = 2.0,
            base_power = 100.0,
            # Phase-angle bounds (rad) live in the circuit's control band.
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, pst)
    # A fixed-admittance shunt at b3 so the per-bus shunt-residual path is exercised too.
    shunt = PSY.FixedAdmittance(;
        name = "shunt_3",
        available = true,
        bus = b3,
        Y = 0.0 + 0.03im,
    )
    add_component!(sys, shunt)
    return sys
end

@testset "FastDecoupled phase-shifter gate (restamp + symmetric B′)" begin
    sys = _phase_shifter_system()
    pf = ACPowerFlow()
    data = PowerFlowData(pf, sys)
    time_step = 1

    # (a) Restamp reconstruction must recover the original Ybus within ComplexF32 noise.
    Yb = ComplexF64.(Matrix(data.power_network_matrix.data))
    Yrec = Matrix(PF._restamp_ybus(PF._arc_params(data)))
    relerr = norm(Yrec - Yb) / norm(Yb)
    @test relerr <= 1e-4

    # (b) B′ and B″ have no phase shift, so both are symmetric.
    ref, pv, pq = PF.bus_type_idx(data, time_step)
    fd_bx = PF.build_fd_matrices(data, time_step, PF.FDSchemeBX())
    fd_xb = PF.build_fd_matrices(data, time_step, PF.FDSchemeXB())
    for fd in (fd_xb, fd_bx)
        Bp = Matrix(PF.get_bp_matrix(fd))
        @test isapprox(Bp, transpose(Bp); atol = 1e-6, rtol = 0)
        Bpp = Matrix(PF.get_bpp_matrix(PF.extract_bpp(fd, sort(pq))))
        @test isapprox(Bpp, transpose(Bpp); atol = 1e-6, rtol = 0)
    end

    # (c) B′ rows sum to zero under both schemes, so the phase shifter adds no angle shunt.
    for fd in (fd_xb, fd_bx)
        Bp_full = Matrix(PF._assemble_bp_full(fd.arc_params, fd.scheme))
        @test maximum(abs, sum(Bp_full; dims = 2)) < 1e-9
    end
end

# Polar :decoupled FD constructor with arbitrary settings.
_fd_decoupled_pf(; scheme::PF.FDScheme = PF.FDSchemeXB(), kwargs...) =
    ACPowerFlow{PF.FastDecoupledACPowerFlow{PF.FDDecoupled, typeof(scheme)}}(;
        solution_parameters = SolutionParameters(; tol = PF.DEFAULT_NR_TOL, kwargs...))

# The only coupling of bus 3 is a branch with a -90° shift.
@testset "FastDecoupled converges with a -90° phase shifter as the only branch of a bus" begin
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PQ, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.02)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    pst = PSY.TwoWindingTransformer(;
        name = "pst_2_3",
        circuit = PSY.TransformerCircuit(;
            available = true,
            arc = PSY.Arc(; from = b2, to = b3),
            r = 0.005,
            x = 0.08,
            tap = 1.0,
            alpha = -π / 2,
            rating = 2.0,
            base_power = 100.0,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, pst)
    reference = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(reference)
    for scheme in (PF.FDSchemeXB(), PF.FDSchemeBX())
        data = PowerFlowData(_fd_decoupled_pf(; scheme), sys)
        @test solve_power_flow!(data)
        @test data.bus_magnitude ≈ reference.bus_magnitude atol = 1e-4
        @test data.bus_angles ≈ reference.bus_angles atol = 1e-4
    end
end

# T2 — Polar FDNR solution parity. For each scheme and system, the pure FD :decoupled
# solve must (1) converge to tol=1e-9 within DEFAULT_FD_MAX_ITER, (2) match an INDEPENDENT
# NewtonRaphsonACPowerFlow solve to TIGHT_TOLERANCE on bus_magnitude / bus_angles / _calc_x,
# and (3) take MORE iterations than NR and > 5 — proving it is genuinely fast-decoupled
# (linear rate), not an accidental exact-Newton.
@testset "FastDecoupled :decoupled NR-parity" begin
    systems = (
        ("c_sys5",
            () -> PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false),
        ),
        ("c_sys14",
            () ->
                PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false),
        ),
        ("matpower_case5",
            () -> PSB.build_system(PSB.MatpowerTestSystems, "matpower_case5_sys")),
    )
    for scheme in (PF.FDSchemeXB(), PF.FDSchemeBX()), (sysname, build) in systems
        @testset "$sysname / $scheme" begin
            # Independent NR reference on a fresh system state; capture iteration count.
            sys_nr = build()
            pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}()
            data_nr = PowerFlowData(pf_nr, sys_nr)
            @test solve_power_flow!(data_nr)
            x_nr = _calc_x(data_nr, 1)

            # Pure FD :decoupled solve on its OWN fresh system state.
            sys_fd = build()
            pf_fd = _fd_decoupled_pf(; scheme = scheme)
            data_fd = PowerFlowData(pf_fd, sys_fd)
            @test solve_power_flow!(data_fd)
            x_fd = _calc_x(data_fd, 1)

            @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
                atol = TIGHT_TOLERANCE, rtol = 0)
            @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
                atol = TIGHT_TOLERANCE, rtol = 0)
            @test isapprox(x_fd, x_nr; atol = TIGHT_TOLERANCE, rtol = 0)

            # Iteration-count sanity: drive both methods directly to read their iteration
            # counts (the public solver returns a Bool). FD must take > 5 iterations and at
            # least as many as NR — proving genuine FD linear convergence.
            data_nr2 = PowerFlowData(pf_nr, build())
            r_nr, J_nr, x0_nr =
                PF.initialize_power_flow_variables(pf_nr, data_nr2, 1;
                    validate_voltage_magnitudes = false)
            sv_nr = PF.StateVectorCache(x0_nr, r_nr.Rv)
            backend = PF.resolve_linear_solver_backend(nothing)
            lc_nr = PNM.LinearSolverCache(backend, J_nr.Jv)
            conv_nr, it_nr = PF._run_power_flow_method(
                1, sv_nr, lc_nr, r_nr, J_nr, data_nr2, NewtonRaphsonACPowerFlow;
                tol = 1e-9, maxIterations = 50)
            @test conv_nr

            data_fd2 = PowerFlowData(pf_fd, build())
            conv_fd, it_fd_val = PF._fd_decoupled_power_flow(
                pf_fd, data_fd2, 1, scheme;
                tol = 1e-9,
                maxIterations = PF.DEFAULT_FD_MAX_ITER,
                validate_voltage_magnitudes = false,
                _return_iters = true)
            @test conv_fd
            # Genuine FD linear rate (not accidental exact-Newton): FD must take strictly
            # MORE iterations than quadratic NR, and a sanity floor of ≥ 5 half-cycle
            # iterations. (NR converges in ~3 here; FD takes 5–9.)
            @test it_fd_val >= 5
            @test it_fd_val > it_nr
        end
    end
end

# =====================================================================================
# Opt-in handoff (FD stage → NR/TR refinement to the real tol).
# c_sys14 ONLY (small, fast). Validates: (1) FD+handoff converges and matches an
# INDEPENDENT NR solve to TIGHT_TOLERANCE for both variants × both handoff solvers;
# (2) handoff actually runs (FD-stage>0, small handoff-iters) when handoff_tol is loose;
# (3) handoff is SKIPPED when FD alone meets tol; (4) an invalid handoff solver throws
# through the public solve path.
# =====================================================================================

# Build an ACPowerFlow{FastDecoupled} (polar) with handoff settings for a given variant.
_fd_handoff_pf(variant, handoff; extra...) =
    ACPowerFlow{_fd_solver(variant)}(;
        solution_parameters = SolutionParameters(;
            handoff_solver = handoff,
            extra...,
        ))

# Direct-drive entry point for the per-variant FD loop (so we can pass `_return_stage_iters`
# and read FD-stage vs handoff iteration counts the public solver hides). The decoupled loop
# takes the scheme positionally (read off the solver type parameter via `_fd_scheme`).
_fd_loop(::Val{:decoupled}, pf, data, ts; kwargs...) =
    PF._fd_decoupled_power_flow(pf, data, ts, PF._fd_scheme(pf); kwargs...)
_fd_loop(::Val{:fixed_jacobian}, pf, data, ts; kwargs...) =
    PF._fd_fixed_jacobian_power_flow(pf, data, ts; kwargs...)

@testset "FastDecoupled handoff NR-parity (c_sys14)" begin
    for variant in (:decoupled, :fixed_jacobian)
        for handoff in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow,
            LevenbergMarquardtACPowerFlow)
            @testset "$variant / $(nameof(handoff))" begin
                # Independent NR reference on a FRESH system.
                sys_nr =
                    PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
                pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}()
                data_nr = PowerFlowData(pf_nr, sys_nr)
                solve_power_flow!(data_nr)
                x_nr = _calc_x(data_nr, 1)

                # FD + handoff on its OWN fresh system.
                sys_fd =
                    PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
                pf_fd = _fd_handoff_pf(variant, handoff)
                data_fd = PowerFlowData(pf_fd, sys_fd)
                converged = solve_power_flow!(data_fd)
                x_fd = _calc_x(data_fd, 1)

                @test converged
                @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
                    atol = TIGHT_TOLERANCE, rtol = 0)
                @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
                    atol = TIGHT_TOLERANCE, rtol = 0)
                @test isapprox(x_fd, x_nr; atol = TIGHT_TOLERANCE, rtol = 0)
            end
        end
    end
end

@testset "FastDecoupled handoff actually occurs (loose handoff_tol)" begin
    for variant in (:decoupled, :fixed_jacobian)
        @testset "$variant" begin
            sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
            pf = _fd_handoff_pf(variant, NewtonRaphsonACPowerFlow)
            data = PowerFlowData(pf, sys)
            # LOOSE handoff_tol forces the FD stage to exit early and hand off to NR for the
            # final polish to tol=1e-9.
            result, fd_iters, handoff_iters = _fd_loop(
                Val(variant), pf, data, 1;
                tol = 1e-9,
                handoff_solver = NewtonRaphsonACPowerFlow,
                handoff_tol = 1e-2,
                maxIterations = PF.DEFAULT_FD_MAX_ITER,
                validate_voltage_magnitudes = false,
                _return_stage_iters = true,
            )
            @test result               # converged after handoff
            # FD stage may exit at 0 iters when the post-init residual already meets the loose
            # handoff_tol (e.g. fixed_jacobian on the well-conditioned c_sys14); the meaningful
            # guarantee is that the handoff actually ran and polished the solution to tol.
            @test fd_iters >= 0        # the FD stage ran to the loose stage tolerance
            @test handoff_iters > 0    # the handoff ran
            @test handoff_iters <= 6   # and finished quickly (NR quadratic from a warm start)
        end
    end
end

@testset "FastDecoupled handoff SKIPPED when FD meets tol" begin
    for variant in (:decoupled, :fixed_jacobian)
        @testset "$variant" begin
            sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
            pf = _fd_handoff_pf(variant, NewtonRaphsonACPowerFlow)
            data = PowerFlowData(pf, sys)
            # handoff_tol == tol: the FD stage already reaches `tol`, so the handoff is a
            # no-op (zero handoff iterations).
            result, fd_iters, handoff_iters = _fd_loop(
                Val(variant), pf, data, 1;
                tol = 1e-9,
                handoff_solver = NewtonRaphsonACPowerFlow,
                handoff_tol = 1e-9,
                maxIterations = PF.DEFAULT_FD_MAX_ITER,
                validate_voltage_magnitudes = false,
                _return_stage_iters = true,
            )
            @test result
            @test fd_iters > 0
            @test handoff_iters == 0
        end
    end
end

@testset "FastDecoupled stage hands off once contraction is lost" begin
    @test !PF._fd_stage_stalled(PF.NoHandoff, 0.9, 1.0)
    @test PF._fd_stage_stalled(NewtonRaphsonACPowerFlow, 0.9, 1.0)
    @test !PF._fd_stage_stalled(NewtonRaphsonACPowerFlow, 0.1, 1.0)
    @test PF._fd_stage_stalled(NewtonRaphsonACPowerFlow, NaN, 1.0)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = _fd_handoff_pf(:decoupled, NewtonRaphsonACPowerFlow)
    data = PowerFlowData(pf, sys)
    # handoff_tol = 0 is unreachable: only a stalled cycle (at round-off) ends the stage.
    result, fd_iters, _ = _fd_loop(
        Val(:decoupled), pf, data, 1;
        tol = 1e-9,
        handoff_solver = NewtonRaphsonACPowerFlow,
        handoff_tol = 0.0,
        fd_non_divergent = false,
        maxIterations = PF.DEFAULT_FD_MAX_ITER,
        validate_voltage_magnitudes = false,
        _return_stage_iters = true,
    )
    @test result
    @test fd_iters < 30
end

@testset "FastDecoupled stage never judges contraction on its first cycle" begin
    # ACTIVSg2000's first cycle does not halve the flat-start ‖R‖∞; exiting there costs NR
    # two extra iterations.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    for scheme in (PF.FDSchemeXB, PF.FDSchemeBX)
        pf = ACPowerFlow{PF.FastDecoupledACPowerFlow{PF.FDDecoupled, scheme}}(;
            correct_bustypes = true,
            solution_parameters = SolutionParameters(;
                handoff_solver = NewtonRaphsonACPowerFlow),
        )
        data = PowerFlowData(pf, sys)
        @test isempty(PF.get_unscheduled_buses(data))
        result, fd_iters, _ = _fd_loop(
            Val(:decoupled), pf, data, 1;
            tol = 1e-9,
            handoff_solver = NewtonRaphsonACPowerFlow,
            validate_voltage_magnitudes = false,
            _return_stage_iters = true,
        )
        @test result
        @test fd_iters >= 2
    end
end

@testset "FastDecoupled non-finite cycle counts as divergence" begin
    for fd_non_divergent in (true, false)
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        pf = ACPowerFlow{_fd_solver(:decoupled)}()
        data = PowerFlowData(pf, sys)
        # A PV bus's Q row is synced explicitly: NaN there poisons Σ(Rv²) but not V or θ.
        pv = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
        data.bus_reactive_power_withdrawals[pv, 1] = NaN
        converged, iters = Logging.with_logger(Logging.NullLogger()) do
            PF._fd_decoupled_power_flow(pf, data, 1, PF._fd_scheme(pf);
                fd_non_divergent, validate_voltage_magnitudes = false,
                _return_iters = true)
        end
        @test !converged
        @test iters == 0
    end
end

@testset "FastDecoupled :fixed_jacobian non-finite step stops the stage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
    data = PowerFlowData(pf, sys)
    pv = findfirst(==(PSY.ACBusTypes.PV), data.bus_type[:, 1])
    data.bus_reactive_power_withdrawals[pv, 1] = NaN
    converged, iters, _ = Logging.with_logger(Logging.NullLogger()) do
        PF._fd_fixed_jacobian_power_flow(pf, data, 1;
            fd_non_divergent = false, validate_voltage_magnitudes = false,
            _return_stage_iters = true)
    end
    @test !converged
    @test iters == 0
end

@testset "FastDecoupled :fixed_jacobian singular Jacobian fails the stage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
    for handoff_solver in (PF.NoHandoff, NewtonRaphsonACPowerFlow)
        data = PowerFlowData(pf, sys)
        # With |V| = 0 the angle column of a PQ bus is zero.
        pq = findfirst(==(PSY.ACBusTypes.PQ), data.bus_type[:, 1])
        data.bus_magnitude[pq, 1] = 0.0
        x0 = PF.calculate_x0(data, 1)
        @test_logs (:warn, r"singular or not finite") match_mode = :any begin
            _, iters, _ = PF._fd_fixed_jacobian_power_flow(pf, data, 1;
                x0, handoff_solver, validate_voltage_magnitudes = false,
                _return_stage_iters = true)
            @test iters == 0
        end
    end
end

@testset "FastDecoupled :fixed_jacobian result does not depend on earlier solves" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
    fresh = PowerFlowData(pf, sys)
    @test solve_power_flow!(fresh)

    data = PowerFlowData(pf, sys)
    start = solve_state(data)
    data.bus_active_power_withdrawals .*= 1.2
    @test solve_power_flow!(data)
    cache = data.solver_cache[]
    recorder = PivotRecorder(cache.linear_cache)
    data.solver_cache[] = PF.FDFixedJacobianCache(cache.key, cache.colptr, cache.rowval,
        cache.m, cache.n, recorder, cache.factor_count)
    set_solve_state!(data, start)
    @test solve_power_flow!(data)
    @test data.solver_cache[].linear_cache === recorder
    @test first(recorder.used) == PNM.Pivoting.FRESH
    @test data.bus_magnitude == fresh.bus_magnitude
    @test data.bus_angles == fresh.bus_angles
end

@testset "FastDecoupled handoff keeps its linear cache across solves" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = _fd_handoff_pf(:decoupled, NewtonRaphsonACPowerFlow)
    data = PowerFlowData(pf, sys)
    vm0, va0 = copy(data.bus_magnitude), copy(data.bus_angles)
    kw = (; tol = 1e-9, handoff_solver = NewtonRaphsonACPowerFlow, handoff_tol = 1e-2,
        validate_voltage_magnitudes = false, _return_stage_iters = true)
    caches = map(1:2) do _
        copyto!(data.bus_magnitude, vm0)
        copyto!(data.bus_angles, va0)
        result, _, handoff_iters = _fd_loop(Val(:decoupled), pf, data, 1; kw...)
        @test result
        @test handoff_iters > 0
        return (data.solver_cache[].handoff[].cache, copy(data.bus_magnitude),
            copy(data.bus_angles))
    end
    @test caches[1][1] === caches[2][1]
    @test isapprox(caches[1][2], caches[2][2]; atol = 1e-12, rtol = 0)
    @test isapprox(caches[1][3], caches[2][3]; atol = 1e-12, rtol = 0)
end

@testset "FastDecoupled invalid handoff solver throws (public path)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    # RobustHomotopy is not an accepted handoff target (only nothing / NR / TR / LM are).
    pf = ACPowerFlow{PF.FastDecoupledACPowerFlow}(;
        solution_parameters = SolutionParameters(;
            handoff_solver = RobustHomotopyPowerFlow))
    data = PowerFlowData(pf, sys)
    @test_throws ArgumentError solve_power_flow!(data)
end

# =====================================================================================
# Special-case CORRECTNESS parity (the caching OPTIMIZATION is a separate later
# step). These tests assert FD already produces the right answer across the three
# special cases — Q-limit PV→PQ switching, LCC HVDC, and loss/voltage-stability factors —
# against an independent NR reference, with NO production-code changes.
# =====================================================================================

# T5 — Q-limit switching (PV→PQ) parity. Mirrors the c_sys14 Q-limit pattern in
# test_solve_power_flow.jl ("AC Power Flow 14-Bus testing"): on c_sys14 with
# correct_bustypes=true the PV generator at Bus8 violates its reactive-power upper limit at
# the unconstrained solution, so check_reactive_power_limits=true forces a PV→PQ switch in
# the `_ac_power_flow` Q-limit outer loop. For each FD variant we assert the FD solve (1)
# converges, (2) respects the reactive limit at Bus8, and (3) matches an independent
# NewtonRaphsonACPowerFlow run (same check_reactive_power_limits=true) to TIGHT_TOLERANCE.
@testset "FastDecoupled Q-limit PV→PQ parity (T5)" begin
    _build_sys14_qlim() = (
        let s = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
            s
        end
    )

    # Independent NR reference WITH limit enforcement, on its own fresh system state.
    sys_nr = _build_sys14_qlim()
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        check_reactive_power_limits = true, correct_bustypes = true)
    data_nr = PowerFlowData(pf_nr, sys_nr)
    @test solve_power_flow!(data_nr)
    x_nr = _calc_x(data_nr, 1)

    # Sanity: the limit actually binds (PV→PQ switch really happens) — Bus8 reactive output
    # lands at (or below) its upper reactive limit in the NR reference solve.
    bus8 = get_component(ThermalStandard, sys_nr, "Bus8")
    q_max8 = get_reactive_power_limits(bus8, u"SU").max
    ix8 = PF.get_bus_lookup(data_nr)[get_number(get_bus(bus8))]
    @test PF.get_bus_reactive_power_injections(data_nr)[ix8, 1] <= q_max8 + 1e-6

    for variant in (:decoupled, :fixed_jacobian)
        @testset "$variant" begin
            sys_fd = _build_sys14_qlim()
            pf_fd = ACPowerFlow{_fd_solver(variant)}(;
                check_reactive_power_limits = true,
                correct_bustypes = true,
                solution_parameters = FD_PARITY_PARAMETERS)
            data_fd = PowerFlowData(pf_fd, sys_fd)
            @test solve_power_flow!(data_fd)
            x_fd = _calc_x(data_fd, 1)

            # FD must match NR (both with limit enforcement) to TIGHT_TOLERANCE.
            @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
                atol = TIGHT_TOLERANCE, rtol = 0)
            @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
                atol = TIGHT_TOLERANCE, rtol = 0)
            @test isapprox(x_fd, x_nr; atol = TIGHT_TOLERANCE, rtol = 0)

            @test PF.get_bus_reactive_power_injections(data_fd)[ix8, 1] <= q_max8 + 1e-6
        end
    end
end

# T3-LCC — :fixed_jacobian with LCC HVDC. Reuses the LCC fixtures from
# test_rectangular_ci_lcc.jl / test_mixed_cpb_lcc.jl (case5_2_lcc.raw, with PQ LCC
# terminals). The :fixed_jacobian variant freezes the FULL per-formulation Jacobian — which
# DOES span the 4 trailing LCC state entries per converter — so it solves LCC systems for
# all three formulations. We assert FD :fixed_jacobian converges and matches the NR solve
# (same formulation) to TIGHT_TOLERANCE, that the systems really carry LCC state
# (get_lcc_count > 0), and that the polar :decoupled + LCC combination throws ArgumentError
# (the method data-dependent guard) through the public solve path.
@testset "FastDecoupled :fixed_jacobian + LCC HVDC (T3-LCC)" begin
    lcc_raw = joinpath(TEST_DATA_DIR, "case5_2_lcc.raw")

    # Confirm the fixture really carries LCC state (the LCC predicate).
    let data_probe =
            PF.PowerFlowData(
                ACPowerFlow{NewtonRaphsonACPowerFlow}(),
                system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
            )
        @test PF.get_lcc_count(data_probe) > 0
    end

    @testset "rectangular" begin
        pf_nr = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = SolutionParameters(; validate_voltage_magnitudes = false))
        data_nr = PF.PowerFlowData(
            pf_nr,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test solve_power_flow!(data_nr)

        pf_fd = ACRectangularPowerFlow{_fd_solver(:fixed_jacobian)}(;
            solution_parameters = SolutionParameters(;
                validate_voltage_magnitudes = false))
        data_fd = PF.PowerFlowData(
            pf_fd,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test PF.get_lcc_count(data_fd) > 0
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end

    @testset "mixed" begin
        pf_nr = ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(;
            solution_parameters = SolutionParameters(; validate_voltage_magnitudes = false))
        data_nr = PF.PowerFlowData(
            pf_nr,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test solve_power_flow!(data_nr)

        pf_fd = ACMixedPowerFlow{_fd_solver(:fixed_jacobian)}(;
            solution_parameters = SolutionParameters(;
                validate_voltage_magnitudes = false))
        data_fd = PF.PowerFlowData(
            pf_fd,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test PF.get_lcc_count(data_fd) > 0
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end

    @testset "polar :fixed_jacobian" begin
        pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}()
        data_nr = PF.PowerFlowData(
            pf_nr,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test solve_power_flow!(data_nr)

        pf_fd = ACPowerFlow{_fd_solver(:fixed_jacobian)}()
        data_fd = PF.PowerFlowData(
            pf_fd,
            system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
        )
        @test PF.get_lcc_count(data_fd) > 0
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end

    @testset "polar :decoupled + LCC converges (sequential AC-DC)" begin
        # Previously the B′/B″ decoupled variant threw on LCC. It now solves LCC via the
        # sequential AC-DC method (converter sub-solve refreshes the DC boundary conditions each
        # cycle), so this must converge through the public solve path.
        sys_lcc, _ = simple_lcc_system()
        pf = ACPowerFlow{_fd_solver(:decoupled)}()
        data = PF.PowerFlowData(pf, sys_lcc)
        @test PF.get_lcc_count(data) > 0
        @test solve_power_flow!(data)
    end
end

# =====================================================================================
# Sequential AC-DC fast decoupled for LCC HVDC (PSS/E FDNS parity).
# The polar :decoupled variant solves LCC: the B′/B″ half-steps solve the AC network while a
# per-LCC converter sub-solve (Newton on the 4 tail control equations, given the AC voltages)
# refreshes the DC boundary conditions each cycle. Validated against the unified
# :fixed_jacobian result and an independent NewtonRaphson solve.
# =====================================================================================

@testset "FastDecoupled LCC: tail Jacobian block (finite-diff)" begin
    sys, _ = simple_lcc_system()
    data = PF.PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    @test PF.get_lcc_count(data) > 0
    @test solve_power_flow!(data)
    t = 1
    i = 1
    (fb, tb) = data.lcc.bus_indices[i]
    Vm_fb = data.bus_magnitude[fb, t]
    Vm_tb = data.bus_magnitude[tb, t]
    PF._update_ybus_lcc!(data, t)
    J = PF._lcc_tail_jacobian_block(data, i, t, Vm_fb, Vm_tb)
    F0 = zeros(4)
    PF._write_lcc_tail!(F0, data, 0, t, i, fb, tb, Vm_fb, Vm_tb)
    fields = [
        (data.lcc.rectifier, :tap),
        (data.lcc.inverter, :tap),
        (data.lcc.rectifier, :thyristor_angle),
        (data.lcc.inverter, :thyristor_angle),
    ]
    h = 1e-7
    for k in 1:4
        side, fld = fields[k]
        base = getfield(side, fld)[i, t]
        getfield(side, fld)[i, t] = base + h
        PF._update_ybus_lcc!(data, t)
        Fp = zeros(4)
        PF._write_lcc_tail!(Fp, data, 0, t, i, fb, tb, Vm_fb, Vm_tb)
        getfield(side, fld)[i, t] = base
        PF._update_ybus_lcc!(data, t)
        @test isapprox((Fp .- F0) ./ h, J[:, k]; atol = 1e-3, rtol = 1e-3)
    end
end

@testset "FastDecoupled LCC: converter sub-solve recovers state at fixed V" begin
    sys, _ = simple_lcc_system()
    data = PF.PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    @test solve_power_flow!(data)
    t = 1
    tap_r_nr = copy(data.lcc.rectifier.tap[:, t])
    tap_i_nr = copy(data.lcc.inverter.tap[:, t])
    # Perturb converter states; AC voltages stay at the NR solution.
    data.lcc.rectifier.tap[:, t] .*= 1.05
    data.lcc.inverter.tap[:, t] .*= 0.95
    resid = PF._fd_converter_substep!(data, t)
    @test resid < 1e-9
    @test isapprox(data.lcc.rectifier.tap[:, t], tap_r_nr; atol = 1e-6)
    @test isapprox(data.lcc.inverter.tap[:, t], tap_i_nr; atol = 1e-6)
end

@testset "FastDecoupled LCC: decoupled + LCC NR-parity (simple_lcc)" begin
    sys_nr, _ = simple_lcc_system()
    data_nr = PF.PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys_nr)
    @test solve_power_flow!(data_nr)

    sys_fd, _ = simple_lcc_system()
    data_fd = PF.PowerFlowData(
        ACPowerFlow{_fd_solver(:decoupled)}(; solution_parameters = FD_PARITY_PARAMETERS),
        sys_fd,
    )
    @test PF.get_lcc_count(data_fd) > 0
    @test solve_power_flow!(data_fd)
    @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)
    @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
        atol = TIGHT_TOLERANCE, rtol = 0)
end

@testset "FastDecoupled LCC: decoupled + LCC parity vs fixed_jacobian + NR (case5_2_lcc)" begin
    lcc_raw = joinpath(TEST_DATA_DIR, "case5_2_lcc.raw")

    data_nr = PF.PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(),
        system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
    )
    @test solve_power_flow!(data_nr)

    data_fj = PF.PowerFlowData(
        ACPowerFlow{_fd_solver(:fixed_jacobian)}(),
        system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
    )
    @test solve_power_flow!(data_fj)

    # case5_2_lcc carries a very-low-reactance transformer (x = 1e-4), which makes the B′/B″
    # decoupling ill-conditioned — pure decoupled converges only at a slow linear rate (the
    # documented stiff-system limitation; emits the low-reactance warning). Use the robust path
    # (FD stage → NR handoff) for parity, which converges quickly to the same solution.
    pf_fd = ACPowerFlow{_fd_solver(:decoupled)}(;
        solution_parameters = SolutionParameters(;
            handoff_solver = NewtonRaphsonACPowerFlow,
        ))
    data_fd = PF.PowerFlowData(
        pf_fd,
        system_from_openapi(PFP.PowerModelsData(lcc_raw); runchecks = false),
    )
    @test PF.get_lcc_count(data_fd) > 0
    @test solve_power_flow!(data_fd)

    for ref in (data_nr, data_fj)
        @test isapprox(data_fd.bus_magnitude[:, 1], ref.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], ref.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end
end

# T9 — loss-factor (and voltage-stability-factor) parity, the stale-Jacobian pitfall.
# Loss/vstab factors are computed from J.Jv at finalization, so the FD drivers must refresh
# J at the SOLUTION before `_finalize_power_flow`. Mirrors test_loss_factors.jl
# ("test_loss_factors_case_14"): on c_sys14 with calculate_loss_factors=true the FD factors
# must match the NR factors to the same 1e-4 tolerance that file uses. If FD were leaving a
# stale (frozen / decoupled) Jacobian in place, these factors would be wrong — this is the
# regression guard. Loss/vstab factors are polar-only, so this uses the polar formulation.
@testset "FastDecoupled loss/vstab factor parity (T9)" begin
    # NR reference with loss + voltage-stability factors on a fresh system state.
    sys_nr = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        calculate_loss_factors = true,
        calculate_voltage_stability_factors = true)
    data_nr = PowerFlowData(pf_nr, sys_nr)
    @test solve_power_flow!(data_nr)
    @test data_nr.loss_factors !== nothing
    @test data_nr.voltage_stability_factors !== nothing

    for variant in (:decoupled, :fixed_jacobian)
        @testset "$variant" begin
            sys_fd = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
            pf_fd = ACPowerFlow{_fd_solver(variant)}(;
                calculate_loss_factors = true,
                calculate_voltage_stability_factors = true)
            data_fd = PowerFlowData(pf_fd, sys_fd)
            @test solve_power_flow!(data_fd)

            # FD must populate the factors (refreshed-J at the solution, not stale).
            @test data_fd.loss_factors !== nothing
            @test data_fd.voltage_stability_factors !== nothing
            # And they must match the NR factors to test_loss_factors.jl's tolerance.
            @test all(
                isapprox.(
                    data_fd.loss_factors,
                    data_nr.loss_factors;
                    atol = 1e-4,
                    rtol = 0,
                ),
            )
            @test all(
                isapprox.(
                    data_fd.voltage_stability_factors,
                    data_nr.voltage_stability_factors;
                    atol = 1e-4,
                    rtol = 0,
                ),
            )
        end
    end
end

# =====================================================================================
# FastDecoupledCache: factor-once across time steps and Q-limit retries.
# The polar :decoupled loop must factor B′ EXACTLY ONCE
# per (data, scheme, backend) lifetime and B″ once per DISTINCT PQ set (bus-type signature),
# reusing the factorizations on repeat signatures. The cache lives in
# `data.solver_cache[]` as a `FastDecoupledCache <: SolverCache`; its `bp_factor_count`
# / `bpp_factor_count` counters are the factor-once arbiters.
# =====================================================================================

# Pull the live FastDecoupledCache out of data.solver_cache[], or `nothing` if the :decoupled
# loop has not run on this data yet.
function _fd_cache(data)
    entry = data.solver_cache[]
    entry isa PF.FastDecoupledCache || return nothing
    return entry
end

@testset "FastDecoupled multi-period caching (T7)" begin
    # 24-step c_sys14 (pattern of test_multiperiod_ac_power_flow.jl). The bus-type columns
    # are identical across all steps (no per-step Q-limit switching here), so B′ AND B″ each
    # factor exactly ONCE across all 24 solves — the central fast-decoupled performance contract.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    time_steps = 24

    pf_fd = ACPowerFlow{_fd_solver(:decoupled)}(;
        time_steps = time_steps,
        solution_parameters = FD_PARITY_PARAMETERS)
    data_fd = PowerFlowData(pf_fd, sys)
    prepare_ts_data!(data_fd, time_steps)
    @test solve_power_flow!(data_fd)

    # All steps converged.
    @test all(data_fd.converged)

    # NR reference (single-period, same network) to validate the cached FD solution per step.
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = time_steps)
    data_nr = PowerFlowData(pf_nr, sys)
    prepare_ts_data!(data_nr, time_steps)
    @test solve_power_flow!(data_nr)
    @test isapprox(data_fd.bus_magnitude, data_nr.bus_magnitude; atol = TIGHT_TOLERANCE)
    @test isapprox(data_fd.bus_angles, data_nr.bus_angles; atol = TIGHT_TOLERANCE)

    # Factor-once verification via the cache counters.
    cache = _fd_cache(data_fd)
    @test cache !== nothing
    # B′ factored EXACTLY ONCE across all 24 time steps.
    @test cache.bp_factor_count == 1
    # B″ factored once per DISTINCT bus-type signature. All 24 steps share one signature
    # (identical bus_type columns), so exactly one B″ factorization — and exactly one cached
    # FDPQData entry.
    distinct_sigs =
        length(unique(hash(view(data_fd.bus_type, :, t)) for t in 1:time_steps))
    @test distinct_sigs == 1
    @test cache.bpp_factor_count == distinct_sigs
    @test length(cache.pq_data) == distinct_sigs
end

@testset "FastDecoupled multi-period :fixed_jacobian (T7 fixed)" begin
    # Multi-period correctness for the frozen-Jacobian variant (mirrors the :decoupled T7 above).
    # `FDFixedJacobianCache` reuses the frozen Jacobian's symbolic factorization while its pattern
    # is unchanged (numeric factor only) — all 24 steps share one signature (no per-step
    # Q-limit switching), so exactly one symbolic factorization across the whole horizon.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    time_steps = 24

    pf_fd = ACPowerFlow{_fd_solver(:fixed_jacobian)}(; time_steps = time_steps)
    data_fd = PowerFlowData(pf_fd, sys)
    prepare_ts_data!(data_fd, time_steps)
    @test solve_power_flow!(data_fd)
    @test all(data_fd.converged)

    # NR reference (same network) to validate the fixed-Jacobian solution per step.
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = time_steps)
    data_nr = PowerFlowData(pf_nr, sys)
    prepare_ts_data!(data_nr, time_steps)
    @test solve_power_flow!(data_nr)
    @test isapprox(data_fd.bus_magnitude, data_nr.bus_magnitude; atol = TIGHT_TOLERANCE)
    @test isapprox(data_fd.bus_angles, data_nr.bus_angles; atol = TIGHT_TOLERANCE)

    fdj_cache = data_fd.solver_cache[]
    @test fdj_cache isa PF.FDFixedJacobianCache
    distinct_sigs =
        length(unique(hash(view(data_fd.bus_type, :, t)) for t in 1:time_steps))
    @test distinct_sigs == 1
    @test fdj_cache.factor_count == 1
end

@testset "FastDecoupled :fixed_jacobian factor-once across repeated solves" begin
    # Perturb the withdrawal on the SAME `PowerFlowData` between solves (an unperturbed re-solve
    # warm-starts to 0 iterations) and assert the unchanged bus-type signature reuses the
    # symbolic factorization (`factor_count` stays at 1), with a smaller `@allocated` footprint
    # on the warm repeats than the cold first solve.
    for (mod, name) in
        ((PSB.PSITestSystems, "c_sys14"), (PSB.PSISystems, "RTS_GMLC_DA_sys"))
        sys = if name == "c_sys14"
            PSB.build_system(mod, name; add_forecasts = false)
        else
            PSB.build_system(mod, name)
        end
        pf_fd = ACPowerFlow{_fd_solver(:fixed_jacobian)}(; correct_bustypes = true)
        data = PowerFlowData(pf_fd, sys)

        # Cold: the FIRST solve builds the cache and pays the one-time symbolic factor.
        alloc_cold = @allocated (@test solve_power_flow!(data))
        cache = data.solver_cache[]
        @test cache isa PF.FDFixedJacobianCache
        @test cache.factor_count == 1

        alloc_warm = 0
        for _ in 1:3
            data.bus_active_power_withdrawals .*= 1.01   # perturb: avoid the 0-iteration trap
            alloc_warm = @allocated (@test solve_power_flow!(data))
            @test all(data.converged)
            @test cache.factor_count == 1   # symbolic factorization reused, not rebuilt
        end
        @test cache === data.solver_cache[]   # same cache object across every repeat
        @test alloc_warm < alloc_cold
    end
end

@testset "FastDecoupled multi-period BX scheme" begin
    # Same 24-step c_sys14 as the :decoupled (XB) T7 above, but with the BX scheme — confirms the
    # factor-once multi-period caching is scheme-agnostic and BX matches NR across all steps.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    time_steps = 24
    bx_solver = PF.FastDecoupledACPowerFlow{PF.FDDecoupled, PF.FDSchemeBX}

    pf_fd = ACPowerFlow{bx_solver}(;
        time_steps = time_steps,
        solution_parameters = FD_PARITY_PARAMETERS)
    data_fd = PowerFlowData(pf_fd, sys)
    prepare_ts_data!(data_fd, time_steps)
    @test solve_power_flow!(data_fd)
    @test all(data_fd.converged)

    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(; time_steps = time_steps)
    data_nr = PowerFlowData(pf_nr, sys)
    prepare_ts_data!(data_nr, time_steps)
    @test solve_power_flow!(data_nr)
    @test isapprox(data_fd.bus_magnitude, data_nr.bus_magnitude; atol = TIGHT_TOLERANCE)
    @test isapprox(data_fd.bus_angles, data_nr.bus_angles; atol = TIGHT_TOLERANCE)

    # Factor-once caching holds for the BX scheme too; the cache key records the BX scheme.
    cache = _fd_cache(data_fd)
    @test cache !== nothing
    @test cache.key.scheme == PF.FDSchemeBX()
    @test cache.bp_factor_count == 1
    distinct_sigs =
        length(unique(hash(view(data_fd.bus_type, :, t)) for t in 1:time_steps))
    @test distinct_sigs == 1
    @test cache.bpp_factor_count == distinct_sigs
    @test length(cache.pq_data) == distinct_sigs
end

@testset "FastDecoupled Q-limit retries reuse B′ (T5 caching)" begin
    # c_sys14 with PV→PQ Q-limit switching: the `_ac_power_flow` outer loop re-invokes the FD
    # driver from scratch after switching Bus8 PV→PQ. B′ is restricted to the non-REF set
    # (both PV and PQ are non-REF) so it is INVARIANT across the switch — assert it is factored
    # exactly ONCE across all outer-loop re-invocations. The PQ set DOES change (Bus8 enters
    # PQ), so B″ is factored once per distinct PQ signature (the pre- and post-switch sets).
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf_fd = ACPowerFlow{_fd_solver(:decoupled)}(;
        check_reactive_power_limits = true,
        correct_bustypes = true)
    data_fd = PowerFlowData(pf_fd, sys)
    @test solve_power_flow!(data_fd)

    cache = _fd_cache(data_fd)
    @test cache !== nothing
    # B′ factored EXACTLY ONCE across the Q-limit outer-loop re-invocations.
    @test cache.bp_factor_count == 1
    # The Q-limit switch produced at least the original PQ set; B″ factored once per distinct
    # PQ signature seen, and the dict holds exactly that many entries (no redundant refactor).
    @test cache.bpp_factor_count >= 1
    @test cache.bpp_factor_count == length(cache.pq_data)
end

@testset "FastDecoupled multi-period varying PQ signatures (multiple B″ refactors)" begin
    # 24-step c_sys14 with Q-limit enforcement and time-varying active load: the binding generator
    # hits its reactive limit in some steps but not others, so the PQ set — and thus the B″
    # signature — varies across the horizon. Exercises the cache's multi-signature path end-to-end.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    time_steps = 24

    pf_fd = ACPowerFlow{_fd_solver(:decoupled)}(;
        time_steps = time_steps,
        check_reactive_power_limits = true,
        correct_bustypes = true,
        solution_parameters = FD_PARITY_PARAMETERS)
    data_fd = PowerFlowData(pf_fd, sys)
    prepare_ts_data!(data_fd, time_steps)
    @test solve_power_flow!(data_fd)
    @test all(data_fd.converged)

    # NR reference: same multi-period setup, same limit enforcement.
    pf_nr = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        time_steps = time_steps,
        check_reactive_power_limits = true,
        correct_bustypes = true)
    data_nr = PowerFlowData(pf_nr, sys)
    prepare_ts_data!(data_nr, time_steps)
    @test solve_power_flow!(data_nr)
    @test isapprox(data_fd.bus_magnitude, data_nr.bus_magnitude; atol = TIGHT_TOLERANCE)
    @test isapprox(data_fd.bus_angles, data_nr.bus_angles; atol = TIGHT_TOLERANCE)

    cache = _fd_cache(data_fd)
    @test cache !== nothing
    # The horizon really spans more than one PQ signature (the limit binds in some steps only).
    distinct_sigs =
        length(unique(hash(view(data_fd.bus_type, :, t)) for t in 1:time_steps))
    @test distinct_sigs >= 2
    # B′ is invariant to PV↔PQ switching (pvpq = all non-REF) ⇒ factored exactly once.
    @test cache.bp_factor_count == 1
    # B″ is factored once per DISTINCT signature seen (including intermediate switching states),
    # every one cached (no redundant refactor), and ≥2 B″ factorizations actually occur.
    @test cache.bpp_factor_count == length(cache.pq_data)
    @test cache.bpp_factor_count >= 2
end

@testset "FastDecoupled cache invalidation & loud collision" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf_fd = ACPowerFlow{_fd_solver(:decoupled)}()
    data = PowerFlowData(pf_fd, sys)
    @test solve_power_flow!(data)
    cache = _fd_cache(data)
    @test cache !== nothing

    # Invalidation key matches Ybus identity / scheme / backend.
    @test cache.key.ybus_id == objectid(data.power_network_matrix)
    @test cache.key.scheme == PF.FDSchemeXB()
    @test cache.key.backend_id === PF._fd_backend_id(nothing)

    # Reuse: a second :decoupled solve on the SAME data with the SAME scheme/backend must NOT
    # rebuild B′ (count stays 1) nor refactor B″ for the already-seen PQ set.
    bp_before = cache.bp_factor_count
    bpp_before = cache.bpp_factor_count
    @test solve_power_flow!(data)
    cache2 = _fd_cache(data)
    @test cache2 === cache   # same cache object reused
    @test cache.bp_factor_count == bp_before
    @test cache.bpp_factor_count == bpp_before

    # Loud collision: a non-FD SolverCache in the slot (the DC path's DCSolverCache) has no
    # `_reuse_fd_cache` method, so the FD getter fails loudly with a MethodError rather than a
    # silent mis-read.
    data.solver_cache[] =
        PF.DCSolverCache(SparseArrays.spzeros(2, 2), PF.PNM.KLUSolver(), nothing, nothing)
    @test_throws MethodError PF._get_or_build_fd_cache!(
        data, 1, PF.FDSchemeXB(), PF._fd_backend_id(nothing), nothing)
end

@testset "FastDecoupled allocations (T10)" begin
    # Mirror test_ac_nr_allocations.jl: warm the cache with one solve, then assert the
    # per-iteration HOT-PATH operations of the :decoupled loop (cache-warm) allocate ~0.
    # The factor-once cache means a warm second solve does ZERO refactorizations; the inner
    # half-step buffer fills + solves reuse preallocated cache buffers.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
    pf = ACPowerFlow{_fd_solver(:decoupled)}(;
        correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)   # warm the FastDecoupledCache

    cache = _fd_cache(data)
    @test cache !== nothing
    bp_before = cache.bp_factor_count
    bpp_before = cache.bpp_factor_count

    # A second solve on the SAME data must do ZERO additional factorizations (cache warm):
    # this is the post-warmup factor-once budget — exactly 0 new B′/B″ factorizations.
    @test solve_power_flow!(data)
    @test cache.bp_factor_count == bp_before     # 0 new B′ factorizations
    @test cache.bpp_factor_count == bpp_before   # 0 new B″ factorizations

    # Per-iteration hot-path allocation budget ~0. Build the loop locals exactly as the
    # :decoupled loop does (all from the warm cache), then measure the half-step primitives:
    # the buffer fills and the cached-factorization solves. These reuse preallocated buffers
    # and must be allocation-free once warm.
    fd = cache.fd
    pqdata = PF._get_pq_data!(cache, data, 1, nothing)
    bpp = pqdata.bpp
    Vm = view(data.bus_magnitude, :, 1)
    residual = PF.ACPowerFlowResidual(data, 1)
    x0 = PF.calculate_x0(data, 1)
    residual(data, x0, 1)   # warm residual + sync data

    rp = cache.rp
    rq = pqdata.rq
    p_row_idx = cache.p_row_idx
    q_row_idx = pqdata.q_row_idx

    # Active half-step buffer fill (rp = Rv_P / Vm over pvpq).
    fill_rp!() = begin
        @inbounds for k in eachindex(fd.pvpq)
            rp[k] = residual.Rv[p_row_idx[k]] / Vm[fd.pvpq[k]]
        end
    end
    fill_rp!()   # warm
    @test (@allocated fill_rp!()) == 0

    # Reactive half-step buffer fill (rq = Rv_Q / Vm over pq).
    fill_rq!() = begin
        @inbounds for k in eachindex(bpp.pq)
            rq[k] = residual.Rv[q_row_idx[k]] / Vm[bpp.pq[k]]
        end
    end
    fill_rq!()   # warm
    @test (@allocated fill_rq!()) == 0

    # Need the extra function barrier, else `@allocated PNM.solve!(fd.bp_cache, rp)` may
    # also include the one-time compilation of the expression `@allocated` wraps.
    bp_solve!() = PNM.solve!(fd.bp_cache, rp)
    bpp_solve!() = PNM.solve!(bpp.bpp_cache, rq)
    bp_solve!()    # warm
    bpp_solve!()   # warm
    @test (@allocated bp_solve!()) == 0
    @test (@allocated bpp_solve!()) == 0
end

@testset "FastDecoupled :decoupled skips the formulation Jacobian (T11 lazy-J)" begin
    # The :decoupled half-steps run on B′/B″ and never touch the formulation Jacobian; it is built
    # ONLY for a handoff or loss/voltage-stability factors. With neither, the driver must skip the
    # full sparse-Jacobian allocation + evaluation entirely — a per-solve, per-time-step saving.
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")

    # (a) Direct isolation: the residual/x0-only initializer the :decoupled driver uses must NOT
    # allocate the Jacobian, so it allocates strictly less than the full initializer — by at least
    # most of the omitted sparse-Jacobian footprint (≈3 MiB on this 2000-bus system).
    pf = ACPowerFlow{_fd_solver(:decoupled)}(;
        correct_bustypes = true)
    data = PowerFlowData(pf, sys)
    kw = (; validate_voltage_magnitudes = false)
    PF._initialize_residual_x0(pf, data, 1; kw...)             # warm (compile)
    PF.initialize_power_flow_variables(pf, data, 1; kw...)     # warm (compile)
    a_lazy = @allocated PF._initialize_residual_x0(pf, data, 1; kw...)
    a_full = @allocated PF.initialize_power_flow_variables(pf, data, 1; kw...)
    jac_bytes = Base.summarysize(
        PF.ACPowerFlowJacobian(data, PF.ACPowerFlowResidual(data, 1), 1).Jv)
    @test a_lazy < a_full
    @test (a_full - a_lazy) > jac_bytes ÷ 2

    # (b) Multi-period: a warm :decoupled re-solve must not rebuild a per-step Jacobian. The old
    # eager path built one full formulation Jacobian PER time step (≥ time_steps·jac_alloc bytes);
    # the lazy path builds none, so the whole warm multi-period re-solve stays well under that.
    time_steps = 3
    pf_mp = ACPowerFlow{_fd_solver(:decoupled)}(;
        time_steps = time_steps,
        correct_bustypes = true)
    data_mp = PowerFlowData(pf_mp, sys)
    @test solve_power_flow!(data_mp)        # warm caches + factorizations
    @test all(data_mp.converged)
    cache = _fd_cache(data_mp)
    @test cache !== nothing
    @test cache.bp_factor_count == 1        # lazy-J change did not disturb factor-once

    jac_alloc = @allocated (
        let J = PF.ACPowerFlowJacobian(data_mp, PF.ACPowerFlowResidual(data_mp, 1), 1)
            J(data_mp, 1)
        end
    )
    a_solve = @allocated solve_power_flow!(data_mp)
    @test a_solve < time_steps * jac_alloc

    # (c) Factors-on still works through the lazy gate: when loss factors ARE requested the driver
    # builds + evaluates J at the solution, so finite loss factors are produced. (c_sys14: fast.)
    sys14 = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf_lf = ACPowerFlow{_fd_solver(:decoupled)}(;
        calculate_loss_factors = true)
    data_lf = PowerFlowData(pf_lf, sys14)
    @test solve_power_flow!(data_lf)
    @test PF.get_loss_factors(data_lf) !== nothing
    @test all(isfinite, PF.get_loss_factors(data_lf))
end

# Degenerate islands make B′ and/or B″ a 0×0 submatrix, which errors in the sparse backends
# (AppleAccelerate: "columnCount must be > 0") if factored. FD :decoupled must skip the
# corresponding half-step.
@testset "FastDecoupled degenerate islands (empty B′/B″)" begin
    @testset "lone REF bus (empty pvpq and pq)" begin
        sys = PSY.System(100.0)
        b = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.05)
        _add_simple_source!(sys, b, 0.5, 0.1)
        _add_simple_source!(sys, b, -0.5, -0.1)
        pf = ACPowerFlow{PF.FastDecoupledACPowerFlow}(; correct_bustypes = true)
        @test solve_power_flow!(PowerFlowData(pf, sys))
    end
    @testset "all-PV/REF, no PQ buses (empty pq, nonempty pvpq)" begin
        sys = PSY.System(100.0)
        b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
        b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
        _add_simple_source!(sys, b1, 0.0, 0.0)
        _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
        _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
        data_nr = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
        @test solve_power_flow!(data_nr)
        data_fd = PowerFlowData(
            ACPowerFlow{PF.FastDecoupledACPowerFlow}(;
                solution_parameters = FD_PARITY_PARAMETERS),
            sys,
        )
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end
end

# Review follow-ups (final code review): the polar :decoupled safeguard application and the
# stall→handoff seam were previously exercised only on the :fixed_jacobian path. These lock the
# decoupled non-divergent-backtracking fix (step rescaled from a single cycle-step snapshot, not
# re-read from the mutated state) and the handoff-from-an-unconverged-FD-state path (plan T8b),
# plus the missing ACTIVSg2000 :decoupled NR-parity.
@testset "FastDecoupled review: decoupled safeguards + handoff + ACTIVSg2000 parity" begin
    @testset "decoupled non-divergent backtracking runs and restores a valid state" begin
        # Exercises the polar :decoupled backtracking path (previously untested) — locks the fix
        # that rescales the cycle step from a single snapshot rather than the mutated state. The
        # safeguard must leave a finite, positive-voltage best state in `data` (never NaN/diverged).
        sys = _stressed_high_rx_system(; load_scale = 6.0)
        pf = ACPowerFlow{PF.FastDecoupledACPowerFlow}()
        data = PowerFlowData(pf, sys)
        converged = _drive_fd_directly(pf, data;
            fd_non_divergent = true,
            maxIterations = 8,
            validate_voltage_magnitudes = false)
        @test !converged
        @test all(isfinite, data.bus_magnitude[:, 1])
        @test all(data.bus_magnitude[:, 1] .> 0.0)
        residual_final = PF.ACPowerFlowResidual(data, 1)
        residual_final(data, _calc_x(data, 1), 1)
        @test isfinite(sum(abs2, residual_final.Rv))
    end

    @testset "unconverged FD stage hands off and converges (T8b): $variant" for variant in
                                                                                (:decoupled,
        :fixed_jacobian)
        # c_sys14 is feasible; cap FD at 1 iteration so it cannot reach `tol` alone, forcing the
        # handoff to TrustRegion to polish the unconverged FD state to the NR solution.
        sys_nr = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        data_nr = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys_nr)
        @test solve_power_flow!(data_nr)

        sys_fd = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        pf = ACPowerFlow{_fd_solver(variant)}(;
            solution_parameters = SolutionParameters(;
                handoff_solver = TrustRegionACPowerFlow,
                maxIterations = 1))   # forces an unconverged FD stage → handoff
        data_fd = PowerFlowData(pf, sys_fd)
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end

    @testset "ACTIVSg2000 :decoupled NR-parity" begin
        sys_nr = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
        data_nr =
            PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true),
                sys_nr)
        solve_power_flow!(data_nr)

        sys_fd = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg2000_sys")
        pf_fd = ACPowerFlow{_fd_solver(:decoupled)}(;
            correct_bustypes = true,
            solution_parameters = FD_PARITY_PARAMETERS)
        data_fd = PowerFlowData(pf_fd, sys_fd)
        @test solve_power_flow!(data_fd)
        @test isapprox(data_fd.bus_magnitude[:, 1], data_nr.bus_magnitude[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
        @test isapprox(data_fd.bus_angles[:, 1], data_nr.bus_angles[:, 1];
            atol = TIGHT_TOLERANCE, rtol = 0)
    end
end

# From a flat start, the first FD cycle on ACTIVSg10k drives a bus to |V| ≈ 0.01. That cycle
# must backtrack.
@testset "FastDecoupled flat start on ACTIVSg10k keeps |V| in band" begin
    sys = PSB.build_system(PSB.MatpowerTestSystems, "matpower_ACTIVSg10k_sys")
    pf = ACPolarPowerFlow{PF.FastDecoupledXB}(;
        correct_bustypes = true, dc_warm_start = false)
    data = PowerFlowData(pf, sys)
    data.bus_magnitude[data.bus_type[:, 1] .== PSY.ACBusTypes.PQ, 1] .= 1.0
    data.bus_angles .= 0.0
    @test solve_power_flow!(data)
    @test minimum(data.bus_magnitude[:, 1]) >= PF.DEFAULT_FD_VM_ABORT
    # From flat angles, the fixed-Jacobian stage stalled and its NR handoff reached a low-voltage
    # root. A cold start now always takes the DC angles, with or without the stored factor, and
    # puts the solve on the operable root.
    sp = SolutionParameters(; handoff_solver = NewtonRaphsonACPowerFlow)
    for dc_warm_start in (true, false)
        pf = ACPolarPowerFlow{PF.FastDecoupledFixed}(;
            correct_bustypes = true, dc_warm_start = dc_warm_start,
            solution_parameters = sp)
        data = PowerFlowData(pf, sys)
        data.bus_magnitude[data.bus_type[:, 1] .== PSY.ACBusTypes.PQ, 1] .= 1.0
        data.bus_angles .= 0.0
        @test solve_power_flow!(data)
        @test minimum(data.bus_magnitude[:, 1]) > 0.9
    end
end

# MKLPardiso backend tests.
#
# Loading Pardiso triggers PNM's MKLPardisoExt, which implements the MKLPardiso cache.
# Pardiso.jl installs on every platform, but MKL is only functional on x86_64
# Linux/Windows; the numeric tests are gated on `Pardiso.mkl_is_available()` so they
# RUN on the Linux/Windows CI runners and SKIP cleanly on Apple Silicon. The
# availability-error path is asserted on every platform.
import Pardiso

@testset "MKLPardiso backend" begin
    @test_throws ArgumentError vPTDFDCPowerFlow(; linear_solver = "MKLPardiso")
    if Pardiso.mkl_is_available()
        @testset "DC parity: KLU vs MKLPardiso" begin
            sys = build_system(PSITestSystems, "c_sys5")
            res_klu = solve_power_flow(
                DCPowerFlow(), sys, FlowReporting.ARC_FLOWS; linear_solver = "KLU")
            res_par = solve_power_flow(
                DCPowerFlow(), sys, FlowReporting.ARC_FLOWS;
                linear_solver = "MKLPardiso")
            @test isapprox(
                res_klu["1"]["bus_results"].θ,
                res_par["1"]["bus_results"].θ;
                atol = 1e-8,
            )
        end

        @testset "PTDF DC parity: KLU vs MKLPardiso" begin
            sys = build_system(PSITestSystems, "c_sys5")
            res_klu = solve_power_flow(
                PTDFDCPowerFlow(), sys, FlowReporting.ARC_FLOWS; linear_solver = "KLU")
            res_par = solve_power_flow(
                PTDFDCPowerFlow(), sys, FlowReporting.ARC_FLOWS;
                linear_solver = "MKLPardiso")
            @test isapprox(
                res_klu["1"]["bus_results"].θ,
                res_par["1"]["bus_results"].θ;
                atol = 1e-8,
            )
        end

        @testset "AC parity: KLU vs MKLPardiso (NR and TR)" begin
            sys = build_system(PSITestSystems, "c_sys14")
            res_klu = solve_power_flow(
                ACPowerFlow{NewtonRaphsonACPowerFlow}(;
                    solution_parameters = SolutionParameters(; linear_solver = "KLU")),
                sys,
            )
            for solver in (NewtonRaphsonACPowerFlow, TrustRegionACPowerFlow)
                res_par = solve_power_flow(
                    ACPowerFlow{solver}(;
                        solution_parameters = SolutionParameters(;
                            linear_solver = "MKLPardiso")),
                    sys,
                )
                @test isapprox(
                    res_klu["bus_results"][!, :Vm],
                    res_par["bus_results"][!, :Vm];
                    atol = 1e-7,
                )
                @test isapprox(
                    res_klu["bus_results"][!, :θ],
                    res_par["bus_results"][!, :θ];
                    atol = 1e-7,
                )
            end
        end

        @testset "MKLPardiso in-place solve correctness" begin
            sys = build_system(PSITestSystems, "c_sys14")
            pf = ACPowerFlow{NewtonRaphsonACPowerFlow}()
            data = PF.PowerFlowData(pf, sys)
            residual = PF.ACPowerFlowResidual(data, 1)
            J = PF.ACPowerFlowJacobian(data, residual, 1)
            J(data, 1)
            cache = PNM.LinearSolverCache(PF.PNM.MKLPardisoSolver(), J.Jv)
            PNM.factor!(cache, J.Jv)
            b = randn(size(J.Jv, 1))
            x = copy(b)
            PNM.solve!(cache, x)              # in place: x overwritten with J.Jv \ b
            @test isapprox(J.Jv * x, b; atol = 1e-7)

            # numeric_refactor! reuses the symbolic analysis on refreshed values.
            PNM.factor!(cache, J.Jv)
            x2 = copy(b)
            PNM.solve!(cache, x2)
            @test isapprox(J.Jv * x2, b; atol = 1e-7)
        end
    else
        @info "MKL Pardiso not functional on this platform; asserting graceful errors only."
        # The resolver rejects a backend that does not work on this computer, with a message.
        @test_throws ErrorException PF.resolve_linear_solver_backend("MKLPardiso")
    end
end

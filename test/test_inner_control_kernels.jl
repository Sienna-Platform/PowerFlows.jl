# Solve r(u, y(u)) = 0 by bisection on [-1, 1].
function kernel_root(κ, ybase, slope)
    y_lo, y_hi, u_lo, u_hi, u0 = 0.98, 1.02, -1.0, 1.0, 0.2
    ys(u) = ybase + slope * (u - u0)
    row(u) = PF.eval_control_row(u, ys(u), y_lo, y_hi, u_lo, u_hi, u0, κ, 0.0)[1]
    a, b = -1.0, 1.0
    for _ in 1:100
        c = (a + b) / 2
        if sign(row(a)) == sign(row(c))
            a = c
        else
            b = c
        end
    end
    return ys((a + b) / 2)
end

@testset "inner control kernels" begin
    @test PF.eval_control_row(
        0.2,
        1.00,
        0.98,
        1.02,
        -1.0,
        1.0,
        0.2,
        1.0,
        0.0,
    )[1] ≈ 0 atol = 1e-12
    @test PF.eval_control_row(
        1.0,
        0.90,
        0.98,
        1.02,
        -1.0,
        1.0,
        0.2,
        1.0,
        0.0,
    )[1] ≈ 0 atol = 1e-12
    @test PF.eval_control_row(
        1.0,
        1.05,
        0.98,
        1.02,
        -1.0,
        1.0,
        0.2,
        -1.0,
        0.0,
    )[1] ≈ 0 atol = 1e-12
    @test kernel_root(1.0, 1.05, 0.1) ≈ 1.02 atol = 1e-9
    @test kernel_root(-1.0, 1.05, -0.1) ≈ 1.02 atol = 1e-9
    # point setpoint
    for (u, y) in ((0.3, 0.9), (0.3, 1.1), (0.95, 0.5))
        r = PF.eval_control_row(
            u,
            y,
            1.0,
            1.0,
            -1.0,
            1.0,
            0.2,
            1.0,
            0.0,
        )[1]
        @test r ≈ u - clamp(u + (1.0 - y), -1.0, 1.0) atol = 1e-12
    end

    @testset "finite-difference partials" begin
        rng = MersenneTwister(1)
        for ε in (0.0, 1e-4), κ in (1.0, -1.0), _ in 1:20
            args = [
                0.8 * (2rand(rng) - 1), 0.9 + 0.2rand(rng), 0.98, 1.02,
                -1.0 + 0.1rand(rng), 1.0 - 0.1rand(rng), 0.2,
            ]
            f(x) = PF.eval_control_row(x..., κ, ε)
            g = f(args)
            for (j, idx) in enumerate((1, 2, 5, 6))
                h = 1e-6
                xp = copy(args)
                xp[idx] += h
                xm = copy(args)
                xm[idx] -= h
                fd = (f(xp)[1] - f(xm)[1]) / 2h
                @test g[j + 1] ≈ fd rtol = 1e-6 atol = 1e-7
            end
        end
    end

    @testset "finite-difference partials at the rails" begin
        function fd_error(args, κ, ε)
            f(x) = PF.eval_control_row(x..., κ, ε)
            g = f(args)
            h = 1e-6
            err = 0.0
            for (j, idx) in enumerate((1, 2, 5, 6))
                xp = copy(args)
                xp[idx] += h
                xm = copy(args)
                xm[idx] -= h
                fd = (f(xp)[1] - f(xm)[1]) / 2h
                err = max(err, abs(g[j + 1] - fd))
            end
            return err
        end
        # [u, y, y_lo, y_hi, u_lo, u_hi, u0]: the inner clamp passes the upper or lower rail
        hi_rail = [0.9, 0.5, 0.98, 1.02, -0.95, 0.95, 0.2]
        lo_rail = [-0.9, 1.5, 0.98, 1.02, -0.95, 0.95, 0.2]
        for ε in (0.0, 1e-4), κ in (1.0, -1.0), args in (hi_rail, lo_rail)
            @test fd_error(args, κ, ε) <= 1e-6
        end
        # the rail branches are active at these points
        @test PF.eval_control_row(
            hi_rail...,
            1.0,
            0.0,
        )[5] ==
              -1.0
        @test PF.eval_control_row(
            lo_rail...,
            1.0,
            0.0,
        )[4] ==
              -1.0
    end

    @testset "zero-width band takes the edge branch" begin
        # r = κ(y - 1) near u = u0, so (∂r/∂u, ∂r/∂y) = (0, κ)
        for κ in (1.0, -2.0)
            r = PF.eval_control_row(
                0.5, 1.0, 1.0, 1.0, 0.0, 1.0, 0.5, κ, 0.0)
            @test r[1] == 0.0
            @test r[2] == 0.0
            @test r[3] == κ
        end
    end

    @testset "zero-width band at the tie takes the edge branch" begin
        r, dr_du, dr_dy, dr_dlo, dr_dhi = PF.eval_control_row(
            0.25, 1.0, 1.0, 1.0, -1.0, 1.0, 0.25, 1.0, 0.0,
        )
        @test r == 0.0
        @test (dr_du, dr_dy) == (0.0, 1.0)
        @test (dr_dlo, dr_dhi) == (0.0, 0.0)
    end

    @testset "smoothed residual has no cancellation in a very wide band" begin
        r, _... = PF.eval_control_row(
            1e-4, 1.0, -1e6, 1e6, -1.0, 1.0, 1e-4, 1000.0, 1e-10,
        )
        @test abs(r) < 1e-9
    end

    @testset "the smoothed row matches the clamp for small ε" begin
        rng = MersenneTwister(2)
        for _ in 1:20
            args = (
                0.8 * (2rand(rng) - 1),
                0.9 + 0.2rand(rng),
                0.98,
                1.02,
                -1.0,
                1.0,
                0.2,
                1.0,
            )
            r1 = PF.eval_control_row(args..., 1e-14)[1]
            r2 = PF.eval_control_row(args..., 0.0)[1]
            @test r1 ≈ r2 atol = 1e-6
        end
    end
end

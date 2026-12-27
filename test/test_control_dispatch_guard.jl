# Walk the optimized IR of the control-row entry points and every PowerFlows function they invoke.
# A `:call` that is not a builtin, or a callee that is not a known function, is a dynamic dispatch.

_guard_mi(mi::Core.MethodInstance) = mi
_guard_mi(ci::Core.CodeInstance) = ci.def
_guard_owned(m::Method) = parentmodule(m) === PF
_guard_owned(::Core.MethodInstance) = false
_guard_owned_mi(mi::Core.MethodInstance) = _guard_owned(mi.def)
_guard_callee(r::GlobalRef) = getglobal(r.mod, r.name)
_guard_callee(x) = x
_guard_static(::Core.Builtin) = true
_guard_static(::Core.SSAValue) = false
_guard_static(::Core.Argument) = false
_guard_static(::Any) = false

function _guard_walk!(bad::Vector{String}, seen::Set{Any}, sig::Type)
    if sig in seen
        return
    end
    push!(seen, sig)
    for (ci, _) in Base.code_typed_by_type(sig; optimize = true)
        for stmt in ci.code
            _guard_stmt!(bad, seen, sig, stmt)
        end
    end
    return
end

_guard_stmt!(bad, seen, sig, ::Any) = nothing
function _guard_stmt!(bad, seen, sig, ex::Expr)
    if ex.head === :call
        if !_guard_static(_guard_callee(ex.args[1]))
            push!(bad, "$(sig): $(ex)")
        end
    elseif ex.head === :invoke
        mi = _guard_mi(ex.args[1])
        if _guard_owned_mi(mi)
            _guard_walk!(bad, seen, mi.specTypes)
        end
    end
    return
end

function _guard_dynamic_calls(f, args...)
    bad = String[]
    seen = Set{Any}()
    _guard_walk!(bad, seen, Tuple{typeof(f), map(typeof, args)...})
    return bad, length(seen)
end

function _guard_fixture(F, make_sys)
    pf = F(; device_control = PF.ContinuousControl())
    data = PF.PowerFlowData(pf, make_sys())
    set = PF.get_inner_control(data)
    @test !isempty(set.rows)
    return data
end

function _guard_tap_system()
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, 3)
    _add_switched_shunt!(sys, 9)
    _add_control_tap!(sys, PSY.get_bus(sys, 6), PSY.get_bus(sys, 12))
    return sys
end

@testset "control rows have no dynamic dispatch" begin
    @testset "eval_control_row" begin
        for ε in (0.0, 1e-4)
            bad, _ = _guard_dynamic_calls(
                PF.eval_control_row, 0.2, 1.0, 0.98, 1.02, -1.0, 1.0, 0.2, 1.0, ε,
            )
            @test isempty(bad)
        end
    end

    for (label, make_sys) in (
        ("FACTS, shunt and voltage tap", _guard_tap_system),
        ("flow tap", _make_flow_tap_system),
        ("phase shifter", _make_phase_shifter_system),
    )
        @testset "polar, $label" begin
            data = _guard_fixture(PF.ACPolarPowerFlow, make_sys)
            R = PF.ACPowerFlowResidual(data, 1)
            x0 = PF.calculate_x0(data, 1)
            R(data, x0, 1)
            F = zeros(length(x0))
            for f in (
                PF._add_control_injections!,
                PF._add_branch_control_injections!,
                PF._add_control_rows!,
            )
                bad, visited = _guard_dynamic_calls(f, F, R, data, x0, 1)
                @test isempty(bad)
                @test visited > 1
            end
            @test PF.solve_power_flow!(data)
            c = data.polar_nr_cache[]
            bad, visited = _guard_dynamic_calls(
                PF._after_accepted_step!,
                data, c.residual, c.linSolveCache, c.stateVector, copy(x0), 1,
            )
            @test isempty(bad)
            @test visited > 1
        end

        @testset "rectangular, $label" begin
            data = _guard_fixture(PF.ACRectangularPowerFlow, make_sys)
            R = PF.ACRectangularCIResidual(data, 1)
            x0 = Vector{Float64}(undef, length(R.Rv))
            PF.rect_initial_state!(x0, data, R.bus_state_offset, 1)
            R(data, x0, 1)
            F = zeros(length(x0))
            bad, visited = _guard_dynamic_calls(
                PF._add_control_terms_rect!, F, R, data, x0, 1,
            )
            @test isempty(bad)
            @test visited > 1
        end
    end

    @testset "area rows with controlled ties" begin
        sys = _controlled_area_tie_system() do sys, b4, b3
            _add_controlled_tie!(sys, "c1", b4, b3, _TIE_FLOW_TAP)
            return _add_controlled_tie!(sys, "c2", b4, b3, _TIE_PHASE_SHIFTER)
        end
        data = PF.PowerFlowData(_controlled_area_tie_pf(), sys)
        R = PF.ACPowerFlowResidual(data, 1)
        J = PF.ACPowerFlowJacobian(data, R, 1)
        u = data.inner_control.u_eval
        for args in (
            (PF._set_area_tail_residuals!, R.Rv, u, data, 0, 1),
            (PF._set_entries_for_area, data, J.Jv, 1),
        )
            bad, visited = _guard_dynamic_calls(args...)
            @test isempty(bad)
            @test visited > 1
        end
    end

    @testset "mixed" begin
        data = _guard_fixture(PF.ACMixedPowerFlow, _guard_tap_system)
        R = PF.ACMixedCPBResidual(data, 1)
        x0 = Vector{Float64}(undef, length(R.Rv))
        PF.mixed_initial_state!(x0, data, R.bus_state_offset, 1)
        R(data, x0, 1)
        F = zeros(length(x0))
        bad, visited = _guard_dynamic_calls(
            PF._add_control_terms_mixed!,
            F, R.e_state, R.f_state, R.bus_state_offset, data, x0, 1,
        )
        @test isempty(bad)
        @test visited > 1
    end
end

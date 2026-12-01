# `irreducible_buses` and `irreducible_branches`: components every network reduction keeps.

# c_sys14 with two additions the default reductions remove:
# - bus 15, joined to Bus 3 by a closed zero-impedance switch and to Bus 5 by a line, so the
#   zero-impedance reduction merges bus 15 into Bus 3 and drops the switch;
# - bus 16, hanging off Bus 14 by a single line and holding only a shunt, so a radial reduction
#   removes it.
function _irreducible_test_system()
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    bus3 = PSY.get_component(PSY.ACBus, sys, "Bus 3")
    bus5 = PSY.get_component(PSY.ACBus, sys, "Bus 5")
    bus14 = PSY.get_component(PSY.ACBus, sys, "Bus 14")
    bus15 = _add_simple_bus!(sys, 15, PSY.ACBusTypes.PQ, PSY.get_base_voltage(bus3))
    bus16 = _add_simple_bus!(sys, 16, PSY.ACBusTypes.PQ, PSY.get_base_voltage(bus14))
    PSY.add_component!(
        sys,
        PSY.DiscreteControlledACBranch(;
            name = "switch_3_15",
            available = true,
            active_power_flow = 0.0,
            reactive_power_flow = 0.0,
            arc = PSY.Arc(; from = bus3, to = bus15),
            r = 0.0,
            x = 0.0,
            rating = 10.0,
            discrete_branch_type = PSY.DiscreteControlledBranchType.BREAKER,
            branch_status = PSY.DiscreteControlledBranchStatus.CLOSED,
            input_basis = u"CU",
        ),
    )
    for (name, from, to) in (("line_15_5", bus15, bus5), ("line_14_16", bus14, bus16))
        PSY.add_component!(
            sys,
            PSY.Line(;
                name = name,
                available = true,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                arc = PSY.Arc(; from = from, to = to),
                r = 0.01,
                x = 0.1,
                b = (from = 0.0, to = 0.0),
                rating = 10.0,
                angle_limits = (min = -pi / 2, max = pi / 2),
                input_basis = u"CU",
            ),
        )
    end
    PSY.add_component!(
        sys,
        PSY.FixedAdmittance(; name = "shunt_16", available = true, bus = bus16, Y = 0.05im),
    )
    return sys
end

const _SWITCH_SELECTOR = PSY.make_selector(PSY.DiscreteControlledACBranch, "switch_3_15")
const _SHUNT_SELECTOR = PSY.make_selector(PSY.FixedAdmittance, "shunt_16")

_irreducible_models(; kwargs...) = (
    ACPolarPowerFlow(; kwargs...),
    ACRectangularPowerFlow(; kwargs...),
    ACMixedPowerFlow(; kwargs...),
    DCPowerFlow(; kwargs...),
    PTDFDCPowerFlow(; kwargs...),
    vPTDFDCPowerFlow(; kwargs...),
)

_has_arc(data, a, b) =
    any(arc -> arc == (a, b) || arc == (b, a), PF.get_arc_axis(data))

_flows_by_arc(data) = Dict(
    arc => data.arc_active_power_flow_from_to[i, 1] for
    (i, arc) in enumerate(PF.get_arc_axis(data))
)

@testset "irreducible_branches keeps a zero-impedance switch as an arc" begin
    sys = _irreducible_test_system()
    for (merged, kept) in zip(
        _irreducible_models(),
        _irreducible_models(; irreducible_branches = _SWITCH_SELECTOR),
    )
        merged_data = PowerFlowData(merged, sys)
        @test !haskey(PF.get_bus_lookup(merged_data), 15)
        @test !_has_arc(merged_data, 3, 15)
        kept_data = PowerFlowData(kept, sys)
        @test haskey(PF.get_bus_lookup(kept_data), 15)
        @test _has_arc(kept_data, 3, 15)
    end
end

@testset "a kept switch leaves the flows on the other arcs unchanged" begin
    sys = _irreducible_test_system()
    for (merged, kept, tol) in (
        (DCPowerFlow(), DCPowerFlow(; irreducible_branches = _SWITCH_SELECTOR), 1e-6),
        (
            vPTDFDCPowerFlow(),
            vPTDFDCPowerFlow(; irreducible_branches = _SWITCH_SELECTOR),
            1e-6,
        ),
        (
            ACPolarPowerFlow(),
            ACPolarPowerFlow(; irreducible_branches = _SWITCH_SELECTOR),
            1e-5,
        ),
    )
        merged_data = PowerFlowData(merged, sys)
        kept_data = PowerFlowData(kept, sys)
        solve_power_flow!(merged_data)
        solve_power_flow!(kept_data)
        @test all(merged_data.converged) && all(kept_data.converged)
        merged_flows = _flows_by_arc(merged_data)
        kept_flows = _flows_by_arc(kept_data)
        common = intersect(keys(merged_flows), keys(kept_flows))
        @test length(common) == length(merged_flows) - 1
        @test all(isapprox(kept_flows[a], merged_flows[a]; atol = tol) for a in common)
        # The switch carries what the line from bus 15 carries.
        switch = only(a for a in keys(kept_flows) if a == (3, 15) || a == (15, 3))
        line = only(a for a in keys(kept_flows) if a == (15, 5) || a == (5, 15))
        @test abs(kept_flows[switch]) ≈ abs(kept_flows[line]) atol = tol
    end
end

@testset "an unavailable selected branch is skipped" begin
    sys = _irreducible_test_system()
    PSY.set_available!(
        PSY.get_component(PSY.DiscreteControlledACBranch, sys, "switch_3_15"),
        false,
    )
    data = PowerFlowData(DCPowerFlow(; irreducible_branches = _SWITCH_SELECTOR), sys)
    @test !_has_arc(data, 3, 15)
end

@testset "irreducible_branches rejects a component that is not an AC branch" begin
    sys = _irreducible_test_system()
    pf = DCPowerFlow(; irreducible_branches = _SHUNT_SELECTOR)
    @test_throws ArgumentError PowerFlowData(pf, sys)
end

@testset "irreducible_buses keeps a radial bus and its shunt" begin
    sys = _irreducible_test_system()
    reductions() = PNM.NetworkReduction[PNM.RadialReduction()]
    for (removed, kept) in (
        (
            DCPowerFlow(; network_reductions = reductions()),
            DCPowerFlow(;
                network_reductions = reductions(),
                irreducible_buses = _SHUNT_SELECTOR,
            ),
        ),
        (
            ACPolarPowerFlow(; network_reductions = reductions()),
            ACPolarPowerFlow(;
                network_reductions = reductions(),
                irreducible_buses = _SHUNT_SELECTOR,
            ),
        ),
    )
        @test !haskey(PF.get_bus_lookup(PowerFlowData(removed, sys)), 16)
        kept_data = PowerFlowData(kept, sys)
        @test haskey(PF.get_bus_lookup(kept_data), 16)
        @test _has_arc(kept_data, 14, 16)
    end
end

@testset "converter terminals stay protected alongside selected buses" begin
    sys = _build_vsc_system()
    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_test")
    arc = PSY.get_arc(vsc)
    terminals = Set(PSY.get_number.((PSY.get_from(arc), PSY.get_to(arc))))
    load = first(PSY.get_components(PSY.PowerLoad, sys))
    pf = DCPowerFlow(;
        irreducible_buses = PSY.make_selector(PSY.PowerLoad, PSY.get_name(load)),
    )
    protected = PNM.get_irreducible_bus_numbers(
        sys,
        PF._reduction_exemptions(pf, sys).irreducible_buses,
    )
    @test terminals ⊆ protected
    @test PSY.get_number(PSY.get_bus(load)) in protected
end

@testset "the selectors survive a rebuild from the model's fields" begin
    for pf in _irreducible_models(;
        irreducible_buses = _SHUNT_SELECTOR,
        irreducible_branches = _SWITCH_SELECTOR,
    )
        T = typeof(pf)
        rebuilt = T(; (fn => getfield(pf, fn) for fn in fieldnames(T))...)
        @test PF.get_irreducible_buses(rebuilt) == _SHUNT_SELECTOR
        @test PF.get_irreducible_branches(rebuilt) == _SWITCH_SELECTOR
    end
end

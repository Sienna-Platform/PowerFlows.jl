# Regression test for DC power flows: the reduced DC solve computes angles relative to 0 at the
# ref bus, and the System stores no bus angles, so `bus_angles` starts at 0 for every bus. Flow
# extraction `BA' * θ` must put no spurious flow on the arcs incident to the ref bus, and KCL must
# hold at every non-ref bus.

# Net flow out of each bus index implied by the arc flows.
function _net_flow_out(data::PF.PowerFlowData, t::Int)
    bus_lookup = PF.get_bus_lookup(data)
    ft = PF.get_arc_active_power_flow_from_to(data)
    net_out = zeros(length(bus_lookup))
    for (arc, ix) in PF.get_arc_lookup(data)
        net_out[bus_lookup[arc[1]]] += ft[ix, t]
        net_out[bus_lookup[arc[2]]] -= ft[ix, t]
    end
    return net_out
end

@testset "DC power flow with the reference bus at angle zero" begin
    for pf_type in (DCPowerFlow, PTDFDCPowerFlow, vPTDFDCPowerFlow)
        sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
        ref_bus = only(
            collect(
                PSY.get_components(
                    x -> PSY.get_bustype(x) == PSY.ACBusTypes.REF,
                    PSY.ACBus,
                    sys,
                ),
            ),
        )
        ref_bus_number = PSY.get_number(ref_bus)
        data = PowerFlowData(pf_type(; correct_bustypes = true), sys)
        solve_power_flow!(data)
        @test all(PF.get_converged(data))

        # KCL: the net flow out of every non-ref bus must equal that bus's net injection. (The
        # ref bus is excluded: its balance equation is the redundant one, so any system-wide
        # injection imbalance lands there by design.)
        bus_lookup = PF.get_bus_lookup(data)
        ref_ix = bus_lookup[ref_bus_number]
        t = 1
        net_out = _net_flow_out(data, t)
        net_injection = [
            data.bus_active_power_injections[ix, t] -
            PF.get_bus_active_power_total_withdrawals(data, ix, t)
            for ix in eachindex(net_out)
        ]
        non_ref = setdiff(eachindex(net_out), ref_ix)
        @test isapprox(net_out[non_ref], net_injection[non_ref]; atol = 1e-8)

        # The reported angle at the ref bus is zero.
        @test isapprox(PF.get_bus_angles(data)[ref_ix, t], 0.0; atol = 1e-12)
    end
end

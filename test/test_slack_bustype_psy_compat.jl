# PSY does not coerce `ACBusTypes.SLACK` to REF in the `ACBus` constructor, so a SLACK
# designation (PSS/E area-interchange ISW bus) reaches PowerFlows intact. These tests pin
# the places that read the RAW `PSY.get_bustype` and so must understand it.

# Bus 2 of c_sys14 is a PV bus with a generator, i.e. a legal ISW bus.
const _SLACK_COMPAT_BUS = "Bus 2"

function _two_area_system_with_slack()
    sys = _make_two_area_system()
    PSY.set_bustype!(
        PSY.get_component(PSY.ACBus, sys, _SLACK_COMPAT_BUS),
        PSY.ACBusTypes.SLACK,
    )
    return sys
end

@testset "SLACK bus contributes headroom to distributed slack" begin
    pv_sys = _make_two_area_system()
    slack_sys = _two_area_system_with_slack()
    pf = PF.ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        distribute_slack_proportional_to_headroom = true,
    )
    pv_data = PF.PowerFlowData(pf, pv_sys)
    slack_data = PF.PowerFlowData(pf, slack_sys)

    bus_number = PSY.get_number(
        PSY.get_component(PSY.ACBus, pv_sys, _SLACK_COMPAT_BUS),
    )
    pv_ix = PF.get_bus_lookup(pv_data)[bus_number]
    slack_ix = PF.get_bus_lookup(slack_data)[bus_number]

    # Guard against a vacuous comparison if the fixture ever loses its headroom.
    @test pv_data.bus_active_power_range[pv_ix, 1] > 0.0
    # Designating the bus SLACK must not change its headroom: it still normalizes to PV.
    @test slack_data.bus_active_power_range[slack_ix, 1] ==
          pv_data.bus_active_power_range[pv_ix, 1]
    @test slack_data.bus_slack_participation_factors[slack_ix, 1] > 0.0
end

@testset "SLACK exports as a PSS/E PV bus" begin
    # IDE=3 would emit a second swing bus; the ISW belongs in the AREA INTERCHANGE record.
    @test PF.PSSE_BUS_TYPE_MAP[PSY.ACBusTypes.SLACK] ==
          PF.PSSE_BUS_TYPE_MAP[PSY.ACBusTypes.PV]
end

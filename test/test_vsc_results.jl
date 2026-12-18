# VSC results write-back: `solve_and_store_power_flow!` must write the solved DC-network state
# (`p_c`, `q_c`, `node_vdc`) back to `TwoTerminalVSCLine` / `InterconnectingConverter` components.
# Only Vdc + PQ control modes are exercised here. The solved reactive power and converter active
# power are written to the setpoint fields; the System stores no DC current or line flow.

# Converter index in `dcn` whose AC bus number matches `number` (unique in these systems).
_conv_ix_by_bus_number(dcn, number::Int) =
    only(findall(==(number), dcn.converter_ac_bus_number))

@testset "VSC results: point-to-point line write-back via solve_and_store_power_flow!" begin
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = VSC_SOLUTION_PARAMETERS,
    )
    build() = _build_vsc_pq_system(;
        name = "vsc_results",
        set_system_base = true,
    )

    # reference solve on an identical fresh system to obtain the solved DC-network state
    data = PowerFlowData(pf, build())
    @test solve_power_flow!(data)
    dcn = PF.get_dc_network(data)

    sys = build()
    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_results")
    from_number = PSY.get_number(PSY.get_from(PSY.get_arc(vsc)))
    to_number = PSY.get_number(PSY.get_to(PSY.get_arc(vsc)))
    @test solve_and_store_power_flow!(pf, sys)

    cf = _conv_ix_by_bus_number(dcn, from_number)
    ct = _conv_ix_by_bus_number(dcn, to_number)

    # reactive terminal setpoints equal the solved q_c
    @test isapprox(
        PSY.get_reactive_power_setpoint_from(vsc, u"SU"),
        dcn.q_c[cf, 1];
        atol = 1e-6,
    )
    @test isapprox(
        PSY.get_reactive_power_setpoint_to(vsc, u"SU"),
        dcn.q_c[ct, 1];
        atol = 1e-6,
    )
end

@testset "VSC results: MTDC InterconnectingConverter write-back" begin
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = VSC_SOLUTION_PARAMETERS,
    )

    data = PowerFlowData(pf, _build_mtdc_system())
    @test solve_power_flow!(data)
    dcn = PF.get_dc_network(data)

    sys = _build_mtdc_system()
    @test solve_and_store_power_flow!(pf, sys)

    for ic in PSY.get_components(PSY.InterconnectingConverter, sys)
        c = _conv_ix_by_bus_number(dcn, PSY.get_number(PSY.get_bus(ic)))
        @test dcn.node_number[dcn.converter_dc_node_ix[c]] ==
              PSY.get_number(PSY.get_dc_bus(ic))
        # dc_power_setpoint (positive = supplies the AC side) = the solved AC injection p_c
        @test isapprox(
            PSY.get_dc_power_setpoint(ic, u"SU"),
            dcn.p_c[c, 1];
            atol = 1e-6,
        )
    end

    # the DC-slack converter (ic1) balances the two 0.30/0.20 power orders plus DC losses,
    # so its setpoint is written although it started unset
    ic1 = PSY.get_component(PSY.InterconnectingConverter, sys, "ic1")
    @test !isapprox(PSY.get_dc_power_setpoint(ic1, u"SU"), 0.0; atol = 1e-3)
    @test PSY.get_dc_power_setpoint(ic1, u"SU") < -0.4
    # the power-controlled converters hold their orders
    ic2 = PSY.get_component(PSY.InterconnectingConverter, sys, "ic2")
    ic3 = PSY.get_component(PSY.InterconnectingConverter, sys, "ic3")
    @test isapprox(PSY.get_dc_power_setpoint(ic2, u"SU"), 0.30; atol = 1e-6)
    @test isapprox(PSY.get_dc_power_setpoint(ic3, u"SU"), 0.20; atol = 1e-6)

    # The stored setpoint is the DC network injection, not an extra bus injection.
    # A re-solve of the stored System must reproduce the first solve.
    data2 = PowerFlowData(pf, sys)
    @test solve_power_flow!(data2)
    @test isapprox(data2.bus_magnitude, data.bus_magnitude; atol = 1e-8)
    @test isapprox(data2.bus_angles, data.bus_angles; atol = 1e-8)
end

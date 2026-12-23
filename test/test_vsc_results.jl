# VSC results: the `get_hvdc_results` tables must report the solved DC-network state
# (`p_c`, `q_c`, `node_vdc`) of `data`. Only Vdc + PQ control modes are exercised here.

# Converter index in `dcn` whose AC bus number matches `number` (unique in these systems).
_conv_ix_by_bus_number(dcn, number::Int) =
    only(findall(==(number), dcn.converter_ac_bus_number))

@testset "VSC results: point-to-point line table from get_hvdc_results" begin
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = VSC_SOLUTION_PARAMETERS,
    )
    sys = _build_vsc_pq_system(;
        name = "vsc_results",
        set_system_base = true,
    )
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    dcn = PF.get_dc_network(data)
    base = PSY.get_base_power(sys)

    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_results")
    from_number = PSY.get_number(PSY.get_from(PSY.get_arc(vsc)))
    to_number = PSY.get_number(PSY.get_to(PSY.get_arc(vsc)))
    cf = _conv_ix_by_bus_number(dcn, from_number)
    ct = _conv_ix_by_bus_number(dcn, to_number)

    row = only(eachrow(get_hvdc_results(sys, data).vsc))
    @test row.line_name == "vsc_results"
    p_from_to = row.P_from_to / base

    # the link flow equals −p_c_from (from→to)
    @test isapprox(p_from_to, -dcn.p_c[cf, 1]; atol = 1e-6)
    # the to converter holds its 0.4 power order, so the link carries ≈ 0.4 + DC-line losses
    @test p_from_to > 0.4

    # reactive terminal flows equal the solved q_c (bus-injection sign flipped)
    @test isapprox(row.Q_from_to / base, -dcn.q_c[cf, 1]; atol = 1e-6)
    @test isapprox(row.Q_to_from / base, -dcn.q_c[ct, 1]; atol = 1e-6)

    # dc_current is finite, positive from→to, and consistent with P_dc / V_dc at the from node,
    # in kA
    nf = dcn.converter_dc_node_ix[cf]
    Vm_from = data.bus_magnitude[dcn.converter_ac_bus_ix[cf], 1]
    Vdc_from = dcn.node_vdc[nf, 1]
    Idc = row.dc_current
    @test isfinite(Idc)
    i_base_ka = PF._vsc_current_base_ka(vsc, base)
    @test isapprox(
        Idc,
        -PF._vsc_pdc(dcn, cf, Vm_from, 1) / Vdc_from * i_base_ka;
        atol = 1e-6,
    )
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
    @test Idc > 0.0
    # sign consistency: dc_current and the link flow are both from→to
    @test sign(Idc) == sign(p_from_to)
end

@testset "VSC results: MTDC converter table from get_hvdc_results" begin
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = VSC_SOLUTION_PARAMETERS,
    )
    sys = _build_mtdc_system()
    data = PowerFlowData(pf, sys)
    @test solve_power_flow!(data)
    dcn = PF.get_dc_network(data)
    base = PSY.get_base_power(sys)

    mtdc = get_hvdc_results(sys, data).mtdc_converters
    @test DataFrames.nrow(mtdc) == 3
    for row in eachrow(mtdc)
        c = _conv_ix_by_bus_number(dcn, row.ac_bus)
        @test dcn.node_number[dcn.converter_dc_node_ix[c]] == row.dc_bus
        Vm = data.bus_magnitude[dcn.converter_ac_bus_ix[c], 1]
        # P_dc (DC-side, positive = drawn from the DC bus into the AC side)
        @test isapprox(row.P_dc / base, PF._vsc_pdc(dcn, c, Vm, 1); atol = 1e-6)
    end

    p_dc = Dict(mtdc.converter_name .=> mtdc.P_dc ./ base)
    # the DC-slack converter (ic1) balances the two 0.30/0.20 power orders plus DC losses
    @test p_dc["ic1"] < -0.5
    # the power-controlled converters hold their orders (lossless converters: P_dc = p_c)
    @test isapprox(p_dc["ic2"], 0.30; atol = 1e-6)
    @test isapprox(p_dc["ic3"], 0.20; atol = 1e-6)
end

@testset "Test DC power flow with VSC line" begin
    for DC_type in (PF.DCPowerFlow, PF.PTDFDCPowerFlow, PF.vPTDFDCPowerFlow)
        @testset "DC Solver: $(DC_type)" begin
            # Create a simple system with a VSC line
            sys = System(100.0)
            b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
            b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
            b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)

            _add_simple_source!(sys, b1, 1.0, 0.0)
            _add_simple_load!(sys, b2, 0.3, 0.1)
            _add_simple_load!(sys, b3, 0.4, 0.1)

            _add_simple_line!(sys, b1, b2, 0.01, 0.05, 0.02)
            _add_simple_line!(sys, b1, b3, 0.01, 0.05, 0.02)

            # Add VSC line between buses 2 and 3
            P_flow = 0.2  # 20 MW in per-unit
            loss_coeff = 0.02  # 2% loss
            vsc = _add_simple_vsc!(
                sys,
                b2,
                b3;
                active_power_flow = P_flow,
                loss_coefficient = loss_coeff,
            )

            pf = DC_type()
            data = PF.PowerFlowData(pf, sys)

            # Verify VSC is recognized
            @test !isempty(get_components(TwoTerminalVSCLine, sys))

            # Check that bus_lcc_vsc_power is populated correctly
            # From bus (b2) should have negative injection (power withdrawn)
            # To bus (b3) should have positive injection minus losses (2x loss_coeff for both converters)
            expected_from = -P_flow
            expected_to = P_flow * (1 - 2 * loss_coeff)

            bus_lookup = PF.get_bus_lookup(data)
            bus2_ix = bus_lookup[2]
            bus3_ix = bus_lookup[3]

            lcc_vsc_power = PF.get_bus_lcc_vsc_power(data)
            @test isapprox(lcc_vsc_power[bus2_ix, 1], expected_from; atol = 1e-6)
            @test isapprox(lcc_vsc_power[bus3_ix, 1], expected_to; atol = 1e-6)
            @test all(iszero, PF.get_bus_generic_hvdc_power(data))

            # Power flow should converge
            solve_power_flow!(data)
            @test all(data.converged)
        end
    end
end

@testset "Test DC power flow with a quadratic VSC converter loss curve" begin
    for DC_type in (PF.DCPowerFlow, PF.PTDFDCPowerFlow, PF.vPTDFDCPowerFlow)
        @testset "DC Solver: $(DC_type)" begin
            sys = System(100.0)
            b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
            b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
            b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)

            _add_simple_source!(sys, b1, 1.0, 0.0)
            _add_simple_load!(sys, b2, 0.3, 0.1)
            _add_simple_load!(sys, b3, 0.4, 0.1)

            _add_simple_line!(sys, b1, b2, 0.01, 0.05, 0.02)
            _add_simple_line!(sys, b1, b3, 0.01, 0.05, 0.02)

            vsc = _add_simple_vsc!(sys, b2, b3; active_power_flow = 0.2)
            quad_loss = LossCurve(QuadraticCurve(0.01, 0.02, 0.005), NaturalUnit())
            set_converter_loss_from!(vsc, quad_loss)
            set_converter_loss_to!(vsc, quad_loss)

            pf = DC_type()
            data = PF.PowerFlowData(pf, sys)
            solve_power_flow!(data)
            @test all(data.converged)
        end
    end
end

@testset "Test HVDC injections helper function" begin
    sys = build_system(MatpowerTestSystems, "matpower_case5_dc_sys")
    hvdc = only(get_components(TwoTerminalHVDC, sys))
    sys_base = PSY.get_base_power(sys)

    P_dc = 10.0
    set_active_power_setpoint!(hvdc, P_dc * u"MW")

    # fixed slope loss function: 1% loss
    loss_coeff = 0.01
    set_loss!(hvdc, LossCurve(LinearCurve(loss_coeff), NaturalUnit()))
    (P_from, P_to) = PF.hvdc_injections_natural_units(hvdc, sys_base)
    @test isapprox(-P_from, P_dc)
    @test isapprox(P_to, P_dc * (1 - loss_coeff))

    # constant loss: 0.5 MW loss
    loss_const = 0.5
    set_loss!(hvdc, LossCurve(LinearCurve(0.0, loss_const), NaturalUnit()))
    (P_from, P_to) = PF.hvdc_injections_natural_units(hvdc, sys_base)
    @test isapprox(-P_from, P_dc)
    @test isapprox(P_to, P_dc - loss_const)

    # piecewise linear loss: 1% loss up to 20 MW, then 2% marginal loss above that
    loss_curve = PiecewiseIncrementalCurve(0.0, 0.0, [0.0, 20.0, 100.0], [0.01, 0.02])
    set_loss!(hvdc, LossCurve(loss_curve, NaturalUnit()))
    for P_dc_setpoint in (10.0, 30.0)
        set_active_power_setpoint!(hvdc, P_dc_setpoint * u"MW")
        (P_from, P_to) = PF.hvdc_injections_natural_units(hvdc, sys_base)
        expected_loss =
            0.01 * min(P_dc_setpoint, 20.0) + 0.02 * max(0.0, P_dc_setpoint - 20.0)
        @test isapprox(-P_from, P_dc_setpoint)
        @test isapprox(P_to, P_dc_setpoint - expected_loss)
    end

    # test reversed flow error
    sys2, lcc = simple_lcc_system()
    set_power_transfer_setpoint!(lcc, -15.0 * u"MW")
    @test_throws ArgumentError PF.hvdc_injections_natural_units(
        lcc,
        PSY.get_base_power(sys2),
    )
end

@testset "a VSC order holds at its terminal and the converter losses fall on the other end" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 1.0, 0.0)
    _add_simple_load!(sys, b2, 0.3, 0.1)
    _add_simple_line!(sys, b1, b2, 0.01, 0.05, 0.02)
    vsc = _add_simple_vsc!(sys, b1, b2; loss_coefficient = 0.01)
    # Each converter loses 1% of the DC power P that leaves the sending end, so the receiving
    # end gets 0.98 P: a 50 MW order at the receiving end needs P = 50 / 0.98.
    cases = (
        (-0.5u"SU", nothing, (-50.0, 49.0)),
        (nothing, -0.5u"SU", (49.0, -50.0)),
        (nothing, 0.5u"SU", (-50.0 / 0.98, 50.0)),
        (0.5u"SU", nothing, (50.0, -50.0 / 0.98)),
    )
    for (from_order, to_order, (P_from, P_to)) in cases
        set_dc_power_setpoint_from!(vsc, from_order)
        set_dc_power_setpoint_to!(vsc, to_order)
        injections = PF.hvdc_injections_natural_units(vsc, 100.0)
        @test injections[1] ≈ P_from atol = 1e-6
        @test injections[2] ≈ P_to atol = 1e-6
        data = PowerFlowData(DCPowerFlow(), sys)
        lcc_vsc_power = PF.get_bus_lcc_vsc_power(data)
        @test lcc_vsc_power[_row(data, 1), 1] ≈ P_from / 100.0 atol = 1e-8
        @test lcc_vsc_power[_row(data, 2), 1] ≈ P_to / 100.0 atol = 1e-8
    end
    # Losses that grow faster than the power leave no DC power that delivers the order.
    steep = LossCurve(LinearCurve(0.6), NaturalUnit())
    set_converter_loss_from!(vsc, steep)
    set_converter_loss_to!(vsc, steep)
    message = "TwoTerminalVSCLine $(get_name(vsc)): no DC power delivers its receiving-end order"
    @test_throws message PF.hvdc_injections_natural_units(vsc, 100.0)
    @test_throws ArgumentError PF.hvdc_injections_natural_units(vsc, 100.0)
end

@testset "a null transfer setpoint of an HVDC line is an error naming the line and field" begin
    sys, lcc = simple_lcc_system()
    set_power_transfer_setpoint!(lcc, nothing)
    lcc_message = "TwoTerminalLCCLine $(get_name(lcc)) has no power_transfer_setpoint"
    @test_throws lcc_message PF.hvdc_injections_natural_units(lcc, 100.0)
    @test_throws ArgumentError PF.hvdc_injections_natural_units(lcc, 100.0)
    # POWER mode schedules the line from the setpoint in both formulations.
    for pf in (ACPowerFlow(), DCPowerFlow())
        @test_throws lcc_message PowerFlowData(pf, sys)
        @test_throws ArgumentError PowerFlowData(pf, sys)
    end
    set_control_mode!(lcc, PSY.LCCControlMode.CURRENT)
    # The fixed-injection helpers read the power setpoint in every control mode.
    @test_throws lcc_message PF.hvdc_injections_natural_units(lcc, 100.0)
    set_current_transfer_setpoint!(lcc, nothing)
    @test_throws "TwoTerminalLCCLine $(get_name(lcc)) has no current_transfer_setpoint" PowerFlowData(
        DCPowerFlow(), sys)
    @test_throws ArgumentError PowerFlowData(DCPowerFlow(), sys)

    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 1.0, 0.0)
    _add_simple_load!(sys, b2, 0.3, 0.1)
    _add_simple_line!(sys, b1, b2, 0.01, 0.05, 0.02)
    vsc = _add_simple_vsc!(sys, b1, b2)
    set_dc_power_setpoint_from!(vsc, nothing)
    set_dc_power_setpoint_to!(vsc, nothing)
    @test_throws "TwoTerminalVSCLine $(get_name(vsc)) has neither dc_power_setpoint_from " *
                 "nor dc_power_setpoint_to" PowerFlowData(DCPowerFlow(), sys)
    @test_throws ArgumentError PowerFlowData(DCPowerFlow(), sys)
end

@testset "Test AC on generic HVDC" begin
    sys = build_system(MatpowerTestSystems, "matpower_case5_dc_sys")

    pf = ACPowerFlow{TrustRegionACPowerFlow}(; correct_bustypes = true)
    data = PF.PowerFlowData(pf, sys)
    solve_power_flow!(data)
    @test all(data.converged)
end

@testset "Test DC on generic HVDC" begin
    for DC_type in (PF.DCPowerFlow, PF.PTDFDCPowerFlow, PF.vPTDFDCPowerFlow)
        sys = build_system(MatpowerTestSystems, "matpower_case5_dc_sys")

        pf = DC_type()
        data = PF.PowerFlowData(pf, sys)
        solve_power_flow!(data)
        @test all(data.converged)
    end
end

function add_component_with_power!(sys::PSY.System, bus::PSY.ACBus, P::Float64)
    if P == 0.0
        println(
            "Skipping addition of component with zero power at bus $(PSY.get_number(bus))",
        )
        return
    elseif P > 0
        gen = ThermalStandard(;
            name = "gen_$(PSY.get_number(bus))_thermal_hvdc_$P",
            available = true,
            status = OperationalStates.ONLINE,
            bus = bus,
            active_power_setpoint = P, # TODO check units
            reactive_power_setpoint = 0.0,
            # rest shouldn't actually matter for our test.
            rating = 1.0,
            active_power_limits = (min = 0, max = P),
            reactive_power_limits = (min = -1, max = 1),
            ramp_limits = nothing,
            operation_cost = ThermalGenerationCost(nothing),
            base_power = 100.0,
            time_limits = nothing,
            prime_mover_type = PrimeMovers.OT,
            fuel = ThermalFuels.OTHER,
            services = Device[],
            dynamic_injector = nothing,
            ext = Dict{String, Any}(), input_basis = u"CU",
        )
        add_component!(sys, gen)
        @assert get_active_power_setpoint(gen, u"SU") == P
    else
        load = PowerLoad(;
            name = "load_$(PSY.get_number(bus))_hvdc_$(-P)",
            available = true,
            bus = bus,
            active_power = -P, # Per-unitized by device base_power
            reactive_power = 0.0, # Per-unitized by device base_power
            base_power = 100.0, # MVA
            max_active_power = -P,
            max_reactive_power = 0.0, input_basis = u"CU",
        )
        add_component!(sys, load)
        @assert get_active_power(load, u"SU") == -P
    end
end

function replace_generic_hvdcs!(sys)
    for hvdc in get_components(PSY.TwoTerminalGenericHVDCLine, sys)
        if PSY.get_active_power_setpoint(hvdc, u"SU") == 0.0
            set_active_power_setpoint!(hvdc, 0.1 * u"SU")
        end
        (P_from, P_to) =
            PF.hvdc_injections_natural_units(hvdc, PSY.get_base_power(sys, u"NU"))
        P_from /= PSY.get_base_power(sys, u"NU")
        P_to /= PSY.get_base_power(sys, u"NU")
        arc = get_arc(hvdc)
        bus_from = arc.from
        bus_to = arc.to
        add_component_with_power!(sys, bus_from, P_from)
        add_component_with_power!(sys, bus_to, P_to)
        remove_component!(sys, hvdc)
    end
    return sys
end

function test_generic_hvdc_on_big_system(pf_type::Type{<:PF.PowerFlowEvaluationModel})
    sys_original = build_system(PSISystems, "HVDC_TWO_RTO_RTS_1Hr_sys")

    for hvdc in get_components(PSY.TwoTerminalGenericHVDCLine, sys_original)
        set_active_power_setpoint!(hvdc, 0.1 * u"SU")
    end

    pf = pf_type(; correct_bustypes = true)
    data_original = PF.PowerFlowData(pf, sys_original)
    solve_power_flow!(data_original)
    ref_bus_inds = findall(data_original.bus_type .== (PSY.ACBusTypes.REF,))
    @test all(data_original.bus_angles[ref_bus_inds] .== 0.0)

    sys_modified = deepcopy(sys_original)
    replace_generic_hvdcs!(sys_modified)

    data_modified = PF.PowerFlowData(pf, sys_modified)
    solve_power_flow!(data_modified)

    # verify assumptions
    @assert !isempty(get_components(PSY.TwoTerminalGenericHVDCLine, sys_original))
    @assert isempty(get_components(PSY.TwoTerminalGenericHVDCLine, sys_modified))
    # arc axes aren't the same: the HVDC arcs must somehow change control flow in PNM.
    # @assert all(PF.get_arc_axis(data_original) .== PF.get_arc_axis(data_modified))
    @assert all(PF.get_bus_axis(data_original) .== PF.get_bus_axis(data_modified))

    @test all(
        abs.(
            data_original.power_network_matrix.data .-
            data_modified.power_network_matrix.data
        ) .< TIGHT_TOLERANCE,
    )
    if pf_type() isa PF.AbstractDCPowerFlow
        # for AC, aux network matrix defaults to nothing.
        @test all(
            abs.(
                data_original.aux_network_matrix.data .-
                data_modified.aux_network_matrix.data
            ) .< TIGHT_TOLERANCE,
        )
        # no need to check arc flows: since angles and aux matrices match, flows match.
        # check that the b in our Ax = b is the same
        rhs_original = (
            data_original.bus_active_power_injections .-
            data_original.bus_active_power_withdrawals .+
            PF.get_bus_generic_hvdc_power(data_original)
        )
        rhs_modified = (
            data_modified.bus_active_power_injections .-
            data_modified.bus_active_power_withdrawals
        )
        @test all(abs.(rhs_original - rhs_modified) .< TIGHT_TOLERANCE)
    end

    for fieldname in (:bus_angles, :bus_magnitude)
        @test all(
            abs.(
                getfield(data_original, fieldname) .-
                getfield(data_modified, fieldname)
            ) .< TIGHT_TOLERANCE,
        )
    end

    for fieldname in (:arc_active_power_flow_from_to, :arc_active_power_flow_to_from,
        :arc_reactive_power_flow_from_to, :arc_reactive_power_flow_to_from)
        for (original_arc_ind, arc) in enumerate(PF.get_arc_axis(data_original))
            modified_arc_ind = PF.get_arc_lookup(data_modified)[arc]
            @test isapprox(
                getfield(data_original, fieldname)[original_arc_ind],
                getfield(data_modified, fieldname)[modified_arc_ind],
                atol = TIGHT_TOLERANCE,
            )
        end
    end
end

# take a big system with a generic HVDC, replace its injections/withdrawals with
# generators, and verify that a power flow converges to the same solution
@testset "Test Generic HVDC on big network: AC power flow" begin
    test_generic_hvdc_on_big_system(PF.ACPowerFlow)
end

@testset "Test Generic HVDC on big network: DC power flow" begin
    test_generic_hvdc_on_big_system(PF.DCPowerFlow)
end

@testset "Test AC power flow with multiple LCC lines" begin
    # This test covers the bug fix for LCC matrix indexing in solve_ac_powerflow.jl
    # where [time_step, i] was incorrectly used instead of [i, time_step]
    # The bug only manifested when there were multiple LCC lines.
    raw_path = joinpath(TEST_DATA_DIR, "case5_2_lcc.raw")
    sys = system_from_openapi(PFP.PowerModelsData(raw_path); runchecks = false)

    # Verify we have multiple LCC lines
    lcc_components = collect(get_components(TwoTerminalLCCLine, sys))
    @test length(lcc_components) == 2

    # Run AC power flow
    pf_results = solve_power_flow(ACPowerFlow(), sys)
    @test !ismissing(pf_results)

    # Verify results structure
    @test haskey(pf_results, "bus_results")
    @test haskey(pf_results, "flow_results")
    @test haskey(pf_results, "lcc_results")

    # Verify LCC results have correct number of rows
    lcc_results = pf_results["lcc_results"]
    @test nrow(lcc_results) == 2

    # Verify all buses have valid voltage magnitudes
    bus_results = pf_results["bus_results"]
    @test all(bus_results.Vm .> 0.9)
    @test all(bus_results.Vm .< 1.1)
end

@testset "Test DC LCC arc flow sign (rectifier/inverter, with loss)" begin
    # 30 MW scheduled through R = 0.05 pu, with the inverter voltage at 1 pu. A positive setpoint
    # is the rectifier's power, so i_dc solves R·i² + i = 0.3. A negative one is the inverter's,
    # so i_dc = 0.3. The far end differs by R·i².
    r = 0.05
    i_dc = (-1.0 + sqrt(1.0 + 4.0 * r * 0.3)) / (2.0 * r)
    loss = r * i_dc^2
    loss_inverter = r * 0.3^2
    for DC_type in (PF.DCPowerFlow, PF.PTDFDCPowerFlow, PF.vPTDFDCPowerFlow)
        @testset "DC Solver: $(DC_type)" begin
            for (setpoint, P_from_to, P_to_from) in
                ((0.3, 0.3, -(0.3 - loss)), (-0.3, 0.3 + loss_inverter, -0.3))
                sys, lcc = simple_lcc_system()
                # `r` is per unit; PowerSystems stores the LCC resistance in ohms.
                set_r!(
                    lcc,
                    r * PSY.get_scheduled_dc_voltage(lcc)^2 / get_base_power(sys, u"NU"),
                )
                set_power_transfer_setpoint!(lcc, setpoint * u"SU")
                pf = DC_type(; correct_bustypes = true)
                data = PowerFlowData(pf, sys)
                @test isapprox(data.lcc.arc_active_power_flow_from_to[1, 1], P_from_to)
                @test isapprox(data.lcc.arc_active_power_flow_to_from[1, 1], P_to_from)
                bus_lookup = PF.get_bus_lookup(data)
                lcc_vsc_power = PF.get_bus_lcc_vsc_power(data)
                @test isapprox(lcc_vsc_power[bus_lookup[2], 1], -P_from_to)
                @test isapprox(lcc_vsc_power[bus_lookup[3], 1], -P_to_from)

                results = solve_power_flow(pf, sys, PF.FlowReporting.ARC_FLOWS)
                lcc_df = results["1"]["lcc_results"]
                @test isapprox(lcc_df[1, :P_from_to], 100.0 * P_from_to; atol = 1e-6)
                @test isapprox(lcc_df[1, :P_to_from], 100.0 * P_to_from; atol = 1e-6)
            end
        end
    end
end

@testset "AC solve refuses fixed LCC and VSC power" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14_hvdc_lcc"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test all(iszero, PF.get_bus_lcc_vsc_power(data))
    PF.get_bus_lcc_vsc_power(data)[PF.get_bus_lookup(data)[2], 1] = -0.5
    @test_throws r"bus 2 .*must be zero" solve_power_flow!(data)
    @test !any(PF.get_converged(data))
end

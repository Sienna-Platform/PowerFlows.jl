@testset "PowerFlowData" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    @test PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; correct_bustypes = true),
        sys,
    ) isa PF.ACPowerFlowData
    @test PowerFlowData(DCPowerFlow(; correct_bustypes = true), sys) isa PF.ABAPowerFlowData
    @test PowerFlowData(PTDFDCPowerFlow(; correct_bustypes = true), sys) isa
          PF.PTDFPowerFlowData
    @test PowerFlowData(vPTDFDCPowerFlow(; correct_bustypes = true), sys) isa
          PF.vPTDFPowerFlowData
end

# Islands come from the Ybus the build already made; only a reduction rebuilds one from `sys`.
@testset "PowerFlowData finds islands on its own Ybus" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.02)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.REF, 230, 1.06)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230)
    _add_simple_line!(sys, b1, b2, 1e-3, 1e-2)
    _add_simple_line!(sys, b3, b4, 1e-3, 1e-2)
    _add_simple_source!(sys, b1)
    _add_simple_source!(sys, b3)
    _add_simple_load!(sys, b2, 10.0, 2.0)
    _add_simple_load!(sys, b4, 10.0, 2.0)
    @test PF._subnetworks(ACPowerFlow(), sys, PNM.Ybus(sys)) == PNM.find_subnetworks(sys)
    # `PNM.find_subnetworks(sys)` logs this from the second Ybus it builds.
    function build_logs(pf, sys = sys)
        logger = Test.TestLogger(; min_level = Logging.Info)
        data = with_logger(() -> PowerFlowData(pf, sys), logger)
        second_ybus =
            any(r -> occursin("Validating connectivity", string(r.message)), logger.logs)
        return data, second_ybus
    end
    for pf in (ACPowerFlow(), DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data, second_ybus = build_logs(pf)
        @test !second_ybus
        lookup = PF.get_bus_lookup(data)
        @test data.bus_type[lookup[1], 1] == ACBusTypes.REF
        @test data.bus_type[lookup[3], 1] == ACBusTypes.REF
    end
    sys14 = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    radial = DCPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    @test last(build_logs(radial, sys14))
end

@testset "PowerFlowData multiperiod" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    time_steps = 24
    @test PowerFlowData(
        DCPowerFlow(; time_steps = time_steps, correct_bustypes = true),
        sys,
    ) isa PF.ABAPowerFlowData
    @test PowerFlowData(
        PTDFDCPowerFlow(; time_steps = time_steps, correct_bustypes = true),
        sys,
    ) isa
          PF.PTDFPowerFlowData
    @test PowerFlowData(
        vPTDFDCPowerFlow(; time_steps = time_steps, correct_bustypes = true),
        sys,
    ) isa
          PF.vPTDFPowerFlowData
end

@testset "System <-> PowerFlowData round trip" begin
    # TODO currently only tested with ACPowerFlow
    # TODO test that update_system! errors if the PowerFlowData doesn't correspond to the system
    # A KLU factor holds pointers, which differ between two equal builds.
    same_data(x, y) = IS.compare_values(
        power_flow_match_fn, x, y; exclude = Set([:dc_start_factor]))
    for ACSolver in AC_SOLVERS_TO_TEST
        @testset "AC Solver: $(ACSolver)" begin
            # The rooftop PV units (`RenewableNonDispatch`) have no Q setpoint, so they
            # regulate with unbounded reactive limits; `update_system!` must keep them so.
            sys_original = deepcopy(build_system(PSISystems, "RTS_GMLC_DA_sys"))
            @test any(
                !PF._has_reactive_setpoint(d) for
                d in get_available_components(RenewableNonDispatch, sys_original)
            )
            data_original =
                PowerFlowData(
                    ACPowerFlow{ACSolver}(; correct_bustypes = true),
                    sys_original,
                )

            sys_modified = deepcopy(sys_original)
            modify_rts_system!(sys_modified)
            data_modified =
                PowerFlowData(
                    ACPowerFlow{ACSolver}(; correct_bustypes = true),
                    sys_original,
                )
            modify_rts_power_flow!(data_modified)

            # update_system! with unmodified PowerFlowData should result in system that yields unmodified PowerFlowData
            # (NOTE does NOT necessarily yield original system due to power redistribution)
            sys_null_updated = deepcopy(sys_original)
            PF.update_system!(sys_null_updated, data_original)
            data_null_updated =
                PowerFlowData(
                    ACPowerFlow{ACSolver}(; correct_bustypes = true),
                    sys_null_updated,
                )
            @test same_data(data_null_updated, data_original)

            # Modified versions should not be the same as unmodified versions
            @test !@test_logs((:error, r"values do not match"),
                match_mode = :any, min_level = Logging.Error,
                same_data(data_original, data_modified))
            @test !@test_logs((:error, r"values do not match"),
                match_mode = :any, min_level = Logging.Error,
                IS.compare_values(power_flow_match_fn, sys_original, sys_modified))

            # Constructing PowerFlowData from modified system should result in data_modified
            @test same_data(
                PowerFlowData(
                    ACPowerFlow{ACSolver}(; correct_bustypes = true),
                    sys_modified,
                ),
                data_modified)

            # The big one: update_system! with modified PowerFlowData should result in sys_modified,
            # modulo information that is inherently lost in the PowerFlowData representation
            sys_modify_updated = deepcopy(sys_original)
            PF.update_system!(sys_modify_updated, data_modified)
            sys_mod_redist = deepcopy(sys_modified)
            PF.update_system!(
                sys_mod_redist,
                PowerFlowData(
                    ACPowerFlow{ACSolver}(; correct_bustypes = true),
                    sys_mod_redist,
                ),
            )
            @test IS.compare_values(power_flow_match_fn, sys_modify_updated, sys_mod_redist)
        end
    end
end

"""Helper function that sets availability of all sources at a given bus."""
function set_availability_at_bus(
    sys::PSY.System,
    bus::PSY.ACBus,
    availability::Bool,
)
    set_available!.(
        PSY.get_components(
            d -> !isa(d, PSY.ElectricLoad) && get_number(get_bus(d)) == get_number(bus),
            PSY.StaticInjection,
            sys,
        ),
        (availability,),
    )
end

@testset "update_system! on a solved system keeps the voltage regulation of every device" begin
    sys = deepcopy(build_system(PSISystems, "RTS_GMLC_DA_sys"))
    # Wind and utility PV units without a Q setpoint and with Q limits (0, 0) regulate.
    @test !isempty(
        get_available_components(
            d -> !PF._has_reactive_setpoint(d),
            RenewableDispatch,
            sys,
        ),
    )
    devices = get_available_components(PF._injects_reactive_power, StaticInjection, sys)
    regulates = Dict((typeof(d), get_name(d)) => PF._regulates_voltage(d) for d in devices)
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true), sys)
    @test solve_power_flow!(data)
    PF.update_system!(sys, data)
    changed = [
        key for (key, before) in regulates if
        PF._regulates_voltage(get_component(first(key), sys, last(key))) != before
    ]
    @test isempty(changed)
end

@testset "test correct_bustypes" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    buses = collect(PSY.get_components(PSY.ACBus, sys))
    # prevent against unknowningly having a PV bus with no available generators.
    for g in get_components(PSY.Generator, sys)
        set_available!(g, true)
    end
    first_pv = findfirst(bus -> PSY.get_bustype(bus) == PSY.ACBusTypes.PV, buses)
    pv_bus = buses[first_pv]
    set_availability_at_bus(sys, pv_bus, false)

    data_fixed = PF.PowerFlowData(PF.ACPowerFlow(; correct_bustypes = true), sys)
    pv_bus_row_fixed = PF.get_bus_lookup(data_fixed)[PSY.get_number(pv_bus)]
    # bus type in power flow data struct changes, but bus type in system shouldn't change.
    @test PF.get_bus_type(data_fixed)[pv_bus_row_fixed, 1] == PSY.ACBusTypes.PQ
    @test PSY.get_bustype(pv_bus) == PSY.ACBusTypes.PV

    for bus in buses
        if get_number(bus) != get_number(pv_bus)
            @test get_bustype(bus) == PF.get_bus_type(data_fixed)[
                PF.get_bus_lookup(data_fixed)[get_number(bus)],
                1,
            ]
        end
    end
end

@testset "clear_injection_data! resets NaN columns to the build start" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true, time_steps = 2), sys)
    build_magnitude = copy(data.bus_magnitude[:, 1])
    @test any(!=(1.0), build_magnitude)
    # Seed column 1 with NaNs, leave column 2 untouched.
    orig_angles_2 = copy(data.bus_angles[:, 2])
    orig_mag_2 = copy(data.bus_magnitude[:, 2])
    data.bus_angles[:, 1] .= NaN
    data.bus_magnitude[:, 1] .= NaN
    PF.clear_injection_data!(data)
    # NaN column reset to the start of the build: angle 0 and the build magnitudes.
    @test all(data.bus_angles[:, 1] .== 0.0)
    @test data.bus_magnitude[:, 1] == build_magnitude
    # Non-NaN column unchanged.
    @test data.bus_angles[:, 2] == orig_angles_2
    @test data.bus_magnitude[:, 2] == orig_mag_2
end

@testset "Wrong bus type" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    buses = collect(PSY.get_components(PSY.ACBus, sys))
    first_pv = findfirst(bus -> PSY.get_bustype(bus) == PSY.ACBusTypes.PV, buses)
    pv_bus = buses[first_pv]
    set_availability_at_bus(sys, pv_bus, true)
    @assert PSY.get_bustype(pv_bus) == PSY.ACBusTypes.PV
    # PV with no available generators => AC power flow errors.
    set_availability_at_bus(sys, pv_bus, false)
    @assert PSY.get_bustype(pv_bus) == PSY.ACBusTypes.PV
    @test_throws ArgumentError PF.PowerFlowData(
        PF.ACPowerFlow{NewtonRaphsonACPowerFlow}(),
        sys,
    )
    @assert PSY.get_bustype(pv_bus) == PSY.ACBusTypes.PV
    # on the other hand, DC power flow is fine: PV vs PQ doesn't matter.
    solve_power_flow(PF.DCPowerFlow(), sys, PF.FlowReporting.ARC_FLOWS)
    # No available generators at REF bus does error for DC power flow.
    ref_bus = findfirst(bus -> PSY.get_bustype(bus) == PSY.ACBusTypes.REF, buses)
    ref_bus = buses[ref_bus]
    set_availability_at_bus(sys, ref_bus, false)
    @test_throws ArgumentError PF.PowerFlowData(
        PF.DCPowerFlow(),
        sys,
    )
    set_availability_at_bus(sys, ref_bus, true)
    # change it to PQ: should work now.
    set_bustype!(pv_bus, PSY.ACBusTypes.PQ)
    @test PF.PowerFlowData(PF.ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys) isa Any
end

# REF 1 ── line ── PV 2 (generator) ── line ── PV 3 (no source) ── load. The 2-3 line has no
# impedance, so the reduction merges bus 3 into bus 2.
function _pv_without_source_system(; zero_impedance::Bool = true)
    sys = PSY.System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230.0, 1.0)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.PV, 230.0, 1.0)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PV, 230.0, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_simple_load!(sys, b3, 15.0, 6.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.10, 0.05)
    z = 0.0
    if !zero_impedance
        z = 0.1
    end
    _add_simple_line!(sys, b2, b3, z, z, 0.0)
    return sys
end

@testset "a PV bus without a source throws unless the zero-impedance merge reaches a source" begin
    data = PF.PowerFlowData(ACPowerFlow(), _pv_without_source_system())
    @test data.bus_type[:, 1] == [PSY.ACBusTypes.REF, PSY.ACBusTypes.PV]
    @test_throws ArgumentError PF.PowerFlowData(
        ACPowerFlow(), _pv_without_source_system(; zero_impedance = false))
end

@testset "ACPowerFlow alias resolves to ACPolarPowerFlow" begin
    @test PF.ACPowerFlow === PF.ACPolarPowerFlow
    @test PF.ACPolarPowerFlow <: PF.AbstractACPowerFlow
    @test PF.AbstractACPowerFlow <: PF.PowerFlowEvaluationModel
    pf = ACPowerFlow{NewtonRaphsonACPowerFlow}()
    @test pf isa PF.ACPolarPowerFlow{NewtonRaphsonACPowerFlow}
    @test ACPowerFlow() isa PF.ACPolarPowerFlow{NewtonRaphsonACPowerFlow}
end

@testset "ACRectangularPowerFlow type" begin
    pf = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}()
    @test pf isa PF.AbstractACPowerFlow
    @test ACRectangularPowerFlow() isa
          PF.ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}
    @test ACRectangularPowerFlow{TrustRegionACPowerFlow}() isa
          PF.ACRectangularPowerFlow
    # Solver rejection and removed-field behavior are covered by
    # "Rectangular CI Power Flow: unsupported config rejected".
end

@testset "Rectangular getters return safe defaults" begin
    r = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}()
    @test PF.get_calculate_loss_factors(r) === false
    @test PF.get_calculate_voltage_stability_factors(r) === false
    @test PF.get_slack_participation_factors(r) === nothing
    @test PF.get_time_steps(r) == 1
    @test PF.get_dc_warm_start(r) === true
    p = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        calculate_loss_factors = true)
    @test PF.get_calculate_loss_factors(p) === true
end

@testset "PowerFlowData: bus_voltage_setpoint equals the initial PV magnitude" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    for pf in (
        ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(),
        ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(),
        ACMixedPowerFlow{NewtonRaphsonACPowerFlow}(),
    )
        data = PowerFlowData(pf, sys)
        vset = PF.get_bus_voltage_setpoint(data)
        @test size(vset) == size(PF.get_bus_magnitude(data))
        @test vset == PF.get_bus_magnitude(data)
    end
end

# A generator-free PV bus is classified by what its voltage regulating devices are set to do.
function _shunt_only_pv_system(; band, mode)
    sys = PSY.System(100.0)
    mk_bus(num, name, bt, vm) = PSY.ACBus(;
        input_basis = u"CU", number = num, name = name, available = true,
        bustype = bt, voltage_setpoint = vm,
        voltage_limits = (min = 0.5, max = 1.5), base_voltage = 230.0,
    )
    b1 = mk_bus(1, "b1", PSY.ACBusTypes.REF, 1.0)
    b2 = mk_bus(2, "b2", PSY.ACBusTypes.PV, 1.02)
    PSY.add_component!(sys, b1)
    PSY.add_component!(sys, b2)
    PSY.add_component!(
        sys,
        PSY.Source(;
            input_basis = u"CU", name = "s1", available = true, bus = b1,
            active_power_setpoint = 0.0, reactive_power_setpoint = 0.0,
            R_th = 0.0, X_th = 1e-5,
        ),
    )
    PSY.add_component!(
        sys,
        PSY.Line(;
            input_basis = u"CU", name = "l12", available = true,
            arc = PSY.Arc(; from = b1, to = b2), r = 0.01, x = 0.10,
            b = (from = 0.0, to = 0.0), rating = 10.0,
            angle_limits = (min = -1.5, max = 1.5),
        ),
    )
    PSY.add_component!(
        sys,
        PSY.PowerLoad(;
            input_basis = u"CU", name = "ld2", available = true, bus = b2,
            active_power = 0.5, reactive_power = 0.3, base_power = 100.0,
            max_active_power = 10.0, max_reactive_power = 10.0,
        ),
    )
    PSY.add_component!(
        sys,
        PSY.SwitchedAdmittance(;
            name = "sa2", available = true, bus = b2,
            number_engaged = [1], number_of_steps = [4],
            Y_increase = [0.0 + 0.05im], voltage_limits = band, control_mode = mode,
        ),
    )
    return sys
end

@testset "bus type of a generator-free PV bus follows its voltage regulator" begin
    DV = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE
    band_ok = (min = 1.0, max = 1.04)
    pf_on = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl())

    sys = _shunt_only_pv_system(; band = band_ok, mode = DV)
    data = @test_logs (:info,) match_mode = :any PF.PowerFlowData(pf_on, sys)
    ix2 = PF.get_bus_lookup(data)[2]
    @test data.bus_type[ix2, 1] == PSY.ACBusTypes.PQ
    # The shunt saturates below the band, and the solve says so.
    @test @test_logs (:warn, r"cannot reach band: sa2") match_mode = :any PF.solve_power_flow!(
        data,
    )
    @test iszero(data.bus_reactive_power_injections[ix2, 1])

    # A remote regulated bus that is the shunt's own bus is local regulation.
    sys_self = _shunt_only_pv_system(; band = band_ok, mode = DV)
    PSY.set_remote_regulated_bus!(
        PSY.get_component(PSY.SwitchedAdmittance, sys_self, "sa2"),
        PSY.get_component(PSY.ACBus, sys_self, "b2"),
    )
    data_self = PF.PowerFlowData(pf_on, sys_self)
    @test data_self.bus_type[PF.get_bus_lookup(data_self)[2], 1] == PSY.ACBusTypes.PQ

    sys_fixed = _shunt_only_pv_system(;
        band = nothing, mode = PSY.SwitchedAdmittanceControlMode.FIXED,
    )
    @test_throws ArgumentError PF.PowerFlowData(pf_on, sys_fixed)
    # device control off
    @test_throws "no enabled voltage control device. Switched shunt(s) sa2 regulate only when device_control is not LockedControl()" PF.PowerFlowData(
        PF.ACPolarPowerFlow(), sys,
    )
    # band excludes the bus setpoint 1.02
    sys_band = _shunt_only_pv_system(; band = (min = 1.03, max = 1.05), mode = DV)
    @test_throws ArgumentError PF.PowerFlowData(pf_on, sys_band)
    @test_throws r"voltage band.*1\.02" PF.PowerFlowData(pf_on, sys_band)

    # a shunt on a PQ bus raises no "Active generators found" warning
    sys_pq = _shunt_only_pv_system(; band = band_ok, mode = DV)
    PSY.set_bustype!(PSY.get_component(PSY.ACBus, sys_pq, "b2"), PSY.ACBusTypes.PQ)
    logs, _ = Test.collect_test_logs() do
        PF.PowerFlowData(pf_on, sys_pq)
    end
    @test !any(l -> occursin("Active generators found", l.message), logs)
end

@testset "a regulated generator-free PV bus merged with a sourced bus stays PV" begin
    DV = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE
    pf_on = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    sys = _shunt_only_pv_system(; band = (min = 1.0, max = 1.04), mode = DV)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230.0, 1.0)
    _add_simple_thermal_standard!(sys, b3, 0.3, 0.0)
    _add_simple_line!(sys, PSY.get_component(PSY.ACBus, sys, "b2"), b3, 0.0, 0.0, 0.0)
    data = PF.PowerFlowData(pf_on, sys)
    reduction = PF.get_network_reduction_data(data)
    @test PNM.get_mapped_bus_number(reduction, 2) == PNM.get_mapped_bus_number(reduction, 3)
    ix = PF.get_bus_lookup(data)[PNM.get_mapped_bus_number(reduction, 2)]
    @test data.bus_type[ix, 1] == PSY.ACBusTypes.PV
end

@testset "an enrollment-rejected regulator does not hold a generator-free PV bus" begin
    DV = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE
    pf_on = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl())
    pf_nc = PF.ACPolarPowerFlow(; device_control = PF.DiscreteControl(),
        correct_bustypes = false)
    band_ok = (min = 1.0, max = 1.04)

    # _validate_shunt rejects a susceptance range that excludes 0.0.
    sys = _shunt_only_pv_system(; band = band_ok, mode = DV)
    sa = PSY.get_component(PSY.SwitchedAdmittance, sys, "sa2")
    PSY.set_Y_increase!(sa, [0.0 + 0.1im])
    PSY.set_number_of_steps!(sa, [0])
    @test_throws ArgumentError PF.PowerFlowData(pf_nc, sys)

    # _validate_vset rejects an implausible setpoint.
    sys_v = _shunt_only_pv_system(; band = (min = 2.0, max = 2.1), mode = DV)
    PSY.set_voltage_setpoint!(PSY.get_component(PSY.ACBus, sys_v, "b2"), 2.05)
    @test_throws ArgumentError PF.PowerFlowData(pf_nc, sys_v)

    # A FACTS device with no reactive capacity is not enrolled.
    sys_f = _shunt_only_pv_system(; band = nothing,
        mode = PSY.SwitchedAdmittanceControlMode.FIXED)
    PSY.add_component!(
        sys_f,
        PSY.FACTSControlDevice(;
            name = "f2", available = true,
            bus = PSY.get_component(PSY.ACBus, sys_f, "b2"),
            control_mode = PSY.FACTSOperationModes.NML,
            max_shunt_current = 0.0, max_reactive_power = 0.0,
            input_basis = u"CU",
        ),
    )
    @test_throws ArgumentError PF.PowerFlowData(pf_nc, sys_f)

    # No ControlledDeviceSet: no regulator will run.
    sys_n = _shunt_only_pv_system(; band = band_ok, mode = DV)
    @test_throws ArgumentError PF.make_and_initialize_power_flow_data(
        pf_nc, sys_n, PNM.Ybus(sys_n; make_arc_admittance_matrices = true), nothing;
        controlled_devices = nothing,
    )
end

function _c_sys14_with_facts(bus_number::Int = 13)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    PSY.set_voltage_setpoint!(PSY.get_bus(sys, bus_number), 1.0)
    facts = PSY.FACTSControlDevice(;
        name = "facts_$(bus_number)",
        available = true,
        bus = PSY.get_bus(sys, bus_number),
        control_mode = PSY.FACTSOperationModes.NML,
        input_basis = u"CU",
    )
    PSY.add_component!(sys, facts)
    return sys
end

_facts_q_diff(data, data0, ix) = (
    data.bus_reactive_power_injections[ix, 1] - data0.bus_reactive_power_injections[ix, 1],
    data.bus_reactive_power_withdrawals[ix, 1] -
    data0.bus_reactive_power_withdrawals[ix, 1],
)

# The FACTSControlDevice has no reactive power field, so the System gives a locked FACTS no Q.
@testset "locked FACTS adds no reactive power from the System" begin
    sys0 = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    sys = _c_sys14_with_facts()
    data0 = PowerFlowData(ACPowerFlow(), sys0)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = PF.get_bus_lookup(data)[13]
    @test all(_facts_q_diff(data, data0, ix) .≈ 0.0)

    # DiscreteControl: the control set owns the FACTS.
    data_dc = PowerFlowData(ACPowerFlow(; device_control = DiscreteControl()), sys)
    @test all(_facts_q_diff(data_dc, data0, ix) .≈ 0.0)

    # A FACTS in the device set given to the constructor is not counted again under LockedControl.
    set = PF.get_controlled_devices(data_dc)
    @test !isnothing(set)
    data_set = PF.make_and_initialize_power_flow_data(
        ACPowerFlow(),
        sys,
        PNM.Ybus(sys; make_arc_admittance_matrices = true),
        nothing;
        controlled_devices = set,
    )
    @test all(_facts_q_diff(data_set, data0, ix) .≈ 0.0)

    # The update path adds a given locked Q as a negative withdrawal, never as generator Q.
    PF.clear_injection_data!(data)
    PF.add_reactive_power!(
        data,
        PSY.get_component(PSY.FACTSControlDevice, sys, "facts_13"),
        [0.5],
    )
    @test data.bus_reactive_power_withdrawals[ix, 1] ≈ -0.5 atol = 1e-12
    @test iszero(data.bus_reactive_power_injections[ix, 1])
end

@testset "locked FACTS that is out of service adds no withdrawal" begin
    sys0 = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    sys = _c_sys14_with_facts()
    facts = PSY.get_component(PSY.FACTSControlDevice, sys, "facts_13")
    PSY.set_control_mode!(facts, PSY.FACTSOperationModes.OOS)
    data0 = PowerFlowData(ACPowerFlow(), sys0)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = PF.get_bus_lookup(data)[13]
    @test all(_facts_q_diff(data, data0, ix) .≈ 0.0)
    PF.clear_injection_data!(data)
    PF.add_reactive_power!(data, facts, [0.5])
    @test iszero(data.bus_reactive_power_withdrawals[ix, 1])
end

@testset "solve counters: per-step accessors and the old names" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow(; correct_bustypes = true, time_steps = 2), sys)
    @test solve_power_flow!(data; time_steps = [1, 2])
    total = PF.get_numeric_refactor_count(data)
    @test total > 0
    @test total ==
          PF.get_numeric_refactor_count(data, 1) + PF.get_numeric_refactor_count(data, 2)
    n2 = PF.get_numeric_refactor_count(data, 2)
    @test solve_power_flow!(data; time_steps = [1])
    @test PF.get_numeric_refactor_count(data, 2) == n2
    for name in (
        :inner_solve,
        :symbolic_factor,
        :numeric_refactor,
        :sensitivity_refactor,
        :sensitivity_solve,
        :repivot,
    )
        @test !isdefined(PF, Symbol("get_control_", name, "_count"))
        @test isdefined(PF, Symbol("get_", name, "_count"))
    end
end

@testset "a shunt beside a source that does not regulate leaves the PV bus PQ" begin
    band = (min = 1.0, max = 1.04)
    mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE
    for device_control in (PF.DiscreteControl(), PF.LockedControl())
        sys = _shunt_only_pv_system(; band = band, mode = mode)
        gen = _add_simple_thermal_standard!(sys, get_bus(sys, 2), 0.1, 0.0)
        _fix_reactive_power!(gen, 0.05)
        pf = PF.ACPolarPowerFlow(; device_control = device_control)
        data =
            @test_logs (:warn, r"treats it as PQ: bus b2") match_mode = :any PF.PowerFlowData(
                pf, sys)
        row = PF.get_bus_lookup(data)[2]
        @test data.bus_type[row, 1] == PSY.ACBusTypes.PQ
        @test isempty(data.unscheduled_buses)
        @test isapprox(data.bus_reactive_power_injections[row, 1], 0.05; atol = 1e-12)
        @test PF.solve_power_flow!(data)
    end
end

@testset "AC data infers to one concrete type" begin
    polar = (
        NewtonRaphsonACPowerFlow,
        TrustRegionACPowerFlow,
        LevenbergMarquardtACPowerFlow,
        RobustHomotopyPowerFlow,
        GradientDescentACPowerFlow,
        PF.GeneralizedAdmittanceACPowerFlow,
        PF.FastDecoupledACPowerFlow,
    )
    nonpolar = (
        NewtonRaphsonACPowerFlow,
        TrustRegionACPowerFlow,
        LevenbergMarquardtACPowerFlow,
        PF.FastDecoupledFixed,
    )
    pfs = [
        [ACPolarPowerFlow{S}() for S in polar]
        [ACRectangularPowerFlow{S}() for S in nonpolar]
        [PF.ACMixedPowerFlow{S}() for S in nonpolar]
    ]
    for pf in pfs
        T = only(Base.return_types(PowerFlowData, (typeof(pf), PSY.System)))
        @test isconcretetype(T)
        @test T <: PF.ACPowerFlowData
    end
end

# Each island is one bus, so the ABA matrix is empty and has no factor.
@testset "AC solve of a network of one-bus islands" begin
    sys = System(100.0)
    for i in 1:2
        bus = _add_simple_bus!(sys, i, ACBusTypes.REF, 230, 1.0)
        _add_simple_source!(sys, bus)
        _add_simple_load!(sys, bus, 10.0, 5.0)
    end
    for dc_warm_start in (true, false)
        data = PowerFlowData(ACPowerFlow(; dc_warm_start = dc_warm_start), sys)
        @test isnothing(data.dc_start_factor)
        @test PF.solve_power_flow!(data)
    end
end

# A heavy load makes the solve fail. The retry after `clear_injection_data!` must be a fresh start.
function _assert_fresh_start_after_failure(make_data, heavy::Float64, load::Float64)
    data = make_data()
    base = map(
        copy,
        (data.bus_active_power_withdrawals, data.bus_reactive_power_withdrawals,
            data.bus_active_power_injections, data.bus_reactive_power_injections),
    )
    function set_case!(d, k)
        d.bus_active_power_withdrawals .= k .* base[1]
        d.bus_reactive_power_withdrawals .= k .* base[2]
        d.bus_active_power_injections .= base[3]
        d.bus_reactive_power_injections .= base[4]
        return d
    end
    failed = with_logger(NullLogger()) do
        !solve_power_flow!(set_case!(data, heavy))
    end
    @test failed
    PF.clear_injection_data!(data)
    set_case!(data, load)
    fresh = set_case!(make_data(), load)
    @test solve_power_flow!(data)
    @test solve_power_flow!(fresh)
    @test PF.get_iterations(data) == PF.get_iterations(fresh)
    @test data.bus_magnitude ≈ fresh.bus_magnitude
    return
end

@testset "clear_injection_data! returns the LCC states of a failed solve to their start" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.05)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 10, 5)
    _add_simple_load!(sys, b3, 60, 20)
    _add_simple_line!(sys, b1, b2, 0.01, 0.05, 1e-3)
    _add_simple_line!(sys, b1, b3, 0.01, 0.05, 1e-3)
    _add_simple_lcc!(sys, b2, b3, 0.05, 0.05, 0.08)
    _assert_fresh_start_after_failure(
        () -> PowerFlowData(ACPolarPowerFlow(), sys),
        300.0,
        1.0,
    )
end

@testset "clear_injection_data! returns the VSC states of a failed solve to their start" begin
    sys = _build_vsc_pq_system(;
        ac_control_to = PSY.VSCACControlModes.AC_VOLTAGE,
        ac_voltage_setpoint_to = 1.05,
        reactive_power_limits_to = (min = -20.0, max = 20.0),
    )
    line = only(PSY.get_components(PSY.TwoTerminalVSCLine, sys))
    loss = PSY.LossCurve(PSY.QuadraticCurve(0.01, 0.01, 0.005), PSY.SU)
    PSY.set_converter_loss_from!(line, loss)
    PSY.set_converter_loss_to!(line, loss)
    pf = ACPolarPowerFlow(; solution_parameters = VSC_SOLUTION_PARAMETERS)
    _assert_fresh_start_after_failure(() -> PowerFlowData(pf, sys), 30.0, 1.0)
end

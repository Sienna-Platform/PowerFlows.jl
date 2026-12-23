# c_sys14 with its Q limits, a Source beside the Bus 2 thermal, a device with no Q control
# beside the Bus 6 thermal, a second Bus 8 device whose narrow Q limits stop it at its limit in
# the split, and a Bus 3 thermal without a Q setpoint, whose Q only the artifact gives.
function _round_trip_system()
    sys = _c_sys14()
    bus(name) = PSY.get_component(PSY.ACBus, sys, name)
    _add_simple_source!(sys, bus("Bus 2"), 0.0, 0.1)
    fixed = _add_simple_thermal_standard!(sys, bus("Bus 6"), 0.1, 0.05)
    PSY.set_reactive_power_limits!(fixed, (min = 0.0 * u"SU", max = 0.0 * u"SU"))
    narrow = _add_simple_thermal_standard!(sys, bus("Bus 8"), 0.2, 0.0)
    PSY.set_reactive_power_limits!(narrow, (min = -0.02 * u"SU", max = 0.02 * u"SU"))
    PSY.set_reactive_power_setpoint!(
        PSY.get_component(PSY.ThermalStandard, sys, "Bus3"), nothing)
    return sys
end

# `_round_trip_system` with no setpoint for a power that the solve takes as a state: every
# machine that regulates voltage has no Q setpoint, and the REF machine no P setpoint. The
# device with no Q control keeps its Q setpoint, which is its solved Q.
function _null_setpoint_round_trip_system()
    sys = _round_trip_system()
    for gen in PSY.get_components(PSY.ThermalStandard, sys)
        if PSY.get_name(gen) != "thermal_standard_6"
            PSY.set_reactive_power_setpoint!(gen, nothing)
        end
    end
    PSY.set_reactive_power_setpoint!(only(PSY.get_components(PSY.Source, sys)), nothing)
    PSY.set_active_power_setpoint!(
        PSY.get_component(PSY.ThermalStandard, sys, "Bus1"), nothing)
    return sys
end

# The data of `pf` on `sys`, with the withdrawals of time step `t` scaled by `scales[t]`.
function _scaled_data(pf, sys, scales::Vector{Float64})
    data = PowerFlowData(pf, sys)
    for (t, scale) in enumerate(scales)
        PF.get_bus_active_power_withdrawals(data)[:, t] .*= scale
        PF.get_bus_reactive_power_withdrawals(data)[:, t] .*= scale
    end
    return data
end

# Solves the data, writes it, and loads the artifact into freshly built data. Returns the
# solved data, the loaded data and the artifact directory.
function _write_and_load(pf, sys, scales::Vector{Float64})
    solved = _scaled_data(pf, sys, scales)
    @test solve_power_flow!(solved)
    dir = write_outputs(mktempdir(), solved, sys)
    loaded = _scaled_data(pf, sys, scales)
    load_outputs!(loaded, dir, sys)
    return (solved, loaded, dir)
end

const _POLAR_ROUND_TRIP_MODELS = [
    ACPolarPowerFlow{TrustRegionACPowerFlow}(),
    ACPolarPowerFlow{LevenbergMarquardtACPowerFlow}(),
    ACPolarPowerFlow{FastDecoupledACPowerFlow}(),
]

const _RECTANGULAR_ROUND_TRIP_MODELS = [
    ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(),
    ACRectangularPowerFlow{TrustRegionACPowerFlow}(),
    ACRectangularPowerFlow{LevenbergMarquardtACPowerFlow}(),
    ACRectangularPowerFlow{FastDecoupledACPowerFlow}(),
]

# The load gives a machine its solved power only where the System holds no setpoint for it.
# With no such setpoint, the start is the solution and the solve takes no step. A machine with a
# setpoint starts there: the REF P and the PV and REF Q then hold setpoints, and each enters
# only its own balance equation, linearly, so one Newton step reaches the solution.
@testset "write then load then solve with polar Newton-Raphson" begin
    @testset "$(length(scales)) time steps" for scales in ([1.0], [1.0, 1.05, 1.1])
        pf = ACPowerFlow(; time_steps = length(scales))
        (solved, loaded, _) =
            _write_and_load(pf, _null_setpoint_round_trip_system(), scales)
        for (loaded_array, solved_array) in
            zip(_injection_arrays(loaded), _injection_arrays(solved))
            @test isapprox(loaded_array, solved_array; atol = 1e-9)
        end
        @test solve_power_flow!(loaded)
        @test PF.get_iterations(loaded) == zeros(Int, length(scales))
        @test PF.get_bus_type(loaded) == PF.get_bus_type(solved)
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-12)
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-12)

        (solved, loaded, _) = _write_and_load(pf, _round_trip_system(), scales)
        @test solve_power_flow!(loaded)
        @test PF.get_iterations(loaded) == ones(Int, length(scales))
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-9)
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-9)
    end
end

@testset "write then load then solve takes 0 iterations with each polar solver" begin
    # Levenberg-Marquardt counts every step, so its 0 shows that the loaded start met the
    # tolerance. Trust region and fast decoupled do not count a step that ends within it, so
    # for them the angle check shows that no step ran.
    @testset "$(typeof(pf))" for pf in _POLAR_ROUND_TRIP_MODELS
        (solved, loaded, _) =
            _write_and_load(pf, _null_setpoint_round_trip_system(), [1.0])
        @test solve_power_flow!(loaded)
        @test PF.get_iterations(loaded) == [0]
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-12)
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-12)
    end
end

@testset "write then load then solve returns to the solved state with each rectangular solver" begin
    # The rectangular solve meets the PV magnitudes only to the tolerance, and the load starts
    # the PV buses at their setpoints, so the new solve may take a step.
    @testset "$(typeof(pf))" for pf in _RECTANGULAR_ROUND_TRIP_MODELS
        (solved, loaded, _) =
            _write_and_load(pf, _null_setpoint_round_trip_system(), [1.0])
        @test solve_power_flow!(loaded)
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-9)
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-9)
    end
end

@testset "a mixed Newton-Raphson solve with chord steps leaves its converged state in data" begin
    pf = ACMixedPowerFlow{NewtonRaphsonACPowerFlow}()
    sys = _round_trip_system()
    solved = PowerFlowData(pf, sys)
    chord_steps = PF._CHORD_STEPS[]
    @test solve_power_flow!(solved)
    @test PF._CHORD_STEPS[] > chord_steps
    restarted = PowerFlowData(pf, sys)
    _load_solved_state!(restarted, solved)
    @test solve_power_flow!(restarted)
    @test PF.get_iterations(restarted) == [0]
end

@testset "a mixed load differs from the solved state only at the PV magnitudes" begin
    pf = ACMixedPowerFlow{NewtonRaphsonACPowerFlow}()
    sys = _null_setpoint_round_trip_system()
    (solved, loaded, _) = _write_and_load(pf, sys, [1.0])
    built = PowerFlowData(pf, sys)
    pv = PF.get_bus_type(solved)[:, 1] .== PSY.ACBusTypes.PV
    @test PF.get_bus_angles(loaded) == PF.get_bus_angles(solved)
    @test PF.get_bus_magnitude(loaded)[.!pv, 1] == PF.get_bus_magnitude(solved)[.!pv, 1]
    @test PF.get_bus_magnitude(loaded)[pv, 1] == PF.get_bus_magnitude(built)[pv, 1]
    for (loaded_array, solved_array) in
        zip(_injection_arrays(loaded), _injection_arrays(solved))
        @test isapprox(loaded_array, solved_array; atol = 1e-12)
    end
    @test solve_power_flow!(loaded)
    @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-9)
    @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved); atol = 1e-9)
end

# Distributed slack and an enforced area interchange move the P of machines at PV and SLACK
# buses, which hold P setpoints. The load keeps those setpoints, so the solve moves that P
# again.
@testset "write then load then solve with the P of PV and SLACK buses as a state" begin
    @testset "distributed slack" begin
        sys = _c_sys14()
        factors = Dict{Tuple{DataType, String}, Float64}(
            (PSY.ThermalStandard, "Bus1") => 1.0,
            (PSY.ThermalStandard, "Bus2") => 2.0,
        )
        pf = ACPowerFlow(; generator_slack_participation_factors = factors)
        (solved, loaded, _) = _write_and_load(pf, sys, [1.0])
        row = _row(solved, sys, "Bus 2")
        setpoint = PSY.get_active_power_setpoint(
            PSY.get_component(PSY.ThermalStandard, sys, "Bus2"), u"SU")
        @test !isapprox(PF.get_bus_active_power_injections(solved)[row, 1], setpoint;
            atol = 1e-3)
        @test PF.get_bus_active_power_injections(loaded)[row, 1] == setpoint
        @test solve_power_flow!(loaded)
        @test PF.get_iterations(loaded)[1] <= 2
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-9)
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-9)
    end
    @testset "an enforced area interchange schedule" begin
        sys = _three_area_transfer_fixture(; slack_area3 = true)
        pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; net_interchange_control = true)
        (solved, loaded, _) = _write_and_load(pf, sys, [1.0])
        @test solve_power_flow!(loaded)
        @test PF.get_iterations(loaded)[1] <= 2
        @test isapprox(PF.get_bus_angles(loaded), PF.get_bus_angles(solved); atol = 1e-9)
        @test isapprox(PF.get_bus_magnitude(loaded), PF.get_bus_magnitude(solved);
            atol = 1e-9)
    end
end

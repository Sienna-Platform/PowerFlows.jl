# A PV or REF bus without a `voltage_setpoint` starts at 1.0 and is recorded at build; an AC solve
# throws while any recorded bus is not marked scheduled. `load_outputs!` takes its voltage target
# from the artifact.

const NO_SETPOINT_SENTENCE =
    "no voltage setpoint (remote regulation or a machine at fixed reactive power); " *
    "`load_outputs!` on an artifact of the solved case supplies the magnitude"

const NO_MACHINE_SENTENCE =
    "A bus with no machine (Generator, Storage, Source or SynchronousCondenser) is the key " *
    "bus of an island, made REF, or a PV bus that a " *
    "device of another type regulates; set its `voltage_setpoint`."

function _sys14_without_setpoint(bus_numbers...)
    sys = _c_sys14()
    for bus_number in bus_numbers
        set_voltage_setpoint!(get_bus(sys, bus_number), nothing)
    end
    return sys
end

const AC_FORMULATIONS = (ACPowerFlow(), ACRectangularPowerFlow(), ACMixedPowerFlow())

@testset "a PV bus without a setpoint is recorded with its machine and fails the AC solve" begin
    sys = _sys14_without_setpoint(2)
    for pf in AC_FORMULATIONS
        data = PowerFlowData(pf, sys)
        ix = _row(data, 2)
        @test data.bus_type[ix, 1] == ACBusTypes.PV
        @test PF.get_unscheduled_buses(data) == [2]
        @test data.unscheduled_buses == Dict(2 => [(ThermalStandard, "Bus2")])
        @test isempty(data.filled_buses)
        @test data.bus_magnitude[ix, 1] === 1.0
        @test isnan(data.bus_voltage_setpoint[ix, 1])
        message = _argument_error_message(() -> solve_power_flow!(data))
        @test occursin("1 PV or REF bus", message)
        @test occursin("bus 2 (ThermalStandard Bus2)", message)
        @test occursin(NO_SETPOINT_SENTENCE, message)
        @test data.converged == [false]
    end
    message = _argument_error_message(() -> solve_power_flow(ACPowerFlow(), sys))
    @test occursin("bus 2 (ThermalStandard Bus2)", message)
end

@testset "after mark_scheduled! the data solves at the magnitude set by hand" begin
    reference = PowerFlowData(ACPowerFlow(), _c_sys14())
    @test solve_power_flow!(reference)
    for pf in AC_FORMULATIONS
        data = PowerFlowData(pf, _sys14_without_setpoint(2))
        ix = _row(data, 2)
        message = _argument_error_message(() -> PF.mark_scheduled!(data, 2))
        @test occursin("bus 2 has no voltage target at time step 1", message)
        @test PF.get_unscheduled_buses(data) == [2]
        data.bus_voltage_setpoint[ix, :] .= 1.045
        @test PF.mark_scheduled!(data, 2) === nothing
        @test isempty(PF.get_unscheduled_buses(data))
        @test data.unscheduled_buses == Dict(2 => [(ThermalStandard, "Bus2")])
        @test data.filled_buses == Set([2])
        @test solve_power_flow!(data)
        @test data.bus_magnitude[ix, 1] ≈ 1.045
        @test data.bus_magnitude[:, 1] ≈ reference.bus_magnitude[:, 1] atol = 1e-6
        @test data.bus_angles[:, 1] ≈ reference.bus_angles[:, 1] atol = 1e-6
        PF.mark_scheduled!(data, 2)
        @test data.filled_buses == Set([2])
    end
end

@testset "mark_scheduled! rejects a bus outside the record" begin
    data = PowerFlowData(ACPowerFlow(), _sys14_without_setpoint(2))
    message = _argument_error_message(() -> PF.mark_scheduled!(data, 3))
    @test occursin("bus 3", message)
    @test occursin("[2]", message)
    @test isempty(data.filled_buses)
end

@testset "PV and REF buses with setpoints are not listed and start at the setpoint" begin
    sys = _c_sys14()
    @test isnothing(get_voltage_setpoint(get_bus(sys, 4)))
    data = PowerFlowData(ACPowerFlow(), sys)
    @test isempty(data.unscheduled_buses)
    @test isempty(PF.get_unscheduled_buses(data))
    expected = Dict(1 => 1.06, 2 => 1.045, 3 => 1.01, 6 => 1.07, 8 => 1.09)
    for (bus_number, vm) in expected
        ix = _row(data, bus_number)
        @test data.bus_magnitude[ix, 1] == vm
        @test data.bus_voltage_setpoint[ix, 1] == vm
    end
    @test data.bus_type[_row(data, 4), 1] == ACBusTypes.PQ
    @test data.bus_magnitude[_row(data, 4), 1] === 1.0
end

@testset "a REF bus without a setpoint is recorded" begin
    data = PowerFlowData(ACPowerFlow(), _sys14_without_setpoint(6, 1))
    @test data.bus_type[_row(data, 1), 1] == ACBusTypes.REF
    @test PF.get_unscheduled_buses(data) == [1, 6]
    @test data.unscheduled_buses[1] == [(ThermalStandard, "Bus1")]
    message = _argument_error_message(() -> solve_power_flow!(data))
    @test occursin("2 PV or REF buses", message)
    @test occursin("bus 1 (ThermalStandard Bus1); bus 6 (ThermalStandard Bus6)", message)
    data.bus_voltage_setpoint[_row(data, 6), :] .= 1.07
    PF.mark_scheduled!(data, 6)
    @test data.bus_magnitude[_row(data, 6), 1] == 1.07
    @test PF.get_unscheduled_buses(data) == [1]
end

@testset "a reduced node counts as scheduled when a member bus has a setpoint" begin
    pf = ACPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    sys = _c_sys14()
    @test isnothing(get_voltage_setpoint(get_bus(sys, 7)))
    data = PowerFlowData(pf, sys)
    nrd = PF.get_network_reduction_data(data)
    @test PNM.get_bus_reduction_map(nrd)[7] == Set([8])
    ix = _row(data, 7)
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test isempty(data.unscheduled_buses)
    @test data.bus_magnitude[ix, 1] == 1.09
    @test solve_power_flow!(data)

    set_voltage_setpoint!(get_bus(sys, 8), nothing)
    data = PowerFlowData(pf, sys)
    @test PF.get_unscheduled_buses(data) == [7]
    @test data.unscheduled_buses == Dict(7 => [(ThermalStandard, "Bus8")])
    @test occursin(
        "bus 7 (ThermalStandard Bus8)",
        _argument_error_message(() -> solve_power_flow!(data)),
    )
end

@testset "a reduced node takes the setpoint of the member bus that sets its start type" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.SLACK, 230, 1.05)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230, 0.98)
    b5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230)
    set_voltage_setpoint!(b2, nothing)
    set_voltage_setpoint!(b5, nothing)
    for (from, to) in ((b1, b2), (b2, b5), (b5, b1), (b2, b3), (b2, b4))
        _add_simple_line!(sys, from, to, 1e-3, 1e-2)
    end
    _add_simple_thermal_standard!(sys, b1, 0.5, 0.0)
    _add_simple_thermal_standard!(sys, b3, 0.2, 0.0)
    _add_simple_load!(sys, b4, 0.3, 0.1)
    _add_simple_load!(sys, b5, 0.3, 0.1)
    pf = ACPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    data = PowerFlowData(pf, sys)
    @test PNM.get_bus_reduction_map(PF.get_network_reduction_data(data))[2] == Set([3, 4])
    ix = _row(data, 2)
    # The regulating SLACK bus 3 starts as PV, so it outranks the PQ bus 4.
    @test data.bus_type[ix, 1] == ACBusTypes.PV
    @test data.bus_magnitude[ix, 1] == 1.05
    @test data.bus_voltage_setpoint[ix, 1] == 1.05
end

@testset "a DC build of a system with an unscheduled bus solves" begin
    sys = _sys14_without_setpoint(2)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        @test isempty(data.unscheduled_buses)
        @test isempty(PF.get_unscheduled_buses(data))
        solve_power_flow!(data)
        @test all(data.converged)
    end
end

@testset "the error lists the count and at most five buses with their machines" begin
    record = Dict{Int, Vector{Tuple{DataType, String}}}(
        bus => [(ThermalStandard, "g$bus")] for bus in 11:17
    )
    record[12] = [(ThermalStandard, "g12"), (Source, "s12")]
    record[13] = Tuple{DataType, String}[]
    message = PF._unscheduled_buses_message(collect(11:17), record)
    @test occursin("7 PV or REF buses", message)
    @test occursin(
        "bus 11 (ThermalStandard g11); bus 12 (ThermalStandard g12, Source s12); " *
        "bus 13 (no machine); bus 14 (ThermalStandard g14); bus 15 (ThermalStandard g15)",
        message,
    )
    @test !occursin("bus 16", message)
    @test occursin(NO_SETPOINT_SENTENCE, message)
    @test occursin(NO_MACHINE_SENTENCE, message)
    message = PF._unscheduled_buses_message([11, 12], record)
    @test occursin(NO_SETPOINT_SENTENCE, message)
    @test !occursin(NO_MACHINE_SENTENCE, message)
end

"""Solve `sys` with polar Newton-Raphson and write its artifact. Return the directory and the
solved data."""
function _solved_artifact(sys)
    solved = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(solved)
    return (write_outputs(mktempdir(), solved, sys), solved)
end

const NO_SETPOINT_REASON = "no voltage setpoint \\(remote regulation or a machine at fixed reactive power\\)"

_filled_warning(head) = Regex("$head\\. (It has|They have) $NO_SETPOINT_REASON")

# The rectangular and mixed residuals hold |V|² at the setpoint to this tolerance, so |V| is
# within it of the setpoint.
const TARGET_SOLVE_TOL = 1e-9

@testset "load_outputs! sets the voltage target of a PV bus without a setpoint from the artifact" begin
    sys = _c_sys14()
    (dir, reference) = _solved_artifact(sys)
    @test reference.bus_magnitude[_row(reference, 2), 1] == 1.045
    set_voltage_setpoint!(get_bus(sys, 2), nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test PF.get_unscheduled_buses(data) == [2]
    @test_logs (:warn, _filled_warning("1 PV or REF bus .*: bus 2")) load_outputs!(
        data, dir, sys)
    @test data.bus_magnitude[ix, 1] == 1.045
    @test data.bus_voltage_setpoint[ix, 1] == 1.045
    @test isempty(PF.get_unscheduled_buses(data))
    @test data.filled_buses == Set([2])
    @test data.unscheduled_buses == Dict(2 => [(ThermalStandard, "Bus2")])
    @test solve_power_flow!(data)
    @test data.bus_magnitude[ix, 1] == 1.045
    @test data.bus_magnitude[:, 1] ≈ reference.bus_magnitude[:, 1] atol = 1e-9
    @test data.bus_angles[:, 1] ≈ reference.bus_angles[:, 1] atol = 1e-9
end

@testset "a rectangular or mixed solve holds the bus at the loaded magnitude" begin
    sys = _c_sys14()
    (dir, reference) = _solved_artifact(sys)
    set_voltage_setpoint!(get_bus(sys, 2), nothing)
    for pf in (ACRectangularPowerFlow(), ACMixedPowerFlow())
        data = PowerFlowData(pf, sys)
        ix = _row(data, 2)
        @test_logs (:warn, _filled_warning("1 PV or REF bus .*: bus 2")) load_outputs!(
            data, dir, sys)
        @test data.bus_voltage_setpoint[ix, 1] == 1.045
        @test solve_power_flow!(data; tol = TARGET_SOLVE_TOL)
        @test abs(data.bus_magnitude[ix, 1] - 1.045) <= TARGET_SOLVE_TOL
        @test data.bus_voltage_setpoint[ix, 1] == 1.045
        @test data.bus_magnitude[:, 1] ≈ reference.bus_magnitude[:, 1] atol = 1e-8
    end
end

@testset "load_outputs! fills a REF bus too and warns once with the buses in row order" begin
    sys = _c_sys14()
    (dir, _) = _solved_artifact(sys)
    set_voltage_setpoint!(get_bus(sys, 1), nothing)
    set_voltage_setpoint!(get_bus(sys, 6), nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test data.bus_type[_row(data, 1), 1] == ACBusTypes.REF
    @test PF.get_unscheduled_buses(data) == [1, 6]
    @test_logs (:warn, _filled_warning("2 PV or REF buses .*: buses 1, 6")) load_outputs!(
        data, dir, sys)
    for (bus_number, vm) in (1 => 1.06, 6 => 1.07)
        @test data.bus_magnitude[_row(data, bus_number), 1] == vm
        @test data.bus_voltage_setpoint[_row(data, bus_number), 1] == vm
    end
    @test isempty(PF.get_unscheduled_buses(data))
    @test solve_power_flow!(data)
end

@testset "a second load_outputs! replaces the voltage target" begin
    sys = _c_sys14()
    (dir, _) = _solved_artifact(sys)
    set_voltage_setpoint!(get_bus(sys, 2), 1.03)
    (dir_lower, _) = _solved_artifact(sys)
    set_voltage_setpoint!(get_bus(sys, 2), nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    ix = _row(data, 2)
    @test_logs (:warn, _filled_warning("1 PV or REF bus .*: bus 2")) load_outputs!(
        data, dir, sys)
    @test data.bus_voltage_setpoint[ix, 1] == 1.045
    @test solve_power_flow!(data)
    @test_logs (:warn, _filled_warning("1 PV or REF bus .*: bus 2")) load_outputs!(
        data, dir_lower, sys)
    @test data.bus_magnitude[ix, 1] == 1.03
    @test data.bus_voltage_setpoint[ix, 1] == 1.03
    @test data.filled_buses == Set([2])
    @test solve_power_flow!(data)
    @test data.bus_magnitude[ix, 1] == 1.03
end

@testset "a reduced node takes the magnitude of its representative bus as its target" begin
    sys = _c_sys14()
    (dir, reference) = _solved_artifact(sys)
    vm7 = reference.bus_magnitude[_row(reference, 7), 1]
    @test abs(vm7 - 1.09) > 1e-3
    set_voltage_setpoint!(get_bus(sys, 8), nothing)
    pf = ACPowerFlow(; network_reductions = PNM.NetworkReduction[PNM.RadialReduction()])
    data = PowerFlowData(pf, sys)
    ix = _row(data, 7)
    @test data.unscheduled_buses == Dict(7 => [(ThermalStandard, "Bus8")])
    # The island scan of reduced data builds a Ybus, which logs at Info.
    warning = _filled_warning("1 PV or REF bus .*: bus 7")
    @test_logs (:warn, warning) min_level = Logging.Warn load_outputs!(data, dir, sys)
    @test data.bus_magnitude[ix, 1] == vm7
    @test data.bus_voltage_setpoint[ix, 1] == vm7
    @test solve_power_flow!(data)
    @test data.bus_magnitude[ix, 1] == vm7
end

@testset "a DC load fills nothing and warns nothing" begin
    sys = _c_sys14()
    (dir, _) = _solved_artifact(sys)
    set_voltage_setpoint!(get_bus(sys, 2), nothing)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        data = PowerFlowData(pf, sys)
        before = (copy(data.bus_magnitude), copy(data.bus_voltage_setpoint))
        @test_logs load_outputs!(data, dir, sys)
        @test (data.bus_magnitude, data.bus_voltage_setpoint) == before
        @test isempty(data.unscheduled_buses)
        @test isempty(data.filled_buses)
    end
end

@testset "the warning gives the count and at most five buses" begin
    message = PF._voltage_targets_message(collect(11:17), "model")
    @test occursin("7 PV or REF buses", message)
    @test occursin("model model, the first 5: buses 11, 12, 13, 14, 15. They have", message)
    @test !occursin("16", message)
    @test occursin(Regex(NO_SETPOINT_REASON), message)
end

# PowerFlows does not model remote regulation. A generator at bus 2 that regulates bus B leaves
# bus 2 without a setpoint, so bus 2 is held at the magnitude of the artifact, and B keeps the
# setpoint of the System. The artifact holds another magnitude at B, as when the regulator sat
# at a reactive limit. B is PV with its own regulating machine (bus 3) or PQ (bus 4).
@testset "a generator that regulates a remote bus takes the target of its own bus from the artifact" begin
    for (remote, setpoint, remote_type) in
        ((3, 1.02, ACBusTypes.PV), (4, 1.03, ACBusTypes.PQ))
        sys = _c_sys14()
        (dir, reference) = _solved_artifact(sys)
        artifact_vm = reference.bus_magnitude[_row(reference, remote), 1]
        @test abs(artifact_vm - setpoint) > 1e-3
        regulator = get_component(ThermalStandard, sys, "Bus2")
        set_remote_regulated_bus!(regulator, get_bus(sys, remote))
        set_voltage_setpoint!(get_bus(sys, 2), nothing)
        set_voltage_setpoint!(get_bus(sys, remote), setpoint)

        data = PowerFlowData(ACPowerFlow(), sys)
        ix = _row(data, 2)
        iy = _row(data, remote)
        @test data.unscheduled_buses == Dict(2 => [(ThermalStandard, "Bus2")])
        @test data.bus_type[iy, 1] == remote_type
        @test data.bus_voltage_setpoint[iy, 1] == setpoint
        @test_logs (:warn, _filled_warning("1 PV or REF bus .*: bus 2")) load_outputs!(
            data, dir, sys)
        @test data.bus_magnitude[ix, 1] == 1.045
        @test data.bus_voltage_setpoint[ix, 1] == 1.045
        @test isempty(PF.get_unscheduled_buses(data))
        @test data.bus_voltage_setpoint[iy, 1] == setpoint
        if remote_type == ACBusTypes.PV
            @test data.bus_magnitude[iy, 1] == setpoint
        else
            @test data.bus_magnitude[iy, 1] == artifact_vm
        end

        @test solve_power_flow!(data)
        @test data.bus_magnitude[ix, 1] == 1.045
        @test data.bus_voltage_setpoint[iy, 1] == setpoint
        if remote_type == ACBusTypes.PV
            @test data.bus_magnitude[iy, 1] == setpoint
        else
            @test data.bus_magnitude[iy, 1] ≈ artifact_vm atol = 1e-9
        end
    end
end

@testset "mark_scheduled! names the count and at most five recorded buses" begin
    data = PowerFlowData(ACPowerFlow(), _sys14_without_setpoint(2))
    for bus in 101:106
        data.unscheduled_buses[bus] = Tuple{DataType, String}[]
    end
    message = _argument_error_message(() -> PF.mark_scheduled!(data, 3))
    @test occursin("bus 3", message)
    @test occursin("7 buses", message)
    @test occursin("[2, 101, 102, 103, 104]", message)
    @test !occursin("105", message)
    @test occursin("representative bus", message)
end

@testset "a new target replaces the one that a Q limit saved" begin
    data = PowerFlowData(
        ACPowerFlow(; check_reactive_power_limits = true), _sys14_without_setpoint(2))
    row = _row(data, 2)
    data.bus_voltage_setpoint[row, 1] = 1.045
    PF.mark_scheduled!(data, 2)
    # The state that a Q limit leaves: the bus is PQ and its target stays in the setpoint store.
    data.bus_type[row, 1] = ACBusTypes.PQ
    data.q_limit_flipped[row, 1] = true
    data.bus_voltage_setpoint[row, 1] = 1.03
    PF.mark_scheduled!(data, 2)
    PF._reset_q_limit_state!(data, 1)
    @test data.bus_type[row, 1] == ACBusTypes.PV
    @test data.bus_magnitude[row, 1] == 1.03
end

@testset "set_bus_voltage_setpoint! supplies the target of a bus without a setpoint" begin
    for pf in AC_FORMULATIONS
        sys = _sys14_without_setpoint(2)
        data = PowerFlowData(pf, sys)
        @test PF.get_unscheduled_buses(data) == [2]
        PF.set_bus_voltage_setpoint!(data, get_bus(sys, 2), [1.045])
        @test isempty(PF.get_unscheduled_buses(data))
        @test solve_power_flow!(data)
        @test isapprox(data.bus_magnitude[_row(data, 2), 1], 1.045; atol = 1e-9)
    end
end

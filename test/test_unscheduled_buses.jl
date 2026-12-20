# A PV or REF bus without a `voltage_setpoint` starts at 1.0 and is recorded at build; an AC solve
# throws while any recorded bus is not marked scheduled.

const NO_SETPOINT_SENTENCE =
    "no voltage setpoint (remote regulation or a machine at fixed reactive power); " *
    "`load_outputs!` on an artifact of the solved case supplies the magnitude"

const NO_MACHINE_SENTENCE =
    "A bus with no machine is the key bus of an island, made REF, or a PV bus held by a " *
    "switched admittance; set its `voltage_setpoint`."

_c_sys14() =
    deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))

_row(data::PowerFlowData, bus_number::Int) = PF.get_bus_lookup(data)[bus_number]

"""The message of the `ArgumentError` that `f` throws, or "" when it throws none."""
function _argument_error_message(f::Function)
    try
        f()
    catch e
        e isa ArgumentError || rethrow()
        return sprint(showerror, e)
    end
    return ""
end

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
        @test data.bus_voltage_setpoint[ix, 1] === 1.0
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
        data.bus_magnitude[ix, :] .= 1.045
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
    PF.mark_scheduled!(data, 6)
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

@testset "load_outputs! loads an artifact with the POM voltage names" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    (dir, names) = _write_pom_voltage_artifact(mktempdir(), sys)
    data = PowerFlowData(ACPowerFlow(; time_steps = _POM_HORIZON), sys)
    rows = PF.bus_row_index(data, sys, names)
    bus_type = PF.get_bus_type(data)
    angles_before = copy(PF.get_bus_angles(data))
    magnitudes_before = copy(PF.get_bus_magnitude(data))
    withdrawals_before = copy(PF.get_bus_active_power_withdrawals(data))

    @test load_outputs!(data, dir, sys; execution = 2) === data
    # The angles load relative to the artifact angle of the REF bus, whose angle stays 0.0.
    i_ref =
        only(i for (i, row) in enumerate(rows) if bus_type[row, 1] == PSY.ACBusTypes.REF)
    @test iszero(angles_before[rows[i_ref], 1])
    for t in 1:_POM_HORIZON, (i, row) in enumerate(rows)
        if bus_type[row, t] == PSY.ACBusTypes.REF
            @test PF.get_bus_angles(data)[row, t] == angles_before[row, t]
        else
            @test PF.get_bus_angles(data)[row, t] ==
                  _pom_value(0, 2, t, i) - _pom_value(0, 2, t, i_ref)
        end
        if bus_type[row, t] == PSY.ACBusTypes.PQ
            @test PF.get_bus_magnitude(data)[row, t] == _pom_value(100, 2, t, i)
        else
            @test PF.get_bus_magnitude(data)[row, t] == magnitudes_before[row, t]
        end
    end
    @test PF.get_bus_active_power_withdrawals(data) == withdrawals_before
end

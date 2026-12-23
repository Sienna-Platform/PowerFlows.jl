# The angle of each bus of the one-island `data` less the angle of its REF bus.
function _angles_from_reference(data::PowerFlowData)
    ref = only(findall(==(PSY.ACBusTypes.REF), PF.get_bus_type(data)[:, 1]))
    angles = PF.get_bus_angles(data)[:, 1]
    return angles .- angles[ref]
end

# The reference is the artifact PowerFlows writes from its solve, not the file: the fixtures
# cannot meet 1e-8 against their own values, as 14_bus.raw prints 5 decimals and
# matpower_generators.m is not a solved case.
for case in ("14_bus.raw", "matpower_generators.m")
    @testset "a parsed $case round-trips through the outputs artifact" begin
        (dir, sys) = _write_case(joinpath(TEST_DATA_DIR, case))
        # `correct_bustypes` demotes PV bus 4 of the Matpower case, whose only machine is out
        # of service.
        pf = ACPowerFlow(; correct_bustypes = true)
        data = load_outputs!(PowerFlowData(pf, sys), dir, sys)
        @test solve_power_flow!(data)

        solved = write_outputs(joinpath(mktempdir(), "artifact"), data, sys)
        reloaded = load_outputs!(PowerFlowData(pf, sys), solved, sys)
        # The parser gives no setpoint for any power that the solve takes as a state, so
        # the machine rows of the artifact put the reload at its solution.
        @test solve_power_flow!(reloaded)
        @test PF.get_iterations(reloaded) == [0]
        # The reload starts at the solution of `data`, which the artifact holds in Float64, and
        # takes no iteration, so the voltages agree to round-off.
        dvm = PF.get_bus_magnitude(reloaded) .- PF.get_bus_magnitude(data)
        dva = _angles_from_reference(reloaded) .- _angles_from_reference(data)
        @test maximum(abs, dvm) <= 1e-8
        @test maximum(abs, dva) <= 1e-8
    end
end

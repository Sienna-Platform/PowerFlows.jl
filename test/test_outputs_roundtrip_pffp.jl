import PowerOutputSchemas

# Each case with the system base its file declares. The System is built on that base, so that
# the base power check of the load guards the base the parser writes.
const ROUNDTRIP_PFFP_CASES = (("14_bus.raw", 100.0), ("matpower_generators.m", 50.0))

function _parsed_case(case::AbstractString, base_power::Float64)
    dir = joinpath(mktempdir(), "artifact")
    PFP.write_power_flow_case(dir, case)
    reader = IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    model = only(IS.get_models(IS.get_document(reader)))
    sys = PSY.from_file(
        joinpath(dir, IS.system_bundle_dirname(IS.get_source_data_uuid(model)));
        base_power = base_power,
    )
    return (dir, sys)
end

# The angle of each bus of the one-island `data` less the angle of its REF bus.
function _angles_from_reference(data::PowerFlowData)
    ref = only(findall(==(PSY.ACBusTypes.REF), PF.get_bus_type(data)[:, 1]))
    angles = PF.get_bus_angles(data)[:, 1]
    return angles .- angles[ref]
end

# The reference is the artifact PowerFlows writes from its solve, not the file: the fixtures
# cannot meet 1e-8 against their own values, as 14_bus.raw prints 5 decimals and
# matpower_generators.m is not a solved case.
if pffp_writes_machine_rows()
    for (case, base) in ROUNDTRIP_PFFP_CASES
        @testset "a parsed $case round-trips through the outputs artifact" begin
            (dir, sys) = _parsed_case(joinpath(TEST_DATA_DIR, case), base)
            # The only machine at PV bus 4 of the Matpower case is out of service.
            pf = ACPowerFlow(; correct_bustypes = true)
            data = load_outputs!(PowerFlowData(pf, sys), dir, sys)
            @test solve_power_flow!(data)

            solved = write_outputs(joinpath(mktempdir(), "artifact"), data, sys)
            reloaded = load_outputs!(PowerFlowData(pf, sys), solved, sys)
            # The parser gives no setpoint for any power that the solve takes as a state, so
            # the machine rows of the artifact put the reload at its solution.
            @test solve_power_flow!(reloaded)
            @test PF.get_iterations(reloaded) == [0]
            dvm = PF.get_bus_magnitude(reloaded) .- PF.get_bus_magnitude(data)
            dva = _angles_from_reference(reloaded) .- _angles_from_reference(data)
            @test maximum(abs, dvm) <= 1e-8
            @test maximum(abs, dva) <= 1e-8
        end
    end
else
    @info "Skipping the round trips of parsed cases: the installed PowerFlowFileParser writes no machine datasets."
end

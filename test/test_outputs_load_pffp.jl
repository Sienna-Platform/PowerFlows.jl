import PowerOutputSchemas

const SOLVED_MATPOWER_CASE = joinpath(TEST_DATA_DIR, "matpower_solved_antiparallel.m")

# The case file's bus rows read as text: bus number => (VM, VA in radians), and the VA of its
# one REF bus (Matpower bus type 3).
function _file_bus_voltages(path::AbstractString)
    voltages = Dict{Int, Tuple{Float64, Float64}}()
    reference_angles = Float64[]
    in_bus_block = false
    for line in eachline(path)
        if occursin(r"^\s*mpc\.bus\s*=\s*\[", line)
            in_bus_block = true
        elseif in_bus_block && occursin("]", line)
            break
        elseif in_bus_block
            columns = split(strip(rstrip(strip(line), ';')))
            va = deg2rad(parse(Float64, columns[9]))
            voltages[parse(Int, columns[1])] = (parse(Float64, columns[8]), va)
            if parse(Int, columns[2]) == 3
                push!(reference_angles, va)
            end
        end
    end
    return (voltages, only(reference_angles))
end

# A copy of the case with every VA moved by `shift` degrees, so its REF bus has a nonzero VA.
function _shifted_angle_case(dir::AbstractString, shift::Float64)
    path = joinpath(dir, "matpower_shifted_angles.m")
    lines = readlines(SOLVED_MATPOWER_CASE)
    first_row = findfirst(l -> occursin(r"^\s*mpc\.bus\s*=\s*\[", l), lines) + 1
    last_row = findnext(l -> occursin("]", l), lines, first_row) - 1
    for i in first_row:last_row
        columns = split(strip(rstrip(strip(lines[i]), ';')))
        columns[9] = string(parse(Float64, columns[9]) + shift)
        lines[i] = "\t" * join(columns, '\t') * ";"
    end
    write(path, join(lines, "\n") * "\n")
    return path
end

# A copy of the case with bus 3 declared isolated (Matpower bus type 4).
function _isolated_bus_case(dir::AbstractString)
    path = joinpath(dir, "matpower_isolated_bus.m")
    lines = readlines(SOLVED_MATPOWER_CASE)
    i = findfirst(l -> occursin(r"^\s*3\s+1\s", l), lines)
    @test !isnothing(i)
    lines[i] = replace(lines[i], r"^(\s*3\s+)1(\s)" => s"\g<1>4\2")
    write(path, join(lines, "\n") * "\n")
    return path
end

# The system base that the case file declares, read as text: `mpc.baseMVA` of a Matpower case,
# SBASE (the second field of the first line) of a PSS/E case.
function _file_base_power(case::AbstractString)
    if endswith(case, ".m")
        for line in eachline(case)
            m = match(r"^\s*mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;", line)
            if !isnothing(m)
                return parse(Float64, m.captures[1])
            end
        end
        error("No baseMVA in $case")
    end
    return parse(Float64, strip(split(first(eachline(case)), ',')[2]))
end

# The System is built on the base of the case file, not on the base of the artifact, so that
# the base power check of the load still guards the base that the parser writes.
function _write_case(case::AbstractString)
    dir = joinpath(mktempdir(), "artifact")
    PFP.write_power_flow_case(dir, case)
    reader = IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    model = only(IS.get_models(IS.get_document(reader)))
    sys = PSY.from_file(
        joinpath(dir, IS.system_bundle_dirname(IS.get_source_data_uuid(model)));
        base_power = _file_base_power(case),
    )
    return (dir, sys)
end

# A fresh `PowerFlowData` takes its voltages from the System's buses, which the bundle already
# sets to the file's values. The voltages are flattened first so that only the load can set them.
function _test_case_loads(case::AbstractString)
    (dir, sys) = _write_case(case)
    data = PowerFlowData(ACPowerFlow(), sys)
    PF.get_bus_magnitude(data) .= 1.0
    PF.get_bus_angles(data) .= 0.0

    (reference, va_ref) = _file_bus_voltages(case)
    bus_lookup = PF.get_bus_lookup(data)
    bus_type = PF.get_bus_type(data)
    seeded = Tuple{Int, Float64, Float64}[]
    for (number, (vm, va)) in reference
        if haskey(bus_lookup, number)
            row = bus_lookup[number]
            if bus_type[row, 1] == PSY.ACBusTypes.PQ
                @test vm != 1.0
                @test va != va_ref
                push!(seeded, (row, vm, va))
            end
        end
    end
    @test !isempty(seeded)

    @test load_outputs!(data, dir, sys) === data

    # The angles load relative to the VA of the REF bus, whose angle stays 0.0.
    magnitudes = PF.get_bus_magnitude(data)
    angles = PF.get_bus_angles(data)
    for (row, vm, va) in seeded
        @test magnitudes[row, 1] == vm
        @test angles[row, 1] == va - va_ref
    end
    # The loader seeds every angle but the REF bus's, and the magnitudes of PQ buses only.
    for (number, (vm, va)) in reference
        if haskey(bus_lookup, number)
            row = bus_lookup[number]
            if bus_type[row, 1] == PSY.ACBusTypes.REF
                @test angles[row, 1] == 0.0
            else
                @test angles[row, 1] == va - va_ref
            end
        end
    end
    return (sys, data, reference)
end

@testset "a parsed case loads" begin
    (sys, data, reference) = _test_case_loads(SOLVED_MATPOWER_CASE)
    @test Set(keys(PF.get_bus_lookup(data))) == Set(keys(reference))
end

@testset "a parsed case with a nonzero REF angle loads its angles relative to it" begin
    (_, unshifted, _) = _test_case_loads(SOLVED_MATPOWER_CASE)
    case = _shifted_angle_case(mktempdir(), 10.0)
    (_, va_ref) = _file_bus_voltages(case)
    @test va_ref == deg2rad(10.0)
    (_, data, _) = _test_case_loads(case)
    @test isapprox(PF.get_bus_angles(data), PF.get_bus_angles(unshifted); atol = 1e-12)
end

@testset "a parsed case with an isolated bus loads" begin
    case = _isolated_bus_case(mktempdir())
    (sys, data, reference) = _test_case_loads(case)
    isolated = [
        b for b in PSY.get_components(PSY.ACBus, sys) if
        PSY.get_bustype(b) == PSY.ACBusTypes.ISOLATED
    ]
    @test PSY.get_number.(isolated) == [3]
    @test Set(keys(PF.get_bus_lookup(data))) == Set([1, 2])
    @test haskey(reference, 3)
end

@testset "PFFP and PowerFlows describe the same entries alike" begin
    (dir, sys) = _write_case(SOLVED_MATPOWER_CASE)
    pffp_reader =
        IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    pffp_model = only(IS.get_models(IS.get_document(pffp_reader)))

    data = PowerFlowData(ACPowerFlow(), sys)
    solve_power_flow!(data)
    pf_dir = write_outputs(joinpath(mktempdir(), "artifact"), data, sys)
    pf_reader =
        IS.open_outputs_reader(pf_dir; check = PowerOutputSchemas.check_power_convention)
    pf_model = only(IS.get_models(IS.get_document(pf_reader)))

    time_axis_name(model) = IS.axis_name(first(IS.get_axes(model)))
    @test time_axis_name(pffp_model) == time_axis_name(pf_model)
    pffp_generator_datasets = [
        d for d in IS.get_datasets(pffp_model) if
        startswith(IS.get_entry_type(d), "PowerFlowGenerator")
    ]
    @test Set(IS.get_entry_type.(pffp_generator_datasets)) ==
          Set(["PowerFlowGeneratorActivePower", "PowerFlowGeneratorReactivePower"])

    for pffp in IS.get_datasets(pffp_model)
        entry = IS.get_entry_type(pffp)
        types = only(IS.component_column_types(pffp_model, pffp))
        matches = [
            d for d in IS.get_datasets(pf_model) if IS.get_entry_type(d) == entry &&
            only(IS.component_column_types(pf_model, d)) == types
        ]
        @test length(matches) == 1
        pf = only(matches)
        @testset "$(IS.get_name(pffp))" begin
            @test IS.get_name(pffp) == IS.get_name(pf)
            @test IS.get_axis_names(pffp) == IS.get_axis_names(pf)
            @test IS.get_entry_type(pffp) == IS.get_entry_type(pf)
            @test IS.get_quantity_kind(pffp) == IS.get_quantity_kind(pf)
            @test IS.get_unit_system(pffp) == IS.get_unit_system(pf)
            @test IS.get_units(pffp) == IS.get_units(pf)
            @test IS.get_dtype(pffp) == IS.get_dtype(pf)
            @test IS.component_column_types(pffp_model, pffp) ==
                  IS.component_column_types(pf_model, pf)
        end
    end

    # The case file rounds its solved generator powers to 0.01 per unit.
    @testset "both list the same generators with the same values" begin
        for pffp in pffp_generator_datasets
            axis = last(IS.get_axis_names(pffp))
            @test IS.get_labels(IS.read_axis_data(pf_reader, "model", axis)) ==
                  IS.get_labels(IS.read_axis_data(pffp_reader, "model", axis))
            (pffp_values, _) = IS.read_dataset(pffp_reader, "model", IS.get_name(pffp))
            (pf_values, _) = IS.read_dataset(pf_reader, "model", IS.get_name(pffp))
            @test isapprox(pf_values, pffp_values; atol = 1e-2)
        end
    end
end

@testset "the solver_stats rule follows the producer" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false)
    pf = ACPowerFlow(; time_steps = 2)
    unsolved = PowerFlowData(pf, sys)
    dir = write_outputs(mktempdir(), unsolved, sys)

    # PowerFlows wrote the artifact, so a missing table means damage.
    reader = IS.open_outputs_reader(dir)
    model = only(IS.get_models(IS.get_document(reader)))
    filter!(t -> IS.get_name(t) != "solver_stats", IS.get_tables(model))
    @test_throws r"holds no `solver_stats` table" load_outputs!(
        PowerFlowData(pf, sys), reader, sys,
    )

    # Another producer's power_flow model makes no claim, but a table it holds is checked.
    path = joinpath(dir, "outputs.json")
    text = read(path, String)
    other = replace(text, r"(\"package\"\s*:\s*)\"PowerFlows\"" => s"\1\"SomeOtherTool\"")
    @test other != text
    write(path, other)
    @test_throws r"did not converge" load_outputs!(PowerFlowData(pf, sys), dir, sys)
    @test load_outputs!(
        PowerFlowData(pf, sys), dir, sys; allow_unconverged = true,
    ) isa PowerFlowData
end

# The values of each machine in the machine datasets of the one-step artifact at `dir`, by
# entry and machine name.
function _listed_machine_values(dir::AbstractString)
    reader = IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    model = only(IS.get_models(IS.get_document(reader)))
    listed = Dict{Tuple{String, String}, Float64}()
    for dataset in IS.get_datasets(model)
        entry = IS.get_entry_type(dataset)
        if startswith(entry, "PowerFlowGenerator")
            (values, _) = IS.read_dataset(Float64, reader, "model", IS.get_name(dataset))
            axis = last(IS.get_axis_names(dataset))
            labels = IS.get_labels(IS.read_axis_data(reader, "model", axis))
            for (label, value) in zip(vec(labels), vec(values))
                listed[(entry, label)] = value
            end
        end
    end
    return listed
end

@testset "a parsed case loads only into a System on the base of the case" begin
    (dir, sys) = _write_case(SOLVED_MATPOWER_CASE)
    base = _file_base_power(SOLVED_MATPOWER_CASE)
    @test base == 50.0
    @test PSY.get_base_power(sys, u"NU") == base
    reader = IS.open_outputs_reader(dir; check = PowerOutputSchemas.check_power_convention)
    settings = IS.get_settings(only(IS.get_models(IS.get_document(reader))))
    @test settings["base_power"] == base
    settings["base_power"] = 2 * base
    @test_throws Regex("base_power $(2 * base), but the system has base_power $base") load_outputs!(
        PowerFlowData(ACPowerFlow(), sys), reader, sys)
end

const _Q_ENTRY = "PowerFlowGeneratorReactivePower"
const _P_ENTRY = "PowerFlowGeneratorActivePower"

if pffp_writes_machine_rows()
    @testset "a parsed case starts each machine without a setpoint at its row" begin
        (dir, sys) = _write_case(joinpath(TEST_DATA_DIR, "14_bus.raw"))
        listed = _listed_machine_values(dir)
        # Bus 3 holds the voltage setpoint that a machine elsewhere would regulate it to.
        # The row of its own machine does not change that target.
        bus3 = only(b for b in PSY.get_components(PSY.ACBus, sys) if PSY.get_number(b) == 3)
        @test PSY.get_voltage_setpoint(bus3) != 1.03
        PSY.set_voltage_setpoint!(bus3, 1.03)
        data = PowerFlowData(ACPowerFlow(), sys)
        start = PF.initial_bus_types(data, sys)
        load_outputs!(data, dir, sys)
        reactive = PF.get_bus_reactive_power_injections(data)
        active = PF.get_bus_active_power_injections(data)
        n_swing = 0
        for gen in PSY.get_components(PSY.ThermalStandard, sys)
            name = PSY.get_name(gen)
            row = _row(data, PSY.get_number(PSY.get_bus(gen)))
            @test start[row] in (PSY.ACBusTypes.PV, PSY.ACBusTypes.REF)
            @test !PF._has_reactive_setpoint(gen)
            @test isapprox(reactive[row, 1], listed[(_Q_ENTRY, name)]; atol = 1e-12)
            if PF._has_active_setpoint(gen)
                @test active[row, 1] == PSY.get_active_power_setpoint(gen, u"SU")
            else
                @test start[row] == PSY.ACBusTypes.REF
                @test isapprox(active[row, 1], listed[(_P_ENTRY, name)]; atol = 1e-12)
                n_swing += 1
            end
        end
        @test n_swing == 1
        row3 = _row(data, 3)
        @test PF.get_bus_type(data)[row3, 1] == PSY.ACBusTypes.PV
        @test PF.get_bus_magnitude(data)[row3, 1] == 1.03
        @test PF.get_bus_voltage_setpoint(data)[row3, 1] == 1.03
    end

    @testset "a parsed case with a machine at a PQ bus loads; an unavailable or missing machine's row throws" begin
        (dir, sys) = _write_case(joinpath(TEST_DATA_DIR, "matpower_generators.m"))
        listed = _listed_machine_values(dir)
        # The only machine at PV bus 4 is out of service, so the bus becomes PQ.
        pf = ACPowerFlow(; correct_bustypes = true)
        data = PowerFlowData(pf, sys)
        (ref, pv, pq) = (_row(data, 1), _row(data, 2), _row(data, 3))
        @test PF.get_bus_type(data)[pq, 1] == PSY.ACBusTypes.PQ
        @test haskey(listed, (_Q_ENTRY, "gen-3"))
        reactive = copy(PF.get_bus_reactive_power_injections(data))
        active = copy(PF.get_bus_active_power_injections(data))
        load_outputs!(data, dir, sys)
        @test PF.get_bus_reactive_power_injections(data)[ref, 1] ==
              listed[(_Q_ENTRY, "gen-1")]
        @test PF.get_bus_active_power_injections(data)[ref, 1] ==
              listed[(_P_ENTRY, "gen-1")]
        @test PF.get_bus_reactive_power_injections(data)[pv, 1] ==
              listed[(_Q_ENTRY, "gen-2")]
        rest = setdiff(axes(reactive, 1), [ref, pv])
        @test PF.get_bus_reactive_power_injections(data)[rest, :] == reactive[rest, :]
        rest = setdiff(axes(active, 1), [ref])
        @test PF.get_bus_active_power_injections(data)[rest, :] == active[rest, :]

        gen2 = PSY.get_component(PSY.ThermalStandard, sys, "gen-2")
        PSY.set_available!(gen2, false)
        @test_throws r"lists ThermalStandard gen-2 at bus .*unavailable" load_outputs!(
            PowerFlowData(pf, sys), dir, sys)
        PSY.set_available!(gen2, true)
        PSY.remove_component!(sys, PSY.get_component(PSY.ThermalStandard, sys, "gen-3"))
        @test_throws r"lists ThermalStandard gen-3, which the System does not hold" load_outputs!(
            PowerFlowData(pf, sys), dir, sys)
    end
else
    @info "Skipping the machine-row tests of parsed cases: the installed PowerFlowFileParser writes no machine datasets."
end

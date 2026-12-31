# The v35 solution-record block exactly as PowerFlows wrote it before the block carried
# any solve information. An export with no solve attached must still produce this, byte
# for byte, or every existing v35 export changes.
const SOLUTION_RECORDS_GOLDEN_DEFAULT = """GENERAL, THRSHZ=0.0001, PQBRAK=0.7, BLOWUP=5.0, MaxIsolLvls=4, CAMaxReptSln=20, ChkDupCntLbl=0
GAUSS, ITMX=100, ACCP=1.6, ACCQ=1.6, ACCM=1.0, TOL=0.0001
NEWTON, ITMXN=20, ACCN=1.0, TOLN=0.1, VCTOLQ=0.1, VCTOLV=0.00001, DVLIM=0.99, NDVFCT=0.99
ADJUST, ADJTHR=0.005, ACCTAP=1.0, TAPLIM=0.05, SWVBND=100.0, MXTPSS=99, MXSWIM=10
TYSL, ITMXTY=20, ACCTY=1.0, TOLTY=0.00001
SOLVER,     , ACTAPS=0, AREAIN=0, PHSHFT=0, DCTAPS=0, SWSHNT=0, FLATST=0, VARLIM=0, NONDIV=0
RATING, 1, "RATE1 ", "RATING SET 1                    "
RATING, 2, "RATE2 ", "RATING SET 2                    "
RATING, 3, "RATE3 ", "RATING SET 3                    "
RATING, 4, "RATE4 ", "RATING SET 4                    "
RATING, 5, "RATE5 ", "RATING SET 5                    "
RATING, 6, "RATE6 ", "RATING SET 6                    "
RATING, 7, "RATE7 ", "RATING SET 7                    "
RATING, 8, "RATE8 ", "RATING SET 8                    "
RATING, 9, "RATE9 ", "RATING SET 9                    "
RATING,10, "RATE10", "RATING SET 10                   "
RATING,11, "RATE11", "RATING SET 11                   "
RATING,12, "RATE12", "RATING SET 12                   "
"""

_write_records(pf, params; base_power = 100.0) =
    sprint(io -> PF.write_solution_records(io, pf, params, base_power))

@testset "No solve attached writes the format defaults byte for byte" begin
    @test _write_records(nothing, nothing) == SOLUTION_RECORDS_GOLDEN_DEFAULT
end

@testset "Decimal rendering avoids scientific notation" begin
    # `string(1e-5)` is "1.0e-5", which would silently reformat records the writer
    # otherwise passes through unchanged.
    @test PF._decimal_string(1e-5) == "0.00001"
    @test PF._decimal_string(1e-7) == "0.0000001"
    @test PF._decimal_string(1.5e-5) == "0.000015"
    @test PF._decimal_string(0.1) == "0.1"
    @test PF._decimal_string(5.0) == "5.0"
    @test PF._decimal_string(100.0) == "100.0"
    @test PF._decimal_string(12) == "12"
end

@testset "A solve maps onto the solution records" begin
    params = SolutionParameters(;
        tol = 1e-6,
        maxIterations = 30,
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
        net_interchange_control = true,
        dc_warm_start = true,
    )
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = params)
    v = PF.solution_record_values(pf, PF.get_solution_parameters(pf), 100.0)

    @test v.solver == PF.SOLUTION_RECORD_SOLVER_FULL_NEWTON
    @test v.itmxn == 30
    # PowerFlows works in per unit; the record is a MW/MVAr mismatch.
    @test v.toln ≈ 1e-4
    @test v.actaps == 1
    @test v.swshnt == 1
    @test v.areain == 1
    @test v.varlim == 0     # limits applied
    @test v.flatst == 1
    # No PowerFlows counterpart exists for either.
    @test v.phshft == 0
    @test v.dctaps == 0

    text = _write_records(pf, PF.get_solution_parameters(pf))
    @test occursin("ACTAPS=1", text)
    @test occursin("AREAIN=1", text)
    @test occursin("SWSHNT=1", text)
    @test occursin("TOLN=0.0001", text)
    @test occursin("ITMXN=30", text)
    @test occursin("FNSL", text)
end

@testset "Reactive limits and the iteration budget follow the solver" begin
    off = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(; check_reactive_power_limits = false),
    )
    # -1 is the format's "ignore the limits".
    @test PF.solution_record_values(off, PF.get_solution_parameters(off), 100.0).varlim ==
          -1
    # An unset cap reports the solver's own default rather than the format's.
    @test PF.solution_record_values(off, PF.get_solution_parameters(off), 100.0).itmxn ==
          PF.DEFAULT_NR_MAX_ITER

    fd = ACPolarPowerFlow{FastDecoupledACPowerFlow}()
    v = PF.solution_record_values(fd, PF.get_solution_parameters(fd), 100.0)
    @test v.solver == PF.SOLUTION_RECORD_SOLVER_DECOUPLED
    @test v.itmxn == PF.DEFAULT_FD_MAX_ITER
    @test v.nondiv == 1  # non-divergent backtracking is the fast-decoupled default
    @test v.dvlim == PF.DEFAULT_FD_DVLIM
end

@testset "Reading solution records back" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io)
        print(io, SOLUTION_RECORDS_GOLDEN_DEFAULT)
        println(io, "0 / END OF SYSTEM-WIDE DATA, BEGIN BUS DATA")
        println(io, "1, 'BUS 1', 230.0, 3, 1, 1, 1, 1.0, 0.0")
    end

    v = PF.read_solution_records(path)
    @test !isnothing(v)
    @test v.itmxn == 20
    @test v.toln == 0.1
    @test v.solver == ""
    @test v.varlim == 0
    @test v.areain == 0

    params = read_solution_parameters(path)
    @test params.tol ≈ 0.1 / 100.0
    @test params.maxIterations == 20
    @test params.check_reactive_power_limits    # VARLIM=0 applies the limits
    @test params.device_control === PF.LockedControl()
    @test !params.net_interchange_control

    # A v34 file has the same block.
    v34 = joinpath(dir, "v34.raw")
    write(v34, replace(read(path, String), r"^0, 100\.0, 35" => "0, 100.0, 34"))
    @test read_solution_parameters(v34).maxIterations == 20

    # A v33 file carries no solution records at all.
    @test isnothing(read_solution_parameters(joinpath(TEST_DATA_DIR, "14_bus.raw")))

    # A v35 file whose block is absent is not read as bus data.
    bare = joinpath(dir, "bare.raw")
    open(bare, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io, "1, 'BUS 1', 230.0, 3, 1, 1, 1, 1.0, 0.0")
    end
    @test isnothing(read_solution_parameters(bare))
end

@testset "Solution records round trip through the file" begin
    params = SolutionParameters(;
        tol = 1e-6,
        maxIterations = 30,
        check_reactive_power_limits = true,
        device_control = PF.DiscreteControl(),
        net_interchange_control = true,
    )
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; solution_parameters = params)

    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io)
        PF.write_solution_records(io, pf, params, 100.0)
        println(io, "0 / END OF SYSTEM-WIDE DATA, BEGIN BUS DATA")
    end

    recovered = read_solution_parameters(path)
    @test recovered.tol ≈ params.tol
    @test recovered.maxIterations == params.maxIterations
    @test recovered.check_reactive_power_limits
    @test recovered.device_control === PF.DiscreteControl()
    @test recovered.net_interchange_control
    @test recovered.tie_definition === PF.LinesOnly()

    written = _write_records(pf, params)
    reparsed = PF.read_solution_records(path)
    @test sprint(io -> PF.write_solution_records(io, nothing, nothing, 100.0)) ==
          SOLUTION_RECORDS_GOLDEN_DEFAULT
    @test reparsed == PF.solution_record_values(pf, params, 100.0)
    @test occursin("ITMXN=30", written)
end

@testset "Unrecognized records and quoted labels survive the reader" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io, "@! a comment line")
        println(io, "FUTURERECORD, SOMETHING=1")
        println(io, "NEWTON, ITMXN=42, TOLN=0.5, UNKNOWNFIELD=9")
        println(io, "RATING, 1, \"RATE1 \", \"A LABEL, WITH A COMMA\"")
        println(io, "0 / END")
    end
    v = PF.read_solution_records(path)
    @test v.itmxn == 42
    @test v.toln == 0.5
end

@testset "A non-blank second title line does not hide the solution-record block" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io, "2024, SUMMER PEAK")  # a bare leading integer, unlike a blank title line
        print(io, SOLUTION_RECORDS_GOLDEN_DEFAULT)
        println(io, "0 / END OF SYSTEM-WIDE DATA, BEGIN BUS DATA")
    end
    v = PF.read_solution_records(path)
    @test !isnothing(v)
    @test v.itmxn == 20
end

@testset "FLATST is parsed but not applied; PowerFlows' own default stands" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io)
        println(
            io,
            "SOLVER, FNSL, ACTAPS=0, AREAIN=0, PHSHFT=0, DCTAPS=0, SWSHNT=0, " *
            "FLATST=0, VARLIM=0, NONDIV=0",
        )
        println(io, "0 / END")
    end
    v = PF.read_solution_records(path)
    @test v.flatst == 0  # the raw record field is still parsed
    params = read_solution_parameters(path)
    @test params.dc_warm_start == SolutionParameters().dc_warm_start
end

@testset "A file with FDNS keeps its device control" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, 100.0, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io)
        println(
            io,
            "SOLVER, FDNS, ACTAPS=1, AREAIN=0, PHSHFT=0, DCTAPS=0, SWSHNT=1, " *
            "FLATST=0, VARLIM=0, NONDIV=0",
        )
        println(io, "0 / END")
    end
    params = read_solution_parameters(path)
    @test params.device_control === PF.DiscreteControl()
    @test PF.get_device_control(ACPowerFlow(; solution_parameters = params)) ===
          PF.DiscreteControl()
    FD = ACPowerFlow{FastDecoupledACPowerFlow}
    @test_throws r"LockedControl" FD(; solution_parameters = params)
    fd = FD(; solution_parameters = params, device_control = PF.LockedControl())
    @test PF.get_device_control(fd) === PF.LockedControl()
end

@testset "THRSHZ sets the lines that join their buses" begin
    path = joinpath(mktempdir(), "case.raw")
    write_case(general) =
        write(path, "0, 100.0, 35, 0, 1, 60.0\na case\n\n$(general)0 / END\n")
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.0, 0.0003, 0.0)
    _add_simple_line!(sys, b2, b3, 0.0, 0.1, 0.0)
    for (general, n_buses) in (
        ("GENERAL, THRSHZ=0.0003\n", 2), ("GENERAL, THRSHZ=0.00029\n", 3), ("", 3),
        ("GENERAL, THRSHZ=0.0\n", 3),
    )
        write_case(general)
        pf = ACPowerFlow(;
            network_reductions = PNM.NetworkReduction[read_zero_impedance_reduction(path)],
        )
        @test length(PF.get_bus_lookup(PowerFlowData(pf, sys))) == n_buses
    end
    write_case("")
    for (r, x, n_buses) in ((1e-7, 4e-7, 2), (1e-7, 1e-4, 2), (1e-6, 4e-7, 3))
        line = first(l for l in get_components(Line, sys) if PSY.get_x(l, u"SU") < 0.01)
        PSY.set_x!(line, x * u"SU")
        PSY.set_r!(line, r * u"SU")
        pf = ACPowerFlow(;
            network_reductions = PNM.NetworkReduction[read_zero_impedance_reduction(path)],
        )
        @test length(PF.get_bus_lookup(PowerFlowData(pf, sys))) == n_buses
    end
end

@testset "A small THRSHZ keeps a line with a larger reactance" begin
    path = joinpath(mktempdir(), "case.raw")
    write(path, "0, 100.0, 35, 0, 1, 60.0\na case\n\nGENERAL, THRSHZ=1e-7\n0 / END\n")
    reduction = read_zero_impedance_reduction(path)
    threshold = PNM.get_susceptance_threshold(reduction)
    @test inv(5e-7) < threshold
    @test inv(1e-7) >= threshold
    for thrshz in ("1e-7", "5e-7", "1e-6")
        write(
            path,
            "0, 100.0, 35, 0, 1, 60.0\na case\n\nGENERAL, THRSHZ=$thrshz\n0 / END\n",
        )
        small = read_zero_impedance_reduction(path)
        floor = PNM.get_minimum_retained_impedance(small)
        # A line with r = x = 0 joins its buses.
        @test abs(PNM._series_admittance(0.0, 0.0, floor)) >=
              PNM.get_susceptance_threshold(small)
    end
    write(path, "0, 100.0, 35, 0, 1, 60.0\na case\n\nGENERAL, THRSHZ=0.0001\n0 / END\n")
    @test PNM.get_susceptance_threshold(read_zero_impedance_reduction(path)) ===
          (1 - 1e-9) / hypot(1e-4, 0.9e-6)
end

@testset "An unparseable case SBASE errors instead of defaulting to 100 MVA" begin
    dir = mktempdir()
    path = joinpath(dir, "case.raw")
    open(path, "w") do io
        println(io, "0, notanumber, 35, 0, 1, 60.0")
        println(io, "a case")
        println(io)
        print(io, SOLUTION_RECORDS_GOLDEN_DEFAULT)
        println(io, "0 / END")
    end
    @test_throws ErrorException read_solution_parameters(path)
end

@testset "AREAIN=2 reads as tie lines and loads" begin
    values = PF.SolutionRecordValues(; areain = 2)
    @test PF.solution_parameters(values, 100.0).tie_definition === PF.LinesAndLoads()
    @test PF.solution_parameters(
        PF.SolutionRecordValues(; areain = 1),
        100.0,
    ).tie_definition === PF.LinesOnly()
end

@testset "FLATST is 1 when a flat_start_stage implies the DC warm start" begin
    for (stage, flatst) in (
        (PF.FlatStartStage.GA, 1),
        (PF.FlatStartStage.FDNR, 1),
        (PF.FlatStartStage.NONE, 0),
    )
        pf = ACPowerFlow(; dc_warm_start = false, flat_start_stage = stage)
        values = PF.solution_record_values(pf, PF.get_solution_parameters(pf), 100.0)
        @test values.flatst == flatst
    end
end

test_psse_export_dir = joinpath(BASE_DIR, "test", "test_exports")
isdir(test_psse_export_dir) && rm(test_psse_export_dir; recursive = true)

function _log_assert(result, msg, comparison_name)
    result ||
        @error "Failed check: $(string(msg))$(isnothing(comparison_name) ? "" :  " ($comparison_name)")"
    return result
end
"""
If the expression is false, log an error; in any case, pass through the result of the
expression. Optionally accepts a name to include in the error log.
"""
macro log_assert(ex, comparison_name = nothing)
    return :(_log_assert($(esc(ex)), $(string(ex)), $(esc(comparison_name))))
end

"""
Compare the two dataframes by column. Specify tolerances using kwargs; tolerances default to
default_tol. If tolerance is `nothing`, skip that column. Otherwise, if the column is
floating point, compare element-wise with `isapprox(atol = tolerance)`; if not, test strict
equality element-wise. Optionally accepts a name to include in any failure logs.
"""
function compare_df_within_tolerance(
    comparison_name::String,
    df1::DataFrame,
    df2::DataFrame,
    default_tol = SYSTEM_REIMPORT_COMPARISON_TOLERANCE;
    kwargs...,
)
    result = true
    n_rows_match = (@log_assert size(df1, 1) == size(df2, 1) comparison_name)
    result &= n_rows_match
    result &= (@log_assert names(df1) == names(df2) comparison_name)
    result &= (@log_assert eltype.(eachcol(df1)) == eltype.(eachcol(df2)) comparison_name)
    n_rows_match || return result  # Can't compare the cols if number of rows doesn't match
    for (colname, my_eltype, col1, col2) in
        zip(names(df1), eltype.(eachcol(df1)), eachcol(df1), eachcol(df2))
        my_tol = (Symbol(colname) in keys(kwargs)) ? kwargs[Symbol(colname)] : default_tol
        isnothing(my_tol) && continue
        inner_result = if (my_eltype <: AbstractFloat)
            all(isapprox.(col1, col2; atol = my_tol))
        else
            all(IS.isequivalent.(col1, col2))
        end
        inner_result ||
            (@error "Mismatch on $colname$((my_eltype <: AbstractFloat) ? ", max discrepancy $(maximum(abs.(col2 - col1)))" : "") ($comparison_name)")
        result &= inner_result
    end
    return result
end

compare_df_within_tolerance(
    df1::DataFrame,
    df2::DataFrame,
    default_tol = SYSTEM_REIMPORT_COMPARISON_TOLERANCE;
    kwargs...,
) = compare_df_within_tolerance("unnamed", df1, df2, default_tol; kwargs...)

# If we have a name like "Bus1-Bus2-OtherInfo," reverse it to "Bus2-Bus1-OtherInfo"
function reverse_composite_name(name::String)
    parts = split(name, "-")
    (length(parts) > 2) || return name
    return join([parts[2], parts[1], parts[3:end]...], "-")
end

loose_system_match_fn(a::Float64, b::Float64) =
    isapprox(a, b; atol = SYSTEM_REIMPORT_COMPARISON_TOLERANCE,
        rtol = SYSTEM_REIMPORT_RELATIVE_TOLERANCE) || IS.isequivalent(a, b)
loose_system_match_fn(a, b) = IS.isequivalent(a, b)

"""PSS/E's COD field has no spelling for `UNDEFINED`, so an unset control objective exports
blank and re-parses as `FIXED`. Every other objective round-trips exactly."""
function expected_reimported_objective(objective::PSY.TransformerControlObjective.Value)
    if objective == PSY.TransformerControlObjective.UNDEFINED
        return PSY.TransformerControlObjective.FIXED
    end
    return objective
end

# The control bands follow the same lossy mapping: a re-imported `FIXED` circuit carries the
# PSS/E (0.9, 1.1) default for a band the original never set. Any other change is an export bug.
const _CIRCUIT_CONTROL_BANDS = (
    PSY.get_tap_ratio_limits,
    PSY.get_phase_angle_limits,
    PSY.get_controlled_voltage_limits,
    circuit -> PSY.get_controlled_reactive_power_flow_limits(circuit, u"NU"),
    circuit -> PSY.get_controlled_active_power_flow_limits(circuit, u"NU"),
)
_band_round_trips(::Any, ::Nothing, ::Nothing) = true
_band_round_trips(::Any, ::Nothing, band) = band == (min = 0.9, max = 1.1)
function _band_round_trips(getter, original, actual)
    if isapprox(original.min, actual.min; atol = 1e-6) &&
       isapprox(original.max, actual.max; atol = 1e-6)
        return true
    end
    @error "$(getter) did not round-trip: expected $original, got $actual"
    return false
end

function _circuit_objective_round_trips(
    circuit1::PSY.TransformerCircuit,
    circuit2::PSY.TransformerCircuit,
)
    original = PSY.get_control_objective(circuit1)
    actual = PSY.get_control_objective(circuit2)
    # This helper also compares a system against itself, where nothing was exported and the
    # objective is untouched. So accept the original, or the one documented lossy mapping a
    # re-import applies. Any other objective is a genuine COD export bug.
    if actual != original && actual != expected_reimported_objective(original)
        @error "control_objective did not round-trip: expected $original or \
            $(expected_reimported_objective(original)), got $actual"
        return false
    end
    result = true
    for getter in _CIRCUIT_CONTROL_BANDS
        result &= _band_round_trips(getter, getter(circuit1), getter(circuit2))
    end
    return result
end

# `compare_systems_loosely` excludes `:control_objective` because `IS.compare_values` matches
# exclusions by field name recursively, so it cannot express the asymmetric UNDEFINED→FIXED
# mapping. These methods restore the check as an explicit contract, so a genuine COD export
# bug on any of the other objectives still fails the round trip. Both arities are checked at
# the `TransformerCircuit` level, since that is where the objective lives.
_control_objectives_round_trip(comp1, comp2) = true

_control_objectives_round_trip(
    tx1::PSY.TwoWindingTransformer,
    tx2::PSY.TwoWindingTransformer,
) = _circuit_objective_round_trips(PSY.get_circuit(tx1), PSY.get_circuit(tx2))

function _control_objectives_round_trip(
    tx1::PSY.ThreeWindingTransformer,
    tx2::PSY.ThreeWindingTransformer,
)
    result = true
    for (circuit1, circuit2) in zip(PSY.get_circuits(tx1), PSY.get_circuits(tx2))
        result &= _circuit_objective_round_trips(circuit1, circuit2)
    end
    return result
end

function compare_systems_loosely(sys1::PSY.System, sys2::PSY.System;
    bus_name_mapping = Dict{String, String}(),
    include_types = [
        PSY.ACBus,
        PSY.Arc,
        PSY.Area,
        PSY.DiscreteControlledACBranch,
        PSY.FACTSControlDevice,
        PSY.FixedAdmittance,
        PSY.InterruptibleStandardLoad,
        PSY.Line,
        PSY.LoadZone,
        PSY.StandardLoad,
        PSY.SwitchedAdmittance,
        PSY.ThermalStandard,
        PSY.ThreeWindingTransformer,
        PSY.TwoTerminalLCCLine,
        PSY.TwoTerminalVSCLine,
        PSY.TwoWindingTransformer,
    ],
    # TODO when possible, don't exclude so many fields
    exclude_fields = Set([
        :ext,
        :ramp_limits,
        :time_limits,
        :services,
        :angle_limits,
        :control_objective_primary,
    ]),
    exclude_fields_for_type = Dict(
        PSY.ThermalStandard => Set([
            :prime_mover_type,
            :rating,
            :fuel,
            :dynamic_injector,
            :operation_cost,
        ]),
        PSY.LoadZone => Set([
            :peak_active_power,
            :peak_reactive_power,
        ]),
        PSY.Line => Set([
            :active_power_flow,
            :reactive_power_flow,
        ]),
        PSY.TwoWindingTransformer => Set([
            :active_power_flow,
            :reactive_power_flow,
            # PSS/E's COD field can't spell "no control block" (`UNDEFINED`), so it exports
            # blank and re-parses as `FIXED`. Excluded here only because IS matches
            # exclusions by name recursively; `_control_objectives_round_trip` asserts the
            # exact mapping instead, so the other objectives are still checked. The control
            # bands follow the same mapping and are checked there too.
            :control_objective,
            :tap_ratio_limits,
            :phase_angle_limits,
            :controlled_voltage_limits,
            :controlled_reactive_power_flow_limits,
            :controlled_active_power_flow_limits,
        ]),
        PSY.ThreeWindingTransformer => Set([
            :active_power_flow,
            :reactive_power_flow,
            :rating,  # TODO why don't ratings match?
            :control_objective,  # same UNDEFINED→FIXED mapping; see the 2W note above
            :tap_ratio_limits,
            :phase_angle_limits,
            :controlled_voltage_limits,
            :controlled_reactive_power_flow_limits,
            :controlled_active_power_flow_limits,
        ]),
        # PSS/E's two-terminal DC records do not contain PSY's active/reactive power limit
        # tuples, so those fields cannot be recovered by a raw-file round trip.
        PSY.TwoTerminalLCCLine => Set([
            :active_power_limits_from,
            :active_power_limits_to,
            :reactive_power_limits_from,
            :reactive_power_limits_to,
        ]),
        # PowerFlowFileParser does not preserve the v33 FACTS SHMX/TRMX fields during
        # re-import; both PSY fields are reconstructed from the parser's 9999.0 default.
        PSY.FACTSControlDevice => Set([:max_shunt_current, :max_reactive_power]),
    ),
    generator_comparison_fns = [  # TODO rating
        PSY.get_name,
        PSY.get_bus,
        PSY.get_active_power,
        PSY.get_reactive_power,
        PSY.get_base_power,
    ],
    ignore_name_order = true,
    ignore_extra_of_type = Union{PSY.ThermalStandard, PSY.StaticLoad},
    exclude_reactive_power = false)
    result = true
    if exclude_reactive_power
        push!(exclude_fields, :reactive_power)
        generator_comparison_fns =
            filter(!=(PSY.get_reactive_power), generator_comparison_fns)
    end

    # Compare system-level metadata here; components are compared below.
    result &= IS.compare_values(sys1, sys2; exclude = [:data, :internal])

    # Compare the components by concrete type
    for my_type in include_types
        !isconcretetype(my_type) &&
            throw(ArgumentError("All `include_types` must be concrete, got $my_type"))

        names1 = collect(PSY.get_name.(PSY.get_components(my_type, sys1)))
        predicted_names2 = replace.(names1, bus_name_mapping...)
        actual_names2 = collect(PSY.get_name.(PSY.get_components(my_type, sys2)))

        if ignore_name_order
            for (i, predicted) in enumerate(predicted_names2)
                if !(predicted in actual_names2) &&
                   reverse_composite_name(predicted) in actual_names2
                    @info "Reversing name $predicted"
                    predicted_names2[i] = reverse_composite_name(predicted)
                end
            end
        end

        if my_type <: ignore_extra_of_type
            if !isempty(setdiff(predicted_names2, actual_names2))
                @error "Predicting generator names that do not exist for $my_type"
                result = false
            end
            (Set(predicted_names2) != Set(actual_names2)) &&
                @warn "Predicted $my_type names are a strict subset of actual $my_type names"
        else
            if Set(predicted_names2) != Set(actual_names2)
                @error "Predicted names do not match actual names for $my_type"
                @error "Predicted: $(sort(collect(Set(predicted_names2))))"
                @error "Actual: $(sort(collect(Set(actual_names2))))"
                result = false
            end
        end

        tr3w_starbuses =
            PSY.get_name.(
                PSY.get_star_bus.(
                    PSY.get_components(PSY.ThreeWindingTransformer, sys1)
                )
            )
        my_excludes =
            union(Set(exclude_fields), get(exclude_fields_for_type, my_type, Set()))
        for (name1, name2) in zip(names1, predicted_names2)
            (name2 in actual_names2) || continue
            # Do not compare starbuses of 3-winding transformers
            (name1 in tr3w_starbuses || name2 in tr3w_starbuses) && continue
            comp1 = PSY.get_component(my_type, sys1, name1)
            comp2 = PSY.get_component(my_type, sys2, name2)
            @assert !isnothing(comp2) comp2

            comparison = IS.compare_values(
                loose_system_match_fn,
                comp1,
                comp2;
                exclude = my_excludes,
            )
            objectives_ok = _control_objectives_round_trip(comp1, comp2)
            result &= comparison & objectives_ok
            if !comparison || !objectives_ok
                @error "Mismatched component LHS: $comp1"
                @error "Mismatched component RHS: $comp2"
            end
        end
    end

    # Extra checks for other types of generators
    GenLike = Union{Generator, Source, Storage}
    gen1_names = sort(PSY.get_name.(PSY.get_components(GenLike, sys1)))
    gen2_names = sort(PSY.get_name.(PSY.get_components(GenLike, sys2)))
    if gen1_names != gen2_names
        @error "Predicted Generator/Source/Storage names do not match actual generator names"
        @error "Predicted: $gen1_names"
        @error "Actual: $gen2_names"
        result = false
    end
    gen_common_names = intersect(gen1_names, gen2_names)
    for (gen1, gen2) in zip(
        PSY.get_component.(GenLike, [sys1], gen_common_names),
        PSY.get_component.(GenLike, [sys2], gen_common_names),
    )
        # Skip pairs we've already compared
        # e.g., if they're both ThermalStandards, we've already compared them
        any(Union{typeof(gen1), typeof(gen2)} .<: include_types) && continue
        for comp_fn in generator_comparison_fns
            comparison = IS.compare_values(
                loose_system_match_fn,
                comp_fn(gen1),
                comp_fn(gen2);
                exclude = exclude_fields,
            )
            result &= comparison
            if !comparison
                @error "Generator $(get_name(gen1)) mismatch on $comp_fn: $(comp_fn(gen1)) vs. $(comp_fn(gen2))"
            end
        end
    end
    return result
end

function test_power_flow(
    pf::ACPowerFlow{<:ACPowerFlowSolverType},
    sys1::System,
    sys2::System;
    exclude_reactive_flow = false,
)
    pf_with_bustypes = ACPowerFlow{typeof(pf).parameters[1]}(; correct_bustypes = true)
    result1 = solve_power_flow(pf_with_bustypes, sys1)
    result2 = solve_power_flow(pf_with_bustypes, sys2)
    reactive_power_tol = if exclude_reactive_flow
        nothing
    else
        POWERFLOW_COMPARISON_TOLERANCE
    end
    @test compare_df_within_tolerance("bus_results", result1["bus_results"],
        result2["bus_results"], POWERFLOW_COMPARISON_TOLERANCE;
        Q_gen = reactive_power_tol, Q_net = reactive_power_tol)
    @test compare_df_within_tolerance("flow_results",
        sort(result1["flow_results"], names(result1["flow_results"])[2:end]),
        sort(result2["flow_results"], names(result2["flow_results"])[2:end]),
        POWERFLOW_COMPARISON_TOLERANCE; line_name = nothing, Q_to_from = reactive_power_tol,
        Q_from_to = reactive_power_tol, Q_losses = reactive_power_tol)
end

function test_power_flow(
    pf::DCPowerFlow,
    sys1::System,
    sys2::System,
)
    pf_with_bustypes = DCPowerFlow(; correct_bustypes = true)
    result1 = solve_power_flow(pf_with_bustypes, sys1, PF.FlowReporting.ARC_FLOWS)
    result2 = solve_power_flow(pf_with_bustypes, sys2, PF.FlowReporting.ARC_FLOWS)
    @test compare_df_within_tolerance("bus_results", result1["1"]["bus_results"],
        result2["1"]["bus_results"], POWERFLOW_COMPARISON_TOLERANCE)
    @test compare_df_within_tolerance("flow_results",
        sort(result1["1"]["flow_results"], names(result1["1"]["flow_results"])[2:end]),
        sort(result2["1"]["flow_results"], names(result2["1"]["flow_results"])[2:end]),
        POWERFLOW_COMPARISON_TOLERANCE; line_name = nothing)
end

# Exercise PSCB's ability to parse a PSS/E System from a filename and a metadata dict.
# The `System(::AbstractString, ::Dict)` method is defined in PSCB's
# `parsers/psse_metadata_reimport.jl`.
function read_system_with_metadata(raw_path, metadata_path)
    # PSCB's re-import constructor requires a concrete Dict, and `JSON.parsefile` returns a
    # `JSON.Object` unless given a `dicttype`.
    md = JSON.parsefile(metadata_path; dicttype = Dict{String, Any})
    sys = System(raw_path, md)
    return sys
end

# Exercise automatic export-path discovery while keeping metadata conversion in the helper
# above. PSCB's one-argument convenience method passes a `JSON.Object` directly to System.
function read_system_with_metadata(export_subdir)
    raw_path, metadata_path = get_psse_export_paths(export_subdir)
    return read_system_with_metadata(raw_path, metadata_path)
end

function test_psse_round_trip(
    pf::ACPowerFlow{<:ACPowerFlowSolverType},
    sys::System,
    exporter::PSSEExporter,
    scenario_name::AbstractString,
    export_location::AbstractString;
    do_power_flow_test = true,
    exclude_reactive_flow = false,
)
    raw_path, metadata_path =
        get_psse_export_paths(joinpath(export_location, scenario_name))

    write_export(exporter, scenario_name; overwrite = true)
    @test isfile(raw_path)
    @test isfile(metadata_path)

    sys2 = read_system_with_metadata(raw_path, metadata_path)
    @test compare_systems_loosely(sys, sys2)
    do_power_flow_test &&
        test_power_flow(pf, sys, sys2; exclude_reactive_flow = exclude_reactive_flow)
end

function test_psse_round_trip(
    pf::DCPowerFlow,
    sys::System,
    exporter::PSSEExporter,
    scenario_name::AbstractString,
    export_location::AbstractString;
    do_power_flow_test = true,
)
    raw_path, metadata_path =
        get_psse_export_paths(joinpath(export_location, scenario_name))

    write_export(exporter, scenario_name; overwrite = true)
    @test isfile(raw_path)
    @test isfile(metadata_path)

    sys2 = read_system_with_metadata(raw_path, metadata_path)
    @test compare_systems_loosely(sys, sys2)
    do_power_flow_test &&
        test_power_flow(pf, sys, sys2)
end

"Test that the two raw files are exactly identical and the two metadata files parse to identical JSON"
function test_psse_export_strict_equality(
    raw1,
    metadata1,
    raw2,
    metadata2;
    exclude_metadata_keys = ["case_name"],
    exclude_export_settings_keys = ["original_name"],
)
    parsed1 = JSON.parsefile(metadata1; dicttype = Dict{String, Any})
    parsed2 = JSON.parsefile(metadata2; dicttype = Dict{String, Any})
    case_name1 = parsed1["case_name"]
    case_name2 = parsed2["case_name"]

    open(raw1, "r") do handle1
        open(raw2, "r") do handle2
            # `countlines` reads a handle to EOF; comparing lengths from the same
            # `readlines` vectors (rather than `countlines` first) is what makes the
            # per-line comparison below see anything at all. The case-identification
            # record carries the export's own name and a `write_comments` header carries
            # a wall-clock timestamp; both legitimately differ between calls, mirroring
            # `exclude_metadata_keys` on the JSON side below.
            lines1 = readlines(handle1)
            lines2 = readlines(handle2)
            @test length(lines1) == length(lines2)
            timestamp_re = r"RAW via PowerFlows\.jl, \d{4}-\d{2}-\d{2}T"
            for (line1, line2) in zip(lines1, lines2)
                (line1 == case_name1 && line2 == case_name2) && continue
                (occursin(timestamp_re, line1) && occursin(timestamp_re, line2)) &&
                    continue
                @test line1 == line2
            end
        end
    end

    for key in exclude_metadata_keys
        parsed1[key] = nothing
        parsed2[key] = nothing
    end
    for key in exclude_export_settings_keys
        parsed1["export_settings"][key] = nothing
        parsed2["export_settings"][key] = nothing
    end
    @test parsed1 == parsed2
end

function load_test_system(sys_name::String)
    sys = with_logger(SimpleLogger(Error)) do
        build_system(PSSEParsingTestSystems, sys_name; force_build = true)
    end
    return sys
end

# I test so much, my tests have tests
@testset "Test system comparison utilities" begin
    sys = load_test_system("pti_case16_complete_sys")
    isnothing(sys) && return

    @test compare_systems_loosely(sys, sys)
    @test compare_systems_loosely(sys, deepcopy(sys))
end

function test_psse_exporter_version(sys_name::String, version::Symbol, folder_name::String)
    sys = load_test_system(sys_name)
    pf = DCPowerFlow()
    isnothing(sys) && return

    # PSS/E version must be one of the supported ones
    @test_throws ArgumentError PSSEExporter(sys, :vNonexistent, test_psse_export_dir)

    # Reimported export should be comparable to original system
    export_location = joinpath(test_psse_export_dir, string(version), folder_name)

    exporter = PSSEExporter(sys, version, export_location; write_comments = true)
    test_psse_round_trip(pf, sys, exporter, "basic", export_location)

    # Exporting the exact same thing again should result in the exact same files
    write_export(exporter, "basic2"; overwrite = true)
    test_psse_export_strict_equality(
        get_psse_export_paths(joinpath(export_location, "basic"))...,
        get_psse_export_paths(joinpath(export_location, "basic2"))...)
end

@testset "PSSE Exporter with case16_sys.raw, v33" begin
    test_psse_exporter_version("pti_case16_complete_sys", :v33, "case16_sys.raw")
end

@testset "PSSE Exporter with modified_case25_sys.raw, v35" begin
    test_psse_exporter_version("pti_modified_case25_v35_sys", :v35,
        "modified_case25_sys.raw")
end

@testset "PSSE Exporter round-trip preserves a VSC DC line, v33" begin
    # `pti_case16_complete_sys` contains a VSC DC line, so this round-trip explicitly exercises
    # VSC export → re-parse: `compare_systems_loosely` includes `PSY.TwoTerminalVSCLine`, so the
    # converter records (control TYPE/MODE, setpoints, losses, ratings) must survive the round-trip.
    sys = load_test_system("pti_case16_complete_sys")
    isnothing(sys) && return
    @test !isempty(PSY.get_components(PSY.TwoTerminalVSCLine, sys))

    export_location = joinpath(test_psse_export_dir, "v33", "case16_vsc_roundtrip")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    test_psse_round_trip(DCPowerFlow(), sys, exporter, "basic", export_location)

    # Focused check on the converter loss curve slope/intercept: BLOSS is normalized by
    # `rated_dc_voltage`, not `base_power`, so this pins the p.u.-per-p.u.-current inversion
    # `compare_systems_loosely` only exercises indirectly.
    sys2 = read_system_with_metadata(joinpath(export_location, "basic"))
    for vsc1 in PSY.get_components(PSY.TwoTerminalVSCLine, sys)
        vsc2 = PSY.get_component(PSY.TwoTerminalVSCLine, sys2, PSY.get_name(vsc1))
        for get_loss in (PSY.get_converter_loss_from, PSY.get_converter_loss_to)
            fd1 = PSY.get_function_data(get_loss(vsc1))
            fd2 = PSY.get_function_data(get_loss(vsc2))
            @test isapprox(
                PSY.get_proportional_term(fd1), PSY.get_proportional_term(fd2);
                rtol = 1e-9)
            @test isapprox(
                PSY.get_constant_term(fd1), PSY.get_constant_term(fd2);
                rtol = 1e-9)
        end
    end
end

# @testset "Parsed VSC lowers to p.u.-sane setpoints and the AC power flow solves (v33)" begin
#     # Regression: the parser stored DCSET raw (kV/MW), so lowered vdc_set was ~100s of "p.u." and
#     # the joint NR diverged on any parsed VSC line.
#     sys = load_test_system("pti_case16_complete_sys")
#     isnothing(sys) && return
#     # The fixture's MODE=1 records are ill-posed independent of this test: bus 103 is PV
#     # (rejected) and bus 501's ACSET is unreachable within its Q limits (PSS/E itself backed off
#     # to a Q limit). Use fixed-Q control within limits.
#     for vsc in PSY.get_components(PSY.TwoTerminalVSCLine, sys)
#         PSY.set_ac_control_from!(vsc, PSY.VSCACControlModes.AC_REACTIVE_POWER)
#         PSY.set_reactive_power_from!(vsc, -0.45 * u"SU")
#         PSY.set_ac_control_to!(vsc, PSY.VSCACControlModes.AC_REACTIVE_POWER)
#         PSY.set_reactive_power_to!(vsc, -0.4 * u"SU")
#     end
#     data = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
#     dcn = PF.get_dc_network(data)
#     @test PF.n_vsc_converters(dcn) > 0
#     @test all(0.5 .<= dcn.vdc_set .<= 1.5)
#     @test all(abs.(dcn.p_set) .< 10.0)
#     # the MW order must survive at full magnitude (guards against re-scaling, e.g. a double
#     # baseMVA division: 0.96 → 0.0096 would still pass the sanity bounds above)
#     @test maximum(abs, dcn.p_set) > 0.1
#     @test solve_power_flow!(data)
# end

@testset "PSSE Exporter: a VSC built without PSS/E ext metadata re-parses (v33)" begin
    # Regression: a VSC with no `ext` REMOT/RMPCT must still export valid numeric fields. Previously
    # REMOT defaulted to an empty field, so the exported .raw failed to re-parse (empty-Int error).
    sys = load_test_system("pti_case16_complete_sys")
    isnothing(sys) && return
    n0 = length(collect(PSY.get_components(PSY.TwoTerminalVSCLine, sys)))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    arc = _get_or_make_arc(sys, buses[3], buses[4])
    PSY.add_component!(
        sys,
        PSY.TwoTerminalVSCLine(;
            reactive_power_setpoint_from = 0.0,
            reactive_power_setpoint_to = 0.0,
            name = "vsc_no_ext",
            available = true,
            arc = arc,
            rating = 1.5,
            g = 40.0,
            ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
            power_factor_setpoint_from = 1.0,
            ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
            power_factor_setpoint_to = 1.0,
            dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
            dc_voltage_setpoint_from = 1.0,
            rated_dc_voltage = 1.0,
            dc_control_to = PSY.VSCDCControlModes.DC_POWER,
            dc_power_setpoint_to = 0.2, input_basis = u"CU",
        ),
    )
    export_location = joinpath(test_psse_export_dir, "v33", "case16_vsc_no_ext")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    write_export(exporter, "basic"; overwrite = true)
    raw_path, metadata_path = get_psse_export_paths(joinpath(export_location, "basic"))
    # the re-parse must succeed (previously threw on the empty REMOT field) and keep both VSCs
    sys2 = read_system_with_metadata(raw_path, metadata_path)
    @test length(collect(PSY.get_components(PSY.TwoTerminalVSCLine, sys2))) == n0 + 1
    # The default no-limit current exports as PSS/E's IMAX = 0, not as a 1000× A value.
    vsc = PSY.get_component(PSY.TwoTerminalVSCLine, sys, "vsc_no_ext")
    for side in (:from, :to)
        fields = PowerFlows._compute_vsc_converter_fields(exporter, vsc, 3, 1, side)
        @test fields.IMAX == 0.0
    end
end

@testset "PSSE Exporter FACTS: RMPCT blank, FCREG/REMOT from remote_regulated_bus (v33/v35)" begin
    # PSY models no RMPCT, so the field is written blank — the exporter must not fall back to
    # `ext`. FCREG/REMOT come from the first-class `remote_regulated_bus` field.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b7 = _add_simple_bus!(sys, 7, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b7, 0.01, 0.10, 0.0)
    PSY.set_voltage_setpoint!(b7, 1.0)
    facts = PSY.FACTSControlDevice(;
        name = "facts_1",
        available = true,
        bus = b1,
        control_mode = PSY.FACTSOperationModes.NML,
        remote_regulated_bus = b7,
        ext = Dict{String, Any}("RMPCT" => 55.0), input_basis = u"CU",  # stale ext; the exporter must ignore it
    )
    # `max_shunt_current` is stored in device base; the constructor kwarg takes a raw CU
    # value, so set it through the units-aware setter to honor the MVA input.
    PSY.set_max_shunt_current!(facts, 100.0 * u"MVA")
    PSY.add_component!(sys, facts)

    export_location = joinpath(test_psse_export_dir, "v33", "facts_rmpct_fcreg")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    write_export(exporter, "basic"; overwrite = true)
    raw_path, metadata_path = get_psse_export_paths(joinpath(export_location, "basic"))

    raw_lines = readlines(raw_path)
    facts_line_idx = findfirst(l -> occursin("'facts_1'", l), raw_lines)
    @test !isnothing(facts_line_idx)
    isnothing(facts_line_idx) && return
    facts_line = raw_lines[facts_line_idx]
    fields = strip.(split(facts_line, ","))
    # v33 record: NAME, I, J, MODE, PDES, QDES, VSET, SHMX, TRMX, VTMN, VTMX, VSMX, IMX, LINX,
    # RMPCT, OWNER, SET1, SET2, VSREF, REMOT
    @test isempty(fields[15])
    @test fields[20] == "7"
    @test !occursin("42.0", facts_line)
    @test !occursin("55.0", facts_line)

    sys2 = read_system_with_metadata(raw_path, metadata_path)
    facts2 = only(collect(PSY.get_components(PSY.FACTSControlDevice, sys2)))
    @test PSY.get_number(PSY.get_remote_regulated_bus(facts2)) == 7
end

@testset "PSSE Exporter: switched shunt control_mode/remote_regulated_bus round-trip (v33)" begin
    # MODSW/SWREM must survive export + reimport so parsed switched shunts keep
    # regulating instead of silently defaulting to FIXED (control_mode = 0).
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b7 = _add_simple_bus!(sys, 7, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b7, 0.01, 0.10, 0.0)
    shunt = PSY.SwitchedAdmittance(;
        name = "shunt_1",
        available = true,
        bus = b1,
        number_engaged = [1],
        number_of_steps = [4],
        Y_increase = [0.0 + 0.05im],
        voltage_limits = (min = 0.9, max = 1.1),
        control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        remote_regulated_bus = b7,
    )
    PSY.add_component!(sys, shunt)

    export_location = joinpath(test_psse_export_dir, "v33", "switched_shunt_modsw_swrem")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    write_export(exporter, "basic"; overwrite = true)
    raw_path, metadata_path = get_psse_export_paths(joinpath(export_location, "basic"))

    sys2 = read_system_with_metadata(raw_path, metadata_path)
    shunt2 = only(collect(PSY.get_components(PSY.SwitchedAdmittance, sys2)))
    @test PSY.get_control_mode(shunt2) == PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE
    @test PSY.get_number(PSY.get_remote_regulated_bus(shunt2)) == 7
end

@testset "PSSE Exporter: v35 switched shunt Si is a 0/1 block status" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    shunt = PSY.SwitchedAdmittance(;
        name = "shunt_1",
        available = true,
        bus = b1,
        number_engaged = [3, 1, 0],
        number_of_steps = [3, 2, 4],
        Y_increase = [0.05im, 0.02im, 0.01im],
    )
    S, N, _ = PF._build_switched_shunt_steps_v35(
        shunt,
        PSY.get_number_of_steps(shunt),
        PSY.get_Y_increase(shunt),
        100.0,
    )
    @test S[1:3] == [1, 1, 0]
    @test N[1:3] == [3, 2, 4]
end

@testset "PSSE Exporter: phase-shift control_limits round-trip degrees/radians (v33)" begin
    # PSS/E RMA/RMI are degrees for phase-shift CODs (ACTIVE_POWER_FLOW here); PSY stores
    # `control_limits` in radians for those objectives. The exporter must write degrees, and
    # the raw file must NOT contain the stored radian values.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    arc = Arc(; from = b1, to = b2)
    tx = TwoWindingTransformer(;
        name = "ps_tx1",
        circuit = TransformerCircuit(;
            available = true,
            arc = arc,
            r = 0.01,
            x = 0.10,
            tap = 1.0,
            rating = 1.0,
            base_power = 100.0,
            control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
            phase_angle_limits = (min = deg2rad(-30), max = deg2rad(30)),
            controlled_active_power_flow_limits = (min = 0.9, max = 1.1),
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    PSY.add_component!(sys, tx)

    export_location =
        joinpath(test_psse_export_dir, "v33", "transformer_phase_shift_limits")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    write_export(exporter, "basic"; overwrite = true)
    raw_path, metadata_path = get_psse_export_paths(joinpath(export_location, "basic"))

    raw_lines = readlines(raw_path)
    name_line_idx = findfirst(l -> occursin("'ps_tx1'", l), raw_lines)
    @test !isnothing(name_line_idx)
    isnothing(name_line_idx) && return
    # record1 (name/status), record2 (impedance), record3 (winding1: RMA/RMI at fields 9/10)
    record3 = raw_lines[name_line_idx + 2]
    fields = strip.(split(record3, ","))
    @test isapprox(parse(Float64, fields[9]), 30.0; atol = 1e-8)
    @test isapprox(parse(Float64, fields[10]), -30.0; atol = 1e-8)
    @test !occursin(string(deg2rad(30)), record3)

    sys2 = read_system_with_metadata(raw_path, metadata_path)
    tx2 = only(collect(PSY.get_components(PSY.TwoWindingTransformer, sys2)))
    control_limits2 = PSY.get_phase_angle_limits(PSY.get_circuit(tx2))
    @test isapprox(control_limits2.min, deg2rad(-30); atol = 1e-8)
    @test isapprox(control_limits2.max, deg2rad(30); atol = 1e-8)
end

@testset "PSSE Exporter RTS regression: non-unity tap circuit and v35 default ratings" begin
    sys = with_logger(SimpleLogger(Error)) do
        build_system(PSISystems, "modified_RTS_GMLC_DA_sys"; force_build = true)
    end
    isnothing(sys) && return

    two_winding_transformers = collect(PSY.get_components(PSY.TwoWindingTransformer, sys))
    target_tap_idx = findfirst(
        t -> !isapprox(PSY.get_tap(PSY.get_circuit(t)), 1.0),
        two_winding_transformers,
    )
    @test !isnothing(target_tap_idx)
    isnothing(target_tap_idx) && return
    target_tap = two_winding_transformers[target_tap_idx]

    lines = sort!(collect(PSY.get_components(PSY.Line, sys)); by = PSY.get_name)
    @test !isempty(lines)
    isempty(lines) && return
    target_line = first(lines)

    # In v35, unspecified extra rating fields are exported as explicit 0.0 values.
    export_location = joinpath(test_psse_export_dir, "v35", "rts_targeted_regressions")
    scenario_name = "nonunity_tap_circuit_and_v35_missing_ratings"
    exporter =
        PSSEExporter(sys, :v35, export_location; write_comments = true, overwrite = true)
    write_export(exporter, scenario_name; overwrite = true)

    raw_path, metadata_path =
        get_psse_export_paths(joinpath(export_location, scenario_name))
    @test isfile(raw_path)
    @test isfile(metadata_path)

    md = JSON.parsefile(metadata_path; dicttype = Dict{String, Any})
    transformer_ckt_mapping = md["transformer_ckt_mapping"]
    branch_name_mapping = md["branch_name_mapping"]

    tap_name = PSY.get_name(target_tap)
    two_winding_transformer_keys =
        filter(k -> endswith(k, "_" * tap_name), collect(keys(transformer_ckt_mapping)))
    tap_branch_keys =
        filter(k -> endswith(k, "_" * tap_name), collect(keys(branch_name_mapping)))
    @test length(two_winding_transformer_keys) == 1
    @test isempty(tap_branch_keys)

    line_name = PSY.get_name(target_line)
    line_keys =
        filter(k -> endswith(k, "_" * line_name), collect(keys(branch_name_mapping)))
    @test length(line_keys) == 1
    isempty(line_keys) && return

    bus_number_mapping = md["bus_number_mapping"]
    raw_lines = readlines(raw_path)

    line_key = line_keys[1]
    line_bus_pair = split(line_key, "_"; limit = 2)[1]
    line_from_orig, line_to_orig = split(line_bus_pair, "-")
    line_from = bus_number_mapping[line_from_orig]
    line_to = bus_number_mapping[line_to_orig]
    line_ckt = branch_name_mapping[line_key]
    line_record_idx = findfirst(
        l -> occursin("$line_from, $line_to, '$line_ckt'", l),
        raw_lines,
    )
    @test !isnothing(line_record_idx)
    isnothing(line_record_idx) && return
    @test occursin(", 0.0, 0.0, 0.0,", raw_lines[line_record_idx])

    tap_key = two_winding_transformer_keys[1]
    tap_bus_pair = split(tap_key, "_"; limit = 2)[1]
    tap_from_orig, tap_to_orig = split(tap_bus_pair, "-")
    tap_from = bus_number_mapping[tap_from_orig]
    tap_to = bus_number_mapping[tap_to_orig]
    tap_ckt = transformer_ckt_mapping[tap_key]
    tap_record1_idx = findfirst(
        l -> occursin("$tap_from, $tap_to, 0, '$tap_ckt'", l),
        raw_lines,
    )
    @test !isnothing(tap_record1_idx)
    isnothing(tap_record1_idx) && return
    @test tap_record1_idx + 2 <= length(raw_lines)
    tap_winding1_record = raw_lines[tap_record1_idx + 2]
    @test occursin(", 0.0, 0.0, 0.0,", tap_winding1_record)
end

# Regression for issue #361: a programmatically-built Line carries no RATE4..RATE12 data,
# which used to trigger a `MethodError: Cannot convert String to Float64` in the v35
# non-transformer branch writer. The absent extra ratings must export as numeric 0.0.
@testset "PSSE Exporter issue #361: v35 Line with no RATE4..RATE12 data" begin
    sys = System(100.0)
    b1 = ACBus(; input_basis = u"CU", number = 1, name = "b1", available = true,
        bustype = ACBusTypes.REF,
        voltage_setpoint = 1.0, voltage_limits = (min = 0.0, max = 2.0),
        base_voltage = 138.0,
    )
    b2 = ACBus(; input_basis = u"CU", number = 2, name = "b2", available = true,
        bustype = ACBusTypes.PV,
        voltage_setpoint = 1.0, voltage_limits = (min = 0.0, max = 2.0),
        base_voltage = 138.0,
    )
    add_component!(sys, b1)
    add_component!(sys, b2)
    line = Line(; name = "L", available = true,
        arc = Arc(; from = b1, to = b2), r = 0.01, x = 0.1,
        b = (from = 0.0, to = 0.0), rating = 1.0,
        angle_limits = (min = -pi / 2, max = pi / 2), input_basis = u"CU")
    add_component!(sys, line)

    export_location = joinpath(test_psse_export_dir, "v35", "issue361_missing_rate_keys")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    # The export must not throw (the regression was a MethodError during writing).
    write_export(exporter, "missing_rate_keys"; overwrite = true)

    raw_path, metadata_path =
        get_psse_export_paths(joinpath(export_location, "missing_rate_keys"))
    @test isfile(raw_path)
    @test isfile(metadata_path)

    md = JSON.parsefile(metadata_path; dicttype = Dict{String, Any})
    branch_name_mapping = md["branch_name_mapping"]
    bus_number_mapping = md["bus_number_mapping"]
    I = bus_number_mapping["1"]
    J = bus_number_mapping["2"]
    raw_lines = readlines(raw_path)
    line_record_idx = findfirst(l -> startswith(strip(l), "$I, $J,"), raw_lines)
    @test !isnothing(line_record_idx)
    isnothing(line_record_idx) && return
    # All twelve rating fields (RATEA..RATE12) present and the missing ones written as 0.0.
    @test occursin(
        "0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0",
        raw_lines[line_record_idx],
    )
end

# Regression for issue #361 (related): a system with no non-transformer branches yields an
# empty branch name-mapping whose key type inferred as `Tuple{Tuple{Int,Int,Vararg{Int}},
# String}`, which matched no `serialize_component_ids` method. The export must succeed and
# produce an empty branch mapping.
@testset "PSSE Exporter issue #361: v35 system with no non-transformer branches" begin
    sys = System(100.0)
    b1 = ACBus(; input_basis = u"CU", number = 1, name = "b1", available = true,
        bustype = ACBusTypes.REF,
        voltage_setpoint = 1.0, voltage_limits = (min = 0.0, max = 2.0),
        base_voltage = 138.0,
    )
    add_component!(sys, b1)
    @test isempty(PSY.get_components(PSY.ACBranch, sys))

    export_location = joinpath(test_psse_export_dir, "v35", "issue361_no_branches")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    # The export must not throw (the regression was a serialize_component_ids MethodError).
    write_export(exporter, "no_branches"; overwrite = true)

    raw_path, metadata_path =
        get_psse_export_paths(joinpath(export_location, "no_branches"))
    @test isfile(raw_path)
    @test isfile(metadata_path)

    md = JSON.parsefile(metadata_path; dicttype = Dict{String, Any})
    @test isempty(md["branch_name_mapping"])
end

function test_psse_exporter_inner(
    ACSolver::Type{<:ACPowerFlowSolverType},
    folder_name::String,
)
    sys = load_test_system("pti_case24_sys")
    pf = ACPowerFlow{ACSolver}()
    isnothing(sys) && return

    # PSS/E version must be one of the supported ones
    @test_throws ArgumentError PSSEExporter(sys, :vNonexistent, test_psse_export_dir)

    # Reimported export should be comparable to original system
    export_location = joinpath(test_psse_export_dir, "v33", folder_name)
    exporter = PSSEExporter(sys, :v33, export_location)
    test_psse_round_trip(pf, sys, exporter, "basic", export_location;
        exclude_reactive_flow = true)

    # Exporting the exact same thing again should result in the exact same files
    write_export(exporter, "basic2"; overwrite = true)
    test_psse_export_strict_equality(
        get_psse_export_paths(joinpath(export_location, "basic"))...,
        get_psse_export_paths(joinpath(export_location, "basic2"))...)

    # Updating with a completely different system should fail
    different_system = load_test_system("pti_case5_alc_sys")
    @test_throws ArgumentError update_exporter!(exporter, different_system)

    # Updating with the exact same system should result in the exact same files
    update_exporter!(exporter, sys)
    write_export(exporter, "basic3"; overwrite = true)
    test_psse_export_strict_equality(
        get_psse_export_paths(joinpath(export_location, "basic"))...,
        get_psse_export_paths(joinpath(export_location, "basic3"))...)

    # Updating with changed value should result in a different reimport (System version)
    sys2 = deepcopy(sys)
    line_to_change = first(get_components(Line, sys2))
    set_rating!(line_to_change, get_rating(line_to_change, u"SU") * 123.4 * u"SU")  # careful not to exceed PF.INFINITE_BOUND
    update_exporter!(exporter, sys2)
    write_export(exporter, "basic4"; overwrite = true)
    reread_sys2 = read_system_with_metadata(joinpath(export_location, "basic4"))
    @test_logs((:error, r"values do not match"),
        match_mode = :any, min_level = Logging.Error,
        compare_systems_loosely(sys, reread_sys2))
    @test compare_systems_loosely(sys2, reread_sys2)
    test_power_flow(pf, sys2, reread_sys2; exclude_reactive_flow = true)
end

@testset "PSSE Exporter with case24_sys.raw, v33 - NewtonRaphsonACPowerFlow" begin
    test_psse_exporter_inner(NewtonRaphsonACPowerFlow, "case24_sys_NR")
end

@testset "update_exporter!(::PowerFlowData) writes solved discrete-control settings" begin
    # A controlled solve moves the tap; update_exporter! must write the solved tap into
    # the exporter's (deepcopied) system without touching the caller's system.
    sys = _make_solvable_tap_shunt_system()
    tx = first(PSY.get_components(PSY.TwoWindingTransformer, sys))
    tap_before = PSY.get_tap(PSY.get_circuit(tx))
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; control_discrete_devices = true)
    data = PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)
    t = data.controlled_devices.voltage_taps[1]
    @test t.current != tap_before

    export_location = joinpath(test_psse_export_dir, "v33", "controlled_tap_update")
    exporter = PSSEExporter(sys, :v33, export_location)
    update_exporter!(exporter, data)
    tx_exported = PSY.get_component(PSY.TwoWindingTransformer, exporter.system, t.name)
    @test PSY.get_tap(PSY.get_circuit(tx_exported)) == t.current
    @test PSY.get_tap(PSY.get_circuit(tx_exported)) != tap_before

    tx_user = PSY.get_component(PSY.TwoWindingTransformer, sys, t.name)
    @test PSY.get_tap(PSY.get_circuit(tx_user)) == tap_before
end

@testset "Test exporter helper functions" begin
    @test PF._psse_bus_numbers([2, 3, 999_997, 999_998, 1_000_001, 1]) ==
          Dict(
        2 => 2,
        3 => 3,
        999_997 => 999_997,
        999_998 => 899_998,
        1_000_001 => 4,
        1 => 1,
    )
    @test !PF._is_valid_psse_name("a pretty long name")
    @test !PF._is_valid_psse_name("-bad")
    @test PF._is_valid_psse_name(raw"¯\_(ツ)_/¯")
    @test PF._psse_bus_names(["-bad1", "compliant", "BUS_100", "-bad2", "ok just too long"],
        [10, 2, 3, 4, 5], Dict(10 => 100, 2 => 20, 3 => 30, 4 => 40, 5 => 50)) ==
          Dict("-bad1" => "BUS_100-", "compliant" => "compliant", "BUS_100" => "BUS_100",
        "-bad2" => "BUS_40", "ok just too long" => "ok just too ")
    @test PF.create_component_ids(
        ["generator-1234-AB", "123_CT_7", "load1234", "load1334"], [1, 1, 2, 2]) ==
          Dict((1, "generator-1234-AB") => "AB", (1, "123_CT_7") => "7",
        (2, "load1234") => "34", (2, "load1334") => "35")

    @test PowerFlows._map_psse_container_names(["1", "3", "2"]) ==
          OrderedDict("1" => 1, "3" => 3, "2" => 2)
    @test PowerFlows._map_psse_container_names(["1", "a", "2"]) ==
          OrderedDict("1" => 1, "a" => 2, "2" => 3)
    @test PowerFlows._map_psse_container_names(["2.0", "1.0"]) ==
          OrderedDict("2.0" => 2, "1.0" => 1)
end

@testset "PSSE export: non-ImpedanceCorrectionData supplemental attribute on transformer (issue #418)" begin
    sys = load_test_system("pti_case16_complete_sys")

    transformers = collect(PSY.get_components(PSY.TwoWindingTransformer, sys))
    @test !isempty(transformers)
    isempty(transformers) && return
    transformer = first(transformers)

    ffo = PSY.FixedForcedOutage(; outage_status = 1.0)
    @test_throws MethodError PSY.get_table_number(ffo)

    # Attach the non-impedance supplemental attribute and verify PSSE export succeeds.
    PSY.add_supplemental_attribute!(sys, transformer, ffo)
    @test !isempty(
        PSY.get_supplemental_attributes(PSY.FixedForcedOutage, transformer),
    )

    export_location = joinpath(test_psse_export_dir, "v33", "export_non_icd_supp_attr")
    exporter = PSSEExporter(sys, :v33, export_location; overwrite = true)
    # Must not throw MethodError: no method matching get_table_number(::FixedForcedOutage)
    @test (write_export(exporter, "regression"; overwrite = true); true)

    raw_path, md_path = get_psse_export_paths(joinpath(export_location, "regression"))
    @test isfile(raw_path)
    @test isfile(md_path)
end

# # TODO add tests for unit system agnosticism

@testset "Solve parameters reach the exported v35 solution records" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(;
            tol = 1e-6,
            maxIterations = 30,
            check_reactive_power_limits = true,
            control_discrete_devices = true,
        ),
    )
    data = PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)

    export_location = joinpath(test_psse_export_dir, "v35", "solution_records")
    exporter = PSSEExporter(sys, :v35, export_location)

    # With no solve attached the block is written at the format defaults, so an export
    # that never saw a solve is unchanged.
    write_export(exporter, "before"; overwrite = true)
    raw_before, _ = get_psse_export_paths(joinpath(export_location, "before"))
    @test occursin("ACTAPS=0", read(raw_before, String))

    # `update_exporter!(::PowerFlowData)` is what marks a solve as having happened.
    update_exporter!(exporter, data)
    write_export(exporter, "after"; overwrite = true)
    raw_after, _ = get_psse_export_paths(joinpath(export_location, "after"))
    text = read(raw_after, String)
    @test occursin("ACTAPS=1", text)
    @test occursin("SWSHNT=1", text)
    @test occursin("VARLIM=0", text)
    @test occursin("ITMXN=30", text)
    @test occursin("FNSL", text)

    recovered = read_solution_parameters(raw_after)
    @test !isnothing(recovered)
    @test recovered.maxIterations == 30
    @test recovered.control_discrete_devices
    @test recovered.check_reactive_power_limits
    @test recovered.tol ≈ 1e-6

    write_export(exporter, "after2"; overwrite = true)
    test_psse_export_strict_equality(
        get_psse_export_paths(joinpath(export_location, "after"))...,
        get_psse_export_paths(joinpath(export_location, "after2"))...)
end

@testset "A v33 export warns that solve parameters are dropped" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(;
        solution_parameters = SolutionParameters(; control_discrete_devices = true),
    )
    data = PowerFlowData(pf, sys)
    @test PowerFlows.solve_power_flow!(data)

    export_location = joinpath(test_psse_export_dir, "v33", "solution_records_dropped")
    exporter = PSSEExporter(sys, :v33, export_location)
    # The v33 raw format has no system-wide solution data section at all.
    @test_logs (:warn, r"v33") match_mode = :any update_exporter!(exporter, data)
end

@testset "Call-site solve parameters can be attached explicitly" begin
    sys = _make_solvable_tap_shunt_system()
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}()
    export_location = joinpath(test_psse_export_dir, "v35", "solution_records_kwargs")
    exporter = PSSEExporter(sys, :v35, export_location)

    # `tol` passed to the solve call is never stored on the model, so only the caller can
    # report it.
    update_exporter!(exporter, pf; solver_kwargs = (; tol = 1e-5, maxIterations = 17))
    write_export(exporter, "kwargs"; overwrite = true)
    raw, _ = get_psse_export_paths(joinpath(export_location, "kwargs"))
    text = read(raw, String)
    @test occursin("ITMXN=17", text)
    @test occursin("TOLN=0.001", text)
end

@testset "PSSE Exporter: LCC SETVL is written in MW from the per-unit setpoint" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    lcc = _add_simple_lcc!(sys, b1, b2, 0.01, 0.01, 0.01)  # power_transfer_setpoint = 0.5 pu

    export_location = joinpath(test_psse_export_dir, "v35", "lcc_setvl")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    write_export(exporter, "lcc_setvl"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "lcc_setvl"))
    lcc_line = only(filter(l -> occursin("LCC", l), readlines(raw_path)))
    fields = PF._split_record(lcc_line)
    @test parse(Float64, strip(fields[4])) ≈ 50.0  # SETVL in MW

    sys2 = read_system_with_metadata(joinpath(export_location, "lcc_setvl"))
    lcc2 = only(PSY.get_components(PSY.TwoTerminalLCCLine, sys2))
    @test PSY.get_power_transfer_setpoint(lcc2, u"CU") ≈
          PSY.get_power_transfer_setpoint(lcc, u"CU")
end

@testset "PSSE Exporter: a null HVDC transfer setpoint is an error naming the line and field" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    lcc = _add_simple_lcc!(sys, b1, b2, 0.01, 0.01, 0.01)
    set_power_transfer_setpoint!(lcc, nothing)
    export_location = joinpath(test_psse_export_dir, "v35", "null_transfer")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    @test_throws "TwoTerminalLCCLine $(get_name(lcc)) has no power_transfer_setpoint" write_export(
        exporter, "lcc"; overwrite = true)
    @test_throws ArgumentError write_export(exporter, "lcc"; overwrite = true)

    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    vsc = _add_simple_vsc!(sys, b1, b2)
    PSY.set_dc_control_from!(vsc, PSY.VSCDCControlModes.DC_VOLTAGE)
    PSY.set_rated_dc_voltage!(vsc, 300.0)
    PSY.set_dc_voltage_setpoint_from!(vsc, 1.0)
    for dc_control in
        (PSY.VSCDCControlModes.DC_POWER, PSY.VSCDCControlModes.DC_VOLTAGE_DROOP)
        PSY.set_dc_control_to!(vsc, dc_control)
        PSY.set_dc_power_setpoint_to!(vsc, nothing)
        exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
        @test_throws "TwoTerminalVSCLine $(get_name(vsc)) has no dc_power_setpoint_to" write_export(
            exporter, "vsc"; overwrite = true)
    end
end

@testset "PSSE Exporter: a null setpoint exports as 0.0 without a prior update_exporter!" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_load!(sys, b2, 10.0, 2.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    gen = _add_simple_thermal_standard!(sys, b1, 0.0, 0.1)
    set_active_power_limits!(gen, (min = 0.2 * u"SU", max = 1.0 * u"SU"))
    set_active_power_setpoint!(gen, nothing)

    export_location = joinpath(test_psse_export_dir, "v35", "null_setpoint")
    exporter = PSSEExporter(
        sys, :v35, export_location; overwrite = true, write_comments = true)
    write_export(exporter, "null_setpoint"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "null_setpoint"))
    lines = readlines(raw_path)
    first_ix = findfirst(l -> occursin("Begin Generator Data", l), lines) + 1
    last_ix = findfirst(l -> occursin("End of Generator Data", l), lines) - 1
    records = filter(l -> !startswith(l, "@!"), lines[first_ix:last_ix])
    fields = PF._split_record(only(records))
    @test parse(Float64, strip(fields[3])) == 0.0  # PG, MW
    @test parse(Float64, strip(fields[4])) ≈ 10.0  # QG, MVAr
end

"""The fields of the bus records and of the generator records of a v33 raw file written with
comments, each keyed by bus number."""
function _v33_bus_and_generator_fields(raw_path::AbstractString)
    lines = readlines(raw_path)
    # A v33 file opens with three header lines, then the bus records.
    bus_end = findfirst(l -> startswith(l, "0 / End of Bus Data"), lines)
    gen_first = findfirst(l -> occursin("Begin Generator Data", l), lines) + 1
    gen_last = findfirst(l -> occursin("End of Generator Data", l), lines) - 1
    fields_by_bus(records) = Dict(
        parse(Int, strip(first(f))) => f for f in PF._split_record.(records)
    )
    return (fields_by_bus(lines[4:(bus_end - 1)]), fields_by_bus(lines[gen_first:gen_last]))
end

@testset "PSSE Exporter: an export after a solve writes the solved voltages" begin
    sys = _c_sys14()
    reference = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(reference)
    artifact = write_outputs(mktempdir(), reference, sys)
    # Bus 2 regulates without a setpoint, so its target comes from the artifact.
    set_voltage_setpoint!(get_bus(sys, 2), nothing)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test_logs (:warn, r"PV or REF bus") match_mode = :any load_outputs!(
        data,
        artifact,
        sys,
    )
    @test solve_power_flow!(data)

    export_location = joinpath(test_psse_export_dir, "v33", "solved_voltages")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    update_exporter!(exporter, data)
    write_export(exporter, "solved"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "solved"))
    (bus_fields, gen_fields) = _v33_bus_and_generator_fields(raw_path)
    @test sort!(collect(keys(bus_fields))) == collect(1:14)
    for (number, fields) in bus_fields
        ix = _row(data, number)
        @test parse(Float64, strip(fields[8])) ≈ data.bus_magnitude[ix, 1] rtol = 1e-6  # VM
        @test parse(Float64, strip(fields[9])) ≈ rad2deg(data.bus_angles[ix, 1]) atol = 1e-4  # VA
    end
    @test parse(Float64, strip(bus_fields[2][9])) < -1.0
    # VS: the filled target where the bus has no setpoint, the setpoint where it has one.
    @test parse(Float64, strip(gen_fields[2][7])) ≈ 1.045 rtol = 1e-6
    @test parse(Float64, strip(gen_fields[3][7])) ≈ 1.01 rtol = 1e-6

    # An update from a System drops the solve, so the export starts flat again.
    update_exporter!(exporter, sys)
    write_export(exporter, "unsolved"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "unsolved"))
    (bus_fields, gen_fields) = _v33_bus_and_generator_fields(raw_path)
    @test all(parse(Float64, strip(f[9])) == 0.0 for f in values(bus_fields))
    @test parse(Float64, strip(bus_fields[2][8])) == 1.0
    @test parse(Float64, strip(gen_fields[2][7])) == 1.0
end

@testset "PSSE Exporter: an export after a solve writes the solved star-bus voltage" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 138.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    _add_simple_load!(sys, b3, 0.05, 0.02)
    xfmr = _add_simple_transformer_3w!(sys, b1, b2, b3, 90; available_tertiary = true)
    data = PowerFlowData(ACPowerFlow(), sys)
    @test solve_power_flow!(data)

    export_location = joinpath(test_psse_export_dir, "v33", "solved_star_bus")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    update_exporter!(exporter, data)
    write_export(exporter, "star"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "star"))
    lines = readlines(raw_path)
    first_record = findfirst(l -> occursin("Begin Transformer Data", l), lines) + 1
    # Line 2 of the three-winding record holds VMSTAR and ANSTAR as its fields 10 and 11.
    record2 = PF._split_record(lines[first_record + 1])
    star_row = _row(data, PSY.get_number(PSY.get_star_bus(xfmr)))
    @test parse(Float64, strip(record2[10])) ≈ data.bus_magnitude[star_row, 1] rtol = 1e-6
    @test parse(Float64, strip(record2[11])) ≈ rad2deg(data.bus_angles[star_row, 1]) atol =
        1e-4
    @test data.bus_magnitude[star_row, 1] != 1.0
end

@testset "PSSE Exporter: an export after a DC solve keeps the voltage setpoints" begin
    sys = _c_sys14()
    # A PQ bus with a setpoint keeps it too.
    pq_bus = only(PSY.get_components(b -> PSY.get_number(b) == 4, PSY.ACBus, sys))
    @test PSY.get_bustype(pq_bus) == ACBusTypes.PQ
    PSY.set_voltage_setpoint!(pq_bus, 1.02)
    data = PowerFlowData(DCPowerFlow(), sys)
    solve_power_flow!(data)
    @test all(PF.get_converged(data))
    export_location = joinpath(test_psse_export_dir, "v33", "dc_solved_voltages")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    update_exporter!(exporter, data)
    write_export(exporter, "dc"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "dc"))
    (bus_fields, gen_fields) = _v33_bus_and_generator_fields(raw_path)
    # The DC magnitude is a placeholder 1.0, so a PV or REF record keeps its setpoint.
    for (number, vset) in (1 => 1.06, 2 => 1.045, 3 => 1.01, 6 => 1.07, 8 => 1.09)
        @test parse(Float64, strip(bus_fields[number][8])) ≈ vset rtol = 1e-6  # VM
        @test parse(Float64, strip(gen_fields[number][7])) ≈ vset rtol = 1e-6  # VS
    end
    @test parse(Float64, strip(bus_fields[4][8])) ≈ 1.02 rtol = 1e-6  # VM
    for (number, fields) in bus_fields
        @test parse(Float64, strip(fields[9])) ≈
              rad2deg(data.bus_angles[_row(data, number), 1]) atol = 1e-4  # VA
    end
    @test parse(Float64, strip(bus_fields[2][9])) < -1.0
end

@testset "PSSE Exporter: an update from a failed AC solve throws and writes no NaN" begin
    sys = _c_sys14()
    data = _divergent_step_data(ACPowerFlow(), sys)
    @test !PF.get_converged(data)[1]
    export_location = joinpath(test_psse_export_dir, "v33", "failed_solve")
    exporter = PSSEExporter(sys, :v33, export_location; write_comments = true)
    label = PF.get_time_step_map(data)[1]
    @test_throws "no converged solve at time step \"$label\"" update_exporter!(
        exporter,
        data,
    )
    @test_throws r"load_outputs! resets the convergence flag" update_exporter!(
        exporter,
        data,
    )
    write_export(exporter, "failed"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "failed"))
    @test !occursin("NaN", read(raw_path, String))
    (bus_fields, _) = _v33_bus_and_generator_fields(raw_path)
    @test all(parse(Float64, strip(f[9])) == 0.0 for f in values(bus_fields))
end

function _single_switch_system(branch_type, rating, rating_b, rating_c)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    arc = Arc(; from = b1, to = b2)
    add_component!(sys, arc)
    sw = DiscreteControlledACBranch(;
        name = "sw_1_2",
        available = true,
        arc = arc,
        r = 0.001,
        x = 0.01,
        rating = rating,
        rating_b = rating_b,
        rating_c = rating_c,
        discrete_branch_type = branch_type,
        branch_status = DiscreteControlledBranchStatus.CLOSED, input_basis = u"CU",
    )
    add_component!(sys, sw)
    return sys
end

@testset "PSSE Exporter: 3W transformer built from star circuits re-reads ($version)" for version in
                                                                                          PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 138.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.1, 0.05)
    _add_simple_load!(sys, b3, 0.05, 0.02)
    # Leg bases that differ from the system base and from each other.
    xfmr = _add_simple_transformer_3w!(
        sys, b1, b2, b3, 90;
        available_tertiary = true, leg_base_powers = (50.0, 80.0, 200.0),
    )
    legs = (PSY.get_primary_circuit, PSY.get_secondary_circuit, PSY.get_tertiary_circuit)
    # The pairwise fields are `nothing` when a 3W is built directly from star-leg circuits.
    @test isnothing(PSY.get_r_12(xfmr, u"SU"))

    export_location = joinpath(test_psse_export_dir, string(version), "xfmr3w_no_pairwise")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "xfmr3w"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "xfmr3w"))
    @test !occursin("nothing", read(raw_path, String))
    sys2 = read_system_with_metadata(joinpath(export_location, "xfmr3w"))
    xfmr2 = only(PSY.get_components(PSY.ThreeWindingTransformer, sys2))
    for get_leg in legs
        leg, leg2 = get_leg(xfmr), get_leg(xfmr2)
        @test PSY.get_r(leg2, u"SU") ≈ PSY.get_r(leg, u"SU") atol = 1e-6
        @test PSY.get_x(leg2, u"SU") ≈ PSY.get_x(leg, u"SU") atol = 1e-6
        @test PSY.get_base_power(leg2) ≈ PSY.get_base_power(leg)
    end
end

@testset "PSSE Exporter: constant-impedance reactive load keeps its sign ($version)" for version in
                                                                                         PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    _add_simple_zip_load!(sys, b1; constant_impedance_reactive_power = 0.5)  # 5 Mvar
    PSY.add_component!(
        sys,
        PSY.ExponentialLoad(;
            name = "exponential", available = true, bus = b2,
            active_power = 0.2, reactive_power = 0.1, alpha = 2.0, beta = 2.0,
            base_power = 100.0, max_active_power = 0.2, max_reactive_power = 0.1,
            input_basis = u"CU",
        ),
    )
    export_location = joinpath(test_psse_export_dir, string(version), "load_yq")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "load_yq"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "load_yq"))
    yq = Dict(
        PSY.get_number(PSY.get_bus(l)) => PSY.get_impedance_reactive_power(l, u"NU")
        for
        l in PSY.get_components(PSY.StandardLoad, sys2)
    )
    @test yq[1] ≈ 5.0
    @test yq[2] ≈ 10.0
end

@testset "PSSE Exporter: breaker and switch circuit IDs fit two characters ($version)" for version in
                                                                                           PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = _single_switch_system(DiscreteControlledBranchType.BREAKER, 12.06, 13.0, 14.5)
    arc = only(PSY.get_components(PSY.Arc, sys))
    expected = Dict("sw_1_2" => DiscreteControlledBranchType.BREAKER)
    # All end in 3, so the one character after the marker collides.
    for (name, type) in (
        "sw23" => DiscreteControlledBranchType.BREAKER,
        "sw33" => DiscreteControlledBranchType.BREAKER,
        "sw43" => DiscreteControlledBranchType.SWITCH,
    )
        PSY.add_component!(
            sys,
            DiscreteControlledACBranch(;
                name = name, available = true, arc = arc, r = 0.0, x = 0.01,
                rating = 1.0, discrete_branch_type = type,
                branch_status = DiscreteControlledBranchStatus.CLOSED, input_basis = u"CU",
            ),
        )
        expected[name] = type
    end
    export_location = joinpath(test_psse_export_dir, string(version), "marked_ids")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "marked_ids"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "marked_ids"))
    ids = [m[1] for m in eachmatch(r"1, 2, '([@*][^']*)'", read(raw_path, String))]
    @test length(ids) == 4
    @test allunique(ids)
    @test all(==(2), length.(ids))
    sys2 = read_system_with_metadata(joinpath(export_location, "marked_ids"))
    actual = Dict(
        PSY.get_name(b) => PSY.get_discrete_branch_type(b) for
        b in PSY.get_components(PSY.DiscreteControlledACBranch, sys2)
    )
    @test actual == expected
end

@testset "PSSE Exporter: breaker IDs run out after 36 on one bus pair" begin
    names = ["breaker_$i" for i in 1:37]
    marked(n) = PF.create_component_ids(
        names[1:n], fill((1, 2), n); reserve_marker = fill(true, n))
    @test allunique(values(marked(36)))
    @test_throws "No PSS/E circuit ID is left" marked(37)
end

# The IDs that the branch writers put in the file, for names on given bus pairs.
function _written_ids(names, bus_pairs, marked)
    ids = PF.create_component_ids(names, bus_pairs; reserve_marker = marked)
    return map(names, bus_pairs, marked) do name, bus_pair, has_marker
        id = ids[(bus_pair, name)]
        has_marker ? replace(id, "_" => "@") : id
    end
end

@testset "PSSE Exporter: an ordinary branch ID never carries a breaker marker" begin
    # `line_@3` alone would make the line a breaker in v33.
    @test _written_ids(["line_@3"], [(1, 2)], [false]) == ["3"]
    @test _written_ids(["line_*"], [(1, 2)], [false]) == ["1"]
    @test _written_ids(["line_@3", "sw23"], [(1, 2), (1, 2)], [false, true]) == ["3", "@3"]
    @test _written_ids(["sw23", "line_@3"], [(1, 2), (1, 2)], [true, false]) == ["@3", "3"]
end

@testset "PSSE Exporter: IDs are unique on a bus pair in either direction" begin
    for marked in (true, false)
        ids = _written_ids(["sw_23", "tie_23"], [(1, 2), (2, 1)], [marked, marked])
        @test allunique(ids)
    end
    # A pair in both directions holds two components, so neither is a single.
    ids = PF.create_component_ids(["a", "b"], [(1, 2), (2, 1)]; singles_to_1 = true)
    @test allunique(values(ids))
end

@testset "PSSE Exporter: reversed breakers keep their names ($version)" for version in
                                                                            PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = _single_switch_system(DiscreteControlledBranchType.BREAKER, 1.0, 1.0, 1.0)
    PSY.set_name!(sys, only(PSY.get_components(DiscreteControlledACBranch, sys)), "sw23")
    arc = Arc(;
        from = PSY.get_component(ACBus, sys, "bus_2"),
        to = PSY.get_component(ACBus, sys, "bus_1"),
    )
    add_component!(sys, arc)
    add_component!(
        sys,
        DiscreteControlledACBranch(;
            name = "sw33", available = true, arc = arc, r = 0.0, x = 0.01,
            rating = 1.0, discrete_branch_type = DiscreteControlledBranchType.BREAKER,
            branch_status = DiscreteControlledBranchStatus.CLOSED, input_basis = u"CU",
        ),
    )
    export_location = joinpath(test_psse_export_dir, string(version), "reversed_breakers")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "reversed"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "reversed"))
    names = PSY.get_name.(PSY.get_components(DiscreteControlledACBranch, sys2))
    @test sort(names) == ["sw23", "sw33"]
end

@testset "PSSE Exporter: LCC lines that share a rectifier bus or both buses ($version, $label)" for version in
                                                                                                    PF.PSSE_EXPORT_SUPPORTED_VERSIONS,
    (label, inverters) in (("parallel", (2, 2)), ("shared_rectifier", (2, 3)))

    sys = System(100.0)
    buses = [
        _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0),
        _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0),
        _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230.0),
    ]
    _add_simple_source!(sys, buses[1], 0.0, 0.0)
    _add_simple_line!(sys, buses[1], buses[2], 0.01, 0.1, 0.0)
    _add_simple_line!(sys, buses[2], buses[3], 0.01, 0.1, 0.0)
    for (pole, inverter) in enumerate(inverters)
        lcc = _add_simple_lcc!(sys, buses[1], buses[inverter], 0.01 * pole, 0.01, 0.01)
        PSY.set_name!(sys, lcc, "pole_$(pole)_converter_1")
        PSY.set_power_transfer_setpoint!(lcc, 0.1 * pole * u"SU")
    end
    export_location = joinpath(test_psse_export_dir, string(version), "lcc_$label")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, label; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, label))
    # The re-import does not restore DC line names, so match the lines by their data.
    line_data(s) = sort!([
        (
            PF.branch_to_bus_numbers(lcc),
            round(PSY.get_power_transfer_setpoint(lcc, u"SU"); digits = 8),
            round(PSY.get_r(lcc); digits = 6),
        ) for lcc in PSY.get_components(PSY.TwoTerminalLCCLine, s)
    ])
    @test line_data(sys2) == line_data(sys)
end

@testset "PSSE Exporter: DC names keep what fits and drop the parser prefix" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    vsc = _add_simple_vsc!(sys, b1, b2)
    for (name, expected) in (
        ("vsc_no_ext", "vsc_no_ext"),
        ("bus_1-bus_2-i_VDC_LINE1", "VDC_LINE1"),
        ("a_very_long_name", "ry_long_name"),
        ("long-prefix-12345678901", "12345678901"),
    )
        PSY.set_name!(sys, vsc, name)
        @test PF._short_dc_name(vsc) == expected
    end
end

@testset "PSSE Exporter: DC lines with one short name stay distinct ($version)" for version in
                                                                                    PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_line!(sys, b1, b2, 0.01, 0.1, 0.0)
    for name in ("north_1", "south_1", "a_very_long_name_1")
        vsc = _add_simple_vsc!(sys, b1, b2)
        PSY.set_name!(sys, vsc, name)
        PSY.set_dc_control_from!(vsc, PSY.VSCDCControlModes.DC_VOLTAGE)
        PSY.set_dc_voltage_setpoint_from!(vsc, 1.0)
    end
    for name in ("north_converter_1", "south_converter_1")
        lcc = _add_simple_lcc!(sys, b1, b2, 0.01, 0.01, 0.01)
        PSY.set_name!(sys, lcc, name)
    end
    export_location = joinpath(test_psse_export_dir, string(version), "dc_names")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "dc_names"; overwrite = true)
    _, md_path = get_psse_export_paths(joinpath(export_location, "dc_names"))
    md = JSON.parsefile(md_path; dicttype = Dict{String, Any})
    for key in ("vsc_line_name_mapping", "dcline_name_mapping")
        psse_names = collect(values(md[key]))
        @test allunique(psse_names)
        @test all(PF._is_valid_psse_name, psse_names)
    end
    sys2 = read_system_with_metadata(joinpath(export_location, "dc_names"))
    @test length(PSY.get_components(PSY.TwoTerminalVSCLine, sys2)) == 3
    @test length(PSY.get_components(PSY.TwoTerminalLCCLine, sys2)) == 2
end

@testset "PSSE Exporter: generic HVDC synthetic generators follow PF's own injection sign" begin
    # Both line ends sit on PQ buses: a machine at a REF bus re-parses without an active
    # power setpoint, since its PG is a solved value.
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.0, 0.0)
    hvdc = TwoTerminalGenericHVDCLine(;
        name = "hvdc_2_3",
        available = true,
        active_power_setpoint = 30.0,
        arc = Arc(b2, b3),
        rating = 100.0,
        reactive_power_limits_from = (min = 0.0, max = 0.0),
        reactive_power_limits_to = (min = 0.0, max = 0.0),
        base_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, hvdc)

    # PF's own convention: FROM withdraws from the AC network, TO supplies it.
    (P_from, P_to) = PF.get_hvdc_injections(hvdc, sys)
    @test P_from < 0.0 && P_to > 0.0

    export_location = joinpath(test_psse_export_dir, "v35", "generic_hvdc_sign")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    write_export(exporter, "generic_hvdc_sign"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "generic_hvdc_sign"))

    gen_from =
        only(
            PSY.get_components(
                g -> endswith(PSY.get_name(g), "_FR"),
                ThermalStandard,
                sys2,
            ),
        )
    gen_to =
        only(
            PSY.get_components(
                g -> endswith(PSY.get_name(g), "_TO"),
                ThermalStandard,
                sys2,
            ),
        )
    @test PSY.get_active_power_setpoint(gen_from, u"SU") ≈ P_from
    @test PSY.get_active_power_setpoint(gen_to, u"SU") ≈ P_to
end

function _generic_hvdc_ofl_system(operational_flow_limit, active_power_flow)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.0, 0.0)
    hvdc = TwoTerminalGenericHVDCLine(;
        name = "hvdc_1_2",
        available = true,
        active_power_setpoint = active_power_flow,
        arc = Arc(b1, b2),
        rating = 1.0,
        reactive_power_limits_from = (min = 0.0, max = 0.0),
        reactive_power_limits_to = (min = 0.0, max = 0.0),
        operational_flow_limit = operational_flow_limit,
        base_power = 100.0, input_basis = u"CU",
    )
    add_component!(sys, hvdc)
    return sys
end

function _export_generic_hvdc(sys, label)
    export_location = joinpath(test_psse_export_dir, "v35", "generic_hvdc_ofl_$label")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    write_export(exporter, label; overwrite = true)
    return read_system_with_metadata(joinpath(export_location, label))
end

# Each limit is how the parsers store a signed band [pmin, pmax] on the line flow:
# from_to = (max(pmin, 0), max(pmax, 0)), to_from = (max(-pmax, 0), max(-pmin, 0)).
@testset "PSSE Exporter: generic HVDC end limits follow operational_flow_limit ($label)" for (
    label,
    from_to,
    to_from,
    flow,
    band,
) in (
    # to_from exceeds the rating 1.0, so the rating binds that direction.
    ("rating_binds", (min = 0.0, max = 0.6), (min = 0.0, max = 1.5), 0.3, (-1.0, 0.6)),
    # A minimum flow from → to, as in MATPOWER case5_dc.
    ("min_flow", (min = 0.1, max = 0.6), (min = 0.0, max = 0.0), 0.3, (0.1, 0.6)),
    # A fixed transfer, PMIN = PMAX, as in MATPOWER case_SyntheticUSA.
    ("fixed", (min = 0.5, max = 0.5), (min = 0.0, max = 0.0), 0.5, (0.5, 0.5)),
    ("reverse_only", (min = 0.0, max = 0.0), (min = 0.2, max = 0.8), -0.5, (-0.8, -0.2)),
)
    sys = _generic_hvdc_ofl_system((from_to = from_to, to_from = to_from), flow)
    sys2 = _export_generic_hvdc(sys, label)
    end_gen(suffix) = only(
        PSY.get_components(g -> endswith(PSY.get_name(g), suffix), ThermalStandard, sys2),
    )
    # TO injects the line flow; FROM injects its negative.
    limits_to = PSY.get_active_power_limits(end_gen("_TO"), u"SU")
    limits_from = PSY.get_active_power_limits(end_gen("_FR"), u"SU")
    @test limits_to.min ≈ band[1] && limits_to.max ≈ band[2]
    @test limits_from.min ≈ -band[2] && limits_from.max ≈ -band[1]
end

@testset "PSSE Exporter: generic HVDC limit that is not one band errors ($label)" for (
    label,
    from_to,
    to_from,
) in (
    # A minimum from → to alongside a nonzero maximum to → from: two intervals.
    ("disjoint", (min = 0.1, max = 0.6), (min = 0.0, max = 0.4)),
    # A minimum flow above the rating 1.0.
    ("min_above_rating", (min = 1.2, max = 1.5), (min = 0.0, max = 0.0)),
)
    sys = _generic_hvdc_ofl_system((from_to = from_to, to_from = to_from), 0.0)
    @test_throws ErrorException _export_generic_hvdc(sys, label)
end

@testset "PSSE Exporter: the metered end round-trips ($version)" for (sys_name, version) in
                                                                     (
    ("pti_case16_complete_sys", :v33),
    ("pti_modified_case25_v35_sys", :v35),
)
    sys = deepcopy(load_test_system(sys_name))
    types = filter(
        T -> !isempty(PSY.get_components(T, sys)),
        [PSY.Line, PSY.DiscreteControlledACBranch, PSY.TwoTerminalLCCLine],
    )
    @test PSY.Line in types
    for T in types, branch in PSY.get_components(T, sys)
        PSY.get_ext(branch)["metered_end"] = "to"
    end
    for T in types
        PSY.get_ext(first(PSY.get_components(T, sys)))["metered_end"] = "from"
    end
    export_location = joinpath(test_psse_export_dir, string(version), "metered_end")
    exporter =
        PSSEExporter(sys, version, export_location; write_comments = true, overwrite = true)
    write_export(exporter, "metered_end"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "metered_end"))
    for T in types, branch in PSY.get_components(T, sys)
        branch2 = PSY.get_component(T, sys2, PSY.get_name(branch))
        @test PSY.get_ext(branch2)["metered_end"] == PSY.get_ext(branch)["metered_end"]
    end
end

@testset "PSSE Exporter: transformer NMETR/VECGRP/ZCOD round-trip through ext ($version)" for (
    sys_name,
    version,
) in (
    ("pti_case16_complete_sys", :v33),
    ("pti_modified_case25_v35_sys", :v35),
)
    sys = deepcopy(load_test_system(sys_name))
    transformers = vcat(
        collect(PSY.get_components(TwoWindingTransformer, sys)),
        collect(PSY.get_components(ThreeWindingTransformer, sys)),
    )
    # NMETR = 1 is not the PSS/E default (2), so a dropped field would re-read as 2.
    for T in (TwoWindingTransformer, ThreeWindingTransformer)
        PSY.get_ext(first(PSY.get_components(T, sys)))["NMETR"] = 1
    end

    export_location = joinpath(test_psse_export_dir, string(version), "xfmr_ext_metadata")
    exporter =
        PSSEExporter(sys, version, export_location; write_comments = true, overwrite = true)
    write_export(exporter, "xfmr_ext"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "xfmr_ext"))

    for xfmr in transformers
        ext = PSY.get_ext(xfmr)
        ext2 = PSY.get_ext(PSY.get_component(typeof(xfmr), sys2, PSY.get_name(xfmr)))
        for key in ("NMETR", "VECGRP", "ZCOD")
            if haskey(ext, key)
                @test ext2[key] == ext[key]
            end
        end
        # v33 has no ZCOD field.
        @test version == :v35 || !haskey(ext2, "ZCOD")
    end
    @test any(t -> get(PSY.get_ext(t), "NMETR", 2) == 1, transformers)
end

@testset "PSSE Exporter: droop VSC DCSET follows the AC-supply sign convention" begin
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230.0)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_load!(sys, b2, 0.0, 0.0)
    vsc = _add_simple_vsc!(sys, b1, b2; active_power_flow = 0.2)
    # One converter must keep a real DC-voltage reference or the record has no TYPE-1
    # terminal and re-parsing rejects it; only the `to` side is droop, the case under test.
    PSY.set_dc_control_from!(vsc, PSY.VSCDCControlModes.DC_VOLTAGE)
    PSY.set_rated_dc_voltage!(vsc, 300.0)
    PSY.set_dc_voltage_setpoint_from!(vsc, 1.0)
    PSY.set_dc_control_to!(vsc, PSY.VSCDCControlModes.DC_VOLTAGE_DROOP)
    PSY.set_dc_power_setpoint_to!(vsc, 0.2 * u"SU")

    export_location = joinpath(test_psse_export_dir, "v35", "vsc_droop_dcset")
    exporter = PSSEExporter(sys, :v35, export_location; overwrite = true)
    write_export(exporter, "vsc_droop"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "vsc_droop"))
    vsc2 = only(PSY.get_components(PSY.TwoTerminalVSCLine, sys2))
    # The format has no droop mode, so the `to` side reimports as DC_POWER, whose own
    # convention is positive == supplies the AC network at that bus. Flow is FROM -> TO
    # (positive), so `to` supplies its AC network: the setpoint must be positive.
    @test PSY.get_dc_control_to(vsc2) == PSY.VSCDCControlModes.DC_POWER
    @test PSY.get_dc_power_setpoint_to(vsc2, u"NU") > 0.0
end

_rating_round_trips(actual, expected::Nothing) = isnothing(actual)
_rating_round_trips(actual, expected::Float64) =
    !isnothing(actual) && isapprox(actual, expected)

@testset "PSSE Exporter: switching-device RATE1..RATE3 round-trip in MVA ($version)" for version in
                                                                                         PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    # Ratings are given in per unit on the 100 MVA system base and compared in MVA. The
    # parser reads a zero RATE1 as `INFINITE_BOUND` per unit and a zero RATE2/RATE3 as
    # `nothing`, and the exporter writes an unset or unbounded rating as 0.
    unbounded_mva = PF.INFINITE_BOUND * 100.0
    cases = (
        (label = "emergency", branch_type = DiscreteControlledBranchType.SWITCH,
            ratings = (12.06, 13.0, 14.5), expected = (1206.0, 1300.0, 1450.0)),
        (label = "breaker_emergency",
            branch_type = DiscreteControlledBranchType.BREAKER,
            ratings = (12.06, 13.0, 14.5), expected = (1206.0, 1300.0, 1450.0)),
        (label = "unset", branch_type = DiscreteControlledBranchType.SWITCH,
            ratings = (12.06, nothing, nothing), expected = (1206.0, nothing, nothing),
        ),
        (label = "unbounded", branch_type = DiscreteControlledBranchType.SWITCH,
            ratings = (PF.INFINITE_BOUND, PF.INFINITE_BOUND, PF.INFINITE_BOUND),
            expected = (unbounded_mva, nothing, nothing)),
    )
    @testset "$(case.label)" for case in cases
        sys = _single_switch_system(case.branch_type, case.ratings...)
        export_location =
            joinpath(test_psse_export_dir, string(version), "switch_ratings_$(case.label)")
        exporter = PSSEExporter(sys, version, export_location; overwrite = true)
        write_export(exporter, "switch_ratings"; overwrite = true)
        sys2 = read_system_with_metadata(joinpath(export_location, "switch_ratings"))
        sw2 = only(PSY.get_components(PSY.DiscreteControlledACBranch, sys2))
        @test PSY.get_discrete_branch_type(sw2) == case.branch_type
        @test PSY.get_rating(sw2, u"NU") ≈ case.expected[1]
        @test _rating_round_trips(PSY.get_rating_b(sw2, u"NU"), case.expected[2])
        @test _rating_round_trips(PSY.get_rating_c(sw2, u"NU"), case.expected[3])
    end
end

@testset "PSSE Exporter: discrete branch of type OTHER exports ($version)" for version in
                                                                               PF.PSSE_EXPORT_SUPPORTED_VERSIONS
    sys = _single_switch_system(DiscreteControlledBranchType.OTHER, 12.06, 13.0, 14.5)
    export_location = joinpath(test_psse_export_dir, string(version), "discrete_other")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "discrete_other"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "discrete_other"))
    if version == :v35
        branch = only(PSY.get_components(PSY.DiscreteControlledACBranch, sys2))
        @test PSY.get_discrete_branch_type(branch) == DiscreteControlledBranchType.OTHER
    else
        # v33 has no generic connector, so the branch comes back as a line.
        @test isempty(PSY.get_components(PSY.DiscreteControlledACBranch, sys2))
        branch = only(PSY.get_components(PSY.Line, sys2))
        @test PSY.get_r(branch, u"SU") ≈ 0.001
    end
    @test PSY.get_x(branch, u"SU") ≈ 0.01
    @test PSY.get_rating(branch, u"NU") ≈ 1206.0
end

@testset "PSSE Exporter: loads without a conformity field export ($version, $T)" for version in
                                                                                     PF.PSSE_EXPORT_SUPPORTED_VERSIONS,
    T in (PSY.MotorLoad, PSY.ShiftablePowerLoad)

    sys = _single_switch_system(DiscreteControlledBranchType.SWITCH, 12.06, 13.0, 14.5)
    load = T(nothing)
    PSY.set_name!(load, "extra")
    PSY.set_bus!(load, PSY.get_component(PSY.ACBus, sys, "bus_2"))
    PSY.set_available!(load, true)
    PSY.add_component!(sys, load)
    PSY.set_active_power!(load, 0.2u"SU")
    PSY.set_reactive_power!(load, 0.1u"SU")
    export_location = joinpath(test_psse_export_dir, string(version), "load_$(nameof(T))")
    exporter = PSSEExporter(sys, version, export_location; overwrite = true)
    write_export(exporter, "load"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "load"))
    loads = PSY.get_components(PSY.StaticLoad, sys2)
    @test length(loads) == 2
    match = only(
        l for l in loads if PSY.get_constant_active_power(l, u"NU") ≈ 20.0
    )
    @test PSY.get_constant_reactive_power(match, u"NU") ≈ 10.0
    @test PSY.get_conformity(match) == PSY.LoadConformity.NON_CONFORMING
end

@testset "PSSE Exporter: area schedules and off-area loads round-trip" begin
    # The re-import matches AREA INTERCHANGE records by area number, so the areas need
    # numeric names.
    sys = load_test_system("pti_case16_complete_sys")
    area1 = PSY.get_component(PSY.Area, sys, "1")
    area2 = PSY.Area(; name = "2", scheduled_net_interchange = nothing, input_basis = u"CU")
    PSY.add_component!(sys, area2)
    load = PSY.get_component(PSY.StaticLoad, sys, "load2011")
    PSY.set_area!(PSY.get_bus(load), area2)
    PSY.set_out_of_area_loads!(area1, PSY.ElectricLoad[load])
    PSY.set_scheduled_net_interchange!(area1, 0.25 * u"SU")
    PSY.set_scheduled_net_interchange!(area2, nothing)

    export_location = joinpath(test_psse_export_dir, "v33", "area_round_trip")
    exporter = PSSEExporter(sys, :v33, export_location; overwrite = true)
    write_export(exporter, "area_round_trip"; overwrite = true)
    sys2 = read_system_with_metadata(joinpath(export_location, "area_round_trip"))

    area1_2 = PSY.get_component(PSY.Area, sys2, "1")
    area2_2 = PSY.get_component(PSY.Area, sys2, "2")
    @test PSY.get_scheduled_net_interchange(area1_2, u"SU") ≈ 0.25
    @test isnothing(PSY.get_scheduled_net_interchange(area2_2, u"SU"))
    @test PSY.get_name.(PSY.get_out_of_area_loads(area1_2)) == ["load2011"]
    @test isempty(PSY.get_out_of_area_loads(area2_2))

    # A power flow drives PTOL from `interchange_tolerance` (pu on the system base).
    pf = ACPolarPowerFlow{NewtonRaphsonACPowerFlow}(; interchange_tolerance = 0.07)
    update_exporter!(exporter, pf)
    write_export(exporter, "area_round_trip_ptol"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "area_round_trip_ptol"))
    record = only(
        filter(
            l -> endswith(l, "'1'") && length(split(l, ",")) == 5,
            readlines(raw_path),
        ),
    )
    @test parse(Float64, split(record, ",")[4]) ≈ 0.07 * PSY.get_base_power(sys, u"NU")
end

@testset "PSSE Exporter: area names are sanitized to a valid ARNAME" begin
    sys = load_test_system("pti_case16_complete_sys")
    long_area = PSY.Area(;
        name = "-a_long_area_name", scheduled_net_interchange = 0.1, input_basis = u"CU",
    )
    PSY.add_component!(sys, long_area)
    export_location = joinpath(test_psse_export_dir, "v33", "long_area_name")
    exporter = PSSEExporter(sys, :v33, export_location; overwrite = true)
    write_export(exporter, "long_area_name"; overwrite = true)
    raw_path, _ = get_psse_export_paths(joinpath(export_location, "long_area_name"))
    @test any(endswith("'a_long_area_'"), readlines(raw_path))

    bad_area = PSY.Area(;
        name = "---", scheduled_net_interchange = 0.1, input_basis = u"CU")
    PSY.add_component!(sys, bad_area)
    bad_exporter = PSSEExporter(sys, :v33, export_location; overwrite = true)
    @test_throws r"Area \"---\"" write_export(bad_exporter, "bad_area"; overwrite = true)
end

@testset "update_exporter! keeps the voltage target of a PV bus that a Q limit made PQ" begin
    sys = _c_sys14()
    set_reactive_power_limits!(
        get_component(ThermalStandard, sys, "Bus8"),
        (min = -0.01 * u"SU", max = 0.02 * u"SU"))
    data = PowerFlowData(ACPowerFlow(; check_reactive_power_limits = true), sys)
    @test solve_power_flow!(data)
    ix = PF.get_bus_lookup(data)[8]
    @test data.bus_type[ix, 1] == ACBusTypes.PQ
    @test !isapprox(data.bus_magnitude[ix, 1], 1.09; atol = 1e-2)
    exporter = PSSEExporter(sys, :v33, mktempdir())
    update_exporter!(exporter, data)
    @test get_voltage_setpoint(get_bus(exporter.system, 8)) == 1.09
    @test exporter.solved_magnitudes[8] == data.bus_magnitude[ix, 1]
end

@testset "update_exporter! writes the active power that distributed slack moved" begin
    sys = _c_sys14()
    factors = Dict((ThermalStandard, "Bus1") => 0.5, (ThermalStandard, "Bus2") => 0.5)
    for pf in (
        ACPowerFlow(; generator_slack_participation_factors = factors),
        DCPowerFlow(; generator_slack_participation_factors = factors),
    )
        data = PowerFlowData(pf, sys)
        solve_power_flow!(data)
        rows = PF.generator_output_rows(PF.PowerFlowGeneratorActivePower, data, sys)
        rows = rows[ThermalStandard]
        exporter = PSSEExporter(sys, :v33, mktempdir())
        update_exporter!(exporter, data)
        exported = [
            get_active_power_setpoint(
                get_component(ThermalStandard, exporter.system, name), u"SU") for
            name in PF.get_names(rows)
        ]
        @test exported ≈ PF.get_values(rows)[:, 1]
        bus2 = findfirst(==("Bus2"), PF.get_names(rows))
        @test !isapprox(exported[bus2], 0.4; atol = 1e-3)
    end
end

@testset "update_exporter! with DC data keeps the reactive power setpoints" begin
    sys = _c_sys14()
    gen = get_component(ThermalStandard, sys, "Bus2")
    set_reactive_power_setpoint!(gen, 0.3 * u"SU")
    data = PowerFlowData(DCPowerFlow(), sys)
    solve_power_flow!(data)
    exporter = PSSEExporter(sys, :v33, mktempdir())
    update_exporter!(exporter, data)
    exported = get_component(ThermalStandard, exporter.system, "Bus2")
    @test get_reactive_power_setpoint(exported, u"SU") == 0.3
end

@testset "update_exporter! writes the power that a caller supplied for a null P" begin
    for pf in (ACPowerFlow(), DCPowerFlow())
        sys = _c_sys14()
        gen = get_component(ThermalStandard, sys, "Bus6")
        set_active_power_setpoint!(gen, nothing)
        data = PowerFlowData(pf, sys)
        PF.add_active_power!(data, gen, [0.2])
        solve_power_flow!(data)
        exporter = PSSEExporter(sys, :v33, mktempdir())
        update_exporter!(exporter, data)
        exported = get_component(ThermalStandard, exporter.system, "Bus6")
        @test get_active_power_setpoint(exported, u"SU") == 0.2
        @test isnothing(get_active_power_setpoint(gen, u"SU"))
    end
end

@testset "update_exporter! writes the solved P and the schedule of an enforced area" begin
    sys = _make_two_area_system()
    _set_slack!(sys, "Bus 6")
    _set_schedule!(sys, "Area2", -0.2)
    data = PowerFlowData(ACPolarPowerFlow(; net_interchange_control = true), sys)
    @test solve_power_flow!(data)
    @test !isempty(data.area_interchange.pristine_areas)
    exporter = PSSEExporter(sys, :v33, mktempdir())
    update_exporter!(exporter, data)
    area = get_component(Area, exporter.system, "Area2")
    @test isapprox(PSY.get_scheduled_net_interchange(area, u"SU"), -0.2; atol = 1e-12)
    groups = PF.generator_output_rows(PF.PowerFlowGeneratorActivePower, data, sys)
    for (T, rows) in groups, (i, name) in enumerate(PF.get_names(rows))
        machine = get_component(T, exporter.system, name)
        @test isapprox(
            PF._active_start(machine), PF.get_values(rows)[i, 1]; atol = 1e-8)
    end
end

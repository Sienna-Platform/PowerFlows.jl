# The dependency of PowerFlows on PowerNetworkMatrices: the guard for unexported names, and the
# rules that PowerFlows owns in place of them.

# Unexported names of PowerNetworkMatrices that `src` uses. The list can only shrink.
const PNM_INTERNAL_NAMES = [
    "AbstractBranchesParallel",
    "AbstractReductionAggregate",
    "BranchesSeries",
    "PowerNetworkMatrix",
    "ThreeWindingTransformerCircuit",
    "ZERO_IMPEDANCE_X_EPSILON",
    "_default_linear_solver",
    "_is_zero_impedance_arc",
    "_split_zero_impedance_reduction",
    "arc_dc_resistance",
    "arc_dc_shift_injection",
    "arc_equivalent_branches",
    "compute_parallel_circulating_flow",
    "compute_parallel_multiplier",
    "get_added_arc_impedance_map",
    "get_arc_axis",
    "get_arc_lookup",
    "get_arc_tuple",
    "get_bus_axis",
    "get_bus_lookup",
    "get_data",
    "get_direct_branch_map",
    "get_equivalent_b_from",
    "get_equivalent_b_to",
    "get_equivalent_g_from",
    "get_equivalent_g_to",
    "get_equivalent_r",
    "get_equivalent_shift",
    "get_equivalent_tap",
    "get_equivalent_x",
    "get_mapped_bus_number",
    "get_minimum_retained_impedance",
    "get_name",
    "get_parallel_branch_map",
    "get_reduce_reactive_power_injectors",
    "get_ref_bus_position",
    "get_removed_buses",
    "get_representative",
    "get_resistance_tolerance",
    "get_reverse_bus_search_map",
    "get_reverse_direct_branch_map",
    "get_reverse_parallel_branch_map",
    "get_reverse_series_branch_map",
    "get_segment_orientations",
    "get_series_branch_map",
    "get_susceptance_threshold",
    "get_transformer",
    "get_winding_number",
    "has_single_pi_equivalent",
    "is_factored",
    "solve!",
    "union_sets!",
    "ybus_branch_entries",
]

# The parser drops comments, and a docstring is a plain string literal, so only code counts.
_collect_pnm_names!(::Set{String}, ::Any) = nothing
function _collect_pnm_names!(found::Set{String}, ex::Expr)
    name = _pnm_name(ex)
    if isempty(name)
        foreach(arg -> _collect_pnm_names!(found, arg), ex.args)
    else
        push!(found, name)
    end
    return
end

# "" when `ex` is not `PNM.<name>` or `PNM.KLUWrapper.<name>`.
function _pnm_name(ex::Expr)
    (ex.head === :. && length(ex.args) == 2) || return ""
    owner, member = ex.args
    member isa QuoteNode || return ""
    owner === :PNM && return string(member.value)
    owner == :(PNM.KLUWrapper) && return "KLUWrapper.$(member.value)"
    return ""
end

function _unexported_pnm_uses()
    exported = Set(string.(names(PNM)))
    uses = Dict{String, Vector{String}}()
    src = joinpath(BASE_DIR, "src")
    for (dir, _, files) in walkdir(src), file in filter(endswith(".jl"), files)
        path = joinpath(dir, file)
        found = Set{String}()
        _collect_pnm_names!(found, Meta.parseall(read(path, String); filename = path))
        for name in setdiff(found, exported)
            push!(get!(() -> String[], uses, name), relpath(path, BASE_DIR))
        end
    end
    return uses
end

@testset "No new use of an unexported PowerNetworkMatrices name" begin
    uses = _unexported_pnm_uses()
    new_names = [
        "PNM.$name in $(join(sort(uses[name]), ", ")): do not add a dependency on an " *
        "internal name; propose an operation in PNM" for
        name in sort!(collect(setdiff(keys(uses), PNM_INTERNAL_NAMES)))
    ]
    @test isempty(new_names)
    unused = [
        "PNM.$name is not used: remove it from the list" for
        name in setdiff(PNM_INTERNAL_NAMES, keys(uses))
    ]
    @test isempty(unused)
end

@testset "Subnetwork groups and REF choice" begin
    # Islands {1, 4, 5} and {2, 3}, then bus 6 alone. Each island names its first REF bus.
    edges = [(4, 5), (1, 5), (3, 2)]
    I = [first.(edges); last.(edges); 1:6]
    J = [last.(edges); first.(edges); 1:6]
    Y = sparse(I, J, ones(ComplexF32, length(I)), 6, 6)
    bus_type = fill(PSY.ACBusTypes.PQ, 6)
    bus_type[[3, 4, 5, 6]] .= PSY.ACBusTypes.REF
    subnetworks =
        @test_logs (:warn, "Bus 6 is islanded") PF._find_subnetworks_for_reference_buses(
            Y, bus_type)
    @test subnetworks == Dict(4 => [1, 4, 5], 3 => [2, 3], 6 => [6])
end

@testset "DC operators are built once and owned by PowerFlowData" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = PowerFlowData(PF.vPTDFDCPowerFlow(), sys)
    @test vptdf.ba_matrix == PNM.BA_Matrix(PNM.Ybus(sys)).data
    @test isempty(PowerFlowData(PF.DCPowerFlow(), sys).ba_matrix)
    ac = PowerFlowData(PF.ACPowerFlow(), sys)
    @test PF._dc_start_factor(ac) === PF._dc_start_factor(ac)
    @test !PNM.is_factorized(PF.get_aux_network_matrix(ac))
    lazy = PowerFlowData(PF.ACPowerFlow(; dc_warm_start = false), sys)
    @test isnothing(lazy.dc_start_factor)
    @test PF._dc_power_flow_fallback!(ac, 1) && PF._dc_power_flow_fallback!(lazy, 1)
    @test ac.bus_angles == lazy.bus_angles
    # The helper builds AC data without the `dc_start_factor` keyword.
    helper = PF.make_and_initialize_power_flow_data(
        PF.ACPowerFlow(), sys, ac.power_network_matrix, ac.aux_network_matrix)
    @test isnothing(helper.dc_start_factor)
    @test PF._dc_power_flow_fallback!(helper, 1)
    @test helper.bus_angles == ac.bus_angles
end

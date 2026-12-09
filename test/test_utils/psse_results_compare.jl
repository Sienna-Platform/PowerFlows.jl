function psse_bus_results_compare(file_name::String, pf_results::Dict)
    pf_result_bus = CSV.read(file_name, DataFrame)

    v_diff = Float64[]
    angle_diff = Float64[]
    number = Int[]
    for (ix, n) in enumerate(eachrow(pf_result_bus))
        push!(v_diff, pf_results["bus_results"][ix, "Vm"] - n."Voltage (pu)")
        push!(
            angle_diff,
            pf_results["bus_results"][ix, "θ"] - (n."Angle (deg)" * (π / 180)),
        )
        push!(number, pf_results["bus_results"][ix, "bus_number"])
    end
    return v_diff, angle_diff, number
end

function psse_bus_results_compare(file_name::String, pf_results::Missing)
    throw(ArgumentError("pf_results are missing - calculation failed"))
end

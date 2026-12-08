import PowerOutputSchemas

function _concrete_subtypes(T::Type)
    if isconcretetype(T)
        return [T]
    end
    return reduce(vcat, [_concrete_subtypes(S) for S in InteractiveUtils.subtypes(T)])
end

@testset "PowerFlow output types match the quantities registry" begin
    entries = JSON3.read(read(PowerOutputSchemas.QUANTITIES_PATH, String)).entries
    types = _concrete_subtypes(PF.PowerFlowOutputType)
    @test !isempty(types)
    for T in types
        name = PF.entry_name(T)
        has_row = haskey(entries, Symbol(name))
        @test has_row
        if has_row
            row = entries[Symbol(name)]
            @test PF.quantity_kind(T) == row.quantity_kind
            @test IS.unit_system_name(PF.output_unit_system(T)) == row.unit_system
            if PF.output_unit_system(T) == IS.NU
                units = PF.natural_units(T)
            else
                units = "pu"
            end
            @test units == row.units
        end
    end
end

@testset "PowerFlow output type helpers" begin
    @test PF.output_dtype(PF.PowerFlowConverged) == "bool"
    @test PF.output_dtype(PF.PowerFlowVoltageAngle) == "f64"
    for T in _concrete_subtypes(PF.PowerFlowOutputType)
        @test !(nameof(T) in names(PowerFlows))
    end
end

@testset "has_output follows the stored field" begin
    sys = build_system(PSITestSystems, "c_sys5"; add_forecasts = false)
    data = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    @test PF.has_output(PF.PowerFlowVoltageMagnitude, data)
    @test !PF.has_output(PF.PowerFlowLossFactors, data)
    @test !PF.has_output(PF.PowerFlowVoltageStabilityFactors, data)
    data_lf = PowerFlowData(
        ACPowerFlow{NewtonRaphsonACPowerFlow}(; calculate_loss_factors = true),
        sys,
    )
    @test PF.has_output(PF.PowerFlowLossFactors, data_lf)
    @test_throws ErrorException PF.output_array(PF.PowerFlowVoltageStabilityFactors, data)
    @test PF.output_array(PF.PowerFlowLossFactors, data_lf) isa Matrix{Float64}
    @test PF.output_array(PF.PowerFlowHVDCNetPower, data) ===
          PF.get_bus_hvdc_net_power(data)
end

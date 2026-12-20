import PowerOutputSchemas

function _concrete_subtypes(T::Type)
    if isconcretetype(T)
        return [T]
    end
    return reduce(vcat, [_concrete_subtypes(S) for S in InteractiveUtils.subtypes(T)])
end

@testset "PowerFlow output types name a quantity kind and natural units" begin
    types = _concrete_subtypes(PF.PowerFlowOutputType)
    @test !isempty(types)
    for T in types
        @test PowerOutputSchemas.QuantityKind(PF.quantity_kind(T)) isa
              PowerOutputSchemas.QuantityKind
        if PF.output_unit_system(T) == IS.NU
            @test !isempty(PF.natural_units(T))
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

@testset "generator output types name their axis subset and cover every generator type" begin
    @test PF.axis_subset(PF.PowerFlowGeneratorActivePower) == "active_power"
    @test PF.axis_subset(PF.PowerFlowGeneratorReactivePower) == "reactive_power"
    @test Set(PF.GENERATOR_OUTPUT_TYPES) ==
          Set(_concrete_subtypes(PF.PowerFlowGeneratorOutputType))
end

@testset "AC data has both generator outputs and DC data has only the active one" begin
    sys = build_system(PSITestSystems, "c_sys5"; add_forecasts = false)
    ac = PowerFlowData(ACPowerFlow{NewtonRaphsonACPowerFlow}(), sys)
    @test PF.has_output(PF.PowerFlowGeneratorActivePower, ac)
    @test PF.has_output(PF.PowerFlowGeneratorReactivePower, ac)
    for pf in (DCPowerFlow(), PTDFDCPowerFlow(), vPTDFDCPowerFlow())
        dc = PowerFlowData(pf, sys)
        @test PF.has_output(PF.PowerFlowGeneratorActivePower, dc)
        @test !PF.has_output(PF.PowerFlowGeneratorReactivePower, dc)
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
end

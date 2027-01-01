module PowerFlows

export solve_power_flow
export DeviceControlMode
export LockedControl
export ContinuousControl
export DiscreteControl
export BandEdge
export BandMidpoint
export DCPowerFlow
export NewtonRaphsonACPowerFlow
export TrustRegionACPowerFlow
export LevenbergMarquardtACPowerFlow
export RobustHomotopyPowerFlow
export FastDecoupledACPowerFlow
export FDVariant
export FDDecoupled
export FDFixedJacobian
export FDScheme
export FDSchemeXB
export FDSchemeBX
export FastDecoupledXB
export FastDecoupledFixed
export ACPolarPowerFlow
export ACRectangularPowerFlow
export ACMixedPowerFlow
export ACPowerFlow
export GradientDescentACPowerFlow
export GeneralizedAdmittanceACPowerFlow
export ACPowerFlowSolverType
export AbstractDCPowerFlow
export PowerFlowEvaluationModel
export PTDFDCPowerFlow
export vPTDFDCPowerFlow
export SolutionParameters
export QLimitViolationPolicy
export IgnoreViolation
export WarnViolation
export StrictViolation
export LowVoltageLoadModel
export StrictConstantPower
export EllipticalLoadModel
export ConstantImpedanceLoadModel
export TieDefinition
export LinesOnly
export LinesAndLoads
export read_solution_parameters
export read_zero_impedance_reduction
export PSSEExportPowerFlow
export PSSEExporter
export update_exporter!
export write_export
export get_psse_export_paths
export FlowReporting
export ExitStatus
export FlatStartStage
export get_exit_status
export ControlledDeviceSet
export get_controlled_device_results
export solve_continuation_power_flow
export solve_continuation_power_flow!
export set_continuation_point!
export ContinuationResults
export ContinuationPoint
export get_points
export get_stop_reason
export has_nose
export get_nose
export get_loading
export get_transfer
export get_bus_magnitude
export get_bus_angles
export get_hvdc_results
export write_outputs
export load_outputs!
# "protected" (semi-stable because used in PSI) but not exported:
# PowerFlowData and related type aliases, solve_power_flow!, write_results

import Base: @kwdef
import Logging
import DataFrames
import DataFrames: Not
import PowerSystems as PSY
import PowerSystems: System
using PowerSystems: @u_str, PerUnit
import LinearAlgebra
import LinearAlgebra: norm, normalize!, dot, ldiv!, mul!
import JSON
import SparseArrays
import InfrastructureSystems as IS
import InfrastructureSystems: get_points
import PowerOutputSchemas
import PowerNetworkMatrices as PNM
import PowerNetworkMatrices: YBUS_ELTYPE
import KrylovKit
import SparseArrays:
    SparseMatrixCSC, SparseVector, sparse, sparsevec, AbstractSparseMatrix, spzeros
import DataStructures: OrderedDict
import Dates
import Printf: @sprintf
import LineSearches: BackTracking, LineSearchException

include("definitions.jl")
include("linear_solver_backend.jl")
include("inner_control/control_types.jl")
include("solution_parameters.jl")
# `AreaInterchangeData` must be defined before `power_flow_types.jl` references it in
# `ACJacobianStructureCache`; the rest of the `area_interchange/` family has its own
# later dependencies (LCC/VSC/discrete-control types, PowerFlowData).
include("area_interchange/area_types.jl")
include("branch_flow_results.jl")
include("psi_utils.jl")
include("powersystems_utils.jl")
include("power_flow_types.jl")
include("lcc_parameters.jl")
include("vsc_parameters.jl")
include("discrete_control/controlled_devices.jl")
include("discrete_control/control_metadata.jl")
include("inner_control/control_rows.jl")
include("area_interchange/tie_set.jl")
include("PowerFlowData.jl")
include("low_voltage_loads.jl")
include("lcc_utils.jl")
include("vsc_utils.jl")
include("common.jl")
include("area_interchange/enrollment.jl")
include("initialize_power_flow_data.jl")
include("update_power_flow_data.jl")
include("psse_solution_records.jl")
include("psse_export.jl")
include("dcpf_loss_injection.jl")
include("solve_dc_power_flow.jl")
include("state_indexing_helpers.jl")
include("area_interchange/area_residual.jl")
include("area_interchange/area_jacobian.jl")
include("ac_power_flow_residual.jl")
include("ac_power_flow_jacobian.jl")
include("rectangular_ci_power_flow_residual.jl")
include("rectangular_ci_setup.jl")
include("rectangular_ci_power_flow_jacobian.jl")
include("mixed_cpb_setup.jl")
include("mixed_cpb_power_flow_residual.jl")
include("mixed_cpb_power_flow_jacobian.jl")
include("discrete_control/control_sensitivity.jl")
include("inner_control/kernels.jl")
include("inner_control/polar_terms.jl")
include("inner_control/control_table.jl")
include("inner_control/results.jl")
include("inner_control/epsilon_continuation.jl")
include("inner_control/rect_mixed_terms.jl")
include("solve_ac_power_flow.jl")
include("residual_condition_diagnostics.jl")
include("power_flow_setup.jl")
include("power_flow_method.jl")
include("inner_control/solution_checks.jl")
include("inner_control/discrete_tier.jl")
include("fast_decoupled_matrices.jl")
include("staged_handoff.jl")
include("fast_decoupled_method.jl")
# RobustHomotopy's HessianSolver machinery (FixedStructureCHOLMOD, the JᵀJ nzval-pair
# cache) precedes levenberg-marquardt.jl because LMWorkspace reuses both as a struct
# field type and via the shared JᵀJ refill helpers.
include("RobustHomotopy/HessianSolver/fixed_structure_CHOLMOD.jl")
include("RobustHomotopy/HessianSolver/cholesky_solver.jl")
include("RobustHomotopy/homotopy_hessian.jl")
include("RobustHomotopy/robust_homotopy_method.jl")
include("levenberg-marquardt.jl")
include("gradient_descent_ac_power_flow.jl")
include("GeneralizedAdmittance/ga_partition.jl")
include("GeneralizedAdmittance/ga_shunts.jl")
include("GeneralizedAdmittance/ga_cache.jl")
include("GeneralizedAdmittance/ga_iteration.jl")
include("GeneralizedAdmittance/ga_lcc.jl")
include("GeneralizedAdmittance/ga_dc.jl")
include("GeneralizedAdmittance/ga_method.jl")
include("post_processing.jl")
include("continuation_power_flow.jl")
include("outputs/output_types.jl")
include("outputs/output_axes.jl")
include("outputs/generator_rows.jl")
include("outputs/write_outputs.jl")
include("outputs/load_outputs.jl")
end

const PSSE_DEFAULT = ""  # Used below in cases where we want to insert an empty field to signify the PSSE default
const PSSE_INFINITY = 9999.0

# PSS/E spec defaults for generator machine data PSY does not model (source impedance,
# step-up transformer, remote regulation, wind mode). v33 accepts a blank field and the
# reader substitutes these; v35 does not allow blanks, so the v35 record writes them
# explicitly. Values mirror the reader's own default table — do not diverge from it.
const PSSE_GEN_DEFAULT_IREG = 0
const PSSE_GEN_DEFAULT_NREG = 0
const PSSE_GEN_DEFAULT_ZR = 0.0
const PSSE_GEN_DEFAULT_ZX = 1.0
const PSSE_GEN_DEFAULT_RT = 0.0
const PSSE_GEN_DEFAULT_XT = 0.0
const PSSE_GEN_DEFAULT_GTAP = 1.0
const PSSE_GEN_DEFAULT_RMPCT = 100.0
const PSSE_GEN_DEFAULT_BASLOD = 0
const PSSE_GEN_DEFAULT_WMOD = 0
const PSSE_GEN_DEFAULT_WPF = 1.0
const PSSE_BUS_TYPE_MAP = Dict(
    PSY.ACBusTypes.PQ => 1,
    PSY.ACBusTypes.PV => 2,
    PSY.ACBusTypes.REF => 3,
    # SLACK is an area-interchange (ISW) designation on a PV bus, so IDE=2. Mapping it to 3
    # would emit a second swing bus. The AREA INTERCHANGE record carries the ISW.
    PSY.ACBusTypes.SLACK => 2,
    PSY.ACBusTypes.ISOLATED => 4,
)
const PSSE_DEFAULT_PTOL = 10.0
const PSSE_BRANCH_SPECIAL_CHARACTERS = ["&", "@", "*"]
const DISCRETE_BRANCH_MAP = Dict(
    PSY.DiscreteControlledBranchType.SWITCH => "*",
    PSY.DiscreteControlledBranchType.BREAKER => "@",
)

# Winding categories to map IC data to the transformer windings
const WINDING_CATEGORIES = [
    PSY.WindingCategory.PRIMARY_WINDING,
    PSY.WindingCategory.SECONDARY_WINDING,
    PSY.WindingCategory.TERTIARY_WINDING,
]

# Circuit selector per winding category. Every per-winding quantity (base voltage, turns ratio,
# α, rating, winding group) lives on the winding's `PSY.TransformerCircuit`, so the category
# only has to pick which circuit to read.
const WINDING_CIRCUITS = Dict(
    PSY.WindingCategory.PRIMARY_WINDING => PSY.get_primary_circuit,
    PSY.WindingCategory.SECONDARY_WINDING => PSY.get_secondary_circuit,
    PSY.WindingCategory.TERTIARY_WINDING => PSY.get_tertiary_circuit,
)

# Each of the groups in the PSS/E v33 standard
const PSSE_GROUPS = [
    "Case Identification Data",
    "Bus Data",
    "Load Data",
    "Fixed Shunt Data",
    "Generator Data",
    "Non-Transformer Branch Data",
    "Transformer Data",
    "Area Interchange Data",
    "Two-Terminal DC Transmission Line Data",
    "Voltage Source Converter (VSC) DC Transmission Line Data",
    "Transformer Impedance Correction Tables",
    "Multi-Terminal DC Transmission Line Data",
    "Multi-Section Line Grouping Data",
    "Zone Data",
    "Interarea Transfer Data",
    "Owner Data",
    "FACTS Device Data",
    "Switched Shunt Data",
    "GNE Device Data",
    "Induction Machine Data",
    "Q Record",
]

# Extra groups for PSS/E v35 standard
const PSSE_V35_EXTRA_GROUPS = [
    "Switching Device Data",
    "Substation Data",
]

const PSSE_RAW_BUFFER_SIZEHINT = 1024
const PSSE_MD_BUFFER_SIZEHINT = 1024

# Header comments for v35 format (ordered by data section)
const PSSE_V35_HEADERS = Dict{String, String}(
    "Case Identification Data" => "@!IC,SBASE,REV,XFRRAT,NXFRAT,BASFRQ",
    "Bus Data" => "@!   I,'NAME        ', BASKV, IDE,AREA,ZONE,OWNER, VM,        VA,    NVHI,   NVLO,   EVHI,   EVLO",
    "Load Data" => "@!   I,'ID',STAT,AREA,ZONE,      PL,        QL,        IP,        IQ,        YP,        YQ, OWNER,SCALE,INTRPT,  DGENP,     DGENQ,DGENF,'  LOAD TYPE '",
    "Fixed Shunt Data" => "@!   I,'ID',STATUS,  GL,        BL",
    "Generator Data" => "@!   I,'ID',      PG,        QG,        QT,        QB,     VS,    IREG,NREG,     MBASE,     ZR,         ZX,         RT,         XT,     GTAP,STAT, RMPCT,      PT,        PB,BASLOD,O1,    F1,  O2,    F2,  O3,    F3,  O4,    F4,WMOD, WPF",
    "Non-Transformer Branch Data" => "@!   I,     J,'CKT',      R,           X,       B,                   'N A M E'                 ,  RATE1,  RATE2,  RATE3,  RATE4,
@!      RATE5,  RATE6,  RATE7,  RATE8,  RATE9, RATE10, RATE11, RATE12,   GI,      BI,      GJ,      BJ,STAT,MET, LEN,  O1,  F1,    O2,  F2,    O3,  F3,    O4,  F4",
    "Switching Device Data" => "@!   I,     J,'CKT',          X,  RATE1,  RATE2,  RATE3,  RATE4,  RATE5,  RATE6,  RATE7,  RATE8,  RATE9, RATE10, RATE11, RATE12, STAT,NSTAT,  MET,STYPE,'NAME'",
    "Transformer Data" => """
@!   I,     J,     K,'CKT',CW,CZ,CM,     MAG1,        MAG2,NMETR,               'N A M E',               STAT,O1,  F1,    O2,  F2,    O3,  F3,    O4,  F4,     'VECGRP', ZCOD
@!   R1-2,       X1-2, SBASE1-2,     R2-3,       X2-3, SBASE2-3,     R3-1,       X3-1, SBASE3-1, VMSTAR,   ANSTAR
@!WINDV1, NOMV1,   ANG1, RATE1-1, RATE1-2, RATE1-3, RATE1-4, RATE1-5, RATE1-6, RATE1-7, RATE1-8, RATE1-9,RATE1-10,RATE1-11,RATE1-12,COD1,CONT1,NOD1,  RMA1,   RMI1,   VMA1,   VMI1, NTP1,TAB1, CR1,    CX1,  CNXA1
@!WINDV2, NOMV2,   ANG2, RATE2-1, RATE2-2, RATE2-3, RATE2-4, RATE2-5, RATE2-6, RATE2-7, RATE2-8, RATE2-9,RATE2-10,RATE2-11,RATE2-12,COD2,CONT2,NOD2,  RMA2,   RMI2,   VMA2,   VMI2, NTP2,TAB2, CR2,    CX2,  CNXA2
@!WINDV3, NOMV3,   ANG3, RATE3-1, RATE3-2, RATE3-3, RATE3-4, RATE3-5, RATE3-6, RATE3-7, RATE3-8, RATE3-9,RATE3-10,RATE3-11,RATE3-12,COD3,CONT3,NOD3,  RMA3,   RMI3,   VMA3,   VMI3, NTP3,TAB3, CR3,    CX3,  CNXA3""",
    "Two-Terminal DC Transmission Line Data" => """
@!  'NAME',   MDC,    RDC,     SETVL,    VSCHD,    VCMOD,    RCOMP,   DELTI,METER,   DCVMIN,CCCITMX,CCCACC
@! IPR,NBR,  ANMXR,  ANMNR,   RCR,    XCR,   EBASR,  TRR,    TAPR,   TMXR,   TMNR,   STPR,    ICR,NDR,   IFR,   ITR,'IDR', XCAPR
@! IPI,NBI,  ANMXI,  ANMNI,   RCI,    XCI,   EBASI,  TRI,    TAPI,   TMXI,   TMNI,   STPI,    ICI,NDI,   IFI,   ITI,'IDI', XCAPI""",
    "Voltage Source Converter (VSC) DC Transmission Line Data" => """
@!  'NAME',   MDC,  RDC,   O1,  F1,    O2,  F2,    O3,  F3,    O4,  F4
@!IBUS,TYPE,MODE,  DCSET,  ACSET,  ALOSS,  BLOSS,MINLOSS,  SMAX,   IMAX,   PWF,     MAXQ,   MINQ, VSREG,NREG, RMPCT""",
    "Transformer Impedance Correction Tables" => """
@!I,  T1,   Re(F1), Im(F1),   T2,   Re(F2), Im(F2),   T3,   Re(F3), Im(F3),   T4,   Re(F4), Im(F4),   T5,   Re(F5), Im(F5),   T6,   Re(F6), Im(F6)
@!    T7,   Re(F7), Im(F7),   T8,   Re(F8), Im(F8),   T9,   Re(F9), Im(F9),   T10, Re(F10),Im(F10),   T11, Re(F11),Im(F11),   T12, Re(F12),Im(F12)
@!      ...""",
    "Area Interchange Data" => "@! I,  ISW,   PDES,    PTOL,  'ARNAME'",
    "Zone Data" => "@! I,   'ZONAME'",
    "FACTS Device Data" => "@!  'NAME',         I,     J,MODE,PDES,   QDES,  VSET,   SHMX,   TRMX,   VTMN,   VTMX,   VSMX,    IMX,   LINX,   RMPCT,OWNER,  SET1,    SET2,VSREF, FCREG,NREG,   'MNAME'",
    "Switched Shunt Data" => "@!   I,'ID',MODSW,ADJM,ST, VSWHI,  VSWLO, SWREG,NREG, RMPCT,   'RMIDNT',     BINIT,S1,N1,    B1, S2,N2,    B2, S3,N3,    B3, S4,N4,    B4, S5,N5,    B5, S6,N6,    B6, S7,N7,    B7, S8,N8,    B8",
    "GNE Device Data" => """
@!  'NAME',        'MODEL',     NTERM,BUS1...BUSNTERM,NREAL,NINTG,NCHAR
@!ST,OWNER,NMETR
@! REAL1...REAL(MIN(10,NREAL))
@! INTG1...INTG(MIN(10,NINTG))
@! CHAR1...CHAR(MIN(10,NCHAR))""",
    "Induction Machine Data" => "@!   I,'ID',ST,SC,DC,AREA,ZONE,OWNER,TC,BC,  MBASE, RATEKV,PC,  PSET,      H,       A,       B,       D,       E,     RA,        XA,        XM,        R1,        X1,        R2,        X2,        X3,       E1,    SE1,   E2,    SE2,   IA1,   IA2, XAMULT",
)

@kwdef struct PSSEExportPowerFlow <: PowerFlowEvaluationModel
    psse_version::Symbol
    export_dir::String
    name::String = PSSE_DEFAULT_EXPORT_NAME
    write_comments::Bool = false
    overwrite::Bool = false
end

"""
    PSSEExportPowerFlow(psse_version::Symbol, export_dir::AbstractString; kwargs...)

An evaluation model for exporting power flow results to PSSE format.

Arguments:
- `psse_version::Symbol`: The version of PSSE to export to. Must be among `$PSSE_EXPORT_SUPPORTED_VERSIONS`.
- `export_dir::AbstractString`: The directory where the PSSE files will be exported.
Optional keyword arguments:
- `name::AbstractString`: The base name for the exported files. Defaults to `\"$PSSE_DEFAULT_EXPORT_NAME\"`.
- `write_comments::Bool`: Whether to write comments in the exported files. Defaults to `false`.
- `overwrite::Bool`: Whether to overwrite the file if it exists already. Defaults to `false`.
"""
PSSEExportPowerFlow(psse_version::Symbol, export_dir::AbstractString; kwargs...) =
    PSSEExportPowerFlow(; psse_version = psse_version, export_dir = export_dir, kwargs...)

get_exporter(pfem::PowerFlowEvaluationModel) = pfem.exporter
get_exporter(::PSSEExportPowerFlow) = nothing

"""
Expand a single `PowerFlowEvaluationModel` into its possibly multiple parts for separate
evaluation. Namely, if `pfem` contains a non-nothing `exporter`, return `[pfem, exporter]`,
else return `[pfem]`.
"""
function flatten_power_flow_evaluation_model(pfem::PowerFlowEvaluationModel)
    exporter = get_exporter(pfem)
    return if isnothing(exporter)
        PowerFlowEvaluationModel[pfem]
    else
        PowerFlowEvaluationModel[pfem, exporter]
    end
end

"""
Structure to perform an export from a Sienna System, plus optional updates from
`PowerFlowData`, to the PSS/E format.

Construct this object from a [`PowerSystems.System`](@extref) and a PSS/E version,
update using `update_exporter` with any new data as relevant, and perform the export with
`write_export`. Writes a `<name>.raw` file and a `<name>_export_metadata.json` file with
transformations that had to be made to conform to PSS/E naming rules, which can be parsed by
PowerSystems.jl to perform a round trip with the names restored.

A v35 export also carries the parameters of the solve that produced the data, in the
system-wide solution records, so the exported case reloads as the problem PowerFlows
actually solved rather than one with every adjustment disabled. The exporter learns them
from `update_exporter!` — either the `PowerFlowData` of a solve, or an evaluation model
passed directly. Without that it writes the format defaults, unchanged. The v33 raw format
has no such section, so a v33 export warns and drops them.

The `PQBRAK` field holds only the break voltage. It does not keep
[`ConstantImpedanceLoadModel`](@ref): a reload gives [`EllipticalLoadModel`](@ref).

# Arguments:
  - `base_system::PSY.System`: the system to be exported. Later updates may change power
    flow-related values but may not fundamentally alter the system
  - `psse_version::Symbol`: the version of PSS/E to target, must be one of
    `$PSSE_EXPORT_SUPPORTED_VERSIONS`
  - `write_comments::Bool = false`: whether to add the customary-but-not-in-spec-annotations
    after a slash on the first line and at group boundaries
  - `name::AbstractString = "export"`: the base name of the export
  - `step = nothing`: optional step data to append to the base export name. User is
    responsible for updating the step data. If the step data is `nothing`, it is not used;
    if it is a tuple or vector, it is joined with \\_ and concatted; else it is concatted
    after \\_.
  - `overwrite::Bool = false`: `true` to silently overwrite existing exports, `false` to
    throw an error if existing results are encountered
"""
mutable struct PSSEExporter <: SystemPowerFlowContainer
    system::PSY.System
    # Identity of the system passed at construction. `system` is a `fast_deepcopy_system`,
    # which mints a fresh metadata UUID, so its own UUID cannot serve as the identity to
    # validate later `update_exporter!` calls against.
    base_system_uuid::Base.UUID
    psse_version::Symbol
    export_dir::String
    name::String
    write_comments::Bool
    overwrite::Bool
    # A label folded into the export directory name by `_step_to_string`: `nothing`, an
    # iterable such as `(year, period)`, or a bare scalar. E.g. `name = "foo"` with
    # `step = (1, 2)` exports as `foo_1_2.raw`. Untyped on purpose: POM dispatches on the
    # invariant `PowerFlowEvaluationData{PSSEExporter}`, so the type takes no parameter.
    step::Any
    raw_buffer::IOBuffer  # Persist an IOBuffer to reduce allocations on repeated exports
    md_dict::OrderedDict{String, Any}  # Persist metadata to avoid unnecessary recomputation
    md_valid::Bool  # If this is true, the metadata need not be reserialized
    md_buffer::IOBuffer  # Cache a serialized version of the metadata
    components_cache::Dict{String, Any}  # Cache sorted lists of components to reduce allocations
    # `nothing` when driven standalone. Held separately from the model because a call-site
    # keyword can override the parameters; see `write_solution_records`.
    source_model::Union{Nothing, PowerFlowEvaluationModel}
    source_parameters::Union{Nothing, SolutionParameters}
    # The solved angle (radians) and magnitude (per unit) of each bus by bus number, set by
    # `update_exporter!` with the data of a solve. The System holds no solved voltages, so the
    # bus records read them from here. DC data has no magnitudes and fills only the angles.
    solved_angles::Dict{Int, Float64}
    solved_magnitudes::Dict{Int, Float64}
    # For each bus of the solved data: its magnitude if it has a constant-power load, and if it has
    # a constant-current load. Inf without that load.
    load_voltages::Vector{NTuple{2, Float64}}

    function PSSEExporter(
        base_system::PSY.System,
        psse_version::Symbol,
        export_dir::AbstractString;
        name::AbstractString = PSSE_DEFAULT_EXPORT_NAME,
        write_comments::Bool = false,
        overwrite::Bool = false,
        step = nothing,
    )
        (psse_version in PSSE_EXPORT_SUPPORTED_VERSIONS) ||
            throw(
                ArgumentError(
                    "PSS/E version $psse_version is not supported, must be one of $PSSE_EXPORT_SUPPORTED_VERSIONS",
                ),
            )
        system = PSY.fast_deepcopy_system(base_system; skip_supplemental_attributes = false)
        mkpath(export_dir)
        new(
            system,
            PSY.get_system_uuid(base_system),
            psse_version,
            String(export_dir),
            String(name),
            write_comments,
            overwrite,
            step,
            IOBuffer(),
            OrderedDict{String, Any}(),
            false,
            IOBuffer(),
            Dict{String, Any}(),
            nothing,
            nothing,
            Dict{Int, Float64}(),
            Dict{Int, Float64}(),
            NTuple{2, Float64}[],
        )
    end
end

supports_multi_period(::PSSEExporter) = false

_value_or_default(val, default) = isnothing(val) ? default : val

"""
Write v35 header comments for a given section if applicable.
"""
function write_v35_header(io::IO, exporter::PSSEExporter, section_name::String)
    if exporter.psse_version == :v35 && haskey(PSSE_V35_HEADERS, section_name)
        header = PSSE_V35_HEADERS[section_name]
        println(io, header)
    end
end

function update_version_group(psse_version::Symbol)
    groups = copy(PSSE_GROUPS)
    if psse_version == :v35
        # Insert v35-specific group at the correct position
        switching_idx = findfirst(==("Non-Transformer Branch Data"), groups) + 1
        insert!(groups, switching_idx, "Switching Device Data")
        substation_idx = findfirst(==("Induction Machine Data"), groups) + 1
        insert!(groups, substation_idx, "Substation Data")
    end
    return groups
end

function _validate_same_system(exporter::PSSEExporter, sys::PSY.System)
    return exporter.base_system_uuid == PSY.get_system_uuid(sys)
end

"""
Update the `PSSEExporter` with new `data`.

The export then writes the solved voltage magnitude and angle of each bus at time step 1. A
generator at a bus without a voltage setpoint takes the solved magnitude as its `VS`. A DC solve
has no magnitudes, so after one the export writes the solved angles and keeps the voltage
setpoint of every bus (1.0 without one).

Throw an `ArgumentError`, before any change to the exporter, when `data` holds no converged
solve at time step 1: data never solved, data whose solve failed (it leaves NaN in that step),
and data after [`load_outputs!`](@ref), which resets the convergence flag. Call
[`solve_power_flow!`](@ref) first; after a load of a solved artifact it takes no iteration.

# Arguments:
  - `exporter::PSSEExporter`: the exporter to update
  - `data::PSY.PowerFlowData`: the new data. Must correspond to the
    [`PowerSystems.System`](@extref) with which the exporter was constructed.
"""
function update_exporter!(exporter::PSSEExporter, data::PowerFlowData)
    if !first(get_converged(data))
        throw(
            ArgumentError(
                "update_exporter! found no converged solve at time step " *
                "\"$(get_time_step_map(data)[1])\" of the data. Call solve_power_flow! " *
                "first: a failed solve leaves NaN, and load_outputs! resets the " *
                "convergence flag.",
            ),
        )
    end
    if !isnothing(get_controlled_devices(data))
        # exporter.system is a deepcopy: applying the solved device settings here keeps
        # the exported case self-consistent without touching the user's system.
        write_device_settings!(exporter.system, data)
    end
    # This call marks a solve as having happened, so it's where the exporter learns the
    # parameters the solve ran with.
    _attach_source_model!(exporter, get_pf(data))
    # NOTE this relies on exporter.system being a deepcopy of the original system so we're not changing that one here
    update_system!(exporter.system, data)
    _write_lcc_taps!(exporter.system, data)
    _store_solved_voltages!(exporter, data)
    _sync_scheduled_net_interchange!(exporter.system, data)
    return
end

# The solved LCC tap settings of time step 1. `tap` in `data` is a DC to AC ratio.
function _write_lcc_taps!(sys::PSY.System, data::ACPowerFlowData)
    for (i, name) in enumerate(data.lcc.names)
        lcc = PSY.get_component(PSY.TwoTerminalLCCLine, sys, name)
        # A converter without transformer data has no tap setting.
        for (converter, set_tap!) in (
            (data.lcc.rectifier, PSY.set_rectifier_tap_setting!),
            (data.lcc.inverter, PSY.set_inverter_tap_setting!),
        )
            if !iszero(converter.tap_base[i])
                set_tap!(lcc, converter.tap_base[i] / converter.tap[i, 1])
            end
        end
    end
    return
end

_write_lcc_taps!(::PSY.System, ::PowerFlowData) = nothing

# Time step 1, as `update_system!` writes. `update_system!` rejects every network reduction, so
# the only bus without an entry is an ISOLATED one, which PNM records as removed; its record
# falls back to its setpoint.
function _store_solved_voltages!(exporter::PSSEExporter, data::PowerFlowData)
    _check_solved_voltages(data, 1)
    empty!(exporter.solved_angles)
    empty!(exporter.solved_magnitudes)
    _store_load_voltages!(exporter, data)
    nrd = get_network_reduction_data(data)
    removed_buses = PNM.get_removed_buses(nrd)
    bus_lookup = get_bus_lookup(data)
    in_power_flow(bus::PSY.ACBus) = !(PSY.get_number(bus) in removed_buses)
    for bus in PSY.get_components(in_power_flow, PSY.ACBus, exporter.system)
        number = PSY.get_number(bus)
        row = bus_lookup[PNM.get_mapped_bus_number(nrd, number)]
        exporter.solved_angles[number] = data.bus_angles[row, 1]
        _store_solved_magnitude!(exporter, data, number, row)
    end
    return
end

function _store_solved_magnitude!(
    exporter::PSSEExporter,
    data::ACPowerFlowData,
    number::Int,
    row::Int,
)
    exporter.solved_magnitudes[number] = data.bus_magnitude[row, 1]
    return
end

# The magnitudes of DC data are a placeholder 1.0.
_store_solved_magnitude!(
    ::PSSEExporter,
    ::PowerFlowData{<:AbstractDCPowerFlow},
    ::Int,
    ::Int,
) = nothing

function _store_load_voltages!(exporter::PSSEExporter, data::ACPowerFlowData)
    resize!(exporter.load_voltages, size(data.bus_magnitude, 1))
    for ix in eachindex(exporter.load_voltages)
        V = data.bus_magnitude[ix, 1]
        exporter.load_voltages[ix] = (
            _voltage_of_load(
                V,
                data.bus_active_power_withdrawals[ix, 1],
                data.bus_reactive_power_withdrawals[ix, 1],
            ),
            _voltage_of_load(
                V,
                data.bus_active_power_constant_current_withdrawals[ix, 1],
                data.bus_reactive_power_constant_current_withdrawals[ix, 1],
            ),
        )
    end
    return
end

# A DC solve has no load model.
_store_load_voltages!(
    exporter::PSSEExporter,
    ::PowerFlowData{<:AbstractDCPowerFlow},
) = empty!(exporter.load_voltages)

function _voltage_of_load(V::Float64, P::Float64, Q::Float64)
    if iszero(P) && iszero(Q)
        return Inf
    end
    return V
end

# The number of buses where the load of the file differs from the load of the solve. The reader of
# the file reduces a constant-power load below PQBRAK and a constant-current load below 0.5 pu.
function _count_export_mismatch(m::LowVoltageLoadModel, loads::Vector{NTuple{2, Float64}})
    pqbrak = _pqbrak(m)
    return count(
        v -> first(v) < pqbrak || last(v) < CONSTANT_CURRENT_BREAK_VOLTAGE,
        loads,
    )
end
# PSS/E uses this load model itself, so the file gives the load of the solve.
_count_export_mismatch(::EllipticalLoadModel, loads::Vector{NTuple{2, Float64}}) = 0

function _warn_export_load_model(exporter::PSSEExporter)
    params = exporter.source_parameters
    isnothing(params) && return
    m = params.low_voltage_load_model
    n_buses = _count_export_mismatch(m, exporter.load_voltages)
    iszero(n_buses) && return
    @warn "The PSS/E file does not give the result of the solve at $n_buses bus(es). The file \
        holds the nominal load. PSS/E reduces a constant-power load below PQBRAK = $(_pqbrak(m)) \
        pu and a constant-current load below $CONSTANT_CURRENT_BREAK_VOLTAGE pu. The solve used \
        $(nameof(typeof(m)))."
    return
end

# VM and VA (degrees) of a bus record: the solved magnitude and angle after a solve, otherwise
# the voltage setpoint (1.0 without one) and angle 0.
function _bus_record_voltage(exporter::PSSEExporter, bus::PSY.ACBus)
    number = PSY.get_number(bus)
    magnitude = get(exporter.solved_magnitudes, number) do
        something(PSY.get_voltage_setpoint(bus), 1.0)
    end
    return (magnitude, rad2deg(get(exporter.solved_angles, number, 0.0)))
end

# The export is one snapshot, and `update_system!` writes time step 1. The AREA INTERCHANGE
# record takes its PDES from the system, so write the time step 1 target into it.
_sync_scheduled_net_interchange!(::PSY.System, ::PowerFlowData) = nothing

function _sync_scheduled_net_interchange!(sys::PSY.System, data::ACPowerFlowData)
    for area in data.area_interchange.pristine_areas
        PSY.set_scheduled_net_interchange!(
            PSY.get_component(PSY.Area, sys, area.name),
            area.pdes[1] * u"SU",
        )
    end
    return
end

"""
Update the `PSSEExporter` with the evaluation model whose parameters the export should
report, without also updating the system.

Use this when the solve parameters were passed at the call site rather than stored on the
model — `solve_power_flow!(data; tol = 1e-8)` — since only the caller knows them:

```julia
update_exporter!(exporter, pf; solver_kwargs = (; tol = 1e-8))
```

# Arguments:
  - `exporter::PSSEExporter`: the exporter to update
  - `pf::PowerFlowEvaluationModel`: the model that was solved
  - `solver_kwargs`: parameters passed at the call site, which override the model's own
"""
function update_exporter!(
    exporter::PSSEExporter,
    pf::PowerFlowEvaluationModel;
    solver_kwargs = (;),
)
    _attach_source_model!(exporter, pf; solver_kwargs = solver_kwargs)
    return
end

# Keeps the model and parameters separate rather than rebuilding the model around overridden
# parameters — a generic rebuild would silently drop each formulation's own fields.
function _attach_source_model!(
    exporter::PSSEExporter,
    pf::PowerFlowEvaluationModel;
    solver_kwargs = (;),
)
    if exporter.psse_version == :v33
        @warn(
            "The PSS/E v33 raw format has no system-wide solution data section, so the " *
            "power flow solve parameters are not exported. Use psse_version = :v35 to " *
            "carry them.",
            maxlog = 1,
        )
    end
    params = get_solution_parameters(pf)
    isempty(solver_kwargs) || (params = _override(params; solver_kwargs...))
    exporter.source_model = pf
    exporter.source_parameters = params
    return
end

"Force all cached information (serialized metadata, component lists, etc.) to be regenerated"
function reset_caches(exporter::PSSEExporter)
    take!(exporter.raw_buffer)
    empty!(exporter.components_cache)
    exporter.md_valid = false
    # We do not clear the md_buffer here, but !md_valid implies that its contents are not valid
end

"""
Update the `PSSEExporter` with new `data`.

# Arguments:
  - `exporter::PSSEExporter`: the exporter to update
  - `data::PSY.System`: system containing the new data. Must be fundamentally the same \
  [`PowerSystems.System`](@extref) as the one with which the exporter was
    constructed, just with different values — this is the user's responsibility, we do not
    exhaustively verify it.

The update drops the solved voltages that an earlier [`update_exporter!`](@ref) with
`PowerFlowData` stored, so the bus records go back to the voltage setpoints (1.0 without one)
and angle 0.
"""
function update_exporter!(exporter::PSSEExporter, data::PSY.System)
    _validate_same_system(exporter, data) || throw(
        ArgumentError(
            "System passed to update_exporter must be the same system as the one with which the exporter was constructed, just with different values",
        ),
    )
    exporter.system = PSY.fast_deepcopy_system(data)
    empty!(exporter.solved_angles)
    empty!(exporter.solved_magnitudes)
    empty!(exporter.load_voltages)
    reset_caches(exporter)
    return
end

fastprint(io::IO, val) = print(io, val)
# RAW numerics are read into Fortran single precision, so print the shortest string that
# round-trips as Float32 rather than the full Float64 precision.
fastprint(io::IO, val::Float64) = print(io, Float32(val))

function fastprintdelim(io, val, delim = ", ")
    fastprint(io, val)
    fastprint(io, delim)
end

function fastprintln(io, val, ln = "\n")
    fastprint(io, val)
    fastprint(io, ln)
end

# call fastprintdelim multiple times on val, unrolled
macro fastprintdelim_multi(io, val, newline::Bool, mult::Int)
    local exprs = [Expr(:call, :fastprintdelim, esc(io), esc(val)) for _ in 1:(mult - 1)]
    local lastCall = newline ? :fastprintln : :fastprintdelim
    local lastExpr = Expr(:call, lastCall, esc(io), esc(val))
    return Expr(:block, exprs..., lastExpr)
end
# call fastprintdelim on each item in vals, unrolled
macro fastprintdelim_unroll(io, newline::Bool, vals...)
    local allButLast = vals[begin:(end - 1)]
    local exprs = [Expr(:call, :fastprintdelim, esc(io), esc(item)) for item in allButLast]
    local lastCall = newline ? :fastprintln : :fastprintdelim
    local lastExpr = Expr(:call, lastCall, esc(io), esc(vals[end]))
    return Expr(:block, exprs..., lastExpr)
end

function fastprintdelim_psse_default_ownership(io::IO)
    @fastprintdelim_multi(io, PSSE_DEFAULT, false, 8)
end

function fastprintln_psse_default_ownership(io::IO)
    @fastprintdelim_multi(io, PSSE_DEFAULT, true, 8)
end

function end_group(
    io::IO,
    md::AbstractDict,
    exporter::PSSEExporter,
    group_name::String,
    written::Bool,
)
    groups = update_version_group(exporter.psse_version)
    current_index = findfirst(==(group_name), groups)

    end_msg = "0"
    if exporter.write_comments
        end_msg *= " / End of $group_name"
        if current_index < length(groups) && groups[current_index + 1] != "Q Record"
            next_group = groups[current_index + 1]
            end_msg *= ", Begin $next_group"
        end
    end
    println(io, end_msg)
    exporter.md_valid || (md["record_groups"][group_name] = written)
end

"""
Parse a value to Int64, handling strings, floats, and PSSE_DEFAULT.
Returns PSSE_DEFAULT for non-whole numbers or invalid values.
"""
_to_float(x::Number) = Float64(x)
_to_float(x::AbstractString) = tryparse(Float64, x)
_to_float(::Any) = nothing
function _permissive_parse_int(x)
    (x == PSSE_DEFAULT || x == "") && return PSSE_DEFAULT

    n = _to_float(x)
    isnothing(n) && return PSSE_DEFAULT
    (round(n) == n) || return PSSE_DEFAULT
    return Int64(n)
end

"""
If `val` is empty, returns `T()`; if not, asserts that `val isa T` and returns `val`. Has nice type checker semantics.

# Examples
```julia
convert_empty(Vector{String}, [])  # -> String[]
convert_empty(Vector{String}, ["a"])  # -> ["a"]
convert_empty(Vector{String}, [2])  # -> TypeError: in typeassert, expected Vector{String}, got a value of type Vector{Int64}
Base.return_types(Base.Fix1(convert_empty, Vector{String}))  # -> [Vector{String}]
```
"""
convert_empty(::Type{T}, val) where {T} = isempty(val) ? T() : val::T
const convert_empty_stringvec = Base.Fix1(convert_empty, Vector{String})

# PERF could be improved by appending to the buffer rather than doing string interpolation, seems unnecessary
_psse_quote_string(s::String) = "'$s'"

branch_to_bus_numbers(branch::PSY.Branch) =
    PSY.get_number.((PSY.get_from_bus(branch), PSY.get_to_bus(branch)))::Tuple{Int, Int}

function branch_to_bus_numbers(
    branch::PSY.ThreeWindingTransformer,
)
    # Each circuit's arc runs terminal bus -> star bus, so the terminal is the `from` bus.
    return PSY.get_number.(
        PSY.get_from.(PSY.get_arc.(PSY.get_circuits(branch))),
    )::Tuple{Int, Int, Int}
end

"Throw a `NotImplementedError` if the `psse_version` is not supported"
check_supported_version(exporter::PSSEExporter) =
    check_supported_version(exporter.psse_version)
check_supported_version(psse_version::Symbol) =
    (psse_version in PSSE_EXPORT_SUPPORTED_VERSIONS) ||
    throw(
        IS.NotImplementedError(
            "Only implemented for psse_version $(PSSE_EXPORT_SUPPORTED_VERSIONS), got $psse_version",
        ),
    )

"Validate that the Sienna area/zone names parse as PSS/E-compatible area/zone numbers, output a mapping"
function _map_psse_container_names(container_names::Vector{String})
    (length(container_names) <= 9999) || throw(ArgumentError("Too many container_names"))
    mapping = OrderedDict{String, Int}()
    used = Set{Int}()
    for name in container_names
        try
            # Ideally it's a number and we just parse it
            parsed = _permissive_parse_int(name)
            if !isnothing(parsed) && (parsed in 1:9999) && !(parsed in used)
                mapping[name] = parsed
                push!(used, parsed)
                continue
            end
        catch e
            (e isa Union{InexactError, ArgumentError}) || rethrow(e)
        end

        # If parsing fails or the number doesn't work, assign it the lowest unused number
        i = 1
        while i in used  # PERF inefficient but unlikely to matter
            i += 1
        end
        @assert i <= 9999
        mapping[name] = i
        push!(used, i)
    end
    return mapping
end

"""
A rating as written to PSS/E, in MVA. PSS/E reads 0 as "no rating": the parser maps a zero
RATE1 to the unbounded placeholder (`INFINITE_BOUND` per unit, i.e. `INFINITE_BOUND` times
the system base in MVA) and a zero RATE2/RATE3 to `nothing`. Both an unset rating and any
rating of at least `INFINITE_BOUND` MVA are therefore written as 0.
"""
_psse_rating(::Nothing) = 0.0
_psse_rating(rate::Number) = rate >= INFINITE_BOUND ? 0.0 : rate

"""
RATE1/RATE2/RATE3 (v33 branch records: RATEA/RATEB/RATEC) of a branch or transformer
circuit, in MVA, from `rating`, `rating_b` and `rating_c`.
"""
_psse_ratings(device::Union{PSY.ACBranch, PSY.TransformerCircuit}) = (
    _psse_rating(PSY.get_rating(device, u"NU")),
    _psse_rating(PSY.get_rating_b(device, u"NU")),
    _psse_rating(PSY.get_rating_c(device, u"NU")),
)

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Case Identification Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Case Identification Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Case Identification Data")
    now = Dates.now()

    # Update version-specific values
    version_number = exporter.psse_version == :v33 ? 33 : 35
    version_string = exporter.psse_version == :v33 ? "33.3" : "35"

    md_string = "PSS/E $version_string RAW via PowerFlows.jl, $now"

    # Record 1
    IC = 0
    SBASE = PSY.get_base_power(exporter.system, u"NU")
    REV = version_number
    XFRRAT = 0
    NXFRAT = 1
    BASFRQ = PSY.get_frequency(exporter.system)
    exporter.write_comments && (BASFRQ = "$BASFRQ    / $md_string")

    @fastprintdelim_unroll(io, true, IC, SBASE, REV, XFRRAT, NXFRAT, BASFRQ)

    # Record 2
    case_name = md["case_name"]
    (length(case_name) <= 60) ||
        throw(ArgumentError("case_name may be up to 60 characters"))
    println(io, case_name)

    # Record 3 (v33 only; v35 has no third Case Identification record)
    if exporter.psse_version == :v33
        line3 = md_string
        @assert length(line3) <= 60
        println(io, line3)
    end

    # v35 requires a System-Wide Data block between Case Identification Data and Bus Data.
    # With no solve attached, it's written at the format defaults via `update_exporter!`.
    if exporter.psse_version == :v35
        println(io)  # blank line
        write_solution_records(
            io,
            exporter.source_model,
            exporter.source_parameters,
            Float64(SBASE),
        )
        println(io, "0 / END OF SYSTEM-WIDE DATA, BEGIN BUS DATA")
    end

    exporter.md_valid || (md["record_groups"]["Case Identification Data"] = true)
end

# WRITTEN TO SPEC: PSS/E 33.3 POM 5.2.1 Bus Data
"""
Given a vector of Sienna bus numbers, create a dictionary from Sienna bus number to
PSS/E-compatible bus number. Assumes that the Sienna bus numbers are positive and unique.
Guarantees determinism: if the input contains the same bus numbers in the same order, the
output will. Guarantees minimal changes: that if an existing bus number is compliant, it
will not be changed.
"""
function _psse_bus_numbers(buses::Vector{Int64})
    used_numbers = Set{Int64}()
    sizehint!(used_numbers, length(buses))
    mapping = OrderedDict{Int64, Int64}()
    sizehint!(mapping, length(buses))

    for original_number in buses
        if original_number in 1:999_997
            mapping[original_number] = original_number
            push!(used_numbers, original_number)
        end
    end
    for original_number in buses
        haskey(mapping, original_number) && continue
        new_number = original_number
        new_number %= 1_000_000
        (new_number in 999_997:1_000_000) && (new_number -= 100_000)
        while new_number in used_numbers
            new_number += 1
        end
        mapping[original_number] = new_number
        push!(used_numbers, new_number)
    end
    return mapping
end

function _is_valid_psse_name(name::String)
    (length(name) <= 12) || (return false)
    (length(name) >= 1) && (first(name) == '-') && (return false)
    return true  # Does the allowance for special characters cover *any* special characters?
end

# WRITTEN TO SPEC: PSS/E 33.3 POM 5.2.1 Bus Data
"""
Given a vector of Sienna bus names, create a dictionary from Sienna bus name to
PSS/E-compatible bus name. Guarantees determinism and minimal changes.
"""
function _psse_bus_names(
    buses::Vector{String},
    bus_numbers::Vector{Int64},
    bus_number_mapping::AbstractDict{Int64, Int64},
)
    used_names = Set{String}()
    sizehint!(used_names, length(buses))
    mapping = OrderedDict{String, String}()
    sizehint!(mapping, length(buses))

    for original_name in buses
        if _is_valid_psse_name(original_name)
            mapping[original_name] = original_name
            push!(used_names, original_name)
        end
    end
    for (original_name, original_number) in zip(buses, bus_numbers)
        haskey(mapping, original_name) && continue
        new_name = first(original_name, 12)
        if !_is_valid_psse_name(new_name) || new_name in used_names
            new_name = "BUS_$(bus_number_mapping[original_number])"
            while new_name in used_names
                new_name *= "-"
            end
        end
        @assert _is_valid_psse_name(new_name) new_name
        mapping[original_name] = new_name
        push!(used_names, new_name)
    end
    return mapping
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Bus Data. Sienna voltage limits treated as PSS/E
# normal voltage limits; PSSE emergency voltage limits left as default.
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Bus Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Bus Data")

    tr3w_starbuses =
        PSY.get_name.(
            PSY.get_star_bus.(
                PSY.get_components(PSY.ThreeWindingTransformer, exporter.system)
            )
        )
    buses = get!(exporter.components_cache, "buses") do
        sort!(
            [
                bus for bus in collect(PSY.get_components(PSY.ACBus, exporter.system))
                if !(PSY.get_name(bus) in tr3w_starbuses)
            ];
            by = PSY.get_number,
        )
    end

    old_bus_numbers = PSY.get_number.(buses)

    if !exporter.md_valid
        md["bus_number_mapping"] = _psse_bus_numbers(old_bus_numbers)
        md["bus_name_mapping"] =
            _psse_bus_names(
                convert_empty_stringvec(PSY.get_name.(buses)),
                old_bus_numbers,
                md["bus_number_mapping"],
            )
    end
    bus_number_mapping = md["bus_number_mapping"]
    bus_name_mapping = md["bus_name_mapping"]

    for bus in buses
        bus_name = PSY.get_name(bus)
        I = bus_number_mapping[PSY.get_number(bus)]
        NAME = _psse_quote_string(bus_name_mapping[bus_name])
        BASKV = PSY.get_base_voltage(bus)
        IDE = PSSE_BUS_TYPE_MAP[PSY.get_bustype(bus)]
        AREA = if isnothing(PSY.get_area(bus))
            PSSE_DEFAULT
        else
            md["area_mapping"][PSY.get_name(PSY.get_area(bus))]
        end
        ZONE = if isnothing(PSY.get_load_zone(bus))
            PSSE_DEFAULT
        else
            md["zone_mapping"][PSY.get_name(PSY.get_load_zone(bus))]
        end
        OWNER = PSSE_DEFAULT
        (VM, VA) = _bus_record_voltage(exporter, bus)
        NVHI = PSY.get_voltage_limits(bus, u"CU").max
        NVLO = PSY.get_voltage_limits(bus, u"CU").min
        EVHI = PSSE_DEFAULT
        EVLO = PSSE_DEFAULT

        @fastprintdelim_unroll(io, true, I, NAME, BASKV, IDE, AREA,
            ZONE, OWNER, VM, VA,
            NVHI, NVLO, EVHI, EVLO)
    end
    end_group(io, md, exporter, "Bus Data", true)
end

function _increment_component_char(component_char::Char)
    (component_char == '9') && return 'A'
    (component_char == 'Z') && return '0'
    return component_char + 1
end

function _increment_component_id(component_id::String)
    carry = (last(component_id) == 'Z')
    if length(component_id) == 1
        carry && return '0' * _increment_component_char(first(component_id))
        return string(_increment_component_char(first(component_id)))
    end
    return (carry ? _increment_component_char(first(component_id)) : first(component_id)) *
           _increment_component_char(last(component_id))
end

"""
Try to make an informative one or two character name for the load/generator/etc.

  - generator-1234-AB -> AB
  - 123\\_CT\\_7 -> 7
  - load1234 -> 34
"""
function _first_choice_gen_id(name::String)
    my_split = argmax(length, [split(name, "-"), split(name, "_")])
    return uppercase(last(last(my_split), 2))
end

"""
Given a vector of component names and a corresponding vector of container IDs (e.g., bus
numbers), create unique-per-container PSS/E-compatible IDs, output a dictionary from
(container ID, component name) to PSS/E-compatible component ID. The "singles_to_1" flag
detects components that are the only one on their bus and gives them the name "1".
"""
function create_component_ids(
    component_names::Vector{<:String},
    container_ids::Vector{T};
    singles_to_1 = false,
) where {T}
    id_mapping = Dict{Tuple{T, String}, String}()
    sizehint!(id_mapping, length(component_names))
    ids_by_container = Dict{T, Vector{String}}()

    for (name, container_id) in zip(component_names, container_ids)
        haskey(ids_by_container, container_id) ||
            (ids_by_container[container_id] = Vector{String}())
        my_blocked = ids_by_container[container_id]
        id = _first_choice_gen_id(name)
        while id in my_blocked
            id = _increment_component_id(id)
        end
        id_mapping[(container_id, name)] = id
        push!(my_blocked, id)
    end
    if singles_to_1
        for (name, container_id) in zip(component_names, container_ids)
            (length(ids_by_container[container_id]) == 1) &&
                (id_mapping[(container_id, name)] = "1")
        end
    end
    return id_mapping
end

"Take the output of `create_component_ids` and make it more suitable for JSON serialization"
serialize_component_ids(id_mapping::Dict{Tuple{Int64, String}, String}) =
    Dict("$(s_bus_n)_$(s_name)" => p_name for ((s_bus_n, s_name), p_name) in id_mapping)
serialize_component_ids(
    id_mapping::Dict{Tuple{Tuple{Int64, Int64, Int64}, String}, String},
) =
    Dict(
        "$(s_bus_1)-$(s_bus_2)-$(s_bus_3)_$(s_name)" => p_name
        for (((s_bus_1, s_bus_2, s_bus_3), s_name), p_name) in id_mapping
    )
serialize_component_ids(id_mapping::Dict{Tuple{Tuple{Int64, Int64}, String}, String}) =
    Dict(
        "$(s_bus_1)-$(s_bus_2)_$(s_name)" => p_name for
        (((s_bus_1, s_bus_2), s_name), p_name) in id_mapping
    )

# ============================================================================
# Helper functions for Transformer Data export
# ============================================================================

"""Write the first record line for a 2-winding transformer."""
function _write_2w_transformer_record1!(
    io::IO,
    exporter::PSSEExporter,
    I::Int,
    J::Int,
    K::Int,
    CKT::String,
    transformer::Union{PSY.TwoWindingTransformer, PSY.ThreeWindingTransformer},
    NAME::String,
    STAT::Int,
)
    # WINDV* is the circuit's pu turns ratio, so CW = 1; R/X and the magnetizing shunt are
    # written in system base, which is what CZ/CM default to when left blank.
    CW = 1
    CZ = PSSE_DEFAULT
    CM = PSSE_DEFAULT
    MAG1, MAG2 = reim(PSY.get_magnetizing_shunt(transformer, u"SU"))
    # PSS/E bookkeeping that no Sienna model reads; the parser keeps it in `ext` so it
    # survives a round trip.
    ext = PSY.get_ext(transformer)
    NMETR = get(ext, "NMETR", PSSE_DEFAULT)
    VECGRP = _psse_quote_string(get(ext, "VECGRP", PSSE_DEFAULT))
    ZCOD = get(ext, "ZCOD", PSSE_DEFAULT)

    if exporter.psse_version == :v35
        @fastprintdelim_unroll(io, false, I, J, K, CKT, CW, CZ, CM,
            MAG1, MAG2, NMETR, NAME, STAT)
        fastprintdelim_psse_default_ownership(io)
        @fastprintdelim_unroll(io, true, VECGRP, ZCOD)
    else
        @fastprintdelim_unroll(io, false, I, J, K, CKT, CW, CZ, CM,
            MAG1, MAG2, NMETR, NAME, STAT)
        fastprintdelim_psse_default_ownership(io)
        fastprintln(io, VECGRP)
    end
end

"""Write the second record line (impedance data) for a 2-winding transformer."""
function _write_2w_transformer_record2!(
    io::IO,
    transformer::PSY.TwoWindingTransformer,
)
    SBASE1_2 = PSY.get_base_power(transformer, u"NU")
    R1_2 = PSY.get_r(transformer, u"SU")
    X1_2 = PSY.get_x(transformer, u"SU")
    @fastprintdelim_unroll(io, true, R1_2, X1_2, SBASE1_2)
end

# ANG1 for one circuit: α is the sole source of phase shift for the solve, so it is the sole
# source for export too. Shared by the two- and three-winding paths, which differ only in
# which circuit they read.
function _circuit_ang(circuit::PSY.TransformerCircuit)
    return rad2deg(PSY.get_alpha(circuit))
end

# COD/MODSW are PSS/E control codes and the control enums' values are exactly those codes.
# UNDEFINED is not a code PSS/E accepts, so an uncontrolled device writes a blank field.
function _psse_enum_code(value, undefined)
    if value == undefined
        return PSSE_DEFAULT
    end
    return Integer(value)
end

const _PSSE_PHASE_SHIFT_OBJECTIVES = (
    PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
    PSY.TransformerControlObjective.ACTIVE_POWER_FLOW_DISABLED,
    PSY.TransformerControlObjective.ASYMMETRIC_ACTIVE_POWER_FLOW,
    PSY.TransformerControlObjective.ASYMMETRIC_ACTIVE_POWER_FLOW_DISABLED,
)

# Objectives whose VMA/VMI band is a reactive or an active power flow; every other objective
# regulates a voltage. Mirrors the PowerFlowFileParser band pairing.
const _PSSE_REACTIVE_FLOW_OBJECTIVES = (
    PSY.TransformerControlObjective.REACTIVE_POWER_FLOW,
    PSY.TransformerControlObjective.REACTIVE_POWER_FLOW_DISABLED,
)
const _PSSE_ACTIVE_FLOW_OBJECTIVES = (
    _PSSE_PHASE_SHIFT_OBJECTIVES...,
    PSY.TransformerControlObjective.CONTROL_OF_DC_LINE,
    PSY.TransformerControlObjective.CONTROL_OF_DC_LINE_DISABLED,
)

# PSS/E's default for an absent RMA/RMI or VMA/VMI pair.
const _PSSE_DEFAULT_BAND = (min = 0.9, max = 1.1)
_band_or_default(::Nothing) = _PSSE_DEFAULT_BAND
_band_or_default(band) = band
_band_degrees(::Nothing) = _PSSE_DEFAULT_BAND
_band_degrees(band) = (min = rad2deg(band.min), max = rad2deg(band.max))

# RMA/RMI: the actuator band the objective selects, the phase-angle band in degrees for the four
# phase-shift objectives and the tap-ratio band otherwise. Not `PSY.is_phase_shifting` — that
# predicate is also true for α ≠ 0 with a voltage objective.
# PSS/E REMOT/FCREG/SWREM: 0 stands for the device's own bus.
_psse_remote_bus_number(::Nothing) = 0
_psse_remote_bus_number(bus::PSY.ACBus) = PSY.get_number(bus)

# CONT: the sign carries the regulation side, as PowerFlowFileParser reads it. PSY keeps the
# orientation only for a bus that is not an end of the arc.
function _psse_transformer_cont(circuit::PSY.TransformerCircuit)
    cont = _psse_remote_bus_number(PSY.get_regulated_bus(circuit))
    if PSY.get_regulated_bus_orientation(circuit) ==
       PSY.TransformerRegulationOrientation.FROM
        return -cont
    end
    return cont
end

_psse_voltage_setpoint(::Nothing, default) = default
_psse_voltage_setpoint(vset::Float64, ::Any) = vset

function _circuit_control_limits_degrees(circuit::PSY.TransformerCircuit)
    if PSY.get_control_objective(circuit) in _PSSE_PHASE_SHIFT_OBJECTIVES
        return _band_degrees(PSY.get_phase_angle_limits(circuit))
    end
    return _band_or_default(PSY.get_tap_ratio_limits(circuit))
end

# VMA/VMI: the target band the objective selects, in PSS/E units (pu, MVAr, or MW).
function _circuit_controlled_quantity_limits(circuit::PSY.TransformerCircuit)
    objective = PSY.get_control_objective(circuit)
    if objective in _PSSE_REACTIVE_FLOW_OBJECTIVES
        return _band_or_default(
            PSY.get_controlled_reactive_power_flow_limits(circuit, u"NU"),
        )
    elseif objective in _PSSE_ACTIVE_FLOW_OBJECTIVES
        return _band_or_default(PSY.get_controlled_active_power_flow_limits(circuit, u"NU"))
    end
    return _band_or_default(PSY.get_controlled_voltage_limits(circuit))
end
"""Write the third record line (winding 1 data) for a 2-winding transformer."""
function _write_2w_transformer_record3_winding1!(
    io::IO,
    exporter::PSSEExporter,
    transformer::PSY.TwoWindingTransformer,
)
    circuit = PSY.get_circuit(transformer)
    WINDV1 = PSY.get_tap(circuit)
    NOMV1 = _value_or_default(PSY.get_base_voltage_primary(circuit), PSSE_DEFAULT)

    ANG1 = _circuit_ang(circuit)
    COD1 = _psse_enum_code(
        PSY.get_control_objective(circuit),
        PSY.TransformerControlObjective.UNDEFINED,
    )

    control_limits = _circuit_control_limits_degrees(circuit)
    RMA1 = control_limits.max
    RMI1 = control_limits.min
    controlled_quantity_limits = _circuit_controlled_quantity_limits(circuit)
    VMA1 = controlled_quantity_limits.max
    VMI1 = controlled_quantity_limits.min
    NTP1 = PSY.get_number_of_tap_positions(circuit)
    NOD1 = PSSE_DEFAULT
    CONT1 = _psse_transformer_cont(circuit)

    supp_attr = PSY.get_supplemental_attributes(PSY.ImpedanceCorrectionData, transformer)
    TAB1 = !isempty(supp_attr) ? PSY.get_table_number(supp_attr[1]) : 0
    CR1 = PSSE_DEFAULT
    CX1 = PSSE_DEFAULT
    CNXA1 = PSSE_DEFAULT

    if exporter.psse_version == :v35
        # Using 0.0 as default for rating exporter, since PSSEv35 does not allow blank values
        rates_1 = collect(_psse_ratings(circuit))
        for _ in 4:12
            push!(rates_1, 0.0)
        end

        @fastprintdelim_unroll(io, false, WINDV1, NOMV1, ANG1)
        for rate in rates_1
            fastprintdelim(io, rate)
        end
        @fastprintdelim_unroll(
            io,
            true,
            COD1,
            CONT1,
            NOD1,
            RMA1,
            RMI1,
            VMA1,
            VMI1,
            NTP1,
            TAB1,
            CR1,
            CX1,
            CNXA1
        )
    else
        RATA1 = _value_or_default(PSY.get_rating(circuit, u"NU"), PSSE_DEFAULT)
        RATB1 = _value_or_default(PSY.get_rating_b(circuit, u"NU"), PSSE_DEFAULT)
        RATC1 = _value_or_default(PSY.get_rating_c(circuit, u"NU"), PSSE_DEFAULT)
        @fastprintdelim_unroll(io, true, WINDV1, NOMV1, ANG1, RATA1,
            RATB1, RATC1, COD1, CONT1, RMA1, RMI1,
            VMA1, VMI1, NTP1, TAB1, CR1, CX1, CNXA1)
    end
end

"""Write the fourth record line (winding 2 data) for a 2-winding transformer."""
function _write_2w_transformer_record4_winding2!(
    io::IO,
    transformer::PSY.TwoWindingTransformer,
)
    # The circuit's tap is the winding-1 ratio, so winding 2 is always at unity.
    WINDV2 = 1.0
    NOMV2 = _value_or_default(
        PSY.get_base_voltage_secondary(PSY.get_circuit(transformer)),
        PSSE_DEFAULT,
    )
    @fastprintdelim_unroll(io, true, WINDV2, NOMV2)
end

"""Write the second record line (impedance data) for a 3-winding transformer."""
function _write_3w_transformer_record2!(
    io::IO,
    exporter::PSSEExporter,
    transformer::PSY.ThreeWindingTransformer,
)
    # The pairwise fields are `nothing` for a transformer built from star-leg circuits; a
    # blank field lets PSS/E apply its own default instead of printing `nothing`.
    R1_2 = _value_or_default(PSY.get_r_12(transformer, u"SU"), PSSE_DEFAULT)
    X1_2 = _value_or_default(PSY.get_x_12(transformer, u"SU"), PSSE_DEFAULT)
    SBASE1_2 = _value_or_default(PSY.get_base_power_12(transformer), PSSE_DEFAULT)
    R2_3 = _value_or_default(PSY.get_r_23(transformer, u"SU"), PSSE_DEFAULT)
    X2_3 = _value_or_default(PSY.get_x_23(transformer, u"SU"), PSSE_DEFAULT)
    SBAS2_3 = _value_or_default(PSY.get_base_power_23(transformer), PSSE_DEFAULT)
    R3_1 = _value_or_default(PSY.get_r_31(transformer, u"SU"), PSSE_DEFAULT)
    X3_1 = _value_or_default(PSY.get_x_31(transformer, u"SU"), PSSE_DEFAULT)
    SBAS3_1 = _value_or_default(PSY.get_base_power_31(transformer), PSSE_DEFAULT)
    (VMSTAR, ANSTAR) = _bus_record_voltage(exporter, PSY.get_star_bus(transformer))

    @fastprintdelim_unroll(io, true, R1_2, X1_2, SBASE1_2, R2_3,
        X2_3, SBAS2_3, R3_1, X3_1, SBAS3_1, VMSTAR, ANSTAR
    )
end

"""Collect winding data for a 3-winding transformer."""
function _collect_3w_winding_data(
    exporter::PSSEExporter,
    transformer::PSY.ThreeWindingTransformer,
)
    winding_data = Tuple[]
    for category in WINDING_CATEGORIES
        circuit = WINDING_CIRCUITS[category](transformer)
        NOMV = _value_or_default(PSY.get_base_voltage_primary(circuit), PSSE_DEFAULT)
        WINDV = PSY.get_tap(circuit)
        ANG = _circuit_ang(circuit)

        if exporter.psse_version == :v35
            # Using 0.0 as default for rating exporter, since PSSEv35 does not allow blank values
            rates = collect(_psse_ratings(circuit))
            for _ in 4:12
                push!(rates, 0.0)
            end
            RATES = tuple(rates...)
        else
            RATA = _value_or_default(PSY.get_rating(circuit, u"NU"), PSSE_DEFAULT)
            RATB = _value_or_default(PSY.get_rating_b(circuit, u"NU"), PSSE_DEFAULT)
            RATC = _value_or_default(PSY.get_rating_c(circuit, u"NU"), PSSE_DEFAULT)
            RATES = (RATA, RATB, RATC)
        end

        COD = _psse_enum_code(
            PSY.get_control_objective(circuit),
            PSY.TransformerControlObjective.UNDEFINED,
        )
        CONT = _psse_transformer_cont(circuit)
        NOD = PSSE_DEFAULT
        control_limits = _circuit_control_limits_degrees(circuit)
        RMA = control_limits.max
        RMI = control_limits.min
        controlled_quantity_limits = _circuit_controlled_quantity_limits(circuit)
        VMA = controlled_quantity_limits.max
        VMI = controlled_quantity_limits.min
        NTP = PSY.get_number_of_tap_positions(circuit)
        TAB = 0
        supp_attr =
            PSY.get_supplemental_attributes(PSY.ImpedanceCorrectionData, transformer)
        for icd_tr in supp_attr
            if PSY.get_transformer_winding(icd_tr) == category
                TAB = PSY.get_table_number(icd_tr)
            end
        end
        CR = PSSE_DEFAULT
        CX = PSSE_DEFAULT
        CNXA = PSSE_DEFAULT

        if exporter.psse_version == :v35
            push!(
                winding_data,
                (
                    WINDV, NOMV, ANG, RATES..., COD, CONT, NOD,
                    RMA, RMI, VMA, VMI, NTP, TAB, CR, CX, CNXA,
                ),
            )
        else
            push!(
                winding_data,
                (
                    WINDV, NOMV, ANG, RATES..., COD, CONT,
                    RMA, RMI, VMA, VMI, NTP, TAB, CR, CX, CNXA,
                ),
            )
        end
    end
    return winding_data
end

"""Write winding records for a 3-winding transformer."""
function _write_3w_winding_records!(
    io::IO,
    exporter::PSSEExporter,
    winding_data::Vector{<:Tuple},
)
    for wd in winding_data
        if exporter.psse_version == :v35
            @fastprintdelim_unroll(io, true,
                wd[1], wd[2], wd[3], wd[4], wd[5], wd[6], wd[7], wd[8], wd[9],
                wd[10], wd[11], wd[12], wd[13], wd[14], wd[15], wd[16], wd[17],
                wd[18],
                wd[19], wd[20], wd[21], wd[22], wd[23], wd[24], wd[25], wd[26],
                wd[27]
            )
        else
            @fastprintdelim_unroll(io, true,
                wd[1], wd[2], wd[3], wd[4], wd[5], wd[6], wd[7], wd[8], wd[9],
                wd[10], wd[11], wd[12], wd[13], wd[14], wd[15], wd[16], wd[17]
            )
        end
    end
end

# Fetch PL, QL, IP, IQ, YP, YQ
_psse_get_load_data(
    exporter::PSSEExporter,
    load::Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad},
) = (
    PSY.get_constant_active_power(load, u"NU"),
    PSY.get_constant_reactive_power(load, u"NU"),
    PSY.get_current_active_power(load, u"NU"),
    PSY.get_current_reactive_power(load, u"NU"),
    PSY.get_impedance_active_power(load, u"NU"),
    PSY.get_impedance_reactive_power(load, u"NU"),
)

# Fallback if not all the data is available
# This mapping corresponds to `function make_power_load` in the parser
_psse_get_load_data(exporter::PSSEExporter, load::PSY.StaticLoad) = (
    PSY.get_active_power(load, u"NU"),
    PSY.get_reactive_power(load, u"NU"),
    PSSE_DEFAULT,
    PSSE_DEFAULT,
    PSSE_DEFAULT,
    PSSE_DEFAULT,
)

# P0 * V^e is the constant power (PL, QL), current (IP, IQ) or impedance (YP, YQ) term for
# e = 0, 1, 2. The slot comes from the same mapping the AC solver uses.
function _psse_zip_field(slot::Int, field_slot::Int, value::Float64)
    if slot == field_slot
        return value
    end
    return PSSE_DEFAULT
end

function _psse_get_load_data(exporter::PSSEExporter, load::PSY.ExponentialLoad)
    p = PSY.get_active_power(load, u"NU")
    q = PSY.get_reactive_power(load, u"NU")
    p_slot = _exponential_zip_slot(load, PSY.get_alpha(load))
    q_slot = _exponential_zip_slot(load, PSY.get_beta(load))
    return (
        _psse_zip_field(p_slot, 1, p),
        _psse_zip_field(q_slot, 1, q),
        _psse_zip_field(p_slot, 2, p),
        _psse_zip_field(q_slot, 2, q),
        _psse_zip_field(p_slot, 3, p),
        _psse_zip_field(q_slot, 3, q),
    )
end

_psse_interruptible(::PSY.ControllableLoad) = 1
_psse_interruptible(::PSY.StaticLoad) = 0
_psse_interruptible(::PSY.HydroPumpTurbine) = 0

function _psse_load_scale(load::PSY.StaticLoad)
    if PSY.get_conformity(load) == PSY.LoadConformity.CONFORMING
        return 1
    end
    return 0
end
_psse_load_scale(::PSY.HydroPumpTurbine) = 0

# The pump of a pump turbine is a constant power load. The turbine side is a generator record.
_psse_get_load_data(exporter::PSSEExporter, pt::PSY.HydroPumpTurbine) = (
    PSY.get_active_power_pump_setpoint(pt, u"NU"),
    0.0,
    PSSE_DEFAULT,
    PSSE_DEFAULT,
    PSSE_DEFAULT,
    PSSE_DEFAULT,
)

function _psse_load_area(md, load_owner, component)
    key = (PSY.get_number(PSY.get_bus(component)), PSY.get_name(component))
    if haskey(load_owner, key)
        return md["area_mapping"][load_owner[key]]
    elseif !isnothing(PSY.get_area(PSY.get_bus(component)))
        return md["area_mapping"][PSY.get_name(PSY.get_area(PSY.get_bus(component)))]
    end
    return PSSE_DEFAULT
end

function _psse_load_zone(component)
    zone = PSY.get_load_zone(PSY.get_bus(component))
    if isnothing(zone)
        return PSSE_DEFAULT
    end
    return _permissive_parse_int(PSY.get_name(zone))
end

function _write_load_record!(
    exporter::PSSEExporter,
    load_owner::Dict{Tuple{Int, String}, String},
    component::PSY.StaticInjection,
    ID::String,
)
    io = exporter.raw_buffer
    md = exporter.md_dict
    sienna_bus_number = PSY.get_number(PSY.get_bus(component))
    I = md["bus_number_mapping"][sienna_bus_number]
    STATUS = Int(PSY.get_available(component))
    AREA = _psse_load_area(md, load_owner, component)
    ZONE = _psse_load_zone(component)
    PL, QL, IP, IQ, YP, YQ = _psse_get_load_data(exporter, component)
    OWNER = PSSE_DEFAULT  # defaults to bus's owner
    SCALE = _psse_load_scale(component)
    INTRPT = _psse_interruptible(component)

    if exporter.psse_version == :v35
        DGENP = PSSE_DEFAULT
        DGENQ = PSSE_DEFAULT
        DGENF = PSSE_DEFAULT
        LOAD_TYPE = PSSE_DEFAULT

        @fastprintdelim_unroll(io, true, I, ID, STATUS, AREA, ZONE,
            PL, QL, IP, IQ, YP, YQ, OWNER,
            SCALE, INTRPT, DGENP, DGENQ, DGENF, LOAD_TYPE)
    else
        @fastprintdelim_unroll(io, true, I, ID, STATUS, AREA, ZONE,
            PL, QL, IP, IQ, YP, YQ, OWNER,
            SCALE, INTRPT)
    end
    return
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Load Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Load Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)

    write_v35_header(io, exporter, "Load Data")

    loads = get!(exporter.components_cache, "loads") do
        sort!(collect(PSY.get_components(PSY.StaticLoad, exporter.system)); by = PSY.get_name)
    end
    pumps = get!(exporter.components_cache, "pump_loads") do
        sort!(
            collect(PSY.get_components(PSY.HydroPumpTurbine, exporter.system));
            by = PSY.get_name,
        )
    end
    # Loads come first in the ID assignment, then pumps, so the IDs do not depend on the pumps
    # unless a bus holds both.
    pump_key_names = ["pump_" * PSY.get_name(pt) for pt in pumps]
    load_name_mapping = get!(exporter.components_cache, "load_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(vcat(PSY.get_name.(loads), pump_key_names)),
            vcat(
                PSY.get_number.(PSY.get_bus.(loads)),
                PSY.get_number.(PSY.get_bus.(pumps)),
            );
            singles_to_1 = true,
        )
    end
    load_owner = Dict{Tuple{Int, String}, String}()
    for area in PSY.get_components(PSY.Area, exporter.system)
        for load in PSY.get_out_of_area_loads(area)
            load_owner[(PSY.get_number(PSY.get_bus(load)), PSY.get_name(load))] =
                PSY.get_name(area)
        end
    end
    for load in loads
        ID = _psse_quote_string(
            load_name_mapping[(PSY.get_number(PSY.get_bus(load)), PSY.get_name(load))],
        )
        _write_load_record!(exporter, load_owner, load, ID)
    end
    for (pt, key_name) in zip(pumps, pump_key_names)
        ID = _psse_quote_string(
            load_name_mapping[(PSY.get_number(PSY.get_bus(pt)), key_name)],
        )
        _write_load_record!(exporter, load_owner, pt, ID)
    end
    end_group(io, md, exporter, "Load Data", true)
    exporter.md_valid ||
        (md["load_name_mapping"] = serialize_component_ids(load_name_mapping))
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Fixed Bus Shunt Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Fixed Shunt Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Fixed Shunt Data")

    shunts = get!(exporter.components_cache, "shunts") do
        sort!(
            collect(PSY.get_components(PSY.FixedAdmittance, exporter.system));
            by = PSY.get_name,
        )
    end
    shunt_name_mapping = get!(exporter.components_cache, "shunt_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(shunts)),
            PSY.get_number.(PSY.get_bus.(shunts));
            singles_to_1 = true,
        )
    end
    for shunt in shunts
        sienna_bus_number = PSY.get_number(PSY.get_bus(shunt))
        I = md["bus_number_mapping"][sienna_bus_number]
        ID =
            _psse_quote_string(shunt_name_mapping[(sienna_bus_number, PSY.get_name(shunt))])
        STATUS = PSY.get_available(shunt) ? 1 : 0
        GL = real(PSY.get_Y(shunt)) * PSY.get_base_power(exporter.system, u"NU")
        BL = imag(PSY.get_Y(shunt)) * PSY.get_base_power(exporter.system, u"NU")

        @fastprintdelim_unroll(io, true, I, ID, STATUS, GL, BL)
    end
    end_group(io, md, exporter, "Fixed Shunt Data", true)
    exporter.md_valid ||
        (md["shunt_name_mapping"] = serialize_component_ids(shunt_name_mapping))
end

# ============================================================================
# Helper functions for Generator Data export
# ============================================================================

"""Compute generator active and reactive power considering HVDC scaling."""
function _compute_generator_powers(
    exporter::PSSEExporter,
    generator::PSY.StaticInjection,
    hvdc_end::Union{String, Nothing},
    base_power::Float64,
)
    pg, qg = get_active_and_reactive_power_from_generator(generator, u"NU")
    # PF's own HVDC injection convention is negative at the FROM end (it withdraws from
    # the AC network) and positive at TO; the synthetic generator's stored power is the
    # same raw flow at both ends, so only FROM needs the flip.
    if hvdc_end == "FR"
        pg = -pg
    end
    return pg, qg
end

"""Compute reactive power limits considering HVDC scaling."""
function _compute_reactive_power_limits(
    exporter::PSSEExporter,
    generator::PSY.StaticInjection,
    hvdc_end::Union{String, Nothing},
    base_power::Float64,
)
    return get_reactive_power_limits_for_power_flow(generator, u"NU")
end

"""Compute active power limits considering HVDC scaling."""
function _compute_active_power_limits(
    exporter::PSSEExporter,
    generator::PSY.StaticInjection,
    hvdc_end::Union{String, Nothing},
    base_power::Float64,
)
    limits = get_active_power_limits_for_power_flow(generator, u"NU")
    # Mirrors the FROM-end sign flip in `_compute_generator_powers`.
    if hvdc_end == "FR"
        return (min = -limits.max, max = -limits.min)
    end
    return limits
end

"""Write generator record for PSS/E v35 format."""
function _write_generator_v35_record!(
    io::IO,
    I::Int,
    ID::String,
    PG::Float64,
    QG::Float64,
    QT,
    QB,
    VS::Float64,
    IREG,
    NREG,
    MBASE::Float64,
    ZR,
    ZX,
    RT,
    XT,
    GTAP,
    STAT::Int,
    RMPCT,
    PT,
    PB,
    BASLOD,
    WMOD,
    WPF,
)
    @fastprintdelim_unroll(io, false, I, ID, PG, QG, QT, QB,
        VS, IREG, NREG, MBASE, ZR, ZX,
        RT, XT, GTAP, STAT, RMPCT,
        PT, PB, BASLOD)
    fastprintdelim_psse_default_ownership(io)
    @fastprintdelim_unroll(io, true, WMOD, WPF)
end

"""Write generator record for PSS/E v33 format."""
function _write_generator_v33_record!(
    io::IO,
    I::Int,
    ID::String,
    PG::Float64,
    QG::Float64,
    QT,
    QB,
    VS::Float64,
    IREG,
    MBASE::Float64,
    ZR,
    ZX,
    RT,
    XT,
    GTAP,
    STAT::Int,
    RMPCT,
    PT,
    PB,
    WMOD,
    WPF,
)
    @fastprintdelim_unroll(io, false, I, ID, PG, QG, QT, QB,
        VS, IREG, MBASE, ZR, ZX,
        RT, XT, GTAP, STAT, RMPCT,
        PT, PB)
    fastprintdelim_psse_default_ownership(io)
    @fastprintdelim_unroll(io, true, WMOD, WPF)
end

function _warn_finite_default(val::Number; field_name::String, component_name::String)
    isfinite(val) && return val
    if val == Inf
        newval = PSSE_INFINITY
    elseif val == -Inf
        newval = -PSSE_INFINITY
    elseif isnan(val)
        newval = PSSE_DEFAULT
    else
        error("Should be unreachable")
    end
    @warn "Detected non-finite value $field_name = $val for $component_name, using '$newval'"
    return newval
end

"""
Create a synthetic generator (`PSY.ThermalStandard`) representing one end of a TwoTerminalGenericHVDCLine
for export purposes. The generator is initialized with parameters reflecting the HVDC line's state.
# Notes
    - The generator's name is constructed as "<hvdc_line_name>_<suffix>".
    - Which end ("FR"/"TO") a synthetic generator represents is recorded in the exporter's
      `"hvdc_generator_ends"` cache, keyed by generator name.
"""
function _make_gens_from_hvdc(
    hvdc_line::PSY.TwoTerminalGenericHVDCLine,
    suffix::String,
    bus::PSY.ACBus,
    active_power::Float64,
    rating::Float64,
    active_power_limits::NamedTuple{(:min, :max), Tuple{Float64, Float64}},
    reactive_power_limits::NamedTuple{(:min, :max), Tuple{Float64, Float64}},
    exporter::PSSEExporter,
)
    return PSY.ThermalStandard(;
        name = "$(PSY.get_name(hvdc_line))_$suffix",
        available = PSY.get_available(hvdc_line) ? 1 : 0,
        status = PSY.OperationalStates.ONLINE,
        bus = bus,
        active_power_setpoint = active_power,
        reactive_power_setpoint = 0.0,
        rating = rating,
        active_power_limits = active_power_limits,
        reactive_power_limits = reactive_power_limits,
        ramp_limits = (up = 0.0, down = 0.0),
        operation_cost = PSY.ThermalGenerationCost(
            PSY.CostCurve(PSY.LinearCurve(0.0)),
            0.0, 0.0, 0.0,
        ),
        base_power = PSY.get_base_power(exporter.system, u"NU"),
        input_basis = u"CU",
    )
end

# One end of a `TwoTerminalGenericHVDCLine` exported as a generator: the line rating and that
# end's converter rating both bound it.
function _hvdc_end_rating(hvdc_line::PSY.TwoTerminalGenericHVDCLine, suffix::String)
    converter_rating = if suffix == "FR"
        PSY.get_rating_from(hvdc_line, u"SU")
    else
        PSY.get_rating_to(hvdc_line, u"SU")
    end
    return min(PSY.get_rating(hvdc_line, u"SU"), converter_rating)
end

# The end's band on the line flow (positive from → to), capped by the end rating;
# `_compute_active_power_limits` flips it at the FROM end.
function _hvdc_end_limits(hvdc_line::PSY.TwoTerminalGenericHVDCLine, suffix::String)
    band = _operational_flow_band(
        PSY.get_operational_flow_limit(hvdc_line, u"SU"),
        hvdc_line,
    )
    return _cap_flow_band(band, _hvdc_end_rating(hvdc_line, suffix), hvdc_line, suffix)
end

"""
Update the parameters of synthetic generators created from HVDC lines,
so they reflect the current setpoints and limits of the HVDC devices in the system.
"""
function _update_gens_from_hvdc!(
    synthetic_gens::Vector{PSY.ThermalStandard},
    gen_to_hvdc_map::Dict{
        PSY.ThermalStandard,
        Tuple{PSY.TwoTerminalGenericHVDCLine, String},
    },
    exporter,
)
    for gen in synthetic_gens
        hvdc_line, suffix = gen_to_hvdc_map[gen]
        bus = if suffix == "FR"
            PSY.get_from(PSY.get_arc(hvdc_line))
        else
            PSY.get_to(PSY.get_arc(hvdc_line))
        end
        gen.available = PSY.get_available(hvdc_line) ? 1 : 0
        if gen.available == 1
            PSY.set_status!(gen, PSY.OperationalStates.ONLINE)
        else
            PSY.set_status!(gen, PSY.OperationalStates.OFFLINE)
        end
        gen.bus = bus
        gen.active_power_setpoint = PSY.get_active_power_setpoint(hvdc_line, u"SU")
        gen.rating = _hvdc_end_rating(hvdc_line, suffix)
        gen.active_power_limits = _hvdc_end_limits(hvdc_line, suffix)
        gen.reactive_power_limits = if suffix == "FR"
            PSY.get_reactive_power_limits_from(hvdc_line, u"SU")
        else
            PSY.get_reactive_power_limits_to(hvdc_line, u"SU")
        end
        gen.base_power = PSY.get_base_power(exporter.system, u"NU")
    end
end

"""Build the full generator list including optional sources, storages, condensers, and HVDC synthetics."""
function _build_generator_list(exporter::PSSEExporter, md::OrderedDict{String, Any})
    temp_gens::Vector{PSY.StaticInjection} = sort!(
        collect(PSY.get_components(PSY.Generator, exporter.system));
        by = PSY.get_name,
    )
    get(md["export_settings"], "sources_as_generators", false) && append!(
        temp_gens,
        sort!(
            collect(PSY.get_components(PSY.Source, exporter.system));
            by = PSY.get_name,
        ),
    )
    get(md["export_settings"], "storages_as_generators", false) && append!(
        temp_gens,
        sort!(
            collect(PSY.get_components(PSY.Storage, exporter.system));
            by = PSY.get_name,
        ),
    )
    append!(
        temp_gens,
        sort!(
            collect(PSY.get_components(PSY.SynchronousCondenser, exporter.system));
            by = PSY.get_name,
        ),
    )

    hvdc_lines =
        collect(PSY.get_components(PSY.TwoTerminalGenericHVDCLine, exporter.system))
    synthetic_gens = Vector{PSY.ThermalStandard}()
    gen_to_hvdc_map =
        Dict{PSY.ThermalStandard, Tuple{PSY.TwoTerminalGenericHVDCLine, String}}()

    if !isempty(hvdc_lines)
        @warn "Found $(length(hvdc_lines)) TwoTerminalGenericHVDCLine components. These will be exported as generators at each end of the DC line."
        for hvdc_line in hvdc_lines
            from_bus = PSY.get_from(PSY.get_arc(hvdc_line))
            to_bus = PSY.get_to(PSY.get_arc(hvdc_line))

            gen_fr = _make_gens_from_hvdc(
                hvdc_line, "FR", from_bus,
                PSY.get_active_power_setpoint(hvdc_line, u"SU"),
                _hvdc_end_rating(hvdc_line, "FR"),
                _hvdc_end_limits(hvdc_line, "FR"),
                PSY.get_reactive_power_limits_from(hvdc_line, u"SU"),
                exporter,
            )
            gen_to = _make_gens_from_hvdc(
                hvdc_line, "TO", to_bus,
                PSY.get_active_power_setpoint(hvdc_line, u"SU"),
                _hvdc_end_rating(hvdc_line, "TO"),
                _hvdc_end_limits(hvdc_line, "TO"),
                PSY.get_reactive_power_limits_to(hvdc_line, u"SU"),
                exporter,
            )
            push!(synthetic_gens, gen_fr)
            push!(synthetic_gens, gen_to)
            gen_to_hvdc_map[gen_fr] = (hvdc_line, "FR")
            gen_to_hvdc_map[gen_to] = (hvdc_line, "TO")
        end
    end

    _update_gens_from_hvdc!(synthetic_gens, gen_to_hvdc_map, exporter)
    # Cached alongside "generators" (both are written by this one call) so the writer can tell
    # which end of its DC line a synthetic generator stands for.
    exporter.components_cache["hvdc_generator_ends"] = Dict(
        PSY.get_name(gen) => suffix for (gen, (_, suffix)) in gen_to_hvdc_map
    )
    append!(temp_gens, synthetic_gens)
    return temp_gens
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Generator Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Generator Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Generator Data")

    generators = get!(exporter.components_cache, "generators") do
        _build_generator_list(exporter, md)
    end

    generator_name_mapping = get!(exporter.components_cache, "generator_name_mapping") do
        generators_by_bus = Dict{Int, Vector{Tuple{String, Int}}}()
        for (i, generator) in enumerate(generators)
            bus_num = PSY.get_number(PSY.get_bus(generator))
            if !haskey(generators_by_bus, bus_num)
                generators_by_bus[bus_num] = []
            end
            push!(generators_by_bus[bus_num], (PSY.get_name(generator), i))
        end

        # Create mapping with sequential numbering per bus
        mapping = Dict{Tuple{Int, String}, String}()
        for (bus_num, gens_on_bus) in generators_by_bus
            if length(gens_on_bus) == 1
                # Single generator on bus gets ID "1".
                gen_name = gens_on_bus[1][1]
                mapping[(bus_num, gen_name)] = "1"
            else
                # The mapping ensures that each generator (with synthetic ones) on a bus gets a unique sequential ID
                for (idx, (gen_name, _)) in enumerate(gens_on_bus)
                    mapping[(bus_num, gen_name)] = string(idx)
                end
            end
        end
        mapping
    end

    # Sorting of generators after including synthetic gens from the generic HVDC.
    sort!(
        generators;
        by = x -> (
            PSY.get_number(PSY.get_bus(x)),
            generator_name_mapping[(PSY.get_number(PSY.get_bus(x)), PSY.get_name(x))],
        ),
    )

    hvdc_generator_ends = exporter.components_cache["hvdc_generator_ends"]

    base_power = PSY.get_base_power(exporter.system, u"NU")
    for generator in generators
        sienna_bus_number = PSY.get_number(PSY.get_bus(generator))
        hvdc_end = get(hvdc_generator_ends, PSY.get_name(generator), nothing)
        I = md["bus_number_mapping"][sienna_bus_number]
        ID =
            _psse_quote_string(
                generator_name_mapping[(sienna_bus_number, PSY.get_name(generator))],
            )

        # Compute powers and limits
        PG, QG = _compute_generator_powers(exporter, generator, hvdc_end, base_power)
        reactive_power_limits =
            _compute_reactive_power_limits(exporter, generator, hvdc_end, base_power)
        active_power_limits =
            _compute_active_power_limits(exporter, generator, hvdc_end, base_power)

        QT = _warn_finite_default(
            reactive_power_limits.max;
            field_name = "QT",
            component_name = PSY.get_name(generator),
        )
        QB = _warn_finite_default(
            reactive_power_limits.min;
            field_name = "QB",
            component_name = PSY.get_name(generator),
        )
        PT = _warn_finite_default(
            active_power_limits.max;
            field_name = "PT",
            component_name = PSY.get_name(generator),
        )
        PB = _warn_finite_default(
            active_power_limits.min;
            field_name = "PB",
            component_name = PSY.get_name(generator),
        )

        # Get common fields
        gen_bus = PSY.get_bus(generator)
        VS = _psse_voltage_setpoint(
            PSY.get_voltage_setpoint(gen_bus),
            first(_bus_record_voltage(exporter, gen_bus)),
        )
        MBASE = PSY.get_base_power(generator, u"NU")
        STAT = 0
        if PSY.get_available(generator)
            STAT = 1
        end

        # Generator machine data PSY does not model. v35 forbids blank fields, so it writes
        # the spec defaults the reader would have substituted; v33 leaves them blank.
        if exporter.psse_version == :v35
            _write_generator_v35_record!(
                io, I, ID, PG, QG, QT, QB, VS,
                PSSE_GEN_DEFAULT_IREG, PSSE_GEN_DEFAULT_NREG, MBASE,
                PSSE_GEN_DEFAULT_ZR, PSSE_GEN_DEFAULT_ZX,
                PSSE_GEN_DEFAULT_RT, PSSE_GEN_DEFAULT_XT, PSSE_GEN_DEFAULT_GTAP,
                STAT, PSSE_GEN_DEFAULT_RMPCT, PT, PB, PSSE_GEN_DEFAULT_BASLOD,
                PSSE_GEN_DEFAULT_WMOD, PSSE_GEN_DEFAULT_WPF,
            )
        else
            IREG = PSSE_DEFAULT
            ZR = PSSE_DEFAULT
            ZX = PSSE_DEFAULT
            RT = PSSE_DEFAULT
            XT = PSSE_DEFAULT
            GTAP = PSSE_DEFAULT
            RMPCT = PSSE_DEFAULT
            WMOD = PSSE_DEFAULT
            WPF = PSSE_DEFAULT
            _write_generator_v33_record!(
                io, I, ID, PG, QG, QT, QB, VS, IREG, MBASE, ZR, ZX,
                RT, XT, GTAP, STAT, RMPCT, PT, PB, WMOD, WPF,
            )
        end
    end
    end_group(io, md, exporter, "Generator Data", true)
    exporter.md_valid ||
        (md["generator_name_mapping"] = serialize_component_ids(generator_name_mapping))
end

# Helpers for branch writing will be added before the transformer section

"""
Collects all AC branches (Line, SeriesCompensator, DiscreteControlledACBranch) from the system,
sorts them by their bus numbers, and returns a vector of tuples (branch, bus_numbers).

# Arguments
- `exporter::PSSEExporter`: The exporter containing the system.

# Returns
- `Vector{Tuple{PSY.ACBranch, Tuple{Int, Int}}}`: Each tuple contains a branch and its associated bus numbers.
"""
function get_branches_with_numbers(exporter::PSSEExporter)
    lines = collect(PSY.get_components(PSY.Line, exporter.system))
    series_compensators =
        collect(PSY.get_components(PSY.SeriesCompensator, exporter.system))
    discrete_ac_branches =
        collect(PSY.get_components(PSY.DiscreteControlledACBranch, exporter.system))

    # Merge all branch variables into a single vector
    branches = vcat(lines, series_compensators, discrete_ac_branches)
    # Sort branches by their bus numbers to order them at exporting
    sort!(branches; by = branch_to_bus_numbers)
    # Pair each branch with its bus numbers.
    return Tuple{PSY.ACBranch, Tuple{Int, Int}}[
        (branch, branch_to_bus_numbers(branch)) for branch in branches
    ]
end

"""Calculate the STAT field for a 3-winding transformer based on per-winding availability."""
function _calculate_3w_transformer_stat(transformer::PSY.ThreeWindingTransformer)
    # Availability is per-circuit; the transformer derives its own from the circuits' flags.
    primary, secondary, tertiary = PSY.get_available.(PSY.get_circuits(transformer))
    # The STAT value is determined based on the availability of the windings
    if (!primary && !secondary) || (!primary && !tertiary) || (!secondary && !tertiary)
        return 0
    elseif !primary
        return 4
    elseif !secondary
        return 2
    elseif !tertiary
        return 3
    else
        return PSY.get_available(transformer) ? 1 : 0
    end
end

# The PSS/E branch NAME field holds 40 characters.
_psse_branch_name(branch::PSY.ACBranch) =
    _psse_quote_string(first(PSY.get_name(branch), 40))

# A non-transformer branch record's series impedance and line charging. A series compensator
# has no charging; a bypassed one is a zero-impedance tie.
_psse_series_impedance(branch::PSY.ACBranch) =
    (PSY.get_r(branch, u"SU"), PSY.get_x(branch, u"SU"))
function _psse_series_impedance(branch::PSY.SeriesCompensator)
    if PSY.get_bypassed(branch)
        return (0.0, 0.0)
    end
    return (PSY.get_r(branch, u"SU"), PSY.get_x(branch, u"SU"))
end
_psse_line_charging(branch::PSY.ACBranch) =
    (PSY.get_b(branch, u"SU"), PSY.get_g(branch, u"SU"))
_psse_line_charging(::PSY.SeriesCompensator) =
    ((from = 0.0, to = 0.0), (from = 0.0, to = 0.0))

# `from` or `to`, the code of the metered end of `branch`. Blank when the branch does not tell it.
function _psse_metered_end(branch::PSY.Component, from, to)
    ext = PSY.get_ext(branch)
    if !haskey(ext, "metered_end")
        return PSSE_DEFAULT
    end
    if _metered_from(branch)
        return from
    end
    return to
end

"""Write a regular (Line or SeriesCompensator) branch record to the buffer."""
function _write_regular_branch_record!(
    io::IO,
    exporter::PSSEExporter,
    I::Int,
    J::Int,
    CKT::String,
    branch::PSY.ACBranch,
)
    ST = PSY.get_available(branch) ? 1 : 0
    MET = _psse_metered_end(branch, 1, 2)
    LEN = PSSE_DEFAULT
    R, X = _psse_series_impedance(branch)
    b, g = _psse_line_charging(branch)
    B = b.from + b.to
    GI = g.from
    GJ = g.to
    # The line-end susceptances are folded into the branch's `b`, which B already carries in
    # full; writing them again here would double-count.
    BI = 0.0
    BJ = 0.0

    (RATEA, RATEB, RATEC) = _psse_ratings(branch)

    if exporter.psse_version == :v35
        NAME = _psse_branch_name(branch)
        # Using 0.0 as default for rating exporter, since PSSEv35 does not allow blank values
        @fastprintdelim_unroll(io, false, I, J, CKT, R, X, B, NAME)
        fastprintdelim(io, RATEA)
        fastprintdelim(io, RATEB)
        fastprintdelim(io, RATEC)
        for _ in 4:12
            fastprintdelim(io, 0.0)
        end

        @fastprintdelim_unroll(io, false, GI, BI, GJ, BJ, ST, MET, LEN)
        fastprintln_psse_default_ownership(io)
    else
        @fastprintdelim_unroll(io, false, I, J, CKT, R, X, B,
            RATEA, RATEB, RATEC,
            GI, BI, GJ, BJ, ST, MET, LEN)
        fastprintln_psse_default_ownership(io)
    end
end

"""Write a DiscreteControlledACBranch record as a non-transformer branch (v33 path)."""
function _write_discrete_branch_record!(
    io::IO,
    exporter::PSSEExporter,
    I::Int,
    J::Int,
    CKT::String,
    branch::PSY.DiscreteControlledACBranch,
    branch_type::PSY.DiscreteControlledBranchType.Value,
)
    ST = PSY.get_available(branch) ? 1 : 0
    MET = _psse_metered_end(branch, 1, 2)
    LEN = PSSE_DEFAULT
    R = PSY.get_r(branch, u"SU")
    X = PSY.get_x(branch, u"SU")
    B = 0.0
    # Emit numeric zeros instead of PSSE_DEFAULT blanks because the parser checks these fields
    # with iszero, and blank values are represented as SubString{String}.
    GI = 0.0
    BI = 0.0
    GJ = 0.0
    BJ = 0.0

    (RATEA, RATEB, RATEC) = _psse_ratings(branch)

    @fastprintdelim_unroll(io, false, I, J, CKT, R, X, B,
        RATEA, RATEB, RATEC, GI, BI,
        GJ, BJ, ST, MET, LEN)
    fastprintln_psse_default_ownership(io)
end

_is_discrete_controlled(::PSY.DiscreteControlledACBranch) = true
_is_discrete_controlled(::PSY.ACBranch) = false

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Non-Transformer Branch Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Non-Transformer Branch Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Non-Transformer Branch Data")

    branches_with_numbers = get!(exporter.components_cache, "branches") do
        all_branches = get_branches_with_numbers(exporter)
        sort!(all_branches; by = x -> last(x))
        all_branches
    end

    branch_name_mapping = get!(exporter.components_cache, "branch_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(first.(branches_with_numbers))),
            last.(branches_with_numbers);
            singles_to_1 = false,
        )
    end

    for (branch, (from_n, to_n)) in branches_with_numbers
        # Skip discrete controlled branches for v35 (switches/breakers go to SWITCHING DEVICE DATA section)
        if exporter.psse_version == :v35 && _is_discrete_controlled(branch)
            continue
        end

        I = md["bus_number_mapping"][from_n]
        J = md["bus_number_mapping"][to_n]
        BASE_CKT = branch_name_mapping[((from_n, to_n), PSY.get_name(branch))]

        if _is_discrete_controlled(branch)
            branch_type = PSY.get_discrete_branch_type(branch)
            unquoted_base = strip(BASE_CKT, ['\''])
            CKT = if haskey(DISCRETE_BRANCH_MAP, branch_type)
                char = DISCRETE_BRANCH_MAP[branch_type]
                if occursin("_", unquoted_base)
                    replace(unquoted_base, "_" => char)
                else
                    char * unquoted_base
                end
            else
                @warn "Unknown discrete branch type $branch_type for branch $branch"
                unquoted_base
            end
            _write_discrete_branch_record!(
                io,
                exporter,
                I,
                J,
                _psse_quote_string(CKT),
                branch,
                branch_type,
            )
        else
            _write_regular_branch_record!(
                io,
                exporter,
                I,
                J,
                _psse_quote_string(BASE_CKT),
                branch,
            )
        end
    end
    end_group(io, md, exporter, "Non-Transformer Branch Data", true)
    exporter.md_valid ||
        (md["branch_name_mapping"] = serialize_component_ids(branch_name_mapping))
end

# WRITTEN TO SPEC: PSS/E 35.4 POM 5.2.1 System Switching Device Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Switching Device Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Switching Device Data")

    discrete_branches = get!(exporter.components_cache, "discrete_branches") do
        branches_with_numbers = get_branches_with_numbers(exporter)
        filter(
            ((branch, _),) -> _is_discrete_controlled(branch),
            branches_with_numbers,
        )
    end

    branch_name_mapping = get!(exporter.components_cache, "branch_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(first.(discrete_branches))),
            last.(discrete_branches);
            singles_to_1 = false,
        )
    end

    for (branch, (from_n, to_n)) in discrete_branches
        I = md["bus_number_mapping"][from_n]
        J = md["bus_number_mapping"][to_n]

        BASE_CKT = branch_name_mapping[((from_n, to_n), PSY.get_name(branch))]
        branch_type = PSY.get_discrete_branch_type(branch)

        if haskey(DISCRETE_BRANCH_MAP, branch_type)
            char = DISCRETE_BRANCH_MAP[branch_type]
            CKT = if occursin("_", BASE_CKT)
                replace(BASE_CKT, "_" => char)
            else
                char * BASE_CKT
            end
        else
            @warn "Unknown discrete branch type $branch_type for branch $(PSY.get_name(branch))"
            CKT = BASE_CKT
        end
        CKT = _psse_quote_string(CKT)

        X = PSY.get_x(branch, u"SU")
        RATES = _psse_ratings(branch)

        STAT = PSY.get_available(branch) ? 1 : 0
        NSTAT = PSSE_DEFAULT
        MET = _psse_metered_end(branch, 1, 2)

        STYPE = if branch_type == PSY.DiscreteControlledBranchType.BREAKER
            2  # Circuit breaker
        elseif branch_type == PSY.DiscreteControlledBranchType.SWITCH
            3  # Disconnect switch
        else
            1  # Generic connector (default for OTHER)
        end

        NAME = _psse_branch_name(branch)

        @fastprintdelim_unroll(io, false, I, J, CKT, X)
        for rate in RATES
            fastprintdelim(io, rate)
        end
        # PSSEv35 does not allow blank values, so the unused RATE4..RATE12 are written as 0.
        for _ in 4:12
            fastprintdelim(io, 0.0)
        end
        @fastprintdelim_unroll(io, true, STAT, NSTAT, MET, STYPE, NAME)
    end

    end_group(io, md, exporter, "Switching Device Data", true)
    exporter.md_valid ||
        (md["switching_device_name_mapping"] = serialize_component_ids(branch_name_mapping))
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Transformer Data
"""
Given a vector of Sienna transformer names, create a dictionary from Sienna transformer name
to PSS/E-compatible transformer name. Guarantees determinism and minimal changes.
"""
function _psse_transformer_names(
    transformers::Vector{String},
    bus_numbers::Vector,
    bus_number_mapping::AbstractDict{Int64, Int64},
    transformer_ckt_mapping,
)
    used_names = Set{String}()
    sizehint!(used_names, length(transformers))
    mapping = OrderedDict{String, String}()
    sizehint!(mapping, length(transformers))

    for original_name in transformers
        if _is_valid_psse_name(original_name)
            mapping[original_name] = original_name
            push!(used_names, original_name)
        end
    end
    for (original_name, bus_tuple) in zip(transformers, bus_numbers)
        haskey(mapping, original_name) && continue

        # Handle both 2-winding and 3-winding tuples
        if length(bus_tuple) == 2
            orig_from, orig_to = bus_tuple
            ckt = transformer_ckt_mapping[((orig_from, orig_to), original_name)]
            new_name = "B$(bus_number_mapping[orig_from])-$(bus_number_mapping[orig_to])_$ckt"
        elseif length(bus_tuple) == 3
            orig_p, orig_s, orig_t = bus_tuple
            ckt = transformer_ckt_mapping[((orig_p, orig_s, orig_t), original_name)]
            new_name = "B$(bus_number_mapping[orig_p])-$(bus_number_mapping[orig_s])-$(bus_number_mapping[orig_t])_$ckt"
        else
            error("Unsupported bus tuple length: $(length(bus_tuple))")
        end

        while new_name in used_names
            new_name *= "-"
        end
        if !_is_valid_psse_name(new_name)
            n = 0
            while !_is_valid_psse_name(new_name) || (new_name in used_names)
                new_name = "B$(bus_number_mapping[bus_tuple[1]])-N$n"
                n += 1
            end
        end
        @assert _is_valid_psse_name(new_name) new_name
        mapping[original_name] = new_name
        push!(used_names, new_name)
    end
    return mapping
end
function _collect_control_objective!(
    mapping::AbstractDict,
    name::String,
    t::PSY.TwoWindingTransformer,
)
    cod1 = PSY.get_control_objective(PSY.get_circuit(t))
    cod1 == PSY.TransformerControlObjective.UNDEFINED &&
        (mapping[name] = Integer(cod1))
    return
end

"""Build all transformer-related metadata mappings (names, control objectives, impedance, taps)."""
function _build_transformer_metadata!(
    md::OrderedDict{String, Any},
    transformers_with_numbers::Vector,
    transformers_3w_with_numbers::Vector,
    transformer_ckt_mapping::Dict,
    transformer_3w_ckt_mapping::Dict,
)
    # Handle 2W transformers
    if !isempty(transformers_with_numbers)
        md["transformer_name_mapping"] = _psse_transformer_names(
            convert_empty_stringvec(PSY.get_name.(first.(transformers_with_numbers))),
            last.(transformers_with_numbers),
            md["bus_number_mapping"],
            transformer_ckt_mapping,
        )
        control_objective_mapping = OrderedDict{String, Any}()
        for (transformer, _) in transformers_with_numbers
            name = PSY.get_name(transformer)
            _collect_control_objective!(control_objective_mapping, name, transformer)
        end
        md["transformer_control_objective_mapping"] = control_objective_mapping
    else
        md["transformer_name_mapping"] = OrderedDict{String, String}()
        md["transformer_control_objective_mapping"] = OrderedDict{String, Any}()
    end

    # Handle 3W transformers
    if !isempty(transformers_3w_with_numbers)
        md["transformer_3w_name_mapping"] = _psse_transformer_names(
            convert_empty_stringvec(
                PSY.get_name.(first.(transformers_3w_with_numbers)),
            ),
            last.(transformers_3w_with_numbers),
            md["bus_number_mapping"],
            transformer_3w_ckt_mapping,
        )
    else
        md["transformer_3w_name_mapping"] = OrderedDict{String, String}()
    end
end

"""
Load transformer components and create circuit ID mappings.

Returns a tuple of:
- transformers_with_numbers: 2-winding transformers with their bus numbers
- transformers_3w_with_numbers: 3-winding transformers with their bus numbers
- transformer_ckt_mapping: Circuit ID mapping for 2-winding transformers
- transformer_3w_ckt_mapping: Circuit ID mapping for 3-winding transformers
"""
function _load_transformer_components_and_mappings(exporter::PSSEExporter)
    transformers_with_numbers = get!(exporter.components_cache, "transformers") do
        transformers = sort!(
            collect(PSY.get_components(PSY.TwoWindingTransformer, exporter.system));
            by = branch_to_bus_numbers,
        )
        [
            (transformer, branch_to_bus_numbers(transformer)) for
            transformer in transformers
        ]
    end
    transformers_3w_with_numbers = get!(exporter.components_cache, "transformers_3w") do
        transformers = sort!(
            collect(PSY.get_components(PSY.ThreeWindingTransformer, exporter.system));
            by = branch_to_bus_numbers,
        )
        [(transformer, branch_to_bus_numbers(transformer)) for transformer in transformers]
    end
    transformer_ckt_mapping = get!(exporter.components_cache, "transformer_ckt_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(first.(transformers_with_numbers))),
            last.(transformers_with_numbers);
            singles_to_1 = false,
        )
    end
    transformer_3w_ckt_mapping =
        get!(exporter.components_cache, "transformer_3w_ckt_mapping") do
            create_component_ids(
                convert_empty_stringvec(
                    PSY.get_name.(first.(transformers_3w_with_numbers)),
                ),
                last.(transformers_3w_with_numbers);
                singles_to_1 = false,
            )
        end

    return (transformers_with_numbers, transformers_3w_with_numbers,
        transformer_ckt_mapping, transformer_3w_ckt_mapping)
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Transformer Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Transformer Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Transformer Data")

    # Load transformer components and create circuit ID mappings
    (transformers_with_numbers, transformers_3w_with_numbers,
        transformer_ckt_mapping, transformer_3w_ckt_mapping) =
        _load_transformer_components_and_mappings(exporter)
    if !exporter.md_valid
        _build_transformer_metadata!(
            md,
            transformers_with_numbers,
            transformers_3w_with_numbers,
            transformer_ckt_mapping,
            transformer_3w_ckt_mapping,
        )
    end

    bus_number_mapping = md["bus_number_mapping"]
    transformer_name_mapping = md["transformer_name_mapping"]
    transformer_3w_name_mapping = md["transformer_3w_name_mapping"]

    for (transformer, bus_tuple) in
        vcat(transformers_with_numbers, transformers_3w_with_numbers)
        winding_number = length(bus_tuple)
        if winding_number == 2  # Handle 2-winding transformer fields
            from_n, to_n = bus_tuple
            I = bus_number_mapping[from_n]
            J = bus_number_mapping[to_n]
            K = 0
            CKT = transformer_ckt_mapping[((from_n, to_n), PSY.get_name(transformer))]
            if startswith(CKT, "_")
                CKT = CKT[2:end]
            end
            CKT = _psse_quote_string(CKT)
            NAME = _psse_quote_string(transformer_name_mapping[PSY.get_name(transformer)])
            STAT = PSY.get_available(transformer) ? 1 : 0

            # Write record 1 (bus numbers, circuit ID, status, etc.)
            _write_2w_transformer_record1!(
                io,
                exporter,
                I,
                J,
                K,
                CKT,
                transformer,
                NAME,
                STAT,
            )
            # Write record 2 (impedance data)
            _write_2w_transformer_record2!(io, transformer)
            # Write record 3 (winding 1 data)
            _write_2w_transformer_record3_winding1!(io, exporter, transformer)
            # Write record 4 (winding 2 data)
            _write_2w_transformer_record4_winding2!(io, transformer)

        elseif winding_number == 3 # Handle 3-winding transformer fields
            p, s, t = bus_tuple
            I = bus_number_mapping[p]
            J = bus_number_mapping[s]
            K = bus_number_mapping[t]
            CKT = transformer_3w_ckt_mapping[((p, s, t), PSY.get_name(transformer))]
            if startswith(CKT, "_")
                CKT = CKT[2:end]
            end
            CKT = _psse_quote_string(CKT)
            NAME = transformer_3w_name_mapping[PSY.get_name(transformer)]
            NAME = _psse_quote_string(NAME)
            STAT = _calculate_3w_transformer_stat(transformer)

            # Write record 1 (bus numbers, circuit ID, status, etc.)
            _write_2w_transformer_record1!(
                io,
                exporter,
                I,
                J,
                K,
                CKT,
                transformer,
                NAME,
                STAT,
            )
            # Write record 2 (impedance data for 3W)
            _write_3w_transformer_record2!(io, exporter, transformer)
            # Collect and write winding records
            winding_data = _collect_3w_winding_data(exporter, transformer)
            _write_3w_winding_records!(io, exporter, winding_data)
        else
            error("Unsupported transformer bus tuple length: $(length(bus_tuple))")
        end
    end

    end_group(io, md, exporter, "Transformer Data", true)
    if !exporter.md_valid
        md["transformer_ckt_mapping"] = serialize_component_ids(transformer_ckt_mapping)
        md["transformer_3w_ckt_mapping"] =
            serialize_component_ids(transformer_3w_ckt_mapping)
    end
end

"""SETVL of an LCC line: MW in the POWER mode, A in the CURRENT mode (PSY stores kA), 0 when
BLOCKED."""
function _psse_lcc_setvl(dcline::PSY.TwoTerminalLCCLine)
    mode = PSY.get_control_mode(dcline)
    if mode == PSY.LCCControlMode.POWER
        return _required_setpoint(
            PSY.get_power_transfer_setpoint(dcline, u"NU"), dcline, :power_transfer_setpoint,
        )
    elseif mode == PSY.LCCControlMode.CURRENT
        current = _required_setpoint(
            PSY.get_current_transfer_setpoint(dcline), dcline,
            :current_transfer_setpoint,
        )
        return 1000.0 * current
    end
    return 0.0
end

"""Compute common DC line fields (record 1) for Two-Terminal DC export."""
function _compute_dcline_common_fields(
    exporter::PSSEExporter,
    dcline::PSY.TwoTerminalLCCLine,
    I::Int,
    J::Int,
)
    dcline_name = PSY.get_name(dcline)
    # Using last() since some DC lines share rectifier bus numbers
    NAME = _is_valid_psse_name(dcline_name) ? dcline_name : last(dcline_name, 12)
    NAME = _psse_quote_string(NAME)
    MDC = Int(PSY.get_control_mode(dcline))
    SETVL = _psse_lcc_setvl(dcline)
    VSCHD = PSY.get_scheduled_dc_voltage(dcline)
    # PowerSystems stores the LCC impedances in ohms, the PSS/E unit.
    RDC = PSY.get_r(dcline)
    VCMOD = PSY.get_switch_mode_voltage(dcline)
    RCOMP = PSY.get_compounding_resistance(dcline)
    DELTI = PSSE_DEFAULT
    METER = _psse_metered_end(dcline, "'R'", "'I'")
    DCVMIN = PSY.get_min_compounding_voltage(dcline)
    CCCITMX = PSSE_DEFAULT
    CCCACC = PSSE_DEFAULT
    return (;
        NAME, MDC, RDC, SETVL, VSCHD, VCMOD, RCOMP,
        DELTI, METER, DCVMIN, CCCITMX, CCCACC,
    )
end

"""Compute rectifier-side fields for Two-Terminal DC export."""
function _compute_dcline_rectifier_fields(
    exporter::PSSEExporter,
    dcline::PSY.TwoTerminalLCCLine,
    I::Int,
)
    base_power = PSY.get_base_power(exporter.system, u"NU")
    IPR = I
    NBR = PSY.get_rectifier_bridges(dcline)
    ANMXR = rad2deg(PSY.get_rectifier_delay_angle_limits(dcline).max)
    ANMNR = rad2deg(PSY.get_rectifier_delay_angle_limits(dcline).min)
    RCR = PSY.get_rectifier_rc(dcline)
    XCR = PSY.get_rectifier_xc(dcline)
    EBASR = PSY.get_rectifier_base_voltage(dcline)
    TRR = PSY.get_rectifier_transformer_ratio(dcline)
    TAPR = PSY.get_rectifier_tap_setting(dcline)
    TMXR = PSY.get_rectifier_tap_limits(dcline).max
    TMNR = PSY.get_rectifier_tap_limits(dcline).min
    STPR = PSY.get_rectifier_tap_step(dcline)
    ICR = PSSE_DEFAULT
    NDR = PSSE_DEFAULT
    IFR = PSSE_DEFAULT
    ITR = PSSE_DEFAULT
    IDR = PSSE_DEFAULT
    XCAPR = PSY.get_rectifier_capacitor_reactance(dcline)
    return (;
        IPR, NBR, ANMXR, ANMNR, RCR, XCR, EBASR,
        TRR, TAPR, TMXR, TMNR, STPR, ICR, NDR, IFR, ITR, IDR, XCAPR,
    )
end

"""Compute inverter-side fields for Two-Terminal DC export."""
function _compute_dcline_inverter_fields(
    exporter::PSSEExporter,
    dcline::PSY.TwoTerminalLCCLine,
    J::Int,
)
    base_power = PSY.get_base_power(exporter.system, u"NU")
    IPI = J
    NBI = PSY.get_inverter_bridges(dcline)
    ANMXI = rad2deg(PSY.get_inverter_extinction_angle_limits(dcline).max)
    ANMNI = rad2deg(PSY.get_inverter_extinction_angle_limits(dcline).min)
    RCI = PSY.get_inverter_rc(dcline)
    XCI = PSY.get_inverter_xc(dcline)
    EBASI = PSY.get_inverter_base_voltage(dcline)
    TRI = PSY.get_inverter_transformer_ratio(dcline)
    TAPI = PSY.get_inverter_tap_setting(dcline)
    TMXI = PSY.get_inverter_tap_limits(dcline).max
    TMNI = PSY.get_inverter_tap_limits(dcline).min
    STPI = PSY.get_inverter_tap_step(dcline)
    ICI = PSSE_DEFAULT
    NDI = PSSE_DEFAULT
    IFI = PSSE_DEFAULT
    ITI = PSSE_DEFAULT
    IDI = PSSE_DEFAULT
    XCAPI = PSY.get_inverter_capacitor_reactance(dcline)
    return (;
        IPI, NBI, ANMXI, ANMNI, RCI, XCI, EBASI,
        TRI, TAPI, TMXI, TMNI, STPI, ICI, NDI, IFI, ITI, IDI, XCAPI,
    )
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Two-Terminal DC Transmission Line Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Two-Terminal DC Transmission Line Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Two-Terminal DC Transmission Line Data")

    dclines_with_numbers = get!(exporter.components_cache, "dclines") do
        dclines = sort!(
            collect(
                PSY.get_components(PSY.TwoTerminalLCCLine, exporter.system),
            );
            by = branch_to_bus_numbers,
        )
        [(dcline, branch_to_bus_numbers(dcline)) for dcline in dclines]
    end
    dcline_name_mapping = get!(exporter.components_cache, "dcline_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(first.(dclines_with_numbers))),
            last.(dclines_with_numbers);
            singles_to_1 = false,
        )
    end

    for (dcline, (from_n, to_n)) in dclines_with_numbers
        I = md["bus_number_mapping"][from_n]
        J = md["bus_number_mapping"][to_n]

        c = _compute_dcline_common_fields(exporter, dcline, I, J)
        r = _compute_dcline_rectifier_fields(exporter, dcline, I)
        inv = _compute_dcline_inverter_fields(exporter, dcline, J)

        @fastprintdelim_unroll(io, false,
            c.NAME, c.MDC, c.RDC, c.SETVL, c.VSCHD, c.VCMOD,
            c.RCOMP, c.DELTI, c.METER, c.DCVMIN, c.CCCITMX)
        fastprintln(io, c.CCCACC)

        if exporter.psse_version == :v35
            @fastprintdelim_unroll(io, false,
                r.IPR, r.NBR, r.ANMXR, r.ANMNR, r.RCR, r.XCR, r.EBASR,
                r.TRR, r.TAPR, r.TMXR, r.TMNR, r.STPR, r.ICR, r.NDR,
                r.IFR, r.ITR, r.IDR)
            fastprintln(io, r.XCAPR)

            @fastprintdelim_unroll(io, false,
                inv.IPI, inv.NBI, inv.ANMXI, inv.ANMNI, inv.RCI, inv.XCI, inv.EBASI,
                inv.TRI, inv.TAPI, inv.TMXI, inv.TMNI, inv.STPI, inv.ICI, inv.NDI,
                inv.IFI, inv.ITI, inv.IDI)
            fastprintln(io, inv.XCAPI)
        else
            @fastprintdelim_unroll(io, false,
                r.IPR, r.NBR, r.ANMXR, r.ANMNR, r.RCR, r.XCR, r.EBASR,
                r.TRR, r.TAPR, r.TMXR, r.TMNR, r.STPR, r.ICR,
                r.IFR, r.ITR, r.IDR)
            fastprintln(io, r.XCAPR)

            @fastprintdelim_unroll(io, false,
                inv.IPI, inv.NBI, inv.ANMXI, inv.ANMNI, inv.RCI, inv.XCI, inv.EBASI,
                inv.TRI, inv.TAPI, inv.TMXI, inv.TMNI, inv.STPI, inv.ICI,
                inv.IFI, inv.ITI, inv.IDI)
            fastprintln(io, inv.XCAPI)
        end
    end
    end_group(io, md, exporter, "Two-Terminal DC Transmission Line Data", true)
    exporter.md_valid ||
        (md["dcline_name_mapping"] = serialize_component_ids(dcline_name_mapping))
end

# PSS/E VSC converter DC-control TYPE: 1 = DC voltage control, 2 = MW (power) control. The PSS/E
# .raw VSC record has no droop representation, so a `DC_VOLTAGE_DROOP` terminal is exported as MW
# control (TYPE 2) and its DC-voltage-droop characteristic is not preserved; only a strict
# `DC_VOLTAGE` terminal is exported as the DC-voltage controller (TYPE 1).
function _vsc_export_dc_type(dc_control)
    if dc_control == PSY.VSCDCControlModes.DC_VOLTAGE
        return 1
    end
    return 2
end

# Whether a terminal carries a usable DC-voltage reference (a `dc_voltage_setpoint`): true for
# strict DC-voltage and droop control, false for MW (DC_POWER) control, which holds a
# `dc_power_setpoint`. Used to source the DC line's base voltage from the correct terminal.
function _has_dc_voltage_reference(dc_control)
    return dc_control == PSY.VSCDCControlModes.DC_VOLTAGE ||
           dc_control == PSY.VSCDCControlModes.DC_VOLTAGE_DROOP
end

# DCSET for one converter. A droop terminal is exported as MW control, so its setpoint is the
# scheduled active-power demand (NOT the droop reference voltage, which the record cannot hold).
# The DC setpoint convention is positive == supplies the AC network at that bus: from
# withdraws (negative), to supplies (positive). A DC-voltage setpoint is per unit of
# `rated_dc_voltage` and scales back to kV; a DC-power setpoint reads in MW. A terminal exported
# as MW control without a `dc_power_setpoint` is an error: the System holds no MW order for it.
# `rated_dc_voltage == 0` (unspecified) writes the DC-voltage setpoint through unchanged.
function _vsc_export_dcset(
    vscline::PSY.TwoTerminalVSCLine,
    side::Symbol,
    base_power::Float64,
)
    if side == :from
        dc_control = PSY.get_dc_control_from(vscline)
    else
        dc_control = PSY.get_dc_control_to(vscline)
    end
    if dc_control == PSY.VSCDCControlModes.DC_VOLTAGE
        dc_setpoint = _vsc_dc_voltage_setpoint(vscline, side)
        vdc_base = PSY.get_rated_dc_voltage(vscline)
        iszero(vdc_base) && return dc_setpoint
        return dc_setpoint * vdc_base
    end
    if side == :from
        return _required_setpoint(
            PSY.get_dc_power_setpoint_from(vscline, u"NU"), vscline, :dc_power_setpoint_from,
        )
    end
    return _required_setpoint(
        PSY.get_dc_power_setpoint_to(vscline, u"NU"), vscline, :dc_power_setpoint_to,
    )
end

function _vsc_dc_voltage_setpoint(vscline::PSY.TwoTerminalVSCLine, side::Symbol)
    if side == :from
        return PSY.get_dc_voltage_setpoint_from(vscline)
    end
    return PSY.get_dc_voltage_setpoint_to(vscline)
end

# ACSET: the AC voltage target in MODE 1 (AC_VOLTAGE), the power factor in MODE 2.
function _vsc_export_acset(vscline::PSY.TwoTerminalVSCLine, side::Symbol)
    if side == :from
        if PSY.get_ac_control_from(vscline) == PSY.VSCACControlModes.AC_VOLTAGE
            return _regulated_voltage_target(
                vscline,
                _regulated_bus(
                    PSY.get_from(PSY.get_arc(vscline)),
                    PSY.get_remote_regulated_bus_from(vscline),
                ),
            )
        end
        return PSY.get_power_factor_setpoint_from(vscline)
    end
    if PSY.get_ac_control_to(vscline) == PSY.VSCACControlModes.AC_VOLTAGE
        return _regulated_voltage_target(
            vscline,
            _regulated_bus(
                PSY.get_to(PSY.get_arc(vscline)),
                PSY.get_remote_regulated_bus_to(vscline),
            ),
        )
    end
    return PSY.get_power_factor_setpoint_to(vscline)
end

"""Compute VSC converter fields for one side (from or to) of a VSC DC line."""
function _compute_vsc_converter_fields(
    exporter::PSSEExporter,
    vscline::PSY.TwoTerminalVSCLine,
    bus_number::Int,
    type_org::Int,
    side::Symbol,
)
    base_power = PSY.get_base_power(exporter.system, u"NU")
    suffix = side == :from ? "FROM" : "TO"

    IBUS = bus_number
    # TYPE (DC control) and MODE (AC control) are reconstructed from the control enums, not stored.
    TYPE = type_org

    if side == :from
        MODE =
            PSY.get_ac_control_from(vscline) == PSY.VSCACControlModes.AC_VOLTAGE ? 1 : 2
        DCSET = _vsc_export_dcset(vscline, :from, base_power)
        ACSET = _vsc_export_acset(vscline, :from)
        converter_loss = PSY.get_converter_loss_from(vscline)
        get_rating = PSY.get_rating_from
        get_imax = PSY.get_max_dc_current_from
        PWF = PSY.get_power_factor_weighting_fraction_from(vscline)
        q_limits = PSY.get_reactive_power_limits_from(vscline, u"SU")
        # PSY spells local (terminal-bus) regulation as `nothing`; PSS/E as REMOT = 0.
        REMOT = _psse_remote_bus_number(PSY.get_remote_regulated_bus_from(vscline))
        RMPCT = PSSE_DEFAULT
    else
        MODE =
            PSY.get_ac_control_to(vscline) == PSY.VSCACControlModes.AC_VOLTAGE ? 1 : 2
        DCSET = _vsc_export_dcset(vscline, :to, base_power)
        ACSET = _vsc_export_acset(vscline, :to)
        converter_loss = PSY.get_converter_loss_to(vscline)
        get_rating = PSY.get_rating_to
        get_imax = PSY.get_max_dc_current_to
        PWF = PSY.get_power_factor_weighting_fraction_to(vscline)
        q_limits = PSY.get_reactive_power_limits_to(vscline, u"SU")
        REMOT = _psse_remote_bus_number(PSY.get_remote_regulated_bus_to(vscline))
        RMPCT = PSSE_DEFAULT
    end

    # ALOSS is the constant loss in kW. BLOSS is kW per DC ampere: the slope of the curve in p.u.
    # times rated_dc_voltage (kV). The model has no loss floor, so MINLOSS = 0.
    fd = PSY.get_function_data(
        IS.convert_power_units(
            vscline, _vsc_power_axis_loss(vscline, converter_loss), u"SU",
        ),
    )
    _warn_dropped_loss_term(vscline, fd)
    vdc_base = PSY.get_rated_dc_voltage(vscline)
    BLOSS = if iszero(vdc_base)
        PSY.get_proportional_term(fd)
    else
        PSY.get_proportional_term(fd) * vdc_base
    end
    ALOSS = PSY.get_constant_term(fd) * 1e3 * base_power
    MINLOSS = 0.0

    SMAX = get_rating(vscline, u"SU")
    # Revert parser transformation: SMAX == 0.0 ? PSSE_INFINITY : SMAX / baseMVA
    SMAX = if SMAX == PSSE_INFINITY
        0.0
    else
        SMAX * base_power
    end
    # PSY stores currents in kA; PSS/E records A.
    # Revert parser transformation: IMAX == 0.0 ? no-limit current : IMAX. Compared in kA,
    # before the A conversion; `>=` also catches `Inf`.
    imax = get_imax(vscline)
    IMAX = imax >= PSY.INFINITE_CURRENT ? 0.0 : 1000.0 * imax

    MAXQ = q_limits.max * base_power
    MINQ = q_limits.min * base_power

    return (;
        IBUS, TYPE, MODE, DCSET, ACSET, ALOSS, BLOSS, MINLOSS,
        SMAX, IMAX, PWF, MAXQ, MINQ, REMOT, RMPCT,
    )
end

# ALOSS and BLOSS hold a linear loss only.
_warn_dropped_loss_term(::PSY.TwoTerminalVSCLine, ::IS.LinearFunctionData) = nothing

function _warn_dropped_loss_term(
    vscline::PSY.TwoTerminalVSCLine,
    fd::IS.QuadraticFunctionData,
)
    if !iszero(PSY.get_quadratic_term(fd))
        @warn "The PSS/E format has no quadratic converter loss: the export drops that " *
              "term of TwoTerminalVSCLine $(PSY.get_name(vscline))."
    end
    return
end

"""Write one VSC converter sub-record. v35 places `NREG` (the regulated node, 0 for none)
between `VSREG` and `RMPCT`; v33 has no `NREG`."""
function _write_vsc_converter_record!(io::IO, c, psse_version::Symbol)
    @fastprintdelim_unroll(io, false,
        c.IBUS, c.TYPE, c.MODE, c.DCSET, c.ACSET, c.ALOSS, c.BLOSS,
        c.MINLOSS, c.SMAX, c.IMAX, c.PWF, c.MAXQ, c.MINQ, c.REMOT)
    if psse_version == :v35
        fastprintdelim(io, PSSE_GEN_DEFAULT_NREG)
    end
    fastprintln(io, c.RMPCT)
    return
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Voltage Source Converter (VSC) DC Transmission Line Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Voltage Source Converter (VSC) DC Transmission Line Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(
        io,
        exporter,
        "Voltage Source Converter (VSC) DC Transmission Line Data",
    )

    vsc_lines_with_numbers = get!(exporter.components_cache, "vsc_lines") do
        vsc_lines = sort!(
            collect(
                PSY.get_components(PSY.TwoTerminalVSCLine, exporter.system),
            );
            by = branch_to_bus_numbers,
        )
        [(vscline, branch_to_bus_numbers(vscline)) for vscline in vsc_lines]
    end
    vsc_line_name_mapping = get!(exporter.components_cache, "vsc_line_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(first.(vsc_lines_with_numbers))),
            last.(vsc_lines_with_numbers);
            singles_to_1 = false,
        )
    end

    for (vscline, (from_n, to_n)) in vsc_lines_with_numbers
        I = md["bus_number_mapping"][from_n]
        J = md["bus_number_mapping"][to_n]
        vsc_line_name = string(split(PSY.get_name(vscline), "_")[end])
        NAME = _psse_quote_string(vsc_line_name)
        MDC = PSY.get_available(vscline) ? 1 : 0
        from_dc_control = PSY.get_dc_control_from(vscline)
        to_dc_control = PSY.get_dc_control_to(vscline)
        # PowerSystems stores `g` in siemens; RDC is its inverse in ohms.
        RDC = if iszero(PSY.get_g(vscline))
            0.0
        else
            1 / PSY.get_g(vscline)
        end

        # Converter DC-control TYPE per terminal: DC_VOLTAGE -> 1, MW/droop -> 2 (droop is exported
        # as MW control; the PSS/E record cannot represent DC-voltage droop).
        type1_org = _vsc_export_dc_type(from_dc_control)
        type2_org = _vsc_export_dc_type(to_dc_control)
        # PSS/E requires exactly one in-service converter to be DC-voltage controlling (TYPE 1). PSY
        # does not enforce this, so a both- or neither-DC_VOLTAGE line produces a record PSS/E cannot
        # read; warn and write best-effort rather than emit it silently.
        if PSY.get_available(vscline) && (type1_org == 1) == (type2_org == 1)
            @warn "TwoTerminalVSCLine $(PSY.get_name(vscline)) does not have exactly one " *
                  "DC-voltage-controlling terminal; exported PSS/E TYPE $type1_org/$type2_org " *
                  "violates the one-TYPE-1 rule and may not re-parse."
        end

        c1 = _compute_vsc_converter_fields(exporter, vscline, I, type1_org, :from)
        c2 = _compute_vsc_converter_fields(exporter, vscline, J, type2_org, :to)

        @fastprintdelim_unroll(io, false, NAME, MDC, RDC)
        fastprintln_psse_default_ownership(io)

        _write_vsc_converter_record!(io, c1, exporter.psse_version)
        _write_vsc_converter_record!(io, c2, exporter.psse_version)
    end
    end_group(
        io,
        md,
        exporter,
        "Voltage Source Converter (VSC) DC Transmission Line Data",
        true,
    )
    exporter.md_valid ||
        (md["vsc_line_name_mapping"] = serialize_component_ids(vsc_line_name_mapping))
end

function _write_icd_y_v35!(io::IO, y::Complex)
    fastprint(io, real(y))
    fastprint(io, ", ")
    fastprint(io, imag(y))
end
function _write_icd_y_v35!(io::IO, y)
    fastprint(io, y)
    fastprint(io, ", ")
    fastprint(io, 0.0)
end

_write_icd_y_v33!(io::IO, y::Complex) = fastprintdelim(io, real(y))
_write_icd_y_v33!(io::IO, y) = fastprintdelim(io, y)

"""Write impedance correction table points in v35 format (T, Re(F), Im(F) triplets)."""
function _write_icd_v35_points!(io::IO, I, points)
    fastprint(io, " ")
    fastprint(io, I)
    point_count = 0
    total_points = length(points)

    for p in points
        if point_count > 0 && point_count % 6 == 0
            fastprintln(io, "")
            fastprint(io, "   ")
        else
            fastprint(io, ", ")
        end
        fastprint(io, p.x)
        fastprint(io, ", ")
        _write_icd_y_v35!(io, p.y)
        point_count += 1
    end

    # Pad with zeros if more than 6 points and last line is incomplete
    if total_points > 6
        remaining_slots = 6 - (point_count % 6)
        if remaining_slots > 0 && remaining_slots < 6
            for _ in 1:remaining_slots
                fastprint(io, ", ")
                fastprint(io, 0.0)
                fastprint(io, ", ")
                fastprint(io, 0.0)
                fastprint(io, ", ")
                fastprint(io, 0.0)
            end
        end
    end
    fastprintln(io, "")
end

"""Write impedance correction table points in v33 format (T, F pairs)."""
function _write_icd_v33_points!(io::IO, I, points)
    fastprint(io, I)
    fastprint(io, ", ")
    for p in points
        fastprintdelim(io, p.x)
        _write_icd_y_v33!(io, p.y)
    end
    fastprintln(io, "")
end

# ICT points as PSS/E writes them: the tap-ratio curve as stored, or the phase-angle curve with
# its angle axis in degrees (PowerSystems stores radians).
function _icd_points(icd::PSY.ImpedanceCorrectionData)
    if PSY.get_transformer_control_mode(icd) ==
       PSY.ImpedanceCorrectionTransformerControlMode.PHASE_SHIFT_ANGLE
        curve = PSY.get_phase_angle_correction_curve(icd)
        return [(x = rad2deg(p.x), y = p.y) for p in PSY.get_points(curve)]
    end
    return PSY.get_points(PSY.get_tap_ratio_correction_curve(icd))
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Transformer Impedance Correction Tables
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Transformer Impedance Correction Tables")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Transformer Impedance Correction Tables")

    icd_entries = get!(exporter.components_cache, "icd_entries") do
        sort(
            collect(
                PSY.get_supplemental_attributes(
                    PSY.ImpedanceCorrectionData,
                    exporter.system,
                ),
            );
            by = tn -> PSY.get_table_number(tn),
        )
    end

    unique_icd_entries = OrderedDict()
    for icd in icd_entries
        I = PSY.get_table_number(icd)
        unique_icd_entries[I] = icd
    end

    for (I, icd) in unique_icd_entries
        points = _icd_points(icd)
        if exporter.psse_version == :v35
            _write_icd_v35_points!(io, I, points)
        else
            _write_icd_v33_points!(io, I, points)
        end
    end

    end_group(io, md, exporter, "Transformer Impedance Correction Tables", true)
end

# ISW is the bus that balances the area interchange. An empty field means no such bus.
function _area_isw(md::AbstractDict, buses::Vector{PSY.ACBus})
    slacks = _area_slack_buses(buses)
    if isempty(slacks)
        return PSSE_DEFAULT
    end
    return md["bus_number_mapping"][PSY.get_number(first(slacks))]
end

# An area with no schedule gets no record, so the re-read area has no schedule either.
# PTOL is the power flow `interchange_tolerance` (pu) in MW when a power flow drives the export.
# Otherwise it is the PSS/E default.
_psse_ptol(::Nothing, ::Float64) = PSSE_DEFAULT_PTOL
_psse_ptol(params::SolutionParameters, base_power::Float64) =
    params.interchange_tolerance * base_power

# Same rule as the bus names: strip a leading `-`, truncate to 12 characters.
function _psse_area_name(name::String)
    new_name = String(first(lstrip(==('-'), name), 12))
    if isempty(new_name)
        error(
            "Area \"$name\" has no valid PSS/E name: ARNAME needs at least one character \
            besides a leading `-`.",
        )
    end
    return new_name
end

function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Area Interchange Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Area Interchange Data")

    area_mapping = md["area_mapping"]
    base_power = PSY.get_base_power(exporter.system, u"NU")
    pdes = _area_pdes(exporter.system)
    buses_by_area = _buses_by_area(exporter.system)
    wrote = false
    for area in sort!(
        collect(PSY.get_components(PSY.Area, exporter.system));
        by = a -> area_mapping[PSY.get_name(a)],
    )
        name = PSY.get_name(area)
        haskey(pdes, name) || continue
        area_buses = get(buses_by_area, name, PSY.ACBus[])
        I = area_mapping[name]
        ISW = _area_isw(md, area_buses)
        PDES = pdes[name] * base_power
        PTOL = _psse_ptol(exporter.source_parameters, base_power)
        ARNAME = _psse_quote_string(_psse_area_name(name))
        @fastprintdelim_unroll(io, true, I, ISW, PDES, PTOL, ARNAME)
        wrote = true
    end
    end_group(io, md, exporter, "Area Interchange Data", wrote)
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Zone Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Zone Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Zone Data")

    zone_mapping = md["zone_mapping"]
    zones = get!(exporter.components_cache, "zones") do
        sort!(
            collect(PSY.get_components(PSY.LoadZone, exporter.system));
            by = x -> zone_mapping[PSY.get_name(x)],
        )
    end
    for zone in zones
        name = PSY.get_name(zone)
        I = zone_mapping[name]
        @assert _is_valid_psse_name(name) name
        ZONAME = _psse_quote_string(name)

        @fastprintdelim_unroll(io, true, I, ZONAME)
    end
    end_group(io, md, exporter, "Zone Data", true)
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 FACTS Device Data
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("FACTS Device Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "FACTS Device Data")

    facts_devices = get!(exporter.components_cache, "facts_devices") do
        sort!(
            collect(PSY.get_components(PSY.FACTSControlDevice, exporter.system));
            by = PSY.get_name,
        )
    end
    facts_name_mapping = get!(exporter.components_cache, "facts_name_mapping") do
        create_component_ids(
            convert_empty_stringvec(PSY.get_name.(facts_devices)),
            PSY.get_number.(PSY.get_bus.(facts_devices));
            singles_to_1 = true,
        )
    end

    for facts in facts_devices
        sienna_bus_number = PSY.get_number(PSY.get_bus(facts))
        I = md["bus_number_mapping"][sienna_bus_number]
        # PSY models the shunt element only; J = 0 marks a device with no series end.
        J = 0
        name = PSY.get_name(facts)
        if startswith(name, string(sienna_bus_number) * "_")
            name = name[(length(string(sienna_bus_number)) + 2):end]
        end
        NAME = _psse_quote_string(name)
        MODE = get(FACTS_MODE_MAP, PSY.get_control_mode(facts), 2)
        PDES = PSSE_DEFAULT
        QDES = PSSE_DEFAULT
        facts_bus = PSY.get_bus(facts)
        facts_reg_bus = _regulated_bus(facts_bus, PSY.get_remote_regulated_bus(facts))
        VSET = _psse_voltage_setpoint(PSY.get_voltage_setpoint(facts_reg_bus), PSSE_DEFAULT)
        SHMX = PSY.get_max_shunt_current(facts, u"NU")
        TRMX = PSY.get_max_reactive_power(facts, u"NU")
        VTMX = PSSE_DEFAULT
        VTMN = PSSE_DEFAULT
        VSMX = PSSE_DEFAULT
        IMX = PSSE_DEFAULT
        LINX = PSSE_DEFAULT
        RMPCT = PSSE_DEFAULT
        OWNER = PSSE_DEFAULT
        SET1 = PSSE_DEFAULT
        SET2 = PSSE_DEFAULT
        VSREF = PSSE_DEFAULT
        FCREG = _psse_remote_bus_number(PSY.get_remote_regulated_bus(facts))
        NREG = PSSE_DEFAULT
        REMOT = FCREG
        MNAME = _psse_quote_string("")

        if exporter.psse_version == :v35
            @fastprintdelim_unroll(io, false, NAME, I, J, MODE, PDES, QDES,
                VSET, SHMX, TRMX, VTMN, VTMX, VSMX, IMX, LINX, RMPCT, OWNER,
                SET1, SET2, VSREF, FCREG, NREG)
            fastprintln(io, MNAME)
        else
            @fastprintdelim_unroll(io, false, NAME, I, J, MODE, PDES, QDES,
                VSET, SHMX, TRMX, VTMN, VTMX, VSMX, IMX, LINX, RMPCT, OWNER,
                SET1, SET2, VSREF, REMOT)
            fastprintln(io, MNAME)
        end
    end
    end_group(io, md, exporter, "FACTS Device Data", true)
    exporter.md_valid ||
        (md["facts_name_mapping"] = serialize_component_ids(facts_name_mapping))
end

# Total switched-shunt susceptance for BINIT: `admittance_setting` when the case was read in
# as solved, else the currently engaged blocks.
_switched_shunt_binit(solved, engaged::Vector{Int}, y_increase::Vector{Complex{Float64}}) =
    imag(_switched_admittance(solved, engaged, y_increase))

"""Build v35 switched shunt step data (S, N, B triplets padded to 8)."""
function _build_switched_shunt_steps_v35(
    shunt::PSY.SwitchedAdmittance,
    steps::Vector{Int},
    increases::Vector{Complex{Float64}},
    base_power::Float64,
)
    engaged = PSY.get_number_engaged(shunt)
    S_vals = []
    N_vals = []
    B_vals = []
    for (N, B) in zip(steps, increases)
        # Si is a whole-block status (0/1), not a step count; a partly engaged block can
        # only be expressed through BINIT. BINIT is written with the exact total (see
        # `_switched_shunt_binit` above), but it is NOT authoritative on reread for
        # discrete-control shunts at non-REF buses: PowerFlowFileParser's
        # `_binit_is_authoritative` only trusts BINIT for solved/REF/locked-control cases,
        # and otherwise reconstructs admittance from the N/B/S triplet — so a partially
        # engaged block round-trips as fully engaged (Si=1) and loses precision.
        push!(S_vals, get(engaged, length(S_vals) + 1, 1) != 0 ? 1 : 0)
        push!(N_vals, N)
        push!(B_vals, imag(B) * base_power)
    end
    while length(S_vals) < 8
        push!(S_vals, PSSE_DEFAULT)
        push!(N_vals, PSSE_DEFAULT)
        push!(B_vals, PSSE_DEFAULT)
    end
    return (
        [get(S_vals, i, PSSE_DEFAULT) for i in 1:8],
        [get(N_vals, i, PSSE_DEFAULT) for i in 1:8],
        [get(B_vals, i, PSSE_DEFAULT) for i in 1:8],
    )
end

"""Build v33 switched shunt step data (N, B pairs padded to 8)."""
function _build_switched_shunt_steps_v33(
    steps::Vector{Int},
    increases::Vector{Complex{Float64}},
    base_power::Float64,
)
    N_vals = []
    B_vals = []
    for (N, B) in zip(steps, increases)
        push!(N_vals, N)
        push!(B_vals, imag(B) * base_power)
    end
    while length(N_vals) < 8
        push!(N_vals, PSSE_DEFAULT)
        push!(B_vals, PSSE_DEFAULT)
    end
    return (
        [get(N_vals, i, PSSE_DEFAULT) for i in 1:8],
        [get(B_vals, i, PSSE_DEFAULT) for i in 1:8],
    )
end

# WRITTEN TO SPEC: PSS/E 33.3/35.4 POM 5.2.1 Switched Shunt Data
# VSWLO/VSWHI: the band the control mode selects — `voltage_limits` under the voltage modes,
# `reactive_power_range_limits` under the reactive and remote-admittance modes — and PSS/E's
# 1.0/1.0 default when the mode selects none. Mirrors the PowerFlowFileParser pairing.
const _PSSE_DEFAULT_SWITCHING_BAND = (min = 1.0, max = 1.0)
_switching_band_or_default(::Nothing) = _PSSE_DEFAULT_SWITCHING_BAND
_switching_band_or_default(band) = band
function _switched_admittance_band(shunt::PSY.SwitchedAdmittance)
    mode = PSY.get_control_mode(shunt)
    if mode == PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE ||
       mode == PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE
        return _switching_band_or_default(PSY.get_voltage_limits(shunt))
    end
    return _switching_band_or_default(PSY.get_reactive_power_range_limits(shunt))
end

function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Switched Shunt Data")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict

    check_supported_version(exporter)
    write_v35_header(io, exporter, "Switched Shunt Data")

    switched_shunts = get!(exporter.components_cache, "switched_shunts") do
        sort!(
            collect(PSY.get_components(PSY.SwitchedAdmittance, exporter.system));
            by = PSY.get_name,
        )
    end
    switched_shunt_name_mapping =
        get!(exporter.components_cache, "switched_shunt_name_mapping") do
            create_component_ids(
                convert_empty_stringvec(PSY.get_name.(switched_shunts)),
                PSY.get_number.(PSY.get_bus.(switched_shunts));
                singles_to_1 = true,
            )
        end

    bus_id_counters = Dict{Int, Int}()
    base_power = PSY.get_base_power(exporter.system, u"NU")

    for shunt in switched_shunts
        sienna_bus_number = PSY.get_number(PSY.get_bus(shunt))
        I = md["bus_number_mapping"][sienna_bus_number]

        if exporter.psse_version == :v35
            bus_id_counters[I] = get(bus_id_counters, I, 0) + 1
            ID = _psse_quote_string(string(bus_id_counters[I]))
        end

        MODSW = _psse_enum_code(
            PSY.get_control_mode(shunt),
            PSY.SwitchedAdmittanceControlMode.UNDEFINED,
        )
        ADJM = PSSE_DEFAULT
        STAT = PSY.get_available(shunt) ? 1 : 0
        switching_band = _switched_admittance_band(shunt)
        VSWHI = switching_band.max
        VSWLO = switching_band.min

        if exporter.psse_version == :v35
            SWREG = _psse_remote_bus_number(PSY.get_remote_regulated_bus(shunt))
            NREG = PSSE_DEFAULT
        else
            SWREM = _psse_remote_bus_number(PSY.get_remote_regulated_bus(shunt))
        end

        RMPCT = PSSE_DEFAULT
        RMIDNT = _psse_quote_string("")
        BINIT =
            _switched_shunt_binit(
                PSY.get_admittance_setting(shunt),
                PSY.get_number_engaged(shunt),
                PSY.get_Y_increase(shunt),
            ) * base_power

        steps = PSY.get_number_of_steps(shunt)
        increases = PSY.get_Y_increase(shunt)

        if exporter.psse_version == :v35
            S_vars, N_vars, B_vars =
                _build_switched_shunt_steps_v35(shunt, steps, increases, base_power)

            @fastprintdelim_unroll(io, true, I, ID, MODSW, ADJM, STAT,
                VSWHI, VSWLO, SWREG, NREG, RMPCT, RMIDNT, BINIT,
                S_vars[1], N_vars[1], B_vars[1], S_vars[2], N_vars[2], B_vars[2],
                S_vars[3], N_vars[3], B_vars[3], S_vars[4], N_vars[4], B_vars[4],
                S_vars[5], N_vars[5], B_vars[5], S_vars[6], N_vars[6], B_vars[6],
                S_vars[7], N_vars[7], B_vars[7], S_vars[8], N_vars[8], B_vars[8])
        else
            N_vars, B_vars =
                _build_switched_shunt_steps_v33(steps, increases, base_power)

            @fastprintdelim_unroll(io, true, I, MODSW, ADJM, STAT,
                VSWHI, VSWLO, SWREM, RMPCT, RMIDNT, BINIT,
                N_vars[1], B_vars[1], N_vars[2], B_vars[2], N_vars[3], B_vars[3],
                N_vars[4], B_vars[4], N_vars[5], B_vars[5], N_vars[6], B_vars[6],
                N_vars[7], B_vars[7], N_vars[8], B_vars[8])
        end
    end
    end_group(io, md, exporter, "Switched Shunt Data", true)
    exporter.md_valid ||
        (
            md["switched_shunt_name_mapping"] =
                serialize_component_ids(switched_shunt_name_mapping)
        )
end

# WRITTEN TO SPEC: PSS/E 33.3 POM 5.2.1 Q Record
function write_to_buffers!(
    exporter::PSSEExporter,
    ::Val{Symbol("Q Record")},
)
    io = exporter.raw_buffer
    md = exporter.md_dict
    check_supported_version(exporter)
    println(io, "Q")  # End of file
    exporter.md_valid || (md["record_groups"]["Q Record"] = true)
end

function _write_skip_group(
    io::IO,
    md::AbstractDict,
    exporter::PSSEExporter,
    this_section_name::String,
)
    check_supported_version(exporter)
    end_group(io, md, exporter, this_section_name, false)
    exporter.md_valid || (md["record_groups"][this_section_name] = false)
end

# If a writer for a given group is not defined, write that we are skipping it
function write_to_buffers!(exporter::PSSEExporter, ::Val{T}) where {T}
    io = exporter.raw_buffer
    md = exporter.md_dict
    group_name = string(T)
    @debug "Export for group $group_name not implemented, skipping it"
    _write_skip_group(io, md, exporter, group_name)
end

_step_to_string(::Nothing) = ""
_step_to_string(iterable_step::Union{Tuple, AbstractArray}) = "_" * join(iterable_step, "_")
_step_to_string(scalar_step::Any) = "_$scalar_step"

"Perform an export from the data contained in a `PSSEExporter` to the PSS/E file format."
function write_export(
    exporter::PSSEExporter,
    name::AbstractString;
    overwrite = false,
)
    original_name = name
    name = name * _step_to_string(exporter.step)
    # Construct paths
    export_subdir = joinpath(exporter.export_dir, name)
    dir_exists = isdir(export_subdir)
    (dir_exists && !overwrite) && throw(
        ArgumentError(
            "Target export directory $(abspath(export_subdir)) already exists; specify `overwrite = true` if it should be overwritten",
        ),
    )
    dir_exists || mkdir(export_subdir)
    @info "Exporting $name to $export_subdir"
    _warn_export_load_model(exporter)
    raw_path, md_path = get_psse_export_paths(export_subdir)

    # Build export files in buffers
    md = exporter.md_dict
    if !exporter.md_valid
        md["case_name"] = name

        md["export_settings"] = OrderedDict{String, Any}()
        export_settings = md["export_settings"]
        export_settings["psse_version"] = string(exporter.psse_version)
        export_settings["export_dir"] = exporter.export_dir
        export_settings["original_name"] = original_name
        export_settings["write_comments"] = exporter.write_comments
        export_settings["overwrite"] = exporter.overwrite
        export_settings["step"] = _step_to_string(exporter.step)
        export_settings["sources_as_generators"] = true
        export_settings["storages_as_generators"] = true

        md["record_groups"] = OrderedDict{String, Bool}()  # Keep track of which record groups we actually write to and which we skip

        # These mappings are accessed in e.g. _write_bus_data via the metadata
        md["area_mapping"] = _map_psse_container_names(
            sort!(
                collect(
                    convert_empty_stringvec(
                        PSY.get_name.(PSY.get_components(PSY.Area, exporter.system)),
                    ),
                )),
        )
        md["zone_mapping"] = _map_psse_container_names(
            sort!(
                collect(
                    convert_empty_stringvec(
                        PSY.get_name.(PSY.get_components(PSY.LoadZone, exporter.system)),
                    ),
                )),
        )
    end

    groups_to_process = update_version_group(exporter.psse_version)
    # Each of these corresponds to a group of records in the PSS/E spec
    for group_name in groups_to_process
        @debug "Writing export for group $group_name"
        write_to_buffers!(exporter, Val{Symbol(group_name)}())
    end

    skipped_groups = [k for (k, v) in md["record_groups"] if !v]
    !isempty(skipped_groups) && @warn "Skipped groups: $(join(skipped_groups, ", "))"

    if !exporter.md_valid
        @debug "Serializing PSS/E export metadata to in-memory buffer"
        take!(exporter.md_buffer)
        JSON.json(exporter.md_buffer, md; pretty = 4)
    end
    exporter.md_valid = true

    # Write files
    open(file -> write(file, take!(exporter.raw_buffer)), raw_path; truncate = true)
    open(file -> write(file, seekstart(exporter.md_buffer)), md_path; truncate = true)
    return
end

write_export(exporter::PSSEExporter; kwargs...) =
    write_export(
        exporter,
        exporter.name;
        merge(Dict(:overwrite => exporter.overwrite), kwargs)...,
    )

"Calculate the paths of the (raw, metadata) files that would be written by a certain call to `write_export`"
function get_psse_export_paths(
    export_subdir::AbstractString,
)
    name = last(splitdir(export_subdir))
    raw_path = joinpath(export_subdir, "$name.raw")
    metadata_path = joinpath(export_subdir, "$(name)$(PSSE_EXPORT_METADATA_EXTENSION)")
    return (raw_path, metadata_path)
end

# COMMON INTERFACE
make_power_flow_container(pfem::PSSEExportPowerFlow, sys::PSY.System; kwargs...) =
    PSSEExporter(
        sys,
        pfem.psse_version,
        pfem.export_dir;
        name = pfem.name,
        write_comments = pfem.write_comments,
        overwrite = pfem.overwrite,
        step = (0, 0),
    )

solve_power_flow!(exporter::PSSEExporter) = write_export(exporter)

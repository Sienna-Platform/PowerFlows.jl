# Fixtures and helpers called from more than one test_*.jl file. Under ParallelTestRunner
# each test file runs in its own worker, so anything shared across files must live here
# (included by includes.jl) rather than in the file that happens to use it first.

# --- area interchange (test_area_interchange_enrollment/_solve, test_jacobian,
# test_residual_condition_diagnostics) ---

function _find_tie(ties::Vector{PF.AreaTie}, fix::Int, tix::Int)
    return only(
        filter(
            tie ->
                (tie.from_bus_ix == fix && tie.to_bus_ix == tix) ||
                    (tie.from_bus_ix == tix && tie.to_bus_ix == fix),
            ties,
        ),
    )
end

function _set_slack!(sys, bus_name)
    bus = PSY.get_component(PSY.ACBus, sys, bus_name)
    PSY.set_bustype!(bus, PSY.ACBusTypes.SLACK)
    PSY.set_voltage_setpoint!(bus, 1.0)
    return
end

function _set_schedule!(sys, area_name::String, value::Float64)
    PSY.set_scheduled_net_interchange!(
        PSY.get_component(PSY.Area, sys, area_name),
        value * u"SU",
    )
    return
end

# Shared by the rule-9 (unenforceable-schedule) and happy-path tests. Area1 owns REF,
# never SLACK; Area2/Area3 can each
# optionally hold SLACK (Area3's Bus 9 has a small gen so it's PV-eligible). Schedules:
# pdes(Area1)=-0.5, pdes(Area2)=0.3, pdes(Area3)=0.2.
function _three_area_transfer_fixture(; slack_area3::Bool = true)
    sys = _make_three_area_system()
    bus9 = PSY.get_component(PSY.ACBus, sys, "Bus 9")
    gen9 = PSY.ThermalStandard(;
        name = "Bus9Gen",
        available = true,
        status = PSY.OperationalStates.ONLINE,
        bus = bus9,
        active_power_setpoint = 0.1,
        reactive_power_setpoint = 0.0,
        rating = 1.0,
        active_power_limits = (min = 0.0, max = 1.0),
        reactive_power_limits = (min = -1.0, max = 1.0),
        ramp_limits = nothing,
        operation_cost = PSY.ThermalGenerationCost(nothing),
        base_power = 100.0, input_basis = u"CU",
    )
    PSY.add_component!(sys, gen9)
    _set_slack!(sys, "Bus 6")
    slack_area3 && _set_slack!(sys, "Bus 9")
    _set_schedule!(sys, "Area1", -0.5)
    _set_schedule!(sys, "Area2", 0.3)
    _set_schedule!(sys, "Area3", 0.2)
    return sys
end

# A boundary-crossing 3W transformer winding whose star bus's Y-bus diagonal is polluted by
# BOTH a sibling winding of the same transformer and an unrelated extra line -- neither is a
# member of the boundary-crossing winding's own corridor. Tertiary winding disabled: not
# needed here.
function _make_3w_boundary_fixture()
    sys = System(100.0)
    area_a =
        PSY.Area(; name = "AreaA", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area_b =
        PSY.Area(; name = "AreaB", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, area_a)
    PSY.add_component!(sys, area_b)

    bus1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230)
    bus2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230)
    bus3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230)
    bus4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230)
    bus5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230)
    PSY.set_area!(bus1, area_a)
    PSY.set_area!(bus2, area_b)
    PSY.set_area!(bus3, area_a)
    PSY.set_area!(bus4, area_b)
    PSY.set_area!(bus5, area_a)

    _add_simple_source!(sys, bus1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, bus2, 0.1, 0.0)
    _add_simple_load!(sys, bus3, 5.0, 2.0)
    _add_simple_load!(sys, bus4, 5.0, 2.0)
    _add_simple_load!(sys, bus5, 2.0, 1.0)

    _add_simple_line!(sys, bus1, bus3)
    _add_simple_line!(sys, bus2, bus4)

    xfmr = _add_simple_transformer_3w!(sys, bus3, bus4, bus3, 99)
    star_bus = PSY.get_star_bus(xfmr)
    PSY.set_area!(star_bus, area_a)
    _add_simple_line!(sys, star_bus, bus5)

    PSY.set_bustype!(bus2, ACBusTypes.SLACK)
    return sys
end

# --- jacobian (test_jacobian, test_rectangular_ci_jacobian, test_mixed_cpb_power_flow,
# test_rectangular_ci_power_flow) ---

"""Set the LCC firing-angle start values of `data`. The System stores no firing angles, so
the data starts at the middle of each limit band."""
function _set_lcc_start_angles!(
    data::PF.PowerFlowData;
    rectifier::Float64,
    inverter::Float64,
)
    data.lcc.rectifier.thyristor_angle .= rectifier
    data.lcc.inverter.thyristor_angle .= inverter
    return
end

function verify_jacobian(
    sys::PSY.System;
    pf::PF.ACPowerFlow = PF.ACPowerFlow{NewtonRaphsonACPowerFlow}(;
        correct_bustypes = true,
    ),
    label::String = "",
    perturbation::Float64 = 0.02,
    seed::Int = 42,
    configure! = identity,
)
    data = PF.PowerFlowData(pf, sys)
    configure!(data)
    time_step = 1
    residual = PF.ACPowerFlowResidual(data, time_step)
    J = PF.ACPowerFlowJacobian(data, residual, time_step)
    x0 = PF.calculate_x0(data, time_step)
    # Verify away from the flat-start state. At flat start θ=0 for every bus,
    # which silently zeroes all `sin(Δθ)` cross-terms — a sign flip in the
    # symbolic Jacobian for those entries would not be detected. A small
    # deterministic perturbation breaks the symmetry.
    if perturbation > 0
        Random.seed!(seed)
        x0 .+= perturbation .* randn(length(x0))
    end
    residual(data, x0, time_step)
    J(data, time_step)
    verify_jacobian_asymptotic(
        residual, data, deepcopy(J.Jv), x0, time_step; label = label,
    )
end

# Two-swing island: buses 1 and 2 are both REF in one island, bus 3 is a PQ load. The
# second swing has a nonzero fixed angle so the check exercises real off-diagonal ∂P/∂θ terms.
function _two_swing_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.06)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.REF, 230, 1.05)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_load!(sys, b3, 40, 15)
    _add_simple_line!(sys, b1, b3, 5e-3, 5e-3, 1e-3)
    _add_simple_line!(sys, b2, b3, 5e-3, 5e-3, 1e-3)
    return sys
end

# --- LCC discrete control (test_lcc_discrete_control, test_discrete_control) ---

"""Parse the bundled two-LCC fixture and add enrollable controlled devices: a stepping
switched shunt and a shunt FACTS device at bus 101 (PQ, 230 kV, largest load). The fixture
has no transformers, so no tap device is enrolled. `p_set_mw` overrides both LCC transfer
setpoints (0.0 exercises the i_dc = 0 tap-pinning branch).

Every branch carries x = 1e-4 pu against a much larger r, so bus 101 is electrically bolted to
the REF bus and the network is resistance-dominated — a reactive move there shifts angle far
more than magnitude. Device ratings and setpoints are therefore sized past anything realistic,
so the devices keep authority over the regulated bus,
and their setpoints sit above the reachable voltage so the continuation keeps driving them."""
function build_lcc_control_system(; p_set_mw::Union{Nothing, Float64} = nothing)
    raw = joinpath(TEST_DATA_DIR, "case5_2_lcc.raw")
    sys = system_from_openapi(PFP.PowerModelsData(raw); runchecks = false)
    bus101 = get_bus(sys, 101)
    add_component!(
        sys,
        SwitchedAdmittance(; name = "ctrl_shunt_101", available = true,
            bus = bus101, number_engaged = [0], number_of_steps = [8],
            Y_increase = [0.0 + 0.5im], voltage_limits = (min = 1.05, max = 1.08),
            control_mode = PSY.SwitchedAdmittanceControlMode.DISCRETE_VOLTAGE,
        ),
    )
    PSY.set_voltage_setpoint!(bus101, 1.06)
    add_component!(
        sys,
        FACTSControlDevice(;
            name = "ctrl_facts_101",
            available = true,
            bus = bus101,
            control_mode = PSY.FACTSOperationModes.NML,
            max_shunt_current = 1000.0,
            max_reactive_power = 9999.0,
            shunt_control_type = PSY.FACTSShuntControlType.STATCOM,
            input_basis = u"CU",
        ),
    )
    if p_set_mw !== nothing
        for l in get_components(TwoTerminalLCCLine, sys)
            set_power_transfer_setpoint!(l, p_set_mw * u"MW")
        end
    end
    return sys
end

# --- Mixed CPB polar parity (test_mixed_cpb_polar_parity, test_mixed_cpb_power_flow) ---

const MIXED_PARITY_ATOL = 1e-7
# ACTIVSg2000: zero-injection buses with G_ii ≈ 0 make the MCPB Jacobian more
# ill-conditioned than the small synthetic systems. The imag-first column
# ordering + KLU partial pivoting keep it solvable, but the converged-state
# round-off floor is looser than 1e-7; 1e-5 still pins formulation parity.
const MIXED_PARITY_ATOL_2K = 1e-5

_mixed_pf_settings() = SolutionParameters(; validate_voltage_magnitudes = false)

"""
Solve `pf` on `sys` and return the results of `solve_power_flow`, or `missing` when the solve
does not converge. With an outputs artifact directory, the solve starts from the operating
point the artifact holds (`load_outputs!`); with `nothing`, from the `System`.
"""
_solve_power_flow_from(pf, sys::PSY.System, ::Nothing) = solve_power_flow(pf, sys)

function _solve_power_flow_from(pf, sys::PSY.System, outputs::AbstractString)
    data = PowerFlowData(pf, sys)
    load_outputs!(data, outputs, sys)
    if !solve_power_flow!(data)
        return missing
    end
    return write_results(pf, sys, data, 1, PF.FlowReporting.ARC_FLOWS)
end

# Assert MCPB matches polar (and, when requested, rectangular CI) on the four
# reported bus quantities, for an arbitrary AC solver. Mirrors
# `_rect_polar_parity`, parametrized over `solver` so the same fixture matrix
# validates Newton-Raphson and Trust-Region against the MCPB Jacobian.
# `outputs`, an outputs artifact directory of the case, gives every solve its start.
function _mixed_polar_parity(
    sys_p::PSY.System,
    sys_h::PSY.System;
    sys_r::Union{Nothing, PSY.System} = nothing,
    pf_kwargs::NamedTuple = NamedTuple(),
    atol::Float64 = MIXED_PARITY_ATOL,
    solver = NewtonRaphsonACPowerFlow,
    outputs::Union{Nothing, AbstractString} = nothing,
)
    pf_p = ACPowerFlow{solver}(; pf_kwargs...)
    pf_h = ACMixedPowerFlow{solver}(;
        pf_kwargs...,
        solution_parameters = _mixed_pf_settings(),
    )
    res_p = _solve_power_flow_from(pf_p, sys_p, outputs)
    res_h = _solve_power_flow_from(pf_h, sys_h, outputs)
    @test res_p !== missing
    @test res_h !== missing
    bus_p = res_p["bus_results"]
    bus_h = res_h["bus_results"]
    @test maximum(abs.(bus_p.Vm .- bus_h.Vm)) < atol
    @test maximum(abs.(bus_p.θ .- bus_h.θ)) < atol
    # P_gen / Q_gen parity catches slack-recovery and Q-writeback bugs that
    # Vm/θ parity alone cannot — the internal residual math can converge to the
    # correct voltages while the reported generator outputs disagree.
    # P_gen/Q_gen are in MW/MVAr: two solves converged to tol (pu) differ by up to tol·base.
    atol_mw = atol * PSY.get_base_power(sys_p)
    @test maximum(abs.(bus_p.P_gen .- bus_h.P_gen)) < atol_mw
    @test maximum(abs.(bus_p.Q_gen .- bus_h.Q_gen)) < atol_mw
    if sys_r !== nothing
        pf_r = ACRectangularPowerFlow{solver}(;
            pf_kwargs...,
            solution_parameters = _mixed_pf_settings(),
        )
        res_r = _solve_power_flow_from(pf_r, sys_r, outputs)
        @test res_r !== missing
        bus_r = res_r["bus_results"]
        @test maximum(abs.(bus_r.Vm .- bus_h.Vm)) < atol
        @test maximum(abs.(bus_r.θ .- bus_h.θ)) < atol
        @test maximum(abs.(bus_r.P_gen .- bus_h.P_gen)) < atol_mw
        @test maximum(abs.(bus_r.Q_gen .- bus_h.Q_gen)) < atol_mw
    end
    return
end

# Multi-period analogue of `_mixed_polar_parity`: solve both formulations in
# place and assert full per-time-step state-array parity. Exercises the minimal
# per-step `improve_x0` / per-ts offsets & caches (`time_step` threaded
# correctly). This checks per-step correctness, not warm-start efficiency.
function _mixed_polar_parity_data(
    pf_p::ACPowerFlow,
    pf_h::PF.ACMixedPowerFlow,
    sys_p::PSY.System,
    sys_h::PSY.System;
    atol::Float64 = MIXED_PARITY_ATOL,
)
    data_p = PowerFlowData(pf_p, sys_p)
    data_h = PowerFlowData(pf_h, sys_h)
    @test PowerFlows.solve_power_flow!(data_p)
    @test PowerFlows.solve_power_flow!(data_h)
    n_ts = size(data_p.bus_magnitude, 2)
    for ts in 1:n_ts
        @test maximum(
            abs.(data_p.bus_magnitude[:, ts] - data_h.bus_magnitude[:, ts]),
        ) < atol
        @test maximum(
            abs.(data_p.bus_angles[:, ts] - data_h.bus_angles[:, ts]),
        ) < atol
        @test maximum(
            abs.(
                data_p.bus_active_power_injections[:, ts] -
                data_h.bus_active_power_injections[:, ts]
            ),
        ) < atol
        @test maximum(
            abs.(
                data_p.bus_reactive_power_injections[:, ts] -
                data_h.bus_reactive_power_injections[:, ts]
            ),
        ) < atol
    end
    return
end

function _two_swing_mixed_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.06)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.REF, 230, 1.05)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_load!(sys, b3, 40, 15)
    _add_simple_line!(sys, b1, b3, 5e-3, 5e-3, 1e-3)
    _add_simple_line!(sys, b2, b3, 5e-3, 5e-3, 1e-3)
    return sys
end

# --- Rectangular CI polar parity (test_rectangular_ci_polar_parity, test_mixed_cpb_polar_parity,
# test_mixed_cpb_jacobian, test_mixed_cpb_residual) ---

const RECT_PARITY_ATOL = 1e-7

_rect_parity_settings() = SolutionParameters(; validate_voltage_magnitudes = false)

function _rect_polar_parity(
    sys_p::PSY.System,
    sys_r::PSY.System;
    pf_kwargs::NamedTuple = NamedTuple(),
    pf_r_extra_settings::AbstractDict = Dict{Symbol, Any}(),
    atol::Float64 = RECT_PARITY_ATOL,
)
    pf_p = ACPowerFlow{NewtonRaphsonACPowerFlow}(; pf_kwargs...)
    pf_r = ACRectangularPowerFlow{NewtonRaphsonACPowerFlow}(;
        pf_kwargs...,
        solution_parameters = PF._override(_rect_parity_settings(), pf_r_extra_settings),
    )
    res_p = solve_power_flow(pf_p, sys_p)
    res_r = solve_power_flow(pf_r, sys_r)
    @test res_p !== missing
    @test res_r !== missing
    bus_p = res_p["bus_results"]
    bus_r = res_r["bus_results"]
    @test maximum(abs.(bus_p.Vm - bus_r.Vm)) < atol
    @test maximum(abs.(bus_p.θ - bus_r.θ)) < atol
    # P_gen / Q_gen parity catches slack-recovery and Q-writeback bugs that
    # Vm/θ parity alone cannot — the internal residual math can converge to the
    # correct voltages while the reported generator outputs disagree (e.g., if
    # the subnetwork slack is over-attributed to REF instead of distributed
    # across participating buses).
    atol_mw = atol * PSY.get_base_power(sys_p)
    @test maximum(abs.(bus_p.P_gen - bus_r.P_gen)) < atol_mw
    @test maximum(abs.(bus_p.Q_gen - bus_r.Q_gen)) < atol_mw
    return
end

# Multi-period analogue of `_rect_polar_parity`: solve both formulations in
# place and assert full state-array parity.
function _rect_polar_parity_data(
    pf_p::ACPowerFlow,
    pf_r::ACRectangularPowerFlow,
    sys_p::PSY.System,
    sys_r::PSY.System,
)
    data_p = PowerFlowData(pf_p, sys_p)
    data_r = PowerFlowData(pf_r, sys_r)
    @test PowerFlows.solve_power_flow!(data_p)
    @test PowerFlows.solve_power_flow!(data_r)
    @test maximum(abs.(data_p.bus_magnitude - data_r.bus_magnitude)) < RECT_PARITY_ATOL
    @test maximum(abs.(data_p.bus_angles - data_r.bus_angles)) < RECT_PARITY_ATOL
    @test maximum(
        abs.(data_p.bus_active_power_injections -
             data_r.bus_active_power_injections),
    ) < RECT_PARITY_ATOL
    @test maximum(
        abs.(data_p.bus_reactive_power_injections -
             data_r.bus_reactive_power_injections),
    ) < RECT_PARITY_ATOL
    return
end

function _build_zip_2bus_system(;
    power_pq::Tuple{Float64, Float64} = (0.0, 0.0),
    current_pq::Tuple{Float64, Float64} = (0.0, 0.0),
    impedance_pq::Tuple{Float64, Float64} = (0.0, 0.0),
    zip_on_ref::Bool = false,
)
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.1)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.1)
    _add_simple_line!(sys, b1, b2, 5e-3, 5e-3, 1e-3)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    zip_bus = zip_on_ref ? b1 : b2
    _add_simple_zip_load!(
        sys,
        zip_bus;
        constant_power_active_power = power_pq[1],
        constant_power_reactive_power = power_pq[2],
        constant_current_active_power = current_pq[1],
        constant_current_reactive_power = current_pq[2],
        constant_impedance_active_power = impedance_pq[1],
        constant_impedance_reactive_power = impedance_pq[2],
    )
    return sys
end

# --- Rectangular CI power flow (test_rectangular_ci_power_flow, test_rectangular_ci_jacobian) ---

function _rect_pf_settings()
    return SolutionParameters(; validate_voltage_magnitudes = false)
end

function _rect_two_swing_system()
    sys = System(100.0)
    b1 = _add_simple_bus!(sys, 1, PSY.ACBusTypes.REF, 230, 1.06)
    b2 = _add_simple_bus!(sys, 2, PSY.ACBusTypes.REF, 230, 1.05)
    b3 = _add_simple_bus!(sys, 3, PSY.ACBusTypes.PQ, 230, 1.0)
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_source!(sys, b2, 0.0, 0.0)
    _add_simple_load!(sys, b3, 40, 15)
    _add_simple_line!(sys, b1, b3, 5e-3, 5e-3, 1e-3)
    _add_simple_line!(sys, b2, b3, 5e-3, 5e-3, 1e-3)
    return sys
end

# --- VSC (test_vsc_power_flow, test_area_interchange_solve, test_nr_cache_reuse) ---

# Build c_sys5 and add one point-to-point VSC line: the `from` converter controls DC voltage
# (DC slack), the `to` converter controls (P, Q). This is the physically well-posed config: one
# terminal fixes V_dc, the other sets power.
# `g` is the DC-line conductance in S and `rated_dc_voltage` the DC voltage base in kV.
function _build_vsc_system(; g = 1 / 32.0, rated_dc_voltage = 400.0)
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys5"; add_forecasts = false))
    buses = sort!(collect(PSY.get_components(PSY.ACBus, sys)); by = PSY.get_number)
    from_bus = buses[1]
    to_bus = buses[4]
    arc = _get_or_make_arc(sys, from_bus, to_bus)
    vsc = PSY.TwoTerminalVSCLine(;
        reactive_power_setpoint_from = 0.0,
        reactive_power_setpoint_to = 0.0,
        name = "vsc_test",
        available = true,
        arc = arc,
        rating = 1.0,
        g = g,
        # from converter: DC-voltage control (DC slack), no AC-voltage control
        dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_voltage_setpoint_from = 1.0,
        rated_dc_voltage = rated_dc_voltage,
        power_factor_setpoint_from = 1.0,
        # to converter: power control (P, Q)
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        dc_power_setpoint_to = 0.5,
        power_factor_setpoint_to = 1.0, input_basis = u"CU",
    )
    PSY.add_component!(sys, vsc)
    return sys
end

# Regression: the polar VSC Jacobian must be bus-type aware. Column `2ix-1` is the |V_ac| state
# only for PQ buses; for PV it is Q_gen and for REF it is P_gen (see state_indexing_helpers.jl).
# A lossy converter whose AC terminal is a PV (or REF) bus has a nonzero ∂KCL/∂|V_ac| loss term —
# writing it into column `2ix-1` (which is not |V_ac| there) corrupts the Jacobian. |V_ac| is fixed
# at PV/REF buses, so that derivative must not enter the Jacobian at all.
# `g` is the DC-line conductance in S and `rated_dc_voltage` the DC voltage base in kV.
function _vsc_system_pv_terminal(; g = 1 / 36.0, rated_dc_voltage = 400.0)
    sys = deepcopy(PSB.build_system(PSB.PSITestSystems, "c_sys14"; add_forecasts = false))
    pick(t) = first(
        sort!(
            collect(PSY.get_components(b -> PSY.get_bustype(b) == t, PSY.ACBus, sys));
            by = PSY.get_number,
        ),
    )
    from_bus = pick(PSY.ACBusTypes.PQ)        # DC-voltage slack converter on a PQ bus
    to_bus = pick(PSY.ACBusTypes.PV)          # lossy power-control converter on a PV bus
    arc = _get_or_make_arc(sys, from_bus, to_bus)
    vsc = PSY.TwoTerminalVSCLine(;
        name = "vsc_pv",
        available = true,
        arc = arc,
        rating = 2.0,
        g = g,
        dc_control_from = PSY.VSCDCControlModes.DC_VOLTAGE,
        ac_control_from = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_from = 1.0,
        dc_voltage_setpoint_from = 1.03,
        rated_dc_voltage = rated_dc_voltage,
        reactive_power_setpoint_from = 0.0,
        dc_control_to = PSY.VSCDCControlModes.DC_POWER,
        ac_control_to = PSY.VSCACControlModes.AC_REACTIVE_POWER,
        power_factor_setpoint_to = 1.0,
        dc_power_setpoint_to = 0.35,
        reactive_power_setpoint_to = 0.05,
        converter_loss_to = PSY.LossCurve(
            PSY.QuadraticCurve(0.01, 0.02, 0.005),
            PSY.NaturalUnit(),
        ), input_basis = u"CU",
    )
    PSY.add_component!(sys, vsc)
    return sys
end

# Strong Bus1-Bus2 tie (Area2) + deliberately weak, high-reactance Bus1-Bus3 tie (Area3).
# Built from primitives, not c_sys14: c_sys14's transfer-capability nose is a
# voltage-collapse bifurcation that makes Newton iterates nondeterministic near
# infeasibility; this weak tie is far enough from feasible to fail deterministically.
function _weak_tie_three_area_fixture(; x_weak::Float64 = 2.0, pdes2::Float64 = 0.1,
    pdes3::Float64 = 2.0)
    sys = System(100.0)
    area1 = PSY.Area(; name = "Area1", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area2 = PSY.Area(; name = "Area2", scheduled_net_interchange = 0.0, input_basis = u"CU")
    area3 = PSY.Area(; name = "Area3", scheduled_net_interchange = 0.0, input_basis = u"CU")
    PSY.add_component!(sys, area1)
    PSY.add_component!(sys, area2)
    PSY.add_component!(sys, area3)

    bus1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230)
    bus2 = _add_simple_bus!(sys, 2, ACBusTypes.PV, 230)
    bus3 = _add_simple_bus!(sys, 3, ACBusTypes.PV, 230)
    PSY.set_area!(bus1, area1)
    PSY.set_area!(bus2, area2)
    PSY.set_area!(bus3, area3)

    _add_simple_source!(sys, bus1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, bus2, 0.1, 0.0)
    _add_simple_thermal_standard!(sys, bus3, 0.1, 0.0)
    _add_simple_load!(sys, bus1, 0.05, 0.02)

    _add_simple_line!(sys, bus1, bus2, 1e-3, 1e-3)      # strong: Area2's tie
    _add_simple_line!(sys, bus1, bus3, 0.02, x_weak)    # weak: Area3's tie

    PSY.set_bustype!(bus2, ACBusTypes.SLACK)
    PSY.set_bustype!(bus3, ACBusTypes.SLACK)

    _set_schedule!(sys, "Area1", -(pdes2 + pdes3))
    _set_schedule!(sys, "Area2", pdes2)
    _set_schedule!(sys, "Area3", pdes3)
    return sys
end

function _make_two_island_system()
    sys = System(100.0)

    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.05)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.PQ, 230, 1.0)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230, 1.0)

    b4 = _add_simple_bus!(sys, 4, ACBusTypes.REF, 230, 1.02)
    b5 = _add_simple_bus!(sys, 5, ACBusTypes.PQ, 230, 1.0)
    b6 = _add_simple_bus!(sys, 6, ACBusTypes.PQ, 230, 1.0)

    _add_simple_source!(sys, b1, 0.5, 0.1)
    _add_simple_source!(sys, b4, 0.4, 0.08)

    _add_simple_load!(sys, b2, 0.25, 0.05)
    _add_simple_load!(sys, b3, 0.2, 0.04)
    _add_simple_load!(sys, b5, 0.2, 0.04)
    _add_simple_load!(sys, b6, 0.15, 0.03)

    _add_simple_line!(sys, b1, b2, 0.01, 0.05, 0.02)
    _add_simple_line!(sys, b2, b3, 0.015, 0.08, 0.01)
    _add_simple_line!(sys, b1, b3, 0.012, 0.06, 0.015)

    _add_simple_line!(sys, b4, b5, 0.01, 0.05, 0.02)
    _add_simple_line!(sys, b5, b6, 0.015, 0.08, 0.01)
    _add_simple_line!(sys, b4, b6, 0.012, 0.06, 0.015)
    return sys
end

# --- plain flat start (test_rectangular_ci_power_flow) ---

"Set PQ magnitudes to 1.0 and every bus angle to the REF angle. Return the REF bus index."
function flat_start!(data)
    ref = findfirst(==(PSY.ACBusTypes.REF), data.bus_type[:, 1])
    for i in axes(data.bus_type, 1)
        data.bus_type[i, 1] == PSY.ACBusTypes.PQ && (data.bus_magnitude[i, 1] = 1.0)
        data.bus_angles[i, 1] = data.bus_angles[ref, 1]
    end
    return ref
end

"Copy the solved state of `solved` into `data`. Both hold the same system."
function _load_solved_state!(data, solved)
    copyto!(data.bus_type, solved.bus_type)
    copyto!(data.bus_magnitude, solved.bus_magnitude)
    copyto!(data.bus_angles, solved.bus_angles)
    copyto!(data.bus_active_power_injections, solved.bus_active_power_injections)
    copyto!(data.bus_reactive_power_injections, solved.bus_reactive_power_injections)
    copyto!(data.lcc.rectifier.tap, solved.lcc.rectifier.tap)
    copyto!(data.lcc.inverter.tap, solved.lcc.inverter.tap)
    copyto!(data.lcc.rectifier.thyristor_angle, solved.lcc.rectifier.thyristor_angle)
    copyto!(data.lcc.inverter.thyristor_angle, solved.lcc.inverter.thyristor_angle)
    return
end

# --- POM-style voltage artifact (test_outputs_load, test_outputs_load_pom) ---

# Julia axes (horizon, ACBus, execution), with the POM entries `VoltageAngle` and
# `VoltageMagnitude` in `variables`.
const _POM_EXECUTIONS = 2
const _POM_HORIZON = 3

# Each entry: (k, entry type, quantity kind, unit system, natural units, container).
const _POM_VOLTAGE_ENTRIES = (
    (0, "VoltageAngle", "Angle", IS.NU, "rad", "variables"),
    (100, "VoltageMagnitude", "Voltage", IS.CU, "", "variables"),
)

# Value of dataset number `k` for the bus at sorted position `i`; independent of write order.
_pom_value(k, e, t, i) = k + 0.01e + 0.001t + 1e-4i

# With several `subsets`, the sorted buses split into one block per subset, each on its own
# ACBus axis, and each entry has one dataset per block. The artifact holds no row for the buses
# named in `skip`, and NaN in every value of the buses named in `nan`.
function _write_pom_voltage_artifact(
    dir,
    sys;
    entries = _POM_VOLTAGE_ENTRIES,
    subsets = ("",),
    skip = (),
    nan = (),
)
    names = sort!([
        PSY.get_name(b) for
        b in PSY.get_components(PSY.ACBus, sys) if !(PSY.get_name(b) in skip)
    ])
    (ids, _) = IS.resolve_ids_and_names(sys, PSY.ACBus, names)
    blocks = collect(
        Iterators.partition(eachindex(names), cld(length(names), length(subsets))),
    )
    bus_axes = [
        IS.ComponentAxis([IS.ComponentAxisColumn("ACBus")], length(block), subset)
        for (subset, block) in zip(subsets, blocks)
    ]
    exec_axis = IS.ExecutionAxis(Dates.DateTime(2024, 1, 1), Dates.Day(1), _POM_EXECUTIONS)
    horizon_axis = IS.HorizonAxis(Dates.Hour(1), _POM_HORIZON)
    datasets = [
        # Descriptor axes are in file order, the reverse of the Julia order.
        IS.dataset_descriptor("$(entry)__$(IS.axis_name(bus_axis))", entry,
            IS.OutputAxis[exec_axis, bus_axis, horizon_axis];
            quantity_kind = kind, unit_system = unit_system, natural_units = natural,
            annotations = Dict("container" => container))
        for (_, entry, kind, unit_system, natural, container) in entries
        for bus_axis in bus_axes
    ]

    uuid = string(PSY.get_system_uuid(sys))
    bundle = IS.system_bundle_dirname(uuid)
    model = IS.OutputsModel(;
        name = "decision_model",
        model_type = "decision",
        source_data_uuid = uuid,
        supports_realized_values_post_calculation = false,
        settings = Dict{String, Any}(
            "base_power" => PSY.get_base_power(sys, u"NU"),
            "network_resolution" => "nodal",
        ),
        axes = IS.OutputAxis[exec_axis, horizon_axis, bus_axes...],
        datasets = datasets,
        tables = IS.OutputTable[],
    )
    doc = IS.OutputsDocument(
        "single",
        IS.ProducerInfo("POM", "test", "julia $(VERSION)"),
        Dict(uuid => bundle),
        [model],
    )
    axis_data = Dict(
        ("decision_model", IS.axis_name(bus_axis)) => IS.AxisData(
            reshape(Vector{Int64}(ids[block]), 1, :),
            reshape(names[block], 1, :),
        ) for (bus_axis, block) in zip(bus_axes, blocks)
    )
    writer = IS.open_outputs_writer(dir, doc; axis_data = axis_data,
        check = PowerOutputSchemas.check_power_convention)
    try
        for (k, entry, _, _, _, _) in entries, (bus_axis, block) in zip(bus_axes, blocks),
            e in 1:_POM_EXECUTIONS

            slice = [_pom_value(k, e, t, i) for t in 1:_POM_HORIZON, i in block]
            slice[:, [names[i] in nan for i in block]] .= NaN
            IS.write_execution!(writer, "decision_model",
                "$(entry)__$(IS.axis_name(bus_axis))", slice, e)
        end
        PSY.to_file(sys, joinpath(dir, bundle))
        IS.finalize!(writer; status = IS.Simulation.RunStatus.SUCCESSFULLY_FINALIZED)
    catch
        IS.abort!(writer)
        rethrow()
    end
    return (dir, names)
end

# --- outputs round trip (test_outputs_load, test_outputs_solver_roundtrip) ---

_injection_arrays(data) =
    (PF.get_bus_active_power_injections(data), PF.get_bus_reactive_power_injections(data))

# --- PowerFlowFileParser artifacts (test_outputs_load_pffp, test_outputs_roundtrip_pffp) ---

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

function _engine_fixture(; facts_bus = 14, shunt_bus = 9)
    sys = _make_ieee14_scaled_load_system(1.4)
    _add_facts_shunt!(sys, facts_bus)
    sa = _add_switched_shunt!(sys, shunt_bus; voltage_setpoint = 1.03, deadband = 0.0)
    PSY.set_control_mode!(sa, PSY.SwitchedAdmittanceControlMode.CONTINUOUS_VOLTAGE)
    return sys
end

function _engine_pf(; solver = PF.NewtonRaphsonACPowerFlow, kwargs...)
    return PF.ACPolarPowerFlow{solver}(;
        device_control = PF.ContinuousControl(),
        solution_parameters = PF.SolutionParameters(; kwargs...),
    )
end

"""Add a controlled transformer circuit `name` from bus `from` to bus `to`. `control` holds the
control objective and the limit fields that go with it."""
function _add_controlled_tie!(
    sys, name::String, from, to, control; metered_end::String = "from",
)
    tx = TwoWindingTransformer(;
        name = name,
        circuit = TransformerCircuit(;
            available = true,
            arc = _get_or_make_arc(sys, from, to),
            r = 0.01,
            x = 0.10,
            tap = 1.02,
            alpha = 0.03,
            rating = 1.0,
            base_power = 100.0,
            tap_ratio_limits = (min = 0.8, max = 1.2),
            phase_angle_limits = (min = -pi / 4, max = pi / 4),
            control...,
            input_basis = u"CU",
        ), input_basis = u"CU",
    )
    add_component!(sys, tx)
    PSY.get_ext(tx)["metered_end"] = metered_end
    return tx
end

const _TIE_FLOW_TAP = (
    control_objective = PSY.TransformerControlObjective.REACTIVE_POWER_FLOW,
    controlled_reactive_power_flow_limits = (min = 0.10, max = 0.12),
)
const _TIE_PHASE_SHIFTER = (
    control_objective = PSY.TransformerControlObjective.ACTIVE_POWER_FLOW,
    controlled_active_power_flow_limits = (min = 0.30, max = 0.32),
)
_tie_voltage_tap(bus) = (
    control_objective = PSY.TransformerControlObjective.VOLTAGE,
    regulated_bus = bus,
    controlled_voltage_limits = (min = 1.0, max = 1.002),
)

"""Two areas: REF 1 and load bus 4 in AreaA, SLACK 2 and load bus 3 in AreaB. Line ties join 1-2
and 1-3. `add_ties!(sys, bus4, bus3)` adds the controlled ties. Only AreaB is controlled, or both
AreaB and AreaC (which then owns bus 4 and SLACK bus 5) with `three_areas`."""
function _controlled_area_tie_system(
    add_ties!; pdes_b::Float64 = -0.2, three_areas::Bool = false,
)
    sys = System(100.0)
    areas = Dict(
        name => PSY.Area(;
            name = name, scheduled_net_interchange = pdes, input_basis = u"CU",
        ) for (name, pdes) in (("AreaA", nothing), ("AreaB", pdes_b), ("AreaC", 0.1))
    )
    foreach(name -> add_component!(sys, areas[name]), ("AreaA", "AreaB", "AreaC"))
    b1 = _add_simple_bus!(sys, 1, ACBusTypes.REF, 230, 1.02)
    b2 = _add_simple_bus!(sys, 2, ACBusTypes.SLACK, 230, 1.01)
    b3 = _add_simple_bus!(sys, 3, ACBusTypes.PQ, 230)
    b4 = _add_simple_bus!(sys, 4, ACBusTypes.PQ, 230)
    for (bus, name) in ((b1, "AreaA"), (b2, "AreaB"), (b3, "AreaB"), (b4, "AreaA"))
        PSY.set_area!(bus, areas[name])
    end
    _add_simple_source!(sys, b1, 0.0, 0.0)
    _add_simple_thermal_standard!(sys, b2, 0.3, 0.0)
    _add_mp_load!(sys, b3, 0.6, 0.15)
    _add_mp_load!(sys, b4, 0.3, 0.05)
    for (from, to) in ((b1, b2), (b1, b3), (b1, b4), (b2, b3))
        _add_simple_line!(sys, from, to, 1e-2, 6e-2, 0.0)
    end
    if three_areas
        b5 = _add_simple_bus!(sys, 5, ACBusTypes.SLACK, 230, 1.01)
        PSY.set_area!(b4, areas["AreaC"])
        PSY.set_area!(b5, areas["AreaC"])
        _add_simple_thermal_standard!(sys, b5, 0.3, 0.0)
        _add_simple_line!(sys, b4, b5, 1e-2, 6e-2, 0.0)
    end
    add_ties!(sys, b4, b3)
    return sys
end

function _controlled_area_tie_pf(; mode = PF.ContinuousControl(), kwargs...)
    return ACPolarPowerFlow(;
        net_interchange_control = true, device_control = mode, kwargs...)
end

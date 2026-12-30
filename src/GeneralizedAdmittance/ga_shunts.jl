struct GAConverterTerms
    p_lcc::Vector{Float64}
    q_lcc::Vector{Float64}
    p_c::Vector{Float64}
    q_c::Vector{Float64}
end

GAConverterTerms(n::Int) = GAConverterTerms(zeros(n), zeros(n), zeros(n), zeros(n))

struct GANodalPower
    sP::Vector{ComplexF64}
    sI::Vector{ComplexF64}
    sZ::Vector{ComplexF64}
    # The loads in `sP` and `sI`, which `cut` reduces at a low voltage as in the residual.
    load_P::Vector{ComplexF64}
    load_I::Vector{ComplexF64}
    cut::LoadCut
end

# Only the real part of s is read at v-buses; their reactive power is extracted (eq. 24).
function GANodalPower(data::ACPowerFlowData, part::GAPartition, conv::GAConverterTerms,
    time_step::Int)
    t = time_step
    sP = ComplexF64[
        complex(
            get_bus_active_power_withdrawals(data)[ix, t] -
            get_bus_active_power_injections(data)[ix, t] -
            get_bus_total_hvdc_power(data, ix, t) + conv.p_lcc[ix] - conv.p_c[ix],
            get_bus_reactive_power_withdrawals(data)[ix, t] -
            get_bus_reactive_power_injections(data)[ix, t] + conv.q_lcc[ix] -
            conv.q_c[ix],
        ) for ix in part.l_ix
    ]
    sI = ComplexF64[
        complex(
            get_bus_active_power_constant_current_withdrawals(data)[ix, t],
            get_bus_reactive_power_constant_current_withdrawals(data)[ix, t],
        ) for ix in part.l_ix
    ]
    sZ = ComplexF64[
        complex(
            get_bus_active_power_constant_impedance_withdrawals(data)[ix, t],
            get_bus_reactive_power_constant_impedance_withdrawals(data)[ix, t],
        ) for ix in part.l_ix
    ]
    load_P = ComplexF64[
        complex(
            get_bus_active_power_withdrawals(data)[ix, t],
            get_bus_reactive_power_withdrawals(data)[ix, t],
        ) for ix in part.l_ix
    ]
    load_I = copy(sI)
    _ga_add_held_devices!(sI, sZ, data, part, t)
    return GANodalPower(sP, sI, sZ, load_P, load_I, data.load_cut)
end

# The loads in `data` hold the shunts and FACTS devices at `u0`. Add the output `u - u0` of the held
# ones, as `_add_control_injections!` does in the residual.
function _ga_add_held_devices!(sI::Vector{ComplexF64}, sZ::Vector{ComplexF64},
    data::ACPowerFlowData, part::GAPartition, ts::Int)
    set = data.inner_control
    if isempty(set.rows)
        return
    end
    pos = Dict(ix => j for (j, ix) in enumerate(part.l_ix))
    for k in (set.offsets.shunts + 1):length(set.rows)
        j = get(pos, set.rows[k].terminal_ix, 0)
        if iszero(j)
            continue
        end
        q = -im * (set.u[k, ts] - set.u0[k, ts])
        if _is_constant_current(_row_device(data.controlled_devices, set.offsets, k))
            sI[j] += q
        else
            sZ[j] += q
        end
    end
    return
end

_is_constant_current(::ControlledSwitchedShunt) = false
_is_constant_current(d::ControlledFACTS) = !d.svc

function _ga_s(np::GANodalPower, k::Int, vm::Float64)::ComplexF64
    s = np.sP[k] + np.sI[k] * vm + np.sZ[k] * vm^2
    if vm < _threshold(np.cut)
        a, _, b, _ = _load_cut_factors(np.cut, vm)
        s -= np.load_P[k] * a + np.load_I[k] * b
    end
    return s
end

# Shunts that absorb the bus power at |u| = vm (PQ, eq. 8) or at Vset with net reactive
# consumption q (PV, eq. 9).
_ga_pq_shunt(np::GANodalPower, k::Int, vm::Float64) = conj(_ga_s(np, k, vm)) / vm^2
_ga_pv_shunt(np::GANodalPower, k::Int, vs::Float64, q::Float64) =
    complex(real(_ga_s(np, k, vs)), -q) / vs^2

# Build on the Yqq pattern: imag.() on a sparse matrix drops slots that are zero.
function _ga_flat_start_q0(b::GABlocks, part::GAPartition, y::Vector{ComplexF64},
    Vm_s::Vector{Float64}, bus_lookup::Dict{Int, Int})
    nv = n_v(part)
    if iszero(nv)
        return Float64[]
    end
    nz = imag.(SparseArrays.nonzeros(b.Yqq))
    for j in eachindex(b.Yqq_diag)
        nz[b.Yqq_diag[j]] = imag(b.net_diag[nv + j] + y[nv + j])
    end
    Bqq = SparseMatrixCSC(b.Yqq.m, b.Yqq.n, b.Yqq.colptr, b.Yqq.rowval, nz)
    ys = b.Yls * Vm_s
    u_q = -imag.(view(ys, (nv + 1):length(ys)) .+ b.Yqv * part.Vset)
    F = PNM.LinearSolverCache(PNM.linear_solver_backend("KLU"), Bqq)
    _ga_factor_block!(F, Bqq, GABlockYqq(), part, bus_lookup)
    isempty(u_q) || PNM.solve!(F, u_q)
    return part.Vset .* imag.(view(ys, 1:nv) .+ b.Yvv * part.Vset .+ b.Yvq * u_q)
end

function _ga_initial_shunts(b::GABlocks, np::GANodalPower, part::GAPartition,
    data::ACPowerFlowData, time_step::Int)
    nv = n_v(part)
    y = Vector{ComplexF64}(undef, n_l(part))
    for k in (nv + 1):n_l(part)
        y[k] = _ga_pq_shunt(np, k, get_bus_magnitude(data)[part.l_ix[k], time_step])
    end
    q0 = _ga_flat_start_q0(b, part, y, get_bus_magnitude(data)[part.s_ix, time_step],
        get_bus_lookup(data))
    for k in 1:nv
        y[k] = _ga_pv_shunt(np, k, part.Vset[k], q0[k])
    end
    return y
end

# The shunt choice leaves the solution unchanged (the corrective current absorbs any
# error) but sets the contraction: a PV current j(q0 − q)/ū rotates with its bus angle,
# with loop gain ≈ |Z_th|·|q0 − q|/V². The inductive term lowers |Z_th| at PV buses.
function _ga_stiffen_pv!(y::Vector{ComplexF64}, b::GABlocks, nv::Int, κ::Float64)
    for k in 1:nv
        y[k] -= im * κ * abs(b.net_diag[k])
    end
    return
end

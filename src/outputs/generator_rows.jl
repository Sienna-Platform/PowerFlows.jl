"""
    initial_bus_types(data::PowerFlowData, sys::PSY.System) -> Vector{PSY.ACBusTypes.Value}

The type of each bus of `data` when the solve starts, in the row order of `data`, recomputed
from `sys` with the rules of the data build ([`_start_bus_types`](@ref)): a SLACK bus
normalized to PV or PQ, the key bus of each island promoted to REF, a PV or REF bus without a
source demoted to PQ under `correct_bustypes`, a PV or REF bus without a regulating device
demoted to PQ, and the buses that a network reduction merged typed as their highest type.
The solve overwrites `get_bus_type(data)`: a Q-limit check switches a PV bus to PQ. The islands
are those that the data build used. Unlike the build, it does not warn about the demoted buses.
"""
function initial_bus_types(data::PowerFlowData, sys::PSY.System)
    nrd = get_network_reduction_data(data)
    pf = get_pf(data)
    return _start_bus_types(
        pf,
        get_bus_lookup(data),
        PNM.get_bus_reduction_map(nrd),
        PNM.get_reverse_bus_search_map(nrd),
        sys,
        get_correct_bustypes(data),
        _subnetworks(pf, sys, _island_matrix(data)),
    )
end

# The matrix of `data` that holds the islands of the Ybus that the data build used: that Ybus
# for AC data, and the ABA matrix built from it for DC data.
_island_matrix(data::ACPowerFlowData) = get_power_network_matrix(data)
_island_matrix(data::Union{PTDFPowerFlowData, vPTDFPowerFlowData}) =
    get_aux_network_matrix(data)
_island_matrix(data::ABAPowerFlowData) = get_power_network_matrix(data)

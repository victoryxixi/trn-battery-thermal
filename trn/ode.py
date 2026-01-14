import numpy as np
from typing import List, Tuple
from .topology import Topology
from .kinetics import KineticsParams, reaction_heat_generation
from .heat_transfer import node_heat_transfer_net
from .properties import cp_by_type

def build_initial_state(
    topo: Topology,
    T_init: np.ndarray,
    battery_nodes: List[int],
    c_default: np.ndarray
) -> np.ndarray:
    Y_list = list(T_init.astype(float))
    for _ in battery_nodes:
        Y_list.extend(list(c_default.astype(float)))
    return np.array(Y_list, dtype=float)

def make_dYdt(
    topo: Topology,
    battery_nodes: List[int],
    kin: KineticsParams
):
    num_nodes = topo.num_nodes

    def dYdt(t: float, Y: np.ndarray) -> np.ndarray:
        T_arr = Y[0:num_nodes]
        c_dot_array = np.zeros(5 * len(battery_nodes), dtype=float)

        Q_trans_all = np.zeros(num_nodes, dtype=float)
        Q_ch_all = np.zeros(num_nodes, dtype=float)

        # precompute battery index map for speed
        batt_index = {bn: i for i, bn in enumerate(battery_nodes)}

        for k in range(num_nodes):
            Q_trans = node_heat_transfer_net(k, T_arr, topo)

            Q_ch = 0.0
            if k in batt_index:
                i_batt = batt_index[k]
                c_start = num_nodes + i_batt * 5
                c_vec = Y[c_start:c_start + 5]
                Q_ch, c_dot = reaction_heat_generation(T_arr[k], c_vec, kin, node_index=k)
                c_dot_array[i_batt * 5:(i_batt + 1) * 5] = c_dot

            Q_trans_all[k] = Q_trans
            Q_ch_all[k] = Q_ch

        T_dot = np.zeros(num_nodes, dtype=float)
        for k in range(num_nodes):
            Cp_k = cp_by_type(float(T_arr[k]), topo.node_type[k])
            denom = topo.m_nodes[k] * Cp_k
            T_dot[k] = (Q_ch_all[k] - Q_trans_all[k]) / denom

        return np.concatenate([T_dot, c_dot_array])

    return dYdt

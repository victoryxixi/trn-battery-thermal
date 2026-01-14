import os
import numpy as np
from tqdm import tqdm
from scipy.integrate import solve_ivp
from typing import Dict, Any, List, Tuple

from .config import SimConfig
from .topology import Topology
from .heat_transfer import node_heat_transfer_components
from .kinetics import KineticsParams, reaction_heat_generation
from .ode import make_dYdt

def run_simulation(
    cfg: SimConfig,
    topo: Topology,
    Y_init: np.ndarray,
    battery_nodes: List[int],
    kin: KineticsParams
) -> Dict[str, Any]:
    """
    No plotting. Outputs arrays for temperature, reaction progress, heat flows.
    """
    num_nodes = topo.num_nodes
    dYdt = make_dYdt(topo, battery_nodes, kin)

    t_now = cfg.t_start
    Y_now = Y_init.copy()

    time_points = [t_now]
    sol_hist = [Y_now.copy()]

    Q_ch_hist = []
    Q_fwd_hist = []
    Q_bwd_hist = []
    Q_bus_hist = []
    Q_conv_hist = []

    batt_index = {bn: i for i, bn in enumerate(battery_nodes)}

    def record_heatflows(T_arr: np.ndarray, Y_vec: np.ndarray):
        q_ch = np.zeros(num_nodes)
        q_f = np.zeros(num_nodes)
        q_b = np.zeros(num_nodes)
        q_bus = np.zeros(num_nodes)
        q_conv = np.zeros(num_nodes)

        for k in range(num_nodes):
            if topo.node_type[k] == "Battery" and k in batt_index:
                i_batt = batt_index[k]
                c_start = num_nodes + i_batt * 5
                c_vec = Y_vec[c_start:c_start + 5]
                qc, _ = reaction_heat_generation(T_arr[k], c_vec, kin, node_index=k)
                q_ch[k] = qc

            Qf, Qb, Qbus, Qconv = node_heat_transfer_components(k, T_arr, topo)
            q_f[k], q_b[k], q_bus[k], q_conv[k] = Qf, Qb, Qbus, Qconv

        Q_ch_hist.append(q_ch)
        Q_fwd_hist.append(q_f)
        Q_bwd_hist.append(q_b)
        Q_bus_hist.append(q_bus)
        Q_conv_hist.append(q_conv)

    # initial record
    record_heatflows(Y_now[:num_nodes], Y_now)

    pbar = tqdm(total=cfg.t_end, desc="TRN Simulation", unit="s")
    while t_now < cfg.t_end:
        dvals = dYdt(t_now, Y_now)
        c_dot_part = dvals[num_nodes:]
        dt = cfg.dt_reduced if np.any(np.abs(c_dot_part) > cfg.c_dot_threshold) else cfg.dt_normal
        if t_now + dt > cfg.t_end:
            dt = cfg.t_end - t_now

        sol = solve_ivp(
            fun=dYdt,
            t_span=(t_now, t_now + dt),
            y0=Y_now,
            t_eval=[t_now + dt],
            method=cfg.method,
            atol=cfg.atol,
            rtol=cfg.rtol,
        )
        if (not sol.success) or sol.t.size == 0:
            raise RuntimeError(f"Integration failed at t={t_now:.6f}s: {sol.message}")

        t_now = float(sol.t[-1])
        Y_now = sol.y[:, -1]
        pbar.update(dt)

        time_points.append(t_now)
        sol_hist.append(Y_now.copy())
        record_heatflows(Y_now[:num_nodes], Y_now)

    pbar.close()

    time_array = np.array(time_points)
    solution_array = np.array(sol_hist)

    out = {
        "time": time_array,
        "Y": solution_array,
        "T": solution_array[:, :num_nodes],
        "battery_nodes": battery_nodes,
        "Q_ch": np.array(Q_ch_hist),
        "Q_forward": np.array(Q_fwd_hist),
        "Q_backward": np.array(Q_bwd_hist),
        "Q_bus": np.array(Q_bus_hist),
        "Q_conv": np.array(Q_conv_hist),
    }
    return out

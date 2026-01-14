import numpy as np
from typing import Tuple
from .topology import Topology

def node_heat_transfer_components(k: int, T_all: np.ndarray, topo: Topology, A: float = 0.013468) -> Tuple[float,float,float,float]:
    """
    return Q_forward, Q_backward, Q_bus, Q_conv
    positive means "heat flows out of node k"
    """
    Tk = float(T_all[k])
    info = topo.neighbors[k]
    kf = info["f"]
    kb = info["b"]

    Q_forward = 0.0
    if kf is not None:
        Rkf = topo.R_forward[k]
        Tf = float(T_all[kf])
        if Rkf > 1e-14:
            Q_forward = A * (Tk - Tf) / Rkf

    Q_backward = 0.0
    if kb is not None:
        Rkb = topo.R_backward[k]
        Tb = float(T_all[kb])
        if Rkb > 1e-14:
            Q_backward = A * (Tk - Tb) / Rkb

    Q_bus = 0.0
    if k in topo.busbar_network:
        for other in topo.busbar_network[k]:
            Q_bus += (Tk - float(T_all[other])) / topo.Rconnect

    # convection (battery uses face-parallel model; others use lumped)
    if topo.node_type[k] == "Battery":
        Q_conv = 0.0
        for j, Rj in zip(["x", "y", "z"], [topo.R_x, topo.R_y, topo.R_z]):
            n_surf = topo.conv_mask[k][j]
            if n_surf <= 0:
                continue
            Aj_face = topo.A_dir[j]
            if Aj_face <= 0:
                continue
            R_cov_face = 1.0 / (topo.h_conv * Aj_face)
            Rh_face = R_cov_face
            Q_conv += n_surf * (Tk - topo.T_env) / (Rj + Rh_face)
    else:
        A_env = topo.A_conv_dict[k]
        Q_conv = topo.h_conv * A_env * (Tk - topo.T_env)

    return Q_forward, Q_backward, Q_bus, Q_conv

def node_heat_transfer_net(k: int, T_all: np.ndarray, topo: Topology) -> float:
    Qf, Qb, Qbus, Qconv = node_heat_transfer_components(k, T_all, topo)
    return Qf + Qb + Qbus + Qconv

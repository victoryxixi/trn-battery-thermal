from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

@dataclass
class Topology:
    num_nodes: int
    neighbors: Dict[int, Dict[str, Optional[int]]]
    node_type: Dict[int, str]
    m_nodes: np.ndarray

    # thermal resistances
    R_x: float
    R_y: float
    R_z: float
    R_ct: float
    R_forward: Dict[int, float]
    R_backward: Dict[int, float]

    # convection
    T_env: float
    h_conv: float
    A_dir: Dict[str, float]
    conv_mask: Dict[int, Dict[str, int]]
    A_conv_dict: Dict[int, float]

    # busbar
    busbar_network: Dict[int, List[int]]
    Rconnect: float

def build_linear_neighbors(num_nodes: int) -> Dict[int, Dict[str, Optional[int]]]:
    neighbors = {}
    for k in range(num_nodes):
        fwd = k + 1 if k < num_nodes - 1 else None
        bwd = k - 1 if k > 0 else None
        neighbors[k] = {"f": fwd, "b": bwd}
    return neighbors

def build_busbar_chain(battery_nodes: List[int]) -> Dict[int, List[int]]:
    busbar_network = {bn: [] for bn in battery_nodes}
    for i in range(len(battery_nodes)):
        if i > 0:
            a = battery_nodes[i - 1]
            b = battery_nodes[i]
            busbar_network[a].append(b)
            busbar_network[b].append(a)
    return busbar_network

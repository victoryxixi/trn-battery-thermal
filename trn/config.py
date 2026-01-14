from dataclasses import dataclass
from typing import Dict, Any
import yaml

@dataclass
class SimConfig:
    num_nodes: int = 6
    t_start: float = 0.0
    t_end: float = 1500.0
    dt_normal: float = 0.05
    dt_reduced: float = 0.05
    c_dot_threshold: float = 1e-6

    # solver
    method: str = "LSODA"
    atol: float = 1e-6
    rtol: float = 1e-4

    # output
    output_dir: str = "outputs"
    prefix: str = "case"

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def build_config(d: Dict[str, Any]) -> SimConfig:
    cfg = SimConfig()
    for k, v in d.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg

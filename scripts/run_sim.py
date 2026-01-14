import numpy as np
from trn.config import load_yaml, build_config
from trn.topology import Topology, build_linear_neighbors, build_busbar_chain
from trn.kinetics import KineticsParams
from trn.ode import build_initial_state
from trn.simulator import run_simulation
from trn.export import export_results_excel

def main(config_path: str):
    d = load_yaml(config_path)
    cfg = build_config(d)

    # ---------------------------
    # (0) initial temperature
    # ---------------------------
    T_env = 25.0 + 273.15
    T0_init = 2.8 * 3600.0 * 3.87 * 3 / (720 * 1.1) + 25.0 + 273.15

    # ---------------------------
    # (1) topology params (from your script)
    # ---------------------------
    num_nodes = cfg.num_nodes
    neighbors = build_linear_neighbors(num_nodes)
    node_type = {k: "Battery" for k in range(num_nodes)}

    # masses (g)
    m_nodes = np.array([720.0 for _ in range(num_nodes)], dtype=float)

    # resistances
    R_x = 0.0064686804
    R_y = 0.00501592
    R_z = 0.0034855184
    R_ct = 0.004

    R_forward = {
        0: R_x + R_x + R_ct,
        1: R_x + R_x + R_ct,
        2: R_x + R_x + R_ct,
        3: R_x + R_x + R_ct,
        4: R_x + R_x + R_ct,
        5: R_x
    }
    R_backward = {
        0: R_x,
        1: R_x + R_x + R_ct,
        2: R_x + R_x + R_ct,
        3: R_x + R_x + R_ct,
        4: R_x + R_x + R_ct,
        5: R_x + R_x + R_ct
    }

    # convection
    h_conv = 25
    A_dir = {"x": 0.013468, "y": 0.002366, "z": 0.003848}
    A_conv_dict = {
        0: 0.025896, 1: 0.012428, 2: 0.012428,
        3: 0.012428, 4: 0.012428, 5: 0.025896,
    }
    conv_mask = {
        0: {"x": 1, "y": 2, "z": 1},
        1: {"x": 0, "y": 2, "z": 1},
        2: {"x": 0, "y": 2, "z": 1},
        3: {"x": 0, "y": 2, "z": 1},
        4: {"x": 0, "y": 2, "z": 1},
        5: {"x": 1, "y": 2, "z": 1},
    }

    # busbar (chain)
    battery_nodes = [k for k in range(num_nodes) if node_type[k] == "Battery"]
    busbar_network = build_busbar_chain(battery_nodes)
    Rconnect = 9.8

    topo = Topology(
        num_nodes=num_nodes,
        neighbors=neighbors,
        node_type=node_type,
        m_nodes=m_nodes,
        R_x=R_x, R_y=R_y, R_z=R_z, R_ct=R_ct,
        R_forward=R_forward,
        R_backward=R_backward,
        T_env=T_env,
        h_conv=h_conv,
        A_dir=A_dir,
        conv_mask=conv_mask,
        A_conv_dict=A_conv_dict,
        busbar_network=busbar_network,
        Rconnect=Rconnect,
    )

    # ---------------------------
    # (2) kinetics + initial state
    # ---------------------------
    kin = KineticsParams()
    z0 = kin.z0

    T_init = np.full(num_nodes, 298.15)
    T_init[1] = T0_init  # keep your original: node1 is triggered initial temp

    X_A0 = 0.75
    X_C0 = 0.04
    X_S0 = 0.15
    SOC0 = 1.0
    c_default = np.array([X_C0, X_A0, X_S0, z0, SOC0], dtype=float)

    Y_init = build_initial_state(topo, T_init, battery_nodes, c_default)

    # ---------------------------
    # (3) run + export
    # ---------------------------
    result = run_simulation(cfg, topo, Y_init, battery_nodes, kin)
    files = export_results_excel(result, cfg.output_dir, cfg.prefix)

    print("✅ Done. Exported:")
    for k, v in files.items():
        print(f"  - {k}: {v}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="examples/demo_6node.yaml")
    args = p.parse_args()
    main(args.config)

import os
import numpy as np
import pandas as pd
from typing import Dict, Any

def export_results_excel(result: Dict[str, Any], output_dir: str, prefix: str = "case") -> Dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)

    t = result["time"]
    T = result["T"]
    Y = result["Y"]
    battery_nodes = result["battery_nodes"]
    num_nodes = T.shape[1]

    # 1) temperature
    temp_cols = [f"Node{i}" for i in range(num_nodes)]
    dfT = pd.DataFrame(T, columns=temp_cols)
    dfT.insert(0, "Time (s)", t)
    fT = os.path.join(output_dir, f"{prefix}_temperature.xlsx")
    dfT.to_excel(fT, index=False)

    # 2) concentration
    c_data = {"Time (s)": t}
    for bn in battery_nodes:
        i_batt = battery_nodes.index(bn)
        c_start = num_nodes + i_batt * 5
        for ic in range(5):
            c_data[f"Node{bn}_c{ic}"] = Y[:, c_start + ic]
    dfC = pd.DataFrame(c_data)
    fC = os.path.join(output_dir, f"{prefix}_concentration.xlsx")
    dfC.to_excel(fC, index=False)

    # 3) heat flow
    hf = {"Time (s)": t}
    for i in range(num_nodes):
        hf[f"Q_ch_Node{i}"] = result["Q_ch"][:, i]
        hf[f"Q_forward_Node{i}"] = result["Q_forward"][:, i]
        hf[f"Q_backward_Node{i}"] = result["Q_backward"][:, i]
        hf[f"Q_bus_Node{i}"] = result["Q_bus"][:, i]
        hf[f"Q_conv_Node{i}"] = result["Q_conv"][:, i]
    dfH = pd.DataFrame(hf)
    fH = os.path.join(output_dir, f"{prefix}_heatflow.xlsx")
    dfH.to_excel(fH, index=False)

    # 4) cumulative heat release (与你原脚本一致：用 Q_conv 求和作为系统瞬时热释放量)
    Q_total = result["Q_conv"].sum(axis=1)
    dt = np.diff(t, prepend=t[0])
    E_total = np.cumsum(Q_total * dt)
    dfE = pd.DataFrame({
        "Time (s)": t,
        "Total Instantaneous Heat Release (W)": Q_total,
        "Cumulative Heat Release (J)": E_total,
    })
    fE = os.path.join(output_dir, f"{prefix}_cumulative_heat_release.xlsx")
    dfE.to_excel(fE, index=False)

    return {"temperature": fT, "concentration": fC, "heatflow": fH, "cumulative": fE}

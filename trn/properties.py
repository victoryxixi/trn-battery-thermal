import numpy as np

# constants
R_gas = 8.314
sigma_SB = 5.67e-8

# PCM params
L = 187.21
T_solid = 316.65
T_m = 319.0
T_liquid = 321.35

# Cp (J/(g·K))
Cp_battery = 1.1
Cp_TR = 0.00004197

def get_Cp_PCM(T: float) -> float:
    if T <= T_solid:
        return 2.180
    elif T_solid < T < T_m:
        return 2.180 + (L * (T - T_solid)) / ((T_m - T_solid) ** 2)
    elif T_m <= T < T_liquid:
        return 2.180 + (L * (2 * T_m - T - T_solid)) / ((T_m - T_solid) ** 2)
    else:
        return 2.390

def cp_by_type(T: float, node_type: str) -> float:
    if node_type == "Battery":
        return Cp_battery
    if node_type == "PCM":
        return get_Cp_PCM(T)
    return Cp_TR

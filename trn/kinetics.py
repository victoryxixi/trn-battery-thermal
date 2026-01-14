import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional

@dataclass
class KineticsParams:
    # frequency factors (s^-1)
    A_a: float = 1.0e14 / 60.0
    A_c: float = 4.0e13 / 60.0
    A_s: float = 1.0e15 / 60.0
    A_ec: float = 1.0e12 / 60.0

    # activation energies (J)  (按你原脚本保留)
    E_a: float = 2.24e-19
    E_c: float = 2.03e-19
    E_s: float = 2.24e-19
    E_ec: float = 1.40e-19

    # constants
    k_b: float = 1.38e-23
    h_ca: float = 3.14e5
    h_a: float = 1.714e6
    h_s: float = 2.57e5
    m_a: float = 0.13
    m_c: float = 0.29
    z0: float = 0.033

    # triggers (K)
    T_trigger_c: float = 300.0
    T_trigger_a: float = 300.0
    T_trigger_s: float = 300.0
    T_trigger_ec: float = 433.15

    # electrochemical energy
    C_capacity_Ah: float = 25.0
    V_batt: float = 3.9

    # venting & trigger factor
    eta_vent: float = 0.08
    gamma_trigger: float = 0.1
    TR_TRIGGER_NODE: int = 2

    @property
    def H_ec_const(self) -> float:
        return self.C_capacity_Ah * self.V_batt * 3600.0

def reaction_heat_generation(
    T: float,
    c_vec: np.ndarray,
    params: KineticsParams,
    node_index: Optional[int] = None
) -> Tuple[float, np.ndarray]:
    """
    c_vec = [x_c, x_a, x_s, z, SOC]
    return (Q_TR, c_dot)
    """
    x_c, x_a, x_s, z, soc = map(float, c_vec)
    T_eff = max(float(T), 1e-6)

    conc_ok_c = (0.0 < x_c <= 1.0)
    conc_ok_a = (0.0 < x_a <= 1.0)
    conc_ok_s = (0.0 < x_s <= 1.0)
    conc_ok_soc = (0.0 < soc <= 1.0)

    if T_eff >= params.T_trigger_c and conc_ok_c:
        dx_c_dt = params.A_c * x_c * (1.0 - x_c) * np.exp(-params.E_c / (params.k_b * T_eff))
    else:
        dx_c_dt = 0.0

    if T_eff >= params.T_trigger_a and conc_ok_a:
        dx_a_dt = -params.A_a * x_a * np.exp(-params.E_a / (params.k_b * T_eff))
    else:
        dx_a_dt = 0.0

    if T_eff >= params.T_trigger_s and conc_ok_s:
        exp_s = np.exp(-(z / params.z0) - (params.E_s / (params.k_b * T_eff)))
        dx_s_dt = -params.A_s * x_s * exp_s
        dz_dt = params.A_a * x_s * exp_s
    else:
        dx_s_dt = 0.0
        dz_dt = 0.0

    if T_eff >= params.T_trigger_ec and conc_ok_soc:
        dSOC_dt = -params.A_ec * (1.0 - x_c) * x_a * np.exp(-params.E_ec / (params.k_b * T_eff))
    else:
        dSOC_dt = 0.0

    Q_c = max(params.m_c, 0.0) * params.h_ca * dx_c_dt
    Q_a = -max(params.m_a, 0.0) * params.h_a * dx_a_dt
    Q_s = -max(params.m_a, 0.0) * params.h_s * dx_s_dt

    gamma = params.gamma_trigger if (node_index is not None and node_index == params.TR_TRIGGER_NODE) else 0.0
    Q_ec = -params.H_ec_const * (1.0 - params.eta_vent - gamma) * dSOC_dt

    Q_TR = Q_c + Q_a + Q_s + Q_ec
    c_dot = np.array([dx_c_dt, dx_a_dt, dx_s_dt, dz_dt, dSOC_dt], dtype=float)
    return Q_TR, c_dot

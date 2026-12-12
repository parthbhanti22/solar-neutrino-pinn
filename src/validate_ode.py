import time
import numpy as np
from scipy.integrate import solve_ivp

GEV_PER_EV = 1e-9
INV_KM_TO_GEV = 1.0 / 5.06773e18
DELTA_M2_GEV2 = 7.5e-5 * (GEV_PER_EV ** 2)
SIN_2THETA = np.sqrt(0.85)
COS_2THETA = np.sqrt(1.0 - 0.85)
V_CC_CORE_GEV = 7.6e-21
R_SUN_KM = 696340.0

def exact_constant_matter_pee(r_km: np.ndarray, e_mev: float, v_eff_gev: float) -> np.ndarray:
    e_gev = e_mev * 1e-3
    r_gev = r_km / INV_KM_TO_GEV
    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)

    # effective 2x2 Hamiltonian is [[h_ee, h_ex], [h_ex, -h_ee]]
    # eigenvalue splitting between states is 2 * sqrt(h_ee^2 + h_ex^2)
    h_ee = -vac_freq * COS_2THETA + v_eff_gev
    h_ex = vac_freq * SIN_2THETA
    omega = np.sqrt(h_ee ** 2 + h_ex ** 2)
    sin2_2th_m = (h_ex ** 2) / (omega ** 2)
    return 1.0 - sin2_2th_m * (np.sin(omega * r_gev) ** 2)

def rhs_const(r_km: float, state: np.ndarray, e_gev: float, v_eff_gev: float) -> np.ndarray:
    h_ee = -DELTA_M2_GEV2 / (4.0 * e_gev) * COS_2THETA + v_eff_gev
    h_ex = DELTA_M2_GEV2 / (4.0 * e_gev) * SIN_2THETA
    scale = 1.0 / INV_KM_TO_GEV
    ue, ve, ux, vx = state
    return np.array([
        scale * (h_ee * ve + h_ex * vx),
        scale * (-h_ee * ue - h_ex * ux),
        scale * (h_ex * ve - h_ee * vx),
        scale * (-h_ex * ue + h_ee * ux),
    ], dtype=np.float64)

if __name__ == "__main__":
    r_km = np.linspace(0.0, 1000.0, 1000)
    for e_mev in [1.0, 5.0, 10.0]:
        # Test vacuum-like (0) and constant core-like potential
        v_eff = 0.5 * V_CC_CORE_GEV * np.exp(-10.5 * (500.0 / R_SUN_KM))
        t0 = time.perf_counter()
        sol = solve_ivp(
            lambda r, y: rhs_const(r, y, e_mev * 1e-3, v_eff),
            (0.0, 1000.0),
            [1.0, 0.0, 0.0, 0.0],
            method="DOP853",
            t_eval=r_km,
            rtol=1e-10,
            atol=1e-12,
        )
        dt = time.perf_counter() - t0
        p_ode = sol.y[0] ** 2 + sol.y[1] ** 2
        p_exact = exact_constant_matter_pee(r_km, e_mev, v_eff)
        max_err = np.max(np.abs(p_ode - p_exact))
        print(f"E={e_mev:4.1f} MeV | max_err={max_err:.2e} | solve_ivp={dt*1000:.2f} ms")
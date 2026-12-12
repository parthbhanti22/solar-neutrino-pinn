import numpy as np
from scipy.integrate import solve_ivp
from ode_baseline import DELTA_M2_GEV2, SIN_2THETA, COS_2THETA, INV_KM_TO_GEV

# Independent physical constant (CODATA): hbar * c in eV * m
HBARC_EV_M = 1.973269804e-7


def rhs_vacuum(r_km: float, state: np.ndarray, e_gev: float) -> np.ndarray:
    """Exact same RHS as ode_baseline.py, with matter potential V_CC = 0."""
    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    h_ee = -vac_freq * COS_2THETA
    h_ex = vac_freq * SIN_2THETA
    scale = 1.0 / INV_KM_TO_GEV
    ue, ve, ux, vx = state
    return np.array([
        scale * (h_ee * ve + h_ex * vx),
        scale * (-h_ee * ue - h_ex * ux),
        scale * (h_ex * ve - h_ee * vx),
        scale * (-h_ex * ue + h_ee * ux),
    ], dtype=np.float64)


if __name__ == "__main__":
    e_mev = 10.0
    e_ev = e_mev * 1e6
    dm2_ev2 = 7.5e-5
    sin2_2th = 0.85

    # 1. Independent textbook vacuum wavelength (km)
    l_vac_km = (4.0 * np.pi * e_ev / dm2_ev2) * HBARC_EV_M / 1e3
    expected_min_pee = 1.0 - sin2_2th  # 0.15

    # 2. Solve ODE over 2 full vacuum wavelengths
    r_eval = np.linspace(0.0, 2.0 * l_vac_km, 2000)
    sol = solve_ivp(
        fun=lambda r, y: rhs_vacuum(r, y, e_gev=e_mev * 1e-3),
        t_span=(0.0, 2.0 * l_vac_km),
        y0=[1.0, 0.0, 0.0, 0.0],
        method="DOP853",
        t_eval=r_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    p_ode = sol.y[0] ** 2 + sol.y[1] ** 2

    # 3. Independent analytic curve using HBARC_EV_M directly
    p_analytic = 1.0 - sin2_2th * np.sin(np.pi * r_eval / l_vac_km) ** 2
    max_err = np.max(np.abs(p_ode - p_analytic))

    print(f"Independent L_vac (10 MeV): {l_vac_km:.2f} km (expected ~330.62 km)")
    print(f"Min P_ee from ODE:          {np.min(p_ode):.6f} (expected ~0.150001 on 2000-pt grid)")
    print(f"Max |P_ode - P_analytic|:   {max_err:.2e} (expected ~2e-09)")
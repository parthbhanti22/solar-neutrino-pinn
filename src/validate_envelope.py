import numpy as np
from scipy.integrate import solve_ivp
from ode_baseline import (
    INV_KM_TO_GEV,
    DELTA_M2_GEV2,
    SIN_2THETA,
    COS_2THETA,
    V_CC_CORE_GEV,
    R_SUN_KM,
    rhs,
)

SCALE = 1.0 / INV_KM_TO_GEV


def matter_params(r_km, e_gev: float):
    v_cc = V_CC_CORE_GEV * np.exp(-10.5 * r_km / R_SUN_KM)
    dv_dr_km = (-10.5 / R_SUN_KM) * v_cc
    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)

    h_ee = -vac_freq * COS_2THETA + 0.5 * v_cc
    h_ex = vac_freq * SIN_2THETA
    omega = np.sqrt(h_ee**2 + h_ex**2)

    dh_ee_dr_km = 0.5 * dv_dr_km
    dth_m_dr_km = (h_ex * dh_ee_dr_km) / (2.0 * omega**2)
    th_m = 0.5 * np.arctan2(h_ex, -h_ee)
    return omega, th_m, dth_m_dr_km


def rhs_envelope(r_km: float, y: np.ndarray, e_gev: float) -> np.ndarray:
    """State y = [Re(a1), Im(a1), Re(a2), Im(a2), Phi]."""
    omega, _, dth_m_dr_km = matter_params(r_km, e_gev)
    a1r, a1i, a2r, a2i, phi = y
    c = np.cos(2.0 * phi)
    s = np.sin(2.0 * phi)

    da1r = -dth_m_dr_km * (c * a2r + s * a2i)
    da1i = -dth_m_dr_km * (c * a2i - s * a2r)
    da2r =  dth_m_dr_km * (c * a1r - s * a1i)
    da2i =  dth_m_dr_km * (c * a1i + s * a1r)
    dphi = SCALE * omega
    return np.array([da1r, da1i, da2r, da2i, dphi], dtype=np.float64)


if __name__ == "__main__":
    e_mev = 2.0
    e_gev = e_mev * 1e-3
    r_max_km = 7200.0  # ~100 oscillations, crosses 2 MeV MSW resonance at ~3018 km
    r_eval = np.linspace(0.0, r_max_km, 4000)

    # 1. Flavor-basis ground truth
    sol_flav = solve_ivp(
        lambda r, y: rhs(r, y, e_gev=e_gev, eps_ee=0.0),
        (0.0, r_max_km),
        [1.0, 0.0, 0.0, 0.0],
        method="DOP853",
        t_eval=r_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    p_flav = sol_flav.y[0] ** 2 + sol_flav.y[1] ** 2

    # 2. Envelope-basis solve
    _, th_m0, _ = matter_params(0.0, e_gev)
    y0_env = [np.cos(th_m0), 0.0, np.sin(th_m0), 0.0, 0.0]
    sol_env = solve_ivp(
        lambda r, y: rhs_envelope(r, y, e_gev=e_gev),
        (0.0, r_max_km),
        y0_env,
        method="DOP853",
        t_eval=r_eval,
        rtol=1e-10,
        atol=1e-12,
    )

    a1 = sol_env.y[0] + 1j * sol_env.y[1]
    a2 = sol_env.y[2] + 1j * sol_env.y[3]
    phi = sol_env.y[4]
    _, th_m_eval, _ = matter_params(r_eval, e_gev)

    nu_e = np.cos(th_m_eval) * a1 * np.exp(1j * phi) + np.sin(th_m_eval) * a2 * np.exp(-1j * phi)
    p_env = np.abs(nu_e) ** 2

    print(f"E = {e_mev} MeV | R_max = {r_max_km:.0f} km (~100 oscillations, crosses MSW resonance)")
    print(f"Max |P_flavor - P_envelope|: {np.max(np.abs(p_flav - p_env)):.2e}")
    print(f"Range of Re(a1): {np.min(a1.real):.6f} to {np.max(a1.real):.6f}")
    print(f"Range of Im(a1): {np.min(a1.imag):.2e} to {np.max(a1.imag):.2e}")
import numpy as np 
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt 

#Conversion constant => 1km^-1 in eV is approx 1.97327e-10 eV*(1e9 m/ 1e3 km) = 1.97327e-16 GeV -> ~1.97327e-7 MeV
#better-> work directly in natural units where hbar = c = 1 and convert distance in km to GeV^-1:
#1km = 5.06773e15 GeV^-1 ; 1eV = 1e-9 GeV
GEV_PER_EV = 1e-9
INV_KM_TO_GEV = 1.0 / 5.067730716e18  # 1/km in GeV (full precision) 

DELTA_M2_GEV2 = 7.5e-5*(GEV_PER_EV ** 2) #~7.5e-5 eV^2 in GeV^2
SIN_2THETA = np.sqrt(0.85)
COS_2THETA = np.sqrt(1 - 0.85)

#matter potential scale: sqrt(2)*G_F*N_A*rho_c in GeV
#for central density ~150g/cm^3 and electron fraction Ye ~ 0.67:
# V_CC(0) ~ 1.1e-11 eV = 1.1e-20 GeV

V_CC_CORE_GEV = 7.6e-21
R_SUN_KM = 696340.0

def electron_density_ratio(r_norm: float) -> float:
    """Smooth exponential solar electron-density profile normalized to 1 at r=0."""
    return np.exp(-10.5 * np.clip(r_norm, 0.0, 1.0))


def rhs(r_km: float, state: np.ndarray, e_gev: float, eps_ee: float = 0.0) -> np.ndarray:
    """
    d/dr [Re(nu_e), Im(nu_e), Re(nu_x), Im(nu_x)] in GeV (with dr in GeV^-1).
    H_eff = [[H_ee, H_ex], [H_ex, -H_ee]]
    """
    r_norm = r_km / R_SUN_KM
    v_cc = V_CC_CORE_GEV * electron_density_ratio(r_norm)

    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    h_ee = -vac_freq * COS_2THETA + v_cc * (1.0 + eps_ee) / 2
    h_ex = vac_freq * SIN_2THETA

    # Convert step d/d(r_km) -> d/d(r_gev)
    scale = 1.0 / INV_KM_TO_GEV  # d(r_gev)/d(r_km)

    ue, ve, ux, vx = state
    # i d/dt psi = H psi  =>  d/dt (u + i v) = -i H (u + i v)
    # du/dt = H v,  dv/dt = -H u
    due = scale * (h_ee * ve + h_ex * vx)
    dve = scale * (-h_ee * ue - h_ex * ux)
    dux = scale * (h_ex * ve - h_ee * vx)
    dvx = scale * (-h_ex * ue + h_ee * ux)
    return np.array([due, dve, dux, dvx], dtype=np.float64)

def solve_solar_neutrino(energy_mev: float = 5.0, eps_ee: float = 0.0, n_points: int = 400):
    e_gev = energy_mev * 1e-3  # MeV -> GeV
    r_eval = np.linspace(0.0, 1000.0, 2000)
    y0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # Pure nu_e at r=0

    sol = solve_ivp(
        fun=lambda r, y: rhs(r, y, e_gev=e_gev, eps_ee=eps_ee),
        t_span=(0.0, 1000.0), 
        y0=y0,
        method="DOP853",
        t_eval=r_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    ue, ve, ux, vx = sol.y
    p_ee = ue ** 2 + ve ** 2
    p_xx = ux ** 2 + vx ** 2
    norm = p_ee + p_xx
    return r_eval, p_ee, p_xx, norm


if __name__ == "__main__":
    for e_mev in [1.0, 5.0, 10.0]:
        r_norm, p_ee, _, norm = solve_solar_neutrino(energy_mev=e_mev, eps_ee=0.0)
        print(f"E={e_mev:4.1f} MeV | P_ee(R_sun)={p_ee[-1]:.4f} | max|norm-1|={np.max(np.abs(norm - 1.0)):.2e}")
        plt.plot(r_norm, p_ee, label=f"E = {e_mev} MeV")

    plt.xlabel("r (km)")
    plt.ylabel("Electron Neutrino Survival Probability P_ee(r)")
    plt.title("2-Flavor Solar Neutrino MSW Survival Probability")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/baseline_pee.png", dpi=150)
    print("Saved plot to outputs/baseline_pee.png")








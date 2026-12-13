import csv
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid

from ode_baseline import DELTA_M2_GEV2, SIN_2THETA, COS_2THETA
from validate_envelope import SCALE
from envelope_pinn import EnvelopePINN, envelope_loss, reconstruct_pee

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def tanh_profile_params(r_km, e_gev: float, r0_km: float, width_km: float):
    """Smooth toy density step crossing V_res at r0_km."""
    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    v_res = 2.0 * vac_freq * COS_2THETA
    v_high, v_low = 2.0 * v_res, 0.2 * v_res

    u = (r_km - r0_km) / width_km
    th = np.tanh(u)
    sech2 = 1.0 / (np.cosh(np.clip(u, -50.0, 50.0)) ** 2)

    v_cc = v_low + 0.5 * (v_high - v_low) * (1.0 - th)
    dv_dr_km = -0.5 * (v_high - v_low) * sech2 / width_km

    h_ee = -vac_freq * COS_2THETA + 0.5 * v_cc
    h_ex = vac_freq * SIN_2THETA
    omega = np.sqrt(h_ee**2 + h_ex**2)
    dth_m_dr_km = (h_ex * 0.5 * dv_dr_km) / (2.0 * omega**2)
    th_m = 0.5 * np.arctan2(h_ex, -h_ee)
    return h_ee, h_ex, omega, th_m, dth_m_dr_km


def solve_toy_ode_median(r_max_km: float, e_gev: float, r0_km: float, width_km: float, r_eval: np.ndarray, repeats: int = 10):
    def rhs_toy(r, y):
        h_ee, h_ex, _, _, _ = tanh_profile_params(r, e_gev, r0_km, width_km)
        ue, ve, ux, vx = y
        return np.array([
            SCALE * (h_ee * ve + h_ex * vx),
            SCALE * (-h_ee * ue - h_ex * ux),
            SCALE * (h_ex * ve - h_ee * vx),
            SCALE * (-h_ex * ue + h_ee * ux),
        ], dtype=np.float64)

    times = []
    sol = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        sol = solve_ivp(rhs_toy, (0.0, r_max_km), [1.0, 0.0, 0.0, 0.0], method="DOP853", t_eval=r_eval, rtol=1e-9, atol=1e-11)
        times.append((time.perf_counter() - t0) * 1000.0)
    return sol.y[0] ** 2 + sol.y[1] ** 2, float(np.median(times))


def precompute_toy_phase(r_max_km: float, e_gev: float, r0_km: float, width_km: float, r_targets: np.ndarray) -> np.ndarray:
    r_fine = np.linspace(0.0, r_max_km, 50001)
    _, _, omega_fine, _, _ = tanh_profile_params(r_fine, e_gev, r0_km, width_km)
    phi_fine = cumulative_trapezoid(SCALE * omega_fine, r_fine, initial=0.0)
    return np.interp(r_targets, r_fine, phi_fine)


def train_toy_pinn(seed: int, r_max_km: float, e_gev: float, r0_km: float, width_km: float, epochs: int = 800):
    torch.manual_seed(seed)
    np.random.seed(seed)

    _, _, _, th_m0, _ = tanh_profile_params(0.0, e_gev, r0_km, width_km)
    a0 = np.array([np.cos(th_m0), 0.0, np.sin(th_m0), 0.0], dtype=np.float64)

    # Clustered collocation: uniform + dense window around the step
    r_unif = np.linspace(0.0, r_max_km, 512)
    span = min(r0_km, 5.0 * width_km)
    r_step = np.linspace(max(0.0, r0_km - span), min(r_max_km, r0_km + span), 512)
    r_col = np.unique(np.concatenate([r_unif, r_step]))

    _, _, _, _, dth_m_col = tanh_profile_params(r_col, e_gev, r0_km, width_km)
    phi_col = precompute_toy_phase(r_max_km, e_gev, r0_km, width_km, r_col)

    xi_col = torch.tensor(r_col / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    dth_m_t = torch.tensor(dth_m_col, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    cos2phi_t = torch.tensor(np.cos(2.0 * phi_col), dtype=DTYPE, device=DEVICE).unsqueeze(1)
    sin2phi_t = torch.tensor(np.sin(2.0 * phi_col), dtype=DTYPE, device=DEVICE).unsqueeze(1)

    model = EnvelopePINN(a0, hidden_dim=64).to(device=DEVICE, dtype=DTYPE)

    t0 = time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = envelope_loss(model, xi_col, r_max_km, dth_m_t, cos2phi_t, sin2phi_t)
        loss.backward()
        opt.step()

    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=300, history_size=50,
        tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs.zero_grad()
        loss = envelope_loss(model, xi_col, r_max_km, dth_m_t, cos2phi_t, sin2phi_t)
        loss.backward()
        return loss

    lbfgs.step(closure)
    return model, a0, time.perf_counter() - t0


if __name__ == "__main__":
    e_mev = 2.0
    e_gev = e_mev * 1e-3
    r_max_km = 3000.0
    r0_km = 1500.0
    widths = [1000.0, 300.0, 100.0, 30.0, 10.0]
    r_eval = np.linspace(0.0, r_max_km, 4000)

    print("=== Experiment B: Non-Adiabatic Toy Profile (E = 2.0 MeV, tanh step at 1500 km) ===")
    print("Success criterion: PINN max_err < 1e-2 where Adiabatic max_err > 1e-1\n")
    print(f"{'Width(km)':>9} | {'PINN(mean)':>10} | {'PINN(worst)':>11} | {'Adiab err':>10} | {'ODE(ms)':>8} | {'Train(s)':>8}")
    print("-" * 72)

    rows = []
    for w in widths:
        p_ode, ode_ms = solve_toy_ode_median(r_max_km, e_gev, r0_km, w, r_eval, repeats=10)
        _, _, _, th_m_eval, _ = tanh_profile_params(r_eval, e_gev, r0_km, w)
        phi_eval = precompute_toy_phase(r_max_km, e_gev, r0_km, w, r_eval)
        xi_eval = torch.tensor(r_eval / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)

        _, _, _, th_m0, _ = tanh_profile_params(0.0, e_gev, r0_km, w)
        a0 = np.array([np.cos(th_m0), 0.0, np.sin(th_m0), 0.0], dtype=np.float64)
        p_adiab = reconstruct_pee(np.tile(a0, (len(r_eval), 1)), th_m_eval, phi_eval)
        adiab_err = float(np.max(np.abs(p_adiab - p_ode)))

        errs, times = [], []
        for seed in [0, 1, 2]:
            model, _, train_s = train_toy_pinn(seed, r_max_km, e_gev, r0_km, w)
            with torch.no_grad():
                a_pred = model(xi_eval).cpu().numpy()
            p_pinn = reconstruct_pee(a_pred, th_m_eval, phi_eval)
            errs.append(float(np.max(np.abs(p_pinn - p_ode))))
            times.append(train_s)

        row = {
            "width_km": w, "pinn_mean": float(np.mean(errs)), "pinn_worst": float(np.max(errs)),
            "adiabatic_err": adiab_err, "ode_median_ms": ode_ms, "train_s": float(np.mean(times)),
        }
        rows.append(row)
        print(f"{w:9.1f} | {row['pinn_mean']:10.3e} | {row['pinn_worst']:11.3e} | {adiab_err:10.3e} | {ode_ms:8.2f} | {row['train_s']:8.1f}")

    with open("outputs/exp_b_non_adiabatic.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(7, 4.5))
    plt.loglog([r["width_km"] for r in rows], [r["pinn_mean"] for r in rows], "o-", label="Envelope PINN (mean max err)")
    plt.loglog([r["width_km"] for r in rows], [r["adiabatic_err"] for r in rows], "s--", label="Adiabatic baseline")
    plt.axhline(1e-2, color="green", linestyle=":", label="PINN target (1e-2)")
    plt.axhline(1e-1, color="red", linestyle=":", label="Adiabatic breakdown (1e-1)")
    plt.gca().invert_xaxis()
    plt.xlabel("Step Width (km, sharper to the right)")
    plt.ylabel("Max |P_ee - P_ee(ODE)|")
    plt.title("Experiment B: Envelope PINN vs. Adiabatic Breakdown (Toy Profile)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/exp_b_non_adiabatic.png", dpi=150)
    print("\nSaved outputs/exp_b_non_adiabatic.csv and outputs/exp_b_non_adiabatic.png")
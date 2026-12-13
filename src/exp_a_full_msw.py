import csv
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid

from ode_baseline import rhs
from validate_envelope import SCALE, matter_params, rhs_envelope
from envelope_pinn import EnvelopePINN, envelope_loss, reconstruct_pee

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def precompute_phase_fine(r_max_km: float, e_gev: float, r_targets: np.ndarray, n_grid: int = 200001) -> np.ndarray:
    r_fine = np.linspace(0.0, r_max_km, n_grid)
    omega_fine, _, _ = matter_params(r_fine, e_gev)
    phi_fine = cumulative_trapezoid(SCALE * omega_fine, r_fine, initial=0.0)
    return np.interp(r_targets, r_fine, phi_fine)


def solve_ode_median(r_max_km: float, e_gev: float, r_eval: np.ndarray, repeats: int = 10):
    times = []
    sol = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        sol = solve_ivp(
            fun=lambda r, y: rhs(r, y, e_gev=e_gev, eps_ee=0.0),
            t_span=(0.0, r_max_km),
            y0=[1.0, 0.0, 0.0, 0.0],
            method="DOP853",
            t_eval=r_eval,
            rtol=1e-9,
            atol=1e-11,
        )
        times.append((time.perf_counter() - t0) * 1000.0)
    p_ode = sol.y[0] ** 2 + sol.y[1] ** 2
    return p_ode, float(np.median(times))


def validate_full_msw(r_max_km: float, e_gev: float, r_eval: np.ndarray, p_flav: np.ndarray):
    _, th_m0, _ = matter_params(0.0, e_gev)
    y0_env = [np.cos(th_m0), 0.0, np.sin(th_m0), 0.0, 0.0]
    sol_env = solve_ivp(
        fun=lambda r, y: rhs_envelope(r, y, e_gev=e_gev),
        t_span=(0.0, r_max_km),
        y0=y0_env,
        method="DOP853",
        t_eval=r_eval,
        rtol=1e-9,
        atol=1e-11,
    )
    a_env = np.vstack([sol_env.y[0], sol_env.y[1], sol_env.y[2], sol_env.y[3]]).T
    phi_env = sol_env.y[4]
    _, th_m_eval, _ = matter_params(r_eval, e_gev)
    p_env = reconstruct_pee(a_env, th_m_eval, phi_env)
    err = float(np.max(np.abs(p_flav - p_env)))
    print(f"[Validation] Max |P_flavor - P_envelope| over 0–{r_max_km:.0f} km: {err:.2e}")
    return err


def train_full_msw(seed: int, r_max_km: float, e_gev: float, n_colloc: int = 10000, epochs: int = 500):
    torch.manual_seed(seed)
    np.random.seed(seed)

    _, th_m0, _ = matter_params(0.0, e_gev)
    a0 = np.array([np.cos(th_m0), 0.0, np.sin(th_m0), 0.0], dtype=np.float64)

    r_col = np.linspace(0.0, r_max_km, n_colloc)
    _, _, dth_m_col = matter_params(r_col, e_gev)
    phi_col = precompute_phase_fine(r_max_km, e_gev, r_col)

    xi_col = torch.tensor(r_col / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    dth_m_t = torch.tensor(dth_m_col, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    cos2phi_t = torch.tensor(np.cos(2.0 * phi_col), dtype=DTYPE, device=DEVICE).unsqueeze(1)
    sin2phi_t = torch.tensor(np.sin(2.0 * phi_col), dtype=DTYPE, device=DEVICE).unsqueeze(1)

    model = EnvelopePINN(a0, hidden_dim=32).to(device=DEVICE, dtype=DTYPE)

    t0 = time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = envelope_loss(model, xi_col, r_max_km, dth_m_t, cos2phi_t, sin2phi_t)
        loss.backward()
        opt.step()

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=200,
        history_size=50,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad()
        loss = envelope_loss(model, xi_col, r_max_km, dth_m_t, cos2phi_t, sin2phi_t)
        loss.backward()
        return loss

    lbfgs.step(closure)
    train_s = time.perf_counter() - t0
    return model, a0, train_s


if __name__ == "__main__":
    e_mev = 5.0
    e_gev = e_mev * 1e-3
    r_max_km = 150000.0  # Resonance at ~63,785 km; ~866 oscillations; theta_m sweeps 62.1° -> 36.5°
    r_eval = np.linspace(0.0, r_max_km, 20000)

    print(f"=== Experiment A: Full MSW Transition (E = {e_mev} MeV, 0–{r_max_km:.0f} km) ===")
    p_ode, ode_median_ms = solve_ode_median(r_max_km, e_gev, r_eval, repeats=10)
    val_err = validate_full_msw(r_max_km, e_gev, r_eval, p_ode)

    _, th_m_eval, _ = matter_params(r_eval, e_gev)
    phi_eval = precompute_phase_fine(r_max_km, e_gev, r_eval)
    xi_eval = torch.tensor(r_eval / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)

    # Adiabatic baseline
    _, th_m0, _ = matter_params(0.0, e_gev)
    a0 = np.array([np.cos(th_m0), 0.0, np.sin(th_m0), 0.0], dtype=np.float64)
    p_adiab = reconstruct_pee(np.tile(a0, (len(r_eval), 1)), th_m_eval, phi_eval)
    adiab_err = float(np.max(np.abs(p_adiab - p_ode)))

    rows = []
    best_p, best_err = None, float("inf")
    for seed in [0, 1, 2]:
        model, _, train_s = train_full_msw(seed, r_max_km, e_gev, n_colloc=20000, epochs=500)
        with torch.no_grad():
            a_pred = model(xi_eval).cpu().numpy()
        p_pinn = reconstruct_pee(a_pred, th_m_eval, phi_eval)
        err = float(np.max(np.abs(p_pinn - p_ode)))
        if err < best_err:
            best_err, best_p = err, p_pinn
        print(f"  Seed {seed} | PINN max_err={err:.3e} | Adiab err={adiab_err:.3e} | Train={train_s:.1f}s | ODE(med)={ode_median_ms:.1f}ms")
        rows.append({
            "energy_mev": e_mev, "r_max_km": r_max_km, "seed": seed,
            "val_err": val_err, "pinn_max_err": err, "adiabatic_max_err": adiab_err,
            "train_s": train_s, "ode_median_ms": ode_median_ms,
        })

    with open("outputs/exp_a_full_msw.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot zoomed window around the resonance (58,000 to 70,000 km) so oscillations are visible
    mask = (r_eval >= 58000.0) & (r_eval <= 70000.0)
    plt.figure(figsize=(9, 4))
    plt.plot(r_eval[mask], p_ode[mask], label="SciPy ODE", linewidth=1.2)
    plt.plot(r_eval[mask], best_p[mask], "--", label=f"Envelope PINN (global max_err={best_err:.2e})", linewidth=1.0)
    plt.axvline(63785.1, color="red", linestyle=":", label="MSW resonance (~63,785 km)")
    plt.xlabel("r (km)")
    plt.ylabel("P_ee(r)")
    plt.title("Experiment A: Full MSW Transition at E = 5.0 MeV (Zoom Around Resonance)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/exp_a_full_msw.png", dpi=150)
    print("Saved outputs/exp_a_full_msw.csv and outputs/exp_a_full_msw.png")
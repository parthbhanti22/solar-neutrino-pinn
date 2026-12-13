import time
import numpy as np
import torch
import torch.nn as nn

from validate_envelope import matter_params
from envelope_pinn import EnvelopePINN, envelope_loss, reconstruct_pee
from exp_a_full_msw import precompute_phase_fine, solve_ode_median
from exp_b_non_adiabatic import tanh_profile_params, solve_toy_ode_median, precompute_toy_phase

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def make_zero_init_model(a0: np.ndarray, hidden_dim: int) -> EnvelopePINN:
    model = EnvelopePINN(a0, hidden_dim=hidden_dim).to(device=DEVICE, dtype=DTYPE)
    nn.init.zeros_(model.net[-1].weight)
    nn.init.zeros_(model.net[-1].bias)
    return model


def train_zero_init(model, xi_col, r_max_km, dth_m_t, cos2phi_t, sin2phi_t, epochs: int, lbfgs_iter: int):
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
        max_iter=lbfgs_iter,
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
    return time.perf_counter() - t0


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)

    print("=== Zero-Init Diagnostic (starts exactly at adiabatic baseline) ===\n")

    # --- 1. Experiment A (5 MeV, 0-150,000 km, n_colloc=10000) ---
    e_gev_a = 5.0e-3
    r_max_a = 150000.0
    r_eval_a = np.linspace(0.0, r_max_a, 20000)
    p_ode_a, _ = solve_ode_median(r_max_a, e_gev_a, r_eval_a, repeats=1)
    _, th_m_eval_a, _ = matter_params(r_eval_a, e_gev_a)
    phi_eval_a = precompute_phase_fine(r_max_a, e_gev_a, r_eval_a)
    xi_eval_a = torch.tensor(r_eval_a / r_max_a, dtype=DTYPE, device=DEVICE).unsqueeze(1)

    _, th_m0_a, _ = matter_params(0.0, e_gev_a)
    a0_a = np.array([np.cos(th_m0_a), 0.0, np.sin(th_m0_a), 0.0], dtype=np.float64)
    p_adiab_a = reconstruct_pee(np.tile(a0_a, (len(r_eval_a), 1)), th_m_eval_a, phi_eval_a)
    adiab_err_a = float(np.max(np.abs(p_adiab_a - p_ode_a)))

    r_col_a = np.linspace(0.0, r_max_a, 10000)
    _, _, dth_m_col_a = matter_params(r_col_a, e_gev_a)
    phi_col_a = precompute_phase_fine(r_max_a, e_gev_a, r_col_a)
    model_a = make_zero_init_model(a0_a, hidden_dim=32)

    with torch.no_grad():
        p_init_a = reconstruct_pee(model_a(xi_eval_a).cpu().numpy(), th_m_eval_a, phi_eval_a)
    init_err_a = float(np.max(np.abs(p_init_a - p_ode_a)))

    train_s_a = train_zero_init(
        model_a,
        torch.tensor(r_col_a / r_max_a, dtype=DTYPE, device=DEVICE).unsqueeze(1),
        r_max_a,
        torch.tensor(dth_m_col_a, dtype=DTYPE, device=DEVICE).unsqueeze(1),
        torch.tensor(np.cos(2.0 * phi_col_a), dtype=DTYPE, device=DEVICE).unsqueeze(1),
        torch.tensor(np.sin(2.0 * phi_col_a), dtype=DTYPE, device=DEVICE).unsqueeze(1),
        epochs=500,
        lbfgs_iter=200,
    )
    with torch.no_grad():
        p_final_a = reconstruct_pee(model_a(xi_eval_a).cpu().numpy(), th_m_eval_a, phi_eval_a)
    final_err_a = float(np.max(np.abs(p_final_a - p_ode_a)))
    print(f"[Exp A: 5 MeV, 150k km] init_err={init_err_a:.3e} | adiab_err={adiab_err_a:.3e} | final_err={final_err_a:.3e} | train={train_s_a:.1f}s")

    # --- 2. Experiment B (2 MeV, tanh step width = 1000 km) ---
    e_gev_b = 2.0e-3
    r_max_b, r0_b, w_b = 3000.0, 1500.0, 1000.0
    r_eval_b = np.linspace(0.0, r_max_b, 4000)
    p_ode_b, _ = solve_toy_ode_median(r_max_b, e_gev_b, r0_b, w_b, r_eval_b, repeats=1)
    _, _, _, th_m_eval_b, _ = tanh_profile_params(r_eval_b, e_gev_b, r0_b, w_b)
    phi_eval_b = precompute_toy_phase(r_max_b, e_gev_b, r0_b, w_b, r_eval_b)
    xi_eval_b = torch.tensor(r_eval_b / r_max_b, dtype=DTYPE, device=DEVICE).unsqueeze(1)

    _, _, _, th_m0_b, _ = tanh_profile_params(0.0, e_gev_b, r0_b, w_b)
    a0_b = np.array([np.cos(th_m0_b), 0.0, np.sin(th_m0_b), 0.0], dtype=np.float64)
    p_adiab_b = reconstruct_pee(np.tile(a0_b, (len(r_eval_b), 1)), th_m_eval_b, phi_eval_b)
    adiab_err_b = float(np.max(np.abs(p_adiab_b - p_ode_b)))

    r_unif = np.linspace(0.0, r_max_b, 512)
    span = min(r0_b, 5.0 * w_b)
    r_step = np.linspace(max(0.0, r0_b - span), min(r_max_b, r0_b + span), 512)
    r_col_b = np.unique(np.concatenate([r_unif, r_step]))
    _, _, _, _, dth_m_col_b = tanh_profile_params(r_col_b, e_gev_b, r0_b, w_b)
    phi_col_b = precompute_toy_phase(r_max_b, e_gev_b, r0_b, w_b, r_col_b)
    model_b = make_zero_init_model(a0_b, hidden_dim=64)

    with torch.no_grad():
        p_init_b = reconstruct_pee(model_b(xi_eval_b).cpu().numpy(), th_m_eval_b, phi_eval_b)
    init_err_b = float(np.max(np.abs(p_init_b - p_ode_b)))

    train_s_b = train_zero_init(
        model_b,
        torch.tensor(r_col_b / r_max_b, dtype=DTYPE, device=DEVICE).unsqueeze(1),
        r_max_b,
        torch.tensor(dth_m_col_b, dtype=DTYPE, device=DEVICE).unsqueeze(1),
        torch.tensor(np.cos(2.0 * phi_col_b), dtype=DTYPE, device=DEVICE).unsqueeze(1),
        torch.tensor(np.sin(2.0 * phi_col_b), dtype=DTYPE, device=DEVICE).unsqueeze(1),
        epochs=800,
        lbfgs_iter=300,
    )
    with torch.no_grad():
        p_final_b = reconstruct_pee(model_b(xi_eval_b).cpu().numpy(), th_m_eval_b, phi_eval_b)
    final_err_b = float(np.max(np.abs(p_final_b - p_ode_b)))
    print(f"[Exp B: width=1000 km]  init_err={init_err_b:.3e} | adiab_err={adiab_err_b:.3e} | final_err={final_err_b:.3e} | train={train_s_b:.1f}s")
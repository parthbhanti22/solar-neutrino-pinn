import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from ode_baseline import (
    GEV_PER_EV,
    INV_KM_TO_GEV,
    DELTA_M2_GEV2,
    SIN_2THETA,
    COS_2THETA,
    V_CC_CORE_GEV,
    R_SUN_KM,
    solve_solar_neutrino,
)

# Force CPU so laptop stays predictable
DEVICE = torch.device("cpu")
R_MAX_KM = 1000.0
SCALE_XI = R_MAX_KM / INV_KM_TO_GEV  # d(r_GeV) / d(xi), where xi = r / R_MAX_KM


class FourierPINN(nn.Module):
    def __init__(self, hidden_dim: int = 64, n_freqs: int = 16, freq_scale: float = 15.0):
        super().__init__()
        self.register_buffer("B", torch.randn(1, n_freqs) * freq_scale)
        in_dim = 1 + 2 * n_freqs
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4),  # [ue, ve, ux, vx]
        )

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        # Hard-enforce initial condition at xi = 0: psi(0) = [1, 0, 0, 0]
        proj = xi @ self.B
        feat = torch.cat([xi, torch.sin(proj), torch.cos(proj)], dim=-1)
        out = self.net(feat)
        psi0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=xi.dtype, device=xi.device)
        return psi0 + xi * out


def compute_loss(model: nn.Module, xi: torch.Tensor, e_gev: float, eps_ee: float = 0.0):
    xi.requires_grad_(True)
    psi = model(xi)
    ue, ve, ux, vx = psi[:, 0:1], psi[:, 1:2], psi[:, 2:3], psi[:, 3:4]

    ones = torch.ones_like(ue)
    due = torch.autograd.grad(ue, xi, grad_outputs=ones, create_graph=True)[0]
    dve = torch.autograd.grad(ve, xi, grad_outputs=ones, create_graph=True)[0]
    dux = torch.autograd.grad(ux, xi, grad_outputs=ones, create_graph=True)[0]
    dvx = torch.autograd.grad(vx, xi, grad_outputs=ones, create_graph=True)[0]

    # Varying solar density profile along xi in [0, 1]
    r_norm = (xi * R_MAX_KM) / R_SUN_KM
    v_cc = V_CC_CORE_GEV * torch.exp(-10.5 * r_norm)

    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    h_ee = -vac_freq * COS_2THETA + 0.5 * v_cc * (1.0 + eps_ee)
    h_ex = vac_freq * SIN_2THETA

    # Dimensionless ODE residuals: d(psi)/d(xi) = SCALE_XI * rhs
    res_ue = due - SCALE_XI * (h_ee * ve + h_ex * vx)
    res_ve = dve - SCALE_XI * (-h_ee * ue - h_ex * ux)
    res_ux = dux - SCALE_XI * (h_ex * ve - h_ee * vx)
    res_vx = dvx - SCALE_XI * (-h_ex * ue + h_ee * ux)

    loss_ode = torch.mean(res_ue**2 + res_ve**2 + res_ux**2 + res_vx**2)
    norm = ue**2 + ve**2 + ux**2 + vx**2
    loss_norm = torch.mean((norm - 1.0) ** 2)
    return loss_ode + 10.0 * loss_norm


def train_seed(seed: int, energy_mev: float = 10.0, epochs: int = 1500, n_colloc: int = 384):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FourierPINN(hidden_dim=64, n_freqs=16, freq_scale=15.0).to(DEVICE)
    xi_colloc = torch.linspace(0.0, 1.0, n_colloc, device=DEVICE).unsqueeze(1)
    e_gev = energy_mev * 1e-3

    t0 = time.perf_counter()

    # Stage 1: Adam to get into the right basin
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = compute_loss(model, xi_colloc, e_gev=e_gev, eps_ee=0.0)
        loss.backward()
        optimizer.step()
        scheduler.step()

    # Stage 2: L-BFGS to polish the ODE residual
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=300,
        history_size=50,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad()
        loss = compute_loss(model, xi_colloc, e_gev=e_gev, eps_ee=0.0)
        loss.backward()
        return loss

    lbfgs.step(closure)

    train_s = time.perf_counter() - t0
    return model, train_s


if __name__ == "__main__":
    energy_mev = 10.0
    r_eval, p_ode, _, _ = solve_solar_neutrino(energy_mev=energy_mev, eps_ee=0.0, n_points=1000)
    xi_eval = torch.tensor(r_eval / R_MAX_KM, dtype=torch.float32, device=DEVICE).unsqueeze(1)

    max_errors, mses, train_times, infer_times = [], [], [], []
    best_p_pinn = None
    best_err = float("inf")

    for seed in [0, 1, 2]:
        model, train_s = train_seed(seed=seed, energy_mev=energy_mev, epochs=2000, n_colloc=256)

        t0 = time.perf_counter()
        with torch.no_grad():
            psi = model(xi_eval).cpu().numpy()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        p_pinn = psi[:, 0] ** 2 + psi[:, 1] ** 2
        err = np.abs(p_pinn - p_ode)
        max_err = float(np.max(err))
        mse = float(np.mean(err**2))

        max_errors.append(max_err)
        mses.append(mse)
        train_times.append(train_s)
        infer_times.append(infer_ms)

        if max_err < best_err:
            best_err = max_err
            best_p_pinn = p_pinn

        print(
            f"Seed {seed} | max_err={max_err:.3e} | mse={mse:.3e} "
            f"| train={train_s:.1f}s | infer={infer_ms:.2f}ms"
        )

    print(
        f"\nSummary (3 seeds): max_err mean={np.mean(max_errors):.3e} "
        f"(worst={np.max(max_errors):.3e}) | train mean={np.mean(train_times):.1f}s"
    )

    plt.figure(figsize=(8, 4.5))
    plt.plot(r_eval, p_ode, label="SciPy ODE (ground truth)", linewidth=2)
    plt.plot(r_eval, best_p_pinn, "--", label=f"PINN (best seed, max_err={best_err:.2e})", linewidth=1.8)
    plt.xlabel("r (km)")
    plt.ylabel("Survival Probability P_ee(r)")
    plt.title(f"PINN vs SciPy ODE (E = {energy_mev} MeV, 0–1000 km)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/pinn_vs_ode_10mev.png", dpi=150)
    print("Saved outputs/pinn_vs_ode_10mev.png")
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid

from difficulty_curve import core_oscillation_length_km, solve_ode_timed
from validate_envelope import SCALE, matter_params

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def precompute_phase(r_max_km: float, e_gev: float, r_targets: np.ndarray) -> np.ndarray:
    """Fast 1D integral Phi(r) = int_0^r SCALE * omega(r') dr' via fine trapezoid grid."""
    r_fine = np.linspace(0.0, r_max_km, 20001)
    omega_fine, _, _ = matter_params(r_fine, e_gev)
    phi_fine = cumulative_trapezoid(SCALE * omega_fine, r_fine, initial=0.0)
    return np.interp(r_targets, r_fine, phi_fine)


class EnvelopePINN(nn.Module):
    def __init__(self, a0: np.ndarray, hidden_dim: int = 32):
        super().__init__()
        self.register_buffer("a0", torch.tensor(a0, dtype=DTYPE))
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4),  # [a1r, a1i, a2r, a2i]
        )

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        # Hard-enforce initial condition at xi = 0
        return self.a0 + xi * self.net(xi)


def envelope_loss(
    model: nn.Module,
    xi: torch.Tensor,
    r_max_km: float,
    dth_m_t: torch.Tensor,
    cos2phi_t: torch.Tensor,
    sin2phi_t: torch.Tensor,
):
    xi.requires_grad_(True)
    a = model(xi)
    a1r, a1i, a2r, a2i = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]

    ones = torch.ones_like(a1r)
    da1r = torch.autograd.grad(a1r, xi, grad_outputs=ones, create_graph=True)[0]
    da1i = torch.autograd.grad(a1i, xi, grad_outputs=ones, create_graph=True)[0]
    da2r = torch.autograd.grad(a2r, xi, grad_outputs=ones, create_graph=True)[0]
    da2i = torch.autograd.grad(a2i, xi, grad_outputs=ones, create_graph=True)[0]

    # Exact envelope ODE in normalized coordinate xi = r / r_max_km
    rhs_a1r = -r_max_km * dth_m_t * (cos2phi_t * a2r + sin2phi_t * a2i)
    rhs_a1i = -r_max_km * dth_m_t * (cos2phi_t * a2i - sin2phi_t * a2r)
    rhs_a2r =  r_max_km * dth_m_t * (cos2phi_t * a1r - sin2phi_t * a1i)
    rhs_a2i =  r_max_km * dth_m_t * (cos2phi_t * a1i + sin2phi_t * a1r)

    loss_ode = torch.mean(
        (da1r - rhs_a1r) ** 2
        + (da1i - rhs_a1i) ** 2
        + (da2r - rhs_a2r) ** 2
        + (da2i - rhs_a2i) ** 2
    )
    norm = a1r**2 + a1i**2 + a2r**2 + a2i**2
    loss_norm = torch.mean((norm - 1.0) ** 2)
    return loss_ode + 10.0 * loss_norm


def reconstruct_pee(a_np: np.ndarray, th_m: np.ndarray, phi: np.ndarray) -> np.ndarray:
    a1 = a_np[:, 0] + 1j * a_np[:, 1]
    a2 = a_np[:, 2] + 1j * a_np[:, 3]
    nu_e = np.cos(th_m) * a1 * np.exp(1j * phi) + np.sin(th_m) * a2 * np.exp(-1j * phi)
    return np.abs(nu_e) ** 2


def train_envelope_pinn(seed: int, r_max_km: float, e_gev: float, n_colloc: int = 512, epochs: int = 500):
    torch.manual_seed(seed)
    np.random.seed(seed)

    _, th_m0, _ = matter_params(0.0, e_gev)
    a0 = np.array([np.cos(th_m0), 0.0, np.sin(th_m0), 0.0], dtype=np.float64)

    r_colloc = np.linspace(0.0, r_max_km, n_colloc)
    _, _, dth_m_col = matter_params(r_colloc, e_gev)
    phi_col = precompute_phase(r_max_km, e_gev, r_colloc)

    xi_col = torch.tensor(r_colloc / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)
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
    energy_mev = 2.0
    e_gev = energy_mev * 1e-3
    l_osc = core_oscillation_length_km(e_gev)

    n_osc_list = [10, 50, 100]
    seeds = [0, 1, 2]
    rows = []

    print(f"Envelope PINN | E = {energy_mev} MeV (MSW resonance at ~3018 km)\n")
    print(
        f"{'N_osc':>5} | {'R_max(km)':>9} | {'PINN max_err':>12} | {'Worst seed':>10} "
        f"| {'Adiab err':>10} | {'ODE(ms)':>8} | {'Train(s)':>8}"
    )
    print("-" * 78)

    plot_data = None
    for n_osc in n_osc_list:
        r_max_km = n_osc * l_osc
        n_colloc = max(512, 20 * n_osc)
        n_eval = max(1000, 40 * n_osc)

        r_eval, p_ode, ode_ms = solve_ode_timed(r_max_km, e_gev, n_eval=n_eval, repeats=3)
        _, th_m_eval, _ = matter_params(r_eval, e_gev)
        phi_eval = precompute_phase(r_max_km, e_gev, r_eval)
        xi_eval = torch.tensor(r_eval / r_max_km, dtype=DTYPE, device=DEVICE).unsqueeze(1)

        max_errs, train_times = [], []
        best_p, best_err = None, float("inf")
        adiab_err = None

        for seed in seeds:
            model, a0, train_s = train_envelope_pinn(seed, r_max_km, e_gev, n_colloc=n_colloc)
            with torch.no_grad():
                a_pred = model(xi_eval).cpu().numpy()
            p_pinn = reconstruct_pee(a_pred, th_m_eval, phi_eval)
            err = float(np.max(np.abs(p_pinn - p_ode)))
            max_errs.append(err)
            train_times.append(train_s)

            if err < best_err:
                best_err, best_p = err, p_pinn

            if adiab_err is None:
                a_adiab = np.tile(a0, (len(r_eval), 1))
                p_adiab = reconstruct_pee(a_adiab, th_m_eval, phi_eval)
                adiab_err = float(np.max(np.abs(p_adiab - p_ode)))

        if n_osc == 50:
            plot_data = (r_eval, p_ode, best_p, best_err)

        row = {
            "energy_mev": energy_mev,
            "n_osc": n_osc,
            "r_max_km": r_max_km,
            "pinn_max_err_mean": float(np.mean(max_errs)),
            "pinn_max_err_worst": float(np.max(max_errs)),
            "adiabatic_max_err": adiab_err,
            "ode_ms": ode_ms,
            "train_s": float(np.mean(train_times)),
        }
        rows.append(row)
        print(
            f"{n_osc:5d} | {r_max_km:9.1f} | {row['pinn_max_err_mean']:12.3e} | {row['pinn_max_err_worst']:10.3e} "
            f"| {adiab_err:10.3e} | {ode_ms:8.2f} | {row['train_s']:8.1f}"
        )

    with open("outputs/envelope_2mev.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if plot_data is not None:
        r_eval, p_ode, best_p, best_err = plot_data
        plt.figure(figsize=(9, 4))
        plt.plot(r_eval, p_ode, label="SciPy ODE", linewidth=1.2)
        plt.plot(r_eval, best_p, "--", label=f"Envelope PINN (max_err={best_err:.2e})", linewidth=1.0)
        plt.axvline(3018.4, color="red", linestyle=":", label="MSW resonance (~3018 km)")
        plt.xlabel("r (km)")
        plt.ylabel("P_ee(r)")
        plt.title("Envelope PINN Crossing 2.0 MeV Solar MSW Resonance (N_osc = 50)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("outputs/envelope_2mev_n50.png", dpi=150)

    print("\nSaved outputs/envelope_2mev.csv and outputs/envelope_2mev_n50.png")
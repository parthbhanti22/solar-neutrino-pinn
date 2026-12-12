import argparse
import csv
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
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

DEVICE = torch.device("cpu")


def core_oscillation_length_km(e_gev: float) -> float:
    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    h_ee = -vac_freq * COS_2THETA + 0.5 * V_CC_CORE_GEV
    h_ex = vac_freq * SIN_2THETA
    omega_gev = np.sqrt(h_ee**2 + h_ex**2)
    return float((np.pi / omega_gev) * INV_KM_TO_GEV)


def solve_ode_timed(r_max_km: float, e_gev: float, n_eval: int, repeats: int = 3):
    r_eval = np.linspace(0.0, r_max_km, n_eval)
    y0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    times = []
    sol = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        sol = solve_ivp(
            fun=lambda r, y: rhs(r, y, e_gev=e_gev, eps_ee=0.0),
            t_span=(0.0, r_max_km),
            y0=y0,
            method="DOP853",
            t_eval=r_eval,
            rtol=1e-8,
            atol=1e-10,
        )
        times.append((time.perf_counter() - t0) * 1000.0)
    p_ode = sol.y[0] ** 2 + sol.y[1] ** 2
    return r_eval, p_ode, float(np.mean(times))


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
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        proj = xi @ self.B
        feat = torch.cat([xi, torch.sin(proj), torch.cos(proj)], dim=-1)
        out = self.net(feat)
        psi0 = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=xi.dtype, device=xi.device)
        return psi0 + xi * out


def compute_loss(model: nn.Module, xi: torch.Tensor, r_max_km: float, e_gev: float):
    xi.requires_grad_(True)
    psi = model(xi)
    ue, ve, ux, vx = psi[:, 0:1], psi[:, 1:2], psi[:, 2:3], psi[:, 3:4]

    ones = torch.ones_like(ue)
    due = torch.autograd.grad(ue, xi, grad_outputs=ones, create_graph=True)[0]
    dve = torch.autograd.grad(ve, xi, grad_outputs=ones, create_graph=True)[0]
    dux = torch.autograd.grad(ux, xi, grad_outputs=ones, create_graph=True)[0]
    dvx = torch.autograd.grad(vx, xi, grad_outputs=ones, create_graph=True)[0]

    r_norm = (xi * r_max_km) / R_SUN_KM
    v_cc = V_CC_CORE_GEV * torch.exp(-10.5 * r_norm)

    vac_freq = DELTA_M2_GEV2 / (4.0 * e_gev)
    h_ee = -vac_freq * COS_2THETA + 0.5 * v_cc
    h_ex = vac_freq * SIN_2THETA
    scale_xi = r_max_km / INV_KM_TO_GEV

    res_ue = due - scale_xi * (h_ee * ve + h_ex * vx)
    res_ve = dve - scale_xi * (-h_ee * ue - h_ex * ux)
    res_ux = dux - scale_xi * (h_ex * ve - h_ee * vx)
    res_vx = dvx - scale_xi * (-h_ex * ue + h_ee * ux)

    loss_ode = torch.mean(res_ue**2 + res_ve**2 + res_ux**2 + res_vx**2)
    norm = ue**2 + ve**2 + ux**2 + vx**2
    loss_norm = torch.mean((norm - 1.0) ** 2)
    return loss_ode + 10.0 * loss_norm


def train_pinn(seed: int, r_max_km: float, e_gev: float, freq_scale: float, epochs: int = 1200, n_colloc: int = 512):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FourierPINN(hidden_dim=64, n_freqs=16, freq_scale=freq_scale).to(DEVICE)
    xi_colloc = torch.linspace(0.0, 1.0, n_colloc, device=DEVICE).unsqueeze(1)

    t0 = time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        opt.zero_grad()
        loss = compute_loss(model, xi_colloc, r_max_km, e_gev)
        loss.backward()
        opt.step()
        sched.step()

    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=250, history_size=50, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs.zero_grad()
        loss = compute_loss(model, xi_colloc, r_max_km, e_gev)
        loss.backward()
        return loss

    lbfgs.step(closure)
    train_s = time.perf_counter() - t0
    return model, train_s


def run_sweep(energy_mev: float, mode: str):
    e_gev = energy_mev * 1e-3
    l_osc_km = core_oscillation_length_km(e_gev)
    print(f"\n=== Energy = {energy_mev} MeV | Mode = {mode} | L_osc(0) = {l_osc_km:.2f} km ===")

    n_osc_list = [2, 5, 10, 50, 100]
    seeds = [0, 1, 2]
    rows = []

    print(
        f"{'N_osc':>5} | {'R_max(km)':>9} | {'N_col':>5} | {'f_scale':>7} | {'max_err(mean)':>13} "
        f"| {'ODE(ms)':>8} | {'Train(s)':>8} | {'BreakEven':>9}"
    )
    print("-" * 86)

    for n_osc in n_osc_list:
        r_max_km = n_osc * l_osc_km
        n_colloc = max(512, 20 * n_osc)
        freq_scale = 15.0 if mode == "fixed" else float(2.0 * np.pi * n_osc)
        n_eval = max(1000, 40 * n_osc)

        r_eval, p_ode, ode_ms = solve_ode_timed(r_max_km, e_gev=e_gev, n_eval=n_eval, repeats=3)
        xi_eval = torch.tensor(r_eval / r_max_km, dtype=torch.float32, device=DEVICE).unsqueeze(1)

        max_errs, train_times, infer_times = [], [], []
        for seed in seeds:
            model, train_s = train_pinn(
                seed, r_max_km, e_gev, freq_scale=freq_scale, n_colloc=n_colloc
            )
            t0 = time.perf_counter()
            with torch.no_grad():
                psi = model(xi_eval).cpu().numpy()
            infer_ms = (time.perf_counter() - t0) * 1000.0

            p_pinn = psi[:, 0] ** 2 + psi[:, 1] ** 2
            max_errs.append(float(np.max(np.abs(p_pinn - p_ode))))
            train_times.append(train_s)
            infer_times.append(infer_ms)

        mean_train_s = float(np.mean(train_times))
        break_even = (mean_train_s * 1000.0) / max(ode_ms, 1e-6)

        row = {
            "energy_mev": energy_mev,
            "mode": mode,
            "n_osc": n_osc,
            "r_max_km": r_max_km,
            "n_colloc": n_colloc,
            "freq_scale": freq_scale,
            "max_err_mean": float(np.mean(max_errs)),
            "max_err_worst": float(np.max(max_errs)),
            "ode_ms": ode_ms,
            "train_s": mean_train_s,
            "infer_ms": float(np.mean(infer_times)),
            "break_even_solves": break_even,
        }
        rows.append(row)
        print(
            f"{n_osc:5d} | {r_max_km:9.1f} | {n_colloc:5d} | {freq_scale:7.1f} | {row['max_err_mean']:13.3e} "
            f"| {ode_ms:8.2f} | {mean_train_s:8.1f} | {break_even:9.0f}"
        )

    tag = f"{int(energy_mev)}mev_{mode}"
    csv_path = f"outputs/difficulty_{tag}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {csv_path}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--energy", type=float, default=10.0, help="Neutrino energy in MeV (e.g. 10.0 or 2.0)")
    parser.add_argument("--mode", choices=["fixed", "matched", "both"], default="both")
    args = parser.parse_args()

    modes = ["fixed", "matched"] if args.mode == "both" else [args.mode]
    all_rows = {}
    for m in modes:
        all_rows[m] = run_sweep(args.energy, m)

    if len(modes) == 2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m, style in [("fixed", "o-"), ("matched", "s--")]:
            ns = [r["n_osc"] for r in all_rows[m]]
            errs = [r["max_err_mean"] for r in all_rows[m]]
            ax.loglog(ns, errs, style, label=f"{m} freq_scale (mean max err)")
        ax.axhline(1e-2, color="red", linestyle=":", label="Target (1e-2)")
        ax.set_xlabel("Number of Oscillations (N_osc)")
        ax.set_ylabel("Max |P_ee(PINN) - P_ee(ODE)|")
        ax.set_title(f"PINN Failure Boundary at E = {args.energy} MeV (Fixed vs Matched Freq)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        plt.tight_layout()
        out_png = f"outputs/difficulty_{int(args.energy)}mev.png"
        plt.savefig(out_png, dpi=150)
        print(f"Saved {out_png}")
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from ode_baseline import (
    INV_KM_TO_GEV,
    DELTA_M2_GEV2,
    SIN_2THETA,
    COS_2THETA,
    V_CC_CORE_GEV,
    R_SUN_KM,
)
from difficulty_curve import FourierPINN, core_oscillation_length_km, solve_ode_timed

DEVICE = torch.device("cpu")


def causal_loss(
    model: nn.Module,
    xi: torch.Tensor,
    r_max_km: float,
    e_gev: float,
    n_chunks: int = 16,
    causal_eps: float = 1.0,
):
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
    norm_c = (scale_xi * vac_freq) ** 2

    res_ue = due - scale_xi * (h_ee * ve + h_ex * vx)
    res_ve = dve - scale_xi * (-h_ee * ue - h_ex * ux)
    res_ux = dux - scale_xi * (h_ex * ve - h_ee * vx)
    res_vx = dvx - scale_xi * (-h_ex * ue + h_ee * ux)

    # Normalized per-point ODE + norm residual
    pt_ode = (res_ue**2 + res_ve**2 + res_ux**2 + res_vx**2).squeeze(-1) / norm_c
    pt_norm = ((ue**2 + ve**2 + ux**2 + vx**2 - 1.0) ** 2).squeeze(-1)
    pt_loss = pt_ode + 10.0 * pt_norm

    # Split into sequential chunks along xi in [0, 1]
    chunks = torch.chunk(pt_loss, n_chunks)
    chunk_losses = torch.stack([c.mean() for c in chunks])

    # Causal weights (detached so gradients flow through residuals, not weights)
    with torch.no_grad():
        cum_loss = torch.cumsum(chunk_losses, dim=0) - chunk_losses
        weights = torch.exp(-causal_eps * cum_loss)

    return torch.mean(weights * chunk_losses), float(weights[-1].item())


def train_causal_pinn(
    seed: int,
    r_max_km: float,
    e_gev: float,
    freq_scale: float = 15.0,
    epochs: int = 2000,
    n_colloc: int = 512,
    n_chunks: int = 16,
    causal_eps: float = 1.0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = FourierPINN(hidden_dim=64, n_freqs=16, freq_scale=freq_scale).to(DEVICE)
    n_colloc = (n_colloc // n_chunks) * n_chunks
    xi_colloc = torch.linspace(0.0, 1.0, n_colloc, device=DEVICE).unsqueeze(1)

    t0 = time.perf_counter()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    w_end = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        loss, w_end = causal_loss(model, xi_colloc, r_max_km, e_gev, n_chunks=n_chunks, causal_eps=causal_eps)
        loss.backward()
        opt.step()
        sched.step()
    adam_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=300,
        history_size=50,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure():
        lbfgs.zero_grad()
        loss, _ = causal_loss(model, xi_colloc, r_max_km, e_gev, n_chunks=n_chunks, causal_eps=0.0)
        loss.backward()
        return loss

    lbfgs.step(closure)
    lbfgs_s = time.perf_counter() - t1
    return model, adam_s, lbfgs_s, w_end


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--energy", type=float, default=10.0)
    parser.add_argument("--n_osc", type=int, default=10)
    parser.add_argument("--eps", type=float, default=1.0, help="Causal weight decay parameter")
    args = parser.parse_args()

    e_gev = args.energy * 1e-3
    l_osc = core_oscillation_length_km(e_gev)
    r_max_km = args.n_osc * l_osc
    n_colloc = max(512, 20 * args.n_osc)
    n_eval = max(1000, 40 * args.n_osc)

    r_eval, p_ode, ode_ms = solve_ode_timed(r_max_km, e_gev, n_eval=n_eval, repeats=3)
    xi_eval = torch.tensor(r_eval / r_max_km, dtype=torch.float32, device=DEVICE).unsqueeze(1)

    print(f"Causal PINN | E={args.energy} MeV | N_osc={args.n_osc} | R_max={r_max_km:.1f} km | eps={args.eps}")
    max_errs = []
    best_p, best_err = None, float("inf")

    for seed in [0, 1, 2]:
        model, adam_s, lbfgs_s, w_end = train_causal_pinn(
            seed, r_max_km, e_gev, freq_scale=15.0, n_colloc=n_colloc, causal_eps=args.eps
        )
        with torch.no_grad():
            psi = model(xi_eval).cpu().numpy()
        p_pinn = psi[:, 0] ** 2 + psi[:, 1] ** 2
        max_err = float(np.max(np.abs(p_pinn - p_ode)))
        max_errs.append(max_err)
        if max_err < best_err:
            best_err, best_p = max_err, p_pinn
        print(
            f"  Seed {seed} | max_err={max_err:.3e} | w_end={w_end:.2f} "
            f"| adam={adam_s:.1f}s | lbfgs={lbfgs_s:.1f}s"
        )

    print(f"Summary: mean max_err={np.mean(max_errs):.3e} (worst={np.max(max_errs):.3e}) | ODE={ode_ms:.2f}ms")

    plt.figure(figsize=(8, 4))
    plt.plot(r_eval, p_ode, label="ODE", linewidth=1.8)
    plt.plot(r_eval, best_p, "--", label=f"Causal PINN (best max_err={best_err:.2e})", linewidth=1.5)
    plt.title(f"Causal PINN vs ODE (E={args.energy} MeV, N_osc={args.n_osc}, eps={args.eps})")
    plt.xlabel("r (km)")
    plt.ylabel("P_ee(r)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out = f"outputs/causal_{int(args.energy)}mev_n{args.n_osc}_eps{args.eps:g}.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")
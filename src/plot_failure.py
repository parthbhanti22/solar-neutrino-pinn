import torch
import matplotlib.pyplot as plt
from difficulty_curve import train_pinn, solve_ode_timed, core_oscillation_length_km

E = 10.0
e_gev = E * 1e-3
L = core_oscillation_length_km(e_gev)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, N in zip(axes, [5, 10]):
    rmax = N * L
    r, p_ode, _ = solve_ode_timed(rmax, e_gev, n_eval=1000, repeats=1)
    model, _ = train_pinn(0, rmax, e_gev, freq_scale=15.0, n_colloc=512)
    xi = torch.tensor(r / rmax, dtype=torch.float32).unsqueeze(1)
    with torch.no_grad():
        psi = model(xi).numpy()
    p_pinn = psi[:, 0] ** 2 + psi[:, 1] ** 2

    ax.plot(r, p_ode, label="ODE", linewidth=1.8)
    ax.plot(r, p_pinn, "--", label="PINN", linewidth=1.5)
    ax.set_title(f"N_osc = {N}")
    ax.set_xlabel("r (km)")
    ax.set_ylabel("P_ee(r)")
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig("outputs/failure_modes.png", dpi=150)
print("Saved outputs/failure_modes.png")
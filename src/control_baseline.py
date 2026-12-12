import time
import numpy as np
import torch
from difficulty_curve import train_pinn, solve_ode_timed, core_oscillation_length_km

if __name__ == "__main__":
    e_gev = 10.0 * 1e-3
    rmax = 10 * core_oscillation_length_km(e_gev)
    r, p_ode, ode_ms = solve_ode_timed(rmax, e_gev, n_eval=1000, repeats=1)
    xi = torch.tensor(r / rmax, dtype=torch.float32).unsqueeze(1)

    print(f"Control Baseline | E=10.0 MeV | N_osc=10 | R_max={rmax:.1f} km | epochs=2000")
    max_errs = []
    for seed in [0, 1, 2]:
        model, train_s = train_pinn(seed, rmax, e_gev, freq_scale=15.0, epochs=2000, n_colloc=512)
        with torch.no_grad():
            psi = model(xi).numpy()
        p_pinn = psi[:, 0] ** 2 + psi[:, 1] ** 2
        max_err = float(np.max(np.abs(p_pinn - p_ode)))
        max_errs.append(max_err)
        print(f"  Seed {seed} | max_err={max_err:.3e} | train={train_s:.1f}s")

    print(f"Summary: mean max_err={np.mean(max_errs):.3e} (worst={np.max(max_errs):.3e}) | ODE={ode_ms:.2f}ms")
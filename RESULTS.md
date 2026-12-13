# Experiment Results Log

**Hardware & Software:** Intel Core i3 (10th Gen), 8 GB RAM, WSL2 (Debian), CPU-only PyTorch, SciPy `solve_ivp` (`DOP853`).
**Target Accuracy Threshold:** $\max_r |P_{ee}^{\text{PINN}}(r) - P_{ee}^{\text{ODE}}(r)| < 10^{-2}$ across 3 seeds (`0, 1, 2`).

---

## 1. Reference ODE Solver Validation
| Check | Energy | Metric | Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| Constant-matter analytic check | 1.0 MeV | max error / runtime | `9.79e-10` / `50.23 ms` | Pass |
| Constant-matter analytic check | 5.0 MeV | max error / runtime | `5.39e-10` / `14.31 ms` | Pass |
| Constant-matter analytic check | 10.0 MeV | max error / runtime | `5.41e-10` / `13.68 ms` | Pass |
| Independent vacuum check ($\hbar c$) | 10.0 MeV | $L_{\text{vac}}$ / $\min P_{ee}$ / max error | `330.62 km` / `0.150001` / `1.77e-09` | Pass |

---

## 2. Single-Curve PINN Baseline (`E = 10.0 MeV`, `0–1000 km`, 3 seeds)
| Optimizer | Mean `max_err` | Worst-Seed `max_err` | Mean Train Time | Mean Infer Time |
| :--- | :--- | :--- | :--- | :--- |
| Adam only (`2000` epochs) | `6.70e-02` | `8.56e-02` | `16.2 s` | `1.34 ms` |
| Adam (`1500`) + L-BFGS (`300`) | `3.62e-03` | `6.62e-03` | `16.2 s` | `1.46 ms` |

---

## 3. Oscillation-Count Difficulty Curve (`1200` Adam + `250` L-BFGS, 3 seeds)
*Collocation points scaled as `n_colloc = max(512, 20 * N_osc)`. Break-even = `train_time / ode_time` (only meaningful where PINN meets accuracy target).*

### E = 2.0 MeV (`L_osc(0) = 71.71 km`; MSW resonance at ~3,018 km)
| $N_{\text{osc}}$ | $R_{\max}$ (km) | `N_col` | Fixed `max_err` (mean / worst) | Matched `max_err` (mean / worst) | `solve_ivp` (ms) | Train (s) | Break-Even (Fixed) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 143.4 | 512 | `3.32e-04` / `4.44e-04` | `3.22e-04` / `3.63e-04` | `4.72` | `15.1` | ~3,194 |
| 5 | 358.5 | 512 | `3.18e-03` / `4.13e-03` | `1.08e-02` / `1.56e-02` | `14.35` | `14.1` | ~985 |
| 10 | 717.1 | 512 | `6.87e-01` / `9.99e-01` | `1.03e+00` / `1.06e+00` | `22.89` | `14.0` | — (failed) |
| 50 | 3585.4 | 1000 | `1.00e+00` / `1.00e+00` | `1.00e+00` / `1.00e+00` | `115.75` | `22.6` | — (failed) |
| 100 | 7170.9 | 2000 | `1.00e+00` / `1.00e+00` | `1.00e+00` / `1.00e+00` | `147.76` | `43.4` | — (failed) |

### E = 10.0 MeV (`L_osc(0) = 175.79 km`)
| $N_{\text{osc}}$ | $R_{\max}$ (km) | `N_col` | Fixed `max_err` (mean / worst) | Matched `max_err` (mean / worst) | `solve_ivp` (ms) | Train (s) | Break-Even (Fixed) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 2 | 351.6 | 512 | `3.96e-04` / `4.88e-04` | `3.00e-04` / `4.47e-04` | `4.87` | `21.9` | ~4,498 |
| 5 | 878.9 | 512 | `3.61e-03` / `5.56e-03` | `1.06e-02` / `1.69e-02` | `16.83` | `18.5` | ~1,099 |
| 10 | 1757.9 | 512 | `5.16e-01` / `9.50e-01` | `7.35e-01` / `8.56e-01` | `27.53` | `17.7` | — (failed) |
| 50 | 8789.3 | 1000 | `1.00e+00` / `1.00e+00` | `1.00e+00` / `1.00e+00` | `91.98` | `26.5` | — (failed) |
| 100 | 17578.6 | 2000 | `1.00e+00` / `1.00e+00` | `1.00e+00` / `1.00e+00` | `150.23` | `49.2` | — (failed) |

---

## 4. Causal Training vs. Fair Control (`E = 10.0 MeV`, `N_osc = 10`, `2000` Adam, 3 seeds)
| Method | Mean `max_err` | Worst-Seed `max_err` | `w_end` (Adam) | Train Time | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Control Baseline (non-causal) | `1.39e-01` | `2.46e-01` | — | `20.7–23.8 s` | Failed (`> 1e-2`) |
| Causal PINN (`eps = 1.0`) | `2.54e-02` | `2.83e-02` | `0.84–0.90` | `~24–26 s` | Improved (~5.5×), still `> 1e-2` |
| Causal PINN (`eps = 10.0`) | `1.60e-01` | `2.83e-01` | `0.00–0.46` | `~24–35 s` | Failed (weights stalled) |
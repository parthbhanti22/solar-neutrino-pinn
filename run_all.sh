#!/usr/bin/env bash
set -e

mkdir -p outputs
echo "=== Hardware & Environment ==="
lscpu | grep "Model name" || true
python3 -c "import torch, scipy, numpy; print(f'PyTorch {torch.__version__} | SciPy {scipy.__version__} | NumPy {numpy.__version__}')"

echo "=== 1. ODE & Envelope Validation ==="
python3 src/validate_vacuum.py
python3 src/validate_envelope.py

echo "=== 2. Difficulty Curves ==="
python3 src/difficulty_curve.py --energy 2.0 --mode both
python3 src/difficulty_curve.py --energy 10.0 --mode both

echo "=== 3. Causal vs. Control (N_osc = 10) ==="
python3 src/control_baseline.py
python3 src/causal_pinn.py --energy 10.0 --n_osc 10 --eps 1.0
python3 src/causal_pinn.py --energy 10.0 --n_osc 10 --eps 10.0

echo "=== 4. Envelope PINN (2 MeV) ==="
python3 src/envelope_pinn.py

echo "=== 5. Experiment A (5 MeV Full MSW) & Experiment B (Non-Adiabatic Toy) ==="
python3 src/exp_a_full_msw.py
python3 src/exp_b_non_adiabatic.py

echo "=== All runs complete ==="
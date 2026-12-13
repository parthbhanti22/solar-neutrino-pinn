#!/usr/bin/env bash
set -e

mkdir -p outputs
backup() {
  if [ -n "${DRIVE_DIR:-}" ]; then
    mkdir -p "$DRIVE_DIR"
    cp -r outputs/* "$DRIVE_DIR/" 2>/dev/null || true
  fi
}

echo "=== Hardware & Environment ==="
lscpu | grep "Model name" || true
python3 -c "import torch, scipy, numpy; print(f'PyTorch {torch.__version__} | SciPy {scipy.__version__} | NumPy {numpy.__version__}')"

echo "=== 1. ODE & Envelope Validation ==="
python3 src/validate_vacuum.py
python3 src/validate_envelope.py
backup

echo "=== 2. Single-Curve Baseline & Failure Modes ==="
python3 src/pinn_one_curve.py
python3 src/plot_failure.py
backup

echo "=== 3. Difficulty Curves ==="
python3 src/difficulty_curve.py --energy 2.0 --mode both
backup
python3 src/difficulty_curve.py --energy 10.0 --mode both
backup

echo "=== 4. Causal vs. Control (N_osc = 10) ==="
python3 src/control_baseline.py
python3 src/causal_pinn.py --energy 10.0 --n_osc 10 --eps 1.0
python3 src/causal_pinn.py --energy 10.0 --n_osc 10 --eps 10.0
backup

echo "=== 5. Envelope PINN (2 MeV) ==="
python3 src/envelope_pinn.py
backup

echo "=== 6. Experiment A, Experiment B, & Zero-Init Diagnostic ==="
python3 src/exp_a_full_msw.py
backup
python3 src/exp_b_non_adiabatic.py
backup
python3 src/diag_zero_init.py
backup

echo "=== All runs complete ==="
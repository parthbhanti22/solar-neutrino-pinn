import numpy as np
from validate_envelope import matter_params, rhs_envelope

e_gev = 5.0e-3
rng = np.random.default_rng(0)
worst = 0.0

for r in [500.0, 20000.0, 63785.0, 120000.0]:
    a = rng.normal(size=4)
    phi = rng.uniform(0.0, 50.0)
    ref = np.array(rhs_envelope(r, [*a, phi], e_gev=e_gev))[:4]  # validated ODE

    _, _, dth = matter_params(r, e_gev)
    a1r, a1i, a2r, a2i = a
    c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
    mine = np.array([  # formulas from envelope_loss
        -dth * (c2 * a2r + s2 * a2i),
        -dth * (c2 * a2i - s2 * a2r),
         dth * (c2 * a1r - s2 * a1i),
         dth * (c2 * a1i + s2 * a1r),
    ])
    worst = max(worst, float(np.max(np.abs(ref - mine))))

print("max difference:", worst)
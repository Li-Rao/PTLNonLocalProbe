"""
Verify exact_qfi.py against direct small-N exact diagonalization (N <= 8)
and the analytical two-spin local identity Eq. (C4).
"""

import math
import numpy as np

from exact_qfi import (
    build_probes,
    ed_qfi,
    eval_qfi,
    maximize_phi,
    prep_couplings,
    probe_weights,
    qfi_harmonics_all,
)


def main():
    cases = [
        (2, 0.5, 0.0),
        (2, 0.5, 0.31),
        (3, 1.5, 0.17),
        (4, 2.5, 0.63),
        (6, 3.5, 0.31),
        (8, 0.5, 0.17),
    ]
    angles = [0.0, 0.2, math.pi / 4, math.pi / 2, 1.3]

    max_err = 0.0
    n_checks = 0
    for N, alpha, t in cases:
        J = prep_couplings(N, alpha)
        probes = build_probes(N)
        g_stack = np.stack([p["g"] for p in probes[1:]], axis=0)
        coeffs = qfi_harmonics_all(J, g_stack, t)
        qfi_opt, phi_opt = maximize_phi(coeffs)

        for idx, p in enumerate(probes):
            # Check fixed angles and the optimized angle against ED
            for phi in angles + [float(phi_opt[idx])]:
                val_exact = float(eval_qfi(coeffs[idx], phi))
                val_ed = ed_qfi(J, p["g"], t, phi)
                err = abs(val_exact - val_ed)
                max_err = max(max_err, err)
                assert err < 1e-11, f"Mismatch at N={N}, alpha={alpha}, t={t}, {p['id']}: {err}"
                n_checks += 1

            # Check initial-state QFI at t = 0
            if t == 0.0:
                f0 = probe_weights(N, p)["F0"]
                assert abs(qfi_opt[idx] - f0) < 1e-12

    # Two-spin local identity (Eq. C4): I_Q(t) = 2 + 2 |sin(J_12 t / 2)|
    max_id_err = 0.0
    for alpha in (0.5, 1.0, 1.5):
        J = prep_couplings(2, alpha)
        probes = build_probes(2)
        g_stack = np.stack([p["g"] for p in probes[1:]], axis=0)
        for t in (0.0, 0.0125, 0.31, 1.0, 4.0):
            coeffs = qfi_harmonics_all(J, g_stack, t)
            qfi_loc, _ = maximize_phi(coeffs[0])
            expected = 2.0 + 2.0 * abs(math.sin(0.5 * J[0, 1] * t))
            err = abs(qfi_loc - expected)
            max_id_err = max(max_id_err, err)
            assert err < 1e-12

    print(f"ED check passed ({n_checks} comparisons, max error = {max_err:.2e})")
    print(f"Two-spin identity check passed (max error = {max_id_err:.2e})")


if __name__ == "__main__":
    main()

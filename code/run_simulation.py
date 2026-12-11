"""
Generate exact QFI trajectories for the 1D Ising chain and save to data/raw/.

Note: each time point scales as O(N^4), so running N = 120..200 on the full
321-point grid takes substantial CPU time; precomputed data are already in data/raw/.
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from exact_qfi import (
    BETAS,
    ETAS,
    MAIN_SIZES,
    build_probes,
    maximize_phi,
    param_tag,
    prep_couplings,
    qfi_harmonics_all,
)

# Simulation settings (change as needed)
SIZES = MAIN_SIZES          # [40, 60, 80, 100, 120, 160, 200]
ALPHAS = [0.5]
T_MAX = 4.0
DT = 0.0125
N_WORKERS = 4               # number of parallel processes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "raw")


def _eval_one(args):
    N, alpha, t = args
    J = prep_couplings(N, alpha)
    probes = build_probes(N)
    g_stack = np.stack([p["g"] for p in probes[1:]], axis=0)
    coeffs = qfi_harmonics_all(J, g_stack, t)
    qfi, phi = maximize_phi(coeffs)
    return t, coeffs, qfi, phi


def simulate_case(N, alpha, times, out_dir=OUT_DIR, n_workers=N_WORKERS):
    os.makedirs(out_dir, exist_ok=True)
    probes = build_probes(N)
    probe_ids = np.array([p["id"] for p in probes])
    tasks = [(N, alpha, float(t)) for t in times]

    t0 = time.time()
    if n_workers <= 1:
        results = [_eval_one(task) for task in tasks]
    else:
        # Warm up Numba JIT once before spawning workers
        _eval_one((4, alpha, 0.1))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_eval_one, tasks))

    results.sort(key=lambda x: x[0])
    out_path = os.path.join(out_dir, f"N{N:03d}_alpha{param_tag(alpha)}.npz")
    np.savez_compressed(
        out_path,
        times=np.array([r[0] for r in results]),
        coefficients=np.stack([r[1] for r in results]),
        qfi=np.stack([r[2] for r in results]),
        phi=np.stack([r[3] for r in results]),
        probe_ids=probe_ids,
        N=np.int64(N),
        alpha=np.float64(alpha),
        eta_values=np.array(ETAS),
        beta_values=np.array(BETAS),
    )
    print(f"Saved {out_path} ({len(times)} points, {time.time() - t0:.1f} s)")


if __name__ == "__main__":
    n_steps = int(round(T_MAX / DT))
    t_grid = np.round(np.arange(n_steps + 1) * DT, 12)
    for alpha in ALPHAS:
        for N in SIZES:
            simulate_case(N, alpha, t_grid)

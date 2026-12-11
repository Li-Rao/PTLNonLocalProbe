"""
Exact QFI calculation for 1D long-range Ising preparation and two-body probes.

Spin convention: S = sigma / 2, hbar = 1.
Preparation Hamiltonian: H_e = sum_{i<j} J_ij S_i^z S_j^z, initial state |+x>^N.
Interrogation operators: H_i(phi) = sin(phi) S_i^y + cos(phi) S_i^z.
"""

import math
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


MAIN_SIZES = [40, 60, 80, 100, 120, 160, 200]
ETAS = [0.2, 0.5, 0.8, 1.2, 1.6, 2.0]
BETAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def param_tag(x):
    # e.g. 0.5 -> "0p5", 2.0 -> "2"
    return format(float(x), ".12g").replace(".", "p")


def kac_factor(N, alpha):
    # Asymptotic 1D Kac factor (Eq. 52)
    if alpha < 1.0:
        return float(N ** (1.0 - alpha))
    if alpha == 1.0:
        return float(math.log(N))
    return 1.0


def prep_couplings(N, alpha):
    # J_ij = 4 / (N_{alpha,N} |i-j|^alpha); factor 4 converts sigma^z sigma^z to S^z S^z
    idx = np.arange(N, dtype=float)
    dist = np.abs(idx[:, None] - idx[None, :])
    J = np.zeros((N, N), dtype=float)
    mask = dist > 0
    J[mask] = 4.0 / (kac_factor(N, alpha) * (dist[mask] ** alpha))
    return J


def build_probes(N, etas=ETAS, betas=BETAS):
    # Build the 13 probes: local + 6 power-law + 6 truncated
    idx = np.arange(N, dtype=float)
    dist = np.abs(idx[:, None] - idx[None, :])
    offdiag = dist > 0

    probes = [{"id": "local", "family": "local", "param": None, "R0": None, "g": None}]
    for eta in etas:
        g = np.zeros((N, N), dtype=float)
        g[offdiag] = dist[offdiag] ** (-float(eta))
        probes.append({
            "id": f"powerlaw_eta{param_tag(eta)}",
            "family": "powerlaw",
            "param": float(eta),
            "R0": None,
            "g": g,
        })
    for beta in betas:
        r0 = min(N - 1, max(1, int(math.floor(N ** float(beta)))))
        g = (offdiag & (dist <= r0)).astype(float)
        probes.append({
            "id": f"cutoff_beta{param_tag(beta)}",
            "family": "cutoff",
            "param": float(beta),
            "R0": r0,
            "g": g,
        })
    return probes


def probe_weights(N, probe):
    # Finite-chain incident weights w_N = max_i sum_j g_ij, total weight W, and product reference
    if probe["family"] == "local":
        return {"w_N": None, "W": None, "Q_g": None, "F0": float(N), "F_prod": None}
    g = probe["g"]
    w_i = np.sum(g, axis=1)
    upper = g[np.triu_indices(N, 1)]
    W = float(np.sum(upper))
    Q_g = float(np.sum(upper ** 2))
    # Explicit tilted product state with Bloch vector (e_x + n_phi)/sqrt(2), Eq. (A33)
    F_prod = float((np.dot(w_i, w_i) + Q_g) / 16.0)
    return {
        "w_N": float(np.max(w_i)),
        "W": W,
        "Q_g": Q_g,
        "F0": Q_g / 4.0,
        "F_prod": F_prod,
    }


# ----------------------------------------------------------------------
# Exact Ising correlations (Foss-Feig et al., NJP 15, 113008 (2013))
# ----------------------------------------------------------------------

@njit(cache=True)
def _two_point_corr(J, t):
    # Exact Pauli correlators <Y_i Y_j> and <Y_i Z_j + Z_i Y_j>
    n = J.shape[0]
    yy = np.zeros((n, n))
    yz = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            p_minus = 1.0
            p_plus = 1.0
            p_i = 1.0
            p_j = 1.0
            for k in range(n):
                if k != i and k != j:
                    ai = 0.5 * t * J[i, k]
                    aj = 0.5 * t * J[j, k]
                    p_minus *= math.cos(ai - aj)
                    p_plus *= math.cos(ai + aj)
                    p_i *= math.cos(ai)
                    p_j *= math.cos(aj)
            yy[i, j] = 0.5 * (p_minus - p_plus)
            yy[j, i] = yy[i, j]
            yz[i, j] = math.sin(0.5 * t * J[i, j]) * (p_i + p_j)
            yz[j, i] = yz[i, j]
    return yy, yz


@njit(cache=True)
def _flip_factors(J, t, sites, signs, count, logs, negs, zeros, sines):
    # Store cos(phase) as (log|cos|, sign, zero_flag) so excluding Z sites avoids 0/0
    n = J.shape[0]
    tot_log = 0.0
    tot_neg = 0
    tot_zero = 0
    for m in range(n):
        flipped = False
        for k in range(count):
            if m == sites[k]:
                flipped = True
        logs[m] = 0.0
        negs[m] = 0
        zeros[m] = 0
        sines[m] = 0.0
        if flipped:
            continue
        phase = 0.0
        for k in range(count):
            phase += signs[k] * J[sites[k], m]
        phase *= 0.5 * t
        c = math.cos(phase)
        sines[m] = math.sin(phase)
        if c == 0.0:
            zeros[m] = 1
            tot_zero += 1
        else:
            logs[m] = math.log(abs(c))
            tot_log += logs[m]
            if c < 0.0:
                negs[m] = 1
                tot_neg += 1
    return tot_log, tot_neg, tot_zero


@njit(cache=True, inline="always")
def _excl_prod(tot_log, tot_neg, tot_zero, logs, negs, zeros, z0, z1=-1, z2=-1):
    # Product of cosines excluding the Z-operator sites
    for s in (z0, z1, z2):
        if s >= 0:
            tot_log -= logs[s]
            tot_neg -= negs[s]
            tot_zero -= zeros[s]
    if tot_zero > 0:
        return 0.0
    val = math.exp(min(0.0, tot_log))
    return -val if (tot_neg % 2) else val


@njit(cache=True, inline="always")
def _add_shape(shapes, i, j, k, ell, col, val):
    # Sort 4 site indices and accumulate into relative shape (0, a, b, c)
    if i > j: i, j = j, i
    if k > ell: k, ell = ell, k
    if i > k: i, k = k, i
    if j > ell: j, ell = ell, j
    if j > k: j, k = k, j
    shapes[j - i, k - i, ell - i, col] += val


@njit(cache=True)
def _four_point_sums(J, gs, t):
    # Sum 4-site Pauli correlators (with r = 1, 2, 3, 4 Y operators) weighted by
    # the 3 pair matchings of each 4-tuple. Group by relative shape (0, a, b, c)
    # so the O(N^4) calculation is shared across all probes.
    n = J.shape[0]
    n_probes = gs.shape[0]
    res = np.zeros((n_probes, 5))
    if n < 4:
        return res

    shapes = np.zeros((n, n, n, 3))
    logs = np.empty(n)
    negs = np.empty(n, dtype=np.int64)
    zeros = np.empty(n, dtype=np.int64)
    sines = np.empty(n)
    sites = np.zeros(4, dtype=np.int64)
    signs = np.ones(4)

    # r = 1: one Y (i), three Z (j < k < ell)
    for i in range(n):
        sites[0] = i
        signs[0] = 1.0
        tl, tn, tz = _flip_factors(J, t, sites, signs, 1, logs, negs, zeros, sines)
        for j in range(n):
            if j == i: continue
            for k in range(j + 1, n):
                if k == i: continue
                for ell in range(k + 1, n):
                    if ell == i: continue
                    val = -sines[j] * sines[k] * sines[ell] * _excl_prod(tl, tn, tz, logs, negs, zeros, j, k, ell)
                    _add_shape(shapes, i, j, k, ell, 0, val)

    # r = 2: two Y (i < j), two Z (k < ell)
    for i in range(n):
        sites[0] = i
        for j in range(i + 1, n):
            sites[1] = j
            for sj in (-1.0, 1.0):
                signs[1] = sj
                tl, tn, tz = _flip_factors(J, t, sites, signs, 2, logs, negs, zeros, sines)
                for k in range(n):
                    if k == i or k == j: continue
                    for ell in range(k + 1, n):
                        if ell == i or ell == j: continue
                        val = 0.5 * sj * sines[k] * sines[ell] * _excl_prod(tl, tn, tz, logs, negs, zeros, k, ell)
                        _add_shape(shapes, i, j, k, ell, 1, val)

    # r = 3: three Y (i < j < k), one Z (ell)
    for i in range(n):
        sites[0] = i
        for j in range(i + 1, n):
            sites[1] = j
            for k in range(j + 1, n):
                sites[2] = k
                for sj in (-1.0, 1.0):
                    signs[1] = sj
                    for sk in (-1.0, 1.0):
                        signs[2] = sk
                        tl, tn, tz = _flip_factors(J, t, sites, signs, 3, logs, negs, zeros, sines)
                        for ell in range(n):
                            if ell == i or ell == j or ell == k: continue
                            val = -0.25 * sj * sk * sines[ell] * _excl_prod(tl, tn, tz, logs, negs, zeros, ell)
                            _add_shape(shapes, i, j, k, ell, 2, val)

    # r = 4: four Y on {x, x+a, x+b, x+c}; use prefix sums over relative index u = m - x
    p_log = np.empty(2 * n + 1)
    p_neg = np.empty(2 * n + 1, dtype=np.int64)
    p_zero = np.empty(2 * n + 1, dtype=np.int64)
    for a in range(1, n - 2):
        for b in range(a + 1, n - 1):
            for c in range(b + 1, n):
                u0 = -(n - 1 - c)
                length = 2 * n - 1 - c
                yyyy = 0.0
                for sa in (-1.0, 1.0):
                    for sb in (-1.0, 1.0):
                        for sc in (-1.0, 1.0):
                            p_log[0] = 0.0
                            p_neg[0] = 0
                            p_zero[0] = 0
                            for pos in range(length):
                                u = u0 + pos
                                p_log[pos + 1] = p_log[pos]
                                p_neg[pos + 1] = p_neg[pos]
                                p_zero[pos + 1] = p_zero[pos]
                                if u == 0 or u == a or u == b or u == c:
                                    continue
                                phase = 0.5 * t * (
                                    J[0, abs(u)] + sa * J[0, abs(u - a)]
                                    + sb * J[0, abs(u - b)] + sc * J[0, abs(u - c)]
                                )
                                cv = math.cos(phase)
                                if cv == 0.0:
                                    p_zero[pos + 1] += 1
                                else:
                                    p_log[pos + 1] += math.log(abs(cv))
                                    if cv < 0.0:
                                        p_neg[pos + 1] += 1
                            for x in range(n - c):
                                lo = -x - u0
                                hi = n - x - u0
                                if p_zero[hi] != p_zero[lo]:
                                    continue
                                val = math.exp(min(0.0, p_log[hi] - p_log[lo]))
                                if (p_neg[hi] - p_neg[lo]) % 2:
                                    val = -val
                                yyyy += 0.125 * sa * sb * sc * val

                # Contract with each probe's matching weight (translation invariant for Toeplitz g)
                for p in range(n_probes):
                    g = gs[p]
                    w = g[0, a] * g[b, c] + g[0, b] * g[a, c] + g[0, c] * g[a, b]
                    res[p, 1] += w * shapes[a, b, c, 0]
                    res[p, 2] += w * shapes[a, b, c, 1]
                    res[p, 3] += w * shapes[a, b, c, 2]
                    res[p, 4] += w * yyyy
    return res


@njit(cache=True)
def _two_body_moments(J, gs, t):
    # Return polynomial coefficients in sin^r(phi) cos^(d-r)(phi) for <H_S> and <H_S^2>
    n = J.shape[0]
    n_probes = gs.shape[0]
    yy, yz = _two_point_corr(J, t)
    mean = np.zeros((n_probes, 3))
    second = _four_point_sums(J, gs, t) / 8.0

    for p in range(n_probes):
        diag = 0.0
        sh_yy = 0.0
        sh_yz = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                gij = gs[p, i, j]
                diag += gij * gij / 16.0
                mean[p, 1] += gij * yz[i, j] / 4.0
                mean[p, 2] += gij * yy[i, j] / 4.0
                # Shared-site term: sum_k g_ik g_kj (open boundary depends on both i and j)
                g2 = 0.0
                for k in range(n):
                    g2 += gs[p, i, k] * gs[p, k, j]
                sh_yy += g2 * yy[i, j] / 8.0
                sh_yz += g2 * yz[i, j] / 8.0
        second[p, 0] += diag
        second[p, 1] += sh_yz
        second[p, 2] += 2.0 * diag + sh_yy
        second[p, 3] += sh_yz
        second[p, 4] += diag + sh_yy
    return mean, second


def qfi_harmonics_all(J, g_stack, t):
    """Compute [c0, c2, s2, c4, s4] (Eq. C3) for local + all two-body probes at time t."""
    J = np.ascontiguousarray(J, dtype=float)
    gs = np.ascontiguousarray(g_stack, dtype=float)
    t = float(t)

    # Local probe (only 0th and 2nd harmonics)
    yy, yz = _two_point_corr(J, t)
    yy_sum = float(np.sum(np.triu(yy, 1)))
    yz_sum = float(np.sum(np.triu(yz, 1)))
    local_c = np.array([[J.shape[0] + yy_sum, -yy_sum, yz_sum, 0.0, 0.0]])

    # Two-body probes: I_Q = 4 (<H_S^2> - <H_S>^2)
    mean, second = _two_body_moments(J, gs, t)
    poly = 4.0 * second.copy()
    for i in range(3):
        for j in range(3):
            poly[:, i + j] -= 4.0 * mean[:, i] * mean[:, j]
    q0, q1, q2, q3, q4 = poly.T
    two_body_c = np.column_stack((
        (3 * q0 + q2 + 3 * q4) / 8.0,
        (q0 - q4) / 2.0,
        (q1 + q3) / 4.0,
        (q0 - q2 + q4) / 8.0,
        (q1 - q3) / 8.0,
    ))
    return np.vstack((local_c, two_body_c))


def eval_qfi(coeffs, phi):
    # Evaluate c0 + c2 cos(2phi) + s2 sin(2phi) + c4 cos(4phi) + s4 sin(4phi)
    c = np.asarray(coeffs, dtype=float)
    phi = np.asarray(phi, dtype=float)
    basis = np.stack((np.ones_like(phi), np.cos(2 * phi), np.sin(2 * phi),
                      np.cos(4 * phi), np.sin(4 * phi)), axis=0)
    return np.tensordot(c, basis, axes=([-1], [0]))


def maximize_phi(coeffs):
    """Exact max of I_Q(phi) over [0, pi) via the stationary quartic in u = tan(phi)."""
    c = np.asarray(coeffs, dtype=float)
    flat = c.reshape(-1, 5)
    best_val = np.empty(len(flat))
    best_phi = np.empty(len(flat))

    for idx, terms in enumerate(flat):
        _, c2, s2, c4, s4 = terms
        poly = np.array([-s2 + 2 * s4, -2 * c2 + 8 * c4, -12 * s4, -2 * c2 - 8 * c4, s2 + 2 * s4])
        scale = np.max(np.abs(poly))
        cands = [0.0, 0.5 * math.pi]
        if scale > 0.0:
            trimmed = np.trim_zeros(poly / scale, trim="f")
            if len(trimmed) > 1:
                for r in np.roots(trimmed):
                    if abs(r.imag) <= 1e-7 * max(1.0, abs(r.real)):
                        cands.append(float(math.atan(r.real) % math.pi))
        cands = np.asarray(cands)
        vals = eval_qfi(terms, cands)
        k = int(np.argmax(vals))
        best_val[idx] = vals[k]
        best_phi[idx] = cands[k]

    shape = c.shape[:-1]
    if not shape:
        return float(best_val[0]), float(best_phi[0])
    return best_val.reshape(shape), best_phi.reshape(shape)


# ----------------------------------------------------------------------
# Direct state-vector ED reference for small N (used in check_ed.py)
# ----------------------------------------------------------------------

def ed_qfi(J, g, t, phi):
    """Exact diagonalization QFI in the 2^N basis (for small N <= 10)."""
    n = J.shape[0]
    dim = 1 << n
    basis = np.arange(dim, dtype=np.int64)
    z = np.array([1.0 - 2.0 * ((basis >> i) & 1) for i in range(n)], dtype=float)

    energies = np.zeros(dim)
    for i in range(n):
        for j in range(i + 1, n):
            energies += 0.25 * J[i, j] * z[i] * z[j]
    psi = np.exp(-1j * t * energies) / math.sqrt(dim)

    def apply_hi(vec, site):
        y_vec = -1j * z[site] * vec[basis ^ (1 << site)]
        return 0.5 * (math.sin(phi) * y_vec + math.cos(phi) * z[site] * vec)

    acted = np.zeros_like(psi)
    if g is None:
        for i in range(n):
            acted += apply_hi(psi, i)
    else:
        for j in range(n):
            hj = apply_hi(psi, j)
            for i in range(j):
                if g[i, j] != 0.0:
                    acted += g[i, j] * apply_hi(hj, i)

    mean = np.vdot(psi, acted).real
    second = np.vdot(acted, acted).real
    return float(4.0 * (second - mean * mean))

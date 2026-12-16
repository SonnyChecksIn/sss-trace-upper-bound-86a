"""
Core numerical solver utilities for Tao Row 86a upper bound (Smith sufficiency criterion).

Provides:
- Numerically stable vectorized hat-basis logarithmic potential U_{phi_i}(z) for real and complex z
  (near-field exact second-difference + far-field 12-term moment series).
- Auxiliary polynomial log-integral evaluation int log|Q(t)| hat_phi_i(t) dt.
- Primal LP solver via SciPy HiGHS returning primal variables and exact LP duals.
- Local-minimum finder for f(x) = U_mu(x) - sum_j b_j log|Q_j(x)| on support cells.
- High-precision (mpmath + FLINT) dual-weighted Hankel LLL and combination polynomial search.
"""

import math
import time
import numpy as np
from scipy.optimize import linprog
import mpmath as mp
import flint


def hat_moments(hL, hR, max_k=12):
    """Return moments M_k = int_{-hL}^{hR} u^k hat_phi(b+u) du for k=1..max_k.
    hL, hR: 1D arrays of shape (N,). Returns array of shape (max_k, N).
    """
    denom = hL + hR
    M = np.empty((max_k, len(hL)), dtype=np.float64)
    # Use powers carefully
    hR_p = hR.copy()
    hL_p = hL.copy()
    sign = -1.0
    for k in range(1, max_k + 1):
        hR_p = hR_p * hR
        hL_p = hL_p * hL
        M[k - 1] = (2.0 / ((k + 1) * (k + 2))) * (hR_p + sign * hL_p) / denom
        sign = -sign
    return M


def _G_real(d):
    """G(d) = 0.5 * d^2 * (log|d| - 1.5), with G(0) = 0."""
    ad = np.abs(d)
    out = np.zeros_like(d, dtype=np.float64)
    nz = ad > 0.0
    ad_nz = ad[nz]
    out[nz] = 0.5 * ad_nz * ad_nz * (np.log(ad_nz) - 1.5)
    return out


def _G_complex(dx, y):
    """G(dx + i*y) = 0.25*(dx^2 - y^2)*(log(dx^2+y^2) - 3) - dx*y*atan2(y, dx)."""
    r2 = dx * dx + y * y
    out = np.zeros_like(dx, dtype=np.float64)
    nz = r2 > 0.0
    dx_n = dx[nz]
    r2_n = r2[nz]
    if np.ndim(y) > 0:
        y_n = y[nz]
    else:
        y_n = y
    out[nz] = 0.25 * (dx_n * dx_n - y_n * y_n) * (np.log(r2_n) - 3.0) - dx_n * y_n * np.arctan2(y_n, dx_n)
    return out


def eval_hat_U_real(x_pts, edges, block_size=256):
    """Evaluate U_{hat_phi_i}(x_k) for real x_pts (M,) and knots edges (n+1,).
    Returns matrix of shape (M, n-1) where column i corresponds to interior knot edges[i+1].
    """
    x_pts = np.asarray(x_pts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    a = edges[:-2]
    b = edges[1:-1]
    c = edges[2:]
    hL = b - a
    hR = c - b
    hsum = hL + hR
    hmax = np.maximum(hL, hR)
    thresh = 8.0 * hmax
    M_mom = hat_moments(hL, hR, max_k=12)  # (12, N)

    M = len(x_pts)
    N = len(b)
    out = np.empty((M, N), dtype=np.float64)

    inv_hL = 1.0 / hL
    inv_hR = 1.0 / hR
    inv_hsum2 = 2.0 / hsum
    inv_mid = inv_hL + inv_hR

    for start in range(0, M, block_size):
        end = min(start + block_size, M)
        xp = x_pts[start:end, None]  # (B, 1)
        wb = xp - b[None, :]         # (B, N)
        awb = np.abs(wb)
        far = awb > thresh[None, :]

        block = np.empty_like(wb)
        # Far-field: log|w| - sum_{k=1}^{12} (M_k / k) * w^{-k}
        if np.any(far):
            w_far = wb[far]
            inv_w = 1.0 / w_far
            val = np.log(np.abs(w_far))
            # Horner-like in inv_w: we want sum_{k=1}^{12} (M_k/k) * inv_w^k
            # Need column indices of far entries
            _, cols = np.where(far)
            acc = np.zeros_like(w_far)
            for k in range(12, 0, -1):
                acc = (acc + M_mom[k - 1, cols] / k) * inv_w
            block[far] = val - acc

        # Near-field: exact second difference
        near = ~far
        if np.any(near):
            rows, cols = np.where(near)
            xn = x_pts[start + rows]
            da = xn - a[cols]
            db = xn - b[cols]
            dc = xn - c[cols]
            block[near] = inv_hsum2[cols] * (
                _G_real(da) * inv_hL[cols]
                - _G_real(db) * inv_mid[cols]
                + _G_real(dc) * inv_hR[cols]
            )
        out[start:end] = block
    return out


def eval_hat_U_complex_single(z, edges):
    """Evaluate U_{hat_phi_i}(z) for a single complex z = x + i*y across all interior hats.
    Returns 1D array of shape (n-1,).
    """
    edges = np.asarray(edges, dtype=np.float64)
    a = edges[:-2]
    b = edges[1:-1]
    c = edges[2:]
    hL = b - a
    hR = c - b
    hsum = hL + hR
    hmax = np.maximum(hL, hR)
    thresh = 8.0 * hmax

    zr = float(np.real(z))
    zi = float(np.imag(z))
    if abs(zi) < 1e-15:
        return eval_hat_U_real(np.array([zr]), edges)[0]

    dx = zr - b
    dist = np.hypot(dx, zi)
    far = dist > thresh
    out = np.empty(len(b), dtype=np.float64)

    if np.any(far):
        M_mom = hat_moments(hL[far], hR[far], max_k=12)
        w = dx[far] + 1j * zi
        inv_w = 1.0 / w
        val = np.log(dist[far])
        acc = np.zeros_like(w)
        for k in range(12, 0, -1):
            acc = (acc + M_mom[k - 1] / k) * inv_w
        out[far] = val - np.real(acc)

    near = ~far
    if np.any(near):
        an = a[near]
        bn = b[near]
        cn = c[near]
        hLn = hL[near]
        hRn = hR[near]
        out[near] = (2.0 / (hLn + hRn)) * (
            _G_complex(zr - an, zi) / hLn
            - _G_complex(zr - bn, zi) * (1.0 / hLn + 1.0 / hRn)
            + _G_complex(zr - cn, zi) / hRn
        )
    return out


def poly_roots_certified_float(coeffs):
    """Return complex roots of integer polynomial (constant-first) via FLINT complex_roots."""
    flint.ctx.dps = 40
    p = flint.fmpz_poly([int(c) for c in coeffs])
    roots = []
    for r, mult in p.complex_roots():
        z = complex(float(r.real), float(r.imag))
        for _ in range(mult):
            roots.append(z)
    return roots


def eval_poly_log_integrals(coeffs, edges, roots=None):
    """Return array L_i = int log|Q(t)| hat_phi_i(t) dt for each interior hat i."""
    if roots is None:
        roots = poly_roots_certified_float(coeffs)
    lc = abs(int(coeffs[-1]))
    out = np.full(len(edges) - 2, math.log(lc), dtype=np.float64)
    # Group conjugate pairs
    used = [False] * len(roots)
    for idx, r in enumerate(roots):
        if used[idx]:
            continue
        if abs(r.imag) < 1e-13:
            out += eval_hat_U_real(np.array([r.real]), edges)[0]
            used[idx] = True
        else:
            # Find conjugate partner
            partner = None
            for j in range(idx + 1, len(roots)):
                if not used[j] and abs(roots[j].real - r.real) < 1e-10 and abs(roots[j].imag + r.imag) < 1e-10:
                    partner = j
                    break
            if partner is not None:
                out += 2.0 * eval_hat_U_complex_single(complex(r.real, abs(r.imag)), edges)
                used[idx] = True
                used[partner] = True
            else:
                out += eval_hat_U_complex_single(r, edges)
                used[idx] = True
    return out


def eval_poly_val_and_deriv(x_pts, coeffs):
    """Evaluate Q(x) and Q'(x) for constant-first coeffs using Horner."""
    x = np.asarray(x_pts, dtype=np.float64)
    val = np.zeros_like(x)
    der = np.zeros_like(x)
    for c_k in reversed(coeffs):
        der = der * x + val
        val = val * x + float(c_k)
    return val, der


def eval_log_abs_poly(x_pts, coeffs):
    """Evaluate log|Q(x)| for constant-first coeffs."""
    x = np.asarray(x_pts, dtype=np.float64)
    val = np.zeros_like(x)
    for c_k in reversed(coeffs):
        val = val * x + float(c_k)
    with np.errstate(divide='ignore'):
        return np.log(np.abs(val))


def eval_U_from_w(x_pts, edges, w):
    """Fast evaluation of U_mu(x_pts) for a given hat mass vector w (n-1,).
    Converts w to slope jumps for O(M*n) matrix-vector product without forming U_hat,
    using exact near-field and far-field per hat when needed.
    Actually, for M points and N hats, we can evaluate directly in blocks with U_hat @ w!
    """
    # Use eval_hat_U_real in blocks and dot with w to preserve full far-field stability
    x_pts = np.asarray(x_pts, dtype=np.float64)
    M = len(x_pts)
    out = np.empty(M, dtype=np.float64)
    # Only include nonzero hats!
    nz = np.where(w > 0.0)[0]
    if len(nz) == 0:
        return np.zeros(M, dtype=np.float64)
    a = edges[nz]
    b = edges[nz + 1]
    c = edges[nz + 2]
    wn = w[nz]
    hL = b - a
    hR = c - b
    hsum = hL + hR
    thresh = 8.0 * np.maximum(hL, hR)
    M_mom = hat_moments(hL, hR, max_k=12)
    inv_hL = 1.0 / hL
    inv_hR = 1.0 / hR
    inv_hsum2 = 2.0 / hsum
    inv_mid = inv_hL + inv_hR

    bs = 256
    for start in range(0, M, bs):
        end = min(start + bs, M)
        xp = x_pts[start:end, None]
        wb = xp - b[None, :]
        awb = np.abs(wb)
        far = awb > thresh[None, :]
        block = np.empty_like(wb)
        if np.any(far):
            w_far = wb[far]
            inv_w = 1.0 / w_far
            val = np.log(np.abs(w_far))
            _, cols = np.where(far)
            acc = np.zeros_like(w_far)
            for k in range(12, 0, -1):
                acc = (acc + M_mom[k - 1, cols] / k) * inv_w
            block[far] = val - acc
        near = ~far
        if np.any(near):
            rows, cols = np.where(near)
            xn = x_pts[start + rows]
            block[near] = inv_hsum2[cols] * (
                _G_real(xn - a[cols]) * inv_hL[cols]
                - _G_real(xn - b[cols]) * inv_mid[cols]
                + _G_real(xn - c[cols]) * inv_hR[cols]
            )
        out[start:end] = block @ wn
    return out


def eval_f_from_wb(x_pts, edges, w, polys, b_weights):
    """Evaluate f(x) = U_mu(x) - sum_j b_j log|Q_j(x)| at x_pts."""
    val = eval_U_from_w(x_pts, edges, w)
    for q, bj in zip(polys, b_weights):
        if bj > 0.0:
            val -= bj * eval_log_abs_poly(x_pts, q)
    return val


def find_local_minima_on_support(edges, w, polys, b_weights, pts_per_cell=7, margin_thresh=None):
    """Find all local minima of f(x) on active support cells (cells adjacent to w > 0).
    Refines minima with golden-section / Brent search to ~1e-12.
    Returns (min_x, min_f) sorted by min_f ascending.
    """
    n_cells = len(edges) - 1
    # Cell i is [edges[i], edges[i+1]]. Active if w[i-1]>0 (for i>0) or w[i]>0 (for i<n-1).
    # Wait: nodal density rho[k] > 0 iff w[k-1] > 0 (since w[0] is at edges[1], w[n-2] at edges[n-1]).
    rho_pos = np.zeros(len(edges), dtype=bool)
    rho_pos[1:-1] = w > 0.0
    active_cells = np.where(rho_pos[:-1] | rho_pos[1:])[0]

    # Sample each active cell at interior + endpoints
    t_grid = np.linspace(0.0, 1.0, pts_per_cell + 1)[:-1]  # [0, 1/p, ..., (p-1)/p]
    eL = edges[active_cells]
    eR = edges[active_cells + 1]
    sample_x = (eL[:, None] + (eR - eL)[:, None] * t_grid[None, :]).ravel()
    # Also include right endpoints of active cells
    sample_x = np.unique(np.concatenate([sample_x, eR]))

    f_vals = eval_f_from_wb(sample_x, edges, w, polys, b_weights)

    # Identify discrete local minima (plus cell endpoints where f is small)
    cand_indices = []
    # Interior local minima
    lm = np.where((f_vals[1:-1] <= f_vals[:-2]) & (f_vals[1:-1] <= f_vals[2:]))[0] + 1
    cand_indices.extend(lm.tolist())
    # Also check endpoints
    if len(sample_x) >= 2:
        if f_vals[0] <= f_vals[1]:
            cand_indices.append(0)
        if f_vals[-1] <= f_vals[-2]:
            cand_indices.append(len(sample_x) - 1)

    cand_indices = np.array(sorted(set(cand_indices)), dtype=int)
    if margin_thresh is not None:
        cand_indices = cand_indices[f_vals[cand_indices] < margin_thresh]

    if len(cand_indices) == 0:
        idx_min = int(np.argmin(f_vals))
        return np.array([sample_x[idx_min]]), np.array([f_vals[idx_min]])

    # Vectorized golden-section refinement on brackets [L, R] around each candidate!
    # Keep track of support boundaries so we stay inside the union of active cells
    L = np.empty(len(cand_indices), dtype=np.float64)
    R = np.empty(len(cand_indices), dtype=np.float64)
    for k, idx in enumerate(cand_indices):
        L[k] = sample_x[max(0, idx - 1)]
        R[k] = sample_x[min(len(sample_x) - 1, idx + 1)]

    # Clamp [L, R] to be inside active support by checking if midpoint is in an active cell
    # Actually sample_x[idx-1] and sample_x[idx+1] could span a gap between components!
    # Fix: clamp L[k] and R[k] to the support component containing sample_x[idx]
    active_set = set(active_cells.tolist())
    for k, idx in enumerate(cand_indices):
        xc = sample_x[idx]
        # Find cell index
        ci = int(np.searchsorted(edges, xc, side='right')) - 1
        ci = max(0, min(n_cells - 1, ci))
        # Walk left/right while active
        if ci not in active_set:
            if ci - 1 in active_set:
                ci = ci - 1
        # Check if L[k] is in an active cell; if not, clamp to edges[ci]
        ci_L = int(np.searchsorted(edges, 0.5 * (L[k] + xc), side='right')) - 1
        if ci_L not in active_set:
            L[k] = xc
        ci_R = int(np.searchsorted(edges, 0.5 * (R[k] + xc), side='right')) - 1
        if ci_R not in active_set:
            R[k] = xc

    # 35 iterations of vectorized golden section reduces bracket by (0.618)^35 ~ 5e-8 of cell width (< 1e-11)!
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = R - gr * (R - L)
    x2 = L + gr * (R - L)
    f1 = eval_f_from_wb(x1, edges, w, polys, b_weights)
    f2 = eval_f_from_wb(x2, edges, w, polys, b_weights)

    for _ in range(32):
        left_better = f1 < f2
        R = np.where(left_better, x2, R)
        L = np.where(left_better, L, x1)
        x2_new = np.where(left_better, x1, L + gr * (R - L))
        x1_new = np.where(left_better, R - gr * (R - L), x2)
        f2_new = np.where(left_better, f1, 0.0)
        f1_new = np.where(left_better, 0.0, f2)
        # Evaluate only the newly computed points
        eval_pts = np.where(left_better, x1_new, x2_new)
        f_new = eval_f_from_wb(eval_pts, edges, w, polys, b_weights)
        f1 = np.where(left_better, f_new, f1_new)
        f2 = np.where(left_better, f2_new, f_new)
        x1 = x1_new
        x2 = x2_new

    best_x = np.where(f1 < f2, x1, x2)
    best_f = np.minimum(f1, f2)
    # Also compare with original sample_x[cand_indices]
    orig_x = sample_x[cand_indices]
    orig_f = f_vals[cand_indices]
    use_orig = orig_f < best_f
    best_x = np.where(use_orig, orig_x, best_x)
    best_f = np.where(use_orig, orig_f, best_f)

    order = np.argsort(best_f)
    return best_x[order], best_f[order]


def solve_primal_lp(edges, polys, x_cons, L_mat=None, U_mat=None, Q_mat=None,
                    eps_f=1e-7, eps_int=1e-7, eps_deg=1e-3, method='highs'):
    """Solve the primal LP for hat masses w (N,) and auxiliary weights b (K,).
    Returns dict with obj, w, b, dual_nu, dual_eta, dual_gamma, dual_lam, L_mat, U_mat, Q_mat, res.
    """
    N = len(edges) - 2
    K = len(polys)
    M = len(x_cons)

    if L_mat is None:
        L_mat = np.empty((K, N), dtype=np.float64)
        for j, q in enumerate(polys):
            L_mat[j] = eval_poly_log_integrals(q, edges)
    if U_mat is None:
        U_mat = eval_hat_U_real(x_cons, edges)
    if Q_mat is None:
        Q_mat = np.empty((M, K), dtype=np.float64)
        for j, q in enumerate(polys):
            Q_mat[:, j] = eval_log_abs_poly(x_cons, q)

    c = np.zeros(N + K, dtype=np.float64)
    c[:N] = (edges[:-2] + edges[1:-1] + edges[2:]) / 3.0

    # A_ub rows:
    # 0 .. M-1:        -U_mat @ w + Q_mat @ b <= -eps_f
    # M .. M+K-1:      -L_mat @ w             <= -eps_int
    # M+K:                          deg^T @ b <= 1 - eps_deg
    n_ub = M + K + 1
    A_ub = np.zeros((n_ub, N + K), dtype=np.float64)
    b_ub = np.zeros(n_ub, dtype=np.float64)

    A_ub[:M, :N] = -U_mat
    A_ub[:M, N:] = Q_mat
    b_ub[:M] = -eps_f

    A_ub[M:M + K, :N] = -L_mat
    b_ub[M:M + K] = -eps_int

    degs = np.array([len(q) - 1 for q in polys], dtype=np.float64)
    A_ub[M + K, N:] = degs
    b_ub[M + K] = 1.0 - eps_deg

    A_eq = np.zeros((1, N + K), dtype=np.float64)
    A_eq[0, :N] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=(0.0, None), method=method,
                  options={'presolve': True, 'dual_feasibility_tolerance': 1e-9,
                           'primal_feasibility_tolerance': 1e-9})
    if not res.success:
        return {'success': False, 'message': res.message, 'res': res}

    w = np.maximum(res.x[:N], 0.0)
    b = np.maximum(res.x[N:], 0.0)
    y_ub = res.ineqlin.marginals
    y_eq = res.eqlin.marginals
    dual_nu = np.maximum(-y_ub[:M], 0.0)
    dual_eta = np.maximum(-y_ub[M:M + K], 0.0)
    dual_gamma = max(-float(y_ub[M + K]), 0.0)
    dual_lam = float(y_eq[0])

    return {
        'success': True,
        'obj': float(res.fun),
        'w': w,
        'b': b,
        'dual_nu': dual_nu,
        'dual_eta': dual_eta,
        'dual_gamma': dual_gamma,
        'dual_lam': dual_lam,
        'L_mat': L_mat,
        'U_mat': U_mat,
        'Q_mat': Q_mat,
        'res': res,
    }


def canonicalize_poly(coeffs):
    """Strip trailing zeros, make primitive with positive leading coeff. Return tuple or None."""
    c = list(coeffs)
    while len(c) > 0 and c[-1] == 0:
        c.pop()
    if len(c) <= 1:
        return None
    g = 0
    for v in c:
        g = math.gcd(g, abs(int(v)))
    if g == 0:
        return None
    c = [int(v) // g for v in c]
    if c[-1] < 0:
        c = [-v for v in c]
    return tuple(c)


def irreducible_factors(coeffs):
    """Return list of canonical primitive irreducible factors of integer poly (constant-first)."""
    c = canonicalize_poly(coeffs)
    if c is None:
        return []
    p = flint.fmpz_poly(list(c))
    _, facs = p.factor()
    out = []
    for f, _mult in facs:
        fc = [int(f[k]) for k in range(f.degree() + 1)]
        can = canonicalize_poly(fc)
        if can is not None:
            out.append(can)
    return out


def score_poly_rc(coeffs, x_active, nu_active, dual_gamma=0.0):
    """Compute exact LP reduced cost gamma*deg(Q) + sum_k nu_k log|Q(x_k)|."""
    # Evaluate in float64 using Horner; for high degree check overflow
    val = np.zeros_like(x_active)
    for c_k in reversed(coeffs):
        val = val * x_active + float(c_k)
    av = np.abs(val)
    if np.any(av == 0.0):
        return -1e9  # hits a dual atom exactly!
    return dual_gamma * (len(coeffs) - 1) + float(np.dot(nu_active, np.log(av)))


def hankel_lll_search(x_active, weights, degs, scale_bits=80, mp_dps=70, include_combos=True):
    """Run high-precision weighted Hankel LLL for each degree d in degs.
    Returns set of canonical primitive irreducible polynomials found.
    """
    mp.mp.dps = mp_dps
    max_d = max(degs)
    # Precompute moments s_m = sum_k w_k * x_k^m for m = 0 .. 2*max_d in mpmath
    xs = [mp.mpf(float(x)) for x in x_active]
    ws = [mp.mpf(float(w)) for w in weights]
    moments = [mp.mpf(0)] * (2 * max_d + 1)
    # Accumulate powers efficiently
    for x, w in zip(xs, ws):
        p = w
        for m in range(2 * max_d + 1):
            moments[m] += p
            p *= x

    scale = mp.mpf(1 << scale_bits)
    found_raw = set()

    for d in degs:
        n = d + 1
        # Build (d+1)x(d+1) Gram matrix G[i,j] = moments[i+j]
        G = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                G[i, j] = moments[i + j]
        # Add tiny jitter to diagonal in case rank < n
        jitter = mp.mpf(10) ** (-(mp_dps - 15))
        for i in range(n):
            G[i, i] += jitter
        try:
            L_chol = mp.cholesky(G)
        except Exception:
            continue
        # Row i of L_chol is the vector for monomial x^i: (c @ L_chol) has norm^2 = c G c^T
        rows = []
        for i in range(n):
            row = [int(mp.nint(L_chol[i, j] * scale)) for j in range(n)]
            rows.append(row)
        M_flint = flint.fmpz_mat(rows)
        _, U = M_flint.lll(transform=True)
        # Extract short basis rows (first min(n, 8) rows)
        u_rows = []
        for i in range(min(n, 10)):
            vec = [int(U[i, j]) for j in range(n)]
            u_rows.append(vec)
            can = canonicalize_poly(vec)
            if can is not None:
                found_raw.add(can)
        if include_combos:
            kmax = min(len(u_rows), 6)
            for i in range(kmax):
                for j in range(i + 1, kmax):
                    vi = u_rows[i]
                    vj = u_rows[j]
                    for a_c, b_c in [(1, 1), (1, -1), (1, 2), (1, -2), (2, 1), (2, -1)]:
                        vec = [a_c * vi[t] + b_c * vj[t] for t in range(n)]
                        can = canonicalize_poly(vec)
                        if can is not None:
                            found_raw.add(can)

    # Factor all raw polynomials into primitive irreducibles
    irreducibles = set()
    for p in found_raw:
        for fac in irreducible_factors(p):
            irreducibles.add(fac)
    return irreducibles

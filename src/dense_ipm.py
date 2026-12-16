"""
Fast Dense Mehrotra Predictor-Corrector Primal-Dual Interior Point Method (IPM)
for linear programs of the form:
    minimize   c^T x
    subject to A x >= h   (m inequalities)
               e^T x = 1  (1 equality, with e >= 0)
               x >= 0     (n variables)

Uses BLAS dsyrk (symmetric rank-k update) + LAPACK Cholesky (cho_factor/cho_solve)
on the n x n normal matrix H = A^T diag(y/s) A + diag(z/x), so runtime scales with
n^3 (independent of m^3 when m > n) and runs at full single-core BLAS speed.
"""

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, blas


def solve_dense_lp(c, A, h, e, max_iter=60, tol=1e-10, reg=1e-13, verbose=False):
    """Solve min c^T x s.t. A x >= h, e^T x = 1, x >= 0.

    Parameters
    ----------
    c : (n,) float64
    A : (m, n) float64
    h : (m,) float64
    e : (n,) float64  (equality row: e^T x = 1)

    Returns
    -------
    dict with keys: success, obj, dual_obj, gap, iters, x, y, z, s, lam, elapsed
    """
    t0 = time.time()
    c = np.ascontiguousarray(c, dtype=np.float64)
    A = np.ascontiguousarray(A, dtype=np.float64)
    h = np.ascontiguousarray(h, dtype=np.float64)
    e = np.ascontiguousarray(e, dtype=np.float64)
    m, n = A.shape

    # Safe positive initialization scaled to the problem
    # Initialize x strictly positive with e^T x = 1
    e_sum = float(np.sum(e))
    x = np.ones(n, dtype=np.float64) / max(e_sum, 1.0)
    # Give non-e variables (auxiliary weights b) a small positive start
    b_mask = (e == 0.0)
    if np.any(b_mask):
        x[b_mask] = 1e-2 / max(int(np.sum(b_mask)), 1)
    # Rescale e-variables so e^T x = 1
    if np.any(~b_mask):
        x[~b_mask] /= float(np.dot(e, x))

    Ax = A @ x
    s = np.maximum(Ax - h, 0.5)
    y = np.full(m, 0.05, dtype=np.float64)
    lam = float(np.dot(c, x))
    AT = np.asfortranarray(A.T)  # (n, m), Fortran contiguous
    z = np.ones(n, dtype=np.float64)

    norm_c = max(1.0, float(np.linalg.norm(c)))
    norm_h = max(1.0, float(np.linalg.norm(h)))

    def solve_normal(cho, d_scale, u_e, denom_e, r_p, r_e, r_d, r_xz, r_sy, y_cur, s_cur, x_cur, z_cur):
        # Residuals: r_p = Ax - s - h, r_e = 1 - e^T x, r_d = c - A^T y - lam*e - z
        # Newton eqns: A dx - ds = -r_p  =>  ds = A dx + r_p
        #              dy = (r_sy - y * (A dx + r_p)) / s
        #              dz = (r_xz - z * dx) / x
        #              H dx = e dlam - rhs, where rhs = r_d - A^T((r_sy - y*r_p)/s) - r_xz/x
        tmp_m = (r_sy - y_cur * r_p) / s_cur
        rhs = r_d - AT @ tmp_m - r_xz / x_cur
        v = cho_solve(cho, rhs / d_scale, check_finite=False) / d_scale
        dlam = (r_e + float(np.dot(e, v))) / denom_e
        dx = dlam * u_e - v
        ds = A @ dx + r_p
        dy = (r_sy - y_cur * ds) / s_cur
        dz = (r_xz - z_cur * dx) / x_cur
        return dx, ds, dy, dz, dlam

    def max_step(v, dv):
        neg = dv < 0.0
        if not np.any(neg):
            return 1.0
        return min(1.0, float(np.min(-v[neg] / dv[neg])))

    best_state = None
    for it in range(1, max_iter + 1):
        # Residuals:
        # r_p = A x - s - h  (want 0)
        # r_e = 1 - e^T x    (want 0)
        # r_d = c - A^T y - lam * e - z  (want 0)
        r_p = A @ x - s - h
        r_e = 1.0 - float(np.dot(e, x))
        r_d = c - AT @ y - lam * e - z

        p_obj = float(np.dot(c, x))
        d_obj = float(np.dot(h, y) + lam)
        mu = (float(np.dot(x, z)) + float(np.dot(s, y))) / (n + m)
        p_res = max(float(np.linalg.norm(r_p)) / norm_h, abs(r_e))
        d_res = float(np.linalg.norm(r_d)) / norm_c
        rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))

        if verbose and (it == 1 or it % 5 == 0 or (p_res < tol and d_res < tol and rel_gap < tol)):
            print(f"  IPM it={it:2d}: p_obj={p_obj:.12f} d_obj={d_obj:.12f} "
                  f"gap={rel_gap:.2e} pres={p_res:.2e} dres={d_res:.2e} mu={mu:.2e}")

        if p_res < tol and d_res < max(tol, 1e-7) and rel_gap < tol:
            return {
                'success': True, 'obj': p_obj, 'dual_obj': d_obj, 'gap': rel_gap,
                'p_res': p_res, 'd_res': d_res, 'iters': it,
                'x': x, 'y': y, 'z': z, 's': s, 'lam': lam,
                'elapsed': time.time() - t0,
            }

        # Form normal matrix H = A^T diag(y/s) A + diag(z/x) + reg*I
        # Guard against extreme ratios
        dy_s = np.clip(y / s, 1e-13, 1e13)
        dz_x = np.clip(z / x, 1e-13, 1e13)
        sqrt_dy = np.sqrt(dy_s)

        # W = AT * sqrt_dy[None, :]  (n, m) Fortran-contiguous
        W = AT * sqrt_dy[None, :]
        H = blas.dsyrk(1.0, W, trans=0, lower=1)
        H[np.diag_indices(n)] += dz_x + reg

        # Diagonal equilibration for rock-solid Cholesky even when dz_x spans 26 orders of magnitude
        d_scale = np.sqrt(np.maximum(np.diag(H), 1e-30))
        inv_ds = 1.0 / d_scale
        # Scale lower triangle in-place: H_ij *= inv_ds[i] * inv_ds[j]
        H *= inv_ds[:, None]
        H *= inv_ds[None, :]

        # Cholesky factorization with adaptive relative regularization fallback
        cur_reg = 1e-13
        cho = None
        for _ in range(10):
            try:
                cho = cho_factor(H, lower=True, overwrite_a=False, check_finite=False)
                break
            except np.linalg.LinAlgError:
                H[np.diag_indices(n)] += cur_reg
                cur_reg *= 10.0
        if cho is None:
            break

        u_e = cho_solve(cho, e / d_scale, check_finite=False) / d_scale
        denom_e = float(np.dot(e, u_e))
        if denom_e <= 0.0:
            break

        # 1. Affine-scaling predictor step (mu = 0)
        r_xz_aff = -x * z
        r_sy_aff = -s * y
        dx_a, ds_a, dy_a, dz_a, dlam_a = solve_normal(
            cho, d_scale, u_e, denom_e, r_p, r_e, r_d, r_xz_aff, r_sy_aff, y, s, x, z
        )

        alpha_p_a = min(max_step(x, dx_a), max_step(s, ds_a))
        alpha_d_a = min(max_step(y, dy_a), max_step(z, dz_a))

        mu_aff = (
            float(np.dot(x + alpha_p_a * dx_a, z + alpha_d_a * dz_a))
            + float(np.dot(s + alpha_p_a * ds_a, y + alpha_d_a * dy_a))
        ) / (n + m)
        sigma = (mu_aff / max(mu, 1e-30)) ** 3
        sigma = min(max(sigma, 1e-4), 0.85)

        # 2. Centering + damped Mehrotra second-order corrector step
        # Scaling the 2nd-order term by min(alpha_p_a, alpha_d_a) prevents step collapse
        # during early infeasible iterations while preserving full Mehrotra speedup near optimum.
        corr = min(alpha_p_a, alpha_d_a)
        r_xz_c = -x * z - corr * (dx_a * dz_a) + sigma * mu
        r_sy_c = -s * y - corr * (ds_a * dy_a) + sigma * mu
        dx, ds, dy, dz, dlam = solve_normal(
            cho, d_scale, u_e, denom_e, r_p, r_e, r_d, r_xz_c, r_sy_c, y, s, x, z
        )

        # Step lengths (fraction-to-the-boundary rule)
        tau = 0.99 if mu > 1e-6 else 0.995
        alpha_p = min(1.0, tau * min(max_step(x, dx), max_step(s, ds)))
        alpha_d = min(1.0, tau * min(max_step(y, dy), max_step(z, dz)))

        x = x + alpha_p * dx
        s = s + alpha_p * ds
        y = y + alpha_d * dy
        z = z + alpha_d * dz
        lam = lam + alpha_d * dlam

        # Keep strictly positive safeguard
        x = np.maximum(x, 1e-30)
        s = np.maximum(s, 1e-30)
        y = np.maximum(y, 1e-30)
        z = np.maximum(z, 1e-30)

        best_state = (p_obj, d_obj, rel_gap, p_res, d_res, it)

    p_obj = float(np.dot(c, x))
    d_obj = float(np.dot(h, y) + lam)
    r_p = A @ x - s - h
    r_e = 1.0 - float(np.dot(e, x))
    r_d = c - AT @ y - lam * e - z
    p_res = max(float(np.linalg.norm(r_p)) / norm_h, abs(r_e))
    d_res = float(np.linalg.norm(r_d)) / norm_c
    rel_gap = abs(p_obj - d_obj) / max(1.0, abs(p_obj), abs(d_obj))
    ok = (p_res < 1e-6 and d_res < 1e-6 and rel_gap < 1e-7)
    return {
        'success': ok, 'obj': p_obj, 'dual_obj': d_obj, 'gap': rel_gap,
        'p_res': p_res, 'd_res': d_res, 'iters': max_iter,
        'x': x, 'y': y, 'z': z, 's': s, 'lam': lam,
        'elapsed': time.time() - t0,
    }

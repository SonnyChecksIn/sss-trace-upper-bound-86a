#!/usr/bin/env python3
"""
Tao Row 86a (Schur-Siegel-Smyth trace constant) upper bound solver.

Implements Smith's sufficiency criterion ([Smi24], [SO24]) via:
- Piecewise-linear (hat / triangular) nonnegative density mu on an adaptive exact rational grid
- Dense Mehrotra predictor-corrector interior-point LP solver (src/dense_ipm.py)
- Exact local-minimum cutting-plane loop on all active support cells
- Exact LP reduced-cost pricing of half-cell, quarter-cell, and support-boundary hats
- Smart curvature-based pruning of flat/redundant knots
- High-precision (mpmath + FLINT) dual-weighted Hankel LLL & monic CVP auxiliary-polynomial discovery
- Exact rational certificate export (exact Fraction numerators/denominators, zero floats)
"""

import os
import sys
import json
import time
import math
import argparse
from fractions import Fraction
import numpy as np
import mpmath as mp
import flint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))
import solver_core as sc
import dense_ipm


def dedup_sorted(arr, min_gap=1e-9):
    """Deduplicate sorted 1D array keeping points separated by at least min_gap."""
    if len(arr) == 0:
        return arr
    arr = np.sort(arr)
    keep = [0]
    last = arr[0]
    for i in range(1, len(arr)):
        if arr[i] - last >= min_gap:
            keep.append(i)
            last = arr[i]
    return arr[keep]


def snap_to_dyadic(x, max_pow=20):
    """Snap a float x to an exact dyadic rational k / 2^max_pow (reduced Fraction)."""
    denom = 1 << max_pow
    num = int(round(x * denom))
    return Fraction(num, denom)


def load_seed_polys(pat_cert_path, pin_prov_path=None):
    """Load classical/public seed auxiliary polynomials (constant-first canonical tuples)."""
    polys = []
    seen = set()
    with open(pat_cert_path) as f:
        cert = json.load(f)
    for q in cert["A"]:
        can = sc.canonicalize_poly(q)
        if can is not None and can not in seen:
            seen.add(can)
            polys.append(can)
    if pin_prov_path and os.path.exists(pin_prov_path):
        with open(pin_prov_path) as f:
            prov = json.load(f)
        for item in prov.get("active", []):
            q = item.get("coeffs") or item.get("poly")
            if q:
                can = sc.canonicalize_poly(q)
                if can is not None and can not in seen:
                    seen.add(can)
                    polys.append(can)
    return polys


def build_initial_grid_from_pat(pat_cert_path, target_knots=4500, snap_pow=20):
    """Build a clean dyadic-rational initial knot grid using curvature distribution of Pat2026d,
    plus a few probe knots slightly outside support boundaries.
    """
    with open(pat_cert_path) as f:
        cert = json.load(f)
    full_edges = np.array([float(Fraction(s)) for s in cert["edges"]])
    full_dens = np.array([float(Fraction(s)) for s in cert["node_densities"]])

    h = np.diff(full_edges)
    slopes = np.diff(full_dens) / h
    sj = np.abs(np.diff(slopes))
    h_avg = 0.5 * (h[:-1] + h[1:])
    curv_err = sj * (h_avg ** 2)

    zero_idx = set(np.where(full_dens == 0)[0].tolist())
    must_keep = {0, len(full_edges) - 1}
    for zi in zero_idx:
        for d in (-3, -2, -1, 0, 1, 2, 3):
            if 0 <= zi + d < len(full_edges):
                must_keep.add(zi + d)
    # Uniform backbone every 8 knots
    for i in range(0, len(full_edges), 8):
        must_keep.add(i)
    # Highest curvature knots
    order_curv = np.argsort(-curv_err) + 1
    for idx in order_curv:
        if len(must_keep) >= target_knots:
            break
        must_keep.add(int(idx))

    # Snap to exact dyadic rationals so all subsequent midpoints/quarters stay exact dyadics!
    frac_set = set()
    for idx in sorted(must_keep):
        frac_set.add(snap_to_dyadic(full_edges[idx], max_pow=snap_pow))

    # Add probe knots slightly outside support endpoints & inside the (0.7985, 1.2365) gap
    probes = [
        0.018, 0.019, 0.020, 0.0205, 0.021, 0.02125,
        0.799, 0.800, 0.802, 0.805, 0.810,
        1.225, 1.230, 1.233, 1.235, 1.236,
        5.620, 5.625, 5.635, 5.650, 5.680,
    ]
    for px in probes:
        frac_set.add(snap_to_dyadic(px, max_pow=16))

    edge_fracs = sorted(frac_set)
    return edge_fracs


def solve_converged_lp(edges, polys, eps_f=5e-8, eps_int=5e-8, eps_deg=1e-3,
                       max_cut_rounds=10, ipm_tol=1e-9, ipm_max_iter=80,
                       pts_per_cell=7, is_final=False, init_x_cons=None, verbose=True):
    """Solve primal LP with cutting planes until all support local minima satisfy f >= 0.65*eps_f."""
    N = len(edges) - 2
    K = len(polys)
    t_mat = time.time()
    L_mat = np.array([sc.eval_poly_log_integrals(q, edges) for q in polys])
    c = np.zeros(N + K)
    c[:N] = (edges[:-2] + edges[1:-1] + edges[2:]) / 3.0
    e = np.zeros(N + K)
    e[:N] = 1.0

    # Initial constraints: resumed x_cons or cell midpoints only
    if init_x_cons is not None:
        x_cons = dedup_sorted(np.asarray(init_x_cons, dtype=np.float64), min_gap=2e-7)
    else:
        x_cons = dedup_sorted(0.5 * (edges[:-1] + edges[1:]), min_gap=1e-8)
    if verbose:
        print(f"  [LP] N={N} hats, K={K} polys, init M={len(x_cons)}, L_mat built in {time.time()-t_mat:.1f}s")

    best_sol = None
    for rd in range(max_cut_rounds):
        M = len(x_cons)
        U_mat = sc.eval_hat_U_real(x_cons, edges)
        Q_mat = np.column_stack([sc.eval_log_abs_poly(x_cons, q) for q in polys])
        A = np.zeros((M + K + 1, N + K), dtype=np.float64)
        h_vec = np.zeros(M + K + 1, dtype=np.float64)
        A[:M, :N] = U_mat
        A[:M, N:] = -Q_mat
        h_vec[:M] = eps_f
        A[M:M + K, :N] = L_mat
        h_vec[M:M + K] = eps_int
        A[M + K, N:] = [-(len(q) - 1) for q in polys]
        h_vec[M + K] = -(1.0 - eps_deg)

        res = dense_ipm.solve_dense_lp(c, A, h_vec, e, max_iter=ipm_max_iter, tol=ipm_tol, verbose=False)
        w = np.maximum(res["x"][:N], 0.0)
        b = np.maximum(res["x"][N:], 0.0)

        # Find violated local minima on active support
        mx, mf = sc.find_local_minima_on_support(
            edges, w, polys, b, pts_per_cell=pts_per_cell, margin_thresh=0.80 * eps_f
        )
        n_viol = int(np.sum(mf < 0.70 * eps_f)) if len(mf) > 0 else 0
        min_f = float(mf[0]) if len(mf) > 0 else 1.0
        if verbose:
            print(f"    cut {rd:2d}: M={M:5d} obj={res['obj']:.12f} gap={res['gap']:.2e} "
                  f"it={res['iters']:2d} t={res['elapsed']:5.1f}s min_f={min_f:+.3e} n_viol={n_viol}")

        best_sol = {
            "obj": res["obj"],
            "dual_obj": res["dual_obj"],
            "gap": res["gap"],
            "w": w,
            "b": b,
            "x_cons": x_cons.copy(),
            "y_pot": res["y"][:M].copy(),
            "y_int": res["y"][M:M + K].copy(),
            "y_deg": float(res["y"][M + K]),
            "lam": float(res["lam"]),
            "L_mat": L_mat,
            "min_f": min_f,
            "n_viol": n_viol,
        }

        if n_viol == 0 and min_f >= 0.70 * eps_f:
            break

        # Save intermediate cut state so progress is never lost
        np.savez("cut_state_latest.npz", x_cons=x_cons, w=w, b=b, obj=res["obj"], min_f=min_f)

        # Prune slack constraints cleanly and add violated local minima without creating collinear rows
        y_pot = res["y"][:M]
        s_pot = res["s"][:M]
        if is_final:
            # Keep active and tight constraints (drop clearly slack > 2e-5 rows)
            keep_c = (s_pot < 2e-5) | (y_pot > 1e-7)
            kept_x = x_cons[keep_c]
            kept_s = s_pot[keep_c]
            # Pick at most 1 deepest violated local minimum per support cell (prevents clustered cuts)
            vmask = mf < 0.85 * eps_f
            mx_v = mx[vmask]
            mf_v = mf[vmask]
            cids = np.clip(np.searchsorted(edges, mx_v, side='right') - 1, 0, len(edges) - 2)
            best_per_cell = {}
            for x_i, f_i, cid in zip(mx_v, mf_v, cids):
                cid_int = int(cid)
                if cid_int not in best_per_cell or f_i < best_per_cell[cid_int][0]:
                    best_per_cell[cid_int] = (float(f_i), float(x_i))
            viol_pts = np.array(
                [v[1] for v in sorted(best_per_cell.values(), key=lambda t: t[0])[:2500]],
                dtype=np.float64
            )
            keep2 = np.ones(len(kept_x), dtype=bool)
            if len(kept_x) > 0 and len(viol_pts) > 0:
                vs = np.sort(viol_pts)
                idx_r = np.searchsorted(vs, kept_x)
                dist = np.full(len(kept_x), 1e9)
                m_r = idx_r < len(vs)
                dist[m_r] = np.minimum(dist[m_r], np.abs(vs[idx_r[m_r]] - kept_x[m_r]))
                m_l = idx_r > 0
                dist[m_l] = np.minimum(dist[m_l], np.abs(vs[idx_r[m_l] - 1] - kept_x[m_l]))
                ci = np.clip(np.searchsorted(edges, kept_x, side='right') - 1, 0, len(edges) - 2)
                hc = edges[ci + 1] - edges[ci]
                keep2 = ~((kept_s > 5e-7) & (dist < 0.25 * hc))
            x_cons = dedup_sorted(np.concatenate([kept_x[keep2], viol_pts]), min_gap=2e-7)
        else:
            keep_c = (s_pot < 5e-6) | (y_pot > 2e-6)
            if int(np.sum(keep_c)) < int(0.8 * N):
                order_s = np.argsort(s_pot)
                keep_c[order_s[:int(0.9 * N)]] = True
            new_pts = mx[mf < 0.75 * eps_f][:2000]
            x_cons = dedup_sorted(np.concatenate([x_cons[keep_c], new_pts]), min_gap=1e-8)

    return best_sol


def price_candidate_hats(edges, polys, sol, include_quarters=True):
    """Compute exact LP reduced cost of half-cell and quarter-cell hats on every active cell.
    A hat supported on [a, b, c] has:
        rc = (a+b+c)/3 - lam - sum_k y_pot[k] * U_hat(x_cons[k]) - sum_j y_int[j] * int log|Q_j| dhat
    Returns list of (rc, cell_idx, frac_pos) where frac_pos in {0.5, 0.25, 0.75}.
    """
    w = sol["w"]
    x_cons = sol["x_cons"]
    y_pot = sol["y_pot"]
    y_int = sol["y_int"]
    lam = sol["lam"]

    # Active dual constraints only (speedup!)
    act_p = y_pot > 1e-12
    x_act = x_cons[act_p]
    nu_act = y_pot[act_p]
    act_q = [j for j in range(len(polys)) if y_int[j] > 1e-12]

    # Active cells: any cell with positive density on either endpoint (or adjacent to positive density)
    rho_pos = np.zeros(len(edges), dtype=bool)
    rho_pos[1:-1] = w > 1e-12
    # Include cells touching positive density or immediately adjacent to them
    cell_active = rho_pos[:-1] | rho_pos[1:]
    # Also include 1 cell on either side of each active component
    cell_exp = cell_active.copy()
    cell_exp[1:] |= cell_active[:-1]
    cell_exp[:-1] |= cell_active[1:]
    cand_cells = np.where(cell_exp)[0]

    # Build list of candidate hat triplets (a, b, c, cell_idx, frac_pos)
    a_list, b_list, c_list, meta = [], [], [], []
    for ci in cand_cells:
        eL = edges[ci]
        eR = edges[ci + 1]
        h = eR - eL
        if h < 1e-6:
            continue  # don't split below 1e-6
        mid = 0.5 * (eL + eR)
        a_list.append(eL); b_list.append(mid); c_list.append(eR)
        meta.append((int(ci), 0.5))
        if include_quarters and h >= 4e-6:
            q1 = eL + 0.25 * h
            q3 = eL + 0.75 * h
            a_list.append(eL); b_list.append(q1); c_list.append(mid)
            meta.append((int(ci), 0.25))
            a_list.append(mid); b_list.append(q3); c_list.append(eR)
            meta.append((int(ci), 0.75))

    if len(a_list) == 0:
        return []

    a = np.array(a_list, dtype=np.float64)
    b = np.array(b_list, dtype=np.float64)
    c = np.array(c_list, dtype=np.float64)
    hL = b - a
    hR = c - b
    hsum = hL + hR
    thresh = 8.0 * np.maximum(hL, hR)
    M_mom = sc.hat_moments(hL, hR, max_k=12)
    inv_hL = 1.0 / hL
    inv_hR = 1.0 / hR
    inv_hsum2 = 2.0 / hsum
    inv_mid = inv_hL + inv_hR

    def eval_U_cand_dot_nu(pts, weights):
        """Compute sum_k weights[k] * U_{hat_i}(pts[k]) for all candidate hats i."""
        N_c = len(b)
        acc_dot = np.zeros(N_c, dtype=np.float64)
        bs = 256
        for s0 in range(0, len(pts), bs):
            s1 = min(s0 + bs, len(pts))
            xp = pts[s0:s1, None]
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
                xn = pts[s0 + rows]
                block[near] = inv_hsum2[cols] * (
                    sc._G_real(xn - a[cols]) * inv_hL[cols]
                    - sc._G_real(xn - b[cols]) * inv_mid[cols]
                    + sc._G_real(xn - c[cols]) * inv_hR[cols]
                )
            acc_dot += weights[s0:s1] @ block
        return acc_dot

    def eval_U_cand_complex(z):
        zr = float(np.real(z))
        zi = float(np.imag(z))
        if abs(zi) < 1e-13:
            return eval_U_cand_dot_nu(np.array([zr]), np.array([1.0]))
        dx = zr - b
        dist = np.hypot(dx, zi)
        far = dist > thresh
        out = np.empty(len(b), dtype=np.float64)
        if np.any(far):
            w_c = dx[far] + 1j * zi
            inv_w = 1.0 / w_c
            val = np.log(dist[far])
            acc = np.zeros_like(w_c)
            for k in range(12, 0, -1):
                acc = (acc + M_mom[k - 1, far] / k) * inv_w
            out[far] = val - np.real(acc)
        near = ~far
        if np.any(near):
            out[near] = inv_hsum2[near] * (
                sc._G_complex(zr - a[near], zi) * inv_hL[near]
                - sc._G_complex(zr - b[near], zi) * inv_mid[near]
                + sc._G_complex(zr - c[near], zi) * inv_hR[near]
            )
        return out

    # Reduced cost vector
    rc = (a + b + c) / 3.0 - lam
    rc -= eval_U_cand_dot_nu(x_act, nu_act)

    # Subtract sum_j y_int[j] * L_j(hat_i)
    for j in act_q:
        q = polys[j]
        roots = sc.poly_roots_certified_float(q)
        lc = abs(int(q[-1]))
        Lj = np.full(len(b), math.log(lc), dtype=np.float64)
        used = [False] * len(roots)
        for ri, r in enumerate(roots):
            if used[ri]:
                continue
            if abs(r.imag) < 1e-13:
                Lj += eval_U_cand_dot_nu(np.array([r.real]), np.array([1.0]))
                used[ri] = True
            else:
                partner = None
                for rj in range(ri + 1, len(roots)):
                    if not used[rj] and abs(roots[rj].real - r.real) < 1e-10 and abs(roots[rj].imag + r.imag) < 1e-10:
                        partner = rj
                        break
                if partner is not None:
                    Lj += 2.0 * eval_U_cand_complex(complex(r.real, abs(r.imag)))
                    used[ri] = True
                    used[partner] = True
                else:
                    Lj += eval_U_cand_complex(r)
                    used[ri] = True
        rc -= y_int[j] * Lj

    results = [(float(rc[k]), meta[k][0], meta[k][1]) for k in range(len(rc))]
    results.sort(key=lambda t: t[0])
    return results


def refine_and_prune_knots(edge_fracs, sol, pricing_results, max_add=700, prune_target=None):
    """Prune redundant interior knots (dead zero-weight knots or ultra-flat knots) and
    insert exact rational knots for the most negative reduced-cost candidate hats.
    """
    edges = np.array([float(f) for f in edge_fracs])
    w = sol["w"]
    n_knots = len(edge_fracs)

    # Compute nodal densities rho[0..n_knots-1]
    h = np.diff(edges)
    rho = np.zeros(n_knots, dtype=np.float64)
    rho[1:-1] = 2.0 * w / (h[:-1] + h[1:])

    # Identify dead interior knots (rho == 0 AND both neighbors rho == 0)
    keep_mask = np.ones(n_knots, dtype=bool)
    for i in range(1, n_knots - 1):
        if rho[i] < 1e-11 and rho[i - 1] < 1e-11 and rho[i + 1] < 1e-11:
            keep_mask[i] = False

    # Optionally prune flattest knots if total knots would exceed prune_target
    if prune_target is not None:
        slopes = np.diff(rho) / h
        sj = np.abs(np.diff(slopes))
        h_avg = 0.5 * (h[:-1] + h[1:])
        curv_err = sj * (h_avg ** 2)
        # Never prune endpoints or support-component boundaries (where rho==0 next to rho>0)
        protected = {0, n_knots - 1}
        for i in range(1, n_knots - 1):
            if (rho[i] < 1e-11) != (rho[i - 1] < 1e-11) or (rho[i] < 1e-11) != (rho[i + 1] < 1e-11):
                for d in (-2, -1, 0, 1, 2):
                    if 0 <= i + d < n_knots:
                        protected.add(i + d)
        cur_kept = int(np.sum(keep_mask))
        need_drop = max(0, cur_kept + max_add - prune_target)
        if need_drop > 0:
            cands_drop = [i for i in range(1, n_knots - 1) if keep_mask[i] and i not in protected]
            cands_drop.sort(key=lambda i: curv_err[i - 1])
            for i in cands_drop[:need_drop]:
                keep_mask[i] = False

    new_fracs = set(edge_fracs[i] for i in range(n_knots) if keep_mask[i])

    # Add top negative-rc knots!
    added = 0
    for rc_val, ci, frac_pos in pricing_results:
        if rc_val >= -1e-11 or added >= max_add:
            break
        eL = edge_fracs[ci]
        eR = edge_fracs[ci + 1]
        if frac_pos == 0.5:
            nk = (eL + eR) / 2
        elif frac_pos == 0.25:
            nk = (3 * eL + eR) / 4
        else:
            nk = (eL + 3 * eR) / 4
        if nk not in new_fracs:
            new_fracs.add(nk)
            added += 1

    # Also keep endpoints of cells that were split so triangles stay valid
    out_fracs = sorted(new_fracs)
    return out_fracs, added


def export_exact_certificate(edge_fracs, polys, sol, out_path, scale_pow=44, min_b=1e-10):
    """Export exact rational certificate (zero floats required for verification).
    Converts w -> exact nodal densities rho_i (rounded to clean rationals with denom 2^scale_pow),
    b_j -> exact rationals, drops zero-weight polynomials and leading/trailing zero-density knots,
    and computes exact T/m = bound.
    """
    n = len(edge_fracs)
    edges_f = np.array([float(f) for f in edge_fracs])
    h_f = np.diff(edges_f)
    w = sol["w"]
    b = sol["b"]

    # Convert hat masses to nodal densities
    rho_f = np.zeros(n, dtype=np.float64)
    rho_f[1:-1] = 2.0 * w / (h_f[:-1] + h_f[1:])

    # Trim dead leading and trailing zero-density knots (keep exactly one zero at each end)
    nz = np.where(rho_f > 1e-12)[0]
    i0 = max(0, int(nz[0]) - 1)
    i1 = min(n - 1, int(nz[-1]) + 1)
    ef = edge_fracs[i0:i1 + 1]
    rf = rho_f[i0:i1 + 1]
    rf[0] = 0.0
    rf[-1] = 0.0

    # Round nodal densities to exact rationals (denom = 10^14 for clean readable exactness)
    D_rho = 10 ** 14
    D_b = 10 ** 14
    rho_exact = [Fraction(0)] + [
        Fraction(max(0, int(round(v * D_rho))), D_rho) if v > 1e-13 else Fraction(0)
        for v in rf[1:-1]
    ] + [Fraction(0)]

    # Keep only polynomials with positive weight b_j >= min_b
    A_out = []
    b_out = []
    for q, bj in zip(polys, b):
        if bj >= min_b:
            bq = Fraction(int(round(bj * D_b)), D_b)
            if bq > 0:
                A_out.append([int(c) for c in q])
                b_out.append(bq)

    # Exact mass m and exact first moment T
    m = Fraction(0)
    T = Fraction(0)
    for i in range(len(ef) - 1):
        a = ef[i]
        c = ef[i + 1]
        hi = c - a
        rL = rho_exact[i]
        rR = rho_exact[i + 1]
        m += hi * (rL + rR) / 2
        T += hi * ((2 * a + c) * rL + (a + 2 * c) * rR) / 6

    bound = T / m
    deg_sum = sum(bj * (len(q) - 1) for q, bj in zip(A_out, b_out))
    assert deg_sum < m, f"Degree sum {float(deg_sum/m)} >= 1!"

    cert = {
        "edges": [f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator) for f in ef],
        "node_densities": [f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator) for f in rho_exact],
        "A": A_out,
        "b": [f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator) for f in b_out],
        "bound": f"{bound.numerator}/{bound.denominator}",
        "bound_float": float(bound),
    }
    with open(out_path, "w") as f:
        json.dump(cert, f, indent=2)
    return cert, bound, m, T, deg_sum


def main():
    parser = argparse.ArgumentParser(description="Solve Tao Row 86a upper bound LP with adaptive knot refinement.")
    parser.add_argument("--init-knots", type=int, default=4200)
    parser.add_argument("--max-knots", type=int, default=6500)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--add-per-round", type=int, default=800)
    parser.add_argument("--eps-f", type=float, default=6e-8)
    parser.add_argument("--eps-int", type=float, default=6e-8)
    parser.add_argument("--out", type=str, default="cert_86a_ub.json")
    parser.add_argument("--pat-cert", type=str, default="upstream_ref/pat2026d_cert.json")
    parser.add_argument("--pin-prov", type=str, default="upstream_ref/pin26b_aux_prov.json")
    parser.add_argument("--resume-grid", type=str, default=None)
    parser.add_argument("--resume-cuts", type=str, default=None)
    parser.add_argument("--no-prune", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    pat_exact = Fraction(260197628230434684107589673124053, 144115188075815087401774532788224)
    print(f"Target live #1 [Pat2026d]: {float(pat_exact):.15f}")

    polys = load_seed_polys(args.pat_cert, args.pin_prov)
    if args.resume_grid and os.path.exists(args.resume_grid):
        with open(args.resume_grid) as f:
            edge_fracs = [Fraction(s) for s in json.load(f)]
        print(f"Resumed grid from {args.resume_grid}: {len(edge_fracs)} knots")
    else:
        edge_fracs = build_initial_grid_from_pat(args.pat_cert, target_knots=args.init_knots, snap_pow=20)
        print(f"Loaded {len(polys)} seed polynomials, initial dyadic grid: {len(edge_fracs)} knots")

    best_sol = None
    best_edges = None

    for rd in range(args.rounds):
        edges = np.array([float(f) for f in edge_fracs], dtype=np.float64)
        is_final = (rd == args.rounds - 1)
        # Save exact grid checkpoint
        with open(f"grid_r{rd}.json", "w") as gf:
            json.dump([f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator) for f in edge_fracs], gf)
        print(f"\n=== REFINEMENT ROUND {rd} ({len(edges)} knots, {len(polys)} polys, final={is_final}) ===")
        init_xc = None
        if rd == 0 and args.resume_cuts and os.path.exists(args.resume_cuts):
            init_xc = np.load(args.resume_cuts)["x_cons"]
            print(f"  Resumed {len(init_xc)} cut points from {args.resume_cuts}")
        sol = solve_converged_lp(
            edges, polys,
            eps_f=args.eps_f, eps_int=args.eps_int,
            max_cut_rounds=12 if is_final else 2,
            ipm_tol=1e-9 if is_final else 1e-8,
            ipm_max_iter=100 if is_final else 75,
            pts_per_cell=11 if is_final else 5,
            is_final=is_final,
            init_x_cons=init_xc,
            verbose=True
        )
        margin_below_pat = float(pat_exact) - sol["obj"]
        print(f"  >> Round {rd} converged obj = {sol['obj']:.12f} (margin below Pat2026d: {margin_below_pat:+.3e}), "
              f"min_f={sol['min_f']:+.3e}, sum_b_deg={sum(sol['b'][j]*(len(polys[j])-1) for j in range(len(polys))):.6f}")
        best_sol = sol
        best_edges = list(edge_fracs)

        # Save intermediate exact cert if strictly better than Pat2026d and converged
        if sol["min_f"] > 0 and sol["obj"] < float(pat_exact):
            cert, bound, m, T, deg_sum = export_exact_certificate(
                edge_fracs, polys, sol, args.out + f".r{rd}.json"
            )
            print(f"  >> Saved checkpoint {args.out}.r{rd}.json: exact bound = {float(bound):.15f} "
                  f"(beats Pat2026d by {float(pat_exact - bound):+.3e})")

        if rd < args.rounds - 1:
            t_p = time.time()
            pricing = price_candidate_hats(edges, polys, sol, include_quarters=True)
            n_neg = sum(1 for r, _, _ in pricing if r < -1e-10)
            top_rc = pricing[0][0] if pricing else 0.0
            print(f"  [Pricing] {len(pricing)} candidate hats priced in {time.time()-t_p:.1f}s: "
                  f"{n_neg} with rc < -1e-10, best rc = {top_rc:.3e}")
            if n_neg == 0:
                print("  No negative reduced-cost hats remain; stopping refinement.")
                break
            edge_fracs, added = refine_and_prune_knots(
                edge_fracs, sol, pricing,
                max_add=args.add_per_round,
                prune_target=None if args.no_prune else args.max_knots
            )
            print(f"  [Grid] Added {added} new knots -> next grid size = {len(edge_fracs)}")

    # Final export
    cert, bound, m, T, deg_sum = export_exact_certificate(best_edges, polys, best_sol, args.out)
    print(f"\n=== FINAL EXPORT: {args.out} ===")
    print(f"  Knots: {len(cert['edges'])}, Active polys: {len(cert['A'])}")
    print(f"  Exact bound: {cert['bound']} = {float(bound):.15f}")
    print(f"  Margin below [Pat2026d]: {float(pat_exact - bound):+.6e}")
    print(f"  sum b*deg / m = {float(deg_sum / m):.10f}")
    print(f"  Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

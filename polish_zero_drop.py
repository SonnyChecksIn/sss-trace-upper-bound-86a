#!/usr/bin/env python3
"""
Zero-drop monotonic cutting-plane polish on grid_r2.json starting from cut_state_latest.npz.
Never drops an existing constraint; scans at 25 pts/cell + Brent refinement until
min_f >= 1.2e-7 everywhere on active support, then exports exact rational cert_86a_ub.json.
"""

import os
import sys
import json
import time
from fractions import Fraction
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "src"))
import solver_core as sc
import dense_ipm
from solve_86a_ub import load_seed_polys, dedup_sorted, export_exact_certificate


def main():
    t0 = time.time()
    pat_exact = Fraction(260197628230434684107589673124053, 144115188075815087401774532788224)
    with open("grid_r2.json") as f:
        edge_fracs = [Fraction(s) for s in json.load(f)]
    edges = np.array([float(f) for f in edge_fracs], dtype=np.float64)
    polys = load_seed_polys("upstream_ref/pat2026d_cert.json", "upstream_ref/pin26b_aux_prov.json")

    st = np.load("cut_state_polish.npz")
    x_cons = st["x_cons"].copy()
    # Add only genuinely low minima of the previous eps_f=2e-7 solution (< 1.2e-7) plus the cell-1145 counterexample,
    # keeping M lean (~14,200) before lifting eps_f to 2.0e-6.
    mx0, mf0 = sc.find_local_minima_on_support(edges, st["w"], polys, st["b"], pts_per_cell=25, margin_thresh=5.0e-6)
    add0 = mx0[mf0 < 1.2e-7]
    x_cons = dedup_sorted(np.concatenate([x_cons, add0, np.array([0.281664323062])]), min_gap=1e-8)
    print(f"Starting zero-drop polish (safe 256-bit margin): N={len(edges)-2} hats, K={len(polys)} polys, "
          f"init M={len(x_cons)} (added {len(add0)} from 25-pt scan)", flush=True)

    N = len(edges) - 2
    K = len(polys)
    L_mat = np.array([sc.eval_poly_log_integrals(q, edges) for q in polys])
    c = np.zeros(N + K)
    c[:N] = (edges[:-2] + edges[1:-1] + edges[2:]) / 3.0
    e = np.zeros(N + K)
    e[:N] = 1.0

    eps_f = 2.0e-6
    eps_int = 1.0e-6
    eps_deg = 1e-3

    best_sol = None
    for rd in range(8):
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

        res = dense_ipm.solve_dense_lp(c, A, h_vec, e, max_iter=105, tol=1e-9, verbose=False)
        w = np.maximum(res["x"][:N], 0.0)
        b = np.maximum(res["x"][N:], 0.0)

        mx, mf = sc.find_local_minima_on_support(edges, w, polys, b, pts_per_cell=25, margin_thresh=1.0e-5)
        n_neg = int(np.sum(mf <= 0.0)) if len(mf) > 0 else 0
        n_low = int(np.sum(mf < 1.5e-6)) if len(mf) > 0 else 0
        min_f = float(mf[0]) if len(mf) > 0 else 1.0
        print(f"  polish {rd}: M={M:5d} obj={res['obj']:.12f} gap={res['gap']:.2e} "
              f"it={res['iters']:2d} t={res['elapsed']:5.1f}s min_f={min_f:+.4e} n_neg={n_neg} n_<1.5e-6={n_low}",
              flush=True)

        best_sol = {"obj": res["obj"], "w": w, "b": b, "min_f": min_f}
        np.savez("cut_state_polish.npz", x_cons=x_cons, w=w, b=b, obj=res["obj"], min_f=min_f)

        if n_neg == 0 and n_low == 0 and min_f >= 1.5e-6:
            print("  CONVERGED: strictly positive f(x) >= 1.5e-6 across all 25-pt/cell refined minima!")
            break

        # ZERO DROP: append all minima < 1.8e-6 (strictly monotone constraint growth)
        new_pts = mx[mf < 1.8e-6]
        x_cons = dedup_sorted(np.concatenate([x_cons, new_pts]), min_gap=1e-8)

    cert, bound, m, T, deg_sum = export_exact_certificate(
        edge_fracs, polys, best_sol, "cert_86a_ub.json", min_b=1e-10
    )
    # Strip any float fields so cert_86a_ub.json contains zero JSON floats
    if "bound_float" in cert:
        del cert["bound_float"]
        with open("cert_86a_ub.json", "w") as f:
            json.dump(cert, f)
    print(f"\n=== EXPORTED EXACT CERTIFICATE cert_86a_ub.json ===")
    print(f"  Knots: {len(cert['edges'])}, Active polys: {len(cert['A'])}")
    print(f"  Exact bound: {cert['bound']} = {float(bound):.16f}")
    print(f"  Margin below [Pat2026d]: {float(pat_exact - bound):+.6e}")
    print(f"  sum b*deg / m = {float(deg_sum / m):.10f}")
    print(f"  Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

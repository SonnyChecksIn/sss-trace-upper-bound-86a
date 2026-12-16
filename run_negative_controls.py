#!/usr/bin/env python3
"""
Adversarial Negative Control Suite for Tao Row 86a Upper Bound Verifiers.

Plants 8 distinct adversarial mutations targeting Layer A (schema/order/density/bound/
primitivity/irreducibility/degree-sum), Layer B (auxiliary log-integral positivity),
and Layer C (support potential positivity f(x) > 0), and verifies that BOTH independent
verifiers (verify_arb.py and verify_mpfr) reject EVERY control at its exact target check!
"""

import os
import sys
import json
import copy
import time
import tempfile
import subprocess
from fractions import Fraction


def recompute_exact_bound(cert):
    edges = [Fraction(s) for s in cert["edges"]]
    dens = [Fraction(s) for s in cert["node_densities"]]
    m = Fraction(0)
    T = Fraction(0)
    for i in range(len(edges) - 1):
        a, c = edges[i], edges[i + 1]
        hi = c - a
        rL, rR = dens[i], dens[i + 1]
        m += hi * (rL + rR) / 2
        T += hi * ((2 * a + c) * rL + (a + 2 * c) * rR) / 6
    b = T / m
    cert["bound"] = f"{b.numerator}/{b.denominator}"
    return m, T, b


def build_controls(base_cert):
    controls = []

    # NC1: Overclaimed bound (numerator decremented by 1) -> BOUND_MISMATCH
    c1 = copy.deepcopy(base_cert)
    bf = Fraction(c1["bound"])
    c1["bound"] = f"{bf.numerator - 1}/{bf.denominator}"
    controls.append(("NC1_BOUND_OVERCLAIM", "BOUND_MISMATCH", c1))

    # NC2: Degree-sum violation (bump b[0] so sum b_j deg(Q_j) >= m) -> DEG_SUM
    c2 = copy.deepcopy(base_cert)
    b0 = Fraction(c2["b"][0]) + Fraction(1, 2)
    c2["b"][0] = f"{b0.numerator}/{b0.denominator}"
    controls.append(("NC2_DEG_SUM_VIOLATION", "DEG_SUM", c2))

    # NC3: Reducible primitive polynomial (x - 1)(x - 3) = [3, -4, 1] -> POLY_REDUCIBLE
    c3 = copy.deepcopy(base_cert)
    c3["A"].append([3, -4, 1])
    c3["b"].append("1/1000000000")
    controls.append(("NC3_POLY_REDUCIBLE", "POLY_REDUCIBLE", c3))

    # NC4: Non-primitive polynomial (multiply A[0] by 2) -> POLY_PRIMITIVE
    c4 = copy.deepcopy(base_cert)
    c4["A"][0] = [2 * x for x in c4["A"][0]]
    controls.append(("NC4_POLY_NONPRIMITIVE", "POLY_PRIMITIVE", c4))

    # NC5: Non-monotone knot ordering (swap edges[10] and edges[11]) -> GRID_ORDER
    c5 = copy.deepcopy(base_cert)
    c5["edges"][10], c5["edges"][11] = c5["edges"][11], c5["edges"][10]
    controls.append(("NC5_GRID_NONMONOTONE", "GRID_ORDER", c5))

    # NC6: Negative nodal density -> DENS_NEG
    c6 = copy.deepcopy(base_cert)
    c6["node_densities"][10] = "-1/1000000"
    controls.append(("NC6_DENS_NEGATIVE", "DENS_NEG", c6))

    # NC7: Layer B failure (shrink all knots by 1/4 so int log|x| dmu < 0; Layer A passes 100%) -> INT_LOG_NONPOS
    c7 = copy.deepcopy(base_cert)
    c7["edges"] = [f"{(Fraction(s) / 4).numerator}/{(Fraction(s) / 4).denominator}" for s in c7["edges"]]
    c7["node_densities"] = [f"{(Fraction(s) * 4).numerator}/{(Fraction(s) * 4).denominator}" for s in c7["node_densities"]]
    recompute_exact_bound(c7)
    controls.append(("NC7_INT_LOG_NEGATIVE", "INT_LOG_NONPOS", c7))

    # NC8: Layer C failure (increase b[0] for Q(x)=x by +1/100; Layer A & B pass 100%, f(x)<0 near x=5.6) -> SUPPORT_POS_FAIL
    c8 = copy.deepcopy(base_cert)
    b0_new = Fraction(c8["b"][0]) + Fraction(1, 100)
    c8["b"][0] = f"{b0_new.numerator}/{b0_new.denominator}"
    controls.append(("NC8_SUPPORT_DIP_NEGATIVE", "SUPPORT_POS_FAIL", c8))

    return controls


def run_verifier(cmd, path):
    t0 = time.time()
    p = subprocess.run(cmd + [path], capture_output=True, text=True)
    dt = time.time() - t0
    out = (p.stdout + "\n" + p.stderr).strip()
    return p.returncode, out, dt


def main():
    if len(sys.argv) < 2:
        print("Usage: run_negative_controls.py <cert.json>")
        sys.exit(2)
    cert_path = sys.argv[1]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    arb_cmd = [sys.executable, os.path.join(script_dir, "verify_arb.py")]
    mpfr_cmd = [os.path.join(script_dir, "verify_mpfr")]

    with open(cert_path) as f:
        base_cert = json.load(f)

    controls = build_controls(base_cert)
    all_ok = True
    results = []

    with tempfile.TemporaryDirectory() as td:
        for name, expected_code, mut_cert in controls:
            mpath = os.path.join(td, f"{name}.json")
            with open(mpath, "w") as f:
                json.dump(mut_cert, f)

            rc_a, out_a, dt_a = run_verifier(arb_cmd, mpath)
            rc_m, out_m, dt_m = run_verifier(mpfr_cmd, mpath)

            ok_a = (rc_a != 0) and (f"[{expected_code}]" in out_a)
            ok_m = (rc_m != 0) and (f"[{expected_code}]" in out_m)
            status = "PASS" if (ok_a and ok_m) else "FAIL"
            if not (ok_a and ok_m):
                all_ok = False
            print(f"{name:26s} target={expected_code:17s} | Arb={'OK' if ok_a else 'FAIL'} ({dt_a:4.1f}s) | MPFR={'OK' if ok_m else 'FAIL'} ({dt_m:4.1f}s) | {status}")
            if not ok_a:
                print(f"   Arb output: {out_a[-300:]}")
            if not ok_m:
                print(f"   MPFR output: {out_m[-300:]}")
            results.append({
                "name": name, "expected": expected_code,
                "arb_ok": ok_a, "arb_sec": round(dt_a, 2),
                "mpfr_ok": ok_m, "mpfr_sec": round(dt_m, 2),
            })

    n_pass = sum(1 for r in results if r["arb_ok"] and r["mpfr_ok"])
    print(f"\nNegative controls summary: {n_pass}/{len(results)} rejected at exact target check by BOTH verifiers.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()

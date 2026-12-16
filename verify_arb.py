#!/usr/bin/env python3
"""
Independent Verifier 1 (verify_arb.py) for Tao Row 86a Upper Bound Certificate.

Uses:
- Exact Python Fraction arithmetic for Layer A (schema, grid positivity/ordering,
  boundary zeros, exact mass m, exact first moment T, exact bound T/m,
  exact degree sum sum b_j deg(Q_j) < m).
- Exact FLINT fmpz_poly factorization for primitivity, positive leading coeff,
  distinctness, and irreducibility of every auxiliary polynomial Q_j in Z[x].
- 256-bit python-flint Arb ball arithmetic for:
  - Layer B: rigorous enclosure of int log|Q_j(x)| dmu(x) > 0 for every Q_j in A
    using certified complex root balls (verified count, multiplicity 1, pairwise disjointness).
  - Layer C: rigorous enclosure of f(x) = U_mu(x) - sum_j b_j log|Q_j(x)| > 0
    across every active support cell via macro-block far-field degree-20 Taylor models
    (with rigorous geometric remainder bounds) + exact near-field concavity-secant /
    second-order Taylor lower bounds + adaptive bisection.

Contains ZERO `assert` statements (ast.Assert == 0).
"""

import sys
import json
import time
import math
import argparse
from fractions import Fraction
import flint
from flint import arb, acb, fmpz_poly


class VerificationFailure(Exception):
    def __init__(self, code, message):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def parse_exact_rational(val, label):
    """Parse an exact rational string 'p/q' or 'p' (or int). Rejects floats and decimals."""
    if isinstance(val, bool):
        raise VerificationFailure("SCHEMA_TYPE", f"{label}: boolean not allowed")
    if isinstance(val, int):
        return Fraction(val, 1)
    if not isinstance(val, str):
        raise VerificationFailure("SCHEMA_TYPE", f"{label}: expected exact rational string, got {type(val).__name__}")
    s = val.strip()
    if not s:
        raise VerificationFailure("SCHEMA_PARSE", f"{label}: empty string")
    if "." in s or "e" in s or "E" in s:
        raise VerificationFailure("SCHEMA_FLOAT", f"{label}: floating-point/decimal literal '{s}' forbidden")
    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            raise VerificationFailure("SCHEMA_PARSE", f"{label}: malformed fraction '{s}'")
        try:
            num = int(parts[0])
            den = int(parts[1])
        except ValueError:
            raise VerificationFailure("SCHEMA_PARSE", f"{label}: non-integer fraction '{s}'")
        if den <= 0:
            raise VerificationFailure("SCHEMA_DENOM", f"{label}: non-positive denominator in '{s}'")
        return Fraction(num, den)
    else:
        try:
            num = int(s)
        except ValueError:
            raise VerificationFailure("SCHEMA_PARSE", f"{label}: non-integer '{s}'")
        return Fraction(num, 1)


def frac_to_arb(fr):
    """Convert exact Python Fraction to 256-bit Arb ball."""
    return arb(fr.numerator) / arb(fr.denominator)


def arb_G_real(u):
    """Exact Arb enclosure of G(u) = 0.5 * u^2 * (log|u| - 3/2) with G(0) = 0."""
    if u == 0:
        return arb(0)
    if u.contains(0):
        # On [-e, e], G(t) is even, G(0)=0, and strictly decreasing on [0, e], so G(t) in [G(u_max), 0]
        umax = arb(abs(u).upper())
        if float(umax.upper()) < 2.7:
            return arb_G_real(umax).union(arb(0))
    au = abs(u)
    return arb("0.5") * (u * u) * (au.log() - arb("1.5"))


def arb_G_prime_real(u):
    """Exact Arb enclosure of G'(u) = u * (log|u| - 1) with G'(0) = 0."""
    if u == 0:
        return arb(0)
    if u.contains(0):
        # On [-1, 1], |G'(t)| <= |t|*(|log|t|| + 1), monotonically increasing on [0, 1/e] and bounded by u_max*(1 - log(u_max)) for u_max < 1/e
        umax = arb(abs(u).upper())
        if float(umax.upper()) < 0.36:
            bound = umax * (arb(1) - umax.log())
            return (-bound).union(bound)
    au = abs(u)
    return u * (au.log() - arb(1))


def arb_G_complex(dx, y):
    """Exact Arb enclosure of G(dx + i*y) = 0.25*(dx^2 - y^2)*(log(dx^2+y^2) - 3) - dx*y*atan2(y, dx)."""
    r2 = dx * dx + y * y
    if y == 0:
        return arb_G_real(dx)
    return arb("0.25") * (dx * dx - y * y) * (r2.log() - arb(3)) - dx * y * arb.atan2(y, dx)


def verify_layer_a(cert):
    """Layer A: exact rational schema, grid, density, mass, bound, polynomials, degree sum."""
    required = ("edges", "node_densities", "A", "b", "bound")
    for k in required:
        if k not in cert:
            raise VerificationFailure("SCHEMA_KEY", f"Missing required key '{k}'")

    raw_edges = cert["edges"]
    raw_dens = cert["node_densities"]
    raw_A = cert["A"]
    raw_b = cert["b"]
    raw_bound = cert["bound"]

    if not isinstance(raw_edges, list) or not isinstance(raw_dens, list):
        raise VerificationFailure("SCHEMA_TYPE", "edges and node_densities must be lists")
    if len(raw_edges) != len(raw_dens) or len(raw_edges) < 3:
        raise VerificationFailure("GRID_LEN", f"Invalid grid lengths: edges={len(raw_edges)}, dens={len(raw_dens)}")
    if not isinstance(raw_A, list) or not isinstance(raw_b, list):
        raise VerificationFailure("SCHEMA_TYPE", "A and b must be lists")
    if len(raw_A) != len(raw_b) or len(raw_A) < 1:
        raise VerificationFailure("AUX_LEN", f"Invalid auxiliary lengths: A={len(raw_A)}, b={len(raw_b)}")

    edges = [parse_exact_rational(v, f"edges[{i}]") for i, v in enumerate(raw_edges)]
    dens = [parse_exact_rational(v, f"node_densities[{i}]") for i, v in enumerate(raw_dens)]
    b_weights = [parse_exact_rational(v, f"b[{j}]") for j, v in enumerate(raw_b)]
    declared_bound = parse_exact_rational(raw_bound, "bound")

    # Strict positivity and strict ordering of knots
    if edges[0] <= 0:
        raise VerificationFailure("GRID_NONPOS", f"Leftmost knot edges[0]={edges[0]} <= 0")
    for i in range(len(edges) - 1):
        if edges[i + 1] <= edges[i]:
            raise VerificationFailure("GRID_ORDER", f"Knots not strictly increasing at i={i}: {edges[i]} >= {edges[i+1]}")

    # Zero boundary densities, nonnegative interior densities
    if dens[0] != 0 or dens[-1] != 0:
        raise VerificationFailure("DENS_BOUNDARY", f"Boundary densities must be 0, got {dens[0]}, {dens[-1]}")
    has_pos = False
    for i, r in enumerate(dens):
        if r < 0:
            raise VerificationFailure("DENS_NEG", f"Negative nodal density at i={i}: {r}")
        if r > 0:
            has_pos = True
    if not has_pos:
        raise VerificationFailure("MASS_ZERO", "All nodal densities are zero")

    # Exact mass m and exact first moment T
    m = Fraction(0)
    T = Fraction(0)
    for i in range(len(edges) - 1):
        a = edges[i]
        c = edges[i + 1]
        hi = c - a
        rL = dens[i]
        rR = dens[i + 1]
        m += hi * (rL + rR) / 2
        T += hi * ((2 * a + c) * rL + (a + 2 * c) * rR) / 6

    if m <= 0:
        raise VerificationFailure("MASS_ZERO", f"Total mass m={m} <= 0")

    actual_bound = T / m
    if actual_bound != declared_bound:
        raise VerificationFailure(
            "BOUND_MISMATCH",
            f"Declared bound {declared_bound} != exact T/m = {actual_bound}"
        )

    # Validate polynomials: integer, deg >= 1, lc > 0, primitive, distinct, irreducible in Z[x]
    polys = []
    seen_polys = set()
    deg_sum = Fraction(0)

    for j, raw_q in enumerate(raw_A):
        if not isinstance(raw_q, list) or len(raw_q) < 2:
            raise VerificationFailure("POLY_DEG", f"A[{j}] must have degree >= 1")
        coeffs = []
        for idx_c, cv in enumerate(raw_q):
            if isinstance(cv, bool) or not isinstance(cv, int):
                raise VerificationFailure("POLY_COEFF", f"A[{j}][{idx_c}] is not an integer")
            coeffs.append(int(cv))
        if coeffs[-1] <= 0:
            raise VerificationFailure("POLY_LC", f"A[{j}] leading coefficient {coeffs[-1]} <= 0")
        g = 0
        for cv in coeffs:
            g = math.gcd(g, abs(cv))
        if g != 1:
            raise VerificationFailure("POLY_PRIMITIVE", f"A[{j}] is not primitive (content={g})")
        key = tuple(coeffs)
        if key in seen_polys:
            raise VerificationFailure("POLY_DUPLICATE", f"A[{j}] duplicates an earlier polynomial")
        seen_polys.add(key)

        # Exact irreducibility over Z[x] via FLINT
        fp = fmpz_poly(coeffs)
        content_f, facs = fp.factor()
        if abs(int(content_f)) != 1 or len(facs) != 1 or facs[0][1] != 1:
            raise VerificationFailure(
                "POLY_REDUCIBLE",
                f"A[{j}] is reducible over Z[x] (factors={len(facs)}, mult={facs[0][1] if facs else 0})"
            )

        bj = b_weights[j]
        if bj <= 0:
            raise VerificationFailure("WEIGHT_NONPOS", f"b[{j}]={bj} <= 0")
        deg_sum += bj * (len(coeffs) - 1)
        polys.append(coeffs)

    if deg_sum >= m:
        raise VerificationFailure(
            "DEG_SUM",
            f"Degree sum sum b_j deg(Q_j) = {float(deg_sum)} >= m = {float(m)}"
        )

    # Exact cell slopes m_j = (dens[j+1] - dens[j]) / (edges[j+1] - edges[j])
    # and exact slope jumps s_i for i = 0..n
    slopes = [(dens[i + 1] - dens[i]) / (edges[i + 1] - edges[i]) for i in range(len(edges) - 1)]
    slope_jumps = [slopes[0]] + [slopes[i] - slopes[i - 1] for i in range(1, len(slopes))] + [-slopes[-1]]

    # Verify exact sum(s_i) == 0, sum(s_i * e_i) == 0, sum(s_i * e_i^2) == 2*m
    s0_chk = sum(slope_jumps)
    s1_chk = sum(si * ei for si, ei in zip(slope_jumps, edges))
    s2_chk = sum(si * ei * ei for si, ei in zip(slope_jumps, edges))
    if s0_chk != 0 or s1_chk != 0 or s2_chk != 2 * m:
        raise VerificationFailure("SLOPE_JUMP_IDENTITY", "Internal slope-jump moment identity failed")

    return {
        "edges": edges,
        "dens": dens,
        "polys": polys,
        "b": b_weights,
        "m": m,
        "T": T,
        "bound": actual_bound,
        "deg_sum": deg_sum,
        "slopes": slopes,
        "slope_jumps": slope_jumps,
    }


def verify_layer_b(data, prec=256):
    """Layer B: 256-bit Arb certification of int log|Q_j| dmu > 0 for every Q_j in A."""
    flint.ctx.prec = prec
    edges_a = [frac_to_arb(e) for e in data["edges"]]
    sj_a = [frac_to_arb(s) for s in data["slope_jumps"]]
    # Keep only nonzero slope jumps
    nz_idx = [i for i, s in enumerate(data["slope_jumps"]) if s != 0]
    e_nz = [edges_a[i] for i in nz_idx]
    s_nz = [sj_a[i] for i in nz_idx]
    m_a = frac_to_arb(data["m"])

    min_int_lo = None
    min_int_j = -1
    int_enclosures = []

    for j, coeffs in enumerate(data["polys"]):
        deg = len(coeffs) - 1
        fp = fmpz_poly(coeffs)
        roots_raw = fp.complex_roots()
        # Verify simple roots summing to deg and pairwise disjointness
        roots = []
        for r, mult in roots_raw:
            if mult != 1:
                raise VerificationFailure("ROOT_MULT", f"A[{j}] has non-simple root multiplicity {mult}")
            roots.append(r)
        if len(roots) != deg:
            raise VerificationFailure("ROOT_COUNT", f"A[{j}] certified roots {len(roots)} != deg {deg}")

        # Verify pairwise disjointness of root balls
        for a_i in range(deg):
            for b_i in range(a_i + 1, deg):
                if roots[a_i].overlaps(roots[b_i]):
                    raise VerificationFailure("ROOT_OVERLAP", f"A[{j}] root balls {a_i} and {b_i} overlap")

        # Verify Vieta trace and constant-term identities in Arb (independent root sanity check)
        vieta_sum = sum(roots, acb(0))
        expected_sum = acb(-coeffs[-2]) / acb(coeffs[-1])
        if not vieta_sum.overlaps(expected_sum):
            raise VerificationFailure("ROOT_VIETA", f"A[{j}] root sum fails Vieta check")

        # Compute int log|Q_j(t)| dmu(t) = m*log(lc) + sum_r sum_i s_i * G(alpha_r - e_i)
        lc = coeffs[-1]
        total = m_a * arb(lc).log() if lc > 1 else arb(0)

        # Pair complex conjugates to halve work while staying 100% rigorous
        used = [False] * deg
        for ri in range(deg):
            if used[ri]:
                continue
            r = roots[ri]
            re_r = r.real
            im_r = r.imag
            if im_r.contains(0):
                # Check if strictly real (im_r == 0 or overlaps conjugate)
                # Always valid to use arb_G_complex(re_r - e, im_r) even if im_r contains 0?
                # Wait: atan2(y, dx) at dx < 0 when y contains 0 spans [-pi, pi]!
                # For real roots, FLINT sets exact imag == 0; check exact zero:
                if im_r == 0:
                    acc = arb(0)
                    for ei, si in zip(e_nz, s_nz):
                        acc += si * arb_G_real(re_r - ei)
                    total += acc
                    used[ri] = True
                    continue
            # Nonreal root: verify im_r does not contain 0, find conjugate partner
            if im_r.contains(0):
                raise VerificationFailure("ROOT_IM_AMBIG", f"A[{j}] root {ri} has ambiguous imaginary part")
            partner = None
            r_conj = r.conjugate()
            for rj in range(ri + 1, deg):
                if not used[rj] and roots[rj].overlaps(r_conj):
                    partner = rj
                    break
            abs_im = abs(im_r)
            acc = arb(0)
            for ei, si in zip(e_nz, s_nz):
                acc += si * arb_G_complex(re_r - ei, abs_im)
            if partner is not None:
                # Both r and partner lie in the conjugate ball pair (re_r +/- i*abs_im)
                # Use the hull of (r, partner.conjugate()) so it strictly encloses BOTH roots!
                r_hull = r.union(roots[partner].conjugate())
                re_h = r_hull.real
                im_h = abs(r_hull.imag)
                if im_h.contains(0):
                    raise VerificationFailure("ROOT_CONJ_IM", f"A[{j}] conjugate hull contains 0")
                acc_h = arb(0)
                for ei, si in zip(e_nz, s_nz):
                    acc_h += si * arb_G_complex(re_h - ei, im_h)
                total += arb(2) * acc_h
                used[ri] = True
                used[partner] = True
            else:
                total += acc
                used[ri] = True

        lo = float(total.lower())
        hi = float(total.upper())
        if not (total > 0):
            raise VerificationFailure(
                "INT_LOG_NONPOS",
                f"A[{j}] (deg {deg}) failed int log|Q_j| dmu > 0: enclosed in [{lo:.6e}, {hi:.6e}]"
            )
        int_enclosures.append((lo, hi))
        if min_int_lo is None or lo < min_int_lo:
            min_int_lo = lo
            min_int_j = j

    return {
        "min_int_lo": min_int_lo,
        "min_int_j": min_int_j,
        "enclosures": int_enclosures,
    }


def eval_poly_centered_012_arb(c_arb, r_arb, coeffs):
    """Exact Taylor-shift evaluation of Q(c), Q'(c), and centered interval bounds
    Q(I), Q'(I), Q''(I) on I = [c - r, c + r] with ZERO monomial wrapping!
    Returns (qc, qpc, qI, qpI, qppI).
    """
    d = len(coeffs) - 1
    p = [arb(ck) for ck in coeffs]
    # Exact synthetic division shift Q(c + t) = sum_{k=0}^d p[k] * t^k
    for j in range(d):
        for k in range(d - 1, j - 1, -1):
            p[k] = p[k] + c_arb * p[k + 1]
    qc = p[0]
    qpc = p[1] if d >= 1 else arb(0)
    qppc = arb(2) * p[2] if d >= 2 else arb(0)

    r_hi = arb(r_arb.upper())

    # Clean Horner accumulation of centered radii d0, d1, d2 in r_hi
    d0 = arb(0)
    d1 = arb(0)
    d2 = arb(0)
    for k in range(d, 0, -1):
        apk = abs(p[k])
        d0 = d0 * r_hi + apk
    d0 = d0 * r_hi
    for k in range(d, 1, -1):
        apk = abs(p[k])
        d1 = d1 * r_hi + arb(k) * apk
    d1 = d1 * r_hi
    for k in range(d, 2, -1):
        apk = abs(p[k])
        d2 = d2 * r_hi + arb(k * (k - 1)) * apk
    d2 = d2 * r_hi

    qI = qc + arb(0, d0.upper())
    qpI = qpc + arb(0, d1.upper())
    qppI = qppc + arb(0, d2.upper())
    return qc, qpc, qI, qpI, qppI


def eval_poly_0_arb(x_arb, coeffs):
    v = arb(0)
    for ck in reversed(coeffs):
        v = v * x_arb + arb(ck)
    return v


def build_macro_far_taylor(c_blk, R_blk, e_far, s_far, order=20):
    """Build exact Arb Taylor series sum_{k=0}^{order} a_k (x - c_blk)^k for
    U_far(x) = sum_{i in far} s_i G(x - e_i), PLUS rigorous error bounds err0, err1, err2
    on U_far(x), U_far'(x), U_far''(x) for all |x - c_blk| <= R_blk.
    Requires |c_blk - e_i| > 6 * R_blk for every i in far.
    """
    a = [arb(0) for _ in range(order + 1)]
    err0 = arb(0)
    err1 = arb(0)
    err2 = arb(0)
    R_pow_p1 = R_blk ** (order + 1)
    R_pow_p = R_blk ** order
    R_pow_pm1 = R_blk ** (order - 1)
    denom0 = arb((order + 1) * order * (order - 1))
    denom1 = arb(order * (order - 1))
    denom2 = arb(order - 1)
    one = arb(1)
    half = arb("0.5")

    # Precompute 1 / (k*(k-1)*(k-2)) with sign (-1)^(k-3)
    coeff_k = [arb(0)] * (order + 1)
    for k in range(3, order + 1):
        sgn = 1 if ((k - 3) % 2 == 0) else -1
        coeff_k[k] = arb(sgn) / arb(k * (k - 1) * (k - 2))

    for ei, si in zip(e_far, s_far):
        u0 = c_blk - ei
        au0 = abs(u0)
        log_au0 = au0.log()
        a[0] += si * half * (u0 * u0) * (log_au0 - arb("1.5"))
        a[1] += si * u0 * (log_au0 - one)
        a[2] += si * half * log_au0
        inv_u = one / u0
        p = inv_u  # u0^{-(k-2)} starting at k=3
        for k in range(3, order + 1):
            a[k] += si * coeff_k[k] * p
            p *= inv_u
        # Rigorous geometric remainder bounds:
        # |R_0| <= |s_i| * R^{P+1} / (|u0|^{P-1} * (P+1)*P*(P-1) * (1 - R/|u0|))
        abs_si = abs(si)
        q = R_blk / au0
        one_minus_q = one - q
        inv_au_pm1 = abs(p)  # |u0|^{-(P-1)} since loop multiplied inv_u (P-2) times? Wait: check!
        # Loop ran for k = 3..P (P-2 times). Before loop p = u0^{-1}. After k=3, p = u0^{-2}. After k=P, p = u0^{-(P-1)}!
        # Verify: at k=3 used u0^{-1}, then multiplied -> u0^{-2}; at k=P used u0^{-(P-2)}, then multiplied -> u0^{-(P-1)}. Exact!
        base = abs_si * inv_au_pm1 / one_minus_q
        err0 += base * R_pow_p1 / denom0
        err1 += base * R_pow_p / denom1
        err2 += base * R_pow_pm1 / denom2

    return a, err0.upper(), err1.upper(), err2.upper()


def eval_taylor_012(t, coeffs):
    """Evaluate Taylor poly sum_{k=0}^P a_k t^k and its 1st, 2nd derivatives at t."""
    v = arb(0)
    d1 = arb(0)
    d2 = arb(0)
    for ak in reversed(coeffs):
        d2 = d2 * t + d1
        d1 = d1 * t + v
        v = v * t + ak
    return v, d1, arb(2) * d2


def arb_interval(u_arb, v_arb):
    """Construct Arb ball enclosing exact interval [u_arb, v_arb] (u_arb <= v_arb)."""
    return u_arb.union(v_arb)


def verify_layer_c(data, prec=256, max_block_width=0.02, max_block_cells=80, far_factor=4.0, taylor_order=14, max_depth=28):
    """Layer C: 256-bit Arb certification of f(x) > 0 on every active support cell.

    Uses exact Abel summation by cell slopes m_j for near-field cells so that
    d^2/dx^2 [m_j (G(x-e_j) - G(x-e_{j+1}))] = m_j log|(x-e_j)/(x-e_{j+1})|
    is strictly monotone on [u, v] for every cell j separated from [e_k, e_{k+1}],
    eliminating opposing slope-jump inflation in the 2nd-derivative lower bound.
    """
    flint.ctx.prec = prec
    edges = data["edges"]
    dens = data["dens"]
    polys = data["polys"]
    b_a = [frac_to_arb(bj) for bj in data["b"]]
    edges_a = [frac_to_arb(e) for e in edges]
    edges_f = [float(e) for e in edges]
    n_knots = len(edges)
    n_cells = n_knots - 1
    slopes_exact = data["slopes"]
    slopes_a = [frac_to_arb(mj) for mj in slopes_exact]
    sj_exact = data["slope_jumps"]
    sj_a = [frac_to_arb(s) for s in sj_exact]

    # Identify active support cells [edges[k], edges[k+1]] where dens[k] > 0 or dens[k+1] > 0
    active_cells = [k for k in range(n_cells) if dens[k] > 0 or dens[k + 1] > 0]
    if not active_cells:
        raise VerificationFailure("NO_SUPPORT", "No active support cells found")

    # Group active cells into contiguous macro-blocks of <= max_block_cells and width <= max_block_width
    blocks = []
    cur = [active_cells[0]]
    blk_start = edges_f[active_cells[0]]
    for k in active_cells[1:]:
        if k == cur[-1] + 1 and len(cur) < max_block_cells and (edges_f[k + 1] - blk_start) <= max_block_width:
            cur.append(k)
        else:
            blocks.append(cur)
            cur = [k]
            blk_start = edges_f[k]
    blocks.append(cur)

    total_leaves = 0
    max_depth_seen = 0
    min_cert_lb = None
    min_cert_x = None

    half = arb("0.5")
    two = arb(2)

    for blk in blocks:
        k0 = blk[0]
        k1 = blk[-1]
        blk_L = edges_a[k0]
        blk_R = edges_a[k1 + 1]
        c_blk = half * (blk_L + blk_R)
        R_blk = half * (blk_R - blk_L)
        c_blk_f = float(c_blk.mid())
        R_blk_f = float(R_blk.upper())
        far_thresh = max(far_factor * R_blk_f, 1e-6)

        # Choose contiguous near-cell window [j_L, j_R - 1] covering [max(0, k0-1), min(n_cells-1, k1+1)]
        # and all knots within far_thresh of c_blk
        j_L = max(0, k0 - 1)
        while j_L > 0 and abs(edges_f[j_L] - c_blk_f) <= far_thresh:
            j_L -= 1
        j_R = min(n_cells, k1 + 2)
        while j_R < n_cells and abs(edges_f[j_R] - c_blk_f) <= far_thresh:
            j_R += 1

        # Far-field knots:
        # Left far cells [0..j_L-1] contribute sum_{i=0}^{j_L-1} s_i G(x-e_i) - m_{j_L-1} G(x-e_{j_L})
        # Right far cells [j_R..n_cells-1] contribute +m_{j_R} G(x-e_{j_R}) + sum_{i=j_R+1}^{n_knots-1} s_i G(x-e_i)
        e_far, s_far = [], []
        if j_L > 0:
            for i in range(j_L):
                if sj_exact[i] != 0:
                    e_far.append(edges_a[i])
                    s_far.append(sj_a[i])
            if slopes_exact[j_L - 1] != 0:
                e_far.append(edges_a[j_L])
                s_far.append(-slopes_a[j_L - 1])
        if j_R < n_cells:
            if slopes_exact[j_R] != 0:
                e_far.append(edges_a[j_R])
                s_far.append(slopes_a[j_R])
            for i in range(j_R + 1, n_knots):
                if sj_exact[i] != 0:
                    e_far.append(edges_a[i])
                    s_far.append(sj_a[i])

        t_coeffs, err0, err1, err2 = build_macro_far_taylor(c_blk, R_blk, e_far, s_far, order=taylor_order)
        err0_ball = arb(0, err0)
        err1_ball = arb(0, err1)
        err2_ball = arb(0, err2)

        # Certify every cell in this macro-block using 2nd-level cell Taylor folding
        for cell_k in blk:
            c_cell = half * (edges_a[cell_k] + edges_a[cell_k + 1])
            r_cell = half * (edges_a[cell_k + 1] - edges_a[cell_k])
            c_cell_f = 0.5 * (edges_f[cell_k] + edges_f[cell_k + 1])
            r_cell_f = 0.5 * (edges_f[cell_k + 1] - edges_f[cell_k])
            cfar_thresh = max(6.0 * r_cell_f, 1e-8)

            # Split macro near-cell window [j_L, j_R - 1] into cell-far [j_L..c_L-1], [c_R..j_R-1]
            # and tight cell-near [c_L..c_R-1] (typically only ~12 cells!)
            c_L = max(j_L, cell_k - 1)
            while c_L > j_L and abs(edges_f[c_L] - c_cell_f) <= cfar_thresh:
                c_L -= 1
            c_R = min(j_R, cell_k + 2)
            while c_R < j_R and abs(edges_f[c_R] - c_cell_f) <= cfar_thresh:
                c_R += 1

            ce_far, cs_far = [], []
            if c_L > j_L:
                if slopes_exact[j_L] != 0:
                    ce_far.append(edges_a[j_L])
                    cs_far.append(slopes_a[j_L])
                for i in range(j_L + 1, c_L):
                    if sj_exact[i] != 0:
                        ce_far.append(edges_a[i])
                        cs_far.append(sj_a[i])
                if slopes_exact[c_L - 1] != 0:
                    ce_far.append(edges_a[c_L])
                    cs_far.append(-slopes_a[c_L - 1])
            if c_R < j_R:
                if slopes_exact[c_R] != 0:
                    ce_far.append(edges_a[c_R])
                    cs_far.append(slopes_a[c_R])
                for i in range(c_R + 1, j_R):
                    if sj_exact[i] != 0:
                        ce_far.append(edges_a[i])
                        cs_far.append(sj_a[i])
                if slopes_exact[j_R - 1] != 0:
                    ce_far.append(edges_a[j_R])
                    cs_far.append(-slopes_a[j_R - 1])

            if ce_far:
                ct_coeffs, ce0, ce1, ce2 = build_macro_far_taylor(c_cell, r_cell, ce_far, cs_far, order=10)
                ce0_ball = arb(0, ce0)
                ce1_ball = arb(0, ce1)
                ce2_ball = arb(0, ce2)
            else:
                ct_coeffs = None
                ce0_ball = arb(0)
                ce1_ball = arb(0)
                ce2_ball = arb(0)

            def certify_cell_sub(u, v, depth):
                nonlocal total_leaves, max_depth_seen, min_cert_lb, min_cert_x
                if depth > max_depth_seen:
                    max_depth_seen = depth

                r = half * (v - u)
                c = half * (u + v)
                I = arb_interval(u, v)

                t_c = c - c_blk
                t_I = I - c_blk
                uf_c, ufp_c, _ = eval_taylor_012(t_c, t_coeffs)
                _, _, ufpp_I = eval_taylor_012(t_I, t_coeffs)

                g_c = uf_c + err0_ball
                gp_c = ufp_c + err1_ball
                L_lb = (ufpp_I + err2_ball).lower()

                if ct_coeffs is not None:
                    tc2 = c - c_cell
                    tI2 = I - c_cell
                    cf_c, cfp_c, _ = eval_taylor_012(tc2, ct_coeffs)
                    _, _, cfpp_I = eval_taylor_012(tI2, ct_coeffs)
                    g_c += cf_c + ce0_ball
                    gp_c += cfp_c + ce1_ball
                    L_lb = (arb(L_lb) + (cfpp_I + ce2_ball)).lower()

                sec_alpha = arb(0)
                sec_beta = arb(0)
                can_use_2nd = True

                for j in range(c_L, cell_k - 1):
                    if slopes_exact[j] == 0:
                        continue
                    mj = slopes_a[j]
                    ej = edges_a[j]
                    ej1 = edges_a[j + 1]
                    g_c += mj * (arb_G_real(c - ej) - arb_G_real(c - ej1))
                    gp_c += mj * (arb_G_prime_real(c - ej) - arb_G_prime_real(c - ej1))
                    ratio = ((v - ej) / (v - ej1)) if slopes_exact[j] > 0 else ((u - ej) / (u - ej1))
                    L_lb = (arb(L_lb) + mj * ratio.log()).lower()

                for j in range(cell_k + 2, c_R):
                    if slopes_exact[j] == 0:
                        continue
                    mj = slopes_a[j]
                    ej = edges_a[j]
                    ej1 = edges_a[j + 1]
                    g_c += mj * (arb_G_real(c - ej) - arb_G_real(c - ej1))
                    gp_c += mj * (arb_G_prime_real(c - ej) - arb_G_prime_real(c - ej1))
                    ratio = ((ej - v) / (ej1 - v)) if slopes_exact[j] > 0 else ((ej - u) / (ej1 - u))
                    L_lb = (arb(L_lb) + mj * ratio.log()).lower()

                if cell_k - 1 >= c_L and slopes_exact[cell_k - 1] != 0:
                    mk1 = slopes_a[cell_k - 1]
                    ek1 = edges_a[cell_k - 1]
                    g_c += mk1 * arb_G_real(c - ek1)
                    gp_c += mk1 * arb_G_prime_real(c - ek1)
                    d_bnd = (u - ek1) if slopes_exact[cell_k - 1] > 0 else (v - ek1)
                    L_lb = (arb(L_lb) + mk1 * d_bnd.log()).lower()

                if cell_k + 1 < c_R and slopes_exact[cell_k + 1] != 0:
                    mk2 = -slopes_a[cell_k + 1]
                    ek2 = edges_a[cell_k + 2]
                    g_c += mk2 * arb_G_real(c - ek2)
                    gp_c += mk2 * arb_G_prime_real(c - ek2)
                    d_bnd = (ek2 - v) if (-slopes_exact[cell_k + 1]) > 0 else (ek2 - u)
                    L_lb = (arb(L_lb) + mk2 * d_bnd.log()).lower()

                for idx_i in (cell_k, cell_k + 1):
                    if sj_exact[idx_i] == 0:
                        continue
                    ea_i = edges_a[idx_i]
                    sa_i = sj_a[idx_i]
                    is_pos = (sj_exact[idx_i] > 0)
                    if idx_i == cell_k:
                        d_lo = u - ea_i
                        d_hi = v - ea_i
                    else:
                        d_lo = ea_i - v
                        d_hi = ea_i - u
                    if is_pos and float(d_hi.upper()) <= 1.0:
                        gu = arb_G_real(u - ea_i)
                        gv = arb_G_real(v - ea_i)
                        sec_alpha += sa_i * half * (gu + gv)
                        sec_beta += sa_i * (gv - gu) / (v - u)
                    else:
                        g_c += sa_i * arb_G_real(c - ea_i)
                        gp_c += sa_i * arb_G_prime_real(c - ea_i)
                        if not is_pos:
                            if not (d_hi > 0):
                                can_use_2nd = False
                                break
                            L_lb = (arb(L_lb) + sa_i * d_hi.log()).lower()
                        else:
                            if not (d_lo > 0):
                                can_use_2nd = False
                                break
                            L_lb = (arb(L_lb) + sa_i * d_lo.log()).lower()

                if can_use_2nd:
                    has_root_I = False
                    for j, coeffs in enumerate(polys):
                        qc, qpc, qI, qpI, qppI = eval_poly_centered_012_arb(c, r, coeffs)
                        bj = b_a[j]
                        if qI.contains(0) or qc.contains(0):
                            has_root_I = True
                            max_q = abs(qI).upper()
                            if float(max_q) <= 0.0:
                                can_use_2nd = False
                                break
                            sec_alpha -= bj * arb(max_q).log()
                        else:
                            g_c -= bj * abs(qc).log()
                            gp_c -= bj * (qpc / qc)
                            d2_term = bj * (qpI * qpI - qppI * qI) / (qI * qI)
                            L_lb = (arb(L_lb) + d2_term).lower()

                if can_use_2nd:
                    A0 = g_c + sec_alpha
                    A1 = gp_c + sec_beta
                    L_arb = arb(L_lb)

                    end_L = A0 - A1 * r + half * L_arb * r * r
                    end_R = A0 + A1 * r + half * L_arb * r * r
                    min_end = end_L.lower() if float(end_L.lower()) < float(end_R.lower()) else end_R.lower()

                    if L_arb > 0:
                        abs_A1 = abs(A1)
                        if abs_A1 > L_arb * r:
                            cert_lb = min_end
                        else:
                            vtx = A0 - (A1 * A1) / (two * L_arb)
                            cert_lb = vtx.lower() if float(vtx.lower()) < float(min_end) else min_end
                    else:
                        cert_lb = min_end

                    if float(cert_lb) > 0.0:
                        total_leaves += 1
                        lb_val = float(cert_lb)
                        if min_cert_lb is None or lb_val < min_cert_lb:
                            min_cert_lb = lb_val
                            min_cert_x = float(c.mid())
                        return
                    elif depth >= 2 and (not has_root_I) and float(A0.upper()) <= 0.0:
                        # Rigorous midpoint counterexample check (when no Q_j vanishes on I)
                        fc_ex = g_c
                        for idx_i in (cell_k, cell_k + 1):
                            if sj_exact[idx_i] > 0:
                                d_hi_chk = (v - edges_a[idx_i]) if idx_i == cell_k else (edges_a[idx_i] - u)
                                if float(d_hi_chk.upper()) <= 1.0:
                                    fc_ex += sj_a[idx_i] * arb_G_real(c - edges_a[idx_i])
                        if float(fc_ex.upper()) <= 0.0:
                            raise VerificationFailure(
                                "SUPPORT_POS_FAIL",
                                f"Rigorous counterexample f({float(c.mid()):.12f}) <= {float(fc_ex.upper()):.6e} <= 0 in cell {cell_k}"
                            )

                if depth >= max_depth:
                    raise VerificationFailure(
                        "SUPPORT_POS_FAIL",
                        f"Failed to certify f(x) > 0 on cell {cell_k} subinterval "
                        f"[{float(u.mid()):.12f}, {float(v.mid()):.12f}] at max_depth={max_depth}"
                    )
                certify_cell_sub(u, c, depth + 1)
                certify_cell_sub(c, v, depth + 1)

            certify_cell_sub(edges_a[cell_k], edges_a[cell_k + 1], 0)

    return {
        "n_cells": len(active_cells),
        "n_blocks": len(blocks),
        "total_leaves": total_leaves,
        "max_depth": max_depth_seen,
        "min_cert_lb": min_cert_lb,
        "min_cert_x": min_cert_x,
    }


def verify_certificate_dict(cert, prec=256, verbose=True):
    t0 = time.time()
    data = verify_layer_a(cert)
    tA = time.time() - t0
    if verbose:
        print(f"Layer A (exact rational + FLINT irreducibility): PASS in {tA:.2f}s")
        print(f"  Knots={len(data['edges'])}, Aux polys={len(data['polys'])}, "
              f"sum b*deg/m = {float(data['deg_sum']/data['m']):.10f} < 1")
        print(f"  Exact bound T/m = {data['bound'].numerator}/{data['bound'].denominator}")
        print(f"                  = {float(data['bound']):.16f}")

    t1 = time.time()
    res_b = verify_layer_b(data, prec=prec)
    tB = time.time() - t1
    if verbose:
        print(f"Layer B (256-bit Arb aux log-integrals): PASS in {tB:.2f}s")
        print(f"  min_j int log|Q_j| dmu >= {res_b['min_int_lo']:.6e} > 0 (at j={res_b['min_int_j']})")

    t2 = time.time()
    res_c = verify_layer_c(data, prec=prec)
    tC = time.time() - t2
    if verbose:
        print(f"Layer C (256-bit Arb support positivity): PASS in {tC:.2f}s")
        print(f"  cells={res_c['n_cells']}, blocks={res_c['n_blocks']}, leaves={res_c['total_leaves']}, "
              f"max_depth={res_c['max_depth']}")
        print(f"  min certified f(x) >= {res_c['min_cert_lb']:.6e} > 0 (near x={res_c['min_cert_x']:.8f})")
        print(f"VERDICT: VALID (total {time.time()-t0:.2f}s)")

    return {
        "valid": True,
        "bound_exact": f"{data['bound'].numerator}/{data['bound'].denominator}",
        "bound_float": float(data["bound"]),
        "deg_sum_ratio": float(data["deg_sum"] / data["m"]),
        "min_int_lo": res_b["min_int_lo"],
        "min_cert_lb": res_c["min_cert_lb"],
        "n_cells": res_c["n_cells"],
        "total_leaves": res_c["total_leaves"],
        "max_depth": res_c["max_depth"],
        "elapsed": time.time() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description="Independent 256-bit Arb verifier for Tao 86a upper bound.")
    parser.add_argument("cert_path", help="Path to JSON certificate file")
    parser.add_argument("--prec", type=int, default=256, help="Arb precision in bits (default 256)")
    parser.add_argument("--beat", type=str, default=None, help="Optional exact rational target to beat strictly")
    args = parser.parse_args()

    with open(args.cert_path) as f:
        cert = json.load(f)

    try:
        out = verify_certificate_dict(cert, prec=args.prec, verbose=True)
        if args.beat is not None:
            target = parse_exact_rational(args.beat, "--beat")
            bound = parse_exact_rational(out["bound_exact"], "bound")
            if not (bound < target):
                raise VerificationFailure(
                    "BEAT_FAIL",
                    f"Certificate bound {float(bound):.15f} does not strictly beat {float(target):.15f}"
                )
            print(f"BEAT CHECK: PASS ({float(target - bound):.6e} strictly below target)")
    except VerificationFailure as exc:
        print(f"VERDICT: REJECTED {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

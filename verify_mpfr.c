/*
 * Independent Verifier 2 (verify_mpfr.c) for Tao Row 86a Upper Bound Certificate.
 *
 * Standalone ISO C99 + GMP + 256-bit directed-rounding GNU MPFR verifier.
 * Compile: gcc -O3 -std=c99 -Wall -Wextra verify_mpfr.c -o verify_mpfr -lmpfr -lgmp -lm
 *
 * Verifies Smith's sufficiency criterion ([Smi24], [SO24]):
 *   Layer A (Exact GMP mpq_t / mpz_t):
 *     - Strict JSON parsing with zero floating-point literals in exact rational fields.
 *     - Strictly positive, strictly increasing knots; zero boundary densities; nonnegative interior densities.
 *     - Exact mass m > 0, exact first moment T, exact bound T/m matching declared bound.
 *     - Distinct primitive integer polynomials Q_j with deg >= 1, lc > 0, proven irreducible
 *       over Z[x] via exact mod-p distinct-degree factorization (Musser's degree-set theorem).
 *     - Strictly positive rational weights b_j > 0 and exact sum b_j deg(Q_j) < m.
 *   Layer B (256-bit directed-rounding MPFR intervals):
 *     - Aberth-Ehrlich root finding + rigorous Smith-Gershgorin-Weierstrass disk certification
 *       (disjoint disks certifying all deg(Q_j) roots; conjugation symmetry proves exact reality
 *       for real-axis disks).
 *     - Rigorous lower bound int log|Q_j(x)| dmu(x) > 0 for every Q_j in A.
 *   Layer C (256-bit directed-rounding MPFR intervals):
 *     - Macro-block far-field degree-20 Taylor models with rigorous geometric remainders +
 *       near-field concavity-secant / 2nd-order Taylor + adaptive bisection certifying
 *       f(x) = U_mu(x) - sum_j b_j log|Q_j(x)| > 0 across every active support cell.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <time.h>
#include <gmp.h>
#include <mpfr.h>

#define PREC_BITS 256
#define TAYLOR_ORDER 14
#define CELL_TAYLOR_ORDER 10
#define MAX_DEPTH 28

static void fail(const char *code, const char *msg) {
    fprintf(stdout, "VERDICT: REJECTED [%s] %s\n", code, msg);
    exit(1);
}

/* =========================================================================
 * Directed-rounding MPFR interval arithmetic (iv_t)
 * ========================================================================= */
typedef struct {
    mpfr_t lo;
    mpfr_t hi;
} iv_t;

static void iv_init(iv_t *a) {
    mpfr_init2(a->lo, PREC_BITS);
    mpfr_init2(a->hi, PREC_BITS);
}

static void iv_clear(iv_t *a) {
    mpfr_clear(a->lo);
    mpfr_clear(a->hi);
}

static void iv_set(iv_t *dst, const iv_t *src) {
    mpfr_set(dst->lo, src->lo, MPFR_RNDD);
    mpfr_set(dst->hi, src->hi, MPFR_RNDU);
}

static void iv_set_si(iv_t *dst, long v) {
    mpfr_set_si(dst->lo, v, MPFR_RNDD);
    mpfr_set_si(dst->hi, v, MPFR_RNDU);
}

static void iv_set_d(iv_t *dst, double v) {
    mpfr_set_d(dst->lo, v, MPFR_RNDD);
    mpfr_set_d(dst->hi, v, MPFR_RNDU);
}

static void iv_set_mpz(iv_t *dst, const mpz_t z) {
    mpfr_set_z(dst->lo, z, MPFR_RNDD);
    mpfr_set_z(dst->hi, z, MPFR_RNDU);
}

static void iv_set_mpq(iv_t *dst, const mpq_t q) {
    mpfr_set_q(dst->lo, q, MPFR_RNDD);
    mpfr_set_q(dst->hi, q, MPFR_RNDU);
}

static void iv_set_bounds(iv_t *dst, const mpfr_t lo, const mpfr_t hi) {
    mpfr_set(dst->lo, lo, MPFR_RNDD);
    mpfr_set(dst->hi, hi, MPFR_RNDU);
}

static void iv_union(iv_t *dst, const iv_t *a, const iv_t *b) {
    mpfr_min(dst->lo, a->lo, b->lo, MPFR_RNDD);
    mpfr_max(dst->hi, a->hi, b->hi, MPFR_RNDU);
}

static int iv_contains_zero(const iv_t *a) {
    return (mpfr_sgn(a->lo) <= 0 && mpfr_sgn(a->hi) >= 0);
}

static void iv_add(iv_t *r, const iv_t *a, const iv_t *b) {
    mpfr_add(r->lo, a->lo, b->lo, MPFR_RNDD);
    mpfr_add(r->hi, a->hi, b->hi, MPFR_RNDU);
}

/* Global reusable scratch MPFR temporaries (single-threaded verifier; eliminates millions of heap allocs) */
static mpfr_t g_p1, g_p2, g_p3, g_p4, g_tlo, g_thi, g_one;
static int g_scratch_ready = 0;

static void init_scratch(void) {
    if (g_scratch_ready) return;
    mpfr_init2(g_p1, PREC_BITS); mpfr_init2(g_p2, PREC_BITS);
    mpfr_init2(g_p3, PREC_BITS); mpfr_init2(g_p4, PREC_BITS);
    mpfr_init2(g_tlo, PREC_BITS); mpfr_init2(g_thi, PREC_BITS);
    mpfr_init2(g_one, PREC_BITS); mpfr_set_ui(g_one, 1, MPFR_RNDN);
    g_scratch_ready = 1;
}

static void iv_sub(iv_t *r, const iv_t *a, const iv_t *b) {
    mpfr_sub(g_tlo, a->lo, b->hi, MPFR_RNDD);
    mpfr_sub(g_thi, a->hi, b->lo, MPFR_RNDU);
    mpfr_set(r->lo, g_tlo, MPFR_RNDD);
    mpfr_set(r->hi, g_thi, MPFR_RNDU);
}

static void iv_mul(iv_t *r, const iv_t *a, const iv_t *b) {
    int alo = mpfr_sgn(a->lo), ahi = mpfr_sgn(a->hi);
    int blo = mpfr_sgn(b->lo), bhi = mpfr_sgn(b->hi);
    if (alo >= 0) {
        if (blo >= 0) {
            mpfr_mul(g_tlo, a->lo, b->lo, MPFR_RNDD);
            mpfr_mul(g_thi, a->hi, b->hi, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(g_tlo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(g_thi, a->lo, b->hi, MPFR_RNDU);
        } else {
            mpfr_mul(g_tlo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(g_thi, a->hi, b->hi, MPFR_RNDU);
        }
    } else if (ahi <= 0) {
        if (blo >= 0) {
            mpfr_mul(g_tlo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(g_thi, a->hi, b->lo, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(g_tlo, a->hi, b->hi, MPFR_RNDD);
            mpfr_mul(g_thi, a->lo, b->lo, MPFR_RNDU);
        } else {
            mpfr_mul(g_tlo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(g_thi, a->lo, b->lo, MPFR_RNDU);
        }
    } else {
        if (blo >= 0) {
            mpfr_mul(g_tlo, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(g_thi, a->hi, b->hi, MPFR_RNDU);
        } else if (bhi <= 0) {
            mpfr_mul(g_tlo, a->hi, b->lo, MPFR_RNDD);
            mpfr_mul(g_thi, a->lo, b->lo, MPFR_RNDU);
        } else {
            mpfr_mul(g_p1, a->lo, b->hi, MPFR_RNDD);
            mpfr_mul(g_p2, a->hi, b->lo, MPFR_RNDD);
            mpfr_min(g_tlo, g_p1, g_p2, MPFR_RNDD);
            mpfr_mul(g_p3, a->lo, b->lo, MPFR_RNDU);
            mpfr_mul(g_p4, a->hi, b->hi, MPFR_RNDU);
            mpfr_max(g_thi, g_p3, g_p4, MPFR_RNDU);
        }
    }
    mpfr_set(r->lo, g_tlo, MPFR_RNDD);
    mpfr_set(r->hi, g_thi, MPFR_RNDU);
}

static void iv_sqr(iv_t *r, const iv_t *a) {
    if (mpfr_sgn(a->lo) >= 0) {
        mpfr_mul(g_tlo, a->lo, a->lo, MPFR_RNDD);
        mpfr_mul(g_thi, a->hi, a->hi, MPFR_RNDU);
    } else if (mpfr_sgn(a->hi) <= 0) {
        mpfr_mul(g_tlo, a->hi, a->hi, MPFR_RNDD);
        mpfr_mul(g_thi, a->lo, a->lo, MPFR_RNDU);
    } else {
        mpfr_set_ui(g_tlo, 0, MPFR_RNDD);
        mpfr_mul(g_p1, a->lo, a->lo, MPFR_RNDU);
        mpfr_mul(g_p2, a->hi, a->hi, MPFR_RNDU);
        mpfr_max(g_thi, g_p1, g_p2, MPFR_RNDU);
    }
    mpfr_set(r->lo, g_tlo, MPFR_RNDD);
    mpfr_set(r->hi, g_thi, MPFR_RNDU);
}

static void iv_abs(iv_t *r, const iv_t *a) {
    if (mpfr_sgn(a->lo) >= 0) {
        mpfr_set(g_tlo, a->lo, MPFR_RNDD);
        mpfr_set(g_thi, a->hi, MPFR_RNDU);
    } else if (mpfr_sgn(a->hi) <= 0) {
        mpfr_neg(g_tlo, a->hi, MPFR_RNDD);
        mpfr_neg(g_thi, a->lo, MPFR_RNDU);
    } else {
        mpfr_set_ui(g_tlo, 0, MPFR_RNDD);
        mpfr_neg(g_p1, a->lo, MPFR_RNDU);
        mpfr_max(g_thi, g_p1, a->hi, MPFR_RNDU);
    }
    mpfr_set(r->lo, g_tlo, MPFR_RNDD);
    mpfr_set(r->hi, g_thi, MPFR_RNDU);
}

/* Requires 0 not in b */
static void iv_div(iv_t *r, const iv_t *a, const iv_t *b) {
    iv_t inv_b;
    iv_init(&inv_b);
    mpfr_div(inv_b.lo, g_one, b->hi, MPFR_RNDD);
    mpfr_div(inv_b.hi, g_one, b->lo, MPFR_RNDU);
    iv_mul(r, a, &inv_b);
    iv_clear(&inv_b);
}

/* Requires a->lo > 0 */
static void iv_log(iv_t *r, const iv_t *a) {
    mpfr_log(r->lo, a->lo, MPFR_RNDD);
    mpfr_log(r->hi, a->hi, MPFR_RNDU);
}

static void iv_atan(iv_t *r, const iv_t *a) {
    mpfr_atan(r->lo, a->lo, MPFR_RNDD);
    mpfr_atan(r->hi, a->hi, MPFR_RNDU);
}

/* Requires y->lo > 0: atan2(y, dx) = pi/2 - atan(dx / y) */
static void iv_atan2_pos_y(iv_t *r, const iv_t *dx, const iv_t *y) {
    iv_t q, at, pi2;
    iv_init(&q); iv_init(&at); iv_init(&pi2);
    iv_div(&q, dx, y);
    iv_atan(&at, &q);
    mpfr_const_pi(pi2.lo, MPFR_RNDD);
    mpfr_div_ui(pi2.lo, pi2.lo, 2, MPFR_RNDD);
    mpfr_const_pi(pi2.hi, MPFR_RNDU);
    mpfr_div_ui(pi2.hi, pi2.hi, 2, MPFR_RNDU);
    iv_sub(r, &pi2, &at);
    iv_clear(&q); iv_clear(&at); iv_clear(&pi2);
}

/* G(u) = 0.5 * u^2 * (log|u| - 1.5), with G(0) = 0 */
static void iv_G_real(iv_t *r, const iv_t *u) {
    if (mpfr_zero_p(u->lo) && mpfr_zero_p(u->hi)) {
        iv_set_si(r, 0);
        return;
    }
    if (iv_contains_zero(u)) {
        /* If |u| <= 2.7 < e, G(t) is even, G(0)=0, decreasing on [0, e], so G(u) in [G(umax), 0] */
        iv_t au, umax_iv, gmax, zero;
        iv_init(&au); iv_init(&umax_iv); iv_init(&gmax); iv_init(&zero);
        iv_abs(&au, u);
        if (mpfr_cmp_d(au.hi, 2.7) < 0) {
            iv_set_bounds(&umax_iv, au.hi, au.hi);
            iv_G_real(&gmax, &umax_iv);
            iv_set_si(&zero, 0);
            iv_union(r, &gmax, &zero);
            iv_clear(&au); iv_clear(&umax_iv); iv_clear(&gmax); iv_clear(&zero);
            return;
        }
        iv_clear(&au); iv_clear(&umax_iv); iv_clear(&gmax); iv_clear(&zero);
        fail("INTERVAL_SINGULARITY", "iv_G_real called on wide interval containing 0");
    }
    /* Monotone on [0, e] and [e, inf), or simply evaluate 0.5 * u^2 * (log|u| - 1.5)
       Note: since 0 not in u, |u| > 0; to avoid dependency inflation on narrow intervals,
       direct formula is tight at 256-bit precision for point-like intervals, and for wider
       intervals we use monotonicity on (0, e): */
    iv_t au, u2, lg, c15, half, tmp;
    iv_init(&au); iv_init(&u2); iv_init(&lg); iv_init(&c15); iv_init(&half); iv_init(&tmp);
    iv_abs(&au, u);
    /* If au.hi <= 2.7, G is strictly decreasing on [au.lo, au.hi] -> exact endpoints! */
    if (mpfr_cmp_d(au.hi, 2.7) < 0 && mpfr_cmp(au.lo, au.hi) < 0) {
        iv_t pt_lo, pt_hi, g_lo, g_hi;
        iv_init(&pt_lo); iv_init(&pt_hi); iv_init(&g_lo); iv_init(&g_hi);
        iv_set_bounds(&pt_lo, au.lo, au.lo);
        iv_set_bounds(&pt_hi, au.hi, au.hi);
        iv_G_real(&g_lo, &pt_hi); /* G(au.hi) is smaller */
        iv_G_real(&g_hi, &pt_lo); /* G(au.lo) is larger */
        mpfr_set(r->lo, g_lo.lo, MPFR_RNDD);
        mpfr_set(r->hi, g_hi.hi, MPFR_RNDU);
        iv_clear(&pt_lo); iv_clear(&pt_hi); iv_clear(&g_lo); iv_clear(&g_hi);
        iv_clear(&au); iv_clear(&u2); iv_clear(&lg); iv_clear(&c15); iv_clear(&half); iv_clear(&tmp);
        return;
    }
    iv_sqr(&u2, &au);
    iv_log(&lg, &au);
    iv_set_d(&c15, 1.5);
    iv_sub(&tmp, &lg, &c15);
    iv_mul(&tmp, &u2, &tmp);
    iv_set_d(&half, 0.5);
    iv_mul(r, &half, &tmp);
    iv_clear(&au); iv_clear(&u2); iv_clear(&lg); iv_clear(&c15); iv_clear(&half); iv_clear(&tmp);
}

/* G'(u) = u * (log|u| - 1), with G'(0) = 0 */
static void iv_G_prime_real(iv_t *r, const iv_t *u) {
    if (mpfr_zero_p(u->lo) && mpfr_zero_p(u->hi)) {
        iv_set_si(r, 0);
        return;
    }
    if (iv_contains_zero(u)) {
        iv_t au, bnd, lg, one, tmp;
        iv_init(&au); iv_init(&bnd); iv_init(&lg); iv_init(&one); iv_init(&tmp);
        iv_abs(&au, u);
        if (mpfr_cmp_d(au.hi, 0.36) < 0) {
            iv_set_bounds(&tmp, au.hi, au.hi);
            iv_log(&lg, &tmp);
            iv_set_si(&one, 1);
            iv_sub(&bnd, &one, &lg);
            iv_mul(&bnd, &tmp, &bnd);
            mpfr_neg(r->lo, bnd.hi, MPFR_RNDD);
            mpfr_set(r->hi, bnd.hi, MPFR_RNDU);
            iv_clear(&au); iv_clear(&bnd); iv_clear(&lg); iv_clear(&one); iv_clear(&tmp);
            return;
        }
        iv_clear(&au); iv_clear(&bnd); iv_clear(&lg); iv_clear(&one); iv_clear(&tmp);
        fail("INTERVAL_SINGULARITY", "iv_G_prime_real called on wide interval containing 0");
    }
    iv_t au, lg, one, tmp;
    iv_init(&au); iv_init(&lg); iv_init(&one); iv_init(&tmp);
    iv_abs(&au, u);
    iv_log(&lg, &au);
    iv_set_si(&one, 1);
    iv_sub(&tmp, &lg, &one);
    iv_mul(r, u, &tmp);
    iv_clear(&au); iv_clear(&lg); iv_clear(&one); iv_clear(&tmp);
}

/* G(dx + i*y) = 0.25*(dx^2 - y^2)*(log(dx^2 + y^2) - 3) - dx*y*atan2(y, dx), requires y->lo > 0 */
static void iv_G_complex_pos_y(iv_t *r, const iv_t *dx, const iv_t *y) {
    iv_t dx2, y2, r2, diff, lg, c3, t1, c025, ang, prod, t2;
    iv_init(&dx2); iv_init(&y2); iv_init(&r2); iv_init(&diff);
    iv_init(&lg); iv_init(&c3); iv_init(&t1); iv_init(&c025);
    iv_init(&ang); iv_init(&prod); iv_init(&t2);

    iv_sqr(&dx2, dx);
    iv_sqr(&y2, y);
    iv_add(&r2, &dx2, &y2);
    iv_sub(&diff, &dx2, &y2);
    iv_log(&lg, &r2);
    iv_set_si(&c3, 3);
    iv_sub(&t1, &lg, &c3);
    iv_mul(&t1, &diff, &t1);
    iv_set_d(&c025, 0.25);
    iv_mul(&t1, &c025, &t1);

    iv_atan2_pos_y(&ang, dx, y);
    iv_mul(&prod, dx, y);
    iv_mul(&t2, &prod, &ang);

    iv_sub(r, &t1, &t2);

    iv_clear(&dx2); iv_clear(&y2); iv_clear(&r2); iv_clear(&diff);
    iv_clear(&lg); iv_clear(&c3); iv_clear(&t1); iv_clear(&c025);
    iv_clear(&ang); iv_clear(&prod); iv_clear(&t2);
}

/* =========================================================================
 * Strict Minimal JSON Parser for Certificate
 * ========================================================================= */
typedef struct {
    const char *s;
    size_t pos;
    size_t len;
} parser_t;

static void skip_ws(parser_t *p) {
    while (p->pos < p->len && isspace((unsigned char)p->s[p->pos])) p->pos++;
}

static char peek_ch(parser_t *p) {
    skip_ws(p);
    return (p->pos < p->len) ? p->s[p->pos] : '\0';
}

static void expect_ch(parser_t *p, char ch) {
    skip_ws(p);
    if (p->pos >= p->len || p->s[p->pos] != ch) {
        char buf[64];
        snprintf(buf, sizeof(buf), "Expected '%c' at byte %zu", ch, p->pos);
        fail("SCHEMA_PARSE", buf);
    }
    p->pos++;
}

static char *parse_string(parser_t *p) {
    expect_ch(p, '"');
    size_t start = p->pos;
    while (p->pos < p->len && p->s[p->pos] != '"') {
        if (p->s[p->pos] == '\\') p->pos++;
        p->pos++;
    }
    if (p->pos >= p->len) fail("SCHEMA_PARSE", "Unterminated string");
    size_t slen = p->pos - start;
    char *out = (char *)malloc(slen + 1);
    if (!out) fail("OOM", "Out of memory");
    memcpy(out, p->s + start, slen);
    out[slen] = '\0';
    p->pos++; /* closing quote */
    return out;
}

static void parse_exact_mpq_str(const char *str, mpq_t out, const char *label) {
    if (!str || !*str) fail("SCHEMA_PARSE", label);
    for (const char *c = str; *c; c++) {
        if (*c == '.' || *c == 'e' || *c == 'E') {
            fail("SCHEMA_FLOAT", label);
        }
    }
    const char *slash = strchr(str, '/');
    if (slash) {
        /* Reject second slash */
        if (strchr(slash + 1, '/')) fail("SCHEMA_PARSE", label);
        /* Verify denominator strictly positive integer */
        const char *den = slash + 1;
        if (!*den || *den == '-') fail("SCHEMA_DENOM", label);
        for (const char *c = den; *c; c++) {
            if (!isdigit((unsigned char)*c)) fail("SCHEMA_PARSE", label);
        }
        /* Verify numerator integer */
        const char *num = str;
        if (*num == '-') num++;
        if (num == slash) fail("SCHEMA_PARSE", label);
        for (const char *c = num; c < slash; c++) {
            if (!isdigit((unsigned char)*c)) fail("SCHEMA_PARSE", label);
        }
    } else {
        const char *num = str;
        if (*num == '-') num++;
        if (!*num) fail("SCHEMA_PARSE", label);
        for (const char *c = num; *c; c++) {
            if (!isdigit((unsigned char)*c)) fail("SCHEMA_PARSE", label);
        }
    }
    if (mpq_set_str(out, str, 10) != 0) fail("SCHEMA_PARSE", label);
    if (mpz_sgn(mpq_denref(out)) <= 0) fail("SCHEMA_DENOM", label);
    mpq_canonicalize(out);
}

static void parse_exact_mpq_token(parser_t *p, mpq_t out, const char *label) {
    char ch = peek_ch(p);
    if (ch == '"') {
        char *s = parse_string(p);
        parse_exact_mpq_str(s, out, label);
        free(s);
    } else if (ch == '-' || isdigit((unsigned char)ch)) {
        size_t start = p->pos;
        if (p->s[p->pos] == '-') p->pos++;
        while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '.' || p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
            fail("SCHEMA_FLOAT", label);
        }
        size_t slen = p->pos - start;
        char *buf = (char *)malloc(slen + 1);
        memcpy(buf, p->s + start, slen);
        buf[slen] = '\0';
        parse_exact_mpq_str(buf, out, label);
        free(buf);
    } else {
        fail("SCHEMA_TYPE", label);
    }
}

static void parse_exact_mpz_token(parser_t *p, mpz_t out, const char *label) {
    char ch = peek_ch(p);
    if (ch != '-' && !isdigit((unsigned char)ch)) fail("POLY_COEFF", label);
    size_t start = p->pos;
    if (p->s[p->pos] == '-') p->pos++;
    if (p->pos >= p->len || !isdigit((unsigned char)p->s[p->pos])) fail("POLY_COEFF", label);
    while (p->pos < p->len && isdigit((unsigned char)p->s[p->pos])) p->pos++;
    if (p->pos < p->len && (p->s[p->pos] == '.' || p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        fail("POLY_COEFF", label);
    }
    size_t slen = p->pos - start;
    char *buf = (char *)malloc(slen + 1);
    memcpy(buf, p->s + start, slen);
    buf[slen] = '\0';
    if (mpz_set_str(out, buf, 10) != 0) fail("POLY_COEFF", label);
    free(buf);
}

static void skip_json_value(parser_t *p) {
    char ch = peek_ch(p);
    if (ch == '"') {
        free(parse_string(p));
    } else if (ch == '[') {
        p->pos++;
        if (peek_ch(p) != ']') {
            for (;;) {
                skip_json_value(p);
                if (peek_ch(p) == ',') { p->pos++; continue; }
                break;
            }
        }
        expect_ch(p, ']');
    } else if (ch == '{') {
        p->pos++;
        if (peek_ch(p) != '}') {
            for (;;) {
                free(parse_string(p));
                expect_ch(p, ':');
                skip_json_value(p);
                if (peek_ch(p) == ',') { p->pos++; continue; }
                break;
            }
        }
        expect_ch(p, '}');
    } else {
        while (p->pos < p->len && !isspace((unsigned char)p->s[p->pos])
               && p->s[p->pos] != ',' && p->s[p->pos] != '}' && p->s[p->pos] != ']') {
            p->pos++;
        }
    }
}

typedef struct {
    int deg;
    mpz_t *c; /* constant-first, length deg + 1 */
} poly_t;

typedef struct {
    int n_edges;
    mpq_t *edges;
    int n_dens;
    mpq_t *dens;
    int n_polys;
    poly_t *polys;
    int n_b;
    mpq_t *b;
    int has_bound;
    mpq_t bound;
} cert_t;

static mpq_t *parse_mpq_array(parser_t *p, int *out_n, const char *label) {
    expect_ch(p, '[');
    int cap = 64, n = 0;
    mpq_t *arr = (mpq_t *)malloc((size_t)cap * sizeof(mpq_t));
    if (peek_ch(p) != ']') {
        for (;;) {
            if (n >= cap) {
                cap *= 2;
                arr = (mpq_t *)realloc(arr, (size_t)cap * sizeof(mpq_t));
            }
            mpq_init(arr[n]);
            parse_exact_mpq_token(p, arr[n], label);
            n++;
            if (peek_ch(p) == ',') { p->pos++; continue; }
            break;
        }
    }
    expect_ch(p, ']');
    *out_n = n;
    return arr;
}

static poly_t *parse_poly_array(parser_t *p, int *out_n) {
    expect_ch(p, '[');
    int cap = 32, n = 0;
    poly_t *arr = (poly_t *)malloc((size_t)cap * sizeof(poly_t));
    if (peek_ch(p) != ']') {
        for (;;) {
            if (n >= cap) {
                cap *= 2;
                arr = (poly_t *)realloc(arr, (size_t)cap * sizeof(poly_t));
            }
            expect_ch(p, '[');
            int ccap = 16, cn = 0;
            mpz_t *cs = (mpz_t *)malloc((size_t)ccap * sizeof(mpz_t));
            if (peek_ch(p) != ']') {
                for (;;) {
                    if (cn >= ccap) {
                        ccap *= 2;
                        cs = (mpz_t *)realloc(cs, (size_t)ccap * sizeof(mpz_t));
                    }
                    mpz_init(cs[cn]);
                    parse_exact_mpz_token(p, cs[cn], "A[j][k]");
                    cn++;
                    if (peek_ch(p) == ',') { p->pos++; continue; }
                    break;
                }
            }
            expect_ch(p, ']');
            if (cn < 2) fail("POLY_DEG", "Polynomial must have degree >= 1");
            arr[n].deg = cn - 1;
            arr[n].c = cs;
            n++;
            if (peek_ch(p) == ',') { p->pos++; continue; }
            break;
        }
    }
    expect_ch(p, ']');
    *out_n = n;
    return arr;
}

static void load_cert(const char *path, cert_t *cert) {
    memset(cert, 0, sizeof(*cert));
    mpq_init(cert->bound);
    FILE *fp = fopen(path, "rb");
    if (!fp) fail("IO_ERROR", "Cannot open certificate file");
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) fail("OOM", "Out of memory");
    if (fread(buf, 1, (size_t)sz, fp) != (size_t)sz) fail("IO_ERROR", "Short read");
    buf[sz] = '\0';
    fclose(fp);

    parser_t p = { buf, 0, (size_t)sz };
    expect_ch(&p, '{');
    int has_e = 0, has_d = 0, has_A = 0, has_b = 0;
    if (peek_ch(&p) != '}') {
        for (;;) {
            char *key = parse_string(&p);
            expect_ch(&p, ':');
            if (strcmp(key, "edges") == 0) {
                cert->edges = parse_mpq_array(&p, &cert->n_edges, "edges");
                has_e = 1;
            } else if (strcmp(key, "node_densities") == 0) {
                cert->dens = parse_mpq_array(&p, &cert->n_dens, "node_densities");
                has_d = 1;
            } else if (strcmp(key, "A") == 0) {
                cert->polys = parse_poly_array(&p, &cert->n_polys);
                has_A = 1;
            } else if (strcmp(key, "b") == 0) {
                cert->b = parse_mpq_array(&p, &cert->n_b, "b");
                has_b = 1;
            } else if (strcmp(key, "bound") == 0) {
                parse_exact_mpq_token(&p, cert->bound, "bound");
                cert->has_bound = 1;
            } else {
                skip_json_value(&p);
            }
            free(key);
            if (peek_ch(&p) == ',') { p.pos++; continue; }
            break;
        }
    }
    expect_ch(&p, '}');
    free(buf);
    if (!has_e || !has_d || !has_A || !has_b || !cert->has_bound) {
        fail("SCHEMA_KEY", "Missing required certificate key(s)");
    }
}

/* =========================================================================
 * Exact Irreducibility over Z[x] via Mod-p Distinct-Degree Factorization
 * (Musser's Degree-Set Intersection Theorem)
 * ========================================================================= */
static uint64_t mod_pow_u64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1;
    a %= p;
    while (e) {
        if (e & 1) r = (uint64_t)(((__uint128_t)r * a) % p);
        a = (uint64_t)(((__uint128_t)a * a) % p);
        e >>= 1;
    }
    return r;
}

typedef struct {
    int deg;
    uint64_t c[64];
} fp_poly_t;

static void fp_norm(fp_poly_t *a) {
    while (a->deg >= 0 && a->c[a->deg] == 0) a->deg--;
}

static void fp_make_monic(fp_poly_t *a, uint64_t p) {
    fp_norm(a);
    if (a->deg < 0) return;
    uint64_t inv = mod_pow_u64(a->c[a->deg], p - 2, p);
    for (int i = 0; i <= a->deg; i++) {
        a->c[i] = (uint64_t)(((__uint128_t)a->c[i] * inv) % p);
    }
}

static void fp_divmod(const fp_poly_t *a, const fp_poly_t *b, fp_poly_t *q, fp_poly_t *r, uint64_t p) {
    *r = *a;
    fp_norm(r);
    if (q) { q->deg = -1; memset(q->c, 0, sizeof(q->c)); }
    if (r->deg < b->deg) return;
    uint64_t inv_lc = mod_pow_u64(b->c[b->deg], p - 2, p);
    if (q) q->deg = r->deg - b->deg;
    for (int i = r->deg; i >= b->deg; i--) {
        if (r->c[i] == 0) continue;
        uint64_t fac = (uint64_t)(((__uint128_t)r->c[i] * inv_lc) % p);
        if (q) q->c[i - b->deg] = fac;
        for (int j = 0; j <= b->deg; j++) {
            uint64_t sub = (uint64_t)(((__uint128_t)fac * b->c[j]) % p);
            r->c[i - b->deg + j] = (r->c[i - b->deg + j] + p - sub) % p;
        }
    }
    fp_norm(r);
    if (q) fp_norm(q);
}

static void fp_mulmod(const fp_poly_t *a, const fp_poly_t *b, const fp_poly_t *modp, fp_poly_t *out, uint64_t p) {
    uint64_t tmp[128];
    memset(tmp, 0, sizeof(tmp));
    int deg = (a->deg >= 0 && b->deg >= 0) ? (a->deg + b->deg) : -1;
    for (int i = 0; i <= a->deg; i++) {
        for (int j = 0; j <= b->deg; j++) {
            tmp[i + j] = (uint64_t)((tmp[i + j] + (__uint128_t)a->c[i] * b->c[j]) % p);
        }
    }
    while (deg >= 0 && tmp[deg] == 0) deg--;
    /* Reduce mod modp */
    uint64_t inv_lc = mod_pow_u64(modp->c[modp->deg], p - 2, p);
    for (int i = deg; i >= modp->deg; i--) {
        if (tmp[i] == 0) continue;
        uint64_t fac = (uint64_t)(((__uint128_t)tmp[i] * inv_lc) % p);
        for (int j = 0; j <= modp->deg; j++) {
            uint64_t sub = (uint64_t)(((__uint128_t)fac * modp->c[j]) % p);
            tmp[i - modp->deg + j] = (tmp[i - modp->deg + j] + p - sub) % p;
        }
    }
    out->deg = (deg < modp->deg) ? deg : (modp->deg - 1);
    memset(out->c, 0, sizeof(out->c));
    for (int i = 0; i <= out->deg; i++) out->c[i] = tmp[i];
    fp_norm(out);
}

static void fp_powmod(const fp_poly_t *base, uint64_t e, const fp_poly_t *modp, fp_poly_t *out, uint64_t p) {
    fp_poly_t res, b;
    memset(&res, 0, sizeof(res));
    res.deg = 0; res.c[0] = 1;
    b = *base;
    while (e) {
        if (e & 1) fp_mulmod(&res, &b, modp, &res, p);
        e >>= 1;
        if (e) fp_mulmod(&b, &b, modp, &b, p);
    }
    *out = res;
}

static void fp_gcd(fp_poly_t a, fp_poly_t b, fp_poly_t *out, uint64_t p) {
    fp_poly_t r;
    while (b.deg >= 0) {
        fp_divmod(&a, &b, NULL, &r, p);
        a = b;
        b = r;
    }
    fp_make_monic(&a, p);
    *out = a;
}

static int is_small_prime(uint64_t n) {
    if (n < 2) return 0;
    for (uint64_t d = 2; d * d <= n; d++) if (n % d == 0) return 0;
    return 1;
}

/* Proves Q(x) (primitive, deg >= 1, lc > 0) is irreducible over Z[x].
 * Returns 1 if proven irreducible, 0 otherwise. */
static int prove_irreducible_z(const poly_t *Q) {
    int d = Q->deg;
    if (d == 1) return 1;
    if (d >= 62) return 0;

    uint64_t possible_proper = ((1ULL << d) - 2ULL); /* bits 1 .. d-1 */
    int good_primes = 0;

    for (uint64_t p = 2; p < 5000 && possible_proper != 0ULL; p++) {
        if (!is_small_prime(p)) continue;
        if (mpz_fdiv_ui(Q->c[d], p) == 0) continue;

        fp_poly_t f, fp_der, g_chk;
        memset(&f, 0, sizeof(f));
        memset(&fp_der, 0, sizeof(fp_der));
        f.deg = d;
        for (int i = 0; i <= d; i++) {
            f.c[i] = mpz_fdiv_ui(Q->c[i], p);
        }
        fp_make_monic(&f, p);
        fp_der.deg = d - 1;
        for (int i = 1; i <= d; i++) {
            fp_der.c[i - 1] = (uint64_t)(((__uint128_t)f.c[i] * (uint64_t)i) % p);
        }
        fp_norm(&fp_der);
        fp_gcd(f, fp_der, &g_chk, p);
        if (g_chk.deg > 0) continue; /* p divides disc(Q) */
        good_primes++;

        /* Distinct-degree factorization of squarefree monic f mod p */
        fp_poly_t g = f;
        fp_poly_t h, hmx, u, qtmp;
        memset(&h, 0, sizeof(h));
        h.deg = (g.deg >= 1) ? 1 : -1;
        if (h.deg == 1) h.c[1] = 1; /* h(x) = x */

        uint64_t sub_mask = 1ULL;
        for (int k = 1; 2 * k <= g.deg; k++) {
            fp_powmod(&h, p, &g, &h, p);
            /* hmx = h - x mod p */
            hmx = h;
            if (hmx.deg < 1) hmx.deg = 1;
            hmx.c[1] = (hmx.c[1] + p - 1) % p;
            fp_norm(&hmx);
            fp_gcd(hmx, g, &u, p);
            if (u.deg > 0) {
                int mult = u.deg / k;
                for (int t = 0; t < mult; t++) {
                    sub_mask |= (sub_mask << k);
                }
                fp_divmod(&g, &u, &qtmp, &hmx, p);
                g = qtmp;
                if (g.deg <= 0) break;
                fp_divmod(&h, &g, NULL, &hmx, p);
                h = hmx;
            }
        }
        if (g.deg > 0) {
            sub_mask |= (sub_mask << g.deg);
        }
        possible_proper &= sub_mask;
    }

    return (good_primes > 0 && possible_proper == 0ULL);
}

/* =========================================================================
 * Layer B: Aberth-Ehrlich + Rigorous Smith-Weierstrass Root Certification
 * ========================================================================= */
typedef struct {
    mpfr_t re;
    mpfr_t im;
} cpx_t;

static void cpx_init(cpx_t *z) { mpfr_init2(z->re, PREC_BITS); mpfr_init2(z->im, PREC_BITS); }
static void cpx_clear(cpx_t *z) { mpfr_clear(z->re); mpfr_clear(z->im); }

static void cpx_add(cpx_t *r, const cpx_t *a, const cpx_t *b) {
    mpfr_add(r->re, a->re, b->re, MPFR_RNDN);
    mpfr_add(r->im, a->im, b->im, MPFR_RNDN);
}
static void cpx_sub(cpx_t *r, const cpx_t *a, const cpx_t *b) {
    mpfr_sub(r->re, a->re, b->re, MPFR_RNDN);
    mpfr_sub(r->im, a->im, b->im, MPFR_RNDN);
}
static void cpx_mul(cpx_t *r, const cpx_t *a, const cpx_t *b) {
    mpfr_t t1, t2, re, im;
    mpfr_init2(t1, PREC_BITS); mpfr_init2(t2, PREC_BITS);
    mpfr_init2(re, PREC_BITS); mpfr_init2(im, PREC_BITS);
    mpfr_mul(t1, a->re, b->re, MPFR_RNDN); mpfr_mul(t2, a->im, b->im, MPFR_RNDN);
    mpfr_sub(re, t1, t2, MPFR_RNDN);
    mpfr_mul(t1, a->re, b->im, MPFR_RNDN); mpfr_mul(t2, a->im, b->re, MPFR_RNDN);
    mpfr_add(im, t1, t2, MPFR_RNDN);
    mpfr_set(r->re, re, MPFR_RNDN); mpfr_set(r->im, im, MPFR_RNDN);
    mpfr_clear(t1); mpfr_clear(t2); mpfr_clear(re); mpfr_clear(im);
}
static void cpx_div(cpx_t *r, const cpx_t *a, const cpx_t *b) {
    mpfr_t den, t1, t2, re, im;
    mpfr_init2(den, PREC_BITS); mpfr_init2(t1, PREC_BITS); mpfr_init2(t2, PREC_BITS);
    mpfr_init2(re, PREC_BITS); mpfr_init2(im, PREC_BITS);
    mpfr_mul(t1, b->re, b->re, MPFR_RNDN); mpfr_mul(t2, b->im, b->im, MPFR_RNDN);
    mpfr_add(den, t1, t2, MPFR_RNDN);
    mpfr_mul(t1, a->re, b->re, MPFR_RNDN); mpfr_mul(t2, a->im, b->im, MPFR_RNDN);
    mpfr_add(re, t1, t2, MPFR_RNDN); mpfr_div(re, re, den, MPFR_RNDN);
    mpfr_mul(t1, a->im, b->re, MPFR_RNDN); mpfr_mul(t2, a->re, b->im, MPFR_RNDN);
    mpfr_sub(im, t1, t2, MPFR_RNDN); mpfr_div(im, im, den, MPFR_RNDN);
    mpfr_set(r->re, re, MPFR_RNDN); mpfr_set(r->im, im, MPFR_RNDN);
    mpfr_clear(den); mpfr_clear(t1); mpfr_clear(t2); mpfr_clear(re); mpfr_clear(im);
}

typedef struct {
    iv_t re;
    iv_t im;
    int is_real;
} cert_root_t;

/* Evaluate monic P(z) = Q(z)/lc in interval complex arithmetic (re + i*im) */
static void eval_monic_poly_civ(const poly_t *Q, const iv_t *zr, const iv_t *zi, iv_t *vr, iv_t *vi) {
    iv_t c_iv, nr, ni, t1, t2, lc_iv;
    iv_init(&c_iv); iv_init(&nr); iv_init(&ni); iv_init(&t1); iv_init(&t2); iv_init(&lc_iv);
    iv_set_mpz(&lc_iv, Q->c[Q->deg]);
    iv_set_si(vr, 0);
    iv_set_si(vi, 0);
    for (int k = Q->deg; k >= 0; k--) {
        /* v = v * z + c_k */
        iv_mul(&t1, vr, zr); iv_mul(&t2, vi, zi); iv_sub(&nr, &t1, &t2);
        iv_mul(&t1, vr, zi); iv_mul(&t2, vi, zr); iv_add(&ni, &t1, &t2);
        iv_set_mpz(&c_iv, Q->c[k]);
        iv_add(vr, &nr, &c_iv);
        iv_set(vi, &ni);
    }
    iv_div(vr, vr, &lc_iv);
    iv_div(vi, vi, &lc_iv);
    iv_clear(&c_iv); iv_clear(&nr); iv_clear(&ni); iv_clear(&t1); iv_clear(&t2); iv_clear(&lc_iv);
}

/* Find and rigorously certify all deg(Q) complex roots of Q via Aberth-Ehrlich + Smith's theorem */
static void certify_poly_roots(const poly_t *Q, cert_root_t *out_roots) {
    int d = Q->deg;
    mpfr_t *cf = (mpfr_t *)malloc((size_t)(d + 1) * sizeof(mpfr_t));
    for (int k = 0; k <= d; k++) {
        mpfr_init2(cf[k], PREC_BITS);
        mpfr_set_z(cf[k], Q->c[k], MPFR_RNDN);
    }

    cpx_t *z = (cpx_t *)malloc((size_t)d * sizeof(cpx_t));
    for (int i = 0; i < d; i++) {
        cpx_init(&z[i]);
        /* Cauchy bound + asymmetric circle initial guesses */
        double ang = 2.0 * 3.14159265358979323846 * ((double)i + 0.137) / (double)d + 0.21;
        double rad = 3.0 + 0.37 * ((double)(i % 5));
        mpfr_set_d(z[i].re, 2.0 + rad * cos(ang), MPFR_RNDN);
        mpfr_set_d(z[i].im, rad * sin(ang), MPFR_RNDN);
    }

    /* Aberth-Ehrlich iterations (up to 400 iterations, converges in ~25) */
    cpx_t val, der, w, sum, diff, inv, denom, tmp;
    cpx_init(&val); cpx_init(&der); cpx_init(&w); cpx_init(&sum);
    cpx_init(&diff); cpx_init(&inv); cpx_init(&denom); cpx_init(&tmp);
    mpfr_t max_step, step_abs, t1, t2;
    mpfr_init2(max_step, PREC_BITS); mpfr_init2(step_abs, PREC_BITS);
    mpfr_init2(t1, PREC_BITS); mpfr_init2(t2, PREC_BITS);

    for (int iter = 0; iter < 500; iter++) {
        mpfr_set_ui(max_step, 0, MPFR_RNDN);
        for (int i = 0; i < d; i++) {
            mpfr_set_ui(val.re, 0, MPFR_RNDN); mpfr_set_ui(val.im, 0, MPFR_RNDN);
            mpfr_set_ui(der.re, 0, MPFR_RNDN); mpfr_set_ui(der.im, 0, MPFR_RNDN);
            for (int k = d; k >= 0; k--) {
                cpx_mul(&tmp, &der, &z[i]); cpx_add(&der, &tmp, &val);
                cpx_mul(&tmp, &val, &z[i]);
                mpfr_add(val.re, tmp.re, cf[k], MPFR_RNDN);
                mpfr_set(val.im, tmp.im, MPFR_RNDN);
            }
            /* Newton step w = val / der */
            cpx_div(&w, &val, &der);
            mpfr_set_ui(sum.re, 0, MPFR_RNDN); mpfr_set_ui(sum.im, 0, MPFR_RNDN);
            cpx_t one_c; cpx_init(&one_c);
            mpfr_set_ui(one_c.re, 1, MPFR_RNDN); mpfr_set_ui(one_c.im, 0, MPFR_RNDN);
            for (int j = 0; j < d; j++) {
                if (j == i) continue;
                cpx_sub(&diff, &z[i], &z[j]);
                cpx_div(&inv, &one_c, &diff);
                cpx_add(&sum, &sum, &inv);
            }
            cpx_mul(&tmp, &w, &sum);
            cpx_sub(&denom, &one_c, &tmp);
            cpx_div(&tmp, &w, &denom);
            cpx_sub(&z[i], &z[i], &tmp);
            cpx_clear(&one_c);

            mpfr_mul(t1, tmp.re, tmp.re, MPFR_RNDN);
            mpfr_mul(t2, tmp.im, tmp.im, MPFR_RNDN);
            mpfr_add(step_abs, t1, t2, MPFR_RNDN);
            mpfr_sqrt(step_abs, step_abs, MPFR_RNDN);
            if (mpfr_cmp(step_abs, max_step) > 0) mpfr_set(max_step, step_abs, MPFR_RNDN);
        }
        if (mpfr_cmp_d(max_step, 1e-70) < 0) break;
    }

    /* Snap tiny imaginary parts (< 1e-40) to exact 0 before Smith certification */
    for (int i = 0; i < d; i++) {
        mpfr_abs(t1, z[i].im, MPFR_RNDN);
        if (mpfr_cmp_d(t1, 1e-40) < 0) {
            mpfr_set_ui(z[i].im, 0, MPFR_RNDN);
        }
    }

    /* Rigorous Smith-Weierstrass disk radii: R_i = d * |P(z_i)|_hi / prod_{j!=i} |z_i - z_j|_lo */
    mpfr_t *R = (mpfr_t *)malloc((size_t)d * sizeof(mpfr_t));
    for (int i = 0; i < d; i++) {
        mpfr_init2(R[i], PREC_BITS);
        iv_t zr, zi, vr, vi, vr2, vi2, pnorm2;
        iv_init(&zr); iv_init(&zi); iv_init(&vr); iv_init(&vi);
        iv_init(&vr2); iv_init(&vi2); iv_init(&pnorm2);
        iv_set_bounds(&zr, z[i].re, z[i].re);
        iv_set_bounds(&zi, z[i].im, z[i].im);
        eval_monic_poly_civ(Q, &zr, &zi, &vr, &vi);
        iv_sqr(&vr2, &vr);
        iv_sqr(&vi2, &vi);
        iv_add(&pnorm2, &vr2, &vi2);
        mpfr_t num_hi, den_lo;
        mpfr_init2(num_hi, PREC_BITS); mpfr_init2(den_lo, PREC_BITS);
        mpfr_sqrt(num_hi, pnorm2.hi, MPFR_RNDU);
        mpfr_set_ui(den_lo, 1, MPFR_RNDD);

        for (int j = 0; j < d; j++) {
            if (j == i) continue;
            iv_t zjr, zji, dr, di, dr2, di2, d2;
            iv_init(&zjr); iv_init(&zji); iv_init(&dr); iv_init(&di);
            iv_init(&dr2); iv_init(&di2); iv_init(&d2);
            iv_set_bounds(&zjr, z[j].re, z[j].re);
            iv_set_bounds(&zji, z[j].im, z[j].im);
            iv_sub(&dr, &zr, &zjr);
            iv_sub(&di, &zi, &zji);
            iv_sqr(&dr2, &dr);
            iv_sqr(&di2, &di);
            iv_add(&d2, &dr2, &di2);
            if (mpfr_sgn(d2.lo) <= 0) fail("ROOT_SEPARATION", "Coincident root approximations");
            mpfr_t dist_lo;
            mpfr_init2(dist_lo, PREC_BITS);
            mpfr_sqrt(dist_lo, d2.lo, MPFR_RNDD);
            mpfr_mul(den_lo, den_lo, dist_lo, MPFR_RNDD);
            mpfr_clear(dist_lo);
            iv_clear(&zjr); iv_clear(&zji); iv_clear(&dr); iv_clear(&di);
            iv_clear(&dr2); iv_clear(&di2); iv_clear(&d2);
        }
        mpfr_mul_ui(num_hi, num_hi, (unsigned long)d, MPFR_RNDU);
        mpfr_div(R[i], num_hi, den_lo, MPFR_RNDU);
        /* Inflate slightly by 1 ULP for safety */
        mpfr_nextabove(R[i]);

        mpfr_clear(num_hi); mpfr_clear(den_lo);
        iv_clear(&zr); iv_clear(&zi); iv_clear(&vr); iv_clear(&vi);
        iv_clear(&vr2); iv_clear(&vi2); iv_clear(&pnorm2);
    }

    /* Verify strict pairwise disjointness of all d disks: |z_i - z_j|_lo > (R_i + R_j)_hi */
    for (int i = 0; i < d; i++) {
        for (int j = i + 1; j < d; j++) {
            iv_t zir, zii, zjr, zji, dr, di, dr2, di2, d2;
            iv_init(&zir); iv_init(&zii); iv_init(&zjr); iv_init(&zji);
            iv_init(&dr); iv_init(&di); iv_init(&dr2); iv_init(&di2); iv_init(&d2);
            iv_set_bounds(&zir, z[i].re, z[i].re); iv_set_bounds(&zii, z[i].im, z[i].im);
            iv_set_bounds(&zjr, z[j].re, z[j].re); iv_set_bounds(&zji, z[j].im, z[j].im);
            iv_sub(&dr, &zir, &zjr); iv_sub(&di, &zii, &zji);
            iv_sqr(&dr2, &dr); iv_sqr(&di2, &di); iv_add(&d2, &dr2, &di2);
            mpfr_t dist_lo, rsum_hi;
            mpfr_init2(dist_lo, PREC_BITS); mpfr_init2(rsum_hi, PREC_BITS);
            mpfr_sqrt(dist_lo, d2.lo, MPFR_RNDD);
            mpfr_add(rsum_hi, R[i], R[j], MPFR_RNDU);
            if (mpfr_cmp(dist_lo, rsum_hi) <= 0) {
                fail("ROOT_OVERLAP", "Smith-Weierstrass root disks overlap");
            }
            mpfr_clear(dist_lo); mpfr_clear(rsum_hi);
            iv_clear(&zir); iv_clear(&zii); iv_clear(&zjr); iv_clear(&zji);
            iv_clear(&dr); iv_clear(&di); iv_clear(&dr2); iv_clear(&di2); iv_clear(&d2);
        }
    }

    /* Export certified root enclosures */
    for (int i = 0; i < d; i++) {
        iv_init(&out_roots[i].re);
        iv_init(&out_roots[i].im);
        mpfr_sub(out_roots[i].re.lo, z[i].re, R[i], MPFR_RNDD);
        mpfr_add(out_roots[i].re.hi, z[i].re, R[i], MPFR_RNDU);
        if (mpfr_zero_p(z[i].im)) {
            /* Disk is symmetric about real axis and disjoint from all other d-1 disks ->
               conjugate symmetry forces exact real root (im == 0)! */
            iv_set_si(&out_roots[i].im, 0);
            out_roots[i].is_real = 1;
        } else {
            mpfr_sub(out_roots[i].im.lo, z[i].im, R[i], MPFR_RNDD);
            mpfr_add(out_roots[i].im.hi, z[i].im, R[i], MPFR_RNDU);
            if (iv_contains_zero(&out_roots[i].im)) {
                fail("ROOT_IM_AMBIG", "Nonreal root disk touches real axis");
            }
            out_roots[i].is_real = 0;
        }
        mpfr_clear(R[i]);
        cpx_clear(&z[i]);
    }

    free(R); free(z);
    for (int k = 0; k <= d; k++) mpfr_clear(cf[k]);
    free(cf);
    cpx_clear(&val); cpx_clear(&der); cpx_clear(&w); cpx_clear(&sum);
    cpx_clear(&diff); cpx_clear(&inv); cpx_clear(&denom); cpx_clear(&tmp);
    mpfr_clear(max_step); mpfr_clear(step_abs); mpfr_clear(t1); mpfr_clear(t2);
}

/* =========================================================================
 * Exact Taylor-shift centered polynomial evaluation in MPFR intervals
 * Eliminates monomial wrapping for high-degree polynomials on narrow I=[c-r,c+r].
 * ========================================================================= */
static void eval_poly_centered_012_iv(const iv_t *c, const iv_t *r, const iv_t *c_iv, int deg,
                                      iv_t *qc, iv_t *qpc, iv_t *qI, iv_t *qpI, iv_t *qppI) {
    iv_t p[64];
    iv_t tmp, two;
    iv_init(&tmp); iv_init(&two);
    for (int k = 0; k <= deg; k++) {
        iv_init(&p[k]);
        iv_set(&p[k], &c_iv[k]);
    }
    /* Exact synthetic-division Taylor shift: Q(c + t) = sum_{k=0}^deg p[k] * t^k */
    for (int j = 0; j < deg; j++) {
        for (int k = deg - 1; k >= j; k--) {
            iv_mul(&tmp, c, &p[k + 1]);
            iv_add(&p[k], &p[k], &tmp);
        }
    }
    iv_set(qc, &p[0]);
    if (deg >= 1) iv_set(qpc, &p[1]); else iv_set_si(qpc, 0);
    iv_t qppc;
    iv_init(&qppc);
    if (deg >= 2) {
        iv_set_si(&two, 2);
        iv_mul(&qppc, &two, &p[2]);
    } else {
        iv_set_si(&qppc, 0);
    }

    /* Upper-bound centered radii d0, d1, d2 via directed-rounding MPFR_RNDU Horner in r->hi */
    mpfr_t d0, d1, d2, apk, a_lo, a_hi, prod;
    mpfr_init2(d0, PREC_BITS); mpfr_init2(d1, PREC_BITS); mpfr_init2(d2, PREC_BITS);
    mpfr_init2(apk, PREC_BITS); mpfr_init2(a_lo, PREC_BITS); mpfr_init2(a_hi, PREC_BITS);
    mpfr_init2(prod, PREC_BITS);
    mpfr_set_ui(d0, 0, MPFR_RNDU);
    mpfr_set_ui(d1, 0, MPFR_RNDU);
    mpfr_set_ui(d2, 0, MPFR_RNDU);

    for (int k = deg; k >= 1; k--) {
        mpfr_abs(a_lo, p[k].lo, MPFR_RNDU);
        mpfr_abs(a_hi, p[k].hi, MPFR_RNDU);
        mpfr_max(apk, a_lo, a_hi, MPFR_RNDU);

        mpfr_mul(d0, d0, r->hi, MPFR_RNDU);
        mpfr_add(d0, d0, apk, MPFR_RNDU);
        if (k >= 2) {
            mpfr_mul(d1, d1, r->hi, MPFR_RNDU);
            mpfr_mul_ui(prod, apk, (unsigned long)k, MPFR_RNDU);
            mpfr_add(d1, d1, prod, MPFR_RNDU);
        }
        if (k >= 3) {
            mpfr_mul(d2, d2, r->hi, MPFR_RNDU);
            mpfr_mul_ui(prod, apk, (unsigned long)k * (unsigned long)(k - 1), MPFR_RNDU);
            mpfr_add(d2, d2, prod, MPFR_RNDU);
        }
    }
    mpfr_mul(d0, d0, r->hi, MPFR_RNDU);
    mpfr_mul(d1, d1, r->hi, MPFR_RNDU);
    mpfr_mul(d2, d2, r->hi, MPFR_RNDU);

    mpfr_sub(qI->lo, qc->lo, d0, MPFR_RNDD);
    mpfr_add(qI->hi, qc->hi, d0, MPFR_RNDU);
    mpfr_sub(qpI->lo, qpc->lo, d1, MPFR_RNDD);
    mpfr_add(qpI->hi, qpc->hi, d1, MPFR_RNDU);
    mpfr_sub(qppI->lo, qppc.lo, d2, MPFR_RNDD);
    mpfr_add(qppI->hi, qppc.hi, d2, MPFR_RNDU);

    mpfr_clear(d0); mpfr_clear(d1); mpfr_clear(d2);
    mpfr_clear(apk); mpfr_clear(a_lo); mpfr_clear(a_hi); mpfr_clear(prod);
    iv_clear(&qppc); iv_clear(&tmp); iv_clear(&two);
    for (int k = 0; k <= deg; k++) iv_clear(&p[k]);
}

static void eval_taylor_012_iv(const iv_t *t, const iv_t *a, int order, iv_t *v, iv_t *d1, iv_t *d2) {
    iv_t tmp, two;
    iv_init(&tmp); iv_init(&two);
    iv_set_si(v, 0);
    iv_set_si(d1, 0);
    iv_set_si(d2, 0);
    for (int k = order; k >= 0; k--) {
        iv_mul(&tmp, d2, t);
        iv_add(d2, &tmp, d1);
        iv_mul(&tmp, d1, t);
        iv_add(d1, &tmp, v);
        iv_mul(&tmp, v, t);
        iv_add(v, &tmp, &a[k]);
    }
    iv_set_si(&two, 2);
    iv_mul(d2, d2, &two);
    iv_clear(&tmp); iv_clear(&two);
}

/* =========================================================================
 * Layer C Context and Recursive Subinterval Certification
 * ========================================================================= */
typedef struct {
    int n_polys;
    int *degs;
    iv_t **poly_c;
    iv_t *b_iv;
    iv_t *edges_iv;
    iv_t *slopes_iv;
    int *slope_sgn;
    iv_t *sj_iv;
    int *sj_sgn;
    iv_t c_blk;
    iv_t t_coeffs[TAYLOR_ORDER + 1];
    iv_t err0_iv, err1_iv, err2_iv;
    int has_cell_taylor;
    iv_t c_cell;
    iv_t ct_coeffs[CELL_TAYLOR_ORDER + 1];
    iv_t cerr0_iv, cerr1_iv, cerr2_iv;
    int c_L;
    int c_R;
    long total_leaves;
    int max_depth_seen;
    double min_cert_lb;
    double min_cert_x;
} layer_c_ctx_t;

static void certify_subinterval(layer_c_ctx_t *ctx, const iv_t *u, const iv_t *v, int cell_k, int depth) {
    if (depth > ctx->max_depth_seen) ctx->max_depth_seen = depth;

    iv_t half, two, c, r, I, t_c, t_I, width;
    iv_init(&half); iv_init(&two); iv_init(&c); iv_init(&r);
    iv_init(&I); iv_init(&t_c); iv_init(&t_I); iv_init(&width);
    iv_set_d(&half, 0.5);
    iv_set_si(&two, 2);

    iv_add(&c, u, v);
    iv_mul(&c, &c, &half);
    iv_sub(&width, v, u);
    iv_mul(&r, &width, &half);
    iv_union(&I, u, v);
    iv_sub(&t_c, &c, &ctx->c_blk);
    iv_sub(&t_I, &I, &ctx->c_blk);

    int certified = 0;
    double cert_lb_val = 0.0;

    {
        iv_t uf_c, ufp_c, ufpp_c_unused, uf_I_u, ufp_I_u, ufpp_I;
        iv_t g_c, gp_c, sec_a, sec_b;
        mpfr_t L_lb;
        iv_init(&uf_c); iv_init(&ufp_c); iv_init(&ufpp_c_unused);
        iv_init(&uf_I_u); iv_init(&ufp_I_u); iv_init(&ufpp_I);
        iv_init(&g_c); iv_init(&gp_c); iv_init(&sec_a); iv_init(&sec_b);
        mpfr_init2(L_lb, PREC_BITS);

        eval_taylor_012_iv(&t_c, ctx->t_coeffs, TAYLOR_ORDER, &uf_c, &ufp_c, &ufpp_c_unused);
        eval_taylor_012_iv(&t_I, ctx->t_coeffs, TAYLOR_ORDER, &uf_I_u, &ufp_I_u, &ufpp_I);

        iv_add(&g_c, &uf_c, &ctx->err0_iv);
        iv_add(&gp_c, &ufp_c, &ctx->err1_iv);
        iv_t L_tmp; iv_init(&L_tmp);
        iv_add(&L_tmp, &ufpp_I, &ctx->err2_iv);
        mpfr_set(L_lb, L_tmp.lo, MPFR_RNDD);

        if (ctx->has_cell_taylor) {
            iv_t tc2, tI2, cf_c, cfp_c, cfpp_I;
            iv_init(&tc2); iv_init(&tI2); iv_init(&cf_c); iv_init(&cfp_c); iv_init(&cfpp_I);
            iv_sub(&tc2, &c, &ctx->c_cell);
            iv_sub(&tI2, &I, &ctx->c_cell);
            eval_taylor_012_iv(&tc2, ctx->ct_coeffs, CELL_TAYLOR_ORDER, &cf_c, &cfp_c, &ufpp_c_unused);
            eval_taylor_012_iv(&tI2, ctx->ct_coeffs, CELL_TAYLOR_ORDER, &uf_I_u, &ufp_I_u, &cfpp_I);
            iv_add(&g_c, &g_c, &cf_c); iv_add(&g_c, &g_c, &ctx->cerr0_iv);
            iv_add(&gp_c, &gp_c, &cfp_c); iv_add(&gp_c, &gp_c, &ctx->cerr1_iv);
            iv_add(&L_tmp, &cfpp_I, &ctx->cerr2_iv);
            mpfr_add(L_lb, L_lb, L_tmp.lo, MPFR_RNDD);
            iv_clear(&tc2); iv_clear(&tI2); iv_clear(&cf_c); iv_clear(&cfp_c); iv_clear(&cfpp_I);
        }
        iv_clear(&L_tmp);

        iv_set_si(&sec_a, 0);
        iv_set_si(&sec_b, 0);
        int can_2nd = 1;

        /* Reusable temps for tight near-cell loop [c_L .. c_R - 1] */
        iv_t d0, d1, g0, g1, gp0, gp1, dg, dgp, term, num_r, den_r, ratio, lg, m_lg;
        iv_init(&d0); iv_init(&d1); iv_init(&g0); iv_init(&g1);
        iv_init(&gp0); iv_init(&gp1); iv_init(&dg); iv_init(&dgp);
        iv_init(&term); iv_init(&num_r); iv_init(&den_r);
        iv_init(&ratio); iv_init(&lg); iv_init(&m_lg);

        /* 1a. Exact Abel-summed near cells to the left: j in [c_L .. cell_k - 2] */
        for (int j = ctx->c_L; j <= cell_k - 2; j++) {
            int sgn = ctx->slope_sgn[j];
            if (sgn == 0) continue;
            iv_sub(&d0, &c, &ctx->edges_iv[j]);
            iv_sub(&d1, &c, &ctx->edges_iv[j + 1]);
            iv_G_real(&g0, &d0); iv_G_real(&g1, &d1);
            iv_sub(&dg, &g0, &g1);
            iv_mul(&term, &ctx->slopes_iv[j], &dg);
            iv_add(&g_c, &g_c, &term);

            iv_G_prime_real(&gp0, &d0); iv_G_prime_real(&gp1, &d1);
            iv_sub(&dgp, &gp0, &gp1);
            iv_mul(&term, &ctx->slopes_iv[j], &dgp);
            iv_add(&gp_c, &gp_c, &term);

            if (sgn > 0) {
                iv_sub(&num_r, v, &ctx->edges_iv[j]);
                iv_sub(&den_r, v, &ctx->edges_iv[j + 1]);
            } else {
                iv_sub(&num_r, u, &ctx->edges_iv[j]);
                iv_sub(&den_r, u, &ctx->edges_iv[j + 1]);
            }
            iv_div(&ratio, &num_r, &den_r);
            iv_log(&lg, &ratio);
            iv_mul(&m_lg, &ctx->slopes_iv[j], &lg);
            mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD);
        }

        /* 1b. Exact Abel-summed near cells to the right: j in [cell_k + 2 .. c_R - 1] */
        for (int j = cell_k + 2; j < ctx->c_R; j++) {
            int sgn = ctx->slope_sgn[j];
            if (sgn == 0) continue;
            iv_sub(&d0, &c, &ctx->edges_iv[j]);
            iv_sub(&d1, &c, &ctx->edges_iv[j + 1]);
            iv_G_real(&g0, &d0); iv_G_real(&g1, &d1);
            iv_sub(&dg, &g0, &g1);
            iv_mul(&term, &ctx->slopes_iv[j], &dg);
            iv_add(&g_c, &g_c, &term);

            iv_G_prime_real(&gp0, &d0); iv_G_prime_real(&gp1, &d1);
            iv_sub(&dgp, &gp0, &gp1);
            iv_mul(&term, &ctx->slopes_iv[j], &dgp);
            iv_add(&gp_c, &gp_c, &term);

            if (sgn > 0) {
                iv_sub(&num_r, &ctx->edges_iv[j], v);
                iv_sub(&den_r, &ctx->edges_iv[j + 1], v);
            } else {
                iv_sub(&num_r, &ctx->edges_iv[j], u);
                iv_sub(&den_r, &ctx->edges_iv[j + 1], u);
            }
            iv_div(&ratio, &num_r, &den_r);
            iv_log(&lg, &ratio);
            iv_mul(&m_lg, &ctx->slopes_iv[j], &lg);
            mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD);
        }

        /* 2. Adjacent leftover single-knot terms strictly outside [e_k, e_{k+1}] */
        if (cell_k - 1 >= ctx->c_L && ctx->slope_sgn[cell_k - 1] != 0) {
            int sgn = ctx->slope_sgn[cell_k - 1];
            const iv_t *ek = &ctx->edges_iv[cell_k - 1];
            const iv_t *mk = &ctx->slopes_iv[cell_k - 1];
            iv_sub(&d0, &c, ek);
            iv_G_real(&g0, &d0); iv_mul(&term, mk, &g0); iv_add(&g_c, &g_c, &term);
            iv_G_prime_real(&gp0, &d0); iv_mul(&term, mk, &gp0); iv_add(&gp_c, &gp_c, &term);
            if (sgn > 0) iv_sub(&d1, u, ek); else iv_sub(&d1, v, ek);
            iv_log(&lg, &d1); iv_mul(&m_lg, mk, &lg);
            mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD);
        }
        if (cell_k + 1 < ctx->c_R && ctx->slope_sgn[cell_k + 1] != 0) {
            int sgn = -ctx->slope_sgn[cell_k + 1];
            const iv_t *ek = &ctx->edges_iv[cell_k + 2];
            iv_t mk_neg; iv_init(&mk_neg);
            mpfr_neg(mk_neg.lo, ctx->slopes_iv[cell_k + 1].hi, MPFR_RNDD);
            mpfr_neg(mk_neg.hi, ctx->slopes_iv[cell_k + 1].lo, MPFR_RNDU);
            iv_sub(&d0, &c, ek);
            iv_G_real(&g0, &d0); iv_mul(&term, &mk_neg, &g0); iv_add(&g_c, &g_c, &term);
            iv_G_prime_real(&gp0, &d0); iv_mul(&term, &mk_neg, &gp0); iv_add(&gp_c, &gp_c, &term);
            if (sgn > 0) iv_sub(&d1, ek, v); else iv_sub(&d1, ek, u);
            iv_log(&lg, &d1); iv_mul(&m_lg, &mk_neg, &lg);
            mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD);
            iv_clear(&mk_neg);
        }

        /* 3. Two cell-endpoint knots cell_k and cell_k + 1 with exact slope jumps s_k, s_{k+1} */
        int end_idxs[2] = { cell_k, cell_k + 1 };
        for (int ei = 0; ei < 2 && can_2nd; ei++) {
            int idx = end_idxs[ei];
            int sgn = ctx->sj_sgn[idx];
            if (sgn == 0) continue;
            const iv_t *ea = &ctx->edges_iv[idx];
            const iv_t *sa = &ctx->sj_iv[idx];
            iv_t d_lo, d_hi; iv_init(&d_lo); iv_init(&d_hi);
            if (idx == cell_k) {
                iv_sub(&d_lo, u, ea);
                iv_sub(&d_hi, v, ea);
            } else {
                iv_sub(&d_lo, ea, v);
                iv_sub(&d_hi, ea, u);
            }
            if (sgn > 0 && mpfr_cmp_d(d_hi.hi, 1.0) <= 0) {
                iv_t du, dv, gu, gv, sum_g, diff_g, t_a, t_b;
                iv_init(&du); iv_init(&dv); iv_init(&gu); iv_init(&gv);
                iv_init(&sum_g); iv_init(&diff_g); iv_init(&t_a); iv_init(&t_b);
                iv_sub(&du, u, ea); iv_sub(&dv, v, ea);
                iv_G_real(&gu, &du); iv_G_real(&gv, &dv);
                iv_add(&sum_g, &gu, &gv);
                iv_mul(&t_a, &sum_g, &half); iv_mul(&t_a, &t_a, sa);
                iv_add(&sec_a, &sec_a, &t_a);
                iv_sub(&diff_g, &gv, &gu);
                iv_div(&t_b, &diff_g, &width); iv_mul(&t_b, &t_b, sa);
                iv_add(&sec_b, &sec_b, &t_b);
                iv_clear(&du); iv_clear(&dv); iv_clear(&gu); iv_clear(&gv);
                iv_clear(&sum_g); iv_clear(&diff_g); iv_clear(&t_a); iv_clear(&t_b);
            } else {
                iv_sub(&d0, &c, ea);
                iv_G_real(&g0, &d0); iv_mul(&term, sa, &g0); iv_add(&g_c, &g_c, &term);
                iv_G_prime_real(&gp0, &d0); iv_mul(&term, sa, &gp0); iv_add(&gp_c, &gp_c, &term);
                if (sgn < 0) {
                    if (mpfr_sgn(d_hi.lo) <= 0) can_2nd = 0;
                    else { iv_log(&lg, &d_hi); iv_mul(&m_lg, sa, &lg); mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD); }
                } else {
                    if (mpfr_sgn(d_lo.lo) <= 0) can_2nd = 0;
                    else { iv_log(&lg, &d_lo); iv_mul(&m_lg, sa, &lg); mpfr_add(L_lb, L_lb, m_lg.lo, MPFR_RNDD); }
                }
            }
            iv_clear(&d_lo); iv_clear(&d_hi);
        }

        iv_clear(&d0); iv_clear(&d1); iv_clear(&g0); iv_clear(&g1);
        iv_clear(&gp0); iv_clear(&gp1); iv_clear(&dg); iv_clear(&dgp);
        iv_clear(&term); iv_clear(&num_r); iv_clear(&den_r);
        iv_clear(&ratio); iv_clear(&lg); iv_clear(&m_lg);

        int has_root_in_I = 0;
        if (can_2nd) {
            iv_t qc, qpc, qI, qpI, qppI, aqc, lg, term, qpc_qc, qp2, qqpp, num, den, d2t, maxq_pt;
            iv_init(&qc); iv_init(&qpc); iv_init(&qI); iv_init(&qpI); iv_init(&qppI);
            iv_init(&aqc); iv_init(&lg); iv_init(&term); iv_init(&qpc_qc);
            iv_init(&qp2); iv_init(&qqpp); iv_init(&num); iv_init(&den); iv_init(&d2t);
            iv_init(&maxq_pt);

            for (int j = 0; j < ctx->n_polys; j++) {
                eval_poly_centered_012_iv(&c, &r, ctx->poly_c[j], ctx->degs[j], &qc, &qpc, &qI, &qpI, &qppI);
                if (iv_contains_zero(&qI) || iv_contains_zero(&qc)) {
                    has_root_in_I = 1;
                    /* Exact constant lower bound -b_j*log(max|Q_j(I)|) */
                    iv_abs(&aqc, &qI);
                    if (mpfr_sgn(aqc.hi) <= 0) {
                        can_2nd = 0;
                    } else {
                        iv_set_bounds(&maxq_pt, aqc.hi, aqc.hi);
                        iv_log(&lg, &maxq_pt);
                        iv_mul(&term, &ctx->b_iv[j], &lg);
                        iv_sub(&sec_a, &sec_a, &term);
                    }
                } else {
                    iv_abs(&aqc, &qc);
                    iv_log(&lg, &aqc);
                    iv_mul(&term, &ctx->b_iv[j], &lg);
                    iv_sub(&g_c, &g_c, &term);

                    iv_div(&qpc_qc, &qpc, &qc);
                    iv_mul(&term, &ctx->b_iv[j], &qpc_qc);
                    iv_sub(&gp_c, &gp_c, &term);

                    iv_sqr(&qp2, &qpI);
                    iv_mul(&qqpp, &qppI, &qI);
                    iv_sub(&num, &qp2, &qqpp);
                    iv_sqr(&den, &qI);
                    iv_div(&d2t, &num, &den);
                    iv_mul(&d2t, &d2t, &ctx->b_iv[j]);
                    mpfr_add(L_lb, L_lb, d2t.lo, MPFR_RNDD);
                }
                if (!can_2nd) break;
            }

            iv_clear(&qc); iv_clear(&qpc); iv_clear(&qI); iv_clear(&qpI); iv_clear(&qppI);
            iv_clear(&aqc); iv_clear(&lg); iv_clear(&term); iv_clear(&qpc_qc);
            iv_clear(&qp2); iv_clear(&qqpp); iv_clear(&num); iv_clear(&den); iv_clear(&d2t);
            iv_clear(&maxq_pt);
        }

        if (can_2nd) {
            iv_t A0, A1, L_iv, r2, quad_t, A1r, end_L, end_R;
            iv_init(&A0); iv_init(&A1); iv_init(&L_iv); iv_init(&r2);
            iv_init(&quad_t); iv_init(&A1r); iv_init(&end_L); iv_init(&end_R);

            iv_add(&A0, &g_c, &sec_a);
            iv_add(&A1, &gp_c, &sec_b);
            iv_set_bounds(&L_iv, L_lb, L_lb);

            iv_sqr(&r2, &r);
            iv_mul(&quad_t, &half, &L_iv);
            iv_mul(&quad_t, &quad_t, &r2);
            iv_mul(&A1r, &A1, &r);

            iv_sub(&end_L, &A0, &A1r); iv_add(&end_L, &end_L, &quad_t);
            iv_add(&end_R, &A0, &A1r); iv_add(&end_R, &end_R, &quad_t);

            mpfr_t cert_lb;
            mpfr_init2(cert_lb, PREC_BITS);
            mpfr_min(cert_lb, end_L.lo, end_R.lo, MPFR_RNDD);

            if (mpfr_sgn(L_lb) > 0) {
                iv_t abs_A1, Lr;
                iv_init(&abs_A1); iv_init(&Lr);
                iv_abs(&abs_A1, &A1);
                iv_mul(&Lr, &L_iv, &r);
                if (mpfr_cmp(abs_A1.lo, Lr.hi) <= 0) {
                    iv_t A1_2, twoL, quot, vtx;
                    iv_init(&A1_2); iv_init(&twoL); iv_init(&quot); iv_init(&vtx);
                    iv_sqr(&A1_2, &A1);
                    iv_mul(&twoL, &two, &L_iv);
                    iv_div(&quot, &A1_2, &twoL);
                    iv_sub(&vtx, &A0, &quot);
                    mpfr_min(cert_lb, cert_lb, vtx.lo, MPFR_RNDD);
                    iv_clear(&A1_2); iv_clear(&twoL); iv_clear(&quot); iv_clear(&vtx);
                }
                iv_clear(&abs_A1); iv_clear(&Lr);
            }

            if (mpfr_sgn(cert_lb) > 0) {
                certified = 1;
                cert_lb_val = mpfr_get_d(cert_lb, MPFR_RNDD);
            } else if (!has_root_in_I && depth >= 2 && mpfr_sgn(A0.hi) <= 0) {
                /* Check exact midpoint f(c) <= 0 counterexample (when no Q_j vanishes on I) */
                /* Note: sec_a <= exact endpoint contribution, so evaluate exact f(c) only when A0.hi <= 0 */
                iv_t fc_ex; iv_init(&fc_ex); iv_set(&fc_ex, &g_c);
                int eidxs[2] = { cell_k, cell_k + 1 };
                for (int ei = 0; ei < 2; ei++) {
                    int idx = eidxs[ei];
                    if (ctx->sj_sgn[idx] > 0) {
                        iv_t d_hi_chk; iv_init(&d_hi_chk);
                        if (idx == cell_k) iv_sub(&d_hi_chk, v, &ctx->edges_iv[idx]);
                        else iv_sub(&d_hi_chk, &ctx->edges_iv[idx], u);
                        if (mpfr_cmp_d(d_hi_chk.hi, 1.0) <= 0) {
                            iv_t dc_e, gc_e, te; iv_init(&dc_e); iv_init(&gc_e); iv_init(&te);
                            iv_sub(&dc_e, &c, &ctx->edges_iv[idx]);
                            iv_G_real(&gc_e, &dc_e);
                            iv_mul(&te, &ctx->sj_iv[idx], &gc_e);
                            iv_add(&fc_ex, &fc_ex, &te);
                            iv_clear(&dc_e); iv_clear(&gc_e); iv_clear(&te);
                        }
                        iv_clear(&d_hi_chk);
                    }
                }
                if (mpfr_sgn(fc_ex.hi) <= 0) {
                    char buf[256];
                    snprintf(buf, sizeof(buf),
                             "Rigorous counterexample f(%.12f) <= %.6e <= 0 in cell %d",
                             mpfr_get_d(c.lo, MPFR_RNDN), mpfr_get_d(fc_ex.hi, MPFR_RNDU), cell_k);
                    fail("SUPPORT_POS_FAIL", buf);
                }
                iv_clear(&fc_ex);
            }

            mpfr_clear(cert_lb);
            iv_clear(&A0); iv_clear(&A1); iv_clear(&L_iv); iv_clear(&r2);
            iv_clear(&quad_t); iv_clear(&A1r); iv_clear(&end_L); iv_clear(&end_R);
        }

        iv_clear(&uf_c); iv_clear(&ufp_c); iv_clear(&ufpp_c_unused);
        iv_clear(&uf_I_u); iv_clear(&ufp_I_u); iv_clear(&ufpp_I);
        iv_clear(&g_c); iv_clear(&gp_c); iv_clear(&sec_a); iv_clear(&sec_b);
        mpfr_clear(L_lb);
    }

    if (certified) {
        ctx->total_leaves++;
        if (ctx->total_leaves == 1 || cert_lb_val < ctx->min_cert_lb) {
            ctx->min_cert_lb = cert_lb_val;
            ctx->min_cert_x = mpfr_get_d(c.lo, MPFR_RNDN);
        }
    } else {
        if (depth >= MAX_DEPTH) {
            char buf[256];
            snprintf(buf, sizeof(buf),
                     "Failed to certify f(x) > 0 on cell %d [%.12f, %.12f] at max_depth=%d",
                     cell_k, mpfr_get_d(u->lo, MPFR_RNDN), mpfr_get_d(v->hi, MPFR_RNDN), MAX_DEPTH);
            fail("SUPPORT_POS_FAIL", buf);
        }
        /* Split at exact midpoint (point interval [mid, mid] using exact midpoint of u.lo, v.hi) */
        iv_t mid;
        iv_init(&mid);
        mpfr_t mpt;
        mpfr_init2(mpt, PREC_BITS);
        mpfr_add(mpt, u->lo, v->hi, MPFR_RNDN);
        mpfr_div_ui(mpt, mpt, 2, MPFR_RNDN);
        iv_set_bounds(&mid, mpt, mpt);
        mpfr_clear(mpt);
        certify_subinterval(ctx, u, &mid, cell_k, depth + 1);
        certify_subinterval(ctx, &mid, v, cell_k, depth + 1);
        iv_clear(&mid);
    }

    iv_clear(&half); iv_clear(&two); iv_clear(&c); iv_clear(&r);
    iv_clear(&I); iv_clear(&t_c); iv_clear(&t_I); iv_clear(&width);
}

/* =========================================================================
 * Main Verification Pipeline
 * ========================================================================= */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <cert.json> [--beat <p/q>]\n", argv[0]);
        return 2;
    }
    const char *cert_path = argv[1];
    const char *beat_str = NULL;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--beat") == 0 && i + 1 < argc) {
            beat_str = argv[++i];
        }
    }

    init_scratch();
    struct timespec ts0, ts1, ts2, ts3;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    cert_t cert;
    load_cert(cert_path, &cert);

    /* ---------------- Layer A: Exact GMP Checks ---------------- */
    if (cert.n_edges != cert.n_dens || cert.n_edges < 3) {
        fail("GRID_LEN", "Invalid edges / node_densities length");
    }
    if (cert.n_polys != cert.n_b || cert.n_polys < 1) {
        fail("AUX_LEN", "Invalid A / b length");
    }
    int n = cert.n_edges;
    int K = cert.n_polys;

    if (mpq_sgn(cert.edges[0]) <= 0) fail("GRID_NONPOS", "edges[0] <= 0");
    for (int i = 0; i < n - 1; i++) {
        if (mpq_cmp(cert.edges[i + 1], cert.edges[i]) <= 0) {
            fail("GRID_ORDER", "edges not strictly increasing");
        }
    }
    if (mpq_sgn(cert.dens[0]) != 0 || mpq_sgn(cert.dens[n - 1]) != 0) {
        fail("DENS_BOUNDARY", "Boundary densities must be zero");
    }
    int has_pos = 0;
    for (int i = 0; i < n; i++) {
        int s = mpq_sgn(cert.dens[i]);
        if (s < 0) fail("DENS_NEG", "Negative nodal density");
        if (s > 0) has_pos = 1;
    }
    if (!has_pos) fail("MASS_ZERO", "All nodal densities are zero");

    /* Exact mass m and first moment T */
    mpq_t m, T, hi, rsum, term, t1, t2, two_q, six_q;
    mpq_init(m); mpq_init(T); mpq_init(hi); mpq_init(rsum);
    mpq_init(term); mpq_init(t1); mpq_init(t2);
    mpq_init(two_q); mpq_init(six_q);
    mpq_set_ui(two_q, 2, 1);
    mpq_set_ui(six_q, 6, 1);

    for (int i = 0; i < n - 1; i++) {
        mpq_sub(hi, cert.edges[i + 1], cert.edges[i]);
        mpq_add(rsum, cert.dens[i], cert.dens[i + 1]);
        mpq_mul(term, hi, rsum);
        mpq_div(term, term, two_q);
        mpq_add(m, m, term);

        /* T += hi * ((2*a + c)*rL + (a + 2*c)*rR) / 6 */
        mpq_mul(t1, two_q, cert.edges[i]);
        mpq_add(t1, t1, cert.edges[i + 1]);
        mpq_mul(t1, t1, cert.dens[i]);

        mpq_mul(t2, two_q, cert.edges[i + 1]);
        mpq_add(t2, t2, cert.edges[i]);
        mpq_mul(t2, t2, cert.dens[i + 1]);

        mpq_add(term, t1, t2);
        mpq_mul(term, term, hi);
        mpq_div(term, term, six_q);
        mpq_add(T, T, term);
    }

    if (mpq_sgn(m) <= 0) fail("MASS_ZERO", "Total mass m <= 0");
    mpq_t actual_bound;
    mpq_init(actual_bound);
    mpq_div(actual_bound, T, m);
    if (!mpq_equal(actual_bound, cert.bound)) {
        fail("BOUND_MISMATCH", "Declared bound != exact T/m");
    }

    /* Validate polynomials and degree sum */
    mpq_t deg_sum;
    mpq_init(deg_sum);
    for (int j = 0; j < K; j++) {
        poly_t *Q = &cert.polys[j];
        if (Q->deg < 1) fail("POLY_DEG", "Polynomial degree < 1");
        if (mpz_sgn(Q->c[Q->deg]) <= 0) fail("POLY_LC", "Polynomial leading coeff <= 0");
        mpz_t g;
        mpz_init(g);
        mpz_set_ui(g, 0);
        for (int k = 0; k <= Q->deg; k++) mpz_gcd(g, g, Q->c[k]);
        if (mpz_cmp_ui(g, 1) != 0) fail("POLY_PRIMITIVE", "Polynomial is not primitive");
        mpz_clear(g);

        /* Distinctness */
        for (int i = 0; i < j; i++) {
            if (cert.polys[i].deg == Q->deg) {
                int same = 1;
                for (int k = 0; k <= Q->deg; k++) {
                    if (mpz_cmp(cert.polys[i].c[k], Q->c[k]) != 0) { same = 0; break; }
                }
                if (same) fail("POLY_DUPLICATE", "Duplicate auxiliary polynomial");
            }
        }

        /* Exact irreducibility over Z[x] */
        if (!prove_irreducible_z(Q)) {
            fail("POLY_REDUCIBLE", "Polynomial failed exact irreducibility proof over Z[x]");
        }

        if (mpq_sgn(cert.b[j]) <= 0) fail("WEIGHT_NONPOS", "Auxiliary weight b_j <= 0");
        mpq_t dq, bq;
        mpq_init(dq); mpq_init(bq);
        mpq_set_ui(dq, (unsigned long)Q->deg, 1);
        mpq_mul(bq, cert.b[j], dq);
        mpq_add(deg_sum, deg_sum, bq);
        mpq_clear(dq); mpq_clear(bq);
    }
    if (mpq_cmp(deg_sum, m) >= 0) fail("DEG_SUM", "sum b_j deg(Q_j) >= m");

    /* Exact slope jumps s_0..s_{n-1} */
    mpq_t *slopes = (mpq_t *)malloc((size_t)(n - 1) * sizeof(mpq_t));
    for (int i = 0; i < n - 1; i++) {
        mpq_init(slopes[i]);
        mpq_sub(t1, cert.dens[i + 1], cert.dens[i]);
        mpq_sub(t2, cert.edges[i + 1], cert.edges[i]);
        mpq_div(slopes[i], t1, t2);
    }
    mpq_t *sj = (mpq_t *)malloc((size_t)n * sizeof(mpq_t));
    for (int i = 0; i < n; i++) mpq_init(sj[i]);
    mpq_set(sj[0], slopes[0]);
    for (int i = 1; i < n - 1; i++) mpq_sub(sj[i], slopes[i], slopes[i - 1]);
    mpq_neg(sj[n - 1], slopes[n - 2]);

    /* Verify exact moment identities sum s_i = 0, sum s_i e_i = 0, sum s_i e_i^2 = 2m */
    mpq_t s0, s1, s2, e2, two_m;
    mpq_init(s0); mpq_init(s1); mpq_init(s2); mpq_init(e2); mpq_init(two_m);
    for (int i = 0; i < n; i++) {
        mpq_add(s0, s0, sj[i]);
        mpq_mul(t1, sj[i], cert.edges[i]);
        mpq_add(s1, s1, t1);
        mpq_mul(e2, cert.edges[i], cert.edges[i]);
        mpq_mul(t1, sj[i], e2);
        mpq_add(s2, s2, t1);
    }
    mpq_mul(two_m, two_q, m);
    if (mpq_sgn(s0) != 0 || mpq_sgn(s1) != 0 || !mpq_equal(s2, two_m)) {
        fail("SLOPE_JUMP_IDENTITY", "Slope jump exact moment identity failed");
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double tA = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    mpq_t deg_ratio; mpq_init(deg_ratio); mpq_div(deg_ratio, deg_sum, m);
    printf("Layer A (exact GMP rational + mod-p irreducibility): PASS in %.2fs\n", tA);
    printf("  Knots=%d, Aux polys=%d, sum b*deg/m = %.10f < 1\n", n, K, mpq_get_d(deg_ratio));
    gmp_printf("  Exact bound T/m = %Qd\n", actual_bound);
    printf("                  = %.16f\n", mpq_get_d(actual_bound));
    fflush(stdout);

    /* ---------------- Layer B: 256-bit MPFR Auxiliary Log-Integrals ---------------- */
    iv_t *edges_iv = (iv_t *)malloc((size_t)n * sizeof(iv_t));
    iv_t *sj_iv = (iv_t *)malloc((size_t)n * sizeof(iv_t));
    int *nz_idx = (int *)malloc((size_t)n * sizeof(int));
    int n_nz = 0;
    for (int i = 0; i < n; i++) {
        iv_init(&edges_iv[i]); iv_set_mpq(&edges_iv[i], cert.edges[i]);
        iv_init(&sj_iv[i]); iv_set_mpq(&sj_iv[i], sj[i]);
        if (mpq_sgn(sj[i]) != 0) nz_idx[n_nz++] = i;
    }
    iv_t m_iv; iv_init(&m_iv); iv_set_mpq(&m_iv, m);

    double min_int_lo = 1e300;
    int min_int_j = -1;

    for (int j = 0; j < K; j++) {
        poly_t *Q = &cert.polys[j];
        int d = Q->deg;
        cert_root_t *roots = (cert_root_t *)malloc((size_t)d * sizeof(cert_root_t));
        certify_poly_roots(Q, roots);

        iv_t total, lc_iv, lg_lc, term, dx, abs_im, g_val, prod;
        iv_init(&total); iv_init(&lc_iv); iv_init(&lg_lc); iv_init(&term);
        iv_init(&dx); iv_init(&abs_im); iv_init(&g_val); iv_init(&prod);

        if (mpz_cmp_ui(Q->c[d], 1) > 0) {
            iv_set_mpz(&lc_iv, Q->c[d]);
            iv_log(&lg_lc, &lc_iv);
            iv_mul(&total, &m_iv, &lg_lc);
        } else {
            iv_set_si(&total, 0);
        }

        for (int r = 0; r < d; r++) {
            iv_t acc; iv_init(&acc); iv_set_si(&acc, 0);
            if (roots[r].is_real) {
                for (int k = 0; k < n_nz; k++) {
                    int idx = nz_idx[k];
                    iv_sub(&dx, &roots[r].re, &edges_iv[idx]);
                    iv_G_real(&g_val, &dx);
                    iv_mul(&prod, &sj_iv[idx], &g_val);
                    iv_add(&acc, &acc, &prod);
                }
            } else {
                iv_abs(&abs_im, &roots[r].im);
                for (int k = 0; k < n_nz; k++) {
                    int idx = nz_idx[k];
                    iv_sub(&dx, &roots[r].re, &edges_iv[idx]);
                    iv_G_complex_pos_y(&g_val, &dx, &abs_im);
                    iv_mul(&prod, &sj_iv[idx], &g_val);
                    iv_add(&acc, &acc, &prod);
                }
            }
            iv_add(&total, &total, &acc);
            iv_clear(&acc);
            iv_clear(&roots[r].re);
            iv_clear(&roots[r].im);
        }
        free(roots);

        if (mpfr_sgn(total.lo) <= 0) {
            char buf[256];
            snprintf(buf, sizeof(buf), "A[%d] (deg %d) failed int log|Q_j| dmu > 0: [%.6e, %.6e]",
                     j, d, mpfr_get_d(total.lo, MPFR_RNDD), mpfr_get_d(total.hi, MPFR_RNDU));
            fail("INT_LOG_NONPOS", buf);
        }
        double lo_d = mpfr_get_d(total.lo, MPFR_RNDD);
        if (lo_d < min_int_lo) { min_int_lo = lo_d; min_int_j = j; }

        iv_clear(&total); iv_clear(&lc_iv); iv_clear(&lg_lc); iv_clear(&term);
        iv_clear(&dx); iv_clear(&abs_im); iv_clear(&g_val); iv_clear(&prod);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts2);
    double tB = (ts2.tv_sec - ts1.tv_sec) + 1e-9 * (ts2.tv_nsec - ts1.tv_nsec);
    printf("Layer B (256-bit MPFR certified roots + aux log-integrals): PASS in %.2fs\n", tB);
    printf("  min_j int log|Q_j| dmu >= %.6e > 0 (at j=%d)\n", min_int_lo, min_int_j);
    fflush(stdout);

    /* ---------------- Layer C: 256-bit MPFR Support Positivity ---------------- */
    int *active_cells = (int *)malloc((size_t)(n - 1) * sizeof(int));
    int n_active = 0;
    for (int k = 0; k < n - 1; k++) {
        if (mpq_sgn(cert.dens[k]) > 0 || mpq_sgn(cert.dens[k + 1]) > 0) {
            active_cells[n_active++] = k;
        }
    }
    if (n_active == 0) fail("NO_SUPPORT", "No active support cells");

    double *edges_d = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) edges_d[i] = mpq_get_d(cert.edges[i]);

    /* Group active cells into contiguous macro-blocks of <= 80 cells and width <= 0.02 */
    int *blk_start = (int *)malloc((size_t)n_active * sizeof(int));
    int *blk_end = (int *)malloc((size_t)n_active * sizeof(int));
    int n_blocks = 0;
    int bi = 0;
    while (bi < n_active) {
        int b0 = bi;
        double x0 = edges_d[active_cells[b0]];
        while (bi + 1 < n_active && active_cells[bi + 1] == active_cells[bi] + 1
               && (bi + 1 - b0) < 80
               && (edges_d[active_cells[bi + 1] + 1] - x0) <= 0.02) {
            bi++;
        }
        blk_start[n_blocks] = b0;
        blk_end[n_blocks] = bi;
        n_blocks++;
        bi++;
    }

    int n_cells = n - 1;
    iv_t *slopes_iv = (iv_t *)malloc((size_t)n_cells * sizeof(iv_t));
    int *slope_sgn = (int *)malloc((size_t)n_cells * sizeof(int));
    for (int j = 0; j < n_cells; j++) {
        iv_init(&slopes_iv[j]);
        iv_set_mpq(&slopes_iv[j], slopes[j]);
        slope_sgn[j] = mpq_sgn(slopes[j]);
    }
    int *sj_sgn = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) sj_sgn[i] = mpq_sgn(sj[i]);

    layer_c_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_polys = K;
    ctx.degs = (int *)malloc((size_t)K * sizeof(int));
    ctx.poly_c = (iv_t **)malloc((size_t)K * sizeof(iv_t *));
    ctx.b_iv = (iv_t *)malloc((size_t)K * sizeof(iv_t));
    for (int j = 0; j < K; j++) {
        ctx.degs[j] = cert.polys[j].deg;
        ctx.poly_c[j] = (iv_t *)malloc((size_t)(ctx.degs[j] + 1) * sizeof(iv_t));
        for (int k = 0; k <= ctx.degs[j]; k++) {
            iv_init(&ctx.poly_c[j][k]);
            iv_set_mpz(&ctx.poly_c[j][k], cert.polys[j].c[k]);
        }
        iv_init(&ctx.b_iv[j]);
        iv_set_mpq(&ctx.b_iv[j], cert.b[j]);
    }
    ctx.edges_iv = edges_iv;
    ctx.slopes_iv = slopes_iv;
    ctx.slope_sgn = slope_sgn;
    ctx.sj_iv = sj_iv;
    ctx.sj_sgn = sj_sgn;
    iv_init(&ctx.c_blk);
    for (int k = 0; k <= TAYLOR_ORDER; k++) iv_init(&ctx.t_coeffs[k]);
    iv_init(&ctx.err0_iv); iv_init(&ctx.err1_iv); iv_init(&ctx.err2_iv);
    iv_init(&ctx.c_cell);
    for (int k = 0; k <= CELL_TAYLOR_ORDER; k++) iv_init(&ctx.ct_coeffs[k]);
    iv_init(&ctx.cerr0_iv); iv_init(&ctx.cerr1_iv); iv_init(&ctx.cerr2_iv);

    /* Precompute Taylor coefficient factors (-1)^(k-3) / (k*(k-1)*(k-2)) */
    iv_t coeff_k[TAYLOR_ORDER + 1];
    for (int k = 0; k <= TAYLOR_ORDER; k++) {
        iv_init(&coeff_k[k]);
        if (k >= 3) {
            mpq_t qk; mpq_init(qk);
            long num = ((k - 3) % 2 == 0) ? 1L : -1L;
            unsigned long den = (unsigned long)k * (unsigned long)(k - 1) * (unsigned long)(k - 2);
            mpq_set_si(qk, num, den);
            mpq_canonicalize(qk);
            iv_set_mpq(&coeff_k[k], qk);
            mpq_clear(qk);
        } else {
            iv_set_si(&coeff_k[k], 0);
        }
    }

    iv_t half, one, c15;
    iv_init(&half); iv_init(&one); iv_init(&c15);
    iv_set_d(&half, 0.5); iv_set_si(&one, 1); iv_set_d(&c15, 1.5);

    /* Helper list for far-field (knot_idx, weight_iv) pairs per block */
    int *far_idx_buf = (int *)malloc((size_t)(n + 2) * sizeof(int));
    iv_t *far_w_buf = (iv_t *)malloc((size_t)(n + 2) * sizeof(iv_t));
    for (int i = 0; i < n + 2; i++) iv_init(&far_w_buf[i]);

    for (int b = 0; b < n_blocks; b++) {
        int k0 = active_cells[blk_start[b]];
        int k1 = active_cells[blk_end[b]];
        iv_t R_blk, tmp;
        iv_init(&R_blk); iv_init(&tmp);
        iv_add(&tmp, &edges_iv[k0], &edges_iv[k1 + 1]);
        iv_mul(&ctx.c_blk, &tmp, &half);
        iv_sub(&tmp, &edges_iv[k1 + 1], &edges_iv[k0]);
        iv_mul(&R_blk, &tmp, &half);

        double c_d = 0.5 * (edges_d[k0] + edges_d[k1 + 1]);
        double R_d = 0.5 * (edges_d[k1 + 1] - edges_d[k0]);
        double far_thresh = (4.0 * R_d > 1e-6) ? (4.0 * R_d) : 1e-6;

        int j_L = (k0 > 0) ? (k0 - 1) : 0;
        while (j_L > 0 && fabs(edges_d[j_L] - c_d) <= far_thresh) j_L--;
        int j_R = (k1 + 2 < n_cells) ? (k1 + 2) : n_cells;
        while (j_R < n_cells && fabs(edges_d[j_R] - c_d) <= far_thresh) j_R++;

        /* Assemble far-field (idx, weight) list matching exact Abel split */
        int n_far = 0;
        if (j_L > 0) {
            for (int i = 0; i < j_L; i++) {
                if (sj_sgn[i] != 0) {
                    far_idx_buf[n_far] = i;
                    iv_set(&far_w_buf[n_far], &sj_iv[i]);
                    n_far++;
                }
            }
            if (slope_sgn[j_L - 1] != 0) {
                far_idx_buf[n_far] = j_L;
                mpfr_neg(far_w_buf[n_far].lo, slopes_iv[j_L - 1].hi, MPFR_RNDD);
                mpfr_neg(far_w_buf[n_far].hi, slopes_iv[j_L - 1].lo, MPFR_RNDU);
                n_far++;
            }
        }
        if (j_R < n_cells) {
            if (slope_sgn[j_R] != 0) {
                far_idx_buf[n_far] = j_R;
                iv_set(&far_w_buf[n_far], &slopes_iv[j_R]);
                n_far++;
            }
            for (int i = j_R + 1; i < n; i++) {
                if (sj_sgn[i] != 0) {
                    far_idx_buf[n_far] = i;
                    iv_set(&far_w_buf[n_far], &sj_iv[i]);
                    n_far++;
                }
            }
        }

        for (int k = 0; k <= TAYLOR_ORDER; k++) iv_set_si(&ctx.t_coeffs[k], 0);
        mpfr_t err0_hi, err1_hi, err2_hi, R_hi, R_p1, R_p, R_pm1;
        mpfr_init2(err0_hi, PREC_BITS); mpfr_init2(err1_hi, PREC_BITS); mpfr_init2(err2_hi, PREC_BITS);
        mpfr_init2(R_hi, PREC_BITS); mpfr_init2(R_p1, PREC_BITS); mpfr_init2(R_p, PREC_BITS); mpfr_init2(R_pm1, PREC_BITS);
        mpfr_set_ui(err0_hi, 0, MPFR_RNDU);
        mpfr_set_ui(err1_hi, 0, MPFR_RNDU);
        mpfr_set_ui(err2_hi, 0, MPFR_RNDU);
        mpfr_set(R_hi, R_blk.hi, MPFR_RNDU);
        mpfr_pow_ui(R_p1, R_hi, TAYLOR_ORDER + 1, MPFR_RNDU);
        mpfr_pow_ui(R_p, R_hi, TAYLOR_ORDER, MPFR_RNDU);
        mpfr_pow_ui(R_pm1, R_hi, TAYLOR_ORDER - 1, MPFR_RNDU);

        iv_t u0, au0, lg, u02, t0, t1, t2, inv_u, p_pow, term, asj, ap;
        iv_init(&u0); iv_init(&au0); iv_init(&lg); iv_init(&u02);
        iv_init(&t0); iv_init(&t1); iv_init(&t2); iv_init(&inv_u);
        iv_init(&p_pow); iv_init(&term); iv_init(&asj); iv_init(&ap);
        mpfr_t q_hi, omq_lo, base_hi, rem;
        mpfr_init2(q_hi, PREC_BITS); mpfr_init2(omq_lo, PREC_BITS);
        mpfr_init2(base_hi, PREC_BITS); mpfr_init2(rem, PREC_BITS);

        for (int fi = 0; fi < n_far; fi++) {
            int idx = far_idx_buf[fi];
            const iv_t *w_iv = &far_w_buf[fi];

            iv_sub(&u0, &ctx.c_blk, &edges_iv[idx]);
            iv_abs(&au0, &u0);
            iv_log(&lg, &au0);

            iv_sqr(&u02, &u0);
            iv_sub(&t0, &lg, &c15);
            iv_mul(&t0, &t0, &u02);
            iv_mul(&t0, &t0, &half);
            iv_mul(&t0, &t0, w_iv);
            iv_add(&ctx.t_coeffs[0], &ctx.t_coeffs[0], &t0);

            iv_sub(&t1, &lg, &one);
            iv_mul(&t1, &t1, &u0);
            iv_mul(&t1, &t1, w_iv);
            iv_add(&ctx.t_coeffs[1], &ctx.t_coeffs[1], &t1);

            iv_mul(&t2, &lg, &half);
            iv_mul(&t2, &t2, w_iv);
            iv_add(&ctx.t_coeffs[2], &ctx.t_coeffs[2], &t2);

            iv_div(&inv_u, &one, &u0);
            iv_set(&p_pow, &inv_u);
            for (int k = 3; k <= TAYLOR_ORDER; k++) {
                iv_mul(&term, &coeff_k[k], &p_pow);
                iv_mul(&term, &term, w_iv);
                iv_add(&ctx.t_coeffs[k], &ctx.t_coeffs[k], &term);
                iv_mul(&p_pow, &p_pow, &inv_u);
            }

            iv_abs(&asj, w_iv);
            iv_abs(&ap, &p_pow);
            mpfr_div(q_hi, R_hi, au0.lo, MPFR_RNDU);
            mpfr_ui_sub(omq_lo, 1, q_hi, MPFR_RNDD);
            if (mpfr_sgn(omq_lo) <= 0) fail("TAYLOR_CONVERGENCE", "Far-field ratio >= 1");
            mpfr_mul(base_hi, asj.hi, ap.hi, MPFR_RNDU);
            mpfr_div(base_hi, base_hi, omq_lo, MPFR_RNDU);

            mpfr_mul(rem, base_hi, R_p1, MPFR_RNDU);
            mpfr_div_ui(rem, rem, (unsigned long)(TAYLOR_ORDER + 1) * TAYLOR_ORDER * (TAYLOR_ORDER - 1), MPFR_RNDU);
            mpfr_add(err0_hi, err0_hi, rem, MPFR_RNDU);

            mpfr_mul(rem, base_hi, R_p, MPFR_RNDU);
            mpfr_div_ui(rem, rem, (unsigned long)TAYLOR_ORDER * (TAYLOR_ORDER - 1), MPFR_RNDU);
            mpfr_add(err1_hi, err1_hi, rem, MPFR_RNDU);

            mpfr_mul(rem, base_hi, R_pm1, MPFR_RNDU);
            mpfr_div_ui(rem, rem, (unsigned long)(TAYLOR_ORDER - 1), MPFR_RNDU);
            mpfr_add(err2_hi, err2_hi, rem, MPFR_RNDU);
        }

        mpfr_clear(q_hi); mpfr_clear(omq_lo); mpfr_clear(base_hi); mpfr_clear(rem);
        iv_clear(&u0); iv_clear(&au0); iv_clear(&lg); iv_clear(&u02);
        iv_clear(&t0); iv_clear(&t1); iv_clear(&t2); iv_clear(&inv_u);
        iv_clear(&p_pow); iv_clear(&term); iv_clear(&asj); iv_clear(&ap);

        mpfr_neg(ctx.err0_iv.lo, err0_hi, MPFR_RNDD); mpfr_set(ctx.err0_iv.hi, err0_hi, MPFR_RNDU);
        mpfr_neg(ctx.err1_iv.lo, err1_hi, MPFR_RNDD); mpfr_set(ctx.err1_iv.hi, err1_hi, MPFR_RNDU);
        mpfr_neg(ctx.err2_iv.lo, err2_hi, MPFR_RNDD); mpfr_set(ctx.err2_iv.hi, err2_hi, MPFR_RNDU);

        mpfr_clear(err0_hi); mpfr_clear(err1_hi); mpfr_clear(err2_hi);
        mpfr_clear(R_hi); mpfr_clear(R_p1); mpfr_clear(R_p); mpfr_clear(R_pm1);
        iv_clear(&R_blk); iv_clear(&tmp);

        for (int ci = blk_start[b]; ci <= blk_end[b]; ci++) {
            int cell_k = active_cells[ci];
            iv_t r_cell, ctmp;
            iv_init(&r_cell); iv_init(&ctmp);
            iv_add(&ctmp, &edges_iv[cell_k], &edges_iv[cell_k + 1]);
            iv_mul(&ctx.c_cell, &ctmp, &half);
            iv_sub(&ctmp, &edges_iv[cell_k + 1], &edges_iv[cell_k]);
            iv_mul(&r_cell, &ctmp, &half);

            double cc_d = 0.5 * (edges_d[cell_k] + edges_d[cell_k + 1]);
            double rc_d = 0.5 * (edges_d[cell_k + 1] - edges_d[cell_k]);
            double cft = (6.0 * rc_d > 1e-8) ? (6.0 * rc_d) : 1e-8;

            int c_L = (cell_k - 1 > j_L) ? (cell_k - 1) : j_L;
            while (c_L > j_L && fabs(edges_d[c_L] - cc_d) <= cft) c_L--;
            int c_R = (cell_k + 2 < j_R) ? (cell_k + 2) : j_R;
            while (c_R < j_R && fabs(edges_d[c_R] - cc_d) <= cft) c_R++;
            ctx.c_L = c_L;
            ctx.c_R = c_R;

            int nc_far = 0;
            if (c_L > j_L) {
                if (slope_sgn[j_L] != 0) {
                    far_idx_buf[nc_far] = j_L;
                    iv_set(&far_w_buf[nc_far], &slopes_iv[j_L]);
                    nc_far++;
                }
                for (int i = j_L + 1; i < c_L; i++) {
                    if (sj_sgn[i] != 0) {
                        far_idx_buf[nc_far] = i;
                        iv_set(&far_w_buf[nc_far], &sj_iv[i]);
                        nc_far++;
                    }
                }
                if (slope_sgn[c_L - 1] != 0) {
                    far_idx_buf[nc_far] = c_L;
                    mpfr_neg(far_w_buf[nc_far].lo, slopes_iv[c_L - 1].hi, MPFR_RNDD);
                    mpfr_neg(far_w_buf[nc_far].hi, slopes_iv[c_L - 1].lo, MPFR_RNDU);
                    nc_far++;
                }
            }
            if (c_R < j_R) {
                if (slope_sgn[c_R] != 0) {
                    far_idx_buf[nc_far] = c_R;
                    iv_set(&far_w_buf[nc_far], &slopes_iv[c_R]);
                    nc_far++;
                }
                for (int i = c_R + 1; i < j_R; i++) {
                    if (sj_sgn[i] != 0) {
                        far_idx_buf[nc_far] = i;
                        iv_set(&far_w_buf[nc_far], &sj_iv[i]);
                        nc_far++;
                    }
                }
                if (slope_sgn[j_R - 1] != 0) {
                    far_idx_buf[nc_far] = j_R;
                    mpfr_neg(far_w_buf[nc_far].lo, slopes_iv[j_R - 1].hi, MPFR_RNDD);
                    mpfr_neg(far_w_buf[nc_far].hi, slopes_iv[j_R - 1].lo, MPFR_RNDU);
                    nc_far++;
                }
            }

            if (nc_far > 0) {
                ctx.has_cell_taylor = 1;
                for (int k = 0; k <= CELL_TAYLOR_ORDER; k++) iv_set_si(&ctx.ct_coeffs[k], 0);
                mpfr_t ce0_hi, ce1_hi, ce2_hi, Rc_hi, Rc_p1, Rc_p, Rc_pm1;
                mpfr_init2(ce0_hi, PREC_BITS); mpfr_init2(ce1_hi, PREC_BITS); mpfr_init2(ce2_hi, PREC_BITS);
                mpfr_init2(Rc_hi, PREC_BITS); mpfr_init2(Rc_p1, PREC_BITS); mpfr_init2(Rc_p, PREC_BITS); mpfr_init2(Rc_pm1, PREC_BITS);
                mpfr_set_ui(ce0_hi, 0, MPFR_RNDU); mpfr_set_ui(ce1_hi, 0, MPFR_RNDU); mpfr_set_ui(ce2_hi, 0, MPFR_RNDU);
                mpfr_set(Rc_hi, r_cell.hi, MPFR_RNDU);
                mpfr_pow_ui(Rc_p1, Rc_hi, CELL_TAYLOR_ORDER + 1, MPFR_RNDU);
                mpfr_pow_ui(Rc_p, Rc_hi, CELL_TAYLOR_ORDER, MPFR_RNDU);
                mpfr_pow_ui(Rc_pm1, Rc_hi, CELL_TAYLOR_ORDER - 1, MPFR_RNDU);

                iv_t cu0, cau0, clg, cu02, ct0, ct1, ct2, cinv_u, cp_pow, cterm, casj, cap;
                iv_init(&cu0); iv_init(&cau0); iv_init(&clg); iv_init(&cu02);
                iv_init(&ct0); iv_init(&ct1); iv_init(&ct2); iv_init(&cinv_u);
                iv_init(&cp_pow); iv_init(&cterm); iv_init(&casj); iv_init(&cap);
                mpfr_t cq_hi, comq_lo, cbase_hi, crem;
                mpfr_init2(cq_hi, PREC_BITS); mpfr_init2(comq_lo, PREC_BITS);
                mpfr_init2(cbase_hi, PREC_BITS); mpfr_init2(crem, PREC_BITS);

                for (int fi = 0; fi < nc_far; fi++) {
                    int idx = far_idx_buf[fi];
                    const iv_t *w_iv = &far_w_buf[fi];
                    iv_sub(&cu0, &ctx.c_cell, &edges_iv[idx]);
                    iv_abs(&cau0, &cu0);
                    iv_log(&clg, &cau0);

                    iv_sqr(&cu02, &cu0);
                    iv_sub(&ct0, &clg, &c15); iv_mul(&ct0, &ct0, &cu02); iv_mul(&ct0, &ct0, &half); iv_mul(&ct0, &ct0, w_iv);
                    iv_add(&ctx.ct_coeffs[0], &ctx.ct_coeffs[0], &ct0);

                    iv_sub(&ct1, &clg, &one); iv_mul(&ct1, &ct1, &cu0); iv_mul(&ct1, &ct1, w_iv);
                    iv_add(&ctx.ct_coeffs[1], &ctx.ct_coeffs[1], &ct1);

                    iv_mul(&ct2, &clg, &half); iv_mul(&ct2, &ct2, w_iv);
                    iv_add(&ctx.ct_coeffs[2], &ctx.ct_coeffs[2], &ct2);

                    iv_div(&cinv_u, &one, &cu0);
                    iv_set(&cp_pow, &cinv_u);
                    for (int k = 3; k <= CELL_TAYLOR_ORDER; k++) {
                        iv_mul(&cterm, &coeff_k[k], &cp_pow);
                        iv_mul(&cterm, &cterm, w_iv);
                        iv_add(&ctx.ct_coeffs[k], &ctx.ct_coeffs[k], &cterm);
                        iv_mul(&cp_pow, &cp_pow, &cinv_u);
                    }

                    iv_abs(&casj, w_iv);
                    iv_abs(&cap, &cp_pow);
                    mpfr_div(cq_hi, Rc_hi, cau0.lo, MPFR_RNDU);
                    mpfr_ui_sub(comq_lo, 1, cq_hi, MPFR_RNDD);
                    if (mpfr_sgn(comq_lo) <= 0) fail("TAYLOR_CONVERGENCE", "Cell far-field ratio >= 1");
                    mpfr_mul(cbase_hi, casj.hi, cap.hi, MPFR_RNDU);
                    mpfr_div(cbase_hi, cbase_hi, comq_lo, MPFR_RNDU);

                    mpfr_mul(crem, cbase_hi, Rc_p1, MPFR_RNDU);
                    mpfr_div_ui(crem, crem, (unsigned long)(CELL_TAYLOR_ORDER + 1) * CELL_TAYLOR_ORDER * (CELL_TAYLOR_ORDER - 1), MPFR_RNDU);
                    mpfr_add(ce0_hi, ce0_hi, crem, MPFR_RNDU);

                    mpfr_mul(crem, cbase_hi, Rc_p, MPFR_RNDU);
                    mpfr_div_ui(crem, crem, (unsigned long)CELL_TAYLOR_ORDER * (CELL_TAYLOR_ORDER - 1), MPFR_RNDU);
                    mpfr_add(ce1_hi, ce1_hi, crem, MPFR_RNDU);

                    mpfr_mul(crem, cbase_hi, Rc_pm1, MPFR_RNDU);
                    mpfr_div_ui(crem, crem, (unsigned long)(CELL_TAYLOR_ORDER - 1), MPFR_RNDU);
                    mpfr_add(ce2_hi, ce2_hi, crem, MPFR_RNDU);
                }

                mpfr_neg(ctx.cerr0_iv.lo, ce0_hi, MPFR_RNDD); mpfr_set(ctx.cerr0_iv.hi, ce0_hi, MPFR_RNDU);
                mpfr_neg(ctx.cerr1_iv.lo, ce1_hi, MPFR_RNDD); mpfr_set(ctx.cerr1_iv.hi, ce1_hi, MPFR_RNDU);
                mpfr_neg(ctx.cerr2_iv.lo, ce2_hi, MPFR_RNDD); mpfr_set(ctx.cerr2_iv.hi, ce2_hi, MPFR_RNDU);

                mpfr_clear(cq_hi); mpfr_clear(comq_lo); mpfr_clear(cbase_hi); mpfr_clear(crem);
                iv_clear(&cu0); iv_clear(&cau0); iv_clear(&clg); iv_clear(&cu02);
                iv_clear(&ct0); iv_clear(&ct1); iv_clear(&ct2); iv_clear(&cinv_u);
                iv_clear(&cp_pow); iv_clear(&cterm); iv_clear(&casj); iv_clear(&cap);
                mpfr_clear(ce0_hi); mpfr_clear(ce1_hi); mpfr_clear(ce2_hi);
                mpfr_clear(Rc_hi); mpfr_clear(Rc_p1); mpfr_clear(Rc_p); mpfr_clear(Rc_pm1);
            } else {
                ctx.has_cell_taylor = 0;
            }

            iv_clear(&r_cell); iv_clear(&ctmp);
            certify_subinterval(&ctx, &edges_iv[cell_k], &edges_iv[cell_k + 1], cell_k, 0);
        }
        if ((b + 1) % 20 == 0 || b + 1 == n_blocks) {
            struct timespec tnow;
            clock_gettime(CLOCK_MONOTONIC, &tnow);
            double dt_c = (tnow.tv_sec - ts2.tv_sec) + 1e-9 * (tnow.tv_nsec - ts2.tv_nsec);
            fprintf(stderr, "  [Layer C] block %d/%d (cells %d..%d, leaves=%ld, max_depth=%d, min_lb=%.3e, %.1fs)\n",
                    b + 1, n_blocks, active_cells[blk_start[b]], active_cells[blk_end[b]],
                    ctx.total_leaves, ctx.max_depth_seen, ctx.min_cert_lb, dt_c);
            fflush(stderr);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts3);
    double tC = (ts3.tv_sec - ts2.tv_sec) + 1e-9 * (ts3.tv_nsec - ts2.tv_nsec);
    double tTot = (ts3.tv_sec - ts0.tv_sec) + 1e-9 * (ts3.tv_nsec - ts0.tv_nsec);
    printf("Layer C (256-bit MPFR support positivity): PASS in %.2fs\n", tC);
    printf("  cells=%d, blocks=%d, leaves=%ld, max_depth=%d\n",
           n_active, n_blocks, ctx.total_leaves, ctx.max_depth_seen);
    printf("  min certified f(x) >= %.6e > 0 (near x=%.8f)\n", ctx.min_cert_lb, ctx.min_cert_x);
    printf("VERDICT: VALID (total %.2fs)\n", tTot);

    if (beat_str) {
        mpq_t target, diff;
        mpq_init(target); mpq_init(diff);
        parse_exact_mpq_str(beat_str, target, "--beat");
        if (mpq_cmp(actual_bound, target) >= 0) {
            fail("BEAT_FAIL", "Certificate bound does not strictly beat target");
        }
        mpq_sub(diff, target, actual_bound);
        printf("BEAT CHECK: PASS (%.6e strictly below target)\n", mpq_get_d(diff));
        mpq_clear(target); mpq_clear(diff);
    }

    return 0;
}

# Pre-Registered Predictions: Tao Row 86a (Schur-Siegel-Smyth Trace Constant Upper Bound)

**Date:** 2026-12-16
**Author:** Sonny
**Sealed Prior To:** Heavy LP optimization, knot refinement, and LLL auxiliary-polynomial discovery.

## Live Baseline (2026-12-16, 0 Competing Open PRs)

- Live #1 upper bound `[Pat2026d]`: `260197628230434684107589673124053/144115188075815087401774532788224 = 1.80548373633979353261...` (displayed `1.8054838`), using 7,873 knots and 37 monic auxiliaries (sum `b_Q deg(Q) / m = 0.8991977`).
- Prior recent bounds: `[Pin26b]` (`1.805493996280090...`), `[Pat2026c]` (`1.805495515250851...`), `[Pat2026b]` (`1.805531073207137...`).

## Pre-Registered Hypotheses and Quantitative Predictions

1. **P1 (Dual-Weighted LLL Discovery of New Helpful Auxiliary Polynomials):**
   Because the degree-sum constraint `sum b_Q deg(Q) < m` is strictly slack in `[Pat2026d]` (`~0.8992 < 1`), its LP dual variable vanishes (`gamma = 0`), so any primitive irreducible integer polynomial `Q` (monic or non-monic, real or complex roots, degree up to ~28) with negative dual log-potential `int log|Q(x)| dnu(x) < 0` against the optimal LP dual measure `nu` on active minima of `f(x)` strictly reduces the upper bound. Running dual-weighted Hankel/LLL search (including iteratively reweighted and higher-degree / non-monic searches) will discover multiple new primitive irreducible auxiliary polynomials with strictly negative reduced cost that receive meaningful positive weight in the re-solved LP.

2. **P2 (Decisive Improvement Below `[Pat2026d]` = `1.80548373633979...`):**
   Combining (a) new LLL-discovered auxiliary polynomials (including higher-degree, nonreal-root, and possibly non-monic primitive polynomials), (b) reduced-cost adaptive knot insertion (half-/quarter-cell refinement and support-endpoint adjustment), and (c) tight converged cutting planes on all local minima of `f(x)` will push the exact certified upper bound strictly below `1.80547` (a margin of at least `1.37e-5` below `[Pat2026d]`'s exact fraction, exceeding `[Pat2026d]`'s `1.03e-5` gain over `[Pin26b]`), and potentially into the `1.8054` low-to-mid range if strong new high-degree auxiliaries are found.

3. **P3 (Exact Rational Certificate Without Floats):**
   The final winning density, knot grid, auxiliary polynomial coefficients, weights, and bound `T/m` will be exported as exact rational numerators and denominators (zero floats required for verification), keeping clean margins (`min_j int log|Q_j| dmu > 1e-8`, `min_{x in supp(mu)} f(x) > 1e-8`, `sum b_Q deg(Q) < m`).

4. **P4 (Dual Independent 256-Bit Rigorous Verification):**
   Two independent verifier implementations will certify the exact certificate:
   - `verify_arb.py`: pure exact `Fraction` schema/mass/mean/degree checks, exact polynomial irreducibility via `python-flint`, and 256-bit `python-flint` Arb rigorous enclosure of every `int log|Q_j| dmu > 0` and every support cell `f(x) > 0` (`ast.Assert == 0`).
   - `verify_mpfr.c` -> `verify_mpfr`: standalone ISO C99 + GMP + 256-bit directed-rounding GNU MPFR verifier checking exact rational mass/mean/degree-sum, rigorous `int log|Q_j| dmu > 0`, and rigorous `f(x) > 0` across every support cell.
   If compatible with `[Pat2026d]`'s unmodified upstream checker format, we will additionally record a cross-check.

5. **P5 (Adversarial Negative Controls):**
   At least 6 planted adversarial mutations (e.g., overclaimed bound, degree-sum violation `>= m`, non-primitive/reducible polynomial, negative/violated `int log|Q| dmu`, local support dip `f(x) < 0`, non-monotone or non-positive knot / negative density) will each be detected and rejected at their exact target check by BOTH `verify_arb.py` and `verify_mpfr`.

## Hardware & Safety Pre-Registration

- All computation pinned to CPU core 6 (`taskset -c 6 nice -n 15`), single-threaded (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`), peak RAM `<= 8 GB`, zero GPU load, zero package installs, strictly local only.

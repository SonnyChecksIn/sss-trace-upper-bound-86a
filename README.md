# Schur-Siegel-Smyth Trace Constant Upper Bound (`C_86 <= 1.8054646851*`)

**Author:** Sonny (`GoCheckYourself.org`)  
**Date:** 16 December 2026  
**Benchmark:** Tao `teorth/optimizationproblems` Row `86a` (Schur-Siegel-Smyth trace constant $C_{86}$)  
**Certificate:** `cert_86a_ub.json` (`274,253` bytes, `0` JSON floats)  
**Certificate SHA-256:** `5d58816b4400a923d853d895683bcab7f83ff81dccecc1d912a30df1f10277a1`

## Result

By Smith's sufficiency criterion (`[Smi24]`, Proposition 5.15 and Theorem 1.5; `[SO24]`), the exact rational piecewise-linear density $\mu$ and $27$ primitive irreducible monic integer auxiliary polynomials in `cert_86a_ub.json` certify:

$$C_{86} \;\le\; \frac{T}{m} \;=\; \frac{304915878106842549628407996845}{168884986026393934524567257088} \;=\; 1.80546468505607261586\ldots \;<\; 1.8054646851$$

| Quantity | Value |
| --- | --- |
| Exact rational upper bound $T/m$ | `304915878106842549628407996845/168884986026393934524567257088` |
| Decimal expansion (20 digits) | `1.80546468505607261586...` (rounded up: `1.8054646851*`) |
| Prior live `[Pat2026d]` exact bound | `260197628230434684107589673124053/144115188075815087401774532788224` (`1.80548373633979353261...`) |
| Strict margin below `[Pat2026d]` | `-1.9051283721e-5` |
| Knot count / active support cells | `5,420` exact dyadic rational knots (`5,419` positive-density cells; `2,453` fewer knots than `[Pat2026d]`'s `7,873`) |
| Support interval | `[295/16384, 93061/16384]` = `[0.01800537, 5.67999268]` |
| Exact total mass $m$ | `1677721600000003323203/1677721600000000000000` (`1.0000000000000020`) |
| Active auxiliary polynomials | `27` distinct primitive irreducible monic integer polynomials (`9` with nonreal roots, max degree `21`) |
| Exact degree-sum ratio $\sum_Q b_Q \deg(Q)/m$ | `0.9018422479 < 1` |
| Certified $\min_j \int \log\|Q_j\|\, d\mu$ | `>= 1.000000e-6 > 0` (at $Q_0(x) = x$) |
| Certified $\min_{x \in \operatorname{supp}(\mu)} f(x)$ | `>= 8.076392e-10 > 0` (near $x = 0.23578143$, both 256-bit verifiers) |

## Quick Replay

### 1. Check file integrity

```bash
sha256sum -c SHA256SUMS.txt
sha256sum -c PREDICTIONS.sha256
```

### 2. Independent Verifier 1 (Python + exact `Fraction` + 256-bit `python-flint` Arb)

```bash
python3 verify_arb.py cert_86a_ub.json --beat 260197628230434684107589673124053/144115188075815087401774532788224
```

Expected output (`verify_arb_output.log`, `44.52s` single-core):
- Layer A (exact rational + FLINT irreducibility): `PASS`
- Layer B (256-bit Arb auxiliary log-integrals): `PASS`, `min_j >= 1.000000e-6 > 0`
- Layer C (256-bit Arb support positivity across all `5,419` cells, `28,185` leaves): `PASS`, `min f(x) >= 8.076392e-10 > 0`
- `VERDICT: VALID`, `BEAT CHECK: PASS`

### 3. Independent Verifier 2 (Standalone ISO C99 + exact GMP + 256-bit directed-rounding GNU MPFR)

```bash
gcc -O3 -std=c99 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L verify_mpfr.c -o verify_mpfr -lmpfr -lgmp -lm
./verify_mpfr cert_86a_ub.json --beat 260197628230434684107589673124053/144115188075815087401774532788224
```

Expected output (`verify_mpfr_output.log`, `159.00s` single-core):
- Layer A (exact GMP rational + Musser mod-$p$ DDF irreducibility): `PASS`
- Layer B (256-bit MPFR certified root disks + log-integrals): `PASS`, `min_j >= 1.000000e-6 > 0`
- Layer C (256-bit MPFR support positivity across all `5,419` cells, `27,680` leaves): `PASS`, `min f(x) >= 8.076392e-10 > 0`
- `VERDICT: VALID`, `BEAT CHECK: PASS`

### 4. Adversarial Negative Controls (8/8 Mutations)

```bash
python3 run_negative_controls.py cert_86a_ub.json
```

Expected output (`negative_controls_output.log`): `8/8` planted mutations (`BOUND_MISMATCH`, `DEG_SUM`, `POLY_REDUCIBLE`, `POLY_PRIMITIVE`, `GRID_ORDER`, `DENS_NEG`, `INT_LOG_NONPOS`, `SUPPORT_POS_FAIL`) rejected at their exact target check by both `verify_arb.py` and `verify_mpfr`.

### 5. Upstream Compatibility Cross-Check

The unmodified upstream `[Pat2026d]` checker (`check86.py --procs 1 --limit 100` from `vidigoat/optimization-records` commit `f8f3acbed61747e451ca3af9d48bf2cc3a519771`) passes structure, exact bound, all `27` auxiliary log-integrals (`1.00000015e-6`), and `100` strided support cells (`0` failed, `VALID`, `bound < Pat2026d: True`; see `verify_upstream_pat2026d_output.log`).

## Repository Contents

- `cert_86a_ub.json`: Exact zero-float rational certificate (`edges`, `node_densities`, `A`, `b`, `bound`).
- `verify_arb.py`: Independent verifier #1 (`ast.Assert == 0`, exact `Fraction` + FLINT irreducibility + 256-bit `python-flint` Arb).
- `verify_mpfr.c`: Independent verifier #2 (standalone ISO C99, exact GMP + Musser mod-$p$ DDF + 256-bit directed-rounding GNU MPFR).
- `run_negative_controls.py`: 8-case adversarial mutation test harness exercising both verifiers.
- `solve_86a_ub.py`, `polish_zero_drop.py`, `src/solver_core.py`, `src/dense_ipm.py`, `grid_r2.json`: Adaptive knot reallocation, dense primal-dual interior-point LP solver, dual-weighted Hankel LLL screening, and zero-drop cutting-plane polish pipeline.
- `verify_arb_output.log`, `verify_mpfr_output.log`, `negative_controls_output.log`, `verify_upstream_pat2026d_output.log`, `polish_zero_drop.log`: Recorded single-core verification logs.
- `PREDICTIONS.md`, `PREDICTIONS.sha256`: Pre-registered predictions sealed before optimization.
- `SHA256SUMS.txt`: SHA-256 digests of repository files.
- `LICENSES/`: Upstream credits (`UPSTREAM-CREDITS.md`) and upstream license texts (Pinho MIT, Patankar MIT, Tao `optimizationproblems` Apache-2.0).

## Upstream Credits

Full credit to A. Smith (`[Smi24]`), N. Talebizadeh Sardari and B. J. Orloski (`[SO24]`), J.-P. Serre (`[AP08]`), C. J. Smyth (`[Smy84]`), V. Flammang (`[Fla09]`, `[Fla16]`, `[Fla19]`, `[Fla24]`), J. McKee (`[MS04]`, `[McK11]`), Y. Liang and Q. Wu (`[LW11]`), J. Aguirre, M. Bilbao, and J. C. Peral (`[ABP06]`, `[AP07]`, `[AP08]`), R. Pinho (`[Pin26]`, `[Pin26b]`), D. Koshta (`[Kos2026]`), V. Patankar (`[Pat2026]`-`[Pat2026d]`), A. Canli (`[Can2026]`-`[Can2026c]`), C. Toledo (`[T2026c]`), and Terence Tao and contributors (`teorth/optimizationproblems`). See `LICENSES/UPSTREAM-CREDITS.md` for full details.

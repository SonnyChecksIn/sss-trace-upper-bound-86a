# Upstream Credits and Attribution

This work stands on the shoulders of the Schur-Siegel-Smyth trace problem literature, public mathematical certificates, and independent verification tools. Full credit is given below to every upstream author and contributor.

## Foundational Mathematical Theory

- **Alexander Smith (`[Smi24]`):** *Algebraic integers with conjugates in a prescribed distribution*, Annals of Mathematics **200** (2024), no. 1, 71-122, DOI `10.4007/annals.2024.200.1.2`, `arXiv:2111.12660`. Proves the converse to Fekete's theorem (Theorem 1.5 and Proposition 5.15) that turns feasible arithmetic measures into rigorous upper bounds on $C_{86}$.
- **Naser Talebizadeh Sardari and Bryce J. Orloski (`[SO24]`):** *A quantitative converse of Fekete's theorem*, `arXiv:2304.10021` (v2, 25 March 2024). Introduces the finite-auxiliary-set upper-bound optimization framework $\Lambda_A$ and explicit measures realizing $C_{86} \le 1.8216$.
- **Jean-Pierre Serre (appendix to `[AP08]`):** Constructed the limiting measure $\nu_S$ demonstrating the obstruction to $C_{86} = 2$ via Smyth's auxiliary-function method.

## Classical Auxiliary Polynomial Lists

All classical auxiliary polynomials used in the seed pool originate from the extensive Schur-Siegel-Smyth literature, with zero claim of originality for any polynomial:
- **Valerie Flammang (`[Fla09]`, `[Fla16]`, `[Fla19]`, `[Fla24]`):** Recursive LLL auxiliary-polynomial algorithm and small-trace integer polynomial lists.
- **James McKee (`[McK11]`, `[MS04]`):** Introduction of auxiliary polynomials with nonreal complex roots for the trace problem.
- **Yanhong Liang and Qiang Wu (`[LW11]`):** Extended totally positive and complex-root auxiliary polynomial families.
- **Julian Aguirre, M. Bilbao, and Juan Carlos Peral (`[ABP06]`, `[AP07]`, `[AP08]`):** Early high-degree integer polynomial lists and Farey-interval Chebyshev constants.
- **C. J. Smyth (`[Smy84]`):** Foundational auxiliary-function method for totally positive algebraic integers.

## Public Upper-Bound Certificates, Format, and Verification Ecosystem

- **Ricardo Pinho (`[Pin26]`, `[Pin26b]`):** Exact JSON certificate schema (`edges`, `node_densities`, `A`, `b`, `bound`), piecewise-linear adaptive-grid rational density certificates, weighted LLL discovery of the degree-14/16/20 nonreal-root auxiliaries (`rpinho/math-certificates` commit `34b1d32633a1aa089057b7fbde26c2bafe2955ac`, MIT license, included as `LICENSE-Pinho-MIT.txt`), and dual Arb verification workflow.
- **Dennis Koshta (`[Kos2026]`):** LP-selected degree-<=7 auxiliary set (`1.8084990`, MIT license) and far-field Taylor verification idea.
- **Vidit Patankar (`[Pat2026]`, `[Pat2026b]`, `[Pat2026c]`, `[Pat2026d]`):** Dense interior-point LP solving for piecewise-linear densities, LP reduced-cost half-/quarter-cell knot refinement, local-minimum cutting-plane convergence, and the prior live #1 upper bound `260197628230434684107589673124053/144115188075815087401774532788224 = 1.8054837363397935...` (`vidigoat/optimization-records` commit `f8f3acbed61747e451ca3af9d48bf2cc3a519771`, MIT license, included as `LICENSE-Patankar-MIT.txt`). Only the public certificate polynomial list and knot density distribution were inspected as data; all solver and verification code here consists of independent implementations written from scratch. Unmodified upstream `check86.py` + `pl.py` from the same pinned commit were additionally run read-only for format and strided 100-cell compatibility cross-checking.
- **Arhan Canli (`[Can2026]`, `[Can2026b]`, `[Can2026c]`) and Carlos Toledo (`[T2026c]`):** Independent third-party replays establishing rigorous benchmark expectations for Tao Row 86a certificates.
- **Terence Tao and contributors (`teorth/optimizationproblems`):** Benchmark repository, `constants/86a.md`, `README.md`, and `progress.md` (Apache-2.0 license, included as `LICENSE-optimizationproblems-Apache2.txt`).

# Radar waveform design: baseline review and problem difficulties

> **Snapshot from 2026-11-20 (before stage 1). One claim has since been corrected (see `work_process.md`, D6):**
> section 5 says that type A gains "must come from escaping local minima". Experiment E4 found the opposite.
> 1010 starts all converge to the same point, and its value equals the SDP relaxation value, so the baselines
> already reach the **global** optimum on A. The gap to λ_min is the looseness of the eigenvalue bound, not a
> worse local minimum.

All numbers below were measured on this machine with the public instances, one BLAS thread (as in grading),
NumPy 2.5 / SciPy 1.18. Times vary by about ±30% between runs.

## 1. The problem in one paragraph

minimize f(x) = x^H A x / N subject to |x_n| = 1. Only the N phases are free, so the feasible set is the torus
(S^1)^N, a smooth N-dimensional manifold that is **not convex**. A is dense, Hermitian, and given explicitly
(`param.A`), so evaluating f or its gradient costs one dense matrix-vector product (matvec).

Two simple facts frame the whole problem:

* **Scale.** The generator normalizes sum_i ||c_i||^2 = N, so trace(A)/N = 1 and a random-phase pulse has f ≈ 1.
* **Lower bound.** x^H A x ≥ λ_min(A) ||x||^2 = λ_min · N, so **f(x) ≥ λ_min(A)** for every feasible x.
  This is the eigenvalue relaxation, which drops |x_n| = 1 and keeps only ||x||^2 = N. The SDP relaxation gives a
  tighter bound, but it is much more expensive.

## 2. What the instances look like

| inst | N | K src | J wanted | matvec | full `eigh` | λ_min | λ_max | f(x0) chirp | f(random) |
|---|---|---|---|---|---|---|---|---|---|
| A_1 | 64 | 16 | 1 | ~µs | ~ms | −3.728 | 27.8 | 0.598 | 0.738 |
| A_2 | 64 | 16 | 1 | ~µs | ~ms | −3.976 | 24.7 | 0.913 | 1.07 |
| A_3 | 64 | 16 | 1 | ~µs | ~ms | −3.926 | 19.4 | 0.785 | 0.601 |
| B_1 | 2048 | 4096 | 0 | 3–5 ms | 3–3.5 s | 0.00225 | 13.9 | 0.995 | 0.987 |
| C_1 | 2048 | 4096 | 16 | 4–10 ms | 3–6.6 s | −0.0043 (6 neg.) | 10.1 | 1.023 | 1.010 |
| D_1 | 4096 | 8192 | 0 | ~27 ms | **~42 s** | 0.00187 | 13.2 | 0.988 | 0.990 |

What the spectrum shows for B, C and D: 99% of the trace sits in about 64% of the eigenvalues (1304 of 2048 for
B_1). The remaining ~35% of the space is a "quiet" subspace, the time–frequency cells that no interferer covers.
A good pulse puts its energy there, but it must do so while keeping constant modulus.

Type A is different. The wanted chirp s_1 dominates, so λ_min < 0 and the bottom eigenvector v_min is almost
the wanted chirp: |⟨v_min, s_1⟩|/‖s_1‖ = 0.985 on A_1. Its moduli lie in [0.80, 1.24]·(1/√N), so it is
almost unimodular already.

## 3. Baseline 1: gradient descent on the phases with backtracking

**Formulation.** Write x_n = e^{iθ_n}. Then

  ∂f/∂θ_n = (2/N) · Im( conj(x_n) · (A x)_n ).

This is an unconstrained smooth problem in θ ∈ R^N, so the constraint disappears.

**My implementation** (for the measurements): θ ← θ − t·g with an Armijo backtracking line search. The step
starts at twice the last accepted step and is halved until the sufficient-decrease test passes. Each trial step
costs one matvec, and the value A x at the accepted point is reused for the next gradient.

**Behavior.**
* It is monotone and robust, and it is the stronger of the two baselines on every instance I tested.
* It is still first order. The curvature in θ ranges from about λ_max (~10–28) down to the small eigenvalues
  (~10⁻³–10⁻²), so the problem is badly conditioned, and progress after the first fast drop is slow.
* It uses about 2 matvecs per iteration because of backtracking. In 5 s that is about 450 iterations on B,
  about 95 on D, and over 150,000 on A.

## 4. Baseline 2: the power-method-like iteration (PMLI)

  x ← phase((λI − A) x), λ = λ_max(A)

**Why it never increases f.** Because Σ|x_n|^2 = N is constant on the torus, minimizing x^H A x is equivalent
to maximizing x^H B x with B = λI − A. This "diagonal loading" does not change the minimizer. If B ⪰ 0, the
convex function x ↦ x^H B x lies above its linearization at x_k. Maximizing that linear lower bound over the torus
gives exactly phase(B x_k). This is a minorize–maximize (MM) step, so the objective is monotone. The iteration
comes from Soltanalian & Stoica (2014), who apply it to max s^H R s with R positive definite.

**Interpretation, which is the key weakness.** phase(λx − Ax) = phase(x − (1/λ) A x). This is a
**projected-gradient step with a fixed step size 1/λ_max** (the gradient of x^H A x is 2Ax). λ_max is 10–28,
but the directions that still matter near the solution have curvature around 0.01. So the step is roughly
100–1000× too short in exactly the directions that matter.

**Behavior.**
* It costs one matvec per iteration and needs no line search, so it runs about twice as many iterations as gradient
  descent.
* It is still consistently worse than gradient descent at equal time on B and C.
* It needs λ_max. Lanczos (`scipy.sparse.linalg.eigsh`) finds it in 0.1–0.3 s (N=2048) or about 1 s (N=4096).
  Any upper bound also keeps the iteration monotone, but a loose bound such as trace(A) = N makes it far slower.
  The same happens if λ is overestimated.
* On A it reaches the same point as gradient descent (see the table below).

## 5. How the baselines perform (starting from the chirp x0)

| inst | lower bound λ_min | PMLI 5 s | GD-BT 5 s | PMLI 20 s | GD-BT 20 s | PMLI 60 s | GD-BT 60 s |
|---|---|---|---|---|---|---|---|
| A_1 | −3.728 | −3.6501 | −3.6501 | | | | |
| A_2 | −3.976 | −3.9713 | −3.9713 | | | | |
| A_3 | −3.926 | −3.8644 | −3.8644 | | | | |
| B_1 | 0.00225 | 0.0276 | 0.0235 | 0.0220 | 0.0198 | 0.0184 | 0.0173 |
| C_1 | −0.0043 | 0.0304 | 0.0262 | 0.0219 | 0.0200 | 0.0183 | 0.0173 |
| D_1 | 0.00187 | 0.0513 | 0.0399 | | | | |

Takeaways:
* **On B, C and D the baselines are limited by speed, not by local minima.** Both are still improving after 60 s,
  and the 60 s values are ~25% below the 5 s values. Anything that converges faster wins directly.
* **D is the hardest case for the time budget.** It has only ~95–190 iterations in 5 s, and its value after
  5 s (0.040–0.051) is about twice that of B.
* **On A the two baselines agree.** They converge in well under a second to the same local minimum, which is
  still 0.06–0.08 above the lower bound on A_1 and A_3. Gains there must come from **escaping local minima**,
  through multi-start or better initialization, not from speed.
* The scoring treats values within 0.01% as ties. Relative differences of 1–10% on B, C and D are therefore large
  wins. On A, many groups will probably tie.

## 6. Why this problem is hard

1. **Nonconvex constraint.** The UQP (unimodular quadratic program) is NP-hard in general. The torus is
   connected, but f has many local minima on it, as type A shows.
2. **Ill-conditioning.** The spectrum spans 10⁻³ to 10¹. The optimum must live in a ~35%-dimensional quiet
   subspace and also have constant modulus. These two requirements conflict: a vector in the quiet subspace is
   generally not unimodular, and taking its phase leaks energy back onto the interference.
3. **Tight compute budget.** One core, 4.5 s safe budget, and a 27 ms matvec on D gives about 160 matvecs. That
   rules out:
   * a full eigendecomposition on D (~42 s; on B and C it is 3–6 s, possible only in the 20 s run),
   * any interior-point SDP, which has N² ≈ 16.7 M unknowns on D and O(N^3.5) or worse cost.

   Method design here is mostly about **value per matvec**.
4. **Indefinite A (types A and C).** The objective can be negative, and the wanted signals pull the solution
   toward specific chirps. In C there are only 6 negative eigenvalues and they are tiny (−0.004), so C behaves
   almost like B. In A the wanted chirp dominates.
5. **No reference values.** Scoring is relative to other groups and the baselines. The true optimum is unknown;
   only the bound λ_min is known, and it is probably far from attainable on B, C and D (0.002 against ~0.017
   reached).
6. **Practical details.**
   * Loading is not timed, but D takes about 73 s to load locally, so experiments on D are slow.
   * A dense 4096×4096 complex A takes 256 MB.
   * On type A the matvec costs microseconds, so Python overhead dominates. Run many starts as a batch:
     A @ X with X an N×m matrix.

## 7. The SDP relaxation (the "To think about" question)

Replace x x^H by X ⪰ 0 with X_nn = 1, and minimize tr(AX)/N.

* **When is it tight?** When the optimal X has rank one, X = x x^H. Then x is unimodular and globally optimal.
  The rank-one decomposition results (Huang & Zhang, used in De Maio et al. 2008 and Aubry et al. 2014) recover
  an exact rank-one solution when there are **few** constraints, for example energy plus similarity. With N
  constraints X_nn = 1, as here, that guarantee does not hold, and the relaxation is generally not tight.
* **Approximation guarantee.** Soltanalian & Stoica (2014) quote γ·v_opt ≤ v_SDR ≤ v_opt with γ = π/4 for the
  maximization form with R ⪰ 0. In our minimization the guarantee would apply to x^H(λI − A)x ≈ λN, which says
  nothing useful about the small residual we care about.
* **What to do when it is not rank one.** Use Gaussian randomization: draw ξ ~ CN(0, X), take x = phase(ξ), and
  keep the best of many draws. Then refine with a local method.
* **How to use it with N in the thousands.** Use a low-rank (Burer–Monteiro) factorization X = V V^H, with
  V ∈ C^{N×r} and unit-norm rows. That is optimization on a product of spheres, and r = 1 recovers the original
  problem. By the Pataki/Barvinok bound, some optimal X has r² ≤ N (so r ≈ 45–64). Each iteration costs A·V,
  i.e. r matvecs. That is affordable on B with r ≈ 8–16, but it is expensive on D, where r = 16 costs about
  0.4 s per iteration. Rounding is x = phase(V g).

## 8. Starting point: what the references suggest and what I measured

**From the papers.**
* *De Maio et al. 2008* and *Aubry et al. 2014* add a **similarity constraint** ‖x − x_ref‖_∞ ≤ ε that keeps
  the code close to a reference code, typically an LFM chirp like our x0. This preserves its ambiguity-function
  properties. They solve the SDP relaxation and extract or randomize a code from it. So their "starting point"
  is the relaxation itself, anchored to the chirp.
* *Soltanalian & Stoica 2014* run PMLI "from any vector s^(0)" and use random starts in their experiments.
  Their structural result (Theorem 2) states:
  > If the eigenvector(s) of the extreme eigenvalue of R span a unimodular vector, that vector is globally
  > optimal.

  For our minimization this reads: **look for a unimodular vector inside, or close to, the bottom eigenspace of
  A.** That suggests starting from phase(v_min), or from the phase of a vector in the span of the few lowest
  eigenvectors.

**Measured** (5 s of each baseline after the start; eigendecomposition time not counted):

| start | f(start) B_1 | GD-BT 5 s B_1 | PMLI 5 s B_1 | f(start) C_1 | GD-BT 5 s C_1 | PMLI 5 s C_1 |
|---|---|---|---|---|---|---|
| x0 (chirp) | 0.995 | 0.0263 | 0.0315 | 1.023 | 0.0262 | 0.0304 |
| random phases | 0.960 | 0.0265 | 0.0322 | 0.986 | 0.0252 | 0.0288 |
| **phase(v_min)** | **0.233** | **0.0182** | **0.0197** | **0.211** | **0.0142** | **0.0154** |
| phase(P_512 x0), x0 on 512 lowest eig. | 0.219 | 0.0243 | 0.0266 | 0.228 | 0.0230 | 0.0265 |
| phase(P_819 x0) | 0.236 | 0.0251 | 0.0300 | 0.237 | 0.0257 | 0.0297 |
| phase(random vector in low subspace) | 0.219 | 0.0215 | 0.0247 | 0.221 | 0.0223 | 0.0249 |

* **The chirp x0 is no better than random phases on B, C and D** (f ≈ 1). It sweeps the whole band for the whole
  pulse, so it hits every interferer.
* **phase(v_min) is by far the best start.** 5 s of gradient descent from it beats 20 s from x0 on B_1
  (0.0182 vs 0.0198), and beats **60 s** from x0 on C_1 (0.0142 vs 0.0173).
* On type A, phase(v_min) alone gives f = −3.617 at zero cost, close to the converged −3.650. phase(s_1), the
  wanted chirp itself, gives −3.360.
* **Caveat:** v_min was computed here with a full `eigh`, which costs 3 s (N=2048) or 42 s (N=4096). A real solver
  must get v_min, or a few bottom eigenvectors, cheaply. Options include Lanczos or LOBPCG on λI − A, run with a
  loose tolerance, since only a starting direction is needed. The 20 s run can afford a full `eigh` on B and C.

## 9. Directions that follow from this review

* **Speed up the local solver.**
  * Use a larger step than 1/λ_max (an adaptive or Barzilai–Borwein step on the torus, with a monotonicity check).
  * Use momentum or acceleration, or conjugate gradient / L-BFGS on θ.
  * Run the matvec in complex64, which is about 2× faster, and finish in complex128.
* **Use a spectral start.** Use phase(v_min) or a small set of bottom eigenvectors, possibly with alternating
  projections between the low subspace and the torus.
* **Type A.** Use batched multi-start with many starts (random, phase(v_min), phase(s_1)), since one matvec costs
  microseconds.
* **20 s runs.** Consider a low-rank SDP (Burer–Monteiro) with randomized rounding, at least on B and C.

## References
* A. De Maio, S. De Nicola, Y. Huang, S. Zhang, A. Farina, *Code design to optimize radar detection performance
  under accuracy and similarity constraints*, IEEE TSP 56(11), 2008.
* M. Soltanalian, P. Stoica, *Designing unimodular codes via quadratic optimization*, IEEE TSP 62(5), 2014
  (arXiv 1303.0152, "…is not always hard").
* A. Aubry, A. De Maio, M. Piezzo, A. Farina, *Radar waveform design in a spectrally crowded environment via
  nonconvex quadratic optimization*, IEEE TAES 50(2), 2014.

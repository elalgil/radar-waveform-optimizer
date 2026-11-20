# Research summary — Topic 2: Radar waveform design under interference

> Compiled from literature review and algorithm-design discussion for the mid-semester optimization
> project (Optimization 67731). Intended as a working reference for implementation — hand this to an
> agent/teammate alongside the course package (`problem.py`, `common/`).

## 1. Problem recap

```
minimize   f(x) = (1/N) * sum_i x^H A_i x = (1/N) x^H A x,   A = sum_i A_i
subject to |x_n| = 1 for n = 0, ..., N-1
```

- `x in C^N`: the pulse (complex samples), only phases are free (constant modulus / unimodular constraint).
- `A_i = c_i c_i^H` for interference sources (PSD, contributes positively to cost).
- `A_i = -s_j s_j^H` for wanted signals (NSD, contributes negatively — pulse should resemble `s_j`).
- Feasible set is a product of N unit circles (the "torus") — non-convex.
- Given: `objective(x, param)`, `project(x, param)` (phase-normalizes `x`), and `param.x0` (linear chirp).
- Instance types: A (N=64, few sources, 1 wanted signal), B (N=2048, ~4000 sources), C (N=2048,
  ~4000 sources + 16 wanted signals, indefinite A), D (N=4096, ~8000 sources).
- Time budget: 5s (short run) and 20s (long run) per hidden instance, CPU only.

## 2. Literature review

### 2.1 Soltanalian & Stoica (2014), "Designing Unimodular Codes via Quadratic Optimization" — IEEE TSP

The most directly relevant paper — it is the source of the course's second baseline.

- States the problem as `max_s s^H R s` over unimodular `s` (UQP); minimization is the same problem
  with `-R`.
- **Diagonal loading**: replacing `R` with `R + lambda*I` for `lambda >= -sigma_min(R)` does not change
  the optimal `s`, because `s^H(R+lambda I)s = s^H R s + lambda*n` for unimodular `s`. This is exactly
  where the course baseline's `lambda*I - A` comes from (minimization version).
- **PMLI (power-method-like iteration)**: `s^(t+1) = exp(j * arg(R s^(t)))`. Exact closed-form update,
  no step size. Derived by relaxing to a two-block problem and solving each block exactly, then setting
  both blocks equal.
- **Monotonicity**: proven via the identity
  `2*Re(s1^H R s2) = s1^H R s1 + s2^H R s2 - (s1-s2)^H R (s1-s2)`.
  The objective never decreases (for our minimization: never increases).
- Fixed points ("hyper points") satisfy `arg(s) = arg(R s)`.
- Cases where UQP has a **known closed-form global optimum** (useful for sanity checks / special
  structure): `R` rank-one, or `R = R1 (Hadamard-product) (s s^H)` with `R1` real nonnegative Hermitian;
  also when the top eigenvalue has multiplicity `m` and a unimodular vector lies in that eigenspace.
- **MERIT**: a refinement giving sub-optimality guarantees, generally better than SDR's worst-case
  `pi/4` bound — but too slow for our N (seconds per instance only at N~16–64 in the paper; completely
  infeasible at N=2048–4096 within our time budget). Treat as theory, not implementation target.
- SDR (semidefinite relaxation) comparison: `pi/4` approximation guarantee for the *maximization*
  version via randomized rounding; does not translate directly to a usable bound for minimization
  without re-deriving.

### 2.2 De Maio, De Nicola, Huang, Zhang, Farina (2008), "Code Design to Optimize Radar Detection
Performance Under Accuracy and Similarity Constraints" — IEEE TSP

- Maximizes detection performance (SNR-type objective) subject to a Doppler-accuracy constraint and a
  **similarity constraint** to a reference code (bounding the code's distance from a known-good
  waveform, roughly analogous to our "wanted signal" terms, but there expressed as a constraint rather
  than a penalty term in the objective).
- Solves via **rank-one decomposition of an SDP relaxation solution**. In their setting the relaxation
  is on total energy (`||x||^2` fixed) with a handful of extra quadratic constraints — not our
  per-entry `|x_n|=1` constraint (N separate constraints) — so their relaxation is much more likely to
  be *tight* (exact rank-1 recovery) than ours would be. This is a key structural difference: **few
  constraints -> relaxation often tight; N constraints (our case) -> relaxation typically not tight**,
  consistent with Pataki's rank bound (see §4.3).
- A companion/related paper (same author group, phase-only variant) treats a problem structurally
  closer to ours (continuous or finite phase alphabet) and is NP-hard; solved via SDR + randomized
  rounding with a sub-optimality guarantee.

### 2.3 Aubry, De Maio, Piezzo, Farina (2014), "Radar Waveform Design in a Spectrally Crowded
Environment via Nonconvex Quadratic Optimization" — IEEE TAES

- This is the direct conceptual source of the course's "story": waveform design constrained to keep
  energy out of bands occupied by licensed radiators (e.g., informed by a radio environmental map).
- Each licensed band gives a constraint `x^H R_I x <= E_I` (an energy cap on that band) — in our
  project this appears instead as an unconstrained *penalty term inside the objective*
  (`x^H A_i x` summed over all sources), not a hard per-source constraint. Structurally analogous but
  not identical.
- Solved via relaxation to a convex SDP with polynomial-time complexity; studies the trade-off between
  achievable SINR, spectral shape, and resulting autocorrelation function (ACF).
- Because they typically have **few, wide spectral-exclusion bands** (not thousands of rank-one
  sources), their SDP is tractable and tight far more often than ours would be at N in the thousands.

### 2.4 Takeaways from the literature for our solver

1. The course's second baseline *is* PMLI from Soltanalian & Stoica — understand it as majorization-
   minimization (MM), not just "an algorithm given to us."
2. SDP/SDR ideas from the De Maio and Aubry papers are theoretically important (see the handout's
   "to think about") but not directly implementable at our N within the time budget without
   Burer–Monteiro factorization (§5.4).
3. None of the three papers face our exact combination of *(a)* a per-entry unimodular constraint and
   *(b)* thousands of rank-one terms in the same matrix — this combination is why the course problem
   is harder to get an exact/tight relaxation on than the cited works.

## 3. The initial pulse: linear chirp

Defined as `x0[n] = exp(i * pi * n^2 / N)`. Instantaneous frequency `f(n) = n/N`, linearly increasing
(wrapped into `[-0.5, 0.5)`). Classical radar choice (good range resolution after matched filtering,
constant modulus, and a reasonable "no prior information" guess spreading energy uniformly across the
band). See `linear_chirp_en.md` for the full writeup used in the slides.

**Why it is weak here**: it is identical across every instance of a given `N` and completely ignores
`A` — it does not know where the quiet regions of the time–frequency plane are. Measured objective
values on the public B/C instances sit around 0.9–1.0 for the raw chirp (no optimization), i.e.
roughly the statistical average interference level — no structure exploited at all.

## 4. Key mathematical structure

### 4.1 PCA / Rayleigh-quotient connection

Treating each interference source `c_i` as a data point, `A = sum_i c_i c_i^H` is (up to scaling) a
covariance matrix, and `x^H A x = sum_i |c_i^H x|^2` is the variance of the data projected onto
direction `x`. We want the direction of **minimal** variance — the *minor* component, i.e. the
eigenvector of the smallest eigenvalue — analogous to PCA but minimizing instead of maximizing, and
with the extra per-entry unimodular constraint (which is what makes it hard; unconstrained it would be
a trivial Rayleigh-quotient problem, week 6 material).

### 4.2 Lower bound

For any feasible `x`, `f(x) = x^H A x / N >= lambda_min(A)` (since `||x||^2 = N`). Gives a free,
cheap-to-compute benchmark/"how far from optimal" ruler for slides, since the course does not publish
best-known values. Compute via `scipy.sparse.linalg.eigsh(A, k=1, which='SA')`.

### 4.3 When is the SDP relaxation (`X = xx^H` relaxed to PSD `X` with `X_nn=1`) tight (rank 1)?

- **Few sources (`M << N`)**: then `rank(A) <= M`, problem lives in a small subspace — more likely to
  have/approach exact recovery. Relevant mainly for type A (`N=64`, `M=17`).
- **(Near-)circulant `A`** (stationary long-tone interference with near-constant envelope): eigenvectors
  approach Fourier modes, which already have constant modulus — relaxation nearly tight "for free,"
  and this is also exactly why the min-eigenvector initialization (§5.1) works especially well on
  long-tone-dominated instances.
- **General case (types B/C/D, thousands of sources, mixed burst/tone/chirp structure)**: relaxation
  is generically *not* tight. Pataki's theorem guarantees an optimal SDP solution of rank
  `r* <= ceil(sqrt(2N))` given `N` equality constraints (our `X_nn=1`, n=1..N) — much less than `N`,
  but not 1 in general.
- **Rounding when not rank 1**: (a) deterministic — leading eigenvector of `X` (best rank-1
  approximation, Eckart–Young), phase-project; (b) randomized — sample `g ~ CN(0, X)`, phase-project,
  repeat many times, keep best (matches the classic `pi/4`-type guarantees cited above for the
  maximization UQP).
- **Scaling to N in the thousands**: full SDP (`N^2` entries in `X`) is infeasible within seconds at
  N=2048–4096. Use **Burer–Monteiro**: factor `X = V V^H`, `V` is `N x r` with `r << N` (Pataki's bound
  suggests `r ~ sqrt(2N)`, but `r=8–16` is a reasonable practical starting point and is known
  empirically/theoretically (Boumal–Voroninski–Bandeira) to avoid spurious local minima with high
  probability for this problem class). Update rule is the exact vector generalization of PMLI: each
  row of `V` gets phase-normalized (or, more precisely, `V`-row-updated via the same majorizer logic),
  costing `O(N^2 r)` per iteration instead of `O(N^2)`. Recommended as a *bonus/side experiment*, not
  the core solver — see §7.

## 5. Initialization strategies (cheap, to be run as a multi-start portfolio)

### 5.1 Minimal eigenvector of `A`

Compute `lambda_max(A)` via `eigsh(A, k=1, which='LA')` (needed anyway for the power/MM baseline),
then power-iterate on `lambda_max*I - A` to get the eigenvector of `lambda_min(A)`, then phase-project
(`x = v / abs(v)`). Cheap (`O(N^2)` per iteration of the inner power iteration, same cost as one
matrix-vector product), directly uses `A`'s structure unlike the chirp. Works best when `A` is
(near-)circulant (long-tone-dominated instances, see §4.3).

### 5.2 Single "quietest tone"

Using only the analytic per-source parameters already in `param` (`freq`, `tau`, `width`, `chirp`,
`amp` — no FFT on `A` needed), build an approximate frequency-occupancy curve
`g(f) = sum_i amp_i^2 * exp(-0.5*((f - freq_i)/bw_i)^2)` with `bw_i = 1/(2*pi*width_i)` (uncertainty-
principle bandwidth of each source's Gaussian envelope), then set
`x0[n] = exp(i * 2*pi * f_star * n)` with `f_star = argmin g(f)`. Already exactly feasible
(`|x_n|=1`), essentially free to compute (`O(K)`, not `O(N^2)`). Main weakness: ignores time
localization — only directly helps against long-tone (stationary) interference, not bursts or chirps.

### 5.3 "Quiet path" through the time–frequency map (dynamic programming)

Build the full time–frequency interference-density grid (same construction used for the project's
time–frequency heatmap figure: for each source, a Gaussian envelope in time times its instantaneous
frequency `freq_i + chirp_i * n`), then run a shortest-path/DP over a discretized `(time, frequency)`
grid to find an instantaneous-frequency schedule `f(n)` that threads through the quiet regions, with a
smoothness penalty on large frequency jumps (to keep the resulting pulse "chirp-like" rather than
erratic). Convert to phase via `phase(n) = 2*pi*cumsum(f(n))`, then `x0 = exp(i*phase)`. Cost: `O(K +
N * n_freq_bins)`, negligible relative to `O(N^2)` matrix operations. A genuinely original idea distinct
from all other proposed algorithms (graph/DP based, not gradient- or eigen-based).

### 5.4 Portfolio

Run several initializations as the candidate pool for the multi-start pipeline (§7):
`[param.x0 (chirp), init_eigvec(A), init_quiet_tone(param), init_quiet_path(param), random unimodular x (small N only)]`.

## 6. Candidate optimization algorithms

| Algorithm | Per-iteration cost | Step rule | Monotonic? | Notes |
|---|---|---|---|---|
| GD on phases (`x=exp(i*theta)`) with Armijo backtracking (course baseline 1) | `O(N^2)` + backtracking tries | gradient step, line search | only if backtracking succeeds | `grad_theta = (2/N) Im(conj(x) * (Ax))` |
| Power/MM: `x <- phase((lambda_max I - A) x)` (course baseline 2 = PMLI) | `O(N^2)` | closed form | always (MM guarantee) | `lambda_max` via `eigsh` once up front |
| **Cyclic coordinate descent (Gauss–Seidel style)** | `O(N^2)` per full sweep (incremental `Ax` update, `O(N)` per coordinate) | exact per-coordinate minimizer `x_n <- -r_n/|r_n|`, `r_n = (Ax)_n - A_nn x_n` | always, and exact per coordinate (stronger than MM's majorizer bound) | connects to week-1 Gauss–Seidel; randomize sweep order each pass; use `conj(A[n,:])` instead of `A[:,n]` for cache-friendly contiguous access (A is Hermitian) |
| **L-BFGS** (quasi-Newton, `scipy.optimize.minimize(method='L-BFGS-B')`) | `O(N^2)` (one gradient eval) + `O(m*N)` overhead (`m`=memory, default 10) | approximate-Hessian direction + Wolfe line search | not guaranteed each step, but typically far fewer iterations to converge | reuses the same `grad_theta`; must implement a `callback` that raises an exception once the time budget is hit (scipy has no native `max_time`) |
| **Gershgorin-weighted MM** (own idea, generalizes baseline 2) | `O(N^2)` | closed form, vectorized: `D` is a per-row diagonal vector instead of scalar `lambda`, `D_n = A_nn + sum_{k!=n} |A_nk|` (Gershgorin row bound) guarantees `D - A` PSD (diagonally dominant) | always | tighter majorizer than global `lambda_max*I` when row "activity" varies a lot across `n` (true here: Gaussian envelopes make some time samples touch far more sources than others) |
| Burer–Monteiro SDP-style refinement | `O(N^2 * r)`, `r~8-16` | row-wise vector generalization of the power/MM update | always (same MM argument, applied per row of `V`) | bonus/side experiment; useful mainly to characterize *when* the SDP relaxation is near-tight (type A, long-tone-dominated instances) — see §4.3 |

## 7. Recommended solver pipeline

```python
def solver(param, max_time):
    budget = 0.9 * max_time
    t0 = time.perf_counter()
    A, N = param.A, param.N

    # 1. Build a small portfolio of cheap initializations
    candidates = [param.x0, init_eigvec(A, N), init_quiet_tone(param)]
    if N <= 1024:
        candidates.append(init_quiet_path(param))

    # 2. Cheap, fast exploration: run Gershgorin-weighted MM from every candidate
    explore_budget = 0.6 * budget
    per_cand = explore_budget / len(candidates)
    best = None
    for x0 in candidates:
        res = run_gershgorin_mm(param, per_cand, x_init=x0)
        if best is None or res.val < best.val:
            best = res

    # 3. Polish the winner with L-BFGS for the remaining time (superlinear local convergence)
    remaining = budget - (time.perf_counter() - t0)
    if remaining > 0:
        res = run_lbfgs(param, remaining, x_init=best.x)
        if res.val < best.val:
            best = res

    return best.x
```

Rationale: Gershgorin-MM is cheap and unconditioned (no backtracking/scipy overhead) — good for cheaply
screening several initializations in parallel-in-time. L-BFGS is more expensive per step but converges
fast near a local optimum — good for the final "last mile" once a good basin has been found. This
combination, plus the informed initializations, is intended to be the primary submitted solver.
Burer–Monteiro / SDP ideas (§4.3) are positioned as a supporting side-experiment for the slides
("when is the relaxation nearly tight"), not part of the core submitted pipeline, given the added
implementation complexity relative to expected gains within the time budget.

## 8. Experiments to run for the slides (interview prep)

1. **Initialization comparison**: objective value after a fixed number of PMLI iterations from each of
   chirp / random / min-eigenvector / quiet-tone / quiet-path, across all four instance types.
2. **Baseline vs. own algorithm convergence curves**: objective vs. wall-clock time for GD, PMLI,
   coordinate descent, Gershgorin-MM, and L-BFGS-polish, on one representative instance per type.
3. **Gershgorin vs. global lambda**: same initialization, compare convergence speed of uniform-`lambda`
   MM vs. row-adaptive-`D` MM — expect the gap to be larger on types B/D (highly variable per-sample
   source density) than on type A.
4. **SDP tightness probe (bonus)**: on a few small/type-A instances, run Burer–Monteiro with a modest
   `r`, inspect the singular value spectrum of `V` to see how close to rank-1 the solution is; contrast
   with a type-B/D instance.
5. **Short vs. long run behavior**: does the solver change strategy between 5s and 20s (e.g., how many
   initializations get explored, whether L-BFGS polish has time to run at all)? This directly answers
   the handout's interview questions ("which properties of an instance changed your solver's
   decision?", "when did your solver lose to a baseline, and why?").

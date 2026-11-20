# O6 diagnosis: why L-BFGS stops early in the long run (N = 2048)

> Investigation only, 2026-11-20. **No solver code was changed.** This file answers the open issue O6
> in `work_process.md`: *"L-BFGS stops early in the long run and leaves time unused."* It is not yet logged
> in `work_process.md`. When it is, it becomes an experiment entry, and O6's suspected cause has to be corrected.

## TL;DR
- **L-BFGS stops because it has converged to a real local minimum.** At the stopping point the gradient has
  fallen by 4 orders of magnitude, and every Hessian eigenvalue is positive.
- **Float32 precision is *not* the cause, so continuing in complex128 is not worth doing.** Continuing for 8 s
  from the stopping point in complex128 (with L-BFGS or with coordinate descent) improves f by only
  0.001–0.003%. That is far below the grader's 0.01% tie rule, so it cannot change the score.
- **What matters is which local minimum the solver reaches.** Two seeds of the same spectral start reach
  minima that are 0.8–2.4% apart, about 1,000× the gain from extra precision.
- **On this Mac the long run returns after about 6 s of its 18 s budget.** That leaves about 12 s idle.
  The spectral start takes about 5.1 s, and L-BFGS converges in under 1 s.
- **Recommendation: a time-adaptive multi-start.** When L-BFGS converges, restart it from the next of the
  spectral candidates we already compute, and stop when the clock runs out. Test iterated local search
  (perturbation kicks) as the challenger.

## 1. Question
In E8 every L-BFGS variant returned early in the long run on B_1 and C_1. The default (spectral start)
returned at 8.7–12.1 s of an 18 s budget, and on D_1 it used the full 18 s. O6 suggested the following cause:
the complex64 gradient runs into float32 resolution, scipy's line search then fails, and the restarts fail in
the same way. This investigation checks that hypothesis, finds out what actually happens, and asks how the idle
time could be used.

## 2. Setup
- **Machine:** Apple M4 Mac, 1 thread (all `*_NUM_THREADS=1`), nothing else of ours running.
  E8 ran on a Windows laptop, which is slower.
- **Instances and seeds:** B_1 and C_1 (N = 2048), seeds 0 and 1. The seed is the random generator of the
  LOBPCG block and of the random mixes in the spectral start. All four runs ran in one process, one after
  another.
- **Script:** `o6_diag.py`, which only reads from `code/`. It is in the session scratchpad for now (§8).
  For each run it does the following:
  1. **Reproduces `v01_lbfgs_spec` on a 20 s run** (deadline 18 s). The steps are
     `portfolio(inits=("spectral",))` with 0.35 of the budget, then L-BFGS in complex64. The L-BFGS loop is
     the same as in `model_v0_1/local_lbfgs.run_lbfgs`: scipy L-BFGS-B, `gtol = ftol = 0`, memory 10, up to
     20 restarts from the best point. The only addition is a log for every scipy call, with its message,
     `nit`, the number of evaluations, f before and after the call, and the time.
  2. **Examines the stopping point:**
     - the exact f in complex128 against the complex64 f;
     - the float32 noise in f (20 random perturbations of 1e-6 rad);
     - the gradient norm and the relative error of the complex64 gradient;
     - the extreme eigenvalues of the Hessian, in complex128 and offline (not timed).
  3. **Continues from the stopping point for 8 s with each of three engines:**
     - L-BFGS in complex128;
     - coordinate descent in complex128 (`run_cd` with the complex128 A);
     - L-BFGS in complex64 again, as a control.

### The Hessian used in step 2
With x = e^{iθ} and f(θ) = x^H A x / N:

    H v = (2/N) [ Re(conj(x) ⊙ A (x ⊙ v)) − Re(conj(x) ⊙ A x) ⊙ v ]

H always has an exact zero eigenvalue along v = 1, because a global phase does not change f. That direction
is projected out. λ_max comes from `eigsh(which="LA")`. The three smallest eigenvalues are found as the largest
eigenvalues of the shifted operator λ_max·I − H, which Lanczos handles well.

## 3. Results

### 3.1 What L-BFGS does in the long run
| run | start (chosen, f) | start ends at | L-BFGS returns at | scipy calls | evals | first scipy call |
|---|---|---|---|---|---|---|
| B_1 seed 0 | mix4, 0.2032 | 5.1 s | **6.1 s** | 21 | 1584 | 1289 it, 0.85 s → 0.0129469, "REL. REDUCTION OF F" |
| C_1 seed 0 | mix8, 0.2066 | 5.1 s | **6.0 s** | 21 | 1419 | 1095 it, 0.73 s → 0.0116133, "REL. REDUCTION OF F" |
| B_1 seed 1 | mix2, 0.2040 | 5.1 s | **6.4 s** | 21 | 2184 | 1102 it, 0.72 s → 0.0135779, "REL. REDUCTION OF F" |
| C_1 seed 1 | mix2, 0.2008 | 5.1 s | **5.9 s** | 21 | 1305 | 1012 it, 0.67 s → 0.0115222, "ABNORMAL" |

- **The first scipy call does almost all the work** and converges in about 0.7–0.85 s. With `ftol = 0`,
  "RELATIVE REDUCTION OF F <= FACTR·EPSMCH" means that f stopped decreasing altogether. "ABNORMAL" means
  that the line search failed.
- **In 3 of the 4 runs the 20 restarts gain nothing.** Each one does 0–1 iterations and 11–21 evaluations,
  about 10 ms. Then `max_restarts` is used up and the solver returns.
- **There is one exception, B_1 seed 1.** The first restart, with fresh memory, ran another 543 iterations
  and lowered f from 0.0135779 to **0.0132591 (−2.3%)**. So the first "convergence" can be premature, and one
  restart with reset memory is sometimes worth having. The later restarts in that run gained nothing.
- **Time not used: about 12 s of 18 s** on this machine. In E8, on the Windows laptop, it was 6–9 s. The
  evaluation counts are similar on both machines (E8: 1280–2490), so only the machine speed differs.
- The chosen start was always a **random mix** in the bottom eigen-subspace (`mixK`), never a single
  eigenvector.

### 3.2 Is the stopping point a local minimum?
| run | f64 at stop | ‖∇f‖ at start → at stop | Hessian λ_max | 3 smallest Hessian eigenvalues (zero mode removed) |
|---|---|---|---|---|
| B_1 s0 | 0.012946870 | 2.28e-2 → **3.96e-6** | 7.51e-3 | 6.4e-7, 1.2e-6, 2.6e-6 |
| C_1 s0 | 0.011613325 | 2.26e-2 → **4.18e-6** | 5.86e-3 | 1.5e-6, 1.9e-6, 2.3e-6 |
| B_1 s1 | 0.013259115 | 2.31e-2 → **5.58e-6** | 7.52e-3 | 5.1e-7, 1.3e-6, 1.9e-6 |
| C_1 s1 | 0.011522157 | 2.35e-2 → **3.56e-6** | 5.83e-3 | 2.4e-7, 1.8e-6, 2.8e-6 |

- The gradient has fallen by a factor of about 5,000. All the Hessian eigenvalues are positive, so the stopping
  point is a **local minimum, not a saddle point.**
- **The minimum is very flat.** The smallest curvature is about 1e-7 to 1e-6, against a largest curvature of
  about 6e-3, a ratio of about 10⁴. This fits the ill-conditioning described in D3.

### 3.3 Is precision the bottleneck?
| run | float32 noise in f (std) | f32 − f64 | relative error of the float32 gradient |
|---|---|---|---|
| B_1 s0 | 3.4e-9 | −1.1e-8 | 1.7e-3 |
| C_1 s0 | 3.7e-9 | −1.1e-8 | 1.5e-3 |
| B_1 s1 | 3.1e-9 | −7.6e-9 | 1.2e-3 |
| C_1 s1 | 4.0e-9 | −3.9e-9 | 1.8e-3 |

**Continuing for 8 s from the stopping point** (the values are exact complex128 f):

| run | at stop | L-BFGS complex128 | CD complex128 | L-BFGS complex64 (control) | relative gain |
|---|---|---|---|---|---|
| B_1 s0 | 0.012946870 | 0.012946707 | 0.012946707 | 0.012946870 | 1.3e-5 |
| C_1 s0 | 0.011613325 | 0.011613213 | 0.011613213 | 0.011613325 | 1.0e-5 |
| B_1 s1 | 0.013259115 | 0.013258900 | 0.013258900 | 0.013259115 | 1.6e-5 |
| C_1 s1 | 0.011522157 | 0.011521856 | 0.011521860 | 0.011522157 | 2.6e-5 |

- **Complex128 does unlock a little more descent, but only 0.001–0.003%.** The grader counts values within a
  relative 1e-4 (0.01%) as ties (`common/points.py`), so this gain is **4–10× below anything that can change
  the score.**
- **L-BFGS in complex128 also stalls.** Its whole gain comes within the first second, and f is the same at 1 s
  and at 4 s. Its restarts end with "ABNORMAL" again.
- **CD in complex128 reaches the same value** but keeps creeping down by about 1e-8 per sweep, which is useless.
- **The complex64 control gains exactly 0**, as expected.
- **Conclusion: O6's cause (float32 resolution) is right about the mechanism but wrong about what matters.**
  Precision does end the descent a little early, but what is left in this basin is negligible.

### 3.4 Different seeds reach different minima
| instance | seed 0 | seed 1 | difference |
|---|---|---|---|
| B_1 | 0.012947 | 0.013259 | **2.4%** |
| C_1 | 0.011613 | 0.011522 | **0.8%** |

The only difference between the two seeds is the random LOBPCG block and the random mixes. That alone moves the
final value by 0.8–2.4%: about 100× the tie threshold, and about 1,000× the gain from extra precision. This
matches the repeat spread of 3–15% in E8. **On N = 2048 the remaining gain is in finding better minima, not in
refining one.**

## 4. Answer to O6
- **Why L-BFGS stops:** it converges to a flat local minimum in about 1,000–1,300 iterations, which takes
  0.7–0.85 s on this Mac at N = 2048. After that, the restarts from the same point find no descent, and the
  solver returns once its 20 restarts are used up.
- **Why D_1 does not stop early:** an iteration costs about 4× as much at N = 4096, so 18 s is not enough to
  reach that point. D_1 still uses its full time.
- **Why it matters:** in the long run (and maybe in the short run too, §6) the solver hands back about 12 s
  that could be spent looking for a better minimum.

## 5. Options
| # | option | expected value | evidence and comments |
|---|---|---|---|
| 1 | Continue in complex128, or polish with CD in complex128 | **none** (≈ 0.002%) | Measured in §3.3. Below the tie rule. **Ruled out.** |
| 2 | **Multi-start from the spectral candidates we already compute** | **high** | `spectral_start` already builds 12 candidates (4 eigenvectors + 8 random mixes) and passes only the best one on. The other 11 cost nothing more. One L-BFGS solve takes about 1 s here, so 12 s of spare time fits about 10 more. More mixes are almost free, since the expensive LOBPCG step is shared. §3.4 shows that the start decides the basin. |
| 3 | Iterated local search: perturb the best point, rerun L-BFGS, keep the better result | medium–high | Explores the neighbourhood of a good basin. The kick size has to be tuned: too small falls back into the same minimum, too large throws away the good structure. |
| 4 | Higher init_frac in the long run (better LOBPCG) | low | E6 found the long run flat over 0.1–0.5. A better start only changes which basin we land in, and option 2 does that more directly. |
| 5 | Keep 1–2 restarts, drop the other 18 | about 0.1 s | Cosmetic, but it should be part of option 2 or 3. One memory-reset restart is worth keeping (−2.3% on B_1 seed 1, §3.1). |

## 6. Recommendation
**Option 2 is the main change, with option 3 tested against it in the same experiment.**

- **The control flow.** Run L-BFGS from the best candidate, with one memory-reset restart. When it converges,
  move to the next candidate. A candidate is an unused eigenvector or random mix, ordered by its starting f,
  or a fresh random mix in the bottom subspace. Repeat until the clock runs out, and keep the best point overall.
- **Why option 2 first:**
  1. **It is cheap.** The expensive part (LOBPCG) is computed once and shared.
  2. **It reuses existing code.** `spectral_start` already generates the candidates.
  3. **It is easy to explain in the interview:** "randomized rounding in the bottom eigen-subspace, with each
     rounded point refined by L-BFGS."
  4. **It adapts to any machine on its own.** It needs no branch on `max_time` or on `param.kind`. On D it does
     nothing, because L-BFGS never converges there. If the grader's CPU is fast enough for the short run on
     N = 2048 to converge early as well, it kicks in there automatically.
- **Check the short run as well.** On this Mac, L-BFGS converges in about 1 s at N = 2048, and the short run
  gives it about 2.9 s. So the short run probably leaves time unused here too, but this was not measured.

## 7. Proposed next experiment (E9)
- **Question:** does a time-adaptive multi-start (option 2) or iterated local search (option 3) beat the
  current single L-BFGS run on N = 2048, in the long run and in the short run?
- **Setup:**
  - B_1 and C_1, both runs, 3 seeds, all variants back to back in one session, every second repeat in
    reverse order.
  - Variants:
    - (a) current `v01_lbfgs_spec`;
    - (b) option 2, multi-start over the spectral candidates;
    - (c) option 3, ILS with 2–3 kick sizes.
  - D_1 long and short with (a) and (b), to confirm that nothing changes there.
- **Log for every run:**
  - the return time;
  - the number of local solves;
  - f after every local solve;
  - scipy's stop messages.
- **Conclusion to draw:** adopt (b) or (c) only if its gain clearly exceeds the repeat spread. Then record a
  new decision (D16), and close O6 in `work_process.md`.

## 8. Files and limitations
- **Files.** The script and the raw results are in the session scratchpad, which is not durable. Copy them
  to `code/experiments/` and `code/results/` before relying on them:
  - `/private/tmp/claude-501/-Users-leeron-Desktop-Optimization-radar-package/9c2daa93-0b15-42b3-9554-d1302126e67e/scratchpad/o6_diag.py`
  - `/private/tmp/claude-501/-Users-leeron-Desktop-Optimization-radar-package/9c2daa93-0b15-42b3-9554-d1302126e67e/scratchpad/o6_diag.json`
  - `/private/tmp/claude-501/-Users-leeron-Desktop-Optimization-radar-package/9c2daa93-0b15-42b3-9554-d1302126e67e/scratchpad/o6_diag.log`
- **Limitations:**
  - One machine (Mac M4) and 2 seeds per instance. The orders of magnitude are clear: about 0.002% from
    precision against about 1–2% between basins. The exact timings will differ on the grader.
  - The Hessian eigenvalues come from Lanczos at tol 1e-6. They show that the smallest curvatures are
    positive and of order 1e-7 to 1e-6, not their exact values.
  - The short run was not measured.
  - Neither A nor any D instance was examined.

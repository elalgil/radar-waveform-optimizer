# Research Status Review & Next-Stage Roadmap (2026-11-21)

**Project:** Optimization 67731 Mid-Semester Project — Topic 2: Radar Waveform Design (`radar`)

> **Corrections (2026-11-21, elalgil, checked against `work_process.md`).** This review was written from the log up to
> E12 / D18 and does not include E13, E14 or D19. Read the points below with these corrections:
> 1. **Direction 1 (LOBPCG plateau cap) was already tested and rejected in E13.** Capping the spectral start at 200
>    block products lost on 8–9 of 15 instances, by 7–30% on C. `f_start` had plateaued, but a longer LOBPCG still
>    gives a better subspace, and L-BFGS from it ends in better basins. So `f_start` is not a valid stopping signal.
>    Only a variant that stops on subspace convergence (Ritz residuals) is untested, and it is ranked last in Track A.
> 2. **§2, long run:** the team decided on 2026-11-20 to keep D17, without the `relax_rand` gate (E12: ≥ 10 s idle
>    occurred at only 4 of 51 points). §2 recommends adding that gate, but it is not part of the current solver.
> 3. **§2 / Track A base:** the base is **D19** (D17 plus SDR multistart when ≥ 100 solves fit; E13, E14), not D17
>    alone. It lives in `code/model_v0_1_1`, a copy of `model_v0_2` (D20), because D19 needs v0.2's `after.py`.
> 4. **O7 in v0.1:** v0.1's pipeline has no "improve, then retry" logic, so O7 there is at most a ~2e-6 relative
>    misranking, below the grader's 1e-4 tie. The fix is ported (D20), but it does not move scores.
> 5. **Direction 2, "priority target D 5 s":** D is limited by how many iterations fit. Batching B trajectories
>    divides the iterations each one gets by about B/2.7 (S0), so batching should help B/C long and small N more
>    than D short. Track A3 starts with a go/no-go micro-benchmark for that reason.
>
> **Later results (2026-11-23, elalgil):**
> 6. **Direction 3b (maxcor) was tested in E17: negative.** No m ∈ {20, 40, 80} beats m = 10 by the pre-registered
>    rule in either run; m changes which minimum L-BFGS lands in (per-seed spread 6–13%), and m = 80 costs ~18%
>    of the evaluations. Track A1 is closed.
> 7. **Track B's integration criterion was met by E16** (eytanezer, M4): a cheap `relax_spec` (rank-2 relaxation
>    warm-started from the spectral candidates, 200 block products, one polish per round) beats `starts` from
>    R = 3 s. It supersedes §2's `relax_rand` gate at R ≥ 10 s. D21 ports it into v0.1.1 as the default, behind
>    `regime.choose_after` (D19's SDR path is kept when ≥ 100 solves fit), conditional on the E18 re-check.
>    **E18 (2026-11-23) failed its pre-registered rule, so the default is D19 again.** Where D21 actually ran
>    relax_spec it gained +2.05% in the long run (26 of 28 changed points better); the failures were on points
>    where both arms ran the same code (timing noise). D21 stays proposed, pending a noise-aware re-check (E18b).
>    **E18b (2026-11-23) passed, so D21 is the v0.1.1 default** (+4.74% where it acts in the long run, 11/2/0
>    instances, with a same-code A/A control).
>    Track B's remaining items (phase-sweep rounding, CCCP, the threshold re-test) now compare against
>    `relax_spec`, not `relax_rand`.
> 8. **Survey idea 1 (window LNS) was closed by E15:** x* is window-optimal up to N/4, so escaping needs global moves.
> 9. **Direction 3a (`param.S` candidate starts when J > 0) was tested in E19: negative** (2026-11-23). The wanted
>    term is part of A, so the spectral start already points along the wanted signals, and better (C_1: wanted
>    candidate f 0.79 vs spectral 0.20); the gain on affected points (+0.13% / +0.23%) equals two identical runs.
>    With E17, Direction 3 is closed. Track A's remaining item is A3 (batched multi-start).

**Scope:** Review of progress through `E12` / `D18`, best-so-far solver configurations ($5\text{ s}$ & $20\text{ s}$), theoretical analysis of MM and simplex mirror descent (Lecture 6 / Recitation 6), and the roadmap for `model v0.1.1`, `model v0.2.1`, `NOTES.md`, and the interview slides.

## 1. Review of Work Process

Your experimental methodology is already at an interview-ready standard—crucial given that $80\%$ of the grade evaluates understanding, experimental rigor, and reasoning. Key methodological strengths include pre-registering decision rules before `E12`, building held-out synthetic and mixed-type instances (`H1–H8`) to guard against overfitting to the 12 public instances, verifying gradients via finite differences (`V1`), inspecting the $\theta$-Hessian at stall points (`E9b`), and refusing to accept a surface-level explanation in `E11` until `E11b` uncovered the true root causes.

### What Worked Best

* **Global Optimality Certificate on Type A (`E4`, `D6`):** Proving via the dual certificate ($A - \text{Diag}(y) \succeq 0$) that both baselines reach the global optimum on `A_1–A_3` in milliseconds prevented wasted effort and established that every group will tie on Type A.
* **Hardware-Aware Engineering (`D10`, `D11`):** Switching matvecs to `complex64` cut per-iteration cost roughly in half, and chunking LOBPCG (`lobpcg_timed`) eliminated the severe budget overshoots (`O1`) without losing start quality.
* **Spectral Start + L-BFGS (`D14`, `D15`):** Moving from GD to L-BFGS directly targeted the core difficulty of B/C/D—severe ill-conditioning ($\lambda_{\max} \approx 10\text{--}14$ vs. active curvature $\sim 0.01\text{--}1$)—yielding $17\%$ to $48\%$ gains over the GD baseline and up to $47\%$ over Stage 1 on `D_1` short.
* **Diagnosing the `float32` Stall (`E9`, `E9b`, `E10`):** Identifying that L-BFGS stops early on $N = 2048$ because `float32` rounding triggers SciPy's `ftol` stopping test, and proving that `complex128` polish + multi-start exploration (`starts`) improves over `D15` by $2.09\%$ (short, 8/9 instances) and $3.41\%$ (long, 9/9 instances).
* **Root-Cause Diagnosis of Rank-2 (`E11b`, `E12`):** Showing that `E11`'s $0.00\%$ rank-2 result came from unconverged Riemannian GD (17–18 steps barely leaving the saddle) plus the `O7` mixed-precision comparison bug—rather than a failure of Boumal's theorem—turned a negative result into a real finding (`relax_rand` beating `starts` by $+3.70\%$ at $R = 10\text{ s}$).

### What Didn't Work (and Why It Strengthens the Slides & Interview)

* **Stage-1 SDR Start Before GD (`E1–E3`, `D9`):** On Type D, only 4–20 Burer–Monteiro iterations fit in the start budget, causing it to lose to spectral + GD everywhere.
* **Coordinate Descent & Gershgorin MM (`V3`, `E7`, `E8`):** CD suffered from Python sweep overhead ($9\text{--}13\text{ ms}$/sweep vs. $2.9\text{ ms}$/matvec) and lost to L-BFGS both standalone and as a warm-up. Gershgorin MM had $D_n / \lambda_{\max} \approx 4.3\text{--}6.5$ on B/C, making its steps roughly $5\times$ shorter than even the power baseline.
* **Directed Local Escapes from $x^*$ (`E11`, `E11b`, `E12`):** Certificate-guided kicks ($+0.89\%$) and random-window kicks ($+0.14\%$) lost to blind multi-start ($+3.04\%$). Even when the rank-2 relaxation was properly solved in `E12`, starting from a random point (`relax_rand`) beat lifting from $x^*$ (`relax_lift`) at every budget because the relaxation is too loose ($77\%+$ below $f^*$ on B) for the descent to remain meaningfully local to $x^*$.
* **Random Perturbations ($\sigma = 1\text{ rad}$) at Equal Budget (`E12`):** Consistently lost to `starts` ($-1.58\%$ to $-1.78\%$), especially on Type C ($-4\%$ to $-7\%$).

## 2. Best Solver Configuration So Far ($5\text{ s}$ vs. $20\text{ s}$)

While the formally frozen default in `work_process.md` is `v01_lbfgs_spec` (`D15`), the **strongest evidence-backed configuration built so far** is **`v01_spec_f64_starts` (proposed `D17`) with the `O7` exact-reevaluation fix from `model_v0_2` applied**.

| Trial | Best Configuration So Far | Evidence & Rationale |
| ----- | ----- | ----- |
| **$5\text{ s}$ (Short Run)** | Spectral start (`init_frac = 0.35`, `lobpcg_timed`) $\to$ L-BFGS (`complex64` $\to$ `complex128` on stall, `O7` fix) $\to$ `starts` if time remains | In `E10`, improved by $-2.09\%$ over `D15` on 8/9 B/C/D instances on a fast CPU (M4) where `complex64` stalls at $2.5\text{--}2.9\text{ s}$ on B/C. On slower CPUs (Windows laptop in `E11`), L-BFGS uses all $4.5\text{ s}$ and the leftover stage never triggers (zero overhead). |
| **$20\text{ s}$ (Long Run)** | Same core (`v01_spec_f64_starts` + `O7` fix), plus `relax_rand` if leftover time $R \ge 10\text{ s}$ (otherwise `starts`) | In `E10`, `starts` beat `D15` on 9/9 instances ($-3.41\%$ mean; $-6.3\%$ to $-8.5\%$ on C). Adding the pre-registered `E12` gate ($R \ge 10\text{ s} \implies$ `relax_rand`, $+3.70\%$ over `starts` on 14/17 public + held-out instances) is strictly stronger whenever the grading CPU leaves $\ge 10\text{ s}$. |

### Immediate Structural Catch (Linking `E5`, `E9b`, and `E12`)

On $N = 2048$ in the $20\text{ s}$ run, `init_frac = 0.35` spends $\sim 5.1\text{ s}$ **on LOBPCG**, even though `E5` showed `f_start` on `B_1` already plateaus by $1.2\text{ s}$ ($0.200\text{--}0.204$ at $1.2\text{ s}$ vs. $4.9\text{ s}$). That wasted $3\text{--}4\text{ s}$ is a primary reason only 4/51 points in `E12` had $R \ge 10\text{ s}$ idle time. Capping LOBPCG near its plateau directly unlocks more exploration runs and pushes more instances into the `relax_rand` regime.

## 3. Why MM Underperformed — and Can the Simplex Trick Help?

### Why MM Was Ineffective (Geometry, Not Timing)

MM did not underperform due to implementation overhead; it failed because **global curvature majorizers are far too loose for this spectrum**. As emphasized in Lecture 6, MM requires a surrogate that is both tight enough to make progress and easy enough to minimize.

* On B/C/D, $\lambda_{\max}(A) \approx 10\text{--}14$, whereas the $\sim 10\%$ quiet subspace has eigenvalues $< 0.01$ — a curvature ratio of $10^3\text{--}10^4$.
* Power-method MM majorizes $x^H A x$ via the isotropic bound $M = \lambda_{\max} I$, reducing to projected gradient descent with fixed step $1/\lambda_{\max}$, which is orders of magnitude too small along quiet directions.
* Gershgorin MM uses a diagonal bound $D \succeq A$, but dense interference makes row sums huge ($D_n / \lambda_{\max} \approx 4.3\text{--}6.5$), yielding a surrogate $\sim 5\times$ looser than even the power baseline.
* L-BFGS avoids worst-case global bounds and adapts to local curvature along the active subspace.

### Can Recitation 6's Simplex / Mirror Descent (KL) Trick Help?

Directly applying Recitation 6's probability-simplex mirror descent **will not beat L-BFGS**, for three reasons:

1. **Wrong feasible set:** KL mirror descent operates on the convex probability simplex $S = \{p \ge 0, \sum_i p_i = 1\}$. The radar constraint $|x_n| = 1$ is the nonconvex complex torus.
2. **Projection is not the bottleneck:** Recitation 6 introduces KL divergence to avoid Euclidean projection onto the simplex (itself a subproblem) and obtain a closed-form exponentiated gradient. On the torus, Euclidean projection $\text{phase}(y)_n = y_n / |y_n|$ is *already* closed-form and $O(N)$.
3. **Same curvature bottleneck:** Even if each phase were relaxed to a distribution over $L$ discrete angles on the circle, the safe MM step size for mirror descent still requires $\alpha \le 1/M$ with $\nabla^2 f \preceq M I$, inheriting the exact same $\lambda_{\max}$ slowness.

### Where Lecture 6 & Recitation 6 *Do* Help (Mapped to Our Plan)

Each genuinely relevant idea from Lecture 6 and Recitation 6 maps cleanly to a concrete part of the roadmap below:

* **SQUAREM-Accelerated MM (Sun, Babu & Palomar, 2017 — cited in Recitation 6, Ex. 6.1) $\to$ Direction 2 (`model v0.1.1`):** Accelerates the slow 1-matvec MM fixed-point map $x \leftarrow \text{phase}((\lambda I - A)x)$ without per-trajectory line searches, making it an ideal candidate for BLAS-3 batched multi-start optimization.
* **CCCP / Difference-of-Convex (Lecture 6, §6.1.4) $\to$ Direction 4 (`model v0.2.1`):** Provides the exact MM mechanism for smooth rank-1 promotion inside the rank-2 relaxation by linearizing a subtracted convex rank-1 penalty at each step.
* **Matrix Exponentiated Gradient / Spectrahedron (Recitation 6 KL Mirror Descent analogue) $\to$ Section 6 (Slides & Interview Only):** Rescaling $\tilde{X} = X/N$ puts SDP eigenvalues on the simplex ($\tilde{X} \succeq 0, \text{Tr}(\tilde{X}) = 1$), giving a strong theoretical connection for the interview while explaining why $O(N^3)$ matrix exponentials rule it out at runtime.

## 4. Possible New Research Directions

### Direction 1: Adaptive LOBPCG Early-Stopping / Plateau Cap

* **Hypothesis:** Stopping `lobpcg_timed` early once the best candidate objective improves by less than a relative threshold (e.g., $1\text{--}2\%$ over 2 consecutive chunks) or applying a speed-calibrated soft cap will preserve start quality while freeing $3\text{--}4\text{ s}$ on $N = 2048$ long runs.
* **Expected Impact:** Highest ROI for lowest effort. Directly gives `starts` $\sim 40\%$ more trajectories and makes the $R \ge 10\text{ s}$ `relax_rand` regime reachable on more instances and machines—without branching on `param.kind`.

### Direction 2: BLAS-3 Batched Multi-Start Optimization (Including Batched SQUAREM-MM)

* **Hypothesis:** `S0` showed that `A @ X` with 8 columns costs only $\sim 3\times$ a single matvec ($2.7\times$ cheaper per waveform) because BLAS-3 reuses the $134\text{ MB}$ matrix `A` in cache. Running a batched matrix-level optimizer on $X \in \mathbb{C}^{N \times B}$ ($B \in \{4, 8\}$) can descend 8 diverse basins in parallel before handing the winning 1–2 basins to `complex128` L-BFGS for final polishing.
* **Course Connection (Recitation 6, Ex. 6.1 & `NOTES.md` / `work_process.md` accelerated-MM item):**
  * **Batched SQUAREM-MM** (Sun, Babu & Palomar, 2017, cited directly in Recitation 6) is especially well suited to BLAS-3 batching. Standard power-method MM ($x \leftarrow \text{phase}((\lambda I - A)x)$) is a clean 1-matvec fixed-point map that loses only because its fixed step $1/\lambda_{\max}$ is too conservative. Unlike L-BFGS—whose per-trajectory line searches are awkward to batch across columns—SQUAREM takes two fixed-point map evaluations and extrapolates with a closed-form per-column step size, accelerating 8 trajectories simultaneously via pure `A @ X` calls (with cheap monotonicity safeguards).
  * Benchmark **Batched SQUAREM-MM** head-to-head against **Batched Barzilai–Borwein (BB) on phases** and **Batched Riemannian/Nonlinear CG** as the parallel basin-exploration engine.
* **Expected Impact:** One of the few algorithmic levers capable of delivering a step-change improvement on **Type D short ($5\text{ s}$)**, where only $\sim 200\text{--}250$ sequential matvecs fit, while directly connecting our solver to the course's MM material.

### Direction 3: Wanted-Signal Starts (`param.S` when $J > 0$) + L-BFGS Memory (`maxcor`) Tuning

* **Hypothesis:**
  1. Type C showed the largest multi-basin spread in `E10`/`E11` (up to $20\%$ spread; `starts` gained $-6.3\%$ to $-8.5\%$ on C). Adding cheap candidates built from `param.S` whenever `param.J > 0` (e.g., $\text{phase}(s_j)$, bottom eigenvectors of $A$ projected onto $\text{span}(S)$, or combinations of $s_j$) directly targets C and mixed C+D instances (`H5`) using instance properties only.
  2. SciPy L-BFGS currently uses the untuned default `maxcor = 10` (`D14`). Since each matvec is $O(N^2)$ while L-BFGS vector work is only $O(mN)$, testing $m \in \{20, 40, 80\}$ is nearly free per iteration and can meaningfully accelerate convergence under condition numbers of $\sim 10^4$.

### Direction 4: Closing the "Loose Relaxation" Gap in Rank-2 (Deterministic Rounding + CCCP Continuation)

* **Hypothesis:** `E12` showed `relax_rand` already beats `starts` at $R = 6\text{ s}$ ($+2.22\%$) and $R = 10\text{ s}$ ($+3.70\%$) using blind Gaussian rounding. Two upgrades can improve its efficiency at smaller budgets ($3\text{--}6\text{ s}$) and on Type D:
  1. **Deterministic Phase-Sweep Rounding:** For $Y \in \mathbb{C}^{N \times 2}$, every unit direction $g \in \mathbb{C}^2$ (up to global phase) is parameterized by two angles: $g(\alpha, \phi) = [\cos\alpha, e^{i\phi}\sin\alpha]^T$. Evaluating a deterministic grid of 16–32 directions via a single cheap BLAS-3 product `Y @ G` replaces noisy random draws and lets us pick diverse, low-objective basins to polish.
  2. **Smooth Rank-1 Continuation via CCCP / Difference-of-Convex (Lecture 6, §6.1.4):** Because the unconstrained rank-2 optimum is far from rank-1 ($\sigma_2 / \sigma_1 \approx 0.89\text{--}0.99$ in `E11b`), formulate a difference-of-convex penalized objective:
     $$F_\gamma(Y) = \frac{1}{N}\text{Tr}(Y^H A Y) - \gamma \, g(Y)$$
     where $g(Y)$ is a convex rank-1 promotion term (e.g., $\|Y^H Y\|_F^2$ or equivalently penalizing $\|y_2\|_2^2$ under gradual continuation of $\gamma$). Linearizing the subtracted convex term $-g(Y)$ at $Y^{(k)}$ directly applies Lecture 6's CCCP majorization step, pulling $Y$ smoothly toward a high-quality rank-1 manifold before rounding.

### Direction 5: Second-Order / Preconditioned Local Solvers (Diagonal Preconditioning & Truncated Newton)

* **Hypothesis:** `E9b` already verified the exact $\theta$-Hessian-vector product $Hv$ at the cost of one matvec, and the exact diagonal of $A$ is free ($O(N)$). The diagonal of the $\theta$-Hessian is:
  $$H_{nn} = \frac{2}{N}\big(A_{nn} - \text{Re}(x_n^* (Ax)_n)\big)$$
  which requires zero extra matvecs once $Ax$ is available. Testing diagonal preconditioning for CG/L-BFGS or Hessian-free Newton-CG (`scipy.optimize.minimize(..., method="trust-ncg")`) during the `complex128` polish or on Type D could outperform unpreconditioned L-BFGS.

## 5. Recommended Development Roadmap

To keep experiments clean, reproducible, and comparable back to back (per `D18` and the anti-overfitting principles in `work_process.md`), split upcoming work into three development tracks plus a dedicated interview/theory track:

### Track A — `model v0.1.1` (Main Production Branch)

* **Baseline for `v0.1.1`:** Start from the best-so-far configuration for both $5\text{ s}$ and $20\text{ s}$:
  * Core pipeline: `v01_spec_f64_starts` (`D17`) + the `O7` exact-reevaluation fix (re-evaluate incumbents in `complex128` when switching precision and before accepting exploration candidates).
  * Verify on all 12 public instances with `test_solver.py` (confirming Type A remains at its certified global optimum and zero late returns).
* **Research & Upgrades to Test in `v0.1.1`:**
  1. **Direction 1:** Adaptive LOBPCG plateau cap / early stopping.
  2. **Direction 3:** `maxcor` sweep ($m \in \{10, 20, 40, 80\}$) + `param.S` candidate starts whenever $J > 0$.
  3. **Direction 2:** BLAS-3 batched multi-start optimizer ($B \in \{4, 8\}$)—benchmarking **Batched SQUAREM-MM** (Recitation 6 / Sun–Babu–Palomar) alongside **Batched BB** and **Batched CG**—feeding the winning basins to `complex128` L-BFGS (priority target: Type D $5\text{ s}$ and $20\text{ s}$).
* **Validation rule:** Every upgrade must pass a pre-registered decision rule across public instances and held-out synthetic instances (`H1–H8`) before becoming the `v0.1.1` default.

### Track B — `model v0.2.1` (Rank-2 Relaxation Research Branch)

* **Focus:** Develop **Direction 4** on top of `model_v0_2`'s `relax_rand` pipeline:
  1. Replace Gaussian rounding with deterministic 2-angle phase-sweep rounding (`Y @ G`) + diversity filtering before L-BFGS polish.
  2. Prototype smooth rank-1 continuation using **CCCP / Difference-of-Convex (Lecture 6, §6.1.4)** inside the rank-2 solve.
  3. Re-test the `E12` leftover-time threshold ($R^* = 6\text{ s}$ vs. $10\text{ s}$) on fresh held-out instances with a tie-aware rule `(b)`, especially after Direction 1 frees more idle time in the $20\text{ s}$ run.
* **Integration criterion:** Merge `v0.2.1`'s improved `relax_rand` into the final submission's long-run leftover stage if it beats `v0.1.1`'s `starts` under the pre-registered rule.

### Track C — Backlog (`NOTES.md` Ideas Queue)

* **Add Direction 5 to `NOTES.md` $\to$ `Ideas queue`:**
  > `- Second-order / preconditioned local solvers (Direction 5): exact theta-Hessian diagonal preconditioning H_nn = (2/N)(A_nn - Re(conj(x_n)*(Ax)_n)) for CG/L-BFGS, and Hessian-free trust-ncg using the E9b Hv product (for D short or complex128 polish).`
* Keep Direction 5 queued behind Tracks A and B so development stays focused on the highest-ROI gains before the December 6 deadline.

## 6. Slides & Interview Theory Connections (Non-Runtime)

Because $80\%$ of the grade is assessed on understanding in the interview, keep a dedicated conceptual slide (or backup Q&A note) connecting our empirical findings directly back to Lecture 6 and Recitation 6:

* **Why Standard MM & Simplex Mirror Descent Are Not Used as the Main Runtime Engine:**
  * Explain the curvature ratio ($\lambda_{\max} \approx 10\text{--}14$ vs. quiet subspace $< 0.01$) that cripples both power-method MM and Gershgorin MM ($D_n / \lambda_{\max} \approx 4.3\text{--}6.5$).
  * Explain why Recitation 6's **KL Mirror Descent on the probability simplex** does not transfer directly to the unimodular torus: Euclidean projection on $|x_n| = 1$ is already closed-form ($O(N)$), and a simplex reformulation still inherits the $1/\lambda_{\max}$ step-size bound.
* **The Spectrahedron Connection (Intentionally Excluded from Runtime):**
  * Rescaling the SDP matrix variable to $\tilde{X} = X/N$ places its eigenvalues on the probability simplex ($\tilde{X} \succeq 0, \text{Tr}(\tilde{X}) = 1$).
  * **Matrix Exponentiated Gradient** (mirror descent with von Neumann entropy) is the exact matrix analogue of Recitation 6's exponentiated gradient—and explains the geometric bridge between simplex mirror descent and our SDP relaxation.
  * **Why excluded from runtime code:** Each step requires a matrix exponential costing $O(N^3)$—the same complexity class as full `eigh`, which already measured $6.0\text{--}7.7\text{ s}$ at $N = 2048$ and $49\text{--}58\text{ s}$ at $N = 4096$ (`S0`), making it infeasible under $5\text{ s}$ / $20\text{ s}$ CPU budgets.
* **Where Course MM Ideas *Did* Enter the Solver:**
  * **Batched SQUAREM-MM** (Recitation 6's Sun–Babu–Palomar reference) tested in `v0.1.1` Direction 2 to overcome the $1/\lambda_{\max}$ slowdown while exploiting BLAS-3 cache reuse.
  * **CCCP / Difference-of-Convex** (Lecture 6, §6.1.4) tested in `v0.2.1` Direction 4 to bridge the loose rank-2 SDP relaxation back toward rank-1 before rounding.
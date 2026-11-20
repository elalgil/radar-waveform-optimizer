# Escaping local minima: research note (2026-11-20, elalgil)

**Question (team):** E10 found that restarting L-BFGS from other starts ("multi-start") is the best use of the
idle long-run time (−3.4%). A restart throws away the converged point, though. Is there a way to *leave the
current local minimum* instead of starting over?

## 1. Why restarts won so far (our own data)

* A restart is cheaper than it looks. The spectral runners-up already start at f ≈ 0.2, and L-BFGS converges from
  them in ~2–3 s, so 4–7 restarts fit into the idle time (E10).
* The minima differ a lot in quality: seeds end up to 2.1% apart on C_1 (E9), and the gain on C was 6–9% (E10).
* Random kicks are blind. A small kick (σ = 0.1–0.3 rad) always fell back into the same minimum; only σ = 1 rad
  escaped (E10 σ pilot). σ = 1 rad is already close to "a new random start near the old one".

## 2. What the literature offers

Our problem, min xᴴAx over |x_n| = 1, is the **unimodular quadratic program (UQP)**. It is mathematically the
same as **complex phase synchronization**, and the binary special case is **MaxCut**. The relevant results:

| source | idea | applies to us? |
|---|---|---|
| Soltanalian & Stoica, *Designing unimodular codes via quadratic optimization* (IEEE TSP 2014, [arXiv 1303.0152](https://arxiv.org/abs/1303.0152)), course reference | PMLI (= our power baseline) "bypasses some local optima"; **MERIT** gives sub-optimality guarantees | MERIT is over-parametrized and slow: the authors say it is slower than local methods, and it was shown at small N only ([MERIT page](https://user.it.uu.se/~mojso279/MERIT/applications.html)). Not feasible at N = 2048–4096 in seconds. |
| De Maio et al. 2008 / Aubry et al. 2014 (course references) | SDP relaxation + rank-one decomposition / randomization | Tight only with few constraints. Ours has N, and the bound below confirms it is loose. Tried as a start in stage 1 and dropped (D9). |
| Boumal, *A Riemannian low-rank method for optimization over semidefinite matrices with block-diagonal constraints* ([arXiv 1506.00575](https://arxiv.org/abs/1506.00575)), **"Riemannian staircase"** | At a critical point compute S = C − Diag(multipliers). If S ⪰ 0 the point is globally optimal (Thm 3.3); if λ_min(S) < 0, add a column with S's lowest eigenvector: **strict descent in rank 2** (Thm 3.9, Cor. 3.10). Optimize in rank 2, then reduce the rank again. | **Yes, directly.** This is a *directed* escape from the current point, not a restart. See §3. |
| Bandeira, Boumal, Voroninski, *On the low-rank approach for SDPs arising in synchronization* ([arXiv 1602.04426](https://arxiv.org/abs/1602.04426)); Boumal, Voroninski, Bandeira, NeurIPS 2016 ([arXiv 1606.04970](https://arxiv.org/abs/1606.04970)) | The rank-2 landscape has few or no spurious minima, in signal-plus-noise models | Explains *why* rank 2 helps. The guarantees are for planted models, not our general A. |
| Burer, Monteiro, Zhang, *Rank-two relaxation heuristics for MAX-CUT* (SIAM J. Optim. 2002; [record](https://dblp.uni-trier.de/rec/journals/siamjo/BurerMZ02.html)), "CirCut" | Optimize angles (our θ parametrization) in a rank-2 relaxation, round, perturb and repeat. Better in practice than Goemans–Williamson rounding. | Same structure as ours. Supports "optimize in rank 2, round, polish". |
| Penalty + homotopy for constant-envelope waveforms ([arXiv 2403.06185](https://arxiv.org/abs/2403.06185)) | Enforce the modulus constraint gradually (small → large penalty) and follow the solution path; "greatly enhances" results over a direct large penalty | A way to *choose a better basin before* L-BFGS, not to escape after. A candidate for the start, not for the idle time. |
| Ramesh & Soltanalian (deep-learning initialization for UQP, [par.nsf.gov](https://par.nsf.gov/servlets/purl/10466154)) | A learned start for MERIT | Needs training data; out of scope. |

## 3. Our own measurement: V4 (`code/experiments/probe_escape_certificate.py`)

At the point where L-BFGS + the complex128 continuation stops (a true local minimum, ‖∇f‖ ≈ 3e-10 to 3e-7):

| instance | f* | λ_min(S) | 5 lowest eigenvalues of S | certified lower bound | escape vector: energy in the top 10% samples |
|---|---|---|---|---|---|
| B_1 | 0.013147 | **−0.0548** | all negative | −0.042 | **65%** |
| C_1 | 0.010855 | **−0.0591** | all negative | −0.048 | **65%** |
| D_1 | 0.011861 | **−0.0477** | all negative | −0.036 | **65%** |

What this shows:
1. **The stuck point is provably not the global optimum** (λ_min(S) < 0), and there are many escape directions:
   at least the 5 lowest eigenvalues are negative.
2. **The escape directions are localized in time.** 10% of the samples hold 65% of the eigenvector's energy. The
   "trap" sits in a few regions of the pulse.
3. **No small rank-1 move escapes** (that is what a local minimum means). The descent exists only in the
   relaxed rank-2 space. This is why random kicks need to be large (σ = 1) and why restarts beat them.
4. The certified lower bound is useless here (negative), because the relaxation is far from tight with N
   constraints. We cannot certify how far from optimal we are.

## 4. Options to escape a local minimum without restarting (best first)

1. **Rank-2 lift escape (Riemannian staircase step), new.** At x*: compute u = the lowest eigenvector of S
   (LOBPCG on S, whose matvec is A v − y ⊙ v, ~0.5–1 s; we already have the timed LOBPCG). Lift to
   Y = [x*, t·u], rows renormalized. Descend in rank 2 for a short budget (our Burer–Monteiro code from stage 1,
   `init_sdr.solve_burer_monteiro`, with V0 = Y). Round back to unimodular: x = phase(Y w) for many w in C² (one
   block product), then L-BFGS from the best.
   * It starts *from the current solution* and moves in a direction the theory guarantees is downhill.
   * The next eigenvectors (u2, u3, …) give further tries.
2. **Certificate-guided local kick, new.** The cheap cousin of option 1: perturb the phases only where |u_n| is
   large (the 10% of samples holding 65% of the escape energy), for example x_n ← phase(x_n + t·u_n). Then
   L-BFGS. It targets exactly the trapped region, instead of a random window or the whole pulse.
3. **CirCut-style rank-2 basin hopping.** Run the kicks in the rank-2 relaxation (perturb Y, descend, round),
   not in rank 1, which keeps more of the structure.
4. **Homotopy start** (penalty continuation from the relaxed eigenvector). A better *initial* basin. It targets
   the start, so it belongs to the main stage, not the idle time.
5. Not recommended: MERIT (too slow at our N), the full SDP (N² unknowns, and loose anyway), and noise injected
   *during* L-BFGS (it breaks L-BFGS's curvature memory; discussed in chat 2026-11-20).

## 5. Proposed experiment E11 (design only, not implemented)

**Paired design from frozen stuck points:**
* For each of the 9 B/C/D instances × 4 seeds × both run lengths, run the main stage once (spectral + L-BFGS +
  complex128 continuation). Save x*, f*, the remaining time R and the start candidates.
* Every strategy then starts from the *same* x* with the *same* R. This removes the main-stage noise, which was up
  to 20% in E10.

| | strategy | type |
|---|---|---|
| S0 | nothing | control |
| S1 | multi-start (E10 "starts") | reference: E10's winner, D17 |
| S2 | random kick σ = 1 from the best (E10 "perturb") | reference |
| S3 | **rank-2 lift escape** (option 1), cycling through the lowest eigenvectors of S | escape |
| S4 | **certificate-guided local kick** (option 2) | escape |
| S5 | random-window local kick (same size as S4, random place) | control for S4: is the *guidance* what helps? |
| S6 | escape first (S3), then multi-start with the rest | hybrid |

**Measurements:**
* the paired gain over f* and over S1;
* wins/ties/losses with the grader's 0.01% tie rule;
* a sign test over the 9 instances;
* results by type and by run length;
* the time to the first improvement, and the number of escapes completed.

**Decision rule (fixed in advance):** a strategy replaces S1 in a workflow if it gains ≥ 0.5% over S1 on average
and wins on ≥ 7 of 9 instances in that run length.

**Cost:** about 1 hour on one machine. Keep the laptop awake (AGENTS.md pitfall), and quit Discord and Chrome.

## 6. E11b in short, and proposed experiment E12: relax-and-round at equal time (design only, not implemented)

**What E11b changed (2026-11-20).**
* The rank-2 escape's 0.00% in E11 was an implementation failure, not a failure of the theory.
  * 0.8 s of rank-2 gradient descent is 17–18 steps, so Y never left [x*, 0].
  * Solved with L-BFGS for 20 s, the rank-2 relaxation drops 58–92% below f*.
  * Rounding that point, then running L-BFGS, beat x* at 34 of 36 tries: +3.9% to +20.9% best per point, against
    +0.2% to +3.3% for random kicks.
* But that used ~40 s of extra time. The idle time is 2.8–10 s on the laptop's long run, and 0 on its short run
  and on D.
* The relaxed point is far from x* (rounding overlap 0.18–0.65). So the method acts as a *restart from a good
  relaxed point*, not as a local escape. Open: does starting from x* (the lift) matter at all?
* The tracker precision bug O7 is fixed (exact re-evaluation; see work_process O7).

**Question.** Within the same leftover time, does "relax and round" beat "starts" (E10/E11's reference, D17)?
* Relax and round means: L-BFGS on the rank-r relaxation, randomized rounding, then L-BFGS polishes.
* Two sub-questions: does the lift from x* help, compared with a random rank-r start? And from how much time left
  does relax and round pay off?

**Design choices, and why.**
1. **Fixed time budgets R ∈ {3, 6, 10} s, not the machine's measured idle time.**
   * Idle time depends on the machine (E11: none on the laptop's short run or on D; some on the M4 in E10), and
     the grader's machine is unknown.
   * A budget grid gives a gain-vs-time curve, and the result becomes a rule on a mechanism, "time left ≥ R*",
     which is allowed (AGENTS.md: never branch on `param.kind`).
   * It also brings D (N = 4096) into the test, where a block product costs ~4×.
2. **Paired, from frozen stuck points:** the same as E11 (the existing `e11_stalls`, long run), so the main-stage
   noise cancels. Every arm gets a fresh clock of exactly R seconds.
3. **A pilot fixes the free parameters before the main run.**
   * It runs on seed 0 of B_1, C_1 and D_1, and these points are *excluded* from the decision.
   * It fixes the rank r ∈ {2, 4}, the precision of the relaxed solve (complex64, or complex64 → complex128 as in
     E9), and the share ρ of R given to the relaxed solve (the rest is for polishing).
   * It records relaxed F and the best polished gain at checkpoints of 0.5, 1, 2, 4 and 8 s.
   * Rule, fixed now: take the (r, precision, ρ) with the highest mean best-polished gain at R = 6 s. Prefer the
     cheaper option (r = 2, complex64) when the difference is under 0.5%.
4. **Held-out instances that we never tune on** (§4 principle).
   * 8 synthetic instances from `problem.Instance(arrays, meta)`. They use the generator form in `problem.py`'s
     docstring, with ranges that bracket the public ones:
     * K = 2N;
     * freq uniform on [−0.5, 0.5);
     * tau uniform on [0, N);
     * width log-uniform on [4, 2N];
     * chirp uniform on ±1/(2N);
     * amp log-uniform over 1.5 decades, rescaled so Σ‖c_i‖² = N;
     * wanted chirps as in C: s_freq in [−0.3, 0.25], s_chirp ±1/(2N), s_amp 0.00413.
   * The family is chosen to cover sizes and mixes we have *not* seen:

     | id | N | J | wanted strength | what it probes |
     |---|---|---|---|---|
     | H1, H2 | 2048 | 0 | none | B-like, new draws |
     | H3 | 2048 | 16 | C-like | C-like, new draw |
     | H4 | 4096 | 0 | none | D-like, new draw |
     | H5 | 4096 | 16 | C-like | mixed C + D: wanted signals at D's size |
     | H6 | 3072 | 8 | C-like | an unseen N and J |
     | H7 | 2048 | 1 | A-like (wanted energy ≈ 6% of the interference, as in A) | mixed A + B: one strong wanted chirp |
     | H8 | 2048 | 0 | none | fewer, stronger interferers: K = N/4, before rescaling |

   * Each instance is frozen with the same main stage (20 s run, seeds 0–2). The parameter draws are saved for
     reproducibility, and the instances are regenerated on demand (not committed).
   * Caveat: the ranges come from the public instances, so "held-out" means *not tuned on*, not
     *independent of*.

**Arms** (all from the same x*, the same R):

| | arm | what |
|---|---|---|
| S0 | none | control |
| S1 | starts | reference (D17) |
| S2 | perturb σ = 1 | reference |
| R1 | relax-lift | lowest eigenvector u of S (timed LOBPCG), lift Y = rownorm([x*, t√N u]), rank-r L-BFGS for ρ·R, then rounding and polishing (below) |
| R2 | relax-random | the same with a random rank-r start: no eigenvector. Tests whether x* matters |

Rounding and polishing (R1, R2):
* x = phase(Y w) for the E11 grid plus 200 Gaussian w, scored with one block product.
* Candidates with overlap |x^H x*|/N ≥ 0.95 are dropped, because they lead back to x* (E11b).
* L-BFGS (`_polish`) runs from the rest, lowest f first, until the time is up. Every value is compared exactly
  (O7).
* If time is left after all candidates, R1/R2 repeat with a new relaxed solve from a new random start.

**Points and cost.**
* Public: 9 instances × seeds 1–3 = 27 points. Held-out: 8 × 3 = 24 points.
* 51 points × 3 budgets × 4 non-trivial arms × 6.3 s average ≈ 65 min.
* Plus about 10 min for freezing the held-out instances, about 15 min for the pilot, and the D loads (30–100 s
  each). About 1.5–2 h in total on one machine, kept awake, nothing else running.

**Measurements.**
* For every (point, R): the paired gain over S1, and wins/ties/losses with the grader's 1e-4 tie rule.
* Per instance: the sign of the mean paired gain.
* Mean *and* worst-case per-instance regret against S1.
* For R1/R2 also: the relaxed F gain, the number of polishes, the overlap of the result with x*, the time to the
  first improvement, and the eigenvector time (R1).
* Per-type and public-vs-held-out breakdowns are *reported*, never used to decide.

**Decision rule (fixed in advance).**
* An arm X *qualifies at budget R* if all of these hold over the 51 points:
  * (a) mean paired gain over S1 ≥ 0.5%;
  * (b) it is better than S1 on ≥ 2/3 of the 17 instances;
  * (c) the worst per-instance mean gain over S1 is ≥ −1%;
  * (d) the mean gain over S1 on the 8 held-out instances alone is > 0, so the direction must hold where we did
    not tune.
* If X qualifies at R* and at every larger R in the grid, the long workflow uses X when the time left is ≥ R*,
  and S1 otherwise.
* If both R1 and R2 qualify and differ by < 0.5%, R2 is chosen: simpler, no eigenvector, and usable as a start.
* If none qualifies, S1 stays, and the relax-and-round result is recorded as "needs more time than we have".

**What E12 will not answer.**
* The short run, which has no idle time on this laptop.
* If R2 qualifies, a follow-up (E13) should test relax-random as a *main-stage start*, i.e. a portfolio member
  next to the spectral start. That is the stage-1 SDR question (D7/D9) again, now with a converged relaxation and
  an L-BFGS polish.

**To implement after approval.**
* `escape.py`: a timed rank-r L-BFGS solver, moved from `e11b_rank2_diagnosis.lbfgs_rank` and made complex64 +
  clock-checked; and the rounding-candidate filter.
* `after.py`: strategies `relax_lift` and `relax_rand`, with the parameters from the pilot.
* `experiments/make_heldout.py`: the H1–H8 generator, with the seeds and parameters saved to
  `results/heldout_params.json`.
* `experiments/e12_relax.py`: `pilot`, `freeze-heldout`, `duel --budgets 3 6 10`, `report`. The report applies
  the rule above.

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

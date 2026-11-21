# Escaping local minima: literature survey and untried directions (2026-11-21, eytanezer)

**Question (team):** we are stuck in local minima on B/C (and iteration-limited on D). What does the literature
offer for this kind of problem that we have *not* tried, and is there anything in the three course references we
have not used yet?

**Scope and honesty rules.** Every source below has a link. For each one I say what it was checked against: the
abstract or catalog record (most of them), not the full text, unless stated. Where a line is **our own proposal**
(not something a paper did), it is marked **[ours]**. Read with `docs/local_minima_research.md` (V4, E11, E11b, and
the relax-and-round E12 on `origin/main`) and `work_process.md` E9–E14.

---

## 1. Where we are (one paragraph, from our own logs)

* B/C (N = 2048): spectral start + L-BFGS converges in ~1–3 s to a **true, flat local minimum** (θ-Hessian positive
  definite, condition ~10⁴; E9b, E11b K-checks). The dual certificate proves it is not global (λ_min(S) ≈ −0.05,
  V4), but the SDP relaxation is **very loose** (rank-8 SDP value ≈ 0.003 on B against f* ≈ 0.013; negative on C;
  E11b result 4). So we cannot tell how far from the optimum we are.
* Small rank-1 moves never escape. Directed rank-2 "escapes" that keep x* do not work as escapes: when the rank-2
  descent is actually solved, the relaxed point is far from x*, so it acts as a **restart from a good relaxed
  point** (E11b). Started at random, it does as well (relax_rand, E12).
* What wins is **diversity of basins**: multi-start ("starts", D17, −3.4% long), and relax-and-round from ≥ 6–10 s
  of idle time (+2.2–3.7% over "starts"), which rarely exists on the slower laptop.
* Small N crowded (synthetic): SDR multistart (BM rank 16 + Gaussian rounding + L-BFGS) is seed-independent and
  13–28% better than D15 (E13, E14).
* D (N = 4096): iteration-limited; no idle time on the laptop.

So the bottleneck is: **good new basins cost a lot of time per try at N ≥ 2048.** The useful literature is the one
that (a) makes a good basin cheaper to reach, or (b) searches *between* minima more cleverly than fresh restarts.

## 2. The three course references: what we have not used yet

| reference | what we used | what we did **not** use |
|---|---|---|
| De Maio, De Nicola, Huang, Zhang, Farina, IEEE TSP 56(11):5618–5629, 2008, [DOI 10.1109/TSP.2008.929657](https://doi.org/10.1109/TSP.2008.929657) ([record](https://www.iris.unina.it/handle/11588/462246)) | SDP relaxation + Gaussian randomization (stage 1, dropped in D9; back as SDR multistart in D19) | **The similarity constraint** ‖x − x_ref‖ ≤ ε: optimize only in a neighbourhood of a reference code. They use it to keep ambiguity properties; for us it is the template for a **restricted (neighbourhood) subproblem** that is small enough to solve well (see §4, idea 1). The rank-one decomposition itself needs few constraints and does not apply with N constraints (already noted in BASELINE_REVIEW §7). The same group's phase-only follow-up with a similarity constraint is IEEE TSP 57:610–621, 2009, [DOI 10.1109/TSP.2008.2008247](https://doi.org/10.1109/TSP.2008.2008247) (from the record; not read). |
| Soltanalian, Stoica, IEEE TSP 2014, [arXiv 1303.0152](https://arxiv.org/abs/1303.0152) | PMLI (our power baseline), diagonal loading, the "extreme eigenvector spans a unimodular vector ⇒ optimal" result (motivated the spectral start) | **MERIT**'s data-dependent upper/lower bounds at every iteration ([MERIT page](https://user.it.uu.se/~mojso279/MERIT/applications.html)). Running MERIT itself is too slow at our N (our earlier conclusion stands), but its idea of a *per-instance bound* would answer the slide question "how far from optimal are we?" better than our negative certificate. Low priority for the solver, possibly useful for one slide on type A / small N. |
| Aubry, De Maio, Piezzo, Farina, IEEE TAES 50(2):1138–1152, 2014 ([record with DOI 10.1109/TAES.2014.120731](https://iris.cnr.it/handle/20.500.14243/276128)) | the problem story; SDP + randomization | Its follow-up **Aubry, De Maio, Huang, Piezzo, Farina, IEEE TAES 51(2):1029–1038, 2015**, [DOI 10.1109/TAES.2014.140093](https://doi.org/10.1109/TAES.2014.140093) ([catalog](https://vufind.lboro.ac.uk/PrimoRecord/cdi_ieee_primary_7126162)), relaxes the energy modulation to improve feasibility. Not applicable (our modulus is fixed). The same group later moved to **coordinate descent** for constant-modulus, multi-spectrally constrained design: [Yang, Aubry, De Maio, Yu, Cui, arXiv 2105.04163](https://arxiv.org/abs/2105.04163), and the discrete-phase letter IEEE SPL 27:875–879, 2020, [DOI 10.1109/LSP.2020.2991357](https://doi.org/10.1109/LSP.2020.2991357). We already tested CD (model v0.1, V3/E8): it lost to L-BFGS. |

**Bottom line on the references:** nothing in them is a ready-made escape method at our scale. The one unexploited
*idea* is De Maio's restriction to a neighbourhood, which becomes useful when combined with V4's finding that the
trap is localized in time (idea 1 below).

## 3. Literature by mechanism, and its status in our repo

Our problem is the **unimodular quadratic program (UQP)**; equivalently complex phase synchronization, with MaxCut
as the binary special case ([Tranter, Sidiropoulos, Fu, Swami, IEEE TSP 2017](https://web.engr.oregonstate.edu/~fuxia/unitmodulus.pdf)
make the same reduction for unit-modulus least squares). That opens the MaxCut/QUBO heuristics literature, which is
where most of the "escape" methods are.

### 3.1 Faster low-rank SDP solvers (makes relax-and-round cheaper)

| source | what it says (checked against) | status for us |
|---|---|---|
| Wang, Chang, Kolter, *The Mixing method: low-rank coordinate descent for SDPs with diagonal constraints*, [arXiv 1706.00476](https://arxiv.org/abs/1706.00476) | Exactly our BM problem (unit-norm rows). Closed-form row update v_n ← −normalize(Σ_{k≠n} A_nk v_k); monotone; for rank k > √(2n) non-optimal critical points are unstable; reported several times faster than prior solvers on MaxCut SDPs (abstract). | **Not tried.** Our `init_sdr.solve_burer_monteiro` is Riemannian GD with Armijo, and E11b showed GD barely moves from a saddle (17 steps → nothing). Caveat: a row-by-row Python loop at N = 2048 is far slower per sweep than one BLAS block product; it needs a blocked or Numba version to pay off. |
| Erdogdu, Ozdaglar, Parrilo, Vanli, *Convergence rate of block-coordinate maximization Burer–Monteiro*, Math. Prog. 2021, [arXiv 1807.04428](https://arxiv.org/abs/1807.04428) | Global sublinear rate to a stationary point for the same block-coordinate method, linear rate near a local max when r ≥ √(2n) (abstract). | Theory for the Mixing method; also explains why low rank (r = 2) converges badly. |
| Kim et al., *Momentum-inspired low-rank coordinate descent for diagonally constrained SDPs*, [arXiv 2106.08775](https://arxiv.org/abs/2106.08775) | Accelerated Mixing method (title/listing only). | Not tried; only if the Mixing method is adopted. |
| Yurtsever, Tropp, Fercoq, Udell, Cevher, *Scalable semidefinite programming* (SketchyCGAL), SIAM J. Math. Data Sci. 3(1), 2021, [arXiv 1912.02949](https://arxiv.org/abs/1912.02949) | Solves very large MaxCut SDPs to moderate accuracy with a sketch (abstract). | **Offline only**: a proper SDP value would be a real lower bound for the slides. E11b already has 0.0022 on B from a rank-8 point; SketchyCGAL would only confirm it. |

### 3.2 Theory: why higher-rank relaxations land in better basins

| source | what it says | relevance |
|---|---|---|
| Mei, Misiakiewicz, Montanari, Oliveira, *Solving SDPs for synchronization and MaxCut via the Grothendieck inequality*, COLT 2017, [PMLR v65](https://proceedings.mlr.press/v65/mei17a.html) / [arXiv 1703.08729](https://arxiv.org/abs/1703.08729) | *Every* local optimum of the rank-k problem is within a factor (1 − 1/(k−1)) of the SDP optimum (MaxCut, per abstract/summary). | Explains E12/E13/E11b: local minima at rank ≥ 4 are uniformly good, rank-1 minima are not. Caveat, the same as for the π/4 bound in BASELINE_REVIEW §7: it is a *multiplicative* guarantee for a maximization with PSD data, not for our small minimization residual. |
| Burer, Monteiro, Zhang, *Rank-two relaxation heuristics for MAX-CUT and other binary QPs*, SIAM J. Optim. 12(2):503–521, 2002, [DOI 10.1137/S1052623400382467](https://doi.org/10.1137/S1052623400382467) ([dblp](https://dblp.uni-trier.de/rec/journals/siamjo/BurerMZ02.html)) | Optimize angles in rank 2, round, perturb, repeat ("CirCut"); better than Goemans–Williamson in practice (abstract). | Partly explored (E11, E11b, relax_rand). What we did not do: CirCut's **loop of perturbations inside the rank-2 space** with cheap re-rounding, instead of one relaxed solve per try. |
| Boumal, *Nonconvex phase synchronization*, SIAM J. Optim. 26(4):2355–2377, 2016, [arXiv 1601.06114](https://arxiv.org/abs/1601.06114); Liu, Yue, So, SIAM J. Optim. 27(4):2426–2446, 2017, [arXiv 1603.00211](https://arxiv.org/abs/1603.00211) | Generalized power method from a spectral start reaches the global optimum, at a linear rate, **in a planted signal-plus-noise model** (abstracts). | Explains why our *spectral start + local method* is the right skeleton. The guarantees need a planted model, which our interference A is not; do not claim them for B/C/D. |
| Steinerberger, *Max-Cut via Kuramoto-type oscillators*, [arXiv 2102.04931](https://arxiv.org/abs/2102.04931) | Replacing the cosine energy of the BMZ angle formulation by a modified function g_ε improves what the global minima guarantee (abstract). | Binary-specific; low relevance. Listed because our θ-objective *is* a Kuramoto/XY energy. |

### 3.3 Searching between local minima (metaheuristics for MaxCut/QUBO)

| source | idea | status for us |
|---|---|---|
| Dunning, Gupta, Silberholz, *What works best when? A systematic evaluation of heuristics for Max-Cut and QUBO*, INFORMS J. Comput. 30(3):608–624, 2018, [DOI 10.1287/ijoc.2017.0798](https://doi.org/10.1287/ijoc.2017.0798) ([preprint](https://optimization-online.org/2015/05/4895/), code [MQLib](https://github.com/MQLib/MQLib)) | 37 heuristics on 3,296 instances: **no heuristic dominates**; cheap instance features predict which one wins (abstract). | Supports our regime approach (D19) and is a good citation for the slides ("which instance properties changed the solver's decision"). |
| Lourenço, Martin, Stützle, *Iterated local search*, Handbook of Metaheuristics, [arXiv math/0102188](https://arxiv.org/abs/math/0102188) (2019 ed. [DOI 10.1007/978-3-319-91086-4_5](https://doi.org/10.1007/978-3-319-91086-4_5)) | Perturb the incumbent, re-optimize, accept by a rule; perturbation strength and acceptance criterion are the design levers. | Our "perturb" is ILS with fixed σ = 1 and "better-only" acceptance. It lost to "starts" on C (E10, E11, E12). |
| Benlic, Hao, *Breakout local search for the Max-Cut problem*, Eng. Appl. AI 26(3):1162–1173, 2013 ([preprint](https://leria-info.univ-angers.fr/~jinkao.hao/papers/BenlicHaoMaxCut2012.pdf)) | ILS with **adaptive perturbation**: weak/strong and random/directed kicks, chosen from the search state (e.g. how often it falls back into the same minimum). | **Not tried.** Our σ came from a single pilot. Cheap to add, but the evidence (kicks lose to restarts on C) makes it low priority. |
| Festa, Pardalos, Resende, Ribeiro, *Randomized heuristics for the MAX-CUT problem*, Optim. Methods Softw. 17(6):1033–1058, 2002, [DOI 10.1080/1055678021000090033](https://doi.org/10.1080/1055678021000090033) ([abstract](https://optimization-online.org/2002/06/497/)); Wang, Lü, Glover, Hao, *Path relinking for UBQP*, EJOR 223(3):595–604, 2012 ([PDF](https://leria-info.univ-angers.fr/~jinkao.hao/papers/EJORWangetal2012.pdf)) | **Path relinking / elite pool**: keep several good local minima and build new starts *between* them (walk from one toward another, or combine their parts), then re-optimize. GRASP + path relinking beats either alone (abstracts). | **Not tried.** "starts" throws its minima away after comparing values. See idea 2 for a version that uses our time-locality. |
| Pisinger, Ropke, *Large neighborhood search*, Handbook of Metaheuristics 2010, [DOI 10.1007/978-1-4419-1665-5_13](https://doi.org/10.1007/978-1-4419-1665-5_13) ([PDF](https://backend.orbit.dtu.dk/ws/portalfiles/portal/5293785/Pisinger.pdf)) | "Destroy and repair": free a large part of the solution, re-solve that part well (often with an exact or strong method), keep the rest. | **Tried in E15: closed** (x* is window-optimal up to N/4). See idea 1. |
| Wales, Doye, *Global optimization by basin-hopping*, J. Phys. Chem. A 101:5111–5116, 1997, [DOI 10.1021/jp970984n](https://doi.org/10.1021/jp970984n) ([arXiv cond-mat/9803344](https://arxiv.org/abs/cond-mat/9803344)) | Random kick + local minimization + Metropolis acceptance (also accepts worse minima). | Our "perturb" without the Metropolis step. Same evidence as ILS. |

### 3.4 Radar / unimodular-sequence local solvers (no escape mechanism)

These are good *local* methods; none of them addresses global escape, and we already beat GD/PMLI with L-BFGS.
Listed so the slides can say we checked.

* MM with acceleration: Song, Babu, Palomar, *Optimization methods for designing sequences with low autocorrelation
  sidelobes*, IEEE TSP 63(15), 2015, [arXiv 1501.02252](https://arxiv.org/abs/1501.02252).
* ADMM: Liang, So, Li, Farina, *Unimodular sequence design based on ADMM*, IEEE TSP 64(20):5367–5381, 2016,
  [DOI 10.1109/TSP.2016.2597123](https://doi.org/10.1109/TSP.2016.2597123) (authors from repository records).
* Riemannian CG on the complex circle manifold: Alhujaili et al., MIMO beampattern design
  ([record](https://pure.psu.edu/en/publications/transmit-mimo-radar-beampattern-design-via-optimization-on-the-co/));
  Yu et al., Remote Sensing 16(4):645, 2024, [link](https://www.mdpi.com/2072-4292/16/4/645). Our L-BFGS on θ is
  the same idea with a quasi-Newton direction.
* Penalty + homotopy: Wu, Liu, Chen, Masouros, [arXiv 2403.06185](https://arxiv.org/abs/2403.06185). **Correction
  to `local_minima_research.md` §2:** this paper is about *quantized* (discrete) constant-envelope waveforms for
  massive-MIMO DFRC, not continuous phases. The idea (start with a small penalty that pushes |x_n| → 1, increase it,
  follow the solution path) transfers, but it has not been shown for our problem.

## 4. What this suggests for us (ranked by expected value / cost)

All of these are triggered by time left or by measured cost, never by `param.kind`.

**Idea 1 [ours, built on LNS + De Maio's neighbourhood + V4]. Window large-neighbourhood search.**
> **Tested in E15 (2026-11-21): closed.** On all 9 B/C/D stuck points, x* is the certified global optimum of every
> window of up to N/4 samples (the window sub-problem's certificate is PSD), and LNS accepted 0 windows. The
> negative directions of S are spread over the whole pulse: the top 10% of samples hold only 22–25% of their joint
> energy (the 64–68% below is for u_1 alone). This also weakens idea 2, since a time splice is a window move.
> See `work_process.md` E15.
* V4/E11b: the escape eigenvector puts 64–68% of its energy in 10% of the samples. The interference is localized in
  time (bursts). So the "trap" is a few time windows.
* Fix x outside a window W (|W| = 64–256 samples) and re-solve the window. With b = A_{W,W̄} x_{W̄} (read off the Ax we
  already have), the subproblem is min over unimodular x_W of x_Wᴴ A_WW x_W + 2 Re(x_Wᴴ b). Homogenize with one
  extra unimodular variable t: it is a UQP of size |W| + 1 with matrix [[A_WW, b], [bᴴ, 0]].
* That is exactly the **small-N regime where our SDR multistart is seed-independent and strong** (E13,
  E14: hundreds of solves per second at N = 64). So we would apply our best small-N method inside the big instance.
* Each accepted window move is monotone for the full objective (the rest of x is unchanged), then a full L-BFGS
  polish. Windows chosen from |u| of the escape eigenvector, or by the local energy |conj(x_n)(Ax)_n| over time.
* Cost per window: one A_WW slice (|W|² entries) and a small SDR multistart; much cheaper than a full relaxed solve
  (~4 s at N = 4096 in E12). This is the one idea here that could also work on **D**, where restarts do not fit.
* Risk: the coupling between windows is strong for long tones (they span the whole pulse), so a window may have
  little room. Test on B_1/C_1 frozen stuck points first, paired against "starts" like E11.

**Idea 2 [ours, built on path relinking]. Splice elite minima in time.**
* "starts" produces 4–7 local minima per long run whose values differ by up to 2–5%. They are likely good in
  *different* time regions.
* Align global phase, then for each time window take the segment of the minimum with the lower local energy, with a
  short phase-matching at the seams; polish with L-BFGS. Cost: a few matvecs per splice, plus one polish.
* Directly follows path relinking (Festa et al.; Wang et al.), and uses the near-separability in time that our
  instances have. Cheap to test on the E11 frozen points.

**Idea 3. Make relax-and-round cheap enough to fire in the time we have.**
> **Tested in E16 (2026-11-21): positive.** The warm start from the spectral candidates, with the relaxation capped
> at 200 block products, qualifies under E12's rule at R = 3 s (+1.6% over starts) and at 6 s (+2.5%). D21 is
> proposed. The Mixing method was not needed. See `work_process.md` E16.
* E12: relax_rand beats "starts" by +2.2% at 6 s and +3.7% at 10 s, but the laptop rarely has that much
  idle. Two levers from the literature:
  * a faster relaxed solve: the Mixing method / block-coordinate BM (§3.1) instead of Riemannian GD; or L-BFGS (as
    E11b did) at a rank that converges faster;
  * **[ours]** a warm start for the relaxation from the LOBPCG block we already compute for the spectral start:
    V0 = rownorm(U_r) with the r lowest Ritz vectors. It costs nothing extra, and it starts the relaxed solve in the
    low-energy subspace instead of at random.
* If this halves the time to a good relaxed point, relax-and-round qualifies at the budgets that do occur.

**Idea 4. Rank-reduction instead of one-shot rounding** (from the homotopy idea, §3.4; Mei et al. §3.2 for why
rank r is good).
* E11b: Gaussian rounding of a converged rank-2 point gives f 6.5–9.8× f*, and L-BFGS has to repair it. A gradual
  path from rank r to rank 1 (e.g. a growing penalty on all but the first column of V, following the path) may keep
  more of the relaxed quality. Untested and more work than ideas 1–3.

**Idea 5. Adaptive kick strength (BLS)**, and a Metropolis acceptance (basin hopping). Cheap, but every kick-based
variant has lost to restarts on C so far. Only if ideas 1–3 fail.

**Not recommended:** MERIT in the solver (too slow at our N), full SDP solvers in the timed call, learned starts
(need training data), CD-based radar solvers (CD already lost to L-BFGS here).

## 5. Things to fix in our docs (found while doing this)

* `docs/local_minima_research.md` §2 describes [arXiv 2403.06185](https://arxiv.org/abs/2403.06185) as a homotopy for
  constant-envelope waveforms; it is for **quantized** constant envelope (see §3.4).
* **Experiment id clash (resolved 2026-11-21):** eytanezer's regimes study and held-out check were renumbered
  E12 → E13 and E13 → E14 (files too), so E12 is elalgil's relax-and-round. `docs/local_minima_research.md` §6
  still names its planned relax-random-as-start follow-up "E13"; it needs a free number (E18 or later; E15–E17 are taken) when it is run.

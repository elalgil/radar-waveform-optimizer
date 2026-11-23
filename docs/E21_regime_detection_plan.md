# Plan: regime detection and a workflow per input type (E21, E22) — draft for the team, 2026-11-23

Queue item 3 of `NOTES.md` (the instructor's suggestion): identify the instance's type and adapt the algorithm.
Status: **plan only, nothing run, no rule pre-registered yet.** Decision points for the team are marked ❓.

## 1. Why now, and what is already known

* The solver already adapts by **time**: D19 (SDR multistart when ≥ 100 local solves fit) and D21 (relax_spec when
  ≥ 3 s are left). That logic stays: it is measured, machine-independent in spirit, and works on mixed instances.
* E13/E14 showed that the *wanted-signal strength* matters (strong → solved at any N) and that N alone is not the
  variable. E19: wanted-signal starts are redundant. E20's per-type view: `fit` helps B/C-like at 6 s, not D.
* **New finding (2026-11-23, `param` fields of all our instances): our whole collection sits in one corner of the
  interference space.**

  | set | energy in long tones (L ≥ N/4) / mid / short bursts (L ≤ 16) | energy chirped (\|β\|·L > 0.05) | spectral spread (1 = whole band) | effective sources / K |
  |---|---|---|---|---|
  | public B, C, D | 95–96% / 4–5% / 0% | 13% | 0.99 | 0.16 |
  | synthetic H1, H6, H8 | 85–86% / 14–15% / 0% | 74–81% | 0.88–0.99 | 0.09–0.11 |
  | public A (N = 64) | 90% / 0% / 10% | 7% | 0.38 | 0.20 |

  Every B/C/D-sized instance we ever tested is **tone-dominated and full-band**. Nothing is burst-dominated,
  partial-band or spot-like. The project description itself names "long tones, short bursts, chirps" as the
  sources of B, so the hidden generator has these knobs, and 4 of the 24 hidden instances mix types. If some hidden
  instances sit elsewhere in this space, none of our decisions was ever tested there.
* We may use the source parameters: `param.freq, tau, width, chirp, amp` (and `s_*`) are part of the documented
  grading interface (`radar_project.md`, "param"). Features computed from them are measurements of the input,
  like the spectrum of A. **`param.kind` stays forbidden** (AGENTS.md): it is a label, and the mixed hidden
  instances have no meaningful one.

## 2. Real interference types and how they map onto this problem

The interference model is a sum of Gaussian-windowed, possibly chirped bursts c_i (center τ_i, width L_i,
frequency f_i, chirp rate β_i, amplitude a_i). The radar literature distinguishes these classes of interference
and jamming, and each one is a region of (τ, L, f, β, a, K):

| class (literature) | real-world sources | in this model | expected structure of A |
|---|---|---|---|
| **Narrowband / CW interference** (the most common RFI type in SAR) | communication carriers, other CW emitters | long L (≈ N), fixed f, few frequencies | low-rank per band; large quiet subspace outside the occupied frequencies |
| **Spot jamming** | jammer concentrated on one frequency | a few strong long tones in a narrow band | very large quiet subspace; easy (A-like) |
| **Barrage jamming / broadband noise** | wideband jammers, dense spectrum | many sources over the whole band | small quiet subspace (~10%), many local minima: **our public B/C/D** |
| **Partial-band / spectrally crowded with gaps** | spectrum sharing; reserved or licensed bands; radar notching (Aubry, De Maio et al.) | full-band tones except free gaps | the gaps give a structured quiet subspace; notching-like optima |
| **Pulsed / bursty** | other pulsed radars, TDMA bursts | short L (4–32), many τ | interference localized in time: A close to banded in time; non-optimality may become *local* in time |
| **Frequency hopping** | hopping radios, FH radars | short bursts at random f | like pulsed, spread over the band |
| **Swept / chirp (LFM)** | sweep jamming, FMCW "crossing" interferers, LFM radars, chirp-modulated wideband RFI | large \|β\|·L | quiet regions along time-frequency diagonals |
| **Dominant emitters** | one or a few strong sources over a weak background | high amplitude dynamic range, few effective sources | low effective rank; the spectral start is close to the answer |
| **Wanted signals** (axis, not interference) | the target echo the pulse should match | J, N·b² | strong → solved (E13); weak → irrelevant (E19) |
| **Size** (axis) | pulse length | N | time per solve → the time logic we already have |

## 3. Measurable features (inside the solver, cheap)

Computed from the `param` fields in O(K) (microseconds to ~1 ms), plus what `regime.features` already measures:

| feature | definition | separates |
|---|---|---|
| φ_tone, φ_burst | share of interference energy (a²·min(L, N)) with L ≥ N/4, resp. L ≤ 16 | CW / tones vs pulsed / hopping |
| φ_chirp | energy share with \|β\|·min(L, N) > 0.05 (cycles swept) | swept / chirp |
| H_f | normalized entropy of the energy histogram over 64 frequency bins | spot (low) vs barrage (≈ 1) |
| q_free | share of frequency bins holding < 20% of the mean bin energy | partial-band gaps |
| H_t | the same entropy over 64 time bins (from τ, L) | time-localized vs spread |
| n_eff / K | participation ratio (Σe)² / Σe² over K | dominant emitters vs many weak |
| w_wanted | N·max b² (existing) | wanted-signal strength |
| t_bp, t_solve | measured (existing) | size / iteration-limited |

**Regime label** (logged in every run's `info`, open part (c)): a deterministic function of these features, e.g.
`solved-wanted`, `spot`, `partial-band`, `pulsed`, `swept`, `dominant`, `barrage`, plus the time regime
(`many-solves`, `converging`, `iteration-limited`). The thresholds are set once from the generator's design
(before any run), not tuned on results.

## 4. Workflows to try, and why each could fit a type

Almost all arms use existing code in `model_v0_1_1` (`lns.py`, the tone/path starts of `inits.py`, the `after.py`
strategies, `run_regime`'s `init_frac` and `after` arguments). Exception: W6 needs E20's `fit_polish` option,
which exists only in `model_v0_2/after.py`, ported to `model_v0_1_1` first (stage 0; default off, no behaviour
change):

| arm | workflow | hypothesis: which type it fits, and why |
|---|---|---|
| W0 | the default (D21 on D19) | reference |
| W0b | W0 again, same seed | **A/A control** (noise), as E18b/E19/E20 |
| W1 | D19 (no relax_spec) | spot / dominant: if the spectral start is already optimal, relax_spec only costs time |
| W2 | SDR multistart forced in the after stage | spot / partial-band: large quiet subspace → the SDP is nearly tight → sampling its factor finds the optimum (as at small N, E13) |
| W3 | window LNS after the main stage (`lns`) | pulsed / hopping: time-local interference may make x*'s non-optimality local (E15 closed it only for tone-dominated instances, where it is spread over the pulse) |
| W4 | quiet tone/path starts in the candidate pool (TF dynamic programming) | swept / partial-band: quiet regions are structured in time-frequency, which the DP path follows (it lost only on tone-dominated instances, E8) |
| W5 | start share 0.15 instead of 0.35 | pulsed / dominant: if few iterations of LOBPCG already find the subspace, more time goes to descent (per-regime setting, open part (b)) |
| W6 | relax_spec with `fit_polish=True` | B/C-like barrage at 6 s left (E20 per-type: +0.64% / +0.77%) |

The D regime (iteration-limited, open part (a)) is about *size*, not interference type. It needs new solver code
(batched multi-start, queue item 4; or a preconditioned local solver, item 6), so it is a separate stage (§7).

## 5a. E21a — baseline profile: how the current default handles each type (stage 1a, first)

The comparison point for everything after (team, 2026-11-23). Before any alternative path is tried, run **the
default alone** on every type and measure not only its f but **how far from optimal it is**:

* **Changed in stage 0 (smoke, before any data):** the dual-bound gap is loose on B-like instances too (T1: 26%,
  the SDP relaxation is not tight there, as E4/E13 found), so it cannot select. The primary measure is the
  **regret against the best known f** (a 60 s reference run per instance + every run of E21a); the certificate is
  kept as "certified optimal" where it closes. And T1 is the public B_1/B_2 themselves: the resampled generator
  made much easier instances (f ≈ 0.0027 vs 0.013). E21a is pre-registered in `work_process.md` §3.
* **Arms:** W0 (the default) and W0b (the default again, A/A noise). 2 arms instead of 8.
* **Instances and runs:** the 7 types of §5 × 2 instances × 2 seeds × both runs = 56 points, 112 runs, ≈ 21 min.
* **Per type, offline (not timed):**
  * **optimality gap** from the dual certificate at the returned x (E4/V4): y_n = Re(conj(x_n)(Ax)_n), lower
    bound LB = Σ y_n / N + λ_min(A − Diag(y)); gap = (f − LB) / max(|f|, 1e-2). One full `eigh` at N = 2048
    (≈ 7 s), so ≈ 7 min for all points. gap ≈ 0 means certified optimal: no path can do better there.
  * **seed spread** (max − min f over the seeds and the A/A copy): a large spread means many basins, where
    exploration-type paths can help;
  * **the path the default took** (D19 or D21 plan, time left after the main L-BFGS, number of after-stage attempts)
    and the regime label with all §3 features (checks the generator and the detector).
* **What it decides (descriptive; written before the run):** a type goes on to E21b only if its median gap is
  ≥ 1% **or** its seed spread is ≥ 2% (room to improve); types with gap < 1% and spread < 2% are "handled" and
  get no special path. This prunes the 42-cell search and gives the slides a per-type table of where the solver is
  provably near-optimal and where it is not.

## 5b. Safety rule for any special path: public-identical by construction

A special path is switched on **only for a regime label that no public instance (and no H instance) gets**. The
detector is checked first on all 12 public instances (features and label only): they must all get the label that
keeps the default (barrage, or solved-wanted for A). **Checked 2026-11-23 (stage 0): A_1–3 → solved-wanted, all
nine B/C/D → barrage.** Correction to an earlier draft: the H instances are *not* barrage by measurement. Their
chirped energy is 72–81% (public: 12–15%), so H1–H6 and H8 are labeled **swept** (H7: solved-wanted). They are
existing examples of type T5; a swept path would act on them. The guarantee is for the public instances. Then the public results are **bit-identical** to today's, whatever the path
does elsewhere, and E22 only has to show that the path helps its own type and that the detector does not
misfire. Labels are computed from measured features, never `param.kind`.

## 5c. E21b — exploration: alternative paths on the types with room (stage 1b)

* **Instances:** a new generator `experiments/regime_instances.py` with one knob per axis of §2 (source mix,
  occupancy and gaps, chirp share, power concentration), amplitudes normalized to Σ‖c‖² = N as the package does.
  Types (N = 2048, J = 0 unless stated, so that type is not confounded with size):

  | type | knobs | literature class |
  |---|---|---|
  | T1 barrage-tones | public-like (95% tones, full band) | barrage (control, = B) |
  | T2 partial-band | as T1, frequencies drawn outside 2–4 free gaps covering 25–40% of the band | spectrally crowded with gaps |
  | T3 spot | K = 32 strong long tones in 10–20% of the band, weak background | spot / narrowband CW |
  | T4 pulsed | ≥ 70% of the energy in bursts with L ∈ [4, 32], full band | pulsed, frequency hopping |
  | T5 swept | ≥ 70% of the energy in chirps sweeping 10–50% of the band | sweep / LFM / crossing FMCW |
  | T6 dominant | 3–8 sources hold ≥ 60% of the energy over a K = 2N background | dominant emitters |
  | T7 mixed | T4 + T5 + T2 combined | "mixed types" of the hidden set |

* **Types:** only those E21a found with room to improve (gap ≥ 1% or spread ≥ 2%); T1 barrage-tones always
  stays in as the control.
* **Arms:** W0, W0b (A/A), and the W1–W6 of §4 whose hypothesis targets a selected type (§4 table). **Runs:**
  both (5 s and 20 s), fresh complete solver calls.
* **Size, by tier, for the worst case where all 7 types are selected** (❓ choose one; E21a usually shrinks it):

  | tier | instances | seeds | runs | ≈ time |
  |---|---|---|---|---|
  | S | 7 types × 1 | 2 | long only | 7 × 2 × 8 × 18 s ≈ 34 min |
  | M | 7 types × 2 | 2 | long only | ≈ 67 min |
  | L | 7 types × 2 | 2 | both | ≈ 84 min |

  The long run is where the after-stage arms act; the start arms (W4, W5) also matter in the short run.
* **Reported per type** (the standing per-type view): per arm, mean gain over W0 on its affected points, SE, A/A,
  better/worse, plus the features and label of every instance (checks that the generator hit its targets).
* **What counts as a candidate (rule to pre-register before the run):** (type, arm) is a candidate if, on that
  type's affected points, the mean gain ≥ +0.5% and ≥ 2 SE, the arm is better on every instance of the type, and
  its worst point is above the type's worst A/A point. 7 types × 6 arms = 42 cells, so about one false candidate
  is expected by chance: **E21 never changes a default**; it only selects what E22 tests.

## 6. E22 — confirmation: detector + mapped workflow (stage 2)

* Code: `run_regime(regime_map=...)`: compute the features, take the label, switch to the candidate workflow for
  that label only; every other label keeps W0. Decided by measured features, never `param.kind`.
* Test: **fresh instances** of each candidate type (new generator seeds), plus the public instances and the mixed
  T7, against W0 with an A/A arm, decided on the points where the map actually switched (E18b's design).
* Rule as E18b (validity, mean ≥ +0.5% and ≥ 2 SE, worst instance above the A/A bound, no late runs); and the
  public instances must not get worse (the map must not hurt the types we know). Only a pass leads to a new
  decision (default change) and the official grader.

## 7. Stage 3 — a lever for the iteration-limited regime (D), separate

Needs code first, then its own experiment: (a) batched multi-start with a go/no-go micro-benchmark (queue item 4);
(b) a fixed θ rescaling by the exact Hessian diagonal for L-BFGS (item 6), measured as time to a target f on
D-sized instances in the 5 s run. Not part of E21's run time.

## 8. Stage 0 — before any run (code only, no benchmark time)

Order of the whole plan: stage 0 (code) → **E21a baseline profile (≈ 30 min incl. bounds)** → E21b on the types
with room → E22 confirmation on fresh instances → default change only after E22.

1. Port E20's `fit_polish` (and `rounding`) options of `after._relax` to `model_v0_1_1` (renames only, default
   off), for arm W6.
2. `regime.features` extended with the §3 features, and the label written to `best.info` (open part (c)); a unit
   check that it costs < 2 ms at N = 4096 and that the public instances get the expected labels (barrage; A →
   solved-wanted).
3. `experiments/regime_instances.py`, with a check that each generated type hits its feature targets (table).
4. `experiments/e21_regime_map.py` (arms, affected points, per-type report), smoke on one small instance.
5. Pre-register E21a's selection rule (and later E21b's) in `work_process.md` §3 before each run.
6. Check the detector's labels on all public and H instances (they must keep the default path, §5b).

## 9. Risks and what this plan cannot show

* **Realism:** the hidden generator is unknown. The public description ("long tones, short bursts, chirps") says
  the knobs exist, not how the hidden instances set them. Types far from the public ones (T3 spot, T4 pulsed) may
  never appear in grading; a map that only helps them changes nothing in the score, and must not hurt the
  barrage type that we know does appear.
* **Same machine:** all on WIN-I5-120U; time-based switches act differently on the grader's CPU (E18b).
* **Multiple comparisons:** handled by the two-stage design (E21 selects, E22 confirms on fresh instances).

## 10. Decisions for the team ❓

0. Approve the order: E21a (baseline profile with optimality gaps) first, then E21b only on types with room.
1. Tier for E21b (S / M / L, §5c), decided after E21a.
2. Whether to include public B_1 and C_1 in E21 as anchors (+2 instances; they are type T1 anyway).
   **Decided 2026-11-23: no H sets in E21/E22 runs.** They resemble the public instances on tone share and band
   coverage (85% tones, full band) and differ in chirped energy (72–81% vs 13%): the detector labels them swept
   (§5b), so they are seen examples of T5, which E21 generates fresh.
3. Which arms to keep (§4); W3 (window LNS) and W4 (TF path starts) carry the most new information.
4. Whether stage 3 (the D lever) is planned in parallel (code only) while E21 runs.

## Sources

* Aubry, De Maio, Piezzo, Farina, *Radar waveform design in a spectrally crowded environment via nonconvex
  quadratic optimization*, IEEE TAES 50(2), 2014 (course reference): constraining the energy on crowded/reserved
  bands. NATO STO lecture notes on cognitive radar waveform design (Farina), EN-SET-216-03:
  https://www.sto.nato.int/publications/STO%20Educational%20Notes/STO-EN-SET-216/EN-SET-216-03.pdf
* Spot, sweep and barrage jamming: https://en.wikipedia.org/wiki/Radar_jamming_and_deception ,
  https://en.wikipedia.org/wiki/Barrage_jamming , USAFA ECE 495 reading:
  https://usafa-ece.github.io/ece-495-ew/block02/L17_ElectromagneticAttack_Reading.html
* RFI types in SAR (narrowband CW; chirp-modulated and sinusoidal-modulated wideband): MDPI Remote Sensing
  16(6):1013 https://mdpi.com/2072-4292/16/6/1013 ; DIFNet https://arxiv.org/pdf/2403.02894 ; pulsed LFM RFI
  https://arxiv.org/pdf/2509.08693 ; DLR RFI emulator (duty cycle, PRF, pulse width, chirp rate)
  https://elib.dlr.de/218795/1/1263556.pdf
* Narrowband vs broadband interference and waveform design to avoid occupied bands (OTH radar):
  https://link.springer.com/article/10.1186/1687-6180-2014-159
* Chirp interference in FMCW radar (crossing and parallel interferers): TI SWRA662 https://ti.com/lit/pdf/SWRA662

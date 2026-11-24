"""Regime-aware solver (E13; the default of model v0.1.1, D19/D20): measure the instance, then size each stage to it.

Why
---
The four public types behave differently for reasons we can *measure* inside the timed call, without looking at
`param.kind` (AGENTS.md: 4 of the 24 hidden instances mix types):

  * **Cost of one iteration** (one block product A @ X, measured once, ~1-50 ms). It decides whether L-BFGS
    converges inside the budget (A: in milliseconds; B/C, N = 2048: in ~1-3 s; D, N = 4096: not in 5 s, and
    only at ~11-12 s in the long run, E10). When it converges early, the rest of the time is for exploration;
    when it does not, every second spent elsewhere is lost descent.
  * **Strength of the wanted signals**, w = N max_j b_j^2: the most one wanted signal can lower f (the interference
    is scaled to f ~ 1). A: w = 4.0, so the optimum is the wanted chirp bent around the interference, the SDP is
    tight and every start reaches the global optimum (D6). C: w = 0.035, so C behaves like B (NOTES.md).
  * **Rank ratio** (K + J) / N: A has 17 sources for 64 samples (A is low rank, 75% zero eigenvalues), B/C/D
    have K = 2N.

Two stage sizes follow from the first quantity, and both scale with N on their own:

  1. **Start budget** = min(init_frac * T, start_cap * t_bp), t_bp = time of one N x 8 block product. The spectral
     start reaches its plateau after ~20-30 LOBPCG iterations (E5: B_1 at 0.4 s, D_1 at ~1.35 s on the laptop),
     but the fixed share 0.35 gives it 1.6 s (short) and 6.3 s (long). In the long run that is ~4-5 s spent past
     the plateau (E9b). A cap in *block products* rather than seconds follows the machine speed and N.
  2. **After convergence**: L-BFGS (complex64 -> complex128 -> stop, the E10 setting), then the E10 "starts"
     list (spectral runners-up, tone, path), then **iterated local search (perturb) until the deadline**. The
     "starts" list is finite (~13 points): on small N it is used up in milliseconds and the solver idled for the
     rest of the budget. Perturbation never runs out.

Everything is decided by time and measured cost, never by max_time or the instance type.
"""
import time

import numpy as np
from scipy.special import ndtr   # module level: an import inside the timed call once cost 0.9 s (AGENTS.md)

from core import Best, Clock, phase
from improved_baseline.init_sdr import solve_burer_monteiro

from .after import run_after
from .inits import portfolio, wanted_signal_starts
from .local_lbfgs import run_lbfgs
from .utils import as_c64, merge_best

N_BP_COLS = 8          # columns of the timing block product (the spectral start uses blocks of 4-13 columns)

# ---- input type (E21 plan, docs/E21_regime_detection_plan.md §3; NOTES.md "Input types") --------------------------
# Thresholds fixed from the definitions of the interference classes, before any E21 run (not tuned on results).
# They only produce a label for the log; no solver decision reads it yet.
N_BINS = 64            # frequency / time bins of the energy histograms
TONE_FRAC = 0.25       # a source is a long tone if L >= TONE_FRAC * N
BURST_L = 16.0         # a source is a short burst if L <= BURST_L samples
CHIRP_SWEEP = 0.05     # a source is chirped if it sweeps > 0.05 cycles/sample during its burst (|beta| * min(L, N))
FREE_BIN = 0.2         # a frequency bin is free if it holds < 20% of the mean bin energy
W_SOLVED = 0.5         # N * max b^2 from which every method reaches the same f (E13: 4.0; E19: 0.5 on F2/F6)
SPREAD_SPOT = 0.6      # spectral spread below this: spot-like (A: 0.38; every B/C/D: >= 0.88)
N_EFF_DOMINANT = 50    # fewer effective sources than this: dominant emitters (public B/C/D: ~650)
MAJOR, MINOR = 0.5, 0.25   # energy share for a primary trait, and for a trait that counts towards "mixed"


def _entropy(h):
    h = h[h > 0] / h.sum()
    return float(-(h * np.log(h)).sum() / np.log(N_BINS))


def input_features(param, time_spread=False):
    """What the interference is made of, from the source parameters (O(K) numpy, ~1 ms at K = 8192).

    Why from the parameters and not from A: they are part of the documented grading interface (radar_project.md),
    cost nothing, and say directly what A's eigen-analysis would only show indirectly (or at O(N^3)). It is a
    measurement of the input, like the spectrum of A; param.kind (a label) is never read.

    Energy of source i: e_i = a_i^2 * min(L_i, N) (its window's energy, up to a constant). Returns a dict:
    phi_tone, phi_burst   energy share of long tones (L >= N/4) and short bursts (L <= 16)
    phi_chirp             energy share of chirped sources (sweep |beta| * min(L, N) > 0.05 cycles/sample)
    spread_f, q_free      entropy of the energy over 64 frequency bins (1 = whole band), share of free bins
    spread_t              the same over 64 time bins (Gaussian windows integrated per bin); only with
                          time_spread=True (5-19 ms at K = 4096-8192; the label does not use it, so the solver
                          skips it and the analysis computes it offline)
    n_eff                 participation ratio (sum e)^2 / sum e^2: how many sources effectively hold the energy
    w_wanted              N * max b_j^2 (0 if J = 0)
    """
    N = param.N
    a = np.asarray(getattr(param, "amp", []), dtype=float)
    out = {"w_wanted": 0.0}
    b = np.asarray(getattr(param, "s_amp", np.zeros(0)), dtype=float)
    if b.size:
        out["w_wanted"] = float(N * np.max(b ** 2))
    if a.size == 0:
        return dict(out, phi_tone=0.0, phi_burst=0.0, phi_chirp=0.0, spread_f=0.0, q_free=1.0, n_eff=0.0)
    L = np.asarray(param.width, dtype=float)
    Lc = np.minimum(L, N)
    e = a ** 2 * Lc
    tot = e.sum()
    f = np.mod(np.asarray(param.freq, dtype=float), 1.0)
    hf = np.bincount(np.minimum((f * N_BINS).astype(int), N_BINS - 1), weights=e, minlength=N_BINS)
    # time: |c_i[n]|^2 ~ exp(-((n - tau)/L)^2), a Gaussian with sigma = L / sqrt(2); integrate it over each time bin
    if time_spread:
        edges = np.linspace(0.0, N, N_BINS + 1)
        sig = np.maximum(L, 1e-9) / np.sqrt(2.0)
        tau = np.asarray(param.tau, dtype=float)
        cdf = ndtr((edges[None, :] - tau[:, None]) / sig[:, None])
        out["spread_t"] = _entropy((np.diff(cdf, axis=1) * e[:, None]).sum(axis=0))
    out.update(phi_tone=float(e[L >= TONE_FRAC * N].sum() / tot), phi_burst=float(e[L <= BURST_L].sum() / tot),
               phi_chirp=float(e[np.abs(np.asarray(param.chirp, dtype=float)) * Lc > CHIRP_SWEEP].sum() / tot),
               spread_f=_entropy(hf), q_free=float(np.mean(hf < FREE_BIN * hf.mean())),
               n_eff=float(tot ** 2 / (e ** 2).sum()))
    return out


def input_label(ft):
    """The input type, from input_features (priority order; docs/E21_regime_detection_plan.md §2-3):
    solved-wanted, spot, dominant, pulsed, swept, mixed (>= 2 minor traits), partial-band, barrage (everything else,
    which is every public B/C/D instance)."""
    if ft["w_wanted"] >= W_SOLVED:
        return "solved-wanted"
    if ft["spread_f"] < SPREAD_SPOT:
        return "spot"
    if ft["n_eff"] < N_EFF_DOMINANT:
        return "dominant"
    if ft["phi_burst"] >= MAJOR:
        return "pulsed"
    if ft["phi_chirp"] >= MAJOR:
        return "swept"
    if (ft["phi_burst"] >= MINOR) + (ft["phi_chirp"] >= MINOR) + (ft["q_free"] >= FREE_BIN) >= 2:
        return "mixed"
    if ft["q_free"] >= FREE_BIN:
        return "partial-band"
    return "barrage"


def time_label(t_main, left):
    """The time regime after the main L-BFGS (the quantity D19/D21 already switch on): many-solves (>= MANY_SOLVES
    more solves fit), iteration-limited (<= 0.3 s left: the main descent used the budget), else converging."""
    if left <= 0.3:
        return "iteration-limited"
    if t_main is not None and t_main > 0 and left / t_main >= MANY_SOLVES:
        return "many-solves"
    return "converging"


def features(param, A64, rng):
    """Cheap instance features, measured inside the timed call. Returns a dict.

    t_bp      seconds for one A64 @ X with X of N x 8 (best of 2: the first touch of A64 may be cold).
    w_wanted  N * max_j b_j^2: the largest decrease of f that one wanted signal can give (0 if J = 0).
    rank_ratio (K + J) / N.
    """
    N = param.N
    X = (rng.standard_normal((N, N_BP_COLS)) + 1j * rng.standard_normal((N, N_BP_COLS))).astype(np.complex64)
    ts = []
    for _ in range(2):
        t = time.perf_counter()
        A64 @ X
        ts.append(time.perf_counter() - t)
    b = np.asarray(getattr(param, "s_amp", np.zeros(0)), dtype=float)
    return {"N": N, "t_bp": min(ts), "w_wanted": float(N * np.max(b ** 2)) if b.size else 0.0,
            "rank_ratio": (param.K + param.J) / N}


MANY_SOLVES = 100      # if at least this many more local solves fit, explore by sampling (sdr), else by kicks
BM_RANK = 16           # rank of the Burer-Monteiro factor for the SDR multistart (E4 used r = 16 at N = 64)


def choose_explore(t_solve, left):
    """The exploration move for the time left, from the measured time of one local solve (L-BFGS to its stall).

    Why: on small N (~10 ms per solve, hundreds fit) the best local minimum is hit by only 0.2-5% of starts
    (E13 pilot, mix AB), and kicking the best point (perturb) stays near one basin: fresh diverse starts win.
    Fresh starts need a cheap good distribution, and at small N the SDP relaxation itself is cheap. On N >= 2048
    (~1 s per solve, ~5-15 fit) a few solves cannot sample a distribution; kicks from the best point keep its
    structure (E10: perturb -2.9% in the long run). No branch on N or type: only on how many solves fit.
    """
    if t_solve is not None and t_solve > 0 and left / t_solve >= MANY_SOLVES:
        return "sdr"
    return "perturb"


RELAX_MIN_LEFT = 3.0   # D21: R* of E16, the time left from which relax_spec beat "starts" by E12's rule
# D21 / E16: relax_spec settings fixed by E16's pilot (spectral warm start, 200 block products, polish 1 rounding).
RELAX_SPEC = {"rank": 2, "double": False, "rho": 0.9, "max_evals": 200, "per_relax": 1}


def choose_after(t_main, left, relax=True):
    """The after-convergence plan (D21 on top of D19), from the time left and the measured time of the main local
    solve (spectral start -> L-BFGS c64 -> c128 -> stop, the same kind of solve as every later polish).

    * At least MANY_SOLVES more solves fit: D19 unchanged, ("starts", "auto"). Why: on small N the SDR multistart
      is what wins (E13, E14: -3% to -8% against D17 at N = 64), and E16 never tested N < 2048, so D21 must not
      take that regime over.
    * Else, at least RELAX_MIN_LEFT seconds left: ("relax_spec",) until the deadline. Why: E16, +1.59% over
      "starts" at R = 3 s and +2.45% at 6 s on E12's 51 points (N = 2048-4096, M4), passing E12's rule. The same
      spectral candidates that "starts" polishes one by one are better used as the warm start of a rank-2
      relaxation, which lets several of them combine before rounding.
    * Else: D19 unchanged (starts, then perturb). At R = 2 s E16 tied on 9 of 17 instances (no polish fits).

    Decided by measured time only, never by N or the instance type. relax=False gives D19 exactly.
    """
    if not relax or (t_main is not None and t_main > 0 and left / t_main >= MANY_SOLVES):
        return ("starts", "auto")
    if left >= RELAX_MIN_LEFT:
        return ("relax_spec",)
    return ("starts", "auto")


def sdr_multistart(param, x_star, clock, A64, rng, r=BM_RANK, bm_frac=0.2, bm_max=1.0):
    """Goemans-Williamson style sampling: solve the rank-r SDP factorization once (Burer-Monteiro), then round
    Gaussian draws V g to unimodular points and polish each with L-BFGS until the deadline. Keeps the best.

    Cost: the Burer-Monteiro solve gets min(bm_frac * time left, bm_max) seconds; every rounding is one local
    solve. Only chosen when >= MANY_SOLVES solves fit (small N), where the SDP is cheap.
    Returns core.Best with `.info` like model_v0_1_1.after (n_attempts, n_improved).
    """
    best = Best(clock, param.N)
    best.offer(np.asarray(x_star, dtype=complex), param.objective(x_star))
    f_star = best.f
    V = solve_burer_monteiro(param.A, min(r, param.N), min(bm_frac * clock.left(), bm_max), rng)[0]
    n, n_imp = 0, 0
    while clock.left() > 0.05:
        g = (rng.standard_normal(V.shape[1]) + 1j * rng.standard_normal(V.shape[1])) / np.sqrt(2.0)
        b = run_lbfgs(param, None, x_init=phase(V @ g), clock=clock, A64=A64, double_on_stall=True,
                      stop_on_stall=True)
        n += 1
        # O7 (v0.1.1): b.f may be a complex64 value (relative error up to ~2e-6) when the run ended out of time
        # before its complex128 continuation, while best.f is exact. Compare exact values only, as
        # after._Tracker does. One complex128 matvec per solve; this stage runs only where solves are cheap.
        f_end = None if b.x is None else float(param.objective(b.x))
        if f_end is not None and f_end < best.f * (1 - 1e-9):
            best.offer(b.x, f_end)
            n_imp += 1
    best.info = {"strategy": "sdr", "f_star": f_star, "n_attempts": n, "n_improved": n_imp}
    return best


# E22 candidate (E21b): on strong-source inputs the quiet-path start (DP through the free time-frequency cells) wins
# the start competition and avoids the strong tones that make A ill-conditioned (T6 dominant +31%, T3 spot +2-4% in
# both runs). Keyed by the measured input label, never param.kind; every public instance is labeled barrage or
# solved-wanted, so the map never fires there. E22 confirmed it on fresh instances (D22): the grading wrappers pass
# it; run_regime's regime_map default stays None.
REGIME_MAP_E22 = {"dominant": {"inits": ("spectral", "tone", "path")},
                  "spot": {"inits": ("spectral", "tone", "path")}}


def run_regime(param, max_time, init_frac=0.35, start_cap=None, after="d21", seed=0, wanted_starts=False,
               precond=None, inits=("spectral",), relax_kw=None, regime_map=None):
    """Spectral start + L-BFGS + after-convergence stages, with the start budget capped in block products.

    Parameters
    ----------
    init_frac : share of the budget the spectral start may use at most (D12/D15: 0.35).
    start_cap : if set, the spectral start gets at most start_cap * t_bp seconds (see the module docstring).
        None reproduces the fixed share of D15/D17.
    after : after-convergence stages, run in order while time is left: names of model_v0_1_1.after strategies,
        "sdr" (sdr_multistart), or "auto" (choose_explore: sdr if >= MANY_SOLVES more solves fit, else
        perturb). ("starts",) is the E10 / D17 setting, ("starts", "auto") is D19. The default "d21" decides the
        tuple after the main L-BFGS with choose_after (D21: relax_spec when >= RELAX_MIN_LEFT s are left and
        fewer than MANY_SOLVES solves fit, else D19's tuple). History: D21 failed E18's rule (same-code noise),
        then passed the noise-aware E18b (2026-11-23), which made it the default.
    seed : random seed (LOBPCG block, random mixes, perturbations).
    precond : None (default) or "jacobi" / "diag": the main L-BFGS runs preconditioned (local_lbfgs.diag_scale;
        E21b arm W7). Later polishes are not preconditioned.
    inits : starting-point families of the portfolio (default ("spectral",), D15); E21b arm W4 adds "tone", "path".
    relax_kw : overrides merged into RELAX_SPEC for relax_spec (E21b arm W6: {"fit_polish": True}).
    regime_map : None (default) or {input_label: overrides}: after the input label is measured, apply that label's
        overrides of init_frac / inits / precond / relax_kw (E22: REGIME_MAP_E22). Unlisted labels keep the call's
        own settings, so the switch acts only on the labels it names.
    The defaults reproduce the v0.1.1 default exactly.
    wanted_starts : Track A2 (E19). If True and J > 0, inits.wanted_signal_starts adds <= 3 candidates built from
        the wanted signals ("wanted(k)": phase(S w_k) for the lowest generalized eigenvectors of (S^H A S, S^H S),
        and phase of the strongest s_j) to the spectral pool `cands`, with exact f. The main start is then the
        best f of the whole pool, so a wanted candidate can become it; "starts" and relax_spec read the same pool
        (sorted by f), so they see the new candidates too. Why: E13 found C's wanted signals weak (N b^2 = 0.035),
        so the spectral start (bottom of A's spectrum, set by the interference) never points at them; at
        intermediate strength the wanted directions can matter. Off by default until E19 decides (rule fixed in
        work_process.md E19). J = 0, or False: nothing is built, no random draw, the run is exactly the default.
        The time it takes (one N x J block product, a J x J eigenproblem, one N x <=3 product) is inside the
        solver clock, taken from the main L-BFGS.

    Returns core.Best with `.info`: features, start budget, start, L-BFGS info, and per after-stage summaries.
    """
    clock = Clock(max_time)
    rng = np.random.default_rng(seed)
    N = param.N
    info = {}
    b0 = Best(clock, N)
    b0.offer(np.asarray(param.x0, dtype=complex), param.objective(param.x0))     # safety net
    parts = [b0]
    try:
        A64 = as_c64(param.A)
        feats = features(param, A64, rng)
        info["features"] = feats
        # E21 stage 0: the input type, for the log only (no decision reads it). No rng draw, ~1 ms.
        try:
            info["input"] = input_features(param)
            info["input_label"] = input_label(info["input"])
        except Exception as e:                  # a label must never break a solve
            info["input"], info["input_label"] = {}, f"unknown ({type(e).__name__})"
        sw = (regime_map or {}).get(info["input_label"])
        if sw:                                   # E22: the label's own path (only for the labels the map names)
            init_frac = sw.get("init_frac", init_frac)
            inits = sw.get("inits", inits)
            precond = sw.get("precond", precond)
            relax_kw = sw.get("relax_kw", relax_kw)
        info["regime_switch"] = dict(sw) if sw else None

        # 1. spectral start, budget capped by the measured cost
        budget = init_frac * clock.left()
        if start_cap is not None:
            budget = min(budget, start_cap * feats["t_bp"])
        cands = []
        port, pinfo = portfolio(param, budget, rng, inits=tuple(inits), A64=A64, spectral_kw={"keep": cands})
        f0, lab0, x = port[0]
        if wanted_starts and param.J > 0:
            # Track A2 (E19): join the wanted-signal candidates to the pool; the main start is the best f of the
            # whole pool. The spectral entries of `cands` carry exact (complex128) f, like the wanted ones, so the
            # comparison is fair; port[0]'s f is the complex64 score and is only replaced if a wanted one wins.
            wc, winfo = wanted_signal_starts(param, A64)
            cands.extend(wc)
            info["wanted"] = winfo
            if wc:
                fw, labw, xw = min(wc, key=lambda c: c[0])
                f_pool = min(c[0] for c in cands if not c[1].startswith("wanted("))
                if fw < f_pool:
                    f0, lab0, x = fw, labw, xw
        info["start"] = {"label": lab0, "f": f0, "budget": budget, "t_end": clock.elapsed()}
        bs = Best(clock, N)
        bs.offer(x, f0)
        parts.append(bs)

        # 2. main L-BFGS: complex64, complex128 when it stalls, stop when that stalls too (E10)
        b = run_lbfgs(param, None, x_init=x, clock=clock, A64=A64, double_on_stall=True, stop_on_stall=True,
                      precond=precond)
        parts.append(b)
        info["local"] = dict(b.info, t_end=clock.elapsed(), f=b.f)
        t_main = info["local"]["t_end"] - info["start"]["t_end"]
        if isinstance(after, str):
            assert after == "d21", after
            after = choose_after(t_main, clock.left())
        info["after_plan"] = list(after)
        info["time_label"] = time_label(t_main, clock.left())
        info["regime_label"] = f"{info.get('input_label', 'unknown')}/{info['time_label']}"

        # 3. after convergence, in order, while time is left. "auto" picks the exploration move from the measured
        #    cost of one local solve in the previous stage (see choose_explore).
        # the pool label of the main start, which "starts" does not polish again: "spectral(v1)" -> "v1"; a
        # wanted-signal start (E19) is in the pool under its own label "wanted(k)"
        used = (lab0[len("spectral("):-1] if lab0.startswith("spectral(")
                else lab0 if lab0.startswith("wanted(") else None)
        info["after"] = []
        t_solve = None
        for name in after:
            if clock.left() <= 0.3:
                break
            if name == "auto":
                name = choose_explore(t_solve, clock.left())
            x_star = min((p for p in parts if p.x is not None), key=lambda p: p.f).x
            t_a = clock.elapsed()
            if name == "sdr":
                ba = sdr_multistart(param, x_star, clock, A64, rng)
            else:
                ba = run_after(name, param, x_star, clock, A64, rng, cands=cands, used_label=used,
                               relax_kw={**RELAX_SPEC, **(relax_kw or {})} if name == "relax_spec" else None)
            parts.append(ba)
            ai = ba.info
            if ai["n_attempts"]:
                t_solve = (clock.elapsed() - t_a) / ai["n_attempts"]
            info["after"].append({"strategy": name, "n_attempts": ai["n_attempts"], "n_improved": ai["n_improved"],
                                  "f": ba.f, "t_end": clock.elapsed(), "t_solve": t_solve})
    except Exception as e:                      # never fail: return the best point found before the error
        info["error"] = f"{type(e).__name__}: {e}"
    best = merge_best(clock, N, parts)
    info["t_end"] = clock.elapsed()
    best.info = info
    return best


def solver(param, max_time):
    """Grading interface, the v0.1.1 default (D22 on D21 on D19): no start cap (E13 rejected it); the input-type
    switch REGIME_MAP_E22 (dominant / spot -> tone and path starts, E22); after the main L-BFGS, relax_spec if >= 3 s
    are left and fewer than 100 solves fit, else starts then auto. run_regime's own regime_map default stays None,
    so earlier experiment scripts reproduce."""
    return run_regime(param, max_time, start_cap=None, regime_map=REGIME_MAP_E22).x

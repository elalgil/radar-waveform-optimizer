"""After-convergence strategies: what to do with the time left once L-BFGS is stuck at x* (model v0.2, E11).

Every strategy has the signature

    run_after(name, param, x_star, clock, A64, rng, cands=None, used_label=None) -> core.Best

* It starts from the stuck point x* (a converged local minimum: L-BFGS with the complex128 continuation, E9/E10).
* It runs until `clock.left()` falls below MIN_LEFT.
* It returns the best point found, never worse than x* (x* is offered first).
* Every local solve inside is `_polish`: L-BFGS (complex64, then complex128 when it stalls, then stop). That is
  the E10 setting, so the strategies differ only in *where they restart L-BFGS from*.

Strategies (docs/local_minima_research.md §4-5):
  none          do nothing (the control: f(x*))
  starts        L-BFGS from the spectral runners-up, then the tone and path starts (E10 "starts", D17 proposed)
  perturb       iterated local search: best x times exp(i sigma xi), xi ~ N(0, 1), sigma = 1 rad (E10 "perturb")
  rank2         the rank-2 lift escape: lowest eigenvectors u_j of S = A - Diag(y) at the current best point, lift
                along u_j, descend in rank 2, round, L-BFGS. After an improvement the eigenvectors are recomputed at
                the new point. Stops when lambda_min(S) >= 0 (certified global optimum) or all directions fail.
  guided        certificate-guided kick: rank-1 kicks phase(x + tau sqrt(N) e^{i phi} u_j), scored in one block
                product, L-BFGS from the best few
  window        random-window kick: phase noise (sigma = 1 rad) on a random 10% window. The control for "guided":
                same size, random place
  rank2_starts  hybrid: "rank2" for half the time left, then "starts"
  relax_lift    relax and round (E11b, E12): rank-r lift of x* along the lowest eigenvectors of S, L-BFGS on the
                rank-r relaxation for a share rho of the time left, randomized rounding, then L-BFGS from the
                roundings far from x* (best f first) until the time is up
  relax_rand    the same from a random rank-r point: no eigenvector. E12 asks whether starting at x* matters
  relax_spec    cheap relax and round (E16): the rank-r start is built from the spectral candidates we already have
                (best pair first, later rounds the next pairs plus noise), the relaxed solve is capped at a few
                block products (max_evals), and only the best `per_relax` roundings are polished before a new round.
                E20 options (relax_kw): rounding="sweep" (32 fixed rank-2 directions + diversity filter instead of
                grid + Gaussian draws) and fit_polish=True (cap the relaxed solve so the polish after it fits)
  lns          window large-neighbourhood search (E15, model_v0_1_1/lns.py): fix x* outside a window of m samples,
                re-solve the window's small unimodular sub-problem by SDR multistart, accept only decreases, and
                polish with full L-BFGS every few accepted windows
`.info` records every escape attempt (kind, f of its start, f after L-BFGS, time), the number of attempts, and
when the first improvement happened.
"""
import time

import numpy as np

from core import Best
from improved_baseline.utils import column_objectives, random_complex, rownorm

from .escape import (DIVERSE, escape_vectors, guided_kick_candidates, lift_rank, rank2_escape, round_candidates,
                     solve_rank_lbfgs, window_kick)
from .local_lbfgs import run_lbfgs
from .utils import SubClock

MIN_LEFT = 0.3           # seconds: do not start an escape with less time than this
IMPROVE = 1e-9           # relative decrease that counts as an improvement (far below the grader's 1e-4 tie rule)
STRATEGIES = ("none", "starts", "perturb", "rank2", "guided", "window", "rank2_starts", "relax_lift",
              "relax_rand", "lns", "relax_spec")
# relax_*: rank r, complex128 continuation of the relaxed solve, share rho of the time left for that solve.
# Defaults until the E12 pilot fixes them (docs/local_minima_research.md §6); run_after(relax_kw=...) overrides.
RELAX = {"rank": 2, "double": False, "rho": 0.5, "max_evals": None, "per_relax": None, "noise": 0.3,
         "rounding": "gauss", "fit_polish": False}
# fit_polish (E20): a new round must leave the relaxed solve at least FIT_MIN of the time left *and* a full polish
# (the last measured one) after it; otherwise "no polish fits" (see _relax). Fixed before E20, not tuned.
FIT_MIN = 0.25
# lns: window size m, seconds per window sub-solve, window kind, full polish after this many accepted windows.
# Defaults until the E15 pilot fixes them; run_after(lns_kw=...) overrides.
LNS = {"m": 128, "sub_t": 0.2, "kind": "contig", "polish_every": 5}


def _polish(param, x, clock, A64):
    """L-BFGS from x until it stalls in complex128 (E9/E10 setting) or the clock runs out."""
    return run_lbfgs(param, None, x_init=x, clock=clock, A64=A64, double_on_stall=True, stop_on_stall=True)


class _Tracker:
    """Best point of a strategy, plus the log of its escape attempts.

    Every value it compares is exact (complex128, `param.objective`). Why (O7, E11b): the L-BFGS best value is
    evaluated in complex64 when the run ends before its complex128 continuation, with a relative error of up to
    ~2e-6. Compared with the exact f* and the 1e-9 threshold, that noise counted as an "improvement" at all 19 rank2
    points of E11 that reported one. rank2 then recomputed its eigenvectors at the same point, instead of trying its
    other directions. Re-evaluating costs one complex128 matvec per attempt (~4 ms at N = 2048, ~15 ms at N = 4096),
    against ~1-4 s for the attempt itself.
    """

    def __init__(self, param, x_star, clock):
        self.param = param
        self.x_star = np.asarray(x_star, dtype=complex)
        self.clock = clock
        self.best = Best(clock, param.N)
        self.best.offer(np.asarray(x_star, dtype=complex), param.objective(x_star))
        self.f_star = self.best.f
        self.attempts = []
        self.t_first = None

    def offer(self, kind, f_start, b):
        """Record one attempt (b = the core.Best of its L-BFGS run); keep its point if it is better (exactly)."""
        f_end = None if b is None or b.x is None else float(self.param.objective(b.x))
        improved = f_end is not None and f_end < self.best.f * (1 - IMPROVE)
        if improved:
            self.best.offer(b.x, f_end)
            if self.t_first is None:
                self.t_first = self.clock.elapsed()
        self.attempts.append({"kind": kind, "f_start": f_start, "f_end": f_end,
                              "t": self.clock.elapsed(), "improved": bool(improved)})
        return improved


def _starts(param, T, clock, A64, rng, cands, used_label):
    """E10 'starts': spectral runners-up (best f first, not the one the main run used), then tone and path."""
    from .inits import quiet_path_starts, quiet_tone_starts
    starts = [(lab, x) for f, lab, x in sorted(cands or [], key=lambda c: c[0]) if lab not in (used_label, "x0")]
    starts += quiet_tone_starts(param)[:1] + quiet_path_starts(param)[:1]
    for lab, x in starts:
        if clock.left() <= MIN_LEFT:
            break
        T.offer(f"start:{lab}", None, _polish(param, x, clock, A64))


def _perturb(param, T, clock, A64, rng, sigma=1.0):
    while clock.left() > MIN_LEFT:
        x = T.best.x * np.exp(1j * sigma * rng.standard_normal(param.N))
        T.offer("perturb", None, _polish(param, x, clock, A64))


def _window(param, T, clock, A64, rng, frac=0.1, sigma=1.0):
    while clock.left() > MIN_LEFT:
        T.offer("window", None, _polish(param, window_kick(T.best.x, frac, sigma, rng), clock, A64))


EV_FRAC, EV_MAX = 0.35, 3.0   # eigenvector search: share of the time left, and a cap in seconds (selftest: 0.3 s
                              # found nothing on B_1, 1.5 s found lambda_min = -0.056)


def _rank2(param, T, clock, A64, rng, k=4, t=None, bm_max=0.8, info=None):
    """Rank-2 lift escapes. Eigenvectors at the current best; after an improvement they are recomputed, warm-started
    from the previous ones. A non-negative lowest Ritz value ends the strategy as "no direction found" (it is not a
    certificate: Ritz values are upper bounds)."""
    rounds, U_prev = [], None
    while clock.left() > MIN_LEFT:
        w, U, ev = escape_vectors(A64, T.best.x, k, min(EV_FRAC * clock.left(), EV_MAX), rng, X0=U_prev)
        U_prev = U.astype(np.complex64)
        rounds.append({"lambda": [float(v) for v in w], "t_ev": ev["t"], "found": bool(w[0] < 0)})
        if w[0] >= 0:                                   # no negative Ritz value found in the time given
            break
        improved = False
        for j in range(U.shape[1]):
            if w[j] >= 0 or clock.left() <= MIN_LEFT:
                break
            x0, r = rank2_escape(A64, T.best.x, U[:, j], min(0.15 * clock.left(), bm_max), rng, t=t)   # t: line search
            if clock.left() <= MIN_LEFT:
                break
            if T.offer(f"rank2:u{j + 1}", r["f_round"], _polish(param, x0, clock, A64)):
                improved = True
                break
        if not improved:
            break                                       # every direction tried from this point
    if info is not None:
        info["rank2_rounds"] = rounds


def _spec_start(cands, used_label, rank, k, noise, rng, N):
    """Rank-r start from the spectral candidates (E16): round k uses candidates k*rank .. k*rank + rank - 1 (best f
    first, cycling), and from round 1 on adds complex noise of relative size `noise` for diversity. Why: the
    candidates are already low-energy points (f ~ 0.20 vs ~1.0 for a random start), so the relaxation starting from
    them is good after ~100 block products instead of ~400 (E16 curve on B_1/C_1)."""
    cs = [c for c in sorted(cands or [], key=lambda c: c[0]) if c[1] != "x0"]
    if len(cs) < rank:
        return None
    cols = [cs[(k * rank + j) % len(cs)][2] for j in range(rank)]
    Y0 = np.stack([np.asarray(c, dtype=complex) for c in cols], axis=1)
    if k > 0 and noise:
        Y0 = Y0 + noise * random_complex(rng, Y0.shape)
    return rownorm(Y0)


def _diverse_rest(rest, polished, diverse=DIVERSE):
    """The unpolished roundings of a round, best f first, without those whose overlap |x^H x_p| / N with a point
    already polished in that round is >= `diverse` (the same 0.95 basin threshold as escape.round_candidates)."""
    N = len(polished[0]) if polished else 1
    return [c for c in rest if all(abs(np.vdot(xp, c[2])) / N < diverse for xp in polished)]


def _relax(param, T, clock, A64, rng, start, rank=2, double=False, rho=0.5, max_evals=None, per_relax=None,
           noise=0.3, rounding="gauss", fit_polish=False, cands=None, used_label=None, info=None):
    """Relax and round (E12). One round: a rank-`rank` start (the lift of x* for start="lift", else random), L-BFGS on
    the relaxation for rho * (time left), rounding, then L-BFGS (`_polish`) from the candidates far from x*, lowest f
    first, until the time is up. Only if every candidate is used does a new round start, from a random point.
    E16 options: start="spec" (warm start from the spectral candidates, every round), max_evals (cap on the relaxed
    solve in block products), per_relax (polish only the best per_relax roundings, then start a new round).

    Why polish several roundings and drop those near x*: E11b. The lowest-f rounding of a barely-moved relaxation is
    x* itself, and rounding a converged one gives poor points (f 6-10x f*) that L-BFGS turns into better minima
    than x* (34 of 36 tries). So the value is in the polish, and the order among far candidates is only a heuristic.

    E20 options (defaults "gauss" / False keep E16 and D21 exactly: same code path, same rng draws):
    rounding : "gauss" or "sweep", passed to escape.round_candidates (rank 2 only; see its docstring). Why (review
        Direction 4.1): with per_relax = 1 only the best rounding is polished, so the rounding goes straight into f.
    fit_polish : if True, the relaxed solve gets min(rho * left, left - t_hat) seconds (and still at most max_evals
        block products), where t_hat is the measured duration of the last polish in this run (round 0: left / 2).
        Why: in E16, D (N = 4096) tied with "starts" at R = 2-3 s because 200 block products took most of the budget
        and no polish fitted after the relaxation (and E12 saw the same at R = 6 s). A relaxation that cannot be
        polished is wasted, so the relaxation is cut to leave room for the polish it feeds.
        "No polish fits" (left - t_hat < FIT_MIN * left: a full polish would leave the relaxation less than a
        quarter of the time left, or none at all). Never a negative or tiny relaxed budget; instead:
          1. if the last round left unpolished roundings far from x* and not near-duplicates (overlap < 0.95) of
             the one polished, polish the next one with all the time left: it costs no relaxation, so it is the
             longest polish possible, and a truncated L-BFGS run still only offers points that are better (the
             tracker keeps x* otherwise);
          2. else run a last round with the relaxed budget floored at FIT_MIN * left (and the truncated polish
             after it), rather than leave the time idle: idle time gains nothing, the floor keeps the relaxation
             from being a handful of products, and the tracker never returns a worse point.
        Round 0 always fits (t_hat = left / 2 leaves the relaxation left / 2 >= FIT_MIN * left).
    """
    N = param.N
    rounds, first = [], True
    t_pol, pending = None, []          # fit_polish: last measured polish time; unpolished roundings of the last round
    while clock.left() > MIN_LEFT:
        if fit_polish and t_pol is not None and pending and clock.left() - t_pol < FIT_MIN * clock.left():
            f_r, _, x = pending.pop(0)                    # case 1 of "no polish fits": no new relaxation
            t1 = clock.elapsed()
            T.offer("relax:leftover", f_r, _polish(param, x, clock, A64))
            t_pol = clock.elapsed() - t1
            rounds[-1]["n_polished"] += 1
            rounds[-1]["n_leftover"] = rounds[-1].get("n_leftover", 0) + 1
            rounds[-1]["t_polish"].append(t_pol)
            continue
        r = {"start": start if first else "random"}
        Y0 = None
        if start == "lift" and first:
            w, U, ev = escape_vectors(A64, T.x_star, max(4, rank - 1), min(EV_FRAC * clock.left(), EV_MAX), rng)
            r.update({"lambda": float(w[0]), "t_ev": ev["t"]})
            if w[0] < 0:
                Y0, r["t_lift"] = lift_rank(T.x_star, U, rank, A64)
            else:
                r["start"] = "random (no negative Ritz value)"
        if start == "spec":
            Y0 = _spec_start(cands, used_label, rank, len(rounds), noise, rng, N)
            r["start"] = "spec" if Y0 is not None else "random (no spectral candidates)"
        if Y0 is None:
            Y0 = rownorm(random_complex(rng, (N, rank)))
        if clock.left() <= MIN_LEFT:
            break
        left = clock.left()
        budget = rho * left
        if fit_polish:
            t_hat = 0.5 * left if t_pol is None else t_pol
            fits = left - t_hat >= FIT_MIN * left
            budget = min(budget, left - t_hat if fits else FIT_MIN * left)      # case 2 of "no polish fits": floor
            r["fit"] = {"left": left, "t_hat": t_hat, "budget": budget, "mode": "fit" if fits else "floor"}
        Y, F, si = solve_rank_lbfgs(A64, Y0, budget, A128=param.A if double else None,
                                    max_evals=max_evals)
        cands_r = round_candidates(A64, Y, T.x_star, rng, rounding=rounding)
        r.update({"F_gain": (T.f_star - F) / abs(T.f_star), "evals": si["evals"], "t_solve": si["t"],
                  "n_cands": len(cands_r), "n_polished": 0})
        if rounding != "gauss" or fit_polish:          # E20 fields only, so E12/E16 rows look as before
            r.update({"rounding": rounding if rank == 2 else "gauss", "t_polish": []})
        rounds.append(r)
        todo = cands_r[:per_relax] if per_relax else cands_r
        polished = []
        for f_r, ov, x in todo:
            if clock.left() <= MIN_LEFT:
                break
            t1 = clock.elapsed()
            T.offer(f"relax:{r['start']}", f_r, _polish(param, x, clock, A64))
            r["n_polished"] += 1
            if fit_polish:
                t_pol = clock.elapsed() - t1
                r["t_polish"].append(t_pol)
                polished.append(x)
        if fit_polish:
            pending = _diverse_rest(cands_r[len(polished):], polished) if polished else []
        first = False
    if info is not None:
        info["relax_rounds"] = rounds


def _lns(param, T, clock, A64, rng, info=None, **kw):
    """Window LNS (lns.lns_search). Every new best point goes to the tracker with its exact value; the attempt log
    gets one row per accepted window, so n_improved counts accepted windows plus improving polishes."""
    from .lns import lns_search

    def on_point(x, f):
        f_exact = float(param.objective(x))
        if f_exact < T.best.f * (1 - IMPROVE):
            T.best.offer(x, f_exact)
            if T.t_first is None:
                T.t_first = clock.elapsed()
            T.attempts.append({"kind": "lns", "f_start": None, "f_end": f_exact, "t": clock.elapsed(),
                               "improved": True})

    st = lns_search(param, T.best.x, clock, rng, lambda x: _polish(param, x, clock, A64), min_left=MIN_LEFT,
                    on_point=on_point, **kw)
    if info is not None:
        info["lns"] = st


def _guided(param, T, clock, A64, rng, k=4, tries=4, info=None):
    """Certificate-guided rank-1 kicks: score all kick candidates in one block product, polish the best few.
    Eigenvectors as in _rank2 (time share, warm start, "no direction found" ends the strategy)."""
    rounds, U_prev = [], None
    while clock.left() > MIN_LEFT:
        w, U, ev = escape_vectors(A64, T.best.x, k, min(EV_FRAC * clock.left(), EV_MAX), rng, X0=U_prev)
        U_prev = U.astype(np.complex64)
        rounds.append({"lambda": [float(v) for v in w], "t_ev": ev["t"], "found": bool(w[0] < 0)})
        if w[0] >= 0:
            break
        C = guided_kick_candidates(T.best.x, U[:, w < 0])
        f = column_objectives(A64, C.astype(np.complex64))
        improved = False
        for i in np.argsort(f)[:tries]:
            if clock.left() <= MIN_LEFT:
                break
            if T.offer("guided", float(f[i]), _polish(param, C[:, i], clock, A64)):
                improved = True
                break
        if not improved:
            break
    if info is not None:
        info["guided_rounds"] = rounds


def run_after(name, param, x_star, clock, A64, rng, cands=None, used_label=None, relax_kw=None, lns_kw=None):
    """Run after-convergence strategy `name` (see STRATEGIES) from the stuck point x_star until the clock ends.

    Parameters
    ----------
    x_star : the converged point. clock : core.Clock or utils.SubClock (its deadline is the end of the budget).
    A64 : complex64 copy of A. rng : numpy Generator.
    cands : spectral candidates as (f, label, x) (from spectral_start(keep=...)), for "starts" and the hybrid.
    used_label : the spectral candidate the main run started from (not repeated by "starts").
    relax_kw : overrides of RELAX (rank, double, rho, max_evals, per_relax, noise, rounding, fit_polish) for
        relax_lift / relax_rand / relax_spec (the E12 and E16 pilots use it; rounding and fit_polish are E20's).
    lns_kw : overrides of LNS (m, sub_t, kind, polish_every) for lns (the E15 pilot uses it).

    Returns core.Best with `.info` = {strategy, f_star, attempts, n_attempts, n_improved, t_first_improvement, ...}.
    """
    t0 = time.perf_counter()
    T = _Tracker(param, x_star, clock)
    info = {"strategy": name, "f_star": T.f_star}
    try:
        if name == "none":
            pass
        elif name == "starts":
            _starts(param, T, clock, A64, rng, cands, used_label)
        elif name == "perturb":
            _perturb(param, T, clock, A64, rng)
        elif name == "window":
            _window(param, T, clock, A64, rng)
        elif name == "rank2":
            _rank2(param, T, clock, A64, rng, info=info)
        elif name == "guided":
            _guided(param, T, clock, A64, rng, info=info)
        elif name in ("relax_lift", "relax_rand", "relax_spec"):
            _relax(param, T, clock, A64, rng, {"relax_lift": "lift", "relax_rand": "random", "relax_spec": "spec"}[name],
                   **{**RELAX, **(relax_kw or {})}, cands=cands, used_label=used_label, info=info)
        elif name == "lns":
            _lns(param, T, clock, A64, rng, info=info, **{**LNS, **(lns_kw or {})})
        elif name == "rank2_starts":
            _rank2(param, T, SubClock(clock, 0.5 * clock.left()), A64, rng, info=info)
            _starts(param, T, clock, A64, rng, cands, used_label)
        else:
            raise ValueError(f"unknown strategy {name!r}; choose from {STRATEGIES}")
    except Exception as e:                      # never lose x* or an improvement to a failing escape
        info["error"] = f"{type(e).__name__}: {e}"
    info.update({"attempts": T.attempts, "n_attempts": len(T.attempts),
                 "n_improved": sum(a["improved"] for a in T.attempts), "t_first_improvement": T.t_first,
                 "t_used": time.perf_counter() - t0})
    T.best.info = info
    return T.best

"""E23: threshold sensitivity of the input-type switch (D22) - where does the quiet-path start stop helping?
From code/, with RADAR_MACHINE set (one process, nothing else running, plugged in, kept awake):

    python experiments/e23_thresholds.py levels                # build every level once: features + label (no runs)
    python experiments/e23_thresholds.py run    [--out PATH]   # resumable
    python experiments/e23_thresholds.py report [--out PATH]   # -> results/e23_report.md

Why: D22 switches on two thresholds set from definitions and the gaps between known instances (work_process.md §7.6):
n_eff < 50 (dominant) and spread_f < 0.6 (spot). E23 step 1 (no runs, 2026-11-27) found every measured point either
at n_eff 2.5-15 (switched) or at n_eff 650-1005 (not switched): the threshold 50 sits in an empty gap, so the data
cannot say where the path stops helping. E23 fills the gap with two generated gradients that each move one feature.

Setup (team choice 2026-11-27: 2 fresh instances per level, N = 2048):
  * Dominance gradient (moves n_eff, keeps the band full): K = 2N long tones over the whole band (background) plus
    8 strong long tones at random frequencies holding a share s of the energy, s in {0.05, 0.15, 0.30, 0.45, 0.65}
    (n_eff from several hundred down to ~20).
  * Concentration gradient (moves spread_f, keeps many sources): K = 2N long tones (+10% chirps) whose frequencies lie
    in one band of width w in {0.75, 0.50, 0.35, 0.20, 0.10} (spread_f from ~0.9 down to ~0.45).
  * Seeds of the generator: 2300 + 100 * gradient + 10 * level + k (k = 0, 1): never used before.
  * Arms (same seed, order rotated), all with start_cap=None:
      D21    run_regime(...) with no regime map: the reference (the D22 default would already use the path at the
             levels it labels dominant/spot, which would make the comparison same-code there)
      D21b   the same again (A/A noise)
      path   run_regime(..., inits=("spectral", "tone", "path")): the D22 path forced, whatever the label
    T = 5 s and 20 s, seeds 0 and 1. 2 gradients x 5 levels x 2 instances x 2 seeds x 2 runs x 3 arms = 240 runs.
  * Recorded per instance: all input features and the label (regime.input_features / input_label).

Rule (fixed before the run; work_process E23). g = (f_D21 - f_path) / max(|f_D21|, 1e-2), a = (f_D21 - f_D21b) / ...
  Validity: over all points, |mean a| <= max(0.5%, 2 SE); else E23 proposes nothing.
  Per gradient, run length and level (4 points: 2 instances x 2 seeds):
    beneficial  if mean g >= +0.5% and >= 2 SE and both instances' mean g > 0;
    harmful     if mean g <= -0.5% and <= -2 SE.
  Proposed threshold, per gradient and run length: order the levels from far from the public instances (low n_eff /
  low spread_f) to close; take the contiguous run of beneficial levels from the far end; the threshold is placed
  between the last level of that run and the next one (geometric mean of their median n_eff; arithmetic mean of
  their median spread_f). No beneficial level: no threshold (the path does not help on that gradient). The proposal
  is the more conservative of the two run lengths (the lower value), and is capped so that every public instance
  stays on the default with margin: n_eff <= 300 (public B/C/D: 653-1340), spread_f <= 0.85 (public 0.99, H sets
  >= 0.88). A harmful level must lie outside the proposed switch region.
  E23 changes no default: a threshold different from today's (50 / 0.6) is a default change and must be confirmed
  on a fresh set (E24) before adoption. The per-level table is the per-type view.
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
for _p in (HERE, CODE, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from e21a_baseline_profile import keep_awake  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from model_v0_1_1.regime import N_EFF_DOMINANT, SPREAD_SPOT, input_features, input_label, run_regime  # noqa: E402
from regime_instances import _assemble, _class  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "e23_thresholds.json")
N = 2048
GRADIENTS = {"dominance": [0.05, 0.15, 0.30, 0.45, 0.65],        # share of the 8 strong tones (far = high share)
             "concentration": [0.75, 0.50, 0.35, 0.20, 0.10]}    # occupied band width (far = narrow band)
FEATURE = {"dominance": "n_eff", "concentration": "spread_f"}
N_STRONG = 8
INSTANCES = (0, 1)
SEEDS = (0, 1)
RUNS = {"short": 5.0, "long": 20.0}
ARMS = {"D21": {}, "D21b": {}, "path": {"inits": ("spectral", "tone", "path")}}
REF, AA, NEW = "D21", "D21b", "path"
FLOOR = 1e-2
CAP = {"n_eff": 300.0, "spread_f": 0.85}
CURRENT = {"n_eff": float(N_EFF_DOMINANT), "spread_f": float(SPREAD_SPOT)}


def make_level(grad, lev, k):
    """Instance k of level lev (index into GRADIENTS[grad]) of a gradient. Built from regime_instances' source
    classes, energies normalized per class so that sum ||c_i||^2 = N (the package's scaling)."""
    seed = 2300 + 100 * list(GRADIENTS).index(grad) + 10 * lev + k
    rng = np.random.default_rng(seed)
    K = 2 * N
    x = GRADIENTS[grad][lev]
    name = f"E23-{grad}-{lev}-{k}"
    if grad == "dominance":
        return _assemble(N, [(x, _class(rng, N, N_STRONG, "tone")),
                             (1.0 - x, _class(rng, N, K, "tone"))], name)
    lo = rng.uniform(-0.5, 0.5 - x)
    nt, nc = K - K // 10, K // 10
    return _assemble(N, [(0.9, _class(rng, N, nt, "tone", rng.uniform(lo, lo + x, nt))),
                         (0.1, _class(rng, N, nc, "chirp", rng.uniform(lo, lo + x, nc)))], name)


def cmd_levels(a=None):
    """Build every level's instances once and print their features and labels (cheap; no solver runs)."""
    out = {}
    for grad, vals in GRADIENTS.items():
        for lev, x in enumerate(vals):
            for k in INSTANCES:
                p = make_level(grad, lev, k)
                ft = input_features(p)
                out[f"{grad}|{lev}|{k}"] = dict(ft, label=input_label(ft), x=x)
                print(f"{grad:13s} level {lev} ({'share' if grad == 'dominance' else 'band'} {x:.2f}) k={k}: "
                      f"n_eff={ft['n_eff']:.1f} spread_f={ft['spread_f']:.2f} q_free={ft['q_free']:.2f} "
                      f"label={out[f'{grad}|{lev}|{k}']['label']}", flush=True)
                del p
    return out


def run_one(p, arm, T, seed):
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, seed=seed, **ARMS[arm])
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "label": i.get("input_label"),
            "regime_label": i.get("regime_label"), "start": i.get("start", {}).get("label"),
            "plan": i.get("after_plan"), "error": i.get("error")}


def cmd_run(a):
    keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": machine_info(), "features": {}, "runs": {}}
    if res["machine"]["id"] != machine_info()["id"]:
        raise SystemExit(f"results file is from {res['machine']['id']}, this is {machine_info()['id']}")
    R, arms, n_pt = res["runs"], list(ARMS), 0
    for grad, vals in GRADIENTS.items():
        for lev in range(len(vals)):
            for k in INSTANCES:
                keys = [f"{grad}|{lev}|{k}|{s}|{run}|{arm}" for s in SEEDS for run in RUNS for arm in arms]
                if all(key in R for key in keys):
                    n_pt += len(keys) // len(arms)
                    continue
                t0 = time.perf_counter()
                p = make_level(grad, lev, k)
                ft = input_features(p)
                res["features"][f"{grad}|{lev}|{k}"] = dict(ft, label=input_label(ft), x=vals[lev])
                print(f"--- {grad} level {lev} k={k}: n_eff={ft['n_eff']:.1f} spread_f={ft['spread_f']:.2f} "
                      f"label={input_label(ft)} (built in {time.perf_counter() - t0:.1f} s)", flush=True)
                for s in SEEDS:
                    for run, T in RUNS.items():
                        r0 = n_pt % len(arms)
                        n_pt += 1
                        for arm in arms[r0:] + arms[:r0]:
                            key = f"{grad}|{lev}|{k}|{s}|{run}|{arm}"
                            if key in R:
                                continue
                            r = run_one(p, arm, T, s)
                            R[key] = r
                            flag = ("  LATE" if r["time"] > 0.9 * T + 0.1 else "") + \
                                   (f"  ERROR {r['error']}" if r["error"] else "")
                            print(f"  {grad} L{lev} k{k} s{s} {run:5s} {arm:4s} f={r['f']:.6f} t={r['time']:.2f}s "
                                  f"start={r['start']} label={r['regime_label']}{flag}", flush=True)
                            json.dump(res, open(a.out, "w"), indent=1)
                del p


def _g(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def cmd_report(a):
    res = json.load(open(a.out))
    R, F = res["runs"], res["features"]
    pct = lambda x: f"{100 * x:+.2f}%"  # noqa: E731
    pts = {}
    for key, v in R.items():
        grad, lev, k, s, run, arm = key.split("|")
        pts.setdefault((grad, int(lev), k, s, run), {})[arm] = v
    pts = {q: v for q, v in pts.items() if all(arm in v for arm in ARMS)}
    late = sum(r["time"] > 0.9 * r["T"] + 0.1 for v in pts.values() for r in v.values())
    errs = sum(bool(r["error"]) for v in pts.values() for r in v.values())
    aa = [_g(v[REF]["f"], v[AA]["f"]) for v in pts.values()]
    se_aa = float(np.std(aa, ddof=1) / np.sqrt(len(aa))) if len(aa) > 1 else 0.0
    valid = bool(aa) and abs(float(np.mean(aa))) <= max(0.005, 2 * se_aa)
    L = [f"# E23 report: threshold sensitivity of the input-type switch (`experiments/e23_thresholds.py`)\n",
         f"Machine: `{res['machine']['id']}`. g = (f_D21 - f_path) / max(|f_D21|, {FLOOR:g}): the gain of forcing the "
         f"D22 path (tone + quiet-path starts) over D21, whatever the label. Late runs {late}, errors {errs}.\n",
         f"Validity: A/A mean {pct(np.mean(aa)) if aa else '-'} over {len(aa)} points (sd {100 * np.std(aa):.2f}%, "
         f"bound {100 * max(0.005, 2 * se_aa):.2f}%) -> " + ("valid" if valid else "**INVALID: proposes nothing**") + "\n",
         f"Current thresholds: n_eff < {CURRENT['n_eff']:g} (dominant), spread_f < {CURRENT['spread_f']:g} (spot). "
         f"Caps (public instances stay on the default): n_eff <= {CAP['n_eff']:g}, spread_f <= {CAP['spread_f']:g}.\n"]
    proposal = {}
    for grad, vals in GRADIENTS.items():
        feat = FEATURE[grad]
        L.append(f"\n## {grad} gradient (moves {feat})\n")
        for run in RUNS:
            L.append(f"\n### {run} run (T = {RUNS[run]:g} s)\n")
            L.append(f"| level | {'strong share' if grad == 'dominance' else 'band width'} | median {feat} | labels | "
                     f"mean g (SE) | instances | A/A | verdict |")
            L.append("|---|---|---|---|---|---|---|---|")
            levels = []
            for lev, x in enumerate(vals):
                P = {q: v for q, v in pts.items() if q[0] == grad and q[1] == lev and q[4] == run}
                if not P:
                    continue
                g = [_g(v[REF]["f"], v[NEW]["f"]) for v in P.values()]
                se = float(np.std(g, ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("inf")
                inst = {}
                for q, v in P.items():
                    inst.setdefault(q[2], []).append(_g(v[REF]["f"], v[NEW]["f"]))
                fv = [F[f"{grad}|{lev}|{k}"][feat] for k in inst if f"{grad}|{lev}|{k}" in F]
                labs = sorted({F[f"{grad}|{lev}|{k}"]["label"] for k in inst if f"{grad}|{lev}|{k}" in F})
                m = float(np.mean(g))
                ben = m >= 0.005 and m >= 2 * se and all(np.mean(x_) > 0 for x_ in inst.values())
                harm = m <= -0.005 and m <= -2 * se
                verdict = "beneficial" if ben else ("harmful" if harm else "no clear effect")
                levels.append((lev, float(np.median(fv)) if fv else float("nan"), verdict))
                aat = [_g(v[REF]["f"], v[AA]["f"]) for v in P.values()]
                L.append(f"| {lev} | {x:.2f} | {np.median(fv):.3g} | {', '.join(labs)} | {pct(m)} ({100 * se:.2f}) | "
                         + ", ".join(pct(np.mean(x_)) for x_ in inst.values()) + f" | {pct(np.mean(aat))} | {verdict} |")
            # Level 0 is the end CLOSE to the public instances (n_eff ~550 / spread_f 0.93), the last level the far end
            # (n_eff ~8 / spread_f 0.47). The rule counts the contiguous beneficial levels from the FAR end. (Fixed
            # 2026-11-27 after the first report: the loop had started at level 0, the close end; rule unchanged.)
            run_ben, thr = [], None
            for lev, fv, verdict in sorted(levels, key=lambda t: -t[0]):
                if verdict != "beneficial":
                    break
                run_ben.append((lev, fv))
            if run_ben:
                last = run_ben[-1]
                nxt = next((fv for lev, fv, _ in levels if lev == last[0] - 1), None)
                if nxt is None:
                    thr = CAP[feat]
                elif feat == "n_eff":
                    thr = float(np.sqrt(last[1] * nxt))
                else:
                    thr = float((last[1] + nxt) / 2)
                thr = min(thr, CAP[feat])
            harm_in = [lev for lev, fv, v in levels if v == "harmful" and thr is not None and fv < thr]
            proposal.setdefault(grad, {})[run] = (thr, harm_in)
            L.append(f"\nBeneficial run from the far end: levels {[l_ for l_, _ in run_ben] or 'none'}; proposed "
                     f"threshold {feat} < {thr:.3g}" if thr is not None else
                     f"\nNo beneficial level from the far end: no threshold on this gradient ({run})")
            if harm_in:
                L.append(f" (harmful level(s) {harm_in} inside the proposed region: proposal rejected)")
    L.append("\n## Proposal (rule fixed before the run)\n")
    for grad, by_run in proposal.items():
        feat = FEATURE[grad]
        thrs = [t for t, h in by_run.values() if t is not None and not h]
        if not valid:
            L.append(f"* {feat}: E23 invalid, no proposal.")
        elif len(thrs) < len(RUNS):
            L.append(f"* {feat}: no threshold supported in both runs; keep today's {CURRENT[feat]:g}.")
        else:
            t = min(thrs)
            change = "unchanged" if abs(t - CURRENT[feat]) / CURRENT[feat] < 0.05 else "a change"
            L.append(f"* {feat}: proposed threshold < {t:.3g} (today {CURRENT[feat]:g}): {change}"
                     + ("; needs confirmation on a fresh set (E24) before adoption." if change == "a change" else "."))
    L.append("\nE23 changes no default.")
    out = os.path.join(RES, "e23_report.md") if a.out == OUT else os.path.splitext(a.out)[0] + "_report.md"
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["levels", "run", "report"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"levels": cmd_levels, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""E21b: alternative paths per input type, against the default (docs/E21_regime_detection_plan.md §5c; E21a).
From code/, with RADAR_MACHINE set (one process, nothing else running, plugged in, kept awake):

    python experiments/e21b_paths.py run    [--only T1 ...] [--seeds ...] [--out PATH]   # resumable
    python experiments/e21b_paths.py report [--out PATH]                                  # -> e21b_report.md

Question: on the input types where E21a found a mechanism (T3 spot and T6 dominant: ill-conditioned, iteration-
limited at N = 2048; T2 partial-band: the most multi-basin), does a different workflow beat the default, beyond
same-code noise? T1 (public B_1, B_2) is the control. Exploration: E21b changes no default; a candidate goes to E22
(confirmation on fresh instances, behind a feature-based switch that leaves every public instance on the default).

Setup (team choices 2026-11-23: types T1, T2, T3, T6; E21a's instances with new seeds; the preconditioner built):
  * Arms (model_v0_1_1.regime.run_regime; all start_cap=None, same seed):
      W0   the default (D21 on D19)                         reference
      W0b  the default again                                A/A control (same-code noise)
      W2   after=("sdr",): SDR multistart in the leftover   T2: exact null space -> sampling the SDP factor
      W4   inits=("spectral", "tone", "path")               T2 (and T3): time-frequency starts for gapped spectra
      W5   init_frac=0.15                                   T3/T6: more of the budget for the slow descent
      W6   relax_kw={"fit_polish": True}                    T1/T2: E20's per-type view (+0.6-0.8% on B/C at 6 s)
      W7   precond="jacobi" (main L-BFGS)                   T3/T6: ill-conditioning (E21a). Variant chosen on a
           development instance (T6 k = 5, not in E21b): "jacobi" (2/N A_nn) beat no preconditioner by ~3-4% and the
           exact Hessian diagonal lost (floored negative entries distort the metric). Expect a small effect: A's
           diagonal is nearly uniform on T6 (scale 0.70-1.13), the ill-conditioning is in frequency, not samples.
    Arm order rotated per point (machine drift). T = 5 s and 20 s, fresh complete calls, f exact.
  * Points: T1 (B_1, B_2), T2, T3, T6 (regime_instances k = 0, 1, as E21a), seeds 2 and 3 (E21a used 0, 1):
    4 types x 2 instances x 2 seeds x 2 runs = 32 points, 224 runs, ~42 min.
  * Affected points (the E18 lesson): W2 and W6 change only the after stage, so a point counts only if that arm's
    run made at least one after-stage attempt (on iteration-limited points they run the default's code); W4, W5,
    W7 change the main stage, so every point counts.

Rule (fixed before the run; work_process E21b). g = (f_W0 - f_arm) / max(|f_W0|, 1e-2), a = (f_W0 - f_W0b) / ...
  Validity first: over all points, |mean a| <= max(0.5%, 2 SE); else E21b selects nothing.
  Per (type, arm, run length), on the arm's affected points (>= 3 needed):
    candidate if  mean g >= +0.5% and >= 2 SE,  better on both instances of the type (instance mean g >= +0.1%),
                  and the worst point >= min(-1%, the type's worst A/A point in that run length).
  4 types x 6 arms x 2 runs = 48 cells: ~1-2 false candidates expected by chance, which is why E22 must confirm on
  fresh instances. Also reported: regret vs the best known f (E21a's references and runs, and E21b's runs).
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
from e21a_baseline_profile import OUT as E21A_OUT, keep_awake, load_type  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402
from regime_instances import TYPE_NAME  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "e21b_paths.json")
ARMS = {
    "W0": {},
    "W0b": {},
    "W2": {"after": ("sdr",)},
    "W4": {"inits": ("spectral", "tone", "path")},
    "W5": {"init_frac": 0.15},
    "W6": {"relax_kw": {"fit_polish": True}},
    "W7": {"precond": "jacobi"},
}
REF, AA = "W0", "W0b"
NEW = ["W2", "W4", "W5", "W6", "W7"]
AFTER_ONLY = {"W2", "W6"}
TYPES = ["T1", "T2", "T3", "T6"]
INSTANCES = (0, 1)
SEEDS = (2, 3)
RUNS = {"short": 5.0, "long": 20.0}
FLOOR, TIE = 1e-2, 1e-3


def run_one(p, arm, T, seed):
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, seed=seed, **ARMS[arm])
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    loc = i.get("local", {})
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "N": p.N,
            "regime_label": i.get("regime_label"), "start": i.get("start", {}).get("label"),
            "plan": i.get("after_plan"), "left_after_main": 0.9 * T - loc.get("t_end", 0.0),
            "evals": loc.get("evals"), "precond": loc.get("precond"),
            "after": [(a["strategy"], a["n_attempts"], a["n_improved"]) for a in i.get("after", [])],
            "error": i.get("error")}


def _affected(arm, row):
    if arm in AFTER_ONLY:
        return any(n > 0 for _, n, _ in (row.get("after") or []))
    return True


def cmd_run(a):
    keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": machine_info(), "arms": {k: str(v) for k, v in ARMS.items()}, "runs": {}}
    if res["machine"]["id"] != machine_info()["id"]:
        raise SystemExit(f"results file is from {res['machine']['id']}, this is {machine_info()['id']}")
    R = res["runs"]
    arms = list(ARMS)
    n_pt = 0
    for t in (a.only or TYPES):
        for k in (a.instances or INSTANCES):
            keys = [f"{t}|{k}|{s}|{run}|{arm}" for s in (a.seeds or SEEDS) for run in RUNS for arm in arms]
            if all(key in R for key in keys):
                n_pt += len(keys) // len(arms)
                continue
            t0 = time.perf_counter()
            p = load_type(t, k)
            print(f"--- {t} ({TYPE_NAME[t]}) k={k}: N={p.N} K={p.K} (loaded in {time.perf_counter() - t0:.1f} s)",
                  flush=True)
            for s in (a.seeds or SEEDS):
                for run, T in RUNS.items():
                    r0 = n_pt % len(arms)
                    n_pt += 1
                    for arm in arms[r0:] + arms[:r0]:                     # rotate the order (machine drift)
                        key = f"{t}|{k}|{s}|{run}|{arm}"
                        if key in R:
                            continue
                        r = run_one(p, arm, T, s)
                        R[key] = r
                        flag = ("  LATE" if r["time"] > 0.9 * T + 0.1 else "") + \
                               (f"  ERROR {r['error']}" if r["error"] else "")
                        print(f"  {t} k{k} s{s} {run:5s} {arm:3s} f={r['f']:.6f} t={r['time']:.2f}s start={r['start']} "
                              f"plan={r['plan']} after={r['after']} label={r['regime_label']}{flag}", flush=True)
                        json.dump(res, open(a.out, "w"), indent=1)
            del p


def _g(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def cmd_report(a):
    res = json.load(open(a.out))
    R = res["runs"]
    E21A = json.load(open(E21A_OUT))["runs"] if os.path.exists(E21A_OUT) else {}
    pct = lambda x: f"{100 * x:+.2f}%"  # noqa: E731
    pts = {}
    for key, v in R.items():
        t, k, s, run, arm = key.split("|")
        pts.setdefault((t, k, s, run), {})[arm] = v
    pts = {q: v for q, v in pts.items() if all(arm in v for arm in ARMS)}
    late = sum(r["time"] > 0.9 * r["T"] + 0.1 for v in pts.values() for r in v.values())
    errs = sum(bool(r["error"]) for v in pts.values() for r in v.values())
    aa = [_g(v[REF]["f"], v[AA]["f"]) for v in pts.values()]
    se_aa = float(np.std(aa, ddof=1) / np.sqrt(len(aa))) if len(aa) > 1 else 0.0
    valid = bool(aa) and abs(float(np.mean(aa))) <= max(0.005, 2 * se_aa)
    best = {}
    for (t, k, s, run), v in pts.items():
        cand = [r["f"] for r in v.values()] + [r["f"] for kk, r in E21A.items() if kk.startswith(f"{t}|{k}|")]
        best[(t, k)] = min(cand + [best.get((t, k), np.inf)])
    L = [f"# E21b report: alternative paths per input type (`experiments/e21b_paths.py`)\n",
         f"Machine: `{res['machine']['id']}`. g = (f_W0 - f_arm) / max(|f_W0|, {FLOOR:g}) on each arm's affected points; "
         f"regret = (f - best known) / max(|best|, {FLOOR:g}), best known over E21a and E21b. Late runs {late}, errors {errs}.\n",
         f"Validity: A/A mean {pct(np.mean(aa)) if aa else '-'} over {len(aa)} points (sd {100 * np.std(aa):.2f}%, bound "
         f"max(0.5%, 2 SE) = {100 * max(0.005, 2 * se_aa):.2f}%) -> " + ("valid" if valid else "**INVALID: selects nothing**") + "\n"]
    cands = []
    for run in RUNS:
        L.append(f"\n## {run} run (T = {RUNS[run]:g} s)\n")
        L.append("| type | W0 regret | A/A (worst point) | " + " | ".join(NEW) + " |")
        L.append("|---|---|---|" + "---|" * len(NEW))
        for t in TYPES:
            P = {q: v for q, v in pts.items() if q[0] == t and q[3] == run}
            if not P:
                continue
            reg = [(v[REF]["f"] - best[(q[0], q[1])]) / max(abs(best[(q[0], q[1])]), FLOOR) for q, v in P.items()]
            aat = [_g(v[REF]["f"], v[AA]["f"]) for v in P.values()]
            bound = min(-0.01, min(aat))
            cells = []
            for arm in NEW:
                act = {q: v for q, v in P.items() if _affected(arm, v[arm])}
                if len(act) < 3:
                    cells.append(f"n/a ({len(act)} affected)")
                    continue
                g = [_g(v[REF]["f"], v[arm]["f"]) for v in act.values()]
                se = float(np.std(g, ddof=1) / np.sqrt(len(g)))
                inst = {}
                for q, v in act.items():
                    inst.setdefault(q[1], []).append(_g(v[REF]["f"], v[arm]["f"]))
                both = len(inst) == len(INSTANCES) and all(np.mean(x) >= TIE for x in inst.values())
                ok = valid and np.mean(g) >= 0.005 and np.mean(g) >= 2 * se and both and min(g) >= bound
                if ok:
                    cands.append((t, arm, run, float(np.mean(g))))
                cells.append(f"{'**' if ok else ''}{pct(np.mean(g))} (SE {100 * se:.2f}, n {len(g)}, "
                             f"worst {pct(min(g))}){' CANDIDATE**' if ok else ''}")
            L.append(f"| {t} {TYPE_NAME[t]} | {pct(np.median(reg))} | {pct(np.mean(aat))} ({pct(min(aat))}) | "
                     + " | ".join(cells) + " |")
    L.append("\n## Candidates (rule fixed before the run)\n")
    L += [f"* {t} {TYPE_NAME[t]}, {arm}, {run} run: mean g {pct(m)}" for t, arm, run, m in cands] or \
         ["* none"]
    L.append("\nE21b changes no default. Candidates go to E22 (fresh instances, feature-based switch, public "
             "instances unchanged).")
    out = os.path.join(RES, "e21b_report.md") if a.out == OUT else os.path.splitext(a.out)[0] + "_report.md"
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--instances", nargs="*", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""E21a: baseline profile - how the current default handles each input type (docs/E21_regime_detection_plan.md §5a).
From code/, with RADAR_MACHINE set (one process, nothing else running, plugged in, kept awake):

    python experiments/e21a_baseline_profile.py run    [--only T1 T4 ...] [--out PATH]   # resumable
    python experiments/e21a_baseline_profile.py report [--out PATH]                      # -> e21a_report.md

Question: on each input type of experiments/regime_instances.py (barrage, partial-band, spot, pulsed, swept, dominant,
mixed), how close to optimal is the current v0.1.1 default (D21 on D19), how much do its results vary, and which path
does it take? This is the comparison point for every special path (E21b): a type where the default is already
certified near-optimal and stable gets no special path.

Setup:
  * Arms: W0 = run_regime(start_cap=None) (the default, after="d21"), W0b = the same call again (A/A noise). Same
    seed, order alternated. T = 5 s and 20 s, fresh complete calls, f exact (problem.objective of the projected x).
  * Instances: 7 types x 2, seeds 0 and 1: 56 points, 112 runs. T2-T7: regime_instances.make_type(t, 2048, k),
    k = 0, 1 (new seeds, J = 0). T1 (barrage, the control) = the public B_1 and B_2 themselves: the resampled
    public-like generator gave much easier instances (smoke: f ~ 0.0027 vs ~0.013 for B; resampling with replacement
    duplicates sources and enlarges the quiet subspace), and the control must be the instances we must not damage.
    A_1 is a sanity point (W0, seed 0, both runs: must stay at -3.650098).
  * Reference (offline, per instance): one long run of the default, T_REF = 60 s, seed 99. best = the lowest f of
    the reference and of every W0/W0b run of that instance. regret = (f - best) / max(|best|, 1e-2): how much a
    better path could still gain, at least (best is only the best known).
  * After each W0 run (outside the solver call, not timed): a lower bound LB = max of the dual certificate bound at
    the returned x (y_n = Re(conj(x_n)(Ax)_n): sum(y)/N + lambda_min(A - Diag(y)); E4/V4) and lambda_min(A) (y = 0,
    >= 0 without wanted signals); two full eigvalsh, ~4 s at N = 2048. gap = (f - LB) / max(|f|, 1e-2).
    gap ~ 0 (lambda_min(A - Diag(y)) >= 0 up to rounding) means x is certified optimal. The certificate is loose at
    unconverged points, so gap is an UPPER bound on the true optimality gap (tight where the solver converged).
  * Recorded per run: f, time, the regime label and input features (model_v0_1_1.regime, logged by the solver),
    the after-convergence plan, time left after the main L-BFGS, after-stage attempts.

Selection rule (fixed before the run; work_process E21a). Per type, over its 4 points per run length:
  room to improve if  median regret >= 1%  or  median seed spread >= 2%,  in either run length,
where seed spread of an instance = (max - min f over its seeds and both arms) / max(|median f|, 1e-2). A type with
room goes on to E21b (alternative paths); a type without is "handled" and gets no special path. The dual-bound gap
is reported, not used to select: the smoke showed it loose on B-like instances too (T1: 26%), as E4/E13 found. T1 (barrage, the
public-like control) always goes on as the control. Descriptive: E21a changes no default.
Per-type view (standing rule): every number is reported per type.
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
from machine import machine_info, machine_tag  # noqa: E402
from model_v0_1_1.regime import run_regime  # noqa: E402
from regime_instances import TYPE_NAME, TYPES, make_type  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "e21a_baseline_profile.json")
ARMS = ["W0", "W0b"]
RUNS = {"short": 5.0, "long": 20.0}
SEEDS = (0, 1)
INSTANCES = (0, 1)
GAP_ROOM, SPREAD_ROOM, FLOOR = 0.01, 0.02, 1e-2
A1_OPT = -3.650098
T_REF, REF_SEED = 60.0, 99           # offline reference run per instance (best known f)


def load_type(t, k):
    """Instance k of type t: T1 = public B_1 / B_2 (the control), others generated (regime_instances)."""
    if t == "T1":
        return problem.load(os.path.join(PKG, "public", f"B_{k + 1}.npz"))
    return make_type(t, 2048, k)


def keep_awake():
    """Windows: no idle sleep while this process runs (perf_counter counts standby time; AGENTS.md pitfall)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def dual_bound(p, x):
    """Lower bound on min f: the larger of two valid bounds of the form (sum y + N lambda_min(A - Diag(y))) / N.
    Why: for any y, x^H A x >= sum y + N lambda_min(A - Diag(y)) on the torus (|x_n| = 1).
      * y = Re(conj(x_n)(Ax)_n) at the returned x (E4/V4): tight when x is a global optimum; loose when x is not
        converged (then y are not the KKT multipliers). So the gap it gives is an upper bound on the true gap.
      * y = 0: lambda_min(A), which is >= 0 when there is no wanted signal (A PSD); it can beat the first one at
        unconverged points (smoke on T3: certificate bound -0.004 < 0).
    Returns (LB, lambda_min(A - Diag(y_x)), which bound won). Two full eigvalsh at N = 2048, ~2 s each."""
    x = np.asarray(x, dtype=complex)
    y = np.real(np.conj(x) * (p.A @ x))
    lam = float(np.linalg.eigvalsh(p.A - np.diag(y))[0])
    lb_x = float((y.sum() + p.N * lam) / p.N)
    lb_0 = float(np.linalg.eigvalsh(p.A)[0])
    return (lb_x, lam, "certificate") if lb_x >= lb_0 else (lb_0, lam, "lambda_min(A)")


def run_one(p, arm, T, seed, bound):
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, seed=seed)
    el = time.perf_counter() - t0
    xp = problem.project(b.x, p)
    f = float(problem.objective(xp, p))
    i = b.info
    loc = i.get("local", {})
    row = {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "N": p.N,
           "input_label": i.get("input_label"), "regime_label": i.get("regime_label"), "input": i.get("input"),
           "plan": i.get("after_plan"), "left_after_main": 0.9 * T - loc.get("t_end", 0.0),
           "t_main": loc.get("t_end", 0.0) - i.get("start", {}).get("t_end", 0.0),
           "after": [(a["strategy"], a["n_attempts"], a["n_improved"]) for a in i.get("after", [])],
           "error": i.get("error")}
    if bound:
        t1 = time.perf_counter()
        lb, lam, which = dual_bound(p, xp)
        row.update(lb=lb, lam_min=lam, lb_from=which, gap=(f - lb) / max(abs(f), FLOOR),
                   t_bound=time.perf_counter() - t1)
    return row


def cmd_run(a):
    keep_awake()
    print("machine:", machine_tag(), flush=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": machine_info(), "runs": {}}
    if res["machine"]["id"] != machine_info()["id"]:
        raise SystemExit(f"results file is from {res['machine']['id']}, this is {machine_info()['id']}")
    R = res["runs"]
    if not a.only or "A_1" in a.only:
        p = problem.load(os.path.join(PKG, "public", "A_1.npz"))
        for run, T in RUNS.items():
            key = f"A_1|0|0|{run}|W0"
            if key not in R:
                R[key] = run_one(p, "W0", T, 0, bound=False)
                print(f"  sanity A_1 {run}: f={R[key]['f']:.6f} t={R[key]['time']:.2f}s", flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
    types = [t for t in TYPES if not a.only or t in a.only]
    for t in types:
        for k in (a.instances or INSTANCES):
            keys = [f"{t}|{k}|{s}|{run}|{arm}" for s in (a.seeds or SEEDS) for run in RUNS for arm in ARMS]
            if all(key in R for key in keys):
                continue
            t0 = time.perf_counter()
            p = load_type(t, k)
            print(f"--- {t} ({TYPE_NAME[t]}) k={k}: N={p.N} K={p.K} (built in {time.perf_counter() - t0:.1f} s)",
                  flush=True)
            rkey = f"{t}|{k}|ref"
            if rkey not in R and not a.no_ref:
                r = run_one(p, "ref", T_REF, REF_SEED, bound=False)
                R[rkey] = r
                print(f"  {t} k{k} reference ({T_REF:g} s): f={r['f']:.6f} t={r['time']:.1f}s label={r['regime_label']}",
                      flush=True)
                json.dump(res, open(a.out, "w"), indent=1)
            n = 0
            for s in (a.seeds or SEEDS):
                for run, T in RUNS.items():
                    order = ARMS if n % 2 == 0 else ARMS[::-1]        # alternate the arm order (machine drift)
                    n += 1
                    for arm in order:
                        key = f"{t}|{k}|{s}|{run}|{arm}"
                        if key in R:
                            continue
                        r = run_one(p, arm, T, s, bound=(arm == "W0"))
                        R[key] = r
                        flag = ("  LATE" if r["time"] > 0.9 * T + 0.1 else "") + \
                               (f"  ERROR {r['error']}" if r["error"] else "")
                        gap = f" gap={100 * r['gap']:.2f}% lam_min={r['lam_min']:.2e}" if "gap" in r else ""
                        print(f"  {t} k{k} s{s} {run:5s} {arm:3s} f={r['f']:.6f} t={r['time']:.2f}s "
                              f"label={r['regime_label']} plan={r['plan']} left={r['left_after_main']:.2f}s{gap}{flag}",
                              flush=True)
                        json.dump(res, open(a.out, "w"), indent=1)
            del p


def cmd_report(a):
    res = json.load(open(a.out))
    R = res["runs"]
    fmt = lambda x: f"{100 * x:+.2f}%"  # noqa: E731
    L = [f"# E21a report: baseline profile of the default per input type (`experiments/e21a_baseline_profile.py`)\n",
         f"Machine: `{res['machine']['id']}` ({res['machine']['platform']}). Default = run_regime(start_cap=None) "
         f"(D21 on D19); W0b = the same call again (A/A). gap = (f - LB) / max(|f|, {FLOOR:g}), LB = the dual bound "
         f"at W0's x; seed spread = (max - min f over seeds and arms) / max(|median f|, {FLOOR:g}).\n"]
    sane = [v for k, v in R.items() if k.startswith("A_1|")]
    sane_ok = bool(sane) and all(abs(v["f"] - A1_OPT) < 1e-5 for v in sane)
    late = sum(v["time"] > 0.9 * v["T"] + 0.1 for v in R.values())
    errs = sum(bool(v["error"]) for v in R.values())
    L.append(f"Sanity A_1: {'ok' if sane_ok else 'FAILED / not run'}; late runs {late}; errors {errs}.\n")
    room = {}
    for run in RUNS:
        L.append(f"\n## {run} run (T = {RUNS[run]:g} s)\n")
        L.append("| type | label (W0) | median regret vs best known | median seed spread | A/A mean | median dual gap "
                 "(upper bound) | certified | default's path | left after main (median) | f (median) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for t in TYPES:
            pts = {}
            for k_, v in R.items():
                parts = k_.split("|")
                if len(parts) != 5:
                    continue
                tt, k, s, rr, arm = parts
                if tt == t and rr == run:
                    pts.setdefault((k, s), {})[arm] = v
            pts = {q: v for q, v in pts.items() if len(v) == 2}
            if not pts:
                continue
            gaps = [v["W0"]["gap"] for v in pts.values() if "gap" in v["W0"]]
            cert = sum(v["W0"].get("lam_min", -1) >= -1e-9 for v in pts.values())
            spreads = []
            for k in {q[0] for q in pts}:
                fs = [v[arm]["f"] for q, v in pts.items() if q[0] == k for arm in ARMS]
                spreads.append((max(fs) - min(fs)) / max(abs(float(np.median(fs))), FLOOR))
            aa = [(v["W0"]["f"] - v["W0b"]["f"]) / max(abs(v["W0"]["f"]), FLOOR) for v in pts.values()]
            plans = sorted({"+".join(v["W0"]["plan"] or []) for v in pts.values()})
            labels = sorted({v["W0"]["regime_label"] for v in pts.values()})
            best = {}
            for k in {q[0] for q in pts}:
                fs = [v2["f"] for k2, v2 in R.items() if k2.startswith(f"{t}|{k}|")]
                best[k] = min(fs)
            regrets = [(v["W0"]["f"] - best[q[0]]) / max(abs(best[q[0]]), FLOOR) for q, v in pts.items()]
            mg, ms = float(np.median(gaps)) if gaps else float("nan"), float(np.median(spreads))
            mr = float(np.median(regrets))
            has_room = (mr >= GAP_ROOM) or (ms >= SPREAD_ROOM)
            room[t] = room.get(t, False) or has_room
            L.append(f"| {t} {TYPE_NAME[t]} | {', '.join(labels)} | {fmt(mr)} | {fmt(ms)} | {fmt(float(np.mean(aa)))} | "
                     f"{fmt(mg)} | {cert}/{len(pts)} | {', '.join(plans)} | "
                     f"{np.median([v['W0']['left_after_main'] for v in pts.values()]):.2f} s | "
                     f"{np.median([v['W0']['f'] for v in pts.values()]):.6f} |")
    L.append("\n## Selection (rule fixed before the run)\n")
    for t in TYPES:
        if t in room:
            go = room[t] or t == "T1"
            why = "room to improve" if room[t] else ("control (always)" if t == "T1" else "handled")
            L.append(f"* {t} {TYPE_NAME[t]}: **{'goes on to E21b' if go else 'handled, no special path'}** ({why})")
    out = os.path.join(RES, "e21a_report.md") if a.out == OUT else os.path.splitext(a.out)[0] + "_report.md"
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--only", nargs="*", help="types (and/or A_1) to run, for smoke tests")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--instances", nargs="*", type=int, default=None)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-ref", dest="no_ref", action="store_true", help="skip the reference run (smoke)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

"""E14: held-out check of D19 against D17 and D15, with a decision rule fixed before the run.

    python3 experiments/e14_heldout.py run [--seeds 3] [--only H01 ...]
    python3 experiments/e14_heldout.py report

Why a held-out set: D19's evidence (E13) came from one synthetic mix. E14 uses 12 *new* synthetic instances
(experiments/mixed_instances.HELDOUT): new samples, other source instances, mix types E13 never saw, and the
sizes N = 128-1024 where D19's switch ("at least 100 more local solves fit") may flip. Nothing in D19 is changed or
tuned here. The rule (R1-R4) is in work_process.md E14 and applied by `report`.
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(1, os.path.abspath(os.path.join(CODE, "..", "radar_package")))
import problem  # noqa: E402

from experiments.e13_regimes import _short_info  # noqa: E402
from experiments.mixed_instances import HELDOUT, make_heldout  # noqa: E402
from model_v0_2.pipeline import run_config  # noqa: E402
from model_v0_2.regime import run_regime  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
CONFIGS = {
    "d15": lambda p, T, s: run_config(p, T, "v02_lbfgs_spec", seed=s),
    "d17": lambda p, T, s: run_config(p, T, "v02_spec_f64_starts", seed=s),
    "d19": lambda p, T, s: run_regime(p, T, start_cap=None, seed=s),
}
TIE = 1e-4              # the grader's relative tie tolerance (radar_package/common/points.py)
OUT = os.path.join(CODE, "results", "e14_heldout")


def run(a):
    path = OUT + ".json"
    res = json.load(open(path)) if os.path.exists(path) else {"machine": platform.platform(), "rows": []}
    for hid in a.only or list(HELDOUT):
        t = time.perf_counter()
        p = make_heldout(hid)
        print(f"== {hid} N={p.N} K={p.K} J={p.J} (build {time.perf_counter() - t:.1f} s)", flush=True)
        for seed in range(a.seeds):
            order = list(CONFIGS)[seed % 3:] + list(CONFIGS)[:seed % 3]       # rotate the order per seed
            for r, T in RUNS.items():
                for c in order:
                    t0 = time.perf_counter()
                    try:
                        best = CONFIGS[c](p, T, seed)
                        err = (getattr(best, "info", None) or {}).get("error")
                    except Exception as e:                                      # counted against R1
                        best, err = None, f"{type(e).__name__}: {e}"
                    el = time.perf_counter() - t0
                    f = float(problem.objective(problem.project(best.x, p), p)) if best is not None else None
                    row = {"inst": hid, "N": p.N, "run": r, "cfg": c, "seed": seed, "f": f, "time": el,
                           "late": el > T, "error": err, "info": _short_info(best) if best is not None else {}}
                    res["rows"].append(row)
                    aft = row["info"].get("after") or []
                    print(f"{hid} {r:5s} s{seed} {c} f={f:+.8f} t={el:6.2f}s{'  LATE' if row['late'] else ''}"
                          f"{'  ERROR ' + str(err) if err else ''}  "
                          + " ".join(f"{x['strategy']}:{x['n_attempts']}" for x in aft), flush=True)
            json.dump(res, open(path, "w"))
    json.dump(res, open(path, "w"))


def _rel(a, b):
    """Relative change of a against b (negative = a better), on |b|."""
    return (a - b) / abs(b)


def report(a):
    res = json.load(open(OUT + ".json"))
    rows = res["rows"]
    insts = list(HELDOUT)
    L = [f"# E14 report: held-out check of D19 ({res['machine']})", "",
         f"Rows: {len(rows)}. Late: {sum(r['late'] for r in rows)}. Errors: {sum(bool(r['error']) for r in rows)}.",
         ""]
    verdict = {}
    for ref in ("d17", "d15"):
        verdict[ref] = {}
        for run_name in RUNS:
            L += [f"## {run_name} run: d19 against {ref}", "",
                  "| instance | N | d15 | d17 | d19 | d19 vs " + ref + " | d19 stages (seed 0) |", "|---|---|---|---|---|---|---|"]
            changes, worse, worst = [], 0, 0.0
            for i in insts:
                m = {}
                for c in CONFIGS:
                    v = [r["f"] for r in rows if r["inst"] == i and r["run"] == run_name and r["cfg"] == c
                         and r["f"] is not None]
                    m[c] = np.mean(v) if v else np.nan
                if np.isnan(m["d19"]) or np.isnan(m[ref]):
                    continue
                d = _rel(m["d19"], m[ref])
                changes.append(d)
                if d > TIE:
                    worse += 1
                    worst = max(worst, d)
                N = next(r["N"] for r in rows if r["inst"] == i)
                st = next((r["info"].get("after") for r in rows if r["inst"] == i and r["run"] == run_name
                           and r["cfg"] == "d19" and r["seed"] == 0), None) or []
                L.append(f"| {i} | {N} | {m['d15']:.6f} | {m['d17']:.6f} | {m['d19']:.6f} | {100 * d:+.2f}% | "
                         + " ".join(f"{x['strategy']}:{x['n_attempts']}" for x in st) + " |")
            mean = float(np.mean(changes)) if changes else np.nan
            better = sum(d < -TIE for d in changes)
            L += ["", f"Mean change {100 * mean:+.2f}%; better / tie / worse: {better} / "
                      f"{len(changes) - better - worse} / {worse}; worst {100 * worst:+.2f}%.", ""]
            verdict[ref][run_name] = {"mean": mean, "worse": worse, "worst": worst}
    late_or_err = any(r["late"] or r["error"] for r in rows if r["cfg"] == "d19")
    h11 = [r for r in rows if r["inst"] == "H11" and r["cfg"] == "d19"]
    r4 = all(all(x["strategy"] == "starts" for x in (r["info"].get("after") or [])) for r in h11) and bool(h11)
    L += ["## Decision rule (work_process.md E14)", ""]
    for ref in ("d17", "d15"):
        v = verdict[ref]
        r1 = not late_or_err
        r2 = all(v[k]["worse"] <= 1 and v[k]["worst"] <= 0.01 for k in RUNS)
        r3 = all(v[k]["mean"] <= 0 for k in RUNS) and any(v[k]["mean"] <= -0.005 for k in RUNS)
        rules = {"R1": r1, "R2": r2, "R3": r3} | ({"R4": r4} if ref == "d17" else {})
        L.append(f"* d19 vs {ref}: " + ", ".join(f"{k} {'pass' if ok else 'FAIL'}" for k, ok in rules.items())
                 + f" -> **{'adopt' if all(rules.values()) else 'do not adopt'}**")
    text = "\n".join(L) + "\n"
    open(OUT + "_report.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)

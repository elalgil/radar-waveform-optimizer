"""E13: regime-aware sizing of the stages, on the public instances and on synthetic mixed instances.

    python3 experiments/e13_regimes.py run [--repeats 2] [--only A_1 AB ...] [--out results/e13_regimes]
    python3 experiments/e13_regimes.py report [--out results/e13_regimes]

Question: the four types differ in measurable ways (cost of a block product, wanted-signal strength). Does a
solver that sizes its stages from those measurements (model_v0_2/regime.py) beat the default (D15) and the
proposed D17 on every regime, including mixed instances we have not seen?

Configurations (all back to back, same process, rotated order per repeat, seed = repeat):
  d15      v02_lbfgs_spec: spectral start (0.35 of the budget) + L-BFGS with 20 restarts         (default)
  d17      v02_spec_f64_starts: + complex128 continuation + L-BFGS from the spectral runners-up    (proposed)
  reg      regime.run_regime(start_cap=None): d17 + "auto" exploration after the list is used up
           (SDR multistart if >= 100 more solves fit, else perturb)
  reg_cap  regime.run_regime(start_cap=200): the same with the spectral start capped at 200 block products

Instances: A_1, B_1-3, C_1-3, D_1-3, and the mixes of experiments/mixed_instances.py (AB with seeds 0 and 1,
AC, BA, CD). Final values are recomputed as the grader does: problem.objective(problem.project(x)).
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
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402

from experiments.mixed_instances import make_mixed  # noqa: E402
from model_v0_2.pipeline import run_config  # noqa: E402
from model_v0_2.regime import run_regime  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
CONFIGS = {
    "d15": lambda p, T, s: run_config(p, T, "v02_lbfgs_spec", seed=s),
    "d17": lambda p, T, s: run_config(p, T, "v02_spec_f64_starts", seed=s),
    "reg": lambda p, T, s: run_regime(p, T, start_cap=None, seed=s),
    "reg_cap": lambda p, T, s: run_regime(p, T, start_cap=200, seed=s),
}
INSTANCES = ["A_1", "AB", "AB1", "AC", "B_1", "B_2", "B_3", "C_1", "C_2", "C_3", "BA",
             "D_1", "D_2", "D_3", "CD"]


def load(name):
    """Public instance 'X_k', or a mix 'AB' / 'AB1' (mix AB with seed 1) ..."""
    if "_" in name:
        return problem.load(os.path.join(PKG, "public", f"{name}.npz"))
    mix, seed = name[:2], int(name[2:] or 0)
    return make_mixed(mix, seed)


def _short_info(best):
    """The part of best.info worth keeping in the json (no arrays)."""
    i = getattr(best, "info", None) or {}
    keep = {k: i[k] for k in ("features", "start", "after", "t_end", "error") if k in i}
    if "local" in i and isinstance(i["local"], dict):
        keep["local"] = {k: v for k, v in i["local"].items() if k in ("t_stall64", "t_stall128", "t_end", "f",
                                                                          "evals", "message")}
    if "explore_left" in i:
        keep["explore_left_runs"] = len(i["explore_left"]["runs"])
    return keep


def run(a):
    path = a.out + ".json"
    res = json.load(open(path)) if os.path.exists(path) else {"machine": platform.platform(), "rows": []}
    names = a.only or INSTANCES
    for name in names:
        t = time.perf_counter()
        p = load(name)
        print(f"== {name} N={p.N} K={p.K} J={p.J} (load {time.perf_counter() - t:.1f} s)", flush=True)
        for rep in range(a.repeats):
            order = list(CONFIGS) if rep % 2 == 0 else list(CONFIGS)[::-1]
            for r, T in RUNS.items():
                for c in order:
                    t0 = time.perf_counter()
                    best = CONFIGS[c](p, T, rep)
                    el = time.perf_counter() - t0
                    f = float(problem.objective(problem.project(best.x, p), p))
                    row = {"inst": name, "run": r, "cfg": c, "rep": rep, "f": f, "time": el, "late": el > T,
                           "info": _short_info(best)}
                    res["rows"].append(row)
                    aft = row["info"].get("after") or []
                    print(f"{name:4s} {r:5s} rep{rep} {c:8s} f={f:+.8f} t={el:6.2f}s"
                          f"{'  LATE' if row['late'] else ''}  "
                          + " ".join(f"{x['strategy']}:{x['n_attempts']}" for x in aft), flush=True)
            json.dump(res, open(path, "w"))
    json.dump(res, open(path, "w"))


def report(a):
    res = json.load(open(a.out + ".json"))
    rows = res["rows"]
    cfgs = list(CONFIGS)
    lines = [f"# E13 report ({res['machine']})", ""]
    late = [r for r in rows if r["late"]]
    lines.append(f"Late runs: {len(late)}. Rows: {len(rows)}.")
    for run_name in RUNS:
        lines += ["", f"## {run_name} run", "",
                  "Mean f over repeats; in brackets the change against d15 (negative = better); spread of d15 = "
                  "(max - min) / |mean|.", "",
                  "| instance | " + " | ".join(cfgs) + " | d15 spread |", "|" + "---|" * (len(cfgs) + 2)]
        summary = {c: [] for c in cfgs}
        insts = [i for i in INSTANCES if any(r["inst"] == i and r["run"] == run_name for r in rows)]
        for inst in insts:
            m = {}
            for c in cfgs:
                v = [r["f"] for r in rows if r["inst"] == inst and r["run"] == run_name and r["cfg"] == c]
                m[c] = (np.mean(v), v) if v else (np.nan, [])
            ref = m["d15"][0]
            cells = []
            for c in cfgs:
                d = (m[c][0] - ref) / abs(ref) * 100
                summary[c].append((inst, d))
                cells.append(f"{m[c][0]:.6f}" + ("" if c == "d15" else f" ({d:+.2f}%)"))
            v = m["d15"][1]
            spread = (max(v) - min(v)) / abs(np.mean(v)) * 100 if len(v) > 1 else float("nan")
            lines.append(f"| {inst} | " + " | ".join(cells) + f" | {spread:.1f}% |")
        lines += ["", "| configuration | mean change vs d15, public B/C/D | mean change vs d15, mixes | "
                  "better / tie / worse (all, tie = within 0.01%) |", "|---|---|---|---|"]
        for c in cfgs[1:]:
            pub = [d for i, d in summary[c] if i[0] in "BCD" and "_" in i]
            mix = [d for i, d in summary[c] if "_" not in i]
            b = sum(d < -0.01 for _, d in summary[c])
            w = sum(d > 0.01 for _, d in summary[c])
            lines.append(f"| {c} | {np.mean(pub) if pub else float('nan'):+.2f}% | "
                         f"{np.mean(mix) if mix else float('nan'):+.2f}% | {b} / {len(summary[c]) - b - w} / {w} |")
    text = "\n".join(lines) + "\n"
    open(a.out + "_report.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=os.path.join(CODE, "results", "e13_regimes"))
    a = ap.parse_args()
    run(a) if a.mode == "run" else report(a)

"""Convert results/bench.json into the --compare file of test_solver.py.

    python3 make_values.py [--bench results/bench.json] [--out results/values.json] [--solvers gd power]

Output: {"A_1.npz": {"short": {"gd": f, "power": f}, "long": {...}}, ...}.  Only runs that returned in time ("ok")
are included.  Then, from radar_package/:
    python3 test_solver.py ../code/<solver>.py --compare ../code/results/values.json
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default=os.path.join(HERE, "results", "bench.json"))
ap.add_argument("--out", default=os.path.join(HERE, "results", "values.json"))
ap.add_argument("--solvers", nargs="*", help="default: all solvers in the bench file")
a = ap.parse_args()
bench = json.load(open(a.bench))
out = {}
for inst in sorted(bench):
    for run in ("short", "long"):
        for s, r in bench[inst].get(run, {}).items():
            if (a.solvers and s not in a.solvers) or not r.get("ok", True):
                continue
            out.setdefault(inst, {}).setdefault(run, {})[s] = r["f"]
json.dump(out, open(a.out, "w"), indent=1)
print(f"{a.out}: {len(out)} instances")

"""E22: confirmation of the regime switch "dominant / spot -> add tone and path starts" on fresh instances (E21b).
From code/, with RADAR_MACHINE set (one process, nothing else running, plugged in, kept awake):

    python experiments/e22_regime_switch.py labels                 # safety + label check only (no solver runs)
    python experiments/e22_regime_switch.py run    [--out PATH]    # resumable; runs the label check first
    python experiments/e22_regime_switch.py report [--out PATH]    # -> results/e22_report.md

Question: E21b found that on strong-source inputs (T6 dominant +31%, T3 spot +2-4%, both runs) the quiet-path start
fixes the default. Does the switch regime_map = REGIME_MAP_E22 (model_v0_1_1/regime.py: label dominant or spot ->
inits spectral + tone + path) hold on instances that E21 never used, including D's size N = 4096, without touching
any public instance?

Setup (team choices 2026-11-24: fresh T6 + T3 at N = 2048 and T6 at N = 4096; the tone/path switch only):
  * Safety, before any run: the input label of all 12 public instances (from their source parameters; A is not
    built). None may be in REGIME_MAP_E22 (expected: A -> solved-wanted, B/C/D -> barrage), so the switch never acts
    on them: their results are identical by construction. The run aborts otherwise.
  * Fresh instances (regime_instances.make_type; k never used before: E21a/E21b used 0, 1, the development instance
    was T6 k = 5): T6 k = 2, 3, 4 and T3 k = 2, 3, 4 at N = 2048; T6 k = 6, 7 at N = 4096. Their labels are checked
    first and reported; a point counts only if the switch actually fired (switched point).
  * Arms (same seed, order rotated): def = run_regime(start_cap=None) (the v0.1.1 default, D21 on D19); def2 = the
    same again (A/A); map = run_regime(start_cap=None, regime_map=REGIME_MAP_E22).
  * T = 5 s and 20 s, fresh complete calls, f exact; seeds 0 and 1. 8 instances x 2 seeds x 2 runs x 3 arms =
    96 runs, ~20 min with the builds.

Rule (fixed before the run; work_process E22). g = (f_def - f_map) / max(|f_def|, 1e-2), a = (f_def - f_def2) / ...
  Validity: over all points, |mean a| <= max(0.5%, 2 SE); else E22 decides nothing.
  Per run length, on the switched points (>= 6 needed):
    (a) mean g >= +0.5% and >= 2 SE;
    (b) better on >= 2/3 of the non-tied instances (instance mean g; tie |mean| < 0.1%);
    (c) worst instance mean g >= min(-1%, the worst A/A instance mean on the same points);
    (d) the N = 4096 instances: mean g >= -0.1% (no harm at D's size);
    (e) no run of any arm after 0.9 T + 0.1 s, no errors; and the public safety check passed.
  Adoption: both run lengths pass -> new decision (D22): the v0.1.1 default becomes run_regime(regime_map=
  REGIME_MAP_E22), then the official grader on all 12 public instances. Otherwise the switch stays off.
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
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from e21a_baseline_profile import keep_awake  # noqa: E402
from machine import machine_info, machine_tag  # noqa: E402
from model_v0_1_1.regime import REGIME_MAP_E22, input_features, input_label, run_regime  # noqa: E402
from regime_instances import TYPE_NAME, make_type  # noqa: E402

RES = os.path.join(CODE, "results")
OUT = os.path.join(RES, "e22_regime_switch.json")
ARMS = {"def": {}, "def2": {}, "map": {"regime_map": REGIME_MAP_E22}}
REF, AA, NEW = "def", "def2", "map"
POINTS = [("T6", 2048, 2), ("T6", 2048, 3), ("T6", 2048, 4), ("T3", 2048, 2), ("T3", 2048, 3), ("T3", 2048, 4),
          ("T6", 4096, 6), ("T6", 4096, 7)]
SEEDS = (0, 1)
RUNS = {"short": 5.0, "long": 20.0}
FLOOR, TIE = 1e-2, 1e-3
PUBLIC = [f"{t}_{i}" for t in "ABCD" for i in (1, 2, 3)]


def public_labels():
    """Labels of the 12 public instances from their source parameters only (no A is built). Returns {name: label}."""
    out = {}
    for name in PUBLIC:
        z = np.load(os.path.join(PKG, "public", name + ".npz"), allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        p = SimpleNamespace(N=meta["N"], amp=z["amp"], width=z["width"], freq=z["freq"], chirp=z["chirp"],
                            tau=z["tau"], s_amp=z["s_amp"])
        out[name] = input_label(input_features(p))
    return out


def cmd_labels(a=None):
    """The safety check (public) and the fresh instances' labels. Returns (safe, public labels)."""
    pub = public_labels()
    safe = all(lab not in REGIME_MAP_E22 for lab in pub.values())
    print("public labels:", pub, "->", "SAFE (the switch never fires on a public instance)" if safe
          else "UNSAFE: a public instance would switch", flush=True)
    return safe, pub


def run_one(p, arm, T, seed):
    t0 = time.perf_counter()
    b = run_regime(p, T, start_cap=None, seed=seed, **ARMS[arm])
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    loc = i.get("local", {})
    return {"f": f, "time": el, "T": T, "arm": arm, "seed": seed, "N": p.N, "label": i.get("input_label"),
            "regime_label": i.get("regime_label"), "switch": i.get("regime_switch"),
            "start": i.get("start", {}).get("label"), "plan": i.get("after_plan"),
            "left_after_main": 0.9 * T - loc.get("t_end", 0.0), "error": i.get("error")}


def cmd_run(a):
    keep_awake()
    print("machine:", machine_tag(), flush=True)
    safe, pub = cmd_labels()
    if not safe:
        raise SystemExit("safety check failed: not running")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {"machine": machine_info(), "public_labels": pub,
                                                                "runs": {}}
    if res["machine"]["id"] != machine_info()["id"]:
        raise SystemExit(f"results file is from {res['machine']['id']}, this is {machine_info()['id']}")
    R = res["runs"]
    arms, n_pt = list(ARMS), 0
    for t, N, k in POINTS:
        keys = [f"{t}|{N}|{k}|{s}|{run}|{arm}" for s in SEEDS for run in RUNS for arm in arms]
        if all(key in R for key in keys):
            n_pt += len(keys) // len(arms)
            continue
        t0 = time.perf_counter()
        p = make_type(t, N, k)
        lab = input_label(input_features(p))
        print(f"--- {t} ({TYPE_NAME[t]}) N={N} k={k}: label {lab} -> {'switch fires' if lab in REGIME_MAP_E22 else 'NO SWITCH'}"
              f" (built in {time.perf_counter() - t0:.1f} s)", flush=True)
        for s in SEEDS:
            for run, T in RUNS.items():
                r0 = n_pt % len(arms)
                n_pt += 1
                for arm in arms[r0:] + arms[:r0]:
                    key = f"{t}|{N}|{k}|{s}|{run}|{arm}"
                    if key in R:
                        continue
                    r = run_one(p, arm, T, s)
                    R[key] = r
                    flag = ("  LATE" if r["time"] > 0.9 * T + 0.1 else "") + (f"  ERROR {r['error']}" if r["error"] else "")
                    print(f"  {t} N{N} k{k} s{s} {run:5s} {arm:4s} f={r['f']:.6f} t={r['time']:.2f}s start={r['start']} "
                          f"switch={bool(r['switch'])} label={r['regime_label']}{flag}", flush=True)
                    json.dump(res, open(a.out, "w"), indent=1)
        del p


def _g(fr, fa):
    return (fr - fa) / max(abs(fr), FLOOR)


def cmd_report(a):
    res = json.load(open(a.out))
    R = res["runs"]
    pct = lambda x: f"{100 * x:+.2f}%"  # noqa: E731
    pub = res.get("public_labels", {})
    safe = bool(pub) and all(lab not in REGIME_MAP_E22 for lab in pub.values())
    pts = {}
    for key, v in R.items():
        t, N, k, s, run, arm = key.split("|")
        pts.setdefault((t, int(N), k, s, run), {})[arm] = v
    pts = {q: v for q, v in pts.items() if all(arm in v for arm in ARMS)}
    late = sum(r["time"] > 0.9 * r["T"] + 0.1 for v in pts.values() for r in v.values())
    errs = sum(bool(r["error"]) for v in pts.values() for r in v.values())
    aa_all = [_g(v[REF]["f"], v[AA]["f"]) for v in pts.values()]
    se_aa = float(np.std(aa_all, ddof=1) / np.sqrt(len(aa_all))) if len(aa_all) > 1 else 0.0
    valid = bool(aa_all) and abs(float(np.mean(aa_all))) <= max(0.005, 2 * se_aa)
    L = [f"# E22 report: the regime switch on fresh instances (`experiments/e22_regime_switch.py`)\n",
         f"Machine: `{res['machine']['id']}`. Switch: `{REGIME_MAP_E22}`. g = (f_def - f_map) / max(|f_def|, {FLOOR:g}); "
         f"a = the same for def2 (A/A). Late runs {late}, errors {errs}.\n",
         f"Public safety check: {pub} -> " + ("**safe**: the switch never fires on a public instance" if safe else "**FAILED**") + "\n",
         f"Validity: A/A mean {pct(np.mean(aa_all)) if aa_all else '-'} over {len(aa_all)} points (sd "
         f"{100 * np.std(aa_all):.2f}%, bound {100 * max(0.005, 2 * se_aa):.2f}%) -> " + ("valid" if valid else "**INVALID**") + "\n"]
    passed = {}
    for run in RUNS:
        P = {q: v for q, v in pts.items() if q[4] == run and v[NEW]["switch"]}
        L.append(f"\n## {run} run (T = {RUNS[run]:g} s): {len(P)} switched points\n")
        ig, ia, size = {}, {}, {}
        for q, v in P.items():
            inst = f"{q[0]} N{q[1]} k{q[2]}"
            ig.setdefault(inst, []).append(_g(v[REF]["f"], v[NEW]["f"]))
            ia.setdefault(inst, []).append(_g(v[REF]["f"], v[AA]["f"]))
            size[inst] = q[1]
        if len(P) < 6:
            L.append("Fewer than 6 switched points: no decision.\n")
            passed[run] = False
            continue
        g = [x for v in ig.values() for x in v]
        se = float(np.std(g, ddof=1) / np.sqrt(len(g)))
        im = {n: float(np.mean(x)) for n, x in ig.items()}
        iam = {n: float(np.mean(x)) for n, x in ia.items()}
        better = sum(x >= TIE for x in im.values())
        worse = sum(x <= -TIE for x in im.values())
        worst = min(im, key=im.get)
        bound = min(-0.01, min(iam.values()))
        big = [x for n, v in ig.items() if size[n] == 4096 for x in v]
        ok = {"a": float(np.mean(g)) >= 0.005 and float(np.mean(g)) >= 2 * se,
              "b": (better + worse) > 0 and better >= 2 / 3 * (better + worse),
              "c": im[worst] >= bound,
              "d": bool(big) and float(np.mean(big)) >= -0.001,
              "e": late == 0 and errs == 0 and safe}
        passed[run] = valid and all(ok.values())
        L.append(f"mean g {pct(np.mean(g))} (2 SE {100 * 2 * se:.2f}%); instances better/tied/worse {better}/"
                 f"{len(im) - better - worse}/{worse}; worst {worst} {pct(im[worst])} (bound {pct(bound)}); N = 4096 "
                 f"mean {pct(np.mean(big)) if big else '-'}. Rule: " + " ".join(f"{k} {'✓' if v else '✗'}" for k, v in ok.items()) + "\n")
        L.append("| instance | label | mean g (switch) | A/A | main start with the switch |")
        L.append("|---|---|---|---|---|")
        for n in sorted(im):
            starts = sorted({v[NEW]["start"].split("_")[0].split("(")[0] for q, v in P.items() if f"{q[0]} N{q[1]} k{q[2]}" == n})
            labs = sorted({v[NEW]["label"] for q, v in P.items() if f"{q[0]} N{q[1]} k{q[2]}" == n})
            L.append(f"| {n} | {', '.join(labs)} | {pct(im[n])} | {pct(iam[n])} | {', '.join(starts)} |")
    L.append("\n## Decision (rule fixed before the run)\n")
    if not valid:
        verdict = "E22 is invalid (A/A bias): it decides nothing."
    elif passed.get("short") and passed.get("long"):
        verdict = ("The switch passes in both runs: new decision D22, the v0.1.1 default becomes "
                   "run_regime(regime_map=REGIME_MAP_E22); next, the official grader on all 12 public instances.")
    else:
        verdict = "The switch fails in " + ", ".join(r for r in RUNS if not passed.get(r)) + ": it stays off."
    L.append(f"**{verdict}**")
    out = os.path.join(RES, "e22_report.md") if a.out == OUT else os.path.splitext(a.out)[0] + "_report.md"
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["labels", "run", "report"])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"labels": cmd_labels, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

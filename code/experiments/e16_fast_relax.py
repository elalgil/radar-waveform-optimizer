"""E16: cheaper relax and round - does a short, warm-started relaxation beat "starts" at small leftover budgets?

From code/ (one process per command, nothing else running, laptop kept awake):

    python experiments/make_heldout.py              # once: the held-out instances H1-H8 (E12's generator)
    python experiments/e16_fast_relax.py freeze     # frozen stuck points: public seeds 0-3, H1-H8 seeds 0-2 (resumable)
    python experiments/e16_fast_relax.py pilot      # fixes (start, max_evals, per_relax) on the pilot points
    python experiments/e16_fast_relax.py duel       # arms x budgets x 51 decision points (resumable)
    python experiments/e16_fast_relax.py report     # applies the decision rule -> results/e16_fast_relax_report.md

Why (E12 + the E16 curve, 2026-11-21)
-------------------------------------
E12: relax_rand (random rank-2 start, L-BFGS on the relaxation for rho = 0.7 of the budget, rounding, polish) beat
"starts" by +2.2% at R = 6 s and +3.7% at R = 10 s, but lost at R = 3 s, and only 4/51 points had >= 10 s idle.
At R = 3 s it spent 2.1 s on the relaxation and could not finish a polish (one polish costs 1.6-3 s at N = 2048).

The E16 curve (B_1, C_1, seed 0; scratch run, numbers in work_process.md E16): relaxation time T vs the f reached
after rounding + one polish.
  * From a warm start built from the two best spectral candidates (already computed by the main stage, f ~ 0.20
    instead of ~1.0 for a random start), T = 0.25 s (~100 block products) already gives +6.5% (B_1) and +5.3%
    (C_1) over f*. From a random start, the same T gives -1% and -6% (worse than x*); it needs ~1 s.
  * Beyond ~0.5-1 s the result does not improve clearly (+5% to +12%, noisy). The polish is the real cost.
So the cheap variant spends ~100 block products on the relaxation and the rest of R on polishes, with a fresh
(warm, noised) relaxation for each polish. A cap in block products, not seconds, scales with N and the machine.

Design (the E12 protocol, so the numbers are comparable)
--------------------------------------------------------
* Points: paired, from frozen long-run stuck points (20 s main stage). Public: 9 B/C/D x seeds 1-3 (E11's
  results/e11_stalls). Held-out: H1-H8 x seeds 0-2 (E12's results/e12_stalls). 51 decision points, 17 instances.
  Seed 0 of B_1, C_1, D_1 is the pilot and never a decision point. Every arm gets a fresh clock of exactly R.
* Budgets R = 2, 3, 6 s (E12 covered 3/6/10; the question here is the small budgets).
* Arms: starts (reference, D17), relax_rand (E12's chosen setting: rank 2, rho 0.7), relax_fast (relax_spec with
  the pilot's setting).
* Pilot (pre-registered): grid start in {spec, rand} x max_evals in {50, 100, 200} x per_relax in {1, 4}, at
  R = 3 s on the 3 pilot points. Choose the highest mean gain over f*; among configurations within 0.5% of the
  best, the fewest max_evals, then per_relax = 1, then spec.

Decision rule (fixed before the duel; E12's rule):
  relax_fast qualifies at R if, over the decision points, (a) mean paired gain over starts >= 0.5%, (b) better than
  starts on >= 2/3 of the instances (per-instance mean), (c) worst per-instance mean gain >= -1%, (d) mean gain on
  the held-out instances alone > 0. If it qualifies at R* and every larger R of the grid, the long workflow would
  use it when time left >= R*. Also reported, not decided: relax_fast vs relax_rand at R = 6 s (is the cheap
  version as good as the expensive one where both fit?).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (1-thread environment, import paths, frozen-point helpers)
import e12_relax as E12  # noqa: E402  (held-out instances, stall files, decision points, source tags)

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from core import Clock  # noqa: E402
from model_v0_2.after import run_after  # noqa: E402
from model_v0_2.utils import as_c64  # noqa: E402

RES = os.path.join(E.CODE, "results")
PILOT = os.path.join(RES, "e16_pilot.json")
OUT = os.path.join(RES, "e16_fast_relax.json")
REPORT = os.path.join(RES, "e16_fast_relax_report.md")
BUDGETS = [2.0, 3.0, 6.0]
ARMS = ["starts", "relax_rand", "relax_fast"]
REF = "starts"
E12_RELAX = {"rank": 2, "double": False, "rho": 0.7}           # E12's pilot choice (results/e12_pilot.json)
PILOT_GRID = {"start": ("spec", "rand"), "max_evals": (50, 100, 200), "per_relax": (1, 4)}
PILOT_R = 3.0
TIE = 1e-4


def arm_call(arm, kw):
    """(strategy name, relax_kw) for an arm. relax_fast is relax_spec or relax_rand with a product cap."""
    if arm == "starts":
        return "starts", None
    if arm == "relax_rand":
        return "relax_rand", E12_RELAX
    strat = "relax_spec" if kw["start"] == "spec" else "relax_rand"
    return strat, {"rank": 2, "double": False, "rho": 0.9, "max_evals": kw["max_evals"], "per_relax": kw["per_relax"]}


def run_arm(p, st, arm, R, seed, kw=None, name=""):
    """One arm from one frozen point with exactly R seconds; f is exact (problem.objective after projection)."""
    strat, relax_kw = arm_call(arm, kw)
    clock = Clock(R, frac=1.0)
    rng = np.random.default_rng(1600 * seed + ARMS.index(arm) + 17 * int(R))
    t0 = time.perf_counter()
    b = run_after(strat, p, st["x"], clock, as_c64(p.A), rng, cands=st["cands"], used_label=st["used"],
                  relax_kw=relax_kw)
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    rr = i.get("relax_rounds") or []
    return {"f": f, "gain": (st["f"] - f) / abs(st["f"]), "time": el, "R": R, "n_attempts": i["n_attempts"],
            "n_improved": i["n_improved"], "t_first": i["t_first_improvement"], "error": i.get("error"),
            "n_rounds": len(rr), "evals": [r.get("evals") for r in rr[:3]], "t_solve": [r.get("t_solve") for r in rr[:3]],
            "f_star": st["f"], "source": E12.source(name)}


def cmd_freeze(a):
    """Frozen long-run stuck points, the same main stage as E11/E12 (spectral 0.35 + L-BFGS c64 -> c128 -> stop)."""
    E.keep_awake()
    os.makedirs(E.STALLS, exist_ok=True)
    os.makedirs(E12.STALLS12, exist_ok=True)
    todo = [(n, s) for n in E12.PUBLIC for s in (0, 1, 2, 3)] + [(n, s) for n in E12.HELD for s in (0, 1, 2)]
    for name in sorted({n for n, _ in todo}, key=[n for n, _ in todo].index):
        seeds = [s for n, s in todo if n == name and not os.path.exists(E12.stall_file(name, s))]
        if not seeds:
            continue
        p = E12.load_inst(name)
        for seed in seeds:
            x, f, R, t_stall, cands, used = E.main_stage(p, 20.0, seed)
            np.savez(E12.stall_file(name, seed), x=x, f=f, R=R, T=20.0, t_stall=t_stall, used=used,
                     cand_f=np.array([c[0] for c in cands]), cand_lab=np.array([c[1] for c in cands]),
                     cand_X=np.stack([c[2] for c in cands], axis=1).astype(np.complex64))
            print(f"  {name} seed {seed}: f*={f:.6f} stall at {t_stall:.2f}s (idle R={R:.2f}s)", flush=True)


def cmd_pilot(a):
    E.keep_awake()
    res = json.load(open(PILOT)) if os.path.exists(PILOT) else {"machine": platform.platform(), "runs": {}}
    configs = [dict(zip(PILOT_GRID, v)) for v in itertools.product(*PILOT_GRID.values())]
    for name, seed in E12.PILOT_POINTS:
        p = E12.load_inst(name)
        st = E.load_stall(E12.stall_file(name, seed))
        for kw in configs:
            key = f"{kw['start']}_e{kw['max_evals']}_p{kw['per_relax']}"
            k = f"{name}|{seed}|{key}"
            if k in res["runs"]:
                continue
            row = run_arm(p, st, "relax_fast", PILOT_R, seed, kw=kw, name=name)
            res["runs"][k] = row
            print(f"  {name} s{seed} {key:14s} gain {100 * row['gain']:+.2f}% rounds {row['n_rounds']} "
                  f"evals {row['evals']} t={row['time']:.2f}s" + (f" ERROR {row['error']}" if row["error"] else ""),
                  flush=True)
            json.dump(res, open(PILOT, "w"), indent=1)
    mean = {}
    for kw in configs:
        key = f"{kw['start']}_e{kw['max_evals']}_p{kw['per_relax']}"
        mean[key] = (float(np.mean([v["gain"] for k, v in res["runs"].items() if k.endswith("|" + key)])), kw)
    best = max(m for m, _ in mean.values())
    near = [(kw["max_evals"], kw["per_relax"], kw["start"] != "spec", -m, key) for key, (m, kw) in mean.items()
            if m >= best - 0.005]
    chosen = min(near)[-1]
    res.update({"mean_gain": {k: v[0] for k, v in mean.items()}, "chosen": mean[chosen][1], "chosen_key": chosen})
    json.dump(res, open(PILOT, "w"), indent=1)
    for k, (m, _) in sorted(mean.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:14s} mean gain {100 * m:+.2f}%")
    print(f"PILOT CHOSEN: {chosen} -> {res['chosen']}")


def cmd_duel(a):
    E.keep_awake()
    kw = json.load(open(PILOT))["chosen"]
    print(f"relax_fast configuration (from the pilot): {kw}", flush=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"machine": platform.platform(), "fast": kw, "rows": {}}
    pts = E12.decision_points("all")
    names = sorted({n for n, _ in pts}, key=[n for n, _ in pts].index)
    rows = res["rows"]
    for name in names:
        seeds = [s for n, s in pts if n == name]
        if all(arm in rows.get(name, {}).get(str(s), {}).get(str(R), {}) for s in seeds for R in BUDGETS for arm in ARMS):
            continue
        p = E12.load_inst(name)
        for s in seeds:
            st = E.load_stall(E12.stall_file(name, s))
            for R in BUDGETS:
                k = (s + int(R)) % len(ARMS)
                for arm in ARMS[k:] + ARMS[:k]:                       # rotate the order (machine drift)
                    cell = rows.setdefault(name, {}).setdefault(str(s), {}).setdefault(str(R), {})
                    if arm in cell:
                        continue
                    row = run_arm(p, st, arm, R, s, kw=kw, name=name)
                    cell[arm] = row
                    flag = ("  LATE" if row["time"] > R + 0.5 else "") + (f"  ERROR {row['error']}" if row["error"] else "")
                    print(f"  {name} s{s} R={R:3.1f} {arm:10s} gain {100 * row['gain']:+.2f}% "
                          f"attempts {row['n_attempts']} improved {row['n_improved']} t={row['time']:.2f}s{flag}",
                          flush=True)
                    json.dump(res, open(OUT, "w"), indent=1)


def cmd_report(a):
    res = json.load(open(OUT))
    rows_all = res["rows"]
    pts = [(n, s) for n, s in E12.decision_points("all") if str(s) in rows_all.get(n, {})]
    insts = sorted({n for n, _ in pts}, key=lambda n: (n.startswith("H"), n))
    L = [f"# E16 report: cheaper relax and round ({res['machine']})", "",
         f"relax_fast = {res['fast']} (from the pilot). relax_rand = E12's setting {E12_RELAX}. "
         f"{len(pts)} decision points, {len(insts)} instances. Paired gain over starts = (f_starts - f_arm) / f_starts.", ""]
    verdict = {}
    for R in BUDGETS:
        rows = {(n, s): rows_all[n][str(s)].get(str(R), {}) for n, s in pts}
        rows = {k: v for k, v in rows.items() if all(arm in v for arm in ARMS)}
        n_inst = len({n for n, _ in rows})
        occ = sum(E12.idle_time(n, s) >= R for n, s in rows)
        L += [f"## R = {R:.0f} s ({len(rows)} points; {occ} of them had >= {R:.0f} s idle in their own 20 s run)", "",
              "| arm | gain over f* | paired gain over starts | W/T/L | instances better/worse | worst instance | "
              "held-out only | public only | late | rule (a,b,c,d) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            g = [v[arm]["gain"] for v in rows.values()]
            late = sum(v[arm]["time"] > R + 0.5 for v in rows.values())
            if arm == REF:
                L.append(f"| {arm} | {100 * np.mean(g):+.2f}% | (reference) | | | | | | {late} | |")
                continue
            per, w, t, l = {}, 0, 0, 0
            for (n, s), v in rows.items():
                fa, fr = v[arm]["f"], v[REF]["f"]
                per.setdefault(n, []).append((fr - fa) / abs(fr))
                if abs(fa - fr) <= TIE * max(abs(fa), abs(fr)):
                    t += 1
                elif fa < fr:
                    w += 1
                else:
                    l += 1
            im = {n: float(np.mean(v)) for n, v in per.items()}
            pair = float(np.mean([d for v in per.values() for d in v]))
            held = [d for n, v in per.items() if E12.source(n) == "synthetic" for d in v]
            pub = [d for n, v in per.items() if E12.source(n) == "public" for d in v]
            ib, iw = sum(v > 0 for v in im.values()), sum(v < 0 for v in im.values())
            worst = min(im, key=im.get)
            ok = (pair >= 0.005, ib >= int(np.ceil(2 / 3 * n_inst)), im[worst] >= -0.01, bool(held) and np.mean(held) > 0)
            if arm == "relax_fast":
                verdict[R] = all(ok)
            L.append(f"| {arm} | {100 * np.mean(g):+.2f}% | {100 * pair:+.2f}% | {w}/{t}/{l} | {ib}/{iw} | "
                     f"{worst} {100 * im[worst]:+.2f}% | {E12.fmt(held)} | {E12.fmt(pub)} | {late} | "
                     + " ".join("✓" if x else "✗" for x in ok) + " |")
        L += ["", "| instance | relax_rand | relax_fast | fast - rand |", "|---|---|---|---|"]
        for n in insts:
            d = {arm: [(v[REF]["f"] - v[arm]["f"]) / abs(v[REF]["f"]) for (nn, _), v in rows.items() if nn == n]
                 for arm in ("relax_rand", "relax_fast")}
            if d["relax_fast"]:
                L.append(f"| {n} | {100 * np.mean(d['relax_rand']):+.2f}% | {100 * np.mean(d['relax_fast']):+.2f}% | "
                         f"{100 * (np.mean(d['relax_fast']) - np.mean(d['relax_rand'])):+.2f}% |")
        L.append("")
    Rstar = next((R for R in BUDGETS if all(verdict.get(RR, False) for RR in BUDGETS if RR >= R)), None)
    L += ["## Decision (rule fixed before the duel)", "",
          "* relax_fast qualifies at: " + (", ".join(f"{R:.0f} s" for R in BUDGETS if verdict.get(R)) or "no budget"),
          f"* **{'Use relax_fast when time left >= R* = %.0f s; starts otherwise (a proposal for the team).' % Rstar if Rstar else 'relax_fast does not qualify at every budget from some R* on: starts stays.'}**"]
    open(REPORT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "pilot", "duel", "report"])
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    {"freeze": cmd_freeze, "pilot": cmd_pilot, "duel": cmd_duel, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

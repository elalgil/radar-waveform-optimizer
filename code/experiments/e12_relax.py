"""E12: relax and round vs "starts" at equal time (design: docs/local_minima_research.md §6). From code/:

    python experiments/make_heldout.py              # once: the held-out instances H1-H8
    python experiments/e12_relax.py smoke           # correctness only: every arm runs, keeps f <= f*, stays in time
    python experiments/e12_relax.py pilot           # fixes (rank, double, rho) by the pre-registered rule
    python experiments/e12_relax.py freeze          # frozen stuck points of H1-H8 (20 s main stage, seeds 0-2)
    python experiments/e12_relax.py duel            # all arms x budgets 3/6/10 s x 51 points (resumable)
    python experiments/e12_relax.py report          # applies the decision rule -> results/e12_report.md

Data flag (`--data`, for freeze / duel / report; default `all`): which decision points are used.
  * `public`    only the course's public instances (radar_package/public, seeds 1-3)
  * `synthetic` only our generated held-out instances H1-H8 (experiments/make_heldout.py, seeds 0-2)
  * `all`       both: the pre-registered E12 design
Why a flag: the synthetic instances are our own construction (their parameter ranges come from the public ones),
so the team may later decide to trust only the official data, or only the unseen draws. Every result row carries
`"source": "public" | "synthetic"`, so the two kinds of data are never mixed by accident. A report on a subset goes to
results/e12_report_<data>.md, so it never overwrites the pre-registered report. With `--data public`, rule (d) below
cannot be checked: the report marks it n/a and says so in the verdict, instead of passing it silently.

Points (paired, from frozen stuck points; every arm gets a fresh clock of exactly R seconds):
  * public: 9 B/C/D instances x seeds 1-3, from E11's frozen long-run points (results/e11_stalls). Seed 0 of B_1,
    C_1 and D_1 is the pilot and is never used for the decision.
  * held-out: H1-H8 x seeds 0-2, frozen here with the same main stage (results/e12_stalls).
Budgets R = 3, 6, 10 s instead of the machine's own idle time: the idle time depends on the machine, and the grader's
is unknown, so the result is a rule on the time left (a mechanism), not on this laptop.

Arms: S0 none (gain 0 by definition, not run), S1 starts (reference, D17), S2 perturb, R1 relax_lift, R2 relax_rand.

Decision rule (fixed in advance, §6): an arm X qualifies at budget R if, over all decision points,
  (a) mean paired gain over S1 >= 0.5%;  (b) better than S1 on >= 2/3 of the 17 instances (per-instance mean);
  (c) worst per-instance mean gain over S1 >= -1%;  (d) mean gain over S1 on the held-out instances alone > 0.
If X qualifies at R* and at every larger R of the grid, the long workflow uses X when time left >= R*. If R1 and R2
both qualify and differ by < 0.5%, R2 is chosen (simpler, no eigenvector).

Protocol: one process per command, nothing else running, laptop kept awake (AGENTS.md pitfalls).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (1-thread environment, import paths, frozen-point helpers, keep_awake)

import argparse  # noqa: E402
import glob  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import problem  # noqa: E402
from core import Clock  # noqa: E402
from model_v0_2.after import run_after  # noqa: E402
from model_v0_2.utils import as_c64  # noqa: E402

RES = os.path.join(E.CODE, "results")
HELDOUT = os.path.join(RES, "heldout")
STALLS12 = os.path.join(RES, "e12_stalls")
PILOT = os.path.join(RES, "e12_pilot.json")
OUT = os.path.join(RES, "e12_relax.json")
REPORT = os.path.join(RES, "e12_report.md")
ARMS = ["starts", "perturb", "relax_lift", "relax_rand"]
REF = "starts"
BUDGETS = [3.0, 6.0, 10.0]
PUBLIC = [f"{t}_{i}" for t in "BCD" for i in (1, 2, 3)]
HELD = [f"H{i}" for i in range(1, 9)]
PILOT_POINTS = [("B_1", 0), ("C_1", 0), ("D_1", 0)]
PILOT_GRID = {"rank": (2, 4), "double": (False, True), "rho": (0.3, 0.5, 0.7)}
PILOT_R = 6.0
TIE = 1e-4
DATA = ("public", "synthetic", "all")


def source(name):
    """'synthetic' for our generated held-out instances (H*), 'public' for the course's instances. One place decides
    it, so the data flag, the row tag and the report can never disagree."""
    return "synthetic" if name.startswith("H") else "public"


def load_inst(name):
    path = os.path.join(HELDOUT, name + ".npz") if name.startswith("H") else os.path.join(E.PKG, "public", name + ".npz")
    t = time.perf_counter()
    p = problem.load(path)
    print(f"--- {name}: N={p.N} J={p.J} (load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def stall_file(name, seed):
    d = STALLS12 if name.startswith("H") else E.STALLS
    return os.path.join(d, f"{name}_long_s{seed}.npz")


def decision_points(data="all"):
    """The paired decision points (instance, seed), restricted by the data flag (`public`, `synthetic` or `all`)."""
    pts = [(n, s) for n in PUBLIC for s in (1, 2, 3)] + [(n, s) for n in HELD for s in (0, 1, 2)]
    return [(n, s) for n, s in pts if data == "all" or source(n) == data]


def idle_time(name, seed):
    """The idle time R this point had in its own 20 s run (stored at freeze time). It says how often a budget of the
    grid actually occurs on this machine, which the fixed-budget grid deliberately ignores."""
    return float(np.load(stall_file(name, seed), allow_pickle=True)["R"])


def run_arm(p, st, arm, R, seed, relax_kw=None, name=""):
    """One arm from one frozen point with exactly R seconds. f is exact (problem.objective after projection)."""
    clock = Clock(R, frac=1.0)
    rng = np.random.default_rng(1000 * seed + ARMS.index(arm) + 17 * int(R))
    t0 = time.perf_counter()
    b = run_after(arm, p, st["x"], clock, as_c64(p.A), rng, cands=st["cands"], used_label=st["used"],
                  relax_kw=relax_kw)
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    rr = i.get("relax_rounds") or []
    return {"f": f, "gain": (st["f"] - f) / abs(st["f"]), "time": el, "R": R, "n_attempts": i["n_attempts"],
            "n_improved": i["n_improved"], "t_first": i["t_first_improvement"], "error": i.get("error"),
            "relax": rr[:2], "f_star": st["f"], "source": source(name)}


def chosen_relax():
    if not os.path.exists(PILOT):
        raise SystemExit("run the pilot first: python experiments/e12_relax.py pilot")
    return json.load(open(PILOT))["chosen"]


# ---------------------------------------------------------------------------------------------------------------------
def cmd_smoke(a):
    """Correctness only, short budgets on B_1 seed 0 (a pilot point, never a decision point)."""
    p = load_inst("B_1")
    st = E.load_stall(stall_file("B_1", 0))
    ok = True
    for arm, R in itertools.product(ARMS, (3.0,)):
        for kw in ({"rank": 2, "double": False, "rho": 0.5}, {"rank": 4, "double": True, "rho": 0.5}):
            if arm in ("starts", "perturb") and kw["rank"] == 4:
                continue
            row = run_arm(p, st, arm, R, 0, relax_kw=kw, name="B_1")
            bad = row["error"] or row["time"] > R + 0.5 or row["f"] > st["f"] * (1 + 1e-12)
            ok &= not bad
            print(f"  {arm:10s} {kw if arm.startswith('relax') else ''} R={R}: gain {100 * row['gain']:+.3f}% "
                  f"attempts {row['n_attempts']} improved {row['n_improved']} t={row['time']:.2f}s "
                  f"relax={[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in row['relax']]}"
                  + ("  FAIL " + str(row["error"]) if bad else ""), flush=True)
    print("SMOKE", "PASSED" if ok else "FAILED")


def cmd_pilot(a):
    """Pre-registered rule: the (rank, double, rho) with the highest mean gain at R = 6 s over both relax arms and the
    3 pilot points; among configurations within 0.5% of the best, the cheapest (rank 2 before 4, complex64 only
    before the complex128 continuation), then the highest mean."""
    E.keep_awake()
    res = json.load(open(PILOT)) if os.path.exists(PILOT) else {"runs": {}}
    configs = [dict(zip(PILOT_GRID, v)) for v in itertools.product(*PILOT_GRID.values())]
    for name, seed in PILOT_POINTS:
        p = load_inst(name)
        st = E.load_stall(stall_file(name, seed))
        for kw in configs:
            key = f"r{kw['rank']}_d{int(kw['double'])}_rho{kw['rho']}"
            for arm in ("relax_lift", "relax_rand"):
                k = f"{name}|{seed}|{arm}|{key}"
                if k in res["runs"]:
                    continue
                row = run_arm(p, st, arm, PILOT_R, seed, relax_kw=kw, name=name)
                res["runs"][k] = row
                print(f"  {name} s{seed} {arm:10s} {key:16s} gain {100 * row['gain']:+.2f}% t={row['time']:.2f}s "
                      f"relaxed F {[round(100 * r.get('F_gain', 0), 1) for r in row['relax']]}% "
                      f"polished {[r.get('n_polished') for r in row['relax']]}", flush=True)
                json.dump(res, open(PILOT, "w"), indent=1)
    mean = {}
    for kw in configs:
        key = f"r{kw['rank']}_d{int(kw['double'])}_rho{kw['rho']}"
        g = [v["gain"] for k, v in res["runs"].items() if k.endswith("|" + key)]
        mean[key] = (float(np.mean(g)), kw)
    best = max(v[0] for v in mean.values())
    near = [(kw["rank"], int(kw["double"]), -m, key) for key, (m, kw) in mean.items() if m >= best - 0.005]
    chosen_key = min(near)[3]
    res["mean_gain"] = {k: v[0] for k, v in mean.items()}
    res["chosen"] = mean[chosen_key][1]
    res["chosen_key"] = chosen_key
    json.dump(res, open(PILOT, "w"), indent=1)
    for k, (m, _) in sorted(mean.items(), key=lambda kv: -kv[1][0]):
        print(f"  {k:16s} mean gain {100 * m:+.2f}%")
    print(f"PILOT CHOSEN: {chosen_key} -> {res['chosen']}")


def cmd_freeze(a):
    E.keep_awake()
    os.makedirs(STALLS12, exist_ok=True)
    if a.data == "public":
        print("freeze: --data public selects no synthetic instance; nothing to freeze")
        return
    for name in a.instances or HELD:
        todo = [s for s in (0, 1, 2) if not os.path.exists(stall_file(name, s))]
        if not todo:
            continue
        p = load_inst(name)
        for seed in todo:
            x, f, R, t_stall, cands, used = E.main_stage(p, 20.0, seed)
            np.savez(stall_file(name, seed), x=x, f=f, R=R, T=20.0, t_stall=t_stall, used=used,
                     cand_f=np.array([c[0] for c in cands]), cand_lab=np.array([c[1] for c in cands]),
                     cand_X=np.stack([c[2] for c in cands], axis=1).astype(np.complex64))
            print(f"  {name} seed {seed}: f*={f:.6f} stall at {t_stall:.2f}s (idle R={R:.2f}s), used={used}", flush=True)


def cmd_duel(a):
    E.keep_awake()
    kw = chosen_relax()
    print(f"relax configuration (from the pilot): {kw}", flush=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    pts = decision_points(a.data)
    names = a.instances or sorted({n for n, _ in pts}, key=lambda n: [n for n, _ in pts].index(n))
    for name in names:
        seeds = [s for n, s in pts if n == name]
        todo = [(s, R, arm) for s in seeds for R in BUDGETS for arm in ARMS
                if arm not in res.get(name, {}).get(str(s), {}).get(str(R), {})]
        if not todo:
            continue
        p = load_inst(name)
        for s in seeds:
            st = E.load_stall(stall_file(name, s))
            for R in BUDGETS:
                k = (s + int(R)) % len(ARMS)
                for arm in ARMS[k:] + ARMS[:k]:                      # rotate the order (machine drift)
                    if arm in res.get(name, {}).get(str(s), {}).get(str(R), {}):
                        continue
                    row = run_arm(p, st, arm, R, s, relax_kw=kw, name=name)
                    res.setdefault(name, {}).setdefault(str(s), {}).setdefault(str(R), {})[arm] = row
                    flag = ("  LATE" if row["time"] > R + 0.5 else "") + ("  ERROR " + row["error"] if row["error"] else "")
                    print(f"  {name} s{s} R={R:4.1f} {arm:10s} gain {100 * row['gain']:+.2f}% "
                          f"attempts {row['n_attempts']} improved {row['n_improved']} t={row['time']:.2f}s{flag}",
                          flush=True)
                    json.dump(res, open(OUT, "w"), indent=1)


def fmt(d):
    """A mean gain as a table cell; '-' when the data flag left no point of that source."""
    return f"{100 * np.mean(d):+.2f}%" if d else "-"


def cmd_report(a):
    res = json.load(open(OUT))
    kw = json.load(open(PILOT))["chosen"] if os.path.exists(PILOT) else "?"
    pts = [(n, s) for n, s in decision_points(a.data) if str(s) in res.get(n, {})]
    check_d = a.data != "public"
    insts = sorted({n for n, _ in pts}, key=lambda n: (n.startswith("H"), n))
    L = [f"# E12 report (generated by `experiments/e12_relax.py report --data {a.data}`)\n",
         f"Data: **{a.data}** (public = the course's instances, synthetic = our generated H1-H8). "
         f"Relax configuration from the pilot: `{kw}`. Decision points: {len(pts)} "
         f"({sum(source(n) == 'public' for n, _ in pts)} public, {sum(source(n) == 'synthetic' for n, _ in pts)} synthetic), "
         f"{len(insts)} instances. Gains are relative; paired gain over starts = (f_starts - f_arm) / f_starts.\n"]
    qualifies = {arm: {} for arm in ARMS if arm != REF}
    means = {arm: {} for arm in ARMS if arm != REF}
    for R in BUDGETS:
        rows = {(n, s): res[n][str(s)].get(str(R), {}) for n, s in pts}
        rows = {k: v for k, v in rows.items() if all(arm in v for arm in ARMS)}
        n_inst = len({n for n, _ in rows})
        L.append(f"\n## Budget R = {R:.0f} s ({len(rows)} points, {n_inst} instances)\n")
        occ = [idle_time(n, s) >= R for n, s in rows]
        L.append(f"Points whose own 20 s run left at least {R:.0f} s idle: {sum(occ)}/{len(occ)} (the others are "
                 f"'what if' points: their L-BFGS was still running, or stalled later).\n")
        L.append("| arm | gain over f* | paired gain over starts | W/T/L vs starts (points) | instances better/worse "
                 "| worst instance | synthetic only | public only | late | rule (a,b,c,d) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for arm in ARMS:
            g = [v[arm]["gain"] for v in rows.values()]
            late = sum(v[arm]["time"] > R + 0.5 for v in rows.values())
            if arm == REF:
                L.append(f"| {arm} | {100 * np.mean(g):.2f}% | (reference) | | | | | | {late} | |")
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
            held = [d for n, v in per.items() if source(n) == "synthetic" for d in v]
            pub = [d for n, v in per.items() if source(n) == "public" for d in v]
            ib, iw = sum(v > 0 for v in im.values()), sum(v < 0 for v in im.values())
            worst_n = min(im, key=im.get)
            ok = (pair >= 0.005, ib >= int(np.ceil(2 / 3 * n_inst)), im[worst_n] >= -0.01,
                  (bool(held) and float(np.mean(held)) > 0) if check_d else None)
            qualifies[arm][R] = all(x is not False for x in ok)
            means[arm][R] = pair
            L.append(f"| {arm} | {100 * np.mean(g):.2f}% | {100 * pair:+.2f}% | {w}/{t}/{l} | {ib}/{iw} | "
                     f"{worst_n} {100 * im[worst_n]:+.2f}% | {fmt(held)} | {fmt(pub)} | "
                     f"{late} | " + " ".join({True: "✓", False: "✗", None: "n/a"}[x] for x in ok) + " |")
        L.append("\nPer instance, paired gain over starts (mean over seeds):\n")
        L.append("| instance | source | " + " | ".join(a_ for a_ in ARMS if a_ != REF) + " |")
        L.append("|---|---|" + "---|" * (len(ARMS) - 1))
        for n in insts:
            cells = []
            for arm in ARMS:
                if arm == REF:
                    continue
                d = [(v[REF]["f"] - v[arm]["f"]) / abs(v[REF]["f"]) for (nn, _), v in rows.items() if nn == n]
                cells.append(f"{100 * np.mean(d):+.2f}%" if d else "-")
            L.append(f"| {n} | {source(n)} | " + " | ".join(cells) + " |")
    L.append("\n## Decision (rule fixed in advance)\n")
    winners = {}
    for arm, q in qualifies.items():
        Rstar = next((R for R in BUDGETS if all(q.get(RR, False) for RR in BUDGETS if RR >= R)), None)
        L.append(f"* {arm}: qualifies at " + (", ".join(f"{R:.0f} s" for R in BUDGETS if q.get(R)) or "no budget")
                 + (f" -> R* = {Rstar:.0f} s" if Rstar else ""))
        if Rstar and arm in ("relax_lift", "relax_rand"):
            winners[arm] = Rstar
    if not winners:
        verdict = "No relax arm qualifies: `starts` stays (D17)."
    elif len(winners) == 2 and abs(np.mean(list(means["relax_lift"].values())) -
                                   np.mean(list(means["relax_rand"].values()))) < 0.005:
        verdict = f"Both relax arms qualify within 0.5%: choose relax_rand (simpler), from R* = {winners['relax_rand']:.0f} s."
    else:
        arm = max(winners, key=lambda k: np.mean(list(means[k].values())))
        verdict = f"Choose {arm} when time left >= R* = {winners[arm]:.0f} s; starts otherwise."
    if not check_d:
        verdict += (" (Rule (d) was not checked: `--data public` has no synthetic instance, so this is rules "
                    "(a)-(c) only, not the pre-registered rule.)")
    L.append(f"\n**{verdict}**")
    if "perturb" in winners or qualifies.get("perturb") and any(qualifies["perturb"].values()):
        L.append("\n(perturb qualifying is reported, but replacing S1 by S2 was not the question of E12.)")
    out = REPORT if a.data == "all" else REPORT.replace(".md", f"_{a.data}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "pilot", "freeze", "duel", "report"])
    ap.add_argument("--instances", nargs="+")
    ap.add_argument("--data", choices=DATA, default="all",
                    help="decision points: public (course instances), synthetic (our H1-H8) or all (pre-registered)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # the report prints check marks (cp1252 console)
    {"smoke": cmd_smoke, "pilot": cmd_pilot, "freeze": cmd_freeze, "duel": cmd_duel, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

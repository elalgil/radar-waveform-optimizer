"""E11: escape the local minimum without restarting? Paired duels from frozen stuck points (model v0.2).

Design: docs/local_minima_research.md §5. From code/:

    python experiments/e11_escape.py selftest                       # B_1, short budgets: correctness, no timing claims
    python experiments/e11_escape.py freeze [--instances ...] [--seeds 0 1 2 3] [--runs short long]
    python experiments/e11_escape.py duel   [--strategies ...] [same filters]
    python experiments/e11_escape.py report

freeze  For every (instance, run, seed), run the v0.2 main stage once, exactly as `v02_spec_f64` with
        stop_on_stall: the spectral start (init_frac 0.35, D12), then L-BFGS + complex128 continuation until it
        stalls. Save the stuck point x*, f*, the time left R (the run's own 0.9 * max_time deadline minus the stall
        time), and all spectral candidates (for "starts") to results/e11_stalls/<inst>_<run>_s<seed>.npz.
        These files are regenerated on demand and are not committed (they are large and machine-specific).
duel    For every frozen point and every strategy (model_v0_2.after.STRATEGIES), run the strategy from x* with
        exactly R seconds on a fresh clock. Every strategy faces the same point and the same time, so the
        main-stage noise (repeat spread up to 20% in E10) cancels in the comparison. The strategy order rotates
        with the seed (machine drift). Results go to results/e11_escape.json (one row per point x strategy).
report  Per run length:
        * the gain over f* per strategy;
        * the paired gain over S1 = "starts" (E10's winner, D17), with wins/ties/losses counted using the
          grader's 0.01% tie rule;
        * the per-instance sign over the 9 instances and a two-sided sign test;
        * the gains per type, the attempts, and the time of the first improvement.
        It then applies the decision rule fixed in advance: a strategy replaces "starts" in a workflow if it gains
        >= 0.5% over it on average AND wins on >= 7 of 9 instances in that run length.

Protocol: one process per command, nothing else running, laptop kept awake (AGENTS.md pitfalls).
"""
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from math import comb  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, CODE)
sys.path.insert(1, PKG)
import problem  # noqa: E402
from core import Clock  # noqa: E402
from model_v0_2.after import STRATEGIES, run_after  # noqa: E402
from model_v0_2.escape import escape_vectors, multipliers, rank2_lift, rank2_value  # noqa: E402
from model_v0_2.inits import portfolio  # noqa: E402
from model_v0_2.local_lbfgs import run_lbfgs  # noqa: E402
from model_v0_2.utils import as_c64  # noqa: E402

RUNS = {"short": 5.0, "long": 20.0}
TIE = 1e-4
INSTANCES = [f"{t}_{i}.npz" for t in "BCD" for i in (1, 2, 3)]
STALLS = os.path.join(CODE, "results", "e11_stalls")
OUT = os.path.join(CODE, "results", "e11_escape.json")
REFERENCE = "starts"
MIN_R = 0.5          # seconds: frozen points with less idle time than this are excluded from the comparison


def load(name):
    t = time.perf_counter()
    p = problem.load(os.path.join(PKG, "public", name))
    print(f"--- {name}: N={p.N} (load {time.perf_counter() - t:.0f} s)", flush=True)
    return p


def main_stage(p, T, seed):
    """The v0.2 main stage up to the stall: spectral start + L-BFGS (complex64 -> complex128 -> stop).
    Returns x*, f* (exact, float64), R (seconds left before 0.9 T), the stall time, the candidates and the used label."""
    clock = Clock(T)
    rng = np.random.default_rng(seed)
    A64 = as_c64(p.A)
    cands = []
    out, _ = portfolio(p, 0.35 * clock.left(), rng, inits=("spectral",), A64=A64, spectral_kw={"keep": cands})
    f0, lab0, x0 = out[0]
    b = run_lbfgs(p, None, x_init=x0, clock=clock, A64=A64, double_on_stall=True, stop_on_stall=True)
    t_stall = clock.elapsed()
    used = lab0[len("spectral("):-1] if lab0.startswith("spectral(") else lab0
    x = np.asarray(b.x, dtype=complex)
    return x, float(p.objective(x)), max(0.0, clock.left()), t_stall, cands, used


def stall_path(name, run, seed):
    return os.path.join(STALLS, f"{name[:-4]}_{run}_s{seed}.npz")


def cmd_freeze(a):
    os.makedirs(STALLS, exist_ok=True)
    for name in a.instances:
        p = load(name)
        for run in a.runs:
            for seed in a.seeds:
                x, f, R, t_stall, cands, used = main_stage(p, RUNS[run], seed)
                np.savez(stall_path(name, run, seed), x=x, f=f, R=R, T=RUNS[run], t_stall=t_stall, used=used,
                         cand_f=np.array([c[0] for c in cands]), cand_lab=np.array([c[1] for c in cands]),
                         cand_X=np.stack([c[2] for c in cands], axis=1).astype(np.complex64))
                print(f"  {run:5s} seed {seed}: f*={f:.6f} stall at {t_stall:.2f}s, R={R:.2f}s, used={used}",
                      flush=True)


def load_stall(path):
    z = np.load(path, allow_pickle=False)
    cands = [(float(f), str(l), z["cand_X"][:, i].astype(complex)) for i, (f, l) in
             enumerate(zip(z["cand_f"], z["cand_lab"]))]
    return {"x": z["x"], "f": float(z["f"]), "R": float(z["R"]), "T": float(z["T"]),
            "t_stall": float(z["t_stall"]), "used": str(z["used"]), "cands": cands}


def duel_one(p, st, strategy, seed):
    """One strategy from one frozen point, with exactly R seconds."""
    clock = Clock(st["R"], frac=1.0)                   # deadline = R
    rng = np.random.default_rng(1000 * seed + STRATEGIES.index(strategy))
    t0 = time.perf_counter()
    b = run_after(strategy, p, st["x"], clock, as_c64(p.A), rng, cands=st["cands"], used_label=st["used"])
    el = time.perf_counter() - t0
    f = float(problem.objective(problem.project(b.x, p), p))
    i = b.info
    return {"f": f, "gain": (st["f"] - f) / abs(st["f"]), "time": el, "n_attempts": i["n_attempts"],
            "n_improved": i["n_improved"], "t_first": i["t_first_improvement"], "error": i.get("error"),
            "lambda": (i.get("rank2_rounds") or i.get("guided_rounds") or [{}])[0].get("lambda")}


def cmd_duel(a):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in a.instances:
        files = [(run, s, stall_path(name, run, s)) for run in a.runs for s in a.seeds]
        files = [f for f in files if os.path.exists(f[2])]
        if not files:
            continue
        p = load(name)
        for run, seed, path in files:
            st = load_stall(path)
            k = seed % len(a.strategies)
            order = a.strategies[k:] + a.strategies[:k]           # rotate with the seed
            for s in order:
                row = duel_one(p, st, s, seed)
                row.update({"f_star": st["f"], "R": st["R"]})
                res.setdefault(name, {}).setdefault(run, {}).setdefault(str(seed), {})[s] = row
                flag = "  LATE" if row["time"] > st["R"] + 0.5 else ""
                flag += "  ERROR " + row["error"] if row["error"] else ""
                print(f"  {run:5s} seed {seed} R={st['R']:5.2f}s {s:13s} f={row['f']:.6f} gain={100 * row['gain']:+.2f}% "
                      f"attempts={row['n_attempts']} improved={row['n_improved']} t={row['time']:.2f}s{flag}", flush=True)
                json.dump(res, open(OUT, "w"), indent=1)


def sign_test(wins, losses):
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_report(a):
    res = json.load(open(OUT))
    lines = []
    for run in ("short", "long"):
        allpts = [(inst, seed, rows) for inst in sorted(res) for seed, rows in res[inst].get(run, {}).items()]
        # Points where the main stage used the whole budget (R < MIN_R) give every strategy zero time and zero gain:
        # they say nothing about which strategy is better and only dilute the means. They are counted, not compared.
        pts = [pt for pt in allpts if pt[2][next(iter(pt[2]))]["R"] >= MIN_R]
        if allpts and len(pts) < len(allpts):
            idle = sorted({i for i, _, rows in allpts if rows[next(iter(rows))]["R"] < MIN_R})
            lines.append(f"\n{run} run: {len(allpts) - len(pts)} of {len(allpts)} frozen points had no idle time "
                         f"(R < {MIN_R} s) and are excluded: " + ", ".join(i[:3] for i in idle))
        if not pts:
            continue
        n_inst = len({i for i, _, _ in pts})
        need = int(np.ceil(7 / 9 * n_inst))             # the pre-registered 7-of-9 proportion
        strategies = [s for s in STRATEGIES if any(s in rows for _, _, rows in pts)]
        R = [rows[next(iter(rows))]["R"] for _, _, rows in pts]
        lines.append(f"\n### {run} run: {len(pts)} frozen points, time left R = {np.mean(R):.1f} s on average "
                     f"(min {min(R):.1f}, max {max(R):.1f})\n")
        lines.append("| strategy | gain over f* | paired gain over starts | wins/ties/losses vs starts (points) | "
                     "instances better/worse vs starts | sign test p | B | C | D | attempts | first improvement |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        verdict = []
        for s in strategies:
            g = [rows[s]["gain"] for _, _, rows in pts if s in rows]
            pair, w, t, l = [], 0, 0, 0
            per_inst = {}
            for inst, _, rows in pts:
                if s in rows and REFERENCE in rows:
                    fs, fr = rows[s]["f"], rows[REFERENCE]["f"]
                    d = (fr - fs) / abs(fr)
                    pair.append(d)
                    per_inst.setdefault(inst, []).append(d)
                    if abs(fs - fr) <= TIE * max(abs(fs), abs(fr)):
                        t += 1
                    elif fs < fr:
                        w += 1
                    else:
                        l += 1
            im = {i: np.mean(v) for i, v in per_inst.items()}
            ib = sum(v > 0 for v in im.values())
            iw = sum(v < 0 for v in im.values())
            by = {ty: [rows[s]["gain"] for inst, _, rows in pts if inst.startswith(ty) and s in rows] for ty in "BCD"}
            att = np.mean([rows[s]["n_attempts"] for _, _, rows in pts if s in rows])
            tf = [rows[s]["t_first"] for _, _, rows in pts if s in rows and rows[s]["t_first"] is not None]
            lines.append(f"| {s} | {100 * np.mean(g):.2f}% | {100 * np.mean(pair):+.2f}% | {w}/{t}/{l} | {ib}/{iw} | "
                         f"{sign_test(ib, iw):.3f} | " + " | ".join(f"{100 * np.mean(v):.2f}%" if v else "-"
                                                                   for v in by.values())
                         + f" | {att:.1f} | " + (f"{np.mean(tf):.1f} s ({len(tf)} pts)" if tf else "-") + " |")
            if s != REFERENCE and pair and np.mean(pair) >= 0.005 and ib >= need:
                verdict.append(s)
        lines.append(f"\nDecision rule (>= 0.5% over starts and better on >= {need}/{n_inst} instances with idle time, "
                     f"the 7-of-9 proportion): "
                     + (", ".join(verdict) + " qualifies" if verdict else "no strategy replaces starts")
                     + f" in the {run} run.")
    print("\n".join(lines))


def cmd_selftest(a):
    """Correctness only (B_1, one seed): the rank-2 lift descends, every strategy runs, keeps f <= f*, stays in time."""
    p = load("B_1.npz")
    A64 = as_c64(p.A)
    x, f, R, t_stall, cands, used = main_stage(p, 20.0, 0)     # long run: L-BFGS stalls with time left
    print(f"  frozen (long run): f*={f:.6f} stall {t_stall:.2f}s R={R:.2f}s, {len(cands)} candidates, used={used}")
    ok = True
    # 1. theory check (Boumal Cor. 3.10): the rank-2 lift along the lowest eigenvector of S is a strict descent for
    #    small t. Only small t is covered by the theorem; larger t may go uphill (and does: +6e-4 at t = 0.1).
    w, U, ev = escape_vectors(A64, x, 2, 2.0, np.random.default_rng(0))
    y, f_check = multipliers(p.A, x)
    ts = (0.003, 0.01, 0.03, 0.1, 0.3)
    d = [rank2_value(p.A, rank2_lift(x, U[:, 0], t)) - f_check for t in ts]
    descent = w[0] < 0 and d[0] < 0 and d[1] < 0
    ok &= descent
    print(f"  lambda_min(S)={w[0]:.4f} (LOBPCG {ev['t']:.2f}s); F(Y_t) - f* for t=" + ",".join(map(str, ts)) + ": "
          + ", ".join(f"{v:+.2e}" for v in d) + ("  OK (strict descent for small t)" if descent else "  FAIL"))
    # 2. every strategy with a 4 s budget: runs, keeps f <= f*, returns in time
    budget = 4.0
    st = {"x": x, "f": f, "R": budget, "cands": cands, "used": used}
    for s in STRATEGIES:
        row = duel_one(p, st, s, 0)
        bad = row["error"] or row["time"] > budget + 0.6 or row["f"] > f * (1 + 1e-7)
        ok &= not bad
        print(f"  {s:13s} f={row['f']:.6f} gain={100 * row['gain']:+.2f}% attempts={row['n_attempts']} "
              f"improved={row['n_improved']} lambda={row['lambda'] and round(row['lambda'][0], 4)} "
              f"t={row['time']:.2f}s" + ("  FAIL " + str(row["error"]) if bad else ""), flush=True)
    print("SELFTEST", "PASSED" if ok else "FAILED")


def keep_awake():
    """Ask Windows not to sleep while this process runs (SetThreadExecutionState, the equivalent of macOS
    `caffeinate -i`). In E8 a run "took" 491 s because the laptop went to standby while perf_counter kept counting
    (AGENTS.md pitfalls). It changes no system setting, and the request ends with the process. No-op elsewhere."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main():
    keep_awake()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("freeze", "duel"):
        s = sub.add_parser(c)
        s.add_argument("--instances", nargs="+", default=INSTANCES)
        s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
        s.add_argument("--runs", nargs="+", default=["short", "long"], choices=list(RUNS))
        if c == "duel":
            s.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    sub.add_parser("report")
    sub.add_parser("selftest")
    a = ap.parse_args()
    {"freeze": cmd_freeze, "duel": cmd_duel, "report": cmd_report, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()

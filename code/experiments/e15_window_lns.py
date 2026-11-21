"""E15: can window large-neighbourhood search (window LNS) escape the stuck point x*? From code/:

    python experiments/e15_window_lns.py cert     # window-certificate scan (not timed; any thread count)
    python experiments/e15_window_lns.py duel     # timed: lns vs starts from frozen points, 1 thread
    python experiments/e15_window_lns.py report   # -> results/e15_window_lns_report.md

Idea and method: model_v0_2/lns.py (fix x* outside a window W of m samples, re-solve the window's homogenized
sub-problem min z^H M z, |z| = 1, size m + 1, by SDR multistart; accept only decreases).

Why a certificate scan first (found in the prototype, 2026-11-21): on B_1, 130 windows of m = 64-256 and ~17k
sub-solves accepted nothing. That is either a weak sub-solver or a fact about x*. The dual certificate decides it:
with the sub-problem's multipliers y_z = Re(conj(z0) * (M z0)) (= y_W of the full problem, plus y_t = Re(b^H x_W)),

    S_sub = M - Diag(y_z) PSD   =>   z0 = [x*_W; 1] is the *global* optimum of the window sub-problem

(Boumal 2015, the same certificate as E4/V4, applied to the sub-problem). Then no sub-solver, however good, can
improve that window. `cert` measures, per instance and window size m, the share of random contiguous windows whose
sub-certificate has a negative eigenvalue (< -1e-10, the machine-precision zero is z0's own direction), and the
same for a "guided" window: the m samples with the most energy in the negative eigenspace of the full S.

Points: the 9 public B/C/D instances, seed 0 of E11's frozen long-run points (results/e11_stalls, regenerated here
if missing with the same main stage). Seed 0 only: this is a diagnosis of the idea, not a tuning run.

Duel (timed, 1 thread, fresh clock of R = 6 s from the same x*): starts (D17 reference), lns small (m = 128,
0.2 s per window), lns half (m = N/2, 1 s per window, the smallest size with negative sub-curvature on B_1).

Decision rule (fixed before the full run):
  * If, on every instance, no window with m <= N/4 has a negative sub-certificate, the small-window LNS idea is
    closed: x* is window-optimal, and its non-optimality needs moves of > 25% of the samples at once.
  * lns is worth a full E12-style duel only if some lns arm beats starts at R = 6 s on >= 5 of 9 instances.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e11_escape as E  # noqa: E402  (sets the 1-thread environment, import paths, frozen-point helpers)

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from core import Clock  # noqa: E402
from model_v0_2.after import run_after  # noqa: E402
from model_v0_2.lns import window_problem  # noqa: E402
from model_v0_2.utils import as_c64  # noqa: E402

RES = os.path.join(E.CODE, "results")
OUT = os.path.join(RES, "e15_window_lns.json")
REPORT = os.path.join(RES, "e15_window_lns_report.md")
INSTANCES = [f"{t}_{i}" for t in "BCD" for i in (1, 2, 3)]
SEED = 0
M_GRID = (64, 128, 256, 512, 768, 1024, 1536, 2048)
N_CONTIG = 20
NEG = -1e-10
R_DUEL = 6.0


def stuck_point(name, p):
    """E11's frozen long-run point (seed 0), frozen now if missing."""
    path = E.stall_path(name + ".npz", "long", SEED)
    if not os.path.exists(path):
        os.makedirs(E.STALLS, exist_ok=True)
        x, f, R, t_stall, cands, used = E.main_stage(p, 20.0, SEED)
        np.savez(path, x=x, f=f, R=R, T=20.0, t_stall=t_stall, used=used, cand_f=np.array([c[0] for c in cands]),
                 cand_lab=np.array([c[1] for c in cands]),
                 cand_X=np.stack([c[2] for c in cands], axis=1).astype(np.complex64))
        print(f"  froze {name} s{SEED}: f*={f:.6f}, idle R={R:.2f}s", flush=True)
    return E.load_stall(path)


def load_res():
    return json.load(open(OUT)) if os.path.exists(OUT) else {"machine": platform.platform(), "cert": {}, "duel": {}}


def sub_lmin(A, x, Ax, W):
    """Smallest eigenvalue of the window sub-problem's certificate S_sub = M - Diag(y_z)."""
    M, z0 = window_problem(A, x, Ax, W)
    yz = np.real(np.conj(z0) * (M @ z0))
    return float(np.linalg.eigvalsh(M - np.diag(yz))[0])


def cmd_cert(a):
    res = load_res()
    for name in a.instances:
        if name in res["cert"]:
            continue
        p = E.load(name + ".npz")
        st = stuck_point(name, p)
        x = st["x"].astype(complex)
        A, N = p.A, p.N
        Ax = A @ x
        y = np.real(np.conj(x) * Ax)
        t = time.perf_counter()
        w, U = np.linalg.eigh(A - np.diag(y))
        neg = w < NEG
        energy = np.sum(np.abs(U[:, neg]) ** 2, axis=1)
        top10 = float(np.sort(energy)[::-1][: N // 10].sum() / energy.sum())
        row = {"N": N, "f_star": st["f"], "lambda_min": float(w[0]), "n_neg": int(neg.sum()),
               "neg_energy_top10pct": top10, "t_eigh": time.perf_counter() - t, "m": {}}
        print(f"{name}: lambda_min(S) = {w[0]:.4g}, {neg.sum()} negative eigenvalues, top 10% of samples hold "
              f"{100 * top10:.0f}% of the negative-eigenspace energy", flush=True)
        rng = np.random.default_rng(0)
        for m in M_GRID:
            if m >= N:
                break
            starts = rng.integers(0, N - m + 1, N_CONTIG)
            lc = [sub_lmin(A, x, Ax, np.arange(s, s + m)) for s in starts]
            lg = sub_lmin(A, x, Ax, np.sort(np.argsort(-energy)[:m]))
            row["m"][str(m)] = {"contig_min": min(lc), "contig_frac_neg": float(np.mean(np.array(lc) < NEG)),
                                "guided": lg}
            print(f"  m={m:5d} ({100 * m / N:4.1f}% of N): contiguous windows with a negative sub-certificate "
                  f"{int(np.sum(np.array(lc) < NEG))}/{N_CONTIG} (min {min(lc):+.3g}); guided {lg:+.3g}", flush=True)
        res["cert"][name] = row
        json.dump(res, open(OUT, "w"), indent=1)


ARMS = {"starts": None,
        "lns_small": {"m": 128, "sub_t": 0.2, "kind": "contig", "polish_every": 1},
        "lns_half": {"m": "half", "sub_t": 1.0, "kind": "contig", "polish_every": 1}}


def cmd_duel(a):
    E.keep_awake()
    res = load_res()
    for name in a.instances:
        done = res["duel"].get(name, {})
        if all(k in done for k in ARMS):
            continue
        p = E.load(name + ".npz")
        st = stuck_point(name, p)
        A64 = as_c64(p.A)
        for k, (arm, kw) in enumerate(ARMS.items()):
            if arm in done:
                continue
            if kw and kw["m"] == "half":
                kw = dict(kw, m=p.N // 2)
            clock = Clock(R_DUEL, frac=1.0)
            rng = np.random.default_rng(1500 + k)
            t0 = time.perf_counter()
            b = run_after("starts" if arm == "starts" else "lns", p, st["x"], clock, A64, rng, cands=st["cands"],
                          used_label=st["used"], lns_kw=kw)
            el = time.perf_counter() - t0
            f = float(p.objective(b.x))
            row = {"f": f, "gain": (st["f"] - f) / abs(st["f"]), "time": el, "f_star": st["f"],
                   "idle_R": st["R"], "lns": b.info.get("lns"), "error": b.info.get("error")}
            done[arm] = row
            res["duel"][name] = done
            json.dump(res, open(OUT, "w"), indent=1)
            print(f"  {name} {arm:9s} gain {100 * row['gain']:+.3f}% t={el:.2f}s lns={row['lns']}"
                  + (f"  ERROR {row['error']}" if row["error"] else "") + ("  LATE" if el > R_DUEL + 0.5 else ""),
                  flush=True)


def cmd_report(a):
    res = load_res()
    L = [f"# E15 report: window LNS ({res['machine']})", "",
         "## Window-certificate scan (seed 0 stuck points, long run)", "",
         "Share of 20 random contiguous windows whose sub-problem certificate has a negative eigenvalue "
         "(0/20 = x* is the proven global optimum of every such window). In brackets: the guided window "
         "(the m samples with the most negative-eigenspace energy) - n = negative, 0 = PSD.", ""]
    ms = [m for m in M_GRID if any(str(m) in r["m"] for r in res["cert"].values())]
    L.append("| instance | N | lambda_min(S) | #neg | top-10% energy | " + " | ".join(f"m={m}" for m in ms) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(ms))
    closed = True
    for name in INSTANCES:
        r = res["cert"].get(name)
        if not r:
            continue
        cells = []
        for m in ms:
            c = r["m"].get(str(m))
            if c is None:
                cells.append("-")
                continue
            cells.append(f"{round(c['contig_frac_neg'] * N_CONTIG)}/{N_CONTIG} ({'n' if c['guided'] < NEG else '0'})")
            if m <= r["N"] // 4 and (c["contig_frac_neg"] > 0 or c["guided"] < NEG):
                closed = False
        L.append(f"| {name} | {r['N']} | {r['lambda_min']:.4f} | {r['n_neg']} | "
                 f"{100 * r['neg_energy_top10pct']:.0f}% | " + " | ".join(cells) + " |")
    L += ["", "## Duel at R = 6 s (fresh clock, same x*, 1 thread)", "",
          "| instance | starts | lns_small (m=128) | lns_half (m=N/2) | windows accepted (small / half) |",
          "|---|---|---|---|---|"]
    wins = {"lns_small": 0, "lns_half": 0}
    for name in INSTANCES:
        d = res["duel"].get(name)
        if not d or not all(k in d for k in ARMS):
            continue
        for arm in wins:
            wins[arm] += d[arm]["f"] < d["starts"]["f"] * (1 - 1e-4)
        L.append(f"| {name} | {100 * d['starts']['gain']:+.2f}% | {100 * d['lns_small']['gain']:+.2f}% | "
                 f"{100 * d['lns_half']['gain']:+.2f}% | {d['lns_small']['lns']['accepted']}/"
                 f"{d['lns_small']['lns']['tried']} / {d['lns_half']['lns']['accepted']}/{d['lns_half']['lns']['tried']} |")
    L += ["", "## Decision (rule fixed before the full run)", "",
          f"* Small windows (m <= N/4): {'**closed** - no negative sub-certificate on any instance' if closed else 'open - some window m <= N/4 has negative sub-curvature'}.",
          f"* Wins over starts (of {len(res['duel'])} instances; tie = 1e-4): lns_small {wins['lns_small']}, "
          f"lns_half {wins['lns_half']}. A full duel is warranted only with >= 5 of 9."]
    open(REPORT, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cert", "duel", "report"])
    ap.add_argument("--instances", nargs="+", default=INSTANCES)
    a = ap.parse_args()
    {"cert": cmd_cert, "duel": cmd_duel, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

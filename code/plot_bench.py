"""Objective vs. time on the 12 public instances, one figure per run (short / long).

    python3 plot_bench.py                       # all solvers in results/bench.json
    python3 plot_bench.py --solvers gd power

y axis: the gap  f(x_best(t)) - lambda_min(A)  on a log scale.  lambda_min is a lower bound on f
(||x||^2 = N), so the gap is always >= 0, and it compares instances whose f has different signs (type A/C).
lambda_min comes from results/instance_stats.json (experiments/instance_stats.py).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Fixed colour per solver (colour follows the solver, never its rank); categorical palette order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
ORDER = ["gd", "power"]          # baselines always get slots 1 and 2; new solvers are appended


def colour(name):
    if name not in ORDER:
        ORDER.append(name)
    return PALETTE[ORDER.index(name) % len(PALETTE)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=os.path.join(HERE, "results", "bench.json"))
    ap.add_argument("--solvers", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res = json.load(open(a.bench))
    stats = json.load(open(os.path.join(HERE, "results", "instance_stats.json")))
    names = sorted(res)
    for run in ("short", "long"):
        fig, axes = plt.subplots(4, 3, figsize=(12, 13), constrained_layout=True)
        for ax, name in zip(axes.ravel(), names):
            lmin = stats[name]["lam_min"]
            sols = res[name].get(run, {})
            for s in (a.solvers or sols):
                if s not in sols:
                    continue
                h = sols[s]["hist"]
                t = [p[0] for p in h]
                g = [max(p[1] - lmin, 1e-12) for p in h]
                ax.plot(t, g, lw=2, color=colour(s), label=f"{s}  ({sols[s]['f']:+.5f})")
            ax.set_yscale("log")
            ax.set_title(f"{name}  (λmin = {lmin:+.4f})", fontsize=10)
            ax.grid(True, which="major", color="#e6e5e0", lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=8)
            ax.legend(fontsize=8, frameon=False)
        for ax in axes[-1]:
            ax.set_xlabel("time (s)")
        for ax in axes[:, 0]:
            ax.set_ylabel("f(x) − λmin(A)")
        fig.suptitle(f"Objective gap vs. time, {run} run (max_time = {5 if run == 'short' else 20} s)")
        path = os.path.join(a.out, f"objective_vs_time_{run}{a.tag}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()

"""Held-out synthetic instances H1-H8 for E12 (docs/local_minima_research.md §6). From code/:

    python experiments/make_heldout.py            # writes results/heldout/H*.npz (not committed) + results/heldout_params.json

Why: the grade comes from 24 hidden instances, 4 of which mix types (work_process §4, "do not overfit"). A decision
that only holds on our 12 public instances may be overfitted to them. These instances are never used for tuning;
E12's decision rule requires the result to hold on them on their own.

Generator: the form in `radar_package/problem.py`'s docstring, with parameter ranges that bracket the public B/C/D
instances (measured 2026-11-20):
  * K = 2N interference bursts c_i[n] = a_i exp(-((n - tau_i)/L_i)^2 / 2) exp(2 pi i (f_i n + beta_i n^2 / 2));
  * f_i uniform on [-0.5, 0.5), tau_i uniform on [0, N), L_i log-uniform on [4, 2N], beta_i uniform on +-1/(2N);
  * amplitudes log-uniform over 1.5 decades (public: 0.0018-0.059), then rescaled so that sum_i ||c_i||^2 = N
    (problem.py: "a waveform with random phases has f about 1");
  * wanted chirps as in C: s_freq uniform on [-0.3, 0.25], s_chirp uniform on +-1/(2N), s_amp 0.00413.
Caveat: the ranges come from the public instances, so "held-out" means *not tuned on*, not *independent of*.

The family covers sizes and mixes we have not seen (H5-H8):
  H1, H2  N=2048, J=0          B-like, new draws
  H3      N=2048, J=16         C-like, new draw
  H4      N=4096, J=0          D-like, new draw
  H5      N=4096, J=16         mixed C + D: wanted signals at D's size
  H6      N=3072, J=8          an unseen N and J
  H7      N=2048, J=1, s_amp 0.03  mixed A + B: one strong wanted chirp. In A the wanted chirp's eigenvalue is about
                               -0.13 lambda_max; here |s|^2 = N s_amp^2 = 1.8, about -0.13 of B's lambda_max ~ 14.
                               (A's own s_amp = 0.25 at N = 2048 would give |s|^2 = 128: a trivial instance.)
  H8      N=2048, J=0, K=N/4   fewer, stronger interferers
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
sys.path.insert(0, PKG)
from common.instances import save_npz  # noqa: E402

OUTDIR = os.path.join(CODE, "results", "heldout")
SPECS = {  # id: (N, K, J, s_amp, seed)
    "H1": (2048, 4096, 0, 0.0, 1001),
    "H2": (2048, 4096, 0, 0.0, 1002),
    "H3": (2048, 4096, 16, 0.00413, 1003),
    "H4": (4096, 8192, 0, 0.0, 1004),
    "H5": (4096, 8192, 16, 0.00413, 1005),
    "H6": (3072, 6144, 8, 0.00413, 1006),
    "H7": (2048, 4096, 1, 0.03, 1007),
    "H8": (2048, 512, 0, 0.0, 1008),
}


def burst_energy(N, tau, width, block=512):
    """||c_i||^2 / a_i^2 = sum_n exp(-((n - tau_i)/L_i)^2), in blocks (no complex exponentials needed)."""
    n = np.arange(N, dtype=float)[:, None]
    out = np.empty(len(tau))
    for k in range(0, len(tau), block):
        t = (n - tau[None, k:k + block]) / width[None, k:k + block]
        out[k:k + block] = np.sum(np.exp(-t * t), axis=0)
    return out


def make(N, K, J, s_amp, seed):
    """The arrays and meta of one instance, in the format of the public .npz files."""
    rng = np.random.default_rng(seed)
    freq = rng.uniform(-0.5, 0.5, K)
    tau = rng.uniform(0, N, K)
    width = np.exp(rng.uniform(np.log(4.0), np.log(2.0 * N), K))
    chirp = rng.uniform(-1, 1, K) / (2.0 * N)
    amp = 10 ** rng.uniform(-1.5, 0.0, K)
    amp *= np.sqrt(N / np.sum(amp ** 2 * burst_energy(N, tau, width)))     # sum_i ||c_i||^2 = N
    arrays = {"freq": freq, "tau": tau, "width": width, "chirp": chirp, "amp": amp,
              "s_freq": rng.uniform(-0.3, 0.25, J), "s_chirp": rng.uniform(-1, 1, J) / (2.0 * N),
              "s_amp": np.full(J, s_amp)}
    meta = {"topic": "waveform", "kind": "H", "N": N, "K": K, "J": J}
    return arrays, meta


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    log = {}
    for hid, (N, K, J, s_amp, seed) in SPECS.items():
        t = time.perf_counter()
        arrays, meta = make(N, K, J, s_amp, seed)
        save_npz(os.path.join(OUTDIR, f"{hid}.npz"), arrays, meta)
        log[hid] = {"N": N, "K": K, "J": J, "s_amp": s_amp, "seed": seed}
        print(f"{hid}: N={N} K={K} J={J} s_amp={s_amp} seed={seed} ({time.perf_counter() - t:.1f} s)", flush=True)
    json.dump({"generator": "experiments/make_heldout.py", "instances": log},
              open(os.path.join(CODE, "results", "heldout_params.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

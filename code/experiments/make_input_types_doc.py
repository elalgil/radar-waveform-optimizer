"""Build `docs/input_types_illustrated.html`: an illustrated explainer of the input (interference) types.

What
----
One self-contained HTML page (inline SVG, no scripts, no external files) for the oral exam. It shows, for each
input type of `work_process.md` §7 (barrage, partial-band, spot, pulsed, swept, dominant, mixed, and the public A):

  a. a time-frequency energy map of the interference, drawn from the source parameters (tau, L, f, beta, a);
  b. the sorted eigenvalue spectrum of A, computed with numpy.linalg.eigvalsh on a small-N version (N = 512;
     public A_1 at its own N = 64);
  c. the measured features (`model_v0_1_1.regime.input_features`) and the label (`input_label`) of the SAME
     instance, plus the expected difficulty and solver path, quoted from E21a / E21b / E22 (NOTES.md).

Then the decision rule (the 8 rules of `input_label`, thresholds read from the code) and a scatter plot of all our
instances in the (n_eff, spread_f) plane, and a limits box.

Why
---
* The team must explain the type detection behind D22 in the interview; a picture of what each type *is* (where its
  energy sits in time and frequency) and of what it does to A (its eigenvalues) is faster to explain than tables.
* Every number on the page is computed here or quoted from work_process.md §7 / NOTES.md: features and
  eigenvalues come from the instances themselves, the difficulty lines are the measured E21a/E21b/E22 results.
* Light by design (the laptop may be benchmarking): N = 512 for every eigen-decomposition (0.1 s each); the scatter
  uses N = 2048 features computed from the source parameters only, with A never built (problem.Instance is
  replaced by a light holder for those calls, so no 2048 x 2048 matrix and no 4096-source C matrix are formed).
  D_1 is never loaded with problem.load; its source parameters come from the .npz (common.instances.load_npz).
* matplotlib is not installed (and must not be): the SVG is written as strings (rects, polylines, circles).

The time-frequency map
----------------------
Source i, c_i[n] = a_i exp(-((n - tau_i)/L_i)^2 / 2) exp(2 pi i (f_i n + beta_i n^2 / 2)), has power
|c_i[n]|^2 ~ exp(-((n - tau_i)/L_i)^2) in time (a Gaussian with sigma_t = L_i / sqrt 2) and instantaneous
frequency f_i + beta_i n (the derivative of the phase / 2 pi), wrapped into [-0.5, 0.5). Its Gaussian window
spreads it in frequency with power sigma_f = 1 / (2 sqrt(2) pi L_i) (short bursts are wideband). On a 64 x 64
grid, each source puts weight e_i = a_i^2 min(L_i, N) (the feature's energy, §7.4) into the time bins in
proportion to its window's mass in each bin (normalized inside the pulse), and spreads it over the frequency bins
around f_i + beta_i n_bin with sigma_f (plus the chirp's drift within one time bin). The colour is
log10(cell energy / max cell energy), 8 steps of 0.5 decade (cells below 1e-4 of the max are left blank).

    python experiments/make_input_types_doc.py        # from code/; writes ../docs/input_types_illustrated.html
"""
import html
import os
import sys
import time
from types import SimpleNamespace

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")       # before numpy: one thread, like every script here (light on the laptop)

import numpy as np  # noqa: E402
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
PKG = os.path.abspath(os.path.join(CODE, "..", "radar_package"))
for _p in (HERE, CODE, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import problem  # noqa: E402
from common.instances import load_npz  # noqa: E402
from model_v0_1_1 import regime as R  # noqa: E402
from model_v0_1_1.regime import input_features, input_label  # noqa: E402
from regime_instances import TYPE_NAME, TYPES, make_type  # noqa: E402

OUT = os.path.abspath(os.path.join(CODE, "..", "docs", "input_types_illustrated.html"))
N_SMALL = 512            # N of the illustrated generated instances (eigvalsh: ~0.1 s each)
N_SCATTER = 2048         # N of the generated instances in the scatter (features only, A never built)
K_SCATTER = range(5)     # instances k = 0..4 of each type in the scatter
G = 64                   # time-frequency grid
NEAR_ZERO = 1e-3         # "near-zero" eigenvalue, as in E21a's "eig < 1e-3" column
LOG_FLOOR, LOG_CEIL = -6.0, 3.0   # y range of the eigenvalue plots (log10)
DECADES, LEVELS = 4.0, 8          # heatmap colour scale: 4 decades in 8 steps


# ---------------------------------------------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------------------------------------------
class _Light:
    """Stand-in for problem.Instance that keeps the arrays and skips C and A (for features only)."""

    def __init__(self, arrays, meta):
        self.meta, self.kind = meta, meta["kind"]
        self.N, self.K, self.J = meta["N"], meta["K"], meta["J"]
        for k, v in arrays.items():
            setattr(self, k, v)


def light_type(t, N, k):
    """make_type(t, N, k) without building A: the same source parameters (same seed, same code path)."""
    real = problem.Instance
    problem.Instance = _Light
    try:
        return make_type(t, N, k)
    finally:
        problem.Instance = real


def public_params(name):
    """The source parameters of a public instance as a param-like object, from the .npz (no matrix built)."""
    arrays, meta = load_npz(os.path.join(PKG, "public", f"{name}.npz"))
    return SimpleNamespace(N=meta["N"], K=meta["K"], J=meta["J"], **arrays)


def fired_rule(ft):
    """Number (1-8) of the input_label rule that fires; mirrors input_label and is checked against it."""
    if ft["w_wanted"] >= R.W_SOLVED:
        return 1
    if ft["spread_f"] < R.SPREAD_SPOT:
        return 2
    if ft["n_eff"] < R.N_EFF_DOMINANT:
        return 3
    if ft["phi_burst"] >= R.MAJOR:
        return 4
    if ft["phi_chirp"] >= R.MAJOR:
        return 5
    if (ft["phi_burst"] >= R.MINOR) + (ft["phi_chirp"] >= R.MINOR) + (ft["q_free"] >= R.FREE_BIN) >= 2:
        return 6
    if ft["q_free"] >= R.FREE_BIN:
        return 7
    return 8


RULE_LABEL = {1: "solved-wanted", 2: "spot", 3: "dominant", 4: "pulsed", 5: "swept", 6: "mixed", 7: "partial-band",
              8: "barrage"}


# ---------------------------------------------------------------------------------------------------------------
# Time-frequency energy map
# ---------------------------------------------------------------------------------------------------------------
def tf_map(p, block=256):
    """G x G energy grid [time bin, frequency bin] of the interference of p (see the module docstring)."""
    N = p.N
    a, L = np.asarray(p.amp, float), np.asarray(p.width, float)
    tau, f0, beta = np.asarray(p.tau, float), np.asarray(p.freq, float), np.asarray(p.chirp, float)
    e = a ** 2 * np.minimum(L, N)
    t_edges = np.linspace(0.0, N, G + 1)
    t_mid = 0.5 * (t_edges[:-1] + t_edges[1:])
    f_edges = np.linspace(-0.5, 0.5, G + 1)
    out = np.zeros((G, G))
    for s in range(0, len(a), block):
        sl = slice(s, s + block)
        sig_t = np.maximum(L[sl], 1e-9) / np.sqrt(2.0)
        wt = np.diff(ndtr((t_edges[None, :] - tau[sl, None]) / sig_t[:, None]), axis=1)      # (k, G)
        wt /= np.maximum(wt.sum(axis=1, keepdims=True), 1e-300)
        wt *= e[sl, None]
        nu = np.mod(f0[sl, None] + beta[sl, None] * t_mid[None, :] + 0.5, 1.0) - 0.5          # (k, G)
        sig_f = np.sqrt((1.0 / (2 * np.sqrt(2) * np.pi * L[sl])) ** 2
                        + (np.abs(beta[sl]) * (N / G)) ** 2 / 12.0)                            # (k,)
        sig_f = np.maximum(sig_f, 1e-6)[:, None, None]
        pf = np.zeros((len(a[sl]), G, G))
        for shift in (-1.0, 0.0, 1.0):                                                         # wrap-around
            z = (f_edges[None, None, :] - nu[:, :, None] - shift) / sig_f
            pf += np.diff(ndtr(z), axis=2)
        out += np.einsum("kt,ktf->tf", wt, pf)
    return out


def tf_svg(grid, N, wanted=None):
    """SVG heatmap of a tf_map grid; runs of equal colour along time are merged into one rect.
    wanted: optional list of (g, eta) wanted chirps, drawn as dashed lines g + eta n."""
    cs, x0, y0 = 4, 46, 10
    W, H = x0 + G * cs + 12, y0 + G * cs + 40
    lv = np.full(grid.shape, -1, dtype=int)
    rel = np.log10(np.maximum(grid / grid.max(), 1e-300))
    m = rel >= -DECADES
    lv[m] = np.minimum(((rel[m] + DECADES) / (DECADES / LEVELS)).astype(int), LEVELS - 1)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="fig" role="img" aria-label="time-frequency energy map">',
             f'<rect x="{x0}" y="{y0}" width="{G * cs}" height="{G * cs}" class="hm-bg"/>']
    for j in range(G):                                   # frequency bin j, drawn with +0.5 at the top
        y = y0 + (G - 1 - j) * cs
        i = 0
        while i < G:
            q = lv[i, j]
            r = i
            while r + 1 < G and lv[r + 1, j] == q:
                r += 1
            if q >= 0:
                parts.append(f'<rect x="{x0 + i * cs}" y="{y}" width="{(r - i + 1) * cs}" height="{cs}" class="q{q}"/>')
            i = r + 1
    if wanted:
        for g, eta in wanted:
            n = np.linspace(0, N, 400)
            nu = np.mod(g + eta * n + 0.5, 1.0) - 0.5
            seg, pts = [], []
            for k in range(len(n)):
                if k and abs(nu[k] - nu[k - 1]) > 0.5:
                    seg.append(pts)
                    pts = []
                pts.append(f"{x0 + n[k] / N * G * cs:.1f},{y0 + (0.5 - nu[k]) * G * cs:.1f}")
            seg.append(pts)
            for pts in seg:
                if len(pts) > 1:
                    parts.append(f'<polyline points="{" ".join(pts)}" class="wanted"/>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{G * cs}" height="{G * cs}" class="frame"/>')
    for v in (0.5, 0.25, 0.0, -0.25, -0.5):
        y = y0 + (0.5 - v) * G * cs
        parts.append(f'<line x1="{x0 - 4}" x2="{x0}" y1="{y:.1f}" y2="{y:.1f}" class="tick"/>'
                     f'<text x="{x0 - 6}" y="{y + 3.5:.1f}" class="ax" text-anchor="end">{v:+.2f}</text>')
    for v in (0, N // 2, N):
        x = x0 + v / N * G * cs
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0 + G * cs}" y2="{y0 + G * cs + 4}" class="tick"/>'
                     f'<text x="{x:.1f}" y="{y0 + G * cs + 15}" class="ax" text-anchor="middle">{v}</text>')
    parts.append(f'<text x="{x0 + G * cs / 2}" y="{H - 8}" class="axl" text-anchor="middle">time sample n</text>'
                 f'<text x="12" y="{y0 + G * cs / 2}" class="axl" text-anchor="middle" '
                 f'transform="rotate(-90 12 {y0 + G * cs / 2})">frequency (cycles/sample)</text></svg>')
    return "".join(parts)


def ramp_svg():
    """The heatmap colour scale (shared by all panels)."""
    w = 26
    parts = [f'<svg viewBox="0 0 {LEVELS * w + 150} 34" class="ramp" role="img" aria-label="colour scale">']
    for q in range(LEVELS):
        parts.append(f'<rect x="{q * w}" y="2" width="{w - 2}" height="14" rx="2" class="q{q}"/>')
    parts.append(f'<text x="0" y="30" class="ax">1e-4</text>'
                 f'<text x="{LEVELS * w - 2}" y="30" class="ax" text-anchor="end">1 = max cell</text>'
                 f'<text x="{LEVELS * w + 8}" y="13" class="ax">energy / max (log)</text></svg>')
    return "".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Eigenvalue spectrum
# ---------------------------------------------------------------------------------------------------------------
def fmt(v, d=3):
    """Short number format for labels."""
    if v == 0:
        return "0"
    if abs(v) >= 100:
        return f"{v:.0f}"
    return f"{v:.{d}g}"


def eig_svg(w):
    """SVG of the eigenvalues sorted from largest to smallest on a log scale (values below 1e-6 at the floor)."""
    N = len(w)
    ws = np.sort(w)[::-1]
    x0, y0, pw, ph = 46, 10, 256, 256
    W, H = x0 + pw + 12, y0 + ph + 40

    def Y(lg):
        return y0 + (LOG_CEIL - lg) / (LOG_CEIL - LOG_FLOOR) * ph

    lg = np.log10(np.maximum(ws, 10 ** LOG_FLOOR))
    xs = x0 + (np.arange(N) + 0.5) / N * pw
    pts = " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xs, lg))
    lmax = float(ws[0])
    share = float(np.mean(w < NEAR_ZERO))
    n_neg = int(np.sum(w < -NEAR_ZERO))
    parts = [f'<svg viewBox="0 0 {W} {H}" class="fig" role="img" aria-label="eigenvalue spectrum">',
             f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" class="plot-bg"/>',
             f'<rect x="{x0}" y="{Y(np.log10(NEAR_ZERO)):.1f}" width="{pw}" '
             f'height="{Y(LOG_FLOOR) - Y(np.log10(NEAR_ZERO)):.1f}" class="nz"/>',
             f'<text x="{x0 + pw - 4}" y="{Y(LOG_FLOOR) - 6:.1f}" class="ax" text-anchor="end">'
             f'near zero (&lt; 1e-3): {share * 100:.0f}% of eigenvalues</text>']
    for e in range(int(LOG_FLOOR), int(LOG_CEIL) + 1, 3):
        y = Y(e)
        parts.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{x0 - 6}" y="{y + 3.5:.1f}" class="ax" text-anchor="end">1e{e}</text>')
    ym = Y(np.log10(lmax))
    parts.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{ym:.1f}" y2="{ym:.1f}" class="lmax"/>'
                 f'<text x="{x0 + 40}" y="{ym - 5:.1f}" class="lab">λ_max = {fmt(lmax)}</text>')
    parts.append(f'<polyline points="{pts}" class="spec"/>')
    if n_neg:
        parts.append(f'<text x="{x0 + pw - 4}" y="{Y(LOG_FLOOR) - 20:.1f}" class="ax" text-anchor="end">'
                     f'{n_neg} negative (wanted signal), drawn at the floor</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" class="frame"/>')
    for fr in (0, 0.5, 1.0):
        x = x0 + fr * pw
        parts.append(f'<text x="{x:.1f}" y="{y0 + ph + 15}" class="ax" text-anchor="middle">{fr:g}</text>')
    parts.append(f'<text x="{x0 + pw / 2}" y="{H - 8}" class="axl" text-anchor="middle">'
                 f'rank / N (largest first, N = {N})</text>'
                 f'<text x="12" y="{y0 + ph / 2}" class="axl" text-anchor="middle" '
                 f'transform="rotate(-90 12 {y0 + ph / 2})">eigenvalue of A (log)</text></svg>')
    return "".join(parts), lmax, share, n_neg, float(ws[-1])


# ---------------------------------------------------------------------------------------------------------------
# Text of the panels (every number quoted from NOTES.md E21a / E21b / E22 or work_process.md §7)
# ---------------------------------------------------------------------------------------------------------------
PANELS = [
    dict(key="T1", title="Barrage (public B-like)", lit="barrage jamming / broadband noise; dense spectrum",
         gen="T1: the sources of public B_1 resampled to N (mixed_instances.make_instance), K = 2N, so the "
             "public B/C/D composition (95–96% of the energy in long tones, 12–13% chirped).",
         difficulty="E21a (N = 2048): regret of the default 8.4% (5 s) / 3.9% (20 s); converges, then relax_spec "
                    "uses the leftover time. Many local minima, no exact null space (eig &lt; 1e-3: 0% in E21a).",
         path="D21 default (spectral start, L-BFGS, relax_spec from 3 s left). Quiet-path starts were slightly worse "
              "here in E21b (−1.42% short), so D22 must not fire on it.", d22=False),
    dict(key="T2", title="Partial-band (crowded band with gaps)",
         lit="spectrum sharing, reserved / licensed bands (Aubry, De Maio et al. 2014)",
         gen="T2: tones (+10% of sources chirped) whose frequencies avoid 3 free gaps covering 30% of the band. The "
             "generator places f_i (the frequency at n = 0) outside the gaps, so the chirped sources sweep into "
             "them later in the pulse (the diagonal streaks).",
         difficulty="E21a: the most multi-basin type, regret 23.4% (5 s) / 6.8% (20 s), seed spread up to 6.9%; "
                    "the gaps give an exact null space (13% of eigenvalues &lt; 1e-3 at N = 2048).",
         path="D21 default. E21b candidate init_frac 0.15 (+3.79%, 20 s only) and erratic quiet-path starts; no "
              "switch adopted for this label.", d22=False),
    dict(key="T3", title="Spot", lit="spot jamming: a jammer concentrated on one frequency",
         gen="T3: 32 strong long tones inside one band of width 0.15 (98% of the energy) over a weak 2% full-band "
             "background.",
         difficulty="E21a: very ill-conditioned (λ_max 583 at N = 2048), iteration-limited; regret 5.0% (5 s) / "
                    "2.4% (20 s). Large free part of the band.",
         path="D22: tone + quiet-path starts added. E22 on fresh instances: +1.55% to +5.47% (5 s), +0.88% to "
              "+2.70% (20 s).", d22=True),
    dict(key="T4", title="Pulsed / bursty", lit="other pulsed radars, TDMA bursts (frequency hopping: as pulsed)",
         gen="T4: 80% of the energy in short bursts (L = 4–16 samples), 20% long tones.",
         difficulty="E21a: regret 8.4% (5 s) / 2.6% (20 s); behaves like B in the long run.",
         path="D21 default.", d22=False),
    dict(key="T5", title="Swept / chirp (LFM)", lit="sweep jamming, FMCW crossing interferers, LFM radars",
         gen="T5: 80% of the energy in chirps sweeping 0.1–0.5 cycles/sample during the burst, 20% long tones.",
         difficulty="E21a: regret 3.4% (5 s) / 1.8% (20 s); behaves like B in the long run.",
         path="D21 default.", d22=False),
    dict(key="T6", title="Dominant emitters", lit="a few strong sources over a weak background",
         gen="T6: 5 strong long tones hold 60% of the energy, over a public-like background (40%).",
         difficulty="E21a: the hardest type for the default, regret 58.2% (5 s) / 50.0% (20 s); λ_max 702 at "
                    "N = 2048 (vs 14 for B), iteration-limited.",
         path="D22: tone + quiet-path starts added. E21b +31% (both runs); E22 on fresh instances up to +39.66% "
              "(5 s) / +35.68% (20 s).", d22=True),
    dict(key="T7", title="Mixed", lit="combination of classes (4 of the 24 hidden instances mix types)",
         gen="T7: 40% bursts + 40% chirps + 20% tones, all outside 3 free gaps (30% of the band).",
         difficulty="E21a: regret 12.0% (5 s) / 1.1% (20 s); behaves like B in the long run.",
         path="D21 default.", d22=False),
    dict(key="A_1", title="Public A (short pulse, strong wanted signal)",
         lit="few concentrated sources + a strong wanted echo",
         gen="Public A_1: N = 64, K = 16 sources, J = 1 wanted chirp with N·b² = 4 (dashed line).",
         difficulty="D6: every method reaches the certified global optimum (SDP tight, 1010 starts converge to one "
                    "point). The negative eigenvalue is the wanted signal.",
         path="Label solved-wanted (rule 1): D21/D19 default; at N = 64 many solves fit, so the SDR multistart "
              "(D19) runs. D22 never fires.", d22=False),
]

FEATURE_DOC = [
    ("phi_tone", "φ_tone", "energy share of long tones, L ≥ N/4"),
    ("phi_burst", "φ_burst", "energy share of short bursts, L ≤ 16"),
    ("phi_chirp", "φ_chirp", "energy share swept > 0.05 cycles/sample"),
    ("spread_f", "spread_f", "entropy over 64 frequency bins (1 = whole band)"),
    ("q_free", "q_free", "share of frequency bins with &lt; 20% of the mean"),
    ("n_eff", "n_eff", "effective number of sources (Σe)² / Σe²"),
    ("w_wanted", "w_wanted", "N · max b²: strongest wanted signal"),
]


def feat_val(k, v):
    if k == "n_eff":
        return f"{v:.1f}" if v < 100 else f"{v:.0f}"
    return f"{v:.3f}" if k != "w_wanted" or v < 10 else f"{v:.1f}"


def panel_html(spec, p, ft, label, rule, tf, eig):
    """One card: two figures, the features table, the label and the difficulty / path lines."""
    svg_e, lmax, share, n_neg, lmin = eig
    hot = {2: "spread_f", 3: "n_eff", 4: "phi_burst", 5: "phi_chirp", 7: "q_free", 1: "w_wanted"}.get(rule)
    rows = []
    for k, name, doc in FEATURE_DOC:
        cls = ' class="hot"' if k == hot or (rule == 6 and k in ("phi_burst", "phi_chirp", "q_free")) else ""
        rows.append(f"<tr{cls}><td>{name}</td><td class='num'>{feat_val(k, ft[k])}</td><td>{doc}</td></tr>")
    neg = f"; λ_min = {fmt(lmin)}" if n_neg else ""
    badge = "badge d22" if spec["d22"] else "badge"
    return f"""
<section class="card" id="{spec['key']}">
  <header><h3>{spec['title']}</h3><span class="{badge}">label: {label} <small>(rule {rule})</small></span></header>
  <p class="lit"><b>Literature class:</b> {spec['lit']}.<br><b>Instance shown:</b> {spec['gen']}
     Here N = {p.N}, K = {p.K}, J = {p.J} (<code>{html.escape(spec['src'])}</code>).</p>
  <div class="figs">
    <figure>{tf}<figcaption>Where the interference energy sits (N = {p.N}).</figcaption></figure>
    <figure>{svg_e}<figcaption>Eigenvalues of A (eigvalsh, N = {p.N}): λ_max = {fmt(lmax)},
      {share * 100:.1f}% below 1e-3{neg}.</figcaption></figure>
  </div>
  <table class="feat"><thead><tr><th>feature</th><th>value</th><th>meaning</th></tr></thead>
  <tbody>{''.join(rows)}</tbody></table>
  <p class="diff"><b>Difficulty:</b> {spec['difficulty']}</p>
  <p class="path"><b>Solver path:</b> {spec['path']}</p>
</section>"""


# ---------------------------------------------------------------------------------------------------------------
# Scatter of all instances in the (n_eff, spread_f) plane
# ---------------------------------------------------------------------------------------------------------------
def scatter_svg(points):
    """points: list of dicts (name, group, n_eff, spread, label). group: public / gen / shown."""
    x0, y0, pw, ph = 56, 8, 620, 400
    W, H = x0 + pw + 20, y0 + ph + 48
    lx0, lx1 = 0.0, 3.5          # log10 n_eff
    ys0, ys1 = 0.3, 1.06

    def X(n):
        return x0 + (np.log10(max(n, 1.0)) - lx0) / (lx1 - lx0) * pw

    def Y(s):
        return y0 + (ys1 - s) / (ys1 - ys0) * ph

    xd, ys = X(R.N_EFF_DOMINANT), Y(R.SPREAD_SPOT)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="fig wide" role="img" '
             f'aria-label="instances in the n_eff, spread_f plane">',
             f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" class="plot-bg"/>',
             f'<rect x="{x0}" y="{ys:.1f}" width="{pw}" height="{y0 + ph - ys:.1f}" class="reg-spot"/>',
             f'<rect x="{x0}" y="{y0}" width="{xd - x0:.1f}" height="{ys - y0:.1f}" class="reg-dom"/>',
             f'<text x="{x0 + pw - 8}" y="{y0 + ph - 10}" class="reg" text-anchor="end">rule 2: spot '
             f'(spread_f &lt; {R.SPREAD_SPOT})</text>',
             f'<text x="{x0 + 8}" y="{y0 + 18}" class="reg">rule 3: dominant</text>',
             f'<text x="{x0 + 8}" y="{y0 + 32}" class="reg">(n_eff &lt; {R.N_EFF_DOMINANT})</text>',
             f'<text x="{xd + 8:.1f}" y="{ys - 24:.1f}" class="reg">rules 4–8: pulsed, swept, mixed, '
             f'partial-band, barrage</text>',
             f'<text x="{xd + 8:.1f}" y="{ys - 10:.1f}" class="reg">(decided by φ_burst, φ_chirp, q_free, '
             f'not by this plane)</text>']
    for e in range(0, 4):
        x = X(10 ** e)
        parts.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y0 + ph}" class="grid"/>'
                     f'<text x="{x:.1f}" y="{y0 + ph + 16}" class="ax" text-anchor="middle">{10 ** e}</text>')
    for s in (0.4, 0.6, 0.8, 1.0):
        y = Y(s)
        parts.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{x0 - 6}" y="{y + 3.5:.1f}" class="ax" text-anchor="end">{s:.1f}</text>')
    parts.append(f'<line x1="{xd:.1f}" x2="{xd:.1f}" y1="{y0}" y2="{y0 + ph}" class="thr"/>'
                 f'<line x1="{x0}" x2="{x0 + pw}" y1="{ys:.1f}" y2="{ys:.1f}" class="thr"/>'
                 f'<text x="{xd + 4:.1f}" y="{y0 + 14}" class="thrl">n_eff = {R.N_EFF_DOMINANT}</text>'
                 f'<text x="{x0 + pw - 8}" y="{ys + 14:.1f}" class="thrl" text-anchor="end">spread_f = '
                 f'{R.SPREAD_SPOT}</text>')
    order = {"gen": 0, "public": 1, "shown": 2}
    for pnt in sorted(points, key=lambda d: order[d["group"]]):
        x, y = X(pnt["n_eff"]), Y(pnt["spread"])
        tip = (f"{pnt['name']}: n_eff = {pnt['n_eff']:.1f}, spread_f = {pnt['spread']:.3f}, "
               f"label = {pnt['label']}")
        r = {"gen": 4.5, "public": 5, "shown": 7}[pnt["group"]]
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="pt-{pnt["group"]}">'
                     f'<title>{html.escape(tip)}</title></circle>')

    # direct labels; the crowded lower-left clusters get leader lines into the empty lower-right region
    def sel(f):
        return [d for d in points if f(d)]

    def centre(q):
        return (X(10 ** float(np.mean([np.log10(d["n_eff"]) for d in q]))), Y(float(np.mean([d["spread"] for d in q]))))

    bcd = sel(lambda d: d["group"] == "public" and d["name"][0] in "BCD")
    parts.append(f'<text x="{X(max(d["n_eff"] for d in bcd)):.1f}" y="{Y(1.0) - 12:.1f}" class="lab" '
                 f'text-anchor="end">public B, C, D</text>')
    rest = sel(lambda d: d["group"] == "gen" and d["type"] in ("T1", "T2", "T4", "T5", "T7"))
    cx, _ = centre(rest)
    parts.append(f'<text x="{cx:.1f}" y="{Y(min(d["spread"] for d in rest)) + 20:.1f}" class="lab" '
                 f'text-anchor="middle">T1, T2, T4, T5, T7</text>')
    t6 = sel(lambda d: d["group"] == "gen" and d["type"] == "T6" and d["label"] == "dominant")
    top6 = max(t6, key=lambda d: d["spread"])
    parts.append(f'<text x="{X(top6["n_eff"]) + 10:.1f}" y="{Y(top6["spread"]) + 4:.1f}" class="lab">'
                 f'T6 dominant</text>')
    leaders = []
    t6s = sel(lambda d: d["group"] == "gen" and d["type"] == "T6" and d["label"] != "dominant")
    for d in t6s:
        leaders.append(((X(d["n_eff"]), Y(d["spread"])), 0.545,
                        f"{d['name'].split()[0]} {d['name'].split()[-1]}: n_eff {d['n_eff']:.1f}, spread "
                        f"{d['spread']:.2f} → spot (rule 2 first)"))
    leaders.append((centre(sel(lambda d: d["group"] == "gen" and d["type"] == "T3")), 0.47, "T3 spot (k = 0–4)"))
    leaders.append((centre(sel(lambda d: d["group"] == "public" and d["name"].startswith("A_"))), 0.39,
                    "public A_1–A_3 → solved-wanted (rule 1 first)"))
    for (px, py), ty, text in leaders:
        tx = X(60)
        parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx - 4:.1f}" y2="{Y(ty) - 4:.1f}" class="leader"/>'
                     f'<text x="{tx:.1f}" y="{Y(ty):.1f}" class="lab">{text}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" class="frame"/>')
    parts.append(f'<text x="{x0 + pw / 2}" y="{H - 8}" class="axl" text-anchor="middle">n_eff, effective number '
                 f'of sources (log scale)</text>'
                 f'<text x="14" y="{y0 + ph / 2}" class="axl" text-anchor="middle" '
                 f'transform="rotate(-90 14 {y0 + ph / 2})">spread_f</text></svg>')
    return "".join(parts)


# ---------------------------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------------------------
CSS = """
:root{color-scheme:light;--bg:#f7f7f5;--surface:#fcfcfb;--surface-2:#f0efec;--text:#0b0b0b;--text-2:#52514e;
--muted:#7a7974;--line:#dcdad3;--grid:#e9e7e1;--accent:#2a78d6;--accent-soft:#e3eefb;--warn-soft:#fdf1dc;
--warn:#8a5a00;--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--nz:#f1e6d6;--reg-spot:#fbe9e1;--reg-dom:#efeafb;
--q0:#cde2fb;--q1:#9ec5f4;--q2:#6da7ec;--q3:#3987e5;--q4:#2a78d6;--q5:#1c5cab;--q6:#184f95;--q7:#0d366b;
--hm-bg:#fcfcfb;--wanted:#eb6834}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#121211;
--surface:#1a1a19;--surface-2:#242422;--text:#f0efec;--text-2:#c3c2b7;--muted:#97968f;--line:#3a3936;
--grid:#2c2b29;--accent:#3987e5;--accent-soft:#1d2c40;--warn-soft:#3a2e17;--warn:#f0c46a;--s1:#3987e5;
--s2:#d95926;--s3:#199e70;--nz:#352c20;--reg-spot:#3a2620;--reg-dom:#2a2540;
--q0:#14304f;--q1:#184f95;--q2:#1c5cab;--q3:#256abf;--q4:#3987e5;--q5:#6da7ec;--q6:#9ec5f4;--q7:#e6f0fd;
--hm-bg:#0f0f0e;--wanted:#ff8f5c}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#121211;--surface:#1a1a19;--surface-2:#242422;--text:#f0efec;
--text-2:#c3c2b7;--muted:#97968f;--line:#3a3936;--grid:#2c2b29;--accent:#3987e5;--accent-soft:#1d2c40;
--warn-soft:#3a2e17;--warn:#f0c46a;--s1:#3987e5;--s2:#d95926;--s3:#199e70;--nz:#352c20;--reg-spot:#3a2620;
--reg-dom:#2a2540;--q0:#14304f;--q1:#184f95;--q2:#1c5cab;--q3:#256abf;--q4:#3987e5;--q5:#6da7ec;--q6:#9ec5f4;
--q7:#e6f0fd;--hm-bg:#0f0f0e;--wanted:#ff8f5c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,
"Helvetica Neue",Arial,sans-serif}
main{max-width:1120px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.75rem;line-height:1.25;margin:0 0 6px}h2{font-size:1.3rem;margin:40px 0 10px}
h3{font-size:1.1rem;margin:0}
p,li{color:var(--text);max-width:78ch}.sub{color:var(--text-2);margin-top:0}
code{font:0.88em ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--surface-2);padding:1px 4px;
border-radius:4px;overflow-wrap:anywhere}
.box{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
.eq{font:0.95rem ui-monospace,Consolas,monospace;overflow-wrap:anywhere;padding:8px 10px;
background:var(--surface-2);border-radius:6px}
.toc{display:flex;flex-wrap:wrap;gap:6px;padding:0;list-style:none;margin:12px 0}
.toc a{display:inline-block;padding:3px 10px;border:1px solid var(--line);border-radius:999px;color:var(--text);
text-decoration:none;font-size:0.9rem;background:var(--surface)}.toc a:hover{border-color:var(--accent)}
.cards{display:grid;grid-template-columns:1fr;gap:18px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px;min-width:0}
.card header{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.badge{font-size:0.85rem;padding:2px 10px;border-radius:999px;background:var(--surface-2);color:var(--text);
border:1px solid var(--line)}.badge.d22{background:var(--accent-soft);border-color:var(--accent)}
.badge small{color:var(--text-2)}
.lit{color:var(--text-2);font-size:0.93rem}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
figure{margin:0;min-width:0}figcaption{font-size:0.85rem;color:var(--text-2);margin-top:2px}
svg.fig{width:100%;height:auto;display:block;max-width:420px}svg.fig.wide{max-width:none;min-width:640px}
svg.ramp{width:100%;max-width:380px;height:auto;display:block;margin:6px 0}
svg text{fill:var(--text-2);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.ax{font-size:10px}.axl{font-size:11px;fill:var(--text-2)}.lab{font-size:11px;fill:var(--text);font-weight:600}
.reg{font-size:11px;fill:var(--text-2)}.thrl{font-size:11px;fill:var(--text);font-weight:600}
.hm-bg{fill:var(--hm-bg)}.plot-bg{fill:var(--surface)}.frame{fill:none;stroke:var(--line);stroke-width:1}
.tick{stroke:var(--muted);stroke-width:1}.grid{stroke:var(--grid);stroke-width:1}
.nz{fill:var(--nz)}.reg-spot{fill:var(--reg-spot)}.reg-dom{fill:var(--reg-dom)}
.spec{fill:none;stroke:var(--s1);stroke-width:2;stroke-linejoin:round}
.lmax{stroke:var(--text-2);stroke-width:1;stroke-dasharray:4 3}
.thr{stroke:var(--text);stroke-width:1.5;stroke-dasharray:6 4}
.leader{stroke:var(--muted);stroke-width:1}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:0.88rem;color:var(--text-2);margin:0 0 6px}
.legend span{display:inline-flex;align-items:center;gap:6px}.legend svg{width:16px;height:16px}
.wanted{fill:none;stroke:var(--wanted);stroke-width:2;stroke-dasharray:5 3}
.q0{fill:var(--q0)}.q1{fill:var(--q1)}.q2{fill:var(--q2)}.q3{fill:var(--q3)}.q4{fill:var(--q4)}
.q5{fill:var(--q5)}.q6{fill:var(--q6)}.q7{fill:var(--q7)}
.pt-public{fill:var(--s1);stroke:var(--surface);stroke-width:2}
.pt-gen{fill:var(--s2);stroke:var(--surface);stroke-width:2;fill-opacity:.9}
.pt-shown{fill:none;stroke:var(--s3);stroke-width:2.5}
table{border-collapse:collapse;width:100%;font-size:0.9rem}
th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-2);font-weight:600;border-bottom-color:var(--line)}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.feat{margin:10px 0 4px}.feat tr.hot td{background:var(--accent-soft);font-weight:600}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.rules td:first-child{font-weight:700;white-space:nowrap}
.rules tr.d22 td{background:var(--accent-soft)}
.diff,.path{font-size:0.93rem;margin:6px 0}
.limits{background:var(--warn-soft);border:1px solid var(--line);border-radius:10px;padding:12px 18px}
.limits h2{margin-top:4px;color:var(--warn)}
details summary{cursor:pointer;color:var(--accent);font-weight:600}
footer{color:var(--muted);font-size:0.85rem;margin-top:32px}
@media (min-width:980px){.cards{grid-template-columns:1fr 1fr}}
"""


def rules_html():
    """The decision rule, with the thresholds read from model_v0_1_1/regime.py."""
    rows = [
        (1, f"w_wanted ≥ {R.W_SOLVED}", "solved-wanted", "a strong wanted signal: every method reaches the same f "
            "(E13, E19); public A", "D21/D19 default"),
        (2, f"spread_f &lt; {R.SPREAD_SPOT}", "spot", "energy concentrated in frequency (gap: A 0.38–0.47 vs "
            "B/C/D/H 0.88–0.99)", "D22: + tone, quiet-path starts"),
        (3, f"n_eff &lt; {R.N_EFF_DOMINANT}", "dominant", "a few sources hold the energy (designs with 5–32 strong "
            "sources vs public 653–1340)", "D22: + tone, quiet-path starts"),
        (4, f"φ_burst ≥ {R.MAJOR}", "pulsed", "a majority of the energy in bursts with L ≤ "
            f"{R.BURST_L:g}", "D21 default"),
        (5, f"φ_chirp ≥ {R.MAJOR}", "swept", f"a majority swept > {R.CHIRP_SWEEP} cycles/sample during the burst",
         "D21 default"),
        (6, f"≥ 2 of: φ_burst ≥ {R.MINOR}, φ_chirp ≥ {R.MINOR}, q_free ≥ {R.FREE_BIN}", "mixed",
         "two substantial traits at once", "D21 default"),
        (7, f"q_free ≥ {R.FREE_BIN}", "partial-band", f"≥ {R.FREE_BIN:.0%} of the 64 frequency bins below "
            f"{R.FREE_BIN:.0%} of the mean bin energy (free gaps)", "D21 default"),
        (8, "otherwise", "barrage", "everything else: every public B/C/D", "D21 default"),
    ]
    body = "".join(f"<tr{' class=d22' if 'D22' in path else ''}><td>{n}</td><td>{cond}</td><td><b>{lab}</b></td>"
                   f"<td>{why}</td><td>{path}</td></tr>" for n, cond, lab, why, path in rows)
    return (f'<div class="scroll"><table class="rules"><thead><tr><th>#</th><th>condition</th><th>label</th>'
            f'<th>meaning / provenance (§7.5–7.6)</th><th>solver path</th></tr></thead><tbody>{body}</tbody>'
            f'</table></div>')


def points_table(points):
    rows = "".join(
        f"<tr><td>{html.escape(d['name'])}</td><td>{d['N']}</td><td class='num'>{d['n_eff']:.1f}</td>"
        f"<td class='num'>{d['spread']:.3f}</td><td class='num'>{d['phi_burst']:.2f}</td>"
        f"<td class='num'>{d['phi_chirp']:.2f}</td><td class='num'>{d['q_free']:.3f}</td>"
        f"<td class='num'>{d['w_wanted']:.3g}</td><td>{d['label']}</td></tr>" for d in points)
    return (f'<details><summary>Table view of every point ({len(points)} instances)</summary><div class="scroll">'
            f'<table><thead><tr><th>instance</th><th>N</th><th>n_eff</th><th>spread_f</th><th>φ_burst</th>'
            f'<th>φ_chirp</th><th>q_free</th><th>w_wanted</th><th>label</th></tr></thead><tbody>{rows}</tbody>'
            f'</table></div></details>')


def main():
    t_start = time.perf_counter()
    # ---- the illustrated instances (built in full: they need A for the eigenvalues) ----
    cards, shown_pts, panel_log = [], [], []
    for spec in PANELS:
        t0 = time.perf_counter()
        if spec["key"] == "A_1":
            p = problem.load(os.path.join(PKG, "public", "A_1.npz"))
            spec["src"] = "problem.load('public/A_1.npz')"
            wanted = list(zip(np.asarray(p.s_freq, float), np.asarray(p.s_chirp, float)))
        else:
            p = make_type(spec["key"], N_SMALL, 0)
            spec["src"] = f"make_type('{spec['key']}', {N_SMALL}, 0)"
            wanted = None
        ft = input_features(p)
        label = input_label(ft)
        rule = fired_rule(ft)
        assert RULE_LABEL[rule] == label, (spec["key"], rule, label)
        tf = tf_svg(tf_map(p), p.N, wanted)
        w = np.linalg.eigvalsh(p.A)
        eig = eig_svg(w)
        cards.append(panel_html(spec, p, ft, label, rule, tf, eig))
        shown_pts.append(dict(name=f"{spec['key']} shown (N = {p.N})", type=spec["key"], group="shown", N=p.N,
                              n_eff=ft["n_eff"], spread=ft["spread_f"], label=label, **{
                                  k: ft[k] for k in ("phi_burst", "phi_chirp", "q_free", "w_wanted")}))
        panel_log.append(f"{spec['key']:4s} N={p.N:4d} K={p.K:5d} label={label:13s} rule={rule} "
                         f"lmax={eig[1]:.4g} near0={eig[2]:.3f} n_neg={eig[3]} ({time.perf_counter() - t0:.2f} s)")
        print(panel_log[-1], flush=True)
        del p
    # ---- the scatter: public (from .npz) and generated at N_SCATTER (features only) ----
    pts = []
    for s in "ABCD":
        for i in (1, 2, 3):
            name = f"{s}_{i}"
            p = public_params(name)
            ft = input_features(p)
            pts.append(dict(name=name, type=s, group="public", N=p.N, n_eff=ft["n_eff"], spread=ft["spread_f"],
                            label=input_label(ft), **{k: ft[k] for k in ("phi_burst", "phi_chirp", "q_free",
                                                                         "w_wanted")}))
    t0 = time.perf_counter()
    for t in TYPES:
        for k in K_SCATTER:
            p = light_type(t, N_SCATTER, k)
            ft = input_features(p)
            pts.append(dict(name=f"{t} {TYPE_NAME[t]} k{k}", type=t, group="gen", N=p.N, n_eff=ft["n_eff"],
                            spread=ft["spread_f"], label=input_label(ft),
                            **{k2: ft[k2] for k2 in ("phi_burst", "phi_chirp", "q_free", "w_wanted")}))
    print(f"scatter features: {len(pts)} instances ({time.perf_counter() - t0:.1f} s for the generated ones)",
          flush=True)
    all_pts = pts + shown_pts
    for d in pts:
        print(f"  {d['name']:22s} N={d['N']:4d} n_eff={d['n_eff']:8.1f} spread={d['spread']:.3f} {d['label']}")

    def rng_of(sel, key):
        v = [d[key] for d in pts if sel(d)]
        return min(v), max(v)

    pub_bcd = rng_of(lambda d: d["group"] == "public" and d["type"] in "BCD", "n_eff")
    pub_a = rng_of(lambda d: d["group"] == "public" and d["type"] == "A", "spread")
    mism = [d["name"] + " → " + d["label"] for d in pts if d["group"] == "gen" and d["label"] != TYPE_NAME[d["type"]]]
    gen_note = ("Every generated instance gets its intended label" if not mism else
                "Every generated instance gets its intended label except " + ", ".join(mism)
                + " (labeled spot because spread_f &lt; 0.6 comes before n_eff in the rule order; E22's T6 k2 is "
                  "the same case)")
    runtime = time.perf_counter() - t_start
    try:
        from machine import machine_tag
        mtag = machine_tag()
    except Exception:                                    # noqa: BLE001 - the tag is informational only
        mtag = "unknown"

    toc = "".join(f'<li><a href="#{s["key"]}">{s["title"].split(" (")[0]}</a></li>' for s in PANELS)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interference Input Types</title>
<meta name="description" content="Illustrated explainer of the input types of the radar waveform-design project: \
time-frequency maps, eigenvalue spectra, features, labels and the decision rule.">
<style>{CSS}</style></head><body><main>
<h1>Interference input types, illustrated</h1>
<p class="sub">How the solver tells the kinds of interference apart, and what each one does to the problem.
Source of the method: <code>work_process.md</code> §7, <code>NOTES.md</code> “Input types”, E21a, E21b, E22.
Generated by <code>code/experiments/make_input_types_doc.py</code>.</p>

<div class="box">
<p><b>The problem.</b> The pulse x has N complex samples of modulus 1. We minimize
f(x) = xᴴAx / N, where A is the <b>interference energy the pulse must avoid</b>:</p>
<p class="eq">A = Σ_i c_i c_iᴴ − Σ_j s_j s_jᴴ<br>c_i[n] = a_i · exp(−((n − τ_i)/L_i)²/2) · exp(2πi (f_i n + β_i n²/2))</p>
<p>Each interference source c_i is a <b>burst in time and frequency</b>: centred at sample τ_i, lasting about
L_i samples, at frequency f_i (cycles/sample, in [−0.5, 0.5)), drifting with chirp rate β_i (instantaneous
frequency f_i + β_i n), with amplitude a_i. The s_j are wanted chirps (the echo we want to match); they lower f.
The public B/C/D have K = 2N sources (B: N = 2048, K = 4096).</p>
<p><b>How the solver knows the type.</b> It measures the source parameters <code>param.freq, tau, width, chirp,
amp</code> (documented input data; A is built from exactly these) in one O(K) pass, 0.1–0.3 ms per solve, and
never reads the type label <code>param.kind</code> (forbidden; meaningless for the 4 mixed hidden instances).
Each source gets the energy e_i = a_i² · min(L_i, N); the features below are shares and spreads of that energy.</p>
</div>

<h2>The types, one panel each</h2>
<p>Left: where the interference energy sits in time (x) and frequency (y), drawn from the source parameters of the
instance (64 × 64 cells, colour = log energy relative to the brightest cell of that panel). Right: the sorted
eigenvalues of the same instance's A (<code>numpy.linalg.eigvalsh</code>, small-N versions: N = {N_SMALL} for the
generated types, N = 64 for A_1). Below: the features and the label measured on that same instance; the feature
that decided the label is highlighted. Difficulty and path lines quote the N = 2048 results of E21a/E21b/E22.</p>
{ramp_svg()}
<ul class="toc">{toc}<li><a href="#rule">Decision rule</a></li><li><a href="#plane">Feature plane</a></li>
<li><a href="#limits">Limits</a></li></ul>
<div class="cards">{''.join(cards)}</div>

<h2 id="rule">The decision rule (<code>input_label</code>), first match wins</h2>
<p>Rules 1–3 come first because their mechanism dominates whatever else the interference contains: a strong
wanted signal makes every method tie (rule 1), and a few strong sources make A ill-conditioned and the instance
iteration-limited (rules 2–3). Only the labels spot and dominant change the solver (D22, highlighted). Thresholds
are read from <code>model_v0_1_1/regime.py</code>.</p>
{rules_html()}

<h2 id="plane">Where the instances fall: the (n_eff, spread_f) plane</h2>
<p>The two D22 thresholds, n_eff = {R.N_EFF_DOMINANT} and spread_f = {R.SPREAD_SPOT}. The public B/C/D sit far
from both (n_eff {pub_bcd[0]:.0f}–{pub_bcd[1]:.0f}, spread_f 0.99); the public A has concentrated interference
(spread_f {pub_a[0]:.2f}–{pub_a[1]:.2f}) but is labeled solved-wanted first, by rule 1. All points are computed
from source parameters here (public: the .npz; generated: N = {N_SCATTER}, k = 0–4, A never built; the panel
instances at their own N are the hollow rings: n_eff grows with K = 2N, so the N = 512 versions sit further left).
{gen_note}. Hover a point for its values.</p>
<div class="card"><div class="legend"><span><svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5" class="pt-public"/></svg>public instances (12)</span><span><svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5" class="pt-gen"/></svg>generated T1–T7, N = {N_SCATTER}, k = 0–4</span><span><svg viewBox="0 0 16 16"><circle cx="8" cy="8" r="5.5" class="pt-shown"/></svg>the instances shown in the panels (N = 512; A_1 at 64)</span></div><div class="scroll">{scatter_svg(all_pts)}</div></div>
{points_table(all_pts)}

<section class="limits" id="limits">
<h2>Limits (§7.9)</h2>
<ul>
<li><b>Thresholds not tuned yet.</b> They were fixed in code before E21a ran; only W_SOLVED comes from experiments,
the others are definitions or sit in the gaps between our measured instances. Behaviour near the thresholds is
untested (E22's T6 k2, labeled spot at spread 0.52, gained only +0.82% / −1.93%). <b>TODO: E23</b>, threshold
sensitivity / tuning.</li>
<li><b>The types are our generator's</b> (<code>experiments/regime_instances.py</code>). The generator was designed
with the thresholds in mind, so “every generated instance gets its intended label” shows consistency, not
validation.</li>
<li><b>The hidden generator is unknown.</b> D22 only changes the score if some hidden instances have dominant or
concentrated interference; on the 12 public instances it never fires (labels barrage / solved-wanted).</li>
<li><b>About these pictures.</b> The eigenvalue plots use small-N versions (N = {N_SMALL}, A_1 at 64), so λ_max is
smaller than at N = 2048 (E21a: B 14, T3 583, T6 702) and n_eff is smaller because K = 2N. The time-frequency map
is an approximation (Gaussian window in time, window bandwidth 1/(2√2 π L) in frequency, no cross terms), and it
places each source at its instantaneous frequency f_i + β_i n; the feature spread_f histograms f_i itself, which is
the same thing for tones and differs for chirps.</li>
</ul>
</section>
<footer>Generated in {runtime:.1f} s by <code>code/experiments/make_input_types_doc.py</code> (machine:
{html.escape(mtag)}). Self-contained: inline SVG and CSS, no scripts, no external files.</footer>
</main></body></html>
"""
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(page)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB) in {runtime:.1f} s", flush=True)


if __name__ == "__main__":
    main()

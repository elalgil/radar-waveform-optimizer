# Slide texts, in order (exec'd by build_slides.py after its helpers). Edit here, then rebuild.
# The deck is read by the graders to follow our working process (work_process.md, NOTES.md), not presented to a class.
DOC = ROOT + "/docs/input_types_illustrated.html"
_doc = open(DOC).read()
_svgs = [m.group(0) for m in re.finditer(r"<svg.*?</svg>", _doc, re.S)]
# order in the document: barrage(1,2) partial(3,4) spot(5,6) pulsed(7,8) swept(9,10) dominant(11,12) mixed(13,14) A(15,16); plane 20
FIG = {"barrage": _svgs[1], "partial": _svgs[3], "spot": _svgs[5], "pulsed": _svgs[7], "swept": _svgs[9],
       "dominant": _svgs[11], "mixed": _svgs[13], "plane": _svgs[20]}
_st = re.search(r"<style>(.*?)</style>", _doc, re.S).group(1)
_vars = re.search(r":root\{color-scheme:light;(.*?)\}", _st, re.S).group(1)
_rules = re.search(r"(svg text\{.*?\.pt-shown\{[^}]*\})", _st, re.S).group(1)
_rules = _rules.replace("svg.fig{width:100%;height:auto;display:block;max-width:420px}", "")
_rules = _rules.replace("svg.fig.wide{max-width:none;min-width:640px}", "")
_scoped = []
for rule in re.findall(r"([^{}]+)\{([^}]*)\}", _rules):
    sel, body = rule
    sels = ",".join(".tdoc " + s.strip() for s in sel.split(",") if s.strip())
    _scoped.append(f"{sels}{{{body}}}")
DOC_CSS = ".tdoc{" + _vars + "}" + "".join(_scoped) + \
    ".tdoc svg.fig{display:block;width:100%;height:auto}.tdoc svg text{font-family:var(--body)}"


L_SS = "https://arxiv.org/abs/1303.0152"
L_DM = "https://doi.org/10.1109/TSP.2008.929657"
L_BO = "https://arxiv.org/abs/1506.00575"
L_BMZ = "https://doi.org/10.1137/S1052623400382467"
L_AU = "https://doi.org/10.1109/TAES.2014.120731"
L_WJ = "https://en.wikipedia.org/wiki/Radar_jamming_and_deception"


def fn(*items):
    """Footnotes: items are (number, citation, quote or None, url)."""
    out = []
    for n, cite, quote, url in items:
        q = f' “{quote}”' if quote else ""
        out.append(f'<span class="fnote"><sup>{n}</sup> {cite}.{q} <a href="{url}">{url.split("//")[1]}</a></span>')
    return "".join(out)


R_SS = (None, "Soltanalian &amp; Stoica, <i>Designing unimodular codes via quadratic optimization is not always hard</i>, "
        "IEEE TSP 2014", "The NP-hard problem of optimizing a quadratic form over the unimodular vector set arises in radar "
        "code design scenarios", L_SS)
R_DM = (None, "De Maio, De Nicola, Huang, Zhang, Farina, <i>Code design to optimize radar detection performance under "
        "accuracy and similarity constraints</i>, IEEE TSP 2008", None, L_DM)
R_BO = (None, "Boumal, <i>A Riemannian low-rank method for optimization over semidefinite matrices with block-diagonal "
        "constraints</i>, 2015", "we characterize when second-order critical points of the smooth problem reveal KKT "
        "points of the semidefinite problem.", L_BO)
R_BMZ = (None, "Burer, Monteiro, Zhang, <i>Rank-two relaxation heuristics for MAX-CUT and other binary quadratic "
         "programs</i>, SIAM J. Optim. 2002", None, L_BMZ)
R_AU = (None, "Aubry, De Maio, Piezzo, Farina, <i>Radar waveform design in a spectrally crowded environment via nonconvex "
        "quadratic optimization</i>, IEEE TAES 2014", None, L_AU)
R_WJ = (None, "<i>Radar jamming and deception</i>, Wikipedia", "Spot jamming or spot noise occurs when a jammer focuses all "
        "of its power on a single frequency.", L_WJ)


def refs_(*pairs):
    return fn(*[(n, r[1], r[2], r[3]) for n, r in pairs])


def bars_signed(groups, series, w, h, title, vmin, vmax, ticks, fmt="{:+.1f}%"):
    """Grouped vertical bars that may be negative. groups: category names; series: (name, colour, values|None)."""
    l, r, t, b = 52, 10, 64, 34
    pw, ph = w - l - r, h - t - b
    Y = lambda v: t + ph * (vmax - v) / (vmax - vmin)
    o = [svg_open(w, h, title), f'<text class="ct" x="0" y="18">{E(title)}</text>']
    lx = 0
    for name, col, _ in series:
        o.append(f'<rect x="{lx}" y="32" width="14" height="14" rx="3" fill="{col}"/>'
                 f'<text class="lab" x="{lx + 20}" y="44">{E(name)}</text>')
        lx += 34 + 7.6 * len(name)
    for v in ticks:
        o.append(f'<line class="grid" x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tick" x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt.format(v) if v else "0"}</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{w - r}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" style="stroke:#55656f;stroke-width:1.5"/>')
    cw = pw / len(groups)
    ns = len(series)
    bw = min(cw * 0.8 / ns, 52)
    for i, g in enumerate(groups):
        x0 = l + i * cw + (cw - bw * ns - 3 * (ns - 1)) / 2
        o.append(f'<text class="lab" x="{l + i * cw + cw / 2:.1f}" y="{h - 10}" text-anchor="middle">{E(g)}</text>')
        for k, (name, col, vals) in enumerate(series):
            v = vals[i]
            x = x0 + k * (bw + 3)
            if v is None:
                o.append(f'<text class="tick" x="{x + bw / 2:.1f}" y="{Y(0) - 6:.1f}" text-anchor="middle">n/a</text>')
                continue
            y1, y2 = sorted((Y(0), Y(v)))
            o.append(f'<rect x="{x:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(y2 - y1, 1.5):.1f}" rx="3" fill="{col}">'
                     f'<title>{E(name)}, {E(g)}: {fmt.format(v)}</title></rect>')
            ty = y1 - 6 if v >= 0 else y2 + 15
            o.append(f'<text class="val" x="{x + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle">{fmt.format(v)}</text>')
    o.append("</svg>")
    return "".join(o)


# 1 title ----------------------------------------------------------------
radar = ('<svg class="radar" viewBox="0 0 520 520" aria-hidden="true">'
         + "".join(f'<circle cx="260" cy="260" r="{r}" />' for r in (62, 124, 186, 248))
         + '<line x1="12" y1="260" x2="508" y2="260"/><line x1="260" y1="12" x2="260" y2="508"/>'
           '<line class="sweep" x1="260" y1="260" x2="444" y2="94"/>'
           '<circle class="blip" cx="364" cy="186" r="8"/><circle class="blip" cx="124" cy="304" r="6"/>'
           '<circle class="blip" cx="290" cy="414" r="5"/><circle class="blip" cx="424" cy="354" r="4.5"/></svg>')
slide(f'''{radar}
<div class="titleblock">
  <p class="eyebrow">Optimization 67731 · Mid-semester project · Topic 2: radar</p>
  <h1 class="big">Hiding a radar pulse in a crowded band</h1>
  <p class="sub">How we built our solver: what we tried, what failed, and why the final combination looks the way it does</p>
  <p class="who">Group 18 · Elal Gilboa · Eythan Nezer · Leeron Mohaban</p>
  <p class="when">Summarizing interview, December 2026</p>
</div>''', dark=True,
      notes="Group 18: Elal Gilboa, Eythan Nezer, Leeron Mohaban.")

# 2 roadmap ---------------------------------------------------------------
tl = [("Slide 3", "Baselines → better starts", "GD beats power; a spectral start adds +17–53% to GD", "D3, D9, E2"),
      ("Slide 4", "Main algorithm: L-BFGS", "+17–48% over GD; adapts to the bad conditioning", "D14, E7"),
      ("Slide 5", "One combination for 5 s and 20 s", "spectral start (35%) + L-BFGS wins both runs", "D15, E8"),
      ("Slide 6", "New problem: local minima", "L-BFGS converges in ~1 s and leaves 6–12 s unused", "O6, E9, E9b"),
      ("Slide 7", "Escape: step, restart, rank-2", "restart wins with little time left, rank-2 with a lot", "E10–E16"),
      ("Slide 8", "Conditions on time left", "the time left picks restart, SDR multistart or relax_spec", "D17, D19, D21"),
      ("Slides 9–10", "Own instances, input types", "no overfitting to 12 public instances; dominant/spot switch",
       "E13, E21–E23, D22")]
nodes = "".join(f'''<div class="tl-node{' now' if k == len(tl) - 1 else ''}"><div class="tl-dot">{k + 1}</div>
<p class="tl-stage">{a}</p><h3>{b}</h3><p>{c}</p><p class="ref">{d}</p></div>''' for k, (a, b, c, d) in enumerate(tl))
slide(f'''<div class="timeline-h">{nodes}</div>
<div class="cols" style="flex:0 0 auto;gap:20px">
 <div class="card soft" style="flex:1.15"><p><b>How every step was decided.</b> Two solvers back to back on one machine and
 one thread; the decision rule written in work_process.md <i>before</i> the run; an A/A arm (the same code twice) to
 measure noise; and, from E12 on, synthetic held-out instances the rule must also pass on.</p></div>
 <div class="card soft" style="flex:1"><p><b>Why this order.</b> B, C and D never converge in 20 s, so we first made every
 matvec count (start, then solver). Once L-BFGS converged with time to spare, the question became <i>which basin</i>,
 and then <i>which instance</i> we are looking at.</p></div>
</div>''',
      title="Roadmap: how we got to the solver",
      kicker="Each step was kept only if it beat the previous default under a rule fixed in advance",
      notes="The deck follows work_process.md in order. Timing noise is ±10–30% on our machines, so single runs cannot "
            "separate solvers; that is why every decision has a pre-registered rule and an A/A control.")

# 3 baselines and improved baselines -------------------------------------
cats = [i[:3] for i in INST[3:]]
ch3 = grouped_vbar(cats, [("GD (baseline 1)", C_GD, [bench[i]["short"]["gd"]["f"] for i in INST[3:]]),
                          ("Power method (baseline 2)", C_POW, [bench[i]["short"]["power"]["f"] for i in INST[3:]])],
                   560, 300, "Baselines: final f after 5 s from x0 (lower is better)", "{:.3f}", 0.036,
                   [0, 0.01, 0.02, 0.03])
st_rows = [["Start", "f(start) B_1", "End to end with GD (E2, E2b, R1)", ""],
           ["Chirp x0 (given)", "0.995", "the baselines", ("ref", 'class="muted"')],
           ["Random phases", "≈ 1", "same as x0 after 5 s of GD", ("✗", 'class="bad"')],
           ["Spectral<br><span class='sub2'>phase of the bottom eigenvectors of A, by LOBPCG</span>", "0.21",
            "GD: +17–53% on all 18 B/C/D rows; also helps power", ("✓", 'class="good"')],
           ["SDR<br><span class='sub2'>rank-r Burer–Monteiro + Gaussian rounding (De Maio 2008<sup>2</sup>)</span>", "0.13",
            "beats x0 on most rows, loses to spectral on all: the relaxation eats the time", ("✗", 'class="bad"')]]
slide(f'''<div class="cols">
<div class="col" style="flex:0.95">
  <div class="card formula"><div class="eq" style="font-size:24px">phase((λI − A)x) = phase(x − Ax / λ)</div>
  <p>The power method (PMLI, Soltanalian &amp; Stoica 2014<sup>1</sup>) is projected gradient with step 1/λ<sub>max</sub> ≈ 1/13,
  while the useful curvature is 0.01–1. GD with Armijo picks its own step and beats it on all 9 B/C/D instances.</p></div>
  <div class="chart">{ch3}</div>
</div>
<div class="col">
  <p class="tcap">Improved baselines: the same GD / power from better starting points (stage 1)</p>
  {table_html(st_rows, "tbl esc wrap")}
  <div class="card formula"><p><b>Finding:</b> on B, C, D nothing converges in 20 s (still 7–10× above λ<sub>min</sub>):
  the problem is <b>iteration-limited</b>. 5 s of GD from the spectral start beat 60 s from the chirp (R1). Type A is
  solved to a certified optimum by both baselines in milliseconds, so every group ties there (E4).</p></div>
</div></div>''',
      title="Baselines, and improved baselines with better starts",
      src=refs_((1, R_SS), (2, R_DM)),
      kicker="Both baselines reimplemented (complex64, a fair λmax); then the first lever: where to start",
      notes="Why the spectral start works: about 10% of the eigenvalues of A are below 0.01, a quiet subspace; the bottom "
            "eigenvectors live there and taking the phase projects onto the torus. A rough eigenvector is enough "
            "(20 LOBPCG iterations: f 0.225 vs 0.233 exact). SDR gives the lowest f(start), yet loses end to end: on D "
            "only 4–20 Burer–Monteiro iterations fit.")

# 4 main algorithm ---------------------------------------------------------
regret = [("GD from the chirp (baseline)", 68.5, 41.4), ("GD from spectral (stage 1)", 46.2, 17.6),
          ("Coordinate descent", 29.4, 10.5), ("CD, then L-BFGS", 11.9, 2.6), ("L-BFGS (chosen)", 2.4, 0.9)]


def regret_chart(w=600, h=360):
    l, r, t, b = 215, 50, 62, 10
    pw, ph = w - l - r, h - t - b
    vmax = 75
    bh = ph / len(regret)
    o = [svg_open(w, h, "regret"), '<text class="ct" x="0" y="18">Mean regret: % above the best combination (E8)</text>',
         '<rect x="0" y="32" width="14" height="14" rx="3" fill="var(--s-ours-1)"/><text class="lab" x="20" y="44">5 s run</text>',
         '<rect x="104" y="32" width="14" height="14" rx="3" fill="var(--s-ours-2)"/><text class="lab" x="124" y="44">20 s run</text>']
    for i, (name, a, b2) in enumerate(regret):
        y = t + i * bh + bh * 0.12
        hh = bh * 0.34
        o.append(f'<text class="lab" x="{l - 10}" y="{y + hh + 5:.1f}" text-anchor="end">{E(name)}</text>')
        for j, (v, col) in enumerate(((a, "var(--s-ours-1)"), (b2, "var(--s-ours-2)"))):
            yy = y + j * (hh + 2)
            bw = max(pw * v / vmax, 2)
            o.append(f'<rect x="{l}" y="{yy:.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="3" fill="{col}">'
                     f'<title>{E(name)}: {v}%</title></rect>'
                     f'<text class="val" x="{l + bw + 6:.1f}" y="{yy + hh - 3:.1f}">{v}%</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{l}" y1="{t}" y2="{t + ph}"/></svg>')
    return "".join(o)


solvers = [("GD + Armijo", "one step size for every direction: slow when curvature spans 0.01–13", "baseline"),
           ("Power method / MM", "majorizer λ<sub>max</sub>·I: always monotone, but steps far too short", "baseline"),
           ("Gershgorin MM", "diagonal majorizer D ⪰ A; D/λ<sub>max</sub> ≈ 4–6 on B/C, so 5× shorter steps "
                             "than power (0.060 on B_1 in 2 s)", "V3 ✗"),
           ("Coordinate descent", "exact minimum per phase; one sweep costs 9–13 ms in Python vs 2.9 ms per matvec",
            "E7 ✗"),
           ("L-BFGS on the phases θ", "∇f = (2/N)·Im(x̄ ⊙ Ax), memory 10; learns the curvature from the last gradients. "
                                      "Memory 20–80 did not help", "E7, E17 ✓"),
           ("Arithmetic", "complex64 matvecs ~2× faster; when float32 stalls, finish in complex128 (−1.35% / −0.82%)",
            "D11, E9, E10 ✓")]
li = "".join(f'<li><div><b>{a}</b> <span class="ref2">{c}</span><br>{b}</div></li>' for a, b, c in solvers)
slide(f'''<div class="cols"><div class="col" style="flex:1.05"><ul class="plain">{li}</ul></div>
<div class="col chart">{regret_chart()}
<p class="small"><b>Why L-BFGS:</b> A is badly conditioned (λ<sub>max</sub> ≈ 13 against useful curvatures of
0.01–1), so a method that estimates curvature wins, most where iterations are scarcest: D_1 in 5 s, +47% over stage 1
(E7). Model v0.1 (D13, D14).</p></div></div>''',
      title="Choosing the main algorithm: L-BFGS on the phases",
      kicker="Five local solvers tried from the same start, back to back; L-BFGS wins both run lengths",
      notes="Gradient checked against finite differences (V1: 1e-9 in complex128). Coordinate descent would be "
            "competitive in compiled code; in Python the per-coordinate loop dominates.")

# 5 combination for 5 s and 20 s ------------------------------------------
e8 = [["Start + main algorithm (start share 0.35)", "5 s regret", "20 s regret"],
      ["Spectral + L-BFGS", ("2.4%", 'class="gain"'), ("0.9%", 'class="gain"')],
      ["Portfolio (all starts) + L-BFGS", "4.0%", "2.5%"],
      ["Quiet path + L-BFGS", "3.7%", "9.1%"],
      ["Chirp + L-BFGS", "4.7%", "8.4%"],
      ["Quiet tone + L-BFGS", "5.6%", "12.3%"],
      ["Spectral + CD, then L-BFGS", "11.9%", "2.6%"]]
e6 = [["Start share", "0.15", "0.25", "0.35", "0.5", "0.65"],
      ["C_1, 5 s", "0.0174", "0.0152", ("0.0141", 'class="gain"'), "0.0149", "0.0162"],
      ["D_1, 5 s", "0.0253", "0.0227", ("0.0215", 'class="gain"'), "0.0220", "0.0227"]]
slide(f'''<div class="cols">
<div class="col"><p class="tcap">Which start goes with L-BFGS? (E8, regret vs the best of 16)</p>{table_html(e8, "tbl esc")}
<p class="small">The same combination wins both runs (cross-regret 0), so the start and the main algorithm do
<b>not</b> branch on max_time (D15). From the chirp, tone or path, L-BFGS stops early in the 20 s run.</p></div>
<div class="col"><p class="tcap">How much of the budget for the start? (E6, spectral + GD)</p>{table_html(e6, "tbl esc")}
<div class="card formula"><p><b>0.35 of the budget</b>: less starves the start, more starves the descent (D12). The start
itself stops improving after ~1 s (E25), which matters for the 20 s run.</p></div>
<div class="card soft"><p><b>So what differs between 5 s and 20 s?</b> Not the algorithm, but the <b>time left after
L-BFGS converges</b>: about 0–3 s in the 5 s run, 6–12 s in the 20 s run (slide 6). That is where the two runs
diverge (D16).</p></div></div></div>''',
      title="One combination for both runs: spectral start + L-BFGS",
      kicker="16 combinations of start × algorithm × start budget, in the 5 s and the 20 s run",
      notes="Regret = % above the best combination of each instance and run, averaged over B_1, C_1, D_1. The 0.35 "
            "share was re-tuned after the LOBPCG time fix (D10); 0.3 vs 0.35 is within noise. E25 showed a cap of ~2 s "
            "on the start only pays together with a stage that uses the freed time.")

# 6 the new problem: local minima -----------------------------------------
ch6 = stacked_hbar(["B/C, 5 s", "D, 5 s", "B/C, 20 s", "D, 20 s"],
                   [("Spectral start", "var(--s-ours-1)", [1.3, 1.3, 5.1, 5.1]),
                    ("L-BFGS until it stops", "var(--s-ours)", [0.7, 3.2, 1.0, 6.6]),
                    ("Unused", "#c9d2d8", [2.5, 0.0, 11.9, 6.3])],
                   600, 300, "Where the time went with spectral + L-BFGS alone (s)", [0, 3, 6, 9, 12, 15, 18])
diag = [("Why it stops: float32", "complex64 L-BFGS stops when f no longer changes in float32; a complex128 "
                                  "continuation gains 0–1% and stops too (E9)"),
        ("A real local minimum", "the θ-Hessian at the stop point is positive definite: flat, not a saddle (E9b)"),
        ("Provably not global", "λ<sub>min</sub>(A − Diag(y)) ≈ −0.05: the dual certificate<sup>1</sup> fails (V4)"),
        ("Other basins are better", "different seeds end up to 2.4% apart, 8% on C; f(start) does not predict "
                                    "the final f (E9, E25)")]
dl = "".join(f'<li>{num(k + 1, "dark")}<div><b>{a}</b><br>{b}</div></li>' for k, (a, b) in enumerate(diag))
slide(f'''<div class="cols"><div class="col chart">{ch6}
<div class="card soft"><p><b>Open issue O6:</b> on N = 2048, every L-BFGS variant returned after 4–13 s of an 18 s
budget. The faster the machine, the more time is left.</p></div></div>
<div class="col"><ol class="steps">{dl}</ol>
<div class="banner">So the leftover time should buy a <b>different basin</b>, not more descent in this one.</div></div></div>''',
      title="The new problem: L-BFGS converges, and gets stuck",
      src=refs_((1, R_BO)),
      kicker="Once L-BFGS was the main algorithm, the long run had seconds left over and a local minimum to leave",
      notes="Certificate: if A − Diag(y) ⪰ 0 at a stationary x, x is globally optimal (it is on type A, E4). On B/C/D "
            "it has hundreds of negative eigenvalues spread over the whole pulse.")

# 7 escaping: step, restart, rank-2 --------------------------------------
ch7 = bars_signed(["3 s left", "6 s left", "10 s left"],
                  [("Random step", C_GD, [-1.58, -1.78, -1.76]),
                   ("Rank-2, random start", C_S1, [-0.48, 2.22, 3.70]),
                   ("Rank-2, warm start", C_OURS, [1.59, 2.45, None])],
                  560, 370, "Gain over restarting L-BFGS from other starts, by time left", -3, 4.5,
                  [-2, 0, 2, 4])
esc = [["What we tried", "Idea", "Result", ""],
       ["Random step", "kick x·e<sup>iσξ</sup>, re-run L-BFGS", "σ ≤ 0.3 rad falls back into the same minimum; σ = 1 "
        "loses to restart", ("✗", 'class="bad"')],
       ["Restart", "L-BFGS from the runner-up spectral, tone and path starts", "−2.1% (5 s), −3.4% (20 s), 9/9 "
        "instances (E10)", ("✓", 'class="good"')],
       ["Rank-2 lift", "step along the certificate's escape direction (Boumal 2015<sup>1</sup>)", "0.00% (E11); converged "
        "+4–21% but ~40 s (E11b)", ("✗", 'class="bad"')],
       ["Window search", "re-solve a window, rest fixed", "0 of 9: x* is optimal on every window ≤ N/4 (E15)",
        ("✗", 'class="bad"')],
       ["Rank-2 projection", "relax to rank 2 (Burer, Monteiro, Zhang<sup>2</sup>), round, polish; warm-started from spectral candidates",
        "costs seconds per round; wins once ≥ 3 s are left (E12, E16)", ("✓", 'class="good"')]]
slide(f'''<div class="cols"><div class="col" style="flex:1.1">{table_html(esc, "tbl esc")}
<div class="card formula"><p><b>Finding:</b> restart is very effective in most cases and cheap. Rank-2 projection costs
a lot, but beats restart when enough time is left; random steps never pay. <b>The best escape depends on the time left.</b></p></div></div>
<div class="col chart">{ch7}<p class="small">Paired duels from the same frozen stuck points, 9 public + 8 synthetic
instances, rule fixed before the run (E12, E16). Warm-started relax_spec was not run at 10 s; at 6 s it beat the random
start by +0.87%.</p></div></div>''',
      title="Escaping local minima: step, restart or rank-2",
      src=refs_((1, R_BO), (2, R_BMZ)),
      kicker="Same stuck point, same remaining time: which use of the time finds a better basin?",
      notes="E11's 0.00% was an implementation failure (unconverged rank-2 descent, polishing only the best rounding), "
            "found in E11b. The relaxation is so loose that a rank-2 point that really descends is far from x*: it acts "
            "as a good restart from a relaxed point, which is why the random start works as well as the lift (E12).")

# 8 inside one run: decisions on a timeline ---------------------------------
PH = {"read": ("Read input", "#9aa7b1"), "start": ("Spectral start", "var(--s-ours-1)"),
      "lbfgs": ("L-BFGS", "var(--s-ours)"), "restart": ("Restarts", "var(--s-stage1)"),
      "relax": ("relax_spec (rank-2)", "var(--s-ours-2)"), "sdr": ("Restarts + SDR multistart", "var(--s-power)")}
# (label, sub, [(phase, t0, t1)], decision time or None, decision text, deadline)
ROWS = [("A · N = 64", "both runs", [("start", 0, 0.05), ("lbfgs", 0.05, 0.12), ("sdr", 0.12, 4.5)], 0.12,
         "≥ 100 solves fit", 4.5),
        ("B, C · N = 2048", "5 s run", [("start", 0, 1.3), ("lbfgs", 1.3, 2.0), ("restart", 2.0, 4.5)], 2.0,
         "~2.5 s left → < 3 s", 4.5),
        ("D · N = 4096", "5 s run", [("start", 0, 1.3), ("lbfgs", 1.3, 4.5)], None, "no time left", 4.5),
        ("B, C · N = 2048", "20 s run", [("start", 0, 5.1), ("lbfgs", 5.1, 6.1), ("relax", 6.1, 18)], 6.1,
         "~12 s left → ≥ 3 s", 18),
        ("D · N = 4096", "20 s run", [("start", 0, 5.1), ("lbfgs", 5.1, 11.7), ("relax", 11.7, 18)], 11.7,
         "~6 s left → ≥ 3 s", 18)]


def run_timeline(w=1168, h=420):
    l, r, t, b = 150, 20, 70, 40
    pw = w - l - r
    X = lambda s: l + pw * s / 18.0
    rh = (h - t - b) / len(ROWS)
    o = [svg_open(w, h, "decisions on a timeline")]
    lx = l
    for key in ("start", "lbfgs", "restart", "relax", "sdr"):
        name, col = PH[key]
        o.append(f'<rect x="{lx}" y="4" width="16" height="16" rx="3" fill="{col}"/>'
                 f'<text class="lab" x="{lx + 22}" y="17">{E(name)}</text>')
        lx += 46 + 7.6 * len(name)
    o.append(f'<text class="lab" x="{lx + 10}" y="17">◆ decision point</text>')
    for s in range(0, 19, 3):
        o.append(f'<line class="grid" x1="{X(s):.1f}" x2="{X(s):.1f}" y1="{t - 14}" y2="{h - b}"/>'
                 f'<text class="tick" x="{X(s):.1f}" y="{h - b + 18}" text-anchor="middle">{s} s</text>')
    for dl, txt in ((4.5, "5 s run returns (0.9·5)"), (18, "20 s run returns")):
        o.append(f'<line x1="{X(dl):.1f}" x2="{X(dl):.1f}" y1="{t - 22}" y2="{h - b}" stroke="#b4472a" '
                 f'stroke-width="2" stroke-dasharray="6 4"/><text class="tick" x="{X(dl) - 4:.1f}" y="{t - 28}" '
                 f'text-anchor="{"middle" if dl < 10 else "end"}" style="fill:#b4472a;font-weight:600">{txt}</text>')
    o.append(f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{t - 22}" y2="{h - b}" stroke="var(--navy)" stroke-width="2.5"/>'
             f'<text class="tick" x="{X(0) + 4:.1f}" y="{t - 28}" style="fill:var(--navy);font-weight:700">t = 0</text>')
    for i, (lab, sub, segs, dt, dtxt, dl) in enumerate(ROWS):
        y = t + i * rh + rh * 0.22
        hh = rh * 0.56
        o.append(f'<text class="lab" x="{l - 12}" y="{y + hh / 2 - 1:.1f}" text-anchor="end" style="font-weight:700">{E(lab)}</text>'
                 f'<text class="tick" x="{l - 12}" y="{y + hh / 2 + 15:.1f}" text-anchor="end">{E(sub)}</text>')
        for ph, a, bb in segs:
            name, col = PH[ph]
            x1, x2 = X(a), X(bb)
            o.append(f'<rect x="{x1:.1f}" y="{y:.1f}" width="{max(x2 - x1 - 2, 2):.1f}" height="{hh:.1f}" rx="4" '
                     f'fill="{col}"><title>{E(lab)} {E(sub)}: {E(name)} {a:g}–{bb:g} s</title></rect>')
            if x2 - x1 > 120 and ph in ("restart", "relax", "sdr"):
                o.append(f'<text class="inbar" x="{(x1 + x2) / 2:.1f}" y="{y + hh / 2 + 5:.1f}" '
                         f'text-anchor="middle">{E(name)}</text>')
        if dt is not None:
            cx, cy = X(dt), y + hh / 2
            o.append(f'<path d="M{cx:.1f},{cy - 11:.1f} L{cx + 11:.1f},{cy:.1f} L{cx:.1f},{cy + 11:.1f} '
                     f'L{cx - 11:.1f},{cy:.1f} Z" fill="#fff" stroke="var(--navy)" stroke-width="2.5"/>')
            o.append(f'<text class="tick" x="{cx + 14:.1f}" y="{y - 5:.1f}" style="fill:var(--navy);font-weight:600">'
                     f'{E(dtxt)}</text>')
        else:
            o.append(f'<text class="tick" x="{X(dl) + 8:.1f}" y="{y + hh / 2 + 5:.1f}" style="fill:var(--navy);'
                     f'font-weight:600">{E(dtxt)}</text>')
    o.append("</svg>")
    return "".join(o)


slide(f'''<div class="cols" style="flex:0 0 auto;gap:16px">
 <div class="card formula" style="flex:1"><p><b>At t = 0 the size is known.</b> N, K, J and the source parameters come
 with the instance: the input type is read in 0.1 ms and the start gets 35% of the budget.</p></div>
 <div class="card soft" style="flex:1.25"><p><b>◆ When L-BFGS converges</b>, the solver measures how long that solve took
 and the time left until 0.9·max_time: ≥ 100 more solves fit → SDR multistart; ≥ 3 s left → relax_spec; otherwise
 restarts; nothing left → return.</p></div></div>
<div class="chart">{run_timeline()}</div>''',
      title="Inside one run: what is decided, and when",
      kicker="Typical public instances drawn to scale; the same code makes every row, only the clock differs",
      notes="Timings are typical (E25, E21a), and they move with the machine: on a slower grading CPU the diamond moves "
            "right and a 20 s B/C run may fall into the restart branch. Evidence for each branch: SDR multistart E13/E14 "
            "(D19), relax_spec E16/E18b (+4.7% where it acts, D21), restarts E10 (D17).")

# 9 our own instances -----------------------------------------------------
sets = [["Set", "What", "Built for"],
        ["H1–H8", "new draws around public B/C/D; N = 3072; A + B; few strong interferers", "E12"],
        ["AB, AC, BA, CD", "mixed types at N = 64, 2048, 4096", "E13"],
        ["H01–H12", "12 new mixes, N = 64–2048", "E14, E18"],
        ["F1–F6, G1–G2", "weak to strong wanted signals; N = 4096", "E19, E20"],
        ["T1–T7", "interference types from the literature (next slide)", "E21–E23"]]
lit = [["Type (literature)", "Model parameters"],
       ["Barrage / broadband", "thousands of similar sources over the band"],
       ["Partial-band (Aubry 2014<sup>1</sup>)", "full band except free gaps"],
       ["Spot jamming<sup>2</sup>", "a few strong tones in a narrow band"],
       ["Pulsed / hopping", "short bursts, L = 4–16"],
       ["Swept / LFM chirp", "large chirp rate β·L"],
       ["Dominant emitters", "a handful of strong sources"]]
slide(f'''<div class="cols">
<div class="col">
 <div class="card formula"><p><b>Why:</b> the grade comes from 24 hidden instances, 4 of them mixed types, but we had
 12 public ones and no mixed one. Anything tuned on the 12 can overfit. We generate instances with the package's own
 <code>problem.Instance</code> (the package is not modified).</p></div>
 {table_html(sets, "tbl esc")}
 <p class="small"><b>Rules:</b> the decision rule includes a synthetic-only part, written before the run; a set used for
 a decision counts as seen, and the next decision gets a fresh one.</p>
</div>
<div class="col">
 <p class="tcap">Interference types mapped from radar and RFI articles</p>{table_html(lit, "tbl esc")}
 <div class="card soft"><p><b>It changed decisions:</b> E12 (rank-2 needed 10 s, not 6 s, once synthetic data was
 included); E13/E14 (a 13–20% loss on small-N mixed instances, invisible on public data, fixed by SDR multistart);
 E21a (the default was 50–60% from the best on dominant inputs).</p></div>
</div></div>''',
      title="Our own instances, so we do not overfit the 12 public ones",
      src=refs_((1, R_AU), (2, R_WJ)),
      kicker="Held-out test sets for every decision since E12, and a map of interference types from the literature",
      notes="Held out means not tuned on, not independent of: the hidden generator is unknown. Instances with f ≈ 0 make "
            "relative gains meaningless, so gains use a floor: g = Δf / max(|f|, 1e-3).")

# 10 input types ----------------------------------------------------------
def fig(key, cap):
    return f'<figure class="tfig"><div class="tdoc">{FIG[key]}</div><figcaption>{cap}</figcaption></figure>'


best = [["Input type", "Default's gap to best (20 s)", "What works best"],
        [("Barrage (all public B/C/D)", 'class="hl"'), "3.9%", "default"],
        ["Partial-band", "6.8%", "default (no switch passed)"],
        ["Pulsed, swept, mixed", "1.1–2.6%", "default"],
        [("Spot", 'class="hl2"'), "2.4%", ("+ quiet-path starts: +2–5%", 'class="gain"')],
        [("Dominant", 'class="hl2"'), "50%", ("+ quiet-path starts: +4–40%", 'class="gain"')]]
slide(f'''<div class="cols" style="gap:22px">
<div class="col" style="flex:1.1;gap:6px">
 <div class="figrow">{fig("barrage", "<b>Barrage</b> (public) · λ<sub>max</sub> 12.7")}{fig("partial", "<b>Partial-band</b> · 7.8")}
 {fig("pulsed", "<b>Pulsed</b> · 8.1")}</div>
 <div class="figrow">{fig("swept", "<b>Swept</b> · 7.2")}{fig("spot", "<b>Spot</b> · λ<sub>max</sub> 148")}
 {fig("dominant", "<b>Dominant</b> · λ<sub>max</sub> 180")}</div>
</div>
<div class="col" style="gap:10px">
 <div class="card soft tight"><p class="ref">The mapping function (first thing the solver does)</p>
 <p>Uses only the source parameters in <code>param</code>, never the N×N matrix: spread of the energy over frequency
 and the effective number of sources. <b>0.1–0.3 ms</b> vs 7–55 s for an eigendecomposition.
 spread_f &lt; 0.6 → spot; n_eff &lt; 50 → dominant.</p></div>
 {table_html(best, "tbl esc")}
 <p class="small"><b>All public instances are one kind (barrage)</b>: the switch never fires on them, so results
 stay as before, while dominant/spot inputs gain +9.5% / +6.1% (5 s / 20 s, E22).</p>
</div></div>''',
      title="Input types: read the instance in 0.1 ms, pick the workflow",
      kicker="Energy of the interference over time (x) and frequency (y), one panel per type, with λmax of A",
      notes="Why dominant inputs need a different start: a few strong sources make A very ill-conditioned (λmax ≈ 600 at "
            "N = 2048 vs 14 for barrage), the run becomes iteration-limited, and the spectral start alone does not find "
            "a good basin. The quiet-path start (dynamic programming through the free time-frequency cells) routes the "
            "pulse around the strong tones directly. On broad inputs it is risky (single instances −38% / −49%, E23), so "
            "it stays gated by the label.")

# 11 final solver: 5 s and 20 s --------------------------------------------
stages = [("0", "Read the input", ["Input type from the source parameters (0.1–0.3 ms).",
                                   "Spot / dominant → add tone + quiet-path starts."]),
          ("1", "Spectral start", ["LOBPCG in timed chunks, 35% of the budget.",
                                   "Best of phase(v), mixes, x0."]),
          ("2", "L-BFGS on θ", ["complex64, then complex128 when float32 stalls."]),
          ("3", "Time left decides", ["≥ 100 solves fit → restarts + SDR multistart.", "≥ 3 s → relax_spec.",
                                      "Else → restarts."])]
stg = '<span class="arrow">→</span>'.join(
    f'<div class="stage{" last" if k == 3 else ""}"><div class="sh">{num(n, "dark" if k == 3 else "")}<h3>{h}</h3></div>'
    + "".join(f"<p>{x}</p>" for x in lines) + "</div>" for k, (n, h, lines) in enumerate(stages))
runs = [["Instance", "5 s run", "20 s run"],
        ["A, small N", "converges in ms → restarts + SDR multistart (A: certified optimum)", "the same, with more roundings"],
        ["B, C (N = 2048)", "start ~1.3 s, L-BFGS ~1 s, ~2 s left → restarts", "start ~5 s, L-BFGS ~1 s, ~12 s left → "
                                                                              "relax_spec rounds"],
        ["D (N = 4096)", "start + L-BFGS use the whole budget (iteration-limited)", "L-BFGS ~6–7 s, ~6 s left → "
                                                                                    "relax_spec rounds"],
        ["Dominant / spot", "+ tone and quiet-path starts in the portfolio", "+ tone and quiet-path starts"]]
slide(f'''<div class="pipe small-pipe">{stg}</div>
<p class="tcap">The chosen combination in practice: same code, the time left sends the runs down different branches</p>
{table_html(runs, "tbl esc runs")}
<div class="banner">Always: best point kept, return by 0.9·max_time, fall back to x0 on any error, never read param.kind.</div>''',
      title="Final solver: the best combination for 5 s and 20 s",
      kicker="Model v0.1.1 = D22 (input type) on D21 (relax_spec) on D19 (restarts + SDR multistart)",
      notes="If the interview asks which instance properties changed decisions: time per local solve (N and machine), "
            "the time left after L-BFGS, the strength of the wanted signals (strong → every method ties), and the "
            "dominance / spectral concentration of the interference.")

# 12 results ----------------------------------------------------------------
final = grader_log(RES + "submission_grader_check.log")       # packed submission, official grader, M4PRO
gains = {"short": [], "long": []}
rows = [[("Instance", 'rowspan="2"'), ("5 s run", 'colspan="4"'), ("20 s run", 'colspan="4"')],
        ["GD", "Power", "Ours", "Gain", "GD", "Power", "Ours", "Gain"]]
fmt = lambda v: f"{v:.5f}" if v > 0 else f"{v:.4f}"
for inst in INST:
    row = [inst[:3]]
    for run in ("short", "long"):
        g, p = bench[inst][run]["gd"]["f"], bench[inst][run]["power"]["f"]
        o = final[(inst, run)]["f"]
        best = min(g, p)
        if inst.startswith("A"):
            gain = ("tie", 'class="muted"')
        else:
            gv = (best - o) / best * 100
            gains[run].append(gv)
            gain = (f"{gv:.0f}%", 'class="gain"')
        row += [fmt(g), fmt(p), (fmt(o), 'class="ours"'), gain]
    rows.append(row)
ms, ml = sum(gains["short"]) / 9, sum(gains["long"]) / 9
ts = [final[(i, "short")]["time"] for i in INST]
tl = [final[(i, "long")]["time"] for i in INST]


def memt(t_):
    return max(v["mem"] for (i, r), v in final.items() if i.startswith(t_))


slide(f'''<div class="cols"><div class="col" style="flex:2.35">{table_html(rows, "tbl results", head_rows=2)}
<p class="small muted">Gain = decrease of f against the better baseline. Objective-against-time curves for this exact
build were not recorded (the grader logs only final values).</p></div>
<div class="col" style="gap:12px">
 <div class="tile wide"><div class="stat">{ms:.0f}% / {ml:.0f}%</div><p>mean gain on B, C, D in the 5 s / 20 s run;
 better than both baselines on all 9, in both runs</p></div>
 <div class="tile wide"><div class="stat">24 / 24</div><p>runs ok; returned in {min(ts):.2f}–{max(ts):.2f} s (limit 5 s)
 and {min(tl):.2f}–{max(tl):.2f} s (limit 20 s)</p></div>
 <div class="tile wide"><p class="tcap">Peak memory per type</p><p>A {memt("A")} MB · B, C {memt("B")} MB · D {memt("D")}
 MB. The D peak is loading the instance (A and C in complex128); our own extra is a complex64 copy of A.</p></div>
 <p class="small muted">Type A: every method reaches the certified optimum, so every group ties.</p>
</div></div>''',
      title="Results on the 12 public instances",
      kicker="The submitted solver.py under the official grader (M4 Pro, one thread); baselines v2 from bench.py on the M4",
      notes="Ours: code/results/submission_grader_check.log (packed zip, fresh radar_package, 2026-11-27, M4PRO). "
            "Baselines: bench.json (M4, 2026-11-20). Two Apple machines, not the same one, so read the gains as indicative; "
            "on the same laptop earlier versions already beat GD by 17–48% (E7).")

# 13 AI tools ---------------------------------------------------------------
uses = [("Research", "Literature search and reading: the course references, the low-rank SDP and escape literature, "
                     "the radar interference taxonomy. Derivations checked with it, e.g. the complex form of the "
                     "certificate. → docs/*.md"),
        ("Documentation", "The decision log and experiment log (work_process.md), the lab notebook (NOTES.md) and the "
                          "agent rules (AGENTS.md), so every session first reads what was already tried and decided."),
        ("Running experiments", "Experiment scripts with the decision rule written before the run, A/A controls, "
                                "machine tags and time checks; long benchmark runs on each member's machine."),
        ("Analyzing results", "Reports per instance and per input type, noise bounds, and finding what went wrong: "
                              "the E11 bug, machine standby in E8, the E18 noise trap.")]
cards = "".join(f'<div class="card soft use"><div class="sh">{num(k + 1)}<h3>{a}</h3></div><p>{b}</p></div>'
                for k, (a, b) in enumerate(uses))
slide(f'''<div class="grid2 uses">{cards}</div>
<div class="cols" style="flex:0 0 auto;gap:20px">
 <div class="card formula" style="flex:1.3"><p><b>Tool:</b> Claude Code with Claude Opus 5.5 (paid), used by all three of
 us. <b>What stayed ours:</b> every decision; the team chose each rule, read each result and approved each default
 change.</p></div>
 <div class="card soft" style="flex:1"><p><b>Each member</b> can explain every method and result; the logs record who
 ran what (work_process.md §6).</p></div></div>''',
      title="How we used AI",
      kicker="Extra slide (not counted in the 12)",
      notes="Elal Gilboa (elalgil): stage 1, models v0.1/v0.2/v0.1.1, E1–E8, E11/E11b, E12, E17–E23. Eythan Nezer (eytanezer): baselines and harness, "
            "E9, E10, E13–E16, submission packaging. Leeron Mohaban (leeronmohaban): E9b, E25, these slides.")

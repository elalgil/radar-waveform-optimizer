"""Build the interview deck (radar_slides.html) from the repo's result files. Reads data only; runs no solver.

    python3 final_presentation/build_slides.py            # -> final_presentation/radar_slides.html

Helpers, charts and page style live here; the slide texts are in slides_content.py."""
import html
import os
import json
import math
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # Midterm-Project/
RES = ROOT + "/code/results/"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "radar_slides.html")

bench = json.load(open(RES + "bench.json"))                   # baselines v2, M4
rep1 = json.load(open(RES + "bench_v01_rep1.json"))           # gd / stage 1 / v0.1 back to back, WIN-I5-120U


def grader_log(path):
    rows = {}
    for line in open(path):
        m = re.match(r"(\w_\d\.npz)\s+(short|long)\s+(\w+)\s+([\d.]+)\s+([-\d.e]+)\s+(?:\d+\s+)?(\d+)MB", line)
        if m:
            rows[(m.group(1), m.group(2))] = dict(time=float(m.group(4)), f=float(m.group(5)), mem=int(m.group(6)))
    return rows


ours = grader_log(RES + "v011_d22_grader_check.log")          # v0.1.1 default D22, WIN-I5-120U
gd_off = grader_log(RES + "official_gd.log")                   # G1, M4
INST = [f"{t}_{i}.npz" for t in "ABCD" for i in (1, 2, 3)]
E = html.escape

# entity colours (reference palette, slots 1-3 validated all-pairs; violet only appears with orange alone)
C_OURS, C_GD, C_S1, C_POW = "var(--s-ours)", "var(--s-gd)", "var(--s-stage1)", "var(--s-power)"


# ------------------------------------------------------------------ svg helpers
def svg_open(w, h, label):
    return f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{E(label)}">'


def line_chart(series, xmax, w=392, h=212, title=""):
    l, r, t, b = 46, 10, 30, 28
    pw, ph = w - l - r, h - t - b
    lo, hi = math.log10(0.008), math.log10(1.2)
    X = lambda v: l + pw * v / xmax
    Y = lambda v: t + ph * (1 - (math.log10(v) - lo) / (hi - lo))
    o = [svg_open(w, h, title), f'<text class="ct" x="{l}" y="18">{E(title)}</text>']
    for v in (0.01, 0.03, 0.1, 0.3, 1.0):
        y = Y(v)
        o.append(f'<line class="grid" x1="{l}" x2="{w - r}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<text class="tick" x="{l - 6}" y="{y + 4:.1f}" text-anchor="end">{v:g}</text>')
    step = 1 if xmax <= 5 else 5
    for v in range(0, int(xmax) + 1, step):
        o.append(f'<text class="tick" x="{X(v):.1f}" y="{h - 8}" text-anchor="middle">{v} s</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{w - r}" y1="{t + ph}" y2="{t + ph}"/>')
    for name, col, wd, pts in series:
        d, prev = [], None
        for tt, f in pts:
            tt = min(tt, xmax)
            if prev is not None:
                d.append(f"L{X(tt):.1f},{Y(prev):.1f}")
            d.append(("M" if not d else "L") + f"{X(tt):.1f},{Y(f):.1f}")
            prev = f
        o.append(f'<path d="{" ".join(d)}" fill="none" stroke="{col}" stroke-width="{wd}" stroke-linejoin="round">'
                 f'<title>{E(name)}: final f = {prev:.5f}</title></path>')
        # end-point hover target + marker
        tx, ty = X(min(pts[-1][0], xmax)), Y(prev)
        o.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4" fill="{col}" stroke="var(--surface)" stroke-width="2">'
                 f'<title>{E(name)}: {prev:.5f} at {pts[-1][0]:.1f} s</title></circle>')
    o.append("</svg>")
    return "".join(o)


def hbar_chart(cats, vals, colors, w, h, title, fmt="{:.1f}%", vmax=None, label_w=230):
    l, r, t, b = label_w, 56, 34, 10
    pw, ph = w - l - r, h - t - b
    vmax = vmax or max(vals) * 1.1
    bh = ph / len(cats)
    o = [svg_open(w, h, title), f'<text class="ct" x="0" y="18">{E(title)}</text>']
    for i, (c, v, col) in enumerate(zip(cats, vals, colors)):
        y = t + i * bh + bh * 0.18
        hh = bh * 0.64
        bw = pw * v / vmax
        o.append(f'<text class="lab" x="{l - 10}" y="{y + hh / 2 + 5:.1f}" text-anchor="end">{E(c)}</text>')
        o.append(f'<rect x="{l}" y="{y:.1f}" width="{bw:.1f}" height="{hh:.1f}" rx="4" fill="{col}">'
                 f'<title>{E(c)}: {fmt.format(v)}</title></rect>')
        o.append(f'<text class="val" x="{l + bw + 8:.1f}" y="{y + hh / 2 + 5:.1f}">{fmt.format(v)}</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{l}" y1="{t}" y2="{t + ph}"/></svg>')
    return "".join(o)


def stacked_hbar(cats, parts, w, h, title, total_ticks):
    """parts: list of (name, colour, values)"""
    l, r, t, b = 96, 16, 62, 30
    pw, ph = w - l - r, h - t - b
    vmax = total_ticks[-1]
    bh = ph / len(cats)
    o = [svg_open(w, h, title), f'<text class="ct" x="0" y="18">{E(title)}</text>']
    lx = 0
    for name, col, _ in parts:
        o.append(f'<rect x="{lx}" y="32" width="14" height="14" rx="3" fill="{col}"/>'
                 f'<text class="lab" x="{lx + 20}" y="44">{E(name)}</text>')
        lx += 30 + 8.2 * len(name)
    for v in total_ticks:
        x = l + pw * v / vmax
        o.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{t}" y2="{t + ph}"/>'
                 f'<text class="tick" x="{x:.1f}" y="{h - 10}" text-anchor="middle">{v:g} s</text>')
    for i, c in enumerate(cats):
        y = t + i * bh + bh * 0.2
        hh = bh * 0.6
        x = l
        o.append(f'<text class="lab" x="{l - 10}" y="{y + hh / 2 + 5:.1f}" text-anchor="end">{E(c)}</text>')
        for name, col, vals in parts:
            v = vals[i]
            if v <= 0:
                continue
            bw = pw * v / vmax
            o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(bw - 2, 0):.1f}" height="{hh:.1f}" rx="3" fill="{col}">'
                     f'<title>{E(c)} — {E(name)}: {v:g} s</title></rect>')
            if bw > 34:
                o.append(f'<text class="inbar" x="{x + bw / 2 - 1:.1f}" y="{y + hh / 2 + 5:.1f}" '
                         f'text-anchor="middle">{v:g}</text>')
            x += bw
    o.append("</svg>")
    return "".join(o)


def grouped_vbar(cats, groups, w, h, title, fmt, vmax, ticks, labels=False):
    """groups: list of (name, colour, values)"""
    l, r, t, b = 52, 10, 62, 30
    pw, ph = w - l - r, h - t - b
    o = [svg_open(w, h, title), f'<text class="ct" x="0" y="18">{E(title)}</text>']
    lx = 0
    for name, col, _ in groups:
        o.append(f'<rect x="{lx}" y="32" width="14" height="14" rx="3" fill="{col}"/>'
                 f'<text class="lab" x="{lx + 20}" y="44">{E(name)}</text>')
        lx += 34 + 8.0 * len(name)
    Y = lambda v: t + ph * (1 - v / vmax)
    for v in ticks:
        o.append(f'<line class="grid" x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                 f'<text class="tick" x="{l - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{fmt.format(v)}</text>')
    cw = pw / len(cats)
    ng = len(groups)
    bw = min(cw * 0.78 / ng, 46)
    for i, c in enumerate(cats):
        x0 = l + i * cw + (cw - bw * ng - 2 * (ng - 1)) / 2
        o.append(f'<text class="tick" x="{l + i * cw + cw / 2:.1f}" y="{h - 10}" text-anchor="middle">{E(c)}</text>')
        for g, (name, col, vals) in enumerate(groups):
            v = vals[i]
            x = x0 + g * (bw + 2)
            y = Y(v)
            o.append(f'<path d="M{x:.1f},{t + ph} V{y + 4:.1f} Q{x:.1f},{y:.1f} {x + 4:.1f},{y:.1f} H{x + bw - 4:.1f} '
                     f'Q{x + bw:.1f},{y:.1f} {x + bw:.1f},{y + 4:.1f} V{t + ph} Z" fill="{col}">'
                     f'<title>{E(c)} — {E(name)}: {fmt.format(v)}</title></path>')
            if labels:
                o.append(f'<text class="val" x="{x + bw / 2:.1f}" y="{y - 6:.1f}" text-anchor="middle">'
                         f'{fmt.format(v)}</text>')
    o.append(f'<line class="axis" x1="{l}" x2="{w - r}" y1="{t + ph}" y2="{t + ph}"/></svg>')
    return "".join(o)


def table_html(rows, cls="tbl", head_rows=1):
    o = [f'<table class="{cls}">']
    for i, row in enumerate(rows):
        o.append("<tr>")
        for cell in row:
            tag = "th" if i < head_rows else "td"
            attrs = ""
            if isinstance(cell, tuple):
                cell, a = cell
                attrs = " " + a
            o.append(f"<{tag}{attrs}>{cell}</{tag}>")
        o.append("</tr>")
    o.append("</table>")
    return "".join(o)


# ------------------------------------------------------------------ slides
SL = []


def slide(body, title=None, kicker=None, dark=False, src=None, notes=""):
    n = len(SL) + 1
    head = ""
    if title:
        head = f'<header><h1>{title}</h1>' + (f'<p class="kicker">{kicker}</p>' if kicker else "") + "</header>"
    foot = (f'<footer><span class="src">{src or ""}</span><span class="no">{n}</span></footer>' if n > 1 else "")
    SL.append(f'<section class="slide{" dark" if dark else ""}" data-notes="{E(notes)}">{head}'
              f'<div class="body">{body}</div>{foot}</section>')


def num(n, cls=""):
    return f'<span class="num {cls}">{n}</span>'



EXTRA_CSS = r"""
.nw{white-space:nowrap}
.tbl.compact{font-size:15.5px}.tbl.compact td{padding:6px 8px}.tbl.compact td:last-child{text-align:left}
.card .ref{font-size:14.5px;font-weight:700;color:var(--teal);margin-bottom:4px}
.card.soft p{font-size:16px}.card.soft.tight{padding:10px 16px}.card.soft.tight p{font-size:15px}
.timeline-h{display:grid;grid-template-columns:repeat(7,1fr);gap:10px;position:relative;flex:1;padding-top:6px}
.timeline-h::before{content:"";position:absolute;left:3%;right:3%;top:23px;height:3px;background:var(--line)}
.tl-node{position:relative;background:var(--tint2);border-radius:12px;padding:48px 13px 14px;display:flex;flex-direction:column;gap:9px;font-size:16px;line-height:1.4}
.tl-node.now{background:var(--tint)}
.tl-dot{position:absolute;top:4px;left:12px;width:34px;height:34px;border-radius:50%;background:var(--teal);color:#fff;
  font-weight:700;display:flex;align-items:center;justify-content:center;font-size:15px}
.tl-stage{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:700}
.tl-node h3{font-family:var(--head);font-size:19.5px;margin:0;color:var(--navy);line-height:1.2}
.tl-node .ref{margin-top:auto;font-size:13.5px;font-weight:700;color:var(--teal)}
.tbl.starts{font-size:14.5px}.tbl.starts td{padding:6px 8px;text-align:left;line-height:1.3}.tbl.starts th{text-align:left}
.tbl.esc{font-size:14.5px}.tbl.esc td{padding:6px 8px;text-align:left;line-height:1.3}.tbl.esc th{text-align:left}
.tbl td.good{color:var(--teal);font-weight:700;white-space:nowrap}.tbl td.bad{color:#b4472a;font-weight:700;white-space:nowrap}
.tbl.starts td:first-child,.tbl.esc td:first-child{font-weight:700;color:var(--navy);white-space:nowrap}
ul.plain{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:13px;font-size:16.5px;line-height:1.38}
ul.plain li{padding-left:14px;border-left:3px solid var(--tint)}
.figrow{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.tfig{margin:0}.tfig figcaption:empty{display:none}.tfig figcaption{font-size:13.5px;color:var(--muted);margin-top:0;line-height:1.3}
.tfig figcaption b{color:var(--navy)}
.tdoc.plane svg.fig{width:100%}
.frame-ph{border:2px dashed var(--line);border-radius:12px;display:flex;flex-direction:column;align-items:center;
  justify-content:center;gap:6px;min-height:200px;background:var(--tint2)}
.frame-ph.tall{flex:1}
.ph-t{font-weight:700;color:var(--navy);font-size:17px}.ph-b{color:var(--muted);font-size:14.5px;text-align:center;padding:0 16px}
.grid3.ph{gap:14px;flex:1}
.tree{display:flex;flex-direction:column;align-items:center;gap:14px;flex:1}
.tnode{background:var(--tint);border-radius:12px;padding:12px 16px;font-size:16px;line-height:1.4}
.tnode.root{background:var(--navy);color:#fff;text-align:center;max-width:760px}.tnode.root b{color:var(--phos)}
.tbranches{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;width:100%;position:relative;padding-top:14px}
.tbranches::before{content:"";position:absolute;top:0;left:12.5%;right:12.5%;height:2px;background:var(--line)}
.tbr{display:flex;flex-direction:column;gap:8px;position:relative}
.tbr::before{content:"";position:absolute;top:-14px;left:50%;width:2px;height:14px;background:var(--line)}
.tcond{font-weight:700;color:var(--teal);font-size:16.5px;text-align:center;line-height:1.3}
.tcond span{display:block;font-weight:400;color:var(--muted);font-size:14px}
.tev{font-size:14px;color:var(--muted);line-height:1.35}
.tbl td.hl{font-weight:700;color:var(--navy);background:#e3eefb!important}
.tbl td.hl2{font-weight:700;color:var(--navy)}
.small-pipe{flex:0 0 auto}.small-pipe .stage{font-size:16px;gap:8px;padding:12px 14px}.small-pipe .stage h3{font-size:18px}
.tbl.runs td{font-size:15.5px}
.banner b{color:var(--phos)}
.tbl.wrap td:first-child{white-space:normal}.sub2{font-weight:400;color:var(--muted);font-size:13px}
.tnode{font-size:17.5px!important}.tcond{font-size:18px!important}.tev{font-size:15px!important}.tree{gap:20px!important}
.tbl.runs td{font-size:17px!important;padding:10px 10px!important}
.fnote{display:block;font-size:12.5px;line-height:1.35;color:#6b7a86}.fnote a{color:var(--teal)}
.fnote sup{font-weight:700;color:var(--teal)}
footer{height:auto;min-height:40px;padding:6px 0 10px}
.uses{gap:16px}.use{display:flex;flex-direction:column;gap:10px}.use .sh{display:flex;gap:12px;align-items:center}
.use h3{font-family:var(--head);font-size:22px;margin:0;color:var(--navy)}.use p{font-size:17px;line-height:1.45}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.88em;background:var(--tint2);padding:1px 4px;border-radius:4px}
"""

exec(open(os.path.join(HERE, "slides_content.py")).read())

# ------------------------------------------------------------------ page
CSS = r"""
:root{
  --navy:#0b2233; --navy2:#143548; --ink:#17242f; --muted:#556572; --line:#d3dde2;
  --teal:#0a6352; --phos:#3ee0aa; --tint:#eaf4f1; --tint2:#f3f6f8; --todo:#fdf1e4; --todo-line:#c96a1c;
  --surface:#ffffff;
  /* chart entities (reference palette; slots 1-3 validated all-pairs) */
  --s-ours:#257de0; --s-ours-1:#9cc3f1; --s-ours-2:#174f8f; --s-gd:#f47230; --s-stage1:#00b894; --s-power:#6a4ce2;
  --head:"Iowan Old Style","Palatino Linotype",Cambria,Georgia,serif;
  --body:-apple-system,"Segoe UI",Calibri,"Helvetica Neue",Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;background:#2b3a44;color:var(--ink);font-family:var(--body)}
.deck{display:flex;flex-direction:column;align-items:center;gap:28px;padding:28px 0}
.slide{width:1280px;height:720px;background:var(--surface);position:relative;overflow:hidden;
  padding:34px 56px 0 56px;display:flex;flex-direction:column;box-shadow:0 6px 30px rgba(0,0,0,.35);transform-origin:top left}
.slide.dark{background:var(--navy);color:#fff}
header h1{font-family:var(--head);font-size:40px;line-height:1.1;margin:0;color:var(--navy);font-weight:700}
.kicker{margin:8px 0 0;font-size:19px;color:var(--muted);font-style:italic}
.body{flex:1;display:flex;flex-direction:column;gap:16px;padding-top:22px;min-height:0}
footer{height:40px;display:flex;justify-content:space-between;align-items:center;font-size:12.5px;color:#7d8b96;gap:24px}
footer .src{max-width:1080px;line-height:1.3}
b{color:var(--navy)} .dark b{color:#fff}
p{margin:0}
.cols{display:flex;gap:36px;flex:1;min-height:0}
.col{flex:1;display:flex;flex-direction:column;gap:16px;min-width:0}
.col.chart{align-items:flex-start}
.lead{font-size:20px;line-height:1.4}
.card{border-radius:12px;padding:16px 22px;font-size:17px;line-height:1.4}
.card.formula{background:var(--tint)}
.card.soft{background:var(--tint2)}
.card p+p{margin-top:8px}
.eq{font-family:var(--head);font-size:27px;white-space:nowrap;font-weight:700;color:var(--navy);margin-bottom:8px}
.steps{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:16px;font-size:18px;line-height:1.35}
.steps.tight{gap:22px}
.steps li{display:flex;gap:14px;align-items:flex-start}
.num{flex:0 0 34px;height:34px;border-radius:50%;background:var(--teal);color:#fff;font-weight:700;font-size:16px;
  display:inline-flex;align-items:center;justify-content:center;margin-top:1px}
.num.dark{background:var(--navy2)}
.ref2{font-size:14px;color:#7d8b96;font-weight:400}
.timeline li{position:relative}
.timeline li:not(:last-child)::after{content:"";position:absolute;left:16px;top:40px;bottom:-14px;width:2px;background:var(--line)}
.tbl{border-collapse:collapse;font-size:17px;width:100%}
.tbl th{background:var(--navy);color:#fff;font-weight:600;padding:8px 10px;text-align:center;border:1px solid var(--navy)}
.tbl td{padding:7px 10px;text-align:center;border:1px solid var(--line);font-variant-numeric:tabular-nums}
.tbl tr:nth-child(odd) td{background:var(--tint2)}
.tbl td:first-child,.tbl th:first-child{text-align:left}
.tbl.results{font-size:15px}.tbl.results td{padding:4.5px 8px}
.tbl.results th{padding:5px 8px}
.tbl td.ours{font-weight:700;color:var(--navy)} .tbl td.gain{font-weight:700;color:var(--teal)}
.tbl.ai{font-size:19px}.tbl.ai td{text-align:left;padding:18px 16px;line-height:1.4}.tbl.ai td:nth-child(2){white-space:nowrap}.tbl.ai th{text-align:left}
.muted{color:#7d8b96}
.tcap{font-size:17px;font-weight:700;color:var(--navy)}
.note{font-size:17px;font-style:italic;color:var(--teal)}
.small{font-size:16.5px;line-height:1.45}
.line{font-size:20px;line-height:1.45}
.banner{background:var(--navy);color:#fff;border-radius:10px;padding:12px 20px;font-size:17px;line-height:1.35}
.todo{background:var(--todo);border:1.5px solid var(--todo-line);border-radius:10px;padding:9px 16px;font-size:15.5px}
.todo b{color:var(--todo-line)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px;flex:1}
.lit{display:flex;flex-direction:column;gap:6px}
.lit .ref{font-size:14.5px;font-weight:700;color:var(--teal)}
.lit h3{font-family:var(--head);font-size:22px;margin:0;color:var(--navy)}
.lit p{font-size:18px;line-height:1.45}
.lit .take{color:var(--teal);font-style:italic;margin-top:auto}
.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:20px}
.tile{background:var(--tint);border-radius:12px;padding:20px 20px;display:flex;flex-direction:column;gap:10px;font-size:17px;line-height:1.4}
.tile .stat{font-family:var(--head);font-size:56px;font-weight:700;color:var(--teal);line-height:1}
.tile .tag{margin-top:auto;font-weight:700;color:var(--navy);font-size:18px}
.tiles .tile{min-height:340px;font-size:19px}.nw{white-space:nowrap}
.tile.wide{padding:14px 20px;gap:6px}.tile.wide .stat{font-size:42px}.tile.wide p{font-size:15.5px}
.pipe{display:flex;align-items:stretch;gap:6px;flex:1}
.stage{flex:1;background:var(--tint);border-radius:12px;padding:18px 20px;display:flex;flex-direction:column;gap:16px;font-size:20px;line-height:1.4}
.stage.last{background:var(--tint2);border:1.5px solid var(--line)}
.stage .sh{display:flex;align-items:center;gap:10px}
.stage h3{font-family:var(--head);font-size:21px;margin:0;color:var(--navy)}
.arrow{align-self:center;font-size:30px;color:var(--teal);font-weight:700}
.legend{display:flex;gap:26px;align-items:center;font-size:15.5px;flex-wrap:wrap}
.lg{display:inline-flex;align-items:center;gap:8px}.lg i{display:inline-block;width:28px;height:4px;border-radius:2px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:10px 14px}
.cbox{display:flex;justify-content:center}
.fails{gap:18px;flex:1}
.fail{display:flex;flex-direction:column;gap:8px}
.fail h3{font-size:20.5px;margin:0;color:var(--navy)}
.fail p{font-size:18px;line-height:1.45}
.fail .ref{margin-top:auto;font-size:13.5px;font-weight:700;color:var(--teal)}
/* charts */
svg text{font-family:var(--body)}
svg .ct{font-size:15px;font-weight:700;fill:var(--ink)}
svg .tick{font-size:12.5px;fill:var(--muted)}
svg .lab{font-size:14px;fill:var(--ink)}
svg .val{font-size:13.5px;fill:var(--ink);font-weight:600}
svg .inbar{font-size:12.5px;fill:#fff;font-weight:700}
svg .grid{stroke:var(--line);stroke-width:1}
svg .axis{stroke:#aab6be;stroke-width:1}
svg path:hover,svg rect:hover,svg circle:hover{opacity:.8}
/* title slide */
.radar{position:absolute;right:70px;top:100px;width:520px;height:520px}
.radar circle,.radar line{fill:none;stroke:#1f4c55;stroke-width:1.6}
.radar .sweep{stroke:var(--phos);stroke-width:3}
.radar .blip{fill:var(--phos);stroke:none}
.titleblock{position:absolute;left:80px;top:150px;width:640px}
.eyebrow{color:var(--phos);font-size:18px}
.big{font-family:var(--head);font-size:62px;line-height:1.05;margin:16px 0 22px;color:#fff}
.sub{font-size:23px;color:#c9d8e0;line-height:1.35}
.who{margin-top:70px;font-size:19px;color:#c9d8e0}
.when{margin-top:8px;font-size:16px;color:#8fa6b3}
/* help + edit */
.help{position:fixed;right:14px;bottom:12px;background:rgba(11,34,51,.92);color:#dbe6ec;font-size:13px;padding:8px 12px;
  border-radius:8px;line-height:1.5}
body.editing .slide{outline:3px dashed var(--todo-line)}
body.present{background:#000;overflow:hidden}
body.present .deck{padding:0;gap:0;display:block}
body.present .slide{position:fixed;left:50%;top:50%;box-shadow:none;display:none}
body.present .slide.on{display:flex}
body.present .help{display:none}
@media print{
  @page{size:1280px 720px;margin:0}
  html,body{background:#fff}
  .deck{padding:0;gap:0;display:block}
  .slide{box-shadow:none;page-break-after:always;break-after:page;transform:none!important;position:relative!important;
    left:auto!important;top:auto!important;display:flex!important}
  .help{display:none}
  body.editing .slide{outline:none}
}
"""

JS = r"""
(function(){
  const slides=[...document.querySelectorAll('.slide')];
  let i=0;
  function fit(){
    if(!document.body.classList.contains('present')){slides.forEach(s=>s.style.transform='');return;}
    const k=Math.min(innerWidth/1280,innerHeight/720);
    slides.forEach(s=>s.style.transform=`translate(-50%,-50%) scale(${k})`);
    slides.forEach(s=>s.style.transformOrigin='center center');
  }
  function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,k)=>s.classList.toggle('on',k===i));
    if(!document.body.classList.contains('present'))slides[i].scrollIntoView({block:'center'});}
  document.addEventListener('keydown',e=>{
    if(document.body.classList.contains('editing')&&e.key!=='Escape'&&!(e.key==='s'&&(e.metaKey||e.ctrlKey)))return;
    if(e.key==='ArrowRight'||e.key==='PageDown'||e.key===' '){show(i+1);e.preventDefault();}
    else if(e.key==='ArrowLeft'||e.key==='PageUp'){show(i-1);e.preventDefault();}
    else if(e.key==='p'||e.key==='f'){document.body.classList.toggle('present');fit();show(i);}
    else if(e.key==='Escape'){document.body.classList.remove('present');document.body.classList.remove('editing');
      document.querySelector('.deck').contentEditable='false';fit();}
    else if(e.key==='e'){const on=document.body.classList.toggle('editing');document.querySelector('.deck').contentEditable=on?'true':'false';}
    else if(e.key==='n'){alert(slides[i].dataset.notes||'(no notes)');}
    if(e.key==='s'&&(e.metaKey||e.ctrlKey)){e.preventDefault();
      document.body.classList.remove('editing');document.querySelector('.deck').contentEditable='false';
      const blob=new Blob(['<!doctype html>\n'+document.documentElement.outerHTML],{type:'text/html'});
      const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='radar_slides.html';a.click();}
  });
  addEventListener('resize',fit);
  const io=new IntersectionObserver(es=>es.forEach(en=>{if(en.isIntersecting&&!document.body.classList.contains('present'))i=slides.indexOf(en.target);}),{threshold:.6});
  slides.forEach(s=>io.observe(s));
})();
"""

page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Radar Pulse Slides</title><style>{CSS}{EXTRA_CSS}{DOC_CSS}</style></head>
<body><main class="deck">{''.join(SL)}</main>
<div class="help"><b style="color:#fff">P</b> present · <b style="color:#fff">← →</b> move · <b style="color:#fff">E</b> edit text ·
<b style="color:#fff">⌘/Ctrl+S</b> save edited copy · <b style="color:#fff">N</b> speaker notes · <b style="color:#fff">⌘/Ctrl+P</b> PDF</div>
<script>{JS}</script></body></html>"""
open(OUT, "w").write(page)
print("saved", OUT, "slides:", len(SL))

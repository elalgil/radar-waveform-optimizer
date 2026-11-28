"""Build an editable PowerPoint (slides.pptx) from the HTML deck, with python-pptx.

Why this way: the deck's source is HTML (slides_content.py -> build_slides.py -> radar_slides.html). To get a deck
that can be edited in PowerPoint and looks like the HTML, the layout is measured in the browser, not re-designed:
`extract_layout.js` (injected into a copy of radar_slides.html, run by headless Edge with --dump-dom) records for
every slide, in CSS pixels of the 1280 x 720 slide:
  * text blocks: position, alignment, line height and the styled runs (font, size, bold, italic, colour, sub/sup,
    links, line breaks);
  * boxes: cards, banners and rules (background colour, border sides, corner radius);
  * tables: every cell's position, spans, background, padding, borders and runs;
  * graphics: the position of every SVG (charts, diagrams, the radar).
This script turns that into native PowerPoint objects: text boxes with real runs, rectangles, real tables (one cell
per HTML cell, merged spans). The SVG graphics (charts, the time-frequency maps, the timeline, the radar) are not
expressible as python-pptx shapes, so they are placed as high-resolution pictures (cropped from the 1920 x 1080
render of slides.pdf); all text around them stays editable. Speaker notes are copied.

Usage (from final_presentation/, Windows; see README.md "Editable PPTX"):
    python build_pptx.py <layout.json> <folder with slide-01.png ... (1920 x 1080 renders of slides.pdf)>
"""
import json
import os
import re
import sys

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

PX = 9525                    # EMU per CSS px (96 px = 1 inch)
RENDER = 1.5                 # the slide PNGs are 1920 x 1080 = 1.5 x the 1280 x 720 CSS slide
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "slides.pptx")
NO_STYLE_TABLE = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"     # PowerPoint's "No Style, No Grid" table style


def rgb(css):
    """'rgb(r, g, b)' / 'rgba(r, g, b, a)' -> (RGBColor, alpha) or (None, 0)."""
    if not css:
        return None, 0.0
    m = re.match(r"rgba?\(([\d.]+),\s*([\d.]+),\s*([\d.]+)(?:,\s*([\d.]+))?\)", css)
    if not m:
        return None, 0.0
    a = float(m.group(4)) if m.group(4) is not None else 1.0
    return RGBColor(*(int(round(float(m.group(i)))) for i in (1, 2, 3))), a


def font_name(stack, mono):
    """The deck's CSS font stacks, resolved to the fonts Windows / Office have (as the browser render did)."""
    if mono:
        return "Consolas"
    if "Iowan" in stack or "Palatino" in stack:
        return "Palatino Linotype"
    return "Segoe UI"


def emu(v):
    return Emu(int(round(v * PX)))


def set_fill(shape, css):
    col, a = rgb(css)
    if col is None or a == 0:
        shape.fill.background()
        return
    shape.fill.solid()
    shape.fill.fore_color.rgb = col
    if a < 1:                                   # translucent fill: <a:alpha val="..."/> on the colour
        clr = shape.fill._xPr.find(qn("a:solidFill"))[0]
        al = etree.SubElement(clr, qn("a:alpha"))
        al.set("val", str(int(a * 100000)))


def add_runs(par_list_tf, runs, align, line_px, first_par=None):
    """Write runs into a text frame: one paragraph, line breaks for <br>."""
    p = first_par if first_par is not None else par_list_tf.paragraphs[0]
    p.alignment = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT, "end": PP_ALIGN.RIGHT,
                   "justify": PP_ALIGN.JUSTIFY}.get(align, PP_ALIGN.LEFT)
    p.line_spacing = Pt(line_px * 0.75)
    p.space_before = Pt(0)
    p.space_after = Pt(0)
    for r in runs:
        if r.get("br"):
            p.add_line_break()
            continue
        run = p.add_run()
        run.text = r["text"].upper() if r.get("tt") == "uppercase" else r["text"]
        f = run.font
        f.name = font_name(r.get("font", ""), r.get("mono"))
        f.size = Pt(r.get("size", 16) * 0.75)
        f.bold = r.get("weight", 400) >= 600
        f.italic = bool(r.get("italic"))
        col, _ = rgb(r.get("color"))
        if col is not None:
            f.color.rgb = col
        if r.get("va") in ("sub", "super"):
            f._element.set("baseline", "-25000" if r["va"] == "sub" else "30000")
        if r.get("link") and str(r["link"]).startswith("http"):
            run.hyperlink.address = r["link"]
            f.color.rgb = col if col is not None else RGBColor(0x2A, 0x78, 0xD6)
    return p


def text_box(slide, it):
    flex_centred = it.get("display") in ("flex", "inline-flex") and it.get("justify") in ("center", "safe center")
    w = it["w"] if flex_centred else it["w"] + 3   # a hair wider: PowerPoint breaks lines a little less tightly
    tb = slide.shapes.add_textbox(emu(it["x"]), emu(it["y"]), emu(w), emu(max(it["h"], 1)))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    # flex containers that centre their content (the numbered circles) are centred in PowerPoint too
    flex = it.get("display") in ("flex", "inline-flex")
    centre_x = flex and it.get("justify") in ("center", "safe center")
    centre_y = flex and it.get("alignItems") in ("center", "safe center")
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE if centre_y else MSO_ANCHOR.TOP
    add_runs(tf, it["runs"], "center" if centre_x else it.get("align"), it.get("lineHeight", 20))
    tb.name = f"text {it.get('tag', '')}".strip()
    return tb


def rect(slide, x, y, w, h, fill_css, radius=0.0, line=None):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius > 0.5 else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(kind, emu(x), emu(y), emu(max(w, 0.5)), emu(max(h, 0.5)))
    if kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = min(0.5, radius / max(1.0, min(w, h)))
    set_fill(sh, fill_css)
    if line:
        col, _ = rgb(line["c"])
        sh.line.color.rgb = col
        sh.line.width = Emu(int(line["w"] * PX))
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    if sh.has_text_frame:
        sh.text_frame.text = ""
    return sh


def box(slide, it):
    b = it["borders"]
    same = all(s is not None for s in b) and len({(s["w"], s["c"]) for s in b}) == 1
    if it.get("bg") or same:
        sh = rect(slide, it["x"], it["y"], it["w"], it["h"], it.get("bg"), it.get("radius", 0), b[0] if same else None)
        sh.name = "box"
    if not same:                               # single sides (rules, card edges): thin filled rectangles
        x, y, w, h = it["x"], it["y"], it["w"], it["h"]
        for side, s in zip(("t", "r", "b", "l"), b):
            if s is None:
                continue
            g = {"t": (x, y, w, s["w"]), "b": (x, y + h - s["w"], w, s["w"]),
                 "l": (x, y, s["w"], h), "r": (x + w - s["w"], y, s["w"], h)}[side]
            rect(slide, *g, s["c"]).name = f"rule {side}"


def set_cell_border(cell, side, spec):
    """Cell border via XML (python-pptx has no API): side in L/R/T/B; spec {'w', 'c'} or None (no line)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tag = qn(f"a:ln{side}")
    for old in tcPr.findall(tag):
        tcPr.remove(old)
    ln = etree.SubElement(tcPr, tag)
    if spec is None:
        ln.set("w", "0")
        etree.SubElement(ln, qn("a:noFill"))
    else:
        ln.set("w", str(int(spec["w"] * PX)))
        sf = etree.SubElement(ln, qn("a:solidFill"))
        col, _ = rgb(spec["c"])
        etree.SubElement(sf, qn("a:srgbClr")).set("val", str(col) if col is not None else "000000")
    # schema order inside a:tcPr: lnL, lnR, lnT, lnB, ... then fill: move the fill elements after the lines
    for f in [e for e in tcPr if e.tag in (qn("a:solidFill"), qn("a:noFill"))]:
        tcPr.remove(f)
        tcPr.append(f)
    order = [qn("a:lnL"), qn("a:lnR"), qn("a:lnT"), qn("a:lnB")]
    lines = sorted([e for e in tcPr if e.tag in order], key=lambda e: order.index(e.tag))
    for e in lines:
        tcPr.remove(e)
    for i, e in enumerate(lines):
        tcPr.insert(i, e)


def table(slide, it):
    rows = it["rows"]
    xs = sorted({round(c["x"]) for r in rows for c in r["cells"]} | {round(c["x"] + c["w"]) for r in rows for c in r["cells"]})
    cols = []                                   # merge boundaries closer than 2 px
    for x in xs:
        if not cols or x - cols[-1] > 2:
            cols.append(x)
    nC, nR = len(cols) - 1, len(rows)
    gf = slide.shapes.add_table(nR, nC, emu(it["x"]), emu(it["y"]), emu(it["w"]), emu(it["h"]))
    gf.name = "table"
    tbl = gf.table
    tbl.first_row = False
    tbl.horz_banding = False
    tblPr = gf._element.graphic.graphicData.tbl.tblPr
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = NO_STYLE_TABLE
    for j in range(nC):
        tbl.columns[j].width = emu(cols[j + 1] - cols[j])
    for i, r in enumerate(rows):
        tbl.rows[i].height = emu(r["h"])
    col_of = lambda x: min(range(len(cols)), key=lambda k: abs(cols[k] - x))  # noqa: E731
    taken = set()
    for i, r in enumerate(rows):
        for c in r["cells"]:
            j0, j1 = col_of(c["x"]), col_of(c["x"] + c["w"]) - 1
            i1 = i + c.get("rowspan", 1) - 1
            if (i, j0) in taken:
                continue
            cell = tbl.cell(i, j0)
            if j1 > j0 or i1 > i:
                cell.merge(tbl.cell(i1, j1))
            for a in range(i, i1 + 1):
                for b in range(j0, j1 + 1):
                    taken.add((a, b))
            if c.get("bg"):
                cell.fill.solid()
                col, _ = rgb(c["bg"])
                cell.fill.fore_color.rgb = col
            else:
                cell.fill.background()
            t, rr, bb, ll = c["pad"]
            cell.margin_top, cell.margin_right, cell.margin_bottom, cell.margin_left = (emu(t), emu(rr), emu(bb), emu(ll))
            cell.vertical_anchor = {"top": MSO_ANCHOR.TOP, "bottom": MSO_ANCHOR.BOTTOM}.get(c.get("valign"), MSO_ANCHOR.MIDDLE)
            tf = cell.text_frame
            tf.word_wrap = True
            if c["runs"]:
                add_runs(tf, c["runs"], c.get("align"), c.get("lineHeight", 20))
            for side, key in (("L", "bl"), ("R", "br"), ("T", "bt"), ("B", "bb")):
                set_cell_border(cell, side, c.get(key))
    return gf


def picture(slide, it, png, tmpdir, si, k):
    x0, y0 = it["x"] * RENDER, it["y"] * RENDER
    crop = png.crop((int(round(x0)), int(round(y0)), int(round(x0 + it["w"] * RENDER)), int(round(y0 + it["h"] * RENDER))))
    path = os.path.join(tmpdir, f"s{si:02d}_g{k}.png")
    crop.save(path)
    pic = slide.shapes.add_picture(path, emu(it["x"]), emu(it["y"]), emu(it["w"]), emu(it["h"]))
    pic.name = f"graphic {k}"
    return pic


def main():
    layout = json.load(open(sys.argv[1], encoding="utf-8"))
    png_dir = sys.argv[2]
    tmpdir = os.path.join(png_dir, "_crops")
    os.makedirs(tmpdir, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = emu(1280), emu(720)
    blank = prs.slide_layouts[6]
    for s in layout:
        si = s["index"]
        slide = prs.slides.add_slide(blank)
        bg = slide.background.fill
        col, _ = rgb(s["bg"])
        bg.solid()
        bg.fore_color.rgb = col
        png = Image.open(os.path.join(png_dir, f"slide-{si:02d}.png")).convert("RGB")
        k = 0
        title = ""
        for it in s["items"]:
            if it["type"] == "box":
                box(slide, it)
            elif it["type"] == "text":
                text_box(slide, it)
                if not title and it.get("tag") == "h1":
                    title = "".join(r.get("text", " ") for r in it["runs"])
            elif it["type"] == "table":
                table(slide, it)
            elif it["type"] == "image":
                k += 1
                pic = picture(slide, it, png, tmpdir, si, k)
                pic._element.nvPicPr.cNvPr.set("descr", f"{title or 'Slide ' + str(si)}: graphic {k}")
        if s.get("notes"):
            slide.notes_slide.notes_text_frame.text = s["notes"]
    prs.core_properties.title = "Hiding a radar pulse in a crowded band"
    prs.core_properties.author = "Group 18: Elal Gilboa, Eythan Nezer, Leeron Mohaban"
    prs.save(OUT)
    print("written", OUT, "slides:", len(layout))


if __name__ == "__main__":
    main()

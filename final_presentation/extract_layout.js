// Injected into a copy of radar_slides.html: measures every slide (1280 x 720 CSS px) and writes the layout as JSON
// into <script id="LAYOUT" type="application/json"> for `msedge --headless --dump-dom`.
(function () {
  const BLOCK = new Set(["block", "list-item", "flex", "grid", "table", "table-row", "table-cell", "flow-root",
                         "inline-block", "inline-flex", "inline-grid"]);
  const TRANSPARENT = (c) => !c || c === "transparent" || /rgba\([^)]*,\s*0\)$/.test(c);
  const px = (v) => parseFloat(v) || 0;

  function rel(r, base) {
    return { x: r.left - base.left, y: r.top - base.top, w: r.width, h: r.height };
  }
  function isBlock(el) {
    const d = getComputedStyle(el).display;
    return BLOCK.has(d);
  }
  function runStyle(el) {
    const cs = getComputedStyle(el);
    let va = "";
    for (let e = el; e && e.tagName !== "SECTION"; e = e.parentElement) {
      const v = getComputedStyle(e).verticalAlign;
      if (v === "sub" || v === "super") { va = v; break; }
      if (isBlock(e)) break;
    }
    return { font: cs.fontFamily, size: px(cs.fontSize), weight: parseInt(cs.fontWeight) || 400, tt: cs.textTransform,
             italic: cs.fontStyle === "italic", color: cs.color, va,
             mono: /mono|Consolas|Menlo/i.test(cs.fontFamily),
             link: !!el.closest("a") ? el.closest("a").getAttribute("href") : null };
  }
  // inline runs of a block, without descending into nested blocks, tables or svgs
  function inlineRuns(block) {
    const runs = [];
    (function walk(node) {
      for (const ch of node.childNodes) {
        if (ch.nodeType === 3) {
          const t = ch.nodeValue.replace(/\s+/g, " ");
          if (t.length) runs.push(Object.assign({ text: t }, runStyle(ch.parentElement)));
        } else if (ch.nodeType === 1) {
          const tag = ch.tagName;
          if (tag === "BR") { runs.push({ br: true }); continue; }
          if (tag === "svg" || tag === "SVG" || tag === "TABLE" || tag === "IMG" || tag === "STYLE" || tag === "SCRIPT") continue;
          if (isBlock(ch) && getComputedStyle(ch).display !== "inline-block") continue;
          if (getComputedStyle(ch).display === "none") continue;
          walk(ch);
        }
      }
    })(block);
    // trim leading/trailing whitespace of the block
    while (runs.length && !runs[0].br && !runs[0].text.trim()) runs.shift();
    while (runs.length && !runs[runs.length - 1].br && !runs[runs.length - 1].text.trim()) runs.pop();
    if (runs.length && runs[0].text) runs[0].text = runs[0].text.replace(/^\s+/, "");
    const last = runs[runs.length - 1];
    if (last && last.text) last.text = last.text.replace(/\s+$/, "");
    return runs.some((r) => r.text && r.text.trim()) ? runs : [];
  }
  function boxOf(el, base) {
    const cs = getComputedStyle(el);
    const sides = ["Top", "Right", "Bottom", "Left"].map((s) => ({
      w: px(cs["border" + s + "Width"]), c: cs["border" + s + "Color"], st: cs["border" + s + "Style"] }));
    const vis = sides.map((s) => s.w > 0 && s.st !== "none" && !TRANSPARENT(s.c));
    const bg = cs.backgroundColor;
    if (TRANSPARENT(bg) && !vis.some((v) => v)) return null;
    return { type: "box", ...rel(el.getBoundingClientRect(), base), bg: TRANSPARENT(bg) ? null : bg,
             radius: px(cs.borderTopLeftRadius),
             borders: sides.map((s, i) => (vis[i] ? { w: s.w, c: s.c } : null)),
             shadow: cs.boxShadow !== "none" };
  }
  function textOf(el, base) {
    const runs = inlineRuns(el);
    if (!runs.length) return null;
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    const pl = px(cs.paddingLeft) + px(cs.borderLeftWidth), pr = px(cs.paddingRight) + px(cs.borderRightWidth);
    const pt = px(cs.paddingTop) + px(cs.borderTopWidth), pb = px(cs.paddingBottom) + px(cs.borderBottomWidth);
    return { type: "text", x: r.left - base.left + pl, y: r.top - base.top + pt, w: r.width - pl - pr,
             h: r.height - pt - pb, align: cs.textAlign, lineHeight: px(cs.lineHeight) || px(cs.fontSize) * 1.2,
             display: cs.display, justify: cs.justifyContent, alignItems: cs.alignItems,
             runs, tag: el.tagName.toLowerCase(), cls: el.className && el.className.baseVal === undefined ? el.className : "" };
  }
  function tableOf(tbl, base) {
    const rows = [];
    for (const tr of tbl.rows) {
      const cells = [];
      for (const td of tr.cells) {
        const cs = getComputedStyle(td);
        let bg = cs.backgroundColor;
        if (TRANSPARENT(bg)) bg = getComputedStyle(tr).backgroundColor;
        if (TRANSPARENT(bg)) bg = null;
        // all text of the cell: inline runs of the cell and of nested blocks, separated by line breaks
        let runs = [];
        const blocks = [td, ...td.querySelectorAll("*")].filter((e) => e === td || isBlock(e));
        for (const b of blocks) {
          const rr = inlineRuns(b);
          if (rr.length) { if (runs.length) runs.push({ br: true }); runs = runs.concat(rr); }
        }
        const r = td.getBoundingClientRect();
        cells.push({ ...rel(r, base), colspan: td.colSpan, rowspan: td.rowSpan, bg, runs, align: cs.textAlign,
                     valign: cs.verticalAlign, pad: [px(cs.paddingTop), px(cs.paddingRight), px(cs.paddingBottom), px(cs.paddingLeft)],
                     bb: px(cs.borderBottomWidth) ? { w: px(cs.borderBottomWidth), c: cs.borderBottomColor } : null,
                     br: px(cs.borderRightWidth) ? { w: px(cs.borderRightWidth), c: cs.borderRightColor } : null,
                     bt: px(cs.borderTopWidth) ? { w: px(cs.borderTopWidth), c: cs.borderTopColor } : null,
                     bl: px(cs.borderLeftWidth) ? { w: px(cs.borderLeftWidth), c: cs.borderLeftColor } : null,
                     lineHeight: px(cs.lineHeight) || px(cs.fontSize) * 1.2 });
      }
      rows.push({ ...rel(tr.getBoundingClientRect(), base), cells });
    }
    return { type: "table", ...rel(tbl.getBoundingClientRect(), base), rows };
  }

  const out = [];
  document.querySelectorAll("section.slide").forEach((sec, si) => {
    const base = sec.getBoundingClientRect();
    const items = [];
    (function visit(el) {
      for (const ch of el.children) {
        const cs = getComputedStyle(ch);
        if (cs.display === "none" || cs.visibility === "hidden") continue;
        const tag = ch.tagName.toLowerCase();
        if (tag === "svg" || tag === "img" || tag === "canvas") {
          const r = rel(ch.getBoundingClientRect(), base);
          if (r.w > 2 && r.h > 2) items.push({ type: "image", ...r, tag });
          continue;
        }
        if (tag === "table") { const b = boxOf(ch, base); if (b) items.push(b); items.push(tableOf(ch, base)); continue; }
        if (tag === "style" || tag === "script") continue;
        // inline and inline-block elements (chips such as "baseline", "V3 ✗") are part of their sentence's runs:
        // no own text item, and no box (its position would not match PowerPoint's own line wrapping)
        const inlineish = cs.display === "inline" || cs.display === "inline-block" || cs.display === "inline-flex";
        if (!inlineish) {
          const b = boxOf(ch, base);
          if (b) items.push(b);
          const t = textOf(ch, base);
          if (t) items.push(t);
        }
        visit(ch);
      }
    })(sec);
    out.push({ index: si + 1, w: base.width, h: base.height, bg: getComputedStyle(sec).backgroundColor,
               notes: sec.dataset.notes || "", items });
  });
  const s = document.createElement("script");
  s.type = "application/json"; s.id = "LAYOUT";
  s.textContent = JSON.stringify(out).replace(/</g, "\\u003c");
  document.body.appendChild(s);
})();

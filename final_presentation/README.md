# Final presentation

The interview deck: 12 slides plus the AI-tools slide, as one self-contained HTML file (works offline).

| file | what it is |
|---|---|
| `radar_slides.html` | the deck itself |
| `slides_content.py` | the text of every slide, in order: edit this |
| `build_slides.py` | helpers, charts and page style; it reads `code/results/` and `docs/input_types_illustrated.html` and writes `radar_slides.html` |

## Present it
Open `radar_slides.html` in Chrome (Cmd+O, or right-click > Open With > Google Chrome).

- **P**: full-screen presenting; arrow keys move between slides
- **N**: speaker notes of the current slide
- **E**: edit the text directly on the page; **Cmd/Ctrl+S** saves the edited copy as a new file
- **Cmd/Ctrl+P > Save as PDF** gives `slides.pdf` for the submission (set Margins to None)

## Edit it
Quick text fixes: press **E** in the browser and save, or edit `radar_slides.html` directly.

Lasting changes: edit `slides_content.py`, then rebuild (Python 3, standard library only, no solver runs):

    python3 final_presentation/build_slides.py

Rebuilding overwrites `radar_slides.html`, so edits made in the browser are lost. Copy them into
`slides_content.py` first.

## Still to fill in
- Title slide: done (group 18 and the three names).
- Slide 10 (objective against time) and slide 11 (final values, time, memory) are empty frames. They need ours + GD +
  power run back to back on **one** machine (`code/bench.py` with histories, and the official `test_solver.py`).
  The existing values come from different machines (WIN-I5-120U for ours, M4 for the baselines), so they must not
  be compared directly (AGENTS.md §3).
- AI slide: replace user names with real names if required.

## Export PDF and PPTX (Windows; elalgil, 2026-11-27/28)
`slides.pdf` and `slides.pptx` in this folder are exports of `radar_slides.html` (group 18: Elal Gilboa, Eythan
Nezer, Leeron Mohaban). `slides.pptx` is an **editable** PowerPoint: real text boxes (fonts, sizes, colours, bold /
italic, sub/superscripts, links), real tables, the cards and rules as shapes, and the speaker notes. Only the SVG
graphics (charts, the time-frequency maps, the timeline, the radar) are pictures, because python-pptx cannot draw
them; the text around them is editable.

1. Rebuild the HTML on Windows in UTF-8 mode (the builder opens files without an encoding):
   `PYTHONUTF8=1 python final_presentation/build_slides.py`
2. PDF with headless Edge (the deck's print style: one 1280 x 720 page per slide, no margins). Use a separate
   profile and wait for the process, or Edge hands the job to a running window and returns before writing:
   `Start-Process msedge -Wait -ArgumentList "--headless=new","--no-pdf-header-footer","--user-data-dir=<tmp>","--print-to-pdf=<abs>\slides.pdf","file:///<abs>/radar_slides.html"`
3. Slide renders for the pictures: `pdftoppm -png -r 144 final_presentation/slides.pdf <png>/slide` (1920 x 1080).
4. Measure the layout: inject `extract_layout.js` before `</body>` of a copy of `radar_slides.html`, run
   `msedge --headless=new --dump-dom --user-data-dir=<tmp> file:///<copy>` and save the JSON of
   `<script id="LAYOUT">` as `layout.json`.
5. Build: `python final_presentation/build_pptx.py layout.json <png>` (needs `pip install python-pptx`) writes
   `slides.pptx`.
Check: open it in PowerPoint (or export its slides to PNG) and compare with `slides.pdf`; on 2026-11-28 all 13
slides matched (171 text boxes, 9 tables, 60 shapes, 12 pictures, notes on every slide).

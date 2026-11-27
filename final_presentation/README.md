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
- Title slide: member names (group number 18 is set).
- Slide 10 (objective against time) and slide 11 (final values, time, memory) are empty frames. They need ours + GD +
  power run back to back on **one** machine (`code/bench.py` with histories, and the official `test_solver.py`).
  The existing values come from different machines (WIN-I5-120U for ours, M4 for the baselines), so they must not
  be compared directly (AGENTS.md §3).
- AI slide: replace user names with real names if required.

## Export PDF and PPTX (Windows, 2026-11-27, elalgil)
`slides.pdf` and `slides.pptx` in this folder are exports of `radar_slides.html` (group 18).

1. Rebuild the HTML on Windows in UTF-8 mode (the builder opens files without an encoding):
   `PYTHONUTF8=1 python final_presentation/build_slides.py`
2. PDF with headless Edge, which uses the deck's print style (one 1280 x 720 page per slide, no margins):
   `msedge --headless=new --no-pdf-header-footer --print-to-pdf=final_presentation/slides.pdf file:///<abs path>/final_presentation/radar_slides.html`
   (or Chrome: Ctrl+P > Save as PDF, Margins None).
3. PPTX: render the PDF to images, then build one full-bleed image per slide with the speaker notes:
   `pdftoppm -png -r 144 final_presentation/slides.pdf <tmp>/slide` (1920 x 1080), extract `[{title, notes}]` from
   the `<section data-notes>` / `<h1>` of `radar_slides.html` into `slides.json`, then in a folder with
   `npm install pptxgenjs@4.0.1`: `node final_presentation/export_pptx.js <tmp> slides.json`.
   The PPTX looks exactly like the PDF; its slide text is not editable in PowerPoint (edit `slides_content.py`).

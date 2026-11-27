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
- Title slide: group number and member names.
- Slide 10 (objective against time) and slide 11 (final values, time, memory) are empty frames. They need ours + GD +
  power run back to back on **one** machine (`code/bench.py` with histories, and the official `test_solver.py`).
  The existing values come from different machines (WIN-I5-120U for ours, M4 for the baselines), so they must not
  be compared directly (AGENTS.md §3).
- AI slide: replace user names with real names if required.

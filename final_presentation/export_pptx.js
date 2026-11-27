// Build slides.pptx from slides.pdf: one full-bleed image per slide (the rendered HTML slide) plus the deck's
// speaker notes. A faithful copy for PowerPoint users; the text is not editable there (edit slides_content.py and
// rebuild instead). See README.md, "Export PDF and PPTX".
//
//   node export_pptx.js <folder with slide-01.png ... slide-13.png> <slides.json>
//
// The PNGs come from `pdftoppm -png -r 144 slides.pdf <folder>/slide` (1920 x 1080); slides.json holds
// [{title, notes}] per slide, extracted from radar_slides.html (README.md). Needs `npm install pptxgenjs@4.0.1`.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const pngDir = process.argv[2];
const slides = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = path.join(__dirname, "slides.pptx");

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";                       // 10" x 5.625" = the deck's 16:9 (1280 x 720 px)
pres.title = "Hiding a radar pulse in a crowded band";
pres.subject = "Optimization 67731, mid-semester project, topic radar, group 18";
pres.author = "Group 18";

slides.forEach((s, i) => {
  const n = String(i + 1).padStart(2, "0");
  const slide = pres.addSlide();
  slide.addImage({ path: path.join(pngDir, `slide-${n}.png`), x: 0, y: 0, w: 10, h: 5.625,
                   altText: s.title || pres.title, objectName: `Slide ${i + 1} image` });
  if (s.notes) slide.addNotes(s.notes);
});

pres.writeFile({ fileName: out }).then((f) => console.log("written", f, "slides:", slides.length));

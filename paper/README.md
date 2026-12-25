# `cobot-atlas` Dataset Descriptor (`paper/`)

LaTeX source for the arXiv dataset descriptor accompanying `cobot-atlas`.

## Contents

- `main.tex` — Simplified Technical English LaTeX manuscript (3 figures, 3 tables)
- `figures/pipeline.pdf` — Online + local offline architecture & dual-format packaging diagram
- `figures/gallery.pdf` — 42-mesh studio turnaround gallery (repaired revision `4c903b3` / `v1.1.0`)
- `figures/coverage.pdf` — Robotics task coverage bar chart and task table (`v1.1.0`)
- `arxiv-metadata.txt` — Title, authors, abstract, categories, comments, and license

## Local Build

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## arXiv Upload

Upload `main.tex`, `figures/pipeline.pdf`, `figures/gallery.pdf`, and `figures/coverage.pdf`
together with the fields from `arxiv-metadata.txt`. Do **not** upload a compiled `main.pdf`.

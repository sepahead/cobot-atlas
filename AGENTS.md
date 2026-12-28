# cobot-atlas agent contract

## Authority and workflow

The owner authorizes agents to commit and push documentation changes to `main`.
Run `python3 scripts/check_agent_index.py` and `git diff --check` before each push.
Do not add AI attribution, co-author trailers, or generated-by lines.
Do not cite social-media posts. A post can be deleted or edited, and it can state an opinion as a
fact, which biases readers and agents and weakens scientific rigor. State the substance in your own
words with its date, cite the primary source, and do not link the post or name its author.
Releases, tags, DOI records, the Hugging Face dataset, and repository settings remain owner actions.

## What this repository holds

- `scripts/local/` holds the self-contained offline Apple Silicon local pipeline: deterministic
  procedural PBR builders (`procedural_builders.py`, `procedural_repairs.py` — 84 distinct object
  identifiers), standalone BiRefNet/chroma matting (`matting.py`) and Apple Silicon MPS
  `TRELLIS.2-4B` runtime + welded floating-debris pruner (`trellis_runtime.py`), regular-lattice
  2D-surfel Gaussian splat export (`splat_export.py` — SPZ v2 & SOG v2 verified live in
  `@sparkjsdev/spark@2.4.0` and `playcanvas@2.25.0`), optional `omlx==0.8.9` LLM prompt planner
  (`prompt_builder.py`, `omlx_client.py`), typed subprocess workers (`local_workers.py`),
  autonomous deterministic-by-default orchestration (`run_local_pipeline.py` — SHA-256
  deduplication, zero-GPU debris pruning, QA-feedback retries, `--non-deterministic` opt-in),
  6-angle turnaround rendering (`render_multiview.mjs`), and 3-stage Agentic Vision + geometry QA
  (`vlm_qa.py`). Exact runtime pins live in `requirements-local.txt`.
- `scripts/cloud/` holds the historical cloud-API batch generation and verification scripts that
  produced initial deposit revision `425eef2`.
- `scripts/check_agent_index.py` validates `agent-index.json`.
- `tests/` holds offline unit tests for the local pipeline (`tests/test_local_pipeline.py`).
- `paper/` holds the LaTeX arXiv dataset descriptor (`main.tex`, `arxiv-metadata.txt`,
  `figures/{pipeline,gallery,coverage}.pdf`).
- `manifests/` holds the generation manifests.
- `outputs/` holds raw historical pipeline outputs: GLB meshes with PNG previews and JSON metadata.
  `outputs/`, `*.glb`, `*.spz`, `*.sog`, and `*.splat` are excluded from release archives by
  `.gitattributes` (`export-ignore`, zero Git LFS).
- The curated dataset lives exclusively in the Hugging Face dataset
  [torusprime/cobot-atlas](https://huggingface.co/datasets/torusprime/cobot-atlas)
  (DOI `10.57967/hf/9199`, release `v1.1.0`). The pipeline, manifests, and descriptor are archived
  on Zenodo without mesh or splat binaries under concept DOI `10.5281/zenodo.20697491`.

Do not rewrite retained outputs or manifests. Change the pipeline only on the owner's request.

## Facts to keep consistent

- The `v1.1.0` data tree (`edbc6bd` on Hugging Face) holds **2,008 SHA-256-unique GLB files**
  plus **2,008 paired `.spz` v2** and **2,008 paired `.sog` v2** Gaussian splats (`~37.2 GB`
  total on Hugging Face), matching all **2,008 records** in `meshes.json` and `categories.json`
  with zero unlisted alternate files and zero byte-identical duplicate meshes.
- Every manifest record carries a globally unique composite `uid` (`<category>/<id>`), following
  standard 3D-dataset conventions. Across the 2,008 unique objects, 72 short names appear in two
  categories as visually distinct 3D models (1,936 distinct short names + 72 visually distinct
  second-category variants = 2,008 unique objects).
- Recheck every count against the pinned dataset revision before you change it.

## Figures

`assets/gallery.svg` and `assets/coverage.svg` reflect deduplicated `v1.1.0` dataset revision
`edbc6bd` (`2,008` SHA-256-unique objects across 31 categories). Each mesh in the gallery is
verified against its SHA-256 and rendered with three.js (`0.188.0`).
Keep each figure's alt text and adjacent explanation consistent with it.
The gallery embeds raster tiles and fonts. GitHub's raw-file view drops embedded images, while the
README and file views show them.

Pair README figures in `<picture>` light and dark SVGs with subtle hairline borders and no thick left-side vertical accent bars. Keep the `assets/zoom.svg` zoom button aligned and verify with `python3 -I -B -S scripts/render_dark_figures.py --check` and `python3 -I -B -S scripts/zoom_figures.py --check`.
Use the warm parchment light palette (`#F7F3E9` canvas, `#FCFBF7` card, `#EFE9DB` surface, `#D2E0E2` rule, `#2C3E50` ink, `#1F3F60`/`#1F6968`/`#916400`/`#743E37`/`#187052` accents) and the midnight sapphire dark palette (`#0D1826` canvas, `#142336` card, `#1B2E43` surface, `#2C435D` rule, `#FAF8F2` ink, `#6FA8DC`/`#4EC6C2`/`#E5BA48`/`#E0867B`/`#4BD19E` accents).

## Agent index

[`agent-index.json`](agent-index.json) restates the facts of this file for tools.
Update it when a gate or a named path changes, then run `python3 scripts/check_agent_index.py`.

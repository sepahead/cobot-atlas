# cobot-atlas

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img src="assets/logo-light.svg" width="180" alt="COBOT-ATLAS logo: a robotic arm transfers one mesh specimen between a source pad and worktable.">
  </picture>
</p>

**A synthetic 3D mesh and Gaussian splat dataset for collaborative robot simulation, manipulation research, and embodied AI.**

<p align="center">
<a href="https://doi.org/10.57967/hf/9199"><img src="https://img.shields.io/badge/Dataset_DOI-10.57967%2Fhf%2F9199-FF6F00?style=flat-square&logo=huggingface&labelColor=FFE4B5" alt="Dataset DOI" height="28"></a>&nbsp;&nbsp;
<a href="https://doi.org/10.5281/zenodo.25641695"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25641695.svg" alt="Pipeline v1.1.0 DOI" height="28"></a>&nbsp;&nbsp;
<a href="https://doi.org/10.5281/zenodo.20697491"><img src="https://img.shields.io/badge/Zenodo_Concept_DOI-10.5281%2Fzenodo.20697491-1E5F74?style=flat-square" alt="Zenodo Concept DOI" height="28"></a>
</p>

`cobot-atlas` provides **2,008 unique 3D object instances** across `31` robotics categories (~37.2 GB total, MIT metadata license) where **every object ships as a glTF 2.0 Binary (GLB) mesh plus both 3D Gaussian splat formats** (`2,008` Niantic SPZ v2 + `2,008` PlayCanvas SOG v2 = **4,016 splat files**) spanning industrial components, geometric primitives, household items, YCB-inspired objects, robot hardware, and perception-robustness props for collaborative robot simulation, VLA training, real-time 3DGS viewers, and robotics benchmarking.

## Dataset (Hosted Exclusively on Hugging Face)

All 3D mesh binaries and Gaussian splats live on Hugging Face — **no `.glb`, `.spz`, `.sog`, or raw mesh files are archived in Zenodo releases** (excluded via `.gitattributes` `export-ignore`, zero Git LFS):

**[torusprime/cobot-atlas](https://huggingface.co/datasets/torusprime/cobot-atlas)** — 2,008 unique GLB meshes, 2,008 SPZ v2 splats, 2,008 SOG v2 splats, ~37.2 GB, MIT license.

- **DOI-pinned initial cloud deposit (`v1.0.0`):** revision [`425eef2`](https://huggingface.co/datasets/torusprime/cobot-atlas/commit/425eef202822dcbcdc52440b2c7f986cbd41d5dd) ([`10.57967/hf/9199`](https://doi.org/10.57967/hf/9199))
- **Repaired + deduplicated + Gaussian splat release (`v1.1.0` on `main`, revision [`edbc6bd`](https://huggingface.co/datasets/torusprime/cobot-atlas/commit/edbc6bd288a385671ab6f96403a4d62b248895e0)):** builds on GLB repair commit [`4c903b3`](https://huggingface.co/datasets/torusprime/cobot-atlas/commit/4c903b3738eb4c67b628f1d44d31f5d0b8be3443) — preserves the single dataset entry and cumulative HF downloads, SHA-256 deduplicates all 15 exact cross-category copies and unifies all **2,008 unique objects** under `data/<category>/<id>/<id>.{glb,spz,sog}` (explicit `uid: "<category>/<id>"`, 100% aligned with `meshes.json` and `categories.json`), repairs **96 defective or misoriented unique objects** via 84 deterministic procedural PBR builders, 7 self-contained local Apple Silicon `Qwen-Image-2.1` → `TRELLIS.2-4B` reconstructions (`scripts/local/`), and 5 debris-pruned/verified repairs, and adds both `.spz` (verified live in `@sparkjsdev/spark@2.4.0`) and `.sog` (verified live in `playcanvas@2.25.0` & `@sparkjsdev/spark@2.4.0`) Gaussian splats for every object.

| Category | Unique Objects | Examples |
|----------|---------------:|----------|
| Industrial | 734 | ICs, connectors, bearings, gears, motors, sensors, fasteners |
| Primitives | 220 | Cubes, spheres, cylinders, cones, tori in various colors |
| Household | 178 | Kitchen utensils, containers, bottles, mugs, bowls, furniture |
| Manipulation | 156 | Stacking blocks, peg-in-hole boards, Hanoi tower, shape sorters |
| Robotics | 88 | Robot arms, parallel/dexterous grippers, depth cameras, mobile bases |
| YCB-inspired | 72 | Mustard bottle, spam can, cracker box, bowls, cups |
| Food | 66 | Fruits, vegetables, prepared items |
| + 24 more | 494 | Fabric, tools, toys, vehicles, lab equipment, calibration, occluders, transparent solids |
| **Total** | **2,008** | *2,008 unique GLB + 2,008 SPZ v2 + 2,008 SOG v2 files* |

### How it works (online & local offline)

<p align="center">
  <a href="assets/pipeline.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/pipeline-dark.svg">
    <img src="assets/pipeline.svg" width="860" alt="End-to-end cobot-atlas pipeline diagram showing object recipes and optional local AI prompt helper, three 3D creation paths (online cloud baseline, local exact geometry, local offline Apple Silicon AI), automatic checks plus optional AI visual inspector, and dual-format Hugging Face release (GLB meshes and paired SPZ/SOG Gaussian splats) separated from GitHub/Zenodo code.">
  </picture>
  </a>
</p>

<p align="center"><a href="https://raw.githubusercontent.com/sepahead/cobot-atlas/main/assets/figures/pipeline.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a></p>

### Representative meshes

<p align="center">
  <a href="assets/gallery.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gallery-dark.svg">
    <img src="assets/gallery.svg" width="860" alt="Forty-two cobot-atlas meshes rendered in a uniform studio view from repaired revision 4c903b3 (v1.1.0), six for each of seven robotics roles: robots and platforms, industrial components, tools, manipulation benchmarks, everyday objects, perception and calibration, and scenes and primitives.">
  </picture>
  </a>
</p>

<p align="center"><a href="https://raw.githubusercontent.com/sepahead/cobot-atlas/main/assets/figures/gallery.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a></p>

Each mesh was checked against its SHA-256 digest and rendered with three.js (`0.188.0`) under
one uniform light rig and camera from repaired revision `4c903b3` (`v1.1.0`). Each render is scaled to
fill its tile, so physical sizes are not comparable across tiles.

### Coverage for robotics tasks

<p align="center">
  <a href="assets/coverage.svg">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/coverage-dark.svg">
    <img src="assets/coverage.svg" width="860" alt="Bar chart of manifest records by robotics role and category, and a table of eight manipulation tasks with the records that serve each task and suggested additions.">
  </picture>
  </a>
</p>

<p align="center"><a href="https://raw.githubusercontent.com/sepahead/cobot-atlas/main/assets/figures/coverage.png"><img src="assets/zoom.svg" alt="Zoom in" width="100" height="28"></a></p>

Task counts match categories and identifier prefixes, so one record can serve several
tasks. Suggested additions name object classes that the atlas does not yet contain.

## Repository Structure

This repository holds the **generation pipelines, manifests, tests, figures, and arXiv dataset descriptor** (no mesh binaries in releases):

```
scripts/
├── local/                 — Offline Apple Silicon pipeline (procedural PBR + Qwen/TRELLIS + oMLX Agentic QA)
├── cloud/                 — Historical cloud-API batch scripts (initial deposit 425eef2)
└── check_agent_index.py   — Agent index verification gate
tests/                     — Offline unit tests for scripts/local/
requirements-local.txt     — Exact Apple Silicon & omlx==0.8.9 runtime pins
manifests/                 — Category generation manifests (frozen provenance)
paper/                     — Ready-to-upload arXiv LaTeX descriptor & PDF figures
assets/                    — Studio gallery & task-coverage SVGs and logos
docs/                      — Documentation and prompt reference
```

### Local Offline Pipeline (Apple Silicon + optional `omlx==0.8.9`)

See [`scripts/local/README.md`](scripts/local/README.md) and [`requirements-local.txt`](requirements-local.txt) for exact environment pins (`omlx==0.8.9`, `Qwen4-35B-A3B-oQ4e-mtp`, `Qwen-Image-2.1`, `TRELLIS.2-4B`, `BiRefNet`, optional `chandra-ocr-2-8bit-mlx` & `LocateAnything-3B-bf16`).

```bash
# Preview deterministic route & prompt planning offline
python3 scripts/local/run_local_pipeline.py \
  --dry-run --ids calibration_charuco_board bell_jar gripper_shadow_hand

# Build deterministic procedural PBR GLBs (calibration, occluders, markers, glass, dodecahedron)
python3 scripts/local/procedural_builders.py \
  --ids calibration_charuco_board bell_jar distractor_colorful \
  --out-dir outputs_local/procedural

# Optional: enable local oMLX LLM prompt planning & 3-stage Agentic Vision QA
python3 scripts/local/run_local_pipeline.py \
  --ids mug_tilted_red --prompt-mode hybrid --vlm-qa

# Run offline unit tests
python3 -m unittest discover -s tests -v
```

## Sister Project

**[relief-atlas](https://github.com/sepahead/relief-atlas)** — Local and cloud synthetic 3D pipeline (meshes & Gaussian splats) for disaster relief, humanitarian aid, and civil protection (Germany DRK/THW/Feuerwehr, EU Civil Protection, Ukraine recovery, global disaster response).

## Citation

**3D Mesh Dataset (Hugging Face):**

```bibtex
@misc{mahmoudian2026cobotatlas,
  author       = {Mahmoudian, Sepehr},
  title        = {cobot-atlas: A Synthetic 3D Mesh Dataset for Collaborative Robot Simulation},
  year         = {2026},
  url          = {https://huggingface.co/datasets/torusprime/cobot-atlas},
  doi          = {10.57967/hf/9199},
  publisher    = {Hugging Face}
}
```

**Generation Pipeline & Manifests (Zenodo Software Archive — zero GLB files):**

```bibtex
@software{mahmoudian2026cobotatlas_code,
  author    = {Mahmoudian, Sepehr},
  title     = {cobot-atlas: Generation Pipeline for a Synthetic 3D Mesh and Gaussian Splat Dataset for Collaborative Robot Simulation},
  version   = {1.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25641695},
  url       = {https://doi.org/10.5281/zenodo.25641695}
}
```
*(All-versions Zenodo concept DOI: `10.5281/zenodo.20697491`.)*

## License

MIT

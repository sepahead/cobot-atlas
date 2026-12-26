# cobot-atlas — Documentation

`cobot-atlas` is a synthetic 3D asset dataset of **2,008 SHA-256-unique glTF 2.0 Binary (GLB) meshes**
and **4,016 paired 3D Gaussian splats** (`2,008` Niantic SPZ v2 + `2,008` PlayCanvas SOG v2;
2,008 manifest records with globally unique `<category>/<id>` UIDs across 31 categories,
~37.2 GB total, MIT License) hosted on Hugging Face
([`torusprime/cobot-atlas`](https://huggingface.co/datasets/torusprime/cobot-atlas),
DOI `10.57967/hf/9199`, release `v1.1.0`) for collaborative robot simulation, manipulation
research, real-time 3DGS viewers, and embodied AI benchmarking.

All 3D mesh and Gaussian splat binaries live exclusively on Hugging Face (zero Git LFS).
This repository archives the generation pipelines, category manifests, automated tests,
studio figures, and arXiv dataset descriptor (with `outputs/`, `*.glb`, `*.spz`, `*.sog`,
and `*.splat` excluded from release archives via `.gitattributes`).

## Repository Structure

```
cobot-atlas/
├── README.md                  # Dataset overview, figures, usage, and citation
├── AGENTS.md                  # Repository operating contract
├── agent-index.json           # Machine-readable repository index
├── CITATION.cff               # Canonical citation metadata (ORCID + DOIs)
├── .zenodo.json               # Zenodo software release metadata (zero mesh/splat binaries)
├── .gitattributes             # Excludes outputs/, *.glb, *.spz, *.sog, *.splat (no Git LFS)
├── requirements-local.txt     # Exact Apple Silicon + omlx==0.8.9 runtime pins
├── assets/                    # Studio gallery & task-coverage SVGs and logos
├── paper/                     # Ready-to-upload arXiv LaTeX descriptor & PDF figures
├── docs/
│   ├── README.md              # This file
│   └── PROMPTS_REFERENCE.md   # Reference prompt catalog
├── manifests/                 # Category generation manifests (frozen provenance)
├── scripts/
│   ├── check_agent_index.py   # Agent index validation gate
│   ├── local/                 # Offline Apple Silicon pipeline (procedural + Qwen/TRELLIS + oMLX QA)
│   └── cloud/                 # Historical cloud-API batch scripts (initial deposit 425eef2)
├── tests/
│   └── test_local_pipeline.py # Offline unit tests for scripts/local/
└── outputs/                   # Frozen raw historical outputs (excluded from release zips)
```

## Local Pipeline (Recommended)

See [`../scripts/local/README.md`](../scripts/local/README.md) for the offline Apple Silicon
workflow combining:
- **84 deterministic procedural PBR object identifiers** (`procedural_builders.py` +
  `procedural_repairs.py`: OpenCV-verified ChArUco/ArUco calibration targets, freestanding
  occluders, beveled directional/zone markers, transmissive/frosted solids, maple alphabet
  blocks `A–Z`, flat BGA packages, rounded dice, geometric primitives, blown-glass bell jar,
  12-face beveled dodecahedron, smooth-normal Shadow Dexterous Hand, desktop calculator,
  photograph print, heart pendant, and 5 mm green LED),
- **Self-contained local neural synthesis** (`Qwen-Image-2.1` + standalone `matting.py`
  BiRefNet/chroma matting → `trellis_runtime.py` `TRELLIS.2-4B` `1024_cascade` with welded
  floating-debris pruning),
- **Deterministic regular-lattice Gaussian splat export** (`splat_export.py`: SPZ v2 gzip
  verified in `@sparkjsdev/spark@2.4.0` + SOG v2 lossless WebP verified in
  `playcanvas@2.25.0` and `@sparkjsdev/spark@2.4.0`),
- **Autonomous long-running execution** (deterministic-by-default SHA-256 seeding with
  auditable `--non-deterministic` opt-in, cross-category SHA-256 deduplication, zero-GPU
  floating-debris pruning, QA-feedback prompt adaptation, and atomic checkpoints),
- **Optional local `omlx==0.8.9` LLM prompt planner** (`--prompt-mode hybrid|llm`), and
- **3-stage Agentic Vision + deterministic geometry QA** (`Qwen4-35B-A3B-oQ4e-mtp`,
  plus optional `chandra-ocr-2-8bit-mlx` and `LocateAnything-3B-bf16` cross-checks).

```bash
# Plan routes and prompts offline
python3 scripts/local/run_local_pipeline.py \
  --dry-run --ids calibration_charuco_board bell_jar gripper_shadow_hand

# Run offline unit tests
python3 -m unittest discover -s tests -v
```

## Historical Cloud Pipeline

The cloud-hosted batch generation scripts used for initial deposit revision `425eef2` live
in [`../scripts/cloud/`](../scripts/cloud/README.md).

## License

MIT License.

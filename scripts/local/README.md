# Local Apple Silicon Pipeline (`scripts/local/`)

Self-contained offline generation, repair, and multi-stage QA pipeline for `cobot-atlas`
(pinned runtime dependencies in [`../../requirements-local.txt`](../../requirements-local.txt)).

## Architecture

```
manifest / item ID
   │
   ▼
prompt_builder.py  ─── deterministic robotics rules (default)
   │                   or optional oMLX LLM planner (--prompt-mode hybrid|llm)
   ├── exact calibration / occluders / markers / glass / letter blocks / BGA / dice / primitives / shadow_hand
   │      ▼
   │   procedural_builders.py + procedural_repairs.py ──▶ atomic Y-up PBR GLB (84 object IDs / 85 keys)
   │
   └── complex articulated / household / industrial objects
          ▼
       local_workers.py (render-ref)    ──▶ Qwen-Image-2.1 + BiRefNet RGBA PNG
          ▼
       local_workers.py (decode-mesh)   ──▶ TRELLIS.2-4B (1024_cascade) Y-up GLB
          │
          ├──▶ splat_export.py  ──▶ 150k-surfel Gaussian splats:
          │                         .spz (SPZ v2 gzip — SparkJS 0.1–2.4+, Niantic, CREBAIN, Melkor)
          │                         .sog (SOG v2 WebP — PlayCanvas 2.25+ / SuperSplat & SparkJS 2.4+)
          ▼
       vlm_qa.py  ──▶ Deterministic oracles (glTF alignment, minimax detached-island,
                      base stability, mirror symmetry, OpenCV ChArUco/ArUco)
                  ──▶ Optional 3-stage Agentic Vision via oMLX 0.8.9:
                        Stage 1: 6-angle turnaround critique (render_multiview.mjs)
                        Stage 2: Active 2x zoom-crop reinspection of flagged regions
                        Stage 3: Optional OCR (chandra-ocr-2-8bit-mlx) &
                                 part-grounding (LocateAnything-3B-bf16) cross-checks
```

## Module Guide

| File | Responsibility |
| --- | --- |
| `run_local_pipeline.py` | Autonomous CLI orchestrator (`--all`, `--dry-run`, `--runtime-dir`, `--prompt-mode`, `--vlm-qa`, `--export-splats`, `--non-deterministic`, SHA-256 dedup & self-healing retries) |
| `local_workers.py` | Isolated typed subprocess workers (`render-ref`, `decode-mesh`) with atomic writes |
| `matting.py` | Self-contained BiRefNet + chroma-hysteresis studio RGBA matting |
| `trellis_runtime.py` | Self-contained Apple Silicon MPS patches, RGBA cleanup, void-albedo sanitizer, detached-debris pruner, and GLB baker |
| `procedural_builders.py` | Pure-function registry (`BUILDERS`) for deterministic PBR GLB assets (calibration, occluders, markers, glass, Shadow Hand) |
| `procedural_repairs.py` | Extended deterministic PBR builders (letter blocks A–Z, flat BGA packages, dice, primitives, calculator, photo, heart, LED) |
| `splat_export.py` | Deterministic regular-lattice 2D-surfel GLB → `.spz` v2 + `.sog` v2 + `.splat` exporter |
| `prompt_builder.py` | Deterministic route/prompt planner + optional `omlx` LLM prompt synthesis |
| `omlx_client.py` | Zero-dependency OpenAI-compatible HTTP client for local `omlx==0.8.9` |
| `vlm_qa.py` | Deterministic geometry/OpenCV oracles + 3-stage Agentic Vision defect critic |
| `render_multiview.mjs` | 6-angle studio turnaround renderer (`three==0.188.0`, `playwright==1.62.1`) |

## Quick Start

```bash
# 1. Inspect route & prompt planning offline (no GPU or oMLX required)
python3 scripts/local/run_local_pipeline.py \
  --dry-run --ids calibration_charuco_board bell_jar gripper_shadow_hand

# 2. Build deterministic procedural PBR assets directly
python3 scripts/local/procedural_builders.py \
  --ids calibration_charuco_board bell_jar distractor_colorful \
  --out-dir outputs_local/procedural

# 3. Optional: enable local oMLX (omlx==0.8.9, Qwen4-35B-A3B-oQ4e-mtp), splats, or stochastic sampling
omlx serve --port 8000
python3 scripts/local/run_local_pipeline.py \
  --ids mug_tilted_red --prompt-mode hybrid --vlm-qa --export-splats
# Pass --non-deterministic for exploratory random seeds (realized seed is still logged)

# 4. Run offline unit tests
python3 -m unittest discover -s tests -v
```

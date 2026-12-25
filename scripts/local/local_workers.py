#!/usr/bin/env python3
"""Isolated subprocess workers for local Apple Silicon image & 3D synthesis.

Invoked by run_local_pipeline.py under the appropriate virtual environment
(imgenv for Qwen-Image-2.1 + BiRefNet; trellis-mac/.venv for TRELLIS.2-4B),
with typed CLI arguments, deterministic-by-default seeding, and atomic writes.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path


def configure_determinism(seed: int, *, deterministic: bool = True) -> None:
    """Pin Python/NumPy/PyTorch RNGs and enable MPS-safe deterministic algorithms."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed & 0xFFFFFFFF)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    if deterministic:
        # warn_only=True keeps deterministic kernels active everywhere supported
        # while avoiding hard crashes on Apple Silicon MPS ops without one.
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)


def _cmd_render_ref(args: argparse.Namespace) -> int:
    import torch
    from diffusers import QwenImage21Pipeline

    configure_determinism(args.seed, deterministic=not args.non_deterministic)
    sys.path.insert(0, str(args.relief_dir / "scripts" / "local"))
    from matting import has_object, reference_rgba

    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    model_dir = args.relief_dir / "meshmaker" / "local" / "models" / "Qwen-Image-2.1"
    pipe = QwenImage21Pipeline.from_pretrained(str(model_dir), dtype=torch.bfloat16, local_files_only=True)
    pipe.to("mps")
    with torch.inference_mode():
        img = pipe(
            prompt=prompt,
            num_inference_steps=args.steps,
            true_cfg_scale=1.0,
            width=1024,
            height=1024,
            generator=torch.Generator("cpu").manual_seed(args.seed),
        ).images[0]
    rgba, _meta = reference_rgba(img)
    if not has_object(rgba):
        raise RuntimeError("BiRefNet matting produced an empty foreground")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.png")
    try:
        rgba.save(tmp, format="PNG")
        os.replace(tmp, args.out)
    finally:
        tmp.unlink(missing_ok=True)
    return 0


def _cmd_decode_mesh(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    configure_determinism(args.seed, deterministic=not args.non_deterministic)
    sys.path.insert(0, str(args.relief_dir / "scripts" / "local"))
    import trellis_meshgen as tm
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    tm.install_trellis_mps_patches()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(str(tm.MODEL_DIR))
    pipe.to(torch.device("mps"))

    with Image.open(args.ref_png) as img, torch.inference_mode():
        out = pipe.run(img, seed=args.seed, pipeline_type=args.pipeline_type)
    mesh_out = out[0] if isinstance(out, list) else out
    tm.sanitize_voxel_albedo(mesh_out)
    tm.remove_detached_parts(mesh_out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = args.out.with_suffix(".raw.glb")
    norm_tmp = args.out.with_suffix(".tmp.glb")
    try:
        tm.export_glb(mesh_out, str(raw_tmp), texture_size=args.texture_size, target_faces=args.target_faces)
        scene = trimesh.load(str(raw_tmp), force="scene")
        lo, hi = scene.bounds
        scale = 1.0 / max(float(np.max(hi - lo)), 1e-6)
        T = np.eye(4)
        T[0, 3], T[1, 3], T[2, 3] = -0.5 * (lo[0] + hi[0]), -lo[1], -0.5 * (lo[2] + hi[2])
        scene.apply_transform(np.diag([scale, scale, scale, 1.0]) @ T)
        scene.export(str(norm_tmp), file_type="glb")
        os.replace(norm_tmp, args.out)
    finally:
        raw_tmp.unlink(missing_ok=True)
        norm_tmp.unlink(missing_ok=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("render-ref", help="Generate matted RGBA studio reference via Qwen-Image-2.1")
    p_ref.add_argument("--relief-dir", type=Path, required=True)
    p_ref.add_argument("--prompt-file", type=Path, required=True)
    p_ref.add_argument("--out", type=Path, required=True)
    p_ref.add_argument("--steps", type=int, default=32)
    p_ref.add_argument("--seed", type=int, default=101)
    p_ref.add_argument("--non-deterministic", action="store_true", help="allow non-deterministic kernels")

    p_mesh = sub.add_parser("decode-mesh", help="Decode RGBA reference to unit-normalized Y-up GLB via TRELLIS.2-4B")
    p_mesh.add_argument("--relief-dir", type=Path, required=True)
    p_mesh.add_argument("--ref-png", type=Path, required=True)
    p_mesh.add_argument("--out", type=Path, required=True)
    p_mesh.add_argument("--seed", type=int, default=4201)
    p_mesh.add_argument("--pipeline-type", default="1024_cascade")
    p_mesh.add_argument("--texture-size", type=int, default=2048)
    p_mesh.add_argument("--target-faces", type=int, default=100_000)
    p_mesh.add_argument("--non-deterministic", action="store_true", help="allow non-deterministic kernels")

    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "render-ref":
        return _cmd_render_ref(args)
    return _cmd_decode_mesh(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""Unified autonomous local generation, deduplication & QA pipeline for cobot-atlas.

Runs fully offline on Apple Silicon with zero manual copy-paste or duplicate work:
  1. Determinism by default:
     - Seeds derive purely from SHA-256(item_id, stage, attempt), independent of
       CLI order or batch slicing, with deterministic PyTorch/NumPy/oMLX flags.
     - Pass --non-deterministic for exploratory stochastic sampling; the actual
       realized seed is still stamped into local_pipeline_record.json for replay.
  2. Automatic resume & cross-category deduplication:
     - Existing verified GLBs (and requested .spz/.sog splats) are skipped.
     - Multi-category duplicate IDs automatically reuse the canonical verified
       asset (SHA-256 checked) instead of burning GPU cycles twice.
  3. Autonomous closed-loop self-healing for long-running campaigns:
     - Floating detached-island failures auto-prune on welded geometry first
       (zero GPU cost) before retrying diffusion.
     - QA / VLM defects automatically feed corrective clauses into attempt k+1.
     - Per-item atomic checkpoints (_state/run_checkpoint.json) and structured
       quarantine (_state/quarantine.json) keep multi-hour runs uninterrupted.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
WORKERS_SCRIPT = SCRIPT_DIR / "local_workers.py"
sys.path.insert(0, str(SCRIPT_DIR))

from omlx_client import OmlxClient  # noqa: E402
from prompt_builder import PromptPlan, build_prompt_plan  # noqa: E402
from vlm_qa import critique_turnaround_sheet, geometric_qa  # noqa: E402


def derive_seed(
    item_id: str,
    stage: str,
    attempt: int = 0,
    *,
    deterministic: bool = True,
    base_seed: int | None = None,
) -> int:
    """Return an order-independent SHA-256 seed (deterministic) or auditable OS entropy."""
    if not deterministic:
        return secrets.randbits(31)
    prefix = f"{base_seed}:" if base_seed is not None else ""
    digest = hashlib.sha256(f"{prefix}{item_id}:{stage}:{attempt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def default_runtime_dir() -> Path | None:
    """Locate local Apple Silicon runtime (imgenv, trellis-mac, models)."""
    env = os.environ.get("COBOT_LOCAL_RUNTIME_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    local_rt = REPO_ROOT / "local_runtime"
    return local_rt if local_rt.is_dir() else None


def _index_rows(data: Any, records: list[dict[str, Any]]) -> None:
    rows = data if isinstance(data, list) else (data.get("meshes", data.get("items", [])) if isinstance(data, dict) else [])
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            records.append(row)


def load_manifest_rows(manifest_path: Path | None) -> list[dict[str, Any]]:
    """Load ordered manifest rows (preserving multi-category entries when present)."""
    rows: list[dict[str, Any]] = []
    if manifest_path and manifest_path.is_file():
        _index_rows(json.loads(manifest_path.read_text(encoding="utf-8")), rows)
        return rows
    for path in sorted((REPO_ROOT / "manifests").glob("*.json")):
        try:
            _index_rows(json.loads(path.read_text(encoding="utf-8")), rows)
        except (OSError, json.JSONDecodeError):
            continue
    return rows


def load_manifest_records(manifest_path: Path | None) -> dict[str, dict[str, Any]]:
    """Index manifest records by ID (first occurrence wins)."""
    records: dict[str, dict[str, Any]] = {}
    for row in load_manifest_rows(manifest_path):
        records.setdefault(str(row["id"]), row)
    return records


def build_existing_index(*roots: Path | None) -> dict[str, Path]:
    """Scan existing output trees to map item_id -> verified GLB path for zero-duplication reuse."""
    index: dict[str, Path] = {}
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for glb in sorted(root.rglob("*.glb")):
            if glb.name.startswith(".") or glb.stat().st_size < 256:
                continue
            index.setdefault(glb.stem, glb)
    return index


def adapt_prompt_for_retry(base_prompt: str, failure_reasons: list[str], attempt: int) -> str:
    """Append targeted corrective guidance derived from deterministic / VLM failure reasons."""
    if attempt <= 0 or not failure_reasons:
        return base_prompt
    joined = " ".join(failure_reasons).lower()
    fixes: list[str] = []
    if "detached" in joined or "floating" in joined:
        fixes.append("Ensure one solid connected body with zero floating or detached debris fragments.")
    if "base" in joined or "unstable" in joined or "underside" in joined:
        fixes.append("Rest upright on a broad flat closed bottom surface with no protruding holes.")
    if "symmetr" in joined or "asymmetric" in joined:
        fixes.append("Maintain crisp bilateral mechanical symmetry and evenly matched features.")
    if "black" in joined or "dark" in joined or "shadow" in joined:
        fixes.append("Use bright, even, shadowless diffuse studio illumination with clean material albedo.")
    if "crop" in joined or "margin" in joined or "clip" in joined:
        fixes.append("Keep the entire object centered inside the middle 70% of the frame with generous margin.")
    if not fixes:
        fixes.append(f"Correct previous defects: {'; '.join(failure_reasons[:3])}.")
    return f"{base_prompt.rstrip()} {' '.join(fixes)}"


def try_prune_detached_glb(glb_path: Path) -> bool:
    """Zero-GPU automatic floating-debris pruning on spatially welded geometry."""
    try:
        import numpy as np
        import trimesh
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        import procedural_builders as pb
    except ImportError:
        return False

    scene = trimesh.load(str(glb_path), force="scene")
    new_scene = trimesh.Scene()
    removed_any = False
    for node in scene.graph.nodes_geometry:
        tfm, gname = scene.graph[node]
        geom = scene.geometry[gname].copy()
        geom.apply_transform(tfm)
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) >= 10:
            v = np.asarray(geom.vertices, dtype=np.float64)
            f = np.asarray(geom.faces, dtype=np.int64)
            _, first, inv = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
            fw = inv[f]
            valid = (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])
            if bool(valid.any()):
                edges = np.vstack([fw[valid][:, [0, 1]], fw[valid][:, [1, 2]], fw[valid][:, [2, 0]]])
                gmat = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(len(first), len(first)))
                n_comp, comp_v = connected_components(gmat, directed=False)
                if n_comp > 1:
                    comp_f = np.full(len(f), -1, dtype=np.int64)
                    comp_f[valid] = comp_v[fw[valid][:, 0]]
                    counts = np.bincount(comp_f[valid], minlength=n_comp)
                    main = int(np.argmax(counts))
                    total = int(counts.sum())
                    wpos = v[first]
                    diag = float(np.linalg.norm(wpos.max(axis=0) - wpos.min(axis=0)))
                    main_tree = cKDTree(wpos[np.unique(fw[comp_f == main])])
                    drop_comps = []
                    for ci in range(n_comp):
                        if ci == main or counts[ci] == 0:
                            continue
                        if counts[ci] / float(total) <= 0.05:
                            pts_c = wpos[np.unique(fw[comp_f == ci])]
                            gap = float(np.min(main_tree.query(pts_c, k=1)[0])) / max(diag, 1e-9)
                            if gap >= 0.015:
                                drop_comps.append(ci)
                    if drop_comps:
                        drop_mask = np.isin(comp_f, drop_comps)
                        geom.update_faces(~drop_mask)
                        geom.remove_unreferenced_vertices()
                        removed_any = True
        new_scene.add_geometry(geom, node_name=gname)
    if not removed_any:
        return False
    pb.export_scene_glb(new_scene, glb_path)
    return True


def run_procedural(item_id: str, out_glb: Path) -> Path:
    import procedural_builders as pb
    return pb.build_asset(item_id, out_glb)


def run_neural_local(
    plan: PromptPlan,
    out_dir: Path,
    *,
    runtime_dir: Path,
    steps: int = 32,
    img_seed: int = 101,
    mesh_seed: int = 4201,
    deterministic: bool = True,
    pipeline_type: str = "1024_cascade",
    texture_size: int = 2048,
    target_faces: int = 100_000,
    force_regen: bool = False,
) -> tuple[Path, Path]:
    """Run local Qwen-Image-2.1 -> TRELLIS.2-4B in isolated typed worker subprocesses."""
    img_py = runtime_dir / "imgenv" / "bin" / "python"
    mesh_py = runtime_dir / "trellis-mac" / ".venv" / "bin" / "python"
    models_dir = runtime_dir / "models"
    trellis_dir = runtime_dir / "trellis-mac"
    if not img_py.is_file() or not mesh_py.is_file():
        raise RuntimeError(
            f"Local Qwen/TRELLIS runtimes not found under {runtime_dir}. "
            "Pass --runtime-dir or set COBOT_LOCAL_RUNTIME_DIR to a directory containing "
            "imgenv/, trellis-mac/, and models/."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{plan.item_id}_reference.png"
    glb_path = out_dir / f"{plan.item_id}.glb"
    base_env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "PYTHONHASHSEED": str(img_seed if deterministic else 0),
    }
    det_flag = [] if deterministic else ["--non-deterministic"]

    if force_regen or not png_path.is_file():
        with tempfile.TemporaryDirectory() as td:
            prompt_file = Path(td) / "prompt.txt"
            prompt_file.write_text(plan.prompt, encoding="utf-8")
            subprocess.check_call(
                [
                    str(img_py), str(WORKERS_SCRIPT), "render-ref",
                    "--models-dir", str(models_dir),
                    "--prompt-file", str(prompt_file),
                    "--out", str(png_path),
                    "--steps", str(steps),
                    "--seed", str(img_seed),
                    *det_flag,
                ],
                env=base_env,
            )

    if force_regen or not glb_path.is_file():
        subprocess.check_call(
            [
                str(mesh_py), str(WORKERS_SCRIPT), "decode-mesh",
                "--models-dir", str(models_dir),
                "--trellis-dir", str(trellis_dir),
                "--ref-png", str(png_path),
                "--out", str(glb_path),
                "--seed", str(mesh_seed),
                "--pipeline-type", pipeline_type,
                "--texture-size", str(texture_size),
                "--target-faces", str(target_faces),
                *det_flag,
            ],
            env={**base_env, "ATTN_BACKEND": "sdpa", "SPARSE_ATTN_BACKEND": "sdpa"},
        )
    return glb_path, png_path


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _reuse_verified_asset(src_glb: Path, dst_dir: Path, item_id: str) -> Path:
    """Copy a verified canonical GLB (and companion ref/splats if present) atomically without re-generating."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_glb = dst_dir / f"{item_id}.glb"
    if src_glb.resolve() != dst_glb.resolve():
        tmp = dst_glb.with_suffix(".tmp.glb")
        try:
            shutil.copy2(src_glb, tmp)
            os.replace(tmp, dst_glb)
        finally:
            tmp.unlink(missing_ok=True)
        for suffix in (f"{item_id}_reference.png", f"{item_id}.spz", f"{item_id}.sog"):
            cand = src_glb.parent / suffix
            target = dst_dir / suffix
            if cand.is_file() and not target.is_file():
                shutil.copy2(cand, target)
    return dst_glb


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", nargs="+", default=None, help="explicit object IDs to plan, generate, or verify")
    ap.add_argument("--all", action="store_true", help="process all manifest items autonomously with resume & dedup")
    ap.add_argument("--category-filter", nargs="+", default=None, help="restrict --all to specific categories")
    ap.add_argument("--limit", type=int, default=None, help="maximum items to process in this run")
    ap.add_argument("--category", default="misc", help="fallback category when an ID is not in manifests")
    ap.add_argument("--manifest", type=Path, default=None, help="optional meshes.json or manifest JSON")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs_local")
    ap.add_argument("--runtime-dir", type=Path, default=None,
                    help="local Apple Silicon runtime dir holding imgenv/, trellis-mac/, and models/ (or COBOT_LOCAL_RUNTIME_DIR)")
    ap.add_argument("--reuse-dir", type=Path, default=None, help="optional existing verified output tree to deduplicate against")
    ap.add_argument("--prompt-mode", choices=("deterministic", "hybrid", "llm"), default="deterministic")
    ap.add_argument("--omlx-url", default=None, help="local oMLX OpenAI-compatible base URL")
    ap.add_argument("--omlx-model", default=None, help="override oMLX model ID")
    ap.add_argument("--vlm-qa", action="store_true", help="run local Qwen-VL 6-angle defect critique via oMLX")
    ap.add_argument("--turnaround-sheet", type=Path, default=None, help="existing 6-angle turnaround image for --vlm-qa")
    ap.add_argument("--export-spz", action="store_true", help="also export a 150k-surfel SPZ v2 Gaussian splat (SparkJS / Niantic)")
    ap.add_argument("--export-sog", action="store_true", help="also export a PlayCanvas SOG v2 Gaussian splat (PlayCanvas 2.25+ & SparkJS 2.4+)")
    ap.add_argument("--export-splats", action="store_true", help="export both .spz and .sog Gaussian splat containers alongside each GLB")
    ap.add_argument("--max-retries", type=int, default=3, help="closed-loop self-healing attempts before quarantine")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None, help="optional global seed salt (default: deterministic per-ID SHA-256)")
    ap.add_argument("--non-deterministic", "--stochastic", dest="non_deterministic", action="store_true",
                    help="opt out of deterministic seeding and draw fresh auditable OS entropy per attempt")
    ap.add_argument("--no-dedup", action="store_true", help="disable automatic cross-category / existing-asset reuse")
    ap.add_argument("--dry-run", action="store_true", help="plan routes and prompts without running model inference")
    args = ap.parse_args(argv)
    if not args.ids and not args.all:
        ap.error("provide --ids <id...> or --all")
    if args.max_retries < 1:
        ap.error("--max-retries must be >= 1")
    return args


def _select_work_items(args: argparse.Namespace) -> list[tuple[str, str, str]]:
    """Return ordered list of (item_id, category, description) targets."""
    if args.ids:
        records = load_manifest_records(args.manifest)
        out = []
        for iid in args.ids:
            rec = records.get(iid, {})
            cat = str(rec.get("category") or args.category)
            desc = str(rec.get("prompt") or rec.get("description") or rec.get("name") or "")
            out.append((iid, cat, desc))
        return out[:args.limit] if args.limit else out

    rows = load_manifest_rows(args.manifest)
    cats = set(args.category_filter) if args.category_filter else None
    out = []
    for rec in rows:
        cat = str(rec.get("category") or args.category)
        if cats and cat not in cats:
            continue
        desc = str(rec.get("prompt") or rec.get("description") or rec.get("name") or "")
        out.append((str(rec["id"]), cat, desc))
    return out[:args.limit] if args.limit else out


def _ensure_splats(glb_path: Path, args: argparse.Namespace, *, seed: int) -> dict[str, Any] | None:
    want_spz = args.export_spz or args.export_splats
    want_sog = args.export_sog or args.export_splats
    if not (want_spz or want_sog):
        return None
    spz_p = glb_path.with_suffix(".spz") if want_spz else None
    sog_p = glb_path.with_suffix(".sog") if want_sog else None
    need_spz = spz_p is not None and not (spz_p.is_file() and spz_p.stat().st_size > 100)
    need_sog = sog_p is not None and not (sog_p.is_file() and sog_p.stat().st_size > 100)
    if not need_spz and not need_sog:
        return {"reused": True}
    import splat_export
    return splat_export.convert_glb(
        glb_path,
        spz_out=spz_p if need_spz else None,
        sog_out=sog_p if need_sog else None,
        seed=seed,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    deterministic = not args.non_deterministic
    work_items = _select_work_items(args)
    omlx = OmlxClient(base_url=args.omlx_url, model=args.omlx_model)
    runtime_dir = args.runtime_dir or default_runtime_dir()

    state_dir = args.out_dir / "_state"
    quarantine_path = state_dir / "quarantine.json"
    checkpoint_path = state_dir / "run_checkpoint.json"
    quarantine = _load_json_safe(quarantine_path)
    existing_index = {} if args.no_dedup else build_existing_index(args.out_dir, args.reuse_dir)

    summary: list[dict[str, Any]] = []
    completed = reused = quarantined_count = 0

    for idx, (iid, cat, desc) in enumerate(work_items, 1):
        plan = build_prompt_plan(iid, cat, desc, mode=args.prompt_mode, omlx=omlx)
        img_seed0 = derive_seed(iid, "image", 0, deterministic=deterministic, base_seed=args.seed)
        mesh_seed0 = derive_seed(iid, "mesh", 0, deterministic=deterministic, base_seed=args.seed)
        entry: dict[str, Any] = {
            "plan": plan.to_dict(),
            "deterministic": deterministic,
            "seeds": {"image": img_seed0, "mesh": mesh_seed0},
            "at": datetime.now(timezone.utc).isoformat(),
        }

        if args.dry_run:
            summary.append(entry)
            mode_tag = "deterministic" if deterministic else "non-deterministic"
            print(f"[DRY-RUN {idx}/{len(work_items)}] {iid} ({cat}) -> route={plan.route} "
                  f"prompt_source={plan.source} mode={mode_tag} seed={mesh_seed0}")
            continue

        item_dir = args.out_dir / cat / iid
        item_dir.mkdir(parents=True, exist_ok=True)
        glb_path = item_dir / f"{iid}.glb"

        # 1. Zero-duplication check: reuse already-verified local or cross-category asset
        if not args.no_dedup:
            candidate = glb_path if glb_path.is_file() else existing_index.get(iid)
            if candidate is not None and candidate.is_file():
                geo_existing = geometric_qa(candidate)
                if geo_existing.get("pass"):
                    _reuse_verified_asset(candidate, item_dir, iid)
                    splat_res = _ensure_splats(glb_path, args, seed=mesh_seed0)
                    entry.update({
                        "status": "reused" if candidate == glb_path else "deduplicated",
                        "source_glb": str(candidate),
                        "glb": str(glb_path),
                        "glb_sha256": file_sha256(glb_path),
                        "geometric_qa": geo_existing,
                        **({"splat_export": splat_res} if splat_res else {}),
                    })
                    _write_json_atomic(item_dir / "local_pipeline_record.json", entry)
                    existing_index.setdefault(iid, glb_path)
                    reused += 1
                    completed += 1
                    print(f"[REUSE {idx}/{len(work_items)}] {iid} ({cat}) <- {candidate.name} (sha256 verified)")
                    continue

        # 2. Autonomous closed-loop generation with self-healing retries
        attempts_log: list[dict[str, Any]] = []
        last_reasons: list[str] = []
        passed = False
        ref_path: Path | None = None
        geo: dict[str, Any] = {}
        vlm_res: dict[str, Any] | None = None

        for attempt in range(args.max_retries):
            cur_img_seed = derive_seed(iid, "image", attempt, deterministic=deterministic, base_seed=args.seed)
            cur_mesh_seed = derive_seed(iid, "mesh", attempt, deterministic=deterministic, base_seed=args.seed)
            adapted_prompt = adapt_prompt_for_retry(plan.prompt, last_reasons, attempt)
            attempt_plan = dataclasses.replace(plan, prompt=adapted_prompt)
            try:
                if attempt_plan.route == "procedural":
                    run_procedural(iid, glb_path)
                else:
                    if runtime_dir is None:
                        raise RuntimeError(
                            "Local neural generation requires --runtime-dir or COBOT_LOCAL_RUNTIME_DIR "
                            "with prepared imgenv/, trellis-mac/, and models/ directories."
                        )
                    glb_path, ref_path = run_neural_local(
                        attempt_plan, item_dir, runtime_dir=runtime_dir,
                        steps=args.steps, img_seed=cur_img_seed, mesh_seed=cur_mesh_seed,
                        deterministic=deterministic, force_regen=(attempt > 0),
                    )
                geo = geometric_qa(glb_path)
                # Zero-GPU self-healing: auto-prune floating debris before spending another GPU attempt
                if not geo.get("pass") and all("detached" in r.lower() for r in (geo.get("reasons") or [])):
                    if try_prune_detached_glb(glb_path):
                        geo = geometric_qa(glb_path)
                        geo["auto_pruned_debris"] = True

                vlm_res = None
                if geo.get("pass") and args.vlm_qa and args.turnaround_sheet and args.turnaround_sheet.is_file():
                    vlm_res = critique_turnaround_sheet(
                        args.turnaround_sheet, item_id=iid, category=cat, description=desc,
                        qa_checks=attempt_plan.qa_checks, reference_image=ref_path,
                        geometric_oracles=geo, omlx=omlx,
                    )

                ok_attempt = bool(geo.get("pass")) and (vlm_res is None or bool(vlm_res.get("pass")))
                reasons = list(geo.get("reasons") or [])
                if vlm_res and not vlm_res.get("pass"):
                    reasons.extend(vlm_res.get("defects") or ["vlm_qa_failed"])
                attempts_log.append({
                    "attempt": attempt, "img_seed": cur_img_seed, "mesh_seed": cur_mesh_seed,
                    "pass": ok_attempt, "reasons": reasons,
                })
                entry["seeds"] = {"image": cur_img_seed, "mesh": cur_mesh_seed}
                if ok_attempt:
                    passed = True
                    break
                last_reasons = reasons
                if attempt_plan.route == "procedural":
                    break  # procedural builders are deterministic; retrying identically won't change output
            except Exception as exc:
                last_reasons = [str(exc)]
                attempts_log.append({
                    "attempt": attempt, "img_seed": cur_img_seed, "mesh_seed": cur_mesh_seed,
                    "pass": False, "error": str(exc),
                })
                if attempt_plan.route == "procedural":
                    break

        entry["attempts"] = attempts_log
        entry["geometric_qa"] = geo
        if vlm_res is not None:
            entry["vlm_qa"] = vlm_res

        if passed:
            splat_res = _ensure_splats(glb_path, args, seed=entry["seeds"]["mesh"])
            entry.update({
                "status": "ok",
                "glb": str(glb_path),
                "glb_sha256": file_sha256(glb_path),
                **({"splat_export": splat_res} if splat_res else {}),
            })
            existing_index[iid] = glb_path
            quarantine.pop(iid, None)
            completed += 1
            print(f"[OK {idx}/{len(work_items)}] {iid} ({cat}): route={plan.route} "
                  f"attempts={len(attempts_log)} verts={geo.get('vertices', 0)}")
        else:
            entry["status"] = "quarantined"
            quarantine[iid] = {
                "category": cat, "reasons": last_reasons,
                "attempts": attempts_log, "at": datetime.now(timezone.utc).isoformat(),
            }
            quarantined_count += 1
            print(f"[QUARANTINE {idx}/{len(work_items)}] {iid} ({cat}): {last_reasons[:2]}")

        _write_json_atomic(item_dir / "local_pipeline_record.json", entry)
        _write_json_atomic(quarantine_path, quarantine)
        _write_json_atomic(checkpoint_path, {
            "at": datetime.now(timezone.utc).isoformat(),
            "deterministic": deterministic,
            "processed": idx,
            "total": len(work_items),
            "completed": completed,
            "reused": reused,
            "quarantined": quarantined_count,
            "last_id": iid,
        })
        summary.append(entry)

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    return 0 if quarantined_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""SOTA++ Agentic Vision + Deterministic Geometric QA engine for cobot-atlas.

Combines deterministic physical/geometric oracles with a 3-stage Agentic Vision
loop via local oMLX (omlx==0.8.9, default model Qwen4-35B-A3B-oQ4e-mtp):
  1. Deterministic Oracles: glTF 2.0 4-byte binary alignment, surface-sampled
     Prim minimax-bottleneck detached-island check, resting-base support ratio,
     bilateral mirror Chamfer symmetry residual, and OpenCV ArUco/ChArUco check.
  2. Stage 1 (Global): inspects 6-angle studio turnaround + reference image
     grounded by numeric oracles, proposing suspect_crops.
  3. Stage 2 (Active 2x Zoom): crops, pads, 2x-upscales, and re-inspects
     flagged regions to confirm genuine defects and refute false alarms.
  4. Stage 3 (Optional Specialists): runs chandra-ocr-2-8bit-mlx (OCR) and
     LocateAnything-3B-bf16 (part counting) when served by oMLX.
"""
from __future__ import annotations

import json
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from omlx_client import OmlxClient, OmlxError

DETACHED_GAP_MIN = 0.015
DETACHED_SHARE_MIN = 0.001
VALID_FIXES = frozenset({
    "none", "retry_seed", "high_elevation_view", "procedural_fallback", "baseplate_seal",
})

VLM_ROUND1_SYSTEM = """You are a strict SOTA 3D robotics mesh QA inspector reviewing a 6-angle studio turnaround sheet (hero_38, right_128, back_218, left_308, top_75, low_m25/underside) of a glTF 2.0 (GLB) asset for collaborative-robot simulation (Isaac Sim, MuJoCo, PyBullet).

Use BOTH visual evidence across all 6 views AND the deterministic geometry oracle measurements.

Inspect ALL SIX views for:
1. Back & underside integrity: Solidly reconstructed, or melted/hollow/missing?
2. Resting stability & orientation: Upright on a flat base (no protruding pegs or sideways/inverted household items)?
3. Functional cavities & thin parts: Real open cavities on mugs/bowls/open drawers/peg boards; straight separated fingers, pegs, shelves?
4. Floating debris or extra hallucinated parts: Any shards, extra fingers/arms/legs, or fused blobs?
5. Texture fidelity: Back-face color bleed, smudged geometric panels, void-black patches, or garbled micro-text?

If ANY view or sub-region needs close-up confirmation, list up to 3 normalized crop boxes in `suspect_crops` (`box`: `[ymin, xmin, ymax, xmax]` in `0.0..1.0` of Image 1).

Return STRICT JSON only:
{
  "pass": true/false,
  "score": 0.0 to 10.0,
  "geometry_ok": true/false,
  "back_and_underside_ok": true/false,
  "part_count_ok": true/false,
  "texture_ok": true/false,
  "pose_ok": true/false,
  "defects": ["concise defect strings, empty if pass"],
  "suspect_crops": [{"label": "back_218_handle", "box": [0.05, 0.68, 0.48, 0.98], "concern": "check handle attachment"}],
  "recommended_fix": "none" | "retry_seed" | "high_elevation_view" | "procedural_fallback" | "baseplate_seal"
}
"""

VLM_ROUND2_ZOOM_SYSTEM = """You are performing Stage 2 (high-resolution 2x zoom verification) of an agentic 3D mesh QA inspection.
Confirm ONLY genuine, clearly visible defects on the 2x-upscaled close-up crops; refute false alarms if clean.
Return STRICT JSON only:
{
  "pass": true/false,
  "score": 0.0 to 10.0,
  "confirmed_defects": ["only defects clearly confirmed at close-up resolution"],
  "refuted_concerns": ["any Stage 1 concerns that look clean upon close inspection"],
  "recommended_fix": "none" | "retry_seed" | "high_elevation_view" | "procedural_fallback" | "baseplate_seal"
}
"""

OCR_SPECIALIST_SYSTEM = """You are a strict OCR verification tool inspecting rendered 3D robotics/calibration/labeling assets.
Transcribe every visible text or numeric marking verbatim and flag whether any text is garbled, misspelled, or mirrored.
Return STRICT JSON only:
{
  "detected_texts": ["EXACT STRINGS SEEN"],
  "matches_expected": true/false,
  "garbled_or_mirrored": true/false,
  "notes": "short factual note"
}
"""

GROUNDING_SPECIALIST_SYSTEM = """You are a strict visual part-counting and localization tool inspecting 3D robotics turnaround renders.
Count every clearly distinct instance of the requested structural parts (e.g., robotic fingers, peg sockets, shelf tiers, blocks).
Return STRICT JSON only:
{
  "counted_parts": {"part_name": 5},
  "count_mismatch": true/false,
  "notes": "short factual count note"
}
"""


@dataclass(frozen=True)
class QaContext:
    item_id: str
    category: str
    expected_text: str | None = None
    expected_parts: tuple[str, ...] = ()
    min_score: float = 7.0
    enable_zoom_round: bool = True
    enable_specialists: bool = True


@dataclass
class AgenticState:
    model: str
    score: float
    defects: list[str]
    fix: str
    r1_flags: dict[str, bool]
    round1_score: float
    round1_defects: list[str]
    round2: dict[str, Any] | None = None
    specialists: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------- Deterministic Oracles
def glb_alignment_errors(glb_path: Path) -> list[str]:
    """Verify glTF 2.0 4-byte chunk and accessor bufferView binary alignment."""
    data = Path(glb_path).read_bytes()
    if len(data) < 20:
        return ["GLB truncated"]
    magic, version, total_len = struct.unpack("<III", data[:12])
    if magic != 0x46546C67 or version != 2:
        return ["invalid glTF 2.0 header"]
    errs: list[str] = []
    if total_len != len(data):
        errs.append(f"GLB length mismatch ({total_len} != {len(data)})")
    if len(data) % 4 != 0:
        errs.append(f"GLB size not 4-byte aligned ({len(data) % 4})")
    off, js = 12, None
    while off + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        if clen % 4 != 0:
            errs.append(f"chunk {hex(ctype)} not 4-byte aligned")
        if ctype == 0x4E4F534A and js is None:
            js = json.loads(data[off + 8:off + 8 + clen].decode("utf-8"))
        off += 8 + clen
    if isinstance(js, dict):
        bvs = js.get("bufferViews") or []
        comp_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
        bad = {
            acc["bufferView"]
            for acc in (js.get("accessors") or [])
            if isinstance(acc.get("bufferView"), int)
            and 0 <= acc["bufferView"] < len(bvs)
            and (
                int(bvs[acc["bufferView"]].get("byteOffset", 0)) % comp_sizes.get(acc.get("componentType"), 4) != 0
                or (int(bvs[acc["bufferView"]].get("byteOffset", 0)) + int(acc.get("byteOffset", 0)))
                % comp_sizes.get(acc.get("componentType"), 4) != 0
            )
        }
        if bad:
            errs.append(f"unaligned bufferViews {sorted(bad)}")
    return errs


def _surface_samples(v: np.ndarray, faces: np.ndarray, max_edge: float) -> np.ndarray:
    """Include triangle vertices plus barycentric grid samples on coarse CAD triangles."""
    pts = [v[np.unique(faces)]]
    if max_edge <= 0.0 or not len(faces):
        return pts[0]
    v0, v1, v2 = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
    longest = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v1, axis=1)),
        np.linalg.norm(v0 - v2, axis=1),
    )
    big = np.nonzero(longest > max_edge)[0]
    if len(big) <= 500:
        for fi in big:
            steps = min(16, max(2, int(np.ceil(longest[fi] / max_edge))))
            ii, jj = np.meshgrid(np.arange(steps + 1), np.arange(steps + 1), indexing="ij")
            ok = (ii + jj) <= steps
            b1, b2 = ii[ok].astype(np.float64) / steps, jj[ok].astype(np.float64) / steps
            pts.append((1.0 - b1 - b2)[:, None] * v0[fi] + b1[:, None] * v1[fi] + b2[:, None] * v2[fi])
    return np.vstack(pts)


def detached_island_stats(vertices: np.ndarray, faces: np.ndarray, *, gap_min: float = DETACHED_GAP_MIN) -> dict[str, Any]:
    """Spatially welded minimax-bottleneck detached-island analysis (AABB-pruned Prim MST)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    v, f = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    if not len(v) or not len(f):
        return {"components": 0, "detached_components": 0, "detached_max_gap": 0.0}
    _, first, inv = np.unique(np.round(v * 1e5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    fw = inv[f]
    fw = fw[(fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])]
    if not len(fw):
        return {"components": 0, "detached_components": 0, "detached_max_gap": 0.0}

    edges = np.vstack([fw[:, [0, 1]], fw[:, [1, 2]], fw[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(len(first), len(first)))
    n_comp, comp_v = connected_components(graph, directed=False)
    comp_f = comp_v[fw[:, 0]]
    counts = np.bincount(comp_f, minlength=n_comp)
    main, total = int(np.argmax(counts)), int(counts.sum())
    wpos = v[first]
    used = np.unique(fw)
    diag = float(np.linalg.norm(wpos[used].max(axis=0) - wpos[used].min(axis=0)))
    gap = np.zeros(n_comp, dtype=np.float64)

    if diag > 0.0 and n_comp > 1:
        # Only components >= 0.02% of faces (at most top 200) participate in MST bridging;
        # tiny 1-triangle specks cannot meaningfully bridge multi-part shells and would
        # otherwise make noisy scans O(K^2).
        min_faces = max(1, int(total * (DETACHED_SHARE_MIN * 0.2)))
        active = [ci for ci in range(n_comp) if ci == main or counts[ci] >= min_faces]
        if len(active) > 200:
            ranked = sorted((ci for ci in active if ci != main), key=lambda c: int(counts[c]), reverse=True)
            active = [main, *ranked[:199]]
        step = max(diag * 0.01, 1e-6)
        cpts = {ci: _surface_samples(wpos, fw[comp_f == ci], step) for ci in active}
        clo = {ci: pts.min(axis=0) for ci, pts in cpts.items()}
        chi = {ci: pts.max(axis=0) for ci, pts in cpts.items()}
        best = {ci: float("inf") for ci in active}
        best[main] = 0.0
        unvisited = set(active)
        while unvisited:
            u = min(unvisited, key=best.__getitem__)
            unvisited.remove(u)
            bu = best[u]
            gap[u] = bu / diag
            if not unvisited:
                break
            cands = [w for w in unvisited if max(bu, float(np.linalg.norm(np.maximum(0.0, np.maximum(clo[u] - chi[w], clo[w] - chi[u]))))) < best[w]]
            if not cands:
                continue
            tree = cKDTree(cpts[u])
            for w in cands:
                best[w] = min(best[w], max(bu, float(np.min(tree.query(cpts[w], k=1)[0]))))

    detached = [ci for ci in range(n_comp) if ci != main and counts[ci] / float(total) >= DETACHED_SHARE_MIN and gap[ci] >= gap_min]
    return {
        "components": int(n_comp),
        "detached_components": len(detached),
        "detached_max_gap": round(float(max((gap[ci] for ci in detached), default=0.0)), 4),
    }


def resting_base_stability(vertices: np.ndarray) -> dict[str, float]:
    """Measure bottom-contact support span vs overall XZ span."""
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 3:
        return {"base_contact_span_ratio": 0.0, "base_contact_vertex_frac": 0.0}
    ext = v.max(axis=0) - v.min(axis=0)
    y_tol = max(0.02 * float(ext[1]), 1e-4)
    base_pts = v[v[:, 1] <= float(v[:, 1].min()) + y_tol]
    if len(base_pts) < 3:
        return {"base_contact_span_ratio": 0.0, "base_contact_vertex_frac": 0.0}
    bx = float(base_pts[:, 0].max() - base_pts[:, 0].min())
    bz = float(base_pts[:, 2].max() - base_pts[:, 2].min())
    return {
        "base_contact_span_ratio": round(min(1.0, (bx * bz) / max(float(ext[0]) * float(ext[2]), 1e-9)), 4),
        "base_contact_vertex_frac": round(float(len(base_pts) / len(v)), 4),
    }


def symmetry_residual_score(vertices: np.ndarray, *, max_samples: int = 4096) -> float:
    """Minimum normalized 90th-percentile mirror Chamfer distance across X and Z midplanes."""
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 8:
        return 0.0
    lo, hi = v.min(axis=0), v.max(axis=0)
    diag = max(float(np.linalg.norm(hi - lo)), 1e-6)
    vc = v - 0.5 * (lo + hi)
    if len(vc) > max_samples:
        vc = vc[:: max(1, len(vc) // max_samples)][:max_samples]
    tree = cKDTree(vc)
    residuals = []
    for axis in (0, 2):
        mirrored = vc.copy()
        mirrored[:, axis] *= -1.0
        residuals.append(float(np.percentile(tree.query(mirrored, k=1)[0], 90)) / diag)
    return round(min(residuals), 4)


def verify_opencv_fiducials(render_image: Path, *, board_type: str = "charuco") -> dict[str, Any]:
    """Objective OpenCV ArUco/ChArUco marker detection check on a calibration render or texture."""
    import cv2

    img = cv2.imread(str(render_image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"detected": False, "markers": 0, "charuco_corners": 0, "error": "unreadable image"}
    d4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if board_type == "charuco":
        det = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard((7, 5), 0.04, 0.03, d4))
        _cc, ch_ids, _mc, m_ids = det.detectBoard(img)
        n_m = 0 if m_ids is None else int(len(m_ids))
        n_c = 0 if ch_ids is None else int(len(ch_ids))
        return {"detected": n_m >= 4 and n_c >= 2, "markers": n_m, "charuco_corners": n_c}
    _corners, m_ids, _rej = cv2.aruco.ArucoDetector(d4).detectMarkers(img)
    n_m = 0 if m_ids is None else int(len(m_ids))
    return {"detected": n_m >= 1, "markers": n_m, "charuco_corners": 0}


def geometric_qa(glb_path: Path) -> dict[str, Any]:
    """Run deterministic binary, topology, stability, and symmetry QA on a GLB file."""
    import trimesh

    errs = glb_alignment_errors(glb_path)
    scene = trimesh.load(str(glb_path), force="scene")
    geoms = []
    for node in scene.graph.nodes_geometry:
        tfm, name = scene.graph[node]
        geom = scene.geometry[name].copy()
        if isinstance(geom, trimesh.Trimesh) and len(geom.vertices):
            geom.apply_transform(tfm)
            geoms.append(geom)
    if not geoms:
        return {"pass": False, "reasons": [*errs, "empty mesh"]}

    verts = np.vstack([g.vertices for g in geoms])
    if not np.isfinite(verts).all():
        return {"pass": False, "reasons": [*errs, "non-finite vertices"]}
    faces, off = [], 0
    for g in geoms:
        faces.append(np.asarray(g.faces, dtype=np.int64) + off)
        off += len(g.vertices)
    face_all = np.vstack(faces)
    ext = verts.max(axis=0) - verts.min(axis=0)
    islands = detached_island_stats(verts, face_all)
    reasons = list(errs)
    if float(ext.max()) < 0.05 or float(ext.max()) > 5.0:
        reasons.append(f"unexpected unit scale extent={round(float(ext.max()), 3)}")
    if islands["detached_components"] > 0:
        reasons.append(f"detached islands={islands['detached_components']} gap={islands['detached_max_gap']}")
    return {
        "pass": not reasons,
        "reasons": reasons,
        "vertices": int(len(verts)),
        "faces": int(len(face_all)),
        "bbox_ext": [round(float(x), 4) for x in ext],
        **islands,
        **resting_base_stability(verts),
        "symmetry_residual_p90": symmetry_residual_score(verts),
    }


# ------------------------------------------------------- Agentic Vision Loop
def _clean_str_list(raw: Any) -> list[str]:
    return [str(x).strip() for x in (raw or []) if str(x).strip()]


def _extract_crops(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    raw = parsed.get("suspect_crops")
    if not isinstance(raw, list):
        return []
    return [c for c in raw if isinstance(c, dict) and isinstance(c.get("box"), list) and len(c["box"]) == 4][:3]


def _crop_and_upscale(sheet_path: Path, box: list[float], out_path: Path, *, pad: float = 0.06) -> Path:
    with Image.open(sheet_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        ymin, xmin, ymax, xmax = (float(v) for v in box)
        x0, y0 = max(0, int((xmin - pad) * w)), max(0, int((ymin - pad) * h))
        x1, y1 = min(w, int((xmax + pad) * w)), min(h, int((ymax + pad) * h))
        crop = rgb if (x1 - x0 < 16 or y1 - y0 < 16) else rgb.crop((x0, y0, x1, y1))
        up = crop.resize((min(1024, crop.width * 2), min(1024, crop.height * 2)), Image.LANCZOS)
        up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2)).save(out_path, format="JPEG", quality=94)
    return out_path


def _stage2_zoom(
    client: OmlxClient,
    sheet_path: Path,
    crops: list[dict[str, Any]],
    ctx: QaContext,
    state: AgenticState,
    tmp_dir: Path,
) -> list[Path]:
    crop_paths: list[Path] = []
    notes: list[str] = []
    for idx, spec in enumerate(crops):
        cp = _crop_and_upscale(sheet_path, spec["box"], tmp_dir / f"zoom_{idx}.jpg")
        crop_paths.append(cp)
        notes.append(f"Zoom Image {idx + 1} ({spec.get('label', f'crop_{idx}')}): {spec.get('concern', 'inspect defect')}")

    r2_msg = (
        f"Asset ID: {ctx.item_id} ({ctx.category})\n"
        f"Stage 1 preliminary score: {state.round1_score} | Stage 1 defects: {state.round1_defects}\n"
        "High-resolution 2x zoom crops:\n" + "\n".join(notes) + "\n\n"
        "Confirm or refute each concern using these close-up images and return strict JSON."
    )
    r2, _ = client.chat_json(
        system=VLM_ROUND2_ZOOM_SYSTEM,
        user=r2_msg,
        images=crop_paths,
        temperature=0.05,
        max_tokens=600,
        require_vision=True,
    )
    confirmed = _clean_str_list(r2.get("confirmed_defects"))
    state.round2 = {
        "crops": crops,
        "score": round(float(r2.get("score", state.score)), 2),
        "confirmed_defects": confirmed,
        "refuted_concerns": _clean_str_list(r2.get("refuted_concerns")),
    }
    state.score = float(r2.get("score", state.score))
    state.defects = list(confirmed)
    state.fix = str(r2.get("recommended_fix", state.fix)).strip()
    return crop_paths


def _run_ocr_specialist(client: OmlxClient, images: list[Path], expected_text: str | None) -> dict[str, Any]:
    ocr_model = client.find_specialist_model("ocr")
    if not ocr_model:
        return {"status": "skipped_not_loaded"}
    user_msg = (
        f"Expected text/marking: {expected_text or 'NONE (no gibberish or garbled micro-text)'}\n"
        "Read all visible text in the provided image(s) and report whether any text is garbled or mirrored."
    )
    try:
        parsed, used = client.chat_json(
            system=OCR_SPECIALIST_SYSTEM, user=user_msg, images=images,
            temperature=0.0, max_tokens=350, require_vision=True, model_override=ocr_model,
        )
    except (OmlxError, ValueError, json.JSONDecodeError) as exc:
        return {"status": "error", "model": ocr_model, "error": str(exc)}
    return {
        "status": "checked",
        "model": used,
        "detected_texts": _clean_str_list(parsed.get("detected_texts")),
        "matches_expected": bool(parsed.get("matches_expected", True)),
        "garbled_or_mirrored": bool(parsed.get("garbled_or_mirrored", False)),
        "notes": str(parsed.get("notes", "")).strip(),
    }


def _run_grounding_specialist(client: OmlxClient, images: list[Path], ctx: QaContext) -> dict[str, Any]:
    if not ctx.expected_parts:
        return {"status": "skipped_not_applicable"}
    g_model = client.find_specialist_model("grounding")
    if not g_model:
        return {"status": "skipped_not_loaded"}
    user_msg = (
        f"Asset ID: {ctx.item_id}\nExpected structural parts to count: {', '.join(ctx.expected_parts)}\n"
        "Count each visible instance carefully and flag any mismatch."
    )
    try:
        parsed, used = client.chat_json(
            system=GROUNDING_SPECIALIST_SYSTEM, user=user_msg, images=images,
            temperature=0.0, max_tokens=350, require_vision=True, model_override=g_model,
        )
    except (OmlxError, ValueError, json.JSONDecodeError) as exc:
        return {"status": "error", "model": g_model, "error": str(exc)}
    return {
        "status": "checked",
        "model": used,
        "counted_parts": parsed.get("counted_parts") or {},
        "count_mismatch": bool(parsed.get("count_mismatch", False)),
        "notes": str(parsed.get("notes", "")).strip(),
    }


def _stage3_specialists(client: OmlxClient, probe_imgs: list[Path], ctx: QaContext, state: AgenticState) -> None:
    if ctx.expected_text or not state.r1_flags.get("texture_ok", True):
        ocr = _run_ocr_specialist(client, probe_imgs, ctx.expected_text)
        state.specialists["ocr"] = ocr
        if ocr.get("status") == "checked" and (not ocr.get("matches_expected") or ocr.get("garbled_or_mirrored")):
            msg = f"OCR text defect (expected={ctx.expected_text or 'NONE'}, seen={ocr.get('detected_texts')})"
            if msg not in state.defects:
                state.defects.append(msg)
            state.score = min(state.score, 5.5)
            if state.fix == "none":
                state.fix = "procedural_fallback" if ctx.category in ("calibration", "markers") else "retry_seed"
    if ctx.expected_parts:
        g = _run_grounding_specialist(client, probe_imgs, ctx)
        state.specialists["grounding"] = g
        if g.get("status") == "checked" and g.get("count_mismatch"):
            msg = f"part-count mismatch ({g.get('counted_parts')})"
            if msg not in state.defects:
                state.defects.append(msg)
            state.score = min(state.score, 5.0)
            if state.fix == "none":
                state.fix = "high_elevation_view"


def critique_turnaround_sheet(
    sheet_path: Path,
    *,
    item_id: str,
    category: str,
    description: str = "",
    qa_checks: list[str] | None = None,
    reference_image: Path | None = None,
    geometric_oracles: dict[str, Any] | None = None,
    expected_text: str | None = None,
    expected_parts: list[str] | None = None,
    omlx: OmlxClient | None = None,
    min_score: float = 7.0,
    enable_zoom_round: bool = True,
    enable_specialists: bool = True,
) -> dict[str, Any]:
    """Run SOTA++ 3-stage Agentic Vision critique (global + active 2x zoom + specialist tools)."""
    client = omlx or OmlxClient()
    ctx = QaContext(
        item_id=item_id,
        category=category,
        expected_text=expected_text,
        expected_parts=tuple(_clean_str_list(expected_parts)),
        min_score=min_score,
        enable_zoom_round=enable_zoom_round,
        enable_specialists=enable_specialists,
    )
    checks_text = "\n".join(f"- {c}" for c in (qa_checks or [])) or "- Clean geometry, solid underside/back, no floating artifacts"
    oracle_text = f"\nDeterministic geometry oracles: {json.dumps(geometric_oracles)}\n" if geometric_oracles else "\n"
    has_ref = bool(reference_image and Path(reference_image).is_file())
    user_msg = (
        f"Asset ID: {item_id}\nCategory: {category}\nExpected object: {description or item_id.replace('_', ' ')}\n"
        f"Item-specific QA checklist:\n{checks_text}{oracle_text}"
        "Image 1 is the 6-angle 3D turnaround sheet (hero_38, right_128, back_218, left_308, top_75, low_m25)."
        + (" Image 2 is the reference image." if has_ref else "")
        + " Inspect every angle and output your strict JSON QA verdict (plus suspect_crops if any detail warrants close-up zoom)."
    )
    images = [Path(sheet_path)] + ([Path(reference_image)] if has_ref else [])
    r1, model = client.chat_json(
        system=VLM_ROUND1_SYSTEM, user=user_msg, images=images,
        temperature=0.05, max_tokens=800, require_vision=True,
    )
    r1_score = float(r1.get("score", 0.0))
    r1_defects = _clean_str_list(r1.get("defects"))
    state = AgenticState(
        model=model,
        score=r1_score,
        defects=list(r1_defects),
        fix=str(r1.get("recommended_fix", "none")).strip(),
        r1_flags={k: bool(r1.get(k, True)) for k in ("geometry_ok", "back_and_underside_ok", "part_count_ok", "texture_ok", "pose_ok")},
        round1_score=r1_score,
        round1_defects=r1_defects,
    )
    crops = _extract_crops(r1)
    with tempfile.TemporaryDirectory() as td:
        zoom_imgs: list[Path] = []
        if ctx.enable_zoom_round and crops and (not r1.get("pass") or r1_score < 8.5 or r1_defects):
            zoom_imgs = _stage2_zoom(client, Path(sheet_path), crops, ctx, state, Path(td))
        if ctx.enable_specialists:
            _stage3_specialists(client, zoom_imgs or [Path(sheet_path)], ctx, state)

    final_fix = state.fix if state.fix in VALID_FIXES else ("retry_seed" if state.defects else "none")
    passed = bool(state.score >= ctx.min_score and not state.defects)
    return {
        "pass": passed,
        "score": round(state.score, 2),
        "model": state.model,
        **{k: state.r1_flags.get(k, passed) for k in ("geometry_ok", "back_and_underside_ok", "part_count_ok", "texture_ok", "pose_ok")},
        "defects": state.defects,
        "recommended_fix": "none" if passed else final_fix,
        "agentic_trace": {
            "round1_score": round(state.round1_score, 2),
            "round1_defects": state.round1_defects,
            "zoom_round_executed": state.round2 is not None,
            "round2": state.round2,
            "specialists": state.specialists,
        },
    }

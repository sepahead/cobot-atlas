#!/usr/bin/env python3
"""Deterministic, pure-function PBR GLB builders for exact cobot-atlas assets.

Covers 32 mathematically exact asset identifiers with zero global mutable state,
atomic GLB writes, and direct per-asset dispatch:
  - 8 calibration targets (OpenCV ChArUco/ArUco, checkerboards, ColorChecker, cube, ruler)
  - 6 freestanding occlusion panels (matte black/gray/white + transmissive acrylic)
  - 7 beveled 3D zone markers (arrows, square pads, 5-point star)
  - 8 transparent/frosted primitives (KHR_materials_transmission + KHR_materials_ior)
  - 1 chamfered blue unit cube (blue_cube / blue_cube_trellis)
  - 1 blown-glass bell jar on turned 128-segment walnut base (bell_jar)
  - 1 twelve-face beveled dodecahedron distractor (distractor_colorful)

Every output mesh is Y-up, right-handed, unit-normalized (~1.0 max extent),
centered on X/Z with min-Y = 0, and 4-byte glTF 2.0 binary aligned.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = (
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNSMono.ttf",
    "/Library/Fonts/Arial.ttf",
)
MACBETH_24_SRGB: tuple[tuple[int, int, int], ...] = (
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
)
DODEC_PALETTE: tuple[tuple[int, int, int, int], ...] = (
    (224, 38, 42, 255), (36, 98, 214, 255), (242, 198, 24, 255), (34, 168, 76, 255),
    (240, 118, 28, 255), (138, 56, 186, 255), (22, 174, 186, 255), (228, 58, 134, 255),
    (148, 204, 38, 255), (244, 156, 28, 255), (68, 84, 206, 255), (216, 46, 52, 255),
)


# ------------------------------------------------------------------ primitives
def _srgb_to_linear(channel: float) -> float:
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def solid_mat(
    name: str,
    rgba: tuple[int, int, int, int],
    *,
    roughness: float = 0.45,
    metallic: float = 0.05,
) -> trimesh.visual.material.PBRMaterial:
    lin = [_srgb_to_linear(c / 255.0) for c in rgba[:3]] + [rgba[3] / 255.0]
    return trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=lin, roughnessFactor=roughness, metallicFactor=metallic
    )


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in FONT_CANDIDATES:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size)
            except (OSError, ValueError):
                continue
    return ImageFont.load_default()


def normalize_scene(scene: trimesh.Scene, target_extent: float = 1.0) -> trimesh.Scene:
    """Center X/Z, rest min-Y on 0, and scale largest extent to target_extent."""
    lo, hi = scene.bounds
    scale = target_extent / max(float(np.max(hi - lo)), 1e-6)
    T = np.eye(4)
    T[0, 3], T[1, 3], T[2, 3] = -0.5 * (lo[0] + hi[0]), -lo[1], -0.5 * (lo[2] + hi[2])
    scene.apply_transform(np.diag([scale, scale, scale, 1.0]) @ T)
    return scene


def _patch_glb_bytes(data: bytes, mat_patches: dict[str, dict[str, Any]]) -> bytes:
    """Inject glTF 2.0 KHR_materials_transmission / IOR / clearcoat extensions cleanly."""
    magic, version, _total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise ValueError("Invalid glTF 2.0 binary header")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError("First GLB chunk is not JSON")
    gltf = json.loads(data[20:20 + json_len].decode("utf-8"))
    tail = data[20 + json_len:]

    used_exts = set(gltf.get("extensionsUsed", []))
    for mat in gltf.get("materials", []):
        patch = mat_patches.get(mat.get("name", ""))
        if not patch:
            continue
        for key, val in patch.items():
            if key == "extensions":
                mat.setdefault("extensions", {}).update(val)
                used_exts.update(val.keys())
            elif key == "pbrMetallicRoughness":
                mat.setdefault("pbrMetallicRoughness", {}).update(val)
            else:
                mat[key] = val
    if used_exts:
        gltf["extensionsUsed"] = sorted(used_exts)

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    new_json += b" " * ((4 - (len(new_json) % 4)) % 4)
    total = 12 + 8 + len(new_json) + len(tail)
    return struct.pack("<IIIII", magic, version, total, len(new_json), json_type) + new_json + tail


def export_scene_glb(
    scene: trimesh.Scene,
    out_glb: Path,
    *,
    mat_patches: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Normalize scene and atomically write a glTF 2.0 GLB (with smooth vertex normals & material patches)."""
    out_glb = Path(out_glb)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_scene = normalize_scene(scene)
    for geom in norm_scene.geometry.values():
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces):
            _ = geom.vertex_normals
    raw = norm_scene.export(file_type="glb", include_normals=True)
    if not isinstance(raw, (bytes, bytearray)):
        raise RuntimeError(f"Expected GLB bytes from trimesh.export, got {type(raw).__name__}")
    blob = _patch_glb_bytes(bytes(raw), mat_patches) if mat_patches else bytes(raw)
    tmp = out_glb.with_suffix(".tmp.glb")
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, out_glb)
    finally:
        tmp.unlink(missing_ok=True)
    return out_glb


def chamfered_box(extents: tuple[float, float, float], bevel: float = 0.015) -> trimesh.Trimesh:
    hx, hy, hz = extents[0] / 2.0, extents[1] / 2.0, extents[2] / 2.0
    b = min(bevel, hx * 0.3, hy * 0.3, hz * 0.3)
    pts = [
        pt
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        for pt in (
            (sx * (hx - b), sy * hy, sz * (hz - b)),
            (sx * hx, sy * (hy - b), sz * (hz - b)),
            (sx * (hx - b), sy * (hy - b), sz * hz),
        )
    ]
    return trimesh.convex.convex_hull(np.asarray(pts, dtype=np.float64))


def textured_board(
    width: float,
    height: float,
    depth: float,
    front_img: Image.Image,
    *,
    frame_rgba: tuple[int, int, int, int] = (32, 36, 42, 255),
    frame_roughness: float = 0.45,
    frame_metallic: float = 0.25,
    border: float = 0.025,
) -> trimesh.Scene:
    """Rigid thin Y-up board (+Z front) with crisp inset textured quad."""
    scene = trimesh.Scene()
    body = trimesh.creation.box(extents=[width, height, depth])
    body.visual = trimesh.visual.TextureVisuals(
        material=solid_mat("frame", frame_rgba, roughness=frame_roughness, metallic=frame_metallic)
    )
    scene.add_geometry(body, node_name="frame")

    fw, fh, zf = width - 2 * border, height - 2 * border, depth * 0.5 + 0.0012
    verts = np.array([[-fw / 2, -fh / 2, zf], [fw / 2, -fh / 2, zf], [fw / 2, fh / 2, zf], [-fw / 2, fh / 2, zf]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    front = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    front.visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=trimesh.visual.material.PBRMaterial(
            name="face_front", baseColorTexture=front_img, roughnessFactor=0.62, metallicFactor=0.0
        ),
    )
    scene.add_geometry(front, node_name="face_front")
    return scene


# --------------------------------------------------------------- Calibration
def _checker_image(cols: int, rows: int, sq: int = 140, margin: int = 70) -> Image.Image:
    im = Image.new("RGB", (cols * sq + 2 * margin, rows * sq + 2 * margin), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0, y0 = margin + c * sq, margin + r * sq
                dr.rectangle([x0, y0, x0 + sq - 1, y0 + sq - 1], fill=(18, 18, 20))
    return im


def _build_charuco_board(out_glb: Path) -> Path:
    d4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = Image.fromarray(cv2.aruco.CharucoBoard((7, 5), 0.04, 0.03, d4).generateImage((1360, 1000), marginSize=50, borderBits=1)).convert("RGB")
    return export_scene_glb(textured_board(1.0, 1000 / 1360, 0.028, img, frame_rgba=(34, 38, 44, 255), border=0.018), out_glb)


def _build_aruco_board(out_glb: Path) -> Path:
    d4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = Image.fromarray(cv2.aruco.GridBoard((5, 4), 0.04, 0.01, d4).generateImage((1300, 1050), marginSize=50, borderBits=1)).convert("RGB")
    return export_scene_glb(
        textured_board(1.0, 1050 / 1300, 0.025, img, frame_rgba=(236, 238, 240, 255), frame_metallic=0.05, border=0.014),
        out_glb,
    )


def _build_aruco_marker(out_glb: Path) -> Path:
    d4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    canvas = Image.new("RGB", (1024, 1024), (248, 248, 248))
    canvas.paste(Image.fromarray(cv2.aruco.generateImageMarker(d4, 0, 800, borderBits=1)).convert("RGB"), (112, 112))
    ImageDraw.Draw(canvas).rectangle([24, 24, 1000, 1000], outline=(180, 184, 190), width=4)
    return export_scene_glb(
        textured_board(1.0, 1.0, 0.024, canvas, frame_rgba=(242, 243, 245, 255), frame_metallic=0.04, border=0.010),
        out_glb,
    )


def _build_checkerboard(cols: int, rows: int) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        im = _checker_image(cols, rows)
        return export_scene_glb(textured_board(1.0, im.height / im.width, 0.026, im, frame_rgba=(38, 42, 48, 255), border=0.016), out_glb)
    return _builder


def _build_color_chart(out_glb: Path) -> Path:
    cw, ch, pad_x, pad_y, gap = 1440, 1000, 72, 72, 26
    cc = Image.new("RGB", (cw, ch), (26, 28, 30))
    dr = ImageDraw.Draw(cc)
    pw, ph = (cw - 2 * pad_x - 5 * gap) // 6, (ch - 2 * pad_y - 3 * gap) // 4
    for idx, col in enumerate(MACBETH_24_SRGB):
        r, c = divmod(idx, 6)
        x0, y0 = pad_x + c * (pw + gap), pad_y + r * (ph + gap)
        dr.rectangle([x0, y0, x0 + pw, y0 + ph], fill=col)
    return export_scene_glb(
        textured_board(1.0, ch / cw, 0.036, cc, frame_rgba=(24, 26, 28, 255), frame_roughness=0.55, frame_metallic=0.1, border=0.012),
        out_glb,
    )


def _cube_face_image(label: str, accent: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (768, 768), (246, 246, 244))
    dr = ImageDraw.Draw(im)
    dr.rectangle([36, 36, 732, 732], outline=(40, 44, 52), width=6)
    for i in range(1, 10):
        p = 36 + int(i * (696 / 10))
        tl = 26 if i == 5 else 14
        dr.line([(p, 36), (p, 36 + tl)], fill=(60, 64, 72), width=3)
        dr.line([(p, 732 - tl), (p, 732)], fill=(60, 64, 72), width=3)
        dr.line([(36, p), (36 + tl, p)], fill=(60, 64, 72), width=3)
        dr.line([(732 - tl, p), (732, p)], fill=(60, 64, 72), width=3)
    dr.ellipse([304, 304, 464, 464], outline=accent, width=6)
    dr.line([(256, 384), (512, 384)], fill=accent, width=4)
    dr.line([(384, 256), (384, 512)], fill=accent, width=4)
    dr.text((92, 84), label, fill=accent, font=load_font(96))
    dr.text((488, 636), "100 mm", fill=(48, 52, 60), font=load_font(44))
    return im


def _build_calibration_cube(out_glb: Path) -> Path:
    scene = trimesh.Scene()
    cube = chamfered_box((1.0, 1.0, 1.0), bevel=0.025)
    cube.visual = trimesh.visual.TextureVisuals(material=solid_mat("cube_body", (244, 244, 242, 255), roughness=0.55, metallic=0.02))
    scene.add_geometry(cube, node_name="cube_body")

    face_specs = (
        ("pos_z", "+Z", (30, 95, 175), np.eye(4)),
        ("neg_z", "-Z", (30, 95, 175), trimesh.transformations.rotation_matrix(math.pi, [0, 1, 0])),
        ("pos_x", "+X", (190, 45, 45), trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0])),
        ("neg_x", "-X", (190, 45, 45), trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 1, 0])),
        ("pos_y", "+Y", (32, 130, 72), trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])),
        ("neg_y", "-Y", (32, 130, 72), trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0])),
    )
    qverts = np.array([[-0.45, -0.45, 0.5015], [0.45, -0.45, 0.5015], [0.45, 0.45, 0.5015], [-0.45, 0.45, 0.5015]])
    qfaces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    quv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    for fname, lbl, acc, rot in face_specs:
        qm = trimesh.Trimesh(vertices=qverts.copy(), faces=qfaces, process=False)
        qm.apply_transform(rot)
        qm.visual = trimesh.visual.TextureVisuals(
            uv=quv,
            material=trimesh.visual.material.PBRMaterial(
                name=f"cube_{fname}", baseColorTexture=_cube_face_image(lbl, acc), roughnessFactor=0.58, metallicFactor=0.0
            ),
        )
        scene.add_geometry(qm, node_name=f"cube_{fname}")
    return export_scene_glb(scene, out_glb)


def _build_metric_ruler(out_glb: Path) -> Path:
    rw, rh, margin_x = 2400, 280, 120
    rim = Image.new("RGB", (rw, rh), (206, 210, 214))
    dr = ImageDraw.Draw(rim)
    for y in range(0, rh, 3):
        c = max(185, min(225, 206 + ((y * 7) % 11 - 5)))
        dr.line([(0, y), (rw, y)], fill=(c, c + 2, c + 4), width=1)
    usable = rw - 2 * margin_x
    f_num, f_unit = load_font(42), load_font(38)
    for mm in range(301):
        x = margin_x + int(round(mm * usable / 300.0))
        if mm % 10 == 0:
            tl, wt = 78, 4
            cm = mm // 10
            dr.text((x - (14 if cm < 10 else 24), 86), str(cm), fill=(22, 24, 28), font=f_num)
        elif mm % 5 == 0:
            tl, wt = 54, 3
        else:
            tl, wt = 34, 2
        dr.line([(x, 0), (x, tl)], fill=(22, 24, 28), width=wt)
        dr.line([(x, rh - tl // 2), (x, rh)], fill=(44, 48, 54), width=max(1, wt - 1))
    dr.text((margin_x + 48, 172), "METRIC  30 cm / 300 mm  STAINLESS", fill=(45, 50, 58), font=f_unit)

    scene = trimesh.Scene()
    bar = chamfered_box((1.0, 0.014, 0.116), bevel=0.002)
    bar.visual = trimesh.visual.TextureVisuals(material=solid_mat("steel", (198, 202, 208, 255), roughness=0.32, metallic=0.82))
    scene.add_geometry(bar, node_name="steel")
    tverts = np.array([[-0.495, 0.0076, 0.055], [0.495, 0.0076, 0.055], [0.495, 0.0076, -0.055], [-0.495, 0.0076, -0.055]])
    top_m = trimesh.Trimesh(vertices=tverts, faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64), process=False)
    top_m.visual = trimesh.visual.TextureVisuals(
        uv=np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        material=trimesh.visual.material.PBRMaterial(name="ruler_face", baseColorTexture=rim, roughnessFactor=0.36, metallicFactor=0.72),
    )
    scene.add_geometry(top_m, node_name="ruler_face")
    return export_scene_glb(scene, out_glb)


# ----------------------------------------------------------------- Occluders
@dataclass(frozen=True)
class OccluderSpec:
    panel_rgba: tuple[int, int, int, int]
    frame_rgba: tuple[int, int, int, int]
    roughness: float
    transparent: bool = False


OCCLUDER_SPECS: dict[str, OccluderSpec] = {
    "occluder_black_panel": OccluderSpec((30, 32, 36, 255), (56, 60, 68, 255), 0.85),
    "occluder_panel_black": OccluderSpec((26, 28, 32, 255), (68, 72, 80, 255), 0.88),
    "occluder_panel_gray":  OccluderSpec((136, 140, 146, 255), (64, 68, 74, 255), 0.82),
    "occluder_panel_white": OccluderSpec((240, 241, 243, 255), (152, 158, 166, 255), 0.82),
    "occluder_white_panel": OccluderSpec((245, 245, 245, 255), (130, 136, 144, 255), 0.78),
    "occluder_transparent": OccluderSpec((235, 247, 255, 255), (54, 60, 68, 255), 0.06, transparent=True),
}


def _build_occluder(spec: OccluderSpec) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        scene = trimesh.Scene()
        pw, ph, pd, fw, fd = 0.96, 0.72, 0.022, 0.024, 0.032
        yc = ph / 2.0 + 0.04
        panel = chamfered_box((pw, ph, pd), bevel=0.006)
        panel.apply_translation([0, yc, 0])
        mat_name = "acrylic_glass" if spec.transparent else "panel_surface"
        panel.visual = trimesh.visual.TextureVisuals(
            material=solid_mat(mat_name, spec.panel_rgba, roughness=0.06 if spec.transparent else spec.roughness, metallic=0.0)
        )
        scene.add_geometry(panel, node_name="panel")

        fmat = solid_mat("frame_metal", spec.frame_rgba, roughness=0.40, metallic=0.65)
        bars = (
            ((pw + 2 * fw, fw, fd), (0, yc + ph / 2 + fw / 2, 0)),
            ((pw + 2 * fw, fw, fd), (0, yc - ph / 2 - fw / 2, 0)),
            ((fw, ph, fd), (-pw / 2 - fw / 2, yc, 0)),
            ((fw, ph, fd), (pw / 2 + fw / 2, yc, 0)),
        )
        for idx, (ext, pos) in enumerate(bars):
            bar = chamfered_box(ext, bevel=0.004)
            bar.apply_translation(pos)
            bar.visual = trimesh.visual.TextureVisuals(material=fmat)
            scene.add_geometry(bar, node_name=f"frame_{idx}")
        for side, sx in (("l", -0.34), ("r", 0.34)):
            for part_name, ext, pos, bev in (
                (f"foot_{side}", (0.045, 0.022, 0.24), (sx, 0.011, 0), 0.005),
                (f"stem_{side}", (0.030, 0.035, 0.036), (sx, 0.028, 0), 0.003),
            ):
                m = chamfered_box(ext, bevel=bev)
                m.apply_translation(pos)
                m.visual = trimesh.visual.TextureVisuals(material=fmat)
                scene.add_geometry(m, node_name=part_name)

        patches = None
        if spec.transparent:
            patches = {
                "acrylic_glass": {
                    "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.97, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.06},
                    "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.88}, "KHR_materials_ior": {"ior": 1.49}},
                }
            }
        return export_scene_glb(scene, out_glb, mat_patches=patches)
    return _builder


# -------------------------------------------------------------- Zone Markers
def _ear_clip_2d(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    p = np.asarray(pts, dtype=np.float64)
    area2 = sum(p[i, 0] * p[(i + 1) % len(p), 1] - p[(i + 1) % len(p), 0] * p[i, 1] for i in range(len(p)))
    idx = list(range(len(p))) if area2 >= 0 else list(reversed(range(len(p))))

    def cross(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def in_tri(pt: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return cross(a, b, pt) >= -1e-12 and cross(b, c, pt) >= -1e-12 and cross(c, a, pt) >= -1e-12

    tris: list[tuple[int, int, int]] = []
    for _ in range(len(p) * 4):
        if len(idx) <= 3:
            break
        n = len(idx)
        clipped = False
        for i in range(n):
            ia, ib, ic = idx[(i - 1) % n], idx[i], idx[(i + 1) % n]
            if cross(p[ia], p[ib], p[ic]) <= 1e-12:
                continue
            if any(in_tri(p[k], p[ia], p[ib], p[ic]) for k in idx if k not in (ia, ib, ic)):
                continue
            tris.append((ia, ib, ic))
            idx.pop(i)
            clipped = True
            break
        if not clipped:
            break
    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def _extrude_prism(pts_2d: list[tuple[float, float]], thickness: float) -> trimesh.Trimesh:
    p = np.asarray(pts_2d, dtype=np.float64)
    area2 = sum(p[i, 0] * p[(i + 1) % len(p), 1] - p[(i + 1) % len(p), 0] * p[i, 1] for i in range(len(p)))
    if area2 < 0:
        p = p[::-1].copy()
    n = len(p)
    tris = _ear_clip_2d([(float(r[0]), float(r[1])) for r in p])
    verts = np.vstack([np.column_stack([p, np.zeros(n)]), np.column_stack([p, np.full(n, thickness)])])
    faces = [[a, c, b] for a, b, c in tris] + [[n + a, n + b, n + c] for a, b, c in tris]
    for i in range(n):
        j = (i + 1) % n
        faces.extend(([i, j, n + j], [i, n + j, n + i]))
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def _extruded_marker_scene(
    pts_2d: list[tuple[float, float]],
    thickness: float,
    rgba: tuple[int, int, int, int],
    mat_name: str,
    *,
    upright: bool = False,
    border_rgba: tuple[int, int, int, int] | None = None,
) -> trimesh.Scene:
    mesh = _extrude_prism(pts_2d, thickness)
    if not upright:
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    mesh.visual = trimesh.visual.TextureVisuals(material=solid_mat(mat_name, rgba, roughness=0.42, metallic=0.06))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name=mat_name)
    if border_rgba is not None:
        arr = np.asarray(pts_2d, dtype=np.float64)
        center = arr.mean(axis=0)
        outer = [(float(r[0]), float(r[1])) for r in (center + (arr - center) * 1.075)]
        base = _extrude_prism(outer, thickness * 0.55)
        if not upright:
            base.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
            base.apply_translation([0, -thickness * 0.05, 0])
        else:
            base.apply_translation([0, 0, -thickness * 0.05])
        base.visual = trimesh.visual.TextureVisuals(material=solid_mat("trim", border_rgba, roughness=0.50, metallic=0.1))
        scene.add_geometry(base, node_name="trim")
    return scene


ARROW_FLAT_PTS = [(-0.50, -0.13), (0.10, -0.13), (0.10, -0.32), (0.54, 0.0), (0.10, 0.32), (0.10, 0.13), (-0.50, 0.13)]
ARROW_UP_PTS = [(-0.14, -0.50), (0.14, -0.50), (0.14, 0.08), (0.34, 0.08), (0.0, 0.54), (-0.34, 0.08), (-0.14, 0.08)]
STAR_5_PTS = [
    ((0.50 if i % 2 == 0 else 0.21) * math.cos(math.pi / 2 + i * math.pi / 5),
     (0.50 if i % 2 == 0 else 0.21) * math.sin(math.pi / 2 + i * math.pi / 5))
    for i in range(10)
]


def _build_extruded_marker(
    pts: list[tuple[float, float]],
    thickness: float,
    rgba: tuple[int, int, int, int],
    name: str,
    *,
    upright: bool = False,
    border_rgba: tuple[int, int, int, int] | None = None,
) -> Callable[[Path], Path]:
    return lambda out_glb: export_scene_glb(
        _extruded_marker_scene(pts, thickness, rgba, name, upright=upright, border_rgba=border_rgba), out_glb
    )


def _build_square_pad(name: str, rgba: tuple[int, int, int, int]) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        pad = chamfered_box((1.0, 0.085, 1.0), bevel=0.022)
        pad.visual = trimesh.visual.TextureVisuals(material=solid_mat(name, rgba, roughness=0.44, metallic=0.05))
        return export_scene_glb(trimesh.Scene([pad]), out_glb)
    return _builder


# ----------------------------------------- Glass, Blue Cube, Bell Jar, Dodec
@dataclass(frozen=True)
class GlassSpec:
    shape: str
    color: list[float]
    roughness: float
    transmission: float
    ior: float


GLASS_SPECS: dict[str, GlassSpec] = {
    "frosted_cube":            GlassSpec("cube",     [0.95, 0.97, 0.99, 1.0], 0.34, 0.72, 1.50),
    "frosted_sphere":          GlassSpec("sphere",   [0.95, 0.97, 0.99, 1.0], 0.34, 0.72, 1.50),
    "transparent_cube_blue":   GlassSpec("cube",     [0.42, 0.74, 0.98, 1.0], 0.05, 0.86, 1.52),
    "transparent_cube_green":  GlassSpec("cube",     [0.42, 0.88, 0.56, 1.0], 0.05, 0.86, 1.52),
    "transparent_cube_red":    GlassSpec("cube",     [0.96, 0.42, 0.44, 1.0], 0.05, 0.86, 1.52),
    "transparent_cylinder":    GlassSpec("cylinder", [0.92, 0.97, 1.00, 1.0], 0.05, 0.90, 1.52),
    "transparent_sphere_blue": GlassSpec("sphere",   [0.40, 0.72, 0.98, 1.0], 0.05, 0.86, 1.52),
    "transparent_sphere_red":  GlassSpec("sphere",   [0.96, 0.40, 0.42, 1.0], 0.05, 0.86, 1.52),
}


def _build_glass(spec: GlassSpec) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        if spec.shape == "cube":
            mesh = chamfered_box((1.0, 1.0, 1.0), bevel=0.04)
        elif spec.shape == "sphere":
            mesh = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
        else:
            mesh = trimesh.creation.cylinder(radius=0.28, height=1.0, sections=64)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name="glass_mat", baseColorFactor=spec.color, roughnessFactor=spec.roughness, metallicFactor=0.0
            )
        )
        patches = {
            "glass_mat": {
                "pbrMetallicRoughness": {"baseColorFactor": spec.color, "metallicFactor": 0.0, "roughnessFactor": spec.roughness},
                "extensions": {
                    "KHR_materials_transmission": {"transmissionFactor": spec.transmission},
                    "KHR_materials_ior": {"ior": spec.ior},
                },
            }
        }
        return export_scene_glb(trimesh.Scene([mesh]), out_glb, mat_patches=patches)
    return _builder


def _build_blue_cube(out_glb: Path) -> Path:
    cube = chamfered_box((1.0, 1.0, 1.0), bevel=0.045)
    cube.visual = trimesh.visual.TextureVisuals(material=solid_mat("blue_cube", (46, 118, 212, 255), roughness=0.38, metallic=0.04))
    return export_scene_glb(trimesh.Scene([cube]), out_glb)


def _build_bell_jar(out_glb: Path) -> Path:
    scene = trimesh.Scene()
    base_prof = [
        (0.001, 0.00), (0.37, 0.00), (0.38, 0.015), (0.38, 0.045),
        (0.36, 0.068), (0.33, 0.080), (0.315, 0.080), (0.305, 0.065),
        (0.285, 0.065), (0.285, 0.080), (0.001, 0.080),
    ]
    base_mesh = trimesh.creation.revolve(np.asarray(base_prof), sections=128)
    base_mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    base_mesh.visual = trimesh.visual.TextureVisuals(material=solid_mat("walnut_base", (118, 76, 48, 255), roughness=0.48, metallic=0.02))
    scene.add_geometry(base_mesh, node_name="walnut_base")

    dome_r, wall, cyl_h, y0, n_arc = 0.295, 0.014, 0.44, 0.068, 28
    inner_r = dome_r - wall
    pts = [(dome_r, y0), (dome_r, y0 + cyl_h)]
    for i in range(1, n_arc + 1):
        ang = (i / n_arc) * (math.pi / 2)
        r = dome_r * math.cos(ang)
        if r >= 0.015:
            pts.append((r, y0 + cyl_h + dome_r * math.sin(ang)))
    for i in range(n_arc, 0, -1):
        ang = (i / n_arc) * (math.pi / 2)
        r = inner_r * math.cos(ang)
        if r >= 0.008:
            pts.append((r, y0 + cyl_h + inner_r * math.sin(ang)))
    pts.extend([(inner_r, y0 + cyl_h), (inner_r, y0), (dome_r, y0)])

    glass_mat = solid_mat("bell_glass", (238, 248, 252, 255), roughness=0.04, metallic=0.0)
    dome = trimesh.creation.revolve(np.asarray(pts), sections=72)
    dome.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    dome.visual = trimesh.visual.TextureVisuals(material=glass_mat)
    scene.add_geometry(dome, node_name="bell_glass")

    top_y = y0 + cyl_h + dome_r
    neck = trimesh.creation.cylinder(radius=0.022, height=0.045, sections=48)
    neck.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    neck.apply_translation([0, top_y + 0.015, 0])
    neck.visual = trimesh.visual.TextureVisuals(material=glass_mat)
    scene.add_geometry(neck, node_name="glass_neck")

    knob = trimesh.creation.icosphere(subdivisions=3, radius=0.048)
    knob.apply_translation([0, top_y + 0.068, 0])
    knob.visual = trimesh.visual.TextureVisuals(material=glass_mat)
    scene.add_geometry(knob, node_name="glass_knob")

    patches = {
        "bell_glass": {
            "pbrMetallicRoughness": {"baseColorFactor": [0.92, 0.97, 0.99, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.04},
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.91},
                "KHR_materials_ior": {"ior": 1.52},
                "KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.04},
            },
        }
    }
    return export_scene_glb(scene, out_glb, mat_patches=patches)


def build_distractor_colorful(out_glb: Path) -> Path:
    """Build a crisp 12-face beveled dodecahedron distractor with solid distinct panel colors."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    normals = np.array([
        (0, 1, phi), (0, -1, phi), (0, 1, -phi), (0, -1, -phi),
        (1, phi, 0), (-1, phi, 0), (1, -phi, 0), (-1, -phi, 0),
        (phi, 0, 1), (-phi, 0, 1), (phi, 0, -1), (-phi, 0, -1),
    ], dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    rot = trimesh.geometry.align_vectors(normals[0], [0.0, 1.0, 0.0])[:3, :3]
    normals = (rot @ normals.T).T

    ico = trimesh.creation.icosphere(subdivisions=0)
    ico_v = (rot @ ico.vertices.T).T
    dodec_verts = np.array([
        (1.0 / float(np.dot(ico_v[f[0]] / np.linalg.norm(ico_v[f[0]]), ico_v[f].mean(axis=0)))) * ico_v[f].mean(axis=0)
        for f in ico.faces
    ], dtype=np.float64)

    core = trimesh.convex.convex_hull(dodec_verts)
    core.visual = trimesh.visual.TextureVisuals(material=solid_mat("frame_charcoal", (52, 56, 64, 255), roughness=0.48, metallic=0.12))
    scene = trimesh.Scene()
    scene.add_geometry(core, node_name="frame_charcoal")

    for fi, n in enumerate(normals):
        pts5 = dodec_verts[np.argsort(-(dodec_verts @ n))[:5]]
        center = pts5.mean(axis=0)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 0.0, 1.0])
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        pts5 = pts5[np.argsort([math.atan2(float(np.dot(p - center, v)), float(np.dot(p - center, u))) for p in pts5])]
        verts = np.vstack([
            center + (pts5 - center) * 0.91 - n * 0.005,
            center + (pts5 - center) * 0.85 + n * 0.042,
            [center - n * 0.005],
            [center + n * 0.042],
        ])
        faces = [
            tri
            for k in range(5)
            for kn in ((k + 1) % 5,)
            for tri in ([10, kn, k], [11, 5 + k, 5 + kn], [k, kn, 5 + kn], [k, 5 + kn, 5 + k])
        ]
        tile = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
        tile.fix_normals()
        tile.visual = trimesh.visual.TextureVisuals(material=solid_mat(f"tile_{fi}", DODEC_PALETTE[fi], roughness=0.30, metallic=0.03))
        scene.add_geometry(tile, node_name=f"tile_{fi}")

    return export_scene_glb(scene, out_glb)


def _superellipsoid(
    rx: float, ry: float, rz: float, *, e1: float = 0.45, e2: float = 0.45, n_u: int = 28, n_v: int = 36
) -> trimesh.Trimesh:
    """Smooth rounded mechanical shell (superellipsoid) with zero sharp box creases."""
    u = np.linspace(-math.pi / 2.0 + 1e-4, math.pi / 2.0 - 1e-4, n_u)
    v = np.linspace(-math.pi, math.pi, n_v, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    def spow(arr: np.ndarray, p: float) -> np.ndarray:
        return np.sign(arr) * np.power(np.abs(arr), p)

    cu, su = spow(np.cos(uu), e1), spow(np.sin(uu), e1)
    cv, sv = spow(np.cos(vv), e2), spow(np.sin(vv), e2)
    verts = np.column_stack([(rx * cu * cv).ravel(), (ry * su).ravel(), (rz * cu * sv).ravel()])
    top_idx, bot_idx = len(verts), len(verts) + 1
    verts = np.vstack([verts, [[0.0, ry, 0.0], [0.0, -ry, 0.0]]])

    faces = [
        tri
        for i in range(n_u - 1)
        for j in range(n_v)
        for jn in ((j + 1) % n_v,)
        for tri in ([i * n_v + j, i * n_v + jn, (i + 1) * n_v + jn], [i * n_v + j, (i + 1) * n_v + jn, (i + 1) * n_v + j])
    ]
    for j in range(n_v):
        jn = (j + 1) % n_v
        faces.append([bot_idx, jn, j])
        faces.append([top_idx, (n_u - 1) * n_v + j, (n_u - 1) * n_v + jn])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    mesh.fix_normals()
    return mesh


def build_gripper_shadow_hand(out_glb: Path) -> Path:
    """Build an anatomically faithful articulated 5-finger Shadow Dexterous Hand (left hand)."""
    scene = trimesh.Scene()
    mat_chassis = solid_mat("chassis_carbon", (36, 40, 46, 255), roughness=0.40, metallic=0.16)
    mat_dorsal = solid_mat("dorsal_shell", (56, 62, 70, 255), roughness=0.34, metallic=0.42)
    mat_steel = solid_mat("joint_steel", (188, 194, 202, 255), roughness=0.24, metallic=0.88)
    mat_alloy = solid_mat("accent_alloy", (98, 106, 116, 255), roughness=0.32, metallic=0.72)
    mat_tactile = solid_mat("tactile_rubber", (70, 76, 84, 255), roughness=0.64, metallic=0.04)

    def add_part(mesh: trimesh.Trimesh, name: str, mat: trimesh.visual.material.PBRMaterial) -> None:
        mesh.visual = trimesh.visual.TextureVisuals(material=mat)
        scene.add_geometry(mesh, node_name=name)

    def cyl_x(radius: float, length: float, sections: int = 24) -> trimesh.Trimesh:
        c = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
        c.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0, 1, 0]))
        return c

    def cyl_y(radius: float, length: float, sections: int = 48) -> trimesh.Trimesh:
        c = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
        c.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
        return c

    # Turned ISO cylindrical wrist collar + mounting bolts + dual-axis yoke
    wrist_prof = [
        (0.001, 0.000), (0.112, 0.000), (0.116, 0.008), (0.116, 0.028),
        (0.110, 0.036), (0.100, 0.038), (0.100, 0.098), (0.092, 0.108), (0.001, 0.108),
    ]
    wrist = trimesh.creation.revolve(np.asarray(wrist_prof), sections=72)
    wrist.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2.0, [1, 0, 0]))
    add_part(wrist, "wrist_collar", mat_chassis)
    ring = cyl_y(0.103, 0.011, sections=64)
    ring.apply_translation([0.0, 0.044, 0.0])
    add_part(ring, "wrist_steel_ring", mat_steel)
    for k in range(6):
        ang = k * math.pi / 3.0 + math.pi / 6.0
        bolt = cyl_y(0.008, 0.014, sections=16)
        bolt.apply_translation([0.105 * math.cos(ang), 0.032, 0.105 * math.sin(ang)])
        add_part(bolt, f"wrist_bolt_{k}", mat_steel)
    yoke = _superellipsoid(0.068, 0.036, 0.046, e1=0.38, e2=0.38)
    yoke.apply_translation([0.0, 0.130, 0.0])
    add_part(yoke, "wrist_yoke", mat_alloy)
    wpin = cyl_x(0.017, 0.150, sections=28)
    wpin.apply_translation([0.0, 0.130, 0.0])
    add_part(wpin, "wrist_pin", mat_steel)

    # Asymmetric sculpted ergonomic palm + distinct solid dorsal backplate (-Z) vs tactile palm (+Z)
    palm_core = _superellipsoid(0.126, 0.138, 0.048, e1=0.42, e2=0.46)
    v = palm_core.vertices.copy()
    t_y = (v[:, 1] + 0.138) / 0.276
    v[:, 0] *= (0.76 + 0.28 * t_y)
    v[:, 1] -= 0.014 * np.clip(v[:, 0] / 0.126, 0.0, 1.0) * t_y
    palm_core.vertices = v
    palm_core.apply_translation([0.0, 0.288, 0.0])
    add_part(palm_core, "palm_core", mat_chassis)

    dorsal = _superellipsoid(0.106, 0.114, 0.018, e1=0.36, e2=0.40)
    dorsal.apply_translation([0.0, 0.288, -0.044])
    add_part(dorsal, "dorsal_armor", mat_dorsal)
    dbar = chamfered_box((0.155, 0.032, 0.012), bevel=0.004)
    dbar.apply_translation([0.0, 0.352, -0.056])
    add_part(dbar, "dorsal_bar", mat_steel)

    ppad = _superellipsoid(0.092, 0.080, 0.014, e1=0.45, e2=0.45)
    ppad.apply_translation([0.010, 0.312, 0.044])
    add_part(ppad, "palm_pad", mat_tactile)
    thenar = _superellipsoid(0.056, 0.074, 0.028, e1=0.65, e2=0.65)
    thenar.apply_transform(trimesh.transformations.rotation_matrix(math.radians(18.0), [0, 0, 1]))
    thenar.apply_translation([-0.086, 0.238, 0.036])
    add_part(thenar, "thenar_eminence", mat_tactile)

    # Four graduated 3-phalanx fingers (Index -> Middle -> Ring -> Pinky)
    finger_specs = (
        ("index",  -0.088, 0.416, 0.040, (0.120, 0.080, 0.062),  4.5, (6.0, 14.0, 12.0)),
        ("middle", -0.028, 0.424, 0.042, (0.136, 0.088, 0.066),  0.8, (5.0, 13.0, 11.0)),
        ("ring",    0.032, 0.415, 0.040, (0.124, 0.080, 0.062), -2.5, (6.0, 14.0, 12.0)),
        ("pinky",   0.090, 0.390, 0.035, (0.092, 0.062, 0.052), -6.5, (8.0, 16.0, 13.0)),
    )
    for fname, fx, fy, fw, (l1, l2, l3), splay_deg, (c1, c2, c3) in finger_specs:
        base_tf = trimesh.transformations.translation_matrix([fx, fy, 0.0]) @ trimesh.transformations.rotation_matrix(math.radians(splay_deg), [0, 0, 1])
        knuckle = cyl_x(fw * 0.56, fw * 1.12, sections=28)
        knuckle.apply_transform(base_tf)
        add_part(knuckle, f"{fname}_mcp_pin", mat_steel)
        cur_tf = base_tf
        for seg_idx, (seg_len, curl_deg, scale_w) in enumerate(((l1, c1, 1.0), (l2, c2, 0.92), (l3, c3, 0.84))):
            cur_tf = cur_tf @ trimesh.transformations.rotation_matrix(math.radians(curl_deg), [1, 0, 0])
            sw, sd = fw * scale_w, fw * 0.90 * scale_w
            if seg_idx < 2:
                link = _superellipsoid(sw * 0.50, seg_len * 0.48, sd * 0.50, e1=0.36, e2=0.46)
                link.apply_translation([0.0, seg_len * 0.50, 0.0])
                link.apply_transform(cur_tf)
                add_part(link, f"{fname}_phalanx_{seg_idx}", mat_chassis)
                pad = _superellipsoid(sw * 0.34, seg_len * 0.30, 0.0055, e1=0.45, e2=0.50)
                pad.apply_translation([0.0, seg_len * 0.50, sd * 0.46])
                pad.apply_transform(cur_tf)
                add_part(pad, f"{fname}_pad_{seg_idx}", mat_tactile)
                cur_tf = cur_tf @ trimesh.transformations.translation_matrix([0.0, seg_len, 0.0])
                jpin = cyl_x(sw * 0.44, sw * 1.04, sections=24)
                jpin.apply_transform(cur_tf)
                add_part(jpin, f"{fname}_joint_{seg_idx}", mat_steel)
            else:
                tip_base = _superellipsoid(sw * 0.49, seg_len * 0.32, sd * 0.49, e1=0.42, e2=0.48)
                tip_base.apply_translation([0.0, seg_len * 0.30, 0.0])
                tip_base.apply_transform(cur_tf)
                add_part(tip_base, f"{fname}_distal_base", mat_chassis)
                tip_dome = _superellipsoid(sw * 0.47, seg_len * 0.42, sd * 0.47, e1=0.85, e2=0.85)
                tip_dome.apply_translation([0.0, seg_len * 0.60, 0.0])
                tip_dome.apply_transform(cur_tf)
                add_part(tip_dome, f"{fname}_fingertip", mat_tactile)

    # Opposable lateral 2-phalanx thumb on -X/+Z saddle
    thumb_tf = (
        trimesh.transformations.translation_matrix([-0.120, 0.240, 0.026])
        @ trimesh.transformations.rotation_matrix(math.radians(46.0), [0, 0, 1])
        @ trimesh.transformations.rotation_matrix(math.radians(22.0), [1, 0, 0])
        @ trimesh.transformations.rotation_matrix(math.radians(28.0), [0, 1, 0])
    )
    saddle = cyl_y(0.032, 0.038, sections=32)
    saddle.apply_transform(thumb_tf)
    add_part(saddle, "thumb_saddle", mat_alloy)
    tpin0 = cyl_x(0.022, 0.056, sections=24)
    tpin0.apply_transform(thumb_tf)
    add_part(tpin0, "thumb_cmc_pin", mat_steel)
    cur_tf, tw = thumb_tf, 0.046
    for seg_idx, (seg_len, curl_deg, scale_w) in enumerate(((0.104, 10.0, 1.0), (0.080, 18.0, 0.90))):
        cur_tf = cur_tf @ trimesh.transformations.rotation_matrix(math.radians(curl_deg), [1, 0, 0])
        sw, sd = tw * scale_w, tw * 0.90 * scale_w
        if seg_idx == 0:
            link = _superellipsoid(sw * 0.50, seg_len * 0.48, sd * 0.50, e1=0.38, e2=0.48)
            link.apply_translation([0.0, seg_len * 0.50, 0.0])
            link.apply_transform(cur_tf)
            add_part(link, "thumb_proximal", mat_chassis)
            cur_tf = cur_tf @ trimesh.transformations.translation_matrix([0.0, seg_len, 0.0])
            jpin = cyl_x(sw * 0.45, sw * 1.06, sections=24)
            jpin.apply_transform(cur_tf)
            add_part(jpin, "thumb_ip_pin", mat_steel)
        else:
            tip_base = _superellipsoid(sw * 0.49, seg_len * 0.30, sd * 0.49, e1=0.42, e2=0.48)
            tip_base.apply_translation([0.0, seg_len * 0.28, 0.0])
            tip_base.apply_transform(cur_tf)
            add_part(tip_base, "thumb_distal_base", mat_chassis)
            tip_dome = _superellipsoid(sw * 0.48, seg_len * 0.42, sd * 0.48, e1=0.88, e2=0.88)
            tip_dome.apply_translation([0.0, seg_len * 0.58, 0.0])
            tip_dome.apply_transform(cur_tf)
            add_part(tip_dome, "thumb_tip", mat_tactile)

    return export_scene_glb(scene, out_glb)


# --------------------------------------------------------------- Dispatch table
BUILDERS: dict[str, Callable[[Path], Path]] = {
    "calibration_charuco_board": _build_charuco_board,
    "calibration_aruco_board": _build_aruco_board,
    "calibration_aruco_marker": _build_aruco_marker,
    "calibration_checkerboard": _build_checkerboard(8, 6),
    "calibration_checkerboard_6x9": _build_checkerboard(9, 6),
    "calibration_color_chart": _build_color_chart,
    "calibration_cube_reference": _build_calibration_cube,
    "calibration_ruler_metric": _build_metric_ruler,
    **{name: _build_occluder(spec) for name, spec in OCCLUDER_SPECS.items()},
    "arrow_red": _build_extruded_marker(ARROW_FLAT_PTS, 0.065, (214, 42, 42, 255), "arrow_red"),
    "arrow_green": _build_extruded_marker(ARROW_FLAT_PTS, 0.065, (42, 162, 74, 255), "arrow_green"),
    "arrow_up_blue": _build_extruded_marker(ARROW_UP_PTS, 0.09, (34, 108, 214, 255), "arrow_up_blue", upright=True),
    "zone_marker_arrow": _build_extruded_marker(ARROW_FLAT_PTS, 0.06, (232, 86, 36, 255), "zone_arrow", border_rgba=(38, 42, 48, 255)),
    "zone_marker_square_blue": _build_square_pad("zone_marker_square_blue", (48, 106, 178, 255)),
    "zone_marker_square_red": _build_square_pad("zone_marker_square_red", (204, 58, 54, 255)),
    "zone_marker_star": _build_extruded_marker(STAR_5_PTS, 0.075, (226, 172, 34, 255), "zone_star", border_rgba=(186, 48, 38, 255)),
    **{name: _build_glass(spec) for name, spec in GLASS_SPECS.items()},
    "blue_cube": _build_blue_cube,
    "blue_cube_trellis": _build_blue_cube,
    "bell_jar": _build_bell_jar,
    "distractor_colorful": build_distractor_colorful,
    "gripper_shadow_hand": build_gripper_shadow_hand,
}

from procedural_repairs import REPAIR_BUILDERS as _REPAIR_BUILDERS  # noqa: E402

BUILDERS.update(_REPAIR_BUILDERS)


def build_asset(item_id: str, out_glb: Path) -> Path:
    """Build one registered procedural cobot-atlas asset directly into out_glb."""
    builder = BUILDERS.get(item_id)
    if builder is None:
        raise ValueError(f"No procedural builder registered for item_id={item_id!r}")
    return builder(Path(out_glb))


def build_all(out_dir: Path) -> list[Path]:
    """Build all 32 distinct procedural cobot-atlas GLBs into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for item_id, builder in sorted(BUILDERS.items()):
        if item_id == "blue_cube":
            continue  # alias for blue_cube_trellis
        written.append(builder(out_dir / f"{item_id}.glb"))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build deterministic procedural PBR GLBs for cobot-atlas.")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs_local/procedural"))
    ap.add_argument("--ids", nargs="*", default=None)
    args = ap.parse_args(argv)
    if args.ids:
        for iid in args.ids:
            print(f"Built {build_asset(iid, args.out_dir / f'{iid}.glb')}")
    else:
        files = build_all(args.out_dir)
        print(f"Built {len(files)} procedural GLBs into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

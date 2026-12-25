#!/usr/bin/env python3
"""Deterministic PBR GLB -> high-fidelity anisotropic 2D-surfel Gaussian Splats (.spz / .sog / .splat).

Converts unit-normalized Y-up glTF 2.0 (GLB) meshes into crisp, gap-free,
noise-free tangent-aligned 2D-surfel 3D Gaussian Splats across universal
production containers:

  * `.spz`  — Niantic SPZ v2 (gzip-compressed, RUB Y-up): native in SparkJS
              (0.1.x through 2.4+), Niantic Scaniverse, CREBAIN, and Melkor.
  * `.sog`  — PlayCanvas SOG v2 zip bundle (Morton-sorted lossless WebP
              textures + 256-entry codebooks): native in BOTH latest PlayCanvas
              Engine (2.25+) / SuperSplat AND latest SparkJS (2.4+).
  * `.splat` — Legacy 32-byte antimatter15 format (optional).

Sampling and shading:
  * Regular barycentric sub-triangle lattice sampling (zero Poisson clumping or
    Monte Carlo stipple artifacts on flat panels, fiducial boards, or woodgrain).
  * Per-triangle adaptive surfel radius matched to exact local sub-triangle area
    with ultra-thin normal extent (0.04 * radius) so thin boards and rims never
    suffer back-face bleed-through.
  * Accurate linear/sRGB PBR baseColorTexture & baseColorFactor sampling plus
    balanced soft-shoulder studio irradiance baking so 3D curvature reads cleanly
    in standard unlit Gaussian splat viewers.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh

SH_C0 = 0.2820947917738949


@dataclass(frozen=True)
class SplatCloud:
    positions: np.ndarray   # (N, 3) float32
    scales: np.ndarray      # (N, 3) float32 linear radii (not log)
    rotations: np.ndarray   # (N, 4) float32 unit quaternions (x, y, z, w)
    rgb: np.ndarray         # (N, 3) float32 sRGB in [0, 1]
    opacity: np.ndarray     # (N,) float32 alpha in (0, 1)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(srgb, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _normals_to_xyzw_quaternions(normals: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternions (x, y, z, w) rotating +Z onto each unit normal."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    z = np.broadcast_to(np.array([0.0, 0.0, 1.0], dtype=np.float32), n.shape)
    dots = np.clip(n[:, 2], -1.0, 1.0)
    axis = np.cross(z, n)
    quat = np.column_stack([axis, 1.0 + dots]).astype(np.float32)
    anti = dots < -0.9999
    if bool(anti.any()):
        quat[anti] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-8)
    return quat


def _barycentric_lattice(order: int) -> np.ndarray:
    """Exact centroids of the order^2 congruent sub-triangles inside the unit triangle."""
    if order <= 1:
        return np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
    rows: list[tuple[float, float, float]] = []
    inv = 1.0 / float(order)
    for i in range(order):
        for j in range(order - i):
            # Upward sub-triangle centroid
            u = (i + 1.0 / 3.0) * inv
            v = (j + 1.0 / 3.0) * inv
            rows.append((1.0 - u - v, u, v))
            # Downward sub-triangle centroid
            if i + j < order - 1:
                u2 = (i + 2.0 / 3.0) * inv
                v2 = (j + 2.0 / 3.0) * inv
                rows.append((1.0 - u2 - v2, u2, v2))
    return np.asarray(rows, dtype=np.float64)


def _stratified_mesh_samples(
    geom: trimesh.Trimesh,
    target_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (face_indices, barycentric_coords, per_sample_subtriangle_area) with zero clumping."""
    areas = np.asarray(geom.area_faces, dtype=np.float64)
    total_area = float(areas.sum())
    if total_area <= 1e-12 or not len(areas):
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)

    expected = areas * (float(target_count) / total_area)
    # Every triangle whose expected share >= 0.5 gets a regular sub-triangle lattice of order m >= 1.
    # Tiny sliver triangles (< 0.5 share) are sampled proportionally without over-allocating.
    big_mask = expected >= 0.5
    face_chunks: list[np.ndarray] = []
    bary_chunks: list[np.ndarray] = []
    area_chunks: list[np.ndarray] = []

    if bool(big_mask.any()):
        big_idx = np.nonzero(big_mask)[0]
        # Cap lattice order per single giant quad so a single face stays fast and balanced
        orders = np.clip(np.rint(np.sqrt(expected[big_idx])).astype(np.int64), 1, 260)
        for order in np.unique(orders):
            f_group = big_idx[orders == order]
            lat = _barycentric_lattice(int(order))
            m2 = len(lat)
            face_chunks.append(np.repeat(f_group, m2))
            bary_chunks.append(np.tile(lat, (len(f_group), 1)))
            area_chunks.append(np.repeat(areas[f_group] / float(m2), m2))

    small_mask = (~big_mask) & (areas > 1e-12)
    if bool(small_mask.any()):
        small_idx = np.nonzero(small_mask)[0]
        # Guarantee every visible triangle gets a centroid when budget allows (zero micro-pinholes)
        if len(small_idx) <= max(target_count, 100_000):
            face_chunks.append(small_idx)
            bary_chunks.append(np.full((len(small_idx), 3), 1.0 / 3.0, dtype=np.float64))
            area_chunks.append(np.maximum(areas[small_idx], 1e-8))
        else:
            n_small = int(round(float(expected[small_idx].sum())))
            if n_small > 0:
                probs = areas[small_idx] / float(areas[small_idx].sum())
                chosen = rng.choice(small_idx, size=n_small, p=probs)
                face_chunks.append(chosen)
                bary_chunks.append(np.full((n_small, 3), 1.0 / 3.0, dtype=np.float64))
                area_chunks.append(np.maximum(areas[chosen], total_area / max(float(target_count), 1.0)))

    if not face_chunks:
        chosen = np.arange(len(areas), dtype=np.int64)
        return chosen, np.full((len(chosen), 3), 1.0 / 3.0), np.maximum(areas, 1e-8)

    return np.concatenate(face_chunks), np.vstack(bary_chunks), np.concatenate(area_chunks)


def _sample_material_srgb(
    mesh: trimesh.Trimesh,
    face_idx: np.ndarray,
    bary: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    """Return per-sample sRGB albedo in [0, 1] plus (roughness, metallic, alpha)."""
    mat = getattr(getattr(mesh, "visual", None), "material", None)
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    tex = getattr(mat, "baseColorTexture", None)
    roughness = float(getattr(mat, "roughnessFactor", 0.5) if getattr(mat, "roughnessFactor", None) is not None else 0.5)
    metallic = float(getattr(mat, "metallicFactor", 0.0) if getattr(mat, "metallicFactor", None) is not None else 0.0)

    raw_bcf = getattr(mat, "baseColorFactor", None)
    if raw_bcf is not None and len(raw_bcf) >= 3:
        bcf = np.asarray(raw_bcf[:4] if len(raw_bcf) >= 4 else [*raw_bcf[:3], 1.0], dtype=np.float32)
        if bcf.max() > 1.0:
            bcf = bcf / 255.0
        factor_lin = bcf[:3]
        alpha = float(bcf[3])
    else:
        factor_lin = np.ones(3, dtype=np.float32)
        alpha = 1.0

    mat_name = str(getattr(mat, "name", "") or "").lower()
    if "glass" in mat_name or "acrylic" in mat_name:
        alpha = min(alpha, 0.36)

    if uv is not None and tex is not None and len(uv) == len(mesh.vertices):
        tri_uv = np.asarray(uv, dtype=np.float64)[mesh.faces[face_idx]]
        p_uv = np.einsum("ij,ijk->ik", bary, tri_uv)
        arr = np.asarray(tex.convert("RGB"), dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        tx = np.clip(np.rint(np.mod(p_uv[:, 0], 1.0) * (w - 1)).astype(np.int64), 0, w - 1)
        ty = np.clip(np.rint((1.0 - np.mod(p_uv[:, 1], 1.0)) * (h - 1)).astype(np.int64), 0, h - 1)
        tex_lin = _srgb_to_linear(arr[ty, tx])
        return _linear_to_srgb(tex_lin * factor_lin[None, :]).astype(np.float32), roughness, metallic, alpha

    vcols = getattr(getattr(mesh, "visual", None), "vertex_colors", None)
    if vcols is not None and len(vcols) == len(mesh.vertices):
        vc = np.asarray(vcols[:, :3], dtype=np.float32) / 255.0
        srgb = np.einsum("ij,ijk->ik", bary, vc[mesh.faces[face_idx]])
        return np.clip(srgb, 0.0, 1.0).astype(np.float32), roughness, metallic, alpha

    srgb_solid = _linear_to_srgb(factor_lin)
    return np.tile(srgb_solid.astype(np.float32), (len(face_idx), 1)), roughness, metallic, alpha


def _bake_studio_shading(
    srgb: np.ndarray,
    normals: np.ndarray,
    *,
    roughness: float,
    metallic: float,
) -> np.ndarray:
    """Apply bright, color-faithful studio illumination matching neutral studio PBR renders."""
    n = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    key_dir = np.array([-0.32, 0.86, 0.39], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    rim_dir = np.array([0.55, 0.35, -0.75], dtype=np.float32)
    rim_dir /= np.linalg.norm(rim_dir)

    hemi = 0.86 + 0.16 * (0.5 * (n[:, 1] + 1.0))
    ndotl = np.clip(np.einsum("ij,j->i", n, key_dir), 0.0, 1.0)
    rim = np.clip(np.einsum("ij,j->i", n, rim_dir), 0.0, 1.0)
    # Bright neutral gain (~0.94..1.24) keeps pastel woods/ceramics true to studio albedo while showing 3D form
    gain = hemi + 0.22 * ndotl + 0.06 * rim

    lin = _srgb_to_linear(srgb)
    lit = lin * gain[:, None]
    if metallic > 0.25 or roughness < 0.35:
        h_vec = key_dir + np.array([0.25, 0.35, 0.90], dtype=np.float32)
        h_vec /= np.linalg.norm(h_vec)
        spec_pow = max(6.0, 28.0 * (1.0 - roughness))
        spec = np.power(np.clip(np.einsum("ij,j->i", n, h_vec), 0.0, 1.0), spec_pow)
        lit = lit + (0.12 * (0.5 * metallic + 0.5 * (1.0 - roughness))) * spec[:, None]
    # Gentle neutral shoulder avoids harsh clipping without darkening midtones
    lit = np.where(lit <= 0.82, lit, 0.82 + 0.18 * (1.0 - np.exp(-(lit - 0.82) / 0.35)))
    return _linear_to_srgb(np.clip(lit, 0.0, 1.0)).astype(np.float32)


def sample_glb_to_splats(
    glb_path: Path,
    *,
    n_gaussians: int = 150_000,
    seed: int = 42,
    bake_shading: bool = True,
) -> SplatCloud:
    """Convert a textured/PBR GLB scene into a deterministic, regular-lattice 2D-surfel SplatCloud."""
    scene = trimesh.load(str(glb_path), force="scene")
    geoms: list[trimesh.Trimesh] = []
    for node in scene.graph.nodes_geometry:
        tfm, gname = scene.graph[node]
        geom = scene.geometry[gname].copy()
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces) and len(geom.vertices):
            geom.apply_transform(tfm)
            geoms.append(geom)
    if not geoms:
        raise ValueError(f"No triangle geometry found in {glb_path}")

    rng = np.random.default_rng(seed)
    areas = np.array([max(float(g.area), 1e-8) for g in geoms], dtype=np.float64)
    total_area = float(areas.sum())

    pos_parts, scl_parts, rot_parts, rgb_parts, opa_parts = [], [], [], [], []
    for geom, area in zip(geoms, areas):
        target_k = max(256, int(round(n_gaussians * (area / total_area))))
        face_idx, bary, sub_areas = _stratified_mesh_samples(geom, target_k, rng)
        if not len(face_idx):
            continue

        tri_v = geom.vertices[geom.faces[face_idx]]
        pts = np.einsum("ij,ijk->ik", bary, tri_v).astype(np.float32)

        v_nrm = np.asarray(geom.vertex_normals, dtype=np.float64)
        if len(v_nrm) == len(geom.vertices):
            nrm = np.einsum("ij,ijk->ik", bary, v_nrm[geom.faces[face_idx]])
            norms = np.linalg.norm(nrm, axis=1, keepdims=True)
            bad = norms[:, 0] < 1e-6
            if bool(bad.any()):
                nrm[bad] = geom.face_normals[face_idx[bad]]
                norms = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = (nrm / np.maximum(norms, 1e-8)).astype(np.float32)
        else:
            nrm = np.asarray(geom.face_normals[face_idx], dtype=np.float32)

        srgb, rough, metal, alpha = _sample_material_srgb(geom, face_idx, bary)
        if bake_shading:
            srgb = _bake_studio_shading(srgb, nrm, roughness=rough, metallic=metal)

        # Exact per-surfel radius from local sub-triangle area (1.42x overlap guarantees zero
        # inter-surfel pinholes and zero back-face ghosting), ultra-thin along normal (0.04x).
        rad = np.clip(np.sqrt(sub_areas / np.pi) * 1.42, 3.0e-4, 0.028).astype(np.float32)
        thick = np.maximum(rad * 0.04, 1.0e-4).astype(np.float32)
        scl = np.column_stack([rad, rad, thick])
        rot = _normals_to_xyzw_quaternions(nrm)
        opa = np.full(len(pts), float(np.clip(alpha * 0.996, 0.15, 0.998)), dtype=np.float32)

        pos_parts.append(pts)
        scl_parts.append(scl)
        rot_parts.append(rot)
        rgb_parts.append(srgb)
        opa_parts.append(opa)

    return SplatCloud(
        positions=np.vstack(pos_parts),
        scales=np.vstack(scl_parts),
        rotations=np.vstack(rot_parts),
        rgb=np.vstack(rgb_parts),
        opacity=np.concatenate(opa_parts),
    )


def write_spz(cloud: SplatCloud, out_path: Path) -> Path:
    """Atomically pack SplatCloud into universally compatible Niantic SPZ v2 (gzip)."""
    import spz

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gc = spz.GaussianCloud()
    gc.sh_degree = 0
    gc.positions = cloud.positions.astype(np.float32).reshape(-1)
    gc.scales = np.log(np.clip(cloud.scales, 1e-5, 1.0)).astype(np.float32).reshape(-1)
    gc.rotations = cloud.rotations.astype(np.float32).reshape(-1)
    opa = np.clip(cloud.opacity, 1e-4, 1.0 - 1e-4)
    gc.alphas = np.log(opa / (1.0 - opa)).astype(np.float32).reshape(-1)
    gc.colors = ((cloud.rgb - 0.5) / SH_C0).astype(np.float32).reshape(-1)

    tmp = out_path.with_suffix(".tmp.spz")
    try:
        opts = spz.PackOptions()
        if hasattr(opts, "version"):
            opts.version = 2
        if hasattr(opts, "from_coord") and hasattr(spz, "CoordinateSystem"):
            opts.from_coord = spz.CoordinateSystem.RUB
        ok = spz.save_spz(gc, opts, str(tmp))
        if not ok or not tmp.is_file():
            raise RuntimeError(f"spz.save_spz failed for {out_path}")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def write_splat(cloud: SplatCloud, out_path: Path) -> Path:
    """Atomically write universal 32-byte antimatter15 .splat format."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(cloud.positions)
    order = np.argsort(-(np.prod(cloud.scales, axis=1) * cloud.opacity))
    pos = cloud.positions[order].astype("<f4")
    scl = cloud.scales[order].astype("<f4")
    rgba = np.column_stack([
        np.clip(np.round(cloud.rgb[order] * 255.0), 0, 255),
        np.clip(np.round(cloud.opacity[order] * 255.0), 0, 255),
    ]).astype(np.uint8)
    q_xyzw = cloud.rotations[order]
    q_wxyz = np.column_stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]])
    q_u8 = np.clip(np.round(q_wxyz * 128.0 + 128.0), 0, 255).astype(np.uint8)

    buf = np.empty((n, 32), dtype=np.uint8)
    buf[:, 0:12] = pos.view(np.uint8).reshape(n, 12)
    buf[:, 12:24] = scl.view(np.uint8).reshape(n, 12)
    buf[:, 24:28] = rgba
    buf[:, 28:32] = q_u8

    tmp = out_path.with_suffix(".tmp.splat")
    try:
        tmp.write_bytes(buf.tobytes())
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def _morton_sort_order(positions: np.ndarray) -> np.ndarray:
    """Return spatial 3D Morton-code ordering for cache coherence and WebP compressibility."""
    n = len(positions)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    lo = positions.min(axis=0)
    span = np.maximum(positions.max(axis=0) - lo, 1e-6)
    q = np.clip(np.rint(((positions - lo) / span) * 1023.0), 0, 1023).astype(np.uint32)

    def _part1by2(x: np.ndarray) -> np.ndarray:
        x = (x | (x << 16)) & np.uint32(0x030000FF)
        x = (x | (x << 8)) & np.uint32(0x0300F00F)
        x = (x | (x << 4)) & np.uint32(0x030C30C3)
        x = (x | (x << 2)) & np.uint32(0x09249249)
        return x

    codes = _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << np.uint32(1)) | (_part1by2(q[:, 2]) << np.uint32(2))
    return np.argsort(codes, kind="mergesort")


def _encode_lossless_webp(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="WEBP", lossless=True, quality=75, method=4)
    return buf.getvalue()


def _quantize_uniform_codebook(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Quantize float values onto a 256-entry sorted codebook with O(N) precision."""
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-7:
        hi = lo + 1e-4
    codebook = np.linspace(lo, hi, 256, dtype=np.float32)
    idx = np.clip(np.rint((values - lo) * (255.0 / (hi - lo))), 0, 255).astype(np.uint8)
    return idx, [float(v) for v in codebook]


def write_sog(cloud: SplatCloud, out_path: Path) -> Path:
    """Atomically pack SplatCloud into PlayCanvas SOG v2 (.sog) zip bundle.

    Natively loaded by BOTH latest PlayCanvas Engine (2.25+ / SuperSplat) AND
    latest SparkJS (2.4+ via SplatFileType.PCSOGSZIP).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(cloud.positions)
    order = _morton_sort_order(cloud.positions)
    pos = cloud.positions[order].astype(np.float32)
    log_s = np.log(np.clip(cloud.scales[order], 1e-5, 1.0)).astype(np.float32)
    q_xyzw = cloud.rotations[order].astype(np.float32)
    dc = ((cloud.rgb[order].astype(np.float32) - 0.5) / SH_C0).astype(np.float32)
    opa = np.clip(cloud.opacity[order].astype(np.float32), 0.0, 1.0)

    width = ((int(math.ceil(math.sqrt(max(n, 1)))) + 3) // 4) * 4
    height = ((int(math.ceil(max(n, 1) / width)) + 3) // 4) * 4
    total = width * height

    # 1. Positions: signed log1p -> 16-bit split across means_l (low byte) & means_u (high byte)
    t_pos = np.sign(pos) * np.log1p(np.abs(pos))
    p_min = t_pos.min(axis=0).astype(np.float64)
    p_max = t_pos.max(axis=0).astype(np.float64)
    p_span = np.where((p_max - p_min) < 1e-7, 1e-4, p_max - p_min)
    p_max = p_min + p_span
    q16 = np.clip(np.rint(((t_pos - p_min) / p_span) * 65535.0), 0, 65535).astype(np.uint16)

    means_l = np.zeros((total, 4), dtype=np.uint8)
    means_u = np.zeros((total, 4), dtype=np.uint8)
    means_l[:n, :3] = (q16 & np.uint16(0xFF)).astype(np.uint8)
    means_u[:n, :3] = ((q16 >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
    means_l[:, 3] = 255
    means_u[:, 3] = 255

    # 2. Quaternions: smallest-three in (w, x, y, z) order; alpha = 252 + dropped_index
    q_wxyz = np.column_stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]])
    q_wxyz /= np.maximum(np.linalg.norm(q_wxyz, axis=1, keepdims=True), 1e-8)
    mode = np.argmax(np.abs(q_wxyz), axis=1).astype(np.int64)
    rows = np.arange(n)
    neg = q_wxyz[rows, mode] < 0.0
    q_wxyz[neg] = -q_wxyz[neg]
    kept = np.empty((n, 3), dtype=np.float32)
    for m_idx, cols in ((0, (1, 2, 3)), (1, (0, 2, 3)), (2, (0, 1, 3)), (3, (0, 1, 2))):
        sel = mode == m_idx
        if bool(sel.any()):
            kept[sel] = q_wxyz[sel][:, cols]
    q_rgb = np.clip(np.rint((kept / math.sqrt(2.0) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    quats = np.zeros((total, 4), dtype=np.uint8)
    quats[:n, :3] = q_rgb
    quats[:n, 3] = (252 + mode).astype(np.uint8)
    quats[n:, 3] = 252

    # 3. Scales: 256-entry codebook on log-scales
    s_idx, s_codebook = _quantize_uniform_codebook(log_s)
    scales_img = np.zeros((total, 4), dtype=np.uint8)
    scales_img[:n, :3] = s_idx
    scales_img[:, 3] = 255

    # 4. SH0 color + linear alpha in [0, 255]
    c_idx, c_codebook = _quantize_uniform_codebook(dc)
    sh0_img = np.zeros((total, 4), dtype=np.uint8)
    sh0_img[:n, :3] = c_idx
    sh0_img[:n, 3] = np.clip(np.rint(opa * 255.0), 0, 255).astype(np.uint8)

    meta = {
        "version": 2,
        "asset": {"generator": "cobot-atlas splat_export"},
        "count": int(n),
        "means": {
            "mins": [float(v) for v in p_min],
            "maxs": [float(v) for v in p_max],
            "files": ["means_l.webp", "means_u.webp"],
        },
        "scales": {
            "codebook": s_codebook,
            "files": ["scales.webp"],
        },
        "quats": {
            "files": ["quats.webp"],
        },
        "sh0": {
            "codebook": c_codebook,
            "files": ["sh0.webp"],
        },
    }

    tmp = out_path.with_suffix(".tmp.sog")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("meta.json", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
            zf.writestr("means_l.webp", _encode_lossless_webp(means_l.reshape(height, width, 4)))
            zf.writestr("means_u.webp", _encode_lossless_webp(means_u.reshape(height, width, 4)))
            zf.writestr("quats.webp", _encode_lossless_webp(quats.reshape(height, width, 4)))
            zf.writestr("scales.webp", _encode_lossless_webp(scales_img.reshape(height, width, 4)))
            zf.writestr("sh0.webp", _encode_lossless_webp(sh0_img.reshape(height, width, 4)))
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)
    return out_path


def convert_glb(
    glb_path: Path,
    *,
    spz_out: Path | None = None,
    sog_out: Path | None = None,
    splat_out: Path | None = None,
    n_gaussians: int = 150_000,
    seed: int = 42,
    bake_shading: bool = True,
) -> dict[str, Any]:
    cloud = sample_glb_to_splats(glb_path, n_gaussians=n_gaussians, seed=seed, bake_shading=bake_shading)
    result: dict[str, Any] = {"gaussians": int(len(cloud.positions))}
    if spz_out is not None:
        write_spz(cloud, spz_out)
        result["spz"] = str(spz_out)
        result["spz_bytes"] = spz_out.stat().st_size
    if sog_out is not None:
        write_sog(cloud, sog_out)
        result["sog"] = str(sog_out)
        result["sog_bytes"] = sog_out.stat().st_size
    if splat_out is not None:
        write_splat(cloud, splat_out)
        result["splat"] = str(splat_out)
        result["splat_bytes"] = splat_out.stat().st_size
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert PBR GLB mesh into .spz / .sog / .splat Gaussian splats.")
    ap.add_argument("glb", type=Path, help="Input GLB path")
    ap.add_argument("--spz", type=Path, default=None, help="Output .spz path (SparkJS / Niantic)")
    ap.add_argument("--sog", type=Path, default=None, help="Output .sog path (PlayCanvas 2.25+ & SparkJS 2.4+)")
    ap.add_argument("--splat", type=Path, default=None, help="Output .splat path (legacy antimatter15)")
    ap.add_argument("--gaussians", type=int, default=150_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unlit", action="store_true", help="Disable subtle studio shading bake")
    args = ap.parse_args(argv)
    if args.spz is None and args.sog is None and args.splat is None:
        args.spz = args.glb.with_suffix(".spz")
    print(convert_glb(
        args.glb, spz_out=args.spz, sog_out=args.sog, splat_out=args.splat,
        n_gaussians=args.gaussians, seed=args.seed, bake_shading=not args.unlit,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

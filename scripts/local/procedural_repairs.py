"""Extended deterministic PBR procedural builders for cobot-atlas asset repairs.

Provides clean, watertight, smooth-normal glTF 2.0 builders for wooden alphabet
blocks (A-Z), flat BGA semiconductor packages, 6-sided dice, directional/zone
markers, matte/metallic primitive solids, desktop calculator, framed photograph,
sculpted silver heart pendant, and 5mm through-hole green LED.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from procedural_builders import (
    _extrude_prism,
    chamfered_box,
    export_scene_glb,
    load_font,
    solid_mat,
)


def _uv_quad(w: float, h: float) -> trimesh.Trimesh:
    hw, hh = 0.5 * w, 0.5 * h
    verts = np.array([[-hw, -hh, 0.0], [hw, -hh, 0.0], [hw, hh, 0.0], [-hw, hh, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    m.visual = trimesh.visual.TextureVisuals(uv=uv)
    return m


def _textured_mat(
    name: str,
    img: Image.Image,
    *,
    roughness: float = 0.52,
    metallic: float = 0.02,
) -> trimesh.visual.material.PBRMaterial:
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorTexture=img.convert("RGBA"),
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        roughnessFactor=roughness,
        metallicFactor=metallic,
    )


def _add_face_quad(
    scene: trimesh.Scene,
    name: str,
    img: Image.Image,
    w: float,
    h: float,
    transform: np.ndarray,
    *,
    roughness: float = 0.52,
    metallic: float = 0.02,
) -> None:
    quad = _uv_quad(w, h)
    quad.apply_transform(transform)
    quad.visual = trimesh.visual.TextureVisuals(
        uv=quad.visual.uv,
        material=_textured_mat(name, img, roughness=roughness, metallic=metallic),
    )
    scene.add_geometry(quad, node_name=name)


def _wood_grain_image(size: int, seed: int, tint: tuple[int, int, int] = (232, 206, 166)) -> Image.Image:
    """Deterministic warm maple/birch wood-grain texture."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    wave = (
        np.sin(2.0 * math.pi * (xx * 7.5 + 0.06 * np.sin(2.0 * math.pi * yy * 2.0 + phase))) * 0.55
        + np.sin(2.0 * math.pi * (xx * 19.0 + 0.03 * np.cos(2.0 * math.pi * yy * 3.5))) * 0.25
        + rng.normal(0.0, 0.08, (size, size)).astype(np.float32)
    )
    base = np.asarray(tint, dtype=np.float32)[None, None, :]
    img_arr = np.clip(base + wave[:, :, None] * np.array([13.0, 11.0, 9.0], dtype=np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(img_arr, mode="RGB")


# ----------------------------------------------------------- 1. Letter Blocks A-Z
_BLOCK_PALETTE = [
    (194, 46, 42),   # classic toy crimson
    (36, 92, 168),   # cobalt blue
    (42, 128, 72),   # forest green
    (204, 132, 28),  # warm ochre
]


def _make_letter_face(letter: str, accent: tuple[int, int, int], seed: int) -> Image.Image:
    sz = 512
    im = _wood_grain_image(sz, seed)
    dr = ImageDraw.Draw(im)
    # Classic wooden toy block double border
    pad = 36
    dr.rectangle([pad, pad, sz - pad, sz - pad], outline=accent, width=18)
    dr.rectangle([pad + 26, pad + 26, sz - pad - 26, sz - pad - 26], outline=(165, 134, 96), width=4)
    # Centered bold letter
    font = load_font(285)
    bbox = dr.textbbox((0, 0), letter, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (sz - tw) / 2.0 - bbox[0]
    ty = (sz - th) / 2.0 - bbox[1]
    # Subtle carved wood shadow + crisp painted letter
    dr.text((tx + 4, ty + 5), letter, fill=(132, 102, 68), font=font)
    dr.text((tx, ty), letter, fill=accent, font=font)
    return im


def _build_letter_block(letter: str) -> Callable[[Path], Path]:
    idx = ord(letter.upper()) - ord("A")
    accent = _BLOCK_PALETTE[idx % len(_BLOCK_PALETTE)]

    def _builder(out_glb: Path) -> Path:
        scene = trimesh.Scene()
        body = chamfered_box((1.0, 1.0, 1.0), bevel=0.055)
        body.visual = trimesh.visual.TextureVisuals(
            material=solid_mat("maple_wood", (226, 198, 156, 255), roughness=0.62, metallic=0.0)
        )
        scene.add_geometry(body, node_name="wood_body")

        face_w = 0.885
        off = 0.5012
        img_main = _make_letter_face(letter.upper(), accent, seed=100 + idx)
        # 4 upright sides + top + bottom
        roty = trimesh.transformations.rotation_matrix
        rotx = trimesh.transformations.rotation_matrix
        t_mat = trimesh.transformations.translation_matrix
        faces = [
            ("front", t_mat([0, 0, off])),
            ("back", t_mat([0, 0, -off]) @ roty(math.pi, [0, 1, 0])),
            ("right", t_mat([off, 0, 0]) @ roty(math.pi / 2, [0, 1, 0])),
            ("left", t_mat([-off, 0, 0]) @ roty(-math.pi / 2, [0, 1, 0])),
            ("top", t_mat([0, off, 0]) @ rotx(-math.pi / 2, [1, 0, 0])),
            ("bottom", t_mat([0, -off, 0]) @ rotx(math.pi / 2, [1, 0, 0])),
        ]
        for fname, tfm in faces:
            _add_face_quad(scene, f"face_{fname}", img_main, face_w, face_w, tfm, roughness=0.58, metallic=0.0)
        return export_scene_glb(scene, out_glb)

    return _builder


# ----------------------------------------------------------- 2. Flat BGA IC Chips
def _make_bga_top_texture(variant: int) -> Image.Image:
    sz = 512
    im = Image.new("RGB", (sz, sz), (34, 36, 40))
    rng = np.random.default_rng(700 + variant)
    arr = np.asarray(im, dtype=np.float32) + rng.normal(0.0, 2.2, (sz, sz, 3))
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    dr = ImageDraw.Draw(im)
    # Pin-1 laser fiducial dot in top-left corner
    dr.ellipse([48, 48, 86, 86], fill=(182, 186, 192))
    dr.rectangle([24, 24, sz - 24, sz - 24], outline=(52, 55, 60), width=4)
    f_big = load_font(54)
    f_sm = load_font(34)
    code = f"BGA-{144 + (variant % 6) * 32}"
    lot = f"26{variant:02d}K  MAL"
    dr.text((112, 175), code, fill=(176, 180, 186), font=f_big)
    dr.text((116, 255), f"IC-V{variant:02d}X", fill=(148, 152, 158), font=f_sm)
    dr.text((116, 315), lot, fill=(134, 138, 144), font=f_sm)
    return im


def _build_bga_chip(variant: int) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        scene = trimesh.Scene()
        # Subtle clean geometry variation by variant index
        grid_n = 10 if variant % 2 == 0 else 8
        pcb_rgba = (26, 78, 50, 255) if variant % 3 != 0 else (28, 44, 62, 255)

        ball_r = 0.028
        sub_h = 0.055
        cap_h = 0.115
        # PCB interposer substrate
        sub = chamfered_box((1.0, sub_h, 1.0), bevel=0.012)
        sub.apply_translation([0.0, ball_r * 1.65 + sub_h * 0.5, 0.0])
        sub.visual = trimesh.visual.TextureVisuals(material=solid_mat("bga_pcb", pcb_rgba, roughness=0.45, metallic=0.08))
        scene.add_geometry(sub, node_name="bga_pcb")

        # Matte charcoal epoxy overmold cap
        cap = chamfered_box((0.88, cap_h, 0.88), bevel=0.024)
        cap.apply_translation([0.0, ball_r * 1.65 + sub_h + cap_h * 0.5 - 0.004, 0.0])
        cap.visual = trimesh.visual.TextureVisuals(material=solid_mat("bga_epoxy", (34, 36, 40, 255), roughness=0.58, metallic=0.04))
        scene.add_geometry(cap, node_name="bga_epoxy")

        # Laser-etched top marking quad
        top_y = ball_r * 1.65 + sub_h + cap_h - 0.0025
        tfm = trimesh.transformations.translation_matrix([0, top_y, 0]) @ trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
        _add_face_quad(scene, "bga_label", _make_bga_top_texture(variant), 0.82, 0.82, tfm, roughness=0.56, metallic=0.05)

        # Tiny gold corner alignment pads on PCB
        gold = solid_mat("gold_pad", (212, 174, 66, 255), roughness=0.28, metallic=0.88)
        for sx in (-0.455, 0.455):
            for sz in (-0.455, 0.455):
                pad = trimesh.creation.box((0.045, 0.008, 0.045))
                pad.apply_translation([sx, ball_r * 1.65 + sub_h + 0.002, sz])
                pad.visual = trimesh.visual.TextureVisuals(material=gold)
                scene.add_geometry(pad, node_name=f"pad_{sx:.2f}_{sz:.2f}")

        # Solder-ball grid array fused directly into bottom of PCB (zero floating parts!)
        coords = np.linspace(-0.42, 0.42, grid_n)
        balls = []
        base_sphere = trimesh.creation.icosphere(subdivisions=2, radius=ball_r)
        for ix, x in enumerate(coords):
            for iz, z in enumerate(coords):
                # Keep perimeter 2 rings + inner thermal pad for authentic BGA look
                on_ring = ix in (0, 1, grid_n - 2, grid_n - 1) or iz in (0, 1, grid_n - 2, grid_n - 1)
                in_center = (grid_n // 2 - 1 <= ix <= grid_n // 2) and (grid_n // 2 - 1 <= iz <= grid_n // 2)
                if not (on_ring or in_center):
                    continue
                b = base_sphere.copy()
                b.apply_translation([float(x), ball_r, float(z)])
                balls.append(b)
        solder = trimesh.util.concatenate(balls)
        solder.visual = trimesh.visual.TextureVisuals(material=solid_mat("solder_balls", (206, 210, 216, 255), roughness=0.22, metallic=0.92))
        scene.add_geometry(solder, node_name="solder_balls")
        return export_scene_glb(scene, out_glb)

    return _builder


# ----------------------------------------------------------- 3. Six-Sided Dice
_PIP_LAYOUTS: dict[int, list[tuple[float, float]]] = {
    1: [(0.0, 0.0)],
    2: [(-0.24, -0.24), (0.24, 0.24)],
    3: [(-0.24, -0.24), (0.0, 0.0), (0.24, 0.24)],
    4: [(-0.24, -0.24), (0.24, -0.24), (-0.24, 0.24), (0.24, 0.24)],
    5: [(-0.24, -0.24), (0.24, -0.24), (0.0, 0.0), (-0.24, 0.24), (0.24, 0.24)],
    6: [(-0.24, -0.25), (0.24, -0.25), (-0.24, 0.0), (0.24, 0.0), (-0.24, 0.25), (0.24, 0.25)],
}


def _make_die_face_img(pips: int, bg: tuple[int, int, int] = (244, 240, 230)) -> Image.Image:
    sz = 384
    im = Image.new("RGB", (sz, sz), bg)
    dr = ImageDraw.Draw(im)
    r = int(sz * 0.088)
    for px, py in _PIP_LAYOUTS[pips]:
        cx = int(sz * (0.5 + px))
        cy = int(sz * (0.5 + py))
        dr.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3], fill=(195, 190, 178))
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(24, 26, 30))
    return im


def _add_single_die(
    scene: trimesh.Scene,
    prefix: str,
    transform: np.ndarray,
    *,
    bg: tuple[int, int, int] = (244, 240, 230),
) -> None:
    body = chamfered_box((1.0, 1.0, 1.0), bevel=0.115)
    body.apply_transform(transform)
    body.visual = trimesh.visual.TextureVisuals(material=solid_mat(f"{prefix}_ivory", (*bg, 255), roughness=0.28, metallic=0.02))
    scene.add_geometry(body, node_name=f"{prefix}_body")

    face_w, off = 0.77, 0.5015
    roty = trimesh.transformations.rotation_matrix
    rotx = trimesh.transformations.rotation_matrix
    t_mat = trimesh.transformations.translation_matrix
    # Standard opposite-sum-7 layout: top=6, bottom=1, front=2, back=5, right=3, left=4
    face_specs = [
        ("top6", 6, t_mat([0, off, 0]) @ rotx(-math.pi / 2, [1, 0, 0])),
        ("bot1", 1, t_mat([0, -off, 0]) @ rotx(math.pi / 2, [1, 0, 0])),
        ("frt2", 2, t_mat([0, 0, off])),
        ("bck5", 5, t_mat([0, 0, -off]) @ roty(math.pi, [0, 1, 0])),
        ("rgt3", 3, t_mat([off, 0, 0]) @ roty(math.pi / 2, [0, 1, 0])),
        ("lft4", 4, t_mat([-off, 0, 0]) @ roty(-math.pi / 2, [0, 1, 0])),
    ]
    for fname, pips, local_tfm in face_specs:
        _add_face_quad(scene, f"{prefix}_{fname}", _make_die_face_img(pips, bg=bg), face_w, face_w, transform @ local_tfm, roughness=0.28, metallic=0.02)


def _build_single_die(bg: tuple[int, int, int] = (244, 240, 230)) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        scene = trimesh.Scene()
        _add_single_die(scene, "die", np.eye(4), bg=bg)
        return export_scene_glb(scene, out_glb)
    return _builder


def _build_dice_set_6sided(out_glb: Path) -> Path:
    """Cluster of 5 crisp ivory 6-sided dice arranged neatly on a tabletop."""
    scene = trimesh.Scene()
    rotx = trimesh.transformations.rotation_matrix
    roty = trimesh.transformations.rotation_matrix
    rotz = trimesh.transformations.rotation_matrix
    t_mat = trimesh.transformations.translation_matrix
    placements = [
        ("d0", t_mat([-0.68, 0.0, -0.52]) @ roty(0.28, [0, 1, 0])),
        ("d1", t_mat([0.55, 0.0, -0.58]) @ roty(-0.35, [0, 1, 0]) @ rotx(math.pi / 2, [1, 0, 0])),
        ("d2", t_mat([-0.75, 0.0, 0.65]) @ roty(0.52, [0, 1, 0]) @ rotz(math.pi / 2, [0, 0, 1])),
        ("d3", t_mat([0.52, 0.0, 0.60]) @ roty(-0.18, [0, 1, 0]) @ rotx(-math.pi / 2, [1, 0, 0])),
        ("d4", t_mat([-0.08, 1.0, 0.02]) @ roty(0.42, [0, 1, 0]) @ rotz(-math.pi / 2, [0, 0, 1])),
    ]
    for name, tfm in placements:
        _add_single_die(scene, name, tfm)
    return export_scene_glb(scene, out_glb)


# ----------------------------------------------------------- 4. Markers & Primitives
def _build_arrow_curved(out_glb: Path) -> Path:
    """Smooth 120-degree curved 3D directional arrow in vibrant signal red."""
    r_in, r_out, n_arc = 0.28, 0.45, 24
    ang0, ang1 = math.radians(-15), math.radians(105)
    outer_pts = [(r_out * math.cos(a), r_out * math.sin(a)) for a in np.linspace(ang0, ang1, n_arc)]
    inner_pts = [(r_in * math.cos(a), r_in * math.sin(a)) for a in np.linspace(ang1, ang0, n_arc)]
    # Flared arrowhead at ang1
    r_mid = 0.5 * (r_in + r_out)
    r_w = 0.5 * (r_out - r_in) * 2.05
    tip_ang = ang1 + math.radians(28)
    head = [
        ((r_mid + r_w) * math.cos(ang1), (r_mid + r_w) * math.sin(ang1)),
        (r_mid * math.cos(tip_ang), r_mid * math.sin(tip_ang)),
        ((r_mid - r_w) * math.cos(ang1), (r_mid - r_w) * math.sin(ang1)),
    ]
    pts = outer_pts + head + inner_pts
    mesh = _extrude_prism(pts, 0.068)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    mesh.visual = trimesh.visual.TextureVisuals(material=solid_mat("arrow_curved", (214, 46, 40, 255), roughness=0.40, metallic=0.05))
    return export_scene_glb(trimesh.Scene([mesh]), out_glb)


def _build_arrow_double(out_glb: Path) -> Path:
    """Crisp flat double-headed directional zone marker."""
    pts = [
        (-0.54, 0.0), (-0.22, -0.26), (-0.22, -0.11), (0.22, -0.11), (0.22, -0.26),
        (0.54, 0.0), (0.22, 0.26), (0.22, 0.11), (-0.22, 0.11), (-0.22, 0.26),
    ]
    mesh = _extrude_prism(pts, 0.065)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    mesh.visual = trimesh.visual.TextureVisuals(material=solid_mat("arrow_double", (52, 128, 206, 255), roughness=0.38, metallic=0.10))
    return export_scene_glb(trimesh.Scene([mesh]), out_glb)


def _build_zone_checkmark(out_glb: Path) -> Path:
    """Flat beveled safety-green checkmark zone marker with charcoal rim."""
    pts = [
        (-0.46, 0.06), (-0.32, 0.19), (-0.10, -0.05), (0.34, 0.42),
        (0.48, 0.28), (-0.10, -0.34),
    ]
    top = _extrude_prism(pts, 0.068)
    top.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    top.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-18), [0, 1, 0]))
    top.visual = trimesh.visual.TextureVisuals(material=solid_mat("check_green", (46, 168, 82, 255), roughness=0.42, metallic=0.04))
    arr = np.asarray(pts, dtype=np.float64)
    c = arr.mean(axis=0)
    outer = [(float(r[0]), float(r[1])) for r in (c + (arr - c) * 1.08)]
    base = _extrude_prism(outer, 0.036)
    base.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    base.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-18), [0, 1, 0]))
    base.apply_translation([0, -0.004, 0])
    base.visual = trimesh.visual.TextureVisuals(material=solid_mat("check_rim", (40, 44, 50, 255), roughness=0.50, metallic=0.08))
    return export_scene_glb(trimesh.Scene([top, base]), out_glb)


def _build_zone_x(out_glb: Path) -> Path:
    """High-contrast safety-red X zone marker with charcoal backing trim."""
    a, b = 0.44, 0.13
    pts = [
        (-a, -(a - b)), (-(a - b), -a), (0.0, -b * 1.414), (a - b, -a), (a, -(a - b)),
        (b * 1.414, 0.0), (a, a - b), (a - b, a), (0.0, b * 1.414), (-(a - b), a), (-a, a - b),
        (-b * 1.414, 0.0),
    ]
    top = _extrude_prism(pts, 0.072)
    top.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    top.visual = trimesh.visual.TextureVisuals(material=solid_mat("zone_x_red", (206, 54, 48, 255), roughness=0.40, metallic=0.05))
    arr = np.asarray(pts, dtype=np.float64)
    outer = [(float(r[0]), float(r[1])) for r in (arr * 1.07)]
    base = _extrude_prism(outer, 0.038)
    base.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    base.apply_translation([0, -0.004, 0])
    base.visual = trimesh.visual.TextureVisuals(material=solid_mat("zone_x_rim", (42, 46, 52, 255), roughness=0.50, metallic=0.08))
    return export_scene_glb(trimesh.Scene([top, base]), out_glb)


def _build_solid_cube(
    name: str,
    rgba: tuple[int, int, int, int],
    *,
    roughness: float = 0.42,
    metallic: float = 0.04,
) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        cube = chamfered_box((1.0, 1.0, 1.0), bevel=0.045)
        cube.visual = trimesh.visual.TextureVisuals(material=solid_mat(name, rgba, roughness=roughness, metallic=metallic))
        return export_scene_glb(trimesh.Scene([cube]), out_glb)
    return _builder


def _build_metal_cube(out_glb: Path) -> Path:
    """Brushed stainless steel 5cm metallic cube."""
    cube = chamfered_box((1.0, 1.0, 1.0), bevel=0.045)
    cube.visual = trimesh.visual.TextureVisuals(
        material=solid_mat("brushed_steel", (192, 198, 206, 255), roughness=0.24, metallic=0.90)
    )
    return export_scene_glb(trimesh.Scene([cube]), out_glb)


def _build_h_block_red(out_glb: Path) -> Path:
    """Clean beveled matte crimson-red H-shaped building block."""
    scene = trimesh.Scene()
    mat = solid_mat("h_block_red", (204, 52, 46, 255), roughness=0.46, metallic=0.03)
    left = chamfered_box((0.26, 1.0, 0.28), bevel=0.028)
    left.apply_translation([-0.26, 0.0, 0.0])
    left.visual = trimesh.visual.TextureVisuals(material=mat)
    right = chamfered_box((0.26, 1.0, 0.28), bevel=0.028)
    right.apply_translation([0.26, 0.0, 0.0])
    right.visual = trimesh.visual.TextureVisuals(material=mat)
    bar = chamfered_box((0.34, 0.24, 0.26), bevel=0.022)
    bar.visual = trimesh.visual.TextureVisuals(material=mat)
    for nm, m in (("left_leg", left), ("right_leg", right), ("crossbar", bar)):
        scene.add_geometry(m, node_name=nm)
    return export_scene_glb(scene, out_glb)


def _build_smooth_sphere(
    name: str,
    rgba: tuple[int, int, int, int],
    *,
    roughness: float,
    metallic: float = 0.02,
) -> Callable[[Path], Path]:
    def _builder(out_glb: Path) -> Path:
        sp = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
        sp.visual = trimesh.visual.TextureVisuals(material=solid_mat(name, rgba, roughness=roughness, metallic=metallic))
        return export_scene_glb(trimesh.Scene([sp]), out_glb)
    return _builder


# ----------------------------------------------------------- 5. Office Calculator
def _make_lcd_texture() -> Image.Image:
    im = Image.new("RGB", (512, 160), (156, 174, 146))
    dr = ImageDraw.Draw(im)
    dr.rectangle([6, 6, 505, 153], outline=(78, 92, 74), width=5)
    font = load_font(94)
    text = "12345.67"
    bb = dr.textbbox((0, 0), text, font=font)
    dr.text((488 - (bb[2] - bb[0]) - bb[0], 30 - bb[1]), text, fill=(28, 36, 28), font=font)
    return im


def _make_key_texture(label: str, bg: tuple[int, int, int], fg: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (128, 128), bg)
    dr = ImageDraw.Draw(im)
    dr.rectangle([4, 4, 123, 123], outline=tuple(max(0, c - 24) for c in bg), width=4)
    font = load_font(56 if len(label) <= 1 else 42)
    bb = dr.textbbox((0, 0), label, font=font)
    tx = (128 - (bb[2] - bb[0])) / 2.0 - bb[0]
    ty = (128 - (bb[3] - bb[1])) / 2.0 - bb[1]
    dr.text((tx, ty), label, fill=fg, font=font)
    return im


def _build_office_calculator(out_glb: Path) -> Path:
    """Ergonomic dark-slate desktop calculator with angled LCD, solar cell, and labeled keys."""
    scene = trimesh.Scene()
    body_mat = solid_mat("calc_body", (52, 58, 66, 255), roughness=0.42, metallic=0.12)
    bezel_mat = solid_mat("calc_bezel", (32, 36, 42, 255), roughness=0.36, metallic=0.18)
    solar_mat = solid_mat("calc_solar", (66, 44, 38, 255), roughness=0.20, metallic=0.35)

    # Lower keypad deck + slightly raised rear LCD deck
    base = chamfered_box((0.68, 0.085, 1.0), bevel=0.022)
    base.apply_translation([0.0, 0.0425, 0.0])
    base.visual = trimesh.visual.TextureVisuals(material=body_mat)
    scene.add_geometry(base, node_name="calc_base")

    rear = chamfered_box((0.66, 0.065, 0.34), bevel=0.018)
    rear.apply_translation([0.0, 0.095, -0.31])
    rear.visual = trimesh.visual.TextureVisuals(material=bezel_mat)
    scene.add_geometry(rear, node_name="calc_head")

    # LCD screen quad flush on head deck
    lcd_tfm = trimesh.transformations.translation_matrix([0.0, 0.129, -0.325]) @ trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
    _add_face_quad(scene, "calc_lcd", _make_lcd_texture(), 0.56, 0.17, lcd_tfm, roughness=0.18, metallic=0.05)

    # Solar cell strip above LCD
    solar = chamfered_box((0.20, 0.012, 0.048), bevel=0.003)
    solar.apply_translation([0.17, 0.129, -0.44])
    solar.visual = trimesh.visual.TextureVisuals(material=solar_mat)
    scene.add_geometry(solar, node_name="calc_solar")

    # 5 rows x 4 cols of crisp chamfered keys with printed legends
    rows = [
        [("AC", (204, 84, 46)), ("C", (184, 96, 48)), ("%", (82, 90, 100)), ("/", (82, 90, 100))],
        [("7", (66, 72, 80)), ("8", (66, 72, 80)), ("9", (66, 72, 80)), ("x", (82, 90, 100))],
        [("4", (66, 72, 80)), ("5", (66, 72, 80)), ("6", (66, 72, 80)), ("-", (82, 90, 100))],
        [("1", (66, 72, 80)), ("2", (66, 72, 80)), ("3", (66, 72, 80)), ("+", (82, 90, 100))],
        [("0", (66, 72, 80)), (".", (66, 72, 80)), ("+/-", (82, 90, 100)), ("=", (42, 110, 186))],
    ]
    xs = np.linspace(-0.225, 0.225, 4)
    zs = np.linspace(-0.045, 0.405, 5)
    for ri, row in enumerate(rows):
        for ci, (label, col) in enumerate(row):
            key = chamfered_box((0.125, 0.032, 0.088), bevel=0.009)
            key.apply_translation([float(xs[ci]), 0.095, float(zs[ri])])
            key.visual = trimesh.visual.TextureVisuals(material=solid_mat(f"k_{ri}_{ci}", (*col, 255), roughness=0.42, metallic=0.05))
            scene.add_geometry(key, node_name=f"key_{ri}_{ci}")
            ktfm = trimesh.transformations.translation_matrix([float(xs[ci]), 0.112, float(zs[ri])]) @ trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
            _add_face_quad(scene, f"kl_{ri}_{ci}", _make_key_texture(label, col, (242, 244, 248)), 0.105, 0.070, ktfm, roughness=0.40, metallic=0.04)

    return export_scene_glb(scene, out_glb)


# ----------------------------------------------------------- 6. Framed Photograph
def _make_photograph_texture() -> Image.Image:
    """Crisp classic glossy color landscape photograph print with white photo border."""
    w, h = 768, 576
    im = Image.new("RGB", (w, h), (246, 245, 242))
    dr = ImageDraw.Draw(im)
    m = 36
    pw, ph = w - 2 * m, h - 2 * m
    # Sky gradient (golden alpine sunset -> cobalt zenith)
    sky_h = int(ph * 0.56)
    for y in range(sky_h):
        t = y / max(1, sky_h - 1)
        r = int(58 + 186 * (t ** 1.45))
        g = int(102 + 96 * (t ** 1.2))
        b = int(168 - 32 * (t ** 1.8))
        dr.line([(m, m + y), (w - m - 1, m + y)], fill=(r, g, b))
    # Warm sun glow
    sx, sy = m + int(pw * 0.68), m + int(sky_h * 0.72)
    for rad, col in ((56, (252, 212, 134)), (34, (255, 232, 174)), (18, (255, 248, 224))):
        dr.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=col)
    # Distant misty blue mountain range
    horizon = m + sky_h
    far_pts = [(m, horizon), (m + 95, horizon - 110), (m + 210, horizon - 55), (m + 345, horizon - 155),
               (m + 475, horizon - 72), (m + 590, horizon - 125), (w - m, horizon - 60), (w - m, horizon)]
    dr.polygon(far_pts, fill=(84, 102, 132))
    # Foreground snow-capped peak
    near_pts = [(m, horizon), (m + 150, horizon - 140), (m + 285, horizon - 32), (m + 430, horizon - 128),
                (m + 555, horizon - 38), (w - m, horizon - 88), (w - m, horizon)]
    dr.polygon(near_pts, fill=(54, 72, 92))
    # Crisp snow highlights on peaks
    dr.polygon([(m + 150, horizon - 140), (m + 182, horizon - 104), (m + 152, horizon - 98), (m + 124, horizon - 108)], fill=(238, 242, 248))
    dr.polygon([(m + 430, horizon - 128), (m + 458, horizon - 96), (m + 428, horizon - 90), (m + 404, horizon - 98)], fill=(236, 240, 246))
    # Alpine lake with sunset water reflection
    lake_h = ph - sky_h
    for y in range(lake_h):
        t = y / max(1, lake_h - 1)
        r = int(124 - 66 * t)
        g = int(134 - 56 * t)
        b = int(152 - 42 * t)
        dr.line([(m, horizon + y), (w - m - 1, horizon + y)], fill=(r, g, b))
        if y % 5 == 0:
            span = max(14, int(92 * (1.0 - 0.65 * t)))
            dr.line([(sx - span, horizon + y), (sx + span, horizon + y)], fill=(238, 198, 132))
    # Pine tree silhouettes along near shoreline
    for tx, th in ((m + 32, 68), (m + 64, 86), (m + 96, 62), (w - m - 42, 76), (w - m - 78, 60)):
        dr.polygon([(tx, h - m - th), (tx - 24, h - m), (tx + 24, h - m)], fill=(24, 42, 34))
    # Crisp photo inner border line
    dr.rectangle([m, m, w - m - 1, h - m - 1], outline=(218, 214, 206), width=2)
    return im


def _build_misc_photograph(out_glb: Path) -> Path:
    """Crisp 4:3 glossy color landscape photograph print on matte paper stock."""
    scene = trimesh.Scene()
    w, d, thick = 1.0, 0.75, 0.018
    card = chamfered_box((w, thick, d), bevel=0.003)
    card.visual = trimesh.visual.TextureVisuals(material=solid_mat("photo_stock", (244, 242, 236, 255), roughness=0.68, metallic=0.0))
    scene.add_geometry(card, node_name="photo_card")
    tfm = trimesh.transformations.translation_matrix([0.0, thick * 0.5 + 0.001, 0.0]) @ trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])
    _add_face_quad(scene, "photo_print", _make_photograph_texture(), w * 0.992, d * 0.992, tfm, roughness=0.22, metallic=0.04)
    return export_scene_glb(scene, out_glb)


# ----------------------------------------------------------- 7. Silver Heart Pendant
def _build_pendant_heart(out_glb: Path) -> Path:
    """Smooth sculpted 3D puffed sterling-silver heart pendant with integrated top bail."""
    n_u, n_v = 72, 24
    ts = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False)
    hx = 16.0 * np.sin(ts) ** 3
    hy = 13.0 * np.cos(ts) - 5.0 * np.cos(2.0 * ts) - 2.0 * np.cos(3.0 * ts) - np.cos(4.0 * ts)
    # Normalize outline to [-0.45, 0.45]
    scale = 0.44 / max(float(np.abs(hx).max()), float(np.abs(hy).max()))
    ox, oy = hx * scale, hy * scale
    cx, cy = 0.0, float((oy.min() + oy.max()) * 0.5)

    # Build smooth pillowed double-sided loft from center to rim
    verts = [[cx, cy, 0.145], [cx, cy, -0.145]]  # top pole (0), bottom pole (1)
    ring_idx: list[list[int]] = []
    # Latitudes from front pole -> rim -> back pole
    phis = np.linspace(0.10, math.pi - 0.10, n_v)
    for phi in phis:
        r_frac = math.sin(phi)
        z_val = 0.145 * math.cos(phi)
        row = []
        for i in range(n_u):
            verts.append([cx + r_frac * (ox[i] - cx), cy + r_frac * (oy[i] - cy), z_val])
            row.append(len(verts) - 1)
        ring_idx.append(row)

    faces = []
    # Front cap
    r0 = ring_idx[0]
    for i in range(n_u):
        faces.append([0, r0[i], r0[(i + 1) % n_u]])
    # Middle strips
    for j in range(len(ring_idx) - 1):
        ra, rb = ring_idx[j], ring_idx[j + 1]
        for i in range(n_u):
            ni = (i + 1) % n_u
            faces.append([ra[i], rb[i], rb[ni]])
            faces.append([ra[i], rb[ni], ra[ni]])
    # Back cap
    rl = ring_idx[-1]
    for i in range(n_u):
        faces.append([1, rl[(i + 1) % n_u], rl[i]])

    heart = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(heart)
    # Lay flat-ish or upright? Match jewelry showcase: flat on tabletop with subtle tilt-free rest
    heart.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    silver = solid_mat("sterling_silver", (228, 232, 238, 255), roughness=0.14, metallic=0.94)
    heart.visual = trimesh.visual.TextureVisuals(material=silver)

    # Top pendant bail ring fused cleanly into the upper cleft
    bail = trimesh.creation.torus(major_radius=0.072, minor_radius=0.022, major_sections=36, minor_sections=16)
    bail.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    bail.apply_translation([0.0, 0.0, -(float(oy.max()) - 0.02)])
    bail.visual = trimesh.visual.TextureVisuals(material=silver)

    scene = trimesh.Scene()
    scene.add_geometry(heart, node_name="heart_body")
    scene.add_geometry(bail, node_name="heart_bail")
    return export_scene_glb(scene, out_glb)


# ----------------------------------------------------------- 8. 5mm Through-Hole Green LED
def _build_led_5mm_green(out_glb: Path) -> Path:
    """Photorealistic 5mm through-hole emerald green LED with translucent lens, flange, cup & leads."""
    scene = trimesh.Scene()
    # Epoxy lens + hemispherical dome + rim flange
    lens_mat = trimesh.visual.material.PBRMaterial(
        name="led_green_epoxy", baseColorFactor=[0.16, 0.78, 0.30, 1.0], roughnessFactor=0.08, metallicFactor=0.0
    )
    metal_mat = solid_mat("tinned_leads", (206, 210, 216, 255), roughness=0.22, metallic=0.92)

    flange = trimesh.creation.cylinder(radius=0.165, height=0.042, sections=48)
    flange.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    flange.apply_translation([0.0, 0.56, 0.0])
    flange.visual = trimesh.visual.TextureVisuals(material=lens_mat)
    scene.add_geometry(flange, node_name="led_flange")

    cyl = trimesh.creation.cylinder(radius=0.142, height=0.26, sections=48)
    cyl.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    cyl.apply_translation([0.0, 0.70, 0.0])
    cyl.visual = trimesh.visual.TextureVisuals(material=lens_mat)
    scene.add_geometry(cyl, node_name="led_body")

    dome = trimesh.creation.icosphere(subdivisions=3, radius=0.142)
    dome.apply_translation([0.0, 0.83, 0.0])
    dome.visual = trimesh.visual.TextureVisuals(material=lens_mat)
    scene.add_geometry(dome, node_name="led_dome")

    # Internal metallic reflector anvil/post (visible through translucent emerald lens!)
    cup = chamfered_box((0.065, 0.14, 0.030), bevel=0.005)
    cup.apply_translation([-0.032, 0.68, 0.0])
    cup.visual = trimesh.visual.TextureVisuals(material=metal_mat)
    scene.add_geometry(cup, node_name="led_anvil")

    post = chamfered_box((0.032, 0.12, 0.025), bevel=0.004)
    post.apply_translation([0.038, 0.67, 0.0])
    post.visual = trimesh.visual.TextureVisuals(material=metal_mat)
    scene.add_geometry(post, node_name="led_post")

    # Two tinned through-hole leads (anode slightly longer than cathode, fused into flange)
    for name, x_pos, h_len in (("lead_anode", -0.055, 0.56), ("lead_cathode", 0.055, 0.52)):
        lead = chamfered_box((0.022, h_len, 0.022), bevel=0.004)
        lead.apply_translation([x_pos, 0.56 - h_len * 0.5 + 0.02, 0.0])
        lead.visual = trimesh.visual.TextureVisuals(material=metal_mat)
        scene.add_geometry(lead, node_name=name)

    patches = {
        "led_green_epoxy": {
            "pbrMetallicRoughness": {"baseColorFactor": [0.16, 0.78, 0.30, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.08},
            "extensions": {
                "KHR_materials_transmission": {"transmissionFactor": 0.68},
                "KHR_materials_ior": {"ior": 1.54},
            },
        }
    }
    return export_scene_glb(scene, out_glb, mat_patches=patches)


# --------------------------------------------------------------- Registration
REPAIR_BUILDERS: dict[str, Callable[[Path], Path]] = {
    **{f"letter_block_{chr(c)}": _build_letter_block(chr(c)) for c in range(ord("A"), ord("Z") + 1)},
    **{f"ic_BGA_chip_v{v}": _build_bga_chip(v) for v in (1, 2, 3, 7, 8, 11, 15)},
    "toy_dice_6sided": _build_single_die(),
    "ycb_dice": _build_single_die((248, 246, 240)),
    "dice_set_6sided": _build_dice_set_6sided,
    "arrow_curved": _build_arrow_curved,
    "arrow_double": _build_arrow_double,
    "zone_marker_checkmark": _build_zone_checkmark,
    "zone_marker_x": _build_zone_x,
    "cube_blue_3cm": _build_solid_cube("cube_blue_3cm", (48, 118, 214, 255), roughness=0.40),
    "cube_gray_5cm": _build_solid_cube("cube_gray_5cm", (142, 148, 156, 255), roughness=0.48),
    "cube_navy_5cm": _build_solid_cube("cube_navy_5cm", (38, 62, 108, 255), roughness=0.44),
    "cube_metal_5cm": _build_metal_cube,
    "h_block_red": _build_h_block_red,
    "sphere_billiard_cue": _build_smooth_sphere("billiard_cue", (245, 240, 224, 255), roughness=0.10, metallic=0.03),
    "sphere_ping_pong": _build_smooth_sphere("ping_pong", (248, 248, 246, 255), roughness=0.58, metallic=0.0),
    "office_calculator": _build_office_calculator,
    "misc_photograph": _build_misc_photograph,
    "pendant_heart": _build_pendant_heart,
    "switch_led_5mm_green_v9": _build_led_5mm_green,
}

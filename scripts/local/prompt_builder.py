"""Dual-mode robotics prompt builder for cobot-atlas (deterministic + optional oMLX LLM).

Optimized specifically for collaborative-robot manipulation, industrial parts,
household graspables, perception props, and tabletop scenes:
  1. Routes exact mathematical / fiducial / transmissive categories directly to
     deterministic procedural PBR builders where neural image-to-3D degrades
     fidelity (calibration targets, occlusion panels, zone markers, glass
     primitives, faceted polyhedra, blown-glass bell jars).
  2. Keeps the fast deterministic recipe as the zero-dependency default when
     sufficient, and supports optional local LLM refinement via oMLX
     (--prompt-mode hybrid | llm) to synthesize cleaner single-subject studio
     prompts, optimal 3D disocclusion viewpoints, and robotics QA checklists.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from omlx_client import OmlxClient, OmlxError

RGBA_PREFIX = "This is an RGBA image with transparency. "

# Exact procedural asset IDs supported directly by procedural_builders.py + procedural_repairs.py
PROCEDURAL_IDS = frozenset({
    "calibration_charuco_board", "calibration_aruco_board", "calibration_aruco_marker",
    "calibration_checkerboard", "calibration_checkerboard_6x9", "calibration_color_chart",
    "calibration_cube_reference", "calibration_ruler_metric",
    "occluder_black_panel", "occluder_panel_black", "occluder_panel_gray",
    "occluder_panel_white", "occluder_white_panel", "occluder_transparent",
    "arrow_red", "arrow_green", "arrow_up_blue", "arrow_curved", "arrow_double",
    "zone_marker_arrow", "zone_marker_checkmark", "zone_marker_x",
    "zone_marker_square_blue", "zone_marker_square_red", "zone_marker_star",
    "frosted_cube", "frosted_sphere", "transparent_cube_blue", "transparent_cube_green",
    "transparent_cube_red", "transparent_cylinder", "transparent_sphere_blue", "transparent_sphere_red",
    "blue_cube", "blue_cube_trellis", "cube_blue_3cm", "cube_gray_5cm", "cube_navy_5cm", "cube_metal_5cm",
    "h_block_red", "sphere_billiard_cue", "sphere_ping_pong",
    "bell_jar", "distractor_colorful", "gripper_shadow_hand",
    "toy_dice_6sided", "ycb_dice", "dice_set_6sided",
    "office_calculator", "misc_photograph", "pendant_heart", "switch_led_5mm_green_v9",
    *(f"letter_block_{chr(c)}" for c in range(ord("A"), ord("Z") + 1)),
    *(f"ic_BGA_chip_v{v}" for v in (1, 2, 3, 7, 8, 11, 15)),
})

PROCEDURAL_CATEGORIES = frozenset({
    "calibration", "occluders", "transparent_objects", "zone_markers",
})

# Complex robotics families where optional oMLX LLM refinement adds the highest value
COMPLEX_ROBOTICS_RE = re.compile(
    r"\b(?:gripper|hand|arm|manipulator|robot|articulated|hinge|peg|drawer|cabinet|"
    r"shelf|rack|conveyor|tower|hanoi|sorter|caliper|multimeter|microscope|drill|"
    r"gear|bearing|actuator|pneumatic|stepper|servo|sensor|lidar|camera)\b",
    re.I,
)

CATEGORY_GEOMETRY_RULES: dict[str, tuple[str, int, list[str]]] = {
    "robotics": (
        "Single articulated robotic mechanism with crisp mechanical joints, clearly separated fingers or jaws, "
        "coherent mounting flange, and clean industrial anodized aluminum and matte polymer surfaces.",
        26,
        ["exact finger/jaw/link count", "no fused joints", "solid mounting base", "clean back geometry"],
    ),
    "industrial": (
        "Single precision industrial hardware component with sharp machined edges, concentric shafts or bores, "
        "uniform gear teeth or fastener threads, and realistic brushed metal or molded polymer finish.",
        30,
        ["concentric axes and bores", "symmetric repeated features", "crisp machined silhouette"],
    ),
    "tools": (
        "Single complete hand or power tool with clear ergonomic handle, continuous metal working head, "
        "aligned jaws or chuck, and unbranded matte industrial finish.",
        30,
        ["complete handle and head", "aligned functional tip", "no floating hardware"],
    ),
    "manipulation": (
        "Single robotics manipulation task fixture or block assembly with straight 90-degree edges, "
        "clean sockets or recessed cavities, flat stable resting base, and crisp satin painted wood or plastic.",
        35,
        ["flat stable resting base", "clean unobstructed holes/cavities", "distinct separated sub-parts"],
    ),
    "blocks_building": (
        "Neat geometric stacking blocks with sharp straight edges, clean seams between stacked units, "
        "and flat stable resting bottom.",
        30,
        ["straight plumb stack", "crisp individual block seams", "flat stable base"],
    ),
    "household": (
        "Single upright everyday household object standing stably on its flat base, with real open interior "
        "cavity for vessels or drawers, symmetric rim, and plain unbranded material.",
        28,
        ["upright stable pose", "real open cavity if vessel/container", "clean unbranded surface"],
    ),
    "ycb_objects": (
        "Single recognizable manipulation benchmark object standing upright on a flat stable base, "
        "clean continuous shell, unbranded plain finish without unreadable micro-text.",
        26,
        ["upright stable base", "clean silhouette", "no garbled micro-text"],
    ),
    "environments": (
        "Single sturdy tabletop or industrial fixture (shelf, drawer unit, pallet, workbench, conveyor section) "
        "with straight plumb uprights, flat horizontal surfaces, and solid closed back/bottom panels.",
        26,
        ["plumb straight supports", "flat horizontal planes", "intact back and underside"],
    ),
    "fabric": (
        "Single continuous cloth, towel, or coiled rope with realistic soft folds, consistent thickness, "
        "and clean matte woven textile texture without floating strands.",
        38,
        ["continuous fabric surface", "no detached strands", "natural resting fold"],
    ),
    "articulated": (
        "Single articulated everyday or hardware object clearly showing its hinge, pivot, or linked segments "
        "in a clean semi-open pose with connected joints.",
        35,
        ["connected pivot/hinge joints", "no disconnected links", "crisp geometry from back"],
    ),
}

DEFAULT_GEOMETRY_RULE = (
    "Single complete standalone robotics simulation object standing upright on a flat stable resting base, "
    "clean continuous manifold geometry, realistic matte/satin material, completely plain and unbranded.",
    28,
    ["flat stable resting base", "clean continuous geometry", "no floating artifacts", "solid back and underside"],
)

LLM_SYSTEM_PROMPT = """You are a 3D robotics asset prompt architect for cobot-atlas (a synthetic 3D mesh dataset for robot manipulation, Isaac Sim, MuJoCo, and PyBullet).
You design single-view studio RGBA reference prompts optimized for Qwen-Image-2.1 -> TRELLIS.2-4B 3D reconstruction.

Rules:
1. Keep the object completely standalone, uncropped inside the central 70% of the canvas, on a transparent background with no floor, pedestal, cast shadow, text overlays, or logos.
2. Choose a viewpoint (elevation_deg 20..65) that disoccludes repeated parts (fingers, pegs, holes, shelves, gears, rotors) so TRELLIS.2 does not hallucinate hidden sides.
3. Always specify an upright, flat-base resting pose suitable for tabletop grasping unless the item is inherently symmetric/flat.
4. For vessels, bowls, mugs, drawers, and peg boards, explicitly describe an open interior cavity and solid closed base.
5. Keep all surfaces completely unbranded (no text, brand logos, or stickers that smear during 3D voxelization).
6. Output STRICT JSON only with keys:
   - "prompt": string (starting with "This is an RGBA image with transparency. Subject: ...")
   - "elevation_deg": integer (20 to 65)
   - "azimuth_deg": integer (25 to 55)
   - "qa_checks": list of 3 to 5 concrete visual defect checks for a 6-angle 3D turnaround critic
   - "reasoning": short 1-sentence justification
"""


@dataclass
class PromptPlan:
    item_id: str
    category: str
    route: str  # "procedural" | "neural_i23d"
    prompt: str
    elevation_deg: int
    azimuth_deg: int
    qa_checks: list[str] = field(default_factory=list)
    source: str = "deterministic"  # "deterministic" | "omlx_llm"
    llm_model: str | None = None
    prompt_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_route(item_id: str, category: str) -> str:
    if item_id in PROCEDURAL_IDS or category in PROCEDURAL_CATEGORIES:
        return "procedural"
    return "neural_i23d"


def needs_llm_refinement(item_id: str, category: str, description: str) -> bool:
    """In hybrid mode, invoke oMLX LLM only when deterministic templates leave ambiguity."""
    if select_route(item_id, category) == "procedural":
        return False
    text = f"{item_id.replace('_', ' ')} {description}"
    if len(description.strip()) < 24:
        return True
    return bool(COMPLEX_ROBOTICS_RE.search(text))


def build_deterministic_plan(item_id: str, category: str, description: str = "") -> PromptPlan:
    route = select_route(item_id, category)
    geom_rule, elev, checks = CATEGORY_GEOMETRY_RULES.get(category, DEFAULT_GEOMETRY_RULE)
    subject = description.strip() or item_id.replace("_", " ")
    # Strip legacy photography boilerplate if passed from older manifests
    subject = re.sub(
        r"\b(?:white background|studio lighting|product photo(?:graphy)?|8k|photorealistic|octane render)\b",
        "",
        subject,
        flags=re.I,
    )
    subject = re.sub(r"\s{2,}", " ", subject).strip(" ,.")

    prompt = (
        f"{RGBA_PREFIX}"
        f"Subject: {subject}. "
        f"Geometry: {geom_rule} "
        f"Viewpoint: elevated three-quarter studio view (~{elev} degrees elevation) clearly exposing all functional parts, cavities, and proportions. "
        f"Surface: clean matte or satin physical materials, completely plain and unbranded with no text, logos, or labels. "
        f"Framing: complete object uncropped inside the central 70 percent of the canvas with generous empty margin on all sides. "
        f"Even diffuse studio lighting, deep sharp focus, no floor, no cast shadow. "
        f"The image has alpha channel and the background is transparent."
    )
    return PromptPlan(
        item_id=item_id,
        category=category,
        route=route,
        prompt=prompt,
        elevation_deg=elev,
        azimuth_deg=38,
        qa_checks=list(checks),
        source="deterministic",
        llm_model=None,
        prompt_sha256=_sha256_text(prompt),
    )


def build_prompt_plan(
    item_id: str,
    category: str,
    description: str = "",
    *,
    mode: str = "deterministic",
    omlx: OmlxClient | None = None,
) -> PromptPlan:
    """Build a prompt plan using deterministic rules, optional oMLX LLM, or hybrid routing."""
    if mode not in ("deterministic", "hybrid", "llm"):
        raise ValueError(f"Unsupported prompt mode: {mode!r}")

    base = build_deterministic_plan(item_id, category, description)
    if base.route == "procedural":
        return base

    use_llm = mode == "llm" or (mode == "hybrid" and needs_llm_refinement(item_id, category, description))
    if not use_llm:
        return base

    client = omlx or OmlxClient()
    user_msg = (
        f"Item ID: {item_id}\n"
        f"Category: {category}\n"
        f"Base description: {description or item_id.replace('_', ' ')}\n"
        f"Baseline deterministic prompt:\n{base.prompt}\n\n"
        "Refine this into the cleanest, highest-fidelity single-view RGBA prompt for Qwen-Image-2.1 -> TRELLIS.2-4B "
        "and return concrete 6-angle 3D QA defect checks."
    )
    try:
        parsed, model = client.chat_json(system=LLM_SYSTEM_PROMPT, user=user_msg, temperature=0.2, max_tokens=700)
        prompt = str(parsed.get("prompt", "")).strip()
        if len(prompt) < 40:
            raise ValueError("LLM returned an empty or truncated prompt")
        if not prompt.startswith(RGBA_PREFIX):
            prompt = RGBA_PREFIX + prompt
        if "transparent" not in prompt.lower():
            prompt += " The image has alpha channel and the background is transparent."
        elev = max(18, min(68, int(parsed.get("elevation_deg", base.elevation_deg))))
        azim = max(15, min(65, int(parsed.get("azimuth_deg", base.azimuth_deg))))
        raw_checks = parsed.get("qa_checks")
        checks = [str(c).strip() for c in raw_checks if str(c).strip()][:6] if isinstance(raw_checks, list) and raw_checks else base.qa_checks
        return PromptPlan(
            item_id=item_id,
            category=category,
            route=base.route,
            prompt=prompt,
            elevation_deg=elev,
            azimuth_deg=azim,
            qa_checks=checks,
            source="omlx_llm",
            llm_model=model,
            prompt_sha256=_sha256_text(prompt),
        )
    except (OmlxError, ValueError, TypeError, json.JSONDecodeError):
        if mode == "llm":
            raise
        # In hybrid mode, fall back cleanly to the deterministic robotics prompt if oMLX is offline.
        return base

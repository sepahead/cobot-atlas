#!/usr/bin/env python3
"""Generate deterministic NCP Midnight Prussian Sapphire dark README SVGs.

Reads the 3 existing thesis-light README figures under assets/{pipeline,gallery,coverage}.svg
without modifying them and writes byte-exact dark counterparts alongside them as
assets/{pipeline,gallery,coverage}-dark.svg.

Usage:
    python3 scripts/render_dark_figures.py          # write dark SVGs
    python3 scripts/render_dark_figures.py --check  # verify byte-exact
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

FIGURES: tuple[tuple[str, str], ...] = (
    ("assets/pipeline.svg", "assets/pipeline-dark.svg"),
    ("assets/gallery.svg", "assets/gallery-dark.svg"),
    ("assets/coverage.svg", "assets/coverage-dark.svg"),
)

# NCP Midnight Prussian Sapphire dark tokens
CANVAS = "#0D1826"
CARD = "#142336"
ELEVATED = "#1B2E43"
PLOT_INTERIOR = "#111E2F"
BORDER = "#2C435D"
GRID = "#1D3047"
INK_ALABASTER = "#FAF8F2"
INK_SECONDARY = "#D2DEE6"
INK_MUTED = "#94A8B8"
SAPPHIRE = "#6FA8DC"
TURQUOISE = "#4EC6C2"
GOLD = "#E5BA48"
GOLD_SOFT = "#EADBB9"
POMEGRANATE = "#E0867B"

# Rich tinted dark surfaces keeping WCAG AA/AAA contrast
CARD_WARM = "#18222F"
CARD_GOLD = "#1B2430"
CARD_TEAL = "#122633"
PILL_GOLD = "#262319"
PILL_TEAL = "#132D35"
HEADER_SAPPHIRE = "#1E4970"
BORDER_TEAL = "#24555A"

ATTR_COLOR_RE = re.compile(r'\b(fill|stroke)="(#[0-9a-fA-F]{6})"')
TAG_RE = re.compile(r"<([a-zA-Z0-9:_-]+)([^>]*?)(/?)>")


def transform_pipeline(text: str) -> str:
    """Transform assets/pipeline.svg to NCP Midnight Prussian Sapphire."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if "</defs>" in line:
            out_lines.append(line)
            out_lines.append(
                f'  <rect x="0" y="0" width="468.0" height="292.0" fill="{CANVAS}"/>\n'
            )
            continue

        def replace_tag(m: re.Match[str]) -> str:
            tag, attrs, self_close = m.group(1), m.group(2), m.group(3)
            if tag not in {"rect", "text", "circle", "path", "line"}:
                return m.group(0)

            def replace_attr(am: re.Match[str]) -> str:
                prop, val = am.group(1), am.group(2).upper()

                if tag == "rect":
                    if prop == "fill":
                        if upper_match := {
                            "#B28218": GOLD,
                            "#F3F6FA": CARD,
                            "#FFFDF6": CARD_WARM,
                            "#F7EBD0": PILL_GOLD,
                            "#FAFAF7": (
                                PLOT_INTERIOR
                                if 'height="123.00"' in attrs
                                else CARD
                            ),
                            "#1F3F60": (
                                HEADER_SAPPHIRE
                                if 'height="15.50"' in attrs
                                else SAPPHIRE
                            ),
                            "#DCE6F0": ELEVATED,
                            "#FDF9EE": CARD_GOLD,
                            "#F1F8F7": CARD_TEAL,
                            "#1F6968": TURQUOISE,
                            "#D7EAE9": PILL_TEAL,
                            "#F5F7F8": ELEVATED,
                            "#FFFFFF": CARD,
                        }.get(val):
                            mapped = upper_match
                        else:
                            raise ValueError(f"pipeline: unmapped rect fill {val}")
                    else:  # stroke
                        mapped = {
                            "#1F3F60": SAPPHIRE,
                            "#B28218": GOLD,
                            "#1F6968": TURQUOISE,
                            "#D2E0E2": BORDER,
                            "#DCE6F0": BORDER,
                            "#D7EAE9": BORDER_TEAL,
                        }.get(val)
                        if mapped is None:
                            raise ValueError(f"pipeline: unmapped rect stroke {val}")
                elif tag == "text":
                    if val == "#FFFFFF":
                        # Step badge digits 1-4 sit on bright accents; HF header sits on deep sapphire.
                        mapped = (
                            INK_ALABASTER
                            if 'y="70.40"' in attrs
                            else CANVAS
                        )
                    else:
                        mapped = {
                            "#8F6208": GOLD,
                            "#596A73": INK_MUTED,
                            "#334454": INK_SECONDARY,
                            "#1F3F60": SAPPHIRE,
                            "#1F6968": TURQUOISE,
                            "#1E2D3D": INK_ALABASTER,
                        }.get(val)
                        if mapped is None:
                            raise ValueError(f"pipeline: unmapped text color {val}")
                elif tag == "circle":
                    mapped = {
                        "#1F3F60": SAPPHIRE,
                        "#1F6968": TURQUOISE,
                        "#8F6208": GOLD,
                    }.get(val)
                    if mapped is None:
                        raise ValueError(f"pipeline: unmapped circle color {val}")
                elif tag in {"path", "line"}:
                    mapped = {
                        "#1F3F60": SAPPHIRE,
                        "#1F6968": TURQUOISE,
                        "#8F6208": GOLD,
                        "#D2E0E2": BORDER,
                    }.get(val)
                    if mapped is None:
                        raise ValueError(f"pipeline: unmapped {tag} color {val}")
                else:
                    raise ValueError(f"pipeline: unmapped {tag} {prop}={val}")

                return f'{prop}="{mapped}"'

            new_attrs = ATTR_COLOR_RE.sub(replace_attr, attrs)
            return f"<{tag}{new_attrs}{self_close}>"

        out_lines.append(TAG_RE.sub(replace_tag, line))
    return "".join(out_lines)


def transform_gallery(text: str) -> str:
    """Transform assets/gallery.svg to NCP Midnight Prussian Sapphire without altering base64 images."""
    out_lines: list[str] = []
    # Match each thumbnail image + its border rect + its caption line cleanly so we
    # can insert a dark Midnight Prussian Sapphire specimen card behind every tile
    # while leaving every embedded base64 data URI 100% byte-identical.
    img_coords_re = re.compile(
        r'<image x="([0-9.]+)" y="([0-9.]+)" width="([0-9.]+)" height="([0-9.]+)"'
    )

    for line in text.splitlines(keepends=True):
        if "<image " in line:
            # Frame each thumbnail + caption with a Midnight Prussian Sapphire card
            m = img_coords_re.search(line)
            if m is not None:
                x, y, w, h = (float(m.group(i)) for i in (1, 2, 3, 4))
                card_x = x - 0.75
                card_y = y - 0.75
                card_w = w + 1.50
                card_h = h + 11.20
                out_lines.append(
                    f'    <rect x="{card_x:.2f}" y="{card_y:.2f}" width="{card_w:.2f}" '
                    f'height="{card_h:.2f}" rx="3.8" fill="{CARD}" stroke="{BORDER}" '
                    f'stroke-width="0.55"/>\n'
                )
            # Keep <image ... href="data:image/..."/> 100% untouched byte-for-byte
            out_lines.append(line)
            continue

        if "<!-- generated by figures/generate_atlas_figures.py" in line:
            out_lines.append(
                "  <!-- dark theme generated by scripts/render_dark_figures.py; do not edit by hand -->\n"
            )
            out_lines.append(
                f'  <rect x="0" y="0" width="431" height="544.667" fill="{CANVAS}"/>\n'
            )
            continue

        def replace_tag(m: re.Match[str]) -> str:
            tag, attrs, self_close = m.group(1), m.group(2), m.group(3)
            if tag not in {"g", "rect", "text", "line"}:
                return m.group(0)

            def replace_attr(am: re.Match[str]) -> str:
                prop, val = am.group(1), am.group(2).upper()
                if tag == "g" and val == "#2C3E50":
                    mapped = INK_ALABASTER
                elif tag == "rect":
                    if prop == "stroke" and val == "#D2E0E2":
                        mapped = BORDER
                    elif prop == "fill":
                        mapped = {
                            "#B28218": (
                                GOLD if 'height="9"' in attrs else GOLD_SOFT
                            ),
                            "#1F3F60": SAPPHIRE,
                            "#1F6968": TURQUOISE,
                            "#916400": GOLD,
                            "#743E37": POMEGRANATE,
                            "#596A73": INK_MUTED,
                            "#2C3E50": INK_SECONDARY,
                        }.get(val)
                        if mapped is None:
                            raise ValueError(f"gallery: unmapped rect fill {val}")
                    else:
                        raise ValueError(f"gallery: unmapped rect {prop}={val}")
                elif tag == "text":
                    mapped = {
                        "#916400": GOLD,
                        "#596A73": INK_MUTED,
                        "#1F3F60": SAPPHIRE,
                        "#1F6968": TURQUOISE,
                        "#B28218": GOLD_SOFT,
                        "#743E37": POMEGRANATE,
                    }.get(val)
                    if mapped is None:
                        raise ValueError(f"gallery: unmapped text color {val}")
                elif tag == "line" and val == "#D2E0E2":
                    mapped = BORDER
                else:
                    raise ValueError(f"gallery: unmapped {tag} {prop}={val}")
                return f'{prop}="{mapped}"'

            new_attrs = ATTR_COLOR_RE.sub(replace_attr, attrs)
            return f"<{tag}{new_attrs}{self_close}>"

        out_lines.append(TAG_RE.sub(replace_tag, line))
    return "".join(out_lines)


# Smooth dark-mode tint ramps for multi-category stacked bars in coverage.svg.
# Each main segment uses a luminous NCP accent (with #0D1826 text inside),
# while smaller sub-segments step smoothly downward in brightness while staying
# clearly distinct against the #0D1826 Midnight Prussian Sapphire canvas.
COVERAGE_BAR_MAP: dict[str, str] = {
    # Eyebrow accent bar
    "#B28218": GOLD_SOFT,  # Manipulation main bar (eyebrow bar handled separately)
    # 1. Robots and platforms (sapphire)
    "#1F3F60": SAPPHIRE,
    "#B3BEC9": "#3A648E",  # vehicles 30
    # 2. Industrial components (turquoise)
    "#1F6968": TURQUOISE,
    # 3. Tools and hardware (satin gold)
    "#8F6208": GOLD,
    # 4. Manipulation benchmarks (champagne-gold ramp)
    "#CDAD68": "#C8B388",  # YCB-inspired 72
    "#D5BA80": "#A9956D",  # toys and games 40
    "#DDC798": "#8B7A58",  # building blocks 16
    "#E5D4B0": "#6E6146",  # articulated 13
    # 5. Everyday objects (pomegranate ramp)
    "#743E37": POMEGRANATE,
    "#9B746F": "#C6726A",  # food 66 (contains dark text; contrast 5.12:1 AA)
    "#A07B76": "#B36660",  # miscellaneous 57
    "#A5827E": "#A35E59",  # animals and figures 43
    "#AB8A86": "#955754",  # coins and small items 24
    "#B0918D": "#87514F",  # laboratory 17
    "#B59995": "#7A4B4A",  # art supplies 13
    "#BBA09C": "#6E4546",  # sports equipment 12
    "#C0A7A4": "#694346",  # medical 10
    "#C5AFAC": "#603F43",  # musical instruments 10
    "#CAB6B3": "#583B40",  # plants 8
    "#D0BDBB": "#51383D",  # packaging 7
    # 6. Perception and calibration (slate-blue ramp)
    "#596A73": INK_MUTED,
    "#8B979D": "#8297A8",  # textured objects 20
    "#95A0A5": "#758B9D",  # zone markers 15
    "#9FA9AE": "#697F91",  # calibration 9
    "#A9B2B6": "#5D7386",  # deformable 8
    "#B3BABF": "#53687B",  # transparent objects 8
    "#BDC3C7": "#4B6073",  # occluders 8
    "#C7CCCF": "#43586B",  # distractors 8
    # 7. Scenes and primitives (silver-alabaster ramp)
    "#1E2D3D": INK_SECONDARY,
    "#B2B8BD": "#6E8397",  # environments 29
}

COVERAGE_SWATCH_STROKE_MAP: dict[str, str] = {
    "#6D8298": "#6FA8DC",
    "#CDAE69": "#A9956D",
    "#A5827D": "#A35E59",
    "#939EA4": "#64798B",
    "#6D7681": "#94A8B8",
}


def transform_coverage(text: str) -> str:
    """Transform assets/coverage.svg to NCP Midnight Prussian Sapphire."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if "<style>" in line:
            out_lines.append(line)
            out_lines.append(
                f'  <rect x="0" y="0" width="431.0" height="445.0" fill="{CANVAS}"/>\n'
            )
            continue

        def replace_tag(m: re.Match[str]) -> str:
            tag, attrs, self_close = m.group(1), m.group(2), m.group(3)
            if tag not in {"rect", "text", "line"}:
                return m.group(0)

            def replace_attr(am: re.Match[str]) -> str:
                prop, val = am.group(1), am.group(2).upper()
                if tag == "rect":
                    if prop == "fill":
                        if val == "#B28218" and 'y="11.00"' in attrs:
                            mapped = GOLD
                        else:
                            mapped = COVERAGE_BAR_MAP.get(val)
                            if mapped is None:
                                raise ValueError(f"coverage: unmapped rect fill {val}")
                    else:  # stroke on legend swatches
                        mapped = COVERAGE_SWATCH_STROKE_MAP.get(val)
                        if mapped is None:
                            raise ValueError(f"coverage: unmapped rect stroke {val}")
                elif tag == "text":
                    if val == "#FFFFFF":
                        mapped = CANVAS
                    elif val == "#1E2D3D":
                        # Role title & count in bar chart use secondary silver-slate; headings/totals use alabaster
                        if 'y="205.40"' in attrs and 'x="14.00"' in attrs:
                            mapped = INK_SECONDARY
                        elif 'y="215.70"' in attrs:
                            mapped = INK_SECONDARY
                        else:
                            mapped = INK_ALABASTER
                    elif val == "#334454":
                        mapped = INK_SECONDARY
                    elif val == "#596A73":
                        mapped = INK_MUTED
                    elif val == "#1F3F60":
                        mapped = SAPPHIRE
                    elif val == "#1F6968":
                        mapped = TURQUOISE
                    elif val == "#8F6208":
                        # Eyebrow, Tools role title, and table column header use crisp satin gold;
                        # multi-line suggested-additions table body uses soft champagne-gold (13.0:1).
                        if 'font-weight="700"' in attrs:
                            mapped = GOLD
                        else:
                            mapped = GOLD_SOFT
                    elif val == "#B28218":
                        mapped = GOLD_SOFT
                    elif val == "#743E37":
                        mapped = POMEGRANATE
                    else:
                        raise ValueError(f"coverage: unmapped text color {val}")
                elif tag == "line" and val == "#D2E0E2":
                    mapped = BORDER
                else:
                    raise ValueError(f"coverage: unmapped {tag} {prop}={val}")
                return f'{prop}="{mapped}"'

            new_attrs = ATTR_COLOR_RE.sub(replace_attr, attrs)
            return f"<{tag}{new_attrs}{self_close}>"

        out_lines.append(TAG_RE.sub(replace_tag, line))
    return "".join(out_lines)


TRANSFORMS = {
    "assets/pipeline.svg": transform_pipeline,
    "assets/gallery.svg": transform_gallery,
    "assets/coverage.svg": transform_coverage,
}


def render_one(src_rel: str) -> bytes:
    src_text = (ROOT / src_rel).read_text(encoding="utf-8")
    return TRANSFORMS[src_rel](src_text).encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify committed dark SVGs match deterministic generator output byte-for-byte",
    )
    args = parser.parse_args(argv)

    mismatches: list[str] = []
    for src_rel, dst_rel in FIGURES:
        expected = render_one(src_rel)
        dst_path = ROOT / dst_rel
        if args.check:
            if not dst_path.is_file() or dst_path.read_bytes() != expected:
                mismatches.append(dst_rel)
        else:
            dst_path.write_bytes(expected)

    if args.check:
        if mismatches:
            print("Dark figure mismatch: " + ", ".join(mismatches), file=sys.stderr)
            return 1
        print(f"Verified {len(FIGURES)} dark SVG figures byte-exact.")
    else:
        print(f"Generated {len(FIGURES)} dark SVG figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

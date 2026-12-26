"""Offline unit tests for cobot-atlas local oMLX + procedural + SOTA++ Agentic Vision QA pipeline."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "local"))

import omlx_client  # noqa: E402
import prompt_builder  # noqa: E402
import vlm_qa  # noqa: E402


class _MockOmlxServer:
    """In-process mock OpenAI-compatible oMLX server supporting sequential multi-round responses."""

    def __init__(self, models: list[str], responses: dict | list[dict]):
        self.models = models
        self.responses = list(responses) if isinstance(responses, list) else [responses]
        self.requests: list[dict] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": m} for m in parent.models]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                idx = min(len(parent.requests), len(parent.responses) - 1)
                parent.requests.append(payload)
                body = json.dumps({
                    "choices": [{"message": {"content": json.dumps(parent.responses[idx])}}]
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"


class TestLocalCobotPipeline(unittest.TestCase):
    def test_extract_json_handles_fences_and_think_tags(self):
        raw = '<think>analyzing object</think>\n```json\n{"pass": true, "score": 9.1}\n```'
        parsed = omlx_client.extract_json_object(raw)
        self.assertEqual(parsed, {"pass": True, "score": 9.1})

    def test_route_selection_sends_exact_props_to_procedural(self):
        self.assertEqual(prompt_builder.select_route("calibration_charuco_board", "calibration"), "procedural")
        self.assertEqual(prompt_builder.select_route("occluder_transparent", "occluders"), "procedural")
        self.assertEqual(prompt_builder.select_route("bell_jar", "household"), "procedural")
        self.assertEqual(prompt_builder.select_route("distractor_colorful", "distractors"), "procedural")
        self.assertEqual(prompt_builder.select_route("gripper_shadow_hand", "robotics"), "procedural")
        self.assertEqual(prompt_builder.select_route("robot_arm_ur5_blue", "robotics"), "neural_i23d")

    def test_deterministic_and_hybrid_offline_fallback(self):
        plan_det = prompt_builder.build_prompt_plan("mug_tilted_red", "household", "red ceramic mug")
        self.assertEqual(plan_det.source, "deterministic")
        self.assertEqual(plan_det.route, "neural_i23d")
        self.assertTrue(plan_det.prompt.startswith(prompt_builder.RGBA_PREFIX))

        offline = omlx_client.OmlxClient(base_url="http://127.0.0.1:9/v1", timeout=0.5)
        plan_hyb = prompt_builder.build_prompt_plan(
            "robot_arm_ur5_blue", "robotics", "six-axis articulated robot arm", mode="hybrid", omlx=offline
        )
        self.assertEqual(plan_hyb.source, "deterministic")
        self.assertEqual(plan_hyb.route, "neural_i23d")

    def test_omlx_llm_prompt_builder_uses_vision_qwen_model(self):
        resp = {
            "prompt": "Subject: Six-axis collaborative robot arm with anodized blue joint caps and matte white links.",
            "elevation_deg": 32,
            "azimuth_deg": 38,
            "qa_checks": ["six clean joints", "solid mounting flange", "no floating debris"],
            "reasoning": "Elevated view separates all six joints.",
        }
        models = [
            "Qwen3-Embedding-8B-4bit-DWQ",
            "chandra-ocr-2-8bit-mlx",
            "mlx-community/LocateAnything-3B-bf16",
            "Qwen4-35B-A3B-oQ4e-mtp",
        ]
        with _MockOmlxServer(models, resp) as srv:
            client = omlx_client.OmlxClient(base_url=srv.base_url)
            self.assertEqual(client.find_specialist_model("ocr"), "chandra-ocr-2-8bit-mlx")
            self.assertEqual(client.find_specialist_model("grounding"), "mlx-community/LocateAnything-3B-bf16")
            plan = prompt_builder.build_prompt_plan(
                "robot_arm_ur5_blue", "robotics", "UR5 cobot arm", mode="llm", omlx=client
            )
            self.assertEqual(plan.source, "omlx_llm")
            self.assertEqual(plan.llm_model, "Qwen4-35B-A3B-oQ4e-mtp")
            self.assertTrue(plan.prompt.startswith(prompt_builder.RGBA_PREFIX))
            self.assertEqual(plan.elevation_deg, 32)

    def test_agentic_two_stage_zoom_and_specialist_cross_checks(self):
        with tempfile.TemporaryDirectory() as td:
            sheet = Path(td) / "sheet.jpg"
            Image.new("RGB", (600, 400), (247, 243, 233)).save(sheet, format="JPEG")

            r1 = {
                "pass": False,
                "score": 5.5,
                "geometry_ok": True,
                "back_and_underside_ok": False,
                "part_count_ok": True,
                "texture_ok": True,
                "pose_ok": False,
                "defects": ["suspected open underside holes"],
                "suspect_crops": [
                    {"label": "low_m25_underside", "box": [0.5, 0.65, 0.98, 0.98], "concern": "check underside"}
                ],
                "recommended_fix": "baseplate_seal",
            }
            r2 = {
                "pass": False,
                "score": 4.2,
                "confirmed_defects": ["pegs protrude through open underside of peg board"],
                "refuted_concerns": [],
                "recommended_fix": "baseplate_seal",
            }
            grounding_resp = {
                "counted_parts": {"pegs": 9},
                "count_mismatch": False,
                "notes": "9 pegs visible",
            }
            models = ["Qwen4-35B-A3B-oQ4e-mtp", "mlx-community/LocateAnything-3B-bf16"]
            with _MockOmlxServer(models, [r1, r2, grounding_resp]) as srv:
                verdict = vlm_qa.critique_turnaround_sheet(
                    sheet,
                    item_id="peg_insertion_board",
                    category="manipulation",
                    qa_checks=["flat resting base", "blind sockets"],
                    geometric_oracles={"base_contact_span_ratio": 0.42, "symmetry_residual_p90": 0.03},
                    expected_parts=["9 wooden pegs"],
                    omlx=omlx_client.OmlxClient(base_url=srv.base_url),
                )
                self.assertFalse(verdict["pass"])
                self.assertEqual(verdict["recommended_fix"], "baseplate_seal")
                self.assertEqual(verdict["score"], 4.2)
                self.assertTrue(verdict["agentic_trace"]["zoom_round_executed"])
                self.assertEqual(verdict["agentic_trace"]["specialists"]["grounding"]["status"], "checked")
                # Round 1 (global) + Round 2 (2x zoom crop) + Stage 3 (grounding specialist)
                self.assertEqual(len(srv.requests), 3)
                self.assertEqual(srv.requests[0]["model"], "Qwen4-35B-A3B-oQ4e-mtp")
                self.assertEqual(srv.requests[1]["model"], "Qwen4-35B-A3B-oQ4e-mtp")
                self.assertEqual(srv.requests[2]["model"], "mlx-community/LocateAnything-3B-bf16")

    def test_procedural_builder_geometric_oracles_and_opencv_fiducials(self):
        try:
            import cv2  # noqa: F401
            import trimesh  # noqa: F401
        except ImportError:
            self.skipTest("trimesh/cv2 unavailable in lightweight test python")
        import procedural_builders as pb

        with tempfile.TemporaryDirectory() as td:
            for iid in ("calibration_charuco_board", "bell_jar", "distractor_colorful", "occluder_transparent"):
                out = Path(td) / f"{iid}.glb"
                pb.build_asset(iid, out)
                self.assertTrue(out.is_file())
                geo = vlm_qa.geometric_qa(out)
                self.assertTrue(geo["pass"], f"{iid} failed geometric QA: {geo}")
                self.assertIn("base_contact_span_ratio", geo)
                self.assertIn("symmetry_residual_p90", geo)
                self.assertLess(geo["symmetry_residual_p90"], 0.15)

            # Objective OpenCV ChArUco verification directly on the packed GLB baseColorTexture
            sc = trimesh.load(str(Path(td) / "calibration_charuco_board.glb"), force="scene")
            tex_img = None
            for g in sc.geometry.values():
                mat = getattr(getattr(g, "visual", None), "material", None)
                if getattr(mat, "baseColorTexture", None) is not None:
                    tex_img = mat.baseColorTexture
                    break
            self.assertIsNotNone(tex_img, "ChArUco GLB missing baseColorTexture")
            ch_png = Path(td) / "charuco.png"
            tex_img.save(ch_png)
            fid = vlm_qa.verify_opencv_fiducials(ch_png, board_type="charuco")
            self.assertTrue(fid["detected"], f"ChArUco fiducial check failed: {fid}")
            self.assertGreaterEqual(fid["markers"], 10)
            self.assertGreaterEqual(fid["charuco_corners"], 10)

            # Verify stratified 2D-surfel GLB -> SPZ v2 + SOG v2 + .splat export
            import io
            import zipfile
            import splat_export

            hand = Path(td) / "gripper_shadow_hand.glb"
            pb.build_asset("gripper_shadow_hand", hand)
            geo_hand = vlm_qa.geometric_qa(hand)
            self.assertTrue(geo_hand["pass"], f"gripper_shadow_hand failed geometric QA: {geo_hand}")

            dodec = Path(td) / "distractor_colorful.glb"
            spz_out = Path(td) / "distractor_colorful.spz"
            sog_out = Path(td) / "distractor_colorful.sog"
            splat_out = Path(td) / "distractor_colorful.splat"
            res = splat_export.convert_glb(
                dodec, spz_out=spz_out, sog_out=sog_out, splat_out=splat_out, n_gaussians=2048, seed=7
            )
            self.assertGreater(res["gaussians"], 500)
            self.assertEqual(spz_out.read_bytes()[:2], b"\x1f\x8b")  # SPZ v2 gzip header
            self.assertEqual(splat_out.stat().st_size, res["gaussians"] * 32)
            with zipfile.ZipFile(sog_out, "r") as zf:
                meta = json.loads(zf.read("meta.json"))
                self.assertEqual(meta["version"], 2)
                self.assertEqual(meta["count"], res["gaussians"])
                self.assertEqual(len(meta["scales"]["codebook"]), 256)
                self.assertEqual(len(meta["sh0"]["codebook"]), 256)
                for fn in ("means_l.webp", "means_u.webp", "quats.webp", "scales.webp", "sh0.webp"):
                    im = Image.open(io.BytesIO(zf.read(fn)))
                    self.assertIn(im.mode, ("RGB", "RGBA"))
                    if fn in ("quats.webp", "sh0.webp"):
                        self.assertEqual(im.mode, "RGBA")

    def test_deterministic_seeding_dedup_and_retry_adaptation(self):
        import run_local_pipeline as rlp

        # Deterministic seeds are order-independent and reproducible across calls
        s1 = rlp.derive_seed("letter_block_A", "mesh", 0, deterministic=True)
        s2 = rlp.derive_seed("letter_block_A", "mesh", 0, deterministic=True)
        s3 = rlp.derive_seed("letter_block_A", "mesh", 1, deterministic=True)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

        # Non-deterministic mode draws fresh entropy
        rand_seeds = {rlp.derive_seed("letter_block_A", "mesh", 0, deterministic=False) for _ in range(6)}
        self.assertGreater(len(rand_seeds), 1)

        # Prompt retry adaptation injects concrete corrective guidance
        adapted = rlp.adapt_prompt_for_retry("Subject: red mug.", ["detached islands (2)", "unstable base"], attempt=1)
        self.assertIn("zero floating or detached", adapted)
        self.assertIn("flat closed bottom", adapted)

        # Autonomous --all campaign + cross-category deduplication reuses verified GLB without regenerating
        try:
            import trimesh  # noqa: F401
        except ImportError:
            self.skipTest("trimesh unavailable in lightweight test python")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            manifest = Path(td) / "mini_manifest.json"
            manifest.write_text(json.dumps([
                {"id": "arrow_curved", "category": "primitives", "prompt": "curved red arrow"},
                {"id": "arrow_curved", "category": "zone_markers", "prompt": "curved red arrow"},
            ]))
            rc = rlp.main(["--all", "--manifest", str(manifest), "--out-dir", str(out_dir)])
            self.assertEqual(rc, 0)
            rec1 = json.loads((out_dir / "primitives" / "arrow_curved" / "local_pipeline_record.json").read_text())
            rec2 = json.loads((out_dir / "zone_markers" / "arrow_curved" / "local_pipeline_record.json").read_text())
            self.assertEqual(rec1["status"], "ok")
            self.assertEqual(rec2["status"], "deduplicated")
            self.assertTrue(rec1["deterministic"] and rec2["deterministic"])
            self.assertEqual(
                rlp.file_sha256(out_dir / "primitives" / "arrow_curved" / "arrow_curved.glb"),
                rlp.file_sha256(out_dir / "zone_markers" / "arrow_curved" / "arrow_curved.glb"),
            )

    def test_self_contained_matting_and_trellis_runtime(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        # Verify scripts/local/ has zero runtime dependency on external relief-atlas paths.
        for py_path in sorted((repo_root / "scripts" / "local").glob("*.py")):
            self.assertNotIn("relief-atlas", py_path.read_text(encoding="utf-8").lower(), msg=py_path.name)
            self.assertNotIn("relief_dir", py_path.read_text(encoding="utf-8").lower(), msg=py_path.name)

        try:
            import numpy as np
            from PIL import Image
            import matting
            import trellis_runtime as tr
        except ImportError:
            self.skipTest("numpy/PIL/scipy unavailable in lightweight test python")

        # Chroma matting isolates a centered colored object against a neutral studio backdrop.
        arr = np.full((128, 128, 3), 240, dtype=np.uint8)
        arr[32:96, 32:96] = (200, 40, 40)
        rgba, stats = matting.matte_image(Image.fromarray(arr, "RGB"), method="chroma")
        self.assertEqual(stats["method"], "chroma")
        self.assertTrue(matting.has_object(rgba))
        cleaned = tr.clean_reference_rgba(rgba)
        self.assertEqual(cleaned.mode, "RGBA")
        premult = tr.clean_reference_for_trellis(rgba)
        self.assertEqual(premult.mode, "RGB")

        # Narrow-band DC scale adjustment keeps [-0.5, 0.5]^3 strictly inside bounds.
        adj = tr._adjust_remesh_dc_kwargs({"resolution": 1024, "band": 1.0, "scale": 1.00293}, max_res=384)
        self.assertEqual(adj["resolution"], 384)
        self.assertGreater(adj["scale"], 1.01)

        # Spatially welded island pruner removes a tiny floating triangle while keeping main mesh.
        # Build a 200-triangle grid plus 1 tiny floating triangle far away (share = 1/201 < 0.01).
        verts = []
        faces = []
        for i in range(11):
            for j in range(11):
                verts.append([i * 0.1, j * 0.1, 0.0])
        for i in range(10):
            for j in range(10):
                a = i * 11 + j
                faces.append([a, a + 1, a + 11])
                faces.append([a + 1, a + 12, a + 11])
        base_n = len(verts)
        verts.extend([[5.0, 5.0, 5.0], [5.01, 5.0, 5.0], [5.0, 5.01, 5.0]])
        faces.append([base_n, base_n + 1, base_n + 2])
        new_v, new_f, removed_pts, rep = tr.prune_detached_islands(np.array(verts), np.array(faces))
        self.assertEqual(rep["removed_components"], 1)
        self.assertEqual(len(new_f), 200)
        self.assertGreater(len(removed_pts), 0)
        self.assertGreater(len(new_v), 0)


if __name__ == "__main__":
    unittest.main()

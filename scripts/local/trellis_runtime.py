"""Self-contained Apple Silicon MPS runtime, cleanup, and GLB export for TRELLIS.2-4B.

Tailored for cobot-atlas offline robotics-object synthesis and repairs:
- Neutralizes the gated RMBG-2.0 dependency when studio RGBA cutouts are supplied.
- Cleans RGBA contact-shadow fringes while protecting enclosed interior holes.
- Patches TRELLIS.2 sparse attention and cascade token budgets for Apple Silicon MPS.
- Lifts unphysical `[0, 0, 0]` dark-void voxels and prunes floating debris islands
  using spatially welded minimax-bottleneck connectivity before baking PBR GLBs.
"""
from __future__ import annotations

import gc
import itertools
import math
import os
import sys
import warnings
from collections import deque
from pathlib import Path

import numpy as np

DETACHED_GAP_MIN = 0.015      # minimum gap / bbox diagonal to count as floating debris
DETACHED_SHARE_MAX = 0.01     # preserve substantial secondary parts (>1% of faces)

_MPS_PATCHES_INSTALLED = False


class _NoRembg:
    """Drop-in bypass for gated RMBG-2.0 when pre-matted RGBA cutouts are provided."""

    def __init__(self, *args, **kwargs):
        pass

    def to(self, device):
        return self

    def cpu(self):
        return self

    def __call__(self, image):
        raise RuntimeError("background removal requested while RMBG bypass is active")


def setup_trellis_imports(trellis_mac_dir: Path) -> None:
    """Add local TRELLIS.2 Apple Silicon source and stub directories to sys.path."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("ATTN_BACKEND", "sdpa")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    for candidate in (trellis_mac_dir / "TRELLIS.2", trellis_mac_dir):
        if candidate.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    stubs = trellis_mac_dir / "stubs"
    if stubs.is_dir() and str(stubs) not in sys.path:
        sys.path.append(str(stubs))

    try:
        import flex_gemm  # noqa: F401
        os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
    except (ImportError, RuntimeError):
        os.environ.setdefault("SPARSE_CONV_BACKEND", "none")

    try:
        import trellis2.pipelines.rembg as rembg_mod
        rembg_mod.BiRefNet = _NoRembg
    except ImportError:
        pass


# --------------------------------------------------------- geometry helpers

def gltf_vertices(vertices: np.ndarray) -> np.ndarray:
    """Rotate TRELLIS Z-up vertices into glTF 2.0 right-handed Y-up coordinates."""
    return np.asarray(vertices)[:, [0, 2, 1]] * np.array([1, 1, -1])


def _island_analysis(vertices: np.ndarray, faces: np.ndarray, *, quantize: float = 1e5) -> dict | None:
    """Spatially weld vertices and compute minimax-bottleneck gaps from the main shell."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3 or not len(f) or not len(v):
        return None
    finite_v = np.isfinite(v).all(axis=1)
    safe_v = np.where(finite_v[:, None], v, 0.0)
    q = np.round(safe_v * quantize).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).reshape(-1)
    valid = ((f >= 0) & (f < len(v))).all(axis=1)
    safe_f = np.where(valid[:, None], f, 0)
    fw = inv[safe_f]
    valid &= (
        finite_v[safe_f].all(axis=1)
        & (fw[:, 0] != fw[:, 1]) & (fw[:, 1] != fw[:, 2]) & (fw[:, 0] != fw[:, 2])
    )
    if not bool(valid.any()):
        return None

    fw_valid = fw[valid]
    edges = np.vstack([fw_valid[:, [0, 1]], fw_valid[:, [1, 2]], fw_valid[:, [2, 0]]])
    graph = coo_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(len(first), len(first)),
    )
    n_comp, comp_of_welded = connected_components(graph, directed=False)
    comp_per_face = comp_of_welded[fw_valid[:, 0]]
    counts = np.bincount(comp_per_face, minlength=n_comp)
    main = int(np.argmax(counts))
    total = int(counts.sum())
    welded_pos = v[first]
    gap = np.zeros(n_comp, dtype=np.float64)
    used_welded = np.unique(fw_valid)
    ext = welded_pos[used_welded].max(axis=0) - welded_pos[used_welded].min(axis=0)
    diag = float(np.linalg.norm(ext))
    if diag > 0.0:
        active = [ci for ci in range(n_comp) if counts[ci] > 0]
        comp_pts = {ci: welded_pos[np.unique(fw_valid[comp_per_face == ci])] for ci in active}
        comp_lo = {ci: pts.min(axis=0) for ci, pts in comp_pts.items()}
        comp_hi = {ci: pts.max(axis=0) for ci, pts in comp_pts.items()}

        def _aabb_dist(a: int, b: int) -> float:
            diff = np.maximum(0.0, np.maximum(comp_lo[a] - comp_hi[b], comp_lo[b] - comp_hi[a]))
            return float(np.linalg.norm(diff))

        best = {ci: float("inf") for ci in active}
        best[main] = 0.0
        unvisited = set(active)
        while unvisited:
            u = min(unvisited, key=lambda c: best[c])
            unvisited.remove(u)
            bu = best[u]
            gap[u] = bu / diag
            if not unvisited:
                break
            cands = [w for w in unvisited if max(bu, _aabb_dist(u, w)) < best[w]]
            if not cands:
                continue
            tree_u = cKDTree(comp_pts[u])
            for w in cands:
                d = float(np.min(tree_u.query(comp_pts[w], k=1)[0]))
                cand_gap = max(bu, d)
                if cand_gap < best[w]:
                    best[w] = cand_gap
    comp_all = np.full(len(f), -1, dtype=np.int64)
    comp_all[valid] = comp_per_face
    return {"comp_all": comp_all, "counts": counts, "main": main, "total": total, "gap": gap, "n_comp": int(n_comp)}


def prune_detached_islands(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    gap_min: float = DETACHED_GAP_MIN,
    share_max: float = DETACHED_SHARE_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Drop small floating debris shells and compact the remaining mesh."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    report = {"removed_components": 0, "removed_faces": 0, "removed_face_share": 0.0, "removed_max_gap": 0.0}
    analysis = _island_analysis(v, f)
    if analysis is None:
        return v, f, np.empty((0, 3), dtype=np.float64), report
    counts, gap, main, total = analysis["counts"], analysis["gap"], analysis["main"], analysis["total"]
    shares = counts / float(total)
    drop_comps = [
        ci for ci in range(analysis["n_comp"])
        if ci != main and counts[ci] > 0 and shares[ci] <= share_max and gap[ci] >= gap_min
    ]
    if not drop_comps:
        return v, f, np.empty((0, 3), dtype=np.float64), report

    drop = np.isin(analysis["comp_all"], drop_comps)
    removed_ids = np.unique(f[drop])
    removed_points = v[removed_ids]
    keep_faces = f[~drop]
    used = np.unique(keep_faces)
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    new_v = v[used]
    new_f = remap[keep_faces]
    report.update({
        "removed_components": len(drop_comps),
        "removed_faces": int(drop.sum()),
        "removed_face_share": round(float(shares[drop_comps].sum()), 4),
        "removed_max_gap": round(float(max(gap[ci] for ci in drop_comps)), 4),
        "removed_vertices": int(len(removed_ids)),
        "kept_vertices": int(len(new_v)),
        "kept_faces": int(len(new_f)),
    })
    return new_v, new_f, removed_points, report


# --------------------------------------------------------- reference cleanup

def _fill_holes_2d(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if not m.any() or m.all():
        return m.copy()
    try:
        from scipy import ndimage
        return ndimage.binary_fill_holes(m)
    except ImportError:
        h, w = m.shape
        ext = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            for y in (0, h - 1):
                if not m[y, x] and not ext[y, x]:
                    ext[y, x] = True
                    q.append((y, x))
        for y in range(h):
            for x in (0, w - 1):
                if not m[y, x] and not ext[y, x]:
                    ext[y, x] = True
                    q.append((y, x))
        while q:
            cy, cx = q.popleft()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and not m[ny, nx] and not ext[ny, nx]:
                    ext[ny, nx] = True
                    q.append((ny, nx))
        return ~ext


def clean_reference_rgba(image):
    """Strip exterior studio shadow skirts while protecting enclosed cutouts."""
    from PIL import Image, ImageFilter

    arr = np.array(image.convert("RGBA"), copy=True)
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    core = alpha >= 242
    core_aa = np.asarray(Image.fromarray((core * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))) > 0
    enclosed = _fill_holes_2d(core)

    noise = (~core_aa) & (alpha < 40)
    rgb_max = rgb.max(axis=-1)
    rgb_min = rgb.min(axis=-1)
    chroma = rgb_max.astype(np.int16) - rgb_min.astype(np.int16)
    exterior_fringe = (~enclosed) & (~core_aa) & (alpha >= 40) & (alpha < 242)
    dark_skirt = exterior_fringe & (rgb_max < 96) & (chroma < 36)

    ys_c, _ = np.nonzero(core)
    if len(ys_c):
        y0_c, y1_c = int(ys_c.min()), int(ys_c.max())
        y_floor_band = y0_c + int(0.75 * max(y1_c - y0_c + 1, 1))
        yy = np.arange(alpha.shape[0], dtype=np.int32)[:, None]
        cast_shadow = exterior_fringe & (yy >= y_floor_band) & (alpha < 200) & (rgb_max < 150) & (chroma < 32)
    else:
        cast_shadow = np.zeros_like(core)

    alpha[noise | dark_skirt | cast_shadow] = 0
    if int(core.sum()) >= 256:
        try:
            from scipy import ndimage
            lbl, n_comp = ndimage.label(alpha > 0)
            if n_comp > 1:
                has_core = np.bincount(lbl.ravel(), weights=core.ravel().astype(np.float32)) > 0
                has_core[0] = False
                alpha[~has_core[lbl]] = 0
        except ImportError:
            pass
    arr[..., 3] = alpha
    return Image.fromarray(arr, "RGBA")


def clean_reference_for_trellis(image, *, margin_ratio: float = 0.06):
    """Clean RGBA alpha, crop with symmetric context margin, and premultiply RGB."""
    from PIL import Image

    rgba = clean_reference_rgba(image)
    max_size = max(rgba.size)
    if max_size > 1024:
        scale = 1024.0 / float(max_size)
        rgba = rgba.resize(
            (max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    arr = np.asarray(rgba)
    alpha = arr[..., 3]
    ys, xs = np.nonzero(alpha > 64)
    if not len(ys):
        ys, xs = np.nonzero(alpha > 0)
    if len(ys):
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
    else:
        x0, y0, x1, y1 = 0, 0, rgba.width - 1, rgba.height - 1

    span = max(x1 - x0 + 1, y1 - y0 + 1, 1)
    pad = max(2, int(round(span * float(margin_ratio)))) if margin_ratio > 0 else 0
    side = span + 2 * pad
    cx, cy = 0.5 * (x0 + x1 + 1), 0.5 * (y0 + y1 + 1)
    left, top = int(math.floor(cx - 0.5 * side)), int(math.floor(cy - 0.5 * side))
    cropped = rgba.crop((left, top, left + side, top + side))
    crop_f = np.asarray(cropped, dtype=np.float32) / 255.0
    rgb_premult = np.clip(crop_f[..., :3] * crop_f[..., 3:4] * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb_premult, "RGB")


# --------------------------------------------------------- MPS patches

def _free_mps_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _varlen_sdpa(q, k, v, q_seqlen, kv_seqlen, *, q_chunk: int | None = None):
    """Exact variable-length SDPA with adaptive chunking for Apple Silicon MPS."""
    import torch
    import torch.nn.functional as F

    q_lens = q_seqlen.tolist() if hasattr(q_seqlen, "tolist") else [int(x) for x in q_seqlen]
    kv_lens = q_lens if kv_seqlen is q_seqlen else (
        kv_seqlen.tolist() if hasattr(kv_seqlen, "tolist") else [int(x) for x in kv_seqlen]
    )
    max_q = max(q_lens) if q_lens else 0
    max_kv = max(kv_lens) if kv_lens else 0
    if max_q == 0 or max_kv == 0:
        return torch.zeros((q.shape[0], q.shape[1], v.shape[-1]), device=q.device, dtype=q.dtype)

    try:
        import flex_gemm as _fg
        flex_fwd = getattr(getattr(getattr(_fg, "kernels", None), "cuda", None), "sparse_attention_fwd", None)
    except Exception:
        flex_fwd = None
    if (
        flex_fwd is not None
        and max_q <= 2048 and max_kv <= 2048
        and q.device.type in ("mps", "cuda")
        and q.shape[-1] == v.shape[-1]
        and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        cu_q = torch.tensor([0, *itertools.accumulate(q_lens)], device=q.device, dtype=torch.int32)
        cu_kv = cu_q if kv_lens is q_lens else torch.tensor(
            [0, *itertools.accumulate(kv_lens)], device=q.device, dtype=torch.int32
        )
        return flex_fwd(
            q.contiguous(), k.contiguous(), v.contiguous(),
            cu_q, cu_kv, max_q, max_kv, 1.0 / math.sqrt(float(q.shape[-1])),
        )

    num_heads = max(int(q.shape[1]), 1)
    out_parts = []
    q_off = kv_off = 0
    for ql, kvl in zip(q_lens, kv_lens):
        if ql == 0:
            kv_off += kvl
            continue
        if kvl == 0:
            out_parts.append(torch.zeros((ql, q.shape[1], v.shape[-1]), device=q.device, dtype=q.dtype))
            q_off += ql
            continue
        qb = q[q_off:q_off + ql].permute(1, 0, 2).unsqueeze(0)
        kb = k[kv_off:kv_off + kvl].permute(1, 0, 2).unsqueeze(0)
        vb = v[kv_off:kv_off + kvl].permute(1, 0, 2).unsqueeze(0)
        step = int(q_chunk) if q_chunk is not None else max(1024, min(ql, 268_435_456 // max(num_heads * kvl, 1)))
        if ql <= step:
            out_parts.append(F.scaled_dot_product_attention(qb, kb, vb).squeeze(0).permute(1, 0, 2))
        else:
            out_parts.append(torch.cat([
                F.scaled_dot_product_attention(qb[:, :, s:s + step], kb, vb).squeeze(0).permute(1, 0, 2)
                for s in range(0, ql, step)
            ], dim=0))
        q_off += ql
        kv_off += kvl
    return torch.cat(out_parts, dim=0)


def install_trellis_mps_patches(*, force: bool = False) -> bool:
    """Install Apple Silicon MPS sparse-attention, cascade-memory, and RGBA-clean patches."""
    global _MPS_PATCHES_INSTALLED
    if _MPS_PATCHES_INSTALLED and not force:
        return True

    try:
        import torch
        from PIL import Image
        import trellis2.modules.sparse.basic  # noqa: F401
        import trellis2.modules.sparse as sp_pkg
        import trellis2.modules.sparse.attention as attn_pkg
        import trellis2.modules.sparse.attention.full_attn as full_mod
        import trellis2.modules.sparse.attention.windowed_attn as win_mod
        import trellis2.modules.sparse.attention.modules as attn_modules
        from trellis2.modules.sparse import SparseTensor, VarLenTensor, config as sp_cfg
        from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline
        try:
            from trellis2.pipelines.samplers.flow_euler import FlowEulerSampler
        except (ImportError, ModuleNotFoundError, AttributeError):
            FlowEulerSampler = None
    except (ImportError, ModuleNotFoundError, AttributeError):
        return False

    if getattr(VarLenTensor, "reduce", None) is not None and not getattr(VarLenTensor, "_cobot_mps_reduce", False):
        def _fast_reduce(self, op: str, dim=None, keepdim: bool = False):
            if isinstance(dim, int):
                dim = (dim,)
            if op == "mean":
                red = self.feats.mean(dim=dim, keepdim=keepdim)
            elif op == "sum":
                red = self.feats.sum(dim=dim, keepdim=keepdim)
            elif op == "prod":
                red = self.feats.prod(dim=dim, keepdim=keepdim)
            else:
                raise ValueError(f"Unsupported reduce operation: {op}")
            if dim is None or 0 in dim:
                return red
            if len(self.layout) == 1:
                return getattr(red, op)(dim=0, keepdim=True)
            return torch.segment_reduce(red, reduce=op, lengths=self.seqlen)

        VarLenTensor.reduce = _fast_reduce
        VarLenTensor._cobot_mps_reduce = True

    if FlowEulerSampler is not None and not getattr(FlowEulerSampler, "_cobot_mps_euler", False):
        from easydict import EasyDict as _edict
        from tqdm import tqdm as _tqdm

        def _pruned_euler_sample(self, model, noise, cond=None, steps: int = 50, rescale_t: float = 1.0,
                                 verbose: bool = True, tqdm_desc: str = "Sampling", **kwargs):
            sample = noise
            t_seq = np.linspace(1, 0, steps + 1)
            t_seq = (rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)).tolist()
            ret = _edict({"samples": None, "pred_x_t": [], "pred_x_0": []})
            for t, t_prev in _tqdm(list(zip(t_seq[:-1], t_seq[1:])), desc=tqdm_desc, disable=not verbose):
                sample = self.sample_once(model, sample, t, t_prev, cond, **kwargs).pred_x_prev
            ret.samples = sample
            return ret

        FlowEulerSampler.sample = _pruned_euler_sample
        FlowEulerSampler._cobot_mps_euler = True

    orig_full = full_mod.sparse_scaled_dot_product_attention
    orig_win_self = win_mod.sparse_windowed_scaled_dot_product_self_attention
    orig_win_cross = win_mod.sparse_windowed_scaled_dot_product_cross_attention

    def _patched_full_sdpa(*args, **kwargs):
        if sp_cfg.ATTN not in ("sdpa", "naive"):
            return orig_full(*args, **kwargs)
        nargs = len(args) + len(kwargs)
        if nargs == 1:
            qkv = args[0] if args else kwargs["qkv"]
            s = qkv
            q_seqlen = [qkv.layout[i].stop - qkv.layout[i].start for i in range(qkv.shape[0])]
            kv_seqlen = q_seqlen
            q, k, v = qkv.feats.unbind(dim=1)
            N = L = None
        elif nargs == 2:
            q_in = args[0] if len(args) > 0 else kwargs["q"]
            kv_in = args[1] if len(args) > 1 else kwargs["kv"]
            if isinstance(q_in, VarLenTensor):
                s = q_in
                q_seqlen = [q_in.layout[i].stop - q_in.layout[i].start for i in range(q_in.shape[0])]
                q = q_in.feats
                N = L = None
            else:
                s = None
                N, L, H, C = q_in.shape
                q_seqlen = [L] * N
                q = q_in.reshape(N * L, H, C)
            if isinstance(kv_in, VarLenTensor):
                kv_seqlen = [kv_in.layout[i].stop - kv_in.layout[i].start for i in range(kv_in.shape[0])]
                kv_f = kv_in.feats
            else:
                Nb, Lb, _, Hb, Cb = kv_in.shape
                kv_seqlen = [Lb] * Nb
                kv_f = kv_in.reshape(Nb * Lb, 2, Hb, Cb)
            k, v = kv_f.unbind(dim=1)
        elif nargs == 3:
            q_in = args[0] if len(args) > 0 else kwargs["q"]
            k_in = args[1] if len(args) > 1 else kwargs["k"]
            v_in = args[2] if len(args) > 2 else kwargs["v"]
            if isinstance(q_in, VarLenTensor):
                s = q_in
                q_seqlen = [q_in.layout[i].stop - q_in.layout[i].start for i in range(q_in.shape[0])]
                q = q_in.feats
                N = L = None
            else:
                s = None
                N, L, H, CI = q_in.shape
                q_seqlen = [L] * N
                q = q_in.reshape(N * L, H, CI)
            if isinstance(k_in, VarLenTensor):
                kv_seqlen = [k_in.layout[i].stop - k_in.layout[i].start for i in range(k_in.shape[0])]
                k, v = k_in.feats, v_in.feats
            else:
                Nb, Lb, Hb, CI = k_in.shape
                CO = v_in.shape[-1]
                kv_seqlen = [Lb] * Nb
                k = k_in.reshape(Nb * Lb, Hb, CI)
                v = v_in.reshape(Nb * Lb, Hb, CO)
        else:
            return orig_full(*args, **kwargs)
        out = _varlen_sdpa(q, k, v, q_seqlen, kv_seqlen)
        return s.replace(out) if s is not None else out.reshape(N, L, out.shape[-2], -1)

    def _patched_win_self(qkv, window_size, shift_window=(0, 0, 0)):
        if sp_cfg.ATTN not in ("sdpa", "naive"):
            return orig_win_self(qkv, window_size, shift_window=shift_window)
        cname = f"windowed_attention_{window_size}_{shift_window}"
        cache = qkv.get_spatial_cache(cname)
        if cache is None:
            cache = win_mod.calc_window_partition(qkv, window_size, shift_window)
            qkv.register_spatial_cache(cname, cache)
        fwd, bwd, seq_lens, _ = cache
        q, k, v = qkv.feats[fwd].unbind(dim=1)
        lens = seq_lens.tolist() if hasattr(seq_lens, "tolist") else list(seq_lens)
        return qkv.replace(_varlen_sdpa(q, k, v, lens, lens)[bwd])

    def _patched_win_cross(q, kv, q_window_size, kv_window_size,
                           q_shift_window=(0, 0, 0), kv_shift_window=(0, 0, 0)):
        if sp_cfg.ATTN not in ("sdpa", "naive"):
            return orig_win_cross(q, kv, q_window_size, kv_window_size,
                                  q_shift_window=q_shift_window, kv_shift_window=kv_shift_window)
        q_name = f"windowed_attention_{q_window_size}_{q_shift_window}"
        q_cache = q.get_spatial_cache(q_name) or win_mod.calc_window_partition(q, q_window_size, q_shift_window)
        q.register_spatial_cache(q_name, q_cache)
        kv_name = f"windowed_attention_{kv_window_size}_{kv_shift_window}"
        kv_cache = kv.get_spatial_cache(kv_name) or win_mod.calc_window_partition(kv, kv_window_size, kv_shift_window)
        kv.register_spatial_cache(kv_name, kv_cache)
        q_fwd, q_bwd, q_lens_t, _ = q_cache
        kv_fwd, _, kv_lens_t, _ = kv_cache
        kf, vf = kv.feats[kv_fwd].unbind(dim=1)
        q_lens = q_lens_t.tolist() if hasattr(q_lens_t, "tolist") else list(q_lens_t)
        kv_lens = kv_lens_t.tolist() if hasattr(kv_lens_t, "tolist") else list(kv_lens_t)
        return q.replace(_varlen_sdpa(q.feats[q_fwd], kf, vf, q_lens, kv_lens)[q_bwd])

    for mod in (full_mod, attn_modules, attn_pkg, sp_pkg):
        if hasattr(mod, "sparse_scaled_dot_product_attention"):
            setattr(mod, "sparse_scaled_dot_product_attention", _patched_full_sdpa)
    for mod in (win_mod, attn_modules, attn_pkg, sp_pkg):
        if hasattr(mod, "sparse_windowed_scaled_dot_product_self_attention"):
            setattr(mod, "sparse_windowed_scaled_dot_product_self_attention", _patched_win_self)
        if hasattr(mod, "sparse_windowed_scaled_dot_product_cross_attention"):
            setattr(mod, "sparse_windowed_scaled_dot_product_cross_attention", _patched_win_cross)

    def _patched_preprocess_image(self, input_img):
        has_alpha = input_img.mode == "RGBA" and not np.all(np.asarray(input_img)[:, :, 3] == 255)
        if has_alpha:
            rgba = input_img
        else:
            work = input_img
            scale = min(1.0, 1024.0 / float(max(work.size)))
            if scale < 1.0:
                work = work.resize((int(work.width * scale), int(work.height * scale)), Image.Resampling.LANCZOS)
            work = work.convert("RGB")
            if self.low_vram:
                self.rembg_model.to(self.device)
            rgba = self.rembg_model(work)
            if self.low_vram:
                self.rembg_model.cpu()
                _free_mps_memory()
        return clean_reference_for_trellis(rgba)

    def _patched_sample_shape_slat_cascade(
        self, lr_cond, cond, flow_model_lr, flow_model,
        lr_resolution, resolution, coords, sampler_params={}, max_num_tokens=49152,
    ):
        noise = SparseTensor(feats=torch.randn(coords.shape[0], flow_model_lr.in_channels, device=self.device), coords=coords)
        sp_params = {**self.shape_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model_lr.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model_lr, noise, **lr_cond, **sp_params, verbose=True, tqdm_desc="Sampling shape SLat (LR)"
        ).samples
        del noise
        if self.low_vram:
            flow_model_lr.cpu()
            _free_mps_memory()
        std = torch.tensor(self.shape_slat_normalization["std"], device=slat.device)[None]
        mean = torch.tensor(self.shape_slat_normalization["mean"], device=slat.device)[None]
        slat = slat * std + mean

        if self.low_vram:
            self.models["shape_slat_decoder"].to(self.device)
            self.models["shape_slat_decoder"].low_vram = True
        hr_coords = self.models["shape_slat_decoder"].upsample(slat, upsample_times=4)
        del slat
        if self.low_vram:
            self.models["shape_slat_decoder"].cpu()
            self.models["shape_slat_decoder"].low_vram = False
        _free_mps_memory()

        token_budget = min(max_num_tokens, 26624) if getattr(getattr(self, "device", None), "type", None) == "mps" else max_num_tokens
        hr_resolution = resolution
        while True:
            quant_coords = torch.cat([
                hr_coords[:, :1],
                ((hr_coords[:, 1:] + 0.5) / lr_resolution * (hr_resolution // 16)).int(),
            ], dim=1)
            coords = quant_coords.unique(dim=0)
            del quant_coords
            if coords.shape[0] <= token_budget or hr_resolution <= 512:
                break
            hr_resolution -= 128
        del hr_coords
        _free_mps_memory()

        noise = SparseTensor(feats=torch.randn(coords.shape[0], flow_model.in_channels, device=self.device), coords=coords)
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.shape_slat_sampler.sample(
            flow_model, noise, **cond, **sp_params, verbose=True, tqdm_desc="Sampling shape SLat (HR)"
        ).samples
        del noise, coords
        if self.low_vram:
            flow_model.cpu()
        _free_mps_memory()
        std = torch.tensor(self.shape_slat_normalization["std"], device=slat.device)[None]
        mean = torch.tensor(self.shape_slat_normalization["mean"], device=slat.device)[None]
        return slat * std + mean, hr_resolution

    def _wrap_stage_cleanup(fn):
        def _wrapped(self, *a, **kw):
            out = fn(self, *a, **kw)
            if getattr(getattr(self, "device", None), "type", None) == "mps":
                _free_mps_memory()
            return out
        return _wrapped

    if not getattr(Trellis2ImageTo3DPipeline, "_cobot_mps_patched", False) or force:
        if hasattr(Trellis2ImageTo3DPipeline, "preprocess_image"):
            Trellis2ImageTo3DPipeline.preprocess_image = _patched_preprocess_image
        if hasattr(Trellis2ImageTo3DPipeline, "sample_shape_slat_cascade"):
            Trellis2ImageTo3DPipeline.sample_shape_slat_cascade = _patched_sample_shape_slat_cascade
        for name in ("get_cond", "sample_sparse_structure", "sample_shape_slat",
                     "decode_shape_slat", "sample_tex_slat", "decode_tex_slat", "run"):
            if hasattr(Trellis2ImageTo3DPipeline, name):
                setattr(Trellis2ImageTo3DPipeline, name, _wrap_stage_cleanup(getattr(Trellis2ImageTo3DPipeline, name)))
        Trellis2ImageTo3DPipeline._cobot_mps_patched = True

    _MPS_PATCHES_INSTALLED = True
    return True


# --------------------------------------------------------- postprocess & GLB export

def sanitize_voxel_albedo(mesh_out) -> int:
    """Lift unphysical `[0, 0, 0]` void base_color voxels prior to GLB export."""
    import torch
    from scipy.spatial import cKDTree

    layout = getattr(mesh_out, "layout", None)
    attrs = getattr(mesh_out, "attrs", None)
    coords = getattr(mesh_out, "coords", None)
    if layout is None or "base_color" not in layout or attrs is None or len(attrs) == 0:
        return 0
    bc_sl = layout["base_color"]
    bc = attrs[:, bc_sl].detach().cpu().float().numpy()
    bc_max = bc.max(axis=1)
    void_mask = bc_max < 0.045
    soft_dark = (bc_max >= 0.045) & (bc_max < 0.065)
    if not bool(void_mask.any()) and not bool(soft_dark.any()):
        return 0

    bc_fixed = bc.copy()
    if bool(void_mask.any()):
        good_mask = bc_max >= 0.065
        if bool(good_mask.any()) and coords is not None and len(coords) == len(bc):
            c_np = coords.detach().cpu().float().numpy()
            pts = c_np[:, 1:4] if c_np.shape[1] >= 4 else c_np[:, :3]
            tree = cKDTree(pts[good_mask])
            k = min(12, int(good_mask.sum()))
            dists, nn_idx = tree.query(pts[void_mask], k=k)
            if k == 1:
                dists, nn_idx = dists[:, None], nn_idx[:, None]
            w = 1.0 / np.maximum(dists, 0.25)
            w /= w.sum(axis=1, keepdims=True)
            interp = (bc[good_mask][nn_idx] * w[..., None]).sum(axis=1)
            near_t = np.clip((4.0 - dists[:, 0]) / 2.5, 0.0, 1.0)[:, None]
            cap_hi = 0.20 + 0.14 * near_t
            blended = interp * near_t + np.minimum(interp, 0.20) * (1.0 - near_t)
            floor_grey = np.full_like(interp, 0.11) * (1.0 - 0.3 * near_t)
            bc_fixed[void_mask] = np.clip(np.maximum(blended, floor_grey), 0.075, cap_hi)
        else:
            bc_fixed[void_mask] = 0.09
    if bool(soft_dark.any()):
        target_mx = 0.060 + 0.25 * (bc_max[soft_dark] - 0.045)
        gain = target_mx / np.maximum(bc_max[soft_dark], 1e-6)
        bc_fixed[soft_dark] = np.clip(bc_fixed[soft_dark] * gain[:, None], 0.0, 1.0)
    new_attrs = attrs.clone()
    new_attrs[:, bc_sl] = torch.from_numpy(bc_fixed).to(device=attrs.device, dtype=attrs.dtype)
    mesh_out.attrs = new_attrs
    return int(void_mask.sum())


def remove_detached_parts(mesh_out) -> dict:
    """Prune small floating debris islands and matching voxels before GLB export."""
    import torch
    from scipy.spatial import cKDTree

    def _to_np(val):
        if hasattr(val, "detach"):
            val = val.detach()
        if hasattr(val, "cpu"):
            val = val.cpu()
        if hasattr(val, "numpy"):
            val = val.numpy()
        return np.asarray(val)

    new_v, new_f, removed_pts, report = prune_detached_islands(_to_np(mesh_out.vertices), _to_np(mesh_out.faces))
    if not report.get("removed_components"):
        return report
    mesh_out.vertices = torch.as_tensor(new_v, dtype=mesh_out.vertices.dtype, device=mesh_out.vertices.device)
    mesh_out.faces = torch.as_tensor(new_f, dtype=mesh_out.faces.dtype, device=mesh_out.faces.device)

    coords_np = mesh_out.coords.detach().cpu().numpy()
    origin = mesh_out.origin.detach().cpu().numpy() if hasattr(mesh_out.origin, "detach") else np.asarray(mesh_out.origin, dtype=np.float32)
    vs = float(mesh_out.voxel_size)
    spatial = coords_np[:, 1:4] if coords_np.ndim == 2 and coords_np.shape[1] >= 4 else coords_np[:, :3]
    voxel_xyz = origin + (spatial.astype(np.float32) + 0.5) * vs
    drop = cKDTree(removed_pts).query(voxel_xyz, k=1)[0] <= 3.0 * vs
    report["removed_voxels"] = int(drop.sum())
    if bool(drop.any()):
        keep_mask = torch.from_numpy(~drop)
        mesh_out.coords = mesh_out.coords[keep_mask.to(mesh_out.coords.device)]
        mesh_out.attrs = mesh_out.attrs[keep_mask.to(mesh_out.attrs.device)]
    return report


def _adjust_remesh_dc_kwargs(kw: dict, max_res: int = 384) -> dict:
    """Cap narrow-band DC resolution while scaling the grid so [-0.5, 0.5]^3 never clips."""
    out = dict(kw)
    if "resolution" in out and int(out["resolution"]) > max_res:
        orig_res = float(out["resolution"])
        band = float(out.get("band", 1.0))
        out["resolution"] = int(max_res)
        if "scale" in out:
            base_scale = float(out["scale"]) * orig_res / (orig_res + 3.0 * band)
            out["scale"] = (float(max_res) + 4.0 * band) / float(max_res) * base_scale
    return out


def _make_hole_safe_grid_sampler(orig_gs3d, has_flex: bool):
    import torch
    import torch.nn.functional as F_gs
    from scipy.spatial import cKDTree

    tree_cache: dict[int, tuple] = {}

    def _fill_unoccupied(out, occ, feats, coords, grid):
        for b in range(out.shape[0]):
            empty = occ[b] <= 1e-5
            if not bool(empty.any()):
                continue
            if b not in tree_cache:
                sel = coords[:, 0] == b
                pts = coords[sel, 1:4].detach().cpu().numpy().astype(np.float32) + 0.5
                f_np = feats[sel].detach().cpu().numpy().astype(np.float32)
                tree_cache[b] = (cKDTree(pts) if len(pts) else None, f_np)
            tree, f_np = tree_cache[b]
            if tree is None or not len(f_np):
                continue
            q_pts = grid[b, empty].detach().cpu().numpy().astype(np.float32)
            k = min(8, len(f_np))
            dists, nn_idx = tree.query(q_pts, k=k)
            if k == 1:
                dists, nn_idx = dists[:, None], nn_idx[:, None]
            w = 1.0 / np.maximum(dists, 1e-3)
            w /= w.sum(axis=1, keepdims=True)
            filled = (f_np[nn_idx] * w[..., None]).sum(axis=1)
            out[b, empty] = torch.from_numpy(filled).to(device=out.device, dtype=out.dtype)
        return out

    def _gs3d_safe(feats, coords, shape, grid, mode="trilinear"):
        B, C = int(shape[0]), int(shape[1])
        feats_occ = torch.cat([feats, torch.ones((feats.shape[0], 1), dtype=feats.dtype, device=feats.device)], dim=1)
        shape_occ = torch.Size([B, C + 1, *shape[2:]])
        if has_flex:
            sampled = orig_gs3d(feats_occ, coords, shape_occ, grid, mode=mode)
            return _fill_unoccupied(sampled[..., :C].clone(), sampled[..., C], feats, coords, grid)

        D, H, W = int(shape[2]), int(shape[3]), int(shape[4])
        dense_vol = torch.zeros(B, C + 1, D, H, W, dtype=feats.dtype, device=feats.device)
        dense_vol[coords[:, 0].long(), :, coords[:, 1].long(), coords[:, 2].long(), coords[:, 3].long()] = feats_occ
        g = grid - 0.5
        grid_norm = torch.stack([
            g[..., 2] / max(W - 1, 1) * 2 - 1,
            g[..., 1] / max(H - 1, 1) * 2 - 1,
            g[..., 0] / max(D - 1, 1) * 2 - 1,
        ], dim=-1).reshape(B, 1, 1, -1, 3)
        sampled = F_gs.grid_sample(dense_vol, grid_norm, mode="bilinear", align_corners=True, padding_mode="border")
        sampled = sampled.reshape(B, C + 1, grid.shape[1]).permute(0, 2, 1)
        occ = sampled[..., C]
        nz = occ > 1e-5
        out = torch.zeros((B, grid.shape[1], C), dtype=feats.dtype, device=feats.device)
        if bool(nz.any()):
            out[nz] = sampled[..., :C][nz] / occ[nz].unsqueeze(-1)
        return _fill_unoccupied(out, occ, feats, coords, grid)

    return _gs3d_safe


def _export_glb_kdtree_fallback(verts, faces, mesh_out, glb_path, texture_size: int, target_faces: int) -> str:
    import cv2
    import trimesh
    from PIL import Image
    from scipy.spatial import cKDTree
    from backends.texture_baker import _rasterize_uv_triangles, uv_unwrap

    target_faces = min(target_faces, len(faces))
    bake_v, bake_f = verts, faces
    if len(faces) > target_faces:
        import fast_simplification
        bake_v, bake_f = fast_simplification.simplify(verts, faces, 1.0 - (target_faces / len(faces)))
    new_verts, new_faces, uvs, _ = uv_unwrap(bake_v, bake_f)
    positions, mask = _rasterize_uv_triangles(new_verts, new_faces, uvs, texture_size)

    coords_np = mesh_out.coords.cpu().float().numpy()
    attrs_np = mesh_out.attrs.cpu().float().numpy()
    origin_np = mesh_out.origin.cpu().float().numpy() if hasattr(mesh_out.origin, "cpu") else np.asarray(mesh_out.origin, dtype=np.float32)
    vs = float(mesh_out.voxel_size)
    voxel_world = coords_np * vs + origin_np + vs * 0.5
    tree = cKDTree(voxel_world)
    k = min(8, len(voxel_world))
    dists, indices = tree.query(positions[mask], k=k, workers=-1)
    if k == 1:
        dists, indices = dists[:, None], indices[:, None]
    weights = 1.0 / (dists + vs * 0.1)
    weights_masked = np.where(dists > vs * 2.5, 0.0, weights)
    use_w = np.where(weights_masked.sum(axis=1, keepdims=True) > 0, weights_masked, weights)
    use_w /= np.maximum(use_w.sum(axis=1, keepdims=True), 1e-10)
    sampled = (attrs_np[indices] * use_w[..., None]).sum(axis=1)

    layout = mesh_out.layout
    full = np.zeros((texture_size, texture_size, attrs_np.shape[1]), dtype=np.float32)
    full[mask] = sampled
    mask_inv = (~mask).astype(np.uint8)
    base_color = cv2.inpaint(np.clip(full[..., layout["base_color"]] * 255.0, 0, 255).astype(np.uint8), mask_inv, 3, cv2.INPAINT_TELEA)
    metallic = cv2.inpaint(np.clip(full[..., layout["metallic"]] * 255.0, 0, 255).astype(np.uint8), mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    roughness = cv2.inpaint(np.clip(full[..., layout["roughness"]] * 255.0, 0, 255).astype(np.uint8), mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
    alpha = (
        cv2.inpaint(np.clip(full[..., layout["alpha"]] * 255.0, 0, 255).astype(np.uint8), mask_inv, 1, cv2.INPAINT_TELEA)[..., None]
        if "alpha" in layout else np.full((texture_size, texture_size, 1), 255, dtype=np.uint8)
    )
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1.0, roughnessFactor=1.0, alphaMode="OPAQUE", doubleSided=True,
    )
    uvs_gltf = np.column_stack([uvs[:, 0], 1.0 - uvs[:, 1]])
    trimesh.Trimesh(
        vertices=gltf_vertices(new_verts), faces=new_faces, process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_gltf, material=material),
    ).export(str(glb_path), file_type="glb")
    return "kdtree"


def export_glb(mesh_out, glb_path: str | Path, texture_size: int = 2048, target_faces: int = 100_000) -> str:
    """Bake PBR textures and export watertight glTF 2.0 Binary (GLB)."""
    use_metal = False
    pp_mod = orig_gs3d = orig_dc = orig_uv = mesh_backend_cls = None
    try:
        import o_voxel.postprocess as pp_mod
        use_metal = getattr(pp_mod, "_BACKEND", None) == "metal" and getattr(pp_mod, "_HAS_DR", False)
        if use_metal:
            orig_gs3d = pp_mod._grid_sample_3d
            pp_mod._grid_sample_3d = _make_hole_safe_grid_sampler(orig_gs3d, bool(getattr(pp_mod, "_HAS_FLEX_GEMM", False)))
            orig_dc = getattr(pp_mod, "_remesh_narrow_band_dc", None)
            if orig_dc is not None:
                def _capped_dc(*a, **kw):
                    kw = _adjust_remesh_dc_kwargs(kw, max_res=384)
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message=".*torch.cross.*")
                        return orig_dc(*a, **kw)
                pp_mod._remesh_narrow_band_dc = _capped_dc
            mesh_backend_cls = getattr(pp_mod, "_MeshBackend", None)
            if mesh_backend_cls is not None and hasattr(mesh_backend_cls, "uv_unwrap"):
                orig_uv = mesh_backend_cls.uv_unwrap
                def _clean_uv(self, *a, **kw):
                    self.remove_duplicate_faces()
                    if hasattr(self, "remove_degenerate_faces"):
                        self.remove_degenerate_faces()
                    self.repair_non_manifold_edges()
                    self.remove_small_connected_components(2e-4)
                    self.fill_holes(max_hole_perimeter=0.50)
                    self.unify_face_orientations()
                    return orig_uv(self, *a, **kw)
                mesh_backend_cls.uv_unwrap = _clean_uv
    except (ImportError, AttributeError):
        use_metal = False

    verts = mesh_out.vertices.cpu().numpy()
    faces = mesh_out.faces.cpu().numpy()
    if use_metal:
        try:
            import o_voxel
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh_out.vertices.cpu().float(), faces=mesh_out.faces.cpu(),
                attr_volume=mesh_out.attrs.cpu(), coords=mesh_out.coords.cpu(),
                attr_layout=mesh_out.layout, voxel_size=mesh_out.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=min(target_faces, len(faces)),
                texture_size=texture_size, remesh=(orig_dc is not None),
                remesh_band=1.0, remesh_project=0.5,
            )
            glb.export(str(glb_path), file_type="glb")
            return "metal"
        except RuntimeError as exc:
            print(f"Metal bake failed ({exc}); falling back to KDTree baker")
        finally:
            if pp_mod is not None and orig_gs3d is not None:
                pp_mod._grid_sample_3d = orig_gs3d
            if pp_mod is not None and orig_dc is not None:
                pp_mod._remesh_narrow_band_dc = orig_dc
            if mesh_backend_cls is not None and orig_uv is not None:
                mesh_backend_cls.uv_unwrap = orig_uv
            _free_mps_memory()

    return _export_glb_kdtree_fallback(verts, faces, mesh_out, glb_path, texture_size, target_faces)

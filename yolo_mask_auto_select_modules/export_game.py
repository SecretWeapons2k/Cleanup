"""Exporter / loader for the game's two-file image format: <stem>.bmp + <stem>.alp.

Format facts (measured, see ~/cleanup_compare/SURVEY_NOTES_FORMAT.md):
  * BMP: 24-bit BI_RGB, no alpha, rows may be stored bottom-up.
  * ALP: raw 8-bit alpha plane, row-major, no header; len == width * height
    (verified for all 1860 .alp files on disk). No .alp -> image is fully opaque.

Pillow + numpy only. No repository imports. Exact integer operations only
(no float rounding of RGB). Deterministic.

Public API:
  load_pair(bmp_path, alp_path=None) -> RGBA uint8 ndarray (h, w, 4)
  classify_alpha0(rgba) -> dict        # convention of RGB under alpha == 0
  export_pair(rgba, out_dir, stem, rgb_under_alpha0="mimic_source",
              source_rgba=None, emit_alpha="auto", source_has_alp=None) -> dict

RGB-under-alpha-0 policies (pixels with 0 < alpha < 255 are NEVER touched):
  keep          : RGB unchanged.
  black         : every alpha == 0 pixel becomes (0, 0, 0).
  bleed         : alpha == 0 pixel takes the colour of the nearest alpha > 0
                  pixel (Chebyshev distance <= 8 px), black beyond.
  hybrid        : where source_rgba has alpha == 0 keep the source RGB;
                  where our result has alpha == 0 but the source had
                  alpha > 0, black. (requires source_rgba)
  mimic_source  : classify source_rgba with classify_alpha0;
                  BLACK -> black, BLEED -> bleed, OTHER/NONE -> hybrid.
                  (requires source_rgba)

Note on distance metric: classify_alpha0 and the bleed policy use Chebyshev
(8-neighbourhood) distance <= 8, matching the prototype
survey/format/export_game_format.py. The Task-1 survey used exact Euclidean;
the two agree except for diagonal corner pixels at distance 8..11.
"""
from __future__ import annotations

import os
import struct

import numpy as np
from PIL import Image

POLICIES = ("keep", "black", "bleed", "hybrid", "mimic_source")
MAX_BLEED_DIST = 8
ALPHA0_RADIUS = 8


# ------------------------------------------------------------------ loading
def _bmp_fields(head: bytes) -> dict:
    """Parse the shared BMP header fields from the first 34 bytes."""
    return {
        "offset": struct.unpack("<I", head[10:14])[0],
        "hsize": struct.unpack("<I", head[14:18])[0],
        "width": struct.unpack("<i", head[18:22])[0],
        "height": struct.unpack("<i", head[22:26])[0],
        "planes": struct.unpack("<H", head[26:28])[0],
        "bpp": struct.unpack("<H", head[28:30])[0],
        "compression": struct.unpack("<I", head[30:34])[0],
    }


def _read_bmp_rgb(path: str) -> np.ndarray:
    """24-bit BI_RGB BMP -> (h, w, 3) uint8 RGB (top-down)."""
    with open(path, "rb") as fh:
        d = fh.read()
    if d[:2] != b"BM":
        raise ValueError("%s is not a BMP" % path)
    f = _bmp_fields(d[:34])
    w, h = f["width"], f["height"]
    if f["bpp"] != 24 or f["compression"] != 0:
        raise ValueError("unsupported BMP (%s bpp=%d comp=%d planes=%d hsize=%d)"
                         % (path, f["bpp"], f["compression"], f["planes"], f["hsize"]))
    stride = ((w * 3 + 3) // 4) * 4
    raw = np.frombuffer(d[f["offset"]:f["offset"] + stride * abs(h)], dtype=np.uint8)
    rgb = raw.reshape(abs(h), stride)[:, :w * 3].reshape(abs(h), w, 3)[:, :, ::-1].copy()  # BGR -> RGB
    # BMP spec: positive height => rows stored bottom-up; negative => top-down.
    # (Verified: flipped read of m005_013.bmp matches mit_kanji PNG, max diff 0.
    #  NOTE: the prototype export_game_format.py has this flip BACKWARDS.)
    # rgb is already a fresh array, so the reversed view needs no extra copy.
    return rgb[::-1] if h > 0 else rgb


def load_pair(bmp_path: str, alp_path: str | None = None) -> np.ndarray:
    """Rebuild RGBA from a BMP + raw alpha plane.

    Size comes from the BMP. If alp_path is not None the file must exist and
    contain exactly w*h bytes, else ValueError("size mismatch: ...").
    No alpha plane -> alpha 255 everywhere.
    """
    rgb = _read_bmp_rgb(bmp_path)
    h, w = rgb.shape[:2]
    if alp_path is None:
        alpha = np.full((h, w), 255, np.uint8)
    else:
        plane = np.fromfile(alp_path, dtype=np.uint8)
        if plane.size != w * h:
            raise ValueError("size mismatch: %s has %d bytes, %s is %dx%d -> expected %d bytes"
                             % (alp_path, plane.size, bmp_path, w, h, w * h))
        alpha = plane.reshape(h, w)
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = alpha
    return rgba


# ------------------------------------------------------- nearest-opaque helper
def _nearest_opaque(rgb: np.ndarray, visible: np.ndarray, max_dist: int = MAX_BLEED_DIST):
    """For every pixel: distance to the nearest visible (alpha > 0) pixel and
    its RGB colour, within Chebyshev distance max_dist. BFS by dilation layers;
    ties resolved by scan order. Returns (dist int32 (h,w), colour int32 (h,w,3))."""
    h, w = visible.shape
    INF = np.iinfo(np.int32).max
    col = np.where(visible[:, :, None], rgb.astype(np.int32), 0)
    dist = np.where(visible, 0, INF)
    for _ in range(max_dist):
        best_d = dist
        best_c = col
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                pd = np.pad(dist, 1, constant_values=INF)
                pc = np.pad(col, ((1, 1), (1, 1), (0, 0)), constant_values=0)
                nd = pd[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
                nc = pc[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
                better = nd < best_d
                best_d = np.where(better, nd, best_d)
                best_c = np.where(better[:, :, None], nc, best_c)
        changed = bool((best_d != dist).any())
        dist, col = best_d, best_c
        if not changed:
            break
    return dist, col


def _apply_bleed(rgb: np.ndarray, visible: np.ndarray, max_dist: int = MAX_BLEED_DIST) -> np.ndarray:
    """alpha==0 pixels take the nearest visible colour (Chebyshev <= max_dist), black beyond."""
    dist, col = _nearest_opaque(rgb, visible, max_dist)
    out = rgb.copy()
    invisible = ~visible
    if invisible.any():
        near = dist[invisible] <= max_dist
        out[invisible] = np.where(near[:, None], col[invisible], 0)
    return out


# ------------------------------------------------------------- classification
def classify_alpha0(rgba: np.ndarray) -> dict:
    """Measure what convention an RGBA image uses under alpha == 0.

    black  = max(RGB) <= 2
    bleed  = within ALPHA0_RADIUS (8) px of an alpha>0 pixel AND mean |dRGB| <= 6
    Class: NONE (no alpha-0 pixel) > BLACK (black share >= 0.99)
           > BLEED (bleed share >= 0.90 among near pixels, black share < 0.99)
           > OTHER.
    Returns dict(class, count, black_share, bleed_share_near, other_share, far).
    """
    a = rgba[:, :, 3]
    inv = a == 0
    n0 = int(inv.sum())
    if n0 == 0:
        return {"class": "NONE", "count": 0, "black_share": 1.0,
                "bleed_share_near": 1.0, "other_share": 0.0, "far": 0}
    r0 = rgba[inv, :3].astype(np.int16)
    black = r0.max(axis=1) <= 2
    black_share = float(black.mean())
    visible = a > 0
    if visible.any():
        dist, col = _nearest_opaque(rgba[:, :, :3], visible, ALPHA0_RADIUS)
        d0 = dist[inv]
        near = d0 <= ALPHA0_RADIUS
        mad = np.abs(r0 - col[inv]).mean(axis=1)
        bleed_near = near & (mad <= 6)
        bleed_share_near = float(bleed_near.sum() / near.sum()) if near.any() else 1.0
        far = int((~near).sum())
    else:
        bleed_near = np.zeros(n0, bool)
        bleed_share_near = 1.0 if black_share >= 0.99 else 0.0
        far = n0
    if black_share >= 0.99:
        cls = "BLACK"
    elif bleed_share_near >= 0.90 and black_share < 0.99:
        cls = "BLEED"
    else:
        cls = "OTHER"
    other_share = float((~black & ~bleed_near).sum() / n0)
    return {"class": cls, "count": n0, "black_share": black_share,
            "bleed_share_near": bleed_share_near, "other_share": other_share,
            "far": far}


# ------------------------------------------------------------------ exporting
def _resolve_policy(rgb_under_alpha0: str, source_rgba) -> str:
    if rgb_under_alpha0 not in POLICIES:
        raise ValueError("rgb_under_alpha0 must be one of %s" % (POLICIES,))
    if rgb_under_alpha0 == "mimic_source":
        if source_rgba is None:
            raise ValueError("mimic_source requires source_rgba")
        cls = classify_alpha0(source_rgba)["class"]
        return {"BLACK": "black", "BLEED": "bleed"}.get(cls, "hybrid")
    return rgb_under_alpha0


def _apply_policy(rgb: np.ndarray, alpha: np.ndarray, policy: str, source_rgba) -> np.ndarray:
    invisible = alpha == 0
    if not invisible.any():
        return rgb.copy()
    if policy == "keep":
        return rgb.copy()
    if policy == "black":
        out = rgb.copy()
        out[invisible] = 0
        return out
    if policy == "bleed":
        return _apply_bleed(rgb, alpha > 0)
    if policy == "hybrid":
        if source_rgba is None:
            raise ValueError("hybrid requires source_rgba")
        if source_rgba.shape[:2] != rgb.shape[:2]:
            raise ValueError("source_rgba shape %s != rgba shape %s"
                             % (source_rgba.shape, rgb.shape))
        src_inv = source_rgba[:, :, 3] == 0
        out = rgb.copy()
        keep_from_source = invisible & src_inv
        out[keep_from_source] = source_rgba[keep_from_source][:, :3]
        out[invisible & ~src_inv] = 0
        return out
    raise ValueError("unknown policy %r" % policy)  # pragma: no cover


def _verify_bmp(path: str, w: int, h: int) -> dict:
    with open(path, "rb") as fh:
        head = fh.read(34)
    if head[:2] != b"BM":
        raise ValueError("%s: not a BMP after save" % path)
    f = _bmp_fields(head)
    bw, bh = f["width"], f["height"]
    bpp, comp = f["bpp"], f["compression"]
    if bpp != 24 or comp != 0 or bw != w or abs(bh) != h:
        raise ValueError("%s: header check failed bpp=%d comp=%d %dx%d (want 24/0 %dx%d)"
                         % (path, bpp, comp, bw, bh, w, h))
    return {"bmp_bpp": bpp, "bmp_compression": comp, "bmp_width": bw, "bmp_height": bh}


def export_pair(rgba: np.ndarray, out_dir: str, stem: str,
                rgb_under_alpha0: str = "mimic_source",
                source_rgba=None, emit_alpha: str = "auto",
                source_has_alp: bool | None = None) -> dict:
    """Write <out_dir>/<stem>.bmp (24 bpp BI_RGB) and <out_dir>/<stem>.alp.

    emit_alpha:
      "auto" (default) - write .alp unless the result is opaque (alpha == 255
                         everywhere) AND the source had no .alp; if the result
                         has any alpha < 255 where the source had no .alp,
                         write it and set alpha_added=True.
      True / False     - force write / never write.
    source_has_alp: whether the source image had an .alp. None -> inferred:
      True iff source_rgba is not None and has at least one alpha < 255.
    Returns a record dict (paths, sizes, policy applied, counts, alpha_added).
    """
    rgba = np.asarray(rgba)
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("rgba must be an (h, w, 4) uint8 array")
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    rgb = rgba[:, :, :3]

    policy = _resolve_policy(rgb_under_alpha0, source_rgba)
    out_rgb = _apply_policy(rgb, alpha, policy, source_rgba)

    os.makedirs(out_dir, exist_ok=True)
    bmp_path = os.path.join(out_dir, stem + ".bmp")
    Image.fromarray(out_rgb, "RGB").save(bmp_path, format="BMP")
    header = _verify_bmp(bmp_path, w, h)

    # ---- alpha plane emission
    if source_has_alp is None:
        source_has_alp = bool(source_rgba is not None and (source_rgba[:, :, 3] < 255).any())
    result_has_transparency = bool((alpha < 255).any())
    alpha_added = False
    if emit_alpha is True:
        write_alp = True
    elif emit_alpha is False:
        write_alp = False
    elif emit_alpha == "auto":
        write_alp = result_has_transparency or source_has_alp
        alpha_added = result_has_transparency and not source_has_alp
    else:
        raise ValueError("emit_alpha must be 'auto', True or False")

    alp_path = None
    if write_alp:
        alp_path = os.path.join(out_dir, stem + ".alp")
        with open(alp_path, "wb") as fh:
            fh.write(alpha.tobytes(order="C"))

    invisible = alpha == 0
    partial = (alpha > 0) & (alpha < 255)
    changed = int((out_rgb[invisible] != rgb[invisible]).any(axis=1).sum()) if invisible.any() else 0
    return {
        "stem": stem,
        "bmp": bmp_path,
        "alp": alp_path,
        "width": w,
        "height": h,
        "policy_requested": rgb_under_alpha0,
        "policy_applied": policy,
        "alpha_added": alpha_added,
        "source_has_alp": source_has_alp,
        "bmp_bytes": os.path.getsize(bmp_path),
        "alp_bytes": os.path.getsize(alp_path) if alp_path else 0,
        "expected_alp_bytes": w * h,
        "n_alpha0": int(invisible.sum()),
        "n_partial": int(partial.sum()),
        "n_rgb_changed_under_alpha0": changed,
        **header,
    }

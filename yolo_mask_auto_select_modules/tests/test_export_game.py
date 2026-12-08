"""Tests for yolo_mask_auto_select_modules/export_game.py (game .bmp + .alp format).

Synthetic small arrays only - no real frames, no game data, no run folders touched.

Run: PYTHONPATH=yolo_mask_auto_select_modules/tests uv run --with pytest python -m pytest
     yolo_mask_auto_select_modules/tests/test_export_game.py -q
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

try:
    from yolo_mask_auto_select_modules import export_game as EG
except ImportError:                                    # tests run with the module dir on sys.path
    import export_game as EG


def _bmp_header(path: str) -> dict:
    with open(path, "rb") as fh:
        head = fh.read(34)
    return {
        "magic": head[:2],
        "width": struct.unpack("<i", head[18:22])[0],
        "height": struct.unpack("<i", head[22:26])[0],
        "bpp": struct.unpack("<H", head[28:30])[0],
        "comp": struct.unpack("<I", head[30:34])[0],
    }


def _make_rgba(h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rgba = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = rng.choice([0, 0, 255, 128], size=(h, w)).astype(np.uint8)
    return rgba


# ---------------------------------------------------------------- (a) round trip
def test_roundtrip_exact(tmp_path):
    rgba = _make_rgba(37, 53)
    rec = EG.export_pair(rgba, str(tmp_path), "rt", rgb_under_alpha0="keep")
    back = EG.load_pair(rec["bmp"], rec["alp"])
    assert back.shape == rgba.shape
    # alpha plane byte-identical everywhere
    assert np.array_equal(back[:, :, 3], rgba[:, :, 3])
    # RGB exact wherever alpha > 0 (BMP is lossless)
    vis = rgba[:, :, 3] > 0
    assert np.array_equal(back[vis, :3], rgba[vis, :3])
    assert rec["bmp_bytes"] > 0 and rec["alp_bytes"] == rec["width"] * rec["height"]


def test_load_pair_no_alp_is_opaque(tmp_path):
    rgba = _make_rgba(9, 11)
    rec = EG.export_pair(rgba, str(tmp_path), "noalp", rgb_under_alpha0="keep", emit_alpha=False)
    assert rec["alp"] is None
    back = EG.load_pair(rec["bmp"])
    assert np.array_equal(back[:, :, 3], np.full((9, 11), 255, np.uint8))
    assert np.array_equal(back[:, :, :3], rgba[:, :, :3])


# ---------------------------------------------------------------- (b) policies
def test_policy_black(tmp_path):
    rgba = np.zeros((4, 6, 4), np.uint8)
    rgba[..., :3] = [77, 88, 99]
    rgba[:, :, 3] = 255
    rgba[0:2, :, 3] = 0          # transparent band -> must become black
    rgba[2, :, 3] = 100          # partial alpha -> untouched
    rec = EG.export_pair(rgba, str(tmp_path), "blk", rgb_under_alpha0="black")
    back = EG.load_pair(rec["bmp"], rec["alp"])
    assert np.all(back[0:2, :, :3] == 0)
    assert np.array_equal(back[2, :, :3], rgba[2, :, :3])   # partial untouched
    assert np.array_equal(back[:, :, 3], rgba[:, :, 3])


def test_policy_bleed_nearest_and_beyond(tmp_path):
    # 19x1 strip: opaque col 0 colour A, opaque col 18 colour B, cols 1..17 transparent
    rgba = np.zeros((1, 19, 4), np.uint8)
    rgba[:, :, 3] = 0
    rgba[0, 0] = [200, 10, 10, 255]
    rgba[0, 18] = [10, 200, 10, 255]
    rec = EG.export_pair(rgba, str(tmp_path), "ble", rgb_under_alpha0="bleed")
    back = EG.load_pair(rec["bmp"], rec["alp"])
    assert tuple(back[0, 4, :3]) == (200, 10, 10)      # nearest is col 0 (dist 4)
    assert tuple(back[0, 14, :3]) == (10, 200, 10)     # nearest is col 18 (dist 4)
    assert tuple(back[0, 8, :3]) == (200, 10, 10)      # dist 8 -> filled
    assert tuple(back[0, 9, :3]) == (0, 0, 0)          # dist 9 to both -> black beyond 8
    assert np.array_equal(back[:, :, 3], rgba[:, :, 3])


def test_policy_hybrid(tmp_path):
    # source: rows 0-1 opaque (50,60,70), rows 2-3 transparent with colour (9,9,200)
    source = np.zeros((4, 4, 4), np.uint8)
    source[:, :, :3] = [50, 60, 70]
    source[:, :, 3] = 255
    source[2:4, :, 3] = 0
    source[2:4, :, :3] = [9, 9, 200]
    # result: rows 0-1 transparent (source was opaque), row 2 opaque partial,
    # row 3 transparent (source transparent)
    result = np.zeros((4, 4, 4), np.uint8)
    result[:, :, :3] = [1, 2, 3]
    result[:, :, 3] = 255
    result[0:2, :, 3] = 0
    result[2, :, 3] = 100
    result[3, :, 3] = 0
    rec = EG.export_pair(result, str(tmp_path), "hyb", rgb_under_alpha0="hybrid", source_rgba=source)
    back = EG.load_pair(rec["bmp"], rec["alp"])
    assert rec["policy_applied"] == "hybrid"
    assert np.all(back[0:2, :, :3] == 0)                      # source opaque -> black
    assert np.all(back[3, :, :3] == [9, 9, 200])              # source transparent -> source colour
    assert np.array_equal(back[2, :, :3], result[2, :, :3])   # partial untouched
    with pytest.raises(ValueError):
        EG.export_pair(result, str(tmp_path), "hyb2", rgb_under_alpha0="hybrid")  # no source


def _strip_source(opaque_colour, inv_colour):
    """8x1 source: col 0 opaque, cols 1..7 alpha-0 with inv_colour."""
    s = np.zeros((1, 8, 4), np.uint8)
    s[:, :, :3] = inv_colour
    s[:, :, 3] = 0
    s[0, 0] = [*opaque_colour, 255]
    return s


def test_classify_alpha0_classes():
    black_src = _strip_source((100, 100, 100), (0, 0, 0))
    assert EG.classify_alpha0(black_src)["class"] == "BLACK"
    bleed_src = _strip_source((100, 100, 100), (100, 100, 100))   # copy of nearest opaque
    assert EG.classify_alpha0(bleed_src)["class"] == "BLEED"
    other_src = _strip_source((10, 10, 10), (200, 0, 0))          # artwork colour kept
    assert EG.classify_alpha0(other_src)["class"] == "OTHER"
    opaque_src = np.zeros((1, 4, 4), np.uint8)
    opaque_src[:, :, 3] = 255
    assert EG.classify_alpha0(opaque_src)["class"] == "NONE"


def test_mimic_source_picks_by_class(tmp_path):
    result = np.zeros((1, 8, 4), np.uint8)
    result[:, :, :3] = [1, 2, 3]
    result[:, :, 3] = 0
    result[0, 0] = [250, 250, 250, 255]

    black_src = _strip_source((100, 100, 100), (0, 0, 0))
    rec = EG.export_pair(result, str(tmp_path), "m1", source_rgba=black_src)
    assert rec["policy_applied"] == "black"

    bleed_src = _strip_source((100, 100, 100), (100, 100, 100))
    rec = EG.export_pair(result, str(tmp_path), "m2", source_rgba=bleed_src)
    assert rec["policy_applied"] == "bleed"

    other_src = _strip_source((10, 10, 10), (200, 0, 0))
    rec = EG.export_pair(result, str(tmp_path), "m3", source_rgba=other_src)
    assert rec["policy_applied"] == "hybrid"

    opaque_src = np.zeros((1, 8, 4), np.uint8)
    opaque_src[:, :, 3] = 255
    rec = EG.export_pair(result, str(tmp_path), "m4", source_rgba=opaque_src)
    assert rec["policy_applied"] == "hybrid"

    with pytest.raises(ValueError):
        EG.export_pair(result, str(tmp_path), "m5")  # mimic_source without source


# ---------------------------------------------------------------- (c) size mismatch
def test_size_mismatch_raises(tmp_path):
    rgba = _make_rgba(5, 7)
    rec = EG.export_pair(rgba, str(tmp_path), "sm", rgb_under_alpha0="keep")
    short = rec["alp"] + ".short"
    with open(rec["alp"], "rb") as fh:
        data = fh.read()
    with open(short, "wb") as fh:
        fh.write(data[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        EG.load_pair(rec["bmp"], short)


# ---------------------------------------------------------------- (d) BMP header
def test_bmp_header_24bpp_no_compression(tmp_path):
    rgba = _make_rgba(23, 41)
    rec = EG.export_pair(rgba, str(tmp_path), "hdr", rgb_under_alpha0="keep")
    head = _bmp_header(rec["bmp"])
    assert head["magic"] == b"BM"
    assert head["bpp"] == 24
    assert head["comp"] == 0
    assert head["width"] == 41 and abs(head["height"]) == 23


# ---------------------------------------------------------------- (e) alpha_added
def test_alpha_added_when_source_had_no_alp(tmp_path):
    rgba = np.zeros((3, 3, 4), np.uint8)
    rgba[:, :, 3] = 255
    rgba[0, 0, 3] = 100                       # some transparency, source opaque
    rec = EG.export_pair(rgba, str(tmp_path), "aa", rgb_under_alpha0="keep",
                         source_rgba=None, source_has_alp=False)
    assert rec["alp"] is not None and rec["alpha_added"] is True
    assert rec["alp_bytes"] == 9


def test_no_alp_when_opaque_and_source_had_no_alp(tmp_path):
    rgba = np.zeros((3, 3, 4), np.uint8)
    rgba[:, :, 3] = 255
    rec = EG.export_pair(rgba, str(tmp_path), "na", rgb_under_alpha0="keep",
                         source_rgba=None, source_has_alp=False)
    assert rec["alp"] is None and rec["alpha_added"] is False


def test_source_has_alp_inference(tmp_path):
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[:, :, 3] = 255
    rgba[0, 0, 3] = 0
    opaque_source = np.full((2, 2, 4), 255, np.uint8)
    rec = EG.export_pair(rgba, str(tmp_path), "inf", rgb_under_alpha0="keep",
                         source_rgba=opaque_source)      # inferred: no alp
    assert rec["source_has_alp"] is False and rec["alpha_added"] is True

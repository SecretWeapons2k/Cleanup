"""Tests for the write-scope fix (CLEAR_TILE_COMP_BELOW_FOOTPRINT, ISLANDS_ONLY_IF_STAMPED; see stage2.py:77-83).

(a) a tile component that continues BELOW the footprint: the rows below the footprint bottom keep their original
    pixels while the component band above the footprint is cleared; (b) the flag True reproduces the old write
    bit-exactly; (c)/(d)/(e) the island removal runs only for images with >=1 stamped record (False = old behaviour).
Synthetic arrays only, no bank, no images. Run: python -m pytest test_write_scope.py
"""
import types

import numpy as np
import pytest
try:
    from PIL import Image
    from yolo_mask_auto_select_modules import siblings as S
    from yolo_mask_auto_select_modules import stage2 as G
except ImportError:                                          # run next to the file
    from PIL import Image
    import siblings as S
    import stage2 as G

H, W = 80, 120
TILE = (10, 10, 69, 69)                                     # inclusive tile rect
FOOT = (10, 20, 69, 39)                                     # donor footprint: rows 20..39 of the tile
LABEL = (10, 0, 69, 7)                                      # label band above the tile (separate component)
ISLAND = (90, 74, 93, 77)                                   # 4x4 = 16 px island outside the tile
RGB_BODY, RGB_DONOR, RGB_LABEL = (30, 30, 30), (1, 2, 3), (200, 0, 200)


def _sheet():
    """One opaque block filling the tile rect, a label band above it, a small island bottom-right, magenta elsewhere."""
    rgb = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    rgb[LABEL[1]:LABEL[3] + 1, LABEL[0]:LABEL[2] + 1] = RGB_LABEL
    alpha[LABEL[1]:LABEL[3] + 1, LABEL[0]:LABEL[2] + 1] = 120
    rgb[TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = RGB_BODY
    alpha[TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = 200
    rgb[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1] = RGB_BODY
    alpha[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1] = 200
    return rgb, alpha


def _patch() -> np.ndarray:
    p = np.zeros((FOOT[3] - FOOT[1] + 1, FOOT[2] - FOOT[0] + 1, 4), np.uint8)
    p[..., :3] = RGB_DONOR
    p[..., 3] = 255
    return p


def _rec(alpha) -> S.StampRecord:
    return S.StampRecord(tile=TILE, foot=FOOT, entry_id="d1", region=1,
                         donor_rgba=_patch(), comp=S.tile_component(alpha, TILE))


def test_component_below_footprint_kept_band_above_cleared():
    """(a) default flag: rows below the footprint bottom keep alpha/RGB, the component band above is cleared."""
    rgb, alpha = _sheet()
    out_rgb, out_alpha, _ = G._write_by_footprint(rgb, alpha, [_rec(alpha)])
    below = (slice(FOOT[3] + 1, TILE[3] + 1), slice(TILE[0], TILE[2] + 1))
    assert np.array_equal(out_alpha[below], alpha[below]), "component rows below the footprint must be kept"
    assert np.array_equal(out_rgb[below], rgb[below]), "RGB below the footprint must stay the original"
    above = (slice(TILE[1], FOOT[1]), slice(TILE[0], TILE[2] + 1))
    assert out_alpha[above].sum() == 0, "the component band above the footprint keeps the old clearing rule"
    assert np.array_equal(out_rgb[above], rgb[above])
    foot = (slice(FOOT[1], FOOT[3] + 1), slice(FOOT[0], FOOT[2] + 1))
    assert np.array_equal(out_alpha[foot], np.full((20, 60), 255, np.uint8))
    assert np.array_equal(out_rgb[foot], np.broadcast_to(np.array(RGB_DONOR), (20, 60, 3)))
    assert np.array_equal(out_alpha[LABEL[1]:LABEL[3] + 1, LABEL[0]:LABEL[2] + 1], alpha[LABEL[1]:LABEL[3] + 1, LABEL[0]:LABEL[2] + 1])
    assert np.all(out_alpha[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1] == 200)


def test_flag_true_is_bit_exact_old_behaviour(monkeypatch):
    """(b) CLEAR_TILE_COMP_BELOW_FOOTPRINT=True reproduces the old write bit-exactly; False differs below the foot."""
    rgb, alpha = _sheet()
    rec = _rec(alpha)
    comp = np.zeros((H, W), bool)
    comp[TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = rec.comp
    foot = np.zeros((H, W), bool)
    foot[FOOT[1]:FOOT[3] + 1, FOOT[0]:FOOT[2] + 1] = True
    exp_alpha = alpha.copy()
    exp_alpha[foot] = 255
    exp_alpha[comp & ~foot] = 0
    exp_rgb = rgb.copy()
    exp_rgb[foot] = RGB_DONOR
    monkeypatch.setattr(G, "CLEAR_TILE_COMP_BELOW_FOOTPRINT", True)
    old_rgb, old_alpha, owner_old = G._write_by_footprint(rgb, alpha, [rec])
    assert np.array_equal(old_alpha, exp_alpha) and np.array_equal(old_rgb, exp_rgb), "flag True != old write"
    monkeypatch.setattr(G, "CLEAR_TILE_COMP_BELOW_FOOTPRINT", False)
    new_rgb, new_alpha, owner_new = G._write_by_footprint(rgb, alpha, [rec])
    assert np.array_equal(owner_old, owner_new), "the owner map must not depend on the flag"
    below = (slice(FOOT[3] + 1, TILE[3] + 1), slice(TILE[0], TILE[2] + 1))
    assert not np.array_equal(new_alpha[below], old_alpha[below]), "flag False must keep the below-footprint band"


def _island_spy(calls):
    def spy(rgb, alpha, source_alpha, protected=None):
        calls.append(alpha.copy())
        out = alpha.copy()
        out[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1] = 0
        return rgb, out, {}
    return spy


def _run_process_image(tmp_path, monkeypatch, selected, spy):
    """Call process_image on the synthetic sheet; return the alpha of the written full PNG."""
    rgb, alpha = _sheet()
    src = tmp_path / "syn.png"
    Image.fromarray(np.dstack((rgb, alpha)).astype(np.uint8), mode="RGBA").save(src)
    (tmp_path / "full").mkdir(exist_ok=True)
    (tmp_path / "debug_candidates" / "regions").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(G, "remove_small_alpha_islands", spy)
    terr = np.zeros((H, W), np.int32)
    terr[TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = 1
    core = np.zeros((H, W), np.int32)
    core[TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = 1
    masks = {"FRAME_DONOR": np.zeros((H, W), bool)}
    if selected:
        masks["FRAME_DONOR"][TILE[1]:TILE[3] + 1, TILE[0]:TILE[2] + 1] = True
    G.process_image(name="syn.png", stem="syn", source_path=src, protected=np.zeros((H, W), bool),
                    plan=types.SimpleNamespace(core_labels=core, bboxes=[(10, 10, 69, 69)], territory=terr),
                    selected=selected, masks=masks, groups={}, staged={}, raw=tmp_path,
                    out_dir=tmp_path, stage1_run=tmp_path, use_fill_repair=False,
                    sibling_bank=types.SimpleNamespace(assigned_entry=lambda n, k: None),
                    write_full=True)
    return np.asarray(Image.open(tmp_path / "full" / "syn__FRAME_DONOR.png").convert("RGBA"))[:, :, 3]


def test_islands_skipped_without_stamped_record(tmp_path, monkeypatch):
    """(c) ISLANDS_ONLY_IF_STAMPED=True (default): no records -> remove_small_alpha_islands is not called."""
    calls: list = []
    out = _run_process_image(tmp_path, monkeypatch, {}, _island_spy(calls))
    assert calls == [], "islands ran although nothing was stamped"
    assert np.array_equal(out, _sheet()[1]), "an unstamped image must keep every original pixel"


def test_islands_false_is_old_behaviour(tmp_path, monkeypatch):
    """(d) ISLANDS_ONLY_IF_STAMPED=False: the old call happens and its (spy) result is the written alpha."""
    calls: list = []
    monkeypatch.setattr(G, "ISLANDS_ONLY_IF_STAMPED", False)
    out = _run_process_image(tmp_path, monkeypatch, {}, _island_spy(calls))
    assert len(calls) == 1, "old behaviour calls remove_small_alpha_islands once"
    exp = _sheet()[1].copy()
    exp[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1] = 0
    assert np.array_equal(out, exp)


def test_stamped_image_still_gets_island_removal(tmp_path, monkeypatch):
    """(e) a stamped image (>=1 record) still runs remove_small_alpha_islands as before."""
    calls: list = []
    rgb, alpha = _sheet()
    rec = _rec(alpha)
    monkeypatch.setattr(G, "frame_donor_fill",
                        lambda *a, **kw: S.SiblingResult(rgb=rgb.copy(), alpha=alpha.copy(),
                                                         voted=np.zeros((H, W), bool), holes=np.zeros((H, W), bool),
                                                         meta={}, cleared=None, parts=[rec]))
    out = _run_process_image(tmp_path, monkeypatch, {1: {"stage1_label": "x", "context_type": "y"}}, _island_spy(calls))
    assert len(calls) == 1, "a stamped image must still get island removal"
    foot = (slice(FOOT[1], FOOT[3] + 1), slice(FOOT[0], FOOT[2] + 1))
    assert np.all(out[foot] == 255), "the donor footprint is stamped"
    assert out[ISLAND[1]:ISLAND[3] + 1, ISLAND[0]:ISLAND[2] + 1].sum() == 0, "the island is removed as before"
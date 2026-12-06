"""AGENT8 Task 3: per-part acceptance of a CLASS donor in frame_donor_fill.

Synthetic tiles (no real frames, no user donor map, no ground truth): two frame plates, a donor approved from
the big plate, and a region mask made of TEXT INK only (like the real per-cell masks). The geometry gives the
cell exactly one fitting and one failing part:

  * PER_PART_CLASS_GATE = True  -> the failing part is left out (skipped), the fitting part is stamped, and the
    cell is refused only when the failing share exceeds MAX_SKIP_PART_FRAC;
  * PER_PART_CLASS_GATE = False -> bit-exact old behaviour: the first failing part vetoes the whole cell.

Run: PYTHONPATH=yolo_mask_auto_select_modules/tests uv run --with pytest python -m pytest
     yolo_mask_auto_select_modules/tests/test_per_part_gate.py -q
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

try:
    from yolo_mask_auto_select_modules import siblings as S
except ImportError:                                    # tests run with the module dir on sys.path
    import siblings as S

MODULE_DIR = Path(__file__).resolve().parents[1]
BACKUP = MODULE_DIR / "siblings.py.bak_agent8_perpart"   # siblings.py before the per-part gate
H, W = 160, 300

A = (0, 0, 119, 79)               # the cell's own frame plate: 120x80 == the donor's silhouette
B = (150, 10, 249, 59)            # a neighbour plate: 100x50 -> the class donor cannot fit it
B_SAME = (150, 10, 269, 89)       # a neighbour plate with the donor's silhouette: 120x80 -> fits
INK_A = (10, 20, 34, 32)          # text ink inside A: 25 x 13 = 325 px (order of a real cell mask)
INK_B_SMALL = (160, 20, 162, 22)  # 3 x 3 = 9 px of ink in B  -> 9/334 = 2.7 % <= MAX_SKIP_PART_FRAC
INK_B_BIG = (160, 20, 174, 39)    # 15 x 20 = 300 px of ink in B -> 300/625 = 48 % > MAX_SKIP_PART_FRAC


def _plates(plate_rects):
    """Two opaque frame plates on a transparent background."""
    rgb = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    for (x0, y0, x1, y1) in plate_rects:
        rgb[y0:y1 + 1, x0:x1 + 1] = (20, 40, 70)
        alpha[y0:y1 + 1, x0:x1 + 1] = 255
    return rgb, alpha


def _with_ink(rgb, ink_rects):
    """Bright text ink inside the plates: what stage-2 hands the donor fill as the cell's region mask."""
    out = rgb.copy()
    for (x0, y0, x1, y1) in ink_rects:
        out[y0:y1 + 1, x0:x1 + 1] = (250, 250, 250)
    return out


def _mask(ink_rects):
    m = np.zeros((H, W), bool)
    for (x0, y0, x1, y1) in ink_rects:
        m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def _bank_and_map(mod, tmp_path, plate, tag):
    """Bank entry approved from the CLEAN plate (the donor carries no text) + a one-class donor map.
    Each call gets its own bank dir: an identical approved frame would merge into the existing entry and
    save() would report 0 new entries."""
    clean_rgb, alpha = _plates([plate])
    bank_dir = tmp_path / f"bank_{tag}"
    w = mod.SiblingBank(bank_dir, learn=True)
    w.approve(alpha[plate[1]:plate[3] + 1, plate[0]:plate[2] + 1],
              clean_rgb[plate[1]:plate[3] + 1, plate[0]:plate[2] + 1], "approved:synthetic-donor")
    assert w.save() == 1                                  # one new entry written to disk
    bank = mod.SiblingBank(bank_dir)                       # fresh read: _entries is the index on disk
    assert len(bank) == 1, bank.entries()
    assert bank.entries()[0].get("approved")
    eid = bank.entries()[0]["id"]
    cmap = tmp_path / f"cmap_{tag}.json"
    cmap.write_text(json.dumps({"cells": [{"image": "synth.png", "region": 7, "class": "K1"}],
                                "classes": {"K1": {"donor": eid, "cover": []}}}))
    mod.load_class_donor_map(cmap)
    return bank, eid


def _run(mod, tmp_path, plate_rects, ink_rects, tag="a"):
    """frame_donor_fill on the synthetic cell -> (dirty rgb, alpha, clean rgb, result, entry id)."""
    clean_rgb, alpha = _plates(plate_rects)
    rgb = _with_ink(clean_rgb, ink_rects)
    bank, eid = _bank_and_map(mod, tmp_path, A, tag)
    tiles = mod.find_tiles(alpha)
    assert len(tiles) == len(plate_rects), tiles
    res = mod.frame_donor_fill(rgb, alpha, _mask(ink_rects), None, tiles, bank,
                               source_image="synth.png", region=7)
    return rgb, alpha, clean_rgb, res, eid


def _snapshot(res):
    if not hasattr(res, "parts"):
        return {"reason": res.reason, "meta": res.meta, "n": 0}
    return {"reason": "", "meta": res.meta, "n": len(res.parts),
            "rgb": res.rgb, "alpha": res.alpha, "cleared": res.cleared,
            "stamped": {(r.entry_id, r.foot, r.tile, r.donor_rgba.tobytes()) for r in res.parts}}


def _assert_same(a, b):
    assert a["reason"] == b["reason"], (a["reason"], b["reason"])
    assert a["n"] == b["n"], (a["n"], b["n"])
    assert set(a["meta"]) == set(b["meta"]), (sorted(a["meta"]), sorted(b["meta"]))
    for k in sorted(a["meta"]):
        assert a["meta"][k] == b["meta"][k], (k, a["meta"][k], b["meta"][k])
    if a["n"]:
        assert np.array_equal(a["rgb"], b["rgb"])
        assert np.array_equal(a["alpha"], b["alpha"])
        assert np.array_equal(a["cleared"], b["cleared"])
        assert a["stamped"] == b["stamped"]


def _load_backup(tmp_path):
    """The siblings module as it was before the gate change (.bak copied to a .py name so it can be imported)."""
    src = tmp_path / "siblings_before_gate.py"
    src.write_bytes(BACKUP.read_bytes())
    loader = importlib.machinery.SourceFileLoader("siblings_before_gate", str(src))
    spec = importlib.util.spec_from_loader("siblings_before_gate", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["siblings_before_gate"] = mod          # dataclasses need the module registered
    loader.exec_module(mod)
    assert not hasattr(mod, "PER_PART_CLASS_GATE")
    return mod


def test_per_part_gate_constant_exists():
    assert S.PER_PART_CLASS_GATE is True
    assert S.MAX_SKIP_PART_FRAC == 0.03                      # the existing rule is reused, no new threshold


def test_small_failing_part_is_skipped_and_cell_stamped(tmp_path):
    """(a) two parts: the donor fits the big one; the small failing part is NOT stamped and stays untouched."""
    rgb, alpha, clean, res, eid = _run(S, tmp_path, [A, B], [INK_A, INK_B_SMALL])
    skipped = int(_mask([INK_B_SMALL]).sum())
    total = skipped + int(_mask([INK_A]).sum())
    assert skipped <= S.MAX_SKIP_PART_FRAC * total, (skipped, total)
    assert hasattr(res, "parts"), res
    assert res.meta["sibling_skipped_px"] == skipped
    assert json.loads(res.meta["sibling_skipped_parts"]) == [
        {"tile": f"{B[0]},{B[1]},{B[2]},{B[3]}", "mask_px": skipped, "reason": "body"}]
    assert len(res.parts) == 1
    rec = res.parts[0]
    assert rec.entry_id == eid and rec.tile == A and rec.foot == A
    assert np.array_equal(rec.donor_rgba[..., :3], clean[A[1]:A[3] + 1, A[0]:A[2] + 1])
    # own part cleaned, neighbour plate bit-identical to the original (its 9 ink px are still there)
    assert np.array_equal(res.rgb[A[1]:A[3] + 1, A[0]:A[2] + 1], clean[A[1]:A[3] + 1, A[0]:A[2] + 1])
    assert np.array_equal(res.rgb[B[1]:B[3] + 1, B[0]:B[2] + 1], rgb[B[1]:B[3] + 1, B[0]:B[2] + 1])
    assert np.array_equal(res.alpha, alpha)


def test_large_failing_part_refuses_the_cell(tmp_path):
    """(b) the failing part holds more than MAX_SKIP_PART_FRAC of the cell mask -> the cell is still refused."""
    rgb, alpha, clean, res, eid = _run(S, tmp_path, [A, B], [INK_A, INK_B_BIG])
    skipped = int(_mask([INK_B_BIG]).sum())
    total = skipped + int(_mask([INK_A]).sum())
    assert skipped > S.MAX_SKIP_PART_FRAC * total, (skipped, total)
    assert (not hasattr(res, "parts")) and res.reason == "class_donor_misaligned", res
    assert res.meta["sibling_skipped_px"] == skipped
    assert res.meta["sibling_class"] == "K1"
    assert json.loads(res.meta["sibling_skipped_parts"])[0]["mask_px"] == skipped


def test_flag_false_refuses_unfitted_part_like_the_backup(tmp_path, monkeypatch):
    """Flag off = the old veto, identical to the pre-change module (arrays, meta keys, values)."""
    monkeypatch.setattr(S, "PER_PART_CLASS_GATE", False)
    old = _load_backup(tmp_path)
    rgb, alpha, clean, res, eid = _run(S, tmp_path, [A, B], [INK_A, INK_B_SMALL])
    ref_rgb, ref_alpha, ref_clean, ref, ref_eid = _run(old, tmp_path, [A, B], [INK_A, INK_B_SMALL], "old")
    assert eid == ref_eid
    assert (not hasattr(res, "parts")) and res.reason == "class_donor_misaligned", res
    assert (not hasattr(ref, "parts")) and ref.reason == "class_donor_misaligned", ref
    assert "sibling_skipped_parts" not in res.meta                  # only the old meta keys
    _assert_same(_snapshot(res), _snapshot(ref))


def test_flag_false_reproduces_old_result_bit_exactly(tmp_path, monkeypatch):
    """(c) PER_PART_CLASS_GATE = False reproduces the old stamped result bit-exactly (arrays, meta, patches)."""
    monkeypatch.setattr(S, "PER_PART_CLASS_GATE", False)
    old = _load_backup(tmp_path)
    rgb, alpha, clean, res, eid = _run(S, tmp_path, [A, B_SAME], [INK_A, INK_B_SMALL])
    ref_rgb, ref_alpha, ref_clean, ref, ref_eid = _run(old, tmp_path, [A, B_SAME], [INK_A, INK_B_SMALL], "old")
    assert eid == ref_eid
    assert hasattr(res, "parts"), res
    assert len(res.parts) == 2 and res.meta.get("sibling_skipped_px", 0) == 0
    _assert_same(_snapshot(res), _snapshot(ref))
    monkeypatch.setattr(S, "PER_PART_CLASS_GATE", True)             # no part fails -> the gate changes nothing
    _assert_same(_snapshot(_run(S, tmp_path, [A, B_SAME], [INK_A, INK_B_SMALL], "new")[3]), _snapshot(ref))

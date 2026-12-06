"""AGENT8 Task 4: remnants that live INSIDE an approved donor are estimated out before the donor is stamped.

Synthetic patches only (no real frames, no user bank, no donor map): a smooth donor body with a dashed pale
row and a stray pixel injected - the pattern the user sees in stamped results.  What has to hold:

  * the flagged pixels in the BODY are replaced by the estimate of their unflagged neighbourhood, the smooth
    gradient around them is untouched, and a donor without remnants is bit-identical;
  * the outline band (alpha-edge distance <= SPECKLE_BAND px) is never touched - it carries the frame's glow;
  * DONOR_SPECKLE_REPAIR = False reproduces the previous patch bit-exactly (checked against the backup of
    siblings.py taken before this change).

Run: PYTHONPATH=yolo_mask_auto_select_modules/tests uv run --with pytest python -m pytest
     yolo_mask_auto_select_modules/tests/test_donor_repair.py -q
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

try:
    from yolo_mask_auto_select_modules import siblings as S
except ImportError:                                    # tests run with the module dir on sys.path
    import siblings as S

MODULE_DIR = Path(__file__).resolve().parents[1]
BACKUP = MODULE_DIR / "siblings.py.bak_agent8_speckle"   # siblings.py before the speckle repair
H, W = 44, 64
DASH_Y, DASH_X0, DASH_X1 = 20, 12, 48                   # the dashed row inside the body


def _smooth() -> np.ndarray:
    """A clean donor patch: alpha 255 in a rectangle, RGB a smooth ramp (no remnant may be flagged)."""
    yy, xx = np.mgrid[0:H, 0:W]
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[..., 0] = np.clip(40 + 2 * xx, 0, 255)
    rgb[..., 1] = np.clip(60 + xx + yy, 0, 255)
    rgb[..., 2] = np.clip(90 + 3 * yy, 0, 255)
    alpha = np.zeros((H, W), np.uint8)
    alpha[4:H - 4, 4:W - 4] = 255                       # body after the 6 px band: rows 10..33, cols 10..53
    return np.dstack((rgb, alpha))


def _remnants(p: np.ndarray, y=DASH_Y, x0=DASH_X0, x1=DASH_X1, step=4, extra=True) -> np.ndarray:
    """Inject the pattern from the real donors: a pale dashed row and one stray pixel in the body."""
    out = p.copy()
    for x in range(x0, x1 + 1, step):
        out[y, x] = np.clip(out[y, x].astype(int) + 90, 0, 255)
        out[y, x] = out[y, x].astype(np.uint8)
    if extra:
        out[26, 30] = np.array([255, 255, 255, 255], np.uint8)
    return out


def _dash_px() -> np.ndarray:
    m = np.zeros((H, W), bool)
    for x in range(DASH_X0, DASH_X1 + 1, 4):
        m[DASH_Y, x] = True
    m[26, 30] = True
    return m


def _flag_of(p: np.ndarray) -> np.ndarray:
    body = S._body_of(p[..., 3])
    return binary_dilation(S._speckle_flag(p, body), structure=S._disk(S.SPECKLE_DILATE)) & body


def _clean_patch_args(p: np.ndarray):
    """(base, src, da, cont_ok, cont_a, holes_t, fill, ty, tx, unk) as frame_donor_fill would pass them for a
    donor that covers the whole crop and has no hole pixels."""
    return (p[..., :3].copy(), p[..., 3] > 15, p[..., 3].copy(),
            np.zeros((H, W), bool), np.zeros((H, W), np.uint8), None, None,
            np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool))


def _load_backup(tmp_path):
    """siblings.py as it was before the repair (.bak copied to a .py name so it can be imported)."""
    assert BACKUP.is_file(), f"missing backup {BACKUP}"
    src = tmp_path / "siblings_before_speckle.py"
    src.write_bytes(BACKUP.read_bytes())
    loader = importlib.machinery.SourceFileLoader("siblings_before_speckle", str(src))
    spec = importlib.util.spec_from_loader("siblings_before_speckle", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["siblings_before_speckle"] = mod          # dataclasses need the module registered
    loader.exec_module(mod)
    assert not hasattr(mod, "DONOR_SPECKLE_REPAIR")
    assert not hasattr(mod, "_repair_donor_speckle")
    return mod


def test_constants_exist():
    assert S.DONOR_SPECKLE_REPAIR is True
    assert S.SPECKLE_T == 12 and S.SPECKLE_ALPHA_T == 24          # the values Task 1.3 measured
    assert S.SPECKLE_MED == 7 and S.SPECKLE_BAND == 6 and S.SPECKLE_DILATE == 2


# (a) the dashed row in the body is removed, the smooth gradient is untouched
def test_dashed_row_is_repaired_and_gradient_untouched():
    clean = _smooth()
    p = _remnants(clean)
    assert S._speckle_flag(p, S._body_of(p[..., 3])).sum() >= 10, "the injected pattern is not detected"

    out, rep, no_sup = S._repair_donor_speckle(p, None)
    assert rep > 0 and rep + no_sup >= 1
    changed = (out != p).any(axis=-1)
    assert changed.any()
    assert (changed & ~_flag_of(p)).sum() == 0, "pixels outside the flagged area changed"

    # the dashes are gone: what is left there is the neighbourhood estimate, not the bright dash any more
    d = _dash_px()
    assert (np.abs(out[..., :3].astype(int) - clean[..., :3].astype(int))[d].max() <= S.SPECKLE_T), \
        "the dashed row is still visible"
    assert (out[d, 3] == 255).all(), "a repaired body pixel lost its alpha"

    # body pixels away from the pattern are bit-identical (rows 10..17 and 28..33 are > 2 px from the dashes)
    quiet = S._body_of(p[..., 3]).copy()
    quiet[DASH_Y - S.SPECKLE_DILATE:DASH_Y + S.SPECKLE_DILATE + 1, :] = False
    quiet[24:29, 26:35] = False                                   # around the stray pixel
    assert (out[quiet] == p[quiet]).all(), "the untouched body changed"

    # a smooth gradient alone is not repaired at all
    out2, rep2, no2 = S._repair_donor_speckle(clean, None)
    assert rep2 == 0 and no2 == 0 and np.array_equal(out2, clean)


# (b) the outline band is never touched, even when it carries a bright remnant-looking line
def test_outline_band_is_bit_identical():
    clean = _smooth()
    p = clean.copy()
    band_y = 6                                                  # inside the 6 px band from the alpha edge
    for x in range(12, 48, 4):
        p[band_y, x] = np.array([255, 255, 255, 255], np.uint8)
    p[10, 20] = np.array([255, 255, 255, 255], np.uint8)       # and one dash that IS in the body
    body = S._body_of(p[..., 3])
    band = (p[..., 3] > 15) & ~body
    assert band.any() and S._speckle_flag(p, body).any()

    out, rep, _no = S._repair_donor_speckle(p, None)
    assert (out[band] == p[band]).all(), "the outline band changed"
    assert np.array_equal(out[band_y, 12], p[band_y, 12])
    assert not np.array_equal(out[10, 20], p[10, 20]), "the body dash was not repaired"
    assert rep > 0


# (c) DONOR_SPECKLE_REPAIR = False reproduces the previous patch bit-exactly
def test_gate_false_is_bit_exact(tmp_path):
    old = _load_backup(tmp_path)
    for label_mask in (None, np.zeros((H, W), bool)):
        for remnant in (False, True):
            p = _smooth() if not remnant else _remnants(_smooth())
            args = _clean_patch_args(p)
            want = old._stamped_patch(*args)
            with _gate_off():
                got = S._stamped_patch(*args, label_mask=label_mask)
            assert np.array_equal(got, want), f"gate False differs (remnant={remnant}, label_mask={label_mask})"
            # and the wrapper without a label mask stays identical for a caller that passes nothing new
            with _gate_off():
                assert np.array_equal(S._stamped_patch(*args), want)
            # sanity: with the gate on, a donor WITH remnants is changed, a clean one is not
            got_on = S._stamped_patch(*args, label_mask=label_mask)
            assert (got_on != want).any() if remnant else np.array_equal(got_on, want)


def test_repair_helper_is_not_called_when_the_gate_is_off():
    p = _remnants(_smooth())
    args = _clean_patch_args(p)
    with _gate_off():
        patch, rep, no_sup = S._stamped_patch_counted(*args)
    assert rep == 0 and no_sup == 0
    assert (patch[..., :3][args[1]] == args[0][args[1]]).all() and (patch[..., 3] == args[2]).all()


# (d) a clean donor is bit-identical with the gate True and with the gate False
def test_clean_donor_unchanged_either_way(tmp_path):
    old = _load_backup(tmp_path)
    p = _smooth()
    args = _clean_patch_args(p)
    want = old._stamped_patch(*args)
    on = S._stamped_patch(*args)                       # gate True (default)
    with _gate_off():
        off = S._stamped_patch(*args)
    assert np.array_equal(on, off) and np.array_equal(on, want)
    out, rep, no_sup = S._repair_donor_speckle(p, None)
    assert np.array_equal(out, p) and rep == 0 and no_sup == 0


# the label corner of a class is never content of a donor: its body pixels are re-estimated too
def test_label_corner_is_reestimated():
    p = _smooth()                                      # a donor WITHOUT any speckle
    mask = np.zeros((H, W), bool)
    mask[12:20, 14:30] = True                          # a corner that lies inside the body
    out, rep, no_sup = S._repair_donor_speckle(p, mask)
    assert rep > 0 and no_sup == 0
    inside = np.zeros((H, W), bool)
    inside[12:20, 14:30] = True
    assert (out[inside] != p[inside]).any()
    outside = S._body_of(p[..., 3]) & ~binary_dilation(mask, structure=S._disk(S.SPECKLE_DILATE))
    assert (out[outside] == p[outside]).all(), "the repair spread beyond the label corner"
    assert (out[inside, 3] == 255).all(), "the label corner lost its alpha"
    assert out[inside, :3].min() >= p[..., :3].min() and out[inside, :3].max() <= p[..., :3].max()
    left = S._speckle_flag(out, S._body_of(out[..., 3]))      # the estimate may still deviate, but only INSIDE the corner
    assert not (left & ~binary_dilation(mask, structure=S._disk(S.SPECKLE_DILATE))).any(), \
        "the repair introduced speckle outside the label corner"


def _gate_off():
    class _Off:
        def __enter__(self):
            self.was = S.DONOR_SPECKLE_REPAIR
            S.DONOR_SPECKLE_REPAIR = False
            return self

        def __exit__(self, *exc):
            S.DONOR_SPECKLE_REPAIR = self.was
    return _Off()

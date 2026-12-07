"""AGENT11 synthetic unit tests for the class-master vote (a11/class_master.py).

Four behaviours that the donor-master method depends on:
  (a) the per-channel median over members removes a per-member text blob;
  (b) pixels under the class label mask are not supported;
  (c) pixels with fewer than K samples are not supported;
  (d) the master grid is exactly the donor's own grid.
All data is synthetic - no bank, no stage-1 images.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# the AGENT11 scratch code lives outside the pipeline tree (rule: no pipeline edits)
A11 = Path(os.environ.get("A11_DIR", Path.home() / "cleanup_compare" / "a11"))
sys.path.insert(0, str(A11))

import class_master as cm                            # noqa: E402

FRAME = np.array([200, 120, 40], dtype=np.uint8)     # the asset's frame colour
TEXT = np.array([10, 200, 250], dtype=np.uint8)      # a glyph colour (blue text)


def _member(h: int, w: int, blob: tuple[int, int, int, int] | None) -> np.ndarray:
    """A synthetic member sample on the donor grid: uniform frame, optional text blob, alpha 255."""
    s = np.zeros((h, w, 4), dtype=np.float32)
    s[..., :3] = FRAME
    s[..., 3] = 255.0
    if blob is not None:
        y0, y1, x0, x1 = blob
        s[y0:y1 + 1, x0:x1 + 1, :3] = TEXT
    return s


def test_median_removes_per_member_text_blob():
    h, w = 20, 30
    n = 12
    blobs = [(3, 6, 2, 8), (3, 6, 9, 15), (10, 13, 4, 11), (7, 9, 20, 27), (15, 18, 1, 6),
             (4, 5, 25, 29), (12, 14, 17, 22), (6, 8, 12, 18), (16, 19, 8, 13), (11, 13, 26, 29),
             None, (2, 4, 14, 19)]                   # 11 blobs / 12 members: every pixel is frame in the majority
    out = cm.vote_master([_member(h, w, b) for b in blobs], cm.k_for(n))
    m = out["master"]
    assert out["n"].min() == n
    assert out["supported"].all()
    got = m[..., :3]
    assert np.array_equal(got, np.broadcast_to(FRAME, (h, w, 3))), \
        f"median kept text-coloured pixels: {np.unique(got.reshape(-1, 3), axis=0)}"
    assert (m[..., 3] == 255).all()


def test_label_mask_pixels_are_unsupported():
    h, w = 16, 24
    n = 10
    label = np.zeros((h, w), dtype=bool)
    label[0:6, 0:12] = True                          # the shared label patch of the class
    samples = []
    for i in range(n):
        s = _member(h, w, None)
        s[label] = np.nan                            # excluded: in the member's text zone / under the label
        samples.append(s)
    out = cm.vote_master(samples, cm.k_for(n))
    assert out["n"][label].max() == 0
    assert not out["supported"][label].any()
    assert (out["master"][label, 3] == 0).all()      # alpha 0 where unsupported
    assert out["supported"][~label].all()            # everything else is fine


def test_pixels_below_K_are_unsupported():
    h, w = 10, 10
    n = 40                                           # K = max(5, ceil(0.10 * 40)) = 5
    K = cm.k_for(n)
    assert K == 5
    samples = []
    for i in range(n):
        s = _member(h, w, None)
        if i >= 4:                                   # only 4 members show this pixel (4 < K)
            s[5, 6] = np.nan
        samples.append(s)
    out = cm.vote_master(samples, K)
    assert out["n"][5, 6] == 4
    assert not out["supported"][5, 6]
    assert out["master"][5, 6, 3] == 0
    assert out["supported"][5, 5] and out["n"][5, 5] == n


def test_master_grid_equals_donor_grid():
    h, w = 71, 264                                   # a real donor window size (264x71 family)
    out = cm.vote_master([_member(h, w, None) for _ in range(9)], cm.k_for(9))
    assert out["master"].shape == (h, w, 4)
    assert out["n"].shape == (h, w) and out["mad"].shape == (h, w)
    assert out["supported"].shape == (h, w)


def test_mad_flags_disagreeing_pixels():
    """mad = median over members of |sample - median| (max over channels): zero for a consistent field,
    large when members genuinely disagree, and the median ignores a single outlier member."""
    h, w = 8, 8
    # consistent field with one odd member out of 10 -> median keeps the frame, median-abs-dev is 0
    s1 = [_member(h, w, None) for _ in range(10)]
    s1[0][3, 3, :3] = np.array([0, 0, 0], dtype=np.float32)
    o1 = cm.vote_master(s1, cm.k_for(10))
    assert np.array_equal(o1["master"][3, 3, :3], FRAME)
    assert o1["mad"][3, 3] == 0.0 and o1["mad"][0, 0] == 0.0
    # three members with genuinely different values at one pixel -> flagged as noisy
    base = [_member(h, w, None) for _ in range(3)]
    for val, s in zip((0, 100, 200), base):
        s[2, 2, :3] = float(val)
    o2 = cm.vote_master(base, cm.k_for(3))
    assert o2["median"][2, 2, 0] == 100.0
    assert o2["mad"][2, 2] == 100.0
    assert o2["mad"][2, 3] == 0.0

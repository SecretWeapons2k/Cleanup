"""Sibling-cell consensus fill: rebuild the background under text from sibling cells.

Sprite sheets often repeat one frame (button, text bar) in several cells that differ only in the
TEXT. When every cell carries text there is no clean copy to stamp (see donor.py), but the text sits
at different places in different cells, so at most pixels at least two cells show the plain frame.
Per mask pixel the cells vote; the value that several siblings agree on is the background.

A sibling is accepted only if ALL of these hold (nothing game specific):
  shape   same size and the same alpha silhouette (text never changes alpha),
  colour  outside every text zone the sibling equals the target pixel by pixel
          (so recoloured copies, e.g. the rows of a colour sheet, never vote),
  text    the result differs from the target inside the mask (a sibling with the SAME text would
          just hand the text back).
Needs at least MIN_SIBLINGS siblings: with a single one two equal pixels cannot be told from two
equal ink pixels.

Voting per pixel (target value plus every sibling value are the candidates):
  1. pixels on which all cells agree are certain; with the target's ring they give a smooth
     background estimate;
  2. at the other pixels the candidate with the most supporters AND the smallest distance to that
     estimate wins (a supported value far from the estimate is ink shared by two cells, e.g. the same
     glyph at the same place, and is not accepted); a lone candidate counts only if it lies within
     SMOOTH_TOL of the estimate;
  3. pixels without a verdict are holes: they are filled with a smooth (Gaussian) estimate from the voted
     pixels and the target's ring (Telea only where nothing is known nearby). The share
     of holes is reported and capped (MAX_HOLE_FRAC), so a tile that is mostly guesswork is refused.

    res = sibling_fill(rgb, alpha, region_mask, zone_mask)       # SiblingResult or SiblingMiss
    if isinstance(res, SiblingResult): rgb2 = res.rgb ...

Bank across images (SiblingBank)
  The same frame often appears in several image files (one sheet per text set). What the vote has
  verified as background is remembered per frame (<dir>/bank.json, patches/<id>.png, masks/<id>.png):
    known   pixel verified as background (voted by >= 2 cells, or outside every text zone)
    shared  pixel on which all cells agreed but which is far from the background estimate: ink that
            belongs to the frame itself (e.g. a header label); kept as it is when the target shows it too
  A later image whose tile passes the same shape/colour gate takes ``known`` pixels straight from the
  bank, so even a lone tile (no siblings in its own image) can be filled, and every image adds the
  pixels that are still unknown. Like donor.py, a run only uses entries that existed when it started;
  learned pixels are merged into the bank at save(). Entries whose fills were labelled unusable more
  often than usable are not used any more (``labels`` command).

    bank = SiblingBank("~/cleanup_compare/sibling_bank", learn=True)
    res = sibling_fill(rgb, alpha, mask, zone, tiles, bank=bank, source_image="m004_000", region=1)
    bank.save()

CLI:  python -m yolo_mask_auto_select_modules.siblings list   --bank DIR
      python -m yolo_mask_auto_select_modules.siblings labels --bank DIR --ranking RANK.csv --features stage2_features.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, median_filter

Rect = tuple[int, int, int, int]            # x1, y1, x2, y2 inclusive

TILE_ALPHA_LEVEL = 15        # alpha above this is "opaque" when looking for tiles
TILE_MIN_PX = 400            # a connected opaque area needs this many pixels to be a tile
TILE_NECK_FRAC = 0.15        # column of a blob with fewer visible rows than this share of its median column is a neck
TILE_NECK_MIN_SIDE_W = 60    # ... and both sides of the neck are at least this wide (px) and carry TILE_MIN_PX pixels
SIZE_TOL_PX = 0              # tiles of a group must have exactly the same size
ALPHA_SAME_LEVEL = 2         # alpha difference that still counts as the same silhouette
ALPHA_SAME_FRAC = 0.995      # share of the tile that must have the same alpha
ZONE_DILATE_PX = 3           # text zones are widened by this much before the colour gate
BANK_ZONE_DILATE_PX = 8      # ... and by this much when a remembered frame is compared (text glow reaches further than a tight mask)
GATE_LEVEL = 3               # per-pixel colour tolerance (any channel) in the colour gate
GATE_AGREE_MIN = 0.98        # share of non-text pixels that must agree
MIN_GATE_PIXELS = 80         # fewer pixels cannot prove the colours agree
MIN_SIBLINGS = 2             # at least this many siblings (so >= 3 tiles incl. the target)
VOTE_TOL = 3                 # candidates closer than this (any channel) count as the same value
SMOOTH_SIGMA = 4.0
SMOOTH_TOL = 12.0            # a lone candidate must be this close to the smooth estimate
SUPPORT_WEIGHT = 30.0        # one extra supporter is worth this many levels of distance to the estimate
GLOW_TOL = 6.0              # a candidate counts as background only if it is this close to the smooth estimate (weaker glow than this is invisible)
HALO_TOL = 3.0              # next to a hole, a voted pixel must be this close to the estimate
INK_FAR = 12.0               # a winner farther than this from the estimate is ink (two cells may share a glyph)
HOLE_SIGMAS = (2.5, 5.0, 10.0, 20.0)   # scales of the hole fill: the smallest one with enough known pixels around is used
HOLE_MIN_SUPPORT = 0.35     # share of the kernel that must lie on known pixels
HOLE_GUARD_PX = 2.5         # decided pixels this close to a hole do not feed the fill (glow tail)
MAX_HOLE_FRAC = 0.55         # more holes than this: refuse
BANK_VERSION = 1
ASSIGNED_ALPHA_CORE_MAX = 0.02   # an approved donor given to a cell by its group: share of the tile whose hard shape (alpha >= 128) may differ
ASSIGNED_RIM_MEDIAN_MAX = 8.0    # safety net: a group's donor is dropped if its colours differ from the cell by more than this (median, outside the text zones)
ASSIGNED_ALPHA_MEAN_MAX = 3.0    # ... and the mean alpha difference (soft edges are smoothed a little differently between sheets)
MAX_OFF_TILE_FRAC = 0.10     # region pixels on no tile (transparent area) tolerated before the region is refused
MAX_SKIP_PART_FRAC = 0.03    # a failing part this small (share of the region) is left as it is instead of refusing the region
PER_PART_CLASS_GATE = True   # AGENT8: a class donor is tested per part - a part it does not fit is left as it is and only the share rule above refuses the cell. False = old behaviour (the first failing part refuses the whole cell, bit-exact)
MIN_INK_PX = 20              # a part with less ink than this has nothing to remove: it passes unchanged
MIN_CHANGED_INK_FRAC = 0.2   # the fill must change this many pixels (MIN_CHANGED_PX) or this share of the part's ink, if that is smaller
# --- remnants inside an approved donor (AGENT8 Task 1 / Task 4).  Task 1 measured WHERE the leftovers the user sees
# come from: 83 % of the flagged pixels of a stamped cell are already flagged in the RAW bank entry, 10 % appear only
# when the patch is assembled, 1 % are created by the write (a8/provenance_per_cell.json) - so the donor itself is
# repaired before it is stamped.  The metric is the one Task 1.3 chose (a pixel that deviates from the 7x7 median of
# its neighbourhood, on every RGB channel and on the alpha) used on the donor's BODY only: pixels more than
# SPECKLE_BAND px away from the alpha edge, because the outline band carries the frame's own glow and is never touched.
DONOR_SPECKLE_REPAIR = False    # False = the donor patch is stamped exactly as before (bit-exact)
SPECKLE_T = 12                 # RGB: max-channel deviation from the 7x7 median that counts as a remnant (Task 1.3)
SPECKLE_ALPHA_T = 24           # alpha: the same measure on the alpha channel
SPECKLE_MED = 7                # median filter size (px)
SPECKLE_BAND = 6               # outline band: alpha-edge distance up to this is never repaired
SPECKLE_DILATE = 2             # a flagged pixel also condemns this many px around it
BODY_EDGE_MARGIN_PX = 10     # shared ink closer than this to the sprite's edge is frame, not text, even inside a body box
SAME_TEXT_SHARED_FRAC = 0.6  # of the body ink of the target, more than this share is identical in all cells: same text
MIN_CHANGED_PX = 40          # (a short line in a big box changes only ~1-2 % of the mask, so the threshold is absolute, not a share of the mask)
CHANGED_LEVEL = 8


@dataclass
class SiblingResult:
    rgb: np.ndarray
    alpha: np.ndarray
    voted: np.ndarray                      # bool HxW: pixels decided by the vote
    holes: np.ndarray                      # bool HxW: pixels filled by Telea
    meta: dict = field(default_factory=dict)
    cleared: np.ndarray | None = None      # bool HxW: cell pixels changed outside the stage-1 box mask by the class donor (donor painted / alpha 0)
    parts: list = field(default_factory=list)   # list[StampRecord]: what this fill stamped per tile part (stage2 WRITE_BY_FOOTPRINT)


@dataclass
class SiblingMiss:
    reason: str
    meta: dict = field(default_factory=dict)


@dataclass
class StampRecord:
    """One stamped part of :func:`frame_donor_fill`, so the caller can write the result by FOOTPRINT + tile component
    instead of by region mask (stage2 ``WRITE_BY_FOOTPRINT``).

    ``comp`` is the original asset of this cell: the connected area of ``alpha > TILE_ALPHA_LEVEL`` inside the tile rect
    whose own bounding box is the whole tile rect. ``donor_rgba`` is the donor patch exactly as it is stamped today
    (verified colours, EDGE_CONTINUE / hole estimates, the donor's own alpha), clipped to the footprint rect."""
    tile: Rect                             # inclusive x0,y0,x1,y1 of the tile this part was measured on
    foot: Rect | None                      # inclusive rect of the donor footprint (None: donor covers nothing here)
    entry_id: str
    region: int
    donor_rgba: np.ndarray | None          # (fh,fw,4) uint8, footprint size, the patch as stamped
    comp: np.ndarray                       # bool (tile height, tile width): the tile's original-alpha component


# ----------------------------------------------------------------------------- tiles

def _tile_rects(mask: np.ndarray) -> list[Rect]:
    """Bounding rects of the connected areas of an opaque mask."""
    n, _lab, st, _c = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(int(st[i, 0]), int(st[i, 1]), int(st[i, 0] + st[i, 2] - 1), int(st[i, 1] + st[i, 3] - 1))
            for i in range(1, n) if st[i, 4] >= TILE_MIN_PX]


def find_tiles(alpha: np.ndarray) -> list[Rect]:
    """Opaque connected areas (sprites) as rects. Works without any text information.

    Frames that only touch through a thin glowing neck are separated at the neck: a run of columns holding far
    fewer visible rows than the blob's median column, with both sides being substantial parts of the blob. Without
    the cut, frames that glow into each other merge into one blob no donor matches (m006: four 264x71 frames became
    one 1056x71 tile). Ragged blob edges (low columns next to the border) are not necks: both sides have to be
    TILE_NECK_MIN_SIDE_W wide and carry TILE_MIN_PX pixels."""
    op = (alpha > TILE_ALPHA_LEVEL).astype(np.uint8)
    if TILE_NECK_FRAC <= 0:
        return _tile_rects(op)
    n, lab, st, _c = cv2.connectedComponentsWithStats(op, connectivity=8)
    cut = op.copy()
    for i in range(1, n):
        if st[i, 4] < TILE_MIN_PX:
            continue
        x, y, w, h = int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])
        if w < 2 * TILE_NECK_MIN_SIDE_W:
            continue
        sub = lab[y:y + h, x:x + w] == i
        colcnt = sub.sum(axis=0)
        med = float(np.median(colcnt))
        low = colcnt <= TILE_NECK_FRAC * med
        a = 0
        while a < w:
            if not low[a]:
                a += 1
                continue
            b = a
            while b + 1 < w and low[b + 1]:
                b += 1
            if a > 0 and b < w - 1 and min(a, w - 1 - b) >= TILE_NECK_MIN_SIDE_W \
                    and colcnt[:a].sum() >= TILE_MIN_PX and colcnt[b + 1:].sum() >= TILE_MIN_PX:
                cut[y:y + h, x + a:x + b + 1] &= (~sub[:, a:b + 1]).astype(np.uint8)
            a = b + 1
    return _tile_rects(cut)


def tile_component(alpha: np.ndarray, t: Rect) -> np.ndarray:
    """The connected original asset of one tile: inside the tile rect the component of ``alpha > TILE_ALPHA_LEVEL``
    whose own bounding box IS the whole tile rect (8-connectivity, at least ``TILE_MIN_PX`` pixels; measured: in every
    frame image this one component holds the frame, its glow, its label and its text). If nothing spans the rect the
    largest area is used. Independent helper for stage2's WRITE_BY_FOOTPRINT: find_tiles and its tile list are untouched."""
    y0, y1, x0, x1 = t[1], t[3] + 1, t[0], t[2] + 1
    sub = (np.asarray(alpha)[y0:y1, x0:x1] > TILE_ALPHA_LEVEL).astype(np.uint8)
    n, lab, st, _c = cv2.connectedComponentsWithStats(sub, connectivity=8)
    h, w = sub.shape
    best, best_px = 0, -1
    for i in range(1, n):
        if st[i, 4] < TILE_MIN_PX:
            continue
        if (st[i, 0] == 0 and st[i, 1] == 0 and st[i, 0] + st[i, 2] - 1 == w - 1
                and st[i, 1] + st[i, 3] - 1 == h - 1 and st[i, 4] > best_px):
            best, best_px = i, st[i, 4]
    if best == 0:                                  # rect from a neck cut: fall back to the largest area
        for i in range(1, n):
            if st[i, 4] > best_px:
                best, best_px = i, st[i, 4]
    return (lab == best) if best else np.zeros(sub.shape, dtype=bool)


def _disk(r: int) -> np.ndarray:
    o = np.arange(-r, r + 1)
    return (o[:, None] ** 2 + o[None, :] ** 2) <= r * r


def _body_of(alpha: np.ndarray, band: int = SPECKLE_BAND) -> np.ndarray:
    """Body of a donor patch: alpha > 15 shrunk by the outline band (Task 1.3's `body`)."""
    return binary_erosion(alpha > 15, structure=_disk(band), border_value=0)


def _speckle_flag(patch: np.ndarray, body: np.ndarray, t: int = SPECKLE_T) -> np.ndarray:
    """Colour-independent remnant map (Task 1.3): a body pixel whose RGB (worst channel) or whose alpha deviates from
    the median of its 7x7 neighbourhood - a dashed line or a stray pixel stands out, a smooth gradient does not."""
    rgb = patch[..., :3].astype(np.float64)
    a = patch[..., 3].astype(np.float64)
    dev = np.abs(rgb - median_filter(rgb, size=(SPECKLE_MED, SPECKLE_MED, 1), mode="nearest")).max(axis=2)
    deva = np.abs(a - median_filter(a, size=(SPECKLE_MED, SPECKLE_MED), mode="nearest"))
    return body & ((dev > t) | (deva > SPECKLE_ALPHA_T))


def _repair_donor_speckle(patch: np.ndarray, label_mask: np.ndarray | None) -> tuple[np.ndarray, int, int]:
    """Estimate the remnants out of a donor patch before it is stamped (Task 4).  Flagged pixels are re-estimated from
    the UNFLAGGED body pixels with the existing hole cascade (_smooth_estimate over HOLE_SIGMAS / HOLE_MIN_SUPPORT),
    RGB and alpha together - no new fill algorithm, no new threshold.  Pixels the cascade leaves unsupported are
    tried once more with the unflagged donor silhouette as input; only what is still unsupported becomes transparent
    and is counted.  Returns (patch, repaired, pixels left without support); if nothing is estimable the donor is
    stamped as it is.  A class' label corner (label_mask) is flagged as well: it is never part of a donor's content."""
    body = _body_of(patch[..., 3])
    flag = _speckle_flag(patch, body)
    if label_mask is not None:
        flag = flag | (label_mask & body)
    if not flag.any():
        return patch, 0, 0
    flag = binary_dilation(flag, structure=_disk(SPECKLE_DILATE)) & body
    vals, out = patch.astype(np.float32), patch.copy()
    todo = flag.copy()
    for known in (body, patch[..., 3] > 15):            # unflagged body first; then the whole unflagged donor as INPUT
        src = known & ~flag                             # (the outline band is only read here, never written)
        for sigma in HOLE_SIGMAS:
            est, den = _smooth_estimate(vals, src, sigma)
            ok = todo & (den >= HOLE_MIN_SUPPORT)
            if ok.any():
                out[ok] = np.clip(np.rint(est[ok]), 0, 255).astype(np.uint8)
                todo &= ~ok
            if not todo.any():
                break
        if not todo.any():
            break
    if todo.sum() == flag.sum():                    # nothing estimable: stamp the donor exactly as it is
        return patch, 0, int(flag.sum())
    if todo.any():                                  # flagged but no support: transparent, and counted
        out[todo, 3] = 0
    return out, int((flag & ~todo).sum()), int(todo.sum())


_LABEL_MASK_FILE = Path(__file__).with_name("label_corner_masks.json")   # measured per class in a8/t4_label_masks.py
_LABEL_MASKS: dict | None = None


def _label_corner_mask(cls: str | None, shape: tuple[int, int]) -> np.ndarray | None:
    """Corner of a tile where THIS class' original cells carry the purple label (measured over the class' cells: the
    share of cells with hue 270-320 / sat > 0.4 in tile rows 0..45 and x 0..140, share > 0.5, dilated 3 px).  Given
    only to the classes whose donor has flagged pixels inside it (`use` in that file).  Coordinates are tile
    coordinates, the same crop _stamped_patch assembles in."""
    global _LABEL_MASKS
    if cls is None:
        return None
    if _LABEL_MASKS is None:
        try:
            _LABEL_MASKS = json.loads(_LABEL_MASK_FILE.read_text(encoding="utf-8")).get("classes", {})
        except (OSError, ValueError):
            _LABEL_MASKS = {}                       # no measurement file: no label masks
    d = _LABEL_MASKS.get(cls)
    if not d or not d.get("use"):
        return None
    m = np.zeros((shape[0], shape[1]), dtype=bool)
    for x0, y0, x1, y1 in d.get("rects", []):
        if x0 < 0 or y0 < 0 or x0 >= shape[1] or y0 >= shape[0]:
            continue
        m[y0:min(y1 + 1, shape[0]), x0:min(x1 + 1, shape[1])] = True
    return m if m.any() else None


def _stamped_patch_counted(base: np.ndarray, src: np.ndarray, da: np.ndarray, cont_ok: np.ndarray, cont_a: np.ndarray,
                           holes_t: np.ndarray | None, fill: np.ndarray | None, ty: np.ndarray, tx: np.ndarray,
                           unk: np.ndarray, label_mask: np.ndarray | None = None) -> tuple[np.ndarray, int, int]:
    """The donor patch as frame_donor_fill writes it, at EVERY footprint pixel (not only at the pixels of the stage-1
    box mask): verified donor colours, unknown donor pixels by the same widest-scale estimate the CLEAR path uses,
    the part's own hole pixels by what was really written (EDGE_CONTINUE first), plus the donor's own alpha."""
    if STAMP_DONOR_AS_IS:                                           # AGENT9 Task 2: the donor exactly as stored.
        return np.dstack((base.copy(), da.copy())), 0, 0           # base/da are the entry RGB/alpha at every footprint
        # pixel (siblings.py:1218-1223); everything that would have been estimated or continued stays unwritten, and
        # the speckle repair is not applied either - it would paint estimated colours into exactly those pixels.
    if (~src).any():
        est, _den = _smooth_estimate(base, src, HOLE_SIGMAS[-1])
        rgb = np.where(src[..., None], base, np.clip(np.rint(est), 0, 255).astype(np.uint8))
    else:
        rgb = base.copy()
    if holes_t is not None and fill is not None and holes_t.any():
        rgb[holes_t] = np.clip(np.rint(fill[ty[unk], tx[unk]]), 0, 255).astype(np.uint8)
    a = da.copy()
    if cont_ok.any():
        a[cont_ok] = cont_a[cont_ok]
    patch = np.dstack((rgb, a))
    rep = ns = 0
    if DONOR_SPECKLE_REPAIR:                                   # every donor that is stamped is checked (Task 4.1),
        patch, rep, ns = _repair_donor_speckle(patch, label_mask)   # the label corner is an extra flag (Task 4.3)
    return patch, rep, ns


def _stamped_patch(base: np.ndarray, src: np.ndarray, da: np.ndarray, cont_ok: np.ndarray, cont_a: np.ndarray,
                   holes_t: np.ndarray | None, fill: np.ndarray | None, ty: np.ndarray, tx: np.ndarray,
                   unk: np.ndarray, label_mask: np.ndarray | None = None) -> np.ndarray:
    """The patch alone; the counts are for the caller that reports what was repaired."""
    return _stamped_patch_counted(base, src, da, cont_ok, cont_a, holes_t, fill, ty, tx, unk, label_mask)[0]


def _bbox_str(mask: np.ndarray) -> str:
    """'x1,y1,x2,y2' around the pixels of a bool mask, '' when it is empty. Measurement aid: stage2 records it per
    stamped cell, so a census can tell whether a leftover pixel lies inside the cell's own area or outside it."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if not ys.size:
        return ""
    return f"{int(xs.min())},{int(ys.min())},{int(xs.max())},{int(ys.max())}"


def _size(r: Rect) -> tuple[int, int]:
    return r[2] - r[0] + 1, r[3] - r[1] + 1


def _crop(a: np.ndarray, r: Rect) -> np.ndarray:
    return a[r[1]:r[3] + 1, r[0]:r[2] + 1]


def _contains(r: Rect, x1: int, y1: int, x2: int, y2: int) -> bool:
    return r[0] <= x1 and r[1] <= y1 and r[2] >= x2 and r[3] >= y2


def _removed_enough(changed_px: float, ink_px: float) -> bool:
    """Did the fill remove what there was to remove? (False = the siblings carry the same text.)"""
    if ink_px < MIN_INK_PX:
        return True                                         # nothing to remove in this part
    return changed_px >= min(MIN_CHANGED_PX, MIN_CHANGED_INK_FRAC * ink_px)


def _delta_e_p95(a: np.ndarray, b: np.ndarray) -> float:
    la = cv2.cvtColor(a.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    lb = cv2.cvtColor(b.reshape(-1, 1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    return float(np.percentile(np.sqrt(((la - lb) ** 2).sum(axis=2)), 95))


def _smooth_estimate(values: np.ndarray, known: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Normalised Gaussian average of the known pixels. Returns (estimate float32 HxWx3, weight)."""
    k = known.astype(np.float32)
    num = cv2.GaussianBlur(values.astype(np.float32) * k[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(k, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)[..., None], den


# ----------------------------------------------------------------------------- main

def find_siblings(rgb: np.ndarray, alpha: np.ndarray, tile: Rect, tiles: list[Rect],
                  zone: np.ndarray) -> tuple[list[Rect], dict]:
    """Tiles that qualify as siblings of ``tile`` (shape and colour gate) and gate statistics."""
    zone_t = cv2.dilate(_crop(zone, tile).astype(np.uint8), np.ones((2 * ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
    a_t = _crop(alpha, tile)
    sibs: list[Rect] = []
    stats = {"same_size_tiles": 0, "alpha_rejected": 0, "colour_rejected": 0, "gate_pixels_min": 10 ** 9}
    for s in tiles:
        if s == tile or abs(_size(s)[0] - _size(tile)[0]) > SIZE_TOL_PX or abs(_size(s)[1] - _size(tile)[1]) > SIZE_TOL_PX:
            continue
        stats["same_size_tiles"] += 1
        a_s = _crop(alpha, s)
        if a_s.shape != a_t.shape or (np.abs(a_s.astype(np.int16) - a_t.astype(np.int16)) <= ALPHA_SAME_LEVEL).mean() < ALPHA_SAME_FRAC:
            stats["alpha_rejected"] += 1
            continue
        zone_s = cv2.dilate(_crop(zone, s).astype(np.uint8), np.ones((2 * ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
        use = (a_t > TILE_ALPHA_LEVEL) & ~zone_t & ~zone_s
        stats["gate_pixels_min"] = min(stats["gate_pixels_min"], int(use.sum()))
        if int(use.sum()) < MIN_GATE_PIXELS:
            stats["colour_rejected"] += 1
            continue
        c_t, c_s = _crop(rgb, tile)[use], _crop(rgb, s)[use]
        agree = float((np.abs(c_t.astype(np.int16) - c_s.astype(np.int16)).max(axis=1) <= GATE_LEVEL).mean())
        if agree < GATE_AGREE_MIN:
            stats["colour_rejected"] += 1
            continue
        sibs.append(s)
    if stats["gate_pixels_min"] == 10 ** 9:
        stats["gate_pixels_min"] = 0
    return sibs, stats


def _fill_tile(rgb: np.ndarray, alpha: np.ndarray, region_mask: np.ndarray, zone: np.ndarray,
               tiles: list[Rect], tile: Rect, bank: "SiblingBank | None", source_image: str,
               region: int, body_mask: np.ndarray | None = None) -> SiblingResult | SiblingMiss:
    """Fill ``region_mask`` (lies inside ``tile``) from the sibling tiles and the bank."""
    ys, xs = np.nonzero(region_mask)
    body_here = np.zeros(len(ys), bool) if body_mask is None else np.asarray(body_mask, dtype=bool)[ys, xs]
    if body_here.any():                                    # the frame's outline is shared by all cells and is never text
        a_tile = _crop(alpha, tile) > TILE_ALPHA_LEVEL
        edge = cv2.distanceTransform(np.pad(a_tile, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        body_here &= edge[ys - tile[1], xs - tile[0]] > BODY_EDGE_MARGIN_PX
    sibs, gate = find_siblings(rgb, alpha, tile, tiles, zone)
    zone_t = _crop(zone, tile)
    entry = bank.match(rgb, alpha, tile, zone_t) if bank is not None else None
    meta = {"sibling_tile": f"{tile[0]},{tile[1]}", "sibling_count": len(sibs), **{f"sibling_{k}": v for k, v in gate.items()}}
    if entry is not None:
        meta["sibling_entry_id"] = entry.entry_id
        meta["sibling_entry_known_frac"] = round(float(entry.known[zone_t].mean()), 4) if zone_t.any() else 0.0
    if len(sibs) < MIN_SIBLINGS and entry is None:
        return SiblingMiss("too_few_siblings", meta)

    h, w = tile[3] - tile[1] + 1, tile[2] - tile[0] + 1
    ty, tx = ys - tile[1], xs - tile[0]
    cands = [rgb[ys, xs].astype(np.int16)]                  # candidate 0 = the target itself
    for s_ in sibs:
        cands.append(rgb[ty + s_[1], tx + s_[0]].astype(np.int16))
    V = np.stack(cands)                                     # N, n, 3
    N = V.shape[0]
    agree = np.abs(V[:, None] - V[None]).max(axis=-1) <= VOTE_TOL      # N, N, n
    support = agree.sum(axis=1)                             # N, n  (includes itself)
    certain = (support.min(axis=0) == N) if N >= 2 else np.zeros(V.shape[1], bool)   # all cells agree

    if entry is not None:
        e_val = entry.rgb[ty, tx].astype(np.int16)
        e_known = entry.known[ty, tx]
        e_shared = entry.shared[ty, tx] & ~e_known
    else:
        e_val = V[0]
        e_known = np.zeros(V.shape[1], bool)
        e_shared = np.zeros(V.shape[1], bool)

    # smooth background estimate from certain pixels, the bank's known pixels and the target's ring
    tile_rgb = _crop(rgb, tile)
    known = np.zeros((h, w), bool)
    known[ty[certain], tx[certain]] = True
    ring = ~zone_t & (_crop(alpha, tile) > TILE_ALPHA_LEVEL)
    known |= ring
    est_vals = tile_rgb.copy()
    if entry is not None:
        known[ty[e_known], tx[e_known]] = True
        est_vals[ty[e_known], tx[e_known]] = e_val[e_known].astype(np.uint8)
    est_img, den = _smooth_estimate(est_vals, known, SMOOTH_SIGMA)
    est = est_img[ty, tx]                                   # n, 3
    est_ok = den[ty, tx] > 0.02
    dist = np.abs(V.astype(np.float32) - est[None]).max(axis=-1)       # N, n
    # Ink that all cells share (a header label, a glyph at the same place) is "certain" but is not background:
    # take it out of the estimate, otherwise it bleeds into the neighbourhood (and hides itself).
    ink_c = certain & est_ok & (dist[0] > INK_FAR)
    kept_ink_t = np.zeros((h, w), bool)
    kept_ink_t[ty[ink_c], tx[ink_c]] = True
    if ink_c.any():
        known &= ~kept_ink_t
        est_img, den = _smooth_estimate(est_vals, known, SMOOTH_SIGMA)
        est = est_img[ty, tx]
        est_ok = den[ty, tx] > 0.02
        dist = np.abs(V.astype(np.float32) - est[None]).max(axis=-1)

    ink_px = int((est_ok & (dist[0] > INK_FAR)).sum())      # pixels of the target that stand out from the background
    meta["sibling_ink_px"] = ink_px

    # choose per pixel: highest support, ties by closeness to the estimate
    score = support.astype(np.float32) * np.where(est_ok, SUPPORT_WEIGHT, 1000.0)[None] - np.where(est_ok[None], dist, 0.0)
    best = score.argmax(axis=0)
    cols = np.arange(V.shape[1])
    best_support = support[best, cols]
    pick = V[best, cols]
    members = agree[best, :, cols].T                        # N, n: who agrees with the pick
    cluster_mean = (V * members[..., None]).sum(axis=0) / np.maximum(members.sum(axis=0), 1)[:, None]
    value = np.rint(cluster_mean).astype(np.int16)
    # Text glow is an additive halo that differs from sibling to sibling and fades out over many levels: agreement
    # between two siblings does not prove "background" (two faint halos can agree). Where the smooth estimate is
    # known, the candidate CLOSEST to it is taken, and only if it is within GLOW_TOL; otherwise the pixel is a hole
    # and gets the smooth estimate instead of a ghost. Without an estimate the vote by support is used.
    arg = dist.argmin(axis=0)
    dmin = dist[arg, cols]
    closest = V[arg, cols]
    glow_ok = est_ok & (dmin <= GLOW_TOL)
    support_ok = ~est_ok & (best_support >= 2)
    far = est_ok & (dist[0] > INK_FAR)                       # the target's own pixel stands out from the background
    value = np.where(glow_ok[:, None], closest, np.where((best_support == 1)[:, None], pick, value))
    # What ALL cells share stays as it is (e.g. a header label) - except inside a body box: there it is text
    # (the same glyph at the same place in every cell, e.g. a final "?") and is treated like text.
    decided = glow_ok | support_ok | (certain & ~(far & body_here))
    dsel = np.where(glow_ok, dmin, dist[best, cols])

    # Halo guard: a voted pixel right next to a hole that is not shared by all cells and is not
    # very close to the smooth estimate may still carry the faint edge of a glyph: make it a hole too.
    holes_flat = ~decided
    hmap = np.zeros((h, w), np.uint8)
    hmap[ty[holes_flat], tx[holes_flat]] = 1
    near_hole = (cv2.dilate(hmap, np.ones((3, 3), np.uint8)) > 0)[ty, tx]
    halo = near_hole & decided & ~certain & est_ok & (dsel > HALO_TOL)
    voted_ok = decided & ~halo

    # bank pixels: verified background wins; ink the frame itself carries is kept when the target shows it too
    shared_keep = e_shared & ~body_here & (np.abs(V[0] - e_val).max(axis=-1) <= VOTE_TOL)
    use_entry = e_known
    final_decided = voted_ok | use_entry | shared_keep
    final_value = np.where(use_entry[:, None], e_val, np.where(shared_keep[:, None], V[0], value))

    # learn (before the accept tests, so that a refused tile still teaches the bank what its vote verified)
    if bank is not None and bank.learn and len(sibs) >= MIN_SIBLINGS:
        changed_vote = float((np.abs(np.where(voted_ok[:, None], value, V[0]) - V[0]).max(axis=-1) > CHANGED_LEVEL).mean())
        if _removed_enough(changed_vote * len(ys), float(ink_px)):                # not "same text everywhere"
            k_new = np.zeros((h, w), bool)
            sh_new = np.zeros((h, w), bool)
            val_tile = tile_rgb.copy()
            good = (glow_ok | support_ok) & ~halo
            k_new[ty[good], tx[good]] = True
            val_tile[ty[good], tx[good]] = np.clip(value[good], 0, 255).astype(np.uint8)
            sh = certain & far & ~body_here
            sh_new[ty[sh], tx[sh]] = True
            val_tile[ty[sh], tx[sh]] = V[0][sh].astype(np.uint8)
            k_new |= ring                                   # outside every text zone: verified by the colour gate
            bank.add(_crop(alpha, tile), val_tile, k_new, sh_new, source_image, region)

    out_rgb = rgb.copy()
    out_rgb[ys[final_decided], xs[final_decided]] = np.clip(final_value[final_decided], 0, 255).astype(np.uint8)
    holes_flat = ~final_decided
    voted = np.zeros(region_mask.shape, bool)
    voted[ys[final_decided], xs[final_decided]] = True
    holes = np.zeros(region_mask.shape, bool)
    holes[ys[holes_flat], xs[holes_flat]] = True
    hole_frac = float(holes_flat.mean())
    changed = float((np.abs(out_rgb[ys, xs].astype(np.int16) - rgb[ys, xs].astype(np.int16)).max(axis=-1) > CHANGED_LEVEL).mean())
    meta.update({"sibling_voted_frac": round(1.0 - hole_frac, 4), "sibling_hole_frac": round(hole_frac, 4),
                 "sibling_changed_frac": round(changed, 4), "sibling_certain_frac": round(float(certain.mean()), 4),
                 "sibling_bank_frac": round(float(use_entry.mean()), 4)})
    if not _removed_enough(changed * len(ys), float(ink_px)):
        return SiblingMiss("sibling_same_text", meta)         # nothing removed: siblings carry the same text
    if hole_frac > MAX_HOLE_FRAC:
        return SiblingMiss("too_many_holes", meta)

    if holes.any():                                          # holes: smooth multi-scale estimate from clean decided pixels
        voted_t = voted[tile[1]:tile[3] + 1, tile[0]:tile[2] + 1]
        holes_t = holes[tile[1]:tile[3] + 1, tile[0]:tile[2] + 1]
        known2 = (voted_t | ring) & ~holes_t & ~kept_ink_t
        # The fading tail of the glow lies right next to the holes: it must not feed the fill (that is the "ghost").
        dist_hole = cv2.distanceTransform((~holes_t).astype(np.uint8), cv2.DIST_L2, 3)
        guarded = known2 & (dist_hole > HOLE_GUARD_PX)
        src = guarded if guarded.sum() >= 50 else known2
        base = _crop(out_rgb, tile)
        fill = np.zeros((h, w, 3), np.float32)
        todo = holes_t.copy()
        for sigma in HOLE_SIGMAS:                            # smallest scale with enough support wins
            est2, den2 = _smooth_estimate(base, src, sigma)
            ok = todo & (den2 >= HOLE_MIN_SUPPORT)
            fill[ok] = est2[ok]
            todo &= ~ok
        est2, den2 = _smooth_estimate(base, src, HOLE_SIGMAS[-1])
        last = todo & (den2 > 0.02)
        fill[last] = est2[last]
        todo &= ~last
        use = holes_t & ~todo
        patch = _crop(out_rgb, tile)
        patch[use] = np.clip(np.rint(fill[use]), 0, 255).astype(np.uint8)
        if todo.any():                                       # no known pixel anywhere near: Telea
            fixed = cv2.inpaint(np.ascontiguousarray(patch), todo.astype(np.uint8), 3, cv2.INPAINT_TELEA)
            patch[todo] = fixed[todo]
    return SiblingResult(out_rgb, alpha.copy(), voted, holes, meta)


def sibling_fill(rgb: np.ndarray, alpha: np.ndarray, region_mask: np.ndarray, zone_mask: np.ndarray | None = None,
                 tiles: list[Rect] | None = None, bank: "SiblingBank | None" = None,
                 source_image: str = "", region: int = 0,
                 body_mask: np.ndarray | None = None) -> SiblingResult | SiblingMiss:
    """Fill ``region_mask`` from the sibling tiles and the bank.

    ``body_mask``: pixels of the text (body) boxes. Ink that all cells share is kept only outside of
    it (frame labels such as a header); inside it identical glyphs are text and are removed.

    ``zone_mask``: union of all text masks of the image (defaults to ``region_mask``); it tells the
    colour gate where text may be. With ``bank`` a lone tile can be filled from remembered frames, and
    (bank.learn) the verified background pixels are remembered for later images.

    A region may cover several tiles (stage 2 merges boxes closer than 2*region_merge_px, and stacked
    tiles touch): it is split per tile and every part is filled on its own. All parts must succeed,
    otherwise the region is refused, so a region is never half cleaned. Region pixels that lie on no
    tile (transparent area) are left as they are; if they are more than MAX_OFF_TILE_FRAC of the
    region the mask does not belong to this sprite sheet and the region is refused (``no_tile``)."""
    region_mask = np.asarray(region_mask, dtype=bool)
    if not region_mask.any():
        return SiblingMiss("empty_mask")
    zone = region_mask if zone_mask is None else (np.asarray(zone_mask, dtype=bool) | region_mask)
    tiles = find_tiles(alpha) if tiles is None else tiles
    parts: list[tuple[Rect, np.ndarray]] = []
    total = int(region_mask.sum())
    covered = 0
    for t in tiles:
        sub = np.zeros_like(region_mask)
        sub[t[1]:t[3] + 1, t[0]:t[2] + 1] = region_mask[t[1]:t[3] + 1, t[0]:t[2] + 1]
        n = int(sub.sum())
        if n:
            # a pixel on two overlapping tiles belongs to the smaller one
            parts.append((t, sub))
            covered += n
    def _no_tile(off: float) -> SiblingMiss:
        vis = float((alpha[region_mask] > TILE_ALPHA_LEVEL).mean())
        biggest = max((_size(t)[0] * _size(t)[1] for t in tiles), default=0)
        return SiblingMiss("no_tile", {"sibling_tiles_in_image": len(tiles), "sibling_off_tile_frac": round(off, 4),
                                       "sibling_region_visible_frac": round(vis, 4), "sibling_biggest_tile_px": biggest,
                                       "sibling_region_px": total})
    if not parts:
        return _no_tile(1.0)
    # make parts disjoint (overlapping tile rects): smaller tile first, pixels taken once
    parts.sort(key=lambda p: _size(p[0])[0] * _size(p[0])[1])
    taken = np.zeros_like(region_mask)
    disjoint: list[tuple[Rect, np.ndarray]] = []
    for t, sub in parts:
        sub = sub & ~taken
        if sub.any():
            disjoint.append((t, sub))
            taken |= sub
    off = 1.0 - float(taken.sum()) / total
    if off > MAX_OFF_TILE_FRAC:
        return _no_tile(off)
    results: list[tuple[np.ndarray, SiblingResult]] = []
    failed: list[tuple[np.ndarray, SiblingMiss]] = []
    for t, sub in disjoint:
        r = _fill_tile(rgb, alpha, sub, zone, tiles, t, bank, source_image, region, body_mask)
        if isinstance(r, SiblingMiss):
            failed.append((sub, r))
        else:
            results.append((sub, r))
    skipped_px = 0
    for sub, miss in failed:
        # a sliver of the region (a few pixels of a neighbouring tile) must not veto the whole region: it stays as it is
        if results and int(sub.sum()) <= MAX_SKIP_PART_FRAC * total:
            skipped_px += int(sub.sum())
            continue
        miss.meta = {**miss.meta, "sibling_parts": len(disjoint), "sibling_off_tile_frac": round(off, 4)}
        return miss
    if not results:
        return SiblingMiss("no_tile", {"sibling_tiles_in_image": len(tiles), "sibling_off_tile_frac": round(off, 4)})
    for _sub, r in results:
        r.meta["sibling_skipped_px"] = skipped_px
    if len(results) == 1:
        results[0][1].meta["sibling_parts"] = 1
        results[0][1].meta["sibling_off_tile_frac"] = round(off, 4)
        return results[0][1]
    out_rgb = rgb.copy()
    voted = np.zeros(region_mask.shape, bool)
    holes = np.zeros(region_mask.shape, bool)
    for sub, r in results:
        out_rgb[sub] = r.rgb[sub]
        voted |= r.voted & sub
        holes |= r.holes & sub
    w = np.array([int(sub.sum()) for sub, _ in results], float)
    w /= w.sum()

    def avg(key: str) -> float:
        return round(float(sum(wi * float(r.meta.get(key, 0.0)) for wi, (_, r) in zip(w, results))), 4)

    ids = [r.meta["sibling_entry_id"] for _, r in results if r.meta.get("sibling_entry_id")]
    meta = {"sibling_parts": len(results), "sibling_off_tile_frac": round(off, 4), "sibling_skipped_px": skipped_px,
            "sibling_count": min(int(r.meta["sibling_count"]) for _, r in results),
            "sibling_voted_frac": avg("sibling_voted_frac"), "sibling_hole_frac": avg("sibling_hole_frac"),
            "sibling_changed_frac": avg("sibling_changed_frac"), "sibling_certain_frac": avg("sibling_certain_frac"),
            "sibling_bank_frac": avg("sibling_bank_frac")}
    if ids:
        meta["sibling_entry_id"] = "+".join(dict.fromkeys(ids))
    return SiblingResult(out_rgb, alpha.copy(), voted, holes, meta)


# ----------------------------------------------------------------------------- frame donor (method FRAME_DONOR)

MAX_DONOR_GUESS_TILE_FRAC = 0.06   # frame donor: pixels inside the donor but unknown may be estimated up to this share of the tile
CLEAR_ALPHA_ABOVE_DONOR = True     # frame donor: region pixels above the (label-free) donor get alpha 0
OVERLAY_FULL_TILE = True           # frame donor: the donor's own alpha decides the silhouette of the stamped area instead of the cell's mask edge
EDGE_CONTINUE = True               # frame donor: an unknown strip of the donor (its top edge was covered by the label) is filled by continuing the edge profile horizontally from the nearest known pixel of the same row, instead of blurring it
EDGE_CONTINUE_PX = 32              # how far the profile reaches: measured distance to the nearest known pixel in the same donor row - per row 4..11 (the rows that really carry the frame edge) p50 11..18, p90 19..25, max 26..51; rows 0..2 need 33..79 and stay with the smoothing
EDGE_CONTINUE_TIE_PX = 2           # a known pixel on the left may win over the right one only if it is this much closer
STAMP_DONOR_AS_IS = True           # AGENT9 Task 2: the stamped patch is the bank entry RGBA EXACTLY as stored - inside the footprint an alpha-0 donor pixel stays alpha 0 (its RGB is irrelevant), no EDGE_CONTINUE alpha copy, no interior estimate, no hole fill, no guessed pixels. Measured (a9/t1_variants_out.txt): this removes 100 % of |A| = the 519,674 result pixels that were opaque although the donor had alpha 0 there (the dashed streaks above the rim and the smears at the left/right edge). False = the old patch, bit-exact (siblings.py.bak_agent9_stampasis). Gates, alignment, MAX_DONOR_GUESS_TILE_FRAC and the write step are untouched: the guess accounting still runs, it only does not paint.
CLEAR_CELL_OUTSIDE_DONOR = True    # class donor map: the donor REPLACES the cell - every pixel of this region's own area that lies inside the tile but outside the donor footprint (its purple label text and glow, its drop shadow) gets alpha 0 instead of keeping the original pixels. Needs frame_donor_fill(own_extent=...): without it the old behaviour stays, because stage2 writes only the stage-1 box mask and the label pixels of the cell are not in it.
KEEP_CELL_ALPHA_IN_BODY = False     # frame donor: inside the donor's own body box the cell's alpha wins over the donor's, because the donor has only glow there (measured: 262..324 px per cell of the frame outline become semi-transparent when the donor alpha is pasted, 0 px when the cell alpha is kept; the haze rows are 15..22 = the top edge and its corner arcs)
ALIGN_EXTRA_FRAC = 0.12      # visible pixels of either side outside the overlap (the crop difference itself) may be this share of the tile

# What decides is the ASSET (the frame), not the size of the crop: the same asset is cropped 264x82 or 270x88
# (a few glow columns on the right) and its approved donors are 264x71 or 270x77 (no label above the frame).
# Measured (~/cleanup_compare/AGENT_NOTES2.md, a2/t1_profile.py, a2/t1_solid.py, a2/t1_amad.py, a2/t1_cover.py):
#   alpha levels of these frames are quantised: glow 51/102/153/204, solid body 253/254/255 -> CORE_ALPHA_LEVEL sits
#   in the empty band between them (1..2 % of the pixels lie in 211..252);
#   the frame body is the contiguous run of core rows/columns reaching BODY_FRAC of the densest row (for a 270x88
#   cell: label rows 5..113 core px, frame rows 191..259 core px) -> body (6,15,253,79);
#   body sizes of the same asset differ by at most 2 px (264x82/270x88 cells, 264x71/270x77 donors);
#   with the bodies aligned, a true donor covers 0.9993..1.0000 of its core in the cell (wrong shapes <= 0.26);
#   colour distance on the rim ring: 0.0 (right colour variant), 5.0 (near variant), >= 85 (other colour variant);
#   region pixels left outside the donor rectangle: 0 px in 86 of 90 measured parts, 38..72 px (0.4..0.7 %) in 4.
CORE_ALPHA_LEVEL = 230             # solid frame pixels only (glow band ends at 204, body starts at ~253)
BODY_FRAC = 0.5                    # share of the densest core row/column that still counts as the frame body
ASSIGNED_BODY_TOL_PX = 2           # measured spread of the frame body of one asset
ASSIGNED_ALIGN_PX = 3              # search window around the body-bbox anchor (anchor is 0..2 px off the best shift)
ASSIGNED_CORE_FIT_MIN = 0.95       # share of the donor core the cell core must cover (true donors >= 0.9993)
ASSIGNED_RIM_PX = 4                # colour ring: core pixels this close to the frame silhouette
ASSIGNED_SIDE_OUT_PX = 2            # region pixels beside the donor crop: a strip of at most this width may cross
ASSIGNED_ALIGN_OV_SLACK = 0.02      # shifts that lose up to this share of the best body overlap stay in the race
ASSIGNED_ALIGN_SAMPLE_PX = 3        # pixels this close to a cell silhouette edge take part in the alignment test

# --- direct class donor (~/cleanup_compare/AGENT_TASK5): one approved donor per ground-truth class.
# class_donor_map.json (written by ~/cleanup_compare/a5/t1_class_donors.py) maps every cell to its class and every
# class to ONE bank entry. Default off (CLASS_DONOR_MAP = None) keeps the group/family behaviour of before.
CLASS_DONOR_MAP = None              # Path | None, set by stage2 --class-donor-map
_CLASS_DONOR: dict = {"path": None, "cells": {}, "classes": {}}


def load_class_donor_map(path) -> dict:
    """Read the class -> donor map once per process. Without a path nothing is read and every lookup returns None."""
    global CLASS_DONOR_MAP, _CLASS_DONOR
    CLASS_DONOR_MAP = None if path is None else Path(path).expanduser()
    _CLASS_DONOR = {"path": CLASS_DONOR_MAP, "cells": {}, "classes": {}}
    if CLASS_DONOR_MAP is None:
        return _CLASS_DONOR
    if not CLASS_DONOR_MAP.is_file():
        raise FileNotFoundError(f"class donor map not found: {CLASS_DONOR_MAP}")
    data = json.loads(CLASS_DONOR_MAP.read_text(encoding="utf-8"))
    _CLASS_DONOR["classes"] = {k: v for k, v in (data.get("classes") or {}).items()}
    _CLASS_DONOR["cells"] = {f"{c['image']}#r{int(c['region'])}": c["class"] for c in (data.get("cells") or [])}
    return _CLASS_DONOR


def class_of_cell(source_image: str, region: int) -> str | None:
    return _CLASS_DONOR["cells"].get(f"{source_image}#r{int(region)}")


def class_donor_id(cls: str | None) -> str | None:
    if not cls:
        return None
    return (_CLASS_DONOR["classes"].get(cls) or {}).get("donor")


def class_donor_ids(cls: str | None) -> list[str]:
    """The donor entries of a class in the order they may be tried: the canonical donor first, then the entries the map
    measured as needed for cells the previous donor cannot align at all (two crop families in one class). A class
    without a donor (ground truth "ohne Spender") yields an empty list, so its cells are omitted."""
    if not cls:
        return []
    v = _CLASS_DONOR["classes"].get(cls) or {}
    ids: list[str] = []
    for eid in [v.get("donor")] + [c.get("entry") for c in (v.get("cover") or [])]:
        if isinstance(eid, str) and eid and eid not in ids:
            ids.append(eid)
    return ids


def _core_of(alpha: np.ndarray) -> np.ndarray:
    """Solid frame pixels: no glow band, no antialiased edge."""
    return np.asarray(alpha) > CORE_ALPHA_LEVEL


def _body_bbox(core: np.ndarray, frac: float = BODY_FRAC) -> Rect:
    """x0, y0, x1, y1 (inclusive) of the contiguous core rows/columns that form the frame body."""
    rows, cols = core.sum(axis=1), core.sum(axis=0)
    if not rows.any() or not cols.any():
        return (0, 0, -1, -1)
    r, c = int(np.argmax(rows)), int(np.argmax(cols))
    lim_r, lim_c = frac * rows.max(), frac * cols.max()
    y0 = y1 = r
    x0 = x1 = c
    while y0 > 0 and rows[y0 - 1] >= lim_r:
        y0 -= 1
    while y1 < len(rows) - 1 and rows[y1 + 1] >= lim_r:
        y1 += 1
    while x0 > 0 and cols[x0 - 1] >= lim_c:
        x0 -= 1
    while x1 < len(cols) - 1 and cols[x1 + 1] >= lim_c:
        x1 += 1
    return (x0, y0, x1, y1)


def _body_only(core: np.ndarray, body: Rect) -> np.ndarray:
    """The core inside the frame body: everything outside it (the label pill above the frame, corner glow) is zeroed."""
    out = np.zeros_like(core)
    if body[2] < body[0] or body[3] < body[1]:
        return out
    out[body[1]:body[3] + 1, body[0]:body[2] + 1] = core[body[1]:body[3] + 1, body[0]:body[2] + 1]
    return out


def _run_limit(mask: np.ndarray) -> int:
    """Length of the longest run of True in a 1-D boolean mask."""
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def _rim_ring(body_core: np.ndarray) -> np.ndarray:
    """Body pixels within ASSIGNED_RIM_PX of the OUTER silhouette: the frame's own outline. Holes (text, inner shading)
    are filled first so their edges are not part of the outline, and the distance transform runs on a canvas padded by
    one empty row/column - a crop completely filled by the asset has no zero pixel to measure against, its edge is the
    crop border."""
    if not body_core.any():
        return body_core
    filled = body_core.astype(np.uint8)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 2, thickness=cv2.FILLED)
    pad = np.zeros((filled.shape[0] + 2, filled.shape[1] + 2), np.uint8)
    pad[1:-1, 1:-1] = filled
    return body_core & (cv2.distanceTransform(pad, cv2.DIST_L2, 3)[1:-1, 1:-1] <= ASSIGNED_RIM_PX)


class _TileAlign:
    """Puts a donor's frame body onto a cell's frame body (tile coordinate = donor coordinate + shift).

    Stage 1 narrows the shifts around the body-corner difference to those whose body overlap reaches
    ASSIGNED_CORE_FIT_MIN and stays within ASSIGNED_ALIGN_OV_SLACK of the best one: measured on real cells, the true
    alignment loses 0.04..0.27 % of the maximum body overlap, so a generous slack keeps it and the 1 px shifts that
    merely gain a few overlap pixels are dropped as well.
    Stage 2 picks the shift with the smallest ALPHA mismatch outside the text zones (a cell's own label is never in the
    donor, so zone pixels must not count). Measured on the 270x88 / 264x82 cells and their 270x77 / 264x71 donors: the
    winning shift has 0 alpha disagreements and a rim colour median of 0.0, every 1 px-off shift agrees on the body but
    disagrees on 418..648 alpha pixels and lifts the rim median to 3.0..16.0. The comparison runs on a sample (pixels
    within 3 px of a silhouette edge plus a coarse grid over the body) because the bank search scores many donors.
    Both masks are the frame body only (`_body_only`), so a cell's label pixels take no part in the search."""

    def __init__(self, alpha: np.ndarray, zd: np.ndarray, core: np.ndarray, body: Rect) -> None:
        self.alpha, self.zd, self.core, self.body = alpha, zd, core, body
        self.th, self.tw = alpha.shape
        vis = (alpha > TILE_ALPHA_LEVEL).astype(np.uint8)
        k = np.ones((2 * ASSIGNED_ALIGN_SAMPLE_PX + 1,) * 2, np.uint8)
        band = (cv2.dilate(vis, k) > 0) & (cv2.dilate(1 - vis, k) > 0)
        grid = np.zeros(alpha.shape, bool)
        if body[2] > body[0] and body[3] > body[1]:
            grid[body[1]:body[3] + 1:3, body[0]:body[2] + 1:3] = True
        self.ry, self.rx = np.nonzero(band | (grid & (vis > 0)))
        self.av = alpha[self.ry, self.rx].astype(np.int16)
        self.nz = ~zd[self.ry, self.rx]

    def align(self, dcore: np.ndarray, dbody: Rect, dalpha: np.ndarray,
              rng: int = ASSIGNED_ALIGN_PX, fit_min: float = ASSIGNED_CORE_FIT_MIN,
              slack: float = ASSIGNED_ALIGN_OV_SLACK) -> tuple[int, int, float]:
        """Returns (shift_x, shift_y, fit) with fit = covered share of the donor body core; (0, 0, 0.0) if no shift reaches fit_min."""
        dh, dw = dcore.shape
        n_d = int(dcore.sum())
        if n_d == 0:
            return 0, 0, 0.0
        cand: list[tuple[int, int, int]] = []
        ov_max = 0
        for sy in range(self.body[1] - dbody[1] - rng, self.body[1] - dbody[1] + rng + 1):
            ty0, ty1 = max(0, sy), min(self.th, dh + sy)
            if ty1 <= ty0:
                continue
            for sx in range(self.body[0] - dbody[0] - rng, self.body[0] - dbody[0] + rng + 1):
                tx0, tx1 = max(0, sx), min(self.tw, dw + sx)
                if tx1 <= tx0:
                    continue
                ov = int((self.core[ty0:ty1, tx0:tx1] & dcore[ty0 - sy:ty1 - sy, tx0 - sx:tx1 - sx]).sum())
                if ov < fit_min * n_d:
                    continue
                cand.append((ov, sx, sy))
                ov_max = max(ov_max, ov)
        if not cand:
            return 0, 0, 0.0
        best: tuple[tuple[int, int, int], int, int, int] | None = None
        for ov, sx, sy in cand:
            if ov < ov_max * (1.0 - slack):
                continue
            dy, dx = self.ry - sy, self.rx - sx
            ok = (dy >= 0) & (dy < dh) & (dx >= 0) & (dx < dw) & self.nz
            mism = 0
            if ok.any():
                mism = int((np.abs(self.av[ok] - dalpha[dy[ok], dx[ok]].astype(np.int16)) > ALPHA_SAME_LEVEL).sum())
            key = (mism, -ov, -(abs(sx) + abs(sy)))
            if best is None or key < best[0]:
                best = (key, sx, sy, ov)
        _key, sx, sy, ov = best
        return sx, sy, ov / n_d


def _rej() -> dict:
    return {"body": 0, "shape": 0, "alpha": 0, "px": 0, "colour": 0, "px_min": None, "med_min": None}


def _score_donor(a: "BankMatch", tr: np.ndarray, al: "_TileAlign", tring: np.ndarray, geom, rej: dict,
                 colour_gate: bool = True):
    """One approved frame against one tile: the donor is placed by its frame body (its crop size is irrelevant), then
    the silhouette and the outline colours outside the text zones are checked. Returns ((key), BankMatch, (ox, oy))
    or None; ``rej`` counts the reasons (they end up in sibling_misses.csv) and ``geom(eid)`` gives the donor's
    (body core, outline ring, body bbox).

    ``colour_gate`` False = SILHOUETTE ONLY (the class-donor path, see CLASS_DONOR_MAP): the rim colour comparison and
    its MIN_GATE_PIXELS requirement are skipped and _alpha_close is applied on the aligned overlap window instead of
    only on equal crop sizes; the ranking key drops the colour term."""
    ta, zd, tbody = al.alpha, al.zd, al.body
    th, tw = ta.shape
    dh, dw = a.alpha.shape
    dcore, _drum, dbody = geom(a.entry_id)
    if abs((dbody[2] - dbody[0] + 1) - (tbody[2] - tbody[0] + 1)) > ASSIGNED_BODY_TOL_PX or \
       abs((dbody[3] - dbody[1] + 1) - (tbody[3] - tbody[1] + 1)) > ASSIGNED_BODY_TOL_PX:
        rej["body"] += 1                                     # the frame body is another asset's body
        return None
    ox, oy, fit = al.align(dcore, dbody, a.alpha)
    x0, x1 = max(0, ox), min(tw, dw + ox)
    y0, y1 = max(0, oy), min(th, dh + oy)
    vis_t, vis_d = ta > TILE_ALPHA_LEVEL, a.alpha > TILE_ALPHA_LEVEL
    if fit < ASSIGNED_CORE_FIT_MIN or x1 <= x0 or y1 <= y0:
        rej["shape"] += 1                                    # the cell's silhouette does not cover the donor
        return None
    outside = vis_t.copy()
    outside[y0:y1, x0:x1] = False
    # donor pixels that really land inside the tile: donor row r lands on tile row r + oy, so only rows outside
    # [-oy, th - oy) (and cols outside [-ox, tw - ox)) are lost - the donor's own height is not the limit here
    keep = vis_d[max(0, -oy):min(dh, th - oy), max(0, -ox):min(dw, tw - ox)]
    if max(int((outside & ~zd).sum()), int(vis_d.sum()) - int(keep.sum())) > ALIGN_EXTRA_FRAC * max(int(vis_t.sum()), 1):
        rej["shape"] += 1                                    # the crop leaves too much of one side uncovered
        return None
    if (dh, dw) == (th, tw) or not colour_gate:              # same crop, or the class-donor path: the alpha test of before
        T = (slice(y0, y1), slice(x0, x1))
        D = (slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox))
        if not _alpha_close(a.alpha[D], ta[T], skip=zd[T]):
            rej["alpha"] += 1
            return None
    if not colour_gate:                                      # silhouette only: rank by coverage, then by the alpha difference
        vis_both = (ta[T] > TILE_ALPHA_LEVEL) | (a.alpha[D] > TILE_ALPHA_LEVEL)
        amad = float(np.abs(a.alpha[D].astype(np.int16) - ta[T].astype(np.int16))[vis_both].mean()) if vis_both.any() else 0.0
        n_cmp = int(vis_both.sum())
        rej["px_min"] = n_cmp if rej["px_min"] is None else min(rej["px_min"], n_cmp)
        rej["amad_last"] = amad
        key = (-fit, round(amad, 2), 0 if (dh, dw) == (th, tw) else 1)   # no colour term at all
        m = BankMatch(a.entry_id, a.rgb, a.known, a.shared, float(fit), n_cmp, True, a.alpha)
        return key, m, (ox, oy)
    ry, rx = np.nonzero(tring)
    dy, dx = ry - oy, rx - ox
    sel = np.zeros(len(dy), dtype=bool)
    if sel.size:
        ok = (dy >= 0) & (dy < dh) & (dx >= 0) & (dx < dw)
        sel[ok] = dcore[dy[ok], dx[ok]] & a.known[dy[ok], dx[ok]]
    ry2, rx2, dy2, dx2 = ry[sel], rx[sel], dy[sel], dx[sel]
    n_cmp = int(len(dy2))
    rej["px_min"] = n_cmp if rej["px_min"] is None else min(rej["px_min"], n_cmp)
    if n_cmp < MIN_GATE_PIXELS:
        rej["px"] += 1
        return None
    diff = np.abs(tr[ry2, rx2].astype(np.int16) - a.rgb[dy2, dx2].astype(np.int16)).max(axis=1)
    med = float(np.median(diff))
    rej["med_min"] = med if rej["med_min"] is None else min(rej["med_min"], med)
    if med > ASSIGNED_RIM_MEDIAN_MAX:                        # the donor's outline colours do not agree with the cell
        rej["colour"] += 1
        return None
    both = vis_d[dy2, dx2] | vis_t[ry2, rx2]
    amad = float(np.abs(a.alpha[dy2, dx2].astype(np.int16) - ta[ry2, rx2].astype(np.int16))[both].mean()) if both.any() else 0.0
    key = (round(med, 2), -fit, round(amad, 2), 0 if (dh, dw) == (th, tw) else 1)   # colour first, then silhouette
    m = BankMatch(a.entry_id, a.rgb, a.known, a.shared, float((diff <= GATE_LEVEL).mean()), n_cmp, True, a.alpha)
    return key, m, (ox, oy)


def _pick_assigned(assigned: "BankMatch | None", rgb: np.ndarray, alpha: np.ndarray, zone: np.ndarray, t: Rect,
                   stats: dict | None = None):
    """Best approved frame for tile ``t`` among ``assigned`` and its alternatives (the cell's group and family): the
    donor is placed on the cell by the frame body of the asset, so a 264x82 cell can use a 270x77 donor. Silhouette
    and outline colours are checked on the aligned overlap, outside the text zones. Returns (BankMatch, (dx, dy)) or
    None. ``stats`` (optional) receives the reasons when nothing qualifies (see sibling_misses.csv)."""
    if assigned is None:
        if stats is not None:
            stats["sibling_count"] = 0
        return None
    cands = [assigned] + list(getattr(assigned, "alternatives", None) or [])
    ta, tr = _crop(alpha, t), _crop(rgb, t)
    tcore_full = _core_of(ta)
    tbody = _body_bbox(tcore_full)
    tcore = _body_only(tcore_full, tbody)
    zd = cv2.dilate(_crop(zone, t).astype(np.uint8), np.ones((2 * BANK_ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
    ring_all = _rim_ring(tcore)
    ring_zone = ring_all & ~zd
    tring = ring_zone if int(ring_zone.sum()) >= MIN_GATE_PIXELS else ring_all    # a text zone can cover the whole cell
    al = _TileAlign(ta, zd, tcore, tbody)
    own: dict[str, tuple] = {}

    def geom(eid: str):
        """(body core, colour ring, body bbox) of the candidate with this entry_id; computed once per id."""
        if eid not in own:
            for a in cands:
                if a is not None and a.entry_id == eid:
                    core = _core_of(a.alpha)
                    body = _body_bbox(core)
                    body_core = _body_only(core, body)
                    own[eid] = (body_core, _rim_ring(body_core), body)
                    break
        return own[eid]

    rej = _rej()
    best = None
    sizes: list[str] = []
    for a in cands:
        if a is None or a.alpha is None:
            continue
        sizes.append(f"{a.alpha.shape[1]}x{a.alpha.shape[0]}")
        r = _score_donor(a, tr, al, tring, geom, rej)
        if r is not None and (best is None or r[0] < best[0]):
            best = r
    if best is None and stats is not None:
        stats.update({"sibling_count": len(cands), "sibling_body_rejected": rej["body"],
                      "sibling_shape_rejected": rej["shape"], "sibling_alpha_rejected": rej["alpha"],
                      "sibling_colour_rejected": rej["colour"],
                      "sibling_entry_id": f"tile {ta.shape[1]}x{ta.shape[0]}; donors {','.join(sizes[:8])}"})
        if rej["px_min"] is not None:
            stats["sibling_gate_pixels_min"] = rej["px_min"]
        if rej["med_min"] is not None:
            stats["sibling_voted_frac"] = round(rej["med_min"], 2)
    return None if best is None else (best[1], best[2])


_CLASS_DONOR_GEOM: dict[str, tuple[np.ndarray, np.ndarray, Rect]] = {}


def _class_donor_geom(alpha: np.ndarray, eid: str) -> tuple[np.ndarray, np.ndarray, Rect]:
    """(core, rim ring, body bbox) of one class donor, cached (the same donor is aligned against every cell of its class)."""
    hit = _CLASS_DONOR_GEOM.get(eid)
    if hit is None:
        core = _core_of(alpha)
        body = _body_bbox(core)
        dcore = _body_only(core, body)
        hit = _CLASS_DONOR_GEOM[eid] = (dcore, _rim_ring(dcore), body)
    return hit


def _pick_class_donor(donor: "BankMatch", rgb: np.ndarray, alpha: np.ndarray, zone: np.ndarray, t: Rect,
                      stats: dict | None = None):
    """The ONE approved donor of the cell's class against tile ``t``: only the alignment (dx, dy within the body-anchor
    window) and the silhouette are checked - no colour gate, no alternatives, no ranking. Returns (BankMatch, (dx, dy))
    or None; ``stats`` receives the rejection reason (miss reason class_donor_misaligned in frame_donor_fill)."""
    if donor is None or donor.alpha is None:
        if stats is not None:
            stats["sibling_class_donor_rejected"] = "no_entry"
        return None
    ta, tr = _crop(alpha, t), _crop(rgb, t)
    tcore_full = _core_of(ta)
    tbody = _body_bbox(tcore_full)
    tcore = _body_only(tcore_full, tbody)
    zd = cv2.dilate(_crop(zone, t).astype(np.uint8), np.ones((2 * BANK_ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
    al = _TileAlign(ta, zd, tcore, tbody)
    dcore, drum, dbody = _class_donor_geom(donor.alpha, donor.entry_id)
    geom = lambda eid: (dcore, drum, dbody)                 # noqa: E731 - the donor is the only candidate
    rej = _rej()
    r = _score_donor(donor, tr, al, _rim_ring(tcore), geom, rej, colour_gate=False)
    if stats is not None:
        stats["sibling_class_donor"] = donor.entry_id
        stats["sibling_entry_id"] = f"tile {ta.shape[1]}x{ta.shape[0]}; donor {donor.alpha.shape[1]}x{donor.alpha.shape[0]}"
        if r is None:
            stats["sibling_class_donor_rejected"] = ("body" if rej["body"] else
                                                     ("alpha" if rej["alpha"] else "shape"))
        else:
            stats["sibling_class_donor_fit"] = round(r[1].agree, 4)          # share of the donor core the cell covers
            stats["sibling_class_donor_amad"] = round(float(rej.get("amad_last") or 0.0), 2)
            stats["sibling_class_donor_shift"] = f"{r[2][0]},{r[2][1]}"
    return None if r is None else (r[1], r[2])


def frame_donor_fill(rgb: np.ndarray, alpha: np.ndarray, region_mask: np.ndarray, zone_mask: np.ndarray | None,
                     tiles: list[Rect] | None, bank: "SiblingBank", source_image: str = "",
                     region: int = 0, assigned: "BankMatch | None" = None,
                     own_extent: np.ndarray | None = None) -> SiblingResult | SiblingMiss:
    """Stamp a frame a person approved (SiblingBank.approve) onto ``region_mask``.

    ``assigned``: the approved frames the donor ranker's group gave to this cell (SiblingBank.assigned_entry). The donor
    is placed on the tile by the frame body of the asset, so its crop size does not have to match the tile's; a tile
    whose group has no usable frame falls back to any approved frame in the bank (SiblingBank.match_aligned).

    The donor is a complete clean cell, so it also covers cells whose text sits somewhere else. A frame
    ``own_extent`` (optional, used with the class donor map): the whole area of this region, not only its stage-1 box
    mask. For a cell that gets a class donor, every pixel of ``own_extent`` inside a tile but outside the donor
    footprint gets alpha 0 (CLEAR_CELL_OUTSIDE_DONOR), so the purple label text and the drop shadow of the cell are
    gone instead of surviving next to the donor. Without ``own_extent`` the behaviour of before is unchanged.
    ``SiblingResult.cleared`` lists the pixels this removed (stage2 writes them, otherwise the change is invisible)."""
    region_mask = np.asarray(region_mask, dtype=bool)
    if not region_mask.any():
        return SiblingMiss("empty_mask")
    zone = region_mask if zone_mask is None else (np.asarray(zone_mask, dtype=bool) | region_mask)
    tiles = find_tiles(alpha) if tiles is None else tiles
    total = int(region_mask.sum())
    parts: list[tuple[Rect, np.ndarray]] = []
    taken = np.zeros_like(region_mask)
    for t in sorted(tiles, key=lambda r: _size(r)[0] * _size(r)[1]):          # a pixel on two tiles belongs to the smaller
        sub = np.zeros_like(region_mask)
        sub[t[1]:t[3] + 1, t[0]:t[2] + 1] = region_mask[t[1]:t[3] + 1, t[0]:t[2] + 1]
        sub &= ~taken
        if sub.any():
            parts.append((t, sub))
            taken |= sub
    off = 1.0 - float(taken.sum()) / total
    if not parts or off > MAX_OFF_TILE_FRAC:
        return SiblingMiss("no_tile", {"sibling_off_tile_frac": round(off, 4), "sibling_tiles_in_image": len(tiles)})
    cls = class_of_cell(source_image, region)                   # class donor map on and this cell listed in it?
    class_donors: list[BankMatch] = []
    if cls is not None:
        for eid in class_donor_ids(cls):
            match = bank.entry_match(eid)
            if match is not None:
                class_donors.append(match)
        if not class_donors:                                     # the class has no approved donor: omit the cell, stamp nothing
            return SiblingMiss("no_class_donor", {"sibling_class": cls, "sibling_class_donor": "none",
                                                  "sibling_region_px": int(total), "sibling_tiles_in_image": len(tiles)})
    out_rgb = rgb.copy()
    out_alpha = alpha.copy()
    guessed = 0
    repaired = 0                                    # AGENT8 Task 4: donor pixels re-estimated before they were stamped
    unsupported = 0                                 # ... of those: pixels that found no support and became transparent
    stamped = np.zeros_like(region_mask)
    cleared = np.zeros_like(region_mask)          # cell pixels changed outside the stage-1 box mask (see CLEAR_CELL_OUTSIDE_DONOR)
    painted = 0                                    # of those: the pixels the donor actually covers
    covered = np.zeros_like(region_mask)           # pixels the donor footprint reaches (any part)
    in_tile = np.zeros_like(region_mask)           # the area of this cell's own tiles: the only area that is cleared
    # own_extent = this region's own area (stage2 passes plan.territory == k). The stage-1 box mask does not cover the
    # label text and the glow of the cell, so a class donor would leave the ORIGINAL label there; own is exactly the
    # part of the cell that the box mask misses.
    own = None if own_extent is None else (np.asarray(own_extent, dtype=bool) & ~region_mask)
    ids: list[str] = []
    agrees: list[float] = []
    skipped = 0
    side_px = 0
    part_rejected: list[dict] = []        # AGENT8 (PER_PART_CLASS_GATE): the parts the class donor did not fit
    last_reject_diag: dict = {}
    first_miss: SiblingMiss | None = None
    used_assigned = False
    shifted: list[str] = []
    # AGENT6 measurement only (no behaviour change): the four rects that decide what a stamped cell touches - the tile
    # component, the donor footprint inside it, the stage-1 box mask part, and the cell's own area (its territory).
    tile_rects: list[str] = []
    footprint_rects: list[str] = []
    box_rects: list[str] = []
    own_bbox = _bbox_str(own_extent) if own_extent is not None else ""
    records: list[StampRecord] = []              # one record per stamped part (SiblingResult.parts)
    for t, sub in parts:
        entry = None
        shift = (0, 0)
        diag: dict = {}
        if cls is not None:                                     # only the class donors, nothing else (no fallback, no alternatives)
            picked = None
            for cand in class_donors:
                picked = _pick_class_donor(cand, rgb, alpha, zone, t, diag)
                if picked is not None:
                    break
            if picked is None:
                if not PER_PART_CLASS_GATE:
                    return SiblingMiss("class_donor_misaligned", {"sibling_class": cls, "sibling_region_px": int(total),
                                                                  "sibling_class_donors_tried": ",".join(d.entry_id for d in class_donors),
                                                                  **diag})
                skipped += int(sub.sum())                                    # this part keeps its pixels exactly as they are
                part_rejected.append({"tile": f"{t[0]},{t[1]},{t[2]},{t[3]}", "mask_px": int(sub.sum()),
                                      "reason": str(diag.get("sibling_class_donor_rejected") or "")})
                last_reject_diag = dict(diag)
                continue
        else:
            picked = _pick_assigned(assigned, rgb, alpha, zone, t, diag)     # the cell's group/family donors, aligned if needed
        if picked is not None:
            entry, shift = picked
            used_assigned = True
        if entry is None:
            picked = bank.match_aligned(rgb, alpha, t, _crop(zone, t), diag)   # any approved frame, placed on the asset
            if picked is not None:
                entry, shift = picked
        if entry is None:
            if first_miss is None:
                first_miss = SiblingMiss("no_frame_donor", {"sibling_tile": f"{t[0]},{t[1]}", **diag,
                                                            "sibling_tiles_in_image": len(tiles), "sibling_region_px": int(sub.sum())})
            skipped += int(sub.sum())
            continue
        ys, xs = np.nonzero(sub)
        ty, tx = ys - t[1], xs - t[0]
        dh, dw = entry.known.shape
        dy, dx = ty - shift[1], tx - shift[0]                       # donor coordinates of the part's pixels
        inside = (dy >= 0) & (dy < dh) & (dx >= 0) & (dx < dw)
        known = np.zeros(len(ty), dtype=bool)
        known[inside] = entry.known[dy[inside], dx[inside]]
        th_, tw_ = t[3] - t[1] + 1, t[2] - t[0] + 1
        above = ~inside & (dy < 0)
        unk = inside & ~known
        side = ~inside & ~above                            # cell pixels beside the donor crop (not above it)
        n_side = int(side.sum())
        strip = 0
        if n_side:
            mx = np.zeros((th_, tw_), dtype=bool)
            mx[ty, tx] = side
            strip = max(max(_run_limit(mx[:, c]) for c in range(tw_)),
                        max(_run_limit(mx[r, :]) for r in range(th_)))
            if strip > ASSIGNED_SIDE_OUT_PX:                   # wider than a strip: this tile is not the donor's frame
                return SiblingMiss("donor_incomplete", {"sibling_entry_id": entry.entry_id,
                                                        "sibling_hole_frac": round(float(1.0 - known.mean()), 4),
                                                        "sibling_skipped_px": f"side_out={n_side} strip={strip}"})
            skipped += n_side                                  # a thin strip is left as it is (neighbour territory)
        side_px += n_side
        n_guess = int(unk.sum())
        if n_guess > MAX_DONOR_GUESS_TILE_FRAC * th_ * tw_:
            return SiblingMiss("donor_incomplete", {"sibling_entry_id": entry.entry_id,
                                                    "sibling_hole_frac": round(float(1.0 - known.mean()), 4),
                                                    "sibling_skipped_px": f"unknown_in={n_guess} limit={int(MAX_DONOR_GUESS_TILE_FRAC * th_ * tw_)}"})
        vals = np.zeros((len(ty), 3), np.uint8)
        vals[known] = entry.rgb[dy[known], dx[known]]
        cont_ok = np.zeros((th_, tw_), bool)                   # pixels whose colour came from continuing the edge
        cont_rgb = np.zeros((th_, tw_, 3), np.uint8)
        cont_a = np.zeros((th_, tw_), np.uint8)
        # The donor rectangle mapped into this tile (tile coordinates) with its known/unknown split, computed for EVERY
        # part: the hole estimates below need it, and CLEAR_CELL_OUTSIDE_DONOR needs the whole donor footprint, not only
        # the pixels of ``sub`` (the stage-1 box mask misses the label area of the cell).
        yy, xx = np.mgrid[0:th_, 0:tw_]
        ddy, ddx = yy - shift[1], xx - shift[0]
        ins = (ddy >= 0) & (ddy < dh) & (ddx >= 0) & (ddx < dw)
        base = np.zeros((th_, tw_, 3), np.uint8)
        src = np.zeros((th_, tw_), bool)
        src[ins] = entry.known[ddy[ins], ddx[ins]]
        base[ins] = entry.rgb[ddy[ins], ddx[ins]]
        da = np.zeros((th_, tw_), np.uint8)                        # the donor's own alpha at every footprint pixel
        if entry.alpha is not None:
            da[ins] = entry.alpha[ddy[ins], ddx[ins]]
        if n_guess:                                            # estimate the unknown rim from known donor pixels around it
            holes_t = np.zeros((th_, tw_), bool)
            holes_t[ty[unk], tx[unk]] = True
            dist_hole = cv2.distanceTransform((~holes_t).astype(np.uint8), cv2.DIST_L2, 3)
            guarded = src & (dist_hole > HOLE_GUARD_PX)
            use_src = guarded if guarded.sum() >= 50 else src
            if EDGE_CONTINUE and entry.alpha is not None:      # continue the frame edge sideways instead of blurring it:
                # The unknown rows of a donor are its TOP edge (the label covered it in every bank member).
                # Measured distance to the nearest known pixel: in the pixel's own row p50 11..18, p90 19..25;
                # in its own column p50 4, p90 23..28, max 59.
                def _edge_source(known_idx: np.ndarray, want_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    """For every wanted index of one line (a row or a column): the known index to continue from and
                    its distance. The known pixel FURTHER ALONG the line (right in a row, below in a column) wins a
                    tie up to EDGE_CONTINUE_TIE_PX: the frame profile runs past the corner to the right, and in a
                    column the frame ink below the strip beats the label side above it."""
                    far = np.iinfo(np.int32).max
                    pos = np.searchsorted(known_idx, want_idx)
                    back = known_idx[np.clip(pos - 1, 0, known_idx.size - 1)]
                    fwd = known_idx[np.clip(pos, 0, known_idx.size - 1)]
                    d_back = np.where(pos > 0, want_idx - back, far)
                    d_fwd = np.where(pos < known_idx.size, fwd - want_idx, far)
                    take = d_fwd <= d_back + EDGE_CONTINUE_TIE_PX
                    return np.where(take, fwd, back), np.where(take, d_fwd, d_back)

                for r in range(th_):                           # rows first: a strip pixel usually has the edge in
                    kx = np.flatnonzero(src[r])                # its own row; the column pass catches the rest
                    hx = np.flatnonzero(holes_t[r])
                    if not kx.size or not hx.size:
                        continue
                    srcx, dist = _edge_source(kx, hx)
                    good = dist <= EDGE_CONTINUE_PX
                    if not good.any():
                        continue
                    c, s = hx[good], srcx[good]
                    cont_ok[r, c] = True
                    cont_rgb[r, c] = base[r, s]
                    cont_a[r, c] = entry.alpha[r - shift[1], s - shift[0]]   # the glow alpha of that pixel, not 0
                for col in range(tw_):
                    ky = np.flatnonzero(src[:, col])
                    hy = np.flatnonzero(holes_t[:, col] & ~cont_ok[:, col])
                    if not ky.size or not hy.size:
                        continue
                    srcy, dist = _edge_source(ky, hy)
                    good = dist <= EDGE_CONTINUE_PX
                    if not good.any():
                        continue
                    rr, sy = hy[good], srcy[good]
                    cont_ok[rr, col] = True
                    cont_rgb[rr, col] = base[sy, col]
                    cont_a[rr, col] = entry.alpha[sy - shift[1], col - shift[0]]
                if not STAMP_DONOR_AS_IS:                     # AGENT9 Task 2: with the donor stamped as is, the continued
                    base[cont_ok] = cont_rgb[cont_ok]         # colour must NOT replace the donor's own colour - cont_ok,
                # (line above) cont_a, use_src, fill and every gate stay exactly as they were, so the selection and the
                # sibling_guessed_px / MAX_DONOR_GUESS_TILE_FRAC accounting are unchanged; only the painting is off.
                use_src = use_src | cont_ok
            fill = np.zeros((th_, tw_, 3), np.float32)
            fill[cont_ok] = cont_rgb[cont_ok]
            todo = holes_t & ~cont_ok
            for sigma in HOLE_SIGMAS:
                est, den = _smooth_estimate(base, use_src, sigma)
                okm = todo & (den >= HOLE_MIN_SUPPORT)
                fill[okm] = est[okm]
                todo &= ~okm
            if todo.any():                                     # weak support (tile corner / label edge): widest scale, any weight
                est, den = _smooth_estimate(base, use_src, HOLE_SIGMAS[-1])
                last = todo & (den > 0.02)
                fill[last] = est[last]
                todo &= ~last
            if todo.any():                                     # no support nearby: do not invent
                return SiblingMiss("donor_incomplete", {"sibling_entry_id": entry.entry_id,
                                                        "sibling_hole_frac": round(float(1.0 - known.mean()), 4),
                                                        "sibling_skipped_px": f"unknown_in={n_guess} unsupported={int(todo.sum())}"})
            vals[unk] = np.clip(np.rint(fill[ty[unk], tx[unk]]), 0, 255).astype(np.uint8)
            guessed += n_guess
        if shift != (0, 0) or (dh, dw) != (th_, tw_):
            shifted.append(f"{shift[0]},{shift[1]}")
        out_rgb[ys[inside], xs[inside]] = vals[inside]              # verified donor colours, holes estimated (see above)
        # the frame INK area = everything at or below the top edge of the donor's own body (measured on the donor,
        # not on the crop) widened by the rim: above it sits the label, below it the frame with its edge glow and the
        # cell's own drop shadow, which must keep its alpha (measured: a 2..4 px strip left of the frame has cell
        # alpha 212..255 while the donor has 25..33 there -> 33..110 px haze per cell when the donor alpha wins).
        ink = np.zeros((th_, tw_), dtype=bool)
        if OVERLAY_FULL_TILE and KEEP_CELL_ALPHA_IN_BODY and entry.alpha is not None:
            db = _body_bbox(_core_of(entry.alpha))
            y0 = max(0, db[1] + shift[1] - ASSIGNED_RIM_PX)
            if y0 < th_:
                ink[y0:, :] = True
        if OVERLAY_FULL_TILE and entry.alpha is not None:           # the whole donor rectangle is laid over the cell:
            new_a = entry.alpha[dy[inside], dx[inside]].copy()
            if cont_ok.any():                                       # a continued edge pixel carries the alpha of the
                m = cont_ok[ty[inside], tx[inside]]                 # known pixel it was copied from (the donor has 0 there)
                new_a[m] = cont_a[ty[inside][m], tx[inside][m]]
            if KEEP_CELL_ALPHA_IN_BODY:                             # inside the frame body an opaque cell pixel stays
                ca = alpha[ys[inside], xs[inside]]                  # opaque: the donor only has glow left there
                m = ink[ty[inside], tx[inside]] & (ca > new_a)
                new_a[m] = ca[m]
            out_alpha[ys[inside], xs[inside]] = new_a               # its alpha, not the mask edge
        if CLEAR_ALPHA_ABOVE_DONOR and above.any():
            out_alpha[ys[above], xs[above]] = 0
        if above.any() and not OVERLAY_FULL_TILE:                   # old path: paint the label area with the background
            bg_known = (alpha > TILE_ALPHA_LEVEL) == False                     # outside the frame silhouette
            bg_known &= ~region_mask & ~zone
            if bg_known.sum() >= 50:
                est_bg, den_bg = _smooth_estimate(rgb, bg_known, 6.0)
                ay, ax = ys[above], xs[above]
                okb = den_bg[ay, ax] > 0.02
                out_rgb[ay[okb], ax[okb]] = np.clip(np.rint(est_bg[ay[okb], ax[okb]]), 0, 255).astype(np.uint8)
        if own is not None and cls is not None and CLEAR_CELL_OUTSIDE_DONOR:   # class donor path only: the donor replaces the cell
            sl = (slice(t[1], t[3] + 1), slice(t[0], t[2] + 1))
            own_l = own[sl]                                    # this cell's own area inside this tile (box-mask pixels excluded)
            paint = own_l & ins & ~sub[sl]                     # own pixels the donor covers but the box mask missed
            rest = own_l & ~ins                                # own pixels outside the donor footprint
            if paint.any():
                if (~src).any():                               # the donor's own unknown rows (its top edge, which the label
                    est, den = _smooth_estimate(base, src, HOLE_SIGMAS[-1])   # covered in every bank member): estimate them
                    dn = np.where(src[..., None], base, np.clip(np.rint(est), 0, 255).astype(np.uint8))
                    okm = src | (den > 0.02)                   # as the hole path above does
                else:
                    dn, okm = base, np.ones_like(src)
                keep = paint & okm
                out_rgb[sl][keep] = dn[keep]
                out_alpha[sl][keep] = da[keep]                 # the donor's own alpha decides: label glow becomes 0
                drop = paint & ~okm                            # donor pixel without nearby support: do not invent a colour
                out_alpha[sl][drop] = 0
                cleared[sl] |= paint
                painted += int(paint.sum())
            if rest.any():
                out_alpha[sl][rest] = 0
                cleared[sl] |= rest
            covered[sl] |= ins
            in_tile[sl] = True
        stamped |= sub
        fy, fx = np.nonzero(ins)
        tile_rects.append(f"{t[0]},{t[1]},{t[2]},{t[3]}")
        footprint_rects.append("none" if not fy.size else
                               f"{t[0] + int(fx.min())},{t[1] + int(fy.min())},{t[0] + int(fx.max())},{t[1] + int(fy.max())}")
        box_rects.append(f"{int(xs.min())},{int(ys.min())},{int(xs.max())},{int(ys.max())}")
        ids.append(entry.entry_id)
        agrees.append(entry.agree)
        comp = tile_component(alpha, t)                              # the cell's own original asset in this tile
        lmask = _label_corner_mask(cls, (th_, tw_))                  # this class' label corner (only its classes with
        patch, rep_px, no_sup = _stamped_patch_counted(base, src, da, cont_ok, cont_a, holes_t if n_guess else None,
                                                       fill if n_guess else None, ty, tx, unk, label_mask=lmask)
        repaired += rep_px                                           # AGENT8 Task 4: donor remnants estimated away
        unsupported += no_sup
        if fy.size:
            fy0, fy1, fx0, fx1 = int(fy.min()), int(fy.max()), int(fx.min()), int(fx.max())
            records.append(StampRecord(t, (t[0] + fx0, t[1] + fy0, t[0] + fx1, t[1] + fy1), entry.entry_id, region,
                                       patch[fy0:fy1 + 1, fx0:fx1 + 1], comp))
        else:
            records.append(StampRecord(t, None, entry.entry_id, region, None, comp))
    if own is not None and cls is not None and CLEAR_CELL_OUTSIDE_DONOR:      # everything of this cell that no donor part
        rest_all = own & ~covered & ~cleared                                   # covers: its label, its glow, its shadow -
        if rest_all.any():                                                     # also the area outside every tile rect
            out_alpha[rest_all] = 0
            cleared[rest_all] = True
    if cls is not None and part_rejected:                     # AGENT8: a class cell with parts the donor did not fit
        refuse = {"sibling_class": cls, "sibling_region_px": int(total), "sibling_skipped_px": int(skipped),
                  "sibling_class_donors_tried": ",".join(d.entry_id for d in class_donors),
                  "sibling_skipped_parts": json.dumps(part_rejected), **last_reject_diag}
        if not stamped.any():
            return SiblingMiss("class_donor_misaligned", refuse)
        if skipped > MAX_SKIP_PART_FRAC * total:              # a big part does not fit: refuse, never half clean
            return SiblingMiss("class_donor_misaligned", refuse)
    if not stamped.any():
        return first_miss or SiblingMiss("no_frame_donor")
    if skipped > MAX_SKIP_PART_FRAC * total:                  # a big part found no donor: refuse, never half clean
        return first_miss or SiblingMiss("no_frame_donor")
    meta = {"sibling_entry_id": "+".join(dict.fromkeys(ids)), "sibling_parts": len(parts), "sibling_skipped_px": skipped,
            "sibling_donor_agree": round(float(min(agrees)), 4), "sibling_bank_frac": round(float(stamped.sum()) / total, 4),
            "sibling_hole_frac": 0.0, "sibling_donor_assigned": int(used_assigned),
            "sibling_donor_shift": ";".join(shifted), "sibling_side_out_px": side_px}
    meta["sibling_tile_rects"] = ";".join(tile_rects)
    meta["sibling_donor_footprint_rects"] = ";".join(footprint_rects)
    meta["sibling_box_rects"] = ";".join(box_rects)
    meta["sibling_territory_bbox"] = own_bbox
    meta["sibling_guessed_px"] = guessed
    meta["sibling_hole_frac"] = round(guessed / max(total, 1), 4)
    meta["sibling_cleared_px"] = int(cleared.sum()) - painted   # alpha 0 outside the donor footprint
    meta["sibling_cell_painted_px"] = painted                   # donor RGB+alpha laid over cell pixels the box mask missed
    if repaired or unsupported:                             # AGENT8 Task 4: donor pixels estimated away before the stamp,
        meta["sibling_repaired_px"] = repaired              # ... and of those: no support nearby -> alpha 0
        meta["sibling_repair_no_support"] = unsupported
    if part_rejected:
        meta["sibling_skipped_parts"] = json.dumps(part_rejected)
    return SiblingResult(out_rgb, out_alpha, stamped, np.zeros_like(region_mask), meta,
                         cleared=cleared if cleared.any() else None, parts=records)


# ----------------------------------------------------------------------------- bank across images

@dataclass
class BankMatch:
    entry_id: str
    rgb: np.ndarray            # h, w, 3 uint8: remembered frame
    known: np.ndarray          # bool h, w: verified background
    shared: np.ndarray         # bool h, w: ink of the frame itself (all cells agreed)
    agree: float = 1.0
    gate_pixels: int = 0
    approved: bool = False
    alpha: np.ndarray | None = None   # h, w uint8: alpha of the remembered frame (set for approved frames)
    alternatives: list | None = None  # further approved frames given to the cell (its group and family); frame_donor_fill picks per tile


def _alpha_close(a_entry: np.ndarray, a_tile: np.ndarray, skip: np.ndarray | None = None) -> bool:
    """Same hard shape and about the same soft edge. Looser than the colour gate's alpha test on purpose: a donor
    that a person's group assigned to a cell only stamps RGB, the cell keeps its own alpha."""
    if a_entry.shape != a_tile.shape:
        return False
    ins = (a_entry > TILE_ALPHA_LEVEL) | (a_tile > TILE_ALPHA_LEVEL)
    diff_core = (a_entry >= 128) != (a_tile >= 128)
    if skip is not None:                       # text zone: the cell's alpha still carries text residue there, the donor is clean
        ins = ins & ~skip
        diff_core = diff_core & ~skip
    n = max(int(ins.sum()), 1)
    core = float(diff_core.sum()) / n
    mean = float(np.abs(a_entry.astype(np.int16) - a_tile.astype(np.int16))[ins].mean()) if ins.any() else 0.0
    return core <= ASSIGNED_ALPHA_CORE_MAX and mean <= ASSIGNED_ALPHA_MEAN_MAX


def _gate(entry_patch: np.ndarray, entry_known: np.ndarray, alpha: np.ndarray, rgb: np.ndarray,
          use: np.ndarray) -> tuple[bool, float, int]:
    """Shape + colour gate between a remembered frame and a tile. ``use``: pixels allowed to be compared."""
    if entry_patch.shape[:2] != alpha.shape:
        return False, 0.0, 0
    a_e = entry_patch[..., 3]
    if (np.abs(a_e.astype(np.int16) - alpha.astype(np.int16)) <= ALPHA_SAME_LEVEL).mean() < ALPHA_SAME_FRAC:
        return False, 0.0, 0
    cmp_px = use & entry_known & (alpha > TILE_ALPHA_LEVEL)
    n = int(cmp_px.sum())
    if n < MIN_GATE_PIXELS:
        return False, 0.0, n
    agree = float((np.abs(entry_patch[..., :3][cmp_px].astype(np.int16) - rgb[cmp_px].astype(np.int16)).max(axis=1) <= GATE_LEVEL).mean())
    return agree >= GATE_AGREE_MIN, agree, n


class SiblingBank:
    """Frames remembered on disk: <dir>/bank.json, patches/<id>.png (RGBA), masks/<id>.png (255 known, 128 shared)."""

    def __init__(self, path: str | Path, *, learn: bool = False) -> None:
        self.path = Path(path).expanduser()
        self.learn = learn
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = self._read_index()      # frozen snapshot: used for matching
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._pending: list[tuple] = []                           # learned in this run: merged at save()
        self._approved: list[tuple] = []                          # frames chosen by a person: written at save()
        self._seen: dict[str, int] = {}
        self._outcomes: dict[str, list[int]] = {}

    # -- persistence
    def _read_index(self) -> dict[str, dict]:
        f = self.path / "bank.json"
        if not f.is_file():
            return {}
        data = json.loads(f.read_text(encoding="utf-8"))
        return {e["id"]: e for e in data.get("entries", [])}

    def _load(self, eid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            if eid in self._cache:
                return self._cache[eid]
        patch = np.asarray(Image.open(self.path / "patches" / f"{eid}.png").convert("RGBA"))
        code = np.asarray(Image.open(self.path / "masks" / f"{eid}.png").convert("L"))
        out = (patch, code == 255, code == 128)
        with self._lock:
            self._cache[eid] = out
        return out

    def save(self) -> int:
        """Merge what was learned into the bank; returns the number of new entries. No-op without learn."""
        if not self.learn and not self._outcomes and not self._approved:
            return 0
        with self._lock:
            pending = sorted(self._pending, key=lambda p: (p[4], p[5]))
            self._pending = []
            approved = list(self._approved)
            self._approved = []
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "patches").mkdir(exist_ok=True)
        (self.path / "masks").mkdir(exist_ok=True)
        entries = self._read_index()                              # merge with what is on disk now
        work: dict[str, list] = {}                                # id -> [patch, known, shared] being changed
        n_new = 0

        def get(eid: str):
            if eid not in work:
                p, k, sh = self._load_disk(eid)
                work[eid] = [p.copy(), k.copy(), sh.copy()]
            return work[eid]

        for alpha, rgb, known, shared, src, reg in pending:
            target = None
            for eid, meta in entries.items():
                if tuple(meta.get("window", ())) != (alpha.shape[1], alpha.shape[0]):
                    continue
                p, k, _sh = get(eid)
                ok, _a, _n = _gate(p, k, alpha, rgb, known)
                if ok:
                    target = eid
                    break
            if target is None:
                eid = hashlib.sha1(alpha.tobytes() + rgb[known].tobytes() + str(alpha.shape).encode()).hexdigest()[:12]
                patch = np.dstack((rgb, alpha)).astype(np.uint8)
                work[eid] = [patch, known.copy(), shared & ~known]
                entries[eid] = {"id": eid, "window": [int(alpha.shape[1]), int(alpha.shape[0])], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "sources": [f"{src}#r{reg}"], "seen": 1, "ok": 0, "bad": 0, "conflicts": 0}
                n_new += 1
                continue
            p, k, sh = get(target)
            both = k & known
            conflict = both & (np.abs(p[..., :3].astype(np.int16) - rgb.astype(np.int16)).max(axis=-1) > VOTE_TOL)
            fresh = known & ~k
            p[..., :3][fresh] = rgb[fresh]
            k |= fresh
            sh &= ~k                                              # a pixel proven to be background is not shared ink any more
            sh |= shared & ~k
            meta = entries[target]
            meta["conflicts"] = int(meta.get("conflicts", 0)) + int(conflict.sum())
            meta["merges"] = int(meta.get("merges", 0)) + 1
            meta["compared_px"] = int(meta.get("compared_px", 0)) + int(both.sum())
            meta["seen"] = int(meta.get("seen", 1)) + 1
            meta.setdefault("sources", [])
            if len(meta["sources"]) < 30 and f"{src}#r{reg}" not in meta["sources"]:
                meta["sources"].append(f"{src}#r{reg}")
        for alpha, rgb, label in approved:                        # a person's choice replaces what was learned
            opaque = alpha > TILE_ALPHA_LEVEL
            target = None
            for eid, meta in entries.items():
                if tuple(meta.get("window", ())) != (alpha.shape[1], alpha.shape[0]):
                    continue
                p, k, _sh = get(eid)
                if k.any():
                    ok, _a, _n = _gate(p, k, alpha, rgb, opaque)
                else:                                              # entry without known pixels: compare the silhouette only
                    ok = (np.abs(p[..., 3].astype(np.int16) - alpha.astype(np.int16)) <= ALPHA_SAME_LEVEL).mean() >= ALPHA_SAME_FRAC
                if ok:
                    target = eid
                    break
            if target is None:
                target = hashlib.sha1(b"approved" + alpha.tobytes() + rgb.tobytes()).hexdigest()[:12]
                entries[target] = {"id": target, "window": [int(alpha.shape[1]), int(alpha.shape[0])],
                                   "created": time.strftime("%Y-%m-%d %H:%M:%S"), "sources": [], "seen": 1, "ok": 0, "bad": 0,
                                   "conflicts": 0}
                n_new += 1
            work[target] = [np.dstack((rgb, alpha)).astype(np.uint8), opaque.copy(), np.zeros(alpha.shape, bool)]
            entries[target]["approved"] = True
            entries[target]["sources"] = [label]
            labels = entries[target].setdefault("labels", [])          # all approved donors that ended up in this entry
            if label and label not in labels:
                labels.append(label)
        for eid, (p, k, sh) in work.items():
            if eid not in entries:
                continue
            Image.fromarray(p).save(self.path / "patches" / f"{eid}.png")
            code = np.zeros(k.shape, np.uint8)
            code[sh] = 128
            code[k] = 255
            Image.fromarray(code, "L").save(self.path / "masks" / f"{eid}.png")
            entries[eid]["known_px"] = int(k.sum())
            entries[eid]["shared_px"] = int(sh.sum())
        for eid, n in self._seen.items():
            if eid in entries:
                entries[eid]["seen"] = int(entries[eid].get("seen", 1)) + n
        for eid, (ok, bad) in self._outcomes.items():
            if eid in entries:
                entries[eid]["ok"] = int(entries[eid].get("ok", 0)) + ok
                entries[eid]["bad"] = int(entries[eid].get("bad", 0)) + bad
        tmp = self.path / "bank.json.tmp"
        tmp.write_text(json.dumps({"version": BANK_VERSION, "entries": list(entries.values())}, indent=1), encoding="utf-8")
        os.replace(tmp, self.path / "bank.json")
        self._seen, self._outcomes = {}, {}
        return n_new

    def _load_disk(self, eid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        patch = np.asarray(Image.open(self.path / "patches" / f"{eid}.png").convert("RGBA"))
        code = np.asarray(Image.open(self.path / "masks" / f"{eid}.png").convert("L"))
        return patch, code == 255, code == 128

    # -- learning / matching
    def approve(self, alpha: np.ndarray, rgb: np.ndarray, label: str = "") -> None:
        """Remember a frame that a person picked as the best clean version: all its opaque pixels count as known.
        It replaces what was learned for this frame; method FRAME_DONOR only uses such entries."""
        with self._lock:
            self._approved.append((alpha.copy(), rgb.copy(), label))

    def learn_pending(self) -> int:
        return len(self._pending)

    def add(self, alpha: np.ndarray, rgb: np.ndarray, known: np.ndarray, shared: np.ndarray,
              source_image: str = "", region: int = 0) -> None:
        with self._lock:
            self._pending.append((alpha.copy(), rgb.copy(), known.copy(), shared.copy(), source_image, int(region)))

    def match(self, rgb: np.ndarray, alpha: np.ndarray, tile: Rect, zone_tile: np.ndarray,
              approved_only: bool = False) -> BankMatch | None:
        """The remembered frame that fits this tile (same shape, same colours outside the text zones)."""
        if not self._entries:
            return None
        a_t = _crop(alpha, tile)
        t_rgb = _crop(rgb, tile)
        zd = cv2.dilate(zone_tile.astype(np.uint8), np.ones((2 * BANK_ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
        best: BankMatch | None = None
        for eid, meta in self._entries.items():
            if tuple(meta.get("window", ())) != (a_t.shape[1], a_t.shape[0]):
                continue
            if approved_only and not meta.get("approved"):
                continue
            if int(meta.get("bad", 0)) > int(meta.get("ok", 0)):
                continue                                          # labelled unusable more often than usable
            patch, known, shared = self._load(eid)
            ok, agree, n = _gate(patch, known, a_t, t_rgb, ~zd)
            if not ok:
                continue
            if best is None or (bool(meta.get("approved")), agree, n) > (best.approved, best.agree, best.gate_pixels):
                best = BankMatch(eid, patch[..., :3], known, shared, agree, n, bool(meta.get("approved")))
        if best is not None:
            with self._lock:
                self._seen[best.entry_id] = self._seen.get(best.entry_id, 0) + 1
        return best

    def entry_match(self, eid: str | None) -> "BankMatch | None":
        """One bank entry by id as a BankMatch (the class donor lookup), or None when the id is unknown or not approved."""
        if not eid:
            return None
        meta = self._entries.get(eid)
        if meta is None or not meta.get("approved"):
            return None
        cache = self.__dict__.setdefault("_assigned_cache", {})
        if eid not in cache:
            patch, known, shared = self._load(eid)
            cache[eid] = BankMatch(eid, patch[..., :3], known, shared, 1.0, int(known.sum()), True, patch[..., 3], None)
        return cache[eid]

    def entry_geom(self, eid: str) -> tuple[np.ndarray, np.ndarray, Rect]:
        """(frame-body core, its outline ring, body bbox) of a bank entry: the geometry of the ASSET, independent of the
        crop a cell has. The label pixels of a cell are outside its body; a bank entry has no label at all."""
        cache = self.__dict__.setdefault("_geom_cache", {})
        if eid not in cache:
            patch, _known, _shared = self._load(eid)
            body = _body_bbox(_core_of(patch[..., 3]))
            body_core = _body_only(_core_of(patch[..., 3]), body)
            cache[eid] = (body_core, _rim_ring(body_core), body)
        return cache[eid]

    def match_aligned(self, rgb: np.ndarray, alpha: np.ndarray, tile: Rect, zone_tile: np.ndarray,
                      stats: dict | None = None) -> tuple[BankMatch, tuple[int, int]] | None:
        """The approved frame whose asset fits this tile, placed by the frame body rather than by the crop size (a 264x82
        cell can use a 270x77 donor). See _score_donor for the tests; ``stats`` (optional) receives the rejection counts."""
        if not self._entries:
            return None
        ta, tr = _crop(alpha, tile), _crop(rgb, tile)
        zd = cv2.dilate(zone_tile.astype(np.uint8), np.ones((2 * BANK_ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
        tcore_full = _core_of(ta)
        tbody = _body_bbox(tcore_full)
        tcore = _body_only(tcore_full, tbody)
        ring_all = _rim_ring(tcore)
        ring_zone = ring_all & ~zd
        tring = ring_zone if int(ring_zone.sum()) >= MIN_GATE_PIXELS else ring_all    # text zone over the whole cell: still compare the outline
        al = _TileAlign(ta, zd, tcore, tbody)
        rej = _rej()
        best = None
        n_seen = 0
        for eid, meta in self._entries.items():
            if not meta.get("approved") or int(meta.get("bad", 0)) > int(meta.get("ok", 0)):
                continue
            patch, known, shared = self._load(eid)
            a = BankMatch(eid, patch[..., :3], known, shared, 1.0, int(known.sum()), True, patch[..., 3])
            n_seen += 1
            r = _score_donor(a, tr, al, tring, self.entry_geom, rej)
            if r is not None and (best is None or r[0] < best[0]):
                best = r
        if stats is not None:
            stats.update({"sibling_bank_candidates": n_seen, "sibling_bank_shape_rejected": rej["body"] + rej["shape"],
                          "sibling_bank_alpha_rejected": rej["alpha"], "sibling_bank_colour_rejected": rej["colour"]})
            if rej["px_min"] is not None:
                stats["sibling_bank_gate_pixels_min"] = rej["px_min"]
            if rej["med_min"] is not None:
                stats["sibling_bank_voted_frac"] = round(rej["med_min"], 2)
        if best is None:
            return None
        with self._lock:
            self._seen[best[1].entry_id] = self._seen.get(best[1].entry_id, 0) + 1
        return best[1], best[2]

    def assigned_entry(self, source_image: str, region: int) -> BankMatch | None:
        """The approved frames that the donor ranker's group (and, with frame_families.py, the cell's family) gave to this
        cell (frame_donor_members.json, written by ``frame_donors approve`` next to bank.json), or None. The first one is
        returned, the others in ``.alternatives``; frame_donor_fill picks the best per tile. Nothing is read when the file
        is missing."""
        if not hasattr(self, "_member_label"):
            self._member_label: dict[str, list[str]] = {}
            f = self.path / "frame_donor_members.json"
            if f.is_file():
                for label, info in json.loads(f.read_text(encoding="utf-8")).items():
                    for cell in info.get("members", []):
                        lst = self._member_label.setdefault(cell, [])
                        if label not in lst:
                            lst.append(label)
        labels = self._member_label.get(f"{source_image}#r{int(region)}")
        if not labels:
            return None
        if not hasattr(self, "_assigned_cache"):
            self._assigned_cache: dict[str, BankMatch] = {}
        found: list[BankMatch] = []
        seen: set[str] = set()
        for label in labels:
            for eid, meta in self._entries.items():
                if eid in seen or not meta.get("approved"):
                    continue
                if label in meta.get("labels", []) or label in meta.get("sources", []):
                    if eid not in self._assigned_cache:
                        patch, known, shared = self._load(eid)
                        self._assigned_cache[eid] = BankMatch(eid, patch[..., :3], known, shared, 1.0, int(known.sum()), True, patch[..., 3])
                    found.append(self._assigned_cache[eid])
                    seen.add(eid)
                    break
        if not found:
            return None
        f0 = found[0]
        return BankMatch(f0.entry_id, f0.rgb, f0.known, f0.shared, f0.agree, f0.gate_pixels, True, f0.alpha, found[1:] or None)

    def record_outcome(self, entry_id: str, usable: bool) -> None:
        with self._lock:
            self._outcomes.setdefault(entry_id, [0, 0])[0 if usable else 1] += 1

    def __len__(self) -> int:
        return len(self._entries)

    def entries(self) -> list[dict]:
        return list(self._entries.values())


# ----------------------------------------------------------------------------- CLI

def _stem(name: str) -> str:
    return Path(name).stem


def apply_labels(bank: SiblingBank, ranking_csv: Path, features_csv: Path) -> tuple[int, int, int]:
    """Feed ranker verdicts back: SIBLING tiles marked usable/unusable update the bank entry they used."""
    entry_of: dict[tuple[str, int], str] = {}
    with features_csv.expanduser().open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("method") == "SIBLING" and row.get("sibling_entry_id"):
                entry_of[(_stem(row["image"]), int(row["region"]))] = row["sibling_entry_id"]
    ok = bad = skipped = 0
    with ranking_csv.expanduser().open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            eid = entry_of.get((_stem(row["image"]), int(row["region"])))
            if not eid:
                continue
            usable = {x for x in (row.get("usable_ids") or "").split("+") if x}
            unusable = {x for x in (row.get("bad_ids") or "").split("+") if x}
            if "SIBLING" in usable:
                for one in eid.split("+"):
                    bank.record_outcome(one, True)
                ok += 1
            elif "SIBLING" in unusable:
                for one in eid.split("+"):
                    bank.record_outcome(one, False)
                bad += 1
            else:
                skipped += 1
    bank.learn = True            # allow save() to write the counters
    bank.save()
    return ok, bad, skipped


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sibling bank tools")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("list"); a.add_argument("--bank", type=Path, required=True)
    b = sub.add_parser("labels"); b.add_argument("--bank", type=Path, required=True)
    b.add_argument("--ranking", type=Path, required=True); b.add_argument("--features", type=Path, required=True)
    args = p.parse_args(argv)
    bank = SiblingBank(args.bank)
    if args.cmd == "list":
        print(f"{len(bank)} Eintraege in {bank.path}")
        for e in sorted(bank.entries(), key=lambda e: e.get("created", "")):
            cmp_px = int(e.get("compared_px", 0))
            rate = f"{100.0 * int(e.get('conflicts', 0)) / cmp_px:.2f} %" if cmp_px else "?"
            print(f"  {e['id']}  Fenster {e.get('window')}  bekannt {e.get('known_px')}  geteilt {e.get('shared_px')}"
                  f"  gesehen {e.get('seen', 1)}  ok {e.get('ok', 0)}  schlecht {e.get('bad', 0)}  Konflikte {e.get('conflicts', 0)}"
                  f"  Merges {e.get('merges', '?')}  Konfliktrate {rate}  Quellen {len(e.get('sources', []))}"
                  + ("  FREIGEGEBEN" if e.get("approved") else ""))
        return 0
    ok, bad, skipped = apply_labels(bank, args.ranking, args.features)
    print(f"Urteile uebernommen: brauchbar {ok}, unbrauchbar {bad}, ohne SIBLING-Urteil {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

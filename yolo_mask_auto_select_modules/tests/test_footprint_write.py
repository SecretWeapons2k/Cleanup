"""Tests for the footprint/tile-component WRITE rule of stage2.py (WRITE_BY_FOOTPRINT, agent7).

What these tests pin down: the stage-2 FRAME_DONOR result may only change (a) the pixels a donor footprint covers and
(b) the pixels of the stamped cell's own tile component. Everything else in the image — a neighbour frame or strip that
merely lies inside this cell's Voronoi territory — must stay bit-identical. Synthetic arrays only, no bank, no images.
Run: python -m pytest test_footprint_write.py
"""
import numpy as np
try:
    from yolo_mask_auto_select_modules import siblings as S
    from yolo_mask_auto_select_modules import stage2 as G
except ImportError:                                          # run next to the file
    import siblings as S
    import stage2 as G

H, W = 60, 240
RGB_FRAME, RGB_FRAME2, RGB_STRIP, RGB_DOT = (10, 12, 14), (12, 14, 16), (90, 90, 95), (250, 10, 10)
RGB_DONOR = (1, 2, 3)
TILE1, TILE2 = (4, 0, 54, 54), (124, 0, 174, 54)          # inclusive rects of the two frames
STRIP = (58, 20, 117, 39)                                 # the strip asset in between (type A of AGENT7 Task 1)


def _sheet():
    """One frame (body + soft label band above it), a strip asset with a soft body and a hard red dot, a second frame."""
    rgb = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)

    def put(x0, y0, x1, y1, a, col):                     # x1, y1 exclusive
        rgb[y0:y1, x0:x1] = col
        alpha[y0:y1, x0:x1] = a

    put(*TILE1[:2], TILE1[2] + 1, 4, 120, (200, 30, 200))            # label band rows 0..3 (alpha 120)
    put(TILE1[0], 4, TILE1[2] + 1, TILE1[3] + 1, 255, RGB_FRAME)     # frame 1 body
    put(STRIP[0], STRIP[1], STRIP[2] + 1, STRIP[3] + 1, 200, RGB_STRIP)   # strip body (alpha 200)
    put(60, 22, 66, 28, 255, RGB_DOT)                                # hard core dot inside the strip
    put(*TILE2[:2], TILE2[2] + 1, 4, 100, (190, 20, 190))            # frame 2 label band
    put(TILE2[0], 4, TILE2[2] + 1, TILE2[3] + 1, 255, RGB_FRAME2)    # frame 2 body
    return rgb, alpha


def _patch(fw: int, fh: int, col=RGB_DONOR, a: int = 255) -> np.ndarray:
    p = np.zeros((fh, fw, 4), np.uint8)
    p[..., 0], p[..., 1], p[..., 2] = col
    p[..., 3] = a
    return p


def _rec(alpha, tile, foot, fh, fw, entry_id="donorA"):
    """One StampRecord exactly as frame_donor_fill builds it: tile rect, donor footprint, donor RGBA, tile component."""
    return S.StampRecord(tile=tile, foot=foot, entry_id=entry_id, region=1,
                         donor_rgba=_patch(fw, fh), comp=S.tile_component(alpha, tile))


def _claim(rec) -> np.ndarray:
    """Pixels this record is allowed to change: footprint rect union tile component."""
    m = np.zeros((H, W), bool)
    fx0, fy0, fx1, fy1 = rec.foot
    m[fy0:fy1 + 1, fx0:fx1 + 1] = True
    tx0, ty0, tx1, ty1 = rec.tile
    m[ty0:ty1 + 1, tx0:tx1 + 1] = rec.comp
    return m


def test_write_only_touches_footprint_and_own_component():
    """(a) cell 1 stamped, cell 2 and the strip NOT stamped: every other pixel is bit-identical to the original."""
    rgb, alpha = _sheet()
    rec = _rec(alpha, TILE1, (8, 8, 37, 37), 30, 30)
    out_rgb, out_alpha, owner = G._write_by_footprint(rgb, alpha, [rec])
    assert np.array_equal(out_rgb[~_claim(rec)], rgb[~_claim(rec)]), "untouched pixels changed RGB"
    assert np.array_equal(out_alpha[~_claim(rec)], alpha[~_claim(rec)]), "untouched pixels changed alpha"
    for x0, y0, x1, y1 in (STRIP, TILE2):                  # the neighbour assets stay exactly as they are
        win = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        assert np.array_equal(out_rgb[win], rgb[win]) and np.array_equal(out_alpha[win], alpha[win])
    assert np.array_equal(out_alpha[8:38, 8:38], np.full((30, 30), 255, np.uint8))       # donor alpha replaces
    assert np.array_equal(out_rgb[8:38, 8:38], np.broadcast_to(np.array(RGB_DONOR), (30, 30, 3)))


def test_territory_neighbour_frame_untouched():
    """(b) a stamped tile whose territory spans several frames: the neighbour frame keeps its pixels.

    The territory (own_extent / Voronoi area) is what the old write rule used: it crosses the strip and frame 2, so the
    old rule cleared their pixels there (measured in AGENT7 Task 1: 52,920 px of neighbour assets). Here the territory
    is only built to show that the gap really is inside it - the write rule never sees it.
    """
    rgb, alpha = _sheet()
    territory = np.zeros((H, W), np.int32)
    territory[:, :180] = 1                                  # cell 1's territory: frame 1 + strip + frame 2
    old_clear = (territory == 1) & (alpha > 15)            # what the region/territory rule wiped
    assert old_clear.sum() > 5000, "test sheet must contain neighbour asset pixels inside the territory"
    foot = (TILE1[0], 4, TILE1[2], TILE1[3])               # donor covers the whole frame 1 body
    rec = _rec(alpha, TILE1, foot, foot[3] - foot[1] + 1, foot[2] - foot[0] + 1)
    out_rgb, out_alpha, owner = G._write_by_footprint(rgb, alpha, [rec])
    for x0, y0, x1, y1 in (STRIP, TILE2):
        win = (slice(y0, y1 + 1), slice(x0, x1 + 1))
        assert np.array_equal(out_alpha[win], alpha[win]), f"neighbour {x0}..{x1} was cleared although it is not the cell"
        assert np.array_equal(out_rgb[win], rgb[win])
    assert np.array_equal(out_alpha[foot[1]:foot[3] + 1, foot[0]:foot[2] + 1],
                          np.full((foot[3] - foot[1] + 1, foot[2] - foot[0] + 1), 255, np.uint8)), \
        "the stamped frame body is not the donor"
    assert out_alpha[0, TILE1[0]:TILE1[2] + 1].sum() == 0, "the label band of the stamped cell must lose its alpha"


def test_donor_smaller_than_component_clears_only_the_component():
    """(c) donor smaller than the tile: component rows above the donor get alpha 0, rows below the donor keep their
    original pixels (write-scope fix CLEAR_TILE_COMP_BELOW_FOOTPRINT=False); every pixel outside the component unchanged."""
    rgb, alpha = _sheet()
    foot = (70, 25, 99, 34)                                 # donor patch inside the strip asset
    rec = _rec(alpha, STRIP, foot, foot[3] - foot[1] + 1, foot[2] - foot[0] + 1, "donorB")
    out_rgb, out_alpha, owner = G._write_by_footprint(rgb, alpha, [rec])
    assert np.array_equal(out_rgb[~_claim(rec)], rgb[~_claim(rec)]) and np.array_equal(out_alpha[~_claim(rec)],
                                                                                        alpha[~_claim(rec)])
    for tile in (TILE1, TILE2):                             # both frames keep their original pixels
        win = (slice(tile[1], tile[3] + 1), slice(tile[0], tile[2] + 1))
        assert np.array_equal(out_alpha[win], alpha[win]) and np.array_equal(out_rgb[win], rgb[win])
    above = (slice(STRIP[1], foot[1]), slice(STRIP[0], STRIP[2] + 1))       # strip rows above the donor
    assert out_alpha[above].sum() == 0, "the component rows above the donor keep their alpha"
    assert np.array_equal(out_rgb[above], rgb[above]), "RGB must stay the original one where only alpha was cleared"
    below = (slice(foot[3] + 1, STRIP[3] + 1), slice(STRIP[0], STRIP[2] + 1))
    assert np.array_equal(out_alpha[below], alpha[below]), "component rows below the donor keep their pixels (write-scope fix)"
    assert np.array_equal(out_rgb[below], rgb[below]), "RGB below the donor stays the original"
    dot = (slice(22, 28), slice(60, 66))                    # hard core dot of the old asset inside the component
    assert out_alpha[dot].sum() == 0, "the old asset core outside the donor must be removed"
    assert out_alpha[foot[1]:foot[3] + 1, foot[0]:foot[2] + 1].min() == 255


def test_overlapping_footprints_are_written_by_exactly_one_record():
    """(d) two stamped tiles whose footprints overlap in the gap between them: every pixel of the overlap has exactly
    one owner, i.e. it is written once, never blended and never left half-donor."""
    rgb, alpha = _sheet()
    fa, fb = (25, 15, 99, 44), (70, 15, 149, 44)            # footprints overlapping in x = 70..99
    ra = _rec(alpha, TILE1, fa, fa[3] - fa[1] + 1, fa[2] - fa[0] + 1, "donorA")
    rb = _rec(alpha, TILE2, fb, fb[3] - fb[1] + 1, fb[2] - fb[0] + 1, "donorB")
    out_rgb, out_alpha, owner = G._write_by_footprint(rgb, alpha, [ra, rb])
    overlap = np.zeros((H, W), bool)
    overlap[fa[1]:fa[3] + 1, fa[0]:fa[2] + 1] = True
    inner = np.zeros((H, W), bool)
    inner[fb[1]:fb[3] + 1, fb[0]:fb[2] + 1] = True
    overlap &= inner
    assert overlap.sum() > 0
    own = owner[overlap]
    assert (own >= 0).all() and set(own.tolist()) <= {0, 1}, "an overlap pixel has no or several owners"
    assert np.count_nonzero(own >= 0) == overlap.sum()
    assert np.array_equal(out_alpha[overlap], np.full(overlap.sum(), 255, np.uint8)), "donor alpha missing in the overlap"
    assert np.array_equal(out_rgb[overlap], np.broadcast_to(np.array(RGB_DONOR), (int(overlap.sum()), 3))), \
        "a pixel of the overlap was not replaced by a donor"
    both = np.zeros((H, W), bool)
    both[fa[1]:fa[3] + 1, fa[0]:fa[2] + 1] = True
    both[fb[1]:fb[3] + 1, fb[0]:fb[2] + 1] = True
    assert (owner[both] >= 0).all(), "a footprint pixel has no owner"
    assert np.array_equal(out_rgb[both], np.broadcast_to(np.array(RGB_DONOR), (int(both.sum()), 3)))


def test_same_tile_is_stamped_once_and_conflicts_are_counted():
    """Two cells that stamp the same tile with the same donor produce one record; a different donor on the same tile is
    reported as dup_tile_conflict (counted, never silent)."""
    rgb, alpha = _sheet()
    foot = (8, 8, 37, 37)
    a = _rec(alpha, TILE1, foot, 30, 30, "donorA")
    b = _rec(alpha, TILE1, foot, 30, 30, "donorA")
    c = _rec(alpha, TILE1, foot, 30, 30, "donorC")
    keep, same, conflict = G._dedup_stamp_parts("synthetic.png", [a, b, c])
    assert len(keep) == 1 and same == 1 and conflict == 1, (len(keep), same, conflict)   # one tile, one record
    assert keep[0] is a                                      # the first record wins, the conflicting one is dropped
    assert G.WRITE_BY_FOOTPRINT is True


def test_tile_component_is_the_connected_asset_of_the_tile():
    """The component helper must return the frame body + label band of its own tile and nothing of the neighbours
    (find_tiles itself is untouched)."""
    rgb, alpha = _sheet()
    for tile, col in ((TILE1, RGB_FRAME), (TILE2, RGB_FRAME2)):
        comp = S.tile_component(alpha, tile)
        assert comp.shape == (tile[3] - tile[1] + 1, tile[2] - tile[0] + 1)
        y0, y1 = tile[1], tile[3] + 1
        x0, x1 = tile[0], tile[2] + 1
        assert comp[y0 - y0:y1 - y0, x0 - x0:x1 - x0].all(), "label band and body must belong to the component"
        body = alpha[y0:y1, x0:x1] > 15
        assert (comp[y0 - y0:y1 - y0, x0 - x0:x1 - x0] == body).all()

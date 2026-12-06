"""Tests for STAMP_DONOR_AS_IS (AGENT9 Task 2): the donor stamp is the bank entry RGBA exactly as stored.

What these tests pin down, on synthetic arrays only (no real bank, no real images):
  (a) a donor entry whose pixels are alpha 0 INSIDE the stamped footprint produces alpha 0 there - the pipeline may
      not invent colour or glow in a gap the donor itself has (measured on STAGE2_AGENT8_1: 519,674 such pixels,
      all alpha > 15, the dashed streaks above the rim and the smears at the cell edges);
  (b) STAMP_DONOR_AS_IS = False reproduces the previous patch bit-exactly (compared against the file as it was
      before the constant, siblings.py.bak_agent9_stampasis, imported as a second module);
  (c) pixels outside the stamped footprint - a neighbour cell - stay bit-identical, gate True and gate False, and the
      write step is unchanged: the cell's own tile component outside the footprint still only loses its alpha;
  (d) entry pixels with alpha > 0 but known False (shared ink) are copied exactly as stored: neither estimated,
      nor dropped, nor re-coloured.
Run: python -m pytest test_as_is.py
"""
import importlib.machinery
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    from yolo_mask_auto_select_modules import siblings as S, stage2 as G
except ImportError:                                          # run next to the file
    import siblings as S
    import stage2 as G

import test_siblings as T                                    # the synthetic sheet of the sibling tests

BACKUP = Path(S.__file__).with_name("siblings.py.bak_agent9_stampasis")   # siblings.py before Task 2
STRIP = (10, 20, 15, 71)                                    # (y0, x0, y1, x1) exclusive: the rim the label covered
SHARED = (20, 30, 23, 50)                                   # (y0, x0, y1, x1) exclusive: alpha > 0 but known False


def _load_before_as_is(tmp_path):
    """siblings.py as it was before STAMP_DONOR_AS_IS existed, importable under its own name."""
    assert BACKUP.is_file(), f"missing backup {BACKUP}"
    src = tmp_path / "siblings_before_as_is.py"
    src.write_bytes(BACKUP.read_bytes())
    loader = importlib.machinery.SourceFileLoader("siblings_before_as_is", str(src))
    spec = importlib.util.spec_from_loader("siblings_before_as_is", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["siblings_before_as_is"] = mod                # dataclasses need the module registered
    loader.exec_module(mod)
    assert not hasattr(mod, "STAMP_DONOR_AS_IS"), "the backup already has the constant - wrong file"
    return mod


def _gate(value):
    class _Gate:
        def __enter__(self):
            self.was = getattr(S, "STAMP_DONOR_AS_IS", None)
            S.STAMP_DONOR_AS_IS = value
            return self

        def __exit__(self, *exc):
            S.STAMP_DONOR_AS_IS = self.was
    return _Gate()


def _bank_with_missing_rim(tmp_path):
    """A bank holding one approved frame in which the rim under the old label is GONE (alpha 0), exactly like the
    real bank entries: those pixels are unknown too, which is what EDGE_CONTINUE used to paint over."""
    rgb, alpha, clean, zone = T._sheet(1, texts=[(40, 18, 95, 32)])
    d_alpha, d_rgb = alpha[:, :T.W].copy(), clean[:, :T.W].copy()
    y0, x0, y1, x1 = STRIP
    d_alpha[y0:y1, x0:x1] = 0
    writer = S.SiblingBank(tmp_path / "bank")
    writer.approve(d_alpha, d_rgb, "approved:test")
    assert writer.save() == 1                                  # entries() is the index read at construction
    bank = S.SiblingBank(tmp_path / "bank")                    # the entries of a run are frozen: reload
    ids = [e["id"] for e in bank.entries() if e.get("approved")]
    assert len(ids) == 1, f"bank has {bank.entries()}"
    return bank, ids[0], rgb, alpha, zone


def _stamp(bank, rgb, alpha, zone, image="x.png", region=1):
    """The real path: frame_donor_fill (parts with their donor RGBA) -> stage2._write_by_footprint."""
    m = T._region(zone, 0)
    res = S.frame_donor_fill(rgb, alpha, m, zone, None, bank, source_image=image, region=region)
    assert isinstance(res, S.SiblingResult), f"donor refused: {res}"
    parts, _same, _conflict = G._dedup_stamp_parts(image, res.parts)
    return res, parts, m, G._write_by_footprint(rgb, alpha, parts)


def _rect_mask(foot, shape):
    """Footprint rect (x0, y0, x1, y1, inclusive) as a bool mask of image shape (2D)."""
    x0, y0, x1, y1 = foot
    m = np.zeros(shape, bool)
    m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def _entry_mask(rec, entry_bool, shape):
    """A per-entry bool mask placed in image coordinates at the record's footprint (always 2D)."""
    x0, y0 = rec.foot[0], rec.foot[1]
    m = np.zeros(shape[:2], bool)
    m[y0:y0 + entry_bool.shape[0], x0:x0 + entry_bool.shape[1]] = entry_bool
    return m


def _counts(a):
    return int((a > 0).sum()), int(((a >= 1) & (a <= 15)).sum()), int((a > 15).sum())


# (a) alpha-0 pixels of the donor inside the footprint stay alpha 0 ----------------------------------------------
def test_alpha_zero_donor_pixels_inside_footprint_stay_transparent(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    bank, _id, rgb, alpha, zone = _bank_with_missing_rim(tmp)
    y0, x0, y1, x1 = STRIP
    with _gate(True):
        res, parts, _m, (f_rgb, f_alpha, owner) = _stamp(bank, rgb, alpha, zone)
        strip = f_alpha[y0:y1, x0:x1]
        assert (strip == 0).all(), f"{_counts(strip > 0)} invented pixels in the donor's own gap"
        rec = parts[0]
        entry = bank._load(rec.entry_id)[0]
        patch = rec.donor_rgba
        assert patch.shape == entry.shape, f"the stamped patch {patch.shape} is not the entry {entry.shape}"
        assert (patch[..., 3] == entry[..., 3]).all(), "the stamped alpha is not the entry alpha as stored"
        opaque_e = entry[..., 3] > 0                       # only these colours are visible, and they must be the stored ones
        assert (patch[..., :3][opaque_e] == entry[..., :3][opaque_e]).all(), \
            "an opaque donor pixel was re-coloured"
        assert np.array_equal(patch[..., 3], rec.donor_rgba[..., 3])
        gap = _entry_mask(rec, entry[..., 3] == 0, alpha.shape)          # the donor's transparent pixels, in image coords
        A = gap & (f_alpha > 0)
        assert not A.any(), f"{int(A.sum())} footprint pixels are opaque although the donor has alpha 0 " \
                            f"(1..15 {int((f_alpha[A] >= 1).sum() and ((f_alpha[A] >= 1) & (f_alpha[A] <= 15)).sum())}, " \
                            f"> 15 {int((f_alpha[A] > 15).sum())})"
        opaque = _entry_mask(rec, entry[..., 3] > 0, alpha.shape)
        assert (f_alpha[opaque] == entry[..., 3][entry[..., 3] > 0]).all(), \
            "an opaque donor pixel did not keep its alpha"
        assert int(res.meta.get("sibling_guessed_px", 0)) == int((entry[..., 3] == 0).sum()), \
            "the guess accounting changed (MAX_DONOR_GUESS_TILE_FRAC gate must stay as it is)"
    # the old behaviour invented glow in exactly that strip (this is what Task 2 removes)
    with _gate(False):
        _res, _parts, _m, (_rgb, old_alpha, _o) = _stamp(bank, rgb, alpha, zone)
        old = old_alpha[y0:y1, x0:x1]
        assert (old > 0).all(), "the old path did not paint the strip - the synthetic case is wrong"
        assert int((old > 15).sum()) == (y1 - y0) * (x1 - x0) and int(((old >= 1) & (old <= 15)).sum()) == 0


def test_constant_exists_and_both_values_are_supported():
    assert hasattr(S, "STAMP_DONOR_AS_IS"), "STAMP_DONOR_AS_IS is missing"
    assert isinstance(S.STAMP_DONOR_AS_IS, bool)
    was = S.STAMP_DONOR_AS_IS
    tmp = Path(tempfile.mkdtemp())
    bank, _id, rgb, alpha, zone = _bank_with_missing_rim(tmp)
    for value in (True, False):
        with _gate(value):
            assert S.STAMP_DONOR_AS_IS is value
            _res, _parts, _m, (_f_rgb, _f_alpha, _o) = _stamp(bank, rgb, alpha, zone)
        assert S.STAMP_DONOR_AS_IS is was                       # restored, both directions


# (b) the gate False is bit-exact against the file as it was before the constant ---------------------------------
def test_gate_false_reproduces_the_old_patch_bit_exactly(tmp_path=None):
    tmp = Path(tmp_path or tempfile.mkdtemp())
    old = _load_before_as_is(tmp)
    bank, _id, rgb, alpha, zone = _bank_with_missing_rim(tmp)
    bank_old = old.SiblingBank(bank.path)
    m = T._region(zone, 0)
    with _gate(False):
        res_new = S.frame_donor_fill(rgb, alpha, m, zone, None, bank, source_image="x.png", region=1)
    res_old = old.frame_donor_fill(rgb, alpha, m, zone, None, bank_old, source_image="x.png", region=1)
    assert type(res_new).__name__ == type(res_old).__name__, f"{res_new} vs {res_old}"
    assert len(res_new.parts) == len(res_old.parts), "different number of parts"
    for a, b in zip(res_new.parts, res_old.parts):
        assert a.tile == b.tile and a.foot == b.foot and a.entry_id == b.entry_id
        assert np.array_equal(a.donor_rgba, b.donor_rgba), "the stamped patch differs"
        assert np.array_equal(a.comp, b.comp), "the tile component differs"
    assert res_new.meta == res_old.meta, f"meta differs\n{res_new.meta}\n{res_old.meta}"
    w_new = G._write_by_footprint(rgb, alpha, res_new.parts)
    w_old = G._write_by_footprint(rgb, alpha, res_old.parts)
    assert np.array_equal(w_new[0], w_old[0]) and np.array_equal(w_new[1], w_old[1]), "the image differs"
    assert np.array_equal(w_new[2], w_old[2]), "the owner map differs"
    # and with the gate True the patch is the entry, which the old path only produced where the entry was known
    with _gate(True):
        res_as = S.frame_donor_fill(rgb, alpha, m, zone, None, bank, source_image="x.png", region=1)
    assert res_as.meta.get("sibling_guessed_px") == res_old.meta.get("sibling_guessed_px"), "the gate moved a threshold"
    assert not np.array_equal(res_as.parts[0].donor_rgba, res_old.parts[0].donor_rgba), \
        "gate True and gate False produce the same patch - the constant does nothing"


# (c) a neighbour cell is untouched (gate True and gate False); the write step is unchanged ----------------------
def test_neighbour_cell_pixels_are_unchanged(tmp_path=None):
    tmp = Path(tempfile.mkdtemp())
    rgb, alpha, clean, zone = T._sheet(2, texts=[(40, 18, 95, 32), (12, 14, 60, 30)], tints=[(0, 0, 0), (40, -20, 10)])
    d_alpha, d_rgb = alpha[:, :T.W].copy(), clean[:, :T.W].copy()
    y0, x0, y1, x1 = STRIP
    d_alpha[y0:y1, x0:x1] = 0
    writer = S.SiblingBank(tmp / "bank")
    writer.approve(d_alpha, d_rgb, "approved:test")
    writer.save()
    bank = S.SiblingBank(tmp / "bank")
    neighbour = np.zeros(alpha.shape, bool)
    neighbour[:, T.W + T.GAP:] = True                        # the second cell (its own territory)
    keep = {}
    for value in (True, False):
        with _gate(value):
            _res, parts, _m, (f_rgb, f_alpha, owner) = _stamp(bank, rgb, alpha, zone)
        rec = parts[0]
        foot = _rect_mask(rec.foot, alpha.shape)
        tile = np.zeros(alpha.shape, bool)
        tile[rec.tile[1]:rec.tile[3] + 1, rec.tile[0]:rec.tile[2] + 1] = rec.comp
        free = ~(foot | tile)
        assert (f_rgb[free] == rgb[free]).all() and (f_alpha[free] == alpha[free]).all(), \
            f"gate {value}: {int((f_alpha[free] != alpha[free]).sum())} px outside footprint/tile changed"
        assert (f_alpha[neighbour] == alpha[neighbour]).all() and (f_rgb[neighbour] == rgb[neighbour]).all(), \
            f"gate {value}: the neighbour cell changed"
        assert (owner[neighbour] == -1).all(), f"gate {value}: the neighbour cell was claimed by the donor"
        assert (owner[foot & ~neighbour] >= 0).all(), f"gate {value}: the footprint has no owner"
        keep[value] = (f_rgb[~foot].copy(), f_alpha[~foot].copy())
    assert np.array_equal(keep[True][0], keep[False][0]) and np.array_equal(keep[True][1], keep[False][1]), \
        "outside the footprint the two gates produce different pixels"


def test_write_step_component_outside_footprint_only_loses_alpha():
    """Task 2.3: the write step stays as it was - built by hand, without the donor machinery."""
    rgb, alpha, _clean, zone = T._sheet(2, texts=[(40, 18, 95, 32), (12, 14, 60, 30)], tints=[(0, 0, 0), (40, -20, 10)])
    tile = (0, 0, T.W - 1, T.H - 1)
    comp = np.ones((T.H, T.W), bool)                       # the cell's own asset: the whole cell
    foot = (0, 5, T.W - 1, T.H - 1)                        # the donor footprint stops 5 rows earlier
    patch = np.zeros((T.H - 5, T.W, 4), np.uint8)             # a donor RGBA patch as the bank would store it
    patch[..., :3] = 7
    patch[..., 3] = 200
    rec = S.StampRecord(tile, foot, "test:hand", 1, patch, comp)
    f_rgb, f_alpha, owner = G._write_by_footprint(rgb, alpha, [rec])
    assert (f_alpha[0:5, :T.W] == 0).all(), "the component outside the footprint kept its alpha"
    assert (f_rgb[0:5, :T.W] == rgb[0:5, :T.W]).all(), "the component outside the footprint lost its original colour"
    assert (f_alpha[5:, :T.W] == 200).all(), "the footprint did not get the donor alpha"
    assert (f_rgb[5:, :T.W] == 7).all(), "the footprint did not get the donor colour"
    assert (f_alpha[:, T.W + T.GAP:] == alpha[:, T.W + T.GAP:]).all(), "the neighbour cell changed"
    assert (f_rgb[:, T.W + T.GAP:] == rgb[:, T.W + T.GAP:]).all(), "the neighbour cell changed colour"
    assert (owner[:, T.W + T.GAP:] == -1).all(), "the neighbour cell was claimed"


# (d) entry pixels with alpha > 0 but known False are copied exactly --------------------------------------------
def test_entry_pixels_with_alpha_but_not_known_are_copied_exactly(tmp_path=None):
    tmp = Path(tempfile.mkdtemp())
    bank, entry_id, rgb, alpha, zone = _bank_with_missing_rim(tmp)
    from PIL import Image
    masks = tmp / "bank" / "masks" / f"{entry_id}.png"
    code = np.array(Image.open(masks).convert("L"))           # np.asarray() would be read-only
    y0, x0, y1, x1 = SHARED
    code[y0:y1, x0:x1] = 128                               # shared ink: known False, but the entry has alpha there
    Image.fromarray(code).save(masks)
    bank = S.SiblingBank(tmp / "bank")
    entry, known, shared = bank._load(entry_id)
    sel = (~known) & (entry[..., 3] > 0)
    assert int(sel.sum()) == (y1 - y0) * (x1 - x0), f"the shared-ink block is {int(sel.sum())} px"
    assert shared[sel].all() and known[STRIP[0]:STRIP[1], 0:1].sum() >= 0
    with _gate(True):
        _res, parts, _m, (f_rgb, f_alpha, _o) = _stamp(bank, rgb, alpha, zone)
    rec = parts[0]
    inside = _entry_mask(rec, sel, alpha.shape)
    assert int(inside.sum()) == int(sel.sum())
    assert (f_alpha[inside] == entry[..., 3][sel]).all(), "the alpha of a known-False pixel was changed"
    assert (f_rgb[inside] == entry[..., :3][sel]).all(), "the colour of a known-False pixel was estimated"
    with _gate(False):                                     # the old path kept them too - only unknown ALPHA differed
        _res2, parts2, _m2, (o_rgb, o_alpha, _o2) = _stamp(bank, rgb, alpha, zone)
    inside2 = _entry_mask(parts2[0], sel, alpha.shape)
    assert (o_alpha[inside2] > 0).all(), "the old path dropped a known-False pixel"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)

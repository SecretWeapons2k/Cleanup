#!/usr/bin/env python3
"""Patch fuer siblings.py: freigegebene Donoren auch auf Tiles ANDERER Groesse (bis 3 px) einsetzen.

Aenderungen (alle in siblings.py, Original wird als siblings.py.bak_align gesichert):
 1. BankMatch bekommt das optionale Feld ``alternatives``.
 2. SiblingBank.assigned_entry liefert alle Donoren, die der Zelle zugeordnet sind (Gruppe UND Familie).
 3. frame_donor_fill waehlt je Tile den besten zugeordneten Donor: exakte Groesse wie bisher, sonst Donor mit
    bis zu ALIGN_TOL_PX Groessenunterschied, so verschoben, dass die Alpha-Silhouetten uebereinstimmen.
    Alle bisherigen Pruefungen (Alpha-Form, Farb-Median <= ASSIGNED_RIM_MEDIAN_MAX, Donor deckt die Maske ganz ab)
    bleiben. Ohne zusaetzliche Zuordnungen verhaelt sich alles wie vorher.

Aufruf:  python patch_siblings_align.py [Pfad/zu/siblings.py]      (Standard: Paket yolo_mask_auto_select_modules)
Rueckgaengig:  cp siblings.py.bak_align siblings.py   oder   git checkout -- siblings.py
"""
import shutil
import sys
from pathlib import Path

target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Downloads/Cleanup/yolo_mask_auto_select_modules/siblings.py"
if not target.is_file():
    raise SystemExit(f"nicht gefunden: {target}")
src = target.read_text(encoding="utf-8")
if "ALIGN_TOL_PX" in src:
    raise SystemExit("siblings.py ist schon gepatcht (ALIGN_TOL_PX vorhanden), nichts zu tun")


def once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"Anker fuer '{what}' nicht eindeutig gefunden ({text.count(old)}x): siblings.py weicht von der erwarteten Version ab, "
                         "es wurde NICHTS veraendert")
    return text.replace(old, new)


# ---- 1) BankMatch.alternatives ------------------------------------------------------------------------
src = once(src, "    alpha: np.ndarray | None = None   # h, w uint8: alpha of the remembered frame (set for approved frames)\n",
           "    alpha: np.ndarray | None = None   # h, w uint8: alpha of the remembered frame (set for approved frames)\n"
           "    alternatives: list | None = None  # further approved frames given to the cell (its group and family); frame_donor_fill picks per tile\n",
           "BankMatch")

# ---- 2) assigned_entry: mehrere Zuordnungen -----------------------------------------------------------
a = src.index("    def assigned_entry(self, source_image: str, region: int) -> BankMatch | None:")
b = src.index("    def record_outcome(self, entry_id: str, usable: bool) -> None:")
src = src[:a] + '''    def assigned_entry(self, source_image: str, region: int) -> BankMatch | None:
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

''' + src[b:]

# ---- 3) frame_donor_fill: Auswahl je Tile mit Versatz ---------------------------------------------------
helper = '''ALIGN_TOL_PX = 3             # an approved donor may differ from the target tile by this many px in width/height (ragged edge, crop)
ALIGN_EXTRA_FRAC = 0.02      # visible pixels of either side outside the overlap (the crop difference itself) may be this share of the tile


def _offsets(t: int, d: int) -> range:
    """Shifts s (tile coordinate = donor coordinate + s) with the smaller of the two lying completely inside the larger."""
    return range(0, t - d + 1) if d <= t else range(t - d, 1)


def _pick_assigned(assigned: "BankMatch | None", rgb: np.ndarray, alpha: np.ndarray, zone: np.ndarray, t: Rect):
    """Best approved frame for tile ``t`` among ``assigned`` and its alternatives: exact size first (as before), otherwise a
    donor up to ALIGN_TOL_PX larger or smaller, shifted so that the silhouettes agree. The same tests as before apply on
    the overlap (alpha shape close, colours agree outside the text zones). Returns (BankMatch, (dx, dy)) or None."""
    if assigned is None:
        return None
    cands = [assigned] + list(getattr(assigned, "alternatives", None) or [])
    ta, tr = _crop(alpha, t), _crop(rgb, t)
    th, tw = ta.shape
    vis_t = ta > TILE_ALPHA_LEVEL
    n_vis = max(int(vis_t.sum()), 1)
    zd = None
    best = None
    for a in cands:
        if a is None or a.alpha is None:
            continue
        dh, dw = a.alpha.shape
        if abs(dh - th) > ALIGN_TOL_PX or abs(dw - tw) > ALIGN_TOL_PX:
            continue
        if zd is None:
            zd = cv2.dilate(_crop(zone, t).astype(np.uint8), np.ones((2 * BANK_ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
        vis_d = a.alpha > TILE_ALPHA_LEVEL
        for oy in _offsets(th, dh):
            for ox in _offsets(tw, dw):
                x0, x1, y0, y1 = max(0, ox), min(tw, dw + ox), max(0, oy), min(th, dh + oy)
                if x1 <= x0 or y1 <= y0:
                    continue
                T = (slice(y0, y1), slice(x0, x1))
                D = (slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox))
                if not _alpha_close(a.alpha[D], ta[T]):
                    continue
                extra = max(int(vis_t.sum() - vis_t[T].sum()), int(vis_d.sum() - vis_d[D].sum()))
                if extra > ALIGN_EXTRA_FRAC * n_vis:
                    continue
                cmp_px = ~zd[T] & a.known[D] & vis_t[T]
                if int(cmp_px.sum()) < MIN_GATE_PIXELS:
                    continue
                diff = np.abs(a.rgb[D][cmp_px].astype(np.int16) - tr[T][cmp_px].astype(np.int16)).max(axis=1)
                med = float(np.median(diff))
                if med > ASSIGNED_RIM_MEDIAN_MAX:                       # the donor's colours do not agree with the cell
                    continue
                key = (0 if (dh, dw) == (th, tw) else 1, med)
                if best is None or key < best[0]:
                    m = BankMatch(a.entry_id, a.rgb, a.known, a.shared, float((diff <= GATE_LEVEL).mean()), int(cmp_px.sum()), True, a.alpha)
                    best = (key, m, (ox, oy))
    return None if best is None else (best[1], best[2])


'''
src = once(src, "def frame_donor_fill(rgb: np.ndarray, alpha: np.ndarray, region_mask: np.ndarray, zone_mask: np.ndarray | None,",
           helper + "def frame_donor_fill(rgb: np.ndarray, alpha: np.ndarray, region_mask: np.ndarray, zone_mask: np.ndarray | None,", "Hilfsfunktionen")
# BankMatch ist weiter unten definiert; die Annotation steht als String, das ist ok. 

src = once(src, "    used_assigned = False\n    for t, sub in parts:\n", "    used_assigned = False\n    shifted: list[str] = []\n    for t, sub in parts:\n", "Schleifenkopf")

a = src.index("        entry = None\n        if assigned is not None and assigned.alpha is not None and assigned.rgb.shape[:2]")
b = src.index("        out_rgb[ys, xs] = entry.rgb[ty, tx]\n")
new_block = '''        entry = None
        shift = (0, 0)
        picked = _pick_assigned(assigned, rgb, alpha, zone, t)           # the cell's group/family donors, aligned if needed
        if picked is not None:
            entry, shift = picked
            used_assigned = True
        if entry is None:
            entry = bank.match(rgb, alpha, t, _crop(zone, t), approved_only=True)
            shift = (0, 0)
        if entry is None:
            if first_miss is None:
                first_miss = SiblingMiss("no_frame_donor", {"sibling_tile": f"{t[0]},{t[1]}"})
            skipped += int(sub.sum())
            continue
        ys, xs = np.nonzero(sub)
        ty, tx = ys - t[1], xs - t[0]
        dh, dw = entry.known.shape
        dy, dx = ty - shift[1], tx - shift[0]                       # donor coordinates of the part's pixels
        inside = (dy >= 0) & (dy < dh) & (dx >= 0) & (dx < dw)
        known = np.zeros(len(ty), dtype=bool)
        known[inside] = entry.known[dy[inside], dx[inside]]
        if not known.all():                                    # the donor does not cover the whole part: do not guess
            return SiblingMiss("donor_incomplete", {"sibling_entry_id": entry.entry_id,
                                                    "sibling_hole_frac": round(float(1.0 - known.mean()), 4)})
        if shift != (0, 0) or (dh, dw) != (t[3] - t[1] + 1, t[2] - t[0] + 1):
            shifted.append(f"{shift[0]},{shift[1]}")
        out_rgb[ys, xs] = entry.rgb[dy, dx]
'''
src = src[:a] + new_block + src[b + len("        out_rgb[ys, xs] = entry.rgb[ty, tx]\n"):]
src = once(src, '"sibling_hole_frac": 0.0, "sibling_donor_assigned": int(used_assigned)}',
           '"sibling_hole_frac": 0.0, "sibling_donor_assigned": int(used_assigned),\n            "sibling_donor_shift": ";".join(shifted)}', "meta")

bak = target.with_name(target.name + ".bak_align")
if not bak.exists():
    shutil.copy2(target, bak)
target.write_text(src, encoding="utf-8")
print(f"gepatcht: {target}\nSicherung: {bak}")

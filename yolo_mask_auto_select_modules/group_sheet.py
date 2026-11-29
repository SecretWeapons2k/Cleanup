"""group_sheet: Seite-an-Seite-Ansicht aller Rahmengruppen, um uebersehene Zusammengehoerigkeit zu finden.

Importiert Gruppierung und Vergleich aus frame_donors (gleiche Logik, gleiche Schwellen wie `build`) und schreibt
einen Ordner mit index.html:
  A  alle Gruppen als Konsensus-Rahmen, nach Zellgroesse gruppiert (gleich grosse Rahmen stehen nebeneinander)
  B  die naechsten getrennten Paare gleicher Groesse: A | B | Differenz x5 samt Messwerten
  C  Gruppen mit fast gleicher Zellgroesse (+-Toleranz), die nie verglichen werden

    python -m yolo_mask_auto_select_modules.group_sheet --run RUN [--top 60] [--out DIR]
"""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from . import frame_donors as FD
except ImportError:
    import frame_donors as FD
S = FD.S


def _comp(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None].astype(np.float32) / 255.0
    return (rgb.astype(np.float32) * a + 128.0 * (1 - a)).astype(np.uint8)


_ZSTAT = {"cells": 0, "fallback": 0}


def _restrict_zone(methods: list[str]) -> None:
    """Textzone nur aus den genannten Methoden bilden (z. B. SMART_INK_CELL, veraendert nur Tintenpixel) statt aus der
    Vereinigung ALLER Kandidaten: BOX_CELL fuellt die ganze Boxmaske und markiert damit auch Rahmenpixel als 'Text'.
    Fallback je Zelle auf die Vereinigung, wenn die Methode fehlt oder den Text nicht angefasst hat (Zone < 1 %, die
    Vereinigung aber >= 3 %): sonst bliebe der Text im Konsensus-Rahmen stehen und wuerde als 'Rahmen' verglichen."""
    import cv2

    def features(m):
        if m._feat is None:
            rgb, alpha = FD._rgba(m.orig)
            zone_all = np.zeros(alpha.shape, bool)
            zone_use = np.zeros(alpha.shape, bool)
            have = False
            for k, p in m.cands.items():
                c, ca = FD._rgba(p)
                if c.shape != rgb.shape:
                    continue
                ch = (np.abs(c.astype(np.int16) - rgb.astype(np.int16)).max(axis=-1) > FD.ZONE_CHANGE_LEVEL) | \
                     (np.abs(ca.astype(np.int16) - alpha.astype(np.int16)) > FD.ZONE_CHANGE_LEVEL)
                zone_all |= ch
                if k in methods:
                    zone_use |= ch
                    have = True
            _ZSTAT["cells"] += 1
            vis = alpha > S.TILE_ALPHA_LEVEL
            den = max(int(vis.sum()), 1)          # sichtbare Flaeche: leere Transparenz (540-px-Zelle, rechte Haelfte frei) zaehlt nicht
            f_use, f_all = int((zone_use & vis).sum()) / den, int((zone_all & vis).sum()) / den
            if not have or (f_use < 0.01 and f_all >= 0.03):
                _ZSTAT["fallback"] += int(have)
                zone_use = zone_all
            zone = cv2.dilate(zone_use.astype(np.uint8), np.ones((2 * FD.ZONE_DILATE_PX + 1,) * 2, np.uint8)) > 0
            m._feat = (rgb, alpha, zone)
        return m._feat

    FD._features = features


def _fit(fa, fb):
    """Farbfit zwischen zwei Konsensus-Rahmen (nur Pixel, die in beiden gemessen sind, nicht geraten)."""
    ra, aa, za = FD._features(fa)
    rb, ab, zb = FD._features(fb)
    m = (aa > S.TILE_ALPHA_LEVEL) & (ab > S.TILE_ALPHA_LEVEL) & ~za & ~zb
    if int(m.sum()) < 500:
        return None
    x = (ra.astype(np.float32) * aa[..., None] / 255.0)[m]
    y = (rb.astype(np.float32) * ab[..., None] / 255.0)[m]
    return _fit_xy(x, y)


def _fit_merge(groups, res_med: float, res_p90: float, raw_max: float = 20.0, off_max: float = 15.0, min_px: int = 2000):
    """Vorschau: Gruppen gleicher Groesse zusammenfuehren, die sich nur durch eine Farbverschiebung unterscheiden.
    Bedingungen (alle): gleiche Alpha-Form, Abstand ROH <= raw_max (sonst waere es eine andere Farbe: ein rotes und
    ein blaues Gitter liessen sich sonst per Gain/Offset 'angleichen'), nach Gain/Offset Median <= res_med und
    p90 <= res_p90, |Offset| <= off_max, genug gemessene Pixel. Nichts davon aendert Dateien der Pipeline."""
    frames = [FD.frame_member(g) for g in groups]
    parent = list(range(len(groups)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_size: dict[tuple[int, int], list[int]] = {}
    for k, g in enumerate(groups):
        by_size.setdefault(g[0].size, []).append(k)
    n_pairs = 0
    misses: list = []
    for idxs in by_size.values():
        for i, j in combinations(idxs, 2):
            m = FD.gate_metrics(frames[i], frames[j])
            if m.get("alpha_core_mismatch") is None:
                continue
            if m["alpha_core_mismatch"] > FD.ALPHA_CORE_MISMATCH_MAX or m["alpha_mean_diff"] > FD.ALPHA_MEAN_DIFF_MAX:
                continue
            ft = _fit(frames[i], frames[j])
            rim = _rim_stats(FD._features(frames[i]), FD._features(frames[j]), ft)
            ok_fit = (ft is not None and ft[5] >= min_px and ft[0] <= raw_max and ft[1] <= res_med
                      and ft[2] <= res_p90 and max(abs(o) for o in ft[4]) <= off_max
                      and rim is not None and rim[0] <= 8 and rim[1] <= 0.10 and _gain_ok(ft)
                      and abs(_shadow_h(FD._features(frames[i])[1]) - _shadow_h(FD._features(frames[j])[1])) <= 2.0)
            if m.get("ok") or ok_fit:
                parent[find(i)] = find(j)
                n_pairs += 1
            elif ft is not None:
                misses.append((ft[1], i, j, ft, rim))
    clusters: dict[int, list] = {}
    for k, g in enumerate(groups):
        clusters.setdefault(find(k), []).extend(g)
    merged = []
    for root, cells in clusters.items():
        cells.sort(key=lambda x: (x.image, x.region))
        merged.append(cells)
    sizes = sorted(((len(c), c[0].size) for c in merged if len(c) > 0), reverse=True)
    joined = [[len(groups[k]) for k in range(len(groups)) if find(k) == r] for r in clusters if sum(find(k) == r for k in range(len(groups))) > 1]
    print(f"Farbfit-Vorschau: {len(groups)} Gruppen -> {len(merged)} Gruppen ({n_pairs} Paare erfuellen die Bedingungen)")
    for _, i, j, ft, rim in sorted(misses, key=lambda q: q[0])[:8]:
        print(f"   Fast-Treffer: {groups[i][0].image}#r{groups[i][0].region} ({len(groups[i])}) | {groups[j][0].image}#r{groups[j][0].region} "
              f"({len(groups[j])}) {groups[i][0].size[0]}x{groups[i][0].size[1]}: roh {ft[0]} -> {ft[1]} (p90 {ft[2]}), "
              f"|Offset| max {max(abs(o) for o in ft[4])}, Helligkeit x{ft[6]}, Rand nach Fit {rim[:2] if rim else '-'}")
    for js in sorted(joined, key=lambda j: -sum(j))[:25]:
        print(f"   zusammengefuehrt: {'+'.join(map(str, sorted(js, reverse=True)))} = {sum(js)} Zellen")
    return merged


GAIN_MIN, GAIN_MAX = 0.3, 3.0          # Grenzen innerhalb des Fits (ein negativer Gain wuerde jede Farbe auf jede abbilden)
EDGE_ALPHA_TOL = None                   # None = streng; z. B. 8 = Randpixel mit |Alpha A - Alpha B| > 8 (andere Kanten-Variante) ausnehmen
EDGE_EXCL_MAX = 0.15                    # hoechstens so viel vom Rand darf ausgenommen werden, sonst ist die Silhouette wirklich anders
DOM_GAIN_MIN, DOM_GAIN_MAX = 0.7, 1.45  # erlaubter Gain des HAUPT-Farbkanals fuer 'gleicher Rahmen' (sonst: Helligkeitsvariante, getrennt)


def _gain_ok(ft) -> bool:
    return ft is not None and DOM_GAIN_MIN <= ft[6] <= DOM_GAIN_MAX


def _fit_xy(x: np.ndarray, y: np.ndarray):
    """Gain/Offset je Kanal von x nach y. Start: Fit auf ALLEN Pixeln; danach (bis zu 3 Runden) Pixel mit grossem
    Rest (Text-Reste, Glow) weglassen und neu fitten. Der Restabstand wird immer auf allen Pixeln gemessen.
    Gain begrenzt auf [0.3, 3]. Wird es durch den Fit nicht besser als 'nichts tun', gilt 'nichts tun'.
    Rueckgabe: (Median roh, Median nach Fit, p90 nach Fit, Gains, Offsets, Pixel)."""
    n = len(x)
    if n < 500:
        return None
    n_all = n
    if n > 30000:
        sel = np.random.default_rng(0).choice(n, 30000, replace=False)
        x, y = x[sel], y[sel]
        n = len(x)
    raw = np.abs(x - y).max(axis=1)
    keep = np.ones(n, bool)
    gains, offs, r = [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], raw
    for _ in range(3):
        g_l, o_l, res = [], [], []
        for c in range(3):
            xc, yc = x[keep, c], y[keep, c]
            A = np.stack([xc, np.ones(len(xc), np.float32)], axis=1)
            g, o = (float(v) for v in np.linalg.lstsq(A, yc, rcond=None)[0])
            if not (GAIN_MIN <= g <= GAIN_MAX):
                g = min(max(g, GAIN_MIN), GAIN_MAX)
                o = float(np.median(yc - g * xc))
            g_l.append(g)
            o_l.append(o)
            res.append(np.abs(x[:, c] * g + o - y[:, c]))
        gains, offs, r = g_l, o_l, np.max(res, axis=0)
        thr = max(2.5 * float(np.percentile(r[keep], 75)), 6.0)
        new_keep = r <= thr
        if new_keep.sum() < 0.5 * n or (new_keep == keep).all():
            break
        keep = new_keep
    if np.median(r) > np.median(raw) + 0.5:               # (Toleranz gegen Rundungsrauschen)
        r, gains, offs = raw, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]
    return (round(float(np.median(raw)), 1), round(float(np.median(r)), 1), round(float(np.percentile(r, 90)), 1),
            [round(g, 2) for g in gains], [round(o, 1) for o in offs], int(n_all),
            round(float(gains[int(np.argmax(np.percentile(x, 90, axis=0)))]), 2))


def _rim_stats(va, vb, ft):
    """Rand nach dem Fit: Median und Anteil der Randpixel (<= RIM_PX vom Rand der gemeinsamen Silhouette, nur gemessene
    Pixel) mit Rest > RIM_TAIL_LEVEL. Der Gesamt-Median wird vom Innenraum dominiert (schwarz = bei JEDER Farbe gleich),
    ein anderer Randton faellt dort nicht auf. Rueckgabe: (Median, Schweif-Anteil, Pixel) oder None."""
    import cv2
    (ra, aa, za), (rb, ab, zb) = va, vb
    both = (aa > S.TILE_ALPHA_LEVEL) & (ab > S.TILE_ALPHA_LEVEL)
    dist = cv2.distanceTransform(np.pad(both, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    rim = both & ~za & ~zb & (dist <= FD.RIM_PX)
    if EDGE_ALPHA_TOL is not None and int(rim.sum()) > 0:
        agree = np.abs(aa.astype(np.int16) - ab.astype(np.int16)) <= EDGE_ALPHA_TOL
        if 1.0 - int((rim & agree).sum()) / int(rim.sum()) > EDGE_EXCL_MAX:
            return None                                   # Silhouette weicht auf zu viel Rand ab: wirklich anderes Asset
        rim = rim & agree
    if ft is None or int(rim.sum()) < 500:
        return None
    g, o = np.array(ft[3], np.float32), np.array(ft[4], np.float32)
    x = (ra.astype(np.float32) * aa[..., None] / 255.0)[rim]
    y = (rb.astype(np.float32) * ab[..., None] / 255.0)[rim]
    r = np.abs(x * g + o - y).max(axis=1)
    return (round(float(np.median(r)), 1), round(float((r > FD.RIM_TAIL_LEVEL).mean()), 3), int(rim.sum()))


def _rim_colour(f) -> str:
    """Akzentfarbe des Rahmens (Mittel der hellsten 25 % der Randpixel) als Hex: Farbreinheit der Familien auf einen Blick."""
    import cv2
    rgb, alpha, z = f
    vis = alpha > S.TILE_ALPHA_LEVEL
    dist = cv2.distanceTransform(np.pad(vis, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    rim = vis & ~z & (dist <= FD.RIM_PX)
    if int(rim.sum()) < 50:
        return "#777777"
    px = (rgb.astype(np.float32) * alpha[..., None] / 255.0)[rim]
    lum = px.max(axis=1)
    top = px[lum >= np.percentile(lum, 75)]
    c = np.clip(top.mean(axis=0) * 1.0, 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def _shift_ranges(sa: int, sb: int) -> range:
    """Erlaubte Versaetze, bei denen der kleinere Rahmen ganz im groesseren liegt (Koordinate B = A + s)."""
    return range(0, sb - sa + 1) if sa <= sb else range(sb - sa, 1)


def _trim(fm):
    """Auf den SICHTBAREN Inhalt (Alpha > Schwelle) zugeschnittene Merkmale (rgb, alpha, zone) und (x0, y0, w, h).
    Leere transparente Flaeche (z. B. die freie rechte Haelfte einer 540-px-Zelle) zaehlt dadurch nicht mit."""
    rgb, alpha, z = FD._features(fm)
    vis = alpha > S.TILE_ALPHA_LEVEL
    if not vis.any():
        return None
    ys, xs = np.nonzero(vis)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    sl = (slice(y0, y1), slice(x0, x1))
    return (rgb[sl], alpha[sl], z[sl]), (x0, y0, x1 - x0, y1 - y0)


def _shadow_h(alpha: np.ndarray) -> float:
    """Schatten DIREKT UNTER dem Asset (liegt im Alpha, ausserhalb der Grafik): je Spalte die Anzahl sichtbarer Pixel
    (Alpha > Schwelle) unterhalb des untersten fast deckenden Pixels (Alpha >= 230); Median ueber alle Spalten, in px.
    Ein Schatten mit hohem Alpha (z. B. 100-200) faellt in der 'Weichkante' (Alpha < 128) nicht auf, hier schon."""
    solid = alpha >= 230
    vis = alpha > S.TILE_ALPHA_LEVEL
    h, _ = alpha.shape
    has = solid.any(axis=0)
    last = np.where(has, h - 1 - np.argmax(solid[::-1], axis=0), -1)
    below = vis & (np.arange(h)[:, None] > last[None, :]) & has[None, :]
    cnt = below.sum(axis=0)[has]
    return float(np.median(cnt)) if len(cnt) else 0.0


def _units(f, min_rel: float = 0.25):
    """Zerlegt eine Zelle in ihre Rahmen-EINHEITEN: zusammenhaengende sichtbare Flaechen (Alpha > Schwelle). Behalten werden
    Flaechen mit mindestens min_rel der groessten Flaeche; duenne Streifen (Randlinie des Nachbarn) und Reste fallen weg.
    So wird eine 540-px-Zelle mit zwei Rahmen zu zwei Einheiten, eine mit einem Rahmen und viel leerem Alpha zu einer.
    Rueckgabe je Einheit: ((rgb, alpha, zone) zugeschnitten, (x0, y0, w, h) in Zellkoordinaten)."""
    import cv2
    rgb, alpha, z = f
    vis = alpha > S.TILE_ALPHA_LEVEL
    if not vis.any():
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_rel * areas.max()]
    out = []
    for l in sorted(keep, key=lambda l: int(stats[l, cv2.CC_STAT_LEFT])):
        x0, y0 = int(stats[l, cv2.CC_STAT_LEFT]), int(stats[l, cv2.CC_STAT_TOP])
        w, h = int(stats[l, cv2.CC_STAT_WIDTH]), int(stats[l, cv2.CC_STAT_HEIGHT])
        sl = (slice(y0, y0 + h), slice(x0, x0 + w))
        a = np.where(lab[sl] == l, alpha[sl], 0).astype(alpha.dtype)
        out.append(((rgb[sl], a, z[sl]), (x0, y0, w, h)))
    return out


def _soft_share(alpha: np.ndarray) -> float:
    """Anteil sichtbarer Pixel mit weichem Alpha (< 128): Schatten, Glow, weiche Kante. Schatten vs. kein Schatten."""
    vis = alpha > S.TILE_ALPHA_LEVEL
    return float(((alpha < 128) & vis).sum()) / max(int(vis.sum()), 1)


def _shift_view(fa, fb, sx: int, sy: int):
    ra, aa, za = fa
    rb, ab, zb = fb
    ha, wa = aa.shape
    hb, wb = ab.shape
    x0, x1 = max(0, -sx), min(wa, wb - sx)
    y0, y1 = max(0, -sy), min(ha, hb - sy)
    A = (slice(y0, y1), slice(x0, x1))
    B = (slice(y0 + sy, y1 + sy), slice(x0 + sx, x1 + sx))
    return (ra[A], aa[A].astype(np.int16), za[A]), (rb[B], ab[B].astype(np.int16), zb[B])


def _alpha_mad(fa, fb, sx: int, sy: int):
    (_, a1, _), (_, a2, _) = _shift_view(fa, fb, sx, sy)
    vis = (a1 > S.TILE_ALPHA_LEVEL) | (a2 > S.TILE_ALPHA_LEVEL)
    if int(vis.sum()) < 500:
        return None
    return float(np.abs(a1 - a2)[vis].mean())


def _extra_visible(fa, fb, sx: int, sy: int) -> tuple[int, int]:
    """Sichtbare Pixel (Alpha > Schwelle) AUSSERHALB der Ueberlappung = der Zuschnitt-Unterschied selbst.
    Rueckgabe: (Anzahl, hoechster Alpha-Wert). Wenige/schwache Pixel = nur anderer Zuschnitt, viele/starke = echter Inhalt."""
    aa, ab = fa[1], fb[1]
    (ha, wa), (hb, wb) = aa.shape, ab.shape
    x0, x1, y0, y1 = max(0, -sx), min(wa, wb - sx), max(0, -sy), min(ha, hb - sy)
    ma = np.ones(aa.shape, bool)
    ma[y0:y1, x0:x1] = False
    mb = np.ones(ab.shape, bool)
    mb[y0 + sy:y1 + sy, x0 + sx:x1 + sx] = False
    va, vb = aa[ma & (aa > S.TILE_ALPHA_LEVEL)], ab[mb & (ab > S.TILE_ALPHA_LEVEL)]
    mx = max(int(va.max()) if len(va) else 0, int(vb.max()) if len(vb) else 0)
    return int(len(va) + len(vb)), mx


def _content_compare(tfe, tsz, csz, soft, shadow, tol: int, ugrp=None):
    """Vergleich auf dem zugeschnittenen sichtbaren Inhalt: Gruppen, deren Inhaltsgroesse um hoechstens tol px
    abweicht (die Zellgroesse darf beliebig verschieden sein, z. B. 540x88 mit leerer rechter Haelfte gegen 270x88).
    Bester Versatz nach Alpha-Silhouette, danach Farbvergleich auf in beiden gemessenen Pixeln."""
    rows = []
    keys = sorted(tfe)
    for ai, i in enumerate(keys):
        for j in keys[ai + 1:]:
            a, b = tsz[i], tsz[j]
            if ugrp is not None and ugrp[i] == ugrp[j]:
                continue                                       # zwei Rahmen derselben Zelle
            if abs(a[0] - b[0]) > tol or abs(a[1] - b[1]) > tol or (a == b and csz[i] == csz[j]):
                continue                                       # gleiche Zellgroesse + gleicher Inhalt: macht der Gate/fit-merge
            best = None
            for sy in _shift_ranges(a[1], b[1]):
                for sx in _shift_ranges(a[0], b[0]):
                    d = _alpha_mad(tfe[i], tfe[j], sx, sy)
                    if d is not None and (best is None or d < best[0]):
                        best = (d, sx, sy)
            if best is None:
                continue
            amad, sx, sy = best
            (ra, aa, za), (rb, ab, zb) = _shift_view(tfe[i], tfe[j], sx, sy)
            m = (aa > S.TILE_ALPHA_LEVEL) & (ab > S.TILE_ALPHA_LEVEL) & ~za & ~zb
            x = (ra.astype(np.float32) * aa[..., None] / 255.0)[m]
            y = (rb.astype(np.float32) * ab[..., None] / 255.0)[m]
            ft = _fit_xy(x, y)
            rows.append({"i": i, "j": j, "sx": sx, "sy": sy, "amad": amad, "fit": ft,
                         "rim": _rim_stats(_shift_view(tfe[i], tfe[j], sx, sy)[0], _shift_view(tfe[i], tfe[j], sx, sy)[1], ft),
                         "extra": _extra_visible(tfe[i], tfe[j], sx, sy), "soft": (soft[i], soft[j]),
                         "shadow": (shadow[i], shadow[j])})
    return rows


def build(run: Path, ranking: Path | None, ranker: Path | None, out: Path, top: int, tol: int,
          fit_merge: bool = False, fit_res_median: float = 2.5, fit_res_p90: float = 6.0,
          show_pairs: list[str] | None = None, zone_methods: list[str] | None = None, content_pairs: list[str] | None = None,
          fit_raw_max: float = 20.0, fit_off_max: float = 15.0) -> Path:
    members = FD.load_members(run, ranking)
    names = sorted({k for m in members for k in m.cands})
    print(f"Methoden in den Zellen: {names}")
    if zone_methods:
        n_hit = sum(1 for m in members if any(k in zone_methods for k in m.cands))
        print(f"Zone nur aus {zone_methods}: bei {n_hit} von {len(members)} Zellen vorhanden"
              + ("" if n_hit else "  <-- KEINE Zelle hat diese Methode, es gilt weiter die Vereinigung aller!"))
    groups = FD.build_groups(members)
    if fit_merge:
        groups = _fit_merge(groups, fit_res_median, fit_res_p90, fit_raw_max, fit_off_max)
    groups.sort(key=lambda g: (g[0].size, -len(g), g[0].image, g[0].region))
    print(f"{len(members)} Regionen -> {len(groups)} Gruppen, berechne Konsensus-Rahmen ...")
    frames = [FD.frame_member(g) for g in groups]

    # ids wie im Ranker (donor_groups.json), damit du die Gruppen dort wiederfindest
    ids: dict[frozenset, str] = {}
    gj = (ranker or run / "donor_ranker") / "donor_groups.json"
    if gj.is_file():
        entries = json.loads(gj.read_text(encoding="utf-8")).get("groups", [])
        ids = {frozenset(e["members"]): e["id"] for e in entries}
    sig = [frozenset(f"{m.image}#r{m.region}" for m in g) for g in groups]
    found = sum(1 for s in sig if s in ids)
    if ids:
        print(f"Ranker-Ids: {found} von {len(ids)} Ranker-Gruppen identisch wiedergefunden"
              + ("" if found == len(ids) else "  <-- Abweichung: Schwellen/Version anders als beim damaligen build"))
    else:
        print(f"Keine donor_groups.json gefunden ({gj}), Gruppen werden nur mit Nummer G# benannt")
    label = [("R" + ids[s]) if s in ids else (f"E{k}" if len(g) == 1 else f"G{k}")
             for k, (s, g) in enumerate(zip(sig, groups))]

    print(f"unbekannte Pixel je Gruppe: Mittel {np.mean([float(FD._features(f)[2][FD._features(f)[1] > S.TILE_ALPHA_LEVEL].mean()) for f in frames]):.0%}")
    (out / "img").mkdir(parents=True, exist_ok=True)
    for old in (out / "img").glob("*.png"):
        old.unlink()
    unk: list[float] = []                  # Anteil der Pixel, die in KEINER Zelle frei von Text+Glow sind (geraten, nicht gemessen)
    for k, fm in enumerate(frames):
        rgb, alpha, z = FD._features(fm)
        Image.fromarray(np.dstack([rgb, alpha])).save(out / "img" / f"g{k:03d}.png")
        tint = rgb.astype(np.float32)
        tint[z] = 0.4 * tint[z] + 0.6 * np.array([255, 0, 255], np.float32)
        Image.fromarray(np.dstack([np.clip(tint, 0, 255).astype(np.uint8), alpha])).save(out / "img" / f"g{k:03d}u.png")
        vis = alpha > S.TILE_ALPHA_LEVEL
        unk.append(float(z[vis].mean()) if vis.any() else 0.0)

    by_size: dict[tuple[int, int], list[int]] = {}
    for k, g in enumerate(groups):
        by_size.setdefault(g[0].size, []).append(k)

    pairs, no_rim = [], 0
    for idxs in by_size.values():
        for i, j in combinations(idxs, 2):
            m = FD.gate_metrics(frames[i], frames[j])
            if m.get("rim_mean") is None:
                no_rim += 1
                continue
            inner = m.get("interior_median")
            if inner is None:
                inner = m.get("fill_by_result_median", 0.0)
            sc = max(m["rim_mean"], inner)
            if m.get("why") == "too few rim pixels":
                sc += 1000.0                                  # Rand nicht beurteilbar: ans Ende
            pairs.append((sc, i, j, m))
    pairs.sort(key=lambda p: p[0])
    for spec in (show_pairs or []):
        try:
            la, lb = [x.strip() for x in spec.split(":")]
            i, j = label.index(la), label.index(lb)
        except ValueError:
            print(f"--show-pairs {spec}: Label nicht gefunden (Labels gelten nur fuer genau diese Flags/Gruppierung). "
                  f"Vorhanden: {', '.join(label[:60])}{' ...' if len(label) > 60 else ''}")
            continue
        if groups[i][0].size != groups[j][0].size:
            print(f"{spec}: verschiedene Zellgroesse {groups[i][0].size} / {groups[j][0].size}, wird nicht verglichen")
            continue
        m = FD.gate_metrics(frames[i], frames[j])
        keys = ("ok", "why", "alpha_core_mismatch", "alpha_mean_diff", "alpha_diff_px", "alpha_diff_max", "rim_px", "rim_median",
                "rim_tail_frac", "rim_clean_tail_frac", "interior_px", "interior_median", "interior_p90", "fill_by_result_median",
                "fill_by_result_p90")
        print(f"GEWUENSCHT {spec}: {groups[i][0].size}  " + ", ".join(f"{k}={m.get(k)}" for k in keys if k in m))
        pairs = [q for q in pairs if (q[1], q[2]) not in ((i, j), (j, i))]
        pairs.insert(0, (-1.0, i, j, m))
    fits = {(i, j): _fit(frames[i], frames[j]) for _, i, j, _ in pairs[:max(top, 20)]}
    print(f"Grund der Trennung bei den {min(top, len(pairs))} naechsten Paaren: "
          f"{dict(Counter(str(p[3].get('why', '')) for p in pairs[:top]))}")
    for n, (score, i, j, m) in enumerate(pairs[:20], 1):
        print(f"{n:>2}. {label[i]} ({len(groups[i])}) | {label[j]} ({len(groups[j])})  "
              f"{groups[i][0].size[0]}x{groups[i][0].size[1]}  Score {(score % 1000) if score >= 0 else -1:.1f}  Grund: {m.get('why')}  "
              f"rim_px {m.get('rim_px')} int_px {m.get('interior_px')} unbekannt {unk[i]:.0%}/{unk[j]:.0%}  "
              f"rim_med {m.get('rim_median')}  tail {m.get('rim_tail_frac')}/{m.get('rim_clean_tail_frac')}  "
              f"int_med {m.get('interior_median', '-')} p90 {m.get('interior_p90', '-')}  "
              f"fill_res {m.get('fill_by_result_median', '-')}/{m.get('fill_by_result_p90', '-')}  "
              f"alpha {m.get('alpha_core_mismatch')}/{m.get('alpha_mean_diff')}"
              + (lambda ft: f"  FARBFIT Median {ft[0]}->{ft[1]} p90 {ft[2]} gain {ft[3]} off {ft[4]}" if ft else "  FARBFIT -")(fits.get((i, j))))
    for n, (score, i, j, m) in enumerate(pairs[:top], 1):
        ra, aa, _ = FD._features(frames[i])
        rb, ab, _ = FD._features(frames[j])
        ca, cb = _comp(ra, aa), _comp(rb, ab)
        diff = np.clip(np.abs(ca.astype(np.int16) - cb.astype(np.int16)) * 5, 0, 255).astype(np.uint8)
        both = ~FD._features(frames[i])[2] & ~FD._features(frames[j])[2]
        diff[~both] = (70, 0, 70)                              # violett = in A oder B geraten, nicht vergleichbar
        gap = np.full((ca.shape[0], 6, 3), 40, np.uint8)
        Image.fromarray(np.hstack([ca, gap, cb, gap, diff])).save(out / "img" / f"p{n:03d}.png")

    def card(k: int) -> str:
        g, w = groups[k], groups[k][0].size[0]
        ex = ", ".join(f"{m.image.replace('.png', '')}:{m.region}" for m in g[:3]) + (" ..." if len(g) > 3 else "")
        return (f'<div class="card" id="g{k}" data-k="{label[k]} (#{k})" onclick="mark(this)">'
                f'<img src="img/g{k:03d}u.png" data-plain="img/g{k:03d}.png" data-tint="img/g{k:03d}u.png" data-w="{w}" loading="lazy">'
                f'<div class="cap"><b>{label[k]}</b> · unbekannt {unk[k]:.0%} · '
                f'{len(g)} Zelle{"n" if len(g) != 1 else ""}<br>{html.escape(ex)}</div></div>')

    A = []
    for (w, h), idxs in by_size.items():
        A.append(f'<h3 id="s{w}x{h}">{w}×{h} <span class="mut">· {len(idxs)} Gruppe{"n" if len(idxs) != 1 else ""}, '
                 f'{sum(len(groups[k]) for k in idxs)} Zellen</span></h3><div class="row">'
                 + "".join(card(k) for k in idxs) + "</div>")

    B = []
    for n, (score, i, j, m) in enumerate(pairs[:top], 1):
        w = groups[i][0].size[0] * 3 + 12
        flag = ' <b class="bad">würde mergen!</b>' if m.get("ok") else ""
        B.append(
            f'<div class="pair"><div><a href="#g{i}">{label[i]}</a> ({len(groups[i])} Zellen) | '
            f'<a href="#g{j}">{label[j]}</a> ({len(groups[j])} Zellen) · {groups[i][0].size[0]}×{groups[i][0].size[1]} · '
            f'{"gewuenscht" if score < 0 else ("Score %.1f" % score if score < 1000 else "Rand nicht beurteilbar")}{flag}</div><img src="img/p{n:03d}.png" data-w="{w}">'
            f'<div class="cap">Rand mittel {m["rim_mean"]}, median {m.get("rim_median")}, Schweif {m.get("rim_tail_frac")} · '
            f'Füllung median {m.get("interior_median", m.get("fill_by_result_median", "-"))} '
            f'p90 {m.get("interior_p90", m.get("fill_by_result_p90", "-"))} · '
            f'Alpha-Kern {m.get("alpha_core_mismatch")}, Alpha-Diff {m.get("alpha_mean_diff")} · '
            f'Grund: {html.escape(str(m.get("why", "")))}'
            + (lambda ft: f'<br>Farbfit (Gain/Offset je Kanal): Median {ft[0]} → {ft[1]}, p90 {ft[2]}, Gain {ft[3]}, Offset {ft[4]}' if ft else "")(fits.get((i, j)))
            + '</div></div>')

    sizes = sorted(by_size)
    C = []
    for a, b in combinations(sizes, 2):
        if abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol:
            C.append(f'<li><a href="#s{a[0]}x{a[1]}">{a[0]}×{a[1]}</a> ({len(by_size[a])} Gr.) ↔ '
                     f'<a href="#s{b[0]}x{b[1]}">{b[0]}×{b[1]}</a> ({len(by_size[b])} Gr.)</li>')

    D, cand = [], 0
    tfe, tsz, tbb, soft, csz, ugrp, ulab, ucnt = {}, {}, {}, {}, {}, {}, {}, {}
    u = 0
    for k, fm in enumerate(frames):
        parts = _units(FD._features(fm))
        for pi, (feat, bb) in enumerate(parts):
            tfe[u], tbb[u], tsz[u] = feat, bb[:2], bb[2:]
            csz[u], ugrp[u], ucnt[u] = groups[k][0].size, k, len(groups[k])
            ulab[u] = label[k] + (f".{pi + 1}" if len(parts) > 1 else "")
            soft[u] = _soft_share(feat[1])
            u += 1
    n_split = len({ugrp[x] for x in ugrp if sum(1 for y in ugrp.values() if y == ugrp[x]) > 1})
    print(f"Einheiten: {len(groups)} Gruppen -> {len(tfe)} Rahmen-Einheiten ({n_split} Gruppen mit mehreren Rahmen in der Zelle "
          f"aufgeteilt; duenne Streifen und Reste, z. B. Randlinie des Nachbarn, ignoriert)")
    lab2u = {v: k for k, v in ulab.items()}
    colour = {k: _rim_colour(tfe[k]) for k in tfe}
    shadow = {k: _shadow_h(tfe[k][1]) for k in tfe}
    nb = _content_compare(tfe, tsz, csz, soft, shadow, tol, ugrp)
    hist = {}
    for v in shadow.values():
        hist[int(round(v))] = hist.get(int(round(v)), 0) + 1
    print("Schatten unter dem Asset (Hoehe in px -> Anzahl Gruppen): " + ", ".join(f"{k}px: {v}" for k, v in sorted(hist.items())))
    flat = [f"{ulab[k]} ({csz[k][0]}x{csz[k][1]})" for k, v in sorted(shadow.items()) if v <= 1]
    print(f"   ohne Schatten (<= 1 px), {len(flat)} Gruppen: " + ", ".join(flat[:40]) + (" ..." if len(flat) > 40 else ""))

    def is_good(r) -> bool:
        ft = r["fit"]
        # roh <= 30 und |Offset| <= 25: sonst liesse der Fit auch ein rotes und ein blaues Gitter 'angleichen';
        # Schatten-Anteil muss uebereinstimmen: Schatten und kein Schatten werden NICHT zusammengefuehrt
        rim = r["rim"]
        return bool(r["amad"] <= 2.0 and abs(r["soft"][0] - r["soft"][1]) <= 0.03 and ft is not None
                    and ft[0] <= 30 and ft[1] <= 8 and ft[2] <= 16 and max(abs(o) for o in ft[4]) <= 25
                    and rim is not None and rim[0] <= 8 and rim[1] <= 0.10 and _gain_ok(ft)
                    and abs(r["shadow"][0] - r["shadow"][1]) <= 2.0)

    def novel(r) -> bool:       # Zellgroessen unterscheiden sich um mehr als tol: nur ueber den Inhaltszuschnitt vergleichbar
        a, b = csz[r["i"]], csz[r["j"]]
        return abs(a[0] - b[0]) > tol or abs(a[1] - b[1]) > tol

    nb.sort(key=lambda r: (not is_good(r), not novel(r), r["amad"], r["fit"][1] if r["fit"] else 999.0))
    for spec in (content_pairs or []):
        try:
            la, lb = [x.strip() for x in spec.split(":")]
            ci, cj = lab2u[la], lab2u[lb]
        except (ValueError, KeyError):
            print(f"--content-pairs {spec}: Label nicht gefunden (Labels gelten nur fuer genau diese Flags)")
            continue
        hit = next((r for r in nb if {r["i"], r["j"]} == {ci, cj}), None)
        if hit is None:
            print(f"--content-pairs {spec}: nicht im Inhaltsvergleich (Inhalt {tsz.get(ci)} / {tsz.get(cj)}, Zelle {csz.get(ci)} / {csz.get(cj)}); "
                  f"bei gleicher Zellgroesse und gleichem Inhalt stattdessen --show-pairs {spec} verwenden")
            continue
        nb.remove(hit)
        nb.insert(0, hit)
    n_bright = sum(1 for r in nb if r["amad"] <= 2.0 and r["fit"] is not None and r["fit"][1] <= 8 and r["fit"][2] <= 16
                   and r["rim"] is not None and r["rim"][1] <= 0.10 and not _gain_ok(r["fit"])
                   and abs(r["soft"][0] - r["soft"][1]) <= 0.03)
    n_good = sum(1 for r in nb if is_good(r))
    n_novel = sum(1 for r in nb if is_good(r) and novel(r))
    print(f"Inhaltsvergleich (zugeschnitten auf sichtbare Pixel, Inhalt +-{tol} px): {len(nb)} Einheitenpaare, "
          f"{n_good} gleicher Rahmen, davon {n_novel} mit Zellgroessen-Unterschied > {tol} px (z. B. 540 gegen 270 breit); "
          f"weitere {n_bright} gleiche Form nur mit anderer Helligkeit (Hauptkanal-Gain ausserhalb {DOM_GAIN_MIN}..{DOM_GAIN_MAX}: getrennt)")
    if _ZSTAT["cells"]:
        print(f"Zone: bei {_ZSTAT['fallback']} von {_ZSTAT['cells']} Zellen Fallback auf alle Kandidaten "
              f"(--zone-methods hat den Text dort nicht angefasst)")

    fparent = list(range(len(tfe)))

    def ffind(x: int) -> int:
        while fparent[x] != x:
            fparent[x] = fparent[fparent[x]]
            x = fparent[x]
        return x

    for r in nb:
        if is_good(r):
            fparent[ffind(r["i"])] = ffind(r["j"])
    fam: dict[int, list[int]] = {}
    for k in range(len(tfe)):
        fam.setdefault(ffind(k), []).append(k)
    multi = sorted((v for v in fam.values() if len(v) > 1), key=lambda v: -sum(ucnt[k] for k in v))
    n_single = sum(1 for k in tfe if ucnt[k] == 1)
    n_single_in = sum(1 for v in multi for k in v if ucnt[k] == 1)
    print(f"Familien (gleicher sichtbarer Inhalt, Zuschnitt egal): {len(tfe)} Rahmen-Einheiten -> "
          f"{len(fam)} Familien; Einzelzellen-Einheiten {n_single}, davon in einer Familie: {n_single_in}")
    for v in multi[:15]:
        sz = sorted({csz[k] for k in v})
        print(f"   Familie: {sum(ucnt[k] for k in v)} Zellen, {len(v)} Einheiten, Zellgroessen {sz[0][0]}x{sz[0][1]}..{sz[-1][0]}x{sz[-1][1]}: "
              + ", ".join(f"{ulab[k]}{colour.get(k, '')} s{shadow.get(k, 0):.0f}" for k in v[:8]) + (" ..." if len(v) > 8 else ""))
    (out / "families.json").write_text(json.dumps({
        "tol": tol,
        "families": [{"units": [{"label": ulab[k], "group": label[ugrp[k]], "cell_size": list(csz[k]),
                                 "content_bbox": [*tbb[k], *tsz[k]],     # (x0, y0, w, h) in Zellkoordinaten
                                 "members": [f"{m.image}#r{m.region}" for m in groups[ugrp[k]]]} for k in v]} for v in multi],
        # dx/dy: Koordinate in Zelle B = Koordinate in Zelle A + (dx, dy)  (inkl. Zuschnitt-Ursprung beider Gruppen)
        "edges": [{"a": ulab[r["i"]], "b": ulab[r["j"]], "dx": r["sx"] + tbb[r["j"]][0] - tbb[r["i"]][0],
                   "dy": r["sy"] + tbb[r["j"]][1] - tbb[r["i"]][1],
                   "extra_px": r["extra"][0], "extra_alpha_max": r["extra"][1]} for r in nb if is_good(r)],
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    fam_idx = {k: -1 for k in tfe}
    for n_f, v in enumerate(multi):
        for k in v:
            fam_idx[k] = n_f
    (out / "units.json").write_text(json.dumps([
        {"label": ulab[k], "group": label[ugrp[k]], "cell_size": list(csz[k]), "content_bbox": [*tbb[k], *tsz[k]],
         "colour": colour[k], "shadow": shadow[k], "family": fam_idx[k],
         "members": [f"{m.image}#r{m.region}" for m in groups[ugrp[k]]]} for k in sorted(tfe)], indent=1, ensure_ascii=False), encoding="utf-8")
    shown = nb[:60]
    for n, r in enumerate(shown, 1):
        i, j, ft = r["i"], r["j"], r["fit"]
        good = is_good(r)
        cand += good
        ex_n, ex_a = r["extra"]
        shadow_diff = abs(r["soft"][0] - r["soft"][1]) > 0.03
        verdict = ((("gleicher Rahmen, nur anderer Zuschnitt" if ex_n <= 20 else "gleich im Überlapp, Überstand sichtbar") if good else
                    f"Schatten verschieden (A {r['shadow'][0]:.0f} px, B {r['shadow'][1]:.0f} px)" if r["amad"] <= 2.0 and abs(r["shadow"][0] - r["shadow"][1]) > 2.0 else
                    "Weichkante verschieden" if r["amad"] <= 2.0 and shadow_diff else
                    f"gleiche Form, ANDERE Helligkeit (x{ft[6]})" if (r["amad"] <= 2.0 and ft is not None and ft[1] <= 8 and ft[2] <= 16
                                                                       and r["rim"] is not None and r["rim"][1] <= 0.10 and not _gain_ok(ft)) else
                    "Silhouette passt, ANDERE Farbe" if r["amad"] <= 2.0 and ft is not None and ft[0] > 30 else
                    "Silhouette passt, Farbe weicht ab" if r["amad"] <= 2.0 else "Silhouette verschieden"))
        sa, sb, ta, tb = csz[i], csz[j], tsz[i], tsz[j]
        fts = f"{ft[0]} → {ft[1]} (p90 {ft[2]}), Helligkeit x{ft[6]}, {ft[5]} px" if ft else "zu wenige gemessene Pixel"
        dx, dy = r["sx"] + tbb[j][0] - tbb[i][0], r["sy"] + tbb[j][1] - tbb[i][1]
        print(f"  N{n:02d}. {ulab[i]} ({ucnt[i]}) Zelle {sa[0]}x{sa[1]} Inhalt {ta[0]}x{ta[1]} | "
              f"{ulab[j]} ({ucnt[j]}) Zelle {sb[0]}x{sb[1]} Inhalt {tb[0]}x{tb[1]}  Versatz x{dx} y{dy}  "
              f"Alpha-Abw {r['amad']:.2f}  Weichkante {r['soft'][0]:.0%}/{r['soft'][1]:.0%}  Schatten {r['shadow'][0]:.0f}/{r['shadow'][1]:.0f}px  Farbe {fts}  "
              f"Rand nach Fit {('Median %s Schweif %s' % r['rim'][:2]) if r['rim'] else '-'}  "
              f"Ueberstand {ex_n}px (max Alpha {ex_a})  => {verdict}")
        D.append(f'<tr><td><a href="#g{ugrp[i]}">{ulab[i]}</a> ({ucnt[i]})</td><td>{sa[0]}×{sa[1]} → {ta[0]}×{ta[1]}</td>'
                 f'<td><a href="#g{ugrp[j]}">{ulab[j]}</a> ({ucnt[j]})</td><td>{sb[0]}×{sb[1]} → {tb[0]}×{tb[1]}</td>'
                 f'<td>x{dx} y{dy}</td><td>{r["amad"]:.2f}</td><td>{r["soft"][0]:.0%} / {r["soft"][1]:.0%}; Schatten {r["shadow"][0]:.0f} / {r["shadow"][1]:.0f} px</td><td>{fts}</td>'
                 f'<td>{ex_n} px, max α {ex_a}</td><td class="{"ok" if good else "mut"}">{verdict}</td></tr>')
        if n <= 15:
            (ra, aa, za), (rb, ab, zb) = _shift_view(tfe[i], tfe[j], r["sx"], r["sy"])
            ca, cb = _comp(ra, aa.astype(np.uint8)), _comp(rb, ab.astype(np.uint8))
            diff = np.clip(np.abs(ca.astype(np.int16) - cb.astype(np.int16)) * 5, 0, 255).astype(np.uint8)
            diff[za | zb] = (70, 0, 70)
            gap = np.full((ca.shape[0], 6, 3), 40, np.uint8)
            Image.fromarray(np.hstack([ca, gap, cb, gap, diff])).save(out / "img" / f"n{n:03d}.png")
    print(f"  davon gleicher Rahmen unter den ersten {len(shown)}: {cand}")
    famhtml = "<h3>Familien (gleicher sichtbarer Inhalt)</h3><ul>" + "".join(
        f'<li><b>{sum(ucnt[k] for k in v)} Zellen</b>: ' + ", ".join(
            f'<span style="display:inline-block;width:12px;height:12px;background:{colour.get(k, "#777")};border:1px solid #888;vertical-align:middle"></span> <a href="#g{ugrp[k]}">{ulab[k]}</a> ({ucnt[k]}; Schatten {shadow.get(k, 0):.0f} px; Zelle {csz[k][0]}×{csz[k][1]}' + (f' → Inhalt {tsz[k][0]}×{tsz[k][1]}' if k in tsz else "") + ')'
            for k in v) + "</li>" for v in multi) + "</ul>"
    Dhtml = (famhtml + '<h3>Paare</h3><table class="nb"><tr><th>A</th><th>Zelle → Inhalt</th><th>B</th><th>Zelle → Inhalt</th><th>Versatz</th>'
             '<th>Alpha-Abw.</th><th>Weichkante; Schatten A / B</th><th>Farbe roh → nach Fit</th><th>Überstand</th><th>Bewertung</th></tr>'
             + "".join(D) + "</table>"
             + "".join(f'<div class="pair"><div>N{n:02d} · A | B (zugeschnitten und verschoben) | Differenz ×5</div>'
                       f'<img src="img/n{n:03d}.png" data-w="{tsz[shown[n-1]["i"]][0] * 3 + 12}"></div>'
                       for n in range(1, min(15, len(shown)) + 1)))
    page = PAGE.replace("__D__", Dhtml).replace("__A__", "".join(A)).replace("__B__", "".join(B) or "<p>Keine Paare.</p>") \
        .replace("__C__", "<ul>" + "".join(C) + "</ul>" if C else "<p>Keine Größen-Nachbarn.</p>") \
        .replace("__NG__", str(len(groups))).replace("__NP__", str(min(top, len(pairs)))) \
        .replace("__TOL__", str(tol)).replace("__NS__", str(len(sizes)))
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(sizes)} Zellgroessen, {len(pairs)} getrennte Paare gleicher Groesse "
          f"({no_rim} ohne messbaren Rand), {len(C)} Groessen-Nachbarn")
    print(f"Fertig: {out / 'index.html'}")
    return out / "index.html"


PAGE = r"""<!doctype html><html lang="de"><meta charset="utf-8"><title>Gruppen nebeneinander</title>
<style>
:root{color-scheme:dark;--bg:#16161d;--card:#1f1f2a;--ln:#33334a;--ac:#5b8cff;--ok:#3ecf8e;--bad:#e5484d;--tx:#e8e8f0;--mut:#9a9ab0}
body{margin:0;background:var(--bg);color:var(--tx);font:14px system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);display:flex;gap:14px;align-items:center;padding:8px 16px;border-bottom:1px solid var(--ln);flex-wrap:wrap}
.mut{color:var(--mut)} .bad{color:var(--bad)} a{color:var(--ac)} main{padding:10px 16px}
h2{margin:26px 0 6px;font-size:18px} h3{margin:16px 0 6px;font-size:15px}
.row{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.card{background:var(--card);border:2px solid var(--ln);border-radius:8px;cursor:pointer;display:flex;flex-direction:column}
.card.sel{border-color:var(--bad);box-shadow:0 0 0 2px var(--bad) inset}
.card img,.pair img{display:block;background-color:#bbb;background-image:linear-gradient(45deg,#999 25%,transparent 25%,transparent 75%,#999 75%),linear-gradient(45deg,#999 25%,transparent 25%,transparent 75%,#999 75%);background-size:16px 16px;background-position:0 0,8px 8px;border-radius:6px 6px 0 0}
.cap{padding:4px 8px;font-size:12px;color:var(--mut);width:0;min-width:100%;box-sizing:border-box;line-height:1.35;word-break:break-all}
.cap b{color:var(--tx)} .pair{background:var(--card);border:1px solid var(--ln);border-radius:8px;margin:10px 0;display:inline-block;max-width:100%;padding:6px}
.pair>div:first-child{margin-bottom:4px} textarea{width:340px;height:34px;background:var(--card);color:var(--tx);border:1px solid var(--ln)}
table.nb{border-collapse:collapse;margin:8px 0;font-size:13px} table.nb td,table.nb th{border:1px solid var(--ln);padding:3px 8px;text-align:left} .ok{color:var(--ok);font-weight:600}
button{background:var(--card);color:var(--tx);border:1px solid var(--ln);border-radius:6px;padding:6px 12px;cursor:pointer}
</style>
<header><b>Gruppen nebeneinander</b><span class="mut">__NG__ Gruppen · __NS__ Größen</span>
<label class="mut">Größe <input id="zoom" type="range" min="0.5" max="3" step="0.1" value="1"></label>
<label class="mut"><input type="checkbox" id="tint" checked> unbekannte Pixel violett</label>
<span class="mut">Kacheln anklicken = verdächtig:</span><textarea id="out" readonly></textarea><button onclick="clr()">leeren</button>
<a href="#B">B Paare</a><a href="#C">C Größen-Nachbarn</a><a href="#D">D mit Versatz</a></header>
<main>
<h2 id="A">A · Alle Gruppen nach Zellgröße</h2>
<div class="mut">Konsensus-Rahmen jeder Gruppe. VIOLETT = Pixel, die in keiner Zelle der Gruppe frei von Text und Glow sind: dort ist der Rahmen GERATEN (Median der LaMa-Ergebnisse), nicht gemessen. Gleich große Gruppen stehen in einer Zeile: sehen zwei gleich aus, gehören sie evtl. zusammen. R### = Id im Ranker, E# = Einzelzelle, G# = Gruppe ohne Ranker-Id.</div>
__A__
<h2 id="B">B · Nächste getrennte Paare gleicher Größe (__NP__)</h2>
<div class="mut">Links A, Mitte B, rechts Differenz ×5 (schwarz = identisch). Niedriger Score = knapp an der Schwelle.</div>
__B__
<h2 id="C">C · Größen-Nachbarn (± __TOL__ px)</h2>
<div class="mut">Diese Größen werden nie verglichen, weil die Zellgröße nicht exakt gleich ist. Zeigen beide Zeilen gleiche Rahmen, ist es eine Kandidatur.</div>
__C__
<h2 id="D">D · Vergleich auf dem sichtbaren Inhalt (Zuschnitt egal)</h2>
<div class="mut">Jeder Rahmen wird auf seine sichtbaren Pixel zugeschnitten (leere Transparenz, z. B. die freie Hälfte einer 540-px-Zelle, zählt nicht). Gruppen mit fast gleicher Inhaltsgröße werden gegeneinander verschoben, bis die Alpha-Silhouette passt, danach Farbvergleich nur auf gemessenen Pixeln. Der Schatten-/Weichkanten-Anteil muss übereinstimmen: Schatten und kein Schatten werden nicht zusammengeführt. „Wahrscheinlich gleicher Rahmen" = Silhouette ≤ 2, Rohabstand ≤ 30 und Farbrest nach Fit ≤ 8 / p90 ≤ 16.</div>
__D__
</main>
<script>
const $=id=>document.getElementById(id);
function zoom(){const z=parseFloat($("zoom").value);document.querySelectorAll("img[data-w]").forEach(i=>i.style.width=(i.dataset.w*z)+"px")}
$("zoom").oninput=zoom;zoom();
function tint(){const on=$("tint").checked;document.querySelectorAll("img[data-plain]").forEach(i=>i.src=on?i.dataset.tint:i.dataset.plain)}
$("tint").onchange=tint;
function upd(){$("out").value=[...document.querySelectorAll(".card.sel")].map(c=>c.dataset.k).join(", ")}
function mark(c){c.classList.toggle("sel");upd()}
function clr(){document.querySelectorAll(".card.sel").forEach(c=>c.classList.remove("sel"));upd()}
</script></html>"""


def main(argv=None) -> int:
    global DOM_GAIN_MIN, DOM_GAIN_MAX, EDGE_ALPHA_TOL
    p = argparse.ArgumentParser(description="Seite-an-Seite-Ansicht der Rahmengruppen")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ranking", type=Path, default=None)
    p.add_argument("--ranker", type=Path, default=None, help="donor_ranker-Ordner (Standard RUN/donor_ranker)")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--top", type=int, default=60)
    p.add_argument("--size-tol", type=int, default=2)
    p.add_argument("--gate-level", type=float, default=None)
    p.add_argument("--rim-median-max", type=float, default=None)
    p.add_argument("--fill-median-max", type=float, default=None)
    p.add_argument("--fill-p90-max", type=float, default=None)
    p.add_argument("--glow-px", type=int, default=None, help=f"Rand um die Textzone, der NICHT als Rahmen zaehlt (Standard {FD.GLOW_PX}); kleiner = weniger unbekannte Pixel")
    p.add_argument("--zone-dilate-px", type=int, default=None, help=f"Verbreiterung der Textzone (Standard {FD.ZONE_DILATE_PX})")
    p.add_argument("--zone-change-level", type=int, default=None, help=f"ab dieser Aenderung durch einen Kandidaten gilt ein Pixel als Text (Standard {FD.ZONE_CHANGE_LEVEL})")
    p.add_argument("--zone-methods", type=str, default=None,
                   help="Textzone nur aus diesen Methoden (Komma-Liste, z. B. SMART_INK_CELL) statt aus allen Kandidaten")
    p.add_argument("--show-pairs", nargs="*", default=None,
                   help="Paare erzwingen und voll ausgeben, z. B. G24:G15 G17:G18 (Labels wie in index.html desselben Laufs)")
    p.add_argument("--fit-gain-min", type=float, default=DOM_GAIN_MIN, help="kleinster Gain des Hauptkanals fuer 'gleicher Rahmen'")
    p.add_argument("--fit-gain-max", type=float, default=DOM_GAIN_MAX, help="groesster Gain des Hauptkanals (3.0 = Helligkeitsvarianten zusammenfuehren)")
    p.add_argument("--content-pairs", nargs="*", default=None,
                   help="Paare im Inhaltsvergleich nach vorn holen und voll ausgeben, z. B. R052:G41 (auch verschiedene Zellgroesse)")
    p.add_argument("--edge-alpha-tol", type=int, default=None,
                   help="Randpixel mit abweichendem Alpha (> N) beim Randvergleich ausnehmen (Kanten-Varianten desselben Assets); "
                        "hoechstens 15 %% des Rands duerfen so abweichen")
    p.add_argument("--fit-merge", action="store_true",
                   help="Vorschau: Gruppen zusammenfuehren, die sich nur durch Gain/Offset der Farbe unterscheiden")
    p.add_argument("--fit-res-median", type=float, default=2.5, help="erlaubter Restabstand (Median) nach dem Fit")
    p.add_argument("--fit-res-p90", type=float, default=6.0, help="erlaubter Restabstand (p90) nach dem Fit")
    p.add_argument("--fit-raw-max", type=float, default=20.0, help="max. Abstand (Median) VOR dem Fit, sonst andere Farbe")
    p.add_argument("--fit-off-max", type=float, default=15.0, help="max. |Offset| je Kanal beim Fit")
    p.add_argument("--interior-median-max", type=float, default=None, help=f"Standard {FD.INTERIOR_MEDIAN_MAX}")
    p.add_argument("--interior-p90-max", type=float, default=None, help=f"Standard {FD.INTERIOR_P90_MAX}")
    p.add_argument("--tail-frac-max", type=float, default=None,
                   help=f"Anteil Randpixel mit grosser Abweichung, Standard {FD.RIM_CLEAN_TAIL_FRAC_MAX} (fern vom Text) / {FD.RIM_TAIL_FRAC_MAX} (ganzer Rand)")
    p.add_argument("--tail-level", type=float, default=None, help=f"ab dieser Abweichung zaehlt ein Randpixel zum Schweif, Standard {FD.RIM_TAIL_LEVEL}")
    a = p.parse_args(argv)
    if a.zone_methods:
        _restrict_zone([x.strip() for x in a.zone_methods.split(",") if x.strip()])
    DOM_GAIN_MIN, DOM_GAIN_MAX = a.fit_gain_min, a.fit_gain_max
    EDGE_ALPHA_TOL = a.edge_alpha_tol
    if a.glow_px is not None:
        FD.GLOW_PX = a.glow_px
    if a.zone_dilate_px is not None:
        FD.ZONE_DILATE_PX = a.zone_dilate_px
    if a.zone_change_level is not None:
        FD.ZONE_CHANGE_LEVEL = a.zone_change_level
    if a.interior_median_max is not None:
        FD.INTERIOR_MEDIAN_MAX = a.interior_median_max
    if a.interior_p90_max is not None:
        FD.INTERIOR_P90_MAX = a.interior_p90_max
    if a.tail_frac_max is not None:
        FD.RIM_CLEAN_TAIL_FRAC_MAX = a.tail_frac_max
        FD.RIM_TAIL_FRAC_MAX = max(a.tail_frac_max, FD.RIM_TAIL_FRAC_MAX)
    if a.tail_level is not None:
        FD.RIM_TAIL_LEVEL = a.tail_level
    if a.gate_level is not None:     # wirkt in frame_donors nur auf Info-Felder (agree), nicht auf die Gruppenentscheidung
        S.GATE_LEVEL = a.gate_level
    if a.rim_median_max is not None:
        FD.RIM_MEDIAN_MAX = a.rim_median_max
    if a.fill_median_max is not None:
        FD.FILL_BY_RESULT_MEDIAN_MAX = a.fill_median_max
    if a.fill_p90_max is not None:
        FD.FILL_BY_RESULT_P90_MAX = a.fill_p90_max
    run = a.run.expanduser()
    build(run, a.ranking.expanduser() if a.ranking else None, a.ranker.expanduser() if a.ranker else None,
          (a.out or run / "group_sheet").expanduser(), a.top, a.size_tol, a.fit_merge, a.fit_res_median, a.fit_res_p90,
          a.show_pairs, [x.strip() for x in a.zone_methods.split(",") if x.strip()] if a.zone_methods else None,
          a.content_pairs,
          a.fit_raw_max, a.fit_off_max)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

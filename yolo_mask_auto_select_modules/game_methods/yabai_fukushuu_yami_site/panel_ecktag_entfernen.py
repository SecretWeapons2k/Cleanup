#!/usr/bin/env python3
"""Schrift aus Panel-Sprites entfernen (farbunabhaengig) — Yabai! Fukushuu Yami Site.

Adapter um das Originalskript ~/Downloads/entfernen_allgemein.py.
Die Bildlogik ist unveraendert uebernommen; zusaetzlich:
  METHOD   — Metadaten (id, game, description)
  detect() — streng: anwendbar? + Begruendung (Crash-Faelle => nicht anwendbar)
  clean()  — uint8-Schnittstelle + Maske der zulaessigen Aenderungsbereiche
CLI unveraendert:  python3 panel_ecktag_entfernen.py <eingabe.png> [<eingabe.alp>]
                   --out <ausgabeordner> [--name <basisname>]
"""
import os
import argparse
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ndi
import scipy.sparse as sp, scipy.sparse.linalg as spl

METHOD = dict(
    id="PANEL_ECKTAG",
    game="yabai_fukushuu_yami_site",
    description="Entfernt Text/Etiketten aus Panel-Sprites (Ecktag-Spiegelung + "
                "Hintergrundmodell, harmonisches Fuellen). Aendert Alpha nur in "
                "den Panel-Bounding-Boxen.",
)

# ---------------- Parameter (hier anpassen, siehe Doku) ----------------
P = dict(
    body_alpha=250,      # Alpha >= Wert = Panelkoerper (Schatten hat weniger)
    min_area=200,        # kleinste Komponente, die als Panel gilt
    tag_rows=9,          # Zeilen oben, in denen nur der Tag liegt (Panelrand beginnt tiefer)
    seam_x_off=21,       # Spiegelnaht Oberkante: tx1 + Wert  (Kante dort flach)
    seam_y_frac=0.33,    # Spiegelnaht Linkskante: Anteil von tx1 (Tag-Unterkante)
    zone_pad_x=5, zone_pad_y=6,
    d_inner=6,           # Text wird nur ab Abstand d>=Wert maskiert (Rand hat eigene Farben)
    res_thr=7.0,         # L1-Abweichung vom Hintergrundmodell = Text/Glow
    dil=5,               # Dilatation fuer Glow-Auslauf (px, ellipse)
    core_b=140, core_bmr=30, core_dil=15,   # Startmaske: helle blaue Textkerne
    sigmas=(8, 12, 16, 20, 26), lut_bins=80, prof_dmax=14,
    blend_d0=6, blend_d1=10, ramp=4,
)

# Flag (Default AUS): Kontur-RGB (d < d_inner) im Tagbereich vom Spiegel statt
# Modell+Fill. Spiegelquelle ist tagfrei (Tag nur oben links); Rampen-Gewicht
# t ueber d => Naht Kontur/Innen unsichtbar. Ohne Flag bit-identisch zum Original.
ECKTAG_MIRROR_CONTOUR_RGB = os.environ.get("ECKTAG_MIRROR_CONTOUR_RGB", "") == "1"


def _panels(alpha8):
    """Komponenten mit Alpha > 0 und Flaeche > min_area (wie im Originalskript)."""
    alpha8 = np.asarray(alpha8, np.uint8)
    if alpha8.ndim != 2 or alpha8.size == 0:
        return []
    n, lab, st, _ = cv2.connectedComponentsWithStats((alpha8 > 0).astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in st[i, :4]) for i in range(1, n) if st[i, 4] > P['min_area']]


def _geometry_ok(A, w, h):
    """Prueft die Crash-Voraussetzungen des Skripts fuer EIN Panel (bool)."""
    top = np.where((A[:P['tag_rows']] > 0).any(0))[0]
    if len(top) == 0:
        return False
    tx1 = int(top.max())
    SX = tx1 + P['seam_x_off']
    SY = int(P['seam_y_frac'] * tx1)
    return 2 * SX < w and 2 * SY < h


def change_mask(rgb, alpha):
    """Maske der zulaessigen Aenderungsbereiche (Panel-Bounding-Boxen), wie clean().
    Ohne gueltige Panelgeometrie: leer (dann greift die detect()-Filterung in main())."""
    alpha8 = np.asarray(alpha, np.uint8)
    m = np.zeros(alpha8.shape, bool)
    for (x, y, w, h) in _panels(alpha8):
        m[y:y + h, x:x + w] = True
    return m


def detect(rgb, alpha):
    """Streiche Applicability-Pruefung. -> (anwendbar, Begruendung).

    rgb uint8 (H,W,3), alpha uint8 (H,W). Nicht anwendbar, wenn kein Panel die
    Geometrie-Voraussetzungen des Skripts erfuellt (leere Tag-Zeilen,
    Spiegelindex außerhalb, kein Panelkoerper).
    """
    alpha8 = np.asarray(alpha, np.uint8)
    if alpha8.ndim != 2 or alpha8.size == 0:
        return False, "alpha ist leer"
    if alpha8.shape[0] < 2 * P['tag_rows'] or alpha8.shape[1] < 2 * (P['tag_rows'] + P['seam_x_off']):
        return False, "Bild zu klein fuer Ecktag-Geometrie"
    h, w = alpha8.shape
    panels = _panels(alpha8)
    if not panels:
        return False, f"kein Panel mit Alpha > 0 und Flaeche > {P['min_area']} px"
    for (x, y, pw, ph) in panels:
        A = alpha8[y:y + ph, x:x + pw]
        if not _geometry_ok(A, pw, ph):
            return False, f"Panel ({x},{y}) {pw}x{ph}: Tag-Zeilen leer oder Spiegelnaht außerhalb"
        B = A >= P['body_alpha']
        if not B.any():
            return False, f"Panel ({x},{y}): kein Panelkoerper (Alpha >= {P['body_alpha']})"
        d = cv2.distanceTransform(B.astype(np.uint8), cv2.DIST_L2, 5)
        inner = B & (d >= P['d_inner'])
        if inner.sum() < 50:
            return False, f"Panel ({x},{y}): zu wenig Inneres fuer Textverarbeitung ({int(inner.sum())} px)"
    return True, f"{len(panels)} Panel(e) mit gueltiger Ecktag-Geometrie"


def harmonic_fill(C, unk):
    h, w = unk.shape; idx = -np.ones((h, w), int); ii = np.argwhere(unk); idx[unk] = np.arange(len(ii))
    n = len(ii); rows = []; cols = []; vals = []; rhs = np.zeros((n, C.shape[2]))
    for k, (r, c) in enumerate(ii):
        nb = [(r+1, c), (r-1, c), (r, c+1), (r, c-1)]; nb = [(a, b) for a, b in nb if 0 <= a < h and 0 <= b < w]
        rows.append(k); cols.append(k); vals.append(len(nb))
        for a, b in nb:
            if unk[a, b]: rows.append(k); cols.append(idx[a, b]); vals.append(-1)
            else: rhs[k] += C[a, b]
    M = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tocsc(); out = C.copy()
    lu = spl.splu(M)
    for c in range(C.shape[2]): out[unk, c] = lu.solve(rhs[:, c])
    return out


def edge_profile(C, d, valid, dmax):
    prof = np.zeros((dmax+1, 3), np.float32); b = np.rint(d).astype(int)
    for k in range(dmax+1):
        m = valid & (b == k)
        prof[k] = np.median(C[m], axis=0) if m.sum() > 5 else prof[max(k-1, 0)]
    return prof


def render(prof, d):
    b = np.clip(d, 0, len(prof)-1); lo = np.floor(b).astype(int); hi = np.minimum(lo+1, len(prof)-1)
    f = (b-lo)[..., None]; return prof[lo]*(1-f) + prof[hi]*f


def background_model(C, B, d, known):
    """Hintergrund = Randprofil (d<=6) + Glow-Modell LUT(gauss(Panelform)) (d>=10).
    Gibt Modellbild und Fehler auf bekannten Pixeln zurueck."""
    prof = edge_profile(C, d, known, P['prof_dmax'])
    Bp = np.pad(B.astype(np.float32), 60); best = None; kn6 = known & (d >= P['blend_d0'])
    nb = P['lut_bins']
    for sg in P['sigmas']:
        S = cv2.GaussianBlur(Bp, (0, 0), sg)[60:-60, 60:-60]
        bins = np.clip((S*nb).astype(int), 0, nb-1); lut = np.full((nb, 3), np.nan, np.float32)
        for k in range(nb):
            m = kn6 & (bins == k)
            if m.sum() > 8: lut[k] = np.median(C[m], axis=0)
        ok = ~np.isnan(lut[:, 0]); ix = np.arange(nb)
        if ok.sum() < 4: continue
        for c in range(3): lut[:, c] = np.interp(ix, ix[ok], lut[ok, c])
        M = lut[bins]; err = np.abs(M-C)[kn6].mean()
        if best is None or err < best[0]: best = (err, sg, M)
    if best is None:
        raise RuntimeError("Hintergrundmodell: kein gueltiges Sigma (best=None)")
    err, sg, Mg = best
    wd = np.clip((d-P['blend_d0'])/(P['blend_d1']-P['blend_d0']), 0, 1)[..., None]
    Mod = render(prof, np.maximum(d, 1))*(1-wd) + Mg*wd
    return Mod, prof, err, sg


def _clean_float(rgb, alpha, log=print):
    """Original-Logik, unveraendert (float32 0..255). Gibt (out_rgb, out_alpha, panels)."""
    out_rgb = rgb.copy(); out_alpha = alpha.copy()
    panels = _panels(alpha.astype(np.uint8) if alpha.dtype != np.uint8 else alpha)
    info = []
    for pi, (x, y, w, h) in enumerate(panels):
        A = alpha[y:y+h, x:x+w].copy(); C = rgb[y:y+h, x:x+w].copy()
        # 1. Silhouette unter dem Tag
        tx1 = np.where((A[:P['tag_rows']] > 0).any(0))[0].max()
        SX = tx1 + P['seam_x_off']; SY = int(P['seam_y_frac']*tx1)
        ZX = tx1 + P['zone_pad_x']; ZY = int(0.33*tx1) + P['zone_pad_y']
        xs = np.arange(SX); ys = np.arange(SY)
        Atop = A[:SY][:, 2*SX-xs]; Aleft = A[2*SY-ys][:, :SX]
        An = A.copy(); An[:SY, :ZX] = np.minimum(Atop, Aleft)[:, :ZX]
        zone = np.zeros((h, w), bool); zone[:ZY, :ZX] = True
        B = An >= P['body_alpha']
        d = cv2.distanceTransform(B.astype(np.uint8), cv2.DIST_L2, 5)
        inner = B & (d >= P['d_inner'])
        # 2. Textmaske: Startschaetzung aus hellen blauen Kernen, dann iterativ gegen Hintergrundmodell
        core = (C[..., 2] > P['core_b']) & (C[..., 2]-C[..., 0] > P['core_bmr']) & inner
        mask = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P['core_dil'],)*2)) > 0
        for it in range(4):
            known = B & ~mask & ~zone & (d >= 1)
            Mod, prof, err, sg = background_model(C, B, d, known)
            res = np.abs(C-Mod).sum(-1)
            anom = (res > P['res_thr']) & inner
            anom = cv2.dilate(anom.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (P['dil'],)*2)) > 0
            mask = anom | (it == 0)*mask
        txt = anom & (d >= 4)
        # 3. Fuellen: Modell + glatt fortgesetztes Residuum
        known = B & ~txt & ~zone & (d >= 1)
        Mod, prof, err, sg = background_model(C, B, d, known)
        unk = (txt | zone) & B
        Rf = harmonic_fill(np.where(known[..., None], C-Mod, 0.0), unk)
        Cn = C.copy(); Cn[unk] = np.clip(Mod[unk]+Rf[unk], 0, 255)
        aa = zone & ~B & (An > 0); Cn[aa] = prof[1]
        gone = zone & (An == 0); Cn[gone] = prof[1]
        xx, yy = np.meshgrid(np.arange(w), np.arange(h))
        ramp = np.clip((ZX-xx)/P['ramp'], 0, 1)*np.clip((ZY-yy)/P['ramp'], 0, 1)
        Wt = np.where((xx < ZX) & (yy < ZY), ramp, 1.0); Wt = np.where(txt | (zone & (An != A)), 1.0, Wt)
        Cn = C*(1-Wt[..., None]) + Cn*Wt[..., None]
        if ECKTAG_MIRROR_CONTOUR_RGB:
            # Kontur (d < d_inner) im Tagbereich: RGB vom Spiegel (scharf), Inneres
            # bleibt Modell+Fill. Gewicht t rampet 1->0 ueber d_inner => keine Naht.
            yv = min(SY, h); xv = min(ZX, w)
            if yv > 0 and xv > 0:
                yy = np.arange(yv)[:, None]; xx = np.arange(xv)[None, :]
                cT = 2*SX - xx; rL = 2*SY - yy
                okT = cT < w; okL = rL < h
                srcT = C[yy, np.clip(cT, 0, w-1)]; srcL = C[np.clip(rL, 0, h-1), xx]
                # Spiegelquellen alpha-gewichtet mitteln (engeres Spiegelalpha = sicherer);kein willkuerlicher Schwarz-Pick
                wT = np.clip(Atop[:yv, :xv], 0, 255).astype(np.float32) * okT
                wL = np.clip(Aleft[:yv, :xv], 0, 255).astype(np.float32) * okL
                Mir = (srcT * wT[..., None] + srcL * wL[..., None]) / np.maximum(wT + wL, 1e-6)[..., None]
                t = np.clip((P['d_inner'] - d[:yv, :xv]) / P['d_inner'], 0, 1)[..., None]
                mm = (zone & B)[:yv, :xv] & ((wT + wL) > 0)
                Cn[:yv, :xv] = np.where(mm[..., None], Cn[:yv, :xv]*(1-t) + Mir*t, Cn[:yv, :xv])
        out_rgb[y:y+h, x:x+w] = np.clip(Cn, 0, 255); out_alpha[y:y+h, x:x+w] = An
        info.append((pi, tx1, round(float(err), 2), sg, int(txt.sum())))
        log(f'Panel {pi:2d}: tag_x1={tx1} sigma={sg} Modellfehler={err:.2f} Textpixel={int(txt.sum())}')
    return out_rgb, out_alpha, panels


def clean(rgb, alpha, log=lambda *a: None):
    """Einheitliche Schnittstelle: uint8 RGB + uint8 Alpha -> (out_rgb, out_alpha, mask).

    mask = Bounding-Boxen der behandelten Panels (zulaessige Aenderungsbereiche;
    das Skript schreibt Alpha/RGB nur in diese Boxen). Panels, deren Logik
    crashen wuerde (tx1 leer, Spiegelnaht außerhalb, best=None), werden
    uebersprungen statt den Lauf abzubrechen.
    """
    rgb8 = np.asarray(rgb, np.uint8); alpha8 = np.asarray(alpha, np.uint8)
    panels = _panels(alpha8)
    try:
        o_rgb, o_alpha, _ = _clean_float(rgb8.astype(np.float32), alpha8.astype(np.float32), log=log)
    except Exception as e:  # Crash-Fall (tx1 leer, Spiegelnaht, best=None): Original zurück,
        log(f"clean uebersprungen: {e}")  # Lauf geht weiter, keine Teilaelnderung
        return rgb8.copy(), alpha8.copy(), np.zeros(rgb8.shape[:2], bool)
    out_rgb = np.clip(np.rint(o_rgb), 0, 255).astype(np.uint8)
    out_alpha = np.clip(np.rint(o_alpha), 0, 255).astype(np.uint8)
    mask = np.zeros(rgb8.shape[:2], bool)
    for (x, y, w, h) in panels:
        mask[y:y+h, x:x+w] = True
    return out_rgb, out_alpha, mask


def selftest(rgb8, a8, panels):
    """Nach dem Fuellen darf das Panelinnere vom Hintergrundmodell nirgends abweichen,
    und es darf keine hellen blauen Kerne geben."""
    bad = 0; core = 0
    for (x, y, w, h) in panels:
        A = a8[y:y+h, x:x+w]; C = rgb8[y:y+h, x:x+w].astype(np.float32)
        B = A >= P['body_alpha']; d = cv2.distanceTransform(B.astype(np.uint8), cv2.DIST_L2, 5)
        inner = B & (d >= 12)
        Mod, _, _, _ = background_model(C, B, d, B & (d >= 1))
        bad += int(((np.abs(C-Mod).sum(-1) > 3*P['res_thr']) & inner).sum())
        core += int(((C[..., 2] > P['core_b']) & (C[..., 2]-C[..., 0] > P['core_bmr']) & inner).sum())
    return bad, core


def _fringe_rgb(out_rgb, out_alpha):
    """Randverarbeitung aus dem Original-__main__ (in Funktion gezogen, Logik
    unveraendert): RGB in transparenten Pixeln wie im Original-JPG."""
    vis = out_alpha > 0
    dist, idx = ndi.distance_transform_edt(~vis, return_indices=True)
    fringe = np.where(dist <= 1.5, 0.7, np.where(dist <= 2.5, 0.3, 0.0))[..., None]
    return np.clip(np.rint(np.where(vis[..., None], out_rgb, out_rgb[idx[0], idx[1]]*fringe)), 0, 255).astype(np.uint8)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('png'); ap.add_argument('alp', nargs='?')
    ap.add_argument('--out', default='.'); ap.add_argument('--name'); a = ap.parse_args()
    im = np.array(Image.open(a.png).convert('RGBA')).astype(np.float32); H, W = im.shape[:2]
    rgb = im[..., :3]; alpha = im[..., 3]
    if a.alp:
        alpha = np.frombuffer(open(a.alp, 'rb').read(), np.uint8).reshape(H, W).astype(np.float32)
    out_rgb, out_alpha, panels = _clean_float(rgb, alpha)
    a8 = np.clip(np.rint(out_alpha), 0, 255).astype(np.uint8)
    rgb8 = _fringe_rgb(out_rgb, a8)
    name = a.name or os.path.splitext(os.path.basename(a.png))[0]; os.makedirs(a.out, exist_ok=True)
    Image.fromarray(np.dstack([rgb8, a8]), 'RGBA').save(f'{a.out}/{name}.png')
    Image.fromarray(rgb8, 'RGB').save(f'{a.out}/{name}.jpg', quality=95, subsampling=0)
    open(f'{a.out}/{name}.alp', 'wb').write(a8.tobytes())
    bad, core = selftest(rgb8, a8, panels)
    print(f'Selbsttest: Abweichungspixel={bad}, helle Blaukerne={core}')
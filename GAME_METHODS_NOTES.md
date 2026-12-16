# GAME_METHODS_NOTES (Schritt 0 — Analyse vor Änderung)

Stand: 2026-12-16. Spiel: Yabai! Fukushuu Yami Site → Slug `yabai_fukushuu_yami_site`.
Bestätigt vom Nutzer: Stage-2-Filler in der METHODS-Registry (stage2.py), Opt-in über
`--game <slug>` bzw. `--methods`. Standard ohne `--game` bleibt unverändert.

## 1. Wo Kandidaten erzeugt / registriert / ausgewertet / gewählt werden

Es gibt zwei getrennte Kandidatensysteme, KEIN registry.py:

### A) Hauptpipeline (YOLO-Distanz-Wettbewerb) — NICHT der ANDOCK-PUNKT
- Kandidaten = boolesche Masken, nicht Callables: `candidate_masks.build_image_mask_set()`
  (`candidate_masks.py:44-88`), `ImageMaskSet.candidates: dict[int|str, np.ndarray]`
  (`candidate_masks.py:23-32`). Dedup: `group_identical_masks()` (`candidate_masks.py:111-130`,
  usage `pipeline.py:342`). LaMa-Fill pro Kandidat (`pipeline.py:380-409`), Scoring
  `score_candidate()` (`scoring.py:793-804`), Auswahl `select_candidate()` (`scoring.py:1241-1525`).
  Bericht: `winner_report.csv` (`pipeline.py:213`), `debug_candidates/candidate_scores.csv` (`pipeline.py:214`).

### B) Stage-2-Sieb (stage2.py) — DER ANDOCK-PUNKT
- Registry: `METHODS: dict[str, tuple[filler, MaskFn]]` (`stage2.py:193-215`).
  Kandidaten-Signatur: `MaskFn = Callable[[rgb, alpha, boxes], np.ndarray]` → bool-Maske (`stage2.py:193`).
  Filler-Tags: `lama`, `lama_cell`, `donor`, `sibling`, `sibling_v1`, `frame_donor`.
- Auswahl: `--methods` Komma-Liste, validiert gegen METHODS (`stage2.py:225-227`, 610-613);
  DEFAULT_METHODS ohne SIBLING*/FRAME_DONOR. `--select` = Regionsauswahl (`stage2.py:263-290`), NICHT Methodenwahl.
- Schreiben pro Filler: Zweige in `stage2.py:373-537` (donor/sibling liefern eigenes Ergebnis;
  lama/lama_cell nutzen LaMa). Neuer Filler braucht einen Zweig dort.

## 2. Farbreihenfolge, Typen, Alpha
- Überall RGB (PIL): `io_utils.rgb_array()` → `(RGB uint8, alpha uint8)` (`io_utils.py:170-175`);
  cv2 nutzt `COLOR_RGB2LAB`/`COLOR_RGB2GRAY`. Nie BGR. Das Skript rechnet intern mit
  float32 (0..255) und Blau−Rot — Adapter konvertiert uint8→float32→uint8.
- Masken: bool (`np.asarray(mask) > 0`). Alpha: uint8 0..255, eigener Kanal.

## 3. Abhängigkeiten (uv/venv)
- Kein pyproject.toml/requirements/uv.lock; nur `.venv/`. Vorhanden: scipy 1.17.1
  (`scipy.ndimage`, `scipy.sparse`, `scipy.sparse.linalg` ✓), cv2 4.11.0, numpy 1.26.4,
  PIL 9.5.0, skimage 0.24.0. → Das Skript läuft ohne neue Abhängigkeiten.

## 4. test_method_registry_is_consistent — warum er fällt
`tests/test_stage2.py:79-82` exige filler ∈ `("lama","telea")`; METHODS enthält jetzt
`donor`, `lama_cell`, `frame_donor`, `sibling` → `AssertionError: 'donor' not found ...`.
Der Test ist veraltet (Baseline-Fehlschlag). Nutzer-Anweisung: NICHT anfassen.
Ein neuer Filler-Eintrag ändert die Fehlermenge nicht (derselbe einzelne Test).

## 5. ANDOCK-Punkt für den neuen Kandidaten
- stage2.py: neuer METHODS-Eintrag `PANEL_ECKTAG` mit dünner Adapter-Funktion
  `(rgb, alpha, boxes) -> bool-Maske` und neuem Fill-Zweig (eigenes Ergebnis aus `clean()`,
  Stil donor/sibling). Opt-in: nur bei `--game <slug>` (und/oder explizit in `--methods`),
  NICHT in DEFAULT_METHODS. Ohne `--game`: Registry-Durchlauf unverändert → 130 Bilder
  bitidentisch zu `~/cleanup_compare/survey/golden_fix1.md5`.
- Skript-Fakten (entfernen_allgemein.py, 152 Zeilen): Parameterdict `P`; `clean(rgb, alpha)`
  float32 → (out_rgb, out_alpha, panels); Startmaske Blau−Rot; Crash-Risiken:
  `tx1` bei leeren Tag-Zeilen (ValueError), `2*SX >= w` / `2*SY >= h` (IndexError),
  `background_model` ohne gültiges Sigma (`best = None` → TypeError). Alle drei müssen
  in `detect()` als "nicht anwendbar" mit Grund fallen, nicht den Lauf abbrechen.
  `__main__`-Randverarbeitung (Fringe, Zeilen 141-146) → in Funktion ziehen, Ausgabe
  bleibt byte-identisch (PNG/JPG/ALP).

## 6. Betroffenheit bestehender Tests
- Nur stage2.py (METHODS-Eintrag + Fill-Zweig + `--game`-Option) und neue Dateien.
  test_write_scope.py / test_footprint_write.py (fix1) unberührt. Golden fix1 bleibt Referenz.
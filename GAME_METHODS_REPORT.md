# GAME_METHODS_REPORT

Spiel: Yabai! Fukushuu Yami Site → Slug `yabai_fukushuu_yami_site`.
Methode: `PANEL_ECKTAG` (Text/Etikett aus Panel-Sprites), Stage-2-Filler, Opt-in via `--game`.

## Umsetzung
- `game_methods/` (registry.py, README.md, `yabai_fukushuu_yami_site/`): Einheitliche Schnittstelle
  `METHOD` / `detect(rgb,alpha)->(bool,grund)` / `clean(rgb,alpha)->(rgb,alpha,maske)`; Bildlogik des
  Originalskripts unveraendert (float32 intern, Blau−Rot-Startmaske). Originalskript als
  `entfernen_allgemein.py.orig` ins Paket verschoben (nach Schritt 4).
- Crash-Faelle (tx1 leer, Spiegelnaht außerhalb, best=None) => detect "nicht anwendbar" mit Grund;
  clean() gibt bei Exception das Original zurück (kein Lauf-Abbruch). Unused `inpaint_biharmonic` entfernt;
  `__main__`-Randverarbeitung in `_fringe_rgb()` gezogen.
- stage2.py: METHODS-Eintrag + Fill-Zweig `game_panel_ecktag` (eigenes Ergebnis, Aenderung nur in der
  Deklarationsmaske = Panel-Bounding-Boxen), `--game`-Option, detect-Filter pro Bild, Miss-CSV, Stats.
  NICHT in DEFAULT_METHODS; `--methods PANEL_ECKTAG` ohne `--game` => Fehler. Backup: stage2.py.bak_game_methods.
- test_method_registry_is_consistent nicht angefasst (Baseline-Fehlschlag, unveraendert).

## Verifikation
- Suite: 6 failed (genau die bekannten), 186 passed (174 + 12 neue in tests/test_game_methods.py).
- Ohne `--game` (FRAME_DONOR-Verifikation, STAGE2_GM_GOLDEN): 130/130 bitidentisch zu golden_fix1.md5.
  Auch im `--game`-Lauf (STAGE2_GM_GAME3): FRAME_DONOR-Ergebnisse 130/130 identisch.
- CLI byte-identisch (Original vs. Modul): PNG/JPG/ALP auf m003_000/001/002 — alle 9 Dateien gleich.
- `--game`-Lauf: 2173 Ergebniszeilen (981 PANEL_ECKTAG); 60/130 Bilder mit Kandidat, 70 ohne
  (gruende in game_method_misses.csv: meist "Tag-Zeilen leer oder Spiegelnaht außerhalb").
- Vorschauen (RGB + Alpha, vorher/nachher): 60 Dateien in ~/cleanup_compare/GM_PREVIEW/.
- Kandidat wird mit denselben Kriterien gewertet (Feature-Zeilen wie alle anderen), kein Bonus;
  selftest des Skripts nur Info, nicht Auswahlkriterium.

## Offene Punkte
- Keine Blocker. Ranker-Nutzung: `uv run python build_ranker.py ~/cleanup_compare/STAGE2_GM_GAME3`.
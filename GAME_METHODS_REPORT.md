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

## Nachpruefung (GM_CHECK)
- Proxy-Messung (Pipeline hat keine numerischen Scores): unveraendertes Tinte-Pixel
  (unchanged_ink_px, kleiner=besser) je Region PANEL_ECKTAG vs. FRAME_DONOR aus stage2_features.csv.
- game_method_wins.tsv: 60 Bilder angeboten; 973/977 vergleichbare Regionen PE-gewonnen, 4 zweiter
  Platz, mittlerer Abstand 1937.5 Tinte-Pixel. Dateien in ~/cleanup_compare/GM_CHECK/.
- 5 zufaellige Miss-Bilder (miss_*_orig_alpha.png): alle Grund "Tag-Zeilen leer oder Spiegelnaht
  aussen"; 4 davon das Top-Banner-Panel (0,0) 1056x71 => detect() wirkt fuer Banner streng.
- 5 Gewinner m003_015..019 (corner6x): geaenderte Pixel ausserhalb Deklarationsmaske = 0;
  full/ enthaelt das Ergebnis nach Island-Entfernung + Protection (echtes Endergebnis).
- Export-Roundtrip (export_game.py, Policy hybrid): RGB-/Alpha-Diff je Bild 0/0. Roher Vergleich
  gegen res zeigt Diffs nur unter Alpha=0 (Policy schreibt dort die Quelle) — kein Fehler.
- Golden: survey/golden_game1.md5, 190 Eintraege (130 FRAME_DONOR + 60 PANEL_ECKTAG).

## Nachpruefung 2 (echtes Scoring, GM_CHECK)
- Echtes score_candidate (unveraendert, gleiches ImageMaskSet je Bild, nur Änderungsmaske
  unterschiedlich): PANEL_ECKTAG gewinnt 18/60 (30%), FRAME_DONOR 42/60; mittlerer Abstand
  0.068 (PE-Siege) bzw. 0.115 (FD-Siege). -> game_method_wins_real.tsv + Summary-JSON.
- weightet score_candidate Alpha? JA: source_visible/final_visible = Alpha>16 fliessen
  durch alle Komponenten.
- Bewertungsflächen unterscheiden sich stark: PE mittl. 142157 px vs. FD 18524 px (7,7x),
  Jaccard 0,05-0,20 (Median 0,13) -> Vergleich nicht flächenneutral; Proxy (973/977) zählte
  nur Tinte-Pixel in der Region, echtes Score bestraft das grosse Ummalen des ganzen Panels.
- Inhaltsverlust im Panel (geaendert, weder Korridor-Text noch Spiegelnaht-Ecke): 121639 px
  über 60 Bilder, Max 4730 px (m005_011). -> game_method_content_loss.tsv, Top-5 contentloss_*_4x.png.
- Banner-Misses: 60x Panel (0,0) 1056x71; tx1=1055 (Tinte ueber volle Breite) => Spiegelnaht
  SX=1076/SY=348 aussenhalb => detect() lehnt ab. 6x-Vorschauen bannermiss_*_6x.png.
- Sanity: 3 Bilder, Box-Abdeckung durch YOLO-Ref 0,97-0,99, box_on_ink 0,38-0,44, Maskensatz plausibel.
- Dateien: ~/cleanup_compare/GM_CHECK/ (TSV, JSON, contentloss_*_4x.png, bannermiss_*_6x.png, sanity_*_overlay.png).


## Nachpruefung 3 (GM_CHECK: Donor-Kontext, Niederlagen, Banner)
- Donor-Kontext (game_method_wins_context.tsv): 4/60 Bilder haben regionen ohne FD-Donor
  (alle R4:no_tile, Donor-Anteil 0.94); Pearson(Abstand, Donor-Anteil)=0.29 -> schwach,
  Donor-Kontext erklaert den Score-Abstand nicht. Davon: 1 PE-Sieg (m003_001), 3 FD-Siege.
- 5 knappste PE-Niederlagen (niederlage_*_3x6x.png, Panel inneres 3x + Ecke 6x):
  m005_011 (0.0008), m003_000 (0.004), m004_009 (0.014), m004_012 (0.022), m005_006 (0.023).
- 60 Banner-Bilder (banner_winner_stats.tsv): Gewinner immer FRAME_DONOR; Score min 0.035 /
  Median 0.323 / max 0.354; Rest-Tinte im Banner-Median 57% (34-68%), mittl. 9470 px.
- FD entfernt Banner-Text nicht; Scores mittelmassig => eigenes Banner-Verfahren scheint
  sinnvoll (detect() lehnt Banner aktuell ab, Spiegelnaht aussen). Beispiele: banner_example_*.


## Banner-Frage (GM_CHECK: banner5_*)
- 5 Banner (m006_000/016, m007_000/016, m008_010) 3x: Original|FD|Diff|Tintenmaske ->
  banner5_*_3x.png; Statistik banner5_text_share.tsv.
- Schaetzung: verbliebene Tinte ~100% Rahmen/Ornament (vollhohe gerahmte Bloecke), Text 0%.
  Quelle hat Text (m006_000: 7194 Text / 11614 Rahmen px; m008_010: 8640/4084), FD-Rest nur
  Rahmen => FD hat Banner-Text bereits entfernt.
- Anomalie-Test saturiert (100% anomal): Rahmen weicht ebenfalls ab; Kriterium = Geometrie.
- Fazit: eigenes Banner-Textverfahren hat kaum Resttext zu entfernen; Restfehler = Rahmen.


## Nachpruefung 4 (GM_CHECK: Donor e69a / Rot-Zeile, nur Messung)
- M1: 10/10 e69a-Regionen in Zeile 4 = Rote Zeile (y273-354, red% 57-69); Zeilen 1-3+5 blau/violett.
- M3: e69a nie in Zeile 5 (Spiegelzeile); 0/144 Footprints ausserhalb Zeile 4.
- M4: Rot-Zeile-Footprint 22-46% Blau/Violett-Tint (Hue 210-280 = Panel-Hintergrund); FD tilgt auf 0% -> Tint ist Design, Donor tilgt ihn.
- M2: FD weiter von natuerlicher Zeilenfarbe als Original (behaelt Tint); nur 2/10 nahe Nachbarfarbe.
- M5: e69a mean|Delta|=26.2 ueber 144 Regionen - hoechste Verschiebung unter haeufigen Donoren (Bank ~12-22).
- Fazit: e69a korrekter Zeilen-Donor (Rot), tilgt aber Panel-BG-Tint -> Farbverschiebung, kein Residue-Remove.


## Ecke-Messung (optional, PANEL_ECKTAG Tag-Zone, nur Messung)
- Tag-Zone-Kontur im PE-Ergebnis: RGB-Gradient ~1.0-1.7 (glatt); Spiegelquelle/Gegenecke ~10.5 (scharf), Farbe aehnlich (Delta ~3-5).
- -> RGB-Kontur aus Spiegelseite (wie Alpha) uebernommen wuerde Ecke ~10x schaerfer; Inneres bleibt Modell/Fuellung.
- Vorschlag (nicht umgesetzt): hinter Flag Default aus; ohne Flag alle 130 bitidentisch zu golden_game1.md5. Overlays C1_corner8x_*_6x/8x.

## Ecktag-Mirror-Kontur (Flag ECKTAG_MIRROR_CONTOUR_RGB, Default aus)
- Umsetzung: Kontur-Pixels (d<6) nehmen RGB als alpha-gewichtete Mittelung beider Spiegelquellen; ohne Flag 190/190 bitidentisch zu golden_game1.
- Quelle tag-frei: Violett-Anteil Top 0.447% / Links 0.923% (<1% gesamt); Worst ~5% (Glow-Bleed nahe SY).
- ringL1 + Band-6-10-Delta unveraendert (Flag nur Kontur); 6 Panels: Sharpness steigt (174->228 etc.), Seam-Step faellt (67->51 etc).
- Rescore 60: 9 Flips FD->PE, PE-Wins 18->27, gap_min 0.000758->0.000445. Echter --game-Lauf mit Flag ON bestaetigt dieselben 9 Flips.
- Rekonstruktion vs echter Lauf: PE weicht um ~97 px/Bild ab (gesamt 5803, worst 165). Ursache: ~200 px/Bild (14232/593706 = 2.4 %) liegen im change_mask, aber ausserhalb der Schreibmaske (box_mask & territory: 9052 in Box / 5180 ausserhalb). Der echte Lauf schreibt sie nicht (bleibt Original), die Rekonstruktion dunkelte sie ab — begruendet, nicht 0.
- golden_game2.md5 aus echtem Lauf neu geschrieben: 60 PE geaendert (Flag), 60 FD geaendert (vorheriger Sibling-Bank-Drift, nicht vom Flag; FD ctrl==flagon 129/130 = deterministisch). Overlays C2_mirror8x_*, C3_flip8x_*.

## Bank-Drift-Check 2026-12-16 (reine Messung, nichts zurückgedreht)
- frame_donor_members.json zuletzt 2026-11-30 00:37:31 (Swap mit .bak_families in derselben Sekunde); Unterschied: identische 107 Familien/Donors/Tiles, 77 Familien mit geänderten Member-Listen (1179 vs 1103 Einträge).
- FD-Drift GAME4_ctrl vs golden_game1 = 61 Bilder (60 = exakt die PE-Kandidaten, + m000_005); Liste in drift_images.tsv.
- Ursache ist NICHT die Bank: FD-only ohne --game — bak-Wiederherstellung (temporäre Bank-Kopie): 130/130 bitidentisch zu golden_fix1, aktueller Bank: 130/130, beide Runs diff 0 → Bankwechsel ist FD-output-neutral.
- Echte Ursache der GAME4_ctrl/flagon-Drift: Lauf ohne --class-donor-map (Rekonstruktion ohne Map reproduziert ctrl 129/130, nomap vs golden = 60); m000_005 = Einmal-Abweichung nur im ctrl-Run (flagon/GAME3/GOLDEN/FIX_1 = golden; nicht flag-bedingt).
- Kein golden_bank2 nötig — Goldens gelten unter beiden Bank-Zuständen; Bank unangetastet. golden_game1/game2/fix1.md5 nach golden/ kopiert und eingecheckt.

## GAME5 OFF/ON-Check (ECKTAG_MIRROR_CONTOUR_RGB, nur Messung, 2026-12-16)
- Namensfrage: DONOR (donor.py, stage2.py:203) ≠ FRAME_DONOR (frame_donors.py, :213) — zwei Methoden, keine Umbenennung; GAME5-Läufe ohne --methods FRAME_DONOR → FD-Golden ohne Gegenstück (Laufparameter, nicht Drift).
- Goldens: golden_game1.md5 (190) = md5+basename über GM_GAME3/full (gm_check.py:127-133); OFF-PE vs golden_game1-PE = 0/60 Abweichung → Flag aus bitidentisch bestätigt.
- OFF vs ON: PE 60/60 verschieden (erwartet); geänderte px je Bild 8932–12156, ges. 588526; Alpha überall identisch; 0 px außerhalb change_mask (game5_off_on_pe.tsv).
- Nicht-PE: LaMa-Methoden 85/910 weichen ab (median 1 px) — GPU-Nichtdeterminismus zweier Läufe, nicht das Flag (Flag nur in panel_ecktag_entfernen.py:47/204).
- verify_golden.sh im Repo-Root (Argument: run-Ordner): GAME5_OFF → 60 identisch / 130 fehlend (erwartet), GM_GAME3 → 190/190.

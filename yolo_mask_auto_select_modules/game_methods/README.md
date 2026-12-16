# game_methods

Spielspezifische Cleaning-Methoden als Zusatz-Kandidaten. Sie konkurrieren
ueber die normale Stage-2-Auswahl (gleiche Kriterien, kein Bonus) und sind
nur Opt-in: ohne `--game <slug>` bleibt die Ausgabe unveraendert.

## Struktur

    game_methods/
      registry.py                    sammelt + filtert Methoden pro Spiel
      README.md
      <spielname_slug>/              Kleinbuchstaben, Unterstriche
        __init__.py                  exponiert `methods = [...]`
        <methode>.py                 METHOD, detect(), clean()

## Neue Methode hinzufügen

1. Neues Spiel-Package anlegen (oder vorhandenes erweitern):
   `game_methods/<slug>/__init__.py` mit `methods = [<modul>, ...]`.
2. Modul mit einheitlicher Schnittstelle:
   - `METHOD = dict(id=..., game="<slug>", description=...)`
   - `detect(rgb, alpha) -> (bool, str)` — anwendbar? begruendung; muss
     konservativ sein (Crash-Faelle des Skripts => nicht anwendbar).
   - `clean(rgb, alpha) -> (out_rgb, out_alpha, change_mask)` — uint8 RGB/Alpha;
     `change_mask` = areas, in denen die Methode etwas aendern darf.
   - rgb/alpha sind uint8; die Bildlogik des Skripts bleibt unveraendert
     (Adapter konvertiert intern auf float32).
3. Slug in `registry.GAME_PACKAGES` ergaenzen.
4. In stage2.py: Filler-Eintrag in METHODS + Fill-Zweig + `--game`-Option.
5. Test in tests/test_game_methods.py: detect positiv/negativ, Crash-Faelle,
   Aenderungen nur in der Maske, Auswahl mit/ohne `--game`.

## Regeln

- Bildlogik/Parameter des Originalskripts aendern nicht.
- Ohne `--game`: alle 130 Referenzbilder bitidentisch (golden_fix1.md5).
- `test_method_registry_is_consistent` ist ein bekannter Baseline-Fehlschlag
  und wird nicht angefasst.
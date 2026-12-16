"""Registry der spielspezifischen Methoden.

Verwendung aus stage2.py:
    from game_methods import registry
    methods = registry.applicable(rgb, alpha, game)  # -> [(method, grund)]
Ohne `game` (oder unbekanntem Slug): leere Liste -> kein Zusatz-Kandidat.
"""
import importlib
import pkgutil

import numpy as np

GAME_PACKAGES = ("yabai_fukushuu_yami_site",)


def known_games():
    return list(GAME_PACKAGES)


def _game_mod(slug):
    pkg = __package__ or "game_methods"      # funktioniert als Teilpaket und standalone
    full = f"{pkg}.{slug}"
    try:
        return importlib.import_module(full)
    except ImportError:
        return importlib.import_module(f"game_methods.{slug}")


def all_methods():
    """Alle registrierten Methoden-Module (ohne Applicability-Pruefung)."""
    out = []
    for slug in GAME_PACKAGES:
        mod = _game_mod(slug)
        out.extend(getattr(mod, "methods", []))
    return out


def detect_states(rgb, alpha, game):
    """Alle Spiel-Methoden mit detect()-Ergebnis: [(method, ok, grund)]."""
    if not game:
        return []
    out = []
    for m in all_methods():
        if m.METHOD.get("game") != game:
            continue
        ok, reason = m.detect(rgb, alpha)
        out.append((m, ok, reason))
    return out


def applicable(rgb, alpha, game):
    """Methoden fuer `game`, gefiltert durch detect(). -> [(method, grund)].

    rgb: uint8 (H, W, 3), alpha: uint8 (H, W). Nicht anwendbare Methoden
    werden mit Grund verworfen (Grund nur fuer Bericht/Doku).
    """
    return [(m, r) for m, ok, r in detect_states(rgb, alpha, game) if ok]
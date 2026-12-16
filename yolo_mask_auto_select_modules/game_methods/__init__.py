"""Spielspezifische Cleaning-Methoden als Zusatz-Kandidaten.

Jedes Spiel-Package unter game_methods/ exponiert `methods`: eine Liste von
Modul-Objekten mit den Attributen METHOD (dict: id, game, description),
detect(rgb, alpha) -> (bool, grund) und clean(rgb, alpha) -> (rgb, alpha, mask).
rgb/alpha sind uint8 (RGB, eigener Alphakanal). registry.py sammelt und filtert.
"""
from . import registry  # noqa: F401
from . import yabai_fukushuu_yami_site  # noqa: F401
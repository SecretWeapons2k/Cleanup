"""Tests for the game-specific method adapter (game_methods/) and its stage-2 integration."""
import unittest

import numpy as np

from yolo_mask_auto_select_modules.game_methods import registry
from yolo_mask_auto_select_modules.game_methods.yabai_fukushuu_yami_site import panel_ecktag_entfernen as gm
from yolo_mask_auto_select_modules.stage2 import METHODS, parse_args

SLUG = "yabai_fukushuu_yami_site"


def _fixture_applicable():
    """Synthetisches Bild, fuer das detect() groen auschlaegt (Panel mit Ecktag-Geometrie)."""
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (100, 120, 3), dtype=np.uint8)
    alpha = np.zeros((100, 120), np.uint8)
    alpha[19:100, 10:110] = 255        # Panelkoerper unter den Tag-Zeilen
    alpha[10:19, 10:25] = 255          # Tag: tx1=14, SX=35, 2*SX=70 < 100; SY=4, 2*SY=8 < 80
    return rgb, alpha


class RegistryTests(unittest.TestCase):
    def test_known_games_and_methods(self):
        self.assertIn(SLUG, registry.known_games())
        ids = [m.METHOD["id"] for m in registry.all_methods()]
        self.assertIn("PANEL_ECKTAG", ids)
        self.assertEqual(gm.METHOD["game"], SLUG)

    def test_applicable_without_game_is_empty(self):
        rgb, alpha = _fixture_applicable()
        self.assertEqual(registry.applicable(rgb, alpha, None), [])
        self.assertEqual(registry.applicable(rgb, alpha, "unbekannt"), [])

    def test_applicable_with_game(self):
        rgb, alpha = _fixture_applicable()
        res = registry.applicable(rgb, alpha, SLUG)
        self.assertEqual([m.METHOD["id"] for m, _ in res], ["PANEL_ECKTAG"])


class DetectTests(unittest.TestCase):
    def test_positive(self):
        rgb, alpha = _fixture_applicable()
        ok, reason = gm.detect(rgb, alpha)
        self.assertTrue(ok, reason)

    def test_negative_no_panels(self):
        rgb = np.zeros((80, 120, 3), np.uint8)
        alpha = np.zeros((80, 120), np.uint8)
        ok, reason = gm.detect(rgb, alpha)
        self.assertFalse(ok)
        self.assertIn("kein Panel", reason)

    def test_negative_empty_tag_rows(self):
        rgb, alpha = _fixture_applicable()
        alpha[:28, :] = 0                       # Tag-Zeilen leer => tx1 nicht definiert
        ok, reason = gm.detect(rgb, alpha)
        self.assertFalse(ok)
        self.assertIn("Tag-Zeilen leer", reason)

    def test_negative_mirror_out_of_bounds(self):
        rgb, alpha = _fixture_applicable()
        alpha[10:19, 10:25] = 0                 # kein Tag => tx1 = letzter Body-Column (SX zu gross)
        ok, reason = gm.detect(rgb, alpha)
        self.assertFalse(ok)

    def test_no_crash_on_degenerate_inputs(self):
        for alpha in (np.zeros((2, 2), np.uint8), np.zeros((0, 5), np.uint8), np.full((30, 30), 255, np.uint8)):
            rgb = np.zeros((*alpha.shape, 3), np.uint8)
            ok, reason = gm.detect(rgb, alpha)  # darf nicht werfen
            self.assertIsInstance(ok, bool)


class CleanTests(unittest.TestCase):
    def test_output_shape_dtype_and_change_scope(self):
        rgb, alpha = _fixture_applicable()
        out_rgb, out_alpha, mask = gm.clean(rgb, alpha)
        self.assertEqual(out_rgb.shape, rgb.shape)
        self.assertEqual(out_alpha.shape, alpha.shape)
        self.assertEqual(out_rgb.dtype, np.uint8)
        self.assertEqual(mask.dtype, bool)
        outside = ~mask
        self.assertTrue(np.array_equal(out_rgb[outside], rgb[outside]))
        self.assertTrue(np.array_equal(out_alpha[outside], alpha[outside]))

    def test_crash_case_returns_original_without_aborting(self):
        # Zufallsbild: die Modelllogik kann scheitern; clean() muss das Original zurückgeben,
        # keine Teilaeenderung, kein Exception.
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 255, (60, 60, 3), dtype=np.uint8)
        alpha = np.zeros((60, 60), np.uint8)
        alpha[25:55, 5:55] = 255
        alpha[25:34, 5:12] = 255
        out_rgb, out_alpha, mask = gm.clean(rgb, alpha)
        self.assertEqual(out_rgb.shape, rgb.shape)
        self.assertEqual(mask.dtype, bool)
        outside = ~mask
        self.assertTrue(np.array_equal(out_rgb[outside], rgb[outside]))


class MirrorContourFlagTests(unittest.TestCase):
    """ECKTAG_MIRROR_CONTOUR_RGB (default off): only contour RGB inside the change mask may change."""

    def test_flag_default_is_off(self):
        self.assertFalse(gm.ECKTAG_MIRROR_CONTOUR_RGB)

    def test_flag_on_preserves_alpha_and_change_scope(self):
        rgb, alpha = _fixture_applicable()
        base_rgb, base_alpha, mask = gm.clean(rgb, alpha)          # default off
        orig = gm.ECKTAG_MIRROR_CONTOUR_RGB
        try:
            gm.ECKTAG_MIRROR_CONTOUR_RGB = True
            on_rgb, on_alpha, _ = gm.clean(rgb, alpha)
        finally:
            gm.ECKTAG_MIRROR_CONTOUR_RGB = orig
        self.assertTrue(np.array_equal(base_alpha, on_alpha))      # alpha untouched by the flag
        self.assertTrue(np.array_equal(base_rgb[~mask], rgb[~mask]))
        diff = (on_rgb != base_rgb).any(-1)
        self.assertFalse(diff[~mask].any())                        # diff confined to the change mask


class SelectionTests(unittest.TestCase):
    def test_default_methods_exclude_game_method(self):
        args = parse_args(["--stage1-run", "/tmp/irrelevant", "--output", "/tmp/irrelevant"])
        self.assertIsNone(args.game)
        self.assertNotIn("PANEL_ECKTAG", [m.strip() for m in args.methods.split(",")])
        self.assertEqual(METHODS["PANEL_ECKTAG"][0], "game_panel_ecktag")

    def test_game_option_exists_and_is_opt_in(self):
        self.assertIn(SLUG, registry.known_games())
        args = parse_args(["--stage1-run", "/tmp/irrelevant", "--output", "/tmp/irrelevant", "--game", SLUG])
        self.assertEqual(args.game, SLUG)


if __name__ == "__main__":
    unittest.main()
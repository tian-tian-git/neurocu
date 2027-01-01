"""Tests for coord_spaces: the single documented formula per coordinate space."""
from __future__ import annotations

import unittest

from neurocu.contracts import from_norm1000
from neurocu.providers import coord_spaces as cs

W, H = 1920, 1080


class TestNorm1000(unittest.TestCase):
    def test_matches_contracts_from_norm1000_over_grid(self):
        for x in range(0, 1000, 37):
            for y in range(0, 1000, 53):
                got = cs.norm1000_to_screen(x, y, W, H)
                want = from_norm1000(x, y, W, H)
                self.assertAlmostEqual(got[0], want[0], places=9)
                self.assertAlmostEqual(got[1], want[1], places=9)

    def test_exact_values(self):
        self.assertEqual(cs.norm1000_to_screen(640, 770, W, H), (1228.8, 831.6))

    def test_upper_edge_clamped_to_last_pixel(self):
        # contracts.from_norm1000(1000) == screen_w (off-screen); we clamp to screen_w - 1.
        self.assertEqual(cs.norm1000_to_screen(1000, 1000, W, H), (1919.0, 1079.0))

    def test_out_of_range_clamped(self):
        self.assertEqual(cs.norm1000_to_screen(-50, 5000, W, H), (0.0, 1079.0))

    def test_round_trip_identity_on_grid(self):
        for v in (0, 1, 333, 640, 999):
            px, py = cs.norm1000_to_screen(v, v, W, H)
            self.assertEqual(cs.screen_to_norm1000(px, py, W, H), (v, v))

    def test_screen_to_norm1000_uses_contracts_norm1000(self):
        self.assertEqual(cs.screen_to_norm1000(1228.8, 831.6, W, H), (640, 770))


class TestNorm999(unittest.TestCase):
    def test_exact_values_divisor_999(self):
        # px = x * screen_w / 999  (scale_max = 999, NOT 1000)
        px, py = cs.norm999_to_screen(500, 500, W, H)
        self.assertAlmostEqual(px, 500 * 1920 / 999, places=9)
        self.assertAlmostEqual(py, 500 * 1080 / 999, places=9)
        self.assertAlmostEqual(px, 960.960960960961, places=9)
        self.assertAlmostEqual(py, 540.540540540541, places=9)

    def test_third_of_grid_lands_on_exact_pixels(self):
        self.assertEqual(cs.norm999_to_screen(333, 333, W, H), (640.0, 360.0))

    def test_upper_edge_clamped_to_last_pixel(self):
        self.assertEqual(cs.norm999_to_screen(999, 999, W, H), (1919.0, 1079.0))

    def test_overshoot_clamped(self):
        self.assertEqual(cs.norm999_to_screen(1500, 1000, W, H), (1919.0, 1079.0))

    def test_negative_clamped(self):
        self.assertEqual(cs.norm999_to_screen(-1, -999, W, H), (0.0, 0.0))

    def test_screen_to_norm999_round_trip(self):
        for v in (0, 1, 250, 500, 750, 998):
            px, py = cs.norm999_to_screen(v, v, W, H)
            self.assertEqual(cs.screen_to_norm999(px, py, W, H), (v, v))

    def test_last_pixel_maps_back_to_998_by_linear_inverse(self):
        # 1919/1920 * 999 = 998.48 -> 998; the clamp at the edge is intentionally lossy.
        self.assertEqual(cs.screen_to_norm999(1919, 1079, W, H), (998, 998))


class TestGenericAndDispatch(unittest.TestCase):
    def test_norm_range_to_screen_generic(self):
        self.assertEqual(cs.norm_range_to_screen(5, 5, 10, 100, 50), (50.0, 25.0))
        self.assertEqual(cs.norm_range_to_screen(999, 999, 999, W, H), cs.norm999_to_screen(999, 999, W, H))
        self.assertEqual(cs.norm_range_to_screen(1000, 1000, 1000, W, H), cs.norm1000_to_screen(1000, 1000, W, H))

    def test_to_screen_dispatch_matches_dedicated_functions(self):
        for space, fn in (("pixels", cs.pixels_to_screen), ("norm1000", cs.norm1000_to_screen), ("norm999", cs.norm999_to_screen)):
            self.assertEqual(cs.to_screen(500, 400, space, W, H), fn(500, 400, W, H))
        self.assertEqual(cs.to_screen(500, 400, "0-999", W, H), cs.norm999_to_screen(500, 400, W, H))
        self.assertEqual(cs.to_screen(500, 400, "px", W, H), (500.0, 400.0))

    def test_from_screen_dispatch(self):
        self.assertEqual(cs.from_screen(500, 400, "pixels", W, H), (500.0, 400.0))
        self.assertEqual(cs.from_screen(5000, -5, "pixels", W, H), (1919.0, 0.0))
        self.assertEqual(cs.from_screen(1228.8, 831.6, "norm1000", W, H), (640.0, 770.0))
        self.assertEqual(cs.from_screen(960.0, 540.0, "norm999", W, H), (500.0, 500.0))

    def test_unknown_space_raises(self):
        with self.assertRaises(ValueError):
            cs.to_screen(1, 1, "norm2000", W, H)
        with self.assertRaises(ValueError):
            cs.from_screen(1, 1, "banana", W, H)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            cs.norm1000_to_screen(1, 1, 0, 1080)
        with self.assertRaises(ValueError):
            cs.norm_range_to_screen(1, 1, 0, W, H)
        with self.assertRaises(ValueError):
            cs.pixels_to_screen(1, 1, 1920, -1)

    def test_to_int_pixel_rounds_half_up_and_clamps(self):
        self.assertEqual(cs.to_int_pixel(1228.8, 831.6, W, H), (1229, 832))
        self.assertEqual(cs.to_int_pixel(2000, -3, W, H), (1919, 0))

    def test_pixels_clamped(self):
        self.assertEqual(cs.pixels_to_screen(-10, 5000, W, H), (0.0, 1079.0))


class TestRoundTripAndCrossVendor(unittest.TestCase):
    def test_round_trip_error_within_one_pixel(self):
        for space in ("norm1000", "norm999"):
            rep = cs.round_trip_error(space, W, H)
            self.assertLessEqual(rep["max_error_px"], 1.0, msg=f"{space}: {rep}")
            self.assertEqual(rep["samples"], 1001 if space == "norm1000" else 1000)

    def test_pixels_round_trip_is_zero(self):
        rep = cs.round_trip_error("pixels", W, H)
        self.assertEqual(rep["max_error_px"], 0.0)

    def test_cross_vendor_norm999_to_norm1000_error_le_1_5_px(self):
        # A point expressed on the Gemini/Qwen-CUA 0..999 grid, converted to the
        # canonical 0-1000 grid and back, must stay within 1.5 px.
        worst = 0.0
        for g in range(0, 1000, 7):
            px, py = cs.norm999_to_screen(g, g, W, H)
            n1000 = cs.screen_to_norm1000(px, py, W, H)
            bx, by = cs.norm1000_to_screen(n1000[0], n1000[1], W, H)
            worst = max(worst, abs(px - bx), abs(py - by))
        self.assertLessEqual(worst, 1.5)
        # sanity: the two grids are NOT the same formula
        self.assertNotEqual(cs.norm999_to_screen(999, 999, W, H), (999 * W / 1000.0, 999 * H / 1000.0))

    def test_small_screen_still_consistent(self):
        w, h = 800, 600
        self.assertEqual(cs.norm1000_to_screen(500, 500, w, h), (400.0, 300.0))
        px, py = cs.norm999_to_screen(999, 999, w, h)
        self.assertEqual((px, py), (799.0, 599.0))


if __name__ == "__main__":
    unittest.main()

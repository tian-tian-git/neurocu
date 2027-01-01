"""tracker 关联匹配、α-β 滤波与滚动重映射的标准库 unittest 测试。"""

import unittest
from dataclasses import dataclass

from neurocu.tracking.geometry import Rect
from neurocu.tracking.tracker import (
    AlphaBetaFilter,
    associate_tracks,
    remap_candidates_on_scroll,
)


@dataclass
class Candidate:
    name: str
    bbox: Rect
    visible: bool = True


@dataclass(frozen=True)
class FrozenCandidate:
    name: str
    bbox: Rect
    visible: bool = True


class TestAssociateTracks(unittest.TestCase):
    def test_basic_match_and_ordering(self):
        predicted = [Rect(0, 0, 10, 10), Rect(100, 100, 10, 10)]
        detected = [Rect(101, 100, 10, 10), Rect(0, 1, 10, 10)]
        matched, unmatched_pred, unmatched_det = associate_tracks(predicted, detected)
        self.assertEqual(matched, [(0, 1), (1, 0)])
        self.assertEqual(unmatched_pred, [])
        self.assertEqual(unmatched_det, [])

    def test_cost_above_threshold_cancels_pairing(self):
        matched, unmatched_pred, unmatched_det = associate_tracks(
            [Rect(0, 0, 10, 10)], [Rect(100, 100, 10, 10)], cost_thresh=0.6
        )
        self.assertEqual(matched, [])
        self.assertEqual(unmatched_pred, [0])
        self.assertEqual(unmatched_det, [0])

    def test_cost_equal_to_threshold_is_kept(self):
        matched, unmatched_pred, unmatched_det = associate_tracks(
            [Rect(0, 0, 10, 10)], [Rect(100, 100, 10, 10)], cost_thresh=1.0
        )
        self.assertEqual(matched, [(0, 0)])
        self.assertEqual(unmatched_pred, [])
        self.assertEqual(unmatched_det, [])
        matched2, _, _ = associate_tracks(
            [Rect(0, 0, 10, 10)], [Rect(100, 100, 10, 10)], cost_thresh=0.999999
        )
        self.assertEqual(matched2, [])

    def test_partial_match_sorted_unmatched(self):
        predicted = [
            Rect(0, 0, 10, 10),
            Rect(100, 0, 10, 10),
            Rect(200, 0, 10, 10),
        ]
        detected = [Rect(1, 0, 10, 10), Rect(500, 0, 10, 10)]
        matched, unmatched_pred, unmatched_det = associate_tracks(predicted, detected)
        self.assertEqual(matched, [(0, 0)])
        self.assertEqual(unmatched_pred, [1, 2])
        self.assertEqual(unmatched_det, [1])

    def test_empty_inputs(self):
        self.assertEqual(associate_tracks([], []), ([], [], []))
        self.assertEqual(associate_tracks([], [Rect(0, 0, 1, 1)]), ([], [], [0]))
        self.assertEqual(associate_tracks([Rect(0, 0, 1, 1)], []), ([], [0], []))

    def test_one_to_one_when_more_predictions_than_detections(self):
        predicted = [Rect(0, 0, 10, 10), Rect(0, 0, 10, 10)]
        detected = [Rect(0, 0, 10, 10)]
        matched, unmatched_pred, unmatched_det = associate_tracks(predicted, detected)
        self.assertEqual(len(matched), 1)
        self.assertEqual(len(unmatched_pred), 1)
        self.assertEqual(unmatched_det, [])


class TestAlphaBetaFilter(unittest.TestCase):
    def test_initial_state_has_zero_velocity_and_no_jump(self):
        f = AlphaBetaFilter(100, 200)
        self.assertEqual(f.vx, 0.0)
        self.assertEqual(f.vy, 0.0)
        self.assertEqual(f.dt, 1.0)
        self.assertEqual(f.predict(1000), (100.0, 200.0))
        self.assertEqual(f.predict(0), (100.0, 200.0))

    def test_predict_formula_and_purity(self):
        f = AlphaBetaFilter(0, 0)
        f.x, f.y, f.vx, f.vy = 5.0, -2.0, 10.0, -4.0
        self.assertEqual(f.predict(1500), (20.0, -8.0))
        self.assertEqual(f.predict(1500), (20.0, -8.0))
        self.assertEqual((f.x, f.y, f.vx, f.vy), (5.0, -2.0, 10.0, -4.0))

    def test_first_update_updates_position_and_velocity(self):
        f = AlphaBetaFilter(0, 0)
        x, y = f.update(10, 20)
        self.assertAlmostEqual(x, 7.0)
        self.assertAlmostEqual(y, 14.0)
        self.assertAlmostEqual(f.vx, 2.0)
        self.assertAlmostEqual(f.vy, 4.0)

    def test_constant_velocity_clean_sequence_predicts_exactly(self):
        f = AlphaBetaFilter(0, 0)
        for i in range(1, 60):
            f.update(2.5 * i, -1.5 * i)
        px, py = f.predict(1000.0)
        self.assertAlmostEqual(px, 2.5 * 60, places=5)
        self.assertAlmostEqual(py, -1.5 * 60, places=5)

    def test_initial_noise_prediction_error_below_one_fifth(self):
        initial_noise = 10.0
        f = AlphaBetaFilter(initial_noise, -initial_noise)
        for t in range(0, 45):
            f.update(10.0 * t, 5.0 * t)
        px, py = f.predict(1000.0)
        self.assertLess(abs(px - 10.0 * 45), initial_noise / 5.0)
        self.assertLess(abs(py - 5.0 * 45), initial_noise / 5.0)

    def test_dt_attribute_is_used_by_update(self):
        f = AlphaBetaFilter(0, 0)
        f.dt = 0.5
        for i in range(1, 70):
            f.update(4.0 * i, -2.0 * i)
        px, py = f.predict(1000.0)
        self.assertAlmostEqual(px, 4.0 * 69 + 8.0, places=5)
        self.assertAlmostEqual(py, -2.0 * 69 - 4.0, places=5)

    def test_invalid_dt_raises(self):
        f = AlphaBetaFilter(0, 0)
        f.dt = 0
        with self.assertRaises(ValueError):
            f.update(1, 1)


class TestRemapCandidatesOnScroll(unittest.TestCase):
    def test_raw_rect_returns_new_rect_and_keeps_original(self):
        original = Rect(10, 20, 30, 40)
        result = remap_candidates_on_scroll([original], 5, -10)
        self.assertEqual(len(result), 1)
        self.assertIsNot(result[0], original)
        self.assertEqual(result[0], Rect(15, 10, 30, 40))
        self.assertEqual(original, Rect(10, 20, 30, 40))
        self.assertFalse(hasattr(result[0], "visible"))

    def test_raw_rects_are_marked_visible_or_invisible(self):
        visible_bbox = Rect(0, 0, 100, 100)
        inside = Rect(10, 10, 20, 20)
        outside = Rect(90, 10, 20, 20)
        touching = Rect(90, 10, 10, 10)
        result = remap_candidates_on_scroll(
            [inside, outside, touching], 10, 0, visible_bbox
        )
        self.assertEqual(result[0], Rect(20, 10, 20, 20))
        self.assertEqual(result[1], Rect(100, 10, 20, 20))
        self.assertEqual(result[2], Rect(100, 10, 10, 10))
        self.assertTrue(result[0].visible)
        self.assertTrue(result[0].is_visible)
        self.assertFalse(result[1].visible)
        self.assertFalse(result[1].is_visible)
        self.assertFalse(result[2].visible)
        self.assertEqual(inside, Rect(10, 10, 20, 20))
        self.assertEqual(outside, Rect(90, 10, 20, 20))

    def test_bbox_objects_are_copied_and_marked(self):
        visible_bbox = Rect(0, 0, 100, 100)
        first = Candidate("first", Rect(10, 10, 20, 20), True)
        second = Candidate("second", Rect(90, 10, 20, 20), True)
        result = remap_candidates_on_scroll(
            [first, second], 10, 5, visible_bbox=visible_bbox
        )
        self.assertIsNot(result[0], first)
        self.assertIsNot(result[1], second)
        self.assertIsNot(result[0].bbox, first.bbox)
        self.assertEqual(result[0].bbox, Rect(20, 15, 20, 20))
        self.assertEqual(result[1].bbox, Rect(100, 15, 20, 20))
        self.assertTrue(result[0].visible)
        self.assertFalse(result[1].visible)
        self.assertEqual(first.bbox, Rect(10, 10, 20, 20))
        self.assertEqual(second.bbox, Rect(90, 10, 20, 20))
        self.assertTrue(second.visible)

    def test_frozen_dataclass_bbox_object_is_copied(self):
        original = FrozenCandidate("frozen", Rect(5, 5, 10, 10), True)
        result = remap_candidates_on_scroll(
            [original], -2, 3, visible_bbox=Rect(0, 0, 100, 100)
        )
        self.assertIsNot(result[0], original)
        self.assertEqual(result[0].bbox, Rect(3, 8, 10, 10))
        self.assertEqual(original.bbox, Rect(5, 5, 10, 10))
        self.assertTrue(result[0].visible)

    def test_no_visible_bbox_preserves_existing_visibility(self):
        original = Candidate("hidden", Rect(5, 5, 10, 10), False)
        result = remap_candidates_on_scroll([original], 1, 2)
        self.assertEqual(result[0].bbox, Rect(6, 7, 10, 10))
        self.assertFalse(result[0].visible)
        self.assertEqual(original.bbox, Rect(5, 5, 10, 10))

    def test_empty_and_invalid_element(self):
        self.assertEqual(remap_candidates_on_scroll([], 1, 2), [])
        with self.assertRaises(TypeError):
            remap_candidates_on_scroll([object()], 1, 2)


if __name__ == "__main__":
    unittest.main()

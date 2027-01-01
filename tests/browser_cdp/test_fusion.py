"""离线单元测试：三源投票融合（聚类、互证加成、遮挡仲裁、冲突取舍、输入校验）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from neurocu.browser_cdp.fusion import fuse_grounding, SOURCE_WEIGHTS  # noqa: E402


def hit(source, text, bbox, raw_score=1.0, visible=True, occluded=False, **extra):
    h = dict(text=text, bbox=bbox, source=source, raw_score=raw_score,
             visible=visible, occluded=occluded)
    h.update(extra)
    return h


TARGET = "保存"
BBOX_A = [1000, 500, 120, 40]     # 区域 A：center (1060, 520)
BBOX_B = [1400, 500, 120, 40]     # 区域 B：center (1460, 520)，与 A 相距 400px


class TestFusionBasic(unittest.TestCase):
    def test_three_source_agreement_wins(self):
        result = fuse_grounding(
            uia_hits=[hit("uia", "保存", BBOX_A, 0.9)],
            ocr_hits=[hit("ocr", "保存", [1005, 503, 118, 38], 0.8)],
            cdp_hits=[hit("cdp", "保存", BBOX_A, 0.95)],
            target_text=TARGET)
        self.assertTrue(result["found"])
        self.assertEqual(result["sources_agreed"], ["cdp", "uia", "ocr"])
        self.assertAlmostEqual(result["cluster_score"], 0.9 + 0.4, places=4)
        self.assertEqual(result["n_clusters"], 1)
        self.assertEqual((result["x"], result["y"]), (1060, 520))
        self.assertEqual(result["bbox"], BBOX_A)
        self.assertGreater(result["confidence"], 0.9)

    def test_two_source_bonus_025(self):
        result = fuse_grounding([], [], [
            hit("cdp", "保存", BBOX_A), hit("uia", "保存", [1004, 502, 120, 40]),
        ], TARGET)
        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["cluster_score"], 0.9 + 0.25, places=4)
        self.assertEqual(result["sources_agreed"], ["cdp", "uia"])

    def test_single_cdp_exact_found(self):
        result = fuse_grounding([], [], [hit("cdp", "保存", BBOX_A)], TARGET)
        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["cluster_score"], 0.9, places=4)

    def test_three_sources_beat_single_source_wrong_high_raw(self):
        # 区域 B：单源 OCR raw_score=1.0 但文本只子串匹配；区域 A：三源互证
        wrong = hit("ocr", "自动保存", BBOX_B, raw_score=1.0)
        result = fuse_grounding(
            uia_hits=[hit("uia", "保存", BBOX_A, 0.8)],
            ocr_hits=[wrong, hit("ocr", "保存", [1002, 501, 120, 40], 0.6)],
            cdp_hits=[hit("cdp", "保存", BBOX_A, 0.9)],
            target_text=TARGET)
        self.assertTrue(result["found"])
        self.assertEqual(result["bbox"], BBOX_A)      # 三源簇胜过单源高分错误
        self.assertEqual(result["n_clusters"], 2)

    def test_empty_inputs_not_found(self):
        result = fuse_grounding([], [], [], TARGET)
        self.assertFalse(result["found"])
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(result["sources_agreed"], [])


class TestFusionClustering(unittest.TestCase):
    def test_iou_merge_same_region(self):
        # IoU ≈ 0.74 ≥ 0.3 → 同簇（中心距 16px 也满足）
        result = fuse_grounding([], [], [
            hit("cdp", "保存", [1000, 500, 120, 40]),
            hit("uia", "保存", [1010, 505, 120, 40]),
        ], TARGET)
        self.assertEqual(result["n_clusters"], 1)

    def test_adjacent_buttons_not_merged(self):
        # 相邻按钮：间隙 8px，IoU=0，中心距 128px > 24px → 两簇不串
        a = hit("cdp", "保存", [100, 100, 120, 40])
        b = hit("cdp", "保存并关闭", [228, 100, 160, 40])
        result = fuse_grounding([], [], [a, b], TARGET)
        self.assertEqual(result["n_clusters"], 2)
        self.assertEqual(result["bbox"], [100, 100, 120, 40])   # 精确匹配簇胜出
        self.assertAlmostEqual(result["cluster_score"], 0.9, places=4)

    def test_center_distance_merge_small_offset(self):
        # IoU≈0.2 (<0.3) 但中心距 12px ≤24 → 仍同簇
        result = fuse_grounding([], [], [
            hit("cdp", "保存", [100, 100, 40, 40]),
            hit("ocr", "保存", [112, 100, 40, 40]),
        ], TARGET)
        self.assertEqual(result["n_clusters"], 1)
        self.assertEqual(len(result["sources_agreed"]), 2)


class TestFusionOcclusionArbitration(unittest.TestCase):
    def test_occluded_cdp_vs_clean_ocr(self):
        # CDP 精确但被弹窗遮挡（-0.5 → 0.4）；OCR 同文本干净可见（0.7）→ OCR 簇胜
        result = fuse_grounding(
            [], [hit("ocr", "保存", BBOX_B, 0.9)],
            [hit("cdp", "保存", BBOX_A, 0.95, occluded=True)], TARGET)
        self.assertTrue(result["found"])
        self.assertEqual(result["bbox"], BBOX_B)
        self.assertEqual(result["sources_agreed"], ["ocr"])

    def test_occluded_cdp_suppresses_pure_visual_residual(self):
        # 同一区域：CDP occluded=True，OCR 残影 → 仲裁压制（DOM 说被盖住，不可点击）
        result = fuse_grounding(
            [], [hit("ocr", "保存", BBOX_A, 0.9)],
            [hit("cdp", "保存", BBOX_A, 0.95, occluded=True)], TARGET)
        self.assertFalse(result["found"])
        self.assertIn("仲裁", result["reason"])

    def test_occluded_source_not_counted_in_agreement(self):
        # CDP 遮挡 + UIA 干净同簇：互证只算 1 个有效来源，无加成
        result = fuse_grounding(
            [hit("uia", "保存", BBOX_A, 0.8)], [],
            [hit("cdp", "保存", BBOX_A, 0.9, occluded=True)], TARGET)
        self.assertTrue(result["found"])
        self.assertAlmostEqual(result["cluster_score"], 0.85, places=4)
        self.assertEqual(result["sources_agreed"], ["uia"])

    def test_hidden_cdp_veto_over_ocr_residual(self):
        # CDP visible=False（DOM 隐藏）一票否决：OCR 视觉残影不可信
        result = fuse_grounding(
            [], [hit("ocr", "保存", BBOX_A, 0.99)],
            [hit("cdp", "保存", BBOX_A, 0.99, visible=False)], TARGET)
        self.assertFalse(result["found"])
        self.assertIn("一票否决", result["reason"])

    def test_hidden_cdp_veto_even_with_uia(self):
        result = fuse_grounding(
            [hit("uia", "保存", BBOX_A, 0.9)], [],
            [hit("cdp", "保存", BBOX_A, 0.9, visible=False)], TARGET)
        self.assertFalse(result["found"])

    def test_weak_substring_single_source_not_found(self):
        result = fuse_grounding([], [hit("ocr", "自动保存", BBOX_A)], [], TARGET)
        self.assertFalse(result["found"])   # 0.7*0.4=0.28 < 0.45


class TestFusionContract(unittest.TestCase):
    def test_viewport_coordinate_space_offset(self):
        # hit 声明 viewport 坐标 → 用 viewport_offset 平移到屏幕物理像素
        result = fuse_grounding([], [], [
            hit("cdp", "保存", [100, 100, 120, 40], coordinate_space="viewport"),
        ], TARGET, viewport_offset=(900, 400))
        self.assertTrue(result["found"])
        self.assertEqual(result["bbox"], [1000, 500, 120, 40])
        self.assertEqual((result["x"], result["y"]), (1060, 520))

    def test_output_schema_types(self):
        result = fuse_grounding([], [], [hit("cdp", "保存", BBOX_A)], TARGET)
        self.assertIsInstance(result["found"], bool)
        self.assertIsInstance(result["x"], int)
        self.assertIsInstance(result["y"], int)
        self.assertIsInstance(result["confidence"], float)
        self.assertIsInstance(result["reason"], str)
        self.assertEqual(len(result["bbox"]), 4)
        self.assertTrue(all(isinstance(v, int) for v in result["bbox"]))

    def test_source_weights_values(self):
        self.assertEqual(SOURCE_WEIGHTS, {"cdp": 0.9, "uia": 0.85, "ocr": 0.7})

    def test_invalid_bbox_raises(self):
        with self.assertRaises(ValueError):
            fuse_grounding([], [], [hit("cdp", "保存", [1, 2, 3])], TARGET)
        with self.assertRaises(ValueError):
            fuse_grounding([], [], [hit("cdp", "保存", [1, 2, -3, 4])], TARGET)

    def test_non_dict_hit_raises(self):
        with self.assertRaises(TypeError):
            fuse_grounding([], [], ["not-a-dict"], TARGET)


if __name__ == "__main__":
    unittest.main()

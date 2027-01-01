"""真实浏览器集成测试（≥8 个）：隔离无头 Chrome + 本地 127.0.0.1 随机端口 HTTP 页。

红线自检：
- 浏览器 --remote-debugging-port=0（随机端口），断言绝不为 9222；
- 测试结束对比启动前后 chrome/msedge PID 集合差集为空（零残留）；
- 全程不触碰真实鼠标键盘（只用 CDP 协议读取与 Emulation，不发 Input.dispatchMouseEvent）。
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path


from neurocu.browser_cdp import (  # noqa: E402
    CdpClient, IsolatedTestBrowser, query_dom_targets, to_screen_point,
    fuse_grounding, snapshot_browser_pids, css_viewport_to_screen_phys,
    screen_phys_to_css_viewport,
)
from .local_server import LocalPageServer  # noqa: E402

PAGE = "grounding_test.html"


class IntegrationBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pids_before_all = snapshot_browser_pids()
        cls.server = LocalPageServer().start()
        cls.browser = IsolatedTestBrowser().start()
        assert cls.browser.port != 9222, "严禁使用 9222 端口"
        cls.cdp = CdpClient(cls.browser.browser_ws_url, timeout=15.0)
        cls.page = cls.cdp.first_page_session()
        cls.page.navigate(cls.server.url(PAGE), wait_load=True, timeout=20.0)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.cdp.close()
        finally:
            cls.browser.stop()
            cls.server.stop()
        leftover = snapshot_browser_pids() - cls.pids_before_all
        print(f"\n[集成测试] 启动前浏览器PID数={len(cls.pids_before_all)}，"
              f"结束后差集={sorted(leftover)}")
        assert not leftover, f"残留本测试启动的浏览器进程: {sorted(leftover)}"

    def reset_view(self):
        self.page.evaluate("window.hideCover(); window.scrollTo(0, 0);")
        self.page.send("Emulation.clearDeviceMetricsOverride")


class TestDomGrounding(IntegrationBase):
    def test_01_exact_save_ranks_first(self):
        self.reset_view()
        targets = query_dom_targets(self.page, "保存")
        self.assertGreaterEqual(len(targets), 3)
        top = targets[0]
        self.assertEqual(top.selector, "#save")
        self.assertEqual(top.text, "保存")
        self.assertAlmostEqual(top.score, 1.0)
        self.assertFalse(top.occluded)
        self.assertTrue(top.visible and top.enabled)
        # 「另存为」0 分不入选；「保存并关闭」0.7 分排在其后
        self.assertNotIn("#save-as", [t.selector for t in targets])
        save_close = next(t for t in targets if t.selector == "#save-close")
        self.assertAlmostEqual(top.score - save_close.score, 0.3, places=6)

    def test_02_hidden_button_filtered(self):
        self.reset_view()
        targets = query_dom_targets(self.page, "保存")
        self.assertNotIn("#hidden-save", [t.selector for t in targets])

    def test_03_occluded_button_not_first(self):
        self.reset_view()
        self.page.evaluate("window.showCover();")
        targets = query_dom_targets(self.page, "保存")
        covered = next(t for t in targets if t.selector == "#covered-save")
        self.assertTrue(covered.occluded)
        self.assertAlmostEqual(covered.rank_score, 0.5)
        self.assertEqual(targets[0].selector, "#save")
        self.assertFalse(targets[0].occluded)

    def test_04_scroll_800_viewport_vs_page_coords(self):
        self.reset_view()
        self.page.evaluate("window.scrollTo(0, 800);")
        targets = query_dom_targets(self.page, "保存", max_results=20)
        scrolled = next(t for t in targets if t.selector == "#scroll-save")
        self.assertAlmostEqual(scrolled.scroll_y, 800.0)
        # rect_css 是实时视口坐标；rect_css_page = rect_css + scroll
        self.assertAlmostEqual(scrolled.rect_css_page[1] - scrolled.rect_css[1],
                               800.0, delta=0.01)
        # 与 DOM.getBoxModel 交叉验证（实测）：border quad == getBoundingClientRect，
        # 均为 CSS 视口坐标；content quad 会内缩 padding+border，不能用来对 rect
        doc = self.page.dom_get_document()
        node_id = self.page.dom_query_selector(doc["root"]["nodeId"], "#scroll-save")
        model = self.page.dom_get_box_model(node_id)["model"]
        quad = model["border"]
        bx, by = quad[0], quad[1]
        bw, bh = quad[2] - quad[0], quad[5] - quad[1]
        self.assertAlmostEqual(scrolled.rect_css[0], bx, delta=1.0)
        self.assertAlmostEqual(scrolled.rect_css[1], by, delta=1.0)
        self.assertAlmostEqual(scrolled.rect_css[2], bw, delta=1.0)
        self.assertAlmostEqual(scrolled.rect_css[3], bh, delta=1.0)
        # 视口内按钮的 rect_css_page 也随滚动一致
        top = next(t for t in targets if t.selector == "#save")
        self.assertAlmostEqual(top.rect_css_page[1] - top.rect_css[1], 800.0, delta=0.01)

    def test_05_dpr15_screen_pixels_exact(self):
        self.reset_view()
        self.page.send("Emulation.setDeviceMetricsOverride", {
            "width": 1280, "height": 900, "deviceScaleFactor": 1.5, "mobile": False})
        targets = query_dom_targets(self.page, "保存")
        top = targets[0]
        self.assertAlmostEqual(top.device_pixel_ratio, 1.5, places=3)
        origin = (100, 200)
        sx, sy = to_screen_point(top, origin)
        cx, cy = top.center_css
        self.assertLessEqual(abs(sx - (origin[0] + cx * 1.5)), 1.0)
        self.assertLessEqual(abs(sy - (origin[1] + cy * 1.5)), 1.0)
        # 往返：屏幕物理 → CSS 视口，误差 ≤1px
        bx, by = screen_phys_to_css_viewport(sx, sy, origin, 1.5)
        self.assertLessEqual(abs(bx - cx), 1.0)
        self.assertLessEqual(abs(by - cy), 1.0)

    def test_06_dpr20_screen_pixels_exact(self):
        self.reset_view()
        self.page.send("Emulation.setDeviceMetricsOverride", {
            "width": 1280, "height": 900, "deviceScaleFactor": 2.0, "mobile": False})
        targets = query_dom_targets(self.page, "保存")
        top = targets[0]
        self.assertAlmostEqual(top.device_pixel_ratio, 2.0, places=3)
        origin = (37, 91)
        sx, sy = to_screen_point(top, origin)
        cx, cy = top.center_css
        self.assertLessEqual(abs(sx - (origin[0] + cx * 2.0)), 1.0)
        self.assertLessEqual(abs(sy - (origin[1] + cy * 2.0)), 1.0)

    def test_07_role_filter_and_aria_fields(self):
        self.reset_view()
        links = query_dom_targets(self.page, "保存", role_filter="link")
        self.assertTrue(all(t.role == "link" for t in links))
        self.assertIn("#save-link", [t.selector for t in links])
        # input 的 placeholder 字段参与匹配
        inputs = query_dom_targets(self.page, "保存文件名")
        self.assertEqual(inputs[0].selector, "#save-input")
        self.assertEqual(inputs[0].matched_field, "placeholder")

    def test_08_fusion_with_real_cdp_hits(self):
        self.reset_view()
        targets = query_dom_targets(self.page, "保存")
        top = targets[0]
        dpr = top.device_pixel_ratio
        origin = (0, 120)   # 模拟内容区屏幕原点（物理像素）
        px, py = css_viewport_to_screen_phys(top.rect_css[0], top.rect_css[1], origin, dpr)
        phys_bbox = [px, py, top.rect_css[2] * dpr, top.rect_css[3] * dpr]
        cdp_hit = {"text": top.text, "bbox": phys_bbox, "source": "cdp",
                   "raw_score": top.score, "visible": True, "occluded": False}
        # UIA/OCR 模拟命中：同一物理区域加 ±3px 抖动
        uia_hit = dict(cdp_hit, source="uia", raw_score=0.8,
                       bbox=[phys_bbox[0] + 2, phys_bbox[1] + 1,
                             phys_bbox[2], phys_bbox[3]])
        ocr_hit = dict(cdp_hit, source="ocr", raw_score=0.6,
                       bbox=[phys_bbox[0] - 3, phys_bbox[1] + 2,
                             phys_bbox[2], phys_bbox[3]])
        result = fuse_grounding([uia_hit], [ocr_hit], [cdp_hit], "保存")
        self.assertTrue(result["found"])
        self.assertEqual(result["sources_agreed"], ["cdp", "uia", "ocr"])
        expected = to_screen_point(top, origin)
        self.assertLessEqual(abs(result["x"] - expected[0]), 3)
        self.assertLessEqual(abs(result["y"] - expected[1]), 3)

    def test_09_query_latency_ms(self):
        self.reset_view()
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            query_dom_targets(self.page, "保存")
            samples.append((time.perf_counter() - t0) * 1000.0)
        median = sorted(samples)[len(samples) // 2]
        print(f"\n[集成测试] query_dom_targets 耗时(ms): "
              f"{[round(s, 1) for s in samples]}，中位数={median:.1f}ms")
        self.assertLess(median, 500.0)   # 毫秒级定位（宽松上限防环境抖动）

    def test_10_disabled_and_link_roles(self):
        self.reset_view()
        targets = query_dom_targets(self.page, "保存")
        disabled = next(t for t in targets if t.selector == "#disabled-save")
        self.assertFalse(disabled.enabled)
        link = next(t for t in targets if t.selector == "#save-link")
        self.assertEqual(link.role, "link")
        div_btn = next(t for t in targets if t.selector == "#save-div")
        self.assertEqual(div_btn.role, "button")


if __name__ == "__main__":
    unittest.main(verbosity=2)

# -*- coding: utf-8 -*-
"""WinRT OCR 离线协议与边带缓存测试（迁移自已验收离线套件，仅测主树 neurocu.ocr）。"""
from __future__ import annotations

"""WinRtOcrClient 协议、超时重启、迟到响应丢弃、8 线程并发与 close 回收测试（全离线 mock）。"""

import json
import os
import queue
import random
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


from neurocu.ocr import (
    OcrEngineError,
    OcrTimeoutError,
    OcrWorkerCrashedError,
    ProbeWorkerTransport,
    WinRtOcrClient,
)


class _PipeReader:
    def __init__(self):
        self.q = queue.Queue()
        self.closed = False

    def push(self, item):
        self.q.put(item)

    def readline(self):
        item = self.q.get()
        if item is None:
            return b""
        return item

    def close(self):
        self.closed = True


class _PipeWriter:
    def __init__(self, on_line):
        self.on_line = on_line
        self.closed = False

    def write(self, data):
        for line in data.decode("utf-8").splitlines():
            if line.strip():
                self.on_line(line)
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.closed = True


class ScriptedProc:
    """可控假 worker 进程：stdout/stderr 行流、退出码、terminate/kill 全部可断言。"""

    def __init__(self, responder, stderr_lines=None, pid=10001):
        self.responder = responder
        self.stdin = _PipeWriter(self._on_write)
        self.stdout = _PipeReader()
        self.stderr = _PipeReader()
        self.pid = pid
        self._exit_code = None
        self.terminated = False
        self.killed = False
        self.wait_timeouts = []
        for line in (stderr_lines or []):
            self.stderr.push(line.encode("utf-8"))

    def _on_write(self, line):
        req = json.loads(line)
        if req.get("cmd") == "quit":
            self._exit_code = 0
            self.stdout.push(None)
            return
        for resp in self.responder(req, self):
            self.stdout.push(json.dumps(resp, ensure_ascii=False).encode("utf-8"))

    def poll(self):
        return self._exit_code

    def terminate(self):
        self.terminated = True
        self._exit_code = -15
        self.stdout.push(None)

    def kill(self):
        self.killed = True
        self._exit_code = -9
        self.stdout.push(None)

    def wait(self, timeout=None):
        self.wait_timeouts.append(timeout)
        return self._exit_code


def default_responder(req, proc=None):
    if req.get("cmd") == "ping":
        return [{"id": req["id"], "ok": True, "pong": True, "engine_lang": "zh-Hans-CN"}]
    if req.get("cmd") == "ocr":
        return [{
            "id": req["id"], "ok": True, "text": "OCR:" + str(req.get("image_path")),
            "engine_lang": "zh-Hans-CN",
            "lines": [{"text": "OCR:" + str(req.get("image_path")), "bbox": [0, 0, 100, 20],
                       "words": [{"text": "OCR:" + str(req.get("image_path")), "bbox": [0, 0, 100, 20]}]}],
        }]
    return [{"id": req["id"], "ok": True}]


class TestClientProtocol(unittest.TestCase):
    def _client(self, responder=None, **kwargs):
        procs = []
        stderr_lines = kwargs.pop("stderr_lines", None)
        responder = responder or default_responder

        def spawn_with_stderr():
            p = ScriptedProc(responder, stderr_lines=stderr_lines, pid=10000 + len(procs))
            procs.append(p)
            return p
        client = WinRtOcrClient(spawn_fn=spawn_with_stderr,
                                timeout_s=kwargs.pop("timeout_s", 1.0),
                                startup_timeout_s=kwargs.pop("startup_timeout_s", 2.0), **kwargs)
        return client, procs

    def test_default_worker_script_path_exists(self):
        client, _ = self._client()
        self.assertTrue(os.path.isfile(client.worker_script))
        self.assertTrue(client.worker_script.endswith("winrt_ocr_worker.ps1"))
        self.assertEqual(client.engine_lang, "zh-Hans-CN")
        client.close()

    def test_ping_returns_pong_and_engine_lang(self):
        client, _ = self._client()
        resp = client.ping()
        self.assertTrue(resp["pong"])
        self.assertEqual(resp["engine_lang"], "zh-Hans-CN")
        client.close()

    def test_ocr_file_returns_typed_result(self):
        client, _ = self._client()
        result = client.ocr_file("img_A.png")
        self.assertEqual(result.text, "OCR:img_A.png")
        self.assertEqual(result.engine_lang, "zh-Hans-CN")
        self.assertEqual(len(result.words), 1)
        self.assertEqual(result.words[0].bbox.w, 100)
        client.close()

    def test_startup_ping_unavailable_raises_and_cleans_process(self):
        def unavailable(req, proc):
            return [{"id": req["id"], "ok": False, "error": "winrt_unavailable: no engine"}]

        procs = []
        def spawn():
            p = ScriptedProc(unavailable)
            procs.append(p)
            return p
        with self.assertRaises(OcrEngineError):
            WinRtOcrClient(spawn_fn=spawn)
        self.assertEqual(procs[0]._exit_code, 0)

    def test_timeout_triggers_old_proc_termination_and_restart(self):
        procs = []

        def responder(req, proc):
            if req["cmd"] == "ping":
                return [{"id": req["id"], "ok": True, "pong": True, "engine_lang": "zh-Hans-CN"}]
            return []  # ocr 无响应，制造超时

        def spawn():
            p = ScriptedProc(responder if len(procs) == 0 else default_responder)
            procs.append(p)
            return p

        client = WinRtOcrClient(spawn_fn=spawn, timeout_s=0.1, startup_timeout_s=1.0)
        with self.assertRaises(OcrTimeoutError):
            client.ocr_file("hang.png")
        self.assertTrue(procs[0].terminated or procs[0].killed)
        self.assertEqual(client.restart_count, 1)
        self.assertEqual(client.ocr_file("after_restart.png").text, "OCR:after_restart.png")
        self.assertEqual(len(procs), 2)
        client.close()

    def test_worker_crash_eof_auto_reconnect(self):
        procs = []

        def crash_on_ocr(req, proc):
            if req["cmd"] == "ping":
                return [{"id": req["id"], "ok": True, "pong": True, "engine_lang": "en-US"}]
            proc.terminate()
            return []

        def spawn():
            p = ScriptedProc(crash_on_ocr if len(procs) == 0 else default_responder)
            procs.append(p)
            return p

        client = WinRtOcrClient(spawn_fn=spawn, timeout_s=0.5)
        with self.assertRaises(OcrWorkerCrashedError):
            client.ocr_file("crash.png")
        self.assertEqual(client.restart_count, 1)
        self.assertEqual(client.ocr_file("recovered.png").text, "OCR:recovered.png")
        client.close()

    def test_late_non_matching_id_response_dropped(self):
        def late_responder(req, proc):
            if req["cmd"] == "ping":
                return default_responder(req, proc)
            return [
                {"id": "stale_old_id", "ok": True, "text": "STALE"},
                {"id": req["id"], "ok": True, "text": "CORRECT"},
            ]

        client, _ = self._client(responder=late_responder)
        result = client.ocr_file("x.png")
        self.assertEqual(result.text, "CORRECT")
        self.assertEqual(client.late_responses_dropped, 1)
        client.close()

    def test_malformed_json_line_skipped(self):
        def noisy_responder(req, proc):
            return default_responder(req, proc)

        client, procs = self._client(responder=noisy_responder)
        procs[0].stdout.push(b"{not json")
        self.assertEqual(client.ocr_file("x.png").text, "OCR:x.png")
        client.close()

    def test_stderr_drain_does_not_block_with_many_lines(self):
        client, _ = self._client(stderr_lines=[f"stderr line {i}\n" for i in range(200)])
        started = time.perf_counter()
        self.assertEqual(client.ping()["pong"], True)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(len(client.stderr_tail), 50)
        self.assertEqual(client.stderr_tail[-1], "stderr line 199")
        client.close()

    def test_ocr_error_response_raises_ocr_engine_error(self):
        def fail_responder(req, proc):
            if req["cmd"] == "ping":
                return default_responder(req, proc)
            return [{"id": req["id"], "ok": False, "error": "file_not_found"}]

        client, _ = self._client(responder=fail_responder)
        with self.assertRaises(OcrEngineError) as ctx:
            client.ocr_file("missing.png")
        self.assertIn("file_not_found", str(ctx.exception))
        client.close()

    def test_eight_threads_concurrent_no_cross_talk(self):
        def jitter_responder(req, proc):
            if req["cmd"] == "ping":
                return default_responder(req, proc)
            time.sleep(random.uniform(0.0, 0.005))
            tag = "TAG:" + str(req["image_path"])
            return [{"id": req["id"], "ok": True, "text": tag, "lines": []}]

        client, _ = self._client(responder=jitter_responder)
        results = {}
        errors = []

        def worker(i):
            try:
                res = client.ocr_file(f"img_{i}.png")
                results[i] = res.text
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        for i in range(8):
            self.assertEqual(results[i], f"TAG:img_{i}.png")
        client.close()

    def test_close_terminates_mock_proc_and_blocks_further_writes(self):
        client, procs = self._client()
        self.assertTrue(client.is_alive())
        client.close()
        self.assertFalse(client.is_alive())
        self.assertEqual(procs[0]._exit_code, 0)
        self.assertTrue(procs[0].stdin.closed)
        with self.assertRaises(OcrEngineError):
            client.ping()

    def test_context_manager_closes_and_is_idempotent(self):
        client, procs = self._client()
        with client as c:
            self.assertTrue(c.is_alive())
        self.assertFalse(client.is_alive())
        client.close()  # 幂等
        self.assertEqual(procs[0]._exit_code, 0)

    def test_real_popen_child_reaped_on_close(self):
        """用真实 Python 子进程（非 PowerShell）验证 close() 不留孤儿进程。"""
        script = (
            "import sys, json\n"
            "for line in sys.stdin:\n"
            "    req=json.loads(line)\n"
            "    if req.get('cmd')=='quit':\n"
            "        sys.stdout.write(json.dumps({'id':req['id'],'ok':True,'bye':True})+'\\n'); sys.stdout.flush(); break\n"
            "    sys.stdout.write(json.dumps({'id':req['id'],'ok':True,'pong':True,'engine_lang':'mock'})+'\\n'); sys.stdout.flush()\n"
        )
        import subprocess
        proc = subprocess.Popen([sys.executable, "-B", "-c", script],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, bufsize=0)
        client = WinRtOcrClient(spawn_fn=lambda: proc, timeout_s=1.0)
        pid = proc.pid
        self.assertTrue(client.is_alive())
        self.assertTrue(client.ping()["pong"])
        client.close()
        self.assertFalse(client.is_alive())
        self.assertEqual(proc.poll(), 0)

    def test_ocr_png_bytes_writes_and_deletes_temp_file(self):
        with tempfile.TemporaryDirectory() as td:
            client, _ = self._client()
            result = client.ocr_png_bytes(b"\x89PNG\r\nfake", work_dir=td)
            self.assertTrue(result.text.startswith("OCR:"))
            self.assertEqual(os.listdir(td), [])
            client.close()

    def test_ocr_png_bytes_empty_returns_empty_result(self):
        client, _ = self._client()
        self.assertEqual(client.ocr_png_bytes(b"").text, "")
        client.close()

    def test_probe_worker_transport_offline(self):
        probe = ProbeWorkerTransport()
        self.assertTrue(probe.handle_line('{"id":"1","cmd":"ping"}')["pong"])
        self.assertTrue(probe.handle_line('{"id":"2","cmd":"quit"}')["bye"])
        self.assertEqual(len(probe.requests), 2)

    def test_ps1_worker_has_precise_generic_as_task_filter(self):
        ps1 = Path(__file__).resolve().parents[1] / "src" / "neurocu" / "ocr" / "winrt_ocr_worker.ps1"
        text = ps1.read_text(encoding="utf-8")
        self.assertIn("$_.IsGenericMethod", text)
        self.assertIn("$_.GetParameters().Count -eq 1", text)
        self.assertIn("MakeGenericMethod($ResultType)", text)
        self.assertIn("[Console]::Out.Flush()", text)
        self.assertFalse(any(l.strip().startswith("Write-Host") for l in text.splitlines()))
        self.assertIn("$null -eq $raw", text)
        self.assertIn("Dispose()", text)


"""types_def 契约类型、OcrSideband LRU 缓存/坐标映射/UIA 匹配测试（全离线 mock）。"""

import sys
import threading
import time
import unittest
from pathlib import Path


from neurocu.contracts import BBox, UIElement
from neurocu.ocr import OcrLineBox, OcrResult, OcrSideband, OcrWordBox, map_bbox_to_screen


class MockEngine:
    """纯内存 OCR 引擎，完全不启动子进程。"""

    def __init__(self, words=None, delay_s: float = 0.0):
        self.words = words or [("Approve", (10, 20, 60, 30)), ("42", (80, 20, 40, 30))]
        self.delay_s = delay_s
        self.calls = 0
        self.closed = False

    def ocr_png_bytes(self, png_bytes: bytes, work_dir=None) -> dict:
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        text = " ".join(w[0] for w in self.words)
        words = [{"text": t, "bbox": list(b)} for t, b in self.words]
        return {
            "text": text,
            "engine_lang": "zh-Hans-CN",
            "lines": [{"text": text, "bbox": [10, 20, 110, 30], "words": words}],
        }

    def close(self):
        self.closed = True


def png_of(tag: str) -> bytes:
    return f"PNG-{tag}".encode("utf-8")


class TestTypesDef(unittest.TestCase):
    def test_word_from_raw_uses_xywh_width_height(self):
        w = OcrWordBox.from_raw({"text": "保存", "bbox": [12, 34, 56, 78]})
        self.assertEqual(w.bbox, BBox(12, 34, 56, 78))
        self.assertEqual(w.to_dict()["bbox"], [12, 34, 56, 78])

    def test_line_from_raw_merges_word_bboxes_and_joins_text(self):
        raw = {"words": [{"text": "Approve", "bbox": [10, 20, 60, 30]},
                         {"text": "42", "bbox": [80, 25, 40, 25]}]}
        line = OcrLineBox.from_raw(raw)
        self.assertEqual(line.text, "Approve 42")
        self.assertEqual(line.bbox, BBox(10, 20, 110, 30))

    def test_ocr_result_roundtrip_with_origin_bbox(self):
        r = OcrResult(text="hi", lines=[OcrLineBox("hi", BBox(1, 2, 3, 4),
                                                   [OcrWordBox("hi", BBox(1, 2, 3, 4))])],
                      engine_lang="zh-Hans-CN", frame_seq=7, image_id="img1",
                      scale=2.0, origin_bbox=BBox(100, 50, 200, 100), elapsed_ms=12.5)
        restored = OcrResult.from_dict(r.to_dict())
        self.assertEqual(restored.text, "hi")
        self.assertEqual(restored.origin_bbox, BBox(100, 50, 200, 100))
        self.assertEqual(restored.frame_seq, 7)
        self.assertEqual(restored.image_id, "img1")
        self.assertEqual(restored.scale, 2.0)
        self.assertEqual(restored.words[0].bbox, BBox(1, 2, 3, 4))

    def test_map_bbox_to_screen_scale_two_origin_100_50(self):
        mapped = map_bbox_to_screen(BBox(20, 30, 40, 10), BBox(100, 50, 400, 200), scale=2.0)
        self.assertEqual(mapped, BBox(110, 65, 20, 5))

    def test_map_bbox_to_screen_false_keeps_image_coords(self):
        box = BBox(20, 30, 40, 10)
        self.assertEqual(map_bbox_to_screen(box, BBox(100, 50, 400, 200), 2.0, False), box)

    def test_map_bbox_to_screen_invalid_scale_raises(self):
        with self.assertRaises(ValueError):
            map_bbox_to_screen(BBox(1, 1, 1, 1), None, scale=0.0)

    def test_compact_text_strips_all_whitespace_for_text_present(self):
        """OCR 数字空格分词（如 'Alpha 1 1'）归一化后应可稳定匹配 'Alpha11'。"""
        res = OcrResult(text="保 存 成 功\nAlpha 1 1\t42")
        self.assertEqual(res.compact_text, "保存成功Alpha1142")
        self.assertIn("11", res.compact_text)
        self.assertIn("保存成功", res.compact_text)
        self.assertNotIn("compact_text", res.to_dict())

    def test_compact_text_empty_and_from_dict_roundtrip(self):
        self.assertEqual(OcrResult().compact_text, "")
        self.assertEqual(OcrResult(text="Approve42").compact_text, "Approve42")
        restored = OcrResult.from_dict({"text": "APProve 42", "engine_lang": "zh-Hans-CN"})
        self.assertEqual(restored.compact_text, "APProve42")
        self.assertIn("42", restored.compact_text)


class TestOcrSidebandCache(unittest.TestCase):
    def setUp(self):
        self.engine = MockEngine()
        self.sideband = OcrSideband(engine=self.engine, max_cache=64)

    def test_same_png_ten_times_engine_calls_one_cache_hits_nine(self):
        data = png_of("same")
        for _ in range(10):
            self.sideband.recognize(data)
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(self.sideband.stats,
                         {"cache_hits": 9, "cache_misses": 1, "engine_calls": 1})

    def test_lru_capacity_three_evicts_least_recently_used(self):
        sb = OcrSideband(engine=MockEngine(), max_cache=3)
        a, b, c, d = png_of("A"), png_of("B"), png_of("C"), png_of("D")
        sb.recognize(a)
        sb.recognize(b)
        sb.recognize(c)
        sb.recognize(a)  # A 变成最近使用
        sb.recognize(d)  # 淘汰 B
        self.assertEqual(len(sb._cache), 3)
        self.assertIn(sb._cache_key(a, 1.0), sb._cache)
        self.assertNotIn(sb._cache_key(b, 1.0), sb._cache)
        self.assertIn(sb._cache_key(c, 1.0), sb._cache)
        self.assertIn(sb._cache_key(d, 1.0), sb._cache)

    def test_scale_is_part_of_cache_key(self):
        data = png_of("scale")
        self.sideband.recognize(data, scale=1.0)
        self.sideband.recognize(data, scale=2.0)
        self.assertEqual(self.engine.calls, 2)
        self.assertEqual(self.sideband.stats["cache_hits"], 0)

    def test_cache_hit_with_different_origin_remaps_without_engine_call(self):
        data = png_of("origin")
        r1 = self.sideband.recognize(data, origin_bbox=BBox(100, 50, 400, 200), scale=2.0)
        r2 = self.sideband.recognize(data, origin_bbox=BBox(300, 70, 400, 200), scale=2.0)
        self.assertEqual(self.engine.calls, 1)
        self.assertEqual(self.sideband.stats["cache_hits"], 1)
        # 图内 x=10 -> 100 + 10/2 = 105；新原点 300 + 10/2 = 305
        self.assertEqual(r1.words[0].bbox, BBox(105, 60, 30, 15))
        self.assertEqual(r2.words[0].bbox, BBox(305, 80, 30, 15))

    def test_default_to_screen_coords_true_and_false_option(self):
        data = png_of("coords")
        screen = self.sideband.recognize(data, origin_bbox=BBox(100, 50, 400, 200), scale=2.0)
        image = self.sideband.recognize(data, origin_bbox=BBox(100, 50, 400, 200),
                                        scale=2.0, to_screen_coords=False)
        self.assertEqual(screen.words[0].bbox, BBox(105, 60, 30, 15))
        self.assertEqual(image.words[0].bbox, BBox(10, 20, 60, 30))
        self.assertEqual(screen.lines[0].bbox, BBox(105, 60, 55, 15))

    def test_frame_seq_image_id_metadata_propagated(self):
        res = self.sideband.recognize(png_of("meta"), frame_seq=42, image_id="frame-42")
        self.assertEqual(res.frame_seq, 42)
        self.assertEqual(res.image_id, "frame-42")
        self.assertTrue(res.to_screen_coords)

    def test_empty_png_returns_empty_result_without_engine_call(self):
        res = self.sideband.recognize(b"")
        self.assertEqual(res.text, "")
        self.assertEqual(self.engine.calls, 0)

    def test_invalid_scale_raises(self):
        with self.assertRaises(ValueError):
            self.sideband.recognize(png_of("bad"), scale=0.0)

    def test_corrupt_png_bytes_do_not_crash_sideband(self):
        res = self.sideband.recognize(b"not-a-real-png-at-all")
        self.assertEqual(res.text, "Approve 42")
        self.assertEqual(self.engine.calls, 1)

    def test_match_uia_elements_uses_iou_and_returns_hints(self):
        result = self.sideband.recognize(png_of("match"))
        elements = [
            UIElement(1, "Approve", "Button", BBox(10, 20, 60, 30), automation_id="btn.approve"),
            UIElement(2, "其它", "Button", BBox(500, 500, 20, 20)),
        ]
        matches = OcrSideband.match_uia_elements(result, elements, min_iou=0.1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["index"], 1)
        self.assertEqual(matches[0]["automation_id"], "btn.approve")
        self.assertEqual(matches[0]["text"], "Approve")
        self.assertAlmostEqual(matches[0]["iou"], 1.0)

    def test_match_uia_elements_min_iou_filters(self):
        result = self.sideband.recognize(png_of("match2"))
        elements = [UIElement(1, "远", "Button", BBox(500, 500, 20, 20))]
        self.assertEqual(OcrSideband.match_uia_elements(result, elements, min_iou=0.5), [])

    def test_recognize_rgb_array_in_memory_pil(self):
        """用 PIL 生成 RGB bytes 缓冲（不依赖 numpy），验证内存流 PNG 转换。"""
        from PIL import Image
        img = Image.new("RGB", (80, 40), "white")
        for y in range(10, 30):
            for x in range(10, 60):
                img.putpixel((x, y), (0, 0, 0))
        res = self.sideband.recognize_rgb_array(img)
        self.assertEqual(res.text, "Approve 42")
        self.assertEqual(self.engine.calls, 1)

    def test_close_closes_owned_engine(self):
        sb = OcrSideband(engine=None, max_cache=2)
        engine = MockEngine()
        sb._engine = engine
        sb._owns_engine = True
        sb.close()
        self.assertTrue(engine.closed)
        self.assertIsNone(sb._engine)

    def test_close_leaves_injected_engine_to_caller(self):
        engine = MockEngine()
        sb = OcrSideband(engine=engine, max_cache=2)
        sb.close()
        self.assertFalse(engine.closed)

    def test_eight_threads_four_images_concurrent_cache_consistency(self):
        engine = MockEngine(delay_s=0.002)
        sb = OcrSideband(engine=engine, max_cache=16)
        payloads = [png_of(str(i)) for i in range(4)]
        errors = []

        def worker(i):
            try:
                for _ in range(2):
                    res = sb.recognize(payloads[i % 4])
                    self.assertEqual(res.text, "Approve 42")
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(engine.calls, 4)
        self.assertEqual(sb.stats["cache_hits"], 12)
        self.assertEqual(sb.stats["cache_misses"], 4)

    def test_max_cache_non_positive_raises(self):
        with self.assertRaises(ValueError):
            OcrSideband(engine=MockEngine(), max_cache=0)

    def test_dict_only_engine_response_without_lines(self):
        class MinimalEngine:
            def ocr_png_bytes(self, png_bytes, work_dir=None):
                return {"text": "仅文本", "engine_lang": "zh-Hans-CN"}
        sb = OcrSideband(engine=MinimalEngine())
        res = sb.recognize(png_of("minimal"))
        self.assertEqual(res.text, "仅文本")
        self.assertEqual(res.lines, [])

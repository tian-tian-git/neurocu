from __future__ import annotations

import ast
import json
import math
import os
import random
from pathlib import Path

import pytest

from neurocu.screen_geometry import ScreenMapping
from neurocu.grounding_fusion import (
    DEFAULT_SOURCE_WEIGHTS,
    box_center,
    box_iou,
    fuse_candidates,
    normalize_candidate,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "src" / "neurocu" / "grounding_fusion.py"


def _image_set() -> set[str]:
    found: set[str] = set()
    for root, dirs, files in os.walk(_REPO_ROOT):
        dirs[:] = [d for d in dirs if d != ".git"]
        for name in files:
            if name.lower().endswith((".png", ".jpg")):
                found.add(os.path.join(root, name))
    return found


_IMAGES_BEFORE = _image_set()


def _mapping() -> ScreenMapping:
    return ScreenMapping(
        capture_w=1280,
        capture_h=720,
        origin_x=-2560,
        origin_y=0,
        source_w=2560,
        source_h=1440,
    )


def test_ast_import_whitelist_and_no_forbidden_tokens():
    src = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed = {"__future__", "math", "dataclasses", "typing", "neurocu"}
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots <= allowed
    for token in ("subprocess", "socket", "ctypes", "pyautogui"):
        assert token not in src


def test_default_source_weights_contract():
    assert DEFAULT_SOURCE_WEIGHTS == {"uia": 1.0, "ocr": 0.85, "template": 0.8, "vlm": 0.7}


def test_box_iou_exact_overlap():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_box_iou_disjoint():
    assert box_iou((0, 0, 10, 10), (50, 60, 10, 10)) == 0.0


def test_box_iou_half_overlap_one_third():
    assert box_iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(1.0 / 3.0)
    assert abs(box_iou((0, 0, 10, 10), (5, 0, 10, 10)) - 50.0 / 150.0) < 1e-12


def test_box_iou_nonpositive_sizes():
    assert box_iou((0, 0, -10, 10), (0, 0, 10, 10)) == 0.0
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 0)) == 0.0


def test_box_center_exact():
    assert box_center((10, 20, 30, 40)) == (25.0, 40.0)


def test_screen_space_passthrough():
    out = normalize_candidate({"source": "uia", "box": (10, 20, 30, 40)})
    assert out == {"source": "uia", "box": (10.0, 20.0, 30.0, 40.0), "confidence": 0.8}


def test_image_space_mapping_exact():
    cand = {"source": "vlm", "coord_space": "image", "mapping": _mapping(), "box": (640, 360, 128, 72)}
    out = normalize_candidate(cand)
    assert out is not None
    assert all(abs(a - b) < 1e-6 for a, b in zip(out["box"], (-1280, 720, 256, 144)))


def test_norm1000_mapping_exact():
    cand = {"source": "vlm", "coord_space": "norm1000", "mapping": _mapping(), "box": (500, 500, 100, 100)}
    out = normalize_candidate(cand)
    assert out is not None
    ex = -2560 + (500 / 1000.0 * 1280) * 2.0
    ey = 0 + (500 / 1000.0 * 720) * 2.0
    ew = 100 / 1000.0 * 1280 * 2.0
    eh = 100 / 1000.0 * 720 * 2.0
    for got, want in zip(out["box"], (ex, ey, ew, eh)):
        assert abs(got - want) < 1e-6


def test_center_default_and_custom_size_and_box_priority():
    c1 = normalize_candidate({"source": "ocr", "center": (100, 200)})
    assert c1["box"] == (88.0, 188.0, 24.0, 24.0)
    c2 = normalize_candidate({"source": "ocr", "center": (100, 200), "size": (40, 20)})
    assert c2["box"] == (80.0, 190.0, 40.0, 20.0)
    c3 = normalize_candidate({"source": "ocr", "center": (0, 0), "box": (5, 6, 7, 8)})
    assert c3["box"] == (5.0, 6.0, 7.0, 8.0)


def test_center_with_norm1000_mapping():
    cand = {
        "source": "vlm",
        "coord_space": "norm1000",
        "mapping": _mapping(),
        "center": (500, 500),
        "size": (100, 100),
    }
    out = normalize_candidate(cand)
    assert out is not None
    for got, want in zip(out["box"], (-1408.0, 648.0, 256.0, 144.0)):
        assert abs(got - want) < 1e-6


def test_confidence_default_clamp_and_unknown_source():
    a = normalize_candidate({"source": "mystery", "box": (0, 0, 10, 10), "confidence": 1.7})
    assert a["confidence"] == 1.0 and a["source"] == "mystery"
    b = normalize_candidate({"source": "mystery", "box": (0, 0, 10, 10), "confidence": -2})
    assert b["confidence"] == 0.0
    r = fuse_candidates([{"source": "mystery", "box": (0, 0, 10, 10), "confidence": 1.0}])
    assert r["score"] == pytest.approx(0.6)


def test_multi_source_consensus_fusion():
    # VLM 用 norm1000：capture=1000, origin=0, source=2000 → scale=2
    # norm box (50.5, 51, 20, 15) -> px=50.5, py=51 -> screen (101, 102, 40, 30)
    vm = ScreenMapping(capture_w=1000, capture_h=1000, origin_x=0, origin_y=0, source_w=2000, source_h=2000)
    cands = [
        {"source": "uia", "box": (100, 100, 40, 30), "confidence": 0.9},
        {"source": "ocr", "box": (102, 101, 40, 30), "confidence": 0.85},
        {"source": "vlm", "coord_space": "norm1000", "mapping": vm, "box": (50.5, 51, 20, 15), "confidence": 0.8},
    ]
    r = fuse_candidates(cands)
    assert r["decision"] == "fused"
    assert r["abstain"] is False
    assert r["source_count"] == 3
    assert r["sources"] == ["ocr", "uia", "vlm"]
    assert r["support_count"] == 3
    assert r["cluster_count"] == 1
    assert r["skipped_invalid"] == 0
    assert 100 <= r["box"][0] <= 103
    assert r["center"] == (r["box"][0] + r["box"][2] // 2, r["box"][1] + r["box"][3] // 2)


def test_multi_source_fusion_with_image_and_norm_spaces():
    m = _mapping()
    # image box (640, 360, 20, 20) -> screen (-1280, 720, 40, 40)
    # norm box (500, 500, ...) too far; build a norm box landing at (-1280, 720):
    # px = 640 -> norm x = 500; py = 360 -> norm y = 500; pw = 20 -> norm w = 20/1280*1000
    cands = [
        {"source": "uia", "box": (-1280, 720, 40, 40), "confidence": 0.9},
        {"source": "template", "coord_space": "image", "mapping": m, "box": (640, 360, 20, 20), "confidence": 0.8},
        {
            "source": "vlm",
            "coord_space": "norm1000",
            "mapping": m,
            "box": (500, 500, 20 / 1280 * 1000, 20 / 720 * 1000),
            "confidence": 0.7,
        },
    ]
    r = fuse_candidates(cands)
    assert r["decision"] == "fused"
    assert r["source_count"] == 3
    assert r["sources"] == ["template", "uia", "vlm"]
    assert r["box"] == (-1280, 720, 40, 40)


def test_spatial_conflict_abstain():
    cands = [
        {"source": "uia", "box": (100, 100, 40, 40), "confidence": 0.7},
        {"source": "uia", "box": (101, 100, 40, 40), "confidence": 0.7},
        {"source": "ocr", "box": (900, 600, 40, 40), "confidence": 0.8},
        {"source": "ocr", "box": (901, 600, 40, 40), "confidence": 0.8},
    ]
    r = fuse_candidates(cands)
    assert r["decision"] == "abstain_conflict"
    assert r["abstain"] is True
    assert r["cluster_count"] == 2
    assert r["score"] == pytest.approx(1.4)
    assert r["runner_up_score"] == pytest.approx(1.36)
    assert json.dumps(r)


def test_spatial_conflict_far_apart_scores_do_not_abstain():
    cands = [
        {"source": "uia", "box": (100, 100, 40, 40), "confidence": 1.0},
        {"source": "ocr", "box": (900, 600, 40, 40), "confidence": 0.6},
    ]
    r = fuse_candidates(cands, source_weights={"uia": 4.0})
    assert r["decision"] in ("single_source", "fused")
    assert r["abstain"] is False
    assert r["box"] == (100, 100, 40, 40)


def test_same_location_multiple_vlm_sources_fuse_but_single_source_does_not():
    r1 = fuse_candidates([
        {"source": "uia", "box": (10, 10, 30, 30), "confidence": 0.9},
        {"source": "ocr", "box": (11, 10, 30, 30), "confidence": 0.8},
    ])
    assert r1["decision"] == "fused"
    # 同一 source 多条只算单源交叉验证
    r2 = fuse_candidates([
        {"source": "uia", "box": (10, 10, 30, 30), "confidence": 0.9},
        {"source": "uia", "box": (11, 10, 30, 30), "confidence": 0.8},
    ])
    assert r2["decision"] == "single_source"
    assert r2["source_count"] == 1
    assert r2["support_count"] == 2


def test_iou_threshold_controls_clustering():
    cands = [
        {"source": "uia", "box": (0, 0, 10, 10), "confidence": 0.9},
        {"source": "ocr", "box": (2, 0, 10, 10), "confidence": 0.8},
    ]
    r_high = fuse_candidates(cands, iou_threshold=0.9)
    r_low = fuse_candidates(cands, iou_threshold=0.2)
    assert r_high["cluster_count"] >= 2
    assert r_low["cluster_count"] == 1
    assert len(r_low["clusters_summary"]) == 1


def test_min_confidence_filter_count():
    cands = [
        {"source": "uia", "box": (0, 0, 20, 20), "confidence": 0.3},
        {"source": "uia", "box": (1, 0, 20, 20), "confidence": 0.9},
    ]
    r = fuse_candidates(cands, min_confidence=0.5)
    assert r["filtered_by_confidence"] == 1
    assert r["skipped_invalid"] == 0
    assert r["support_count"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"source": "uia", "box": (0, 0, -10, 10)},
        {"source": "uia", "box": (0, 0, 10, 0)},
        {"source": "uia", "box": (0, float("nan"), 10, 10)},
        {"source": "uia", "box": (float("inf"), 0, 10, 10)},
        {"source": "uia"},
        {"source": "uia", "coord_space": "weird", "box": (0, 0, 10, 10)},
        {"source": "uia", "coord_space": "image", "box": (0, 0, 10, 10)},
        {"source": "uia", "box": (0, 0, 10, 10), "confidence": float("nan")},
        {"source": "uia", "box": (0, 0, 10, 10), "confidence": float("inf")},
        {"source": "uia", "coord_space": "norm1000", "box": (0, 0, 10, 10), "mapping": object()},
        {"source": 123, "box": (0, 0, 10, 10)},
        "not-a-dict",
    ],
)
def test_invalid_candidates_skipped_without_raising(bad):
    r = fuse_candidates([bad, {"source": "uia", "box": (50, 50, 20, 20), "confidence": 0.9}])
    assert r["skipped_invalid"] == 1
    assert r["support_count"] == 1


def test_skipped_invalid_exact_count_batch():
    bads = [
        {"source": "uia", "box": (0, 0, -5, 5)},
        {"source": "uia", "box": (0, 0, float("nan"), 5)},
        {"source": "uia"},
        {"source": "uia", "coord_space": "weird", "box": (0, 0, 5, 5)},
        {"source": "uia", "coord_space": "image", "box": (0, 0, 5, 5)},
        {"source": "uia", "box": (0, 0, 5, 5), "confidence": float("nan")},
    ]
    r = fuse_candidates(bads)
    assert r["skipped_invalid"] == 6
    assert r["decision"] == "no_candidates"


def test_no_candidates_result_shape():
    r = fuse_candidates([])
    assert r["decision"] == "no_candidates"
    assert r["abstain"] is True
    assert r["box"] is None
    assert r["center"] is None
    assert r["score"] == 0.0
    assert r["sources"] == []
    assert r["source_count"] == 0
    assert r["support_count"] == 0
    assert r["cluster_count"] == 0
    assert r["runner_up_score"] == 0.0
    assert r["clusters_summary"] == []
    assert json.dumps(r)


@pytest.mark.parametrize("bad_t", [0, 0.0, -0.5, 1.01, float("nan")])
def test_invalid_iou_threshold_raises(bad_t):
    with pytest.raises(ValueError):
        fuse_candidates([], iou_threshold=bad_t)


@pytest.mark.parametrize("kwargs", [{"min_confidence": -0.01}, {"min_confidence": 1.1}, {"conflict_margin_ratio": -0.1}, {"conflict_margin_ratio": 1.5}])
def test_invalid_range_params_raise(kwargs):
    with pytest.raises(ValueError):
        fuse_candidates([], **kwargs)


def test_deterministic_under_shuffle():
    cands = [
        {"source": "uia", "box": (100, 100, 40, 40), "confidence": 0.91},
        {"source": "ocr", "box": (102, 101, 40, 40), "confidence": 0.83},
        {"source": "template", "box": (101, 99, 42, 40), "confidence": 0.77},
        {"source": "vlm", "box": (500, 500, 40, 40), "confidence": 0.62},
        {"source": "ocr", "box": (503, 501, 40, 40), "confidence": 0.51},
        {"source": "uia", "box": (-200, 300, 25, 25), "confidence": 0.44},
    ]
    r1 = fuse_candidates(cands)
    shuffled = list(cands)
    random.Random(1234).shuffle(shuffled)
    r2 = fuse_candidates(shuffled)
    assert r1["decision"] == r2["decision"]
    assert r1["box"] == r2["box"]
    assert r1 == r2


def test_consensus_min_size_and_custom_weight_override():
    r = fuse_candidates(
        [{"source": "uia", "box": (10, 10, 0.4, 0.4), "confidence": 1.0}],
        source_weights={"uia": 2.5},
    )
    assert r["box"][2] >= 1 and r["box"][3] >= 1
    assert r["score"] == 2.5  # 自定义权重覆盖默认 1.0


def test_results_json_serializable_all_decisions():
    cases = [
        [],
        [{"source": "uia", "box": (0, 0, 10, 10)}],
        [{"source": "uia", "box": (0, 0, 10, 10)}, {"source": "ocr", "box": (1, 0, 10, 10)}],
        [
            {"source": "uia", "box": (0, 0, 10, 10), "confidence": 0.7},
            {"source": "uia", "box": (1, 0, 10, 10), "confidence": 0.7},
            {"source": "ocr", "box": (500, 500, 10, 10), "confidence": 0.8},
            {"source": "ocr", "box": (501, 500, 10, 10), "confidence": 0.8},
        ],
    ]
    for cands in cases:
        r = fuse_candidates(cands)
        s = json.dumps(r)
        assert isinstance(s, str)


def test_images_set_unchanged_and_pure_memory_speed():
    import time

    t0 = time.perf_counter()
    for _ in range(200):
        fuse_candidates([
            {"source": "uia", "box": (100, 100, 40, 40), "confidence": 0.9},
            {"source": "ocr", "box": (102, 101, 40, 40), "confidence": 0.8},
            {"source": "vlm", "coord_space": "image", "mapping": _mapping(), "box": (60, 60, 20, 15), "confidence": 0.7},
        ])
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5
    assert _image_set() == _IMAGES_BEFORE

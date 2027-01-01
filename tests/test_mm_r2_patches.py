# -*- coding: utf-8 -*-
"""MiniMax R2 补丁 01–05 在主树的回归测试（含 05 浮点往返精度测试）。"""
from __future__ import annotations

import math

import pytest

from neurocu.contracts import (
    BBox, MotorAction, TargetRef, UIElement,
    from_norm1000, from_norm1000_float, norm1000, norm1000_float,
)
from neurocu.drivers.base import normalized_risk
from neurocu.proprio.resolver import TargetResolver
from neurocu.proprio.world_model import SpatialWorldModel
from neurocu.drivers import DryRunDriver
from neurocu.contracts import ActionType


def test_from_norm1000_clamps_range_and_rejects_nonfinite():
    assert from_norm1000(-50, 1500, 2000, 1000) == (0.0, 1000.0)
    assert from_norm1000(0, 500, 2000, 1000) == (0.0, 500.0)
    for bad in (float("nan"), float("inf"), float("-inf"), "abc"):
        with pytest.raises(ValueError):
            from_norm1000(bad, 10, 100, 100)


def test_bbox_expand_edge_clamps_four_sides():
    b = BBox(0, 0, 100, 100).expand(4, width=200, height=200)
    assert b.to_list() == [0, 0, 104, 104]
    b2 = BBox(95, 95, 10, 10).expand(4, width=100, height=100)
    assert b2.to_list() == [91, 91, 100, 100]


def test_short_label_total_budget_and_timeout_zero_preserved():
    u = UIElement(index=1, name="一二三四五六七八九十", control_type="Button", bbox=BBox(0, 0, 10, 10))
    lbl = u.short_label(12)
    assert len(lbl) <= 12 and lbl.startswith("Button:")
    a = MotorAction.from_dict({"action_type": "click", "timeout_ms": 0})
    assert a.timeout_ms == 0
    with pytest.raises(ValueError):
        MotorAction.from_dict({"action_type": "click", "x": float("nan")})
    with pytest.raises(ValueError):
        MotorAction.from_dict({"action_type": "click", "timeout_ms": -5})


def test_resolver_context_hint_and_point_bbox_tolerance():
    r = TargetResolver()
    el = UIElement(index=1, name="保存", control_type="Button", bbox=BBox(10, 20, 30, 20))
    res = r.resolve(TargetRef(by="name", value="保存", context_hint=123), [el])
    assert isinstance(res.found, bool)
    rp = r.resolve(TargetRef(by="point", value=["abc", "def"]), [el])
    assert not rp.found and rp.reason == "malformed_value"
    rn = r.resolve(TargetRef(by="point", value=[float("nan"), 5]), [el])
    assert not rn.found and rn.reason == "malformed_value"
    rb = r.resolve(TargetRef(by="bbox", value=["a", "b", "c", "d"]), [el])
    assert not rb.found and rb.reason == "malformed_value"
    wm = SpatialWorldModel()
    wm.update([el], 1)
    assert wm.get_by_index("not_an_int") is None and wm.get_by_index(None) is None


def test_drivers_normalized_risk_and_whitespace_critical():
    assert normalized_risk(MotorAction(ActionType.CLICK, risk="  CrItIcAl ")) == "critical"
    res = DryRunDriver().execute(MotorAction(ActionType.CLICK, risk=" critical ", x=10, y=10))
    assert res.verdict == "needs_approval"


def test_norm1000_float_roundtrip_ultrawide_3840x1080():
    max_err = 0.0
    for x in (0, 1, 17, 512, 1234, 1919, 3838, 3839):
        for y in (0, 1, 333, 777, 1078, 1079):
            nx, ny = norm1000_float(x, y, 3840, 1080)
            rx, ry = from_norm1000_float(nx, ny, 3840, 1080)
            max_err = max(max_err, abs(rx - x), abs(ry - y))
    # 整数协议物理上界为 0.5*3840/1000 = 1.92px；浮点接口必须远小于 1px（实测 <1e-9）
    bound = max(0.5 * 3840 / 1000.0, 0.5 * 1080 / 1000.0) + 1e-6
    assert max_err < 1e-6 and max_err < bound / 100.0


def test_norm1000_float_roundtrip_portrait_1080x2400():
    for x in (0, 25, 500, 1080):
        for y in (0, 7, 199, 1234, 2400):
            nx, ny = norm1000_float(x, y, 1080, 2400)
            rx, ry = from_norm1000_float(nx, ny, 1080, 2400)
            assert abs(rx - x) < 1e-9 and abs(ry - y) < 1e-9


def test_norm1000_float_clamps_and_nonfinite():
    assert norm1000_float(-10, 99999, 100, 100) == (0.0, 1000.0)
    assert from_norm1000_float(-1, 2000, 100, 100) == (0.0, 100.0)
    with pytest.raises(ValueError):
        norm1000_float(float("inf"), 0, 100, 100)
    with pytest.raises(ValueError):
        from_norm1000_float(float("nan"), 0, 100, 100)

# -*- coding: utf-8 -*-
"""统一测试配置：引导本地 src 与 tests，临时目录隔离到系统临时目录 neurocu_pytest/（不写入仓库）。"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / "src")
_TESTS = str(_ROOT / "tests")
for _p in (_TESTS, _SRC):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, _SRC)
sys.path.insert(1, _TESTS)

_TMP_DIR = Path(tempfile.gettempdir()) / "neurocu_pytest"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_TMP_DIR)

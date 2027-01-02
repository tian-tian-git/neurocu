# -*- coding: utf-8 -*-
"""NeuroCU release privacy & hygiene scanner.

Scans text files under the repository root for forbidden personal paths,
personal identifiers, private-reference markers and internal job paths, and
verifies that internal-only job/cache directories are absent.

Local development/VCS artifacts (``.git``, ``__pycache__``, ``.pytest_cache``,
virtual environments and build folders) are skipped during traversal so that
running tests or examples before this check never causes false positives.

Usage:
    python -B scripts/release_privacy_scan.py
    python -B scripts/release_privacy_scan.py --out "$env:TEMP\\neurocu_privacy_scan.json"

By default writes ``privacy_scan_report.json`` at the repository root; pass
``--out`` to write elsewhere (for example a temp path so a git working tree stays
clean). The report never embeds matched secret text or literal forbidden pattern
strings (only pattern indices and file paths for any hits). This script itself and
the output report file are excluded from text scanning.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF_REL = "scripts/release_privacy_scan.py"
REPORT_NAME = "privacy_scan_report.json"

# Built from fragments so this file stays free of accidental self-hits and the
# report never needs to serialize raw pattern literals.
PATTERNS: list[str] = [
    "C:" + "/Users",
    "C:" + "\\Users",
    "D:" + "/Desktop",
    "D:" + "\\Desktop",
    "msi" + "plan",
    "3299" + "50472",
    "tian" + "-tian",
    "Delta" + "CUA",
    "upstream" + "_refs",
    "workbuddy" + "_jobs",
    "Mr." + "Clown",
]
EXTRA_REGEX: list[tuple[str, re.Pattern[str]]] = [
    ("standalone_owner_handle", re.compile(r"(?<![A-Za-z])tian(?![A-Za-z])", re.IGNORECASE)),
    ("qq_mail_address", re.compile(r"[A-Za-z0-9._%+-]+@qq\.(?:com|foxmail\.com)", re.IGNORECASE)),
    ("cn_mobile_number", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("cn_id_number_18", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("wechat_raw_id", re.compile(r"\bwxid_[A-Za-z0-9_-]{4,}\b")),
    ("windows_user_profile_path", re.compile(r"[A-Za-z]:[\\/]Users[\\/](?!Public\b|Default\b|username\b|Username\b|user\b|example\b)[^\\/\s\"'<>|]+", re.IGNORECASE)),
]

# Local VCS / Python / virtualenv directories are normal on a developer machine
# (and always ignored by git): prune them from traversal rather than failing.
MEDIA_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico",
    ".mp4", ".avi", ".mov", ".webm", ".mkv",
    ".zip", ".7z", ".rar", ".tar", ".gz", ".pdf",
    ".docx", ".xlsx", ".pptx", ".ttf", ".woff", ".woff2",
}

# Only these exact synthetic matplotlib benchmark chart files are allowed (path + exact SHA-256).
# Never add screenshots, screen recordings or user captures to this whitelist.
ALLOWED_MEDIA_SHA256 = {
    "docs/benchmark_charts/01_arms_success_rate.png": "bd89fff1ee879c0546fa9e4a114f4170c9244dff1f7c8d2f0f08b584fab6ae5b",
    "docs/benchmark_charts/02_secondary_metrics.png": "71513ee743efcff0c7bf496bf1872443ebc14cec99566e3f9121d08c75630e48",
    "docs/benchmark_charts/03_difficulty_breakdown.png": "d6ba74d62946b37276324673e004f886fe04fe90117517eef78b55a833c96a3e",

    # NeuroCU programmatic SVG-rendered brand logos (vector exports, not screenshots):
    "assets/logo_app_512.png": "2e5ca141fec2d63c491d8d53519b8409311638e72a60402797eaab585ca8f9a3",
    "assets/logo_mark_512.png": "e24880964b37e61a24c93b0b0ea1e95cb9759727c9af3749981711e3342c4487",
    "assets/logo_mark_256.png": "febe05343d28000a49b09bd27bda698644fbc3e16c54492a079ad96188838a5e",
    "assets/logo_mark_128.png": "855007bfb8204fbe791224b61302e2f596bc41c6f7fbc72b64ded877e5ea0d66",
    "assets/logo_mark_64.png": "f335724dde84281fd8460d6057ac40d53df398b854446b64287f279ec9fde10f",
}

SKIP_DIRS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".venv", "venv", "node_modules", "build", "dist",
}

# Internal-only directories that must never exist inside a release package.
FORBIDDEN_DIR_NAMES = {"upstream" + "_refs", "agent" + "_jobs", "workbuddy" + "_jobs", "logs" + "_tmp"}


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _is_probably_text(raw: bytes) -> bool:
    return b"\x00" not in raw[:8192]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NeuroCU release privacy & hygiene scanner")
    parser.add_argument(
        "--out",
        default=str(ROOT / REPORT_NAME),
        help="Path to write JSON report (default: <repo>/privacy_scan_report.json)",
    )
    args = parser.parse_args(argv)

    out_path = Path(args.out).expanduser().resolve()
    out_resolved = out_path

    hits: list[dict] = []
    forbidden_dirs: list[str] = []
    forbidden_media: list[str] = []
    files_scanned = 0

    for dirpath, dirnames, filenames in os.walk(ROOT):
        # Prune in-place so os.walk never descends into .git or bytecode caches.
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for d in dirnames:
            if d in FORBIDDEN_DIR_NAMES:
                full_d = Path(dirpath) / d
                forbidden_dirs.append(_rel(full_d))
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            try:
                if p.resolve() == out_resolved:
                    continue
            except OSError:
                pass
            rel = _rel(p)
            if rel == SELF_REL:
                continue
            raw = p.read_bytes()
            if p.suffix.lower() in MEDIA_EXTS:
                expected_sha = ALLOWED_MEDIA_SHA256.get(rel)
                if not expected_sha or hashlib.sha256(raw).hexdigest() != expected_sha:
                    forbidden_media.append(rel)
                continue
            if not _is_probably_text(raw):
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="ignore")
            files_scanned += 1
            lowered = text.lower()
            matched_indices = [i for i, pat in enumerate(PATTERNS) if pat.lower() in lowered]
            regex_labels = [label for label, rx in EXTRA_REGEX if rx.search(text)]
            if matched_indices or regex_labels:
                hits.append({
                    "file": rel,
                    "pattern_indices": matched_indices,
                    "extra_checks": regex_labels,
                })

    forbidden_dirs = sorted(set(forbidden_dirs))
    forbidden_media = sorted(set(forbidden_media))
    all_pass = (len(hits) == 0 and len(forbidden_dirs) == 0 and len(forbidden_media) == 0)
    report = {
        "all_pass": all_pass,
        "root": ".",
        "files_scanned": files_scanned,
        "patterns_checked_count": len(PATTERNS) + len(EXTRA_REGEX),
        "forbidden_dir_names_count": len(FORBIDDEN_DIR_NAMES),
        "total_files_with_hits": len(hits),
        "total_hits": sum(len(h["pattern_indices"]) + len(h["extra_checks"]) for h in hits),
        "hits": hits,
        "forbidden_dirs_found": forbidden_dirs,
        "forbidden_media_files_found": forbidden_media,
        "zero_screenshot_policy": "only whitelisted synthetic chart PNGs with exact SHA-256 allowed; all other images/videos/archives/binaries forbidden",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""NeuroCU release privacy & hygiene scanner.

Scans all text files under the repository root for forbidden personal paths,
personal identifiers, private-reference markers and internal job paths, and
verifies that forbidden directories are absent.

Usage:
    python -B scripts/release_privacy_scan.py

Writes ``privacy_scan_report.json`` at the repository root. The report never
embeds matched secret text or literal forbidden pattern strings (only pattern
indices and file paths for any hits). This script itself and the generated
report are excluded from text scanning so the patterns are not self-matched.
"""
from __future__ import annotations

import json
import re
import sys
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
]

FORBIDDEN_DIR_NAMES = {".git", "__pycache__", ".pytest_cache", "upstream" + "_refs", "agent" + "_jobs", "logs" + "_tmp"}
SKIP_DIRS = {".git"}


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _is_probably_text(raw: bytes) -> bool:
    return b"\x00" not in raw[:8192]


def main() -> int:
    hits: list[dict] = []
    forbidden_dirs: list[str] = []
    files_scanned = 0

    for p in sorted(ROOT.rglob("*")):
        rel = _rel(p)
        if p.is_dir():
            if p.name in FORBIDDEN_DIR_NAMES:
                forbidden_dirs.append(rel)
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts[:-1]):
            continue
        if rel in (SELF_REL, REPORT_NAME):
            continue
        raw = p.read_bytes()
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

    all_pass = (len(hits) == 0 and len(forbidden_dirs) == 0)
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
    }
    (ROOT / REPORT_NAME).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

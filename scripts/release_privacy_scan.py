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
]

# Local VCS / Python / virtualenv directories are normal on a developer machine
# (and always ignored by git): prune them from traversal rather than failing.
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

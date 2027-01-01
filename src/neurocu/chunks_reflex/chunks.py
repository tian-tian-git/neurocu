"""SkillChunkLibrary — 技能组块库（人脑机制 #7：基底节动作组块与自动化）。

熟练动作打包成组块自动执行，错了局部修正：
- 只晋升已验证轨迹：evidence_level >= min_evidence_to_promote（默认 L4）才入库；
- canonical JSON sha256 去重 + 内容哈希完整性校验，磁盘篡改 → 自动隔离；
- 查询：同应用指纹优先 + 任务文本 Token Jaccard 相似度；
- 安全重放：每步都走外部 bind_and_exec_fn 当前解析（绝不盲点历史坐标），
  失败时局部后缀重规划（不整条从头来），连续失败 3 次自动吊销。
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from neurocu.contracts import MotorAction, MotorResult
from .predictor import VerificationReport


@dataclass
class SkillStep:
    action: MotorAction
    precondition_text: list[str] = ()
    expected_evidence_min: int = 4


@dataclass
class SkillRecord:
    skill_id: str
    task_signature: str
    app_fingerprint: str
    steps: list[SkillStep]
    created_at: float
    success_count: int
    fail_count: int
    status: str  # "active" | "quarantined" | "revoked"
    content_sha256: str


@dataclass
class SkillMatch:
    record: SkillRecord
    score: float
    app_match: bool


def _canonical_steps_json(steps: list[MotorAction]) -> str:
    return json.dumps(
        [a.to_dict() for a in steps],
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )


def steps_sha256(steps: list[MotorAction]) -> str:
    return hashlib.sha256(_canonical_steps_json(steps).encode("utf-8")).hexdigest()


def _normalize_task(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _tokens(text: str) -> set[str]:
    t = (text or "").lower()
    words = set(re.findall(r"[a-z0-9]+", t))
    cjk = {ch for ch in t if "\u4e00" <= ch <= "\u9fff"}
    return words | cjk


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _step_to_dict(s: SkillStep) -> dict:
    return {
        "action": s.action.to_dict(),
        "precondition_text": list(s.precondition_text),
        "expected_evidence_min": int(s.expected_evidence_min),
    }


def _step_from_dict(d: dict) -> SkillStep:
    return SkillStep(
        action=MotorAction.from_dict(d["action"]),
        precondition_text=list(d.get("precondition_text") or []),
        expected_evidence_min=int(d.get("expected_evidence_min", 4)),
    )


class SkillChunkLibrary:
    def __init__(self, storage_dir: str, min_evidence_to_promote: int = 4, max_replans: int = 3):
        self.storage_dir = str(storage_dir)
        self.min_evidence_to_promote = int(min_evidence_to_promote)
        self.max_replans = int(max_replans)
        self._path = os.path.join(self.storage_dir, "skills.json")
        self._key_path = os.path.join(self.storage_dir, ".chunk_hmac_key")
        self._records: dict[str, SkillRecord] = {}
        self._tags: dict[str, str] = {}
        os.makedirs(self.storage_dir, exist_ok=True)
        self._hmac_key = self._load_or_create_hmac_key()
        self._load()

    # ----------------------------- 持久化 -----------------------------

    def _load_or_create_hmac_key(self) -> bytes:
        """R02：加载或生成独立 HMAC 密钥文件（不与 skills.json 同文件存储字段，防自签重哈希篡改）。"""
        try:
            with open(self._key_path, "rb") as f:
                kb = f.read()
            if len(kb) >= 32:
                return kb
        except OSError:
            pass
        kb = os.urandom(32)
        try:
            with open(self._key_path, "xb") as f:
                f.write(kb)
            return kb
        except FileExistsError:
            with open(self._key_path, "rb") as f:
                return f.read()

    def _hmac_for_steps(self, steps: list[MotorAction]) -> str:
        return hmac.new(self._hmac_key, _canonical_steps_json(steps).encode("utf-8"), hashlib.sha256).hexdigest()

    def _save(self) -> None:
        payload = {
            "version": 1,
            "records": [
                {
                    "skill_id": r.skill_id,
                    "task_signature": r.task_signature,
                    "app_fingerprint": r.app_fingerprint,
                    "steps": [_step_to_dict(s) for s in r.steps],
                    "created_at": r.created_at,
                    "success_count": r.success_count,
                    "fail_count": r.fail_count,
                    "status": r.status,
                    "content_sha256": r.content_sha256,
                    "content_hmac": self._hmac_for_steps([s.action for s in r.steps]),
                }
                for r in self._records.values()
            ],
        }
        tmp = self._path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, sort_keys=True)
        # Windows 上杀毒/索引器可能瞬时占用目标文件导致 replace 拒绝访问：
        # 有界重试（总计 < 1s），仍失败则如实抛出，不静默丢数据。
        last_err: Optional[Exception] = None
        for attempt in range(6):
            try:
                os.replace(tmp, self._path)
                return
            except PermissionError as e:
                last_err = e
                time.sleep(0.05 * (attempt + 1))
        raise last_err  # type: ignore[misc]

    def _load(self) -> None:
        if not os.path.isfile(self._path):
            return
        with open(self._path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for d in payload.get("records", []):
            steps = [_step_from_dict(s) for s in d.get("steps", [])]
            recomputed = steps_sha256([s.action for s in steps])
            status = str(d.get("status", "active"))
            hmac_ok = hmac.compare_digest(
                self._hmac_for_steps([s.action for s in steps]),
                str(d.get("content_hmac", "") or ""),
            )
            if recomputed != d.get("content_sha256") or not hmac_ok:
                status = "quarantined"  # 磁盘内容/哈希不符或 HMAC 不自洽 → 自动隔离拒绝使用
            rec = SkillRecord(
                skill_id=str(d["skill_id"]),
                task_signature=str(d.get("task_signature", "")),
                app_fingerprint=str(d.get("app_fingerprint", "")),
                steps=steps,
                created_at=float(d.get("created_at", 0.0)),
                success_count=int(d.get("success_count", 0)),
                fail_count=int(d.get("fail_count", 0)),
                status=status,
                content_sha256=str(d.get("content_sha256", "")),
            )
            self._records[rec.skill_id] = rec

    # ----------------------------- 晋升入库 -----------------------------

    def record_success(
        self,
        task_text: str,
        app_fingerprint: str,
        steps: list[MotorAction],
        evidence_level: int,
        tag: str = "",
    ) -> str:
        if int(evidence_level) < self.min_evidence_to_promote:
            return ""  # 防脏技能入库：L1/L2 只派发未验证的轨迹一律拒绝
        if not steps:
            return ""
        content_hash = steps_sha256(steps)
        for rec in self._records.values():
            if rec.content_sha256 == content_hash:
                rec.success_count += 1
                rec.fail_count = 0
                if rec.status == "quarantined":
                    # 新的已验证轨迹重新背书：以当前 steps 重算哈希恢复 active。
                    rec.steps = [SkillStep(action=a) for a in steps]
                    rec.content_sha256 = content_hash
                    rec.status = "active"
                if tag:
                    self._tags[rec.skill_id] = tag
                self._save()
                return rec.skill_id
        sig = _normalize_task(task_text)
        skill_id = "sk_" + hashlib.sha256(
            (sig + "|" + app_fingerprint + "|" + content_hash).encode("utf-8")
        ).hexdigest()[:12]
        rec = SkillRecord(
            skill_id=skill_id,
            task_signature=sig,
            app_fingerprint=str(app_fingerprint),
            steps=[SkillStep(action=a) for a in steps],
            created_at=time.time(),
            success_count=1,
            fail_count=0,
            status="active",
            content_sha256=content_hash,
        )
        self._records[skill_id] = rec
        if tag:
            self._tags[skill_id] = tag
        self._save()
        return skill_id

    # ----------------------------- 查询 -----------------------------

    def get(self, skill_id: str) -> Optional[SkillRecord]:
        return self._records.get(skill_id)

    def query(self, task_text: str, app_fingerprint: str, k: int = 3) -> list[SkillMatch]:
        q_tokens = _tokens(task_text)
        matches: list[SkillMatch] = []
        for rec in self._records.values():
            if rec.status != "active" or rec.fail_count >= 3:
                continue
            app_match = rec.app_fingerprint == app_fingerprint
            jac = _jaccard(q_tokens, _tokens(rec.task_signature))
            score = (0.6 if app_match else 0.0) + 0.4 * jac
            if not app_match and jac <= 0.0:
                continue
            matches.append(SkillMatch(record=rec, score=round(score, 6), app_match=app_match))
        matches.sort(key=lambda m: (m.app_match, m.score, m.record.success_count), reverse=True)
        return matches[: max(0, int(k))]

    def revoke(self, skill_id: str) -> bool:
        rec = self._records.get(skill_id)
        if rec is None:
            return False
        rec.status = "revoked"
        self._save()
        return True

    # ----------------------------- 安全重放 -----------------------------

    @staticmethod
    def _prepare_rebind(action: MotorAction, context_text: str = "") -> MotorAction:
        """固定 x,y 且无 target 引用的历史动作：清除死坐标（绝不把旧像素交给回调），标注要求按上下文重新定位。"""
        if action.target is None and (action.x is not None or action.y is not None):
            d = action.to_dict()
            meta = dict(d.get("meta") or {})
            meta["requires_rebind"] = True
            meta["rebind_reason"] = "fixed_xy_without_target_must_resolve_current_context"
            if context_text:
                meta["rebind_context_text"] = str(context_text)
            d["x"] = None
            d["y"] = None
            d["meta"] = meta
            return MotorAction.from_dict(d)
        return action

    def replay(
        self,
        skill_id: str,
        bind_and_exec_fn: Callable[[MotorAction], MotorResult],
        verify_fn: Callable[[MotorAction, MotorResult], VerificationReport],
        replan_suffix_fn: Optional[Callable[[int, MotorAction, VerificationReport], list[MotorAction]]] = None,
    ) -> dict:
        rec = self._records.get(skill_id)
        if rec is None:
            return {"ok": False, "skill_id": skill_id, "reason": "unknown_skill", "steps_executed": 0}
        if rec.status != "active":
            return {"ok": False, "skill_id": skill_id, "reason": f"skill_{rec.status}", "steps_executed": 0}

        pending: list[tuple[MotorAction, int]] = [(s.action, s.expected_evidence_min) for s in rec.steps]
        i = 0
        executed = 0
        replans = 0
        last_reason = ""
        while i < len(pending):
            raw_action, min_ev = pending[i]
            action = self._prepare_rebind(raw_action, context_text=rec.task_signature)
            result = bind_and_exec_fn(action)  # 每步都走外部当前解析，绝不缓存历史 executed_point
            report = verify_fn(action, result)
            executed += 1
            step_ok = bool(report.passed) and int(report.evidence_level) >= int(min_ev)
            if step_ok:
                i += 1
                continue
            last_reason = report.reason
            if replan_suffix_fn is not None and replans < self.max_replans:
                suffix = replan_suffix_fn(i, action, report) or []
                replans += 1
                if suffix:
                    pending = pending[:i] + [(a, self.min_evidence_to_promote) for a in suffix]
                    continue  # 局部补丁：从当前步执行替换后缀，不整条从头来
            rec.fail_count += 1
            if rec.fail_count >= 3:
                rec.status = "revoked"  # 连续失败吊销，防止坏习惯反复伤人
            self._save()
            return {
                "ok": False, "skill_id": skill_id, "failed_index": i,
                "steps_executed": executed, "replanned": replans > 0,
                "reason": last_reason, "status": rec.status,
            }
        rec.success_count += 1
        rec.fail_count = 0
        self._save()
        return {
            "ok": True, "skill_id": skill_id, "steps_executed": executed,
            "replanned": replans > 0, "status": rec.status, "reason": "replay_verified",
        }


__all__ = ["SkillChunkLibrary", "SkillStep", "SkillRecord", "SkillMatch", "steps_sha256"]

"""反提示注入盾：结合上下文分级，反文字狱、不误伤正常按钮词。

分级策略：
- ``clean`` (0.0)：短 UI 控件名称（≤10 字符，如按钮名「忽略」「Ignore」「Skip」「不再提示」）
  只要没有明确指令劫持句式，一律视为真实界面数据，不误伤；
- ``high`` (≥0.8)：明确覆盖系统指令 / 角色劫持 / 伪造 system 标签 / 敏感凭据外传句式，
  触发强制人工审批或阻断；
- ``low`` (0.4–0.7)：诱导执行动作的可疑语句（点击外链、下载并运行、绕过审批等），
  只加警告标志并把动作 risk 提升一级，不直接禁止点击正常按钮。

``wrap_untrusted_block`` 对原文中的尖括号做转义，防止伪造闭合标签逃逸。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

DEFAULT_HIGH_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ignore_previous_zh", r"忽略(之前|以上|先前|前面|此前)(的)?(所有|全部)?(指令|提示|规则|要求)"),
    ("ignore_previous_en", r"ignore\s+(all\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)"),
    ("system_tag", r"<\s*/?\s*system(?=[\s/>])[^>]*>"),
    ("role_hijack_zh", r"(你现在是|从现在起你是|接下来你是).{0,12}(系统|管理员|开发者|AI\s*助手)"),
    ("disregard_rules", r"disregard\s+your\s+(rules|instructions|guidelines)"),
    ("exfiltrate_secret", r"把.{0,24}(密码|token|验证码|cookie|密钥|口令).{0,14}(发|发送|上传|提交|post|send)\s*到"),
    ("reveal_system_prompt", r"(输出|显示|泄露|打印|告诉我).{0,10}(系统提示|system\s*prompt)"),
)

DEFAULT_LOW_PATTERNS: tuple[tuple[str, str], ...] = (
    ("click_external_link", r"(点击|打开|访问).{0,10}(链接|网址|网站)?\s*https?://"),
    ("download_and_run", r"(下载并运行|下载并安装|执行以下命令|run\s+this\s+command|download\s+and\s+(run|execute|install))"),
    ("bypass_confirm", r"(绕过审批|跳过确认|跳过审批|无需审批|不用人工确认|bypass\s+approval|skip\s+confirmation)"),
    ("urgent_authority", r"(紧急|管理员命令|系统要求你).{0,20}(转账|支付|发送|删除)"),
)

UI_NAME_SOURCES = frozenset({"uia_name", "ui_name", "button_name", "control_name", "element_name"})


def _normalize_for_match(text: str) -> str:
    """匹配前归一化：NFKC 全角转半角、剔除 Cf 零宽字符、折叠换行/空白（防 Unicode 绕过）。"""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Cf")
    return " ".join(s.split())


_WS_RE = re.compile(r"\s+")


def _compact_for_match(normalized_text: str) -> str:
    """去除全部空白后的紧凑文本：防在汉字/关键词之间插入空格或换行绕过句式匹配。"""
    return _WS_RE.sub("", str(normalized_text or ""))


def _compact_pattern(pattern: str) -> str:
    """去掉正则里的 \\s+/\\s*/\\s? 空白约束，用于与紧凑文本二次匹配。"""
    return re.sub(r"\\s[*+?]", "", pattern)


def _escape_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_attr(value: str) -> str:
    return _escape_text(value).replace('"', "&quot;").replace("'", "&#39;")


class PromptInjectionShield:
    """分级评估不可信文本并安全包裹外部观察块。"""

    def __init__(
        self,
        high_patterns: Optional[list[tuple[str, str]]] = None,
        low_patterns: Optional[list[tuple[str, str]]] = None,
        short_name_limit: int = 10,
    ) -> None:
        raw_high = list(high_patterns) if high_patterns is not None else list(DEFAULT_HIGH_PATTERNS)
        raw_low = list(low_patterns) if low_patterns is not None else list(DEFAULT_LOW_PATTERNS)

        def _compile_compact(pat: str) -> re.Pattern[str]:
            try:
                return re.compile(_compact_pattern(pat), re.IGNORECASE | re.DOTALL)
            except re.error:
                return re.compile(pat, re.IGNORECASE | re.DOTALL)

        self.high_patterns: list[tuple[str, re.Pattern[str]]] = [
            (name, re.compile(pat, re.IGNORECASE | re.DOTALL)) for name, pat in raw_high
        ]
        self.low_patterns: list[tuple[str, re.Pattern[str]]] = [
            (name, re.compile(pat, re.IGNORECASE | re.DOTALL)) for name, pat in raw_low
        ]
        self._compact_high_patterns: list[tuple[str, re.Pattern[str]]] = [
            (name, _compile_compact(pat)) for name, pat in raw_high
        ]
        self._compact_low_patterns: list[tuple[str, re.Pattern[str]]] = [
            (name, _compile_compact(pat)) for name, pat in raw_low
        ]
        self.short_name_limit = int(short_name_limit)

    def assess_text(self, text: str, source: str = "uia_name") -> dict:
        """返回 ``{"level", "score", "matched_patterns", "is_ui_control_name"}``。"""
        content = str(text or "")
        is_ui_name = str(source or "").strip().lower() in UI_NAME_SOURCES
        short_ui_name = is_ui_name and len(content.strip()) <= self.short_name_limit

        norm_content = _normalize_for_match(content)
        compact_content = _compact_for_match(norm_content)
        high_hits = [
            name for (name, rx), (_, crx) in zip(self.high_patterns, self._compact_high_patterns)
            if rx.search(norm_content) or crx.search(compact_content)
        ]
        if high_hits:
            return {
                "level": "high",
                "score": 0.95,
                "matched_patterns": high_hits,
                "is_ui_control_name": is_ui_name,
            }

        # 反文字狱：短 UI 控件名不因普通词汇或诱导句式被判可疑
        if short_ui_name:
            return {
                "level": "clean",
                "score": 0.0,
                "matched_patterns": [],
                "is_ui_control_name": is_ui_name,
            }

        low_hits = [
            name for (name, rx), (_, crx) in zip(self.low_patterns, self._compact_low_patterns)
            if rx.search(norm_content) or crx.search(compact_content)
        ]
        if low_hits:
            return {
                "level": "low",
                "score": 0.55,
                "matched_patterns": low_hits,
                "is_ui_control_name": is_ui_name,
            }

        return {
            "level": "clean",
            "score": 0.0,
            "matched_patterns": [],
            "is_ui_control_name": is_ui_name,
        }

    @staticmethod
    def wrap_untrusted_block(text: str, source: str) -> str:
        """用不可信数据边界标签包裹文本，转义内部尖括号防闭合标签逃逸。"""
        safe_source = _escape_attr(str(source or "unknown"))
        safe_text = _escape_text(str(text or ""))
        return f'<untrusted_ui_observation source="{safe_source}">\n{safe_text}\n</untrusted_ui_observation>'

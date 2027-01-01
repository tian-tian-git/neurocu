"""DOM 定位与坐标换算（CDP 直读，毫秒级、像素级）。

坐标系约定（本包铁律，与 NeuroCU contracts 对齐）：
- DomCandidate.rect_css        : CSS 像素、【视口】坐标（getBoundingClientRect 实时值，随滚动变化）。
- DomCandidate.rect_css_page   : CSS 像素、【页面】坐标 = rect_css + (scroll_x, scroll_y)。
- to_screen_point 输出         : 【屏幕物理像素】= 内容区原点(物理) + CSS坐标 × 比例。
- devicePixelRatio (dpr)       : CSS 像素 → 物理像素 的比值。scale_factor 参数与 dpr 同义，
  提供 scale_factor 时【替代】dpr，绝不相乘（防止重复乘 dpr 的经典错误）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any

COORDINATE_SPACE = "css_viewport"

# ---------------- 文本归一化与匹配打分（Python 与注入 JS 严格同构） ----------------

def normalize_text(text: str | None) -> str:
    """归一化：合并连续空白、去首尾空白、大小写不敏感。"""
    if text is None:
        return ""
    return " ".join(str(text).split()).lower()


def match_score(query: str, text: str) -> float:
    """精确相等 1.0 > 词边界前缀 0.7 > 子串包含 0.4 > 不匹配 0.0。

    相邻档差 0.3（满足任务书 ≥0.3 分差要求）：
    「保存」vs「保存」=1.0；「保存」vs「保存并关闭」=0.7（CJK 字符即词边界）；
    「保存」vs「自动保存」=0.4（子串）；「保存」vs「另存为」=0.0（不含子串，天然不误中）。
    英文「save」vs「saved」不算词边界前缀（降为 0.4）。
    """
    q, t = normalize_text(query), normalize_text(text)
    if not q or not t:
        return 0.0
    if t == q:
        return 1.0
    if t.startswith(q):
        nxt = t[len(q)]
        if not (nxt.isascii() and nxt.isalnum()):
            return 0.7
    if q in t:
        return 0.4
    return 0.0


# ---------------- 候选数据结构 ----------------

@dataclass
class DomCandidate:
    """一个 DOM 定位候选。rect 均为 [x, y, w, h]。"""
    selector: str
    text: str
    role: str
    tag: str
    rect_css: list[float]            # CSS 视口坐标（coordinate_space="css_viewport"）
    rect_css_page: list[float]       # CSS 页面坐标
    visible: bool
    enabled: bool
    device_pixel_ratio: float
    scroll_x: float
    scroll_y: float
    occluded: bool = False           # 中心点被非自身/非子孙元素遮挡
    in_viewport: bool = True
    score: float = 0.0               # 文本匹配分（未含遮挡降权）
    matched_field: str = "innerText"
    coordinate_space: str = COORDINATE_SPACE

    @property
    def center_css(self) -> tuple[float, float]:
        return (self.rect_css[0] + self.rect_css[2] / 2.0,
                self.rect_css[1] + self.rect_css[3] / 2.0)

    @property
    def rank_score(self) -> float:
        """排序分：遮挡降权 0.5（与 fusion 的遮挡惩罚一致）。"""
        return self.score - (0.5 if self.occluded else 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- 自包含注入 JS（一次 Runtime.evaluate 完成全部遍历） ----------------
# 占位符用 JSON 字面量替换，保证查询串安全注入；遍历上限 MAX_NODES 防卡死。

_LOCATOR_JS = r"""
(() => {
  const QUERY = __QUERY_JSON__;
  const ROLE_FILTER = __ROLE_JSON__;
  const MAX_NODES = __MAXNODES_JSON__;
  const norm = (s) => (s == null ? '' : String(s)).replace(/\s+/g, ' ').trim().toLowerCase();
  const q = norm(QUERY);
  const scoreText = (t) => {
    t = norm(t);
    if (!q || !t) return 0;
    if (t === q) return 1.0;
    if (t.startsWith(q)) {
      const nxt = t.charAt(q.length);
      if (!/[a-zA-Z0-9]/.test(nxt)) return 0.7;   // 词边界前缀（CJK/空白/标点均为边界）
    }
    if (t.indexOf(q) !== -1) return 0.4;
    return 0.0;
  };
  const implicitRole = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'button' || tag === 'summary') return 'button';
    if (tag === 'a') return el.hasAttribute('href') ? 'link' : 'generic';
    if (tag === 'label') return 'label';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (['button', 'submit', 'reset', 'image'].includes(t)) return 'button';
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'range') return 'slider';
      if (t === 'hidden') return null;
      return 'textbox';
    }
    if (el.isContentEditable) return 'textbox';
    return tag;
  };
  const cssPath = (el) => {
    if (el.id) return '#' + CSS.escape(el.id);
    const tid = el.getAttribute('data-testid');
    if (tid) return '[data-testid="' + tid.replace(/"/g, '\\"') + '"]';
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur.tagName.toLowerCase() !== 'body') {
      let part = cur.tagName.toLowerCase();
      const parent = cur.parentElement;
      if (parent) {
        const sibs = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
        if (sibs.length > 1) part += ':nth-of-type(' + (sibs.indexOf(cur) + 1) + ')';
      }
      parts.unshift(part);
      cur = parent;
    }
    return 'body > ' + parts.join(' > ');
  };
  const SEL = 'button, a, input, [role="button"], [role="link"], [role="menuitem"], [role="tab"], [contenteditable="true"], summary, label, span, div';
  const nodes = document.querySelectorAll(SEL);
  const out = [];
  const scanned = Math.min(nodes.length, MAX_NODES);
  for (let i = 0; i < scanned; i++) {
    const el = nodes[i];
    const role = implicitRole(el);
    if (role === null) continue;
    if (ROLE_FILTER && role !== ROLE_FILTER) continue;
    const rect = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    const visible = rect.width > 0 && rect.height > 0 &&
      cs.display !== 'none' && cs.visibility !== 'hidden' && cs.visibility !== 'collapse' &&
      parseFloat(cs.opacity) > 0.01 && cs.pointerEvents !== 'none';
    if (!visible) continue;   // 过滤零尺寸/隐藏元素（含继承的 visibility:hidden）
    const fields = {
      innerText: (el.innerText || '').slice(0, 200),
      ariaLabel: el.getAttribute('aria-label') || '',
      value: (el.value !== undefined && el.value !== null) ? String(el.value).slice(0, 200) : '',
      placeholder: el.getAttribute('placeholder') || ''
    };
    let best = 0, bestField = 'innerText', bestText = '';
    for (const [name, val] of Object.entries(fields)) {
      const s = scoreText(val);
      if (s > best || (s === best && s > 0 && name === 'innerText')) {
        best = s; bestField = name; bestText = norm(val);
      }
    }
    if (q && best === 0) continue;
    const cx = rect.x + rect.width / 2, cy = rect.y + rect.height / 2;
    const inVp = cx >= 0 && cy >= 0 && cx < window.innerWidth && cy < window.innerHeight;
    let occluded = false;
    if (inVp) {
      const hit = document.elementFromPoint(cx, cy);
      // 命中自身/子孙/祖先（如 label 包裹 input）均不算遮挡；被弹窗等外来元素盖住才算
      occluded = !(hit === el || el.contains(hit) || (hit && hit.contains(el)));
    }
    const enabled = !(el.disabled === true) && el.getAttribute('aria-disabled') !== 'true';
    const r3 = (v) => Math.round(v * 1000) / 1000;
    out.push({
      selector: cssPath(el),
      text: bestText || norm(fields.innerText || fields.ariaLabel || fields.value || fields.placeholder),
      role: role,
      tag: el.tagName.toLowerCase(),
      rect_css: [r3(rect.x), r3(rect.y), r3(rect.width), r3(rect.height)],
      rect_css_page: [r3(rect.x + window.scrollX), r3(rect.y + window.scrollY), r3(rect.width), r3(rect.height)],
      visible: true,
      enabled: enabled,
      occluded: occluded,
      in_viewport: inVp,
      score: best,
      matched_field: bestField
    });
  }
  return {
    dpr: window.devicePixelRatio,
    scroll_x: window.scrollX,
    scroll_y: window.scrollY,
    scanned: scanned,
    total_nodes: nodes.length,
    candidates: out
  };
})()
"""


def query_dom_targets(cdp, query: str, role_filter: str | None = None,
                      max_results: int = 20, max_nodes: int = 8000) -> list[DomCandidate]:
    """一次 Runtime.evaluate 注入自包含 JS，返回按匹配分排序的 DomCandidate 列表。

    cdp: 任何提供 evaluate(expression) -> JSON 值的对象（CdpSession 或测试替身）。
    排序：rank_score（文本分 - 遮挡0.5）降序；同分按 视口内 > enabled > 面积小（更精确）。
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    expr = (_LOCATOR_JS
            .replace("__QUERY_JSON__", json.dumps(query))
            .replace("__ROLE_JSON__", json.dumps(role_filter))
            .replace("__MAXNODES_JSON__", json.dumps(int(max_nodes))))
    payload = cdp.evaluate(expr)
    if not isinstance(payload, dict):
        raise RuntimeError(f"locator JS returned unexpected payload: {type(payload)}")
    dpr = float(payload.get("dpr", 1.0))
    sx = float(payload.get("scroll_x", 0.0))
    sy = float(payload.get("scroll_y", 0.0))
    candidates = [
        DomCandidate(
            selector=c["selector"], text=c["text"], role=c["role"], tag=c["tag"],
            rect_css=list(c["rect_css"]), rect_css_page=list(c["rect_css_page"]),
            visible=bool(c["visible"]), enabled=bool(c["enabled"]),
            device_pixel_ratio=dpr, scroll_x=sx, scroll_y=sy,
            occluded=bool(c.get("occluded", False)),
            in_viewport=bool(c.get("in_viewport", True)),
            score=float(c.get("score", 0.0)),
            matched_field=c.get("matched_field", "innerText"),
        )
        for c in payload.get("candidates", [])
    ]
    candidates.sort(key=lambda c: (-c.rank_score, not c.in_viewport, not c.enabled,
                                   c.rect_css[2] * c.rect_css[3]))
    return candidates[:max_results]


# ---------------- 坐标换算（CSS 视口 ↔ 屏幕/截图物理像素） ----------------

def _check_ratio(ratio: float) -> float:
    ratio = float(ratio)
    if ratio <= 0:
        raise ValueError("dpr/scale_factor must be positive")
    return ratio


def to_screen_point(candidate: DomCandidate,
                    browser_content_origin_screen: tuple[float, float] = (0, 0),
                    scale_factor: float | None = None) -> tuple[int, int]:
    """候选中心 CSS 视口坐标 → 屏幕物理像素（整数，四舍五入）。

    screen_x = origin_x + css_x * ratio
    - ratio 默认取 candidate.device_pixel_ratio（CSS→物理）。
    - scale_factor 非 None 时【替代】dpr（二者同义，绝不重复相乘！）。
      典型用法：外部截图为物理像素尺寸时，用 截图宽/视口CSS宽 推得 scale_factor 传入。
    - browser_content_origin_screen 是浏览器内容区（视口左上角）在屏幕上的物理像素原点。
    语义：candidate.coordinate_space == "css_viewport"，本函数只做视口→屏幕，不含滚动项
    （rect_css 本身已是滚动后的实时视口坐标）。
    """
    ratio = _check_ratio(scale_factor if scale_factor is not None
                         else candidate.device_pixel_ratio)
    ox, oy = browser_content_origin_screen
    cx, cy = candidate.center_css
    return (int(round(ox + cx * ratio)), int(round(oy + cy * ratio)))


def css_viewport_to_screen_phys(x: float, y: float,
                                content_origin_phys: tuple[float, float],
                                dpr: float) -> tuple[float, float]:
    """CSS 视口坐标 → 屏幕物理像素（浮点，无舍入）。"""
    dpr = _check_ratio(dpr)
    ox, oy = content_origin_phys
    return (ox + x * dpr, oy + y * dpr)


def screen_phys_to_css_viewport(px: float, py: float,
                                content_origin_phys: tuple[float, float],
                                dpr: float) -> tuple[float, float]:
    """屏幕物理像素 → CSS 视口坐标（浮点）。与上一函数互逆，往返误差仅来自调用方舍入。"""
    dpr = _check_ratio(dpr)
    ox, oy = content_origin_phys
    return ((px - ox) / dpr, (py - oy) / dpr)


def screenshot_phys_to_css_viewport(sx: float, sy: float,
                                    browser_content_origin_screen: tuple[float, float],
                                    dpr: float) -> tuple[float, float]:
    """全屏物理截图坐标 → CDP CSS 视口坐标。

    全屏截图原点即屏幕原点 (0,0)，故公式与 screen_phys_to_css_viewport 相同；
    独立命名以明确「截图像素」语义，防止误把截图坐标当 CSS 坐标直接点击。
    """
    return screen_phys_to_css_viewport(sx, sy, browser_content_origin_screen, dpr)


def css_viewport_to_screenshot_phys(x: float, y: float,
                                    browser_content_origin_screen: tuple[float, float],
                                    dpr: float) -> tuple[float, float]:
    """CDP CSS 视口坐标 → 全屏物理截图坐标（互逆函数）。"""
    return css_viewport_to_screen_phys(x, y, browser_content_origin_screen, dpr)


def css_page_to_viewport(x: float, y: float, scroll_x: float,
                         scroll_y: float) -> tuple[float, float]:
    """CSS 页面坐标 → CSS 视口坐标（减滚动偏移）。"""
    return (x - scroll_x, y - scroll_y)


def css_viewport_to_page(x: float, y: float, scroll_x: float,
                         scroll_y: float) -> tuple[float, float]:
    """CSS 视口坐标 → CSS 页面坐标（加滚动偏移）。"""
    return (x + scroll_x, y + scroll_y)
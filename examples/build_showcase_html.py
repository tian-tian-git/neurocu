# -*- coding: utf-8 -*-
"""build_showcase_html.py — 实跑 5 个示例收集 RESULT_JSON，生成单文件零外链离线回放器。

用法（仓库根目录）：python examples/build_showcase_html.py [--out 路径]
- 子进程逐个运行 01..05 示例（sys.executable -B，透传 NEUROCU_SRC 与 PYTHONDONTWRITEBYTECODE=1）；
- 任何一个失败（非零退出 / 无 RESULT_JSON / passed!=true / trace<4）则整体非零退出并打印原因；
- 输出 showcase.html：纯内联 CSS/JS/SVG/Canvas，零 script src、零外链，双击即开。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLES = [
    "01_quickstart_dryrun.py",
    "02_fovea_saccade_vision.py",
    "03_working_memory_episodic.py",
    "04_stagnation_and_safety.py",
    "05_skill_recovery_loop.py",
]
TABS = ["01 快速上手", "02 中央凹扫视", "03 工作记忆联想", "04 安全与停滞", "05 技能与自愈"]


def run_example(script: Path) -> dict:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if "NEUROCU_SRC" not in env:
        env["NEUROCU_SRC"] = str(HERE.parent / "src")
    proc = subprocess.run([sys.executable, "-B", str(script)], capture_output=True,
                          text=True, encoding="utf-8", errors="replace", env=env, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} 退出码 {proc.returncode}\nstderr: {proc.stderr[-1500:]}")
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON: "):
            payload = json.loads(line[len("RESULT_JSON: "):])
    if payload is None:
        raise RuntimeError(f"{script.name} stdout 缺少 RESULT_JSON 行")
    if payload.get("passed") is not True:
        raise RuntimeError(f"{script.name} passed != true")
    trace = payload.get("trace")
    if not isinstance(trace, list) or len(trace) < 4:
        raise RuntimeError(f"{script.name} trace 少于 4 步")
    return payload


def build_payload() -> dict:
    scenes = []
    for name, tab in zip(EXAMPLES, TABS):
        data = run_example(HERE / name)
        scenes.append({"id": data["example"], "tab": tab, "script": name,
                       "modules": data.get("modules", []), "trace": data["trace"]})
        print(f"[ok] {name}: {len(data['trace'])} 步，passed=true")
    return {"title": "NeuroCU 仿生人脑 Computer Use · 六大仿生根儿实跑回放", "scenes": scenes}


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeuroCU 仿生人脑 Computer Use · 六大仿生根儿实跑回放</title>
<style>
:root{
  --bg:#0B1220; --bg2:#101B31; --panel:rgba(22,34,58,.72); --line:#26395C;
  --txt:#EAF2FF; --dim:#8FA6C8; --cyan:#53E0C4; --blue:#7FC2FF; --gold:#FFD36A;
  --red:#FF6B7A; --green:#4ADE80; --mono:Consolas,"Cascadia Mono",Menlo,monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:"Microsoft YaHei","PingFang SC","Noto Sans CJK SC",system-ui,sans-serif;
  background:
    radial-gradient(1100px 520px at 82% -8%, rgba(83,224,196,.10), transparent 60%),
    radial-gradient(900px 480px at -10% 22%, rgba(127,194,255,.10), transparent 55%),
    linear-gradient(180deg,var(--bg) 0%,var(--bg2) 100%);
  color:var(--txt); min-height:100vh; padding:26px clamp(14px,3vw,44px) 60px;
}
.wrap{max-width:1280px;margin:0 auto}
header.hero{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;justify-content:space-between;margin-bottom:18px}
h1{font-size:clamp(20px,2.6vw,30px);letter-spacing:.5px;font-weight:700}
h1 .accent{color:var(--cyan)}
.sub{color:var(--dim);font-size:13px;margin-top:6px;line-height:1.7}
.badges{display:flex;flex-wrap:wrap;gap:6px;max-width:640px}
.badge{font-family:var(--mono);font-size:11px;color:var(--blue);border:1px solid var(--line);
  background:rgba(127,194,255,.07);padding:3px 9px;border-radius:999px;white-space:nowrap}
h2.sec{font-size:16px;margin:26px 0 12px;color:var(--txt);display:flex;align-items:center;gap:8px}
h2.sec::before{content:"";width:4px;height:16px;border-radius:2px;background:linear-gradient(180deg,var(--cyan),var(--blue))}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px 16px;
  backdrop-filter:blur(8px);transition:transform .18s ease,border-color .18s ease}
.card:hover{transform:translateY(-3px);border-color:#3B5A8F}
.card h3{font-size:14px;color:var(--cyan);margin-bottom:8px;font-weight:600}
.card p{font-size:12px;color:var(--dim);line-height:1.75;margin-top:8px}
.card svg{width:100%;height:86px;display:block}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}
.tab{cursor:pointer;border:1px solid var(--line);background:rgba(20,32,56,.7);color:var(--dim);
  padding:8px 16px;border-radius:10px;font-size:13px;transition:all .15s ease;user-select:none}
.tab:hover{color:var(--txt);border-color:#3B5A8F}
.tab.active{color:#08131F;background:linear-gradient(120deg,var(--cyan),var(--blue));font-weight:700;border-color:transparent}
.stage{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(300px,1fr);gap:14px}
@media(max-width:980px){.stage{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:14px;backdrop-filter:blur(8px)}
.screen-head{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px;flex-wrap:wrap}
.step-title{font-size:15px;font-weight:700}
.step-idx{color:var(--dim);font-family:var(--mono);font-size:12px;margin-left:8px}
.gate{font-size:12px;font-weight:700;padding:4px 12px;border-radius:999px;letter-spacing:1px;white-space:nowrap}
.gate.allow{color:#06281A;background:var(--green);box-shadow:0 0 14px rgba(74,222,128,.45)}
.gate.block{color:#2B070D;background:var(--red);box-shadow:0 0 14px rgba(255,107,122,.45)}
#cv{width:100%;height:auto;display:block;border-radius:10px;border:1px solid var(--line);background:#0A1322}
.controls{display:flex;align-items:center;gap:10px;margin-top:12px;flex-wrap:wrap}
.btn{cursor:pointer;border:1px solid var(--line);background:rgba(30,46,78,.85);color:var(--txt);
  padding:7px 14px;border-radius:9px;font-size:13px;transition:all .12s}
.btn:hover{border-color:var(--cyan);color:var(--cyan)}
.btn.playing{background:linear-gradient(120deg,var(--cyan),var(--blue));color:#08131F;font-weight:700;border-color:transparent}
#slider{flex:1;min-width:140px;accent-color:var(--cyan);height:4px}
.steplabel{font-family:var(--mono);font-size:12px;color:var(--dim);min-width:56px;text-align:right}
.desc{margin-top:10px;font-size:13px;color:var(--dim);line-height:1.8;min-height:44px}
.meters{display:grid;grid-template-columns:1fr;gap:10px;margin-top:12px}
.meter-row{display:flex;align-items:center;gap:10px;font-size:12px;color:var(--dim)}
.meter-row .lbl{width:118px;flex:none}
.bar{flex:1;height:8px;border-radius:4px;background:#16233E;overflow:hidden}
.bar>i{display:block;height:100%;border-radius:4px;background:linear-gradient(90deg,var(--cyan),var(--gold),var(--red));transition:width .3s ease}
.val{font-family:var(--mono);font-size:12px;color:var(--txt);min-width:64px;text-align:right}
.wm{display:flex;gap:5px;flex:1}
.slot{flex:1;height:26px;border-radius:6px;border:1px solid var(--line);background:#121E36;
  display:flex;align-items:center;justify-content:center;font-size:10px;color:var(--dim);
  overflow:hidden;white-space:nowrap;transition:all .25s}
.slot.used{background:rgba(83,224,196,.16);border-color:var(--cyan);color:var(--cyan)}
.slot.evict{background:rgba(255,211,106,.2);border-color:var(--gold);color:var(--gold);animation:pulse .9s ease infinite alternate}
@keyframes pulse{from{box-shadow:0 0 2px rgba(255,211,106,.2)}to{box-shadow:0 0 12px rgba(255,211,106,.65)}}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chip{font-size:11px;padding:3px 10px;border-radius:999px;border:1px solid var(--line);color:var(--dim)}
.chip.hot{color:var(--gold);border-color:var(--gold);background:rgba(255,211,106,.08)}
.side h3{font-size:13px;color:var(--blue);margin-bottom:8px;font-weight:600}
.classes{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.cls{font-family:var(--mono);font-size:11px;color:var(--cyan);background:rgba(83,224,196,.08);
  border:1px solid rgba(83,224,196,.35);padding:3px 8px;border-radius:7px}
pre#json{font-family:var(--mono);font-size:12px;line-height:1.7;background:#0A1322;border:1px solid var(--line);
  border-radius:10px;padding:12px;overflow:auto;max-height:430px;white-space:pre-wrap;word-break:break-all}
.j-key{color:var(--blue)} .j-str{color:var(--cyan)} .j-num{color:var(--gold)} .j-bool{color:#C4B2FF} .j-null{color:var(--dim)}
footer{margin-top:30px;color:var(--dim);font-size:12px;line-height:1.9;border-top:1px solid var(--line);padding-top:14px}
footer code{font-family:var(--mono);color:var(--blue)}
</style>
</head>
<body>
<div class="wrap">
<header class="hero">
  <div>
    <h1>NeuroCU <span class="accent">仿生人脑</span> Computer Use · 六大仿生根儿实跑回放</h1>
    <div class="sub">以下全部轨迹来自子进程真实运行主树 <b>neurocu</b> 包的 5 个标准示例（DryRunDriver 零真实键鼠），非手工造数。切换场景 Tab，用「上一步 / 播放 / 下一步」或滑块回放仿生大脑的每一步决策。</div>
  </div>
  <div class="badges" id="badges"></div>
</header>

<h2 class="sec">六大仿生根儿 · 机制图解</h2>
<div class="cards" id="cards"></div>

<h2 class="sec">实跑轨迹回放器</h2>
<div class="tabs" id="tabs"></div>
<div class="stage">
  <div class="panel">
    <div class="screen-head">
      <div><span class="step-title" id="stepTitle"></span><span class="step-idx" id="stepIdx"></span></div>
      <span class="gate allow" id="gateBadge">放行 ALLOW</span>
    </div>
    <canvas id="cv" width="960" height="600"></canvas>
    <div class="controls">
      <button class="btn" id="btnPrev">⏮ 上一步</button>
      <button class="btn" id="btnPlay">▶ 播放</button>
      <button class="btn" id="btnNext">下一步 ⏭</button>
      <input type="range" id="slider" min="0" max="3" step="1" value="0">
      <span class="steplabel" id="stepLabel">1 / 4</span>
    </div>
    <div class="desc" id="stepDesc"></div>
    <div class="meters">
      <div class="meter-row"><span class="lbl">预测误差 surprise</span><div class="bar"><i id="surpriseBar"></i></div><span class="val" id="surpriseVal">—</span></div>
      <div class="meter-row"><span class="lbl">工作记忆 7±2 槽位</span><div class="wm" id="wmSlots"></div><span class="val" id="wmVal">—</span></div>
    </div>
    <div class="chips" id="chips"></div>
  </div>
  <div class="panel side">
    <h3>当前步调用的真实主树类</h3>
    <div class="classes" id="classList"></div>
    <h3>关键返回字段（真实 JSON）</h3>
    <pre id="json"></pre>
  </div>
</div>

<footer>
  生成方式：<code>python examples/build_showcase_html.py</code> 子进程实跑 5 个示例并解析各自 stdout 末尾的 <code>RESULT_JSON:</code> 行嵌入本页。
  单文件自包含：零 <code>script src</code>、零外链资源，断网双击即开。驱动全程 <code>DryRunDriver / 内存假状态</code>，不触碰真实鼠标键盘。
</footer>
</div>

<script id="payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("payload").textContent);
const SCENES = DATA.scenes;
const $ = id => document.getElementById(id);

/* ---------- 六张机制卡片（纯内联 SVG） ---------- */
const MECH = [
 {t:"① 中央凹视觉与扫视", d:"低清全局底图 + ≤3 个原生高清中央凹 ROI；扫视瞬间抑制自身引发的像素抖动，坐标精确映射回物理屏幕。",
  svg:`<svg viewBox="0 0 300 86"><rect x="8" y="8" width="180" height="70" rx="6" fill="none" stroke="#26395C"/><g stroke="#1C2C4C"><line x1="68" y1="8" x2="68" y2="78"/><line x1="128" y1="8" x2="128" y2="78"/><line x1="8" y1="43" x2="188" y2="43"/></g><circle cx="98" cy="40" r="22" fill="rgba(83,224,196,.14)" stroke="#53E0C4" stroke-width="2"/><circle cx="98" cy="40" r="4" fill="#53E0C4"/><rect x="210" y="16" width="76" height="54" rx="6" fill="rgba(83,224,196,.10)" stroke="#53E0C4"/><line x1="120" y1="40" x2="210" y2="40" stroke="#7FC2FF" stroke-dasharray="4 3"/><text x="216" y="80" fill="#8FA6C8" font-size="10">高清 ROI ×3</text></svg>`},
 {t:"② 双通路 + 本体感觉 UIA", d:"背侧快反射毫秒级响应，腹侧慢思考规划复杂任务；UIA 控件树提供不依赖像素的本体感觉锚点。",
  svg:`<svg viewBox="0 0 300 86"><rect x="10" y="10" width="80" height="26" rx="6" fill="rgba(255,211,106,.12)" stroke="#FFD36A"/><text x="22" y="27" fill="#FFD36A" font-size="11">背侧快反射</text><rect x="10" y="50" width="80" height="26" rx="6" fill="rgba(127,194,255,.12)" stroke="#7FC2FF"/><text x="22" y="67" fill="#7FC2FF" font-size="11">腹侧慢思考</text><path d="M90 23 L150 43 M90 63 L150 43" stroke="#8FA6C8" fill="none"/><rect x="150" y="30" width="60" height="26" rx="6" fill="none" stroke="#53E0C4"/><text x="158" y="47" fill="#53E0C4" font-size="11">路由决策</text><g stroke="#26395C" fill="none"><rect x="232" y="12" width="56" height="16" rx="3"/><rect x="244" y="36" width="44" height="16" rx="3"/><rect x="244" y="60" width="44" height="16" rx="3"/><path d="M260 28 v8 M266 52 v8"/></g><text x="232" y="84" fill="#8FA6C8" font-size="10">UIA 控件树</text></svg>`},
 {t:"③ 预测编码与伴随放电", d:"动作发出前投递预期副本，只把预测误差 surprise 上传前额叶；语义后置条件防抖收敛，证据分级 L1–L5。",
  svg:`<svg viewBox="0 0 300 86"><rect x="10" y="26" width="70" height="30" rx="6" fill="none" stroke="#7FC2FF"/><text x="20" y="45" fill="#7FC2FF" font-size="11">预期副本</text><rect x="120" y="26" width="70" height="30" rx="6" fill="none" stroke="#53E0C4"/><text x="130" y="45" fill="#53E0C4" font-size="11">实际观测</text><circle cx="230" cy="41" r="16" fill="none" stroke="#FFD36A"/><text x="222" y="46" fill="#FFD36A" font-size="13">ΣΔ</text><path d="M80 41 H120 M190 41 H214" stroke="#8FA6C8"/><path d="M246 41 H284" stroke="#FF6B7A" stroke-width="2"/><text x="248" y="30" fill="#FF6B7A" font-size="10">surprise↑</text><text x="248" y="60" fill="#4ADE80" font-size="10">收敛 L4/L5</text></svg>`},
 {t:"④ 基底节技能组块", d:"L4 已验证轨迹蒸馏成参数化宏，零模型本地回放；每步当前重绑定，失败局部后缀重规划，连败自动吊销。",
  svg:`<svg viewBox="0 0 300 86"><g fill="rgba(83,224,196,.12)" stroke="#53E0C4"><rect x="12" y="30" width="40" height="26" rx="5"/><rect x="60" y="30" width="40" height="26" rx="5"/><rect x="108" y="30" width="40" height="26" rx="5"/></g><path d="M52 43 H60 M100 43 H108" stroke="#8FA6C8"/><rect x="170" y="20" width="110" height="46" rx="8" fill="rgba(255,211,106,.10)" stroke="#FFD36A"/><text x="182" y="40" fill="#FFD36A" font-size="11">SkillMacro</text><text x="182" y="56" fill="#8FA6C8" font-size="10">\${slot} 参数化</text><path d="M148 43 H170" stroke="#8FA6C8" stroke-dasharray="4 3"/></svg>`},
 {t:"⑤ 前额叶安全抑制", d:"禁区硬底线任何令牌不可绕过；反注入分级；critical 动作必须 HMAC 审批令牌绑定 ROI 像素哈希并原子核销防重放。",
  svg:`<svg viewBox="0 0 300 86"><path d="M60 12 L96 24 V48 C96 66 60 76 60 76 C60 76 24 66 24 48 V24 Z" fill="rgba(255,107,122,.10)" stroke="#FF6B7A"/><path d="M46 44 l10 10 l20 -22" stroke="#4ADE80" stroke-width="3" fill="none"/><rect x="130" y="22" width="70" height="20" rx="4" fill="none" stroke="#26395C" stroke-dasharray="4 3"/><text x="138" y="36" fill="#FF6B7A" font-size="10">禁区 DENY</text><rect x="130" y="52" width="70" height="20" rx="4" fill="none" stroke="#4ADE80"/><text x="136" y="66" fill="#4ADE80" font-size="10">令牌 ALLOW</text><circle cx="248" cy="43" r="18" fill="none" stroke="#FFD36A"/><rect x="240" y="40" width="16" height="12" rx="2" fill="#FFD36A"/><path d="M243 40 v-5 a5 5 0 0 1 10 0 v5" stroke="#FFD36A" fill="none"/></svg>`},
 {t:"⑥ L1–L5 分级自愈", d:"失败先零模型轻纠偏，再安全弹窗清理、深度重绑、慢脑重规划；安全红线直接 L5 人工接管，双预算熔断防死循环。",
  svg:`<svg viewBox="0 0 300 86"><g font-size="10"><rect x="10" y="60" width="44" height="16" rx="3" fill="rgba(74,222,128,.15)" stroke="#4ADE80"/><text x="20" y="72" fill="#4ADE80">L1 纠偏</text><rect x="66" y="46" width="44" height="16" rx="3" fill="rgba(83,224,196,.15)" stroke="#53E0C4"/><text x="76" y="58" fill="#53E0C4">L2 弹窗</text><rect x="122" y="32" width="44" height="16" rx="3" fill="rgba(127,194,255,.15)" stroke="#7FC2FF"/><text x="132" y="44" fill="#7FC2FF">L3 重绑</text><rect x="178" y="18" width="44" height="16" rx="3" fill="rgba(255,211,106,.15)" stroke="#FFD36A"/><text x="188" y="30" fill="#FFD36A">L4 重规划</text><rect x="234" y="4" width="52" height="16" rx="3" fill="rgba(255,107,122,.15)" stroke="#FF6B7A"/><text x="240" y="16" fill="#FF6B7A">L5 人工</text></g><path d="M54 68 L66 54 M110 54 L122 40 M166 40 L178 26 M222 26 L234 12" stroke="#8FA6C8"/></svg>`},
];
$("cards").innerHTML = MECH.map(m =>
  `<div class="card"><h3>${m.t}</h3>${m.svg}<p>${m.d}</p></div>`).join("");

/* ---------- 模块徽章 ---------- */
const allMods = [...new Set(SCENES.flatMap(s => s.modules))].sort();
$("badges").innerHTML = allMods.map(m => `<span class="badge">${m}</span>`).join("");

/* ---------- Tab 与回放状态 ---------- */
let sceneIdx = 0, stepIdx = 0, playing = false, timer = null;
$("tabs").innerHTML = SCENES.map((s, i) =>
  `<div class="tab${i===0?" active":""}" data-i="${i}">${s.tab}</div>`).join("");
$("tabs").addEventListener("click", e => {
  const t = e.target.closest(".tab"); if (!t) return;
  sceneIdx = +t.dataset.i; stepIdx = 0; stopPlay();
  document.querySelectorAll(".tab").forEach((el, i) => el.classList.toggle("active", i === sceneIdx));
  render();
});

function cur(){ return SCENES[sceneIdx]; }
function step(){ return cur().trace[stepIdx]; }

/* ---------- JSON 高亮 ---------- */
function hl(obj){
  let s = JSON.stringify(obj, null, 2);
  s = s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  return s.replace(/("(\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g, m => {
    let cls = "j-num";
    if (/^"/.test(m)) cls = /:$/.test(m) ? "j-key" : "j-str";
    else if (/true|false/.test(m)) cls = "j-bool";
    else if (/null/.test(m)) cls = "j-null";
    return `<span class="${cls}">${m}</span>`;
  });
}

/* ---------- 画布：模拟桌面 + 中央凹 + 扫视线 ---------- */
const cv = $("cv"), ctx = cv.getContext("2d");
let prevFocus = null, animT = 1, animReq = null;

function rr(x, y, w, h, r){ ctx.beginPath(); ctx.roundRect(x, y, w, h, r); }

function drawScreen(){
  const W = cv.width, H = cv.height, st = step(), sc = sceneIdx;
  ctx.clearRect(0, 0, W, H);
  // 桌面背景
  const g = ctx.createLinearGradient(0, 0, 0, H);
  g.addColorStop(0, "#0C1526"); g.addColorStop(1, "#0A111F");
  ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
  // 窗口
  const wx = 60, wy = 44, ww = W - 120, wh = H - 110;
  ctx.fillStyle = "#101C33"; rr(wx, wy, ww, wh, 12); ctx.fill();
  ctx.strokeStyle = "#2A3F66"; ctx.lineWidth = 1.5; ctx.stroke();
  // 标题栏
  ctx.fillStyle = "#182A4A"; rr(wx, wy, ww, 34, 12); ctx.fill();
  ctx.fillStyle = "#0E1830"; ctx.fillRect(wx, wy + 22, ww, 12);
  ["#FF6B7A","#FFD36A","#4ADE80"].forEach((c, i) => {
    ctx.fillStyle = c; ctx.beginPath(); ctx.arc(wx + 20 + i * 20, wy + 17, 5, 0, 7); ctx.fill();
  });
  ctx.fillStyle = "#8FA6C8"; ctx.font = "13px 'Microsoft YaHei',sans-serif";
  ctx.fillText("NeuroCU 模拟桌面 — " + cur().tab, wx + 90, wy + 22);
  // 内容行（滚动内容随场景 02 的滚动步骤上移）
  const scrolled = sc === 1 && stepIdx >= 2;
  const off = scrolled ? 46 : 0;
  ctx.save(); ctx.beginPath(); ctx.rect(wx + 8, wy + 40, ww - 16, wh - 48); ctx.clip();
  for (let i = 0; i < 9; i++){
    const y = wy + 60 + i * 52 - off;
    ctx.fillStyle = i % 2 ? "#152441" : "#132138";
    rr(wx + 24, y, ww - 200, 34, 6); ctx.fill();
    ctx.fillStyle = "#22375C"; rr(wx + 36, y + 10, 120 + (i * 53) % 240, 14, 4); ctx.fill();
  }
  // 目标按钮
  ctx.fillStyle = "rgba(83,224,196,.18)"; rr(wx + 40, wy + 116 - off, 150, 40, 8); ctx.fill();
  ctx.strokeStyle = "#53E0C4"; ctx.stroke();
  ctx.fillStyle = "#53E0C4"; ctx.font = "14px 'Microsoft YaHei',sans-serif";
  ctx.fillText(sc === 4 ? "保存技能" : "立即导出", wx + 76, wy + 141 - off);
  // 输入框
  ctx.fillStyle = "#0D1830"; rr(wx + 240, wy + 176 - off, 240, 36, 8); ctx.fill();
  ctx.strokeStyle = "#2A3F66"; ctx.stroke();
  ctx.fillStyle = "#8FA6C8"; ctx.font = "12px Consolas,monospace";
  ctx.fillText(sc === 2 || sc === 0 ? "report_q4_v2.xlsx" : "文件名…", wx + 254, wy + 199 - off);
  // 外围干扰横幅
  ctx.fillStyle = "rgba(255,107,122,.14)"; rr(wx + ww - 160, wy + 56, 136, 40, 8); ctx.fill();
  ctx.strokeStyle = "#FF6B7A"; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#FF6B7A"; ctx.font = "12px 'Microsoft YaHei',sans-serif";
  ctx.fillText("外围干扰广告", wx + ww - 138, wy + 81);
  // 场景 02 第 4 步：巨型弹窗
  if (sc === 1 && stepIdx === 3){
    ctx.fillStyle = "rgba(235,240,250,.94)"; rr(wx + ww - 340, wy + 120, 280, 240, 10); ctx.fill();
    ctx.strokeStyle = "#FF6B7A"; ctx.lineWidth = 2.5; ctx.stroke(); ctx.lineWidth = 1.5;
    ctx.fillStyle = "#B33"; ctx.font = "bold 15px 'Microsoft YaHei',sans-serif";
    ctx.fillText("⚠ 巨型新弹窗（外感受）", wx + ww - 320, wy + 156);
    ctx.fillStyle = "#556"; ctx.font = "12px 'Microsoft YaHei',sans-serif";
    ctx.fillText("400×400 px · 面积 ≥ 6000 → 必打断", wx + ww - 320, wy + 184);
    ctx.fillStyle = "#DDE"; rr(wx + ww - 320, wy + 300, 100, 32, 6); ctx.fill();
    ctx.fillStyle = "#445"; ctx.fillText("诱导按钮", wx + ww - 296, wy + 321);
  }
  // 场景 04 禁区
  if (sc === 3){
    ctx.fillStyle = "rgba(255,107,122,.10)"; rr(wx + ww - 190, wy + wh - 96, 166, 72, 8); ctx.fill();
    ctx.strokeStyle = "#FF6B7A"; ctx.setLineDash([6, 4]); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#FF6B7A"; ctx.font = "12px 'Microsoft YaHei',sans-serif";
    ctx.fillText("禁区（密码面板）", wx + ww - 172, wy + wh - 56);
  }
  ctx.restore();
  // 扫视视线：上一焦点 → 当前焦点
  const fx = st.focus_xy[0] * W, fy = st.focus_xy[1] * H;
  if (prevFocus && animT < 1){
    const px = prevFocus[0] * W, py = prevFocus[1] * H;
    const cx2 = px + (fx - px) * animT, cy2 = py + (fy - py) * animT;
    ctx.strokeStyle = "rgba(127,194,255,.75)"; ctx.lineWidth = 2; ctx.setLineDash([7, 5]);
    ctx.beginPath(); ctx.moveTo(px, py);
    ctx.quadraticCurveTo((px + fx) / 2, Math.min(py, fy) - 46, cx2, cy2); ctx.stroke();
    ctx.setLineDash([]); ctx.lineWidth = 1.5;
  }
  // 中央凹高亮圈（双层 + 十字）
  const blocked = st.gate === "block";
  const col = blocked ? "#FF6B7A" : "#53E0C4";
  ctx.strokeStyle = col; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(fx, fy, 34, 0, 7); ctx.stroke();
  ctx.strokeStyle = blocked ? "rgba(255,107,122,.4)" : "rgba(83,224,196,.4)";
  ctx.beginPath(); ctx.arc(fx, fy, 48, 0, 7); ctx.stroke();
  ctx.lineWidth = 1.5; ctx.strokeStyle = col;
  ctx.beginPath();
  ctx.moveTo(fx - 12, fy); ctx.lineTo(fx + 12, fy);
  ctx.moveTo(fx, fy - 12); ctx.lineTo(fx, fy + 12); ctx.stroke();
  ctx.fillStyle = col; ctx.font = "11px Consolas,monospace";
  ctx.fillText(`fovea (${st.focus_xy[0].toFixed(2)}, ${st.focus_xy[1].toFixed(2)})`, fx + 40, fy - 40);
  // 底部状态条
  ctx.fillStyle = "#8FA6C8"; ctx.font = "12px 'Microsoft YaHei',sans-serif";
  ctx.fillText("模拟屏幕 1280×800 → 归一化坐标回放 · 零真实输入", wx, H - 26);
}

function animateTo(){
  animT = 0;
  if (animReq) cancelAnimationFrame(animReq);
  const t0 = performance.now();
  const tick = now => {
    animT = Math.min(1, (now - t0) / 320);
    drawScreen();
    if (animT < 1) animReq = requestAnimationFrame(tick);
  };
  animReq = requestAnimationFrame(tick);
}

/* ---------- 渲染 ---------- */
function render(){
  const st = step(), tr = cur().trace;
  $("stepTitle").textContent = st.title;
  $("stepIdx").textContent = cur().script;
  $("stepLabel").textContent = `${stepIdx + 1} / ${tr.length}`;
  $("slider").max = String(tr.length - 1);
  $("slider").value = String(stepIdx);
  const gb = $("gateBadge");
  gb.className = "gate " + (st.gate === "block" ? "block" : "allow");
  gb.textContent = st.gate === "block" ? "拦截 BLOCK" : "放行 ALLOW";
  $("stepDesc").textContent = st.desc;
  // surprise 条
  const ex = st.extra || {};
  let sp = typeof ex.surprise === "number" ? ex.surprise : null;
  if (sp === null && typeof ex.score === "number") sp = null;
  $("surpriseBar").style.width = sp === null ? "0%" : Math.round(sp * 100) + "%";
  $("surpriseVal").textContent = sp === null ? "本步无预测" : sp.toFixed(2);
  // 工作记忆槽位
  const wmN = typeof st.wm_slots === "number" ? st.wm_slots : null;
  const beforeFill = typeof ex.wm_before_fill === "number" ? ex.wm_before_fill : null;
  const evicting = wmN !== null && wmN >= 7 &&
    ((beforeFill !== null && beforeFill < 7) || (Array.isArray(ex.evicted_titles) && ex.evicted_titles.length > 0));
  let slotsHtml = "";
  for (let i = 0; i < 7; i++){
    const used = wmN !== null && i < wmN;
    const ev = evicting && i === 0;
    slotsHtml += `<div class="slot${used ? " used" : ""}${ev ? " evict" : ""}">${ev ? "淘汰" : used ? (i + 1) : ""}</div>`;
  }
  $("wmSlots").innerHTML = slotsHtml;
  $("wmVal").textContent = wmN === null ? "本场景未用" : `${wmN} / 7`;
  // 恢复/停滞等级、证据等级 chips
  const chips = [];
  if (typeof ex.stagnation_level === "string") chips.push({t: `停滞: ${ex.stagnation_level}`, hot: ex.stagnation_level !== "ok" && ex.stagnation_level !== "warn"});
  if (typeof ex.level === "number") chips.push({t: `恢复等级 L${ex.level}`, hot: ex.level >= 4});
  if (typeof ex.final_level === "string") chips.push({t: `恢复后: ${ex.final_level}`, hot: false});
  if (typeof ex.evidence_level === "number") chips.push({t: `证据 L${ex.evidence_level}`, hot: ex.evidence_level >= 4});
  if (ex.decision) chips.push({t: `gate: ${ex.decision}`, hot: ex.decision !== "allow"});
  if (ex.verdict) chips.push({t: `verdict: ${ex.verdict}`, hot: ex.verdict === "needs_approval"});
  if (ex.reason) chips.push({t: ex.reason, hot: false});
  $("chips").innerHTML = chips.map(c => `<span class="chip${c.hot ? " hot" : ""}">${c.t}</span>`).join("");
  // 类名与 JSON
  $("classList").innerHTML = (st.classes || []).map(c => `<span class="cls">${c}</span>`).join("");
  $("json").innerHTML = hl({title: st.title, gate: st.gate, focus_xy: st.focus_xy,
    ...(typeof st.wm_slots === "number" ? {wm_slots: st.wm_slots} : {}), classes: st.classes, extra: ex});
  animateTo();
  prevFocus = st.focus_xy;
}

/* ---------- 控制 ---------- */
function go(i){
  const n = cur().trace.length;
  stepIdx = Math.max(0, Math.min(n - 1, i));
  render();
}
function stopPlay(){
  playing = false;
  if (timer){ clearInterval(timer); timer = null; }
  $("btnPlay").textContent = "▶ 播放";
  $("btnPlay").classList.remove("playing");
}
$("btnPrev").addEventListener("click", () => { stopPlay(); go(stepIdx - 1); });
$("btnNext").addEventListener("click", () => { stopPlay(); go(stepIdx + 1); });
$("slider").addEventListener("input", e => { stopPlay(); go(+e.target.value); });
$("btnPlay").addEventListener("click", () => {
  if (playing){ stopPlay(); return; }
  playing = true;
  $("btnPlay").textContent = "⏸ 暂停";
  $("btnPlay").classList.add("playing");
  if (stepIdx >= cur().trace.length - 1) go(0);
  timer = setInterval(() => {
    if (stepIdx >= cur().trace.length - 1){ stopPlay(); return; }
    go(stepIdx + 1);
  }, 1600);
});
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft"){ stopPlay(); go(stepIdx - 1); }
  if (e.key === "ArrowRight"){ stopPlay(); go(stepIdx + 1); }
});
render();
</script>
</body>
</html>
"""


def render_html(payload: dict) -> str:
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    blob = blob.replace("</", "<\\/")  # 防止 </script> 提前闭合
    return HTML_TEMPLATE.replace("__PAYLOAD_JSON__", blob)


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 NeuroCU 示例回放器 showcase.html")
    ap.add_argument("--out", default=str(HERE / "showcase.html"), help="输出 HTML 路径")
    args = ap.parse_args()
    try:
        payload = build_payload()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    html = render_html(payload)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"[done] {out} ({len(html.encode('utf-8'))} bytes, {len(payload['scenes'])} 场景)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
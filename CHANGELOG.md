# Changelog

## [0.9.46] - 2027-01-02 — 真实使用反馈闭环修复（长文 prompt 投递 / UIA 模型回读 / DPI / Electron 环境 / 后台抓屏）

### Fixed
- **Electron 宿主环境启动秒退**（新增 `src/neurocu/process_launch.py`）：`clean_electron_env` 大小写不敏感清理 `ELECTRON_RUN_AS_NODE` 与 `ELECTRON_*` 变量（支持 `keep`/`extra_env`，不改原字典），`launch_process` / `launch_electron_app` 在 Popen 前统一净化子进程环境并开启 DPI 感知；提供 `restart_client_for_hwnd`（仅终止目标窗口所属 PID，先取 exe 路径，拒绝自身/关键 PID）。
- **200% 缩放下坐标差 2 倍点偏**（新增 `src/neurocu/dpi.py`）：统一 `ensure_dpi_awareness`（SetProcessDpiAwarenessContext(-4) → shcore SetProcessDpiAwareness(2) → SetProcessDPIAware 回退，兼容已设置 E_ACCESSDENIED）与 `physical_window_rect`（Per-Monitor V2 线程上下文包裹 GetWindowRect）；包导入、UIA 本体感觉、屏幕抓屏与 Win32 输入驱动统一接入。
- **Electron UIA 假死 / Select model 标签丢失**（`src/neurocu/proprio/uia_win.py`）：`UIAProprioceptor` 新增 `find_label`、`verify_label`（复用 STA worker 硬超时与退役换 worker）与 `select_model`（下拉激活→限时找选项→点击后强制新鲜 UIA 树回读标签，绝不复用点击前快照；连续失败达到阈值调用 `restart_callback` 或显式 `allow_client_restart` 重启对应客户端）。
- **WBCN `prompt_not_in_box_after_channels`**（`src/neurocu/drivers/adaptive_input.py`）：修复 WM_CHAR 剥离换行后回读期望未同步剥离导致必判失败、contenteditable `\ufeff`/`\u200b` 干扰精确比对、异步 React 更新单次立即回读误判、通道 A 部分写入后通道 B 整段重打重复拼接；Electron `chat_mode` 自动优先 WM_CHAR 保持 React 状态同步；新增 `send_prompt`（别名 `dispatch_prompt`）闭环：写后复核查框内仍含 prompt 再按 Enter，并核验框已清空（残留非空且未提供确认回调时不冒充清空）/外部回调确认后才返回 `sent=True`。

- **后台/遮挡窗口抓屏空白与卡死回退**（`src/neurocu/vision/screen_capture.py`）：针对后台标签截图空白与窗口截图兼容性问题补强抓屏回退路径，配合统一物理像素 DPI 口径减少取图偏移。

### Verification
- 离线全量 pytest：**4425 passed in 113.70s (0:01:53)**（0 failed、0 errors）；官方隐私扫描 `scripts/release_privacy_scan.py` 通过（0 hits、0 违规媒体）。

## [0.9.45] - 2027-01-02 — R16 叠层与认知桥接对抗红队加固

### Security / Fixed
- **R16 叠层与桥接红队修复**：针对 `hud_overlay.py` 与 `hud_bridge.py` 在极端脉冲周期数值、快速启停代际竞态、恶意对象脱敏边界与异常透传方面挖出的漏洞进行最小增量加固（详细 POC 与根因记录见红队任务摘要；共 24 项 POC 回归修后 VULN=0）。
- 补丁通过防老洞回退门禁：原有测试 0 删改断言、不减少通过数，新增独立回归测试 0 个文件。

### Verification
- 发布库全量测试 **4395 passed in 118.02s (0:01:58)**（0 failed、0 errors）；官方隐私扫描 `scripts/release_privacy_scan.py` 通过；测试结束屏幕残留窗口 0。

## [0.9.44] - 2027-01-02

### Added
- **`src/neurocu/hud_bridge.py` 非侵入叠层桥接层**：`HudBridge`（所有权分离：内部自建负责启停销毁、外部注入只更新不接管；`enabled=False` 完全旁路）、`wrap_planner_with_hud` 与 `wrap_executor_with_hud`（原样透传返回值与异常，叠层异常内部隔离记入 `last_hud_error`）；默认 `redact_text=True` 隐私脱敏与 `max_label_chars` 标签截断，安全门拦截自动展示「安全抑制 · 未执行」。
- **`examples/06_hud_cognitive_loop.py`**：默认 dry_run 对照演示（验证带/不带叠层 episode 状态与轨迹数一致），`--live` 真机半透明叠层演示并自检全部窗口销毁。
- **`tests/test_hud_bridge.py`**：121 项测试；`test_self_contained_imports.py` 纳入 `neurocu.hud_bridge`。

### Verification
- 发布库全量测试 **4395 passed in 131.90s (0:02:11)**（0 failed、0 errors）；监工独立复跑 `--live` 真窗示例输出 `ALL_HUD_WINDOWS_DESTROYED=True` 且 10s 内进程退出，屏幕零残留窗口与零 `Ghost` 窗口。

## [0.9.43] - 2027-01-02

### Added
- **品牌神经虹膜 Logo 与 `hud_logo.py` / `hud_overlay.py` 半透明工作叠层**：深墨蓝 + 青绿/翡翠虹膜视觉标识（`assets/` 下 SVG 与 64–512px 真透明 RGBA PNG）；Win32 原生分层窗口实现 `WS_EX_TRANSPARENT` 鼠标真穿透、`WS_EX_NOACTIVATE` 不抢键盘焦点，胶囊内嵌 Logo/进度条 + 中心留空视网膜聚焦环。
- **专用 UI 消息泵线程架构（防黑框残留与跨线程死锁）**：窗口创建、`UpdateLayeredWindow`、消息泵与销毁全部在专用 UI 线程同线程执行；调用方不泵消息也不会产生 DWM `Ghost` 未响应窗口；`stop()` join 超时上限 2s 并配 `atexit` 退出自动销毁兜底；非 Windows / `dry_run=True` 自动纯内存降级。

### Verification
- 发布库全量测试 **4273 passed in 103.38s (0:01:43)**（0 failed、0 errors、0 skipped）；其中 `test_hud_overlay.py` 187 项（含不泵消息主线程抗 Ghost/抗卡死与退出兜底 2 项新增回归）。
- 子进程精确复现短 sleep 无消息泵脚本 0.42s 退出码 0、故意不调用 `stop()` 直接退出 1.31s 自动清理，退出后 `EnumWindows` 残留窗口与 `Ghost` 窗口均为 0。

## [0.9.7] - 2027-01-01

### Added
- 新增 `src/neurocu/win_adapters/`（Windows 常用应用「语义意图 → 安全动作计划」适配器包：`NotepadAdapter`、`CalculatorAdapter`、`ExplorerAdapter`、统一入口 `build_app_plan`、`resolve_role_point` 等），只生成 JSON 可序列化计划不执行真实动作；fail-closed 意图白名单、AST 算术白名单禁注入、资源管理器危险协议与删除意图硬拦截、`redacted_dict()` 长度占位脱敏、确定性序列化与 UIA 元素中心点解析。
- 新增 `tests/test_win_adapters.py`（169 项单测，含主树真实类兼容测试）；`test_self_contained_imports.py` 纳入 `win_adapters` 各模块与公共符号校验。

### Verification
- 主树与发布包全量测试双双 **2538 passed**（0 failed），发布隐私扫描 0 命中。
## [0.9.6] - 2027-01-01

### Added
- **R4.5 `cognitive_loop`（仿生人脑闭环编排器）**：新增 `src/neurocu/cognitive_loop/`（`CognitiveOrchestrator`、`CognitiveConfig`、`ProposedAction`、`StepTrace`、`EpisodeResult`、`RuleBasedSimPlanner`），将前额叶工作记忆（`WorkingMemory`）、情景记忆（`EpisodicMemory`）、停滞监督（`StagnationGuard`）与多道安全门控串成「感知→联想→规划→先审后行抑制→执行→预测编码验证与反馈学习」闭环；安全门拦截动作严格 0 执行，审批默认 fail-closed，`StagnationGuard.observe` 每执行步仅调用一次不重复计数；硬步数预算、`halt_for_review` 熔断、`RLock` 线程安全与全链路脱敏。
- **标准 `examples/` 示例套件与离线可视化回放器**：新增 5 个可直接运行的示例脚本（`01`–`05`，覆盖快速上手、中央凹扫视、工作记忆联想、安全与停滞、技能与自愈）及 `build_showcase_html.py` 与生成好的单文件零外链回放页 `examples/showcase.html`。
- `pyproject.toml` 包数据纳入 `py.typed` 类型标记；`test_self_contained_imports.py` 纳入 `cognitive_loop` 各模块与公共符号来源校验。
- 新增 `tests/test_cognitive_loop.py`（59 项）与 `tests/test_examples.py`（41 项）测试。

### Verification
- 主树全量测试与发布包全量测试双双 **2360 passed**（0 failed），隐私与目录洁净度扫描 0 命中。
All notable changes to NeuroCU are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/lang/zh-CN/). All test counts below are real local runs (`pytest tests -p no:cacheprovider`), with zero deleted assertions.

## [0.9.5] - 2027-01-01 — MM4 安全护栏对抗红队补丁（2254 tests）

### Security（13 个补丁闭环 51 个红队 POC，修复后 0 攻破）
- 目标句柄白名单强制校验（`AdaptiveInputDriver` 对 `edit_hwnd` / `target_hwnd` / `target_el.hwnd` 的最终投递窗口逐一校验，封死跨窗口旁路 P0）。
- 审批摘要绑定 `context_hint`（封死同名按钮跨上下文 token 复用 P0）；安全门 `resolved_point` 传递与禁区多匹配全查、密码框 `automation_id` 识别、反注入空白拆字与严格 ROI hex 检查。
- 技能组块回放审批与禁词派生自动作/基线（防篡改宏绕过审批与路径注入）；幂等重试前置探针完整核验与严格 `bool`/`int` 比较；自愈全局连败计数防交替 step_id 绕过。
- `AdaptiveInputDriver` 跨通道 `read_value` 空串交叉核验防误覆盖非空框、禁用/离屏目标过滤与 NaN bbox 异常安全化；`working_memory` 键名归一化递归脱敏（覆盖 camelCase `apiKey` / 连字符 / 点分）及 `restore` 拒收嵌套敏感键。
- 验证：51 个红队 POC 全部转为 `BLOCKED_SAFE`（0 攻破、0 `ERROR_IN_POC`）；601 项基线测试补丁前后全过；全量 **`2254 passed in 66.85s (0:01:06)`**。

## [0.9.4] - 2027-01-01 — MM3 对抗红队安全加固（2254 tests）

### Security（16 个补丁修复 39/41 对抗 POC，P0/P1 攻破清零）
- **P0/P1 修复（8 补丁）**：`vision/template_rebind.py` 结构残差 NRMSE 抗诱饵劫持；`vision/fovea_pack.py` 与 `runtime.py` 保留 `screen_origin` 修正副屏负坐标 1920px 偏移；`tracking/tracker.py`、`tracking/multimon.py` 非有限数值守卫；`telemetry/compressor.py` 快照顺序与严格通过判定；`telemetry/recorder.py` 全结构递归敏感字段脱敏；`telemetry/replay.py` 递归深度与序列类型防护。
- **P2 加固（覆盖 8 个文件）**：`recorder.py` 键名 NFKC + `Cf` 不可见字符剥离防零宽脱敏绕过；`ledger.py` 浮点溢出 `ValueError` 原子校验与归一化均值；`fusion.py` 遮挡非有限坐标 fail-closed；`fovea_pack.py` 0×0 图像纯文本降级；`template_rebind.py` 尺度有限性过滤；`screen_capture.py` 非有限裁剪与空图安全编码；`compressor.py`、`replay.py` 畸形结构与非法时间戳容错。
- **剩余 2 个未硬修 P2 诚实说明**：`v08`（crop 非有限坐标）与 `v12`（atlas 非有限输入）按模块既有契约应与 `from_norm1000` 对齐抛 `ValueError`，但当前两 POC 攻击段未捕获异常（裸调用），直接抛错会产生 `ERROR_IN_POC`；为避免为了凑有限兜底坐标而静默偏移点击落点，本轮不伪造坐标兜底，保留原实现并在报告中如实标注，待后续红队协议明确允许捕获 `ValueError` 后按契约加有限性校验。
- **测试**：新增 `tests/test_mm3_p2_regression.py`（37 个用例全过）；主树全量实测 **`2254 passed in 64.97s (0:01:04)`**（0 failed）；41 个独立 POC 全部实跑通过（P0/P1 攻破均为 0、脚本错误为 0）。

## [0.9.3] - 2027-01-01 — R4.4 工作记忆与情景经验检索（2217 tests）

### Added
- 新增子包 `neurocu.working_memory`（`types.py`、`store.py`、`retrieval.py`）：7±2 容量工作记忆与子目标栈、pinned 保护与淘汰事件、meta 敏感键入库即脱敏、`EpisodicMemory` 确定性 IDF/相似度/成败调制检索与反馈学习、`build_context_packet` 防 token 爆炸上下文包、原子 `snapshot`/`restore` 与 `RLock` 并发安全。
- 新增 57 个专项测试（`tests/working_memory/test_working_memory.py`）并纳入自包含导入测试清单；主树全量实测 **`2217 passed in 60.84s (0:01:00)`**（0 failed）。

## [0.9.2] - 2027-01-01 — R4.3 前额叶停滞监控与周期质检点（2156 tests）

### Added
- 新增子包 `neurocu.stagnation_guard`（`fingerprints.py`、`guard.py`）：动作指纹桶量化、文本仅哈希脱敏、相同动作重复/无进展/周期振荡三信号检测、`warn → switch_strategy → halt_for_review` 分级抑制与恢复计数、`checkpoint`/`restore` 原子快照与 `threading.RLock` 并发安全。
- 新增 48 个专项单元测试（`tests/stagnation_guard/test_stagnation_guard.py`）并纳入 `test_self_contained_imports.py` 自包含清单；主树全量实测 **`2156 passed in 66.09s (0:01:06)`**（0 failed）。

## [0.9.1] - 2027-01-01 — R4.2 实战 Electron 输入通路强化（2105 tests）

### Added
- `UIAProprioceptor.invoke_or_set` 非值写入动作级联：`Invoke` → `SelectionItemPattern.Select()`（新增常量 IID/PatternId 经 Windows SDK IDL 核对）→ `TogglePattern.Toggle()`。
- `AdaptiveInputDriver`：新增 `prefer_wm_char`（跳过 UIA SetValue 避免 React/Vue 受控组件 `input` 事件缺失）、`submit` 与公开 `press_enter` 方法、`verify_timeout_s` 动作后异步反馈轮询窗口参数（默认 0.0 向后兼容）。
- `WM_CHAR` 通道在 `Chrome_RenderWidgetHostHWND` 上打字前自动向目标输入框 `bbox` 中心发送鼠标点击脉冲建立 DOM 焦点（`dom_focus_click` 记录审计），`replace` 模式额外投递 `Ctrl+A` + `Backspace`（`ctrl_a_backspace_sent` 记录审计）。
- 占位符伪信号识别（`_is_placeholder_text`）与 Chromium `WM_GETTEXT` 恒空盲区处理（返回 `None` 未知态而非假空串）。
- 点击降级通道对 `hwnd=0` 的 UIA 子元素自动路由到最大可见 `Chrome_RenderWidgetHostHWND`，按 `target_el.bbox` 屏幕中心换算客户区坐标并发送 `WM_MOUSEMOVE` + 拟人按压间隔。
- 新增 `tests/drivers/test_adaptive_input_electron.py` 专项测试，主树全量 **`2105 passed in 66.41s (0:01:06)`**（0 failed）。


## [0.9.0] — 2027-01-01

First public, open-source release prepared for GitHub publication. All internal development directories, private reference material, local temporary logs and personal machine identifiers were removed from this distribution.

### Release verification
- Full test suite inside the clean release tree: **`2094 passed in 60.81s (0:01:00)`** (command: `python -B -m pytest tests -p no:cacheprovider` with `PYTHONDONTWRITEBYTECODE=1`, exit code 0, 0 failed / 0 errors).
- Source-tree pre-release baseline for the same code scope: `2094 passed in 63.27s` (independent supervisor re-run: `2094 passed in 64.17s`).
- Added `scripts/release_privacy_scan.py` for automated personal-path / identifier / forbidden-directory checks, producing a clean `privacy_scan_report.json` (`all_pass: true`).
- Added Apache-2.0 `LICENSE`, rewritten public `README.md` and three architecture/comparison documents under `docs/`.

### Changed (release hygiene, no behavioral downgrade)
- Default temporary outputs of `ocr`, `browser_cdp`, `bench_v2.run` and `pipeline_demo` now resolve to the operating-system temporary directory (`tempfile.gettempdir()` under a `neurocu` subfolder) instead of a repository-local temporary log folder; callers can still pass `work_dir` / `--out` explicitly.
- Test temporary fixtures are isolated to an OS-level temporary folder (`neurocu_pytest`) outside the repository, preserving all isolation assertions.
- Package metadata cleaned (`version = "0.9.0"`, author `NeuroCU Contributors`, Apache-2.0), and `*.ps1` OCR workers declared as package data.

## [0.9.0-rc4.1] — 2027-01-01 (R4.1: Adaptive Input & Text Guard)

- Main-tree tests: **2094 passed** (`2094 passed in 63.27s`), net **+142** over R4 (`103` text_guard tests + `34` adaptive_input offline tests, both verified via `pytest --collect-only`, plus `5` additional parameterized module/coverage cases in the main tree; zero deleted).
- **`text_guard` merged** (`neurocu.text_guard`, 103 tests): `TextEditGuard.plan` guards non-empty replacement text and requires explicit confirmation before overwriting existing content; wired into `pipeline_demo` stage 3 (`text_precheck_blocked_overwrite=True`) and `AdaptiveInputDriver`.
- **`AdaptiveInputDriver` added** (`neurocu.drivers.adaptive_input`, 34 offline unit tests) with read-only `UIAProprioceptor.read_value` support:
  - Default `allow_real_input=False` DryRun plan mode (`verdict='dry_run'`, `real_input_sent=False`).
  - Fail-closed window-title prefix whitelist (`allowed_title_prefixes`), raising `PermissionError` before any input when mismatched.
  - Three-channel text chain: A `UIA_Value_SetValue` (`old + new` for append) → B `WM_CHAR` with `EM_SETSEL` exact cursor placement (append `(len, len)`, replace `(0, len)`, newline filtering, UTF-16 surrogate pairs for non-BMP characters) → C optional `Win32_Hardware` fallback (disabled by default).
  - Mandatory read-back verification (caller `verify_fn` or UIA value read-back); on total failure returns `verdict='failed'` (`all_channels_failed_verified`) instead of blind success.
  - `click` chain: `UIA_Invoke` → `BM_CLICK` (standard Button class only) → `PostMessage` mouse click with exact `ClientToScreen`/`ScreenToClient` coordinate translation → optional hardware fallback, with optional verification callback.
- **Real Notepad E2E acceptance** (`scripts/verify_adaptive_notepad.py`): 3/3 `pass: true` with exact disk-byte verification:
  1. `mode='append'` appended `【NeuroCU追加成功】` precisely after existing text (`UIA_Value_SetValue`, driver 215.379 ms).
  2. Unconfirmed `mode='replace'` on non-empty content blocked by `text_guard`, disk content unchanged (55.387 ms).
  3. `confirm_overwrite=True` replaced with `确认覆盖全文2027` and persisted exactly (`UIA_Value_SetValue` + UIA native File→Save fallback, 145.611 ms).
  - Script safety hardening: refuses pre-existing windows with the test token, cleanup via `WM_CLOSE` to the test window only, and exact-PID `taskkill` **without `/T`** only when the process belongs to this run and has no other visible windows. (An earlier isolated probe mishap that used `/T` on a launcher PID and closed two pre-existing Notepad processes in the same UWP process group was disclosed and fixed by removing `/T`.)

## [0.9.0-rc4] — 2027-01-01 (R4: Closed-Loop Cognition & Self-Healing)

- Main-tree tests: **1952 passed** (`1952 passed in 63.52s`, 0 failed / 0 errors / 0 skipped), net **+509** over R3 (`recovery` 46 + `skill_distiller` 90 + `idempotent_exec` 70 + `hybrid_router` 48 + `workspace_layout` 133 + `form_filler` 94 = 481, `pipeline_demo` 10, self-contained import parameterization +18).
- Merged six self-contained packages:
  - `recovery`: L1–L5 hierarchical self-healing engine with budget guardrails and human-takeover circuit breaker (50 consecutive failures escalate levels `[1, 1, 2, 3, 4, 4, 5, ...]` and stop automatic retries at attempt 7).
  - `skill_distiller`: parameterized skill macro distillation and replay with slot validation, window-translation re-anchoring, sensitive-macro approval gate and zero-LLM deterministic replay.
  - `idempotent_exec`: pre-probe GUI transaction executor, lost-receipt recovery, checkpoint resume and bounded reverse compensation.
  - `hybrid_router`: three-tier grounding router (`UIA` → coarse `OCR` → foveal enhancement) with lazy OCR worker creation (Tier-1 hits spawn zero PowerShell processes).
  - `workspace_layout`: multi-monitor slot layout planning and audit (pure in-memory plans in demos).
  - `form_filler`: qualifier-aware field mapping and formatted fill planning with zero submit actions.
- Added `pipeline_demo`: six-stage in-memory closed-loop demo (`real_input_sent=False`, `completed=True`).
- Real WinRT OCR + foveal / hybrid routing benchmarks recorded (126 synthetic UI images, 158 queries):
  - Coarse full-screen OCR Top-1 **48.10%** → two-stage foveal Top-1 **73.42%** (+25.32 pp, 40/82 baseline failures rescued, 0 regressions).
  - Hybrid router S1 composite hit **95.57%** (151/158), Tier-1 UIA covered subset mean **0.018 ms** with **0** OCR engine calls, S1 mean latency **52.02 ms** vs **224.90 ms** pure foveal (**4.32x** faster).
- Process hygiene verified: zero residual `powershell.exe`, `chrome.exe` or `msedge.exe` PIDs after full test runs.

## [0.9.0-rc3] — 2027-01-01 (R3: Grounding, OCR Hardening, CDP & Indexing)

- Main-tree tests: **1443 passed** (`1443 passed in 62.12s`, repeat `58.29s`), net **+156** over R2.
- `ocr.map_bbox_to_screen` fixed to `floor(x1,y1)` / `ceil(x2,y2)` outer wrapping so non-zero small boxes never collapse at high DPI (+15 tests).
- `ocr/grounding.py` merged: cross-word bbox union, NFKC/whitespace normalization and strict whole-line matching (`Save` does not match `Save As`) (+27 tests).
- `browser_cdp` merged: stdlib RFC6455 WebSocket, CDP client, DOM locator and three-source grounding fusion, isolated headless browser session enforcing `--remote-debugging-port=0` (refuses port 9222) and cleaning only its own profile processes (+95 tests).
- `TargetResolver` exact-name LRU index: N=10,000 pure exact queries improved from **129.042 ms** to **0.521 ms** per query (**~247.8x** faster, 5.56x on 4-exact + 1-miss mixed group) with identical result lists verified by differential tests (+12 tests).
- Self-contained import tests expanded (+7). Verified zero residual Chrome processes after CDP tests.

## [0.9.0-rc2] — 2027-01-01 (R2: OCR, Simulation, Bench v2 & Red-Team Fixes)

- Main-tree tests: **1287 passed** (`1287 passed in 37.92s`, repeats `42.31s` / `36.20s` / `36.59s`), up from R1 979.
- Added `ocr` (43 offline + 3 live WinRT OCR tests passing, 0 skipped), `sim` (SimWorld v1, 122 tests) and `bench_v2` (24-task 3-arm paired benchmark with Wilson CI and McNemar exact tests, 63 tests, CLI `python -m neurocu.bench_v2.run`).
- Contract patches applied (norm1000 float API, coordinate finiteness/clamping hardening).
- Second-round red teaming: **32 proof-of-concept vulnerabilities** (2 P0, 15 P1, 15 P2) reproduced on the main tree **32/32 pre-fix**, fixed and verified **0/32 post-fix**, with 64 bidirectional tests (`test_redteam_r2_fixes.py`). Notable P0 fixes: critical-action dHash 0 tolerance + exact-pixel SHA-256 ROI binding (`S06`), and keyboard input forbidden-zone checks bound to live `active_focus_rect` rather than decoy targets (`S09`).

## [0.9.0-rc1] — 2027-01-01 (R1: Self-Contained Main Tree)

- Initial integration of independently developed packages into a single self-contained `src/neurocu` tree (no `sys.path` bootstrap hacks, no external delivery directory dependencies; enforced by `test_self_contained_imports.py`).
- Main-tree tests: **979 passed** (`979 passed in 25.15s`, repeat `23.80s`; 0 failed / 0 errors / 0 skipped).
- Modules unified: frozen contracts, ctypes UIA proprioception, GDI vision and foveal packer, `model_io` streaming/parser and heuristic planner, safety approval/forbidden-zone/injection gate, multi-vendor model protocol adapters, dual-brain cognition and fire-time binding, skill chunks/reflexes/saccadic gate, telemetry and tracking, default `DryRunDriver` runtime and `doctor` / `scan` / `dry-demo` CLI.
- First-round red teaming identified 13 failing cases triaged into 11 real code bugs (fixed) and 2 physically impossible `≤1 px` integer-quantization assertions (corrected to the `0.5 * dim / 1000` physical bound).

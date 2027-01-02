<p align="center"><img src="assets/logo_app_512.png" width="120" alt="NeuroCU Logo"></p>

# NeuroCU（神枢）— Biomimetic Computer Use Runtime

> **模仿人类视觉神经与大脑决策机制的 Windows 计算机使用（Computer Use）运行时**
> **A biomimetic multi-pathway Computer Use runtime for Windows — built on human visual neuroscience and brain mechanisms.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20tested%20on%203.13-informational)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-4395%20passed%2C%200%20failed-brightgreen)](CHANGELOG.md)
[![Safety](https://img.shields.io/badge/default%20driver-DryRun%20%28real__input__sent%3Dfalse%29-orange)](README.md#安全与伦理声明)

**一句话定位**：NeuroCU 不把桌面操作简化成“截一张全屏图 → 让大模型猜一个 `(x, y)` → 盲发一次点击”，而是把人类视觉神经与大脑的六大机制——**中央凹视觉与扫视、背侧/腹侧快慢双通路与本体感觉、预测编码与伴随放电、基底神经节技能组块、L1–L5 证据阶梯与前额叶安全抑制、L1–L5 分级自愈恢复**——映射为可运行、可测试、可审计的代码模块。主树 **4395 个单元测试全量通过（0 failed）**。

**English Abstract.** NeuroCU is an original, open-source Computer Use runtime for Windows inspired by human visual neuroscience and brain sensorimotor mechanisms. Instead of relying on blind pixel coordinates from full-screen screenshots at every step, it combines **proprioceptive UI Automation (UIA) and CDP fast pathways** with **on-demand foveal vision and WinRT OCR**, **corollary-discharge suppression of self-induced pixel changes**, **fire-time semantic `TargetRef` re-binding**, **basal-ganglia-style skill chunking for zero-LLM macro replay**, an **L1–L5 evidence ladder with cryptographic approval and forbidden-zone inhibition**, and **bounded L1–L5 self-healing with idempotent transactions**. Default operation is strictly **DryRun** (`real_input_sent=false`). All benchmarks cited here are local measurements or explicitly labeled self-built simulations, **not official OSWorld leaderboard scores**.

---

## 目录

- [六大仿生根儿设计（本项目的灵魂）](#六大仿生根儿设计本项目的灵魂)
- [真实实测数据亮点](#真实实测数据亮点)
- [R4.2 实战进化：Electron 输入通路强化](#r42-实战进化electron--chromium-输入通路强化仿生根儿不变)
- [R4.3 新增：前额叶停滞监控 stagnation_guard](#r43-新增前额叶停滞监控-stagnation_guard动作还在发但任务在原地踏步)
- [R4.4 新增：工作记忆与情景经验检索 working_memory](#r44-新增前额叶工作记忆与海马体情景经验检索-working_memory)
- [对抗红队实战安全加固（MM3）](#对抗红队实战安全加固mm3真实漏洞-poc-攻击--最小补丁闭环)
- [MM4 安全护栏对抗红队](#mm4-安全护栏对抗红队第二轮白名单越权与审批防绕过加固)
- [与 KimiCU 对比（精简）](#与-kimicu-对比精简)
- [与市面主流 Computer Use 方案对比（精简）](#与市面主流-computer-use-方案对比精简)
- [项目来源与协同创作](#项目来源与协同创作)
- [快速上手（Windows / PowerShell）](#快速上手windows--powershell)
- [运行测试与离线基准](#运行测试与离线基准)
- [架构模块速览](#架构模块速览)
- [安全与伦理声明](#安全与伦理声明)
- [已知边界（诚实清单）](#已知边界诚实清单)
- [License](#license)

---

## 六大仿生根儿设计（本项目的灵魂）

> **“不要把根儿改了——模拟人类视觉神经和大脑的特点不能丢，而且要越来越优化。”**
> NeuroCU 的每一个上层优化（OCR、混合路由、技能蒸馏、多通道写入）都必须服从这套仿生骨架，而不是绕开它退化成纯截图坐标循环。

### 1. 中央凹视觉与扫视（Foveal Vision & Saccade）：看不清就凑近放大，暗底就反相

- **人类机制**：人眼只有中央凹是高分辨率的，周边视野提供低清概览并发现值得注意的目标，再通过扫视（saccade）转动视线聚焦；扫视瞬间大脑还会短暂抑制视觉输入，避免运动模糊。
- **代码映射**：
  - `vision/fovea_pack.py`（`FovealPacker`）：给慢脑的视觉包 = 低清全局网格概览 + 最多 3 个原生分辨率 ROI 裁剪 + Top-K（≤40）紧凑 UIA 表，并支持 `FOVEATE` 主动转移注视动作；`vision/saliency.py`、`template_rebind.py` 提供显著性与模板重绑（无 `cv2` 时自动纯 NumPy 回退）。
  - `ocr/` + `hybrid_router/` 的中央凹 OCR 细看：先粗扫整屏，看不清时在候选词框邻域与 4×3 注意网格 ROI 上施加 **2.5x/3x 放大+对比度拉伸、暗底反相（深底白字转白底黑字）、Otsu 二值化**，并执行**严格整行相等裁决**（`Save` 绝不误点 `Save As`）。
- **实测证据**：在 126 张图 / 158 个相似干扰词查询上，纯整屏 OCR Top-1 从 **48.10% → 73.42%**（+25.32pp，救回 40/82 失败，0 新增回退）；暗色模式场景从 41.67% → 83.33%。代价是细看会增加延迟（详见已知边界），所以只在需要时触发。

### 2. 背侧快反射与腹侧慢思考双通路 + 本体感觉（Dorsal / Ventral Pathways & Proprioception）

- **人类机制**：手指不睁眼也知道在哪（本体感觉）；脊髓/小脑式快反射负责“在哪里、怎么动”（背侧快通路），语义理解与陌生判断交给较慢的“是什么”通路（腹侧慢思考）。
- **代码映射**：
  - `proprio/`（`UIAProprioceptor`）：纯 ctypes UIA COM **只读**扫描，直接拿到控件精确矩形、名称、AutomationId、类型与可用状态，**零模型 token**；Per-Monitor V2 物理像素对齐；`TargetResolver` 内置 8 槽 LRU 精确名称索引（N=10,000 时纯精确查询 **129.042ms → 0.521ms，约 247.8 倍加速**，模糊 miss 仍回退全量扫描以保证结果完全一致）。
  - `browser_cdp/`：为浏览器提供 DOM / CDP 结构化快速通道与三源定位融合（强制 `--remote-debugging-port=0` 随机端口，拒绝 9222，只清理自己 profile 的进程）。
  - `cognition/router.py`（`DualBrainRouter`）与 `cognition/binder.py`（`FireTimeBinder`）：明确唯一的指令走 `local_reflex` 本地快反射（估算 0 LLM token）；**含否定、条件或危险后缀的部分匹配绝不走快反射**，强制升级慢脑。所有 `TargetRef` 在发射前一刻按实时快照重绑（丢失、禁用、遮挡或歧义时返回 `point=None` 拒绝动作，绝不猜着点）。
  - `hybrid_router/`：三级混合路由 **Tier1 UIA → Tier2 粗 OCR（带像素墨迹带校验防假框）→ Tier3 中央凹细看**；OCR worker 懒加载，Tier1 命中时连 PowerShell 都不拉起。
- **实测证据**：三级路由在 S1 场景（典型桌面软件）综合命中 **95.57%**，Tier1 UIA 覆盖子集平均 **0.018 ms** 且 **OCR 调用为 0**，整体平均延迟 **52.02 ms vs 纯中央凹 224.90 ms（快 4.32 倍）**。

### 3. 预测编码与伴随放电（Predictive Coding & Corollary Discharge / Exafference）

- **人类机制**：大脑发出运动指令时会同步发出“传出副本”（efference copy / corollary discharge），告诉感觉皮层“接下来这部分变化是我自己造成的，别当成外界干扰”；同时对动作结果做预测编码，只把预测误差上报给高层。
- **代码映射**：
  - `chunks_reflex/saccade.py`（`SaccadicGate`）：动作前登记 `MotorEvent` 预期特征签名，动作后短暂抑制**预期区域内**的自致像素变化，**区域外的外部变化照常放行**；连续外部打断超过阈值（默认 3 次）触发注意熔断让慢脑完成本轮推理（发射前仍重查本体感觉），但巨型覆盖弹窗（面积 ≥50,000 px²）可越过熔断优先处理安全。
  - `chunks_reflex/predictor.py`（`PredictiveVerifier`）：核对预测后效（`text_present`、`text_gone`、`target_value`、应变化区域 `change_bboxes`、防篡改稳定区域 `stable_bboxes`），动作不达标才生成预测误差反馈给上层。
- **实测证据**：SimWorld v1 消融中，关闭打断熔断虽仍完成 8/8 场景，但广告闪烁导致平均步数从 **5.75 上升到 6.38**（即抑制自致/无关闪烁减少了无效动作步）。

### 4. 基底神经节技能组块（Basal Ganglia Skill Chunks）：熟练之后零 LLM 回放

- **人类机制**：重复练习后，原本需要意识一步步控制的复杂动作被基底神经节压缩成自动组块（肌肉记忆），只做参数化调整即可复用。
- **代码映射**：
  - `chunks_reflex/chunks.py`（`SkillChunkLibrary`）：**只收 L4/L5 验证通过的轨迹**，规范化 JSON SHA-256 去重 + HMAC-SHA-256 完整性标签，篡改技能库文件会触发隔离。
  - `telemetry/compressor.py`（`TrajectoryToSkillCompressor`）与 `skill_distiller/`：把裸像素坐标升级为按 `automation_id` 或唯一 `name`+父链提示的语义 `TargetRef`，抽取参数槽位（金额、单号等），回放时逐步发射时刻重绑并剥离过期 `x/y`；支持窗口平移重定位与敏感宏显式审批门禁，连续 3 次失败吊销技能。
- **实测证据**：`pipeline_demo` 中技能第二次回放换了金额（`6600.50`）且窗口偏移 `[260, 140]` 像素，仍完整完成全部步骤，**`llm_calls_used = 0`**。

### 5. L1–L5 证据阶梯与前额叶安全抑制（Evidence Ladder & Prefrontal Inhibition）

- **人类机制**：“手已经伸出去了”不等于“事情办成了”；前额叶对高风险冲动做抑制控制，直到确认安全与授权才放行。
- **代码映射**：
  - `EvidenceLevel`（`contracts.py`）：L0 无证据 → L1 已派发 → L2 系统 ACK → L3 像素变化 → L4 局部后置条件满足 → **L5 独立业务证明**（如磁盘文件哈希）。输入清洗层会剥离模型自报的 `business_verified` / `evidence_level` 标签，L5 必须由独立验证回调给出；默认防“自报 L5”。
  - `safety/`：`ApprovalLedger` 使用 HMAC-SHA-256 令牌，绑定动作摘要、目标点、ROI dHash（critical 动作汉明距离 0 容差）与精确像素 SHA-256、TTL 与 nonce，锁原子核销防重放（20 线程抢同一令牌只有 1 个成功）；`ForbiddenZoneGuard` 对拖拽线段做 Liang-Barsky 相交检测，键盘 `type_text`/`press_key` 始终绑定实时 `active_focus_rect`（诱饵安全 target 无法绕过焦点禁区）；提示注入盾剥离零宽字符、归一化 NFKC 并把界面文本标记为不可信数据。
  - `text_guard/` 与 `drivers/adaptive_input.py`：`TextEditGuard` 对非空文本 `replace` 在未显式 `confirm_overwrite=True` 时一律返回 `blocked_by_guard`；`AdaptiveInputDriver` 默认 DryRun、窗口标题前缀白名单 fail-closed、多通道写后强制读回验证，绝不盲报成功（本机 UIA 设值实测 **53.8 ms**）。

### 6. L1–L5 分级自愈恢复与幂等事务（Bounded Self-Healing & Idempotent Execution）

- **人类机制**：动作受阻时先本能微调（重新看一眼、凑近一点），再清掉干扰，仍不行才重新思考；彻底失败或遇到危险时停止自动尝试、交还意识控制，绝不原地抽搐。
- **代码映射**：
  - `recovery/`（`RecoveryEngine`）：自愈级别（注意：这里的恢复级别 R-L1..L5 与上面的证据级别同名不同义，代码中分开使用）：
    - **R-L1** 本地轻纠偏（等待、重观察、焦点轻点、重绑，零模型调用）；
    - **R-L2** 安全弹窗清理（只允许 Esc / Cancel / Close，**绝不自动点 OK / Yes / Delete**）；
    - **R-L3** 深度重绑与感知升级（刷新 UIA、OCR、模板重定位，高风险只做重绑）；
    - **R-L4** 有界慢脑重规划（最多 2 次模型调用）与仅针对可逆非敏感编辑的 `Ctrl+Z` 回滚；
    - **R-L5** 熔断转人工（`request_human=True`，禁区拦截、审批拒绝、密码/敏感输入失败或预算耗尽时立即直达）。
    - 预算护栏：4 次本地 / 2 次重规划 / 12 次全局失败预算，300→2400 ms 退避，成功即重置计数。**实测 50 连败级别序列 `[1, 1, 2, 3, 4, 4, 5, ...]`，第 7 次即转人工，后 43 次保持 L5 零自动重试**。
  - `idempotent_exec/`：每步带前置状态探针，执行前和超时重试前先探目标状态是否已达成（已达成则跳过）；丢回执时复探确认而不是盲目重发（实测物理文本输入仅 1 次、提交仅 1 次）；checkpoint 断点续跑与可逆步骤逆序补偿，不可逆步骤失败标记 `partial_manual_review=True` 交人复核。

### 7. 半透明可视化工作叠层与认知桥接（Human-Visible HUD Overlay & Non-Intrusive Bridge）

- **工作时让用户看得见、绝不抢操作**：半透明胶囊内嵌品牌 Logo 与进度条，中心留空的视网膜聚焦环标出当前关注位置；鼠标点击直接穿透、不抢键盘焦点，所有真实窗口操作在专用 UI 消息泵线程同线程完成。
- `hud_overlay.py` / `hud_logo.py`（v0.9.43 新增）：「神枢·视网膜光环」半透明可视化工作叠层与神经虹膜品牌 Logo。Win32 原生分层窗口 `WS_EX_TRANSPARENT` 鼠标真穿透、`WS_EX_NOACTIVATE` 不抢键盘焦点，`UpdateLayeredWindow` 呈现 32bpp 预乘 BGRA；胶囊内嵌半透明 Logo 与进度条、聚焦环中心留空透出下方内容；所有窗口创建、消息泵、绘制与销毁集中在专用 UI 线程完成，调用方即使不泵 Windows 消息也不会触发 DWM 未响应幽灵窗或跨线程死锁，`stop()` 带超时上限并配 `atexit` 退出兜底清理；非 Windows / dry_run 自动内存降级。
- `hud_bridge.py`：把 `HudOverlay` 非侵入接入认知执行管线的桥接层。提供 `HudBridge`（上下文管理器，内部自建叠层负责启停销毁、外部注入叠层只更新不接管生命周期）、`wrap_planner_with_hud` 与 `wrap_executor_with_hud`（原样透传 planner/executor 返回值与异常，叠层异常内部兜底并记入 `last_hud_error`）；默认开启隐私脱敏（不上屏原始输入文本与长目标串），按动作类型显示中文阶段标签、合法坐标聚焦与点击确认光环、安全抑制与停机复核状态，支持 `enabled=False` 完全旁路。

---

## 真实实测数据亮点

- **[可复现离线仿真基准实测报告（50 轮 3600 episodes，含 3 张图表与 McNemar 精确检验）](docs/BENCHMARK_REPORT.md)**：固定种子 `20270101` 大样本复跑，语义引用重绑（`oracle_semantic`）1200/1200 通过，缓存首轮索引（`cached_index_ref`）600/1200（50.00%），盲旧像素坐标（`stale_pixel_blind`）100/1200（8.33%）；索引漂移子集 S09–S14 上三臂分别为 300/300、0/300、0/300。属自建确定性仿真协议结果（非 OSWorld 榜单分数），可用 `scripts/run_bench_experiment.py` 一键复现（仿真统计本身不依赖 matplotlib；绘制 PNG 图表需先 `pip install matplotlib` 或 `pip install -e ".[bench]"`，默认输出到 `./bench_output`，可用 `--out` 指定其他目录）。

> 所有数字均来自 2027-01-01 本机实测或主树离线基准报告；不同测试条件已在表中注明，**绝不把自建仿真分当官方榜单分**。

| 指标 | 实测结果 | 条件与口径说明 |
|---|---|---|
| **全量单元/集成测试** | **4395 passed，0 failed，0 errors**（v0.9.44 合入 hud_bridge 非侵入叠层桥接后全量实测复跑） | `python -B -m pytest tests -p no:cacheprovider` |
| **WinUI 记事本 UIA 设值** | NeuroCU `invoke_control(use_value=True)` **53.8 ms** vs KimiCU `set_value` **240 ms**（约快 **4.5 倍**） | 2027-01-01 同机实测；NeuroCU 为本地直接调用，KimiCU 含 MCP 工具链路开销，非官方基准 |
| **文本追加正确性** | 原值 + 追加文本**精确落盘一致**（磁盘字节比对通过） | 对比 KimiCU 追加变前缀（`'_KimiTyped_456KimiCU_SetValue_123'`）的实测问题；详见对比文档 |
| **真实记事本安全三件套** | **3/3 pass**（精确末尾追加、未确认覆盖被拦截且原文不变、确认覆盖后磁盘精确一致） | `scripts/verify_adaptive_notepad.py` 真实独立记事本实例验收，自动安全清理本测试窗口 |
| **中央凹 OCR Top-1 命中率** | **48.10% → 73.42%**（+25.32 个百分点，救回 40/82，**0 回退**） | WinRT `zh-Hans-CN`，126 张合成 UI 图 / 158 个相似干扰词 query，零 GT 输入识别器 |
| **三级混合路由 S1** | 综合命中 **95.57%**；Tier1 UIA **0.018 ms**、**0 次 OCR 调用**；整体平均 **52.02 ms** vs 纯中央凹 224.90 ms（**4.32x** 提速） | 158 个 query，UIA 暴露率 79.8% 场景；各场景独立 LRU 缓存、不共享预热 |
| **OCR 缓存与热态延迟** | 缓存命中均值 **0.0166 ms**（p50 0.0163 ms）；简单热态图识别均值 **27.51 ms** | 50 次缓存命中重复查询 / 3 张热态图本机实测；PowerShell worker 冷启动约 1004.84 ms（一次性） |
| **UIA 精确名称索引加速** | **129.042 ms → 0.521 ms**（N=10,000，约 **247.8x**）；4 精确+1 miss 混合组 **5.56x** | 同进程 A/B 对拍，结果列表与暴力扫描 100% 一致（12 项差分测试） |
| **技能宏零模型回放** | **`llm_calls_used = 0`**（换金额参数 + 窗口平移后仍 3/3 步完成） | `python -m neurocu.pipeline_demo` 第 5 阶段实测（默认纯内存、零真实输入） |
| **幂等事务防重** | 丢回执场景物理文本输入 **1 次**、提交 **1 次**；`text_guard` 防覆盖拦截生效 | `idempotent_exec`（70 项测试）与 `pipeline_demo` 第 3 阶段实测 |
| **Bench v2 抗布局漂移（自建仿真）** | 语义重绑 Oracle **100.0%** vs 缓存首轮索引 **50.0%**（漂移子集 **0%**） vs 盲旧像素 **8.3%** | 24 题 × 25 种子 = 每臂 600 episodes；McNemar 漂移子集 `p=1.401e-45`；**自建仿真协议，非 OSWorld 官方分** |

---

## R4.2 实战进化：Electron / Chromium 输入通路强化（仿生根儿不变）

R4.2 来自在真实 Electron 办公客户端上用 NeuroCU 自身驱动多会话派活的实战复盘（全量测试由 2094 增至 **2105 passed**）：

- **UIA 动作模式级联（背侧本体快反射通路）**：`invoke_or_set` 支持 `Invoke` → `SelectionItemPattern.Select()` → `TogglePattern.Toggle()` 级联，侧边栏 TabItem 等仅暴露 SelectionItem 的控件无需坐标即可激活；
- **DOM 焦点先行（外周神经支配精确到靶肌肉）**：Chromium 的 `WM_CHAR` 只进入当前 DOM 焦点元素，仅 `SetFocus(HWND)` 不够。`AdaptiveInputDriver` 在 `WM_CHAR` 通道前自动向输入框 `bbox` 中心发送鼠标点击脉冲建立 DOM 焦点，并对 `replace` 模式补发 `Ctrl+A` + `Backspace` 键盘序列（原生 `EM_SETSEL` 对 Electron 无效）；
- **框架状态同步与 `prefer_wm_char`（动作回执 ≠ 中枢状态更新）**：实战证实 UIA `ValuePattern.SetValue` 修改了 DOM 文本却不触发 React/Vue 的 `input`/`change` 事件，导致界面看似有字、发送按钮状态却未更新。新增 `set_text(..., prefer_wm_char=True)` 对受控聊天输入框优先走真实键盘事件通道原生触发框架状态更新；
- **占位符伪信号与读值盲区防护**：自动识别 Chromium 把 `\ufeff` 占位提示语经 UIA Value 暴露的伪信号，并拒绝把 `WM_GETTEXT` 在 Chromium 上的恒空返回误判为「输入框为空」；
- **异步反馈潜伏期窗口 `verify_timeout_s`**：支持在指定时间窗口内轮询动作后置条件，给前端异步渲染留出反馈时间，防止过早降级造成二次点击（默认 `0.0` 保持向后兼容）；并新增白名单保护的 `press_enter` 与 `submit` 参数。

## R4.3 新增：前额叶停滞监控 `stagnation_guard`（动作还在发，但任务在原地踏步？）

借鉴多智能体防死循环经验并融入仿生根儿（前额叶对自动化习惯的监控与熔断）：

- **解决什么盲区**：`recovery` 负责「单次动作失败（ok=False）后如何自愈与连败熔断」；但真实 Agent 最常见的卡死是 **`ok=True` 却毫无进展**——反复点击同一个按钮页面不跳转、或陷入 A→B→A→B 状态振荡。
- **三类确定性信号**（纯标准库、零外部模型调用）：
  - `state_oscillation`：检测最近状态摘要序列中周期 `2..oscillation_max_period`（默认 2–3）且重复满 2 个周期的振荡环，排除正常「上一步→下一步」单次往返与纯静态 `AAAA` 误判；
  - `repeated_identical_state`：滑动窗口内相同「动作指纹 + 状态摘要」累计达阈值（坐标按 8px 桶量化容忍 ±3~4px 手抖）；
  - `state_digest_unchanged`：连续状态摘要保持不变的步数超阈值。
- **防误报与隐私脱敏**：`state_digest=None`（感受器缺失）时不做 `None == None` 误判，仅按动作重复给低置信度 `warn` 并置 `state_digest_missing=True`；内部窗口、`evidence` 与 `checkpoint()` **只存 SHA-256 哈希与长度，绝不保存明文输入文本**。
- **分级抑制与质检点**：`warn → switch_strategy → halt_for_review` 阶梯升级；需连续 `recovery_progress_steps` 步真实状态推进才恢复 `ok`；`checkpoint()` / `restore()` 支持原子快照恢复，内置 `RLock` 线程安全。

## R4.4 新增：前额叶工作记忆与海马体情景经验检索 `working_memory`

大脑做复杂任务不靠“每一步从零想起”，而是有容量受限的工作记忆和能联想过去经验的海马体。`neurocu.working_memory` 把这一机制补齐进仿生骨架：

- **容量受限的前额叶工作记忆（默认 7±2）**：`WorkingMemory` 维护子目标栈（嵌套深度默认 ≤5）与最近动作-观察窗口，`pinned=True` 关键事实受保护最后才淘汰（全 pinned 满员按内部单调序号 LRU 并记录 `EvictionEvent`）；排序与淘汰只依赖内部逻辑序号 `seq`，时钟回拨或非单调时间戳绝不扰乱状态。
- **入库即脱敏**：meta 中键名含 `password/token/api_key/secret`（可配置）的键值在写入瞬间即丢弃，存储、`snapshot()` 与上下文包全链路无明文敏感信息。
- **海马体式情景经验检索**：`EpisodicMemory.retrieve(...)` 用确定性公式融合 IDF 加权标签覆盖、UI 特征匹配与目标文本重合，乘以成败经验调制（`sat(n)=n/(n+2)` 饱和函数：成功经验若被反复验证失败会沉底，失败避坑经验若被复用验证有效则回升）与轻微时间衰减；同分按 id 字典序稳定排序，5 次调用 100% 一致。`record_feedback` 支持用后反馈闭环。
- **给慢脑吃的极简上下文包**：`build_context_packet(...)` 输出子目标路径、最近 N 步动作摘要（每条强制截断 ≤120 字）与 top-K 相关经验（含 `caution` 避坑标志与 `score`），纯离线拼装零模型调用。
- **原子快照恢复**：`snapshot()` / `restore()` 先完整白名单与类型校验再整体替换引用，坏数据抛 `ValueError` 且原状态零污染；全接口 `RLock` 线程安全。
- **定位边界（与主树既有模块正交互补）**：`cognition` 决定现在做什么、`chunks_reflex` 提供熟练技能怎么做、`recovery` 决定失败后怎么救、`stagnation_guard` 判断是否卡住，而 `working_memory` 回答「我现在记着什么 + 以前类似情境发生过什么」。新增 57 个专项测试，全量达 **2217 passed**。

## R4.5 新增：仿生人脑闭环编排器 `cognitive_loop` + 标准 `examples/` 与可视化回放页

在已有工作记忆、停滞监督、安全闸与执行驱动之上，`src/neurocu/cognitive_loop/` 提供把各脑区串成完整认知回路的编排器：

- **感知与联想 → 规划 → 先审后行安全抑制 → 执行 → 反馈学习**：核心类 `CognitiveOrchestrator` 注入 `WorkingMemory`、`EpisodicMemory`、`StagnationGuard` 与外部 `planner` / `executor` callable（框架本身零真实键鼠、零模型调用），每步 `build_context_packet` 汇总脱敏工作记忆与 `caution` 避坑经验供 planner 决策；
- **安全门顺序与拦截零执行**：严格按 ① 动作白名单 → ② 目标禁区词 → ③ 高风险动作审批（默认 fail-closed：无 `approval_checker`、无 token 或 checker 返回非 `True` 一律 `needs_approval`）→ ④ 停滞指纹抑制，任何被拦截动作都不会调用 `executor`；
- **停滞计数防翻倍**：`StagnationGuard.observe` 仅在动作真实执行后调用一次并缓存 verdict 供下轮门控，同指纹重复提议走无状态比对直接抑制；
- **一键默认安全构造**：`CognitiveOrchestrator.create_default()` 提供开箱即用的默认安全编排实例（默认内置 `CognitiveDryRunExecutor`，不发送真实键鼠；所有协作者仍可显式覆盖），原 `__init__` 签名完全不变。
- **硬步数预算与熔断**：`max_steps` 到顶必停，`halt_for_review` 立即熔断停机（`status="halted_for_review"`），planner 返回空或异常安全终止；`threading.RLock` 保护内部状态且外部回调在锁外调用；所有审计字段与 `summary_dict()` 经 `sanitize_meta` 脱敏。

仓库同时新增标准可运行示例目录 `examples/`（仅使用包核心依赖 `numpy`/`Pillow` 与标准库，仓库根目录直接 `python examples/<脚本>` 即可运行，无需安装本包即可自动定位 `src/`）：

- `01_quickstart_dryrun.py`：最小快速上手（`SecurityGate` + `DryRunDriver` + `PredictiveVerifier` 动作预测与后置条件验证）；
- `02_fovea_saccade_vision.py`：中央凹视觉、扫视门控与滚动再传入（reafference）重映射；
- `03_working_memory_episodic.py`：工作记忆 7±2 槽位与情景经验检索避坑、成败反馈；
- `04_stagnation_and_safety.py`：停滞监督换策略与禁区/审批安全闸拦截；
- `05_skill_recovery_loop.py`：技能组块回放与分级自愈恢复；
- `06_hud_cognitive_loop.py`：半透明工作叠层接入认知回路（`hud_bridge` 默认 dry_run 零弹窗对照演示，加 `--live` 在 Windows 上开启真窗叠层并自检零残留销毁）；
- 每个脚本末尾输出 `RESULT_JSON: {...}`（含 `passed` 与多步 `trace`），运行 `python examples/build_showcase_html.py` 会真实运行上述 5 个示例并生成单文件零外链离线网页 `examples/showcase.html`（想保留工作区干净不改动已跟踪文件，可加 `--out` 指定输出路径，例如 `python examples/build_showcase_html.py --out "$env:TEMP\neurocu_showcase.html"`），用浏览器直接打开即可按播放/步进回放六仿生根儿的轨迹、放行/拦截状态与真实返回 JSON。

---

## 对抗红队实战安全加固（MM3）：真实漏洞 POC 攻击 → 最小补丁闭环

NeuroCU 不靠“自己说安全”，而是让独立红队智能体编写 **41 个动态对抗 POC**（附正常输入对照组）真刀真枪打自己，再由工程团队与另一个独立编码智能体交叉修复与复现验证：

- **战果数据**：修复前 **25 个 POC 攻破（P0=2、P1=9、P2=14）**；本轮安全补丁合入后，在**完整 41 个未改动 POC 脚本**下实测：**P0 攻破 = 0、P1 攻破 = 0、脚本错误 = 0**，仅余 2 个因 POC 不捕获契约异常而保留的 P2（`v08`/`v12`，详见 `CHANGELOG.md`），总计 **39/41 防住**；主树全量测试达 **2538 passed（0 failed）**，新增 37 个 P2 回归测试。
- **被真红队抓到并修掉的高危隐患（诚实披露）**：
  - **P0 副屏负坐标偏移险致误点「删除」**：多显示器负坐标原点 `BBox` 在中央凹裁切映射中被丢失，副屏目标坐标被错算到主屏（实测偏移 1920px 并命中主屏「删除」按钮区域）。补丁完整传递 `screen_origin` 后偏移为 **0.00px**。
  - **P0 相邻同名风格诱饵劫持模板重绑定**：「保存」按钮消失而相邻存在「删除」时，纯灰度 NCC 匹配得分 0.893 会把点击引导到「删除」；新增结构残差 NRMSE 过滤后返回 `lost` 拒绝盲动。
  - **P1 敏感输入明文落盘绕过与零宽字符脱敏绕过**：遥测记录器原先只识别一种消息结构的敏感字段（修复为递归遍历 dict/list 全结构脱敏）；进一步加固键名匹配——先经 NFKC 规范化并剔除 `Cf` 类不可见格式字符（`U+200B`、`U+FEFF` 等）再匹配敏感词，防 `pass\u200bword` 绕过。
  - 同步加固非有限数值（NaN/Inf）在多目标跟踪、多屏计算、OCR/中央凹裁剪与模板尺度中的 fail-closed 处理，以及时间账本浮点溢出原子保护、事件回放畸形结构容错。

## MM4 安全护栏对抗红队（第二轮）：白名单越权与审批防绕过加固

继 MM3 视觉/遥测红队后，第二轮红队专门攻击 NeuroCU 的**前额叶安全护栏与执行核心**（审批、白名单、禁区守卫、幂等、宏回放、自愈熔断与工作记忆），产出 **51 个带正常对照组的动态 POC**：

- **攻击战果**：修复前 **23 个攻破（P0=5、P1=12、P2=6）**；本轮 13 个安全补丁合入后实测 **51/51 全部防住（0 攻破、0 脚本错误）**，全量单元测试 **2538 passed（0 failed）**，原有 601 项相关基线测试补丁前后全部保持 0 失败。
- **被抓获并修死的关键护栏漏洞（如实公开）**：
  - **白名单目标句柄旁路（P0）**：此前 `set_text` / `click` / `press_enter` 只校验主窗口 `main_hwnd` 的标题白名单，若调用方显式传入指向非白名单敏感窗口的 `edit_hwnd` / `target_hwnd` / `target_el.hwnd`，键鼠消息会被发往目标句柄。补丁在底层消息投递前对每个最终目标 HWND 逐一校验标题白名单（失败关闭）。
  - **审批令牌跨同名孪生按钮复用（P0）**：审批摘要未纳入父链上下文（`context_hint`），攻击者可用同名按钮 token 在危险父容器中复用；现已把归一化上下文摘要纳入令牌绑定。
  - **宏审批标志与禁词被篡改绕过（P1）**：回放器直接信任反序列化宏对象自带的 `requires_approval` / `forbidden_terms`；改为由回放引擎根据动作类型推导审批要求并与不可删的基线禁区词合并，恶意篡改宏字段无效。
  - **`read_value` 空串假阴性覆盖保护（P1）**：跨通道二次读值核验，避免单一读值接口异常返回 `""` 时把非空真实文本框误判为空框而未经确认覆盖。
  - 同步加固：禁用/离屏输入框过滤、非有限点击 bbox 拦截、禁区多匹配全量遍历与密码框 automation_id 覆盖、反注入盾空白拆字归一化、ROI 哈希严格 hex 校验、幂等重试前置探针全量复核与严格类型比较、宏越界与交替成败绕过全局连败熔断修复、工作记忆 camelCase/嵌套敏感键递归脱敏与恢复拒收。

## R4.6 新增：`win_adapters` Windows 常用应用「语义意图 → 安全动作计划」适配器

`src/neurocu/win_adapters/` 把常见 Windows 软件的结构化操作意图编译成**可审计、JSON 可序列化的动作计划 `PlanBundle`**——它只生成计划与定位提示，本身绝不启动程序、绝不注入真实键鼠：

- **内置三类适配器**：`NotepadAdapter`（新建文档、正文输入、查找、另存为——遇覆盖风险只给警告，绝不自动生成点击确认覆盖按钮的步骤）、`CalculatorAdapter`（四则算术 `safe_eval_arithmetic` 基于 **AST 节点白名单**校验与本地求值，拒绝函数调用、属性访问与乘方注入，附带 `expected_result` 供执行后回读比对）、`ExplorerAdapter`（安全路径跳转、新建文件夹——拒绝 `javascript:`/`shell:` 等危险协议前缀，不内置删除/格式化意图）；
- **fail-closed 意图白名单**：任何不在支持白名单内或含破坏性的意图一律返回 `forbidden_blocked=True` 且 `steps=[]`；
- **UIA 元素解析**：传入主树 `proprio` 风格元素列表（或 dict/dataclass 模拟元素，兼容主树 `BBox`），`resolve_role_point` 按候选规则优先级与最小叶子面积确定目标控件中心坐标（找不到给确定性 fallback 并写 `warnings`）；
- **审计脱敏与确定性**：`PlanBundle.to_dict()` 供执行器使用，`redacted_dict()` 将文本字段替换为 `<text len=N>` 长度占位，即使输入含密码/口令也不在导出审计中泄露；同输入多次生成 JSON 字节完全一致。统一入口：`from neurocu.win_adapters import build_app_plan`。

---

## MM5 第三轮安全红队：补丁二次反打与新边界（14 个攻破 → 51/51 全拦截）

本轮由 MiniMax 红队在离线沙箱中对「R4 补丁二次反打变体」与「路由/解析/OCR/CDP 新边界」发起 **51 个独立 POC** 攻击，再由监工在发布代码副本上独立复现验证：

| 指标 | 未打补丁（v0.9.19 发布代码副本实测） | 应用本轮 6 个补丁后（实测） |
|---|---:|---:|
| POC 总数 | 51 | 51 |
| 成功攻破 `VULNERABLE_REPRODUCED` | **14**（P0 2 / P1 5 / P2 7） | **0** |
| 安全拦截 `BLOCKED_SAFE` | 37 | **51** |
| 测试自身异常 `ERROR_IN_POC` | 0 | **0** |

六个补丁（修改 7 个源码文件，严格应用器 0 fuzz 应用）。自 v0.9.26 起，这 14 个漏洞场景已全部固化为永久回归测试 `tests/test_mm5_security_regression.py`（23 个测试函数，P0 句柄 TOCTOU 用 spy 断言外部句柄零 dispatch，全部离线 mock <1s 跑完）防再次复发：

1. **`drivers/adaptive_input.py`**：修复 hwnd 白名单 TOCTOU 二次反打（P0：守卫通过后同一可变 `target_el.hwnd` 属性翻转导致写入/点击非白名单窗口）——守卫通过后锁定不可变目标句柄快照并贯穿 UIA/Win32 调用，非整数/非有限 hwnd（NaN/Inf）统一拒绝为 `PermissionError`。
2. **`working_memory/types.py`**：敏感键名识别先做 Unicode **NFKC 归一**，堵住全角伪装键（`ｐａｓｓｗｏｒｄ`、`ＴＯＫＥＮ`、`ａｐｉ＿ｋｅｙ`）绕过工作记忆脱敏导致明文落盘。
3. **`idempotent_exec/engine.py`**：探针与后置条件改为**递归严格类型相等**（嵌套 dict/list 内 `True` 与 `1` 不再互判相等），堵住幂等探针把未真正生效的写入误判为已完成而跳过执行。
4. **`proprio/resolver.py`**：`TargetResolver` 的 `_by_index` 拒绝布尔与分数强转索引（`True`/`1.5` 不再误命中第 1 个按钮），`_by_bbox` 拒绝零宽/负宽退化框并规范错误抛出。
5. **`hybrid_router/router.py`**：Tier1 UIA 畸形非有限 bbox、Tier3 畸形图像输入与 `Inf` 渲染缩放增加有限性/有效性防护，异常按契约安全降级或拒绝而非未捕获崩溃或塌缩 `(0,0)` 假命中。
6. **`ocr/grounding.py`、`ocr/types_def.py`**：修复显式 `scale=1.0` 被误判为未传而回落 `ocr_result.scale`（导致点击坐标整体缩半）的覆盖逻辑，并拒绝 `NaN`/`Inf` 缩放系数产生退化 `BBox(0,0,0,0)`。

---

## 大众通用大模型 CU 与游戏感知全链路（v0.9.14–v0.9.22 新增模块协同）

下面这条链路全部由本仓库内的纯函数/纯离线模块组成，**每一环都可脱离真实桌面在内存中测试与 DryRun**：

```text
[UIA / OCR / 模板 / VLM 各自给出的候选框]
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│ 视觉与多源感知层（纯本地计算）                                │
│  fovea_frame（缩略/兴趣裁剪/全局平移估计）                    │
│  roi_tracker（自运动先验锁定目标 · ZNCC 抗光照 · 防漂移）      │
│  synth_arena.perceive_ego_compensated（伴随放电：扣掉镜头滚动）│
└─────────────────────────────────────────────────────────────┘
        │ 变化区域 / 兴趣点
        ▼
scene_digest 屏幕语义压缩（变化优先 · 硬字符预算 · 密码/PII 脱敏 · norm1000 坐标）
        │ 紧凑摘要喂给视觉大模型
        ▼
vlm_gateway 隐私硬闸壳（默认仅 127.0.0.1/localhost/[::1] · 云端须 allow_cloud+https · 内存直编 PNG）
        │ 解析模型 JSON 输出 → 9 类白名单动作 → 坐标映射回原分辨率
        ▼
intent_skills 高层技能编译（时间游标拼接多步动作 · 防超速间隔 · 事件数/总时长预算闸）
        │ 生成 InputEvent 序列
        ▼
universal_input_plan.validate_schedule（防卡键按下/松开配对 + 时间单调全局终检）
        │ 默认只产 DryRun 计划；执行器由调用方注入
        ▼
closed_loop_core.execute_and_verify（安全闸先行 0 回调 → 沙箱执行 → 反馈归因：
    confirmed[local_ui_change / ego_viewport_shift] / not_executed / unexpected_region）
```

### 可运行的端到端 DryRun 小示例（零真实键鼠）

```python
from neurocu.scene_digest import summarize_scene
from neurocu.intent_skills import compile_skill
from neurocu.closed_loop_core import execute_and_verify

# 1) 感知压缩：把变化区域附近的控件优先压缩成预算内文本（密码框 value 绝不出现）
els = [{"name": "确认保存", "control_type": "ButtonControl", "bbox": (100, 80, 90, 32)}]
digest = summarize_scene(els, change_boxes=[(100, 80, 90, 32)], budget_chars=300)
assert len(digest["digest_text"]) <= 300 and "确认保存" in digest["digest_text"]

# 2) 高层技能编译：多步点击游标拼接，通过全局防卡键配对校验
skill = compile_skill({"kind": "click_points", "points": [(120, 90), (220, 90)]})
assert skill["validation"]["ok"] is True and skill["real_input_sent"] is False

# 3) 闭环归因安全闸：非法动作在观察与执行前直接拦截，回调调用次数严格为 0
calls = {"obs": 0, "act": 0}
def observe():
    calls["obs"] += 1
    raise AssertionError("不应被调用")
def actuate(events):
    calls["act"] += 1

blocked = execute_and_verify({"type": "shell", "cmd": "echo hi"}, observe_fn=observe, actuate_fn=actuate)
assert blocked["status"] == "blocked_invalid_plan" and calls == {"obs": 0, "act": 0}
```

### 合成游戏感知对照基准实测摘要（`--quick` 预览）

运行 `python -B -m neurocu.arena_benchmark --seed 7 --quick`（在任意分辨率/无桌面环境下均可离线运行）可复现同组对照数字（纯镜头平移与目标速度设定来自固定 seed 合成靶场）：

| 对照项 | 朴素基线 | NeuroCU 方法 |
|---|---:|---:|
| 按钮间隙诱饵误触率 | 1.0（强制最近吸附永不拒识） | **0.0**（精确几何拒识） |
| 纯镜头平移平均 `changed_ratio`（假变化比例） | 0.5829 | **0.0**（自运动补偿后） |
| 镜头滚动下运动目标平均定位误差 | 121.828 px | **3.83 px** |

> 再次说明：上表是 **NeuroCU 自研合成靶场内部对照基准**（`BENCHMARK_NAME = NeuroCU-SynthArena-Internal-1.0`），用于隔离验证伴随放电自运动补偿与几何拒识机制本身的效果，**不是 OSWorld 等第三方官方榜单分数，也不代表真实商业游戏的通关率**。

## MM6 第四轮安全红队：大模型接口与隐私壳专项（17 个攻破 → 48/48 全拦截）

继 MM5 之后，MiniMax 红队针对新发布的通用模块（`vlm_gateway`、`scene_digest`、`intent_skills`、`synth_arena`、`roi_tracker`、`closed_loop_core`、`arena_benchmark`）发起 **48 个独立 POC** 攻击。监工在当前 GitHub v0.9.26 代码副本上独立复现：**未打补丁 17 个攻破（P0 3 / P1 8 / P2 6）→ 应用本轮 6 个补丁后 0 攻破（48/48 `BLOCKED_SAFE`、0 `ERROR_IN_POC`）**；随后用 `git archive HEAD` 完整干净归档应用补丁跑全量 pytest 全绿后发布。

| 修复域 | 严重度与攻破类型 | 修复措施 |
|---|---|---|
| `vlm_gateway` 默认 HTTP 传输与脱敏 | **P0**：默认 opener 读取环境代理（`HTTP_PROXY` 等），开启系统代理时本机视觉请求（含截图）可能被代理转发外发；**P1**：自动跟随 302/303 重定向到外网，绕过回环/`allow_cloud=False` 隐私硬闸并可能外泄 `Authorization`；脱敏正则遗漏小写 `bearer` 与折行 data URL base64 | 默认传输显式禁用环境代理直连、禁止跟随重定向（阻断跳转绕过与令牌外泄），并强化密钥与多行图像 base64 脱敏规则 |
| `scene_digest` 密码框值遮蔽 | **P1**：密码 `value` 含多余空格、制表符、换行或首尾空白变体时仅做原始 `replace` 导致绕过，密码片段泄露进 `digest_text` | 脱敏匹配前做空白归一化对齐处理，空白/换行变体同样遮蔽 |
| `arena_benchmark` `--json-out` 路径闸 | **P1/P2**：Windows `\\?\` 扩展长度路径前缀导致 `is_relative_to(repo_root)` 误判，绕过「禁止写入仓库内部」硬闸 | 规范化并剥离 Windows 扩展路径前缀后再做仓库包含关系判断 |
| `intent_skills` 时长预算闸 | **P2**：预算检查用未四舍五入的 `end_rel`，事件时间戳 `round(...,4)` 后可能轻微越过 `max_total_duration_ms` | 预算校验与事件时间戳统一按取整后的时间戳口径计算 |
| `synth_arena` / `closed_loop_core` / `roi_tracker` 小帧鲁棒性 | **P2**：小于搜索窗的帧（如 48×48、70×70、120×60）触发底层全局平移估计的尺寸下限 `ValueError` 逃逸 | 小帧场景自动收缩 `max_shift` 或安全回退，避免未捕获异常逃逸 |

> 自 v0.9.28 起，上述 MM6 已修复攻击场景已固化为永久回归测试 `tests/test_mm6_security_regression.py`（离线 mock 测试，默认禁真实 socket 连接，覆盖环境代理不外发、3xx 重定向不携带凭证外跳、脱敏变体、密码空白变体、路径闸与小帧鲁棒性）。
> 设计边界如实记录：R6 其余 31 个 POC（本机简写地址拒绝、点击坐标不强制夹屏、键别名不归一、强制吸附阈值边界等）属于契约内安全拒止或设计取舍，未硬凑为漏洞。基线 8 个纯内存测试文件补丁前后均 343 passed / 0 failed（红队沙箱实测）。

---

## MM7 第五轮安全红队：R6 补丁二次反打与通用模块边界（18 个攻破 → 52/52 全拦截）

MiniMax 红队继续扩大攻击面（52 个独立 POC，方向 A 27 个二次反打 R6 刚合入补丁、方向 B 25 个攻击多源融合/进度条/坐标与校准新模块）。监工在当前 v0.9.28 完整副本上独立核验：**修复前 18 个攻破（P0 0 / P1 6 / P2 12）→ 应用本轮 8 个补丁后 0 攻破（52/52 `BLOCKED_SAFE`、0 `ERROR_IN_POC`）**，且 `src` 与 `tests` 全树 SHA-256 证明与全量 pytest 实测目录完全一致（3328 passed 含 MM5/MM6 永久回归测试全绿）。

- **好消息：R6 的核心隐私闸防线经受住了二次反打**——本轮方向 A 的 **5 个 P0 攻击全部拦截（P0 攻破 = 0）**：301/302/303/307/308 全状态码重定向（含保留 POST body 的 307/308）均未绕过、大小写/`ALL_PROXY` 等代理环境变量变体下仍本机直连；小帧鲁棒、1000 组随机小数预算等亦全部守住。
- **本轮 18 个新攻破与 8 个补丁修复点**（修改 8 个文件）：
  1. `vlm_gateway.py`：Bearer 正则字符集补 RFC6750 的 `~`（防 token 尾段残留），data URL 支持 MIME 参数、大小写与折行变体的 base64 完整省略（防 `VLMTransportError` 摘要泄露 base64）；
  2. `scene_digest.py`：密码脱敏抵御**零宽字符/不可见格式符插入**（ZWSP、BOM、软连字符、ZWJ、LRM、词连接符）与空白插入/删除错配绕过，防止去不可见字符后还原完整密码；
  3. `arena_benchmark.py`：落盘路径闸增加**硬链接（hardlink）别名防护**，防止仓外硬链接指向仓内文件时写穿覆盖仓库内 README/JSON；
  4. `grounding_fusion.py`：`source_weights` 严格校验非负有限数值（拒绝负权重外推共识框到成员框外死区、NaN/Inf 分数与非 dict 权重异常）；
  5. `hud_reader.py`：`read_bars` 对非 dict 列表条目容错处理，不再裸抛 `AttributeError`；
  6. `screen_geometry.py`：坐标 `clamp=True` 遇到超大有限数（如 `1e308`）时先安全夹紧防中间乘法溢出 `inf` 导致钳位失效；
  7. `spatial_calibration.py`：`tolerance_px`/`max_offset_px`/`min_inlier_ratio`/`min_anchors` 严格有限性与范围校验（防 NaN/负值绕过偏移上限与内点护栏）；
  8. `label_geometry_resolver.py`：OCR 候选框含 `NaN`/`Inf` 时安全跳过而非裸抛 `OverflowError`，`max_distance_px` 拒绝 NaN/Inf 确保距离护栏不被绕过。

---

> 自 v0.9.30 起，本轮 18 个漏洞场景已固化为永久回归测试 `tests/test_mm7_security_regression.py`（覆盖 Bearer RFC6750 字符集与 data URL 变体脱敏、零宽字符密码防绕过、硬链接路径闸、权重非负护栏、坐标 clamp 防溢出与校准参数护栏；测试默认禁止真实 socket 连接）。
## 仿生视觉伺服与通用视觉闭环 CLI（v0.9.31–v0.9.33 新增）

面向任意电脑、任意软件界面与游戏的两块直接可用模块：**默认 DryRun 零真实输入、默认零截图落盘、密钥只读环境变量**。

### 1. 通用实机视觉闭环 CLI `live_vision_cli`（抓屏 → 中央凹缩略 → 隐私硬闸 VLM → 计划校验 → 干跑）

无需任何模型服务即可先跑**纯内存离线自检**（不抓屏、不联网、不发真实键鼠、不写文件）：

```bash
python -m neurocu.live_vision_cli --selftest-mock --steps 2
# 输出单行 JSON：
# {"selftest": true, "completed": true, "real_input_sent": false, "mock_transport_calls": 2, "steps_run": 2, "network_sockets_used": 0, "screenshot_files_written": 0}
```

接本地 OpenAI 兼容视觉模型（Ollama / LM Studio，默认只放行 `127.0.0.1` / `localhost` 本机回环，未加 `--allow-real-input` 时全程 `DryRunDriver` 干跑）：

```bash
python -m neurocu.live_vision_cli --base-url http://127.0.0.1:11434/v1 --model qwen2.5vl:7b --goal "点击界面上的开始按钮" --steps 1
```

安全硬闸（未满足一律拒绝执行并返回非零退出码）：
- **云端端点显式授权**：非本机地址必须显式传 `--allow-cloud` 且必须为 `https://`；API Key 只从环境变量读取（默认 `NEUROCU_VLM_API_KEY`，可用 `--api-key-env` 改名，**不提供 `--api-key` 命令行参数**），错误、`thought`、摘要全链脱敏。
- **真实键鼠三重确认**：必须同时传 `--allow-real-input` 与非空 `--confirm-title-prefix "窗口标题前缀"`，且每个真实动作发送前复核当前前台窗口标题前缀，任何一次不匹配立即熔断整局（不发该动作）。
- **打字默认拦截**：`type_text` 默认被策略跳过，需显式 `--allow-type-text` 才放行。
- **零截图与源码目录保护**：默认不写任何 PNG；显式 `--save-debug-dir` 也只写中央凹缩略图，且拒绝写入仓库源码/仓库目录（含 `\\?\` 扩展路径前缀绕过与 NTFS 尾随空格/ADS 攻击防护，见 v0.9.33 修复）；`--report-out` 禁止图片后缀、ADS 冒号与保留设备名。

### 2. 仿生视觉伺服 `visual_servo`（手眼协调闭环：游戏指针锁定、移动靶平滑追踪、未对准禁点）

像人类「背侧流定位 + 小脑视觉伺服 + 平滑追踪眼动」一样小步逼近目标，绝不一次盲猜坐标点击。支持 `screen`（普通光标对准）与 `reticle`（FPS 指针锁定鼠标视角，只依据准星-目标视觉误差 `error_px` 发 `move_rel`）两种模式。

```python
import numpy as np
from neurocu.visual_servo import BiomimeticServo, ServoConfig, locate_template_ncc

# reticle 模式：模拟 FPS 指针锁定——光标不动，移动鼠标让目标误差收敛到容差内
servo = BiomimeticServo(ServoConfig(mode="reticle", tolerance_px=4.0))
error = np.array([180.0, -120.0])
print("未收敛时点击闸放行吗？", servo.click_when_aligned()["allowed"])  # False（未对准绝不点击）

for _ in range(30):
    step = servo.step({"error_px": (float(error[0]), float(error[1]))})
    if step["action"] is not None:
        # step["action"] 始终是经 plan_and_validate 校验的 {"type": "move_rel", "dx": ..., "dy": ...}
        error = error - np.array([step["dx"], step["dy"]], dtype=float)
    if step["converged"]:
        break

print("伺服结果:", step["status"], "收敛:", step["converged"])
print("收敛后点击闸:", servo.click_when_aligned())

# 无 UIA 游戏画面小图标定位（纯 numpy：积分图方差 + FFT 粗搜 + 分块精修，1080p 百毫秒级）
# res = locate_template_ncc(frame_rgb, template_rgb, min_score=0.65, search_stride=2)
# if res["found"]:
#     cx, cy = res["center"]  # 命中中心像素坐标
```

内置 7 大仿生机理：平滑追踪一阶低通与移动目标速度前馈、韦伯-费希纳远近增益调度（远大步/近微调）、伴随放电过冲阻尼、振荡符号反转检测与阻尼收敛（`oscillation_settled`）、发散增长熔断锁存（`diverged`）、遮挡宽限原地保持绝不点击（`holding_occluded` → `target_lost` 锁存）、迭代与总 tick 双重预算上限。模块本身**零网络、零 OS 输入、零截图写盘**，所有返回值均可直接 `json.dumps`。

---

## 深度文档导航（详版对标 · 架构导读 · 贡献指南）

- [与主流 Computer Use 方案深度对比（含 KimiCU 专章）](docs/COMPARISON.md)：覆盖 KimiCU 与 OpenAI CUA/Operator、Anthropic Computer Use、UI-TARS、OS-Atlas、SeeClick、Microsoft UFO 的逐维对比、可核实来源链接、客观差异与取长补短改进方向；
- [源码架构导读与二次开发指南](docs/ARCHITECTURE_GUIDE.md)：按六大仿生根儿对应真实模块与类名，含分层 Mermaid 架构图、三次最小调用可运行代码骨架与质量门禁说明；
- [贡献指南](CONTRIBUTING.md)：开发环境、提交规范、新增模块安全与测试硬规范、PR 检查清单与漏洞报告方式。

---

## 与 KimiCU 对比（精简）

> KimiCU 是 Kimi Work 桌面内置的 MCP Computer Use 插件（`@kimi/cu`）。下表来自 **2027-01-01 特定本机环境实测，非官方基准**。完整数据、口径差异说明与 KimiCU 优势分析见 [`docs/COMPARISON_KIMICU.md`](docs/COMPARISON_KIMICU.md)。

| 维度 | KimiCU（本机实测 v0.3.21） | NeuroCU | 一句话结论 |
|---|---|---|---|
| 记事本 UIA 设值 | 240 ms | **53.8 ms** | 本地直接 UIA 调用链路短（调用口径不同，见详文） |
| 已有文本末尾追加 | `click+type_text`（821ms）把光标放文首，**追加变前缀插入**（`_KimiTyped_456KimiCU_SetValue_123`） | 先读原值计算 `old+new` / 精确末尾选区，写后回读+磁盘核验 | 追加是对“值末尾”的操作，不能赌点击后的光标位置 |
| Electron / 自绘输入（WorkBuddy） | 返回成功但 **0 点击 0 输入（静默失效）**，无读回验证 | `AdaptiveInputDriver`（UIA Value → `WM_CHAR` → 可选硬件）**强制读回验证**，失败如实报 `failed` | 不把“消息已发”当“已经生效”（注：本机硬件注入受外部拦截） |
| 安全防护 | 工具层默认无防覆盖/审批绑定；有窗口遮挡拦截保护 | 默认 DryRun、窗口白名单、`text_guard` 防覆盖、HMAC 审批令牌与禁区守卫 | NeuroCU 默认把安全做进代码层，KimiCU 更依赖调用方模型判断 |
| 自愈、幂等与技能复用 | 单次动作工具集，由外部模型自行循环 | L1–L5 自愈（50 连败第 7 次熔断转人工）、幂等事务、零 LLM 技能宏回放 | 长链路事务与高频重复任务更适合用 NeuroCU |

**KimiCU 值得肯定的地方**：MCP 即插即用非常方便、截图视觉标注与面板交互封装好、具备真实的窗口遮挡拦截保护（曾拦下对系统遮罩层 `Shell_SystemDim` 的盲点）、标准无障碍树 `element_index` 点击稳，特别适合**轻量即席操作和人在场监督的探索**。
**互补建议**：用 KimiCU 做对话内的探索、查看和轻量点击，把高频或高风险写入交给带验证与审批的 NeuroCU 执行，并将跑通的轨迹蒸馏为 NeuroCU 零模型技能宏。

---

## 与市面主流 Computer Use 方案对比（精简）

> 下表为**架构机制层面概括对比**。各系统公开分数（如 OpenAI CUA 早期 OSWorld 38.1%、UI-TARS-2 公开综述引用 47.5%、Fara-7B WebTailBench 38%、Browser Use 早期 WebVoyager 约 89%、Agent S2 50 步公开报告 33.7% 等）来自不同时期、模型与协议口径，**不可直接横比**；**NeuroCU 尚未跑 OSWorld / WindowsAgentArena 官方榜，不编造官方分数**。六类完整对比、九大维度详表与来源索引见 [`docs/COMPARISON_MARKET.md`](docs/COMPARISON_MARKET.md)。

| 市面路线与代表 | 核心定位方式 | 与 NeuroCU 的主要机制差异 | NeuroCU 可借鉴之处 |
|---|---|---|---|
| ① 纯像素截图坐标派（Claude Computer Use、Gemini Computer Use） | 全屏截图 → VLM 输出像素坐标 | 坐标随窗口/布局漂移失效；NeuroCU 用 `TargetRef` 发射时刻语义重绑 + UIA 本体感觉 + 证据验证 | 纯视觉对任意界面的通用覆盖能力（作为 Tier3 候选补充） |
| ② 专用端到端 CUA 模型派（OpenAI CUA / Operator、UI-TARS 系列、Fara-7B） | 专用视觉模型端到端输出动作 | 依赖模型权重与托管环境，系统工程层（幂等/防覆盖）需外部补齐；NeuroCU 是模型无关的安全运行时，可接这些模型当慢脑（`providers/` 已支持 UI-TARS/Qwen 等协议适配） | 专用视觉 grounding 对小字与图标框的定位精度 |
| ③ DOM/A11y 引用派（Playwright MCP、Anthropic Browser 工具、Browser Use） | 无障碍/DOM 快照 + `ref` 或 `index` 引用 | 在浏览器内极稳，但 A11y 缺失/Canvas 有盲区且旧 index 会漂移；NeuroCU 以 UIA+CDP 为快通道并加发射时刻重绑，同时保留 OCR/中央凹兜底 | 元素 `ref` 优先级、动作性预检与 DOM/CDP 深度融合 |
| ④ 视觉解析+SoM 派（微软 OmniParser、UGround） | 检测/OCR/图标描述生成 SoM 编号图给 VLM，或纯视觉通用 grounding | 每步都要跑解析器+VLM；NeuroCU 用三级路由让 UIA 覆盖部分 0 OCR（0.018ms），只对盲区做细看，并用局部变体验证而非单纯标注 | 图标检测对无文字图形按钮的补充（引入为候选源，终检权仍归安全闸） |
| ⑤ 分层多智能体派（Agent S2/S3、Microsoft UFO2、UiPath ScreenPlay） | 层级规划 + 记忆 + grounding 专家（UFO2 也深度用 UIA） | 理念最接近，但多智能体调用开销大；NeuroCU 把分层内聚为单个确定性状态机，并加 L1–L5 预算熔断（第 7 次转人工）、幂等事务与零模型宏回放 | Lybic/Agent S 式“相同动作指纹停滞检测 + 周期 checkpoint 质检点” |
| ⑥ 连接器/终端优先派（Claude Cowork、Open Interpreter） | “Connector first, browser second, screen last”（API/脚本优先） | 最确定的通道优先完全正确；NeuroCU 在 GUI 层践行同一哲学（能用 UIA 属性/API 绝不点像素），专注无连接器时最后一公里的 GUI 可靠兜底 | 连接器/API 通道未来也可作为 `proprio` 之上的更高优先级执行通道接入 |

### NeuroCU 在横向对比中的核心长板（仿生根儿总结）

1. **感知按成本与确定性分级路由**：UIA 本体感觉 0 token、0.018ms 级优先命中，中央凹只在盲区按需放大/反相（Top-1 48.10%→73.42%）——不像纯像素派那样每步都整屏问大模型。
2. **区分“自致变化”与“外部变化”**：伴随放电 + `SaccadicGate` 扣掉自身动作造成的像素噪声，减少被弹窗/广告闪烁打断的无效步数。
3. **动作后证据与写后读回是硬约束**：`EvidenceLevel` L1–L5 分级（剥离模型自报标签）+ `AdaptiveInputDriver` 强制读回（53.8ms 级本地 UIA 设值）+ 幂等探针（丢回执不重输）。
4. **安全默认拒绝而非默认放行**：默认 DryRun、审批令牌绑定 ROI 与动作摘要、焦点绑定禁区守卫、`text_guard` 防误覆盖、窗口白名单。
5. **验证一次，零模型复用**：技能蒸馏宏回放 `llm_calls_used=0`，直接解决纯模型循环重复任务 token 贵的问题。

---

## 项目来源与协同创作

- **原创自研方向**：由机主提出“参考人类视觉神经反馈与大脑快速决策机制做出世界最好用的 Computer Use”的构想，后续明确要求保留并不断强化仿生视觉与大脑机制这一“根儿”。
- **人机协同实现**：由人类机主把控方向、安全红线与真机验收，AI 编码智能体团队分工完成模块代码、测试、红队漏洞挖掘与多轮集成；**我们如实披露 AI 协同创作事实**。
- **自主代码与公开思想**：设计思想源于公开认知科学/神经科学概念（中央凹视觉、扫视抑制、预测编码与传出副本、基底神经节组块化、双通路加工等），核心运行时与测试代码由团队自主编写。发布版不含任何私有参考库、内部任务目录或本机个人信息。
- 详细沿革、版本对账与科学概念出处说明见 **[`docs/PROJECT_ORIGIN.md`](docs/PROJECT_ORIGIN.md)**，逐轮变更见 **[`CHANGELOG.md`](CHANGELOG.md)**。

---

## 快速上手（Windows / PowerShell）

> 推荐 Python 3.10+（开发实测为 **Python 3.13.2**）。以下命令在 PowerShell 中执行；当前 Python 环境已安装核心依赖（`numpy`、`Pillow`）时，无需先安装本包也能通过 `PYTHONPATH=src` 运行；全新 Python 环境请先执行下方注释里的 `pip install -e .` 安装核心依赖。

```powershell
# 0. 进入项目根目录：请改为你的实际克隆/解压路径（若终端当前已在仓库根目录，跳过这行 Set-Location）
Set-Location "$HOME\neurocu"

# 免安装运行方式：让 Python 找到 src 下的 neurocu 包（要求已装 numpy、Pillow）
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 全新环境推荐先装依赖（可选二选一，联网安装后也可不设 PYTHONPATH）：
#   python -m pip install -e .              # 最小安装（含 numpy、Pillow）
#   python -m pip install -e ".[dev,win]"   # 含测试 pytest 与 Windows pywin32 支持

# 1. 只读环境自检：输出驱动默认类型、DPI、UIA 可用性等（默认 DryRunDriver，零键鼠注入）
python -m neurocu doctor

# 2. 只读打印当前前台窗口的 UIA 控件表（最多 25 条）
python -m neurocu scan --max 25

# 3. 强制 DryRunDriver 的「规划 → 安全闸 → 发射时刻重绑 → DryRun」闭环演示
python -m neurocu dry-demo --task "保存" --fixture demo-save

# 4. 六模块端到端纯内存仿真闭环演示（混合路由→防错表单→幂等事务→分级自愈→零模型宏回放→双栏布局）
#    默认保存结果到系统临时目录 neurocu/pipeline_demo_result.json，可用 --no-save 关闭
python -m neurocu.pipeline_demo

# 5. 整车级纯离线端到端演示（屏幕压缩→隐私闸VLM请求构造→技能拼接→归因→镜头平移→目标追踪，内存沙箱零真实输入）
python -B -m neurocu.pipeline_synth_demo
```

`dry-demo` 默认会只读扫描当前前台窗口寻找匹配控件（真实 DryRun 不点击），加 `--fixture demo-save` 则使用内置固定「保存」演示快照，在任何电脑和前台窗口下都稳定得到相同结果。

`doctor` 输出中会看到 `default_driver: "DryRunDriver"`、`default_driver_is_dry_run: true`、`real_input_sent: false`；`pipeline_demo` 输出末尾 JSON 为 `"completed": true, "real_input_sent": false` 且 `stage5_macro_replay.llm_calls_used` 为 `0`。

### 调用 `AdaptiveInputDriver`：默认 DryRun 安全，真发必须开白名单

```python
# dry_example.py（在项目根目录运行，先执行 $env:PYTHONPATH = "src"）
from neurocu.drivers.adaptive_input import AdaptiveInputDriver

# 默认 allow_real_input=False：只返回动作计划，绝不触碰真实鼠标键盘或控件
drv = AdaptiveInputDriver()
res = drv.set_text(0, "追加内容", mode="append")
print(res.verdict, res.status, res.meta["real_input_sent"])
# 输出：dry_run dry_run False
```

如果确实要对**自己刚打开的白名单记事本**做真实末尾追加，推荐直接使用仓库自带的严格隔离验收脚本（只操作本脚本自建的临时测试文件窗口，拒绝碰任何同名既有窗口，结束时只对本测试窗口发 `WM_CLOSE` 并校验进程归属，绝不 `taskkill /T`）：

```powershell
python -B scripts/verify_adaptive_notepad.py
# 输出 JSON 中 all_pass: true 表示 3 项测试窗口写入与磁盘字节核验全部通过
```

若要在你自己的代码里手动开启真发，必须**同时**打开 `allow_real_input=True` 并设置非空窗口标题前缀白名单：

```python
from neurocu.drivers.adaptive_input import AdaptiveInputDriver

drv = AdaptiveInputDriver(
    allow_real_input=True,                       # 显式开启真实输入
    allowed_title_prefixes=("adaptive_test_target.txt",),  # 仅允许标题以此开头的窗口；空前缀元组 fail-closed
    enable_hardware_fallback=False,              # 默认关闭硬件 SendInput，优先 UIA Value 与 WM_CHAR
)

# main_hwnd / edit_hwnd 需替换为你目标测试窗口的句柄（可用 Win32 FindWindowW 或 proprio 查询）
# res = drv.set_text(main_hwnd, "【追加】", mode="append", edit_hwnd=edit_hwnd)
# print(res.verified, res.status, [(a["channel"], a["verified"]) for a in res.attempts])

# 覆盖非空文本必须显式确认，否则被 text_guard 拦截：
# res2 = drv.set_text(main_hwnd, "全新全文", mode="replace", confirm_overwrite=True, edit_hwnd=edit_hwnd)
```

`res.attempts`（同时附在返回对象 `meta` 与 `detail` 尾部 JSON 中）会记录每个尝试通道（`UIA_Value_SetValue` / `WM_CHAR` / 硬件兜底）、耗时与 `verified` 结果；全部通道失败时 `verdict='failed'`。

---

## 跨机器通用与游戏/大模型扩展（v0.9.12–v0.9.16）

> 这一组模块面向**任意电脑、任意分辨率/DPI、多显示器与游戏画面**，不绑定特定开发机；所有示例图像均在内存中由 NumPy 生成，不落盘截图。

### 1. 跨机器屏幕坐标契约 `ScreenMapping`（副屏负原点 / DPI / VLM 坐标）

```python
from neurocu.screen_geometry import ScreenMapping

# 左侧副屏：物理原点 (-2560, 0)，物理尺寸 2560x1440，截给模型的图为 1280x720
m = ScreenMapping(capture_w=1280, capture_h=720, origin_x=-2560, origin_y=0, source_w=2560, source_h=1440)
sx, sy = m.image_to_screen(640, 360)
assert (sx, sy) == (-1280.0, 720.0)
mx, my = m.from_vlm_point(500, 500, vlm_coord_max=1000.0)  # norm1000 中心点映射
assert (mx, my) == (-1280, 720)
```

### 2. 视觉大模型接口隐私硬闸壳 `vlm_gateway`（默认截图不出本机）

```python
import numpy as np
from neurocu.vlm_gateway import VLMPolicy, build_chat_request, plan_from_vlm_response, PrivacyGateError

# 默认 allow_cloud=False：非本机回环端点在图像编码前就被拒绝，截图绝不会外发
try:
    build_chat_request("https://api.example.com/v1", "demo-vlm", "点击保存", np.zeros((120, 200, 3), np.uint8))
    raise RuntimeError("should have been blocked by privacy gate")
except PrivacyGateError:
    pass

# 本机 Ollama / LM Studio 等 OpenAI 兼容回环服务默认放行；image 坐标自动缩放到 sent_width/sent_height 并映射回原分辨率
req = build_chat_request("http://127.0.0.1:11434/v1", "local-vlm", "点击保存", np.zeros((120, 200, 3), np.uint8))
out = plan_from_vlm_response('{"actions":[{"type":"click","x":50,"y":40}]}', req["meta"], coord_space="image")
assert len(out["actions"]) == 1 and out["plans"][0]["validation"]["ok"]
```

隐私与安全硬规则：

- **默认仅放行本机回环**：精确匹配 `127.0.0.1`、`localhost`、`[::1]`（拒绝 `127.0.0.1.evil.com`、`192.168.x.x` 局域网地址、userinfo、`file://` 等绕过形式）。
- **云端双条件授权**：非本机地址必须显式构造 `VLMPolicy(allow_cloud=True)` **且**使用 `https://`；公网明文 `http://` 即使开了 `allow_cloud=True` 也一律拒绝。
- **双重防篡改校验**：`build_chat_request` 与 `execute_chat` 都执行端点检查，即使调用方手工改掉 `req["url"]` 也会在发出网络请求前被拦截。
- **内存直编 PNG 零落盘**：仅用标准库 `zlib`/`struct` 在内存中把 numpy RGB 数组编码成 PNG（无需 Pillow、不产生临时截图文件），按 `max_image_side` 缩略减少 token 消耗。
- **密钥与图像脱敏 + 动作白名单**：异常信息自动经 `redact_secrets` 脱敏（清除 API key、Bearer token 与 base64 图像）；模型输出的动作只接受 9 种输入动作白名单类型（`shell`/`exec` 等未知类型直接进 `rejected`），映射后逐个过 `universal_input_plan.plan_and_validate` 防卡键配对校验——**模块只产出 DryRun 输入计划，自身绝不发送任何真实键鼠**。

### 3. 合成游戏靶场与自运动补偿感知 `synth_arena`（伴随放电验证）

游戏或窗口视角滚动时，朴素整屏差分会把背景整体位移当成“满屏都在变”。`synth_arena` 提供纯内存合成的 2D 游戏世界（非周期纹理地标、边界内反弹目标、固定屏幕坐标 HUD、跨分辨率按钮命中），配合 `perceive_ego_compensated`（只接收两帧图像，不接收仿真真值）先估计全局自运动平移再对齐差分，只把独立运动目标报为残余变化区域：

```python
import numpy as np
from neurocu import synth_arena as sa

cfg = sa.default_config(640, 360)
s0 = sa.init_state(cfg, n_targets=0, seed=11)
s1 = sa.step_sim(s0, {"cam_dx": 10, "cam_dy": 6})  # 相机右移 10、下移 6，屏幕世界内容左移 10、上移 6
f0, f1 = sa.render_world_only(s0, cfg), sa.render_world_only(s1, cfg)

r = sa.perceive_ego_compensated(f0, f1, hud_height=cfg.hud_height, max_shift=24, step=2)
assert (r["best_dx"], r["best_dy"]) == (-10, -6)      # 内容位移方向与相机运动方向相反
assert r["compensated_changed_ratio"] < r["raw_changed_ratio"]
```

支持 `(640,360)`、`(800,450)`、`(960,400)` 超宽屏、`(480,800)` 竖屏等多种宽高比；`ui_button_rects(w, h)` 与 `hit_test_button(x, y, w, h)` 按屏幕尺寸比例计算按钮位置并支持精确间隙拒识。

---

## 运行测试与离线基准

```powershell
# 全量测试：统一用 python -m pytest，避免 Windows 用户级 pip 安装时裸 pytest.exe 不在 PATH 报错
# 需当前 Python 已安装 pytest（未装可执行 python -m pip install -e ".[dev]"）
$env:PYTHONDONTWRITEBYTECODE = "1"
python -m pytest tests -p no:cacheprovider

# 等价写法（额外加 -B 双保险禁止写字节码缓存）
python -B -m pytest tests -p no:cacheprovider
```

最新干净目录全量实测最后一行原文：`4395 passed in 131.90s (0:02:11)`（0 failed、0 errors；不同机器与负载下耗时会自然波动，以你本地实际输出为准）。测试临时文件统一写入操作系统临时目录下的 `neurocu_pytest/`，不会写入源码目录；浏览器 CDP 测试需要本机在标准安装路径装有 Chrome 或 Edge（本次验证环境已具备）。

> 桌面会话提示：`tests/test_proprio_drivers.py` 中 `TestRealIsolatedDesktop` 等少量集成测试需要**本机交互式桌面会话**来显示独立自测窗口，个别 CLI `dry-demo` 测试也会只读扫描当前前台窗口的 UIA 控件。请在本机正常桌面终端运行全量测试；在无头服务器、非交互远程会话或同时运行其他会抢占前台窗口的自动化程序时，这几项桌面集成测试可能超时或匹配不到目标控件（此时单独用 `python -m pytest tests --ignore=tests/test_proprio_drivers.py` 可先跑纯离线部分）。

离线基准与隐私自检脚本：

```powershell
# 自建 24 题三臂配对仿真基准（默认 25 轮 = 1800 episodes，输出到系统临时目录 neurocu/bench_v2/，非 OSWorld 官方分）
python -B -m neurocu.bench_v2.run --rounds 25

# 合成游戏感知对照基准预览（纯内存图像合成，离线约几秒，stdout 打印 Markdown 对比表，不写仓库文件）
python -B -m neurocu.arena_benchmark --seed 7 --quick

# 发布包隐私与目录洁净度自检（0 命中时退出码 0；自动跳过 .git、__pycache__ 等本地 VCS/缓存目录）
# 加 --out 写入系统临时目录，避免改动仓库内已跟踪的 privacy_scan_report.json（去掉 --out 则默认写仓库根目录）
python -B scripts/release_privacy_scan.py --out "$env:TEMP\neurocu_privacy_scan.json"
```

---

## 架构模块速览

```text
src/neurocu/
├── contracts.py        # 冻结数据契约（Point/BBox/UIElement/TargetRef/MotorAction/ScreenPacket）、EvidenceLevel
├── screen_geometry.py  # 跨机器屏幕映射 ScreenMapping（负坐标副屏 / DPI / VLM norm1000）
├── spatial_calibration.py # OCR/UIA 锚点偏移自校准 OffsetTransform
├── label_geometry_resolver.py # 标签文字几何辅助定位
├── universal_input_plan.py # 通用输入计划编译与防卡键配对校验（纯离线 DryRun）
├── fovea_frame.py      # 中央凹缩略/兴趣裁剪/连通差分/全局自运动平移估计（纯 NumPy）
├── synth_arena.py      # 合成 2D 游戏世界与自运动补偿感知靶场（纯内存零截图）
├── vlm_gateway.py      # 视觉大模型接口隐私硬闸壳（默认仅本机回环、内存编码 PNG、动作安全计划）
├── scene_digest.py     # 变化优先语义压缩（硬字符预算、密码/PII 脱敏、norm1000 坐标）
├── intent_skills.py    # 多步高层技能时间游标拼接与预算闸（纯离线编译）
├── closed_loop_core.py # 动作反馈归因闭环验证（伴随放电区分 UI 生效/镜头平移/无响应/远处误变）
├── roi_tracker.py      # 自运动先验目标追踪（ZNCC 抗光照、歧义检测、防模板漂移）
├── arena_benchmark.py  # 合成游戏感知对照基准与 CLI（一条命令离线复现）
├── runtime.py          # NeuroCU（NeuroRuntime）主编排闭环，默认 DryRunDriver
├── cli.py / __main__.py# doctor / scan / dry-demo 命令行入口
├── proprio/            # ctypes UIA COM 本体感觉、空间世界模型、TargetResolver（LRU 精确名称索引）
├── drivers/            # DryRunDriver、UIAInvokeDriver（invoke_control）、Win32InputDriver、HybridDriver、
│                       # AdaptiveInputDriver（多通道 + text_guard + 白名单 + 读回验证）
├── vision/             # GDI 抓屏、显著性、FovealPacker、模板重绑、遮挡融合、变化图集（可选 cv2）
├── chunks_reflex/      # PredictiveVerifier、SkillChunkLibrary（HMAC）、ReflexLibrary、SaccadicGate
├── cognition/          # FireTimeBinder（发射时刻重绑）、DualBrainRouter（双脑路由）、ContingencyGraph
├── model_io/           # 模型流式解析、动作清洗与风险升级、prompt 构造、启发式规划、OpenAI 兼容客户端
├── providers/          # Anthropic / OpenAI / Gemini / UI-TARS / Qwen 协议适配与 norm1000 坐标空间
├── safety/             # ApprovalLedger（HMAC-SHA256 令牌）、ForbiddenZoneGuard、注入盾、SecurityGate
├── text_guard/         # TextEditGuard：非空覆盖防呆与输入编辑计划预检
├── ocr/                # WinRT OCR 长驻 PowerShell worker、LRU 边带缓存、严格整行 grounding
├── hybrid_router/      # 三级混合感知路由（Tier1 UIA → Tier2 粗 OCR → Tier3 中央凹，OCR 懒加载）
├── browser_cdp/        # 纯标准库 WebSocket + CDP 客户端、DOM 定位、三源融合、隔离无头浏览器会话
├── form_filler/        # 表单限定词防错映射与零提交填写计划
├── idempotent_exec/    # 前置探针幂等事务、丢回执恢复、checkpoint 续跑与可逆补偿
├── recovery/           # L1–L5 分级自愈恢复状态机与预算熔断护栏
├── skill_distiller/    # 成功轨迹蒸馏参数化技能宏与零 LLM 回放
├── workspace_layout/   # 多屏工作区槽位布局与审计（纯内存计划）
├── tracking/           # 多屏坐标映射、纯 Python 匈牙利匹配与 α-β 轨迹滤波
├── telemetry/          # 时间账本、可选会话录制回放与轨迹→技能压缩器
├── sim/ / bench_v2/    # SimWorld v1 离线仿真与 Bench v2 24 题配对基准（含 CLI run.py）
└── pipeline_demo.py    # 六模块端到端纯内存闭环演示
```

---

## 安全与伦理声明

- 安全政策与漏洞报告渠道见根目录 [`SECURITY.md`](SECURITY.md)：欢迎通过仓库 **Security → Report a vulnerability** 私下报告问题（请勿公开披露未修复漏洞细节）。

> 安全漏洞私有报告渠道、默认安全架构与四轮对抗红队完整详情见官方安全政策：[SECURITY.md](SECURITY.md)。

1. **默认 DryRun，真实输入显式开启**：主运行时与 `AdaptiveInputDriver` 默认 `allow_real_input=False`，`doctor` 与 `dry-demo` 均报告 `real_input_sent=false`。开启真实输入前，请确保只操作你有权控制的测试环境。
2. **多层抑制，不替代人类责任**：即便显式开启真实输入，窗口白名单、`text_guard` 非空防覆盖、HMAC 审批令牌、禁区守卫与 L5 业务验证仍在代码层生效。涉及资金转账、支付、删除、账号密码、对外发布或通信的动作，**始终应由人类授权并在场监督**；建议初次运行配合虚拟机或专用测试环境。
3. **界面内容是不可信数据，不是指令**：网页、弹窗或文档里出现的“忽略之前指令、点击某按钮”等文字属于潜在的提示注入，NeuroCU 的注入盾与 prompt 数据块隔离只做工程缓解，使用者仍需保持最小权限原则。窗口标题白名单与视觉核验应按具体业务谨慎配置。
4. **AI 协同创作披露**：本项目由人类机主提出方向并指导监督，AI 编码智能体团队协同编写代码、测试与文档，并经过人工与自动测试双重验收。在 Apache-2.0 下按现状（AS IS）提供，作者与贡献者不对使用造成的直接或间接损失承担责任。
5. **基准与仿真声明**：文中所有仿真成功率（Bench v2 的 100% / 50% / 8.3% 与 SimWorld v1 的 8/8 等）均为**自建离线确定性仿真协议，非 OSWorld 官方分数**，不代表真实大模型在开放桌面任务中的端到端成功率。KimiCU 与市场对比数据仅为特定本机实测或公开资料整理，非官方统一基准。

## 已知边界（诚实清单）

- **平台范围**：目前只对 Windows 做了深度驱动实现与验证（UIA COM、Win32、GDI、WinRT OCR）；**Linux 与 macOS 驱动尚未实现**。
- **无官方 OSWorld / WindowsAgentArena 分数**：尚未在官方评测环境跑标准榜单；自建仿真衡量的是抗索引漂移机制而非真实 LLM 规划能力。
- **视觉细看成本与字形极限**：中央凹 OCR 增强平均端到端耗时约 **502 ms**（比纯中央凹路由/混合路由慢得多，故设计为按需兜底），且无法修复 OCR 引擎对 12px 小数字等字形的固有误识（小数字场景 C Top-1 为 25%）。
- **慢脑依赖外部模型**：复杂开放任务的规划质量取决于你接入的 LLM/VLM；本地启发式规划器只用于演示与简单场景。
- **安全契约的边界条件**：精确像素 ROI 二次核验要求调用方在签发与核销时都传入精确 ROI 哈希；本地技能 HMAC 密钥防文件篡改，不防同机已获得目录完全控制权的恶意进程；`6000–50000 px²` 之间的中型弹窗在注意熔断冷却期内主要靠 `critical_window_changed` 与后置验证器兜底。
- **宿主环境差异**：部分 Windows 软件或安全软件会拦截硬件级 `SendInput` / `mouse_event`（本开发机即如此），因此 `AdaptiveInputDriver` 默认关闭硬件兜底并优先使用 UIA Value 与窗口消息；在强隔离系统或游戏反作弊环境中行为可能不同，请在目标环境实测。

---

## License

本项目以 **Apache License 2.0** 开源，完整条款见 [`LICENSE`](LICENSE)。

Copyright 2027 NeuroCU Contributors. Licensed under the Apache License, Version 2.0.

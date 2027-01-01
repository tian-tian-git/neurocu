# NeuroCU 源码架构导读与二次开发指南

> 面向刚 clone 仓库的 Python 开发者。仓库地址：[../README.md](../README.md)。
> 本文所有源码路径均为**仓库相对路径**，且已逐一核对真实存在；文中列出的核心类名、函数签名与三段 Python 代码骨架均已对照源码确认（三段骨架可直接在默认 DryRun / 纯内存模式下运行，不触碰真实鼠标键盘）。
> 建议阅读顺序：先装环境跑通第 4 节的三段骨架建立直觉，再回来看第 1–2 节的数据流与六大仿生根儿，最后查第 3 节目录地图和第 5 节质量门禁。

---

## 0. 开发环境与项目契约速览

- **Python 版本**：`pyproject.toml` 中 `requires-python = ">=3.10"`（核心纯标准库模块可在 Python 3.10+ 直接导入；作者在 Python 3.13 上完成全量测试）。
- **基础依赖**：核心运行只强制依赖 `numpy>=1.24` 与 `Pillow>=9.5`。可选 extras 在 `pyproject.toml` 的 `[project.optional-dependencies]` 中：`win`（`pywin32>=306`）、`cv`（`opencv-python-headless>=4.8`）、`dev`（`pytest>=7.4`），组合安装可写 `pip install -e ".[dev,win]"`。
- **两种免安装 / 安装方式**：
  - 不安装包：在仓库根目录设置环境变量 `PYTHONPATH=src`（PowerShell 用 `$env:PYTHONPATH = "src"`，Bash 用 `export PYTHONPATH=src`），包源码位于 `src/neurocu/`。
  - 可编辑安装：在仓库根目录执行 `python -m pip install -e .`（或加 extras）。
- **入口包布局**：项目采用 `src/` 布局——包名是 `neurocu`，代码在 `src/neurocu/` 下，测试在 `tests/` 下，命令行脚本入口为 `pyproject.toml` 注册的 `neurocu = "neurocu.cli:main"`（也可直接 `python -m neurocu`，对应 `src/neurocu/__main__.py`）。

### 不可破坏的契约铁律（二次开发前必读）

`src/neurocu/contracts.py` 是全仓库共享的数据契约层。任何模块之间传参，优先使用这里的冻结数据结构，而不是各模块自造一套字典格式：

| 契约类型 | 关键字段 / 约定 | 作用 |
|---|---|---|
| `Point` / `BBox` | `BBox(x, y, w, h)` 存左上角与宽高；`to_list()` 输出 `[x1, y1, x2, y2]`；坐标一律是**屏幕物理像素**（含多屏负坐标与 DPI 缩放换算后） | 消除 CSS 像素、窗口客户区坐标与屏幕物理像素混用 |
| `UIElement` | `index`, `name`, `control_type`, `bbox`, `automation_id`, `parent_chain`, `patterns`, `is_enabled`, `is_offscreen`, `hwnd` 等 | UIA 本体感觉的最小结构化单元 |
| `TargetRef` | 字段仅 `by`, `value`, `context_hint`；工厂方法 `by_index` / `by_point` / `by_text` / `by_name` / `by_automation_id` / `by_bbox` | **核心语义目标引用（first-class citizen）**：规划器优先输出它，而不是写死 `(x, y)` |
| `MotorAction` | `action_type`（`ActionType` 枚举：`click`/`type_text`/`press_key`/`scroll`/`foveate`/`done` 等 13 种）、`target`、`x`/`y`、`text`、`risk`（`normal` / `critical` 等）、`expected`（预测后效谓词字典）、`meta` | 一次标准化动作请求；审批令牌常通过 `meta["approval_token"]` 传入 |
| `ScreenPacket` | `width`, `height`, `frame_seq`, `ui_elements`, `foreground_title`, `png_bytes`, `foveal_crops`, `signals` 等 | 一次观测的统一快照（截图 + 控件表 + 中央凹裁剪包） |
| `MotorResult` | `action`, `verdict`（如 `"dry_run"`、`"verified"`、`"needs_approval"`、`"failed"`），`evidence_level`，`detail` 等 | 驱动执行返回值；`verdict="dry_run"` 明确表示未发真实输入 |
| `EvidenceLevel` | `L0_NONE=0`、`L1_DISPATCHED=1`、`L2_OS_ACK=2`、`L3_PIXEL_EFFECT=3`、`L4_LOCAL_POSTCOND=4`、`L5_BUSINESS_VERIFIED=5` | 区分「手伸出去了」和「事情真办成了」 |

坐标与提示词还有两条容易踩坑的规则（详见 `src/neurocu/contracts.py` 的 `norm1000` / `from_norm1000` 与 `src/neurocu/model_io/prompt_builder.py`）：

1. 与使用 0–1000 归一化坐标的模型（例如部分 Qwen/UI-TARS 系模型）交换坐标时，必须显式调用 `norm1000` / `from_norm1000` 转换；非有限数（NaN/Inf）在入口就要拒绝。
2. 给纯文本慢脑看的历史记录是**文字叙事历史**（例如「第 1 步点击了『保存』，结果：dry_run」），**不把历史坐标行塞回提示词**——防止模型偷懒照抄过期 `(x, y)`。

---

## 1. 分层架构与全链路数据流

一个动作从「看屏幕」到「安全落地」再到「记住经验」，在 NeuroCU 中经历六个阶段。主编排闭环类 `NeuroCU`（别名 `NeuroRuntime`）位于 `src/neurocu/runtime.py`；当前代码树的主循环由该文件承担（`src/neurocu` 下没有名为 cognitive_loop 的独立子包）。

```mermaid
flowchart TD
    subgraph Perception["感知层：看屏幕（多通路、按成本分级）"]
        P["proprio：UIAProprioceptor / TargetResolver / SpatialWorldModel"]
        V["vision：WinScreenCapture / FovealPacker / 模板重绑"]
        O["ocr：WinRtOcrClient（WinRT 离线 OCR 懒加载）"]
        H["hybrid_router：HybridGroundingRouter（Tier1 UIA→Tier2 粗 OCR→Tier3 中央凹）"]
        B["browser_cdp：CdpClient / 三源 DOM 融合"]
    end

    subgraph Cognition["认知层：理解与绑定（快慢双脑）"]
        R["cognition：DualBrainRouter / ContingencyGraph"]
        FB["cognition.binder：FireTimeBinder（发射时刻重绑）"]
        CH["chunks_reflex：SkillChunkLibrary / ReflexLibrary"]
        CD["chunks_reflex：SaccadicGate（伴随放电）"]
    end

    subgraph Memory["记忆与停滞监控（纯标准库、零模型）"]
        WM["working_memory：WorkingMemory / EpisodicMemory"]
        SG["stagnation_guard：StagnationGuard"]
    end

    subgraph Safety["安全层：前额叶抑制与证据"]
        SGATE["safety：SecurityGate / ApprovalLedger / ForbiddenZoneGuard / PromptInjectionShield"]
        TG["text_guard：TextEditGuard"]
        PV["chunks_reflex.predictor：PredictiveVerifier（预测后效核验）"]
    end

    subgraph Exec["执行与恢复层：落地、防重与自愈"]
        DRV["drivers：DryRunDriver（默认）/ UIAInvokeDriver / Win32InputDriver / HybridDriver / AdaptiveInputDriver"]
        IDEM["idempotent_exec：IdempotentTransactionRunner / IdempotentExecutorWrapper"]
        REC["recovery：RecoveryEngine（R-L1 至 R-L5 预算熔断）"]
        SD["skill_distiller：SkillDistiller / MacroRunner"]
    end

    M["外部慢脑模型（可选）：providers / model_io（本地或云端 VLM，非必需）"]

    P --> H
    V --> H
    O --> H
    B --> R
    H --> R
    P --> WM
    WM --> M
    CH --> R
    R -->|含否定/歧义或陌生界面，升级慢思考| M
    M --> SGATE
    R -->|本地快反射 local_reflex| SGATE
    CH -->|命中已验证技能组块| IDEM
    SGATE --> TG
    SG -->|动作-状态摘要流，检出振荡或零进展则拦截/换策略| R
    FB -->|按下前重新读取最新 UIA 快照重绑 TargetRef| DRV
    SGATE --> FB
    CD -->|登记预期动作签名，屏蔽自致像素噪声| PV
    DRV --> PV
    PV --> IDEM
    IDEM -->|失败按类型进入分级恢复| REC
    REC -->|R-L1 重观察/重绑，R-L3 感知升级| H
    REC -->|R-L4 有界慢脑重规划（最多 2 次）| M
    PV -->|仅 L4/L5 验证通过轨迹晋升技能| SD
    SD --> CH
    PV --> WM
```

### 用一条主线串起「看 → 想 → 拦 → 点 → 验 → 记」

对照 `src/neurocu/runtime.py` 中 `NeuroCU.run_task(...)` 的真实循环，一次主闭环步骤按固定顺序执行：

1. **观测（`self.observe(...)`）**：默认调 `UIAProprioceptor.scan()` 只读拿当前窗口控件列表，再用 `build_text_only_packet` 或 `FovealPacker.build_packet` 组装 `ScreenPacket` 并更新 `SpatialWorldModel`。若调用方注入了自定义 `observe_fn`（如离线测试），直接用注入的观测。
2. **规划（`planner_callable(task, packet, self.history_text)`）**：把当前观测包和文字叙事历史交给规划器。规划器可以是外部 LLM/VLM，也可以是本地规则（`DualBrainRouter` 或演示规划器），返回 `MotorAction` 或字典列表。
3. **安全闸（`self.safety_gate.evaluate(...)`）**：在碰驱动之前先过 `SecurityGate`（内部组合审批令牌账本 `ApprovalLedger`、禁区守卫 `ForbiddenZoneGuard`、提示注入盾 `PromptInjectionShield`）。只要不是 `allow`（例如 `needs_approval` 或 `deny`），**立即停止本批后续动作（halt-on-blocked）**，返回带原因的 `blocked` 记录。
4. **发射时刻重绑（`self.binder.bind(action, snapshot_fn)`）**：动作即将下发驱动时，`FireTimeBinder` 现场调用一次 `_fire_snapshot` 拿最新 UIA 元素快照，把 `TargetRef` 解析成此刻的真实坐标；若目标丢失、禁用、歧义或落入禁区，返回非 `ok` 状态与 `point=None`，不调用驱动。
5. **执行与伴随放电**：重绑成功后，向 `SaccadicGate` 投递 `MotorSignal`（告诉扫视门「接下来这块区域的变化是我自己造成的」），然后调用 `self.driver.execute(exec_act, resolved_point=...)`。默认驱动是 `DryRunDriver`，只返回 `verdict="dry_run"`，绝不注入真实键鼠。
6. **验证、记账与沉淀**：若驱动结果不是 `dry_run` 且开启 `verify_after_execute`，调 `PredictiveVerifier.verify(...)` 检查预测后效（如 `text_present` 是否出现、`stable_bboxes` 是否被误改）；随后把时间账本写入 `TimeLedger`、把动作与结果写入文字叙事历史。通过验证的轨迹可进一步进入 `WorkingMemory` 与 `SkillChunkLibrary` / `skill_distiller` 形成长期经验与技能。

> **一个容易混淆的概念**：文档和代码里有两套「L1–L5」。`EvidenceLevel`（L1 已派发 → L5 业务证明）描述**动作完成到了哪一层证据**；`RecoveryEngine` 的恢复级别（`RecoveryLevel.L1_LOCAL_CORRECT` 到 `L5_HUMAN_TAKEOVER`，常写作 R-L1 至 R-L5）描述**失败后自愈动作做到哪一级**。两者同名不同义，写代码时分别用 `EvidenceLevel` 和 `recovery/types.py` 的 `RecoveryLevel` 表示，不要用裸数字互相比较。

---

## 2. 六大仿生根儿：理念 → 模块路径 → 真实类名 → 调用流程

NeuroCU 的灵魂是「模拟人类视觉神经和大脑的感觉—决策机制，且不能用工程补丁把它绕开」。下面六大根儿与主树真实模块一一对应。所有类名均已在对应源文件中核实存在。

### 根儿 1：中央凹视觉与扫视（Foveal Vision & Saccade）——看不清就凑近放大，暗底就反相

- **理念**：人眼只有中央凹 2° 范围是高分辨率，周边视野只给低清概览和显著性提示；大脑通过扫视把注视点移过去，扫视瞬间短暂抑制运动模糊。映射到工程上就是：**不要把一张压缩到糊掉的整屏大图硬塞给 VLM**，而是给「低清全局网格 + 少量原生高清 ROI + 紧凑 UIA 表」；文字看不清时在局部候选框上做放大、反相、二值化。
- **主树真实模块路径**：
  - `src/neurocu/vision/fovea_pack.py`（另有 `src/neurocu/vision/saliency.py`、`src/neurocu/vision/template_rebind.py`、`src/neurocu/vision/fusion.py`）
  - `src/neurocu/ocr/client.py` 与 `src/neurocu/ocr/grounding.py`（包入口 `src/neurocu/ocr/__init__.py`）
  - `src/neurocu/hybrid_router/router.py` 与 `src/neurocu/hybrid_router/enhance.py`（包入口 `src/neurocu/hybrid_router/__init__.py`）
- **核心真实类名**：`FovealPacker`、`build_text_only_packet`（函数）、`format_elements_table`（函数）、`WinRtOcrClient`、`OcrSideband`、`HybridGroundingRouter`。
- **一次调用流程说明**：
  - 给 VLM 的视觉包：`packer = FovealPacker(grid_step_pct=10)` → `packer.build_packet(elements, screen_arr, foreground_hwnd, foreground_title, focus_rois=..., max_crops=3, screen_origin=...)` 返回 `ScreenPacket`。其中 `foveal_crops` 保存最多 3 块原生分辨率 ROI 及映射元数据；`to_prompt_bundle(packet)` 把视觉包整理成给模型的提示结构。若模型在远处发现了目标但看不清，可输出 `ActionType.FOVEATE` 动作请求转移注视。多显示器场景注意把抓屏返回的 `screen_origin` 传进 `build_packet`（红队测试曾发现副屏负坐标偏移丢失导致点错主屏的问题，现已把 `screen_origin` 贯穿映射并修复）。
  - 三级文字定位：`router = HybridGroundingRouter(...)` → `router.ground(query, screen_png_bytes=..., role_hint="Button", context=...)` → 先查 `uia_provider`（Tier1 UIA，命中即返回，根本不拉起 OCR 的 PowerShell worker）→ 未命中走 Tier2 粗 OCR（并做像素墨迹带校验拦截假框）→ 仍未命中进入 Tier3 中央凹细看（候选词框邻域与 4×3 注意网格上做 2.5x/3x 放大、对比度拉伸、暗底反相、Otsu 二值化，再做**严格整行相等裁决**：`Save` 绝不命中 `Save As`）→ 最后把局部框用 floor/ceil 外包映射回屏幕物理像素。`WinRtOcrClient` 与 `OcrSideband`（LRU 缓存边带包）负责长驻 worker 生命周期与结果缓存，用完调 `router.close()` 释放。

### 根儿 2：背侧快反射与腹侧慢思考双通路 + 本体感觉（Dorsal / Ventral Pathways & Proprioception）

- **理念**：人不用低头看手也知道手指在哪（本体感觉）；「在哪里、怎么动」走快速的背侧通路，「这是什么意思、陌生情况怎么办」走较慢的腹侧语义通路。工程映射：**能用 UIA 属性读写解决的控件绝不点像素；明确唯一的本地指令走本地快反射（0 LLM token），含否定、条件或危险语义的指令绝不简化成快反射**。
- **主树真实模块路径**：
  - `src/neurocu/proprio/uia_win.py`、`src/neurocu/proprio/resolver.py`、`src/neurocu/proprio/world_model.py`（包入口 `src/neurocu/proprio/__init__.py`）
  - `src/neurocu/cognition/router.py`、`src/neurocu/cognition/binder.py`、`src/neurocu/cognition/contingency.py`（包入口 `src/neurocu/cognition/__init__.py`）
  - `src/neurocu/browser_cdp/cdp_client.py`、`src/neurocu/browser_cdp/locator.py`、`src/neurocu/browser_cdp/fusion.py`（包入口 `src/neurocu/browser_cdp/__init__.py`）
- **核心真实类名**：`UIAProprioceptor`、`TargetResolver`、`SpatialWorldModel`、`DualBrainRouter`、`RouteDecision`、`FireTimeBinder`、`BoundAction`、`ContingencyGraph`、`CdpClient`、`fuse_grounding`（函数）。
- **一次调用流程说明**：
  - 本体感觉只读扫描：`uia = UIAProprioceptor()` → `elements, active_hwnd = uia.scan(hwnd=目标句柄, max_nodes=1000, max_depth=12)` 通过纯 ctypes 调 UIA COM 只读拿控件矩形、名称、AutomationId、类型、可用状态。`TargetResolver` 内部有 8 槽 LRU 精确名称索引，`resolve_target(target, elements)` 对精确名称命中直接走缓存加速，模糊 miss 回退全量扫描保证结果一致。
  - 双脑路由决策：`router = DualBrainRouter()` → `decision = router.route(task, packet, history_items=...)` 返回 `RouteDecision`。若指令在候选表里唯一命中且不包含否定词/条件词/危险词缀，走 `local_reflex`（本地快反射产出基于 `TargetRef` 的动作，估算 0 LLM token）；若出现「不要点删除」这类否定或部分匹配有歧义，强制升级到慢脑通道，绝不把否定句截成肯定句去执行。
  - 发射时刻绑定：`binder = FireTimeBinder(forbidden_boxes=[...])` → `bound = binder.bind(action, snapshot_fn)`。`binder` 每次调用都现场执行一次 `snapshot_fn()` 取最新快照，不跨调用缓存坐标；解析成功返回深拷贝的新 `MotorAction`（刷新 `x/y` 为最新中心点，`status="ok"`），失败返回 `status` 为 `lost` / `ambiguous` / `unsafe` / `disabled` 且 `point=None` 的 `BoundAction`。
  - 浏览器结构化快通道：`browser_cdp` 用纯标准库实现 RFC6455 WebSocket（`WebSocketClient`）和 CDP 客户端（`CdpClient`），强制随机调试端口（拒绝固定常见调试端口如 9222），用 `query_dom_targets` 做 DOM 定位并通过 `fuse_grounding` 做 DOM/CDP/其他源的三源投票融合；`IsolatedTestBrowser` 管理独立用户数据目录的测试浏览器生命周期。

### 根儿 3：预测编码与伴随放电（Predictive Coding & Corollary Discharge）

- **理念**：大脑发运动指令时会同步发一份「传出副本」（corollary discharge / efference copy）告诉感觉皮层「这部分像素变化是我自己造成的，不用当成外部干扰报警」；同时大脑对动作结果有预期，只把「预测误差（surprise）」上报给高层。
- **主树真实模块路径**：
  - `src/neurocu/chunks_reflex/saccade.py`
  - `src/neurocu/chunks_reflex/predictor.py`
  - 包导出汇总见 `src/neurocu/chunks_reflex/__init__.py`
- **核心真实类名**：`SaccadicGate`、`MotorSignal`、`PredictiveVerifier`、`VerificationReport`。
- **一次调用流程说明**：
  - 伴随放电抑制自致噪声：在驱动执行前/同时构造 `MotorSignal(action_type=..., bbox=bound.resolved_bbox, timestamp_ms=...)` 调 `saccade_gate.post_motor(signal)` 登记预期区域。随后调用 `classify_frame(exafference_boxes=..., now_ms=..., critical_window_changed=False, prev_static_boxes=...)` 分类当前屏幕变化：预期区域内的自致像素变化在抑制窗内被压下，不触发打断；**预期区域外的外部突变照常放行**。若外部连续打断超过 `interrupt_budget`（默认 3 次），注意熔断器短暂熔断让慢脑把本轮推理做完，但发射前仍由 `FireTimeBinder` 复核目标本体；巨型覆盖弹窗（面积达阈值）可通过 `critical_window_changed` 或安全标志优先让路，不被熔断压住。
  - 预测后效核验：`verifier = PredictiveVerifier(business_proof_fn=...)` → `report = verifier.verify(action, result, packet_before, observe_fn)` 返回 `VerificationReport(passed, evidence_level, surprise, reason, ...)`。它轮询调用 `observe_fn()` 拿后续画面，检查 `action.expected` 里的 `text_present` / `text_gone` / `target_value` / `uia_name_changed_to` 与像素谓词 `change_bboxes`（应变化区域是否真变了）、`stable_bboxes`（禁区/保护区是否被误改）。语义谓词全满足即可低 surprise 收敛，不会被背景时钟或广告闪烁无限拖住；保护区被误改立即判失败并拉高 surprise。注意 `runtime.py` 默认对 `verdict == "dry_run"` 跳过像素收敛等待，避免 DryRun 空等超时。

### 根儿 4：基底神经节技能组块（Basal Ganglia Skill Chunks）——熟练后零模型回放

- **理念**：重复练习后，复杂动作序列被基底神经节压缩成「肌肉记忆」组块，只需少量参数调整即可复用，不必每次重新意识决策。
- **主树真实模块路径**：
  - `src/neurocu/chunks_reflex/chunks.py`（另有 `src/neurocu/chunks_reflex/reflex.py`）
  - `src/neurocu/skill_distiller/distiller.py`、`src/neurocu/skill_distiller/replay.py`、`src/neurocu/skill_distiller/slots.py`（公开导出见 `src/neurocu/skill_distiller/__init__.py`）
  - `src/neurocu/telemetry/compressor.py`
- **核心真实类名**：`SkillChunkLibrary`、`SkillRecord`、`SkillStep`、`SkillMatch`、`TrajectoryToSkillCompressor`、`SkillDistiller`、`MacroRunner`、`TraceStep`、`ElementSnapshot`。
- **一次调用流程说明**：
  - 技能库入库门槛：`SkillChunkLibrary(storage_dir=...)` 的 `record_success(task_text, app_fingerprint, steps, evidence_level)` 要求 `evidence_level` 达到晋升门槛（构造参数 `min_evidence_to_promote` 默认 4，即至少 L4 局部后置条件验证通过），对规范化 JSON 步骤算 SHA-256 去重并附 HMAC-SHA-256 完整性标签；文件被外部篡改时查询/回放会触发隔离，`revoke(skill_id)` 可显式吊销。
  - 裸轨迹蒸馏为参数化宏：`SkillDistiller(sensitive_terms=..., forbidden_terms=...)` 的 `distill(traces, name, slot_hints=...)` 把成功 `TraceStep` 序列转成 `SkillMacro`：裸像素坐标优先升级为 `automation_id` 或名称+祖先链的语义定位（`LocatorSpec`），并把金额、单号等易变输入抽取成参数槽位。
  - 安全回放：`runner = MacroRunner(executor)` → `runner.run(macro, slot_values, dry_run=True, approved=False)`。`validate_slot_values` 先校验参数槽位类型与取值安全；回放时逐步重新解析定位、剥离过期的裸 `x/y` 缓存（窗口移动后仍能按控件位置重定位），遇到敏感宏要求显式审批（`approved=True` 或执行器审批通道），连续失败触发熔断或吊销。注意 `MacroRunner.run` 和 `IdempotentTransactionRunner.run` 都有显式的 `dry_run` 参数——**第一次跑任何宏请务必先传 `dry_run=True`**。

### 根儿 5：L1–L5 证据阶梯与前额叶安全抑制（Evidence Ladder & Prefrontal Inhibition）

- **理念**：「手已经伸出去了」不等于「事办成了」；前额叶皮层对高风险冲动做抑制控制，确认授权与安全后才放行。工程映射：**不相信派发回执，只相信独立证据；默认不放行（DryRun + fail-closed 白名单）**。
- **主树真实模块路径**：
  - `src/neurocu/contracts.py`（`EvidenceLevel` 定义）
  - `src/neurocu/safety/approval.py`、`src/neurocu/safety/forbidden.py`、`src/neurocu/safety/gate.py`、`src/neurocu/safety/injection.py`（汇总导出见 `src/neurocu/safety/__init__.py`）
  - `src/neurocu/text_guard/engine.py`（公开导出见 `src/neurocu/text_guard/__init__.py`）
  - `src/neurocu/drivers/adaptive_input.py`（驱动汇总见 `src/neurocu/drivers/__init__.py`）
- **核心真实类名**：`EvidenceLevel`、`ApprovalLedger`、`ApprovalToken`、`ForbiddenZoneGuard`、`SecurityGate`、`PromptInjectionShield`、`TextEditGuard`、`EditIntent`、`TextBoxState`、`AdaptiveInputDriver`；驱动基类 `Driver`、`DryRunDriver`、`UIAInvokeDriver`、`Win32InputDriver`、`HybridDriver`。
- **一次调用流程说明**：
  - 组合安全闸：`SecurityGate(ledger, forbidden, shield)` 的 `evaluate(action, resolved_point=..., target_elements=..., active_focus_rect=..., current_roi_hash=..., context_tag=..., approval_token=..., current_exact_roi_hash=...)` 返回 `(decision, reason)` 二元组（如 `("allow", ...)`、`("needs_approval", ...)`、`("deny", ...)`）。内部依次执行：提示注入内容评估 → 禁区与焦点框检查 → 风险等级与令牌校验。
  - 密码学审批令牌防复用：`ApprovalLedger.issue_token(action, resolved_point, roi_hash, context_tag=..., ttl_ms=..., roi_exact_hash=...)` 用 HMAC-SHA-256 签发绑定动作摘要、坐标、ROI 哈希、父链上下文摘要、TTL 和随机 nonce 的 `ApprovalToken`；核销必须走 `verify_and_consume(...)` 原子消费（内部加锁，多线程抢同一个令牌只有一个成功，过期或动作/ROI 哈希不符直接拒绝）。`context_tag` 被纳入令牌签名后，针对普通「确定」按钮签发的令牌无法在危险父容器下的同名孪生按钮上复用。
  - 文本写入多通道验证与防覆盖：`drv = AdaptiveInputDriver(allow_real_input=True, allowed_title_prefixes=("我的测试窗口",), enable_hardware_fallback=False)` → `res = drv.set_text(main_hwnd, text, mode="append", edit_hwnd=edit_hwnd, confirm_overwrite=False, verify_fn=..., prefer_wm_char=...)`。内部先校验主窗口与所有目标 HWND 标题前缀是否在白名单内（不匹配 fail-closed 抛权限错误），再按 `UIA Value 设值 → WM_CHAR 消息注入（先点输入框中心建立 DOM 焦点，replace 模式先 Ctrl+A+Backspace 或 EM_SETSEL 精确选区）→ 可选硬件兜底（默认关）` 顺序尝试，**每个通道都执行后读回或 `verify_fn` 验证**，全失败返回 `verdict="failed"`。非空 `replace` 未传 `confirm_overwrite=True` 时被内置 `TextEditGuard` 直接拦截；`TextEditGuard.plan(TextBoxState, EditIntent)` 还能在不碰真实控件的情况下纯内存预演并返回 `{ok, blocked, reason, steps, simulated_value, warnings, ...}` 计划字典。

### 根儿 6：L1–L5 分级自愈恢复与幂等事务（Bounded Self-Healing & Idempotent Execution）

- **理念**：动作受阻时先本能微调（再看一眼、凑近一点），再清掉干扰，仍不行才重新思考；彻底失败或遇到危险时停止自动尝试、交还意识控制，绝不原地抽搐或重复提交。
- **主树真实模块路径**：
  - `src/neurocu/recovery/engine.py`、`src/neurocu/recovery/types.py`（包导出见 `src/neurocu/recovery/__init__.py`）
  - `src/neurocu/idempotent_exec/engine.py`、`src/neurocu/idempotent_exec/types.py`（包导出见 `src/neurocu/idempotent_exec/__init__.py`）
- **核心真实类名**：`RecoveryEngine`、`FailureObservation`、`RecoveryPlan`、`RecoveryLevel`、`FailureKind`、`IdempotentTransactionRunner`、`IdempotentExecutorWrapper`、`StepSpec`、`TxContext`（均已核实存在，并由各自包的 `__init__.py` 导出）。
- **一次调用流程说明**：
  - 分级恢复决策：上层在执行失败或后置条件不满足时构造 `FailureObservation(task_id, step_id, attempt_index, action_type, failure_kind, evidence_level_reached, expected_evidence, is_high_risk_action=..., is_sensitive_input=..., reversible_edit=..., requires_approval=..., ...)`（`failure_kind` 必须是 `FailureKind` 的合法值如 `no_effect`/`element_stale`/`occluded_by_dialog`/`wrong_focus`/`timeout`/`forbidden_blocked` 等），调 `plan = engine.decide(obs)` 得到 `RecoveryPlan`（字段含 `level`、`strategy`、`suggested_actions`、`rebind_target`、`need_slow_model`、`request_human`、`cooldown_ms`、`reason`），执行完恢复动作后调 `engine.record_outcome(task_id, step_id, plan, success, obs=...)` 记账反馈。
  - 五级恢复阶梯与硬预算：R-L1（`L1_LOCAL_CORRECT`）本地轻纠偏（等待、重观察、焦点轻点、重绑，零模型调用）→ R-L2（`L2_DIALOG_FOCUS`）安全弹窗清理（只发 Esc/Cancel/Close，绝不自动点 OK/Yes/Delete；只有危险确认键的弹窗直接升级）→ R-L3（`L3_DEEP_REBIND`）刷新 UIA/OCR/模板的深度重绑 → R-L4（`L4_SLOW_REPLAN`）最多 2 次慢模型重规划与仅针对明确可逆编辑的 `Ctrl+Z` → R-L5（`L5_HUMAN_TAKEOVER`）熔断转人工（`request_human=True`）。预算护栏默认 `max_local_attempts=4`、`max_slow_model_uses=2`、`max_total_failures=12`，冷却退避从 300ms 增长到上限 2400ms；禁区拦截、审批拒绝或敏感输入失败可直达 R-L5。
  - 幂等事务防重：`runner = IdempotentTransactionRunner(executor, rollback_on_failure=True, task_id=...)` → `runner.run(steps, ctx, dry_run=True)`（`steps` 为 `StepSpec` 可迭代对象，`ctx` 为 `TxContext`）。`StepSpec` 的构造字段包括 `step_id`、`action`、`precondition_probe`（前置状态探针）、`postcondition`（后置条件）、`max_attempts`（默认 3）、`reversible`（默认可逆）与补偿动作 `compensate`：执行前先跑前置探针，若目标状态已达成则跳过物理输入（`SKIP_ALREADY_DONE_BY_PROBE` 语义）；超时丢回执时复探状态确认已生效就不重发。`IdempotentExecutorWrapper` 在单次动作粒度上提供幂等键与去重窗口包装，两个类配合把「网络抖一下重发一次」导致的重复录入消灭在代码层。

### 两个正交的「前额叶与海马体」新组件（横向补充理解）

主树在六大根儿之外还合入了两个自包含子包，它们不改仿生骨架，而是把认知闭环的「监控」和「记忆」补齐：

- **前额叶停滞监控 `StagnationGuard`**（`src/neurocu/stagnation_guard/guard.py`，公开导出见 `src/neurocu/stagnation_guard/__init__.py`）：`RecoveryEngine` 处理的是 `ok=False` 的显式失败，但真实桌面 Agent 经常遇到「每次都返回成功，任务却在原地打转」。`StagnationGuard(config=StagnationConfig(...))` 接收 `StepObservation(action_type, target_key, text, state_digest, timestamp, ok)`，识别三类信号：`state_oscillation`（周期 2–3 的状态振荡环，排除正常单次「下一步/上一步」往返）、`repeated_identical_state`（窗口内相同动作指纹+状态摘要超阈值，坐标按 8px 桶量化容抖）、`state_digest_unchanged`（状态摘要持续不变超阈值）。返回 `StagnationVerdict(level="ok"|"warn"|"switch_strategy"|"halt_for_review", stagnant, reason_code, confidence, evidence, suggested_strategy)`。当 `state_digest=None`（没有状态摘要输入）时不会犯 `None == None` 误判，只按动作重复给低置信提示并标记 `state_digest_missing=True`；内部窗口只存 SHA-256 哈希与长度，绝不存明文 `text`。支持 `checkpoint()` / `restore()` 原子快照。
- **工作记忆与海马体情景检索 `WorkingMemory` / `EpisodicMemory`**（`src/neurocu/working_memory/store.py` 与 `src/neurocu/working_memory/retrieval.py`，公开导出见 `src/neurocu/working_memory/__init__.py`）：
  - `WorkingMemory(capacity=7, max_depth=5)`：`push_subgoal(title, meta, pinned)` / `pop_subgoal()` 维护子目标栈，`remember_step(action_type, target_summary, outcome, state_digest, pinned)` 记录最近动作窗口。`meta` 中命中敏感键名（含驼峰与嵌套字典键递归匹配 `password/token/api_key/secret` 等）的键值**在写入瞬间即丢弃**。满员时普通条目按内部逻辑序号 LRU 淘汰（受保护的 `pinned` 条目最后才淘汰），排序只依赖内部单调序号 `seq`，不怕系统时钟回拨。`snapshot()` / `restore(data)` 先做白名单与类型校验再整体替换引用，坏数据抛 `ValueError` 且原状态零污染。
  - `EpisodicMemory(clock=None, lesson_limit=120)`：`add_trace(trace_id, context_tags, ui_signature, goal, outcome, lesson, ...)` 存成功路径或失败教训，`retrieve(query_tags, query_ui_signature, goal, top_k, min_score)` 用 IDF 加权标签覆盖 + UI 特征匹配 + 目标文本重合的确定性公式打分，再乘以成败饱和调制（`n/(n+2)`）与时间衰减；同分按 id 字典序稳定排序。`record_feedback(trace_id, success)` 让用户/系统在使用经验后再反馈一次效果，形成经验质量闭环。
  - 与慢脑配合的入口是 `WorkingMemory.build_context_packet(max_steps=5, max_traces=3, episodic=episodic_obj, current_query_tags=..., goal=...)`：离线拼出 `{subgoal_path, recent_steps, experiences}` 结构，每条经验带 `score`、`caution`（避坑标志）与 `lesson` 文本，不需要任何 embedding 模型或向量数据库。

---

## 3. `src/neurocu/` 目录地图

下表覆盖 `src/neurocu/` 下的主要子包与关键入口文件，帮助你快速定位「某段逻辑该去哪改」。所有列出的文件路径均已核对真实存在。

| 子包 / 顶层模块 | 负责什么（职责边界） | 关键入口文件（仓库相对路径） | 代表类 / 函数（已核实） |
|---|---|---|---|
| `src/neurocu/` 根层 | 冻结契约、主运行时闭环、命令行入口与六模块纯内存演示 | `src/neurocu/contracts.py`、`src/neurocu/runtime.py`、`src/neurocu/cli.py`、`src/neurocu/__main__.py`、`src/neurocu/pipeline_demo.py` | `NeuroCU`、`NeuroRuntime`（别名）、`MotorAction`、`TargetRef`、`EvidenceLevel` |
| `proprio`（本体感觉） | ctypes UIA COM 只读扫描、控件查找与模式级联调用、空间世界模型、LRU 精确名称目标解析 | `src/neurocu/proprio/uia_win.py`、`src/neurocu/proprio/resolver.py`、`src/neurocu/proprio/world_model.py` | `UIAProprioceptor`、`TargetResolver`、`SpatialWorldModel` |
| `vision`（中央凹与视觉） | GDI 抓屏、显著性图、低清网格+原生 ROI 中央凹打包、模板重绑（无 cv2 自动 NumPy 回退）、遮挡融合、变化图集 | `src/neurocu/vision/screen_capture.py`、`src/neurocu/vision/fovea_pack.py`、`src/neurocu/vision/template_rebind.py` | `WinScreenCapture`、`FovealPacker`、`LocalTemplateRebinder` |
| `ocr`（离线文字识别） | WinRT OCR 长驻 PowerShell worker、LRU 边带缓存、整行严格 grounding 匹配 | `src/neurocu/ocr/client.py`、`src/neurocu/ocr/grounding.py`、`src/neurocu/ocr/sideband.py` | `WinRtOcrClient`、`OcrSideband` |
| `hybrid_router`（三级混合路由） | 三级定位状态机：Tier1 UIA → Tier2 粗 OCR（墨迹带校验）→ Tier3 中央凹增强；OCR 懒加载与预算止损 | `src/neurocu/hybrid_router/router.py`、`src/neurocu/hybrid_router/foveal_fallback.py`、`src/neurocu/hybrid_router/uia_provider.py`、`src/neurocu/hybrid_router/ocr_provider.py` | `HybridGroundingRouter` |
| `browser_cdp`（浏览器通道） | 纯标准库 WebSocket + CDP 客户端、DOM 定位与 CSS/物理坐标转换、三源融合、隔离测试浏览器会话管理 | `src/neurocu/browser_cdp/cdp_client.py`、`src/neurocu/browser_cdp/locator.py`、`src/neurocu/browser_cdp/fusion.py`、`src/neurocu/browser_cdp/browser_session.py` | `CdpClient`、`fuse_grounding`、`IsolatedTestBrowser` |
| `cognition`（认知与绑定） | 双脑快慢路由（含否定/危险语义拦截）、发射时刻火控重绑、应急条件图、目标消歧解析 | `src/neurocu/cognition/router.py`、`src/neurocu/cognition/binder.py`、`src/neurocu/cognition/resolver.py`、`src/neurocu/cognition/contingency.py` | `DualBrainRouter`、`FireTimeBinder`、`ContingencyGraph` |
| `chunks_reflex`（组块与反射） | 技能组块库（SHA-256 去重 + HMAC 完整性）、反射规则库、伴随放电扫视门、预测后效验证器 | `src/neurocu/chunks_reflex/chunks.py`、`src/neurocu/chunks_reflex/reflex.py`、`src/neurocu/chunks_reflex/saccade.py`、`src/neurocu/chunks_reflex/predictor.py` | `SkillChunkLibrary`、`ReflexLibrary`、`SaccadicGate`、`PredictiveVerifier` |
| `skill_distiller`（技能蒸馏） | 自包含纯标准库：从成功轨迹抽取语义定位与参数槽位生成 `SkillMacro`，零 LLM 参数化回放与审批门禁 | `src/neurocu/skill_distiller/distiller.py`、`src/neurocu/skill_distiller/replay.py`、`src/neurocu/skill_distiller/slots.py`、`src/neurocu/skill_distiller/schema.py` | `SkillDistiller`、`MacroRunner`、`validate_slot_values` |
| `drivers`（执行驱动） | 驱动基类与 `Driver.execute` 接口、默认 `DryRunDriver`、UIA 调用驱动、Win32 键鼠、混合路由驱动与多通道自适应写入驱动 | `src/neurocu/drivers/base.py`、`src/neurocu/drivers/dry_run.py`、`src/neurocu/drivers/uia_invoke.py`、`src/neurocu/drivers/win32_input.py`、`src/neurocu/drivers/router_driver.py`、`src/neurocu/drivers/adaptive_input.py` | `Driver`、`DryRunDriver`、`UIAInvokeDriver`、`AdaptiveInputDriver` |
| `safety`（前额叶安全） | HMAC 审批令牌账本、禁区与焦点守卫（含拖拽线段相交）、组合安全闸、提示注入盾与 ROI 像素哈希 | `src/neurocu/safety/gate.py`、`src/neurocu/safety/approval.py`、`src/neurocu/safety/forbidden.py`、`src/neurocu/safety/injection.py` | `SecurityGate`、`ApprovalLedger`、`ForbiddenZoneGuard`、`PromptInjectionShield` |
| `text_guard`（文本防呆） | 纯标准库、纯内存预演文本编辑计划：防非空误覆盖、防聊天框裸 Enter 发半截消息、密码框限制、长度预估与模拟自校验 | `src/neurocu/text_guard/engine.py`、`src/neurocu/text_guard/models.py` | `TextEditGuard`、`EditIntent`、`TextBoxState`、`simulate` |
| `form_filler`（表单防错） | 表单字段限定词防错匹配（如同名不同列输入框）、格式校验与「零提交」填写计划及模拟运行器 | `src/neurocu/form_filler/planner.py`、`src/neurocu/form_filler/matcher.py`、`src/neurocu/form_filler/formatter.py` | `SimulatedFormRunner` |
| `idempotent_exec`（幂等事务） | 前置探针幂等事务、丢回执复探防重、checkpoint 断点续跑、可逆步骤逆序补偿与单次动作幂等包装器 | `src/neurocu/idempotent_exec/engine.py`、`src/neurocu/idempotent_exec/types.py`、`src/neurocu/idempotent_exec/executor_protocol.py` | `IdempotentTransactionRunner`、`IdempotentExecutorWrapper` |
| `recovery`（分级自愈） | R-L1 至 R-L5 有界自愈状态机、连败/超时/预算护栏与恢复决策记录 | `src/neurocu/recovery/engine.py`、`src/neurocu/recovery/types.py` | `RecoveryEngine`、`FailureObservation` |
| `stagnation_guard`（停滞监控） | 动作指纹生成、状态振荡环检测、重复同态与零进展判定、分级抑制与质检点快照 | `src/neurocu/stagnation_guard/guard.py`、`src/neurocu/stagnation_guard/fingerprints.py` | `StagnationGuard`、`StagnationConfig`、`StepObservation` |
| `working_memory`（工作/情景记忆） | 容量受限子目标栈与动作窗口、敏感键入库即脱敏、确定性情景经验检索与反馈调制、原子快照恢复 | `src/neurocu/working_memory/store.py`、`src/neurocu/working_memory/retrieval.py`、`src/neurocu/working_memory/types.py` | `WorkingMemory`、`EpisodicMemory` |
| `model_io`（模型 IO 清洗） | 流式动作解析（SSE 首动作早解析）、模型输出 JSON 容错清洗与风险升级（剥离自报 L5 标签）、提示词构造、OpenAI 兼容客户端、本地启发式规划器 | `src/neurocu/model_io/stream_parser.py`、`src/neurocu/model_io/action_clean.py`、`src/neurocu/model_io/prompt_builder.py`、`src/neurocu/model_io/client.py`、`src/neurocu/model_io/heuristic_planner.py` | `LocalHeuristicPlanner` |
| `providers`（模型协议适配） | Anthropic / OpenAI / Gemini / UI-TARS / Qwen 开源 VLM 协议适配，统一坐标空间转换（`norm1000` 等） | `src/neurocu/providers/openai_adapter.py`、`src/neurocu/providers/anthropic_adapter.py`、`src/neurocu/providers/gemini_adapter.py`、`src/neurocu/providers/oss_vlm_adapter.py`、`src/neurocu/providers/coord_spaces.py` | `coord_spaces` 坐标转换函数 |
| `telemetry`（时间账本与录制） | 分步耗时时间账本、可选会话事件录制与回放、轨迹到技能组块的压缩器 | `src/neurocu/telemetry/ledger.py`、`src/neurocu/telemetry/recorder.py`、`src/neurocu/telemetry/replay.py`、`src/neurocu/telemetry/compressor.py` | `TimeLedger`、`SessionRecorder`、`TrajectoryToSkillCompressor` |
| `tracking`（多屏跟踪） | 多屏几何与负坐标映射、纯 Python 匈牙利匹配、α-β 轨迹滤波 | `src/neurocu/tracking/multimon.py`、`src/neurocu/tracking/hungarian.py`、`src/neurocu/tracking/tracker.py` | `AlphaBetaFilter` |
| `workspace_layout`（窗口布局） | 多屏工作区槽位布局规划与审计（纯内存计划，不直接搬窗口） | `src/neurocu/workspace_layout/engine.py`、`src/neurocu/workspace_layout/geometry.py` | `WorkspaceOrchestrator` |
| `sim` 与 `bench_v2`（离线仿真基准） | SimWorld 离线确定性仿真环境与场景；Bench v2 多臂配对抗索引漂移基准、统计检验（McNemar）与 CLI 入口 | `src/neurocu/sim/world.py`、`src/neurocu/sim/runtime.py`、`src/neurocu/bench_v2/run.py`、`src/neurocu/bench_v2/bench_runner.py` | `SimWorld`、`bench_v2` 运行器 |

> **包间依赖方向约定**：`contracts.py` 在最底层，不 import 上层业务模块。纯标准库自包含包（`skill_distiller`、`text_guard`、`working_memory`、`stagnation_guard`）刻意**不反向 import 主树重型模块、不联网、不拉子进程**，方便独立复用与单测；`runtime.py` 位于编排顶层，负责把这些部件组装起来。

---

## 4. 三次典型调用的最小代码骨架

> **运行前提**：在仓库根目录执行以下命令之一让 Python 找到 `neurocu` 包——
> - 免安装：PowerShell 执行 `$env:PYTHONPATH = "src"`（或 Bash 执行 `export PYTHONPATH=src`）；
> - 安装：执行 `python -m pip install -e .`。
>
> 下面三段代码全部在默认 DryRun 或纯内存状态下运行，**不会触碰真实鼠标键盘，也不会启动浏览器**。每段都可以直接复制保存为 `.py` 文件后用 `python -B your_script.py` 执行。

### 骨架一：安全文本写入——默认 DryRun + 非空覆盖防呆

适用场景：你想在自己的脚本里写一段文本到窗口控件，但要求默认只返回动作计划（DryRun），同时验证「非空文本框不确认就不允许覆盖」的安全规则。

```python
# -*- coding: utf-8 -*-
# 运行前提（在仓库根目录）：
#   PowerShell: $env:PYTHONPATH = "src"   （或先执行 pip install -e .）
#   然后: python -B demo_safe_text.py
# 安全性：AdaptiveInputDriver() 默认 allow_real_input=False，全程 DryRun，不发真实键鼠。

from neurocu.drivers.adaptive_input import AdaptiveInputDriver
from neurocu.text_guard import TextEditGuard, TextBoxState, EditIntent

# 1) 默认 DryRun：只生成尝试计划并返回 verdict="dry_run"，real_input_sent=False
drv = AdaptiveInputDriver()  # 等价于 AdaptiveInputDriver(allow_real_input=False)
res = drv.set_text(0, "追加内容", mode="append")
print("driver verdict:", res.verdict, "| status:", res.status,
      "| real_input_sent:", res.meta["real_input_sent"])
assert res.verdict == "dry_run" and res.meta["real_input_sent"] is False

# 2) 纯内存防覆盖预检：TextEditGuard 不连接真实控件，只在内存模拟框上算计划
guard = TextEditGuard()
box = TextBoxState(
    control_id="edit_demo",
    role="editor",
    current_value="原始草稿",
    selection_start=0,
    selection_end=0,
)
plan = guard.plan(box, EditIntent(mode="replace_all", text="全新内容"))
print("replace without confirm -> blocked:", plan["blocked"], "| reason:", plan["reason"])
assert plan["blocked"] is True
assert plan["reason"] == "overwrite_requires_confirmation"
```

如果确实需要对自己的测试窗口开启真实输入，必须**同时**传 `allow_real_input=True` 和非空 `allowed_title_prefixes`（如 `allowed_title_prefixes=("我的专用测试标题",)`），并只操作你自己刚创建、句柄归属明确的测试窗口；覆盖非空文本时必须显式传 `confirm_overwrite=True`（文本框场景还可参考仓库自带的严格隔离验收脚本 `scripts/verify_adaptive_notepad.py`）。

### 骨架二：主运行时最小闭环——观测注入 + 安全闸 + 发射时刻重绑 + 默认 DryRun

适用场景：理解 `NeuroCU` 主循环如何串起 `SecurityGate` → `FireTimeBinder` → `DryRunDriver` → 时间账本。这里通过 `observe_fn` 和 `snapshot_fn` 注入合成的 `UIElement` 快照，纯内存运行，不读真实前台窗口，也不依赖任何外部 LLM。

```python
# -*- coding: utf-8 -*-
# 运行前提（在仓库根目录）：
#   PowerShell: $env:PYTHONPATH = "src"   （或先执行 pip install -e .）
#   然后: python -B demo_runtime_loop.py
# 安全性：NeuroCU 未传 driver 时默认使用 DryRunDriver，real_input_sent=False。

import time
from neurocu.runtime import NeuroCU
from neurocu.contracts import (
    ActionType, BBox, MotorAction, ScreenPacket, TargetRef, UIElement,
)

# 构造一个合成控件：标题为“保存”的按钮，位于物理像素 (100, 50) 起 80x28 的矩形内
elems = [
    UIElement(
        index=1, name="保存", control_type="Button",
        bbox=BBox(100, 50, 80, 28), automation_id="btnSave",
    )
]

def fake_observe(hwnd=None, want_screenshot=False):
    """替代真实 UIA 扫描的内存观测函数（签名与 runtime 内部调用约定一致）。"""
    return ScreenPacket(
        width=1920, height=1080, frame_seq=1,
        timestamp_ms=time.time() * 1000.0,
        ui_elements=elems, foreground_title="DemoDoc",
    )

calls = {"n": 0}
def fake_planner(task, packet, history_text):
    """模拟规划器：第 1 步给出语义 TargetRef，第 2 步给出 done 终止循环。"""
    calls["n"] += 1
    if calls["n"] == 1:
        return [MotorAction(
            action_type=ActionType.CLICK,
            target=TargetRef.by_automation_id("btnSave"),
        )]
    return [MotorAction(action_type=ActionType.DONE)]

# 默认 driver=None -> 内部创建 DryRunDriver；snapshot_fn 供发射时刻重绑读取最新快照
rt = NeuroCU(
    observe_fn=fake_observe,
    snapshot_fn=lambda: (elems, 1920, 1080),
)
out = rt.run_task("保存文档", fake_planner, max_steps=5)

print("completed:", out["completed"], "| reason:", out["reason"])
for v in out["verdicts"]:
    print("verdict row:", v["type"], v["verdict"], "ok=", v["ok"])
assert out["completed"] is True and out["reason"] == "done"
assert out["steps_executed"] == 1
assert out["verdicts"][0]["verdict"] == "dry_run"  # 明确是 DryRun，未发真实输入
rt.close()
```

把 `fake_planner` 换成接外部模型的函数时，只需保持 `planner_callable(task, packet, history_text)` 的签名（或返回 `action`/`action_type` 字典列表，由 `_normalize_actions` 转 `MotorAction`）。模型输出中危险动作会被第 3 步的 `SecurityGate` 拦下并触发 `halt-on-blocked`；若想接入自己的慢模型适配，可参考 `src/neurocu/model_io/client.py` 与 `src/neurocu/model_io/action_clean.py` 清洗后再交给运行时。

### 骨架三：记忆经验检索与卡壳停滞监控——纯标准库零模型组合

适用场景：你的自动化脚本跑了几十步后开始「反复点同一个按钮但页面不动」，或者想把上一次同类任务的成功经验与避坑教训喂给慢脑。`WorkingMemory`、`EpisodicMemory`、`StagnationGuard` 全部只依赖标准库，离线毫秒级返回。

```python
# -*- coding: utf-8 -*-
# 运行前提（在仓库根目录）：
#   PowerShell: $env:PYTHONPATH = "src"   （或先执行 pip install -e .）
#   然后: python -B demo_memory_stagnation.py
# 安全性：纯内存、纯标准库、零模型调用、零网络访问，绝不触碰鼠标键盘。

from neurocu.working_memory import WorkingMemory, EpisodicMemory
from neurocu.stagnation_guard import StagnationGuard, StepObservation

# 1) 情景经验库：记录一条成功经验和一条避坑教训，并用反馈修正权重
ep = EpisodicMemory()
ep.add_trace("exp_1", ["报销", "表单"], goal="填写报销单",
             outcome="success", lesson="先核对税号再进入下一步")
ep.add_trace("exp_2", ["报销", "表单"], goal="填写报销单",
             outcome="failure", lesson="连续点击提交按钮会产生重复单据")
ep.record_feedback("exp_2", False)  # 负反馈会让避坑经验降权（若复用验证有效可再升权）

# 2) 工作记忆：维护子目标栈（敏感 meta 键如 api_key 会在入库瞬间被丢弃）
wm = WorkingMemory(capacity=7)
wm.push_subgoal("填写报销单", meta={"order_no": "PO-100", "api_key": "SENSITIVE"}, pinned=True)
wm.remember_step("set_text", "金额输入框", "dry_run")
packet = wm.build_context_packet(episodic=ep, current_query_tags=["报销"], goal="填写报销单")
print("subgoal path:", packet["subgoal_path"])
print("top experience lesson:", packet["experiences"][0]["lesson"])
# 敏感 api_key 已被脱敏，subgoal meta 快照与 context packet 中不会保留明文：
assert "SENSITIVE" not in repr(wm.snapshot())
assert "SENSITIVE" not in repr(packet)

# 3) 停滞监控：连续喂入「相同动作 + 相同状态摘要」，观察分级升级
sg = StagnationGuard()
levels = []
for i in range(5):
    verdict = sg.observe(StepObservation(
        action_type="click", target_key="提交按钮", state_digest="same_state",
    ))
    levels.append(verdict.level)
print("stagnation levels over 5 identical steps:", levels)
assert levels[-1] in ("switch_strategy", "halt_for_review")
```

---

## 5. 测试与质量门禁说明

### 5.1 运行 pytest：干净、无缓存、不污染源码目录

`pyproject.toml` 中已配置 `[tool.pytest.ini_options]`：`testpaths = ["tests"]`、`addopts = "-q"`。项目自带海量单元与集成测试（覆盖契约、驱动、中央凹、安全闸、红队回归等）。

推荐在仓库根目录用以下方式运行（PowerShell 与 Bash 两种写法都给出）：

```powershell
# PowerShell（Windows 推荐）：关闭字节码落盘，禁用 pytest 缓存目录
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m pytest tests -p no:cacheprovider

# 只跑你正在修改的某个子模块测试（示例）：
python -B -m pytest tests -p no:cacheprovider -k working_memory
```

```bash
# Bash：等价写法
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest tests -p no:cacheprovider
```

几点测试纪律（与仓库 `.gitignore` 和 README 约定一致）：

- **测试临时文件写到系统临时目录**：仓库测试统一把临时文件放在系统临时目录下的测试专用子目录里，不往源码目录写临时产物。你自己写新测试时也请用 pytest 的 `tmp_path` fixture，不要直接往包目录里 `open("out.txt", "w")`。
- **自测只能操作自己 spawn 的窗口**：涉及真实窗口驱动的测试，必须由测试脚本自己启动测试进程（例如自建独立记事本实例或 tkinter 测试窗口）并记录 PID/HWND，测试结束只关闭自己记录并核实归属的窗口，绝不关闭或点击用户当前正在使用的其他软件窗口。浏览器 CDP 测试用 `IsolatedTestBrowser` 隔离用户数据目录。
- **测试不需要真实模型 API Key**：默认测试套件面向离线/本地可跑设计；如果你新增了外部模型适配，请提供 mock/桩测试，不要让 CI 因为没有云端密钥而失败。

### 5.2 日常只读自检 CLI 与离线演示

仓库自带四个安全的命令行入口（见 `src/neurocu/cli.py` 与 `src/neurocu/pipeline_demo.py`）：

| 命令（在仓库根目录，先设 `PYTHONPATH=src` 或已 `pip install -e .`） | 做什么 | 安全保证 |
|---|---|---|
| `python -B -m neurocu doctor` | 输出 Python 版本、依赖包可用性、DPI 感知、UIA 只读扫描是否可用、默认驱动类型 | 默认 `DryRunDriver`，`real_input_sent: false`；只读不写 |
| `python -B -m neurocu scan --max 25` | 打印当前前台窗口前 25 条 UIA 控件紧凑表（index/类型/名称/enabled/bbox） | 纯 UIA 只读扫描，`real_input_sent: false` |
| `python -B -m neurocu dry-demo --task "保存"` | 用本地规则规划器跑「规划 → 安全闸 → 发射时刻重绑 → DryRun」闭环 | 强制 `DryRunDriver`，零真实点击 |
| `python -B -m neurocu.pipeline_demo` | 六模块端到端纯内存闭环演示（混合路由→防错表单→幂等→分级自愈→零模型宏回放→布局） | 默认纯内存、零真实输入，输出 JSON 显示 `real_input_sent: false` 与宏回放 `llm_calls_used` |

另外还有两个离线基准命令（衡量机制而非官方榜单）：

- `python -B -m neurocu.bench_v2.run --rounds 25`：运行自建 24 题多臂抗布局漂移配对仿真基准，结果写到系统临时目录下（**非 OSWorld 官方分数**）。
- 真实记事本安全写入验收脚本 `scripts/verify_adaptive_notepad.py`：会打开**它自己新建的独立记事本实例**做精确追加、未确认覆盖拦截、确认覆盖后磁盘字节核验，并在结束时只关闭本测试窗口（按窗口句柄/进程归属安全关闭，绝不粗暴 `taskkill` 所有记事本）。运行前请确保你没有正在编辑且同名冲突的重要未保存记事本文件。

### 5.3 发布前隐私扫描：`scripts/release_privacy_scan.py`

公开发布仓库在 `scripts/` 目录下提供隐私与目录洁净度扫描脚本 `scripts/release_privacy_scan.py`（与公开仓库 README「离线基准与隐私自检脚本」一节给出的命令一致）。

```powershell
python -B scripts/release_privacy_scan.py
```

这个脚本做了什么（已阅读其源码确认行为）：

1. **扫描内容**：递归扫描仓库根目录下所有文本文件（跳过二进制文件），检查一组用字符串拼接构造的禁用模式——包括本机个人绝对路径前缀、个人用户名标识、内部私有参考目录名、内部任务目录名等；命中任何一项即记入报告。
2. **同时检查违禁目录名**：除了文本匹配，它还检查仓库树中是否存在 `__pycache__`、`.pytest_cache` 等严禁发布的目录名，存在即判不合格。
3. **防自匹配设计**：黑名单字符串在脚本里通过拼接生成，并且扫描时显式排除脚本自身（`SELF_REL`）与输出报告 `privacy_scan_report.json`，避免黑名单字面量把自己误判成违规。
4. **产物与退出码**：在仓库根目录写出 `privacy_scan_report.json`（报告只记录命中的模式索引和文件路径，不复制泄露原文），**0 命中且无违禁目录时返回退出码 0，否则返回 1**。提交 PR 或打包发布前务必跑到退出码 0。

### 5.4 为什么不写 `__pycache__`：从字节码原理到隐私红线

很多 Python 开发者好奇：为什么项目反复强调 `-B` 和 `PYTHONDONTWRITEBYTECODE=1`，连测试都要 `-p no:cacheprovider`？

1. **`.pyc` 会内嵌本机源文件路径**：CPython 编译出的 `.pyc` 字节码文件里，代码对象的 `co_filename` 字段默认保存的是编译时源文件的完整路径字符串。如果你的源码放在带个人用户名或私人目录名的文件夹里，这些 `.pyc` 一旦被打进发布压缩包，就等于把本机个人目录信息嵌进了二进制里（而且隐私文本扫描器默认跳过二进制，事后很难察觉）。
2. **缓存目录污染仓库洁净度**：默认情况下 `import neurocu` 会在每个子包下生成 `__pycache__/`，跑 `pytest` 会生成 `.pytest_cache/`。`.gitignore` 里已经忽略了 `__pycache__/`、`*.pyc` 和 `.pytest_cache/`，但打包工具直接拷贝目录时容易把它们一起带进发布包——这正是 `scripts/release_privacy_scan.py` 把 `__pycache__` 和 `.pytest_cache` 列入违禁目录名的原因。
3. **避免陈旧字节码误导排障**：仓库源码迭代很快，跨分支切换时残留的 `.pyc` 偶尔会让开发者怀疑「我改了代码怎么没生效」。养成用 `python -B` 跑测试和演示的习惯，可以让源码树始终保持纯文本 `.py` 干净状态，排障所见即所得。

---

## 6. 二次开发：如何新增模块或接入新模型而不破坏仿生根儿

如果你准备给 NeuroCU 贡献新能力（例如新的驱动通道、新的视觉 grounding 源、新的记忆索引或外部模型适配），推荐按以下顺序动手：

1. **先判断归属层，不要跨层乱 import**：是感知问题就放进感知侧（`vision` / `ocr` / `hybrid_router` / `proprio`），是执行问题就实现 `src/neurocu/drivers/base.py` 的 `Driver` 接口（核心是 `execute(self, action: MotorAction, resolved_point: Optional[Point] = None)`），是安全拦截就挂进 `safety` 或 `text_guard`，是失败后恢复就扩展 `recovery` 而不是在执行器里写裸 `while True: retry()`。避免为了让代码「跑通」绕开 `FireTimeBinder` 直接对裸 `(x, y)` 盲发点击——那是项目明令反对的退化方向。
2. **契约用 `contracts.py`，签名先核对再写**：类型标注用仓库统一的 `from __future__ import annotations` 风格（源码多数文件首行即有），参数与返回值优先用 `MotorAction` / `MotorResult` / `UIElement` / `TargetRef`，不要自定义互相不兼容的临时字典协议。
3. **默认 DryRun 是硬约束**：任何新驱动构造函数默认参数必须是 `allow_real_input: bool = False`；`__init__` 里只做参数记录和纯内存初始化，**不要在构造对象时就连真鼠标键盘、拉起外部进程或发网络请求**（`UIAProprioceptor` 等重资源对象按需懒加载）。对外返回结果里明确标记 `real_input_sent` 与 `verdict`。
4. **纯标准库模块尽量零外部依赖**：像 `working_memory`、`stagnation_guard`、`skill_distiller`、`text_guard` 那样，核心算法模块只用 Python 标准库 + `numpy`/`Pillow` 基础栈（除非放入可选 extras 并做优雅降级），保证离线环境、`pytest` 无 GPU 环境下都能直接测试。第三方可选库（如 `cv2`、`win32gui`）在导入失败时要有明确的降级路径或清晰报错。
5. **给新模块配齐测试并跑全量回归**：每个新模块在 `tests/` 下新增对应 `test_*.py`，覆盖正常路径 + 边界异常（空列表、`None`、非有限坐标 NaN/Inf、负坐标副屏、重复并发调用）+ DryRun 安全断言。提交前按第 5.1 节命令跑全量测试，再跑 `python -B scripts/release_privacy_scan.py` 确认隐私扫描退出码为 0。更完整的分支、提交信息、PR 检查清单与安全报告流程见同仓库的贡献指南（`CONTRIBUTING.md`）。

### 六个新手最容易踩的工程坑（提前打预防针）

- **坑 1：把 `BBox` 当成 `[x1, y1, x2, y2]` 构造**：`BBox(x, y, w, h)` 后两个参数是宽高！只有 `to_list()` 和像素谓词输入适配才使用 `[x1, y1, x2, y2]`。混用会导致宽度算成几千像素或禁区相交误判。
- **坑 2：忘记多显示器负坐标与 `screen_origin`**：主显示器左上不一定是 `(0, 0)`，左侧扩展屏 `x` 可能为负（如 `-1920`）。处理中央凹裁剪图上的局部坐标时，必须走 `crop_point_to_screen` / `crop_norm1000_to_screen` 这类已含偏移换算的函数，不要自己在局部图上写死加 `(0, 0)`。
- **坑 3：把 UIA `SetValue` 成功当成前端框架状态已更新**：在 Chromium/Electron + React/Vue 受控输入框上，UIA `ValuePattern.SetValue` 能改掉 DOM 文本，但可能不触发前端监听事件，出现「框里有字、发送按钮还是灰的」。聊天/受控输入场景用 `AdaptiveInputDriver.set_text(..., prefer_wm_char=True)` 走真实键盘消息通道，并配置 `verify_timeout_s` 给异步渲染留出轮询窗口，同时避免过早重试造成重复点击。
- **坑 4：每次调用都重新拉起 OCR 或真实扫描，以为延迟本该那么高**：`HybridGroundingRouter` 的 OCR worker 冷启动（PowerShell + WinRT 初始化）是百毫秒到秒级的一次性成本，所以设计成懒加载 + 长驻复用；`TargetResolver` 的 LRU 索引也是复用实例才生效。把这些对象放在循环里每次 `new` 一次，等于自己放弃了缓存加速。用完长驻路由记得调 `close()` 释放子进程。
- **坑 5：把恢复级别当证据级别写进日志**：`EvidenceLevel.L5_BUSINESS_VERIFIED` 代表有独立业务证明（如磁盘哈希），而 `RecoveryLevel.L5_HUMAN_TAKEOVER` 代表已经熔断转人工——一个是好消息终点，一个是止损终点，含义天差地别。
- **坑 6：审批令牌签发与核销时上下文参数不一致**：调用 `ApprovalLedger.issue_token` 时传了 `context_tag`（或 `roi_exact_hash`），调 `verify_and_consume` 时却漏传或用归一化不同的字符串，会因哈希不匹配导致令牌失效。使用 `SecurityGate` 时留意 `effective_context_tag` 的归一化规则，保证两端传入一致的上下文标识。

---

*祝你阅读顺利。理解 NeuroCU 的最好方式，是先跑通第 4 节的三段骨架，再打开 `src/neurocu/runtime.py` 对照 `run_task` 的一百多行主循环读一遍——源码里的注释和契约比任何文档都精确。*

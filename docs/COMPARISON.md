# NeuroCU 与主流 Computer Use 方案深度对比

> **文档性质**：公开技术横向对比与工程借鉴笔记，面向正在选型 Computer Use 方案的开发者、自动化工程师与安全评审人员。
> **资料核实日期**：2027-01-01（竞品公开页面、官方接口文档、GitHub LICENSE 与模型说明均在该日期前实际查阅核实）。
> **项目仓库**：NeuroCU 开源仓库为 [../README.md](../README.md)，采用 Apache-2.0 许可证。本文与仓库根目录 README 的精简对比口径一致，并对维度、证据来源和边界做了大幅展开。
> **阅读提醒**：本文不使用绝对化宣传用语，不贬低任何同行方案。KimiCU 是 Kimi Code 生态中优秀的本机实时桌面操控插件，NeuroCU 在其工程思路启发下（安全白名单、默认谨慎放行、真实键鼠与结构化通道兜底等）发展出仿生大脑认知层扩展。两者在设计层级上高度互补，而非非此即彼的替代关系。

---

## 1. 对比维度说明与诚实声明

### 1.1 为什么 Computer Use 不能只看单一 OSWorld 分数

OSWorld 等基准把「给一个自然语言任务，在真实操作系统里完成它」压缩成一个成功率百分比，这对衡量端到端能力非常有价值；但如果脱离评测条件直接拿两个百分比拼大小，很容易得出误导性结论。主要原因如下：

1. **底座模型版本与推理配置不同**：同名方案背后可能是不同时期的模型检查点。以官方公开数字为例，Anthropic 在 2024-10-22 发布 computer use 公测时，Claude 3.5 Sonnet 在 OSWorld 截图类别（screenshot-only）报告 14.9%，而在允许更多步数完成任务的条件下报告 22.0% [5]。OpenAI 在 CUA 发布页报告 38.1% 的 OSWorld 成功率，同时明确指出存在 test-time scaling（允许步数越多，成功率越高），并给出人类基线 72.4% [1]。
2. **最大步数预算直接改变成绩**：ByteDance UI-TARS 官方仓库的对比表把步数写进了表头——UI-TARS-1.5 在 OSWorld **100 步**预算下为 **42.5**，而同表引用 OpenAI CUA 的 **38.1** 特别标注了对应 **200 step**（同表另列 100 步口径的 CUA 数值为 36.4，Claude 3.7 为 28）[8]。这说明「42.5 对 38.1」并不是同一预算下的直接对照。
3. **开源权重版本与完整研究模型版本不同**：同一模型家族里，开放下载的中小尺寸权重与完整规模模型成绩可能相差明显。UI-TARS 官方仓库同一张表显示：OSWorld 上 UI-TARS-72B-DPO 为 24.6、开源 UI-TARS-1.5-7B 为 27.5、完整 UI-TARS-1.5 为 42.5 [8]。选型时若只看家族宣传数字、实际下载 7B 权重部署，预期会落空。
4. **截图分辨率、缩放与坐标空间不同**：模型看到的截图可能被压缩到长边约 1568 像素或固定 1280×720，也可能以原始分辨率回传；坐标有的用截图像素、有的用 0–1000 归一化、有的用 0–1 相对小数。缩略图上的小字（12px 级）糊掉后，模型再聪明也点不准，这一点在 Anthropic 官方文档关于坐标缩放与 `zoom` 的说明中也被反复强调 [6]。
5. **感知与动作权限不同**：「仅截图 + 鼠标键盘」与「允许辅助功能树/DOM/终端命令」是不同难度的考试。CUA 官方强调统一用像素、虚拟鼠标键盘交互、不依赖 OS/Web 专用 API [1]；Anthropic 则把 `computer` 与 `bash`、文本编辑器工具搭配使用 [6]；Windows 原生方案（如 UFO、KimiCU、NeuroCU）还会使用 UIA 控件树。把这些结果混在一张分数表里，掩盖了通道差异。
6. **评测集版本、评分器与运行环境不同**：OSWorld 原版与后续修订版任务集、在线网站类基准（WebVoyager 测真实在线网站，WebArena 测自托管离线站点 [1]）稳定性不同；跑在 Ubuntu 虚拟显示（Xvfb）里的 Linux 应用，与操作 Windows 原生 Win32/WPF/Electron 客户端，控件可访问性和输入注入限制完全不同。
7. **「单次任务成功率」不等于「生产可用性」**：一个系统在 50–100 步预算里蒙对一次任务的比例是 40%，并不意味着它能安全地每天跑一万次报销单——因为剩余未成功的部分如果表现为重复提交、覆盖原文或误删，工程代价可能远高于一次失败本身。

**NeuroCU 的基准声明**：截至 2027-01-01，NeuroCU **尚未在 OSWorld / WindowsAgentArena 官方评测环境中跑出官方榜单分数**，本文不编造这类分数。文中提到 NeuroCU 的数字时，均明确标注为「特定本机实测」或「自建离线仿真协议」，例如主树单元测试通过数、自建 Bench v2 抗索引漂移仿真、合成 UI 图 OCR 命中率等，它们衡量的是特定机制（如抗坐标漂移、语义重绑、路由延迟），不代表通用 LLM 在开放桌面任务上的端到端成功率 [22]。

### 1.2 来源分级、核实口径与八个对比维度

本文事实来源分三级，正文用 `[n]` 编号对应第 6 节完整 URL：

- **A 级（一手官方定义）**：官方 GitHub 仓库 `LICENSE` 文件、官方开发者文档、官方产品/发布博客、随官方插件分发的接口契约文档（如 KimiCU 插件的 `SKILL.md` 与 `references/api.md` / `references/repl.md`）。功能、接口、安全机制与开源协议以 A 级为准。
- **B 级（官方研究材料）**：官方论文（arXiv、ACL Anthology）与官方系统卡（System Card），用于补充模型规模、训练方法与公开基准测试条件。
- **不采用来源**：未标注测试条件的自媒体跑分截图、无法回溯官方原文的二手转述数字。凡本次核实未能在官方一手页面确认的精确跑分（例如 OS-Atlas、UFO 的跨版本统一 OSWorld 数字），本文宁可写「官方未公布统一可比口径」或指向原始评测表，也不填估算值。

全文统一按以下八个维度描述每个方案：

1. **感知输入**：截图、可访问性树（Windows UIA 或 Linux/浏览器 A11y）、DOM/CDP，还是多源混合。
2. **动作空间**：纯像素坐标鼠标键盘，还是 `element_index` / UIA 原生模式 / DOM / API 与坐标混合。
3. **安全闸、权限审批与默认 DryRun**：是否默认不真实注入输入；是否有窗口/站点白名单、人工确认令牌、危险动作审批、防注入与遮挡保护，以及这些保护是在模型提示层还是代码执行层强制。
4. **内置工作记忆或经验学习机制**：特指**官方仓库/运行时代码内置**的确定性状态或经验组件（工作记忆栈、情景经验检索、技能库、停滞监控），而不是「把历史消息塞进 LLM 上下文窗口」或「把变量存在会话里」。
5. **零 LLM 规则回放模式**：已经跑通或人工编写的流程，能否在不逐步调 LLM 推理的情况下由代码直接回放，以及回放时是否重新校验目标位置。
6. **部署依赖与隐私边界**：模型在云端还是本地；截图是否离开本机发送到第三方 API；沙箱由谁搭建与维护。
7. **开源协议**：代码、模型权重、托管 API 分开说明，以官方仓库 `LICENSE` 与官网条款为准。
8. **适合场景**：这个方案在其设计目标下最擅长什么。

---

## 2. 总览对比分表

为避免超宽表格在 GitHub 页面上挤压变形，下表拆成「感知与动作」「认知与安全」「部署与许可」三张分表。行覆盖 **NeuroCU**、**KimiCU**、**OpenAI CUA / Operator**、**Anthropic Computer Use**、**ByteDance UI-TARS**（含 UI-TARS 桌面版生态）、**OS-Atlas**、**SeeClick** 以及补充的开源框架代表 **Microsoft UFO**。

### 表 A：感知与动作能力对照表（7 列）

| 方案 | 感知输入 | 动作空间 | 定位与抗漂移机制 | 视觉细看 / Grounding 特点 | 平台与界面覆盖 | 典型强项 |
|---|---|---|---|---|---|---|
| **NeuroCU** | UIA 本体感觉 + 屏幕截图 + WinRT OCR + 浏览器 CDP DOM 混合 | 混合：UIA Invoke/ValuePattern/SelectionItem 优先，窗口消息 `WM_CHAR`，可选硬件键鼠兜底（默认关）；语义 `TargetRef` | `TargetRef` + `FireTimeBinder` 发射时刻实时重绑，丢失/禁用/遮挡/歧义时返回空点拒点；三级路由 UIA→粗 OCR→中央凹 | `FovealPacker` 低清全局网格 + ≤3 原生高清 ROI + Top-K UIA 表；中央凹 OCR 放大/反相/Otsu 严格整行裁决 [22] | 深度支持 Windows 原生与 Electron/Chromium（CDP 隔离会话）；Linux/macOS 驱动未实现 | 0 token UIA 快通道、窗口移动后语义重绑、盲区按需细看 |
| **KimiCU** | `get_window_state` 同时返回窗口截图（默认 JPEG、可指定 PNG）与格式化 UIA 文本树 `.tree`（含 `[element_index]`）及焦点行 [23] | 混合：`element_index` 或 `screenshotId`+像素 `x/y` 二选一点击；`type_text` 剪贴板粘贴、`press_key` 物理键、`set_value` 走 UIA Value/RangeValue、`perform_secondary_action` 走 invoke/toggle/focus 等原生模式 | 索引基于当次观测快照，界面变化后要求重新观测；文档明示 UIA bounds 与截图冲突时以截图为准，旧索引不可沿用 [23] | 模型直接消费窗口截图与无障碍文本；可由模型选择小范围坐标输入，但无内置 OCR 增强引擎 | Windows 插件与 macOS 官方插件双线；Windows 要求 Win10 1903+ 交互式会话，桌面 Shell 窗口被排除 [20][23] | 即插即用、JS 内过滤无障碍树与持久状态编排、指针平滑移动保持悬停菜单 |
| **OpenAI CUA / Operator** | 原始截图像素输入模型上下文，配合历史截图与动作轨迹推理 [1] | 虚拟鼠标键盘（点击、滚动、输入等）；当前 API 支持 `computer` 结构化动作与代码执行（PyAutoGUI/Playwright 代码）双路径 [3] | 模型在每一步重看截图自行推理下一步坐标，无外部语义重绑契约要求 | 端到端 CUA 模型将视觉编码与动作 grounding 训练进权重 | Operator 首发面向云端浏览器虚拟环境；API 允许开发者接入自管浏览器/桌面或合作方托管环境 [1][3] | 端到端视觉泛化、云端浏览器托管与生态整合 |
| **Anthropic Computer Use** | 全屏截图 + 区域 `zoom` 高清截图，由应用侧作为 `tool_result` 回传 [6] | 当前 `computer_toolset_20260801` 含 17 个成员工具（`screenshot`/`zoom`/`left_click`/`type`/`key`/`scroll`/`left_click_drag` 等），输出截图像素坐标，应用自行映射执行 [6] | 纯坐标输出，靠模型重截图核对；官方建议批量动作失败即停并在下一轮重新规划 [6] | 内建 `zoom` 区域原分辨率细看；模型按返回的全屏截图像素空间输出坐标（放大局部图也不改变坐标系） | 环境由开发者自管；官方参考实现为 Linux Docker（Xvfb + Mutter + Tint2 + Firefox/LibreOffice）[6] | 工具规范清晰、坐标系约定严谨、模型推理与屏幕验证闭环 |
| **ByteDance UI-TARS / 1.5** | 屏幕截图视觉输入（原生 VLM 路线）[8][10] | 统一动作空间文本输出（`click`/`drag`/`hotkey`/`type` 等），`ui_tars` 包解析为结构化动作并转 PyAutoGUI 代码；桌面版提供本地/远程 computer 与 browser operator [8][12] | 每次模型推理重算坐标；`factor=1000` 或 Qwen2.5-VL 绝对坐标映射回原图分辨率（官方专门给出坐标处理指南）[8] | 专门的 GUI grounding 训练，UI-TARS-1.5 官方报告 ScreenSpot-V2 94.2%、ScreenSpotPro 61.6%（模型评测口径）[8] | 模型跨 Windows/macOS/Linux/Android/游戏；桌面版基于 Node/nut.js 等在宿主电脑执行 [8][12] | 开源权重视觉 grounding 精度、跨平台纯截图泛化 |
| **OS-Atlas** | 单张 UI 截图（任意尺寸输入，4B 走动态切块预处理，7B 走 Qwen2-VL 处理链）[13] | **纯 grounding 动作模型**：输出元素中心点或边界框（bbox），本身不是完整键鼠运行时 [13] | 模型单次前向给出坐标；抗漂移需要外层 Agent 框架每次重新调用模型 | 输出 0–1000 相对坐标的点或 `(x1,y1),(x2,y2)` 框；专注「指令 → 元素位置」[13] | 模型本身跨平台（训练数据覆盖桌面、Web、移动端），执行环境由调用方提供 [13][14] | 轻量可本地部署的专用 grounding 基座（4B/7B） |
| **SeeClick** | UI 截图 + 文本指令（基于 Qwen-VL 的 LVLM）[15][16] | **纯视觉定位/基础 GUI 预测**：输出 `(x, y)` 点或 `(left, top, right, bottom)` 框，数值为 `[0,1]` 相对宽高比例 [15] | 每次重跑模型推理得到新坐标；配套仓库提供下游 agent 任务评测代码 | GUI grounding 预训练（含从 Common Crawl 自动采集 Web 语料），主打提升 grounding 后带动下游任务 | 模型跨移动端/桌面/Web；推理依赖 PyTorch + Transformers + CUDA 级算力 | 早期代表性开源 grounding 工作与公开 ScreenSpot 基准 |
| **Microsoft UFO** | Windows UIA 控件信息 + 应用截图多源混合 [17][18] | 混合 GUI（鼠标键盘控件交互）+ API / 脚本动作；UFO³ 扩展为基于 DAG 的多设备任务编排 [17] | 依赖 UIA 控件标识与模型视觉双重定位；层级规划拆解子目标后逐控件执行 | 结合 UIA 树筛选可交互控件，减少纯像素搜索范围 | UFO / UFO² 专注 Windows 桌面深度集成；UFO³ Galaxy 扩展跨设备编排 [17] | Windows 深度集成、HostAgent/AppAgent 分层与 API+GUI 混合 |

### 表 B：认知与安全特性对照表（7 列）

| 方案 | 默认 DryRun（代码级默认不真发） | 安全闸与权限审批机制 | 动作后验证与证据机制 | 内置工作记忆 / 经验学习组件 | 零 LLM 规则回放 | 自愈与防死循环机制 |
|---|---|---|---|---|---|---|
| **NeuroCU** | **有**：默认 `DryRunDriver` / `allow_real_input=False`，返回 `real_input_sent=False` [22] | L1–L5 证据阶梯剥离模型自报标签；`ApprovalLedger` HMAC 令牌绑定动作摘要/坐标/ROI 哈希/父链上下文/TTL/nonce 原子核销；窗口标题前缀白名单 fail-closed；禁区守卫绑定键盘实时焦点框；`text_guard` 防非空覆盖；提示注入盾 [22] | 强制写后读回（UIA/窗口消息）；`PredictiveVerifier` 核验 `text_present`/`target_value`/`change_bboxes`/`stable_bboxes`；L5 需独立业务回调证明 | **有**：`WorkingMemory`（容量受限子目标栈+脱敏）、`EpisodicMemory`（经验检索与反馈调制）、`StagnationGuard`（振荡/重复/零进展检测）均为纯标准库离线组件 [22] | **有**：`SkillChunkLibrary`（仅收 L4/L5 轨迹，HMAC 防篡改）与 `skill_distiller` 参数槽位宏回放，发射时仍重绑坐标，实测 `llm_calls_used=0` | `RecoveryEngine` R-L1~R-L5 有界自愈（安全弹窗只点 Esc/Cancel/Close，不自动点 OK/Delete），预算耗尽转人工；`idempotent_exec` 前置探针防重复写入 [22] |
| **KimiCU** | 官方接口以真实派发工具为主，未见运行时默认 DryRun 开关（DryRun 不是其定位）[23] | 代码/运行时层有实打实的护栏：拦截对受保护终端（CMD/PowerShell/Windows Terminal 等）输入、拒绝 Win/Meta 组合键、排除系统桌面壳窗口、遮挡目标报告阻挡窗口并拒点、`computer_use_busy` 单会话输入租约防并发抢鼠标、物理 Esc 终止整轮、管理员模式只能由人在面板手动切换并经 UAC [23][24] | 官方文档明确：输入方法 resolve 为 `undefined`，返回成功代表**已派发（dispatch）**而非应用已接受；`toggle` 检查前后选中态并报告未确认结果；其余需模型重新观测核验 [23][24] | 公开接口文档未见内置经验记忆库；持久 JS 内核可保存变量、函数与进度游标，但属会话级脚本状态（超时销毁 worker 或 `js_reset` 后丢失）[24] | **部分支持**：可在持久 JS cell 中直接运行预先写好的确定性函数/顺序批次（固定轨迹不必每步再问模型），但没有语义目标重绑技能库 [23][24] | 依赖上层模型观察重试；文档给出 Esc 中断、超时后不盲目重放已完成步骤、输入租约冲突 `recovery_hint` 等操作纪律 [23][24] |
| **OpenAI CUA / Operator** | 模型/服务形态非 DryRun 驱动器；提供沙箱与接管模式 | 模型层拒绝训练 + 站点黑名单 + 实时审核器；副作用动作（下单、发邮件、输登录信息、CAPTCHA）请求用户确认；敏感网站 Watch mode 要求用户在场监督；监控模型检测可疑内容可暂停 [1][2]；当前 SDK 有 `pending_safety_checks` 与 `before_action` 审批回调 [3] | 模型在下一轮截图里自行判断结果；当前官方示例要求 driver 在动作前二次核对允许范围并在结束后检查业务 DOM 状态 [3] | 未见运行时内置确定性经验库；模型上下文保存历史截图与思维链（链式思考跨步自我纠偏）[1] | 代码执行路径下，已生成的脚本可在沙箱内重复运行；非内置语义技能库 | 模型链式思考内自我纠错 + 沙箱隔离限制爆炸半径 [1][3] |
| **Anthropic Computer Use** | 无工具级 DryRun；由开发者在应用执行层自行实现审批与拦截 [6] | 模型提示注入抗性训练 + API 侧提示注入分类器扫描工具返回内容（触发时引导模型确认指令来源）；官方强烈建议 Docker/VM 沙箱隔离、人工确认高后果动作，分类器误报场景可联系客服关闭但官方提示风险 [6] | 官方建议批量动作以 `screenshot` 收尾并在 `tool_result` 回传；失败块返回 `is_error: true`，后续同批未执行动作统一回固定跳过文本，由模型下轮重新规划 [6] | 未内置确定性记忆组件；依赖会话历史与上下文压缩（文档专门讲解截图裁剪与 prompt caching 维护）[6] | 应用层可在自己的执行器里写死循环脚本，工具规范本身不定义技能库 | 模型根据错误 `tool_result` 重新规划；官方示例提供 `max_iterations` 循环上限防无限烧钱 [6] |
| **ByteDance UI-TARS / 1.5** | 模型权重本身不涉及 DryRun；桌面版应用层由调用方控制执行 | 模型安全对齐（官方在 Limitations 中坦承存在滥用、幻觉与误识风险，内部安全评估持续进行）[8]；桌面版远程/本地 operator 由用户启动与配置 [12] | 依赖模型下一轮看截图反思；模型报告可能把动作执行成功与否判断错（自我修正机制有限）[8] | 模型具备 System-2 式思维链与上下文内自我反思（训练出的推理能力），非独立代码级经验库 [8][10] | 离线回放固定动作序列可由外部脚本完成；模型本身不是规则引擎 | 模型自我反思重试 + 外层框架循环；无代码级连败预算熔断契约 [8] |
| **OS-Atlas** | 不适用（纯 grounding 模型，不执行动作） | 无（安全闸由承载它的 Agent 框架负责） | 无（只输出点或框） | 无内置运行时记忆 | 不涉及（模型本身即推理组件） | 不涉及（由外层框架处理） |
| **SeeClick** | 不适用（视觉模型/研究框架，安全由下游任务包装层负责） | 无运行时安全闸；README 与论文聚焦 grounding 精度与数据构建 [15][16] | 由下游 agent 任务循环（仓库 `agent_tasks` 评测代码）观察屏幕后判断 | 无独立记忆库；研究框架使用指令与上下文提示 | 研究评测脚本可重复运行固定测试集，非生产规则宏引擎 | 由下游任务评测循环与提示策略决定 [15] |
| **Microsoft UFO** | 默认执行真实动作（框架定位即桌面 Agent）；安全配置在配置文件中管理 | 提供 HostAgent 协调与用户确认机制、安全审查模块（随版本演进，以官方文档为准）[17][19] | AppAgent 观察执行结果并反馈给 HostAgent；结合 UIA 状态与截图判断 | 内置知识库/经验积累设计（如 UIA 控件使用经验与示例库，详见官方文档与论文）[17][18] | 支持代码/API 动作通道及任务分解后的子任务执行，但复杂规划仍依赖 LLM | 分层多智能体反思与重规划（HostAgent 重新拆解，AppAgent 局部修正）[18] |

### 表 C：部署与许可对照表（7 列）

| 方案 | 部署形态 | 模型与算力依赖 | 数据隐私边界 | 开源协议（代码 / 模型） | 接入方式 | 最适合场景 |
|---|---|---|---|---|---|---|
| **NeuroCU** | Python 包 / 本地运行时（`pip install -e .` 或 `PYTHONPATH=src`），可完全离线跑 UIA、OCR、DryRun、技能宏 [22] | 核心安全/执行/记忆组件零模型依赖；复杂慢脑可选 OpenAI 兼容本地或云端 VLM（`providers/` 适配多协议） | **本地优先**：核心闭环、WinRT OCR、UIA 扫描、工作记忆均在本地，无需上传截图；只有显式配置外部慢脑时才把中央凹包发给对应端点 | 代码 Apache-2.0（与公开仓库一致）[22] | Python API、CLI（`doctor`/`scan`/`dry-demo`） | 企业内网/离线 Windows 桌面自动化、对防错与审计留痕有硬要求的写入、高频重复事务 |
| **KimiCU** | Kimi Code / Kimi 桌面官方插件（`Kimi Computer Use`），本地原生运行时 + MCP 服务 + 持久 JS 内核 [20][23] | 决策模型由宿主 Agent（Kimi Code 配置的模型）提供；插件本身负责感知与执行 | 截图与无障碍树作为工具结果交给宿主模型（若用云端模型则随模型请求上云）；本机输入执行在本地完成；内核禁止任意 Node fs/子进程导入 [24] | 随官方插件分发的商业软件（以官方产品条款为准）；宿主 Kimi Code 客户端部分开源（见官方仓库） | MCP `js` 工具运行 JavaScript 调用 `@kimi/cu`，附带 `js_reset` / `js_add_node_module_dir` | Kimi Code 对话中的即席桌面查看与轻量操作、跨应用临时搬运、人在场监督的探索式任务 |
| **OpenAI CUA / Operator** | Operator 云端托管浏览器；API 支持自管沙箱、本地浏览器/桌面 driver 或合作方托管环境 [3] | 必须调用 OpenAI 云端模型 API（按 token 计费），本地不跑模型权重 | 截图/页面文本会发送至 OpenAI API（SDK 示例可设 `store:false` 但官方提示仍需审阅数据保留政策）；自管环境可限制网络与域名白名单 [3] | 模型与托管服务**闭源专有**；官方示例 `openai-cua-sample-app` 代码为 **MIT**（已核实其 LICENSE） | Responses API（`computer` 工具 / `ComputerToolset` SDK）、Operator 产品 | 云端浏览器任务、快速验证前沿 CUA 模型能力、希望由厂商托管浏览器环境的团队 |
| **Anthropic Computer Use** | 客户端工具：环境完全由开发者提供（官方推荐 Docker 虚拟桌面或 VM）；模型在 Anthropic / Bedrock / Vertex AI 云端 [5][6] | 必须调用支持对应 toolset 版本的 Claude 云端模型 | 截图与动作在开发者环境执行与存储，但图片与动作请求实时发送给 Anthropic API 处理；官方注明符合 ZDR（零数据保留）资格口径，数据策略以 API 协议为准 [6] | 模型与 API **闭源专有**；官方参考实现 `claude-quickstarts` 代码为 **MIT**（已核实其 LICENSE） | Messages API（`computer_toolset_20260801` 等版本）+ 自写或参考实现的 agent loop | 已有 Claude 生态、愿意自建 Linux 沙箱、做开放式软件测试与网页/桌面研究型任务 |
| **ByteDance UI-TARS / 1.5** | 模型可用 Hugging Face / vLLM 等自部署；`UI-TARS` 后处理包纯 Python；UI-TARS 桌面版为 TypeScript/Electron 桌面应用与 CLI [8][12] | 7B 权重可本地 GPU 部署（需相当显存）；完整 1.5 / 1.5 早期研究版或云端 API 视获取渠道而定 [8] | 自部署模型权重时截图不出本机，隐私可控；若调火山引擎等云端模型 API 则走云端数据策略 | 代码仓库 **Apache-2.0**（已核实 LICENSE）；开源模型 **UI-TARS-1.5-7B** 模型卡标注 `apache-2.0` [8][9][11] | Python `ui_tars` 解析包、模型 OpenAI 兼容推理端点、桌面版 GUI / CLI / MCP | 需要本地私有化部署强视觉 grounding 模型、跨 Windows/macOS/Android 研究或自建桌面 Agent 的团队 |
| **OS-Atlas** | 本地 GPU 推理（Hugging Face `transformers` 加载 4B/7B 权重），纯 Python 研究代码 [13] | 4B（InternVL2-4B 微调）或 7B（Qwen2-VL-7B-Instruct 微调）权重，需 CUDA GPU 推理环境 [13] | 完全本地推理时截图不出机器；数据与权重也可离线缓存 | 代码仓库 `LICENSE` 为 **Apache-2.0**（已核实）；模型权重许可以各 Hugging Face 模型卡为准（第三方模型索引亦标注 Apache-2.0）[13] | `transformers` 模型加载 + prompt 模板解析 0–1000 坐标 | 作为自建 GUI Agent 的专用视觉定位器（尤其嵌入离线系统当 grounding 模块） |
| **SeeClick** | 本地 GPU 推理与 LoRA/全参微调研究代码（基于 Qwen-VL 9.6B）[15] | 9.6B 级 Qwen-VL 基座；官方微调示例使用 8 卡 DeepSpeed 脚本（推理门槛相对低，训练门槛高）[15] | 本地推理与训练数据可完全自控；Web 预训练数据采集脚本需访问公开网页与 Common Crawl | 代码仓库 `LICENSE` 为 **Apache-2.0**（已核实）；README License 节明确说明所集成的数据集与 checkpoint 遵循各自原始许可 [15] | `transformers` 加载 checkpoint + prompt 输出相对坐标；LoRA 微调脚本 | 学术研究 GUI grounding 数据构造、复现 ScreenSpot、训练自定义垂直领域 grounding 模型 |
| **Microsoft UFO** | 本地 Python 多智能体框架（Windows 上运行 UFO²；UFO³ 支持跨设备 Galaxy 编排），需自行配置 LLM API 密钥 [17][19] | 支持主流多模态 LLM（通过 `ufo/config/config.yaml` 配置，如 GPT-4o 级别或兼容端点）[17] | 框架与 UIA 感知在本地运行，截图与控件上下文发送至所配置的 LLM API（除非接入本地模型端点） | **MIT**（已核实官方 `LICENSE` 与 README 徽章）[17] | Python 框架、CLI / 配置文件、Galaxy AIP 协议 | Windows 原生办公软件自动化、多应用协作与分层 Agent 研究、UIA+视觉+API 混合探索 |

---

## 3. 与 KimiCU 深度对照专章

> 本章事实依据包括：Kimi Code 官方文档「Plugins」页中 **Kimi Computer Use v0.5.4** 章节（截至核实日官方公开版本标注）[20]、随 KimiCU 官方 Windows 插件分发的接口契约文档（`SKILL.md`、`references/api.md`、`references/repl.md`，对应 `@kimi/cu` code mode 接口）[23][24]，以及 NeuroCU 主树与公开仓库 README 的实测记录 [22]。文中对 KimiCU 内部实现的描述仅基于这些公开可见的接口行为与契约说明，不做闭源内部实现猜测。

### 3.1 工程定位与交付形态：宿主 Agent 的「手眼插件」 vs 可嵌入 Python 的「认知执行框架」

KimiCU（Kimi Computer Use）在官方产品矩阵中是 Kimi Code 与 Kimi 桌面端的**官方 Computer Use 能力插件**（公开文档版本号 v0.5.4，包名/模块名 `@kimi/cu`），通过 `/plugins` 官方市场一键安装，安装后向宿主模型暴露 MCP 工具能力 [20]。当前插件采用 **code mode（代码模式）**：模型通过宿主调用 `js` MCP 工具，在一段持久存在的 JavaScript 会话（cell）里 `await import("@kimi/cu")` 拿到 `kimiCU` 对象并调用方法，配套 `js_reset`（清空内核状态）和 `js_add_node_module_dir`（注册额外 `node_modules` 目录）两个辅助 MCP 工具 [23][24]。官方文档特别说明：这取代了早期的 legacy 13 工具独立 MCP 接口（旧的 `get_app_state`、`snapshot_id` 参数等不再适用），模型不应再按旧接口名硬编码调用 [23]。

这一定位的直接结果是 **「模型在环（model-in-the-loop）的交互工具箱」**：KimiCU 把窗口枚举、截图、无障碍文本树、鼠标键盘动作、原生 UIA 动作封装得非常干净，而**什么时候该点、点完算不算成功、失败了下一步怎么办**，由宿主大模型在每轮对话里看返回结果决定。官方 SKILL 文档写得很坦率：`type_text` 不负责聚焦、清空或提交；输入返回成功只代表已派发（dispatch），重要结果必须重新观测验证；cell 超时后旧 GUI 副作用不会自动回滚 [23][24]。

NeuroCU 则是一个**面向 Python 程序的仿生认知与执行运行时**（`pip install -e .` 或直接 `PYTHONPATH=src` 引入）。它当然也能像工具一样被单点调用（例如直接调用 `AdaptiveInputDriver.set_text`），但它的设计目标是让开发者把一套**自带感觉分工、火控重绑、安全审批、证据核验、事务幂等与技能记忆的闭环引擎**嵌进自己的软件产品里。在 Kimi Code 生态中，KimiCU 是原生的前台执行工具；NeuroCU 更像可以被任何 Python 程序（包括另一个 Agent 后端）加载的受控执行内核。

也正因如此，NeuroCU 在项目早期从 KimiCU 这类本机操控工具身上借鉴了许多务实的工程经验——例如**窗口白名单思想、默认 DryRun 不真发输入的安全默认、以及在结构化接口不可达时保留真实键鼠消息注入的兜底通道**——并在这些地基之上扩展了仿生人脑的感觉—认知—抑制层 [22]。两者是同一技术谱系上不同抽象层级的产物，理解这一点比单纯对比某个按钮的延迟数字重要得多。

### 3.2 输入接口、感知与动作空间逐项对照

下面按真实接口契约逐项拆解两者「看屏幕」和「动手」的方式：

- **窗口发现与应用启动**：
  - KimiCU 提供 `list_apps()`（有窗口的应用）、`list_available_apps()`（来自 StartApps 的已注册应用目录，只读不启动）、`list_windows()`（返回 `{app, id, title}` 数组）、`get_window({id, app})`（按 HWND 解析窗口对象）、`launch_app({app})`（支持可执行名、精确显示名或 `appId` 启动）与 `activate_window({window})` [23]。系统桌面壳窗口（`Progman`、`WorkerW`、`Shell_TrayWnd`、`Shell_SecondaryTrayWnd`）被刻意排除在发现和直接句柄操控之外，普通资源管理器窗口仍支持 [23]。
  - NeuroCU 以目标窗口句柄 `hwnd` 与 UIA 扫描为中心：`UIAProprioceptor.scan(hwnd=...)` 返回结构化 `UIElement` 列表与活动窗口句柄，`foreground_info()` 返回前台信息；`AdaptiveInputDriver` 则以 `main_hwnd` 加窗口标题前缀白名单作为一切写入的前提 [22]。NeuroCU 不提供桌面「开始菜单应用目录」级发现，而是聚焦**已知目标窗口内的可靠执行**。
- **观测返回结构**：
  - KimiCU `get_window_state({window, include_screenshot, include_text, image_format})` 返回的 `WindowState` 中，无障碍状态是一个对象，`accessibility.tree` 是**一整段格式化文本字符串**（每行带原始 `[element_index]` 标签），不是嵌套节点数组；`focused_element` 是 `"Focused: ..."` 文本行，没有可直接点击的索引；`screenshots` 数组里每个截图对象带 `id`、`width`、`height`、`zIndex`；`coordinate_space.kind` 为 `"screenshot_pixels"`、原点为窗口截图左上角，并附带 `input_revision` 元数据 [23]。模型可以在持久 JS 会话里把 `state` 留在变量中，后续 cell 用 `tree.split("\n").filter(...)` 过滤而不必重新发 RPC，但要注意过滤只是复用旧快照而非实时状态 [23]。文档还诚实说明：截图与 UIA 文本不保证取自同一原子瞬间；UIA 提供方超时会返回 `accessibility_status`（`status: "timeout"`）且此时 `accessibility` 可能为 `null`，但截图仍可能有效 [23]。
  - NeuroCU `NeuroCU.observe()` 与 `FovealPacker` 则把感知直接结构化为 `ScreenPacket`（含 `UIElement` 列表，每个元素带 `index/name/control_type/bbox/automation_id/parent_chain/patterns` 等字段，坐标为屏幕物理像素）与低清网格图 + 最多 3 个原生分辨率 ROI 裁剪。对上层模型来说，KimiCU 的文本树更适合模型用正则自由过滤阅读；NeuroCU 的结构化 `UIElement` 更适合代码做严格索引缓存、父链消歧与几何包含检测。
- **点击定位与 `element_index` 的本质**：
  - KimiCU `click` 接受**且仅接受一种目标形态**：要么 `{window, element_index}`，要么 `{window, screenshotId, x, y}`（绝不能混用索引和 `x/y`）[23]。一个容易误解的细节是：**KimiCU 的 `element_index` 点击底层用的也是真实鼠标输入（移动光标并按下），而不是直接调用 UIA `Invoke` 模式** [23]。它的好处是绕过对部分自绘控件 Invoke 失效的问题、并受统一遮挡保护；代价是物理坐标点击仍要求目标可见且未被遮挡——官方规定 `offscreen=true` 的元素不能按索引点击，可见性无法确认时也会拒绝索引点击，要求先滚动/展开并重新观测 [23]。坐标点击则绑定 `screenshotId`，不用手猜 DPI 缩放系数；若 UIA 报告的几何位置与截图视觉冲突，文档明确建议以新鲜截图为准 [23]。
  - NeuroCU 的 `TargetRef` 把目标描述为**语义引用**（`by="automation_id" | "name" | "text" | "index" | "point"`，外加 `context_hint` 父链提示），由 `FireTimeBinder` 在发射前一刻拿最新快照重算物理像素中心 [22]。如果按钮在模型思考期间平移了 200px，只要语义引用仍能唯一定位，`FireTimeBinder` 会命中新位置；如果目标消失、被禁用、落入禁区或存在多个无法消歧的孪生同名按钮，返回非 `ok` 状态与 `point=None`，绝不拿旧坐标猜点。
- **原生 UIA 动作与文本输入**：
  - KimiCU 在原生控件上有两条专门接口：`set_value({window, element_index, value})` 直接走 UIA `ValuePattern` / `RangeValuePattern` 写值；`perform_secondary_action({window, element_index, action})` 支持 `focus`、`invoke`、`toggle`、`expand`、`collapse`、`select`、`scroll_into_view` 等原生模式 [23]。其中 `toggle` 会检查操作前后的开关状态，如果提供方确认了动作但状态没变化，会如实返回未确认结果而不是静默回退到 Invoke 再点一次——这一点在设计上非常严谨，值得肯定 [23]。
  - KimiCU 的 `type_text({window, text})` 契约与 NeuroCU 的 `set_text` 有本质差异：KimiCU `type_text` 是**把文本放入系统剪贴板并向当前键盘焦点执行粘贴**，它不接受索引或坐标、不自动聚焦、不清空原文、不自动回车提交，且**文本会留在系统剪贴板上** [23]。官方给出的标准范式是先用 `press_key({key: "Control_L+a"})` 等选中/聚焦或 `perform_secondary_action` 聚焦目标，再 `type_text`，必要时观察界面确认 [23]。NeuroCU 的 `AdaptiveInputDriver.set_text` 则是把「往哪个窗口哪个框写什么」作为一次完整事务：支持 `mode="append"`（先读原值计算 `old + new` 或用 `EM_SETSEL` 把选区精确移到末尾）与 `mode="replace"`（非空覆盖必须 `confirm_overwrite=True`，否则 `text_guard` 直接返回 `blocked_by_guard`），并在写后执行 UIA 读回或 `verify_fn` 验证；针对 Electron/React 受控输入框，还提供 `prefer_wm_char=True` 先点击输入框中心建立 DOM 焦点再发 `WM_CHAR` 脉冲，触发前端框架的 `input`/`change` 状态同步 [22]。
- **指针行为与批量执行手感**：
  - KimiCU 在鼠标物理轨迹上做了很细腻的拟人化：`hover`/`click`/`drag` 的指针以 80–200ms ease-out 曲线从当前位置平滑滑过去，**结束后指针停留在目标处**（保持悬停菜单不关闭），两次调用之间用户可以自由挪动鼠标 [23]。在动作进行期间如果用户把鼠标拉走超过 24px，当前这一次动作会以 `"pointer moved during input"` 错误中止且不把光标硬拽回来，后续调用不受影响 [23]。参数上还有 `timing`（`move_settle_ms`/`press_ms`/`step_ms`/`after_ms`）微调节奏、`modifiers` 临时按住修饰键（最多 3 个）等能力 [23]。在持久 JS cell 里可以用普通 `for` 循环 `await` 一串动作完成批量录入或连续笔画绘制，文档要求相关输入顺序 `await` 而不要用 `Promise.all` 并发打鼠标键盘 [23][24]。
  - NeuroCU 的执行层更强调**每一步的可验证性与事务语义**，而不是单次指针轨迹的顺滑拟人。它原生提供 `idempotent_exec` 步骤探针（执行前先探目标状态是否已达成，避免超时重试重复输入）和 `RecoveryEngine` 分级恢复，适合长时间无人值守的批量流程；若只需要简单连续点击，直接用 NeuroCU 的驱动循环即可，但在「对话内边看边调轨迹」的顺滑度上，KimiCU 的 JS cell 体验非常自然。

### 3.3 安全模型对照：KimiCU 的物理/系统护栏 vs NeuroCU 的密码学/状态契约护栏

客观对比安全能力时，必须承认 KimiCU **有真实写在运行时代码里的安全保护**，绝不是「完全没有护栏、全靠模型自觉」。根据官方接口文档，KimiCU 的安全保护主要体现在以下几个层面 [23][24]：

1. **目标与窗口准入保护**：受保护的终端窗口（命令提示符、PowerShell、Windows Terminal 等）禁止发送输入；拒绝 Windows/Meta/Super 键组合和弦；系统桌面壳窗口不可被直接句柄操作；目标窗口被遮挡（例如系统模态遮罩）时报告阻挡窗口并拒绝盲目点击；桌面必须处于解锁且可交互状态，锁定/安全桌面不循环重试解锁 [23]。
2. **并发输入租约与人工接管**：同一时间只允许一个会话拥有真实输入权，冲突时返回 `computer_use_busy` 并附带拥有者 PID、进程名快照（可为 null）与 `recovery_hint`，文档严禁绕过租约、杀掉别的会话或死循环重试 [23]。物理键盘上的 Escape 键能终止当前整轮操作；指针被用户拉离超过 24px 会中止当前单次动作 [23]。
3. **权限提升的人控边界**：当目标以管理员权限运行而 CU 运行时权限不足时，KimiCU 不自己提权——模型只能调用 `open_panel()` 打开控制面板，由**人类用户亲自打开管理员模式开关并确认系统 UAC**（文档明确禁止 Agent 自己操作该开关或 UAC）；管理员模式仅在当前 Agent 进程生命周期内有效，重启后恢复普通模式 [23][20]。官方插件文档也明确提醒：涉及资金、账号和对外发布的操作不建议使用该能力 [20]。
4. **核安全沙箱**：JS 内核不暴露 Node 内置模块、任意文件系统访问或子进程执行，导入模块受根目录白名单与 realpath 检查约束；环境变量默认只暴露启动白名单里显式列出的变量名 [24]。

在这些护栏之上，KimiCU 把**「动作本身该不该做、文本会不会覆盖、重试会不会重复提交」**留给了上层模型和提示词规范。例如官方文档说明：输入方法 resolve 为 `undefined` 而不是 `{clicked: true}` 证明；`type_text` 不防覆盖；除 `toggle` 等少数动作外，动作后结果需要模型重新观测判断 [23][24]。并且 KimiCU 的工具形态是**默认直接对真实桌面派发动作**的，没有「默认 DryRun 驱动器」这一档。

NeuroCU 的安全模型则选择在**驱动与契约层把默认姿态定为「不动」**，再把放行条件一层层加回去：

- **默认 DryRun 与 fail-closed 白名单**：`NeuroCU` 默认注入 `DryRunDriver`，`AdaptiveInputDriver` 默认 `allow_real_input=False`，连窗口标题前缀白名单 `allowed_title_prefixes` 默认为空元组也是「拒绝一切」而非「放行一切」——必须同时显式开启真发并配置非空白名单才会产生真实消息，且底层会对每个最终目标 HWND（不只是主窗口句柄）逐一校验标题前缀 [22]。
- **L1–L5 证据阶梯，拒绝模型自报功劳**：`EvidenceLevel` 把「派发出去 L1」「系统回执 L2」「像素变了 L3」「局部后置条件满足 L4」「独立业务证明 L5（如磁盘文件哈希）」分开 [22]。输入清洗层会剥离模型输出里自报的 `business_verified` / `evidence_level` 字段，L5 只能由独立验证回调给出——这直接针对大模型常见的「觉得自己已经办成了」幻觉。
- **HMAC-SHA-256 审批令牌与防跨按钮复用**：高风险动作需要 `ApprovalLedger` 签发的令牌，绑定规范化动作摘要、目标坐标、ROI dHash（critical 级要求汉明距离 0 容差）与精确像素 SHA-256、归一化父链上下文摘要（`context_tag`）、TTL 与一次性 nonce，并通过原子核销防重放 [22]。把父链上下文纳入令牌后，攻击者或误操作模型不能拿一个普通「确定」按钮的令牌去点另一个父容器里的同名危险「确定」按钮。
- **焦点绑定的禁区守卫与防覆盖**：`ForbiddenZoneGuard` 对拖拽轨迹做 Liang-Barsky 线段相交检测（拖一条线穿过禁区也拦）；键盘 `type_text`/`press_key` 检查的是**实时 `active_focus_rect` 是否落入禁区**，防止模型在参数里填一个安全的假目标坐标、实际却往密码框或危险框打字 [22]。`TextEditGuard` 在纯内存里预演编辑计划，非空覆盖无确认一律拦截，聊天框（`enter_submits=True`）绝不生成裸 Enter 或含换行的逐键输入，避免把没写完的话发出去 [22]。
- **有预算上限的自愈与幂等防重**：`RecoveryEngine` 在弹窗清理级（R-L2）只允许按 Esc / Cancel / Close，绝不自动点 OK / Yes / Delete；本地尝试、慢模型重规划和全局失败都有硬预算，连败到阈值进入 R-L5 直接 `request_human=True` 交还人类 [22]。`idempotent_exec` 在重试前先探状态，丢回执时确认文本已经写入就不再发第二次物理输入。

一句话概括两者的安全哲学：**KimiCU 擅长「不碰不该碰的窗口、不跟别的会话抢鼠标、人在旁边能用 Esc 一键停」这类桌面物理层保护；NeuroCU 擅长「把每一次写入的值、权限凭证和结果证据用代码契约锁死，默认不真发」这类事务与审计层保护。** 前者在人在场交互时体验极好，后者在无人值守或强合规流水线上更容易写进验收标准。

### 3.4 学习与认知：会话内脚本状态 vs 内置零模型记忆组件

在「记忆与学习」维度，必须先澄清「会话里能存变量」和「运行时内置经验学习」的区别：

- **KimiCU 的状态保持**：KimiCU 的持久 JS 内核确实能跨 cell 保留顶层 `var` 变量、辅助函数、已过滤的无障碍文本快照和批量进度游标（`progress = {next: 0, attempted: null}` 这类写法是官方推荐范式）[24]。模型还可以把重复逻辑封装成 JS 函数留在会话里，后续直接调用而不必每次重新查 API [23][24]。但这是**宿主模型会话内的工作草稿**：官方文档明确说明，cell 执行超时会被 supervisor 销毁两个 worker，所有绑定与进度游标随之丢失（而之前的 GUI 副作用仍留在桌面！）；显式调用 `js_reset` 也会清空绑定且**不会回滚已经发生的 GUI 动作** [24]。同时，公开接口文档中没有看到内置的工作记忆淘汰器、跨任务情景经验检索器、动作指纹停滞检测器或带完整性保护的可复用技能库——这些能力若需要，通常由宿主 Agent 的上下文管理与外部脚本自行承担。
- **NeuroCU 的内置认知组件**：NeuroCU 把「短期记忆、情景经验、肌肉记忆、卡壳觉察」做成了**纯标准库、零外部模型调用、确定性可单测**的 Python 类：
  - `WorkingMemory`（`src/neurocu/working_memory/store.py`）：容量受限（默认 7±2）的子目标栈与最近动作窗口，`pinned=True` 关键事实优先保护，写入瞬间丢弃键名含 `password/token/api_key/secret` 的敏感字段，提供 `build_context_packet(...)` 直接产出给慢脑吃的极简上下文包 [22]。
  - `EpisodicMemory`（`src/neurocu/working_memory/retrieval.py`）：用 IDF 标签覆盖 + UI 特征匹配 + 目标文本重合的确定性公式检索历史经验，并用成败反馈调制分数（被反复验证失败的「成功经验」会沉底，避坑教训被证实有效则回升），同分稳定排序，不依赖向量数据库或 embedding 模型 [22]。
  - `StagnationGuard`（`src/neurocu/stagnation_guard/guard.py`）：专门解决「每一步都返回 ok=True 但任务在原地打转」的问题——识别 A→B→A→B 周期振荡、重复同一动作指纹+状态摘要、状态摘要长期不变，按 `warn → switch_strategy → halt_for_review` 阶梯升级；内部只存哈希与长度，不落明文输入 [22]。这与 `RecoveryEngine` 处理「单次动作显式失败（ok=False）」形成互补。
  - `SkillChunkLibrary`（`src/neurocu/chunks_reflex/chunks.py`）与 `skill_distiller`：只把证据达到 L4/L5 的验证轨迹晋升为技能组块，用 HMAC-SHA-256 防文件篡改，把裸坐标升级为 `automation_id` 或名称+父链的语义定位并抽取参数槽位；回放时每步发射前重新绑定坐标，支持窗口平移与换参数 [22]。

所以，如果你把 NeuroCU 接给一个小参数本地模型当慢脑，它依然能靠这些本地组件兜底一部分「记没记住刚做过什么」「有没有在原地打转」「上次同类任务踩过什么坑」的问题；而 KimiCU 的表现上限则更直接地取决于宿主大模型当场的推理与会话上下文管理水平。

### 3.5 本机历史实测记录的客观回顾与适用边界

NeuroCU 公开仓库已有一份 `docs/COMPARISON_KIMICU.md` 与 README 精简对比，记录了一组 **2027-01-01 在本机针对 KimiCU v0.3.21** 的实测结果 [22]。为了与公开 README 口径一致且不误导读者，这里完整保留关键数字，同时把口径限制写得更清楚：

- **UIA 设值耗时**：记事本 UIA 设值实测 KimiCU `set_value` 约 240 ms，NeuroCU 本地直接调用 `invoke_control(use_value=True)` 约 53.8 ms（约 4.5 倍差异）。这主要是**本地进程内直接调 COM 接口**与**跨 MCP 插件桥接 + 状态封装返回**两条调用栈的链路长度差异，并非证明 UIA 协议本身快慢有别。
- **文本追加变前缀**：当时通过 `click(element_index)` 再 `type_text` 的方式追加文本，点击落点把光标放在了文首，导致追加串插到了原文前面（形成前缀插入）。需要补充说明的是，在**当前新版接口契约**中，官方文档已经明确写出 `type_text` 只向当前焦点粘贴剪贴板内容、不负责聚焦或光标定位，并指导先确认焦点再输入 [23]——因此这个历史现象更适合理解为「早期调用方式在缺少焦点/选区约束时的典型陷阱」，而不应直接断言当前按新契约规范调用的结果。
- **Electron 输入静默失效**：在特定 Electron 客户端上，当时实测坐标点击与输入返回成功但 0 字落框。当时本机确实存在外部安全软件拦截硬件级 `SendInput`/`mouse_event` 的环境因素（同类拦截对任何依赖硬件注入的路径都会发生）。这件事给双方共同的启示是官方文档那句话——**「输入派发成功 ≠ 应用接受了动作」**，重要写入必须回读验证。KimiCU 把回读责任明确交给调用方/模型，NeuroCU 把回读写死在 `AdaptiveInputDriver` 默认路径里，这是职责分配不同，不宜简单归结为一方「行」另一方「不行」。

上述实测均为**特定本机、特定版本、特定外部拦截环境下的非官方记录**，环境升级或宿主策略变化后都可能不同，读者选型时应以自己的目标软件和运行时版本实测为准。

### 3.6 适用场景与如何搭配使用：互补与生态协同

综合来看，两者最适合的关系不是互斥替换，而是**「交互探索前端 + 受控执行内核」的协同**：

1. **在 Kimi Code 生态里直接调用 KimiCU 快速干活**：当你正在 Kimi Code 对话里处理临时任务——「帮我看看左边窗口现在显示了什么」「把这个标签页点出来」「把这段文字填进备忘录试试」「截几张图确认我们刚改的 GUI 程序有没有崩」——KimiCU 的一键插件安装、自然语言驱动、JS 内自由过滤 `tree`、鼠标悬停保持和物理 Esc 急停，体验非常顺滑，不需要额外写 Python 工程代码 [20][23][24]。
2. **在自研自动化产品或高合规系统里嵌入 NeuroCU 引擎**：当你要把能力固化进一个后台 Python 服务、RPA 工具或内部办公平台，尤其是涉及**批量表单录入、非空文本精确追加/替换、Electron 输入不能假成功、跨会话防重复提交、高风险动作留痕审批、断网/内网环境不能上传截图**时，NeuroCU 的默认 DryRun、白名单、HMAC 审批令牌、`text_guard`、幂等探针和离线 `WorkingMemory`/`EpisodicMemory` 能直接成为产品代码的一部分，不需要额外搭建一层 MCP 宿主。
3. **用 KimiCU 做 NeuroCU 的 GUI 集成验证工具**：事实上，在 NeuroCU 的开发过程中，就可以用 KimiCU 充当「独立的第二双眼睛」——用 NeuroCU 驱动被测程序完成写入后，再调 KimiCU 的 `get_window_state` 截图观察界面渲染状态，与 NeuroCU 自身的 UIA/像素证据交叉核对。因为两者的感知与注入代码栈不同，这种交叉观察能发现单一栈的盲区（例如窗口消息注入了但前端框架没刷新）。
4. **探索用 KimiCU，固化用 NeuroCU 技能组块**：陌生软件的界面流程可以先用「Kimi Code + KimiCU」在有人监督下快速探索跑通；跑通后把步骤中稳定的语义目标（AutomationId、控件名称、父链特征）整理成 NeuroCU 的轨迹记录，交给 `skill_distiller` 或 `SkillChunkLibrary` 生成参数化技能宏，后续日常高频执行交给 NeuroCU 零模型回放——需要临时变更或界面大改版时，再退回 KimiCU 让模型重新探索。这种「模型负责探索长尾、代码负责重复执行」的分工，同时发挥了两边的长处。

---

## 4. 与各公开方案逐一对比与改进借鉴

> 本节按「对比是为了改进我们的 CU」的原则组织：每个方案先给档案卡，再分析它的强项、与 NeuroCU 的设计取舍差异，最后写清 NeuroCU 已经吸收或后续应该吸收的具体方向。

### 4.1 OpenAI Computer-Using Agent (CUA) / Operator

- **事实档案卡**（依据 [1][2][3][4]）：
  - **感知输入**：原始屏幕截图像素（视觉编码进模型），结合历史截图与动作链式思考 [1]。
  - **动作空间**：虚拟鼠标键盘动作；当前 Responses API 支持 `computer` 工具返回结构化动作数组（`click`/`type`/`scroll`/`keypress`/`drag` 等）以及代码执行（模型写 PyAutoGUI / Playwright 代码在隔离环境跑）两条路径 [3]。
  - **安全闸 / 默认 DryRun**：非默认 DryRun；Operator 有站点黑名单、实时安全审核器、模型有害请求拒绝训练、敏感外部副作用动作用户确认、敏感网站 Watch mode 人工在场监督、监控模型检测可疑页面内容并暂停执行 [1][2]；当前 SDK 驱动器支持 `before_action` 允许判断与 `pending_safety_checks` 人工审批回调 [3]。
  - **内置工作记忆 / 经验学习**：模型内部链式思考跨步纠错，无代码级确定性工作记忆/经验库组件公开在运行时内。
  - **零 LLM 规则回放**：没有内置语义技能库；但代码执行路径下已生成的脚本可由外部环境重复运行。
  - **部署与隐私**：Operator 模型与服务闭源托管在云端浏览器环境；API 形态要求模型调用发往 OpenAI 云端，截图作为图片输入上传（`store:false` 不等于完全无保留，需审阅官方数据政策）[3]；环境可自管或使用合作方托管。
  - **开源协议**：模型与 Operator 服务**闭源专有**；官方示例 `openai-cua-sample-app` 代码 **MIT**（已核实仓库 LICENSE）[4]。
  - **适合场景**：云端浏览器自动化、表单填写、网页流程测试与通用网页任务探索。
  - **公开基准口径**：2025-01-23 官方博文自报 OSWorld 38.1%、WebArena 58.1%、WebVoyager 87%，并明确注明步数 scaling 影响 [1]；后续具体 API 模型版本的跑分以官方当期模型页为准，不与早期预览版混算。
- **它的强项是什么**：把视觉理解、推理和坐标 grounding 通过强化学习直接训进一个模型，避免了传统多模块流水线的「解析器框错 → 下游全错」级联误差；通用鼠标键盘接口不依赖任何软件暴露 API 或无障碍树，理论上凡是人能看到的界面都能尝试 [1]。官方演示和 Operator 生态在网页表单、订票购物、信息检索类任务上开箱即用程度高。
- **与 NeuroCU 的设计取舍差异**：CUA 把可靠性押注在「更强的专用端到端模型 + 云端沙箱隔离 + 系统级人工确认/监控」上；NeuroCU 把可靠性押注在「多通道确定性感知 + 发射时刻语义重绑 + 本地代码级安全契约 + 零模型技能固化」上。CUA 单次动作主要由模型看截图重新决定坐标；NeuroCU 一旦拿到 UIA 控件身份，后续回放就不必再问模型，也不怕窗口平移。反过来，在没有 UIA 的陌生网页或跨平台界面上，CUA 这类纯视觉专用模型的泛化能力正是 NeuroCU 纯本地规则难以独立达到的。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **虚拟环境隔离执行作为默认部署范式**：OpenAI 官方反复强调用隔离浏览器/VM、限制网络访问和域名白名单 [3]。NeuroCU 已支持隔离无头浏览器 CDP（`src/neurocu/browser_cdp/`）与 DryRun，后续可以在文档和工具链里补充「一键在受限沙箱 VM 内运行高后果任务」的标准部署模板，把宿主个人桌面与自动化执行环境物理分开。
  2. **动作前回调审批与挂起安全检查的协议化**：当前 OpenAI SDK 把 `before_action` 回调与 `pending_safety_checks` 做成 SDK 内建循环原语 [3]。NeuroCU 的 `ApprovalLedger` 已有令牌核销，后续可优化 `NeuroCU.run_task` 的 `planner_callable` / `safety_gate` 接口，让外部调用方能以标准回调形式优雅挂起并等待人工确认，而不是仅靠阻断返回。
  3. **代码执行与结构化动作双路径互补**：OpenAI 当前文档对部分模型推荐「模型写代码 + 持久沙箱执行」而非纯单步坐标点击，并强调持久 Python/JS 命名空间保存状态 [3]。这印证了「让模型写受约束的确定性脚本批量跑」的价值，NeuroCU 可进一步把 `skill_distiller` 参数化宏与受控代码执行桥接，既保留确定性又保留参数表达力。

### 4.2 Anthropic Claude Computer Use

- **事实档案卡**（依据 [5][6][7]）：
  - **感知输入**：开发者环境截屏后以 `image` 块回传给模型；`zoom` 成员工具返回指定 `region: [x0, y0, x1, y1]` 的原分辨率放大图 [6]。
  - **动作空间**：客户端工具（client toolset）——当前版本 `computer_toolset_20260801` 将 17 个动作做成独立成员名（`screenshot`、`zoom`、`left_click`、`right_click`、`middle_click`、`double_click`、`triple_click`、`left_click_drag`、`mouse_move`、`left_mouse_down`、`left_mouse_up`、`cursor_position`、`scroll`、`type`、`key`、`hold_key`、`wait`），坐标为**返回给模型的那张全屏截图的像素坐标**，左上角原点 [6]；早期版本为单个 `computer` 工具加 `action` 字段 [6]。
  - **安全闸 / 默认 DryRun**：无工具级默认 DryRun；安全模型包括模型抗注入训练 + API 侧**提示注入分类器自动扫描工具返回内容**（包括截图），发现可疑注入时引导模型核对指令是否真来自用户（默认开启，官方提示对无人在环场景可能不完全适配）[6]；官方要求开发者自建 Docker/VM 沙箱、向最终用户告知风险并取得同意、对高后果动作加人工确认 [6]。
  - **内置工作记忆 / 经验学习**：依赖模型对话历史（含 thinking 块）与上下文压缩；官方文档提供详细的旧截图批量裁剪（prune）与 prompt caching 断点维护指南，无独立代码级经验检索库 [6]。
  - **零 LLM 规则回放**：工具规范本身不含技能回放库；开发者可在自己的执行器里固化重复步骤，官方也建议在提示词中给重复任务附上成功截图与工具调用示例 [6]。
  - **部署与隐私**：模型跑在 Anthropic API 或 Amazon Bedrock / Google Vertex AI；运行环境由用户自己提供（官方参考实现为 Docker 容器内 Xvfb + Mutter + Tint2 + Firefox/LibreOffice，远程通过端口映射查看）[6][7]。官方文档说明截图与动作在开发者环境捕获和存储，Anthropic 实时处理 API 请求中的图片与动作请求，声明该工具符合 ZDR（零数据保留）资格口径 [6]。
  - **开源协议**：模型与 API **闭源专有**；官方参考实现 `claude-quickstarts`（`computer-use-demo`）代码为 **MIT**（已核实仓库 LICENSE）[6][7]。
  - **适合场景**：开发者自托管 Linux 虚拟桌面环境、软件测试、开放式网页研究、需要配合 `bash` 与文本编辑器工具完成复杂多步任务的 Agent。
  - **公开基准口径**：2024-10-22 官方发布页自报 Claude 3.5 Sonnet OSWorld 截图类别 14.9%、更多步数条件 22.0% [5]；后续模型分数随模型代际更新，本文不把旧模型分当当前模型分引用。
- **它的强项是什么**：接口工程契约写得极其清晰、可直接照着实现。两个细节尤其突出：其一，**坐标空间铁律**——无论模型调用多少次 `zoom` 看局部放大图，它输出的 `coordinate` 永远属于「你回传的那张全屏截图」的像素空间，绝不切换成局部放大图的相对坐标；如果应用为了适应图片大小限制把 4K 屏缩成了 1568px 长边，模型输出的是缩放后坐标，应用层用同一个 `scale` 除回去即可，官方连换算代码都写好了 [6]。第二，**批量动作（batch actions）的确定性错误协议**——模型一轮可以输出 `[left_click, type, screenshot]` 三个块，应用必须**严格按顺序执行、遇到第一个失败立即停止后续动作**，并且给所有未执行的后续块返回 `is_error: true` 加上固定文本 `"Not executed: an earlier computer action in this turn failed."`，少回一个块 API 都会直接报 `invalid_request_error` [6]。
- **与 NeuroCU 的设计取舍差异**：Anthropic 明确把 `computer` 定义成**瘦客户端工具协议（client tool）**，模型 schema 内建不可改，真正的鼠标键盘执行、环境隔离、截图缩放和成功核验全部由开发者在宿主侧实现——这把灵活性交给开发者，也把工程负担交给了开发者。NeuroCU 则直接把这些宿主侧责任做成了内置模块：不用开发者自己写 `scale` 换算和 `FireTimeBinder` 重绑，不用自己判断 `text` 有没有真的写进框里，也不用自己写循环 `max_iterations` 防卡死。另外 Anthropic 参考环境主打 Linux Xvfb 虚拟桌面（配合 UIA 不存在的 Linux 生态），而 NeuroCU 深耕 Windows UIA 本体感觉，能直接读到控件名字、状态和值，不必全靠像素认字。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **动作命名与坐标缩放约定的进一步透明化**：Anthropic 把每个动作拆成独立命名成员并明确写出「缩放截图时如何保存 scale 并映射回去」，值得借鉴。NeuroCU 已在 `src/neurocu/contracts.py` 提供 `norm1000` / `from_norm1000`，并在 `src/neurocu/providers/coord_spaces.py` 适配不同模型坐标空间；后续应在 `ScreenPacket` 元数据里显式记录每次中央凹裁剪或缩略图使用的精确缩放系数与偏移量，并在模型 prompt 和日志里同时回显「图像坐标 → 物理坐标」映射，杜绝任何 DPI/缩放歧义。
  2. **`zoom` 语义与 NeuroCU `FOVEATE` 动作的融合**：Anthropic 官方建议在模型看不清小字时主动调用 `zoom` 区域全分辨率截图，并建议系统提示里写明 `End each group of actions with a screenshot so you can verify the result before continuing.` [6]。NeuroCU 已有 `FOVEATE` 主动转移注视动作和中央凹 ROI 包，后续可以让 `FOVEATE` 也像 `zoom` 一样返回**明确指定 `region` 的原生分辨率放大图**，并在模型规划规范中默认要求「一组动作结束后附带观测核验」，提升纯视觉盲区的可读性。
  3. **批量动作失败即停的标准跳过回执**：NeuroCU 已有「安全闸拦截则停止本批后续动作（halt-on-blocked）」机制 [22]，与 Anthropic 的 batch halt 规则理念一致。后续可进一步对齐其「每个被跳过的动作都生成结构化 skipped 记录并写明前序失败原因」的做法，让审计日志和慢脑重规划都能清楚区分「执行了但失败」「被安全闸拦截未执行」「因前序失败跳过」三种状态，减少模型误判重试。
  4. **提示注入分类器/盾的分层联动**：Anthropic 的 API 分类器在工具返回层自动标注可疑内容并触发模型复核 [6]。NeuroCU 的 `PromptInjectionShield` 目前侧重规则归一化（NFKC、剥离零宽字符、不可信数据块包裹）；后续可以考虑为 `providers/` 接入的外部慢脑增加「高风险文本块触发强制二次确认审批」的联动，把软盾拦截结果更紧地接到硬闸 `ApprovalLedger` 上。

### 4.3 字节跳动 UI-TARS / UI-TARS-1.5 与 UI-TARS 桌面版

- **事实档案卡**（依据 [8][9][10][11][12]）：
  - **感知输入**：纯屏幕截图视觉输入，端到端原生 VLM 输出动作与思考 [8][10]。
  - **动作空间**：统一动作文本格式（`Thought: ... Action: click(start_box='(x,y)')` 等），提供 `COMPUTER_USE`（桌面单双击、右键、拖拽、快捷键、文本输入、滚动）、`MOBILE_USE`（安卓长按、`open_app`、回桌面等）、`GROUNDING`（只输出 `Action` 不输出 `Thought`）三种提示模板；`ui_tars` pip 包提供 `parse_action_to_structure_output` 与 `parsing_response_to_pyautogui_code` [8]。UI-TARS 桌面版提供本地/远程 computer 与 browser operator 以及 Agent TARS CLI/Web UI/MCP 生态 [12]。
  - **安全闸 / 默认 DryRun**：模型与后处理脚本本身不以默认 DryRun 为接口契约（解析器直接产出 PyAutoGUI 执行代码，是否执行由外层决定）；官方在 README 的 Limitations 中如实列出 Misuse（包括绕过验证场景的潜在滥用风险）、Computation（算力消耗大）与 Hallucination（幻觉误识）风险 [8]。桌面版由用户本地启动应用运行。
  - **内置工作记忆 / 经验学习**：模型内置强化学习训练出的 System-2 式思考与自我反思能力 [8]；非独立的代码级工作记忆或持久经验检索库。桌面版支持任务会话管理与 MCP 工具扩展 [12]。
  - **零 LLM 规则回放**：`ui_tars` 解析出的 PyAutoGUI 代码片段可以被外部保存和重放，但官方定位是模型推理辅助解析器而非抗布局漂移技能宏引擎。
  - **部署与隐私**：自部署开源模型权重（如 UI-TARS-1.5-7B，Hugging Face / vLLM 推理）时，截图全程留在本地，隐私边界最好；也可调用云端模型 API 或使用桌面版远程 operator（隐私取决于所选端点）。7B 推理需要本地 GPU 资源，官方承认大规模任务或长时游戏仍需要可观算力 [8][11]。
  - **开源协议**：模型代码仓库 `bytedance/UI-TARS` **Apache-2.0**（已核实 LICENSE）[9]；开源权重 `UI-TARS-1.5-7B` 模型卡标注 **Apache-2.0** [11]；桌面版 `bytedance/UI-TARS-desktop` 官方 README 声明 **Apache-2.0**（亦提示仓库内部分 monorepo 子目录结构演进，商用前建议核对具体子包许可证声明）[12]。
  - **适合场景**：需要本地私有化视觉 GUI 模型、跨平台（Windows/macOS/Linux/Android/游戏）纯截图理解、GUI grounding 研究与自建 VLM 驱动的桌面 Agent。
  - **公开基准口径**：官方仓库自报 UI-TARS-1.5 OSWorld **42.5**（**100 步**）、Windows Agent Arena **42.1**（50 步）、ScreenSpot-V2 **94.2**、ScreenSpotPro **61.6**；同表开源 **UI-TARS-1.5-7B** 的 OSWorld 为 **27.5**、UI-TARS-72B-DPO 为 **24.6** [8]。2025-09-04 官方另发布 UI-TARS-2 技术报告（arXiv:2509.02544）[8]，本文不将未在本页逐项复核的后续榜单数字混入表格。
- **它的强项是什么**：开源社区中少有的把「视觉 grounding + 推理决策」端到端训练且开放 7B 级权重（Apache-2.0）的方案。官方直接给出开箱即用的动作解析 Python 包和三种场景的 prompt 模板，让小团队不用自己洗大规模动作轨迹也能微调/部署一个看得懂按钮图标的 VLM。ScreenSpotPro 61.6 这类专业高分辨率 grounding 成绩（对应官方表内模型版本口径）体现了它在密集专业软件图标定位上的针对性训练 [8]。
- **与 NeuroCU 的设计取舍差异**：UI-TARS 是**「视觉模型中心」**——核心是训练一个把截图映射为动作的强大网络，执行安全与事务可靠性依赖外层框架补充；NeuroCU 是**「运行时与安全契约中心」**——本身不强求拥有专有模型权重，而是通过 `providers/` 把各种外部 VLM 当作可插拔的慢脑，把 UIA、安全闸、重绑、幂等和宏回放留在本地代码层。两者的关系在架构上天然是「供应商—平台」式的：UI-TARS 可以成为 NeuroCU 的慢脑/视觉专家，而不是竞争对手。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **端到端视觉 grounding 权重与本征感知融合**：NeuroCU 的 `src/neurocu/providers/oss_vlm_adapter.py` 已经适配了 UI-TARS / Qwen 等开源模型协议，支持把 UI-TARS 当本地慢脑。下一步可借鉴 UI-TARS 的 `GROUNDING` 专用提示模式（只出坐标不带长篇思考，延迟更低），在 NeuroCU 的 Tier3 中央凹细看失败（例如无字图标按钮、Canvas 自绘图形按钮）时增加一条**纯视觉 grounding 专家候选通道**——但候选框仍须通过 UIA 遮挡核验、`ForbiddenZoneGuard` 与安全闸才允许执行，做到「视觉专家提议，仿生安全系统裁决」。
  2. **坐标空间解析的严格对齐**：UI-TARS 官方专门维护坐标处理说明（区分 Qwen2.5-VL 绝对坐标与 `factor=1000` 相对坐标，提供 `origin_resized_width/height` 映射）[8]。NeuroCU 在多 provider 混用时也遇到过坐标空间混淆风险，应继续强化 `providers/coord_spaces.py` 的单元测试矩阵，确保不同模型返回的 0–1000、绝对像素或 0–1 坐标在进入 `TargetRef` 前都被强制转换到同一物理屏幕空间并做边界检查（非有限数 NaN/Inf 一律 fail-closed，这一点 NeuroCU 在红队测试后已加固 [22]）。

### 4.4 OS-Atlas

- **事实档案卡**（依据 [13][14]）：
  - **感知输入**：单张 UI 截图（官方说明接受任意尺寸图像；Base-4B 示例采用 InternVL2 风格动态比例切块 + thumbnail，Base-7B 示例采用 Qwen2-VL `process_vision_info` 流程）[13]。
  - **动作空间**：它是**基础动作定位模型（Foundation Action / Grounding Model）**，不是完整桌面 Agent 运行时——输入类似「根据指令给出要点击元素的位置（with point / with bbox）」的指令，输出中心点或左上角—右下角边界框 [13]。
  - **安全闸 / 默认 DryRun**：模型只返回坐标文本，不产生 OS 副作用，因此本身天然是「只输出、不执行」的纯函数式组件；但下游执行器有无安全闸取决于集成方。
  - **内置工作记忆 / 经验学习**：无内置运行时记忆；是预训练好的静态模型权重（论文 ICLR 2025 接收，强调大规模跨平台合成 grounding 数据训练提升分布外表现）[13][14]。
  - **零 LLM 规则回放**：本身即模型推理；接入外层规则脚本后可避免每步调用昂贵的大规划模型（只让它算坐标）。
  - **部署与隐私**：完全本地 Hugging Face `transformers` 推理（示例使用 `torch.bfloat16`、`.cuda()` 加载），截图无需出本机 [13]；依赖 PyTorch、Transformers 及对应基座工具链（7B 需 `qwen-vl-utils`）[13]。
  - **开源协议**：代码仓库 `LICENSE` 为 **Apache-2.0**（已核实）[13]；模型权重侧第三方索引（FiftyOne Model Zoo 文档）标注 `OS-Copilot/OS-Atlas-Base-7B` 为 Apache-2.0，具体商用时仍建议逐张核对 Hugging Face 模型卡及其基座（InternVL2 / Qwen2-VL）衍生条款 [13]。
  - **适合场景**：为自研 GUI Agent 提供离线、可私有部署的元素定位器（grounding head），或作为纯截图方案的坐标先验。
  - **公开基准口径**：官方将模型评测定位于 GUI grounding 基准（如 ScreenSpot / ScreenSpot-v2 口径，具体数值见论文 [14] 评测表），**不存在可直接与 OSWorld 端到端任务成功率横向对比的官方 OSWorld 总分**——本文因此不填未核实的 OSWorld 数字。
- **它的强项是什么**：体积适中（4B 与 7B 两档），输入输出契约简单直接，输出**0–1000 范围内的相对归一化坐标**（点或 bbox 框），不要求外层系统提供 UIA 或 DOM 树，跨桌面、Web、移动界面通用 [13]。对没有无障碍支持的自绘界面来说，一个本地 4B grounding 模型比通用聊天 VLM 直接猜像素要稳得多。
- **与 NeuroCU 的设计取舍差异**：OS-Atlas 只解决「东西在哪」，完全不关心「怎么安全点下去、点完成没成、按钮是不是同名诱饵」；NeuroCU 解决的正是后半段闭环，但它的视觉盲区目前主要依赖 WinRT OCR 文字识别 + 模板重绑 + 通用 VLM 慢脑。换句话说，NeuroCU 在「图标按钮、无文字 Canvas 控件」上的视觉 grounding 深度，不如专门训过 grounding 数据的 OS-Atlas 类模型来得直接；而 OS-Atlas 若直接裸接 pyautogui 点击，也立刻失去了 NeuroCU 的发射时刻重绑与禁区保护。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **0–1000 归一化坐标空间天然兼容**：OS-Atlas 输出 0–1000 相对坐标 [13]，而 NeuroCU 契约层早就定义了 `norm1000` / `from_norm1000`（含 `norm1000_float` 浮点精度版本），`FovealPacker` 也有 `crop_norm1000_to_screen` 帮助函数把局部 ROI 裁剪里的归一化坐标正确映射回含 `screen_origin` 偏移的全局屏幕物理像素 [22]。这意味着未来把本地 OS-Atlas 权重封装成 NeuroCU 的一个 grounding provider 时，坐标系映射几乎零摩擦，且能避开副屏负坐标偏移陷阱。
  2. **bbox 输出辅助安全核验**：OS-Atlas 支持 `with bbox` 直接输出目标矩形框 [13]。NeuroCU 在纯视觉候选接入时，应优先让视觉模型输出 bbox 而非单点，再由代码检查 bbox 中心与边缘是否落入 `ForbiddenZoneGuard`、是否与同名相邻危险控件重叠，把纯视觉 grounding 也纳入证据链核验。

### 4.5 SeeClick

- **事实档案卡**（依据 [15][16]）：
  - **感知输入**：UI 截图 + 自然语言定位指令，基于 Qwen-VL 构建的视觉语言模型 [15][16]。
  - **动作空间**：输出 `(x, y)` 点坐标或 `(left, top, right, bottom)` 框坐标，各分量为 `[0, 1]` 闭区间内相对于图像宽高的十进制比例（官方建议点预测为主，因为模型主要针对点击点训练）[15]；仓库附带 `agent_tasks/` 下三个下游 GUI Agent 任务的训练与评测代码 [15]。
  - **安全闸 / 默认 DryRun**：研究型模型与评测代码库，不提供生产级安全闸或默认 DryRun 驱动契约（执行安全由下游承载任务的环境负责）。
  - **内置工作记忆 / 经验学习**：无独立代码级工作记忆组件；核心贡献在于**大规模 GUI grounding 预训练数据自动构建方法**（含首个从 Common Crawl 收集网页界面构建的开源大规模 Web GUI grounding 语料方法，配合 Widget Captioning、屏幕摘要等数据，官方数据处理脚本生成约 1M 样本量级训练集）[15]。
  - **零 LLM 规则回放**：提供 LoRA 微调脚本与 ScreenSpot 评测脚本，可重复执行固定测试集评测，但不是运行时规则宏回放系统。
  - **部署与隐私**：本地加载模型 checkpoint 推理完全离线可控（示例使用 `transformers` + `bf16` + `device_map="cuda"`）[15]；模型权重托管在 Hugging Face（`cckevinn/SeeClick`）[15]。训练阶段采集公开网页数据需要网络访问。
  - **开源协议**：GitHub 仓库 `LICENSE` 文件为 **Apache-2.0**（已核实）；同时 README 的 License 节明确注明：项目包含的部分数据集与模型 checkpoint 受其各自原始许可证约束，项目不额外施加超出原许可证的限制 [15]。使用时需同时检查 Qwen-VL 基座与所用数据条款。
  - **适合场景**：GUI grounding 学术研究、垂直领域界面元素定位微调（例如特定行业软件截图）、ScreenSpot 基准复现。
  - **公开基准口径**：官方 README 给出的 **ScreenSpot** grounding 评测表（平均点击命中率口径）：SeeClick 9.6B 平均 **53.4%**（移动端文本 78.0%、移动端图标 52.0%、桌面文本 72.2%、桌面图标 30.0%、Web 文本 55.7%、Web 图标 32.5%），对比同表 GPT-4V 平均 **16.2%**、CogAgent 18B 平均 **47.4%** [15]。注意这是**单步元素定位命中率（ScreenSpot）**，不是多步任务完成的 OSWorld 分数，不能混排。
- **它的强项是什么**：它较早系统性地证明了「视觉 grounding 是可以通过专门预训练数据显著增强的独立能力」，并开源了 ScreenSpot 基准（1200+ 条跨 iOS、Android、macOS、Windows、Web 的人工指令与 bbox 标注，细分 Text 与 Icon/Widget 两类）[15]。从数据看它桌面 Icon/Widget 项（30.0%）相对文本项（72.2%）明显更难——这精准揭示了纯视觉方案在**无文字图标按钮**上的普遍痛点 [15]。
- **与 NeuroCU 的设计取舍差异**：SeeClick 的目标是在学术基准上把「给一句话找图标位置」的精度做高；NeuroCU 的目标是让它点下去之后绝不误事。从 ScreenSpot 数据能看到，连专业 grounding 模型在桌面图标上也只命中约三成（53.4% 总均值中桌面图标项仅 30.0%）[15]——这从第三方学术证据侧面印证了 NeuroCU 为什么坚持 **UIA 本体感觉优先（Tier1）、OCR 文字兜底（Tier2）、视觉细看最后补位（Tier3）**：只要控件暴露 UIA，就不该让视觉模型去赌图标像素。反过来，对于完全不暴露 UIA 的 Canvas 或游戏画面，SeeClick 代表的纯视觉 grounding 能力又是不可或缺的兜底。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **建立 NeuroCU 自己的图标/文本分类 grounding 评测子集**：SeeClick 把 ScreenSpot 拆成 Text 与 Icon/Widget、桌面与移动/Web 六个格子报告，让短板一目了然 [15]。NeuroCU 目前的 OCR 测试集（126 图 / 158 干扰词）主要衡量文字查询；后续可参照 ScreenSpot 的分类方式，为 NeuroCU 三级路由补一组**无字图标按钮、相似图标干扰项**的离线评测集，专门量化 Tier3 纯视觉候选源上线后的真实收益与误点率。
  2. **数据构建思想反哺轨迹蒸馏**：SeeClick 用自动化方法从公开网页结构（Selenium 渲染 + DOM 提取）批量合成 grounding 数据 [15]。NeuroCU 的 `skill_distiller` 已经有了从成功轨迹提取语义目标与参数槽位的机制；借鉴这种「从结构化 DOM/UIA 树自动反推视觉目标标签」的思路，可以在离线仿真或测试阶段低成本生成更多合成训练/评估对，提升视觉路由在罕见软件上的覆盖。

### 4.6 补充开源桌面框架：Microsoft UFO（UFO / UFO² / UFO³）

- **为什么补充它**：前面除了 KimiCU 外，OpenAI/Anthropic 是闭源 API 模型服务，UI-TARS/OS-Atlas/SeeClick 主体是开源模型权重或 grounding 研究代码。为了覆盖「完整开源桌面 Agent 框架」这一维度，选择微软研究院开源、官方仓库与文档活跃可核实的 UFO（`https://github.com/microsoft/UFO`）[17][19]。
- **事实档案卡**（依据 [17][18][19]）：
  - **感知输入**：Windows UIA 控件树/控件属性 + 屏幕截图视觉多源融合，强调深度 Windows 系统集成 [17][18]。
  - **动作空间**：混合 GUI + API 动作（既支持 UIA 控件/鼠标键盘操作，也支持直接调用应用 API 或脚本动作）[17]；UFO² 为单 Windows 机器上的桌面 AgentOS 架构，UFO³ 扩展为基于 DAG（有向无环图）任务分解与 AIP 协议的多设备 Agent 协同编排 [17]。
  - **安全闸 / 默认 DryRun**：定位为直接操控真实应用的框架，非默认 DryRun；提供用户确认与运行时安全审查机制（随版本演进，详见官方文档安全章节）[17][19]。
  - **内置工作记忆 / 经验学习**：多智能体分层记忆设计（官方架构包含知识库与经验示例积累，用于改进 UIA 控件使用与任务规划）[17][18]。
  - **零 LLM 规则回放**：确定性 API/脚本动作一旦固化可由代码直接执行；高层 HostAgent 规划与异常重分解仍以 LLM 为主。
  - **部署与隐私**：框架在本地 Windows 机器运行（Python 3.10/3.11），LLM/VLM 通过配置文件（如 `ufo/config/config.yaml`）接入——接云端 GPT 类 API 时截图与控件信息会发往云端，接本地兼容端点时可本地化；官方支持 Python 包安装与详尽在线文档 [17][19]。
  - **开源协议**：**MIT**（已核实仓库 `LICENSE` 与 README 徽章）[17]。
  - **适合场景**：Windows 原生办公软件（Office、Edge、文件资源管理器、VS Code 等）多应用自动化研究、UIA+视觉+API 混合路线研究、跨设备多智能体工作流编排实验。
  - **公开基准口径**：官方仓库与文档提供 Windows Agent Arena 与 OSWorld 子集评测说明和脚本入口（随版本更新）[17][19]；不同版本（UFO、UFO²、UFO³）结果口径差异大，本文不摘抄未经统一协议复核的单一百分数。
- **它的强项是什么**：UFO 是 Windows 桌面 Agent 领域把 **UIA 控件感知、GUI 动作与 API 动作混合、分层规划（HostAgent 管跨应用全局协调，AppAgent 管单应用内精细操作）**结合得非常深入的开源工程 [17][18]。官方 README 直接强调「Deep Windows OS integration」「Hybrid GUI + API actions」，并持续演进到 UFO² 的 Windows 特定能力（如与 Windows 系统特性集成）和 UFO³ 的多设备 DAG 编排 [17]。它与 NeuroCU 在「深度用 UIA、混合通道优于纯像素」这一判断上高度同频。
- **与 NeuroCU 的设计取舍差异**：UFO 把智能分散在多个专职 Agent（HostAgent、AppAgent、评审/安全角色）之间的 LLM 对话与协作协议里，扩展性很强，但代价是每个动作周期内多次 LLM 调用、消息传递开销较大，延迟和 token 成本偏高；NeuroCU 刻意把分层决策收敛为**单进程确定性状态机 + 可选慢脑调用**，能用 `DualBrainRouter` 本地快反射或技能组块解决的步骤坚决不调模型，并给每次慢脑重规划设硬次数上限。UFO³ 的多设备网络编排（Galaxy / DAG / AIP）目前超出 NeuroCU 单机 Windows 运行时的范围。
- **NeuroCU 从中学到了什么 / 后续改进方向**：
  1. **API / 连接器通道提升到更高优先级**：UFO 的 Hybrid GUI + API 思路与「connector first, browser second, screen last」哲学相通——只要目标软件暴露了官方 API、COM 接口、命令行或文档脚本接口，直接调 API 永远比点像素稳。NeuroCU 在 GUI 层已经践行「能用 UIA Value/Invoke 就不点像素」，下一步可以把外部业务 API/脚本调用封装为驱动层之上的更高优先级执行通道（与 UIA 共享同一套 `EvidenceLevel` 业务证明回调和 `ApprovalLedger` 审批闸），做到「连接器优先、UIA 其次、像素最后」。
  2. **Host/App 两级目标分解的经验固化**：UFO 的 HostAgent / AppAgent 分层对多窗口、多软件串联任务（如「从 Excel 抄数据 → 切到 ERP 客户端录入 → 回网页提交审核」）很有启发。NeuroCU 的 `WorkingMemory` 子目标栈（默认深度上限 5）已经支持子目标层级，后续可探索将跨应用子目标轨迹按应用窗口指纹分段存入 `EpisodicMemory` 和技能库，实现跨应用宏的分段重绑，而不必靠多个模型角色互相发消息。
  3. **DAG / Checkpoint 断点恢复**：UFO³ 用 DAG 表达子任务依赖关系，节点完成状态清晰 [17]。NeuroCU 的 `idempotent_exec` 已有 checkpoint 续跑与可逆补偿，未来可参考 DAG 拓扑显式声明「哪些步骤互不依赖、哪些失败只需重跑本分支」，让恢复引擎在局部失败时只重试受影响子图而不是重跑整批线性步骤。

---

## 5. NeuroCU 自身短板与已知边界诚实清单

一份有公信力的竞品对比，必须把自己不方便说的短板摆在台面上。以下清单与公开仓库 README「已知边界（诚实清单）」一节口径一致 [22]，并结合横向对比进一步展开：

1. **平台范围仅限 Windows 深度落地**：当前深度驱动、实测与验收均面向 Windows（UIA COM、Win32 消息、GDI 抓屏、WinRT OCR）；**Linux 与 macOS 原生驱动尚未实现**。相比之下，UI-TARS、SeeClick、OS-Atlas 的纯截图模型思路天然跨平台，Anthropic 参考实现与 OpenAI 示例环境也更偏向 Linux 容器/跨平台环境。若你的主力环境是 macOS 或 Linux 桌面，KimiCU（macOS 版官方插件）或 UI-TARS 桌面版是更现成的选择 [12][20]。
2. **尚未参加 OSWorld / WindowsAgentArena 官方打榜**：NeuroCU 没有官方公开榜单分数，自建 Bench v2（如语义重绑抗漂移三臂配对仿真）和 SimWorld 衡量的是特定机制在可控环境下的表现，**不代表真实大模型在开放桌面任务上的端到端任务成功率**。在缺乏同协议跑分这一点上，它与 OpenAI CUA、UI-TARS-1.5 等已公布官方自测基准的方案存在透明度差距 [1][8]。
3. **UIA 依赖目标应用暴露控件**：Tier1 快通道的 0 token、毫秒级优势建立在软件正确实现 UI Automation 的前提上。对于自绘 Owner-drawn 控件、部分 Qt/Electron 自绘视图、游戏渲染画面、Canvas 画布、远程桌面视频流画面，UIA 树要么为空要么只给一个大画布矩形，此时 NeuroCU 会退化到 Tier2/Tier3（OCR 与中央凹视觉），延迟从毫秒级升到数百毫秒级，定位精度也更依赖界面文字质量。KimiCU 官方文档同样提醒 web 和自定义控件的 UIA bounds 可能错误或缺失，需要以截图为准 [23]——这是行业共同物理现实，不是哪家独有。
4. **纯视觉复杂游戏 / Canvas 自绘界面是明显弱项**：NeuroCU 的视觉兜底以 WinRT OCR 文字识别 + 模板重绑 + 外部通用 VLM 慢脑为主，**仓库本身不内置一个像 UI-TARS 或 OS-Atlas 那样专门训练过的端到端 GUI grounding 模型权重**。在纯图形无文字按钮、动态游戏画面、复杂图标网格上，其零样本定位能力弱于专用视觉 grounding 模型。且中央凹 OCR 增强平均端到端耗时约 **502 ms**（适合按需触发而非每步执行），对 12px 小数字等字形的 OCR 固有误识无法靠放大修复（合成小数字场景 Top-1 仅 25%）[22]。
5. **复杂开放任务的慢脑质量依赖外部模型**：`DualBrainRouter` 的本地快反射与本地启发式规划器只覆盖明确指令和演示级场景；面对陌生软件的多步推理、开放语义理解，规划质量取决于你接入的 LLM/VLM（需要 API 费用或本地 GPU 算力）。NeuroCU 的安全与验证模块能保证「模型错了不乱点、点坏了能拦截」，但**不能把弱模型的规划能力凭空变成强模型**。
6. **安全契约存在明确的边界条件**：红队测试与补丁修复大幅提高了护栏强度，但仍有客观边界：
   - 精确像素 ROI 二次核验要求调用方在签发与核销令牌时**都正确传入**精确 ROI 哈希；只传宽松 dHash 时精度受哈希粒度约束。
   - 本地技能库 HMAC 密钥防的是磁盘技能文件被离线篡改，**不防同一台机器上已经拿到目录完全读写权限的恶意进程**（攻击者可直接读密钥或调库接口）。
   - 面积在 `6000–50000 px²` 之间的中型弹窗在注意熔断冷却期内，主要靠 `critical_window_changed` 标志与后置验证器兜底，不如巨型覆盖弹窗（≥50,000 px²）强制越过熔断那么激进。
   - 提示注入盾（零宽字符剥离、NFKC 归一化、不可信数据块包裹）属于**工程缓解而非绝对免疫**——界面里精心伪装的自然语言指令仍可能误导外部慢脑，这一点与 OpenAI、Anthropic 官方文档承认注入风险无法根除的立场一致 [1][6]。
7. **宿主环境与权限限制**：
   - 部分 Windows 安全软件会拦截硬件级 `SendInput` / `mouse_event`，因此 `AdaptiveInputDriver` 默认关闭硬件兜底（`enable_hardware_fallback=False`）并优先用 UIA Value 与窗口消息；在游戏反作弊或强隔离桌面环境中，窗口消息通道也可能被拒绝或行为异常，必须先在目标环境实测 [22]。
   - 与 KimiCU 一样，真实键鼠操作需要解锁且可交互的桌面会话；锁屏、安全桌面（UAC 弹窗桌面）或断开的远程会话下无法靠纯软件正常点击 [20][23]。操作以管理员权限运行的目标窗口时，NeuroCU 进程本身也需要匹配权限（KimiCU 官方文档称之为「权限对等」原则 [20]）。
   - Electron / React 受控输入框的「UIA `SetValue` 改了 DOM 文本但前端框架内部状态未更新」问题，NeuroCU 通过 `prefer_wm_char=True` 缓解，但该选项需要调用方按场景显式开启；盲目追求速度只用 UIA 设值仍可能遇到发送按钮状态不刷新 [22]。
8. **社区与生态规模仍在成长早期**：与 OpenAI、Anthropic 的成熟 API 生态、UI-TARS 庞大的开源模型社区或 UFO 的多研究机构用户群相比，NeuroCU 属于较新的开源项目，第三方插件、现成技能市场与跨平台适配生态尚待积累。选择 NeuroCU 意味着看重它的架构理念和本地可审计性，并愿意在初期投入一定的工程配置与测试。

---

## 6. 参考资料清单

> 以下 URL 均于 2027-01-01 前通过 WebSearch 检索及实际抓取官方页面/仓库文件核实（`LICENSE` 文件直接读取原文确认）。正文中的 `[n]` 对应下列编号；KimiCU 的接口机制同时核对了随官方插件分发的 `SKILL.md`、`references/api.md`、`references/repl.md` 原文（不含任何本机安装路径）。

1. **[1]** OpenAI 官方博客：《Computer-Using Agent》（2025-01-23，CUA 技术原理、OSWorld 38.1% / WebArena 58.1% / WebVoyager 87% 官方口径、步数 scaling 与人类 72.4% 基线、Operator 安全分层与 Watch mode）：
   https://openai.com/index/computer-using-agent/
2. **[2]** OpenAI 官方系统卡：《Operator System Card》（Operator/CUA 安全测试、风险缓解与部署边界，由 [1] 官方页面直接链接）：
   https://openai.com/index/operator-system-card/
3. **[3]** OpenAI 官方开发者文档：《Computer use》（Responses API `computer` 工具与 `ComputerToolset` SDK driver 模式、代码执行路径、`before_action` / `pending_safety_checks` 人工审批、从 `computer-use-preview` 迁移与安全运行建议）：
   https://developers.openai.com/api/docs/guides/tools-computer-use
4. **[4]** OpenAI 官方示例仓库：`openai/openai-cua-sample-app`（Playwright / PyAutoGUI 示例实现；`LICENSE` 为 MIT，已读取核实）：
   https://github.com/openai/openai-cua-sample-app
5. **[5]** Anthropic 官方博客：《Claude 3.5 Sonnet 升级与 computer use 公测》（2024-10-22，公测发布时间与 OSWorld 截图类 14.9%、更多步数 22.0% 官方自报口径）：
   https://www.anthropic.com/news/3-5-models-and-computer-use
6. **[6]** Anthropic 官方文档：《Computer use tool》（当前 `computer_toolset_20260801` 17 个成员工具、`zoom` 与坐标空间规则、批量动作顺序执行与失败跳过回执、提示注入分类器、Docker/Xvfb 参考环境、token 与截图管理、数据保留与 ZDR 说明；含早期 `computer_20250124` 迁移说明）：
   https://docs.anthropic.com/en/docs/agents-and-tools/tool-use/computer-use-tool
7. **[7]** Anthropic 官方参考实现仓库目录：`computer-use-demo`（仓库 `anthropics/claude-quickstarts` 根 `LICENSE` 已核实为 MIT）：
   https://github.com/anthropics/claude-quickstarts/tree/main/computer-use-demo
8. **[8]** ByteDance 官方仓库：`bytedance/UI-TARS`（README 含 UI-TARS-1.5 发布信息、三种 prompt 模板、`ui_tars` 动作解析代码、OSWorld 100 步口径与 7B/72B 分规模对比表、ScreenSpot-V2 / ScreenSpotPro 成绩、Limitations 与坐标处理指南链接）：
   https://github.com/bytedance/UI-TARS
9. **[9]** ByteDance UI-TARS 代码仓库 LICENSE（Apache License 2.0 原文）：
   https://github.com/bytedance/UI-TARS/blob/main/LICENSE
10. **[10]** UI-TARS 原始技术报告（arXiv）：《UI-TARS: Pioneering Automated GUI Interaction with Native Agents》：
    https://arxiv.org/abs/2501.12326
11. **[11]** UI-TARS-1.5-7B 官方开源模型卡（Hugging Face `ByteDance-Seed/UI-TARS-1.5-7B`，frontmatter 标注 `license: apache-2.0`）：
    https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B
12. **[12]** ByteDance 桌面应用官方仓库：`bytedance/UI-TARS-desktop`（Agent TARS CLI / Web UI / MCP 与 UI-TARS 桌面版本地、远程 operator；README 声明 Apache-2.0）：
    https://github.com/bytedance/UI-TARS-desktop
13. **[13]** OS-Atlas 官方代码仓库：`OS-Copilot/OS-Atlas`（ICLR 2025、Base-4B 基于 InternVL2-4B / Base-7B 基于 Qwen2-VL-7B-Instruct、0–1000 归一化点或 bbox 输出说明与推理代码；`LICENSE` 原文已核实为 Apache-2.0）：
    https://github.com/OS-Copilot/OS-Atlas
    代码 LICENSE 直链：https://github.com/OS-Copilot/OS-Atlas/blob/main/LICENSE
14. **[14]** OS-Atlas 论文（arXiv）：《OS-ATLAS: A Foundation Action Model For Generalist GUI Agents》：
    https://arxiv.org/abs/2410.23218
15. **[15]** SeeClick 官方代码仓库：`njucckevin/SeeClick`（ACL 2024、基于 Qwen-VL 的推理代码、`[0,1]` 相对点/框坐标说明、ScreenSpot 完整评测表、License 节原始许可声明；`LICENSE` 文件已核实为 Apache-2.0）：
    https://github.com/njucckevin/SeeClick
    代码 LICENSE 直链：https://github.com/njucckevin/SeeClick/blob/main/LICENSE
16. **[16]** SeeClick 论文正式发表版（ACL 2024 Anthology）：《SeeClick: Harnessing GUI Grounding for Advanced Visual GUI Agents》：
    https://aclanthology.org/2024.acl-long.505/
    arXiv 版：https://arxiv.org/abs/2401.10935
17. **[17]** Microsoft UFO 官方仓库：`microsoft/UFO`（UFO² 桌面 AgentOS 与 UFO³ Galaxy 多设备 DAG 编排介绍、深度 Windows 集成与 Hybrid GUI + API 特性、`LICENSE` 为 MIT）：
    https://github.com/microsoft/UFO
    MIT LICENSE 直链：https://github.com/microsoft/UFO/blob/main/LICENSE
18. **[18]** UFO² 论文（arXiv）：《UFO²: The AgentOS（桌面 AgentOS）》：
    https://arxiv.org/abs/2504.14603
19. **[19]** Microsoft UFO 官方文档站（安装配置、模型配置、基准说明）：
    https://microsoft.github.io/UFO/
20. **[20]** Kimi Code 官方文档：《Plugins》——「官方插件 / Kimi Computer Use」章节（核实日公开版本 v0.5.4；macOS 后台静默与 Windows 键鼠占用差异、Win10 1903+/Win11 x64 系统要求、权限对等、管理员运行要求及「涉及资金、账号和对外发布不建议使用」提示）：
    https://www.kimi.com/code/docs/kimi-code-cli/customization/plugins.html
21. **[21]** OSWorld 论文（arXiv）：《OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments》（评测集与任务设定原始出处）：
    https://arxiv.org/abs/2404.07972
22. **[22]** NeuroCU 公开开源仓库（`neurocu`（本仓库），Apache-2.0；README 六大仿生根儿说明、本机实测与仿真口径声明、与 KimiCU 精简对比、已知边界与许可证声明）：
    ../README.md
23. **[23]** KimiCU 官方接口契约（随官方 Windows 插件分发的 `SKILL.md` 与 `references/api.md`：`js` 工具初始化、`list_windows`/`get_window_state`/`WindowState` 类型、`element_index` 与 `screenshotId` 点击规则、`type_text` 剪贴板契约、`set_value`/`perform_secondary_action` 支持模式、指针滑行与 24px 中断、遮挡/终端/组合键保护、`computer_use_busy` 租约、`open_panel` 管理员模式流程；安装与官方说明见 [20]）：
    https://www.kimi.com/code/docs/en/kimi-code-cli/customization/plugins.html
24. **[24]** KimiCU 持久运行与内核契约（随官方插件的 `references/repl.md`：cell 默认超时 30,000ms / 上限 600,000ms、超时销毁 worker 不回滚 GUI 副作用、`js_reset` 清空绑定、`nodeRepl.write` 输出、Node 内置模块与文件/进程访问限制、`js_add_node_module_dir`；Kimi Code 开源宿主仓库 `MoonshotAI/kimi-code`）：
    https://github.com/MoonshotAI/kimi-code

---

*本文遵循客观、可核实、不夸大的对比原则。若读者发现引用页面更新导致机制或分数口径变化，欢迎通过公开仓库 Issue 附最新官方链接指正。*

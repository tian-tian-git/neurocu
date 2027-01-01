# NeuroCU 与市面主流 Computer Use 的横向对比与改进借鉴

> **重要口径声明（非统一跑分，严禁直接横比分数）**
> - 本文对市面系统的描述基于**公开资料、公开技术报告、官方模型卡/发布说明与公开综述引用**，做的是**架构机制层面的对比**，而非同一台机器、同一个模型版本、同一套步数预算下的统一跑分。
> - OSWorld、WebVoyager、WebTailBench 等公开分数高度受**底座模型版本、提示词/动作空间设计、最大步数预算（如 15 步 / 50 步 / 100 步）、评测集版本（OSWorld 原版 vs OSWorld-Verified）与评分器口径**影响。**不同来源、不同年代的百分比不能直接横向比大小。**
> - **NeuroCU 尚未在 OSWorld 或 WindowsAgentArena 官方评测环境中跑出官方榜单分数**，本文绝不编造 NeuroCU 的官方分数。文中 NeuroCU 的数字均明确标注为“本机实测”或“自建可复现仿真协议（非官方榜分）”。

## 1. 市面主流 Computer Use 六条技术路线

### ① 纯像素截图 + 坐标派：Anthropic Claude Computer Use、Google Gemini Computer Use

- **代表系统与公开事实**：
  - **Anthropic Claude Computer Use**（来源：Anthropic 2024 年 10 月公开的 `computer use` 工具发布说明与后续 Claude 模型文档）：模型接收屏幕截图，输出鼠标移动/点击坐标、滚动与键盘输入（`computer` 工具），运行在开发者提供的沙箱或虚拟机桌面里。
  - **Google Gemini Computer Use**（来源：Google DeepMind / Google AI for Developers 公开的 Gemini Computer Use 模型发布说明与 API 文档，如 Gemini 2.5 Computer Use 系列）：基于 Gemini 视觉理解能力，根据截图和目标输出界面动作（点击、输入、拖拽、滚动等坐标类函数调用），主要面向浏览器及通用 GUI 环境。
- **路线优点**：不依赖应用是否暴露无障碍树（A11y）或 DOM，理论上任何能显示成像素、能接受鼠标键盘的软件都能操作；动作空间与模型视觉训练天然对齐，通用性强。
- **路线结构性短板**：坐标是“当下屏幕快照的函数”，在模型思考的几秒里窗口移动、弹窗弹出或列表重排，坐标就失效（“点击过去”）；全屏高分辨率截图 token 昂贵，缩略图又让 12–14px 小字模糊；若缺乏动作后状态核验，模型容易把“发出了点击”当成“完成了点击”。

### ② 专用端到端 CUA 模型派：OpenAI CUA / Operator、ByteDance UI-TARS 系列、Microsoft Fara-7B

- **代表系统与公开数字（附口径）**：
  - **OpenAI CUA / Operator**（来源：OpenAI 2025 年 1 月 `Operator` 发布说明与 `Operator System Card` / CUA 公开材料）：把截图视觉编码、GUI 坐标 grounding 与动作推理端到端训练进专用 Computer-Using Agent 模型，通过远程云端浏览器虚拟环境执行任务。**公开早期 OSWorld 参考值为 38.1%（OpenAI 2025 年发布 CUA 时的官方公开口径，对应特定模型版本与评测设置）**。
  - **ByteDance UI-TARS / UI-TARS-2**（来源：字节跳动公开的 *UI-TARS: Pioneering Automated GUI Interaction with Native Agents* 技术报告及后续 UI-TARS-2 公开技术材料/综述引用）：原生 GUI 视觉语言模型，统一动作空间、屏幕截图 grounding 与推理轨迹（System-2 式思考）。**UI-TARS-2 的 OSWorld 47.5% 为公开综述/报告引用口径**（不同综述引用的步数与模型变体可能不同，故仅作量级参考）。
  - **Microsoft Fara-7B**（来源：微软公开的 Fara-7B 模型卡与技术博客/报告）：70 亿参数级专用电脑操作模型，强调视觉输入预测鼠标键盘动作。**公开报告 `WebTailBench` 上为 38%（微软公开口径，特定评测子集与协议）**。
- **路线优点**：针对 GUI 定位与界面语义专门训练，grounding 精度远高于直接把通用聊天模型塞进截图循环；7B 级模型（如 Fara-7B）展示了本地/低算力部署潜力。
- **路线短板**：模型权重与特定平台/环境耦合，升级底座或换桌面环境（Windows 原生客户端 vs Web）成本较高；端到端模型若不做外部事务/安全包装，依然难以单独解决“非幂等重试、非空文本防覆盖、跨步骤业务对账”等系统工程问题。

### ③ 结构化 DOM / 无障碍树引用派：Microsoft Playwright MCP、Anthropic Browser Use 工具、Browser Use 开源框架

- **代表系统与公开数字（附口径）**：
  - **Microsoft Playwright MCP**（来源：微软 Playwright 团队公开的 `playwright-mcp` 项目 README 与文档）：基于浏览器无障碍快照（accessibility snapshot）生成带 `ref` 的元素列表，模型通过 `ref` 调用 `browser_click` 等工具，不依赖像素坐标猜测，利用 Playwright 自动等待与动作性检查。
  - **Anthropic Browser Use 工具**（来源：Anthropic 公开的浏览器/计算机使用工具文档）：面向浏览器页面的结构化元素提取与引用交互，减少纯像素点击负担。
  - **Browser Use（开源框架，`browser-use`）**（来源：`browser-use` 开源项目 GitHub 与官方文档）：把页面 DOM 可交互元素提取为带 `index` 的列表交给 LLM，模型输出元素 `index` 执行点击/输入。**公开早期在 `WebVoyager` 报告过约 89% 成功率（早期版本、特定模型与当时 WebVoyager 测试协议口径）**，该数字属于 2024–2025 早期浏览器智能体评测语境，不能与后来的 OSWorld-Verified 分数混用。
- **路线优点**：在 DOM/A11y 完整的页面里定位极其精准、上下文比截图小、跨分辨率稳定；`ref`/`index` 减少了坐标幻觉。
- **路线短板**：主要覆盖浏览器 DOM（或标准 A11y 控件），对 Canvas 自绘、游戏画面、部分 Electron 自绘客户端或 A11y 缺失软件存在盲区；如果上层缓存 `ref`/`index` 而不做失效重查，DOM 重渲染后照样会点错元素（引用漂移）。

### ④ 视觉解析器 + 通用 VLM 混合派：OmniParser、UGround

- **代表系统与公开事实**：
  - **OmniParser（微软，Microsoft Research）**（来源：微软公开论文 *OmniParser: Screen Parsing Tool for Pure Vision Based GUI Agent* 及开源项目）：用专用图标/文本检测模型与图标描述模型，加 OCR 识别屏幕上的文字和可交互区域，生成 **Set-of-Mark（SoM）带编号标注图**交给 GPT-4V 等通用 VLM 规划器，让 VLM 输出编号再映射回坐标。把“在哪里”外包给检测/OCR 解析器，把“做什么”留给通用 VLM。
  - **UGround**（来源：UGround 公开论文与项目主页 *UGround: Universal Visual Grounding for GUI Agents*）：强调**纯视觉通用 grounding 模型**（不看 A11y 树，只看截图与目标指令输出元素坐标），可与上层通用规划器组合，避免依赖容易缺失或带噪声的平台无障碍树。
- **路线优点**：缓解通用 VLM 直接预测像素坐标的弱项，同时保留对非标准界面的覆盖；SoM 标注让模型用离散编号指代区域，比直接猜 `(x, y)` 稳定。
- **路线短板**：感知流水线多一个视觉解析/OCR 环节就多了延迟与误检传播（解析器框错，规划器再聪明也点错）；图标/文字框检测对重叠遮挡、密集列表、动态浮层仍可能漏框或重框；大多仍需每一步跑视觉解析 + VLM 推理。

### ⑤ 分层多智能体框架派：Agent S2/S3、Microsoft UFO2、UiPath ScreenPlay

- **代表系统与公开数字（附口径）**：
  - **Agent S2 / Agent S3（Simular AI）**（来源：Simular AI 公开的 Agent S2 技术报告/论文 *Agent S2: A Compositional Generalist-Specialist Framework for Computer Use Agents* 及后续 Agent S3 公开材料）：层级化任务规划（高层规划器拆子目标 + 底层执行器）、经验记忆（ procedural memory / 经验检索）与独立 grounding 专家模块。**Agent S2 公开报告 50 步预算下 OSWorld 33.7%（第三方报告/公开材料引用口径，非与 ①–④ 统一协议实测）**；后续 S3 进一步提升了长流程表现（公开分数受版本与预算影响，不列具体未核实数字）。
  - **Microsoft UFO / UFO²（微软）**（来源：微软公开的 UFO / UFO² 论文与开源文档）：专为 Windows 桌面设计的多智能体框架，区分 HostAgent（宿主/全局协调）与 AppAgent（应用内操作），深度结合 Windows **UIA 控件树与截图视觉**双通道感知，支持多应用协同与知识库增强。
  - **UiPath ScreenPlay**（来源：UiPath 公开的 ScreenPlay / Agentic Automation 产品与技术介绍）：结合 planner（任务规划）、pixel grounder（像素级定位）与 DOM 元素理解的混合企业自动化智能体，背靠 RPA 工作流与有人值守/无人值守编排体系。
- **路线优点**：工程体系完整，承认“一个提示词打天下”不现实，引入规划/执行/定位分工、记忆和领域知识；UFO2 等证明 UIA + 视觉混合在 Windows 原生软件上很有价值。
- **路线短板**：多智能体角色多意味着 prompt 拼装、消息传递与模型调用次数多，单步延迟与 token 成本偏高；Agent S2 类系统若步骤间缺乏硬幂等与物理状态对账，仍依赖高层模型从长上下文中判断有没有重复执行。

### ⑥ 终端 / 连接器优先派：Claude Cowork、Open Interpreter

- **代表系统与公开事实**：
  - **Claude Cowork**（来源：Anthropic 公开的 Cowork 产品说明与公开报道/分析）：公开理念强调 **“connector first, browser second, screen last”**——能用 API/MCP 连接器直接读写 Slack、日历、文档等服务时绝不操作 GUI；连接器没有覆盖时才走浏览器自动化；最后才退到屏幕像素操作。
  - **Open Interpreter**（来源：Open Interpreter 开源项目 GitHub 与官方文档）：终端/代码执行优先，让模型编写并运行 Python/Shell 脚本直接调用文件系统、库或系统命令完成任务，必要时再辅以桌面交互。
- **路线优点**：可靠性哲学非常正确——结构化 API/命令行调用远比像素点击确定、快速、可审计；Open Interpreter 在文件批处理、数据处理等任务上效率碾压模拟鼠标点窗口。
- **路线短板**：面对没有 API/连接器、封闭的老旧 Windows 客户端、自定义桌面控件或必须在特定 GUI 软件内完成的业务审核流程时，“连接器优先”就没有抓手，最终仍需退回屏幕/无障碍层。NeuroCU 的场景恰好聚焦在这一层“屏幕最后兜底但必须可靠”的区域，同时借鉴“更确定通道优先”的思想（用 UIA 属性读写替代像素点击）。

## 2. 九大维度横向对比表

> 表中各列概括该路线**典型实现**的常见设计（个别项目存在特例，以各系统官方文档为准）；NeuroCU 列描述当前主树真实具备的机制（代码位置可查）。

| 对比维度 | ① 纯像素坐标派（Claude CU / Gemini CU） | ② 端到端 CUA 模型派（CUA / UI-TARS / Fara） | ③ DOM/A11y 引用派（Playwright MCP / Browser Use） | ④ 视觉解析+SoM 派（OmniParser） | ⑤ 分层多智能体派（Agent S / UFO2 / ScreenPlay） | ⑥ 连接器优先派（Cowork / Open Interpreter） | **NeuroCU（本项目）** |
|---|---|---|---|---|---|---|---|
| **感知输入** | 纯全屏截图为主 | 截图视觉编码为主（部分可混文本指令/历史） | DOM / 无障碍树快照为主 | 截图 → 检测+OCR+图标描述 → SoM 标注图 | UIA/DOM + 截图多源混合（如 UFO2） | 连接器 API / 终端文本优先，屏幕兜底 | **三级混合路由 + 本体感觉优先**：Tier1 UIA（零 OCR 零 token）→ Tier2 粗 OCR（带像素墨迹带校验）→ Tier3 按需中央凹增强；另有 `browser_cdp` DOM 融合与 `FovealPacker` 低清全局+原生 ROI |
| **元素定位与抗漂移** | 固定坐标，思考期间界面变动即漂移 | 模型重看截图重算坐标（仍受截图时延影响） | `ref`/`index` 引用，DOM 重渲染后旧 index 可能失效 | 检测框编号映射坐标，依赖重跑解析器刷新 | 重规划 + grounding 模块重定位 | API 参数标识对象，天然不依赖像素位置 | **`TargetRef` 语义引用 + `FireTimeBinder` 发射时刻重绑**：执行前一刻按 `automation_id`/唯一名称+父链等重解析，丢失/禁用/遮挡/歧义时返回 `point=None` 拒点；N=10000 精确名称索引加速 ~247.8 倍 |
| **环境覆盖范围** | 全桌面（VM/远程桌面截图） | 浏览器与桌面（取决于托管环境，Operator 偏云端浏览器） | 主要限浏览器页面或标准 A11y 软件 | 全桌面像素（不依赖 A11y） | 全桌面（UFO2 深度绑定 Windows） | 文件/终端/有 API 的服务最强；封闭 GUI 最弱 | **当前专注 Windows 全桌面 + 隔离无头浏览器 CDP**：标准 Win32/WPF/WinUI 走 UIA，自绘/Canvas 盲区退 OCR 与中央凹（**暂不支持 Linux/macOS 驱动**） |
| **动作后验证** | 主要靠再截屏给模型看，是否核对取决于提示词 | 模型下一步看截图自行判断 | Playwright 自动等待与动作性检查；业务结果仍需模型判断 | 下一轮重新解析屏幕比对 | 反思/评审智能体检查轨迹 | API 返回值/命令退出码较明确 | **L1–L5 证据阶梯 + 强制读回 + 独立业务证明**：区分“已派发 L1 / OS 回执 L2 / 像素变化 L3 / 局部后置条件 L4 / 独立业务证明 L5”，剥离模型自报的 `business_verified` 标签；文本写入强制 `read_value`/`verify_fn` 读回 |
| **失败自愈与防死循环** | 多靠模型上下文自我纠偏，易重复点同一位置 | 端到端模型重推理，长程容易陷入重复动作 | 报错后由外部 agent 循环重试 | 解析失败重解析，缺系统级恢复预算 | 规划器重拆子目标 + 经验记忆（相对强） | 脚本异常栈反馈给模型改代码 | **内置 L1–L5 自愈状态机 + 硬预算熔断**：R-L1 本地轻纠偏（零模型）→ R-L2 安全关窗 → R-L3 深重绑/感知升级 → R-L4 限 2 次重规划 → R-L5 转人工；50 连败第 7 次熔断转人工，后 43 次零自动重试 |
| **重复任务成本** | 每一步都要截图并问大模型，token/延迟高 | 每步一次专用模型推理（成本低于通用大模型但仍非零） | 每步一次 LLM 文本调用，无需图像但消耗上下文 | 每步跑视觉解析器 + VLM 调用 | 多个智能体角色叠加调用，成本较高 | 脚本写好一次后可零模型反复运行 | **技能蒸馏 + 基底神经节组块零模型回放**：仅收 L4/L5 验证轨迹、HMAC 防篡改、参数槽位校验、窗口平移可重定位；实测换参数与窗口偏移回放 `llm_calls_used=0` |
| **输入副作用防护** | 依赖系统/提示词确认，原生工具层覆盖保护有限 | 模型安全对齐 + 宿主确认闸 | `fill` 直接替换值，无统一防误覆盖业务校验 | 同 ①，由外层 agent 包装决定 | 依框架权限配置 | 脚本权限即副作用边界（命令行破坏力大） | **`text_guard` 非空防覆盖**（未确认 `replace` 一律 `blocked_by_guard`）+ **幂等事务**（丢回执复探，物理输入 1 次、提交 1 次）+ `AdaptiveInputDriver` 多通道精确 `EM_SETSEL` 追加 |
| **安全审批默认策略** | 云端沙箱隔离为主，具体由部署方加确认 | Operator 云端虚拟环境 + 高风险确认/接管机制 | 浏览器沙箱/会话隔离 | 由承载它的规划器决定 | 企业编排权限/审批（ScreenPlay 等）或开源自由配置 | 本地代码直接执行，常需用户确认命令 | **默认 DryRun + 密码学审批硬绑定**：默认 `allow_real_input=False`（`real_input_sent=false`）；HMAC-SHA-256 审批令牌绑定动作摘要+ROI dHash（critical 0 容差）+精确像素 SHA-256+TTL+nonce、一次性原子核销防重放；窗口标题白名单 fail-closed；键盘检查绑定 `active_focus_rect` 防诱饵绕过；提示注入盾剥离零宽字符并包裹不可信数据 |
| **运行环境（云端 vs 本地）** | Anthropic 开发者自托管 VM；Google API + 用户/云环境 | OpenAI Operator 云端托管浏览器；UI-TARS/Fara 可自部署模型 | 本地或自托管浏览器自动化 | 本地解析模型 + 云端或本地 VLM API | 本地/企业服务器运行框架 | 本地终端或本地 agent 进程 | **本地优先、可完全离线**：核心闭环、UIA、WinRT OCR、仿真、DryRun 与技能宏回放均在本机运行、无需云端；外部 VLM/LLM 为可选慢脑插件（`providers/` 支持多厂商或本地 OpenAI 兼容端点） |

## 3. NeuroCU 的差异化优势（为什么“仿生根儿”是真优势）

NeuroCU 的差异化不是多叠几个 agent 名字，而是把**人类视觉神经与大脑长期进化出的感觉—运动分工**变成了可测试的代码机制：

### 3.1 中央凹主动视觉：看不清就凑近、暗底就反相，而不是把整屏硬塞给模型

人类视网膜只有中央凹是高分辨率的，周边视野负责发现“哪里值得看”，再通过扫视（saccade）把中央凹移过去。NeuroCU 把它落到两条线上：

- **给 VLM 的感知打包**（`vision/fovea_pack.py` `FovealPacker`）：低分辨率全局网格概览 + 最多 3 个原生分辨率 ROI 裁剪 + Top-K（≤40）紧凑 UIA 控件表 + `FOVEATE` 主动转移注视点动作，避免全屏缩略图糊掉小字。
- **给文字定位的两级中央凹 OCR**（`ocr/` 与三级路由 Tier3）：先粗扫整屏，再从粗扫词框中心与 4×3 注意网格提出候选 ROI，施加 **2.5x/3x 放大+对比度拉伸、暗底反相、Otsu 二值化**三种变体，局部采用**严格整行相等裁决**（`Save` 绝不命中 `Save As`，`保存` 不命中 `保存并关闭`），并把 ROI 框用 `floor/ceil` 外包映射回屏幕坐标（往返误差 ≤1px 级测试保障）。
- **实测结果（126 张合成 UI 图 / 158 个相似干扰词 query，WinRT `zh-Hans-CN`，零 ground truth 输入给识别器）**：
  - 整屏纯 OCR Top-1 点击命中 **48.10%（76/158）** → 中央凹增强后 **73.42%（116/158）**，净提升 **+25.32 个百分点**，**救回基线失败 40/82 例、新增回退 0 例**；
  - 分场景：暗色模式（B）从 **41.67% → 83.33%**（+41.67pp），干扰标签（D）从 **52.08% → 87.50%**，小数字（C，12–14px）从 **8.33% → 25.00%**；
  - 命中方式分布：粗扫 66、放大 51、反相 35、Otsu 6——证明三种变体确实各自在干活，不是摆设。
- **代价也如实说**：增强后平均端到端延迟 **502.01 ms**（粗扫 55.37 ms + 平均新增 446.64 ms），剩余 42 个失败主要来自 OCR 引擎本身的字形误读（如 12px 的 `11` 被识别为空、`¥1,299.00` 小数点/千分位识别偏差），放大救不了错字。这正是我们坚持 UIA 本体感觉为主、中央凹按需细看的原因。

### 3.2 背侧快通道与三级混合路由：能用 UIA 绝不 OCR，能用本地重绑绝不问大模型

- **三级混合路由**（`hybrid_router/`）把“感知通道选择”做成显式状态机：Tier1 UIA（本体感觉）→ Tier2 粗 OCR（并用像素行投影核对墨迹带，拦截中文小字偏移 15–20px 的假框）→ Tier3 中央凹细看（带模糊候选邻域优先排序与预算止损）。OCR 引擎采用**懒加载**，Tier1 命中时连 PowerShell worker 都不拉起。
- **实测路由基准**（同一批 158 query，UIA 暴露率按哈希确定性抽样，各场景使用独立全新 LRU 缓存，不共享预热）：
  - **S1 场景（模拟典型桌面软件，UIA 实际暴露率 79.8%）**：综合命中 **95.57%（151/158）**，相对纯中央凹的 73.42% 提升 **+22.15pp**；平均延迟 **52.02 ms** vs 纯中央凹 **224.90 ms**，提速 **4.32 倍**（p95 为 1.55x）；
  - **Tier1 UIA 覆盖子集**：S1 的 126 个覆盖 query 全部走 Tier1，命中率 **100%**，**OCR 引擎调用合计 0 次**，平均延迟 **0.018 ms**；
  - UIA 完全缺失的 S3 盲区（0% 暴露）：自动退化为 OCR+中央凹，综合命中 **79.11%**（比纯中央凹仍高 +5.69pp），证明混合路由在自绘软件上不退化。
- **认知双通路**（`cognition/router.py` `DualBrainRouter`）：明确唯一的本地指令走 `local_reflex` 快反射（估算 0 LLM token），但含**否定词、条件词或危险后缀/前缀**的部分匹配一律不走快反射、升级慢脑，避免“不要点删除”被快反射简化成“点删除”。

### 3.3 预测编码与伴随放电：把自己动作引起的像素变化从“外界变了”里扣掉

- 纯像素 diff 方案最常见的抖动死法：自己鼠标一点、窗口一滚动，屏幕大片像素变了，系统误以为“外部弹出干扰”打断慢规划器；广告横幅一闪又误判一次。
- NeuroCU `SaccadicGate`（`chunks_reflex/saccade.py`）在执行动作前先登记 `MotorEvent` 预期特征签名（预期变化区域/目标类型），动作后短暂抑制**预期区域内**的自致像素变化，而**区域外的外部变化照常放行**；连续打断超过阈值（默认 3 次）触发注意熔断让规划器把当前推理走完，但在发射前仍做本体感觉目标复核；同时设巨型弹窗覆盖阈值（面积 ≥50,000 px² 时熔断也压不住，必须让路安全）。
- 配套 `PredictiveVerifier`（`chunks_reflex/predictor.py`）检查预测后效：`text_present`、`text_gone`、`target_value`、`change_bboxes`（应该变的地方变了）与 `stable_bboxes`（不许变的地方没被动，防篡改）。
- **仿真消融证据**（SimWorld v1，8 场景，seed=2027，离线确定性策略）：开启打断熔断 vs 关闭打断熔断，最终通过率同为 8/8（100%），但**关闭熔断的平均步数从 5.75 上升到 6.38**——在广告抖动干扰下多花无效步骤，恰好说明“伴随放电/扫视抑制”省掉的是被自致噪声牵着走的无效动作（注意：这不等于提升了仿真通过率上限，如实报告）。

### 3.4 技能组块与幂等防重：把“肌肉记忆”留给代码，把“创造性决策”留给慢脑

- `SkillChunkLibrary` 只收 L4/L5 证据轨迹、按规范化 JSON SHA-256 去重并附 HMAC-SHA-256 完整性校验（只改 `skills.json` 并改公开哈希无法绕过 HMAC，篡改会触发隔离）；`TrajectoryToSkillCompressor` 与 `skill_distiller` 把裸像素坐标升级为 `automation_id` 或唯一名称+父链提示的语义 `TargetRef`，并抽取参数槽位（如 `amount_str`、`invoice_no`）。
- 回放时每一步都在发射时刻重新绑定目标、剥离过期 `x/y` 缓存；连续失败触发局部后缀重规划，连续 3 次失败吊销技能。敏感宏带显式审批门禁（`requires_approval`）。
- `idempotent_exec` 在每次执行前与超时重试前运行前置状态探针：若目标值已经正确写入，返回 `SKIP_ALREADY_DONE_BY_PROBE` 跳过物理输入。在丢回执演示中，一次超时但其实已生效的 `type_text` 经复探确认内容已就位，**物理文本输入总次数 = 1、提交次数 = 1**，失败时后续 `submit` 执行 0 次并只对本轮已执行且可逆的步骤做逆序补偿，补偿不了就置 `partial_manual_review=True` 喊人。

### 3.5 多通道强制读回写入：快与稳同时成立

`AdaptiveInputDriver` 把 UIA 设值（本机实测 `invoke_control(use_value=True)` 约 **53.8 ms**）、`WM_CHAR` 精确选区消息注入和可选（默认关）硬件兜底串成验证链：每一次都带读回检查，失败就明确报 `failed`；非空覆盖默认被 `text_guard` 拦下。这是纯截图坐标派与多数 MCP 单次动作工具都没有内建的工程闭环。

## 4. 诚实写清：NeuroCU 当前的差距与已知边界

> 根据工程纪律，以下短板与优势并列，不掩饰：

1. **没有 OSWorld / WindowsAgentArena 官方榜分**：NeuroCU 尚未在 OSWorld（Linux VM 桌面任务）或 WindowsAgentArena 官方协议与环境下做标准评分跑分，因此**没有任何官方榜单排名**。
   - 目前引用的仿真成绩是**自建 `bench_v2` 24 题三臂配对基准**（24 题 × 25 种子 = 每臂 600 episodes，共 1800 episodes，虚拟时钟、离线确定性策略）：语义重绑 `oracle_semantic` **100.0%**（Wilson 95% CI `[0.994, 1.000]`） vs 缓存首轮索引 `cached_index_ref` **50.0%**（`[0.460, 0.540]`，漂移子集 S09–S14 成功率 **0%**） vs 盲旧像素 `stale_pixel_blind` **8.3%**（`[0.064, 0.108]`）；McNemar 精确检验漂移子集 `p = 1.401e-45`、总体对盲像素 `p = 5.427e-166`。
   - **这些数字为什么不是 OSWorld 分**：仿真策略是离线确定性脚本而非真实 LLM，只隔离测试“引用重绑 vs 过期索引/像素在布局漂移下的生存率”。100% Oracle 是构造协议内语义真值可解的结果，不代表真实开放任务 100% 成功。SimWorld v1 同理（Oracle 8/8 vs 盲旧坐标 2/8）。
2. **操作系统平台单一**：当前深度绑定 Windows（UIA COM、Win32 消息、GDI 抓屏、WinRT `Windows.Media.Ocr`），**Linux 与 macOS 驱动未实现**；而 OSWorld 官方环境主体是 Ubuntu Linux VM，这也是跑官方 OSWorld 前需要补跨平台桥接或专门 Linux 驱动工程的原因（或先在 WindowsAgentArena / 自建 Windows 评测集上对齐协议）。
3. **开放世界慢脑规划依赖外部模型质量**：当目标语义复杂、需要跨应用推理或处理从未见过的界面时，NeuroCU 的 `DualBrainRouter` 慢脑与 `model_io` 只是提供了干净的协议适配、流式解析、动作清洗和风险升级，**慢脑本身的规划智能来自接入的外部 LLM/VLM**；本地启发式规划器只适合演示与简单规则场景。
4. **视觉/OCR 残余误差与成本**：纯中央凹在 12px 极小数字等场景仍受 WinRT 字形识别极限制约（场景 C 仅 25%）；细看平均带来约 446 ms 额外开销，高抖动下若频繁触发细看会拉高延迟；目标索引加速只覆盖精确命中，模糊 miss 查询仍需 O(n) 扫描（N=10000 混合 miss 组约 23.57 ms）。
5. **部分安全契约依赖调用方传参完整**：精确像素 ROI 二次核验只有在签发令牌时传了 `roi_exact_hash`、核销时传了 `current_exact_roi_hash` 才完整生效（若只传 8×8 dHash，虽对 critical 强制 dHash 汉明距离 0，理论上仍无法区分完全碰撞的不同图案）；技能 HMAC 密钥存放在本地存储目录，能防只篡改 JSON 的攻击，不能防同机已完全控制该目录的恶意进程（彻底防本地提权需 DPAPI 或外部硬件/系统密钥库锚定）。
6. **本机硬件注入受限与运行时集成深度**：开发宿主机外部安全软件拦截了 `SendInput`/`mouse_event` 硬件注入，因此全量测试主要用 DryRun、UIA COM、窗口消息与隔离 CDP 验证；`AdaptiveInputDriver` 的硬件兜底默认关闭，启用前需在目标真实环境自测。`pipeline_demo` 与 `NeuroCU` 运行时的六模块串联目前已覆盖内存仿真闭环，但在真实业务软件中的长链路自动接线仍需按具体任务编排。

## 5. 可借鉴改进路线图（学习市面优点，但绝不改掉仿生根儿）

借鉴的原则只有一条：**外部好机制必须嵌入现有的“本体感觉优先、中央凹按需细看、伴随放电抑噪、发射时刻重绑、证据阶梯与抑制闸”骨架里，而不是退回纯截图盲循环。**

| 借鉴来源与公开优点 | 具体学什么 | 计划如何嵌入 NeuroCU（不改根儿的改法） | 优先级 |
|---|---|---|---|
| **Lybic（Agentic Lybic，arXiv:2509.11067）与 Agent S2/S3** 的分层编排、质量门控与重复/停滞恢复机制 | 连续 N 次产生**相同动作指纹**（动作类型+目标语义签名+预期参数）即判定陷入停滞，触发周期性质检点（checkpoint）与强制策略切换，而不是等步数预算耗尽 | 在 `recovery/` 与 `cognition/` 规划循环间加入“动作指纹环形缓冲”（key = 规范化 `MotorAction` 语义哈希 + 执行后证据级别）：连续 3 次同指纹且后置条件未推进时，绕过同策略重试直接升级到 R-L3 深重绑/感知升级或 R-L4 重规划；每完成一个高层子目标写入可恢复快照到幂等事务 checkpoint。快反射与语义重绑逻辑保持不变 | P0（近期） |
| **Browser Use / Microsoft Playwright MCP / Stagehand** 的元素 `ref` 优先级、动作性（actionability）预检与 CDP DOM 自动等待融合 | 浏览器场景优先用稳定 `ref`/role/name 定位与 Playwright 式可点击性检查，CDP DOM 状态与视觉/截图互相印证，减少无意义坐标点击 | 深化已有 `browser_cdp/` 与 `hybrid_router/`：将 CDP DOM 稳定定位结果作为浏览器窗口的“Tier1.5 本体感觉”（仅次于/对齐 UIA），给 `TargetRef` 增加可选 DOM `ref`/role 绑定与动作前 enabled/visible 状态核验；仅在 DOM 覆盖不到时才升 OCR/中央凹——符合“确定通道优先”的仿生本体感觉原则 | P1 |
| **OpenAI Operator / Anthropic Claude Computer Use** 的云端隔离、新域名与高风险动作显式确认闸（如支付、登录凭据、外发消息前确认） | 按**域名/应用/动作类别**划分风险等级，首次进入新域名、新信任边界或高后果事务（转账、提交订单、批量外发）必须显式人工确认，并绑定确认时的具体上下文 | 强化现有 `safety/`（`ApprovalLedger` + `SecurityGate` + `ForbiddenZoneGuard`）：在审批令牌 `context_tag` / `action_digest` 中强制纳入规范化目标 URL 的 registrable domain 或桌面应用签名/可执行路径标识，新增“域名/应用信任变更即旧令牌作废”策略与 `context_tag` 强制白名单；默认 DryRun 不变 | P0（近期） |
| **OpenAI / Anthropic 官方评测协议与 OSWorld / WindowsAgentArena 公开基准** 的标准化可复现跑分方法 | 在官方 VM 快照、标准初始状态与标准评分器下评估端到端真实模型成功率，公开步数上限、模型版本、成本与失败分类 | 分两步走：① 短期在 WindowsAgentArena（Windows VM 环境）或公开 Windows 桌面基准协议下做可复现容器/快照评测并公开原始轨迹；② 中长期若补齐 Linux UIA/AT-SPI 或窗口层桥接驱动，再跑标准 OSWorld（明确固定模型版本与 50 步/100 步预算），绝不把自建 24 题仿真分包装成官方分 | P1–P2（需基建投入） |
| **UiPath ScreenPlay / RPA 工业实践** 的选择器降级策略与有人值守接管队列 | 企业级多通道选择器优先级（稳定 ID > 相对结构 > 坐标兜底）与异常时清晰的人工接管上下文包 | 在 `skill_distiller` 的多策略定位与 `AdaptiveInputDriver` 的 `.attempts` 审计链基础上，输出标准化“接管包”（最后 ROI 原生图、当前 UIA 子树摘要、失败通道记录、已完成与未完成的幂等步骤清单），让人类接手后无需从头排查 | P1 |
| **OpenAI CUA / UI-TARS / Fara 等专用视觉 grounding 模型** 的原生小字/图标定位能力 | 专用视觉模型对弱 A11y 区域（小图标、Canvas 图形按钮）的像素框预测能力，可弥补 OCR 只认文字不认图标的短板 | 将 UGround / UI-TARS / Fara 类 grounding 模型作为 `hybrid_router` Tier3 的**可选视觉候选提供者**接入（与 OCR 候选并列产生 ROI），但最终点击仍需经过 `FireTimeBinder`/`PredictiveVerifier` 验证与 `SecurityGate` 审批——让专用模型提供“候选感觉”，不直接掌握无约束的运动终权限 | P2 |

## 附：本文引用的公开来源名称索引（便于核查）

- Anthropic：`Computer use` 工具发布说明与 Claude 模型文档（2024 起）、Claude Cowork 公开产品说明与公开报道（“connector first, browser second, screen last”理念）、浏览器使用相关工具文档。
- Google DeepMind / Google AI for Developers：Gemini Computer Use 模型公开发布说明与 API 文档。
- OpenAI：`Operator` 发布说明、`Operator System Card`、CUA（Computer-Using Agent）公开材料（2025 年 1 月早期 OSWorld 38.1% 公开口径）。
- ByteDance / 字节跳动团队：*UI-TARS: Pioneering Automated GUI Interaction with Native Agents* 技术报告，以及 UI-TARS-2 公开技术报告与公开综述引用（47.5% OSWorld 引用口径）。
- Microsoft：Fara-7B 公开模型卡与技术报告（WebTailBench 38% 口径）、*OmniParser: Screen Parsing Tool for Pure Vision Based GUI Agent* 论文与开源项目、Playwright MCP 官方仓库与文档、UFO / UFO² 公开论文与开源文档、UiPath ScreenPlay 公开产品技术介绍（UiPath 公司）。
- 开源社区与独立团队：Browser Use（`browser-use`）开源项目与文档（WebVoyager 早期约 89% 口径）、UGround 公开论文与项目主页、Simular AI Agent S2 / S3 公开技术材料（Agent S2 50 步 OSWorld 33.7% 第三方/报告引用口径）、Agentic Lybic 公开论文（arXiv:2509.11067）与项目资料、Open Interpreter 开源项目文档、OSWorld 公开基准论文与榜单说明。


## 路线图落地更新（v0.9.2）

借鉴路线图中「参考 Lybic / Agent S2 的相同动作指纹与状态停滞检测」已落地为独立子包 `neurocu.stagnation_guard`（动作指纹 + 状态摘要无进展 + 2–3 周期振荡检测 + `warn → switch_strategy → halt_for_review` 分级抑制 + 线程安全质检点快照），与原有 `recovery`（动作失败自愈）正交互补，不改动任何仿生根儿机制。新增 48 个单测全过，全量测试达 **2156 passed**。

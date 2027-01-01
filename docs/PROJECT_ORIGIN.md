# NeuroCU 项目来源与技术沿革（Project Origin）

> 中文为主，附英文摘要（English summary at the end）。
> 本文如实说明 NeuroCU 的创意来源、人机协同创作方式、设计思想的公开科学渊源、代码自主性与许可边界。

## 1. 一句话定位与来源

**NeuroCU（神枢）是一个原创自研的 Windows 桌面 Computer Use（计算机使用智能体）运行时，核心思路来自人类视觉神经与大脑的感觉—运动、预测与抑制机制，而不是把每一步都交给视觉大模型去猜屏幕坐标。**

项目方向由机主（人类项目发起人）明确提出，原始构想是：

> “参考人类视觉神经反馈与大脑快速决策机制，做出世界最好用的 Computer Use。”
>
> 在后续演进与开源准备阶段，机主进一步强调项目灵魂与边界：
>
> “主要是不要把我们的根儿改了就好，模拟人类视觉神经和大脑的特点不要丢，而且要越来越优化。”

这一构想源于发起人在真实桌面自动化任务中的长期痛点观察：

- 纯截图 + 像素坐标方案在窗口缩放、弹窗遮挡、布局漂移时容易“点到过去”（点击过期坐标）；
- 整屏反复问大模型，延迟高、token 成本大，12–14px 小字与低对比文本经缩放后反而看不清；
- 工具返回 `ok=True` 不代表业务真的成功——输入框静默吞字、光标落在文首把“追加”变成“前缀插入”、网络丢回执后重试导致重复输入或重复提交，都是真实发生过的工程事故；
- 安全不能只靠提示词祈祷：覆盖已有文本、点击支付/删除、敏感快捷键、页面提示注入等副作用，必须在代码层默认拦截并留有证据。

## 2. 创作方式：人类主导方向与验收，AI 智能体团队协同工程实现

我们**明确、坦诚地披露 AI 协同创作事实**：

- **方向与架构原则提出者**：人类项目发起人（机主）。机主确定“仿生视觉神经反馈 + 大脑快慢决策 + 安全抑制”的路线，规定“默认不动真实鼠标键盘”“绝不泄露私有资料与个人路径”等工程红线，并在关键里程碑做最终决策。
- **工程实现与测试主体**：在机主指导下，由多个 AI 编码智能体（包括 Kimi Code CLI 以及不同模型的编码智能体协作组）分工完成模块原型设计、代码编写、单元测试、红队攻击测试、集成迁移与性能优化；由监工/评审智能体独立复跑测试、做漏洞复现与终审验收。
- **机主与监工的真实把关例子**：
  - 对红队发现的 P0/P1/P2 漏洞要求“先在主树复现、再修复、再证明不可复现”，不允许只写文档不跑代码；
  - 对测试数要求逐轮对账（R1 `979` → R2 `1287` → R3 `1443` → R4 `1952` → R4.1 `2094`），禁止删测试、删断言来“凑全绿”；
  - 发现 KimiCU 在真实桌面任务中的具体失效模式（追加变前缀、自绘客户端静默失效、设值往返耗时）后，由机主拍板立项 R4.1 自适应多通道驱动与文本防覆盖守卫，并亲自在真实独立记事本实例上核验磁盘落盘字节。

因此，本项目属于**人类发起与监督、AI 智能体深度协同编写与验证**的软件作品；发布版权署名统一使用非个人化的 `Copyright 2027 NeuroCU Contributors`，许可证为 Apache-2.0。

## 3. 设计思想的公开科学渊源（概念来源 vs 代码来源）

NeuroCU 借鉴的是**公开可得的认知科学、神经科学、感觉运动控制与生物仿生学概念**。这些概念本身属于人类公共科学知识，不归属于任何单一私有代码仓库。项目的具体工程实现、接口契约、状态机、安全闸与测试代码，均由团队在本项目中自主编写。

| 公开仿生/认知概念 | 学科来源简述 | 在 NeuroCU 中的自主工程映射（示意） |
|---|---|---|
| **中央凹视觉与扫视抑制**（Foveal Vision, Saccades, Saccadic Suppression） | 人类视网膜中央凹分辨率高、周边低清；眼球快速扫视期间大脑短暂抑制视觉输入以防运动模糊 | `vision/fovea_pack.py`（全局低清概览 + 少量原生分辨率 ROI + 紧凑控件表 + `FOVEATE` 动作）、`chunks_reflex/saccade.py`（动作触发前登记预期特征，窗口内抑制自致像素变化）、中央凹局部 OCR 增强（放大、暗底反相、Otsu 二值化） |
| **本体感觉**（Proprioception） | 不看手指也知道手指位置与姿态 | `proprio/` 纯 ctypes UIA COM 只读扫描（零模型 token、物理像素 Per-Monitor V2 对齐），作为快通道主感知；`browser_cdp/` 提供浏览器 DOM/CDP 结构化通道 |
| **背侧/腹侧双通路与快慢决策**（Dorsal “where/how” vs Ventral “what”；亦对应 Kahneman 式快/慢思考分工） | 视觉加工存在快速空间定位通路和较慢的物体/语义识别通路 | `cognition/router.py` 的 `DualBrainRouter`（明确唯一指令走 `local_reflex` 本地快反射，零 LLM token；含否定、条件或危险后缀时强制升级慢脑规划） |
| **预测编码与伴随放电/传出副本、外感受扣除**（Predictive Coding, Corollary Discharge / Efference Copy, Exafference） | 大脑运动皮层发出指令时同步向感觉皮层发送“副本”，把自身动作造成的感官变化从外部世界变化中扣除，并对预测误差做后效核对 | `chunks_reflex/saccade.py` 的 `SaccadicGate`（只抑制预期区域内的自致变化，区域外外部变化仍放行）、`chunks_reflex/predictor.py` 的 `PredictiveVerifier`（检查文本出现/消失、目标值、变化区域与防篡改稳定区域） |
| **基底神经节技能组块化**（Basal Ganglia Skill Chunking / Automaticity） | 熟练技能经练习从有意识逐步控制压缩为自动触发的动作组块 | `chunks_reflex/chunks.py`（只收 L4/L5 验证轨迹、SHA-256 去重、HMAC 完整性校验）、`telemetry/compressor.py` 与 `skill_distiller/`（把坐标步骤升级为语义 `TargetRef` 与参数槽位，零 LLM 回放） |
| **L1–L5 证据阶梯与前额叶抑制控制**（Evidence Levels, Prefrontal Inhibition / Executive Control） | 前额叶对冲动动作做抑制性把关，“我发出了动作”不等于“事情办成了” | `EvidenceLevel`（L0–L5 证据分级，剥离自报可信标签，L5 必须独立业务证明回调）、`safety/`（HMAC-SHA-256 审批令牌、ROI 哈希与精确像素绑定、禁区守卫、提示注入盾）、`text_guard/`（非空文本防覆盖预检） |
| **分级容错与动作回路稳态恢复**（Bounded Error Recovery / Homeostatic Control） | 生物体受扰后先局部微调，失败再逐级升级，最终交由意识/外部接管，避免无效死循环 | `recovery/`（R-L1 本地轻纠偏 → R-L2 安全关弹窗 → R-L3 深度重绑与感知升级 → R-L4 有界慢脑重规划与可逆回滚 → R-L5 熔断转人工，50 连败在第 7 次转人工）、`idempotent_exec/`（前置探针与丢回执幂等恢复） |

### 关于第三方参考与私有资料的边界声明

- 本开源发布目录**只包含 `src/neurocu` 主树自主工程代码与对应测试、验收脚本和公开文档**，不包含任何第三方私有参考仓库、内部任务分包目录或本机运行日志。
- 项目中用于调用外部大模型的 `providers/`（Anthropic、OpenAI、Gemini、UI-TARS/Qwen 等）是按各厂商**公开 API 协议规范**编写的适配器；支持这些模型协议并不意味着 NeuroCU 使用了它们的闭源模型权重或私有实现。
- 若未来补充第三方代码片段，将严格按对应开源许可证（如 Apache-2.0 的 NOTICE 与修改声明要求）标注；当前发布版本的核心运行时与测试代码均为本团队原创编写。

## 4. 工程与版本演进时间线（真实测试数对账）

全部里程碑发生在 **2027-01-01** 的集中攻坚与迭代中，详细条目见 [`CHANGELOG.md`](../CHANGELOG.md)：

| 阶段 | 主要内容 | 全量 pytest 实测 |
|---|---|---|
| 初始主树 / R1 | 各仿生机制包收拢为自包含 `src/neurocu`（无外部路径引导、无跨目录 `sys.path` hack），默认 DryRun 与安全闸、双脑路由、技能组块 | **979 passed** |
| R2 | WinRT OCR、SimWorld v1、Bench v2 24 题三臂配对基准合入；第二轮红队 32 个漏洞 POC（2 P0、15 P1、15 P2）全部先复现再修复（修复前 32/32 复现，修复后 0/32） | **1287 passed** |
| R3 | OCR 小框 `floor/ceil` 外包修复、跨词严格整行匹配 `grounding.py`、隔离无头 Chrome CDP（强制随机调试端口、拒绝 9222）、`TargetResolver` 精确名称索引（N=10000 时 129.042ms → 0.521ms，约 247.8 倍） | **1443 passed** |
| R4 | 自愈恢复 `recovery`、技能蒸馏 `skill_distiller`、幂等事务 `idempotent_exec`、三级混合路由 `hybrid_router`、多屏布局 `workspace_layout`、防错表单 `form_filler` 六包入树 + 端到端 `pipeline_demo` | **1952 passed** |
| R4.1 | 文本防覆盖 `text_guard`、`AdaptiveInputDriver` 多通道强制读回验证与窗口白名单、只读 `read_value`；真实独立记事本三项验收 3/3 落盘精确通过 | **2094 passed** |
| 开源发布版 0.9.0 | 剥离内部目录与个人信息、临时文件默认改走系统临时目录、补全 Apache-2.0 许可与三份对比/来源文档；发布目录内复跑全量测试 | **2094 passed（0 failed）** |

## 5. 开发与测试环境说明

- **操作系统**：Windows（深度围绕 Win32、UIA COM、WinRT `Windows.Media.Ocr`、PowerShell 长驻 OCR worker 优化；在 Windows 11 记事本上完成真实端到端验收）。
- **Python 版本**：开发基线为 **Python 3.13**（`pyproject.toml` 声明 `requires-python = ">=3.10"`；低于 3.10 的版本未做完整回归承诺）。
- **运行依赖**：核心仅依赖 `numpy`、`Pillow`；可选依赖 `pywin32`（部分 Win32 封装便利项，主路径大量采用纯 ctypes）、`opencv-python-headless`（可选视觉加速，未安装 `cv2` 时视觉模块自动回退到纯 NumPy 实现）、`pytest`（测试）。
- **模型依赖**：离线仿真、DryRun、单元测试、UIA 本体感觉与宏回放均**不需要调用外部大模型**；`model_io` 与 `providers` 支持通过 OpenAI 兼容接口或各厂商协议接入外部文本/VLM 慢脑，是否联网由使用者显式决定。

### 测试方法学（强调可复现与诚实口径）

1. **离线单元与契约测试为主**：默认驱动是 `DryRunDriver`（`allow_real_input=False`），绝大多数测试在内存 `ScreenPacket`、虚拟时钟和 Fake UIA/World 上运行，不动真实鼠标键盘。
2. **隔离的真实组件集成测试**：WinRT OCR 测试调用系统真实 OCR 引擎；浏览器 CDP 测试拉起独立临时 profile 的无头 Chrome/Edge，强制 `--remote-debugging-port=0`（从 `DevToolsActivePort` 读取实际端口，绝不连 9222），测试前后做进程 PID 差集核对确保零孤儿进程残留。
3. **红队对抗与双向回归**：安全用例既测“恶意/绕过输入被拦截”（攻击臂），也测“正常合法操作不被误拦”（良性臂），防止安全闸做成“一律拒绝”的假安全。
4. **配对统计与效应量**：`bench_v2` 使用 24 题 × 25 种子 = 每臂 600 episodes 的配对设计，报告 Wilson 95% 置信区间与 McNemar 精确检验 p 值；索引优化采用同进程 A/B 对拍并验证输出顺序与暴力参考 100% 一致。
5. **仿真分数与官方榜单严格区分**：Bench v2（Oracle 100% vs 缓存索引 50% vs 盲旧坐标 8.3%）和 SimWorld v1（8/8 vs 2/8）是**自建确定性离线仿真协议**，策略本身为确定性脚本，衡量的是“语义重绑 vs 缓存索引/旧像素”在布局漂移下的抗漂移机制，**不是 OSWorld 官方分数，也不代表真实 LLM 端到端规划成功率**。
6. **临时目录隔离与隐私检查**：测试临时文件统一落在操作系统临时目录的独立子文件夹（不写入源码树）；`scripts/release_privacy_scan.py` 在发布前扫描所有文本文件与禁用目录名，确保无私有路径或个人标识残留。

## 6. 开源许可证与贡献约定

- 许可证：**Apache License 2.0**（完整文本见根目录 [`LICENSE`](../LICENSE)，版权署名 `Copyright 2027 NeuroCU Contributors`）。
- 选择 Apache-2.0 的理由：宽松商用友好、明确包含专利授权与专利反诉终止条款、保留商标与署名边界，适合人机协同开发的工程基础设施项目。
- 贡献者提交代码即视为按 Apache-2.0 第 5 条向本项目贡献（除非另有书面约定）；请勿提交任何包含个人绝对路径、密钥令牌、账号 Cookie 或未公开第三方代码的内容。

---

## English Summary

NeuroCU originated from the project owner's vision to build a desktop Computer Use runtime modeled on **human visual neurophysiology and brain decision-making mechanisms**: foveal active vision and saccadic suppression, proprioceptive fast pathways (UIA/CDP) versus slow VLM reasoning, predictive coding and corollary-discharge cancellation of self-induced visual changes, basal-ganglia-style skill chunking, an L1–L5 evidence ladder with prefrontal-like inhibitory safety gates, and bounded L1–L5 self-healing recovery.

It is an **original open-source project co-created by a human project owner (direction, red lines, acceptance) and AI coding agent teams (implementation, testing, red-teaming and integration)** under human supervision. Its scientific inspirations come from public cognitive science and biomimicry literature; the runtime and test code were written by the team itself. Benchmarks cited in this repository are from reproducible local measurements or explicitly labeled self-built simulations—not official OSWorld leaderboard scores. Released under **Apache-2.0**, Copyright 2027 NeuroCU Contributors.

# Security Policy / 安全政策

NeuroCU 是一个仿生人脑视觉与本体感觉的 Computer Use 桌面自动化项目，把**安全默认拒绝、最小权限、证据先行、隐私本地优先**作为核心设计原则。

本项目不靠“自己宣称安全”，而是将多层代码级安全护栏与多轮独立对抗红队验证结合，持续收敛真实漏洞边界。

本文件说明：**支持版本、漏洞报告方式、默认安全架构机制、历史对抗红队验证结果与已知边界**。在使用 NeuroCU 进行任何真实桌面自动化之前，请仔细阅读本文件与 README 中的「安全与伦理声明」「已知边界（诚实清单）」。

## Supported Versions / 支持版本

| 版本范围 | 安全修复支持状态 |
|---|---|
| 当前最新发布版（v0.9.x 最新 `main`，当前 `v0.9.28`） | 积极接收安全报告与安全修复 |
| 更早的 tag 版本或旧发布快照 | 不单独维护补丁；请升级到最新 `main` 后复现验证 |

仓库主树当前全量单元/集成测试基线为 **3328 passed，0 failed，0 errors**（含 MM5/MM6 永久安全回归测试）。

如果你在更早的版本上发现问题，请先确认该问题在最新 `main` 上仍然存在，并在报告中注明测试所用的版本或 commit SHA。我们不会对未维护的旧版本做虚假补丁承诺。

## Reporting a Vulnerability / 报告安全漏洞

### 报告渠道

- **安全漏洞（私有报告）**：请勿在公开 Issue 中披露可被利用的安全漏洞细节，或附带含敏感数据的 POC（概念验证）。
  请在本 GitHub 仓库主页顶部点击 **Security** 标签页，再点击右侧 **Report a vulnerability** 按钮（即 GitHub Security Advisories 私有安全报告入口）提交，以便在补丁发布前控制披露范围。本仓库的 GitHub Security 页面会原生展示本政策并提供该报告按钮。
- **非敏感问题与改进建议**：一般性安全加固建议、文档勘误或不涉及可利用漏洞的问题，可通过本仓库主页顶部的 **Issues** 标签页讨论。
- 除上述两个 GitHub 官方入口外，本项目不通过个人邮箱、社交账号或即时通讯工具接收漏洞报告。

### 建议报告内容

为帮助我们快速复现与定位，建议在报告中尽量包含：

1. **受影响版本**：版本 tag 或具体 commit SHA，以及对应的模块路径（如 `src/neurocu/vlm_gateway.py`）。
2. **运行环境**：Windows 版本、Python 版本、是否多显示器及显示器负坐标布局、DPI 缩放比例。
3. **最小可复现步骤**：优先提供纯离线、可独立运行的 POC 脚本与正常输入对照组。
   - **请务必自行脱敏**：不要附带真实账户密码、个人桌面/聊天截图、API Key、Bearer Token 或任何个人身份信息。
   - 测试图像建议像本仓库测试一样在内存中用 `numpy` 合成，避免落盘真实屏幕截图。
4. **期望行为与实际行为**：最好注明触发的是哪一条 docstring 安全契约或隐私硬闸（例如期望 fail-closed 拒绝却实际执行了动作）。
5. **潜在影响评估**：例如是否可能导致白名单外窗口被点击/写入、审批令牌跨目标复用、禁区守卫绕过、工作记忆明文泄露，或截图/凭证经代理与重定向外发到非预期端点。

### 响应方式与务实承诺

- 我们会在收到报告后**尽快确认并评估**，努力在合理时间内完成复现、定级与修复验证；复现所需的信息不足时，可能会通过 Security Advisory 向你追问细节。
- 修复验证通过后，修复将随新版本发布，并按你的意愿在发布说明或 CHANGELOG 中署名致谢报告者（如你愿意署名）。
- 安全漏洞的利用链与根因细节，建议在修复版本发布后再公开讨论，以保护仍在使用旧版本的用户。
- 我们不承诺「固定小时数必回」或「无条件保证修复所有报告」等绝对化指标；对于经核实属于契约内安全拒止或设计取舍的边界报告，我们会如实说明判定依据并与报告者沟通，而不是硬凑为漏洞。

## Security Architecture & Defaults / 默认安全架构

以下机制均已在当前源码与 README 中核实，构成 NeuroCU 的纵深防御基线：

- **默认 DryRun 与最小权限真发**
  - 主运行时（`NeuroRuntime`）与输入驱动默认使用 `DryRunDriver` 或 `allow_real_input=False`（`dry-demo` 与 `doctor` 报告 `real_input_sent=false`），只产出计划、零真实键鼠。
  - `AdaptiveInputDriver` 真发必须显式设置 `allow_real_input=True` 且目标窗口标题匹配非空 `allowed_title_prefixes` 白名单；白名单为空或不匹配时抛出 `PermissionError`（fail-closed 零动作）。
  - `set_text`/`click` 等会对每个最终目标句柄（如 `edit_hwnd`/`target_hwnd`/`target_el.hwnd`）逐一校验标题白名单，防主窗口白名单旁路。
  - 硬件级 `SendInput` 兜底默认关闭（`enable_hardware_fallback=False`），优先使用 UIA Value 与窗口消息。

- **写后读回与幂等防重**
  - `AdaptiveInputDriver` 多通道 `set_text` 强制执行后读回验证，绝不把未验证的盲发标为成功，并对空串假阴性做跨通道二次读值核验。
  - `text_guard`（`TextEditGuard`）对非空文本 `replace` 在未显式 `confirm_overwrite=True` 时一律拦截并返回 `blocked_by_guard`。
  - `idempotent_exec` 采用**递归严格类型相等**探针（嵌套 `dict`/`list` 内布尔值 `True` 与整数 `1` 不互判相等），丢回执时先做幂等探针复核而非盲目重输。
  - L1–L5 证据阶梯剥离模型自报的 `business_verified`/`evidence_level` 标签，L5 必须由独立验证回调给出，防“自报 L5”。

- **审批令牌与禁区硬守卫**
  - `safety/approval.py` 的 `ApprovalLedger` 使用 HMAC-SHA-256 令牌，绑定动作摘要、目标点、ROI dHash（critical 动作汉明距离 0 容差，可选精确像素 SHA-256）与归一化父链 `context_hint`（防同名孪生按钮跨容器复用）。
  - 审批令牌具备 TTL 过期与 nonce 原子核销防重放（锁内核销，多线程并发抢同一令牌只有一个成功）。
  - `ForbiddenZoneGuard` 对禁区框、拖拽线段相交（Liang-Barsky）、密码框 automation_id 与 `type_text`/`press_key` 实时 `active_focus_rect` 焦点绑定做硬拦截——**任何审批令牌都不可绕过禁区框**。
  - 宏回放不轻信反序列化自带的 `requires_approval`/`forbidden_terms`，而由回放引擎根据动作类型推导并与不可删的基线禁区词合并。

- **目标句柄快照锁与输入安全**
  - `AdaptiveInputDriver` 在白名单守卫通过后锁定不可变的 hwnd 快照并贯穿后续 UIA/Win32 调用，防止 `target_el.hwnd` 可变属性翻转造成 TOCTOU（检查后换目标），非整数或非有限句柄统一拒绝为 `PermissionError`。
  - `universal_input_plan.plan_and_validate` 在纯内存中把高层动作编译为不可变原子事件序列，严格校验时间偏移单调非负与按键/鼠标按钮按下-松开配平（防卡键）。
  - 输入参数严格校验：限制 chord 长度与按键去重、`normalize_key` 拒绝空白与超长键名、拒绝布尔或 NaN/Inf 数值坐标、`type_text` 长度上限约束。
  - `closed_loop_core.execute_and_verify` 在计划编译前拦截动作字典中的 `cmd`/`command`/`shell`/`exec`/`code`/`python` 等非法危险键名（`actuate_called=False`）。
  - 认知编排器（`CognitiveOrchestrator`）严格按动作白名单 → 禁区词 → 高风险审批（无 checker/token 一律 fail-closed）→ 停滞指纹抑制的顺序过闸，被拦截动作绝不调用执行器。

- **记忆、遥测与日志脱敏**
  - `working_memory` 对敏感键名先做 Unicode NFKC 归一（防全角伪装键绕过）并递归遍历嵌套结构脱敏，内部状态与 checkpoint 只存哈希与长度。
  - 遥测记录器对嵌套 dict/list 递归脱敏，敏感键名匹配前同时剔除零宽等 `Cf` 不可见格式字符；`cognitive_loop` 审计字段经 `sanitize_meta` 脱敏。
  - `win_adapters` 的 `redacted_dict()` 用 `<text len=N>` 占位导出文本；`vlm_gateway` 的 `redact_secrets` 清除 API Key、大小写变体 Bearer token、多行/折行 base64 图像与 data URL 图像，网络错误与非 2xx 响应在抛出前一律脱敏并截断。

- **模型与截图隐私硬闸（`vlm_gateway`）**
  - **默认仅本机回环**：`VLMPolicy.allow_cloud=False` 默认只允许精确匹配 `127.0.0.1`、`localhost`、`[::1]` 的端点，拒绝形似子域名后缀绕过、局域网地址与 URL userinfo。
  - **云端双条件授权**：非本机端点必须显式 `allow_cloud=True` 且强制 HTTPS；公网明文 HTTP 即使开启 `allow_cloud=True` 仍拒绝。非回环请求在图像编码前即抛 `PrivacyGateError`。
  - **双重端点校验**：`build_chat_request` 与 `execute_chat` 都执行 `assert_endpoint_allowed`，调用方即使手工篡改 `req["url"]` 也会在发请求前被拦截。
  - **禁环境代理与禁重定向**：默认 HTTP 传输显式使用空 `ProxyHandler({})` 禁用环境代理直连（防本机视觉请求被代理转发外发），并使用自定义 `HTTPRedirectHandler` 禁止跟随 3xx 重定向（防跳转绕过回环硬闸与外泄 `Authorization` 凭证）。
  - **内存直编 PNG 零落盘**：仅用标准库 `zlib`/`struct` 在内存中将 numpy RGB 数组编码为 PNG（按 `max_image_side` 缩略），不依赖 Pillow、不产生临时截图文件。
  - **动作白名单不执行任意代码**：模型输出仅接受 `click`、`move_abs`、`move_rel`、`drag`、`scroll`、`key`、`key_hold`、`chord`、`type_text` 共 9 种输入动作类型，`shell`/`exec` 等未知类型直接进入 `rejected`；合法动作映射后逐个过 `plan_and_validate` 校验，模块只产出 DryRun 计划，自身绝不发送任何真实键鼠。
  - 提示注入盾同时剥离零宽字符、归一化 NFKC 并把界面文本标记为不可信数据。

- **开源仓库零截图门禁**
  - `scripts/release_privacy_scan.py` 对发布树做隐私与目录洁净度扫描，0 命中时退出码为 0。
  - 二进制媒体白名单只放行 `docs/benchmark_charts/` 下 3 张精确路径与精确 SHA-256 匹配的纯统计图，绝不添加任何真实屏幕截图或录像。
  - 文本扫描用正则拦截 QQ、手机号、身份证样式号码与 Windows 用户路径，并检查内部任务目录名不存在；测试与示例图像均在内存中用 numpy 合成。

## Adversarial Red-Team Verification History / 对抗红队验证历程

自项目加固以来，我们开展了四轮独立对抗红队测试。所有 POC 均在离线环境执行，战果由独立复现流程核实，并尽量将已修复漏洞场景固化为仓库内的永久回归测试。

| 轮次 | 攻击范围 | POC 总数 | 修复前攻破（P0 / P1 / P2） | 补丁规模 | 修复后实测结果 | 永久回归固化 |
|---|---|---:|---|---:|---|---|
| **MM3（首轮红队）** | 视觉、多屏坐标、遥测脱敏 | 41 | 25（P0=2 / P1=9 / P2=14） | 本轮安全补丁 | **39/41 防住**：P0=0、P1=0、脚本错误=0；仅余 2 个因 POC 不捕获契约异常而保留的 P2（`v08`/`v12`，详见 `CHANGELOG.md`） | 新增 37 个 P2 回归测试，当时全量 2538 passed（0 failed） |
| **MM4（第二轮红队）** | 前额叶安全护栏与执行核心（审批、白名单、禁区、幂等、宏回放、工作记忆） | 51 | 23（P0=5 / P1=12 / P2=6） | 13 个安全补丁 | **51/51 全部防住**（0 攻破、0 脚本错误）；全量 2538 passed，原 601 项相关基线测试保持 0 失败 | 修复点并入基线回归套件 |
| **MM5（第三轮：补丁二次反打与新边界）** | R4 补丁二次反打变体与路由/解析/OCR/CDP 新边界 | 51 | 14（P0 2 / P1 5 / P2 7） | 6 个补丁（7 个源码文件，严格 0 fuzz 应用） | **51/51 `BLOCKED_SAFE`**（0 攻破、0 `ERROR_IN_POC`） | 自 v0.9.26 起固化 23 个永久回归测试（`tests/test_mm5_security_regression.py`） |
| **MM6（第四轮：大模型隐私壳与通用新模块）** | `vlm_gateway` 等通用模块 | 48 | 17（P0 3 / P1 8 / P2 6） | 6 个补丁 | **48/48 `BLOCKED_SAFE`**（0 攻破、0 `ERROR_IN_POC`） | 自 v0.9.28 起固化永久回归测试（`tests/test_mm6_security_regression.py`） |

### 各轮代表性发现与修复要点

- **MM3（首轮红队）**
  - 多显示器负坐标原点 `screen_origin` 丢失导致副屏目标被错算到主屏（实测偏移 1920px 并命中主屏删除按钮区域，补丁完整传递 `screen_origin` 后偏移 0.00px）。
  - 相邻同名「保存/删除」风格诱饵以 0.893 的纯灰度 NCC 得分劫持模板重绑定，新增结构残差 NRMSE 过滤后返回 `lost` 拒绝盲动。
  - 敏感遥测修复为递归遍历 dict/list 全结构脱敏，键名匹配前做 NFKC 并剔除 `Cf` 不可见字符防零宽绕过；NaN/Inf 非有限数值在多模块统一 fail-closed。更细的逐项数据见 README「对抗红队实战安全加固（MM3）」小节。
- **MM4（第二轮红队）**
  - 修复仅校验 `main_hwnd` 导致的白名单目标句柄旁路（改为消息投递前对每个最终目标 HWND 校验标题白名单）。
  - `context_hint` 纳入审批摘要防跨同名孪生按钮复用；宏审批标志与禁词防篡改；`read_value` 空串假阴性跨通道二次读值核验；工作记忆 camelCase/嵌套敏感键递归脱敏与恢复拒收。完整清单见 README「MM4 安全护栏对抗红队」小节。
- **MM5（第三轮：补丁二次反打与新边界）**
  - 修复覆盖 hwnd 白名单 TOCTOU 快照锁（P0，用 spy 断言外部句柄零 dispatch）、全角敏感键 NFKC 归一、嵌套 bool/int 严格相等幂等探针、`TargetResolver` 索引与 bbox 严格校验（拒布尔/分数强转索引与退化框）、路由非有限 bbox 与图像输入鲁棒防护、OCR 显式 `scale=1.0` 被覆盖为 `ocr_result.scale` 的坐标缩半修复（另拒绝 NaN/Inf 缩放）。详见 README「MM5 第三轮安全红队」小节。
- **MM6（第四轮：大模型隐私壳与通用新模块）**
  - 亮点修复含默认环境代理外泄本机截图风险（改为禁用环境代理直连）、302/303 重定向绕过与 Bearer 泄露（改为禁止跟随重定向）、小写 bearer 与折行 data URL base64 等脱敏变体、密码空白变体、`\\?\` 路径闸绕过、预算时间戳取整越界与小帧（如 48×48）平移估计 `ValueError` 逃逸的小帧鲁棒。
  - MM6 其余 31 个 POC 属契约内安全拒止或设计取舍，如实单列、未硬凑为漏洞（沙箱基线 8 个纯内存测试文件补丁前后均为 343 passed / 0 failed）。详见 README「MM6 第四轮安全红队」小节。

### 红队方法论与诚实声明

- **正常对照先行**：独立红队编写 POC 时，先跑正常输入对照组确认脚本本身有效，再执行攻击变体，避免把测试脚本自身缺陷当成产品漏洞。
- **契约依据防误报**：每条漏洞判定都引用模块 docstring 的明确安全契约作为依据；属于契约内安全拒止或明确设计取舍的结果单独列出，**不计入攻破数**。
- **严格补丁与零回归**：补丁采用严格 unified diff **0 fuzz** 应用（不模糊偏移套补）；打补丁后不仅重跑全部 POC，还重跑全量测试套件验证零回归，并将攻击场景固化为离线 mock 回归测试（如 MM6 回归默认禁真实 socket 连接）。
- **诚实声明**：**红队验证不代表绝对无漏洞。** 上述结果只反映特定轮次、特定攻击面与离线 POC 集合的实测状态，不能保证未来不会出现新的攻击变体或未知边界。我们欢迎社区持续通过上方 GitHub Security Advisories 私有入口帮助我们发现新的安全边界。

## Out of Scope & Known Boundaries / 非安全范围与已知边界

以下情形属于本项目的**非安全范围、设计取舍或已知能力边界**，在报告中请结合这些边界说明影响：

- **本机高权限攻击者不在防御范围内**
  - 我们不承诺对抗已经拥有本机管理员/root 权限的攻击者。
  - 本地技能宏库的 HMAC 密钥用于防文件篡改，但**不防同机已获得目录完全控制权的恶意进程**直接读取密钥或篡改运行环境。本地设备本身的安全需由使用者自行保障。

- **不绕过第三方软件保护机制**
  - NeuroCU 不会、也不承诺绕过第三方软件的反作弊系统、授权保护机制或安全软件拦截。
  - 部分 Windows 软件或安全软件会拦截硬件级 `SendInput`/`mouse_event`（本项目因此在默认配置下关闭硬件兜底、优先使用 UIA Value 与窗口消息）；在强隔离系统或游戏反作弊环境中行为可能不同，请在目标环境实测，不要用于违反目标软件服务条款或授权的用途。

- **不替代人类审查与在场监督**
  - 本项目的安全护栏不替代使用者对自身脚本、宏与外部 planner/LLM/VLM 输出的审查责任。
  - 即便开启真实输入，涉及资金转账、支付、删除、账号密码、对外发布或对外通信的动作，**始终应由人类授权并在场监督**；初次运行或测试新宏时建议在虚拟机或专用测试环境中先行验证。
  - 网页、弹窗或文档中的提示注入文字属于不可信数据，注入盾与 prompt 数据块隔离只是工程缓解而非绝对免疫；窗口标题前缀白名单与视觉核验应按具体业务谨慎配置。

- **多屏、DPI、自绘控件与视觉识别边缘**
  - 复杂多显示器布局、非整数 DPI 缩放边缘、自绘/Canvas 控件（缺少 UIA 语义树）与 12px 级小字号数字等 OCR 固有误识场景，定位可靠性会下降。
  - `6000–50000 px²` 之间的中型弹窗在注意熔断冷却期内主要靠 `critical_window_changed` 与后置验证器兜底；点击坐标不强制夹屏、键别名不完全归一等属于契约内设计取舍。
  - **在上述场景中仍建议开启人工复核或 DryRun 先行**，核验计划与坐标无误后再真发。

- **安全契约的调用前提与平台范围**
  - 精确像素 ROI 二次核验要求调用方在签发与核销审批令牌时传入一致的精确 ROI 哈希（这是预期的 fail-closed 行为）；若调用方绕过驱动与安全闸、直接调用底层 Win32/UIA 接口或自行注入自定义执行回调，则相应的默认安全护栏不再覆盖该自定义路径。
  - 当前深度实现与验证的平台仅为 Windows（UIA COM、Win32、GDI、WinRT OCR），Linux 与 macOS 驱动尚未实现；在未适配平台上运行产生的兼容性问题不属于安全漏洞承诺范围。

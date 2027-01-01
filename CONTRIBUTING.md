# NeuroCU 贡献指南（CONTRIBUTING）

公开仓库：[./README.md](./README.md)（Apache-2.0）。提交贡献即表示同意按该协议授权。

## 1. 开发环境搭建

- **Python 版本**：以 `pyproject.toml` 的 `requires-python = ">=3.10"` 为准（Python 3.10+，核心 UIA/Win32 驱动面向 Windows）。
- **安装**：仓库根目录执行 `python -m pip install -e ".[dev,win]"`；或免安装设置 `PYTHONPATH=src`（PowerShell：`$env:PYTHONPATH = "src"`）。
- **只读自检**：`python -B -m neurocu doctor` 与 `python -B -m neurocu dry-demo --task "保存"`，默认 `DryRunDriver` 不发真实键鼠。

## 2. Fork、分支与提交规范

1. 在 GitHub Fork 原仓库并克隆，同步主分支后切特性分支：`git checkout -b feat/my-feature`（前缀 `feat/`、`fix/`、`docs/` 等），不直接改主分支。
2. **Conventional Commits 简明版**：`<type>(<scope>): <简明描述>`。`type` 取 `feat`/`fix`/`docs`/`refactor`/`test`/`perf`/`chore`，`scope` 为模块名。示例：`fix(safety): 非有限点击坐标 fail-closed`。破坏性变更加 `!` 并在正文写 `BREAKING CHANGE:`。
3. 一个 PR 只做一件事，不混入无关重构、缓存或临时文件。

## 3. 测试与自检命令

在仓库根目录运行（PowerShell）：

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -m pytest tests -p no:cacheprovider
python -B scripts/release_privacy_scan.py
```

两者退出码均须为 0。测试只能操控自己启动并记录 PID/句柄的窗口，不碰用户窗口。

## 4. 新增模块硬规范

- **接主树契约**：跨模块类型统一用 `src/neurocu/contracts.py` 的 `MotorAction`、`TargetRef`、`UIElement`、`MotorResult`、`EvidenceLevel` 等；坐标为物理像素，`BBox(x, y, w, h)` 后两位是宽高。不擅自修改 `contracts.py` 既有字段语义。
- **默认 DryRun 安全**：新驱动默认 `allow_real_input=False`；真发须显式开启并配白名单 fail-closed 校验，危险动作须过审批闸与目标重绑，不绕过 `text_guard`。
- **纯标准库优先**：零外部 API 依赖模块优先纯标准库实现（基础栈 `numpy`/`Pillow` 可用），离线可跑；可选第三方库放 extras 并做降级。
- **配 pytest 单测**：每个新模块在 `tests/` 下配测试，覆盖正常路径、边界异常（空值、NaN/Inf、并发）与 DryRun 零真实输入断言。无测试不合入。
- **严禁隐私与密钥**：严禁提交个人绝对路径、身份账号、密码、Token 或 API Key；统一用合成数据与系统临时目录。误提交密钥应立即轮换。
- **docstring 与类型标注**：模块首行写清职责、安全边界与用法的 docstring；公开类/函数补齐类型标注，并同步更新文档中的路径与签名。

## 5. PR 检查清单

- [ ] 分支已同步主分支，diff 干净且只含本次相关变更；
- [ ] 全量 `pytest` 与 `scripts/release_privacy_scan.py` 均通过；
- [ ] 默认 DryRun、单测/类型标注/docstring 齐全，公共契约未破坏；
- [ ] PR 描述写明动机、取舍与测试方法，引用数据注明口径来源、不夸大。

## 6. 安全漏洞报告与行为准则

- **安全漏洞报告**：发现审批绕过、越权或护栏失效等漏洞，**请勿在公开 Issue 贴攻击 POC**，请走 GitHub Security Advisories 私密入口或主页公布的私密渠道提交受影响版本、最小复现与影响说明；补丁须附回归测试。
- **行为准则（CoC 简述）**：友善尊重、对事不对人，评审针对设计提建设性意见，不人身攻击或歧视。**不提交涉政、歧视、骚扰或违法用途的代码与文档**，不用于未授权入侵或侵犯隐私。违者将被要求改正，严重者限制参与社区。

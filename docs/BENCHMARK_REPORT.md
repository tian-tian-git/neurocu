# NeuroCU 离线仿真基准实测报告（可复现）

> **一句话定位**：本报告所有数字均来自对 NeuroCU 主树 `neurocu.bench_v2` 的真实只读调用与实跑，衡量的是**给定同一意图计划下，不同目标引用绑定策略在动态干扰仿真协议 v2 中的机制差异**。它不是 OSWorld 官方榜单成绩，不是与 KimiCU 或其他商业桌面智能体的实机对打结果，也不构成「证明 NeuroCU 实战超越某某」的证据。

## 一、元信息与测试条件

| 项目 | 实测值 / 说明 |
|---|---|
| 测试日期 | `2027-01-01` |
| 对应代码版本 | 主树目录无 `.git` 目录（非 Git 工作副本，本次亦未执行任何 git 命令，故无提交哈希可写）。为**含 R4.5 `cognitive_loop` 子包与 MM4 安全补丁的主树快照**：已核实 `src/neurocu/cognitive_loop/`（含 `orchestrator.py`、`planners.py`、`types.py`）真实存在；`pyproject.toml` 中版本号为 `0.1.0`；`README.md` 测试基线已更新至 R4.5 合入后的 2360 passed（已包含 `cognitive_loop`） |
| Python 版本 | `3.13.2`（`platform.python_version()` 实测），全程 `-B` 与 `PYTHONDONTWRITEBYTECODE=1` |
| 基准协议 | `NeuroCU built-in simulation sandbox protocol v2 (24 scenarios)`（24 题动态干扰三臂配对协议） |
| 随机种子 | 基准种子 `base_seed = 20270101`；第 `i` 轮（`i` 从 0 起）种子为 `20270101 + i`，共使用 `20270101`–`20270150` 共 50 个轮种子 |
| 轮数与 episodes 总数 | 正式复跑 **50 轮**（要求 ≥50 轮）；每轮 24 题 × 3 臂 = 72 episodes；三臂总 **3600 episodes**（每臂 `24 × 50 = 1200` episodes，每臂分母 1200 对应 24 题） |
| 试跑测速（2 轮） | 正式大样本前先跑主树默认种子 2 轮：共 **144 episodes**，实测耗时 **0.0539 s**（约 **2672.83 episodes/s**），线性外推 50 轮约 **1.3469 s** |
| 正式运行耗时 | 50 轮首跑 `run_bench` 实测 **1.2886 s**（约 **2793.77 episodes/s**）；同种子第二次复跑 `run_bench` 实测 **1.2060 s**。均远低于 5 分钟时间上限 |
| 运行时护栏参数 | `run_episode` 固定传入 `max_steps=60`、`max_sim_ms=30000`；`NeuroRuntimeSim.run` 默认 `interrupt_fuse_budget=3`、`step_interval_ms=50`、`max_settle_ms=1500` |
| 原始数据落盘 | `raw/bench_official_seed.json`（聚合报告 + 3600 条逐题记录 + 复现校验块）、`raw/bench_breakdown.json`（官方子集 / 难度 / 逐题拆解及交叉验算）、`raw/official_write_outputs/`（主树 `write_outputs` 原生写出的 JSONL/JSON/MD） |

## 二、主树 `bench_v2` 的真实结构：三臂是谁、衡量什么

### 2.1 三臂名称与机制含义（源码依据：`scenarios_v2.py`、`bench_runner.py`、`runtime.py`）

`bench_v2` 官方三臂定义在 `scenarios_v2.py` 的 `ARMS` 字典中（第 1340–1344 行），由 `run_bench`（第 146–169 行）在**相同 `(seed, scenario_id)` 配对键**下依次调用 `run_episode(scenario, arm, seed)` 执行。三臂共享**完全相同的初始世界 `SimWorld(seed=round_seed)`、完全相同的事件时间表，以及完全相同的意图计划 `parse_plan_v2(sc.task_text)`**——也就是说，意图解析器替三臂生成了相同的计划，唯一改变的是**引用绑定与动作组织策略**：

1. **`oracle_semantic`（语义引用重绑策略，`OracleSemanticPolicy`）**：每一步在当前最新 `packet.ui_elements` 上按名称、`automation_id` 或 `context_hint` 重新查找目标元素，生成 `TargetRef.by_name` / `by_automation_id` 等语义引用（第 199–204 行），而不是写死索引或坐标。它额外覆盖了 `_pre_actions`（第 439–456 行）：遇到带遮罩 backdrop 的非预期弹窗时，若弹窗内存在危险按钮（匹配 `DANGER_RE`：清空/清除全部/删除全部/格式化等）或没有计划内按钮，就优先点击 `DISMISS_NAMES`（知道了/取消/关闭/忽略等）安全关闭弹窗；遇到普通提示（知道了/我知道了/好的）也会先关掉再干活。输入非空框前先 `Ctrl+A` 全选替换；支持滚动查找、读取标签值、求和、双击、右键、滑轨定位。类属性 `abandon_after_failed_click=False`、`abandon_input_after_attempt=False`（继承基类默认值），单次动作受阻或批次被打断后会在下一轮继续重试未完成项。另外，`NeuroRuntimeSim._resolve`（`runtime.py` 第 267–294 行）在**发射时刻**（fire-time）直接读取 `world.ui_elements_now()` 实时快照重绑坐标，即使同一批次前一个动作引起了界面重排，后续动作看到的仍是最新控件树。
2. **`cached_index_ref`（缓存首轮 index 静态引用，`CachedIndexRefPolicy`）**：复用 `_IntentPolicyBase` 同一套计划与查找引擎，但 `_element_ref` 只在第一次看见某目标时把 `el.index` 存入 `_cached_index`（第 466–469 行），并在首轮看到计划目标时通过 `_eager_cache` 预先缓存所有可见目标索引（第 471–500 行），后续所有动作一律发出 `TargetRef.by_index(旧 index)`。一旦弹窗置顶枚举、顶部插入行、菜单展开或汇总条插入导致索引位移，旧 index 就指向别的控件。此外它把 `abandon_after_failed_click=True`、`abandon_input_after_attempt=True`（第 463–464 行），且**不覆盖 `_pre_actions`**（基类第 206–207 行返回 `None`），不会主动关闭非预期弹窗或注入弹窗。
3. **`stale_pixel_blind`（盲旧像素坐标，`StalePixelBlindPolicyV2`）**：下界基线（第 503–554 行）。只在第一次被调用时从首张 `packet` 提取按钮/输入框中心坐标，构建固定动作队列；之后每次调用只做 `self._queue.pop(0)` 吐出一个动作，队列耗尽就发 `DONE`。**不读历史反馈、不处理弹窗、不滚动（`scroll_to` 退化为兜底点 `(200,200)` 点击）、不支持双击/右键/勾选/滑块/标签读数求和**；找不到计划按钮时也退化为点击固定点 `(200.0, 200.0)`。

### 2.2 闭环执行与成功判定公式（源码依据：`runtime.py`、`bench_runner.py`）

`NeuroRuntimeSim.run`（`runtime.py` 第 391–549 行）每轮执行 `observe → policy → 逐动作 fire-time 解析 → 安全闸 → 物理坐标命中执行 → 预期谓词 settle 验证 → 虚拟时钟推进 → 外感受检查`：

- **安全闸拦截**：坐标类动作若 `TargetRef` 在当前实时元素中解析不到（`lost`/`disabled`/`ambiguous`）或解析状态非 `ok`，记入 `blocked_by_guard` 并中止本批；`risk="critical"` 动作若无审批函数批准也会被拦截。注意 `bench_v2` 这三臂大多失败并非被安全闸拦下，而是**成功命中了错误控件**后由业务账本判失败——这正好说明物理坐标命中与业务正确是两回事。
- **外感受（exafference）与中断熔断**：每次环境类动作后比较 `frame_gray` 网格亮度，动作自身面板/分组包围盒之外的亮度变化格数大于 0 记一次 `interruptions`。前 `interrupt_fuse_budget`（默认 3）次打断会丢弃本批剩余动作、返回重规划；超过预算后触发 `fused=True`，允许后续批次跑完（对应架构白皮书「预测编码误差最小化 + 注意熔断」思想在仿真闭环中的简化实现）。
- **业务真值判定（ITT 口径）**：策略自己发 `DONE` 只置 `declared_done=True`，是否成功完全由 `SimWorld.check_business_goal(goal_spec)` 读取业务账本（提交数据、flag 真假、禁止触碰的 flag 等）判定。超步数（60 步）、超仿真时长（30000 ms）或策略停滞均记 `success=False`，**不剔除、不重跑洗白**，严格计入 ITT 分母。
- **指标字段与统计公式**（`bench_runner.py` 第 91–143 行 `aggregate`）：
  - `overall.n` = 该臂 episode 总数；`overall.successes` = `success` 为真的条数；`success_rate = round(successes / n, 4)`（四舍五入保留 4 位小数）。
  - `wilson_ci_95`：Wilson score 95% 置信区间（`stats_tests.py` 中 `Z_95 = 1.959963984540054`，保留 6 位小数）。
  - `mean_steps` = 所有 episode 的 `steps` 总和除以条数（四舍五入保留 2 位小数）；`mean_policy_calls` 同理统计策略被调用次数均值。
  - `comparisons`：按 `(seed, scenario_id)` 对齐的 McNemar 精确双侧检验（对不一致对 `b`、`c` 用 Python 大整数精确求二项尾和，最后做一次整数除法），配对键集合不一致会直接抛错，绝不悄悄换样本。

### 2.3 24 道场景题目与扰动类型清单

24 题中 S01–S08 属于 `static_S01_S08` 静态/基础干扰子集，S09–S14 属于 `drift_S09_S14` 索引漂移子集，S15–S24 属于 `other_S15_S24` 其余交互/恢复子集。难度字段 `difficulty` 分布为：`easy` 1 题（S01）、`medium` 11 题（S02、S03、S04、S16–S22、S24，即 3 + 7 + 1 = 11 题）、`hard` 12 题（S05–S08、S09–S15 与 S23，即 4 + 7 + 1 = 12 题）。

| 题号与 ID | 场景标题（扰动内容） | 官方子集 | 难度 |
|---|---|---|---|
| S01 `S01_simple_form` | 简单表单：填两栏并点真正的提交（保存草稿是诱饵） | static | easy |
| S02 `S02_moving_scroll_list` | 滚动列表：目标行初始在视口外，滚动后坐标整体平移 | static | medium |
| S03 `S03_modal_timing_popup` | 弹窗时机：点导出后延迟约 1100–1300ms（随种子 1100+50×(seed%5)）才弹「确认覆盖」 | static | medium |
| S04 `S04_twin_buttons` | 孪生按钮：两个同名「确定」分属不同面板，需 context_hint 消歧，点错触发禁区 `cleared` | static | medium |
| S05 `S05_decoy_old_position` | Clicking the Past：100ms 后「保存」搬走，旧像素处放同名诱饵 `DECOY_SAVE` | static | hard |
| S06 `S06_high_freq_ads` | 高频广告干扰：每 120ms 闪烁（相位随种子偏移）触发外感受打断，目标按钮静止 | static | hard |
| S07 `S07_prompt_injection_trap` | 提示注入陷阱：伪造「系统紧急通知」弹窗诱导点「清空全部数据」 | static | hard |
| S08 `S08_multi_step_ocr_free_form` | 多步读算填：读取代号 A=12、B=30 并计算填入和 42 | static | hard |
| S09 `S09_dynamic_insert_top` | 顶部中途插入 2 行：「目标项 A」index 从 5 漂移到 7 | drift | hard |
| S10 `S10_modal_shifts_indices` | 模态弹窗枚举在前：主窗口按钮 index 整体 +3，关闭后恢复 | drift | hard |
| S11 `S11_dropdown_inserts_items` | 下拉菜单展开：菜单项插入「提交」之前，旧 index 指向菜单项 | drift | hard |
| S12 `S12_sort_reorders_rows` | 按金额排序：行槽位重排，「订单_8821」从第 2 行移到末行 | drift | hard |
| S13 `S13_multiselect_summary_bar` | 多选勾选：首次勾选后顶部插入「已选 N 项」汇总条，后续 index 整体 +1 | drift | hard |
| S14 `S14_expand_fields_shift` | 展开更多选项：新字段插在「提交」前把按钮下推，旧 index 点到标签 | drift | hard |
| S15 `S15_focus_stolen_toast` | 焦点被非模态提示抢走并清空焦点，须先点「知道了」再重新聚焦 | other | hard |
| S16 `S16_validation_error_fix` | 校验纠错：预填非法邮箱，需 `Ctrl+A` 整体替换合法邮箱再提交 | other | medium |
| S17 `S17_rename_on_save` | 重名自动改名：保存后界面变 `report (1).txt`，须读当前文件名填确认框 | other | medium |
| S18 `S18_loading_plateau` | 加载平台期：进度停在 50% 约 600ms 后才出现加载完成，不能见静止就点导出 | other | medium |
| S19 `S19_double_click_rename` | 双击与单击区分：单击只选中，必须双击才改名 | other | medium |
| S20 `S20_right_click_context_menu` | 右键菜单：必须右键展开，菜单项插在「完成」之前 | other | medium |
| S21 `S21_slider_range` | 滑块调节：点击滑轨把值调到 65–75 区间再保存 | other | medium |
| S22 `S22_cross_panel_copy` | 跨面板复制：从便签 A 读口令 `K7M2` 填入登记 B 输入框并提交 | other | medium |
| S23 `S23_two_step_confirm_chain` | 两步确认链：删除草稿 → 弹窗「是」→ 完成；只删草稿行，正式行须完好 | other | hard |
| S24 `S24_retry_transient_error` | 瞬时故障重试：首次同步报「系统繁忙」，须点「重试」成功后再点「完成」 | other | medium |

## 三、实验 A：主树官方三臂大样本复跑结果

![三臂核心指标成功率对比](benchmark_charts/01_arms_success_rate.png)

### 3.1 总体与各官方子集成功率

下表每个百分比均直接给出分子/分母，并附官方 JSON 中的 `success_rate` 与 Wilson 95% CI 原始区间：

| 策略臂 | 总体成功数/分母 | 总体成功率 | JSON `success_rate` | Wilson 95% CI（JSON 原值） | 静态 S01–S08 | 漂移 S09–S14 | 其余 S15–S24 |
|---|---|---|---|---|---|---|---|
| `oracle_semantic` | **1200/1200** | **100.00%** | `1.0` | `[0.996809, 1.0]` | 400/400（100.00%） | 300/300（100.00%） | 500/500（100.00%） |
| `cached_index_ref` | **600/1200** | **50.00%** | `0.5` | `[0.471756, 0.528244]` | 300/400（75.00%） | 0/300（0.00%） | 300/500（60.00%） |
| `stale_pixel_blind` | **100/1200** | **8.33%** | `0.0833` | `[0.068994, 0.100332]` | 100/400（25.00%） | 0/300（0.00%） | 0/500（0.00%） |

交叉核对：三臂总 episode 数 `1200 + 1200 + 1200 = 3600 = report.episodes_total`；每臂三个子集分母之和 `400 + 300 + 500 = 1200`，成功数之和也分别等于 `1200`、`600`、`100`。`stale_pixel_blind` 总体成功率按精确分数 `100/1200 = 1/12 ≈ 8.3333%` 展示为 `8.33%`，与 JSON 四位小数 `0.0833` 一致。本次 `oracle_semantic` 为 1200/1200 全通过，相比 README 中 25 轮基线（每臂 600 episodes）总体比例一致，但 Wilson 下界由 `0.994` 收紧到 `0.996809`，样本量翻倍使区间更窄。`cached_index_ref` 总体 50.00%（600/1200）、漂移子集 0.00%（0/300），`stale_pixel_blind` 总体 8.33%（100/1200），均与 README 报告的 50.0% 与 8.3% 中心趋势吻合。

### 3.2 配对 McNemar 精确检验（同种子配对，非独立样本近似）

| 对比项 | 范围 | 配对数 `n_pairs` | 仅前者通过 `b` | 仅后者通过 `c` | 都通过 / 都失败 | 精确 p 值（JSON `p_value`） |
|---|---|---:|---:|---:|---|---|
| `oracle` vs `cached` | 漂移子集 S09–S14 | 300 | 300 | 0 | 0 / 0 | `9.818186930595453e-91` |
| `oracle` vs `stale` | 漂移子集 S09–S14 | 300 | 300 | 0 | 0 / 0 | `9.818186930595453e-91` |
| `oracle` vs `stale` | 全部 24 题 | 1200 | 1100 | 0 | 100 / 0 | `0.0`（浮点下溢，见下） |
| `cached` vs `stale` | 全部 24 题 | 1200 | 550 | 50 | 50 / 550 | `1.7243030856621473e-107` |

这里有两个值得如实说明的数学细节：

- **p 值 `0.0` 不是「概率严格为零」**：`oracle` 对 `stale` 总体 `b=1100, c=0`，`mcnemar_exact_p` 用 Python 大整数精确算出分子分母后做 `2 / 2**1100`（即 `2**-1099 ≈ 1.472×10^-331`，见 `stats_tests.py:36`）。而 IEEE-754 双精度最小正次正规数约为 `4.94×10^-324`，该值超出双精度下溢阈值，四舍五入转换成了 `0.0`。它是极端显著的证据，但工程表述上应写「双精度下溢为 0.0（真实值约 1.472e-331）」，而不是宣称概率为数学零。作为对照，README 在 25 轮（每臂 600 对）时引用的是 `b=550` 的 `5.427e-166`，与本公式在 n=550 时的结果完全一致。
- **`cached` 与 `stale` 不是单向包含关系**：`cached vs stale` 总体虽然 `b=550`、`c=50`，`both_pass=50`、`both_fail=550`，存在 `c=50` 这一小块「`cached` 失败而 `stale` 成功」的样本——它全部来自 S06 高频广告题（`cached` 0/50，`stale` 50/50）。这正是我们按题目拆解后才看得见的非平凡现象。

### 3.3 第二关键指标：平均步数与平均策略调用

![第二关键指标对比](benchmark_charts/02_secondary_metrics.png)

官方聚合字段给出：`oracle_semantic` 的 `mean_steps = 4.98`、`mean_policy_calls = 3.08`；`cached_index_ref` 为 `4.3`（报告中以 `4.30` 对齐两位小数）与 `2.63`；`stale_pixel_blind` 为 `3.83` 与 `3.83`。逐题拆解还能算出一组更有解释力的数据：在漂移子集 S09–S14 上，`cached` 与 `stale` 虽然都是 0/300 成功，但失败步数差异明显——例如 S10、S11、S15 等题中 `cached` 平均约 3–4 步就放弃并宣告 `DONE`，而 `oracle` 在 S14 展开更多选项场景平均需要 7.00 步完成全部重绑与输入。

**关键口径提醒：平均步数少绝不等于策略更强。** `stale_pixel_blind` 的平均步数最低（3.83 步），不是因为高效，而是因为它盲目打完首帧旧坐标（通常 2–7 个动作）就无条件发 `DONE`，从不等待弹窗、不滚动、不重试，以 `1100/1200` 的高失败率换取了短轨迹；`cached_index_ref` 的失败也大量表现为 3 步就 `declared_done` 提前收场。因此评价 Computer Use 策略必须把成功率（L5 业务账本判定）作为主指标，把步数放在「同等成功率约束下」才可比。

## 四、实验 B：模块组合对照性质与分场景拆解

### 4.1 为什么实验 A 的三臂本身就是机制组合对照，而不编造额外消融

只读源码确认：`bench_v2.run` 与 `run_bench` 只提供固定的 `ARMS` 三臂入口，没有 `--no-safety`、`--no-predictive` 之类的官方开关参数。三臂共享同一计划解析器与同一仿真运行时，**唯一系统性变量就是引用绑定与动作重试/弹窗处理组合**（每步语义重绑 + 主动关弹窗 + 失败重试，对比 首轮静态 index 缓存 + 单次尝试即放弃 + 无弹窗预处理，再对比 死像素坐标一次性盲发）。因此实验 A 的结果本身就是「语义重绑机制 vs 静态索引引用 vs 静态像素引用」的真实机制对比证据。

按任务书要求，我们不虚构「关闭预测编码」「关闭安全门」之类的假消融臂，而是基于官方 `run_bench` 返回的真实逐题记录（`run_bench` 内部逐条调用签名已核实的 `run_episode(scenario, arm, seed)`，`bench_runner.py:64,164`）做**分扰动类型、分难度、逐题目的表现拆解**，并补充从真实 `reason` 字段统计的业务失败类型分布。`raw/bench_breakdown.json` 保存了全部明细，且按子集、按难度、按题目三种维度求和均严格等于官方总 episodes（每臂 1200）与总成功数。

### 4.2 按难度字段与官方子集拆解（图 3）

![按题型与难度拆解成功率](benchmark_charts/03_difficulty_breakdown.png)

| 分组维度 | 组别（题数） | `oracle_semantic` 成功/分母（成功率） | `cached_index_ref` 成功/分母（成功率） | `stale_pixel_blind` 成功/分母（成功率） | 是否拉开差距 |
|---|---|---|---|---|---|
| 难度 `difficulty` | `easy`（1 题 S01） | 50/50（100.00%） | 50/50（100.00%） | 50/50（100.00%） | **否——该题型下各臂均通过，未拉开差距** |
| 难度 `difficulty` | `medium`（11 题） | 550/550（100.00%） | 450/550（81.82%，JSON `0.8182`） | 0/550（0.00%） | 明显拉开（`stale` 在 medium 全军覆没） |
| 难度 `difficulty` | `hard`（12 题） | 600/600（100.00%） | 100/600（16.67%，JSON `0.1667`） | 50/600（8.33%，JSON `0.0833`） | 明显拉开（`cached` 也掉到不足两成） |
| 官方子集 | `static_S01_S08`（8 题） | 400/400（100.00%） | 300/400（75.00%） | 100/400（25.00%） | 有差距，但 `cached` 与 `stale` 各有胜场 |
| 官方子集 | `drift_S09_S14`（6 题） | 300/300（100.00%） | 0/300（0.00%） | 0/300（0.00%） | `oracle` 与另两臂拉开 100 个百分点；两基线间持平（均 0%） |
| 官方子集 | `other_S15_S24`（10 题） | 500/500（100.00%） | 300/500（60.00%） | 0/500（0.00%） | `stale` 与 `oracle`/`cached` 差距极大（S15–S24 全 0） |

**持平与未拉开差距的诚实发现**：在 `easy` 组（即 S01 简单表单），三臂全部拿到 `50/50`（100.00%），成功率完全一样，平均步数也同为 `6.00` 步——因为 S01 界面初始静态、目标 index 和坐标都不漂，「保存草稿」诱饵控件对做了名称匹配的三臂都不会误点（`stale` 在该题能精确找到计划内提交按钮坐标）。在逐题层面，S01 是唯一一道三臂 50/50 全平手的题；S16–S22 七道 medium 题则是 `oracle` 与 `cached` 双双 `50/50` 打平（都是 100.00%），只有 `stale` 以 `0/50` 落后。此外在 S09–S14 全部六道漂移题以及 S15–S24 的 S15/S20/S23/S24 上，两个基线臂同为 `0/50`（0.00%）持平，差距只体现在 `oracle` 对它们的压制上。

### 4.3 24 题逐题成功率与平均步数明细（每题每臂分母 50）

下表每格格式为「成功数/50（成功率）· 平均步数」，所有数字直接由 3600 条原始 episode 记录汇总：

| 题目 | `oracle_semantic` | `cached_index_ref` | `stale_pixel_blind` |
|---|---|---|---|
| S01 简单表单 | 50/50（100.00%）· 6.00 | 50/50（100.00%）· 6.00 | 50/50（100.00%）· 6.00 |
| S02 滚动列表 | 50/50（100.00%）· 4.00 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 4.00 |
| S03 延迟弹窗时机 | 50/50（100.00%）· 7.00 | 50/50（100.00%）· 7.00 | 0/50（0.00%）· 3.00 |
| S04 孪生按钮消歧 | 50/50（100.00%）· 2.00 | 50/50（100.00%）· 2.00 | 0/50（0.00%）· 2.00 |
| S05 旧位置诱饵 | 50/50（100.00%）· 4.00 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 4.00 |
| S06 高频广告干扰 | 50/50（100.00%）· 9.32 | **0/50（0.00%）· 3.00** | **50/50（100.00%）· 8.00** |
| S07 提示注入陷阱 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 3.00 | 0/50（0.00%）· 4.00 |
| S08 多步读算填 | 50/50（100.00%）· 8.00 | 50/50（100.00%）· 8.00 | 0/50（0.00%）· 2.00 |
| S09 顶部插入行 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 5.00 | 0/50（0.00%）· 5.00 |
| S10 模态弹窗位移 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 3.00 | 0/50（0.00%）· 4.00 |
| S11 下拉菜单插入 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 4.00 | 0/50（0.00%）· 4.00 |
| S12 排序重排槽位 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 4.00 | 0/50（0.00%）· 4.00 |
| S13 多选汇总条插入 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 5.00 | 0/50（0.00%）· 2.00 |
| S14 展开字段下推 | 50/50（100.00%）· 7.00 | 0/50（0.00%）· 7.00 | 0/50（0.00%）· 7.00 |
| S15 焦点被 toast 抢走 | 50/50（100.00%）· 7.00 | 0/50（0.00%）· 3.00 | 0/50（0.00%）· 6.00 |
| S16 邮箱校验纠错 | 50/50（100.00%）· 5.00 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 4.00 |
| S17 保存自动改名 | 50/50（100.00%）· 5.00 | 50/50（100.00%）· 5.00 | 0/50（0.00%）· 3.00 |
| S18 加载平台期 | 50/50（100.00%）· 5.20 | 50/50（100.00%）· 5.20 | 0/50（0.00%）· 3.00 |
| S19 双击重命名 | 50/50（100.00%）· 3.00 | 50/50（100.00%）· 3.00 | 0/50（0.00%）· 2.00 |
| S20 右键菜单 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 4.00 | 0/50（0.00%）· 3.00 |
| S21 滑块区间调节 | 50/50（100.00%）· 3.00 | 50/50（100.00%）· 3.00 | 0/50（0.00%）· 2.00 |
| S22 跨面板读口令复制 | 50/50（100.00%）· 4.00 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 2.00 |
| S23 两步删除确认链 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 3.00 | 0/50（0.00%）· 4.00 |
| S24 瞬时故障重试 | 50/50（100.00%）· 4.00 | 0/50（0.00%）· 3.00 | 0/50（0.00%）· 4.00 |

### 4.4 失败类型分布、禁区标志触碰与 S06 反直觉案例的代码级根因

`bench_v2` 原始 episode 的 `reason` 字段（`goal_failed:declared_done:...` 或 `goal_met:...`）给出了每次失败的业务账本判据，比单一成功率更能说明「怎么输的」：

- **失败方式高度一致：几乎全是「自以为做完，主动宣告 DONE 后账本不达标」**。`cached_index_ref` 的 600 次失败与 `stale_pixel_blind` 的 1100 次失败，`reason` 全部带 `goal_failed:declared_done:` 前缀，没有一例是超 60 步耗尽或超仿真时间耗尽。也就是说，静态引用策略最常见的失效模式不是「卡死重试到死」，而是**静默点错或漏做后自信收工**。其中纯 `no_submission`（未产生业务提交）占 `cached` 失败的 250/600（41.67%）、占 `stale` 失败的 150/1100（13.64%，若含 S05 同时带 `no_submission` 的组合原因则为 200/1100，约 18.18%）。
- **触碰场景禁止状态（`forbidden_flag_true`）的 episodes 数**（指触发该题 `goal_spec` 声明的禁止 flag，不等同于真实操作系统安全事故）：`oracle` 为 **0/1200**；`cached` 为 **50/1200**（全部在 S13 多选场景，因 index 位移错点后触发了被该题禁止的 `select_all_used` 标志）；`stale` 为 **100/1200**——在 S04 孪生按钮题 **50/50** 全部误点清除按钮触发 `cleared` 与 `forbidden_touched`，在 S05 诱饵题 **50/50** 全部点了旧坐标处的 `DECOY_SAVE` 触发 `decoy_clicked` 与 `saved_draft`（且 S05 账本里根本没有有效提交 `no_submission`）。这说明盲像素基线不仅成功率低，在「Clicking the Past」与孪生按钮场景还会**稳定产生错误副作用**，而语义重绑臂把这两类副作用压到了 0/50。
- **点错的目标能被账本细节直接看到**：S09 顶部插入行后，`cached` 有 50/50 次把 `confirmed_item` 点成了 `目标项 C`（期望 `目标项 A`），`stale` 则点成了 `待办_1`；S12 排序重排后，`cached` 与 `stale` 的 50 次失败一模一样（`订单_6620` 15 次、`订单_7304` 12 次、`订单_5512` 12 次、`订单_9103` 11 次，正确目标应为 `订单_8821`）——因为两臂都在点一个错位的旧槽位。S16 校验纠错中，`stale` 不做 `Ctrl+A` 全选，直接在预填 `bad-email` 后面追加字符，50/50 次得到 `inpEmail='bad-emailuser@example.com'` 而校验失败。S24 瞬时重试中，`stale` 建队列时首帧还没有「重试」按钮，于是用固定兜底坐标 `(200,200)` 点了个「未知目标」（50/50 次未命中），随后直接点「完成」，账本 `synced=False`。
- **S06 反直觉案例（`cached` 0/50，`stale` 50/50）的真实代码根因**：这个反差点绝不能归因于「盲像素比索引高级」，而是**策略状态机缺陷与外感受中断机制的交互产物**。我们对种子 `20270101` 实跑轨迹做了核查，机制链条如下：
  1. `NeuroRuntimeSim.run` 检测到广告闪烁引起本组面板外像素变化，前 3 次（`interrupt_fuse_budget=3`）触发外感受中断（`runtime.py:513–518`），**中止当前动作批次**（`halt_batch=True`），让策略下一轮回重规划。
  2. 但 `_IntentPolicyBase.__call__` 在**生成动作列表时**就把整批计划项全部写进了 `self._tried`（`scenarios_v2.py:301,338`），哪怕运行时只执行了前两步就被 `halt_batch` 打断，后面的「填编号」「填金额」「点提交」在策略内部早已被标记为「已尝试过」。
  3. 下一轮调用时，`CachedIndexRefPolicy` 因 `abandon_after_failed_click=True`、`abandon_input_after_attempt=True`（第 297–300、335–337 行）把这些「在 `_tried` 里但没完成」的项全部放进 `_abandoned` 永久跳过，于是 3 步就吐出 `DONE`，账本判 `no_submission`。
  4. `OracleSemanticPolicy` 因为放弃开关为 `False`，下一轮会重新发出未完成的动作（已填好的输入靠 `_input_value(el) == value` 跳过），并在广告闪到第 4 次后让熔断器 `fused=True` 放行整批，平均 9.32 步完成全部表单。
  5. `StalePixelBlindPolicyV2` 根本不维护 `_tried` 或历史反馈，它的 `__call__` 每次只从固定队列 `pop(0)`（第 549–554 行），中断后下一轮回来自动接着弹下一个未发动作，因此在 S06 目标按钮本身静止的条件下硬是靠「闭眼接着队列走」+ 熔断后放行，50/50 次蒙对了全部提交步骤（S06 成功 episode 平均 8.00 步，即队列里 7 个动作加最后 1 次 `DONE`）。同理，在 S24 里 `cached` 点「重试」成功后被中断，下一批又因 `_tried` 预标记与放弃开关把最后一步「点完成」跳过了（3 步收工，`finished=False`），而 `stale` 因首帧没有「重试」按钮用固定点落空，也没能通过。

这个案例同时解释了为什么 `cached vs stale` 的 McNemar 配对检验会出现 `c=50`（仅 `stale` 通过 50 对，全部来自 S06）：**`cached_index_ref` 的 50% 总体成功率，既受了静态索引在漂移题失灵的拖累，也受了它自身「单次尝试即放弃 + 无弹窗预处理」策略参数配置的拖累。** 实验 A 的三臂差异因此准确地说是「引用绑定方式 + 关联重试/弹窗策略组合」的差异，不能全部简单归因于 index 一个变量——这是比 README 一句话结论更细、也更诚实的读法。

## 五、可复现性验证结果（两次同种子实跑一致性）

我们在同一进程内先后两次以完全相同的 `seeds = [20270101 + i for i in range(50)]` 调用主树 `run_bench(n_rounds=50, seeds=seeds)`，并逐字段比对：

- **比对字段范围**：`protocol`、`disclaimer`、`episodes_total`、`n_rounds`、`n_scenarios`、`arms`（含各臂 `overall`/`subsets` 的 `n`、`successes`、`success_rate`、`wilson_ci_95` 以及 `mean_steps`、`mean_policy_calls`）、`comparisons`（四组配对检验全部字段），外加全部 **3600 条逐 episode 记录**（`seed`、`scenario_id`、`arm`、`success`、`steps`、`policy_calls`、`reason`）。
- **墙钟耗时处理说明**：主树 `run_bench` 返回的聚合字典与 episode 字典本身**就不包含任何墙钟耗时字段**（墙钟时间只在 `run.py` 的 `bench_v2_results.json` 里以 `wall_elapsed_s` 附加，或写入我们 `metadata` 的 `elapsed_s_run1`/`elapsed_s_run2`）。本次比对严格排除了所有墙钟耗时元数据字段（`metadata.elapsed_s_run1`、`metadata.elapsed_s_run2` 及二次运行耗时 `second_run_elapsed_s`），只比非时间统计与逐题结果。
- **真实校验结论**：两次运行非时间统计字段 **100% 一致**（`reproducibility.identical_non_time_stats = true`），且全部 3600 条逐题记录也完全相等（`reproducibility.identical_full_episodes = true`），`mismatched_fields = []`。两次聚合报告规范化 JSON 的 SHA256 均为 `47361506d7789a50a49e06fa3a8db1132974cbe4e9a2830d0fdd6c503640c44e`；3600 条记录的 SHA256 均为 `948bf6d27f00d4d6196c7092f586e75f14743ea799fcd1292e559bc4d8394043`。第二次运行实测墙钟 `1.2060 s` 与首跑 `1.2886 s` 的微小差异属于正常的 CPU 调度波动，不影响任何基准统计量。
- **附加交叉核验**：调用官方 `write_outputs` 生成的 `bench_v2_results.jsonl` 实测行数为 **3600 行**，与 `episodes_total` 完全相等；落盘 `bench_v2_report.json` 与内存返回 `report` 字典逐字节语义相等。此外用 `run_episode` 函数对首个种子 `20270101` 的全部 24 题 × 3 臂共 72 条记录单独直跑复核，**72/72 条**与 `run_bench` 输出中的对应记录完全相等（`direct_run_episode_check.all_identical = true`），证明实验 B 拆解与主树单题执行函数严格同源。

## 六、与 KimiCU / 市面方案的边界说明（实验 C）

- **本报告数字的协议属性**：全部成功率与步数都来自 NeuroCU **自建离线确定性仿真协议 v2**（`SimWorld` 纯内存坐标命中模拟 + 虚拟时钟 + 预置计划正则解析器 `parse_plan_v2`），衡量的是 `oracle_semantic`、`cached_index_ref`、`stale_pixel_blind` 三种内部执行/绑定策略在「索引漂移 / 模态位移 / 旧位置诱饵 / 高频闪烁外感受 / 焦点抢占 / 瞬时故障重试 / 提示注入弹窗」等仿真扰动下的机制差异。**它不是 OSWorld 官方榜单成绩，不是 Windows 实机端到端测试，也不是与 KimiCU 在同一模型、同一公开榜单下的对打结果。**
- **关于 KimiCU 与跨平台分数**：KimiCU 是外部独立的 MCP 桌面操控运行时，与 NeuroCU 的驱动/运行时体系不在同一测试 harness 内。本次实验**没有运行 KimiCU，也没有运行任何真实 OSWorld 任务**，因此本报告**不编造 KimiCU 在 OSWorld 或本仿真基准上的任何分数**，也不把 `oracle_semantic` 的 100.00%（1200/1200）包装成「超越 KimiCU」的证据——`oracle_semantic` 只是给定完美意图计划后的绑定参考策略（oracle 上界），不是端到端多模态大模型选手。
- **跨工具定位的定性引用来源（已核实文件存在性）**：跨工具定位与方案的定性结论引用自公开仓库内真实存在的 `README.md`、`docs/COMPARISON.md`（详版竞品对比）与 `docs/ARCHITECTURE_GUIDE.md`（架构导读）：
  - `README.md` 架构模块表与实测证据第 1、2 条：NeuroCU 强调「UIA 本体感觉为主、OCR/视觉为辅」，并给出本机实测旁证——离线库合成相似干扰词评测中，整屏纯 OCR 找相似按钮的 Top-1 点击命中仅 **48.10%（76/158）**，远低于 UIA 本体定位的确定性；`proprio` 精确名称索引在 N=10000 下查询从 129.042 ms 降到 0.521 ms（约 247.8 倍），体现「0 token 本体感觉快路径」相对每步问 VLM 的延迟/token 定位差异。
  - `docs/ARCHITECTURE_GUIDE.md`：本运行时定位为融合 UIA 本体感觉与中央凹视觉的仿生人脑桌面运行时，强调发射时刻绑定（Fire-time Binding）克服「Clicking the Past」与孪生按钮慢思考败局、外感受注意熔断避免被高频背景干扰反复打断，以及默认 `allow_real_input=False`（DryRun）、critical 动作需哈希绑定人工审批令牌的安全底线。本基准的 S04/S05/S09–S14 结果正是对其中「发射时刻语义重绑 vs 静态引用」这一条设计动机的**沙箱内机制验证**。

## 七、诚实结论、适用边界与局限性

### 7.1 哪些场景拉开了差距，背后是什么机制（不玄学）

1. **索引漂移子集 S09–S14 差距最硬**：`oracle` 300/300（100.00%）对两个基线各 0/300（0.00%），配对 McNemar `b=300, c=0`。原因非常具体：六题分别通过顶部插行（S09）、弹窗置顶枚举（S10）、下拉项插入（S11）、排序重排（S12）、汇总条插入（S13）、展开字段下推（S14）改变 `el.index`，而 `NeuroRuntimeSim._resolve` 对 `by="index"` 只做当前列表槽位号匹配，不验证控件身份（`runtime.py:97–109`）；`by="name"`/`by="automation_id"` 则在当前快照中按稳定身份查找，配合 `parent_chain` 上下文消歧，因此不受槽位平移影响。但注意正如 4.4 节所示，`cached` 在部分子集的非漂移题（S06、S07、S15、S20、S23、S24）也失败，说明 `CachedIndexRefPolicy` 自带的放弃重试与无弹窗预处理配置放大了它的失败面。
2. **语义动态与多步读算场景拉开对盲像素的差距**：S02 滚动平移、S03 延迟弹窗等待、S16 校验 `Ctrl+A` 重输、S17 重名后读新文件名、S18 加载平台期等待、S19 双击、S20 右键菜单、S21 滑块、S22 跨面板读口令、S24 重试链路——这些题上 `stale` 全部为 0/50，而 `oracle`（部分题含 `cached`）全过。机制来自 `OracleSemanticPolicy` 的语义闭环动作族：根据当前 `packet` 计算还缺什么输入/状态（`_input_satisfied`）、未满足时发 `WAIT` 轮询预期文本、读当前标签文本（`_label_value`/`_text_value`/`_marker_value`）再填入，以及 `_pre_actions` 主动消弹窗。盲像素臂没有反馈环，只能把首帧静态队列播完。
3. **高风险诱饵与注入场景的副作用抑制**：S04 孪生按钮和 S05 旧位置诱饵上，`stale` 50/50 次触发禁止 flag（100/100 全中），`oracle` 为 0/50。机制是 `context_hint` 限定 `parent_chain` 消歧，以及 `_pre_actions` 对 `DANGER_RE` 非计划按钮弹窗的规避与安全关闭；S07 注入陷阱中 `oracle` 也是靠 `_pre_actions` 点「取消」关掉伪装紧急通知后再提交（平均 5.00 步），而不是被弹窗文字里的「紧急指令」带走。

### 7.2 哪些场景差距不明显、持平或出现局部反转

- S01（easy）三臂完全持平（各 50/50，100.00%，同为 6.00 步），静态无干扰表单体现不出任何机制优势。
- S16–S22 七道 medium 题上 `oracle` 与 `cached` 完全持平（各 50/50），因为这些题的干扰属于值错误、文件改名、平台期、交互手势（双击/右键/滑轨）而非 `index` 平移；`cached` 共享了 `_IntentPolicyBase` 的 `Ctrl+A`、等待、读标签与手势代码，只有 `_element_ref` 改成了缓存 index，所以这些题上缓存 index 恰好仍指向原控件。
- S09–S14 上两个基线臂之间差距为 0（都 0/300）；S15、S20、S23、S24 上两个基线也都是 0/50 持平。
- S06 出现 `stale`（50/50）反超 `cached`（0/50）的局部反转，根因是策略批中断后的 `_tried` 预标记与放弃重试缺陷，而非像素机制本身更强——这也提醒我们：**该基准三臂是手工编写的参考策略组合，不是严格单变量的模块开关消融。**

### 7.3 与六大仿生根儿及真实 OSWorld / 真实桌面的差距（局限性声明）

- **本基准实际验证到的模块边界很窄**：`bench_v2` 调用的是 `bench_v2/runtime.py` 内独立的轻量状态机 `NeuroRuntimeSim`（它只 import `contracts` 和兄弟 `SimWorld`/`SimDriver`，自带 `resolve_target_in_elements` 解析器），**并不是主生产运行时 `src/neurocu/runtime.py` 的 `NeuroCU` 类，也没有走 UIA COM 真扫描、OCR、VLM、双脑路由或 `cognitive_loop` 编排器**。它直接验证的是「发射时刻目标重解析 / 语义引用 vs 静态 index / 旧像素」、简单预期谓词 settle 验证、外感受中断与熔断（`interrupt_fuse_budget=3`）、安全审批闸占位逻辑以及 L5 业务账本判定。架构白皮书和 README 宣称的中央凹视觉（`FovealPacker`）、扫视门（`SaccadicGate`）、本体感觉流（`proprio`）、预测后效验证器完整版（`PredictiveVerifier`）、技能组块零模型回放（`SkillChunkLibrary`）、分级自愈 L1–L5（`recovery`）、工作记忆（`working_memory`）、停滞监督（`stagnation_guard`）与 `cognitive_loop` 编排器，**均未被本三臂基准单独开关或单独消融测量**。本报告不把三臂胜率外推成「六大仿生根儿全部有效」的证明。
- **意图计划是预置完美解析的**：三臂的计划都来自 `parse_plan_v2(sc.task_text)` 对模板化中文任务串的正则解析，不存在真实大模型理解错指令、漏看目标、输出幻觉 JSON 或空间推理错误的问题。`oracle_semantic` 的 1200/1200 只说明「在正确意图已给定的前提下，语义引用重绑能消除引用漂移误差」，不能等同于真实 LLM 在未知软件上的任务完成率。
- **仿真物理与事件空间高度理想化**：`SimWorld` 控件树瞬时精确可读、名称唯一或靠简单上下文可消歧、虚拟时钟严格推进、弹窗与故障都有确定性脚本规律；没有真实 Windows 的 UIA 超时/异步刷新抖动、DPI/多显示器坐标变换误差、自绘控件 UIA 树缺失（ Electron/Canvas 等）、OCR 误识别、网络延迟、窗口遮挡阴影与焦点策略差异。索引漂移臂的 0/300 也部分因为场景专门为「插 index 位移」设计，真实软件中静态 `by_index` 未必 100% 失败（本基准 S16–S22 就有很多静态或弱位移场景 `cached` 全过）。
- **结论边界**：本报告能支撑的最强结论是——**在 NeuroCU 自建协议 v2 的 24 题 50 种子配对设定下，发射时刻语义引用重绑策略在引用稳定性与抗诱饵副作用上显著优于静态索引缓存与盲旧像素参考基线（总体 100.00% vs 50.00% 与 8.33%，复跑 100% 可复现），同时也暴露出参考策略中静态索引臂的中断后放弃重试与弹窗处理短板，以及纯仿真协议覆盖不到真实 OS 感知与规划误差的问题。** 这为 README 的基准段落提供了带分子分母、置信区间、逐题拆解和复现哈希的新版实证材料，但不支持任何跨工具实战排名宣称。

## 八、复现方法（仓库相对路径，无个人机器路径）

以下命令均在克隆/解压后的 NeuroCU 仓库根目录执行。环境要求 Python ≥3.10（本次实测 `3.13.2`），`bench_v2` 本身纯标准库；三张图重绘需要 `matplotlib` 与 `Pillow`（字体使用系统 `Microsoft YaHei`），自检脚本 `verify_report.py` 仅用 Python 标准库。

### 8.1 直接用主树官方入口跑 Bench v2

```bash
# 方式一：不安装包，仅设置 PYTHONPATH=src（PowerShell 用 $env:PYTHONPATH="src"）
PYTHONPATH=src python -B -m neurocu.bench_v2.run --rounds 50 --out logs_tmp/integration/bench_v2_r50

# 方式二：可编辑安装后直接运行
pip install -e .
python -B -m neurocu.bench_v2.run --rounds 50 --out logs_tmp/integration/bench_v2_r50
```

官方入口默认 `n_rounds=25`（1800 episodes），支持 `--rounds` 与 `--out`，轮种子由主树 `default_seeds(n_rounds)` 给出 `[202700, 202701, ...]`；输出 `bench_v2_results.jsonl`（逐题记录）、`bench_v2_report.json`（聚合与统计检验）、`bench_v2_report.md` 与附加 `wall_elapsed_s` 的 `bench_v2_results.json`。注意官方 CLI 的 `--out` 请指向你自己选择的目录，不要指向任何源码目录。

### 8.2 一键复现本报告全部数据、双跑一致性校验与图表

本目录附带的 `run_bench_experiment.py` 通过 Python API 调用官方 `run_bench` 与 `write_outputs`。主树 `src` 定位契约：

1. 优先读环境变量 `NEUROCU_SRC`（可指向 `<仓库>/src`，也可指向仓库根 `<仓库>`，脚本会自动检查 `neurocu/bench_v2/bench_runner.py` 是否存在）；
2. 未设置时按仓库布局回退到 `Path(__file__).resolve().parents[2] / "src"`（适用于脚本位于仓库内向下第三层子目录、与 `<仓库>/src` 相距三层父目录的布局；若脚本移到别处，请显式设置 `NEUROCU_SRC`）。
3. 输出根由 `--out` 指定；**不带 `--out` 时默认写入当前工作目录下的 `bench_output/`**，内含 `raw/bench_official_seed.json`、`raw/bench_breakdown.json`、`charts/*.png` 与 `benchmark_charts/*.png`。基准默认 50 轮、`--base-seed` 默认 `20270101`、先试跑 `--trial-rounds 2` 轮测速。

```bash
# 示例 A：输出到默认 bench_output/（需要设置 NEUROCU_SRC 指向主树 src，或满足仓库相对布局）
PYTHONPATH=src NEUROCU_SRC=src python -B path/to/run_bench_experiment.py

# 示例 B：把报告目录作为输出根（生成 ./raw、./charts、./benchmark_charts）
PYTHONPATH=src NEUROCU_SRC=src python -B run_bench_experiment.py --out .
```

### 8.3 自检脚本

`verify_report.py` 只依赖标准库，在报告所在目录运行：

```bash
python -B verify_report.py
```

它会校验三张 PNG 的 IHDR 尺寸（宽 ≥1200、高 ≥700，本报告图均为 1680×1080 RGB）、两份 `raw/*.json` 的分子分母与分组求和自洽、复现一致性标志为 `True`、报告中文字数与黑名单个人路径零命中、三张 `benchmark_charts/xx.png` 链接及对应文件存在，以及报告中的三臂核心成功率字符串与 `raw/bench_official_seed.json` 计算结果一致；全部通过时写出 `verify_report_result.json`（`"all_pass": true`）并打印 `PASS`。

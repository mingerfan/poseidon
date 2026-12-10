# R14-M2a2 执行规格：CPU 降耗（P0–P2）与完整 Qwen2-0.5B 本地归档恢复（P3）

本规格承接 [R14-M2a-cpu-search-and-generic-mask.md](R14-M2a-cpu-search-and-generic-mask.md) 的实测结果（BERT 三臂完成终态核验并交付 `10,705 → 10,305` Boot、预计延迟 `2,822,851,468 → 2,720,507,308 μs`、分类一致率 `100%`、峰值 RSS `2.51 GiB`；离线 `rules` TTFI 为 `206.19 s`，其中终态 20 条打包 Mock 占 `103.26 s`、4 样本精确 Mock 占 `20.73 s`、相邻完整计价 `21.05 s`、独立回放 `7.93 s`），在进入 `R14-M2b`（GPU 8192 槽重打包与 A800 单层密文先导）前，集中完成 **P0 → P3** 四阶段纯 CPU 攻坚：

- **P0**：BERT 同候选重复配对剖析基准；
- **P1**：双路径终态 Mock 位精确降耗与 300 秒离线 `rules` 搜索重排；
- **P2**：Lowering 紧凑常量池追踪、放置键降耗与独立回放加速；
- **P3**：从本机归档选择性恢复完整 24 层 Qwen2-0.5B 工件（559 权重 + 原 tokenizer + 全层 PT-DSL + 授权 43 样本），并在 `≤ 4.0 GiB` RSS 内完成代表层与词表头实测及条件准入的 25 组件搜索。

本轮默认纯离线 `rules`（DeepSeek API 调用为 **`0`**，P4 扩展组合消融延后至本轮收口后按需单独立项）。

---

## 一、冻结边界、向后兼容与总纪律

- **执行边界**：本轮 100% 纯 CPU；GPU 运行、重编译、Slurm 申请、新权重下载、确认集（`confirm`）与报告集（`report`）样本读取均为 **`0`**。严禁执行 `git commit / push / PR`。
- **向后兼容硬约束**：
  - 既有全部测试断言零修改（`test_fast_*.py`、`test_search_*.py`、`test_r14a_*.py`、`test_r14c_*.py`、`test_r14m2_*.py`、`test_qwen_layered_structure.py`、`test_qwen_mapped_reference.py` 必须全部通过）；
  - `SearchBudget` 默认 `schedule='legacy'` 与 `schedule='r14m2'` 的既有时钟属性（含单模型 `165 / 290`、双模型 `(0, 95, 142)` / `(145, 245, 288)`）、`CacheIdentity`、`RegionDagCache` 与 `ComponentSummaryCache` 的既有签名和返回字段全部保持兼容；
  - 沿用原模型权重、冻结近似系数、原 `r8-v11 / v8-6.24` 验收规则、数学容差 `1e-12 + 1e-12 * abs(ref)` 与原 CKKS 容差定义。
- **内存与缓存上限**：Mac 本机单进程峰值 RSS 硬限 **`4.0 GiB`**，任务级缓存池总上限 **`1.5 GiB`**。
- **计时统计口径**：全部性能对比采用**同机、同候选、同口径**，以 **1 次预热 + 3 组独立子进程交替配对**（`off → on` 与 `on → off` 交替）统计 **P50 与 P95**，显式计入预热记录与原子落盘时间。

---

## 二、阶段 P0：同候选归因重测、720 秒分账与 P1 放行判定（修订版）

本节修订原 P0 方案（原方案因跨候选比较 A 与历史 B、全量 20 条 Mock 叠加重度逐算子埋点及 3 组全量外推约 `846 s > 720 s` 触发 `S0-PROFILE-DRIFT`）。P1–P3 的优化范围与数值验收保持原规格不变。

### 2.1 锁定工作负载与测量单元

全部运行均在同一台 Mac 上以独立子进程串行执行，锁定环境变量 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`，模型资产固定为 `A1-bert-prepare-v2-a620-20261030/model`、`qwen48`、R121、`r8-v11 / v8-6.24` 及原 20 条内部留出样本（固定原存储顺序，严禁读取确认集与报告集）。

| 代号 | 程序定义（均 38 条 AST，基于 `iteration-4.ptdsl` 第 12 行 softmax） | 角色 |
|---|---|---|
| **A** | 原 `iteration-4.ptdsl`（`inv_iters=3, step_inv_iters=2`） | 缓存基线首图 + 全量轻量 Mock 候选对照 |
| **A′** | 第 12 行 `inv_iters: 3 → 2, step_inv_iters=2` | 缓存开关 `off / on` 相邻候选对照（`A → A′`） |
| **B** | 第 12 行 `inv_iters=3, step_inv_iters: 2 → 1`（规范化 AST 须核对与历史 `rules/model-candidate.json` 全等，已验 `10,305` Boot） | 全量轻量 Mock 历史环境漂移锚点 + 短探针母体 |
| **`B_probe`** | 取自 B 的确定性前缀（第 1–12 行至 `p0 = softmax(...)` + `return p0`，原权重、`L=40, D=128, slots=16384` 与 `step_inv_iters=1` 全不变） | 3 组短埋点开销配对与 Mock 分项占比剖析 |

四个锁定测量单元：
1. **单元 `C-Pair`（缓存开关 `A → A′`）**：单进程内先 `estimate_normalized(A, verify_plan=True)` 再 `estimate_normalized(A′, verify_plan=True)`；`off` 与 `on` 采用**完全对称的粗粒度埋点**（移除对 `_Capture.add / constant` 的 50 万次逐调用包裹，改在 `StatementTraces.start / finish` 与 `_Capture.complete` 的 31 次语句边界计 `capture_overhead_s`，保留 `Backend.const`、`slots.memoize`、`PlacementCache.get`、`plan.deepcopy` 与 `plan['timing']`）。进程内完成等价核对，根 JSON 仅落盘布尔结果与计数摘要（不把 10,705 长度 `boot_nodes` / `substitutions` 原始数组重复写入根文件）。
2. **单元 `M-Exact-Full`（4 样本精确 Mock，轻量无逐算子埋点）**：入口与历史 `fast_tuner.py` 一致——在 `SearchBudget(schedule='r14m2', packed_validation=True)` 下调用 `validation.exact_check(prog, ctx, engine='mock')`，固定样本 `val_inputs[0:4]`、单批 `(4, 16384)`、`PackedMockBackend`；计时起止紧贴 `exact_check` 调用前后。
3. **单元 `M-Approx-Full`（20 样本打包 Mock，轻量无逐算子埋点）**：入口与历史一致——在同一 `SearchBudget` 下调用 `transformer_tuner.measure_tuning(prog, ctx, 20, rule='v8-6.24', engine='mock')`，固定样本 `val_inputs[0:20]`、`MOCK_VAL_BATCH=10`（两批 `[0:10]`、`[10:20]`，批形状 `(10, 16384)`）、`PackedMockBackend`；计时起止紧贴 `measure_tuning` 调用前后，仅额外记录每批外层起止墙钟，零逐算子 monkey-patch。
4. **单元 `M-Short-Probe`（`B_probe` 短探针，单样本 `val_inputs[0:1]`）**：直接调用 `validation.execute(B_probe, ctx.weights, batch_1, engine='mock', exact=True/False, observer=probe_observer)`，在同一进程内分别测 `exact(n=1)` 与 `approx(n=1)`。`light` 模式零逐算子埋点，仅记外层墙钟；`inst` 模式通过轻量 `InstrumentedPackedMockBackend` 子类内联计数（避免重复包裹 `np.errstate.__enter__/__exit__` 产生额外闭环开销），拆分 `input_pack_s`、`const_and_diag_s`、`slot_add_sub_s`、`slot_mul_s`、`slot_rot_s`、`errstate_and_finite_s`、`observer_domain_s`、`unpack_and_gc_s`。

### 2.2 三类严格分离的归因比较与证据边界

1. **埋点开销（`B_probe`，`light` vs `inst`，3 组交替：`light→inst`、`inst→light`、`light→inst`）**：
   - 分母为 `light_wall_s`，分别对 `exact` 与 `approx` 计算 `overhead_ratio = (inst_wall_s - light_wall_s) / light_wall_s` 的 3 组 P50 / P95；
   - 可接受上限：`P50(overhead_ratio) <= 0.35`（`exact` 与 `approx` 均须满足）；
   - **严格禁止将短探针测得的埋点开销从全量锚点墙钟中扣除**。
2. **候选差异（全量轻量 `A_light` vs `B_light`，同一轻量无埋点模式）**：
   - 分别报告 `delta_exact_s = A_exact_light - B_exact_light`（及相对比 `delta_exact_s / B_exact_light`）与 `delta_approx_s = A_approx_light - B_approx_light`（及相对比），定量隔离 `step_inv_iters: 2 → 1` 对双 Mock 路径的全量影响。
3. **环境漂移（同候选同口径比历史）**：
   - **缓存路径（`A → A′`）**：以 3 组 `C-Pair` 的 P50 对比历史 R14-M2a `cache-benchmark.json`（`adjacent_off = 20.47 s`、`adjacent_on = 21.05 s`、`independent_replay_on = 7.93 s`）；
   - **Mock 路径（`B_light`）**：先核对历史 `ABLATION.json` 的入口、样本、批大小 `(4)` / `(10, 10)` 与 `PackedMockBackend` 一致性（并显式标注历史在同进程搜索后运行、当前在独立子进程热机后运行的差异）；主参考取历史三臂中位数（`exact = 20.73 s`、`approx = 110.72 s`），同步报告相对历史 `rules` 单臂（`20.73 s / 103.26 s`）与三臂区间（`[20.68, 24.25] / [103.26, 112.00]`）的偏差；若未来存在缺少历史同口径记录的指标，统一以本轮同机无埋点实测建立 `self_anchored` 基线供 P1/P2 对比，严禁混比埋点与无埋点墙钟。
4. **全量与短探针证据分工**：
   - 仅由**全量同候选运行**支撑：环境漂移判定、A vs B 候选耗时差、完整 4 样本精确与 20 样本打包 Mock 数值验证、3 组 `A → A′` 缓存 P50/P95 及结构等价；
   - 仅由**3 组 `B_probe` 短探针**支撑：埋点开销 P50/P95 与 Mock 分项耗时占比排序（指导 P1 优先级）。

### 2.3 720 秒绝对单调时钟调度表（含预热、子进程启动与落盘）

基于前次 P0 停机实测（`warmup.json` 全 BERT `n=1` 约 `22.96 s`、`cost` 单臂 `~43–48 s`、`B` 历史轻量全量约 `125–135 s`、`B_probe` 为 BERT 约 `25%` 算子量故单次 `n=1` `exact+approx` 约 `7–8 s`），全流程在 **720 秒**绝对时钟内按以下顺序派发（与候选预算对比：原 `35 s` 短对照对 6 次子进程偏紧，本表实测校核后调整为 `30 + 310 + 305 + 55 + 20 = 720 s`，预计实测总墙钟约 `605–625 s`，预留 `~95–115 s` 缓冲；前段提前完工的结余时间自动顺延给后续阶段，但 `[700, 720 s]` 永作收尾硬保留）：

| 阶段 | 执行顺序与子进程内容 | 重复与统计量 | 实测推算 | 阶段预算 | 最晚截止 | 停止派发条件 |
|---|---|---|---:|---:|---:|---|
| **0. 轻量预热** | 1 个子进程 `warm-cost`：仅跑 1 次轻量 `estimate_normalized(A, verify_plan=True)`（热机 OS 页缓存与 NumPy/BLAS，**取消原 45 s Mock 预热**） | 1×（不入 P50/P95，计入 720 s 总钟） | `~22 s` | `30 s` | `t ≤ 30 s` | 超 `30 s` 终止并记 `S0-INCOMPLETE-BUDGET` |
| **1. 三组缓存配对** | 6 个独立子进程（先于重 Mock 执行，避免热降频污染）：Pair 1 `off→on`、Pair 2 `on→off`、Pair 3 `off→on`，各跑 `C-Pair(A → A′)` | 3 组 → **P50 / P95** | `~270 s`（单进程 `~45 s`） | `310 s` | `t ≤ 340 s` | 距 `340 s` 余量 `< 48 s`（且总余量 `< 370 s`）即停派；若 Pair 1 与 Pair 2 同指标落在 `±20%` 同侧外部则提前停机 `S0-ENV-DRIFT` |
| **2. 全量轻量 Mock 锚点** | 2 个独立子进程（零逐算子埋点）：① `anchor-B-light`（B 跑 `M-Exact-Full` + `M-Approx-Full`）；② `anchor-A-light`（A 跑 `M-Exact-Full` + `M-Approx-Full`） | 各 1× → **仅报实测墙钟与逐批墙钟**（不做 N=1 分位数） | `~272 s`（B `~130 s` + A `~142 s`） | `305 s` | `t ≤ 645 s` | 先跑 B；派发下一锚点前须满足 `700 - t ≥ 155 s`，不足即停派并保存已完成锚点 |
| **3. 三组短埋点对照** | 6 个独立子进程（3 组交替：`light→inst`、`inst→light`、`light→inst`），每进程跑 `M-Short-Probe(B_probe)` | 3 组 → **P50 / P95**（埋点开销与分项占比） | `~45 s`（单进程 `~7.5 s`） | `55 s` | `t ≤ 700 s` | 派发下一组前须满足 `700 - t ≥ 18 s`，到达 `700 s` 立即停止派发 |
| **4. 汇总与原子落盘** | 聚合所有统计量、执行 §2.5 门控表、原子写盘 `p0-profile.json` | 1× | `~2 s` | `20 s` | `t ≤ 720 s` | `[700, 720 s]` 硬保留，确保任何停机均可完整落盘 |

### 2.4 `p0-profile.json` 固定字段规范

- 顶层：`status`（见 §2.5 停机/放行码）、`admit_p1`（bool）、`diagnostic_only`（bool，未齐或失败为 `true`）、`budget_s`（720）、`elapsed_s`、`persist_s`、`max_worker_rss_bytes`、`total_task_rss_limit_bytes`、`env_threads`、`workloads`（A / A′ / B / `B_probe` 的 AST 一致性核对摘要）。
- `warmup`：`worker_wall_s`、`first_estimate_s`、`boots`、`peak_rss_bytes`。
- `cache_pairs`：`completed_pairs`（0..3）、`pairs[]`（各含 `order`、`off` / `on` 的 `timing`、`equivalence_passed`、`equivalence_summary`、`peak_rss_bytes`）、`summary_p50_p95`（完成 3 组时输出全部 `COST_FIELDS` 的 P50 / P95）。
- `full_mock_anchors`：`B_light` 与 `A_light`（各自含 `exact_wall_s`、`approx_wall_s`、`approx_batch_walls_s`、`exact_numeric`、`approx_numeric`、`peak_rss_bytes`、`historical_entry_compat`）、`candidate_delta_A_vs_B`（实测绝对/相对差）、`env_drift_B_vs_hist`（对历史三臂中位数与 `rules` 臂的偏差）。
- `short_mock_probes`：`completed_pairs`（0..3）、`pairs[]`（交替 `light / inst` 墙钟、输出等价布尔与分项秒数）、`overhead_p50_p95`（`exact` 与 `approx` 的 `overhead_ratio` P50/P95）、`breakdown_share_p50_p95`（各项占 `inst_wall_s` 比例的 P50/P95）。
- `gates`：逐项门控判定表（`G1_cache_numeric`、`G2_mock_numeric`、`G3a_cache_drift`、`G3b_mock_B_drift`、`G4_probe_overhead`、`G5_completeness_rss`，每项含 `passed`、`observed`、`reference`、`limit`、`stop_code`）。

### 2.5 P1 放行与停机判定表

| 门控项 | 工作负载与统计量 | 参考值与通过界限 | 提前停止规则 | 失败停机码 | 是否放行 P1 |
|---|---|---|---|---|---|
| **G1 缓存数值与结构等价** | `A → A′` 全部已完成组（`off` vs `on`） | `boots_pred=10705`、`latency_pred_us=2822741948.0`、Boot 源值与消费边（`substitutions / outputs`）、`cuts`、`counts`、`distinct_consts` 与独立 `Count` 回放全等 | 任意 1 组出现不等立即停机 | `S0-NUMERIC-MISMATCH` | **否** |
| **G2 Mock 数值等价与异常检查** | `B_light`、`A_light`（4 精确 + 20 打包）；`B_probe`（`light` vs `inst`）；定向单测异常样本 | `exact_check['ok']==True`（`diff ≤ 1e-9`）；20 条 `feasible==True, agree==20, n_diverged==0`；B 的 `max_u / logit_rel_err` 复现历史（`≤ 1e-9` 差）；`B_probe` 开关埋点输出与域统计差 `≤ 1e-12`；溢出/NaN 抛同类型 `BackendError` | 任意 1 项不等立即停机 | `S0-NUMERIC-MISMATCH` | **否** |
| **G3a 缓存性能可比** | `A → A′` 3 组 P50：`adjacent_off`、`adjacent_on`、`independent_replay_on` | 对比 R14-M2a（`20.47 / 21.05 / 7.93 s`），三项 P50 相对偏差均 `≤ 20%`（即 `[16.38,24.56]`、`[16.84,25.26]`、`[6.34,9.52]`） | 同一指标若 Pair 1 与 Pair 2 落在 `±20%` **同侧外部**（数学上 3 组中位数必越界），即停于 Pair 2 后 | `S0-ENV-DRIFT` | **否** |
| **G3b Mock 环境漂移** | `anchor-B-light` 单次实测墙钟：`exact_wall_s`、`approx_wall_s` | 对比历史 B 三臂中位数（`20.73 s`、`110.72 s`），两项相对偏差均 `≤ 20%`（`exact ∈ [16.58,24.88]`、`approx ∈ [88.58,132.86]`）；同步记录相对 `rules` 臂偏差 | `anchor-B-light` 完成后即刻判定，越界即不再派发 `A` 与短探针 | `S0-ENV-DRIFT` | **否** |
| **G4 短探针埋点开销** | `B_probe` 3 组 `overhead_ratio` P50（`exact` 与 `approx`） | 两项 `P50(overhead_ratio) <= 0.35` | Pair 1 与 Pair 2 同项均 `> 0.35` 时提前停机 | `S0-INSTRUMENTATION-OVERHEAD` | **否** |
| **G5 完整度与资源上限** | 全局 720 s 时钟、单进程 RSS `≤ 3.5 GiB`、总任务 RSS `≤ 4.0 GiB` | 预热 `1/1`、缓存 `3/3`、全量锚点 `2/2`（B+A）、短探针 `3/3` 全部完成且资源不越界 | 任一进程 RSS 超 `3.5 GiB` 立即查杀记 `S0-RSS-LIMIT`；达 `700 s` 停派仍有未齐项记 `S0-INCOMPLETE-BUDGET` | `S0-RSS-LIMIT` / `S0-INCOMPLETE-BUDGET` | **否** |

- **放行结论**：仅当 **G1–G5 全部通过**，状态置为 **`P0_PASS_ADMIT_P1`**、`admit_p1 = true`、`diagnostic_only = false`，立即放行进入 **P1**（并以本轮同机无埋点的 `B_light`、`A_light` 与 3 组 `C-Pair` P50/P95 作为 P1/P2 的同口径基线）。
- **停机留痕**：任一停机码触发时，保留所有已完成配对与锚点数据原样写入 `p0-profile.json`（标 `diagnostic_only = true`、`admit_p1 = false`），不启动 P1–P3，写入 `$PT_RESULTS/registry.jsonl` 并原地更新 `STATUS.md`。

**允许改动文件（本轮 P0 重测）**：仅修改 `DSL/DSL_agent/scripts/pt_agent/experiments/r14m2a2_profile.py`（及新增轻量单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2a2_profile.py` 验证门控、提前停机与 `B_probe` 等价逻辑），严禁在 P0 放行前改动 P1–P3 生产模块。

---

## 三、阶段 P1：双路径终态 Mock 位精确降耗与 300 秒搜索重排

### 3.1 同时覆盖精确与近似双路径的 Mock 优化

改动文件：`backends/packed_mock.py`、`kernels/slots.py`、`transformer_validation.py`。

1. **精确常值填充窗口表示（`WindowedSlotArray`）**：
   - 将 `(batch, slots)` 向量表示为 `(head: (B, H), fill: (B, 1), tail: (B, T))`：逻辑上 `[0:H]` 取 `head`、`[H:slots-T]` 全等于 `fill`、`[slots-T:slots]` 取 `tail`，仅当 `H + T < slots // 2` 时启用；一旦运算或旋转导致合并后覆盖宽度 `≥ slots // 2`，自动无缝回退标准稠密 `(B, slots)` 数组。
   - `add / sub / mul_cc / mul_cp / neg / apply_exact` 直接在 `(head, fill, tail)` 上执行 IEEE-754 float64 逐元素运算；`rot(step)` 按循环切片规则更新窗口并在跨中段时回退稠密；与原稠密 `MockBackend` 保持**逐位数值等价（`0.0` ULP 差）**，同时覆盖 **4 样本精确 Mock（`apply_exact`）** 与 **20 样本近似打包 Mock**。
2. **提升 `np.errstate` 作用域并去除逐算子冗余全槽有限性扫描**：
   - 在 `transformer_validation.execute()` 的单批 `lower(...)` 外层统一建立一次 `with np.errstate(over='raise', invalid='raise', divide='raise'):`；
   - 取消 `PackedMockBackend._apply` 内每次算术后的 `np.isfinite(out).all()` 全数组二次扫描，保留 `bind()`、`const()`、每次 `observer` 与最终 `outputs` 边界的有限值校验（由有限输入触发的溢出或 NaN/Inf 立即由 `errstate` 捕获并转为原 `BackendError`）。
3. **精确与近似模式安全共享的任务级只读状态（`MockSharedState`）**：
   - **共享内容**：① 绑定 `immutable_weight_key` 的只读线性权重对角阵、BSGS 预打包向量与 `gather` 掩码（升级 `kernels/slots.py` 的 `@scope`，在 `SearchBudget` 存活期内跨 `exact_check` 与 `final_quality` 全批次复用）；② `PackedMockBackend.const()` 跳过无意义的 `131 KiB` `blake2b` 内容散列，改为轻量单调 ID 并复用窗口常量对象；③ 同一划分同一样本索引的 `pack_inputs` 只读打包输入数组（校验 `writeable == False`），在 4 样本精确与 20 样本近似之间安全复用前 4 条。
   - **强制失效条件**：`immutable_weight_key`、槽数 `slots`、布局签名、`sample_indices` 或数组身份任一变化立即失效；**多项式系数与近似相关常量严禁跨候选复用**，仅权重线性/布局常量跨候选复用。
4. **快速切片循环移位与批大小自适应**：
   - 稠密回退路径用预分配数组与两段 C 连续切片赋值取代 `np.roll`；
   - 在窗口模式启用且估算批工作集 `< 256 MiB` 时，将 `PackedMockBackend` 批大小放宽至 `min(total, 20)`，将 20 样本合并为 1 次 lowering（原有分批顺序、域统计归并与错误语义完全不变）。

### 3.2 300 秒离线 `rules` 搜索重排

改动文件：`planners/fast_tuner.py`、`search_budget.py`（保持既有时钟属性与 `legacy` 兼容）。

- **保留三项终态核验**：4 样本精确 Mock 核对、全量内部留出 Tensor 质量与域界检验、原 20 条打包 Mock 核验全部保留，裁决规则不变。
- **离线 `rules` 编排细节**：
  1. 候选在筛选前按规范化源码 AST 去重，跳过与基线或已评动作等价的候选；
  2. 维持 `MAX_LOCAL = 12` 合法动作、`MAX_GLOBAL = 4` 快速筛选估价、`MAX_FINALISTS = 1` 完整 `program-plan`（硬上限 `45 s`）；先执行 `8` 样本 `Tensor` 粗筛过滤；
  3. **动态提前派发决赛**：前 `4` 个通过粗筛的候选估价完毕即刻进入决赛，不再空等到探索截断时刻；探索期上限保持 `model_exploration = 165 s`、硬预留核验 `verification_reserve_s = 80 s`（`≥ 60 s`）、`plan_end = min(model_end - verification_reserve_s, clock + 45)`；
  4. 任一步终态核验超时或未过立即原子保留已落盘基线；决赛准入继续要求严格优于基线延迟且 `boots <= baseline_boots`（本案守住 `≤ 10,305` Boot 及 `≤ 2,720,507,308 μs` 或更优已验延迟）。

### 3.3 P1 测试、产物与停机

- **新增单测**：`DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2a2_packed_mock.py`（至少 4 项）：
  1. 窗口表示与稠密回退在 `add / sub / mul_cc / mul_cp / neg / rot / apply_exact` 上相对原 `MockBackend` 逐位一致；
  2. BERT 样本（含正常样本、边界样本与注入溢出/NaN 样本）逐样本比对新 `PackedMockBackend` 与原 `MockBackend`：输出差 `≤ 1e-12`（窗口无重排目标 `0.0`）、全部 `rows` 域统计（`obs_min / obs_max / max_u / max_u_calibrated / max_u_analytic`）完全一致、异常样本抛出同一 `BackendError` 且 `diverged_indices` 一致；
  3. 精确与近似共享状态的命中计数，以及更换权重、槽数、样本或近似属性时的强制失效；
  4. 离线 `rules` 候选 AST 去重、提前派发决赛与超时回退基线。
- **产物**：`$PT_RESULTS/r14m2a2/p1-mock-benchmark.json`（3 组交替配对对比旧/新双 Mock P50/P95）与 `$PT_RESULTS/r14m2a2/p1-bert-rules/`。
- **通过与停机**：4 样本精确 Mock P50 `≤ 5.0 s`、20 样本打包 Mock P50 `≤ 20.0 s`，BERT 离线 `rules` 成功交付 `≤ 10,305` Boot 且三项终态全过、RSS `≤ 3.5 GiB`；若旧/新 Mock 存在任何输出或域统计偏差停 **`S1-MOCK-MISMATCH`**，若终态指标退化停 **`S1-BERT-QUALITY-DROP`**。

### 3.4 P1.1 修订：窗口 Mock 五项定向补强与自动放行 P2–P3

P1 首轮已实现与稠密 oracle 最大输出差为 `0.0`、域统计完全一致，并将 4 样本精确 Mock 从 `25.16 s` 降至 `9.90 s`、20 样本打包 Mock 从 `130.98 s` 降至 `53.22 s`，但仍未达到 `≤ 5.0 s / ≤ 20.0 s`。逐行核查实时代码定位到五处确定瓶颈，本小节限定以下五项定向修补。

**允许改动文件**：`backends/packed_mock.py`、`kernels/transformer.py`、`transformer_validation.py`、`search_budget.py`、`tests/test_r14m2a2_packed_mock.py`（其余文件在 P1.1 未通过前不动）。

1. **周期与倍增复制表示（`RepeatedSlotArray`），消除 `broadcast(..., 16384)` 与 `tall_linear` 稠密退化**：
   - 在 `backends/packed_mock.py` 新增 `RepeatedSlotArray(slots, tile, count, offset, fill)`（`P = tile.shape[1]` 整除 `slots`，`width = P * count <= slots`，表示 `[offset : offset+width]` 模 `slots` 存放 `count` 份 `tile`，其余槽为 `fill`）；
   - 当 `WindowedSlotArray(head=(B, H), fill, tail=0)`（`H` 为整除 `slots` 的 2 的幂且 `2*H <= slots`）执行 `x.rotate(-H)` 并与原值相加，或 `RepeatedSlotArray` 执行同 `tile`、同 `fill`、同 `count` 且相邻不重叠的 `r + r.rotate(-width)`（`2*width <= slots`）时，直接以 `(tile + fill, 2*count, fill + fill)` 倍增（严格保持 IEEE-754 `-0.0` 符号位）；一旦 `2*width == slots`，`P == 1` 直接规约为纯标量 `WindowedSlotArray(slots, _EMPTY_COL, tile + fill, _EMPTY_COL)`（令 `layernorm` 200 次 `rsqrt` 与 `softmax` 800 次 `deg0=63` `inv/step_inv` 全程运行在 `(B, 1)`），`P > 1` 保持全周期 `RepeatedSlotArray(slots, tile + fill, slots // P, 0, fill + fill)`；
   - 全周期 `RepeatedSlotArray.rotated(step)` 仅对 `(B, P)` 分片做循环移位；非全周期 `rotated(step)` 仅更新整型 `offset = (offset - step) % slots`（零拷贝）；
   - `RepeatedSlotArray` 与零填充 `WindowedSlotArray`（`zero_fill == True`）相乘时，仅按目标 `[0:H]` 与 `[slots-T:slots]` 平铺切片相乘，直接返回紧凑 `WindowedSlotArray`（令 `tall_linear` `f0/f1`、`gelu(deg=31)` 与下行 `linear(512→128)` 全程保持窗口态）；其余运算按通用回退处理，保持 `x.rotate(slots // 2)` 的既有稠密回退行为不变。
2. **稠密乘零填充窗口重压缩**：
   - 在 `WindowedPackedMockBackend._apply` 的 `mul_cc / mul_cp` 路径中，遇到一侧为稠密 `(B, slots)`、另一侧为 `zero_fill == True` 且 `H + T < slots // 2` 的 `WindowedSlotArray` 时，仅切片计算 `[0:H]` 与 `[slots-T:slots]` 乘积，中段填 `zeros((B, 1))`，直接返回 `WindowedSlotArray`（由 `bind/const` 与外层 `errstate` 保证所有已生成密文槽位有限，有限数乘 `0.0` 输出绝对差恒为 `0.0`）。
3. **打通精确模式窗口求值路径**：
   - 扩展 `WindowedPackedMockBackend.apply_exact(self, value, fn, *, prefix=None)` 调用 `kernels.approx.function`，支持 `exp / gelu / tanh / inv / rsqrt` 等全部目标函数：`prefix=None` 时直接映射 `WindowedSlotArray` 与 `RepeatedSlotArray` 的紧凑分片；`prefix=block.size` 时仅在 `[0:prefix]` 上求值并返回 `WindowedSlotArray(slots, head, zeros((B, 1)), _EMPTY_COL)`；
   - 在 `kernels/transformer.py` 的 `apply(..., exact=True)` 与 `activation(..., exact=True)` 中，仅当后端声明 `_windowed_exact = True` 时路由至 `b.apply_exact(value, a['fn'])` 与 `b.apply_exact(x, a['fn'], prefix=block.size)`，原 `MockBackend` 与 `PackedMockBackend` 零改动。
4. **补全 `MockSharedState` 核键、嵌套掩码注册与热路径减负**：
   - `MockSharedState.KEYS` 补全 `'transformer.plain'`、`'multi.diagonal'`、`'multi.mask'`、`'multi.bias'`；
   - `MockSharedState.kernel()` 递归遍历返回值（含 `transformer.gather` 返回的嵌套元组），将全部只读 `np.ndarray` 注册到 `stable_vectors`，并按实际嵌套数组总字节数计入 `mock_bytes`；
   - 在 `WindowedPackedMockBackend` 实例内增加 `self._const_by_id`（`id(vec) -> (vec, plain)`）与 `_operand` 标量直查路径（跳过 `[value]` 包装与 `np.asarray`），并将 `_ARITHMETIC` 提至模块级；在 `WindowedSlotArray` 增加 `__slots__`、缓存 `zero_fill`、共享只读 `_EMPTY_COL`、纯标量对纯标量快路径、空尾跳过及无闭包 `rotated()`。
5. **修正窗口模式合批估算与 `r14m2` 默认启用**：
   - 在 `transformer_validation.py:validate()` 中，窗口模式工作集估算改为按 `pack` 布局活跃宽度统计：`active_slots = sum(min(slots, max(2 * block.size, 512)) for ...)`，判断 `total * 8 * (4 * active_slots + 3 * slots) < 256 * 2**20`（BERT 20 样本约 `21.3 MiB < 256 MiB`，合并为单批 `[20]`），保留 `if grouped and diverged` 回退原分批逻辑不变；
   - 在 `search_budget.py` 中，将 `SearchBudget.__init__` 的 `windowed_mock` 默认参数改为 `None`（为 `None` 时自动取 `bool(packed_validation and schedule == 'r14m2')`；显式传入 `False` 或环境变量 `PT_AGENT_WINDOWED_MOCK=0` 时关闭，用于旧/新配对对照；`schedule == 'legacy'` 恒为 `False`）。

**P1.1 验证、产物与自动放行规则**：
- **单测扩充**：保持 `test_r14m2a2_packed_mock.py` 原 4 项断言不动，新增 3 项定向测试，覆盖：① `RepeatedSlotArray` 倍增规约至标量窗口、`tall_linear` 周期乘掩码与 `dense * zero_fill` 重压缩相对稠密 `MockBackend` 输出差为 `0.0`；② `WindowedPackedMockBackend.apply_exact`（含 `inv/rsqrt/exp/gelu` 及 `prefix`）相对原精确路径输出差为 `0.0`；③ `MockSharedState` 覆盖 `transformer.plain`、`multi.*` 与 `transformer.gather` 嵌套只读数组注册及字节记账，以及 BERT 维度 `total=20` 单批 `[20]` 合批与异常回退原分批；
- **复测与产物**：保留原 `p1-mock-benchmark.json` 与 `p1-bert-rules/` 不覆盖；在同机同工作负载（历史决赛候选 B、`r121`、`qwen48`、`r8-v11 / v8-6.24`、20 条内部留出）执行 3 组旧（`PT_AGENT_WINDOWED_MOCK=0`）与新（默认开启）交替配对，落盘 `$PT_RESULTS/r14m2a2/p1-1-mock-benchmark.json`，确认最大输出差 `== 0.0`（放行上限 `≤ 1e-12`）、域统计全等、`approximate_batch_sizes == [20]`、单进程峰值 RSS `≤ 3.5 GiB`；
- **放行与停机**：4 样本精确 Mock **P50 `≤ 5.0 s`** 且 20 样本打包 Mock **P50 `≤ 20.0 s`** 后，以显式 `r121` 执行一次 BERT 离线 `rules` 300 s 搜索（落盘 `$PT_RESULTS/r14m2a2/p1-1-bert-rules/`，验 `≤ 10,305` Boot、预计延迟 `≤ 2,720,507,308 μs`、20/20 一致、三项终态全过、RSS `≤ 3.5 GiB`），通过后**直接连续执行阶段 P2 与阶段 P3**；若任一数值或域统计偏差停 **`S1-MOCK-MISMATCH`**，若质量退化停 **`S1-BERT-QUALITY-DROP`**，若性能仍未达 `5.0 s / 20.0 s` 停 **`S1-1-PERF-MISS`** 并落盘诊断。

### 3.5 P1.1a 补丁：`mul_cp` 零填充掩码窗口裁剪前置与平铺快路径

P1.1 已将 4 样本精确 Mock 降至 `3.95 s`（达标 `≤ 5.0 s`）、20 样本打包 Mock 降至 `22.67 s`（仅超 `2.67 s`）并维持输出差 `0.0`。复盘实时 `packed_mock.py` 发现：`_apply_binary` 将 `WindowedSlotArray * WindowedSlotArray`（第 438 行）置于 `zero_fill` 裁剪（第 447 行）之前，导致 `scalar_sum` 末尾的 `result * plain(b, 1)` 沿用 `max(head, tail)` 保留宽头和非空尾（如 `layernorm` 的 `head=128, tail=127` 与 `softmax` 的 `head=40, tail=72`），进而使 200 次 `layernorm` 与 800 次 `softmax` 的 `broadcast(..., 16384)` 全部错过 `RepeatedSlotArray` 触发条件，后续约 `122,000` 次高阶多项式仍退化为稠密 `(20, 16384)` 运算并推高峰值 RSS 至 `2.54 GiB`。

**允许改动文件（仅 2 个文件）**：`backends/packed_mock.py`、`tests/test_r14m2a2_packed_mock.py`。

1. **`mul_cp` 零填充掩码裁剪前置**：
   - 在 `WindowedPackedMockBackend._apply_binary` 中，将 `kind == 'mul_cp'` 且 `isinstance(y, WindowedSlotArray)` 且 `y.zero_fill` 且 `y.head.shape[1] + y.tail.shape[1] < self.slots // 2` 的窗口裁剪分支移至 `WindowedSlotArray * WindowedSlotArray` 通用 `apply` 分支**之前**（`x` 为 `WindowedSlotArray` / `RepeatedSlotArray` 时直接调用 `x.view(0, head)` 与 `x.view(self.slots - tail, self.slots)`，`x` 为稠密数组时直接切片 `x[:, :head]` 与 `x[:, -tail:]`，返回 `WindowedSlotArray(self.slots, out_head, np.zeros((self.batch, 1)), out_tail)`）；
   - 保持 `mul_cc` 仍走既有路径，确保 `test_window_operators_and_dense_rotation_fallback_are_bit_exact` 的密文乘密文带符号零 `uint64` 逐位断言完全不受影响；
   - 同步打通 `scalar_sum` 产出的 `(head=1, tail=0)` 窗口进入 `broadcast(..., 16384)` 规约为纯标量窗口，并消除 `e * plain(b, 40)`、`y * linear.mask`、`value * norm_weight`、`broadcast(..., 64)` 等处的残留零尾。
2. **`RepeatedSlotArray.view` 整周期平铺快路径**：
   - 在 `RepeatedSlotArray.view(start, end)` 中，当 `self.width == self.slots` 且 `first == 0` 且 `size % period == 0` 时直接返回 `np.tile(self.tile, (1, size // period))`（覆盖 `tall_linear` `rotated[d] * mask` 等高频平铺切片，避免每次构造 `arange` 与花式索引）。

**P1.1a 验证、产物与自动放行规则**：
- **单测扩充**：在 `test_r14m2a2_packed_mock.py` 保留既有全部断言不变，新增 1 项定向测试，验证对带有非零 `tail` 和宽 `head` 的窗口密文执行 `scalar_sum`（`mul_cp` `plain(b, 1)`）后输出为 `head.shape[1] == 1` 且 `tail.size == 0` 的 `WindowedSlotArray`，紧接 `broadcast(b, ..., slots)` 后规约为 `head.size == 0` 且 `tail.size == 0` 的纯标量 `WindowedSlotArray`，且相对稠密 `MockBackend` 输出差为 `0.0`；
- **复测与产物**：保留既有 `p1-1-mock-benchmark.json` 不覆盖；同口径执行 3 组旧/新交替配对，落盘 `$PT_RESULTS/r14m2a2/p1-1a-mock-benchmark.json`，核对最大输出差 `== 0.0`、域统计全等、`approximate_batch_sizes == [20]`、4 样本精确 P50 `≤ 5.0 s`、20 样本打包 P50 `≤ 20.0 s`、单进程峰值 RSS `≤ 3.5 GiB`；
- **通过后连续执行**：显式锁定 `r121` 跑 1 次 BERT 离线 `rules` 300 s 搜索（落盘 `$PT_RESULTS/r14m2a2/p1-1a-bert-rules/`，验 `≤ 10,305` Boot、预计延迟 `≤ 2,720,507,308 μs`、20/20 一致、三项终态全过、RSS `≤ 3.5 GiB`），通过后**直接连续执行阶段 P2 与阶段 P3**；任一数值偏差停 **`S1-MOCK-MISMATCH`**，质量退化停 **`S1-BERT-QUALITY-DROP`**，性能仍未达标停 **`S1-1A-PERF-MISS`**。

---

## 四、阶段 P2：Lowering、放置缓存与独立回放降耗

### 4.1 紧凑常量池追踪与直接 `CostDag` 批量重放

改动文件：`regional_lowering.py`、`plan.py`、`backends/cost_dag.py`、`backends/count.py`。

1. **任务级只读常量池（`TaskConstantPool`）**：
   - 挂载于 `SearchBudget`（受 `1.5 GiB` 总池上限约束），由只读核函数缓存键直接映射到唯一整型 `const_id` 与全局 16 字节内容键 `plain_key`；消除对同一只读常量的重复 `blake2b` 散列与重复 `131 KiB` 向量拷贝。
2. **紧凑语句追踪（`CompactStatementTrace`）覆盖重算子**：
   - 将追踪中 `const` 事件载荷从 `131 KiB` 向量改为 `8` 字节整型 `const_id`，事件上限 `MAX_EVENTS` 由 `16,000` 提至 `250,000`，消除原 `MAX_VECTOR_BYTES = 24 MiB` 导致的重算子放弃，使 BERT 全部重算子（`linear`、`layernorm`、`softmax`、`gelu`）均纳入缓存，相邻候选命中率由 `12/31` 提升至 **`≥ 28/31`**（覆盖 `> 95%` 图节点）。
   - 仅当 `(op.id, op.kind, op.attrs, input_interface, weight_key)` 与 `CacheIdentity` 均匹配时命中复用；被修改语句正常重新 lower。
3. **直接 `CostDag` 批量重放与全局重建边界**：
   - 在 `CostDag` 新增 `replay_compact_trace(recorder, trace, input_nids, const_pool)`，命中语句时跳过 `RValue` Python 包装链，直接写入 `CostDag` 节点并同步维护 `recorder.calls` 与 `recorder.node_stage`。
   - **明确必须全局重建的部分（每候选强制全图重算）**：跨区值编号 CSE（`CostDag.numbering`，通过全局 `plain_key` 保持跨区常量等价）、全局可达性与 `last_use` 死代码裁剪（`CostDag.finalize()`）、`stage_cut` 切点转移与 Boot 消费边映射（`express()`）。
4. **两级轻量放置缓存键（消除 `+0.293 s` `candidate_overhead_s`）**：
   - `placement_cache` 查找前先以 `(profile, full_search, len(inner.kind), op_hist_tuple, program_ast_key)` 做 `< 0.5 ms` 一级预筛，仅命中一级键后才构造完整结构键；单次筛选未命中候选不执行无意义的 `deepcopy(placement)`。

### 4.2 快速筛选与独立回放分层及安全契约

1. **筛选期与决赛期严格分层**：
   - **筛选期（`≤ 4` 候选，`full_search = False`）**：使用 `estimate_depth_dag`（`record = False`、跳过 `express()` 与 `verify_program`），仅跑可验证的 `CostDag` + `depth_dp` 快速计价；
   - **基线与唯一决赛（`full_search = True`）**：必须运行完整 `program-plan`（`stage-cut+prune`）与**真实全量独立回放 `verify_program`**。
2. **加速真实全量独立回放 `verify_program`**：
   - `verify_program` 仍完整执行 `lower(program, weights, RefreshBackend(CountBackend, policy='plan', plan=plan))`；通过在 `CountBackend.const()` 中复用 `TaskConstantPool` 只读 `const_id`（跳过 `50,000+` 次 `blake2b` 散列）与任务级只读核函数打包向量缓存，保持逐调用独立核对全部调用序列、Boot 源值、消费边、层级转移与算子计数，同时大幅压缩回放耗时。
3. **可选不可变调用记录回放（`verify_from_call_tape`）的校验与回退合同**：
   - 若为中间诊断启用调用记录回放，验证端须独立核对：① 记录来源匹配当前 `(canonical_ast, immutable_weight_key, slots, profile)`；② 调用号 `0..calls-1` 连续；③ `plan['substitutions']` 与 `plan['outputs']` 每个 `(seq, pos, boot_node)` 在记录中存在且源节点一致；④ 每个 Boot 仅插入一次、消费边完全覆盖并在末次使用后释放；⑤ 独立驱动 `CountBackend` 逐调用核对 `input_level`、`mul_levels` 降层、`level >= boot_in_level`、`boot_out_level` 复位与 `dead` 隔离；⑥ `boots / inner_boots / ops_total / rot_steps / distinct_consts` 全等。
   - **强制回退原全量 `lower()` 回放**：基线准入、唯一决赛最终提交、`plan_package` 导出核对以及调用记录任一项不一致时，一律强制运行真实全量 `lower()` 回放。

### 4.3 P2 测试、产物与验收

- **新增单测**：`DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2a2_compact_trace.py`（至少 4 项）：
  1. `CompactStatementTrace` 批量重放与关闭缓存在跨区常量、CSE、`last_use`、Boot 节点、切点、代价、操作数与独立回放上逐项全等；
  2. `TaskConstantPool` 在权重可写、槽数变化、近似属性变化及超出池上限时正确失效或退化；
  3. `verify_from_call_tape` 正确拒绝篡改的调用号、Boot 源值、消费边或非法降层，并验证强制回退全量 `lower()` 回放的路由；
  4. 筛选期快筛与决赛期完整 `program-plan` + 全量回放的接口与计时字段分离。
- **产物**：`$PT_RESULTS/r14m2a2/p2-cache-benchmark.json`（3 组交替配对同候选 P50/P95）与 `$PT_RESULTS/r14m2a2/p2-bert-rules-final/`。
- **验收与停机**：
  - 缓存开关全部数值、Boot 节点、切点、常量数与独立回放逐项相等，相邻命中 `≥ 28/31`；
  - **快速相邻筛选（`depth-dp`，无回放）** P50 **`≤ 2.5 s`**（P95 `≤ 3.0 s`）；
  - **完整相邻计价（含 `stage-cut+prune` 与真实全量独立回放）** P50 **`≤ 7.5 s`**（P95 `≤ 8.5 s`，单列不含回放规划耗时 `≤ 4.5 s`）；
  - **独立全量回放 `independent_replay_s`** P50 **`≤ 2.8 s`**（P95 `≤ 3.5 s`）；
  - **BERT 离线 `rules` 端到端 TTFI** **`≤ 65.0 s`**，交付 `≤ 10,305` Boot、分类一致率 `100%`、峰值 RSS `≤ 3.5 GiB`；
  - 任何缓存等价差异立即停机 **`S2-CACHE-DIVERGENCE`**，任何回放计数或层级差异停机 **`S2-REPLAY-MISMATCH`**。

### 4.4 P2.1 补丁：扁平追踪去 GC、快筛直连与热路径精简

P2 首轮已验证缓存开关全部切点、Boot 源值、消费边、代价与独立回放完全等价（原口径命中 `30/31`、含矩阵乘 `34/35`），离线 `rules` 交付 `10,305` Boot 与 `20/20` 一致且 TTFI 降至 `80.52 s`，峰值 RSS `2.08 GiB`。复盘实测与代码定位到五处确定瓶颈（叠加第 2/3 组配对 `off` 对照发生 `1.7–2.0×` 机器负载漂移），本小节限定以下六项定向修补。

**允许改动文件**：`cost.py`、`regional_lowering.py`、`plan.py`、`backends/base.py`、`backends/dag.py`、`backends/cost_dag.py`、`backends/count.py`、`backends/refresh.py`、`tests/test_r14m2a2_compact_trace.py`。

1. **扁平基本类型数组存储 `CompactStatementTrace`（消除约 196 万个 Gen-2 GC 元组与 `+1.00 s` 额外暂停）**：
   - 将 `CompactStatementTrace.events` 由嵌套 Python 元组列表改为并行 C 数组：`op_codes: array('B')`（`const / stage / add / sub / mul / rot / neg`）、`left_kind: array('B')`、`left_val: array('I')`、`right_kind: array('B')`、`right_val: array('i')`，配合去重后的 `scalars: tuple[float, ...]`、`stages: tuple[str, ...]` 与 `constant_ids: array('Q')`；同步按实际字节计入 `trace.size`，消除缓存驻留期对 `normalization / dp / candidates / map` 造成的周期性 GC 扫描开销。
2. **打通 `program-plan` 筛选期直连 `estimate_depth_dag`**：
   - 在 `cost.py:estimate_normalized` 中，当 `placement_model == 'program-plan'` 且 `budget is not None and budget.schedule == 'r14m2' and not budget.full_search and not verify_plan` 时，直接调用 `estimate_depth_dag(...)`（跳过 `record=True` 录制 60 万条 `calls`、`express()` 与 `stage_plan.simulate()`），保持返回字典含 `placement_exact = False` 与 `refresh_plan = dict(variant='depth-dp', search_mode='depth-dp-only', timing=planning_timing, ...)`；基线与唯一决赛（`full_search = True` 或 `verify_plan = True`）仍走完整 `plan_program` + `verify_program`。
3. **缓存只读常量取反并精简 `CostDag` 建图与重放热路径**：
   - 在 `regional_lowering.py` 的 `_Constant` / `TaskConstantPool` 中惰性缓存 `neg_item`（每类不同常量全任务仅计算一次 `-vec` 与 `blake2b`，严格保持 `-0.0` 符号位一致），并在 `_Plain` 挂接 `_pool_item` 引用，使 `CostDag._apply('sub', x, _Plain)` 零拷贝复用取反常量，消除每轮约 `18,000` 次 `131 KiB` 向量取反与重复散列；
   - 在 `CostDag` 实例内缓存 `_scalar_plains`，在 `replay_compact_trace` 开头按 `const_id` 一次性解析本语句所需 `_Plain` 列表；
   - 将 `CostDag._apply` 中逐节点的 `operands / args` 生成器表达式改为直接一/二元分支，建图阶段省略随后在 `finalize()` 中全量重算的 `_depth / _total_depth / counts.record`；在 `replay_compact_trace(..., collect=True)` 中仅在 `sub` 时记录 `extra` 节点，非 `sub` 调用免去 `recorder._touched` 列表分配与生成器扫描。
4. **去除未命中时的 `deepcopy(placement)`**：
   - 在 `plan.py:_choose_placement` 写缓存时，改用对 `Placement` 集合/字典字段的浅拷贝构造只读快照（替代整对象 `deepcopy(placement)`），消减满图 `34,455` 条记录上的 `candidate_overhead_s`。
5. **精简 `CountBackend` 与 `RefreshBackend` 独立全量回放热路径**：
   - 为 `_Value`、`_Cipher`、`_Plain`、`DagExpr`、`CountExpr`、`RValue` 声明 `__slots__`（`_Plain` 包含 `_pool_item`），消除每次回放约 64 万个 Python `__dict__` 分配；
   - 将 `RefreshBackend._binary` 的运算符映射提至模块级常量 `_BINARY`，在 `policy in ('plan', 'record')` 路径去除逐调用 `[left, right]` 列表、列表推导、生成器表达式与无替换时的 `substitutions.get(seq, {}).items()` 空字典遍历（先做 `seq in subs` 快速判空）；
   - 在 `CountBackend` 实例内增加 `_const_by_id`（`id(vec) -> (vec, plain)`）与 `_operand` 标量直查表（跳过 `[value]` 包装、`struct.pack` 与重复 `WeakValueDictionary` 查找），并将 `TaskConstantPool.kernel` 内的模块导入移至顶层。
6. **清洁环境漂移门控（防误判机器负载抖动）**：
   - P2.1 配对基准显式设置 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`，每次子进程交替间增加 `5 s` 冷却间隔，并核对 `off` 对照 P50 相对 P0 洁净基线（`20.42 s` 完整相邻、`7.91 s` 独立回放）的偏差 `≤ 25%`（`off full_adjacent P50 ≤ 25.5 s` 且 `off replay P50 ≤ 9.9 s`）；若 `off` 自身越界，立即记为 **`S2-ENV-DRIFT`** 并停机，不将其归因于 P2.1 代码性能。

**P2.1 验证、产物与自动放行规则**：
- **单测扩充**：在 `test_r14m2a2_compact_trace.py` 保留原 4 项断言不动，新增 2 项定向测试：① 验证扁平数组 `CompactStatementTrace` 与缓存取反常量在 `sub(x, _Plain)`、跨区 CSE、`finalize()`、切点与独立回放上与关闭缓存逐项全等；② 验证 `program-plan` 在 `schedule='r14m2'` 且 `full_search=False, verify_plan=False` 时走 `estimate_depth_dag` 且不触发 `express()` / `verify_program`，而 `full_search=True` 仍执行完整 `stage-cut+prune` 与全量回放；
- **回归与基准产物**：跑通 `test_r14m2a2_compact_trace.py`、`test_search_*.py`、`test_r14m2_*.py`、`test_fast_*.py`、`test_r14a_*.py`、`test_r14c_*.py`；保留原 `p2-cache-benchmark.json` 与 `p2-bert-rules-final/` 不覆盖，新产出 `$PT_RESULTS/r14m2a2/p2-1-cache-benchmark.json` 与 `$PT_RESULTS/r14m2a2/p2-1-bert-rules-final/`；
- **放行与停机**：缓存等价全通、相邻命中 `≥ 28/31`、快速相邻筛选 P50 `≤ 2.5 s`（P95 `≤ 3.0 s`）、完整相邻计价 P50 `≤ 7.5 s`（P95 `≤ 8.5 s`，不含回放规划 `≤ 4.5 s`）、独立全量回放 P50 `≤ 2.8 s`（P95 `≤ 3.5 s`）、BERT 离线 `rules`（显式 `r121`）TTFI `≤ 65.0 s`、`≤ 10,305` Boot、`20/20` 一致且峰值 RSS `≤ 3.5 GiB`；**全部通过后立即连续执行阶段 P3**。若触发 `S2-CACHE-DIVERGENCE`、`S2-REPLAY-MISMATCH`、`S2-ENV-DRIFT` 或 `S2-1-PERF-MISS`，立即停机并汇报。

### 4.5 P2.1 收口放行修订：以端到端 BERT `rules` 实测为准并放行 P3

核查 `p2-1-cache-benchmark.json` 逐组明细可见两项确定事实：① 独立全量回放洁净运行已从 P0 的 `7.91 s` 降至 `2.05 s`（关闭缓存）与 `2.54 s`（开启缓存，`3.1–3.9×` 提速），快筛相邻计价从 `22.05 s` 降至 `4.74 s`（洁净 `lower_s` 为 `2.32 s`，已逼近纯 Python 循环遍历 `652,842` 条事件的解释器下界），三组缓存等价全通（`34/35`、原口径 `30/31` 命中），最高单进程 RSS 仅 `1.63 GiB`；② 本机在配对第 2/3 组存在 `2–4×` 瞬时负载抖动（如无缓存 `cold_start_s` 从 `0.99 s` 跳至 `3.75 s`，`candidates_s` 从 `1.48 s` 跳至 `5.22 s`）。继续在纯 Python 解释器循环上追逐微基准子项收益甚微，端到端 BERT 离线 `rules` TTFI 已预计落入 `~50–65 s`（相对历史 `206.19 s` 提速 `> 3×`，远在 300 秒预算内）。

据此修订 P2 放行规则（**零新增 P2 代码改动**，保留现有已过 69 项回归的 P2.1 代码与既有 `p2-1-cache-benchmark.json`）：
1. **补跑 P2.1 正式 BERT 离线 `rules` 300 秒验证**：在单线程环境变量（`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`）下，以显式 `r121`、`qwen48`、`r8-v11 / v8-6.24` 与 20 条原内部留出运行 1 次正式 BERT 离线 `rules` 搜索，落盘 `$PT_RESULTS/r14m2a2/p2-1-bert-rules-final/`；
2. **P2 最终放行条件**：
   - 必须全部满足：交付 `≤ 10,305` Boot、预计延迟 `≤ 2,720,507,308 μs`、三项终态核验全过（4 样本精确 Mock、全量 Tensor、20 样本打包 Mock）、分类一致 `20/20`、峰值 RSS `≤ 3.5 GiB`；任一不满足停机 **`S2-BERT-QUALITY-DROP`**；
   - **TTFI 判定**：`TTFI ≤ 65.0 s` 记 **`P2_PASS_ADMIT_P3`**；若因本机瞬时抖动落在 `(65.0, 75.0]` 秒区间且上述质量、Boot、延迟与 RSS 全部通过，记 **`P2_PASS_WITH_LOAD_NOTE_ADMIT_P3`** 同样放行进入 P3；若 `TTFI > 75.0 s` 停机 **`S2-TTFI-MISS`**；
3. **放行后直接连续执行阶段 P3**：严格按 §5 执行完整 Qwen2-0.5B 选择性归档恢复、纯元数据检查、43 条授权样本重建与一致性核查（缺失则记 `S3-QWEN-SAMPLE-SOURCE-GAP` 并照常推进 P3-A 纯结构组件实测）、`test_r14m2a2_qwen_recovery.py` 及 Qwen 回归测试、P3-A（`layer0` 与 `head` 各自独立子进程 `program-plan` + `StreamingCountBackend` 回放）以及满足四项准入条件时的 P3-B（全 25 组件离线 `rules` 搜索与三栏报告）。

---

## 五、阶段 P3：完整 Qwen2-0.5B 本地归档恢复与 `≤ 4.0 GiB` 组件搜索

### 5.1 精确归档恢复清单（从 `vm-archive/2026-11-20/pt_agent_results.tar.gz` 按成员选择性提取）

新增工具 `DSL/DSL_agent/scripts/pt_agent/experiments/qwen_archive_recover.py`，严禁全包解压，仅按成员提取至 `$PT_RESULTS/r14m2a2/qwen-restored/`：

1. **完整图与 559 权重（同源首选）**：
   - `pt_agent_results/qwen-normalization-rebased-20261115/work/import/model_info/{model_info.json, graph/graph.json, graph/weights.npz}`（`3,969,285,846` 字节）及 `result.json`、`work/import/worker_result.json`；
   - 交叉核对元数据（**不提取其重复 `weights.npz`**）：`pt_agent_results/r11-paper-qwen-import-20261115/{result.json, worker/worker_result.json, worker/model_info/model_info.json}`。
2. **原 Qwen2-0.5B Tokenizer 与配置（不提取 `model.safetensors`）**：
   - `pt_agent_results/preparation-20261115/models/Qwen2-0.5B/{config.json, tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, generation_config.json}`。
3. **符合 `split_program` 的原冻结全 24 层 + 词表头 PT-DSL**：
   - 首选：`pt_agent_results/qwen-retained13-component-program-plan-recovery-20261117/{session/sources/iteration-13.ptdsl, calibration.json, result.json}`；
   - 备选：`pt_agent_results/qwen-unit-width-newton7-count-corrected-20261115/{worker/diagnostic-program.ptdsl, result.json}`。
4. **原 23 条校准 + 20 条内部留出样本来源**：
   - 优先提取并核对预分割与索引工件：`pt_agent_results/qwen-retained13-component-program-plan-recovery-20261117/{guard-samples.jsonl, source/source_rows.json}` 与 `pt_agent_results/r10-paper-qwen-import-20261115/worker/text-input/source_rows.json`；
   - 先由 `model_info.json['split']` 锁定精确的 **43 条记录 ID（23 校准 + 20 留出）**；**仅允许通过已有预分割文件或可信记录索引选择性读取这 43 条**。严禁导出或扫描完整混合 `r10-paper-qwen-import-20261115/worker/text-input/samples.jsonl`、严禁修改划分、严禁从 `confirm`（20 条）或 `report`（160 条）补样。若缺少可选择读取全部 43 条的来源，立即记录缺项并停机 **`S3-QWEN-SAMPLE-SOURCE-GAP`**（已获授权的校准记录仍可供 P3-A 纯结构组件实测使用）。

### 5.2 元数据前置配套检查与样本一致性校验（不加载 3.70 GiB 权重）

1. **纯元数据检查（RSS `< 100 MiB`）**：
   - 核对 `config.json`、`model_info.json`、`graph.json` 与 `zipfile.ZipFile('weights.npz').infolist()` 及 `.npy` 文件头：559 个 `.npy` 成员全部为 `ZIP_STORED` 未压缩格式（满足零拷贝只读 `mmap`）、输入为 `inputs_embeds[1,32,896]`／`attention_mask[1,32]`／`sel[1,32]`、输出为 `[1,1,151936]`、共享嵌入 `original.model.embed_tokens.weight` 为 `(151936, 896)` 且与 `lm_head` 绑定、`split` 为 `23 / 20 / 20 / 160`；
   - 用 `.npy` 头提取的形状字典直接调用 `qwen_layered_structure.split_program(parse(program_text), weight_shapes)`，核对 `slots = 16384`、`refresh = "agent"`、`placement = "program-plan"`、`l_max = 5`、`boot_out_level = 5`、3 个输入 `pack`、24 个连续 `qwen_layer` 与 3 算子词表头 `['rmsnorm', 'select', 'linear']`；失败停 **`S3-QWEN-ASSET-MISMATCH`**。
2. **样本重建与一致性核查（43 条齐备时执行）**：
   - 使用原 tokenizer 与冻结规则写出 `calibration.json`、`samples/calibration.npz`、`samples/heldout.npz` 与 `sample-provenance.json`；
   - 核对样本 ID 与 `model_info.json['split']` 精确一致且与 `confirm / report` 零交集；核对 `L = 32`、截断条数（历史 R11 为 `2` 条）、右填充 `attention_mask`、`sel` 末有效位独热、共享嵌入查找误差 `≤ 1e-12`，并用逐层只读 `mmap` 前向核对留出参考（`[1, 1, 151936]`）有限且与探针一致（`≤ 1e-12 + 1e-12 * abs(ref)`）。

### 5.3 `≤ 4.0 GiB` RSS 按组件只读映射与分级准入

改动文件：`models/mapped_info.py`、`experiments/qwen_component_cost.py`。

1. **按组件零拷贝只读 `mmap` 加载器**：在 `mapped_info.py` 新增 `load_component_mapped_weights(model_info_dir, segment)`，仅按 `referenced_weights(segment.program)` 映射当前单个组件所需权重（单个 Transformer 层约 `112 MiB`，`head` 约 `1.02 GiB`），组件完成后立即关闭 `mmap` 句柄并执行 `gc.collect()`；结合 `StreamingCountBackend` 与单核后流式释放 `_constant_objects`（仅留 16 字节内容键，彻底消除 `8.375 GiB` 常量强持有）。
2. **P3-A（代表层 `layer0` + 词表头 `head` 实测，必做）**：
   - 各自独立在子进程中执行 1 次完整 `program-plan` + `StreamingCountBackend` 独立回放，实测记录峰值 RSS、规划与回放耗时、内部 Boot 数、显式边界 Boot 数与 `output_levels == [5] * boundary_boots`。
   - 若任一组件峰值 RSS 超过 `4.0 GiB`，触发 **`S3-QWEN-RSS-LIMIT`** 停机并输出精确资源快照。
3. **P3-B（真实全 25 组件增量搜索，条件准入）**：
   - **同时满足四项方可准入**：① `layer0` 峰值 RSS `≤ 3.2 GiB`；② `head` 峰值 RSS `≤ 3.5 GiB`；③ `layer0` 单组件规划加回放 `≤ 45 s`；④ 43 条样本齐全并通过一致性核查；
   - 满足后启用 `ComponentSummaryCache` 在 300 秒内执行离线 `rules` 组件增量搜索（改动 1–2 层），结果严格分三栏落盘：**`component_proxy`**、**`verified_mutated_component_replay`**、**`full_25_component_boundary_verification`**；
   - 若任一准入条件未满足（如缺可选择读取的 20 条留出或单层耗时超 `45 s`），触发 **`S3-QWEN-COMPONENT-ONLY`**，仅正式交付 P3-A 组件级实测证据，不宣称完成全 25 组件搜索。

### 5.4 P3 定向单测

新增 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2a2_qwen_recovery.py`（至少 3 项，纯轻量夹具，无 3.7 GiB 硬依赖）：
1. 验证 `ZIP_STORED` 按组件选择性 `mmap` 加载器仅映射 `referenced_weights`、关闭后释放引用，并拒绝压缩 ZIP 或缺失成员；
2. 验证 43 条样本选择性恢复严格拒绝对 `confirm / report` ID 的访问、拒绝扫描未索引混合文件，并校验 `attention_mask` 与 `sel` 末有效位独热不变式；
3. 验证 Qwen 三栏报告（`component_proxy`、`verified_mutated_component_replay`、`full_25_component_boundary_verification`）及 `S3-QWEN-COMPONENT-ONLY` 收口格式。

---

## 六、量化预期汇总与执行命令

| 指标（同机 BERT E5d 第四轮，3 组交替配对） | R14-M2a 实测基线 | 本轮预期区间 | 本轮验收目标 | 依据与待实测假设 |
|---|---|---|---|---|
| 冷启动 `cold_start_s` | `1.03 s` | `0.8 – 1.1 s` | `≤ 1.2 s` | 固定加载开销；假设只读绑定无回退 |
| 快速相邻筛选（`depth-dp`，无回放） | 旧相邻规划 `12.93 s` | `1.6 – 2.4 s` | **P50 `≤ 2.5 s`** / P95 `≤ 3.0 s` | `≥ 28/31` 紧凑重放 + `norm` + `dp`；待验证重算子均 `≤ 250k` 事件 |
| 完整相邻计价（含 `stage-cut+prune` + 全量回放） | `21.05 s` | `5.2 – 7.2 s` | **P50 `≤ 7.5 s`** / P95 `≤ 8.5 s` | 全局 `norm+dp+stage_cut+map` 下界约 `2.66 s` + 重放 `~1.1 s` + 独立回放 `~2.2 s` |
| 独立全量回放 `independent_replay_s` | `7.93 s` | `1.8 – 2.8 s` | **P50 `≤ 2.8 s`** / P95 `≤ 3.5 s` | 常量池去 `blake2b` + 只读核函数打包缓存；待 P0 剖析核实占比 |
| 4 样本精确 Mock | `20.73 s` | `2.0 – 4.5 s` | **P50 `≤ 5.0 s`** | 精确常值窗口缩减 `8–16×` 带宽 + 去逐算子扫描；待测 BSGS 稠密回退率 |
| 20 样本终态打包 Mock | `103.26 s` | `8.0 – 18.0 s` | **P50 `≤ 20.0 s`** | 同上 + 共享 `exact_check` 常量 + 窗口合批 `20` |
| BERT 离线 `rules` TTFI | `206.19 s` | `38 – 60 s` | **`≤ 65.0 s`**（且 `≤ 10,305` Boot） | 基线 `~8 s` + 4 快筛 `~9 s` + 精确 Mock `~3.5 s` + 决赛规划回放 `~6.5 s` + 20 样本 Mock `~15 s` |
| Qwen `layer0` / `head` 峰值 RSS | 全导入 `8.06 GiB` / Count 推导 `12.07 GiB` | `layer0`: `1.4–2.2 GiB`；`head`: `2.2–3.2 GiB` | **`layer0 ≤ 3.2 GiB`**、**`head ≤ 3.5 GiB`**（硬红线 `4.0 GiB`） | 单层权重 `112 MiB`、`head` `1.02 GiB` 只读 `mmap` + 流式常量释放；待测 macOS `ru_maxrss` 页缓存计账 |

```bash
# 1. P0 基线剖析（3 组交替配对）
#    输出 $PT_RESULTS/r14m2a2/p0-profile.json

# 2. P1 实现与回归 + BERT 双 Mock 对比与 rules 300s 实测
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2a2_packed_mock.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_fast_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2_*.py'

# 3. P2 实现与回归 + 缓存 3 组配对对比与 BERT rules 最终 300s 实测
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2a2_compact_trace.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_search_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14c_*.py'

# 4. P3 完整 Qwen2-0.5B 选择性恢复、元数据检查、单测与 P3-A /（条件）P3-B 实测
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2a2_qwen_recovery.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_qwen_layered_structure.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_qwen_mapped_reference.py'

# 5. 登记仓库外 $PT_RESULTS/registry.jsonl，原地更新 DSL/DSL_agent/docs/pt_agent/STATUS.md，执行 git diff --check
```

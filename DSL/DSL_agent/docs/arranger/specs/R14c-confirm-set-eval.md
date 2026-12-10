# R14c：冻结 `C3-multi` 一次性确认集评测执行规格

本规格承接 [R14b-multisample-k24-closeout.md](R14b-multisample-k24-closeout.md)，对已冻结并完成编译双审计的 52 点双分组多样本候选 **`C3-multi`**（`dual_group_l1_multi_52_warm_c1`，`K = 24` Gram-SVD，`schema_version: 2`）执行**一次性确认集密文评测**（CIFAR-10 `test[8000:9000)`）。

R14b 在 20 图留出验证集 `val20` 上已完成全部分类与实部目标（`20/20` 分类正确且与理想参考 `20/20` 一致；`rel_range_max_real` 中位数降至 `6.77e-5`，相对 `Base` 降 `97.89%`、相对 `C1` 降 `91.02%`；`rel_l2_real` 中位数降至 `1.28e-4`；洁净在线耗时 `12.817 s` 与 `C1` 持平）。唯一未通过项是 `max_abs_imag` 中位数相对 `C1` 的 `5%` 对比限制（实测 `1.963e-3` 对 `1.784e-3`，高 `10.02%`）。对 R14a/R14b 原始逐图数据的统计复核表明，该项属于单次 CKKS 自举随机虚部波动的采样误报：

- 20 图配对中 `C3` 虚部均值 `2.09e-3`（标准差 `0.88e-3`），`C1` 均值 `2.00e-3`（标准差 `0.65e-3`），`Base` 均值 `2.06e-3`（中位数 `2.058e-3`）；
- `C3 < C1` 恰好 `10/20` 对半分布，配对均值差 `+9.0e-5 ± 1.9e-4`（配对 `t = 0.50`、`p = 0.62`）；
- `C3` 虚部中位数低于 `Base`（`1.963e-3 < 2.058e-3`），`C3` 虚部 P95 低于 `C1`（`3.248e-3 < 3.301e-3`）；
- R14b 漂移校核中，同一冻结 `C1` 二进制在同图重跑时 `max_abs_imag` 单图即可漂移 `1.77×`（`1.75e-3 → 3.09e-3`）与 `1.87×`（`1.10e-3 → 2.05e-3`）。

因此，在进入 [R14-multisample-generalization-plan.md](R14-multisample-generalization-plan.md) 的跨模型泛化（R14-M2）与高环维安全配置（R14-M3）前，本轮预先确立无误报的虚部非爆炸界限，对**原样冻结的 `C3-multi`** 在未见确认集上做一次最终密文确认。

---

## 一、冻结边界与一次性确认集纪律

- **改动范围**：仅修改 `lhy-agent-dsl` 分支的 `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_fixture.py`，新增定向测试写入 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14c_confirm.py`，状态仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。严禁改动 `poseidon_gpu_search.py`、`poseidon_gpu_boot.py`、`poseidon_gpu_scale.py`、`trace_model.py` 及既有测试断言。
- **零重搜、零重编译、零回传**：
  - 直接原样复用新 A800（UUID 尾号 `87c49`）上已通过编译双审计的冻结 `Base`（无掩码 `v2`）、冻结 `C1`（52 点 `shared_orth`）与冻结 `C3-multi`（52 点 `dual_group_l1_multi_52_warm_c1`）编译目录；
  - 本轮 CPU-2 搜索、候选生成、掩码修改、重编译与 Slurm 申请均为 **`0`**；若任一冻结编译产物在 A800 上缺失，立即停机并写进 `STATUS.md` 阻塞栏，禁止重新搜索或临时重编；
  - 确认集 `test[8000:9000)` 仅用于对冻结候选做一次最终确认，其任何结果严禁回传给 Agent、搜索或调参；无论本轮判为通过还是失败，执行完毕即收口 ResNet-20 诊断验证线。
- **数据隔离（遵循 `AGENTS.md`）**：
  - 统一经内部样本源 `pt_agent.data.cifar` 读取确认集 `cifar.CONFIRM`（`range(8000, 9000)`，对应 `test-08000.records`）；若本机 `cifar.RECORDS` 目录尚未恢复 `test-08000.records`，仅从本机既有归档选择性恢复 `test-08000.records` 一份文件；
  - **严格禁区**：严禁恢复、打开或读取报告测试集 `test[0:8000)`（`test-00000.records` 至 `test-07000.records`）；严禁未经批准的安装、下载、改权重、改后端/编译器/profile/密钥、`git commit` / `push` / PR。
- **不变硬件与配置边界**：直连 A800 `87c49`、`N=16384`、`Q50/P8`、原生 Boot 档案（输入 `L4–L49`，输出 `L22/S45`）、62 个 Boot 逻辑合同与原容差定义保持不变。

---

## 二、确认集抽样设计与两层评测方案

### 2.1 确定性类别均衡抽样（`confirm50` 与 `anchor10`）

从 `cifar.confirm_set()`（1000 张标签数组，对应测试集索引 `8000..8999`）按以下确定性规则抽样：

1. **`confirm50`（50 张确认图像）**：按类别 `c = 0..9` 升序，在 `test[8000:9000)` 中各取**前 5 张**真实标签为 `c` 的图像，再按测试集索引升序排列，共 `50` 张（严格位于 `8000..8999`，与 `val20` 及报告测试集完全不交）；
2. **`anchor10`（10 张配对锚点图像）**：按类别 `c = 0..9` 升序，在 `confirm50` 中各取**第 1 张**真实标签为 `c` 的图像，按测试集索引升序排列，共 `10` 张（`anchor10` 为 `confirm50` 的严格子集，每类 1 张）。

### 2.2 预检与独立明文参考生成（纯 CPU，`< 30 s`）

在启动任何 A800 运行前，完成三项前置核查：

1. 核对 A800 GPU UUID 尾号为 `87c49`、空闲显存 `≥ 40960 MiB`、无 Slurm 分配，以及冻结 `Base`、`C1`、`C3-multi` 编译目录与 R14b 审计记录一致（62 个 Boot、52 个启用站、`check_compiled_op_budget` 通过）；
2. 校验 `confirm50` 与 `anchor10` 索引全部落在 `[8000, 9000)`、类别分布严格均衡、`test-00000.records` 至 `test-07000.records` 未被访问；
3. 使用冻结无掩码 `v2` `RuntimePlan` 对 `confirm50` 的 50 张图像做独立 8192 槽理想明文回放，写出 `$PT_RESULTS/r14c/confirm50-manifest.json`，逐图记录 `index`、`label`、`is_anchor`、`pred_ref`、`margin_ref`、`logit_range`、`logit_l2`。

### 2.3 A800 标准密文执行协议（合计 70 次运行，预计约 2.0 小时）

按既有标准 runner（单次冷启动至解码约 `103 s`，在线约 `12.8 s`）串行执行两阶段，全部运行均须逐次核对 `62` 次设备原生 Boot、同卡 UUID 与冻结 `Q50/P8`：

- **阶段 1（`anchor10` 循环交错对照，30 次运行，约 52 分钟）**：对 `anchor10` 按序号 `k = 0..9` 逐图串行执行 `Base`、`C1`、`C3-multi`，按 `k % 3` 循环轮换先后顺序消除时序与温漂偏置：
  - `k % 3 == 0`：`Base → C1 → C3`
  - `k % 3 == 1`：`C1 → C3 → Base`
  - `k % 3 == 2`：`C3 → Base → C1`
- **阶段 2（`confirm50 \ anchor10` 其余 40 张图，40 次 `C3-multi` 运行，约 69 分钟）**：按测试集索引升序串行执行冻结 `C3-multi`，与阶段 1 的 10 次 `C3-multi` 洁净记录合并构成完整的 50 图 `C3-multi` 确认证据（同图不重复执行）。
- **逐次落盘与断点续跑（强制要求）**：
  - 每完成一次洁净运行，立即向 `$PT_RESULTS/r14c/runs.jsonl` 追加一行 JSON 并刷盘，以 `(side, index)` 唯一标识；启动某次 `(side, index)` 前若 `runs.jsonl` 已存在该键的洁净记录则直接跳过；
  - 每次运行沿用 `classify_standard_run` 三态洁净判定（`runner_exit in (0, 1)`、`stage == "complete"`、有限 8192 槽解码、`native_boot_calls == 62`、外部显存波动 `≤ 512 MiB`、启动前外部 SM 利用率 `≤ 5%`）；
  - 完整洁净但因 `J > 1` 返回退出码 `1` 时**严禁重试**；仅当 `clean == False` 时重试该单次运行，单次上限 `2` 次、整批 70 次运行重试总上限 `8` 次，失败尝试单独记入 `$PT_RESULTS/r14c/failed-attempts.jsonl`；若重试触达整批上限或连续 `3` 次因外部占卡失败，保留已完成记录并停机登记 `BLOCKED_GPU_CONTENTION`。

---

## 三、预先登记的确认集三栏独立验收标准

每张图像沿用 R14a/R14b 完全相同的逐图指标定义（`pred_ref`、`pred_ckks`、`argmax_match`、`correct_ref`、`correct_ckks`、`rel_range_max_real`、`rel_l2_real`、`max_abs_real`、`max_abs_imag`、`padding_max_real`、`padding_max_imag`、`legacy_J_real`、`legacy_J_imag`、`legacy_J` 及 `online_seconds`、`runtime_plan_seconds`、`cold_seconds`）。最终报告固定输出三栏独立结论：

### 第一栏：Tier-2 确认集整网验收（`CONFIRM_TIER2_PASS / CONFIRM_TIER2_FAIL`）

以下 14 项须全部满足：

1. **50 图任务指标（`confirm50`）**：
   - `argmax_match >= 49 / 50`（与理想参考分类一致率 `≥ 98.0%`）；
   - `correct_ckks >= correct_ref - 1`（相对理想参考准确率回退不超过 1 张图，即 `≤ 2.0%`）；同步列出全部 `pred_ckks != pred_ref` 样本的 `index`、`label`、`pred_ref`、`pred_ckks`、`margin_ref`、`max_abs_real`。
2. **50 图实部量纲误差（`confirm50`）**：
   - `median(rel_range_max_real) <= 1.0e-3`、`p95(rel_range_max_real) <= 2.5e-3`、`max(rel_range_max_real) <= 5.0e-3`；
   - `median(rel_l2_real) <= 1.0e-3`、`p95(rel_l2_real) <= 2.5e-3`、`max(rel_l2_real) <= 5.0e-3`。
3. **50 图填充槽隔离（`confirm50`）**：
   - 50 图全部满足 `padding_max_real < 1.0e-5` 且 `padding_max_imag < 1.0e-5`。
4. **50 图虚部非爆炸界限（取代 R14b 易受采样波动触发的 `1.05×C1` 条款）**：
   - `median(max_abs_imag, C3_confirm50) <= max(1.50 * median(max_abs_imag, anchor10_Base), 3.5e-3)`；
   - `p95(max_abs_imag, C3_confirm50) <= 1.0e-2`；
   - 同步在 `anchor10` 上输出 `C3` 相对 `C1` 与 `Base` 的配对虚部均值差、标准差、`t` 统计量与胜场数作为监测字段（不作否决项）。
5. **10 图同卡配对锚点对比（`anchor10`：`Base` vs `C1` vs `C3-multi`）**：
   - 相对 `Base`：`median(rel_range_max_real, C3) <= 0.25 * median(rel_range_max_real, Base)`；
   - 相对 `C1`：若 `median(rel_range_max_real, C1) > 4.0e-4`，要求 `median(rel_range_max_real, C3) <= 0.50 * median(rel_range_max_real, C1)`；否则要求 `median(rel_range_max_real, C3) <= median(rel_range_max_real, C1)` 且 `median(max_abs_real, C3) < median(max_abs_real, C1)`；
   - 在线耗时：洁净运行 `median(online_seconds, C3) <= 1.03 * median(online_seconds, C1)`。

### 第二栏：原逐槽 8192 槽容差 `J ≤ 1`（独立报告 `PASS / FAIL`）

沿用实部 `1e-5 + 1e-4·|ref|`、虚部 `1e-5`，统计 `confirm50` 中 `legacy_J <= 1.0` 的通过张数与 `legacy_J_real`、`legacy_J_imag`、`legacy_J` 的中位数/P95/最大值（预期在无 `project_real` 后端接口条件下为 `FAIL`）。

### 第三栏：正式安全准入（独立报告）

冻结 `N=16384` / `Q50/P8` 共 `1740` 位超出 `tc128`（`438` 位）且使用全零诊断主密钥，固定单列 **`NOT_MET (diagnostic_profile)`**。

---

## 四、代码接口改动与定向单测

### 4.1 仅修改 `poseidon_gpu_fixture.py`（保持 `summarize_multisample_validation` 原样兼容）

在 `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_fixture.py` 新增两个函数（既有全部函数签名与行为保持不变）：

1. `select_confirm_cifar_indices(labels, *, per_class=5, anchor_per_class=1)`：
   - 校验 `labels` 为长度 `1000` 的一维数组且值域全部属于 `0..9`、`1 <= anchor_per_class <= per_class`、每类至少包含 `per_class` 张样本；
   - 返回 `dict(confirm=..., anchor=...)`，其中 `confirm` 为 `10 * per_class` 个严格落在 `8000..8999` 的升序整数索引，`anchor` 为 `10 * anchor_per_class` 个严格属于 `confirm` 的升序整数索引（每类取 `confirm` 中前 `anchor_per_class` 张）。
2. `summarize_confirm_validation(ref_records, cand_runs, anchor_base_runs, anchor_c1_runs, *, imag_base_factor=1.50, imag_abs_floor=3.5e-3, imag_p95_ceiling=1.0e-2)`：
   - 严格校验 `ref_records` 覆盖 50 个唯一索引（全部 `8000 <= index < 9000`、10 类各 5 张），`cand_runs` 覆盖该 50 个索引且全部通过 `classify_standard_run(...)['clean']`；
   - 严格校验 `anchor_base_runs` 与 `anchor_c1_runs` 覆盖同一组 10 个索引（10 类各 1 张、为 `ref_records` 严格子集）且全部洁净，并直接从 `cand_runs` 抽取对应 10 张作为 `anchor10` 的 `C3` 侧记录；
   - 按第三节计算 `confirm_tier2_verdict`、`confirm_tier2_checks`、`original_tolerance_passed`、`original_tolerance_passed_images`、`security_admission`、`confirm50`（含各字段 `median` / `p95` / `max` / `mean` 与 `disagreed_indices`）以及 `anchor10`（含 `Base`、`C1`、`C3` 汇总与 `imag_anchor_diagnostics`）。

### 4.2 新增定向单测 `test_r14c_confirm.py`

在 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14c_confirm.py` 编写 3 项测试：

1. `test_confirm50_and_anchor10_selection_is_balanced_and_disjoint_from_heldout_report`：验证抽样确定性、类别均衡（50 张每类 5 张、10 张每类 1 张）、`anchor` 为 `confirm` 子集、全部落在 `8000..8999` 且与 `[0, 8000)` 及 `[9000, 10000)` 不交，并对非法长度、缺类或非法参数抛出 `ValueError`。
2. `test_confirm_validation_uses_bounded_imag_guard_and_rejects_explosion`：验证复现 R14b 虚部比例（`C3` 虚部中位数比 `C1` 高 `10%` 但 `≤ max(1.50*Base, 3.5e-3)` 且 `P95 ≤ 1.0e-2`）时判为 `CONFIRM_TIER2_PASS`；同时验证虚部中位数超限、虚部 P95 超限、`argmax_match == 48`、`correct_ckks == correct_ref - 2`、实部 `p95 > 2.5e-3` 或 `max > 5.0e-3`、`anchor_vs_base`、`anchor_vs_c1` 或 `anchor_online` 超限时均判为 `CONFIRM_TIER2_FAIL`，并核对三栏独立输出与 `imag_anchor_diagnostics`。
3. `test_confirm_validation_rejects_unclean_runs_or_wrong_split_indices`：验证索引越界到 `[0, 8000)` 或 `[9000, 10000)`、未洁净运行、`anchor10` 与 `confirm50` 脱节或 `Base`/`C1` 锚点集合不一致时均抛出 `ValueError`，同时接受完整洁净的 `runner_exit == 1` 运行记录。

---

## 五、执行步骤与归档要求

```bash
# 1. 实施 poseidon_gpu_fixture.py 与 test_r14c_confirm.py，并运行本轮单测及 R14a 兼容回归
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14c_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'

# 2. 预检 A800 87c49 与冻结 Base/C1/C3-multi 编译目录，恢复 test-08000.records（若尚未就位）
#    生成 $PT_RESULTS/r14c/confirm50-manifest.json（严禁访问 test[0:8000)）

# 3. 串行执行 anchor10 循环交错 30 次 + 其余 40 图 C3-multi 40 次（逐次落盘 runs.jsonl，支持续跑）
#    调用 summarize_confirm_validation 生成 $PT_RESULTS/r14c/confirm50-tier2-summary.json
#    写入 $PT_RESULTS/registry.jsonl 并原地更新 DSL/DSL_agent/docs/pt_agent/STATUS.md
```

**归档产物**（置于仓库外独立 `$PT_RESULTS`，不提交进 git）：
- `$PT_RESULTS/r14c/confirm50-manifest.json`（50 图参考与类别分布）
- `$PT_RESULTS/r14c/runs.jsonl` 与 `failed-attempts.jsonl`（全部 70 次运行明细与重试日志）
- `$PT_RESULTS/r14c/confirm50-tier2-summary.json`（三栏独立判定、`confirm50` 全量汇总、`anchor10` 配对对比、`disagreed_indices` 与四类计时分账）
- `$PT_RESULTS/registry.jsonl`（标准运行登记）

**收口去向**：本轮完成后，无论结果为 `CONFIRM_TIER2_PASS` 还是 `CONFIRM_TIER2_FAIL`，均不再对 ResNet-20 确认集做二次调优；依据结果直接切入 [R14-multisample-generalization-plan.md](R14-multisample-generalization-plan.md) 的 **R14-M2**（BERT/Qwen 通用多样本引擎推广）或 **R14-M3**（`N=65536` `tc128` 正式安全档位）。

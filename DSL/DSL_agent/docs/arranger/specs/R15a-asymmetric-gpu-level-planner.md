# R15a 规格：通用 GPU 非对称层深规划（`mul_cp=1` / `mul_cc=3`）与三模型本机验证

## 1. 目标与背景

当前 `poseidon_gpu8192`（`N=16384`、`slots=8192`、`Q50/P8`、原生 Boot `L4–L49 → L22/S45`）的规划配置在 `cost.py` 中把全部乘法统一按最坏密文乘代价 `mul_levels = 3` 计费，而真实 GPU 发射器 `poseidon_gpu_scale.py` 对明文乘 `mul_cp` 只消耗 **1 个 Q**、对密文乘 `mul_cc` 消耗 **3 个 Q**，仅在 `L22/S45`（刚 Boot 输出）与 `L22/S40`（未乘过的外部输入）直接相加对齐时额外消耗 **1 个 Q**。

统一按 3 Q 记账在所有模型上都引发了大量提前自举：
- **ResNet-20**：62 个 Boot 的实际发射入口全在 `L12–L18`，每个 Boot 浪费 8–14 个 Q；
- **BERT Layer 0**：3,080 个 Boot 中有 1,240 个（40.3%）入口在 `L12–L20`，其中 960 个在 `L17–L20`；
- **Qwen `head` / `layer0`**：大量 BSGS 线性投影与 4864 宽 FFN 均为 `mul_cp`，同样被 3 倍高估层深消耗。

本规格在**不修改底层库、不修改发射器算术语义、不改动任何冻结权重与近似系数、不触动 `qwen48` CPU 行为**的前提下，完成通用非对称层深规划器升级（`mul_cp_levels = 1`、`mul_levels = 3`、`boot_align_drop = 1`），证明并实测 `planner_level == emitter_level >= 4` 逐站精确成立，并在本机 Mac（单进程峰值 RSS `≤ 4.0 GiB`）上完成 **ResNet-20、BERT Layer 0、Qwen `head` 与 `layer0`** 的升级前后对照验证。

---

## 2. 硬边界与允许改动范围

- **允许改动既有文件（仅 8 个）**：
  1. `DSL/DSL_agent/scripts/pt_agent/cost.py`
  2. `DSL/DSL_agent/scripts/pt_agent/plan.py`
  3. `DSL/DSL_agent/scripts/pt_agent/placement.py`
  4. `DSL/DSL_agent/scripts/pt_agent/stage_plan.py`
  5. `DSL/DSL_agent/scripts/pt_agent/backends/refresh.py`
  6. `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/runtime.py`
  7. `DSL/DSL_agent/scripts/pt_agent/export/gpu_preflight.py`
  8. `DSL/DSL_agent/scripts/pt_agent/tests/test_poseidon_gpu_repack.py`（仅允许机械同步第 188–189 行 `refresh_plan.json['levels']` 新增键的期望字典，其余断言原样保留）
- **允许新增文件（仅 2 个）**：
  9. `DSL/DSL_agent/scripts/pt_agent/experiments/r15a_gpu_replan_eval.py`
  10. `DSL/DSL_agent/scripts/pt_agent/tests/test_r15a_asymmetric_gpu_levels.py`
- **文档**：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md` 并在仓库外 `$PT_RESULTS/registry.jsonl` 登记。
- **严禁改动**：`poseidon_gpu_scale.py`、`poseidon_gpu_boot.py`、`poseidon_gpu_fixture.py`、`generic_gpu_mask.py`、Poseidon / CKKS Runtime / DaCapo 源码、冻结权重、冻结近似系数、数学与 CKKS 容差、既有 `r14c` / `r14m2b` 归档目录。
- **零外部动作**：本轮纯 Mac 本机规划与发射验证，A800、Slurm、SSH、DeepSeek API、工具链重编译、新权重下载、`confirm/report` 样本读取、Qwen 混合样本扫描、`git commit / push / PR` 均为 **0**。

---

## 3. 核心算法与接口变更

### 3.1 静态 `input_only` 与精确对齐层降定理

在 `poseidon_gpu_scale.py` 中：
- 外部输入以 `(L=22, S=40)` 进入；Boot 输出为 `(L=22, S=45)`；
- `mul_cp` 降 1 Q 并回到 `S=40`；`mul_cc` 降 3 Q 并回到 `S=40`；`neg` / `rot` / 单密文 `add` 或 `sub` 保持 `(L, S)`；
- 双密文 `add` 或 `sub`（DAG 中 `kind in ('add', 'sub') and len(args) == 2`）仅当 `a.scale != b.scale` 且两者均处于 `L=22` 时触发 `align` 将结果降至 `L=21, S=40`（其余情形 `S=45` 侧已在更高层位，对齐后仍不低于 `min(a.level, b.level)`）。

定义 DAG 静态布尔标记 `input_only[nid]`：
- `kind == 'input'` 为 `True`；
- `kind in ('neg', 'rot', 'add', 'sub')` 且 `args` 非空时取 `all(input_only[arg] for arg in args)`（覆盖单密文与双密文加减）；
- 其余（`mul_cc`、`mul_cp`、`boot`）为 `False`。

据此，任意节点处于 `level == boot_out_level` 且为 `S=40` 当且仅当其 `input_only == True`（且该边未被 Boot 替换）；任意处于 `level == boot_out_level` 且 `input_only == False` 的节点必为 `S=45`。因此双密文 `add` / `sub` 发生 1 Q 对齐降层当且仅当：
`boot_align_drop > 0 and kind in ('add', 'sub') and len(args) == 2 and current == boot_out_level and op_in_only(args[0]) != op_in_only(args[1])`。
在该规则下，规划器层位与 `_Emitter` 发射层位在全图所有节点逐一相等。

### 3.2 各模块具体实现要求

1. **`cost.py`**：
   - 在 `PROFILES[POSEIDON_GPU_PROFILE]` 中保留 `input_level=22`、`boot_in_level=4`、`boot_out_level=22`、`boot_normalization_levels=0`、`mul_levels=_gpu_mul_levels`（3），新增：
     - `mul_cp_levels=1`
     - `boot_align_drop=int(_gpu_boot['output_scale_log2'] != _gpu_context['default_scale_log2'])`（值为 `1`）
   - `qwen48` 配置保持原样（不添加上述两键）；
   - `depth_dp_estimate` 透传 `mul_cp_levels=config.get('mul_cp_levels')` 与 `boot_align_drop=config.get('boot_align_drop', 0)`；
   - `estimate` 中的 `lazy` 回退分支向 `RefreshBackend` 透传 `mul_levels`、`mul_cp_levels` 与 `boot_align_drop`。

2. **`plan.py`**：
   - `levels(profile="qwen48")` 提取键列表扩展为 `("input_level", "boot_in_level", "boot_out_level", "mul_levels", "mul_cp_levels", "boot_align_drop")`（仅输出配置中存在的键，确保 `levels("qwen48")` 返回值完全不变）。

3. **`placement.py`**（保持独立导出包无额外依赖，仅用标准库与现有注释替换规则）：
   - 新增模块内纯 Python 辅助函数 `_input_only(dag)`；
   - `depth_dp` 新增可选关键字参数 `mul_cp_levels: int | None = None`（默认取 `mul_levels`）与 `boot_align_drop: int = 0`；校验 `1 <= plain_mul <= mul_levels <= last_boot_level - boot_normalization_levels` 且 `boot_align_drop in (0, 1)`；
   - 计算静态 `depth[nid]` 时同步保存每节点静态增量 `node_drop[nid]`：`mul_cc` 增 `mul_levels`，`mul_cp` 增 `plain_mul`，满足 `boot_align_drop and kind in ('add', 'sub') and len(args) == 2 and in_only[args[0]] != in_only[args[1]]` 时保守增 `boot_align_drop`；
   - **非均匀步长跨切点超调修正（`overshoot`）**：当 `node_drop[nid] > 1` 时，若节点 `nid` 跨越切点 `c`（即 `pre = depth[nid] - node_drop[nid] < c < depth[nid]`），刷新后 `nid` 在下一段内多占 `c - pre` 个层位。预计算 `overshoot = [0] * (maxd + 1)`，对所有 `node_drop[nid] > 1` 更新 `overshoot[c] = max(overshoot[c], c - pre)`（`c ∈ range(pre + 1, depth[nid])`）；在切点 DP 转移循环中仅允许满足 `end - start + overshoot[start] <= segment` 的 `start`（由于 `mul_levels <= segment`，`start = end - 1` 恒合法，DP 必有有限解）；在段模拟屏障处使用 `while nxt < len(cuts) and depth[nid] > cuts[nxt]:` 并令 `safe = budget - (end - cuts[nxt]) - overshoot[cuts[nxt]]`（`mul_levels == 1` 或无跨切点跳步时 `overshoot` 全零，与原行为完全等价）；
   - 在段模拟 `levels[nid]` 中：
     - `mul_cc` 降 `mul_levels`，延时加 `mul_levels * latency_table['rescale_single'][table_level]`；
     - `mul_cp` 降 `plain_mul`，延时加 `plain_mul * latency_table['rescale_single'][table_level]`；
     - `kind in ('add', 'sub') and len(args) == 2` 当 `boot_align_drop and level == 0 and op_in_only(args[0]) != op_in_only(args[1])`（其中 `op_in_only(arg) = False if arg in booted else in_only[arg]`）时，降 `boot_align_drop`，延时在 `add_double` 基础上加 `boot_align_drop * (latency_table['mul_single'][table_level] + latency_table['rescale_single'][table_level])`。

4. **`stage_plan.py`**：
   - `Model` 追加可选字段 `mul_cp_levels: int | None = None`（`__post_init__` 在为 `None` 时设为 `self.mul_levels`）与 `boot_align_drop: int = 0`；新增 `mul_drop(kind)` 方法；`op_latency(kind, ciphers, level, *, align_drop=0)` 按与 `placement.py` 完全一致的公式计算 `mul_cc`、`mul_cp` 与对齐双密文加减延时；
   - `model_for` 透传 `config.get("mul_cp_levels")` 与 `config.get("boot_align_drop", 0)`；
   - `simulate`、`_stage_rows`（`context` 纳入 `model.mul_cp_levels` 与 `model.boot_align_drop`，`boot_align_drop != 0` 时 `rows` 纳入各操作数 `in_only` 标记防缓存串键）、`stage_cut`（含 `scan` 与切点重建两段）与 `prune` 全部按 `model.mul_drop(kind)` 及精确 `align_drop` 更新层位、活跃计数与延时；保持 `stage_cut` 与 `candidates` 既有严格一致性校验不变。

5. **`backends/refresh.py`**（保持独立导出包无额外依赖，仅用标准库与 `.base`）：
   - `RValue` 增加槽位 `input_only: bool = False`；
   - `RefreshBackend.__init__` 增加可选参数 `mul_cp_levels: int | None = None`（默认取 `mul_levels`）与 `boot_align_drop: int = 0`；
   - `input()` 返回 `input_only=True`，`_planned()` 与 `bootstrap()` 返回 `input_only=False`，`_unary()`、`__neg__()`、`rotate()` 继承 `input_only`；
   - `_binary()` 区分 `both_cipher = left_cipher and right_cipher`：`mul` 消耗 `drop = self.mul_levels if both_cipher else self.mul_cp_levels`（`lazy` 模式下按 `operand.level - drop < self.boot_in_level` 触发刷新）；非 `mul` 的双密文 `add`/`sub` 在 `self.boot_align_drop and level == self.boot_out_level and left.input_only != right.input_only` 时消耗 `align_drop = self.boot_align_drop`；更新 `result_level = level - drop - align_drop` 与 `result_input_only`；`_record` 支持 `rescale_drops` 与 `align_drop`（同时保留旧 `rescale: bool = False` 关键字兼容）。

6. **`export/templates/_package/runtime.py` 与 `export/gpu_preflight.py`**：
   - `runtime.py:invoke` 向 `RefreshBackend` 透传 `mul_cp_levels=config.get('mul_cp_levels')` 与 `boot_align_drop=config.get('boot_align_drop', 0)`（旧导出包缺省时平滑退回原行为）；
   - `gpu_preflight.py:check_boot_level_contract` 在符号计划分支允许 `mul_cp_levels` 为 `1` 或 `3`（旧计划缺省按 `3`）、`boot_align_drop` 为 `0` 或 `1`（旧计划缺省按 `0`），并在返回字典记录 `mul_cp_levels` 与 `boot_align_drop`。

---

## 4. 单测与兼容回归

1. 仅按第 2 节授权更新 `test_poseidon_gpu_repack.py` 第 188–189 行期望字典，其余所有既有测试断言保持不动。
2. 新增 `tests/test_r15a_asymmetric_gpu_levels.py`，至少包含 6 项测试：
   - **T1（非对称层深与延时一致）**：验证 18 连 `mul_cp` 在 `poseidon_gpu8192` 下需 `0` Boot、7 连 `mul_cc` 需 `≥ 1` Boot，且 `depth_dp`、`stage_plan.simulate`、`stage_cut`、`prune`、`RefreshBackend(plan/lazy)` 与 `_Emitter` 逐节点层位及延时一致；
   - **T2（`S45 + S40` 对齐降层精确建模）**：构造 `boot(x*x) + x` 后接 17 连 `mul_cp`（0 额外 Boot，末端 `L4`）与 18 连 `mul_cp`（必须插 1 个 Boot）两图，验证规划器与 `_Emitter` 在全站 `planner_level == emitter_level >= 4` 且无下溢；
   - **T3（混合多算子 Boot 压降与逐站精确对齐）**：在含 `conv2d + cheb(deg=31) + skip add` 与 `linear + matmul + skip add` 的微型图上对比旧均等 3 Q 与新非对称 1 Q/3 Q，断言 Boot 严格减少且全部 Boot 满足 `emitter_input_level == planner_input_level`；
   - **T4（向后兼容）**：验证 `levels('qwen48')` 键与值未变，且不含 `mul_cp_levels`/`boot_align_drop` 的历史 `refresh_plan.json` 仍按原 `mul_levels` 完整回放；
   - **T5（`_stage_rows` 缓存隔离）**：验证同一搜索预算下 `(mul_levels=3, mul_cp_levels=3, boot_align_drop=0)` 与 `(mul_levels=3, mul_cp_levels=1, boot_align_drop=1)` 不会串用 stage 行缓存；
   - **T6（预检兼容）**：验证 `check_boot_level_contract` 放行旧版与新版符号计划并拒绝非法 `mul_cp_levels`（如 `2`）或 `input_level = 3`；
   - **T7（非均匀跨切点超调不越界）**：验证 12 连 `mul_cc(3) + mul_cp(1)` 交替链（原 `test_r14m2b_gpu_preflight` 复现夹具）经 `depth_dp` 与 `plan_program` 均正常收敛、`min_level >= 4`、`planner_input_level == emitter_input_level`，且 `depth_dp` 相比旧 3 Q 方案减少 Boot 数。
3. 跑通回归测试：`test_r15a_asymmetric_gpu_levels.py`、`test_poseidon_gpu_repack.py`、`test_poseidon_gpu_region_audit.py`、`test_r14m2b_gpu_preflight.py`、`test_r14m2_generic_mask.py`、`test_e5b_placement.py`、`test_r6b_refresh.py` 与 `git diff --check`。

---

## 5. 三模型本机实测与验收标准（`$PT_RESULTS/r15a/`）

编写 `experiments/r15a_gpu_replan_eval.py`，在仓库外独立目录 `$PT_RESULTS/r15a/`（不覆盖任何既有 `r14c`/`r14m2b` 工件）按单进程峰值 RSS `≤ 4.0 GiB` 顺序运行三模型对照评测，落盘 `$PT_RESULTS/r15a/summary.json`：

1. **ResNet-20（冻结 E5b 16384 槽导出包重打包）**：
   - 使用冻结的 16384 槽 ResNet-20 `program.ptdsl` / `approximations.json` 与冻结权重（必要时从 `vm-archive/2026-11-20` 按需选择性恢复，遵循 `≤ 4.0 GiB` 有界解压，不读 `confirm/report`），经新 `repack` 导出到 `$PT_RESULTS/r15a/resnet20-gpu8192/` 并运行 `trace_model.py` 生成 `trace_model.mlir.gz` 与 `agent_boot_trace.json`；
   - 核对并记录：旧 `62` Boot vs 新 Boot 数、切点数、计划延时、发射后 `mulcp / mulcc / rescalec / bootstrapc` 算子计数、`emitter_input_level` 分布、**全部 Boot 的 `planner_input_level == emitter_input_level` 逐站一致且 `∈ [4, 49]`**、在单张授权训练集图像（如 `train:0`）上的独立理想算术回放与冻结明文参考最大绝对差 `≤ 1e-12 + 1e-12|ref|`。

2. **BERT Layer 0（沿用冻结 P2.1 决赛程序与既有 6 条授权校准样本）**：
   - 经新 `repack_program` 导出到 `$PT_RESULTS/r15a/bert-layer0-gpu8192/` 并运行 `trace_model.py`；
   - 核对并记录：旧 `3,080` Boot vs 新 Boot 数、`emitter_input_level` 分布（含 `L12–L20` 占比变化）、**全部 Boot 的 `planner_input_level == emitter_input_level` 逐站一致且 `∈ [4, 49]`**、6 条授权校准样本 `16384 ↔ 8192` 重打包最大绝对差与填充槽最大值（须 `≤ 1e-12 + 1e-12|ref|`）、新显存与包体估算、`trace_model.py` 耗时与峰值 RSS。

3. **Qwen2-0.5B `head` 与 `layer0`（沿用既有 P3 本地组件产物，样本读取为 0）**：
   - 在独立子进程分别运行 `head` 与 `layer0` 的 8192 槽 `program-plan` 与 `StreamingCountBackend` 独立回放（复用 `r14m2b_gpu_pilot.measure_qwen_component`）；
   - 核对并记录：旧 `head 225` / `layer0 40,000` Boot vs 新 Boot 数、`ops_total`、`max_live_ciphertexts`、显存估算（`≤ 31 GiB`）、包估算（`≤ 8 GiB`）、规划与回放耗时及峰值 RSS（`≤ 4.0 GiB`）。

### 验收判定
- **通过（`R15A_PASS`）**：全部 7 组单测/回归 0 失败、`git diff --check` 通过；ResNet-20 与 BERT Layer 0 的全部 Boot 均满足 `planner_input_level == emitter_input_level ∈ [4, 49]` 且明文/理想回放等价通过；三模型（ResNet-20、BERT Layer 0、Qwen `head`、Qwen `layer0`）的 Boot 计数均较旧 3 Q 方案显著下降（无任一模型 Boot 增加）；全程单进程峰值 RSS `≤ 4.0 GiB`；外部调用与确认/报告集读取均为 0。
- 若任一模型出现 `planner_input_level != emitter_input_level`、Boot 跌破 `L4`、明文等价失败或超出 4 GiB 内存上限，立即停机记录具体节点/指标并写入 `STATUS.md`。

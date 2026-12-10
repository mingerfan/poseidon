# R14-M2b：GPU 8192 槽六项物理预检、通用 `schema_version: 3` 接线与代表单层 A800 先导执行规格

本规格承接 [R14-M2-overview.md](R14-M2-overview.md) 与已收口的 [R14-M2a2-cpu-perf-and-qwen-recovery.md](R14-M2a2-cpu-perf-and-qwen-recovery.md)（BERT 离线 `rules` 端到端 TTFI `32.76 s`、交付 `10,305` Boot、`20/20` 一致、RSS `1.85 GiB`；Qwen2-0.5B 完成 `layer0` `95,328 + 32` Boot / `3.23 GiB` 与 `head` `545 + 19` Boot / `1.18 GiB` 的 `≤ 4.0 GiB` 组件实测，登记 `S3-QWEN-SAMPLE-SOURCE-GAP`），落地 GPU `poseidon_gpu8192`（`N = 16384`、`slots = 8192`、`Q50/P8`、`mul_levels = 3`、原生 Boot `L4–L49 → L22/S45`）六项物理预检、通用 `schema_version: 3` 掩码导出与编译双审计，并在直连 A800 `87c49` 上完成 **BERT Layer 0** 真实密文先导验证与 **Qwen `head` / `layer0`** 的 8192 槽结构编译与显存准入评估。

---

## 一、冻结边界、硬件约束与数据纪律

- **改动范围**：仅修改 `lhy-agent-dsl` 分支的 `DSL/DSL_agent/scripts/pt_agent/`，测试置于 `DSL/DSL_agent/scripts/pt_agent/tests/`，进展原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。严禁改动 Poseidon、CKKS Runtime、DaCapo 源码、锁定工具链二进制、模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）、原 CKKS 容差（实部 `1e-5 + 1e-4 * abs(ref)`，虚部 `1e-5`）、ResNet-20 `v2` 与 `schema_version: 1/2` 既有行为，以及任何既有测试断言。
- **硬件与执行分配**：
  - **本机 Mac（7 GB 内存）**：代码编辑、单元测试、纯 CPU 预检、`slots = 8192` 重打包与 BERT Layer 0 多样本掩码规划（单进程峰值 RSS 严守 `≤ 4.0 GiB`，单并发）；
  - **直连 A800 `87c49` 主机**：复用 R14a/R14b/R14c 既有的锁定 `hecate-opt` 与 `poseidon_runtime_gpu_qwen_e2e`（零重编译工具链、零 Slurm 申请、零外部网络下载、零 DeepSeek API 调用、零 `git commit / push / PR`）。启动任一 GPU 编译或运行前须核对 GPU UUID 尾号 `87c49`、空闲显存 `≥ 40960 MiB`、可用磁盘 `≥ 10 GiB`；若 A800 主机或锁定二进制不可达，完成全部 CPU 阶段与单测后停机登记 **`BLOCKED_A800_UNAVAILABLE`**。
- **数据隔离与严禁随机输入**：
  - **BERT（`sst2-native-v1`，`seed = 20261024`）**：`calibration`（`0..999`）仅用于明文重打包等价校验、局部伴随灵敏度提取与多样本掩码优化；`heldout`（`1000..1999`）仅用于冻结后的 A800 先导泛化对比，结果绝不回传给搜索或调参；**严禁打开或读取 `confirm`（`2000..2999`）与 `report`（`3000..3871`）**；
  - **Qwen2-0.5B**：因 R14-M2a2 已登记 `S3-QWEN-SAMPLE-SOURCE-GAP` 且**严禁使用随机输入执行校准或验证**，本轮 Qwen 默认仅执行**零样本纯结构重打包预检、8192 槽 `program-plan` 放置与 `qwen_head` 基线编译审计**（绝不扫描混合 `samples.jsonl`、绝不触碰 `confirm / report`、绝不用随机张量跑 A800 密文）；仅当外部显式提供经核准的预分割 23+20 授权样本文件且零交集校验通过时，方可触发 Q2 可选真样本密文先导。
- **独立冻结对照原则**：每个模型组件先在 `slots = 8192` 上完成明文语义等价验证并由 Agent 重新生成 `poseidon_gpu8192` `program-plan` 放置作为自身冻结 Base；此后对其做 `schema_version: 3` 掩码对照时，严格固定该组件自身的全部 Boot 逻辑位置、Earth 源值与消费边。

---

## 二、阶段 0（纯 CPU）：GPU 六项物理预检与通用 `schema_version: 3` 导出/审计接线

### 2.1 新增六项只读物理预检模块 `export/gpu_preflight.py`

新增 `DSL/DSL_agent/scripts/pt_agent/export/gpu_preflight.py`，实现 [R14-M2-overview.md](R14-M2-overview.md) 第三节全部六项独立只读预检函数与统一汇总入口 `run_gpu_preflight(...)`，全部返回结构化 JSON 报告并在违约时抛出带标准停机码的 `GpuPreflightError(code, detail)`：

1. **`check_profile_wordlen(spec)` → `S0-PROFILE-WORDLEN`**：
   - 核对 `spec['target_id'] == 'poseidon-ckks-gpu'`、`spec['rescale_mode'] == 'native'`、`context['poly_degree'] == 16384`、`set(context['rns_moduli_log2']) == {30}`、`len(context['rns_moduli']) == 50`；显式拒绝 `qwen48`（43–60 位非等宽 CPU 素数或 `eager` Rescale）。
2. **`check_repack_semantics(program_16k, program_8k, weights, approximations, *, calibration_inputs=None, expected_output_blocks=None)` → `S0-REPACK-MISMATCH`**：
   - 核对两个程序仅在头部的 `(slots, l_max, boot_out_level)` 处由 `(16384, 5, 5)` 变为 `(8192, 22, 22)`，全部算子序列、权重引用与冻结浮点近似系数完全一致；
   - 校验 `slots = 8192`（`MultiFlatLayout` 单块容量 `4096`）下的块语义：BERT 每 token 为 `1` 密文；Qwen FFN `4864` 拆为每 token `2` 密文；Qwen `lm_head` `151936` 由 `19` 块变为 `38` 块且末块活跃宽度 `384`、`[384:8192]` 零填充；
   - 当提供授权校准样本 `calibration_inputs`（如 BERT `calibration`）时，分别在 `16384` 与 `8192` 槽运行冻结系数明文前向，要求全部有效输出元素满足 `|y_8k - y_16k| <= 1e-12 + 1e-12 * |y_16k|` 且全部填充槽绝对值 `== 0.0`。
3. **`check_mask_encode_rounding(mask_vectors, spec, levels)` → `S0-ENCODE-ROUNDING`**：
   - 复用 `poseidon_gpu_boot._mask_encoding_error`，在待用层位实际 `q[L]` 编码尺度下校验全部平衡 `±1` 掩码的规范嵌入舍入误差 `≤ 5e-7`。
4. **`check_boot_level_contract(plan_or_audit, spec)` → `S0-BOOT-LEVEL-CONTRACT`**：
   - 校验计划及编译后全部原生 Boot 满足 `input_level ∈ [4, 49]`、`output_level == 22`、`output_scale_log2 == 45`、`mul_levels == 3`、`implementation == 'native'`，且无任何越界层位。
5. **`check_vram_and_storage_budget(*, runtime_plan=None, bundle_dir=None, op_counts=None, free_vram_bytes=None, free_disk_bytes=None)` → `S0-VRAM-EXCEEDED`**：
   - 编译前依据算子/常量/Boot 统计做保守上界预估，编译后直接读取 `RuntimePlan` 内存报告峰值显存与 `.bundle` 实际字节数；强制满足：预估/报告峰值显存 `≤ 31 GiB`、A800 空闲显存 `≥ 40 GiB`（接入 A800 时校验）、单 `.bundle` `≤ 8 GiB`、磁盘余量 `≥ 10 GiB`。
6. **`check_rescale_coalesce_compat(compile_argv, *, base_plan=None, cand_plan=None, masked_sites=0)` → `S0-RESCALE-COALESCE`**：
   - 校验 `compile_argv` 开启原生 `--ckks-to-runtime-plan` 且未关闭 `CoalesceReductionRescales`，确认通用 Transformer 路径未叠加与之冲突的手工归约合并；当提供编译后对照计划时，核对 `Δnative_boot == 0`、`Δmul_cc == 0`、`Δrotate == 0`、`Δrescale <= 2 * masked_sites`。

### 2.2 通用 `schema_version: 3` 导出、追踪、审计与评估接线

改动以下 4 个既有导出文件（保持 ResNet-20 `v2` 与 `schema_version: 1/2` 路径 100% 向后兼容）：

1. **`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`**：
   - 在 `PoseidonGpuProfile.install()` 拷贝列表补充 `'generic_gpu_mask.py'`；
   - 新增 `repack_program(program_text, weights, approximations, output_root, *, run_info=None)`，支持将任意已冻结的 Transformer 组件或切片程序（如 BERT Layer 0、Qwen `head`、Qwen `layer0`）直接按 `poseidon_gpu8192` 重新规划并导出独立 GPU 包，写入冻结 `approximations.json` 与重打包后新生成的 `refresh_plan.json`（不修改既有 `repack(frozen_package, weights_path, output_root)` 签名与行为）。
2. **`DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`**：
   - 所有 GPU 追踪默认以 `include_consumers=True` 记录 `earth_input` 与 `earth_consumers`（使任意模型的无掩码基线编译产物天然具备完整的 Boot 消费边审计基线）；
   - 新增 `--plan-generic-mask <frozen_v3.json>`（与 `--real-mask-baseline-audit <audit.json>` 配对，与 `--plan-real-candidate` / `--gpu-scale-region` / `--boot-slot-mask` / `--gpu-physical-search` 互斥）：
     - 适用于任意 GPU 导出模型（无 `config['name'] == 'resnet20'` 或 `62` Boot 硬编码，无 `__v2_regions__` 依赖）；
     - 调用 `normalize_real_mask_plan(real_mask, config['slots'], expected_boots=len(evidence))`，严格校验 `schema_version == 3`、全部 Boot 的 `agent_node / earth_input / earth_consumers` 与编译基线审计一一全等、组间互斥、覆盖选定站点且全槽平衡；
     - 填入各启用站点的 `slot_mask = True`、`mask_group_id` 与基线字符串键 `baseline_input_levels`，向 `poseidon_gpu_scale.emit(..., mask_groups=normalized['mask_groups'])` 发射显式 `mask_pre / bootstrapc / mask_post`，并写出 `agent_boot_trace.json`、`real-mask-plan.json` 与 `allowed-physical-changes.json`。
3. **`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`**：
   - 在 `audit_compile`（第 487 行）调用 `normalize_real_mask_plan(real_mask, slots, expected_boots=len(boots))`，为 `schema_version == 3` 强制校验总 Boot 数精确匹配；保持 v1/v2 逻辑不变。
4. **`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_fixture.py`**：
   - 新增 `check_generic_mask_op_budget(base_plan, cand_plan, base_audit, cand_audit, *, max_prep_per_group=16)`：核对 `Δnative_boot == 0`、`Δmul_cc == 0`、`Δrotate == 0`、`Δmul_cp <= 2 * |S|`、`Δrescale <= 2 * |S|`、`Δplaintext_prep <= max_prep_per_group * num_groups` 以及全部 Boot 源值与逻辑消费边零漂移；
   - 新增 `summarize_transformer_gpu_validation(mode, base_runs, cand_runs, *, imag_base_factor=1.50, imag_abs_floor=3.5e-3, imag_p95_ceiling=1e-2)`：按 [R14-M2-overview.md](R14-M2-overview.md) 第二节输出**四栏独立结论**：
     - **第一栏（Tier-2 实部与任务验收）**：单层/组件模式（`mode = 'layer'` 或 `'component'`）校验 `median(rel_l2_real) <= 1.0e-3`、`p95(rel_l2_real) <= 2.5e-3`、`padding_max_real < 1e-5`、`padding_max_imag < 1e-5`、相对无掩码 Base 实部中位降幅 `≥ 75%`（`≤ 0.25 * Base`）、洁净在线耗时 `≤ 1.03 * Base`；词表/分类输出附加 `Top-1 / Top-5` 一致率与 `rel_range_max_real`；
     - **第二栏（虚部非爆炸界限）**：`median(max_abs_imag, cand) <= max(1.50 * median(max_abs_imag, base), 3.5e-3)` 且 `p95(max_abs_imag, cand) <= 1.0e-2`，单列配对均值差与胜场数监测项；
     - **第三栏（原全槽容差 `J ≤ 1`）**：独立输出 `PASS / FAIL`、通过样本数及 `J_real / J_imag / J` 统计；
     - **第四栏（正式安全准入）**：固定单列 **`NOT_MET (diagnostic_profile)`**（`N = 16384 / Q50/P8` 共 `1740` 位超 `tc128` `438` 位容量）。

---

## 三、阶段 1：代表组件 8192 槽重打包、预检与编译双审计

新增驱动脚本 `DSL/DSL_agent/scripts/pt_agent/experiments/r14m2b_gpu_pilot.py`，全部产物写入仓库外 `$PT_RESULTS/r14m2b/`，按以下顺序逐项推进：

### 3.1 BERT Layer 0（主先导目标，完整真样本闭环）

1. **切片提取与冻结对照**：
   - 从 R14-M2a2 已验 BERT 决赛程序（原 `iteration-4.ptdsl` + 第 12 行 `step_inv_iters: 2 → 1`）提取 **BERT Layer 0 完整编码层**（`emb → l1` 共 14 条语句：`q0, k0, v0, s0, p0, c0, o0, a0, l0, f0, g0, h0, a1, l1`，输入 `emb: Cipher[1, 40, 128]` 与 `attention_mask: Mask[1, 40]`，输出 `l1: [1, 40, 128]`），冻结其全部 float64 近似系数；
   - 经 `repack_program` 导出至 `$PT_RESULTS/r14m2b/bert-layer0-gpu8192/`，以 `poseidon_gpu8192` 重新执行 Agent `program-plan` 放置并独立回放核验。
2. **六项预检（纯 CPU）**：
   - 使用 SST-2 `calibration` 集（`0..999`）抽样的 **6 条按有效 token 长度分档的校准样本**（短 `≤ 12`、中 `13–24`、长 `25–40` 各 2 条，严格零接触 `heldout / confirm / report`），通过原 BERT Embedding + 首层 LayerNorm 产出真实 `emb` 输入张量；
   - 运行 `run_gpu_preflight` 验证 16384 槽与 8192 槽明文输出最大差 `≤ 1e-12 + 1e-12 * |ref|`、填充槽 `== 0.0`、素数字长与 Boot 合同全部通过；写出 `$PT_RESULTS/r14m2b/bert-layer0-preflight.json`。
3. **A800 主机基线编译与显存/耗时准入**：
   - 追踪并编译无掩码基线 `bert_layer0`（`trace_model.py` + `compile_model.py` → `compiled-base/`），执行 `audit_compile` 与 `check_vram_and_storage_budget`；
   - 记录实际 `RuntimePlan` Boot 总数、算子总数、`.bundle` 大小与预估峰值显存；若编译失败触发 **`BLOCKED_COMPILE_AUDIT`**，若显存 `> 31 GiB` 或 `.bundle > 8 GiB` 触发 **`S0-VRAM-EXCEEDED`**。
4. **BERT Layer 0 通用多样本掩码规划（纯 CPU，仅用 `cal_bert` 6 条校准样本，总预算 `≤ 300 s`）**：
   - 使用 `checkpointed_ideal_sensitivity`（`max_vector_bytes = 512 MiB`，每样本取最多 64 个均匀覆盖有效 token 与隐藏维的活跃输出坐标作为种子）提取 6 条校准样本的每站明文激活与梯度，构建 `CalibrationPack`（`active_slot_masks` 标记 `[0:128]` 活跃槽与 `[128:8192]` 零填充槽）；
   - 调用 `plan_generic_gpu_mask`（`schema_version: 3`、`max_groups = 4`、`svd_rank_bounds = (8, 32)`、自动通过 `physical_check` 过滤会令任一站点跌破 `L4` 的掩码位、完成压缩失真审计与 `non_top_r` 16 抽样非线性复核），冻结 `$PT_RESULTS/r14m2b/bert-layer0-mask-v3.json`；
   - 若无候选通过 CPU 门控，保留精确 `min_gap` 证据并停机记 **`S1-BERT-MASK-CPU-FAIL`**（已编译的 Base 仍可继续完成阶段 2 基线实测并标 `BASE_ONLY`）。
5. **BERT Layer 0 掩码版编译双审计**：
   - 以 `--plan-generic-mask bert-layer0-mask-v3.json --real-mask-baseline-audit compiled-base/agent_boot_audit.json` 追踪并编译 `compiled-masked/`；
   - 通过 `audit_compile`（`max_encode_error <= 5e-7`、全部 Boot 源值与消费边零变动）、`check_generic_mask_op_budget` 与 8192 槽独立理想明文回放（差 `== 0`）；任一失败停机 **`BLOCKED_COMPILE_AUDIT`**，A800 掩码执行数为 `0`。

### 3.2 Qwen2-0.5B `head` 与 `layer0`（8192 槽结构预检、重打包与显存准入）

1. **纯结构重打包与预检（零样本、零随机输入，本机 RSS `≤ 4.0 GiB`）**：
   - 从 R14-M2a2 恢复的 `$PT_RESULTS/r14m2a2/qwen-restored/` 读取 `iteration-13.ptdsl` 与 `weights.npz`（通过 `load_component_mapped_weights` 按组件只读映射，离开即关闭句柄）；
   - 分别导出 `qwen_head`（3 算子，`1.02 GiB` 权重）与 `qwen_layer0`（`112 MiB` 权重）的 `slots = 8192`（`poseidon_gpu8192`）程序并运行结构布局与 `program-plan` + `StreamingCountBackend` 独立回放：
     - 证明 `qwen_head` 词表输出按 `8192` 槽重打包为精确 **`38` 块**（前 37 块宽 `4096`，第 38 块宽 `384`、`[384:8192]` 零填充），`qwen_layer0` FFN `4864` 拆为每 token **`2` 块**；
     - 记录两组件在 `poseidon_gpu8192` 下的 Boot 总数、算子总数、规划与回放耗时、峰值 RSS 及预估 `.bundle` / 峰值显存，写出 `$PT_RESULTS/r14m2b/qwen-gpu8192-preflight.json`。
2. **`qwen_head` 基线编译审计（A800 主机，零样本）**：
   - 若 `qwen_head` 通过编译前显存/包大小预检，则在 A800 主机完成 `qwen_head` 无掩码基线的 `trace_model.py` + `compile_model.py` + `audit_compile` + `check_vram_and_storage_budget`，拿到真实 `RuntimePlan` Boot 合同、算子计数、`.bundle` 字节数与内存报告峰值显存。
3. **`qwen_layer0` 显存/规模准入裁决**：
   - 若 `qwen_layer0` 在 `poseidon_gpu8192` 下的预估 `.bundle > 8 GiB`、预估峰值显存 `> 31 GiB` 或本机规划 RSS `> 4.0 GiB`，立即以定量证据登记 **`S0-VRAM-EXCEEDED`**（不盲目启动必然 OOM 的整层 `hecate-opt` 编译），为 R14-M2c 锁定组件/子块切片路线。
4. **Qwen 密文先导条件准入（Q2）**：
   - 当前因 `S3-QWEN-SAMPLE-SOURCE-GAP` 且严禁随机输入，Qwen 默认在本阶段完成 `qwen_head` 编译双审计与 `qwen_layer0` 8192 槽资源裁决后收口为 **`PARTIAL_STRUCTURAL_COMPILED_AWAITING_SAMPLES`**；仅当外部提供经核准的预分割真实样本文件并通过零 `confirm/report` 交集校验时，才对 `qwen_head` 执行真样本 `build_qwen_vocab_screen_seeds` 多样本掩码与 3 样本 A800 配对先导。

---

## 四、阶段 2：直连 A800 `87c49` 真实密文先导评测（BERT Layer 0）

仅在阶段 1 的 `bert_layer0` 通过全部六项预检与编译双审计后启动 A800 执行，严格串行、逐次落盘 JSONL 断点续跑（`$PT_RESULTS/r14m2b/a800-runs.jsonl`）：

1. **单样本探测与耗时保护（1 次 Base + 1 次 Masked，使用 `cal_bert[0]`，最多 2 次 A800 运行）**：
   - 先运行 `1` 次 `Base`，校验 `stage == 'complete'`、`host_boot_instructions == 0`、`secret_key_assisted_refresh == False`、实际执行原生 Boot 数与 `agent_boot_audit.json` 完全一致、外部显存波动 `≤ 512 MiB`、启动前外部 SM 利用率 `≤ 5%`；
   - 若单次冷启动至解码墙钟 `> 1800 s`（30 分钟）或峰值显存 `> 31 GiB`，立即记录完整单样本实测与耗时外推，停机登记 **`S0-RUNTIME-BUDGET`** 或 **`S0-VRAM-EXCEEDED`**；
   - 单次探测通过后，对同一 `cal_bert[0]` 运行 `1` 次 `Masked` 做单样本局部核查（确认 `rel_l2_real` 显著下降、padding `< 1e-5`、虚部未爆炸）。
2. **`val_bert_pilot` 三长度档交错配对先导（3 条 `heldout` 样本 × 2 组 = 6 次 A800 运行）**：
   - 从 SST-2 `heldout`（`1000..1999`）按固定规则抽取 **3 条分档样本**（短 `≤ 12`、中 `13–24`、长 `25–40` 各第 1 条，与 `cal_bert`、`confirm`、`report` 零交集）；
   - 按 `k % 2` 交替顺序（`Base → Masked` / `Masked → Base` / `Base → Masked`）串行执行，每次运行沿用 `classify_standard_run` 三态洁净判定（完整洁净但 `J > 1` 返回退出码 `1` 严禁重试；仅 `clean == False` 时单次最多重试 `1` 次，整批重试上限 `2` 次，连续 `2` 次占卡停机登记 `BLOCKED_GPU_CONTENTION`）；
   - 调用 `summarize_transformer_gpu_validation` 写出四栏独立汇总 `$PT_RESULTS/r14m2b/bert-layer0-pilot-summary.json`。
3. **本轮 A800 运行总预算**：`bert_layer0` 正常执行 **8 次**（`2` 校准探测 + `6` 留出交错，含重试硬上限 `≤ 10` 次；若额外启用 Q2 `qwen_head` 真样本，另增 `6` 次）。

---

## 五、新增定向单测与执行顺序

新增 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2b_gpu_preflight.py`（至少 6 项，纯轻量 CPU 夹具，无 A800 与 3.7 GiB 权重硬依赖）：

1. `test_preflight_rejects_qwen48_wordlen_and_accepts_poseidon_gpu8192`：验证 `check_profile_wordlen` 准确拦截 `qwen48`（`S0-PROFILE-WORDLEN`）并放行 `poseidon_gpu8192`；
2. `test_preflight_repack_semantics_and_qwen_block_split_invariants`：验证 `slots = 8192` 下 BERT 单块与 Qwen `FFN 4864 → 2` 块、`lm_head 151936 → 38` 块（末块 `384` + 零填充）布局检查及 `> 1e-12` 偏差触发 `S0-REPACK-MISMATCH`；
3. `test_preflight_boot_contract_encode_rounding_vram_and_coalesce`：分别覆盖 `S0-ENCODE-ROUNDING`、`S0-BOOT-LEVEL-CONTRACT`、`S0-VRAM-EXCEEDED` 与 `S0-RESCALE-COALESCE` 的精确通过与拦截路径；
4. `test_generic_v3_mask_trace_emit_and_audit_roundtrip_non_resnet`：使用小型非 ResNet Transformer 夹具验证 `repack_program` → 无掩码 `trace_model.py`（自动含 `earth_consumers`）→ `--plan-generic-mask`（`schema_version: 3`、多组掩码、任意 Boot 数）→ `poseidon_gpu_scale.emit` → `poseidon_gpu_boot.audit_plan` 闭环，且拒绝源值/消费边篡改；
5. `test_generic_mask_op_budget_and_transformer_four_column_summary`：验证 `check_generic_mask_op_budget` 与 `summarize_transformer_gpu_validation` 的四栏独立输出（含虚部非爆炸界限、padding 越界拦截、`legacy_J <= 1` 独立判定及固定 `NOT_MET (diagnostic_profile)`）；
6. `test_r14m2b_forbids_random_inputs_and_confirm_report_splits`：验证 Qwen 缺失授权样本时拒绝随机张量并停在 `PARTIAL_STRUCTURAL_COMPILED_AWAITING_SAMPLES`，BERT 抽样器严格拒绝 `confirm`（`2000..2999`）与 `report`（`3000..3871`）索引。

```bash
# 1. 阶段 0 代码实现与本机轻量回归（纯 CPU）
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2b_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14c_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_*.py'

# 2. 阶段 1 纯 CPU 预检与 8192 槽重打包（BERT Layer 0 + Qwen head/layer0）
#    → $PT_RESULTS/r14m2b/{bert-layer0-preflight.json, qwen-gpu8192-preflight.json}

# 3. 阶段 1–2 A800 87c49 主机编译双审计 + BERT Layer 0 掩码规划与 8 次密文先导 + Qwen head 基线编译审计
#    → $PT_RESULTS/r14m2b/{bert-layer0-pilot-summary.json, qwen-head-compile-audit.json, a800-runs.jsonl}

# 4. 登记仓库外 $PT_RESULTS/registry.jsonl，原地更新 DSL/DSL_agent/docs/pt_agent/STATUS.md，执行 git diff --check
```

---

## 六、R14-M2b1 补丁：解除四项纯 CPU 阻塞（SSH 恢复前先把本机阶段 1 全部跑通）

首轮 R14-M2b 除外部 SSH 认证阻塞（`BLOCKED_A800_UNAVAILABLE`）外，在本机暴露了四处具体纯 CPU 代码缺口，均可在不连接 A800 的前提下于 7 GB 本机完成修复与验证。

**允许改动文件**：`export/poseidon_gpu_scale.py`、`export/poseidon_gpu_sensitivity.py`、`export/templates/trace_model.py`、`experiments/r14m2b_gpu_pilot.py`、`tests/test_r14m2b_gpu_preflight.py`（保留既有全部 67 项回归测试断言不动）。

1. **修复 CKKS 发射器左明文加法/乘法崩溃（`export/poseidon_gpu_scale.py:272`）**：
   - 在 `_Emitter.lower` 处理 `node.kind in ('add', 'mul')` 时，遇到 `not isinstance(first, _Value)` 且 `isinstance(second, _Value)`（如 Newton 逆函数 `2 - t` 规范化为 `add(const(2), neg(t))` 的 560 个节点），按加法/乘法交换律对调 `first, second = second, first` 后再进入 `addcp` / `multiply_plain` 分支；
   - 同步在 `emit()` 与 `trace_model.py` 中，于基线追踪输出 `agent_boot_trace.json` 时附带各 Boot 节点在发射器中的实际 `emitter_input_level`（使纯 CPU 阶段即可直接完成基于发射器精确物理层位的 `physical_check` 与多样本掩码规划，待 A800 编译基线后再与 `compiled-base/agent_boot_audit.json` 做逐站强制复核）。
2. **扩展有界检查点伴随以输出逐站逐种子梯度（`export/poseidon_gpu_sensitivity.py`）**：
   - 保留既有 `checkpointed_ideal_sensitivity(...)` 签名与返回类型不动；新增 `checkpointed_boot_site_gradients(recorded, packed_inputs, output_slots, boot_sites, *, checkpoint, checkpoint_stride=None, max_vector_bytes=512 * 2**20)`，复用同一分段检查点前向/反向引擎，一次提取 `activations[site]`（进入各目标 Boot 节点的精确原始槽向量）、`references`（对应输出坐标的精确理想值）与 `seed_gradients[site, seed, slot]`；
   - 为严格守住 7 GB 本机内存（峰值 RSS `≤ 4.0 GiB`），当全量 `n * b * m * slots * 8 > 512 MiB`（如 BERT Layer 0 的 `3,080` 个 Boot 站点）时，先用现有 `checkpointed_ideal_sensitivity`（`L1` 标量灵敏度，工作集 `≤ 512 MiB`）与单次无梯度前向提取全部 `b` 站点的 `peak` 与 `dc`，按纯 `calibration` 风险 `risk = peak * dc * L1_influence` 降序选出前 `b_fit` 站（满足 `n * b_fit * m * slots * 8 <= 512 MiB`，BERT Layer 0 取 `n = 6` 条校准样本、`m = 8` 个活跃输出种子、`b_fit <= 256`）调用 `checkpointed_boot_site_gradients` 拟合 `1..4` 组平衡 `±1` 掩码，再按 `physical_check` 应用到全部物理可掩码站点，并在冻结 JSON 中明确记录 `fit_sites_count`、`total_masked_sites_count`、`cumulative_risk_coverage` 与 `schema_version: 3`；
   - 在 `experiments/r14m2b_gpu_pilot.py` 完成 BERT Layer 0 基线 `trace_model.mlir.gz` 发射、纯 CPU `≤ 300 s` `schema_version: 3` 多样本掩码冻结（`$PT_RESULTS/r14m2b/bert-layer0-mask-v3.json`）以及掩码版 `trace_model.mlir.gz` 发射（本机先校验 `agent_boot_trace.json` 逐站源值/消费边一致，待 A800 恢复后直接上传编译并执行 `audit_compile`）。
3. **消除 `Qwen head` 8192 槽规划 `3.86 GiB` 峰值内存溢出（`experiments/r14m2b_gpu_pilot.py`）**：
   - 复用 R14-M2a2 P3 已验证的流式上下文（`with _projection_backend_scope(), compact_transformer_projections():` + `StreamingCountBackend`）执行 `qwen_head` 在 `poseidon_gpu8192`（`slots = 8192`）下的 `program-plan` 放置与独立回放（避免 `@scope` 与 `_constant_objects` 强持有 `38 × 1024` 份 `64 KiB` 对角掩码），不通过 `np.savez` 在本机重复拷贝 `1.02 GiB` 词表权重；
   - 完整记录 `qwen_head` 在 `poseidon_gpu8192` 下的规划耗时、回放耗时、内部 Boot 数、算子总数、`max_live_ciphertexts`、预估 `.bundle` 大小、预估峰值显存及本机峰值 RSS（预期 `≤ 2.2 GiB`）。
4. **解除 `Qwen layer0` 直通输出 `v1, v2` 的误报并完成显存/包大小准入裁决（`experiments/r14m2b_gpu_pilot.py`）**：
   - 保留原 `iteration-13.ptdsl` 接口不变，复刻 P3-A `qwen_component_cost.measure_mapped_component` 的流式组件映射与直通掩码处理（`with _projection_backend_scope(), compact_transformer_projections():` + `logical_mask_backend(CostDag)` + `SegmentLowering` 仅对 32 个计算隐藏输出调用 `backend.output()`，同时校验 `v1, v2` 为原输入只读直通别名），在 `poseidon_gpu8192`（`slots = 8192`）下完成 `qwen_layer0` 的真实规划/流式回放或准确记录其 8192 槽 `S0-VRAM-EXCEEDED` / `S0-MAC-RSS-GUARD` 量化裁决，写入 `$PT_RESULTS/r14m2b/qwen-gpu8192-preflight.json`。

**R14-M2b1 单测与验证收口**：
- 在 `test_r14m2b_gpu_preflight.py` 新增 3 项定向单测（保留原 6 项不变）：
  7. `test_gpu_emitter_handles_left_plaintext_add_and_mul`：验证 `add(const(2.0), neg(x))` 与 `mul(const(c), x)` 在 `poseidon_gpu_scale.emit` 中正常发射 `addcp` / `mulcp` 且与右明文等价；
  8. `test_checkpointed_boot_site_gradients_matches_finite_difference`：用轻量夹具验证 `checkpointed_boot_site_gradients` 提取的激活与逐站逐种子梯度与中心有限差分一致（误差 `≤ 1e-8`），且工作向量峰值不超 `max_vector_bytes`；
  9. `test_qwen_passthrough_outputs_do_not_trigger_repack_mismatch`：验证带输入直通输出（`v1, v2`）的轻量分层夹具在 8192 槽结构规划与流式回放中正常完成而不误报 `S0-REPACK-MISMATCH`。
- 跑通全五组回归（`test_r14m2b_*`、`test_r14m2_*`、`test_r14a_*`、`test_r14c_*`、`test_poseidon_gpu_*`），完成本机 BERT Layer 0（基线 trace + 300 s v3 掩码冻结 + 掩码 trace）与 Qwen `head` / `layer0` 8192 槽预检与显存裁决；随后复查一次 A800 SSH 连通性，若仍被拒绝则明确收口为 **`CPU_READY_BLOCKED_A800_SSH`**（零等待重试循环），若已恢复则直接续跑 A800 编译双审计与 8 次 `bert_layer0` 密文先导。

### 6.1 R14-M2b2 补丁：消除 `CalibrationPack` 不可掩码站点污染与短样本饥饿

核查 `b1-bert-mask-cpu.json` 与 `r14m2b_gpu_pilot.py:374-405` 定位到导致 `non_top_r` 全军覆没的两处精确原因：① `fit_sites`（170 站）在全部 `3,080` 站上排序，混入了 `20` 个位于 `L4` 的不可掩码高风险站点（见 `by_candidate` 仅 `150-1..150-4`），这 20 站在 `non_top_r` 对比中于 `baseline` 与 `candidate` 同时注入完全相同的未掩码 `prior` 噪声，导致去掉前 `r = 8` 个已掩码站后残差被未掩码站支配；② 按跨样本原始 `np.max` 排序使长样本（`tokens = 36/40`）几乎垄断全部拟合名额，短样本桶 `bucket 0`（`tokens = 8`）的 `U_rel` 仅 `8.18e-16`（比 `bucket 2` 低 9 个数量级），触发 `non_top_r` 退化。

**允许改动文件（仅 3 个文件）**：`experiments/r14m2b_gpu_pilot.py`、`export/generic_gpu_mask.py`、`tests/test_r14m2b_gpu_preflight.py`。

1. **`fit_sites` 严格限定在物理可掩码集合 `eligible` 内（`r14m2b_gpu_pilot.py`）**：
   - 先过滤出 `eligible`（`2,840` 个可同时加掩码的站点），仅在该集合内挑选 `fit_sites`（`170` 站全部可掩码），杜绝不可掩码 `L4` 站点污染 `CalibrationPack` 与 `non_top_r` 对比。
2. **按样本归一化均衡配额挑选 `fit_sites`（`r14m2b_gpu_pilot.py`）**：
   - 对每条校准样本 `i ∈ 0..n-1` 单独计算 `eligible` 站点风险 `sample_risk[i] = peaks[i] * dc[i] * influence[i]` 并按该样本最大值归一化为 `norm_risk[i]`；
   - 为每条样本保底分配前 `fit_size // n`（6 条样本各 28 站）高风险可掩码站点，取并集后按 `mean(norm_risk, axis=0)` 补足至 `fit_size`（约 `170` 站），保证短、中、长三档全部 6 条样本在剔除前 `r` 站后均保留充足活跃掩码站点；同时记录 `eligible_risk_coverage` 与每样本覆盖站数。
3. **落盘逐候选 `non_top_r` 诊断（`generic_gpu_mask.py`）**：
   - 在 `plan_generic_gpu_mask` 返回字典中新增 `candidate_diagnostics`（逐项记录每个合格候选的 `name`、`U_rel_med`、`prep_delta` 与各样本 `non_top_r` 的 `baseline_q95 / candidate_q95 / wins / passed`），保持全部验收条件与既有单测不变。
4. **单测与复测收口（`test_r14m2b_gpu_preflight.py`）**：
   - 保留既有 9 项断言不动，新增 2 项测试：① 验证 `fit_sites` 筛选器排除不可掩码站点且为每个样本桶分配均衡站点；② 验证 `plan_generic_gpu_mask` 在 `S1-CPU` 拒绝时输出 `candidate_diagnostics`；
   - 跑通五组回归后，仅重跑 BERT Layer 0 的 `300 s` `schema_version: 3` 掩码冻结与掩码版 `trace_model.mlir.gz` 发射（保留既有已通过的 BERT 基线与两项 Qwen 8192 槽预检不重跑），核对 `agent_boot_trace.json` 两版 3,080 站源值/消费边与 `emitter_input_level` 逐站一致；最后执行 1 次 A800 SSH 连通复查，未恢复即收口为 **`CPU_READY_BLOCKED_A800_SSH`**，已恢复则直接续跑 A800 编译双审计与 8 次先导。

### 6.2 R14-M2b3 补丁：消除零梯度槽空转与 `non_top_r` 重复回放（全精确提速）

R14-M2b2 的风险与梯度提取在 `74.96 s` 完成（170 个可掩码拟合站覆盖 `98.44%` 风险，6 条样本实际覆盖 `63/63/55/65/70/71` 站、峰值 RSS `2.07 GiB`），但随后的 `plan_generic_gpu_mask` 在 `225 s` 内未能返回导致 300 秒超时。核查代码定位到两处与算法结果完全等价的纯计算浪费：① `generic_gpu_mask.py:build_partitioned_l1_mask` 对 `part = arange(128, 8192)` 中约 7,000 个梯度恒为零的槽在 `directional = False` 回退中仍逐对计算 `projection + 2*(0 - 0)` 与 `score()`，在 8 候选 × 20 组上引发数百万次无效评估；② `plan_generic_gpu_mask` 的 `non_top_r` 循环在单样本失败后不早停、且在多候选间重复计算相同 `(sample, removed)` 的 `baseline` 16 抽样复数前向，叠加 `r14m2b_gpu_pilot.py:replay` 每次重切子图与 `_IdealBootGraph.forward` 调用 `np.roll`。

**允许改动文件（仅 4 个文件）**：`export/generic_gpu_mask.py`、`export/poseidon_gpu_sensitivity.py`、`experiments/r14m2b_gpu_pilot.py`、`tests/test_r14m2b_gpu_preflight.py`。

1. **跳过 `build_partitioned_l1_mask` 的全零梯度槽交换对（`export/generic_gpu_mask.py`）**：
   - 在 `build_partitioned_l1_mask` 预计算 `active_slot = np.any(flat != 0.0, axis=1)`；在 `exchange` 内若 `not (active_slot[i] or active_slot[j])` 直接跳过（因 `columns[j] - columns[i]` 恒为零、不可能降低 `cost`，数值结果 100% 逐位等价）；当块内无任何 `active_slot` 时直接跳过该块评估。
2. **`plan_generic_gpu_mask` 的 `non_top_r` 失败早停与基线回放缓存（`export/generic_gpu_mask.py`、`experiments/r14m2b_gpu_pilot.py`）**：
   - 将逐样本 `non_top_r` 改为显式 `for sample in range(n):` 循环，遇到首个 `not check['passed']` 即刻记录该样本诊断并 `break` 进入下一候选（通过候选仍完整验证全部 `n` 条样本，验收标准不变）；
   - 按 `(sample, tuple(removed))` 在同一次 `plan_generic_gpu_mask` 调用内缓存 `matched(sample, prior, removed)` 基线误差向量，避免多候选重复跑相同 16 抽样复数前向；
   - 保持 `plan_generic_gpu_mask` 函数签名不变；触发超时时在抛出的 `TimeoutError` 实例上附带 `candidate_diagnostics` 属性，并在 `r14m2b_gpu_pilot.py` 捕获 `TimeoutError` 时将其写入输出 JSON。
3. **缓存 `_IdealBootGraph` 与切片循环移位（`export/poseidon_gpu_sensitivity.py`、`experiments/r14m2b_gpu_pilot.py`）**：
   - 在 `poseidon_gpu_sensitivity.py:_IdealBootGraph.forward` 中用两段连续切片赋值取代 `np.roll(x, -offset, axis=-1)`（处理 `step = offset % slots == 0` 直返原数组，保持与 `np.roll` 逐位一致）；
   - 在 `r14m2b_gpu_pilot.py:plan_bert_mask` 中为 6 条样本各自预构建并缓存一次 `_bert_adjoint_graph` 与 `_IdealBootGraph` 实例，供 `replay()` 复用，消除每次调用重扫全图开销。
4. **单测适配与复测收口（`test_r14m2b_gpu_preflight.py`）**：
   - 保留 `test_r14m2b_gpu_preflight.py` 其余 10 项测试及所有既有测试集断言不动；显式授权同步调整 `test_generic_mask_preserves_candidate_diagnostics_on_cpu_rejection`（第 256–282 行）以对齐第 2 项严格早停契约：记录 `replay` 调用的样本编号，断言样本 0 失败后立即早停（`len(trial['non_top_r']) == 1`、样本 0 的 `baseline_q95 / candidate_q95 / wins / passed` 与原期望一致，且样本 1 未被回放，`replay_sample_ids == [0, 0]`）；
   - 在 `test_r14m2b_gpu_preflight.py` 新增 2 项测试：① 验证含大量零梯度槽的 `build_partitioned_l1_mask` 输出掩码、能量与分区平衡与未剪枝基线一致；② 验证 `plan_generic_gpu_mask` 在样本 0 失败时早停且跨候选复用相同 `(sample, removed)` 时命中基线回放缓存；
   - 跑通五组回归后，仅重跑 BERT Layer 0 的 300 秒 `schema_version: 3` 掩码规划（落盘 `$PT_RESULTS/r14m2b/b3-bert-mask-cpu.json` 与 `$PT_RESULTS/r14m2b/bert-layer0-mask-v3.json`）及掩码版 `trace_model.mlir.gz` 发射，核对 3,080 站源值、消费边与 `emitter_input_level` 逐站一致；最后做 1 次 A800 SSH 只读复查，未恢复即明确收口为 **`CPU_READY_BLOCKED_A800_SSH`**，已恢复则直接续跑 A800 编译双审计与 8 次先导。

### 6.3 R14-M2b4 补丁：可抵消 DC 选站、逐站有效槽分区与无害站点筛选（解决 BERT Layer 0 掩码放大）

R14-M2b3 在 `115.28 s`（峰值 RSS `2.13 GiB`）取得完整候选诊断：全部 5 个候选在样本 0 上 `wins = 0/16`，`candidate_q95` 反而达 `baseline_q95`（`0.000866`）的 `4.23×–33.26×`，且一阶线性上界 `U_rel_med`（`0.00975–0.02533`）已远大于 `baseline_q95`。结合 3,080 站拓扑与代码核查，定位到四处 Transformer 通用掩码缺陷：① `r14m2b_gpu_pilot.py` 以 `L1` 范数 `influence = sum(|g|)` 选站，把大量平移不变（LayerNorm 输入 `x - mean(x)`）、缩放不变（Softmax 4 轮平方归一化前的广播标量 `inv/step_inv`）和单槽脉冲（LayerNorm 2 末层 `rsqrt`）站点选入 170 个拟合站，对前两类加 `±1` 掩码会破坏未掩码时原本存在的精确 DC 抵消并经 4 轮平方放大；② `r14m2b_gpu_pilot.py` 硬编码 `slot_partitions = (arange(128), arange(128, 8192))`，将宽 512 槽的 FFN GELU 站点 `128..511` 槽混入填充区，同时未按 Softmax 的 40 槽有效宽度分区；③ `plan_generic_gpu_mask` 拟合后直接将掩码套用于整组站点，未逐站核对掩码后是否真正低于未掩码误差，且 `count > 1` 仅对照 `count - 1` 导致更差配置（如 `170-4`）混入候选；④ `plan_bert_mask` 冻结后将掩码无差别外推至全部 2,840 个 `eligible` 站，会把掩码施加到平移/缩放不变站。

**允许改动文件（仅 4 个文件）**：`export/poseidon_gpu_sensitivity.py`、`export/generic_gpu_mask.py`、`experiments/r14m2b_gpu_pilot.py`、`tests/test_r14m2b_gpu_preflight.py`。

1. **可抵消 DC 灵敏度选站（`export/poseidon_gpu_sensitivity.py`、`experiments/r14m2b_gpu_pilot.py`）**：
   - 在 `IdealSensitivity` 中追加两个可选默认字段 `dc_influence: dict | None = None` 与 `cancellable_dc: dict | None = None`（保持既有位置构造参数与 `influence` 不变）；
   - 在 `ideal_sensitivity` 与 `checkpointed_ideal_sensitivity` 中，对 `node.kind == 'bootstrap'` 节点同步累积 `dc_abs = abs(float(np.sum(gradient)))`、`l1 = float(np.sum(np.abs(gradient)))`、`linf = float(np.max(np.abs(gradient)))`，记录 `dc_influence[node.id] = max(..., dc_abs)` 与精确可抵消 DC 上界 `cancellable_dc[node.id] = max(..., max(0.0, dc_abs - max(0.0, 2.0 * linf - l1)))`；
   - 在 `r14m2b_gpu_pilot.py:plan_bert_mask` 中改用 `dc * cancellable_dc` 计算逐样本风险；`_balanced_bert_fit_sites` 仅从 `eligible` 且 `max_sample sample_risk > 0` 的站点中按既有样本均衡配额选出至多 `fit_size` 站（禁止用零风险站凑满 `fit_size`，梯度/激活缓存与 `fit_sites_count` 均按实际 `len(fit_sites)` 分配；既有正风险夹具行为不变）。
2. **逐站有效槽分区推断（`experiments/r14m2b_gpu_pilot.py`）**：
   - 在 `plan_bert_mask` 构造 `CalibrationPack` 时，按每站梯度 `gradients[:, j, :, :] != 0.0` 的最大非零槽位置 `last = int(nz[-1]) + 1` 向上对齐 8 的倍数 `W = min(slots, ((last + 7) // 8) * 8)`，生成逐站字典 `slot_partitions[site] = (np.arange(W), np.arange(W, slots))`（`W == slots` 或无非零梯度时为 `(np.arange(slots),)`），替代硬编码 `(arange(128), arange(128, slots))`。
3. **逐站无害筛选、单次重拟合与基线对照诊断（`export/generic_gpu_mask.py`）**：
   - 在 `plan_generic_gpu_mask` 中预先计算 `initial = project(prior).real` 与 `unmasked_U_rel_med = scores(project(prior))[0]`；
   - 在 `pool_at` 为每组 `(group, subset, parts)` 拟合 `mask` 后，逐站计算各样本未掩码误差 `base_s = np.max(np.abs(initial[:, i]), axis=-1)` 与掩码误差 `cand_s = np.max(np.abs((gradients[:, i] @ (prior[i] * mask)).real) / scales[:, None], axis=-1)`，仅保留同时满足 `base_s.sum() > 0`、`cand_s.sum() <= 0.85 * base_s.sum()` 且所有样本均满足 `cand_s[s] <= base_s[s] + 0.05 * base_s.max() + 1e-12` 的站点；若本组剔除部分站后仍非空，则在保留子集上重跑一次 `build_partitioned_l1_mask` 并复核同一无害条件；本组清空时跳过该组，全部组均清空时跳过该候选；
   - 基于保留后的实际掩码站点重算 `residual`、`projection`、`physical_check` 与 `preparation_delta`；更新 `eligible` 条件：要求 `bound < unmasked_U_rel_med`，且当 `count > 1` 时对比同一 `selected` 下此前所有已通过资格筛选分组中的最小 `U_rel_med`（`bound <= 0.85 * best_prev`）；
   - 在返回字典新增 `unmasked_U_rel_med`，在每条 `candidate_diagnostics` 追加 `unmasked_U_rel_med`、`masked_sites_count`、`pruned_harmful_sites_count`、`sample_linear_ratio`（各样本 `max_m sum_b |cand_proj| / max(max_m sum_b |init_proj|, 1e-12)`），保持既有键名、`non_top_r` 验收标准（`≤ 0.50×` 且 `≥ 14/16` 胜）与全部既有单测断言不变。
4. **受控同源兄弟传播、单测与复测收口（`experiments/r14m2b_gpu_pilot.py`、`tests/test_r14m2b_gpu_preflight.py`）**：
   - 取消 `plan_bert_mask` 冻结后无差别外推至全部 2,840 个 `eligible` 站的做法；以结构签名 `(op_id, emitter_input_level, len(earth_consumers))` 统计各签名在已观测（`max_sample influence > 0`）且 `eligible` 站点中的保留比例 `kept_count / obs_count`，仅当 `obs_count > 0` 且 `kept_count / obs_count >= 0.75` 时，将该签名下未观测（`max_sample influence == 0`）且物理可掩码的兄弟站按 `physical_check` 逐一贪心并入该签名对应的多数掩码组；任何已观测却未被 `plan_generic_gpu_mask` 保留的站点一律维持未掩码；在冻结 JSON 中记录 `verified_fitted_sites_count`、`homologous_sibling_sites_count` 与 `total_masked_sites_count`；掩码版发射输出到 `$PT_RESULTS/r14m2b/b4-bert-masked-trace`；
   - 保留 `test_r14m2b_gpu_preflight.py` 既有全部 13 项测试及所有既有回归套件断言不动，在 `test_r14m2b_gpu_preflight.py` 新增 3 项测试：① 验证 `cancellable_dc` 对单槽脉冲与零和梯度返回 `0`、对跨槽线性求和梯度返回正值；② 验证 `plan_generic_gpu_mask` 自动剔除掩码后变差的平移不变站、仅保留有益站并输出 `unmasked_U_rel_med` 等诊断字段；③ 验证逐站有效槽宽度推断分别对齐 40/128/512 槽分区，且受控同源传播跳过已观测未保留站点；
   - 跑通五组回归（`test_r14m2b_gpu_preflight.py`、`test_r14m2_generic_mask.py`、`test_poseidon_gpu_repack.py`、`test_poseidon_gpu_region_audit.py`、`test_r14m2a2_packed_mock.py`）与 `git diff --check`；
   - 保留既有 BERT 基线与两项 Qwen 8192 槽预检不重跑，仅重跑 BERT Layer 0 的 300 秒 `schema_version: 3` 掩码规划（落盘 `$PT_RESULTS/r14m2b/b4-bert-mask-cpu.json` 与 `$PT_RESULTS/r14m2b/bert-layer0-mask-v3.json`）；若冻结通过，发射掩码版 `trace_model.mlir.gz` 并逐站核对全部 3,080 个 Boot 的 `agent_node / earth_input / earth_consumers / emitter_input_level`；最后对原 A800 `87c49` 做 1 次只读 SSH 复查，未恢复即收口为 **`CPU_READY_BLOCKED_A800_SSH`**，已恢复则直接续跑 A800 编译双审计与 8 次先导。

### 6.4 R14-M2b5 补丁：顺序残差覆盖多组掩码与全池诊断（释放 `G = 2..4` 协同覆盖能力）

R14-M2b4 在 `71.32 s`（峰值 RSS `2.15 GiB`）彻底扭转了 b3 的 `4.23×–33.26×` 误差放大：`cancellable_dc` 选出的 170 站全部落在跨槽线性/Softmax 有效路径上，`170-1` 在样本 0 上实现 `13/16` 胜、`0.857×` 基线 Q95（总线性比 `0.555×`）。但诊断同时暴露两处多组分组短板：① 单组掩码 `170-1` 仅能同时改善 77 站、剔除 93 站（主要为不同序列长度和冲突注意力峰值方向站点），使剔除前 4 站后仍由 93 个未掩码站主导误差；② 既有 `topology_mask_groups` 在 `op_group` 数（5 类）异于 `G`（2/3/4）时退化为按序号机械切段，未针对单组未覆盖的 93 站专门建组，导致 `170-2..4` 均未相对 `170-1` 额外压降 `15%` 而无一进入 `non_top_r`。

**允许改动文件（仅 3 个文件）**：`export/generic_gpu_mask.py`、`experiments/r14m2b_gpu_pilot.py`、`tests/test_r14m2b_gpu_preflight.py`。

1. **平衡 Walsh 步长初始化与顺序残差覆盖多组拟合（`export/generic_gpu_mask.py`）**：
   - 保持 `topology_mask_groups` 函数签名与行为不动；新增 `_walsh_init_mask(parts, slots, stride)`：对每个偶数长度分区 `part`（长度 `L`），取 `step = max(1, min(stride, L // 2))`，先重复 `(+1 × step, -1 × step)` 填满整周期，剩余偶数尾段 `rem` 以前半 `+1`、后半 `-1` 填补，确保全部分区严格满足 `mask[part].sum() == 0` 且 `stride = 1` 时与既有 `[+1, -1, ...]` 一致；
   - 在 `plan_generic_gpu_mask:pool_at` 中为每个 `selected` 维护增量状态 `cover_groups` 与 `uncovered`：`count == 1` 保持既有单组 `'shared'`（`init_mask = None`）不变，并以 `(kept_0, mask_0)` 与 `selected \ kept_0` 初始化 `cover_groups` 和 `uncovered`；
   - 当 `count >= 2` 时同时评估两路候选并择优：① 既有 `topology_mask_groups` 路径；② 顺序残差覆盖路径：若 `uncovered` 非空，在 `uncovered` 上用 `stride = 1 << (count - 1)` 拟合新掩码并执行 `harmless_sites` 与单次重拟合（若全集 `uncovered` 经 `harmless_sites` 为空且 `len(uncovered) > 1`，则回退在按 `base_by_site.sum(axis=0)` 降序的前半高风险子集上拟合一次），将新覆盖站点并入 `cover_groups` 并从 `uncovered` 移除；随后对全部 `site ∈ selected` 执行一轮最优掩码重分配（仅在满足该站自身 `_group_partitions` 平衡且通过 `harmless_sites([site], mask)` 的掩码中选取 `cand_s.sum()` 最小者），对成员发生变化的非空组按新 `_group_partitions` 重拟合一次并复核 `harmless_sites`（原掩码已平衡新分区则热启动，否则用 `_walsh_init_mask` 初始化），仅当重分配后的 `U_rel_med` 严格低于重分配前时采纳重分配布局，以 `'g0'..'g{k-1}'` 命名各非空组；
   - 在两路有效候选（`masked_sites` 非空且 `physical is not None`）中，优先选取满足 `extra <= spec.prep_budget_per_group * (count - 1)` 且 `U_rel_med` 最小者（均超出准备预算时取 `U_rel_med` 最小者），记录 `strategy`（`'shared'` / `'topology'` / `'residual_cover'`）。
2. **全池候选诊断落盘（`export/generic_gpu_mask.py`、`experiments/r14m2b_gpu_pilot.py`）**：
   - 保持 `bound < unmasked_U_rel_med`、`bound <= 0.85 * best_prev`、`extra <= spec.prep_budget_per_group * (count - 1)` 及 `non_top_r`（`≤ 0.50×` 且 `≥ 14/16` 胜）全部验收标准不变；
   - 在 `plan_generic_gpu_mask` 返回字典新增 `pool_diagnostics` 列表，记录 `pool` 中全部候选（含未进入 `non_top_r` 者）的 `name`、`strategy`、`groups_count`、`U_rel_med`、`unmasked_U_rel_med`、`prep_delta`、`eligible`、`masked_sites_count`、`pruned_harmful_sites_count` 与 `sample_linear_ratio`；在 `candidate_diagnostics` 每项追加 `strategy` 与 `groups_count`；
   - `r14m2b_gpu_pilot.py` 将 `pool_diagnostics` 写入报告 JSON（含超时异常附带），掩码版发射输出到 `$PT_RESULTS/r14m2b/b5-bert-masked-trace`。
3. **单测与复测收口（`tests/test_r14m2b_gpu_preflight.py`）**：
   - 保留 `test_r14m2b_gpu_preflight.py` 既有全部 16 项测试及所有既有回归套件断言不动，新增 2 项测试：① 验证 `_walsh_init_mask` 在多种偶数分区（含 40、6、2）精确平衡且不同步长生成互异模式；② 构造两簇梯度方向正交冲突的站点（单掩码仅覆盖一簇），验证 `plan_generic_gpu_mask(max_groups=2)` 通过顺序残差覆盖双簇、`U_rel_med` 额外下降 `≥ 15%`、冻结双组 `schema_version: 3` 掩码且 `pool_diagnostics` 覆盖全池候选；
   - 跑通五组回归（`test_r14m2b_gpu_preflight.py`、`test_r14m2_generic_mask.py`、`test_poseidon_gpu_repack.py`、`test_poseidon_gpu_region_audit.py`、`test_r14m2a2_packed_mock.py`）与 `git diff --check`；
   - 沿用既有 BERT 基线与两项 Qwen 8192 槽预检不重跑，仅重跑 BERT Layer 0 的 300 秒 `schema_version: 3` 掩码规划（落盘 `$PT_RESULTS/r14m2b/b5-bert-mask-cpu.json` 与 `$PT_RESULTS/r14m2b/bert-layer0-mask-v3.json`）；若冻结通过，发射掩码版 `trace_model.mlir.gz` 至 `$PT_RESULTS/r14m2b/b5-bert-masked-trace` 并逐站核对全部 3,080 个 Boot 的 `agent_node / earth_input / earth_consumers / emitter_input_level`；最后对原 A800 `87c49` 做 1 次只读 SSH 复查，未恢复且 BERT 已冻结即收口为 **`CPU_READY_BLOCKED_A800_SSH`**，未冻结则携完整 `pool_diagnostics` 与 `candidate_diagnostics` 报告 `S1-BERT-MASK-CPU-FAIL`，已恢复且已冻结则续跑 A800 编译双审计与 8 次先导。

# R14-M2a：通用多样本掩码解耦、增量缓存与 BERT/Qwen 300 秒 CPU 搜索执行规格

本规格为 [R14-M2-overview.md](R14-M2-overview.md) 的第一执行轮（**Stage 0 + Stage 1，100% 纯 CPU，零 GPU 运行、零 Slurm、零重编译**），完成两项核心交付：

1. **将 R14b/R14c 多样本掩码与伴随提取从 ResNet-20 解耦为模型无关的通用引擎**（支持任意 Boot 站数、任意输出种子数、有效槽分区平衡、数据驱动 Gram-SVD 秩 `K` 与 `1..4` 组拓扑分组、可负担压缩失真检查与 Qwen 词表 Top-`M` + 跨块哨兵筛选）；
2. **解决 BERT 与 Qwen 的 300 秒 CPU 搜索瓶颈并完成同预算消融**：修复 `fast_tuner.py` 硬设 40 秒验证截断导致 BERT 在 123 秒弃掉 `10305` Boot 候选的实测失败，引入区域子图拼接缓存与 Qwen 25 组件增量缓存，并执行 `rules / rank / combine` 同预算配对消融。

---

## 一、冻结边界、向后兼容与数据纪律

- **允许改动的文件**：
  - 新增生产模块：`DSL/DSL_agent/scripts/pt_agent/export/generic_gpu_mask.py`；
  - 扩展生产模块（**所有既有默认行为与既有断言必须 100% 向后兼容**）：
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_sensitivity.py`
    - `DSL/DSL_agent/scripts/pt_agent/search_budget.py`
    - `DSL/DSL_agent/scripts/pt_agent/regional_lowering.py`
    - `DSL/DSL_agent/scripts/pt_agent/plan.py`
    - `DSL/DSL_agent/scripts/pt_agent/planners/fast_tuner.py`
    - `DSL/DSL_agent/scripts/pt_agent/planners/search_selector.py`
    - `DSL/DSL_agent/scripts/pt_agent/fast_search.py`
    - `DSL/DSL_agent/scripts/pt_agent/experiments/fast_tune_saved.py`
    - `DSL/DSL_agent/scripts/pt_agent/experiments/fast_tune_ablation.py`
  - 新增定向测试：
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2_generic_mask.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2_cache_equivalence.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r14m2_budget_selector.py`
  - 文档仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **严禁项**：严禁改动既有测试断言、模型权重、近似系数、编译器/后端源码；严禁读取任何确认集（`confirm`）或报告集（`report`）；严禁将 R14c 确认集数值写入 BERT/Qwen 规划或提示词；严禁执行安装、下载、GPU 运行、`git commit` / `push` / PR。
- **单进程内存上限**：遵循 Mac 7 GiB 边界，单进程峰值驻留 `≤ 4.0 GiB`（缓存池硬上限 `≤ 1.5 GiB`）。

---

## 二、Stage 0：通用多样本掩码、有效槽平衡与检查点伴随解耦

### 2.1 新增 `export/generic_gpu_mask.py`（模型无关核心引擎）

1. **数据结构**：
   - `CalibrationPack`：`model_id`、`slots`、`boot_audit`（含 `agent_node`、`ordinal`、`layer_index`、`op_group`）、`active_slot_masks`（每站布尔掩码或分区列表 `slot_partitions`）、`activations`（形状 `(N_cal, B, S)`）、`seed_gradients`（形状 `(N_cal, B, M, S)`）、`seed_scales`（形状 `(N_cal,)`，`≥ 1.0`）、`bucket_ids`（形状 `(N_cal,)`，如 BERT 长度档或 Qwen 输出类别）、`references`。
   - `MaskPlanningSpec`：`max_groups = 4`、`svd_energy_target = 0.85`、`svd_energy_floor = 0.75`、`svd_rank_bounds = (8, 32)`、`site_fractions = (1.0, 0.90)`、`prep_budget_per_group = 16`、`non_top_ratio = 0.05`、`seed = 1100`、`budget_sec = 300.0`。
2. **有效子空间分区平衡掩码（`build_partitioned_l1_mask`）**：
   - 复用 `poseidon_gpu_search.build_slot_l1_orthogonal_mask` 的多步长三候选 L1 下降思想，新增 `slot_partitions`（如 `TokenLayout(8192, L, 128)` 的 `[0..127]` 与 `[128..8191]`，或 `ScoreLayout` 的逐 head 区间；每段长度为偶数，全体互不相交且并集覆盖 `0..S-1`）。
   - 初始化与多步长交换仅在**同一分区内部**配对进行，严格保证：既满足全槽 `sum(m) == 0`（抑制 Boot 余弦 DC），又满足每个有效子空间 `sum(m[part]) == 0`（抑制 Transformer 线性/点积累加 DC）。当 `slot_partitions is None` 时与原 8192 全槽模式完全一致。
3. **数据驱动秩 `K` 与可负担压缩失真检查（`select_gram_svd_rank` & `check_compression_distortion`）**：
   - 按 `bucket_ids` 等权加权构造各站多样本梯度行 $M_s$（避免长句或大范数档位淹没高 padding 档位），计算 Gram 特征分解。取满足跨站中位能量保留比 $\operatorname{median}_s \rho_s(K) \ge \text{svd\_energy\_target}$ 的最小整数 $K \in [K_{\min}, \min(K_{\max}, R_{\text{cal}})]$。
   - **压缩失真检查**：对候选池内全部候选，按每个 `bucket_id`（BERT 长度档或 Qwen 关键输出类）分别比较秩-`K` 压缩梯度与完整未压缩梯度的线性评估结果：
     - 中位能量占比 `≥ svd_energy_floor`（`0.75`）；
     - 各档无符号上界相对偏差 `|U_rel_K(b) - U_rel_full(b)| / max(U_rel_full(b), 1e-12) <= 0.25`；
     - 各档 `P-Site` 线性 Q95 相对偏差 `<= 0.20`；
     - 候选池排序 Kendall-$\tau \ge 0.70$ 且未压缩前 2 名必在压缩前 4 名内。
     - 若失真超界且 `K < K_max`，自动升秩一次至 `min(K_max, R_cal)` 重验；仍超界则标记 `compression_distortion_failed = True` 并触发停机码 `S3-COMPRESSION-DISTORTION`。
4. **数据驱动分组 `G ∈ [1, max_groups]` 与 `non_top_r` 复核**：
   - 依据 `boot_audit` 自动生成三类拓扑分组（零节点 ID 硬编码）：`G = 1`（`shared`）、`G = 2`（按 `ordinal` 中位数拆 `'a' / 'b'`）、`G ≤ max_groups`（按 `op_group` 或连续层块均分，标识符 `'g0'..'g{G-1}'`）；多组候选仅当相对 `G - 1` 使未压缩 `U_rel_med` 额外下降 `≥ 15%` 且明文准备预算不超 `prep_budget_per_group * (G - 1)` 时保留。
   - 扰动分组自动由 `boot_audit` 映射为三模式：`P-Site`（逐站独立）、`P-Block`（同层/同块同号）、`P-Stage`（同阶段/同角色同号）。
   - `non_top_r` 取 `r = max(3, min(12, round(non_top_ratio * len(selected_sites))))`，两侧同步置零后仍要求相对无掩码 Base `Q95 <= 0.50 * Base` 且配对胜率 `≥ 14/16`。
   - 冻结输出 `schema_version: 3` 计划字典，完整记录 `expected_boots`、`svd_rank_k`、`compression_distortion`、`mask_groups`、`physical_changes` 与 `cpu_metrics`。
5. **Qwen 词表低成本筛选种子构造器（`build_qwen_vocab_screen_seeds`）**：
   - 输入单条参考词表 logit 向量（如 `V = 151936`）与块容量（8192 槽下 `block_cap = 4096`，共 `38` 块），返回确定性筛选索引集合：
     - `top_m`：全词表前 `M = 16` 大参考 token（覆盖 Top-1、Top-2 近并列差 `margin_top12` 与 Top-10 排序）；
     - `block_sentinels`：全部 `ceil(V / block_cap)` 个密文块各自块内最大参考 logit 坐标（防止未采样词表块因 DC 漂移反超成为假 Top-1）；
     - 同时返回去重并集、块映射与 `margin_top12` 诊断字段。

### 2.2 既有导出模块向后兼容解耦

1. **`poseidon_gpu_boot.py`**：扩展 `normalize_real_mask_plan(real_mask_plan, slots=8192, *, expected_boots=None)` 支持 `schema_version == 3`（允许 `1..4` 组互异且非空互不相交的 `group_id`，校验组并集等于 `sites`、每组掩码长度为 `slots` 且平衡；若传入 `baseline_input_levels`，v1/v2 默认保持 `62` 站校验，v3 按 `expected_boots` 或 `plan['expected_boots']` 校验）。v1/v2 既有调用行为 100% 不变。
2. **`poseidon_gpu_scale.py`**：扩展 `_Emitter` 的 `mask_groups` 分支，取消 `['shared'] / ['a', 'b']` 硬编码，允许 `1..4` 个合法 `group_id`（`group_id == 'shared'` 沿用 `'poseidon_boot_slot_mask'`，其余生成 `f'poseidon_boot_slot_mask_{group_id}'`）。
3. **`poseidon_gpu_sensitivity.py`**：保留原 `ideal_sensitivity` 不变；新增 `checkpointed_ideal_sensitivity(recorded, packed_inputs, output_slots, *, checkpoint, checkpoint_stride=None, max_vector_bytes=512 * 2**20)`，支持 `1..64` 个输出坐标并在前向仅按 `checkpoint_stride` 间隔保存稀疏检查点、反向按分段重算局部 primal，确保峰值向量内存严格 `≤ max_vector_bytes`，并与 `ideal_sensitivity` 在 `≤ 16` 坐标小图上逐节点数值误差 `≤ 1e-12`。

---

## 三、Stage 1：300 秒搜索预算修复、增量缓存与同预算 LLM 消融

### 3.1 修复 40 秒验证截断并支持 `r14m2` 双调度模式（保持 `legacy` 默认兼容）

1. **`search_budget.py`**：
   - `SearchBudget.__init__` 新增可选参数 `schedule = 'legacy'`（默认 `'legacy'`，100% 保持原 `(140/245, 180/285, 260, 285, 300)` 与 `verification_cap_s = 40.0`，使 `test_fast_search_budget.py` 与 `test_fast_tuner.py` 原断言全部通过）以及 `dual_models = False`。
   - 当 `schedule == 'r14m2'` 时启用下表墙钟预算：
     - **单模型 300 秒**：`model_exploration = 165 s`、`model_end = 290 s`、`verification_reserve_s = 80.0`、`verification_cap_s = None`（终端核验自动继承 S0–S5 全部剩余时间直至 `model_end`，不再在 `40 s` 提前截断！）；
     - **双模型共用 300 秒（`dual_models = True`，BERT + Qwen）**：
       - Lane 1（BERT）：`[0, 145 s]`，`exploration = 95 s`、`end = 142 s`、`verification_reserve_s = 25.0`、`verification_cap_s = None`；
       - Lane 2（Qwen）：`[145, 290 s]`，`exploration = 245 s`、`end = 288 s`、`verification_reserve_s = 25.0`、`verification_cap_s = None`；
       - 外层监督器收尾 `[290, 300 s]`。在消融对照中两线时钟严格隔离，不跨线挪用。
   - 新增 `region_cache = OrderedDict()`、`component_cache = OrderedDict()` 及其字节计数器（总缓存硬限 `≤ 1.5 GiB`），并在 `budget_from_env` 转发 `PT_AGENT_SEARCH_SCHEDULE`、`PT_AGENT_SEARCH_DUAL_MODELS`。
2. **`planners/fast_tuner.py`**：
   - 保留 `MAX_LOCAL = 12`、`MAX_GLOBAL = 4`、`MAX_FINALISTS = 1`、`MAX_PLAN_SECONDS = 45`；
   - `plan_end = min(model_end - budget.verification_reserve_s, budget.clock() + MAX_PLAN_SECONDS)`；
   - 终态核验窗口：当 `budget.verification_cap_s is not None`（`legacy`）沿用原 `40 s` 共享窗口；当 `budget.verification_cap_s is None`（`r14m2`）时，`exact_check` 与 `final_quality` 共享全部剩余至 `model_end` 的时间窗口，并按三步执行：① `4` 样本打包 `Mock` 精确等价核对；② 内部留出全量 `Tensor` 质量与域界验证；③ 若启用 `--packed-validation` 且为 `r8-v8..r8-v11` 分类模型，追加 `Mock` 打包一致性校验（默认先覆盖 `20` 条留出抽样，若剩余时间充裕覆盖全部留出）。超时立即退出并保留已落盘基线，严禁发布未验候选。
   - **支持 Qwen / `causal_lm` 组件增量筛选路径**：解除 `tune_bounded` 对 `info.task != 'classification'` 的一刀切拒绝；当调用方传入 `component_cache`（针对 25 组件 Qwen）时，筛选期仅对修改所涉组件调用增量估价，报告严格区分 `proxy_score`（组件增量代理）、`verified_component_placement`（单/改动组件完整 `program-plan` + `Count` 回放）与 `full_program_plan`（全 25 组件聚合），代理分严禁直接覆盖冻结基线。

### 3.2 区域子图拼接缓存与 Qwen 组件摘要缓存

1. **`regional_lowering.py` + `plan.py`（`RegionDagCache`）**：
   - 完整缓存身份键 `CacheIdentity = (model_id, immutable_weight_key, slots, layout_signature, input_interface_bucket, profile, level_config, latency_table_tuple, frozen_approx_version, const_dedup_policy, cost_model_version, prune_policy)`；任一元素改变或数组可写即失效并冷重建。
   - 首次 lowering 按语句/区域（`op.region` 或 Transformer 层段）记录规范化子操作列表与区域边界映射，存入 `budget.region_cache`（LRU，上限 `≤ 512 MiB`）。
   - 相邻候选仅修改局部语句属性时，未改动区域直接复用缓存子序列并批量重放，仅重新 lower 受影响区域；随后统一做一次线性遍历重建**跨区消费者、末次使用（`last_use`）与全局常量去重**，再送入 `CostDag.finalize()` 与 `placement_cache`。
   - 计时日志在 `plan["timing"]` 与 `model-tuning.json` 中显式拆分：`cold_start_s`、`first_estimate_s`、`adjacent_candidate_s`、`independent_replay_s`、`region_hits`、`region_misses`。
2. **Qwen 组件摘要缓存（`ComponentSummaryCache`，置于 `regional_lowering.py` 或 `plan.py`）**：
   - 对基于 `qwen_layered_structure.split_program` 的 25 组件（`layer0..layer23 + head`），缓存各组件不可变摘要 `(boots_pred, latency_pred_us, boundary_boots, counts, rot_keys, const_count, input_levels, output_levels)`。
   - 当候选仅改动层集合 `ΔL` 时，只对 `ℓ ∈ ΔL` 重新执行 `estimate_normalized(..., verify_plan=False)` 计算 `Δlatency` 与 `Δboots`；仅当候选成为唯一决赛且剩余时间允许时，才对 `ℓ ∈ ΔL` 执行完整 `program-plan` + `Count` 独立回放并重核全部 25 组件边界 level 合同（输入/输出全部对齐 `boot_out_level`）。

### 3.3 同预算 LLM 消融增强（`search_selector.py` + `fast_tune_ablation.py`）

1. **脱敏增强特征（`search_selector.py`）**：
   - 在 `_PUBLIC` 白名单保留原 5 键（`role, region, dependencies, local_cost, risk`）基础上，追加 12 个严格脱敏的训练侧聚合结构键：`op_group`、`layer_index`、`move_kind`、`old_val`、`new_val`、`est_depth_saved`、`site_boots`、`site_latency_share`、`cal_max_u`、`cal_u_headroom`、`boot_barrier_slack`、`cal_sensitivity_rank`。未知键（如 `secret`）与原始动作字符串 ID 仍完全过滤；全部消息继续通过 `audit_public_messages` 核查。
   - 保持每条线至多 `1` 次调用、`12 s` 超时、`0` 重试，槽位 `0` 固定保留 `rules` 首选 `(ids[0],)`；`combine` 的最多 `2` 组双动作组合须在本地通过算子互斥与区域兼容性校验。
2. **消融评估指标汇总（`fast_tune_ablation.py`）**：
   - 新增 `--budget-schedule {legacy,r14m2}`（默认 `legacy`），在汇总 JSON 中新增统一消融结论字段：
     - `differs_from_rules`（是否实际改变了前 4 评估集或提出合法组合）；
     - `finalist_hit`（LLM 提入前 4 的非规则前 4 动作或合法组合是否成为合格最优决赛）；
     - `ttfi_s`（首次合格改进提交的墙钟秒数，未交付为 `None`）；
     - `qualified_improvement_rate`（300 秒内交付合格改进的比例）；
     - `llm_value_verdict`：仅当 `rank` 或 `combine` 相对 `rules` 的合格改进率不降且 TTFI 缩短 `≥ 15%` 或已验延迟/Boot 额外降 `≥ 2%`（零质量回退）时判 `LLM_GAIN_OBSERVED`，否则判 `NO_LLM_GAIN_PREFER_RULES`。

---

## 四、新增定向单测与实测实验步骤

### 4.1 必写三组定向单测（全部纯 CPU、无网络、无本机外部工件硬依赖）

1. **`pt_agent/tests/test_r14m2_generic_mask.py`**（至少 5 项）：
   - `test_partitioned_l1_mask_balances_both_active_subspace_and_full_slots`：验证 `TokenLayout`（`D=128`）与 `ScoreLayout`（多 head 分区）下，掩码同时满足全槽 `sum(m) == 0`、每个有效分区 `sum(m[part]) == 0` 且目标单调下降；
   - `test_data_driven_gram_svd_rank_and_compression_distortion_check`：验证自动选秩 `K` 达到能量目标，以及在某长度档注入高失真或排序翻转时正确触发 `S3-COMPRESSION-DISTORTION`；
   - `test_generic_mask_schema_v3_multi_group_emit_and_v1_v2_compat`：验证 `G ∈ {1, 2, 3, 4}`、`B != 62` 通过 `normalize_real_mask_plan` 与 `_Emitter` 发射，且 ResNet-20 v1/v2 旧契约不受破坏；
   - `test_qwen_vocab_screen_seeds_cover_top16_and_all_38_blocks`：验证 `V = 151936`、`block_cap = 4096` 时覆盖 Top-16 与全部 38 个密文块的块内最大值；
   - `test_checkpointed_sensitivity_matches_exact_under_memory_cap`：验证按层检查点伴随提取与原 `ideal_sensitivity` 逐节点误差 `≤ 1e-12` 且峰值向量字节不超上限。
2. **`pt_agent/tests/test_r14m2_cache_equivalence.py`**（至少 3 项）：
   - `test_region_dag_cache_matches_uncached_cost_boots_cuts_and_constants`：对修改局部近似属性的 Transformer 程序比较 `reuse=False` vs `reuse=True`，断言 `boots_pred`、`latency_pred_us`、`boot_nodes`、`cuts`、`counts`、`distinct_consts`、`placement_variant` 全部精确相等，且 `adjacent_candidate_s` 记录完整；
   - `test_cache_identity_invalidation_on_profile_layout_or_writable_weights`：验证切换 profile、槽数、近似版本或传入可写权重数组时强制失效冷重建；
   - `test_qwen_component_summary_cache_isolates_mutated_layer_and_separates_proxy_from_verified`：验证 25 组件结构下仅重算修改层并保持边界 level 校验与 `proxy_score / verified_component_placement / full_program_plan` 三栏分离。
3. **`pt_agent/tests/test_r14m2_budget_selector.py`**（至少 4 项）：
   - `test_r14m2_schedule_removes_40s_verification_truncation_while_keeping_legacy_compat`：验证 `schedule='r14m2'` 下 `final_quality` 享有完整剩余至 `290 s` 的窗口（超过 40 s 不提前截断），同时默认 `schedule='legacy'` 精确保留 40 s 行为；
   - `test_dual_model_300s_clock_isolation_and_atomic_baseline_retention`：验证双模型共用 300 s 时钟按 `[0, 145]` / `[145, 290]` 隔离，超时仅保留原子基线；
   - `test_enriched_selector_keeps_desensitization_and_slot0_rule_protection`：验证 12 个新增训练侧特征正确透传且过滤私密键/原动作 ID，槽位 0 永保规则首选，非法组合在本地被拒；
   - `test_ablation_summary_computes_ttfi_finalist_hit_and_verdict`：验证 `fast_tune_ablation.py` 正确输出 `differs_from_rules`、`finalist_hit`、`ttfi_s`、`qualified_improvement_rate` 与 `llm_value_verdict`。

### 4.2 执行与回归命令（先回归、再跑本机可用实测）

```bash
# 1. 本轮新增单测 + 既有搜索/缓存/R14 兼容回归
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14m2_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_fast_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_search_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14c_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'

# 2. 实测 1（纯 CPU，0 API）：检查本机已恢复的 BERT E5d 资产与 Qwen 资产可用性
#    对 BERT 运行 cache-OFF vs cache-ON 等价与逐项计时实测 → $PT_RESULTS/r14m2a/cache-benchmark.json

# 3. 实测 2（BERT 300 秒三臂消融）：使用 --budget-schedule r14m2 --packed-validation
#    先运行 rules（离线，0 API）；若 rules 完整跑通终态核验且无基础设施报错，
#    再使用现有授权 Provider 账本串行运行 rank 与 combine（合计仅 2 次 DeepSeek 调用，每次 ≤ 12 s，0 重试）
#    → $PT_RESULTS/r14m2a/bert-ablation/

# 4. 实测 3（Qwen 25 组件增量 300 秒搜索）：
#    若本机存在已准备的 Qwen2-0.5B 资产，运行组件增量 300 s 搜索（rules 优先，记实测组件计时与峰值 RSS）；
#    若本机未存放完整 Qwen 权重，记录缺失路径并仅交付合成/架构级 25 组件缓存与 300 s 验证证据，严禁自行下载权重。
#    最终登记 $PT_RESULTS/registry.jsonl 并原地更新 DSL/DSL_agent/docs/pt_agent/STATUS.md
```

---

## 五、本轮验收与停机条件

- **成功交付标准**：
  1. 全部 `test_r14m2_*.py`、`test_fast_*.py`、`test_search_*.py`、`test_r14c_*.py`、`test_r14a_*.py` 通过，既有测试断言零改动；
  2. BERT 缓存开关等价验证通过，逐项输出 `cold_start_s / first_estimate_s / adjacent_candidate_s / independent_replay_s`（目标相邻候选较原 `12.72 s` 显著下降至 `≤ 2.5 s`）；
  3. BERT 300 秒 `rules / rank / combine` 配对消融完整跑完 `final_quality`（零 40 秒截断超时），输出 TTFI、决赛命中率、`10705 → ≤ 10305` Boot（或更优延迟）最终核验结果与 `llm_value_verdict`；
  4. 单进程峰值内存 `≤ 4.0 GiB`，确认集与报告集读取均为 `0`，GPU 运行与 Slurm 申请均为 `0`。
- **停机条件**：
  - `S0-REGRESSION`：任一既有测试失败或缓存开关存在任何数值/Boot/切点差异；
  - `S1-CPU-BUDGET`：在 `schedule='r14m2'` 下 BERT 仍无法完成 `final_quality`，须输出完整阶段耗时分账与最小缺口后停机；
  - `S1-MISSING-LOCAL-ASSET`：本机缺少既有 BERT 或 Qwen 准备目录时，不得下载或伪造数据，如实记录缺失路径并交付可运行的全部单测与可用模型实测。

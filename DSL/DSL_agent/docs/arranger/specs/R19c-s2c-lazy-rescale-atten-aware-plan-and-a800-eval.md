# R19c：S2C 惰性 Rescale 融合、衰减感知切点、幅值扫描与双模型 A800 实测（兼 `q50p25` 精确素数探针）

本规格围绕 R19b（BERT Layer 0 在线 `5.28 s`、Tier-2 中位数 `0.001244` 距 `0.001` 仅差 `0.000244`）与 R19a（ResNet-20 在线 `8.34 s`、`3,226` 次 `Rescale` 与 `3,526` 次 `Rotate` 占计算耗时 `70.6%`、实部最大误差 `0.0614`）暴露的共性瓶颈，在不改任何底层库（Poseidon / CKKS Runtime / Hecate）、冻结权重、冻结近似系数和容差口径的前提下，落地四项通用优化与一项探测：

1. **S2C 惰性 `Rescale` 融合（`poseidon_gpu_scale.py`）**：把同层 `mulcp → addcc / negatec` 规约树保留在 `S68` 累加、仅在树根发 1 次 `rescalec`，经 R19a/R19b 实测轨迹核算可消去 **68.3%（2,037 次）ResNet-20 的 `MulCP` Rescale** 与 **76.6%（1,995 次）BERT 的 `MulCP` Rescale**，同时削减 2,000 次整数取整误差；
2. **衰减感知切点规划（`stage_plan.py`）+ 非活跃槽低幅值安全内点（`kernels/transformer.py`）**：在 DP 切点与候选选择目标中引入可选 `atten_noise_weight` 惩罚高 `k` 节点（避开 `k = 5..7` 的 32×–128× 噪声放大），并把正定义域非活跃槽填充由算术中点 `0.5*(lo+hi)` 改为域内低幅值安全内点（消除 LayerNorm 1 节点 `3609` 在非活跃槽 `128` 触发的 `k = 5`）；
3. **A800 单 Boot 幅值扫描 + 多夹具复用初始化运行器（`runners/poseidon_s2c_plan_runner.cpp`）**：
   - 先在 A800 实测 `s2c-first-degree22-da3-q43-dnum4-real-only` 在 `|x| ∈ {0.48, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90}` 的真实 EvalMod 误差曲线，按实测安全拐点确定 `boot_range_cap`（避免 `0.48` 过度衰减）；
   - 运行器新增多夹具复用入口（一次密钥生成 + Boot 初始化 + 明文预编码连续跑完多条样本），将 BERT 四样本墙钟从 36 分钟压至 ~9 分钟；
   - 同步探测作业 `5473110` 既有构建中已内置的 **`s2c-first-degree59-da2-q50p25`**（`L30`、25 层可用 Q、末端实数投影）精确 50 颗 Q / 25 颗 P 素数、单 Boot 耗时与幅值曲线，为下一轮 **R19d** 把 ResNet-20 Boot 从 `88` 压回手工量级（~27–38 次）和 `~1e-3` 实部精度提供精确参数依据；
4. **双模型 A800 验收**：
   - **BERT Layer 0（`multi_token`，`q43-dnum4-real-only`）**：4 样本全通，冲击 **`R19C_BERT_TIER2_PASS`**（留出实部相对 L2 中位数 `≤ 0.001`、P95 `≤ 0.0025`、填充 `< 1e-5`）并把在线耗时从 `5.28 s` 进一步压低至 `~3.8–4.2 s`；
   - **ResNet-20（`train:0`，`q43-dnum4-real-only`）**：叠加 S2C 惰性 `Rescale`、直接旋转策略（`--rotation-policy direct`，消除 NAF 2.5× 旋转膨胀）与实测 `boot_range_cap` / 衰减感知切点，同步大幅压低在线耗时（`8.34 s → ~4.5–5.5 s`）与实部误差（对照 R19a 的 `0.0614` / `J_real = 2,758`）。

---

## 一、改动范围与严格边界

- **允许改动范围（全部默认参数向后兼容，不改旧路径行为）**：
  - 核心与规划：`DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`、`DSL/DSL_agent/scripts/pt_agent/stage_plan.py`、`DSL/DSL_agent/scripts/pt_agent/plan.py`；
  - 导出与发射：`DSL/DSL_agent/scripts/pt_agent/export/package.py`、`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`、`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`、`DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`；
  - 自有轻量客户端（仅重编该单文件可执行程序，零重编底层库）：`DSL/DSL_agent/scripts/pt_agent/runners/poseidon_s2c_plan_runner.cpp`；
  - 新增：`DSL/DSL_agent/scripts/pt_agent/experiments/r19c_s2c_precision_speed_eval.py`、`DSL/DSL_agent/scripts/pt_agent/tests/test_r19c_s2c_opt.py`；
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；结果与登记写入仓库外 `$PT_RESULTS/r19c/` 与 `$PT_RESULTS/registry.jsonl`。
- **严格不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、既有 `compiler_profiles/`、冻结模型权重、冻结 `approximations.json`、数学容差（`1e-12 + 1e-12|ref|`）、CKKS 原容差（`1e-5 + 1e-4|ref|`）、BERT Tier-2 口径（留出 `rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）及任何既有测试断言。严禁重编 A800 底层 Poseidon / CKKS Runtime / Hecate（只重编自有 `poseidon_s2c_plan_runner`）、使用随机输入校准、触碰 CIFAR `report`（`0..7999`）或 SST-2 `confirm / report`（`2000..3871`）、调用 DeepSeek API、改 SSH/网络、新建或取消 Slurm 作业、执行 `git commit / push / PR`。

---

## 二、阶段 1（Mac 纯 CPU）：四项通用机制实现

### 2.1 正定义域非活跃槽低幅值安全内点（`kernels/transformer.py`）

新增通用辅助函数 `_safe_domain_pad(domain: tuple[float, float]) -> float`：
- 若 `lo <= 0.0 <= hi`：返回 `0.0`；
- 若 `lo > 0.0`（如 `rsqrt / inv / step_inv`）：令 `margin = 0.05 * (hi - lo)`、`inner_lo = lo + margin`、`inner_hi = hi - margin`，返回 `min(inner_hi, max(inner_lo, 1.0))`（严格位于开区间 `(lo, hi)` 内，远离边界且在可能时贴近 `1.0`；例如 `(1.335, 15.07)` 得 `2.02175` 替代 `8.2025`，`(0.93, 7.28)` 得 `1.2475` 替代 `4.105`）；
- 若 `hi < 0.0`：对称返回 `max(lo + margin, min(hi - margin, -1.0))`。
- 在 `MultiTokenLayout` / `MultiScoreLayout` 的 `normalize`、`softmax`（`exp / inv / step_inv / final_inv`）和 `activation` 中统一调用 `_safe_domain_pad(domain)` 替代算术中点 `0.5 * (lo + hi)`，保持 0 Q 深度与输出非活跃槽严格为 `0.0`。

### 2.2 衰减感知切点规划（`stage_plan.py`、`plan.py`、`export/package.py`、`export/gpu.py`）

1. **`stage_plan.py`**：
   - 在 `Model` 新增字段 `atten_noise_weight: float = 0.0`，并在 `model_for(profile, *, require_stage_cut=True, boot_range_cap=None, atten_noise_weight=0.0)` 校验 `atten_noise_weight >= 0` 且有限；
   - 定义单个 Boot 节点的加权代价 `boot_weight(k) = model.boot_us * (1.0 + model.atten_noise_weight * ((1 << k) - 1))`（当 `atten_noise_weight == 0.0` 时严格等于 `model.boot_us`）；
   - 在 `stage_cut`（非 native S2C/waterline 路径）中，用 `alive_cost` 累加活跃待 Boot 节点的 `boot_weight(ks[nid])`（若 `atten_noise_weight > 0`，行转移缓存同步记录浮点代价增量或在 `atten_noise_weight > 0` 时直接累积），并在行 512 校验：`best_end` 与 `placement.latency_us + model.atten_noise_weight * model.boot_us * sum((1 << ks[n]) - 1 for n in placement.boot_nodes)` 在 `rel_tol=1e-9, abs_tol=1e-3` 内一致；
   - 在 `candidates(...)` 与 `select(...)` 中：当 `model.atten_noise_weight > 0` 且提供 `node_peaks` 时，为每个可行候选计算 `objective_us = latency_us + model.atten_noise_weight * model.boot_us * sum((1 << ks[n]) - 1 for n in placement.boot_nodes)` 并按 `objective_us` 选优（同时保留 `latency_us`、`boots`、`sum_atten_pow2` 字段）；当 `atten_noise_weight == 0.0` 时 `select` 行为与既有版本完全一致。
2. **`plan.py`、`export/package.py`、`export/gpu.py`**：
   - `plan_program`、`plan_package`、`_choose_placement`、`export_package`、`repack`、`repack_program` 均新增可选参数 `atten_noise_weight: float = 0.0`（默认 `0.0`）；
   - `export/package.py` 允许 `gpu_profile.scale_mode in ('native', 's2c_v4')` 传入显式 `boot_range_cap`；
   - `PoseidonGpuProfile.export_boot_range_cap(override)` 在 `scale_mode == 's2c_v4'` 时接受 `None`（沿用档案默认）或 `(0, 0.95]` 内的有限数（直接透传），拒绝非法值；
   - 当 `atten_noise_weight > 0` 时写入 `refresh_plan.json` 的 `levels['atten_noise_weight']`（`0.0` 时不新增该键以保持既有计划结构不变）。

### 2.3 S2C 惰性 `Rescale` 融合（`export/poseidon_gpu_scale.py`、`export/templates/trace_model.py`）

1. 在 `poseidon_gpu_scale.py` 的 `emit(...)` 与 `_Emitter` 新增可选参数 `s2c_lazy_rescale: bool = False`（默认 `False` 保持全部旧测试与 R19a/R19b 输出逐字节兼容）及 `s2c_lazy_rescale_summary: dict | None = None`：
   - 仅当 `scale_mode == 's2c_v4'` 且 `s2c_lazy_rescale=True` 时启用 `plan_s2c_lazy_mulcp_reductions(recorded, boot_nodes)`：
     - 统计 `recorded.nodes` 的消费者列表；
     - 标记全部 **普通 `mul_cp` 节点**（1 个密文操作数、1 个常量操作数，排除图输出与 Boot 源节点，且消费者全部位于同层规约树内）为潜在延迟叶节点（位于输入层 `L`，乘后尺标 `S68`，`terms = 1`）；
     - 迭代把 `add`（两操作数均为已标记延迟节点且输入层 `L` 严格相同、合计数 `terms = t1 + t2` 满足进位余量 `68 + (terms - 1).bit_length() + 1 < sum(log_q[:L+1])`）与 `negate`（操作数为已标记延迟节点）并入同一延迟树；
     - 延迟树中任意节点若有至少一个树外消费者或是图输出（或消费它的 `add` 另一分支未延迟/不同层），则该节点为 **规约根（`root=True`）**：叶节点发 `mulcp(L, S68)`（不发 `rescalec`），内部 `add / negate` 在 `(L, S68)` 直接运算，仅在 `root=True` 处发 **1 次 `_s2c_rescale(total, 2)`** 回到 `(L - 2, S40)`；
     - 只有当一棵树的 `terms >= 2` 且至少消去 1 次 `rescalec` 时才纳入融合集合（单叶 `terms == 1` 退化为原 `_s2c_mul_cp`）；
     - 记录 `s2c_lazy_rescale_summary`：`mulcp_total`、`mulcp_deferred`、`lazy_roots`、`rescales_eliminated`、`max_terms`。
   - **硬不变量**：融合前后全部 Boot 节点的输入层/尺标与 `refresh_plan.json` 完全一致，全部图输出层/尺标完全一致，理想双精度回放与未融合版本最大绝对差 `≤ 1e-12`。
2. 在 `export/templates/trace_model.py` 新增 `--s2c-lazy-rescale` 布尔参数（仅允许在 `scale_mode == 's2c_v4'` 时开启），透传给 `emit(...)`，并将统计写入 `s2c_lazy_rescale_summary.json`。

### 2.4 轻量客户端扩展（`runners/poseidon_s2c_plan_runner.cpp`）

保持原单夹具命令行 100% 向后兼容，新增两项通用能力：
1. **任意内置 S2C 档案选择与多夹具复用初始化**：
   - `--s2c-profile <id>` 支持 `s2c_bootstrap_profiles` 中的全部 4 条内置档案（包含 `s2c-first-degree22-da3-q43-dnum4-real-only` 与 `s2c-first-degree59-da2-q50p25`），上下文 ID 与 `describe_spec` 动态取自注册的 `BootProfile` 与 `PoseidonContext`；
   - 新增 `--fixtures f1,f2,... --reports r1,r2,... --decodeds d1,d2,... --traces t1,t2,...`（数量一致）：只执行 **1 次** `PoseidonContext`、密钥生成、原生 Boot 初始化、以及 `plan.initialization`（eager 明文预编码与上传），然后顺序对每份夹具执行输入加密、`execution + finalization`、解密与逐样本指标落盘，并在每份报告中单列 `shared_setup_ms`、`shared_init_ms` 与该样本的 `online_execution_ms`。
2. **单 Boot 幅值扫描与档案探针模式 `--amplitude-sweep <out.json>`**：
   - 对指定 `--s2c-profile` 构建上下文与真实秘密密钥、注册原生 Boot，动态解析 `SECRET_AUDIT` 中的任意整型 `actual_h`（兼容 `q43` 的 `32768` 与 `q50p25` 的 `192`，对无分层密钥预算日志的 `q50p25` 记 `max_eval_key_log2_pq: null`），输出：
     - `profile_id`、`poly_degree`、`slots`、`q_primes`（精确整数列表）、`p_primes`（精确整数列表）、`q_bits`（`bit_count()` 列表）、`output_level`、`output_scale_log2`、`main_secret_hw`、`ephemeral_secret_hw`、`max_eval_key_log2_pq`、`boot_setup_ms`；
     - 对每个幅度 `A ∈ {0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48}`（已通过首轮扫描证实 `A ≥ 0.48` 时实部误差严格服从 `rms_real ≈ 0.00380 * A³` 三次正弦线性化误差，故向下扫描寻找三次误差与加性底噪 `σ_floor / A` 的相对误差极小点）构造确定性实数测试向量，加密至 `L5 / S40`，热身 1 次后执行 3 次原生 Boot，记录 `median_ms`、`max_abs_real`、`max_abs_imag`、`rms_real`、`rms_imag`、`rms_complex`、`rel_rms = rms_complex / A`、`rel_max = max(max_abs_real, max_abs_imag) / A` 与 `slots_above_1e-3`。

---

## 三、阶段 2：定向单测（T1–T6）与 Mac 离线验证

### 3.1 定向单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r19c_s2c_opt.py`（纯 CPU）

1. **T1（正定义域低幅值内点）**：验证 `_safe_domain_pad` 在含零、正区间（如 `(1.335, 15.07)`、`(0.93, 7.28)`、`(0.0035, 1.0)`）与负区间均严格落在 `(lo, hi)` 内，且 `MultiTokenLayout` 的 `layernorm / softmax` 理想回放与 `TokenLayout` 误差 `≤ 1e-12`、非活跃槽为 `0.0`；
2. **T2（衰减感知切点 DP 正确性与向后兼容）**：
   - 验证 `atten_noise_weight=0.0` 时计划与既有结果完全一致；
   - 在含高低幅值相邻节点的合成 DAG 上，验证 `atten_noise_weight > 0` 把切点从高 `k` 节点移向低 `k` 节点、显著降低 `sum(2^k)`，且 `simulate`、`verify` 与 `best_end` 加权目标严格自洽；
3. **T3（`s2c_v4` 自定义 `boot_range_cap` 端到端透传）**：验证 `repack_program(..., scale_mode='s2c_v4', boot_range_cap=0.72, atten_noise_weight=0.05)` 写入 `refresh_plan.json` 的 `boot_range_cap` 与 `atten_noise_weight`，且拒绝非法 `cap`；
4. **T4（S2C 惰性 `Rescale` 融合等价与计数）**：对含 `mul_cp` 规约树的迷你 CNN 与迷你 `multi_token` Transformer，对比 `s2c_lazy_rescale=False` vs `True`：验证 `rescales_eliminated > 0`、所有 Boot 输入层/尺标不变、所有 `rescalec` 均通过 `make_rescale_normalization`、独立双精度回放最大差 `≤ 1e-12`；
5. **T5（`poseidon_s2c_plan_runner.cpp` 语法与 CLI 契约检查）**：核验 `--fixtures` 与 `--amplitude-sweep` 源码分支及 JSON 字段完整；
6. **T6（全量既有回归 0 失败）**：复跑 `test_r19b`、`test_r19a`、`test_r18a`、`test_r17a`、`test_r16a`、`test_r15b`、`test_poseidon_gpu_repack`，全部 0 失败。

### 3.2 Mac 离线预检（`r19c_s2c_precision_speed_eval.py --stage mac`）

1. 在 `cap ∈ {0.48, 0.72}` × `atten_noise_weight ∈ {0.0, 0.02, 0.05}` 网格上离线规划 **BERT Layer 0（`multi_token`，24 条授权校准样本）** 与 **ResNet-20（`train:0` 校准）**，记录每组的 `boots`、`k` 分布、`max_k`、`sum_2^k`、留出峰值 `max_boot_peak` 与 `sites_over_0p90`；
2. 对比 `s2c_lazy_rescale=False` vs `True` 及 ResNet-20 `rotation_policy=naf_pow2` vs `direct`：核对 ResNet-20 消去 `≥ 1,800` 次 `Rescale`、BERT 消去 `≥ 1,800` 次 `Rescale`，且独立理想回放最大误差 **`≤ 1e-12 + 1e-12|ref|`**；结果写入 `$PT_RESULTS/r19c/mac-summary.json`。

---

## 四、阶段 3（A800）：幅值扫描、双模型密文实测与 `q50p25` 探针

直接复用作业 `5473110`（`gpu4` 空载时）已有底层构建 `/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 与 `hecate-opt @ 5e91402`（**仅重编自有 1 文件运行器 `poseidon_s2c_plan_runner`，零重编底层 Poseidon / Runtime / Hecate**）：

1. **步骤 3.1：向下幅值扫描定位相对误差最优点（保留已完成的高幅值 `sweep-q43.json` 与 `sweep-q50p25.json` 证据）**：
   - 首轮扫描已取得 `q43` 与 `q50p25` 的精确 Q/P 素数及 `A ∈ [0.48, 0.90]` 曲线（实测 `rms_real(A) ≈ 0.00380 * A³`）；本轮在 `q43-dnum4-real-only` 上执行向下扫描 `--amplitude-sweep sweep-q43-low.json`（覆盖 `A ∈ {0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48}`，`q50p25` 已有精确素数无需重跑）；
   - 按确定性规则选定 `cap_selected`：在候选集合 `A ∈ {0.06, 0.12, 0.18, 0.24, 0.36, 0.48}` 中计算 `rel_rms(A) = rms_complex(A) / A` 及其最小值 `rel_min`；在所有满足 `rel_rms(A) <= 1.10 * rel_min` 的幅值中取最大者作为 `cap_selected`（兼顾最优相对精度与更小 `k`）；
   - 在 `cap_selected` 下对 `atten_noise_weight ∈ {0.0, 0.02, 0.05}` 规划 BERT Layer 0 与 ResNet-20，准入条件为：BERT 满足 `boots <= 80` 且 3 条留出样本 `max_boot_peak <= min(0.90, 1.35 * cap_selected)`，ResNet-20 满足 `boots <= 96` 且 `train:0` 的 `max_boot_peak <= min(0.90, 1.35 * cap_selected)`；在准入候选中选取 `sum_2^k` 最小者（若并列取 `boots` 更小、再取 `atten_noise_weight` 更小者）。
2. **步骤 3.2：BERT Layer 0（`multi_token`，`q43-dnum4-real-only` + 惰性 `Rescale` + `cap_selected` + 衰减感知切点）四样本复用初始化实测**：
   - 用 `--s2c-lazy-rescale --rotation-policy naf_pow2` 导出并编译 V2/V3 RuntimePlan（双审计 100% 通过）；
   - 通过 `--fixtures` **单进程复用初始化**串行跑完 `cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`，完整记录共享初始化耗时、逐样本在线耗时、逐算子耗时分解（对比 R19b `Rescale` 降幅）、全部精度指标及三项单列判定（Tier-2 / 原逐槽 / 安全）。
3. **步骤 3.3：ResNet-20（`train:0`，`q43-dnum4-real-only` + 惰性 `Rescale` + `cap_selected` + 衰减感知切点 + `--rotation-policy direct`）实测**：
   - 用 `--s2c-lazy-rescale --rotation-policy direct` 导出并编译 V2/V3 RuntimePlan（若 `direct` 密钥数导致总显存超单卡安全边界，记录原因并回退 `naf_pow2` 标注差异）；双审计 100% 通过；
   - 在 A800 实跑 `train:0`，记录 Boot 数、密钥数、逐算子耗时分解（`Rotate / Rescale / Boot` 对比 R19a）、在线耗时、分类、`max_abs_real / max_abs_imag / J_real / J_imag` 与安全审计状态；
   - 汇总全部实测与 `q50p25` 精确素数探针结果写入 `$PT_RESULTS/r19c/a800-summary.json`（为 R19d 在 `q50p25` / 尺标阶梯上把 ResNet-20 Boot 压回手工量级提供完整输入）。

---

## 五、执行命令与阶段判定

```bash
# 1. Mac 阶段 1–2：定向单测、全量回归与 Mac 预检
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r19c_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r18a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r17a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

python3 -m pt_agent.experiments.r19c_s2c_precision_speed_eval --stage mac \
  --output "$PT_RESULTS/r19c"

# 2. A800 阶段 3：重编自有 runner -> 双档案幅值扫描 -> BERT 4样本复用跑 -> ResNet-20 实测
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r19c_s2c_precision_speed_eval.py --stage a800 \
  --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r19c-s2c-opt
```

### 阶段判定

- **`R19C_BERT_TIER2_PASS`**：T1–T6 与全部既有回归 0 失败；`q43` 与 `q50p25` 幅值扫描完成；BERT Layer 0 在单进程复用初始化下完成 4/4 解码、主机 Boot 为 0、**Tier-2 PASS**（留出实部相对 L2 中位数 `≤ 0.001`、P95 `≤ 0.0025`、填充 `< 1e-5`）且在线耗时低于 R19b（`< 5.28 s`）；ResNet-20 `train:0` 完整解码、分类为 `6` 且在线耗时与 `Rescale` 次数显著低于 R19a；原逐槽容差与安全状态如实单列。
- **`R19C_A800_COMPLETE_TIER2_MISS`**：全部工程优化、幅值扫描、`q50p25` 探针与双模型 A800 解码均完成且耗时/精度显著改善，BERT Tier-2 中位数仍有残余缺口时完整记录逐站误差与下一轮定位依据。
- **`R19C_MAC_PASS_A800_DEFERRED`** / **`R19C_BLOCKED_*`**：Mac 通过而 A800 暂缓，或任一阶段违约停机保留现场。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、`q43 / q50p25` 幅值扫描与精确素数摘要、BERT（R16a / R18a / R19b / R19c）与 ResNet-20（R15b / R19a / R19c）的完整 Boot / `Rescale` / `Rotate` / 耗时 / 实虚部精度对照表、与 spec 不一致之处及未完成项。

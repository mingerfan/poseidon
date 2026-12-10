# R19d：BERT `rel_max` 最优幅值冲刺 Tier-2、`rotatec` 惰性 `Rescale` 扩展与 ResNet-20 `q50p25` 尺标阶梯压缩 Boot

本规格承接 R19c 在新卡 `gpu2`（作业 `5475094`）取得的实测成果（BERT 在线 `4.027 s`、ResNet-20 在线 `5.642 s`）与两项关键实证结论：

- **实证 1（`sweep-q43-low.json`）**：`q43-real-only` 少数最差槽存在与幅值无关的 `~1.8e-4` 实部底噪尖峰，R19c 按 `rel_rms` 选到 `cap = 0.06` 令 `rel_max` 反弹至 `3.04e-3`（`k` 推至 `10`、`Σ 2^k` 增至 `6,860`）；而 **`A = 0.24` 是 `rel_max` 全局极小点（`1.186e-3`）**，相对 R19b 的 `0.48` 同步把 `rel_rms` 压低 **3.51×**、`rel_max` 压低 **1.66×**；
- **实证 2（R19c 轨迹与 `sweep-q50p25.json`）**：ResNet-20 仍有 `667` 次、BERT 仍有 `462` 次 `S68 → S40` 的 `Rescale` 紧接在 `rotatec + addcc` 规约链前；同时已构建内置的 `s2c-first-degree59-da2-q50p25` 具备 **`L30`（25 层可用 Q）** 与 **干净 24× 的虚部底噪（`3.88e-8`）**，且其 50 颗精确 Q 素数在 `L7..L30` 全部通过未修改 `make_rescale_normalization` 的两态尺标阶梯 **`S40 ↔ S50`**（`mul_cc` 交替降 2Q / 3Q，均耗 2.5 Q，把单次 Boot 可用乘深从 `q43` 的 5 次推到 **9 次 `mul_cc`/Boot**）。

本轮在**零底层库改动、零 C++ 重编（直接复用作业 `5475094` 上既有 `poseidon_s2c_plan_runner` 与 `hecate-opt`）、零权重与近似表改动**的前提下，完成三项通用能力与三组 A800 实测：

1. **BERT Layer 0（`q43-real-only`，`cap = 0.24` + 穿透 `rotatec` 惰性 `Rescale`）**：4 样本复用跑，冲击 **`R19D_BERT_TIER2_PASS`** 与 **`~3.4–3.7 s`** 在线耗时；
2. **ResNet-20 `q43-real-only`（`cap = 0.24` + 穿透 `rotatec` 惰性 `Rescale` + 直接旋转）**：满三元密钥预算档（`HW=32768`, `log₂(PQ)=1775.35`）在线与实部精度对照；
3. **ResNet-20 `q50p25` + `s2c_ladder`（`S40 ↔ S50` 两态尺标阶梯 + 实测 `rel_max` 最优 `cap` + 穿透 `rotatec` 惰性 `Rescale` + 直接旋转）**：研究档（`HW=192`，同手工版密钥重量）把 ResNet-20 Boot 从 **`88` 压回 `~38–48` 次**、实部误差大幅压回 `~1e-3` 量级并进一步压缩在线耗时。

---

## 一、改动范围与严格边界

- **允许新增与改动范围（全部默认参数向后兼容，不改变既有路径与旧测试行为）**：
  - 新增档案目录：`DSL/DSL_agent/scripts/pt_agent/compiler_profiles/poseidon_gpu32768_s2c_q50p25/{compiler-profile.json,operator-spec.json,communication-profile.json,moduli.json}`；
  - 规划、回放与导出：`DSL/DSL_agent/scripts/pt_agent/cost.py`、`DSL/DSL_agent/scripts/pt_agent/backends/refresh.py`、`DSL/DSL_agent/scripts/pt_agent/stage_plan.py`、`DSL/DSL_agent/scripts/pt_agent/plan.py`、`DSL/DSL_agent/scripts/pt_agent/export/package.py`、`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`、`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`、`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`、`DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`；
  - 新增评测与测试：`DSL/DSL_agent/scripts/pt_agent/experiments/r19d_tier2_and_resnet20_q50_eval.py`、`DSL/DSL_agent/scripts/pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py`；
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；结果与登记写入仓库外 `$PT_RESULTS/r19d/` 与 `$PT_RESULTS/registry.jsonl`。
- **严格不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`runners/poseidon_s2c_plan_runner.cpp`（直接复用已编译二进制）、既有 `compiler_profiles/`、冻结权重、冻结 `approximations.json`、数学容差（`1e-12 + 1e-12|ref|`）、CKKS 原容差（`1e-5 + 1e-4|ref|`）、BERT Tier-2 口径（留出 `rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）及任何既有测试断言。严禁重编任何 A800 底层库或运行器、使用随机输入校准、触碰 CIFAR `report`（`0..7999`）或 SST-2 `confirm / report`（`2000..3871`）、调用 DeepSeek API、改 SSH/网络、新建或取消 Slurm 作业、执行 `git commit / push / PR`。

---

## 二、阶段 1（Mac 纯 CPU）：`q50p25` 档案、两态尺标阶梯与 `rotatec` 惰性 `Rescale`

### 2.1 新档案 `poseidon_gpu32768_s2c_q50p25` 与 `cost.py`

1. 新建 `compiler_profiles/poseidon_gpu32768_s2c_q50p25/`：
   - `moduli.json`：写入 R19c `sweep-q50p25.json` 实测导出的精确 50 颗 `q_primes` 与 25 颗 `p_primes`；
   - `operator-spec.json`：`spec_format_version = 2`（不含 `context.rns_moduli`）、`target_id = "poseidon-ckks-gpu"`、`rescale_mode = "lazy"`、`context_id = "poseidon-ckks-gpu-65536-q50-s2c"`（严格匹配既有 `poseidon_s2c_plan_runner` 的 `context_id` 构造式）、`poly_degree = 65536`、`rns_moduli_log2` 为 50 颗精确 Q 素数的 `bit_length()`（9×32、22×30 在 `L0..L30` 及高区 19 颗）、`default_scale_log2 = 40`、`levels = {"lower_bound": 0, "upper_bound": 49}`、`operators.rescale.max_levels_per_op = 4`、`boot_profiles = [{"profile_id": "s2c-first-degree59-da2-q50p25", "implementation": "native", "input_level_min": 5, "input_level_max": 5, "input_components": 2, "output_level": 30, "output_scale_log2": 40, "output_components": 2, "host_requirements": {"needs_secret_key": false, "needs_host_compute": false}}]`；
   - `compiler-profile.json` 与 `communication-profile.json` 参照 `poseidon_gpu32768_s2c/` 配置（`bootstrap_single` 设为实测 `58,200 μs`，`levelUpperBound = 30`）。
2. `cost.py` 注册两条新档案（既有 `poseidon_gpu32768_s2c` 零改动）：
   - `POSEIDON_GPU32768_S2C_Q50P25_PROFILE = 'poseidon_gpu32768_s2c_q50p25'`：`input_level=30, boot_in_level=5, boot_out_level=30, mul_levels=3, mul_cp_levels=2, boot_align_drop=2, scale_mode='s2c_v4', default_scale_log2=40, boot_scale_log2=40, boot_range_cap=0.24`；
   - `POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE = 'poseidon_gpu32768_s2c_q50p25_ladder'`：同 `q50p25` 模数链与 `L30/S40`，`scale_mode='s2c_ladder', ladder_high_scale_log2=50, boot_range_cap=0.24`。

### 2.2 两态交替整数尺标阶梯 `scale_mode = 's2c_ladder'`（`stage_plan.py`、`backends/refresh.py`、`plan.py`、`export/*`）

为 `s2c_ladder` 定义**完全确定性、零启发搜索**的二态自动机 `(level, scale)`（`scale ∈ {40, 50}`，全部转移已在 `q50p25` `L7..L30` 经 `make_rescale_normalization` 验证 `error ≤ 5e-10`）：

1. **状态转移规则（`stage_plan.py`、`backends/refresh.py`、`poseidon_gpu_scale.py` 三处严格共用同一转移表）**：
   - `input` 与 `boot_out`：`(top, 40)`（`q50p25` 为 `(30, 40)`）；
   - `add_cc(a, b)` / `sub_cc(a, b)`：`L = min(a.level, b.level)`、`S = max(a.scale, b.scale)`（若一侧为 `S40`、一侧为 `S50`，对 `S40` 侧发 `encode(1.0, L, 10)` 后做 `mulcp` 抬升至 `(L, S50)`，**0 Q 损耗、精确整数 `× 1024`、零舍入误差**）；
   - `add_cp / sub_cp / rotate / negate`：保持 `(a.level, a.scale)`（`addcp` 按 `a.scale` 编码常量，0 Q 损耗）；
   - `mul_cp(a, const)`：按 `S_pt = 28` 编码常量，乘后得 `(L, a.scale + 28)`，经 `drop = 2` 归一回 `(L - 2, a.scale)`（要求 `L >= 7`；`S40` 走 `68 → 40`，`S50` 走 `78 → 50`，全程保持完整 28-bit 权重精度）；
   - `mul_cc(a, b)`：`L = min(a.level, b.level)`；
     - 若 `a.scale == 40 and b.scale == 40`：`S80 → drop 2Q → (L - 2, 50)`（要求 `L >= 7`，**仅耗 2 Q**）；
     - 其余组合（`(40, 50)`、`(50, 40)`、`(50, 50)`）：`S90` 或 `S100 → drop 3Q → (L - 3, 40)`（要求 `L >= 8`，**耗 3 Q 并复位至 `S40`**）；
   - **Pre-Boot 对齐（节点 `(L, S)`，衰减 `k`）**：
     - `S == 40` 且 `k == 0`：0 Q 损耗（要求 `L >= 5`），`modswitchc` 至 `L5` 后入 `Boot`；
     - `S == 40` 且 `k >= 1`（`k <= 28`）：`encode(2^-k, L, 28)` → `S68 → drop 2Q → (L - 2, 40)`（要求 `L >= 7`），`modswitchc` 至 `L5` 后入 `Boot`；
     - `S == 50`（无论 `k == 0` 或 `1 <= k <= 20`）：`encode(2^-k, L, 20)`（`k == 0` 时为精确 `1.0`）→ `S70 → drop 2Q → (L - 2, 40)`（要求 `L >= 7`），`modswitchc` 至 `L5` 后入 `Boot`；
     - Boot 后输出 `(top, 40)`，再按 `k` 次 `addcc` 翻倍恢复；
   - **图终输出对齐**：若图输出停在 `(L, 50)`，发 `encode(1.0, L, 20)` → `S70 → drop 2Q → (L - 2, 40)`（要求输出 `L >= 7`；若已在 `S40` 则要求 `L >= 5`），保证全部最终输出为精确整数 `S40`。
2. **规划、回放与审计接通**：
   - `stage_plan.py`：在 `simulate`、`stage_cut`（新增 `_stage_cut_s2c_ladder`，支持 `atten_noise_weight`）、`prune`、`candidates`、`select` 中完整支持 `scale_mode == 's2c_ladder'`，且 `best_end` 与 `simulate` 加权目标严格自洽；
   - `backends/refresh.py`：支持 `scale_mode == 's2c_ladder'` 的独立回放，记录每站 `boot_input_levels` 与 `boot_input_scales`（均须验证为 `5` 与 `40`）；
   - `export/gpu.py`、`export/package.py`、`plan.py`、`export/templates/trace_model.py`：`PoseidonGpuProfile` 扩展接受 `scale_mode in ('waterline', 'native', 's2c_v4', 's2c_q50p25', 's2c_ladder')`（`s2c_q50p25` 对应固定 `S40` 的 `q50p25` 档案，`s2c_ladder` 对应 `q50p25` 两态尺标阶梯），动态核对 `len(q_primes) == len(rns_moduli_log2)`；
   - `export/poseidon_gpu_boot.py`：`_S2C_PROFILE_IDS` 覆盖 `q43-dnum4-real-only` 与 `q50p25`，核对 `after['level'] == profile['output_level']`，且允许 `s2c_ladder` 的 `(20, 70, 40)` pre-Boot 对齐三元组（含 `k == 0` 时 `S50 → S40` 的单位缩放对齐）。

### 2.3 穿透 `rotatec` 与 `modswitchc` 的 S2C 惰性 `Rescale` 融合（`export/poseidon_gpu_scale.py`）

扩展 `plan_s2c_lazy_mulcp_reductions`（对 `scale_mode in ('s2c_v4', 's2c_ladder')` 均生效，默认 `s2c_lazy_rescale=False` 保持旧行为不变）：
- 在原有 `mul_cp` 叶节点（尺标 `S_prod = base_scale + 28 ∈ {68, 78}`）与 `{add, negate}` 内部节点基础上，**放行 `rotate`** 节点保留在同一延迟尺标 `S_prod`；
- 对于 `add(x, y)`，当两操作数均处于相同延迟尺标 `S_prod` 时，即使两支层号不同，也允许高支先做 `modswitchc` 对齐到 `L = min(x.level, y.level)` 后再做 `S_prod` 累加（校验进位余量 `S_prod + (t1 + t2 - 1).bit_length() + 1 < sum(log_q[:L+1])`）；
- **防无效抬层**：仅对实际减少 `Rescale` 次数（连通规约分量满足 `mulcp_deferred > lazy_roots`）的分量启用延迟；孤立的 `mul_cp → rotate` 链仍立即 `Rescale`，确保不把单枝 `rotate` 推高到更大层号。

---

## 三、阶段 2：定向单测（T1–T6）与 Mac 离线验证

### 3.1 定向单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py`（纯 CPU）

1. **T1（`q50p25` 档案与全层 `S40 ↔ S50` 归一化检验）**：验证 `poseidon_gpu32768_s2c_q50p25` 的 50 颗 Q / 25 颗 P 素数位宽与 `operator-spec.json` 一致，逐层验证 `L7..L30` 全部 `S40 ↔ S50` `mul_cc / mul_cp / pre-boot / output-align` 的 `make_rescale_normalization` 误差均 `≤ 1e-9`；
2. **T2（`s2c_ladder` 规划、回放与深度提升）**：在连续 9 次 `mul_cc` 与混合 `S40 + S50` `add_cc` 的合成图上验证：`q50p25` 固定 `S40` 需要 1 次 Boot，而 `s2c_ladder` 仅需 **0 次 Boot**；在更深合成图上验证 `stage_cut`、`prune`、`RefreshBackend` 独立回放、`emit`、`audit_plan` 与 `audit_runtime_plan_only` 全链一致，独立双精度回放最大差 `≤ 1e-12`；
3. **T3（穿透 `rotatec` 的惰性 `Rescale` 融合）**：对含 `mul_cp → rotate → add` 通道规约（模拟 `conv2d_mux` 与 BSGS giant-step）的迷你图，验证 `s2c_lazy_rescale=True` 相比仅融合 `{add, negate}` 进一步消去 `Rescale`、孤立 `mul_cp → rotate` 不被无效延迟、全部 Boot 层位与输出类型不变、理想回放最大差 `≤ 1e-12`；
4. **T4（`rel_max` 选参规则检验）**：用 R19c 真实 `sweep-q43-low.json` 数据检验确定性 `rel_max` 选参器精确选出 **`cap_selected = 0.24`**（绝不再选 `0.06`）；
5. **T5（`q50p25` 迷你包端到端发射与审计）**：验证 `repack_program(..., scale_mode='s2c_ladder', boot_range_cap=0.24)` 导出包通过 `trace_model.py --s2c-lazy-rescale` 与双审计；
6. **T6（全量既有回归 0 失败）**：复跑 `test_r19c`、`test_r19b`、`test_r19a`、`test_r18a`、`test_r17a`、`test_r16a`、`test_r15b`、`test_poseidon_gpu_repack`，全部 0 失败。

### 3.2 Mac 离线规划与对比（`r19d_tier2_and_resnet20_q50_eval.py --stage mac`）

1. **BERT Layer 0（`q43-real-only`，`cap = 0.24`，`atten_noise_weight ∈ {0.0, 0.02, 0.05}`）**：记录每组 `boots`、`sum_2^k`、留出峰值（要求 `≤ min(0.90, 1.35 * 0.24) = 0.324`）、穿透 `rotatec` 后的 `Rescale` 总数（对照 R19c 的 `844`）及理想回放差 `≤ 1e-12`；
2. **ResNet-20 三档对比（Mac 离线）**：
   - `q43` (`cap = 0.24`, `direct`, 穿透 `rotatec` 惰性 `Rescale`)；
   - `q50p25` 固定 `S40` (`cap ∈ {0.12, 0.18, 0.24}`, `atten_noise_weight ∈ {0.0, 0.02, 0.05}`, `direct`, 同步对比 eager 与穿透 `rotatec` 惰性 `Rescale`)；
   - `q50p25` + **`s2c_ladder`** (`cap ∈ {0.12, 0.18, 0.24}`, `atten_noise_weight ∈ {0.0, 0.02, 0.05}`, `direct`, 穿透 `rotatec` 惰性 `Rescale`)；
   核对 **`q50p25`（固定 `S40` 与 `s2c_ladder`）** 把 ResNet-20 Boot 从 `88` 压至 **`≤ 30` 次**（已实测压至 `23–24` 次，低于 R15b 的 `27` 次）、惰性融合相对同档 eager 严格消去 **`≥ 1,400` 次 `Rescale`**、独立理想回放差 **`≤ 1e-12`**；结果写入 `$PT_RESULTS/r19d/mac-summary.json`。

---

## 四、阶段 3（A800）：复用 `gpu2` 作业 `5475094` 全通实测（零重编任何二进制）

直接复用健康 `gpu2` 作业 `5475094` 与 `/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 中的既有 `poseidon_s2c_plan_runner` 和 `hecate-opt @ 5e91402`：

1. **步骤 3.1（快速双探针，约 6 分钟）**：
   - **最小 `s2c_ladder` 全链冒烟**：在 A800 上编译并运行 1 个包含 `S40*S40→drop2→S50`、`encode(1.0, S10)` 混合 `add_cc(S40, S50)`、`S50*S50→drop3→S40`、`S50` pre-Boot `S20→drop2→S40→Boot→L30/S40` 的最小 `q50p25` 图，验证 `hecate-opt` + `PlanVerifier` + `PoseidonGpuApi` 全通且最大复误差 `≤ 1e-3`（若 `hecate-opt` 拒绝无 `rescalec` 的 `S10` 抬升，记录精确日志并跳过 Arm 3b，照常完成 `q50p25` 向下扫描与 Arm 1 / Arm 2 / Arm 3a）；
   - **`q50p25` 向下幅值扫描 `sweep-q50p25-low.json`**：运行既有 `poseidon_s2c_plan_runner --amplitude-sweep sweep-q50p25-low.json --s2c-profile s2c-first-degree59-da2-q50p25`（覆盖 `A ∈ {0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48}`），按 **`rel_max` 极小点（10% 宽容带内取最大 `A`）** 选定 `cap_q50`（`q43` 直接复用 R19c `sweep-q43-low.json` 得 `cap_q43 = 0.24`，无需重扫）。
2. **步骤 3.2（Arm 1：BERT Layer 0，`q43-real-only`，`cap = 0.24`，穿透 `rotatec` 惰性 `Rescale`，4 样本多夹具复用）**：
   - 编译并双审计通过，单进程复用初始化跑通 `cal_0 / heldout_short / heldout_mid / heldout_long`，核验在线耗时、`Rescale` 降幅、全部实虚部精度与三项单列判定（Tier-2 / 原逐槽 / 安全）。
3. **步骤 3.3（Arm 2 / Arm 3a / Arm 3b：ResNet-20 `train:0` 三档对照实测）**：
   - **Arm 2（`q43-real-only`，`cap = 0.24`，满三元密钥 `HW=32768`，穿透 `rotatec` 惰性 `Rescale` + `direct` 旋转）**；
   - **Arm 3a（`q50p25` 固定 `S40`，`cap = cap_q50`，研究档 `HW=192`，`24` 次 Boot，穿透 `rotatec` 惰性 `Rescale` + `direct` 旋转，零 `S10` 抬升、更少 `Rescale`）**；
   - **Arm 3b（`q50p25` + `s2c_ladder`，`cap = cap_q50`，研究档 `HW=192`，`23` 次 Boot，穿透 `rotatec` 惰性 `Rescale` + `direct` 旋转）**（若 `q50p25` 下 `direct` 214 密钥超显存池，记录原因并回退 `naf_pow2` 标注差异；若步骤 3.1 的最小 `s2c_ladder` 冒烟因锁定编译器拒绝 `S10` 抬升而失败，仍继续完成 Arm 1、Arm 2 与 Arm 3a 并单列记录 `s2c_ladder` 冒烟结果）；
   - 各档均通过双审计并完成真机密文解码，记录 Boot 数、`Rescale / Rotate` 次数与提交耗时、在线总耗时、分类、`max_abs_real / max_abs_imag / J_real / J_imag` 与安全状态，汇总写入 `$PT_RESULTS/r19d/a800-summary.json`。

---

## 五、执行命令与阶段判定

```bash
# 1. Mac 阶段 1–2：定向单测、全量回归与 Mac 预检
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r19d_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19c_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r18a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r17a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

python3 -m pt_agent.experiments.r19d_tier2_and_resnet20_q50_eval --stage mac \
  --output "$PT_RESULTS/r19d"

# 2. A800 阶段 3：复用 gpu2 作业 5475094 与既有全部二进制（零重编）
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r19d_tier2_and_resnet20_q50_eval.py --stage a800 \
  --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r19d-tier2-q50
```

### 阶段判定

- **`R19D_FULL_PASS`**：T1–T6 与全部既有回归 0 失败；`q50p25` 向下扫描通过；**BERT Layer 0 达成 Tier-2 PASS**（留出 `rel_l2_real_all_tokens` 中位数 `≤ 0.001`、P95 `≤ 0.0025`、填充 `< 1e-5`）且在线 `< 4.0 s`；**ResNet-20 `q50p25`（固定 `S40` 或 `s2c_ladder`）将 Boot 压至 `≤ 30` 次**、分类为 `6` 且实部最大误差较 R19a/R19c 大幅下降（目标 `≤ 0.01`）；原逐槽容差与两档安全状态（`q43`: `HW=32768 / log₂(PQ)=1775.35`、`q50p25`: 研究档 `HW=192`，正式安全均单列 `NOT_MET`）如实单列。
- **`R19D_A800_COMPLETE_PARTIAL`**：三组 A800 真密文均完成解码与审计，若 BERT Tier-2 或 ResNet-20 实部仍留残余缺口，完整记录逐样本与逐算子定位证据。
- **`R19D_MAC_PASS_A800_DEFERRED`** / **`R19D_BLOCKED_*`**：Mac 通过而 A800 暂缓，或任一阶段（含 `s2c_ladder` 冒烟）违约停机保留现场。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、`q50p25` 向下幅值曲线与选定 `cap_q50`、BERT（R16a / R18a / R19b / R19c / R19d）与 ResNet-20（R15b / R19a / R19c / R19d `q43` / R19d `q50p25`）的完整 Boot / `Rescale` / `Rotate` / 在线耗时 / 实虚部精度对照表、与 spec 不一致之处及未完成项。

# R13b：Poseidon ResNet-20 GPU 直接槽级 L1 掩码与单图收口规格

本规格为 ResNet-20 单样本 `train:0` 实部误差压降的**最后一轮收口可执行规格**，可直接交付 Codex 按 `AGENTS.md` 实施。完成后无论触发 `STAGE_PASS`、`PARTIAL_REAL_FLOOR_REACHED` 或 `S1-CPU`，均归档证据、更新 `STATUS.md` 并封存单图 `train:0` 槽 2 调优线，转入 [R14-multisample-generalization-plan.md](R14-multisample-generalization-plan.md)。

---

## 一、项目背景与冻结边界

- **作用范围**：仅允许修改 `lhy-agent-dsl` 分支下的 `DSL/DSL_agent/scripts/pt_agent/`，新增测试写入 `DSL/DSL_agent/scripts/pt_agent/tests/`，文档仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **冻结对照**：无掩码 `v2` 为原始基线；冻结 52 点 `shared_orth` 产物 **C1** 为当前对照（新 A800 `87c49` 三对标准中位数：`J = J_real = 355.96`、`max_real = 0.02247`（槽 6）、`J_imag = 266.09`、在线耗时 `12.982 s`）。
- **不可变边界**：保留全部 **62 个 Boot 的逻辑位置、原始 Earth 源值与消费边**、冻结权重、近似系数、8192 槽布局、冻结样本 `train:0`、锁定工具链（Poseidon `f07a964`、CKKS Runtime `4829bff`、DaCapo `5e91402`、LLVM/MLIR `18.1.8`）、`N=16384` / `Q50/P8` GPU 配置、原生 Boot 档案（`poseidon-gpu-degree58-da2-scale45`，输入 `L4–L49`，输出 `L22/S45`）、原逐槽容差（实部 `1e-5 + 1e-4·|ref|`，虚部 `1e-5`，覆盖 8192 槽）以及直连 A800 `87c49`（Slurm 申请为 `0`）。
- **数据隔离**：严禁把任何密文观测结果回传给候选生成、站点排序或掩码优化；严禁触碰 CIFAR 确认集 `[8000, 9000)` 与报告测试集 `[0, 8000)`；严禁未经批准的安装、下载、改权重、改后端/编译器/profile/密钥、`git commit` / `push` / PR。
- **阶段门控**：本规格分 **阶段 A（纯 CPU 规划与冻结）** 与 **阶段 B（发射、审计与配对接线）**。仅在阶段 A 成功冻结至少 1 个候选 `C2` 后，才允许启动阶段 B 施工、编译与 A800 运行。

---

## 二、阶段 A：求解器多步长修复、Step 0D 诊断与 CPU-2 双轨门控

阶段 A 仅修改 `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_search.py` 与 `DSL/DSL_agent/scripts/pt_agent/tests/test_r13_l1_mask_control.py`。

### 2.1 `_build_slot_l1_mask` 多步长交换修复

保留 `build_slot_l1_orthogonal_mask` 外部签名与既有 $L_1$ 目标函数（槽级 $U_{\text{re}}^{\text{dc}}$、$U_{\text{abs}}^{\text{dc}}$、$U_{\text{imag}}^{\text{dc}}$ 无量纲对齐 + $\lambda_{\text{im}} = 0.50$、$\lambda_{\text{avg}} = 0.25$ + 死区激活居中项 $\tau_{\text{act}} = 0.025$，严禁读取合成空间噪声向量 `z_s`），按以下精确规则修订局部交换与全槽扫描循环（兼顾大步长防过冲与细粒度全槽覆盖）：

1. **默认参数**：`sweeps = 24`、`block_size = 256`、`max_refreshes_per_sweep = None`（`None` 时按全 4096 对计算分块数 `ceil(4096 / block_size) = 16`；显式传入正整数时限制单轮最多刷新块数）。
2. **多步长三候选配对**（解决粗块大范数槽硬配对跨过 $L_1$ 折点过冲）：
   - 每块按精确次梯度 $d = \partial \mathcal{L} / \partial m$ 对当前轮尚未处理的正槽集 `positive` 降序稳定排序、负槽集 `negative` 升序稳定排序；记 `n_neg = len(negative)`、`count = min(block_size, len(positive), n_neg)`。
   - 顺次遍历 `k = 0 .. count - 1`，取 `i = positive[k]`：
     - 若 `derivative is not None` 且 `derivative[i] - derivative[negative[k]] <= 0.0`，结束本块；
     - 构造确定性 3 候选负槽列表 `partners = (negative[k], negative[(k + n_neg // 4) % n_neg], negative[(k + n_neg // 2) % n_neg])`（保序去重，跳过 `not remaining[j]` 的负槽）；
     - 依次试探每个 `j in partners`：计算 `trial = projection + 2.0 * (columns[j] - columns[i])`、`act_trial = activation + 2.0 * (act_cols[j] - act_cols[i])`、`score = energy(trial, act_trial)`；遇到首个满足 `score < best` 的 `j` 即接受翻转，更新 `mask[i], mask[j] = -1.0, 1.0`、`projection, activation, best = trial, act_trial, score`，立即置 `remaining[i] = remaining[j] = False`，随后进入下一 `k`。
3. **保留全 4096 槽粗到细逐块推进（不因粗块 0 接受而提前中止整轮）**：
   - 每轮从 `remaining = np.ones(len(mask), dtype=bool)` 开始，顺序推进全部分块 `range(blocks)`（`blocks = ceil(4096 / block_size)`，若传入 `max_refreshes_per_sweep` 则取两者较小值）；
   - 若本块 `exchange(positive, negative, derivative)` 接受数为 `0`，执行 1 次移位补配 `exchange(positive, np.roll(negative, sweep + 1), derivative=None)`；
   - **无论本块接受数是否为 `0`，均不提前 `break` 出整轮**，而是标记 `remaining[positive[:block_size]] = False` 与 `remaining[negative[:block_size]] = False`，使后续分块完整扫描全部中等与细步长槽位（下轮开头重置 `remaining`，先前未翻转的粗步长槽会在新残差下重新参与竞选）；
   - 仅在连续 2 轮**整轮**总接受数为 `0` 或 `best == 0.0` 时提前收敛。

### 2.2 D3 精确分解与 Step 0D 唯一放行门（纯 CPU `≤ 20 s`）

沿用已落地通过测试的 D3 逐站／逐槽精确重构分解：

$$d_{s,j} = \langle g_{s,j},\; m_s \odot r_{s,\text{dc}}\rangle,\quad z_{s,j} = \langle g_{s,j},\; m_s \odot r_{s,\text{sp}}\rangle,\quad \Delta_{s,j} = |d_{s,j}| + |z_{s,j}| - |d_{s,j} + z_{s,j}| \ge 0$$
$$T_j^{\text{tri}} = D_j^{\text{unm}} + D_j^{\text{mask}} + Z_j^{\text{fixed}},\quad A_j = \sum_{s \in B}|d_{s,j} + z_{s,j}| = T_j^{\text{tri}} - \Delta_j$$
$$U_{\text{re}} = \max_{0 \le j < 10}\frac{A_j}{\text{tol}_j},\qquad U_{\text{abs}} = \max_{0 \le j < 10} A_j$$

- 保留 R12 合并口径 $U_{\text{re}}, U_{\text{abs}}$ 为唯一验收值，逐站重构误差 `≤ 1e-15`、逐槽重构误差 `≤ 1e-12`，分栏记录固定种子空间投影和 `spatial_fixed_l1`、理论空间期望和 `spatial_expected_l1`、未掩码严格下界 `provable_unmasked_fixed_floor`、同掩码反三角下界 `provable_same_mask_reverse_tri_lower` 与零 DC 期望参考 `zero_dc_expected_reference`。
- **Step 0D 唯一放行表**（仅限固定 `greedy_52` 上 5 个新直接 $L_1$ 候选：`d2_shared_l1_cold_act0`、`d2_shared_l1_cold_act1`、`d2_shared_l1_warm_act1`、`d2_dual_l1_cold_act0`、`d2_dual_l1_warm_act1`，每个候选必须在**同一掩码与站点集**上同时满足 $U_{\text{re}} \le 0.70\,U_{\text{re}}(\text{C1})$ 且 $U_{\text{abs}} \le 0.45\,U_{\text{abs}}(\text{C1})$）：
  - 两族均有通过 → `status = "PASS_BOTH"`、`proceed_to_cpu2 = True`；
  - 仅 `shared_l1` 通过 → `status = "PASS_SINGLE_ONLY"`、`proceed_to_cpu2 = True`；
  - 仅 `dual_group_l1` 通过 → `status = "PASS_DUAL_ONLY"`、`proceed_to_cpu2 = True`；
  - 均未通过 → `status = "S1-DIAG-INF"`、`proceed_to_cpu2 = False`（立即停机）；
  - 超 `20.0 s` 未完成 → `status = "S1-DIAG-TIMEOUT"`、`proceed_to_cpu2 = False`（立即停机）。

### 2.3 CPU-2 12 候选池与 `normalized_real vs C1` 双轨门控（纯 CPU `≤ 300 s`）

- **12 候选确定性池**（`|S| ≤ 52`，均通过 `verify_joint_level_plan`）：
  - `shared_l1`（8 项）：`S_52` 测 `{checkerboard, warm_c1} × {λ_act=0.0, λ_act=1.0}`（4 项）；`S_48` 与 `S_44` 各测 `{checkerboard, warm_c1} × {λ_act=1.0}`（4 项）；
  - `dual_group_l1`（4 项，静态拓扑分组 `Group A: node ≤ 13861`、`Group B: node > 13861`）：`S_52` 与 `S_48` 各测 `{(checkerboard, λ_act=0.0), (warm_c1, λ_act=1.0)}`（4 项）。
- **沿用不变的全部 R12 门控项**：
  1. 双无符号上界：`U_re <= 0.70 * U_re(C1)` 且 `U_abs <= 0.45 * U_abs(C1)`；
  2. 绝对实部：三模式均满足 `p95_max_real <= 0.45 * C1` 且 `absolute_wins >= 58/64`；
  3. 对无掩码基线胜率：三模式均满足 `base_wins >= 60/64`；
  4. 虚部同步不回退：三模式均满足 `p95_J_imag <= 1.05 * C1` 且 `median_J_imag <= 1.05 * C1`；
  5. 逐槽防迁移：三模式全 10 槽满足 $q_{95}(\text{cand}, m, j) \le \max(1.15\,q_{95}(\text{C1}, m, j),\; 0.25\,\mathrm{Q95}(J_{\text{real}}, \text{C1}, m))$，填充槽 `10..8191` 实虚均 `< 1e-5`；
  6. 抵消比与同口径前三站点剔除：`cancellation` 与 `non_top3`（同步置零前三后 `new <= min(0.50 * base, 1.05 * C1)` 且 `wins >= 58/64`）原样沿用。
- **修订后的 `normalized_real vs C1` 双轨检查**（两轨须同时通过）：
  - **轨道一（纯 DC 严格 `≥ 58/64` 胜，三模式全检）**：对剥离 `5e-6` 空间噪声的纯 DC 残差 $r_s^{\text{dc}} = \sigma_{r,\text{dc}}^{(2)}(s)\,\mathbf{1}$（按各站掩码相乘），在三套 64 次符号序列 `signs[m]` 上计算线性 `J_real_dc`，要求每套模式同时满足：
    $$\mathrm{Q95}(J_{\text{real}}^{\text{dc}}, \text{cand}, m) \le 0.50 \times \mathrm{Q95}(J_{\text{real}}^{\text{dc}}, \text{C1}, m) \quad\text{且}\quad \text{dc\_real\_wins}(m) \ge 58$$
  - **轨道二（含空间底噪完整回放尾部分位与高尾部胜率）**：动态计算 $\sigma_{\text{sp},2} = 5.0\times 10^{-6}\sqrt{\sum_{s=1}^{62}\|g_{s,2}\|_2^2} / \text{tol}_2$ 与 $q_{95,\text{sp}} = 1.96\,\sigma_{\text{sp},2}$，令高误差子集 $T_m = \{t : J_{\text{real}}(\text{C1}, m, t) \ge 150.0\}$、$n_{\text{tail}} = |T_m|$、$w_{\text{tail}} = |\{t \in T_m : J_{\text{real}}(\text{cand}, m, t) < J_{\text{real}}(\text{C1}, m, t)\}|$：
    - `P-Indep` 与 `P-Block-block`：`p95_J_real(cand, m) <= 0.65 * p95_J_real(C1, m)`、`real_wins >= 42`，且若 `n_tail > 0` 要求 `w_tail / n_tail >= 0.80`（若 `n_tail == 0` 则改要求 `median_J_real(cand, m) <= 1.65 * sigma_sp_2`）；
    - `P-Block-stage`：`p95_J_real(cand, m) <= max(0.65 * p95_J_real(C1, m), 1.65 * q95_sp_floor)`、`kappa_re_worst_median(cand, m) <= 4.0`，且若 `n_tail >= 8` 要求 `w_tail / n_tail >= 0.85`（若 `n_tail < 8` 则要求 `median_J_real(cand, m) <= 1.65 * sigma_sp_2`）。
- **决赛名额与冻结**：在通过 `bounds`、`slot_migration`、`padding` 与轨道一的候选中，优先通过全部线性检查者，按三模式最差综合比排序，最多选 1 个 `shared_l1` + 1 个 `dual_group_l1`（总数 `≤ 2`，第 2 名受剩余 `≥ 115 s` 保护）进入完整 8192 槽复数非线性回放与 `non_top3` 复核；仅完整回放全过者写入 `frozen-candidate.json`（`schema_version: 2`）。若 0 个冻结，触发 `S1-CPU` 停机并交付 `min_gap_summary`，结束单图调优。

---

## 三、阶段 B：`schema_version: 2` 接线与严格施工顺序（仅在阶段 A 冻结 C2 后实施）

按以下依赖顺序依次改动四个 Agent 文件：

### 3.1 `poseidon_gpu_boot.py`
- 新增 `normalize_real_mask_plan(real_mask_plan, slots=8192)`：
  - 兼容历史单 `mask` C1（`schema_version` 缺省或为 `1`，含 `'mask'` 且无 `'mask_groups'`，自动包装为单组 `group_id='shared'`）；
  - 支持 `schema_version == 2`（必填：`schema_version`、`family ∈ {'shared_l1','dual_group_l1','shared_orth_v2','dual_group_orth'}`、`sites`、`mask_groups`、`physical_changes`、`cpu_metrics_vs_c1`；发射后 `real-mask-plan.json` 必填 62 站字符串键 `baseline_input_levels`）；
  - 强校验：禁止同时提供或同时缺少 `'mask'` 与 `'mask_groups'`；`group_id` 非空唯一；组数与 `family` 匹配（单掩码 `1` 组 `'shared'`，双分组 `2` 组 `'a'`/`'b'`）；各组站点非空、组内无重、组间互斥、并集等于顶层 `sites`；每组掩码长 `slots`、元素仅含 `±1.0` 且精确平衡。
- 更新 `audit_plan`、`_audit_masks(..., expected_masks_by_site=None, max_encode_error=1e-6)` 与 `audit_compile`：
  - `_audit_masks` 逐站比对 `pre`/`post` 载荷与 `expected_masks_by_site[node]`；`_mask_encoding_error` 缓存键改为 `(content_id, scale)`（防不同组同尺度缓存串扰）；`schema_version == 2` 强制要求 `error <= 5e-7`（v1 沿用 `1e-6`）；
  - 保留 62 Boot `earth_input`/`earth_consumers`、专属输入边前乘、原生输出扇出前复原、实际 `q[L]` Rescale、`drop <= 1 + int(node in mask_wrappers)`、`level >= 4` 审计；
  - `audit_compile` 补全输出 `mask_family`、`mask_group_count`、`mask_group_balance_sums`、`mask_balance_sum` 与逐站 `mask_group_id`。

### 3.2 `poseidon_gpu_scale.py`
- 更新 `_Emitter.__init__(..., mask_groups=None)` 与 `emit(..., mask_groups=None)`：
  - 传入 `mask_groups` 时禁止与 `boot_slot_mask=True` 或 `mask_vector is not None` 并用；
  - 单组 `'shared'` 常量名保持 `'poseidon_boot_slot_mask'`（与历史 C1 兼容）；多组常量名为 `f'poseidon_boot_slot_mask_{group_id}'`（`'poseidon_boot_slot_mask_a'`、`'poseidon_boot_slot_mask_b'`），同组站点共享同一常量句柄；
  - `mask_for_boot(identity)` 按 `site_mask_map[identity]` 返回对应 `(name, mask)`。

### 3.3 `export/templates/trace_model.py`
- `--plan-real-candidate` 分支调用 `normalize_real_mask_plan(real_mask, config['slots'])` 同时支持 v1 C1 与 v2 C2；
- 以字符串键 `{str(site): int(row['input_level'])}` 写入 `baseline_input_levels` 到 `real-mask-plan.json`；
- 为 `agent_boot_trace.json` 中启用站置 `row['slot_mask'] = True`（多组时加写 `row['mask_group_id']`）；
- 向 `emit(...)` 传入 `mask_groups=normalized['mask_groups']`。

### 3.4 `poseidon_gpu_fixture.py`
- `compare_compiled_plans` 的 `summarize` 补全 `mul_cp_calls = counts['mul_cp']` 与 `mod_switch_calls = counts['mod_switch']`；
- 新增 `check_compiled_op_budget(comparison, candidate_audit, *, family)`：以冻结 C1 为 `baseline` 核对 `len(masked_boot_sites) <= 52`、`delta['mul_cp_calls'] <= 0`、`delta['rescale_calls'] <= 0`、`delta['rescale_prime_drops'] <= 0`、`delta['native_boot_calls'] == 0`、`delta['plaintext_preparation_calls'] <= (0 if family in ('shared_orth', 'shared_orth_v2', 'shared_l1') else 16)`；
- 新增 `classify_standard_run(run_record, *, max_external_vram_growth_mib=512.0, min_free_vram_mib=40960.0, max_external_gpu_util_pct=5.0)` 分离三态：
  1. `execution_completed`：`runner_exit in (0, 1)`、`stage == 'complete'`、`native_boot_calls == 62`、`decoded_complete is True`、三种计时均为有限正数；
  2. `original_tolerance_passed`：`bool(run_record['passed'])`（独立 `J ≤ 1` 判定，绝不触发重试）；
  3. `clean`：`execution_completed` 且外部显存波动 `≤ 512 MiB`、启动前外部 SM 利用率 `≤ 5%`（缺 PID 明细时回退查 `gpu_before.memory_free_mib >= 40960`、前后空闲漂移 `≤ 512 MiB`、`gpu_before.utilization_percent <= 5`）；
  4. `needs_retry = not execution_completed or not clean`（完整洁净但 `J > 1` 退出码 `1` 时明确判 `needs_retry = False`）。
- 扩展 `summarize_paired_runs(..., mode='legacy', max_real_factor=.35, j_real_factor=.50, j_imag_factor=1.05, online_latency_factor=1.03, partial_j_real_upper=.75, failed_attempts=None)`：`mode='legacy'` 保持完全向后兼容；`mode='r12_real_first_imag_tracked'` 强校验配对全部洁净，独立报告 `stage_verdict`（`"STAGE_PASS"` / `"PARTIAL_REAL_FLOOR_REACHED"` / `"STAGE_FAIL"`）、`needs_more_pairs`、`failed_attempts_summary`、独立 `original_tolerance_passed` 与独立 `security_admission = "NOT_MET (diagnostic_profile)"`。

---

## 四、编译审计、A800 验证与三栏独立判定

1. **编译与双对照审计（vs Base 与 vs C1）**：
   - 白名单零漂移、62 Boot 合同一致、56 个 `v2` 归约系数逐项一致、掩码编码最大差 `≤ 5e-7`、8192 槽独立理想回放最大绝对差 `= 0`、`check_compiled_op_budget` 通过；任一项失败触发 `S2-Audit` 停机。
2. **Step 4 新 A800（`87c49`）单次观测**：
   - 核对 `62` 次设备原生 Boot；全部启用站通过两段式 `local_real_gate`（重点核查 `22616 ≤ 6e-5`）；三套 64 次实测符号扰动相对基线均 `≥ 60/64` 胜且 `Q95(J) ≤ 0.25×Base`，相对 C1 满足 `Q95(J_real) ≤ 1.00×C1` 且 `Q95(max_real) ≤ 0.50×C1`；否则触发 `S3-Step4` 停机。
3. **Step 5 新 A800（`87c49`）标准 runner 串行交错配对（对照冻结 C1）**：
   - 首轮 3 对：`C1_1 → C2_1 → C2_2 → C1_2 → C1_3 → C2_3`；仅在边界区（`0.40 < median(J_real 比值) ≤ 0.65`，或 `J_real` 仅 `2/3` 胜且 `max_real ≤ 0.35×C1`）追加 2 对 `C2_4 → C1_4 → C1_5 → C2_5`；
   - 重试上限：单次因非完成或外部争用重试至多 `2` 次，整批至多 `4` 次，所有重试写入 `failed-attempts/`；四类计时分账报告（洁净在线、RuntimePlan、进程入口至全部解码、失败重试）。
4. **三栏独立最终判定**：
   - **第一栏（阶段目标，实部优先、虚部同步追踪）**：
     - `STAGE_PASS`：`median(max_real) ≤ 0.35×C1`、`median(J_real) ≤ 0.50×C1`、`median(J_imag) ≤ 1.05×C1`、`median(J) ≤ C1`、`median(online) ≤ 1.03×C1`（目标 `≤ 1.00×C1`），且 3 对 `J_real`/`max_real` 全胜并 `max(max_real_C2) < min(max_real_C1)`（5 对时 `J_real ≥ 4/5` 胜且 `max_real 5/5` 胜）；
     - `PARTIAL_REAL_FLOOR_REACHED`：`max_real ≤ 0.35×C1`、`J_imag ≤ 1.05×C1`、`J ≤ C1`、`online ≤ 1.03×C1` 且 `0.50×C1 < median(J_real) ≤ 0.75×C1`（`max_real` 全胜）；
     - 其余判 `STAGE_FAIL`。
   - **第二栏（原逐槽容差，独立报告）**：全部 8192 槽 `J ≤ 1.0`（实部 `1e-5 + 1e-4·|ref|`，虚部 `1e-5`），独立报 `PASS / FAIL`。
   - **第三栏（正式安全准入，独立报告）**：`N=16384`、`Q50/P8` 共 `1740` 位超 `tc128`（`438` 位）且全零诊断主密钥，独立报 **`NOT_MET (diagnostic_profile)`**。

---

## 五、定向单测清单与严格执行命令

在 `DSL/DSL_agent/scripts/pt_agent/tests/test_r13_l1_mask_control.py` 覆盖以下全部单测：
- **A 段新增（2 项，叠加已有 8 项）**：
  1. `test_slot_l1_multistep_avoids_overshoot_and_improves_dc_l1`；
  2. `test_r13b_normalized_real_gate_rejects_old_finalist_and_enforces_dc_58_wins`（验证原 R13 决赛分位数 `250.19 / 269.30 / 245.53` 仍被拒绝，验证 `dc_real_wins = 57/64`、高尾部胜率不足及 `n_tail == 0 / < 8` 边界分支）。
- **B 段新增（3 项，仅在冻结 C2 后补齐）**：
  3. `test_normalize_mask_plan_v1_compat_and_v2_invariants`；
  4. `test_dual_group_emit_and_audit_roundtrip_and_scale_cache`（含同尺度不同组编码误差缓存防串扰与历史 C1 兼容回归）；
  5. `test_op_budget_and_clean_run_exit1_regression`（含完整洁净但 `J > 1` 退出码 `1` 不重试回归及 `r12_real_first_imag_tracked` 三种阶段判决）。

```bash
# 1. 阶段 A 单测与回归
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r13_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r12_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r11b_*.py'

# 2. Step 0D（≤ 20 s）→ CPU-2（≤ 300 s，≤ 12 候选，≤ 2 完整非线性决赛）→ $PT_RESULTS/r13b/
#    若触发 S1-DIAG-INF / S1-DIAG-TIMEOUT / S1-CPU：停机交付诊断与 min_gap_summary，更新 STATUS.md 并封存单图调优。

# 3. 阶段 B 接线（poseidon_gpu_boot → poseidon_gpu_scale → trace_model → poseidon_gpu_fixture）
#    补齐 B 段单测并重跑全部 test_r13_* / test_r12_* / test_r11b_* 测试。

# 4. 编译与双对照审计 → Step 4 新卡单次观测 → Step 5 新卡标准 runner 交错配对 → 登记 $PT_RESULTS/registry.jsonl
#    完成后原地更新 STATUS.md 并封存单图 train:0 调优线。
```

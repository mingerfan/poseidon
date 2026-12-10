# R14b：多样本 Gram-SVD（K=24）与 `C3-multi` 20 图整网验收执行规格

本规格承接 [R14a-multisample-eval-and-calibration.md](R14a-multisample-eval-and-calibration.md) 已完成的 **Part 1**（新 A800 `87c49` 上 40 次洁净密文运行，0 重试：`Base` 与 `C1` 在 `val20` 上均 `20/20` 分类正确且与独立参考 `20/20` 一致，`C1` 将 `rel_range_max_real` 中位数压低 `76.5%` 至 `7.54e-4`、`rel_l2_real` 压低 `80.3%` 至 `1.26e-3`、`legacy_J_real` 中位数从 `437.74` 压至 `26.17`，在线耗时 `12.814 s` 零开销），**直接复用 Part 1 的 40 次实测基线，不重复执行 Part 1**。

本轮仅修正 R14a Part 2 暴露的三处精确定位问题，完成 `C3-multi` 的 CPU-2 冻结、阶段 B `schema_version: 2` 接线、编译双审计、单图局部核查与 `val20` 同卡 Tier-2 整网验收。

---

## 一、冻结边界与数据纪律（全部沿用 R14a）

- **改动范围**：仅修改 `lhy-agent-dsl` 分支的 `DSL/DSL_agent/scripts/pt_agent/`，测试写入 `DSL/DSL_agent/scripts/pt_agent/tests/`，状态仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **不变边界**：冻结 ResNet-20 权重、近似系数、8192 槽布局、全部 **62 个 Boot 的逻辑位置、原始 Earth 源值与消费边**、锁定工具链、`N=16384` / `Q50/P8` GPU 配置、原生 Boot 档案（输入 `L4–L49`，输出 `L22/S45`）、直连 A800 `87c49`（Slurm 为 `0`）。
- **数据隔离**：
  - `cal10`（CIFAR `train` 10 类各第 1 张，索引 `[0, 1, 3, 4, 6, 7, 8, 9, 27, 29]`）**仅用于纯明文校准**（可直接复用已缓存的 `r14a_cal10_cache.npz`）；
  - `val20`（CIFAR `test[9000:10000]` 10 类各前 2 张）**仅用于最终密文泛化评测**，绝不回传给候选生成、排序或掩码优化；
  - 严禁读取确认集 `test[8000:9000)` 与报告测试集 `test[0:8000)`；严禁未经批准的安装、下载、改权重、改后端/编译器/profile/密钥、`git commit` / `push` / PR。

---

## 二、Part 2 阶段 A 修订（仅改 `poseidon_gpu_search.py` 与阶段 A 单测）

### 2.1 泛化 `build_slot_l1_orthogonal_mask` 至任意通道数 `K` 并提升 Gram-SVD 秩至 `K = 24`

R14a 实测显示 62 站 Gram-SVD 仅耗时 `0.065 s`，总 CPU-2 仅 `37.02 s`（远低于 `300 s`），但 `K = 10` 截断丢弃了约 `40%–45%` 的 10 图梯度能量（如 Boot `224` 第 10 特征值仍为 `14.8`，占第 1 特征值 `76.2` 的 `19.4%`），导致 `dual_group_l1_multi_52_warm_c1` 的 `U_rel_med` 仅差 `2.4%`（`0.003112` vs `0.003038`）。修订如下：

1. **移除 `_build_slot_l1_mask` 的 `10` 通道硬编码**：
   - 将原 `tolerance.shape != (10,)`、`rows.shape != (len(sites), 10, 8192)`、`np.zeros(10)`、`np.full(10, ...)`、`reshape(len(sites), 10)` 与 `focus = np.full((3, 10), lambda_avg / 10.)` 全部改为动态通道数 `k_channels = len(tolerance)`（`k_channels >= 1`）；
   - 当输入为 `10` 通道时与既有全部 `test_r13_*` / `test_r12_*` 数值行为 100% 一致；同时直接为 R14-M2 的高维模型泛化铺平接口。
2. **提升 `plan_multisample_mask_candidate` 的 Gram-SVD 秩**：
   - 默认参数新增 `svd_rank = 24`（要求 `1 <= svd_rank <= n_images * n_logits`）；对每个站点取 `100 × 100` Gram 矩阵 $G_s = M_s M_s^T$ 的前 `24` 个最大非负特征值与特征向量生成 $V_s \in \mathbb{R}^{24 \times 8192}$，以 `tolerance = np.ones(svd_rank)` 传入 `build_slot_l1_orthogonal_mask`（多步长三候选、`sweeps = 24`、`block_size = 256`、`λ_act = 1.0`、`τ_act = 0.025`）。
   - 记录每个站点前 `svd_rank` 个特征值占总迹的能量占比 `gram_svd_explained_variance_ratio`（预期中位数 `≥ 0.80`）。
3. **保持 8 候选确定性搜索池与拓扑双分组不变**：
   - `shared_l1_multi`（4 项：`{S_52_cal, S_48_cal} × {checkerboard, warm_c1}`）；
   - `dual_group_l1_multi`（4 项：`{S_52_cal, S_48_cal} × {checkerboard, warm_c1}`，按 Boot `ordinal` 中位数静态拆分为 `'a'`/`'b'` 两组，零节点 ID 硬编码）。

### 2.2 修订多图 CPU-2 门控的两处失真条款（保留全部无符号上界与对 `C1` 严格压降）

全部 `U_rel_max <= min(0.25*Base, 0.75*C1)`、`U_rel_med <= min(0.25*Base, 0.75*C1)`、三模式 `base_wins_mean >= 60/64`、三模式对 `C1` 的 `med_p95 <= 0.65*C1`、`max_p95 <= 0.80*C1`、`imag <= 1.05*C1`、填充槽 `< 1e-5` 及 10 图 × 16 抽样完整非线性回放 + `non_top3` 复核**全部原样保留**；仅修正两处导致合理多图候选误杀的口径：

1. **逐图不退化基线校准（消除 `C1` 在 `train:0` 单图过拟合陷阱）**：
   R14a 实测证实 `C1` 在 `cal10[0]`（即 `train:0`）因单图过拟合呈现 `0.00083`，仅为 `C1` 在其余 9 类中位数 `0.00256` 的三分之一。将逐图不退化判据修订为对全部 10 张校准图 $n \in \{0..9\}$ 与三套模式 $m$ 满足：
   $$q_{95}^{(n)}(\text{cand}, m) \le \max\!\Big(1.15\,q_{95}^{(n)}(\text{C1}, m),\;\; 0.75\,\operatorname{median}_{0 \le k < 10} q_{95}^{(k)}(\text{C1}, m)\Big)$$
   （任意单图仍不得高于 `C1` 10 图中位数的 `0.75` 倍，亦不得相对高误差单图回退超过 `15%`。）
2. **对无掩码 `Base` 的分模式 `Q95` 参考（消除 `P-Block-stage` 基线组内自相消失真）**：
   R14a 实测显示未掩码 `Base` 在 `P-Block-stage` 因跨站异号自相消使中位 `Q95` 从 `0.00717` 跌至 `0.00401`（`0.25×` 逼近空间底噪）。修订为三套模式均须同时满足：
   - 相对独立无抵消基线：`med_p95(cand, m) <= 0.25 * med_p95(Base, 'P-Indep')`；
   - 相对同模式基线：`med_p95(cand, m) <= 0.50 * med_p95(Base, m)`（`P-Indep` 下两式合并仍严格为 `≤ 0.25 * Base`）；
   - 同模式平均胜率维持 `base_wins_mean >= 60/64` 不变。
3. **决赛入围与预算**：
   - 在通过 `bounds`（`U_rel_max` 与 `U_rel_med`）的候选中，优先通过全部线性模式检查者，按 `(U_rel_med, U_rel_max, len(sites), family)` 排序，最多取 1 个 `shared_l1_multi` + 1 个 `dual_group_l1_multi`（总数 `≤ 2`，总 CPU 预算 `≤ 300 s`，第 2 名受剩余 `≥ 115 s` 保护）进入 10 图 × 16 抽样完整 8192 槽复数非线性回放与逐图 `non_top3` 复核；仅完整复核全过者冻结为 `frozen-c3-multi.json`（`schema_version: 2`）。

---

## 三、阶段 B：`schema_version: 2` 接线、编译双审计与 `val20` 同卡实测（仅在阶段 A 冻结后执行）

1. **四文件按依赖顺序接线**（沿用 [R13b-gpu-l1-mask-closeout.md](R13b-gpu-l1-mask-closeout.md) 第三节与 [R14a-multisample-eval-and-calibration.md](R14a-multisample-eval-and-calibration.md) §4.2 的完整契约）：
   - `poseidon_gpu_boot.py`：`normalize_real_mask_plan`（支持 v1 C1 与 v2 `shared_l1_multi` / `dual_group_l1_multi` / `shared_l1` / `dual_group_l1`，严格校验组间互斥、覆盖、平衡与 `baseline_input_levels`）、`_audit_masks` `(content_id, scale)` 缓存防碰撞与 `error <= 5e-7`；
   - `poseidon_gpu_scale.py`：`_Emitter` 与 `emit` 接入 `mask_groups`（单组 `'shared'` 保留 `'poseidon_boot_slot_mask'`，多组发射 `'poseidon_boot_slot_mask_a'` / `'poseidon_boot_slot_mask_b'`）；
   - `export/templates/trace_model.py`：`--plan-real-candidate` 接入 `normalize_real_mask_plan`、写字符串键 `baseline_input_levels` 与 `mask_group_id`；
   - `poseidon_gpu_fixture.py`：补齐 `mul_cp_calls` / `mod_switch_calls`、`check_compiled_op_budget`、`classify_standard_run`（三态分离，`runner_exit == 1` 完整洁净不重试）及 `summarize_multisample_validation`。
2. **编译双对照审计（vs Base 与 vs C1）**：
   - 核对 62 Boot 合同、56 个 `v2` 归约系数、掩码编码差 `≤ 5e-7`、8192 槽独立理想回放差 `= 0`、`check_compiled_op_budget`（`|S| ≤ 52`、`ΔMulCP ≤ 0`、`ΔRescale ≤ 0`、`Δnative_boot = 0`、单/双掩码 `Δplaintext_prep ≤ 0 / +16`）；失败则触发 `S2-Audit` 停机。
3. **单图局部核查（`cal10` 首图 `train:0`，1 次 A800 观测）**：
   - 核对 `62` 次设备原生 Boot、全部启用站通过两段式 `local_real_gate`（含 `22616 ≤ 6e-5`）；失败则触发 `S3-Step4` 停机。
4. **`val20` 同卡标准密文实测（新 A800 `87c49`，复用 Part 1 的 `Base` 与 `C1` 洁净结果）**：
   - 先对 `val20` 前 3 图（索引 `9000, 9001, 9002`）做 `C1` 与 `C3-multi` 交错校核：若 3 图 `C1` 在线中位耗时与 Part 1 同 3 图偏差 `≤ 5%`，则其余 17 图仅跑 `C3-multi` 并与 Part 1 的 20 图洁净 `Base`/`C1` 合并做同口径汇总；若偏差 `> 5%`，则全部 20 图成对交错复跑 `C1` 与 `C3-multi`；
   - 三栏独立验收口径与 [R14a-multisample-eval-and-calibration.md](R14a-multisample-eval-and-calibration.md) 第二节完全一致（`argmax_match >= 19/20`、`correct_ckks >= correct_ref - 1`、`median(rel_range_max_real) <= 1e-3`、`max <= 2.5e-3`、`median(rel_l2_real) <= 1e-3`、`max <= 2.5e-3`、`median(rel_range_max_real, C3) <= min(0.25*Base, 0.50*C1)`、填充槽 `< 1e-5`、`median(max_abs_imag) <= 1.05*C1`、`median(online_C3) <= 1.03*C1`；原 8192 槽 `J ≤ 1` 与正式安全准入 `NOT_MET` 独立报告）。

---

## 四、新增定向单测与执行命令

在 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14a_multisample.py` 追加：
- **阶段 A 新增（2 项）**：
  1. `test_slot_l1_mask_supports_arbitrary_channel_count_k24`：验证 `build_slot_l1_orthogonal_mask` 在 `K = 24` 通道下精确保持平衡、单调下降且不破坏 `K = 10` 兼容；
  2. `test_r14b_cpu2_gate_uses_c1_median_floor_and_stage_base_guard`：验证单图过拟合对照 `C1[0]` 不误杀均衡多图候选，同时单图高于 `max(1.15*C1_img, 0.75*C1_med)` 或 `med_p95 > 0.50*Base_stage` 均被拒绝。
- **阶段 B 补齐（3 项，仅冻结后实施）**：
  3. `test_normalize_mask_plan_v1_compat_and_v2_invariants`；
  4. `test_dual_group_emit_and_audit_roundtrip_and_scale_cache`；
  5. `test_tier2_multisample_summary_and_clean_exit1_regression`。

```bash
# 1. 阶段 A 实现与全量回归
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r13_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r12_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r11b_*.py'

# 2. 阶段 A CPU-2（复用 r14a_cal10_cache.npz，K=24，≤ 300 s）→ $PT_RESULTS/r14b/cpu2/
#    若冻结成功进入步骤 3；否则触发 S1-CPU 停机并记录 min_gap 写入 STATUS.md。

# 3. 阶段 B 接线 + 补齐 B 段单测并重跑全部 test_r14a_* / test_r13_* / test_r12_* / test_r11b_*
# 4. 编译双对照审计 → train:0 单次局部观测 → val20 同卡标准密文对比（复用 Part 1 Base/C1）
#    → $PT_RESULTS/r14b/val20-tier2-summary.json，登记 registry.jsonl 并原地更新 STATUS.md
```

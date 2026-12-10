# R14a：ResNet-20 多样本泛化实测、两级整网验收与多图校准执行规格

本规格承接已封口的 [R13b-gpu-l1-mask-closeout.md](R13b-gpu-l1-mask-closeout.md)（单图 `train:0` 调优线已按规则封存；直接槽级 $L_1$ 多步长求解器已在 Step 0D 实现 `PASS_BOTH`，将 `U_re` 压至 `443.86`、`U_abs` 压至 `0.01262`），正式启用 [R14-multisample-generalization-plan.md](R14-multisample-generalization-plan.md) 的里程碑 **R14-M1**。

本轮包含两个依次推进的子阶段：
- **Part 1（零重编译多图泛化摸底）**：直接复用已编译的冻结无掩码 `Base` 与冻结 52 点 `C1`，在 CIFAR-10 留出验证集 `test[9000:10000]` 均衡抽取的 **20 张未见图像（`val20`）** 上做新 A800 标准密文实测，首次量化单图 `train:0` 掩码在多图上的真实准确率与误差泛化度。
- **Part 2（多图明文校准 `C3-multi` + `schema_version: 2` 阶段 B 接线 + `val20` 同口径对比）**：仅用 CIFAR-10 训练集 `train` 均衡抽取的 **10 张图像（`cal10`）** 在纯明文下聚合激活矩与梯度子空间，基于已验证的直接槽级 $L_1$ 求解器冻结多样本候选 `C3-multi`，完成 `schema_version: 2` 发射与审计接线、编译审计及同卡 `val20` 标准密文对比。

---

## 一、冻结边界与数据划分纪律

- **改动范围**：仅修改 `lhy-agent-dsl` 分支的 `DSL/DSL_agent/scripts/pt_agent/`，新增测试写入 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14a_multisample.py`，文档仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **保持不变的冻结边界**：冻结 ResNet-20 权重、近似系数、8192 槽布局、全部 **62 个 Boot 的逻辑位置、原始 Earth 源值与消费边**、锁定工具链（Poseidon `f07a964`、CKKS Runtime `4829bff`、DaCapo `5e91402`、LLVM/MLIR `18.1.8`）、`N=16384` / `Q50/P8` GPU 配置、原生 Boot 档案（输入 `L4–L49`，输出 `L22/S45`）、直连 A800 `87c49`（Slurm 申请为 `0`）。
- **严格数据划分（遵循 `AGENTS.md`）**：
  - 统一经内部样本源 `legacy_cifar` 读取 CIFAR-10 数据；
  - **`cal10`（仅用于纯明文校准，绝不作为验证集）**：按类别 `c = 0..9` 升序，在 CIFAR 训练集 `train` 中各取**第 1 张**真实标签为 `c` 的图像，按训练集索引升序排列，共 10 张；
  - **`val20`（仅用于密文泛化评测，绝不回传给 Agent 排序或掩码优化）**：按类别 `c = 0..9` 升序，在 CIFAR 留出验证集 `test[9000:10000]`（索引 `9000..9999`）中各取**前 2 张**真实标签为 `c` 的图像，按测试集索引升序排列，共 20 张；
  - **严格禁区**：本轮严禁读取确认集 `test[8000:9000)` 与报告测试集 `test[0:8000)`；严禁将 Part 1 的任何 `val20` 密文结果回传给 Part 2 的候选生成、站点排序或掩码优化。
- **禁止项**：严禁未经批准的安装、下载、改权重、改后端/编译器/profile/密钥、`git commit` / `push` / PR。

---

## 二、整网两级验收口径（与原 `J ≤ 1`、安全准入三栏独立报告）

对 `val20` 中每张图像 $i$，令 $\text{ref}^{(i)} \in \mathbb{R}^{8192}$ 为未掩码 `v2` `RuntimePlan` 在图像 $i$ 上的 8192 槽独立理想回放参考输出，$y^{(i)} \in \mathbb{C}^{8192}$ 为 A800 标准 runner 解码输出，真实标签为 $t^{(i)} \in \{0..9\}$：

- **逐图指标**：
  - 分类一致与准确率：`pred_ref = argmax(ref[:10])`、`pred_ckks = argmax(Re(y[:10]))`、`argmax_match = (pred_ckks == pred_ref)`、`correct_ref = (pred_ref == t)`、`correct_ckks = (pred_ckks == t)`、`margin_ref = top1(ref[:10]) - top2(ref[:10])`；
  - 输出动态范围与 $L_2$ 尺度：$R^{(i)} = \max(1.0,\; \max \text{ref}^{(i)}_{:10} - \min \text{ref}^{(i)}_{:10})$，$L^{(i)} = \max(1.0,\; \|\text{ref}^{(i)}_{:10}\|_2)$；
  - Tier-2 归一化实部误差：`max_abs_real = max|Re(y[:10]) - ref[:10]|`、`rel_range_max_real = max_abs_real / R`、`rel_l2_real = ||Re(y[:10]) - ref[:10]||_2 / L`；
  - 填充槽与虚部监控：`padding_max_real = max|Re(y[10:])|`、`padding_max_imag = max|Im(y[10:])|`、`max_abs_imag = max|Im(y[:10])|`；
  - 历史兼容字段：每张图仍同步记录原逐槽 `legacy_J_real`、`legacy_J_imag`、`legacy_J` 供纵向对比。
- **三栏独立最终判定（适用于 Part 2 的 `C3-multi` 在 `val20` 上对照 `Base` 与 `C1`）**：
  1. **第一栏：Tier-2 整网多样本验收（`TIER2_PASS / TIER2_FAIL`）**（须同时满足）：
     - **任务指标**：20 图 `argmax_match >= 19/20`（目标 `20/20`）且密文正确数 `correct_ckks >= correct_ref - 1`（目标 `0` 样本退化）；
     - **实部量纲误差**：`median(rel_range_max_real) <= 1.0e-3`、`max(rel_range_max_real) <= 2.5e-3`、`median(rel_l2_real) <= 1.0e-3`、`max(rel_l2_real) <= 2.5e-3`；
     - **相对对照进步**：`median(rel_range_max_real, C3) <= 0.25 * median(rel_range_max_real, Base)`，且若 `C1` 在 `val20` 上 `median(rel_range_max_real, C1) > 4.0e-4`，要求 `median(rel_range_max_real, C3) <= 0.50 * median(rel_range_max_real, C1)`（若 `C1` 本身已 `≤ 4.0e-4`，则要求 `C3 ≤ 1.00 * C1` 且 `max_abs_real` 中位数下降）；
     - **填充槽与虚部不回退**：20 图全部满足 `padding_max_real < 1e-5`、`padding_max_imag < 1e-5`，且 `median(max_abs_imag, C3) <= 1.05 * median(max_abs_imag, C1)`；
     - **在线耗时与算子预算**：洁净运行 `median(online_C3) <= 1.03 * median(online_C1)`（目标 `≤ 1.00 * C1`），编译后相对 `C1` 满足 `|S| <= 52`、`ΔMulCP <= 0`、`ΔRescale <= 0`、`Δnative_boot = 0`、单／双掩码 `Δplaintext_prep <= 0 / +16`。
  2. **第二栏：原逐槽 8192 槽容差 `J ≤ 1`（独立报告 `PASS / FAIL`）**：沿用实部 `1e-5 + 1e-4·|ref|`、虚部 `1e-5`（预期在无 `project_real` 边界下为 `FAIL`）。
  3. **第三栏：正式安全准入（独立报告）**：当前 `N=16384` / `Q50/P8` 共 `1740` 位超 `tc128`（`438` 位）且全零主密钥，固定单列 **`NOT_MET (diagnostic_profile)`**。

---

## 三、Part 1：零重编译 20 图留出泛化摸底（`Base` vs `C1`）

不修改任何模型或重编译产物，直接复用新 A800（`87c49`）上已审计通过的冻结 `Base`（无掩码 `v2`）与冻结 `C1`（52 点 `shared_orth`）编译目录：

1. **生成 `val20` 夹具**：对 `val20` 的 20 张图像分别计算冻结明文理想回放参考 `ref^{(i)}` 并保存至 `$PT_RESULTS/r14a/part1/val20-manifest.json`（含 `index`、`label`、`pred_ref`、`margin_ref`、`logit_range`、`logit_l2`）。
2. **串行交错执行标准 runner（0 重编译，0 Slurm）**：
   - 按 `i = 0..19` 逐图成对串行运行（偶数序号 `Base → C1`，奇数序号 `C1 → Base`，消除先后次序偏置），共 40 次标准执行（单次在线约 `13 s`）；
   - 每次运行沿用三态洁净判定 `classify_standard_run`（`runner_exit in (0, 1)`、`stage == "complete"`、有限 8192 槽解码、`native_boot_calls == 62`、外部显存波动 `≤ 512 MiB`、启动前外部 SM 利用率 `≤ 5%`；因非完成或外部争用触发重试时，单次上限 `2` 次、Part 1 整批上限 `6` 次，完整洁净但 `J > 1` 退出 `1` 严禁重试）。
3. **产物与门控**：
   - 汇总写入 `$PT_RESULTS/r14a/part1/val20-base-vs-c1.json`（逐图明细 + 20 图汇总：准确率、`argmax` 一致率、`rel_range_max_real` 与 `rel_l2_real` 的中位数/P95/最大值、`max_abs_real`、`max_abs_imag`、四种计时分账）。
   - Part 1 完成后无论 `C1` 在 `val20` 上表现好坏，均**不把 Part 1 的密文结果传入 Part 2**，直接按既定规则启动 Part 2。

---

## 四、Part 2：多图明文校准 `C3-multi`、`schema_version: 2` 接线与 `val20` 实测

### 4.1 阶段 A：多图明文校准与直接 $L_1$ 候选冻结（纯 CPU `≤ 300 s`）

在 `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_search.py` 新增 `plan_multisample_mask_candidate`（仅读取 `cal10` 的 10 张训练集图像明文特征与冻结 `Base` 物理计划，严禁读取任何密文结果或 `val20`）：

1. **多图明文缓存**（写入 `$PT_RESULTS/cache/r14a_cal10_cache.npz`）：
   - 对 `cal10` 的 10 张训练集图像逐图做纯明文理想回放与反传，提取每张图 62 个 Boot 的明文激活 $x_s^{(n)} \in \mathbb{R}^{8192}$、10-logit 梯度 $g_{s,j}^{(n)} \in \mathbb{R}^{8192}$ 与输出尺度 $R^{(n)} = \max(1.0,\; \max \text{ref}_{:10}^{(n)} - \min \text{ref}_{:10}^{(n)})$。
2. **多图激活矩与站点排序分**：
   - 跨样本包络峰值 $M_s^{\text{cal}} = \max_{n} \max_d |x_{s,d}^{(n)}|$，跨样本 RMS 均值 $\mu_s^{\text{cal}} = \sqrt{\frac{1}{10}\sum_{n=0}^{9} (\operatorname{mean}(x_s^{(n)}))^2}$，风险先验 $\sigma_s^{\text{cal}} = \text{real\_residual\_dc\_v2}(M_s^{\text{cal}}, \mu_s^{\text{cal}})$；
   - 按 Tier-2 动态范围尺度计算每站多图暴露度：
     $$e_s^{(n)} = \max_{0 \le j < 10}\frac{\left|\sum_d g_{s,j,d}^{(n)}\right|}{R^{(n)}}\,\sigma_s^{\text{cal}},\qquad e_{s,\text{im}}^{(n)} = \max_{0 \le j < 10}\frac{\left|\sum_d g_{s,j,d}^{(n)}\right|}{R^{(n)}}\cdot 2\times 10^{-5}$$
     $$\text{Score}_{\text{cal}}(s) = \frac{1}{10}\sum_{n=0}^{9} e_s^{(n)} + 0.5\max_{n} e_s^{(n)} + 0.25\cdot \frac{1}{10}\sum_{n=0}^{9} e_{s,\text{im}}^{(n)}$$
   - 按 $\text{Score}_{\text{cal}}(s)$ 降序贪心结合 `verify_joint_level_plan` 构造两个合法站点集：`S_52_cal`（`|S| = 52`）与 `S_48_cal`（`|S| = 48`）。
3. **100→10 精确 Gram-SVD 压缩 + 复用已验证的 `build_slot_l1_orthogonal_mask`**：
   - 对每个站点 $s$，构造 $M_s \in \mathbb{R}^{100 \times 8192}$（10 图 × 10 logits 的 $g_{s,j}^{(n)} / R^{(n)}$），对 $100 \times 100$ 矩阵 $G_s = M_s M_s^T$ 做对称特征分解，取前 10 个最大非负特征值 $\lambda_{s,k}$ 及其单位特征向量 $u_{s,k}$，生成压缩等效梯度行 $v_{s,k} = u_{s,k}^T M_s \in \mathbb{R}^{8192}$（$k = 0..9$，精确满足 $\|v_{s,k}\|_2 = \sqrt{\lambda_{s,k}}$ 且 10 行张成跨 10 图能量最大的正交主方向；62 站总计 `< 3 s`）；
   - 每个站点取跨 10 图绝对均值最大的激活向量 $x_s^{(n^*)}$（$n^* = \arg\max_n |\operatorname{mean}(x_s^{(n)})|$）作为死区激活居中行（$\tau_{\text{act}} = 0.025$，$\lambda_{\text{act}} = 1.0$）；
   - 将 $(v_{s,\cdot}, \sigma_s^{\text{cal}}, \text{tolerance} = \mathbf{1}_{10})$ 直接送入已通过测试的 `build_slot_l1_orthogonal_mask`（多步长 3 候选、`sweeps=24, block_size=256`）。
4. **8 候选确定性搜索池（无硬编码节点 ID）**：
   - `shared_l1_multi`（4 项）：`{S_52_cal, S_48_cal} × {checkerboard, warm_c1}`；
   - `dual_group_l1_multi`（4 项）：`{S_52_cal, S_48_cal} × {checkerboard, warm_c1}`，静态拓扑双分组不再写死 `13861`，改按编译审计中 62 个 Boot 的 `ordinal` 中位数将启用站点均分为前半段 `group_id='a'` 与后半段 `group_id='b'`。
5. **CPU-2 多图全量未压缩筛选与决赛冻结（严格 `≤ 300 s`，`≤ 2` 决赛）**：
   - **未压缩精确评估**：在全部 10 张 `cal10` 图像的完整 100 条原始梯度 $g_{s,j}^{(n)}$ 上，用统一多图先验 $r_s^{\text{cal}} = \sigma_s^{\text{cal}}\mathbf{1} + 5.0\times 10^{-6} z_s + i(2.0\times 10^{-5}\mathbf{1} + 2.5\times 10^{-5} z'_s)$（固定 `seed=1100`）与三套 64 次符号序列计算：
     - 多图无符号相对动态范围上界 $U_{\text{rel}}^{(n)} = \max_j \frac{1}{R^{(n)}}\sum_{s=1}^{62}|\langle g_{s,j}^{(n)}, m_s \odot r_s^{\text{cal}}\rangle|$（取跨 10 图最大值 `U_rel_max` 与中位数 `U_rel_med`）；
     - 每张校准图在三套模式下的 `Q95(rel_range_max_real)`、`Q95(rel_l2_real)`、`Q95(max_abs_imag)` 与 `argmax` 一致率。
   - **CPU-2 放行标准（全部基于 Tier-2 量纲口径，无近零单槽陷阱）**：
     1. 相对无掩码 `Base`：`U_rel_max <= 0.25 * Base`、`U_rel_med <= 0.25 * Base`，三套模式跨 10 图中位 `Q95(rel_range_max_real) <= 0.25 * Base` 且各模式 10 图平均胜率 `≥ 60/64`；
     2. 相对单图冻结 `C1`：`U_rel_max <= 0.75 * C1`、`U_rel_med <= 0.75 * C1`，三套模式跨 10 图中位 `Q95(rel_range_max_real) <= 0.65 * C1`、跨 10 图最大 `Q95(rel_range_max_real) <= 0.80 * C1`，且跨 10 图中位 `Q95(max_abs_imag) <= 1.05 * C1`；
     3. 跨 10 图无退化：每张校准图的 `Q95(rel_range_max_real)` 均满足 `≤ max(1.15 * C1_img, 4.0e-4)`，填充槽 `10..8191` 实虚均 `< 1e-5`；
     4. **完整非线性决赛复核（最多 2 候选：最优 `shared_l1_multi` + 最优 `dual_group_l1_multi`）**：在 `cal10` 全部 10 张图上对每图执行 `P-Indep` 前 16 组符号抽样（合计 `160` 次 8192 槽完整复数非线性回放，预计 `< 90 s`）及同步剔除前三站点的 `non_top3` 复核（相对 `Base` `≤ 0.50×` 且 `≥ 14/16` 胜），通过后冻结输出 `frozen-c3-multi.json`（`schema_version: 2`）。

### 4.2 阶段 B：`schema_version: 2` 接线、编译审计与 `val20` 同卡实测

仅在阶段 A 成功冻结 `C3-multi` 后，按既有顺序完成四文件接线（与 [R13b-gpu-l1-mask-closeout.md](R13b-gpu-l1-mask-closeout.md) 第三节完全一致，无需另起契约）：
1. `poseidon_gpu_boot.py`：`normalize_real_mask_plan`（兼容 v1 C1 与 v2 `shared_l1_multi` / `dual_group_l1_multi`）+ `_audit_masks` `(content_id, scale)` 缓存键 + `error <= 5e-7`；
2. `poseidon_gpu_scale.py`：`_Emitter` 与 `emit` 接入 `mask_groups`；
3. `export/templates/trace_model.py`：`--plan-real-candidate` 接入 `normalize_real_mask_plan` 并写出带字符串键 `baseline_input_levels` 的 `real-mask-plan.json`；
4. `poseidon_gpu_fixture.py`：补齐 `mul_cp_calls` / `mod_switch_calls` / `check_compiled_op_budget`、`classify_standard_run` 三态判定，以及新增 `summarize_multisample_validation(ref_records, base_runs, c1_runs, cand_runs)` 输出 Tier-2 整网验收三栏汇总。

随后按严格顺序推进：
- **编译与双对照审计（vs Base 与 vs C1）**：62 Boot 合同、56 个 `v2` 归约系数、掩码编码差 `≤ 5e-7`、8192 槽理想回放差 `= 0`、`check_compiled_op_budget` 全部通过（失败则触发 `S2-Audit` 停机）；
- **单图局部核查（`cal10` 首图，1 次观测）**：核对 `62` 次设备原生 Boot、全部启用站通过两段式 `local_real_gate`（失败则触发 `S3-Step4` 停机）；
- **`val20` 20 图同卡标准密文评测（新 A800 `87c49`，标准 runner）**：对冻结 `C3-multi` 在与 Part 1 完全相同的 `val20` 20 张留出图上串行运行（按 `C1` 与 `C3` 交错复测前 3 图校核同卡时间漂移，其余 17 图运行 `C3` 与 Part 1 的洁净 `Base`/`C1` 同口径对比；若前 3 图 `C1` 在线中位漂移超 `5%` 则全部 20 图成对交错复跑 `C1` 与 `C3`），汇总写入 `$PT_RESULTS/r14a/part2/val20-tier2-summary.json` 并登记 `$PT_RESULTS/registry.jsonl`。

---

## 五、定向单测与执行命令

新增 `DSL/DSL_agent/scripts/pt_agent/tests/test_r14a_multisample.py`，至少包含 6 项单测：
1. `test_cal10_and_val20_selection_is_deterministic_balanced_and_disjoint_from_confirm_report`：验证 `cal10` 全在 `train` 且 10 类各 1 张，`val20` 全在 `[9000, 10000)` 且 10 类各 2 张，严格不碰 `[0, 9000)`。
2. `test_gram_svd_compression_preserves_multisample_energy_and_topological_split`：验证 `100→10` Gram-SVD 精确还原前 10 主方向能量，且按 Boot `ordinal` 中位数双分组不依赖任何硬编码节点 ID。
3. `test_multisample_cpu2_tier2_gate_rejects_single_sample_overfit_and_imag_regression`：验证在单图优良但其余校准图超限或虚部超 `1.05×C1` 时拒绝候选。
4. `test_normalize_mask_plan_v1_compat_and_v2_invariants`（承接 R13b 阶段 B）。
5. `test_dual_group_emit_and_audit_roundtrip_and_scale_cache`（承接 R13b 阶段 B）。
6. `test_tier2_multisample_summary_and_clean_exit1_regression`：验证 `summarize_multisample_validation` 对 `argmax` 一致率、`rel_range_max_real`、`rel_l2_real`、在线耗时上限、完整洁净退出码 `1` 不重试以及独立 `J ≤ 1` 与 `NOT_MET` 三栏输出的判定。

```bash
# 1. 定向与历史回归测试
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r14a_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r13_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r12_*.py'
cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r11b_*.py'

# 2. Part 1（0 重编译，新 A800 87c49 上对 val20 跑冻结 Base vs C1）→ $PT_RESULTS/r14a/part1/val20-base-vs-c1.json
# 3. Part 2 阶段 A（cal10 纯明文缓存 + CPU-2 冻结 C3-multi，≤ 300 s）→ $PT_RESULTS/r14a/part2/cpu2-report.json
# 4. Part 2 阶段 B（schema_version: 2 四文件接线 + 单测 + 编译双审计 + 单图局部核查 + val20 同卡实测）
#    → $PT_RESULTS/r14a/part2/val20-tier2-summary.json，登记 $PT_RESULTS/registry.jsonl 并原地更新 STATUS.md
```

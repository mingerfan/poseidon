# R14-M2 总纲：多样本 Agent 规划向 BERT 与 Qwen2-0.5B 推广

本总纲承接 ResNet-20 的 [R14b-multisample-k24-closeout.md](R14b-multisample-k24-closeout.md) 与 [R14c-confirm-set-eval.md](R14c-confirm-set-eval.md)（R14c 在 `test[8000:9000)` 50 图确认集上达成 `CONFIRM_TIER2_PASS` 14/14，分类与独立参考 `50/50` 一致、实部相对动态范围误差中位数 `6.957e-5`、虚部中位数 `1.702e-3`、在线 `12.830 s`；原 8192 槽 `J ≤ 1` 为 `FAIL`；正式安全准入为 `NOT_MET (diagnostic_profile)`），确立将多样本 Agent 规划推广至 **BERT**（`bert-tiny-sst2`，兼容 `ForSequenceClassification`）与 **Qwen2-0.5B**（`ForCausalLM`，24 层 + 词表头）的完整技术路线。

为控制单轮代码改动面与回归风险，R14-M2 按依赖拆分为三份顺序执行规格：

1. **[R14-M2a-cpu-search-and-generic-mask.md](R14-M2a-cpu-search-and-generic-mask.md)** 与 **[R14-M2a2-cpu-perf-and-qwen-recovery.md](R14-M2a2-cpu-perf-and-qwen-recovery.md)**（纯 CPU，已完成）：通用多样本掩码与有效槽平衡解耦、按层检查点伴随提取、区域/组件增量缓存、窗口 Mock 与扁平追踪降耗（BERT 离线 `rules` TTFI `32.76 s`、`10,305` Boot、`20/20`）、Qwen `≤ 4.0 GiB` 组件实测（`layer0` 与 `head`）。
2. **[R14-M2b-gpu-preflight-and-single-layer-pilot.md](R14-M2b-gpu-preflight-and-single-layer-pilot.md)**（GPU 8192 槽预检 + 代表单层 A800 先导）：执行 `poseidon_gpu8192` 六项只读物理预检（拦截 `qwen48` 60 位 CPU 素数）、完成 8192 槽重打包语义等价验证与新图放置、补齐通用 `schema_version: 3` 掩码导出与审计、在直连 A800 `87c49` 上完成 BERT Layer 0 密文先导与 Qwen `head` / `layer0` 结构编译及显存准入评估。
3. **`R14-M2c`（后续定稿：BERT 整网 A800 留出验收与 Qwen 整网/组件收口）**：完成 BERT-tiny 完整 2 层 + 分类头在 `val_bert`（3 长度档均衡）上的交错密文验收；依据 M2b 实测单层显存与耗时决定 Qwen 推进 24 层整网三态验证（Prefill / Fixed Step 1 / Closed-loop 2-token）或正式收口于单层/组件级实测证据。

---

## 一、全局冻结边界与数据纪律

- **代码范围**：全部改动限定在 `lhy-agent-dsl` 分支的 `DSL/DSL_agent/scripts/pt_agent/`，测试置于 `DSL/DSL_agent/scripts/pt_agent/tests/`，进展原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。严禁修改 Poseidon、CKKS Runtime、DaCapo 源码、模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）与原 CKKS 容差（实部 `1e-5 + 1e-4 * abs(ref)`，虚部 `1e-5`）。
- **独立冻结对照与重打包原则**：每个模型先建立自身冻结基线。为适配 GPU `8192` 槽重打包时，须证明槽语义等价（`≤ 1e-12 + 1e-12 * abs(ref)`）并由 Agent 在新图上重新生成 Boot 放置；此后对该冻结图做掩码或物理策略对照时，固定其自身的全部 Boot 逻辑位置、Earth 源值与消费边。ResNet-20 的 62 个 Boot 与 52 个掩码站点仅归属 ResNet-20。
- **严禁确认集与报告集回流**：R14c 的确认集结果仅作前置背景引用，严禁任何确认集样本、误差、站点统计、排序或界限进入 BERT/Qwen 的校准、缓存、候选生成、LLM 提示、排序、掩码优化或调参。
  - **BERT**：严格沿用 `pt_agent.data.sst2_source` 的 `sst2-native-v1`（`seed=20261024`，`calibration 0..999`、`heldout 1000..1999`、`confirm 2000..2999`、`report 3000..3871` 原生验证集 872 条；严禁打开隐藏标签测试分片）。
  - **Qwen2-0.5B**：仅使用授权训练前缀与内部留出划分；确认集与报告集仅留给冻结后独立评测。现行实现明确固定为 `full_prefix_recomputations = 2, kv_cache_used = False`，首轮严禁假定存在 KV Cache，未来引入须先通过状态布局、跨步 level/scale 不变式与明文等价（`≤ 1e-12 + 1e-12 * abs(ref)`）三项前置证明。

---

## 二、BERT 与 Qwen2-0.5B 四栏独立预登记验收标准

两模型在真实密文评测中固定输出四栏独立结论，各栏彼此解耦：

| 独立栏位 | BERT（`ForSequenceClassification`） | Qwen2-0.5B（`ForCausalLM`，三态严格分栏） |
|---|---|---|
| **1. Tier-2 任务与实部验收** | 与冻结理想参考分类一致率 `≥ 98.0%`、有标签准确率回退 `≤ 1.0 pp`（单列近并列边界样本 `margin_ref < 0.25`）；实部 `median(rel_range_max_real) ≤ 1.0e-3`、`p95 ≤ 2.5e-3`、`max ≤ 5.0e-3`、`median(rel_l2_real) ≤ 1.0e-3`；padding 槽 `< 1e-5`；相对无掩码 Base 实部中位降幅 `≥ 75%`（`≤ 0.25×Base`），洁净在线耗时 `≤ 1.03×Base`。 | **A. 组件/单层**：输出实部 `median(rel_l2_real) ≤ 1.0e-3`、`p95 ≤ 2.5e-3`，padding `< 1e-5`。<br>**B. 24 层 Prefill（Step 0）与固定前缀续步（Step 1）**：全词表 151,936 `median(logit_rel_err) ≤ 1.0e-2`、`p95 ≤ 2.0e-2`，Top-1 一致率 `≥ 98%`（先导小样本全一致），Top-5 重合率 `≥ 95%`，单列近并列与跨块排序审计。<br>**C. 闭环多 token Decode（2-token 自反馈）**：全部步数有限且非线性输入落于冻结域内，双步生成与冻结理想参考完全一致率 `≥ 95%`（先导 3 轨迹 `3/3`），单步在线 `≤ 1.03×Base`。 |
| **2. 虚部非爆炸界限** | `median(max_abs_imag) ≤ max(1.50 × Base_imag_med, 3.5e-3)` 且 `p95 ≤ 1.0e-2`；同步输出配对均值差、标准差、`t` 统计量与胜场数作监测项。 | 单层隐状态与全词表 logit 分别适用 `median(max_abs_imag) ≤ max(1.50 × Base_imag_med, 3.5e-3)` 且 `p95 ≤ 1.0e-2`，同步输出配对 `t` 统计量。 |
| **3. 原全槽容差 `J ≤ 1`** | 独立判 `PASS / FAIL`，沿用实部 `1e-5 + 1e-4 × abs(ref)`、虚部 `1e-5`，统计全槽 `J ≤ 1` 通过样本数与 `J_real / J_imag / J` 分布。 | 独立判 `PASS / FAIL`，覆盖全部有效槽与填充槽（逐块与全词表双列汇总）。 |
| **4. 正式安全准入** | 当前 `N=16384 / Q50/P8`（1740 位超 `tc128` 438 位容量，全零诊断主密钥）固定单列 **`NOT_MET (diagnostic_profile)`**；正式安全配置归属 R14-M3。 | 同左，当前诊断档固定单列 **`NOT_MET (diagnostic_profile)`**。 |

---

## 三、GPU 物理准入六项只读预检（M2b 实施基准）

1. **槽数与块语义**：核对 `slots = 8192` 下打包块变化（BERT `TokenLayout/ScoreLayout` 每 token `1` 密文；Qwen FFN `4864 > 4096` 变为 `2` 密文/token、`lm_head` `151936` 由 `19` 块变为 `38` 块，末块 `[384:8192]` 零填充），明文等价差 `≤ 1e-12 + 1e-12 * abs(ref)`；失败停 `S0-REPACK-MISMATCH`。
2. **Q/P 素数字长**：拒绝将 `qwen48`（`43–60` 位 CPU 素数、`eager` Rescale）直接送入 `poseidon_gpu8192`（`30` 位等宽 GPU 素数、`native` Rescale）；失败停 `S0-PROFILE-WORDLEN`。
3. **编码舍入**：掩码物理编码误差 `≤ 5e-7`，系数与权重按实际 `q[L]` 量化纳入理想回放核算；失败停 `S0-ENCODE-ROUNDING`。
4. **原生 Boot 物理合同**：全部站点满足 `input_level ∈ [4, 49]`、`output_level = 22`、`output_scale_log2 = 45`、`mul_levels = 3`；失败停 `S0-BOOT-LEVEL-CONTRACT`。
5. **峰值显存与存储**：预估峰值显存 `≤ 31 GiB`（A800 空闲 `≥ 40 GiB`）、单包 `≤ 8 GiB`、磁盘余量 `≥ 10 GiB`；整网超出时停 `S0-VRAM-EXCEEDED` 并正式切入单层/组件交付。
6. **编译器 Rescale 合并兼容**：抑制与 DaCapo `CoalesceReductionRescales` 重叠的手工合并，编译后 Rescale 与丢弃 Q 数不得劣化；失败停 `S0-RESCALE-COALESCE`。

---

## 四、四类非全通情形的强制报告规范

1. **仅有组件 / 单层证据**：状态标 `PARTIAL_COMPONENT_VERIFIED`；整网 Prefill / Fixed Step 1 / Closed-loop 栏固定填 `NOT_EXECUTED` 并附显存与耗时外推阻断依据。
2. **CPU 300 秒搜索完成但无合格改进**：状态标 `NO_QUALIFIED_IMPROVEMENT_BASELINE_RETAINED`；输出候选数、淘汰阶段与原因、`min_gap_summary` 及分阶段实测耗时，保留已验基线。
3. **编译后审计失败**：状态标 `BLOCKED_COMPILE_AUDIT`；A800 执行数固定为 `0`，逐项列明 Boot 合同、编码差、理想回放或算子预算违约节点 ID。
4. **正式安全准入未达**：在全部报告与 `STATUS.md` 中单列安全准入栏，标明 `NOT_MET (diagnostic_profile)`、总模数位长（`1740` vs `438`）及主密钥配置，与数值和耗时结果分离呈现。

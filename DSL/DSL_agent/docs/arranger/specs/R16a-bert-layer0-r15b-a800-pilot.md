# R16a：BERT Layer 0 R15b 华东四区 A800 首次真密文编译审计与多长度档评测规格

本规格承接已通过验收的 [R15b-native-gpu-scale-range-guard-and-a800-io.md](R15b-native-gpu-scale-range-guard-and-a800-io.md)（`R15B_MAC_PASS` / `R15B_A800_PASS`），直接复用 Mac 上已完成名义类型修正重发的 R15b **BERT Layer 0** 冻结包（`1,400` 次原生 Boot，较旧版 `3,080` 下降 `54.5%`；680 站自动启用 `k ∈ [2, 6]` 衰减防护，衰减后校准峰值 `0.8976 ≤ 0.90`；6 条授权校准样本重打包差与填充均为 `0.0`），在华东四区 A800 既有 Slurm 作业 `5473110` 上完成首次真密文编译、1,400 站全量审计与 4 条真实 SST-2 样本（1 条校准探测 + 3 条留出长度档）的串行密文评测。

本轮目标有两个：一是在真实单卡 A800 上验证 R15b 原生尺标与幅值防护在 Transformer 单层（41 输入密文、40 输出密文、1,400 次原生 Boot、`70.8 MiB` 明文载荷）的端到端编译、显存与执行闭环；二是拿到无掩码 R15b BERT Layer 0 的真实实部/虚部误差画像与耗时拆分，为下一轮决定是否叠加通用融合掩码或扩展至多层提供实证依据。

---

## 一、冻结边界、硬件约束与数据纪律

- **允许改动范围**：
  - 新增实验驱动：`DSL/DSL_agent/scripts/pt_agent/experiments/r16a_a800_bert_pilot.py`；
  - 新增定向单测：`DSL/DSL_agent/scripts/pt_agent/tests/test_r16a_bert_a800_pilot.py`；
  - 文档更新：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，运行产物与登记写入仓库外 `$PT_RESULTS/r16a/` 与 `$PT_RESULTS/registry.jsonl`。
  - **既有生产源码与既有测试断言零改动**：本轮默认不修改 `pt_agent/` 下任何既有生产文件与既有测试；若 `hecate-opt` 或 `poseidon_runtime_gpu_qwen_e2e` 暴露新的编译或发射异常，立即保留完整日志与现场并停机写入 `STATUS.md`，不自行修改发射器或编译器。
- **不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/poseidon_gpu8192/`、冻结模型权重、冻结 `approximations.json`、数学容差（`1e-12 + 1e-12 * abs(ref)`）与原 CKKS 全槽容差（实部 `1e-5 + 1e-4 * abs(ref)`，虚部 `1e-5`）。严禁安装、下载、重编译工具链、调用 DeepSeek API、修改 SSH/网络配置、执行 `git commit / push / PR`，以及新建或取消 Slurm 作业。
- **复用既有冻结产物（零重新规划）**：
  - R15b BERT Layer 0 包（已含名义类型修正）：`$PT_RESULTS/r15b-a800-resnet20-5473110/nominal-type-reemit/bert-layer0-package/`；
  - R15b BERT Layer 0 冻结 trace：`$PT_RESULTS/r15b-a800-resnet20-5473110/nominal-type-reemit/bert-layer0-trace/`（含 `trace_model.mlir.gz`、`agent_boot_trace.json`、`signature.json`）；
  - Layer 0 权重：`$PT_RESULTS/r15b/bert-layer0-gpu8192/weights/bert_layer0.npz`；
  - BERT `prelude` 权重与决赛程序：`/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-bert-prepare-v2-a620-20261030/model/graph/weights.npz` 与 `$PT_RESULTS/r14m2a2/p2-bert-rules-final/model-candidate.json`（均可通过脚本 CLI 显式传入，无硬编码绝对路径）。
- **SST-2（`sst2-native-v1`，`seed = 20261024`）数据隔离与严禁随机输入**：
  - `calibration`（索引 `0..999`）：复用既有 `$PT_RESULTS/r14m2b/bert-native-calibration/calibration.npz`（配对 `model_info.json` 与 `source.json`）；
  - `heldout`（索引 `1000..1999`）：若本地尚未解压对应 `sst2-native-v1` 的 `heldout.npz`，仅允许从归档 `vm-archive/2026-11-20/pt_agent_results.tar.gz` **单文件白名单提取** `pt_agent_results/bert-sst2-autonomous-20261116/model/samples/heldout.npz` 至 `$PT_RESULTS/r16a/bert-native-heldout/heldout.npz`；
  - **严禁提取、打开或读取** `confirm.npz`（`2000..2999`）与 `report.npz`（`3000..3871`）；严禁使用随机张量；留出样本的 A800 密文与明文观测结果只用于冻结后的最终评估，绝不回传给任何规划或参数选择。
- **硬件边界**：
  - Mac 本机：单进程峰值 RSS 严守 `≤ 4.0 GiB`，单并发；
  - 华东四区 A800：严守复用既有 Slurm 作业 `5473110`（节点 `gpu4`，A800 UUID `GPU-21616b34-a1bb-784e-75e0-d6946eed12b6`，环境 `/work/home/lihaoyu26/poseidon-a800-5473110/env.sh`），启动前核对空闲显存 `≥ 40960 MiB`、可用磁盘 `≥ 10 GiB`；单次执行峰值设备显存上限 `31 GiB`，单 `.bundle` 上限 `8 GiB`。若作业 `5473110` 已不可达或已结束，完成全部阶段 0（Mac Fixture、只读峰值诊断与回归单测）后停机登记 **`R16A_BLOCKED_ALLOCATION`**。

---

## 二、阶段 0（Mac 本机）：4 份真样本 Fixture、只读留出峰值诊断与轻量单测

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r16a_a800_bert_pilot.py` 中提供 `--stage prepare` 子命令，在 Mac 本机顺序完成以下准备，全部产物落盘至 `$PT_RESULTS/r16a/stage/`：

### 2.1 确定性 4 样本抽样（零交集校验）

沿用 `r14m2b_gpu_pilot.select_bert_indices` 与 `bert_layer0` 切片器，在校验 `sst2-native-v1` / `seed = 20261024` 溯源且确认 `calibration.npz`（`0..999`）与 `heldout.npz`（`1000..1999`）均满足形状 `(1000, 40, 128)` 与非空右填充二值掩码后，固定抽取 **4 条真实样本**：

1. **`cal_0`**（校准首样本探测）：`select_bert_indices(split['calibration'], cal_mask, split='calibration')[0]`（即全局索引 `2`、`sample_id = "train:59157"`、`tokens = 8`，与 R15b 6 条校准样本首条完全一致）；
2. **`heldout_short`**（留出短句 `1..12` token 首条）：`select_bert_indices(split['heldout'], held_mask, split='heldout')[0]`；
3. **`heldout_mid`**（留出中句 `13..24` token 首条）：`select_bert_indices(split['heldout'], held_mask, split='heldout')[1]`；
4. **`heldout_long`**（留出长句 `25..40` token 首条）：`select_bert_indices(split['heldout'], held_mask, split='heldout')[2]`。

强校验：`cal_0` 与 3 条留出样本的全局索引及 `sample_id` 两两互异，留出索引全部位于 `[1000, 2000)`，与 `confirm`（`2000..2999`）及 `report`（`3000..3871`）零交集。

### 2.2 独立参考输出与 `fixture.json` 生成

对上述 4 条样本逐条执行（保持单进程峰值 RSS `≤ 4.0 GiB`，逐样本释放临时数组）：

1. 用冻结 `prelude` 与 BERT 全量权重在 `16384` 槽运行 `frozen_plain_forward`，产出该样本真实 `emb: (1, 40, 128)`（`float64`）；
2. 用冻结 16384 槽 `bert_layer0` 与冻结 `approximations.json` 运行 `frozen_plain_forward`，产出该样本逻辑参考输出 `v15: (1, 40, 128)`（`float64`）；
3. 将 `emb` 与 `attention_mask` 写入 `samples/<tag>/inputs.npz`（键名 `emb`、`attention_mask`），将 `v15` 写入 `samples/<tag>/reference.npz`（键名 `v15`）；
4. 调用冻结包内的 `poseidon_gpu_fixture.make_fixture(bert_layer0.npz, inputs.npz, reference.npz)` 生成 `samples/<tag>/fixture.json`：
   - 自动验证 8192 槽打包 NumPy 前向与 16384 槽参考输出最大差 `≤ 1e-12 + 1e-12 * |ref|`；
   - 核对每份 `fixture.json` 精确包含 `41` 条输入密文（`input_0..input_40`）与 `40` 条参考输出（`output_0..output_39`），且全部 `40 × 8064` 个填充槽 `[128:8192]` 参考值均为精确 `0.0`。

### 2.3 冻结后只读留出峰值诊断（不反馈规划）

在包与 `refresh_plan.json` 完全冻结的前提下，复用 R15b 的峰值采集逻辑对 `cal_0` 与 3 条留出样本分别执行只读明文理想回放，按每站已冻结的 `boot_atten_k[node]` 计算衰减后真实幅值 `peak_after_attenuation = raw_peak / 2^k`：
- 记录每样本 1,400 站的 `max_raw_peak`、`max_peak_after_attenuation`、`sites_over_0p90`、`sites_over_1p50` 及最坏前 5 站（`agent_node`、`k`、`raw_peak`、`peak_after_attenuation`）；
- 写入 `$PT_RESULTS/r16a/mac-fixtures-summary.json`（该统计纯用于解释 A800 留出样本的真实密文误差表现，严禁修改 `boot_atten_k` 或重新规划）。

### 2.4 新增轻量单测 `tests/test_r16a_bert_a800_pilot.py`（T1–T4）

纯 CPU 轻量夹具，无 A800 与大权重硬依赖，须全部通过，同时复跑 `test_r15b_native_gpu_scale.py` 确认零回归：

1. **T1（多输出 40 密文指标计算）**：构造含 40 条输出密文（前 `L` 个活跃 token、后 `40 - L` 个非活跃 token、每条密文 `[0:128]` 有效槽与 `[128:8192]` 零填充槽）的合成解码结果，精确验证 `evaluate_bert_decoded_outputs` 返回的 `rel_l2_real_all_tokens`、`rel_l2_real_active_tokens`、`max_abs_real_active_tokens`、`max_abs_real_all_slots`、`max_abs_imag_active_tokens`、`max_abs_imag_all_slots`、`padding_max_real`、`padding_max_imag`、`J_real`、`J_imag`、`J`、`worst_normalized_slot`（含 `is_padding_slot` 标记）与 `token-errors.json` 统计无误；
2. **T2（BERT 原生审计逻辑含 `k = 0` 与 `k > 0` 及 40 输出 `S40`）**：构造含 `atten_k = 0` 站、`atten_k = 3` 站（3 次 `ckks.addcc(x, x)`）与多输出的最小 MLIR + `RuntimePlan` 夹具，验证审计器正确通过合法计划，并在消费边变化、输入层越界、输入/输出尺标偏离 `S40` 或加倍链缺步时抛出异常；
3. **T3（数据隔离与 4 样本抽样）**：验证 `select_bert_pilot_samples` 仅接受 `calibration`（`0..999`）与 `heldout`（`1000..1999`），显式拒绝 `confirm`（`2000..2999`）与 `report`（`3000..3871`）索引，并核对 4 条选中样本零交集且覆盖 `1..12`、`13..24`、`25..40` 三个长度档；
4. **T4（四栏汇总与洁净/停机状态机）**：验证原容差 `J > 1`（退出码 `1`）但执行洁净完整时 `needs_retry == False` 且禁止重试；验证四栏汇总准确输出 `tier2_reference`、`imag_and_dominance`、`legacy_tolerance` 与固定 `security_admission == "NOT_MET"`；验证单次超时触发 `S0-RUNTIME-BUDGET`、显存超 `31 GiB` 触发 `S0-VRAM-EXCEEDED`。

---

## 三、阶段 1（华东四区 A800 作业 `5473110`）：编译、1,400 站审计与资源准入

阶段 0 全部通过后，将 `$PT_RESULTS/r16a/stage/`（含冻结 `bert-layer0-package`、`bert-layer0-trace` 与 4 份 `fixture.json`）同步至作业 `5473110` 下的独立目录（如 `/work/home/lihaoyu26/poseidon-a800-5473110/r16a-bert-layer0/`），在加载 `/work/home/lihaoyu26/poseidon-a800-5473110/env.sh` 的同一作业内执行 `r16a_a800_bert_pilot.py --stage run`：

1. **作业与设备核验**：核对 `SLURM_JOB_ID == "5473110"`、`hostname -s == "gpu4"`、GPU UUID `GPU-21616b34-a1bb-784e-75e0-d6946eed12b6`、空闲显存 `≥ 40960 MiB`、工作目录可用磁盘 `≥ 10 GiB`；不满足立即停机登记 `R16A_BLOCKED_ALLOCATION`。
2. **原生编译（超时上限 `1800 s`）**：
   - 使用锁定 `hecate-opt` 调用 `package/compile_model.py --hecate-opt $(which hecate-opt) --input trace/trace_model.mlir.gz --output-dir compiled`（独立临时目录 `TMPDIR` 指向同工作区 `tmp/`，避免 `/tmp` 空间不足）；
   - 记录 `compile_s`、`bundle_bytes`（`lowered._hecate_bert_layer0.bundle`）、`RuntimePlan` 算子计数与内存报告峰值显存；
   - 强制校验 `0 < bundle_bytes <= 8 GiB` 且内存报告峰值显存（若提供）`<= 31 GiB`；编译失败停机登记 `R16A_BLOCKED_COMPILE`，资源超限停机登记 `S0-VRAM-EXCEEDED`。
3. **1,400 站全量编译审计**：
   - 沿用 R15b 审计口径（前缀 `lowered._hecate_bert_layer0`），调用 `poseidon_gpu_boot.audit_plan` 与逐站图边比对，核对全部 `1,400 / 1,400` 站：
     - `agent_node` 与冻结 `agent_boot_trace.json` 一一对应，总原生 Boot 数精确等于 `1,400`；
     - 每站编译后输入层位与冻结 trace 完全一致且位于 `[4, 49]`，输入 `log₂(scale)` 满足 `|scale - 40.0| <= 1e-6` 且相对 trace 最大漂移 `<= 1e-6`；
     - 每站 Boot 输出为 `L22 / S45`；
     - 对 `atten_k == 0` 站直接从 Boot 输出起算消费前沿，对 `atten_k ∈ [1, 6]` 站先验证精确 `k` 次 `ckks.addcc(x, x)` 恢复链再比对消费前沿，要求 1,400 站全部满足 `consumer_edges_match == True`；
     - 全部 `40` 个 `final_outputs` 的 `scale_log2` 均满足 `|scale - 40.0| <= 1e-6`。
   - 写出 `bert-r15b-audit.json`；任一项未通过立即停机登记 `R16A_BLOCKED_AUDIT`，密文执行数为 `0`。

---

## 四、阶段 2（华东四区 A800 作业 `5473110`）：串行真密文首测（4 样本）

仅在阶段 1 编译与 1,400 站审计全部通过后启动密文执行。全程严格串行，支持 `--resume` 断点续跑，每次运行完成立即落盘 `runs/<tag>/metrics.json`、`runs/<tag>/token-errors.json` 并追加写入 `runs.jsonl`。

### 4.1 Bundle 常驻与运行器调用

- 默认注入环境变量 `POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES=2147483648`（BERT bundle 约 `70 MiB`，2 GiB 预算可完整常驻主机内存）；
- 运行命令与 R15b 保持一致：
  ```bash
  poseidon_runtime_gpu_qwen_e2e \
    compiled/lowered._hecate_bert_layer0.runtime-plan.json \
    package/config/operator-spec.json \
    samples/<tag>/fixture.json \
    runs/<tag>/report.json \
    runs/<tag>/decoded.json \
    --bundle compiled/lowered._hecate_bert_layer0.bundle \
    --backend auto \
    --native-boot-workspace-bytes 1073741824 \
    --trace runs/<tag>/gpu.csv
  ```
- 若首轮 `cal_0` 的 `runtime_timing.bundle_resident_bytes == 0`，记录 `io_mode = "nonresident_or_local"` 并允许后续样本沿用节点本地 `/dev/shm` 或 `/tmp` 副本（余量 `≥ 10 GiB`）。

### 4.2 执行顺序、超时保护与洁净判定

按固定顺序串行执行 **4 次**真密文运行：

1. **`cal_0`**（校准首样本探测，`tokens = 8`）
2. **`heldout_short`**（留出短句 `1..12` token）
3. **`heldout_mid`**（留出中句 `13..24` token）
4. **`heldout_long`**（留出长句 `25..40` token）

每次运行执行以下强约束：
- 启动前核对设备空闲显存 `≥ 40960 MiB` 且外部 GPU 利用率 `≤ 5%`；
- 以 `100 ms` 间隔后台采样 `nvidia-smi`（沿用 R15b 完整行读取逻辑，防半行解析异常），运行期间若采样显存超过 `31 GiB`（`31 * 1024 MiB`）立即中止进程并停机登记 `S0-VRAM-EXCEEDED`；
- 单次运行墙钟上限 **`1800 s`（30 分钟）**；超时立即中止进程并停机登记 `S0-RUNTIME-BUDGET`；
- 首轮 `cal_0` 正常完成后，若其总墙钟 `> 900 s` 且通过 `squeue -h -j 5473110 -o %L` 查询剩余作业时间不足以安全覆盖剩余样本，允许在完整记录 `cal_0` 实测后提前安全收口并标记 `R16A_CAL0_ONLY_TIME_BUDGET`；否则顺序跑完全部 3 条留出样本；
- 沿用 `poseidon_gpu_fixture.check_fixture` 与 `classify_standard_run(..., expected_native_boots=1400)`：
  - 核对 `stage == "complete"`、`host_boot_instructions == 0`、`secret_key_assisted_refresh == False`、设备 UUID 为 `d12b6`、执行 trace 中实际原生 Boot 精确为 `1,400` 且 `(ordinal, output_id)` 与 `bert-r15b-audit.json` 一一对应、`security_preflight` 确认 `matching_runtime_context == True` 与 `reported_qp_product_bits == 1740`；
  - **完整洁净执行但 `J > 1`（runner 返回退出码 `1`）严禁重试**；仅当 `clean == False` 时单样本最多重试 `1` 次、整批重试上限 `2` 次。

### 4.3 四栏独立指标与汇总输出

对每次完成的解码输出（40 条密文 × 8,192 槽 = `327,680` 槽），独立计算以下指标并写入 `runs/<tag>/metrics.json`、`runs/<tag>/token-errors.json`（40 个 token 的活跃/填充实虚误差 + 全槽最坏前 50 槽）及总汇总 `summary.json`：

1. **栏 1（BERT Layer 0 实部精度与性能）**：
   - 逐样本及 3 条留出样本中位数/P95/最大值：`rel_l2_real_all_tokens`（全部 40 token × 128 维）、`rel_l2_real_active_tokens`（仅 `t < L_tokens` × 128 维）、`max_abs_real_active_tokens`、`max_abs_real_all_slots`、`padding_max_real`（全部 40 条密文 `[128:8192]` 槽）、`padding_max_imag`（`[128:8192]` 槽）；
   - 耗时与内存拆分：`compile_s`、`cold_seconds`、`online_execution_ms`、`boot_submission_ms`、`compute_submission_including_boot_ms`、`bundle_read_ms`、`bundle_resident_bytes`、`encode_submission_ms`、`gpu_encode_ms`、`communication_post_ms`、`allocated_peak_bytes`、`gpu_peak_used_mib`；
   - 对照 R14-M2 单层 Tier-2 参考标准（`median(rel_l2_real_all_tokens) <= 1e-3`、`p95 <= 2.5e-3`、`padding_max_real < 1e-5`、`padding_max_imag < 1e-5`）单列达成布尔值与实测数值（本轮为无掩码首测摸底，用于决策下轮路线）。
2. **栏 2（虚部误差与实/虚主导归因）**：
   - 逐样本输出 `max_abs_imag_active_tokens`、`max_abs_imag_all_slots`、`J_real`、`J_imag`、`imag_to_real_J_ratio = J_imag / max(J_real, 1e-12)`、`dominant_component`（`'real'` 或 `'imag'`）、`worst_normalized_slot`（`output`、`slot`、`component`、`is_padding_slot`、`value`）；
   - 并列关联阶段 0 的纯前向 `peak_after_attenuation` 与 `sites_over_0p90`，明确标出留出样本是否发生校准外幅值溢出。
3. **栏 3（原全槽容差 `J ≤ 1`）**：
   - 独立输出 `PASS / FAIL`、通过样本数（全 4 样本与 3 留出样本分别计数）、逐样本 `bad_real`、`bad_imaginary` 与总超差槽数（`/ 327,680`）。
4. **栏 4（正式安全准入）**：
   - 固定单列 `security_admission = "NOT_MET"`（`poseidon-ckks-gpu-16384-q50-estimated`，`Q50/P8 = 1,740 bit`，超过 `N = 16384` 下 Poseidon `tc128` 的 `438 bit` 容量，`none; numerical validation context`）。

---

## 五、执行命令与验收交付清单

```bash
# 1. 阶段 0：Mac 定向单测 + R15b 回归（需保持既有 r121 标记口径）
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'

# 2. 阶段 0：Mac 准备 4 份真样本 Fixture 与留出峰值只读诊断（RSS <= 4 GiB）
python3 -m pt_agent.experiments.r16a_a800_bert_pilot --stage prepare \
  --output "$PT_RESULTS/r16a" \
  --package "$PT_RESULTS/r15b-a800-resnet20-5473110/nominal-type-reemit/bert-layer0-package" \
  --trace "$PT_RESULTS/r15b-a800-resnet20-5473110/nominal-type-reemit/bert-layer0-trace" \
  --layer-weights "$PT_RESULTS/r15b/bert-layer0-gpu8192/weights/bert_layer0.npz" \
  --full-weights "/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-bert-prepare-v2-a620-20261030/model/graph/weights.npz" \
  --bert-finalist "$PT_RESULTS/r14m2a2/p2-bert-rules-final/model-candidate.json" \
  --calibration-dir "$PT_RESULTS/r14m2b/bert-native-calibration" \
  --heldout-npz "$PT_RESULTS/r16a/bert-native-heldout/heldout.npz"

# 3. 阶段 1–2：同步至华东四区 A800 作业 5473110，加载 env.sh 后串行编译、1400 站审计与 4 样本密文执行
#    （在作业 5473110 的 gpu4 节点内执行）
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r16a_a800_bert_pilot.py --stage run \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r16a-bert-layer0

# 4. 拉回证据至 $PT_RESULTS/r16a/，登记 $PT_RESULTS/registry.jsonl，原地更新 STATUS.md，运行 git diff --check
```

### 阶段判定标准

- **`R16A_A800_PASS`**：T1–T4 与 R15b 回归全绿；4 份 Fixture 数学等价通过；A800 编译通过且 `.bundle ≤ 8 GiB`；1,400/1,400 站审计与 40 输出 `S40` 全部通过；4/4 真实密文运行洁净完成（`cal_0` + 3 条留出），峰值显存 `≤ 31 GiB`，四栏汇总与归因完整落盘。
- **`R16A_CAL0_ONLY_TIME_BUDGET`**：编译、1,400 站审计与 `cal_0` 洁净完成，因单次耗时与剩余作业墙钟约束安全止步于 `cal_0` 并交付完整首样本实测。
- **`R16A_BLOCKED_ALLOCATION` / `R16A_BLOCKED_COMPILE` / `R16A_BLOCKED_AUDIT` / `S0-VRAM-EXCEEDED` / `S0-RUNTIME-BUDGET`**：任一门控触发时立即保留现场日志与汇总，写入 `STATUS.md` 与 `registry.jsonl` 并停机汇报。

交付时须执行 `git diff --check`，在 `STATUS.md` 原地更新本轮结果，并在回复中明确列出：改动文件、单测输出、1,400 站编译审计摘要、4 样本四栏实测表（含实部/虚部主导归因与耗时拆分）、与规格不一致之处及未完成项。

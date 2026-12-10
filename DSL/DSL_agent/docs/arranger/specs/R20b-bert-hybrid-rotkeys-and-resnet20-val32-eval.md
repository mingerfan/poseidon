# R20b：BERT Layer 0 混合／直旋旋转密钥实测与 ResNet-20 留出验证集 32 图真密文评测

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R20a 通过 ALAP 层级下压、BN 尺标前折与混合旋转密钥策略，将 ResNet-20 `q50p25`（Arm 1 `direct`）稳态在线压至 `3.438 s`（`25` Boot、`77` 旋转密钥、宿主编码 `109.97 s`、`rel_L2 = 5.67e-4`、`max_abs_imag = 2.55e-6`），并将 BERT Layer 0 `q43`（Arm 3 `naf_pow2`）四样本中位在线压至 `3.663 s`（Tier-2 PASS、`rel_L2` 中位数 `7.843e-4`）。

本轮零生产代码改动、零底层库改动、零二进制重编、零 Slurm 作业变动，在既有健康 A800 作业 `5475094`（`gpu2`）上完成两项直接高价值推进：

1. **BERT Layer 0 `q43` + `ALAP` 旋转密钥 Pareto 实测（Arm 1 `hybrid(2)` 与 Arm 2 `direct`）**：
   对 R20a BERT Layer 0 录制图的原始旋转偏移频次剖析表明，全图共有 `986` 次原始旋转、涉及 `177` 个唯一偏移（其中 `12` 个 2 次幂偏移各用 `50–57` 次，`18` 个非 2 次幂偏移各用 `7–11` 次，`4` 个用 `3` 次，`40` 个用 `2` 次，`103` 个用 `1` 次）。R20a 采用 `naf_pow2`（`28` 把密钥）将旋转膨胀至 `1,450` 次（`1,180.6 ms`，占 BERT 总在线 `32.7%`）。既有 `trace_model.py` 已完整支持 `--rotation-policy hybrid --rotation-min-uses 2` 与 `--rotation-policy direct`：
   - **Arm 1 (`bert-layer0-q43-alap-hybrid2`)**：`81` 把密钥（仅多于 ResNet-20 四把，A800 活分配峰值预计 `~33.4 GiB`），旋转由 `1,450` 降至 `1,210` 次（`-240` 次），预计中位在线压至 `~3.47 s`；
   - **Arm 2 (`bert-layer0-q43-alap-direct`)**：`177` 把密钥（少于 R19d 已跑通的 `214` 把，A800 活分配峰值预计 `~39.5 GiB`），旋转由 `1,450` 降至 `986` 次（`-464` 次，`-32.0%`），预计中位在线压至 `~3.28 s`，并检验消除 `464` 次串行 NAF 密钥切换后对 BERT Tier-2 实部相对 L2 的改善。
2. **ResNet-20 `q50p25`（R20a Arm 1 冻结配置）留出验证集 32 图真密文评测（Arm 3 `val32`）**：
   严格从 CIFAR-10 留出验证集 `test[9000:9032]`（由 `pt_agent.data.cifar.heldout_set(32)` 读取，绝不接触报告集 `test[0:8000]` 或确认集 `test[8000:8999]`）生成 32 份独立真密文测试样本 `val_00`–`val_31`，利用 `poseidon_s2c_plan_runner` 的单进程共享初始化（`EagerSession` 一次性完成 `boot_setup + encode + keygen` 后逐图清场复跑，总墙钟约 `10.5 min`），首次在 A800 上取得 ResNet-20 多样本真密文统计指标：32 图密态 Top-1 准确率、明密文预测一致率、`rel_L2`／`max_abs_real`／`max_abs_imag` 的中位数／P95／最大值、稳态吞吐中位数／P95，以及 32×25 = 800 次原生 GPU Boot 逐站核验。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r20b_bert_hybrid_and_resnet20_val32_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r20b_bert_hybrid_and_val32.py`

### 不可触碰的红线

- 禁止修改任何生产源码文件（包括 `pt_agent/kernels/`、`pt_agent/export/`、`pt_agent/backends/`、`pt_agent/data/`、`pt_agent/planners/`、`pt_agent/runners/` 等全部既有模块），以及 `third_party/`、`src/`、`ckks-runtime`、`Dacapo` 与任何 `compiler_profiles/`。本轮零生产代码改动、零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_poseidon_gpu_*.py`、`test_r18a_*.py`、`test_r19a_*.py`–`test_r19f_*.py`、`test_r20a_*.py`）与既有的 `r19a`–`r20a` 实验脚本。
- 禁止修改冻结权重、`approximations.json` 或 `program.ptdsl` 的算术定义。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 CIFAR 报告集 `test[0:8000]`、确认集 `test[8000:8999]` 或 SST-2 确认／报告集 `2000..3871`。Arm 3 仅允许读取 CIFAR `test[9000:9032]`（即 `test-09000.records` 分片的第 `0..31` 行）。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r20b/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、实验脚本与验收规格：`experiments/r20b_bert_hybrid_and_resnet20_val32_eval.py`

提供 `--stage {mac, stage, a800}` 与 `--component {bert-layer0, resnet20}`（Mac 端按组件分进程运行，控制单进程 RSS `≤ 4 GiB`），支持参数：
- `--output`（默认 `$PT_RESULTS/r20b`）
- `--mac-summary`（默认 `<output>/mac-summary.json`）
- `--assets`（默认 `<output>/../r19a/mac-assets.json`）
- `--r19c-selection`（默认 `<output>/../r19c/selection.json`）
- `--r19d-stage`（默认 `<output>/../r19d/revised/stage`）
- `--r19f-stage`（默认 `<output>/../r19f/coverage-revised/stage`）
- `--r20a-stage`（默认 `<output>/../r20a/stage`）
- `--cifar-work-root`（可选，显式指定含 `platforms/aarch64-linux/results/agent-cifar-offline-records-r1804/cifar10-records/test-09000.records` 的 `poseidon-work` 根目录；未传时依次检查 `POSEIDON_WORK_ROOT` 与本机已保留目录 `/private/tmp/poseidon-r14a.Ap7XtPwR/inputs/poseidon-work`，找不到则明确报错退出）
- `--root`、`--build-root`、`--runner`（A800 阶段参数，与 `r20a_alap_bnfold_hybrid_eval.py` 一致）

### 2.1 `--stage mac`（Mac 离线验证与样本构造）

三个 Arm 命名常量：
- `BERT_HYBRID2 = 'bert-layer0-q43-alap-hybrid2'`
- `BERT_DIRECT = 'bert-layer0-q43-alap-direct'`
- `RESNET_VAL32 = 'resnet20-q50-alap-direct-val32'`

#### 组件 A：`--component bert-layer0`

1. 按 R20a Arm 3 相同冻结配置调用 `repack_program`（`scale_mode='s2c_v4', token_layout='multi_token', conv_schedule='standard', boot_atten_mode='pow2', boot_range_cap=0.24, atten_noise_weight=0.05`），核验 4 条冻结样本（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`）的元数据（`index`、`sample_id`、`tokens`）与打包输入槽逐项一致。
2. 分别调用导出包内 `trace_model.py`（均带 `--s2c-lazy-rescale --s2c-alap-levels`）发射两份 MLIR 轨迹：
   - **Arm 1 (`bert-layer0-q43-alap-hybrid2`)**：`--rotation-policy hybrid --rotation-min-uses 2`；
   - **Arm 2 (`bert-layer0-q43-alap-direct`)**：`--rotation-policy direct`。
3. 核验两份轨迹均与冻结 R19d/R20a BERT 保持完全一致的 Boot 契约（`_boot_check`，含全部 58 个 Boot 的输入层级、源节点、消费者、衰减系数与外部输入签名），并对全部 4 条冻结样本做独立理想回放（`_replay_trace`），核验每条样本最大数学误差 `≤ 1e-12`、幅值 `sites_over_0p90 == 0` 且 `max_boot_peak <= min(0.90, 1.35 * 0.24)`。

#### 组件 B：`--component resnet20`

1. 按 R20a Arm 1 相同冻结配置调用 `repack_program`（`scale_mode='s2c_q50p25', token_layout='token', conv_schedule='factorized', boot_atten_mode='xavg_int', boot_range_cap=0.12, atten_noise_weight=0.05`），调用 `trace_model.py` 带 `--s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct` 发射 `resnet20-q50-alap-direct-val32` 轨迹。
2. 核验其 Boot 契约与 R19f/R20a Arm 1 完全一致，并按与 R19f/R20a 相同的口径，在冻结 `train:0` 与 `_asset_inputs('resnet20', assets)` 返回的冻结校准输入（即实际传给 `repack_program` 的 `calibration`）上复核：`train:0` 相对 R19c 冻结参考误差 `≤ 1e-12`，该校准输入与 `train:0` 的 Boot 峰值均 `≤ min(0.90, 1.35 * 0.12)`（`0.162`）。
3. **构造 32 份留出验证样本 `val_00`..`val_31`（CIFAR `test[9000:9032]`）**：
   - 在读取前强制断言：分片路径为 `test-09000.records`，且请求的索引列表严格等于 `list(range(9000, 9032))`（任何落入 `[0, 9000)` 的索引立刻抛 `ValueError`）；通过 `pt_agent.data.cifar.heldout_set(32)`（或按相同 `MEAN=(0.485, 0.456, 0.406)`、`STD=(0.229, 0.224, 0.225)` 规范归一化读取 `test-09000.records` 行 `0..31`）加载 `(images, labels)`，其中 `images.shape == (32, 3, 32, 32)`、`labels.shape == (32,)`。
   - 逐张（`batch=1` 顺序处理，及时释放中间对象以遵守 Mac 单进程 RSS `≤ 4 GiB` 上限）处理 `i = 0..31`（样本名 `val_{i:02d}`，对应 `cifar_test_index = 9000 + i`）：
     - 使用导出包的 `runtime.pack_arrays([images[i:i+1]])` 打包输入；
     - 使用导出包的独立明文后端 `numpy_backend.NumpyBackend(32768, batch=1)` 运行 `runtime.invoke(backend, weights)` 得到 32,768 槽的近似程序参考输出 `ref_slots`；
     - 在同一张图上运行 `_replay_trace(tape, [packed[0][0]])` 得到轨迹回放输出 `actual` 与 25 个 Boot 站点的峰值 `peaks`，核验 `max(abs(actual[0] - ref_slots)) <= 1e-12`、所有 25 站均有有限峰值、`sites_over_0p90 == 0`；
     - 同时记录近似明文预测 `approx_predicted_class = int(np.argmax(ref_slots[:10]))`、top1–top2 logit 间隔 `approx_logit_margin`、真实标签 `label = int(labels[i])` 与独立精确 ReLU 明文前向预测 `exact_predicted_class`（直接基于冻结 `resnet20.npz` 权重做标准 NumPy Conv+BN+ReLU+AvgPool+Linear 前向，用于报告精确模型基线准确率）；
     - 写出标准 S2C 夹具文件 `samples/val_{i:02d}.json`（格式与 R20a `train:0.json` 完全一致：`format_version=1`、`tolerances={'atol': 1e-5, 'rtol': 1e-4}`、`inputs=[{'name': 'input_0', 'values': packed[0][0].tolist()}]`、`expected_outputs=[{'name': 'output_0', 'values': ref_slots.tolist()}]`）。

#### Mac 放行线（全部满足输出 `R20B_MAC_PASS`，否则停机报 `R20B_BLOCKED_MAC_GATE`）

- **Arm 1 (`bert-layer0-q43-alap-hybrid2`)**：
  - `frozen_boot_contract == True`，`boots == 58`，`ops['rescalec'] == 409`，`ops['rotatec'] == 1210`，`rotation_summary['distinct_offsets'] == 81`，`rotation_summary['rotation_min_uses'] == 2`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 17.5`（较下压前严格下降 `≥ 2.5` 层）；
  - 4 条冻结样本独立理想回放最大误差均 `≤ 1e-12`，`sites_over_0p90 == 0` 且 `max_boot_peak <= 0.324`。
- **Arm 2 (`bert-layer0-q43-alap-direct`)**：
  - `frozen_boot_contract == True`，`boots == 58`，`ops['rescalec'] == 409`，`ops['rotatec'] == 986`，`rotation_summary['distinct_offsets'] == 177`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 17.5`（较下压前严格下降 `≥ 2.5` 层）；
  - 4 条冻结样本独立理想回放最大误差均 `≤ 1e-12`，`sites_over_0p90 == 0` 且 `max_boot_peak <= 0.324`。
- **Arm 3 (`resnet20-q50-alap-direct-val32`)**：
  - `frozen_boot_contract == True`，`boots == 25`，`ops['rescalec'] == 593`，`ops['rotatec'] == 1213`，`rotation_summary['distinct_offsets'] == 77`，`s2c_alap_summary['emitted_encodes'] <= 2600`，`s2c_alap_summary['avg_rotate_level_after'] <= 13.5`；
  - 32 条留出样本索引严格等于 `9000..9031`；
  - `train:0` 与全部 32 条留出样本的独立理想回放最大误差均 `≤ 1e-12`；
  - `_asset_inputs('resnet20', assets)` 冻结校准输入及 `train:0` 峰值均 `≤ 0.162`；全部 `32 × 25 = 800` 次留出验证 Boot 评估满足 `sites_over_0p90 == 0` 且 `max_heldout_boot_peak <= 0.35`（实测预估 `0.2441`）；
  - 记录 `val32` 近似明文 Top-1 准确率与精确 ReLU 明文 Top-1 准确率。

### 2.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R20B_MAC_PASS`，将三个 Arm 的 `trace/`、`export/`、`samples/` 与 `selection.json` 打包至 `$PT_RESULTS/r20b/stage/`：
- `bert-layer0-q43-alap-hybrid2`（含 4 条冻结 BERT 样本）
- `bert-layer0-q43-alap-direct`（含 4 条冻结 BERT 样本）
- `resnet20-q50-alap-direct-val32`（含 `val_00.json`..`val_31.json` 及样本元信息清单 `val32_manifest.json`）

`selection.json` 同时嵌入 R19d／R19e／R19f／R20a 的历史 A800 汇总用于最终对照表生成。

### 2.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R20B_BLOCKED_A800_JOB`，禁止新建或取消任何 Slurm 作业。
- 执行顺序（每 Arm 间调用 `_settle_gpu`，每个 Arm 均先编译并执行 `audit_plan` 与 `audit_runtime_plan_only` 双审计，同时记录编译加主审计墙钟 `compile_and_audit_wall_s`）：
  1. **Arm 1 (`bert-layer0-q43-alap-hybrid2`)**：`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`、`--rotation-limit 81`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  2. **Arm 2 (`bert-layer0-q43-alap-direct`)**：`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`、`--rotation-limit 177`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  3. **Arm 3 (`resnet20-q50-alap-direct-val32`)**：`--s2c-profile s2c-first-degree59-da2-q50p25`、`--rotation-limit 77`、`--fixtures val_00.json,val_01.json,...,val_31.json` 32 样本单进程共享初始化实测。
- **逐遍核验要求（全部 4 + 4 + 32 = 40 次真密文运行，总计 232 + 232 + 800 = 1,264 次原生 GPU Boot）**：
  - 每次运行均须满足 `stage == 'complete'`、`host_boot_instructions == 0`、`real_ternary_secret == 'PASS'`、精确 Q/P 素数匹配、`native_boot_instructions` 匹配编译站点数、逐站 `runtime-trace` Boot 序号与输出 ValueId 完全匹配；
  - 同一 Arm 内全部样本的 `(shared_init_ms, shared_setup_ms)` 严格相同（证明共享初始化）；
  - BERT 评估必须直接使用与 R19d／R20a 一致的紧凑多 token 布局校验器（`r19b_bert_multitoken_eval._eval_slots` + `layout_from_record`），不得回退到旧分 token 格式。
- **Arm 3 (`val32`) 聚合统计字段**：
  - 分类指标：`ciphertext_top1_correct` / `32`、`ciphertext_top1_accuracy`、`approx_plaintext_agreement` / `32`、`exact_plaintext_agreement` / `32`、`approx_plaintext_top1_correct` / `32`、`exact_plaintext_top1_correct` / `32`；
  - 精度统计（跨全部 32 样本的 median / P95 / max）：全槽 `rel_L2`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`，另附 10 个有效 logit 槽的 `logits_rel_L2` 与 `logits_max_abs_real`；
  - 时延统计：`cold_online_ms`（`val_00`）、稳态 31 图（`val_01`..`val_31`）`steady_online_ms` 的 median / P95 / max、`steady_boot_median_ms` 中位数、`encode_submission_ms`、`key_generation_ms`、`shared_init_ms`、`shared_setup_ms`、`process_wall_s`、`amortized_wall_per_image_s`（`process_wall_s / 32`）、`allocated_peak_bytes`、`gpu_peak_mib`；
  - 独立判定：`original_tolerance_passed`（`k / 32`）与 `formal_security = "NOT_MET"`。
- **阶段判定**：
  - 全部 3 个 Arm（40 次真密文解码、1,264 次原生 GPU Boot）通过双审计与逐站核验，且同时满足：
    - **Arm 1 (`bert-layer0-q43-alap-hybrid2`)**：`native_boot_instructions == 58`、`rotation_keys == 81`、`key_generation_ms <= 90000.0`、4 样本 `online_execution_ms` 中位数 `<= 3550.0`、**BERT Tier-2 PASS**（3 条留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）；
    - **Arm 2 (`bert-layer0-q43-alap-direct`)**：`native_boot_instructions == 58`、`rotation_keys == 177`、`allocated_peak_bytes <= 50 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 3400.0`、**BERT Tier-2 PASS**（3 条留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）；
    - **Arm 3 (`resnet20-q50-alap-direct-val32`)**：全部 32 遍 `native_boot_instructions == 25` 与 `rotation_keys == 77`、`encode_submission_ms <= 185000.0`、稳态 31 图 `online_execution_ms` 中位数 `<= 3450.0`、32 图明密文一致率 `>= 31/32`、32 图密态 Top-1 准确率 `>= 31/32`、32 图 `rel_L2` 中位数 `<= 7.0e-4`、32 图 `rel_L2` 最大值 `<= 1.2e-3`、32 图 `max_abs_imag` 最大值 `<= 1.5e-5`；
    判定为 **`R20B_FULL_PASS`**；
  - 若全部 3 个 Arm 完成双审计与 40 遍真密文解码但任一性能或精度指标未达标，判定为 **`R20B_A800_COMPLETE_PARTIAL`**；
  - 写出 `$PT_RESULTS/r20b/a800-summary.json`（含 BERT `naf_pow2 / hybrid(2) / direct` 三点 Pareto 对照表与 ResNet-20 `val32` 逐图明细及历史对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 三、测试与验收清单

### 3.1 本轮新增单测：`pt_agent/tests/test_r20b_bert_hybrid_and_val32.py`

- **T1 (`test_t1_heldout_split_guard_rejects_report_and_confirm`)**：核验 `r20b` 的留出集索引校验仅允许 `range(9000, 9032)` 与分片 `test-09000.records`，对报告集索引（如 `0`、`7999`）、确认集索引（如 `8000`、`8999`）、越界索引（`10000`）及错误分片名均抛 `ValueError`。
- **T2 (`test_t2_val32_fixture_schema_and_aggregation`)**：构造合成 32 样本指标（含 1 遍冷启动与 31 遍稳态、已知分类与误差分布），核验：
  - 夹具构造器输出严格包含 `format_version=1`、`tolerances={'atol': 1e-5, 'rtol': 1e-4}`；
  - 聚合器准确计算 Top-1 准确率、明密文一致率、全槽及 10-logit `rel_L2` 的 median/P95/max、稳态 31 图时延中位数／P95（排除冷启动 `val_00`）、以及任意样本共享初始化时间不一致时抛 `ValueError`；
  - 阶段判定在全过、单指标超线（`R20B_A800_COMPLETE_PARTIAL`）下结果正确，且恒定保留 `formal_security == 'NOT_MET'`。
- **T3 (`test_t3_bert_hybrid2_and_direct_gate_logic`)**：构造 BERT `hybrid2`（`81` 密钥、`1,210` 旋转）与 `direct`（`177` 密钥、`986` 旋转）的 Mac 与 A800 汇总测试夹具，核验 Mac 放行线、A800 性能线与 Tier-2 判定（紧凑布局 `rel_l2_real_all_tokens` 与 `padding_max`）在达标与超差分支上均符合规格。

### 3.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r20b_*.py' -v
   ```
2. 定向既有回归（零修改旧测试，0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest \
     pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
     pt_agent/tests/test_r19f_xavg_int_atten.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r8e4_split.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20b_bert_hybrid_and_resnet20_val32_eval \
     --stage mac --output "$PT_RESULTS/r20b"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20b_bert_hybrid_and_resnet20_val32_eval \
     --stage stage --output "$PT_RESULTS/r20b" --mac-summary "$PT_RESULTS/r20b/mac-summary.json"
   ```
4. A800 真密文三档实测（仅在 `R20B_MAC_PASS` 后，上传 `stage/` 到既有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r20b_bert_hybrid_and_resnet20_val32_eval \
     --stage a800 --root "$REMOTE_R20B_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r20b/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

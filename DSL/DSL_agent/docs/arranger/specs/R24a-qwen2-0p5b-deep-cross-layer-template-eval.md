# R24a：真实预训练 Qwen2-0.5B 全 24 层结构剖析、深层泛化与跨层零重编模板复用 A800 验证

日期：2026-12-03  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R23a 与 R23b 已在真实 500M 参数 HuggingFace 预训练大模型 **Qwen2-0.5B** 的 Layer 0 上完整验证了注意力块（30 Boot、`5.772 s`）与全 4,864 宽 SwiGLU MLP 块（`R23B_A800_COMPLETE`，精确 8 分片、`0.0915%` 相对精确 L2、单层内 `1` 编译 + `7` 零重编模板复用）。本轮将验证从首层推进至 **全 24 层结构剖析与真实深层跨层泛化**，并在 **零生产代码改动** 前提下，于既有 A800 作业上完成 **跨层零 `hecate-opt` 模板复用**（每个目标层同时替换真实预训练权重与各层独立校准的 `approximations.json` 多项式系数）：
- **Arm 1（深层注意力跨层模板复用）**：连续 4 个真实深层 `Layer 17–20`（`steps=3` + `Newton(31, 4)` `RMSNorm`），`Layer 19` 仅做 **1 次 `hecate-opt` 发布编译**，`Layer 17 / 18 / 20` 全部走 `rebind_compiled_template` 零重编发布（共 16 次真密文解码、384 次原生 Boot）。
- **Arm 2（深层 SwiGLU MLP 跨层模板复用）**：连续 3 个真实深层 `Layer 17–19` 的 608 宽分片（`Newton(31, 4)` `RMSNorm` + `SiLU(cheb 31)`），`Layer 19` 仅做 **1 次 `hecate-opt` 发布编译**，`Layer 17 / 18` 全部走零重编发布（共 12 次真密文解码、168 次原生 Boot）。

---

## 1. 全 24 层实测结构发现与跨层零重编方案

Mac 端按层流式扫描真实 `Qwen2-0.5B` 全部 24 层（`layers.0..layers.23`，23 条校准提示 + 256 条留出提示）揭示了决定真实 500M LLM 密文部署架构的两项核心规律：

1. **83% 的深层注意力仅需 3–4 步因果 Softmax（首尾层为极端特例）**：
   - 仅首层 `L0`（分值跨度 `1,024`，纯跨度估 8 步、含 `inv_lo ≥ 0.003` 两遍校准 10 步）、尾层 `L23`（跨度 `1,171`，纯跨度估 9 步、两遍校准 10 步）以及 `L1`（7/8 步）、`L10`（7 步）需要高步数；其余 **20/24 层（83%）** 的原始分值跨度仅 `23–53`，其中 **13 层（`L7, L11..L22`，占 54%）仅需 `steps=3`**，**7 层（`L2..L6, L8..L9`，占 29%）仅需 `steps=4`**（两种口径下 `steps == 3` 与 `steps ≤ 4` 层数完全一致）。
   - 在 `Layer 17–20` 上，3 步因果 Softmax 将注意力块原生 Boot 由 Layer 0 的 `30` 降至 **`24`（-20%）**，密密乘由 `344` 降至 **`250`（-27%）**，Rescale 由 `581` 降至 **`410`（-29%）**，`sumM` 由 `250` 降至 **`193`（-23%）**，同时显著压低平方放大噪声。
2. **深层 Massive Activations 与既有 `Newton-RMSNorm` 零改动求解**：
   - 从 `Layer 3` 至 `Layer 22`（共 20 层），真实 LLM 的 token-0 巨幅激活使 `RMSNorm` 输入方差比从 Layer 0 的 `3.4×` 飙升至 **`854×`–`24,800×`**（方差峰值达 `~2,460`），到 `Layer 23` 回落至 `10.9×`。常规 `remez(15)` 与 `remez(31)` 在 `3,000×–10,000×` 方差域上相对误差高达 `32%–61%`。
   - 直接启用 `pt_agent` 已内置的 `rsqrt_method="newton", rsqrt_deg0=31, rsqrt_iters=4, rsqrt_fit="relative"`（零生产代码改动），在 `Layer 17–20`（含 `1.5×` 边界后方差比 `6,700×–10,060×`）将 `rsqrt` 逼近精度拉回 `~1e-5`–`1e-4`，全部 256 条留出提示保持 **0 越界**。
3. **跨层双替换模板复用（权重 + 每层独立多项式系数）**：
   - R21a 验证了合成权重同多项式复用，R23b 验证了同层内 8 分片同多项式复用；本轮将 `export/template_reuse.py::rebind_compiled_template` 推进至 **真实跨层复用**：目标层 `target_package_dir` 复用模板层的 `config/refresh_plan.json`（保持相同 Boot 放置与整数衰减链），同时写入该层自身校准生成的 `program.ptdsl`、`model.py` 与 `config/approximations.json`（含各层独有的 `rsqrt_domain`、`exp_domain`、`inv_domain`、`shift`、`inv_scale` 或 `silu_domain`），并配对加载该层真实权重 `.npz`。
   - Mac 原型已验证：Arm 1 全部 4 层（`L17–L20`）产出 **完全一致的 `structure_signature`**（每层替换 `5,707/5,938` 条编码载荷，理想误差 `≤ 1.42e-14`，全部 24 站 Boot 峰值 `≤ 0.6603`、`0` 站超 `0.90`）；Arm 2 全部 3 层（`L17–L19`）产出 **完全一致的 `structure_signature`**（每层替换 `3,177/3,204` 条编码载荷，理想误差 `≤ 1.78e-15`，全部 14 站 Boot 峰值 `≤ 0.6340`、`0` 站超 `0.90`）。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码：**0 个文件**（本轮不修改 `DSL/DSL_agent/scripts/pt_agent/` 下任何现有生产模块）。
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r24a_qwen2_0p5b_deep_cross_layer_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r24a_qwen2_0p5b_deep_cross_layer.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：全部现有 `pt_agent` 生产模块、`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、全部 17 组既有测试文件（R17a–R23b）、全部既往实验脚本（含 `r23a`、`r23b`、`r21a`）。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络或 SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离与逐层流式权重加载**：
   - 严格沿用授权划分 `s4-qwen-original-block-training-v1`（`seed=20261024`，共 459 条 `sample_ids`）：仅读取 `samples/calibration.npz`（23 条）与 `samples/heldout.npz`（256 条）；确认集（20 条）与报告集（160 条）读取计数必须为 0。
   - 全 24 层扫描与深层输入构造必须 **逐层按需读取并立即释放**（每次仅驻留单层 12 张量约 `120 MB` + 4 个 RoPE 张量），严禁一次性全量读入 3.97 GB `weights.npz`。
   - **独立块输入口径**：每个深层（`L17–L20`）的注意力块与 MLP 块均在精确前序层输出张量上独立评测；严禁将上游解密密文再加密后拼接跨层链路。
5. **独立口径与惰性导入**：
   - 数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
   - `r24a_qwen2_0p5b_deep_cross_layer_eval.py` 顶层仅导入标准库、`numpy` 与轻量共用常量工具；Mac 专属校准/重打包/发射依赖（`export.gpu`、`transformer_tensor`、`r15a_gpu_replan_eval` 等）必须惰性导入在 Mac 分支函数内，确保 `a800` 子命令在 Linux 节点零报错启动。
6. **Mac 资源守卫**：Mac 每个独立阶段子进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r24a/`，登记追加到同目录 `registry.jsonl`） |
| 真实 Qwen2-0.5B 权重文件 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2a2/qwen-restored/pt_agent_results/qwen-normalization-rebased-20261115/work/import/model_info/graph/weights.npz`（只读；逐层按需读取，含全 24 层与 4 个共享 RoPE 张量 `u4.public.n32/n37/n39/n44`） |
| 授权样本与划分目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/qwen05b-samples/model`（只读；含 `model_info.json`、`samples/calibration.npz`、`samples/heldout.npz`） |
| R23a 冻结参考与分层清单 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/val16_manifest.json`（只读；沿用冻结 `REP4_POSITIONS = (14, 8, 0, 9)` 对应长度 `(4, 12, 25, 32)`）与 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/a800-summary.json`（只读；用于 Layer 0 vs 深层对照） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用、设备 UUID 不一致或锁定二进制不可执行，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 实验脚本规格：`r24a_qwen2_0p5b_deep_cross_layer_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r24a_qwen2_0p5b_deep_cross_layer_eval.py` 实现 `mac` 与 `a800` 子命令以及 Mac 本地独立复核入口 `verify_a800(output)`。复用既有 `export/template_reuse.py`、`export/gpu.py`、`export/transformer_codegen.py`、`r15a` 的 `run_component`、`r19a` 的 `_trace_instructions`/`_replay_trace`、`r21a` 的 `_rebind_ideal_tape`/`_audit_key`/`_binding_report` 及 `r23a`/`r23b` 的划分与评分辅助逻辑（均只读导入，零修改历史文件）。

### 4.1 锁定常量、双臂结构与预期发射图六元组

- **通用接口**：`LENGTH = 32`、`WIDTH = 896`、`SHARD_WIDTH = 608`、`SLOTS = 32768`、`OUT_LAYOUT = MultiTokenLayout(32768, 32, 896, 2048)`、`REP4_POSITIONS = (14, 8, 0, 9)`、`REP4_TAGS = ("val_14", "val_08", "val_00", "val_09")`、`REP4_LENGTHS = (4, 12, 25, 32)`、`TEMPLATE = dict(rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True, s2c_alap_levels=True)`。
- **Arm 1（深层注意力跨层模板复用）**：
  - `ARM_ATTN = "qwen05b-deep-attn-l19-template-hybrid8"`、`ATTN_MODEL = "qwen2_0p5b_deep_attn"`
  - 层集合：`ATTN_LAYERS = (17, 18, 19, 20)`，模板层 `ATTN_TEMPLATE_LAYER = 19`，零重编复用层 `(17, 18, 20)`。
  - 统一规范权重键（每层 12 张量，加载自 `original.model.layers.{lid}.*` + 4 个共享 RoPE）：
    `layer.input_layernorm.weight` `(896,)`、`layer.self_attn.{q,k,v}_proj.{weight,bias}`、`layer.self_attn.o_proj.weight` `(896,896)`、`u4.public.n32/n37/n39/n44`。
  - PT-DSL 算子配置：`rmsnorm(..., eps=1e-06, rsqrt_method='newton', rsqrt_deg0=31, rsqrt_iters=4, rsqrt_fit='relative')`；`softmax(..., keep='causal', steps=3, exp_method='cheb', exp_deg=11, inv_method='remez', inv_deg=31, inv_fit='relative', step_inv_method='remez', step_inv_domain=(0.012, 1.5), step_inv_deg=15, step_inv_fit='relative', final_inv_method='newton', final_inv_domain=(0.012, 1.5), final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative', row_scale='sqrt')`。
  - 预期图六元组 `(boots, mulcc, rescalec, rotatec, rot_keys, sumM)`：**`(24, 250, 410, 2402, 64, 193)`**（`encodes=5938`, `mulcp=11804`, `inputs=3`, `outputs=2`）。
- **Arm 2（深层 SwiGLU MLP 跨层模板复用）**：
  - `ARM_MLP = "qwen05b-deep-mlp-l19-template-hybrid8"`、`MLP_MODEL = "qwen2_0p5b_deep_mlp_shard608"`
  - 层集合：`MLP_LAYERS = (17, 18, 19)`（均取 `shard_0`，即通道 `[0:608)`），模板层 `MLP_TEMPLATE_LAYER = 19`，零重编复用层 `(17, 18)`。
  - 统一规范权重键（每层 4 张量）：
    `layer.post_attention_layernorm.weight` `(896,)`、`shard.gate_proj.weight` `(608,896)`、`shard.up_proj.weight` `(608,896)`、`shard.down_proj.weight` `(896,608)`。
  - PT-DSL 算子配置：`rmsnorm(..., eps=1e-06, rsqrt_method='newton', rsqrt_deg0=31, rsqrt_iters=4, rsqrt_fit='relative')`；`act(g, fn='silu', method='cheb', deg=31)`。
  - 预期图六元组 `(boots, mulcc, rescalec, rotatec, rot_keys, sumM)`：**`(14, 74, 120, 854, 22, 2876)`**（`encodes=3204`, `mulcp=6280`, `inputs=2`, `outputs=2`）。

### 4.2 跨层目标包构造辅助函数（`build_rebind_package`）

在 `r24a_qwen2_0p5b_deep_cross_layer_eval.py` 中实现确定性函数 `build_rebind_package(template_package_dir, target_program_text, target_approximations, dest_dir)`：
- 复制 `template_package_dir`（保留相同的 `config/refresh_plan.json`、`config/operator-spec.json`、`config/moduli.json` 与运行时核心代码）到全新 `dest_dir`；
- 通过 `_gpu_program(target_program_text, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_token')` 与 `export.transformer_codegen.generate` 仅替换 `dest_dir/program.ptdsl`、`dest_dir/<model_name>/model.py` 与 `dest_dir/config/approximations.json`（强校验程序名与模板 `config/model.json['name']` 一致、原 `dest_dir` 不存在）；
- 返回 `dest_dir` 供 `capture_package_template` 与 `rebind_compiled_template` 直接使用。

### 4.3 Mac 阶段（独立子进程，每进程强检 `guard_peak_rss_bytes ≤ 4.0 GiB`）

组件顺序：`COMPONENTS = ("profile24", "calibrate", "heldout", "repack_attn", "repack_mlp", ARM_ATTN, ARM_MLP)`：

1. **`profile24`（全 24 层流式结构剖析与目标层精确输入缓存）**：
   - 调用 `r23a.validate_split` 校验划分（`confirm_sample_reads=0, report_sample_reads=0`）；
   - 逐层流式（每次仅加载 1 层，算完立刻 `del`）在 23 条 `calibration.npz` 与 256 条 `heldout.npz` 上运行精确 float64 前向，记录全 24 层（`L0..L23`）的 `sc_range`、自动推导 `steps`、`v1_range`/`v1_ratio`、`v2_range`/`v2_ratio`、`g_range` 及标准留出越界标志，写出 `layer24-profile.json`；
   - 强校验：`len(layers) == 24`、`steps == 3` 的层数为 **13**、`steps <= 4` 的层数为 **20**，且 `L17–L20` 的注意力均满足 `steps == 3`、`0` 越界，`L17–L19` 的 MLP 均满足 `0` 越界；
   - 将 `L17–L20` 的校准输入 `cal_attn_x_{lid}.npy` `(23,32,896)`、留出输入 `held_attn_x_{lid}.npy` `(256,32,896)` 与 `L17–L19` 的校准/留出 MLP 输入 `cal_mlp_r_{lid}.npy`、`held_mlp_r_{lid}.npy` 落盘至 `r24a/inputs/`（并保存各层精确权重子集至 `r24a/weights/attn_l{lid}.npz` 与 `r24a/weights/mlp_l{lid}_s0.npz`）。
2. **`calibrate`（各层独立纯校准拟合，仅用 23 条校准样本）**：
   - 对 `ATTN_LAYERS = (17, 18, 19, 20)` 分别用其 23 条 `cal_attn_x_{lid}.npy` 执行两遍纯校准（与 R23a 同口径），强校验全部 4 层均精确收敛到 `steps == 3`、`nonlinear_points == 6`（`rsqrt`, `exp`, `inv`, `step_inv[0..1]`, `final_inv`）、`row_scale == 'sqrt'`，写出各层 `attn_l{lid}.ptdsl` 与 `attn_l{lid}_approx.json`；
   - 对 `MLP_LAYERS = (17, 18, 19)` 分别用其 23 条 `cal_mlp_r_{lid}.npy` 在完整 4,864 通道上观测 `v2` 与 `g`（逐层按需读取原 `weights.npz` 对应层的 2 个张量并释放），按 `rsqrt_margin=1.5`、`act_margin=0.25` 写出各层 `mlp_l{lid}_s0.ptdsl` 与 `mlp_l{lid}_s0_approx.json`（强校验每层 `nonlinear_points == 2`）。
3. **`heldout`（全部 256 条留出明文校验与 `REP4` 参考落盘）**：
   - 对 `ATTN_LAYERS`（4 层）与 `MLP_LAYERS`（3 层），分别在全部 **256 条**留出样本上运行精确参考与冻结近似参考（`_table_evaluator`），强校验：
     - 4 个注意力层全部 6 处非线性点（共 24 项）`violations == 0`，256 条全令牌与有效令牌相对精确 L2 中位 `≤ 5.0e-4`、最大 `≤ 1.0e-3`；
     - 3 个 MLP 层全部 2 处非线性点（共 6 项）`violations == 0`，256 条 `shard_0` 全令牌与有效令牌相对精确 L2 中位 `≤ 5.0e-3`、最大 `≤ 7.0e-3`（2026-12-07 修订：深层 `L17–L19` 全 4,864 通道 `SiLU` 校准域宽 `25.1–31.5`，`cheb(31)` 固有明文逼近误差实测为中位 `1.04e-3–4.15e-3`、最大 `1.17e-3–5.24e-3`，A800 阶段全部指标保持不变）；
   - 校验 `REP4_POSITIONS` 有效令牌数严格为 `(4, 12, 25, 32)`，写出 `rep4_manifest.json` 以及各层 `REP4` 精确输入、精确输出与冻结近似输出 `.npy`（`r24a/refs/`）与 `plaintext-quality.json`。
4. **`repack_attn` 与 `repack_mlp`（仅对模板层 `Layer 19` 各重打包 1 次）**：
   - 仅用 `Layer 19` 的 23 条校准输入分别调用 `repack_program`（`scale_mode='s2c_q50p25', token_layout='multi_token', boot_atten_mode='xavg_sens', boot_range_cap=0.36, atten_noise_weight=0.05, latency_model='profile'`）：
     - `repack_attn`：强校验 `boots == 24`、`sumM == 193`、`layout == 'multi_token'`、`gap == 1`、`peak_rss ≤ 4.0 GiB`；
     - `repack_mlp`：强校验 `boots == 14`、`sumM == 2876`、`layout == 'multi_token'`、`gap == 1`、`peak_rss ≤ 4.0 GiB`。
5. **`ARM_ATTN` 与 `ARM_MLP`（模板发射、跨层同签名验证、28-bit 编码审计与 28 份理想回放）**：
   - **`ARM_ATTN`**：
     - 对模板层 `L19` 运行 `trace_model.py`（`hybrid`, `min-uses 8`, `lazy-rescale`, `alap-levels`），强校验图六元组 `(24, 250, 410, 2402, 64, 193)`、`encodes == 5938`、`mulcp == 11804`、`inputs == 3`、`outputs == 2`、`boots == 24`；
     - 对 `L17, L18, L20` 调用 `build_rebind_package` 生成各层目标包（写入 `staged/{ARM_ATTN}/packages/layer_{lid}/`），对全部 4 层依次调用 `capture_package_template(..., **TEMPLATE)`，强校验全部 4 层 `structure_signature` 与 `L19` 完全相同、`encode_count == 5938`、`earth_boots` 完全一致，且 `L17 / L18 / L20` 相对 `L19` 替换的编码载荷数均 `≥ 5,500`（预期 `5,707`）；
     - 依次对 4 层 × `REP4`（共 **16 份**夹具）执行独立 `_replay_trace`（每层完成后释放重绑定磁带并 `gc.collect()`），强校验全部 16 份满足 `1e-12 + 1e-12*|ref|`、`max_boot_peak ≤ 0.70`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`；
     - 对 `L19` 全部 5,938 条编码执行 28-bit IFFT 量化自检（`sparse-encode-audit-attn.json`），强校验最大单槽绝对误差 `≤ 5.0e-5`（预期 `1.75e-6`）且 4 条 `REP4` 量化回放相对 L2 `≤ 1.0e-3`（预期 `~1.5e-5`）。
   - **`ARM_MLP`**：
     - 对模板层 `L19` 运行 `trace_model.py`（`hybrid`, `min-uses 8`, `lazy-rescale`, `alap-levels`），强校验图六元组 `(14, 74, 120, 854, 22, 2876)`、`encodes == 3204`、`mulcp == 6280`、`inputs == 2`、`outputs == 2`、`boots == 14`；
     - 对 `L17, L18` 调用 `build_rebind_package` 生成各层目标包（写入 `staged/{ARM_MLP}/packages/layer_{lid}/`），对全部 3 层依次调用 `capture_package_template(..., **TEMPLATE)`，强校验全部 3 层 `structure_signature` 与 `L19` 完全相同、`encode_count == 3204`、`earth_boots` 完全一致，且 `L17 / L18` 相对 `L19` 替换的编码载荷数均 `≥ 3,000`（预期 `3,177`）；
     - 依次对 3 层 × `REP4`（共 **12 份**夹具）执行独立 `_replay_trace`，强校验全部 12 份满足 `1e-12 + 1e-12*|ref|`、`max_boot_peak ≤ 0.70`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`；
     - 对 `L19` 全部 3,204 条编码执行 28-bit IFFT 量化自检（`sparse-encode-audit-mlp.json`），强校验最大单槽绝对误差 `≤ 5.0e-5` 且 4 条 `REP4` 量化回放相对 L2 `≤ 3.0e-3`（预期 `~1.0e-3`）。
6. 全部通过后组装 `r24a/stage/`（含模板包、各层目标重绑定包、各层权重、全部 28 份夹具、`rep4_manifest.json`、精确/近似参考 `.npy`、`layer24-profile.json`、`selection.json` 含双臂 `template_signature`），写出 `r24a/mac-summary.json`（`status: "R24A_MAC_PASS"`）。

### 4.4 A800 阶段（`a800` 子命令、双臂跨层重绑定与验收标准）

1. **前置核查**：确认既有作业 `5475094 / gpu2`、`GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、锁定 `hecate-opt` 与 runner 均可用，且 `stage/selection.json` 为 `R24A_MAC_PASS`。
2. **Arm 1（`qwen05b-deep-attn-l19-template-hybrid8`，1 次编译 + 3 次跨层零重编复用，16 次解码 / 384 次原生 Boot）**：
   - **`layer_19`（模板编译）**：调用 `hecate-opt` 执行 1 次 release 编译与 `audit_compile_runtime_plan_only`（强校验 24 Boot、3 输入、2 输出、`format_version ∈ (2,3)`、无 `waterline`、存在 `release` 步、`hecate_opt_invocations == 1`），`r19c._settle_gpu(root)` 后以 `--rotation-limit 64` 共享初始化运行 `REP4` 4 份夹具。
   - **`layer_17 / layer_18 / layer_20`（3 次跨层零重编复用）**：逐层结算 GPU 后调用：
     ```python
     rebind_compiled_template(
         attn_l19_plan_path, attn_signature, stage/ARM_ATTN/'packages'/f'layer_{lid}',
         stage/'weights'/f'attn_l{lid}.npz', layer_dir/'rebound',
         bundle_id=f'qwen05b-deep-attn-l{lid}-hybrid8', audit=True, **TEMPLATE,
     )
     ```
     记录 `hecate_opt_invocations = 0`，强校验 `structure_signature == attn_signature`、`encode_count == 5938`、`boot_count == 24`、物理 Boot 合约（`_audit_key`）与 `layer_19` 一致、替换载荷数 `≥ 5,500`、`plaintext_bundle.id` 在 4 层两两互异；随后以 `--rotation-limit 64` 共享初始化运行该层 `REP4` 4 份夹具。
   - **双口径评分**：对每层每条样本，除常规 `score_hidden` 评定残差块输出 `r = x + Attn(x)` 外，同步扣除输入 `x` 评定 **纯注意力增量 `delta = r - x`** 相对精确与近似增量的全令牌/有效令牌相对 L2 与余弦相似度（避免巨幅激活残差掩盖注意力误差）。
3. **Arm 2（`qwen05b-deep-mlp-l19-template-hybrid8`，1 次编译 + 2 次跨层零重编复用，12 次解码 / 168 次原生 Boot）**：
   - **`layer_19`（模板编译）**：调用 `hecate-opt` 执行 1 次 release 编译与 `audit_compile_runtime_plan_only`（强校验 14 Boot、2 输入、2 输出、`hecate_opt_invocations == 1`），结算 GPU 后以 `--rotation-limit 22` 共享初始化运行 `REP4` 4 份夹具。
   - **`layer_17 / layer_18`（2 次跨层零重编复用）**：逐层结算 GPU 后调用 `rebind_compiled_template` 绑定 `stage/ARM_MLP/packages/layer_{lid}` 与 `stage/weights/mlp_l{lid}_s0.npz`（`bundle_id=f'qwen05b-deep-mlp-l{lid}-s0-hybrid8'`，`hecate_opt_invocations = 0`），强校验结构、Boot 合约、替换载荷数 `≥ 3,000` 与互异 `bundle_id`，随后以 `--rotation-limit 22` 共享初始化运行该层 `REP4` 4 份夹具。
4. **阶段验收标准（全部通过判 `R24A_A800_COMPLETE`；若全部 28 次真密文解码、552 次原生 Boot 与 5 次跨层零重编模板审计均通过但存在阶段指标未达标，则判 `R24A_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen05b-deep-attn-l19-template-hybrid8`，4 层 `L17–L20`） | Arm 2（`qwen05b-deep-mlp-l19-template-hybrid8`，3 层 `L17–L19` `s0`） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `24 / 0` 每层（16 次解码共 **384 次**逐站核验；较 L0 减 20%） | `14 / 0` 每层（12 次解码共 **168 次**逐站核验） |
| 跨层零重编模板复用 | `3/3` 目标层 `hecate_opt_invocations == 0`、结构与 Boot 合约全同、载荷替换均 `≥ 5,500`；重绑定加审计中位 `≤ 16.0 s`、加速比 `≥ 2.8×`、4 层离线总耗时 `≤ 0.50 × (4 × L19编译耗时)` | `2/2` 目标层 `hecate_opt_invocations == 0`、结构与 Boot 合约全同、载荷替换均 `≥ 3,000`；重绑定加审计中位 `≤ 10.0 s`、加速比 `≥ 2.8×`、3 层离线总耗时 `≤ 0.60 × (3 × L19编译耗时)` |
| 残差输出 `r` 相对近似与精确 L2（全 / 有效令牌） | 全部 16 次解码中位 `≤ 5.0e-4`、最大 `≤ 2.0e-3`；最小余弦 `≥ 0.99999` | — |
| **纯块增量**相对近似与精确 L2（全 / 有效令牌） | 注意力纯增量 `Attn(x) = r - x` 中位 `≤ 1.0e-2`、最大 `≤ 2.0e-2`；最小余弦 `≥ 0.999` | MLP 分片纯增量 `d_0` 中位 `≤ 1.5e-2`、最大 `≤ 2.5e-2`；最小余弦 `≥ 0.999` |
| 36,864 填充槽与虚部误差 | 填充槽实虚误差均 `≤ 1.0e-4`；`rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-3` | 填充槽实虚误差均 `≤ 1.0e-4`；`rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-3` |
| 在线执行延迟（每层 4 样本中位） | 全部 4 层均 `≤ 6.00 s`（预期 `~4.7–5.1 s`，快于 R23a L0 `5.772 s`） | 全部 3 层均 `≤ 3.20 s`（预期 `~2.1–2.4 s`） |
| 峰值活分配显存 | 全部 4 层均 `≤ 56.0 GiB`（预期 `~53.1 GiB`） | 全部 3 层均 `≤ 46.0 GiB`（预期 `~39.5–41.0 GiB`） |

5. **回传、Mac 独立复核与登记**：
   - 在 `a800-summary.json` 输出全 24 层结构统计与 13 层 `steps=3` 跨层离线耗时外推（`1` 编译 + `12` 重绑定 vs `13` 编译）、R23a Layer 0 vs R24a 深层注意力对照、双臂模板重绑定汇总与加速比、逐层逐样本双口径指标，以及独立字段 `original_tolerance_passed_count`（`x/28`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r24a/`（保留全部 `*.runtime-plan.json`、`runtime-plan-only-audit.json`、`agent_boot_trace.json`、`compilation.json`、`session/execution.json` 与全部 28 份 `decoded.json`/`report.json`/`runtime-trace.csv.rank0.csv`/`fixture.json`/`metrics.json`；回传跳过 `*.bundle/data.bin`）。
   - 在 Mac 本地运行 `verify_a800` 独立复核全部 **28 份**真密文解码、**552 次**原生 Boot 逐站身份、**5 次**跨层零重编模板记录以及注意力纯增量与 MLP 指标，写入 `a800-verification.log`，并追加到 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r24a_qwen2_0p5b_deep_cross_layer.py`（T1–T4）

1. **T1（`build_rebind_package` 跨层双替换模板闭环）**：在微型合成 `MultiTokenLayout` 模型（含 `rmsnorm(newton)` 与 `act(silu)`）上生成两个具有 **不同权重** 与 **不同校准定义域及多项式系数（`approximations.json`）** 的层程序；验证 `build_rebind_package` 仅替换 `program.ptdsl`、`model.py` 与 `config/approximations.json` 并保留原 `refresh_plan.json`；验证 `capture_package_template(..., **TEMPLATE)` 产出相同 `structure_signature`、替换载荷数准确，且 `rebind_compiled_template(..., audit=True, **TEMPLATE)` 写出新 bundle 与审计报告，重放输出与目标层不同多项式/权重的参考误差 `≤ 1e-12`；同时验证程序名不匹配或目标目录已存在时抛出异常。
2. **T2（Massive-Activation `Newton-RMSNorm` 校准与纯增量评分）**：在方差跨度 `3,000×` 的合成输入上验证 `rsqrt_method='newton', rsqrt_deg0=31, rsqrt_iters=4, rsqrt_fit='relative'` 相对精度优于 `1e-4`；验证 `score_attention_with_delta` 同时正确计算残差输出 `r` 与纯增量 `r - x` 的全令牌/有效令牌相对 L2、余弦相似度与填充误差，并拒绝非法输入形状。
3. **T3（R24a 双臂阶段判据与 5 次跨层重绑定强检）**：构造合成双臂证据验证 `R24A_A800_COMPLETE` 判定、任意单项（如注意力纯增量超限、重绑定加速比不足、延迟或显存超限）触发 `R24A_A800_COMPLETE_PARTIAL`、目标层出现 `hecate_opt_invocations != 0` 或 `boot_contract_match=False` 或重复 `bundle_id` 时抛出 `ValueError`，以及独立保留 `original_tolerance_passed_count` 与 `formal_security = "NOT_MET"`。
4. **T4（Linux A800 惰性导入与 CLI 边界）**：在干净子进程中仅导入 `r24a_qwen2_0p5b_deep_cross_layer_eval`，验证未触发 `pt_agent.export.gpu`、`pt_agent.transformer_tensor` 与 `pt_agent.experiments.r15a_gpu_replan_eval` 的顶层导入，且 CLI 拒绝缺失必填参数。

### 5.2 必跑测试命令

覆盖本轮 T1–T4 及全部 **17** 组现役既有回归（含 R17a–R23b，共 76 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r24a_*.py' -v
PYTHONPATH=".:pt_agent/tests" python3 -m unittest \
  pt_agent/tests/test_r17a_modular_pipeline.py \
  pt_agent/tests/test_r19a_s2c_gpu_v4.py \
  pt_agent/tests/test_r19b_multi_token.py \
  pt_agent/tests/test_r19c_s2c_opt.py \
  pt_agent/tests/test_r19f_xavg_int_atten.py \
  pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
  pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
  pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py \
  pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py \
  pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py \
  pt_agent/tests/test_r21a_offline_gen_and_template_compile.py \
  pt_agent/tests/test_r22a_bert_full_e2e.py \
  pt_agent/tests/test_r22b_qwen2_full_e2e.py \
  pt_agent/tests/test_r22c_softmax_head_fusion.py \
  pt_agent/tests/test_r22d_sparse_encode_guard.py \
  pt_agent/tests/test_r23a_qwen2_0p5b_layer0_attn.py \
  pt_agent/tests/test_r23b_qwen2_0p5b_layer0_mlp.py -v
```

全部定向测试（T1–T4）与 17 组现役既有回归（76 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R24a 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R24A_A800_COMPLETE`、`R24A_A800_COMPLETE_PARTIAL` 或阻塞状态），给出全 24 层剖析摘要、双臂跨层实测表（含 `1` 次编译 vs 跨层零重编加速比、注意力残差与纯增量双口径精度，以及与 R23a Layer 0 的对比）；
2. 改动文件与测试输出摘要（确认生产文件改动数为 0）；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

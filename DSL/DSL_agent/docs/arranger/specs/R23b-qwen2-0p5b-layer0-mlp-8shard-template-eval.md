# R23b：真实预训练 Qwen2-0.5B Layer 0 完整 4,864 宽 SwiGLU MLP 精确 8 分片与零重编模板复用 A800 验证

日期：2026-12-03  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R23a 已在真实 500M 参数 HuggingFace 预训练大模型 **Qwen2-0.5B** 的 Layer 0 注意力块（`D=896, H=14, kv_heads=2, d_h=64, L=32`）上完成双档发布编译与 20 次真密文解码（600 次原生 Boot 逐站核验，全令牌相对精确 L2 `1.23% / 1.43%`，余弦相似度 `> 0.9998`，在线中位 `5.772 s / 5.016 s`）。本轮完成真实 `Qwen2-0.5B` Layer 0 的另一半核心计算——完整 **4,864 宽 SwiGLU MLP 块**（`Post-Attention RMSNorm -> gate_proj(4864×896) -> SiLU -> up_proj(4864×896) -> mul -> down_proj(896×4864) + Residual`），通过精确 `8 × 608 = 4,864` 自包含分片与 R21a 零 `hecate-opt` 模板重绑定机制（`1` 次编译 + `7` 次模板重绑定），在 **零生产代码改动** 前提下，于既有 A800 作业完成全部 8 个真实预训练分片的真密文推理与完整 4,864 宽隐状态精准重构。

---

## 1. 精确 `8 × 608` 自包含分片与零重编模板复用方案

将真实 `Qwen2-0.5B` Layer 0 完整 4,864 宽 MLP 映射到 `MultiTokenLayout(32768, 32, 896, stride=2048)` 时，直接单片发射会产生 `19,634` 条 32,768 槽明文常量（A800 显存预计约 `125 GiB`，超出 80 GiB 单卡容量与 Mac 4.0 GiB 内存上限）。利用 SwiGLU 下投影的严格线性可加性，令 `s ∈ {0, ..., 7}`、`[lo_s, hi_s) = [608s, 608(s+1))`：

$$\mathrm{MLP}(r) = \sum_{s=0}^{7} W_{\mathrm{down}, s}\Big(\mathrm{SiLU}\big(W_{\mathrm{gate}, s}\,\mathrm{RMSNorm}(r)\big) \odot \big(W_{\mathrm{up}, s}\,\mathrm{RMSNorm}(r)\big)\Big)$$

每个分片程序 `qwen2_0p5b_layer0_mlp_shard608` 均从完整的块输入密文 `r`（2 条 32,768 槽密文）出发，在密文内独立执行 `Post-Attention RMSNorm -> gate_s(608×896) -> SiLU(cheb 31) -> up_s(608×896) -> mul -> down_s(896×608)`，直接产出同布局的分片输出 `d_s`（2 条 32,768 槽密文）：

1. **数学严格等价与零中间解密**：块内无任何中间解密再加密；将 8 个分片输出密文与残差密文 `r` 线性相加（`y = r + sum_{s=0}^7 d_s`）与单片 4,864 宽前向逐元素吻合至 `≤ 1e-12`。
2. **全 8 分片统一多项式与共享模板签名**：在 23 条授权校准提示上对完整 4,864 通道一次观测，得到覆盖全部 8 分片的统一 `rsqrt_domain`（`remez(15)`, `relative`）与 `silu_domain`（`cheb(31)`）。Mac 原型验证表明：256 条留出提示在两处非线性点保持 **0 越界**，完整 4,864 宽明文近似相对精确 L2 中位数仅 **`1.331e-4`**（最大 `1.588e-4`）；`repack_program` 单进程峰值 RSS 仅 **`1.78 GiB`**（`boots=6, sumM=94`）；全部 8 个真实预训练分片（`shard_0`..`shard_7`）通过 `export/template_reuse.py::capture_package_template` 产出**完全相同的 `structure_signature`**（每分片 `3,135` 条编码、6 处 Boot 输入峰值最高 `0.4131 ≤ 0.55`），使 A800 只需对 `shard_0` 调用 1 次 `hecate-opt`，其余 7 个真实分片全部走 `rebind_compiled_template` 零重编发布。
3. **相对历史 `TokenLayout(16384)` 基线的算子缩减**：完整 4,864 宽 MLP 在历史 `TokenLayout(16384)` 下需 `mul_cc = 672`、`mul_cp = 99,968`、`rot = 68,928`（`1,040` 个旋转偏移）、32 条输出密文；本轮 `8 × 608` `MultiTokenLayout(32768)` 全 8 分片总计仅需 **`336` 次密密乘（降 2.0 倍）**、**`49,904` 次明密乘（降 2.0 倍）**、**`6,800 / 3,344` 次旋转（`hybrid8` 降 10.1 倍、`direct` 降 20.6 倍）**、**`22 / 73` 个旋转密钥（降 47.3 / 14.2 倍）**、每分片 **6 次原生 Boot** 与 **2 条输出密文（降 16 倍）**。
4. **28-bit 编码与实测噪声鲁棒性**：Mac 28-bit 规范嵌入 IFFT 审计表明，全部 3,135 条编码最大单槽绝对量化误差仅 **`3.91e-7`**，4 条代表样本量化回放相对 L2 仅 `4.25e-6`–`5.56e-6`；按 R23a 实测 `q50p25` 噪声底仿真，单分片相对精确 L2 仅 `1.4e-4`–`3.6e-4`。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码：**0 个文件**（本轮不修改 `DSL/DSL_agent/scripts/pt_agent/` 下任何现有生产模块）。
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r23b_qwen2_0p5b_layer0_mlp_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r23b_qwen2_0p5b_layer0_mlp.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：全部现有 `pt_agent` 生产模块（含 `backends/`、`dsl/`、`kernels/`、`export/`、`plan.py`、`lower.py`、`transformer_lower.py`、`transformer_tensor.py`）、`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、全部 16 组既有测试文件（R17a–R23a）、全部既往实验脚本（含 `r23a_qwen2_0p5b_layer0_attn_eval.py` 与 `r21a_offline_gen_and_template_compile_eval.py`）。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络或 SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离与按需权重读取**：
   - 严格沿用授权划分 `s4-qwen-original-block-training-v1`（`seed=20261024`，共 459 条 `sample_ids`）：校准与重打包仅读 `samples/calibration.npz`（23 条），留出验证仅读 `samples/heldout.npz`（256 条）；确认集（20 条）与报告集（160 条）读取计数必须为 0。
   - 严禁全量加载 3.97 GB `weights.npz`（559 张量）：`calibrate` 与 `heldout` 阶段仅按键名加载 Layer 0 注意力 12 个张量（`15.22 MB`，仅用于计算精确 Layer 0 注意力输出 `r` 作为 MLP 输入）与 Layer 0 MLP **4 个张量**（`104.60 MB`）；其余 543 个张量全程禁止读取。
   - **独立块输入口径**：本轮评估真实 Layer 0 MLP 块在精确注意力输出 `r` 上的密文计算；严禁将 R23a 解密后的注意力密文输出作为再加密输入拼装跨块链路。
5. **独立口径与惰性导入**：
   - 数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
   - `r23b_qwen2_0p5b_layer0_mlp_eval.py` 的顶层模块导入仅保留标准库、`numpy` 与轻量共用常量工具；Mac 专属校准/重打包/发射依赖（`export.gpu`、`transformer_tensor`、`r15a_gpu_replan_eval` 等）必须惰性导入在 Mac 分支函数内，确保 `a800` 子命令在 Linux 计算节点零报错启动。
6. **Mac 资源守卫**：Mac 每个独立阶段子进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r23b/`，登记追加到同目录 `registry.jsonl`） |
| 真实 Qwen2-0.5B 权重文件 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2a2/qwen-restored/pt_agent_results/qwen-normalization-rebased-20261115/work/import/model_info/graph/weights.npz`（只读；仅按键读取 Layer 0 Attn 12 张量 + MLP 4 张量） |
| 授权样本与划分目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/qwen05b-samples/model`（只读；含 `model_info.json`、`samples/calibration.npz`、`samples/heldout.npz`） |
| R23a 冻结注意力参考资产 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/calibrated.ptdsl`、`exact_outputs_val16.npy`、`val16_manifest.json`（只读；用于复现完全一致的精确 Layer 0 注意力输出 `r` 与长度分层 `REP4`） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用、设备 UUID 不一致或锁定二进制不可执行，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 实验脚本规格：`r23b_qwen2_0p5b_layer0_mlp_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r23b_qwen2_0p5b_layer0_mlp_eval.py` 实现 `mac` 与 `a800` 子命令以及 Mac 本地独立复核入口 `verify_a800(output)`。复用既有模块 `export/template_reuse.py`（`capture_package_template`、`rebind_compiled_template`）、`r15a` 的 `run_component`、`r19a` 的 `_trace_instructions` / `_replay_trace`、`r21a` 的 `_rebind_ideal_tape` / `_audit_key` / `_binding_report` 以及 `r23a` 的 `validate_split` / `score_hidden` 辅助逻辑（均只读导入，零修改历史文件）。

### 4.1 锁定常量、权重切片与预期发射图结构

- **模型与分片参数**：
  - `MODEL = "qwen2_0p5b_layer0_mlp_shard608"`、`FULL_MODEL = "qwen2_0p5b_layer0_mlp_full4864"`
  - `SHARDS = 8`、`SHARD_WIDTH = 608`、`MLP_WIDTH = 4864`（`SHARDS * SHARD_WIDTH == MLP_WIDTH`）
  - `LENGTH = 32`、`WIDTH = 896`、`SLOTS = 32768`、`OUT_LAYOUT = MultiTokenLayout(32768, 32, 896, 2048)`
  - 输入 `2` 条密文（`input_0, input_1`，打包自 `hidden: Cipher[1,32,896]`）、输出 `2` 条密文（`output_0, output_1`，每条 `14,336` 有效槽 + `18,432` 零填充槽，合计 `28,672` 有效槽 + `36,864` 零填充槽）、`BOOT_COUNT = 6`。
- **精确 4 个 MLP 权重张量（float64，有限值强检）与 8 分片切分**：
  - 源张量（合计 `104.603 MB`）：
    - `original.model.layers.0.post_attention_layernorm.weight` `(896,)`
    - `original.model.layers.0.mlp.gate_proj.weight` `(4864, 896)`
    - `original.model.layers.0.mlp.up_proj.weight` `(4864, 896)`
    - `original.model.layers.0.mlp.down_proj.weight` `(896, 4864)`
  - 第 `s` 分片（`s = 0..7`，`lo = s * 608, hi = (s + 1) * 608`）权重字典（每份约 `13.08 MB`）：
    - `original.model.layers.0.post_attention_layernorm.weight` `(896,)`
    - `shard.gate_proj.weight` = `gate_proj.weight[lo:hi, :]` `(608, 896)`
    - `shard.up_proj.weight` = `up_proj.weight[lo:hi, :]` `(608, 896)`
    - `shard.down_proj.weight` = `down_proj.weight[:, lo:hi]` `(896, 608)`
- **分片 PT-DSL 程序模板**：
  ```python
  @fhe.program(slots=16384, refresh='agent', placement='program-plan', l_max=5, boot_out_level=5)
  def qwen2_0p5b_layer0_mlp_shard608(hidden: Cipher[1,32,896]):
      x = pack(hidden, layout='token')
      h = rmsnorm(x, w=W['original.model.layers.0.post_attention_layernorm.weight'], eps=1e-06,
                  rsqrt_method='remez', rsqrt_domain=..., rsqrt_deg=15, rsqrt_fit='relative')
      g = linear(h, w=W['shard.gate_proj.weight'], algo='bsgs')
      s = act(g, fn='silu', method='cheb', domain=..., deg=31)
      u = linear(h, w=W['shard.up_proj.weight'], algo='bsgs')
      m = mul(s, u)
      d = linear(m, w=W['shard.down_proj.weight'], algo='bsgs')
      return d
  ```
  完整 4,864 宽参考程序 `qwen2_0p5b_layer0_mlp_full4864` 使用相同的 `rsqrt_domain`、`silu_domain` 与 4 个原始全宽张量，末尾含残差 `y = add(x, d)`。
- **双档与评测集**：
  - `REP4_POSITIONS = (14, 8, 0, 9)`、`REP4_TAGS = ("val_14", "val_08", "val_00", "val_09")`，对应有效令牌长度严格为 `(4, 12, 25, 32)`。
  - `ARM_HYBRID8 = "qwen05b-l0-mlp-8shard-hybrid8"`（`--rotation-policy hybrid --rotation-min-uses 8`）：执行全部 **8 个真实分片**（`shard_0` 编译 + `shard_1..shard_7` 零 `hecate-opt` 模板重绑定）× `REP4` = **32 次真密文解码（192 次原生 Boot）**，并在 4 条长度分层样本上重构完整 4,864 宽 MLP 输出 `d_full = sum_{s=0}^7 d_s` 与残差块输出 `y_full = r + d_full`。
  - `ARM_DIRECT = "qwen05b-l0-mlp-shard0-direct"`（`--rotation-policy direct`）：对 `shard_0` 执行发布编译 × `REP4` = **4 次真密文解码（24 次原生 Boot）**，量化同一真实 MLP 分片上 `hybrid(8)`（22 密钥）与 `direct`（73 密钥）的延迟与显存权衡。
- **预期发射图六元组** `(boots, mulcc, rescalec, rotatec, rot_keys, sumM)`：
  - `qwen05b-l0-mlp-8shard-hybrid8`：`(6, 42, 78, 850, 22, 94)`（`encodes=3135`, `mulcp=6238`, `inputs=2`, `outputs=2`）
  - `qwen05b-l0-mlp-shard0-direct`：`(6, 42, 78, 418, 73, 94)`（`encodes=3135`, `mulcp=6238`, `inputs=2`, `outputs=2`）

### 4.2 纯校准与精确输入构造（`calibrate` 阶段，仅用 23 条 `calibration.npz`）

1. **划分强检**：调用 `r23a.validate_split` 校验 `model_info.json`（`s4-qwen-original-block-training-v1`, `seed=20261024`, `459` 条，`23/256/20/160` 两两不交；`confirm_sample_reads = 0`, `report_sample_reads = 0`）。
2. **精确 Layer 0 注意力输出 `cal_r`**：读取 `r23a/calibrated.ptdsl` 与 Layer 0 注意力 12 个权重张量，在 23 条 `calibration.npz` 上以 `act_mode='exact'`（批大小 8）运行 `transformer_tensor.run`，写出 `cal_r.npy` `(23, 32, 896)`（释放注意力权重后再加载 MLP 4 张量，控制内存）。
3. **全 4,864 通道一次纯校准观测**：在 23 条 `cal_r` 上以 `act_mode='exact'` 观测 `qwen2_0p5b_layer0_mlp_full4864`，获取共享 `post_attention_layernorm` 方差范围 `(v_lo, v_hi)` 与覆盖全部 8 分片 4,864 通道的 `SiLU` 输入范围 `(act_lo, act_hi)`；设定：
   - `rsqrt_domain = (v_lo / 1.5, v_hi * 1.5)`（`remez(15)`, `relative`）
   - `span = act_hi - act_lo`，`silu_domain = (act_lo - 0.25 * span, act_hi + 0.25 * span)`（`cheb(31)`）
4. 用 `print_program(parse(...))` 规范化写出 `calibrated_shard.ptdsl`、`calibrated_full.ptdsl` 与 `frozen-approximations.json`（校验分片与全宽程序的冻结系数表完全一致），写出 8 份分片权重 `weights/shard_0.npz .. shard_7.npz`，并记录 `calibrated_full` 的 `TokenLayout(16384)` `CountBackend` 基线计价（强校验 `calibration_samples == 23`、`nonlinear_points == 2`、`mlp_weight_tensors == 4`、`shards == 8`）。

### 4.3 全量 256 条留出与 8 分片等价性校验（`heldout` 阶段）

1. 在 256 条 `heldout.npz` 上用 `r23a/calibrated.ptdsl`（`act_mode='exact'`）计算精确 Layer 0 注意力输出 `held_r` `(256, 32, 896)`，强校验 `max|held_r[:16] - r23a/exact_outputs_val16.npy| <= 1e-13` 且 `REP4_POSITIONS` 有效令牌数严格为 `(4, 12, 25, 32)`。
2. 在全部 **256 条** `held_r` 上运行 `calibrated_full` 的精确参考与冻结近似参考（`_table_evaluator(table)`），强校验：
   - `rsqrt` 与 `silu`（全部 4,864 通道）两处非线性点 `violations == 0`；
   - 全令牌与有效令牌相对精确 L2 中位数均 `≤ 3.0e-4`、最大值均 `≤ 5.0e-4`（预期约 `1.33e-4 / 1.59e-4`）。
3. 在 `REP4` 4 条代表样本上，对全部 8 个分片分别运行精确与冻结近似前向，得到 `exact_shards` 与 `approx_shards` `(8, 4, 32, 896)`，强校验 8 分片加法重构与单片全宽输出逐元素误差 `≤ 1e-12`（含残差 `r + sum d_s` 与纯增量 `sum d_s` 均吻合）。
4. 写出 `rep4_manifest.json`、`rep4_inputs_r.npy` `(4, 32, 896)`、`rep4_exact_shards.npy`、`rep4_approx_shards.npy`、`rep4_exact_full.npy`、`rep4_approx_full.npy` 与 `plaintext-quality.json`。

### 4.4 低内存重打包与 Mac 放行（`repack`、两档发射与 `R23B_MAC_PASS`）

全部组件通过 `run_component` 独立子进程执行，每子进程强校验 `guard_peak_rss_bytes ≤ 4.0 GiB`：

1. `repack`：仅用 23 条 `cal_r.npy`、`calibrated_shard.ptdsl`、`weights/shard_0.npz` 与 `frozen-approximations.json` 调用 `repack_program`（`scale_mode='s2c_q50p25'`, `token_layout='multi_token'`, `boot_atten_mode='xavg_sens'`, `boot_range_cap=0.36`, `atten_noise_weight=0.05`, `latency_model='profile'`），强校验 `boots == 6`、`sumM == 94`、`layout == 'multi_token'`、`gap == 1`、`peak_rss_bytes ≤ 4.0 GiB`（预期约 `1.78 GiB`）。
2. `ARM_HYBRID8`（`qwen05b-l0-mlp-8shard-hybrid8`）：
   - 运行 `trace_model.py`（`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy hybrid --rotation-min-uses 8`）发射 `shard_0` 模板 MLIR，强校验图六元组 `(6, 42, 78, 850, 22, 94)`、`encodes == 3135`、`mulcp == 6238`、`inputs == 2`、`outputs == 2`、`boots == 6`。
   - 对全部 8 个真实分片（`s = 0..7`）依次调用 `capture_package_template(package, weights/shard_{s}.npz, rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True, s2c_alap_levels=True)`：
     - 校验 `shard_0` 内存捕获 `earth_boots` 与磁盘 `agent_boot_trace.json` 一致；
     - 校验全部 8 分片 `structure_signature` 与 `shard_0` 完全相同、`encode_count == 3135`、Boot 列表一致，且每个 `s ∈ {1..7}` 相对 `shard_0` 替换的编码载荷数 `changed_blobs ≥ 3000`；
     - 用 `r21a._rebind_ideal_tape` 生成每个分片的理想重放磁带（`s = 0` 直接使用 `shard_0` 磁带；每分片完成后立即释放重绑定磁带并 `gc.collect()` 以控制峰值内存），对 `REP4` 4 条样本执行独立 `_replay_trace`，写出 `staged/{ARM_HYBRID8}/samples/shard_{s}/{tag}.json`（共 **32 份**夹具，每份 2 输入密文、2 输出密文），强校验全部 32 份均满足 `1e-12 + 1e-12*|ref|`、`max_boot_peak ≤ 0.55`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`。
   - 对 `shard_0` 全部 3,135 条编码执行 28-bit 规范嵌入 IFFT 量化自检（写入 `sparse-encode-audit.json`）：强校验最大单槽绝对误差 `≤ 5.0e-5`（预期约 `3.91e-7`），且量化回放 4 条 `REP4` 样本的相对 L2 均 `≤ 1.0e-3`（预期 `4.3e-6`–`5.6e-6`）。
3. `ARM_DIRECT`（`qwen05b-l0-mlp-shard0-direct`）：
   - 运行 `trace_model.py`（`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct`），强校验图六元组 `(6, 42, 78, 418, 73, 94)`、`encodes == 3135`、`mulcp == 6238`、`inputs == 2`、`outputs == 2`、`boots == 6`；
   - 生成并独立回放 `shard_0` 的 4 份 `REP4` 夹具（`staged/{ARM_DIRECT}/samples/{tag}.json`），强校验 `1e-12 + 1e-12*|ref|`、`max_boot_peak ≤ 0.55`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`。
4. 全部通过后组装 `r23b/stage/`（含 `package/`、`weights/shard_0.npz..shard_7.npz`、`rep4_manifest.json`、`rep4_inputs_r.npy`、`rep4_exact_shards.npy`、`rep4_approx_shards.npy`、`rep4_exact_full.npy`、`rep4_approx_full.npy`、`selection.json` 含 `template_signature`），写出 `r23b/mac-summary.json`（`status: "R23B_MAC_PASS"`）。

### 4.5 A800 阶段（`a800` 子命令、模板重绑定与验收标准）

1. **前置核查**：确认既有作业 `5475094 / gpu2`、`GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、锁定 `hecate-opt` 与 runner 均可用，且 `stage/selection.json` 为 `R23B_MAC_PASS`。
2. **Arm 1（`qwen05b-l0-mlp-8shard-hybrid8`，1 次编译 + 7 次零重编模板复用，32 次解码 / 192 次原生 Boot）**：
   - **`shard_0`（编译模板）**：调用 `hecate-opt` 执行 1 次 release 编译与 `audit_compile_runtime_plan_only`（强校验 `6` Boot、`2` 输入、`2` 输出、`format_version ∈ (2,3)`、无 `waterline`、存在 `release` 步、`hecate_opt_invocations == 1`）；结算 GPU 后以 `--rotation-limit 22` 共享初始化运行 `REP4` 4 份夹具。
   - **`shard_1 .. shard_7`（7 次零重编模板复用）**：逐分片调用 `r19c._settle_gpu(root)`，随后调用：
     ```python
     rebind_compiled_template(
         shard0_plan_path, template_signature, package, stage/'weights'/f'shard_{s}.npz',
         shard_dir/'rebound', bundle_id=f'qwen05b-l0-mlp-shard{s}-hybrid8',
         rotation_policy='hybrid', rotation_min_uses=8,
         s2c_lazy_rescale=True, s2c_alap_levels=True, audit=True,
     )
     ```
     记录 `hecate_opt_invocations = 0`，强校验 `structure_signature == template_signature`、`encode_count == 3135`、`boot_count == 6`、物理 Boot 合约（`_audit_key`）与 `shard_0` 逐站一致、`plaintext_bundle.id` 在全部 8 分片两两互异；随后以 `--rotation-limit 22` 共享初始化运行该分片的 `REP4` 4 份夹具。
   - **完整 4,864 宽 Layer 0 MLP 密文重构**：全部 8 分片完成后，对每条 `tag ∈ REP4` 在 32,768 槽空间线性叠加 8 份真实解码输出：
     - `d_full_real = sum_{s=0}^7 decoded_s.real`、`d_full_imag = sum_{s=0}^7 decoded_s.imag`；
     - `y_full_real = r_packed + d_full_real`、`y_full_imag = d_full_imag`（其中 `r_packed` 为该样本的 2 密文打包输入，零填充槽为 0）；
     - 分别计算完整块输出 `y_full`（相对 `rep4_exact_full` 与 `rep4_approx_full`）以及纯 MLP 增量 `d_full`（相对 `rep4_exact_full - r` 与 `rep4_approx_full - r`）的全令牌与有效令牌相对 L2、余弦相似度、36,864 个填充槽最大实虚误差及全槽虚部误差。
3. **Arm 2（`qwen05b-l0-mlp-shard0-direct`，1 次编译，4 次解码 / 24 次原生 Boot）**：
   - `r19c._settle_gpu(root)` 后，对 `shard_0` 执行 1 次 `hecate-opt` release 编译与 `audit_compile_runtime_plan_only`，以 `--rotation-limit 73` 共享初始化运行 `REP4` 4 份夹具。
4. **阶段验收标准（全部通过判 `R23B_A800_COMPLETE`；若全部 36 次真密文解码、216 次原生 Boot 与 7 次零重编模板审计均通过但存在阶段指标未达标，则判 `R23B_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen05b-l0-mlp-8shard-hybrid8`，8 分片 × `REP4`） | Arm 2（`qwen05b-l0-mlp-shard0-direct`，`shard_0` × `REP4`） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `6 / 0` 每分片（32 次解码共 **192 次**逐站核验） | `6 / 0`（4 次解码共 **24 次**逐站核验） |
| 零重编模板复用（`shard_1..7`） | `7/7` 分片 `hecate_opt_invocations == 0`、结构与 Boot 合约全同、载荷替换均 `≥ 3,000`；重绑定加审计中位耗时 `≤ 9.0 s`、相对 `shard_0` 编译加速比 `≥ 2.8×`、8 分片总离线耗时 `≤ 0.45 × (8 × shard_0编译耗时)` | `1` 次发布编译（对照基线） |
| 旋转密钥与密钥生成 | `22`（`shard_0` 密钥数与密钥生成耗时均严格低于 Arm 2） | `73` |
| **完整 4,864 宽残差输出 `y_full`** 相对近似与精确 L2（全 / 有效令牌） | 中位 `≤ 3.0e-3`、最大 `≤ 6.0e-3`；最小余弦 `≥ 0.9999`；36,864 填充槽最大实虚误差 `≤ 1.0e-4`；`rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 1.0e-3` | — |
| **完整 4,864 宽纯增量 `d_full`** 相对近似与精确 L2（全 / 有效令牌） | 中位 `≤ 3.0e-3`、最大 `≤ 6.0e-3`；最小余弦 `≥ 0.9999` | — |
| 单分片相对近似与精确 L2（全部 32 / 4 次解码） | 全令牌与有效令牌最大 `≤ 1.0e-2`；最小余弦 `≥ 0.9999` | 全令牌与有效令牌最大 `≤ 1.0e-2`；最小余弦 `≥ 0.9999` |
| 单分片填充槽与虚部误差 | 填充槽实虚误差均 `≤ 1.0e-4`；`rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-4` | 填充槽实虚误差均 `≤ 1.0e-4`；`rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-4` |
| 在线执行延迟（4 样本中位） | 每分片中位均 `≤ 2.60 s`；8 分片中位之和 `≤ 20.0 s` | `≤ 2.20 s` 且严格快于 Arm 1 `shard_0` 中位 |
| 峰值活分配显存 | 全部 8 分片最大值 `≤ 46.0 GiB`，且 `shard_0` 严格低于 Arm 2 | `≤ 50.0 GiB` |

5. **回传、Mac 独立复核与登记**：
   - 在 `a800-summary.json` 输出 `TokenLayout(16384)` vs `8 × 608 MultiTokenLayout(32768)` 算子缩减对照、模板编译/重绑定汇总与加速比、完整 4,864 宽 `y_full` / `d_full` 逐样本指标、两档逐分片逐样本指标，以及独立字段 `original_tolerance_passed_count`（`x/36`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23b/`（保留全部 `*.runtime-plan.json`、`runtime-plan-only-audit.json`、`agent_boot_trace.json`、`compilation.json`、`session/execution.json` 与全部 36 份 `decoded.json`/`report.json`/`runtime-trace.csv.rank0.csv`/`fixture.json`/`metrics.json`；回传跳过 `*.bundle/data.bin` 以避免传输约 7.2 GiB 冗余二进制）。
   - 在 Mac 本地运行 `verify_a800` 独立复核全部 **36 份**真密文解码、**216 次**原生 Boot 逐站身份、**7 次**零重编模板复用记录以及 **4 条**完整 4,864 宽 `y_full` / `d_full` 重构指标，写入 `a800-verification.log`，并追加到 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r23b_qwen2_0p5b_layer0_mlp.py`（T1–T4）

1. **T1（精确 8 分片加法等价与权重切片校验）**：在合成微型 SwiGLU 模型（`L=4, D=16, MLP=64`，拆分为 `8 × 8` 分片）上验证：8 分片各自内嵌 `RMSNorm` 的精确与冻结近似前向求和后，与单片完整 64 宽前向（纯增量 `d_full` 与含残差 `y_full`）逐元素误差均 `≤ 1e-12`；同时验证非法权重形状或含非有限值时抛出 `ValueError`。
2. **T2（`hybrid(8)` 模板捕获与零 `hecate-opt` `rebind_compiled_template` 闭环）**：在合成微型 `MultiTokenLayout` SwiGLU 导出包上构造 2 份不同分片权重，验证 `capture_package_template(..., rotation_policy='hybrid', rotation_min_uses=8)` 产出相同 `structure_signature` 且替换载荷计数准确；以最小合规 `RuntimePlan` 模板调用 `rebind_compiled_template(..., rotation_policy='hybrid', rotation_min_uses=8, audit=True)`，验证写出新 bundle 与 `runtime-plan-only-audit.json`、`encode_count` 与 `boot_count` 准确，且 `structure_signature` 不匹配时抛出 `ValueError`。
3. **T3（完整 4,864 宽重构评分、模板加速比与阶段判据）**：验证 `r23b_qwen2_0p5b_layer0_mlp_eval.py` 的 8 分片密文槽位线性叠加重构（`y_full`、`d_full`、填充槽与虚部误差）、`R23B_A800_COMPLETE` / `R23B_A800_COMPLETE_PARTIAL` 判定、模板重绑定加速比未达标或 `hecate_opt_invocations != 0` 的降级/拒绝路径，以及独立原容差与 `formal_security = "NOT_MET"`。
4. **T4（Linux A800 惰性导入与 CLI 边界）**：在干净子进程中仅导入 `r23b_qwen2_0p5b_layer0_mlp_eval`，验证未触发 `pt_agent.export.gpu`、`pt_agent.transformer_tensor` 与 `pt_agent.experiments.r15a_gpu_replan_eval` 的顶层导入，且 CLI 对缺失必填参数返回非零退出码。

### 5.2 必跑测试命令

覆盖本轮 T1–T4 及全部 **16** 组现役既有回归（含 R17a–R23a，共 72 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r23b_*.py' -v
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
  pt_agent/tests/test_r23a_qwen2_0p5b_layer0_attn.py -v
```

全部定向测试（T1–T4）与 16 组现役既有回归（72 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R23b 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R23B_A800_COMPLETE`、`R23B_A800_COMPLETE_PARTIAL` 或阻塞状态），给出两档及完整 4,864 宽重构实测对照表（含 `1` 次编译 vs `7` 次模板重绑定耗时与加速比，以及与历史 `TokenLayout(16384)` 的算子缩减对照）；
2. 改动文件与测试输出摘要（确认生产文件改动数为 0）；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

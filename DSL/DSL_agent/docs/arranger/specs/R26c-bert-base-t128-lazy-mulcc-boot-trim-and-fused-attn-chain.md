# R26c：`BERT-base (T=128)` `CoreAttn` 重线性化/重缩放/Boot 三维压缩与融合注意力整层实测

## 1. 目标与边界

### 1.1 背景与目标

R26b 将 `BERT-base (T=128)` 组合单层在线估算由 24.203 s 降至 **14.577 s**（`CoreAttn` **6.843 s**，`O+Res+LN1` **0.727 s**，`FFN512` **0.804 s**），但 `CoreAttn` 算子剖面显示仍有三大剩余开销：`Boot`（33 次，**1.635 s**）、`Rescale`（1,556 次，**1.450 s**）与 `Relinearize`（1,014 次，**0.840 s**），三项合计 **3.925 s**（占 `CoreAttn` 在线时间 **57.8%**）；此外 R26b 仍以 `4 × O+Res+LN1` 保守替代 `Q/K/V` 与 `Res+LN2`，尚未在单份 `RuntimePlan` 中打通真实密文串联。

同时，在锁定 `ckks-runtime` 单文件 bundle `8 GiB` 上限、A800 80 GB 显存预编码容量上限（约 7,500 条 `encode` / 计划）以及 `AGENTS.md` 严禁中间解密再加密的硬约束下，将全层 `QKV + CoreAttn + O + FFN3072 + LN2`（约 57,000 条 `encode`、约 14 GiB bundle）塞入单份 `RuntimePlan` 物理上超出 80 GB 显存；而将 **`CoreAttn + O + Res + LN1`** 融合进单份 `RuntimePlan`（仅 **5,879 条 `encode`**，少于已验证通过的 `FFN512` 的 6,208 条）可在单卡 A800 上实现**零中间解密再加密**的最长真实密文链路，并配合实测 `Linear768 (Q/K/V)`（0 Boot）与 `Res+LN2`（1 Boot），彻底消除一切代理估算。

本轮（R26c）在不重编任何 C++ 编译器或运行器、不改任何既有测试与安全参数的前提下，完成四项通用优化与 A800 实测收口：

1. **Softmax 中间归一化阶数对齐（33 → 19 Boot）**：利用多步 Softmax 首步 `inv` 的逐行标量误差在终步 `final_inv` 归一化中代数抵消的性质，将 `L0/L1` 设为 `inv_deg=11, step_inv_deg=15, final_inv_deg=30`。256 条 SST-2 留出实测 `L0/L1` 全令牌相对精确 L2 中位 **4.70e-3 / 4.09e-3**（0 越界），`CoreAttn` 规划 Boot 由 **33 降至 19**（少 **14** 次 Boot，预计省 **~0.70 s**）。
2. **`QK^T` 前置 `Q` 旋转与融合 radix-8 `K_skew` 表（2,069 → 1,754 旋转）**：利用恒等式 $d \cdot \text{stride} - b = s \cdot (8 \cdot \text{stride}) + b \cdot (\text{stride} - 1)$，预旋转 `Q`（仅 21 次）并以步长 `(8·stride, stride - 1)` 构造 `K_skew` 旋转表，消除全部 336 次 `prod.rotate(-b)`（净省 **315** 次旋转，预计省 **~0.30 s**），同时严格保持 `mul_cc == 768` 与既有 `test_r26b` 全兼容。
3. **通用 `mul_cc` 归约树延迟重线性化与重缩放（`plan_s2c_lazy_mulcc_reductions`）**：在 `poseidon_gpu_scale.py` 新增与 `plan_s2c_lazy_mulcp_reductions` 对称的 `mul_cc` 归约延迟通道，支持 `--s2c-lazy-mulcc {off,relin_rescale,rescale_only}`（默认 `off`）。在 `AV`（384 个 `mul_cc` 求和归约为 3 路输出）等纯 `add/negate` 归约树上，将 `Relinearize` 由 **990 降至 609**（少 **381** 次，预计省 **~0.32 s**）且 `Rescale` 由 **1,539 降至 1,158**（少 **381** 次，预计省 **~0.35 s**）；若锁定 `hecate-opt` 前置探针拒绝 3 分量 `ckks.addcc`，自动切换至同台预备的 `rescale_only` 模式（保留 `Rescale` 减少 381 次）。
4. **融合 `CoreAttn→O→Res→LN1` 真实密文串联与整层无代理实测**：在 A800 上直接编译、复用并实测四个臂——`CoreAttn`（19 Boot）、**融合 `CoreAttn+O+Res+LN1`**（26 Boot、5,879 `encode`、零中间解密再加密）、`Linear768 (Q/K/V)`（0 Boot，1 编译 + 2 重绑定）与 `Res+LN2`（1 Boot），结合 R26b 已核验的 `6 × FFN512`（4.825 s，12 Boot），产出真实无代理的完整单层 `BERT-base (T=128)` 在线实测总表（预计 **~12.0–12.5 s**，较 R26a 的 24.203 s 提速近 **2.0×**）。

### 1.2 硬边界

- **改动白名单**：
  - 生产代码（仅 4 个文件）：
    - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/template_reuse.py`
  - 新增实验与测试（2 个文件）：
    - `DSL/DSL_agent/scripts/pt_agent/experiments/r26c_bert_base_t128_eval.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r26c_bert_base_t128.py`
  - 文档（仅 1 个文件）：`DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **禁止改动**：所有既有测试（含 `test_r26a`、`test_r26b`）、`r26a`/`r26b` 实验脚本、`third_party/`、`src/`、`ckks-runtime`、`Dacapo` 与锁定二进制均保持零改动。
- **数据、安全与资源纪律**：
  - 仅允许读取 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/samples/{calibration,heldout}.npz`（`train[0:256]` 与 `train[256:512]`）；`confirm_sample_reads == 0`、`report_sample_reads == 0`；禁止联网、下载、安装与 DeepSeek 调用。
  - 严禁中间解密再加密；A800 仅复用当前用户已运行的 A800 Slurm 作业（无运行中作业则停在 `R26C_MAC_PASS` 并写入 `STATUS.md` 阻塞栏），严禁新建或取消 Slurm 作业，严禁重编任何二进制。
  - Mac 全程单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`），单进程峰值 RSS 严格 `≤ 4.0 GiB`。
  - 独立报告原逐槽 CKKS 容差通过数（`x/36`）与 `formal_security = "NOT_MET"`；严禁自行 `git commit`、`git push` 或发起 PR。

---

## 2. 生产代码改动规格

### 2.1 `kernels/transformer.py`：前置 `Q` 旋转与融合 radix-8 `K_skew` 表

1. 新增通用辅助函数 `_rot_table_fused(ct, count, giant_step, baby_step, radix=8)`：
   - 对 `s = 0, 1, ..., ceil(count / radix) - 1` 计算 `giants[s] = ct if s == 0 else ct.rotate(s * giant_step)`；
   - 返回第 `d = s * radix + offset` 项为 `giants[s]` 经 `offset * baby_step` 旋转的结果（`offset == 0` 省略旋转），总位移精确等于 `s * giant_step + offset * baby_step`。
2. 在 `_multi_matmul_chunked` 的 `transpose_b=True` 分支中：
   - 将 `rotations = _rot_table(skewed, length, stride, min(8, length))` 改为 `rotations = _rot_table_fused(skewed, length, radix * stride, stride - 1, radix)`；
   - 预计算 `q_rots = [left[c].rotate(-bs) if bs else left[c] for bs in range(radix)]`；
   - 循环体中直接计算 `shifted = q_rots[baby] * rotated`（消除原 `product.rotate(-baby)`），其余掩码与桶累加逻辑完全不变。
   - 保持 `mul_cc == 768` 严格不变（确保 `test_r26b` T2 零改动通过）。

### 2.2 `export/poseidon_gpu_scale.py`：通用 `mul_cc` 归约树延迟重线性化与重缩放

1. **`_Emitter.switch` 保留分量数**：
   - 将 `self.operation('modswitchc', (value,), level, value.scale, props=...)` 更新为显式传入 `components=value.components`，使 3 分量密文在 `modswitchc` 后保持 `components == 3`。
2. **新增 `plan_s2c_lazy_mulcc_reductions(recorded, boot_nodes, *, input_level, log_q, multiply_levels, ladder=None, alap_levels=None)`**：
   - 与 `plan_s2c_lazy_mulcp_reductions` 同构：追踪所有 `mul_cc` 节点（`node.kind == 'mul'` 且两个操作数均为密文）的 `(product_level, scale)`，其中 `product_level = (level + multiply_levels) if alap_levels is None else (alap_levels[node.id] + multiply_levels)`；校验 `2 * scale + 1 < q_bits[product_level]`。
   - `leaves` 取所有满足“不在 `outputs`、不在 `boot_nodes`、有消费者且所有消费者 `kind in ('add', 'negate')`”的 `mul_cc` 节点（排除 `rotate`，因 `Rotate` 要求 2 分量密文）。
   - 不动点传播至 `add` / `negate` 树，校验进位余量 `2 * scale + (left + right - 1).bit_length() + 1 < q_bits[level]`；裁剪尾部冗余 `negate` 与自加节点；仅保留满足 `len(component & leaves) > len(roots)` 的连通分量，返回 `(selected, summary)`，其中 `summary` 包含 `mulcc_total`、`mulcc_deferred`、`lazy_mulcc_roots`、`mulcc_rescales_eliminated`、`max_mulcc_terms`。
3. **新增 `_Emitter.s2c_lazy_mulcc_reduction(self, node, args, tag, plan, mode)`**：
   - `mode` 取值 `'relin_rescale'` 或 `'rescale_only'`，对应树内分量数 `comps = 3 if mode == 'relin_rescale' else 2`。
   - `node.kind == 'mul'`：将双操作数 `switch` 至 `plan.level`，发射 `ckks.mulcc(..., components=3)`；若 `mode == 'rescale_only'`，紧接发射 `ckks.relinearize(..., components=2)` 并返回，否则直接返回 3 分量乘积。
   - `node.kind in ('add', 'negate')`：校验操作数满足 `level >= plan.level`、`scale == 2 * plan.result_scale`、`components == comps`，对齐至 `plan.level` 并校验进位后，发射 `ckks.addcc` / `ckks.negatec`（`components=comps`）。
4. **线程透传 `s2c_lazy_mulcc='off'` 与 `s2c_lazy_mulcc_summary=None`**：
   - 在 `_Emitter.__init__`、`lower_to_emitter`、`emit`、`capture_s2c_template` 增加可选参数 `s2c_lazy_mulcc='off'`（合法值 `'off' | 'relin_rescale' | 'rescale_only'`；非 `'off'` 时要求 `self.s2c` 且 `self.ladder is None`）与 `s2c_lazy_mulcc_summary=None`。
   - 在 `lower_to_emitter` 主循环中，对 `node.id in lazy_cc` 的根节点：若 `s2c_lazy_mulcc == 'relin_rescale'` 先发射 1 次 `ckks.relinearize`（3 → 2 分量），再统一发射 1 次 `_s2c_rescale(result, multiply_levels, reduction.result_scale)`。默认值 `'off'` 保证所有历史调用行为严格不变。

### 2.3 `export/templates/trace_model.py` 与 `export/template_reuse.py`

1. `trace_model.py`：
   - 新增 CLI 参数 `--s2c-lazy-mulcc`（`choices=('off', 'relin_rescale', 'rescale_only')`, `default='off'`）；
   - 非 `'off'` 时校验 `gpu and config.get('scale_mode') in ('s2c_v4', 's2c_q50p25')`；
   - 透传 `s2c_lazy_mulcc=args.s2c_lazy_mulcc` 与 `s2c_lazy_mulcc_summary` 至 `emit`，非 `'off'` 时写出 `s2c_lazy_mulcc_summary.json`。
2. `template_reuse.py`：
   - 在 `capture_package_template` 与 `rebind_compiled_template` 增加可选参数 `s2c_lazy_mulcc='off'`，透传给 `capture_s2c_template`。

---

## 3. 实验脚本设计：`r26c_bert_base_t128_eval.py`

新增 `DSL/DSL_agent/scripts/pt_agent/experiments/r26c_bert_base_t128_eval.py`，提供 `mac`、`a800`、`verify_a800` 与 `_worker` 子命令，保持顶层惰性导入（仅导入标准库与 `numpy`），复用 R26b 的三项工程修复（`_resolve_visible_gpu`、独立 GPU 显存采样器、`_compare_verdict` 浮点容差核对，且 `_replay` 与 `_plan_evidence` 完整兼容 `0` Boot 臂）。

### 3.1 四臂与实测实例定义（共 9 个实例 × 4 样本 = 36 次真密文解码，5 次零重编模板复用）

| 臂标识 | 模板实例（编译） | 零重编目标实例 | 发射选项 | 规划 Boot 上限 | 旋转键上限 | `encode` 上限 | 载荷替换下限 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `bert-base-core-attn-l0-template-direct-lazycc` | `layer_0` | `layer_1` | `direct` + `lazy_mulcc` | `≤ 22`（实测 19） | `≤ 104`（实测 96） | `≤ 1,400`（实测 1,250） | `changed > 0` |
| `bert-base-core-o-ln1-l0-template-direct-lazycc` | `layer_0` | `layer_1` | `direct` + `lazy_mulcc` | `≤ 28`（实测 26） | `≤ 128`（实测 118） | `≤ 6,100`（实测 5,879） | `≥ 70%` |
| `bert-base-qkv-linear768-l0-template-direct` | `l0_q` | `l0_k`, `l0_v` | `direct` | `== 0` | `≤ 52`（实测 46） | `≤ 4,700`（实测 4,602） | `≥ 90%` |
| `bert-base-res-ln2-l0-template-direct` | `layer_0` | `layer_1` | `direct` | `≤ 2`（实测 1） | `≤ 20`（实测 16） | `≤ 64` | `≥ 50%` |

说明：
- `CoreAttn` 与融合 `CoreAttn+O+Res+LN1` 的 `L0/L1` Softmax 统一采用 `inv_deg=11, step_inv_deg=15, final_inv_deg=30`；重打包采用 `boot_atten_mode='xavg_int', boot_range_cap=0.30`。
- `Linear768 (Q/K/V)` 与 `Res+LN2` 重打包采用 `boot_atten_mode='xavg_sens', boot_range_cap=0.36`。
- Mac 阶段为 Arm 1（`CoreAttn`）与 Arm 2（融合 `CoreAttn+O+Res+LN1`）同时预备 `relin_rescale`（主档）与 `rescale_only`（回退档）两份追踪产物（各自记录图六元组与模板签名，均执行 28-bit 审计与主档全部理想回放，并抽检回退档 L0 理想回放）。
- A800 启动编译前，先调用锁定 `hecate-opt` 对 1 个极简 3 分量 `ckks.addcc` MLIR（2 输入、1 `mulcc`、1 3-poly `addcc`、1 `relinearize`、1 `rescalec`）做 1 秒探针：若退出码为 0，Arm 1 与 Arm 2 启用 `relin_rescale`；若退出码非 0，记录编译器日志并自动启用已预备的 `rescale_only` 档，全程不中断，并在 `a800-summary.json` 中显式写出 `lazy_mulcc_mode` 与 `hecate_3poly_addcc_probe`。
- `_emit` 在每段回放与模板捕获间及时 `del tape / captured / rebound; gc.collect()`，保证 Mac 单进程峰值 RSS `≤ 4.0 GiB`。

---

## 4. 验收阶段与指标

### 4.1 Mac 阶段（`mac` 子命令，全通过判 `R26C_MAC_PASS`）

全部组件经 `run_component` 隔离进程与 `4.0 GiB` RSS 守卫串行运行，输出至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r26c/`：

1. **`profile_l01` & `calibrate_l01` & `heldout_l01`**：
   - 验证 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/split_manifest.json` 合法（`confirm_sample_reads == 0`、`report_sample_reads == 0`）；
   - 生成 `L0/L1` 全部 9 个实例的冻结程序与权重，在 256 条 SST-2 留出样本（batch=2）上验证零越界与明文 L2 验收线：
     - `CoreAttn L0/L1`：全/有效令牌中位 `≤ 5.0e-3`、最大 `≤ 6.0e-3`；
     - 融合 `CoreAttn+O+Res+LN1 L0/L1`：全/有效令牌中位 `≤ 2.5e-3`、最大 `≤ 3.5e-3`；
     - `Linear768 (l0_q/k/v)`：全/有效令牌最大 `≤ 1.0e-12`（精确线性投影）；
     - `Res+LN2 L0/L1`：全/有效令牌中位 `≤ 5.0e-4`、最大 `≤ 1.0e-3`。
2. **四臂重打包与发射审计**：
   - 验证全部 4 臂命中 `multi_token, gap=256` 与表 3.1 上限；
   - `CoreAttn`（`relin_rescale`）验证 `boots ≤ 22`、`rotatec ≤ 1,800`、`relinearize ≤ 650`、`rescalec ≤ 1,200`（相对 R26b `33 Boot / 2,069 Rot / 1,014 Relin / 1,556 Rescale` 全部严格下降）；
   - 融合 `CoreAttn+O+Res+LN1`（`relin_rescale`）验证 `boots ≤ 28`、`relinearize ≤ 660`、`rescalec ≤ 1,240`、`encodes ≤ 6,100`；
   - 4 个模板 28-bit 稀疏编码审计均满足 `worst.max_abs ≤ 5.0e-5` 且量化回放最大相对 L2 `≤ 2.0e-3`；
   - 全部 **36 份**主档独立理想回放通过数学容差（`1e-12 + 1e-12|ref|`），含 Boot 臂均满足 `max_boot_peak ≤ 0.85` 且 `sites_over_0p90 == sites_over_1p00 == 0`；
   - 全部组件最高单进程峰值 RSS `≤ 4.0 GiB`。通过后打包 `stage/` 并写出 `mac-summary.json`（`status = "R26C_MAC_PASS"`）。

### 4.2 A800 阶段（`a800` + `verify_a800`，全通过判 `R26C_A800_COMPLETE`）

1. **前置核查**：确认 `stage/selection.json` 为 `R26C_MAC_PASS`、当前用户存在运行中的 A800 Slurm 作业、锁定 `hecate-opt` 与 `poseidon_s2c_plan_runner` 可执行，并运行 3 分量 `ckks.addcc` 探针确定 `lazy_mulcc_mode`（`relin_rescale` 或 `rescale_only`）。无运行中作业则停在 `R26C_MAC_PASS` 并记入 `STATUS.md` 阻塞栏。
2. **四臂执行**：4 次 `hecate-opt` release 编译 + 5 次零重编模板复用，共 **36 次真密文解码**（每例 4 样本共享初始化运行 `REP4`），使用 `BOOT_PROFILE = 's2c-first-degree59-da2-q50p25'` 与各臂 `direct` 旋转键数作为 `--rotation-limit`。
3. **阶段验收标准**（全通过判 `R26C_A800_COMPLETE`；若 36 次真密文解码、全站原生 Boot 与 5 次零重编模板审计全过但存在阶段指标未达标，则判 `R26C_A800_COMPLETE_PARTIAL`）：

| 维度 | Arm 1（`CoreAttn`, `L0–L1`） | Arm 2（融合 `CoreAttn+O+Res+LN1`, `L0–L1`） | Arm 3（`Linear768 Q/K/V`, `l0_q/k/v`） | Arm 4（`Res+LN2`, `L0–L1`） |
| --- | --- | --- | --- | --- |
| 原生 Boot / 宿主 Boot | `expected / 0`（8 次逐站核验） | `expected / 0`（8 次逐站核验） | `0 / 0`（12 次核验） | `expected / 0`（8 次逐站核验） |
| 零重编模板复用 | `hecate_opt_invocations == 0`；`rebind_speedup ≥ 1.8×` 且 `rebind_s ≤ 8.0 s` | `hecate_opt_invocations == 0`；`rebind_speedup ≥ 2.5×` | `l0_k/v` `hecate_opt_invocations == 0`；`rebind_speedup ≥ 2.5×` | `hecate_opt_invocations == 0`；`rebind_s ≤ 4.0 s` |
| 相对近似与精确 L2（全 / 有效） | 中位 `≤ 1.0e-2`、最大 `≤ 2.5e-2`；余弦 `≥ 0.999` | 中位 `≤ 5.0e-3`、最大 `≤ 1.0e-2`；余弦 `≥ 0.9995` | 中位 `≤ 1.0e-3`、最大 `≤ 5.0e-3`；余弦 `≥ 0.9999` | 中位 `≤ 5.0e-3`、最大 `≤ 1.5e-2`；余弦 `≥ 0.9995` |
| 虚部误差 | `rel ≤ 2.0e-3` 且 `abs ≤ 1.0e-2` | `rel ≤ 2.0e-3` 且 `abs ≤ 1.0e-2` | `rel ≤ 1.0e-3` 且 `abs ≤ 1.0e-2` | `rel ≤ 1.0e-3` 且 `abs ≤ 1.0e-2` |
| 在线执行延迟（每例 4 样本中位） | `≤ 5.8 s`（`relin_rescale`）/ `≤ 6.2 s`（`rescale_only`） | `≤ 7.5 s`（`relin_rescale`）/ `≤ 8.0 s`（`rescale_only`） | 每例 `≤ 0.70 s` | 每例 `≤ 0.30 s` |
| 峰值活分配显存 | `≤ 56.0 GiB` | `≤ 74.0 GiB` | `≤ 54.0 GiB` | `≤ 42.0 GiB` |
| 完整单层实测总计 | **整层融合实测组合**（`Q + K + V` + 融合 `CoreAttn+O+Res+LN1` + R26b `6×FFN512 (4.825 s)` + `Res+LN2`）`≤ 13.8 s`（较 R26a `24.203 s` 提速 `≥ 1.75×`） | — | — | — |

4. **横向对比、回传、Mac 独立复核与登记**：
   - `a800-summary.json` 输出四臂逐例实测、`lazy_mulcc_mode` 与 `hecate_3poly_addcc_probe` 结果、完整单层无代理实测总计（同时给出融合口径与纯组件口径，并明示 R26b `6 × FFN512 = 4.825 s` 为同卡同参数已核验值）、与 R26a（24.203 s）、R26b（14.577 s）、`origin/benchmark:bench/dsl/bert/`（v6 6.304 s / packed 5.391 s，HE 精度未过）及 Cerium（6.059 s）的横向对照，以及 `original_tolerance_passed_count`（`x/36`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r26c/`（排除 `*.bundle/data.bin`），在 Mac 本地直接执行 `r26c_bert_base_t128_eval.py verify_a800 --output ...`（零仓库外补丁），写出 `a800-verification.log`，并追加登记至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r26c_bert_base_t128.py`（T1–T5）

1. **T1（`_rot_table_fused` 与前置 `Q` 旋转 `QK^T` 精确等价与计数验证）**：
   - 验证 `_rot_table_fused` 对任意 `(giant_step, baby_step, radix)` 精确实现 `s * giant_step + offset * baby_step` 位移；
   - 在 `BERT-base` 几何（`slots=32768, L=128, H=12, dh=64, stride=256`）上验证 `QK^T + AV` 的 `mul_cc == 768`、总旋转数 `≤ 1,500`（相对 R26a 对角基线 `6,561` 降幅 `≥ 4.3×`）。
2. **T2（`plan_s2c_lazy_mulcc_reductions`、`relin_rescale` 与 `rescale_only` 发射与理想回放等价）**：
   - 在含多路 `mul_cc` 归约树（含 `add`、`negate` 及跨层 `modswitchc`）的合成 S2C 图上，对比 `s2c_lazy_mulcc='off'`、`'relin_rescale'` 与 `'rescale_only'`：
     - 验证 `off` 与既有输出逐行一致；
     - 验证 `relin_rescale` 的 `ckks.relinearize` 与 `ckks.rescalec` 均严格减少 `deferred - roots`，3 分量 `ckks.addcc` / `ckks.modswitchc` 均保持 `components=3`；
     - 验证 `rescale_only` 保持 `ckks.addcc` 为 2 分量且 `ckks.rescalec` 严格减少 `deferred - roots`；
     - 验证三种模式在 `_replay_trace` 上的输出最大绝对差 `≤ 1e-12`；
     - 验证 `capture_package_template` 与 `rebind_compiled_template(..., s2c_lazy_mulcc='relin_rescale', audit=True)` 结构签名一致且通过审计。
3. **T3（独立 P2 导包：0-Boot `Linear768` 与融合 `CoreAttn+O+Res+LN1` 模板复用）**：
   - 在轻量 `Linear768`（`D=256, O=256`，0 Boot）与轻量融合注意力+投影+LN 程序上走完 `repack_program` → `trace_model.py --rotation-policy direct --s2c-lazy-mulcc relin_rescale` → `build_rebind_package` → `rebind_compiled_template(..., audit=True)`，验证 0-Boot 路径无空集合报错、跨权重 `structure_signature` 一致且理想回放误差 `≤ 1e-12`。
4. **T4（`stage_verdict` 与 `_compare_verdict` 四臂覆盖与边界拒收）**：
   - 验证合成四臂证据下 `R26C_A800_COMPLETE`、`R26C_A800_COMPLETE_PARTIAL`（含 `relin_rescale` 与 `rescale_only` 两套延迟上限及整层组合 `≤ 13.8 s` 判定）、目标实例 `hecate_opt_invocations != 0` 与重复 `bundle_id` 拒收、0-Boot 臂（`Linear768`）合法通过，以及独立保留 `original_tolerance_passed_count` 与 `formal_security == 'NOT_MET'`；
   - 验证 `_compare_verdict` 接受 `1e-15` 浮点扰动并拒绝 `1e-9` 偏差及任意离散字段差异。
5. **T5（惰性导入、3-poly 探针回退选择与 CLI 边界）**：
   - 干净子进程导入 `r26c_bert_base_t128_eval` 不触发 `torch`、`transformers`、`pt_agent.export.gpu` 与 `pt_agent.transformer_tensor`；
   - 验证 3-poly `hecate-opt` 探针返回 0 时选中 `relin_rescale`，返回非 0 时自动回退 `rescale_only`；
   - 验证 `mac`、`a800`、`verify_a800` 缺必填参数时退出码为 `2`。

### 5.2 必跑测试命令

使用持久 Python 3.12 环境单线程执行本轮 T1–T5 及全部 **27** 组现役既有回归（R15b–R26b）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  discover -s pt_agent/tests -p 'test_r26c_*.py' -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  pt_agent/tests/test_r15b_native_gpu_scale.py \
  pt_agent/tests/test_r16a_bert_a800_pilot.py \
  pt_agent/tests/test_r17a_modular_pipeline.py \
  pt_agent/tests/test_r18a_accuracy_mask_naf.py \
  pt_agent/tests/test_r19a_s2c_gpu_v4.py \
  pt_agent/tests/test_r19b_multi_token.py \
  pt_agent/tests/test_r19c_s2c_opt.py \
  pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py \
  pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py \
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
  pt_agent/tests/test_r23b_qwen2_0p5b_layer0_mlp.py \
  pt_agent/tests/test_r24a_qwen2_0p5b_deep_cross_layer.py \
  pt_agent/tests/test_r25a_incremental_cost_and_fast_gen.py \
  pt_agent/tests/test_r25b_fast_gen_closeout.py \
  pt_agent/tests/test_r26a_bert_base_t128.py \
  pt_agent/tests/test_r26b_bert_base_t128.py -v
```

要求：T1–T5 全部通过；27 组现役回归零失败、零报错、零意外跳过（仅缺历史扫描文件的 R19d T4 与 R19e T6 按 `@require` 预期跳过）；`git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R26c 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R26C_A800_COMPLETE`、`R26C_A800_COMPLETE_PARTIAL`、`R26C_MAC_PASS` 或阻塞状态），给出 `hecate-opt` 3-poly `ckks.addcc` 探针结果与实际启用的 `lazy_mulcc_mode`、R26a → R26b → R26c 算子与在线延迟演进表、四臂 A800 实测与重绑定表，以及完整单层无代理实测总计与历史基线对照表；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）与未完成项；
4. 独立报告原逐槽 CKKS 容差通过数（`x/36`）与 `formal_security = "NOT_MET"`。

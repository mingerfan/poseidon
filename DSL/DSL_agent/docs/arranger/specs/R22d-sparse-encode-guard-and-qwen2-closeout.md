# R22d：CKKS 28-bit 稀疏明文编码守卫与全模型 Qwen2 A800 最终收口

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R22c 在 A800 上将全模型 Qwen2（151,936 词表）Boot 从 45 降至 37，在线耗时降至 6.631 s（`hybrid8`）与 6.104 s（`hybrid4`），且两档相对随机误差大幅下降（`val_10` 降 20 倍），但在全部样本上出现了与运行无关的确定性偏差（`val_12` 两档偏差余弦相似度 `0.999999`，相对 L2 均为 `0.2807`）。本轮在**纯 Agent 范围**内仅改动 **1 个生产文件**，根除该确定性编码量化偏差并完成全模型 Qwen2 的 `R22D_A800_COMPLETE` 最终收口。

---

## 1. R22c 确定性偏差的精确物理根因

对 R22c 回传解码、MLIR 常量与 CKKS 28-bit 规范嵌入编码（`N=65,536`、`S=32,768`）的逐项复现锁定了唯一根因：

1. **唯一失真常量为 `v22` RMSNorm 的融合稀疏掩码 `#p627`**：
   - `v22::rsqrt` 的拟合区间宽度为 `5065.4 - 217.6 = 4847.8`。R22c 将 `2 / (hi - lo) = 4.126e-4` 折入仅有 32 个非零槽的稀疏归约掩码 `slot0[heads]`（占空比 `32 / 32768 = 1 / 1024`），使非零槽值缩小至 `1.289e-5`。
   - 在 CKKS 规范逆 FFT（`IFFT`）后，稀疏向量的多项式域系数按占空比再缩小 `1024` 倍至约 `1.26e-8`；乘以 `s2c` 明文编码尺度 `2^28 = 2.684e8` 后，多项式系数最大仅 `3.38`，**94.3% 的系数绝对值小于 `0.5` 而被整数量化归零**。
   - 重构后的 `#p627` 相对 L2 失真达 **32.6%**，且在序列首尾边缘（槽 0 对应 `val_12`，槽 `31*128` 对应 `val_11`/`val_15`）跌至预期值的 `0.58×`。
2. **仅替换 `#p627` 的 28-bit IFFT 量化结果即可逐样本复现真实 A800 误差，并证伪其余误差**：
   - 仅将 `#p627` 替换为 28-bit IFFT 整数量化重构值回放 R22c 图，预测误差与 A800 实测逐样本吻合：`val_12` `0.2811` vs `0.2807`、`val_01` `0.0134` vs `0.0133`、`val_10` `0.0610` vs `0.0608`、`val_11` `0.2820` vs `0.2825`、`val_15` `0.3818` vs `0.3835`。
   - 剔除 `#p627` 的确定性偏移后，R22c 在真实 A800 上的残余误差（`||pred - A800|| / ||A800||`）已降至：`val_12` **`0.0007`**、`val_01` **`0.0022`**、`val_10` **`0.0007`**（较 R22b 下降 **95 倍**）、`val_15` **`0.0023`**、`val_11` **`0.0115`**。这证实 R22c 的 Softmax 融合已完全生效，唯一需要拦截的是低有效幅值稀疏掩码融合。
3. **通用 CKKS 28-bit 稀疏明文编码守卫（`kernels/transformer.py`）**：
   - 新增 `_sparse_encode_safe(coeff, nonzeros, slots)`：仅当 `abs(coeff) * (nonzeros / slots) >= 1e-4`（对应 28-bit 多项式域幅值至少约 `2.68e4`，编码相对误差 `< 1e-4`）时，才允许将仿射或缩放因子折入稀疏掩码；否则保持原稠密标量乘（100% 直流分量，零频散失真）。
   - 在 `A1-qwen2` 上，全部 Softmax `inv`/`step_inv`（`nonzeros=128`，有效幅值 `1.57e-4`–`5.25e-3`）继续融合，保持 **37 次 Boot** 不变；`v22::rsqrt`（`1.26e-8`）与 `v3::rsqrt`（`2.00e-5`）自动退回稠密仿射，全网 1,711 条常量中稀疏常量 28-bit IFFT 最大相对误差从 **32.6% 降至 `2.64e-4`**（下降 1,235 倍）。
   - Mac 全量 CKKS 仿真（含全部稀疏常量 28-bit IFFT 整数量化与 Boot 噪声）验证 20 条留出提示 **20/20 Top-1 一致**，中位 logit 相对 L2 **`1.507e-3`**，最大 **`1.239e-2`**，且与后续 `Qwen2-0.5B`（R23a，高方差 RMSNorm + 多头 Softmax）原生兼容。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码（仅 1 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r22d_qwen2_sparse_guard_closeout_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r22d_sparse_encode_guard.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、既有测试文件（含 `test_r22b` 与 `test_r22c`）、既往轮次实验脚本（含 `r22b` 与 `r22c`）、`export/transformer_package.py`、`transformer_lower.py`、`plan.py`、`export/package.py`、`export/gpu.py`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络/SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离**：沿用 R22b/R22c 的 `A1-qwen-prepare-v2` 划分；重打包仅读 `samples/calibration.npz`（83 条），留出验证仅读 `samples/heldout.npz`（20 条）；确认集与报告集读取计数必须为 0。
5. **独立口径保留**：数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
6. **Mac 资源守卫**：Mac 单进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r22d/`，登记追加到同目录 `registry.jsonl`） |
| R22b 与 R22c 对照基线 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22b/` 下的 `calibrated.ptdsl`、`frozen-approximations.json`、`val20_manifest.json`、`exact_logits.npy`、`a800-summary.json`，以及 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22c/formal/a800-summary.json`（均只读） |
| 全模型 Qwen2 模型目录 | `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-qwen-prepare-v2-20261028T135355-6529/model`（含 `graph/weights.npz`、`model_info.json`、`samples/calibration.npz`、`samples/heldout.npz`） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`（与 R19a–R22c 相同的既有容器入口）；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用或设备 UUID 不一致，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 生产代码改动规格：`kernels/transformer.py`

1. 在 `_eval_unit_poly(...)` 之后新增辅助函数 `_sparse_encode_safe`（`export/transformer_package.py` 通过 `inspect.getsource(tr)` 自动同步至独立导出包，零额外导入）：

```python
def _sparse_encode_safe(coeff, nonzeros, slots):
    return abs(coeff) * (nonzeros / slots) >= 1e-4
```

2. 在 `_multi_normalize(...)` 中，将 `fuse_affine` 移入 `for group in range(layout.token_groups):` 内并加守卫：
   - 循环前计算 `can_fuse = not exact and observe is None and a['method'] in ('cheb', 'remez')`，若 `can_fuse` 则解包 `lo, hi = a['domain']`；
   - 循环内计算 `heads = np.arange(layout.tokens_in_group(group)) * layout.stride`；
   - `fuse_affine = can_fuse and _sparse_encode_safe(2.0 / ((hi - lo) * layout.D), heads.size, b.slots)`；
   - 保持 `fuse_affine` 为真与为假时的原有两套算术完全不变（含 `broadcast_width = 1 << (min(layout.D, width) - 1).bit_length()` 的非 2 次幂安全广播掩码）。

3. 在 `_multi_softmax(...)` 的归约求逆循环（`for iteration in range(steps + 1):`）中为稀疏掩码加守卫：
   ```python
   lo, hi = attrs['domain']
   fuse_affine = (can_fuse and attrs['method'] in ('cheb', 'remez')
                  and _sparse_encode_safe(2.0 / ((hi - lo) * divisor), heads.size, b.slots))
   fuse_div = can_fuse and (divisor == 1.0 or _sparse_encode_safe(1.0 / divisor, heads.size, b.slots))
   first = np.zeros(b.slots)
   if fuse_affine:
       first[heads] = 2.0 / ((hi - lo) * divisor)
   elif fuse_div:
       first[heads] = 1.0 / divisor
   else:
       first[heads] = 1.0
   ```
   并在 `else:`（未融合仿射分支）中，将 `if not can_fuse and divisor != 1:` 更新为 `if not fuse_div and divisor != 1: total = total * (1 / divisor)`。`exp` 阶段对全槽密文做稠密标量乘，不受稀疏占空比影响，保持原样不变。

---

## 5. 实验脚本规格：`r22d_qwen2_sparse_guard_closeout_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r22d_qwen2_sparse_guard_closeout_eval.py` 实现 `mac` 与 `a800` 子命令及 Mac 独立复核入口 `verify_a800(output)`，复用 `r22b` 与 `r22c` 的只读辅助函数（不修改历史脚本）。

### 5.1 锁定常量与预期发射图结构

- `ARM_HYBRID8 = "qwen2-full-q50-hybrid8"`、`ARM_HYBRID4 = "qwen2-full-q50-hybrid4"`
- `VAL_TAGS = tuple(f"val_{i:02d}" for i in range(20))`、`REP4_TAGS = ("val_12", "val_01", "val_10", "val_11")`
- 预期发射图结构（严格复核同一 83 条授权校准样本与 `r22b/calibrated.ptdsl`）：
  - `qwen2-full-q50-hybrid8`：`(boots=37, mulcc=597, rescalec=1081, rotatec=3239, rot_keys=34, sumM=9937)`
  - `qwen2-full-q50-hybrid4`：`(boots=37, mulcc=597, rescalec=1081, rotatec=2701, rot_keys=109, sumM=9937)`

### 5.2 Mac 阶段（`mac` 子命令与 `R22D_MAC_PASS` 门控）

子进程隔离执行并校验单进程 `peak_rss_bytes ≤ 4.0 GiB`：

1. **输入与划分强检**：校验 `A1-qwen-prepare-v2` 划分及确认/报告读取数为 0；只读加载 `r22b/calibrated.ptdsl`、`r22b/frozen-approximations.json`、`r22b/val20_manifest.json`、`r22b/exact_logits.npy`。
2. **全模型重打包**：用全部 83 条授权校准样本调用 `repack_program`（与 R22b/R22c 完全一致的超参），强校验 `boots == 37`、`sumM == 9937`、`gap=128` 与 RSS `≤ 4.0 GiB`。
3. **两档发射、稀疏 28-bit 编码自检与 24 份理想回放**：
   - 强校验两档发射图六元组完全命中第 5.1 节预期；
   - 对 Arm 1 发射图全部稀疏常量（`0 < nz < 32768`）执行独立 28-bit 规范嵌入 IFFT 整数量化自检，强校验最大稀疏常量相对 L2 量化误差 `≤ 1.0e-3`（预期约 `2.64e-4`）；
   - 生成 Arm 1 20 份 `val20` 夹具与 Arm 2 4 份 `REP4_TAGS` 夹具，全部 24 份通过独立 `_replay_trace`（`1e-12 + 1e-12*|ref|`，`max_boot_peak <= 0.55`，`sites_over_0p90 == 0`、`sites_over_1p00 == 0`）。
4. 写出 `r22d/mac-summary.json`（`status: "R22D_MAC_PASS"`）与 `r22d/stage/`（含 R22b 与 R22c 基线摘要）。

### 5.3 A800 阶段（`a800` 子命令与验收指标）

1. 在既有作业 `5475094 / gpu2` 使用 `/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt` 与锁定 runner 完成两档发布编译、`audit_compile_runtime_plan_only`（强校验 37 Boot、3 输入、10 输出、无 `waterline`、存在 `release` 步）与共享初始化批运行（Arm 1 20 份 / 740 Boot + Arm 2 4 份 / 148 Boot，共 24 次解码 / 888 次原生 Boot 逐站核验）。
2. **阶段验收标准（全部通过判 `R22D_A800_COMPLETE`，若全部 24 次解码与 888 次原生 Boot 审计通过但存在阶段指标未达标则判 `R22D_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen2-full-q50-hybrid8`，`val20`） | Arm 2（`qwen2-full-q50-hybrid4`，4 长度分层样本） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `37 / 0`（740 次逐站核验，较 R22b 减 8） | `37 / 0`（148 次逐站核验，较 R22b 减 8） |
| 旋转密钥数 | `34`（严格少于 Arm 2，密钥生成与峰值活分配均低于 Arm 2） | `109` |
| 151,936 词表密文与精确 Top-1 一致 | `≥ 19/20` | `4/4` |
| 151,936 词表密文与近似 Top-1 一致 | `≥ 19/20` | `4/4` |
| 密文与精确 Top-5 词元重合中位数 | `≥ 4/5` | `≥ 4/5` |
| 151,936 词表 Logit 相对近似 L2（中位 / 最大） | `≤ 3.0e-3` / `≤ 2.0e-2` | `≤ 5.0e-3` / `≤ 2.0e-2` |
| 151,936 词表 Logit 相对精确 L2 中位 | `≤ 4.0e-3` | `≤ 6.0e-3` |
| 全槽（327,680 槽）相对近似 L2（中位 / 最大） | `≤ 3.0e-3` / `≤ 2.0e-2` | `≤ 5.0e-3` / `≤ 2.0e-2` |
| 175,744 个填充槽最大实部与虚部误差 | 均 `≤ 1.0e-4` | 均 `≤ 1.0e-4` |
| 虚部误差（相对幅值 / 绝对上限） | `rel_max_imag ≤ 2.0e-4` 且 `max_abs_imag ≤ 3.0e-3` | `rel_max_imag ≤ 2.0e-4` 且 `max_abs_imag ≤ 3.0e-3` |
| 在线执行延迟 | 稳态 19 样本中位 `≤ 6.85 s`、P95 `≤ 7.00 s` 且严格快于 R22b（`7.060 s`） | 4 样本中位 `≤ 6.45 s` 且严格快于 R22d Arm 1 稳态中位与 R22b（`6.579 s`） |
| 峰值活分配显存 | `≤ 32.0 GiB` 且严格低于 Arm 2 | `≤ 38.0 GiB` |

3. **三轮对照、回传与独立复核**：
   - 在 `a800-summary.json` 输出 R22b（45 Boot） vs R22c（37 Boot，无守卫） vs R22d（37 Boot，稀疏编码守卫）三轮 A/B/C 对照，以及独立字段 `original_tolerance_passed_count`（`x/24`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 证据完整回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22d/`，在 Mac 本地运行 `verify_a800` 独立复核全部 24 份 `decoded.json`、`report.json` 与 `runtime-trace.csv.rank0.csv`，写入 `a800-verification.log`，并追加到 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 6. 定向单元测试与既有回归

### 6.1 本轮新增测试：`test_r22d_sparse_encode_guard.py`（T1–T3）

1. **T1（稀疏编码守卫与宽域 RMSNorm 回退）**：构造与 `v22` 同构的宽域稀疏 `MultiTokenLayout(32768, 32, 32, 128)` `rmsnorm`（`domain=(200.0, 5000.0)`，`remez(15)`）及小域 `MultiTokenLayout(128, 2, 16, 32)` `rmsnorm`（`domain=(0.25, 0.35)`），验证宽域稀疏掩码触发守卫并自动退回未融合路径（`_eval_unit_poly` 零调用、算术与精确参考差 `≤ 1e-12`），而高有效幅值小域保持融合；验证 28-bit 规范嵌入 IFFT 量化辅助函数在退回后的稀疏常量上相对误差 `≤ 1e-3`。
2. **T2（Softmax 稀疏守卫边界与数学等价性）**：在 `MultiScoreLayout` 上分别测试常规 `inv_scale`（触发 `fuse_affine`）与极大 `inv_scale`（触发守卫退回 `fuse_affine=False`、`fuse_div=False`），验证两种情形均与 `tensor_run` 全槽差值 `≤ 1e-12`，且常规情形严格减少 `mul_cp`、极大 `inv_scale` 情形保护 `head0` 不含极小系数。
3. **T3（R22d 三轮对照汇总与门控判定）**：验证 `r22d_qwen2_sparse_guard_closeout_eval.py` 的三轮对照字段、`R22D_A800_COMPLETE` / `R22D_A800_COMPLETE_PARTIAL` / 异常拒绝分支及独立原容差与 `formal_security = "NOT_MET"`。

### 6.2 必跑测试命令

覆盖本轮 T1–T3 及全部 14 组现役既有回归（含 R22a、R22b、R22c，共 65 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r22d_*.py' -v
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
  pt_agent/tests/test_r22c_softmax_head_fusion.py -v
```

全部定向测试（T1–T3）与 14 组现役既有回归（共 65 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 7. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R22d 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R22D_A800_COMPLETE`、`R22D_A800_COMPLETE_PARTIAL` 或阻塞状态）及 R22b / R22c / R22d 三轮关键对照表；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

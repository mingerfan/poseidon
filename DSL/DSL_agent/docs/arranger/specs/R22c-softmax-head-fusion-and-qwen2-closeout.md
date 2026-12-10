# R22c：多令牌 Softmax 与 Norm 仿射归约融合及全模型 Qwen2 A800 精度提速收口

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R22b 已在 A800 上跑通全模型端到端两层 Qwen2 因果语言模型（151,936 词表、10 条输出密文、24 次真密文推理与 1,080 次原生 Boot，判定 `R22B_A800_COMPLETE_PARTIAL`），延迟与显存全部达标，但长序列提示（`val_10` 22 令牌、`val_11`/`val_15` 32 令牌）出现 `2.0%–8.2%` 的密文 logit 误差，导致 `hybrid(8)` 一致率为 `18/20`。本轮在**纯 Agent 范围**内修复其根因并完成全模型 Qwen2 的 A/B 对照收口，同时直接惠及后续真实预训练 `Qwen2-0.5B`（R23a）。

---

## 1. 根因定位与优化方案

对 R22b 45 处 Boot 的逐站噪声归因与 MLIR 层级剖析确认了长序列误差的精确物理成因：

1. **原多令牌 Softmax 额外消耗 2–6 个乘法层位**：
   - 在 `_multi_softmax` 中，每轮归约先乘掩码 `head0`（2 层），首轮再乘 `1 / inv_scale`（2 层），进入 `apply` 后又乘多项式区间仿射系数 `2 / (hi - lo)`（2 层），首轮求逆输出后再乘 `1 / inv_scale`（2 层）；`exp` 前同样先后乘 `2^-steps`（2 层）与 `2 / (ehi - elo)`（2 层）。
   - 每轮平方重归一化 `p^2 → sum → remez(15) → normalize` 共耗 24 层，从 `boot_out_level = 30` 降至层 6，比带衰减 Boot 所需的层 7 恰好少 **1 层**。这迫使规划器在每层 Softmax 首轮 `p_0^2` 处（`B05` / `B27`）与首轮 `inv` 输入处（`B03` / `B25`）插入多余 Boot。
2. **因果长序列在 `p_0^2` 处信噪比塌缩**：
   - 因果 Softmax 中第 0 个令牌始终只有 1 个可见键（`p_0[0,0] = 1.0`，`p_0^2 = 1.0`，迫使 `M = 3`），而第 31 个令牌含 32 个可见键（`p_0 ≈ 0.031`，`p_0^2 ≈ 5e-5`）。在 `p_0^2` 处执行 Boot 注入约 `1e-5` 随机噪声后再经 6 次平方放大 `64` 倍，单站即造成 `5.5%–6.4%` 相对误差。
3. **本轮通用算子融合（3 个纯 Agent 文件）**：
   - **`kernels/transformer.py`**：
     - 新增 `_eval_unit_poly(b, u, a, scale=1.0)`，直接对已映射至 `[-1, 1]` 的密文调用 `cheb_eval` 并支持将标量 `scale` 折入多项式系数；
     - 在 `_multi_softmax`（非精确、无观测器路径）中：将 `2^-steps` 与 `2 / (ehi - elo)` 合并为单次标量乘并直接融合偏移与填充槽；将 `1 / divisor` 与 `2 / (hi - lo)` 直接折入既有 `head0` 掩码乘，并将 `1 / divisor` 折入 `cheb`/`remez` 输出系数（`newton` 路径保留 `x` 原尺度，仅将 `1 / divisor` 折入 `head0`）；
     - 在 `_multi_normalize`（非精确、无观测器路径、`cheb`/`remez` 方法）中：将 `2 / (hi - lo)` 直接折入既有 `reducer` 掩码 `1 / D`，并将广播宽度内外的偏移精确映射至 `[-1, 1]`（对非 2 次幂维度如 `Qwen2-0.5B` 的 `D=896` 亦保持全槽零越界）。
   - **`export/transformer_package.py`**：同步顶部 `cheb_eval` 导入替换，并在独立包构建时将 `_eval_unit_poly` 重写为纯冻结系数求值（零 `.poly` 内部导入，满足 `_check_imports` 契约）。
   - **`transformer_lower.py`**：在 `observer is None` 时向 `tr.normalize` 与 `tr.softmax` 传入 `observe=None`，使仓库内 `lower(...)` 与独立导出包在无观测器时激活同一融合算术，并在 `observer is not None` 时完整保留原有原始域观测语义。

**Mac 预研收益（与 R22b 同一份冻结 `calibrated.ptdsl`、权重与 `val20`）**：
- **图规模与 Boot**：整网 Boot 从 **45 降至 37（减少 8 次，-17.8%）**，Rescale 从 1,109 降至 1,079，明密乘从 2,135 降至 2,105，编码载荷从 1,738 降至 1,707，理想回放与原算术逐槽差 `≤ 1.15e-12`。
- **CKKS 噪声仿真**：`val_10` 误差由 `1.195e-1` 降至 `3.854e-3`（下降 31.0 倍），`val_11` 由 `1.593e-1` 降至 `3.099e-3`（下降 51.4 倍），`val_15` 由 `5.896e-2` 降至 `4.490e-3`（下降 13.1 倍），全 20 条留出提示预测一致率达 **20/20**，中位 logit 相对 L2 降至 `1.50e-3`。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码（仅 3 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
     - `DSL/DSL_agent/scripts/pt_agent/export/transformer_package.py`
     - `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r22c_qwen2_fused_closeout_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r22c_softmax_head_fusion.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、既有测试文件、既往轮次实验脚本（含 `r22b_qwen2_full_e2e_eval.py`）、`plan.py`、`stage_plan.py`、`export/package.py`、`export/gpu.py`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络/SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离**：沿用 R22b 的 `A1-qwen-prepare-v2` 划分；重打包仅读 `samples/calibration.npz`（83 条），留出验证仅读 `samples/heldout.npz`（20 条）；严禁读取确认集与报告集（读取计数均为 0）。
5. **独立口径保留**：数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
6. **Mac 资源守卫**：Mac 单进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r22c/`，登记追加到同目录 `registry.jsonl`） |
| R22b 对照输入与冻结拟合 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22b/` 下的 `calibrated.ptdsl`、`frozen-approximations.json`、`val20_manifest.json`、`exact_logits.npy`、`a800-summary.json`（只读复用，严格控制 A/B 变量） |
| 全模型 Qwen2 模型目录 | `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-qwen-prepare-v2-20261028T135355-6529/model`（含 `graph/weights.npz`、`model_info.json`、`samples/calibration.npz`、`samples/heldout.npz`） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`（与 R19a–R22b 相同的既有容器入口）；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用或设备 UUID 不一致，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 生产代码改动规格

### 4.1 `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`

1. 顶部导入改为 `from .poly import act_cheb, act_minimax, cheb_eval`。
2. 在 `apply(...)` 之后新增辅助函数 `_eval_unit_poly(b, u, a, scale=1.0)`：

```python
def _eval_unit_poly(b, u, a, scale=1.0):
    coeffs = a.get('coefficients')
    if coeffs is None:
        if a['method'] == 'cheb':
            from .poly import cheb_fit
            coeffs = cheb_fit(a['fn'], a['deg'], *a['domain'])
        else:
            coeffs = approx.fitted_coefficients(a)
    coeffs = np.asarray(coeffs, dtype=np.float64)
    if scale != 1.0:
        coeffs = coeffs * scale
    return cheb_eval(b, u, coeffs)
```

3. 更新 `_multi_normalize(b, xs, layout, weight, bias, eps, a, rms, exact, observe)`：
   - 定义 `fuse_affine = not exact and observe is None and a['method'] in ('cheb', 'remez')`。
   - 当 `fuse_affine` 为真时：
     - `lo, hi = a['domain']`；方差归约掩码 `slot0[heads] = 2.0 / ((hi - lo) * layout.D)`；若 `not rms`，均值归约仍使用独立的 `1.0 / layout.D` 掩码；
     - 计算方差广播覆盖掩码 `bcast = np.zeros(b.slots, dtype=bool)`，将 `heads[:, None] + np.arange(1 << (min(layout.D, width) - 1).bit_length())` 置为 `True`；
     - `act_off = (2.0 * eps - (hi + lo)) / (hi - lo)`、`pad_u = (2.0 * _safe_domain_pad(a['domain']) - (hi + lo)) / (hi - lo)`；
     - `safe = variance + b.const(np.where(bcast, act_off, pad_u))`；
     - `b.stage('rsqrt')` 后调用 `inverse = _eval_unit_poly(b, safe, a)`。
   - 当 `fuse_affine` 为假时，完整保留原有逻辑与 `observe` 调用不变。

4. 更新 `_multi_softmax(b, xs, layout, exp, inv, *, keep, mask, mask_layout, shift, inv_scale, steps, step_inv, final_inv, exact, observe)`：
   - 定义 `can_fuse = not exact and observe is None`。
   - **`exp` 阶段**：
     - 当 `can_fuse and exp['method'] in ('cheb', 'remez')` 时：
       - `elo, ehi = exp['domain']`、`eff_scale = factor * (2.0 / (ehi - elo))`；仅在 `eff_scale != 1.0` 时执行 `value = value * eff_scale`；
       - `act_off = (-2.0 * shift * factor - (ehi + elo)) / (ehi - elo)`、`pad_u = (2.0 * safe_exp - (ehi + elo)) / (ehi - elo)`；
       - `value = value + b.const(np.where(live, act_off, pad_u))`；
       - `probability = _eval_unit_poly(b, value, exp) * b.const(live)`。
     - 其余情形保持原有逻辑与 `observe` 调用不变。
   - **归约与求逆循环（`iteration in range(steps + 1)`）**：
     - `fuse_affine = can_fuse and attrs['method'] in ('cheb', 'remez')`、`lo, hi = attrs['domain']`；
     - 构造 `first = np.zeros(b.slots)`：
       - `fuse_affine` 为真时 `first[heads] = 2.0 / ((hi - lo) * divisor)`；
       - 否则若 `can_fuse` 为真则 `first[heads] = 1.0 / divisor`（将 `1 / divisor` 折入 `head0`）；
       - 其余情形 `first[heads] = 1.0`；
     - `summed = _lanes(b, probability, layout.head_stride, 1) * b.const(first)`、`total = _lanes(b, summed, layout.head_stride, -1)`；
     - 若 `fuse_affine` 为真：
       - `offset = -(hi + lo) / (hi - lo)`、`safe_u = (2.0 * _safe_domain_pad(attrs['domain']) - (hi + lo)) / (hi - lo)`；
       - `total = total + b.const(np.where(lanes, offset, safe_u))`；
       - `b.stage(f'{name}.inverse')` 后调用 `inverse = _eval_unit_poly(b, total, attrs, scale=(1.0 / divisor))`；
     - 否则：
       - 仅在 `not can_fuse and divisor != 1` 时执行 `total = total * (1 / divisor)`；
       - 其余保持原有 `total + pad`、`observe`、`apply`、`inverse_result` 与 `if divisor != 1: inverse = inverse * (1 / divisor)` 逻辑不变。

### 4.2 `DSL/DSL_agent/scripts/pt_agent/export/transformer_package.py`

1. 第 40 行改为：
   ```python
   text = inspect.getsource(tr).replace('from .poly import act_cheb, act_minimax, cheb_eval',
                                        'from .cheb import cheb_eval')
   ```
2. 在 `for node in ast.walk(tree):` 内 `if node.name == 'apply':` 分支之后追加：
   ```python
   elif node.name == '_eval_unit_poly':
       node.body = ast.parse('''
   coeffs = np.asarray(a['coefficients'], dtype=np.float64)
   if scale != 1.0:
       coeffs = coeffs * scale
   return cheb_eval(b, u, coeffs)
   ''').body
   ```

### 4.3 `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`

1. 第 64 行（`layernorm`/`rmsnorm` 分支）改为：
   ```python
   observe=None if observer is None else (lambda item, lay, cfg: observe('rsqrt', item, lay, cfg))
   ```
2. 第 76 行（`softmax` 分支）改为：
   ```python
   exact=exact, observe=None if observer is None else observe)
   ```

---

## 5. 实验脚本规格：`r22c_qwen2_fused_closeout_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r22c_qwen2_fused_closeout_eval.py` 实现 `mac` 与 `a800` 两个子命令及 Mac 独立复核函数 `verify_a800(output)`，复用 `r22b_qwen2_full_e2e_eval.py` 中的只读辅助函数（不修改 `r22b` 文件）。

### 5.1 锁定常量与预期发射图结构

- `ARM_HYBRID8 = "qwen2-full-q50-hybrid8"`（`--rotation-policy hybrid --rotation-min-uses 8`）
- `ARM_HYBRID4 = "qwen2-full-q50-hybrid4"`（`--rotation-policy hybrid --rotation-min-uses 4`）
- `VAL_TAGS = tuple(f"val_{i:02d}" for i in range(20))`、`REP4_TAGS = ("val_12", "val_01", "val_10", "val_11")`
- 预期发射图结构（严格复核 R22b 同一 83 条校准样本与 `calibrated.ptdsl`）：
  - `qwen2-full-q50-hybrid8`：`(boots=37, mulcc=597, rescalec=1079, rotatec=3239, rot_keys=34, sumM=9937)`
  - `qwen2-full-q50-hybrid4`：`(boots=37, mulcc=597, rescalec=1079, rotatec=2701, rot_keys=109, sumM=9937)`
- 严格对照基线（从 `r22b/a800-summary.json` 读取）：R22b `hybrid(8)`（45 Boot, 34 密钥, 7.060 s, 18/20 Top-1, max L2 `6.672e-2`）与 R22b `hybrid(4)`（45 Boot, 109 密钥, 6.579 s, 4/4 Top-1, med L2 `1.549e-2`, max L2 `8.182e-2`）。

### 5.2 Mac 阶段（`mac` 子命令与 `R22C_MAC_PASS` 门控）

各重型子阶段使用短生命周期子进程隔离并记录单进程 `peak_rss_bytes`（全部必须 `≤ 4.0 GiB`）：

1. **输入与划分强检**：校验 `A1-qwen-prepare-v2` `model_info.json` 划分合法性及确认/报告读取计数为 0；直接只读加载 `r22b/calibrated.ptdsl`、`r22b/frozen-approximations.json`、`r22b/val20_manifest.json`、`r22b/exact_logits.npy`（保证 A/B 唯一变量为本轮算子融合）。
2. **全模型重打包（`repack_program`）**：用全部 83 条授权校准样本（`samples/calibration.npz`）执行 `repack_program`（`scale_mode="s2c_q50p25"`、`token_layout="multi_token"`、`boot_atten_mode="xavg_sens"`、`boot_range_cap=0.36`、`atten_noise_weight=0.05`、`latency_model="profile"`），强校验 `boots == 37`、`sumM == 9937`、`pack(inputs_embeds, layout="multi_token", gap=128)` 与 RSS `≤ 4.0 GiB`。
3. **两档发射与 24 份理想回放**：
   - 分别发射 Arm 1 `hybrid(8)` 与 Arm 2 `hybrid(4)`，强校验六元组完全命中第 5.1 节预期；
   - 生成 Arm 1 20 份 `val20` 夹具与 Arm 2 4 份 `REP4_TAGS` 夹具（每份 3 输入密文 + 10 输出密文，175,744 填充槽严格为 0）；
   - 逐份运行 `_replay_trace`，强校验全部 24 份理想回放满足 `1e-12 + 1e-12*|ref|`，且全部 37 处 Boot 输入峰值满足 `max_boot_peak <= 0.55`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`。
4. 写出 `r22c/mac-summary.json`（`status: "R22C_MAC_PASS"`）与 `r22c/stage/` 上传材料（含 `selection.json` 记录 R22b 对照基线）。仅 `R22C_MAC_PASS` 允许进入 A800 阶段。

### 5.3 A800 阶段（`a800` 子命令与验收指标）

1. **环境强检**：在既有作业 `5475094 / gpu2` 校验 GPU UUID、锁定二进制可执行权限与 `selection.json` 状态 `R22C_MAC_PASS`。
2. **发布编译与 RuntimePlan 审计（两档各 1 次 `hecate-opt`）**：使用 R21a 发布编译参数编译 Arm 1 与 Arm 2，执行 `audit_compile_runtime_plan_only`，强校验 `boot_count == 37`、`len(audit["boots"]) == 37`、`plan["format_version"] in (2, 3)`、无 `waterline`、存在 `release` 步、3 外部输入与 10 最终输出。
3. **共享初始化真密文执行**：
   - Arm 1（`qwen2-full-q50-hybrid8`）：单次共享初始化批运行全部 **20 份 `val20` 夹具**（740 次原生 Boot）。
   - Arm 2（`qwen2-full-q50-hybrid4`）：单次共享初始化批运行 **4 份长度分层夹具**（148 次原生 Boot）。
   - 全部 24 次解码逐份核验 `host_boot_instructions == 0`、`secret_key_assisted_refresh is False`、`native_boot_instructions == 37`、`real_ternary_secret == "PASS"`、Q/P 模数、旋转密钥基数与 37 站 Boot `(ordinal, output_id)` 逐站一致。
   - 除 R22b 全部字段外，每样本额外记录幅值归一化虚部指标 `rel_max_imag = max_abs_imag / max(|approx_logits|)`（同时保留原始 `max_abs_imag` 与旧逐槽容差 `original_tolerance_passed`）。
4. **阶段验收标准（全部通过判 `R22C_A800_COMPLETE`，若全部 24 次解码与 888 次原生 Boot 审计通过但存在阶段指标未达标则判 `R22C_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen2-full-q50-hybrid8`，`val20`） | Arm 2（`qwen2-full-q50-hybrid4`，4 长度分层样本） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `37 / 0`（740 次逐站核验，较 R22b 减少 8 次） | `37 / 0`（148 次逐站核验，较 R22b 减少 8 次） |
| 旋转密钥数 | `34`（严格少于 Arm 2，密钥生成与峰值活分配均低于 Arm 2） | `109` |
| 151,936 词表密文与精确 Top-1 一致 | `≥ 19/20` | `4/4` |
| 151,936 词表密文与近似 Top-1 一致 | `≥ 19/20` | `4/4` |
| 密文与精确 Top-5 词元重合中位数 | `≥ 4/5` | `≥ 4/5` |
| 151,936 词表 Logit 相对近似 L2（中位 / 最大） | `≤ 3.0e-3` / `≤ 2.0e-2` | `≤ 5.0e-3` / `≤ 2.0e-2` |
| 151,936 词表 Logit 相对精确 L2 中位 | `≤ 4.0e-3` | `≤ 6.0e-3` |
| 全槽（327,680 槽）相对近似 L2（中位 / 最大） | `≤ 3.0e-3` / `≤ 2.0e-2` | `≤ 5.0e-3` / `≤ 2.0e-2` |
| 175,744 个填充槽最大实部与虚部误差 | 均 `≤ 1.0e-4` | 均 `≤ 1.0e-4` |
| 虚部误差（相对幅值 / 绝对上限） | `rel_max_imag ≤ 2.0e-4` 且 `max_abs_imag ≤ 3.0e-3` | `rel_max_imag ≤ 2.0e-4` 且 `max_abs_imag ≤ 3.0e-3` |
| 在线执行延迟 | 稳态 19 样本中位 `≤ 6.85 s`、P95 `≤ 7.00 s` 且严格快于 R22b（`7.060 s`） | 4 样本中位 `≤ 6.45 s` 且严格快于 R22c Arm 1 稳态中位与 R22b（`6.579 s`） |
| 峰值活分配显存 | `≤ 32.0 GiB` 且严格低于 Arm 2 | `≤ 38.0 GiB` |

5. **对照、回传与独立复核**：
   - 在 `a800-summary.json` 输出 R22b（45 Boot） vs R22c（37 Boot）逐项 A/B 对照，以及独立字段 `original_tolerance_passed_count`（`x/24`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 证据回传到 Mac `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22c/`，在 Mac 本地运行 `verify_a800` 独立复核全部 24 份 `decoded.json`、`report.json` 与 `runtime-trace.csv.rank0.csv`，写出 `a800-verification.log`，并向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加登记。

---

## 6. 定向单元测试与既有回归

### 6.1 本轮新增测试：`test_r22c_softmax_head_fusion.py`（T1–T4）

1. **T1（`_multi_softmax` 融合数学等价性与层位/明密乘削减）**：在含 `steps=3`、`inv_scale > 1`、`cheb` `exp`、`remez` `inv`/`step_inv` 与 `newton` `final_inv` 的合成因果注意力上，对比 `observer=None`（融合路径）与 `observer` 启用（未融合路径）及 `tensor_run`：验证全槽最大差 `≤ 1e-12`，融合路径严格减少 `mul_cp` 计数并降低求逆乘法深度，且 `observer` 启用时所有原始域观测值完整保留。
2. **T2（`_multi_normalize` 融合与非 2 次幂维度填充槽安全）**：在 `D=16`（2 次幂）与 `D=12`（非 2 次幂、`width=16`、`stride=32`）的 `MultiTokenLayout` 上分别测试 `layernorm` 与 `rmsnorm`（`remez` 方法），验证融合输出与精确参考差值 `≤ 1e-12`，减少 1 次 `mul_cp`，且 `bcast` 广播槽位与外部填充槽均落在 `[-1, 1]` 区间内；同时验证 `newton` 方法回退保留原路径。
3. **T3（独立包导出 `_check_imports` 与 GPU 重打包回放）**：对含 `rmsnorm`（`remez`）+ 因果 `softmax`（`steps=2`、`inv_scale=3.5`）的合成 Qwen2 微模型执行 `export_package`（校验 `_check_imports` 通过、独立包不含 `.poly` 导入、`run_numpy.py` 与参考差 `≤ 1e-12`）与 `repack_program` + `poseidon_gpu_fixture.py make`。
4. **T4（R22c A800 汇总、A/B 对照与门控判定）**：验证 `rel_max_imag` 计算、R22b vs R22c 延迟对比门控、`R22C_A800_COMPLETE` / `R22C_A800_COMPLETE_PARTIAL` / 异常拒绝分支及独立 `original_tolerance_passed_count` 与 `formal_security = "NOT_MET"`。

### 6.2 必跑测试命令

覆盖本轮 T1–T4 及全部 13 组现役既有回归（含 R22a 与 R22b，共 61 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r22c_*.py' -v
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
  pt_agent/tests/test_r22b_qwen2_full_e2e.py -v
```

全部定向测试（T1–T4）与 13 组现役既有回归（共 61 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 7. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R22c 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R22C_A800_COMPLETE`、`R22C_A800_COMPLETE_PARTIAL` 或阻塞状态）及 R22b vs R22c 关键 A/B 对照表（Boot、Top-1 一致、Top-5 重合、logit L2 中位/最大、相对与绝对虚部误差、延迟、显存 + 独立旧容差与 `formal_security = "NOT_MET"`）；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

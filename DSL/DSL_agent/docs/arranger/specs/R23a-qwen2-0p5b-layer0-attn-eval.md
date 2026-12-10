# R23a：真实预训练 Qwen2-0.5B Layer 0 注意力模块多令牌因果行平衡与 A800 真密文验证

日期：2026-12-03  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R22a 与 R22d 已在 A800 上完成全模型 2 层 BERT-tiny SST-2（`R22A_A800_COMPLETE`）与全模型 2 层 Qwen2 151,936 词表 LM（`R22D_A800_COMPLETE`，37 Boot、20/20 与 4/4 Top-1 一致、6.603 s / 6.162 s）。本轮向真实 500M 参数 HuggingFace 预训练大模型 **Qwen2-0.5B**（`D=896, H=14, kv_heads=2, d_h=64, L=32`，含 14:2 因果 GQA、64 维 RoPE、RMSNorm 与跨 1,024 宽分值域 10 步因果 Softmax）横向泛化，完成 Layer 0 完整注意力块（`RMSNorm -> Q/K/V -> RoPE -> 14:2 Causal GQA -> Causal Softmax -> O_proj + Residual`）在 Mac 端的纯校准拟合、低内存重打包与双档发射，并在既有 A800 作业上完成真实密文端到端验证。

---

## 1. 真实 Qwen2-0.5B 带来的两项核心工程突破

将 R22d 的多令牌因果栈直接迁移至真实预训练 `Qwen2-0.5B` Layer 0 注意力块时，Mac 原型诊断锁定了两项制约大模型扩展的物理瓶颈，并在本轮以纯 Agent 最小改动一并解决：

1. **不可变常量向量零拷贝快速路径（`backends/base.py`）**：
   - `Qwen2-0.5B` Layer 0 注意力块在 `MultiTokenLayout(32768, 32, 896, stride=2048)`（`token_groups=2`、每组 16 令牌、2 条输出密文）下产生约 5,937 条 32,768 槽 float64 明文常量（单份约 `1.56 GiB`）。
   - `backends/base.py::_vector` 原实现无条件对输入向量执行 `copy=True`，导致 `CostDag` 录制与 `slots.vector` 缓存同时持有原数组与副本，`repack_program` 独立子进程峰值 RSS 达 `4.320 GiB`（超过 Mac 4.0 GiB 上限）。
   - 对已满足 `type(vec) is np.ndarray`、`dtype == np.float64`、`ndim == 1`、`size == slots`、`not vec.flags.writeable`、`vec.flags.c_contiguous` 且全有限的只读数组直接零拷贝返回原对象，行为严格等价，并将 `Qwen2-0.5B` `repack_program` 独立峰值 RSS 从 `4.320 GiB` 降至 **`3.284 GiB`**（下降 `1.036 GiB`）。
2. **宽分值因果 Softmax 的中点收敛行平衡不变量（`row_scale="sqrt"`）**：
   - 真实 `Qwen2-0.5B` Layer 0 的原始注意力分值在 23 条校准提示上跨度达 `(-25.02, +998.71)`（宽度 `1,023.7`），需要 `steps=10` 轮平方归一化（误差增益 `2^10 = 1,024×`）。
   - 在默认单位和归一化（`sum = 1`）下，第 31 号因果令牌有 32 个有效键，`p_0 ≈ 1/32` 经平方后塌缩至 `p_0^2 ≈ 1/1024 = 9.8e-4`，使第 2 令牌组首个平方后 Boot 节点信号峰值仅 `0.0036`（低于 `0.36` 动态范围 100 倍）；在实测 A800 `q50p25` Boot 噪声底 `σ ≈ 1.8e-6` 下，该塌缩经 10 轮平方放大导致 32 令牌长提示相对 L2 误差高达 `8.5%`（`2×` 噪声下达 `16.5%`）。
   - 本轮为 PT-DSL `softmax` 新增可选属性 `row_scale="sqrt"`（默认 `None`，对所有既有模型与 15 组回归零影响），在前一半平缓轮次（`iteration < switch_step`，`switch_step = max(1, steps // 2)`）维护精确数学不变量 `p'_k(t, j) = sqrt(t + 1) * p_k(t, j)`，并在中点轮次（`iteration == switch_step`）一步无损退回单位和 `p_k(t, j)`：
     - 第 0 轮（`inv`）：将 `w_t = sqrt(t + 1)` 折入 `exp` 后的现有 `live` 掩码，归约掩码取 `1 / (w_t * inv_scale)`（当稀疏占空比触发 `_sparse_encode_safe` 时，归约掩码保底 `1 / w_t`，由稠密标量乘承载 `2 / ((hi - lo) * inv_scale)`），使 `inv` 求逆输入与未平衡路径完全一致；
     - 早期平缓轮次（`1 <= iteration < switch_step`）：令 `w_max = sqrt(L)`，归约输入 `total_t = sum(w_t^2 p^2) / (w_t * w_max) = (w_t / w_max) * sum(p^2)`，恒落于 `[1/L, 1.0] ⊂ (0.012, 1.5)`，求逆输出乘 `1 / w_max` 后满足 `(w_t^2 p^2) / (w_t sum(p^2)) = w_t * (p^2 / sum(p^2))`，第 2 令牌组早期 Boot 信号幅值提升近 32 倍；
     - 中点切换轮次（`iteration == switch_step`）：令 `w_max_sq = L`，归约输入 `total_t = sum(w_t^2 p^2) / w_max_sq = ((t + 1) / L) * sum(p^2)`，恒落于 `[1/L, 1.0] ⊂ (0.012, 1.5)`，求逆输出乘 `1 / w_max_sq` 后精准复原单位和 `p^2 / sum(p^2)`；
     - 后期尖锐轮次（`iteration > switch_step`）：恢复常规单位和归一化，避免尖峰行在后半段抬高衰减系数。
   - **布局无关与实测收益**：`w_max = sqrt(L)` 与 `w_max_sq = L` 仅依赖序列长度 `L`，与令牌分块数无关，`transformer_tensor.py` 与 `_multi_softmax` 逐槽数值吻合至 `1e-13`。Mac 真实 `q50p25` 噪声仿真表明：`val16` 全令牌中位误差从 `2.86%` 降至 **`0.74%`**（降 3.9 倍），32 令牌长提示 `heldout[9]` 误差从 `8.48%` 降至 **`0.92%`**（降 9.2 倍），`sumM = 250`，`max_boot_peak` 从 `0.573` 降至 **`0.510`**，且在 256 条留出提示全部 13 处非线性点保持 **0 越界**与 `1.55e-5` 明文中位误差。
   - 对比历史 `TokenLayout(16384)` 基线（`mul_cc = 66,592`、`rot = 214,698`、`mul_cp = 241,217`、32 输出密文），本轮 `MultiTokenLayout(32768)` 仅需 **`344` 次密密乘（降 193.6 倍）**、**`2,574 / 1,855` 次旋转（降 83.4 / 115.7 倍）**、**`11,961` 次明密乘（降 20.2 倍）**、**`30` 次原生 Boot** 与 **2 条输出密文**。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码（仅 5 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/backends/base.py`
     - `DSL/DSL_agent/scripts/pt_agent/dsl/ops_spec.py`
     - `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`
     - `DSL/DSL_agent/scripts/pt_agent/transformer_tensor.py`
     - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r23a_qwen2_0p5b_layer0_attn_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r23a_qwen2_0p5b_layer0_attn.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、既有测试文件（含 R17a–R22d 全部 15 组回归）、既往轮次实验脚本、`export/package.py`、`export/gpu.py`、`export/transformer_package.py`、`export/transformer_codegen.py`、`plan.py`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络或 SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离与按需权重读取**：
   - 严格沿用已提取的授权划分 `s4-qwen-original-block-training-v1`（`seed=20261024`，共 459 条 `sample_ids`）：校准与重打包仅读 `samples/calibration.npz`（23 条），留出验证仅读 `samples/heldout.npz`（256 条）；确认集（20 条）与报告集（160 条）未提取且读取计数必须为 0。
   - `weights.npz` 全量文件为 `3.97 GB`（559 张量）；本轮仅允许按键名加载 Layer 0 注意力所需的 **12 个张量**（合计 `15.22 MB`），严禁全量读入其余 547 个张量。
5. **独立口径保留**：数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
6. **Mac 资源守卫**：Mac 每个独立阶段子进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r23a/`，登记追加到同目录 `registry.jsonl`） |
| 真实 Qwen2-0.5B 权重文件 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2a2/qwen-restored/pt_agent_results/qwen-normalization-rebased-20261115/work/import/model_info/graph/weights.npz`（只读；仅加载 Layer 0 注意力 12 个 float64 张量） |
| 授权样本与划分目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/qwen05b-samples/model`（只读；含 `model_info.json`、`samples/calibration.npz`、`samples/heldout.npz`） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用、设备 UUID 不一致或锁定二进制不可执行，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 生产代码改动规格（5 个文件）

### 4.1 `backends/base.py`：只读 float64 向量零拷贝快速路径

在 `_vector(vec, slots, *, broadcast)` 开头增加快速路径：

```python
if (type(vec) is np.ndarray and vec.dtype == np.float64 and vec.ndim == 1
        and vec.size == slots and not vec.flags.writeable and vec.flags.c_contiguous):
    if not np.isfinite(vec).all():
        raise BackendError(f"Expected a finite vector of length {(1, slots) if broadcast else (slots,)}")
    return vec
```

其余分支（可写数组、非 float64、长度为 1 的广播、列表/元组等）保持原逻辑不变。

### 4.2 `dsl/ops_spec.py`：`softmax` 新增可选属性 `row_scale`

1. 在 `OPS["softmax"]` 属性字典中增加 `row_scale=AttrSpec('str', choices=('sqrt',))`（默认 `None`；`printer.py` 自动省略 `None` 值，既有 PT-DSL 文本完全不变）。
2. 在 `_softmax(a)` 末尾增加合法性校验：
   ```python
   if a.get('row_scale') is not None and (a['keep'] != 'causal' or a['steps'] <= 0):
       return 'softmax row_scale requires keep="causal" and steps>0'
   ```

### 4.3 `transformer_lower.py`：转发 `row_scale`

在 `dispatch(...)` 的 `elif op.kind == 'softmax':` 分支调用 `tr.softmax(...)` 时透传 `row_scale=a.get('row_scale')`。

### 4.4 `transformer_tensor.py`：布局无关的 `row_scale="sqrt"` 参考执行与观测

在 `elif op.kind == 'softmax':` 分支中：
- 读取 `row_scale = a.get('row_scale')`；
- 当 `row_scale is None` 时保持既有算术完全不变；
- 当 `row_scale == 'sqrt'`（已由类型检查保证 `keep == 'causal'` 且 `steps > 0`）时：
  - `seq_len = x.shape[-2]`，`w_tok = np.sqrt(np.arange(1, seq_len + 1, dtype=np.float64)).reshape((1,) * (x.ndim - 2) + (seq_len, 1))`，`w_max = math.sqrt(float(seq_len))`，`w_max_sq = float(seq_len)`，`switch_step = max(1, a['steps'] // 2)`；
  - 第 0 轮 `exp` 与 `inv` 观测及求逆与原路径一致，归一化后得 `value = (e * w_tok) * inverse`；
  - 平方循环 `for index in range(a['steps']):`（令 `iteration = index + 1`）：
    - `squares = value * value`；
    - 若 `iteration < switch_step`：`tok_div, scalar_div = w_tok, w_max`；
    - 若 `iteration == switch_step`：`tok_div, scalar_div = 1.0, w_max_sq`；
    - 若 `iteration > switch_step`：`tok_div, scalar_div = 1.0, 1.0`；
    - `total = squares.sum(axis=-1, keepdims=True) / (tok_div * scalar_div)`；
    - 调用 `observe(op, role, total, attrs)`、`inverse = apply_point(op, role, total, attrs) / scalar_div`、`inverse_result(op, role, total, inverse)`、`value = squares * inverse`。

### 4.5 `kernels/transformer.py`：`softmax` 与 `_multi_softmax` 的 `row_scale="sqrt"` 实现

1. `softmax(...)` 新增关键字参数 `row_scale=None`，透传至 `_multi_softmax(..., row_scale=row_scale)`；非 `MultiScoreLayout` 路径忽略该参数以兼容 `TokenLayout(16384)` 的计价基线。
2. 在 `_multi_softmax(...)` 中：
   - 当 `row_scale is None` 时，保留 R22d 既有实现一字不动，确保全部既有测试与 R22d 比特级一致。
   - 当 `row_scale == 'sqrt'` 时（要求 `keep == 'causal'` 且 `steps > 0`，否则抛出 `KernelError`）：
     - 若 `exact` 为真，走常规 `exact` 分支；
     - 否则计算 `w_max = math.sqrt(float(layout.L))`、`w_max_sq = float(layout.L)`、`switch_step = max(1, steps // 2)`；
     - 在每个 `group` 内：
       - `n_tok = layout.tokens_in_group(group)`、`tok_ids = group * layout.tokens_per_ct + np.arange(n_tok)`、`w_tok = np.sqrt(tok_ids + 1.0)`；
       - 构造 `live` 与 `live_w`（有效槽填 `w_tok[q, None]`），在 `exp` 评估后乘 `b.const(live_w)`（与 `live` 同一位置，零额外乘法，且 `observe is not None` 时在 `exp` 处仍观测原始移位缩放分值）；
       - 在 `for iteration in range(steps + 1):` 中：
         - `iteration == 0`：`attrs, name, tok_div, scalar_div = inv, 'inv', w_tok[:, None], inv_scale`；
         - `iteration > 0`：先计算 `probability = probability * probability`，`last = final_inv is not None and iteration == steps`，`attrs = final_inv if last else step_inv`，`name = 'final_inv' if last else f'step_inv[{iteration - 1}]'`；若 `iteration < switch_step` 取 `tok_div = w_tok[:, None], scalar_div = w_max`；若 `iteration == switch_step` 取 `tok_div = np.ones((n_tok, 1)), scalar_div = w_max_sq`；否则取 `tok_div = np.ones((n_tok, 1)), scalar_div = 1.0`；
         - 令 `post_scale = 1.0 / scalar_div`，`lo, hi = attrs['domain']`；
         - 检查稀疏守卫：
           - `min_aff = float(np.min(2.0 / ((hi - lo) * tok_div * scalar_div)))`；
           - `min_div = float(np.min(1.0 / (tok_div * scalar_div)))`；
           - `fuse_affine = can_fuse and attrs['method'] in ('cheb', 'remez') and _sparse_encode_safe(min_aff, heads.size, b.slots)`；
           - `fuse_div = can_fuse and _sparse_encode_safe(min_div, heads.size, b.slots)`；
         - 构造 `first = np.zeros(b.slots)`：
           - 若 `fuse_affine`：`first[heads] = 2.0 / ((hi - lo) * tok_div * scalar_div)`；
           - 否则若 `fuse_div`：`first[heads] = 1.0 / (tok_div * scalar_div)`；
           - 否则：`first[heads] = 1.0 / tok_div`；
         - 归约与广播：`summed = _lanes(b, probability, layout.head_stride, 1) * b.const(first)`，`total = _lanes(b, summed, layout.head_stride, -1)`；
         - 求逆分支：
           - 若 `fuse_affine`：加仿射偏移常数后调用 `_eval_unit_poly(b, total, attrs, scale=post_scale)`；
           - 否则若 `can_fuse and attrs['method'] in ('cheb', 'remez')`：若 `not fuse_div` 则乘稠密标量 `2.0 / ((hi - lo) * scalar_div)`，否则乘稠密标量 `2.0 / (hi - lo)`，加仿射偏移常数后调用 `_eval_unit_poly(b, total, attrs, scale=post_scale)`；
           - 否则（含 `newton` 及 `observe is not None`）：若 `not fuse_div and scalar_div != 1.0` 则 `total = total * (1.0 / scalar_div)`，填安全填充值，若 `observe is not None` 调用 `observe(name, total, FlatLayout(b.slots, b.slots), attrs, None)`，调用 `inverse = apply(b, total, attrs, exact=exact)` 与可选 `inverse_result`，若 `post_scale != 1.0` 则 `inverse = inverse * post_scale`；
         - 归一化：`probability = probability * inverse`。

---

## 5. 实验脚本规格：`r23a_qwen2_0p5b_layer0_attn_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r23a_qwen2_0p5b_layer0_attn_eval.py` 实现 `mac` 与 `a800` 子命令以及 Mac 本地独立复核入口 `verify_a800(output)`。复用 `r15a` 的 `run_component` 隔离守卫、`r19a` 的 `_trace_instructions` / `_replay_trace` 与 `r19c`/`r22b`/`r22c` 的 A800 启动与审计辅助函数（不修改历史脚本）。

### 5.1 锁定常量、权重子集与预期发射图结构

- **模型标识与接口**：
  - 程序名 `qwen2_0p5b_layer0_attn`，输入 `inputs_embeds: Cipher[1,32,896]`、`attention_mask: Mask[1,32]`（重打包后 3 条输入密文：2 条隐状态 + 1 条掩码），输出 `2` 条密文（`MultiTokenLayout(32768, 32, 896, stride=2048)`，每条含 `16 * 896 = 14,336` 个有效槽与 `18,432` 个零填充槽，合计 `28,672` 有效槽 + `36,864` 零填充槽）。
  - 严格加载的 **12 个 float64 权重张量**：
    - `original.model.layers.0.input_layernorm.weight` `(896,)`
    - `original.model.layers.0.self_attn.{q,k,v}_proj.{weight,bias}` (`q`: `(896,896)/(896,)`, `k/v`: `(128,896)/(128,)`)
    - `original.model.layers.0.self_attn.o_proj.weight` `(896,896)`
    - `u4.public.n32` `(1,32,896)`、`u4.public.n37` `(1,32,896)`、`u4.public.n39` `(1,32,128)`、`u4.public.n44` `(1,32,128)`
  - 64 维 RoPE 静态 `shuffle` 映射：按 `head_dim=64`（`half=32`）对 Q（14 头共 896 维）与 K（2 头共 128 维）构造逐头前半取负、后半取正的 `(index, sign)` 元组，与 `iteration-13.ptdsl` 逐位一致。
- **评测集与双档命名**：
  - `ARM_HYBRID8 = "qwen05b-l0-attn-q50-hybrid8"`（`--rotation-policy hybrid --rotation-min-uses 8`），评测 `VAL16`（`heldout[0:16]`，`val_00`..`val_15`，长度覆盖 4–32 令牌，含 `val_09` 满长度 32 令牌）。
  - `ARM_HYBRID4 = "qwen05b-l0-attn-q50-hybrid4"`（`--rotation-policy hybrid --rotation-min-uses 4`），评测 4 条长度分层代表样本 `REP4_POSITIONS = (14, 8, 0, 9)`，对应长度严格为 `(4, 12, 25, 32)`（`val_14, val_08, val_00, val_09`）。
- **预期发射图六元组** `(boots, mulcc, rescalec, rotatec, rot_keys, sumM)`：
  - `qwen05b-l0-attn-q50-hybrid8`：`(30, 344, 581, 2574, 63, 250)`（`encodes=5937`, `mulcp=11961`）
  - `qwen05b-l0-attn-q50-hybrid4`：`(30, 344, 581, 1855, 157, 250)`（`encodes=5937`, `mulcp=11961`）

### 5.2 纯校准程序生成规则（`calibrate` 阶段，仅用 23 条 `calibration.npz`）

1. **划分强检**：校验 `model_info.json` 划分版本为 `s4-qwen-original-block-training-v1`、`seed == 20261024`、`len(sample_ids) == 459`、`calibration=23`、`heldout=256`、`confirm=20`、`report=160`、四组两两不交；确认 `confirm.npz` 与 `report.npz` 不读取（计数 0）。
2. **防溢出两遍纯校准**（由于 Qwen2-0.5B Layer 0 原始分值高达 `+998.7 > log(1e308)`，Pass 1 必须采用防溢出探测）：
   - **Pass 1**：以 `steps=12, shift=0.0, inv_scale=1.0` 在 23 条校准样本上执行 `act_mode='exact'` 观测，得 `rsqrt` 观测区间 `(v_lo, v_hi)` 与原始分值区间 `(s_lo, s_hi) = (exp_lo * 4096, exp_hi * 4096)`；设定 `rsqrt_domain = (v_lo / 1.5, v_hi * 1.5)`（`remez(15)`, `relative`）。
   - **Pass 2**：从 `steps = max(2, ceil(log2(max(1.25 * (s_hi - s_lo) / 5.5, 1.0))))` 起（若 `inv_lo = row_min / (1.5 * 1.5 * row_max) < 0.003` 则逐次加 1，直至 `inv_lo >= 0.003`；在 23 条校准集上精确收敛到 `steps = 10`），以 `shift = s_hi`、`inv_scale = 1.0` 执行 `act_mode='exact'` 观测行和 `(row_min, row_max)`；设定：
     - `scale = 2.0 ** -steps`，`span = s_hi - s_lo`；
     - `exp_domain = ((s_lo - 0.25 * span - shift) * scale, (s_hi + 0.25 * span - shift) * scale)`，`exp_method='cheb', exp_deg=11`；
     - `inv_scale = row_max * 1.5`，`inv_domain = (row_min / 1.5 / inv_scale, 1.0)`，`inv_method='remez', inv_deg=31, inv_fit='relative'`；
     - `step_inv_method='remez', step_inv_domain=(0.012, 1.5), step_inv_deg=15, step_inv_fit='relative'`；
     - `final_inv_method='newton', final_inv_domain=(0.012, 1.5), final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative'`；
     - `row_scale='sqrt'`。
   - 用 `print_program(parse(...))` 规范化输出变量名（`v0, v1, ...`）写出 `calibrated.ptdsl`（`slots=16384, layout='token'`）与 `frozen-approximations.json`（`frozen_table`），并记录 `TokenLayout(16384)` 历史 `CountBackend` 基线计价（`mul_cc=66592, rot=214698, mul_cp=241217`）。

### 5.3 Mac 阶段（`mac` 子命令与 `R23A_MAC_PASS` 门控）

全部组件通过 `run_component` 独立子进程执行，每子进程强校验 `guard_peak_rss_bytes ≤ 4.0 GiB`：

1. `calibrate`：按第 5.2 节生成 `calibrated.ptdsl` 与 `frozen-approximations.json`，强校验 `calibration_samples == 23`、`nonlinear_points == 13`（`rsqrt` + `exp` + `inv` + `step_inv[0..8]` + `final_inv`）、`steps == 10`、`row_scale == 'sqrt'`。
2. `heldout`：在全部 **256 条**留出样本上运行精确参考与冻结近似参考（`transformer_tensor.run`），强校验：
   - 全部 13 处非线性点 `violations == 0`；
   - 256 条全令牌与有效令牌相对 L2 中位数均 `≤ 1.0e-4`、最大值均 `≤ 5.0e-4`（预期约 `1.5e-5`）；
   - 写出 `val16_manifest.json`（校验 `REP4_POSITIONS` 长度为 `(4, 12, 25, 32)`）、`exact_outputs_val16.npy` `(16, 32, 896)`、`approx_outputs_val16.npy` `(16, 32, 896)` 与 `plaintext-quality.json`。
3. `repack`：仅使用 23 条 `calibration.npz` 与 12 个权重张量调用 `repack_program`（`scale_mode='s2c_q50p25'`, `token_layout='multi_token'`, `boot_atten_mode='xavg_sens'`, `boot_range_cap=0.36`, `atten_noise_weight=0.05`, `latency_model='profile'`），强校验 `boots == 30`、`sumM == 250`、`layout == 'multi_token'`、`gap == 1`、`peak_rss_bytes ≤ 4.0 GiB`（预期约 `3.28 GiB`）。
4. 两档发射（`ARM_HYBRID8`、`ARM_HYBRID4`）：
   - 强校验两档发射图六元组完全命中第 5.1 节预期，`out_cts == 2`，`len(boots) == len(sites) == ops['bootstrapc'] == 30`；
   - 对 `ARM_HYBRID8` 全部常量执行 28-bit 规范嵌入 IFFT 量化自检：强校验全量 5,937 条常量的最大单槽绝对量化误差 `≤ 5.0e-5`，且将全部常量替换为 28-bit IFFT 量化值后在 `REP4` 4 条代表样本上回放的端到端相对 L2 误差均 `≤ 5.0e-3`（预期 `1.8e-3`–`3.3e-3`），结果写入 `sparse-encode-audit.json`；
   - 生成 Arm 1 16 份 `val_00`..`val_15` 夹具与 Arm 2 4 份 `REP4` 夹具（每份 3 输入密文、2 输出密文），全部 20 份通过独立 `_replay_trace`（`1e-12 + 1e-12*|ref|`，`max_boot_peak <= 0.55`，`sites_over_0p90 == 0`，`sites_over_1p00 == 0`）。
5. 全部通过后组装 `r23a/stage/`（含 `package/`、`val16_manifest.json`、`exact_outputs_val16.npy`、`selection.json`），写出 `r23a/mac-summary.json`（`status: "R23A_MAC_PASS"`）。

### 5.4 A800 阶段（`a800` 子命令与验收指标）

1. 在既有作业 `5475094 / gpu2` 上使用 `/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt` 与锁定 runner 完成两档发布编译、`audit_compile_runtime_plan_only`（强校验 30 Boot、3 输入、2 输出、无 `waterline`、存在 `release` 步）与共享初始化批运行（Arm 1 16 份 / 480 Boot + Arm 2 4 份 / 120 Boot，共 **20 次真密文解码 / 600 次原生 Boot** 逐站核验）。
2. **输出解包与指标计算**：按 `MultiTokenLayout(32768, 32, 896, stride=2048)` 从 2 条输出密文的实部与虚部解包 `(32, 896)` 隐状态，独立统计 36,864 个零填充槽的最大实部与虚部误差；分别计算相对近似明文与精确明文的全令牌相对 L2、有效令牌相对 L2、余弦相似度，以及全槽相对与绝对虚部误差、旧逐槽 CKKS 容差（`1e-5 + 1e-4*|ref|`）。
3. **阶段验收标准（全部通过判 `R23A_A800_COMPLETE`，若全部 20 次解码与 600 次原生 Boot 审计通过但存在阶段指标未达标则判 `R23A_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen05b-l0-attn-q50-hybrid8`，`val16`） | Arm 2（`qwen05b-l0-attn-q50-hybrid4`，`REP4` 长度 4/12/25/32） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `30 / 0`（480 次逐站核验） | `30 / 0`（120 次逐站核验） |
| 旋转密钥数 | `63`（严格少于 Arm 2，密钥生成与峰值活分配均低于 Arm 2） | `157` |
| 全令牌相对近似 L2（中位 / 最大） | `≤ 1.5e-2` / `≤ 3.0e-2` | `≤ 1.5e-2` / `≤ 3.0e-2` |
| 全令牌相对精确 L2（中位 / 最大） | `≤ 1.5e-2` / `≤ 3.0e-2` | `≤ 1.5e-2` / `≤ 3.0e-2` |
| 有效令牌相对精确 L2（中位 / 最大） | `≤ 2.0e-2` / `≤ 3.5e-2` | `≤ 2.0e-2` / `≤ 3.5e-2` |
| 全令牌与有效令牌余弦相似度（最小值） | 均 `≥ 0.999` | 均 `≥ 0.999` |
| 36,864 个填充槽最大实部与虚部误差 | 均 `≤ 1.0e-4` | 均 `≤ 1.0e-4` |
| 虚部误差（相对幅值 / 绝对上限） | `rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-4` | `rel_max_imag ≤ 5.0e-4` 且 `max_abs_imag ≤ 5.0e-4` |
| 在线执行延迟 | 稳态 15 样本（去首条）中位 `≤ 7.50 s`、P95 `≤ 8.00 s` | 4 样本中位 `≤ 7.00 s` 且严格快于 Arm 1 稳态中位 |
| 峰值活分配显存 | `≤ 52.0 GiB` 且严格低于 Arm 2 | `≤ 60.0 GiB` |

4. **回传、独立复核与登记**：
   - 在 `a800-summary.json` 输出 `TokenLayout(16384)` vs `MultiTokenLayout(32768)` 算子缩减对照、两档汇总及逐样本指标，以及独立字段 `original_tolerance_passed_count`（`x/20`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据完整回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r23a/`，在 Mac 本地运行 `verify_a800` 独立复核全部 20 份 `decoded.json`、`report.json` 与 `runtime-trace.csv.rank0.csv`，写入 `a800-verification.log`，并追加到 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 6. 定向单元测试与既有回归

### 6.1 本轮新增测试：`test_r23a_qwen2_0p5b_layer0_attn.py`（T1–T4）

1. **T1（`_vector` 零拷贝只读快速路径）**：验证只读 C 连续 float64 `slots` 长数组经 `backends/base.py::_vector` 返回原对象（`result is vec`），同时对可写数组、非 float64、含 `NaN`/`Inf`、切片非连续视图与长度 1 广播数组仍执行原有拷贝或报错语义。
2. **T2（`softmax` `row_scale="sqrt"` 类型校验、观测一致性与精确等价）**：验证 `ops_spec` 接受 `keep="causal", steps>0, row_scale="sqrt"` 并拒绝 `keep="all"` 或 `steps=0` 的 `row_scale="sqrt"`；在多组 `MultiScoreLayout`（`L=8, H=4, token_groups=2` 与 `L=16, H=2, token_groups=2`）上验证 `transformer_tensor.run`（`act_mode='approx'`）、`_multi_softmax(observe=...)` 与 `_multi_softmax(observe=None)` 三者逐槽误差均 `≤ 1e-12`，且中点切换轮次及之后所有 `step_inv` 输入严格处于 `[1/L, 1.0]`，同时验证在 `inv_scale` 极大触发 `_sparse_encode_safe` 时自动退回稠密标量乘且数值保持 `≤ 1e-12`。
3. **T3（独立导出包闭环）**：在微型合成 2-group GQA+RoPE+`row_scale="sqrt"` 模型上执行 `repack_program`（`s2c_q50p25`、`multi_token`）并子进程运行 `trace_model.py`，验证独立导出包正常发射 MLIR 且 `_replay_trace` 与 `transformer_tensor.run(..., act_mode='approx')` 误差 `≤ 1e-12`。
4. **T4（R23a 验收判据与防泄露强检）**：验证 `r23a_qwen2_0p5b_layer0_attn_eval.py` 的划分校验、2 密文隐状态解包与填充误差统计、`R23A_A800_COMPLETE` / `R23A_A800_COMPLETE_PARTIAL` 判定、异常拒绝分支，以及独立原容差与 `formal_security = "NOT_MET"`。

### 6.2 必跑测试命令

覆盖本轮 T1–T4 及全部 **15** 组现役既有回归（含 R22a、R22b、R22c、R22d，共 68 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r23a_*.py' -v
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
  pt_agent/tests/test_r22d_sparse_encode_guard.py -v
```

全部定向测试（T1–T4）与 15 组现役既有回归（共 68 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 7. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R23a 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R23A_A800_COMPLETE`、`R23A_A800_COMPLETE_PARTIAL` 或阻塞状态）及两档实测对照表（含与历史 `TokenLayout(16384)` 的算子缩减对比）；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

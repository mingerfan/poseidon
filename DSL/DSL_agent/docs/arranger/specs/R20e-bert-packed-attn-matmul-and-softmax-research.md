# R20e：BERT 四路并行注意力矩阵乘、2D BSGS 掩码与纯校准 Softmax 重搜

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R20d 在零底层库与零编译器改动下完成循环页 `k=1` 卷积、惰性重缩放规划与敏感度最优整数衰减 `xavg_sens`：ResNet-20 `val32` 触达 `18` Boot 理论下限与 `2.527 s` 稳态在线、`32/32` Top-1 全部达标；BERT Layer 0 切换 `q50p25 + xavg_sens` 将 Boot 从 `58` 降至 `20`、`direct` 在线从 `3.174 s` 压至 `2.692 s`（留出实部相对 L2 中位 `6.768e-4`，恢复 Tier-2 PASS）。R20d 的算子剖面显示，BERT Layer 0 剩余开销高度集中在两处：`v5 (Q @ K^T)` 与 `v7 (P @ V)` 各占 `40` 次 `mul_cc` 与 `319` 次旋转（合占总旋转 `64.7%`），以及源自旧 CPU `l_max=5` 冻结配置的 `v6` Softmax（`steps=4`、五次 `deg0=63` Newton 求逆，独揽 `13/20` 次 Boot 与 `108/228` 次 `mul_cc`）。

本轮严格停留在**纯 Agent 层**（仅改动 `kernels/transformer.py` 一份生产源码；零底层库改动、零编译器源码改动、零 `compiler_profiles/` 改动、零二进制重编、零 Slurm 作业变动），一次性补齐 BERT Layer 0 纯 Agent 层的两项高收益算子与近似优化：

1. **四路并行对角打包注意力矩阵乘与 2D BSGS 注意力掩码（`kernels/transformer.py`）**：
   - 利用 `MultiTokenLayout` 默认槽步长 `stride >= 2 * D` 预留空闲高半通道及 `32,768` 槽内空闲后半令牌块的结构特征，在 `_multi_matmul` 中对满足单组四路无碰撞条件的 `Q @ K^T` 与 `P @ V` 同步打包 `2` 个半通道 × `2` 个令牌块共 **4 条对角线**并行归约／广播，在零近似误差下将 `L=40` 的循环次数从 `40` 压至 `10`：
     - `Q @ K^T`：`mul_cc` 从 `40` 降至 **`10`（`-75%`）**，`mul_cp` 从 `40` 降至 **`15`**，旋转从 `319` 降至 **`87`（`-72.7%`）**；
     - `P @ V`：`mul_cc` 从 `40` 降至 **`10`（`-75%`）**，`mul_cp` 从 `40` 降至 **`12`**，旋转从 `319` 降至 **`86`（`-73.0%`）**；
     - 完整支持 `keep in ('all', 'causal')`、任意 `L >= 4`（含非 4 倍数奇数长度）、`scale` 与 GQA（`heads % kv_heads == 0`），不满足无碰撞几何条件时自动沿既有单路路径执行。
   - 在 `_multi_attention_mask` 中对单组 `n_q > 4` 且满足 `(n2 - 1) * n1 + ring <= stride` 的掩码构造启用 2D BSGS（`n1 = isqrt(n_q)`），保持乘法深度 `1` 不变，将 `L=40` 掩码旋转从 `41` 压至 **`13`（`-68.3%`）**，消除 `28` 把高成本单次旋转密钥。
   - 两项纯代数优化合起来零误差、零近似改动即消除 BERT Layer 0 一半旋转（`986 → 493`）、`60` 次 `mul_cc` 与 `99` 把 `direct` 旋转密钥（`177 → 78`）。
2. **模型无关、纯校准 Softmax 重搜（`compact_softmax_program`，`experiments/r20e_bert_packed_attn_and_softmax_eval.py`）**：
   - 仅使用 24 条已授权 SST-2 校准样本（零留出样本访问），经 `transformer_tensor.run(..., act_mode='exact')` 观测每个 `softmax` 节点的精确输入分数与首轮行和范围，按统一安全留白规则（分数上下各扩 `25%` 跨度，首轮行和下界除以 `2.5`、上界乘以 `2.5`）构造适配 `q50p25` 大深度链的紧凑 2 轮平方 Softmax：`steps=2`、`exp = cheb(deg=11)`、`inv = remez(deg=31, fit='relative')`、`step_inv = remez(deg=15, fit='relative', domain=(0.014, 1.35))`、`final_inv = newton(deg0=31, iters=1, fit='relative', domain=(0.014, 1.35))`。
   - 数学机制：平方归一化中前两轮（`inv` 与 `step_inv[0]`）的标量缩放偏差在下一轮平方再除和时解析抵消，仅需保持中间和稳居后续求逆定义域内；末轮 `final_inv` 以 `newton(31, 1)` 实现 `< 2e-6` 相对精度。
   - Mac 已实测：结合四路并行注意力矩阵乘、2D BSGS 掩码与重搜 Softmax，BERT Layer 0 的精确明文对齐度与原冻结版本一致（24 条校准中位 `1.847e-3`、4 条评估样本均 `<=` 冻结版本），同时整层图结构压至 **`14` Boot（较 R20d 降 `30%`，较 R20b 降 `75.9%`）**、**`103` `mul_cc`（`-54.8%`）**、**`194` `rescalec`（`-48.9%`）**、**`469` `rotatec`（`-52.4%`）**、**`78` 把 `direct` 旋转密钥（`-55.9%`）**、`sumM = 226`（`-68.5%`），Mac `q50p25` 噪声仿真留出中位 `rel_L2 = 6.00e-4`（4 样本均 `< 7.1e-4`），预计 A800 在线延迟由 `2.692 s` 降至 **`~1.63 s`（`direct`）** 与 **`~1.69 s`（`hybrid(2)`，`55` 密钥）**。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
2. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r20e_bert_packed_attn_and_softmax_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`kernels/conv.py`、`kernels/poly.py`、`kernels/pool.py`、`kernels/multi.py`、`lower.py`、`stage_plan.py`、`plan.py`、`export/` 下任何文件及任何 `compiler_profiles/` 文件。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_r5_*.py`、`test_poseidon_gpu_*.py`、`test_r8e4_*.py`、`test_r19a_*.py`–`test_r19f_*.py`、`test_r20a_*.py`–`test_r20d_*.py`）与既有的 `r19a`–`r20d` 实验脚本。
- 禁止修改冻结权重或原冻结 `approximations.json`／`program.ptdsl` 磁盘资产；Arm 1 原样使用冻结 Softmax 与冻结 `expected_outputs`，Arm 2／3 经内存中的确定性 `compact_softmax_program` 生成新程序与近似表，且必须同时核验相对于**新近似明文**的 Tier-2 精度与相对于**精确 BERT Layer 0**（`act_mode='exact'`）的端到端精度。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 SST-2 确认／报告集 `2000..3871` 或任何 CIFAR 报告／确认分片；`compact_softmax_program` 仅允许读取已授权的 24 条 SST-2 校准样本。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r20e/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 四路并行对角打包注意力矩阵乘：`kernels/transformer.py`

1. 顶部新增标准库导入 `import math`（属于 `sys.stdlib_module_names`，通过独立导出包导入审计）。
2. **`_multi_matmul(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, *, packed: bool = True)`**：
   - 保持既有参数校验、`dh`、`score`、`output` 构造以及 `packed=False` 或几何条件未命中时的全部行为逐字不变。
   - 令 `half = heads * dh`、`blk_lanes = b.slots // (2 * rl.stride)`、`g_count = (rl.L + 3) // 4`、`split = 2 * g_count`。
   - 当 `packed` 为真且同时满足以下六项无碰撞条件时，分派至内部辅助函数 `_multi_matmul_packed4(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, score, output, dh)`：
     1. `rl.token_groups == 1`；
     2. `rl.L >= 4`；
     3. `2 * half <= rl.stride`；
     4. `rl.L + split <= blk_lanes`；
     5. `dh == score.head_stride`；
     6. `transpose_b or 2 * split <= dh`。
3. **`_multi_matmul_packed4(...)` 精确实现**：
   - 令 `L, stride, half = rl.L, rl.stride, heads * dh`、`blk_lanes = b.slots // (2 * stride)`、`blk_shift = blk_lanes * stride`、`g_count = (L + 3) // 4`、`split = 2 * g_count`。
   - 调用 `aligned = _align_kv(b, right, rl, heads, kv_heads, dh)` 取 `k0 = aligned[0]`。
   - 构造四路打包键值 `kv_quad`（`1` 次 `mul_cp`、`4` 次旋转，完整避免块间越界）：
     - 令 `hi_mask = np.zeros(b.slots)`，`hi_mask[:split * stride] = 1.0`；
     - `k_hi = k0 * b.const(hi_mask)`，`k_lo = k0 - k_hi`；
     - `b_both = k0 + k_hi.rotate(-L * stride) + k_lo.rotate(split * stride - blk_shift) + k0.rotate(-(L - split) * stride - blk_shift)`；
     - `kv_quad = b_both + b_both.rotate(stride - half)`（块 0 低半为 `d=0..split-2` 偶数基准、块 0 高半为 `+1` 奇数基准、块 1 低半为 `+split` 基准、块 1 高半为 `+split+1` 基准）。
   - **分支 A（`transpose_b == True`，`Q @ K^T`）**：
     - 令 `q0 = left[0]`，`q_hl = q0 + q0.rotate(-half)`，`q_quad = q_hl + q_hl.rotate(-blk_shift)`，`coeff = scale if scale is not None else 1.0`；
     - 对 `g in range(g_count)`：
       - `kg = kv_quad if g == 0 else kv_quad.rotate(2 * g * stride)`；
       - `red = _lanes(b, q_quad * kg, dh, 1)`；
       - 构造单张联合掩码 `mask = np.zeros(b.slots)`：遍历四象限 `((0, 0, 2 * g), (0, half, 2 * g + 1), (blk_shift, 0, split + 2 * g), (blk_shift, half, split + 2 * g + 1))`，若 `d < L` 则调用 `active = _score_keys(score, 0, 0, d, keep)`，当 `active.size` 非空时置 `starts = blk + active * stride + half_off` 与 `mask[starts[:, None] + np.arange(heads) * dh] = coeff`；
       - 若 `np.any(mask)`：令 `part = red * b.const(mask)`，追加 `part if g == 0 else part.rotate(-2 * g)` 至 `terms`；
     - 令 `acc = accumulate(terms)`；
     - 四象限归位（`3` 次旋转、最多 `4` 张清理掩码，严格保持填充槽为零）：遍历 `((0, 0, 0, 0), (0, half, 1, half - 1), (blk_shift, 0, split, blk_shift - split), (blk_shift, half, split + 1, blk_shift - split + half - 1))`，构造 `m = np.zeros(b.slots)` 选中该象限中全部 `d = d_lo + 2 * g < L` 的 `active` 槽位 `blk + active * stride + half_off + 2 * g + h * dh`；若 `np.any(m)` 则令 `q_part = acc * b.const(m)` 并追加 `q_part if shift_rot == 0 else q_part.rotate(shift_rot)` 至 `out_parts`；
     - 返回 `[accumulate(out_parts)], output`。
   - **分支 B（`transpose_b == False`，`P @ V`）**：
     - 令 `p0 = left[0]`，`p_hl = p0 + p0.rotate(1 - half)`，`p_quad = p_hl + p_hl.rotate(split - blk_shift)`（因 `2 * split <= dh`，四象限打包零碰撞、零掩码）；
     - 对 `g in range(g_count)`：
       - `vg = kv_quad if g == 0 else kv_quad.rotate(2 * g * stride)`，`pg = p_quad if g == 0 else p_quad.rotate(2 * g)`；
       - 按分支 A 相同方式构造联合掩码 `mask`（系数为 `1.0`），若 `np.any(mask)` 则令 `part = pg * b.const(mask)` 并追加 `_lanes(b, part, dh, -1) * vg` 至 `terms`；
     - 令 `acc = accumulate(terms)`，`folded = acc + acc.rotate(blk_shift)`，`folded = folded + folded.rotate(half)`；
     - 构造有效输出掩码 `out_mask = np.zeros(b.slots)`，置 `starts = np.arange(L) * stride` 与 `out_mask[starts[:, None] + np.arange(half)] = 1.0`，返回 `[folded * b.const(out_mask)], output`。

### 2.2 2D BSGS 多令牌注意力掩码：`kernels/transformer.py`

- **`_multi_attention_mask(b, layout, group, mask, mask_layout, *, bsgs: bool = True)`**：
  - 保持既有参数校验以及 `bsgs=False` 或条件未命中时的行为逐字不变。
  - 当 `bsgs` 为真、`layout.token_groups == 1`、令 `n_q = layout.tokens_in_group(group)`、`n1 = max(1, int(math.isqrt(n_q)))`、`n2 = (n_q + n1 - 1) // n1` 且满足 `n_q > 4` 与 `(n2 - 1) * n1 + layout.ring <= layout.stride` 时，执行 2D BSGS 快路径：
    1. `value = mask[0] + mask[0].rotate(-layout.ring)`；
    2. 构造 `n1` 份 Baby 旋转：`babies = [value if j == 0 else value.rotate(j * (1 - layout.stride)) for j in range(n1)]`；
    3. 对每个 Giant 步 `k in range(n2)`：构造 `inner = [babies[j] * plain(b, layout.ring, j * layout.stride + k * n1) for j in range(n1) if k * n1 + j < n_q]`，当 `inner` 非空时令 `part = accumulate(inner)`、`r_k = k * n1 * (1 - layout.stride)`，追加 `part if r_k == 0 else part.rotate(r_k)` 至 `outer`；
    4. 令 `diagonal = accumulate(outer)`，返回 `accumulate(diagonal if h == 0 else diagonal.rotate(-h * layout.head_stride) for h in range(layout.H))`。
  - 对外接口 `matmul` 与 `_multi_softmax` 调用 `_multi_matmul` 与 `_multi_attention_mask` 时保持默认 `packed=True` 与 `bsgs=True`，从而全模型自动继承并在独立导出包（`export/transformer_package.py`）中自动生效。

### 2.3 模型无关、纯校准 Softmax 重搜：`compact_softmax_program`（`experiments/r20e_bert_packed_attn_and_softmax_eval.py`）

- 签名：`compact_softmax_program(program, weights, approximations, calibration_inputs, *, score_margin: float = 0.25, inv_scale_margin: float = 2.5, step_domain: tuple[float, float] = (0.014, 1.35), final_domain: tuple[float, float] = (0.014, 1.35)) -> tuple[Program, dict, dict]`。
- 严格校验 `score_margin >= 0`、`inv_scale_margin > 1.0`、`0 < step_domain[0] < step_domain[1]`、`0 < final_domain[0] < final_domain[1]` 且 `program` 至少含一个 `softmax` 节点（否则抛 `ValueError`）。
- 两趟纯校准精确观测（均在 `calibration_inputs` 上调用 `transformer_tensor.run(..., act_mode='exact')`，零权重名硬编码、零留出样本访问）：
  1. **Probe 1（原始分数范围）**：构造临时程序副本，将全部 `softmax` 节点设为 `shift=0.0, steps=0, inv_scale=1.0`，经 `observer` 捕获每个 `<out>::exp` 激活输入，记录 `s_min, s_max`，令 `span = s_max - s_min`、`shift = s_max`、`s_lo = s_min - score_margin * span`、`s_hi = s_max + score_margin * span`、`exp_domain = ((s_lo - shift) * 0.25, (s_hi - shift) * 0.25)`；
  2. **Probe 2（首轮行和范围）**：构造临时程序副本，将全部 `softmax` 节点设为 `shift=shift, steps=2, inv_scale=1.0`，经 `observer` 捕获每个 `<out>::inv` 精确行和 `t0`，校验 `t0.min() > 0`，令 `t0_lo = float(t0.min()) / inv_scale_margin`、`t0_hi = float(t0.max()) * inv_scale_margin`、`inv_scale = t0_hi`、`inv_domain = (t0_lo / inv_scale, 1.0)`。
- 构造新程序 `compact_program`：将全部 `softmax` 节点属性更新为：
  - `shift=shift, inv_scale=inv_scale, steps=2`；
  - `exp_method='cheb', exp_domain=exp_domain, exp_deg=11, exp_deg0=None, exp_iters=None, exp_fit=None`；
  - `inv_method='remez', inv_domain=inv_domain, inv_deg=31, inv_deg0=None, inv_iters=None, inv_fit='relative'`；
  - `step_inv_method='remez', step_inv_domain=step_domain, step_inv_deg=15, step_inv_deg0=None, step_inv_iters=None, step_inv_fit='relative'`；
  - `final_inv_method='newton', final_inv_domain=final_domain, final_inv_deg=None, final_inv_degrees=None, final_inv_eps=None, final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative'`。
- 重建近似表 `compact_table`：保留 `approximations` 中全部非该 `softmax` 节点的条目（如 `v10::rsqrt`、`v12`、`v15::rsqrt`），并合入 `export.transformer_package.points(compact_program)` 生成的新 `v6::exp`、`v6::inv`、`v6::step_inv`、`v6::final_inv` 系数；返回 `(compact_program, compact_table, diagnostics)`（`diagnostics` 记录每个 `softmax` 节点的观测分数与行和范围及配置定义域）。

---

## 三、实验脚本与验收流程：`experiments/r20e_bert_packed_attn_and_softmax_eval.py`

提供 `--stage {mac, stage, a800}`（仅 Mac 端使用的模块如 `repack_program`、`transformer_tensor`、`frozen_plain_forward`、`export.transformer_package` 一律在对应函数内按需延迟导入，确保远端 `--stage a800` 仅依赖标准库、NumPy 与既有远端驱动，首遍无导入报错运行）。

三个 Arm 命名常量：
- `BERT_PACKED_FROZEN_DIRECT = 'bert-layer0-q50-packed-frozen-direct'`（纯代数消融：冻结 Softmax + 四路并行矩阵乘 + 2D BSGS 掩码，`direct`）
- `BERT_PACKED_SOFTMAX_DIRECT = 'bert-layer0-q50-packed-softmax-direct'`（全量 R20e：重搜 Softmax + 四路并行矩阵乘 + 2D BSGS 掩码，`direct`）
- `BERT_PACKED_SOFTMAX_HYBRID2 = 'bert-layer0-q50-packed-softmax-hybrid2'`（全量 R20e，`hybrid(2)` 紧凑密钥集）

### 3.1 `--stage mac`（Mac 离线验证与样本构造）

1. 读取 `$PT_RESULTS/r19a/mac-assets.json` 的冻结 BERT Layer 0 资产（24 条已授权 SST-2 校准样本与 4 条冻结评估样本 `cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`），调用 `compact_softmax_program(program, weights, approximations, calibration)` 生成紧凑 Softmax 程序与近似表。
2. **精确明文对齐与定义域安全审计**：
   - 在 24 条校准样本及 4 条冻结评估样本上，分别以 `transformer_tensor.run(..., act_mode='exact')`、原冻结程序与新紧凑程序计算输出，记录 `exact_vs_approx` 相对 L2（分全令牌 `all` 与有效令牌 `active` 两种口径），并用 `observer` 核验新紧凑程序在全部 24 条校准样本与 4 条冻结评估样本上，`v6::exp`、`v6::inv`、`v6::step_inv[0]`、`v6::final_inv` 的实际观测值全部严格落入各自配置定义域内（零越界）。
3. **两份导出包与三份轨迹发射**（均采用 `scale_mode='s2c_q50p25', token_layout='multi_token', conv_schedule='standard', boot_atten_mode='xavg_sens', calibration_inputs=calibration, boot_range_cap=0.36, atten_noise_weight=0.05, latency_model='profile'`，均启用 `--s2c-lazy-rescale --s2c-alap-levels`）：
   - 冻结包发射 **Arm 1 (`bert-layer0-q50-packed-frozen-direct`)**：`--rotation-policy direct`；
   - 紧凑包发射 **Arm 2 (`bert-layer0-q50-packed-softmax-direct`)**：`--rotation-policy direct`；
   - 紧凑包发射 **Arm 3 (`bert-layer0-q50-packed-softmax-hybrid2`)**：`--rotation-policy hybrid --rotation-min-uses 2`。
4. **样本输入一致性、夹具构造与独立理想回放**：
   - 对 4 条冻结评估样本，校验其输入向量与 R19d／R20b 历史夹具完全一致；
   - Arm 1 校验新打包输出参考与 R19d／R20b 冻结 `expected_outputs` 一致并复用标准夹具格式；Arm 2／3 以 `frozen_plain_forward(repacked, weights, compact_table, value)` 构造新标准夹具（`format_version=1`、`tolerances={'atol': 1e-5, 'rtol': 1e-4}`，保存至 `$PT_RESULTS/r20e/bert-layer0/compact_samples/`）；
   - 同时为 4 条评估样本写出轻量精确参考 `$PT_RESULTS/r20e/bert-layer0/exact_refs/<tag>.json`（含 `exact_output`（`40×128` 实数矩阵）、`tokens`、`attention_mask` 与 `frozen_approx_vs_exact_rel_l2_all`），供远端 `--stage a800` 纯 NumPy 计算密文相对精确 BERT Layer 0 的端到端相对 L2；
   - 对全部 3 个 Arm 在 4 条冻结评估样本与 24 条校准样本上运行 `_replay_trace`，记录理想回放差、Boot 输入峰值、算子计数、密钥数、`sumM` 与 ALAP 层位统计，并监控进程 RSS `< 4.0 GiB`。

#### Mac 放行线（全部满足输出 `R20E_MAC_PASS`，否则停机报 `R20E_BLOCKED_MAC_GATE`）

- **Arm 1 (`bert-layer0-q50-packed-frozen-direct`)**：
  - `boots == 21`、`ops['mulcc'] == 168`、`ops['rescalec'] == 295`、`ops['rotatec'] == 493`、`rotation_summary['distinct_offsets'] == 78`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 14.5`、`sumM <= 760`；
  - 4 条冻结样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0`、校准峰值 `≤ 0.505`、评估样本峰值 `≤ 0.65`。
- **Arm 2 (`bert-layer0-q50-packed-softmax-direct`)**：
  - `boots == 14`、`ops['mulcc'] == 103`、`ops['rescalec'] == 194`、`ops['rotatec'] == 469`、`rotation_summary['distinct_offsets'] == 78`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 15.5`、`sumM <= 260`；
  - 精确明文对齐与定义域审计：24 条校准样本 `new_vs_exact` 有效令牌相对 L2 中位 `<= 1.90e-3`、最大 `<= 2.30e-3`，4 条评估样本的 `new_vs_exact` 相对冻结版本增量均 `<= 2.0e-5`，全部 4 处 Softmax 定义域零越界；
  - 4 条评估样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0`、校准峰值 `≤ 0.505`、评估样本峰值 `≤ 0.65`。
- **Arm 3 (`bert-layer0-q50-packed-softmax-hybrid2`)**：
  - `boots == 14`、`ops['mulcc'] == 103`、`ops['rescalec'] == 194`、`ops['rotatec'] == 522`、`rotation_summary['distinct_offsets'] == 55`、`rotation_summary['rotation_min_uses'] == 2`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 15.5`（较下压前下降 `≥ 6.5` 层）、`sumM <= 260`；
  - 满足与 Arm 2 相同的精确明文对齐、定义域零越界、理想回放与 Boot 峰值放行线。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R20E_MAC_PASS`，将三个 Arm 及其样本夹具与 `exact_refs/` 打包至 `$PT_RESULTS/r20e/stage/`（`selection.json` 同步嵌入 R20b／R20c／R20d 历史 BERT A800 汇总用于对照表）。

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R20E_BLOCKED_A800_JOB`，禁止新建或取消任何 Slurm 作业。
- 执行顺序（每 Arm 间调用 `_settle_gpu`，均执行 `hecate-opt` 编译加 `audit_plan` 与 `audit_runtime_plan_only` 双审计，记录 `compile_and_audit_wall_s`，**三档统一使用 `--s2c-profile s2c-first-degree59-da2-q50p25`**）：
  1. **Arm 1 (`bert-layer0-q50-packed-frozen-direct`)**：`--rotation-limit 78`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  2. **Arm 2 (`bert-layer0-q50-packed-softmax-direct`)**：`--rotation-limit 78`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  3. **Arm 3 (`bert-layer0-q50-packed-softmax-hybrid2`)**：`--rotation-limit 55`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测。
- **逐遍核验（全部 12 次真密文运行、总计 `84 + 56 + 56 = 196` 次原生 GPU Boot）**：
  - 每次运行均须通过 `stage == 'complete'`、`host_boot_instructions == 0`、`real_ternary_secret == 'PASS'`、精确 Q/P 素数匹配、`native_boot_instructions` 匹配编译站点数、逐站 `runtime-trace` Boot 匹配及同 Arm 共享初始化一致性；
  - 除既有 Tier-2 指标（密文相对近似明文的 `rel_l2_real_all_tokens`、`rel_l2_real_active_tokens`、`padding_max_real`、`padding_max_imag`、`max_abs_imag`）外，每遍读取 `exact_refs/<tag>.json` 并按 `ct_arr = real.reshape(128, 256)[:40, :128]` 计算密文相对**精确 BERT Layer 0** 的 `rel_l2_vs_exact_all_tokens` 与 `rel_l2_vs_exact_active_tokens`，在 `summary` 中汇总 `heldout_vs_exact_rel_l2_median` 与 `heldout_vs_exact_active_rel_l2_median`。
- **阶段判定**：
  - 全部 3 个 Arm（12 次真密文解码、196 次原生 GPU Boot）通过双审计与逐站核验，且同时满足：
    - **Arm 1 (`bert-layer0-q50-packed-frozen-direct`)**：`native_boot_instructions == 21`、`rotation_keys == 78`、`key_generation_ms <= 50000.0`、`allocated_peak_bytes <= 45 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 2220.0`、**BERT Tier-2 PASS**（3 条留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）、`heldout_vs_exact_rel_l2_median <= 2.1e-3`、`max_abs_imag <= 3.0e-4`；
    - **Arm 2 (`bert-layer0-q50-packed-softmax-direct`)**：`native_boot_instructions == 14`、`rotation_keys == 78`、`key_generation_ms <= 50000.0`、`allocated_peak_bytes <= 45 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 1800.0`、**BERT Tier-2 PASS**、`heldout_vs_exact_rel_l2_median <= 2.0e-3`、`max_abs_imag <= 2.5e-4`；
    - **Arm 3 (`bert-layer0-q50-packed-softmax-hybrid2`)**：`native_boot_instructions == 14`、`rotation_keys == 55`、`key_generation_ms <= 38000.0`、`allocated_peak_bytes <= 40 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 1880.0`、**BERT Tier-2 PASS**、`heldout_vs_exact_rel_l2_median <= 2.0e-3`、`max_abs_imag <= 2.5e-4`；
    判定为 **`R20E_FULL_PASS`**；
  - 若全部 3 个 Arm 完成双审计与 12 遍真密文解码但任一性能或精度指标未达标，判定为 **`R20E_A800_COMPLETE_PARTIAL`**；
  - 独立保留原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）统计与 `formal_security == 'NOT_MET'`；写出 `$PT_RESULTS/r20e/a800-summary.json`（含 R20b／R20c／R20d／R20e BERT 对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py`

- **T1 (`test_t1_packed4_matmul_and_bsgs_mask_equivalence_and_counts`)**：
  - 在 BERT 精确几何 `(slots=32768, L=40, heads=2, kv_heads=2, dh=64, stride=256, keep='all')` 上核验 `_multi_matmul(..., packed=True)` 与 `packed=False` 全槽差 `≤ 1e-12`，且 `CountBackend` 计数精确达到：`Q @ K^T` 为 `mul_cc=10, mul_cp=15, rot=87`（旧路径 `40, 40, 319`）、`P @ V` 为 `mul_cc=10, mul_cp=12, rot=86`（旧路径 `40, 40, 319`）；
  - 核验 `_multi_attention_mask(..., bsgs=True)` 与 `bsgs=False` 全槽差 `≤ 1e-12`，且 `CountBackend` 计数精确达到 `rot=13, max_depth=1`（旧路径 `rot=41, max_depth=1`）；
  - 覆盖泛化矩阵：`(32768, L=40, causal, scale=0.125)`、非 4 倍数奇数长度 `(32768, L=37, all/causal)` 与 `(8192, L=5, dh=16, stride=64, all)`、GQA `(32768, L=24, H=4, KV=2, dh=32, causal)`、触发 `P @ V` 自动回退的 `(32768, L=39, H=4, KV=2, dh=32, all)`（`2*split=40 > dh=32`）以及多组回退 `(2048, L=24, H=2, dh=32, stride=128)`，全部满足 `≤ 1e-12`。
- **T2 (`test_t2_compact_softmax_program_and_repack_audit`)**：
  - 在合成迷你多令牌自注意力程序（`slots=4096, L=8, H=2, dh=16, stride=64`、`softmax` 带 `mask`）上调用 `compact_softmax_program`，核验其仅依赖校准输入生成 `steps=2`、`exp_deg=11`、`inv_deg=31`、`step_inv_deg=15`、`final_inv_deg0=31, final_inv_iters=1` 与对应 4 项近似系数，且零权重名硬编码、非法参数抛 `ValueError`；
  - 将该紧凑程序经 `repack_program(..., scale_mode='s2c_q50p25', token_layout='multi_token', boot_atten_mode='xavg_sens', boot_range_cap=0.36, atten_noise_weight=0.05, calibration_inputs=cal)` 与 `trace_model.py --s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct` 导出，核验独立包核心导入审计通过、理想回放误差 `≤ 1e-12`、以及 `audit_plan` 与 `audit_runtime_plan_only` 双审计通过。
- **T3 (`test_t3_r20e_mac_gate_exact_ref_and_stage_verdict`)**：
  - 核验 `mac_gate` 对三档精确图计数（`21/168/295/493/78`、`14/103/194/469/78`、`14/103/194/522/55`）、校准／样本峰值上限、精确明文对齐与定义域零越界检查的通过与阻断逻辑；
  - 核验密文相对精确 BERT 参考 `rel_l2_vs_exact_all_tokens` 与 `rel_l2_vs_exact_active_tokens` 计算、`R20E_FULL_PASS` 与 `R20E_A800_COMPLETE_PARTIAL` 判定逻辑及 `formal_security == 'NOT_MET'`。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r20e_*.py' -v
   ```
2. 定向既有回归（零修改旧测试，0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && PYTHONPATH=".:pt_agent/tests" python3 -m unittest \
     pt_agent/tests/test_u4_adjustments.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r19c_s2c_opt.py \
     pt_agent/tests/test_r19f_xavg_int_atten.py \
     pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
     pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
     pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py \
     pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20e_bert_packed_attn_and_softmax_eval \
     --stage mac --output "$PT_RESULTS/r20e"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20e_bert_packed_attn_and_softmax_eval \
     --stage stage --output "$PT_RESULTS/r20e" --mac-summary "$PT_RESULTS/r20e/mac-summary.json"
   ```
4. A800 真密文三档实测（仅在 `R20E_MAC_PASS` 后，上传 `stage/` 到既有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r20e_bert_packed_attn_and_softmax_eval \
     --stage a800 --root "$REMOTE_R20E_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r20e/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

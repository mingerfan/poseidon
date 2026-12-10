# R19b：C3 多 Token 紧凑打包（`MultiTokenLayout`）与 BERT Layer 0 在 `gpu-api @ 35b3053b` 上的四样本 A800 全通规格

本规格直接攻克 R16a/R18a/R19a 共同暴露的最大结构瓶颈——BERT Layer 0 的 40 个 token 逐条独占整条密文（在 32,768 槽下槽利用率仅 `0.39%`），导致 R19a 下出现 `4,160` 次 Boot、`93 万` 条算子并在 `eager` 预编码下爆显存（`72.99 GiB` OOM）。本轮在 C3 布局层落地通用、零模型硬编码的 **`MultiTokenLayout` + `MultiScoreLayout`（对角循环注意力）**，将 40 个 token 合并进 **1 条密文**（FFN 512 维为 2 条密文），复用作业 `5473110` 上已构建通过冒烟的 `gpu-api @ 35b3053b`（`s2c-first-degree22-da3-q43-dnum4-real-only`，`28.17 ms/Boot`）与 `poseidon_s2c_plan_runner`（零重编底层库），实现：

1. **Boot 次数、指令数与显存量级跳水**：BERT Layer 0 在 32,768 槽下 Boot 从 `4,160` 压至 **`~100–160` 次（约 30× 降幅）**、显存从 `>76 GiB` OOM 压回单卡安全区、A800 在线执行从 R16a `430 s` / R18a `206 s` 大幅压低；
2. **首次拿到 BERT Layer 0 在 `real-only` S2C-first 原生自举下的全四样本密文精度与 Tier-2 验收结果**（检验 `real-only` 实数投影对 R16a/R18a 中 `J_imag = 5,500–14,700` 虚部主导误差的根治效果）；
3. **完全通用与可切换**：通过 `layout="multi_token"` 与 `PipelineConfig.lowering.layout="multi_token"` 开关控制，既有 `layout="token"` 与全部 CNN / Transformer 旧测试 100% 保持原行为。

---

## 一、改动范围与严格边界

- **允许改动范围（均为向后兼容扩展，默认参数不改旧行为）**：
  - DSL 契约：`DSL/DSL_agent/scripts/pt_agent/dsl/ops_spec.py`、`DSL/DSL_agent/scripts/pt_agent/dsl/interface.py`、`DSL/DSL_agent/scripts/pt_agent/dsl/typecheck.py`；
  - C3 布局与算子核：`DSL/DSL_agent/scripts/pt_agent/kernels/layout.py`、`DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`、`DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`、`DSL/DSL_agent/scripts/pt_agent/lower.py`；
  - 导出、打包与管线开关：`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`、`DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`、`DSL/DSL_agent/scripts/pt_agent/export/templates/_package/runtime.py`、`DSL/DSL_agent/scripts/pt_agent/pipeline.py`；
  - 新增：`DSL/DSL_agent/scripts/pt_agent/experiments/r19b_bert_multitoken_eval.py`、`DSL/DSL_agent/scripts/pt_agent/tests/test_r19b_multi_token.py`；
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；结果与登记写入仓库外 `$PT_RESULTS/r19b/` 与 `$PT_RESULTS/registry.jsonl`。
- **严格不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、既有 `compiler_profiles/`、冻结模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）、CKKS 原容差（`1e-5 + 1e-4 * abs(ref)`）、BERT Tier-2 口径（`rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）及任何既有测试断言。严禁重编 A800 底层 Poseidon / Runtime / Hecate 工具链（直接复用 R19a 已有构建目录与 `poseidon_s2c_plan_runner`）、使用随机输入校准、触碰 SST-2 `confirm / report`（索引 `2000..3871`）、调用 DeepSeek API、改 SSH/网络、新建或取消 Slurm 作业、执行 `git commit / push / PR`。

---

## 二、阶段 1（Mac 纯 CPU）：通用 `MultiTokenLayout` / `MultiScoreLayout` 与全部 Transformer 算子核

### 2.1 DSL 与布局定义（`dsl/*`、`kernels/layout.py`、`lower.py`）

1. **DSL 合法性**：
   - 在 `dsl/ops_spec.py` 的 `_LAYOUT` 允许值中新增 `"multi_token"` 与 `"multi_score"`；
   - 在 `dsl/interface.py` 的 `'tokens'` 允许打包布局中新增 `'multi_token'`；
   - 在 `dsl/typecheck.py` 中：`matmul(transpose_b=True)` 当输入为 `'multi_token'` 时输出标签为 `'multi_score'`，`matmul(transpose_b=False)` 当输入为 `('multi_score', 'multi_token')` 时输出标签为 `'multi_token'`（旧 `'token' / 'score'` 路径零改动）。
2. **`MultiTokenLayout(n: int, L: int, D: int, stride: int)`**（`kernels/layout.py`）：
   - 通用步长推导辅助函数 `multi_token_layout(n: int, L: int, D: int, *, stride: int | None = None) -> MultiTokenLayout`：
     - `d_pad = 1 << (D - 1).bit_length()`；
     - 若未显式传 `stride`：取 `stride = min(n, 2 * d_pad)`（保证只要 `2 * d_pad <= n`，每个 token 槽道始终保留 `2 * d_pad` 宽度，例如 `D=128` 在 `n=32768` 与 `n=8192` 下均为 `stride = 256`，使线性层情形 A/B 均严格满足 `B <= stride // 2`、零跨 token 槽位重叠）；
     - 校验 `stride >= 2`、`stride & (stride - 1) == 0`、`stride <= n`；
   - 属性：`tokens_per_ct = min(L, n // stride)`、`token_groups = (L + tokens_per_ct - 1) // tokens_per_ct`、`feature_chunks = (D + stride - 1) // stride`、总密文块数 `token_groups * feature_chunks`；
   - 槽位映射：对任意 `0 <= t < L`、`0 <= d < D`，位于密文 `(t // tokens_per_ct) * feature_chunks + (d // stride)`、槽位 `(t % tokens_per_ct) * stride + (d % stride)`，全部其余槽严格为 `0.0`；
   - 实现 `blocks`（每项返回 `(start, end, FlatLayout(n, min(n, count_t * stride)))` 以兼容 `export/package.py` 的 `layout_record`）、`layout_record`（`kind='multi_token'`）、`layout_from_record`、`pack_sequence` 与 `unpack_sequence`（严格核对打包后非活跃填充槽为 `0.0`）。
3. **`MultiScoreLayout(n: int, L: int, H: int, Lk: int, stride: int, head_stride: int, key_ring: int | None = None, diagonal: bool = True)`**（`kernels/layout.py`）：
   - 要求 `L == Lk`、`tokens_per_ct = min(L, n // stride)`、`token_groups = (L + tokens_per_ct - 1) // tokens_per_ct`、`ring = L if token_groups == 1 else tokens_per_ct`（`key_ring` 缺省即取 `ring`）、`token_groups * ring <= head_stride` 且 `H * head_stride <= stride`；当 `Lk <= dh`（`dh = D // H` 为 2 的幂次）且 `token_groups * ring <= dh` 时取 `head_stride = dh`（例如 BERT Layer 0 在 `n=32768` 与 `n=8192` 下均有 `dh = 64 = head_stride`：`1 * 40 <= 64`、`2 * 32 <= 64`，与 `MultiTokenLayout` 头偏移 `h * dh` 完全对齐、零头重排）；
   - 对角循环映射（`diagonal=True`）：查询 `i`（组 `g_q = i // tokens_per_ct`、组内下标 `q = i % tokens_per_ct`）、头 `h`、键组 `g_k ∈ [0, token_groups)`、相对偏移 `δ ∈ [0, ring)` 对应键 `j = g_k * tokens_per_ct + ((q + δ) % ring)`（仅 `j < Lk` 活跃），位于密文 `g_q`、槽位 `q * stride + h * head_stride + g_k * ring + δ`；
   - 注册进 `layout_record`（`kind='multi_score'`）、`layout_from_record`；同步将 `MultiTokenLayout`、`MultiScoreLayout` 加入 `transformer_lower.py` 的 `SEQUENCE`、`uses_transformer`（含 `'multi_token', 'multi_score'`），以及 `lower.py` 的 `_pack_layout` 与全部序列布局分支（注意保持 `kernels/transformer.py` 仅使用标准库、`numpy` 与相对导入 `.layout/.slots/.poly/.approx`，满足 `export/package.py:_check_imports`）。

### 2.2 全套 `MultiToken` 算子核（`kernels/transformer.py` & `transformer_lower.py`）

保留全部既有 `TokenLayout / ScoreLayout` 分支不动，新增 `MultiTokenLayout / MultiScoreLayout` 通用分派（同时覆盖单组全紧凑 `token_groups == 1` 与多组 `token_groups > 1` 路径，绝不硬编码 `40 / 128 / 512 / 2`）：

1. **逐点算子（`add / sub / mul / scale / bias`）与激活（`act`）**：
   - `add / sub / mul / scale / bias` 直接逐块密文执行（`bias` 平铺到每个活跃 token 的有效特征槽，非活跃槽填 `0.0`）；
   - `activation` 对每个密文块先做 `apply(b, x, a)`（若多项式域不含 `0`，先用零 Q 深度的 `addcp` 把非活跃槽置为域中点 `(lo+hi)/2`），末尾乘该块的活跃槽掩码（仅活跃槽为 `1.0`，其余为 `0.0`），确保非活跃槽归零。
2. **多 Token 零泄漏块对角 BSGS 线性层 `linear(x, W, b)`（`1` 次 `mul_cp` 深度，支持任意 `I → O`）**：
   - 保持 `stride` 与输入一致（输出布局 `MultiTokenLayout(n, L, O, stride=layout.stride)`，全层所有 token 始终固定在 `t * stride`，**全程零 token 重排**）；
   - 设子块宽度 `B = min(stride // 2, next_pow2(I), next_pow2(O))`（当 `stride >= 2` 且为 2 的幂次时，`B` 恒为整除 `stride` 的 2 的幂次且 `2 * B <= stride`，例如 `stride=256` 下 `128→128`、`128→512`、`512→128` 均为 `B = 128`，`stride=8` 下 `4→2` 为 `B = 2`）；权重按 `B × B` 分块（不足 `B` 的尾行/尾列补 `0.0`）：
     - **情形 A（`I <= B`，完整输入严格落在 `[0..B-1]`、槽 `[B..2B-1]` 全为 `0.0`，如 `128→128`、`128→512`）**：
       - 对每个 token 组做 1 次零深度翻倍 `x_dup = x + x.rotate(-B)`（每个 token 槽内无碰撞地形成 `[x_t, x_t]`）；
       - 仅算一次 `n1 - 1` 个 baby-step 旋转 `rot(x_dup, 0..n1-1)` 并在全部输出块 `ceil(O / B)` 间共享；对每个 `B × B` 输出块运行标准 BSGS（权重对角线平铺到该组全部活跃 token 的 `[0..B-1]`，其余槽严格置 `0.0`），再按 `-(out_base)` 移位拼入对应输出密文 `c_out = (out_block * B) // stride` 并加平铺偏置；
     - **情形 B（`I > B`，统一覆盖 `B < I <= stride // 2` 如 `stride=8` 的 `4→2` 以及 `I > stride // 2` 如 `512→128`）**：
       - 将输入切为 `ceil(I / B)` 个宽度为 `B` 的子块 `(c_in, in_base)`（`in_base = (b_in * B) % stride`），输出切为 `ceil(O / B)` 个子块 `(c_out, out_base)`（`out_base = (b_out * B) % stride`）；
       - 在左移约定 `y[j] = x[(j + k) % n]` 下，对每个输入密文块 `c_in` 仅算一次 `baby[r] = ct.rotate(r)`（`0 <= r < n1`）；对每个输出子块 `(c_out, out_base)` 与每个 `(in_base, g)`，跨全部拥有相同 `in_base` 的输入密文块 `c_in` 合并累加后再执行 giant-step：
         - 非回绕项（`i + g*n1 + r < B`，`j = i + g*n1 + r`）：在槽 `(t*stride + in_base + i + g*n1) % n` 放置权重 `W_blk[i, j]` 乘 `baby[r]`，合并后统一执行 `.rotate(in_base - out_base + g*n1)`；
         - 回绕项（`i + g*n1 + r >= B`，`j = i + g*n1 + r - B`）：在槽 `(t*stride + in_base + i + g*n1 - B) % n` 放置权重 `W_blk[i, j]` 乘 `baby[r]`，合并后统一执行 `.rotate(in_base - out_base + g*n1 - B)`；
       - 因 `B <= stride // 2` 且 `n1 <= B`，偏移区间 `[-(n1 - 1), B - 1]` 宽度 `B + n1 - 1 <= 2*B - 1 < stride`，不同 token `t` 的槽集模 `n` 严格互不相交——对任意 `I > B` 与任意 `O` 均保持**严格 `1` 次 `mul_cp` 深度、零跨 token 泄漏、零额外掩码消耗**。
3. **多 Token 并发层归一化 `normalize`（`layernorm / rmsnorm`）**：
   - 令 `d_pad = next_pow2(D)`，在每条密文内对全部活跃 token 同步执行 `log2(d_pad)` 次规约旋转（`+step`）求 `mean`，乘 `slot0` 掩码（每个活跃 token 首槽 `1/D`）后做 `log2(d_pad)` 次广播旋转（`-step`）得 `mean_bcast`，`centered = x - mean_bcast`（若 `D < d_pad`，乘 `[0..D)` 活跃槽掩码避免尾槽污染方差；`D == d_pad` 时零额外掩码）；
   - 同法对 `centered * centered` 规约并广播得 `variance`；
   - **非活跃槽安全域填充（0 Q 深度）**：用单次 `addcp` 对活跃槽加 `eps`、对全部非活跃槽加 `rsqrt` 域中点 `0.5 * (lo + hi)`，使全 `slots` 槽均落入 `rsqrt` 安全域；在全密文并发执行一次 `rsqrt` 后，乘平铺后的 `weight`（非活跃槽为 `0.0`）并加平铺 `bias`。
4. **对角循环注意力 `matmul`（`transpose_b=True / False`）与 `softmax`**：
   - **统一单组/多组循环结构**（当 `dh = D // H` 为 2 的幂次、`H * head_stride <= stride`、`token_groups * ring <= head_stride`，且当 `token_groups == 1` 时满足 `2 * L * stride <= n`；若 `token_groups > 1`，因 `tokens_per_ct * stride == n`，每组 `K[g_k]`、`V[g_k]` 天然模 `tokens_per_ct` 环循环，无需翻倍）：
     - 记 `ring = L if token_groups == 1 else tokens_per_ct`；单组构造 `K_ring = [K[0] + K[0].rotate(-L * stride)]`（1 次旋转、0 Q 深度），多组直接取 `K_ring = K`；`V_ring` 同理（支持 `kv_heads < heads` 时按 `kh = h // (heads // kv_heads)` 映射）；
   - **`Q @ K^T`（`transpose_b=True`）**：
     - 对每组查询 `g_q`、每组键 `g_k`、每个偏移 `δ = 0 .. ring - 1`：`prod = Q[g_q] * K_ring[g_k].rotate(δ * stride)`，沿每个 `dh` 头宽做 `log2(dh)` 次规约求和，乘头首槽掩码（仅活跃查询且 `g_k * tokens_per_ct + ((q + δ) % ring) < L` 处填 `scale` 或 `1.0`），旋转 `-(g_k * ring + δ)` 累加进 `MultiScoreLayout` 的第 `g_q` 条密文；
   - **`softmax`（`MultiScoreLayout` 全 `H * L` 行并发）**：
     - 若提供 `attention_mask`（`v1`）：对每组键 `g_k` 合成该组循环掩码 `m_cyc_k`（单组 `v1 + v1.rotate(-L)`；多组截取 `[g_k*T .. min(L, (g_k+1)*T))` 补零至 `T` 后加 `.rotate(-T)`），对组内每个活跃查询 `q` 执行 `m_cyc_k.rotate(q - q * stride - g_k * ring) * mask_[q*stride + g_k*ring .. q*stride + (g_k+1)*ring)` 累加并沿 `H` 个头广播（`-h * head_stride`），合成 `mask_diag`（**仅 `1` 次 `mul_cp` 深度、0 `mul_cc`、0 Boot**）；若无掩码则直接用静态活跃键掩码；
     - **非活跃槽安全域填充（0 Q 深度）**：`exp` 前先完成 `(x - shift) * 2^-steps` 并将非活跃槽置为 `exp` 域安全值（若 `0` 在域内则为 `0`，否则加域中点）；执行 `exp` 后乘活跃分数掩码与 `mask_diag`（非活跃与填充键槽严格归零）；
     - 沿 `head_stride` 规约求和并广播至每行 `0..head_stride-1`（按 `inv_scale` 缩放若非 1），在每次 `inv` / `step_inv` / `final_inv` 前均以零 Q 深度 `addcp` 将非活跃槽填为对应反演域中点 `0.5 * (lo + hi)`，确保全部物理槽无越界尖峰；执行 `steps` 轮 `_square_normalize` 后输出仍在同一 `MultiScoreLayout` 密文；
   - **`Attn @ V`（`transpose_b=False`）**：
     - 对每组查询 `g_q`、每组键 `g_k`、每个偏移 `δ = 0 .. ring - 1`：提取 `p = P[g_q].rotate(g_k * ring + δ) * head_slot0_mask`，在每个 `dh` 宽度内向左广播 `log2(dh)` 次，乘 `V_ring[g_k].rotate(δ * stride)` 并累加，直接落入 `MultiTokenLayout(n, L, H * dh, stride)`。

### 2.3 导出与管线接通（`export/gpu.py`、`_package/ops.py`、`_package/runtime.py`、`pipeline.py`）

- `export/gpu.py`：在 `repack` 与 `repack_program` 新增可选参数 `token_layout: str = 'token'`（允许 `{'token', 'multi_token'}`，默认 `'token'` 保持向后兼容），当 `token_layout == 'multi_token'` 时**仅将原 `layout="token"` 的 `pack` 改写为 `layout="multi_token"`**（保留 `Mask` 参数的 `layout="flat"` 不变）；
- `export/templates/_package/ops.py` 与 `runtime.py`：支持 `layout in ('multi_token', 'multi_score')` 打包以及 `MultiTokenLayout / MultiScoreLayout` 的 `pack_sequence / unpack_sequence` 与多块输出收集；
- `pipeline.py`：`C3LoweringComponent` 当 `config.lowering.layout == "multi_token"` 时**仅改写 `pack` 且原布局为 `"token"` 的节点**（绝不覆写 `Mask` 的 `"flat"`），并将该布局透传至后续降级与导出链路。

---

## 三、阶段 2：定向单测（T1–T6）与 Mac 双档案预检

### 3.1 定向单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r19b_multi_token.py`（纯 CPU）

1. **T1（`MultiTokenLayout` / `MultiScoreLayout` 打包解包与序列化）**：验证多种 `(L, D, stride, slots)` 的往返精确相等（非活跃槽严格为 `0.0`）与 `layout_record / layout_from_record` 往返全等；
2. **T2（矩形与缩维 `linear` 数学精确等价）**：覆盖情形 A（`128→128`、`128→512`）与情形 B（含 `B < I <= stride // 2` 如 `stride=8` 的 `4→2`、`5→3`，`I > stride // 2` 如 `512→128`，以及 `I > B` 且 `O > B` 如 `512→512`），对比 `MultiTokenLayout` vs `TokenLayout`（及明文 NumPy `X @ W^T + b`），要求最大误差 `≤ 1e-12` 且非活跃槽严格 `0.0`；
3. **T3（`layernorm` + `act` 并发精确等价与非活跃槽域保护）**：验证 `MultiTokenLayout` 下全部 token 与 `TokenLayout` 误差 `≤ 1e-12`，且 `rsqrt` 输入全槽均落入声明域内（无越界尖峰）；
4. **T4（对角循环 `Q@K^T` + `softmax` + `Attn@V` 完整注意力块精确等价）**：含变长右填充 `attention_mask`（如 3/8/22 个有效 token），验证 `MultiTokenLayout` 整块输出与 `TokenLayout` 最大绝对差 `≤ 1e-12`；
5. **T5（端到端迷你 Transformer 导出包 + `s2c_v4` 规划发射与审计）**：验证经 `repack_program(..., scale_mode='s2c_v4', token_layout='multi_token')` 导出的独立包通过 `trace_model.py --rotation-policy naf_pow2` 与 `audit_plan` 校验；
6. **T6（全量既有回归 0 失败）**：复跑 `test_r15b`、`test_r16a`、`test_r17a`、`test_r18a`、`test_r19a`、`test_poseidon_gpu_repack`，全部 0 失败。

### 3.2 Mac 离线双档案预检（`r19b_bert_multitoken_eval.py --stage mac`）

对冻结 **BERT Layer 0**（24 条授权 SST-2 分层校准样本 `0..999`，绝不触碰 `confirm / report`）：
1. **主目标（`poseidon_gpu32768_s2c`，32,768 槽、`boot_range_cap = 0.48`、`token_layout="multi_token"`、`rotation_policy="naf_pow2"`）**：
   - 验证独立双精度理想回放相对原 `TokenLayout` 参考最大误差 **`≤ 1e-12 + 1e-12|ref|`**（对 `cal_0` 与 3 条留出样本全检，且全部非活跃填充槽为 `0.0`）；
   - 验证全部 24 条校准样本 `max_boot_peak <= 0.48`，全部 3 条留出样本 `sites_over_0p90 == 0`；
   - 核对规划 Boot 次数从 R19a 的 `4,160` 骤降至 **`≤ 250` 次**、输出密文数降至 **`1` 条**、`distinct_offsets <= 29`、`trace_model.mlir.gz` 体积与规划耗时大幅下降；
2. **跨槽位通用性对照（Mac 仅规划检查 `poseidon_gpu8192_native` + `multi_token`）**：验证同一套代码在 `8,192` 槽下同样无需改模型即跑通重打包与理想回放（记录 Boot 数相对 `1,400` 的降幅），写入 `$PT_RESULTS/r19b/mac-summary.json`。

---

## 四、阶段 3（A800）：BERT Layer 0 `multi_token` 在 `gpu-api @ 35b3053b` 上的四样本全通实测

直接复用作业 `5473110`（`gpu4` 空载时）已构建通过的 `/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/`（`poseidon_s2c_plan_runner`）与 `hecate-opt @ 5e91402`（**零重编底层库**）；`r19b_bert_multitoken_eval.py` 可直接导入复用 `r19a_s2c_gpu_eval.py`、`r18a_bert_accuracy_keys_eval.py` 与 `r16a_a800_bert_pilot.py` 的夹具、运行与误差口径辅助函数（不改旧脚本）：

1. **编译与双审计**：
   - 以 `--compile-profile release --elide-large-attrs`（`eager` 非 Waterline、`--runtime-plan-memory=true --runtime-plan-memory-reuse=true`）编译 BERT Layer 0 `multi_token` V2/V3 RuntimePlan；
   - 核验 `format_version in (2, 3)`、`plan.waterline` 为空、总指令数与 bundle 体积，并通过 `audit_plan` 与 `audit_runtime_plan_only` 全站 100% 审计；
2. **四样本串行真机密文执行（`s2c-first-degree22-da3-q43-dnum4-real-only`）**：
   - 串行运行与 R16a/R18a 完全相同的 4 条 SST-2 样本：`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`；
   - 从单条解码输出 `output_0` 按 `MultiTokenLayout(32768, 40, 128, stride=256)` 精确解包 `(40, 128)` 有效特征与全部 `27,648` 个非活跃填充槽，按与 R16a/R18a **完全一致的公式**计算：
     - `rel_l2_real_all_tokens`、`rel_l2_real_active_tokens`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`imag_to_real_J_ratio`、`padding_max_real`、`padding_max_imag`；
     - `boots`、`rotation_basis`、`key_generation_ms`、`boot_setup_ms`、`initialization_ms`、`boot_submission_ms`、`online_execution_ms`、`total_plan_ms`、`cold_seconds`、`allocated_peak_bytes`、`gpu_peak_used_mib`；
   - **三项单列验收**（同 R16a/R18a 不可变口径）：
     - **BERT Tier-2 参考**（留出 `rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充实虚部 `< 1e-5`）；
     - **原逐槽 `J ≤ 1` 通过率**；
     - **安全审计状态**（`main_hw=32768`、`ephemeral_hw=32`、`log₂(PQ)=1775.35 < 1782`，独立 128-bit 格安全待正式评估故正式准入仍单列 `NOT_MET`）。
3. 与 R16a、R18a（Arm 1 / Arm 2）、R19a（OOM）汇总对照表写入 `$PT_RESULTS/r19b/a800-summary.json`。

---

## 五、执行命令与阶段判定

```bash
# 1. Mac 阶段 1–2：定向单测、既有回归与双档案预检
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r19b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r19a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r17a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r18a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

python3 -m pt_agent.experiments.r19b_bert_multitoken_eval --stage mac \
  --output "$PT_RESULTS/r19b"

# 2. A800 阶段 3：复用已有构建在作业 5473110 gpu4 串行执行 BERT multi_token 四样本实测
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r19b_bert_multitoken_eval.py --stage a800 \
  --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r19b-bert-multitoken
```

### 阶段判定

- **`R19B_TIER2_PASS`**：T1–T6 与全部既有回归 0 失败；BERT Layer 0 `multi_token` 在 A800 上以 `boots <= 250`、`host_boot == 0`、`real-only` 原生 S2C-first 自举完整解码 4/4 样本且无 OOM，**Tier-2 参考 PASS**（留出 `rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）；原逐槽容差与安全状态如实单列。
- **`R19B_A800_COMPLETE_TIER2_MISS`**：工程验收全部达成（T1–T6、4/4 完整解码、Boot 与在线耗时量级大幅下降、显存安全、虚部显著压低），Tier-2 尚有残余实部缺口时完整记录误差分解与下一步定位证据。
- **`R19B_MAC_PASS_A800_DEFERRED`** / **`R19B_BLOCKED_*`**：Mac 阶段通过而 A800 暂缓，或任一阶段出现数学/审计/编译/运行违约时立即停机保留现场。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、Mac 32k/8k 预检对照、A800 上 R16a vs R18a vs R19a vs R19b 的完整 Boot/显存/耗时/实虚部精度对照表、与 spec 不一致之处及未完成项。

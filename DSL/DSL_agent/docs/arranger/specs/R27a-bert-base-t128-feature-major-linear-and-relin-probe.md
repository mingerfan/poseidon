# R27a：BERT-base（T=128）特征优先全环线性/归一化/FFN1024 与 3-Poly 重线性化探针验证

## 0. 背景与目标

R26c 在 `BERT-base (T=128, n=32768)` 上已将 `CoreAttn` 单例在线延迟从 R26a 的 `12.759 s` 压至 `5.538 s`（19 Boot，`rescale_only`），完整单层无代理实测总计为 `13.143 s`（融合口径，39 Boot）与 `12.457 s`（独立组件口径）。当前单层剩余开销集中在两处：

1. **线性层与 FFN 的 `token_major` 回绕拆半开销**：在 `token_major`（`slot(t, f) = t * 256 + f`）下，单个特征块宽度为 256，跨 256 槽边界的矩阵对角旋转无法在单密文内回绕，BSGS 对每个对角块被迫拆成 `wrap = 0` 与 `wrap = B` 两份明文掩码与两次 `MulCP`/`AddCC`。因此 `Linear768 (768 -> 768)` 需 `4,599` 次 `MulCP`、`138` 次旋转与 `46` 个旋转键；`FFN512 (768 -> 512 -> 768)` 需 `6` 个分片覆盖 `3,072` 通道，合计 `4.825 s`（约占整层近四成时间）与 `37,000+` 次编码。
2. **R26c 3-Poly `ckks.addcc` 编译器探针超时未决**：R26c 规格限定 1 秒探针超时，锁定的 `hecate-opt` 启动尚未完成即被终止（`timed_out = True`），导致 `CoreAttn` 未能实测 `s2c_lazy_mulcc = 'relin_rescale'`（节省 `381` 次 `Relinearize`）。

本轮（R27a）在**零底层 C++ 修改、零二进制重编、零 Slurm 作业新建或取消、零容差放宽**前提下，落地两项模型无关升级并在现有 A800 作业 `5475094 / gpu2` 上完成五臂无代理实测：

1. **特征优先全环布局 `multi_feature`（`MultiTokenLayout(..., feature_major=True)`）**：
   - 将每个密文的 `n = 32,768` 槽按 `slot(t, f_local) = f_local * row_stride + t` 排布，其中 `row_stride = n // stride`（`stride = 256` 时 `row_stride = 128`）。
   - 因为 `stride * row_stride == n` 恒成立，旋转 `k * row_stride` 对任意令牌数 `L <= row_stride` 均精确实现特征轴模 `stride` 循环移位（零跨令牌污染、零 `wrap = B` 拆分）：
     - `Linear768 (Q/K/V)`：`MulCP` 由 `4,599` 减半至 **`2,304`**（`2.00×`），旋转由 `138` 降至 **`90`**，旋转键由 `46` 降至 **`30`**，维持 **`0` Boot**；
     - `O + Res + LN1`：特征轴循环规约加广播仅需 `8` 次旋转（均落入线性层 30 键子集，总旋转键由 `50` 降至 **`30`**），`MulCP` 由 `4,611` 减半至 **`2,322`**（`2,304` 投影 + `1` 均值 + `2` 方差缩放 + `12` 次 `deg=15` `rsqrt` + `3` 块权重），总旋转由 `170` 降至 **`106`**；配合 `Var(r) = E[r^2] - E[r]^2` 与 `(x * plain) * inverse` 关键路径重排，总深度压至 `24 <= 25`，Boot 由 R26b 的 `1` 降至 **`0` Boot**；
     - `Res + LN2`：同上关键路径重排使总深度压至 `22 <= 25`，Boot 由 R26c 的 `1` 降至 **`0` Boot**，`MulCP` 为 **`18`**，旋转由 `32` 降至 **`16`**，旋转键由 `20` 降至 **`8`**；
     - `FFN1024 (768 -> 1024 -> 768)`：单分片以 `6,144` 次线性 `MulCP`（少于 R26b `FFN512`）覆盖 **`1,024` 通道**，仅需 **`3` 个分片**（较 R26b 减半）即覆盖完整 `3,072` 通道，总线性 `MulCP` 减半、总旋转由 `1,380` 降至 **`630`**（`2.19×`）、旋转键由 `46` 降至 **`30`**，单分片 **`4` Boot**（3 分片合计 `12` Boot，与 R26b 持平）；
     - 块常值压缩 `_RepeatConst`：在 `plan.py` 中对块重复向量 `np.repeat(values, repeat)` 做 128 倍逐位无损压缩，将 `FFN1024` 规划录制内存从 `1.57 GiB` 压至 `< 0.20 GiB`。
2. **`CoreAttn` 30 秒 3-Poly 编译器加运行器实测探针**：
   - 将 3-Poly `ckks.addcc` 探针超时由 1 秒提升至 **`30` 秒**；若 `hecate-opt` 通过，进一步使用发布编译与真密文单步核验确认 `relin_rescale` 端到端可执行；若编译器或运行器明确拒收，完整落盘错误日志并确定性回退 `rescale_only`。
3. **布局边界透明声明**：
   - `3 × FFN1024 + Res+LN2`（整段 FFN 子层）全链路原生处于 `multi_feature` 布局，零布局转换；
   - `Q/K/V` 与 `O+Res+LN1` 在 `multi_feature` 下执行，`CoreAttn` 在 `multi_token` 下执行；本轮五臂单层无代理总计代表各子块真实密文在线延迟之和，密文态 `multi_feature <-> multi_token` 重排（`relayout`）留待 R27b 实现整层与 12 层密文链。

---

## 1. 范围与硬边界

### 1.1 允许改动的文件白名单

生产代码（全部保持模型无关，严禁写死模型名、层数、通道数或绝对路径）：

1. `DSL/DSL_agent/scripts/pt_agent/kernels/layout.py`
2. `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
3. `DSL/DSL_agent/scripts/pt_agent/dsl/ops_spec.py`
4. `DSL/DSL_agent/scripts/pt_agent/dsl/interface.py`
5. `DSL/DSL_agent/scripts/pt_agent/dsl/typecheck.py`
6. `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`
7. `DSL/DSL_agent/scripts/pt_agent/lower.py`
8. `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`
9. `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
10. `DSL/DSL_agent/scripts/pt_agent/plan.py`

新增实验与测试文件：

11. `DSL/DSL_agent/scripts/pt_agent/experiments/r27a_bert_base_t128_eval.py`
12. `DSL/DSL_agent/scripts/pt_agent/tests/test_r27a_bert_base_t128.py`

文档更新：

13. `DSL/DSL_agent/docs/pt_agent/STATUS.md`（完成后原地置顶新增 R27a 段落）

### 1.2 严禁事项

- 严禁修改白名单以外的任何生产文件或既有测试文件（全部 **28** 组现役回归 `test_r15b`–`test_r26c` 必须零改动且全部通过）。
- 严禁重编 `hecate-opt`、`poseidon_s2c_plan_runner` 或修改任何 C++ / CUDA / Poseidon / CKKS / Dacapo 代码。
- 严禁新建或取消 Slurm 作业；必须复用现有 A800 作业 `5475094`（节点 `gpu2`）。若该作业已退出或不可用，立即停机并在 `STATUS.md` 记录阻塞，等待用户审批。
- 严禁读取 SST-2 `validation`（确认集/报告集）或 CIFAR `test[0:9000]`；仅使用已授权的 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/samples/{calibration,heldout}.npz`。
- 严禁使用明文仿真替代 CKKS、严禁中间解密再加密、严禁放宽数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）。原逐槽容差与 `formal_security = "NOT_MET"` 必须独立报告。
- 严禁下载安装新包、严禁调用 DeepSeek API、严禁执行 `git commit` / `git push` / 创建 PR。
- Mac 单进程峰值 RSS 上限 **`4.0 GiB`**，所有 Mac 命令单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。

---

## 2. 技术设计规格

### 2.1 特征优先布局 `MultiTokenLayout(..., feature_major=True)`（`kernels/layout.py`）

1. 在 `MultiTokenLayout` 新增默认字段 `feature_major: bool = False`：
   - 新增属性 `row_stride`：`self.n // self.stride if self.feature_major else self.stride`。
   - `tokens_per_ct`、`token_groups`、`feature_chunks`、`tokens_in_group(group)`、`blocks` 保持与现有定义一致。
   - `slot_indices(self, block)`：
     - 当 `not self.feature_major`：保持原式 `np.arange(self.tokens_in_group(group))[:, None] * self.stride + np.arange(width)`。
     - 当 `self.feature_major`：返回形状仍为 `(tokens_in_group(group), width)` 的索引矩阵：
       ```python
       np.arange(width)[None, :] * self.row_stride + np.arange(self.tokens_in_group(group))[:, None]
       ```
     - `_pack_lanes`、`_unpack_lanes`、`pack_sequence`、`unpack_sequence` 与 `_slot_mask` 仅依赖 `slot_indices(block)`，无需额外分支即可直接兼容。
2. 序列化向后兼容：
   - `layout_record(lay)`：若 `isinstance(lay, MultiTokenLayout) and not lay.feature_major`，删除 `record['feature_major']`（与 `MultiScoreLayout.head_step == 1` 一致），保证现有 `multi_token` 的 `layout_record` 输出逐字符不变。
   - `layout_from_record(record)` 自动接受带或不带 `feature_major` 字段的 `multi_token` 记录。
3. 构造辅助函数：
   - `multi_token_layout(n: int, L: int, D: int, *, stride: int | None = None, feature_major: bool = False) -> MultiTokenLayout`：将 `feature_major` 透传至 `MultiTokenLayout(n, L, D, stride, feature_major=feature_major)`。

### 2.2 DSL、类型检查、Lowering 与导出入口

1. `dsl/ops_spec.py`：
   - `_LAYOUT` 的 `choices` 新增 `"multi_feature"`。
   - `gap != 1` 校验放行 `"multi_feature"`（即 `a["layout"] not in ("mux", "multi_token", "multi_feature") and a["gap"] != 1`）。
2. `dsl/interface.py`：
   - `'tokens'` 的 `pack_layouts` 扩展为 `('token', 'multi_token', 'multi_feature')`。
3. `dsl/typecheck.py`：
   - 当 `op.kind == 'matmul' and op.attrs['transpose_b'] is not None` 且 `'multi_feature' in nonplain` 时，发出 `E_LAYOUT_MISMATCH` 诊断并明确说明 `multi_feature` 仅面向线性/激活/归一化路径。
   - 其余算子（`linear`、`add`、`sub`、`mul`、`bias`、`act`、`layernorm`、`rmsnorm`、`unpack`）沿用现有同布局传播规则。
4. `transformer_lower.py`、`lower.py` 与 `export/templates/_package/ops.py`：
   - `transformer_lower.py` 识别 `'multi_feature'` 为序列打包布局；`slice` 遇到 `layout.feature_major` 时抛出 `KernelError`。
   - `lower.py` 与 `export/templates/_package/ops.py` 在 `layout == 'multi_feature'` 且 `len(shape) == 3 and shape[0] == 1` 时调用 `multi_token_layout(slots, *shape[1:], stride=gap if gap > 1 else None, feature_major=True)`。
5. `export/gpu.py`：
   - `_with_multi_token_packs(program, *, feature_major=False)`：
     - 当 `feature_major=False` 时保持既有逻辑完全不变。
     - 当 `feature_major=True` 时：
       - 若程序包含 `op.kind == 'matmul' and op.attrs.get('transpose_b') is not None`，抛出 `ValueError`；
       - 对每个 `op.kind == 'pack' and op.attrs['layout'] == 'token'`：计算 `dense_stride = slots // length`（要求 `slots % length == 0`、`dense_stride >= 2` 且为 2 的幂）；当 `default_stride * length > slots` 且 `width % dense_stride == 0` 时设 `gap = dense_stride`，否则使用 `default_stride` 对应步长并设 `gap = stride if stride > default_stride else 1`，并统一将 `layout` 改写为 `'multi_feature'`。
   - `_gpu_program(..., token_layout='token')` 与 CLI `--token-layout` 接受 `'multi_feature'`，调用 `_with_multi_token_packs(program, feature_major=True)`。

### 2.3 特征优先线性、激活与归一化算子（`kernels/transformer.py`）

当 `not layout.feature_major` 时，所有既有算子代码路径保持逐行等价，零算子计数或调用顺序变动。

1. **`_multi_linear` 的 `feature_major=True` 路径**：
   - `row_stride = layout.row_stride`（即 `layout.n // stride`），输出布局 `output = MultiTokenLayout(b.slots, layout.L, O, stride, feature_major=True)`。
   - `max_block = stride if I > stride // 2 else stride // 2`，`B = min(max_block, 1 << (I - 1).bit_length(), 1 << (O - 1).bit_length())`，`n1 = min(n1 or 1 << (B.bit_length() // 2), B)`。
   - 令 `cyclic = (B == stride)`；`duplicate = (not cyclic) and I <= B and 2 * B <= stride`。
   - 若 `duplicate`，输入预复制 `source = [source[0] + source[0].rotate(-B * row_stride)]`。
   - Baby-step 旋转：`babies = [[value, *(value.rotate(r * row_stride) for r in range(1, n1))] for value in source]`。
   - 对每个 `(out_feature, in_feature, giant, r)`：
     - 当 `cyclic or duplicate`：`wraps = (0,)`，`selected = rows`，`cols = (rows + giant + r) % B`；
     - 否则：`wraps = (0, B)`，`selected = rows[(columns >= wrap) & (columns < wrap + B)]`，`cols = selected + giant + r - wrap`。
     - 掩码槽位写入：`dst_rows = (in_base + selected + giant) % stride if cyclic else (in_base + selected + giant - wrap) % stride`，将 `factors` 写入 `plain[dst_rows[None, :] * row_stride + t_idx]`（`t_idx = np.arange(tokens)[:, None]`）。
     - Giant-step 旋转步长：`step = (in_base - out_base + giant) % stride if cyclic else in_base - out_base + giant - wrap`，旋转量 `step * row_stride`（`step == 0` 时免旋转）。
   - `stream_masks = B == stride and layout.token_groups == 1` 与偏置写入（利用 `output.slot_indices(block)`）沿用现有规则。
2. **`_multi_normalize` 的 `feature_major=True` 路径**：
   - 定义循环规约加广播辅助函数：
     ```python
     def _fm_cyclic_sum(value, stride, row_stride):
         total = value
         step = 1
         while step < stride:
             total = total + total.rotate(step * row_stride)
             step *= 2
         return total
     ```
     在特征行宽为 `stride`、且非活跃特征行清零的前提下，`log2(stride)` 次旋转（`BERT-base` 为 `8` 次，步长 `128, 256, 512, 1024, 2048, 4096, 8192, 16384`）同时完成整行求和与全行广播，零中间掩码乘法。
   - **均值与中心化（`not rms`）**：
     - `b.stage('mean')`：`sum_r = _fm_cyclic_sum(accumulate(chunk), layout.stride, row_stride)`，`mean = sum_r * (1.0 / layout.D)`；
     - `b.stage('center')`：`centered = [x - mean for x in chunk]`；仅当 `layout.D % layout.stride != 0` 时对末块乘 `b.const(masks[-1])` 清零尾部非活跃特征行。
   - **深度最优方差与 `rsqrt`**：
     - `b.stage('variance')`：直接对原输入 `chunk`（非活跃特征行已为零）求二阶矩 `sum_r2 = _fm_cyclic_sum(accumulate(x * x for x in chunk), layout.stride, row_stride)`，使 `x * x` 与 `mean` 并行执行，关键路径再省 2 个 RNS 层级；
     - `fuse_affine = can_fuse and _sparse_encode_safe(2.0 / ((hi - lo) * layout.D), tokens * layout.stride, b.slots)`；
     - 当 `fuse_affine`：
       - `scale = 2.0 / ((hi - lo) * layout.D)`；
       - 若 `rms`：`variance = sum_r2 * scale`；否则 `variance = sum_r2 * scale - mean * (sum_r * scale)`（数学恒等于 `2 * Var(r) / (hi - lo)`，实测真实 BERT-base L0/L1 `max(E[r^2]/Var) <= 1.026`，零精度退化）；
       - 若 `tokens == row_stride`：`safe = variance + act_off`；否则对非活跃令牌列填充 `pad_u`；
       - `b.stage('rsqrt')`：`inverse = _eval_unit_poly(b, safe, a)`。
     - 否则：
       - 若 `rms`：`variance = sum_r2 * (1.0 / layout.D)`；否则 `variance = sum_r2 * (1.0 / layout.D) - mean * mean`；
       - 若 `tokens == row_stride`：`safe = variance + eps`；否则对非活跃令牌列填充 `_safe_domain_pad(a['domain'])`；
       - 若 `observe is not None`：`observe(safe, FlatLayout(b.slots, b.slots), a)`；
       - `b.stage('rsqrt')`：`inverse = apply(b, safe, a, exact=exact)`。
   - **关键路径深度重排（`b.stage('scale')`）**：
     - 对每块 `(x, active)` 构造 `plain`（活跃槽填 `weight[feature:feature + stride]` 或 `1.0`），按 **`(x * b.const(plain)) * inverse`** 计算再加偏置 `b.const(offset)`；
     - 叠加上述方差并行化后，关键路径共缩短 4 个 RNS 层级：`O+Res+LN1`（`deg=15`）总深度为 `24 <= 25`（**`0` Boot**），`Res+LN2`（`deg=15`）总深度为 `22 <= 25`（**`0` Boot**）。
3. **`activation` 全活跃免冗余掩码**：
   - 当 `isinstance(layout, MultiTokenLayout) and layout.feature_major and np.all(active == 1.0)` 时，跳过 `* b.const(active)`，避免冗余明密乘与编码；其余情况完全不变。
4. **未支持算子显式拒收**：
   - `_multi_matmul`、`shuffle` 与 `select` 遇到 `feature_major=True` 的 `MultiTokenLayout` 时立即抛出 `KernelError`。

### 2.4 块重复常量压缩 `_RepeatConst`（`plan.py`）

在 `feature_major`（`L=128, stride=256, n=32768`）下，每条线性对角掩码形如 `np.repeat(values, 128)`，按原 `_PeriodicConst` 无法压缩，单次 `FFN1024` 录制会占用 `1.50 GiB` 明文常驻内存。本轮在 `plan.py` 新增与 `_PeriodicConst` 对称的 `_RepeatConst`：

1. 定义 `@dataclass(frozen=True) class _RepeatConst`：字段 `values: np.ndarray`（一维只读 `float64`）、`repeat: int`（`>= 2` 的 2 的幂），支持 `__neg__` 与 `__array_ufunc__`。
2. `_compact_constant(data, slots)`：
   - 保留既有 `float`（均一标量）与 `_PeriodicConst` 检测顺序与行为完全不变（确保 R26a T6 零回归）；
   - 若前两者未命中且 `array.shape == (slots,)`：先做 `O(1)` 预检 `array[0] == array[1]`，随后折叠查找最大 2 的幂 `repeat` 使得 `array == np.repeat(values, repeat)`（含零符号位一致检查，保证逐位无损），命中后返回 `_RepeatConst(values, repeat)`（其中 `values` 为只读副本）。
3. `_FastRecord.const`、`_apply_const_op` 与 `_constant_period` 完整支持 `_RepeatConst`：
   - `_apply_const_op` 对 `(_RepeatConst, ndarray)` 直接通过 `other.reshape(*other.shape[:-1], -1, repeat)` 与 `constant.values[..., None]` 广播运算，避免展开 32,768 长度临时向量；若两操作数均为压缩常量或混合 `_PeriodicConst` / `_RepeatConst`，按最小展开等价求值；
   - `_constant_period(data, slots)` 对 `_RepeatConst` 返回 `_constant_period(data.values, data.values.size)`（数学上严格等于完整向量的最小周期）。

---

## 3. 实验矩阵与执行流程（`r27a_bert_base_t128_eval.py`）

脚本提供 3 个子命令：`mac`、`a800`、`verify_a800`，必须遵循**惰性导入**（顶层不得导入 `torch`、`transformers`、`pt_agent.export.gpu` 或 `pt_agent.transformer_tensor`）。所有外部产物写入独立输出根目录（默认 `/tmp/poseidon-r14m2a2-retest.rf1hEqik/r27a` 或 CLI `--output`），并在完成或阻塞后追加记录到 `$PT_RESULTS/registry.jsonl`。

### 3.1 五臂模型实例与真实权重来源

全部权重与输入严格源自 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/{hf,samples/{calibration,heldout}.npz}`，使用固定 4 条代表样本（`REP4`，与 R26a–R26c 相同选取口径，严禁触碰确认集与报告集）：

| Arm | 布局与模式 | 模板实例（发布编译） | 零重编复绑实例 | 预期 Boot / 例 | 预期旋转键 | 每例样本数 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| `core_attn` | `multi_token` + `s2c_lazy_mulcc`（30 s 探针决选） | `layer_0` | `layer_1` | 19 | 89 | 4 |
| `linear768` | `multi_feature` (`stride=256`, `off`) | `l0_q` | `l0_k`, `l0_v` | **0** | **30** | 4 |
| `o_res_ln1` | `multi_feature` (`stride=256`, `off`) | `layer_0` | `layer_1` | **0** | **30** | 4 |
| `ffn1024` | `multi_feature` (`stride=256`, `off`) | `l0_s0` (`[0:1024]`) | `l0_s1` (`[1024:2048]`), `l1_s0` (`[0:1024]`) | **4** | **30** | 4 |
| `res_ln2` | `multi_feature` (`stride=256`, `off`) | `layer_0` | `layer_1` | **0** | **8** | 4 |

合计：**5 次发布编译、7 次零重编模板复绑、48 次真密文解码、200 次原生 GPU Boot 逐站核验**。
每个实例的 `bundle_id` 必须全局唯一（如 `f'r27a-{arm}-{name}'`），杜绝跨实例重名。

### 3.2 Mac 阶段（`mac` 子命令，放行门卫）

按顺序在独立子进程中执行并记录每步峰值 RSS（单进程上限 `≤ 4.0 GiB`）：

1. **真实权重校准与 256 条留出明文质量核验**：
   - `core_attn`（L0/L1，`inv=11, step=15, fin=30`，复用 R26c 参数化与 256 条留出质量口径）；
   - `ffn1024`（`l0_s0`, `l0_s1`, `l1_s0`，`GELU deg=63`）：在 256 条授权留出样本上验证零域外越界、全令牌与有效令牌相对精确 L2 中位 `≤ 1e-3`、最大 `≤ 2e-3`；
   - `o_res_ln1`（L0/L1，`rsqrt deg=15`）、`res_ln2`（L0/L1，`rsqrt deg=15`）与 `linear768`（`l0_q/k/v`）：在 256 条授权留出样本上验证零域外越界，相对精确 L2 满足既有 `≤ 1e-4` 要求。
2. **五臂布局算子计数对照（`multi_token` vs `multi_feature`）**：
   - 落盘 `layout-counts.json`，核对：
     - `linear768`：`mul_cp == 2304`、`rot == 90`、`rot_keys == 30`；
     - `o_res_ln1`（`deg=15` `rsqrt`，仿射融合）：`mul_cp == 2322`、`rot == 106`、`rot_keys == 30`；
     - `ffn1024`（`deg=63` `gelu`，全活跃免冗余掩码）：`mul_cp == 6372`、`rot == 210`、`rot_keys == 30`；
     - `res_ln2`（`deg=15` `rsqrt`，仿射融合）：`mul_cp == 18`、`rot == 16`、`rot_keys == 8`。
3. **五臂重打包（`repack`）、模板捕获、28-bit 稀疏编码审计与 48 份理想回放**：
   - `core_attn` 预生成 `relin_rescale` 与 `rescale_only` 两份 trace 与模板包（供 A800 30 s 探针现场二选一，与 R26c 一致）；
   - 四条 `multi_feature` 臂使用 `token_layout='multi_feature'` 完成重打包、`trace_model.py --rotation-policy direct`、`capture_package_template` 与 `build_rebind_package`；
   - 核验预期 Boot 计数：`core_attn == 19`、`linear768 == 0`、`o_res_ln1 == 0`、`ffn1024 == 4`、`res_ln2 == 0`；
   - 核验全部跨实例 `structure_signature` 一致；
   - 28-bit 稀疏编码审计：最大相对 L2 `≤ 1e-3`；
   - 48 份夹具理想回放：全部通过数学容差（`1e-12 + 1e-12|ref|`），且有 Boot 的两臂（`core_attn`, `ffn1024`）所有 Boot 输入峰值 `≤ 0.85`、`over90 == 0`。
4. **Mac 放行判定**：以上全部通过且最高单进程 RSS `≤ 4.0 GiB` 时，写入 `mac-summary.json`（`status = "R27A_MAC_PASS"`）并放行 A800；否则写入 `R27A_MAC_BLOCKED` 并停机。

### 3.3 A800 阶段（`a800` 子命令，复用作业 `5475094 / gpu2`）

1. **前置检查**：确认锁定 `hecate-opt`（`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`）、锁定运行器（`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner`）及作业 `5475094` 状态；严禁新建/取消作业或重编二进制。
2. **30 秒 3-Poly 编译器加运行器探针（`hecate-3poly-probe/`）**：
   - **步骤 A（MLIR 验证探针）**：运行 `hecate-opt 3poly-add.mlir -o verified.mlir`，超时 **`30` 秒**，完整保存 `compiler.log`、`exit_code`、`timed_out`、`wall_s`；
   - **步骤 B（实机发布编译与单样本运行确认）**：若步骤 A 返回 `0`，立即用 `core_attn/relin_rescale/packages/layer_0` 执行发布编译与 RuntimePlan 审计（若成功再执行 `layer_0` 首条样本密文推理并核对解码成功）；若步骤 A 非 0、或步骤 B 编译/审计/运行任一步失败，完整落盘失败日志并在 `result.json` 中标记 `mode = 'rescale_only'`、`fallback_reason` 后自动切换 `core_attn/rescale_only` 执行正式评测（若步骤 B 成功，直接复用该编译与审计产物作为 `core_attn/layer_0`，零重复编译！）。
3. **五臂编译、零重编复绑与 48 次真密文推理**：
   - 每臂仅对模板实例执行 1 次发布编译加 RuntimePlan 审计（`hecate_opt_invocations == 1`），其余实例全部经 `rebind_compiled_template(..., audit=True)` 完成（`hecate_opt_invocations == 0`），且单次 `data.bin <= 8 GiB`；
   - 每个实例执行 `REP4` 共 4 条样本共享初始化推理，采集独立在线时间、共享初始化时间、峰值活分配显存、`rel_imag`、相对精确与相对近似 L2、以及原逐槽 CKKS 容差通过数。
4. **回传与 Mac 独立复核（`verify_a800` 子命令）**：
   - 回传五臂全部运行计划、审计、解码密文输出、探针日志与汇总（排除 `*.bundle/data.bin`）；
   - Mac 端执行 `verify_a800` 逐站核验全部 48 次解码、200 次原生 Boot、7 次零重编模板复绑、探针选择一致性，以及 `_compare_verdict` 浮点容差（`1e-12`）与离散判定完全一致。

---

## 4. 验收标准与阶段判定

### 4.1 A800 各臂阶段指标

| 臂 | Boot / 例 | 在线中位上限 | 峰值活分配上限 | 相对近似 L2 上限 | 虚部相对峰值上限 | 复绑提速下限 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `core_attn` (`relin_rescale`) | 19 | `≤ 5.45 s` | `≤ 45.0 GiB` | `≤ 1.5e-2` | `≤ 1.0e-3` | `≥ 2.0×` |
| `core_attn` (`rescale_only`) | 19 | `≤ 5.80 s` | `≤ 45.0 GiB` | `≤ 1.5e-2` | `≤ 1.0e-3` | `≥ 2.0×` |
| `linear768` (`Q/K/V`) | 0 | `≤ 0.40 s` | `≤ 25.0 GiB` | `≤ 1.0e-5` | `≤ 1.0e-4` | `≥ 3.0×` |
| `o_res_ln1` | 0 | `≤ 0.48 s` | `≤ 32.0 GiB` | `≤ 5.0e-3` | `≤ 5.0e-4` | `≥ 2.5×` |
| `ffn1024` (单分片) | 4 | `≤ 1.15 s` | `≤ 58.0 GiB` | `≤ 5.0e-3` | `≤ 5.0e-4` | `≥ 3.0×` |
| `res_ln2` | 0 | `≤ 0.35 s` | `≤ 22.0 GiB` | `≤ 5.0e-3` | `≤ 5.0e-4` | `≥ 2.0×` |

### 4.2 完整单层无代理实测总计（100% R27a 同卡同次直接实测，零代理项）

计算公式（全部取 Layer 0 各组件在线实测中位数之和）：

$$
T_{\text{layer, R27a}} = T_{Q} + T_{K} + T_{V} + T_{\text{CoreAttn, L0}} + T_{\text{O+Res+LN1, L0}} + 3 \times \mathrm{median}(T_{\text{FFN1024, L0 s0}}, T_{\text{FFN1024, L0 s1}}) + T_{\text{Res+LN2, L0}}
$$

- **单层总在线目标**：`≤ 10.50 s`（预期 `~9.0–9.6 s`，相对 R26a `24.203 s` 提速 `≥ 2.30×`，相对 R26c 纯组件 `12.457 s` 显著下降）；
- **单层总 Boot 数**：**`31` Boot**（`0 + 19 + 0 + 12 + 0`，较 R26b `49` 降 `18` 次，较 R26c `39` 降 `8` 次）；
- **FFN 子层实测对比**：`3 × FFN1024` 合计 `≤ 3.45 s`（较 R26b 同卡 `6 × FFN512 = 4.825 s` 提速 `≥ 1.40×`）；
- **独立安全与容差字段**：
  - `linear768` 独立报告原逐槽容差通过数（预期 `12/12`）；
  - 五臂合计独立报告 `original_tolerance_passed_count`（`x/48`）与 `formal_security = "NOT_MET"`；
- **阶段判定**：
  - 全部编译、复绑、审计、48 次解码、200 次原生 Boot、上述所有臂级与整层指标全过 → **`R27A_A800_COMPLETE`**；
  - 全部编译、复绑、审计、48 次解码与 200 次原生 Boot 完整完成，仅部分延迟/显存/精度阶段指标未达标 → **`R27A_A800_COMPLETE_PARTIAL`**；
  - 任意硬门卫失败（编译/复绑越界、Boot 失配、解码失败等）→ **`R27A_A800_FAILED`**。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r27a_bert_base_t128.py`（T1–T6）

1. **T1（`MultiTokenLayout(..., feature_major=True)` 打包/解包、序列化向后兼容与 DSL 类型检查）**：
   - 验证可整除与非整除 `(n, L, D, stride)` 下的 `pack_sequence` / `unpack_sequence` 精确往返（零误差）及非活跃槽全零校验；
   - 验证 `layout_record` 对 `feature_major=False` 保持省略该键、对 `feature_major=True` 正确往返；
   - 验证 `multi_feature` 通过 `parse` + `typecheck`（`linear`, `add`, `act`, `layernorm`, `rmsnorm`）且在注意力 `matmul(transpose_b=True)` 处发出 `E_LAYOUT_MISMATCH`。
2. **T2（`feature_major` 线性、LayerNorm 与 RMSNorm 精确数值等价及关键算子计数）**：
   - 在可整除与非整除几何（含 `D < stride`、`L < row_stride` 与多令牌组）上验证 `MockBackend` 相对 NumPy 精确参考的最大绝对差 `≤ 1e-12`；
   - 在 `BERT-base (n=32768, L=128, stride=256)` 上（采用非单位系数的 `deg=15` `remez rsqrt` 与 `deg=63` `cheb gelu`）验证 `CountBackend` 计数：`Linear768` `mul_cp == 2304, rot == 90, rot_keys == 30`；`O+Res+LN1` `mul_cp == 2322, rot == 106, rot_keys == 30`；`Res+LN2` `mul_cp == 18, rot == 16, rot_keys == 8`；`FFN1024` `mul_cp == 6372, rot == 210, rot_keys == 30`。
3. **T3（`_RepeatConst` 逐位无损压缩、`plan.py` 运算等价与周期一致性）**：
   - 验证 `_compact_constant` 对 `np.repeat(values, 128)` 返回 `_RepeatConst`、存储缩小 `≥ 64×`，且不改变既有 `_PeriodicConst` 命中路径；
   - 验证 `_apply_const_op`（`add`/`sub`/`mul` 覆盖 `(_RepeatConst, ndarray)`、`(ndarray, _RepeatConst)`、`(_RepeatConst, _RepeatConst)` 及混合 `_PeriodicConst`）与展开数组计算逐位一致，`_constant_period` 与完整向量一致；
   - 验证含 `multi_feature` 线性层的规划录制与理想回放最大误差 `0.0`。
4. **T4（`multi_feature` 导包、`O+Res+LN1` 与 `Res+LN2` 0-Boot 与模板复绑端到端）**：
   - 在轻量 `multi_feature` `Linear`（0 Boot）、`Res+LN2`（`deg=15`，0 Boot）与 `O+Res+LN1`（`deg=15`，0 Boot）程序上跑通 `repack(..., token_layout='multi_feature')` → `trace_model.py --rotation-policy direct` → `capture_package_template` → `build_rebind_package` → `rebind_compiled_template(..., audit=True)`，验证 Boot 计数、结构签名一致且理想回放误差 `≤ 1e-12`。
5. **T5（`stage_verdict` 与 `_compare_verdict` 五臂判定、0-Boot 臂与安全独立字段）**：
   - 验证合成五臂证据下 `R27A_A800_COMPLETE`、`R27A_A800_COMPLETE_PARTIAL`（分别覆盖 `relin_rescale` 与 `rescale_only` 模式）、`T_layer <= 10.50 s` 判定、复绑 `hecate_opt_invocations != 0` 与重复 `bundle_id` 拒收、三支 0-Boot 臂（`linear768`, `o_res_ln1`, `res_ln2`）合法通过、以及 `original_tolerance_passed_count` 与 `formal_security == 'NOT_MET'` 独立保留。
6. **T6（惰性导入、30 秒 3-Poly 探针二阶段回退逻辑与 CLI 参数校验）**：
   - 干净子进程导入 `r27a_bert_base_t128_eval` 不触发 `torch`、`transformers`、`pt_agent.export.gpu` 与 `pt_agent.transformer_tensor`；
   - 验证 3-Poly 探针超时设置为 `30` 秒，MLIR 探针通过且编译/运行探针通过时选中 `relin_rescale`，任一步失败时确定性回退 `rescale_only` 并记录原因；
   - 验证 `mac`、`a800`、`verify_a800` 缺必填参数时退出码为 `2`。

### 5.2 必跑测试命令

使用持久 Python 3.12 环境单线程执行本轮 T1–T6 及全部 **28** 组现役既有回归（R15b–R26c）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  discover -s pt_agent/tests -p 'test_r27a_*.py' -v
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
  pt_agent/tests/test_r26b_bert_base_t128.py \
  pt_agent/tests/test_r26c_bert_base_t128.py -v
```

要求：T1–T6 全部通过；28 组现役回归零失败、零报错、零意外跳过（仅缺历史扫描文件的 R19d T4 与 R19e T6 按 `@require` 预期跳过）；`git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R27a 段落置顶），并在对话回复中简明汇报：

1. 阶段判定（`R27A_A800_COMPLETE`、`R27A_A800_COMPLETE_PARTIAL`、`R27A_MAC_PASS` 或阻塞状态），给出 30 秒 3-Poly 探针实测结果与启用模式、五臂 A800 在线/显存/Boot/重绑定对比表、R26a → R26b → R26c → R27a 单层无代理演进表及与历史基线对照（注明 `multi_feature` 与 `CoreAttn` 布局边界）；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）与未完成项；
4. 独立报告原逐槽 CKKS 容差通过数（`x/48`，含 `linear768` 项）与 `formal_security = "NOT_MET"`。

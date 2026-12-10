# R26a：BERT-base（T=128）密排多头注意力布局、宽域 12 层精度验证与 A800 实测横向对比

日期：2026-12-09  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R25b 已在真实预训练 **BERT-base（`T=128`, 12 层, `H=768`, 12 头×64, `FFN=3072`）** 上收口了增量代价引擎与单遍校准，并暴露了两项阻塞 `T=128` 整网密文部署与横向对比的核心问题：
1. **多令牌组注意力算子膨胀**：在默认 `MultiTokenLayout(32768, 128, 768)`（`stride=2048`）下，每条密文仅利用 `768 / 2048 = 37.5%` 槽位，`token_groups = 8` 导致 `L0` 注意力图膨胀至 `311,316` 节点、`13,536` 次密密乘、`101,017` 次旋转与 `1,718` 把旋转密钥，超出本机 4 GiB 规划上限与合理 GPU 运行预算。
2. **深层巨幅 FFN 激活与大跨度方差**：真实 `BERT-base` 在 `L2–L5`、`L9–L10` 的 FFN GELU 输入达到 `[-61.4, +137.0]`，`LN2` 方差在 `L9–L10` 达到 `[0.616, 1791.6]`（跨度 `2,900×`），单段 63 阶 Chebyshev GELU 与 15 阶 `rsqrt` 导致深层串联发散。

本轮在 **4 个模型中立生产文件** 中引入密排单组多头注意力布局（`stride=256`、`100.0%` 槽位利用率、`3` 条隐状态密文、`6` 条分值密文）、满块线性投影（`B=stride`）与校准指令带精确周期瓦片压缩（`_PeriodicConst`），同时在授权 SST-2 留出集上完成 **全 12 层串联精度验证**，并在 **3 个覆盖完整单层 `BERT-base (T=128)` 的模块化组件臂（`CoreAttn` 25 Boot、`O+Res+LN1` 1 Boot、`FFN256` 1 Boot，每臂编码数均 `≤ 4,700`、零分片越限）** 上开展同层与跨层零重编模板复用与 A800 真密文实测，直接与 `origin/benchmark:bench/dsl/bert/` 与 Cerium 形成横向对比。

---

## 1. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 生产代码（仅 4 个模型中立文件，严禁在生产代码中硬编码 `bert` / `qwen` / `resnet` 或模型专属维度）：
     - `DSL/DSL_agent/scripts/pt_agent/kernels/layout.py`
     - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
     - `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
     - `DSL/DSL_agent/scripts/pt_agent/plan.py`（2026-12-09 修订追加：仅引入 §2.4 精确周期常量瓦片压缩，不改动任何规划算法、放置策略或验证语义）
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r26a_bert_base_t128_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r26a_bert_base_t128.py`
   - 文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：上述 4 个文件以外的全部现有 `pt_agent` 生产模块（含 `export/package.py`、`export/transformer_package.py`、`incremental_cost.py`、`calibration_fast.py`）、全部 25 组既有现役测试文件（R15b–R25b）、全部既往实验脚本、`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络或 SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离**：
   - 严格沿用本机持久资产目录 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/` 中的授权划分（来自 `nyu-mll/glue:sst2` `train` 集，`split_manifest.json` 锁定）：仅读取 `samples/calibration.npz`（`train[0:256]`，256 条）与 `samples/heldout.npz`（`train[256:512]`，256 条）。
   - SST-2 `validation` 集（`confirm` / `report`）零读取：`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - **独立块输入口径**：A800 阶段的 `L0` 与 `L1` 各臂在精确前序层输出张量上独立评测，严禁将上游解密密文再加密拼接跨层链路。
5. **独立口径与惰性导入**：
   - 数学容差 `1e-12 + 1e-12*|ref|`、原逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 保持原样并独立报告，绝不放宽。
   - `r26a_bert_base_t128_eval.py` 顶层仅导入标准库、`numpy` 与轻量共用工具；Mac 专属校准、打包与 PyTorch/Transformers 依赖全部惰性导入在 Mac 分支函数内，确保 Linux A800 节点零报错启动 `a800` 子命令。
6. **Mac 资源与执行守卫**：
   - 固定使用持久环境 `/Users/lhohy/.venvs/pt_agent/bin/python`（Python 3.12.14），强制单线程环境变量 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`。
   - Mac 阶段每个独立组件在独立子进程中运行，单进程峰值 RSS 严禁超过 **4.0 GiB**；单并发执行。

---

## 2. 生产代码规格（模型中立，向后完全兼容）

### 2.1 `kernels/layout.py`：支持多头分块的 `MultiScoreLayout`

对 `MultiScoreLayout` 做最小向后兼容扩展，使单条密文可容纳 `heads_per_ct = min(H, stride // head_stride)` 个头、跨 `head_chunks = ceil(H / heads_per_ct)` 条密文覆盖全部 `H` 个头：

1. **新增可选字段**：在 `MultiScoreLayout` 末尾添加默认字段 `head_step: int = 1`。
2. **新增只读属性与方法**：
   - `heads_per_ct -> int`：`min(self.H, self.stride // self.head_stride)`。
   - `head_chunks -> int`：`(self.H + self.heads_per_ct - 1) // self.heads_per_ct`。
   - `head_indices(self, h_chunk: int) -> np.ndarray`：
     - 当 `self.head_step == 1` 时，返回 `np.arange(h_chunk * self.heads_per_ct, min(self.H, (h_chunk + 1) * self.heads_per_ct))`；
     - 当 `self.head_step > 1` 时，记 `group_size = self.heads_per_ct * self.head_step`，`f_chunk, sub = divmod(h_chunk, self.head_step)`，返回 `f_chunk * group_size + sub + np.arange(self.heads_per_ct) * self.head_step`（例如 `H=12, heads_per_ct=2, head_step=2` 给出 6 块 `[0,2], [1,3], [4,6], [5,7], [8,10], [9,11]`，双射覆盖 `0..11`）。
3. **构造校验（`__post_init__`）**：
   - 将原 `self.H * self.head_stride > self.stride` 放宽为：`self.head_stride > self.stride or self.stride % self.head_stride != 0`；
   - 新增校验：`self.head_step < 1` 或（`self.head_step > 1` 且 `self.H % (self.heads_per_ct * self.head_step) != 0`）时抛出 `KernelError`。
4. **块列表与槽位编解码**：
   - `blocks` 改为 `_lane_blocks(self, self.head_chunks)`；
   - `slot_indices(self, block)`：先 `group, h_chunk = divmod(block, self.head_chunks)`，`q = np.arange(self.tokens_in_group(group))[:, None, None]`，`h = np.arange(len(self.head_indices(h_chunk)))[None, :, None]`，其余对角公式保持不变；
   - `_pack_lanes` 与 `_unpack_lanes` 的 `MultiScoreLayout` 分支按 `group, h_chunk = divmod(block, layout.head_chunks)`、`start = group * layout.tokens_per_ct` 与 `h_idx = layout.head_indices(h_chunk)` 读写 `value[h_idx, start:start + slots.shape[0], :]` 与 `result[..., h_idx, start:start + slots.shape[0], :]`。
5. **序列化兼容性**：
   - `layout_record(lay)`：当 `isinstance(lay, MultiScoreLayout)` 且 `lay.head_step == 1` 时，从返回字典中省略 `'head_step'` 字段（保证所有既有记录与旧测试完全一致）；当 `head_step > 1` 时保留 `'head_step'`。
   - `layout_from_record(record)` 自动接受含或不含 `'head_step'` 的字典。

### 2.2 `kernels/transformer.py`：满块线性投影、密排分块 `QK/AV` 与多头分块 `Softmax`

所有新增辅助函数仅使用独立导包白名单内模块（`math`, `numpy`, `.layout`, `.slots`），确保 `export/transformer_package.py` 经 `inspect.getsource` 导出到独立 GPU 包时零依赖错误。

1. **`_multi_linear` 满块分块（`B = stride`）**：
   - 将原 `B = min(stride // 2, 1 << (I - 1).bit_length(), 1 << (O - 1).bit_length())` 改为：
     ```python
     max_block = stride if I > stride // 2 else stride // 2
     B = min(max_block, 1 << (I - 1).bit_length(), 1 << (O - 1).bit_length())
     ```
   - 将原 `duplicate = I <= B` 改为 `duplicate = I <= B and 2 * B <= stride`（当 `I <= stride // 2` 时 `B` 与 `duplicate` 均与旧实现完全一致；当 `I > stride // 2` 且 `O > stride // 2` 时启用 `B = stride`，将 `768→768 / 768→3072 / 3072→768` 的 `add` 与 `mul_cp` 减半、`rot` 减少 25%）。
2. **2 步旋转表辅助函数 `_rot_table(ct, count, step, radix=8)`**：
   - 将 `d ∈ [0, count)` 分解为 `d = g * radix + r`（`g ∈ [0, ceil(count / radix))`，`r ∈ [0, radix)`）；
   - 先算 `giants = [ct if g == 0 else ct.rotate(g * radix * step) for g in range(n_g)]`，再算每个 `base.rotate(r * step)`；
   - 保持总旋转数等于 `count - 1`、最大串行旋转深为 2，且每张表最多引入 `ceil(count / radix) + radix - 2` 把旋转密钥（`count=128, radix=8` 仅 22 把）。
3. **`_multi_matmul` 分块多头路径 `_multi_matmul_chunked`**：
   - 仅当 `heads * dh > rl.stride` 时触发（原路径直接抛出 `KernelError`，与全部既有测试零重叠）。
   - 模型中立前置校验（不满足即抛 `KernelError`）：
     - `rl.token_groups == 1` 且 `rl.L * rl.stride == b.slots`（满环单令牌组）；
     - `heads == kv_heads`、`dh` 为 2 的幂且 `rl.stride % dh == 0`、`heads % (rl.stride // dh) == 0`；
     - `head_stride = max(dh, 1 << (rl.L - 1).bit_length())` 且 `rl.stride % head_stride == 0`；
     - `keep in ('all', 'causal')`。
   - 记 `heads_per_chunk = rl.stride // dh`、`heads_per_score = rl.stride // head_stride`、`ratio = head_stride // dh`（即 `head_step = ratio`）、`chunks = rl.feature_chunks`、`radix = min(8, rl.L)`、`n_g = (rl.L + radix - 1) // radix`。
   - **`transpose_b=True`（`QK^T`）**：
     - 输出布局 `score = MultiScoreLayout(b.slots, ll.L, heads, rl.L, ll.stride, head_stride, head_step=ratio)`，共 `chunks * ratio` 条分值密文；
     - 预先按 `_score_keys(score, 0, 0, d, keep)` 构造有效查询位置集合 `active[d]`；若 `scale == 0.0` 则每条输出密文返回 `left[0] * b.const(np.zeros(b.slots))`；
     - 对每个特征块 `c ∈ range(chunks)`：
       - 计算 `k_rots = _rot_table(right[c], rl.L, rl.stride, radix=radix)`；
       - 对每个巨步 `g ∈ range(n_g)` 与小步 `r ∈ range(radix)`（`d = g * radix + r < rl.L` 且 `active[d].size > 0`）：
         - `prod = left[c] * k_rots[d]`，`red = _lanes(b, prod, dh, 1)`，`red_r = red if r == 0 else red.rotate(-r)`（在全部 `ratio` 个交错头子块间共享 1 次 `-r` 旋转）；
         - 对每个 `sub ∈ range(ratio)`，构造掩码（在 `active[d][:, None] * stride + sub * dh + np.arange(heads_per_score) * head_stride + r` 处填 `coefficient = scale if scale is not None else 1.0`，用 `vector(...)` 缓存），累加 `acc[sub] += red_r * b.const(mask)`；
       - 对每个 `sub`，将非空 `acc[sub]` 旋转 `step = sub * dh - g * radix`（`step != 0` 时调用 `.rotate(step)`）后跨 `g` 累加得到分值密文 `score_ct[c * ratio + sub]`。
   - **`transpose_b=False`（`AV`）**：
     - 校验 `ll.head_step == ratio`、`ll.H == heads`、`len(left) == chunks * ratio`；输出布局 `MultiTokenLayout(b.slots, rl.L, heads * dh, rl.stride)`；
     - 对每个特征块 `c ∈ range(chunks)`：
       - 计算 `v_rots = _rot_table(right[c], rl.L, rl.stride, radix=radix)`；
       - 对每个 `sub ∈ range(ratio)`，先做 1 次预对齐 `s_aligned = left[c * ratio + sub] if sub == 0 else left[c * ratio + sub].rotate(-sub * dh)`，再建表 `s_rots[sub] = _rot_table(s_aligned, rl.L, 1, radix=radix)`；
       - 对每个 `d ∈ range(rl.L)`（`active[d].size > 0`）：
         - 将全部 `ratio` 个 `sub` 按掩码（位置 `active[d][:, None] * stride + sub * dh + np.arange(heads_per_score) * head_stride` 填 `1.0`）相乘并求和得到合并概率 `p_all`；
         - 仅执行 1 次 `_lanes(b, p_all, dh, -1)` 同步广播全部 `heads_per_chunk` 个头，再乘 `v_rots[d]` 并累加得到 `out[c]`。
4. **`_multi_attention_mask` 与 `_multi_softmax` 多头分块支持**：
   - `_multi_attention_mask` 中将 `range(layout.H)` 改为 `range(layout.heads_per_ct)`（当 `head_chunks == 1` 时 `heads_per_ct == H`，完全等价）。
   - `_multi_softmax` 与 `_multi_softmax_sqrt`：
     - 外层按 `for group in range(layout.token_groups):` 遍历，每个 `group` 仅调用 **1 次** `key = _multi_attention_mask(b, layout, group, mask, mask_layout)` 供全部 `layout.head_chunks` 条分值密文共享；
     - 内层按 `for h_chunk in range(layout.head_chunks):` 取 `value = xs[group * layout.head_chunks + h_chunk]`、`n_heads = len(layout.head_indices(h_chunk))`，将原 `np.arange(layout.H)` 替换为 `np.arange(n_heads)`。当 `head_chunks == 1` 时行为与旧实现逐位一致。

### 2.3 `export/gpu.py`：`_with_multi_token_packs` 密排单组自动选择

在 `_with_multi_token_packs(program)` 中，对 `op.kind == 'pack' and op.attrs['layout'] == 'token'`：
1. 收集程序中全部 `matmul(transpose_b=True)` 算子列表 `qk_ops` 与 `max_heads`。
2. 计算 `default_stride = min(slots, 2 << (width - 1).bit_length())`。
3. 仅当 `default_stride * length > slots`（默认步长下需拆分多令牌组）时，检查以下模型中立密排单组条件：
   - `slots % length == 0`，记 `dense_stride = slots // length`；
   - `dense_stride >= 2`、`dense_stride & (dense_stride - 1) == 0` 且 `width % dense_stride == 0`；
   - 若 `qk_ops` 非空，每个 `qop` 均满足：`qop.attrs['heads'] == qop.attrs['kv_heads']`、`width % qop.attrs['heads'] == 0`、`dh = width // qop.attrs['heads']` 为 2 的幂且 `dense_stride % dh == 0`、`qop.attrs['heads'] % (dense_stride // dh) == 0`、`head_stride = max(dh, 1 << (length - 1).bit_length())` 满足 `dense_stride % head_stride == 0`；
   - 若上述全部满足，设 `gap = dense_stride`；否则完全沿用既有 `while max_heads and stride < slots:` 逻辑（确保 Qwen2-0.5B、BERT-tiny、A1-Qwen2 与全部既有测试的 `gap` 保持 100% 不变）。

### 2.4 `plan.py`：精确周期常量瓦片压缩（`_PeriodicConst`）

为解决多令牌密排线性掩码在校准指令带中全槽展开导致的内存膨胀（例如 `18,396` 条 `128`-周期 `256`-槽掩码全槽展开占用 `4.49 GiB`，压缩后仅 `35 MiB`），在 `plan.py` 新增模型中立、逐位无损的精确周期常量表示：

1. **不可变周期常量类型 `_PeriodicConst`**：
   ```python
   @dataclass(frozen=True)
   class _PeriodicConst:
       tile: np.ndarray  # 只读一维 float64，长度 tile_len 整除 slots
       period: int       # slots // tile_len >= 2

       def __neg__(self):
           neg = -self.tile
           neg.flags.writeable = False
           return _PeriodicConst(neg, self.period)
   ```
2. **压缩函数 `_compact_constant(data, slots)`**：
   - 若 `data` 已为 `float` 或 `_PeriodicConst`，直接返回；
   - 转 `arr = np.asarray(data, dtype=np.float64)`，沿用既有均匀标量判定（含 `-0.0` 符号位守卫），若均匀则返回 `float(sample)`；
   - 按 `block = 1, 2, 4, ..., slots // 2` 从小到大检测最小精确 2 的幂周期：先以 `O(1)` 边界预检 `arr[0] == arr[block] and arr[-1] == arr[block - 1]` 快速跳过非周期块，命中后再做精确检查 `np.array_equal(arr[:-block], arr[block:])`（若含零值，同时确认 `np.array_equal(np.signbit(arr[:-block]), np.signbit(arr[block:]))` 以逐位保留有符号零）；首次命中即拷贝 `tile = arr[:block].copy()`，置只读并返回 `_PeriodicConst(tile, slots // block)`；
   - 均不命中则返回只读全长 `arr`。
3. **接入记录、周期查询与无展开求值**：
   - `_FastRecord.const(self, vec)`：若 `isinstance(vec, (_PeriodicConst, float))`，直接交由 `_validated_const`（兼容 `RecordingBackend._apply` 在 `sub` 中调用 `self.const(-self.nodes[b].data)`）；其余走既有有限性校验。
   - `_FastRecord._validated_const(self, data)`：立刻通过 `_compact_constant(data, self.slots)` 压缩后再存入 `_Plain`，使全长临时数组在 lowering 期间即刻可回收。
   - `_extract_recorded_tape(recorded)` 与 `collect_boot_sensitivities`（非 `_RecordedTape` 分支）：统一经 `_compact_constant(node.data, slots)` 写入 `constants`。
   - `_constant_period(data, slots)`：若为 `_PeriodicConst` 直接返回 `data.period`；若为 `int`/`float` 或 0 维数组直接返回 `slots`；其余沿用既有逻辑。
   - 新增内部广播求值辅助 `_apply_const_op(op, first, second, out=None)` 并接入 `_recorded_value`、`_SlotBuffers.evaluate` 与 `_evaluate_flat_row`：当任一操作数为 `_PeriodicConst(tile, period)` 时，将另一数组与输出（若给定）按 `reshape(*shape[:-1], -1, tile.shape[0])` 做零拷贝视图，直接与 `tile` 做 NumPy 广播运算（无全槽临时展开，浮点结果与全槽运算逐位相等）。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| Mac 执行环境 | `/Users/lhohy/.venvs/pt_agent/bin/python`（Python 3.12.14，单线程 `OMP/OPENBLAS/MKL=1`） |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r26a/`，登记追加至 `registry.jsonl`） |
| 真实 BERT-base 模型与授权样本 | `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/`（只读：`hf/`、`samples/calibration.npz`（256 条）、`samples/heldout.npz`（256 条）、`split_manifest.json`） |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制与既有作业 | 优先检测既有运行中 A800 Slurm 作业（如 `5475094 / gpu2` 或当前用户已分配的 A800 作业，严禁新建或取消作业）；锁定 `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |
| 横向对比基线（只读历史数据） | `origin/benchmark:bench/dsl/bert/`（`T=128, H=768, 12×64, F3072`，A800）：单层 v6 `6.304 s` / packed `5.391 s`（23 Boot，HE 精度未过，`max_abs = 37.94 / 61.54`）；全 12 层 v6 `76.417 s` / packed `64.858 s`（276 Boot，HE 精度未过，`max_abs = 27,322 / 28,789.56`）；Cerium 单层 `6.059 s`（12 层未测） |

若 Mac 阶段通过（`R26A_MAC_PASS`）后，执行前探查发现无运行中的 A800 Slurm 作业或锁定二进制不可用，则立刻停止于 `R26A_MAC_PASS`（记录 `a800_status: "BLOCKED_NO_ACTIVE_SLURM_JOB"` 于 `STATUS.md` 阻塞栏），严禁新建或取消 Slurm 作业。

---

## 4. 实验脚本规格：`r26a_bert_base_t128_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r26a_bert_base_t128_eval.py` 实现 `mac` 与 `a800` 子命令以及 Mac 本地独立复核入口 `verify_a800(output)`。复用既有 `export/template_reuse.py`、`export/gpu.py`、`export/transformer_codegen.py`、`r15a` 的 `run_component`、`r19a` 的 `_trace_instructions`/`_replay_trace`、`r21a` 的 `_rebind_ideal_tape`/`_audit_key`/`_binding_report` 及 `r24a` 的 `build_rebind_package`（只读导入，零修改历史文件）。

### 4.1 锁定三臂模块化结构、代表样本与编码口径

为使每个独立 `RuntimePlan` 均满足 Mac 4.0 GiB 峰值内存、单文件 `bundle/data.bin ≤ 8 GiB` 与 A800 80 GiB 显存预算（全部三臂每臂编码数均 `≤ 4,700`，低于 R23a 已验证的 `5,938`），同时 100% 覆盖完整单层 `BERT-base (T=128)`（`3×768` 线性投影 + 12 头核心注意力 + `O+Res+LN1` + 12×256 完整 FFN + `Res+LN2`，整层合计 **39 Boot**），锁定以下三臂与代表样本：

- **通用接口**：`LENGTH = 128`、`WIDTH = 768`、`FFN_WIDTH = 3072`、`FFN_SHARD_WIDTH = 256`、`FFN_SHARD_COUNT = 12`、`HEADS = 12`、`DH = 64`、`SLOTS = 32768`、`DENSE_STRIDE = 256`、`OUT_LAYOUT = MultiTokenLayout(32768, 128, 768, 256)`、`MASK_LAYOUT = FlatLayout(32768, 128)`、`TEMPLATE = dict(rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True, s2c_alap_levels=True)`。
- **确定性分层 `REP4` 样本**：从 `heldout.npz`（256 条）中按有效令牌长度（`int(attention_mask[i].sum())`）确定性选取 4 条代表样本，分别命中第 10、35、65、95 百分位长度（平局取最小索引），写入 `rep4_manifest.json` 并在全轮锁定。
- **Arm 1（`ARM_CORE_ATTN = "bert-base-core-attn-l0-template-hybrid8"`，`CORE_ATTN_MODEL = "bert_base_core_attn"`）**：
  - 层集合 `(0, 1)`：模板层 `L0`（1 次 `hecate-opt` 编译），跨层零重编复用层 `L1`（`rebind_compiled_template`，替换全部 Softmax 多项式系数与缩放常量）。
  - PT-DSL 算子配置：输入 `q: Cipher[1,128,768]`、`k: Cipher[1,128,768]`、`v: Cipher[1,128,768]`、`mask: Mask[1,128]`，`pack(..., layout='token')` / `pack(mask, layout='flat')` → `matmul(Q, K, transpose_b=True, heads=12, kv_heads=12, scale=0.125)` → `softmax(..., keep='all', mask=m, steps=2, exp_method='cheb', exp_deg=11, inv_method='remez', inv_deg=31, inv_fit='relative', step_inv_method='remez', step_inv_deg=15, step_inv_fit='relative', final_inv_method='remez', final_inv_deg=31, final_inv_fit='relative')` → `matmul(P, V, transpose_b=False, heads=12, kv_heads=12)`。
  - 自动密排 `gap=256`（`10` 条输入密文 → `3` 条输出密文，`6` 条分值密文，约 `2,160` 编码），预期 `s2c_q50p25` 原生 Boot 数约 **`25–31`**（强校验 `1 <= boots <= 32`、`inputs == 10`、`outputs == 3`）。
- **Arm 2（`ARM_O_LN1 = "bert-base-o-res-ln1-l0-template-hybrid8"`，`O_LN1_MODEL = "bert_base_o_res_ln1"`）**：
  - 层集合 `(0, 1)`：模板层 `L0`（1 次 `hecate-opt` 编译），跨层零重编复用层 `L1`（同时覆盖完整 `768→768` 线性投影与 `Res+LN1`）。
  - 规范权重键（4 张量）：`o.w` `(768,768)`、`o.b` `(768,)`、`ln1.w` `(768,)`、`ln1.b` `(768,)`。
  - PT-DSL 算子配置：输入 `ctx: Cipher[1,128,768]`、`res: Cipher[1,128,768]` → `linear(ctx, w=W["o.w"], b=W["o.b"], algo="bsgs")` → `add(vo, res)` → `layernorm(..., eps=1e-12, rsqrt_method='remez', rsqrt_deg=15, rsqrt_fit='relative')`。
  - 自动密排 `gap=256`（`6` 条输入密文 → `3` 条输出密文，约 `4,620` 编码），预期 `s2c_q50p25` 原生 Boot 数约 **`1`**（强校验 `1 <= boots <= 4`、`inputs == 6`、`outputs == 3`）。
- **Arm 3（`ARM_FFN256 = "bert-base-ffn256-l0-template-hybrid8"`，`FFN256_MODEL = "bert_base_ffn256"`）**：
  - 目标实例集合 `(("l0_s0", 0, 0), ("l0_s1", 0, 1), ("l1_s0", 1, 0))`：模板 `l0_s0`（1 次 `hecate-opt` 编译），**同层分片零重编 `l0_s1`**（通道 `[256:512)`）与 **跨层零重编 `l1_s0`**（`L1` 通道 `[0:256)` 与 `L1` 独立 `GELU` 系数）。12 分片 × 256 = 3,072 完整通道。
  - 规范权重键（3 张量）：`ffn.w1` `(256,768)`、`ffn.b1` `(256,)`、`ffn.w2` `(768,256)`。
  - PT-DSL 算子配置：输入 `x: Cipher[1,128,768]` → `linear(w1, b1)` → `act(..., fn='gelu', method='cheb', deg=63)` → `linear(w2)`。
  - 自动密排 `gap=256`（`3` 条输入密文 → `1` 条隐密文 → `3` 条输出密文，约 `3,130` 编码），预期 `s2c_q50p25` 原生 Boot 数约 **`1`**（强校验 `1 <= boots <= 4`、`inputs == 3`、`outputs == 3`）。

### 4.2 Mac 阶段（严格独立子进程门控，`guard_peak_rss_bytes ≤ 4.0 GiB`）

按顺序执行独立组件 `COMPONENTS = ("profile12", "chain12", "calibrate_l01", "heldout_l01", "repack_core_attn", "repack_o_ln1", "repack_ffn256", ARM_CORE_ATTN, ARM_O_LN1, ARM_FFN256)`：

1. **`profile12`（划分校验、全 12 层结构剖析与前后算子对比）**：
   - 读取并强校验 `split_manifest.json`（确认 `calibration` 来自 `train[0:256]`、`heldout` 来自 `train[256:512]`，`confirm_sample_reads == 0`、`report_sample_reads == 0`）。
   - 流式扫描全部 12 层在 256 条 `calibration.npz` 上的分值、`LN1` 方差、`GELU` 输入与 `LN2` 方差范围，写出 `layer12-profile.json`。
   - 用 `CountBackend(32768)` 对完整 `L0 Attn+LN1` 在旧布局 `stride=2048`（参考基线）与新密排布局 `stride=256`（含满块 `B=256` 与分块 `QK/AV`）做精确算子计数对照，强校验：
     - 密密乘下降 `≥ 10.0×`（实测 `13,712 → 1,027`，`13.35×`）；
     - 旋转下降 `≥ 10.0×`（实测 `109,352 → 7,452`，`14.67×`）；
     - 唯一直接旋转密钥下降 `≥ 12.0×`（实测 `1,718 → 111`，`15.48×`）；
     - 总节点数下降 `≥ 4.5×`（实测 `324,480 → 54,903`，`5.91×`）。
   - 提取并保存三臂所需的 `L0`/`L1` 精确校准与留出输入（`cal/held` 的 `q, k, v, ctx, res, ffn_x`）及规范权重 `.npz`（`r26a/weights/`）。
2. **`chain12`（全 12 层串联宽域精度验证，256 条留出 SST-2 样本）**：
   - 仅使用 256 条 `calibration.npz` 的精确轨迹为全 12 层拟合冻结多项式（自适应阶次：`Softmax` `steps = max(2, ceil(log2(max(span / 4.0, 1.0))))`，`GELU` 按域宽选 `63 / 127 / 255`，`LN rsqrt` 按域比选 `remez 15 / 31` 或 `newton(31, 3)`）。
   - 在全部 **256 条** `heldout.npz` 上运行完整 **12 层串联** 冻结近似编码器前向 + 精确 Pooler/Classifier，强校验 Top-1 一致率 `≥ 98.0%`（实测 `256/256 = 100.00%`）、准确率降幅 `≤ 1.0%`、logit 相对 L2 中位 `≤ 1.0e-2`，写出 `chain12-quality.json`。
3. **`calibrate_l01`（`L0`、`L1` 三臂纯校准，仅用 256 条 `calibration.npz`）**：
   - 分别为 `CoreAttn (L0, L1)`、`O+Res+LN1 (L0, L1)` 与 `FFN256 (l0_s0, l0_s1, l1_s0)` 生成冻结 `.ptdsl` 与 `_approx.json`（其中 `FFN256` 的 `GELU` 域基于对应层完整 3,072 通道校准范围加 `0.25` 边距，保证同层 12 分片共享同一校准配置）。
4. **`heldout_l01`（256 条留出明文校验与 `REP4` 参考落盘）**：
   - 在全部 **256 条**留出样本上校验三臂各实例零越界（`violations == 0`），强校验：
     - `CoreAttn (L0, L1)`（纯 `AV` 输出、无残差 `+ x` 与 `LN1`）全令牌与有效令牌相对精确 L2 中位 `≤ 5.0e-3`、最大 `≤ 6.0e-3`（2026-12-09 修订：完整带残差 `Attn+LN1` 实测已达中位 `1.33e-3 / 9.21e-4`、最大 `1.84e-3 / 1.27e-3`，去残差后分母缩小约 `3.5×`，纯 `AV` 固有明文误差实测中位 `4.01e-3 / 3.49e-3`、最大 `4.73e-3 / 4.01e-3`，A800 阶段全部指标保持不变）；
     - `O+Res+LN1 (L0, L1)` 全令牌与有效令牌相对精确 L2 中位 `≤ 5.0e-4`、最大 `≤ 1.0e-3`；
     - `FFN256 (l0_s0, l0_s1, l1_s0)` 全令牌与有效令牌相对精确 L2 中位 `≤ 5.0e-3`、最大 `≤ 7.0e-3`；
   - 同时保留完整块 `L0/L1 Attn+LN1` 与 `L0/L1 FFN3072+LN2` 256 条留出质量记录，写出 `rep4_manifest.json`、全部 7 个目标实例 × `REP4`（共 **28 份**）精确输入/输出与冻结近似输出 `.npy`（`r26a/refs/`）及 `plaintext-quality.json`。
5. **`repack_core_attn`、`repack_o_ln1`、`repack_ffn256`（仅对各臂模板实例各重打包 1 次）**：
   - 仅用前 16 条校准输入调用 `repack_program`（`scale_mode='s2c_q50p25', token_layout='multi_token', atten_noise_weight=0.05, latency_model='profile'`）：
     - `repack_core_attn`：使用 `boot_atten_mode='xavg_int', boot_range_cap=0.30`（2026-12-09 修订：`xavg_sens` 在模板层 `L0` 对峰值 `0.575` 的站保留 `m=1`，跨层复用到 `L1` 时该站升至 `1.027` 越界；改用 `xavg_int` 加 `0.30` 上限后实测 `31` Boot、`sumM=84`、`L0` 最高 `0.429`、`L1` 最高 `0.817`，两层均严格满足 `sites_over_0p90 == 0` 与 `sites_over_1p00 == 0`），强校验 `1 <= boots <= 32`、`gap == 256`、`peak_rss ≤ 4.0 GiB`；
     - `repack_o_ln1`：使用 `boot_atten_mode='xavg_sens', boot_range_cap=0.36`，强校验 `1 <= boots <= 4`、`gap == 256`、`peak_rss ≤ 4.0 GiB`；
     - `repack_ffn256`：使用 `boot_atten_mode='xavg_sens', boot_range_cap=0.36`，强校验 `1 <= boots <= 4`、`gap == 256`、`peak_rss ≤ 4.0 GiB`。
6. **`ARM_CORE_ATTN`、`ARM_O_LN1`、`ARM_FFN256`（模板发射、同/跨层同签名验证、28-bit 编码审计与 28 份理想回放）**：
   - 对每个臂模板运行 `trace_model.py`（`hybrid`, `min-uses 8`, `lazy-rescale`, `alap-levels`），记录完整图六元组 `(boots, mulcc, rescalec, rotatec, rot_keys, sumM)`，强校验 `boots == repack_boots`、`inputs/outputs` 与 §4.1 一致、`rot_keys ≤ 70 / 45 / 45`；
   - 对全部目标实例调用 `build_rebind_package` + `capture_package_template(..., **TEMPLATE)`：
     - `ARM_CORE_ATTN`：`L1` 与 `L0` 拥有相同 `structure_signature`、`encode_count` 与 `earth_boots`，且替换载荷数 `> 0`（覆盖全部 Softmax 系数、偏移与仿射常量）；
     - `ARM_O_LN1`：`L1` 与 `L0` 拥有相同 `structure_signature`、`encode_count` 与 `earth_boots`，替换载荷占比 `≥ 90%`；
     - `ARM_FFN256`：`l0_s1` 与 `l1_s0` 均与 `l0_s0` 拥有相同 `structure_signature`、`encode_count` 与 `earth_boots`，替换载荷占比均 `≥ 90%`；
   - 对全部 7 个实例 × `REP4`（共 **28 份**夹具）逐例释放磁带后执行独立 `_replay_trace`，强校验全部 28 份满足 `1e-12 + 1e-12*|ref|`、`max_boot_peak ≤ 0.85`、`sites_over_0p90 == 0`、`sites_over_1p00 == 0`；
   - 对三臂模板全部编码执行 28-bit IFFT 量化自检（`sparse-encode-audit-{core_attn,o_ln1,ffn256}.json`），强校验最大单槽绝对误差 `≤ 5.0e-5` 且 4 条 `REP4` 量化回放相对 L2 `≤ 2.0e-3`。
7. 全部通过后组装 `r26a/stage/`，写出 `r26a/mac-summary.json`（`status: "R26A_MAC_PASS"`）。

### 4.3 A800 阶段（`a800` 子命令、三臂跨层/分片重绑定与横向对比验收）

1. **前置核查**：确认 `stage/selection.json` 为 `R26A_MAC_PASS`，检查当前用户是否存在运行中 A800 Slurm 作业以及锁定 `hecate-opt` 与 `poseidon_s2c_plan_runner` 可执行；若无运行中 A800 作业，立刻停止于 `R26A_MAC_PASS` 并写入 `STATUS.md` 阻塞栏，严禁新建或取消 Slurm 作业。
2. **三臂执行（3 次 `hecate-opt` 编译 + 4 次零重编模板复用，共 28 次真密文解码）**：
   - **Arm 1（`CoreAttn`，`L0` 编译 + `L1` 跨层重绑定，8 次解码）**：`L0` release 编译与审计（`hecate_opt_invocations == 1`），`L1` 调用 `rebind_compiled_template(..., audit=True, **TEMPLATE)`（`hecate_opt_invocations == 0`），各以对应 `--rotation-limit` 共享初始化运行 `REP4`。
   - **Arm 2（`O+Res+LN1`，`L0` 编译 + `L1` 跨层重绑定，8 次解码）**：`L0` release 编译与审计，`L1` 零重编复用，各共享初始化运行 `REP4`。
   - **Arm 3（`FFN256`，`l0_s0` 编译 + `l0_s1` 同层重绑定 + `l1_s0` 跨层重绑定，12 次解码）**：`l0_s0` release 编译与审计，`l0_s1` 与 `l1_s0` 零重编复用，各共享初始化运行 `REP4`。
3. **阶段验收标准（全部通过判 `R26A_A800_COMPLETE`；若全部 28 次真密文解码、全站原生 Boot 与 4 次零重编模板审计均通过但存在阶段指标未达标，则判 `R26A_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`CoreAttn`, `L0–L1`, `≤ 32` Boot） | Arm 2（`O+Res+LN1`, `L0–L1`, `≤ 4` Boot） | Arm 3（`FFN256`, `l0_s0/s1 + l1_s0`, `≤ 4` Boot） |
| --- | --- | --- | --- |
| 原生 Boot / 宿主 Boot | `expected_core_boots / 0` 每层（8 次解码逐站全核验） | `expected_oln_boots / 0` 每层（8 次解码逐站全核验） | `expected_ffn_boots / 0` 每例（12 次解码逐站全核验） |
| 零重编模板复用 | `L1` `hecate_opt_invocations == 0`、结构与 Boot 合约全同；重绑定加速 `≥ 2.5×` | `L1` `hecate_opt_invocations == 0`、结构与 Boot 合约全同；重绑定加速 `≥ 2.5×` | `l0_s1 / l1_s0` 均 `hecate_opt_invocations == 0`、结构与 Boot 合约全同；重绑定加速 `≥ 2.5×` |
| 相对近似与精确 L2（全 / 有效令牌） | 中位 `≤ 1.0e-2`、最大 `≤ 2.5e-2`；最小余弦 `≥ 0.999` | 中位 `≤ 5.0e-3`、最大 `≤ 1.5e-2`；最小余弦 `≥ 0.9995` | 中位 `≤ 1.0e-2`、最大 `≤ 2.5e-2`；最小余弦 `≥ 0.999` |
| 虚部误差 | `rel_max_imag ≤ 1.0e-3` 且 `max_abs_imag ≤ 1.0e-2` | `rel_max_imag ≤ 1.0e-3` 且 `max_abs_imag ≤ 1.0e-2` | `rel_max_imag ≤ 1.0e-3` 且 `max_abs_imag ≤ 1.0e-2` |
| 在线执行延迟（每例 4 样本中位） | 每层均 `≤ 9.0 s` | 每层均 `≤ 1.5 s` | 每例均 `≤ 1.2 s` |
| 峰值活分配显存 | 每层均 `≤ 52.0 GiB` | 每层均 `≤ 42.0 GiB` | 每例均 `≤ 40.0 GiB` |

4. **横向对比、回传、Mac 独立复核与登记**：
   - 在 `a800-summary.json` 输出三臂逐例实测、同层/跨层重绑定加速比、**完整单层 `BERT-base (T=128)` 组合在线耗时估算（`L0 CoreAttn + 4 × L0 O+Res+LN1 + 12 × L0 FFN256` 保守上界，明示其中 `3×QKV` 以含 1 Boot 的 `O+Res+LN1` 保守上界计入且 `Res+LN2` 已被 3 个冗余 Boot 覆盖）**、与 `origin/benchmark:bench/dsl/bert/`（v6 `6.304 s` / packed `5.391 s` / 12 层 `76.417 s / 64.858 s`，HE 精度未过）及 Cerium（单层 `6.059 s`）的横向对比，以及独立字段 `original_tolerance_passed_count`（`x/28`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r26a/`（排除 `*.bundle/data.bin`），在 Mac 本地运行 `verify_a800` 独立复核全部 28 份真密文解码、全站原生 Boot 与 4 次零重编模板记录，写出 `a800-verification.log`，并追加到 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r26a_bert_base_t128.py`（T1–T6）

1. **T1（`MultiScoreLayout` 多头分块往返与序列化兼容）**：验证 `MultiScoreLayout(32768, 128, 12, 128, 256, 128, head_step=2)` 与微型 `MultiScoreLayout(512, 16, 8, 16, 32, 16, head_step=2)` 的 `heads_per_ct`、`head_chunks`、`head_indices` 双射覆盖、`pack_sequence`/`unpack_sequence` 精确往返与 `layout_record`/`layout_from_record` 往返；验证 `head_step == 1` 的旧 `MultiScoreLayout` 的 `layout_record` 不含 `'head_step'` 字段；验证非法 `stride % head_stride != 0` 或非法 `head_step` 抛出 `KernelError`。
2. **T2（满块 `_multi_linear` 与分块 `_multi_matmul_chunked` 精确数学等价）**：
   - 在 `I > stride // 2` 场景（含 `(5, 3, 8, 32)`、`(13, 19, 16, 64)`、`(256, 256, 128, 2048)`）验证新块宽公式下的线性投影与精确矩阵乘误差均 `≤ 1e-12`，并逐形状校验 `mul_cp` 相对旧公式（`B = min(stride // 2, ...)`）的变化：`(5, 3, 8, 32)` 保持块宽 `4` 且 `mul_cp` 相等（`9 == 9`）；`(13, 19, 16, 64)` 块宽由 `8` 升至 `16` 且 `mul_cp` 严格下降（`43 < 71`）；`(256, 256, 128, 2048)` 块宽由 `64` 升至 `128` 且 `mul_cp` 降幅 `≥ 1.95×`（实测 `2032 → 1020`）；
   - 在满环分块多头场景（`(n=512, L=16, H=8, dh=8, stride=32, head_stride=16, head_step=2)` 与 `(n=512, L=16, H=4, dh=16, stride=32, head_stride=16, head_step=1)`）分别对 `keep='all'` 与 `keep='causal'` 验证 `matmul(Q, K, transpose_b=True)` → `softmax(..., mask=m, steps=1)` → `matmul(P, V, transpose_b=False)` 在 `MockBackend` 上与精确参考误差 `≤ 1e-12`，并验证 `_multi_attention_mask` 在多 `head_chunks` 下每个 `group` 仅构造 1 次。
3. **T3（`_with_multi_token_packs` 密排自动选择与既有模型零回退）**：
   - 构造 `(1, 128, 768)` + 12 头注意力和纯 `(1, 128, 768)` FFN 两种 `slots=32768` 程序，验证 `_with_multi_token_packs` 自动选中 `gap=256`；
   - 构造 Qwen2-0.5B 几何（`(1, 32, 896)`, `heads=14, kv_heads=2`）、BERT-tiny 几何（`(1, 32, 128)`, `heads=2`）与非整除序列长，验证 `gap` 与既有行为完全一致。
4. **T4（独立 P2 导包闭环与跨层 `build_rebind_package`）**：在轻量满环分块多头注意力程序（`slots=32768, L=128, D=512, H=8, dh=64`，输入 `x: Cipher[1,128,512]` 与 `mask: Mask[1,128]`，直接 `matmul(x, x) -> softmax(steps=0, mask=m) -> matmul(p, x)`，无大矩阵线性投影以保证秒级运行）上走完 `repack_program(..., scale_mode='s2c_q50p25', token_layout='multi_token')` + `trace_model.py` + `build_rebind_package` + `rebind_compiled_template(..., audit=True)`，验证自动选得 `gap=256`、独立导出的 `core/layout.py` 与 `core/transformer.py` 零导入报错、跨层 `structure_signature` 一致且重放误差 `≤ 1e-12`。
5. **T5（R26a 阶段判据、惰性导入与 CLI 边界）**：
   - 构造合成三臂证据验证 `R26A_A800_COMPLETE`、`R26A_A800_COMPLETE_PARTIAL`、目标实例 `hecate_opt_invocations != 0` / 重复 `bundle_id` 拒收，以及独立保留 `original_tolerance_passed_count` 与 `formal_security = "NOT_MET"`；
   - 在干净子进程中仅导入 `r26a_bert_base_t128_eval`，验证未触发 `torch`、`transformers`、`pt_agent.export.gpu` 与 `pt_agent.transformer_tensor` 的顶层导入，且 CLI 拒绝缺失必填参数。
6. **T6（`_PeriodicConst` 精确周期瓦片压缩与逐位等价）**：
   - 构造含均匀标量（含 `-0.0`）、`128`-周期 `256`-槽掩码与非周期掩码的合成常量集合，验证 `_compact_constant`、`-const`、`_constant_period` 与 `_apply_const_op`（左常量、右常量与 `out` 原地写）与全槽展开运算最大绝对差严格为 **`0.0`**（且有符号零符号位一致）；
   - 在密排 `stride=256` 线性 + 激活微型图上验证 `_extract_recorded_tape` 常量总字节数较全槽展开下降 `≥ 64×`，且 `collect_calibration_peaks`、`collect_static_periods` 与 `collect_boot_sensitivities` 相对全槽参考最大差为 **`0.0`**。

### 5.2 必跑测试命令

使用持久 Python 3.12 环境单线程执行本轮 T1–T6 及全部 **25** 组现役既有回归（R15b–R25b）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  discover -s pt_agent/tests -p 'test_r26a_*.py' -v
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
  pt_agent/tests/test_r25b_fast_gen_closeout.py -v
```

要求：T1–T6 全部通过；全部现役回归零失败、零报错、零意外跳过（仅缺历史扫描文件的 R19d T4 与 R19e T6 按 `@require` 预期跳过）；`git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R26a 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R26A_A800_COMPLETE`、`R26A_A800_COMPLETE_PARTIAL`、`R26A_MAC_PASS` 或阻塞状态），给出 `stride=2048 → 256` 算子压缩对比表、全 12 层串联 SST-2 精度表、三臂 A800 实测与同/跨层重绑定表，以及与 `origin/benchmark:bench/dsl/bert/` 和 Cerium 的横向对比表；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项、独立安全准入判定（`original_tolerance_passed_count` 与 `formal_security = "NOT_MET"`）及外部证据路径。

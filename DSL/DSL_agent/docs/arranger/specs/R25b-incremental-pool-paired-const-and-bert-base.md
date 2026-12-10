# R25b 规格：轻量常量池、配对去重、标量压缩指令带与 BERT-base（T=128）离线生成收口

- **日期**：2026-12-09
- **前置基线**：`R25a`（`R25A_MAC_PARTIAL`：117/117 零外部产物回归通过，B1/B2/B3/B4 全部等价检查 `0.0` / 达标，但因三处性能瓶颈导致 B1 命中率 `0%–1.7%`、B2 `package_verify` 仅 `1.01×–1.08×` 及整包重打包 `1.15×–1.28×` 未达提速目标）
- **本轮范围**：纯 Mac 本机执行（使用用户 2026-12-09 批准配置的持久化环境 `/Users/lhohy/.venvs/pt_agent/bin/python`），**零 A800/Slurm 动作、零确认集或报告集读取、零二进制重编、零 DeepSeek 调用、零额外下载、零 Git commit/push/PR**
- **BERT 基准切换（用户 2026-12-09 确认）**：本轮起全部 BERT 离线基准由 `bert-tiny`（2 层、`H=128`）正式切换为真实预训练 **12 层 `bert-base`**（`textattack/bert-base-uncased-SST-2`，`H=768`、12 头、`FFN=3072`、序列长度 **`T=128`**，已持久化保存在 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2`），与 `origin/benchmark:bench/dsl/bert/` 及 Cerium 的 `T=128 / H=768` 规格完全对齐，供后续 R26a 上 A800 做同模型横向对比。

---

## 一、目标与改动白名单

### 1.1 四项核心改进

1. **轻量元数据常量池 `_DagConstantPool`（修 B1 缓存淘汰 bug）**：
   - R25a 实测发现 `IncrementalCostEngine` 复用保存完整 32,768 槽 float64 向量的 `TaskConstantPool`（每条 `262 KiB`），首轮下沉即触顶 `256 MiB`，`_trim()` 淘汰几乎全部语句 trace（缓存仅剩 1–2 条，命中率 `0%`）。
   - `DagBackend` 与 `CostDag` 仅依赖 16B `plain_key`（与 `CostDag` 减法归一化所需的 `neg_key`），完全不读取 `float64` 数组内容。新增轻量 `_DagConstantPool`（`vector=None`，每条约 `192 B`，内存缩小 **1,366×**），并将 `kernel` 缓存预算与 `_traces` 严格隔离，使三模型相邻候选命中率由 `0%` 升至 **≥ 80%**（`ResNet-20` / `A1-Qwen2` 达 **≥ 95%**）、提速由 `1.01×–1.41×` 升至 **≥ 3.0×–8.0×**。
2. **`_PairedBackend` 常量单次校验与共享池（修 B2 `package_verify` 与 `lower` 双扫）**：
   - R25a 中 `_PairedBackend.const()` 在单遍内对同一 32K 常量分别调用 `inner.const(vec)` 和 `other.const(vec)`，造成 `_vector` + `isfinite` + `blake2b` 重复执行 2 次，抵消了合并两遍的收益。
   - 改为在 `_PairedBackend.const()` 中仅做 **1 次** 校验（`package_verify` 中让 `DagBackend`/`CostDag` 与 `CountBackend` 共享同一 `_DagConstantPool`；`_record_candidate` 中先转为单一只读 `float64` 视图再共享给两侧），使 `package_verify` 提速 **≥ 1.5×** 并消除 `lower` 额外开销。
3. **统一指令带均匀标量压缩 + 扁平整数槽求值器（提速 B2 `peaks` 与 `sensitivity` 且降 RSS）**：
   - 实测 A1-Qwen2 录制指令带中 `1,784 / 3,384`（53%）条常量为均匀标量（`arr.min() == arr.max()`）。在 `_extract_recorded_tape` 中将均匀常量压缩为 Python `float`（节省约 450 MiB 内存并减少多项式算子的 262 KiB 读取），同时在 `collect_calibration_peaks` 与 `collect_boot_sensitivities` 中将热循环改写为预解析的扁平整数索引槽（消除每算子闭包创建与 `dict`/`set` 查找），严格保持 `0.0` 浮点等价。
4. **`bert-base`（`T=128`）全套离线基准与校准诊断拆分**：
   - **B1 / B2 / B4**：使用已验证的 `bert-base` Layer 0 完整 FFN+LN2 分片子块（`bert_base_l0_ffn_ln_s0.ptdsl`，`T=128`、`H=768→768→768` + 残差 + `LayerNorm`，6 条语句、16 Boot、36,136 节点、峰值 RSS 约 `0.7–1.2 GiB`）；
   - **B3**：直接运行**完整 12 层 `bert-base` encoder**（`bert_base_12layer.ptdsl`，`T=128`、`H=768`、12 头、`FFN=3072`，已验证与 PyTorch 12 层精确输出最大绝对差 `8.03e-6`），使用 12 条授权 SST-2 训练样本（`chunk_size=6`）；
   - 在 `calibration_fast.py` 中补充 `collection_s`（前向与行和采集耗时）与 `fit_s`（多项式拟合耗时）分项统计，并对可广播 `keep` 掩码做紧致缓存，在不改变任何算术结果的前提下降低 `score_cache_bytes`。

### 1.2 文件改动白名单

- **允许修改**：
  1. `DSL/DSL_agent/scripts/pt_agent/incremental_cost.py`
  2. `DSL/DSL_agent/scripts/pt_agent/backends/count.py`（仅新增 5 行 `_pooled_plain` 辅助以配合共享轻量池）
  3. `DSL/DSL_agent/scripts/pt_agent/plan.py`
  4. `DSL/DSL_agent/scripts/pt_agent/calibration_fast.py`
  5. `DSL/DSL_agent/scripts/pt_agent/export/transformer_package.py`（仅修正第 54–56 行 `cheb` 分支与 `kernels/poly.py:144-147` `act_cheb` 的对称定义域零平移一致：`a0, c0 = 2/(hi-lo), -(hi+lo)/(hi-lo); u = value*a0 if c0 == 0.0 else value*a0+c0`，消除 `lo == -hi` 时导出包多出零平移调用的历史缺陷）
  6. `DSL/DSL_agent/scripts/pt_agent/tests/test_r25a_incremental_cost_and_fast_gen.py`（仅允许机械更新第 266 行 `metrics` 排除集合，追加 `'collection_s', 'fit_s'` 两个墙钟诊断键，严禁改动任何数值等价断言）
  7. `DSL/DSL_agent/docs/pt_agent/STATUS.md`
- **允许新增**：
  1. `DSL/DSL_agent/scripts/pt_agent/tests/test_r25b_fast_gen_closeout.py`
  2. `DSL/DSL_agent/scripts/pt_agent/experiments/r25b_fast_gen_closeout_eval.py`
- **严禁改动**：除上述 `test_r25a_incremental_cost_and_fast_gen.py` 第 266 行机械同步外的所有既有测试文件、`scripts/baseline/`、`third_party/`、`src/`、`compiler_profiles/`、`runners/`、任何加密参数或容差常量。

---

## 二、详细实现规格

### 2.1 `_DagConstantPool` 与 `IncrementalCostEngine` 缓存隔离（`incremental_cost.py`）

1. 新增轻量数据类与常量池：
   ```python
   @dataclass(slots=True)
   class _DagConstant:
       const_id: int
       plain_key: bytes
       neg_key: bytes
       vector: None = None
   ```
   ```python
   class _DagConstantPool:
       def __init__(self, slots: int, weight_key, *, max_kernel_bytes: int = 64 * 2**20, need_neg_key: bool = True): ...
   ```
   - `intern(vec)`：
     - 支持与 `TaskConstantPool.intern` 相同的标量快路径（`[c]` / `(c,)` 通过 `pack('d', c)` 命中 `by_scalar`）和只读数组对象快路径（`by_object` 弱引用，校验原数组对象身份）；
     - 其余情况经 `_vector(vec, self.slots, broadcast=True)` 验证有限性并计算 `key = blake2b(data, digest_size=16).digest()`；
     - 若 `key` 未入池，仅在 `need_neg_key=True`（如 `CostDag`）时计算 `neg_key = blake2b(np.negative(data), digest_size=16).digest()`（`need_neg_key=False` 时置 `neg_key=None`，跳过 `DagBackend` / ResNet-20 无用的取负与二次摘要），构造 `_DagConstant(self.next_id, key, neg_key, None)` 并登记到 `by_id`（强引用，每条仅 `192 B`）、`by_content`、`by_scalar`（若为标量），**不保留 `data` 数组引用**；
     - 同步累计 `self.metadata_bytes += 192`。
   - `negated(item: _DagConstant) -> _DagConstant`：
     - 直接查 `self.by_content.get(item.neg_key)`；未命中则创建 `_DagConstant(self.next_id, item.neg_key, item.plain_key, None)` 并登记，确保 `negated(negated(x)) is x` 且与后续直接 `intern(-data)` 命中同一条目。
   - `kernel(key, factory, owners)`：
     - 保留与 `TaskConstantPool.kernel` 相同的签名与不可变数组守卫，使用独立的 `OrderedDict` LRU，受 `max_kernel_bytes`（默认 `64 MiB`）约束；**严禁向 `IncrementalCostEngine._traces` 施加淘汰**。
2. 更新 `IncrementalCostEngine`：
   - `_pools` 改用 `_DagConstantPool(slots, weight_key)`，不再把 262 KiB 数组写入 `region_cache`；
   - `self._trace_bytes` 仅统计 `CompactStatementTrace.size` 字节，`self._constant_bytes` 仅统计轻量元数据字节（`sum(p.metadata_bytes for p in self._pools.values())`），`_trim()` 仅在 `len(self._traces) > self.max_entries` 或 `self._trace_bytes > self.max_trace_bytes` 时按 LRU 淘汰最旧 trace，并确保保留池中活跃 trace 引用的常量元数据；
   - 在 `IncrementalStats` 中保持原有 11 个字段签名完全不变，使 R25a 测试与外部调用方 100% 兼容。

### 2.2 `_PairedBackend` 单次校验与共享池（`backends/count.py`、`plan.py`）

1. **`backends/count.py`**：新增 `_pooled_plain(self, item)` 方法（4 行）：
   ```python
   def _pooled_plain(self, item):
       result = self._constants.get(item.plain_key)
       if result is None:
           result = self._constants[item.plain_key] = _Plain(self, None, f'k{len(self._constants)}')
       return result
   ```
   `CountBackend.const(vec)` 在命中 `self.const_pool` 时直接复用 `_pooled_plain(item)`。
2. **`plan.py`**：
   - `_PairedBackend.__init__(self, inner, other, *, const_pool=None)` 支持可选 `const_pool`：
     - 当 `const_pool is not None` 且两侧底层均支持 `_pooled_plain`（含经 `RefreshBackend.inner` 转发）时，`_PairedBackend.const(value)` 仅调用 **1 次** `item = const_pool.intern(value)`，直接将 `item` 分发给两侧生成 `_Plain`，彻底消除重复 `_vector`/`isfinite`/`blake2b`；
     - 当 `const_pool is None`（例如 `_record_candidate` 配对 `RefreshBackend` 与 `_CallAlignedRecord`）时，若 `value` 为非只读数组或 Python 序列，仅执行 **1 次** `_vector(value, self.slots, broadcast=True)` 并设为只读（`data.flags.writeable = False`），再将该只读数组传给两侧，避免重复拷贝与有限性检查。
   - `_verify_package_and_calls` 为 `dag`（`DagBackend`/`CostDag`）和 `inner`（`CountBackend`）构造并传入同一个 `_DagConstantPool(slots, weight_key=None, need_neg_key=frontend_normalize)`，同时传入 `_PairedBackend(recorder, active, const_pool=pool)`。
   - **`export/transformer_package.py` 对称定义域对齐**：将第 54–56 行 `cheb` 分支改写为与 `kernels/poly.py:144-147`（`act_cheb`）一致：
     ```python
     if a['method']=='cheb':
      lo,hi=a['domain']
      a0,c0=2/(hi-lo),-(hi+lo)/(hi-lo)
      u=value*a0 if c0==0.0 else value*a0+c0
      return cheb_eval(b,u,a['coefficients'])
     ```
     消除 `lo == -hi` 时导出包多出一次零平移调用的问题，并保留完整篡改校验语义：若导出包 `model.py` 中任一运算顺序、操作数或常量与预期不符，仍必须准确抛出 `PlanError`。

### 2.3 统一指令带均匀标量压缩与扁平求值器（`plan.py`）

1. **均匀标量压缩（`_extract_recorded_tape`）**：
   - 提取 `constants` 时，对每个 `node.kind == 'constant'` 的数组 `arr = np.asarray(node.data, dtype=np.float64)`：
     - 若 `arr.ndim == 0` 或（`arr.size > 0` 且 `float(arr.min()) == float(arr.max())`），将 `constants[node.id]` 存为 Python `float(arr.flat[0])`；否则保留只读 `float64` 一维数组；
   - `_recorded_value` 与 `_SlotBuffers.evaluate` 原生支持 `constants[key]` 为 `float` 标量或 1D `np.ndarray`（NumPy `np.add`/`np.subtract`/`np.multiply` 对标量参数零拷贝广播，结果与 1D 均匀数组逐位一致）。
2. **扁平整数槽求值器**：
   - 在 `collect_calibration_peaks` 与 `collect_boot_sensitivities` 的内层热循环前，将本遍 `tape` / `dirty_tape` 编译为扁平元组列表 `(op_code, dst_slot, arg0_slot_or_const, arg1_slot_or_const, shift, reuse_arg0, reuse_arg1, free_slots)`，用连续 `list` 按整数槽位存取活缓冲，替代每算子闭包 `def operand` 与 `dict.get`/`pop`；
   - 严格保持 float64 运算顺序与所有输出值不变，与原参考实现差异必须满足 `atol ≤ 1e-12`（实测 `0.0`）。

### 2.4 `calibration_fast.py` 计时拆分与紧致掩码缓存

1. `_Collector.raw_softmax_event` 缓存 `keep` 时，若 `keep` 沿头部/查询维可无损压缩（例如 `keep.ndim == 4` 且所有 head 与 query 行相同，满足 `(keep == keep[:, :1, :1, :]).all()`），仅存 `keep[:, :1, :1, :].copy()`（`np.where(keep, scaled, 0.0)` 广播语义与完整 `keep` **逐位一致**），否则保留原 `keep.copy()`；同步按实际存储字节统计 `cache_bytes`。
2. `collect_transformer_calibration_single_pass` 返回字典补充 `collection_s`（总采集墙钟秒数）；`calibrate_transformer_fast` 返回的 `diagnostics` 补充 `collection_s` 与 `fit_s`（多项式拟合秒数），保留全部既有字段不变。

---

## 三、测试规格（`tests/test_r25b_fast_gen_closeout.py`）

新增 5 项纯合成定向单元测试（`T1–T5`，零外部产物依赖，秒级运行）：

1. **`test_t1_dag_constant_pool_metadata_budget_and_negation`**：
   - 验证 `_DagConstantPool` 在 500 个不同 16,384 槽常量下 `metadata_bytes < 256 KiB`（远小于原 `500 × 128 KiB = 64 MiB`），`vector is None`，`negated(negated(x)) is x`，且 `intern(-v)` 与 `negated(intern(v))` 返回同一 `const_id`；
   - 验证 `IncrementalCostEngine(max_trace_bytes=1 * 2**20)`（极小 1 MiB 预算）在合成 4 层 CNN 与 4 层 Transformer 相邻候选上仍保持 `statement_hits >= 80%`、`cache_bytes < 1 * 2**20`，且与 `plan_program` 输出完全一致。
2. **`test_t2_paired_backend_single_const_validation_and_tamper_guard`**：
   - 在 `_verify_package_and_calls` 上插桩统计 `_DagConstantPool.intern` 与 `_vector` 调用次数，验证每条唯一常量只校验与摘要 **1 次**（不随双后端翻倍），且产出与两遍参考完全相同的 `replay` 报告；
   - 验证篡改导出包一条运算或一条常量时仍准确抛出 `PlanError`。
3. **`test_t3_scalar_compression_and_flat_evaluator_bitwise_exact`**：
   - 构造同时含均匀标量常量与非均匀向量常量的合成 CNN 与 Transformer 程序，校验：
     - `_extract_recorded_tape` 将均匀常量存为 `float`，非均匀常量存为 `np.ndarray`；
     - 扁平求值器下的 `collect_calibration_peaks` 与 `collect_boot_sensitivities` 相对未压缩参考最大绝对差严格 `≤ 1e-12`（实测 `0.0`），且缓冲释放无泄漏。
4. **`test_t4_compact_keep_mask_and_timing_fields`**：
   - 在合成 2 层 Transformer（含 `all` 掩码与 `causal` 掩码）上验证：
     - `all` 掩码触发紧致 `keep` 缓存（`score_cache_bytes` 严格小于完整布尔矩阵）且与完整 `keep` 逐位一致（`0.0`）；
     - `causal` 掩码保留完整二维下三角且逐位一致（`0.0`）；
     - `diagnostics` 包含有限非负的 `collection_s` 与 `fit_s`。
5. **`test_t5_r25b_mac_gate_and_verdict`**：
   - 验证 `r25b_fast_gen_closeout_eval.py` 的门控函数：等价全过且全部提速目标达标判 `R25B_MAC_PASS`，仅部分提速未达标判 `R25B_MAC_PARTIAL`，任一等价失败或 RSS 超 `4 GiB` 判 `R25B_MAC_BLOCKED`。

### 回归要求

- 使用 `/Users/lhohy/.venvs/pt_agent/bin/python` 单线程（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）执行 `test_r25b`（5/5）+ 既有 24 组现役回归（`test_r15b`–`test_r25a`）：
  - 全部零外部产物用例（含 `test_r25b` 5/5、`test_r25a` 5/5、`test_r17a` 8/8，合计 **122/122**）要求 **0 失败、0 报错、0 意外跳过**；
  - 仅允许已标记 `@require(...)` 的 `test_r19d` T4 与 `test_r19e` T6 在历史 `/private/tmp` 扫描件缺失时按预期跳过并显式记录；
  - `git diff --check` 通过。

---

## 四、Mac 实测基准与验收标准（`experiments/r25b_fast_gen_closeout_eval.py`）

### 4.1 真实模型授权资产（全部零确认集／报告集读取）

1. **`ResNet-20`**（`factorized_cyclic`，`q50p25`）：从本机 `vm-archive/2026-11-20/pt_agent_results.tar.gz` 选择性恢复既有授权 `program.ptdsl`、`weights.npz` 与 `u1-cli-.../resnet20/samples/calibration.npz`（23 条授权校准样本）。
2. **`bert-base`（`T=128`，真实 `textattack/bert-base-uncased-SST-2`）**：直接只读使用持久化目录 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2`（`confirm_sample_reads=0, report_sample_reads=0`）：
   - **B1 / B2 / B4**：`pt_agent/bert_base_l0_ffn_ln_s0.ptdsl` + `pt_agent/bert_base_l0_ffn_ln_s0_weights.npz` + `samples/calibration.npz`（取前 16 条授权 SST-2 训练样本 `inputs_embeds` 绑定为 `x`）；
   - **B3**：`pt_agent/bert_base_12layer.ptdsl` + `pt_agent/bert_base_12layer_weights.npz` + `samples/calibration.npz`（取前 12 条授权 SST-2 训练样本，`chunk_size=6`）。
3. **`A1-Qwen2`**（`q50p25`）：从本机 `vm-archive/2026-11-20/pt_agent_results.tar.gz` 选择性恢复既有授权 `A1-qwen-prepare-.../R0/program.ptdsl`、`weights.npz` 与 `calibration.npz`（23 条授权校准样本）。

### 4.2 基准矩阵（单线程 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`，独立子进程 RSS 守卫 `≤ 4 GiB`）

1. **B1 — 轻量常量池增量代价引擎（`full_dag` vs `incremental_summary`）**：
   - 模型：`ResNet-20`、`bert-base` L0 FFN+LN2 s0（`T=128`）、`A1-Qwen2`；每模型 1 基线 + 4 单语句相邻候选；
   - 核对：`boots`/`cuts`/`latency_us`/`op_counts`/`rot_keys` **0 差异**，`cache_bytes < 8 MiB`。
2. **B2 — 统一指令带 + 标量压缩 + 扁平求值 + 去重单遍包验证（`repack_program` 端到端）**：
   - 模型：`ResNet-20`（23 条）、`bert-base` L0 FFN+LN2 s0（`T=128`，16 条）、`A1-Qwen2`（23 条）；
   - 核对：新旧 `refresh_plan.json` 完全一致，独立理想回放误差 `≤ 1e-12`，可自举节点峰值与敏感度误差 `≤ 1e-12`。
3. **B3 — 单遍精确 Transformer 校准（3 遍参考 vs 单遍 `canonical`）**：
   - 模型：**12 层 `bert-base`（`T=128`，12 条样本，`chunk_size=6`）**、`A1-Qwen2`（23 条样本，`chunk_size=23`）；
   - 核对：满足 R25a 修订后的全部精确数学等价判据（`scores`/`shift`/`exp_domain` 与首个 `softmax` 前非线性点差 `0.0`、其余定义域与标量 `≤ 1e-12 + 1e-12*|ref|`、257 点多项式网格求值 `≤ 1e-11 + 1e-11*|ref|`），且要求 `forward_passes == 1`、`fallback_second_pass == False`；
   - **`act_mode='program'` 前向核对口径（2026-12-09 修订，容差保持 `≤ 1e-10 + 1e-10*|ref|` 不放宽）**：
     - 2 层 `A1-Qwen2` 执行整网串联 `act_mode='program'` 前向对照；
     - 12 层 `bert-base` 因 `g2/g9/g10` 存在 `+57.2/+82.9/+132.2` 超大 FFN 激活，三遍参考与单遍在 `bert_compact` 单段 63 阶 GELU 下串联至 `h12` 均会同步域外发散；因此对 12 层 `bert-base` 改按**全 12 层逐层 `act_mode='program'` 前向对照**（以精确校准轨迹的各层输入 $h_0, \dots, h_{11}$ 分别喂入第 $l \in [0, 11]$ 层，逐层校验单遍与三遍校准产物输出满足 `≤ 1e-10 + 1e-10*|ref|`），并显式记录 12 层超大激活 GELU 近似拟合留待 R26a 处理。
4. **B4 — `ModularPipeline` 六段开关一体化验证**：
   - 模型：`ResNet-20` 与 `bert-base` L0 FFN+LN2 s0（`T=128`），校验 `full_dag` 与 `incremental_summary` 产出一致的 `refresh_plan`、发射包与 `pipeline-provenance.json`（含轻量 `cache_bytes < 8 MiB`）。

### 4.3 验收标准与阶段判定

- **硬性等价条件（任一失败判 `R25B_MAC_BLOCKED`）**：
  1. 定向测试 `T1–T5` 5/5 与 24 组零外部产物回归（合计 122/122）0 失败、0 报错、0 意外跳过；
  2. B1/B2/B4 所有模型计划、发射包、计数与回放 `0` 差异；B2 峰值/敏感度/理想回放 `≤ 1e-12`；B3 满足全部数学等价条件且 `forward_passes == 1`、`fallback_second_pass == False`；
  3. 全部单进程峰值 RSS `≤ 4 GiB`；
  4. 确认集与报告集读取、DeepSeek、二进制重编、A800/Slurm、额外下载安装与 Git commit/push/PR 均为 0。
- **阶段提速目标（等价全过且全部达标判 `R25B_MAC_PASS`，仅部分未达标判 `R25B_MAC_PARTIAL`）**：
  1. **B1**：三模型相邻候选平均耗时相对 `full_dag` 提速 **≥ 2.5×**（`ResNet-20` 与 `A1-Qwen2` **≥ 4.0×**），语句缓存命中率 **≥ 80%**，`cache_bytes < 8 MiB`；
  2. **B2**：三模型 `collect_calibration_peaks` 提速 **≥ 1.6×**，`package_verify` 提速 **≥ 1.5×**；`bert-base` L0 FFN+LN2 s0 整包 `repack_program` 提速 **≥ 1.5×**，`ResNet-20` 与 `A1-Qwen2` 整包 `repack_program` 提速 **≥ 1.35×**；
  3. **B3**：12 层 `bert-base`（`T=128`）完整校准提速 **≥ 2.2×**；`A1-Qwen2` 采集阶段（`collection_s`）提速 **≥ 2.2×**（同时汇报完整校准提速比）。

---

## 五、交付与汇报要求

1. 原始汇总写入 `$PT_RESULTS/r25b/mac-summary.json`，并在 `$PT_RESULTS/registry.jsonl` 追加一行登记；
2. 按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；
3. 对话回复“改动文件 + 测试输出 + B1–B4 实测对比 + 与 spec 不一致之处 + 未完成项”，单列正式安全准入为 `NOT_MET`。

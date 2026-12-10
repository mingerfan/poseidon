# R25a：P1 增量摘要代价引擎与离线生成／校准／打包加速

日期：2026-12-07  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置背景：R20d–R23b 已将单卡 A800 在线推理与同构分片模板重绑定推进至 ResNet-20 `2.527 s`、BERT Layer 0 `1.701 s`、BERT-tiny `3.496 s`、A1-Qwen2 全词表 `6.603 s` 及预训练 Qwen2-0.5B Layer 0 模块（注意力 `5.016–5.772 s`，MLP 8 分片模板复用省 66.5% 离线编译）。与此同时，原始明文模型到编译产物的全链冷启动剖面暴露出离线程序生成、校准与 GPU 打包阶段的四项高占比瓶颈：

1. **六段管线中的增量代价引擎仍为占位（`pipeline.py:262`）**：`synthesis.cost_engine='incremental_summary'` 抛出 `NotImplementedError`，且 `regional_lowering.py` 的 `StatementTraces` 仅在 `r14m2` 且 `frozen_approximations is None` 下生效、`ComponentSummaryCache` 写死了 24 层 + 1 头（25 部件），无法通用服务任意 CNN／Transformer 候选搜索与 GPU 原生／S2C-first 档案直连评估（路线图 P1-1 与 P1-5）。
2. **`plan_program` 与 `plan_package` 存在多次冗余全图降层（`plan.py`）**：单次 `repack_program`／`export_package` 在 `plan_program` 内重复执行多遍全图 `lower(...)`（录图、峰值采集、静态周期分析、周期复核、敏感度衰减各降层一遍），随后在 `plan_package` 中又对独立导出包执行两遍 `loaded.runtime.invoke(...)`（先 `record_dag` 校对调用序列，再 `verify` 回放计数与层位）。
3. **校准峰值与敏感度求值的全量归约与堆分配开销（`plan.py`）**：实测 BERT-tiny（72 条校准）与 A1-Qwen2（83 条校准）的 `collect_calibration_peaks` 占 `plan_program` 总耗时的 `55%–64%`，其中 `41%` 耗在向所有中间节点（含占 81%–92% 的非跨切点累加节点）反复调用 `min()`/`max()`，其余耗在每条算子分配新 `(batch, 32768)` float64 缓冲；`collect_boot_sensitivities` 在脏锥求值中同样逐算子分配 `(2, 32768)` 缓冲并拼接整条输出向量。
4. **Transformer 明文校准重复执行 3 遍全网前向（`transformer_tensor.py` 与 R22a/R22b 校准流程）**：现有校准对全部样本执行 3 遍独立 `act_mode='exact'` 前向（依次采集 norm/act、原始注意力分值、平移后行和），在 1,000 条 SST-2 样本上对应 3,000 次全网前向；实则单遍前向即可同步记录原始掩码分值并在内存内毫秒级算出 `steps` 与行和区间。

本轮严格停留在**纯 Agent 离线层（仅 Mac 执行，零 A800 GPU 步骤、零底层库／编译器／配置档案改动、零二进制重编、零 DeepSeek 调用）**，一次性落地四项通用、模型中立且与既有产物精确等价的加速机制：

1. **通用增量摘要代价引擎（`incremental_cost.py` + `backends/dag.py` + `pipeline.py`）**：支持任意 CNN／Transformer PT-DSL 程序及 CPU／GPU 原生／S2C-first 档案，按语句语义缓存 `CompactStatementTrace` 与 `StatementSummary`；解除 `pipeline.py:262` 的 `NotImplementedError`，接入 `C4RefreshComponent` 与 `ModularPipeline`，相邻候选修改 1 条非线性语句时免除其余语句重新降层，与 `full_dag` 产出逐项一致的 `boots`、`cuts`、`latency_us`、`substitutions`、`op_counts` 与 `rot_keys`。
2. **统一单次录制指令带与单遍独立包验证（`plan.py`）**：在 `plan_program` 内录图时一次提取 `_CallAlignedRecord` 指令带与布局静态周期提示，供 `collect_calibration_peaks`、`collect_static_periods`、周期复核与 `_apply_sensitivity_attenuation` 共用，消除 4 次冗余全图 `lower(...)`；在 `plan_package` 内将独立包的调用序列核对与 `RefreshBackend(policy='plan')` 回放合并为 1 次独立 `loaded.runtime.invoke(...)`，保持同等级独立校验同时将包验证耗时减半。
3. **可自举节点定向峰值统计与缓冲池复用（`plan.py`）**：为 `collect_calibration_peaks` 增加可选 `observe_nodes` 与 `recorded_tape` 参数，在 `plan_program` 调用处仅对跨阶段切点节点与输出节点（约 8%–19%）执行 `min`/`max` 归约，并在峰值采集与 `collect_boot_sensitivities` 中引入按 `last_use` 回收的就地写回（`out=buf`）与有界空闲缓冲池，维持 float64 精确一致（默认 `observe_nodes=None` 保持全部既有单测零回归）。
4. **单遍精确 Transformer 校准（`calibration_fast.py` + `transformer_tensor.py`）**：在 `transformer_tensor.run` 增加 3 行可选原始分值观测钩子 `raw_softmax_event`，新增 `calibration_fast.collect_transformer_calibration_single_pass`，在统一规范精确轨迹（`shift=0.0, steps=0, inv_scale=1.0`）上单遍前向同步获取 norm/act 范围、原始分值范围、动态/固定 `steps` 及精确行和范围，相对 3 遍校准提速约 2.5×–3×，满足 `AGENTS.md` 精确数学等价容差（`scores`/`shift`/`exp_domain` 差 `0.0`，跨层定义域与标量 `≤ 1e-12 + 1e-12*|ref|`）。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/backends/dag.py`
2. `DSL/DSL_agent/scripts/pt_agent/plan.py`
3. `DSL/DSL_agent/scripts/pt_agent/pipeline.py`
4. `DSL/DSL_agent/scripts/pt_agent/transformer_tensor.py`
5. `DSL/DSL_agent/scripts/pt_agent/tests/test_r17a_modular_pipeline.py`（仅机械更新 `test_t8_model_neutral_and_unimplemented_cost_engine` 中原 `NotImplementedError` 占位断言，保留模型中立性断言并验证 `incremental_summary` 与 `full_dag` 一致）
6. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/incremental_cost.py`
2. `DSL/DSL_agent/scripts/pt_agent/calibration_fast.py`
3. `DSL/DSL_agent/scripts/pt_agent/experiments/r25a_incremental_cost_and_fast_gen_eval.py`
4. `DSL/DSL_agent/scripts/pt_agent/tests/test_r25a_incremental_cost_and_fast_gen.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`runners/`、`compiler_profiles/`、`kernels/`、`lower.py`、`stage_plan.py`、`export/`、`pipeline_config.py` 及除上述 `test_r17a_modular_pipeline.py` T8 外的任何既有测试和实验脚本。
- `pipeline.py`、`pipeline_config.py`、`incremental_cost.py` 与 `calibration_fast.py` 必须保持**模型中立**，禁止出现 `resnet`、`\bbert\b`、`qwen2` 等模型硬编码标识符（`test_r17a` T8 正则校验持续生效）。
- 禁止改动任何数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；本轮不执行真密文运行，正式安全准入保持单列报告 `NOT_MET`。
- 禁止读取确认集与报告集（CIFAR `test[0:8999]`、SST-2 `2000..3871`、Qwen 确认／报告分片）；禁止使用随机输入做校准或模型级评测。
- 禁止调用 DeepSeek API、禁止新建或取消 Slurm 作业、禁止访问远程 A800、禁止二进制重编、禁止安装／下载外部包或权重、禁止修改网络配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程峰值 RSS 必须 `≤ 4 GiB`；全部产物、基准报告与日志写入 `$PT_RESULTS/r25a/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 `DagBackend.replay_compact_trace`：`backends/dag.py`

为使增量语句缓存同时覆盖 CNN（`frontend_normalize=False`，使用 `DagBackend`）与 Transformer（`frontend_normalize=True`，使用 `CostDag`），在 `DagBackend` 新增：

```python
def replay_compact_trace(self, recorder, trace, inputs, const_pool):
```

规格要求：
1. 与 `CostDag.replay_compact_trace` 保持完全一致的签名与返回形态 `(result, layout)`；接收 `CompactStatementTrace`（来自 `regional_lowering.py`）、`inputs: list[RValue]` 与 `const_pool: list[_Constant]`。
2. 按 `trace.op_codes` 逐事件回放（每 1024 步调用 `check_deadline()`）：
   - `CONST`：按 `const_pool[a]` 调用 `self._pooled_plain(const_pool[a])`（若 `DagBackend` 未定义 `_pooled_plain`，新增最小实现：沿用 `self._constants` 按 `item.plain_key` 命名 `k{len}`, 返回 `_Plain(self, item.vector, named.name, pool_item=item)`；同步在 `DagBackend.__init__` 接受可选 `const_pool=None` 并设置 `self.const_pool = self.shared_state = const_pool`，覆写 `const(self, vec)` 在 `const_pool is not None` 时先调用 `const_pool.intern(vec)`）；
   - `STAGE`：调用 `recorder.stage(trace.stages[a])`；
   - `ROT` / `NEG`：对 `left` 调用 `self._apply(kind, left, None, step=b if code == ROT else None)`；
   - `ADD` / `SUB` / `MUL`：按 `left_kind`/`right_kind` 解析操作数（含 `trace.scalars`），确定 `kind`（`mul_cp`/`mul_cc`/`add`/`sub`），调用 `self._apply(kind, left, right)`；
   - 若 `not getattr(recorder, '_depth_only', False)`，按 `RefreshBackend` 的录制格式向 `recorder.calls` 追加 `(operands, result.nid, ())` 并递增 `recorder._seq`。
3. 末尾按 `trace.output` 包装输出为 `RValue(recorder, values[slot], None)`，保持输入别名与多密文列表形态一致。
4. 既有 `DagBackend(slots)` 默认参数（`const_pool=None`）与所有行为保持完全不变。

---

### 2.2 通用增量摘要代价引擎：`incremental_cost.py`

新增模型中立模块 `DSL/DSL_agent/scripts/pt_agent/incremental_cost.py`，提供以下公开数据结构与类：

```python
@dataclass(frozen=True)
class StatementSummary:
    op_kind: str
    op_counts: tuple[tuple[str, int], ...]
    rot_steps: tuple[int, ...]
    mul_depth: int
    const_count: int
    event_count: int
    trace_bytes: int


@dataclass(frozen=True)
class IncrementalStats:
    statement_hits: int
    statement_misses: int
    bypassed_statements: int
    reused_events: int
    total_events: int
    lower_s: float
    dp_s: float
    candidates_s: float
    total_s: float
    cache_entries: int
    cache_bytes: int


class IncrementalCostEngine:
    def __init__(self, *, max_trace_bytes: int = 256 * 2**20, max_entries: int = 2048): ...

    def clear(self) -> None: ...

    def evaluate_program(
        self,
        program,
        weights,
        *,
        profile: str = 'qwen48',
        frontend_normalize: bool | None = None,
        frozen_approximations: dict | None = None,
        calibration_inputs=None,
        calibration_peaks=None,
        boot_range_cap: float | None = None,
        atten_noise_weight: float = 0.0,
        conv_schedule: str = 'standard',
        boot_atten_mode: str = 'pow2',
        latency_model: str = 'profile',
    ) -> tuple[dict, object, object, IncrementalStats]: ...

    def summarize_program(
        self,
        program,
        weights,
        *,
        profile: str = 'qwen48',
        frontend_normalize: bool | None = None,
        frozen_approximations: dict | None = None,
        conv_schedule: str = 'standard',
    ) -> dict: ...
```

核心实现规格：
1. **权重身份与常量池**：
   - 使用内部独立的任务级 `TaskConstantPool`（复刻或封装 `regional_lowering.TaskConstantPool` 语义，无需依赖 `SearchBudget(schedule='r14m2')`），按 `(slots, weight_identity)` 分池；
   - 若调用方传入可写 `np.ndarray` 权重，引擎在单次调用内构建只读视图字典（`v.view(); view.flags.writeable = False` 仅用于只读安全；跨调用复用的缓存键采用内容摘要或 `immutable_weight_key`：对已只读权重直接使用 `immutable_weight_key(weights)`，对可写权重不跨调用复用含权重的语句缓存，防止权重就地修改引发脏命中）。
2. **语句级缓存键与切片**：
   - 覆盖所有 `regional_lowering.SIMPLE | {'matmul', 'gelu', 'pack', 'slice', 'pad', 'batchnorm'}` 中适合语句级录制的算子（对于触发 `input_bn` 跨语句前折的 `conv2d`/`linear`/`batchnorm` 对，沿用 `StatementTraces` 规则直接旁路录制，记入 `bypassed_statements`）；
   - 对每条语句 `op`，从 `frozen_approximations` 中提取与其相关的最小切片 `approx_slice`：即所有键为 `op.outputs[0]` 或以 `f'{op.outputs[0]}::'` 开头的条目（经 `_key(...)` 规范化）；
   - 语句缓存键为：
     ```python
     stmt_key = (
         slots,
         bool(frontend_normalize),
         conv_schedule,
         weight_key if depends_on_weights else None,
         op.kind,
         _key(op.attrs),
         approx_slice,
         input_interface,  # (layout, is_list, input_positions) 复用 regional_lowering._interface
     )
     ```
   - 注意：`stmt_key` **不包含 `op.id` 和 `op.region`**。回放 `CompactStatementTrace` 时，当前 `backend.op_context = op.id` 会将新生成的节点与 `recorder.node_stage` 标注为当前语句的 `op.id`，保证同一程序内的同构语句及跨候选的未改语句均能命中且生成与全量 `lower()` 逐节点等价的 DAG 与 `recorder.calls`。
3. **轻量局部 `lower` 集成（不修改 `lower.py`）**：
   - `lower.py:149-153` 仅在 `current_search()` 返回活跃 `budget` 且 `budget.reuse` 且 `frozen_approximations is None` 时启用 `StatementTraces`；为了遵守"禁止修改 `lower.py`"的红线，同时支持 `frozen_approximations is not None` 与任意 `ModularPipeline` 调用，采用以下无入侵机制：
     - 当 `frozen_approximations is None` 且权重只读时，可直接使用引擎自备轻量 `SearchBudget` 上下文或直接复用 `lower.py`；
     - 更通用、统一的方案：**在 `incremental_cost.py` 中提供只读复用 `lower.py` 单语句逻辑的薄驱动 `_lower_with_statement_cache(program, weights, recorder, engine, ...)`**（或按 `program.ops` 逐语句委托：未命中时构造仅包含当前语句的局部环境并复用 `lower.py` 内公开函数 `_pack_layout`、`_act_block`、`transformer_lower.dispatch`、`kernels.*` 执行单条语句降层并由 `_Capture` 录制 `CompactStatementTrace` 与 `StatementSummary`；命中时直接调用 `inner.replay_compact_trace(recorder, trace, arguments, constants)`）；
     - 约束：`_lower_with_statement_cache` 在**任何**不受支持的边界情况（例如 `conv2d` 后接 `batchnorm` 前折或 `_Capture.failed`）下必须无条件回退到直接单语句执行或全量 `lower(...)`，且必须通过 T1 的**严格等价检验**（生成的 `inner.kind`、`inner.args`、`recorder.calls`、`placement.boots`、`placement.cuts`、`placement.latency_us`、`plan['substitutions']` 与 `plan_program` 逐项一致）。
4. **LRU 内存控制**：
   - 缓存总字节数严格受 `max_trace_bytes`（默认 `256 MiB`）与 `max_entries`（默认 `2048`）双上限约束，超限时按 LRU 驱逐最旧条目，避免多候选循环下 Mac RSS 逼近 `4 GiB`。
5. **与 `plan_program` 的精确衔接**：
   - `evaluate_program` 完成增量录图（产出 `(inner, recorder)`）后，复用 `plan.py` 中共享的放置搜索与计划表达主干（`_choose_placement`、`express`、`_merge` 以及可选峰值／周期／敏感度流程），保证 `incremental_summary` 与 `full_dag` 使用**同一份放置算法与代价模型**，支持全部档案（`qwen48`、`poseidon_gpu8192`、`poseidon_gpu8192_native`、`poseidon_gpu32768_s2c`、`poseidon_gpu32768_s2c_q50p25`）。
6. **`summarize_program` 聚合接口**：
   - 返回当前程序按语句摘要聚合的字典：`dict(op_counts=..., rot_keys=..., max_mul_depth=..., statement_count=..., statement_hits=..., statement_misses=..., summaries=[...])`，供快速筛选或测试校验使用。

---

### 2.3 接入 `ModularPipeline`：`pipeline.py`

1. 在 `ModularPipeline.__init__(self, config: PipelineConfig, *, cost_engine=None)` 中接受可选 `cost_engine` 参数（默认 `None`；当 `config.synthesis.cost_engine == 'incremental_summary'` 且未显式传入时，在 `ModularPipeline` 实例上惰性创建一个 `IncrementalCostEngine()` 并在该管线实例的多次 `run(...)` 调用间复用）。
2. 在 `C4RefreshComponent.run(self, config, contract, weights, calibration_inputs, *, cost_engine=None)` 中：
   - **删除**原第 262–263 行的 `raise NotImplementedError('incremental_summary cost engine is scheduled for R17b')`；
   - 当 `config.synthesis.cost_engine == 'incremental_summary'` 时：
     - 使用传入的 `cost_engine`（若为 `None` 则新建一个临时 `IncrementalCostEngine()`）；
     - 调用 `engine.evaluate_program(program, weights, profile=profile, frozen_approximations=contract.approximations, calibration_inputs=calibration, boot_range_cap=cap)`；
     - 将 `asdict(inc_stats)` 写入 `plan['incremental_cost']`（不影响既有键 `boots`、`cuts`、`substitutions`、`outputs`、`boot_atten_k`、`fused_atten_mask_sites`）；
   - 当 `config.synthesis.cost_engine == 'full_dag'` 时保持原有 `plan_program(...)` 路径完全不变。
3. 严禁在 `pipeline.py` 中写入任何模型专有名称（保持 `test_r17a` T8 的模型中立性断言通过）。

---

### 2.4 单次录制指令带、定向峰值、缓冲池与单遍包验证：`plan.py`

保持所有既有公开函数签名与默认参数向后兼容，仅增加**可选关键字参数**与内部加速：

1. **增强 `_CallAlignedRecord`（记录静态周期提示）**：
   - 在 `_CallAlignedRecord.__init__` 新增 `self.layout_periods: dict[int, int] = {}`；
   - 新增 `observe_layout(self, value, layout)`：复用 `_PeriodBackend.observe_layout` 的完全相同规则（`MultiMuxLayout` 取各块 `block.p`，`MuxLayout` 取 `layout.p`，其余取 `1`），将每个 `item.nid -> period` 写入 `self.layout_periods`；
   - 提供轻量不可变容器 `_RecordedTape(slots, constants, tape, last_use, call_nids, output_nids, layout_periods)` 与构造函数 `_extract_recorded_tape(recorded)`，在提取完成后立即清理 `recorded.nodes` / `_inputs` / `_outputs` 以释放循环引用与内存。
2. **新增 `_bootable_nodes(inner, recorder) -> frozenset[int]`**：
   - 仅当 `stage_plan.labels(inner, recorder)` 可用时，计算跨阶段标签边界的节点集合 `{nid for nid in range(n) if li[nid] >= 0 and last_lbl[nid] > li[nid]}`，并入全部输出节点 `inner._outputs` 及可自举 `neg` 节点的源操作数节点；
   - 若同时启用 `depth-dp` 备选（无 `node_peaks` 的预跑或全量检查），若 `depth_placement` 可得则再并入其 `boot_nodes`；若 `labels(...)` 抛 `StageOrderError`，返回 `None`（自动回退到全节点观测）。
3. **优化 `collect_calibration_peaks(..., observe_nodes=None, recorded_tape=None)`**：
   - 新增两个可选关键字参数：`observe_nodes: set[int] | frozenset[int] | None = None`、`recorded_tape: _RecordedTape | None = None`；默认均为 `None`（100% 兼容既有调用与 `test_r21a` T1）。
   - 当 `recorded_tape is None` 时沿用 `_CallAlignedRecord` 执行 1 次 `lower(...)` 并提取 `_RecordedTape`；当传入 `recorded_tape` 时**跳过 `lower(...)`** 直接复用 `recorded_tape`！
   - 当 `observe_nodes is not None` 时，构造 `nid_to_seqs` 仅纳入映射到 `observe_nodes` 的调用序号（跳过 80%–92% 非跨切点中间节点的 `min()`/`max()` 归约）；`checks_by_nid` 始终完整保留。
   - 求值循环引入**就地写回（`out=buf`）与有界空闲缓冲池**（每块形状最多保留 64 块 float64 数组）：
     - 对 `add`、`sub`、`mul`、`negate`，若输入缓冲属于当前块内已分配且 `last_use[arg] == nid`（该操作数在此节点死亡且非共享输入/常量），直接作为 `out=` 目标就地写回；否则优先从空闲池弹出同形缓冲传入 `out=`；
     - 对 `rotate`（`shift != 0`），从空闲池弹出同形缓冲并通过切片拷贝 `out[:, :-shift] = v0[:, shift:]`、`out[:, -shift:] = v0[:, :shift]` 完成，零临时拼接分配；
     - 死亡缓冲在 `last_use.get(arg) == nid` 且未作为本次输出复用时退回空闲池；整批完成后清空空闲池。
   - 保持 `np.errstate(over='raise', invalid='raise')`、`BackendError`、静态周期 `PlanError` 与 `extra` 取反节点传播语义与原实现完全一致。
4. **优化 `collect_static_periods(..., recorded_tape=None)`**：
   - 新增可选参数 `recorded_tape: _RecordedTape | None = None`；
   - 当传入 `recorded_tape` 时**不重新调用 `lower(...)`**，直接按 `recorded_tape.constants` 计算各常量向量周期（与 `_PeriodBackend.const` 完全相同的折半 `np.array_equal` 规则），顺序遍历 `recorded_tape.tape` 传播 `min(left_period, right_period)` 并在每个 `nid in recorded_tape.layout_periods` 处覆写布局周期，最后按 `recorded_tape.call_nids` 映射回 `inner` 节点（含 `extra_negs` 传播），结果与 `_PeriodBackend` 逐元素完全相等。
5. **优化 `collect_boot_sensitivities` 与 `_apply_sensitivity_attenuation(..., recorded_tape=None)`**：
   - 在 `collect_boot_sensitivities` 内部保持 100% 相同有限差分公式与 `atol=1e-12` 精确语义（`test_r21a` T2 零改动全通过），引入三项零语义变更优化：
     1. 脏锥前向求值引入 `(2, slots)` 形状的有界空闲缓冲池与死亡操作数就地写回（`out=buf`），`rotate` 使用切片拷贝进池化缓冲；
     2. 末尾相对 L2 计算直接按输出节点累加 `sum(float(np.dot(diff, diff)))` 再开方，避免每个 Boot 锥调用 `np.concatenate` 分配大数组；
   - 在 `_apply_sensitivity_attenuation` 新增可选 `recorded_tape: _RecordedTape | None = None`：
     - 当传入 `recorded_tape` 时，实现内部辅助 `_splice_planned_boots_into_tape(recorded_tape, plan)`，按 `plan['substitutions']` 与 `plan['outputs']` 在已录制指令带中精确插入 `bootstrap` 节点并重绑定对应调用操作数与输出，直接送入 `collect_boot_sensitivities`（消除该阶段整次 `lower(...)`）；若 `recorded_tape is None` 则沿用原 `_FastRecord` + `RefreshBackend(policy='plan')` 路径。
6. **在 `plan_program` 中串联统一指令带**：
   - 当 `calibration_inputs is not None` 或 `boot_atten_mode in ('xavg_int', 'xavg_sens')` 时，仅执行 1 次 `_CallAlignedRecord` 降层提取 `shared_tape`；
   - 依次将其传入 `collect_calibration_peaks(..., observe_nodes=bootable, recorded_tape=shared_tape)`、`collect_static_periods(..., recorded_tape=shared_tape)`、周期复核 `collect_calibration_peaks(..., period_checks=checks, recorded_tape=shared_tape)`（仅检查 `checks` 节点，无需再算全图峰值）以及 `_apply_sensitivity_attenuation(..., recorded_tape=shared_tape)`；
   - 完成后立即清空 `shared_tape` 释放常量与数组引用（避免与后续 `plan_package` 叠加推高峰值 RSS）。
7. **单遍独立包验证（`plan_package`）**：
   - 在 `plan.py` 中新增内部辅助 `_verify_package_and_calls(run, slots, plan, expected_calls, expected_outputs, *, frontend_normalize, profile)`：
     - 构造薄包装后端，在**单次** `loaded.runtime.invoke(...)` 中同时维护：
       (a) 与 `record_dag` 相同的未自举 `CostDag`/`DagBackend` 节点编号与调用序列（逐条生成 `(operands, result, extra)` 并在末尾核对 `actual_calls == expected_calls` 与 `actual_outputs == expected_outputs`，任何差异抛 `PlanError("The package's call sequence differs from pt_agent's lowering")`）；
       (b) 与 `verify(...)` 相同的 `CountBackend` + `RefreshBackend(policy='plan', plan=plan)` 回放统计（返回与 `verify(...)` 字段逐项一致的 `plan['replay']` 字典）；
     - 在 `plan_package`（`program-plan` 分支）中用该单遍函数替代原本连续两次调用 `record_dag(run, ...)` 和 `verify(run, ...)`，保持 100% 独立的导出包验证，消除第 2 次全包 `invoke`。

---

### 2.5 单遍精确 Transformer 校准：`transformer_tensor.py` 与 `calibration_fast.py`

1. **`transformer_tensor.py` 最小只读观测扩展（仅 4 行）**：
   - 在 `op.kind == 'softmax'` 分支计算完 `keep` 之后、`shifted = ...` 之前，若 `observer is not None` 且存在 `raw_cb = getattr(observer, 'raw_softmax_event', None)`，调用 `raw_cb(op.id, x, keep)`；
   - 未定义 `raw_softmax_event` 的既有 observer 完全不受影响。
2. **新增 `calibration_fast.py`（模型中立单遍校准引擎）**：
   提供公开函数：
   ```python
   def collect_transformer_calibration_single_pass(
       program,
       weights,
       calibration_inputs: dict[str, np.ndarray],
       *,
       chunk_size: int = 100,
       softmax_steps: int | Callable[[object, float, float], int] = 2,
       max_cached_score_bytes: int = 256 * 2**20,
   ) -> dict:
   ```
   算法步骤：
   - 校验 `chunk_size > 0` 与 `calibration_inputs` 非空、有限、样本数对齐；
   - 将程序内全部 `softmax` 算子统一覆写为规范精确形式 `canonical`（`shift=0.0, steps=0, inv_scale=1.0`，与既有 R22a/R22b 第 2 遍一致，消除原始程序残留 `shift`/`steps` 对单遍采集轨迹的依赖）；
   - 仅在 `canonical` 上执行 **1 遍** 分块前向 `transformer_tensor.run(canonical, weights, batch, act_mode='exact', observer=collector)`：
     - 通过 `sample_event` 记录每个 `layernorm`/`rmsnorm`（`rsqrt`）与 `act` 的 `(minimum, maximum)`；
     - 通过 `raw_softmax_event(op_id, x, keep)` 记录每个 `softmax` 原始掩码分值 `x[keep]` 的全局 `(score_min, score_max)`；若累计缓存字节不超过 `max_cached_score_bytes`，将 `(x, keep)` 以紧致形式缓存（`x` 存 `float64`，`keep` 存 `bool`；超出内存预算时自动回退为在同一个 `canonical` 上再跑一遍仅计算行和的轻观测，`forward_passes=2`、`fallback_second_pass=True`，确保 Mac RSS 严守 `≤ 4 GiB` 且与内存缓存单遍结果逐位一致）；
   - 单遍前向结束后，对每个 `softmax` 算子：
     - 确定 `shift = score_max`、`steps = softmax_steps(op, score_min, score_max)`（若为 `int` 直接取该整数）；
     - 遍历该算子缓存的分块 `(x_chunk, keep_chunk)`（或回退路径在 `canonical` 的第 2 遍中直接按同一公式流式累加），计算：
       ```python
       scaled = (x_chunk - shift) * (2.0 ** (-steps))
       row_sums = (np.exp(np.where(keep_chunk, scaled, 0.0)) * keep_chunk).sum(axis=-1, keepdims=True)
       ```
       统计全局 `(row_min, row_max)`；
     - 校验 `score_max > score_min` 与 `0 < row_min <= row_max`（否则抛 `ValueError`）；
   - 返回结构化字典：
     ```python
     {
         'nonlinear': {point_name: {'minimum': lo, 'maximum': hi}, ...},
         'softmax': {
             op.outputs[0]: {
                 'scores': (score_min, score_max),
                 'steps': steps,
                 'shift': shift,
                 'row_sums': (row_min, row_max),
             },
             ...
         },
         'forward_passes': 2 if used_fallback else 1,
         'chunks_run': num_chunks * (2 if used_fallback else 1),
         'score_cache_bytes': total_cached_bytes,
         'fallback_second_pass': used_fallback,
     }
     ```
   - 另提供统一辅助函数 `calibrate_transformer_fast(program, weights, calibration_inputs, *, policy='bert_compact' | 'qwen_dynamic', chunk_size=100, **margins)`，以单遍采集结果直接生成与既有 `calibrate_full_transformer_program`（R22a）和 `calibrate_qwen_program`（R22b）结构一致、数值满足下文精确数学等价判据的 `(calibrated_program, frozen_table, diagnostics)`，供 R25a 评测脚本与后续冷启动直接调用。
   - **多层浮点差异与等价回退口径说明（2026-12-07 修订）**：既有 3 遍参考中，第 1 遍沿用程序初始 `steps`、第 2 遍使用 `steps=0`、第 3 遍使用 `steps=n`；在 `≥ 2` 层 Transformer 上，上游 `softmax` 执行 `0` 次与 `k` 次平方归一化数学等价，在 IEEE-754 float64 下对下游层引入约 `1e-15`–`1e-13` 舍入差。因此规范单遍统一采用 `canonical`（`shift=0.0, steps=0, inv_scale=1.0`），确保：
     1. 全部 `softmax` 的 `steps` 严格相等，且 `scores`、`shift`、`exp_domain` 与 3 遍参考第 2 遍 **0.0 逐位一致**；位于程序中**首个 `softmax` 之前**（拓扑序早于第一个 `softmax` 算子）的非线性点与参考 **0.0 逐位一致**；
     2. 位于程序中**首个 `softmax` 之后**（含同层注意力之后的 `layernorm`/`rmsnorm`/`act` 及后续各层）的全部非线性点定义域与标量（`rsqrt_domain`、`act_domain`、`inv_scale`、`inv_domain`、`row_sums`）相对 3 遍参考满足数学容差 `|a - b| <= 1e-12 + 1e-12 * |b|`；
     3. `frozen_table` 全部近似点元信息（方法、阶数、迭代次数）完全一致，在公共定义域 257 点均匀网格上的多项式求值相对 3 遍参考满足 `<= 1e-11 + 1e-11 * |ref|`，且校准后程序在 `act_mode='program'` 下的前向输出相对 3 遍参考满足 `<= 1e-10 + 1e-10 * |ref|`（同步记录 `max_coeff_abs_diff` 供诊断）；
     4. 低内存回退（`fallback_second_pass=True`）与正常单遍在全部字段及 `frozen_table` 系数上 **0.0 逐位一致**；回退路径只用于 T4 低内存等价测试，**不计入** B3 单遍提速通过（B3 要求 `forward_passes == 1` 且 `fallback_second_pass == False`）。

---

## 三、测试规格（`tests/test_r25a_incremental_cost_and_fast_gen.py`）

新增 5 项定向单元测试（`T1–T5`），全部使用合成微模型与确定性输入（零外部产物依赖，可在纯 Mac 环境下秒级运行）：

1. **`test_t1_incremental_cost_engine_exact_and_adjacent_hit`**：
   - 构造两类合成程序：(a) 含 3 层 `conv2d + act` 的 CNN（`frontend_normalize=False`、`DagBackend`）；(b) 含 2 层 `layernorm + matmul + softmax + linear + act` 的多令牌 Transformer（`frontend_normalize=True`、`CostDag`），测试覆盖 `qwen48` 与 `poseidon_gpu32768_s2c_q50p25`（含 `frozen_approximations`）；
   - 校验冷启动下 `IncrementalCostEngine.evaluate_program` 与 `plan_program` 的 `boots`、`cuts`、`substitutions`、`outputs`、`latency_us`（`atol=1e-9`）、`op_counts`、`rot_keys` **完全一致**；
   - 修改其中 1 条 `act` 或 `softmax` 语句的阶数构成相邻候选再次调用，校验：
     - 输出与 `plan_program` **完全一致**；
     - `stats.statement_hits > 0`、`stats.statement_misses <= 2`、`stats.reused_events > 0`；
   - 校验 `summarize_program` 的 `op_counts` 与 `rot_keys` 与 `CountBackend` 一致；校验可写权重被原地修改后不发生脏缓存命中。
2. **`test_t2_modular_pipeline_incremental_summary_and_neutrality`**：
   - 使用 `PipelineConfig.default().with_overrides(['synthesis.cost_engine=incremental_summary'])` 在 `ModularPipeline` 上执行 `start_from='refresh', stop_after='refresh'`，校验不再抛 `NotImplementedError`，返回 `RefreshContract` 与 `full_dag` 逐项一致（`boots`、`cuts`、`boot_atten_k`），且 `refresh_plan['incremental_cost']` 记录了统计信息；
   - 同一 `ModularPipeline` 实例连续运行两个相邻候选时，第 2 次运行出现 `statement_hits > 0`；
   - 校验 `pipeline.py`、`pipeline_config.py`、`incremental_cost.py`、`calibration_fast.py` 均不含 `resnet`、`\bbert\b`、`qwen2`（忽略大小写）。
3. **`test_t3_unified_tape_peaks_periods_sensitivity_and_single_pass_package`**：
   - 在合成 CNN（`period > 1`）与合成多令牌 Transformer（`period == 1`）上校验：
     - `collect_calibration_peaks` 默认（`observe_nodes=None`）与 `_calibration_reference` 在全部节点上 `atol=1e-12` 一致；
     - `observe_nodes=bootable` 时全部可自举节点峰值误差 `0.0`，`_choose_placement` 产出完全相同的 `Placement`；
     - `collect_static_periods(..., recorded_tape=tape)` 与 `_PeriodBackend` 逐元素完全相等，且周期越界样本仍抛 `PlanError`；
     - `collect_boot_sensitivities` 与 `_sensitivity_reference` 在所有 Boot 站 `atol=1e-12` 一致；
     - `_apply_sensitivity_attenuation(..., recorded_tape=tape)` 与原路径产出完全一致的 `boot_atten_factors`、`boot_atten_k`、`boot_xavg_p` 与 `boot_sensitivities`（`atol=1e-12`）；
     - `repack_program`（经单遍 `plan_package`）产出与原路径完全一致的 `refresh_plan.json`（`boots`、`cuts`、`substitutions`、`boot_atten_factors`、`replay`），且手工篡改导出包 `model.py` 中一条运算后单遍校验仍准确抛出 `PlanError`。
4. **`test_t4_single_pass_transformer_calibration_equivalence`**：
   - 在合成 2 层 Transformer（覆盖 BERT 固定 `steps=2`、Qwen 动态 `steps` + RMSNorm，以及上游初始 `steps=8` 的压力夹具）上对照 3 遍校准参考（`calibrate_full_transformer_program` / `calibrate_qwen_program`）与单遍 `calibrate_transformer_fast`：
     - 校验 `forward_passes == 1` 且 `fallback_second_pass == False`（调用 `transformer_tensor.run` 次数严格等于分块数）；
     - 校验全部 `softmax` 的 `steps` 严格相等，`scores`、`shift`、`exp_domain` 以及拓扑序早于首个 `softmax` 的非线性点差值均为 `0.0`；全部 `rsqrt_domain`、`act_domain`、`inv_scale`、`inv_domain`、`row_sums`（含首层 `softmax` 之后的 `act`/`norm` 与下游各层）满足 `|a - b| <= 1e-12 + 1e-12 * |b|`；
     - 校验 `frozen_table` 全部近似点元信息一致、公共定义域 257 点网格多项式求值差 `<= 1e-11 + 1e-11 * |ref|`，且校准后程序在 `act_mode='program'` 下前向输出差 `<= 1e-10 + 1e-10 * |ref|`；
     - 校验设置极小 `max_cached_score_bytes=1` 触发自动低内存回退时，`forward_passes == 2`、`fallback_second_pass == True`，且全部字段与 `frozen_table` 系数相对正常单遍差值严格为 `0.0`。
5. **`test_t5_r25a_mac_gate_and_verdict`**：
   - 验证 `experiments/r25a_incremental_cost_and_fast_gen_eval.py` 的门控与判定函数（`mac_gate`、`stage_verdict`）：全部等价断言与提速目标通过时判 `R25A_MAC_PASS`，任一提速未达标但全部等价通过时判 `R25A_MAC_PARTIAL`，任一等价断言失败或 RSS 超 `4 GiB` 时判 `R25A_MAC_BLOCKED`。

### 既有测试机械更新与全量现役回归

- 更新 `tests/test_r17a_modular_pipeline.py` 中 `test_t8_model_neutral_and_unimplemented_cost_engine`（仅更新第 197–201 行的 `NotImplementedError` 断言，改为断言 `incremental_summary` 与 `full_dag` 产出相同 `boots`、`cuts`、`boot_atten_k`，保持模型中立性断言不变）。
- 使用仓库外持久化 Python 3.12 环境（`~/.venvs/pt_agent`，含 `numpy`、`scipy` 及用户 2026-12-09 批准安装的 CPU 版 `torch`）执行本轮 `test_r25a_incremental_cost_and_fast_gen.py`（5/5）及全部 23 组既有现役回归（`test_r15b`、`test_r16a`、`test_r17a`、`test_r18a`、`test_r19a`–`test_r19f`、`test_r20a`–`test_r20e`、`test_r21a`、`test_r22a`–`test_r22d`、`test_r23a`–`test_r23b`、`test_r24a`）：
  - 全部零外部产物用例（含 `test_r25a` 5/5、`test_r17a` 8/8、`test_r19d` T1–T3/T5、`test_r19e` T1–T5，合计 **117/117**）要求 **0 失败、0 报错、0 意外跳过**；
  - 依赖历史 `/private/tmp` 扫描件且已由 `pt_agent/tests/_artifacts.py` 标记 `@require(...)` 的两项外部产物用例（`test_r19d` T4 `RealSweepTest.test_t4_real_q43_peak_optimum` 与 `test_r19e` T6 `SelectionTests.test_t6_exact_relmax_and_candidate_selection`）在 `/private/tmp` 历史文件已清理时按预期跳过并显式记录，不阻断本轮 Mac 验收；
  - `git diff --check` 通过。

---

## 四、Mac 实测基准与验收标准（`experiments/r25a_incremental_cost_and_fast_gen_eval.py`）

在 Mac 上使用只读既有授权校准产物（禁止读取任何确认集／报告集）执行四组端到端对比基准，并将全部原始计时、等价核对与内存峰值写入 `$PT_RESULTS/r25a/mac-summary.json` 及 `$PT_RESULTS/registry.jsonl`：

### 4.1 基准矩阵（均单线程 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）

1. **基准 B1 — 增量摘要代价引擎相邻候选搜索（`full_dag` vs `incremental_summary`）**：
   - 模型：已冻结或本机可用的 ResNet-20（`q50p25`）、BERT-tiny（`q50p25`）、A1-Qwen2（`q50p25`）（若某模型本地缓存缺失，明确记录跳过原因并用对应合成多块模型补充；优先使用本机已有工件）；
   - 流程：对每个模型顺序评估 1 个基线程序 + 4 个单语句改动相邻候选（每次修改 1 条 `act` 或 `softmax` 的阶数）；
   - 记录：`full_dag` 4 次相邻候选平均耗时 vs `incremental_summary` 4 次相邻候选平均耗时、提速比、语句命中率、`boots`/`cuts`/`latency_us`/`op_counts`/`rot_keys` 逐项等价核对。
2. **基准 B2 — 统一单次录制 + 定向峰值 + 缓冲池 + 单遍包验证（`repack_program` 端到端对照）**：
   - 模型：ResNet-20（`factorized_cyclic`）、BERT-tiny（72 条授权校准样本或可用授权子集）、A1-Qwen2（83 条授权校准样本或可用授权子集）；
   - 对比：优化前（或关开关对照：`observe_nodes=None` + 独立重降层参考）vs 优化后默认路径，分项计时 `lower`、`peaks`、`placement`、`periods`、`sensitivity`、`package_verify` 与总 `repack_program` 墙钟；
   - 核对：新旧 `refresh_plan.json` 的 `boots`、`cuts`、`substitutions`、`boot_atten_factors`、`boot_atten_k`、`boot_xavg_p`、`replay` 100% 一致；独立理想回放最大绝对误差 `≤ 1e-12`。
3. **基准 B3 — 单遍精确 Transformer 校准（3 遍参考 vs 单遍引擎）**：
   - 在本机可用授权 BERT-tiny / A1-Qwen2 校准样本（或若原 `/private/tmp` 临时归档已清理，则在明确标注下从仓库外既有归档恢复授权校准样本；绝不读取确认／报告集，绝不编造随机样本；若本机确实无授权真实校准文件，显式停机报告缺失路径）上对比 3 遍校准与 `calibrate_transformer_fast`（默认 `max_cached_score_bytes=256 MiB`）；
   - 核对：全部 `softmax` 的 `steps` 相等且 `scores`/`shift`/`exp_domain` 差值 `0.0`；全部定义域与标量满足 `|a - b| <= 1e-12 + 1e-12 * |b|`；`frozen_table` 在公共定义域 257 点网格上的多项式求值满足 `<= 1e-11 + 1e-11 * |ref|`，校准后程序 `act_mode='program'` 前向输出满足 `<= 1e-10 + 1e-10 * |ref|`（同步记录 `max_coeff_abs_diff`）；要求 `forward_passes == 1` 且 `fallback_second_pass == False`（触发回退者不计为单遍提速通过），记录单遍提速比。
4. **基准 B4 — `ModularPipeline` 六段开关一体化验证**：
   - 以 `PipelineConfig` 一键切换 `synthesis.cost_engine=full_dag` 与 `synthesis.cost_engine=incremental_summary`，核对契约 JSON 落盘、产物等价与 `pipeline-provenance.json` 记录。

### 4.2 验收标准与阶段判定

- **硬性等价条件（任一失败判 `R25A_MAC_BLOCKED`）**：
  1. 定向测试 `T1–T5` 5/5 与全部零外部产物现役回归（含 `test_r17a` 8/8，合计 117/117）0 失败、0 报错、0 意外跳过（仅允许已标记 `@require(...)` 的 `test_r19d` T4 与 `test_r19e` T6 在历史 `/private/tmp` 扫描件缺失时按预期跳过）；
  2. 所有基准模型的 `boots`、`cuts`、`substitutions`、`boot_atten_factors`、`op_counts`、`rot_keys` 与原路径 **0 差异**；
  3. 峰值采集在全部可自举节点上误差 `0.0`，敏感度相对参考 `atol ≤ 1e-12`，单遍校准满足 §2.5 四条数学等价条件（`scores`/`shift`/`exp_domain` 及首个 `softmax` 之前的非线性点差 `0.0`、含首个 `softmax` 之后同层与下游各层在内的全部定义域与标量 `≤ 1e-12 + 1e-12*|ref|`、多项式 257 点网格求值 `≤ 1e-11 + 1e-11*|ref|`、校准后 `program` 前向输出 `≤ 1e-10 + 1e-10*|ref|`、低内存回退相对正常单遍 `0.0`），理想回放误差 `≤ 1e-12`；
  4. Mac 单进程峰值 RSS `≤ 4 GiB`；
  5. 确认集与报告集读取、DeepSeek 调用、二进制重编、A800/Slurm 动作、未批准下载与 Git commit/push/PR 均为 0（仅允许使用用户 2026-12-09 批准配置的 `~/.venvs/pt_agent` 持久环境，并从本机 `vm-archive/2026-11-20/pt_agent_results.tar.gz` 选择性恢复授权校准与权重工件）。
- **阶段提速目标（等价全过且全部达标判 `R25A_MAC_PASS`，仅部分提速未达标判 `R25A_MAC_PARTIAL`）**：
  1. B1 相邻候选平均耗时：`incremental_summary` 相对 `full_dag` 提速 **≥ 2.5×**，且语句缓存命中率 **≥ 80%**；
  2. B2 完整 `repack_program` 端到端耗时：BERT-tiny 与 A1-Qwen2 相对既有路径提速 **≥ 1.6×**（其中 `collect_calibration_peaks` 提速 **≥ 1.6×**，`plan_package` 包验证提速 **≥ 1.6×**）；
  3. B3 单遍精确 Transformer 校准：相对 3 遍参考提速 **≥ 2.2×**，且要求 `forward_passes == 1`、`fallback_second_pass == False`（触发低内存回退的样本不计为通过）。

---

## 五、不做的事项与交付要求

- **本轮不做**：不触碰 A800 与 Slurm；不改动任何加密参数、安全性配置或 `compiler_profiles/`；不重写 `stage_plan.py` 为 C++/Rust（实测多令牌布局下 `_choose_placement` 仅 60–85 ms，占比 `< 0.5%`）；不改变 `fast_tuner` 的外部预算/精度协议，不调用 LLM。
- **交付与汇报**：
  1. 将汇总写入 `$PT_RESULTS/r25a/mac-summary.json` 并在 `$PT_RESULTS/registry.jsonl` 登记一行；
  2. 按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；
  3. 回复"改动文件 + 测试输出 + 与 spec 不一致之处 + 未完成项"，单列正式安全准入为 `NOT_MET`。

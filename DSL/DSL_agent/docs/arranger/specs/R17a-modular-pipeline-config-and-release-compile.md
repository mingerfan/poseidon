# R17a：PT-Agent 六段组件化契约、`PipelineConfig` 开关体系与发布编译提速规格

本规格按总体路线图推进两项协同目标：一是将 `pt_agent` 从明文模型导入到后端编译审计的全链路收口为 **C1–C6 六段可插拔组件与统一可序列化 `PipelineConfig` 开关体系**，支持按段截断或外部切入以无缝对接 DaCapo、HEIR、Orion、Fhelipe、Cheddar 等既有 FHE 工具链；二是在 `C6` 落地路线图 `P2-1 / P2-3`（发布编译去诊断提速、大常量属性省略、`RuntimePlan` 独立审计与二进制计划开关），在保持编译产物算术与 Boot 合同逐项等价的前提下大幅压低 `hecate-opt` 编译耗时。

---

## 一、冻结边界、范围与数据纪律

- **允许改动范围**：
  - 新增：`DSL/DSL_agent/scripts/pt_agent/pipeline_config.py`、`DSL/DSL_agent/scripts/pt_agent/pipeline.py`、`DSL/DSL_agent/scripts/pt_agent/experiments/r17a_release_compile_eval.py`、`DSL/DSL_agent/scripts/pt_agent/tests/test_r17a_modular_pipeline.py`；
  - 向后兼容扩展（默认参数保持既有行为 100% 一致）：`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`、`DSL/DSL_agent/scripts/pt_agent/export/templates/compile_model.py`、`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`；
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，运行产物与登记写入仓库外 `$PT_RESULTS/r17a/` 与 `$PT_RESULTS/registry.jsonl`。
- **不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/`、冻结模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）、CKKS 容差（`1e-5 + 1e-4 * abs(ref)`）与任何既有测试断言。严禁新增要求用户填写的模型描述参数（形状、归一化、任务、序列长度等），所有开关必须拥有系统默认值。严禁安装、下载、重编译工具链、调用 DeepSeek API、触碰 CIFAR/BERT `confirm / report` 样本、扫描 Qwen 混合源、修改 SSH/网络配置、执行 `git commit / push / PR`，以及新建或取消 Slurm 作业。
- **并行作业保护**：若华东四区 A800 作业 `5473110` 上仍有 R16a 密文任务运行，先完成全部阶段 1–2（Mac 代码实现、单测、组件化验证与 `audit_runtime_plan_only` 离线等价校验），待 A800 节点空闲（`utilization <= 5%`、`memory_free >= 40960 MiB`）后再串行启动阶段 3 的编译对照。

---

## 二、阶段 1（Mac 纯 CPU）：六段组件化契约与 `PipelineConfig` 开关体系

### 2.1 统一配置模块 `DSL/DSL_agent/scripts/pt_agent/pipeline_config.py`

定义纯标准库、可 JSON 序列化的分层 dataclass `PipelineConfig`（全部提供系统默认值，支持点号路径覆盖 `apply_overrides(pairs)`）：

1. **`IntakeConfig`（C1）**：
   - `mode: str = "torch"`（枚举：`{"torch", "onnx", "hf", "external_ptdsl"}`）
2. **`SynthesisConfig`（C2）**：
   - `mode: str = "rule"`（枚举：`{"rule", "fast_tune", "off"}`；`"off"` 表示直接透传外部提供的 PT-DSL 与近似表）
   - `llm_role: str = "off"`（枚举：`{"off", "macro_only", "intake_and_macro"}`）
   - `validator: str = "hybrid"`（枚举：`{"tensor", "packed_mock", "hybrid"}`）
   - `cost_engine: str = "full_dag"`（枚举：`{"full_dag", "incremental_summary"}`；`"incremental_summary"` 为下轮预留开关，当前选中时在规划执行入口明确抛出 `NotImplementedError("incremental_summary cost engine is scheduled for R17b")`）
3. **`LoweringConfig`（C3）**：
   - `layout: str = "auto"`（枚举：`{"auto", "mux", "token", "multi_token"}`）
   - `conv_algo: str = "mpcb"`（枚举：`{"mpcb", "bsgs", "compact"}`）
4. **`RefreshConfig`（C4）**：
   - `planner: str = "agent_native"`（枚举：`{"agent_native", "agent_waterline", "external_compiler"}`）
   - `native_scale: bool = True`
   - `boot_range_guard: bool = True`
   - `boot_range_limit: float = 0.90`
   - `boot_slot_mask: str = "off"`（枚举：`{"off", "fused_atten", "standalone"}`）
5. **`EmitConfig`（C5）**：
   - `emitter: str = "ckks_mlir_native"`（枚举：`{"ckks_mlir_native", "earth_mlir", "hecate_py"}`）
   - `ir_encoding: str = "text"`（枚举：`{"text", "bytecode_external_weights"}`）
6. **`CompileRunConfig`（C6）**：
   - `compile_profile: str = "debug_verify"`（枚举：`{"debug_verify", "release"}`）
   - `plan_format: str = "json"`（枚举：`{"json", "binary"}`）
   - `audit: str = "full"`（枚举：`{"full", "runtime_plan_only", "off"}`）
   - `elide_large_attrs: bool = False`
   - `reserve_bytes: int | None = None`（`None` 表示沿用 profile 默认 `6 GiB`）
   - `rot_key_policy: str = "binary"`（枚举：`{"binary", "direct"}`）
   - `bundle_io: str = "resident"`（枚举：`{"resident", "local", "stream"}`）
   - `security_gate: str = "diagnostic"`（枚举：`{"diagnostic", "tc128_strict"}`）

**强制合法性校验 `PipelineConfig.validate()`**（违约抛出 `ValueError`）：
- 所有枚举字段须在允许集合内；`boot_range_limit` 须为有限正浮点且位于 `(0.0, 1.0]`；`reserve_bytes` 非 `None` 时须为正整数；
- `refresh.planner == "agent_native"` 要求 `refresh.native_scale is True`；`refresh.planner == "agent_waterline"` 要求 `refresh.native_scale is False`；
- `refresh.planner == "external_compiler"` 时，禁止要求 `emit.emitter == "ckks_mlir_native"`（外部编译器负责 Boot 与尺标放置，应配 `hecate_py` 或 `earth_mlir`），且 `refresh.boot_range_guard` 须为 `False`；
- `compile_run.plan_format == "binary"` 时，禁止 `compile_run.audit in ("full", "runtime_plan_only")`（因既有逐站审计解析 JSON RuntimePlan，二进制模式须显式配 `audit = "off"`）；
- 提供 `default()`、`from_dict()`、`to_dict()`、`from_json()`、`to_json()` 与 `with_overrides(overrides: Iterable[str])`（解析 `"section.field=value"` 并按字段类型做严格类型转换）。

### 2.2 六段组件与编排器 `DSL/DSL_agent/scripts/pt_agent/pipeline.py`

定义标准阶段序 `STAGES = ("intake", "synthesis", "lowering", "refresh", "emit", "compile")` 与六份显式契约 dataclass（每段仅消费前段契约与 `PipelineConfig`，零模型名硬编码、零跨段访问内部 PyTorch 对象）：

1. **`IntakeContract`**（C1 输出）：`model_name`、`source_kind`、`program_text: str | None`、`weights_path: Path | None`、`approximations_path: Path | None`、`calibration_summary: dict | None`、`metadata: dict`；
2. **`SynthesisContract`**（C2 输出）：`model_name`、`program_text: str`、`approximations: dict`、`calibration_summary: dict | None`、`provenance: dict`；
   - 提供 `write_synthesis_bundle(contract, output_dir)`：写出后端无关的 `program.ptdsl`、`approximations.json`、`calibration_summary.json`、`stage-contract.json`（**外部编译器模式 A** 交付物）；
3. **`LoweringContract`**（C3 输出）：`program_text: str`、`approximations: dict`、`slots: int`、`profile_name: str`、`op_counts: dict`、`node_count: int`、`stage_count: int`；
4. **`RefreshContract`**（C4 输出）：`planner: str`、`profile_name: str`、`boots: int | None`、`cuts: int | None`、`native_scale: bool`、`boot_range_guard: bool`、`refresh_plan: dict | None`（当 `planner == "external_compiler"` 时 `refresh_plan = None`，显式标明交由外部编译器管理）；
5. **`EmitContract`**（C5 输出）：`emitter: str`、`package_dir: Path | None`、`trace_dir: Path | None`、`trace_mlir: Path | None`、`boot_trace_json: Path | None`；
6. **`CompileContract`**（C6 输出）：`compile_profile: str`、`plan_format: str`、`audit_mode: str`、`output_dir: Path`、`runtime_plan_path: Path | None`、`bundle_path: Path | None`、`audit_path: Path | None`、`compile_seconds: float`、`audit_seconds: float`。

**组件类与编排器 `ModularPipeline(config: PipelineConfig)`**：
- 依次提供 `C1IntakeComponent`、`C2SynthesisComponent`、`C3LoweringComponent`、`C4RefreshComponent`、`C5EmitComponent`、`C6CompileComponent`，薄封装既有已验证模块（`dsl.parser.parse`、`lower.lower`、`backends.DagBackend`、`plan.plan_program`、`export.gpu.repack_program`、`export.package.export_package`、`compile_model.py` 等），不复制算法逻辑；
- 在 `C4RefreshComponent` 中：
  - `planner == "agent_native"`（`native_scale = True`）：使用 `poseidon_gpu8192_native` 档案；当 `boot_range_guard = True` 且提供授权校准输入时采集真实峰值并启用 `BootRangeGuard`；当 `boot_range_guard = False` 时关闭衰减防护（全部 `atten_k = 0`，用于一键消融）；
  - `planner == "agent_waterline"`（`native_scale = False`）：沿用现行 `poseidon_gpu8192` 非原生 waterline 档案（一键复现 R15a 的 `51` Boot 对照）；
  - `planner == "external_compiler"`：跳过 Agent Boot 放置，返回 `RefreshContract(planner="external_compiler", refresh_plan=None, boots=None, ...)` 供外部编译器接管；
- `ModularPipeline.run(*, output_dir, start_from="intake", stop_after="compile", inputs=..., weights=..., calibration_inputs=..., hecate_opt=None)`：
  - 支持任意合法切片 `STAGES.index(start_from) <= STAGES.index(stop_after)`；
  - 每完成一段写出 `<output_dir>/<stage>/contract.json`，结束时统一写出 `<output_dir>/pipeline-provenance.json`（含完整 `PipelineConfig.to_dict()`、`start_from`、`stop_after`、各段耗时秒数与关键产物路径）；
- 提供 CLI 入口 `python3 -m pt_agent.pipeline`：支持 `--config <json>`、`--set <section.field=value>`（可多次重复）、`--start-from`、`--stop-after`、`--output`、`--program`、`--approximations`、`--weights`、`--hecate-opt`，方便脚本和外部链路直接调用。

---

## 三、阶段 2（Mac 纯 CPU）：发布编译开关与 `RuntimePlan` 独立审计（`P2-1` & `P2-3`）

### 3.1 `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`（向后兼容扩展）

扩展 `PoseidonGpuProfile.compile_template` 签名：

```python
def compile_template(self, *, compile_profile='debug_verify', plan_format='json',
                     reserve_bytes=None, elide_large_attrs=False, omit_debuginfo=False):
```

- **默认调用 `compile_template()`**：返回列表与现行代码 **逐项完全一致**，既有全部单测零变化；
- **`compile_profile == 'release'`**：
  - 去掉 `--mlir-disable-threading` 与 `--verify-each`；
  - 保留 `-o {output_dir}/lowered.mlir`（因 `hecate-opt` 由 `-o` 前缀推导 `.runtime-plan.*` 与 `.bundle` 文件名）；
  - 若 `elide_large_attrs is True`，插入 `--mlir-elide-elementsattrs-if-larger=16`（从 `lowered.mlir` 中省去巨型 `dense<"0x...">` 十六进制常量文本，同时保留全部 `ckks.*` 算子、`runtime.value_id` 与 `loc(poseidon_agent_boot_*)` 标签）；
  - 若 `omit_debuginfo is True`，移除 `--mlir-print-debuginfo`（仅与 `--audit runtime_plan_only` 或 `--audit off` 联用）；
- **`plan_format == 'binary'`**：将 `--runtime-plan-format=json` 替换为 `--runtime-plan-format=binary`；
- **`reserve_bytes` 非 `None`**：校验为正整数后，将 `--runtime-plan-reserve-bytes=...` 替换为 `f'--runtime-plan-reserve-bytes={reserve_bytes}'`。

### 3.2 `DSL/DSL_agent/scripts/pt_agent/export/templates/compile_model.py`（向后兼容扩展）

在保留全部既有参数与默认行为的基础上，新增五个可选参数（动态改写从 `config/compile_argv.json` 读入的命令列表，故**对既有已冻结包同样即时生效，无需重新导出包**）：

- `--compile-profile {debug_verify,release}`（默认 `debug_verify`，原样沿用 `compile_argv.json`）；
- `--plan-format {json,binary}`（默认 `json`）；
- `--reserve-bytes <int>`（可选正整数，覆盖 `--runtime-plan-reserve-bytes=...`）；
- `--elide-large-attrs`（`release` 模式下追加 `--mlir-elide-elementsattrs-if-larger=16`）；
- `--audit {full,runtime_plan_only,off}`（默认 `full`；当 `plan_format == "binary"` 且 `--audit` 设为 `full` 或 `runtime_plan_only` 时由参数校验显式报错拒绝）。

当 `--compile-profile release` 且 `--audit runtime_plan_only` 时，同步移除 `--mlir-print-debuginfo` 并调用 `poseidon_gpu_boot.audit_compile_runtime_plan_only(args.input, args.output_dir, ROOT)`；当 `--audit full` 时照旧调用 `audit_compile(args.input, args.output_dir/'lowered.mlir', ROOT)`；当 `--audit off` 时跳过审计（仅核对至少写出 1 个 `.bundle` 与 1 个 `.runtime-plan.*` 文件）。

### 3.3 `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`（新增 `RuntimePlan` 独立审计）

保留既有 `audit_plan` 与 `audit_compile` 不动，新增 `audit_runtime_plan_only(plan, spec, earth_boots, *, native_scale_log2=None)` 与包装入口 `audit_compile_runtime_plan_only(trace_path, output_dir, package, *, audit_path=None)`：

1. **零读取 `lowered.mlir`**：仅解析冻结 `agent_boot_trace.json`、`config/operator-spec.json` 与编译后 `*.runtime-plan.json`；因 `hecate-opt` 水线调度会按显存拓扑重排计算步，无需依赖 MLIR `loc` 标签或假定 `ordinal` 与 trace 顺序一致；
2. **完整核验项目**：
   - 核对单卡 `poseidon-ckks-gpu` 目标字段（`target_id == spec['target_id']`、`world_size == 1`、`device_counts == [1]`），提取 `initialization / execution / finalization` 全部 `kind == "compute"` 且 `op == "boot"` 的步骤并按 `ordinal` 排序，要求总数与 `len(earth_boots)` 精确相等；
   - 按 `spec['boot_profiles'][0]` 核验每站物理合同：`place == {'kind': 'device', 'rank': 0, 'index': 0}`、`attrs['implementation'] == 'native'`、`attrs['operator_profile'] == profile['profile_id']`、输入 `level` 位于 `[profile['input_level_min'], profile['input_level_max']]`、输入 `components == profile['input_components']`、输入 `scale_log2` 有限为正（若指定 `native_scale_log2` 或 profile 规定固定输入尺标，则误差 `≤ 1e-6`）、输出精确匹配 `target_level / target_scale_log2 / target_components`（`L22 / S45 / 2`）；
   - 构建按唯一输入值去重（`set(map(str, step['inputs']))`）的 `compute` 消费者表（避免 `add_cc(x, x)` 将同一计算步重复计为两个消费者），从每个 Boot 输出沿单消费者自加倍链 `op == "add_cc"` 且 `inputs == [cur, cur]` 统计 `observed_atten_k`（要求链中中间值均不在 `final_outputs` 中）；
   - 当 `earth_boots` 全部包含 `emitter_input_level` 时，要求 `RuntimePlan` 的 `(input_level, observed_atten_k)` 多重集合与 `agent_boot_trace.json` 的 `(emitter_input_level, atten_k)` 多重集合 **精确全等**；否则要求 `observed_atten_k` 多重集合与 `atten_k` 精确全等；
   - 核验全部 `final_outputs` 具有有限正尺标（`native` 模式下与 `S40` 漂移 `≤ 1e-6`）；
   - `audit_compile_runtime_plan_only` 写出审计 JSON（默认写入 `output_dir / 'agent_boot_audit.json'`，支持传入自定义 `audit_path` 以便离线复核既有目录而不覆写原文件），明确记录 `audit_mode = "runtime_plan_only"`、`boot_count`、`level_atten_multiset`、`max_input_scale_drift`、`final_output_scale_range` 与按 `ordinal` 排列的各站明细。
3. **离线等价强验收**：在阶段 2 末段，直接对本机已缓存的 R16a **BERT Layer 0（1,400 站）** `lowered._hecate_bert_layer0.runtime-plan.json` 运行 `audit_runtime_plan_only`，要求总站数、`max_input_scale_drift`、`final_outputs` 与 `(input_level, atten_k)` 多重集合和既有完整审计 `agent_boot_audit.json` **100% 一致**；ResNet-20（27 站）与 BERT Layer 0（1,400 站）双模型的 `audit_plan` vs `audit_runtime_plan_only` 同机耗时与结论对照在阶段 3 的 A800 新鲜编译目录上同步完成。

---

## 四、阶段 3：定向单测、Mac 组件化验证与 A800 编译提速实测

### 4.1 定向单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r17a_modular_pipeline.py`（T1–T8，纯 CPU）

1. **T1（`PipelineConfig` 契约与校验）**：验证默认配置合法、JSON 往返全等、`with_overrides` 类型转换与非法组合（如 `external_compiler + ckks_mlir_native`、`binary + audit=full`、`agent_native + native_scale=False`）精确报 `ValueError`；
2. **T2（外部编译器接入模式 A：`--stop-after synthesis`）**：用小型非 ResNet 模型夹具运行 `C1 → C2`，验证写出完整 `program.ptdsl`、`approximations.json`、`stage-contract.json` 与 `pipeline-provenance.json`，零触发 `C4–C6`；
3. **T3（外部程序切入模式 B：`--start-from refresh` 与一键消融）**：从外部注入小型 PT-DSL + 权重，通过开关一键对比 `refresh.planner="agent_waterline"`（`native_scale=False`）与 `refresh.planner="agent_native"`（`native_scale=True`）及 `boot_range_guard=False/True`，验证 Boot 计数与 `boot_atten_k` 按开关变化；
4. **T4（`external_compiler` 旁路模式）**：验证 `refresh.planner="external_compiler"` + `emit.emitter="hecate_py"` 正确跳过 Agent Boot 放置并导出供外部编译器使用的源码包；
5. **T5（`PoseidonGpuProfile.compile_template` 兼容与新开关）**：验证默认调用与旧参数表 100% 一致，`release` 精确去除 `--mlir-disable-threading` 与 `--verify-each`，`elide_large_attrs=True` 追加 `--mlir-elide-elementsattrs-if-larger=16`，`plan_format="binary"` 与 `reserve_bytes` 精确生效；
6. **T6（`compile_model.py` 新参数 `--dry-run` 与非法组合拦截）**：验证 `--compile-profile release`、`--plan-format binary --audit off`、`--reserve-bytes` 改写正确，且 `--plan-format binary --audit full` 拒绝执行；
7. **T7（`audit_runtime_plan_only` 精确等价与防篡改）**：在含 `k = 0` 与 `k = 3` 站点的轻量 MLIR + RuntimePlan 夹具上验证 `audit_runtime_plan_only` 与 `audit_plan` 结论全等（含 `ordinal` 重排场景），并在篡改输入层位、输入尺标、自加倍链或 `(input_level, atten_k)` 多重集合时抛出 `ValueError`；
8. **T8（零硬编码与数据边界检查）**：验证 `pipeline.py` 与 `pipeline_config.py` 不含模型名硬编码，且 `cost_engine="incremental_summary"` 显式抛出 `NotImplementedError`。

同时复跑既有回归：`test_r15b_native_gpu_scale.py`、`test_r16a_bert_a800_pilot.py`、`test_poseidon_gpu_repack.py`，要求全部 0 失败。

### 4.2 Mac 组件化等价实测

通过 `python3 -m pt_agent.pipeline` 在冻结 ResNet-20（`train:0`）与本机已缓存的 R16a BERT Layer 0 产物上验证两项真实端到端：
- **模式 B 消融复现**：`--start-from refresh --stop-after refresh` 分别以 `agent_waterline`（`poseidon_gpu8192`）与 `agent_native`（`poseidon_gpu8192_native`）运行 ResNet-20，核对 Boot 精确为 **`51` vs `27`**，且 `boots`、`cuts`、`boot_nodes` 与 `boot_atten_k`（不含计时、`candidates`、`replay` 与 `provenance` 元数据）分别与 R15a（51 Boot）和 R15b（27 Boot）冻结 `refresh_plan.json` 逐项一致；
- **大计划离线审计复核**：在本机已缓存的 R16a BERT Layer 0（1,400 站，`lowered._hecate_bert_layer0.runtime-plan.json`）上运行 `audit_runtime_plan_only`，核对与同目录既有 `agent_boot_audit.json` 的总站数、`max_input_scale_drift` 与 `(input_level, atten_k)` 多重集合 100% 一致，写入 `$PT_RESULTS/r17a/mac-summary.json`。

### 4.3 华东四区 A800 编译提速实测（`experiments/r17a_release_compile_eval.py`）

在作业 `5473110` 的 `gpu4` 节点空载（确认无 R16a 或其他任务运行）时，串行执行：

1. **能力探针**：执行 `hecate-opt --help`，自动记录是否支持 `--mlir-elide-elementsattrs-if-larger` 与 `--runtime-plan-format=binary`（写入 `hecate-capabilities.json`）；
2. **双模型三档编译对照**（分别使用已冻结的 R15b **ResNet-20** 与 R15b **BERT Layer 0** `trace_model.mlir.gz`，均在独立新鲜输出目录串行执行）：
   - **`debug_verify`**（基线：`--compile-profile debug_verify --plan-format json --audit full`）；
   - **`release_json`**（发布 JSON：`--compile-profile release --plan-format json`，若探针支持则加 `--elide-large-attrs` 并执行 `--audit full`，同时独立计时 `audit_runtime_plan_only`；若探针不支持 `--mlir-elide-elementsattrs-if-larger` 则改用 `--audit runtime_plan_only` 并省略 `--mlir-print-debuginfo`）；
   - **`release_binary`**（发布二进制：`--compile-profile release --plan-format binary --audit off`，同上按探针结果加 `--elide-large-attrs`）；
3. **严格等价与量化验收**：
   - 核对 `release_json` 与 `debug_verify` 产出的 `RuntimePlan JSON` 在总计算指令数、各算子计数（`boot / mul_cc / mul_cp / rescale / rotate`）、全部 Boot 站 `(input_level, atten_k)` 多重集合与输入/输出层位尺标范围（漂移 `≤ 1e-12`）、`final_outputs` 及 `.bundle` 字节数上 **100% 一致**；
   - 在 ResNet-20（27 站）与 BERT Layer 0（1,400 站）双模型上核对 `audit_plan` 与 `audit_runtime_plan_only` 结论完全一致并记录两者耗时；
   - 核对 `release_binary` 正常退出 0 且写出非空 `.runtime-plan.bin`（或等价二进制文件）与 `.bundle`；
   - 汇总各档 `compile_s`、`audit_full_s`、`audit_plan_only_s`、`lowered_mlir_bytes`、`plan_bytes`、`bundle_bytes` 与相对 `debug_verify` 的编译加速比，写入 `$PT_RESULTS/r17a/a800-compile-summary.json`（本轮聚焦组件化与编译提速，无需重复跑 GPU 密文推理）。

---

## 五、执行命令与阶段判定

```bash
# 1. 阶段 1–2：Mac 回归测试
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r17a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

# 2. 阶段 2：Mac 组件化消融与离线审计等价校验（RSS <= 4 GiB）
python3 -m pt_agent.experiments.r17a_release_compile_eval --stage mac \
  --output "$PT_RESULTS/r17a"

# 3. 阶段 3：待 gpu4 空闲后，在既有作业 5473110 内串行执行 ResNet-20 与 BERT Layer 0 三档编译对照
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r17a_release_compile_eval.py --stage a800 \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r17a-compile-eval
```

### 阶段判定

- **`R17A_PASS`**：T1–T8 与全部既有回归 0 失败；Mac 模式 A/B 与 BERT 1,400 站离线 `audit_runtime_plan_only` 100% 等价通过；A800 上 ResNet-20 与 BERT Layer 0 的 `release_json` 均与 `debug_verify` 产物完全等价且编译耗时显著下降，`release_binary` 成功产出二进制计划与 bundle。
- **`R17A_MAC_PASS_A800_DEFERRED`**：Mac 阶段全部通过，因作业 `5473110` 不可达或持续繁忙暂缓 A800 阶段 3，保留完整现场并安全停机。
- **`R17A_BLOCKED_EQUIVALENCE` / `R17A_BLOCKED_COMPILE`**：若 `release` 产物与 `debug_verify` 出现任何指令/Boot/尺标/bundle 差异或编译失败，立即停机保留日志并回报。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、组件化模式 A/B 实测结果、ResNet-20 与 BERT 三档编译耗时及体积对照表、与规格不一致之处及未完成项。

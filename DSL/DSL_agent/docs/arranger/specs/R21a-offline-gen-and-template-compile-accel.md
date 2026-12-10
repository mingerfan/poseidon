# R21a：离线程序生成加速与同构层模板编译复用

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R20d 与 R20e 已在零底层库与零编译器改动下完成单层模型纯 Agent 在线算力收口：ResNet-20 `val32` 达 `18` Boot、`2.527 s` 稳态在线、`32/32` Top-1 全部达标；BERT Layer 0 紧凑 Softmax 达 `14` Boot、`1.701 s`（`direct`，`78` 密钥）与 `1.740 s`（`hybrid(2)`，`55` 密钥），Tier-2 均 PASS 且相对精确 Layer 0 误差优于 R20d。在横向扩展至完整多层 BERT（12 层）与 Qwen（24 层）前，实测离线生成与编译剖面暴露出三项随层数线性放大的核心瓶颈：
1. **多样本校准峰值采集（`plan.py:collect_calibration_peaks`）**：对 BERT Layer 0 的 24 条校准样本重复执行 24 遍完整 `MockBackend` 降层并做约 `15 GB` 的 `blake2b` 常量去重，单层耗 `14.62 s`（占整次 `repack_program` 的 `77%`，12 层将达 `~180 s`）；
2. **敏感度有限差分（`plan.py:collect_boot_sensitivities`）**：对每个规划 Boot 站执行 2 遍从头到尾的全图顺序求值，单层 14 站耗 `1.83 s`（含一次 `RecordingBackend` 降层），多层下复杂度呈 $O(B \cdot N)$ 二次增长；
3. **A800 重复编译与巨型文本解析（`hecate-opt`）**：单层 BERT 发射 `1.20 GB` ASCII 十六进制 `.mlir.gz`，`hecate-opt` 单次编译加双审计耗 `16.34 s`（其中 `99.5%` 耗在解析文本与构建 `600 MB` `data.bin`，实际图与内存布局仅 `5 ms`），且在同构多层下每层均重复调用 `hecate-opt`（12 层将达 `~200 s`、24 层 Qwen 超 `10 min`）。

本轮严格停留在**纯 Agent 层**（仅修改 `plan.py`、`export/poseidon_gpu_scale.py` 与 `STATUS.md`，新增 `export/template_reuse.py`、实验脚本与单测；零底层库改动、零编译器源码改动、零 `compiler_profiles/` 改动、零二进制重编、零 Slurm 作业变动），一次性落定离线程序生成与编译加速链路，并在现有健康 A800 作业 `5475094 / gpu2` 上用未改动的 `poseidon_s2c_plan_runner` 做真密文端到端核验：

1. **单次降层批量化校准峰值采集（`plan.py`）**：
   - 将 `collect_calibration_peaks` 改为单次跳过 `blake2b` 去重的轻量录制降层 `_CallAlignedRecord`（`0.10 s`）加分批向量化 NumPy 图求值（`batch_size = min(n_samples, 8)`、引用计数即时释放活跃缓冲、零临时数组 `max(|min|, |max|)` 峰值统计、完整保留静态周期核验与溢出异常语义），峰值与原实现保持 `0.0` 精确一致；
   - Mac 已实测：BERT Layer 0 24 条校准从 `14.62 s` 降至 **`~1.61 s`（提速 `9.1×`）**，ResNet-20 从 `0.84 s` 降至 **`~0.26 s`（提速 `3.2×`）**，整次 BERT `repack_program` 从 `18.9 s` 降至 **`~4.0 s`（提速 `~4.7×`）**。
2. **后缀脏锥双行批量 Boot 敏感度评估（`plan.py`）**：
   - 将 `collect_boot_sensitivities` 升级为一次基线前向加逐 Boot 后缀脏锥双行批量求值（`shape=(2, slots)` 同步传播随机扰动与三次项扰动，仅访问该 Boot 之后受其影响的节点），同时在 `_apply_sensitivity_attenuation` 使用轻量录制后端 `_FastRecord`，与原实现结果精确一致（最大差 `≤ 1e-13`），单层提速 `~2.3×` 且多层下避免前缀重复计算。
3. **共享内存发射器与同构层模板编译复用（`export/poseidon_gpu_scale.py`、`export/template_reuse.py`）**：
   - 在 `export/poseidon_gpu_scale.py` 抽离共享核心 `lower_to_emitter`（供既有 `emit` 与新增内存抓取 `capture_s2c_template` 共用，保持 `.mlir.gz` 格式完全向后兼容）；
   - 新增 `export/template_reuse.py`，提供 `capture_package_template` 与 `rebind_compiled_template`：首层经 `hecate-opt` 发布模式（`omit_debuginfo=True, elide_large_attrs=True` + 轻量 `audit_compile_runtime_plan_only`）编译一次得到模板 `RuntimePlan` 与结构签名；后续同构层（权值、偏置、LayerNorm 参数或多项式系数完全不同，拓扑与 Boot 衰减链结构一致）绕过 `.mlir.gz` 序列化与 `hecate-opt`，直接内存抓取有序 `<f8` 明文载荷、严格校验结构签名一致（任何拓扑／层位／尺度／旋转／Boot 差异一律显式报错）、流式写出 V2 packed `data.bin` 与 `manifest.json`、生成重绑定 `runtime-plan.json` 并通过既有官方 `audit_runtime_plan_only(..., bundle=...)` 完整审计；
   - Mac 已实测：同构层模板重绑定（含降层、内存发射、协议 content ID 编码、600 MB `data.bin` 写出与官方审计）仅耗 **`~0.92 s`（较 `16.34 s` 全量编译提速 `17.8×`）**，在未改动的 A800 `poseidon_s2c_plan_runner` 上直接原生执行并通过 Tier-2 验收。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/plan.py`
2. `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
3. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/export/template_reuse.py`
2. `DSL/DSL_agent/scripts/pt_agent/experiments/r21a_offline_gen_and_template_compile_eval.py`
3. `DSL/DSL_agent/scripts/pt_agent/tests/test_r21a_offline_gen_and_template_compile.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`kernels/`、`backends/`、`lower.py`、`stage_plan.py`、`export/package.py`、`export/gpu.py`、`export/poseidon_gpu_boot.py`、`export/templates/` 下任何文件及任何 `compiler_profiles/` 文件。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_r5_*.py`、`test_poseidon_gpu_*.py`、`test_r8e4_*.py`、`test_r17a_*.py`、`test_r19a_*.py`–`test_r19f_*.py`、`test_r20a_*.py`–`test_r20e_*.py`）与既有的 `r19a`–`r20e` 实验脚本。
- 禁止改动 `poseidon_gpu_scale.emit` 的输出 MLIR 语法与 `dense<"0x...">` 编码格式，保证所有既有发射轨迹与 `_trace_instructions` 回放解析器 100% 兼容。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 SST-2 确认／报告集 `2000..3871` 或任何 CIFAR 报告／确认分片。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r21a/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 单次降层批量化校准峰值与后缀脏锥敏感度：`plan.py`

1. **内部轻量录制后端 `_FastRecord(RecordingBackend)`**：
   - 继承 `RecordingBackend`，覆写 `const(self, vec)`：绕过无用的 `hashlib.blake2b` 常量去重，改用单调计数器 `f'k{self._next_const}'` 构造 `_Plain(self, data, name)`；
   - 若 `vec` 已是一维长度为 `self.slots` 的 `np.float64` 数组，校验 `np.isfinite(vec).all()`（否则抛 `BackendError`），对只读数组直接复用引用、对可写数组做一次 `.copy()` 并设 `data.flags.writeable = False`；其余输入委托现有 `_vector(vec, self.slots, broadcast=True)`。
   - 派生子类 `_CallAlignedRecord(_FastRecord)`：维护 `self.call_nids = []`，在 `input(self, index)` 与 `_apply(self, kind, left, right=None, *, step=None)` 返回结果前追加 `value.nid`，用于与 `recorder.calls` 一一对齐。
2. **`collect_calibration_peaks(program, weights, calibration_inputs, *, recorder, inner, frozen_approximations=None, conv_schedule="standard", period_checks=None, batch_size: int = 8)`**：
   - 保持既有参数校验、`arrays` 打包、`checks_by_call` 构造、`table = getattr(inner, 'remap', None)` 重映射与末尾 `extra` 取反节点传播完全不变；校验 `type(batch_size) is int and batch_size >= 1`。
   - 仅执行 **1 次** `lower(program, weights, rec, frozen_approximations=frozen_approximations, conv_schedule=conv_schedule)`（`rec = _CallAlignedRecord(program.header.slots)`）；校验 `len(rec.call_nids) == len(recorder.calls)`（否则抛 `PlanError`）。
   - 提取 `constants = {n.id: n.data for n in rec.nodes if n.kind == 'constant'}` 与非平凡指令带 `tape = [(n.id, n.kind, tuple(n.args), n.attrs.get('offset', (0,))[0] % slots) for n in rec.nodes if n.kind != 'constant']`，计算 `last_use`（含输入负 ID `-i - 1`）与 `nid_to_seqs`（每个 `nid` 对应的 `recorder.calls` 序号列表）以及 `checks_by_nid`（由 `checks_by_call` 经 `rec.call_nids[seq]` 映射，保留 `(target, block)`）。
   - 对输入负 ID `-i - 1`：若在 `nid_to_seqs` 中，直接按整批 `arrays[i]` 更新 `call_peaks[seq]`；若在 `checks_by_nid` 中，逐样本核验 `np.max(np.abs(arrays[i][:, :-block] - arrays[i][:, block:]), axis=-1) <= 1e-12`（越界时按首个违规样本号 `sample` 抛 `PlanError`）。
   - 以 `chunk = min(len(arrays[0]), batch_size)` 分块循环 `for start in range(0, n_samples, chunk)`：
     - 在 `with np.errstate(over='raise', invalid='raise'):` 下按 `tape` 顺序执行向量化 NumPy 求值（`add`、`sub`、`mul`、`negate`、`rotate`（`shift == 0` 直接复用，`shift != 0` 用 `np.concatenate((val[:, shift:], val[:, :shift]), axis=-1)`）、`bootstrap`），遇到 `FloatingPointError` 抛 `BackendError('Calibration arithmetic produced a nonfinite value')`；每 2048 节点调用一次 `check_deadline()`；
     - 对 `nid in checks_by_nid` 计算逐样本 `row_deltas = np.max(np.abs(val[:, :-block] - val[:, block:]), axis=-1)`，若有任一样本 `not (delta <= 1e-12)`，定位首个违规偏移 `off` 并抛 `PlanError(f'Calibration sample {start + off} violates the static period at Boot {target}: {float(row_deltas[off])}')`；
     - 对 `nid in nid_to_seqs` 计算无临时数组峰值 `pk = max(abs(float(val.min())), abs(float(val.max())))`，若 `not math.isfinite(pk)` 抛 `BackendError`，并更新 `call_peaks[seq] = max(call_peaks[seq], pk)`；
     - 仅在 `nid in last_use` 时写入 `live[nid] = val`，并对每个 `arg in args` 在 `last_use.get(arg) == nid` 时 `live.pop(arg, None)` 立即释放缓冲。
3. **`collect_boot_sensitivities(recorded, boot_nodes: list[int], sample0: list[np.ndarray], *, eps: float = 1e-4)` 与 `_apply_sensitivity_attenuation`**：
   - 在 `_apply_sensitivity_attenuation` 中改用 `_FastRecord(program.header.slots)` 替代 `RecordingBackend(program.header.slots)`。
   - 在 `collect_boot_sensitivities` 中保持既有全部输入与 `boot_ids` 合法性校验及 `norm == 0.0`／空 `boot_ids` 退化分支不变；
   - 执行 **1 次** 基线求值 `base_live`，仅保留 `last_use.get(nid, -1) > first_boot_nid`、`nid in boot_id_set` 或 `nid in outputs` 的基线数组，其余节点按 `last_use` 立即释放；
   - 对每个 `(bidx, bid), key`（`boot_positions` 为 `tape` 中 `kind == 'bootstrap'` 的 `(idx, nid)` 列表）：
     - 在 `tape[bidx + 1:]` 上收集从 `bid` 可达的脏节点子带 `d_tape` 与脏节点末次使用表 `d_last`（含 `outputs`）；
     - 令 `x = base_live[bid]`，以单次 2 行批量 `d_live = {bid: np.stack((x + eps * unit, x + eps * (x ** 3)))}` 顺序求值 `d_tape`（未变操作数直接读取 `constants` 或 `base_live`，利用 NumPy 自动广播，每 256 节点调用 `check_deadline()`，按 `d_last` 即时释放 `d_live`）；
     - 分别从第 0 行与第 1 行拼接输出向量计算 `(jr, jc)`，校验有限性（否则抛 `PlanError(f'Nonfinite sensitivity at Boot {key}')`）并返回 `{int(key): (jr, jc)}`。

### 2.2 共享内存 S2C 发射器：`export/poseidon_gpu_scale.py`

1. 顶部新增标准库导入 `import hashlib` 与 `import re`。
2. 抽离内部／公共辅助函数 `lower_to_emitter(recorded, spec, *, locations, multiply_levels, ...)`（承接既有 `emit` 中构造 `_Emitter`、设置 `hybrid_direct_offsets`、执行 `plan_s2c_alap_levels`／`plan_s2c_lazy_mulcp_reductions`、遍历 `recorded.nodes`、输出对齐与写入 `rotation_summary`/`s2c_alap_summary` 的完整主体），返回 `(emitter, inputs, outputs)`。
3. 既有 `emit(recorded, path, spec, ...)` 保持函数签名、全部默认参数与输出 `.mlir.gz` 格式完全不变，改为调用 `lower_to_emitter(...)` 后执行原有 gzip 写出。
4. 新增 `capture_s2c_template(recorded, spec, *, name, locations, multiply_levels, scale_mode='s2c_q50p25', rns_moduli=None, boot_atten_k=None, boot_atten_factors=None, boot_xavg_p=None, rotation_policy='direct', rotation_min_uses=4, s2c_lazy_rescale=True, s2c_alap_levels=True, boot_input_levels=None, boot_scale_aligned=None, rotation_summary=None, s2c_lazy_rescale_summary=None, s2c_alap_summary=None) -> dict`：
   - 调用 `lower_to_emitter(...)`，零磁盘 I/O；
   - 构造 `idx_to_data = {idx: data for idx, data in emitter.constants.values()}`，按顺序遍历 `emitter.lines`：
     - 匹配 `re.compile(r'payload = #p(\d+)')` 的行：取出对应 `data`，转为连续小端 `<f8` 一维数组（`data is None` 时取 `np.ones(recorded.slots, dtype='<f8')`，并校验长度等于 `recorded.slots`），追加至 `encode_payloads`，并将该行中的 `#p<idx>` 规范化为 `#p_` 后写入 `structure_lines`；
     - 其余指令行原样写入 `structure_lines`；
   - 追加输入参数类型、返回类型与返回语句至 `structure_lines`，计算 `structure_signature = hashlib.sha256(''.join(structure_lines).encode('utf-8')).hexdigest()`；
   - 返回 `dict(encode_payloads=encode_payloads, structure_signature=structure_signature, encode_count=len(encode_payloads), distinct_constants=len(emitter.constants))`。

### 2.3 同构层模板编译复用模块：`export/template_reuse.py`（新增，仅依赖标准库、NumPy 与既有 `export/`）

1. **`record_package_graph(package_dir, weights_path) -> tuple[object, list[int], dict, dict, dict, tuple[int, ...]]`**：
   - 从导出包读取 `config/model.json`、`config/refresh_plan.json`、`config/operator-spec.json` 与 `config/moduli.json`（存在时取 `q_primes`，否则取 `spec['context']['rns_moduli']`）；
   - 在临时隔离的 `sys.path` / `sys.modules` 上下文中加载 `<name>.runtime`、`<name>.core.manage.RecordingBackend` 与 `<name>.weights.load(weights_path)`，执行 `runtime.invoke(recorded, loaded_w, on_planned_boot=boot_nodes.append)` 后清理临时模块，返回 `(recorded, boot_nodes, plan, spec, config, rns_moduli)`。
2. **`capture_package_template(package_dir, weights_path, *, rotation_policy='direct', rotation_min_uses=4, s2c_lazy_rescale=True, s2c_alap_levels=True) -> dict`**：
   - 调用 `record_package_graph` 与 `poseidon_gpu_boot.boot_locations(recorded, boot_nodes, plan)`；
   - 调用 `poseidon_gpu_scale.capture_s2c_template(...)`，按与 `trace_model.py` 完全相同的规则补齐每条 `earth_boots` 的 `emitter_input_level`（并核验与 `plan['replay']['boot_input_levels']` 一致）、`boot_scale_align`、`atten_k`、`atten_factor`、`atten_xavg`、`atten_block`；
   - 返回 `dict(encode_payloads=..., structure_signature=..., earth_boots=..., spec=..., plan=..., config=..., rotation_summary=..., alap_summary=..., lazy_summary=..., capture_wall_s=...)`。
3. **`rebind_compiled_template(template_plan_path, template_signature, target_package_dir, target_weights_path, output_dir, *, bundle_id=None, rotation_policy='direct', rotation_min_uses=4, s2c_lazy_rescale=True, s2c_alap_levels=True, audit=True) -> dict`**：
   - 校验 `output_dir` 尚不存在（避免覆盖已有产物），创建目录；
   - 调用 `capture_package_template(target_package_dir, target_weights_path, ...)` 获得 `captured`；
   - **严格失败关闭校验**：若 `captured['structure_signature'] != template_signature`，立即抛 `ValueError('Target layer structure differs from compiled template')`；
   - 读取 `template_plan_path`（JSON），按顺序收集 `initialization` 与 `execution` 中全部 `step.get('kind') == 'encode'` 步骤，严格校验 `len(encode_steps) == len(captured['encode_payloads'])` 且每条 `encode` 步骤均满足 `step.get('payload', {}).get('kind') == 'bundle'`（否则抛 `ValueError`）；
   - 流式写出 V2 packed bundle 至 `bundle_dir = output_dir / f'{stem}.bundle'`（`stem = template_plan_path.name.removesuffix('.runtime-plan.json')`）：
     - 逐条计算 `<f8` 原始字节的 `cid = 'sha256:' + hashlib.sha256(raw).hexdigest()`，按首次出现去重追加写入 `bundle_dir / 'data.bin'`（8 MiB 写缓冲），记录 `blobs` 条目 `{"content": cid, "offset": off, "byte_length": len(raw)}`；
     - 写出 `manifest.json`（`bundle_format_version=2, bundle_id=bundle_id or ..., version=1, pack_byte_length=off, blobs=blobs`），计算 `manifest_sha256 = 'sha256:' + hashlib.sha256(manifest_bytes).hexdigest()`；
   - 深拷贝模板 `RuntimePlan`，更新 `plaintext_bundle` 为 `dict(id=manifest['bundle_id'], version=1, manifest_sha256=manifest_sha256)`，按精确顺序回填全部 `encode` 步骤的 `payload['content'] = new_cid`，写出 `plan_path = output_dir / template_plan_path.name` 与 `output_dir / 'agent_boot_trace.json'`；
   - 若 `audit` 为真，调用既有官方 `poseidon_gpu_boot.audit_runtime_plan_only(new_rp, captured['spec'], captured['earth_boots'], native_scale_log2=captured['spec']['context']['default_scale_log2'], bundle=bundle_dir)` 并写出 `output_dir / 'runtime-plan-only-audit.json'`；
   - 返回包含 `plan_path`、`bundle_dir`、`structure_signature`、`encode_count`、`unique_blobs`、`bundle_bytes`、`boot_count`、`capture_s`、`bundle_write_s`、`audit_s`、`rebind_and_audit_wall_s` 的诊断字典。

---

## 三、实验脚本与验收流程：`experiments/r21a_offline_gen_and_template_compile_eval.py`

提供 `--stage {mac, stage, a800}`（仅 Mac 端使用的模块如 `repack_program`、`compact_softmax_program`、`even_relu_program`、`transformer_tensor`、`frozen_plain_forward` 一律在对应函数内按需延迟导入，确保远端 `--stage a800` 仅依赖标准库、NumPy、`export/template_reuse.py`、`export/poseidon_gpu_scale.py`、`export/poseidon_gpu_boot.py` 与既有远端驱动，首遍零导入错误运行）。

三个 A800 对照 Arm 命名常量：
- `BERT_FULL_COMPILE = 'bert-layer0-r21a-full-compile'`（基线：`hecate-opt` 含 `lowered.mlir` + debuginfo + `audit_compile` + `audit_compile_runtime_plan_only`）
- `BERT_RELEASE_NODUMP = 'bert-layer0-r21a-release-nodump'`（发布加速编译：`omit_debuginfo=True, elide_large_attrs=True` + `audit_compile_runtime_plan_only`，并作模板来源与 4 样本真密文实测）
- `BERT_LAYER1_TEMPLATE_REBIND = 'bert-layer1-synth-r21a-template-rebind'`（同构层模板复用：确定性合成 Layer 1 权值，零 `hecate-opt`、零 `.mlir.gz`，直接从 Arm 2 模板重绑定并在 A800 上 4 样本真密文实测）

确定性同构 Layer 1 权值构造函数 `synthesize_layer1_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]`：
- 对每个权值张量：键名以 `.weight` 结尾乘 `0.96`、键名以 `.bias` 结尾乘 `0.96` 加 `0.005`，其余保持拷贝（`float64`）。该变换改动约 `2,055 / 2,315` 条明文 blob，且 Layer 1 与 Layer 0 在评估样本上的明文输出相对 L2 差异 `> 0.05`（实测 `~7.17e-2`），可独立证明 GPU 实际执行了重绑定后的新权值。

### 3.1 `--stage mac`（Mac 离线加速基准、等价性验证与上卡样本生成）

1. **离线生成加速实测（BERT Layer 0 与 ResNet-20）**：
   - 加载 `$PT_RESULTS/r19a/mac-assets.json`，复用 `r20e` 的 `compact_softmax_program`（BERT）与 `r20c` 的 `even_relu_program`（ResNet-20）；
   - 分别计时执行 `repack_program`（BERT：`s2c_q50p25, multi_token, xavg_sens, cap=0.36, 24 cal`；ResNet-20：`s2c_q50p25, factorized_cyclic, xavg_int, a800_linear_lazy, cap=0.12`），并在内存中对照检查与历史 R20e／R20d 图结构完全一致（BERT：`14` Boot、`103` `mul_cc`、`194` `rescalec`、`469` `rotatec`、`78` 密钥、`sumM == 226`；ResNet-20：`18` Boot、`152` `mul_cc`、`420` `rescalec`、`995` `rotatec`、`76` 密钥、`sumM == 140`）；
   - 独立抽样核验优化后的 `collect_calibration_peaks`（BERT 前 3 条校准样本与 ResNet-20 校准样本）相对逐样本 `MockBackend` 参考峰值最大差 `≤ 1e-12`，且 `collect_boot_sensitivities` 相对朴素逐站基线最大差 `≤ 1e-12`。
2. **模板抓取与 Layer 1 离线验证**：
   - 对 BERT Layer 0 导出包发射 `trace_model.mlir.gz`（供 Arm 1 与 Arm 2 的 `hecate-opt` 编译对照），并调用 `capture_package_template` 记录 `template_signature` 与 `capture_wall_s`；
   - 构造 `weights_layer1 = synthesize_layer1_weights(weights)` 并写出独立权重文件 `bert_layer1_synth.npz`（复用同一导出包 `BertLayer0_PTAgent_DSL`，零额外 `.mlir.gz` 发射！），调用 `capture_package_template(package, weights_layer1_path)` 核验 `layer1_signature == template_signature` 且改变 blob 数 `≥ 1,800`；
   - 分别生成 Layer 0 与 Layer 1 的 4 份标准夹具（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`，核验输入向量与 R19d／R20b 一致）及 `exact_refs/<tag>.json`（`act_mode='exact'`），在 Mac 上验证 Layer 1 相对 Layer 0 明文输出差异中位 `>= 0.05`、Layer 1 近似相对精确中位 `<= 2.2e-3`、Layer 1 4 条评估样本在复用 Layer 0 Boot 计划下的理想回放误差 `≤ 1e-12`、最大 Boot 输入峰值 `≤ 0.60`、`sites_over_0p90 == 0`；
   - 若本机存在 R20e 历史编译 `lowered._hecate_bert_layer0.runtime-plan.json`，额外在 Mac 临时目录运行一次 `rebind_compiled_template` 实测纯 Mac 端 `rebind_and_audit_wall_s` 并验证 `audit_runtime_plan_only` PASS。

#### Mac 放行线（全部满足输出 `R21A_MAC_PASS`，否则停机报 `R21A_BLOCKED_MAC_GATE`）

- BERT Layer 0 `repack_program` 墙钟 `<= 7.5 s`（较基线 `18.9 s` 提速 `≥ 2.5×`），图结构严格匹配 R20e（`14 / 103 / 194 / 469 / 78 / sumM <= 260`），4 条评估样本理想回放差 `≤ 1e-12`、峰值 `≤ 0.65`；
- ResNet-20 `repack_program` 墙钟 `<= 5.5 s`，图结构严格匹配 R20d（`18 / 152 / 420 / 995 / 76 / sumM <= 160`）；
- `collect_calibration_peaks` 与 `collect_boot_sensitivities` 数值等价性最大差均 `≤ 1e-12`；
- Layer 1 模板签名与 Layer 0 严格一致（`layer1_signature == template_signature`），改变 blob 数 `≥ 1,800`，Layer 1 相对 Layer 0 输出差异 `>= 0.05`，4 样本理想回放差 `≤ 1e-12`、最大 Boot 峰值 `≤ 0.60`、`sites_over_0p90 == 0`。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R21A_MAC_PASS`，将以下资产打包至 `$PT_RESULTS/r21a/stage/`：
- 共享导出包 `BertLayer0_PTAgent_DSL`、`trace_model.mlir.gz` + `agent_boot_trace.json`（供 Arm 1 与 Arm 2 编译对照）、`layer0_samples/` + `layer0_exact_refs/`；
- Layer 1 专用轻量权值 `bert_layer1_synth.npz`（仅 `~0.7 MB`，**不包含** Layer 1 的 `.mlir.gz`）、`layer1_samples/` + `layer1_exact_refs/`；
- `selection.json`（含 `template_signature`、Mac 加速基准数据与 R20e 历史对照指标）。

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文与编译加速实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R21A_BLOCKED_A800_JOB`，禁止新建或取消任何 Slurm 作业。
- **三档顺序执行（统一 `--s2c-profile s2c-first-degree59-da2-q50p25`、`--rotation-limit 78`）**：
  1. **Arm 1 (`bert-layer0-r21a-full-compile`) — 仅编译与双审计基线**：
     - 以 `compile_profile='release', elide_large_attrs=True, omit_debuginfo=False` 运行 `hecate-opt` + `audit_compile` + `audit_compile_runtime_plan_only`，分项记录 `hecate_compile_s`、`full_ir_audit_s`、`rp_only_audit_s` 与 `total_compile_and_audit_s`。
  2. **Arm 2 (`bert-layer0-r21a-release-nodump`) — 发布编译加速 + 4 样本真密文**：
     - 以 `compile_profile='release', elide_large_attrs=True, omit_debuginfo=True` 运行 `hecate-opt` + 仅运行 `audit_compile_runtime_plan_only`（跳过冗余 `lowered.mlir` 全文解析），分项记录 `hecate_compile_s`、`rp_only_audit_s` 与 `total_compile_and_audit_s`；
     - 在 `poseidon_s2c_plan_runner` 上执行 4 样本共享初始化真密文推理（`layer0_samples/{cal_0,heldout_short,heldout_mid,heldout_long}.json`），完成全部逐站 Boot 核验、Tier-2 与相对精确 Layer 0 核验。
  3. **Arm 3 (`bert-layer1-synth-r21a-template-rebind`) — 同构层模板重绑定（零 `hecate-opt`）+ 4 样本真密文**：
     - 直接以 Arm 2 刚刚产出的 `lowered._hecate_bert_layer0.runtime-plan.json`、`template_signature`、共享导出包与 `bert_layer1_synth.npz` 在 A800 宿主 CPU 上调用 `rebind_compiled_template(..., audit=True)`，记录 `capture_s`、`bundle_write_s`、`audit_s` 与 `rebind_and_audit_wall_s`（零 `hecate-opt` 调用、零 `.mlir.gz` 解析）；
     - 立即用未改动的 `poseidon_s2c_plan_runner` 加载重绑定产物 `rebound` `runtime-plan.json` 与 `.bundle`，执行 4 样本共享初始化真密文推理（`layer1_samples/{cal_0,heldout_short,heldout_mid,heldout_long}.json`），完成全部逐站 Boot 核验、Tier-2（相对 Layer 1 明文）、相对精确 Layer 1 端到端 L2 核验，并核验密文解码输出相对 Layer 0 明文输出的相对 L2 `>= 0.05`（铁证 GPU 真正执行了重绑定权值）。
- **逐遍核验（总计 8 次真密文解码、112 次原生 GPU Boot）**：
  - 全部运行须通过 `stage == 'complete'`、`host_boot_instructions == 0`、`real_ternary_secret == 'PASS'`、精确 Q/P 素数匹配、`native_boot_instructions == 14`、`rotation_keys == 78`、逐站 `runtime-trace` Boot 匹配与共享初始化一致性。
- **阶段判定**：
  - 全部 3 个 Arm 通过审计、全部 8 次真密文解码与 112 次原生 GPU Boot 通过逐站核验，且同时满足：
    - **Mac 离线生成加速**：BERT `repack_program <= 7.5 s`（来自 `selection.json`）；
    - **Arm 2 发布编译**：`total_compile_and_audit_s < Arm 1 total_compile_and_audit_s`，4 样本 `online_execution_ms` 中位数 `<= 1800.0`，**BERT Tier-2 PASS**（留出实部 `rel_L2` 中位 `<= 1.0e-3`、填充 `<= 1.0e-6`），`heldout_vs_exact_rel_l2_median <= 2.0e-3`，`max_abs_imag <= 2.5e-4`；
    - **Arm 3 同构层模板重绑定**：`hecate_opt_invocations == 0`，`rebind_and_audit_wall_s <= 4.0` 且较 Arm 1 提速 `>= 5.0×`，`audit_runtime_plan_only` PASS，4 样本 `online_execution_ms` 中位数 `<= 1800.0`，**Layer 1 Tier-2 PASS**（留出实部 `rel_L2` 中位 `<= 1.0e-3`、填充 `<= 1.0e-6`），`heldout_vs_exact_rel_l2_median <= 2.2e-3`，`max_abs_imag <= 2.5e-4`，且全部 4 样本密文解码相对 Layer 0 明文差异 `>= 0.05`；
    判定为 **`R21A_FULL_PASS`**；
  - 若全部 3 个 Arm 完成审计与 8 遍真密文解码但任一加速或精度指标未达标，判定为 **`R21A_A800_COMPLETE_PARTIAL`**；
  - 独立保留原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）统计与 `formal_security == 'NOT_MET'`；写出 `$PT_RESULTS/r21a/a800-summary.json`（含离线生成与三档编译加速对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r21a_offline_gen_and_template_compile.py`

- **T1 (`test_t1_fast_calibration_peaks_exact_and_period_guard`)**：
  - 在多样本合成多令牌程序与带周期检验的 CNN 夹具上，验证新版单次降层批量 `collect_calibration_peaks`（覆盖 `batch_size=1`、`batch_size=4` 与 `batch_size=8`）与逐样本 `MockBackend` 峰值完全一致（最大差 `≤ 1e-12`）；
  - 验证破坏静态周期的校准样本精确抛出包含违规样本序号与 Boot 节点号的 `PlanError`，以及 `batch_size <= 0` 抛 `ValueError`。
- **T2 (`test_t2_suffix_dirty_batched_sensitivity_equivalence`)**：
  - 在带多站 Boot 的合成网络上验证新版后缀脏锥双行批量 `collect_boot_sensitivities` 与朴素逐站全图参考实现所得 `(j_rand, j_cubic)` 最大差 `≤ 1e-12`，覆盖空 `boot_nodes`、零输出基线与非法参数校验。
- **T3 (`test_t3_template_capture_rebind_audit_and_mismatch_guard`)**：
  - 导出迷你 S2C 多令牌模型包并构造合成模板 `RuntimePlan` JSON（绑定其全部 `encode` 节点与 Boot 站，通过 `audit_runtime_plan_only`）；
  - 使用更改权值后的第二份 `.npz` 调用 `rebind_compiled_template(..., audit=True)`，核验：结构签名一致、写出有效 V2 packed `.bundle`（`manifest.json` + `data.bin`）与新 `runtime-plan.json`、`manifest_sha256` 与 `blobs` 偏移无缝覆盖全文件、`audit_runtime_plan_only` 通过，且回放重绑定 `RuntimePlan + data.bin` 与新权值明文输出最大差 `≤ 1e-12`；
  - 篡改 `template_signature` 或变更旋转策略（如 `hybrid` vs `direct`）或变更 Boot 衰减因子 `M`（导致加法链变化）时，核验 `rebind_compiled_template` 严格失败关闭抛 `ValueError` 且不写出无效产物。
- **T4 (`test_t4_r21a_mac_gate_and_stage_verdict`)**：
  - 核验 `synthesize_layer1_weights` 确定性、Mac 放行线与 `R21A_FULL_PASS` / `R21A_A800_COMPLETE_PARTIAL` 判定（含 Arm 3 相对 Layer 0 输出差异校验、提速倍数校验与 `formal_security == 'NOT_MET'`）。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r21a_*.py' -v
   ```
2. 定向既有回归（零修改旧测试，0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && PYTHONPATH=".:pt_agent/tests" python3 -m unittest \
     pt_agent/tests/test_r17a_modular_pipeline.py \
     pt_agent/tests/test_r19a_s2c_gpu_v4.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r19c_s2c_opt.py \
     pt_agent/tests/test_r19f_xavg_int_atten.py \
     pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
     pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
     pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py \
     pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py \
     pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py -v
   ```
3. Mac 离线基准与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r21a_offline_gen_and_template_compile_eval \
     --stage mac --output "$PT_RESULTS/r21a"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r21a_offline_gen_and_template_compile_eval \
     --stage stage --output "$PT_RESULTS/r21a" --mac-summary "$PT_RESULTS/r21a/mac-summary.json"
   ```
4. A800 三档编译加速与模板复用真密文实测（仅在 `R21A_MAC_PASS` 后，上传 `stage/` 到既有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r21a_offline_gen_and_template_compile_eval \
     --stage a800 --root "$REMOTE_R21A_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r21a/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

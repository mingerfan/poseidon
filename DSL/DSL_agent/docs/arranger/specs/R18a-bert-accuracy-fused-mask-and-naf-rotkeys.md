# R18a：BERT Layer 0 精度达标、融合 `±1` 槽位掩码与 NAF 轮转密钥瘦身规格

本规格基于 R16a 全量四样本 A800 实测证据（1,400 次原生 Boot 全通、留出实部相对 L2 中位数 `0.002933` / P95 `0.005584`、中长句衰减后峰值冲至 `1.155–1.216`、虚部主导 `2.1×–14.1×`、214 把 `direct` 轮转密钥占 `5.43 GiB` 常驻显存与 `275 s` 冷启密钥生成），协同落地三项通用、零模型硬编码的 Agent 改进：

1. **多样本分层 `BootRangeGuard` 与可配安全上限 `boot_range_cap`**（压低中长句实部与虚部误差，直指 BERT Layer 0 Tier-2 达标）；
2. **融合 `±1` 零平衡槽位掩码 `fused_atten`**（将 `±1` 掩码融合进已有 `atten_pre` 的 `2^-k` 明文常数，**0 额外前置 Q 深度、0 额外前置 `mul_cp`**，并按后置余量自动筛选 0 额外 Boot 可行站点，做 A800 对照消融）；
3. **精确 NAF 有符号 2 的幂次旋转分解 `rotation_policy="naf_pow2"`**（在零改动 `ckks-runtime`、零额外 Q 深度与零尺标漂移的前提下，将 BERT 214 个旋转偏移压到 **`≤ 25` 个**（预期 `22` 个），使冷启密钥生成从 `275 s` 降至 `~30 s`、常驻显存从 `5.43 GiB` 降至 `~0.6 GiB`，重新满足标准 `6 GiB` 预留上限）。

---

## 一、执行前置、改动范围与数据纪律

- **执行前置**：本规格须在 `R17a` 完成后启动。若 `R17a` 的 `pipeline_config.py`、`pipeline.py` 与 `compile_model.py --compile-profile release` 已落盘，本轮同步接通对应开关并在 A800 使用 `release` 编译；若某项未就绪，核心功能仍通过 `stage_plan.py / plan.py / export/* / trace_model.py` 独立可用。
- **允许改动范围**：
  - 向后兼容扩展（默认参数与既有行为 100% 一致）：
    - `DSL/DSL_agent/scripts/pt_agent/stage_plan.py`
    - `DSL/DSL_agent/scripts/pt_agent/plan.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/package.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`
    - `DSL/DSL_agent/scripts/pt_agent/pipeline.py`（若 `R17a` 已落盘，仅接通开关映射）
  - 新增：
    - `DSL/DSL_agent/scripts/pt_agent/experiments/r18a_bert_accuracy_keys_eval.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r18a_accuracy_mask_naf.py`
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；结果与登记写入仓库外 `$PT_RESULTS/r18a/` 与 `$PT_RESULTS/registry.jsonl`。
- **严格不可变边界**：严禁修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/`、冻结模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）、CKKS 原容差（`1e-5 + 1e-4 * abs(ref)`）、Tier-2 判定口径（`rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充槽位实虚部 `< 1e-5`）及既有测试断言。严禁使用任何随机输入校准或触碰 SST-2 `confirm / report`（索引 `2000..3871`）；校准样本只允许来自授权 `calibration` 集（索引 `0..999`），留出实测只允许使用与 R16a 相同的 3 条留出样本（`heldout_short / heldout_mid / heldout_long`，索引位于 `1000..1999`）。严禁安装、下载、重编译工具链、调用 DeepSeek API、改 SSH/网络、执行 `git commit / push / PR`，以及新建或取消 Slurm 作业。

---

## 二、阶段 1（Mac 纯 CPU）：三项核心能力实现

### 2.1 可配安全上限 `boot_range_cap` 与多样本分层校准

1. **`stage_plan.py`**：
   - 扩展 `model_for(profile, *, boot_range_cap=None)`：当 `boot_range_cap is None` 时保持原行为与缓存不变；当传入有限浮点 `0.0 < boot_range_cap <= 1.0` 且该 profile 含 `scale_model` 时，返回 `dataclasses.replace(model, scale_model=dataclasses.replace(model.scale_model, boot_range_cap=boot_range_cap))`（非法值抛 `ValueError`，与 `R17a` `PipelineConfig.refresh.boot_range_limit` 校验范围 `(0.0, 1.0]` 保持一致）。
   - 扩展 `_simulate_native(dag, refreshed, model, *, node_peaks=None, boot_atten_k=None, post_boot_level_drop_sites=None)`：当 `post_boot_level_drop_sites` 非空时，该集合中已刷新节点的 Boot 输出状态记为 `(model.boot_out_level - 1, native.boot_scale)`（即 `L21 / S45`），其余已刷新节点维持 `(L22, S45)`，供 2.2 节零额外 Boot 可行性判定使用。
2. **`plan.py` / `export/package.py` / `export/gpu.py`**：
   - 在 `plan_program(...)`、`express(...)`、`export_package(...)`、`repack(...)` 与 `repack_program(...)` 上新增可选关键字参数 `boot_range_cap: float | None = None`（默认 `None` 保持 100% 向后兼容），贯通传入 `model_for(profile, boot_range_cap=boot_range_cap)` 并在原生模式的 `refresh_plan.json['levels']` 中记录 `boot_range_cap` 实际值。
   - 在 `r18a_bert_accuracy_keys_eval.py` 中提供通用分层校准采样函数 `select_stratified_calibration(indices, attention_mask, *, per_tier=8)`：严格验证全部索引属于 `range(1000)`，按既有三个长度档 `(1, 12)`、`(13, 24)`、`(25, 40)` 每档按索引升序选取 `per_tier = 8` 条，共 **24 条**真实 SST-2 校准样本（零触碰 `heldout / confirm / report`）。
   - 若 `R17a` 的 `pipeline.py` 已落盘，在 `C4RefreshComponent` 中将 `config.refresh.boot_range_limit` 透传给 `boot_range_cap`。

### 2.2 融合 `±1` 零平衡槽位掩码 `fused_atten`（`P0-2`）

1. **零额外 Boot 站点自动筛选（`stage_plan.py`）**：
   - 新增 `select_feasible_fused_mask_sites(dag, refreshed, model, boot_atten_k) -> frozenset[int]`：
     - 候选集合为 `sorted(node for node, k in boot_atten_k.items() if k >= 1 and node in refreshed)`；
     - 先全量试跑 `_simulate_native(dag, refreshed, model, boot_atten_k=boot_atten_k, post_boot_level_drop_sites=candidates)`；若直接可行则返回全部候选；
     - 若全量不可行，采用确定性贪心/二分退避（按节点号升序批量测试，或逐批二分剥离导致下游低于 `boot_in_level` 的冲突站），返回满足 `_simulate_native(...) is not None` 的最大可行子集，**确保零额外 Boot 且全图物理层位 100% 合法**。
2. **融合发射（`export/poseidon_gpu_scale.py`）**：
   - 在 `_Emitter.__init__` 与 `emit` 中新增可选参数 `fused_atten_mask_sites: Iterable[int] = ()` 与 `fused_atten_mask_per_site: bool = False`（默认空集合，与旧接口完全隔离）：
     - 校验 `fused_atten_mask_sites` 仅允许在 `scale_mode == 'native'` 下使用，且每个站点的 `boot_atten_k[identity] >= 1`（与旧独立 `boot_slot_mask`、`mask_sites`、`mask_groups`、`boot_gain_plan` 互斥，冲突抛 `ValueError`）；
     - 掩码生成复用 `balanced_slot_mask(self.slots, identity if fused_atten_mask_per_site else None)`（严格一半 `+1`、一半 `-1`、`sum == 0`）；
     - **前置融合发射**：在 `node.kind == 'bootstrap'` 且 `identity in self.fused_atten_mask_sites` 时，复用 `alignment = self.scale_model.plan_boot_align(first.level, first.scale, atten_k=k)` 得到的相同 `target` 与 `drops`，将前置常数改为 `m * 2^-k`（名称 `f'poseidon_atten_mask_inv_{k}'` 或逐站名称），仅发射**一次** `ckks.mulcp + ckks.rescalec`（tag 为 `f'poseidon_agent_atten_mask_pre_{identity}'`），实现**0 额外前置 Q 深度、0 额外前置 `mul_cp`**；
     - **后置恢复与解掩码**：`ckks.bootstrapc` 输出 `L22 / S45` 后，先执行既有 `k` 次 `ckks.addcc(v, v)`（`poseidon_agent_atten_post_{identity}`），再发射一次 `ckks.mulcp(v, m) + ckks.rescalec(1)`（tag 为 `f'{tag}+poseidon_agent_mask_post_{identity}'`，`plain_scale = math.log2(q_22)`，精确降为 `L21 / S45`，保留精确尺标 `S45` 供后续算子原生消费）。
3. **审计扩展（`export/poseidon_gpu_boot.py`）与 trace 开关（`export/templates/trace_model.py`）**：
   - 在 `trace_model.py` 中新增可选参数 `--fused-atten-mask-sites <json>`（读取 `select_feasible_fused_mask_sites` 写出的整数字典 `{"sites": [...]}` 或整数列表 JSON，保持 `trace_model.py` 在独立导出包内零额外外部模块依赖）与 `--fused-atten-mask-per-site`（默认关），在 `agent_boot_trace.json` 对应站写入 `fused_atten_mask = True`（及 `slot_mask_policy` 若逐站）；
   - 在 `poseidon_gpu_boot.py` 的 `audit_plan`（含 `_audit_masks`）中支持 `fused_atten_mask` 站点：
     - 核验前置恰有 1 个 `('atten_mask_pre', node)` 标记的 `ckks.mulcp`（零独立 `mask_pre` 或 `atten_pre`），且 `.bundle/data.bin` 中载荷与 `m * 2^-k` 的解码编码误差满足 `≤ 5e-7`；
     - 核验 Boot 后恰有 `k` 次 `('atten_post', node)` 自加倍链，紧接 1 个 `('mask_post', node)` 标记的 `ckks.mulcp` + `ckks.rescalec(1)`，载荷与 `m` 精确平衡（一半 `+1` 一半 `-1`、`sum == 0`）、物理尺度精确匹配 `log2(q_22)`、输出精确为 `L21 / S45`；
   - 在 `audit_runtime_plan_only`（若 `R17a` 已落盘）中同步兼容 `fused_atten_mask` 站点：在 `k` 次自加倍链末尾允许紧接 `mul_cp + rescale`（`L22 → L21`, `S45`），且不干扰 `(input_level, observed_atten_k)` 多重集合核验。

### 2.3 精确 NAF 有符号 2 的幂次旋转分解（`rotation_policy="naf_pow2"`）

1. **纯函数实现（`export/poseidon_gpu_scale.py`）**：
   - 新增 `decompose_rotation_naf(shift: int, slots: int) -> tuple[int, ...]`：
     - 校验 `slots >= 2` 且 `slots & (slots - 1) == 0`；
     - 归一化 `s = shift % slots`；若 `s == 0` 返回 `()`；若 `s > slots // 2` 令 `s -= slots`；
     - 用标准 NAF 循环将有符号整数 `s` 分解为最少非零位的 `±2^i` 序列，每步转回 `(d * (1 << i)) % slots`；
     - 数学性质：对任意 `0 <= shift < slots`，`sum(steps) % slots == shift % slots`，每步均在 `{2^i % slots, (-2^i) % slots}` 内（`slots = 8192` 时全表最多 **25** 个不同偏移），所有本身就是 `±2^i` 的偏移返回长度 `1`（零额外开销）。
2. **发射接入（`export/poseidon_gpu_scale.py` & `export/templates/trace_model.py`）**：
   - 在 `_Emitter.__init__` 与 `emit` 中新增 `rotation_policy: str = 'direct'`（允许 `{'direct', 'naf_pow2'}`，默认 `'direct'` 保持既有行为 100% 一致）；
   - 当 `node.kind == 'rotate'` 且 `rotation_policy == 'naf_pow2'` 时：
     - 调用 `steps = decompose_rotation_naf(shift, self.slots)`；若为空直接返回 `first`；
     - 依次发射 `ckks.rotatec` 链，仅在最后一步挂载 `tag`（保证 `poseidon_agent_value_<node>` 唯一性，零破坏 `audit_plan`）；
     - 零 Q 深度消耗、零尺标改变、零明文新增、零 Boot 位置改动。
   - 在 `trace_model.py` 中新增 `--rotation-policy {direct,naf_pow2}`（默认 `direct`），透传至 `emit(...)`，并在 `agent_boot_trace.json` 旁记录 `trace_rotation_summary.json`（含 `rotation_policy`、`distinct_offsets`、`total_rotates`、`offsets` 列表）。
   - 在 `pipeline.py` 的 `C5EmitComponent` 中：解除 `boot_slot_mask == "fused_atten"` 占位拒收，改由 `select_feasible_fused_mask_sites` 写出 `fused-mask-sites.json` 并传 `--fused-atten-mask-sites`；同时将 `config.compile_run.rot_key_policy == "binary"` 自动映射至 `--rotation-policy naf_pow2`（`"direct"` 映射至 `direct`）。

---

## 三、阶段 2：定向单测（T1–T8）与 Mac 离线验证

### 3.1 定向单测 `DSL/DSL_agent/scripts/pt_agent/tests/test_r18a_accuracy_mask_naf.py`（纯 CPU）

1. **T1（NAF 旋转分解穷举精确性）**：对 `slots = 8192` 的全部 `8,192` 个偏移逐一验证 `sum(steps) % 8192 == shift`，每步均属于 `±2^i mod 8192`，全局不同偏移数 `≤ 25`，全部 `±2^i` 输入返回长度 `1`，并验证 `np.roll` 顺序复现 100% 精确相等；
2. **T2（`_Emitter` `rotation_policy="naf_pow2"` 发射与 tag 唯一性）**：构造包含非幂次旋转且紧接 Boot 的小图，验证 `direct` vs `naf_pow2` 发射的 `ckks.rotatec` 偏移集合缩小至 `±2^i`、`poseidon_agent_value_*` tag 仅挂在链尾且通过 `audit_plan` 校验；
3. **T3（`boot_range_cap` 贯通与默认兼容）**：验证 `boot_range_cap=None` 与旧 `0.90` 100% 一致，`boot_range_cap=0.50` 精确抬高 `peak ∈ (0.50, 0.90]` 站点的 `atten_k` 并写入 `refresh_plan.json['levels']['boot_range_cap']`，非法值（`<= 0` 或 `> 1.0`）抛 `ValueError`；
4. **T4（分层 24 样本校准数据边界保护）**：验证 `select_stratified_calibration(..., per_tier=8)` 严格产出 24 个互异 `calibration`（`0..999`）索引（每档 8 条），并验证混入 `1000..3871` 索引时立即抛 `ValueError`；
5. **T5（`fused_atten` 融合掩码发射与精确算术等价）**：在含 `atten_k = 2` 的小图上验证前置仅发 1 次 `atten_mask_pre`（零额外 `mulcp` 与零额外前置 Q 消耗）、载荷精确为 `m * 2^-k`、后置恰有 `k` 次 `addcc` 接 1 次 `mask_post`（`L22 → L21 / S45`），且理想双精度前向与未掩码参考误差 `≤ 1e-12`；
6. **T6（`fused_atten` 审计与防篡改）**：验证 `audit_plan`（及 `audit_runtime_plan_only` 若可用）放行合法 `fused_atten` 产物，并在篡改前置载荷、破坏 `sum(m) == 0` 平衡性、缺失加倍步或篡改后置 `q_22` 尺标时抛出 `ValueError`；
7. **T7（`select_feasible_fused_mask_sites` 零额外 Boot 保护）**：在同时包含“有余量站点（下游最低 `L6`）”与“零余量站点（下游紧贴 `L4`）”的合成 DAG 上，验证自动筛出前者、排除后者且 `_simulate_native` 100% 通过、零新增 Boot；
8. **T8（零硬编码与向后兼容）**：复跑既有回归 `test_r15b_native_gpu_scale.py`、`test_r16a_bert_a800_pilot.py`、`test_poseidon_gpu_repack.py`（以及 `test_r17a_modular_pipeline.py` 若存在），要求全部 0 失败。

### 3.2 Mac 离线准备与预检（`r18a_bert_accuracy_keys_eval.py --stage mac`）

使用冻结 BERT Layer 0 与授权 SST-2 `calibration` 集（24 条分层样本，绝不触碰 `confirm / report`）：
1. **导出 Arm 1 包（`r18a_guard_naf`）**：`scale_mode="native"`、`boot_range_cap=0.50`、24 样本校准，trace 时启用 `--rotation-policy naf_pow2`；
   - **Mac 强核对**：
     - 独立 `_simulate_native` 100% 通过，`boots <= 1,440`（记录精确 `boots` 与 `atten_k` 分布）；
     - 理想算术回放误差 `≤ 1e-12 + 1e-12|ref|`；
     - `trace_rotation_summary.json` 中 `distinct_offsets <= 25`（对比 R16a 的 `214`）；
     - 在 24 条校准样本及 3 条 R16a 留出样本（`heldout_short / heldout_mid / heldout_long`）上做前向峰值诊断：要求全部 24 条校准样本 `max_peak_after_attenuation <= 0.50`，全部 3 条留出样本 **`sites_over_0p90 == 0` 且 `sites_over_1p00 == 0`**（对比 R16a 的 `1.005 / 1.155 / 1.216`）；
2. **导出 Arm 2 预检（`r18a_guard_naf_fused_mask`）**：在同一 Arm 1 刷新计划上运行 `select_feasible_fused_mask_sites`，写出 `fused-mask-sites.json` 并记录 0 额外 Boot 可行掩码站数 `M`；若 `M > 0`，同步 trace 出 Arm 2 的 `trace_model.mlir.gz`（启用 `--rotation-policy naf_pow2 --fused-atten-mask-sites <path>/fused-mask-sites.json`）并验证零额外 Boot 与理想算术精确一致；
3. 汇总写入 `$PT_RESULTS/r18a/mac-summary.json`。

---

## 四、阶段 3：华东四区 A800 实测（`r18a_bert_accuracy_keys_eval.py --stage a800`）

在既有作业 `5473110` 的 `gpu4` 空载（`utilization <= 5%`、`memory_free >= 40960 MiB`）时串行执行：

1. **Arm 1 编译与 4 样本全量密文执行（`r18a_guard_naf`）**：
   - 使用标准 **`--reserve-bytes` 默认 `6 GiB`** 编译（若 `R17a` 的 `--compile-profile release --elide-large-attrs` 已就绪则启用之以节省编译时间；完整审计 `audit_compile` 或 `audit_runtime_plan_only` 100% 通过）；
   - 在**原标准显存预算（`6 GiB` 预留、20 GiB 池上限先验核对，若运行时实际需要更高池则仅记录并如实按 `runtime-waterline.json` 报告，绝不静默跳过）**下，串行跑完 `cal_0`、`heldout_short`、`heldout_mid`、`heldout_long` 四条样本（与 R16a 完全相同的 4 个样本与 40 条输出解码核对）；
   - 记录核心指标并与 R16a 逐项对照：
     - `rotation_basis`（目标 `≤ 25` vs R16a `214`）；
     - `reserve_required`（目标 `< 6 GiB` vs R16a `6.20 GiB`）；
     - `key_generation_ms`（目标 `< 60 s` vs R16a `275 s`）、`gpu_api_setup_ms`（vs `67 s`）、`cold_seconds`（vs `811 s`）、`online_seconds`（vs `423 s`）；
     - 4 样本 `rel_l2_real_all_tokens`、`rel_l2_real_active_tokens`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`imag_to_real_J_ratio`、`padding_max_real/imag`；
     - **三项单列验收**（与 R16a 口径 100% 一致）：Tier-2 参考（`rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）、原逐槽容差 `J ≤ 1` 通过率、正式安全准入 `NOT_MET`。
2. **Arm 2 对照消融（`r18a_guard_naf_fused_mask`，当 `M > 0` 时执行）**：
   - 编译并完成全量融合掩码审计（核验全部 `M` 站 `atten_mask_pre`、`k` 次倍增与 `mask_post` 100% 通过）；
   - 先串行运行 `cal_0` 与 `heldout_mid` 两条关键样本与 Arm 1 同机 A/B 对照（对比 `rel_l2_real`、`J_real`、`J_imag` 与在线耗时）；若 Arm 2 在 `cal_0` 与 `heldout_mid` 上均优于 Arm 1（更低 `rel_l2_real` 或更低 `J`），再补跑 `heldout_short` 与 `heldout_long` 形成完整 4 样本 Tier-2 汇总；否则记录两样本 A/B 证据后安全收口，节省 A800 机时。
3. 所有实测结果与 R16a 基线对照表写入 `$PT_RESULTS/r18a/a800-summary.json`。

---

## 五、执行命令与阶段判定

```bash
# 1. Mac 定向单测与既有回归
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r18a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

# 2. Mac 24 样本校准、NAF 旋转分解与融合掩码预检（RSS <= 4 GiB）
python3 -m pt_agent.experiments.r18a_bert_accuracy_keys_eval --stage mac \
  --output "$PT_RESULTS/r18a"

# 3. 待 gpu4 空闲后，在既有作业 5473110 内串行执行 A800 Arm 1 + Arm 2 实测
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r18a_bert_accuracy_keys_eval.py --stage a800 \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r18a-bert-eval
```

### 阶段判定

- **`R18A_TIER2_PASS`**：T1–T8 与既有回归 0 失败；Arm 1 在 A800 上以 `rotation_basis <= 25`、`reserve_required < 6 GiB` 完整跑通 4/4 样本且 `sites_over_0p90 == 0`；**Tier-2 参考 PASS**（留出 `rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）；Arm 2 A/B 对照证据完整落盘；原逐槽容差与安全准入 `NOT_MET` 独立如实单列。
- **`R18A_A800_COMPLETE_TIER2_MISS`**：工程验收全部达成（T1–T8、22–25 密钥、`< 6 GiB` 预留、冷启大幅提速、4/4 解码完整、`sites_over_0p90 == 0`），但 Tier-2 参考尚未达 `1e-3 / 2.5e-3`，完整保留误差分布与 Arm 1 vs Arm 2 对照供下一轮精确定位。
- **`R18A_MAC_PASS_A800_DEFERRED`** / **`R18A_BLOCKED_*`**：Mac 阶段通过而 A800 暂不可用，或出现审计/数值/编译违约时立即停机并完整回报。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、Mac 峰值/密钥/融合掩码预检结果、A800 上 R16a vs Arm 1 vs Arm 2 精度/密钥/显存/耗时对照表、与 spec 不一致之处及未完成项。

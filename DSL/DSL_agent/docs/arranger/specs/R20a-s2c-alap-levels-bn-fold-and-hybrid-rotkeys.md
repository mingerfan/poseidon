# R20a：S2C 需求驱动 ALAP 层级下压、BN 尺标前折与混合旋转密钥策略

日期：2026-12-01  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R19f 将 ResNet-20 `q50p25`（`cap=0.12, XAVG`）稳态在线压至 `3.708 s`（`25` Boot、`77` 旋转密钥、`rel_L2 = 6.01e-4`、`max_abs_imag = 6.42e-6`），但两遍进程墙钟仍达 `651.5 s`（其中 `boot_setup = 309.6 s`、`encode_submission = 246.9 s`、`key_generation = 62.3 s`）；R19d BERT Layer 0（`q43, multi_token, naf_pow2`）中位在线为 `3.946 s`（Tier-2 PASS、`rel_L2 = 9.26e-4`）。

对 R19f Arm 3（`ResNet-20 q50p25`）与 R19d `BERT Layer 0` 的真实 A800 逐算子 `runtime-trace` 做层级剖析，定位到三项零底层库改动、零二进制重编、零数学误差（`≤ 1e-12`）的通用编译器与核函数优化：

1. **S2C 需求驱动 ALAP 层级下压（`s2c_alap_levels`）**：当前固定 `S40` 发射器把所有密文停留在最高可行层级（急切模式），导致大量存在余量的 `rotate`、`rescale`、`relinearize`、`mul_cp` 与 `encode` 在 `L24–L30` 执行（A800 实测 `rotate` 在 `L30` 为 `1.656 ms`，在 `L11` 仅 `0.514 ms`；`rescale` 在 `L30` 为 `2.410 ms`，在 `L13` 仅 `0.307 ms`）。通过逆拓扑需求传播计算每个节点的最低必需输出层级 `req_level[nid]`，在保持外部输入签名及每个 Boot 后 `XAVG/atten_post` 审计契约完全不变的前提下，在算子执行与明文编码前将操作数 `modswitchc` 至 `req_level`（或含乘降的 `req_level + drop`）：
   - ResNet-20 `q50p25`：`rotate` 平均层级 `16.24 → 12.90`（`L28–L30` 旋转从 `342` 降至 `46`），`rescale` 平均层级 `19.38 → 16.42`，`relinearize` `22.26 → 20.30`，预计稳态在线节省 `~370 ms`，明文编码平均层级 `18.41 → 14.08`；
   - BERT Layer 0 `q43`：`rotate` 平均层级 `20.03 → 16.52`，明文编码平均层级 `18.36 → 15.17`，预计中位在线节省 `~350 ms`，且低层级密钥切换噪声更小。
2. **分桶卷积 BN 尺标前折（`kernels/conv.py` `factorized=True`）**：当前 `conv2d_mux` 将 `fold_bn` 的逐通道尺标 `scale[o]` 乘在 Step 4 掩码上，使 19 层卷积的 `745` 个 Step 4 掩码彼此唯一无法复用。在 `factorized=True` 下把 `scale[o]` 前折进 Step 2 权重（`weight * scale[:, None, None, None]`），Step 4 改用纯 `{0.0, 1.0}` 几何掩码；结合 ALAP 将绝大多数卷积对齐到同一 `L11` 层级，`_Emitter.encode` 自动将 `745` 个 Step 4 掩码去重至 `~165–185` 个，预计将 ResNet-20 宿主编码耗时从 `246.9 s` 压降至 `~150 s`（节省 `~90–100 s`）并缩减 bundle 与显存占用。
3. **混合旋转密钥策略（`rotation_policy='hybrid'`, `rotation_min_uses=4`）**：ResNet-20 的 `77` 个直接旋转偏移中，前 `49` 个高频偏移承担了 `95%` 旋转，其余 `28` 个低频偏移（各自仅用 `1–3` 次）消耗约 `23 s` 密钥生成与大块显存。新增 `hybrid` 策略：频次 `≥ rotation_min_uses` 的偏移保留直接旋转，其余偏移按 `decompose_rotation_naf` 拆解到已有的 `±2^j` 密钥上，将旋转密钥从 `77` 压至 `49`（`-36.4%`），预计仅增加约 `+44 ms` 在线延迟，冷启动额外再省 `~22 s`。

本轮目标：零底层库改动、零二进制重编、零 Slurm 作业变动、零旧测试改动，完成三项优化实现、Mac 离线验证及现有健康 A800 作业 `5475094`（`gpu2`）三档真密文实测（ResNet-20 `q50p25` 极速档、ResNet-20 `q50p25` 混合密钥档、BERT Layer 0 `q43` 跨架构验证档），在保持精度不回退的前提下将 ResNet-20 `q50p25` 稳态在线压至 `≤ 3.45 s`、宿主编码压至 `≤ 185 s`，并将 BERT Layer 0 中位在线压至 `≤ 3.75 s` 且保持 Tier-2 PASS。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/kernels/conv.py`
2. `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
3. `DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`
4. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r20a_alap_bnfold_hybrid_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r20a_alap_bnfold_hybrid.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`export/poseidon_gpu_boot.py` 及任何已有 `compiler_profiles/` 目录。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_poseidon_gpu_*.py`、`test_r18a_*.py`、`test_r19a_*.py`–`test_r19f_*.py`）与既有的 `r19a`–`r19f` 实验脚本。
- 禁止修改冻结权重、`approximations.json` 或 `program.ptdsl` 的算术定义。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 CIFAR 报告集 `test[0:8000]` 或 SST-2 确认／报告集 `2000..3871`。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r20a/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 分桶卷积 BN 尺标前折：`kernels/conv.py`

在 `conv2d_mux` 中，完成 `weight` 与 `scale` 合法性检查之后：
- 当 `factorized` 为 `True` 且 `scale is not None` 时，执行：
  ```python
  weight = weight * scale[:, None, None, None]
  scale = None
  ```
- `factorized=False` 路径保持逐字不变（确保 R4 与 R19a–R19d 全部兼容）。
- 当 `factorized=True` 时，`_bucket_mux_group` 收到 `scale=None`，所有 Step 4 掩码均为纯 `{0.0, 1.0}` 几何向量，由 `RecordingBackend` 与 `_Emitter.encode` 自动按内容哈希与 `(name, level, 28)` 去重。

### 2.2 S2C 需求驱动 ALAP 层级下压：`export/poseidon_gpu_scale.py`

1. 新增规划函数：
   ```python
   def plan_s2c_alap_levels(recorded, *, input_level, minimum_level, log_q, multiply_levels,
                            locations=None, boot_atten_k=None, boot_atten_factors=None):
       """Return (req_levels: dict[int, int], summary: dict) for fixed-S40 S2C ALAP lowering."""
   ```
   算法：
   - **前向急切层级 `eager[nid]`**：外部输入 `-i - 1` 置 `input_level`；按序遍历 `recorded.nodes`：
     - `constant` 跳过；
     - `bootstrap` 置 `input_level`；
     - `mul`：令 `c_args = [a for a in node.args if a in eager]`，`drop = 2 if len(c_args) == 1 else multiply_levels`，置 `min(eager[a] for a in c_args) - drop`；
     - 其余（`add`、`rotate`、`negate`）：置 `min(eager[a] for a in node.args if a in eager)`。
   - **后向需求层级 `req[nid]`**：
     - 记 `q_bits = [sum(log_q[:lvl + 1]) for lvl in range(input_level + 1)]`、`locations = locations or {}`、`boot_atten_k = boot_atten_k or {}`、`boot_atten_factors = boot_atten_factors or {}`。
     - 对每个 `item in recorded._outputs`：置 `req[item.nid] = min(eager[item.nid], minimum_level)`（多输出指向同一节点时取 `max`）。
     - 逆序遍历 `recorded.nodes`：
       - 跳过 `constant` 与死节点（`node.id not in req`）。
       - `out_req = req[node.id]`。
       - 若 `node.kind == 'bootstrap'`：解析 `locations.get(node.id)` 中的 `poseidon_agent_boot_(\d+)` 得到 `identity`（缺失则抛 `ValueError`），令 `has_atten = bool(boot_atten_factors.get(identity, 0) > 1 or boot_atten_k.get(identity, 0) > 0)`，`arg_req = minimum_level + (2 if has_atten else 0)`。
       - 否则若 `node.kind == 'mul'`：`c_args = [a for a in node.args if a in eager]`，`is_cp = len(c_args) == 1`，`drop = 2 if is_cp else multiply_levels`，`arg_req = out_req + drop`；若 `40 + (28 if is_cp else 40) + 1 >= q_bits[arg_req]`，递增 `arg_req` 直至满足 `q_bits[arg_req]` 余量。
       - 否则（`add`、`rotate`、`negate`）：`arg_req = out_req`。
       - 对每个密文前驱 `a in node.args`（`a in eager`）：`req[a] = max(req.get(a, minimum_level), arg_req)`。
   - **健全性断言**：对每个 `nid, lvl in req.items()`，断言 `lvl <= eager[nid]`（违反则抛 `ValueError`）。
   - **汇总统计 `summary`**：统计所有活节点（`nid in req and nid >= 0`）的 `total_live_nodes`、`lowered_nodes`（`req[nid] < eager[nid]`），以及按算子类型（`rotate`、`mul_cp`、`mul_cc`）统计下压前（`eager` 操作数层级）与下压后（`req` 对应操作数层级）的平均层级，并汇总 `enabled=True`。
2. 扩展 `plan_s2c_lazy_mulcp_reductions(..., alap_levels=None)`：
   - 当 `alap_levels is not None` 时，仅处理活节点（`node.id in alap_levels`），每个 `mul_cp` 叶子节点的产品层级记为 `products[node.id] = alap_levels[node.id] + 2, 40`（并断言 `40 + 28 + 1 < q_bits[alap_levels[node.id] + 2]`）；若在惰性合流阶段某个 `add` 的进位校验 `scale + 28 + (left + right - 1).bit_length() + 1 < q_bits[level]` 恰好因层级下压触发边界，按原固定点循环自动收缩该叶子（保证绝不越界）。
   - `alap_levels is None` 时行为与既有代码逐行一致。
3. 扩展 `_Emitter` 与 `emit`：
   - 新增可选参数 `s2c_alap_levels: bool = False`、`s2c_alap_summary: dict | None = None`。
   - 校验：启用 `s2c_alap_levels=True` 时要求固定 `S40` S2C（`self.s2c and self.ladder is None`；否则抛 `ValueError`）。
   - 发射规则（仅当 `s2c_alap_levels=True` 且节点在 `alap_levels` 中）：
     - 外部输入 `%arg{i}` 保持在 `boot['output_level']`（不改函数输入类型签名）；
     - `_s2c_boot`：
       - 若存在前置衰减（`factor > 1` 或 `k > 0`），在 `_s2c_mul_cp` 之前调用 `source = self.switch(source, self.boot['input_level_min'] + 2)`（将 `1/M` 明文编码与乘降压至 `L7 → L5`，`audit_plan` 与 `audit_runtime_plan_only` 沿 `modswitchc` 溯源完全兼容）；
       - `bootstrapc` 及后置 `XAVG` / `atten_post` 保持在 `(boot['output_level'], 40)`，确保既有双审计代码零改动通过；
     - 惰性 `mul` 叶子（`s2c_lazy_reduction` 的 `node.kind == 'mul'`）：调用 `self._s2c_product` 前先将密文操作数 `self.switch(first, plan.level)`；
     - 非惰性算子（`lower` / `_s2c_binary`）：
       - `rotate`、`negate`：执行前先 `self.switch(first, target_level)`；
       - `mul_cp`：执行前先 `self.switch(first, target_level + 2)`；
       - `add_cp`：执行前先 `self.switch(first, target_level)`；
       - `add_cc`：执行前先将两密文操作数均 `self.switch(..., target_level)`；
       - `mul_cc`：执行前先将两密文操作数均 `self.switch(..., target_level + self.multiply_levels)`。
     - 发射完成后若 `s2c_alap_summary is not None`，写入规划汇总及 `emitted_encodes=len(emitter.encodings)`、`emitted_constants=len(emitter.constants)`、`emitted_modswitches=len(emitter.modswitches)`。

### 2.3 混合旋转密钥策略：`export/poseidon_gpu_scale.py` 与 `export/templates/trace_model.py`

1. `export/poseidon_gpu_scale.py`：
   - `rotation_policy` 允许值扩展为 `('direct', 'naf_pow2', 'hybrid')`，新增可选参数 `rotation_min_uses: int = 4`（仅在 `rotation_policy == 'hybrid'` 时要求 `type(rotation_min_uses) is int and rotation_min_uses >= 2`，否则抛 `ValueError`）。
   - 当 `rotation_policy == 'hybrid'` 时，在 `emit` 发射循环前统计 `recorded.nodes` 中全部 `node.kind == 'rotate'` 的规范偏移 `shift = node.attrs['offset'][0] % slots`（以及 `boot_xavg_p` 中每个站点的 `XAVG` 步长）的出现频次 `raw_counts`：
     - 令 `hybrid_direct_offsets = frozenset(shift for shift, cnt in raw_counts.items() if cnt >= rotation_min_uses)`。
   - `_emit_rotate_steps(self, value, shift, tag)`：
     - 记 `norm = shift % self.slots`；
     - 若 `self.rotation_policy == 'direct'` 或（`self.rotation_policy == 'hybrid'` 且 `norm in self.hybrid_direct_offsets`），令 `steps = (norm,)`；
     - 否则令 `steps = decompose_rotation_naf(norm, self.slots)`。
     - 注意所有 `XAVG` 步长均为 `2` 的幂，`decompose_rotation_naf` 返回单步 `(norm,)`，在三种策略下发射完全一致。
   - `rotation_summary` 在 `hybrid` 模式下额外写入 `rotation_min_uses` 与 `hybrid_direct_count=len(emitter.hybrid_direct_offsets)`。
2. `export/templates/trace_model.py`：
   - `--rotation-policy` 选择项扩展为 `('direct', 'naf_pow2', 'hybrid')`（默认仍为 `'direct'`）。
   - 新增 `--rotation-min-uses`（`type=int, default=4`）。
   - 新增 `--s2c-alap-levels`（`action='store_true'`，默认 `False`）。
   - 透传 `rotation_min_uses`、`s2c_alap_levels`、`s2c_alap_summary` 给 `emit(...)`，并在启用 `--s2c-alap-levels` 时写出 `s2c_alap_summary.json`。

---

## 三、实验脚本与验收流程：`experiments/r20a_alap_bnfold_hybrid_eval.py`

提供 `--stage {mac, stage, a800}`，复用 R19d／R19f 冻结资产与辅助函数：

### 3.1 `--stage mac`（Mac 离线验证与放行）

运行四组离线对照并核验独立理想回放误差均 `≤ 1e-12`：
1. **ResNet-20 `q50p25` 基线对照（无 ALAP，仅 BN 前折）**：`cap=0.12, w=0.05, conv_schedule='factorized', boot_atten_mode='xavg_int', s2c_lazy_rescale=True, s2c_alap_levels=False, rotation='direct'`（核验与 R19f 同构且 `encode` 数下降）。
2. **ResNet-20 `q50p25` Arm 1（ALAP + BN 前折 + `direct`）**：同上开启 `s2c_alap_levels=True`、`rotation='direct'`。
3. **ResNet-20 `q50p25` Arm 2（ALAP + BN 前折 + `hybrid`）**：同上开启 `s2c_alap_levels=True`、`rotation='hybrid'`、`rotation_min_uses=4`。
4. **BERT Layer 0 `q43` Arm 3（ALAP + `naf_pow2`）**：复用 R19d 冻结 BERT 配置（`s2c_v4, token_layout='multi_token', conv_schedule='standard', boot_atten_mode='pow2', cap=0.24, w=0.05, s2c_lazy_rescale=True, rotation='naf_pow2'`），同时对比 `s2c_alap_levels=False` 与 `s2c_alap_levels=True`，在全部 4 条冻结样本（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`）上校验独立理想回放差 `≤ 1e-12` 与幅值检查通过。

**Mac 放行线（全部满足输出 `R20A_MAC_PASS`，否则停机报 `R20A_BLOCKED_MAC_GATE`）**：
- **Arm 1（ResNet-20 `q50p25` ALAP + BN 前折 + `direct`）**：
  - `boots == 25`，`ops['rotatec'] == 1213`，`ops['rescalec'] == 593`，`rotation_summary['distinct_offsets'] == 77`；
  - `emitted_encodes <= 2600`（较 R19f 的 `3,059` 下降至少 `450` 个）；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 13.5`（较下压前严格下降 `≥ 2.5` 层）；
  - `train:0` 独立理想回放误差 `≤ 1e-12`（相对 eager 与 R19c 冻结参考），校准与测试幅值 `sites_over_0p90 == 0`。
- **Arm 2（ResNet-20 `q50p25` ALAP + BN 前折 + `hybrid`, `min_uses=4`）**：
  - `boots == 25`，`ops['rescalec'] == 593`，`rotation_summary['distinct_offsets'] <= 52`（预期 `49`），`ops['rotatec'] <= 1300`（预期 `1,277`），`emitted_encodes <= 2600`，`train:0` 独立理想回放误差 `≤ 1e-12`。
- **Arm 3（BERT Layer 0 `q43` ALAP + `naf_pow2`）**：
  - `boots == 58`，`ops['rescalec'] == 409`，`ops['rotatec'] == 1450`，`rotation_summary['distinct_offsets'] == 28`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 17.5`（较下压前严格下降 `≥ 2.5` 层）；
  - 4 条冻结样本独立理想回放误差均 `≤ 1e-12`。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R20A_MAC_PASS`，打包三个 Arm 目录至 `$PT_RESULTS/r20a/stage/`：
- **Arm 1**：`resnet20-q50-alap-direct`
- **Arm 2**：`resnet20-q50-alap-hybrid`
- **Arm 3**：`bert-layer0-q43-alap`

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R20A_BLOCKED_A800_JOB`，不新建也不取消任何 Slurm 作业。
- 执行顺序（每 Arm 间调用 `_settle_gpu`）：
  1. **Arm 1**：`resnet20-q50-alap-direct`（`--s2c-profile s2c-first-degree59-da2-q50p25`，`--fixtures train0.json,train0.json` 两遍冷／稳态实测）；
  2. **Arm 2**：`resnet20-q50-alap-hybrid`（`--s2c-profile s2c-first-degree59-da2-q50p25`，`--fixtures train0.json,train0.json` 两遍冷／稳态实测）；
  3. **Arm 3**：`bert-layer0-q43-alap`（`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`，`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测，对齐 R19d 口径）。
- 每个 Arm 须通过 `audit_plan` 与 `audit_runtime_plan_only` 双审计、`host_boot_instructions == 0`、逐遍 `runtime-trace` 逐站 Boot 匹配、准确 Q/P 素数匹配，并完整记录：`online_execution_ms`、`first_boot_ms`、`steady_boot_median_ms`、`encode_submission_ms`、`key_generation_ms`、`shared_init_ms`、`shared_setup_ms`、`process_wall_s`、`rotation_keys`、`allocated_peak_bytes`、`gpu_peak_mib`、实部 `max_abs_real` / `rel_L2`、虚部 `max_abs_imag`、`J_real` / `J_imag`、`predicted_class`（ResNet-20）、Tier-2 判定（BERT）、`original_tolerance_passed` 及 `formal_security = "NOT_MET"`。
- **阶段判定**：
  - 全部 3 个 Arm 双审计与真密文解码成功，且同时满足：
    - **Arm 1**：`native_boot_instructions == 25`、`rotation_keys == 77`、Pass 2 `online_execution_ms <= 3450.0`、`encode_submission_ms <= 185000.0`、两遍分类均为 `6`、两遍 `rel_L2 <= 7.0e-4`、`max_abs_real <= 1.1e-2`、`max_abs_imag <= 1.0e-5`；
    - **Arm 2**：`native_boot_instructions == 25`、`rotation_keys <= 52`、`key_generation_ms <= 48000.0`、`encode_submission_ms <= 185000.0`、Pass 2 `online_execution_ms <= 3550.0`、两遍分类均为 `6`、两遍 `rel_L2 <= 7.0e-4`、`max_abs_real <= 1.1e-2`、`max_abs_imag <= 1.0e-5`；
    - **Arm 3**：`native_boot_instructions == 58`、`rotation_keys == 28`、四样本 `online_execution_ms` 中位数 `<= 3750.0`、**BERT Tier-2 PASS**（三留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）；
    判定为 **`R20A_FULL_PASS`**；
  - 若全部 3 个 Arm 完成双审计与真密文解码但任一性能或精度指标未达标，判定为 **`R20A_A800_COMPLETE_PARTIAL`**；
  - 写出 `$PT_RESULTS/r20a/a800-summary.json`（含与 R19d BERT 及 R19d／R19e／R19f ResNet-20 的完整对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r20a_alap_bnfold_hybrid.py`

- **T1 (`test_t1_bn_scale_fold_mask_deduplication`)**：对两层相同几何布局、不同非零 `scale` 的 `conv2d_mux(..., factorized=True)` 核验：
  - 相对 `factorized=False` 独立理想回放误差 `≤ 1e-12`（并单独核验 `scale` 含 `0` 通道时理想回放仍精确一致 `≤ 1e-12`）；
  - 两层非零 `scale` 合并录制后 Step 4 掩码均为纯 `{0.0, 1.0}` 常量，唯一常量数严格低于未折叠基线，且操作次数（`rot`、`mul_cp`、`add`）完全不变。
- **T2 (`test_t2_plan_s2c_alap_levels_and_lazy_interaction`)**：在含高余量分支、多扇出节点、惰性 `S68` 归约与衰减 Boot 的固定 `S40` S2C 图上核验：
  - `plan_s2c_alap_levels` 对全部活节点满足 `req[nid] <= eager[nid]`，非关键分支与高余量旋转／乘降／编码层级严格下降；
  - 开启 `s2c_alap_levels=True` + `s2c_lazy_rescale=True` 发射的 MLIR：
    - 独立理想回放误差相对急切模式 `≤ 1e-12`；
    - 前置衰减乘法压至 `L7 -> L5`，Boot 后 `XAVG`／`atten_post` 留在 `(output_level, 40)`；
    - `audit_plan` 与 `audit_runtime_plan_only`（含 `transfer` 包装）双审计零改动通过；
    - 非 `s2c` 或 `s2c_ladder` 模式传入 `s2c_alap_levels=True` 抛 `ValueError`。
- **T3 (`test_t3_hybrid_rotation_policy`)**：构造含高频与低频非 2 次幂偏移及 `XAVG` Boot 的录制图，核验：
  - `rotation_policy='hybrid'`（`rotation_min_uses=3` / `4`）下，频次 `≥ min_uses` 的偏移保持单步直旋，频次 `< min_uses` 的偏移拆解为 NAF 2 次幂步长，唯一旋转偏移数严格低于 `direct`，总旋转数严格低于 `naf_pow2`；
  - `XAVG` 步长保持单步且通过双审计；独立理想回放误差 `≤ 1e-12`；非法 `rotation_min_uses`（`< 2` 或非 `int`）抛 `ValueError`。
- **T4 (`test_t4_repack_standalone_alap_bnfold_hybrid_dual_audit`)**：对小型 CNN（2 层连续同布局 `conv2d + bn + act`，触发衰减 Boot 与 `XAVG`）调用 `repack_program(..., conv_schedule='factorized', boot_atten_mode='xavg_int')`，分别以 `(--s2c-lazy-rescale)`、`(--s2c-lazy-rescale --s2c-alap-levels)` 与 `(--s2c-lazy-rescale --s2c-alap-levels --rotation-policy hybrid --rotation-min-uses 2)` 运行 `trace_model.py`，核验：
  - `s2c_alap_summary.json` 落盘，编码数与平均旋转层级严格下降；
  - 全部通过 `audit_plan` 与 `audit_runtime_plan_only` 双审计，且独立理想回放误差均 `≤ 1e-12`。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r20a_*.py' -v
   ```
2. 定向既有回归（不修改旧测试，0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest \
     pt_agent/tests/test_r4_conv.py \
     pt_agent/tests/test_poseidon_gpu_repack.py \
     pt_agent/tests/test_r18a_accuracy_mask_naf.py \
     pt_agent/tests/test_r19a_s2c_gpu_v4.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r19c_s2c_opt.py \
     pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py \
     pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py \
     pt_agent/tests/test_r19f_xavg_int_atten.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20a_alap_bnfold_hybrid_eval \
     --stage mac --output "$PT_RESULTS/r20a"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20a_alap_bnfold_hybrid_eval \
     --stage stage --output "$PT_RESULTS/r20a" --mac-summary "$PT_RESULTS/r20a/mac-summary.json"
   ```
4. A800 真密文三档实测（仅在 `R20A_MAC_PASS` 后，上传 `stage/` 到现有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r20a_alap_bnfold_hybrid_eval \
     --stage a800 --root "$REMOTE_R20A_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r20a/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

# R19f：跨副本 Boot 噪声平均（XAVG）、整数加链衰减与 ResNet-20 稳态精度提速

日期：2026-12-01  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R19e 将 ResNet-20 `q50p25` 的在线耗时压至 `3.970 s`（`Rotate` 从 `2,136 ms` 降至 `720 ms`，`Rescale` 从 `1,267 ms` 降至 `590 ms`，直接旋转密钥从 `214` 降至 `77`，显存峰值从 `53.08 GiB` 降至 `39.89 GiB`），但实部最大误差仍为 `8.30e-3`、虚部反弹至 `1.33e-5`（`cap=0.06` 时进一步升至 `1.22e-2 / 3.43e-5`）。

结合 R19d/R19e 五组 A800 解码结果与 `sweep-q50p25-low.json` 标定剖析，得到三项可被同一套零深度算子机制一并消除的物理原因：

1. **单副本自倍增放大随机底噪与 slot 0 尖峰**：ResNet-20 的全部 25 处 `MuxLayout` Boot 输入在 32,768 槽内天然携带 `p` 份完全相同的副本（Layer 1 `p=2`，Layer 2 `p=4`，Layer 3 与 `minimax_comp` `p=8`）。既有后置恢复做 `k` 次 `v + v` 自倍增，把各槽独立随机底噪按 `2^k` 相干放大，同时将集中在 slot 0 的 `4.70e-6`（`q50p25`）/ `4.2e-5`（`q43`）虚部尖峰整倍送入输出（五组 A800 实测虚部与 `linear.weight[:, 0]` 余弦相似度达 `0.91–0.997`）。把前 `log2(r_avg)` 次自倍增替换为跨副本旋转累加 `v + v.rotate(2^j * block)`，在零额外 Q 深度、零额外 `mul_cp`、零额外 `Rescale`、零新增 Galois 密钥（`4096 / 8192 / 16384` 已在既有 `77` 密钥中）且保持理想明文回放 `0` 误差的前提下，直接将随机底噪压低 `√2 / 2 / 2√2` 倍，并将 Layer 3 及 `minimax_comp` 的 slot 0 实/虚尖峰稀释 `8×`。
2. **`2^k` 二倍量化浪费**：幂次衰减 `2^k` 相邻档位相差 `2×`，使输入幅值被迫在 `[0.5·cap, 1.0·cap]` 间粗粒度跳变。将后置恢复泛化为任意正整数 `M = r_avg * q`（前置 `1/M` 编码在 `pt_scale=28`，后置先做 `r_avg` 跨副本累加再做二进制加链 `addcc` 恢复 `q` 倍），令 `M_i = p_i * ceil(peak_i / (p_i * cap))`，零额外 Q 深度即可把全 25 处 Boot 全部对齐到全部 `p_i` 副本平均并精确贴合最优幅值 `cap = 0.10`。
3. **首样本 Boot 冷启动尖峰**：R19e 逐站轨迹显示 `q50p25` 稳态单次 Boot 为 `30.0–30.6 ms`，但第 1 次 Boot 存在 `333.9 ms`（`cap=0.12`）至 `1,042.7 ms`（`cap=0.06`）的一次性冷尖峰。复用既有运行器 `--fixtures` 连续跑 2 遍 `train:0`（第 1 遍冷启动与历史口径对齐，第 2 遍测稳态在线耗时，仅多花约 `3.5 s`），即可同时记录冷启动与稳态延迟。

本轮目标：零底层库改动、零二进制重编、零新 Slurm 作业申请，完成静态 `MuxLayout` 副本周期传播、跨副本噪声平均（`XAVG`）+ 整数加链衰减发射与双审计、Mac 离线验证及现有健康 A800 作业 `5475094`（`gpu2`）两遍实测，将 ResNet-20 `q50p25` 虚部压回 `≤ 1.0e-5`、实部压低至 `≤ 6.5e-3`（且严格优于 R19e 的 `8.30e-3`）、稳态在线耗时压至 `≤ 3.9 s` 并保持 `≤ 26` Boot 与 `≤ 80` 直接旋转密钥。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/lower.py`
2. `DSL/DSL_agent/scripts/pt_agent/plan.py`
3. `DSL/DSL_agent/scripts/pt_agent/export/package.py`
4. `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
5. `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
6. `DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`
7. `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`
8. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r19f_xavg_int_atten_and_resnet20_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r19f_xavg_int_atten.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp` 及任何已有 `compiler_profiles/` 目录。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_u2_*.py`、`test_u3_*.py`、`test_poseidon_gpu_*.py`、`test_r18a_*.py`、`test_r19a_*.py`–`test_r19e_*.py`）与既有的 `r19a`–`r19e` 实验脚本。
- 禁止修改冻结权重、`approximations.json` 或 `program.ptdsl` 的算术定义。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准、验证或周期判定；禁止读取 CIFAR 报告集 `test[0:8000]` 或 SST-2 确认/报告集 `2000..3871`。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装/下载外部包或数据、禁止修改网络/SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r19f/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 静态 `MuxLayout` 副本周期传播：`lower.py` 与 `plan.py`

1. `lower.py`：
   - 在每条语句 lowering 产出 `(value, layout)` 之后，若后端对象具备 `observe_layout` 属性，则调用 `b.observe_layout(value, layout)`。该钩子对无此属性的既有后端为空操作，且绝不向 `recorder.calls` 插入任何算术调用。
2. `plan.py`：
   - 新增静态周期计算函数 `collect_static_periods(program, weights, *, recorder=None, inner=None, profile="qwen48", frontend_normalize=None, frozen_approximations=None, conv_schedule="standard") -> list[int]`（当 `recorder` / `inner` 缺省时内部调用 `_record_candidate` 获取），通过轻量 `_PeriodBackend(Backend)`（不分配密文槽数组，与 `recorder.calls` 逐调用 1:1 对齐，结构与 `collect_calibration_peaks` 的 `_PeakBackend` 相同）返回与 finalized `inner` 节点一一对应的 `node_periods: list[int]`（每个元素为整除 `slots` 的 `2` 的幂，默认 `1`）：
     - 规则（纯代数静态推导，完全独立于校准样本数值）：
       - 任何 `MuxLayout` 输出经 `observe_layout(value, layout)` 直接将其当前周期与对应调用记录设为 `layout.p`（`2` 的幂且 `1 <= layout.p <= slots`）；`MultiMuxLayout` 按块设为其各块 `block.p`；其余布局（`FlatLayout`、`MultiFlatLayout`、`TokenLayout`、`MultiTokenLayout`、`ScoreLayout`、`MultiScoreLayout`、`RawLayout` 等）设为 `1`。
       - 算术调用推导：
         - `input` 初始周期为 `1`（紧随其后的 `pack` 语句经 `observe_layout` 赋予布局周期）；
         - `neg`、`rot`、`boot` 继承唯一密文前驱周期；
         - `add`、`sub`、`mul_cc` 取两密文前驱周期的最小值（均为 `2` 的幂，即最大公约数）；
         - `add_cp`、`mul_cp` 对常量向量 `vec` 求最大 `2` 的幂周期 `c_p`（标量或全槽相等为 `slots`；否则从 `p = slots // 2` 向下折半检查 `np.array_equal(arr[:-block], arr[block:])`，其中 `block = slots // p`），结果周期取 `min(密文前驱周期, c_p)`。
       - 按 `getattr(inner, 'remap', None)` 将各调用周期映射到 finalized `inner` 节点（同一 CSE 节点取最大已证周期，并参照 `collect_calibration_peaks` 同步处理 `extra` 中的 `neg` 节点）。
   - 双重保险校核：当启用 `boot_atten_mode == 'xavg_int'` 且提供 `calibration_inputs` 时，在 `plan_program` 中对所有标称周期 `p = node_periods[node] > 1` 的计划 Boot 节点（`node in covered`）额外断言每个校准样本满足 `max|v[..., :-block] - v[..., block:]| <= 1e-12`（`block = slots // p`）；若任一站点不满足则抛 `PlanError`。

### 2.2 整数加链衰减与 `XAVG` 规划：`plan.py`、`export/package.py`、`export/gpu.py`

引入可选关键字参数 `boot_atten_mode: str = 'pow2'`，允许取值 `('pow2', 'xavg_int')`，默认 `'pow2'` 保持全部既有代码路径与测试逐项不变：

1. `plan.py`：
   - 新增纯函数：
     ```python
     def s2c_integer_attenuation(peak: float, cap: float, period: int = 1) -> tuple[int, int]:
         """Return (factor M, xavg r_avg) with r_avg a power-of-two dividing both M and period."""
     ```
     规则：
     - 校验 `peak` 有限非负、`0 < cap <= 0.95`、`period >= 1` 为 `2` 的幂。
     - 若 `peak <= cap`，返回 `(1, 1)`（零前置乘法）。
     - 否则设 `p = period`，令 `M = p * max(1, math.ceil(peak / (p * cap)))`；若因浮点舍入导致 `peak / M > cap`，令 `M += p`。
     - 校验 `2 <= M <= (1 << 28)`（超出或参数非法均抛 `ValueError`）。
     - 返回 `(M, p)`（此时 `p` 整除 `M`，全部 `p` 份副本均参与跨副本噪声平均）。
   - `express(..., boot_atten_mode='pow2', node_periods=None)`：
     - 当 `boot_atten_mode == 'pow2'` 时保持原逻辑完全不变。
     - 当 `boot_atten_mode == 'xavg_int'` 且 `s2c` 且 `node_peaks is not None` 时：
       - 仅支持固定 `S40` 模式（`mode == 's2c_v4'`；对 `s2c_ladder` 抛 `ValueError`）。
       - 对每个 `node in sorted(covered)` 记 `key = str(merged.get(node, node))`，计算 `p = 1 if node_periods is None else node_periods[node]` 与 `M, r_avg = s2c_integer_attenuation(node_peaks[node], cap, p)`：
         - 若 `M > 1`：写入 `boot_atten_factors[key] = M`，写入 `boot_atten_k[key] = (M - 1).bit_length()`（保持 `RefreshBackend` 的 `2 Q` 前置层级检查完全兼容），且当 `r_avg > 1` 时写入 `boot_xavg_p[key] = r_avg`。
       - 在 `result['levels']` 写入 `'boot_atten_mode': 'xavg_int'`，并在 `result` 写入 `boot_atten_factors` 与 `boot_xavg_p`。
   - `plan_program(..., boot_atten_mode='pow2')` 与 `plan_package(..., boot_atten_mode='pow2')` 校验并透传 `boot_atten_mode`（`plan_package` 若 `program.header.placement != 'program-plan'` 且 `boot_atten_mode != 'pow2'` 则抛 `PlanError`）。
2. `export/package.py` 与 `export/gpu.py`：
   - `export_package(..., boot_atten_mode='pow2')`、`repack(..., boot_atten_mode='pow2')`、`repack_program(..., boot_atten_mode='pow2')` 校验并透传 `boot_atten_mode`；非默认时在 `config/model.json` 写入 `boot_atten_mode`。
   - `export/gpu.py` CLI 新增 `--boot-atten-mode {pow2,xavg_int}`（默认 `pow2`）。

### 2.3 MLIR 发射与恢复加链：`export/poseidon_gpu_scale.py` 与 `export/templates/trace_model.py`

1. `export/poseidon_gpu_scale.py`：
   - `_Emitter.__init__` 与 `emit` 新增可选参数 `boot_atten_factors=None`（`dict[int, int]`：`identity -> M`）与 `boot_xavg_p=None`（`dict[int, int]`：`identity -> r_avg`）。默认 `None` 时行为完全不变。
   - 新增辅助方法 `_emit_rotate_steps(self, value, shift, tag)`（复用 `rotation_policy` 的 `direct` / `naf_pow2` 逻辑，统计 `self.rotation_offsets` 与 `self.total_rotates`），令 `_rotate` 与跨副本平均共享同一套偏移记账。
   - 新增 `_emit_post_boot_atten_factor(self, value, factor, xavg_p, identity)`：
     - 校验 `type(factor) is int and 1 <= factor <= (1 << 28)`，`type(xavg_p) is int and xavg_p >= 1 and (xavg_p & (xavg_p - 1)) == 0 and self.slots % xavg_p == 0 and factor % xavg_p == 0`。
     - 若 `factor == 1`，直接返回 `value`。
     - 记 `tag = f'poseidon_agent_atten_post_{identity}'`。
     - **阶段 A（跨副本噪声平均）**：当 `xavg_p > 1` 时，令 `step = self.slots // xavg_p`，循环 `xavg_p.bit_length() - 1` 次：
       - `shifted = self._emit_rotate_steps(value, step, tag=tag)`
       - `value = self.operation('addcc', (value, shifted), value.level, value.scale, tag=tag)`
       - `step *= 2`
     - **阶段 B（二进制加链恢复 `q = factor // xavg_p`）**：
       - `base = value`
       - `acc = base`
       - 对 `bit` 遍历 `bin(q)[3:]`：
         - `acc = self.operation('addcc', (acc, acc), acc.level, acc.scale, tag=tag)`
         - 若 `bit == '1'`：`acc = self.operation('addcc', (acc, base), acc.level, acc.scale, tag=tag)`
     - 返回 `acc`。
     - 兼容性保证：当 `xavg_p == 1` 且 `factor == 2^k` 时，发出的 `addcc` 序列与原 `_emit_post_boot_atten(value, k, identity)` 逐行一致。
   - `_s2c_boot`：
     - 若 `self.boot_atten_factors` 含 `identity` 或 `self.boot_xavg_p` 含 `identity`：
       - 仅允许 `self.ladder is None`（非阶梯模式），读取 `factor = self.boot_atten_factors.get(identity, 1 << k)` 与 `xavg_p = self.boot_xavg_p.get(identity, 1)`。
       - 当 `factor > 1` 时，前置以 `pt_scale = 28` 编码常量 `1.0 / factor`（名称 `f'poseidon_atten_inv_m{factor}'`，值 `np.full(self.slots, 1.0 / factor, dtype=np.float64)`），校验 `factor <= (1 << 28)`，调用 `_s2c_mul_cp(source, scalar, f'poseidon_agent_atten_pre_{identity}')`。
       - `bootstrapc` 之后调用 `_emit_post_boot_atten_factor(value, factor, xavg_p, identity)`。
     - 否则走原 `boot_atten_k` 路径完全不变。
2. `export/templates/trace_model.py`：
   - 读取可选 `boot_atten_factors = {int(n): int(m) for n, m in plan.get('boot_atten_factors', {}).items()}` 与 `boot_xavg_p = {int(n): int(p) for n, p in plan.get('boot_xavg_p', {}).items()}`。
   - 透传给 `emit(...)`。
   - 写 `agent_boot_trace.json` 时，若存在 `boot_atten_factors` / `boot_xavg_p`，在对应站点行附加 `atten_factor`（int）与 `atten_xavg`（int，仅当 `> 1` 时一并写 `atten_block = config['slots'] // xavg_p`）。

### 2.4 双审计支持：`export/poseidon_gpu_boot.py`

保持所有既有 `atten_k` 审计路径 100% 兼容，同时扩展 `audit_plan` 与 `audit_runtime_plan_only`（及 `audit_compile_runtime_plan_only`）支持 `atten_factor` 与 `atten_xavg`：

1. `audit_plan`：
   - 解析 lowered MLIR 时同步提取 `ckks.rotatec` 的整数偏移属性（匹配 `offset = array<i64: (\d+)>`），并在 `any(row.get('atten_k') or row.get('atten_factor') for row in planned.values())` 时构建 `consumers` 表。
   - 读取站点声明 `factor = planned[node].get('atten_factor')`、`xavg = planned[node].get('atten_xavg', 1)`、`block = planned[node].get('atten_block')`。
   - 若声明了 `atten_factor`（此分支优先于 `atten_k` 分支，因为 `atten_k` 仍写入供 `RefreshBackend` 兼容）：
     - 要求 `s2c`、`not fused`、`not k`、`node not in inverse`、`not planned[node].get('boot_scale_align')`、`not planned[node].get('input_scale_override')`、`type(factor) is int and 2 <= factor <= (1 << 28)`、`xavg` 为整除 `factor` 与 `slots` 的 `2` 的幂、且当 `xavg > 1` 时 `block == slots // xavg`。
     - 校验前置 `atten_pre` 编码的标量值为 `1.0 / factor`（通过 `scalar_values[value_id(encoded)] = 1.0 / factor`，bundle 校验精确比对），并通过 `pt_scale = s2c_alignment(operand, product, plain, node, allow_s28=True)` 校验 `factor <= (1 << pt_scale)`。
     - 校验后置 `atten_post` 链（因为 `slots` 与 `xavg` 均为 `2` 的幂，各 `XAVG` 步长均为单个 `2` 的幂，在 `direct` 与 `naf_pow2` 下均发射单条 `ckks.rotatec`）：
       - **阶段 A（`log2(xavg)` 步跨副本平均）**：初值 `current = output`、`step = slots // xavg`；每步要求 `value_id(current) not in final_ids`，`set(consumers[current])` 恰含两个用户：`rot`（`ckks.rotatec(current)`，偏移 `step`，带 `atten_post` 标记，`value_id(rot) not in final_ids` 且 `set(consumers[rot]) == {nxt}`）与 `nxt`（`ckks.addcc(current, rot)`，带 `atten_post` 标记）；推进 `current = nxt`、`step *= 2`。令 `base = current`、`acc = base`、`q = factor // xavg`。
       - **阶段 B（`q` 的二进制加链）**：若 `q > 1`，要求 `value_id(base) not in final_ids`，记录 `expected_base_users = set()`，遍历 `idx, bit in enumerate(bin(q)[3:])`：
         - 翻倍步：当 `idx == 0` 时在 `consumers[base]` 中找唯一 `ckks.addcc(base, base)`（带 `atten_post` 标记）并加入 `expected_base_users`；当 `idx > 0` 时要求 `value_id(acc) not in final_ids`、`set(consumers[acc])` 唯一且为 `ckks.addcc(acc, acc)`（带 `atten_post` 标记）；令 `acc = user`。
         - 若 `bit == '1'`：要求 `value_id(acc) not in final_ids`、`set(consumers[acc])` 唯一且为 `ckks.addcc(acc, base)`（带 `atten_post` 标记），将该用户加入 `expected_base_users`，令 `acc = user`。
         - 循环结束后校验 `set(consumers[base]) == expected_base_users`（确保 `base` 的 `popcount(q)` 个消费者全部留在加链内部，零外泄）。
       - 最终无论 `q == 1` 或 `q > 1`，校验 `consumers[acc]` 中无多余 `atten_post` 标记。
     - 在返回的审计条目 `entry` 中写入 `atten_factor` 与 `atten_xavg`（当 `xavg > 1` 时一并写 `atten_block = slots // xavg`）。
2. `audit_runtime_plan_only`（及 `audit_compile_runtime_plan_only`）：
   - `audit_compile_runtime_plan_only` 将 `row.get('atten_factor', 0)` 同样视作原生衰减站点以检查 `native_scale_log2`。
   - 对每个 `boot` 输出 `output`，记 `slots = spec['context']['poly_degree'] // 2`：
     - **阶段 A（`XAVG`）**：`current = output`、`xavg = 1`、`expected_step = None`；当 `current not in final_ids` 且 `len(consumers[current]) == 2` 时，检查两消费者是否恰为 1 个 `op == 'rotate'`（`inputs == [current]`，其 `attrs['steps']` 为满足 `0 < step < slots` 的整数且若 `expected_step is not None` 则 `step == expected_step`，其输出 `rot_out not in final_ids` 且 `consumers[rot_out] == [add_step]`）与 1 个 `op == 'add_cc'`（两输入恰为 `{current, rot_out}`）；校验 `rot_out` 与 `add_out` 保持 `(profile['output_level'], 40)`；更新 `first_step`（首步）、`expected_step = step * 2`、`xavg *= 2`、`current = add_out`。循环结束若 `xavg > 1`，断言 `slots % xavg == 0` 且 `first_step == slots // xavg`。
     - **阶段 B（`q` 二进制加链）**：令 `base = current`、`acc = base`、`q = 1`、`base_chain_users = set()`。若 `consumers[base]` 中存在 `op == 'add_cc'` 且 `inputs == [base, base]` 的翻倍步 `dbl`（多于 1 个则抛错）：要求 `base not in final_ids`，记录 `dbl['ordinal']` 到 `base_chain_users`，令 `acc = str(dbl['output'])`、`q = 2`（校验 `(output_level, 40)`）；随后循环检查 `acc not in final_ids` 且 `len(consumers[acc]) == 1` 的唯一消费者 `user`：
       - 若为 `add_cc(acc, acc)`：令 `acc = str(user['output'])`、`q *= 2`；
       - 若为 `add_cc(acc, base)` 或 `add_cc(base, acc)`：记录 `user['ordinal']` 到 `base_chain_users`，令 `acc = str(user['output'])`、`q += 1`；
       - 否则跳出；每步校验 `(output_level, 40)` 与 `xavg * q <= (1 << (28 if s2c else 16))`。
       - 循环结束后断言 `{s['ordinal'] for s in consumers[base]} == base_chain_users`（保证 `base` 无链外泄漏）。
     - 记 `factor = xavg * q`，当 `xavg == 1` 且 `q` 为 `2` 的幂时 `k = q.bit_length() - 1`，否则 `k = (factor - 1).bit_length()`（`factor > 1`）或 `0`；写入 `atten_k`、`atten_factor`、`atten_xavg` 到每个 boot 审计条目。
     - **前置标量与 `transfer` 溯源校验**：当 `factor > 1` 时，沿 `boot` 输入经 `mod_switch`／`transfer` 溯源至 `rescale -> mul_cp`，校验设备端明文与乘积层级及 `(28, 68, 40)` 尺标后，对设备端明文 ValueId 沿 `kind == 'transfer'` 步骤按位置映射 `zip(inputs, outputs)` 溯源至原 host `encode`／`prepare_plaintext`（`payload.kind == 'bundle'`）的 ValueId，在 bundle 中核验其全部槽值精确等于 `1.0 / factor`（多处 Boot 共享同一编码 ValueId 时若期望标量冲突则抛 `ValueError`）。
   - 当 `earth_boots` 任一行含 `atten_factor` 或 `atten_xavg` 时，按多重集 `Counter((input_level, atten_factor, atten_xavg))`（`not match_levels` 时去掉 `input_level`）与 `earth_boots` 精确匹配（未声明 `atten_factor` 的行按 `1 << atten_k if atten_k else 1`、未声明 `atten_xavg` 的行按 `1` 计）；否则沿用原有 `(input_level, atten_k)` 匹配，确保全部既有测试零改动通过。

---

## 三、实验脚本与验收流程：`experiments/r19f_xavg_int_atten_and_resnet20_eval.py`

提供 `--stage {mac, stage, a800}`，复用 R19a–R19e 资产与辅助函数：

### 3.1 `--stage mac`（Mac 离线网格、放行与 BERT 零回退核验）

1. ResNet-20 `s2c_q50p25`（`conv_schedule='factorized'`、`boot_atten_mode='xavg_int'`、`rotation='direct'`）：
   - `cap in (0.08, 0.10, 0.12)` × `atten_noise_weight in (0.0, 0.02, 0.05)`，共 `9` 组。
2. ResNet-20 `s2c_v4`（`conv_schedule='factorized'`、`boot_atten_mode='xavg_int'`、`rotation='direct'`）：
   - `cap = 0.24` × `atten_noise_weight in (0.0, 0.02, 0.05)`，共 `3` 组。
3. BERT Layer 0 回归核验（`s2c_v4`、`token_layout='multi_token'`、`conv_schedule='standard'`、`boot_atten_mode='xavg_int'`、`rotation='naf_pow2'`、`cap = 0.24`、`atten_noise_weight = 0.05`），共 `1` 组：
   - 核验 BERT 全部 `58` 个 Boot 的静态周期均为 `1`（零跨副本旋转发出），`ops['rescalec'] == 409`，`rescale_fusion['rescales_eliminated'] == 2423`，四样本独立理想回放误差均 `≤ 1e-12`。
4. **Mac 放行线（全部满足输出 `R19F_MAC_PASS`，否则停机报 `R19F_BLOCKED_MAC_GATE`）**：
   - ResNet-20 `s2c_q50p25`（`cap = 0.10` 与 `cap = 0.12` 各自至少 1 组通过）：
     - `boots <= 26`
     - `rotation_summary['distinct_offsets'] <= 80`（核验 `XAVG` 不新增任何 Galois 旋转密钥，预期仍为 `77`）
     - `ops['rotatec'] <= 1260`
     - `ops['rescalec'] <= 620`
     - 全部 Boot 站点满足 `atten_xavg >= 2`（Layer 1 `2`、Layer 2 `4`、Layer 3 `8`）且 `atten_factor % atten_xavg == 0`
     - `train:0` 独立理想回放相对 `eager` 及 R19c 冻结参考误差均 `≤ 1e-12`，且所有校准与测试 Boot 输入峰值 `<= min(0.90, 1.35 * cap)`、`sites_over_0p90 == 0`。
   - ResNet-20 `s2c_v4`（`cap = 0.24` 至少 1 组通过）：
     - `boots <= 90`、`distinct_offsets <= 80`、`ops['rotatec'] <= 1450`、`ops['rescalec'] <= 700`、每个衰减站点（`atten_factor > 1`）的 `atten_xavg` 等于其静态周期且 `atten_factor % atten_xavg == 0`、衰减站点中启用 `atten_xavg >= 2` 的占比 `≥ 90%`（`peak <= cap` 的未衰减站点按 §2.2 保持零前置乘法与 `atten_factor == atten_xavg == 1`）、`max_math_error <= 1e-12`。
   - BERT Layer 0 回归全部通过。
5. 候选选择 `choose_r19f_candidate(cases, *, cap, extra_boots=1)`：
   - 在通过上述放行线的 `cap` 候选内，设 `min_boots = min(boots)`，在 `boots <= min_boots + extra_boots` 子集中按 `(sum_atten_factor, boots, atten_noise_weight)` 取最小，其中 `sum_atten_factor = sum(plan['boot_atten_factors'].values())`（未衰减站点按 `1` 计）。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R19F_MAC_PASS`，读取冻结 `sweep-q50p25-low.json` 与 `sweep-q43-low.json`，打包三个 Arm 目录（含可选 `naf_pow2` 显存回退 trace）：
- **Arm 1**：`resnet20-q50-xavg-cap010`（`s2c_q50p25`，`cap = 0.10`，`extra_boots = 1`）
- **Arm 2**：`resnet20-q43-xavg-cap024`（`s2c_v4`，`cap = 0.24`，`extra_boots = 2`）
- **Arm 3（条件 Arm）**：`resnet20-q50-xavg-cap012`（`s2c_q50p25`，`cap = 0.12`，`extra_boots = 1`）

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 两遍实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R19F_BLOCKED_A800_JOB`，不新建也不取消任何 Slurm 作业。
- **两遍稳态执行方式**：每个执行的 Arm 通过运行器已有的多样本接口 `--fixtures train0.json,train0.json --reports pass1-report.json,pass2-report.json --decodeds pass1-decoded.json,pass2-decoded.json --traces pass1-trace.csv,pass2-trace.csv` 在同一次共享初始化进程内连续跑两遍 `train:0`：
  - **Pass 1**：冷启动首遍（与 R19a/R19c/R19d/R19e 口径对齐）；
  - **Pass 2**：去冷启动稳态在线耗时（消除第 1 次 Boot 的一次性 CUDA 冷尖峰）。
- 执行顺序（每 Arm 间调用 `_settle_gpu`）：
  - **Arm 1**：`resnet20-q50-xavg-cap010`（`--s2c-profile s2c-first-degree59-da2-q50p25`）；
  - **Arm 2**：`resnet20-q43-xavg-cap024`（`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`）；
  - **Arm 3（条件触发）**：仅当 Arm 1 的 `max_abs_real > 6.0e-3` 时运行 `resnet20-q50-xavg-cap012`（`--s2c-profile s2c-first-degree59-da2-q50p25`）；若 Arm 1 已满足 `max_abs_real <= 6.0e-3`，记 `skipped_reason = "arm1_max_abs_real_le_6e-3"` 并直接跳过。
- 每执行 Arm 均须通过 `audit_plan` 与 `audit_runtime_plan_only` 双审计、`host_boot_instructions == 0`、两遍 `runtime-trace` 逐站 Boot 匹配、准确 Q/P 素数匹配，并完整记录 Pass 1 / Pass 2 的 `online_execution_ms`、首 Boot 耗时、稳态 Boot 中位耗时、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`predicted_class`、`rotation_keys`、`allocated_peak_bytes`、`original_tolerance_passed` 及 `formal_security = "NOT_MET"`。
- **阶段判定**：
  - 若全部执行 Arm 双审计与两遍真密文解码成功、预测类别均为 `6`，至少一个 `q50p25` Arm 同时满足 `native_boot_instructions <= 26`、`rotation_keys <= 80`、Pass 2 `online_execution_ms <= 3900.0`（且 Pass 1 `<= 4500.0`）、`max_abs_real <= 6.5e-3`（且严格低于 R19e `8.30e-3`）、`max_abs_imag <= 1.0e-5`，且 Arm 2（`q43`）Pass 2 `online_execution_ms < 5000.0`、`max_abs_imag < 1.0e-4`，判定为 **`R19F_FULL_PASS`**；
  - 若全部执行 Arm 完整解码但任一目标未达标，判定为 **`R19F_A800_COMPLETE_PARTIAL`**；
  - 写出 `$PT_RESULTS/r19f/a800-summary.json`（含与 R19a/R19c/R19d/R19e 的完整对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r19f_xavg_int_atten.py`

- **T1 (`test_t1_s2c_integer_attenuation`)**：覆盖 `peak <= cap` 返回 `(1, 1)`、`period in (1, 2, 4, 8)` 下 `M % period == 0` 且 `peak / M <= cap` 且 `(M - period) == 0 or peak / (M - period) > cap`，以及非法参数抛错。
- **T2 (`test_t2_xavg_and_binary_addition_chain_emission_and_audit`)**：构造周期为 `p in (1, 2, 4, 8)`、任意整数倍数 `M in (3, 6, 10, 24, 44, 48, 64)` 的 S2C Boot 测试图，验证：
  - 前置编码标量为精确 `1.0 / M`，后置发射精确 `log2(r_avg)` 次跨副本 `rotatec+addcc`（步长 `slots//p, 2*slots//p, ...`）与 `q = M // r_avg` 的二进制加链 `addcc`；
  - `audit_plan` 与 `audit_runtime_plan_only` 双审计全部通过；篡改任一跨副本步长、缺失任一加链 `addcc` 或篡改前置标量时双审计均抛 `ValueError`；
  - 对周期输入向量做独立理想回放误差 `≤ 1e-12`，且注入各槽独立高斯底噪及 slot 0 尖峰时，`XAVG` 实测输出底噪标准差严格低于 `xavg_p = 1` 且 slot 0 虚部尖峰严格按 `1 / r_avg` 衰减。
- **T3 (`test_t3_static_period_propagation_cnn_and_token`)**：在小型 CNN（`conv2d(s=1) -> act -> conv2d(s=2) + downsample -> add -> mean -> linear`）与小型 Token 程序上，核验 `collect_static_periods` 准确给出 `MuxLayout` 各阶段周期（`p >= 2`）、`mean`/`linear` 与 Token 程序全部为 `1`。
- **T4 (`test_t4_repack_xavg_int_standalone_package`)**：对上述小型 CNN 以 `conv_schedule='factorized', boot_atten_mode='xavg_int'` 调用 `repack_program`，核验 `plan_package`、`run_numpy.py`、`trace_model.py --s2c-lazy-rescale`、`audit_plan`、`audit_runtime_plan_only` 全部通过，相对 `boot_atten_mode='pow2'` 的独立理想回放差 `≤ 1e-12`，`agent_boot_trace.json` 含精确 `atten_factor / atten_xavg / atten_block`，且新增旋转偏移数为 `0`（不增加任何 Galois 密钥）。
- **T5 (`test_t5_candidate_selection_and_two_pass_summary`)**：核验 `choose_r19f_candidate` 排序逻辑与两遍运行报告汇总（Pass 1 冷启动与 Pass 2 稳态分离记账）。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r19f_*.py' -v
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
     pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r19f_xavg_int_atten_and_resnet20_eval \
     --stage mac --output "$PT_RESULTS/r19f"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r19f_xavg_int_atten_and_resnet20_eval \
     --stage stage --output "$PT_RESULTS/r19f" --mac-summary "$PT_RESULTS/r19f/mac-summary.json"
   ```
4. A800 密文两遍实测（仅在 `R19F_MAC_PASS` 后，上传 `stage/` 到现有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r19f_xavg_int_atten_and_resnet20_eval \
     --stage a800 --root "$REMOTE_R19F_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r19f/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

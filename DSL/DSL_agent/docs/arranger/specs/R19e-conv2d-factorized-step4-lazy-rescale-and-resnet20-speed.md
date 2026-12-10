# R19e：位定向 `sum_slots`、分桶第 4 步卷积、后向裁剪惰性 Rescale 与 ResNet-20 A800 加速压实部

日期：2026-12-01  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R19d 已以 `R19D_FULL_PASS` 完成。BERT Layer 0 已在 A800 通过 Tier-2（中位数 `9.26e-4`，在线 `3.946 s`，`58` Boot，`409` Rescale）。ResNet-20 在 `q50p25` 固定 `S40` 档已将 Boot 压至 `24` 次，实部最大误差压至 `9.45e-3`，虚部最大误差 `2.13e-6`（`J_imag = 0.21`），在线耗时 `5.575 s`。

对 R19d `resnet20-q50-fixed` 的实测运行轨迹与 `trace_model.mlir.gz` 剖析发现三个直接可消除的开销：

1. **惰性 Rescale 扇出扩散缺陷**：`plan_s2c_lazy_mulcp_reductions` 将 `S68` 穿过 `conv2d_mux` 第 3 步 `Cs = sum_slots(B)` 的 `p` 路扇出 `Cs.rotate(-delta)`，使单个 `Cs` 裂变为 `p` 个独立 Rescale 根（合计 `672` 次 `rotatec(S68) -> rescalec`），同时令 `852` 次 `sum_slots` 旋转与 `42` 次第 5 步复制旋转都在高 2 层的 `L30/S68` 执行。加入单遍逆拓扑后向裁剪即可在不增任何 Q 深度、不回退 BERT `409` Rescale 的前提下，直接消除约 `529` 次冗余 Rescale 并将约 `1,400` 次旋转降 2 个 Q 层。
2. **卷积第 3/4 步旋转与密钥冗余**：`conv2d_mux` 第 4 步对每个输出通道单独做 `Cs.rotate(-delta) * mask`，在 ResNet-20 上消耗 `717` 次旋转并产生 `193` 个不同卷积旋转偏移（整网 `214` 个直接 Galois 密钥）。利用 2D 分解与位定向 `sum_slots_target`（按目标坐标的二进制位选择 `+2^r * stride` 或 `-2^r * stride` 符号，在 `2` 的幂维上将求和结果直接落位到目标槽），再按残余旋转偏移分桶累加后旋转，可将 ResNet-20 卷积旋转从 `1,763` 压至 `1,130`（减少 `633` 次，约 `35.9%`），将卷积直接旋转密钥从 `193` 压至 `56`（整网约 `70–80` 个，减少约 `65%`），同时使每层第 4 步的全部 `Co` 次 `mul_cp` 归并为 **1 次** `Rescale`，且不增加任何 Q 深度或 `mul_cp` 次数。
3. **`q50p25` 精确峰值幅值与低噪放行**：R19d 在 `sweep-q50p25-low.json` 上因 `10%` 容差右偏选中了 `cap=0.18`（`rel_rms = 1.64e-4`，`rel_max = 3.54e-4`），实际 `rel_max` 全局最优点为 `cap=0.12`（`rel_max = 3.37e-4`，`rel_rms = 9.99e-5`，低 `1.64×`）；且允许 `boots <= min_boots + 1`（`25` 次 Boot，仅增 `~33 ms`）可将 `sum(2^k)` 从 `1,048` 压至 `≤404`（降幅 `2.6×`），预计把 ResNet-20 实部最大误差再压低约一半至 `~4–5e-3`。

本轮目标：在零底层库修改、零二进制重编、零新 Slurm 申请的前提下，完成上述三项优化的 Mac 离线验证与现有 A800 作业 `5475094`（`gpu2`）密文实测，将 ResNet-20 `q50p25` 在线耗时压至 `≤4.2 s`、直接旋转密钥压至 `≤90`、实部最大误差压至 `≤6.0e-3` 且保持 `≤26` 次原生 Boot 与 `max_abs_imag ≤ 1.0e-5`。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/kernels/slots.py`
2. `DSL/DSL_agent/scripts/pt_agent/kernels/conv.py`
3. `DSL/DSL_agent/scripts/pt_agent/kernels/multi.py`
4. `DSL/DSL_agent/scripts/pt_agent/lower.py`
5. `DSL/DSL_agent/scripts/pt_agent/plan.py`
6. `DSL/DSL_agent/scripts/pt_agent/export/codegen.py`
7. `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`
8. `DSL/DSL_agent/scripts/pt_agent/export/package.py`
9. `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
10. `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
11. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r19e_conv_opt_and_resnet20_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp` 及任何已有 `compiler_profiles/` 目录。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_u2_*.py`、`test_u3_*.py`、`test_poseidon_gpu_*.py`、`test_r18a_*.py`、`test_r19a_*.py`、`test_r19b_*.py`、`test_r19c_*.py`、`test_r19d_*.py`）与既有的 `r19a/r19b/r19c/r19d` 实验脚本。
- 禁止修改冻结权重、`approximations.json` 或冻结 `program.ptdsl` 的算术定义。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入保持报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 CIFAR 报告集 `test[0:8000]` 或 SST-2 确认/报告集 `2000..3871`。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装/下载外部包或数据集、禁止修改网络/SSH 配置、禁止执行 `git commit / push / PR`。
- 单进程内存上限 `≤4 GiB`（Mac 端）。输出与证据一律写入独立结果目录 `$PT_RESULTS/r19e/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 位定向槽求和：`kernels/slots.py`

保留既有 `sum_slots(b, A, M: int, stride: int)` 完整不变，新增：

```python
def sum_slots_target(b, A, M: int, stride: int, target: int = 0):
    """Exact power-of-two bit-directed slot sum landing at target * stride."""
```

规则：
- 校验 `type(M) is int and M >= 1 and (M & (M - 1)) == 0`、`type(stride) is int`、`type(target) is int and 0 <= target < M`；任一不满足即抛 `ValueError`。
- 若 `M == 1`，直接返回 `A`。
- 设 `L = M.bit_length() - 1`，`cur = A`；对 `r` 从 `0` 到 `L - 1`：
  - `sign = -1 if ((target >> r) & 1) else 1`
  - `cur = accumulate(cur, cur.rotate(sign * (1 << r) * stride))`
- 返回 `cur`。
- 正确性性质：在长度 `M`、步长 `stride` 的区间内，槽 `target * stride` 精确累加 `[0, M)` 全部元素且零越界混叠。

### 2.2 分桶第 4 步卷积：`kernels/conv.py` 与 `kernels/multi.py`

1. `kernels/conv.py`：
   - 为 `conv2d_mux` 增加可选关键字参数 `factorized: bool = False`：
     ```python
     def conv2d_mux(b, x, lin: MuxLayout, weight: np.ndarray, *, stride: int,
                    scale: np.ndarray | None = None, shift: np.ndarray | None = None,
                    factorized: bool = False):
     ```
   - 当 `factorized` 为 `False` 时，执行原逻辑并保持调用序列与原有测试逐项一致。
   - 当 `factorized` 为 `True` 时：
     - 第 1 步（`translated`）与第 2 步（每组 `B`）与原逻辑完全一致。
     - 记 `pow2_k = (k & (k - 1)) == 0`，`pow2_T = (T & (T - 1)) == 0`。
     - 维护字典 `buckets: dict[int, object] = {}`（键为左旋步长 `rot_shift in [0, n)`）。
     - 在每个非空 `group` 中（`active = min(p, Co - p * group)`）：
       - 令 `o0 = p * group`，`to0, r0 = divmod(o0, ko * ko)`，`ao0, bo0 = divmod(r0, ko)`。
       - 选定位定向目标：
         - `tt = to0 if (pow2_T and 0 <= to0 < T) else 0`
         - `ta = (ao0 % k) if (pow2_k and k > 1) else 0`
         - `tb = (bo0 % k) if (pow2_k and k > 1) else 0`
       - 第 3 步三轴求和：
         - `Cs = sum_slots_target(b, B, k, 1, tb) if pow2_k else sum_slots(b, B, k, 1)`
         - `Cs = sum_slots_target(b, Cs, k, k * W, ta) if pow2_k else sum_slots(b, Cs, k, k * W)`
         - `Cs = sum_slots_target(b, Cs, T, k * k * H * W, tt) if pow2_T else sum_slots(b, Cs, T, k * k * H * W)`
       - 若 `to0 != tt and active > 1`（例如 `conv1` 中 `T = 3` 非 2 的幂）：
         - `pre_g = (to0 - tt) * (ko * ko * Ho * Wo)`
         - `Cs = Cs.rotate(-pre_g)`
       - 否则 `pre_g = 0`。
       - 第 4 步预旋转掩码与分桶：对 `j in range(active)`：
         - `o = p * group + j`
         - `to, r = divmod(o, ko * ko)`，`ao, bo = divmod(r, ko)`
         - `res_delta = (to - tt) * (ko * ko * Ho * Wo) - pre_g + (ao - ta) * (ko * Wo) + (bo - tb) - j * block`
         - `rot_shift = (-res_delta) % n`
         - `pre_slots = (output_grid[0, o] - res_delta) % n`
         - 构造长度 `n` 的全零 `float64` 向量 `mask`，令 `mask[pre_slots] = 1.0 if scale is None else scale[o]`
         - `buckets[rot_shift] = accumulate(buckets.get(rot_shift), Cs * b.const(mask))`
     - 组循环结束后，按 `sorted(buckets)` 确定性顺序汇总：
       - `D = None`
       - 对每个 `rot_shift in sorted(buckets)`：`term = buckets[rot_shift] if rot_shift == 0 else buckets[rot_shift].rotate(rot_shift)`，`D = accumulate(D, term)`。
     - 第 5 步（`po` 副本复制）与第 6 步（`shift` 偏置加法）与原逻辑完全一致。
   - 为 `downsample_pad_mux` 增加可选关键字参数 `factorized: bool = False`，转发给 `conv2d_mux(..., stride=2, factorized=factorized)`。

2. `kernels/multi.py`：
   - 为 `conv2d_blocks` 增加可选关键字参数 `factorized: bool = False`：
     - 单块路径（`not isinstance(lin, MULTI) and not isinstance(lout, MULTI)`）直接转发 `conv2d_mux(..., factorized=factorized)`。
     - 多块路径（`MULTI`）当 `factorized=True` 时，在每个输出块 `lo` 内使用相同的 `buckets` 字典，对每个 `(block_index, group)` 执行上述位定向 `sum_slots_target`、`pre_g` 预移位与 `buckets[rot_shift]` 预掩码累加（跨所有输入块共享同一个 `buckets[rot_shift]` 桶），组与输入块循环结束后按 `sorted(buckets)` 旋转汇总得到 `D`，再保留既有的 `if D is None` 兜底与第 5、6 步。
   - 为 `downsample_blocks` 增加可选关键字参数 `factorized: bool = False`，转发给 `conv2d_blocks(..., stride=2, factorized=factorized)`。

### 2.3 卷积调度参数透传（默认向后兼容）

引入取值集合 `('standard', 'factorized')`、默认值为 `'standard'` 的可选关键字参数 `conv_schedule`，不改动任何已有测试的默认行为与 `program.ptdsl` 语法：

1. `lower.py`：
   - `lower(..., conv_schedule: str = 'standard')`：校验 `conv_schedule in ('standard', 'factorized')`，非法值抛 `LoweringError` 或 `ValueError`。
   - `conv2d` 分支仅当 `conv is multi.conv2d_blocks` 时传入 `factorized=(conv_schedule == 'factorized')`（depthwise 分支保持原签名不变）。
   - `slice`（downsample 链）分支将 `factorized=(conv_schedule == 'factorized')` 传入 `downsample_pad_mux` 或 `multi.downsample_blocks`。
2. `plan.py`：
   - `collect_calibration_peaks(..., conv_schedule='standard')`、`_record_candidate(..., conv_schedule='standard')`、`plan_program(..., conv_schedule='standard')`、`plan_package(..., conv_schedule='standard')` 透传 `conv_schedule` 到 `lower(...)`。
   - `_record_candidate` 中当 `conv_schedule != 'standard'` 时将该选项纳入缓存键 `key`，防止与默认调度缓存混淆。
3. `export/codegen.py`：
   - `generate(program, *, conv_schedule='standard')`：校验取值；当 `conv_schedule == 'factorized'` 时，仅对非 depthwise 的 `ops.conv2d(...)`（即 `groups == 1`）与 `ops.downsample(...)` 追加 `factorized=True`。当 `conv_schedule == 'standard'` 时输出代码逐字符保持原样。
4. `export/templates/_package/ops.py`：
   - `conv2d(..., factorized=False)`：仅当 `conv is multi.conv2d_blocks` 时转发 `factorized=factorized`。
   - `downsample(..., factorized=False)`：转发 `factorized=factorized` 给 `downsample_pad_mux` 或 `multi.downsample_blocks`。
5. `export/package.py`：
   - `export_package(..., conv_schedule='standard')`：校验取值并透传给 `lower(...)`、`generate(...)`、`plan_package(...)`；当 `conv_schedule != 'standard'` 时在 `config/model.json` 写入 `conv_schedule` 字段。
6. `export/gpu.py`：
   - `repack(..., conv_schedule='standard')` 与 `repack_program(..., conv_schedule='standard')` 透传 `conv_schedule` 给 `export_package(...)`；CLI 增加 `--conv-schedule {standard,factorized}`（默认 `standard`）。

### 2.4 后向裁剪惰性 Rescale：`export/poseidon_gpu_scale.py`

修改 `plan_s2c_lazy_mulcp_reductions`：

1. 保留既有的前向不动点标记（`leaves` 与 `marked`）。
2. 在前向不动点循环结束之后、连通分量枚举之前，加入单遍逆拓扑后向裁剪：
   - 定义辅助函数 `base_of(v)`：当 `v in marked and v not in leaves and recorded.nodes[v].kind in ('rotate', 'negate')` 时，令 `v = recorded.nodes[v].args[0]`，循环直到到达首个非一元内部节点或叶节点并返回 `v`。
   - 逆序遍历 `nid` 从 `len(recorded.nodes) - 1` 到 `0`：
     - 若 `nid not in marked` 或 `nid in leaves`，跳过。
     - 若 `any(user in marked and user not in leaves for user in users[nid])`（仍有延迟分量内部非叶消费者），跳过。
     - 记 `node = recorded.nodes[nid]`：
       - 若 `node.kind in ('rotate', 'negate')`：从 `marked` 删除 `nid`。
       - 若 `node.kind == 'add'` 且 `base_of(node.args[0]) == base_of(node.args[1])`（同源折叠，如 2 的幂 `sum_slots` 与第 5 步副本复制）：从 `marked` 删除 `nid`。
3. 保留既有的连通分量枚举与 `len(component & leaves) > len(roots)` 准入判断。
4. 返回的统计字典在保留全部既有字段（`mulcp_total`、`mulcp_deferred`、`lazy_roots`、`rescales_eliminated`、`max_terms`）的基础上，新增：
   - `rotates_at_deferred_scale`: `sum(1 for nid in selected if recorded.nodes[nid].kind == 'rotate')`。

理论保证（须由单测与离线预检共同核验）：
- 逆拓扑裁剪只剥离纯边界一元后缀及同源折叠后缀，每个被删节点最多将 1 个根移回其唯一祖先，根数严格单调不增，且所有被剥离的旋转均降至 `S40`（低 2 个 Q 层）执行。
- 跨不同子树的延迟旋转归并（BERT BSGS `linear` 与 ResNet-20 分桶第 4 步 `buckets[rot_shift].rotate(rot_shift)`）因 `base_of` 不同而全部保留，仍合为 1 次 `Rescale`。

---

## 三、选参、准入与实验脚本：`experiments/r19e_conv_opt_and_resnet20_eval.py`

### 3.1 精确峰值选参 `select_relmax_exact(sweep)`

读取既有的七档向下幅值扫描报告（R19d `sweep-q50p25-low.json` 与 R19c `sweep-q43-low.json`，不重跑扫描）：
- 校验七档幅值等于 `LOW_AMPLITUDES = (0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48)` 且 `rel_max == max(max_abs_real, max_abs_imag) / amplitude`（相对误差 `≤ 1e-12`）。
- 严格取 `rel_max` 最小点（无 `10%` 右偏放宽；并列时优先较小 `rel_rms`，再优先较大 `amplitude`）。
- 实测预期结果：`sweep-q50p25-low.json -> cap = 0.12`，`sweep-q43-low.json -> cap = 0.24`。

### 3.2 低噪候选排序 `choose_resnet_candidate(cases, *, cap, extra_boots=1)`

- 过滤条件：`row['cap'] == cap` 且通过 Mac 放行标准。
- 记 `min_boots = min(row['boots'] for row in admitted)`。
- 在 `row['boots'] <= min_boots + extra_boots` 的子集中，按 `(row['sum_2_pow_k'], row['boots'], row['atten_noise_weight'])` 取最小值。
- 含义：在仅允许最多增加 1 次 Boot（`~33 ms`）的范围内，优先压低总衰减放大因子 `sum(2^k)`，避免单个高动态范围切点主导实部误差。

### 3.3 阶段划分与命令行入口

提供 `--stage {mac, stage, a800}`，复用 R19a/R19c/R19d 既有资产与函数：

1. **`--stage mac`（Mac 离线网格、放行与回归）**：
   - ResNet-20 `s2c_q50p25`（`conv_schedule='factorized'`，`rotation='direct'`）：
     - `cap in (0.06, 0.12, 0.18)` × `atten_noise_weight in (0.0, 0.02, 0.05, 0.10)`，共 `12` 组。
   - ResNet-20 `s2c_v4`（`conv_schedule='factorized'`，`rotation='direct'`）：
     - `cap = 0.24` × `atten_noise_weight in (0.0, 0.02, 0.05)`，共 `3` 组。
   - BERT Layer 0 回归核验（`s2c_v4`，`token_layout='multi_token'`，`conv_schedule='standard'`，`rotation='naf_pow2'`，`cap = 0.24`，`atten_noise_weight = 0.05`），共 `1` 组。
   - 每个网格点均同时导出 `eager` 与 `trace`（`--s2c-lazy-rescale`），校验：
     - Boot 清单与输出类型完全一致；
     - `eager_rescales - lazy_rescales == rescale_fusion['rescales_eliminated']`；
     - 独立理想回放相对 `eager` 及相对 R19c 冻结参考的最大绝对误差均 `≤ 1e-12`；
     - 全部校准与冻结样本的 Boot 输入峰值 `<= min(0.90, 1.35 * cap)`（且 `sites_over_0p90 == 0`）。
   - **Mac 放行线（全部满足则输出 `R19E_MAC_PASS`，否则停机报 `R19E_BLOCKED_MAC_GATE`）**：
     - ResNet-20 `s2c_q50p25`（`cap = 0.12` 与 `cap = 0.06` 各自至少 1 组通过）：
       - `boots <= 26`
       - `ops['rotatec'] <= 1220`
       - `rotation_summary['distinct_offsets'] <= 90`
       - `ops['rescalec'] <= 660` 且 `rescale_fusion['rescales_eliminated'] >= 2500`
       - `rescale_fusion['rotates_at_deferred_scale'] <= 220`
       - `train:0` 独立理想回放最大误差 `≤ 1e-12`
     - ResNet-20 `s2c_v4`（`cap = 0.24` 至少 1 组通过）：
       - `boots <= 90`
       - `ops['rotatec'] <= 1220`
       - `rotation_summary['distinct_offsets'] <= 90`
       - `ops['rescalec'] <= 720`
       - `train:0` 独立理想回放最大误差 `≤ 1e-12`
     - BERT Layer 0 回归核验：
       - `boots == 58`、`ops['rescalec'] == 409`、`rescale_fusion['rescales_eliminated'] == 2423`、四样本独立理想回放最大误差均 `≤ 1e-12`。
   - 写出 `mac-summary.json`（含上述全部计数、选中候选与峰值 RSS）。

2. **`--stage stage`（打包上卡目录）**：
   - 校验 `mac-summary.json` 为 `R19E_MAC_PASS`。
   - 读取冻结扫描报告 `sweep-q50p25-low.json`（默认 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r19d/revised/probes-evidence/probes-evidence/sweep-q50p25-low.json`）与 `sweep-q43-low.json`（默认 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r19c/a800-failover.tbmqk0/probe-evidence/probes-evidence/sweep-q43-low.json`），通过 `select_relmax_exact` 确认 `cap_q50 = 0.12`、`cap_q43 = 0.24`。
   - 打包三个待测 Arm 目录（以及各自可选 `naf_pow2` 显存回退 trace，仅在 `DirectRotationMemoryLimit` 时启用）：
     - `resnet20-q50-opt-cap012`：`s2c_q50p25`，`cap = 0.12`，`choose_resnet_candidate(..., extra_boots=1)`；
     - `resnet20-q43-opt-cap024`：`s2c_v4`，`cap = 0.24`，`choose_resnet_candidate(..., extra_boots=2)`；
     - `resnet20-q50-opt-cap006`（条件 Arm）：`s2c_q50p25`，`cap = 0.06`，`choose_resnet_candidate(..., extra_boots=1)`。
   - 写出 `stage/selection.json`。

3. **`--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 密文实测）**：
   - 运行前校验：`SLURM_JOB_ID == '5475094'`、主机名为 `gpu2`、A800 UUID 为 `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、节点临时盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。若作业或卡状态不满足，立即停机写 `R19E_BLOCKED_A800_JOB` 并报告，不得新建或取消任何 Slurm 作业。
   - 顺序执行（每 Arm 之间调用 `_settle_gpu` 等待显存回落）：
     - **Arm 1**：`resnet20-q50-opt-cap012`（`--s2c-profile s2c-first-degree59-da2-q50p25`），完成 `hecate-opt` 编译、双审计（`audit_plan` + `audit_runtime_plan_only`）与 `train:0` 真密文推理。
     - **Arm 2**：`resnet20-q43-opt-cap024`（`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`），完成编译、双审计与 `train:0` 真密文推理。
     - **Arm 3（条件触发）**：仅当 Arm 1 的 `max_abs_real > 5.0e-3` 时运行 `resnet20-q50-opt-cap006`（`--s2c-profile s2c-first-degree59-da2-q50p25`）；若 Arm 1 已满足 `max_abs_real <= 5.0e-3`，在汇总中标注 `skipped_reason = "arm1_max_abs_real_le_5e-3"` 并直接跳过。
   - 每个执行的 Arm 均须通过：
     - `audit_plan` 与 `audit_runtime_plan_only` 双审计；
     - `host_boot_instructions == 0`、`native_boot_instructions` 与运行轨迹逐站匹配、`actual_q_moduli / actual_p_moduli` 与 `moduli.json` 一致；
     - 记录 `boots`、`rescalec`、`rotatec`、`rotation_keys`、`online_execution_ms`、`key_generation_ms`、`initialization_ms`、`main_entry_to_all_outputs_ms`、`allocated_peak_bytes`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`predicted_class`、`original_tolerance_passed` 及 `formal_security = "NOT_MET"`。
   - 阶段判定：
     - 若全部执行 Arm 双审计与真密文解码成功、预测类别均为 `6`，至少一个 `q50p25` Arm 同时满足 `native_boot_instructions <= 26`、`online_execution_ms <= 4200.0`、`max_abs_real <= 6.0e-3`、`max_abs_imag <= 1.0e-5`，且 Arm 2（`q43`）满足 `online_execution_ms < 5000.0`，则判定为 **`R19E_FULL_PASS`**；
     - 若全部执行 Arm 完整解码但任一性能或精度目标未达标，判定为 **`R19E_A800_COMPLETE_PARTIAL`**；
     - 写出 `a800-summary.json`（含与 R19a / R19c / R19d 的逐项对照表），并同步记录到 `$PT_RESULTS/registry.jsonl` 与 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py`

- **T1 (`test_t1_sum_slots_target`)**：覆盖 `M in (1, 2, 4, 8, 16)` 全部 `target in range(M)`，核验 `sum_slots_target` 在 `target * stride` 精确累加 `[0, M)` 且零越界误差；核验非法 `M=3`、`target=-1`、`target=M` 抛出 `ValueError`。
- **T2 (`test_t2_conv2d_mux_factorized_equivalence_and_savings`)**：在全部 ResNet-20 代表形状（含 `conv1` `T=3`、`layer1/2/3`、`l2.0.conv1`、`l3.0.conv1`、`downsample_pad_mux`）及边界形状（`p=1`、奇数 `Co`、非 2 的幂 `T` + `stride=2`、`scale/shift`）上，核验 `factorized=True` 相对 `conv_ref` 及 `factorized=False` 的全部输出副本与未用槽最大误差均 `≤ 1e-12`，且严格核验旋转次数与不同旋转偏移数显著下降（`layer3` `122 -> 66`、`l3.0.conv1` `154 -> 98`、`conv1` `28 -> 21`）。
- **T3 (`test_t3_multi_conv2d_blocks_factorized`)**：在跨多输入块与多输出块的 `MultiMuxLayout`（`stride=1` 与 `stride=2`，含 `scale/shift` 及 `downsample_blocks`）上，核验 `factorized=True` 与 `factorized=False` 数值一致（`≤ 1e-12`）且严格减少旋转数。
- **T4 (`test_t4_backward_pruned_lazy_rescale`)**：
  - 构造 `sum_slots(B)` + `p=4` 路扇出 `Cs.rotate(-delta_j) * mask_j` 图：验证 `lazy_roots == 1`、`rotates_at_deferred_scale == 0`、`sum_slots` 与扇出旋转全部在 `S40` 执行、且 `rescales_eliminated` 严格大于未裁剪基线；
  - 构造分桶第 4 步 `D = sum_j (sum_g Cs_g * mask_{g,j}).rotate(s_j)` + 第 5 步 `D = D + D.rotate(-block)` 图：验证各桶旋转保留在 `S68` 并归并为 1 次 `Rescale`，第 5 步复制旋转则被剥离至 `S40`；
  - 构造 BERT 风格 BSGS 线性层图：验证跨块旋转仍归并为 1 次 `Rescale`；
  - 全部子用例独立理想回放相对 `eager` 误差 `≤ 1e-12`，Boot 输入层与输出类型一致。
- **T5 (`test_t5_repack_factorized_standalone_package`)**：对小型 CNN（`conv2d(s=1) -> act -> conv2d(s=2) + downsample -> add -> mean -> linear`）分别以 `conv_schedule='standard'` 与 `'factorized'` 调用 `repack_program`，核验 `plan_package` 调用序列一致、`run_numpy.py`、`trace_model.py --s2c-lazy-rescale`、`audit_plan` 与 `audit_runtime_plan_only` 全部通过、两者独立回放差 `≤ 1e-12`；两者均启用 §2.4 后向裁剪惰性 Rescale 时，`factorized` 的 `rotatec` 与不同旋转偏移均严格低于 `standard`，`factorized` 的 `rescalec` 小于等于 `standard` 且严格低于其自身未启用 `--s2c-lazy-rescale` 的 `eager` 计数。
- **T6 (`test_t6_exact_relmax_and_candidate_selection`)**：用 `@require(REAL_Q50_SWEEP, REAL_Q43_SWEEP)` 标记，核验 `select_relmax_exact` 在真实 R19d `q50p25` 扫描选中 `0.12`、在真实 R19c `q43` 扫描选中 `0.24`，并核验 `choose_resnet_candidate` 在 `boots <= min_boots + 1` 范围内选中最小 `sum_2_pow_k` 候选。

### 4.2 必跑测试与验证命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r19e_*.py' -v
   ```
2. 定向既有回归（不修改旧测试，全部应 0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest \
     pt_agent/tests/test_r4_conv.py \
     pt_agent/tests/test_u2_kernels.py \
     pt_agent/tests/test_u3_kernels.py \
     pt_agent/tests/test_poseidon_gpu_repack.py \
     pt_agent/tests/test_r18a_accuracy_mask_naf.py \
     pt_agent/tests/test_r19a_s2c_gpu_v4.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r19c_s2c_opt.py \
     pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r19e_conv_opt_and_resnet20_eval \
     --stage mac --output "$PT_RESULTS/r19e"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r19e_conv_opt_and_resnet20_eval \
     --stage stage --output "$PT_RESULTS/r19e" --mac-summary "$PT_RESULTS/r19e/mac-summary.json"
   ```
4. A800 密文实测（仅在 `R19E_MAC_PASS` 后，上传 `stage/` 到现有作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r19e_conv_opt_and_resnet20_eval \
     --stage a800 --root "$REMOTE_R19E_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r19e/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

# R15b：通用 GPU 原生尺标规划、Boot 输入幅值防护与 A800 Bundle 常驻实测规格

**前置状态**：
- Mac 本机 `R15A_PASS`（ResNet-20 `62 → 51`、BERT Layer 0 `3,080 → 2,280`、Qwen2-0.5B `head 225 → 192`、`layer0 40,000 → 32,992`）。
- 华东四区 A800（作业 `5473110`，节点 `gpu4`，UUID 尾号 `d12b6`，环境 `/work/home/lihaoyu26/poseidon-a800-5473110/env.sh`）已完成 `R15a` ResNet-20 `train:0` 真实密文对照，暴露出两项模型无关的结构性问题：
  1. **Boot 输入幅值失控**：`R15a` 把第 51 个 Boot（`agent=22629`）切在 `v54 = mean(v53)` 的 64 像素累加和上（`max|x| = 226.66`），远超原生 Boot（`q0_level=1`）约 `15.4` 的模回绕周期，导致实部最大误差从 `0.1246` 恶化至 `2.6177`（`J` 由 `8,588.6` 升至 `87,300.7`），旧版也有 26/62 站超过 `1.926`；
  2. **磁盘读取主导在线延迟**：A800 单次原生 Boot 实测仅约 `45 ms`（`R15a` 确实使 `boot_submission_ms` 下降 `415.6 ms`、总计算提交下降 `482.2 ms`），而 `bundle_resident_bytes = 0` 使 `491 MiB` 的 `.bundle` 每次推理执行 `7,492–7,496` 次共享盘读取，耗费 `4.41–4.90 s`（占在线总耗时 `35%–38%`），单次抖动完全淹没计算收益。

**本轮目标**：在**零模型特化、零冻结权重/近似系数改动、零 GPU Profile/模数链改动、零第三库/运行器代码改动、零容差放宽**的前提下，一次性落地三项通用能力并完成 Mac 四组件 + A800 真实密文闭环验证：
1. **通用原生尺标状态机（`NativeScaleModel`）**：规划器、回放器、发射器共享一套确定性 `1–2 Q` 原生 `mul_cc` 重缩放规则，消除默认 `3 Q + mulcp(unit)` 瓶颈，在全部模型上再削减约 40%–60% 自举；
2. **通用 Boot 输入幅值防护（`BootRangeGuard`）**：依据授权校准样本测得的逐站峰值 `max|x|`，自动对超界站（`|x| > 0.9`）在 Boot 前施加精确可编码的 `2^{-k}` 衰减（在 `S50` 站与尺标对齐融合为零额外层损）并在 Boot 后做 `k` 次零层损 `addcc` 恢复，将全部原生 Boot 输入压回 `[-0.9, 0.9]` 高精度区间；
3. **A800 Bundle 内存常驻与三对交错实测**：启用运行器既有常驻机制消除 `4.4–4.9 s` 磁盘读取瓶颈，在既有作业 `5473110` 的同一张 A800（`d12b6`）上完成 `old (62 Boot)` 与 `R15b (NativeScale + RangeGuard)` 的双审计及 3 对交错密文对照。

---

## 1. 边界与禁令

- **授权代码范围**：仅允许新增与修改 §2–§4 列出的 `DSL/DSL_agent/scripts/pt_agent/` 下的文件，以及更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md` 和仓库外 `$PT_RESULTS/registry.jsonl`。
- **绝对禁止修改**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/poseidon_gpu8192/operator-spec.json`、冻结权重、冻结 `approximations.json`、数学容差（`1e-12 + 1e-12|ref|`）与 CKKS 容差（`1e-5 + 1e-4|ref|`）、以及之前轮次的任何测试文件与既有断言。
- **零外部破坏操作**：新 Slurm 作业申请、取消作业 `5473110`、工具链重编译、新权重下载、DeepSeek API 调用、SSH/网络配置改动、`confirm`/`report` 受限样本读取、Qwen 混合源扫描、随机校准输入、以及 `git commit / push / PR` 均为 **0**。
- **资源红线**：Mac 本机单进程峰值 RSS 严格 `<= 4.0 GiB`；A800 峰值显存 `<= 31 GiB`、`.bundle <= 8 GiB`、作业磁盘余量 `>= 10 GiB`。

---

## 2. 核心设计：原生尺标与幅值防护协同

### 2.1 单一真源尺标与幅值状态机：`DSL/DSL_agent/scripts/pt_agent/backends/gpu_scale.py`

纯标准库实现（仅允许 `dataclasses`、`math`，禁止导入 `numpy` 或 `pt_agent` 其余子模块），供 `stage_plan.py`、`backends/refresh.py` 与 `export/poseidon_gpu_scale.py` 共享。

定义冻结数据类 `NativeScaleModel`：
- 字段：
  - `rns_moduli: tuple[int, ...]`
  - `boot_in_level: int`
  - `boot_out_level: int`
  - `waterline: float = 40.0`
  - `boot_scale: float = 45.0`
  - `max_scale: float = 54.0`（同时严格满足 `poseidon_gpu_scale.py` 上限 `55.0` 与 Poseidon GPU `bootstrap_prepare_modraise_input` 既定触发线 `2^54`）
  - `min_plain_scale: float = 24.9`（仅适用于普通逻辑模型权重/系数乘法 `plan_mul_cp`，保持与现役 `S45 -> S40` `24.98 bit` 相当的明文精度下限）
  - `min_aux_plain_scale: float = 20.0`（适用于辅助标量 `unit`/`atten_inv` 编码，与 Poseidon `gpu_encode` 已验证的 `20–60 bit` 编码区间对齐）
  - `unit_rel_tol: float = 1e-8`
  - `scale_tol: float = 1e-12`
  - `boot_range_cap: float = 0.9`
  - `max_atten_k: int = 16`
- 预计算表（`__post_init__`）：
  - `log_q = tuple(math.log2(q) for q in self.rns_moduli)`；
  - `capacity = tuple(sum(log_q[:level + 1]) for level in range(len(log_q)))`；
  - `drop_table[(level, drops)] = sum(log_q[level - drops + 1 : level + 1])`（`drops ∈ (1, 2, 3)` 且 `level - drops >= 0`），与 `poseidon_gpu_scale.py` 逐比特一致。
- 方法契约（严格按顺序判定）：
  1. `dropped_scale(level: int, drops: int) -> float`：校验 `1 <= drops <= 3` 且 `level - drops >= boot_in_level`，返回预计算值。
  2. `capacity_ok(level: int, scale: float) -> bool`：`boot_in_level <= level < len(rns_moduli)`、`math.isfinite(scale)`、`scale >= 0.0` 且 `scale + 1.0 < capacity[level]`。
  3. `unit_ok(plain_scale: float, *, atten_k: int = 0) -> bool`：`math.isfinite(plain_scale)`、`min_aux_plain_scale <= plain_scale < 1020.0`、`plain_scale - atten_k >= 0.0`，且标量编码相对舍入误差 `abs(round(2.0**(plain_scale - atten_k)) / (2.0**(plain_scale - atten_k)) - 1.0) <= unit_rel_tol`。（注意：`plain_scale` 本身要求 `>= min_aux_plain_scale = 20.0`，不再要求 `>= min_plain_scale = 24.9`；当 `s = 50.0, drops = 1` 时 `ps ≈ 19.97 < 20.0` 会被自动拒绝并转入 `drops = 2`。）
  4. `boot_atten_k(peak: float | None) -> int | None`：
     - 若 `peak is None`：返回 `0`；
     - 若非有限值或 `peak < 0`：抛 `ValueError`；
     - 若 `peak <= boot_range_cap`：返回 `0`；
     - 否则令 `k = math.ceil(math.log2(peak / boot_range_cap))`；若 `k > max_atten_k`（即 `peak > boot_range_cap * 2**max_atten_k`）则返回 **`None`**（禁止截断为 `max_atten_k`），否则返回 `k`（严格保证 `2^{-k} * peak ∈ (0.45, 0.90]`）。
  5. `plan_align(level: int, scale: float, target: float) -> tuple[int, int, float] | None`：
     - 若 `abs(scale - target) <= scale_tol`：返回 `(level, 0, math.inf)`；
     - 依次尝试 `drops ∈ (1, 2, 3)`：若 `level - drops >= boot_in_level`，令 `ps = target + dropped_scale(level, drops) - scale`；若 `unit_ok(ps)` 且 `capacity_ok(level, scale + ps)` 且 `capacity_ok(level - drops, target)`，返回 `(level - drops, drops, ps)`；否则返回 `None`。
  6. `plan_boot_align(level: int, scale: float, *, atten_k: int | None = 0) -> tuple[int, float, int, float] | None`：
     - 若 `atten_k is None`：直接返回 **`None`**（由规划器按不可对齐存活值淘汰跨越该节点的切点；若全图因此无可行切点，则 `stage_cut` 抛 `StageOrderError` 停止规划）；
     - 校验 `type(atten_k) is int and 0 <= atten_k <= max_atten_k`；
     - 当 `atten_k == 0`：
       - 若 `abs(scale - waterline) <= scale_tol`：返回 `(level, waterline, 0, math.inf)`；
       - 若 `abs(scale - boot_scale) <= scale_tol`：返回 `(level, boot_scale, 0, math.inf)`；
       - 否则调用 `plan_align(level, scale, waterline)`；可行返回 `(new_level, waterline, drops, ps)`，否则返回 `None`。
     - 当 `atten_k > 0`（将 `2^{-atten_k}` 衰减与精确 `S40.0` 尺标对齐融为一次 `mulcp + rescalec`）：
       - 依次尝试 `drops ∈ (1, 2, 3)`：若 `level - drops >= boot_in_level`，令 `ps = waterline + dropped_scale(level, drops) - scale`；
       - 校验 `unit_ok(ps, atten_k=atten_k)`（同时保证 `ps >= 20.0` 且 `round(2^{ps - atten_k}) / 2^{ps - atten_k} - 1 <= 1e-8`）、`capacity_ok(level, scale + ps)` 与 `capacity_ok(level - drops, waterline)`；
       - 首个满足项返回 `(level - drops, waterline, drops, ps)`，否则返回 `None`。
  7. `plan_output_align(level: int, scale: float) -> tuple[int, float, int, float] | None`：等价于 `plan_boot_align(level, scale, atten_k=0)`。
  8. `plan_mul_cp(level: int, scale: float) -> tuple[int, float, int, float] | None`：
     - 按顺序尝试 `(waterline, 1)`、`(waterline, 2)`、`(scale, 1)`；满足 `level - drops >= boot_in_level`、`ps = target + dropped_scale(level, drops) - scale >= min_plain_scale`、`capacity_ok(level, scale + ps)` 与 `capacity_ok(level - drops, target)` 时返回 `(level - drops, target, drops, ps)`；均不可行返回 `None`。
  9. `plan_add_cc(l1: int, s1: float, l2: int, s2: float) -> tuple[int, float, int, int] | None`：
     - 若 `abs(s1 - s2) <= scale_tol`：令 `out_scale = waterline if abs(s1 - waterline) <= scale_tol else s1`，返回 `(min(l1, l2), out_scale, 0, 0)`；
     - 否则在去重后的 `(waterline, s1, s2)` 中收集 `a1 = plan_align(l1, s1, target)` 与 `a2 = plan_align(l2, s2, target)` 均非空的候选，令 `res_l = min(a1[0], a2[0])`，按与延迟表无关的纯结构键取最大者：
       `(res_l, target == waterline, -(a1[1] + a2[1]), -((a1[1] > 0) + (a2[1] > 0)), target == s1)`；
     - 返回 `(res_l, target, a1[1], a2[1])`，无可行解返回 `None`。
  10. `plan_mul_cc(l1: int, s1: float, l2: int, s2: float) -> tuple[str, int, float, int, int, float, int] | None`：
      - 返回 `(mode, out_level, out_scale, drops, prelift_side, prelift_target, prelift_drops)`，令 `level = min(l1, l2)`、`p_s = s1 + s2`：
        1. `native` 1 Q：`level - 1 >= boot_in_level`、`s_out = p_s - dropped_scale(level, 1) ∈ [waterline, max_scale]` 且容量合法 → `('native', level - 1, s_out, 1, -1, 0.0, 0)`；
        2. `native` 2 Q：`level - 2 >= boot_in_level`、`s_out = p_s - dropped_scale(level, 2) ∈ [waterline, max_scale]` 且容量合法 → `('native', level - 2, s_out, 2, -1, 0.0, 0)`；
        3. `prelift_native` 2 Q：`level - 2 >= boot_in_level` 且 `l1 != l2`，取高层操作数 `(side, la, sa)` 与低层操作数 `(lb, sb)`（`la > lb = level`），令 `need = waterline + dropped_scale(lb, 2) - sb`、`target_sa = max(need, 50.0)`；若 `target_sa <= max_scale`、`a = plan_align(la, sa, target_sa)` 满足 `a is not None and a[0] >= lb`、`p2 = target_sa + sb`、`s_out = p2 - dropped_scale(lb, 2) ∈ [waterline, max_scale]` 且容量合法 → `('prelift_native', lb - 2, s_out, 2, side, target_sa, a[1])`；
        4. `unit` 3 Q 回退：`level - 3 >= boot_in_level`、`ps = waterline + dropped_scale(level, 3) - p_s` 满足 `unit_ok(ps)` 且容量合法 → `('unit', level - 3, waterline, 3, -1, 0.0, 0)`；
      - 均不可行返回 `None`。
  11. 延迟辅助函数：
      - `rescale_latency(table, level, drops) = sum(table['rescale_single'][level - i] for i in range(drops))`；
      - `align_latency(table, level, drops) = 0.0 if drops == 0 else table['mul_single'][level] + rescale_latency(table, level, drops)`；
      - `boot_wrapper_latency(table, level, drops, atten_k) = align_latency(table, level, drops) + atten_k * table['add_double'][boot_out_level]`；
      - `mul_cc_latency(table, l1, l2, plan)`：`'native'` 计 `mul_double[level] + rescale_latency(level, drops)`；`'prelift_native'` 另加高层操作数的 `align_latency(table, la, prelift_drops)`；`'unit'` 计 `mul_double[level] + mul_single[level] + rescale_latency(level, 3)`。

### 2.2 规划、校准峰值采集与回放联动

1. **`DSL/DSL_agent/scripts/pt_agent/cost.py`**：
   - 新增常量 `POSEIDON_GPU_NATIVE_PROFILE = 'poseidon_gpu8192_native'`，在 `PROFILES` 注册同硬件原生尺标配置（继承 `PROFILES[POSEIDON_GPU_PROFILE]`，增加 `scale_mode='native'`、`default_scale_log2=40`、`boot_scale_log2=45`、`rns_moduli=list(_gpu_context['rns_moduli'])`）。
   - 保持 `PROFILES[POSEIDON_GPU_PROFILE]` 与 `PROFILES['qwen48']` 字典键与值 100% 不变。
   - `load_latency(profile)` 同时支持 `POSEIDON_GPU_PROFILE` 与 `POSEIDON_GPU_NATIVE_PROFILE`。
   - `estimate(...)` 在 `program-plan` 的 `levels_left_at_refresh` 与 `lazy` 分支透传 `scale_mode` 参数；`levels_left_at_refresh` 对 `native` 模式统计 `plan_boot_align` 后的实际 `ckks.bootstrapc` 入口层余量。
2. **`DSL/DSL_agent/scripts/pt_agent/plan.py`**：
   - `levels(profile)` 在保留原键的基础上，当 `config` 含有 `scale_mode`、`default_scale_log2`、`boot_scale_log2`、`rns_moduli` 时纳入返回字典（旧 profile 返回值 100% 不变）。
   - 新增内存安全的逐样本峰值采集函数 `collect_calibration_peaks(program, weights, calibration_inputs, *, recorder, inner, frozen_approximations=None) -> list[float]`：
     - 校验 `calibration_inputs` 非空且全有限（支持已打包的 `(batch, slots)` 数组列表或按程序参数名索引的原始数组字典，原始字典经 `pack_inputs` 打包）；
     - 内部以 `_PeakBackend`（继承 `_Plain`，仅在 Python 引用存活期间持有活跃张量，单样本逐条前向，BERT Layer 0 峰值仅约 16 MiB）运行 `lower(program, weights, peak_backend, frozen_approximations=frozen_approximations)`；
     - 严格核对前向调用数与 `len(recorder.calls)` 一致，记录每个调用的跨样本最大绝对值 `call_peak[seq]`；
     - 通过 `recorder.calls` 与 `getattr(inner, 'remap', None)` 映射到终态 DAG 节点 `node_peaks[nid]`（对 `sub` 的内部 `extra` `neg` 节点，复制其源节点峰值 `node_peaks[src]`，因 `|-x| == |x|`），返回长度等于 `len(inner.kind)` 的 `list[float]`。
   - `plan_program(..., calibration_inputs=None, calibration_peaks=None)` 与 `plan_package(..., calibration_inputs=None)`：
     - 两者互斥；提供 `calibration_inputs` 时在 `_record_candidate` 之后调用 `collect_calibration_peaks` 得到 `node_peaks`；
     - 将 `node_peaks` 传入 `_choose_placement`、`stage_plan.candidates` 与 `express`；
     - `_choose_placement` 缓存键中将 `list` 转为 `tuple`，并在有 `node_peaks` 时将离散化的 `(scale_model.boot_atten_k(p) for p in node_peaks)` 摘要纳入键（或直接绕过缓存以免串用不同校准集结果）；
     - `express(..., node_peaks=None)`：在 `scale_mode == 'native'` 时，对每个 `node in sorted(covered)` 计算 `k = scale_model.boot_atten_k(node_peaks[node])`（当 `node_peaks is not None`）；若 `k is None` 则抛 `PlanError`（拒绝不可衰减至 `<= 0.9` 的自举站），将 `k > 0` 的站写入 `plan['boot_atten_k'][str(node)] = k`（当 `node_peaks is None` 时为空字典 `{}`；处理 `merged` `neg` 合并时同步映射键，且 `neg` 与源节点峰值相同）；旧 profile 保持原字段集合不变。
     - `_merge`：当 `plan['merged']` 非空且处于 `'native'` 模式时，调用 `as_placement` 按合并后的 `refreshed_uses` 与 `boot_atten_k` 重新计算 `latency_us`，保证 `plan['latency_us']` 与模拟精确一致。
3. **`DSL/DSL_agent/scripts/pt_agent/stage_plan.py`**：
   - `Model` 新增可选字段 `scale_model: NativeScaleModel | None = None`；`model_for(profile)` 在 `scale_mode == 'native'` 时实例化 `NativeScaleModel`。
   - 当 `model.scale_model is None` 时，所有既有路径 100% 不变。
   - 当 `model.scale_model is not None` 时：
     - `simulate(dag, refreshed, model, *, node_peaks=None, boot_atten_k=None)`：返回 `(level, latency)` 两元组（兼容全部既有解包调用方），内部借助 `_simulate_native` 使用紧凑 `array('i')` / `array('d')` 逐节点计算 `(level, scale, op_latency)`，再校验全部 `bnode in refreshed` 的 `plan_boot_align(..., atten_k=k)` 与全部图输出的 `plan_output_align`；
     - `as_placement(dag, refreshed, model, *, cuts, max_depth, node_peaks=None, boot_atten_k=None)`：调用 `_simulate_native`，将 `boot_us + boot_wrapper_latency` 计入 `node_latency[bnode]`，将 `output_align_latency` 计入 `node_latency[oid]`，使 `sum(node_latency.values()) == placement.latency_us`；
     - `stage_cut(dag, node_labels, model, *, max_depth=0, time_limit=600.0, users=None, node_peaks=None)`：
       - 使用 `_input_only(dag)` 精确区分跨切点旁路节点（`in_only[arg] == True` → `(L_TOP, waterline)`）与已刷新节点（`in_only[arg] == False` → `(L_TOP, boot_scale)`）；
       - 使用 `array('i')`、`array('d')` 存放 `level` 与 `scale`，保证 `qwen-layer0` 额外内存 `<= 30 MiB`；
       - 预计算 `ks = [scale_model.boot_atten_k(node_peaks[i]) for i in range(n)]`（无 `node_peaks` 时全 0）；
       - 扫描每个起点 `a` 时，对每个满足 `not in_only[nid]` 且 `last_use[nid] > lab` 的节点调用 `plan_boot_align(lv[nid], sc[nid], atten_k=ks[nid])`：不可行则置 `invalid_until = max(invalid_until, last_use[nid] - 1)`；可行则将 `boot_us + boot_wrapper_latency` 计入 `alive_boot_cost` 并在 `last_use[nid]` 处到期扣减；
       - 在 `lab == m - 1` 校验并计入全部图输出的 `plan_output_align` 代价；其余标签仅当 `lab > invalid_until` 时更新 `best[lab]`；
       - 重建 `refreshed` 后执行 `as_placement` 并保留 `math.isclose(placement.latency_us, best_end, rel_tol=1e-9, abs_tol=1e-3)` 自检；
     - `prune(dag, placement, model, *, passes=3, region_limit=50000, users=None, simulation=None, node_peaks=None, boot_atten_k=None)`：增量优先队列传播 `(level, scale)` 变化（收敛判据 `nl != level[nid] or abs(ns - scale[nid]) > scale_tol`），同步重检受影响下游 Boot 的 `plan_boot_align(..., atten_k=k)` 与受影响图输出的 `plan_output_align` 及其延迟差；
     - `candidates(dag, recorder, depth_placement, model, *, time_limit=600.0, node_labels=None, node_peaks=None)`：在 `scale_model is not None` 时，使用物理 `simulate` 评估 `depth_placement` 种子（不做与整数 `depth_placement.latency_us` 的一致性断言；若种子在物理尺标或幅值衰减下不可行则记入 `error` 而不阻断 `stage-cut`），并正常运行 `stage-cut` 与 `stage-cut+prune`，由 `select` 择优。
4. **`DSL/DSL_agent/scripts/pt_agent/backends/refresh.py`**：
   - `RValue.__slots__` 增加 `'scale'`（默认 `None`）。
   - `_Plan` 读取 `self.boot_atten_k = {int(k): int(v) for k, v in plan.get('boot_atten_k', {}).items()}`。
   - `RefreshBackend.__init__` 接受可选 `scale_mode='waterline'`、`default_scale_log2=None`、`boot_scale_log2=None`、`rns_moduli=None`；初始化 `self.planned_boot_input_levels = {}`。
   - 当 `scale_mode == 'native'` 时，在 `input`、`_binary`、`_unary`、`_planned`（读取 `k = self._plan.boot_atten_k.get(node, 0)`，调用 `plan_boot_align`，记录对齐与 `k` 次 `add_double` 延迟以及对齐后的物理入口层 `self.planned_boot_input_levels[node] = in_level`）、`lazy` 自动刷新及 `output`（校验 `plan_output_align` 并记录延迟）全程与 `NativeScaleModel` 一致；`scale_mode == 'waterline'` 时保持原行为。

### 2.3 发射器、导出打包、双审计与预检联动

1. **`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`**：
   - `_Emitter.__init__` 与 `emit(...)` 增加可选参数 `scale_mode='waterline'`、`boot_atten_k=None`（`dict[int, int]`，按 `agent_node` 索引）；`emit(...)` 增加可选输出字典 `boot_scale_aligned=None`。
   - `scale_mode == 'native'` 时从 `spec` 构建 `NativeScaleModel`（同包根兼容导入 `from ..backends.gpu_scale import NativeScaleModel` / `from gpu_scale import NativeScaleModel`）。
   - 新增两个辅助方法：
     - `_emit_pre_boot_atten(self, value, k, target_scale, drops, identity)`：计算 `plain_scale = target_scale + dropped_scale(value, drops, tag) - value.scale`，复检 `self.scale_model.unit_ok(plain_scale, atten_k=k)`（即 `plain_scale >= 20.0` 且 `abs(round(2.0**(plain_scale - k)) / 2.0**(plain_scale - k) - 1.0) <= 1e-8`），编码共享常量 `(f'poseidon_atten_inv_{k}', np.full(self.slots, math.ldexp(1.0, -k), dtype=np.float64))`，发射 `ckks.mulcp`（有身份时标 `poseidon_agent_atten_pre_{identity}`）与 `ckks.rescalec(value.level - drops, target_scale)`；
     - `_emit_post_boot_atten(self, value, k, identity)`：在 `ckks.bootstrapc` 输出 `(L22, S45.0)` 后连续发射 `k` 次 `ckks.addcc(value, value)`（有身份时标 `poseidon_agent_atten_post_{identity}`）。
   - `_Emitter.lower`（当 `scale_mode == 'native'` 且 `decision is None` 且 `reduction is None`）：
     - `mul_cp` / `add_cc` / `mul_cc` 严格按 `NativeScaleModel` 发射（`'native'` 与 `'prelift_native'` 将 `tag` 标在 `ckks.mulcc` 上；预抬升与加法对齐的 `unit` 乘法传 `tag=None`）；
     - `bootstrap`：提取可选 `identity`（`poseidon_agent_boot_(\d+)`），取 `k = self.boot_atten_k.get(identity, 0)`（当存在 `boot_gain_plan` 或 `boot_input_scale_plan` 或 `boot_slot_mask`/`mask_sites` 且 `k > 0` 时抛 `ValueError`，互斥保护）；在 `ckks.bootstrapc` 前调用 `plan_boot_align(first.level, first.scale, atten_k=k)`：
       - 若 `k > 0`：调用 `_emit_pre_boot_atten(first, k, target_scale, drops, identity)`（一次完成 `2^{-k}` 衰减与精确 `S40.0` 对齐，不重复发 `scale_pre`）；
       - 若 `k == 0` 且 `drops > 0`：调用 `self.multiply_plain(first, self.unit, target_scale, drops, tag=f'poseidon_agent_scale_pre_{identity}' if identity is not None else None)`，并在 `self.boot_scale_aligned is not None` 时记录 `self.boot_scale_aligned[node.id] = drops`；
       - 记录 `self.boot_input_levels[node.id] = first.level`，发射 `ckks.bootstrapc`；若 `k > 0` 再调用 `_emit_post_boot_atten(value, k, identity)`。
   - `emit(...)` 收集 `outputs` 后（`scale_mode == 'native'` 且 `physical_search is None`）：对每个输出调用 `plan_output_align`，需对齐时发射 `multiply_plain(..., self.unit, target_scale, drops)`，保证所有返回值具有精确 `S40.0` 或 `S45.0`。
2. **`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`**：
   - `_TAG` 扩展加入 `atten_pre|atten_post`；
   - `audit_plan`：
     - 当 `inverse or gain_post or any(row.get('atten_k') for row in planned.values())` 时构建 `consumers` 映射；
     - 保留对 `planned[node].get('input_scale_override') or planned[node].get('boot_scale_align')` 的 `scale_pre` 解包与 `scalar_values[value_id(unit)] = 1.0` 校验；
     - 当 `atten_k := planned[node].get('atten_k', 0)` 大于 0 时：
       - 要求与 `gain_k` / `mask` / `boot_scale_align` 互斥；
       - Pre-Boot：`source, plain = mask_multiply(source, 'atten_pre', node)`，记录 `scalar_values[value_id(plain)] = math.ldexp(1.0, -atten_k)`，并 `source = producer(source)` 回溯至原始 `poseidon_agent_value_{node}`；
       - Post-Boot：从 `cur = output` 沿唯一消费边验证连续 `atten_k` 次 `ckks.addcc(cur, cur)` 且均带 `('atten_post', node)` 标记，中间结果禁止泄漏至 `final_ids`；
       - 在输出审计条目中记录 `atten_k`。
3. **`DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_search.py`**：`_Measure.__init__` 与 `search(...)` 接受并透传 `scale_mode='waterline'`。
4. **`DSL/DSL_agent/scripts/pt_agent/export/gpu.py`**：
   - `PoseidonGpuProfile(scale_mode='waterline')` 支持 `'waterline'` / `'native'`（共享 `PROFILES_DIR / POSEIDON_GPU_PROFILE`）；
   - `install(destination)` 复制 `backends/gpu_scale.py` 至 `destination.parent / 'gpu_scale.py'`；
   - `repack(..., scale_mode='waterline', calibration_inputs=None)`、`repack_program(..., scale_mode='waterline', calibration_inputs=None)` 与 CLI `--scale-mode {waterline,native}`。
5. **`DSL/DSL_agent/scripts/pt_agent/export/package.py`**：`CORE_SOURCES` 增加 `'gpu_scale.py': 'backends/gpu_scale.py'`；`export_package(..., calibration_inputs=None)` 透传至 `plan_package`。
6. **`DSL/DSL_agent/scripts/pt_agent/export/templates/_package/runtime.py`**：向 `RefreshBackend` 透传 `config` 中可选的 `scale_mode`、`default_scale_log2`、`boot_scale_log2`、`rns_moduli`。
7. **`DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`**：
   - 读取 `scale_mode = plan['levels'].get('scale_mode', 'waterline')` 与 `boot_atten_k = {int(k): int(v) for k, v in plan.get('boot_atten_k', {}).items()}`；
   - 传入 `emit(..., scale_mode=scale_mode, boot_atten_k=boot_atten_k, boot_scale_aligned=boot_scale_aligned)`；
   - 将 `boot_scale_align: True`（当 `node_id in boot_scale_aligned`）和 `atten_k: k`（当 `k > 0`）写入 `agent_boot_trace.json`。
8. **`DSL/DSL_agent/scripts/pt_agent/export/gpu_preflight.py`**：
   - `check_boot_level_contract` 对符号计划允许 `scale_mode ∈ ('waterline', 'native')`（缺省 `'waterline'`）；当 `'native'` 时额外校验 `rns_moduli == spec['context']['rns_moduli']`、`default_scale_log2 == spec['context']['default_scale_log2']`、`boot_scale_log2 == spec['boot_profiles'][0]['output_scale_log2']`，并校验可选 `boot_atten_k` 若存在则所有值均为 `1 <= k <= 16` 的整数。

---

## 3. 阶段一：Mac 本机单元测试与九组回归

新增测试文件 `DSL/DSL_agent/scripts/pt_agent/tests/test_r15b_native_gpu_scale.py`（至少 T1–T10）：
- **T1（`NativeScaleModel` 算子与编码精度）**：验证 `native 1Q / 2Q`、`prelift_native 2Q`、`unit 3Q` 回退、普通逻辑 `plan_mul_cp` 始终 `plain_scale >= 24.9`、辅助标量（`unit`/`atten_inv`）始终 `plain_scale >= 20.0` 且相对误差 `<= 1e-8`（验证 `(L5, S50)` + `k=2` 拒绝 `drops=1` 的 `19.97 < 20.0`）、`boot_atten_k` 计算（`0.85 -> 0`, `1.2 -> 1`, `12.17 -> 4`, `226.66 -> 8`, `60000.0 -> None`）及全密文尺标 `∈ [40.0, 54.0]`。
- **T2（三端严格一致：`stage_plan == RefreshBackend == _Emitter`）**：在连续平方链及 `deg=31` Chebyshev 夹具上（含与不含 `atten_k` 两种场景），断言每个节点 `(level, scale)`、`latency_us`（`places=5`）、全部 Boot 入口层三端一致、全部 Boot 与输出尺标属于 `{40.0, 45.0}`。
- **T3（跨切点 `rot(input)` 旁路精确性）**：验证 `stage_cut` 正确区分 `in_only` 旁路（`S40.0`）与刷新节点（`S45.0`），`best_end` 与 `simulate` 精确一致。
- **T4（不可对齐及超上限峰值存活值切点保护 `invalid_until`）**：验证处于 `(L5, S50.02)`、`(L4, S40.0)` 且 `atten_k=2`，或峰值 `60,000`（`boot_atten_k -> None`）的存活节点不会被切点非法截断；当存在绕开该节点的合法切点时自动选择合法切点，当全图无法绕开时抛 `StageOrderError`。
- **T5（`collect_calibration_peaks` 跨 `DagBackend` 与 `CostDag` 精确性）**：分别在 CNN 夹具（`DagBackend`）和含 `sub` / CSE 的 Transformer 夹具（`CostDag`）上核对每个终态节点的 `node_peaks` 与直接 NumPy 评估逐节点一致，并拒绝非有限输入。
- **T6（`atten_pre`/`atten_post` 与 `scale_pre` 往返审计）**：通过 `repack_program(..., scale_mode='native', calibration_inputs=...)` + `trace_model.py` 生成 MLIR 与 `agent_boot_trace.json`，在模拟 `lowered.mlir`、`RuntimePlan` 与 `.bundle` 上验证 `audit_plan` 完整通过；篡改 `2^{-k}` 载荷、缺少一次 `atten_post` `addcc` 或篡改逻辑源值均必须抛错拒绝。
- **T7（`atten_k` 与 `R15b` 理想算术等价性）**：验证带 `atten_k > 0` 的图与原图在理想回放下输出差为 `0.0`（`<= 1e-12 + 1e-12|ref|`），且所有 Boot 输入经 `2^{-k}` 衰减后峰值 `<= 0.9`。
- **T8（微图对比 `R15a` 显著降 Boot）**：在卷积+激活与注意力微图上验证 `poseidon_gpu8192_native` 的 Boot 数严格低于 `poseidon_gpu8192`（`R15a`）。
- **T9（`check_boot_level_contract` 契约检验）**：验证合法 `'native'` 计划（含与不含 `boot_atten_k`）通过；非法 `scale_mode`、篡改 `rns_moduli`、`boot_scale_log2` 或越界 `atten_k` 均抛 `S0-BOOT-LEVEL-CONTRACT`。
- **T10（`R15a` 零回归隔离性）**：验证 `PROFILES['poseidon_gpu8192']`、`levels('poseidon_gpu8192')`、`repack(...)` 默认模式与 `_Emitter(..., scale_mode='waterline')` 与 `R15a` 完全一致。

**必须全部通过的九组回归**（沿用既有 `r121` 标记，0 失败、不改既有断言、`git diff --check` 通过）：
`test_r15b_native_gpu_scale.py`（T1–T10）、`test_r15a_asymmetric_gpu_levels.py`（7）、`test_poseidon_gpu_repack.py`（11）、`test_poseidon_gpu_search.py`（13）、`test_poseidon_gpu_region_audit.py`（2）、`test_r14m2b_gpu_preflight.py`（18）、`test_r14m2_generic_mask.py`（5）、`test_e5b_placement.py`（8）、`test_r6b_refresh.py`（5）。

---

## 4. 阶段二：Mac 本机四组件全量实测

新增评测脚本 `DSL/DSL_agent/scripts/pt_agent/experiments/r15b_gpu_replan_eval.py`（独立顺序子进程 + `4.0 GiB` RSS 监护，产物写入 `$PT_RESULTS/r15b/`），沿用 `R15a` 同源冻结资产：

1. **ResNet-20**：使用 `scale_mode='native'` 与授权训练集校准输入（优先取与既有 A800 验证一致的 `train:0` 夹具；若需检查泛化余量可额外只读记录单图 vs 多图训练峰值，严禁读取 `confirm`/`report`），导出包并执行 `trace_model.py`：
   - 核验：Boot 数（预期 `<= 30`，对比旧 `62` / `R15a 51`）、`atten_k` 分布、全部 Boot 衰减后峰值 `<= 0.90`、全部 Boot 三端层位一致且 `∈ [4, 49]`、全部 Boot 与输出尺标严格属于 `{40.0, 45.0}`、密文尺标 `⊆ [40.0, 54.0]`、普通逻辑 `mul_cp`（`plan_mul_cp` 权重/系数乘法，不含辅助标量 `unit`/`atten_inv`）最小编码尺标 `>= 24.9`、辅助标量（`unit`/`atten_inv`）最小编码尺标 `>= 20.0` 且最大相对舍入误差 `<= 1e-8`、`train:0` 8192 槽理想回放差 `<= 1e-12 + 1e-12|ref|`。
2. **BERT Layer 0**：使用 `scale_mode='native'` 与既有 6 条授权校准样本（`calibration_inputs=inputs`），导出包并执行 `trace_model.py`：
   - 核验：Boot 数（预期 `<= 1,400`，对比旧 `3,080` / `R15a 2,280`）、`atten_k` 分布、全部 Boot 衰减后峰值 `<= 0.90`、全部 Boot 三端层位一致且 `∈ [4, 49]`、全部 Boot 与输出尺标属于 `{40.0, 45.0}`、密文尺标 `⊆ [40.0, 54.0]`、普通逻辑 `mul_cp` 最小编码尺标 `>= 24.9`、辅助标量最小编码尺标 `>= 20.0` 且最大相对舍入误差 `<= 1e-8`、6 条校准样本重打包差 `<= 1e-12 + 1e-12|ref|` 且 padding `== 0.0`、VRAM `<= 31 GiB` 与包体 `<= 8 GiB`。
3. **Qwen2-0.5B `head` 与 `layer0`**：使用 `PoseidonGpuProfile(scale_mode='native')` 与 `measure_qwen_component`（`calibration_inputs=None`，`sample_reads == 0`）：
   - 核验：Boot 数严格低于 `R15a`（`head < 192`、`layer0 < 32,992`）、流式回放 0 误差、VRAM `<= 31 GiB`、包体 `<= 8 GiB`、单进程峰值 RSS `<= 4.0 GiB`、`sample_reads == 0`。

---

## 5. 阶段三：华东四区 A800（作业 `5473110`）Bundle 常驻与 ResNet-20 三对交错密文实测

**前置准入**：仅在阶段一与阶段二全部通过后启动。先对作业 `5473110`（节点 `gpu4`，UUID 尾号 `d12b6`）做一次只读状态检查；若作业已退出或不可达，则停机发布 `R15B_MAC_PASS_A800_JOB_UNAVAILABLE`（严禁申请新 Slurm 作业）。

新增编排脚本 `DSL/DSL_agent/scripts/pt_agent/experiments/r15b_a800_resnet20_eval.py`（产物落盘 `$PT_RESULTS/r15b-a800-resnet20-5473110/`），在既有 `/work/home/lihaoyu26/poseidon-a800-5473110/env.sh` 内严格按序执行：

1. **Bundle 常驻能力只读探针（零代码修改）**：
   - 检查锁定运行器 `poseidon_runtime_gpu_qwen_e2e` 对 `POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES=2147483648`（2 GiB）及 `--help` 文档选项的支持情况；
   - 若支持并使 `report.json -> runtime_timing.bundle_resident_bytes > 0`，两版对照均统一启用 `POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES=2147483648`；
   - 若锁定二进制忽略该环境变量（`bundle_resident_bytes == 0`），则检查节点本地暂存盘（`/dev/shm` 或 `/tmp`，要求余量 `>= 10 GiB`），将两版编译产物与 `.bundle` 同口径暂存至节点本地盘执行并如实记录原因与实测 `bundle_read_ms`（严禁修改或重编运行器）。
2. **双编译与全站审计**：
   - 在 `gpu4` 使用锁定 `hecate-opt` 编译 `R15b`（`ResNet-20`, `scale_mode='native'` + `BootRangeGuard`）的 `trace_model.mlir.gz`，并复用既有 `old (62 Boot)` 编译产物（或同命令同条件对照编译）；
   - 执行 `audit_compile`（含 `poseidon_agent_atten_pre_*`、`poseidon_agent_atten_post_*`、`poseidon_agent_scale_pre_*` 与原始 `poseidon_agent_value_*` 全站核验），确认：
     - `old` 62/62 与 `R15b` 全部 Boot 站编译前后来源、消费边、`atten_k` 载荷、输入层位（`∈ [4, 49]`）与输出契约（`L22/S45`）100% 一致；
     - `R15b` 编译前后 `log2(scale)` 最大漂移 `<= 1e-6`、所有 Boot 输入为 `S40`、图输出为 `S40`。
3. **三对交错真实密文实测（`train:0`，共 6 次串行执行：`old_1, new_1, old_2, new_2, old_3, new_3`）**：
   - 使用与上轮完全相同的 `train:0` fixture、固定权重与运行器；按 `100 ms` 采样 `nvidia-smi` 峰值显存；
   - 解码后由 Agent 独立按原容差（实部 `1e-5 + 1e-4|ref|`，虚部 `1e-5`）逐槽判定，同时记录 `argmax` 一致性与完整 `runtime_timing` 分段（`online_execution_ms`、`boot_submission_ms`、`compute_submission_including_boot_ms`、`bundle_read_ms`、`bundle_resident_bytes`、`encode_submission_ms`、`gpu_encode_ms`、`communication_post_ms`、`cold_seconds`、`gpu_peak_used_mib`、`allocated_peak_bytes`）；
   - 并与上轮非驻留 `old_1`（`online = 12.76 s`，`bundle_read_ms = 4,413 ms`，`max_abs_error = 0.1246`，`J = 8,588.6`）做对照，清晰拆解「Bundle 常驻 I/O 收益」与「`R15b` 算法（减 Boot + 幅值防护）收益」。
   - 安全口径如实记录 `NOT_MET`（诊断参数 `Q50/P8 = 1,740 bit > tc128 438 bit`）。

---

## 6. 验收判定与交付

- **阶段一+二通过标准**：九组回归全部 0 失败、`git diff --check` 通过；Mac 四组件 Boot 全部严格低于 `R15a`（ResNet-20 `<= 30`、BERT Layer 0 `<= 1,400`、Qwen `head < 192`、`layer0 < 32,992`）；ResNet-20 与 BERT Layer 0 全部 Boot 衰减后峰值 `<= 0.90`、三端层位 100% 一致、尺标与精度不变量全部满足；理想回放误差 `<= 1e-12 + 1e-12|ref|`；单进程峰值 RSS `<= 4.0 GiB`。
- **阶段三（A800）验收指标**：
  - 编译双审计 100% 通过（含全部 `atten_pre` / `atten_post` / `scale_pre` 审计）；
  - 3 对交错运行全部完成且 `argmax` 100% 匹配；
  - `R15b` 相比 `old (62 Boot)` 的**中位数在线执行时间**与**中位数 `boot_submission_ms` / 计算提交时间**均显著下降，且 `bundle_read_ms` 较非驻留 `4.41–4.90 s` 明显压低；
  - `R15b` 相比 `R15a`（`2.6177` / `J=87,300`）与 `old`（`0.1246` / `J=8,588`）的实部最大绝对误差与 `J_real` 均大幅改善（如实报告是否已达原严格容差 `1e-5 + 1e-4|ref|`）。
- **落盘与登记**：
  - Mac 汇总写入 `$PT_RESULTS/r15b/summary.json`；
  - A800 汇总写入 `$PT_RESULTS/r15b-a800-resnet20-5473110/summary.json`；
  - 分别在 `$PT_RESULTS/registry.jsonl` 登记结果行，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、九组回归输出、Mac 四组件旧→R15a→R15b 对照、A800 三对交错实测（拆解 I/O 与算法两项收益以及误差改善）、与 spec 不一致之处及未完成项。

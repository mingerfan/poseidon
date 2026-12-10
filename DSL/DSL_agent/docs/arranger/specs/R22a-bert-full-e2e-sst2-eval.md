# R22a：纯 Agent 全模型端到端 BERT-tiny（SST-2）A800 密文评测

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R20e（四路打包注意力矩阵乘、2D BSGS 掩码与纯校准紧凑 Softmax）和 R21a（离线重打包加速、发布编译与同构层模板重绑定）已完成真机闭环，本轮进入横向泛化第一站：**全模型端到端 BERT-tiny（Embeddings LayerNorm + Encoder Layer 0 + Encoder Layer 1 + CLS Slice + Pooler Dense/Tanh + Classifier + Flatten）** 在未改动 A800 后端上的编译与真密文分类评测。

---

## 1. 背景与目标

历史全模型 BERT-tiny（`p2-1-bert-rules-final`，`layout="token"`，40 条独立密文）需要 **10,305 次 Boot**（预估耗时约 2,720.5 s），无法直接上 GPU 编译与评测。R16a–R21a 仅运行了单层 `bert_layer0`。

本轮在**纯 Agent 范围**内完成三项通用能力并跑通全模型端到端 A800 真密文评测：

1. **多令牌静态单令牌切片（`MultiTokenLayout` `slice`）**：在 `transformer_lower.py` 补齐 `MultiTokenLayout` 上的静态单令牌 `slice(axis=1, step=1, stop-start==1)`，输出 `TokenLayout(n, 1, D)`。对 BERT `[CLS]`（`start=0, end=1`）仅需 1 次明文掩码乘、0 次旋转；对后续 Qwen 末令牌解码头（`start=L-1, end=L`）同样原生复用。下游 Pooler `Linear(128→128)`、`tanh`、Classifier `Linear(128→2)`、`flatten` 直接复用既有 `TokenLayout(n, 1, D)` → `linear_flat` → `FlatLayout(n, 2)` 路径，新增旋转密钥为 **0**。
2. **多层规划内存收口（`plan.py`）**：全模型图包含约 1.16 万节点与 4,702 条 32,768 槽常量，现有 `record_dag` 保留常量字节键与数组引用、`collect_boot_sensitivities` 在首个 Boot 后保留全部中间值，导致 Mac 单进程 RSS 升至约 6.62 GiB，超过 4 GiB 进程上限。本轮释放 `record_dag` 常量缓存并按脏锥精确计算 `collect_boot_sensitivities` 的干净兄弟保留生命周期，保持峰值与敏感度数值**逐位等价**，将全模型 Mac 重打包峰值压至 **≤ 4.0 GiB**（预研实测约 3.62 GiB）。
3. **纯校准全模型非线性域拟合与全模型 A800 `val32` 真密文分类**：
   - 仅使用授权 `sst2-native-v1` 校准集（`calibration.npz`，索引 `0..999`，分块 100 评估以控制内存）为全模型所有 `layernorm::rsqrt`、`act`（`gelu`/`tanh`）与双层 `softmax` 拟合定义域与紧凑多项式系数，零触碰留出集、确认集与报告集。
   - 用 72 条分层授权校准样本（每长度档 24 条，索引均在 `0..999`）在锁定档案 `s2c-first-degree59-da2-q50p25` 下执行 `repack_program`（`token_layout="multi_token"`、`boot_atten_mode="xavg_sens"`、`boot_range_cap=0.36`、`atten_noise_weight=0.05`）。整网由历史 **10,305 次 Boot 降至 29 次 Boot（355.3 倍削减）**。
   - 在既有健康 A800 作业（`5475094 / gpu2`）上使用 R21a 发布编译路径与共享初始化批运行，评测两档：
     - **Arm 1（`bert-full-q50-direct`）**：29 Boot、**78 把旋转密钥**（与单层 Layer 0 相同）、997 次旋转，执行 **32 条留出 SST-2 句子（`val32`，`heldout[0:32]`，928 次原生 Boot）**，输出真密文端到端 SST-2 Top-1 准确率、与精确全模型 BERT 一致率、与近似明文一致率、logit 相对 L2 与稳态延迟。
     - **Arm 2（`bert-full-q50-hybrid4`）**：29 Boot、**55 把旋转密钥**（`--rotation-policy hybrid --rotation-min-uses 4`，密钥较 Arm 1 减少 29.5%）、1,103 次旋转，执行 4 条冻结跨轮代表样本（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`，116 次原生 Boot），验证密钥与显存节省。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`
     - `DSL/DSL_agent/scripts/pt_agent/plan.py`
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r22a_bert_full_e2e_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r22a_bert_full_e2e.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、既有测试文件、既往轮次实验脚本、`export/package.py`、`export/transformer_package.py`、`kernels/transformer.py`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络/SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离**：
   - 校准拟合与 `repack_program` 仅允许读取 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2b/bert-native-calibration/calibration.npz`（`sst2-native-v1` 索引 `0..999`）。
   - 留出评测仅允许读取 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r16a/bert-native-heldout/heldout.npz`（`sst2-native-v1` 索引 `1000..1999`），且严禁将任何留出集统计反馈回域拟合、多项式系数或 Boot 衰减参数。
   - 严禁读取确认集（`2000..2999`）或报告集（`3000..3871`）。
5. **独立口径保留**：数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
6. **Mac 资源守卫**：Mac 单进程峰值内存严禁超过 **4.0 GiB**；单并发执行，大数组使用后及时释放。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r22a/`，登记追加到同目录 `registry.jsonl`） |
| 全模型 BERT-tiny 源程序 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2a2/p2-1-bert-rules-final/model-candidate.json`（`source` 字段，41 行） |
| 全模型 BERT-tiny 权重 | `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-bert-prepare-v2-a620-20261030/model/graph/weights.npz`（全部 57 个张量） |
| 授权 SST-2 校准目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r14m2b/bert-native-calibration`（含 `calibration.npz`、`model_info.json`、`source.json`，1,000 条） |
| 授权 SST-2 留出文件 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r16a/bert-native-heldout/heldout.npz`（1,000 条，含 `labels`） |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 下的既有二进制；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用或设备 UUID 不一致，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 生产代码改动规格

### 4.1 `DSL/DSL_agent/scripts/pt_agent/transformer_lower.py`

1. 顶部 `from .kernels.layout import (...)` 增加 `MultiTokenLayout`（`export/transformer_package.py` 会通过 `inspect.getsource(transformer_lower)` 自动同步并重写为 `from .layout import (...)`，无需修改导出模块）。
2. 在 `dispatch(...)` 中、现有 `elif op.kind == 'slice' and isinstance(layout, TokenLayout):` 分支前新增 `MultiTokenLayout` 分支：

```python
    elif op.kind == 'slice' and isinstance(layout, MultiTokenLayout):
        if a['axis'] != 1 or a['step'] != 1:
            raise KernelError('only static token-position selection is supported')
        start, stop, step = slice(a['start'], a['end'], a['step']).indices(layout.L)
        if stop - start != 1:
            raise KernelError('multi-token slice currently supports single-token selection')
        if layout.feature_chunks > 1 and layout.stride != layout.n:
            raise KernelError('multi-chunk multi-token slice requires stride == n')
        group, local = divmod(start, layout.tokens_per_ct)
        pieces = []
        for chunk in range(layout.feature_chunks):
            ct = xs[group * layout.feature_chunks + chunk]
            if local:
                ct = ct.rotate(local * layout.stride)
            width = min(layout.stride, layout.D - chunk * layout.stride)
            pieces.append(ct * tr.plain(b, width))
        result = pieces, TokenLayout(layout.n, 1, layout.D)
```

3. 语义约束：
   - 当 `start == 0, end == 1`（BERT `[CLS]`）时，`local == 0`，跳过旋转，仅乘 1 次 `[0..width)` 明文掩码，输出 `TokenLayout(layout.n, 1, layout.D)`。
   - 当 `start > 0, stop == start + 1`（例如 `start == L - 1`）时，左旋 `local * layout.stride` 将目标令牌移至槽 `[0..width)` 后乘掩码，输出 `TokenLayout(layout.n, 1, layout.D)`。
   - 不满足 `axis == 1`、`step == 1`、`stop - start == 1` 或多块步幅约束时抛出 `KernelError`。

### 4.2 `DSL/DSL_agent/scripts/pt_agent/plan.py`

在不改变任何公共函数签名、返回值与数值结果的前提下，完成三处内存收口：

1. **`record_dag(...)` 释放已录常量缓存**：
   - 在 `record_dag(...)` 末尾（`inner.finalize()` 之后、返回前）：
     - 若 `hasattr(inner, '_constant_objects')`，执行 `inner._constant_objects.clear()`。
     - 若 `hasattr(inner, '_constants')`，将大字节键替换为紧凑整数键，同时保留元素计数与 `item.data is None` 语义：`inner._constants = {index: item for index, item in enumerate(inner._constants.values())}`（其中 `CostDag` 与 `DagBackend` 的 `_keep_const_data` 为 `False`，各 `item.data` 已为 `None`；`len(inner._constants)` 与 `inner.stats()['distinct_consts']` 保持完全一致）。
     - 若 `recorder is not None`，清空 `recorder._constant_objects` 与 `recorder._constants`。
2. **`collect_boot_sensitivities(...)` 精确干净兄弟保留**：
   - 在运行基线前向之前，对全部 `boot_positions` 预计算每个 Boot 的脏锥列表 `cones = [(boot, dirty, dirty_tape, dirty_last), ...]`，以及干净兄弟保留表 `needed_until: dict[int, int]`：
     - 所有 `outputs` 节点的保留期设为 `len(boot_positions)`。
     - 每个 `boot` 节点自身的保留期至少为该 Boot 的序号 `b_idx`。
     - 对第 `b_idx` 个 Boot 的 `dirty_tape` 中每条指令 `(nid, kind, args, offset)`，若某操作数 `arg` 属于 `dirty`，更新 `dirty_last[arg] = nid`；若 `arg` 既不属于 `dirty` 也不属于 `constants`，更新 `needed_until[arg] = max(needed_until.get(arg, -1), b_idx)`。
   - 基线前向遍历 `tape` 时：仅当 `nid in last_use or nid in needed_until` 才写入 `base_live[nid]`；遍历 `args` 时，凡满足 `last_use.get(arg) == nid and arg not in needed_until` 立即 `base_live.pop(arg, None)`。
   - 逐个 Boot 计算扰动敏感度后，立即从 `base_live` 弹出所有 `needed_until[nid] == b_idx` 的条目。
   - 保持对空 `boot_ids`、非法 `eps`、零基线范数、非有限值及 `check_deadline()` 的全部既有行为与异常类型不变。
   - **不修改调用方传入的 `recorded` 对象**（确保单元测试可复用 `recorded`）。
3. **`_apply_sensitivity_attenuation(...)` 与 `collect_calibration_peaks(...)` 释放临时大对象**：
   - 在 `_apply_sensitivity_attenuation(...)` 中，调用 `collect_boot_sensitivities(recorded, ...)` 返回后，立即清理局部对象 `recorded.nodes.clear()`、`recorded._inputs.clear()`、`recorded._outputs = None`，随后 `del recorded` 并调用 `gc.collect()`。
   - 在 `collect_calibration_peaks(...)` 返回 `peaks` 前清理 `constants.clear()` 并调用 `gc.collect()`。

---

## 5. 实验脚本规格：`r22a_bert_full_e2e_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r22a_bert_full_e2e_eval.py` 实现两个子命令：`mac` 与 `a800`（风格对齐 `r20b`、`r20e`、`r21a`）。

### 5.1 锁定常量与命名

- `ARM_DIRECT = "bert-full-q50-direct"`
- `ARM_HYBRID4 = "bert-full-q50-hybrid4"`
- `PILOT_TAGS = ("cal_0", "heldout_short", "heldout_mid", "heldout_long")`
  - 样本身份与 R16a–R21a 严格一致：`cal_0 = calibration[2]`（`train:59157`, 8 tokens）、`heldout_short = heldout[1]`（`train:14296`, 9 tokens）、`heldout_mid = heldout[0]`（`train:32447`, 22 tokens）、`heldout_long = heldout[18]`（`train:32470`, 28 tokens）。
- `VAL32_COUNT = 32`：对应 `heldout.npz` 位置 `0..31`（`sst2-native-v1` 全局索引 `1000..1031`），清单记入 `val32_manifest.json`（字段包含位置、全局索引、`sample_id`、有效令牌数、真实 `label`）。
- 预期发射图结构（Mac 放行强校验，72 条分层授权校准样本、29 Boot 方案）：
  - `bert-full-q50-direct`：`(boots=29, mulcc=231, rescalec=434, rotatec=997, rot_keys=78, sumM=465)`
  - `bert-full-q50-hybrid4`：`(boots=29, mulcc=231, rescalec=434, rotatec=1103, rot_keys=55, sumM=465)`

### 5.2 纯校准全模型非线性域拟合函数：`calibrate_full_transformer_program`

导出可单测函数：

```python
def calibrate_full_transformer_program(
    program,
    weights,
    calibration_inputs,
    *,
    chunk_size: int = 100,
    rsqrt_margin: float = 1.5,
    act_margin: float = 0.25,
    score_margin: float = 0.25,
    inv_scale_margin: float = 1.5,
    step_domain: tuple[float, float] = (0.012, 1.35),
    final_domain: tuple[float, float] = (0.012, 1.35),
) -> tuple[Program, dict, dict]:
```

实现要求：
1. 校验所有边界与正参数合法性；校验 `calibration_inputs` 为非空有限字典且所有张量第 0 维长度一致。
2. 定义分块观测辅助函数，以 `chunk_size` 切片调用 `transformer_tensor.run(..., act_mode="exact")` 聚合全局 `(min, max)`，单次峰值内存低于 600 MB：
   - 第 1 遍：观测原程序全部 `layernorm`/`rmsnorm::rsqrt` 与 `act` 输入范围。
   - 第 2 遍：将全部 `softmax` 置为 `shift=0.0, steps=0, inv_scale=1.0`，观测各 `softmax::exp` 原始分数范围 `(lo, hi)`。
   - 第 3 遍：将全部 `softmax` 置为 `shift=hi, steps=2, inv_scale=1.0`，观测各 `softmax::inv` 行和范围 `(row_min, row_max)`。
3. 更新程序算子属性：
   - `layernorm` / `rmsnorm`：`rsqrt_domain = (lo / rsqrt_margin, hi * rsqrt_margin)`，保留原方法与阶数。
   - `act`：`domain = (lo - act_margin * (hi - lo), hi + act_margin * (hi - lo))`，保留原方法与阶数（`gelu deg=31`、`tanh deg=63`）。
   - `softmax`：
     - `span = hi - lo`；`exp_domain = ((lo - score_margin * span - hi) * 0.25, (hi + score_margin * span - hi) * 0.25)`；
     - `inv_scale = row_max * inv_scale_margin`；`inv_domain = (row_min / inv_scale_margin / inv_scale, 1.0)`；
     - `shift = hi`、`steps = 2`、`exp_method = "cheb"`、`exp_deg = 11`、`inv_method = "remez"`、`inv_deg = 31`、`inv_fit = "relative"`、`step_inv_method = "remez"`、`step_inv_domain = step_domain`、`step_inv_deg = 15`、`step_inv_fit = "relative"`、`final_inv_method = "newton"`、`final_inv_domain = final_domain`、`final_inv_deg0 = 31`、`final_inv_iters = 1`、`final_inv_fit = "relative"`（其余互斥属性置 `None`）。
4. 调用 `frozen_table(compact_program)` 生成冻结多项式系数表 `compact_table`，返回 `(compact_program, compact_table, diagnostics)`。

### 5.3 Mac 阶段（`mac` 子命令与 `R22A_MAC_PASS` 门控）

为确保 Mac 单进程峰值内存严格 ≤ 4.0 GiB，各重型子阶段可采用短生命周期工作子进程隔离（与 R21a 相同）并显式记录每个工作进程的 `peak_rss_bytes`：

1. **划分校验**：复用 `r16a._partition(calibration_dir)` 校验 `sst2-native-v1` 与 `seed == 20261024`，确认 `calibration == [0..999]`、`heldout == [1000..1999]`；确认仅读取 `calibration.npz`（1,000 条）与 `heldout.npz`（1,000 条），确认集与报告集读取计数均为 0。
2. **纯校准拟合**：用 `calibration.npz` 全部 1,000 条样本调用 `calibrate_full_transformer_program`，将参数与各节点观测范围写入 `r22a/calibration-diagnostics.json`。
3. **离线明文质量与定义域核验（冻结后只读评测，绝不回传）**：
   - 分块（`chunk_size=100`）在 `heldout.npz` 全部 1,000 条留出样本上运行精确全模型 BERT 与拟合后近似全模型 BERT，记录：
     - 1,000 条留出集精确 SST-2 Top-1、近似 SST-2 Top-1、精确与近似一致率、logit 相对 L2（中位数、P95、最大值）、全部 16 处非线性点（5 个 `layernorm::rsqrt` + 3 个 `act` + 2×4 个 `softmax`）的观测范围与越界次数。
     - `val32`（`heldout[0:32]`）精确与近似 logits、Top-1、一致率、最小 logit 间隔与 logit 相对 L2。
   - **放行条件**：1,000 条留出集全部 16 处非线性点越界总数为 `0`；精确-近似一致率 `≥ 995/1000`；近似 SST-2 Top-1 `≥ 915/1000`；`val32` 精确与近似一致 `32/32` 且 logit 相对 L2 中位数 `≤ 2.0e-3`。
4. **全模型重打包（`repack_program`）**：
   - 使用 `select_stratified_calibration(np.arange(1000), cal_mask, per_tier=24)` 选取 **72 条分层授权校准样本**（每长度档 24 条，索引严格在 `0..999`）。
   - 调用 `repack_program`：`scale_mode="s2c_q50p25"`、`token_layout="multi_token"`、`boot_atten_mode="xavg_sens"`、`boot_range_cap=0.36`、`atten_noise_weight=0.05`、`latency_model="profile"`。
   - 校验计划 Boot 数 `== 29`，记录 `repack_wall_s`、`sumM`、`boot_atten_factors`、`boot_xavg_p` 与工作进程峰值 RSS（必须 `≤ 4.0 GiB`）。
5. **两档发射与理想回放验证**：
   - Arm 1（`bert-full-q50-direct`）：`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct`。
   - Arm 2（`bert-full-q50-hybrid4`）：`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy hybrid --rotation-min-uses 4`。
   - 校验两档算子计数与旋转密钥数完全命中第 5.1 节预期；分别记录 `emit_wall_s`、`.mlir.gz` 大小、ALAP 前后平均旋转层位。
   - 为 Arm 1 生成 **32 份 `val32` 夹具**（`heldout[0:32]`）及对应精确参考 logits；为 Arm 2 生成 **4 份代表夹具**（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`）及对应精确参考 logits。
   - 全部 36 份夹具逐份执行独立理想回放（`_replay_trace`），强校验：
     - 每份输出接口为 2 个输入密文（`input_0`、`input_1`）、1 个输出密文（`output_0`），填充槽 `[2:32768]` 参考值严格为 `0.0`；
     - 最大理想回放绝对误差满足 `1e-12 + 1e-12*|ref|`；
     - 全部 36 份夹具中每个样本的 29 处 Boot 输入峰值满足 `max_boot_peak <= 0.65` 且 `sites_over_0p90 == 0`、`sites_over_1p00 == 0`。
6. 输出 `r22a/mac-summary.json`（含 `status: "R22A_MAC_PASS"`）及打包到 `r22a/stage/` 的 A800 上传材料（两档 package/trace、32 份 `val32` 夹具与精确参考、4 份 Arm 2 夹具与精确参考、`val32_manifest.json`、`selection.json`）。只有 `status == "R22A_MAC_PASS"` 才允许进入 A800 阶段。

### 5.4 A800 阶段（`a800` 子命令与验收指标）

1. **环境强检**：在既有作业 `5475094 / gpu2` 校验 GPU UUID、锁定 `hecate-opt` 与 `poseidon_s2c_plan_runner` 可执行权限、`selection.json` 状态为 `R22A_MAC_PASS`。
2. **发布编译与 RuntimePlan 审计（两档各 1 次 `hecate-opt`）**：
   - 使用 R21a 发布编译参数（`compile_profile="release"`、`elide_large_attrs=True`、`omit_debuginfo=True`）编译 Arm 1 与 Arm 2。
   - 两档均执行 `audit_compile_runtime_plan_only`，强校验：
     - `len(audit["boots"]) == 29`；
     - `plan["format_version"] in (2, 3)`、不含 `waterline`、存在 `release` 内存复用步；
     - 记录 `hecate_compile_s`、`rp_only_audit_s`、`total_compile_and_audit_s`、`plan_bytes`、`bundle_bytes`。
3. **共享初始化真密文执行**：
   - **Arm 1（`bert-full-q50-direct`）**：单次 `poseidon_s2c_plan_runner` 共享初始化批运行全部 **32 份 `val32` 夹具**（928 次原生 Boot）。
   - **Arm 2（`bert-full-q50-hybrid4`）**：单次 `poseidon_s2c_plan_runner` 共享初始化批运行 **4 份代表夹具**（116 次原生 Boot）。
   - 全部 36 次密文解码逐份执行：
     - `host_boot_instructions == 0`、`secret_key_assisted_refresh is False`、`native_boot_instructions == 29`；
     - 29 处 Boot 指令 `(ordinal, output_id)` 与 `runtime-plan-only-audit.json` 逐站完全一致；
     - 独立记录每个样本的：
       - `pred_cipher = int(np.argmax(real[:2]))`、`pred_approx = int(np.argmax(ref[:2]))`、`pred_exact = int(np.argmax(exact[:2]))`、`label`；
       - `logit_rel_l2_vs_approx = ||real[:2] - ref[:2]||_2 / ||ref[:2]||_2`；
       - `logit_rel_l2_vs_exact = ||real[:2] - exact[:2]||_2 / ||exact[:2]||_2`；
       - `full_slot_rel_l2_vs_approx = ||real - ref||_2 / ||ref||_2`；
       - `padding_max_real = max(|real[2:]|)`、`padding_max_imag = max(|imag[2:]|)`；
       - `max_abs_real`、`max_abs_imag`、`original_tolerance_passed`（严格按 `1e-5 + 1e-4*|ref|` 全槽判定）；
       - `online_execution_ms`、`key_generation_ms`、`shared_init_ms`、`shared_setup_ms`、`allocated_peak_bytes`、`operators`。
4. **阶段验收标准（全部通过判 `R22A_A800_COMPLETE`，若全部 36 次密文解码与 1,044 次原生 Boot 审计通过但存在阶段指标未达标则判 `R22A_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`bert-full-q50-direct`，`val32`） | Arm 2（`bert-full-q50-hybrid4`，4 样本） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `29 / 0`（928 次逐站核验） | `29 / 0`（116 次逐站核验） |
| 旋转密钥数 | `78` | `55`（严格少于 Arm 1，密钥生成与峰值活分配均低于 Arm 1） |
| 密文 SST-2 Top-1 | `≥ 30/32`（精确参考 `31/32`） | 汇报逐样本真实标签命中 |
| 密文与精确全模型 BERT 一致 | `≥ 31/32` | `4/4` |
| 密文与近似明文一致 | `≥ 31/32` | `4/4` |
| Logit 相对近似明文 L2（中位 / 最大） | `≤ 5.0e-3` / `≤ 2.0e-2` | 留出 3 样本中位 `≤ 5.0e-3` |
| Logit 相对精确全模型 L2 中位 | `≤ 6.0e-3` | 留出 3 样本中位 `≤ 6.0e-3` |
| 全槽相对近似明文 L2（中位 / 最大） | `≤ 5.0e-3` / `≤ 2.0e-2` | 留出 3 样本中位 `≤ 5.0e-3` |
| 填充槽 `[2:32768]` 最大实部与虚部误差 | 均 `≤ 1.0e-5` | 均 `≤ 1.0e-5` |
| 全槽最大虚部误差 | `≤ 5.0e-4` | `≤ 5.0e-4` |
| 在线执行延迟 | 稳态 31 样本中位 `≤ 4.20 s`，P95 `≤ 4.30 s` | 4 样本中位 `≤ 4.35 s` |
| 峰值活分配显存 | `≤ 45.0 GiB` | 严格低于 Arm 1 |

5. **历史对照与独立报告**：
   - 在 `a800-summary.json` 中纳入对照表：历史全模型 `token` 布局（10,305 Boot） vs R21a 单层 BERT Layer 0（14 Boot, 1.670 s, 78 密钥） vs R22a 全模型 BERT-tiny `direct`（29 Boot, 78 密钥, `val32` 端到端 SST-2） vs R22a `hybrid(4)`（29 Boot, 55 密钥）。
   - 独立字段汇总：`original_tolerance_passed_count`（`x/36`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 证据完整回传到 Mac `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22a/`，在 Mac 本地独立复核全部 36 份 `decoded.json`、`report.json` 与 `runtime_trace.jsonl` 后写入 `a800-verification.log`，再向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加本轮记录。

---

## 6. 定向单元测试与既有回归

### 6.1 本轮新增测试：`test_r22a_bert_full_e2e.py`（T1–T4）

1. **T1（`MultiTokenLayout` 单令牌 `slice` 与打包等价性）**：构造合成小模型（`L=8, D=16, slots=1024`），分别测试 `start=0, end=1`（CLS，0 旋转）与 `start=7, end=8`（末令牌，旋转 `7 * stride`）接入 `linear(16→16)` + `act(tanh)` + `linear(16→2)` + `flatten`，验证与 `tensor_run` 差值 `≤ 1e-12`，输出布局为 `FlatLayout(1024, 2)`，导出独立包 `export_package` 能通过重放与 `make_fixture`；验证 `step != 1`、`axis != 1`、`stop - start > 1` 均抛出 `KernelError`。
2. **T2（`plan.py` 内存收口与逐位等价性）**：在带残差/跳连的多 Boot 合成 DAG 上，验证 `record_dag` 返回后 `len(inner._constant_objects) == 0`、`all(v.data is None for v in inner._constants.values())` 且 `inner.stats()['distinct_consts']` 保持精确；验证改进后的 `collect_boot_sensitivities` 与保留全量 `base_live` 的独立参考实现逐站差值为 `0.0`（或 `≤ 1e-15`），且不修改传入的 `recorded.nodes`。
3. **T3（纯校准全模型拟合与划分守卫）**：在双层含 `layernorm`、`act`、`softmax` 的合成模型上验证 `calibrate_full_transformer_program` 分块观测与整批观测结果一致、所有非线性节点更新为预期结构且零触碰外部数组；验证非法参数与越界索引被拒绝。
4. **T4（A800 汇总与门控判定）**：用合成的 32 份 `val32` 与 4 份 `hybrid4` 样本结果测试 `r22a_bert_full_e2e_eval.py` 的指标聚合（稳态 31 样本中位与 P95、Top-1、精确/近似一致率、填充槽、原容差独立统计、`formal_security="NOT_MET"`）及 `R22A_A800_COMPLETE` / `R22A_A800_COMPLETE_PARTIAL` 门控分支。

### 6.2 必跑测试命令

与 R21a 保持同一现役回归集合并加入 R21a 单测（共 11 组既有回归 + 本轮 T1–T4；不含此前基线即已失配的两组旧 Qwen 兼容测试 `test_qwen_agent_cost_lifetime.py` 与 `test_qwen_agent_compact_record.py`）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r22a_*.py' -v
PYTHONPATH=".:pt_agent/tests" python3 -m unittest \
  pt_agent/tests/test_r17a_modular_pipeline.py \
  pt_agent/tests/test_r19a_s2c_gpu_v4.py \
  pt_agent/tests/test_r19b_multi_token.py \
  pt_agent/tests/test_r19c_s2c_opt.py \
  pt_agent/tests/test_r19f_xavg_int_atten.py \
  pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
  pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
  pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py \
  pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py \
  pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py \
  pt_agent/tests/test_r21a_offline_gen_and_template_compile.py -v
```

全部定向测试（T1–T4）与 11 组现役既有回归（共 53 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 7. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R22a 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R22A_A800_COMPLETE`、`R22A_A800_COMPLETE_PARTIAL` 或阻塞状态）及关键对照表（Mac 放行指标 + A800 Arm 1 `val32` 端到端 SST-2 分类准确率/一致率/延迟/显存 + Arm 2 `hybrid(4)` 密钥/显存/延迟对比 + 独立旧容差与 `formal_security = "NOT_MET"`）；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

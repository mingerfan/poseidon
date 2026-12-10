# R26b：`BERT-base (T=128)` 融合 BSGS 令牌斜排注意力、`direct` 旋转与 `FFN512` 实测收口

## 1. 目标与边界

### 1.1 背景与目标

R26a 在真实预训练 `BERT-base (T=128)` 上完成了全 12 层 256 条 SST-2 留出精度验证（与精确 PyTorch **256/256** 分类一致、准确率 **98.44% vs 98.44%**、0 越界）和 A800 三臂 28 次真密文实测，但组合单层在线延迟为 **24.203 s**（`CoreAttn` **12.759 s**、`O+Res+LN1` **0.736 s**、`FFN256` **0.708 s**）。A800 算子剖面显示，延迟集中在两处：

1. `CoreAttn` 的对角归约（`sum_slots(dh=64)`）与广播（`broadcast(dh=64)`）产生 **7,060 次旋转**（耗时 **7.696 s**，占总在线时间 **60.4%**）；
2. `O+Res+LN1` 与 `FFN256` 使用 `hybrid8` 策略把旋转分别放大到 **319 次** 与 **340 次/256 通道**，且 `3072` 宽 FFN 拆成 12 个 `FFN256` 分片导致 12 次重复输入加密与输出合并开销。

本轮（R26b）仅改动 **1 个** 通用生产文件，在不重编任何 C++ 编译器或运行器、不改任何权重或密码学参数、不放松任何精度的前提下，落地三项通用优化并在 Mac 与 A800 上完成端到端实测收口：

1. **融合 BSGS 令牌斜排注意力（`_skew_tokens` + `_multi_matmul_chunked`）**：在满环密排分块注意力路径中，将 `K` 和 `V` 按头内维度 `j` 沿令牌环斜排（`out[t, h, j] = in[(t + j) % L, h, j]`），配合融合的 baby-step / giant-step 槽位重排，彻底消除 `QK^T` 的 `sum_slots(dh)` 和 `AV` 的 `broadcast(dh)`。在 `BERT-base (L=128, H=12, dh=64, stride=256)` 上，纯 `QK^T + AV` 旋转次数由 **6,561** 降至 **1,794**（**3.66×**），`CoreAttn` 总旋转由 **7,060** 降至 **2,069**（**3.41×**，减少 **4,991** 次旋转），`AddCC` 由 **7,192** 降至 **3,718**（**1.93×**），`CoreAttn` A800 在线延迟预计由 **12.76 s** 降至 **~7.3 s**；
2. **三臂统一 `direct` 旋转策略**：`CoreAttn`（89 键）、`O+Res+LN1`（50 键，旋转由 319 降至 202）、`FFN512`（46 键，旋转由两片 `FFN256` 的 680 降至 230，**2.96×**）均使用 `rotation_policy='direct'`，彻底消除 `hybrid8` 旋转分解放大；
3. **`FFN512` 双倍通道分片（6 片覆盖完整 3,072 通道）与工程收口**：将 FFN 分片宽度由 256 升至 512（2 Boot、6,208 `encode`、`bundle/data.bin ≈ 1.52 GiB`），并在新实验脚本中永久修复 R26a 的三项工程缺陷（动态单卡 GPU/UUID 监控、消除循环变量遮蔽、`verify_a800` 浮点汇总容差比较），令组合单层 `BERT-base (T=128)` 在线延迟由 **24.203 s** 降至 **≤ 18.0 s**（预计 **~15.5–16.5 s**）。

### 1.2 硬边界

- **改动白名单**：
  - 生产代码（仅 1 个文件）：`DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`。
  - 新增实验与测试（2 个文件）：
    - `DSL/DSL_agent/scripts/pt_agent/experiments/r26b_bert_base_t128_eval.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r26b_bert_base_t128.py`
  - 文档（仅 1 个文件）：`DSL/DSL_agent/docs/pt_agent/STATUS.md`。
- **禁止改动**：所有既有测试（含 `test_r26a_bert_base_t128.py`）、`r26a_bert_base_t128_eval.py`、`layout.py`、`export/gpu.py`、`plan.py`、`third_party/`、`src/`、`ckks-runtime`、`Dacapo` 与锁定二进制均保持零改动。
- **数据与基础设施纪律**：
  - 仅允许读取 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/samples/{calibration,heldout}.npz`（`train[0:256]` 与 `train[256:512]`）；`confirm_sample_reads == 0`、`report_sample_reads == 0`；禁止联网、下载、安装或 DeepSeek 调用。
  - Mac 全部实验与测试单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`），单进程峰值 RSS 严格 `≤ 4.0 GiB`。
  - A800 仅在当前用户已运行的 A800 Slurm 作业上执行（若无运行中 A800 作业则停在 `R26B_MAC_PASS` 并记入 `STATUS.md` 阻塞栏），严禁新建或取消 Slurm 作业，严禁重编 `hecate-opt` 或 `poseidon_s2c_plan_runner`。
  - 独立保留原逐槽 CKKS 容差判定（`1e-5 + 1e-4|ref|`，`original_tolerance_passed_count`）与 `formal_security = "NOT_MET"`；严禁自行 `git commit`、`git push` 或发起 PR。

---

## 2. 生产代码改动（仅 `kernels/transformer.py`）

### 2.1 `_skew_tokens(b, ct, length, stride, dh, direction=1)`

在 `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py` 中新增通用模型中立辅助函数 `_skew_tokens`：

- 输入：后端 `b`、满环单组密文 `ct`（`length * stride == b.slots`）、序列长 `length`、步幅 `stride`、2 的幂头宽 `dh`、方向 `direction`（默认 `+1`）。
- 数学定义：对所有令牌 `t in [0, length)`、头索引 `h` 与头内槽位 `j in [0, dh)`，输出槽位 `(t, h, j)` 等于输入槽位 `((t + direction * j) % length, h, j)`。
- BSGS 实现：取 `g = 1 << (dh.bit_length() // 2)`、`b_size = dh // g`（例如 `dh=64` 时 `g=8, b_size=8`；`dh=16` 时 `g=4, b_size=4`；`dh=8` 时 `g=2, b_size=4`）：
  1. 预计算 `baby_rots = [ct if r == 0 else ct.rotate((direction * r) * stride) for r in range(b_size)]`；
  2. 对 `k in range(g)`，逐 `r in range(b_size)` 取 `j = k * b_size + r`，用 `vector(b, ('transformer.multi.skew', b.slots, dh, j), ...)` 缓存周期掩码 `(np.arange(b.slots) % dh == j)`，累加 `baby_rots[r] * mask_j`，再对 `k > 0` 旋转 `(direction * k * b_size) * stride`；
  3. 用 `accumulate(parts)` 合并返回。
- 旋转代价：`dh=64` 仅 `(b_size - 1) + (g - 1) = 14` 次旋转（3 个密文共 42 次），掩码天然满足 `period = b.slots // dh` 的周期结构，会被 `plan.py` 的 `_PeriodicConst` 无损压缩。

### 2.2 保留对角回退 `_multi_matmul_chunked_diag` 并升级 `_multi_matmul_chunked`

1. 将当前 R26a 的 `_multi_matmul_chunked` 实现重命名为私有回退函数 `_multi_matmul_chunked_diag(b, left, ll, right, rl, transpose_b, heads, kv_heads, scale, keep, dh)`，保持原有计算逻辑与签名完整保留，供 `length % dh != 0` 回退及单元测试对照使用。
2. 升级 `_multi_matmul_chunked`：
   - 保留 R26a 全部前置维度、满环单组、2 的幂与布局校验（非法输入仍抛出 `KernelError`）。
   - 若 `length % dh != 0`，直接委托 `_multi_matmul_chunked_diag(...)` 返回。
   - 当 `length % dh == 0` 时，令 `chunks = rl.feature_chunks`、`ratio = head_stride // dh`、`halves = length // dh`、`head_offsets = np.arange(stride // head_stride) * head_stride`、`radix = min(8, dh)`，预计算 `valid_tokens = [_score_keys(score, 0, 0, delta, keep) for delta in range(length)]`。
   - **掩码构造 `build_mask(tag, d, b_step, sub, wrap, coeff)`**：
     - 分解 `m, r = divmod(d, dh)`；
     - `wrap=False` 取 `j_lo, j_hi = 0, (dh - r if m == halves - 1 else dh)`；`wrap=True` 取 `j_lo, j_hi = dh - r, dh`。若 `j_lo >= j_hi` 返回 `None`。
     - 对每个 `j in range(j_lo, j_hi)`，对应对角偏移 `delta = (d + j) % length`，将有效令牌 `toks = valid_tokens[delta]` 的槽位 `pos = (toks[:, None] * stride + head_offsets + sub * dh + j + b_step) % b.slots` 置为 `coeff`。
     - 以 `vector(b, key, build)` 缓存常量（`keep == 'all'` 时 `key` 与 `d` 仅通过 `(m == halves - 1, r)` 区分以提高跨 `m` 掩码复用）；若掩码全零返回 `None`，否则返回 `b.const(arr)`。
   - **融合 BSGS 斜排 `QK^T`（`transpose_b=True`）**：
     - `scale == 0.0` 时保持返回全零分值与 `score` 布局；否则 `coeff = 1.0 if scale is None else float(scale)`。
     - 对每个特征块 `c, keys in enumerate(right)`：
       1. `k_skew = _skew_tokens(b, keys, length, stride, dh, direction=1)`；
       2. `k_rots = _rot_table(k_skew, length, stride, min(8, length))`；
       3. 建 `buckets = [{} for _ in range(ratio)]`；对 `d in range(length)`，令 `m, r = divmod(d, dh)`、`k_step, b_step = divmod(r, radix)`：
          - 计算 `prod = left[c] * k_rots[d]` 与单次 baby 旋转 `shifted = prod if b_step == 0 else prod.rotate(-b_step)`（同一 `shifted` 同时服务所有 `sub` 与 `wrap=False/True`）；
          - 对每个 `sub in range(ratio)`：
            - 若 `cm = build_mask('transformer.multi.skew_qk', d, b_step, sub, False, coeff)` 非空，追加 `shifted * cm` 到 `buckets[sub][sub * dh - m * dh - k_step * radix]`；
            - 若 `m == halves - 1 and r > 0` 且 `cm_w = build_mask('transformer.multi.skew_qk', d, b_step, sub, True, coeff)` 非空，追加 `shifted * cm_w` 到 `buckets[sub][sub * dh + dh - k_step * radix]`。
       4. 对每个 `sub in range(ratio)`，先对每个 `g_shift` 组内 `accumulate(group)` 再执行单次 giant 旋转 `acc.rotate(g_shift)`（`g_shift == 0` 省略），最后 `accumulate(terms)` 追加到 `result`。
     - 返回 `result, score`。
   - **融合 BSGS 斜排 `AV`（`transpose_b=False`）**：
     - 对每个特征块 `c, values in enumerate(right)`：
       1. `v_skew = _skew_tokens(b, values, length, stride, dh, direction=1)`；
       2. `v_rots = _rot_table(v_skew, length, stride, min(8, length))`；
       3. 按 `(sub, shift)` 缓存分值密文 `left[c * ratio + sub]` 的 giant 旋转结果 `get_giant(sub, shift)`；
       4. 对 `d in range(length)`，令 `m, r = divmod(d, dh)`、`k_step, b_step = divmod(r, radix)`，收集所有 `sub in range(ratio)` 的非空项：
          - `wrap=False`：`get_giant(sub, m * dh + k_step * radix - sub * dh) * build_mask('transformer.multi.skew_av', d, b_step, sub, False, 1.0)`；
          - `wrap=True`（仅 `m == halves - 1 and r > 0`）：`get_giant(sub, k_step * radix - dh - sub * dh) * build_mask('transformer.multi.skew_av', d, b_step, sub, True, 1.0)`；
          - 若非空，先跨 `sub` 与 `lo/hi` 用 `accumulate(masked_parts)` 合并为单密文，再执行单次 baby 旋转 `aligned = merged if b_step == 0 else merged.rotate(b_step)`，乘以 `v_rots[d]` 加入 `terms`。
       5. `result.append(accumulate(terms))`。
     - 返回 `result, MultiTokenLayout(b.slots, length, heads * dh, stride)`。

---

## 3. 实验脚本设计：`r26b_bert_base_t128_eval.py`

新增 `DSL/DSL_agent/scripts/pt_agent/experiments/r26b_bert_base_t128_eval.py`，提供 `mac`、`a800`、`verify_a800` 与内部 `_worker` 四个子命令，保持顶层惰性导入（仅导入标准库与 `numpy`，严禁顶层导入 `torch`、`transformers`、`pt_agent.export.gpu` 或 `pt_agent.transformer_tensor`）。

### 3.1 三臂与实测实例定义

| 臂标识 | 模板实例（编译） | 零重编目标实例 | 旋转策略 | 重打包参数 | 规划 Boot 上限 | 独立旋转键上限 | `encode` 上限 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `bert-base-core-attn-l0-template-direct` | `layer_0` | `layer_1` | `direct` | `xavg_int`, `cap=0.30` | `≤ 34` | `≤ 96` | `≤ 1,500` |
| `bert-base-o-res-ln1-l0-template-direct` | `layer_0` | `layer_1` | `direct` | `xavg_sens`, `cap=0.36` | `≤ 4` | `≤ 56` | `≤ 4,700` |
| `bert-base-ffn512-l0-template-direct` | `l0_s0` | `l0_s1`, `l1_s0` | `direct` | `xavg_sens`, `cap=0.36` | `≤ 4` | `≤ 56` | `≤ 6,500` |

说明：
- 统一模板配置为 `TEMPLATE = dict(rotation_policy='direct', s2c_lazy_rescale=True, s2c_alap_levels=True)`；所有 `trace_model.py` 调用均显式传入 `--rotation-policy direct --s2c-lazy-rescale --s2c-alap-levels`。
- `FFN512` 沿用 R26a `FFN256` 的独立分片程序结构（`linear(768→512) -> act(gelu, cheb, deg=63) -> linear(512→768)`，无残差和 `LN2`），6 个宽度为 512 的分片精确覆盖完整 3,072 通道。
- `_emit` 中在 28-bit 量化审计后必须显式 `del tape; gc.collect()`，在捕获模板基线 `signature` 与 `earth_boots` 后必须显式 `del captured; gc.collect()` 再进入目标实例循环，并在每个目标实例回放结束后 `del rebound, captured; gc.collect()`，保证 `FFN512` 峰值 RSS 远低于 `4.0 GiB`。

### 3.2 修复 R26a 三项工程缺陷

1. **动态单卡 GPU 检测与独立监控器**：
   - 新增 `_resolve_visible_gpu(environ)`：优先读取 `CUDA_VISIBLE_DEVICES`，未设置时依次回退 `SLURM_STEP_GPUS`、`SLURM_JOB_GPUS`；仅接受单个设备索引或 UUID（空值或含逗号直接抛出 `ValueError`）。
   - `_gpu_precheck` 查询 `nvidia-smi -i <device> --query-gpu=name,uuid --format=csv,noheader`，确认设备名含 `A800` 并返回 `(job, node, device, uuid)`。
   - `_run_device` 自带轻量 GPU 采样器，后台每秒轮询 `nvidia-smi --id=<uuid> --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits` 记录峰值显存（`MiB`），彻底移除对 `r15b_a800_resnet20_eval` 硬编码 `UUID` 的依赖。
2. **消除 `_run_device` 循环变量遮蔽**：构造 `poseidon_s2c_plan_runner` 命令行参数时使用 `filename`（禁止复用外层参数名 `name`），确保 `_score_device` 始终收到真实实例名（`layer_0`/`l0_s0` 等）。
3. **`verify_a800` 浮点容差与离散严格校验**：
   - 新增 `_compare_verdict(expected, recorded, rel_tol=1e-12, abs_tol=1e-12)`：递归核对字典键集合、列表长度及所有非浮点字段（`bool`、`int`、`str`、`None`）严格相等；对浮点数值采用 `math.isfinite` 且 `math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)` 校验。
   - `verify_a800` 独立重算全部 28 份解码、全站原生 Boot、4 次零重编模板绑定与 `stage_verdict`，用 `_compare_verdict(verdict, recorded)` 核对（消除 R26a `1.11e-15` 汇总浮点误报，同时任何 `> 1e-12` 漂移或离散字段差异立即抛出 `ValueError`）。

---

## 4. 验收阶段与指标

### 4.1 Mac 阶段（`mac` 子命令，全通过判 `R26B_MAC_PASS`）

全部子步骤经 `run_component` 隔离进程 + `4.0 GiB` RSS 守卫串行执行，输出至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r26b/`：

1. **`profile_l01`**：验证 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/split_manifest.json` 划分合法（`confirm_sample_reads == 0`、`report_sample_reads == 0`）；计算并写出 `layout-counts.json`，同时校验两项压缩指标：
   - 相对 `stride=2048` 的 L0 `Attn+LN1`：`mul_cc` 降幅 `≥ 12×`、`rot` 降幅 `≥ 35×`（实测 `109,352 → 2,685`，**40.7×**）；
   - 相对 R26a 对角路径（`_multi_matmul_chunked_diag`）的 L0 `CoreAttn`：`mul_cc` 相等、`rot` 降幅 `≥ 3.0×`（实测 `6,561+275 → 2,069`）。
   - 流式抽取 L0–L1 校准与留出精确输入及权重。
2. **`calibrate_l01` & `heldout_l01`**：
   - 沿用 R26a 精确校准策略生成 `L0/L1` 冻结表与 7 个目标实例权重（`CoreAttn L0/L1`、`O+Res+LN1 L0/L1`、`FFN512 l0_s0/l0_s1/l1_s0`）；
   - 在全部 256 条 SST-2 留出样本（batch=2）上验证 7 个实例零越界且通过明文 L2 验收线（`CoreAttn` 中位 `≤ 5.0e-3`、最大 `≤ 6.0e-3`；`O+Res+LN1` 中位 `≤ 5.0e-4`、最大 `≤ 1.0e-3`；`FFN512` 中位 `≤ 5.0e-3`、最大 `≤ 7.0e-3`），选出确定性 `REP4` 样本（`p10/p35/p65/p95`）并保存参考张量。
3. **三臂重打包（`repack_core_attn`、`repack_o_ln1`、`repack_ffn512`）**：验证均自动选中 `multi_token, gap=256`，规划 Boot 满足表 3.1 上限。
4. **三臂发射、28-bit 编码审计与 28 份独立理想回放**：
   - `direct` 发射满足表 3.1 的 Boot、旋转键、`encode` 上限，且 `CoreAttn` 旋转数 `≤ 2,200`（相对 R26a `7,060` 降幅 `≥ 3.2×`）、`O+Res+LN1` 旋转数 `≤ 220`、`FFN512` 旋转数 `≤ 260`（相对两片 R26a `FFN256` 的 `680` 降幅 `≥ 2.6×`）；
   - 3 个模板的 28-bit 稀疏编码审计满足 `worst.max_abs ≤ 5.0e-5` 且量化回放最大相对 L2 `≤ 2.0e-3`；
   - 4 个零重编目标实例（`CoreAttn L1`、`O+Res+LN1 L1`、`FFN512 l0_s1/l1_s0`）均满足 `structure_signature` 与 `earth_boots` 完全一致，载荷替换率满足 `_payload_gate`（`CoreAttn` `changed > 0`，`O+Res+LN1` 与 `FFN512` `≥ 90%`）；
   - 全部 28 份独立理想回放通过数学容差（`1e-12 + 1e-12|ref|`），`max_boot_peak ≤ 0.85` 且 `sites_over_0p90 == sites_over_1p00 == 0`；
   - 全部组件最高单进程 RSS `≤ 4.0 GiB`。通过后打包 `stage/` 并写出 `mac-summary.json`（`status = "R26B_MAC_PASS"`）。

### 4.2 A800 阶段（`a800` + `verify_a800`，全通过判 `R26B_A800_COMPLETE`）

1. **前置核查**：确认 `stage/selection.json` 为 `R26B_MAC_PASS`、当前用户存在运行中的 A800 Slurm 作业，以及锁定 `hecate-opt`（`/work/home/lihaoyu26/poseidon-a800-5473110/bin/hecate-opt`）和 `poseidon_s2c_plan_runner`（`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner`）可执行；否则停在 `R26B_MAC_PASS` 并记入 `STATUS.md` 阻塞栏。
2. **三臂执行**：3 次 `hecate-opt` release 编译 + 4 次零重编模板复用，共 **28 次真密文解码**（每例 4 样本共享初始化运行 `REP4`），使用 `BOOT_PROFILE = 's2c-first-degree59-da2-q50p25'` 与各臂实测 `direct` 旋转键数作为 `--rotation-limit`。
3. **阶段验收标准**（全部通过判 `R26B_A800_COMPLETE`；若 28 次真密文解码、全站原生 Boot 与 4 次零重编模板审计全过但存在阶段指标未达标，则判 `R26B_A800_COMPLETE_PARTIAL`）：

| 维度 | Arm 1（`CoreAttn`, `L0–L1`, `direct`） | Arm 2（`O+Res+LN1`, `L0–L1`, `direct`） | Arm 3（`FFN512`, `l0_s0/s1 + l1_s0`, `direct`） |
| --- | --- | --- | --- |
| 原生 Boot / 宿主 Boot | `expected_core_boots / 0`（8 次逐站核验） | `expected_oln_boots / 0`（8 次逐站核验） | `expected_ffn_boots / 0`（12 次逐站核验） |
| 零重编模板复用 | `hecate_opt_invocations == 0`、结构与 Boot 合约全同；`rebind_speedup ≥ 1.8×` 且 `rebind_and_audit_s ≤ 8.0 s` | `hecate_opt_invocations == 0`、结构与 Boot 合约全同；`rebind_speedup ≥ 2.5×` | `hecate_opt_invocations == 0`、结构与 Boot 合约全同；`rebind_speedup ≥ 2.5×` |
| 相对近似与精确 L2（全 / 有效令牌） | 中位 `≤ 1.0e-2`、最大 `≤ 2.5e-2`；最小余弦 `≥ 0.999` | 中位 `≤ 5.0e-3`、最大 `≤ 1.5e-2`；最小余弦 `≥ 0.9995` | 中位 `≤ 1.0e-2`、最大 `≤ 2.5e-2`；最小余弦 `≥ 0.999` |
| 虚部误差 | `rel_max_imag ≤ 2.0e-3` 且 `max_abs_imag ≤ 1.0e-2` | `rel_max_imag ≤ 1.0e-3` 且 `max_abs_imag ≤ 1.0e-2` | `rel_max_imag ≤ 1.0e-3` 且 `max_abs_imag ≤ 1.0e-2` |
| 在线执行延迟（每例 4 样本中位） | 每层 `≤ 9.0 s` | 每层 `≤ 1.0 s` | 每例 `≤ 1.35 s` |
| 峰值活分配显存 | 每层 `≤ 56.0 GiB` | 每层 `≤ 54.0 GiB` | 每例 `≤ 64.0 GiB` |
| 组合单层在线估计 | 整层组合 `L0 CoreAttn + 4 × L0 O+Res+LN1 + 6 × L0 FFN512 ≤ 18.0 s`（相对 R26a `24.203 s` 加速 `≥ 1.30×`） | — | — |

4. **横向对比、回传、Mac 独立复核与登记**：
   - `a800-summary.json` 输出三臂逐例实测、重绑定加速、组合单层估计（`r26b`）、与 R26a（`24.203 s`, 47 Boot）、`origin/benchmark:bench/dsl/bert/`（v6 `6.304 s` / packed `5.391 s`，HE 精度未过）及 Cerium（`6.059 s`）的对照表，以及独立字段 `original_tolerance_passed_count`（`x/28`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`slurm_jobs_cancelled = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 原始证据回传至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r26b/`（排除 `*.bundle/data.bin`），在 Mac 本地直接执行 `r26b_bert_base_t128_eval.py verify_a800 --output ...`（零仓库外补丁），写出 `a800-verification.log`，并将结果追加至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`。

---

## 5. 定向单元测试与现役回归

### 5.1 本轮新增测试：`test_r26b_bert_base_t128.py`（T1–T5）

1. **T1（`_skew_tokens` 与融合 BSGS 斜排注意力通用数学等价与回退）**：
   - 验证 `_skew_tokens` 对 `dh in (8, 16)` 精确满足 `out[t, h, j] == in[(t + j) % L, h, j]`（误差 `≤ 1e-12`）；
   - 在 `(n=512, L=16, H=8, dh=8, stride=32)`（`ratio=2, halves=2`）与 `(n=512, L=16, H=4, dh=16, stride=32)`（`ratio=1, halves=1`）上分别测试 `keep in ('all', 'causal')`，验证 `QK^T -> softmax -> AV` 在 `MockBackend` 上与精确参考误差 `≤ 1e-12`，并验证 `scale=0.0` 返回全零；
   - 在 `L % dh != 0` 形状（`n=256, L=8, H=4, dh=16, stride=32`）上验证自动回退 `_multi_matmul_chunked_diag` 且误差 `≤ 1e-12`。
2. **T2（相对 R26a 对角路径的算子压缩验证）**：
   - 在 `BERT-base` 满环几何（`slots=32768, L=128, H=12, dh=64, stride=256`）上用 `CountBackend` 对比 `_multi_matmul_chunked` 与 `_multi_matmul_chunked_diag` 的完整 `QK^T + AV`，验证 `mul_cc` 严格相等（`768 == 768`）、`rot` 降幅 `≥ 3.5×`、`add` 降幅 `≥ 1.8×`。
3. **T3（独立 P2 导包、`direct` 旋转策略与跨分片零重编模板复用）**：
   - 在轻量密排注意力程序（`slots=32768, L=128, D=512, H=8, dh=64`）与轻量双分片 FFN 程序（`slots=32768, L=128, D=256, FFN=128`）上走完 `repack_program`、`trace_model.py --rotation-policy direct --s2c-lazy-rescale --s2c-alap-levels`、`build_rebind_package` 与 `rebind_compiled_template(..., audit=True, rotation_policy='direct', ...)`，验证零导入报错、`structure_signature` 与 `earth_boots` 一致、以及独立理想回放误差 `≤ 1e-12`。
4. **T4（`stage_verdict` 与 `_compare_verdict` 浮点容差 / 离散失配拒收）**：
   - 验证合成三臂证据下 `R26B_A800_COMPLETE`、`R26B_A800_COMPLETE_PARTIAL`、目标实例 `hecate_opt_invocations != 0` 与重复 `bundle_id` 拒收、组合单层公式 `CoreAttn + 4×O+Res+LN1 + 6×FFN512`（及 `> 18.0 s` 时降级 `PARTIAL`），以及 `original_tolerance_passed_count` 与 `formal_security == 'NOT_MET'`；
   - 验证 `_compare_verdict` 接受汇总浮点 `1e-15` 扰动，同时拒绝 `1e-9` 浮点偏差及任意离散字段（`status`、`gates`、`samples`、`native_boots`、`formal_security`）差异。
5. **T5（惰性导入、动态 GPU 解析与 CLI 边界）**：
   - 干净子进程导入 `r26b_bert_base_t128_eval` 不触发 `torch`、`transformers`、`pt_agent.export.gpu` 与 `pt_agent.transformer_tensor`；
   - 验证 `_resolve_visible_gpu` 优先 `CUDA_VISIBLE_DEVICES` 再回退 `SLURM_STEP_GPUS` / `SLURM_JOB_GPUS`，并拒绝空值与多卡逗号串；
   - 验证 `mac`、`a800`、`verify_a800` 缺必填参数时退出码为 `2`。

### 5.2 必跑测试命令

使用持久 Python 3.12 环境单线程执行本轮 T1–T5 及全部 **26** 组现役既有回归（R15b–R26a）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  discover -s pt_agent/tests -p 'test_r26b_*.py' -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=".:pt_agent/tests" /Users/lhohy/.venvs/pt_agent/bin/python -m unittest \
  pt_agent/tests/test_r15b_native_gpu_scale.py \
  pt_agent/tests/test_r16a_bert_a800_pilot.py \
  pt_agent/tests/test_r17a_modular_pipeline.py \
  pt_agent/tests/test_r18a_accuracy_mask_naf.py \
  pt_agent/tests/test_r19a_s2c_gpu_v4.py \
  pt_agent/tests/test_r19b_multi_token.py \
  pt_agent/tests/test_r19c_s2c_opt.py \
  pt_agent/tests/test_r19d_s2c_ladder_and_relmax.py \
  pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py \
  pt_agent/tests/test_r19f_xavg_int_atten.py \
  pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
  pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
  pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py \
  pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py \
  pt_agent/tests/test_r20e_bert_packed_attn_and_softmax.py \
  pt_agent/tests/test_r21a_offline_gen_and_template_compile.py \
  pt_agent/tests/test_r22a_bert_full_e2e.py \
  pt_agent/tests/test_r22b_qwen2_full_e2e.py \
  pt_agent/tests/test_r22c_softmax_head_fusion.py \
  pt_agent/tests/test_r22d_sparse_encode_guard.py \
  pt_agent/tests/test_r23a_qwen2_0p5b_layer0_attn.py \
  pt_agent/tests/test_r23b_qwen2_0p5b_layer0_mlp.py \
  pt_agent/tests/test_r24a_qwen2_0p5b_deep_cross_layer.py \
  pt_agent/tests/test_r25a_incremental_cost_and_fast_gen.py \
  pt_agent/tests/test_r25b_fast_gen_closeout.py \
  pt_agent/tests/test_r26a_bert_base_t128.py -v
```

要求：T1–T5 全部通过；26 组现役回归零失败、零报错、零意外跳过（仅缺历史扫描文件的 R19d T4 与 R19e T6 按 `@require` 预期跳过）；`git diff --check` 通过。

---

## 6. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R26b 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R26B_A800_COMPLETE`、`R26B_A800_COMPLETE_PARTIAL`、`R26B_MAC_PASS` 或阻塞状态），给出 R26a → R26b 算子与旋转压缩对比表、三臂 A800 实测与重绑定表，以及与 R26a、`origin/benchmark:bench/dsl/bert/` 和 Cerium 的单层在线延迟横向对比表；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）与未完成项；
4. 独立报告原逐槽 CKKS 容差通过数（`x/28`）与 `formal_security = "NOT_MET"`。

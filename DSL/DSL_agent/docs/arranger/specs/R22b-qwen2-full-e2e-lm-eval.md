# R22b：纯 Agent 全模型端到端 Qwen2 因果语言模型（151,936 词表）A800 密文评测

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 主开发目录 `/Users/lhohy/Projects/Poseidon`）  
阶段位置：R22a 已完成全模型端到端 BERT-tiny（SST-2）A800 闭环（`R22A_A800_COMPLETE`，29 Boot，3.496 s，31/32 准确率，32/32 与精确明文一致）。本轮进入横向泛化第二站：**完整两层端到端 Qwen2 因果语言模型（`A1-qwen2`，`L=32, D=32, H=4, kv_heads=2, FFN=64, vocab=151,936`）**，在一份真实 HuggingFace `Qwen2ForCausalLM` 程序中同时验证 **RMSNorm、RoPE `shuffle`、因果 GQA 注意力、因果 Softmax、SwiGLU（`silu` 门控）、密文动态末令牌 `select` 与 151,936 词表 LM Head（10 条输出密文）** 的未改动 A800 真密文编译与端到端下一词预测。

---

## 1. 背景与目标

历史全模型 `qwen2`（`E5d-agent-sessions-20261106/qwen/session/program.ptdsl`，`layout="token"`，32 条独立令牌密文）仅 `CountBackend` 就包含 **38,752 次密密乘、109,762 次密明乘与 92,303 次旋转**，无法直接上 GPU 编译与评测。同时，`MultiTokenLayout` 尚缺两项因果解码语言模型必备算子与两项通用适配：

1. **多令牌 RoPE `shuffle` 与密文动态 `select`（`kernels/transformer.py`）**：
   - 在 `shuffle(...)` 新增 `MultiTokenLayout` 分支：按特征位移 `shift = index[j] - j` 合并掩码，全序列所有令牌与多头仅需 2 次旋转（`+dh/2` 与 `-dh/2`）即可完成 RoPE 旋转位置编码。
   - 在 `select(...)` 新增 `MultiTokenLayout` 分支：使用 2D BSGS 将密文独热掩码分散到各令牌槽首，通过 `_lanes(..., width, -1)` 广播到 `D` 维特征并做密密乘，再按步长倍增折叠全部令牌并用 `plain(b, D)` 清零填充槽，输出 `TokenLayout(n, 1, D)`，无缝衔接既有 `tall_linear` 151,936 词表 LM Head。支持单组与多组令牌（`token_groups >= 1`）。
2. **`multi_token` 步幅自动适配与导出透传（`dsl/ops_spec.py`、`lower.py`、`export/transformer_codegen.py`、`export/templates/_package/ops.py`、`export/gpu.py`）**：
   - 当注意力 `H * head_stride > default_stride`（例如 `A1-qwen2` 的 `L=32, D=32, H=4` 默认步幅 64，需要步幅 128）时，`_with_multi_token_packs` 自动为 `multi_token` 选择最小满足 `MultiScoreLayout` 约束的 2 次幂 `gap`；若默认步幅已满足（如 BERT-tiny 的 256 与 Qwen2-0.5B 的 2048），则保持 `gap=1` 原样不变。
   - 在 `ops_spec.py` 允许 `multi_token` 使用 2 次幂 `gap`，在 `lower.py`、`export/transformer_codegen.py` 与 `export/templates/_package/ops.py` 透传 `stride = gap if gap > 1 else None`。
3. **高动态范围 RMSNorm Boot 敏感度数值稳定化（`plan.py`）**：
   - Qwen2 深层 `rmsnorm` 方差峰值达 `~225,000`，`collect_boot_sensitivities` 原三次扰动步长 `eps * (x ** 3)` 会把 `rsqrt` 推离定义域并产生非有限值。
   - 本轮引入零回归的尺度归一化三次差分：当 `peak <= max(1.0, (1.0 / eps) ** 0.5)`（覆盖全部 ResNet-20、BERT Layer 0、全模型 BERT 及所有既有测试）时，保留逐位完全一致的原公式 `x + eps * (x ** 3)`；当 `peak > max(1.0, (1.0 / eps) ** 0.5)` 时，沿单位归一化方向 `u = x / peak` 施加步长 `eps * peak` 并在范数比上乘回 `peak * peak`，保持线性方向导数精确相等且零溢出。
4. **纯校准 Qwen2 非线性域拟合与全模型 A800 密文下一词评测**：
   - 仅使用授权 `calibration.npz`（83 条提示样本）拟合全部 5 处 `rmsnorm::rsqrt`、2 处 `act(silu)` 与 2 处因果 `softmax`（模型无关步数公式 `steps = max(2, ceil(log2(max(1.25 * span / 5.5, 1.0))))`，本模型得 `steps = 7`），总计 **25 处非线性观测点**，零触碰留出集、确认集与报告集。
   - 用全部 83 条授权校准样本在锁定档案 `s2c-first-degree59-da2-q50p25` 下重打包，将全模型压至 **45 次 Boot、597 次密密乘（较历史 token 布局削减 64.9 倍）、1,738 次编码载荷**。
   - 在既有健康 A800 作业（`5475094 / gpu2`）上使用发布编译路径与共享初始化批运行，评测两档旋转密钥策略：
     - **Arm 1（`qwen2-full-q50-hybrid8`）**：`--rotation-policy hybrid --rotation-min-uses 8`（45 Boot、**34 把旋转密钥**、3,239 次旋转），执行全部 **20 条留出提示（`val20`，`heldout[0:20]`，900 次原生 GPU Boot）**，覆盖上下文长度 1–32 令牌，输出真密文端到端 **151,936 词表下一词 Top-1 与 Top-5 一致率**、全词表 logit 相对 L2 与稳态延迟。
     - **Arm 2（`qwen2-full-q50-hybrid4`）**：`--rotation-policy hybrid --rotation-min-uses 4`（45 Boot、**109 把旋转密钥**、2,701 次旋转），执行 4 条按输入长度分层的留出代表提示（`val_12` 1 令牌、`val_01` 12 令牌、`val_10` 22 令牌、`val_11` 32 令牌，180 次原生 GPU Boot），量化旋转密钥、显存与在线延迟的工程权衡。

---

## 2. 硬性边界与禁止项

1. **允许改动的文件（严格白名单）**：
   - 修改生产代码（仅 7 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`
     - `DSL/DSL_agent/scripts/pt_agent/dsl/ops_spec.py`
     - `DSL/DSL_agent/scripts/pt_agent/lower.py`
     - `DSL/DSL_agent/scripts/pt_agent/export/transformer_codegen.py`
     - `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`
     - `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
     - `DSL/DSL_agent/scripts/pt_agent/plan.py`
   - 新增实验与测试文件（仅 2 个文件）：
     - `DSL/DSL_agent/scripts/pt_agent/experiments/r22b_qwen2_full_e2e_eval.py`
     - `DSL/DSL_agent/scripts/pt_agent/tests/test_r22b_qwen2_full_e2e.py`
   - 更新文档（仅 1 个文件）：
     - `DSL/DSL_agent/docs/pt_agent/STATUS.md`
2. **严禁改动**：`third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`compiler_profiles/`、既有测试文件、既往轮次实验脚本、`export/package.py`、`export/transformer_package.py`、`transformer_lower.py`。
3. **零基础设施操作**：严禁重编二进制、新建或取消 Slurm 作业、调用 DeepSeek API、安装软件包、下载新权重或数据集、改动网络/SSH 配置、执行 `git commit / push / PR`。
4. **数据划分隔离**：
   - 校准拟合与 `repack_program` 仅允许读取 `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-qwen-prepare-v2-20261028T135355-6529/model/samples/calibration.npz`（83 条）。
   - 留出评测仅允许读取同目录下 `samples/heldout.npz`（20 条），且严禁将任何留出集统计反馈回域拟合、多项式系数或 Boot 衰减参数。
   - 严禁读取或生成确认集（`split.confirm`）与报告集（`split.report`），确认集与报告集读取计数必须为 0。
5. **独立口径保留**：数学容差 `1e-12 + 1e-12*|ref|`、旧逐槽 CKKS 容差 `1e-5 + 1e-4*|ref|`、`formal_security = "NOT_MET"` 均保持原样，独立报告，绝不放宽。
6. **Mac 资源守卫**：Mac 单进程峰值内存严禁超过 **4.0 GiB**；单并发执行。

---

## 3. 锁定资产与既有环境

| 项目 | 锁定路径或标识 |
| --- | --- |
| 外部结果根目录 | `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`（本轮输出置于 `r22b/`，登记追加到同目录 `registry.jsonl`） |
| 全模型 Qwen2 源程序 | `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/E5d-agent-sessions-20261106/qwen/session/program.ptdsl`（61 行，58 条算子） |
| 全模型 Qwen2 模型目录 | `/private/tmp/poseidon-r14m2a-resume.7osCT9Ix/restore/pt_agent_results/A1-qwen-prepare-v2-20261028T135355-6529/model` |
| 全模型 Qwen2 权重 | 上述目录下 `graph/weights.npz`（全部 97 个 float64 张量） |
| 授权 Qwen2 元数据与划分 | 上述目录下 `model_info.json`（`seed=20261024`，`calibration` 83 条、`heldout` 20 条、四份划分两两不相交） |
| 授权校准与留出样本 | 上述目录下 `samples/calibration.npz`（83 条）与 `samples/heldout.npz`（20 条），含 `inputs_embeds`、`attention_mask`、`sel` |
| 既有 A800 作业与设备 | Slurm 作业 `5475094`，节点 `gpu2`，UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e` |
| 锁定 S2C 档案与模式 | `s2c-first-degree59-da2-q50p25`（`scale_mode="s2c_q50p25"`） |
| 锁定 A800 二进制 | `hecate-opt`：`/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 下的既有二进制；执行器：`$HOME/poseidon-a800-5473110/r19c-s2c-opt/downward/poseidon_s2c_plan_runner` |

若执行前探查发现既有作业 `5475094` 不可用或设备 UUID 不一致，立刻停止，写入 `STATUS.md` 阻塞栏并结束，严禁新建作业。

---

## 4. 生产代码改动规格

### 4.1 `DSL/DSL_agent/scripts/pt_agent/kernels/transformer.py`

在 `shuffle(...)` 与 `select(...)` 各自顶部新增 `MultiTokenLayout` 分支，保留既有 `TokenLayout` 分支完全不变（`export/transformer_package.py` 会通过 `inspect.getsource(tr)` 自动同步到独立导出包）：

```python
@scope
def shuffle(b, xs, layout, index, sign):
    if isinstance(layout, MultiTokenLayout):
        if len(index) != layout.D or (sign is not None and len(sign) != layout.D):
            raise KernelError('shuffle requires a token-width static index map')
        if layout.feature_chunks != 1:
            raise KernelError('multi-token shuffle requires a single feature chunk')
        signs = np.ones(layout.D, dtype=np.float64) if sign is None else np.asarray(sign, dtype=np.float64)
        grouped = {}
        for j, src in enumerate(index):
            s = int(src)
            if not 0 <= s < layout.D:
                raise KernelError('shuffle index out of range')
            grouped.setdefault(s - j, []).append((j, float(signs[j])))
        result = []
        for group, value in enumerate(xs):
            starts = np.arange(layout.tokens_in_group(group))[:, None] * layout.stride
            terms = []
            for shift, entries in grouped.items():
                vec = np.zeros(b.slots)
                js = np.array([j for j, _ in entries], dtype=np.int64)
                ss = np.array([c for _, c in entries], dtype=np.float64)
                vec[starts + js] = ss
                rotated = value if shift == 0 else value.rotate(shift)
                terms.append(rotated * b.const(vec))
            result.append(accumulate(terms))
        return result, layout
    ...
```

```python
@scope
def select(b, xs, layout, mask, mask_layout):
    if isinstance(layout, MultiTokenLayout):
        if not isinstance(mask_layout, FlatLayout) or mask_layout.size != layout.L or len(mask) != 1:
            raise KernelError('multi-token select requires a single flat one-hot mask')
        if layout.feature_chunks != 1 or layout.D > layout.n // 2:
            raise KernelError('multi-token select requires a single feature chunk fitting one flat block')
        width = 1 << (layout.D - 1).bit_length()
        step_dir = 1 - layout.stride
        terms = []
        for group, value in enumerate(xs):
            n_t = layout.tokens_in_group(group)
            t0 = group * layout.tokens_per_ct
            m = mask[0] if t0 == 0 else mask[0].rotate(t0)
            n1 = max(1, math.isqrt(n_t))
            n2 = (n_t + n1 - 1) // n1
            babies = [m if j == 0 else m.rotate(j * step_dir) for j in range(n1)]
            outer = []
            for k in range(n2):
                start = k * n1
                inner = accumulate(
                    babies[j] * plain(b, 1, j * layout.stride + start)
                    for j in range(min(n1, n_t - start))
                )
                outer.append(inner.rotate(start * step_dir) if start else inner)
            scattered = accumulate(outer)
            broadcasted = _lanes(b, scattered, width, -1)
            selected = value * broadcasted
            step = layout.stride
            while step < n_t * layout.stride:
                selected = selected + selected.rotate(step)
                step *= 2
            terms.append(selected)
        combined = accumulate(terms) * plain(b, layout.D)
        return [combined], TokenLayout(layout.n, 1, layout.D)
    ...
```

### 4.2 `DSL/DSL_agent/scripts/pt_agent/dsl/ops_spec.py`

在 `_layout(a)` 中放行 `multi_token` 使用 2 次幂 `gap`：

```python
    if a["layout"] not in ("mux", "multi_token") and a["gap"] != 1:
        return "gap must be 1 outside mux and multi_token layouts"
```

### 4.3 `DSL/DSL_agent/scripts/pt_agent/lower.py`

在 `_pack_layout(op, shape, slots)` 的 `multi_token` 分支透传 `gap`：

```python
    if op.attrs['layout'] == 'multi_token' and len(shape) == 3 and shape[0] == 1:
        gap = op.attrs['gap']
        return multi_token_layout(slots, *shape[1:], stride=gap if gap > 1 else None)
```

### 4.4 `DSL/DSL_agent/scripts/pt_agent/export/transformer_codegen.py`

第 18 行改为输出算子属性中的真实 `gap`：

```python
        if op.kind=='pack':
            expr=f'ops.pack(b,{op.inputs[0]},layout={op.attrs["layout"]!r},gap={op.attrs["gap"]!r})'
```

### 4.5 `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`

第 37 行改为透传 `stride`：

```python
    elif layout == 'multi_token' and len(shape) == 3 and shape[0] == 1:
        out = multi_token_layout(b.slots, *shape[1:], stride=gap if gap > 1 else None)
```

### 4.6 `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`

更新 `_with_multi_token_packs(program)`，仅当程序中的注意力头宽约束超过 `multi_token` 默认步幅时自动提升 `gap` 到最小安全 2 次幂；默认步幅已满足时保持 `gap=1`：

```python
def _with_multi_token_packs(program):
    shapes = {param.name: param.shape for param in program.params}
    slots = program.header.slots
    heads_list = [op.attrs['heads'] for op in program.ops if op.kind == 'matmul' and op.attrs.get('transpose_b')]
    max_heads = max(heads_list) if heads_list else 0
    ops = []
    for op in program.ops:
        if op.kind == 'pack' and op.attrs['layout'] == 'token':
            _, L, D = shapes[op.inputs[0]]
            default_stride = min(slots, 2 << (D - 1).bit_length())
            stride = default_stride
            if max_heads:
                while stride < slots:
                    tokens_per_ct = min(L, slots // stride)
                    token_groups = (L + tokens_per_ct - 1) // tokens_per_ct
                    key_width = L if token_groups == 1 else token_groups * tokens_per_ct
                    head_stride = 1 << (key_width - 1).bit_length()
                    if max_heads * head_stride <= stride:
                        break
                    stride *= 2
            gap = stride if stride > default_stride else 1
            ops.append(replace(op, attrs=dict(op.attrs, layout='multi_token', gap=gap)))
        else:
            ops.append(op)
    return replace(program, ops=tuple(ops))
```

### 4.7 `DSL/DSL_agent/scripts/pt_agent/plan.py`

在 `collect_boot_sensitivities(...)` 中对高幅值 Boot 站点启用尺度归一化三次有限差分，对常规幅值保持逐位完全一致：

1. 在循环前计算 `limit = max(1.0, (1.0 / eps) ** 0.5)`。
2. 对每个 Boot 站点 `x = base_live[boot]`：
   ```python
   peak = float(np.max(np.abs(x)))
   if peak > limit:
       u = x / peak
       cubic_perturbed = x + (eps * peak) * (u * u * u)
       cubic_scale = peak * peak
   else:
       cubic_perturbed = x + eps * (x ** 3)
       cubic_scale = 1.0
   dirty_live = {boot: np.stack((x + eps * unit, cubic_perturbed))}
   ```
3. `relative_delta(row, scale=1.0)` 计算 `float(scale * np.linalg.norm(perturbed - baseline) / (eps * norm))`，分别得到 `jr = relative_delta(0)` 与 `jc = relative_delta(1, cubic_scale)`。

---

## 5. 实验脚本规格：`r22b_qwen2_full_e2e_eval.py`

在 `DSL/DSL_agent/scripts/pt_agent/experiments/r22b_qwen2_full_e2e_eval.py` 实现 `mac` 与 `a800` 两个子命令，以及独立的 Mac 复核入口 `verify_a800(output)`。

### 5.1 锁定常量与命名

- `ARM_HYBRID8 = "qwen2-full-q50-hybrid8"`（`--rotation-policy hybrid --rotation-min-uses 8`）
- `ARM_HYBRID4 = "qwen2-full-q50-hybrid4"`（`--rotation-policy hybrid --rotation-min-uses 4`）
- `ARMS = (ARM_HYBRID8, ARM_HYBRID4)`
- `SLOTS = 32768`、`VOCAB_SIZE = 151936`、`OUTPUT_CTS = 10`（`output_0..output_8` 各有效槽 `0..16383`，`output_9` 有效槽 `0..4479`，其余共 `175,744` 个槽为填充槽）
- `VAL20_COUNT = 20`、`VAL_TAGS = tuple(f"val_{i:02d}" for i in range(20))`（对应 `heldout.npz` 位置 `0..19`）
- `REP4_POSITIONS = (12, 1, 10, 11)`、`REP4_TAGS = ("val_12", "val_01", "val_10", "val_11")`（按输入令牌长度分层选取的 4 条纯留出提示：1、12、22、32 令牌，零偷看输出与 Boot 峰值）
- 预期发射图结构（Mac 放行强校验，83 条授权校准样本、45 Boot 方案）：
  - `qwen2-full-q50-hybrid8`：`(boots=45, mulcc=597, rescalec=1109, rotatec=3239, rot_keys=34, sumM=10005)`
  - `qwen2-full-q50-hybrid4`：`(boots=45, mulcc=597, rescalec=1109, rotatec=2701, rot_keys=109, sumM=10005)`

### 5.2 纯校准 Qwen2 非线性域拟合函数：`calibrate_qwen_program`

导出可单测函数：

```python
def calibrate_qwen_program(
    program,
    weights,
    calibration_inputs,
    *,
    chunk_size: int = 32,
    rsqrt_margin: float = 1.5,
    act_margin: float = 0.25,
    score_margin: float = 0.25,
    inv_scale_margin: float = 1.5,
    step_domain: tuple[float, float] = (0.012, 1.5),
    final_domain: tuple[float, float] = (0.012, 1.5),
) -> tuple[Program, dict, dict]:
```

实现要求：
1. 校验所有正参数、区间与有限校准输入数组（与 R22a 一致）。
2. 分块观测（`act_mode="exact"`）：
   - 第 1 遍：观测全部 `layernorm`/`rmsnorm::rsqrt` 与 `act` 范围。
   - 第 2 遍：将全部 `softmax` 置为 `shift=0.0, steps=0, inv_scale=1.0`，观测各 `softmax::exp` 原始分数范围 `(lo, hi)`，并按模型无关公式计算各 `softmax` 步数 `steps = max(2, math.ceil(math.log2(max(1.25 * (hi - lo) / 5.5, 1.0))))`。
   - 第 3 遍：将全部 `softmax` 置为 `shift=hi, steps=steps, inv_scale=1.0`，观测各 `softmax::inv` 行和范围 `(row_min, row_max)`。
3. 按统一紧凑策略更新程序算子属性：
   - `layernorm` / `rmsnorm`：`domain = (lo / rsqrt_margin, hi * rsqrt_margin)`、`ratio = domain[1] / domain[0]`：
     - `ratio <= 50.0`：`remez`、`rsqrt_deg=15`、`rsqrt_fit="relative"`；
     - `50.0 < ratio <= 600.0`：`newton`、`rsqrt_deg0=31`、`rsqrt_iters=1`、`rsqrt_fit="relative"`；
     - `ratio > 600.0`：`newton`、`rsqrt_deg0=31`、`rsqrt_iters=2`、`rsqrt_fit="relative"`（其余互斥属性置 `None`）。
   - `act`：`span = hi - lo`、`domain = (lo - act_margin * span, hi + act_margin * span)`、`method="cheb"`、`deg=63`（其余互斥属性置 `None`）。
   - `softmax`：`scale = 2.0 ** (-steps)`、`span = hi - lo`、`exp_domain = ((lo - score_margin * span - hi) * scale, (hi + score_margin * span - hi) * scale)`、`inv_scale = row_max * inv_scale_margin`、`inv_domain = (row_min / inv_scale_margin / inv_scale, 1.0)`、`shift = hi`、`steps = steps`、`exp_method="cheb"`、`exp_deg=11`、`inv_method="remez"`、`inv_deg=31`、`inv_fit="relative"`、`step_inv_method="remez"`、`step_inv_domain=tuple(step_domain)`、`step_inv_deg=15`、`step_inv_fit="relative"`、`final_inv_method="newton"`、`final_inv_domain=tuple(final_domain)`、`final_inv_deg0=31`、`final_inv_iters=1`、`final_inv_fit="relative"`、`inv_budget=None`（其余互斥属性置 `None`）。
4. 调用 `dsl.typecheck.check(calibrated, {k: v.shape for k, v in weights.items()})` 校验类型安全后，调用 `frozen_table(calibrated)` 生成冻结系数表，返回 `(calibrated, table, diagnostics)`。

### 5.3 Mac 阶段（`mac` 子命令与 `R22B_MAC_PASS` 门控）

与 R22a 相同，各重型子阶段使用短生命周期工作子进程隔离并记录单进程 `peak_rss_bytes`（全部必须 `≤ 4.0 GiB`）：

1. **划分与数据强检**：读取 `model_info.json`，校验 `split.seed == 20261024`、`len(calibration) == 83`、`len(heldout) == 20`、四个划分两两不相交；校验 `calibration.npz`（83 条）与 `heldout.npz`（20 条）形状与有限性，校验全部样本 `attention_mask` 非全零、`sel` 为有效独热向量且与末有效令牌一致；校验确认集与报告集读取计数均为 0。
2. **纯校准拟合**：仅用 `calibration.npz`（83 条）调用 `calibrate_qwen_program`，写出 `calibrated.ptdsl`、`frozen-approximations.json` 与 `calibration-diagnostics.json`，校验预期非线性点总数为 **25**（5 处 `rmsnorm::rsqrt` + 2 处 `act(silu)` + 2×9 处 `softmax`：`exp`、`inv`、`step_inv[0..5]`、`final_inv`）。
3. **离线留出明文质量与定义域核验（冻结后只读评测，绝不回传）**：
   - 在 `heldout.npz` 全部 20 条提示上运行精确 Qwen2 与拟合后近似 Qwen2，记录每条提示的令牌长度、`sel_pos`、精确与近似 Top-1 词元 ID、Top-5 重合度、Top-1 与 Top-2 间隔、151,936 词表 logit 相对 L2，以及全部 25 处非线性点的观测范围与越界次数。
   - 写出 `val20_manifest.json`（每条样本的 `position`、`split_index`、`tokens`、`sel_pos`、`exact_top1`、`approx_top1`、`exact_margin`、`approx_margin`、`logit_relative_l2`、`top5_overlap`）、`exact_logits.npy`（形状 `(20, 151936)` float64）与 `plaintext-quality.json`。
   - **放行条件**：全部 25 处非线性点越界总数为 `0`；精确与近似下一词 Top-1 一致 `20/20`；151,936 词表 logit 相对 L2 中位数 `≤ 2.5e-3` 且最大值 `≤ 5.0e-3`。
4. **全模型重打包（`repack_program`）**：
   - 仅用全部 83 条授权校准样本调用 `repack_program`：`scale_mode="s2c_q50p25"`、`token_layout="multi_token"`、`boot_atten_mode="xavg_sens"`、`boot_range_cap=0.36`、`atten_noise_weight=0.05`、`latency_model="profile"`。
   - 校验计划 Boot 数 `== 45`、`sumM == 10005`、`pack(inputs_embeds, layout="multi_token", gap=128)` 与工作进程峰值 RSS `≤ 4.0 GiB`。
5. **两档发射与理想回放验证**：
   - Arm 1（`qwen2-full-q50-hybrid8`）：`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy hybrid --rotation-min-uses 8`。
   - Arm 2（`qwen2-full-q50-hybrid4`）：`--s2c-lazy-rescale --s2c-alap-levels --rotation-policy hybrid --rotation-min-uses 4`。
   - 校验两档算子计数与旋转密钥数完全命中第 5.1 节预期；记录 `emit_wall_s`、`.mlir.gz` 大小、`encodes` 与 ALAP 前后平均旋转层位。
   - 为 Arm 1 生成 **20 份 `val20` 夹具**（`heldout[0:20]`）；为 Arm 2 生成 **4 份长度分层代表夹具**（`val_12`、`val_01`、`val_10`、`val_11`）。
   - 全部 24 份夹具逐份执行独立理想回放（`_replay_trace`），强校验：
     - 每份接口为 3 个输入密文（`input_0..input_2`）与 **10 个输出密文（`output_0..output_9`）**，175,744 个填充槽参考值严格为 `0.0`；
     - 全部 `10 × 32,768 = 327,680` 槽的理想回放绝对误差满足 `1e-12 + 1e-12*|ref|`；
     - 每个样本全部 45 处 Boot 输入峰值满足 `max_boot_peak <= 0.55` 且 `sites_over_0p90 == 0`、`sites_over_1p00 == 0`。
6. 输出 `r22b/mac-summary.json`（`status: "R22B_MAC_PASS"`）及打包到 `r22b/stage/` 的 A800 上传材料（package、两档 trace、20 份 Arm 1 夹具、4 份 Arm 2 夹具、`val20_manifest.json`、`exact_logits.npy`、`selection.json`）。只有 `status == "R22B_MAC_PASS"` 才允许进入 A800 阶段。

### 5.4 A800 阶段（`a800` 子命令与验收指标）

1. **环境强检**：在既有作业 `5475094 / gpu2` 校验 GPU UUID、锁定 `hecate-opt` 与 `poseidon_s2c_plan_runner` 可执行权限、`selection.json` 状态为 `R22B_MAC_PASS`。
2. **发布编译与 RuntimePlan 审计（两档各 1 次 `hecate-opt`）**：
   - 使用 R21a 发布编译参数（`compile_profile="release"`、`elide_large_attrs=True`、`omit_debuginfo=True`）编译 Arm 1 与 Arm 2。
   - 两档均执行 `audit_compile_runtime_plan_only`，强校验 `audit["boot_count"] == 45`、`len(audit["boots"]) == 45`、`plan["format_version"] in (2, 3)`、不含 `waterline`、存在 `release` 内存复用步、外部输入数为 `3`、最终输出数为 `10`。
3. **共享初始化真密文执行**：
   - **Arm 1（`qwen2-full-q50-hybrid8`）**：单次 `poseidon_s2c_plan_runner` 共享初始化批运行全部 **20 份 `val20` 夹具**（900 次原生 GPU Boot）。
   - **Arm 2（`qwen2-full-q50-hybrid4`）**：单次 `poseidon_s2c_plan_runner` 共享初始化批运行 **4 份长度分层夹具**（180 次原生 GPU Boot）。
   - 全部 24 次密文解码逐份强检：
     - `host_boot_instructions == 0`、`secret_key_assisted_refresh is False`、`native_boot_instructions == 45`、`real_ternary_secret == "PASS"`、实测 Q/P 模数与锁定档案一致、旋转密钥基长度与该档预期一致；
     - 45 处 Boot 指令 `(ordinal, output_id)` 与 `runtime-plan-only-audit.json` 逐站完全一致；
     - 从 10 条输出密文解包完整 151,936 词表实部 logits 与 175,744 个填充槽，独立记录：
       - `pred_cipher`、`pred_approx`、`pred_exact`、`top5_overlap_vs_exact`、`top5_overlap_vs_approx`；
       - `logit_rel_l2_vs_approx`、`logit_rel_l2_vs_exact`、`full_slot_rel_l2_vs_approx`；
       - `padding_max_real`、`padding_max_imag`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`original_tolerance_passed`（严格按 `1e-5 + 1e-4*|ref|` 对全部 327,680 槽判定）；
       - `online_execution_ms`、`key_generation_ms`、`shared_init_ms`、`shared_setup_ms`、`allocated_peak_bytes`、`operators`。
4. **阶段验收标准（全部通过判 `R22B_A800_COMPLETE`，若全部 24 次密文解码与 1,080 次原生 Boot 审计通过但存在阶段指标未达标则判 `R22B_A800_COMPLETE_PARTIAL`）**：

| 维度 | Arm 1（`qwen2-full-q50-hybrid8`，`val20`） | Arm 2（`qwen2-full-q50-hybrid4`，4 长度分层样本） |
| --- | --- | --- |
| 原生 Boot / 宿主 Boot | `45 / 0`（900 次逐站核验） | `45 / 0`（180 次逐站核验） |
| 旋转密钥数 | `34`（严格少于 Arm 2，密钥生成与峰值活分配均低于 Arm 2） | `109` |
| 151,936 词表密文与精确 Top-1 一致 | `≥ 19/20` | `4/4` |
| 151,936 词表密文与近似 Top-1 一致 | `≥ 19/20` | `4/4` |
| 密文与精确 Top-5 词元重合中位数 | `≥ 4/5` | `≥ 4/5` |
| 151,936 词表 Logit 相对近似 L2（中位 / 最大） | `≤ 5.0e-3` / `≤ 2.0e-2` | 中位 `≤ 5.0e-3` |
| 151,936 词表 Logit 相对精确 L2 中位 | `≤ 6.0e-3` | 中位 `≤ 6.0e-3` |
| 全槽（327,680 槽）相对近似 L2（中位 / 最大） | `≤ 5.0e-3` / `≤ 2.0e-2` | 中位 `≤ 5.0e-3` |
| 175,744 个填充槽最大实部与虚部误差 | 均 `≤ 1.0e-4` | 均 `≤ 1.0e-4` |
| 全槽最大虚部误差 | `≤ 5.0e-4` | `≤ 5.0e-4` |
| 在线执行延迟 | 稳态 19 样本中位 `≤ 9.50 s`，P95 `≤ 9.80 s` | 4 样本中位 `≤ 8.80 s` 且严格快于 Arm 1 稳态中位 |
| 峰值活分配显存 | `≤ 36.0 GiB` 且严格低于 Arm 2 | `≤ 42.0 GiB` |

5. **历史对照与独立报告**：
   - 在 `a800-summary.json` 中纳入对照表：历史 `qwen2` `token` 布局（38,752 密密乘 / 92,303 旋转） vs R22b `hybrid(8)`（45 Boot, 597 密密乘, 34 密钥, `val20`） vs R22b `hybrid(4)`（45 Boot, 597 密密乘, 109 密钥, 4 长度分层样本）。
   - 独立字段汇总：`original_tolerance_passed_count`（`x/24`）、`formal_security = "NOT_MET"`、`binary_rebuilds = 0`、`slurm_jobs_created = 0`、`confirm_sample_reads = 0`、`report_sample_reads = 0`。
   - 将 A800 证据完整回传到 Mac `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r22b/`，在 Mac 本地运行 `verify_a800` 独立复核全部 24 份 `decoded.json`、`report.json` 与 `runtime-trace.csv.rank0.csv` 后写入 `a800-verification.log`，再向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加本轮记录。

---

## 6. 定向单元测试与既有回归

### 6.1 本轮新增测试：`test_r22b_qwen2_full_e2e.py`（T1–T4）

1. **T1（`MultiTokenLayout` `shuffle`、`select` 与自动步幅 `gap` 导出等价性）**：
   - 构造合成 Qwen2 微模型（含 `rmsnorm`、`q_proj`、`k_proj`、RoPE `shuffle`、`mul`、`add`、因果 GQA `matmul(heads=4, kv_heads=2)`、`softmax`、`act(silu)`、`select` 与大输出 `linear`），分别验证：
     - 单组场景（`slots=1024, L=8, D=8, H=4, kv_heads=2`）：`_with_multi_token_packs` 自动设定 `gap=32`（同时验证 BERT 形态 `L=8, D=16, H=2` 保持 `gap=1` 不变）；在 `sel_pos = 0, 4, 7` 下与 `tensor_run` 差值 `≤ 1e-12`，且 RoPE `shuffle` 每次仅用 2 次旋转；
     - 多组场景（`slots=256, L=8, D=8, stride=64`，即 `token_groups == 2`）：验证 `shuffle` 与 `select` 在跨组掩码位置（`pos = 0, 5, 7`）均与精确参考差值 `≤ 1e-12`；
     - 独立导出与 GPU 重打包：验证 `export_package` `run_numpy.py` 与 `repack_program` + `poseidon_gpu_fixture.py make` 全流程通过，填充槽为 0；验证非法 `index`、`feature_chunks > 1` 与非法 `mask` 均抛出 `KernelError`。
2. **T2（`plan.py` 尺度归一化三次敏感度）**：
   - 在常规幅值（`peak <= 10.0`）合成多 Boot DAG 上，验证新版 `collect_boot_sensitivities` 与 `_sensitivity_reference` 逐站差值 `≤ 1e-15`（逐位等价）；
   - 在高幅值（`peak = 2.0e5`）带模拟 `rsqrt` 近似（大输入下三次项会溢出的非线性节点）的合成 DAG 上，验证 `collect_boot_sensitivities` 返回有限正值 `(jr, jc)`，并在纯线性 DAG 上验证高幅值下的 `jc` 与解析值 `||A x^3|| / ||A x||` 相对误差 `≤ 1e-6`。
3. **T3（纯校准 Qwen2 拟合与划分守卫）**：
   - 在含宽分数范围（触发 `steps > 2`）、高方差 `rmsnorm`（覆盖 `ratio <= 50`、`50 < ratio <= 600`、`ratio > 600` 三档）与 `silu` 的合成模型上，验证 `calibrate_qwen_program` 分块与整批等价、自动选择正确 `steps` 与 `rsqrt` 阶数、生成合法冻结表且零修改外部输入；验证非法参数与越界/重叠划分被拒绝。
4. **T4（10 密文 151,936 词表解包与 A800 汇总门控判定）**：
   - 验证 `pack_vocab_slots` / `unpack_vocab_slots` 往返精度与 175,744 个填充槽校验；
   - 用合成的 20 份 `hybrid(8)` 与 4 份 `hybrid(4)` 结果测试 `r22b_qwen2_full_e2e_eval.py` 的指标聚合（稳态 19 样本中位与 P95、Top-1/Top-5 一致率、151,936 词表与 327,680 全槽相对 L2、填充槽误差、原容差独立统计、`formal_security="NOT_MET"`）以及 `R22B_A800_COMPLETE` / `R22B_A800_COMPLETE_PARTIAL` / 异常拒绝分支。

### 6.2 必跑测试命令

覆盖本轮 T1–T4 及全部 12 组现役既有回归（含 R22a，共 57 项既有测试）：

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
PYTHONPATH=".:pt_agent/tests" python3 -m unittest discover -s pt_agent/tests -p 'test_r22b_*.py' -v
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
  pt_agent/tests/test_r21a_offline_gen_and_template_compile.py \
  pt_agent/tests/test_r22a_bert_full_e2e.py -v
```

全部定向测试（T1–T4）与 12 组现役既有回归（共 57 项）须零失败、零跳过，且 `git diff --check` 通过。

---

## 7. 交付与汇报格式

完成后按 `AGENTS.md` 原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`（新增 R22b 段落置顶），并在对话回复中简明汇报：
1. 阶段判定（`R22B_A800_COMPLETE`、`R22B_A800_COMPLETE_PARTIAL` 或阻塞状态）及关键对照表（Mac 放行指标 + A800 Arm 1 `val20` 151,936 词表下一词一致率/Top-5 重合/logit L2/稳态延迟/显存 + Arm 2 `hybrid(4)` 延迟/密钥/显存对比 + 独立旧容差与 `formal_security = "NOT_MET"`）；
2. 改动文件与测试输出摘要；
3. 与 spec 不一致之处（若有）；
4. 未完成项与外部证据路径。

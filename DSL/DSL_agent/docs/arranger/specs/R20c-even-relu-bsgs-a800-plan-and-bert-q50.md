# R20c：偶对称 ReLU 多项式重搜、2D BSGS 下采样与池化、A800 线性层级规划与 BERT `q50p25` 降 Boot

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R20b 在零生产代码改动下完成 BERT Layer 0 旋转密钥 Pareto 实测（`q43 + ALAP`：`naf_pow2 3.663 s → hybrid(2) 3.395 s → direct 3.174 s`，均 Tier-2 PASS）与 ResNet-20 留出验证集 32 图真密文评测（`32/32` Top-1 与明密一致，稳态中位 `3.440 s`，P95 `3.452 s`，全槽 `rel_L2` 中位 `6.670e-4`、最大 `1.272e-3`，虚部误差最大 `7.430e-6`）。

本轮严格在**纯 Agent 层**（零底层库改动、零编译器源码改动、零 `compiler_profiles/` 改动、零二进制重编、零 Slurm 作业变动）同时打穿 ResNet-20 与 BERT Layer 0 的核心计算瓶颈：

1. **偶对称 ReLU 求值快路径与加权最小二乘多项式重搜（`kernels/poly.py`）**：
   - 利用 $\text{ReLU}(x) = 0.5x + 0.5|x|$ 在对称区间 $[-B, B]$ 上全部高次奇项 $T_3, T_5, \dots$ 恒为零的代数恒等式 $T_{2k}(u) \equiv T_k(2u^2 - 1)$，在 `cheb_eval` 内自包含实现偶对称折半求值（与导出包 `inspect.getsource(cheb_eval)` 机制完全兼容），并在 `act_cheb` 与 `_package/ops.py` 省略 `c == 0.0` 时的零偏置加法。
   - 新增确定性加权最小二乘偶对称拟合器 `cheb_fit_even_relu(deg, bound, alpha=0.1)`（权重 $w(u) = 1/(u + 0.1)$ 聚焦原点折角区域，完全独立于任何测试数据）。将 ResNet-20 全部 19 层激活（原 `14× cheb31 + 4× cheb63 + 1× minimax_comp`）统一重搜为 `19× even-30`：
     - 1,000 张留出验证集（`CIFAR test[9000:10000]`）明文实测：Top-1 为 **`925/1000`（`92.50%`，高于精确 ReLU 的 `921/1000`）**，与精确 ReLU 预测一致率 **`985/1000`**（高于原冻结多项式的 `976/1000`），相对精确 ReLU 的中位 `rel_L2` 为 **`0.0954`**（较原冻结的 `0.1494` 精度提升 `36.1%`）；
     - 全网 `mul_cc` 从 `244` 降至 **`152`（`-37.7%`）**，`Boot` 从 `25` 降至 **`19`（`-24.0%`）**，消除全部 4 个 `deg=63` 额外 Boot 与 `v53` 三段 `minimax_comp` 的 2 次额外 Boot。
2. **2D BSGS 直接掩码 `downsample_pad_mux` 与 `mean_mux`（`kernels/conv.py`、`kernels/pool.py`）**：
   - `downsample_pad_mux(..., factorized=True)` 摆脱 `1×1` 单位阵通用卷积与 `sum_slots`，利用 stride=2 下采样输入 `(2y, 2x)` 与输出 `(y, x)` 空间步长恒等的几何性质，直接做 2D BSGS 掩码投射加副本复制：100% 数学等价（理想回放差 `0.0`），旋转次数从 `87` 压至 **`19`（`L27: 37→9`、`L43: 50→10`，`-78%`）**，深度从 `4 Q` 降至 `2 Q`。
   - `mean_mux(..., factorized=True)` 启用 2D BSGS 投射：100% 数学等价（理想回放差 `0.0`），旋转次数从 `21` 压至 **`12`（`-9` 次，`0` 新增密钥）**；默认 `factorized=False` 保持既有计数与旧单测逐字不变。
3. **A800 线性层级代价模型（`stage_plan.py`、`plan.py`、`export/{package,gpu}.py`）**：
   - 原 `operator-spec.json` 占位代价表几乎按层平坦（`rotate` 在 `L11=1340 us` vs `L30=1468 us`），导致规划器在 `19× even-30` 上将 `Boot` 置于卷积之前、把 1,120 次卷积旋转推至 `L19–L25`。新增显式可选参数 `latency_model='a800_linear'`（默认 `'profile'` 保持既有全量测试零变动），使 `stage_plan` 按真实 A800 线性层级斜率把 `Boot` 对齐在 `ReLU` 之前：ResNet-20 锁定 **`19` Boot、`152` `mul_cc`、`471` `rescalec`、`1,120` `rotatec`、`76` 密钥、`2,020` 编码、平均旋转层级 `11.0`、`sumM = 120`（较 R20a 的 `370` 降 `67.6%`）**，预计 A800 稳态在线压至 **`~2.45–2.65 s`**（较 R20b `3.440 s` 缩短约 `0.8–1.0 s`）。
4. **BERT Layer 0 切换至既有 `s2c_q50p25` 配置（零底层库改动）**：
   - 复用既有 `s2c_q50p25` 模数链（`cap=0.12, w=0.05, ALAP`），Mac 已实测将 BERT Layer 0 的 Boot 次数从 **`58` 骤降至 `22`（`-62.1%`）**，`rescalec` 从 `409` 降至 `384`，`ALAP` 平均旋转层级压至 `12.80`（低于 `q43` 的 `16.46`），24 条校准与 4 条冻结样本峰值全 `≤ 0.1194`，理想回放误差为 `0.0`。预计 A800 `hybrid(2)` 压至 `~2.65–2.85 s`、`direct` 压至 **`~2.45–2.65 s`**，并把虚部误差从 `~4e-3` 压低约两个数量级。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/kernels/poly.py`
2. `DSL/DSL_agent/scripts/pt_agent/kernels/conv.py`
3. `DSL/DSL_agent/scripts/pt_agent/kernels/pool.py`
4. `DSL/DSL_agent/scripts/pt_agent/kernels/multi.py`
5. `DSL/DSL_agent/scripts/pt_agent/lower.py`
6. `DSL/DSL_agent/scripts/pt_agent/export/codegen.py`
7. `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`
8. `DSL/DSL_agent/scripts/pt_agent/stage_plan.py`
9. `DSL/DSL_agent/scripts/pt_agent/plan.py`
10. `DSL/DSL_agent/scripts/pt_agent/export/package.py`
11. `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
12. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r20c_even_relu_bsgs_and_bert_q50_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`export/poseidon_gpu_boot.py`、`export/poseidon_gpu_scale.py`、`export/templates/trace_model.py` 及任何 `compiler_profiles/` 文件。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_r5_*.py`、`test_poseidon_gpu_*.py`、`test_r18a_*.py`、`test_r19a_*.py`–`test_r19f_*.py`、`test_r20a_*.py`、`test_r20b_*.py`）与既有的 `r19a`–`r20b` 实验脚本。
- 禁止修改冻结权重或 BERT 的冻结 `approximations.json`／`program.ptdsl`；ResNet-20 仅允许在实验脚本中以确定性 AST 变换将 19 层 ReLU 替换为对称 `[-B, B]` 的 `cheb_fit_even_relu(30, B, alpha=0.1)`，原有冻结文件保持原样。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 CIFAR 报告集 `test[0:8000]`、确认集 `test[8000:8999]` 或 SST-2 确认／报告集 `2000..3871`。ResNet-20 的 1,000 图离线明文评估仅允许读取 `test-09000.records`（`test[9000:10000]`），A800 32 图密文评测仅允许读取 `test[9000:9032]`。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r20c/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 偶对称切比雪夫求值与 ReLU 拟合器：`kernels/poly.py` 与 `export/templates/_package/ops.py`

1. **`cheb_eval(b, u, coeffs)`（`kernels/poly.py`，必须完全自包含以兼容 `export/package.py` 的 `inspect.getsource(cheb_eval)`）**：
   - 在检验 `coeffs.ndim != 1 or len(coeffs) < 2` 之后，加入偶对称折半快路径：
     ```python
     if len(coeffs) >= 5 and np.all(coeffs[3::2] == 0.0) and np.any(coeffs[2::2] != 0.0):
         s = u * u
         w = s + s - 1.0
         even = cheb_eval(b, w, coeffs[0::2])
         c1 = float(coeffs[1])
         return even + u * c1 if c1 != 0.0 else even
     ```
   - 非偶对称系数（如非对称区间的常规 `cheb_fit`）与退化常量／一次多项式均沿既有路径执行，与所有旧单测逐字兼容。
2. **零平移省略**：
   - `kernels/poly.py` 的 `act_cheb`：`u = x*a if c == 0.0 else x*a+c`；
   - `export/templates/_package/ops.py` 的 `act`（`a["method"] == "cheb"` 分支）：`u = value*scale if c == 0.0 else value*scale+c`（`FlatLayout` 尾部 `tail` 计算同步复用同一 `u` 规则）。
3. **新增确定性拟合器 `cheb_fit_even_relu(deg: int, bound: float, *, alpha: float = 0.1) -> np.ndarray`（`kernels/poly.py`）**：
   - 参数校验：要求 `type(deg) is int and 4 <= deg <= 254 and deg % 2 == 0`、`math.isfinite(bound) and bound > 0`、`math.isfinite(alpha) and alpha > 0`；非法输入抛 `KernelError`。
   - 算法：
     - 令 `d_w = deg // 2`、`u = np.linspace(0.0, 1.0, 4001)`、`w = 2.0 * u * u - 1.0`、`y = 0.5 * bound * u`、`sw = np.sqrt(1.0 / (u + alpha))`；
     - 构造范德蒙矩阵 `V = np.polynomial.chebyshev.chebvander(w, d_w)`，以 `c_w, *_ = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)` 求得 `w` 上 `d_w` 阶切比雪夫系数；
     - 返回长度 `deg + 1` 的 `float64` 数组 `coeffs`：`coeffs[0::2] = c_w`、`coeffs[1] = 0.5 * bound`、`coeffs[3::2] = 0.0`。

### 2.2 2D BSGS 下采样与全局平均池化：`kernels/conv.py`、`kernels/pool.py`、`kernels/multi.py`、`lower.py`、`export/codegen.py`、`export/templates/_package/ops.py`

1. **`downsample_pad_mux(b, x, lin: MuxLayout, pad_before: int, pad_after: int, *, factorized: bool = False)`（`kernels/conv.py`）**：
   - 当 `factorized` 为 `False` 时保持原样调用 `conv2d_mux(..., factorized=False)`。
   - 当 `factorized` 为 `True` 且 `lin.H % 2 == 0`、`lin.W % 2 == 0`、`pad_before >= 0`、`pad_after >= 0` 时，尝试 2D BSGS 直接掩码路径：
     - 构造 `lout = mux_layout(lin.n, lin.C + pad_before + pad_after, lin.H // 2, lin.W // 2, lin.k * 2)`，取 `ig = lin.index_grid()` 与 `og = lout.index_grid()`；
     - 对每个输入通道 `c in range(lin.C)` 计算 `diff = (ig[0, c, ::2, ::2] - og[0, c + pad_before, :, :]) % lin.n`；若任一通道 `diff` 非常量，则回退 `conv2d_mux(..., factorized=True)`；否则记 `shifts[c] = int(diff.flat[0])`。
     - 遍历整除 `lin.C` 的因子 `g`，检查对所有 `q in range(lin.C // g)` 集合 `{(shifts[q*g + r] - shifts[r]) % lin.n for r in range(g)}` 均为单元素；若成立则令 `base0 = shifts[0]`、`babies = [(shifts[r] - base0) % lin.n for r in range(g)]`、`giants = [(d + base0) % lin.n for d in raw_giants]`，选取代价 `len({s for s in babies if s}) + len({s for s in giants if s})` 最小的 `g`（若无合法 `g` 则回退 `conv2d_mux(..., factorized=True)`）。
     - 预旋转唯一非零 `babies`：`baby_vals = {0: x}`，对其余唯一 `bs` 计算 `baby_vals[bs] = x.rotate(bs)`。
     - 对每个 `q, gs in enumerate(giants)`：按 `babies[r]` 将同组内共享同一 baby 偏移的通道合并为一张 `{0.0, 1.0}` 掩码（在 `(og[0, c + pad_before] + gs) % lin.n` 位置置 `1.0`），与 `baby_vals[bs]` 相乘累加得 `inner`，再按 `gs` 旋转一次累加到 `D`。
     - Step 5 填充 `lout.p` 份输出副本：`for j in range(lout.p.bit_length() - 1): D = accumulate(D, D.rotate(-(2**j) * lout.block))`，返回 `D, lout`。
2. **`mean_mux(b, x, lin: MuxLayout, *, factorized: bool = False)`（`kernels/pool.py`）**：
   - `factorized=False`（默认）保持既有实现逐字不变（保证 `test_r5_pool_linear.py` 的 `rot == 21` 零改动通过）。
   - `factorized=True` 时，完成两次 `sum_slots` 后令 `b_step = lin.k * lin.W - lin.k`、`g_step = lin.k * lin.k * lin.H * lin.W - lin.k * lin.k`，按需惰性缓存 `babies[a] = B if a == 0 else B.rotate(a * b_step)`；对每个 `t in range(lin.T)` 令 `gs = t * g_step`，对每个非空 `(t, a)` 在 `(indices + gs) % lin.n` 位置置 `1.0 / (lin.H * lin.W)`，与 `babies[a]` 相乘累加得 `inner`，最后按 `gs` 旋转一次累加到 `out`，返回 `out, FlatLayout(lin.n, lin.C)`。
3. **透传 `factorized`**：
   - `kernels/multi.py` 的 `mean_blocks(b, x, lin, *, factorized: bool = False)` 透传给 `mean_mux(..., factorized=factorized)`；
   - `lower.py` 降低 `op.kind == "mean"` 时传入 `factorized=(conv_schedule == "factorized")`；
   - `export/codegen.py` 在 `conv_schedule == "factorized"` 时对 `kind == "mean"` 追加 `factorized=True`；
   - `export/templates/_package/ops.py` 的 `mean(b, x, *, axis, keepdim, factorized=False)` 透传 `factorized=factorized`。

### 2.3 A800 线性层级规划代价模型：`stage_plan.py`、`plan.py`、`export/package.py`、`export/gpu.py`

1. **`stage_plan.py`**：
   - `model_for(profile="qwen48", *, require_stage_cut=True, boot_range_cap=None, atten_noise_weight=0.0, latency_model="profile")`：
     - 校验 `latency_model in ("profile", "a800_linear")`（否则抛 `ValueError`）；
     - `latency_model == "profile"` 时行为逐字不变；
     - `latency_model == "a800_linear"` 时要求 `s2c` 为真（否则抛 `ValueError`），基于 `n = len(table["rotate_single"])` 生成如下确定性线性层级代价表并替换 `model.table`：
       - `rotate_single`: `[max(50.0, 60.0 * (L + 1)) for L in range(n)]`
       - `mul_double`: `[max(50.0, 120.0 + 70.0 * L) for L in range(n)]`
       - `mul_single`: `[max(20.0, 10.0 + 6.0 * L) for L in range(n)]`
       - `rescale_single`: `[max(30.0, 40.0 + 55.0 * L) for L in range(n)]`
       - `add_double` / `add_single` / `negate_single`: `[max(10.0, 10.0 + 4.0 * L) for L in range(n)]`
       - `bootstrap_single`: `[34200.0 if n > 45 else 20500.0] * len(table["bootstrap_single"])`
2. **透传 `latency_model="profile"`**：
   - `plan.py`：`plan_program`、`plan_program` 内校验调用、`_choose_placement`（当 `latency_model != "profile"` 时将 `("latency_model", latency_model)` 写入缓存键并传给 `model_for`）、`_merge`（当 `latency_model != "profile"` 时使用 `model_for(profile, require_stage_cut=False, latency_model=latency_model).boot_us`）；
   - `export/package.py`：`export_package(..., latency_model="profile")` 透传至 `plan_program`；
   - `export/gpu.py`：`repack(..., latency_model="profile")` 与 `repack_program(..., latency_model="profile")` 透传至 `export_package`。

---

## 三、实验脚本与验收流程：`experiments/r20c_even_relu_bsgs_and_bert_q50_eval.py`

提供 `--stage {mac, stage, a800}` 与 `--component {bert-layer0, resnet20}`（复用 R20b 的参数约定、CIFAR 留出集分片校验与单进程 RSS `≤ 4 GiB` 控制）。

三个 Arm 命名常量：
- `BERT_Q50_HYBRID2 = 'bert-layer0-q50-alap-hybrid2'`
- `BERT_Q50_DIRECT = 'bert-layer0-q50-alap-direct'`
- `RESNET_EVEN30_VAL32 = 'resnet20-q50-even30-bsgs-val32'`

### 3.1 `--stage mac`（Mac 离线验证与样本构造）

#### 组件 A：`--component bert-layer0`

1. 以冻结 BERT Layer 0 程序与近似表调用 `repack_program(..., scale_mode='s2c_q50p25', token_layout='multi_token', conv_schedule='standard', boot_atten_mode='pow2', calibration_inputs=calibration, boot_range_cap=0.12, atten_noise_weight=0.05, latency_model='profile')`。
2. 核验 4 条冻结样本（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`）元数据与打包输入与 R19d／R20b 一致，分别以 `--s2c-lazy-rescale --s2c-alap-levels` 发射两份轨迹：
   - **Arm 1 (`bert-layer0-q50-alap-hybrid2`)**：`--rotation-policy hybrid --rotation-min-uses 2`；
   - **Arm 2 (`bert-layer0-q50-alap-direct`)**：`--rotation-policy direct`。
3. 对 4 条冻结样本及 24 条校准样本运行 `_replay_trace`，核验独立理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0` 且峰值均 `≤ 0.162`（`min(0.90, 1.35 * 0.12)`）。

#### 组件 B：`--component resnet20`

1. **确定性 AST 激活重搜**：读取冻结 ResNet-20 `orig_prog` 与 `orig_approxs`，对全部 19 个 `act` 节点（`v2`..`v53`）按 `B = max(abs(lo), abs(hi))` 生成对称区间 `(-B, B)`、`method='cheb'`、`deg=30` 与 `coefficients = cheb_fit_even_relu(30, B, alpha=0.1).tolist()`。
2. **1,000 图留出验证集明文质量核验（`CIFAR test[9000:10000]`）**：
   - 严格校验仅读取 `test-09000.records`（索引 `9000..9999`，任何 `< 9000` 索引抛 `ValueError`）；
   - 按 `batch=100` 分 10 批运行独立 NumPy 前向（对比精确 ReLU、`even30` 与原冻结多项式），记录 `val1000` 的 Top-1 准确率、与精确 ReLU 的预测一致率及中位 `rel_L2`（及时释放批次中间数组，保持 RSS `< 1.5 GiB`）。
3. 调用 `repack_program(..., scale_mode='s2c_q50p25', token_layout='token', conv_schedule='factorized', boot_atten_mode='xavg_int', calibration_inputs=calibration, boot_range_cap=0.12, atten_noise_weight=0.05, latency_model='a800_linear')`，以 `--s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct` 发射 `resnet20-q50-even30-bsgs-val32`。
4. 复核冻结校准输入（`_asset_inputs` 的 `calibration`）峰值 `≤ 0.162`，并顺序（`batch=1` 逐张释放）构造 `val_00`..`val_31`（`CIFAR test[9000:9032]`）32 份标准 S2C 夹具（`format_version=1`、`tolerances={'atol': 1e-5, 'rtol': 1e-4}`）：每张图以导出包 `NumpyBackend(32768, batch=1)` 计算独立 32,768 槽参考输出 `ref_slots`，核验 `_replay_trace` 与 `ref_slots` 最大差 `≤ 1e-12`、`sites_over_0p90 == 0`，并记录 `label`、`approx_predicted_class`、`exact_predicted_class` 与 `approx_logit_margin`。

#### Mac 放行线（全部满足输出 `R20C_MAC_PASS`，否则停机报 `R20C_BLOCKED_MAC_GATE`）

- **Arm 1 (`bert-layer0-q50-alap-hybrid2`)**：
  - `boots == 22`、`ops['rescalec'] == 384`、`ops['rotatec'] == 1210`、`rotation_summary['distinct_offsets'] == 81`、`rotation_summary['rotation_min_uses'] == 2`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 13.5`（较下压前下降 `≥ 8.0` 层）；
  - 4 条冻结样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0` 且峰值均 `≤ 0.162`。
- **Arm 2 (`bert-layer0-q50-alap-direct`)**：
  - `boots == 22`、`ops['rescalec'] == 384`、`ops['rotatec'] == 986`、`rotation_summary['distinct_offsets'] == 177`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 13.5`；
  - 4 条冻结样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0` 且峰值均 `≤ 0.162`。
- **Arm 3 (`resnet20-q50-even30-bsgs-val32`)**：
  - `val1000`（`test[9000:10000]`）明文放行：`even30_top1_correct >= 920`、`even30_exact_agreement >= 980`、`even30_vs_exact_rel_l2_median <= 0.12`；
  - 图结构放行：`boots == 19`、`ops['mulcc'] == 152`、`ops['rescalec'] == 471`、`ops['rotatec'] == 1120`、`rotation_summary['distinct_offsets'] == 76`、`s2c_alap_summary['emitted_encodes'] <= 2100`、`s2c_alap_summary['avg_rotate_level_after'] <= 12.0`、全部 19 站均启用 `XAVG`（`19/19`）、`sumM <= 160`；
  - 留出 `val32` 放行：32 条样本索引严格等于 `9000..9031`、校准峰值 `≤ 0.162`、全部 32 图独立理想回放差 `≤ 1e-12`、全部 `32 × 19 = 608` 次 Boot 评估满足 `sites_over_0p90 == 0` 且 `max_heldout_boot_peak <= 0.25`、`val32` 近似明文 Top-1 为 `32/32`。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R20C_MAC_PASS`，将三个 Arm 打包至 `$PT_RESULTS/r20c/stage/`（`selection.json` 同时嵌入 R19d／R19e／R19f／R20a／R20b 历史 A800 汇总用于对照表）。

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R20C_BLOCKED_A800_JOB`，禁止新建或取消任何 Slurm 作业。
- 执行顺序（每 Arm 间调用 `_settle_gpu`，均执行 `hecate-opt` 编译加 `audit_plan` 与 `audit_runtime_plan_only` 双审计，均记录 `compile_and_audit_wall_s`，**三档统一使用 `--s2c-profile s2c-first-degree59-da2-q50p25`**）：
  1. **Arm 1 (`bert-layer0-q50-alap-hybrid2`)**：`--s2c-profile s2c-first-degree59-da2-q50p25`、`--rotation-limit 81`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  2. **Arm 2 (`bert-layer0-q50-alap-direct`)**：`--s2c-profile s2c-first-degree59-da2-q50p25`、`--rotation-limit 177`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  3. **Arm 3 (`resnet20-q50-even30-bsgs-val32`)**：`--s2c-profile s2c-first-degree59-da2-q50p25`、`--rotation-limit 76`、`--fixtures val_00.json,...,val_31.json` 32 样本单进程共享初始化实测。
- **逐遍核验（全部 40 次真密文运行、总计 `88 + 88 + 608 = 784` 次原生 GPU Boot）**：
  - 每次运行均须通过 `stage == 'complete'`、`host_boot_instructions == 0`、`real_ternary_secret == 'PASS'`、精确 Q/P 素数匹配、`native_boot_instructions` 匹配编译站点数、逐站 `runtime-trace` Boot 匹配及同 Arm 共享初始化一致性；
  - BERT 评估使用与 R19d／R20a／R20b 一致的紧凑多 token 布局校验器，并单列记录虚部误差最大值以对照 R20b `q43`。
- **阶段判定**：
  - 全部 3 个 Arm（40 次真密文解码、784 次原生 GPU Boot）通过双审计与逐站核验，且同时满足：
    - **Arm 1 (`bert-layer0-q50-alap-hybrid2`)**：`native_boot_instructions == 22`、`rotation_keys == 81`、`key_generation_ms <= 95000.0`、4 样本 `online_execution_ms` 中位数 `<= 2950.0`、**BERT Tier-2 PASS**（3 条留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）；
    - **Arm 2 (`bert-layer0-q50-alap-direct`)**：`native_boot_instructions == 22`、`rotation_keys == 177`、`allocated_peak_bytes <= 60 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 2750.0`、**BERT Tier-2 PASS**；
    - **Arm 3 (`resnet20-q50-even30-bsgs-val32`)**：全部 32 遍 `native_boot_instructions == 19` 与 `rotation_keys == 76`、`encode_submission_ms <= 105000.0`、稳态 31 图 `online_execution_ms` 中位数 `<= 2800.0`、32 图明密文一致率 `>= 31/32`、32 图密态 Top-1 准确率 `>= 31/32`、32 图 `rel_L2` 中位数 `<= 6.0e-4`、32 图 `rel_L2` 最大值 `<= 1.2e-3`、32 图 `max_abs_imag` 最大值 `<= 1.0e-5`；
    判定为 **`R20C_FULL_PASS`**；
  - 若全部 3 个 Arm 完成双审计与 40 遍真密文解码但任一性能或精度指标未达标，判定为 **`R20C_A800_COMPLETE_PARTIAL`**；
  - 写出 `$PT_RESULTS/r20c/a800-summary.json`（含 BERT `q43 vs q50p25` 与 ResNet-20 R19a–R20c 全程对照表），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py`

- **T1 (`test_t1_even_cheb_eval_and_wls_relu_fitter`)**：
  - 核验 `cheb_fit_even_relu(30, 8.44, alpha=0.1)` 输出长度 `31`、高次奇项 `coeffs[3::2]` 全为 `0.0`、`coeffs[1] == 0.5 * 8.44`，且非法参数（奇阶、`< 4`、非正 `bound`/`alpha`）抛 `KernelError`；
  - 核验 `cheb_eval` 在 `deg=30` 与 `deg=62` 偶对称系数上：相对 `np.polynomial.chebyshev.chebval` 的理想误差 `≤ 1e-12`（兼测 `MockBackend` 与 `b=None` NumPy 数组路径），`CountBackend` 计数较标准非对称 `deg=31`（`11 mul_cc / 29 mul_cp`）严格降至 `8 mul_cc / 14 mul_cp`；
  - 核验退化常量 `[2.0, 0.0, 0.0, 0.0, 0.0]` 仍抛 `KernelError`；核验 `act_cheb` 对称区间省略零偏置加法，且 `inspect.getsource(cheb_eval)` 独立执行不依赖外部私有辅助函数。
- **T2 (`test_t2_bsgs_downsample_and_mean_mux_equivalence`)**：
  - 对 ResNet-20 两组下采样几何（`(16, 32, 32, 1, pad=8)` 与 `(32, 16, 16, 2, pad=16)`）核验 `downsample_pad_mux(..., factorized=True)` 与 `factorized=False` 理想回放全槽差 `≤ 1e-12`，`CountBackend` 旋转次数分别精确降至 `9` 与 `10` 且乘法深度为 `1`（较原 `37`、`50` 与深度 `2` 严格下降）；
  - 对 `mean_mux` 在 `(16384, 64, 8, 8, 4)`、`(256, 4, 4, 4, 1)`、`(256, 8, 2, 2, 2)` 上核验 `factorized=True` 与 `factorized=False` 误差均 `≤ 1e-12`，且 `(16384, 64, 8, 8, 4)` 旋转次数从 `21` 精确降至 `12`、`factorized=False` 维持 `21`。
- **T3 (`test_t3_a800_linear_latency_model_and_repack_dual_audit`)**：
  - 核验 `stage_plan.model_for('poseidon_gpu32768_s2c_q50p25', latency_model='a800_linear')` 的线性层级斜率严格递增，非法 `latency_model` 或非 S2C 配置抛 `ValueError`；
  - 在小型 2 层偶对称 ReLU CNN 上调用 `repack_program(..., scale_mode='s2c_q50p25', conv_schedule='factorized', boot_atten_mode='xavg_int', latency_model='a800_linear')` 并经 `trace_model.py --s2c-lazy-rescale --s2c-alap-levels` 导出，核验独立理想回放差 `≤ 1e-12` 且通过 `audit_plan` 与 `audit_runtime_plan_only` 双审计。
- **T4 (`test_t4_r20c_split_guard_and_gate_logic`)**：
  - 核验 `r20c` 留出集分片校验拒绝任何 `< 9000` 的 CIFAR 索引（报告集 `0..7999` 与确认集 `8000..8999`）及非 `test-09000.records` 分片；
  - 核验 Mac 放行线与 A800 阶段判定（`R20C_FULL_PASS` vs `R20C_A800_COMPLETE_PARTIAL`）及 `formal_security == 'NOT_MET'`。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r20c_*.py' -v
   ```
2. 定向既有回归（零修改旧测试，0 失败 0 跳过）：
   ```bash
   cd DSL/DSL_agent/scripts && PYTHONPATH=".:pt_agent/tests" python3 -m unittest \
     pt_agent/tests/test_r4_conv.py \
     pt_agent/tests/test_r5_poly.py \
     pt_agent/tests/test_r5_pool_linear.py \
     pt_agent/tests/test_poseidon_gpu_repack.py \
     pt_agent/tests/test_r8e4_split.py \
     pt_agent/tests/test_r19b_multi_token.py \
     pt_agent/tests/test_r19e_conv_opt_and_lazy_prune.py \
     pt_agent/tests/test_r19f_xavg_int_atten.py \
     pt_agent/tests/test_r20a_alap_bnfold_hybrid.py \
     pt_agent/tests/test_r20b_bert_hybrid_and_val32.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20c_even_relu_bsgs_and_bert_q50_eval \
     --stage mac --output "$PT_RESULTS/r20c"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20c_even_relu_bsgs_and_bert_q50_eval \
     --stage stage --output "$PT_RESULTS/r20c" --mac-summary "$PT_RESULTS/r20c/mac-summary.json"
   ```
4. A800 真密文三档实测（仅在 `R20C_MAC_PASS` 后，上传 `stage/` 到既有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r20c_even_relu_bsgs_and_bert_q50_eval \
     --stage a800 --root "$REMOTE_R20C_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r20c/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

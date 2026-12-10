# R20d：单深度循环页 `k=1` 卷积、惰性重缩放规划与 BERT 校准敏感度最优 Boot 衰减

日期：2026-12-02  
分支：`lhy-agent-dsl`（Mac 工作区 `/Users/lhohy/Projects/Poseidon`）  
状态：可执行 spec  
前置结论：R20c 在零底层库与零编译器改动下完成 `19× even30`、2D BSGS 下采样／池化、A800 线性层级规划与 BERT `q50p25` 降 Boot 实测：ResNet-20 `val32` 稳态在线中位由 `3.440 s` 压至 **`2.712 s`（`-21.2%`，`19` Boot、`1,120` 旋转、`471` Rescale、`76` 密钥）**，31/32 正常图 `rel_L2` 中位 `6.178e-4`、最大 `1.106e-3`、虚部最大 `6.712e-6`，唯 `val_03`（`CIFAR test:9003`）出现单图数量级异常（理想回放差 `3.20e-14`，归因待复测核实）；BERT Layer 0 切换 `q50p25` 将 Boot 从 `58` 降至 `22`、`direct` 在线从 `3.174 s` 压至 **`2.827 s`**、虚部误差压低 `16×` 至 `8.622e-5`，但沿用 `pow2 + cap=0.12` 使 `sumM` 升至 `2,776`，导致留出实部相对 L2 中位升至 `4.483e-3`（Tier-2 FAIL）。

本轮继续严格停留在**纯 Agent 层**（零底层库改动、零编译器源码改动、零 `compiler_profiles/` 改动、零二进制重编、零 Slurm 作业变动），一次性解决 R20c 暴露的两项核心瓶颈并完成 `test:9003` 五遍独立加密复测：

1. **单深度（`2 Q`）循环页 `k=1` 卷积（`kernels/conv.py`、`kernels/multi.py`、`lower.py`、`export/codegen.py`、`export/templates/_package/ops.py`、`export/package.py`、`export/gpu.py`）**：
   - 新增显式可选参数 `cyclic: bool = False` 与新调度档位 `conv_schedule='factorized_cyclic'`（既有 `'standard'` 与 `'factorized'` 保持逐字不变，所有旧单测零改动通过）。
   - 对任意满足 `stride == 1`、`lin.k == 1`、`lin.p * lin.block == lin.n`、`lout.p * lout.block == lin.n` 且 `lout.block % lin.block == 0` 的单块 `k=1` 卷积（覆盖 ResNet-20 的 Stem `3→16` 与全部 6 层 Layer 1 `16→16` 共 7 层卷积）：
     - 将 BN 缩放 `scale` 预折入权值；Step 1 计算 `fh × fw` 空间平移（`3×3` 仅 8 次旋转）；
     - 以 `d = 0 .. p_in - 1` 为外循环，采用对称有符号页偏移 `step_pages = d - p_in if d > p_in // 2 else d`（`step = step_pages * page`，零新增旋转密钥），在每组内按 `o = (p_src - step_pages) % p_out`、`ci = p_src % p_in` 构造平铺全 `lout.p` 份副本的权值向量并做单层 `mul_cp` 累加（`s2c_lazy_rescale` 合并整组为单次 Rescale），组外仅执行 1 次页旋转；
     - 全部输出副本同步填满，彻底省去 Step 4 掩码乘与 Step 5 副本复制旋转：乘法深度从 `4 Q` 降至 **`2 Q`**，Stem 旋转由 `21` 降至 **`11`**，每层 Layer 1 旋转由 `42` 降至 **`23`**（6 层共省 `114` 次旋转与 `48` 次 Rescale）。
2. **惰性重缩放感知的 A800 线性层级代价模型（`stage_plan.py`、`plan.py`、`export/package.py`、`export/gpu.py`）**：
   - 原 `a800_linear` 对每次 `mul_cp` 计入完整 `2 * rescale_single[L]`，忽略后端 `s2c_lazy_rescale` 的归约融合，在 `factorized_cyclic` 增大单层 `mul_cp` 扇入后会高估 Rescale 代价并额外插入 Boot。
   - 在 `stage_plan.Model` 新增字段 `mul_cp_rescale_weight: float = 1.0`（纳入 `_stage_rows` 缓存键），在 `model_for` 新增可选 `latency_model='a800_linear_lazy'`（仅 S2C 配置可用，线性层级表同 `a800_linear` 且设置 `mul_cp_rescale_weight = 0.15`；既有 `'profile'` 与 `'a800_linear'` 保持 `1.0` 逐字不变）。
   - Mac 已实测：配合 `19× even30 + factorized_cyclic + a800_linear_lazy`，ResNet-20 触达 **`18` Boot（19 层 `19 Q` ReLU 在 `25 Q` 链上的理论下限）**、`152` `mul_cc`、`420` `rescalec`（较 R20c 降 `51`）、**`995` `rotatec`（首次低于 1,000 次，较 R20c 降 `125`）**、`76` 旋转密钥（零新增）、`2,459` 编码、平均旋转层位 `10.93`、`18/18` XAVG、`sumM = 140`，`val32` 理想回放最大差 `6.22e-14`，预计 A800 稳态在线压至 **`~2.55–2.62 s`**。
3. **纯校准敏感度最优整数 Boot 衰减 `boot_atten_mode='xavg_sens'`（`plan.py`、`export/package.py`、`export/gpu.py`）**：
   - R20c 的 BERT `q50p25`（`pow2, cap=0.12`）因固定 `2^k` 对低敏感／常值 Softmax 站过度衰减，在 `q50p25` 更高单次噪声底（`3.5e-6`）下将留出 `rel_L2` 放大至 `4.483e-3`。
   - 新增模型无关、仅用校准样本的 `boot_atten_mode='xavg_sens'`（要求固定 `S40 S2C`、`program-plan` 且提供 `calibration_inputs`；既有 `'pow2'` 与 `'xavg_int'` 保持逐字不变）：
     - 先完成常规 `stage_plan` 选点、全量校准峰值统计与静态周期分析，再在已规划的 `RecordingBackend` DAG 上仅用首条校准样本做确定性有限差分敏感度评估 `collect_boot_sensitivities`（耗时约 `2.6 s`，零留出样本访问），分别测得每个规划 Boot 站对随机噪声与三次项失真的相对输出敏感度 `(J_rand, J_cubic)`；
     - 按闭式解析最优解 $M_i^* = \operatorname{round}\!\left(\left(\frac{\sqrt{2}\, c_3\, J_{\text{cubic}, i}}{\sigma\, J_{\text{rand}, i}}\right)^{1/3}\right)$（`sigma = 3.5e-6, c3 = 7.0e-3`）平衡随机噪声 $M_i \sigma J_{\text{rand}, i}$ 与三次项失真 $c_3 J_{\text{cubic}, i} / M_i^2$，受限于物理安全上限 $c_{\text{safe}} = \max(\text{cap}, 0.50)$、三次项下界 $0.06$、静态周期 `period` 对齐以及规划前层级可行性；
     - Mac 已实测：BERT Layer 0 `q50p25`（`boot_range_cap=0.36, atten_noise_weight=0.05, boot_atten_mode='xavg_sens'`）将 Boot 从 `22` 压至 **`20`**、`rescalec` 降至 **`380`**、`ALAP` 平均旋转层位降至 **`12.36`**、`sumM` 从 `2,776` 压至 **`715`（`-74.2%`）**，Mac `q50p25` 物理噪声仿真预测留出中位 `rel_L2` 从 `4.483e-3` 骤降至 **`~7.08e-4`**（4 条样本全部 `< 9.6e-4`，恢复 **BERT Tier-2 PASS**），同时预计 `direct` 在线降至 **`~2.72–2.80 s`**、`hybrid(2)` 降至 **`~2.98–3.05 s`**。
4. **`CIFAR test:9003`（`val_03`）五遍独立加密复测（同进程共享初始化）**：
   - 在 Arm 3（`resnet20-q50-even30-cyclic-val32`）的单进程共享初始化会话中，将 `--fixtures` 扩展为 `val_00..val_31` 加 `val_03_rep1..val_03_rep4`（共 36 份夹具，额外 GPU 耗时仅约 `10 s`），构成对 `test:9003` 的 **5 遍独立随机加密**检验，验证 R20c 的 `val_03` 异常是否属于低概率 `q50p25 (h=192, K=25)` ModRaise 尾事件，并与 `val32` 正式指标分栏汇总。

---

## 一、允许改动范围与红线

### 允许修改的现有文件（严格限定）

1. `DSL/DSL_agent/scripts/pt_agent/kernels/conv.py`
2. `DSL/DSL_agent/scripts/pt_agent/kernels/multi.py`
3. `DSL/DSL_agent/scripts/pt_agent/lower.py`
4. `DSL/DSL_agent/scripts/pt_agent/export/codegen.py`
5. `DSL/DSL_agent/scripts/pt_agent/export/templates/_package/ops.py`
6. `DSL/DSL_agent/scripts/pt_agent/stage_plan.py`
7. `DSL/DSL_agent/scripts/pt_agent/plan.py`
8. `DSL/DSL_agent/scripts/pt_agent/export/package.py`
9. `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
10. `DSL/DSL_agent/docs/pt_agent/STATUS.md`

### 允许新增的文件

1. `DSL/DSL_agent/scripts/pt_agent/experiments/r20d_cyclic_k1_and_bert_sens_atten_eval.py`
2. `DSL/DSL_agent/scripts/pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py`

### 不可触碰的红线

- 禁止修改 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`poseidon_s2c_plan_runner.cpp`、`kernels/poly.py`、`kernels/pool.py`、`export/poseidon_gpu_boot.py`、`export/poseidon_gpu_scale.py`、`export/templates/trace_model.py` 及任何 `compiler_profiles/` 文件。本轮零二进制重编。
- 禁止修改既有测试（`test_r4_*.py`、`test_r5_*.py`、`test_poseidon_gpu_*.py`、`test_r8e4_*.py`、`test_r19a_*.py`–`test_r19f_*.py`、`test_r20a_*.py`–`test_r20c_*.py`）与既有的 `r19a`–`r20c` 实验脚本。
- 禁止修改冻结权重或 BERT 的冻结 `approximations.json`／`program.ptdsl`；ResNet-20 复用 `r20c` 的确定性 `even_relu_program`（`19× even30, alpha=0.1`），原冻结文件保持原样。
- 禁止修改数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；正式安全准入继续单列报告为 `NOT_MET`。
- 禁止使用随机输入做校准或验证；禁止读取 CIFAR 报告集 `test[0:8000]`、确认集 `test[8000:8999]` 或 SST-2 确认／报告集 `2000..3871`。ResNet-20 仅允许读取 `test-09000.records` 前 32 行（`test[9000:9032]`）。`val32` 若出现任何单图尾事件异常，必须完整保留在官方 32 图统计中，禁止剔除。
- 禁止新建或取消 Slurm 作业、禁止调用 DeepSeek API、禁止安装／下载外部包或数据、禁止修改网络／SSH 配置、禁止执行 `git commit / push / PR`。
- Mac 端单进程内存上限 `≤4 GiB`；结果与证据一律写入 `$PT_RESULTS/r20d/` 与 `$PT_RESULTS/registry.jsonl`。

---

## 二、算法与接口规格

### 2.1 单深度循环页 `k=1` 卷积：`kernels/conv.py`、`kernels/multi.py`、`lower.py`、`export/codegen.py`、`export/templates/_package/ops.py`、`export/package.py`、`export/gpu.py`

1. **`conv2d_mux(b, x, lin: MuxLayout, weight: np.ndarray, *, stride: int, scale: np.ndarray | None = None, shift: np.ndarray | None = None, factorized: bool = False, cyclic: bool = False)`（`kernels/conv.py`）**：
   - 保持既有参数校验、`lout` 构造以及 `cyclic=False`（默认）时的全部行为逐字不变。
   - 当 `cyclic` 为真且同时满足 `stride == 1`、`lin.k == 1`、`lin.p * lin.block == lin.n`、`lout.p * lout.block == lin.n` 与 `lout.block % lin.block == 0` 时，执行单深度循环页快路径：
     - 若 `scale is not None`，将 `scale` 预折入权值：`weight = weight * scale[:, None, None, None]`，`scale = None`；
     - 令 `n, H, W = lin.n, lin.H, lin.W`、`page = H * W`、`p_in = lin.block // page`、`p_out = lout.block // page`、`center = (fh - 1) // 2`；
     - Step 1：按与现有代码相同的方式生成 `fh × fw` 空间平移 `translated = [[x.rotate(W * (i1 - center) + (i2 - center)) for i2 in range(fw)] for i1 in range(fh)]`；
     - 令 `ys = np.arange(H)[:, None]`、`xs = np.arange(W)[None, :]`、`D = None`；
     - 对 `d in range(p_in)`：
       - 令 `step_pages = d - p_in if d > p_in // 2 else d`、`step = step_pages * page`、`inner = None`；
       - 对 `i1 in range(fh)`、`i2 in range(fw)`：
         - 计算有效掩码 `valid = (0 <= ys + (i1 - center)) & (ys + (i1 - center) < H) & (0 <= xs + (i2 - center)) & (xs + (i2 - center) < W)`；
         - 构造 `(p_out, H, W)` 浮点数组 `u_pages = np.zeros((p_out, H, W), dtype=np.float64)`；对每个 `p_src in range(p_out)` 令 `o = (p_src - step_pages) % p_out`、`ci = p_src % p_in`，当 `o < Co and ci < Ci` 且 `weight[o, ci, i1, i2] != 0.0` 时置 `u_pages[p_src] = weight[o, ci, i1, i2] * valid`；
         - 若 `np.any(u_pages)`，令 `u = np.tile(u_pages.reshape(-1), lout.p)` 并累加 `inner = accumulate(inner, translated[i1][i2] * b.const(u))`；
       - 若 `inner is not None`，累加 `D = accumulate(D, inner.rotate(step) if step else inner)`；
     - 若 `D is None`（全零权值退化情形），令 `D = x * b.const(np.zeros(n, dtype=np.float64))`；
     - 跳过 Step 5（全部 `lout.p` 份输出副本已同步写满），仅执行 Step 6 偏置加法（当 `shift is not None and np.any(shift)` 时对 `lout.index_grid()` 写入 `shift`），返回 `D, lout`。
   - 当 `cyclic=True` 但几何条件未命中（如 `lin.k > 1` 或 `stride == 2`）时，自动沿原有 `factorized` 或标准路径执行。
2. **多块包装与 `conv_schedule='factorized_cyclic'` 透传**：
   - `kernels/multi.py`：`conv2d_blocks(b, x, lin, weight, *, stride, scale=None, shift=None, factorized: bool = False, cyclic: bool = False)`，单块直通分支将 `cyclic=cyclic` 透传给 `conv2d_mux`；
   - `lower.py`：`conv_schedule` 允许值扩展为 `("standard", "factorized", "factorized_cyclic")`；当 `conv_schedule in ("factorized", "factorized_cyclic")` 时 `downsample` 与 `mean` 启用 `factorized=True`、`conv2d` 启用 `factorized=True`，且当 `conv_schedule == "factorized_cyclic"` 时 `conv2d` 同步传入 `cyclic=True`；
   - `export/codegen.py`：`conv_schedule` 允许值扩展为 `("standard", "factorized", "factorized_cyclic")`；`conv_schedule in ("factorized", "factorized_cyclic")` 时按既有规则为 `downsample`、`mean`、`conv2d (groups == 1)` 追加 `factorized=True`，`conv_schedule == "factorized_cyclic"` 时对 `conv2d (groups == 1)` 额外追加 `cyclic=True`；
   - `export/templates/_package/ops.py`：`conv2d(..., factorized=False, cyclic=False)` 在调用 `multi.conv2d_blocks` 时透传 `factorized=factorized, cyclic=cyclic`；
   - `export/package.py` 与 `export/gpu.py`：`conv_schedule` 允许值扩展为 `("standard", "factorized", "factorized_cyclic")`，其余行为不变。

### 2.2 惰性重缩放感知 A800 线性层级代价模型：`stage_plan.py`、`plan.py`、`export/package.py`、`export/gpu.py`

1. **`stage_plan.py`**：
   - `Model` 数据类新增字段 `mul_cp_rescale_weight: float = 1.0`；
   - `Model.op_latency` 在 `kind in MUL` 分支改写为：
     ```python
     key = "mul_double" if kind == "mul_cc" else "mul_single"
     rescale_weight = self.mul_cp_rescale_weight if kind == "mul_cp" else 1.0
     return self.table[key][level] + rescale_weight * self.mul_drop(kind) * self.table["rescale_single"][level]
     ```
   - `_stage_rows` 的缓存键 `context` 元组追加 `model.mul_cp_rescale_weight`；
   - `model_for` 的 `latency_model` 允许值扩展为 `("profile", "a800_linear", "a800_linear_lazy")`（其余值抛 `ValueError`）；
   - `"a800_linear"` 与 `"a800_linear_lazy"` 均要求 `s2c` 为真且构建完全相同的线性层级表；`"a800_linear_lazy"` 额外设置 `mul_cp_rescale_weight = 0.15`，`"profile"` 与 `"a800_linear"` 维持 `mul_cp_rescale_weight = 1.0` 逐字不变。
2. **`plan.py`、`export/package.py`、`export/gpu.py`**：
   - 既有 `latency_model` 透传链（含 `_choose_placement` 缓存键与 `_merge`）天然支持 `"a800_linear_lazy"`，无需改写既有默认路径。

### 2.3 纯校准敏感度最优整数 Boot 衰减：`plan.py`、`export/package.py`、`export/gpu.py`

1. **新增确定性辅助函数（`plan.py`）**：
   - `s2c_sensitivity_attenuation(peak: float, cap: float, j_rand: float, j_cubic: float, *, period: int = 1, sigma: float = 3.5e-6, c3: float = 7.0e-3, c_safe_floor: float = 0.50, cubic_floor: float = 0.06, allow_above_one: bool = True) -> tuple[int, int]`：
     - 校验 `peak >= 0`、`0 < cap <= 0.95`、`j_rand >= 0`、`j_cubic >= 0`、`sigma > 0`、`c3 > 0`、`0 < cubic_floor <= c_safe_floor <= 0.95` 均有限且 `period` 为正 2 的幂（否则抛 `ValueError`）；
     - 令 `c_safe = max(cap, c_safe_floor)`，调用 `m_safe, _ = s2c_integer_attenuation(peak, c_safe, period)`；
     - 若 `not allow_above_one`：若 `m_safe > 1` 抛 `PlanError`（层级容不下必需安全衰减），否则返回 `(1, 1)`；
     - 令 `m_hi_raw = max(m_safe, math.ceil(peak / cubic_floor)) if peak > cubic_floor else m_safe`，再按周期向上取整 `m_hi = period * math.ceil(m_hi_raw / period)`；
     - 若 `j_rand > 1e-12 and j_cubic > 0.0`：计算 `m_star = ((math.sqrt(2.0) * c3 * j_cubic) / (sigma * j_rand)) ** (1.0 / 3.0)`、`m_round = max(1, int(round(m_star)))`、`m_opt = min(m_hi, period * math.ceil(m_round / period))`；否则 `m_opt = 1`；
     - 令 `factor = max(m_safe, m_opt)`，校验 `factor <= (1 << 28)`，返回 `(factor, period if factor > 1 else 1)`。
   - `collect_boot_sensitivities(recorded, boot_nodes: list[int], sample0: list[np.ndarray], *, eps: float = 1e-4) -> dict[int, tuple[float, float]]`：
     - 校验 `recorded` 内 `kind == 'bootstrap'` 节点数等于 `len(boot_nodes)`、`len(boot_nodes) == len(set(boot_nodes))` 且 `eps > 0` 有限；
     - 预提取 `recorded.nodes` 的只读数组与常量（`node.data`），顺序求值一次得基准输出向量 `base_vec`（串联全部 `recorded._outputs`）与 `base_norm = float(np.linalg.norm(base_vec))`；
     - 生成固定种子单位高斯槽扰动 `unit = np.random.default_rng(0).standard_normal(recorded.slots)`；
     - 对每个规划 Boot 节点 `(boot_nid, node_key)` 分别执行两次 DAG 求值：一次在 `boot_nid` 输出注入 `+eps * unit` 得 `j_rand = ||vr - base_vec||_2 / (eps * base_norm)`，一次注入 `+eps * (x ** 3)` 得 `j_cubic = ||vc - base_vec||_2 / (eps * base_norm)`（若 `base_norm == 0.0` 则均置 `0.0`）；返回 `{int(node_key): (j_rand, j_cubic)}`。
     - 支持 `RecordingBackend` 全部算子类型：`constant`、`add`、`sub`、`mul`、`negate`、`rotate`（`np.roll(x, -offset)`）与 `bootstrap`。
2. **`plan_program`、`plan_package`、`export_package`、`export/gpu.py` 集成 `boot_atten_mode='xavg_sens'`**：
   - 允许值扩展为 `('pow2', 'xavg_int', 'xavg_sens')`；`'xavg_sens'` 与 `'xavg_int'` 同等要求 `scale_mode == 's2c_v4'` 及 `program.header.placement == 'program-plan'`，且 `'xavg_sens'` 额外要求 `calibration_inputs is not None`（否则抛 `PlanError`）。
   - 在 `plan_program` 中，当 `boot_atten_mode == 'xavg_sens'` 时：
     1. 按 `xavg_int` 同等流程完成 `_choose_placement`、`collect_static_periods`、校准周期校验、`express(..., boot_atten_mode='xavg_int')` 与 `_merge(...)`；
     2. 用 `stage_plan.model_for(profile, boot_range_cap=boot_range_cap, atten_noise_weight=atten_noise_weight, require_stage_cut=False, latency_model=latency_model)` 和 `stage_plan.simulate(inner, {k: set(v) for k, v in placement.refreshed_uses.items()}, model, node_peaks=node_peaks)` 求得各规划 Boot 站的规划前层级 `sim_levels`；
     3. 用 `RecordingBackend(program.header.slots)` 外包 `RefreshBackend(..., policy='plan', plan=plan, on_planned_boot=boot_nodes.append, **levels(profile))` 降低一次 `program`，打包 `calibration_inputs` 的首条样本 `sample0` 并调用 `collect_boot_sensitivities(recorded, boot_nodes, sample0)`；
     4. 令 `min_atten_lvl = model.boot_in_level + model.boot_align_drop`、`cap = plan['levels']['boot_range_cap']`，对每个规划 Boot 站 `node_key in boot_nodes` 计算 `period = int(plan['boot_static_periods'][str(node_key)])`、`allow = sim_levels[node_key] >= min_atten_lvl`，调用 `s2c_sensitivity_attenuation(node_peaks[node_key], cap, j_rand, j_cubic, period=period, allow_above_one=allow)`，重建 `boot_atten_factors`、`boot_atten_k`（`(factor - 1).bit_length()`）、`boot_xavg_p`，写入 `plan['levels']['boot_atten_mode'] = 'xavg_sens'` 与诊断字段 `plan['boot_sensitivities'] = {str(k): {'j_rand': jr, 'j_cubic': jc} for k, (jr, jc) in sorted(sens.items())}`；
     5. 既有 `'pow2'` 与 `'xavg_int'` 路径零改动。

---

## 三、实验脚本与验收流程：`experiments/r20d_cyclic_k1_and_bert_sens_atten_eval.py`

提供 `--stage {mac, stage, a800}` 与 `--component {bert-layer0, resnet20}`（Mac-only 模块如 `cheb_fit_even_relu`、`repack_program`、`even_relu_program` 一律在对应函数内按需延迟导入，确保远端 `--stage a800` 独立无报错运行）。

三个 Arm 命名常量：
- `BERT_Q50_SENS_HYBRID2 = 'bert-layer0-q50-sens-hybrid2'`
- `BERT_Q50_SENS_DIRECT = 'bert-layer0-q50-sens-direct'`
- `RESNET_EVEN30_CYCLIC_VAL32 = 'resnet20-q50-even30-cyclic-val32'`

ResNet-20 的 5 遍复测附加夹具标签：
- `VAL03_EXTRA_TAGS = ('val_03_rep1', 'val_03_rep2', 'val_03_rep3', 'val_03_rep4')`（与 `val_03` 共同组成 `VAL03_FIVE_PASS_TAGS`，全部对应 `CIFAR test:9003`）。

### 3.1 `--stage mac`（Mac 离线验证与样本构造）

#### 组件 A：`--component bert-layer0`

1. 以冻结 BERT Layer 0 程序与近似表调用 `repack_program(..., scale_mode='s2c_q50p25', token_layout='multi_token', conv_schedule='standard', boot_atten_mode='xavg_sens', calibration_inputs=calibration, boot_range_cap=0.36, atten_noise_weight=0.05, latency_model='profile')`。
2. 核验 4 条冻结样本（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long`）与 R19d／R20b 一致，分别以 `--s2c-lazy-rescale --s2c-alap-levels` 发射两份轨迹：
   - **Arm 1 (`bert-layer0-q50-sens-hybrid2`)**：`--rotation-policy hybrid --rotation-min-uses 2`；
   - **Arm 2 (`bert-layer0-q50-sens-direct`)**：`--rotation-policy direct`。
3. 对 4 条冻结样本及 24 条校准样本运行 `_replay_trace`，核验理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0`、24 条校准样本峰值均 `≤ 0.505`、4 条冻结样本峰值均 `≤ 0.65`。

#### 组件 B：`--component resnet20`

1. 复用 `r20c` 的确定性 `even_relu_program`（全部 19 层 ReLU 统一为对称 `[-B, B]` 的 `cheb_fit_even_relu(30, B, alpha=0.1)`）。
2. 调用 `repack_program(..., scale_mode='s2c_q50p25', token_layout='token', conv_schedule='factorized_cyclic', boot_atten_mode='xavg_int', calibration_inputs=calibration, boot_range_cap=0.12, atten_noise_weight=0.05, latency_model='a800_linear_lazy')`，以 `--s2c-lazy-rescale --s2c-alap-levels --rotation-policy direct` 发射 `resnet20-q50-even30-cyclic-val32`。
3. 核验仅读取 `test-09000.records` 前 32 行（索引严格等于 `9000..9031`），复核冻结校准输入峰值 `≤ 0.162`，顺序（`batch=1` 逐张释放，保持 RSS `< 2.0 GiB`）构造 `val_00`..`val_31` 32 份标准 S2C 夹具（`format_version=1`、`tolerances={'atol': 1e-5, 'rtol': 1e-4}`）：每张图以导出包 `NumpyBackend(32768, batch=1)` 计算独立 32,768 槽参考输出 `ref_slots`，核验 `_replay_trace` 与 `ref_slots` 最大差 `≤ 1e-12`、`sites_over_0p90 == 0`，记录 `label`、`approx_predicted_class`、`exact_predicted_class` 与 `approx_logit_margin`。

#### Mac 放行线（全部满足输出 `R20D_MAC_PASS`，否则停机报 `R20D_BLOCKED_MAC_GATE`）

- **Arm 1 (`bert-layer0-q50-sens-hybrid2`)**：
  - `boots == 20`、`ops['rescalec'] == 380`、`ops['rotatec'] == 1210`、`rotation_summary['distinct_offsets'] == 81`、`rotation_summary['rotation_min_uses'] == 2`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 13.0`（较下压前下降 `≥ 8.0` 层）、`sumM <= 800`；
  - 4 条冻结样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0`、校准峰值 `≤ 0.505`、留出峰值 `≤ 0.65`。
- **Arm 2 (`bert-layer0-q50-sens-direct`)**：
  - `boots == 20`、`ops['rescalec'] == 380`、`ops['rotatec'] == 986`、`rotation_summary['distinct_offsets'] == 177`；
  - `s2c_alap_summary['avg_rotate_level_after'] <= 13.0`、`sumM <= 800`；
  - 4 条冻结样本与 24 条校准样本理想回放误差均 `≤ 1e-12`、`sites_over_0p90 == 0`、校准峰值 `≤ 0.505`、留出峰值 `≤ 0.65`。
- **Arm 3 (`resnet20-q50-even30-cyclic-val32`)**：
  - 图结构放行：`boots == 18`、`ops['mulcc'] == 152`、`ops['rescalec'] == 420`、`ops['rotatec'] == 995`、`rotation_summary['distinct_offsets'] == 76`、`s2c_alap_summary['emitted_encodes'] <= 2500`、`s2c_alap_summary['avg_rotate_level_after'] <= 11.5`、全部 18 站启用 `XAVG`（`18/18`）、`sumM <= 160`；
  - 留出 `val32` 放行：32 条样本索引严格等于 `9000..9031`、校准峰值 `≤ 0.162`、全部 32 图独立理想回放差 `≤ 1e-12`、全部 `32 × 18 = 576` 次 Boot 评估满足 `sites_over_0p90 == 0` 且 `max_heldout_boot_peak <= 0.25`、`val32` 近似明文 Top-1 为 `32/32`。

### 3.2 `--stage stage`（上卡打包）

校验 `mac-summary.json` 为 `R20D_MAC_PASS`，将三个 Arm 打包至 `$PT_RESULTS/r20d/stage/`（`selection.json` 同时嵌入 R20b／R20c 历史 A800 汇总用于对照表）。

### 3.3 `--stage a800`（现有健康 A800 作业 `5475094` / `gpu2` 真密文实测）

- 运行前严格复核：`SLURM_JOB_ID == '5475094'`、节点 `gpu2`、UUID `GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e`、显存空闲 `≥ 40,960 MiB`、暂存盘剩余 `≥ 4 GiB`、既有 `poseidon_s2c_plan_runner` 与 `hecate-opt` 可直接执行（零重编）。不满足即停机报 `R20D_BLOCKED_A800_JOB`，禁止新建或取消任何 Slurm 作业。
- 执行顺序（每 Arm 间调用 `_settle_gpu`，均执行 `hecate-opt` 编译加 `audit_plan` 与 `audit_runtime_plan_only` 双审计，均记录 `compile_and_audit_wall_s`，**三档统一使用 `--s2c-profile s2c-first-degree59-da2-q50p25`**）：
  1. **Arm 1 (`bert-layer0-q50-sens-hybrid2`)**：`--rotation-limit 81`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  2. **Arm 2 (`bert-layer0-q50-sens-direct`)**：`--rotation-limit 177`、`--fixtures cal_0.json,heldout_short.json,heldout_mid.json,heldout_long.json` 四样本共享初始化实测；
  3. **Arm 3 (`resnet20-q50-even30-cyclic-val32`)**：`--rotation-limit 76`、`--fixtures val_00.json,...,val_31.json,val_03_rep1.json,val_03_rep2.json,val_03_rep3.json,val_03_rep4.json` 共 36 份夹具单进程共享初始化实测（其中 `val_03_rep1..val_03_rep4` 为 `val_03.json` 副本，由运行器逐遍独立重加密并分别输出 `report.json`、`decoded.json`、`runtime-trace.csv`）。
- **逐遍核验（全部 44 次真密文运行、总计 `80 + 80 + 648 = 808` 次原生 GPU Boot）**：
  - 每次运行均须通过 `stage == 'complete'`、`host_boot_instructions == 0`、`real_ternary_secret == 'PASS'`、精确 Q/P 素数匹配、`native_boot_instructions` 匹配编译站点数、逐站 `runtime-trace` Boot 匹配及同 Arm 共享初始化一致性；
  - Arm 3 将 `val_00..val_31` 汇总为官方 `val32` 指标（`summary`），同时将 `val_03` + `val_03_rep1..val_03_rep4` 独立汇总为 `val03_five_pass`（逐遍记录 `ciphertext_predicted_class`、`rel_L2`、`max_abs_real`、`max_abs_imag`、`clean_pass` 及 5 遍通过数）。
- **阶段判定**：
  - 全部 3 个 Arm（44 次真密文解码、808 次原生 GPU Boot）通过双审计与逐站核验，且同时满足：
    - **Arm 1 (`bert-layer0-q50-sens-hybrid2`)**：`native_boot_instructions == 20`、`rotation_keys == 81`、`key_generation_ms <= 65000.0`、4 样本 `online_execution_ms` 中位数 `<= 3080.0`、**BERT Tier-2 PASS**（3 条留出样本实部 `rel_L2` 中位数 `<= 1.0e-3` 且填充槽最大绝对误差 `<= 1.0e-6`）；
    - **Arm 2 (`bert-layer0-q50-sens-direct`)**：`native_boot_instructions == 20`、`rotation_keys == 177`、`allocated_peak_bytes <= 60 * 1024**3`、4 样本 `online_execution_ms` 中位数 `<= 2800.0`、**BERT Tier-2 PASS**、4 样本 `max_abs_imag <= 2.0e-4`；
    - **Arm 3 (`resnet20-q50-even30-cyclic-val32`)**：全部 36 遍 `native_boot_instructions == 18` 与 `rotation_keys == 76`、`encode_submission_ms <= 115000.0`、官方 `val32` 稳态 31 图 `online_execution_ms` 中位数 `<= 2650.0`、32 图明密文一致率 `>= 31/32`、32 图密态 Top-1 准确率 `>= 31/32`、32 图 `rel_L2` 中位数 `<= 6.5e-4`、32 图 `rel_L2` 最大值 `<= 1.2e-3`、32 图 `max_abs_imag` 最大值 `<= 1.0e-5`、且 `val03_five_pass` 至少 `4/5` 遍满足 `ciphertext_predicted_class == 3`、`rel_L2 <= 1.2e-3` 与 `max_abs_imag <= 1.0e-5`；
    判定为 **`R20D_FULL_PASS`**；
  - 若全部 3 个 Arm 完成双审计与 44 遍真密文解码但任一性能或精度指标未达标，判定为 **`R20D_A800_COMPLETE_PARTIAL`**；
  - 写出 `$PT_RESULTS/r20d/a800-summary.json`（含 BERT R20b/R20c/R20d 与 ResNet-20 R20b/R20c/R20d 对照表及 `val03_five_pass` 明细），追加 `$PT_RESULTS/registry.jsonl`，并原地更新 `STATUS.md`。

---

## 四、测试与验收清单

### 4.1 本轮新增单测：`pt_agent/tests/test_r20d_cyclic_k1_and_sens_atten.py`

- **T1 (`test_t1_cyclic_k1_conv_equivalence_and_counts`)**：
  - 对 ResNet-20 的 Stem `(32768, 3, 16, 32, 32, k=1, stride=1)` 与 Layer 1 `(32768, 16, 16, 32, 32, k=1, stride=1)` 核验 `conv2d_mux(..., factorized=True, cyclic=True)` 与标准 `conv2d_mux(..., factorized=False)` 理想全槽差 `≤ 1e-12`（含非零 `scale` 与 `shift` 以及全零权值退化情形），且 `CountBackend` 计数精确达到：Stem 旋转 `11` 次、Layer 1 旋转 `23` 次、两者乘法深度均为 `1`（旧 `factorized=True, cyclic=False` 保持 `21` 与 `42` 次、深度 `2`）；
  - 核验 `k=2` 或 `stride=2` 传入 `cyclic=True` 时无缝回退至 `factorized` 路径且全槽差 `≤ 1e-12`。
- **T2 (`test_t2_a800_linear_lazy_and_cyclic_repack_audit`)**：
  - 核验 `stage_plan.model_for('poseidon_gpu32768_s2c_q50p25', latency_model='a800_linear_lazy')` 具有 `mul_cp_rescale_weight == 0.15`，且 `a800_linear` 与 `profile` 维持 `1.0`；非 S2C 配置传入 `a800_linear_lazy` 抛 `ValueError`；
  - 在小型 2 层 `even30` CNN 上调用 `repack_program(..., scale_mode='s2c_q50p25', conv_schedule='factorized_cyclic', boot_atten_mode='xavg_int', latency_model='a800_linear_lazy')` 并经 `trace_model.py --s2c-lazy-rescale --s2c-alap-levels` 导出，核验独立理想回放差 `≤ 1e-12` 且通过 `audit_plan` 与 `audit_runtime_plan_only` 双审计。
- **T3 (`test_t3_xavg_sens_closed_form_and_repack_audit`)**：
  - 核验 `s2c_sensitivity_attenuation`：高 `J_rand` 低 `J_cubic` 站返回最小安全因子 `m_safe`（如 `peak=1.0, cap=0.36, j_rand=15.0, j_cubic=0.0 -> (2, 1)`），高 `J_cubic` 站增大 `M` 并遵守三次项下界 `0.06` 与周期 `period > 1` 整除约束，`allow_above_one=False` 且 `m_safe == 1` 返回 `(1, 1)`，`allow_above_one=False` 且 `m_safe > 1` 抛 `PlanError`；
  - 在小型 2 层 CNN 上调用 `repack_program(..., scale_mode='s2c_q50p25', conv_schedule='factorized_cyclic', boot_atten_mode='xavg_sens', boot_range_cap=0.36, atten_noise_weight=0.05, calibration_inputs=sample)`，核验 `refresh_plan.json` 写出 `boot_atten_mode == 'xavg_sens'`、`boot_sensitivities` 非空、`calibration_inputs=None` 抛 `PlanError`，导出轨迹理想回放差 `≤ 1e-12` 且通过双审计。
- **T4 (`test_t4_r20d_split_guard_val03_five_pass_and_gate_logic`)**：
  - 核验 `r20d` 留出集分片校验拒绝任何 `< 9000` 的 CIFAR 索引及非 `test-09000.records` 分片；
  - 核验 Mac 放行线、`val03_five_pass` 聚合（5 遍中 `4/5` 通过放行、`3/5` 阻断）、`R20D_FULL_PASS` vs `R20D_A800_COMPLETE_PARTIAL` 判定及 `formal_security == 'NOT_MET'`。

### 4.2 必跑测试与执行命令

1. 本轮单测：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -m unittest discover -s pt_agent/tests -p 'test_r20d_*.py' -v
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
     pt_agent/tests/test_r20b_bert_hybrid_and_val32.py \
     pt_agent/tests/test_r20c_even_relu_bsgs_a800_plan.py -v
   ```
3. Mac 离线预检与打包：
   ```bash
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20d_cyclic_k1_and_bert_sens_atten_eval \
     --stage mac --output "$PT_RESULTS/r20d"
   cd DSL/DSL_agent/scripts && python3 -B -m pt_agent.experiments.r20d_cyclic_k1_and_bert_sens_atten_eval \
     --stage stage --output "$PT_RESULTS/r20d" --mac-summary "$PT_RESULTS/r20d/mac-summary.json"
   ```
4. A800 真密文三档实测（仅在 `R20D_MAC_PASS` 后，上传 `stage/` 到既有健康作业 `5475094` / `gpu2`，复用既有 `hecate-opt` 与 `poseidon_s2c_plan_runner`，零重编）：
   ```bash
   python3 -B -m pt_agent.experiments.r20d_cyclic_k1_and_bert_sens_atten_eval \
     --stage a800 --root "$REMOTE_R20D_ROOT" --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b
   ```
5. 代码卫生与状态更新：
   - 运行 `git diff --check`。
   - 回传结果到 `$PT_RESULTS/r20d/`，追加 `$PT_RESULTS/registry.jsonl`，按模板原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`。

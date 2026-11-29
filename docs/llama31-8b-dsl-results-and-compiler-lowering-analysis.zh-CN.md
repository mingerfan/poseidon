# LLaMA-3.1-8B 完整 32 层 V8 DSL 密文推理结果、延迟分析与 C++ 编译器下降难点

> **日期**：2026-11-29  
> **分支**：`framework`  
> **对应代码**：`bench/dsl/llama/llama_dsl.py`、`bench/dsl/llama/dsl_nonlinear.hpp`、`bench/dsl/llama/llama_dsl_runner.cpp`、`bench/manual/llama/source_fast_boot.hpp`、`bench/manual/llama/fast_linear_gpu.cu`

---

## 1. 测试配置与计时口径

- **目标模型**：完整 32 层 Meta-Llama-3.1-8B（`hidden=4096`, `heads=32`, `kv_heads=8`, `intermediate=14336`, BF16 线性权重 + FP32 Norm 权重）。
- **CKKS 参数**：多项式次数 $N = 65536$（32,768 复数槽，布局 128 tokens × 256 slots/tile），物理模数链 `Q49/P25`（来自 `r20_fixture.txt` 剔除第 8 号素数，`q[0..7]` 为 32-bit、`q[8..26]` 为 30-bit），启用按 Q 分段的单 Digit `special-P` 密钥带（`LLAMA_FAST_HIGH_Q_LINEAR=1`）。
- **硬件与执行路径**：单卡 NVIDIA A800 80GB PCIe；所有测试均经 `llama_dsl.py` 生成纯 SSA V8 `RuntimePlan`（`format_version = 8`，使用 `ValueKind::Buffer` 与显式 `Release`），通过 `fhegpu::PlanVerifier` 校验后由 `fhegpu::SequentialRuntime` 真实端到端密文执行。
- **计时口径**：本文重点报告**纯在线密文执行耗时 (`online_execution_seconds`)**，严格不包含运行前的上下文/密钥初始化、BF16 权重加载与输入加密时间；完整运行均关闭逐算子同步计时（`--stage-timing 0`）与中途解密诊断。
- **精度基准**：与真实 HuggingFace Meta-Llama-3.1-8B FP32 逐层参考以及最终 RMSNorm + `lm_head`（128,256 词表）logits 对比。主评测 Prompt（`embeddings.bin`，有效长度 38 tokens）：
  > `Choose A, B, C or D\nWhat particle has a negative charge?\nA) Proton\nB) Neutron\nC) Electron\nD) Photon\nAnswer: `

---

## 2. 完整 32 层真实密文推理最终结果（V6: `dsl_fast_v6_31L_opt`）

### 2.1 在线延迟与资源占用

| 指标 | 实测结果（A800 单卡） | 说明 |
|---|---:|---|
| **32 层纯在线推理总耗时 (`online_execution_seconds`)** | **`389.24 s`**（6 分 29 秒） | `runtime_wall_seconds = 389.25 s`，封装额外开销仅 `5.8 ms` |
| **平均单层在线延迟** | **`12.16 s / layer`** | 较 Cerium 手写估算（`~21.15 s/L`, `~677 s`）加速 **`1.74×`** |
| `L00–L30`（31 层 0-Boot SiLU）单层耗时 | `11.81 – 12.23 s` | `0B_deg30` (23 层) ~`11.98s`、`0B_deg46` (5 层) ~`12.15s`、`0B_deg62` (3 层) ~`12.22s` |
| `L31`（1 层 `1B_cerium` SiLU）单层耗时 | `15.89 s` | 仅最后一层保留 Cerium 1-Boot 三段式 sign SiLU |
| **32 层总 Bootstrap 次数** | **`2,332`**（`2,304 primary + 28 SiLU`） | 平均 **`72.88 Boots/层`**，较 Cerium（`4,736` / `148/层`）减少 **`2.03×`**（省 2,404 次 Boot） |
| **GPU 峰值显存（RMM Peak）** | **`39.34 GB`** | 14 GB BF16 权重驻留 Host，GPU 仅流式驻留当前活跃层（436 MB） |
| **V8 `RuntimePlan` 规模** | `14,806` values / `29,562` ops | `peak_live_values = 146`，100% 通过 `PlanVerifier` |

### 2.2 完整 32 层真实密文精度（对比 Exact HuggingFace FP32）

| 评估维度 | **V6 32 层真实密文（A800）** | Exact HF FP32 | Cerium 32 层明文模拟（无 CKKS 噪声） |
|---|---:|---:|---:|
| **Block 32 隐状态 Cosine（全 38 tokens）** | **`0.992279`** | `1.000000` | `0.98049` |
| Block 32 隐状态 Cosine（`token_0` / `tok_1..37`） | `0.996579` / `0.991875` | `1.000000` | — |
| **Block 32 隐状态 RMSE（全 38 / `tok_1..37`）** | **`0.16042`** / **`0.15840`** | `0.00000` | `0.258` |
| **Pad Token 残留（`tok 38..127`，32 层后）** | **`pad_max = 0.00041`, `pad_rms = 7e-6`** | `0.0` | — |
| **LM-Head Logit Cosine（均值 / 末 token）** | **`0.994875`** / **`0.999762`** | `1.000000` | `0.98864` |
| LM-Head Logit RMSE / 最小单 token Cosine | `0.27584` / `0.93106` | `0.0` / `1.0` | — |
| **Top-1 一致率（38 tokens）** | **`97.37%` (37 / 38)** | `100.0%` | `97.4%` |
| **Top-5 一致率（38 tokens）** | **`100.00%` (38 / 38)** | `100.0%` | `100.0%` |
| **Perplexity (PPL)** | **`6.6455`**（`Δ = +0.3336`） | `6.3119` | `6.803`（`Δ = +0.491`） |

- **末 Token Top-5 预测对比**（排序 5/5 完全一致，logit 绝对偏差仅 `0.00–0.04`）：
  - **Exact HF FP32**：`[('\xa0C', 19.74), (' C', 18.79), ('3', 17.65), ('\xa0', 17.61), ('\xa0D', 16.73)]`
  - **V6 32 层真实密文**：`[('\xa0C', 19.78), (' C', 18.83), ('3', 17.68), ('\xa0', 17.61), ('\xa0D', 16.70)]`（正确预测答案 `C` / Electron）
- **逐块加密精度曲线（V6 带 watch 实测）**：
  - `Block  1`: `cos_all = 0.9999966`, `cos_rest = 0.9999850`, `rmse = 0.000092`
  - `Block  4`: `cos_all = 0.9999992`, `cos_rest = 0.9994908`, `rmse = 0.001619`
  - `Block  8`: `cos_all = 0.9999969`, `cos_rest = 0.9995772`, `rmse = 0.003137`
  - `Block 16`: `cos_all = 0.9999855`, `cos_rest = 0.9997247`, `rmse = 0.006889`
  - `Block 24`: `cos_all = 0.9999705`, `cos_rest = 0.9998070`, `rmse = 0.010179`
  - `Block 32`: `cos_all = 0.9923269`, `cos_rest = 0.9919268`, `rmse = 0.159955`
- **零噪声对比与未见 Prompt 泛化**：
  - 在 `embeddings.bin` 上，V6 真实密文结果（`cos = 0.99228, PPL = 6.6455`）几乎与零噪声 PyTorch 模拟（`cos = 0.99255, PPL = 6.6455`）重合，说明 30-bit 0-Boot Cheb30/46/62 带来的 CKKS 量化噪声几乎可以忽略。
  - 在 4 条未见 Held-Out Prompt（广义相对论、同态加密科普、地理问答、Python 代码）上的 32 层明文泛化校验：`Exact BF16 PPL = 3.1619` vs `V6 (31/32 0-Boot) PPL = 3.2748`（`Δ = +0.113`），`logit_cos = 0.99202`，`Top-1 = 98.0%`，`Top-5 = 100.0%`。

---

## 3. 迭代优化历程与延迟分解（Cerium → V4 → V5 → V6）

### 3.1 完整 32 层迭代对比

| 版本 | 32 层纯在线耗时 | 总 Boots | Peak VRAM | Block 32 `h_cos` / `RMSE` | `logit_cos` | Top-1 / Top-5 | PPL (`HF=6.3119`) | 核心演进 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Cerium 估算基线 | `~677 s` (`21.15s/L`) | `4,736` | — | `0.9805` / `0.258` *(明文)* | `0.9886` *(明文)* | `97.4%` / `100%` | `6.803` *(明文)* | 148 Boots/层（96 Softmax + 24 RMS + 28 SiLU） |
| **V4** (`v4_72boot`) | `449.18 s` | `2,556` | `41.60 GB` | `0.9272` / `0.5038` | `0.9425` | `92.1%` / `100%` | `7.2758` | 8-lane `g3→g3→f3` 3-Boot Max + 0-Boot `inv_sqrt2` + 23 层 0-Boot 偶次 Cheb30 |
| **V5** (`v5_72boot_60b`) | `~422.8 s` *(去 diag)* | `2,556` | `42.45 GB` | `0.9316` / `0.4846` | `0.9432` | `92.1%` / `100%` | `7.1514` | 周期化 `inv_div` RMSNorm (`-42s`) + 紧凑 `[0,75]` `inv_sqrt2` + 60-bit 0-Boot SiLU |
| **V5** (`v5_72boot_30b`) | `~408.1 s` *(去 diag)* | `2,556` | `40.60 GB` | `0.9316` / `0.4849` | `0.9432` | `92.1%` / `100%` | `7.1483` | 证实 30-bit (`d=1`) 0-Boot SiLU 与 60-bit 精度几乎一致，再省 `15s` 与 `1.85 GB` |
| **V6** (`v6_31L_opt`) | **`389.24 s`** | **`2,332`** | **`39.34 GB`** | **`0.9923` / `0.1604`** | **`0.9949`** | **`97.4%` / `100%`** | **`6.6455`** | 修复 `deg-46` BSGS 树对齐 bug + Pad 域稳定化 + 31/32 层 0-Boot + `linear_up` 降 `Q13(P14)` |

### 3.2 算子阶段延迟分解（以 V5 实测 `--stage-timing 1` 为基准并标注 V6 变化）

| 阶段 / 算子 | V5 32 层累计 GPU 耗时 | 占比 | V6 优化与实测变化 |
|---|---:|---:|---|
| `llama.softmax_batch_dsl` (8-wide, 48 Boots/L) | `157.61 s` | 38.6% | 保持 8-wide（贴合 `kMaxElementwisePairPtrs/2 = 8` 硬件批核上限），`~4.93 s/L` |
| `llama.boot_pair` (RMS 输入刷新, 16 Boots/L) | `35.58 s` | 8.7% | 保持 512 次物理 Boot（~`69.5 ms/Boot`） |
| `llama.qk_pair` | `33.27 s` | 8.2% | 保持 `work_q = 10` |
| `linear_gate` (`4096→14336`) | `31.05 s` | 7.6% | 23 层 `deg-30` 由 `Q19 → Q18`（单层 `1.048s → 1.001s`） |
| `linear_up` (`4096→14336`) | `29.09 s` | 7.1% | **V8 `mod_switch` 降至 `Q13 (P14)`，单层 `0.982s → 0.710s`（31 层共省 ~`8.4s`）** |
| `llama.av_four` | `28.94 s` | 7.1% | 保持 `p_q = 10`, `V@Q12` |
| `llama.swiglu_batch_dsl` + `swiglu_pair_dsl` | `22.21 + 13.21 = 35.42 s` | 8.7% | **`L17/20/26–28` 转 `0B_deg46` (`0.42s/L`)、`L01/29/30` 转 `0B_deg62` (`0.50s/L`)，仅 `L31` 留 `1B_cerium`，共省 224 次 Boot（~`16–18s`）** |
| `linear_q` / `linear_k` / `linear_v` / `linear_o` / `linear_down` | `34.23 s` | 8.4% | 共享 Q/K/V baby steps；BF16 GPU 即时编码 |
| `attn_rms_after_boot` + `ffn_rms_after_boot` | `22.72 s` | 5.6% | V5 周期化 `inv_div` 外提已从 `64.2s` 压至 `22.7s`（省 `42s`）；V6 增加 pad 钳位几乎零开销 |

### 3.3 关键精度与稳定性根因修复记录

1. **非平衡 BSGS 树等 Q 异 Scale 导致 `rs=0` 低尺度取整（根治 V4/V5 L17–L31 精度骤降）**：
   - 在 `deg-46` 偶次切比雪夫树（`len=24`, `baby_max=4`）的根节点 `m=16` 处，左子树（深度 2，`m=8→4`）与右子树乘 `w_16`（深度 1，`m=4` 再乘 `w_16`）恰好同时落到 `Q=14`，但实际 scale 不同（`1.93e18` vs `2.71e18`）。旧代码落入 `else` 分支执行了 `rs=0`、`enc_scale = 1.4051`，导致 `1.0` 被整数取整为 `1`，使全部 6 个 `deg-46` 层的偶次 SiLU 子树被错误缩放为 `0.7117×`，直接把 Block 32 `h_cos` 从 `0.9923` 拖垮到 `0.9316`。
   - 修复：在 `dsl_nonlinear.hpp` 的 `eval_cheb_tree_batch` 与 `eval_cheb_tree_pair` 中禁止低 scale `rs=0`，等 Q 异 scale 时对左右操作数统一做 1-prime rescale 对齐到 `out_scale`。
2. **RMSNorm 周期化 `inv_div` 外提（`-42 s`）**：
   - Layers `2..28` 中 `divisor_t0 = 2.0 != divisor_rest = 0.01`，原先在 16 个 `gamma` tile 循环内乘 `inv_div` 破坏了 256-周期性，触发 864 次单线程 65536-poly CPU FFT 编码（约 50 ms/次）。将 `inv_div` 提前一次乘到标量向量的 `y` 上（跨层命中缓存），使全部 16 个 `gamma` tile 保持纯 256-周期并走 0.1 ms GPU 编码器。
3. **Pad Token RMSNorm 数值稳定性修复（消除随机种子溢出）与流同步安全**：
   - 零填充 token（`tok >= 38`）在 RMSNorm 中 `var ≈ 1e-5`、`mean ≈ 1e-3`（L29–31 上仅 `5e-6`），在随机 RLWE 噪声下可能偏小或变负，使第 9 步牛顿迭代 `y9` 放大到 `31..70+` 并越过 `r8192` Boot 动态范围，进而经 `Q@K^T` 与 `max` 污染有效 token。
   - 修复：在 `rms_norm_after_boot_dsl` 中将 pad 槽位的 `selector` 置 0、将 `mean[pad]` 显式钳位为 `1.0`（使牛顿 `y` 恒稳定在 `1.0`），并将 `inv_div[pad]` 置 0 清零每层 RMSNorm 输出（32 层后 `pad_rms = 7e-6`）；同时在 `llama_dsl_runner.cpp` 释放活跃层 GPU BF16 权重前显式 `drain()` 保证异步流安全。

---

## 4. Python 下降脚本的职责边界

当前方案由 **Python 下降前端 (`bench/dsl/llama/llama_dsl.py`)** 与 **C++ 宏算子/执行器 (`dsl_nonlinear.hpp` + `llama_dsl_runner.cpp` + `source_fast_boot.hpp`)** 协同完成：

### 4.1 Python 下降脚本（`llama_dsl.py`）实际完成的工作
1. **数据驱动的逐层非线性分派**：加载 `calibration_32L_v3.json`，根据每层 `calib_gate_max × 1.8` 自动分配 `0B_deg30` / `0B_deg46` / `0B_deg62` / `1B_cerium` 以及逐层 RMSNorm `divisor`。
2. **多项式拟合与 BSGS 递归树综合**：拟合偶次切比雪夫系数 $\mathrm{SiLU}(x) - 0.5x = P_{\text{even}}(T_2(x/M))$，并递归执行 `cheb_split` + `build_cheb_bsgs_tree(baby_max=4)` 导出至 `llama-manifest.json`。
3. **显式物理 Q-Level 规划与非对称分支降级**：规划每层 `attn_rms (Q14)`、`ffn_rms (Q18/19/14)` 输出水位，在 `linear_up` 路径显式插入标准 V8 `mod_switch` 降至 `Q13 (P14)`，残差显式插入 `mod_switch + add_cc`。
4. **纯 SSA `ValueKind::Buffer` 降级与活跃性释放**：用 `Buffer` + `llama.extract_tile` 表达所有多输出算子，并通过精确 `last_use` 分析插入 `release` 指令（`peak_live_values = 146`）。
5. **批宽/打包形态绑定与任务语义下传**：绑定 2-lane `boot_pair`、8-lane Softmax/SiLU、4-head `av_four`，并下传 `valid_tokens`。
6. **参数链裁剪与 V8 产物生成**：生成 `operator-spec.json`、`model.runtime-plan.json` 与 `llama-manifest.json`。

### 4.2 仍封装在 `ApiCall` 背后 C++ 宏算子中的关键优化
- `dsl_nonlinear.hpp`：混合精度 `d=1` (30-bit) / `d=2` (60-bit) rescale、两轮合一次 Boot 的 3-stage `g3→g3→f3` max-tree、`v=sum/64` 无 Boot 逆平方根、周期化 `inv_div` 外提、pad 钳位与非平衡树双边 `rs=1` 对齐。
- `source_fast_boot.hpp`：按 Q 分段的单 Digit `special-P` 密钥带（`P6 / P11 / P14 / P16 / P19`）与 `r8192 / r65536` 实虚双路打包 Boot。
- `llama_dsl_runner.cpp` / `source_fast_linear.hpp`：BF16 逐层流式上传、零拷贝别名指针保持 baby-step 复用、GPU 周期明文即时编码。

---

## 5. 将上述优化通用化迁入 C++ 编译器的难点与问题

核对本仓库现有 C++ 编译器源码（`third_party/ckks-runtime/third_party/dacapo`，含 `EarthDialect.cpp`、`MaterializePhysicalLevels.cpp`、`ScaleAlignmentPlanning.cpp`、`RegionalScalePlanning.cpp`、`DaCapoPlanner.cpp`）与运行时契约（`third_party/ckks-runtime/runtime/plan.hpp`）后，迁移至通用编译器 Pass 面临以下 **8 个核心难点**：

### 5.1 已有基础与缺口：任意位宽模数链已具备，但缺“算子/子图级可变精度下限”
- **已有基础（重要纠偏）**：在 `rescale_mode = "native"` 下，C++ 编译器**已经原生支持任意位宽的非等宽真实素数链 `ModulusChain`**（`EarthDialect.cpp` 按真实 $\log_2(q_i)$ 推导 `actualScale`；`MaterializePhysicalLevels.cpp` 支持任意 `[1,64]` 位宽校验与 Boot 输入对齐；`ScaleAlignmentPlanning.cpp` 已具备 `absorb-mulcp` / `goodUnit` / `unit-rescale` 精确对齐规划；`RegionalScalePlanning.cpp` 已能做多步 `at-q` rescale 束搜索）。此前仅部分外层脚本（如 `scripts/qwen3_dsl/compile_plans.py`）对旧 threshold 路径额外限制了等宽素数。
- **真正难点**：
  1. **全局单一 `floor` (`--waterline`) 限制**：`RegionalScalePlanning.cpp`（`legal()` 与明文编码校验）以及 `MaterializePhysicalLevels.cpp` 对整张函数强制执行单一全局下限 `floor`（例如 `40`）。而 V6 省掉一半 Boot 的关键在于**主干保 `40-bit`、RMSNorm/Newton/f3 抬到 `60-bit (d=2)`、同时允许 0-Boot Cheb SiLU 与 Softmax `g3` 局部跌破 `40-bit` 降到单素数 `~30-bit (d=1)`（甚至 `20-bit` 明文缩放）**。若全局 `floor=40`，`RegionalScalePlanning` 会直接拒绝所有 `d=1` 状态并被迫插 Boot；若全局 `floor=30`，又会牺牲关键算子精度。
  2. **离散固定候选集与搜索规模上限**：`RegionalScalePlanning` 仅围绕单一 `floor` 枚举离散目标，且受限于 `maxNodes = 64, maxDepth = 6, beamWidth = 32`；像 `y3_scale = sqrt(p11 * p12)`（平方+单素数 rescale 精确落到 `p11`）和精确整数缩放 `1/64 * 64` 这类由下游素数反推的符号约束难以在当前固定候选集中自动发现。

### 5.2 依赖运行时数值分布的算法综合与 Pad 域安全分析
- 静态计算图不含激活值域，但 V6 依赖逐层校准区间 `[-M, M]` 决定多项式阶数（30/46/62 vs 分段 `sign`）、RMSNorm `divisor` 与 Softmax 收敛域 `[0, 75]`；多项式一旦越界即呈指数爆炸。
- 通用编译器需引入 **PGO Range/Interval Annotation IR** 驱动非线性近似综合，同时需要 **Valid/Pad 槽位域分析（Mask-Domain Analysis）**，自动识别 pad 槽位在非线性（如 Newton 逆平方根）中的发散与 Boot 越界风险并插入安全钳位。

### 5.3 感知分段 `special-P` 密钥带的跨算子 Level 与 Boot 联合规划
- 当前 `RegionalScalePlanning` 内部代价仅计局部 `work`（rescale/mul 次数），`DaCapoPlanner` 的 `latencyTable` 仅按单一 `q` 查表，未能对以下两类跨宏算子权衡建模：
  1. **上游抬 Q 换下游免 Boot**：提高 `ffn_rms` 输出（`Q14 → Q18/19`）增加上游 `linear_gate` 代价，换取消灭下游 SiLU 28 次 Boot；
  2. **跨密钥带台阶主动降 Q**：在 `linear_up` 前主动 `mod_switch(Q19 → Q13)`，放弃与 `gate` 共享 `Q19` babies、在 `Q13` 重算 babies，利用 `P19 → P14` 台阶（38 limbs → 27 limbs）获得净加速。
- 这要求 Cost Model 显式建模**分段 `special-P`、`dnum` 跳变以及 baby-step 复用 vs 降带重算的盈亏平衡**，并与 Boot 放置联合求解。

### 5.4 编译期可扩展性与跨算子可见性的矛盾（分层 IR 缺失）
- 仓库 `scripts/qwen3_dsl/compile_plans.py` 已记录：全展平的大模型 MLIR 单次编译峰值内存即可超过 **130 GiB**；若把 32 层 LLaMA 展平为百万条标量 CKKS 指令，活跃性分析、DaCapo DP 与 Waterline 内存规划都将 OOM 或超时。
- 若完全封装为不透明 `ApiCall`，编译器又失去内部可见性。需要构建 **多级分层 IR**（高层保留 `Linear / RMSNorm / Softmax / SiLU` 语义与批循环，中层表达 BSGS 树、Slot 布局与打包粒度，底层按模板/区域展开）。

### 5.5 周期性保持的代数因子化（与传统常量折叠方向相反）
- 在标准编译器里，`gamma * inv_div` 均为编译期常量，**经典 Constant Folding 会把两者折叠成一个非周期向量**，反而破坏 `gamma` 的 256-周期性、引发 42 秒 CPU FFT 性能退化。
- 通用 C++ Pass 需要把 **Plaintext 结构属性（periodicity、block-constant、sparsity）** 纳入类型/属性系统，禁止跨周期性常量折叠，并实现**周期性感知的公共非周期因子外提（Periodic-Aware Factoring / LICM）**。

### 5.6 复数实虚双路打包与硬件批宽自动对齐（CKKS SLP 向量化）
- `boot_pair` 复数双路打包要求静态证明两路密文均为**纯实数（虚部噪声有界）**、生命周期对齐且共享相同物理 Q/scale，并结合消息幅值选择 `r8192` 或 `r65536` Boot profile。
- Softmax/SiLU 8-lane 批处理需将同构 tile 按 GPU 批核上限（如 `kMaxElementwisePairPtrs / 2 = 8`）聚合调度，而不是被拓扑序打散——本质上是面向 CKKS 的 SLP 自动向量化与对齐调度。

### 5.7 低精度流式权重、JIT 编码、Buffer 零拷贝别名与异步流安全
- 32 层 LLaMA 线性权重若按传统 `PreparePlaintextOp` 预编码为 RNS 明文将达数百 GB；需将 Waterline 明文调度器扩展为支持 **低精度（BF16）逐层流式 H2D + 算子内 GPU JIT 编码**。
- `Buffer → extract_tile` 需引入显式 **零拷贝别名/借用（Aliasing/Borrowing）语义**以维持 `FastLinearEngine` 的 baby-step 指针身份，并由编译器自动在共享权重/缓冲释放前插入流同步边界（`Fence/Drain`），防止 CPU 跑赢异步 GPU stream 导致权重覆写。

### 5.8 `OperatorSpec` 与 `PlanVerifier` 契约升级
- 现有 `OperatorSpec` 需扩展分段 `special-P` 密钥带、硬件批宽上限、周期编码代价模型与 Boot 输入幅值上限；`PlanVerifier` 需同步增强精确物理 scale 守恒、低 scale `rs=0` 编码告警、实数打包合法性与 Buffer 别名生命周期校验。

---

## 6. 建议的分阶段 C++ 编译器演进路线

| 阶段 | 目标 Pass / 能力 | 预期收益与可行性 |
|---|---|---|
| **P0（低风险、直接复用现有底座）** | ① 将 `RegionalScalePlanning` 的全局单一 `floor` 扩展为 **Per-Region/Per-Op 精度下限**并加入单素数 `prime(k)` 候选；② Plaintext 周期性属性 + 禁止破坏周期性的常量折叠/因子外提；③ 感知分段 `special-P` 的提前 `ModSwitch` 下推（如 `linear_up → Q13`）；④ `Buffer` 零拷贝别名与资源释放 `Drain/Fence` 校验 | 直接复用现有 `ModulusChain`、`ScaleAlignmentPlanning` 与 V8 `Buffer`，改动可控、收益立竿见影 |
| **P1（中期 IR 与调度扩展）** | ① 引入 PGO Range Annotation + Valid-Token Mask 传播，自动生成/选择 BSGS 切比雪夫模板与 pad 钳位；② 同构实密文 2-way Boot 配对与 `max_batch=8` 批融合（SLP）；③ Waterline 扩展 BF16 流式权重 + JIT 编码调度 | 消除手工维护每层非线性配置和手写批处理封装 |
| **P2（长期研究级联合优化）** | 分层 IR 上的跨宏算子 **“上游水位 ↔ 分段 P 密钥带 ↔ 下游 0-Boot 混合精度”** 联合全局规划与自动误差预算分配 | 彻底打通 8B/70B 级大模型的全自动、可扩展高效率 CKKS 编译闭环 |

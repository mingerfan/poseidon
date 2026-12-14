# R29a：BERT-base `multi_feature <-> multi_token` 零断层单层闭环与 12 层整网就绪清点

- **轮次**：`R29a`（单层布局闭环 + 西南一区 `gpu9` 边界 5 实例真密文实测 + 12 层整网模板与校准清点）
- **前置基线**：`R28b`（西南一区 `dzagexclu12 / gpu9` BERT-base Layer 0 全 9 实例无折算 `9.955 s / 31 Boot`，`O+Res+LN1` 显存 `40.568 GiB`）
- **工作区**：`/Users/lhohy/Projects/Poseidon`（分支 `lhy-agent-dsl`）
- **目标计算集群**：西南一区 `dzeshell.hpccube.com:65032`（分区 `dzagexclu12`，节点 `gpu9`，单卡配比 `-c 8 --gres=gpu:1`，单次自动退出 `srun`，锁定工具链位于 `$HOME/poseidon-sw/`）。严禁触碰华东四区（`qdeshell`）。

---

## 1. 背景与目标

1. **消除单层布局断层**：R28b 测齐了 Layer 0 全 9 实例，但 `Q/K/V`、`O+Res+LN1`、`FFN`、`Res+LN2` 运行在特征优先布局 `multi_feature`（`stride=256`，3 条密文，槽位 `f * 128 + t`），而 `CoreAttn` 运行在令牌优先布局 `multi_token`（`stride=256`，3 条密文，槽位 `t * 256 + f`），两者之间尚缺密文域衔接。本轮引入对合 2 阶段 BSGS 分块位交换 `relayout_feature_token`，每条密文仅需 **17 次旋转、46 次 MulCP、0 次 MulCC、深度 2**，并将 `stride == 2*L` 带来的 1-bit 特征循环移位零开销折叠进相邻 `linear` 权重（`W_Q/K/V` 输出行与 `W_O` 输入列）。
2. **闭环验证单层全部 9 阶段**：
   - `x_in (multi_feature)` -> `Linear768_to_token Q/K/V (multi_token)` -> `CoreAttn (multi_token)` -> `O_Res_LN1_from_token (multi_feature)` -> `FFN1024 s0/s1/s2 (multi_feature)` -> `Res_LN2_3shard (multi_feature)` -> `x_out (multi_feature)`。
   - 在 Mac 端以**零胶水理想回放**直接将前一段导出包输出的密文槽向量送入下一段导出包，逐槽核验全 9 阶段串联与未拆分 Layer 0 近似前向等价（`<= 1e-12`）。
   - 同时观察 `O_Res_LN1_from_token` 在深度由 `9` 升至 `11`、由规划器在单条 `variance` 密文插入自举后，`O` 投影明文层级下移对峰值活分配显存的改善（对比 R28b 的 `40.568 GiB` 与原 `32 GiB` 上限）。
3. **12 层整网就绪清点（为 `R29b` 12 层真密文串联铺路）**：在 Mac 上对 BERT-base 全部 12 层（`L0–L11`）完成校准、256 条授权 SST-2 留出串联验证（`256/256` 分类一致、零越界）及各层模板签名分组清点（给出 12 层各自 Softmax 步数、`R29b` 所需唯一编译模板数与零重编复绑数）。
4. **西南一区 `gpu9` 实测闭环边界 5 实例**：`CoreAttn` 与 `FFN1024 s0/s1/s2` 与 R28b 完全一致，本轮在 `gpu9` 单次自动退出作业中实测全部 5 个新闭环边界实例（`Linear768_to_token Q/K/V`、`O_Res_LN1_from_token`、`Res_LN2_3shard`，共 3 编译 + 2 零重编复绑 + 20 次真密文解码），与 R28b 同卡实测的 `CoreAttn` / `FFN1024` 合成 **100% 布局闭环、无折算单层实测基线**。

---

## 2. 范围与硬边界

### 2.1 允许改动的文件白名单

生产代码（仅 3 个文件）：
1. `DSL/DSL_agent/scripts/arranger/kernels/transformer.py`
2. `DSL/DSL_agent/scripts/arranger/transformer_lower.py`
3. `DSL/DSL_agent/scripts/arranger/export/transformer_codegen.py`

新增实验与测试文件（2 个文件）：
4. `DSL/DSL_agent/scripts/arranger/experiments/r29a_bert_base_closed_loop_eval.py`
5. `DSL/DSL_agent/scripts/arranger/tests/test_r29a_bert_base_closed_loop.py`

文档更新（1 个文件）：
6. `DSL/DSL_agent/docs/arranger/STATUS.md`

### 2.2 严禁事项

- 严禁修改白名单以外的任何既有生产文件或既有 **31 组**现役回归测试（`test_r15b`–`test_r28b` 必须零改动通过）。
- 严禁重编或修改 `$HOME/poseidon-sw/` 下的锁定 `hecate-opt`、`poseidon_s2c_plan_runner` 或任何 Poseidon / CKKS / Dacapo C++ / CUDA 源码。
- 严禁触碰华东四区（`qdeshell`）；西南一区仅允许单次自动退出 `srun -p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1 -t 01:30:00`，结束后核验 `squeue -u lihaoyu26` 为空。
- 严禁打印、提交或外传任何 SSH 私钥内容（私钥路径 `~/.ssh/lihaoyu26_dzeshell.hpccube.com_RsaKeyExpireTime_2027-03-10_16-37-46.txt`，连接选项 `-p 65032 -o PubkeyAcceptedAlgorithms=+ssh-rsa -o BatchMode=yes`）。
- 严禁读取 SST-2 `validation` 或 CIFAR `test[0:9000]`；仅使用授权样本 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/samples/{calibration,heldout}.npz`。
- 严禁放宽数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；单列汇报原逐槽容差通过数与 `formal_security = "NOT_MET"`。
- 严禁调用 DeepSeek API、下载新权重、执行 `git commit` / `git push` / 建 PR。
- Mac 单进程峰值 RSS 上限 **`4.0 GiB`**，所有 Mac 命令单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。

---

## 3. 技术规格

### 3.1 对合 2 阶段 BSGS 布局转换与特征循环移位（`kernels/transformer.py`）

新增纯数学与密文原语：

1. `feature_roll_permutation(width: int, stride: int) -> np.ndarray`：
   - 校验 `stride >= 4` 且为 2 的幂、`width >= stride` 且 `width % stride == 0`。
   - 设 `p = (stride // 2).bit_length() - 1`（如 `stride = 256` 时 `p = 7`）。在每个长度为 `stride` 的特征分块内定义 1-bit 右循环移位 `rolled[f] = ((f & 1) << p) | (f >> 1)`，返回长度 `width` 的整型索引数组 `perm`，满足：
     - `multi_feature -> multi_token` 时，`linear` 预先对权重输出行与偏置施加 `W[perm, :]`、`b[perm]`；
     - `multi_token -> multi_feature` 时，`linear` 预先对权重输入列施加 `W[:, perm]`。
2. `relayout_feature_token(b, xs, layout, *, target_feature_major: bool, roll_absorbed: bool = False)`：
   - 要求 `isinstance(layout, MultiTokenLayout)`、`layout.token_groups == 1`、`layout.L * layout.stride == layout.n`、`layout.D % layout.stride == 0`、`layout.L >= 4` 且为 2 的幂。
   - 若 `layout.feature_major == target_feature_major`，直接返回 `(xs, layout)`。
   - 支持两种满环比例：
     - `layout.stride == layout.L`（正方形，无 1-bit 特征移位）：设 `p = layout.L.bit_length() - 1`，`w1 = (p + 1) // 2`，`w2 = p - w1`；两阶段对合块交换分别交换位段 `[p + w2 .. 2p - 1] <-> [w2 .. p - 1]`（宽 `w1`）与 `[p .. p + w2 - 1] <-> [0 .. w2 - 1]`（宽 `w2`）。
     - `layout.stride == 2 * layout.L`（如 BERT-base `N=32768, L=128, stride=256`，`p = 7`）：要求 `roll_absorbed=True`（否则抛出 `KernelError`，拒绝无吸收的错位转换）。设 `w1 = (p + 1) // 2`（`4`），`w2 = p - w1`（`3`）；两阶段对合块交换分别交换位段 `[p + 1 + w2 .. 2p] <-> [w2 .. p - 1]`（`[14..11] <-> [6..3]`，宽 `w1 = 4`，步长 `2040`，共 `31` 个偏移）与 `[p + 1 .. p + w2] <-> [0 .. w2 - 1]`（`[10..8] <-> [2..0]`，宽 `w2 = 3`，步长 `255`，共 `15` 个偏移）。
   - 单阶段 BSGS 实现 `_bsgs_bit_block_swap(b, ct, width, hi_bit, lo_bit)`：
     - 对 `size = 1 << width`，`n_shifts = 2 * size - 1`，选取最小化总旋转数（跳过 `shift == 0`）的 `n1`（对 `width == 4` 固定 `n1 = 5`，得 `4` baby + `6` giant = **`10` 次旋转、`31` 次 MulCP、`10` 个旋转键**；对 `width == 3` 固定 `n1 = 4`，得 `3` baby + `4` giant = **`7` 次旋转、`15` 次 MulCP、`6` 个旋转键**）。
     - 两条阶段合计每条密文恰好 **`17` 次旋转、`46` 次 MulCP、`0` 次 MulCC、`16` 个唯一旋转键、深度 `2`**。
     - 掩码常量使用 `vector(b, ('transformer.relayout.swap', b.slots, width, hi_bit, lo_bit, n1, g, r), ...)` 缓存，并在多条密文间复用同一常量数组。
   - 返回 `(results, MultiTokenLayout(layout.n, layout.L, layout.D, layout.stride, feature_major=target_feature_major))`。
3. `linear(...)` 扩展（保持旧调用 100% 兼容）：
   - 增加可选关键字参数 `roll_in: bool = False, roll_out: bool = False`（默认均为 `False`）。
   - 仅当 `isinstance(layout, MultiTokenLayout)` 且 `layout.feature_major` 时允许开启：
     - `roll_in=True` 时对权重输入列施加 `weight = weight[:, feature_roll_permutation(I, layout.stride)]`；
     - `roll_out=True` 时对权重输出行施加 `weight = weight[perm, :]`，若 `bias is not None` 同步施加 `bias = bias[perm]`（`perm = feature_roll_permutation(O, layout.stride)`）。

### 3.2 `transformer_lower.py` 与 `export/transformer_codegen.py` 窥孔接入

1. 在 `transformer_lower.dispatch(...)` 中：
   - 新增 `op.kind == 'relayout'` 分支（当输入 `layout` 为 `MultiTokenLayout` 且目标 `a['layout'] in ('multi_token', 'multi_feature')`）：
     - 校验目标 `gap`（若 `gap > 1` 须等于 `layout.stride`）；
     - 判定 `roll_absorbed`：若 `layout.stride == 2 * layout.L` 且目标与当前 `feature_major` 不同，检查是否存在合法吸收关系——
       - `multi_feature -> multi_token`：要求输入由 `linear` 产生且该 `linear` 仅被当前 `relayout` 消费（或显式属性 `a.get('__roll_absorbed__')` 为真）；
       - `multi_token -> multi_feature`：要求当前 `relayout` 仅被单个 `linear` 消费（或显式属性 `a.get('__roll_absorbed__')` 为真）；
       - 否则 `roll_absorbed = False`，由 `relayout_feature_token` 抛出 `KernelError`。
     - 调用 `tr.relayout_feature_token(b, xs, layout, target_feature_major=(a['layout'] == 'multi_feature'), roll_absorbed=roll_absorbed)`。
   - 在 `op.kind == 'linear'` 分支：
     - 通过 `consumers` 或导出包预置属性 `a.get('__roll_in__')` / `a.get('__roll_out__')` 自动判定 `roll_in`（输入来自 `multi_token -> multi_feature` 的 `relayout` 且 `stride == 2 * L`）与 `roll_out`（唯一消费者为 `multi_feature -> multi_token` 的 `relayout` 且 `stride == 2 * L`），传入 `tr.linear(..., roll_in=roll_in, roll_out=roll_out)`。
2. 在 `export/transformer_codegen.py` 中（沿用第 21–25 行 `matmul` 传递 `'__keep__'` 的同一约定）：
   - 当 `op.kind == 'linear'` 时，若其唯一消费者为 `relayout(layout="multi_token")`（源布局为 `multi_feature` 且需 1-bit 吸收），附加 `attrs['__roll_out__'] = True`；若其输入生产者为 `relayout(layout="multi_feature")`（且该 `relayout` 仅被当前 `linear` 消费），附加 `attrs['__roll_in__'] = True`。
   - 当 `op.kind == 'relayout'` 时，若构成上述配对，附加 `attrs['__roll_absorbed__'] = True`。
   - 保持 `weights.npz` 存储原始未置换 PyTorch 权重，确保 `template_reuse` 零重编复绑无需改动即可自动生效。

### 3.3 闭环边界 3 臂 DSL 定义与预期计数

所有边界程序显式书写 `multi_feature` / `multi_token` 打包属性，调用 `repack(..., token_layout='token')` 保留混合布局声明：

1. **Arm A · `Linear768_to_token`（`l0_q` 编译 + `l0_k`, `l0_v` 零重编复绑）**：
   - 输入 `x: Cipher[1,128,768]`（`pack(x, layout="multi_feature", gap=256)`）
   - `y = linear(h, w=W["w"], b=W["b"], algo="bsgs")` -> `z = relayout(y, layout="multi_token", gap=256)`
   - 精确计数：`mul_cc = 0`、`mul_cp = 2,442`、`rot = 141`、`rot_keys = 46`、`depth = 3`、`planned_boots = 0`。
2. **Arm B · `O_Res_LN1_from_token`（`layer_0` 编译）**：
   - 输入 `ctx: Cipher[1,128,768]`（`pack(ctx, layout="multi_token", gap=256)`）与 `res: Cipher[1,128,768]`（`pack(res, layout="multi_feature", gap=256)`）
   - `c = relayout(ctx, layout="multi_feature", gap=256)` -> `o = linear(c, w=W["o.w"], b=W["o.b"], algo="bsgs")` -> `r = add(o, h)` -> `y = layernorm(r, ...)`
   - 精确计数：`mul_cc = 14`（与 R27a/R28b 实际 15 阶 Remez `rsqrt` 一致）、`mul_cp = 2,460`（R27a 原 `2,322` 叠加 `138` 次 `relayout` 掩码乘；若测试夹具触发仿射融合可落在 `2,451..2,460`）、`rot = 157`、`rot_keys = 46`、`depth = 11`。
   - 自举规划：`planned_boots <= 3`（预期在单条 `variance` 密文上放置 **`1` 次 Boot**，实际数量与位置如实记录并走完 `verify_a800` 逐站核验）。
3. **Arm C · `Res_LN2_3shard`（`layer_0` 编译）**：
   - 输入 `res, d0, d1, d2: Cipher[1,128,768]`（均 `pack(..., layout="multi_feature", gap=256)`，共 12 条输入密文）
   - `s01 = add(d0, d1)` -> `s012 = add(s01, d2)` -> `p = bias(s012, b=W["ffn.b2"], axis=2)` -> `r = add(p, h)` -> `y = layernorm(r, ...)`（原模型 FFN 输出偏置 `ffn.b2` 在 3 片分片中省略，在此处恰好加一次）
   - 精确计数：`mul_cc = 14`（与 R27a/R28b 实际 15 阶 Remez `rsqrt` 一致）、`mul_cp = 18`（若测试夹具触发仿射融合可落在 `9..18`）、`rot = 16`、`rot_keys = 8`、`depth = 8`、`planned_boots = 0`。

### 3.4 实验流程（`experiments/r29a_bert_base_closed_loop_eval.py`）

提供三个子命令：`prepare`（Mac）、`a800` / `launch_a800`（西南一区 `gpu9`）、`verify_a800`（Mac 独立复核）：

1. **Mac `prepare` 阶段**：
   - 复用授权样本与 R28b 的 Layer 0 `CoreAttn`、`FFN1024 s0/s1/s2` 实测汇总路径（`/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r28b/a800-summary.json`）及冻结包；
   - 生成边界 3 臂共 5 个实例的冻结包、重打包导出包、模板复绑包与 20 份加密夹具；
   - 256 条留出明文精度验收（零越界，各臂相对 L2 满足 R27a/R28b 既有标准）；
   - 20 份理想回放与 28-bit 编码审计（数学容差 `<= 1e-12 + 1e-12|ref|`，量化回放相对 L2 `<= 1e-3`，Boot 输入峰值 `<= 0.85`）；
   - **Layer 0 全 9 阶段零胶水闭环理想回放**：取代表样本，把 `x_in (multi_feature)` 按顺序送入 `Q/K/V -> CoreAttn -> O_Res_LN1_from_token -> FFN s0/s1/s2 -> Res_LN2_3shard` 全部 9 个导出包的理想回放（直接传递原始槽数组，禁止任何阶段间解包再重打包），核验最终 `x_out` 解包后与未拆分 Layer 0 近似前向最大绝对差 `<= 1e-12`；
   - **12 层（L0–L11）整网就绪清点**：使用 256 条授权校准样本流式校准 BERT-base 全部 12 层，在 256 条授权留出样本上运行 12 层整网近似串联（验证 `256/256` 分类一致、零越界），输出 `bert12-readiness.json`（记录每层 Softmax 步数、各臂唯一模板数、12 层总计编译次数与零重编复绑次数）。
2. **西南一区 `gpu9` `a800` 阶段**：
   - 经 `arranger.runners.slurm_a800.build_srun_command` 启动单次自动退出作业（`-p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1 -t 01:30:00`），复用 `$HOME/poseidon-sw/` 锁定工具链；
   - 串行完成 5 个边界实例：**3 次发布编译 + 2 次零重编模板复绑 + 20 次真密文解码 + 全部原生 Boot 逐站核验**（5 个 `bundle_id` 全局唯一，且不与 R28b 重名）；
   - 结合同卡同工具链 R28b 已独立复核的 `CoreAttn`（`5.606 s / 19 Boot`）与 `FFN1024 s0/s1/s2`（`3.215 s / 12 Boot`），输出 **100% 布局闭环、无折算 Layer 0 单层总耗时**及逐臂与 R28b 对照（含 `O_Res_LN1_from_token` 显存变化）；
   - 回传原始证据至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r29a/`（排除 `*.bundle/data.bin`），核验 `squeue -u lihaoyu26` 为空。
3. **Mac `verify_a800` 阶段**：
   - 独立复核全部 20 次真密文解码、全部原生 Boot 逐站身份、2 次零重编复绑与闭环 Layer 0 汇总；
   - 单列汇报原逐槽 CKKS 容差通过数（`x/20`）与 `formal_security = "NOT_MET"`。

---

## 4. 定向测试与回归验收

### 4.1 新增定向测试（`arranger/tests/test_r29a_bert_base_closed_loop.py`，T1–T5）

- **T1（对合 BSGS `relayout_feature_token` 精度、计数与 fail-closed）**：验证 `N=32768, L=128, stride=256` 下单条密文往返误差 `<= 1e-13`，精确命中 `17` 旋转、`46` MulCP、`0` MulCC、`16` 唯一旋转键、深度 `2`；验证正方形 `stride == L`（如 `N=1024, L=32, stride=32`）零 roll 精确转置；验证 `stride == 2*L` 且 `roll_absorbed=False` 时抛出 `KernelError`。
- **T2（`linear <-> relayout` 三路径等价）**：在微型（及完整 `stride=256`）权重上验证 `linear -> relayout(multi_token)` 与 `relayout(multi_feature) -> linear` 通过 `lower.py`、独立导出包 `transformer_codegen` 与 `incremental_cost` 三条路径均与精确矩阵乘误差 `<= 1e-12`，且与 `transformer_tensor` 一致、原始权重文件零改动。
- **T3（微型 Layer 0 全阶段零胶水闭环串联）**：在合成微型 Transformer 层上串联 `Q/K/V (multi_feature -> multi_token) -> CoreAttn (multi_token) -> O+Res+LN1 (multi_token -> multi_feature) -> FFN 2 分片 (multi_feature) -> Res+LN2 (multi_feature)`，直接传递密文槽向量，断言最终解包张量与未拆分整层近似前向最大绝对差 `<= 1e-12`。
- **T4（`Res_LN2_3shard` 12 输入密文、单次 `ffn.b2` 偏置与 R29a 汇总 fail-closed）**：验证 12 输入密文正确累加三片 FFN 增量与残差，并断言非零输出偏置 `ffn.b2` 恰好只加一次（误差 `<= 1e-12`）；用合成 JSON 验证 `stage_verdict` 对 `bundle_id` 冲突、缺项与 R28b 基线合并的 fail-closed 行为。
- **T5（延迟导入守卫）**：独立子进程导入 `arranger.experiments.r29a_bert_base_closed_loop_eval`，断言 `sys.modules` 不含 `torch`、`transformers`、`arranger.export.gpu`、`arranger.transformer_tensor`。

### 4.2 回归命令（Mac Python 3.12）

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/lhohy/.venvs/pt_agent/bin/python -m unittest -v \
  arranger/tests/test_r29a_bert_base_closed_loop.py \
  arranger/tests/test_r28b_dzeshell_bert_l0.py \
  arranger/tests/test_r28a_arranger_rename.py \
  arranger/tests/test_r15b_native_gpu_scale.py \
  arranger/tests/test_r16a_bert_a800_pilot.py \
  arranger/tests/test_r17a_modular_pipeline.py \
  arranger/tests/test_r18a_accuracy_mask_naf.py \
  arranger/tests/test_r19a_s2c_gpu_v4.py \
  arranger/tests/test_r19b_multi_token.py \
  arranger/tests/test_r19c_s2c_opt.py \
  arranger/tests/test_r19d_s2c_ladder_and_relmax.py \
  arranger/tests/test_r19e_conv_opt_and_lazy_prune.py \
  arranger/tests/test_r19f_xavg_int_atten.py \
  arranger/tests/test_r20a_alap_bnfold_hybrid.py \
  arranger/tests/test_r20b_bert_hybrid_and_val32.py \
  arranger/tests/test_r20c_even_relu_bsgs_a800_plan.py \
  arranger/tests/test_r20d_cyclic_k1_and_sens_atten.py \
  arranger/tests/test_r20e_bert_packed_attn_and_softmax.py \
  arranger/tests/test_r21a_offline_gen_and_template_compile.py \
  arranger/tests/test_r22a_bert_full_e2e.py \
  arranger/tests/test_r22b_qwen2_full_e2e.py \
  arranger/tests/test_r22c_softmax_head_fusion.py \
  arranger/tests/test_r22d_sparse_encode_guard.py \
  arranger/tests/test_r23a_qwen2_0p5b_layer0_attn.py \
  arranger/tests/test_r23b_qwen2_0p5b_layer0_mlp.py \
  arranger/tests/test_r24a_qwen2_0p5b_deep_cross_layer.py \
  arranger/tests/test_r25a_incremental_cost_and_fast_gen.py \
  arranger/tests/test_r25b_fast_gen_closeout.py \
  arranger/tests/test_r26a_bert_base_t128.py \
  arranger/tests/test_r26b_bert_base_t128.py \
  arranger/tests/test_r26c_bert_base_t128.py \
  arranger/tests/test_r27a_bert_base_t128.py
```

---

## 5. 阶段通过标准与登记

| 阶段 | 验收标准 |
| --- | --- |
| Mac 验收（`R29A_MAC_PASS`） | T1–T5 5/5 + 31 组现役回归全部通过（仅允许 R19d T4、R19e T6 预期跳过）；边界 5 实例 256 条留出零越界、20 份理想回放与 28-bit 审计通过；Layer 0 全 9 阶段零胶水闭环理想回放误差 `<= 1e-12`；12 层留出串联 `256/256` 分类一致、零越界并产出 `bert12-readiness.json`；Mac 单进程峰值 RSS `<= 4.0 GiB` |
| 西南一区 A800 验收（`R29A_A800_COMPLETE`） | 在 `dzeshell / dzagexclu12` 完成 3 编译 + 2 复绑 + 20 解码及全部原生 Boot 逐站核验；各臂相对近似 L2、虚部相对峰值与显存均达标（`Linear768_to_token <= 28 GiB`、`O_Res_LN1_from_token <= 32 GiB`、`Res_LN2_3shard <= 24 GiB`）；与同卡 R28b `CoreAttn`/`FFN1024` 合成的闭环单层无折算实测总耗时 `<= 10.50 s`；Mac 独立 `verify_a800` 通过；`squeue -u lihaoyu26` 无残留作业（若仅显存单项超限其余全过，如实判定 `R29A_A800_COMPLETE_PARTIAL`） |
| 独立安全与容差汇报 | 单列原逐槽 CKKS 容差通过数（`x/20`）与 `formal_security = "NOT_MET"` |

完成后原地置顶更新 `DSL/DSL_agent/docs/arranger/STATUS.md`，向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加 `round="R29a"` 登记，严禁 `git commit` / `git push`。

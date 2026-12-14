# R29c: GPU 明文编码融合与 BERT-base 12 层加分类头端到端同上下文密文推理

- **日期**：2026-12-13
- **轮次**：R29c（承接 R29b `R29B_A800_COMPLETE_PARTIAL` 与 R29a 12 层结构就绪清点 `bert12-readiness.json`）
- **定位**：工程加速 + 全模型端到端密文里程碑验收
- **目标执行平台**：Mac 离线准备与独立复核 + 单卡 A800 80GB（按 §4.3 四级 GPU 调度顺序：`dzeshell dzagexclu12` → `dzeshell dzagnormal` → `qdeshell qdagnormal` → 回退排 `dzeshell dzagexclu12`）。

---

## 1. 背景与目标

R29b 已在西南一区 `gpu9` 上跑通 BERT-base Layer 0 的九阶段同上下文密文串联（`0` 次中间解密、在线中位 `10.362 s`、峰值活分配 `62.254 GiB`、`200/200` 原生 GPU Boot 逐站核验），同时暴露了扩展至 12 层整网的唯一工程瓶颈：

1. **串行 CPU 明文编码耗时过高**：R29b 单层 9 阶段的 `shared_init_ms` 为 `3,741.104 s`（`62.35 min`），报告中 `device_measurements[0].gpu_encode_ms == 0.0`。若直接推演至 12 层（109 阶段），仅明文初始化即需约 `12.5` 小时。
2. **锁定库内已具备原生 GPU 明文编码器**：西南一区 `$HOME/poseidon-sw/sdk/` 中已编译、已链接的锁定 `libposeidon_runtime_gpu_api.a`（`poseidon_gpu_api.h:224`）原生提供 `PoseidonGpuApi::prepare_plaintext_async(const fhegpu::ValueDesc &desc, const std::vector<double> &slots, fhegpu::PrepareBackend backend)`，首次调用自动构建 `GpuPlaintextEncoder` 并在 GPU 上执行 cuFFT + NTT，同时记录 `gpu_encode_calls`、`gpu_raw_h2d_nanoseconds` 与 `gpu_encode_nanoseconds`。
3. **跨层磁盘配额约束**：西南一区 `/work` 配额 `50 GiB`（当前剩余约 `20 GiB`），109 阶段若全部在 `/work` 落盘 `data.bin` 约需 `90 GiB`，会触发配额耗尽。`gpu9` 节点物理内存 `2,051,799 MiB`（`2 TiB`），将 109 阶段临时 `data.bin` 暂存到计算节点本地 `/dev/shm`（配合阶段加载后立即释放）可使 `/work` 占用保持在 `2 GiB` 以内。

本轮目标分三项：

1. **客户端融合 GPU 明文编码**：仅扩展单文件客户端 `poseidon_s2c_plan_runner.cpp`（零底层库修改与重编），在 `EagerSession::initialize` 中将 `EncodeOp(Host) + CommAction(Transfer, Host->Device) + ReleaseOp(Host)` 三元组融合为 `api_.prepare_plaintext_async(*desc_.at(dev_id), raw, fhegpu::PrepareBackend::Gpu)`，使单层明文初始化从 `62 min` 压缩至分钟级。
2. **接入加密 `Pooler + Classifier` 分类头**：利用现有 `arranger` DSL（零 Python 生产代码改动），在 Layer 11 输出后衔接 `r29c_cls_head`（`Linear 768->768` + `Chebyshev tanh deg=127` + 补零 `Linear 768->256`，在 `q50p25` 下关键路径 29 层、规划 `3` 次内部 Boot，输出 `1` 条密文承载 2 维 SST-2 分类 logit）。
3. **12 层全网 + 分类头真密文端到端实测**：在 `gpu9` 上以单进程 `--chain --backend gpu` 连续执行 `L0`–`L11` 共 `108` 个 Transformer 阶段与 `1` 个 `cls_head` 阶段（`109` 个计划阶段 + `12` 个求和阶段 + `60` 个边界刷新阶段 = `181` 阶段），在 **16 条均衡授权 SST-2 留出样本**（8 条负例 + 8 条正例，含既有 `rep4`）上实现 **0 次中间解密** 的端到端真密文推理与分类准确率实测。

---

## 2. 边界与文件白名单

### 2.1 允许修改或新增的文件

| 类别 | 路径 | 用途 |
| --- | --- | --- |
| 生产客户端（唯一） | `DSL/DSL_agent/scripts/arranger/runners/poseidon_s2c_plan_runner.cpp` | `EagerSession` GPU 明文编码融合、诊断计数上报、`unlink_bundle_after` 选项 |
| 新增实验脚本 | `DSL/DSL_agent/scripts/arranger/experiments/r29c_bert_base_12l_e2e_eval.py` | Mac 12 层准备、A800 三子实验执行、Mac 独立复核 |
| 新增定向测试 | `DSL/DSL_agent/scripts/arranger/tests/test_r29c_bert_base_12l_e2e.py` | T1–T5 离线契约与数值测试 |
| 状态文档 | `DSL/DSL_agent/docs/arranger/STATUS.md` | 本轮结果置顶记录 |

### 2.2 严格禁止项

- 零改动任何 Python 生产模块（`arranger/*.py`、`dsl/`、`kernels/`、`export/`、`backends/`、`runners/slurm_a800.py`）及 33 组既有回归测试（`test_r15b`–`test_r29b`）。
- 零改动或重编 `Poseidon`、`CKKS Runtime`、`Dacapo`、`libposeidon_shared.so`、`hecate-opt`；仅从目标集群锁定 SDK 独立编译单文件二进制 `poseidon_s2c_plan_runner_r29c`，保留原有 `poseidon_s2c_plan_runner` 与 `poseidon_s2c_plan_runner_r29b`。
- 严禁读取 SST-2 `validation`、CIFAR `test[0:9000]`、确认集或报告集；严禁在代码、日志或报告中输出私钥或 `.env` 内容；严禁干扰其他并行作业（如 `hefra-p2a`）。
- 严禁放宽数学容差（`1e-12 + 1e-12 * |ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）；每项 A800 子实验必须单独报告原逐槽 CKKS 容差通过数与 `formal_security = "NOT_MET"`。
- 严禁执行 `git commit`、`git push` 或创建 PR。

---

## 3. 技术方案

### 3.1 `poseidon_s2c_plan_runner.cpp`：GPU 明文编码融合与阶段清理

1. **三元组静态识别（`find_gpu_fused_encodes`）**：
   - 在 `EagerSession::initialize` 与 `check_encode_backend` 共用辅助函数，扫描 `plan.initialization`：
   - 统计每个 `ValueId` 在 `plan.initialization`、`plan.execution`、`plan.finalization` 与 `plan.final_outputs` 中的出现次数。
   - 若某 `EncodeOp` 的输出 `host_id` 满足：
     - `desc[host_id].place.kind == PlaceKind::Host` 且 `desc[host_id].kind == ValueKind::Plaintext`；
     - 在 `plan.initialization` 中仅被一条 `CommAction`（`kind == Transfer`、`inputs == {host_id}`、`outputs == {dev_id}`）消费，且被一条 `ReleaseOp(host_id)` 释放；
     - 在 `execution`、`finalization`、`final_outputs` 中出现次数为 `0`；
     - `desc[dev_id].place.kind == PlaceKind::Device`、`desc[dev_id].kind == ValueKind::Plaintext`、`desc[dev_id].ntt == true`、`desc[dev_id].components == 1`；
     则登记 `fused_dest[encode.ordinal] = dev_id`，并将配对的 `CommAction` 与 `ReleaseOp` 的 `ordinal` 加入 `skip_ordinals`。
2. **`check_encode_backend` 兼容规则**：
   - 新增参数 `bool allow_fused_gpu`（`multi || chain` 时传 `true`，单次 `SequentialRuntime` 传 `false`）。
   - 当 `backend == PrepareBackend::Auto` 时直接返回。
   - 当 `backend == PrepareBackend::Cpu` 或 `!allow_fused_gpu` 时，保持既有逐条严格 `PlaceKind` 检查。
   - 当 `backend == PrepareBackend::Gpu && allow_fused_gpu` 时，允许 `plan.initialization` 中所有已登记在 `fused_dest` 内的 `Host` `EncodeOp` 以及原本即在 `Device` 上的 `EncodeOp`；若存在未能融合的 `Host` `EncodeOp`，或 `execution`/`finalization` 中存在 `Host` `EncodeOp`，则抛出异常。
3. **`EagerSession::initialize` 有界异步 GPU 编码**：
   - 构造函数接收 `fhegpu::PrepareBackend encode_backend = fhegpu::PrepareBackend::Auto`。默认 `Auto` 与 `Cpu` 路径行为与 R29b 完全一致。
   - 当 `encode_backend_ == PrepareBackend::Gpu` 时，维护有界在途队列 `std::deque<PoseidonGpuValue> inflight`（上限 `kMaxInflight = 16`，同时限制 GPU 编码临时显存与 pinned 内存峰值）：
     - 命中 `skip_ordinals` 的 `Transfer`/`Release` 直接跳过；
     - 命中 `fused_dest` 的 `EncodeOp`：
       1. 从 `bundle_` 或 `InlineEncodePayload` 读出 `raw`，执行 `-0.0 -> 0.0` 归一化；若 `raw.empty()` 则补单元素 `{0.0}`；
       2. 计时调用 `auto value = api_.prepare_plaintext_async(*desc_.at(dev_id), raw, fhegpu::PrepareBackend::Gpu);`；
       3. `inflight.push_back(value);`（仅复制句柄）；
       4. `bind(dev_id, std::move(value));`；
       5. 若 `inflight.size() >= kMaxInflight`，调用 `api_.synchronize(inflight.front()); inflight.pop_front(); api_.collect_completed();`；
       6. 累计 `init_.encode_calls` 与 `init_.encode_nanoseconds`。
     - 遇到 `FenceOp` 或初始化循环结束时，调用 `api_.drain()` 并清空 `inflight`。
4. **GPU 编码指标、逐密文 `doublings` 与 `unlink_bundle_after`**：
   - `device_measurements` 每条记录新增 `"gpu_encode_calls"`（`device.gpu_encode_calls`）与 `"gpu_raw_h2d_ms"`（`device.gpu_raw_h2d_nanoseconds / 1e6`），保留原有 `"allocated_peak_bytes"`、`"pool_reserved_bytes"`、`"gpu_encode_ms"`。
   - `run_chain` 中 `kind == "refresh"` 阶段的 `"doublings"` 字段同时支持两种合法形态：
     - 非负整数 `int`（保持与 R29b 既有清单 100% 兼容，所有输入密文共用同一倍增次数）；
     - 长度等于 `inputs.size()` 的非负整数数组 `std::vector<int>`（逐密文执行 `doublings[j]` 次 `AddCC` 倍增；若长度失配或存在负数则抛出异常）。
   - `run_chain` 中每个 `kind == "plan"` 阶段支持可选布尔字段 `"unlink_bundle_after"`（默认 `false`）：当该字段为 `true` 时，在 `session->initialize(...)` 成功返回（已关闭 `bundle_`）后，删除 `std::filesystem::path(stage.at("bundle").get<std::string>()) / "data.bin"`，保留 `manifest.json` 供审计。
   - `main()` 中 `--backend` 同时透传给 `EagerSession`（覆盖 `multi` 与 `--chain` 两种模式）。

### 3.2 12 层 BERT-base + 加密 `Pooler + Classifier` 闭环设计

1. **12 层编码器冻结规格来源**：
   - 直接复用 R29a 已在 256 条授权留出样本上验证通过 `256/256` 分类一致且 `0` 越界的 `chain12-frozen.json`（默认路径 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r29a/chain12-frozen.json`，可由 `--r29a` 覆盖；若不存在则按 R29a 同一确定性规则从授权 256 条训练校准样本重建）。
   - 每层 `l in 0..11` 采用与 R29b 相同的 9 个计划阶段（`l{l}_q`, `l{l}_k`, `l{l}_v`, `core_attn/layer_{l}`, `o_res_ln1_from_token/layer_{l}`, `ffn1024/l{l}_s0..s2`, `res_ln2_chained/layer_{l}`）、1 个 `sum` 阶段和固定 5 处边界 `refresh`：
     - `refresh_qkv_l{l}`（输入 `q/k/v` 共 9 条密文，采用逐密文数组 `doublings = [k_{l,q}]*3 + [k_{l,k}]*3 + [k_{l,v} - k_{l,ctx}]*3`，执行 9 次独立原生 Boot）；
     - `refresh_ctx_l{l}`（3 条密文，`doublings = k_{l,ctx}`）；
     - `refresh_h1_l{l}`（3 条密文，`doublings = k_{l,h1}`）；
     - `refresh_dsum_l{l}`（3 条密文，`doublings = k_{l,ffn}`）；
     - `refresh_out_l{l}`（3 条密文，`doublings = k_{l,out}`）。
     每层稳定包含 `21` 次边界 Boot，12 层共 `60` 个 `refresh` 阶段（`252` 次边界 Boot/样本）。
   - 注意与 R29b 的一处增量：R29b 中 `L0` 为终止层，`ln2.w/b` 无需边界衰减；R29c 中 `L0`–`L11` 的 `res_ln2_chained` 均需向下一层（或 `cls_head`）移交密文，因此每层计算 `k_{l,out} = k_for(max|y_l|)`，将 `2^(-k_{l,out})` 仿射折叠入 `ln2.w` 与 `ln2.b`，并在 `res_ln2_chained/layer_{l}` 之后执行 `3` 次边界 Boot + `k_{l,out}` 次倍增（`refresh_out_l{l}`）恢复至 `L30` 与原幅值。
   - FFN 三片沿用 R29b 经验证的标量折叠：`ffn.w2` 保持 `1.0×` 原精度，将 `2^(-k_{l,ffn})` 折叠入冻结 GELU Chebyshev 标量系数；三片在 GPU 上 `sum` 后经 `refresh_dsum_l{l}` 恢复，再在 `res_ln2_chained/layer_{l}` 中仅加一次 `ffn.b2`。
   - `mask_0` 由外部输入一次，在 `L0`–`L10` 的 `core_attn` 中作为借用输入保留，仅在 `L11` 的 `core_attn` 阶段列为 `release`。

2. **第 109 阶段：加密 `Pooler + Classifier` 分类头（`cls_head`）**：
   - 从模型 `hf/model.safetensors` 读取 `bert.pooler.dense.{weight,bias}` 与 `classifier.{weight,bias}`。
   - 构造补零分类权重：`cls.w` 形状 `(256, 768)`（第 `0..1` 行为 `classifier.weight`，第 `2..255` 行为 `0.0`），`cls.b` 形状 `(256,)`（第 `0..1` 项为 `classifier.bias`，第 `2..255` 项为 `0.0`）。
   - 在 256 条训练校准样本经冻结 12 层后的 `L11` 输出上统计 `p = x_12 @ pooler.w.T + pooler.b` 全 128 token 极值 `[lo, hi]`，取安全定义域 `domain = (lo - 0.25 * max(hi - lo, 1.0), hi + 0.25 * max(hi - lo, 1.0))`。
   - DSL 源码（零 Python 生产代码改动，在 `q50p25` 下规划 `3` 次内部 Boot，输出 `1` 条 `multi_feature(gap=256)` 密文；在 32,768 槽下特征间隔为 `32768 / 256 = 128`，因此 CLS token 的两维 logit 分别位于槽 `0` 与槽 `128`）：
     ```python
     def r29c_cls_head(x: Cipher[1,128,768]):
         h = pack(x, layout="multi_feature", gap=256)
         p = linear(h, w=W["pooler.w"], b=W["pooler.b"])
         t = act(p, fn="tanh", method="cheb", domain=(lo, hi), deg=127)
         y = linear(t, w=W["cls.w"], b=W["cls.b"])
         return y
     ```
   - 深度核验：在锁定 `q50p25` 档案下（密明乘耗 2 层、密密乘耗 3 层），768 宽分类头关键路径为 `4 × 2 + 7 × 3 = 29` 层（超过单段可用 `L30 -> L5` 的 25 层预算），重打包按 `repack_program` 规划 **`3` 次内部 Boot**（3 条 `multi_feature` 密文块各 1 次 Boot），并纳入 256 条留出样本 Boot 入口峰值核验（`<= 0.85`、`sites_over_1p00 == 0`）。

3. **动态模板分组与跨层 Boot 安全分裂规则（避免跨层 Boot 越界）**：
   - 初始按结构签名将 `109` 个实例分为 `13` 个模板组（`linear768_to_token` 1 组、`core_attn` 2 组、`o_res_ln1_from_token` 2 组、`ffn1024` 3 组、`res_ln2_chained` 4 组、`cls_head` 1 组），每组以校准激活峰值最高的实例作为首选模板代表，使用 `scale_mode="s2c_q50p25"`, `boot_atten_mode="xavg_int"`, `boot_range_cap=0.30`, `atten_noise_weight=0.05`, `latency_model="profile"` 执行 `repack_program`。
   - 对每个模板组内所有成员实例，在 256 条校准与 256 条授权留出样本上复核全部内部与边界 Boot 入口峰值。
   - 若组内任一成员在共享模板的内部衰减下出现 `max_boot_peak > 0.70`（校准）或 `> 0.85`（留出），将该超限成员子集确定性分裂为独立子模板组（取该子集峰值最高者重打包），迭代直至全组 `109` 个实例均满足留出 Boot 入口峰值 `<= 0.85` 且 `sites_over_1p00 == 0`。
   - 总模板编译数上限为 **`<= 24`**（确保零重编模板复用数 `>= 85`）。每个实例（109 个）分配全局唯一 `bundle_id`（格式 `r29c-{arm}-{instance}`）。

4. **均衡 16 样本授权留出子集（`heldout16`）**：
   - 仅从授权 `heldout = train[256:512]`（256 条）中确定性选取 16 条：
     - 前 4 条固定为既有 `rep4`（`p10, p35, p65, p95`），保障与 R26a–R29b 纵向可比；
     - 统计 `rep4` 中 `label == 0` 数量 `c0` 与 `label == 1` 数量 `c1`；
     - 在 `train[256:512] \ rep4` 中，分别按有效 token 数升序（相同时按样本索引升序）排列 `label == 0` 与 `label == 1` 候选集，按均匀分位下标 `int(round(j * (len(pool) - 1) / (need - 1)))` 各取 `8 - c0` 条负例与 `8 - c1` 条正例；
     - 最终 16 条样本严格满足 `8` 条负例 + `8` 条正例，命名 `p10, p35, p65, p95, h04..h15`，写入 `heldout16_manifest.json`。

---

## 4. 验证流程与定向测试

### 4.1 离线单元测试（`test_r29c_bert_base_12l_e2e.py`，T1–T5）

- **T1（客户端源码与契约）**：校验 `poseidon_s2c_plan_runner.cpp` 包含 `prepare_plaintext_async` GPU 路径、有界在途回收（`collect_completed` / `synchronize`）、`gpu_encode_calls` 与 `gpu_raw_h2d_ms` 字段输出、逐密文数组与整数双形态 `doublings`，以及 `unlink_bundle_after` 默认 `false` 兼容。
- **T2（`cls_head` 冻结、重打包与数学等价）**：微型随机权重与合成激活通过 `r29c_cls_head` 的解析、类型检查、`tanh(deg=127)` 冻结与 `q50p25` 重打包（核对合法刷新计划且内部 Boot 数满足 `1 <= boots <= 3`），并核对 `MockBackend` 输出槽 `[0, 128]` 与独立 NumPy 参考误差满足 `1e-12 + 1e-12 * |ref|`。
- **T3（181 阶段链清单与生命周期校验）**：校验 12 层 + `cls_head` 清单恰好含 `109` 个 `plan`、`12` 个 `sum`、`60` 个 `refresh` 阶段；`refresh_qkv_l{l}` 使用长度为 `9` 的逐密文 `doublings` 数组；`mask_0` 在 `L0`–`L10` 存活且仅在 `L11` 释放；全部缓冲先定义后使用且仅释放一次；最终仅剩 `["logits_0"]`；`bundle_id` 109 个互异；`unlink_bundle_after` 透传正确。
- **T4（均衡 16 样本选择器）**：在合成 256 条标签分布上校验 `select_heldout16` 包含 `rep4`、严格 `8` 负 `8` 正、无重复、索引全在 `[0, 256)` 内且确定性可复现。
- **T5（判定器与篡改拦截）**：校验 `stage_verdict` 正确区分 `R29C_A800_COMPLETE` / `R29C_A800_COMPLETE_PARTIAL` / `R29C_A800_FAILED`，并拦截 `intermediate_decryptions != 0`、`gpu_encode_calls == 0`、Boot 轨迹失配、旋转键缺失、或 `formal_security != "NOT_MET"`。

回归命令（须全部零失败、零报错，仅 R19d T4 与 R19e T6 因历史扫描件缺失按规格预期跳过）：
- 运行 `test_r29c_bert_base_12l_e2e.py`（5/5）及全部 33 组现役回归（`test_r15b`–`test_r29b`）。

### 4.2 Mac 离线准备阶段（`prepare`）

命令入口：`python3 -m arranger.experiments.r29c_bert_base_12l_e2e_eval prepare --model ~/.cache/pt_agent_models/bert-base-sst2 --output <R29C_OUT>`（每项重子任务经独立子进程执行，单进程峰值 RSS 严格 `<= 4.0 GiB`）。

必须全部通过方能放行 A800：
1. **256 条留出整网明文精度**：冻结 12 层 + 加密 `cls_head`（`tanh deg=127`）在全部 256 条授权留出样本上与精确 PyTorch（含精确 `pooler + classifier`）相比：
   - 分类 Top-1 一致数 `>= 255/256`（并记录精确与近似准确率）；
   - 所有 12 层与 `cls_head` 非线性定义域越界总数 `== 0`。
2. **模板重打包与跨层 Boot 安全核验**：
   - 全部 109 个实例归入 `13`–`24` 个模板组；768 宽 `cls_head` 内部 Boot 数 `== 3`；
   - 256 条留出样本在全部内部（含 `cls_head`）与边界 Boot 入口峰值 `<= 0.85`，`sites_over_1p00 == 0`。
3. **28-bit 编码审计**：覆盖全部模板代表及边界折算代表实例（至少全部唯一模板 + L0 全部 9 实例 + 最高 `k_ffn` / 最高 `k_out` 层的 FFN 与 LN2 实例），每例 28-bit 量化相对 L2 误差 `<= 1e-3`。
4. **109 阶段零胶水端到端理想回放**：在 `rep4`（4 条样本）上严格按 181 阶段清单逐站交接槽数组（无中间解包重打包），最终 `cls_head` 输出槽 `[0, 128]` 与独立未拆分冻结张量前向（12 层 + `tanh deg=127` + `classifier`）逐元素误差满足 `<= 1e-11 + 1e-11 * |ref|`（同时记录每层与全链最大绝对误差与是否满足 `1e-12 + 1e-12 * |ref|`）。
5. **打包上传工件**：生成 `<R29C_OUT>/stage/`，仅包含模型权重、冻结表、模板重打包包、16 条链式输入夹具与 `selection.json`（不含任何 `data.bin`），体积可控在 `< 1.5 GiB`。

### 4.3 西南一区 A800 实测阶段（`a800`）

1. **前置编译新客户端**：在西南一区使用锁定 `$HOME/poseidon-sw/sdk/` 与西南一区现有 `GCC 12.3.0` / `CUDA 12.3` 工具链（含 `CUDA 12.3 Update 2`、`nvcc 12.3.107`、`CUDA Runtime 12.3.101`）仅编译单文件 `poseidon_s2c_plan_runner.cpp` 为 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner_r29c`（原二进制不动，底层库重编 `0`）。若该二进制及通过 `R29C_MAC_PASS` 验收的 `stage/` 工件已存在且源码/内容未变，可直接复用，无需重编客户端或重跑 Mac `prepare`。
2. **四级 GPU 队列调度与主机内存配额**：实测 109 个阶段在 `/dev/shm` 暂存全部 `data.bin` 峰值约 `85–95 GiB`，默认 `-c 8` 分配的 `61.695 GiB` 主机内存配额会导致 `Errno 12`。已通过 `srun --test-only` 验证西南一区独占队列 `dzagexclu12`（`gpu9` 单节点 `2 TiB` 内存、单卡均摊 `256 GiB`）原生放行 `-c 8 --mem=200G`（而共享队列 `dzagnormal` 受 `DefMemPerCPU` 拒绝 `-c 8 --mem=200G`）。因此按以下优先级调度（禁止干扰同期其他作业）：
   - 优先级 1：西南一区独占队列 `dzeshell` · `dzagexclu12` 有空闲卡 → `srun -p dzagexclu12 --gres=gpu:1 -c 8 --mem=200G --time=03:00:00`；
   - 优先级 2：若 `dzagexclu12` 满载，依次实查西南一区 `dzagnormal` 与华东四区 `qdagnormal` 是否同时满足“有空闲卡且 `srun --test-only` 放行 `--mem=200G`”；命中则上；
   - 优先级 3：均未命中 → 排西南一区独占队列 `dzeshell` · `dzagexclu12`（`-c 8 --mem=200G --time=03:00:00`，支持 `--resume` 断点续跑，作业自动退出后核查本人 `squeue` 无本轮残留）。
   注：`slurm_a800.py` 保持零改动（`--mem=200G` 在 R29c 启动命令行传入）；`r29c_bert_base_12l_e2e_eval.py` 与 `verify_a800` 接受实际命中的合法单卡 A800 分区/节点并如实记录。
3. **Singularity 兼容的编译中转与节点本地 `/dev/shm` 暂存策略（零改锁定 `hecate-opt`）**：
   - 作业启动后检测 `/dev/shm` 可用空间与 Slurm 主机内存配额（均 `>= 150 GiB` 时使用 `/dev/shm/r29c-$SLURM_JOB_ID`，否则回退 `${TMPDIR:-/tmp}/r29c-$SLURM_JOB_ID`），设置 `trap 'rm -rf "$SCRATCH"' EXIT`。
   - 锁定 `hecate-opt` 容器使用 `--contain` 仅映射 `$HOME/poseidon-sw`（华东四区为 `$HOME/poseidon-a800-5473110`），容器内不含 `/dev/shm` 挂载点。因此 `14` 次 `hecate-opt` 模板发布编译必须**逐个**在锁定工具链根目录下的临时中转目录（如 `$HOME/poseidon-sw/runs/r29c/compile-tmp/<template>`）执行；单个模板编译与审计完成后，立即将轻量审计产物（`runtime-plan.json`、`runtime-plan-only-audit.json`、`agent_boot_trace.json`、`compilation.json`、`bundle/manifest.json`）拷贝至 `a800-evidence/`，将完整模板目录（含 `data.bin`）移至 `$SCRATCH/compiled/<template>`，并立即删除 `compile-tmp/<template>`，确保 `/work` 任意时刻至多暂存单个模板的 `data.bin`（`<= 2.0 GiB`），全过程 `/work` 新增占用 `<= 3 GiB`。
   - 每个模板组内的全部零重编复绑完成后，立即删除 `$SCRATCH/compiled/<template>` 中不再被复绑读取的中间副本（保留被链清单直接引用的代表实例 `data.bin`），将 `/dev/shm` 峰值压在 `<= 95 GiB`。全部 `95` 次纯 Python 零重编复绑与 `poseidon_s2c_plan_runner_r29c` 均直接在宿主机运行，直接读写 `$SCRATCH`（`/dev/shm`），无需进入 Singularity 容器；`a800-evidence/` 仅持久化 `plan.json`、审计、夹具、报告、解码输出与轨迹，不含任何 `data.bin`。
4. **三项顺序子实验（同卡、锁定 `s2c-first-degree59-da2-q50p25`、`--rotation-limit 160`）**：
   - **子实验 1A（同计划 CPU vs GPU 明文编码等价冒烟，`l0_q` × `rep4` 4 样本）**：
     - 对同一份已编译 `l0_q` 计划与 `data.bin`，分别运行 `--backend cpu` 与 `--backend gpu`；
     - 验收：`gpu_encode_calls == encode_count > 0`、`gpu_encode_ms > 0`、GPU `shared_init_ms < CPU shared_init_ms`；由于两次独立运行的 RLWE 密钥与编码噪声在复平面上具有随机相位角（在 Run3–Run5 中复数模长均稳定处于 `1.93e-6`–`3.22e-6`），校验 CPU 与 GPU 解码结果的**全槽复数最大绝对差 `<= 1e-5`**（严格处于原 CKKS 绝对噪声底 `1e-5` 之内，不再按实/虚轴拆分人造上限）且相对参考的最坏 `J` 差值 `|J_gpu - J_cpu| <= 0.05`（原逐槽 CKKS 容差 `1e-5 + 1e-4 * |ref|` 仍独立逐槽核验、不放宽）。
   - **子实验 1B（Layer 0 九阶段 GPU 编码全链门禁，`rep4` 4 样本）**：
     - 复用 Layer 0 已编译与复绑的 9 个计划阶段（含 1 个 `sum` 与 4 个 `refresh`：`refresh_qkv_l0`、`refresh_ctx_l0`、`refresh_h1_l0`、`refresh_dsum_l0`，以 `res_ln2_chained/layer_0` 为终止 `plan` 阶段，无 `refresh_out_l0`），其夹具参考与解码输出均为折叠幅值 `2^(-k_{0,out}) * y_0`（评测相对精确/近似 L2 与余弦时按 `2^(+k_{0,out})` 还原，原逐槽 CKKS 容差严格对照折叠夹具参考）；
     - 使用 `--chain --backend gpu` 执行 Layer 0（`intermediate_decryptions == 0`、`unlink_bundle_after = false` 以便子实验 2 直接复用 Layer 0 产物）；
     - 验收：`shared_init_ms <= 300,000 ms`、`gpu_encode_calls > 0`、`online_median_ms <= 12,000 ms`、峰值活分配 `<= 68 GiB`、相对近似输出 L2 `<= 0.02`、余弦 `>= 0.999`、全部原生 Boot 逐站匹配。若失败立即停机并报告，避免无效执行 12 层。
   - **子实验 2（完整 12 层 BERT-base + 加密 `Pooler + Classifier` 181 阶段端到端真密文推理，`heldout16` 16 样本）**：
     - 完成剩余模板发布编译与全部 `109 - T` 次零重编复绑（写入 `$SCRATCH`，清单内 `plan` 阶段置 `"unlink_bundle_after": true`）；
     - 单次调用 `poseidon_s2c_plan_runner_r29c --chain <manifest12.json> --backend gpu --s2c-profile s2c-first-degree59-da2-q50p25 --rotation-limit 160`；
     - 全部 16 条样本仅在 `L0` 入口对称加密一次、在 `cls_head` 出口解密一次，中间解密 `0` 次。

### 4.4 Mac 独立复核阶段（`verify_a800`）

回传全部证据（排除 `*.bundle/data.bin`）至 Mac 后，运行 `python3 -m arranger.experiments.r29c_bert_base_12l_e2e_eval verify_a800 --output <R29C_OUT>`，独立重算并逐项核对：
- 全部 `109` 个实例的 `RuntimePlan`、审计报告、`bundle_id` 唯一性、模板编译/复绑计数（`hecate_opt_invocations`）与 `agent_boot_trace.json`；
- 子实验 1A（CPU/GPU 8 次解码）、子实验 1B（4 次解码）、子实验 2（16 次解码）的每一条运行轨迹 `*.rank0.csv` 的逐站原生 Boot 计数（无主机通信、无主机 Boot、无私钥辅助刷新）；
- 子实验 2 的 16 条解码 logit（槽 `0` 与槽 `128`）与精确 PyTorch（`fp32`）及近似参考的相对 L2、余弦、Top-1 一致数与 SST-2 分类准确率；
- 独立复算所有子实验的原逐槽 CKKS 容差（`1e-5 + 1e-4 * |ref|`）通过数与最坏 `J`，核对 `a800-summary.json` 一致并写入 `a800-verification.log`。

---

## 5. 验收标准与状态判定

### 5.1 子实验 2（12 层 + 分类头 16 样本端到端）核心验收项

| 类别 | 指标 | 达标标准 |
| --- | --- | --- |
| 密文链路完整性 | 中间解密次数 / 主机 Boot / 私钥辅助刷新 | `0` / `0` / `False` |
| 密文链路完整性 | 解码样本数与全站原生 Boot 轨迹复核 | `16/16` 解码且 `100%` 逐站核验通过 |
| 模板复用与编码 | 模板编译数 / 零重编复绑数 | `<= 24` 编译、`>= 85` 复绑、`109` 独立 `bundle_id` |
| GPU 明文初始化 | `gpu_encode_calls` 与 `shared_init_ms` | 等于 109 阶段总编码数且 `<= 1,800,000 ms`（`<= 30 min`） |
| 端到端分类质量 | 相对精确 PyTorch Top-1 一致率 | `>= 15/16`（`>= 93.75%`） |
| 端到端分类质量 | 相对近似参考 Top-1 一致率 | `>= 15/16`（`>= 93.75%`） |
| 端到端分类质量 | 2 维 logit 相对近似参考 L2 中位 / 精确参考中位 | `<= 0.05` / `<= 0.15` |
| 显存（性能门禁） | 单卡 A800 峰值活分配显存 | `<= 72.0 GiB` |
| 时延（性能门禁） | 12 层 + 分类头单样本在线中位耗时 | `<= 180.0 s` |

### 5.2 最终状态枚举

- **`R29C_MAC_BLOCKED`**：Mac `prepare` 任一门禁失败或测试失败（禁止启动 A800）。
- **`R29C_A800_BLOCKED`**：A800 阶段编译/运行异常中断、子实验 1A/1B 门禁失败或复核失败。
- **`R29C_A800_COMPLETE`**：子实验 1A、1B 与子实验 2 的完整性、精度、GPU 编码加速、显存与时延全部达标，且 Mac `verify_a800` 退出码 `0`。
- **`R29C_A800_COMPLETE_PARTIAL`**：子实验 1A、1B、子实验 2 全部完整性与分类质量达标且 Mac `verify_a800` 退出码 `0`，但显存、时延或初始化耗时三项性能门禁中恰好有一项未达标。
- **`R29C_A800_FAILED`**：分类质量未达标，或性能门禁有两项及以上未达标。
- **独立强制单列项**：所有状态均须单独报告子实验 1A（CPU/GPU）、1B（L0）、2（12L+head）的原逐槽 CKKS 容差通过数，以及 `formal_security = "NOT_MET"`。

### 5.3 横向对照表要求（汇报时须同表给出）

汇报及 `STATUS.md` 必须附横向对照表（清晰注明计时口径、层数与是否含加密分类头）：
- 仓库历史 `v6`（12 层无加密分类头、原 HE 容差未过）：单层 `6.304 s` / 12 层 `76.417 s`；
- 仓库历史 `packed`（12 层无加密分类头、原 HE 容差未过）：单层 `5.391 s` / 12 层 `64.858 s`；
- 本线 `R29b`（Layer 0 九阶段同上下文、CPU 编码）：`shared_init 3,741.104 s`、在线 `10.362 s`；
- 本线 `R29c`（子实验 1B Layer 0 + 子实验 2 全 12 层 + 加密分类头，GPU 编码、0 中间解密）：实测 `shared_init`、逐层在线中位、全网在线中位/P95、峰值显存、16 样本真密文 SST-2 准确率与精确 PyTorch 一致率。

---

## 6. 交付与登记

1. 原地更新 `DSL/DSL_agent/docs/arranger/STATUS.md`（按模板置顶记录）。
2. 追加一行记录至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`（包含 `run_id`, `round="R29c"`, `model="bert-base-sst2-12l-e2e"`, `mode`, `git_rev`, `metrics`, `artifacts_dir`, `ts`）。
3. 核查 `git diff --check` 通过、目标集群 `squeue -u lihaoyu26` 无本轮残留作业（保留并行其他作业如 `hefra-p2a`）、`/dev/shm` 临时目录与 `compile-tmp` 已清理、`/work` 剩余空间健康，并在汇报中给出：改动文件 + 测试输出 + 队列命中与作业记录 + 与 spec 不一致之处 + 未完成项 + 原逐槽 CKKS 容差与 `formal_security = "NOT_MET"`。

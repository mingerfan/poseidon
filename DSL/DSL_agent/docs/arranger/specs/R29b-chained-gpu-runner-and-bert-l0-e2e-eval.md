# R29b：`O_Res_LN1` 单自举显存修复、同上下文链式 GPU 运行器与 BERT-base Layer 0 零中间解密端到端实测

- **轮次**：`R29b`（`stage_plan.py` 单割旁路 1-Boot 修复 + `poseidon_s2c_plan_runner.cpp` 同上下文多阶段密文链式扩展 + 西南一区 `gpu9` BERT-base Layer 0 零中间解密真密文闭环实测）
- **前置基线**：`R29a`（布局闭环与 12 层模板清点完成，9 阶段理想回放 `1.15e-14`，但 `O_Res_LN1_from_token` 因 `stage-cut` 错切至 3 Boot 导致显存 `45.379 GiB`，且分模块重复 PCIe 传输使单层合计为 `10.628 s`）
- **工作区**：`/Users/lhohy/Projects/Poseidon`（分支 `lhy-agent-dsl`）
- **目标计算集群**：西南一区 `dzeshell.hpccube.com:65032`（独占队列 `dzagexclu12`，节点 `gpu9`，单卡配比 `-c 8 --gres=gpu:1`，单次自动退出 `srun`）。**已获用户明确批准扩展并仅重编单文件客户端 `poseidon_s2c_plan_runner.cpp`**（严禁改动或重编 Poseidon / CKKS Runtime / Dacapo / `libposeidon_shared.so` / `hecate-opt`）。

---

## 1. 背景与目标

1. **修复 `O_Res_LN1_from_token` 3-Boot 错切与 45.38 GiB 显存阻塞**：
   - R29a 诊断确认，在 `poseidon_gpu32768_s2c_q50p25` 下，对 `LayerNorm1` 内部单条 `variance`（`safe`）密文放置 **1 次 Boot** 即可满足全图深度要求（3 条 `centered` 支路余量充足，无需自举），使规划目标由 `2,706,418 us`（3 Boot）降至 `~2,150,000 us`（1 Boot），同时令 `O` 投影 2,304 条明文编码层级大幅下移，预期将峰值显存压回 `<= 32.0 GiB`。
2. **扩展自有单文件运行器支持同上下文多阶段 GPU 密文串联（`--chain`）**：
   - 在 `runners/poseidon_s2c_plan_runner.cpp` 新增 `--chain MANIFEST --s2c-profile ID` 模式：全链共享同一个 CKKS 上下文、重线性化键、所有阶段旋转键并集及原生 S2C Boot 参数；按“阶段在外、样本在内”执行，每阶段结束后立即释放该阶段明文编码包以将峰值显存控制在单阶段水平；阶段间直接在 GPU 显存交接密文，支持原生 GPU `sum`（`AddCC` 累加）与 `refresh`（原生 GPU `Boot` + `k` 次 `AddCC` 加倍还原，零层级损失、零主机传输、零中间解密）。
3. **首次在西南一区 `gpu9` 跑通 BERT-base Layer 0 零中间解密全 9 阶段真密文串联**：
   - 验证 1-Boot `O_Res_LN1_from_token` 单独显存达标（`<= 32.0 GiB`），并在同卡单次作业中完成 Layer 0 全 9 阶段（`x_in -> Q/K/V -> CoreAttn -> O_Res_LN1 -> FFN s0/s1/s2 -> sum -> Res_LN2 -> x_out`）4 条授权 SST-2 样本的**真密文端到端闭环实测**（入口加密一次、出口解密一次、中间解密为 `0`），直接为下一轮 `R29c` 12 层整网 + 分类头真密文评测提供已验收的 `--chain` 执行底座。

---

## 2. 范围与硬边界

### 2.1 允许改动的文件白名单

生产代码（仅 4 个文件）：
1. `DSL/DSL_agent/scripts/arranger/stage_plan.py`（在 `candidates()` 增补单割旁路候选 `"stage-cut+bypass"`）
2. `DSL/DSL_agent/scripts/arranger/runners/poseidon_s2c_plan_runner.cpp`（向后兼容保留全部既有 CLI 模式，新增 `--chain MANIFEST` 模式）
3. `DSL/DSL_agent/scripts/arranger/lower.py`（仅在调用 `transformer_lower.dispatch` 时将 `frozen_approximations[op.outputs[0]]['coefficients']` 透传给 `act` 算子，与独立导出包行为对齐）
4. `DSL/DSL_agent/scripts/arranger/kernels/transformer.py`（仅在 `apply()` 的 `method == 'cheb'` 分支向 `act_cheb` 转发 `coefficients=a.get('coefficients')`）

新增实验与测试文件（2 个文件）：
5. `DSL/DSL_agent/scripts/arranger/experiments/r29b_bert_l0_chained_e2e_eval.py`
6. `DSL/DSL_agent/scripts/arranger/tests/test_r29b_chained_gpu_runner_and_bert_l0.py`

文档更新（1 个文件）：
7. `DSL/DSL_agent/docs/arranger/STATUS.md`

### 2.2 严禁事项

- 严禁修改白名单以外的任何既有生产文件或既有 **32 组**现役回归测试（`test_r15b`–`test_r29a` 必须零改动通过）。
- 严禁修改或重编 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`libposeidon_shared.so` 与 `hecate-opt`；只允许在西南一区编译自有单文件 `poseidon_s2c_plan_runner.cpp` 为独立新可执行文件 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner_r29b`（保留原锁定二进制 `poseidon_s2c_plan_runner` 不覆盖）。
- 严禁在华东四区（`qdeshell`）运行任何计算或 Slurm 操作（仅允许登录节点一次性只读拷贝约 48 MB 既有预编译 `.a` 归档与头文件至西南一区 `$HOME/poseidon-sw/sdk/`）。
- 严禁在西南一区留存常驻占位作业；统一使用单次自动退出 `srun -p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1`，结束后核验 `squeue -u lihaoyu26` 为空。
- 严禁打印、提交或外传任何 SSH 私钥内容（西南一区私钥 `~/.ssh/lihaoyu26_dzeshell.hpccube.com_RsaKeyExpireTime_2027-03-10_16-37-46.txt`，参数 `-p 65032 -o PubkeyAcceptedAlgorithms=+ssh-rsa -o BatchMode=yes`）。
- 严禁在任何阶段之间执行“中间解密再加密”；严禁放宽数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；单列汇报原逐槽容差通过数与 `formal_security = "NOT_MET"`。
- 严禁读取 SST-2 `validation` 或 CIFAR `test[0:9000]`；严禁调用 DeepSeek API、下载新权重、执行 `git commit` / `git push` / 建 PR。
- Mac 单进程峰值 RSS 上限 **`4.0 GiB`**，所有 Mac 命令单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。

---

## 3. 技术规格

### 3.1 `stage_plan.py` 单割旁路候选（`"stage-cut+bypass"`）

在 `stage_plan.candidates(...)` 的 `model.scale_model is not None or model.s2c_range_cap is not None` 分支中，在生成 `stage-cut` 与 `stage-cut+prune` 之后新增单割旁路寻优（保持 `stage_cut` 自身 DP 与所有 0-Boot / 多割路径完全不变）：

1. 触发条件：仅当 `result.get("stage-cut")` 包含有效 `placement`，且 `len(stage_cut_pl.cuts) == 1`、`stage_cut_pl.boots > 1` 时触发。
2. 算法：
   - 令 `n = len(dag.kind)`、`drop = [model.mul_drop(k) for k in dag.kind]`；
   - 一次逆拓扑扫描计算每节点到任意最终输出的最大乘法级降 `rem_drop[nid] = max((drop[u] + rem_drop[u] for u in users[nid] if u < n), default=0)`；
   - 一次正拓扑扫描计算无自举层级 `lvls[nid]`（输入为 `model.input_level`，计算节点为 `min(lvls[a] for a in args) - drop[nid]`）；
   - 遍历 `sorted(set(lbls))` 中每个阶段标签 `cut_lbl`：构造 `refreshed` 仅包含满足 `lbls[nid] <= cut_lbl`、`lvls[nid] < model.input_level`、`lvls[nid] - rem_drop[nid] < model.boot_in_level` 且存在 `u == n or lbls[u] > cut_lbl` 的活节点（自动跳过 `centered` 等无需自举的旁路支路）；
   - 若 `not refreshed` 或 `len(refreshed) >= stage_cut_pl.boots`，直接跳过；
   - 对剩余候选调用 `as_placement(dag, refreshed, model, cuts=[cut_lbl], max_depth=depth_placement.max_depth, node_peaks=node_peaks)` 与 `prune(...)`，记录按真实模拟目标（有 `atten_noise_weight` 与 `node_peaks` 时用 `_attenuation_objective`，否则用 `latency_us`）最优的可行候选；
   - 若找到严格优于当前已有候选的解，写入 `result["stage-cut+bypass"]`（含 `placement`、`boots`、`latency_us`、`removed`、`seconds`），随后交由既有 `_attenuation_objective` 计算与 `select(result)` 统一择优。
3. 预期效果：在 `O_Res_LN1_from_token` 上自动选中 `LayerNorm1` 内部单条 `variance` 节点，将 `planned_boots` 从 `3` 降至 **`1`**。

### 3.2 `poseidon_s2c_plan_runner.cpp` 同上下文链式执行模式（`--chain`）

保持全部既有 CLI 模式及返回码完全兼容，新增：

```text
runner --chain MANIFEST --s2c-profile ID [--backend cpu|gpu|auto] [--rotation-limit N]
```

#### `MANIFEST` JSON 契约（`format_version == 1`）
```json
{
  "format_version": 1,
  "spec": "/path/to/operator-spec.json",
  "fixtures": ["/path/sample0.fixture.json", "..."],
  "reports": ["/path/sample0.report.json", "..."],
  "decodeds": ["/path/sample0.decoded.json", "..."],
  "traces": ["/path/sample0.trace.csv", "..."],
  "external_inputs": ["x_0", "x_1", "x_2", "mask_0"],
  "final_outputs": ["y_0", "y_1", "y_2"],
  "stages": [
    {
      "kind": "plan",
      "name": "l0_q",
      "plan": "/path/runtime-plan.json",
      "bundle": "/path/bundle_dir",
      "inputs": ["x_0", "x_1", "x_2"],
      "outputs": ["q_0", "q_1", "q_2"],
      "release": []
    },
    {
      "kind": "sum",
      "name": "ffn_sum",
      "terms": [["d0_0", "d1_0", "d2_0"], ["d0_1", "d1_1", "d2_1"], ["d0_2", "d1_2", "d2_2"]],
      "outputs": ["dsum_0", "dsum_1", "dsum_2"],
      "release": ["d0_0", "d0_1", "d0_2", "d1_0", "d1_1", "d1_2", "d2_0", "d2_1", "d2_2"]
    },
    {
      "kind": "refresh",
      "name": "refresh_q",
      "inputs": ["q_0", "q_1", "q_2"],
      "outputs": ["q_ref_0", "q_ref_1", "q_ref_2"],
      "doublings": 4,
      "release": ["q_0", "q_1", "q_2"]
    }
  ]
}
```

#### 运行器实现要点
1. **一次性预检与共享密钥**：
   - 读取 `spec` 与全部 `"plan"` 阶段的 `RuntimePlan`，对每个计划执行 `check_encode_backend`、`PlanVerifier::verify`、`verify_runtime_target` 与 `count_native_boots`；
   - 取全部计划 `requirements.keys` 的并集（`needs_relin` 与 `rotations`），校验 `rotations.size() <= rotation_limit`（默认 `--chain` 下允许命令行显式传入如 `--rotation-limit 160`），仅创建一次 CKKS 上下文、一次 `RelinKeys`、一次 `GaloisKeys`、一次 `PoseidonGpuApi` 与一次 `configure_s2c_bootstrap`（执行完整 `read_security_audit`）。
2. **一次性入口加密与预上卡**：
   - 对全部 `N` 条样本分别校验 `fixture.json`（`format_version == 1`、原容差 `1e-5 / 1e-4`、输入/输出数量与 `external_inputs` / `final_outputs` 一致）；
   - 将 `external_inputs` 加密为 `level = installed.output_level (30)`、`scale_log2 = 40` 的密文并一次性传入 GPU `Device`（存入各样本的活密文表 `live[sample][buf_name]`），计入 `input_encryption_ms`（不计入阶段在线执行）。
3. **阶段在外、样本在内的低显存链式执行**：
   - 维护每样本 `live[sample]`（`unordered_map<string, PoseidonGpuValue>`）、每样本 `online_execution_ms`、每样本 `stage_timings`、内部 Boot 与边界 Boot 计数及追踪 CSV；
   - **`kind == "plan"`**：
     - 构造局部 `EagerSession` 并调用 `initialize(bundle, slots)`（明文初始化耗时记入共享初始化，不计入样本在线耗时）；
     - 扩展 `EagerSession::run_device(device_inputs, trace)`：对每个 `external_inputs[i]`，若在 `per_sample_` 存在对应的 `Host -> Device` `CommAction::Transfer`，跳过该条主机传输与对应 `ReleaseOp`，直接将来自 `live[sample]` 的 GPU `Device` 密文绑定并校验至目标 `Device` `ValueId`（零 PCIe 拷贝、零中间解密）；
     - 对所有样本依次运行 `run_device`，把 `final_outputs` 的 GPU `Device` 密文直接写回 `live[sample][outputs[i]]`，按 `release` 释放不再需要的缓冲区，并记录本阶段 `waterline_measurements().devices[0].allocated_peak`；
     - 离开作用域立即析构 `EagerSession` 并调用 `api.drain()`，确保释放本阶段全部明文编码后再进入下一阶段。
   - **`kind == "sum"`**：
     - 在 GPU `Device` 上对 `terms[i]` 的多条同层级密文依次调用 `api.compute(AddCC, {acc, next})` 生成 `outputs[i]`，耗时计入样本 `online_execution_ms`，并释放 `release` 列表中的缓冲区。
   - **`kind == "refresh"`**：
     - 对每条输入 GPU 密文（`level = installed.input_level_min (5)`，`place = Device`）调用原生 GPU `Boot`（`ComputeKind::Boot`，`BootImplementation::Native`，`operator_profile = profile`，输出 `level = installed.output_level (30)`、`scale_log2 = 40`、`place = Device`），随后执行 `doublings`（`k >= 0`）次 `api.compute(AddCC, {cur, cur})` 还原 `2^k` 倍率（保持 `level = 30`、零层级消耗、零主机传输）；
     - 累加 `boundary_boot_instructions += inputs.size()`，耗时计入样本 `online_execution_ms`，并释放 `release` 列表中的缓冲区。
4. **一次性最终解密与汇报**：
   - 所有阶段完成后，仅对 `final_outputs` 调用 `host_output` + `decryptor.decrypt` + `encoder.decode`，写出与既有格式兼容的 `decoded.json` 和 `report.json`，并包含：`intermediate_decryptions: 0`、`host_boot_instructions: 0`、`secret_key_assisted_refresh: false`、`internal_boot_instructions`、`boundary_boot_instructions`、`native_boot_instructions`、`online_execution_ms`、`stage_timings`、`stage_peak_allocated_bytes`、`rotation_key_basis`、`comparison`、`formal_security: "NOT_EVALUATED"`。

### 3.3 西南一区单文件运行器构建（`$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner_r29b`）

1. 在西南一区创建 `$HOME/poseidon-sw/sdk/`（不触碰 `$HOME/hefra-tier1/` 及原有 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner`）。
2. 从华东四区登录节点一次性只读拷贝已核实的 48 MB 预编译依赖（零华东四区计算）：
   - `gpu-api-35b3053b/build/{libposeidon_gpu.a,libposeidon_runtime_gpu_api.a,libposeidon_s2c_boot.a,libruntime_core.a,libruntime_plan_json.a}`
   - `gpu-api-35b3053b/build/poseidon/util/config.h`
   - `native/fmt` 与 `native/spdlog`
   - 配合本地仓库既有头文件（`src/`, `third_party/rmm/include`, `third_party/cccl/{thrust,libcudacxx/include,cub}`, `third_party/nvtx/c/include`, `third_party/ckks-runtime/`）。
3. 在西南一区使用 `/public/software/compiler/gcc/12.3.0/bin/g++ -std=c++20 -O2 -fopenmp`（配合 `/public/software/compiler/nvidia/cuda/11.8/{include,lib64}` 与 `$HOME/poseidon-sw/lib/libposeidon_shared.so`）编译单文件 `poseidon_s2c_plan_runner.cpp` 为 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner_r29b`，并做 `ldd` 零缺失与 `--help` 冒烟核验。

### 3.4 BERT-base Layer 0 边界衰减折叠与端到端实测（`experiments/r29b_bert_l0_chained_e2e_eval.py`）

1. **零深度边界衰减折叠（仅用 256 条授权校准样本确定 `k`，并在 256 条授权留出样本核验零越界）**：
   - 定义 `k_for(peak) = 0 if peak <= 0.30 else max(0, math.ceil(math.log2(peak / 0.30)))`（留出安全裕度，核验 256 条留出样本在所有边界 Boot 入口严格满足 `<= 0.36`）：
     - `Q`: `k_q = k_for(peak_Q)`，权重 `W_Q, b_Q` 乘 `2^(-k_q)`，边界 `refresh_q` 加倍 `k_q` 次；
     - `K`: `k_k = k_for(peak_K)`，权重 `W_K, b_K` 乘 `2^(-k_k)`，边界 `refresh_k` 加倍 `k_k` 次；
     - `V` 与 `AttnOut`: `k_ctx = k_for(peak_ctx)`，`k_v = max(k_for(peak_V), k_ctx)`；权重 `W_V, b_V` 乘 `2^(-k_v)`，边界 `refresh_v` 加倍 `k_v - k_ctx >= 0` 次（`CoreAttn` 零改代码自动输出 `AttnOut / 2^(k_ctx)`），边界 `refresh_ctx` 加倍 `k_ctx` 次还原精确 `AttnOut`；
     - `H1`: `k_h1 = k_for(peak_H1)`，`O_Res_LN1_from_token` 的 `ln1.w, ln1.b` 乘 `2^(-k_h1)`，边界 `refresh_h1` 加倍 `k_h1` 次还原精确 `H1` 并共享给 `FFN s0/s1/s2` 与 `Res_LN2_chained`；
     - `D_sum`（`2026-12-13` 修订以通过 28-bit 编码审计）：`k_ffn = k_for(peak_Dsum)`（`D_sum = D_s0 + D_s1 + D_s2`，不含 `ffn.b2`）。保持三片 `FFN1024` 的 `ffn.w2` **原值不缩放（`1.0×`）**，将 `2^(-k_ffn)` 统一折叠进 `FFN1024` 的 `gelu` 冻结 Chebyshev 标量系数（`coefficients * 2^(-k_ffn)`，零额外深度、零额外算子、保持 `planned_boots == 4` 及三片 1 编译 + 2 零重编复绑，避免缩小 3,072 条 `W2` 对角线导致 28-bit 量化误差放大）；边界先 `sum` 合并为 3 条密文再 `refresh_dsum`（仅 3 次 Boot！）加倍 `k_ffn` 次还原精确 `D_sum`；
     - `Res_LN2_chained`: 接收 `res`（`H1`）与 `ffn_sum`（`D_sum`）共 6 条 `multi_feature` 密文，执行 `p = bias(ffn_sum, b=W["ffn.b2"], axis=2)` -> `r = add(p, res)` -> `y = layernorm(r, ...)`，直接输出最终未衰减 `x_out` 解密验收。
2. **Mac `prepare` 阶段**：
   - 验证修复后的 `O_Res_LN1_from_token` 规划结果为 **`planned_boots == 1`**；
   - 生成 Layer 0 全部 9 个链式实例包（5 模板 + 4 复绑：3×`Linear768_to_token`、1×`CoreAttn`、1×`O_Res_LN1_from_token`、3×`FFN1024`、1×`Res_LN2_chained`）与 4 条代表样本（`p10, p35, p65, p95`）端到端夹具；
   - 256 条留出样本验证所有内部与边界 Boot 入口严格 `<= 0.36`（零越界）；
   - 执行 **全 9 阶段 + 边界缩放/还原零胶水理想回放**，核验最终 `x_out` 与未拆分 Layer 0 近似前向最大绝对差 `<= 1e-12`；
   - 核验 28-bit 编码审计与 1-Boot `O_Res_LN1_from_token` 独立理想回放。
3. **西南一区 `gpu9` `a800` 阶段（单次自动退出 `srun -p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1 -t 01:30:00`）**：
   - 5 次发布编译 + 4 次零重编模板复绑（9 个 `bundle_id` 全局唯一）；
   - **子实验 1（解除 R29a 阻塞）**：用新运行器单计划模式运行 1-Boot `O_Res_LN1_from_token`（4 解码 + 4 原生 Boot），核验峰值活分配显存 **`<= 32.0 GiB`** 与相对 L2/虚部达标；
   - **子实验 2（Layer 0 零中间解密全 9 阶段真密文串联）**：用 `--chain` 运行 Layer 0 完整 9 阶段 + `sum` + 5 处 `refresh`（`4` 条 SST-2 样本，`113` 旋转键并集一次生成，每样本 `32` 内部 Boot + `18` 边界 Boot = `50` 原生 Boot，共 `200` 次原生 Boot，`intermediate_decryptions == 0`），记录各阶段耗时、单层总在线中位/P95、各阶段峰值显存及最终 `x_out` 相对近似/精确 Layer 0 的 L2 与余弦相似度；
   - 回传原始证据至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r29b/`（排除 `*.bundle/data.bin`），核验 `squeue -u lihaoyu26` 为空。
4. **Mac `verify_a800` 阶段**：
   - 独立复核子实验 1（4 解码 + 4 原生 Boot + 显存 `<= 32 GiB`）与子实验 2（4 端到端解码 + 200 原生 Boot + 4 次零重编复绑 + 零中间解密审计 + 最终 `x_out` 相对近似/精确 L2 与余弦相似度）；
   - 单列汇报子实验 1（`x/4`）与子实验 2（`y/4`）原逐槽 CKKS 容差通过数及 `formal_security = "NOT_MET"`。

---

## 4. 定向测试与回归验收

### 4.1 新增定向测试（`arranger/tests/test_r29b_chained_gpu_runner_and_bert_l0.py`，T1–T5）

- **T1（`stage-cut+bypass` 1-Boot 选型与无回归）**：在合成深度-11 归一化型 DAG（及 `O_Res_LN1_from_token` 结构）上验证 `stage_plan.candidates` 产出 `"stage-cut+bypass"` 且选中 **1 Boot**（跳过旁路支路）、目标值严格低于 3-Boot `stage-cut`；在无需旁路的多割/0-Boot DAG 上结果与既有行为一致。
- **T2（边界衰减折叠与 `k_v - k_ctx >= 0` / `GELU` 系数折叠恒等性）**：验证 `Q/K/V/AttnOut/H1/D_sum` 的 2 次幂边界缩放与加倍还原在合成微型层上逐槽误差 `<= 1e-12`，覆盖 `M_ctx > M_V` 与 `M_ctx <= M_V` 两种情形，验证 `FFN1024` 将 `2^(-k_ffn)` 折入冻结 `gelu` Chebyshev 系数（`ffn.w2` 保持 `1.0×`）在 `lower.py` 与导出包两条路径均精确等价且通过 28-bit 编码审计（`<= 1e-3`），并保持 `Q/K/V` 与 `FFN s0/s1/s2` 模板签名一致。
- **T3（`poseidon_s2c_plan_runner.cpp` `--chain` 契约静态检查）**：检查源码包含 `--chain`、`kind == "plan"` / `"sum"` / `"refresh"`、`run_device` 跳过冗余 `Host -> Device` 传输、`intermediate_decryptions`、`internal_boot_instructions`、`boundary_boot_instructions`、原生 GPU Boot + `AddCC` 加倍及 `EagerSession` 阶段析构释放，同时保留全部既有 CLI 模式。
- **T4（R29b 链式汇总与 fail-closed 校验）**：用合成 JSON 验证 `r29b_bert_l0_chained_e2e_eval` 对 `intermediate_decryptions != 0`、`host_boot_instructions != 0`、Boot 计数不符、`bundle_id` 重复及显存/耗时超限的判定。
- **T5（延迟导入守卫）**：独立子进程导入 `arranger.experiments.r29b_bert_l0_chained_e2e_eval`，断言 `sys.modules` 不含 `torch`、`transformers`、`arranger.export.gpu`、`arranger.transformer_tensor`。

### 4.2 回归命令（Mac Python 3.12）

执行 `test_r29b_chained_gpu_runner_and_bert_l0.py` 与全部 32 组现役回归（`test_r15b`–`test_r29a`，同 R29a 命令清单并追加 `test_r29a`、`test_r29b`）。

---

## 5. 阶段通过标准与登记

| 阶段 | 验收标准 |
| --- | --- |
| Mac 验收（`R29B_MAC_PASS`） | T1–T5 5/5 + 32 组现役回归全过（仅允许 R19d T4、R19e T6 预期跳过）；`O_Res_LN1_from_token` 规划为 `1` Boot；256 条留出样本在全部内部与边界 Boot 入口严格 `<= 0.36`；全 9 阶段零胶水闭环理想回放误差 `<= 1e-12`；28-bit 编码审计通过；Mac 单进程峰值 RSS `<= 4.0 GiB` |
| 西南一区 A800 验收（`R29B_A800_COMPLETE`） | 单文件运行器 `poseidon_s2c_plan_runner_r29b` 在西南一区零改底层库编译通过；5 编译 + 4 零重编复绑通过审计；子实验 1（1-Boot `O_Res_LN1_from_token`）峰值显存 `<= 32.0 GiB`；子实验 2（Layer 0 零中间解密端到端 9 阶段链式实测）4/4 解码、200/200 原生 Boot、`intermediate_decryptions == 0`、端到端相对近似 L2 `<= 2e-2` 且余弦 `>= 0.999`、单层链式在线中位 `<= 10.50 s`、峰值显存 `<= 68.0 GiB`；Mac 独立 `verify_a800` 通过；`squeue -u lihaoyu26` 为空（若全部真密文闭环通过但耗时或显存单项超限，如实判定 `R29B_A800_COMPLETE_PARTIAL`） |
| 独立安全与容差汇报 | 单列子实验 1（`x/4`）与子实验 2（`y/4`）原逐槽 CKKS 容差通过数与 `formal_security = "NOT_MET"` |

完成后原地置顶更新 `DSL/DSL_agent/docs/arranger/STATUS.md`，向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加 `round="R29b"` 登记，严禁 `git commit` / `git push`。

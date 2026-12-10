# R19a：升级 A800 GPU 底座至 `gpu-api @ 35b3053b`（32,768 槽原生 S2C-first 自举）与全链路实测规格

本规格经用户明确批准升级 A800 用户目录底层 GPU 工具链，将我们的执行底座从旧快照 `benchmark @ f07a964`（2026-11-22，`N=16384` / 8,192 槽、`hw=0`、`project_real=false`、`degree58-da2-scale45`）升级至最新原生自举分支 **`gpu-api @ 35b3053bf7146870a11183b9163d720e9763342e`**（2026-11-26，锁定 `ckks-runtime @ 369bdc55a8`），并在不修改任何底层库源码的前提下完成三项端到端目标：

1. **A800 隔离构建与 S2C-first 冒烟验收**：在独立目录构建 `gpu-api @ 35b3053b` + `ckks-runtime @ 369bdc55a8`（并行 Galois 密钥生成、D2D 参数根表、共享 C2S/S2C QP）与我们的轻量 C++ 客户端 `poseidon_s2c_plan_runner`，复用既有 `hecate-opt @ 5e91402`（以 `--runtime-plan-plaintext-schedule=eager --runtime-plan-memory=true --runtime-plan-memory-reuse=true` 输出非 Waterline 整数尺标 RuntimePlan V2/V3，绕开 `gpu-api @ 35b3053b` 尚未实现的 Waterline 原生 Boot 预检，同时完整保留 `ReleaseOp` 显存复用与 `.bundle`）；实测 A800 上 32,768 槽 `s2c-first-degree22-da3-q43-dnum4-real-only` 单次自举耗时、精度与真实三元密钥合规性；
2. **`poseidon_gpu32768_s2c` 档案与 V4 整数尺标发射/审计落地**：在 `pt_agent` 新增 32,768 槽 S2C-first 档案（`Q43/P22` 分层 P、`L23 → L5`、`S40` 统一整数尺标、`real-only` 实数投影）、`scale_mode="s2c_v4"` 发射与审计，保留所有既有 `poseidon_gpu8192` 与 CPU 路径 100% 兼容；
3. **双模型 A800 真机密文全链路对照**：用 `s2c-first-degree22-da3-q43-dnum4-real-only` + `NAF` 轮转密钥在 A800 上实跑冻结 **ResNet-20（`train:0`）** 与 **BERT Layer 0（`cal_0` + 3 条留出 SST-2 样本）**，直接检验 `real-only` 实部投影对虚部主导误差（R18a 中 `J_imag` 高达 `10,000–14,700`）的根治效果、BERT Tier-2 达标情况、32,768 槽 Boot 削减、A800 并行密钥生成与单次 Boot 提速，以及真实非零密钥与 `log₂(PQ) = 1775.35 < 1782 bit` 安全预算核验。

---

## 一、授权范围、保留资产与硬边界

- **用户已批准的 A800 工具链构建范围**：
  - 仅在华东四区既有作业 `5473110` 的独立用户目录 `/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 中拉取/解包并构建 **Poseidon `gpu-api @ 35b3053bf7146870a11183b9163d720e9763342e`** 与其锁定的 **`ckks-runtime @ 369bdc55a8`**（CUDA 11.8、SM80、Release）；
  - **完整保留既有 `f07a964` 目录与 `hecate-opt @ 5e91402` 原样不动**（`hecate-opt @ 5e91402` 已验证在无 `ckks.rns_moduli` / 浮点 `runtime.scale_log2` 属性且采用 `--runtime-plan-plaintext-schedule=eager` 时原生输出非 Waterline 整数尺标 RuntimePlan V2/V3，无需重编 LLVM/MLIR/Hecate）。
- **仓库内允许改动范围**：
  - 新增：
    - `DSL/DSL_agent/scripts/pt_agent/runners/poseidon_s2c_plan_runner.cpp`（与配套最小 `CMakeLists.txt`，仅调用 `gpu-api @ 35b3053b` 公开 C++ API `s2c_bootstrap.h`、`poseidon_gpu_api.h`、`ckks-runtime`）
    - `DSL/DSL_agent/scripts/pt_agent/compiler_profiles/poseidon_gpu32768_s2c/`（`operator-spec.json`、`moduli.json`、`compiler-profile.json`、`communication-profile.json`）
    - `DSL/DSL_agent/scripts/pt_agent/experiments/r19a_s2c_gpu_eval.py`
    - `DSL/DSL_agent/scripts/pt_agent/tests/test_r19a_s2c_gpu_v4.py`
  - 向后兼容扩展（既有 `qwen48`、`poseidon_gpu8192`、`poseidon_gpu8192_native` 行为 100% 不变）：
    - `DSL/DSL_agent/scripts/pt_agent/cost.py`
    - `DSL/DSL_agent/scripts/pt_agent/stage_plan.py`
    - `DSL/DSL_agent/scripts/pt_agent/plan.py`
    - `DSL/DSL_agent/scripts/pt_agent/backends/refresh.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/gpu.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_scale.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_boot.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/poseidon_gpu_fixture.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/templates/trace_model.py`
    - `DSL/DSL_agent/scripts/pt_agent/export/templates/compile_model.py`
  - 文档：仅原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`；结果与登记写入仓库外 `$PT_RESULTS/r19a/` 与 `$PT_RESULTS/registry.jsonl`。
- **严格不可变边界**：严禁修改仓库内 `third_party/`、`src/`、`ckks-runtime`、`Dacapo`、`compiler_profiles/poseidon_gpu8192/`、冻结模型权重、冻结近似系数、数学容差（`1e-12 + 1e-12 * abs(ref)`）、CKKS 原容差（`1e-5 + 1e-4 * abs(ref)`）、BERT Tier-2 口径（`rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）与既有测试断言。严禁使用随机输入校准模型或触碰 CIFAR `report`（`0..7999`）及 SST-2 `confirm / report`（`2000..3871`）；严禁调用 DeepSeek API、修改 SSH/网络配置、新建或取消 Slurm 作业、执行 `git commit / push / PR`。

---

## 二、阶段 1（A800）：构建 `gpu-api @ 35b3053b`、C++ 运行器与原生 S2C 冒烟

### 2.1 在 A800 隔离用户目录构建 `gpu-api @ 35b3053b`

在作业 `5473110`（`gpu4` 空载时）的 `/work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b/` 下：
1. 获取锁定提交 `poseidon @ 35b3053bf7146870a11183b9163d720e9763342e` 与 `third_party/ckks-runtime @ 369bdc55a8`，复用集群已有 CMake 3.26.4、CUDA 11.8.89、GCC 11.4.0、GMP / fmt / spdlog（与现有 `f07a964` 构建相同依赖路径，绝不装系统包）；
2. 构建目标：`poseidon_gpu`、`poseidon_runtime_gpu_api`、`poseidon_runtime_gpu_bootstrap_e2e`；
3. **官方原生自举冒烟**：在单卡 A800 上运行 `poseidon_runtime_gpu_bootstrap_e2e`（默认 Q43 双支 `s2c-first-degree22-da3-q43-dnum4` 与单实部 `s2c-first-degree22-da3-q43-dnum4-real-only`）：
   - 核验全部 32,768 槽最大复数误差 `≤ 1e-3`、真实非零三元主密钥（重量 `32,768`）与临时稀疏密钥（重量 `32`）、评估密钥 `log₂(PQ) = 1775.35 < 1782 bit`；
   - 记录 A800 实测单次 Boot 在线中位数（预期 `~31–35 ms`）与并行 setup 耗时，写入 `$PT_RESULTS/r19a/a800-s2c-smoke.json`。

### 2.2 独立客户端运行器 `DSL/DSL_agent/scripts/pt_agent/runners/poseidon_s2c_plan_runner.cpp`

因 `gpu-api @ 35b3053b` 内置的 `poseidon_gpu_qwen_e2e` 尚未接入 `configure_s2c_bootstrap`，在 `pt_agent/runners/` 新增独立客户端（链接 `poseidon_runtime_gpu_api`、`ckks_runtime::core`、`ckks_runtime::plan_json`，不改库源码）：

1. **CLI 接口**（与既有 R15b/R16a runner 保持一致，便于评测脚本无缝复用）：
   ```text
   poseidon_s2c_plan_runner <plan.(json|bin)> <operator_spec.json> <fixture.json> \
     <report.json> <decoded.json> --s2c-profile <profile_id> \
     [--bundle <dir>] [--backend cpu|gpu|auto] [--trace <csv>]
   ```
   - 另支持 `--dump-operator-spec <path> --s2c-profile <profile_id>`，直接从 `make_s2c_bootstrap_context` + `configure_s2c_bootstrap` 导出权威 `OperatorSpec` 字段用于校验 `compiler_profiles/poseidon_gpu32768_s2c/operator-spec.json`。
2. **标准公开 API 调用序列**：
   - `auto ctx = make_s2c_bootstrap_context(profile_id);`
   - `auto secret = make_s2c_bootstrap_secret(ctx, profile_id);`（真实 OS 熵平衡三元主密钥 `HW = 32768`，绝不使用 `hw = 0`！）
   - `KeyGenerator keygen(ctx, secret);` 生成 RelinKeys，并仅针对 `RuntimePlan` 中实际出现的 `Rotate` 偏移集合（或 `available_rotation_steps` 基）生成 GaloisKeys（受益于 `35b3053b` 并行密钥生成，且配合 NAF 最多 29 把密钥）；
   - `PoseidonGpuApi api(context_id, ctx, 0);` 安装密钥与 `api.configure_s2c_bootstrap(0, keygen, {profile_id})`；
   - 读取非 Waterline 整数尺标 `RuntimePlan`（`format_version` 为 `2` 或 `3`、`plan.waterline == std::nullopt`，JSON 或 binary）、`OperatorSpec`、`.bundle` 与 `fixture.json`，加密全部 `external_inputs`（按 plan 声明的入口 level 与 `2^40` scale，使用真实 `Encryptor(ctx, secret).encrypt_symmetric`）；
   - 通过 `fhegpu::SequentialRuntime<PoseidonGpuApi>` 执行完整计划（直接走非 Waterline 路径：`execute_phase(initialization)` 预编码上传明文 + `execute_phase(execution)` + `execute_phase(finalization)`，彻底绕开 `gpu-api @ 35b3053b` 中未实现的 `validate_waterline_resources` 原生 Boot 拒收，同时保持 `ReleaseOp` 显存复用与 `host_boot_instructions == 0` 断言）；精确单列记录 **`initialization_ms`**（明文预编码上传）、**`online_execution_ms`**（`execution + finalization` 纯 GPU 执行，含原生 28.17 ms S2C-first 自举）、**`total_plan_ms = initialization_ms + online_execution_ms`**，以及 `context_ms`、`key_generation_ms`、`gpu_api_setup_ms`、`boot_setup_ms`、`boot_submission_ms`、`compute_submission_including_boot_ms`、`allocated_peak_bytes`；
   - 解密全部 `final_outputs`（全 32,768 槽实虚部），写出 `report.json`（含 `actual_q_moduli`、`actual_p_moduli`、`main_secret_hw`、`ephemeral_secret_hw = 32`、`max_eval_key_log2_pq`、`s2c_profile`、`plan_format_version`、`schedule_mode = "eager"`）与 `decoded.json`。
3. **最小 `eager` 端到端冒烟**：在 A800 上用一段含 `1 mul_cc + 1 mul_cp + 1 rotate + 1 boot` 的极简整数尺标 CKKS MLIR 经既有 `hecate-opt @ 5e91402`（`--runtime-plan-plaintext-schedule=eager --runtime-plan-memory=true --runtime-plan-memory-reuse=true`）编译出非 Waterline `RuntimePlan`（`format_version` 为 `2` 或 `3`）与 `.bundle`，喂给 `poseidon_s2c_plan_runner` 执行解码，确认 32,768 槽全链路跑通、最大误差 `≤ 1e-3` 后再进入全模型评测。

---

## 三、阶段 2（Mac 纯 CPU）：32,768 槽 S2C-first 档案、V4 发射/审计与单测

### 3.1 新增档案 `compiler_profiles/poseidon_gpu32768_s2c/` 与 `cost.py / stage_plan.py`

1. **`compiler_profiles/poseidon_gpu32768_s2c/`**：
   - `operator-spec.json`：**使用已通过锁定 `OperatorSpecReader` 与 `hecate-opt @ 5e91402` 双验证的 `spec_format_version = 2`（仅含 `rns_moduli_log2`，禁止在 `context` 内写入 `rns_moduli` 字段）**：`target_id = "poseidon-ckks-gpu"`、`rescale_mode = "lazy"`、`context_id = "poseidon-ckks-gpu-65536-q43-s2c"`、`poly_degree = 65536`（32,768 槽）、`rns_moduli_log2` 为 `q43_p22.h` 43 颗 `q_primes` 按上游 `Modulus::bit_count()`（即 `int.bit_length()`）计算的精确位宽（32 颗 32 位、7 颗 31 位、2 颗 30 位、2 颗 29 位）、`default_scale_log2 = 40`、`levels = {"lower_bound": 0, "upper_bound": 42}`、`operators.rescale.max_levels_per_op = 4`、`boot_profiles = [{"profile_id": "s2c-first-degree22-da3-q43-dnum4-real-only", "implementation": "native", "input_level_min": 5, "input_level_max": 5, "input_components": 2, "output_level": 23, "output_scale_log2": 40, "output_components": 2, "needs_secret_key": false, "needs_host_compute": false}]`；
   - `moduli.json`：**独立存放精确素数表** `{"q_primes": [...43 ints...], "p_primes": [...22 ints...]}`（逐位取自 `gpu-api @ 35b3053b` 的 `bench/bootstrap_agent22/q43_p22.h`），由 `PoseidonGpuProfile.install(...)` 随 `operator-spec.json` 一并复制到导出包 `config/moduli.json`，仅供 `pt_agent` 内部做 `make_rescale_normalization` 精确自检与元信息核对，绝不传入 `OperatorSpecReader`；
   - `compiler-profile.json` 与 `communication-profile.json`：按 `N = 65536` 与单卡 A800 估算时延配置（单次 Boot `28,200 μs` 供规划排序使用）。
2. **`cost.py` 与 `stage_plan.py`**：
   - 注册 `POSEIDON_GPU32768_S2C_PROFILE = 'poseidon_gpu32768_s2c'`：
     - `input_level = 23`（`Q24`）、`boot_out_level = 23`（`Q24`）、`boot_in_level = 5`（`Q6`）、`mul_levels = 3`（`S40×S40=S80 → S40` 在 `rescale_normalization.h` 经精确验算对 `L8..L23` 全层 `error ≤ 1e-9`）、`mul_cp_levels = 2`（`S40×S28=S68 → S40` 对 `L7..L23` 全层 `error ≤ 1e-9`）、`boot_align_drop = 2`（为 `atten_k >= 1` 的前置 `atten_pre` 预留 2 Q，保证每站到达 `L5` 前 100% 可行）、`scale_mode = 's2c_v4'`、`boot_range_cap = 0.48`（匹配 S2C-first `degree22` 在 `|x| <= 0.5` 验证区间）。
   - 在 `stage_plan.py`、`plan.py` 与 `backends/refresh.py` 中：
     - `s2c_v4` 模式沿用非对称整数层深规划器（`scale_model = None`，`mul_levels = 3`、`mul_cp_levels = 2`、`boot_align_drop = 2`、`input_level = 23`、`boot_in_level = 5`、`boot_out_level = 23`），不复用 `native` 模式的 `NativeScaleModel`；
     - `plan.express(...)` 对 `scale_mode == 's2c_v4'` 同步基于 `node_peaks` 与 `boot_range_cap`（默认 `0.48`）计算并写出 `result['boot_atten_k']`；
     - `RefreshBackend.__init__` 接受 `scale_mode == 's2c_v4'`（保持 `self.scale_model = None`、记录 `self.scale_mode = 's2c_v4'` 与 `self.default_scale_log2`）；在 `_planned(x, node)` 中，对 `s2c_v4` 检查 `x.level >= self.boot_in_level + (self.boot_align_drop if k else 0)`（其中 `k = self._plan.boot_atten_k.get(node, 0)`），并记录 `planned_boot_input_levels[node] = self.boot_in_level`（`5`）与 `planned_boot_input_scales[node] = self.default_scale_log2`（`40`），输出恢复 `self.boot_out_level`（`23`）。

### 3.2 非 Waterline 整数尺标发射器（`export/poseidon_gpu_scale.py` & `export/gpu.py`）

1. **`export/gpu.py`**：
   - `PoseidonGpuProfile(scale_mode='s2c_v4')` 加载 `compiler_profiles/poseidon_gpu32768_s2c/`（并在 `moduli.json` 存在时一并加载 `q_primes / p_primes` 与复制到导出包 `config/moduli.json`）；仅当 `rescale_mode == 'native'` 时要求等宽 Q，对 `rescale_mode == 'lazy'` 放行混合位宽 Q（`29/30/31/32`）；
   - `compile_template(...)` 在 `scale_mode == 's2c_v4'` 时自动使用 `--waterline=40 --bootstrap-scale=40`、`--runtime-plan-boot-profile=s2c-first-degree22-da3-q43-dnum4-real-only`、`--runtime-plan-context-id=poseidon-ckks-gpu-65536-q43-s2c`、**`--runtime-plan-plaintext-schedule=eager`**、`--runtime-plan-memory=true`、`--runtime-plan-memory-reuse=true`、`--runtime-plan-bundle-format=pack`（**省略全部 Waterline 专属参数** `--runtime-plan-prepare-backend` / `--runtime-plan-gpu-budget-bytes` / `--runtime-plan-reserve-bytes` / `--runtime-plan-workspace-bytes-per-op` / `--runtime-plan-host-budget-bytes` / `--runtime-plan-pinned-budget-bytes` / `--runtime-plan-raw-budget-bytes` / `--runtime-plan-waterline-fraction` / `--runtime-plan-lookahead-groups`，避免触发 `format_version == 4` Waterline 路径），并继续完整兼容 R17a 的 `compile_profile / plan_format / elide_large_attrs / omit_debuginfo` 参数；
   - `repack` 与 `repack_program` 支持 `scale_mode='s2c_v4'`（将原 16,384 槽程序自动重打包到 `32,768` 槽）。
2. **`export/poseidon_gpu_scale.py`（新增 `scale_mode == 's2c_v4'` 分支，不动 `waterline` 与 `native`）**：
   - 接收可选 `rns_moduli` 参数（由 `trace_model.py` 从 `config/moduli.json` 读取 `q_primes` 传入，不依赖 `operator-spec.json['context']['rns_moduli']`）；
   - **整数类型与零浮点属性**：每个算子类型为 `tensor<1x!ckks.poly<c * int_scale * level>>`，**不写** `runtime.scale_log2` 浮点属性，且 `func.func` **不写** `ckks.rns_moduli` 属性，确保 `hecate-opt @ 5e91402` 在 `eager` 模式下原生输出 `format_version` 为 `2` 或 `3` 的非 Waterline 整数尺标计划；
   - **精确算子降级（全边界稳定在整数 `S40`）**：
     - 外部输入：`L23 / S40`；
     - `mul_cp`：编码明文于 `(level, 28)`，乘后 `(level, 68)`，`ckks.rescalec` 降至 `(level - 2, 40)`；
     - `mul_cc`：两端 `modswitchc` 对齐 `min(l1, l2)`，乘后 3 分量 `S80`，`relinearize`，`ckks.rescalec` 降至 `(level - 3, 40)`；
     - `add_cc` / `add_cp` / `negate`：同层位对齐，保持 `S40`；
     - `rotate`：无缝复用 R18a 的 `rotation_policy='naf_pow2'`（`slots = 32768` 时最多 `29` 个 `±2^i` 偏移）；
     - `bootstrap`：
       - 若 `k = boot_atten_k.get(identity, 0) >= 1`：发射 `ckks.encode`（`2^-k` 于 `(level, 28)`）+ `ckks.mulcp`（tag `poseidon_agent_atten_pre_{identity}`）+ `ckks.rescalec` 降至 `(level - 2, 40)`；
       - 若当前 `level > 5`：发射 `ckks.modswitchc` 降至精确 **`L5 / S40`**（严格满足 `s2c/native_boot.cpp` 的 `Q6 / 2^40` 合同）；
       - 发射 `ckks.bootstrapc` 输出 **`L23 / S40`**；
       - 若 `k >= 1`：在 `L23 / S40` 上发射 `k` 次 `ckks.addcc(v, v)`（tag `poseidon_agent_atten_post_{identity}`）；
     - 图出口：全部输出自然保持整数 `S40`，无需额外对齐。
   - **内置 `make_rescale_normalization` 数学自检**：在 `s2c_v4` 发射每一条 `rescalec` 时，按 `q_primes` 复算 `rescale_normalization.h` 相同公式校验 `error <= 1e-9`，发射阶段即 100% 排除任何运行期非法 rescale。
3. **`export/poseidon_gpu_boot.py` 审计扩展**：
   - 在 `audit_plan` 与 `audit_runtime_plan_only` 中兼容 `s2c_v4` 合同（输入 `L5 / S40`、输出 `L23 / S40`、`operator_profile == "s2c-first-degree22-da3-q43-dnum4-real-only"`、`k` 次 `add_cc` 恢复链与全出口 `S40`）。

### 3.3 定向单测 `tests/test_r19a_s2c_gpu_v4.py`（T1–T6，纯 CPU）与 Mac 预检

1. **T1（`q43_p22` `make_rescale_normalization` 全层验算）**：验证 `S68→S40 (drop=2)` 在 `L7..L23` 与 `S80→S40 (drop=3)` 在 `L8..L23` 全部满足 `error ≤ 1e-9`；
2. **T2（`s2c_v4` 发射器契约与零浮点属性）**：验证发射 MLIR 不含 `ckks.rns_moduli` 与 `runtime.scale_log2`，所有 Boot 前精确 `modswitchc` 到 `L5 / S40`、输出 `L23 / S40`，`k >= 1` 站含 `atten_pre(S28, drop=2)` 与 `k` 次 `atten_post`；
3. **T3（32,768 槽 NAF 旋转分解）**：验证 `slots = 32768` 下 `decompose_rotation_naf` 正确覆盖并生成 `≤ 29` 个不同偏移；
4. **T4（`s2c_v4` 完整审计与独立审计防篡改）**：验证合法 V4 RuntimePlan 通过 `audit_plan` 与 `audit_runtime_plan_only`，篡改 `L5` 输入层位、出口 `L23/S40` 或倍增链时抛 `ValueError`；
5. **T5（`PoseidonGpuProfile('s2c_v4')` 档案与向后兼容）**：验证 `compile_template`、`slots == 32768`、`rescale_mode == 'lazy'` 正确，且 `waterline` / `native` 既有行为零变动；
6. **T6（既有回归全绿）**：复跑 `test_r15b`、`test_r16a`、`test_r17a`、`test_r18a`、`test_poseidon_gpu_repack`，全部 0 失败。
7. **Mac 双模型 32,768 槽预检（`r19a_s2c_gpu_eval.py --stage mac`）**：
   - 将冻结 **ResNet-20（`train:0`）** 与 **BERT Layer 0（24 条授权 SST-2 分层校准样本）** 分别重打包到 `poseidon_gpu32768_s2c`（`boot_range_cap = 0.48`、`--rotation-policy naf_pow2`）；
   - 验证两模型独立双精度理想回放与参考差 `≤ 1e-12`、全部校准样本衰减后峰值 `≤ 0.48`、BERT 3 条留出样本 `sites_over_0p90 == 0`、`distinct_offsets <= 29`，记录精确 32,768 槽 Boot 数与 `trace_model.mlir.gz` 体积。

---

## 四、阶段 3（A800）：ResNet-20 与 BERT Layer 0 真机密文全链路验收

在作业 `5473110` 的 `gpu4` 空载时，使用既有 `hecate-opt @ 5e91402`（`--compile-profile release --elide-large-attrs`，`--runtime-plan-plaintext-schedule=eager --runtime-plan-memory=true --runtime-plan-memory-reuse=true`）编译非 Waterline 整数尺标 RuntimePlan（`format_version` 为 `2` 或 `3`，`plan.waterline` 为空），并通过新建 `poseidon_s2c_plan_runner`（`--s2c-profile s2c-first-degree22-da3-q43-dnum4-real-only`）串行执行：

1. **ResNet-20（`train:0`）**：
   - 编译验证 `format_version in (2, 3)` 且无 `waterline` 字段、逐站审计 100% 通过；
   - 执行单图密文推理，完整核对全部原生 S2C Boot 次数（`host_boot == 0`）、`rotation_basis <= 29`、并行密钥生成耗时、`initialization_ms`（明文预编码上传）、`online_execution_ms`（纯 GPU 推理，含单次与总 Boot 耗时）、`total_plan_ms = initialization_ms + online_execution_ms`、冷启至解码总耗时、`allocated_peak_bytes`、`gpu_peak_used_mib`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、预测分类（`6`）、以及安全字段（`main_secret_hw = 32768`、`ephemeral_secret_hw = 32`、`max_eval_key_log2_pq = 1775.35 < 1782 bit`）。
2. **BERT Layer 0（`cal_0`、`heldout_short`、`heldout_mid`、`heldout_long` 四样本）**：
   - 编译验证 `format_version in (2, 3)` 且无 `waterline` 字段、逐站审计 100% 通过；
   - 串行跑完全部 4 条 SST-2 样本，与 R16a / R18a 同口径输出完整对比表：
     - `boots`、`rotation_basis`、密钥生成耗时、GPU 初始化耗时、`initialization_ms`、总 Boot 耗时、`online_execution_ms`、`total_plan_ms`、冷启总耗时、显存峰值；
     - 4 样本 `rel_l2_real_all_tokens`、`max_abs_real`、`max_abs_imag`、`J_real`、`J_imag`、`imag_to_real_J_ratio`、`padding_max_real/imag`；
     - 三项单列验收：**BERT Tier-2 参考**（`rel_l2_real_all_tokens` 中位数 `≤ 1e-3`、P95 `≤ 2.5e-3`、填充 `< 1e-5`）、原逐槽 `J ≤ 1` 通过率、以及安全状态（单独如实报告 `real_ternary_secret=PASS, log2_pq=1775.35<1782 (cerium_budget_met)`，并注明仍待独立 Lattice Estimator 128-bit 正式背书）。
3. 汇总写入 `$PT_RESULTS/r19a/a800-summary.json`。

---

## 五、执行命令与阶段判定

```bash
# 1. Mac 阶段 2：单测、既有回归与双模型 32,768 槽非 Waterline 预检
cd DSL/DSL_agent/scripts
python3 -m unittest discover -s pt_agent/tests -p 'test_r19a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r15b_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r16a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r17a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_r18a_*.py'
python3 -m unittest discover -s pt_agent/tests -p 'test_poseidon_gpu_repack.py'

python3 -m pt_agent.experiments.r19a_s2c_gpu_eval --stage mac \
  --output "$PT_RESULTS/r19a"

# 2. A800 阶段 1 & 3：隔离构建 gpu-api@35b3053b + 冒烟 + 双模型全链路实测（作业 5473110 gpu4 空载）
source /work/home/lihaoyu26/poseidon-a800-5473110/env.sh
"$POSEIDON_PYTHON" r19a_s2c_gpu_eval.py --stage a800 \
  --build-root /work/home/lihaoyu26/poseidon-a800-5473110/gpu-api-35b3053b \
  --root /work/home/lihaoyu26/poseidon-a800-5473110/r19a-s2c-eval
```

### 阶段判定

- **`R19A_PASS`**：`gpu-api @ 35b3053b` + `poseidon_s2c_plan_runner` 在 A800 隔离构建并通过单 Boot 与最小 `eager`（`format_version in (2, 3)`）计划冒烟；T1–T6 与既有回归 0 失败；ResNet-20（`train:0`）与 BERT Layer 0（4/4 样本）在 A800 上以 `format_version in (2, 3)`、`plan.waterline` 为空、`host_boot == 0`、`real-only` 原生 S2C-first 自举与真实非零三元密钥完整解码并记录完整对照；同时单列 **BERT Tier-2 是否 PASS**、虚部误差降幅与安全审计状态。
- **`R19A_BUILD_SMOKE_PASS_MODEL_DEFERRED`**：A800 底座升级与最小 `eager` 冒烟通过，全模型阶段因机时/显存待调优暂缓并完整保留现场。
- **`R19A_BLOCKED_*`**：任一阶段出现构建失败、计划契约不匹配、审计失败或真实密文异常时立即停机并完整保留日志回报。

交付时须执行 `git diff --check`，登记 `$PT_RESULTS/registry.jsonl`，原地更新 `DSL/DSL_agent/docs/pt_agent/STATUS.md`，并汇报：改动文件、单测输出、A800 单 Boot 冒烟实测、ResNet-20 与 BERT Layer 0 在 `f07a964`（R15b/R16a/R18a）vs `gpu-api @ 35b3053b`（R19a）的完整精度/虚部/密钥/显存/耗时对照表、与 spec 不一致之处及未完成项。

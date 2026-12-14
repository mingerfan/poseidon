# R28b：Poseidon GPU 工具链迁至西南一区（`dzeshell`）与 BERT-base Layer 0 全分片无折算实测

- **轮次**：`R28b`（西南一区 A800 迁移验收 + BERT-base Layer 0 完整无折算单层实测基线）
- **前置基线**：`R27a`（华东四区 `gpu2` 五臂组合 `9.894 s / 31 Boot`，其中 `FFN1024` 第三片为折算值）与 `R28a`（`R28A_MAC_PASS`，包名已统一为 `arranger`）
- **工作区**：`/Users/lhohy/Projects/Poseidon`（分支 `lhy-agent-dsl`）
- **目标计算集群**：**西南一区 `dzeshell.hpccube.com:65032`**（用户 `lihaoyu26`，分区 `dzagexclu12`，节点 `gpu9`，A800 80GB × 8，单卡配比 `-c 8 --gres=gpu:1`，单次自动退出 `srun` 作业）。**此后全部 Poseidon A800 实测均在西南一区运行，不再在华东四区（`qdeshell`）执行任何计算作业。**

---

## 1. 背景与目标

1. **计算集群切换**：R15b–R27a 的 A800 实测脚本均写死了华东四区作业 `5475094 / gpu2`（该华东四区作业已于 `2026-12-12` 取消释放）。此后所有 A800 运行统一迁至西南一区独占队列 `dzagexclu12`（`dzeshell` / `gpu9`，8×A800 80GB）。华东四区仅允许在本次通过登录节点做一次性只读文件拷贝（迁移锁定工具链至西南一区），严禁在华东四区启动任何计算作业。
2. **补齐 BERT-base Layer 0 完整无折算单层实测**：R27a 中 `FFN1024` 仅实测了 Layer 0 的 `s0`、`s1` 两片，第三片 `s2` 由中位数折算。本轮在西南一区 `gpu9` 上完成 Layer 0 全部 **9 个实例**的真密文实测（`CoreAttn L0`、`Linear768 Q/K/V`、`O+Res+LN1 L0`、`FFN1024 L0 s0/s1/s2` 全三片、`Res+LN2 L0`），给出 **100% 实测无折算的完整 3,072 通道 FFN 重构精度与单层在线基线**，并与华东四区 R27a 结果完成跨集群一致性核验。

---

## 2. 范围与硬边界

### 2.1 允许改动的文件白名单

新增文件（全部保持模型无关或隔离在实验/测试目录）：
1. `DSL/DSL_agent/scripts/arranger/runners/slurm_a800.py`（集群无关的 A800 Slurm 自动退出作业命令构造与环境检查工具，默认面向西南一区 `dzagexclu12`）
2. `DSL/DSL_agent/scripts/arranger/experiments/r28b_dzeshell_bert_l0_eval.py`（R28b Mac 准备、西南一区 A800 评测与 Mac 独立复核入口）
3. `DSL/DSL_agent/scripts/arranger/tests/test_r28b_dzeshell_bert_l0.py`（本轮定向测试 T1–T4）

文档更新：
4. `DSL/DSL_agent/docs/arranger/STATUS.md`（完成后原地置顶追加 R28b 段落）

### 2.2 严禁事项

- 严禁修改白名单以外的任何既有生产代码或既有测试文件（全部 **30 组**现役回归 `test_r15b`–`test_r28a` 必须零改动通过）。
- 严禁重编 `hecate-opt`、`poseidon_s2c_plan_runner` 或修改任何 C++ / CUDA / Poseidon / CKKS / Dacapo 源码；如西南一区动态库 ABI 无法直接运行迁移后的锁定二进制，立即停机记录 `ldd` 与错误日志，等待批准后再决定是否重编。
- 严禁在华东四区（`qdeshell`）启动、提交、新建或取消任何 Slurm 作业（仅允许一次性只读拷贝锁定二进制至西南一区）。
- 严禁在西南一区留存常驻占位 Slurm 作业；必须使用单次自动退出 `srun -p dzagexclu12 -N 1 -n 1 -c 8 --gres=gpu:1`，执行完后核验 `squeue -u lihaoyu26` 为空。
- 严禁打印、提交或外传任何 SSH 私钥内容（西南一区私钥位于 `~/.ssh/lihaoyu26_dzeshell.hpccube.com_RsaKeyExpireTime_2027-03-10_16-37-46.txt`，连接参数 `-p 65032 -o PubkeyAcceptedAlgorithms=+ssh-rsa -o BatchMode=yes`）。
- 严禁读取 SST-2 `validation`（确认集/报告集）或 CIFAR `test[0:9000]`；仅使用已授权样本 `/Users/lhohy/.cache/pt_agent_models/bert-base-sst2/samples/{calibration,heldout}.npz`。
- 严禁放宽数学容差（`1e-12 + 1e-12|ref|`）或原逐槽 CKKS 容差（`1e-5 + 1e-4|ref|`）；原逐槽容差通过数与正式安全准入 `NOT_MET` 必须单列如实汇报。
- 严禁调用 DeepSeek API、下载新权重、执行 `git commit` / `git push` / 建 PR。
- Mac 单进程峰值 RSS 上限 **`4.0 GiB`**，所有 Mac 命令单线程运行（`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。

---

## 3. 技术规格

### 3.1 集群无关 A800 启动封装（`arranger/runners/slurm_a800.py`）

提供纯标准库、无外部依赖的工具函数（支持在 Mac 本地单测与 Linux 远端调用）：

1. `SlurmA800Config`（`dataclass(frozen=True)`）：
   - `cluster: str = "dzeshell"`
   - `partition: str = "dzagexclu12"`
   - `cpus_per_task: int = 8`
   - `gpus: int = 1`
   - `time_limit: str = "00:45:00"`
   - `job_name: str = "arranger-a800"`
   - `node: str | None = None`
2. `build_srun_command(config: SlurmA800Config, remote_argv: list[str]) -> list[str]`：
   - 校验 `cpus_per_task >= 1`、`gpus >= 1`、`remote_argv` 非空；当 `partition == "dzagexclu12"` 且 `gpus == 1` 时断言 `cpus_per_task <= 8`（匹配 8 卡 64 核节点配比）。
   - 返回标准自动退出命令：`["srun", "-p", config.partition, "-N", "1", "-n", "1", "-c", str(config.cpus_per_task), f"--gres=gpu:{config.gpus}", "-t", config.time_limit, "--job-name", config.job_name, *remote_argv]`（若指定 `node`，附加 `-w config.node`）。
3. `resolve_slurm_environment(env: Mapping[str, str] | None = None) -> dict`：
   - 从 `SLURM_JOB_ID`、`SLURM_NODELIST` / `SLURMD_NODENAME`、`SLURM_JOB_PARTITION`、`CUDA_VISIBLE_DEVICES` 读取当前计算节点元数据；不再硬编码检查 `('5475094', 'gpu2')`，仅要求 `SLURM_JOB_ID` 非空且可执行环境存在可用 A800 GPU（由 `nvidia-smi` 返回有效完整 UUID）。
4. `validate_toolchain_binaries(hecate_opt: Path, runner: Path) -> dict`：
   - 校验两项路径均为可执行常规文件，返回绝对路径与文件大小，缺失或不可执行时抛出 `ValueError`。

### 3.2 西南一区锁定工具链冷迁移与冒烟核验（`$HOME/poseidon-sw/`）

西南一区（`dzeshell`，`/work/home/lihaoyu26`，当前空闲约 `40 GiB`）与华东四区同为 SCNet CentOS 7 x86-64（`glibc 2.17`）+ A800 80GB（`sm_80`）平台，且经核验已具备完全一致的 Singularity 镜像与基础运行库：
- `/public/software/apps/singularity/3.7.3/bin/singularity`
- `/public/software/apps/DeepLearning/singularity/ubuntu20.04-mpi4.0-gcc9.4-cmake3.19-mkl-py3.10-v0.1.sif`
- `/public/software/apps/anaconda3/2023.09`
- `/public/software/compiler/nvidia/cuda/11.8/lib64`（含 `libcufft.so.10` / `libcudart.so.11.0`）与 `/public/software/compiler/gcc/12.3.0/lib64`（含 `GLIBCXX_3.4.29` / `CXXABI_1.3.13`）

执行阶段按以下顺序完成冷迁移（总计约 `1.5 GiB`，零重编）：

1. 在西南一区创建独立目录 `$HOME/poseidon-sw/{bin,lib,runs,hecate,smoke}`（不触碰 `$HOME/hefra-tier1/`）。
2. 若 `$HOME/poseidon-sw/bin/hecate-opt` 与 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner` 尚未就位，从华东四区 `/work/home/lihaoyu26/poseidon-a800-5473110/` 经本地中转一次性只读拷贝以下已核实的最小集合（不在华东四区运行任何计算）：
   - `hecate-opt` 运行包（Singularity 包装调用）：
     - `hecate/build-resource/`（约 `37 MiB`，含实际 `bin/hecate-opt`）与 `hecate/hecate-launch.sh`
     - `smoke/compat/`（约 `27 MiB`，含 `glibc-2.39`、`gcc-13.2.0-lib`、`libffi-3.4.6`）
     - `llvm-jammy/`（约 `1.4 GiB`，含 `llvm-18` 运行库）
     - 在 `$HOME/poseidon-sw/bin/hecate-opt` 落盘与原包装脚本逻辑一致的启动包装器，仅将 `root` 变量改为 `$HOME/poseidon-sw`（保持容器内 `/poseidon/...` 绑定路径不变）。
   - `poseidon_s2c_plan_runner` 运行包：
     - `r19c-s2c-opt/downward/poseidon_s2c_plan_runner`（`33 MiB`）-> `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner`
     - `gpu-api-35b3053b/build/libposeidon_shared.so`（`2.4 MiB`）-> `$HOME/poseidon-sw/lib/libposeidon_shared.so`
     - 运行时通过 `LD_LIBRARY_PATH="$HOME/poseidon-sw/lib:/public/software/compiler/nvidia/cuda/11.8/lib64:/public/software/compiler/gcc/12.3.0/lib64:${LD_LIBRARY_PATH:-}"` 解析全部依赖（无需修改或重编二进制）。
3. **冒烟核验**：在西南一区 `dzagexclu12` 单卡 `srun` 内执行：
   - 带上述 `LD_LIBRARY_PATH` 对 `poseidon_s2c_plan_runner` 做 `ldd` 检查，确认零 `not found` 且零版本缺失报错；
   - 执行 `$HOME/poseidon-sw/bin/hecate-opt --help` 与 `$HOME/poseidon-sw/bin/poseidon_s2c_plan_runner --help`（或单条最小参数检查），确认均可正常退出；
   - 若出现缺失符号或驱动不兼容，立即停机并在 `STATUS.md` 记录阻塞，禁止私自重编。

### 3.3 BERT-base Layer 0 完整 9 实例无折算评测（`experiments/r28b_dzeshell_bert_l0_eval.py`）

复现并补全 R27a 的 5 臂设计（沿用 `s2c-first-degree59-da2-q50p25`、特征优先布局 `multi_feature` 与 `CoreAttn` 的 `rescale_only` 模式，不再重跑已失败的 3-Poly 探针），聚焦 Layer 0 全部 **9 个实例**：

| 臂 | 实例清单（Layer 0） | 布局 | 编译与模板复用 | 每实例样本数 | 每例 Boot | 总 Boot |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Arm 1 · `CoreAttn` | `layer_0` | `multi_token`（`rescale_only`） | 1 次发布编译 | 4 | 19 | 76 |
| Arm 2 · `Linear768` | `q`, `k`, `v` | `multi_feature`（`stride=256`） | 1 次发布编译 + 2 次零重编复绑 | 4 | 0 | 0 |
| Arm 3 · `O+Res+LN1` | `layer_0` | `multi_feature`（`stride=256`） | 1 次发布编译 | 4 | 0 | 0 |
| Arm 4 · `FFN1024` | **`s0`, `s1`, `s2`（全 3 片）** | `multi_feature`（`stride=256`） | 1 次发布编译 + **2 次零重编复绑** | 4 | 4 | **48** |
| Arm 5 · `Res+LN2` | `layer_0` | `multi_feature`（`stride=256`） | 1 次发布编译 | 4 | 0 | 0 |
| **合计** | **9 个实例** | — | **5 次发布编译 + 4 次零重编复绑** | **36 次解码** | **31 Boot/层** | **124 次 Boot** |

#### 关键核验项
1. **Mac 准备阶段（`prepare` 子命令）**：
   - 沿用 R27a 授权样本（`calibration.npz` / `heldout.npz`），生成全部 9 个实例的发布包、模板复绑包与 36 份加密夹具；
   - 256 条留出明文精度验收（全越界为 `0`，各臂留出 L2 满足 R27a 既有标准）；
   - 36 份理想回放全部通过数学容差（`<= 1e-12 + 1e-12|ref|`），28-bit 量化回放相对 L2 `<= 1e-3`，Boot 输入峰值 `<= 0.85`；
   - 单独校验 `FFN1024` 完整 3 分片（`s0 + s1 + s2` 累加）在明文留出与理想回放下覆盖完整 `3,072` 中间通道，与完整 `FFN(768 -> 3072 -> 768)` 明文增量的逐槽误差 `<= 1e-12`（理想回放）且留出相对精确 L2 满足 R27a 标准。
2. **西南一区 A800 阶段（`a800` 子命令）**：
   - 通过 `slurm_a800.build_srun_command` 在 `dzagexclu12`（`-c 8 --gres=gpu:1`）上串行执行全部 5 次发布编译 + 4 次零重编复绑 + 36 次真密文解码 + 124 次原生 Boot 逐站核验；
   - 9 个实例的 `bundle_id` 必须全局唯一；
   - 记录每个实例的在线中位、P95、峰值活分配显存、编译/复绑耗时、虚部相对峰值、相对近似/精确 L2 及原逐槽容差通过数；
   - 额外计算 **100% 实测无折算的 `FFN1024` 三片真密文累加重构**（`d_full = d_s0 + d_s1 + d_s2`，`y_full = x + d_full`），报告完整 3,072 通道真密文相对近似/精确 L2 与余弦相似度；
   - 计算 **100% 实测无折算的 Layer 0 单层总耗时**：`CoreAttn + Q + K + V + O+Res+LN1 + (FFN s0 + FFN s1 + FFN s2) + Res+LN2`，并与华东四区 R27a 基线（`9.894 s`，含 `FFN s2` 折算）逐臂对比；
   - 回传原始证据至 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/r28b/`（排除 `*.bundle/data.bin`），并核验 `squeue -u lihaoyu26` 为空。
3. **Mac 独立复核阶段（`verify_a800` 子命令）**：
   - 独立复核全部 36 次真密文解码、124 次原生 Boot 逐站身份、4 次零重编模板复用与 4 条完整 3,072 通道 FFN 重构；
   - 单列报告原逐槽 CKKS 容差通过数（`x/36`）与 `formal_security = "NOT_MET"`。

### 3.4 续跑收口补充（`2026-12-12` 修订：复用作业 `6898081` 已复核 7 实例，仅补跑剩余 2 实例）

作业 `6898081`（2 小时上限）在西南一区 `gpu9` 已完成工具链冒烟与前 7 个实例（`core_attn/layer_0`、`linear768/l0_{q,k,v}`、`o_res_ln1/layer_0`、`ffn1024/l0_{s0,s1}`，共 28 次真密文解码、108 次原生 Boot）且已通过 Mac 独立复核，仅在 `ffn1024/l0_s2` 初始化阶段触发 `TIMEOUT`。为避免重复消耗 106.6 分钟重跑已复核实例，补充如下续跑规则（不放宽任何精度、显存或安全标准）：

1. 允许在 `arranger/experiments/r28b_dzeshell_bert_l0_eval.py` 为 `a800` 与 `launch_a800` 增加 `--resume` 开关（以及 `launch_a800` 可选 `--time-limit`，本次续跑使用 `01:00:00`；不改动 `SlurmA800Config` 默认值与任何既有生产代码或既有回归测试）：
   - 续跑开启时，先配置与 `_smoke` 完全一致的 `LD_LIBRARY_PATH`；若 `root/toolchain-smoke/result.json` 已存在且有效，直接复用并跳过重复写日志；
   - 对每个 `(arm, name)`，若 `root/a800-summary.json` 中已有该实例全部 4 条 `REP4_TAGS` 解码记录，且 `root/a800-evidence/<arm>/<name>/compilation.json` 与 4 份 `decoded.json` 均完整存在，则跳过重跑（当 `index == 0` 时从磁盘加载该臂模板目录、计划与审计产物，供同臂未完成分片执行 `_rebind`）；
   - 对未完成实例（如中断时的 `ffn1024/l0_s2`），清空该实例残余目录后从头执行本实例的 `_rebind`（或 `_compile`）与 `_run_device`，确保产物目录纯净且 `bundle_id` 唯一；
   - `a800-summary.json` 如实记录跨作业审计元数据：`job_ids` 包含原作业与续跑作业（如 `["6898081", "<resume_job_id>"]`），`slurm_jobs_created` 记为累计创建的作业数（`2`），保留原已完成 7 实例的实测记录并与补跑的 2 实例合并后执行 `_reconstruct_a800` 与 `stage_verdict`。
2. 补跑范围仅限西南一区 `dzagexclu12` 单次自动退出作业（`-c 8 --gres=gpu:1 -t 01:00:00`），完成 `ffn1024/l0_s2`（4 解码 + 16 Boot）与 `res_ln2/layer_0`（1 编译 + 4 解码 + 0 Boot），回传增量原始证据与最终 `a800-summary.json`（排除 `*.bundle/data.bin`），核验 `squeue -u lihaoyu26` 为空，并在 Mac 对全部 9 实例 / 36 次解码 / 124 次 Boot / 4 条 3,072 通道 FFN 重构执行全量 `verify_a800`。
3. 保留 `O+Res+LN1` 的 `32 GiB` 原验收线不变；若除该项显存外其余全部指标通过，按 `stage_verdict` 如实判定为 `R28B_A800_COMPLETE_PARTIAL` 并收口。
4. 可在 `arranger/tests/test_r28b_dzeshell_bert_l0.py` 增补 T5（离线合成目录验证 `--resume` 跳过已完成实例、清理残余未完成实例目录并正确合并 `job_ids`），同时重跑 T1–T5 与 30 组现役回归确认零失败。

---

## 4. 定向测试与回归验收

### 4.1 新增定向测试（`arranger/tests/test_r28b_dzeshell_bert_l0.py`，T1–T4）

- **T1（Slurm 启动器与去硬编码）**：验证 `build_srun_command` 对 `dzagexclu12` `-c 8 --gres=gpu:1` 生成准确命令、拒绝 `dzagexclu12` 单卡 `-c 9`；验证 `resolve_slurm_environment` 接受任意合法 `SLURM_JOB_ID` / 节点名（不再写死 `5475094/gpu2`）。
- **T2（`FFN1024` 全三片 3,072 通道精确拼装）**：在合成微型权重（或 `multi_feature` `3` 分片）上验证 `s0 + s1 + s2` 累加重构与整体两层 MLP 前向逐槽误差 `<= 1e-12`，且 3 分片共享同一结构签名、可零重编复绑。
- **T3（无折算单层汇总与跨集群对照）**：用确定性合成 JSON 验证 `r28b_dzeshell_bert_l0_eval` 的 9 实例汇总计算（不折算 `s2`）、`bundle_id` 唯一性检查、与 R27a 基线对照表以及缺项 fail-closed。
- **T4（延迟导入守卫）**：在独立子进程导入 `arranger.runners.slurm_a800` 与 `arranger.experiments.r28b_dzeshell_bert_l0_eval`，断言 `sys.modules` 不包含 `torch`、`transformers`、`arranger.export.gpu`、`arranger.transformer_tensor`。

### 4.2 回归命令（Mac Python 3.12）

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/lhohy/.venvs/pt_agent/bin/python -m unittest -v \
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
| Mac 验收（`R28B_MAC_PASS`） | T1–T4 4/4 + 30 组现役回归全部通过（仅允许 R19d T4、R19e T6 两项预期跳过）；9 个实例 256 条留出零越界；36 份理想回放与 28-bit 编码审计通过；Mac 单进程峰值 RSS `<= 4.0 GiB` |
| 西南一区 A800 验收（`R28B_A800_COMPLETE`） | 锁定工具链在 `dzeshell / dzagexclu12` 零重编通过冒烟与 5 编译 + 4 复绑 + 36 解码 + 124 Boot 核验；全部 9 实例通过各臂 L2/虚部/显存复核；完整 3 片 FFN 重构通过；单层无折算实测总耗时 `<= 10.50 s`、`31 Boot`；Mac 独立 `verify_a800` 通过；`squeue -u lihaoyu26` 无残留作业 |
| 独立安全与容差汇报 | 单列原逐槽 CKKS 容差通过数（`x/36`）与 `formal_security = "NOT_MET"` |

完成后原地置顶更新 `DSL/DSL_agent/docs/arranger/STATUS.md`，向 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl` 追加 `round="R28b"` 登记，严禁 `git commit` / `git push`。

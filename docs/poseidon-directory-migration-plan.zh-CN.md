# 仓库目录迁移方案（已确认，执行中）

- 状态：**方案已确认（2026-12-10），正在执行**。执行记录见 §11。
- 基线：`gpu-api` @ `6157b3f6`；搬家前的 tag 为 `before-directory-restructure`；工作分支为
  `refactor/directory-layout`。
- 关联文档：[仓库分层目录架构设计](poseidon-repository-directory-architecture.zh-CN.md)（目标结构与依赖规则的来源）。

## 1. 已确认的决定

| 事项 | 决定 |
|---|---|
| 目录命名 | 全部小写：`app`、`dsl`、`compiler`、`runtime`、`experiments`、`tools`、`tests`、`docs`、`evidence`、`artifacts`、`cpu`、`gpu`。现有源文件名不改 |
| 范围 | 本轮只搬家：除路径引用外不改内容。边界修复、`include/` 与 `src/` 拆分、target 改名放下一轮 |
| 与其他分支的先后 | 现在就在 `gpu-api` 上搬；其他分支之后按 §8 的办法合并 |
| `Doc/` | 本轮不动，只改 2 行指向 `app/` 的相对 include |
| 提交方式 | 在 `refactor/directory-layout` 上提交 5 个提交，GPU 主机验收通过后合入 `gpu-api` |
| GPU 验收 | 由仓库维护者在 GPU 主机上按 §7 的清单执行 |

## 2. 不变的东西

target 名（`poseidon_shared`、`poseidon_gpu`、`poseidon_runtime_cpu_api`、`poseidon_runtime_gpu_api`、
`poseidon_s2c_boot` 等）、CMake 选项名、`#include "poseidon/..."` 的写法、文件名、测试可执行文件名和
CTest 名字全部保留。库名不变，所以 188 服务器上按库名链接的外部脚本不受影响。

## 3. 迁移对照

| 现位置 | 新位置 | 文件数 |
|---|---|---:|
| `src/poseidon/` 顶层文件与 `advance basics evaluator factory key util` | `cpu/src/poseidon/` | 167 |
| `src/poseidon/gpu/` | `gpu/src/poseidon/gpu/` | 42 |
| `src/poseidon/runtime_api/` | `runtime/src/poseidon/runtime_api/` | 24 |
| `src/poseidon/tests/runtime_api/` | `tests/runtime/` | 16 |
| `src/poseidon/tests/{bootstrapping,gpu_data_struct,gpu_encode,tensor_core_gemm}/` | `tests/gpu/` 下同名目录 | 26 |
| `bench/resnet20_s2c_first/`、`bench/bootstrap_agent22/` | `app/` 下同名目录 | 173 |
| `bench/` 根下的 Google Benchmark 源与 `bench/cmake/` | `app/micro_bench/` | 10 |
| `examples/{bfv,bgv,ckks}/` | `app/examples/` | 18 |
| `DSL/DSL_benchmark/llm_dsl/` 的四个包 | `dsl/models/qwen2.5/` | 121 |
| `scripts/qwen3_dsl/`（整体） | `dsl/models/qwen3/` | 22 |
| `DSL/DSL_agent/`、`DSL/README.md`、`DSL/.gitattributes` | `dsl/agent/`、`dsl/` 根下 | 3 |
| `scripts/generate_*_plans.py` | `compiler/drivers/` | 3 |
| `scripts/estimate_runtime_plan_memory.py` 及其测试 | `compiler/plan_analysis/` | 2 |
| `scripts/` 其余脚本 | `tools/` | 11 |
| `runtime-artifacts/` | `artifacts/` | 122 |
| `test-results/` | `evidence/`（内部一个字节不改） | 3,156 |
| `experiments/`、`docs/`、`Doc/`、`cmake/`、`third_party/` | 不动 | — |

`cpu`、`gpu`、`runtime` 三个模块各自把 `src` 作为 include 根；上层目标通过链接关系传递获得。

## 4. 执行步骤

| 步骤 | 提交内容 | 做法 |
|---|---|---|
| 0 | 打 tag `before-directory-restructure` | 证据里记录的旧路径可在该 tag 上解析 |
| 1 | `cpu`、`gpu`、`runtime`、`tests` | `git mv`；`poseidon_shared` 的定义从根 CMake 移入 `cpu/CMakeLists.txt`；修 CMake 路径与 include 根 |
| 2 | `app` | `git mv`；修 import、configure 入口、Doc 的 2 行 include、`s2c` 的快照路径 |
| 3 | `dsl`、`compiler` | `git mv`；修 `parents[N]`、fixture 路径、`dsl/.gitattributes` 的规则 |
| 4 | `tools`、`artifacts`、`evidence` | `git mv`；修打包脚本的路径与排除规则、`.gitignore`、`.gitattributes`；新增 `evidence/README.md` |
| 5 | 文档同步 | 根 README、`docs/` 的链接与命令、各模块 README、CLAUDE.md、设计文档的迁移章节 |

每个提交之后仓库都是可构建状态，移动与内容修改不在同一文件上混合（CMake、脚本除外）。

## 5. 需要改内容的文件

| 文件 | 改动 |
|---|---|
| 根 `CMakeLists.txt` | 5 处路径；`poseidon_shared` 定义块移入 `cpu/CMakeLists.txt` |
| `gpu/CMakeLists.txt` | include 根改为 `gpu/src`；指向 `tests/gpu/gpu_encode` 的相对路径 7 处；错误信息里的脚本路径 1 处 |
| `runtime/CMakeLists.txt` | include 根 2 处；13 个测试源文件路径 |
| `runtime/.../s2c/CMakeLists.txt` | include 根 1 处；指向 `app/bootstrap_agent22` 的路径 1 处 |
| `tests/gpu/` 下三个 CMakeLists | 仓库根的相对深度 3 处；17 个源文件路径；include 根 2 处 |
| `tests/gpu/bootstrapping/run_nsys.sh` | 仓库根的相对深度 |
| `app/resnet20_s2c_first/{CMakeLists.txt,build.sh}` | 测试源路径；configure 入口 |
| `app/resnet20_s2c_first/*.py` | import 前缀 5 行；路径常量 6 行 |
| `Doc/analysis/resnet20_joint_chain_20260911/{bootstrap_network_precision.cpp,conv_probe_runtime.h}` | 各 1 行相对 include |
| `compiler/drivers/*.py` | `parents[1]` 改 `parents[2]`；fixture 路径；生成物的来源路径 |
| `tools/package_offline_gpu_runtime.sh` | 路径清单与排除规则 |
| `tools/analyze_nsight_online.py` | 证据目录路径 2 行 |
| `.gitattributes`、`.gitignore`、`dsl/.gitattributes` | 补丁的新路径、证据目录规则、DSL 规则 |
| 文档 | 命令与链接 |

## 6. 证据的处理原则

`evidence/`（原 `test-results/`）和 `experiments/` 里有 17 个 JSON 把旧路径与 SHA-256 绑定在一起，
它们记录的是当时的状态，因此整体移动、内容不改。旧路径到新路径的对应关系见
[evidence/README.md](../evidence/README.md)，旧路径本身可在 tag `before-directory-restructure` 上解析。

## 7. 验证

本机（无 CUDA）每一步之后执行：

- CPU 核心库与 14 个示例程序构建，逐个比较退出码。
- Python 单测：`app/resnet20_s2c_first` 的 37 个（基线 8 个跳过）、`compiler/plan_analysis` 的 9 个、
  三个 DSL 交付包的 `verify_manifest.py`。
- 静态检查：证据与 `Doc/` 之外搜不到旧路径；每个 `#include "poseidon/..."` 在新的 include 根下存在；
  脚本和 CMake 引用的路径都存在。

GPU 主机在全部步骤完成后执行：

1. `bash app/resnet20_s2c_first/build.sh /tmp/poseidon_resnet20_s2c_first`，再跑
   `resnet20_s2c_first_metadata`、`resnet20_s2c_support`、`test_homomorphic_dft_repack`。
2. `./app/bootstrap_agent22/run.sh 18 s2c-first-degree22-da3-q43-dnum4`，先 `--build-only`。
3. Runtime 构建，再跑 `poseidon_runtime_cpu_api_tests`、`poseidon_runtime_gpu_api_tests`、
   三个 `poseidon_runtime_gpu_bootstrap_e2e_*`。
4. `bash tests/gpu/gpu_data_struct/run.sh`、`bash tests/gpu/tensor_core_gemm/run.sh`。
5. `tools/package_offline_gpu_runtime.sh` 能打出离线包。

基线本身已有的两个问题（与迁移无关，未调查原因）：`test_ckks_hybrid_decomp_count` 在 `6157b3f6` 上
Release 构建即失败；`POSEIDON_USE_SPDLOG=OFF` 不可用（`ckks_encoder.h` 无条件 include spdlog）。
因此本机门槛是"搬前搬后结果一致"。

## 8. 其他分支如何合并

搬家提交对文件只做移动时，git 合并会把其他分支对该文件的修改自动落到新路径；搬家时又改过内容的
文件（CMake、脚本、Python 测试）会报 `modify/delete` 冲突，需要手工把分支里的改动搬到新路径。
各活跃分支与这批文件的重合数为 3 到 9 个。

推荐做法：

1. 先在旧布局上把分支合到搬家前的提交（`git merge` 到 tag
   `before-directory-restructure` 所指的提交或其祖先），解决普通的内容冲突；
2. 再把结果合入新布局，此时只剩路径冲突。

开发者本地未提交的改动不会自动跟随目录移动，合并前需要先提交。

## 9. 本轮不处理的事项

- 设计文档 §6 的 8 条边界违规全部保留，例如 Runtime 的 S2C 构建仍从 `app/bootstrap_agent22/vendor/`
  读取快照，ResNet20 应用仍编译 `Doc/analysis` 下的源码，库的 CMake 仍注册 13 个测试程序。
- 已知仍指向旧路径的文件（按证据原则不改写）：
  - `docs/CKKS_BOOTSTRAP_CF_REAL_RESULTS.json`、`experiments/bootstrap_coeff22/results.json` 与
    `evidence/` 内 16 个 JSON：把旧路径与 SHA-256 绑定在一起的结果数据；
  - `dsl/models/qwen2.5/` 交付包内所有文件（包清单绑定内容哈希，`verify_manifest.py` 必须继续通过）；
  - `dsl/models/qwen3/profiles/operator-spec.json` 的 `provenance.path`；
  - `Doc/analysis/resnet20_joint_chain_20260911/build_bridge.sh` 与 `build_relu_precision.sh`
    （写死了 `/home/liufuyao` 下的路径，原本就只能在那台机器上运行）；
  - `evidence/` 内所有文件。
- `docs/` 中带日期的验证与评审记录只做了一类改动：把指向已移动位置的链接和命令机械地改到新路径
  （167 处），结论、数字与哈希一律未动。
- 失效的 `test_gpu_bootstrap_modraise.cpp`、指向绝对路径的 include、45.5 MB 的测试数据原样保留。
- 大文件迁移到 LFS 或制品库。

## 10. 与设计文档顺序的差异

设计文档的顺序是"定主干 → 收编分支 → 修边界 → 守卫 → 目录拆分 → 瘦身"。本次按维护者的决定先做目录
迁移，原因是目录结构先行，且边界修复大多需要 GPU 主机才能验证，不应阻塞搬家。收编分支推后到搬家
之后，按 §8 处理。

## 11. 执行记录

执行日期 2026-12-10 至 12-11。基线 `gpu-api` @ `6157b3f6`，分支 `refactor/directory-layout`，
搬家前 tag `before-directory-restructure`。

### 提交

| 提交 | 内容 |
|---|---|
| `36e4afae` | cpu、gpu、runtime、tests 四个模块搬迁；`poseidon_shared` 定义移入 `cpu/CMakeLists.txt`；三个自编译 GPU 源的测试 target 显式补 `gpu/src` include 根 |
| `074526d4` | 两个应用、Google Benchmark 微基准、examples 搬入 `app/`；S2C 快照路径、Doc 的两行相对 include、五个 Python 测试的 import 同步 |
| `fd2eec79` | 四个 DSL 交付包、`scripts/qwen3_dsl`、计划生成脚本搬入 `dsl/` 与 `compiler/`；`dsl/.gitattributes` 与根 `.gitattributes` 的 DSL 规则同步 |
| `bc81b83b` | `scripts`、`runtime-artifacts`、`test-results` 改名为 `tools`、`artifacts`、`evidence`（3,289 个文件的 blob id 与相对路径逐一核对一致）；打包脚本、ignore/attributes 规则同步；新增 `evidence/README.md` 新旧路径对照表 |
| 步骤 5（本提交） | 根 README、`docs/` 全部链接与命令、各模块 README、CLAUDE.md、两份设计文档同步 |

### 本机验证（CPU-only，无 CUDA）

- 纯 CPU 库与 14 个示例程序在每一步后重新构建，最终状态全新构建的 `libposeidon_shared.so`
  与基线同字节数、字符串表仅有 36 条 `__FILE__` 路径不同。
- 最终状态 14 个示例程序逐个运行，与基线逐一对照：12 个通过；2 个在**未改动的
  `6157b3f6` 基线二进制上即失败**、搬后行为不变（异常消息只有 `__FILE__` 路径随搬迁变化）：
  `test_ckks_hybrid_decomp_count`（Release 下 BGV HYBRID 矩阵不匹配）、
  `test_ckks_multiply_matrix_bsgs_multi_thread`（`numth.cpp:309` 抛出
  `failed to find enough qualifying primes` 后 SIGABRT）。两者原因均未查，属既有问题，与迁移无关。
- Python：`app/resnet20_s2c_first` 37 项单测通过（8 项按基线跳过）；`compiler/plan_analysis`
  9 项通过；三个 DSL 交付包 `verify_manifest.py` 全部通过（34/37/39 个文件）。
- 静态核查：全仓库 CMake 引用的路径（除 agent22 快照内有意的一处）都能解析；`#include`
  与基线完全一致（1,039 条中 81 条外部/生成文件不变）；证据与 `Doc/` 之外无残留旧顶层路径。
- CMake 逻辑执行器（脚本模式、桩替代构建命令）在搬家前后输出一致：根入口 38 个 target、
  15 个 CTest；三个独立测试入口与 agent22 快照暂存树的 target、源文件、测试名完全相同。
  这是逻辑等价性核查，不是 configure，也不是编译。
- 文档：61 个 markdown 里 415 条相对链接逐一核对，除冻结的 `evidence/` 内部链接和指向未初始化
  dacapo 子模块的链接外全部可达。

### 未验证（需要 GPU 主机）

`poseidon::gpu`、两个 Runtime target、`poseidon_s2c_boot` 的编译；`app/resnet20_s2c_first` 与
`agent22_bootstrap` 的构建和运行；全部 CUDA 测试；离线包的产出。按 §7 的清单执行。

### 未决事项

- 分支 `refactor/directory-layout` 与 tag `before-directory-restructure` 已推送到 origin
  （2026-12-11，经 SSH；本机 origin 的 HTTPS 地址无凭据，推送用的一次性 URL，remote 配置未改）。
  GPU 主机验收通过后合入 `gpu-api`。
- 13 个带未合入提交的远端分支按 §8 的方式合并：先在旧布局上合入搬家前的基线，再整体合入新布局。
- `CLAUDE.md` 已随本提交入库；如维护者希望它不入库，删除即可，不影响其余内容。

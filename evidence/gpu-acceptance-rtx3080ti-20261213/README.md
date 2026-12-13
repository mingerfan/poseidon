# RTX 3080 Ti 上的 GPU 验收（目录迁移后首轮）

状态核对于 **2026-12-13**。被测源码是 `refactor/directory-layout` @ `c9712ee8`，它比搬迁完成时多一个提交：
本轮的第一次真实构建暴露了搬迁引入的一处错误，修复后才得到下面的结果。二进制和关键源文件的 SHA-256 见
[acceptance-build.status](acceptance-build.status)。

**本轮不构成完整验收。** 按维护者要求，三项大显存测试没有运行：ResNet20 完整推理、agent22 基准、三个自举
端到端测试。机器只有一张卡，多卡 NCCL/MPI 路径没有运行。离线包没有产出，原因见“离线打包”一节。本轮没有
任何性能结论：这里出现的时间只是单次运行的耗时。

## 环境

见 [environment.txt](environment.txt)。主机 `sthl`，一张 RTX 3080 Ti（12288 MiB，计算能力 8.6，驱动
620.73.04）。

- 系统自带的 `nvcc` 是 CUDA 11.5，配本机的 g++ 11.4 编不过这个仓库：用它构建最独立的 Tensor Core 测试，
  在 libstdc++ 的 `<functional>` 里报 `parameter packs not expanded`
  （[日志](01-tensor-core-gemm/cuda115-attempt/tensor_core_gemm.build.log.cuda115-failed)）。
- 改用 NVIDIA 官方 redist 包拼装的用户空间 CUDA 12.2.2，共 9 个组件，逐一按官方清单核对 SHA-256
  （[校验值](toolkit/cuda-12.2.2-components.sha256)、[下载记录](toolkit/fetch.log)）。这与仓库文档记录的
  CUDA 12.2 是同一版本。
- CMake 3.28.1（CLion 自带），GCC 11.4。完整参数见 [scripts/toolchain-args.txt](scripts/toolchain-args.txt)，
  环境变量见 [scripts/env.sh](scripts/env.sh)。
- 两处工具链问题花了不少时间，记在 [scripts/cmake-cupti-shim](scripts/cmake-cupti-shim) 的注释和
  [toolkit/findcupti-variants.txt](toolkit/findcupti-variants.txt) 里：只靠 PATH 时 CMake 选了系统的
  `nvcc` 11.5，必须导出 `CUDACXX`；CMake 3.28.1 的 FindCUDAToolkit 先 `unset` 了 `CUDAToolkit_ROOT_DIR`
  再用它找 CUPTI，需要把这个变量作为缓存变量传入，`CUDA::cupti` 才会出现。
- 每个 GPU 程序都在显存守护下运行：超过阈值就终止整个进程组并记录峰值
  （[scripts/run_under_vram_guard.sh](scripts/run_under_vram_guard.sh)）。轻量测试的阈值是 4096 MiB，
  65536 MLP 是 6144 MiB。各测试的峰值在对应的 `*.peak_MiB` 文件里。

## 结果

| 验收项 | 结果 | 证据 |
|---|---|---|
| 主构建：GPU 库、两个 Runtime 库、S2C 私有副本、编码基准、测试程序，共 17 个 target | 第一次失败，修复后通过（107 秒） | [第一次构建](02-runtime-gpu-build/build-attempt1-runtime-include-root.log)、[configure](02-runtime-gpu-build/configure.log)、[构建](02-runtime-gpu-build/build.log)、[退出码](02-runtime-gpu-build/build-exit-status) |
| `poseidon_runtime_cpu_api_tests` | 通过（4.76 秒） | [日志](03-runtime-light-tests/poseidon_runtime_cpu_api_tests.log) |
| `poseidon_runtime_gpu_api_tests` | 通过（13.48 秒，显存峰值 305 MiB） | [日志](03-runtime-light-tests/poseidon_runtime_gpu_api_tests.log)、[峰值](03-runtime-light-tests/poseidon_runtime_gpu_api_tests.peak_MiB) |
| `poseidon_gpu_encode_smoke`、`poseidon_gpu_plaintext_compression_smoke` | 通过（峰值 533 MiB） | [日志](03-runtime-light-tests/poseidon_gpu_encode_smoke.log)、[日志](03-runtime-light-tests/poseidon_gpu_plaintext_compression_smoke.log) |
| `poseidon_runtime_gpu_scalar_tests` | 失败，既有问题（发现 2） | [日志](03-runtime-light-tests/poseidon_runtime_gpu_scalar_tests.log) |
| `poseidon_runtime_gpu_prepare_oom_tests` | 失败，既有问题（发现 2） | [日志](03-runtime-light-tests/poseidon_runtime_gpu_prepare_oom_tests.log) |
| 三个 `poseidon_runtime_gpu_bootstrap_e2e_*` | 未运行（按要求排除） | — |
| ResNet20 应用：构建 + 三个 CTest | 通过（三项都不分配 GPU，峰值 11 MiB） | [configure](04-resnet20/configure.log)、[构建](04-resnet20/build.log)、[metadata](04-resnet20/ctest/resnet20_s2c_first_metadata.log)、[DFT 重打包](04-resnet20/ctest/test_homomorphic_dft_repack.log)、[权重支持](04-resnet20/ctest/resnet20_s2c_support.log) |
| ResNet20 完整推理 | 未运行（按要求排除） | — |
| agent22：`run.sh --build-only` | 通过（81 秒，没有运行） | [日志](05-agent22/build.log)、[退出码](05-agent22/build-only-exit-status) |
| agent22 基准运行 | 未运行（按要求排除） | — |
| `tests/gpu/tensor_core_gemm`：两个 CTest + 基准 | 通过（三条路径校验均为 pass） | [CTest](01-tensor-core-gemm/tensor_core_gemm.ctest.log)、[基准](01-tensor-core-gemm/tensor_core_gemm.bench.log) |
| `tests/gpu/gpu_data_struct`：示例和存储生成测试 | 链接失败，既有问题（发现 3） | [构建](06-gpu-data-struct/gpu_data_struct.build.log)、[未定义符号](06-gpu-data-struct/undefined-symbols.txt) |
| `tests/gpu/gpu_data_struct`：CPU 密文生成测试（可选项） | 段错误，既有问题（发现 3） | [退出码](06-gpu-data-struct/cpu-ciphertext-generation-test-exit-status)、[回溯](06-gpu-data-struct/cpu_test_crash_backtrace.txt) |
| `artifacts/65536` 的 CPU MLP 和单卡 GPU MLP | 失败，既有问题（发现 2） | [CPU](08-artifacts-65536/cpu-mlp.log)、[GPU](08-artifacts-65536/gpu-mlp-1gpu.log)、[GPU 峰值](08-artifacts-65536/gpu-mlp-1gpu-peak-MiB) |
| 离线打包 | 脚本被环境挡住；脚本对布局敏感的部分单独验证通过 | 见“离线打包”一节 |

所有 GPU 测试的汇总行在 [03-runtime-light-tests/summary.txt](03-runtime-light-tests/summary.txt) 和
[04-resnet20/ctest/summary.txt](04-resnet20/ctest/summary.txt)。

## 发现 1：搬迁引入的错误（已修复）

主构建第一次运行时，`poseidon_cpu_api.cpp` 报
`poseidon/runtime_api/poseidon_cpu_api.h: No such file or directory`
（[日志第 201 行](02-runtime-gpu-build/build-attempt1-runtime-include-root.log)）。

原因是提交 `36e4afae` 把 `poseidon_runtime_cpu_api`、`poseidon_runtime_gpu_api` 和 `poseidon_s2c_boot` 的
include 根设成了 `cpu/src`，而他们自己的头文件在 `runtime/src` 下。旧布局里 `src/` 一个根同时覆盖三层头文件，
所以之前不出问题。提交 `c9712ee8` 把这三个 target 的根改回 `runtime/src`，cpu 和 gpu 的根通过链接传递获得。

搬家时用的检查没有发现它：脚本模式的执行器只核对路径是否存在、target 和源文件是否与搬家前相同，没有按
target 核对“这个 target 的 include 目录能否解析它自己源文件的 include”。真实编译补上了这一环。

## 发现 2：既有回归，密钥生成要求非零汉明重量

`scalar`、`prepare_oom` 两个测试和 65536 的端到端运行器报的是同一条消息：
`fixed secret Hamming weight requires 1 <= h <= N`。

- 自提交 `61c538f7c`（2026-11-26）起，`KeyGenerator` 对 CKKS 一律用固定汉明重量采样器，并在重量为 0 时
  抛异常。相关源码位置见 [hamming_weight_sources.txt](07-hamming-weight/hamming_weight_sources.txt)。
- 只有 `poseidon_gpu_api_test.cpp` 和 `poseidon_gpu_bootstrap_e2e.cpp` 被同步更新，显式传了 192。其余沿用
  默认值 0 的调用点都会抛异常。
- **A/B 复现**：用与 `poseidon_gpu_scalar_test.cpp` 第 100–102 行相同的参数构造 `KeyGenerator`
  （[程序](07-hamming-weight/repro_hamming.cpp)）。搬家前的基线 `6157b3f6`
  （[输出](07-hamming-weight/hamming_repro_A_baseline.txt)）和当前分支
  （[输出](07-hamming-weight/hamming_repro_B_current.txt)）抛出同一个异常。
- 端到端运行器的 A/B：基线的 `poseidon_runtime_cpu_mlp_e2e`（[构建](08-artifacts-65536/baseline-runner/baseline_runtime.build.log)）
  跑同一份计划，报同一行错误（[日志](08-artifacts-65536/baseline-runner/cpu-mlp.log)）。

影响面比两个测试大：所有从 OperatorSpec 构建上下文的端到端运行器都会受影响，仓库自带的
`artifacts/65536` 计划在这个分支上无法执行。算子规格里没有汉明重量字段，三份已提交的规格文件都没有它。
本轮没有修这个问题，汉明重量应该由规格、测试还是 `KeyGenerator` 的默认行为提供，需要维护者决定。

## 发现 3：既有问题，独立测试入口的源文件清单过期

`tests/gpu/gpu_data_struct/CMakeLists.txt` 把 16 个 GPU 库源文件直接编进自己的程序，而 GPU 库有 19 个。
缺的三个是 `gpu_bootstrap_profile.cpp`、`gpu_double_hoist.cpp` 和 `kernels/gpu_double_hoist_kernels.cu`，
所以示例程序和存储生成测试各有一批未定义符号
（[清单](06-gpu-data-struct/undefined-symbols.txt)）。在基线上构建同一个入口，未定义符号的集合逐一相同
（[基线构建](06-gpu-data-struct/baseline/baseline_gpu_data_struct.build.log)）。这就是设计文档边界违规
第 4 条所说的脆弱之处，修法是让它链接 `poseidon::gpu`。

同一入口里默认关闭的 CPU 测试 `test_cpu_ciphertext_generation` 一启动就段错误：第一处异常出在编码时的
内存池分配，随后在异常展开、析构 `Decryptor` 时跳到非法地址（[回溯](06-gpu-data-struct/cpu_test_crash_backtrace.txt)）。
基线上退出码相同，都是 139（[当前](06-gpu-data-struct/cpu-ciphertext-generation-test-exit-status)、
[基线](06-gpu-data-struct/baseline/cpu-ciphertext-generation-test-exit-status)）。原因没有查清。

## 离线打包

`tools/package_offline_gpu_runtime.sh` 在本机运行 1 秒后退出，退出码 23
（[日志](09-packaging/packaging.log)、[退出码](09-packaging/packaging-exit-status)）：它要复制
`third_party/ckks-runtime/third_party/dacapo/review_artifacts/mlp/65536/` 下的四个目录，而
`review_artifacts/` 在 dacapo 仓库里是被 `.gitignore` 忽略的编译器产出，只存在于生成过计划的机器上。
嵌套的 dacapo 子模块本身已按文档方式检出（`6e75be29`）。这与搬迁无关。

脚本跑不到后面的步骤，所以把它对目录布局敏感的部分单独执行了一遍：

- 用脚本自己的 23 条排除规则（[rsync-excludes.txt](09-packaging/rsync-excludes.txt)）搭出一棵打包树。
  `evidence/` 和 `.git` 被排除，各模块目录、`artifacts/`、agent22 的快照和 S2C 目录都在。
- 脚本的 CMake 输入扫描得到 698 个文件（[清单](09-packaging/cmake-inputs.txt)），在打包树里全部存在；
  脚本要求的运行计划文件也都不缺。汇总见 [staged-tree-notes.txt](09-packaging/staged-tree-notes.txt)。
- 在这棵树上按脚本原样的参数 configure 并编译 `poseidon_runtime_gpu_mlp_e2e`：通过
  （[configure](09-packaging/staged-tree-configure.log)、[构建](09-packaging/staged-tree-build.log)）。

没有验证的部分：SHA256SUMS 清单和压缩包本身的生成。

顺带发现：脚本的排除规则不含 `.idea/`、`.claude/` 和 `cmake-build-debug/`。在有 CLion 的机器上打包，这些
目录会进包，本机是 345 个文件、4.8 MB。

## 未覆盖

- ResNet20 完整推理、agent22 基准、三个自举端到端测试：它们需要 17–31 GiB 显存，12 GB 的卡放不下，
  维护者也要求不跑。自举是 S2C 私有副本的主要用途，所以 `poseidon_s2c_boot` 本轮只验证到“能编译”。
- 4 卡和 8 卡计划、MPI/NCCL 传输：只有一张卡。
- Qwen 端到端：权重和 fixture 不在 git 里。
- 任何数值或性能结论。通过的测试只说明在当前布局下能构建、所列用例能通过。
- 真实的 Runtime GPU 端到端执行。能跑的候选（65536 计划）被发现 2 挡住了。

## 复现

```bash
source scripts/env.sh                      # 按本机路径调整前缀
mapfile -t TC < scripts/toolchain-args.txt
cmake -S . -B <build> -DCMAKE_BUILD_TYPE=Release -DPOSEIDON_USE_OPENMP=ON \
  -DPOSEIDON_BUILD_DEPS=OFF -DPOSEIDON_USE_ZLIB=OFF -DPOSEIDON_USE_ZSTD=OFF -DPOSEIDON_USE_MSGSL=OFF \
  -DPOSEIDON_BUILD_BENCH=OFF -DPOSEIDON_BUILD_EXAMPLES=OFF \
  -DPOSEIDON_BUILD_CKKS_RUNTIME_API=ON -DPOSEIDON_BUILD_CKKS_RUNTIME_TESTS=ON \
  -DPOSEIDON_BUILD_CKKS_RUNTIME_GPU_TESTS=ON -DPOSEIDON_BUILD_GPU_ENCODE_BENCH=ON "${TC[@]}"
cmake --build <build> -j32
scripts/run_ctest_list.sh <build> <out> 4096 poseidon_runtime_cpu_api_tests poseidon_runtime_gpu_api_tests
```

ResNet20 和 agent22 与文档流程的差异：`build.sh` 写死了架构 70，也不传工具链参数，所以在 `tests/gpu/bootstrapping`
入口上手工执行了同样的 configure 和构建，架构改为 86。agent22 用的是 `run.sh --build-only`，
通过环境变量指定 CMake、nvcc 和架构；`--build-only` 必须是第一个参数，否则脚本会直接启动基准。

## 文件索引（上文未逐个引用的文件）

退出码：Tensor Core 的 [configure](01-tensor-core-gemm/tensor_core_gemm-configure-exit-status)、
[build](01-tensor-core-gemm/tensor_core_gemm-build-exit-status)、[ctest](01-tensor-core-gemm/tensor_core_gemm-ctest-exit-status)、
[bench](01-tensor-core-gemm/tensor_core_gemm-bench-exit-status)；主构建的
[configure](02-runtime-gpu-build/configure-exit-status)；ResNet20 的 [configure](04-resnet20/configure-exit-status)、
[build](04-resnet20/build-exit-status)；65536 的 [CPU](08-artifacts-65536/cpu-mlp-exit-status)、
[GPU](08-artifacts-65536/gpu-mlp-1gpu-exit-status)、[基线 CPU](08-artifacts-65536/baseline-runner/cpu-mlp-exit-status)。

显存峰值：[CPU API](03-runtime-light-tests/poseidon_runtime_cpu_api_tests.peak_MiB)、
[scalar](03-runtime-light-tests/poseidon_runtime_gpu_scalar_tests.peak_MiB)、
[prepare_oom](03-runtime-light-tests/poseidon_runtime_gpu_prepare_oom_tests.peak_MiB)、
[encode smoke](03-runtime-light-tests/poseidon_gpu_encode_smoke.peak_MiB)、
[compression smoke](03-runtime-light-tests/poseidon_gpu_plaintext_compression_smoke.peak_MiB)、
[metadata](04-resnet20/ctest/resnet20_s2c_first_metadata.peak_MiB)、
[DFT 重打包](04-resnet20/ctest/test_homomorphic_dft_repack.peak_MiB)、
[权重支持](04-resnet20/ctest/resnet20_s2c_support.peak_MiB)。

其余日志：Tensor Core 的 [configure](01-tensor-core-gemm/tensor_core_gemm.configure.log) 和
[build](01-tensor-core-gemm/tensor_core_gemm.build.log)、系统 CUDA 11.5 的
[configure](01-tensor-core-gemm/cuda115-attempt/tensor_core_gemm.configure.log.cuda115-failed)；
agent22 的 [第一次构建](05-agent22/build-attempt1-cmake-wrapper.log)（包装脚本把 `--build` 挤到了后面）；
`gpu_data_struct` 的 [configure](06-gpu-data-struct/gpu_data_struct.configure.log)、
[第二个 target 的构建](06-gpu-data-struct/gpu_data_struct.build2.log)，以及基线的
[configure](06-gpu-data-struct/baseline/baseline_gpu_data_struct.configure.log)、
[再 configure](06-gpu-data-struct/baseline/baseline_gpu_data_struct.configure2.log)、
[构建 CPU 测试](06-gpu-data-struct/baseline/baseline_gpu_data_struct.build2.log)；CPU 密文生成测试的
[当前日志](06-gpu-data-struct/cpu-ciphertext-generation-test.log) 和
[基线日志](06-gpu-data-struct/baseline/cpu-ciphertext-generation-test.log)（都是空文件，进程在输出刷新前就崩溃了）；
基线运行器的 [configure](08-artifacts-65536/baseline-runner/baseline_runtime.configure.log)。

脚本和探针：[fetch_cuda_redist.py](scripts/fetch_cuda_redist.py)、[run_ctest_list.sh](scripts/run_ctest_list.sh)、
[toolkit/A_module_form.cmake](toolkit/A_module_form.cmake)、[toolkit/B_two_args.cmake](toolkit/B_two_args.cmake)。

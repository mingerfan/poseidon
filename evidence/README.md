# evidence

运行证据：日志、JSON 报告、构建状态和哈希绑定。每个专题一个目录，目录内的 README 用链接把结论指向具体文件。

## 本目录的内容不随目录迁移改写

本目录原名 `test-results/`，2026-12-10 整体改名为 `evidence/`，内部文件一个字节没有改动。
其中的路径、哈希和命令记录的是**当时**的状态：16 个 JSON 把 `src/poseidon/...` 路径与 SHA-256 绑定在
一起，全部 3,156 个文件里约 120 个以命令或说明的形式提到旧顶层目录。这些记录保持原样，改写会让它们失真。

读到旧路径时按下面的对应关系换算；需要在旧路径上核对原始文件，使用 tag
`before-directory-restructure`（迁移前的最后一个提交 `6157b3f6`）。

## 新旧路径对照

| 旧路径 | 现路径 |
|---|---|
| `src/poseidon/` 顶层文件与 `advance`、`basics`、`util`、`key`、`evaluator`、`factory` | `cpu/src/poseidon/` 下同名位置 |
| `src/poseidon/gpu/` | `gpu/src/poseidon/gpu/` |
| `src/poseidon/runtime_api/` | `runtime/src/poseidon/runtime_api/` |
| `src/poseidon/tests/runtime_api/` | `tests/runtime/` |
| `src/poseidon/tests/{bootstrapping,gpu_data_struct,gpu_encode,tensor_core_gemm}/` | `tests/gpu/` 下同名目录 |
| `bench/resnet20_s2c_first/`、`bench/bootstrap_agent22/` | `app/` 下同名目录 |
| `bench/` 根下的微基准源文件与 `bench/cmake/` | `app/micro_bench/` |
| `examples/{bfv,bgv,ckks}/` | `app/examples/` 下同名目录 |
| `DSL/DSL_benchmark/llm_dsl/` | `dsl/models/qwen2.5/` |
| `scripts/qwen3_dsl/` | `dsl/models/qwen3/` |
| `DSL/DSL_agent/` | `dsl/agent/` |
| `scripts/generate_*_plans.py` | `compiler/drivers/` |
| `scripts/estimate_runtime_plan_memory.py` 及其测试 | `compiler/plan_analysis/` |
| `scripts/` 其余脚本 | `tools/` |
| `runtime-artifacts/` | `artifacts/` |
| `test-results/` | `evidence/` |

target 名、CMake 选项名、`#include "poseidon/..."` 的写法、文件名和测试名都没有变，所以证据里的
可执行文件名和 CTest 名仍然有效。

## 证据目录里保留的脚本

部分专题目录带有当次运行使用的构建或复测脚本（例如 `waterline-20261013/build-188.sh`、
`run_v100_operator_*.sh`）。它们记录的是当时服务器上的路径，其中有些写死了服务器本机的绝对路径，
不保证在当前布局下可以直接运行。

## 本目录不进离线包

`tools/package_offline_gpu_runtime.sh` 在打包时排除本目录。

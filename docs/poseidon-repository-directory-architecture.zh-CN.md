# 仓库分层目录架构设计（设计稿）

- 状态：**目录迁移已于 2026-12-11 执行**，见
  [poseidon-directory-migration-plan.zh-CN.md](poseidon-directory-migration-plan.zh-CN.md) 的 §11 执行记录
  （分支 `refactor/directory-layout`，搬家前 tag `before-directory-restructure`）。
  本文其余内容仍是目标设计：`include/` 与 `src/` 的物理拆分、各模块 CMake target 重命名
  （`poseidon::cpu` 等）、§6 边界修复与 §7 守卫**尚未执行**，边界违规清单在搬家后原样存在。
- 与目标树的差异：已落地的顶层目录为 `cpu gpu runtime tests app dsl compiler tools artifacts
  evidence docs Doc experiments third_party`（目录名全小写，应用层为单数 `app`）；`dsl/` 目前只包含
  `models/`（qwen2.5、qwen3）与 `agent/`，本文目标树里的 `dsl/pyproject.toml`、`hecate_kernels/`、
  `dsl/tests/` 待 Agent 分支合入时归位。
- 基线：所有数字为 `gpu-api` @ `6157b3f6`（2026-11-30）快照上的静态核查结果
  （`#include` 矩阵、CMake 跨目录引用、13 组试合并、git 提交统计），核查本身**未经过构建或测试验证**
  （本地开发机无 CUDA；试合并为文本层面）。
- 关联文档：[ckks-runtime-api-next-steps.md](ckks-runtime-api-next-steps.md)、
  [dacapo-memory-management-system-background.zh-CN.md](dacapo-memory-management-system-background.zh-CN.md)。

## 1. 背景与结论

当前仓库按长期分支管理功能模块（`framework` / `benchmark` / `gpu-api` / `cpu-api`，另有 13 个带
未合入提交的远端分支），每个分支都是整棵树的完整副本。核查到的实际成本：

| 问题 | 证据（gpu-api 快照核查） |
|---|---|
| 同一功能两套实现 | S2C 原生自举在 gpu-api 用构建期拼装的私有副本（tar 快照 + 两个补丁 + 命名空间改写，48 文件 / 65,852 行），其中 12 个文件与主 GPU 库逐行相同、被编译两遍；`framework` 分支已将其并入主库（`s2c_gpu` 引用为 0） |
| 依赖版本随分支漂移 | 11 个分支固定了 6 个不同的 `third_party/ckks-runtime` 子模块指针；`gs/feat-application` 未固定 |
| 冲突集中于少数热点文件 | 13 组试合并中 `basics/util/rlwe.cpp` 冲突 8 次、`gpu/gpu_evaluator.h` 7 次、`key/keyswitch_base.cpp` 6 次、`runtime_api/poseidon_gpu_api.cpp` 5 次 |
| 同一改动在多分支重复提交 | `rlwe.cpp` 的 16 行改动在 framework / benchmark / resnet20-fused-d31 上内容一致、与 gpu-api 略有差异，构成必然冲突 |
| 提交天然跨模块 | gpu-api 领先 main 的 436 个提交中 62% 触及 ≥2 个模块，23 个提交同时改 ≥2 个 C++ 层（core / gpu / runtime）——第一方 C++ 层不适合拆成独立子仓库 |
| 仓库体积被证据数据主导 | 跟踪内容约 214 MB，其中 `test-results/` 110.8 MB（3,156 文件）、`bench/` 50.1 MB（含 45.5 MB 的 `testFile/test_values.txt`）、`third_party/` 34.6 MB，`src/` 仅 5.4 MB |

**结论：分支是时间维度，目录才是结构维度。** 目标形态为唯一主干 + 目录即模块
（CMake target 是唯一合法依赖方式），仅对外部工具链保留子模块（见 §3.1）。

## 2. 关键修正：两条轴不能混为一谈

“DSL → compiler → app → runtime → CPU/GPU”的自顶向下顺序描述的是**执行流水线轴**
（数据怎么流），这一顺序本身正确；但目录架构与依赖守卫必须按**构建依赖轴**（谁链接谁）摆放，
原因有三（均经代码核查）：

1. **DSL 与 compiler 是孤岛。** 全部 C++ 代码不链接、不 include 它们；交互只通过文件
   （`.mlir` → RuntimePlan + bundle），调用方式是脚本经 subprocess 调 `hecate-opt`。
   C++ 侧唯一链接的外部编译器侧构件是 ckks-runtime（10 个头文件、
   `ckks_runtime::core` / `ckks_runtime::plan_json` 两个 target），它定义的是 Runtime
   执行协议，不是 DSL。
2. **app 直连底层库。** `bench/resnet20_s2c_first` 与 `bench/bootstrap_agent22`
   的 CMake 直接链接 `poseidon::gpu`，不经过 runtime。
3. **experiment 不是中间层。** 现有“实验”是两种东西：作为代码（`experiments/` 的独立
   Python 程序、`Doc/analysis/` 里链库的精度程序）它是与 app 平级的**叶子**；作为产物
   （`test-results/` 的日志、JSON、哈希绑定）它是**证据数据**，应与代码分离。

### 2.1 执行流水线轴（数据怎么流）

```mermaid
flowchart LR
    plain["明文模型与权重<br/>(safetensors / NPY)"] --> dsl["dsl/<br/>Hecate Python 追踪<br/>hc.func → hc.save"]
    dsl -- "Earth MLIR<br/>(.mlir / .mlirbc)" --> comp["compiler/<br/>hecate-opt --dacapo<br/>Boot 插入 · 放置 · 通信<br/>内存 · Waterline 明文调度"]
    comp -- "RuntimePlan + OperatorSpec<br/>+ 明文 bundle" --> apps["app/<br/>绑定输入、容差与 Boot profile"]
    apps --> rt["runtime/<br/>preflight → 按计划执行"]
    rt --> hw["gpu/ 或 cpu/<br/>同态运算"]
    hw --> verify["解密 + 数值验证<br/>(固定容差，不放宽)"]
    verify --> ev["evidence/<br/>日志 · 哈希绑定 · 报告"]
```

### 2.2 构建依赖轴（目录与 CI 守卫按此摆放）

```mermaid
flowchart TD
    subgraph leaf["顶层叶子（只被依赖，禁止反向引用）"]
        APPS["app/<br/>应用与 e2e 驱动"]
        TESTS["tests/<br/>唯一 CTest 入口"]
        EXP["experiments/<br/>独立研究程序"]
    end
    subgraph exec["执行层"]
        RT["runtime/<br/>PoseidonCpuApi + PoseidonGpuApi<br/>(两个后端同层，不下沉)"]
    end
    subgraph lib["底层库"]
        GPU["gpu/<br/>(poseidon::gpu)"]
        CPU["cpu/<br/>(poseidon::cpu)"]
    end
    subgraph island["孤岛：无 C++ 链接关系，只交换文件"]
        DSLI["dsl/"]
        COMP["compiler/"]
    end
    subgraph parallel["并行：构建外目录"]
        TOOLS["tools/"]
        ART["artifacts/"]
        EVI["evidence/"]
        DOC["docs/"]
    end
    TP["third_party/"]

    APPS --> RT
    APPS --> GPU
    APPS --> CPU
    TESTS --> RT
    TESTS --> GPU
    TESTS --> CPU
    EXP --> GPU
    EXP --> CPU
    RT --> CPU
    RT --> GPU
    GPU --> CPU
    RT -. "ckks_runtime::core / plan_json" .-> TP
    GPU -. "RMM 栈 / CUDA" .-> TP
    CPU -. "GMP" .-> TP
    DSLI -. "产物: .mlir 文件" .-> COMP
```

要点：

- `dsl/` 与 `compiler/` 与 C++ 树**并列**，不在其上游；画依赖图时它们不压在顶层。
- 顶层叶子到库是三条箭头（`app → {runtime, gpu, cpu}`），不是只到 runtime。
- 两个 Runtime 后端留在 `runtime/` 同一层：若拆进 `cpu/`、`gpu/`，两个底层库都要
  依赖 ckks-runtime，污染依赖方向。

### 2.3 目标分支模型（配合目录架构）

目录即模块之后，分支回归时间维度：唯一主干，短命功能分支，验收用 tag 固定子模块指针
（取代现在手工在 markdown 里记录 Poseidon + ckks-runtime + DaCapo 三个哈希）。

```mermaid
gitGraph
    commit id: "trunk"
    commit id: "边界修复 / 守卫"
    branch feat/hoist
    commit id: "功能提交（存活以天计）"
    commit id: "本地回归通过"
    checkout main
    merge feat/hoist id: "合入后删除分支"
    commit id: "GPU 主机验收记录" tag: "acceptance-tag"
```

## 3. 目标目录结构

```text
poseidon/
├── CMakeLists.txt              只汇总选项与 add_subdirectory，不含源文件
├── cmake/                      现有，不动：FindGMP 与各依赖的 FetchContent 配方
│
├── dsl/                        孤岛①：Python 包，不被任何 C++ 链接
│   ├── pyproject.toml
│   ├── hecate_kernels/         ops / qwen_layers / qwen_nonlinear，及 agent 的 poly、approx、layout
│   ├── models/
│   │   ├── qwen3/              原 scripts/qwen3_dsl 的模型代码、校准与追踪脚本
│   │   ├── qwen2.5/            原 DSL/DSL_benchmark/llm_dsl 的四个交付包
│   │   ├── bert/  llama/       framework 分支的前端
│   │   └── resnet/             hsb 分支的 no-hoist 包
│   ├── agent/                  lhy-agent-dsl 分支的 DSL_agent/scripts（PT-DSL 与规划器）
│   └── tests/
│
├── compiler/                   孤岛②：Dacapo 接入，不被任何 C++ 链接
│   ├── profiles/               operator-spec / compiler-profile / communication-profile
│   ├── drivers/                compile_plans.py、generate_*plan*.py、compile_decode.py
│   ├── plan_analysis/          estimate_runtime_plan_memory.py 等
│   └── patches/dacapo/          Agent 分支的 11 个补丁
│
├── app/                       顶层叶子：resnet20_s2c_first、bootstrap_agent22、
│                               qwen/MLP e2e 驱动、原 Doc/analysis 的精度程序、llama_manual、
│                               原 bench 下的 Google Benchmark 微基准、原 examples
├── experiments/                顶层叶子：独立研究程序（bootstrap_coeff22 等）
│
├── runtime/                    执行器
│   ├── CMakeLists.txt          target: poseidon::runtime_cpu、poseidon::runtime_gpu
│   ├── include/poseidon/runtime_api/
│   └── src/poseidon/runtime_api/
│       ├── cpu_api/            原 poseidon_cpu_api.*
│       ├── gpu_api/            原 poseidon_gpu_api.*、gpu_plaintext_encoder.cu、
│       │                       rescale_normalization.h、rotation_key_basis.h、s2c_bootstrap.*
│       └── communication/      本地拷贝、对象拷贝、NCCL/MPI 传输（原样）
│
├── gpu/                        GPU 库
│   ├── CMakeLists.txt          target: poseidon::gpu
│   ├── include/poseidon/gpu/   公开闭包约 21 个头文件
│   └── src/poseidon/gpu/
│       ├── *                   evaluator、四个 handler、uploader、parameter
│       ├── kernels/            *.cu
│       └── s2c/                原 runtime_api/s2c 的私有副本并入此处，只保留一套实现
│
├── cpu/                        CPU 同态库
│   ├── CMakeLists.txt          target: poseidon::cpu（原 poseidon_shared）
│   ├── include/poseidon/       公开闭包约 67 个头文件
│   └── src/poseidon/           实现与内部头文件；子目录名先保持不变
│       ├── *                   顶层 11 对：context、parameters、ciphertext、加解密、编码
│       ├── basics/  util/      数学、RNS、NTT、内存池
│       ├── key/                密钥与 keyswitch 策略
│       ├── evaluator/          各 scheme 求值器
│       ├── advance/            CPU 自举
│       └── factory/
│
├── tests/                      全部测试，唯一 CTest 入口
│   ├── CMakeLists.txt
│   └── cpu/  gpu/  runtime/  python/     ← 按层分子目录，CI 按路径触发
│
├── tools/                      构建外工具：profiling、benchmark_*.py、打包脚本
├── artifacts/                  原 runtime-artifacts：可复跑计划、fixture、bundle
├── evidence/                   原 test-results：证据数据；大文件移 LFS / 制品库，仓库留 README + 哈希清单
├── docs/                       设计文档（合并原 docs/ 与 Doc/ 的文字部分）
├── experiments/                （见上）
└── third_party/                外部依赖（三类，见 §3.1）
```

### 3.1 职责与允许依赖

| 目录 | 职责 | 允许依赖 | 规模（gpu-api 快照） |
|---|---|---|---|
| `cpu/` | CPU 同态库（CKKS/BFV/BGV、自举） | 仅 `third_party/`（GMP 等） | 94 头文件 / 71,521 行；被外层直接引用 35 个头，含传递闭包 67 个 |
| `gpu/` | GPU 库与全部 CUDA kernel；S2C 并入后的唯一自举实现 | `cpu/`、CUDA、RMM | 22 头文件 / 47,100 行；公开闭包 21 个 |
| `runtime/` | RuntimePlan 执行器（两个后端同层） | `cpu/`、`gpu/`、`ckks_runtime::core` | 12 头文件 / 7,619 行；公开闭包 9 个 |
| `app/` | 应用与 e2e 驱动，叶子 | 以上全部 | — |
| `experiments/` | 独立研究程序，叶子 | 以上全部 | — |
| `tests/` | 全部测试，叶子 | 以上全部 | 25,694 行 |
| `dsl/` | Hecate 追踪 kernel 库、模型源码、Agent | 无 C++ 依赖；产物为 `.mlir` 文件 | — |
| `compiler/` | 编译 profile、驱动脚本、Dacapo 补丁 | 无 C++ 依赖；产物为 RuntimePlan 文件 | — |
| `tools/` `docs/` | 构建外脚本与文档 | 不参与构建 | — |
| `artifacts/` `evidence/` | 可复跑制品与证据数据 | 数据，与代码分离 | 122 / 3,156 文件 |
| `third_party/` | 见下表 | 底座 | 34.6 MB |

`third_party/` 内部三类不同性质，分开管理：

| 内容 | 性质 | 管理方式 |
|---|---|---|
| `ckks-runtime`（含嵌套 Dacapo） | **链接依赖**：runtime 与 e2e 链接 `ckks_runtime::core` / `plan_json`，引用其 10 个头文件 | 子模块；指针随验收 tag 固定 |
| Dacapo 的 `hecate-opt` | 构建期工具，脚本经 subprocess 调用 | 随上一条，不单独 vendor |
| RMM 栈（rmm / cccl / fmt / spdlog / cpm / nvtx / rapids-cmake） | 仅 GPU 构建用的源内 vendored 依赖 | 保持现状；由 `package_offline_gpu_runtime.sh` 管离线包 |

两条禁令：**任何库目录不得引用 `app/`、`tests/`、`experiments/`、`docs/`、`artifacts/`、`evidence/`；
`cpu/` 与 `gpu/` 不得依赖 `runtime/`、`fhegpu`、`ckks_runtime`。**

## 4. `cpu/` 内部层次

子目录名先不动，但依赖须整理为单向（低层不得引用高层）：

```mermaid
flowchart LR
    FAC["factory/<br/>PoseidonFactory 门面"] --> ADV["advance/<br/>CPU 自举"]
    ADV --> EVL["evaluator/<br/>scheme 求值器"]
    EVL --> KT["key/ + 顶层<br/>密钥 · keyswitch · 加解密 · 编码"]
    KT --> BU["basics/ + util/<br/>数学 · RNS · NTT · 内存池"]
```

三个现存环需要拆除：

| 环 | 位置 | 修法 |
|---|---|---|
| `basics/util/rlwe.h` 引用顶层与密钥头（`ciphertext.h`、`publickey.h`、`secretkey.h`、`poseidon_context.h`） | [rlwe.h](../src/poseidon/basics/util/rlwe.h) `:4-8` | RLWE 采样上移到 `key/` |
| `advance/bootstrapper.h` 为取 `BootstrapConfig` 引用 `evaluator_ckks_base.h` | [bootstrapper.h](../src/poseidon/advance/bootstrapper.h) `:5` | `BootstrapConfig` / `BootstrapTrace` 独立成头 |
| `keygenerator.cpp` 引用 `factory/poseidon_factory.h` | [keygenerator.cpp](../src/poseidon/keygenerator.cpp) `:12` | 依赖方向反转：factory → keygenerator |

## 5. 现有文件归位映射

| 现有位置（gpu-api） | 目标位置 |
|---|---|
| `src/poseidon/` 顶层 + 六个子目录 | `cpu/` |
| `src/poseidon/gpu/` | `gpu/` |
| `src/poseidon/runtime_api/` 直属源文件 | `runtime/src/poseidon/runtime_api/{cpu_api,gpu_api}/` |
| `src/poseidon/runtime_api/communication/` | `runtime/.../communication/`（原样） |
| `src/poseidon/runtime_api/s2c/` | 实现并入 `gpu/src/poseidon/gpu/s2c/`；`native_boot.*` 留在 `runtime/` 的 `gpu_api/` |
| `src/poseidon/tests/runtime_api/` | `tests/runtime/` |
| `src/poseidon/tests/` 其余四个目录 | `tests/gpu/`（`bootstrapping` 中仍有效的部分进 `tests/cpu/`） |
| `bench/resnet20_s2c_first/`、`bench/bootstrap_agent22/` | `app/` 同名目录 |
| `bench/` 其余（Google Benchmark 源） | `app/micro_bench/` |
| `examples/` | `app/examples/` |
| `DSL/DSL_benchmark/llm_dsl/`、`scripts/qwen3_dsl/` 模型代码 | `dsl/models/` |
| `DSL/DSL_agent/scripts`（Agent）、其 Dacapo 补丁 | `dsl/agent/`、`compiler/patches/dacapo/` |
| `scripts/qwen3_dsl/{compile_plans.py, profiles/}`、`scripts/generate_*plan*.py` | `compiler/` |
| `scripts/` 分析、打包、监控脚本 | `tools/` |
| `Doc/analysis/` 精度程序、审计脚本、日志、fixture | 分别去 `app/`、`tools/`、`evidence/`、`artifacts/` |
| `runtime-artifacts/` | `artifacts/` |
| `test-results/` | `evidence/`（瘦身，见 §8 阶段 5） |

其他分支内容的归位（合并入主干时执行）：

| 分支 | 内容 | 目标位置 |
|---|---|---|
| `framework` | `bench/dsl/bert`、`bench/dsl/llama`（Python 前端部分） | `dsl/models/` |
| `framework` | `bench/dsl/llama` 的 C++ runner、`bench/manual/llama` | `app/` |
| `framework` | `key/cpu_hoist.*`、`tests/hoist` | `cpu/key/`、`tests/cpu/` |
| `framework` | `bench/fixtures/waterline` | `artifacts/` |
| `lhy-agent-dsl` | `DSL/DSL_agent/`、`DSL/DSL_benchmark/llm_dsl/Qwen25_24Layer_R121_DSL` | `dsl/agent/`、`dsl/models/qwen2.5/` |
| `gs/feat-application`、`hsb-*` | `benchmark/resnet*_gpu`、`Benchmark/dsl/resnet*` | `app/`、`dsl/models/resnet/` |

## 6. 必须先修的边界违规（在移动目录之前）

以下为当前快照中实际存在的反向引用与构建穿插，不修则分层只存在于纸面：

| # | 违规 | 位置 | 修法 |
|---|---|---|---|
| 1 | Runtime 从 `bench/` 的 tar 包拼装 GPU 源码并引用其头文件 | [s2c/CMakeLists.txt](../src/poseidon/runtime_api/s2c/CMakeLists.txt) `:4-6`、[native_boot.cpp](../src/poseidon/runtime_api/s2c/native_boot.cpp) `:6-9` | 实现并入 `poseidon::gpu`（framework 已做，可直接采用）；`bounded_keys.h`、`secret_audit.h`、`secure_sparse_secret.h`、`q50_p25.h` 移入库内 |
| 2 | 应用 include 分析目录中的源码 | [bench/resnet20_s2c_first/main.cpp](../bench/resnet20_s2c_first/main.cpp) `:9` | 精度程序移入 `app/`，应用只链接库 |
| 3 | 库的 CMake 编译 `tests/` 下 13 个测试程序 | [runtime_api/CMakeLists.txt](../src/poseidon/runtime_api/CMakeLists.txt) `:75-219`、[gpu/CMakeLists.txt](../src/poseidon/gpu/CMakeLists.txt) `:81-90` | 测试源归 `tests/`，由 tests 的 CMake 注册 |
| 4 | 测试直接把 16 个库源文件编进可执行文件 | [gpu_data_struct/CMakeLists.txt](../src/poseidon/tests/gpu_data_struct/CMakeLists.txt) `:88-106` | 改为链接 `poseidon::gpu` |
| 5 | 测试目录 `add_subdirectory` 仓库根，形成第二构建入口 | [bootstrapping/CMakeLists.txt](../src/poseidon/tests/bootstrapping/CMakeLists.txt) `:42` | 根 CMake 统一入口 |
| 6 | 核心库内部三个环 | 见 §4 | 拆环 |
| 7 | 63 处 `getenv()` 散布在 `gpu/` 库代码（另 tests 43 处） | `src/poseidon/gpu/` | 收敛为显式配置结构体，由程序入口注入（`GpuBootstrapProfileConfig` 已是范例） |
| 8 | `.gitattributes` 规则指向已不存在的路径，15 个 CRLF/混合行尾文件失去保护 | [.gitattributes](../.gitattributes) `:2`（`llm_dsl/**`） | 规则改指 `dsl/models/**` |

## 7. 边界强制方式

分层从习惯变成制度，靠三层机制：

1. **头文件布局**：每模块 `include/`（`target_include_directories` PUBLIC）+
   `src/`（PRIVATE）。上层想 include 一个未公开的头文件直接编译失败。
2. **CMake 约定**：源文件显式列举（不跨目录 glob）；target 只链接导出的别名
   （`poseidon::cpu` 等）；库不引用 `tests/`、`app/` 路径。
3. **CI 守卫**（先报告模式，违规清单清零后转强制）：
   - 每模块 include 前缀白名单（`cpu/`：`poseidon/*.h` 与六个子目录公开头；
     `gpu/`：`poseidon/gpu/*.h` 闭包 21 个；`runtime/`：`poseidon/runtime_api/*.h`）；
   - 任何模块不得 include `app/`、`tests/`、`experiments/`、`docs/`、`Doc/`、`bench/`；
   - `cpu/`、`gpu/` 不得 include `runtime_api/`、`fhegpu`、`ckks_runtime`；
   - CMake 源文件路径不跨出模块目录；所有测试注册到 CTest。

根 CMake 保持 ≥ 3.12（纯 CPU 构建在无 CUDA 机器上仍可用），`gpu/`、`runtime/` 子目录
各自声明 ≥ 3.26.4。

## 8. 迁移顺序

| 阶段 | 内容 | 冲突 / 验证 |
|---|---|---|
| 0 定主干 | `framework` 合入 `gpu-api`（framework 多 54 个提交且已消除私有副本，gpu-api 仅多 3 个） | 6 个冲突文件：`.gitattributes`、`rlwe.cpp`、`gpu_evaluator.h`、runtime CMake、`poseidon_gpu_api.cpp`、bootstrap e2e；GPU 主机回归通过后定为主干 |
| 1 收编分支 | 按试合并冲突从小到大：`feat/runtime-gpu-peer-preenable`（0；先删其根目录 `llm_dsl/` 避免与 `DSL/DSL_benchmark/llm_dsl` 并存）→ `benchmark`（0）→ `gs/feat-hoist`（3）→ `lhy-agent-dsl`（4）→ `resnet20-fused-d31`（6）→ `perf/llama-manual`（8）→ `gs/feat-application`（42+，基点为 7 月，按提交挑选、不整体合并）；已完全包含或过时的分支（`cpu-api`、`poseidon*`、`hardware/main`、`feat/mgpu-static-schedule`）打 tag 后归档 | 冲突数来自 §1 试合并，文本层面 |
| 2 修边界 | §6 全部条目，**不动文件位置**，每项可独立验证 | 逐项构建 + 回归 |
| 3 CI 守卫 | §7，报告模式先行 | 违规清单清零后 enforce |
| 4 目录拆分 | §3 目录树；先顶层移动（只挪文件），再 `include/` 与 `src/` 拆分（改 CMake）；同时拆分 `gpu_evaluator.cpp`（8,141 行）、`poseidon_gpu_api.cpp`（3,645 行）等巨型文件 | 纯 CPU 构建本机可验；GPU 部分需 GPU 主机 |
| 5 仓库瘦身 | `evidence/` 与 45.5 MB 测试数据移 LFS / 制品库，仓库留 README + 哈希清单（先例：[raw-profile-artifacts.json](../test-results/raw-profile-artifacts.json)） | 哈希绑定不丢 |

## 9. 兼容性承诺

- `#include "poseidon/..."` 的字符串**全部不变**：每个模块内保留 `include/poseidon/...`
  或 `src/poseidon/...` 的逻辑路径，只是 include 根换成各模块自身。
- 需要修改的只有三类：CMake 中的源文件路径、`run.sh` / `build.sh` 中的路径、Python 的
  import 路径（`scripts/qwen3_dsl` 等）。
- 纯 CPU 构建的 CMake 最低版本仍为 3.12；GPU / Runtime 构建仍要求 ≥ 3.26.4。

## 10. 本文未覆盖与未验证的内容

- 试合并为文本层面统计（`git merge --no-commit` 后清点冲突文件），**未构建、未跑测试**；
  本机无 CUDA，GPU 侧结论均需在 GPU 主机上复核。
- 各分支的功能描述来自其提交记录与分支内文档，未逐分支构建验证。
- 阶段 0–1 的收编涉及他人正在进行的工作，需要先约定合入窗口，不是纯技术操作。
- 本文不改动 [ckks-runtime-api-next-steps.md](ckks-runtime-api-next-steps.md) 所列的
  Runtime 功能缺口（跨 rank D2H、native Boot 资源上界等），目录架构与其正交。

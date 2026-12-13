# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Directory layout (2026-12-11)

The modules were relocated by pure moves onto this layout (branch `refactor/directory-layout`, tag
`before-directory-restructure` = `6157b3f6` for the old paths):

```text
cpu/       CPU HE library (target poseidon_shared)      include root: cpu/src
gpu/       GPU library (poseidon::gpu)                  include root: gpu/src
runtime/   Runtime API backends                         include root: runtime/src
tests/     all C++ tests (tests/runtime, tests/gpu/*)
app/       applications, e2e drivers, micro-benchmarks, examples
dsl/       Hecate tracing packages and model sources (no C++ build)
compiler/  plan-generation drivers and plan analysis
tools/     build-external scripts (packaging, trace analysis)
artifacts/ replayable RuntimePlans, fixtures, bundles (was runtime-artifacts/)
evidence/  run evidence (was test-results/) — historical records, never rewritten for the move
Doc/       dated analysis directories (unchanged); docs/ = plans, reviews, validations
```

Target names, CMake options, `#include "poseidon/..."` strings, file names and CTest names did not
change. Old paths recorded inside `evidence/` and dated reports resolve at the tag above; the mapping
table is [evidence/README.md](evidence/README.md).

## What this repository is

Poseidon is a CKKS/BFV/BGV homomorphic-encryption library with a CUDA GPU backend and a
"Runtime API" that executes plans emitted by the external **Dacapo** compiler. It is three
stacked layers, each gated by its own CMake option (all OFF unless stated):

| Layer | Target(s) | Gated by | Sources |
|---|---|---|---|
| Core CPU HE library | `poseidon_shared` (always built) | — | `cpu/src/poseidon/{basics,util,key,evaluator,advance,factory}`, top-level `*.cpp` |
| GPU library | `poseidon::gpu` (static) | `POSEIDON_BUILD_GPU` | `gpu/src/poseidon/gpu/` |
| Runtime API | `poseidon_runtime_cpu_api`, `poseidon_runtime_gpu_api` (+ `poseidon_s2c_boot`) | `POSEIDON_BUILD_CKKS_RUNTIME_API` | `runtime/src/poseidon/runtime_api/` |
| Applications | `poseidon_resnet20_s2c_first`, `agent22_bootstrap` | `POSEIDON_BUILD_RESNET20_S2C_FIRST` / standalone `run.sh` | `app/resnet20_s2c_first/`, `app/bootstrap_agent22/` |

Other options: `POSEIDON_BUILD_DEPS` (ON: fetch zlib/zstd/GSL/spdlog via FetchContent into
`<build>/thirdparty`), `POSEIDON_BUILD_EXAMPLES` (ON; builds `app/examples/{bfv,bgv,ckks}`),
`POSEIDON_BUILD_BENCH` (OFF, Google Benchmark → `poseidonbench` in `app/micro_bench`),
`ASAN`, `POSEIDON_USE_OPENMP`, `POSEIDON_BUILD_GPU_ENCODE_BENCH`.
Executables land in `<build>/bin/`. `CMAKE_CUDA_ARCHITECTURES` defaults to **75**; V100 hosts use 70.

The active development branch is **`gpu-api`** (local `main` is the stale upstream and is fully
contained in `gpu-api`). There are no Cursor/Copilot rule files.

## Build

### Core CPU library + examples (the only thing that builds without CUDA)

```bash
cmake -S . -B build && cmake --build build -j
build/bin/test_ckks_basic          # app/examples/ are runnable demos, not CTest tests
```

Requires only CMake ≥ 3.12 and a system GMP (`-DGMP_ROOT=...` if outside default paths).
Note: `POSEIDON_USE_SPDLOG=OFF` does not work — `cpu/src/poseidon/ckks_encoder.h` includes
spdlog unconditionally, so a spdlog (or `POSEIDON_BUILD_DEPS=ON`) is required.

### Runtime API — CPU

```bash
git submodule update --init --recursive third_party/ckks-runtime   # needed for any Runtime API build
cmake -S . -B build-runtime-cpu -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPOSEIDON_BUILD_CKKS_RUNTIME_API=ON -DPOSEIDON_BUILD_EXAMPLES=OFF
cmake --build build-runtime-cpu --target poseidon_runtime_cpu_api_tests
ctest --test-dir build-runtime-cpu -R poseidon_runtime_cpu_api_tests --output-on-failure
```

### Runtime API — GPU (needs CMake ≥ 3.26.4, CUDA with CUPTI, GMP, RAPIDS-24.12-compatible toolkit)

`gpu/src/poseidon/gpu/CMakeLists.txt` hard-fails unless the vendored RMM stack
(`third_party/{rmm,rapids-cmake,cpm,cccl,fmt,spdlog,nvtx}`) is complete. The documented known-good
configure (from `docs/gpu-bootstrap-migration.md`, V100 example) builds PIC fmt/spdlog into a prefix first:

```bash
work=build_bootstrap_migration; prefix="$PWD/$work/prefix"
cmake -S third_party/fmt -B "$work/fmt" -DFMT_TEST=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$work/fmt" --target install --parallel 8
cmake -S third_party/spdlog -B "$work/spdlog" -DSPDLOG_FMT_EXTERNAL_HO=ON -DSPDLOG_BUILD_EXAMPLE=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$work/spdlog" --target install --parallel 8
cmake -S . -B "$work/native" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_PREFIX_PATH="$prefix" -DPOSEIDON_USE_OPENMP=ON -DPOSEIDON_BUILD_DEPS=OFF \
  -DPOSEIDON_USE_ZLIB=OFF -DPOSEIDON_USE_ZSTD=OFF -DPOSEIDON_USE_MSGSL=OFF \
  -DPOSEIDON_BUILD_BENCH=OFF -DPOSEIDON_BUILD_EXAMPLES=OFF \
  -DPOSEIDON_BUILD_CKKS_RUNTIME_API=ON -DPOSEIDON_BUILD_CKKS_RUNTIME_TESTS=ON \
  -DPOSEIDON_BUILD_CKKS_RUNTIME_GPU_TESTS=ON
cmake --build "$work/native" --parallel 8 --target poseidon_runtime_gpu_bootstrap_e2e
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 \
  ctest --test-dir "$work/native" -R '^poseidon_runtime_gpu_bootstrap_e2e_' --output-on-failure
```

Sub-options under `POSEIDON_BUILD_CKKS_RUNTIME_API`: `_TESTS` (ON), `_GPU_TESTS` (OFF; requires
`_TESTS`), `_MPI` (OFF), `_GPU_NCCL` (OFF; needs `nccl.h` + `libnccl`; adds `poseidon_nccl_mpi_smoke`,
`poseidon_gpu_mpi_transfer_test`, `poseidon_gpu_mpi_plan_e2e`, `poseidon_gpu_mpi_runtime_e2e`).
See root `README.md` for the MPI/NCCL configure and `mpiexec` invocations.

`POSEIDON_BUILD_GPU=ON` alone builds just `poseidon::gpu` (used by `app/bootstrap_agent22/run.sh`).

### Standalone GPU test directories (not wired into the root build)

`tests/gpu/{bootstrapping,gpu_data_struct,tensor_core_gemm}` each have their own
`CMakeLists.txt` that **re-enters the repo root** (`add_subdirectory(POSEIDON_ROOT)`) with deps
forced OFF, so configuring them configures the whole project. Enter via `run.sh`:

```bash
bash tests/gpu/gpu_data_struct/run.sh     # builds + runs demo_gpu_ciphertext_add_handler; nsys/ncu modes via RUN_NSYS_*/RUN_NCU_* env
bash tests/gpu/tensor_core_gemm/run.sh    # CTest + bench
bash tests/gpu/bootstrapping/run.sh       # DO NOT expect this to work: target test_gpu_bootstrap_modraise is stale
```

`test_gpu_bootstrap_modraise` references a CPU method (`eval_mod_high_precision`) that no longer
exists on this branch (`docs/gpu-bootstrap-migration.md:92`). Use `poseidon_runtime_gpu_bootstrap_e2e`
instead. The bootstrapping dir is still useful as the *configure entry point* for the ResNet20 app.

`tests/gpu/gpu_data_struct` compiles a hand-copied list of 16 GPU library sources into its programs, but
the library has 19 (`gpu_bootstrap_profile.cpp`, `gpu_double_hoist.cpp`, `kernels/gpu_double_hoist_kernels.cu`
are missing), so `demo_gpu_ciphertext_add_handler` and `test_gpu_data_struct_generation` fail to link on
this branch (pre-existing; the fix is to link `poseidon::gpu` instead).

### Applications

```bash
# ResNet20 S2C-first (Release, sm_70, CUPTI). Copies binary to the path given as $1.
bash app/resnet20_s2c_first/build.sh /tmp/poseidon_resnet20_s2c_first
/tmp/poseidon_resnet20_s2c_first --metadata-only Doc/analysis/resnet20_joint_chain_20260911/relu_precision_fixture.txt 0
CUDA_VISIBLE_DEVICES=0 /tmp/poseidon_resnet20_s2c_first --unsafe-performance-only \
  Doc/analysis/resnet20_joint_chain_20260911/relu_precision_fixture.txt 0
python3 app/resnet20_s2c_first/summarize_performance.py /path/to/performance.log   # fail-closed log validator

# agent22 S2C-first bootstrap bench (extracts vendored snapshot, builds agent22_bootstrap, execs it).
# The run reserves a 17,664 MiB RMM pool. It is skipped ONLY when --build-only is the FIRST argument;
# `run.sh 18 <profile> --build-only` does NOT skip it.
./app/bootstrap_agent22/run.sh --build-only
./app/bootstrap_agent22/run.sh 18 s2c-first-degree22-da3-q43-dnum4
```

## Tests

**There is no test framework.** Every test is a standalone `int main()` with hand-rolled checks
(`require(cond, msg)` throwing `std::runtime_error`, `CHECK_TRUE`/`CHECK_EQ`, `[PASS]`/`[FAIL]`/`[SKIP]`
lines). **Exit code 77 = skipped** (no usable CUDA device), paired with `SKIP_RETURN_CODE 77` in CTest.

CTest-registered names (Runtime API build only):

- `poseidon_runtime_cpu_api_tests` (+ `_mpi_2_tests`, `_mpi_4_tests` under `_MPI`)
- `poseidon_runtime_gpu_api_tests`, `poseidon_runtime_gpu_scalar_tests` (needs exactly 1 visible GPU),
  `poseidon_runtime_gpu_prepare_oom_tests`, `poseidon_runtime_gpu_bootstrap_e2e_{degree59,degree30,degree22}`
- `poseidon_gpu_encode_smoke`, `poseidon_gpu_plaintext_compression_smoke` (encode bench option)
- `resnet20_s2c_first_metadata`, `test_homomorphic_dft_repack`, `resnet20_s2c_support` (ResNet20 build)

Run one: `ctest --test-dir BUILD -R <name> --output-on-failure`, or run the binary directly.

**Running a single case inside a binary** — there is no `--case` filter. The available selectors:
- `poseidon_runtime_cpu_api_tests`: no args = all; `--mpi`; `--plaintext-scale-absorption`; `--rescale-value-normalization`.
- `poseidon_runtime_gpu_api_tests`: `int main()` takes no args; set `POSEIDON_WATERLINE_ONLY=1` for the Waterline/Prepare subset (`POSEIDON_WATERLINE_LOG_N`, `POSEIDON_WATERLINE_Q_COUNT`, `POSEIDON_WATERLINE_SCALE` resize it). 2/4-GPU cases self-skip.
- `poseidon_runtime_gpu_bootstrap_e2e [PROFILE...]`: one or more of the four profile names (below); no args = both degree-22 paths.
- `poseidon_runtime_gpu_qwen_e2e PLAN SPEC FIXTURE REPORT DECODED --bundle DIR --backend cpu|gpu|auto --trace CSV`
- `poseidon_runtime_gpu_mlp_e2e PLAN OPERATOR_SPEC BUNDLE_DIR FIXTURE MOCK_RESULT REPORT`; `poseidon_runtime_gpu_plan_e2e PLAN OPERATOR_SPEC REPORT`; `poseidon_gpu_mpi_runtime_e2e PLAN SPEC BUNDLE_DIR REPORT (--local | --rank-to-node 0x1) [--warmups W --iterations I]` (`BUNDLE_DIR=-` for none).
- `artifacts/65536/run_{cpu,1gpu,4gpu,8gpu}.sh` wrap the committed 65536 MLP/probe plans.

**Python tests are `unittest`, not pytest** (pytest is not a dependency anywhere):

```bash
python3 -m unittest discover -s app/resnet20_s2c_first -p 'test_*.py'   # must run from repo root (imports app.resnet20_s2c_first.*)
python3 compiler/plan_analysis/test_estimate_runtime_plan_memory.py
```
Some resnet20 tests only run against real GPU logs when `POSEIDON_RELU_*_LOG` / `POSEIDON_CONV_BATCH_*_LOG` env vars point at them; otherwise they skip.

**Known failures that predate the directory move (reproduced on `before-directory-restructure`):**
since commit `61c538f7c` (2026-11-26) `KeyGenerator` samples every CKKS secret with the fixed-Hamming-weight
sampler and throws `fixed secret Hamming weight requires 1 <= h <= N` when the context's weight is the default
0. That breaks `poseidon_runtime_gpu_scalar_tests`, `poseidon_runtime_gpu_prepare_oom_tests`, and every
end-to-end runner whose context comes from an OperatorSpec (`poseidon_runtime_{cpu,gpu}_mlp_e2e`, the plan and
Qwen runners), so the committed `artifacts/65536` plans cannot be run as they are. Only
`tests/runtime/poseidon_gpu_api_test.cpp` and `poseidon_gpu_bootstrap_e2e.cpp` pass a weight (192).
Evidence: `evidence/gpu-acceptance-rtx3080ti-20261213/`.

**Fixed per-runner tolerances (do not loosen):** qwen e2e `atol=0.001, rtol=0.0001` (the fixture must declare exactly these); MLP GPU `0.1 / 6e-3`; MLP CPU `1e-4 / 1e-6`; plan e2e `5e-3`; MPI plan e2e `1e-4`; bootstrap e2e `3e-3` (migration-doc regression gate maxabs ≤ `1e-3` over all 32768 slots).

## Architecture

### Layer 1 — core CPU library (`cpu/src/poseidon/`)

- `PoseidonContext` + `PoseidonFactory` (`factory/`) build everything from a `ParametersLiteral`
  (`log_n`, `q[]`, `p[]`, `log_scale`, ...). The context ctor **derives the key-switch variant from the chain
  shape**: no P → none, `|P|==|Q|` → GHS, `|P|==1` → BV, otherwise HYBRID (`key/keyswitch_{ghs,bv,hybrid}`). You never
  pick a strategy explicitly; it follows from the q/p chain.
- Evaluator hierarchy: `evaluator/evaluator_base.h` → `evaluator_{ckks,bfv,bgv}_base.h` →
  `evaluator/software/evaluator_*_software.h`. **All CPU algorithm code lives in the `*_base.cpp` files**
  (e.g. `evaluator_ckks_base.cpp`: bootstrap, dynamic rescale, `raise_modulus`, `BootstrapConfig`); the
  `software/` classes are empty concrete shells selected by the factory. `POSEIDON_USE_HARDWARE` swaps in an
  external `poseidon_hardware` package (BV only).
- Bootstrapping (`advance/`): `Bootstrapper` stages `mod_raise → coeff_to_slot → eval_mod → slot_to_coeff`;
  DFT matrices from `HomomorphicDFTMatrixLiteral`; the cosine approximation in `advance/util/cosine_approx.h`
  is computed with GMP at 1000-digit precision (why GMP is a hard dependency).
- SEAL-style memory: `MemoryPoolHandle::Global()/ThreadLocal()`, `util::Pointer<T>`, `DynArray<T>` (underlies
  `Ciphertext`/`Plaintext`/`RNSPoly`). Nearly every allocating API takes a pool handle defaulting to `MemoryManager::GetPool()`.

### Layer 2 — GPU library (`gpu/src/poseidon/gpu/`)

- **`GpuEvaluator` validates semantics, prepares destination storage/views, and dispatches to a handler; it never
  launches kernels.** Handlers: `GpuElementwiseHandler` (add/sub/mul/mul_plain/mul_scalar),
  `GpuNTTHandler`, `GpuModSwitchHandler` (rescale incl. fused `rescale_x2`, drop/raise modulus),
  `GpuKeySwitchHandler` (CKKS **HYBRID only**: relinearize/switch_key), and `gpu_double_hoist` (BSGS/hoisting
  modes `ClassicBsgs|SingleHoistBsgs|DoubleHoistBsgs|LooseCoupledBsgs|NoHoistBsgs`). Kernels are in `kernels/*.cu`.
- Data model: `GpuCiphertextData`/`GpuPlaintextData` = meta + owning `GpuFieldData` blocks + logical `GpuRNSPoly`
  (possibly sharded); kernels see `GpuRNSPolyView`. GPU residues are **`uint32_t`** (`GpuWord`) vs uint64 on CPU.
  `DeviceVector<T>` allocates through **RMM**'s current device resource — callers (tests/runtime) must install a pool.
- Evaluation keys (`GpuEvaluationKeyData`) are one owning `[Q_storage | P]` allocation per key family with
  **zero-copy Q-prefix const views** per active level (`make_const_view(active_q_count)`); `q_count` vs
  `storage_q_count` matters when reasoning about levels.
- Streams: everything is compiled with `--default-stream=per-thread`; `gpu_execution_stream()` returns a
  thread-local override or `cudaStreamPerThread` (`ScopedGpuExecutionStream` to switch). Do not assume the legacy stream.
- `GpuUploader` (`gpu_uploader.cpp`, ~3000 lines) is the CPU↔GPU bridge and also builds the EvalMod plan
  (`upload_eval_mod_high_precision`). `GpuBootstrapProfileBuilder` (`gpu_bootstrap_profile.{h,cpp}`) does all CPU
  planning and uploads an immutable, GPU-resident `GpuBootstrapProfile` — it deliberately reads **no env vars**.
- `gpu_tensor_core_gemm.cu` is self-contained (no RMM/poseidon deps), which is why its test dir builds alone.
- Kernel paths are **pervasively A/B-toggled via env vars** (`POSEIDON_NTT_ALGO`, `POSEIDON_KEYSWITCH_*`,
  `POSEIDON_EVALMOD_*`, `POSEIDON_DOUBLE_HOIST_*`, `POSEIDON_GPU_LINEAR_TRANSFORM_MODE`, ...). Convention:
  unset/empty = default; `0/OFF/off/false` = disabled; anything else = enabled; many default ON when unset.

### Layer 3 — Runtime API (`runtime/src/poseidon/runtime_api/`) and the compiler pipeline

The interface (`RuntimePlan`, `OperatorSpec`, `SequentialRuntime`/`PerDeviceWorkers`, `PlanVerifier`,
`fhegpu::*`) is defined by the **`third_party/ckks-runtime` submodule**, which pins **Dacapo** as a nested
submodule (`third_party/ckks-runtime/third_party/dacapo`). Poseidon supplies two backends:
`PoseidonCpuApi` (single process, Host values, optional explicit MPI transfers) and `PoseidonGpuApi`
(one or many GPUs per process; values are whole objects on one device; optional NCCL/MPI backend).
`ckks_runtime::core` is linked by both; `ckks_runtime::plan_json` only by the e2e runners.

Pipeline: Python DSL (Hecate `@hc.func` tracing, `dsl/models/` and `dsl/`) → CKKS MLIR (`.mlirbc`) →
`hecate-opt --dacapo --boot-placement=depth-dp [--runtime-plan-plaintext-schedule=waterline] ...` →
`*.runtime-plan.json` + `operator-spec.json` + plaintext bundle → runtime `preflight()` → run → `report.json`.
Plan versions: V1 base; V2 adds `Release`/in-place `reuse_input`; V3 static plaintext batching (legacy);
**V4 = Waterline** (adds `Prepare` ops; one rank; ≤3 ciphertext components). Operators: `AddCC AddCP SubCC
SubCP MulCC MulCP Negate Rotate Rescale ModSwitch Relinearize Boot`.

Key runtime rules:
- **Preflight is mandatory** before compute (e.g. Rescale throws if `max_rescale_levels_per_op_` is unset).
  **No automatic fallback anywhere**: unsupported capabilities are rejected in preflight; a failed GPU Prepare is
  not retried or downgraded to CPU; no OOM retry.
- `Place{kind=Host|Device, rank, index}`: `rank` is the MPI rank, `index` the logical GPU within the process,
  mapped to CUDA ids by the `PoseidonGpuApi` ctor. NCCL rank is derived, never a `Place`.
- Memory: `Release(x)` means "no later *unsubmitted* use", not "GPU finished"; the API retains in-flight data
  until completion events fire (`collect_completed`/`drain`). In-place `compute_reuse` applies only under strict
  conditions (GPU: AddCP, SubCP, Rotate).
- Lazy Rescale: one logical Rescale may drop many physical levels. **Typed Rescale** multiplies an integer
  coefficient *before* the native divisions so the target power-of-two scale is hit exactly
  (`rescale_normalization.h`); multiplying afterwards would amplify rounding error. The Rescale workspace is
  bounded by the validated plan's max level drop.
- Waterline: compiler supplies GPU/Host/pinned/raw budgets, a reserve and a waterline fraction; the runtime
  admits complete direct-dependency groups as a topological prefix, one preparation stream per GPU at lower
  priority than foreground streams, credits returned only after the last consumer's completion event.
- Communication: Device outputs are published at *submission* with a CUDA event; consumers `cudaStreamWaitEvent`
  in their own stream. One ordered issuer thread per MPI rank for cross-rank actions. Cross-rank Device↔Device
  whole-object transfers are supported; cross-rank D2H/H2H are not. `--local` skips MPI init entirely.

### S2C-first native Boot (`runtime/src/poseidon/runtime_api/s2c/`)

Four profiles (`s2c_bootstrap.h`): `s2c-first-degree59-da2-q50p25`, `s2c-first-degree30-da3-q34p9`,
`s2c-first-degree22-da3-q43-dnum4`, `s2c-first-degree22-da3-q43-dnum4-real-only`. Fixed input N=65536,
32768 slots, 2 components, Q6 @ 2^40; outputs declared by `fhegpu::BootProfile` and must be copied into
`OperatorSpec::boot_profiles` and `BootAttrs` by the application. `s2c/prepare.py` composes the sources at
configure time: vendored upstream snapshot `app/bootstrap_agent22/vendor/upstream-be4bc9f5.tar.gz` +
`vendor/local.patch` + `s2c/native.patch`, rewritten into the private `poseidon::s2c_gpu` namespace so the
ordinary `poseidon::gpu` ABI is untouched. Native Boot resource bounds are not implemented (explicit error).

### Applications and model pipelines

- `app/resnet20_s2c_first/`: single-GPU encrypted ResNet20, one continuous ciphertext chain with 18
  S2C-first bootstraps; deliberately does not link the legacy scheduler (enforced by `test_isolation.py`).
  `--unsafe-*` flags mean the Q50/P25 `dnum=2` parameters are **not security-approved**.
- `app/bootstrap_agent22/`: benchmark of the vendored upstream FHE_GPU_Agent snapshot ("agent22");
  `experiments/bootstrap_coeff22/` is the degree-22 cosine coefficient experiment that found dropped odd terms.
- `dsl/models/qwen3/`: full Qwen3-0.6B workflow (`prepare_checkpoint.py` → `trace_qwen3.py` →
  `compile_plans.py` → `export_runner_fixture.py` → `poseidon_runtime_gpu_qwen_e2e` → `validate_decoded.py`;
  `monitor_process.py` samples RSS/VRAM). Weights, bytecode and plans live in a server workspace, not in git.
  Numeric config: N=16384, 50×30-bit Q, 8×30-bit P, scale 40, waterline 40, 5 physical levels per logical level,
  `sec_level_type::none`, Host decrypt/re-encrypt refresh (a test refresh, not native FHE Boot).
- `compiler/plan_analysis/estimate_runtime_plan_memory.py` is reference-only (peak estimation moved into the compiler).
- `artifacts/65536/`: committed RuntimePlans, fixture, plaintext bundle and operator specs.

## Documentation and evidence conventions

- **Prose docs are written in Chinese** (`docs/`, `evidence/*/README.md`, `Doc/analysis/*_STATUS.md`);
  the `.zh-CN.md` suffix is not a reliable signal. Code identifiers/CLI are English; code comments are mostly
  English with a Chinese minority. Match the surrounding language.
- `Doc/` (capital) = dated analysis directories with a `README.md` reverse-chronological index, per-stage
  `*_STATUS.md`, standalone `*_precision.cpp` programs and raw `.log` evidence. `docs/` (lower) = plans,
  reviews, validations and results. `evidence/<topic>-<YYYYMMDD>/` = run evidence where **every claim in the
  README is an inline link to a concrete artifact** (logs, `*-exit-status`, `*-build.status` hash bindings, JSON
  reports). Raw profiler captures are not committed (`.gitignore`; inventory in `evidence/raw-profile-artifacts.json`).
  Files under `evidence/` are historical records: they still mention pre-restructure paths and are never
  rewritten for the move (see [evidence/README.md](evidence/README.md) for the mapping).
- **Acceptance discipline** (explicit in `evidence/waterline-20261013/188-resource-blocker.md` and the
  prefetch plan doc): never present a partial test, regression pass, or successful load as full-model acceptance;
  record blockers with exact reproducible evidence and what remains undone; never loosen tolerances, shrink
  layers/vocab, or swap in synthetic weights to claim a pass; bind measurements to source/binary hashes; do not
  mix local and 188-server error or wall-clock numbers; state what each result does *not* cover; performance or
  overlap claims need events/traces or a controlled comparison, not GPU-utilization screenshots.
- Commit style: short imperative subject, usually without a type prefix (`bench(gpu):`, `fix:`, `docs:` appear
  on focused streams); the body carries the evidence binding and explicitly lists what was *not* accepted.
- GPU host rules from the docs: `188Server` physical GPU 0 has ECC faults → single-GPU tests use
  `CUDA_VISIBLE_DEVICES=1`; multi-GPU tests use all four GPUs, never a 2-card subset; never kill other users'
  processes or bypass resource preflight.

## Key environment variables (runtime)

`POSEIDON_GPU_RUNTIME_INITIAL_POOL_MB` (RMM pool reserved at startup; default = the cap),
`POSEIDON_GPU_RUNTIME_MAXIMUM_POOL_MB` (scalar for all devices or comma list by CUDA ordinal, each ≥ 64 MiB),
`POSEIDON_RUNTIME_TRACE` (set by `--trace`; per-transfer CSV), `POSEIDON_MPI_TRACE` (CPU MPI transfer CSV),
`POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES`, `POSEIDON_RUNTIME_DEVICE_WORKERS`,
`POSEIDON_RUNTIME_ROTATION_KEY_POLICY=binary|direct`, `POSEIDON_WATERLINE_ONLY`. `CUDA_VISIBLE_DEVICES` is
recorded in reports. GPU tests set their own small pool caps.

## Gotchas

- `third_party/ckks-runtime` must be initialized (`git submodule update --init --recursive third_party/ckks-runtime`)
  before anything under `runtime/` can build.
- Local dev box (host `sthl`) has one RTX 3080 Ti (12 GB, sm_86) since 2026-12-13, no MPI, nsys or pytest.
  The system `nvcc` is CUDA 11.5 and cannot compile this repo with the installed g++ 11.4; a user-space CUDA
  12.2.2 (NVIDIA redist) plus CMake 3.28.1 works. A working environment file, toolchain arguments and the
  two pitfalls (`CUDACXX` must be exported; `CUDA::cupti` needs `-DCUDAToolkit_ROOT_DIR=<prefix>` as a cache
  entry under CMake 3.28.1) are in `evidence/gpu-acceptance-rtx3080ti-20261213/scripts/`. Check
  `nvidia-smi` before a GPU build, and do not report GPU results you did not run.
- The ResNet20 full run, the agent22 benchmark and the bootstrap e2e tests need 17–31 GiB of VRAM; they do
  not fit a 12 GB card. The maintainers asked not to run them there.
- Do not alter whitespace in `runtime/src/poseidon/runtime_api/s2c/native.patch` or
  `app/bootstrap_agent22/vendor/local.patch` (unified diffs need their context-line spaces; `.gitattributes`
  protects them). The delivered DSL packages under `dsl/models/qwen2.5/` and the two qwen evidence snapshots are
  `-text -whitespace` on purpose.
- Sources are globbed per directory (`file(GLOB *.cpp)`), so adding a file to an existing dir needs no CMake edit;
  adding a directory does. The whole CPU library is one SHARED target named `poseidon_shared`.
- `run.sh` scripts fall back to hard-coded tool paths (`/opt/conda/envs/apollo/bin/cmake`, `/usr/local/cuda/bin/nvcc`,
  `/data/gcc-arm-11.2` for aarch64); override with `CMAKE_BIN`/`CMAKE`, `NVCC`, `BUILD_DIR`, `BUILD_JOBS`.
- Compile-time knobs that look like configuration (`GpuBootstrapProfileConfig`, the four Boot profiles) must not
  start reading env vars; runtime A/B toggles are the exception, not the rule.

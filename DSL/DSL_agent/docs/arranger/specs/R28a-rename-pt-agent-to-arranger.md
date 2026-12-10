# R28a: 将 Poseidon 仓库中的 `pt_agent` 统一更名为 `arranger`

- **轮次**：`R28a`（基础设施与命名收口轮，不改算法、不改精度口径、不跑 A800）
- **前置基线**：`R27a`（`R27A_MAC_PASS` / `R27A_A800_COMPLETE_PARTIAL`，29 组现役回归全绿）
- **工作区**：
  - 主仓库：`/Users/lhohy/Projects/Poseidon`（分支 `lhy-agent-dsl`）
  - 同步桥接仓库：`/Users/lhohy/Projects/hefra-arranger-bridge`（仅同步导入与文档，零改动算法）
- **明确边界**：
  - 禁止改动 `DSL/DSL_agent/scripts/baseline/`、`third_party/`、`src/`、`vm-archive/`、`DSL/DSL_agent/docs/coordination/`、`DSL/DSL_agent/docs/generic/`。
  - 禁止改动历史归档目录（如 `/private/tmp/poseidon-r14m2a2-retest.rf1hEqik`）、既有 `registry.jsonl` 历史行、历史 spec 正文（`R1`–`R27a`）、以及 `STATUS.md` 的历史轮次记录（仅在 `STATUS.md` 顶部追加 `R28a` 汇报）。
  - 禁止提交（`git commit`）、推送（`git push`）、建 PR、下载安装、重编二进制或操作任何 Slurm 作业。

---

## 1. 目标与总体原则

将 Poseidon 仓库中当前主线包 `pt_agent` 统一更名为 `arranger`，并与独立并行仓库 `/Users/lhohy/Projects/hefra-arranger-bridge` 对齐。本轮属于纯机械重命名与路径迁移，保持全部算法、数值容差、安全口径、测试断言含义及外部环境变量向后兼容性不变。

---

## 2. 精确变更清单

### 2.1 目录与入口重命名（优先 `git mv`，妥善迁出未跟踪文件）

| 原路径 | 新路径 | 说明 |
| --- | --- | --- |
| `DSL/DSL_agent/scripts/pt_agent/` | `DSL/DSL_agent/scripts/arranger/` | 主 Python 包目录 |
| `DSL/DSL_agent/scripts/pt-agent` | `DSL/DSL_agent/scripts/arranger-cli` | CLI 入口脚本（避免与包目录 `scripts/arranger/` 同名冲突），内部改为 `from arranger.cli import main` |
| `DSL/DSL_agent/docs/pt_agent/` | `DSL/DSL_agent/docs/arranger/` | 文档与规格目录（含 `STATUS.md`、`PLAN.md`、`specs/`；历史 `specs/R1..R27a*.md` 文件名与正文保持原样） |

> **混合跟踪状态说明**：当前工作区中 `DSL/DSL_agent/scripts/pt_agent/` 与 `DSL/DSL_agent/docs/pt_agent/` 同时包含已跟踪修改文件与未跟踪文件（R14–R27a 新增文件）。执行目录迁移时，先对已跟踪目录/文件执行 `git mv`（或逐项 `git mv` 已跟踪文件、再用 `mv` 迁入全部未跟踪文件），确保所有已跟踪与未跟踪文件完整迁至目标目录且原 `pt_agent/` 目录彻底清空移除，同时严禁丢失任何未提交改动。

### 2.2 环境变量与路径双兼容（`DSL/DSL_agent/scripts/arranger/paths.py` 与 `tools/nixrun.py`）

为避免破坏已有外部脚本、A800 环境变量与历史结果目录，`paths.py` 采用“新主变量优先、旧变量自动回退”策略：

| 含义 | 新主环境变量 | 回退旧环境变量 | 默认值 |
| --- | --- | --- | --- |
| 结果根目录 | `ARRANGER_RESULTS_ROOT` | `PT_AGENT_RESULTS_ROOT` | `WORKSPACE / "arranger_results"`（若该目录不存在且 `WORKSPACE / "pt_agent_results"` 存在，则回退到后者） |
| Hecate 构建目录 | `ARRANGER_HECATE_BUILD` | `PT_HECATE_BUILD` | 保持原默认值 |
| DaCapo 源码目录 | `ARRANGER_DACAPO_ROOT` | `PT_DACAPO_ROOT` | 保持原默认值 |
| 上游 DaCapo 目录 | `ARRANGER_DACAPO_UPSTREAM` | `PT_DACAPO_UPSTREAM` | 保持原默认值 |
| Orion 目录 | `ARRANGER_ORION_ROOT` | `PT_ORION_ROOT` | 保持原默认值 |
| Orbit 目录 | `ARRANGER_ORBIT_ROOT` | `PT_ORBIT_ROOT` | 保持原默认值 |
| Intake Python | `ARRANGER_INTAKE_PYTHON` | `PT_INTAKE_PYTHON` | 保持原默认值 |
| Paper Data Python | `ARRANGER_PAPER_DATA_PYTHON` | `PT_PAPER_DATA_PYTHON` | 保持原默认值 |

- `ENV_VARS` 元组必须同时包含全部新主变量（`ARRANGER_*`）与既有变量（`POSEIDON_WORK_ROOT`、`POSEIDON_PLATFORM`、`PT_AGENT_RESULTS_ROOT`、`PT_*`），确保 `arranger/tools/nixrun.py` 转发完整。
- 保留 `pt_result(*parts)` 导出名并新增别名 `arranger_result(*parts)`，避免历史实验脚本调用报错。

### 2.3 包内导入、子进程入口与测试同步（`DSL/DSL_agent/scripts/arranger/`）

在 `DSL/DSL_agent/scripts/arranger/` 全部 `.py`、`.sh`、`.json`、`README.md` 文件中执行以下机械替换：

1. **Python 导入与模块路径**：
   - `from pt_agent` → `from arranger`
   - `import pt_agent` → `import arranger`
   - `-m pt_agent.` → `-m arranger.`
   - `'pt_agent.` / `"pt_agent.` → `'arranger.` / `"arranger.`（涵盖 `unittest.loadTestsFromName`、`patch(...)`、`sys.modules` 检查、子进程模块名、`server_jobs/*/job.json`、`plan.py` 中 `plan["source"]` 与对应 `test_r19e`/`test_r19f` 的 `plan['source']` 断言）
   - `pt_agent/tests` → `arranger/tests`
   - `pt_agent/compiler_profiles` → `arranger/compiler_profiles`
   - `DSL/DSL_agent/scripts/pt_agent` → `DSL/DSL_agent/scripts/arranger`
   - `DSL/DSL_agent/docs/pt_agent` → `DSL/DSL_agent/docs/arranger`
   - `kernels/slots.py`: `ContextVar('arranger_public_vectors', default=None)`
2. **明确保留不动（不可替换的历史引用）**：
   - `experiments/u1_legacy_equivalence.py` 中指向历史提交的 `git show 0189ce11:DSL/DSL_agent/scripts/pt_agent/...` 路径；
   - `experiments/s5_serial.py`、`experiments/s6_serial.py` 中指向外部历史归档目录的 `fresh-vgg16-hybrid-main-cold-r30-20261116/source/pt_agent/analyzer.py` 路径；
   - 历史 tag 名 `pt-agent-freeze-v1`（保持原 git tag 名称）。

### 2.4 根级配置与规则更新

1. `.gitignore`：将 `/DSL/DSL_agent/scripts/pt_agent/server_jobs/*/out/` 更新为 `/DSL/DSL_agent/scripts/arranger/server_jobs/*/out/`。
2. `AGENTS.md`：更新当前主线章节中的活动路径、包名、CLI 入口名与测试命令：
   - 标题：`## 当前主线：arranger（原 pt_agent，自 2026-10-20 起，优先于下文旧流程）`
   - 规格与状态路径：`DSL/DSL_agent/docs/arranger/specs/Rn-*.md`、`DSL/DSL_agent/docs/arranger/STATUS.md`
   - 代码与测试目录：`DSL/DSL_agent/scripts/arranger/`、`arranger/tests/`
   - 环境变量说明：列出 `ARRANGER_RESULTS_ROOT`（兼容回退 `PT_AGENT_RESULTS_ROOT`）及 `arranger/paths.py`
   - 保留 `pt-agent-freeze-v1` 标签原名及全部既有规则、容差、预算与禁止项不变。

### 2.5 同步更新平行桥接项目 `/Users/lhohy/Projects/hefra-arranger-bridge`

仅将以下文件中的 `pt_agent` 导入、文档字符串与包名引用切换为 `arranger`（不改导出格式、算子语义或任何测试断言逻辑；`README.md` 中本机虚拟环境路径 `/Users/lhohy/.venvs/pt_agent/bin/python` 保持原路径不变）：
- `src/hefra_arranger_bridge/__init__.py`（首行文档字符串 `arranger (pt_agent)` 改为 `arranger`）
- `src/hefra_arranger_bridge/backend.py`
- `src/hefra_arranger_bridge/exporter.py`
- `tests/test_p1_lowering_parity.py`
- `tests/test_p1_hefra_api_contract.py`
- `README.md`

---

## 3. 新增定向测试（`DSL/DSL_agent/scripts/arranger/tests/test_r28a_arranger_rename.py`）

新增 4 项定向测试（T1–T4），运行单进程、无网络、无本机大数据依赖：

- **T1（包导入与残留扫描）**：验证 `import arranger`、`arranger.paths`、`arranger.dsl.parser`、`arranger.lower`、`arranger.plan` 均可正常导入；扫描 `DSL/DSL_agent/scripts/arranger/` 全部非归档生产代码（排除 `experiments/`）与全部 29 组现役回归测试，断言不存在 `import pt_agent`、`from pt_agent` 或 `-m pt_agent.` 残留。
- **T2（CLI 入口检查）**：验证 `DSL/DSL_agent/scripts/arranger-cli` 存在且可执行，`python3 DSL/DSL_agent/scripts/arranger-cli --help` 返回退出码 `0`。
- **T3（环境变量双兼容优先级）**：用子进程分别测试：
  1. 仅设 `PT_AGENT_RESULTS_ROOT=/tmp/legacy_r28a` 时 `arranger.paths.RESULTS_DIR` 解析为 `/tmp/legacy_r28a`；
  2. 同时设 `ARRANGER_RESULTS_ROOT=/tmp/new_r28a` 与 `PT_AGENT_RESULTS_ROOT=/tmp/legacy_r28a` 时优先解析为 `/tmp/new_r28a`；
  3. `arranger.paths.ENV_VARS` 同时包含 `ARRANGER_RESULTS_ROOT` 与 `PT_AGENT_RESULTS_ROOT`。
- **T4（`plan["source"]` 一致性）**：在最小单层样例上检查 `plan["source"]` 为 `arranger.lower` 前缀且不含 `pt_agent`。

---

## 4. 验收命令与通过标准

### 4.1 定向测试 + 全部 29 组现役回归（Mac Python 3.12 环境）

```bash
cd /Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /Users/lhohy/.venvs/pt_agent/bin/python -m unittest -v \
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

**通过标准**：
- T1–T4 **4/4 通过**；
- 29 组现役回归（含 `test_r27a_bert_base_t128.py`）全部通过，仅允许既有 `@require` 缺少历史扫描件引起的 2 项预期跳过（`test_r19d` T4、`test_r19e` T6），**0 失败、0 报错、0 意外跳过**；
- 确认 `DSL/DSL_agent/scripts/pt_agent` 与 `DSL/DSL_agent/docs/pt_agent` 目录已移除（已 `git mv`）；
- `git diff --check` 通过。

### 4.2 桥接仓库 Tier 0 回归

```bash
cd /Users/lhohy/Projects/hefra-arranger-bridge
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="src:/Users/lhohy/Projects/Poseidon/DSL/DSL_agent/scripts" \
  /Users/lhohy/.venvs/pt_agent/bin/python -m unittest discover -s tests -p 'test_p1_*.py' -v
```

**通过标准**：**7/7 通过**，零失败、零跳过，且 `grep -rn --exclude-dir=__pycache__ --exclude='*.pyc' "pt_agent" src/ tests/` 输出为空。

---

## 5. 汇报与登记

完成后在 `DSL/DSL_agent/docs/arranger/STATUS.md` 顶部按既有模板原地追加 `R28a` 记录（判定 `R28A_MAC_PASS`），向 `$PT_RESULTS/registry.jsonl`（`/private/tmp/poseidon-r14m2a2-retest.rf1hEqik/registry.jsonl`）追加一条 `round="R28a"` 登记记录，并在对话里汇报“改动文件 + 测试输出 + 与 spec 不一致之处 + 未完成项”。本轮不读取确认集或报告集，正式安全准入保持独立汇报 `NOT_MET`。

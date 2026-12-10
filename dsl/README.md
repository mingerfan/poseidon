# dsl

DSL 文件统一放在此目录：Hecate 追踪脚本、模型源码和各模型的交付包。本目录不参与任何 C++ 构建，
产物是 Earth MLIR（`.mlir` / `.mlirbc`），交给 `compiler/` 生成运行计划。

```text
dsl/
├── models/
│   ├── qwen2.5/
│   │   ├── Qwen_Layer_DSL_Source/
│   │   ├── Qwen25_2Layer_Decode_Autoboot_DSL/
│   │   ├── Qwen25_2Token_Block_DSL/
│   │   └── Qwen25_24Layer_DSL/
│   └── qwen3/          Qwen3-0.6B 的模型代码、追踪、校准与验证脚本
└── agent/              预留 DSL 生成 agent 的文件目录
```

- [models/qwen2.5](models/qwen2.5)：交付包，包内文件保持不变。使用方法和验证范围见各包的 README。
- [models/qwen3](models/qwen3)：完整 Qwen3-0.6B 验证入口，说明见其 [README](models/qwen3/README.md)。其中的
  `compile_plans.py` 与 `profiles/` 属于编译接入，本次迁移为保持目录完整未拆出，后续迁往 `compiler/`。
- [agent](agent)：预留 DSL 生成 agent 的文件目录。

进入各交付包目录后，原有相对路径命令仍可使用。引用仓库根目录旧路径的命令，按下表替换前缀：

| 旧前缀 | 现前缀 |
|---|---|
| `llm_dsl/` | `dsl/models/qwen2.5/` |
| `DSL/DSL_benchmark/llm_dsl/` | `dsl/models/qwen2.5/` |
| `scripts/qwen3_dsl/` | `dsl/models/qwen3/` |

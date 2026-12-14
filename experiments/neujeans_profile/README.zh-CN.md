# NeuJeans CPU 整网计数

适用于本仓库的 ResNet18 和 ResNet50 Q20。每个模型在 N=32768、65536 上各执行一次单线程计时、一次 8 线程计时和一次独立的 8 线程计数。默认使用 ImageNet 第 0 张图及模型既有的 D31 拟合。运行目录、日志和工作簿均保存在本地。

## 构建和运行

在 Poseidon 根目录执行。以下示例选择 ResNet50、N=65536。对四个模型/环维度组合重复后三个采集命令。根据机器的物理核和可用内存选择亲和性与并发数。

```bash
out="$PWD/test-results/neujeans-repeat"
audit="$PWD/experiments/neujeans_profile"
normal="$PWD/Trident/build-resnet-neujeans-q20"
cmake -S Trident/resnet_neujeans_q19 -B "$normal" -DCMAKE_BUILD_TYPE=Release
cmake --build "$normal" -j8
ctest --test-dir "$normal" --output-on-failure
python3 "$audit/build.py" "$out/profile-build"
python3 "$audit/collect_case.py" 50 65536 1 12 --output "$out" --build "$normal"
python3 "$audit/collect_case.py" 50 65536 8 0-7 --output "$out" --build "$normal"
python3 "$audit/collect_case.py" 50 65536 8 16-23 --output "$out" --kind profile \
  --build "$out/profile-build/app" --core "$out/profile-build/core"
```

诊断构建从既有 `build-cpu-hoist/compile_commands.json` 和共享库的链接命令获取生产 CPU 编译选项，在独立副本中加入计数点。计时使用普通 Release 二进制。每组运行单独保存参数、CPU 亲和性、二进制和共享库哈希、逐层时间、RSS 样本、输出 logits 和验收结果。相同配置的第二次采集应使用新的输出目录。

本次还对 ResNet18 追加了两次同窗单线程计时。将两个环维度分别绑定在同插槽的两个独立物理核上，同时用 `--kind paired` 采集。当两份复测齐备时，分析程序将它们用于 ResNet18 单线程主表，并在运行验收中保留首轮分时记录。

## 分析

```bash
python3 "$audit/analyze.py" "$out"
python3 "$audit/verify.py" "$out"
```

工作簿写入需要 XlsxWriter，独立回读校验需要 openpyxl。原始计数 TSV 逐执行算子、内部阶段和 CKKS level 记录整数计数。工作簿和 CSV 使用同一份已校验数据，包含密文打包、同态操作、密钥切换、RNS/NTT 工作量、初始化、内存及数据搬运。

时间和全进程峰值 RSS 来自普通二进制。池内在借峰值、hoist 工作区容量及执行次数来自诊断构建。系数操作按运行中遇到的实际尺寸展开。逻辑流量覆盖已打点的计算核，不等同于内存控制器物理流量。完整边界见工作簿“结论与口径”。

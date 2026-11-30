# ResNet-20 单卡密态推理

`poseidon_resnet20_manual` 接收一张 CIFAR-10 图片，输出 10 个加密分类分数。输入密文、模型明文、矩阵、公开评估密钥和工作区在计时前就位。一次在线提交执行 Stem、9 个残差块、Global AvgPool 和 FC。准备阶段和解密后的明文对照分别在计时窗口两侧。[V100 实测与逐次日志](results/README.md)

## 构建与运行

从 `benchmark` 仓库根目录执行。需要 CUDA Toolkit（包括 CUPTI 开发文件）、支持 CUDA 的 C++17 编译器、CMake ≥ 3.26.4、GMP、Python 3、tar 和 patch。下面针对 V100 使用 `sm_70`。已有 PIC 版 fmt/spdlog 时，可直接将它们的安装前缀赋给 `prefix` 并从主工程的 CMake 命令开始。

```bash
git submodule update --init third_party/ckks-runtime
build=build-resnet20-manual
prefix="$PWD/$build/prefix"
cmake -S third_party/fmt -B "$build/fmt" -DFMT_TEST=OFF \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$build/fmt" --parallel 8 --target install
cmake -S third_party/spdlog -B "$build/spdlog" -DSPDLOG_BUILD_EXAMPLE=OFF -DSPDLOG_FMT_EXTERNAL_HO=ON \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$build/spdlog" --parallel 8 --target install

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_PREFIX_PATH="$prefix" -DPOSEIDON_BUILD_RESNET20_MANUAL=ON \
  -DPOSEIDON_USE_OPENMP=ON -DPOSEIDON_BUILD_DEPS=OFF -DPOSEIDON_USE_MSGSL=OFF \
  -DPOSEIDON_USE_ZLIB=OFF -DPOSEIDON_USE_ZSTD=OFF \
  -DPOSEIDON_BUILD_EXAMPLES=OFF -DPOSEIDON_BUILD_BENCH=OFF
cmake --build "$build" --target poseidon_resnet20_manual --parallel 8

bench/manual/resnet20/run.sh --metadata-only 0
set -o pipefail
CUDA_VISIBLE_DEVICES=0 bench/manual/resnet20/run.sh 0 | tee image0.log
python3 bench/manual/resnet20/verify_run.py image0.log
```

`0` 是仓库测试文件中的图片序号。默认做准备热身，再预热 2 次 CUDA Graph，正式计时 11 次。每次重启进程都会重新生成密钥并加密输入，同一进程的重复计时复用同一份密文。快速验证第二张图可用 `CUDA_VISIBLE_DEVICES=0 POSEIDON_S2C_ITERATIONS=1 bench/manual/resnet20/run.sh 1`。自定义构建目录时，将 `BUILD_DIR` 设为该目录。32 GiB V100 的默认驻留池为 30 GiB，启动时另需 1 GiB 余量。

## 计算与模数

Q 后的数字表示活动 Q 素数枚数。输入和自举边界的 scale 均为 `2^40`。

| 组件 | 执行路径 |
| --- | --- |
| Stem | 在 Q25 加密输入，Conv+BN 得 Q24，三段多项式 ReLU 和末尾乘法得 Q8 |
| 9 个残差块 | 每块 Conv1+BN 从 Q8 到 Q6，单实部自举回到 Q24，ReLU 到 Q8。Conv2+BN 再到 Q6，与 shortcut 相加，自举回到 Q24，再经 ReLU 到 Q8 |
| 自举 × 18 | S2C 到 Q2，模升到 Q43，C2S 到 Q39，完整 22 阶 EvalMod 及 3 次倍角后输出 Q24 |
| Head | 最后一个块的 Q8 输出经池化、FC 得到 Q3、scale 约 `2^40` 的 10 个 logits |

输入公钥生成在 Q43/P11（dnum=4）。自举的分解数按活动层选择，Q2–28 用 1，Q29–37 用 2，Q38–42 用 3，Q43 用 4。应用侧实际生成的旋转和重线性化键最高为 Q24，均用 dnum=1。P 表有 22 枚素数，较宽的局部 P 从当前 Q 前缀之外补足。运行中根据每把公开密钥实际存储的 Q 和 P 核对 `log₂(QP) < 1782`。该预算检查与完整的 128-bit 攻击成本评估是两个指标。主秘密和临时秘密分别采用固定重量 32768 和 32，采样后核验实际非零性、三元系数、重量和各 RNS 分量的一致性。

## 源码与计时口径

- [应用调度](src/bootstrap_network_precision.cpp)准备卷积、ReLU、shortcut、18 个自举调用点和分类头，提交整张 CUDA Graph 后等待输出密文就绪。`wall_ms` 包括主机提交与最终同步，`cuda_event_ms` 是同一在线窗口的设备事件间隔。
- [数据与权重](../../resnet20_s2c_first/support/data/README.md)和[独立 CHW 明文参考](../../resnet20_s2c_first/plain_resnet20_reference.cpp)直接复用本分支的文件。明文参考逐层计算卷积、BN、同一三段多项式 ReLU 和分类头。精度按每张图 10 个实数 logits 计算，程序要求最大绝对误差 ≤ 0.1 且密态预测与明文一致，另报告真实标签。
- 原生后端采用 `gpu-api@6157b3f` 发布的第 4 条自举配置 `s2c-first-degree22-da3-q43-dnum4-real-only`。本目录的 [vendor](vendor) 固定同一份 Agent 源码归档、两份补丁和参数头。CMake 通过 [prepare_backend.py](prepare_backend.py) 在构建树展开私有 GPU 库，应用直接对驻留密文调用该实现。数据路径与内核构建均在本仓库内解析。[已发布的自举配置](https://github.com/mingerfan/poseidon/blob/6157b3f6b91d6618ebefbbb06c707bd3d08c1fc6/docs/gpu-bootstrap-migration.md)

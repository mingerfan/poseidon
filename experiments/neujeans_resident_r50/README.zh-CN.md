# ResNet50 NeuJeans Q20 全量预加载与密钥访存

本实验使用 188 上 Poseidon 项目的实际工作树。主仓库为 3fb4f17f，Trident 为 5ac8798，含已有的本地修改。构建脚本仅修改结果目录里的源码副本，链接现有 third_party 依赖和模型数据。代码目录为 `experiments/neujeans_resident_r50`，实测结果保存在 `test-results/r50-neujeans-resident-20261214/strict`。

## 运行范围

- 全网使用 `Trident/resnet_neujeans_q19` 下的两个 ResNet50 Q20 目标，三层 C2S，固定 D31。N=32768 使用 BV、P1、20 个完整分解块。N=65536 使用 HYBRID、P5、4 个完整分解块。LOW 两种配置均为 23 块。
- 用 ImageNet 样本 0，8 个网络工作线程，OMP_NUM_THREADS=1。每个进程只处理一张图。首层四路网格在加密后就绪，在线从 stem 的前缀变换开始，到分类头输出密文结束。49 个自举位置，共 766 或 383 个密文包。时间戳用于定位调用顺序，未据此评估吞吐。
- CPU 构建复用现有 build-cpu-hoist 的 Release 编译参数、compile_commands.json 和链接规则。需要与当前源码匹配的构建目录、GCC/CMake、Linux 的 strace 和 procfs。请保留 Trident/resnet50 数据、resnet50_868/functional_profiles/selected、resnet20/functional_params 和同参数的历史结果 test-results/neujeans-data-full-20261210/profile-r50-n{32768,65536}-t8。
- 首次运行前先核对可用内存，默认启动保护为 380 GiB，可用进程级 NJR_MIN_FREE_GIB 调整。该数值只用于共享服务器的启动检查。实际所需内存请看独立内存版测得的准备与在线两段高水位。

### BV 预热的处理

BV 的旋转路径拒绝透明密文。初次使用全零系数的占位包时，在第一个站点的离线预热处终止，未进入正式推理。该次日志留在 preflight/initial_bv，所有结果均来自成功的完整进程。构建时从一份公共 network.cpp 派生 network_bv.cpp，仅将 BV 的预热输入改为公钥加密的零。每个激活位置新建一份，合计 49 次 L0 公钥加密，按预热区间单列。HYBRID 仍用全零占位包。两版均保留原库的检查和正式推理路径。

## 从项目根目录复现

以下命令新建结果目录并依次运行，CPU 编号可按机器实际情况调整。首次在其他检出副本中复现时，将压缩包内的 experiments/neujeans_resident_r50 放到项目根目录对应位置。

```bash
cd /home/guoshuai/project/poseidon
set -eu
export PYTHONDONTWRITEBYTECODE=1
export NJR_BUILD_JOBS=5
d=experiments/neujeans_resident_r50
r=$(mktemp -d "$PWD/test-results/r50-resident-replay-XXXXXXXX")
python3 "$d/sources.py" "$r" --before
python3 "$d/build.py" "$r/build"
python3 "$d/lean.py" "$r"
ctest --test-dir "$r/build/app" -R resnet50_neujeans_q20 --output-on-failure
ctest --test-dir "$r/lean/build/app" -R resnet50_neujeans_q20 --output-on-failure
python3 "$d/fixture.py" "$r/build"
python3 "$d/run.py" "$r" 20 32768 12-19
python3 "$d/run.py" "$r" 20 65536 0-7
python3 "$r/lean/scripts/run.py" "$r/lean" 20 32768 12-19
python3 "$r/lean/scripts/run.py" "$r/lean" 20 65536 0-7
python3 "$d/analyze.py" "$r"
python3 "$d/verify_records.py" "$r/records.zip"
```

复现时不要使用 Python 的 -O 选项。每次重新生成密钥和加密都有随机性，多线程登记顺序、内存和误差会变化。按网络阶段、子阶段、层级、密钥 ID 和路径对齐后核对用次与字节数。各次的线程绑定、二进制和库摘要见各目录的 result.json 及导出的运行核验.json。

## 实现与核验

1. model.py 预生成共享空间矩阵、分类头、65 个位置的专用矩阵与偏置。首个瓶颈块先平均池化，后续三组首块在 3×3 中间卷积和投影捷径降采样。每个激活站点以一个合成 L0 包预热，按精确参数、类型、scale 与数值冻结 D31 常量。明文参考、输入加密和日志输出移到区间外。在线编码或缺少预载对象时立即报错。
2. core.py 在 BV、HYBRID、共享分解和低模 gadget 路径的乘加循环登记真实的分解块及 Q、P 向量数。audit.cpp 依据内存对象定位逻辑键，核对各维度与完整键大小，在线只缓存记录。BV 在切回主密钥时先把 BACK 深复制到 RelinKeys 适配器，记录独立复制事件，主调用仍归属原始 BACK。HYBRID 直接访问原矩阵。fixture.py 用原项目小图测试核对两套路径。
3. run.py 使用父进程采样子进程 /proc，先读预加载峰值，在线入口重置 VmHWM，退出时读高水位。进程级 MALLOC_ARENA_MAX=384 避免分配器读取系统 CPU 列表，未修改系统配置。strace 跟踪所有线程，NJR_BEGIN 到 NJR_END 之间允许阶段标记和匿名内存映射。若跟踪到文件访问则核验失败。父子进程管道只在标记外握手。lean.py 另编译不登记密钥及明文记录的版本，关闭 strace，独立复测内存、进程 I/O、交换和 1,000 个分类输出。
4. check.py 对照同参数的原版 counters.tsv 和明文输出，按各站点总 ct_copy 减去输入密文复制量，独立检查返程密钥的额外副本。predict.py 只用预加载清单、打包几何、矩阵对角线、BSGS 调度和 D31 计算计划推算分组调用，再逐组与底层追踪结果比对。sources.py 核对输入和构建源码指纹。
5. analyze.py 生成 records 及 records.zip。可用 --partial 预核对已完成的跟踪结果，完整发布仍须两组追踪和两组独立内存实测都通过。只包含标识和尺寸，不输出密钥材料和明文系数。每个表的计数含义、内存与访问量边界详见说明.md。

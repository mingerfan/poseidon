# ResNet50 NeuJeans Q20 全量预加载与密钥访存

本实验在 188 服务器上运行，代码目录为 `experiments/neujeans_resident_r50`。ResNet50 Q20 的 N = 32768 入口使用 HYBRID / P2。构建脚本在单独的目录中制作跟踪和内存测量副本，模型参数、图像、拟合数据与原项目共享。改动前的 BV / P1 记录保留在 `test-results/r50-neujeans-resident-20261214/strict`，不用于 P2 基线对照。

## 运行范围

- 全网使用 `Trident/resnet_neujeans_q19` 下的两个 ResNet50 Q20 目标，三层 C2S，固定 D31。N=32768 使用 HYBRID、P2（2×46 位）、10 个完整分解块。Q20 的 789 位保持不变，Q 和 P 合计 881 位，保留项目的 tc128 检查。N=65536 使用 HYBRID、P5（5×51 位）、4 个完整分解块。LOW 两种配置均为 23 块。
- 用 ImageNet 样本 0，8 个网络工作线程，OMP_NUM_THREADS=1。每个进程只处理一张图。首层四路网格在加密后就绪，在线从 stem 的前缀变换开始，到分类头输出密文结束。49 个自举位置，共 766 或 383 个密文包。时间戳用于定位调用顺序，未据此评估吞吐。
- CPU 构建复用现有 build-cpu-hoist 的 Release 编译参数、compile_commands.json 和链接规则。需要与当前源码匹配的构建目录、GCC/CMake、Linux 的 strace 和 procfs。请保留 Trident/resnet50 数据、resnet50_868/functional_profiles/selected、resnet20/functional_params。原始按需生成矩阵的同参数计数结果存入输出目录的 reference-full 子目录。请使用 make_audit.py 增加 ct_copy、raw_weights、folded_weights 和 input_pixels 四项，用于检查返程复制、原始及折叠权重与输入。仅对 N=65536，如无本地基线，允许使用 12 月 10 日的相同 P5 记录。
- 首次运行前先核对可用内存，默认启动保护为 380 GiB，可用进程级 NJR_MIN_FREE_GIB 调整。该数值只用于共享服务器的启动检查。实际所需内存请看独立内存版测得的准备与在线两段高水位。

### 密钥切换和预热

两组均在预热的每个站点使用一个 L0 零系数占位包。HYBRID 直接引用切回主密钥的 BACK 矩阵。验证程序检查预热和推理中的额外密钥副本次数都为零，也检查预热无公钥加密操作。输入阶段和最终解密仍单独计数。

## 从项目根目录复现

以下命令新建结果目录并依次运行，CPU 编号可按机器实际情况调整。首次在其他检出副本中复现时，请将压缩包中“复现代码”下的两个 experiments 子目录放在项目的对应位置。如果没有 12 月 10 日脚本，下面的 cp 命令用归档内的 make_audit.py 作为源文件。

```bash
cd /home/guoshuai/project/poseidon
set -eu
export PYTHONDONTWRITEBYTECODE=1
export NJR_BUILD_JOBS=5
d=experiments/neujeans_resident_r50
r=$(mktemp -d "$PWD/test-results/r50-resident-replay-XXXXXXXX")
python3 "$d/sources.py" "$r" --before
# 用当前的非预载图建立独立基线，在同一输出目录中逐一比对实际 Q、P 素数。
h=experiments/neujeans_profile
# 使用与项目同层级的独立构建工作目录。新归档在“复现代码”中也附带 make_audit.py。
a=$(mktemp -d "$PWD/test-results/r50-reference-XXXXXXXX")
cp test-results/neujeans-data-full-20261210/make_audit.py "$a/make_audit.py"
python3 "$a/make_audit.py"
ctest --test-dir "$a/build/app" -R resnet50_neujeans_q20 --output-on-failure
for n in 32768 65536; do
    python3 "$h/collect_case.py" 50 "$n" 8 0-7 --kind profile --output "$r/reference-full" \
        --build "$a/build/app" --core "$a/build/core"
done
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
2. core.py 在常规切换、共享分解和低模 gadget 路径的乘加循环登记真实的分解块及 Q、P 向量数。audit.cpp 依据内存对象定位逻辑键，核对各维度与完整键大小，在线只缓存记录。两组 HYBRID 都要求直接访问 BACK 矩阵。fixture.py 用原项目小图测试核对 P2 和 P5 两组 HYBRID 参数。
3. run.py 使用父进程采样子进程 /proc，先读预加载峰值，在线入口重置 VmHWM，退出时读高水位。进程级 MALLOC_ARENA_MAX=384 避免分配器读取系统 CPU 列表，未修改系统配置。strace 跟踪所有线程，NJR_BEGIN 到 NJR_END 之间允许阶段标记和匿名内存映射。若跟踪到文件访问则核验失败。父子进程管道只在标记外握手。lean.py 另编译不登记密钥及明文记录的版本，关闭 strace，独立复测内存、进程 I/O、交换和 1,000 个分类输出。
4. check.py 对照同参数的原版 counters.tsv 和明文输出，按各站点总 ct_copy 减去输入密文复制量，独立检查返程密钥的额外副本。predict.py 只用预加载清单、打包几何、矩阵对角线、BSGS 调度和 D31 计算计划推算分组调用，再逐组与底层追踪结果比对。sources.py 核对输入和构建源码指纹。
5. analyze.py 生成 records 及 records.zip。可用 --partial 预核对已完成的跟踪结果，完整发布仍须两组追踪和两组独立内存实测都通过。只包含标识和尺寸，不输出密钥材料和明文系数。每个表的计数含义、内存与访问量边界详见说明.md。

# ResNet18 全网 NeuJeans Q20 预加载与用键实验

本目录在 188 的 Poseidon 工程上工作。构建脚本复制实际工作树再插桩，保持原有 Poseidon、Trident 源文件与已有可执行文件不变。复制实验目录本身不能替代工程、权重与历史轨迹。

## 本次实验

- 主工程为 3fb4f17f，Trident 为 5ac8798d 加工作区已有修改，选用 `Trident/resnet_neujeans_q19` 中全网三层 C2S 的 Q20 ResNet18。该目录也提供 Q19 目标。本报告没有将 Q19 或早期仅改动末尾算子的试验计入 Q20。
- 生成键采用实际 CKKS 运行时，使用单张 ImageNet 样本 0、D31 固定拟合、17 处函数自举。N=32768 为 Q20/P2，N=65536 为 Q20/P5。网络工作线程预算为 8，OpenMP 设为 1。同机有其他任务，这里的时间戳用于定位调用，不能作为吞吐基准。
- 环境为 x86_64 Linux 6.8、双路 Xeon E5-2650 v4、48 逻辑处理器。Python 3.10.12、CMake 3.22.1、GCC 11.4、strace 5.16。使用原工程的 `build-cpu-hoist` Release 库构建规则、编译数据库和 third_party 依赖。
- 完整结果根目录为 `test-results/r18-neujeans-resident-20261214`。其中 `strict` 保存正式跟踪与正式内存实测，主目录保存分配器默认设置下的初测。正式数据在 `strict/records`，包括输入清单、逐键、逐指令和多重验证，便携版为 `strict/records.zip`。
- 默认分配器初测在执行中查询内核的 CPU 列表，sysfs 是内核生成的虚拟文件。两组均无实际读写盘。固定进程级 `MALLOC_ARENA_MAX=384` 后重新跟踪，要求系统调用标记之间也无文件读写。设置仅应用于该测试进程，没有修改服务器全局设置。

## 从工程根目录复现

执行前按可用资源选择本机 CPU 编号。下列命令在新目录依次跑完全部测试，避免相互争用。首次运行需要足够的进程内存与外部观察器访问该子进程 /proc 信息的权限。run.py 的 MemAvailable 240 GiB 检查是共享服务器上的启动保护，实际需求见独立峰值测量。

```bash
cd /home/guoshuai/project/poseidon
set -eu
export PYTHONDONTWRITEBYTECODE=1
d=experiments/neujeans_resident_r18
r=$(mktemp -d "$PWD/test-results/r18-resident-replay-XXXXXXXX")
python3 "$d/build.py" "$r/build"
python3 "$d/lean.py" "$r"
ctest --test-dir "$r/build/app" -R 'resnet18_neujeans_q(19|20)_' --output-on-failure
ctest --test-dir "$r/lean/build/app" -R 'resnet18_neujeans_q20_' --output-on-failure
export MALLOC_ARENA_MAX=384
python3 "$d/run.py" "$r" 20 32768 0-7
python3 "$d/run.py" "$r" 20 65536 12-19
python3 "$r/lean/scripts/run.py" "$r/lean" 20 32768 0-7
python3 "$r/lean/scripts/run.py" "$r/lean" 20 65536 8-11,20-23
python3 "$d/analyze.py" "$r"
python3 "$d/verify_records.py" "$r/records.zip"
```

正式跟踪的 N=32768 此次绑定 24-31，N=65536 绑定 12-19。两组内存版分别绑定 0-7 和 8-11,20-23。完整机器记录在各组的运行核验 JSON。重新生成密钥和加密存在随机性。逐条指令的多线程完成顺序、RSS 与误差会波动，检查按键、层级、路径、网络阶段聚合后的次数与字节数。

## 数据依赖

- 原始模型、拟合系数及 ImageNet 输入由原程序的数据路径加载。保留主仓库的 `build-cpu-hoist/compile_commands.json`、链接命令和 CPU 依赖。使用工作树现有的 BN 折叠和矩阵生成规则。
- 历史核对依赖 `test-results/neujeans-data-full-20261210/profile-r18-n{N}-t8/counters.tsv`。各组记录里保存历史文件哈希及逐项比较值。
- 不要在 Python 优化模式下运行。断言用于校验已就绪明文、密钥条目、读向量、文件调用、包数、分类输出和各项汇总。清单构建和导出仅在在线边界之外，所有 CSV 以 UTF-8 BOM 保存。

## 文件职责

| 文件 | 用途 |
| --- | --- |
| build.py、model.py、core.py | 构建独立副本。将融合卷积、偏置与 D31 常量提前生成。为实际普通和共享分解乘加循环及 LOW 切换记录读取次数。 |
| audit.hpp、audit.cpp | 明文系数区唯一登记、键的公开索引与完整形状、网络阶段、子阶段、包索引和在线保护。 |
| memory.hpp、memory.cpp、lean.py | 创建关闭事件记录和 strace 的独立内存版，继续使用同一预加载实现与编码保护。 |
| run.py | 配置线程，启动新进程，边界管道握手，重置峰值，采样 RSS，保存 I/O 和执行文件摘要。 |
| check.py | 检查两侧清单、每个分解块和向量数。验算整把与单次大小，核对系统调用、主缺页、交换和分类输出。 |
| predict.py | 从已加载矩阵对角线、打包几何、BSGS 与激活树独立推算用键及非多项式明文引用。 |
| analyze.py | 生成中文 CSV、核验摘要与压缩包。检测到同目录初测时比较两轮的逐键、逐层、逐路径与各类矩阵汇总。 |
| report.py | 从两组已核验数据产生带明细链接的技术报告。 |
| verify_records.py | 仅用标准库检查 SHA-256，并从导出表独立复算每一条指令和系数体积。 |
| 说明.md | 在线边界、单位、低模键的子键口径、其余阶段及各张表的说明。 |

## 验收条件

1. 入口前就绪所有算子。任何在线 CKKS 编码、新建权重矩阵、未登记明文或缓存缺失都中止运行。模型层对角明文和常量按系数地址去重，使用计数在实际明文乘加路径采集。
2. 跟踪任务使用 strace -f 观察所有线程。NJR_BEGIN 到 NJR_END 之间除匿名内存映射、阶段标记和信号外不能出现跟踪范围中的系统调用。另检查进程 I/O 的变化只有标记外管道握手，且磁盘字节、主缺页和抽样交换均为零。正式内存版独立检查进程 I/O 和交换。
3. 起止处读取的进程 VmRSS、在线入口重置后的 VmHWM 与每 0.2 秒的外部采样分列。进程峰值不会与矩阵、密钥相加。原始权重、折叠后的内核和密文输入按形状另列。
4. 用键同态指令和读取量按实际参与的 Q、P 系数向量计数。非推理阶段另列，包含显式复制和部分构造消息时的私钥读取。没有采集密钥值或明文系数。缓存命中也计入逻辑读取，未测量内存控制器物理流量。
5. 所有 1,000 项输出为有限值，Top-1 与对应明文参考相同，最大绝对误差小于 0.01。按网络阶段、子阶段、CKKS 层级、密钥和路径的独立推算必须与实际吻合。

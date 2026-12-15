"""Format the audited measurements as a filterable, self-contained Chinese workbook."""
from pathlib import Path
import os
import xlsxwriter
from metrics import GiB,TiB

def workbook(folder,tables,summary):
    target=folder/'NeuJeans-Q20-四方案统计.xlsx'
    tmp=target.with_suffix('.tmp.xlsx')
    wb=xlsxwriter.Workbook(tmp,{'strings_to_urls':False,'constant_memory':True})
    wb.set_properties({'title':'ResNet18 / ResNet50 NeuJeans Q20 全网统计','comments':'ImageNet 第 0 张图，CPU CKKS'})
    hdr=wb.add_format({'bold':True,'bg_color':'#214D5C','font_color':'white','text_wrap':True,'valign':'vcenter'})
    title=wb.add_format({'bold':True,'font_size':15,'font_color':'#154754'})
    label=wb.add_format({'bold':True,'font_color':'#254D50','text_wrap':True,'valign':'top'})
    body=wb.add_format({'text_wrap':True,'valign':'top'})
    frac=wb.add_format({'num_format':'0.0000'})
    err=wb.add_format({'num_format':'0.00000000'})
    ratio=wb.add_format({'num_format':'0.000"×"','font_color':'#155A59'})
    integer=wb.add_format({'num_format':'#,##0'})
    money=wb.add_format({'num_format':'#,##0.00'})
    front=wb.add_worksheet('结论与口径')
    front.set_column(0,0,26);front.set_column(1,1,106)
    front.write(0,0,'NeuJeans Q20 · 三层 C2S · 全网实测',title)
    notes=[]
    paired=len(tables['运行验收'][1])==14
    for m in [18,50]:
        a,b=(summary[m,n] for n in (32768,65536))
        notes.append((f'ResNet{m} 单图运行',f'32768 和 65536 的 8 线程密文推理分别为 {a["infer_s"]:.2f}、{b["infer_s"]:.2f} 秒（65536/32768 = {b["infer_s"]/a["infer_s"]:.3f}）。单线程分别为 {a["one_s"]:.2f}、{b["one_s"]:.2f} 秒。两者 8 线程进程峰值 RSS 为 {a["rss_peak"]/GiB:.2f}、{b["rss_peak"]/GiB:.2f} GiB。'))
        notes.append((f'ResNet{m} 差距来源',f'自举 {int(a["bootstrap"])} / {int(b["bootstrap"])} 次，8线程自举总计 {a["bootstrap_s"]:.2f} / {b["bootstrap_s"]:.2f} 秒，其余密文路径 {a["other_s"]:.2f} / {b["other_s"]:.2f} 秒。下文每一对数值均按 32768、65536 排列。'))
        notes.append((f'ResNet{m} 计算与搬运',f'NTT/INTT 蝶形共 {a["butterfly"]:.4g} / {b["butterfly"]:.4g} 个。已覆盖计算核的逻辑读写为 {a["traffic"]/TiB:,.2f} / {b["traffic"]/TiB:,.2f} TiB，其中评估密钥有效部分的单独读取模型为 {a["key_read_B"]/TiB:,.2f} / {b["key_read_B"]/TiB:,.2f} TiB。'))
        path_rows=tables['自举与其余算子'][1]
        traffic={r[1]:r[5:7] for r in path_rows if r[0]==f'ResNet{m}' and r[3]=='已覆盖计算核的逻辑读写和'}
        boot=traffic['全部自举站点'];other=traffic['其余密文算子']
        notes.append((f'ResNet{m} 数据搬运分布',f'自举路径逻辑读写为 {boot[0]:.2f} / {boot[1]:.2f} TiB，其余密文算子为 {other[0]:.2f} / {other[1]:.2f} TiB。“自举与其余算子”提供同一边界下的运行时间、有效密钥读取、编码矩阵和算术计数。'))
        gaps=[r for r in tables['差距归因'][1] if r[:3]==[f'ResNet{m}','网络阶段','8线程密文推理']]
        notes.append((f'ResNet{m} 时间差集中位置','按 8 线程时间差绝对值排序，前三个阶段为'+'、'.join(f'{r[5]}（{r[9]:+.2f} 秒）' for r in gaps[:3])+'。正值表示 65536 在该阶段耗时更长。逐执行算子的排名和对全网净差的贡献率见“差距归因”。'))
    # Derive the N=32768 profile from the measured run, including archived P1 reports.
    r50_small={1:'BV/P1（1×51 位）',2:'HYBRID/P2（2×46 位）'}[summary[50,32768]['p']]
    notes+= [
        ('完整性',f'每个模型、环维度各完成 1 线程和 8 线程计时及独立 8 线程计数。共 {len(tables["运行验收"][1])} 次真实推理。每个模型的所有运行共用同一份 1000 维明文 logits。逐一核对有限值、最大绝对误差 ≤ 0.01、Top1、站点数、自举密文数、输出 L1、逐算子时间和。'),
        ('参数',f'ResNet18 在 32768/P2 与 65536/P5 均用 49 位 P 素数。ResNet50 在 32768 使用 {r50_small}，在 65536 使用 HYBRID/P5（5×51 位）。两网络的 Q20 均在原 Q19 链顶加 44 位，自举为 L0→L19→L16→L11→L8→L3。'),
        ('32768 的 P 预算','本库 tc128 表在 N=32768 的 QP 上限为 881 位。ResNet18 Q20 的 Q 占 770 位，P 用两个 49 位素数。ResNet50 Q20 的 Q 占 789 位，最多余 92 位，可容纳两个 46 位 P 素数。表止于 N=32768，N=65536 使用显式 Q/P 与 sec_level_type::none。'),
        ('两层历史对照','历史 Q19 对照来自 12 月 2 日同一图、同一主机的记录。线程亲和性和同时运行的作业与本次有差异。Q20 同时改变 Q 链和 C2S 分层，表中的差值包含这些配置与运行条件的共同影响。ResNet50/65536 为新增方案，仓库内无相应 Q19 基线。'),
        ('时间与线程','同机 Intel Xeon E5-2650 v4，ImageNet 图 0。正常 Release 程序计时。8线程任务依次绑定 CPU 0–7，ResNet50 单线程同时绑定 12、13，独立计数进程用 16–23。独立物理核仍共享内存带宽、缓存和功耗。'+('ResNet18 主表单线程用追加的同时对照，绑定空闲插槽上的核 0、1。早先在核 14 分时测得的两次单线程受不同后台负载影响，在“运行验收”保留为“1T 首轮分时”。' if paired else 'ResNet18 首轮在核 14 分时测量。')),
        ('范围','密文推理由 stem、各残差块、分类头计时求和，包含按需构造和编码的融合权重矩阵。输入编码/加密、共用矩阵、密钥生成独立列示。进程总耗时还包含明文参考、解密和析构。初始化及输入表列出 context、公共矩阵、Galois/重线性化密钥及输入；q0 gadget 和返回键在构造公共自举对象时生成，其字节另列。'),
        ('算子归属','逐层明细按代码真实计时边界归属。主路和捷径共享的 prefix 只执行一次。融合算子保留融合后的执行边界。自举站点的内部小计是父行的展开；全网和阶段总表仅累计父行。相同操作不同抽象层的计数无法相加。'),
        ('打包和密文','每条标准 CKKS 密文有 N/2 个槽。空间布局每通道物理页为 nextPowerOfTwo(h+1)²，打包表同时给出逻辑位点和实际密文操作数。变换后频域值可能扩散到填充槽，逻辑位点等价数用于描述所承载的特征。接口有效系数载荷为 components×N×(level+1)×8，网络接口均为两个分量。残差加的输入含两份。'),
        ('同态计数','记录实际执行的运算数。每个非零批旋转按输出密文计，另计 hoist 源分解。明文乘累加无论累加器是否为空都计一次明文乘；只有已有累加器时计一次融合加。乘累加 API 为其中的一个观察角度。密文异数乘与平方互斥，重线性化单列。'),
        ('密钥切换','常规切换和共享分解路径分别计次，q0 gadget 单列。逐 CKKS 层级统计活跃的 q、p 和 digit。HYBRID 分解块数随 q 缩短，N=32768 的 P2 顶层有 10 块，N=65536 的 P5 有 4 块。历史 BV/P1 顶层有 20 块。'),
        ('底层算术','采集单素数 NTT/INTT（完整 NTT 调用的 lazy 内核计一次）、置换、RNS 扩降基、逐系数数学核、宽乘累加及其运行维度。radix-2 NTT 每次折为 (N/2)log₂N 蝶形。每蝶形取一乘两加减的算法当量。宽乘积以每项一次计，模约减或分支不会等价为固定 CPU 指令数。多字 CRT 另列 limb 项，浮点 FFT、权重频谱累加也单列。'),
        ('逻辑流量','按被跟踪数组核的活跃长度估算读写，含 NTT 每级一次就地读写、置换、乘加、RNS 主要遍历、可识别的大块复制/清零、融合权重和编码 FFT。此数是算法级流量。缓存行回写、预取、页错误、CPU 指令、旋转索引/根表读取、未打点 STL 复制、FFT 辅助步骤等均会使物理流量不同。perf 的内存控制器事件在此机器的权限下不可用。键读取与明文操作数载荷供解释，可能与计算核读取重叠。'),
        ('存储与临时缓冲','8线程/1线程全进程峰值 RSS 由操作系统记录。逐层 RSS 为独立计数进程的首尾和 1 秒采样最大值，短时峰可能落在两个样本之间。内存池在借字节在每次 get/return 处计；pool_extra 为阶段访问的峰值高于该阶段入口的部分。该值含新增输出、明文与临时分配。另列单个 hoist 工作区实际 vector 容量、单源 digit 载荷。不可将不同时间的峰值或者键载荷与 RSS 再相加。'),
        ('编码/搬运口径','编码矩阵按实际存在的非零对角线条目与所在 level 汇总，准备阶段与按需编码分别计。每次密文明文乘的操作数载荷按一次读取逻辑明文计。工作区容量、矩阵产量、密钥存量、累计借用、接口载荷和读写量是不同量纲的观察值。'),
        ('使用表格','全网总表两组 65536/32768 均为同指标之比。差距归因按指标和粒度分别排名，正、负贡献可以抵消。每密文自举表将各段全网计数除以该方案实际自举密文数。分母为 0 时比值留空。GiB、TiB 为 2³⁰、2⁴⁰ 字节。原始 TSV 保留逐层级和子阶段整数；未绑定表示外围未携带密文 level。计时进程逐层 RSS 缺采样时留空。运行清单给出日志与二进制哈希。')
    ]
    front.write_row(2,0,['项目','结果与统计口径'],hdr)
    for i,(k,v) in enumerate(notes,3):
        front.write(i,0,k,label);front.write(i,1,v,body);front.set_row(i, max(36,16*(1+len(v)//58)))
    front.freeze_panes(3,1)
    for name,(heads,rows) in tables.items():
        ws=wb.add_worksheet(name)
        ws.write_row(0,0,heads,hdr);ws.set_row(0,32)
        ws.freeze_panes(1,1 if name in ('全网总表','运行验收') else 2)
        ws.autofilter(0,0,len(rows),len(heads)-1)
        for j,h in enumerate(heads):
            width=16
            if h in ('执行算子','日志','历史记录'):width=52
            elif h in ('指标','原始字段'):width=34
            elif h in ('说明','自举内部段'):width=30
            elif h in ('阶段','准备阶段'):width=23
            elif h in ('模型','类别','单位','方向','表示','运行'):width=15
            ws.set_column(j,j,width)
        ui=heads.index('单位') if '单位' in heads else None
        for i,row in enumerate(rows,1):
            unit=row[ui] if ui is not None else ''
            for j,v in enumerate(row):
                if v is None:continue
                if isinstance(v,str):ws.write_string(i,j,v);continue
                if '65536/32768' in heads[j] or unit=='倍':fmt=ratio
                elif heads[j]=='占全网净差 %':fmt=money
                elif unit in ('次','个','bit','条','槽') or heads[j] in ('N','Top1','自举站点','自举密文','level','通道数','有效边长','填充边长','实际 CKKS level','绝对差排名'):fmt=integer
                elif '误差' in heads[j] or '误差' in unit:fmt=err
                elif unit in ('TiB','GiB','MiB','TiB/密文'):fmt=frac
                else:fmt=money
                ws.write_number(i,j,v,fmt)
    wb.close();os.replace(tmp,target)

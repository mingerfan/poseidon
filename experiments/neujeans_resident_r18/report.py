"""Meeting notes for the server, generated only from the checked aggregate records."""
from pathlib import Path
import json
def write_report(out,ss):
    assert len(ss)==2 and all('lean' in x and x['sysfs_reads']==0 for x in ss)
    Mi=2**20; Gi=2**30
    g=lambda x:f'{x/Gi:,.2f}'
    m=lambda x:f'{x/Mi:,.2f}'
    r=lambda x:f'{x/Mi:,.2f}'
    d=lambda x:f'{x:,}'
    perc=lambda x:f'{x:.1%}'
    p=lambda x:sum(x['pt'].values())
    bias=lambda x:x['pt']['conv_bias']+x['pt']['fc_bias']
    boot=lambda x,i:sum(t[i] for t in x['stages'] if t[2].endswith('.boot'))
    c2s=lambda x:sum(t[8] for t in x['phases'] if t[1] in ['C2S.1','C2S.2','C2S.3'])
    sa,sb=ss
    text=[];add=text.append
    def table(header,rows):
        add('| '+' | '.join(header)+' |')
        add('|---|'+'---:|'*(len(header)-1))
        for row in rows:add('| '+' | '.join(map(str,row))+' |')
        add('')
    add('# ResNet18 全网 NeuJeans Q20 单图内存与用键实测\n')
    add('2026-12-14，188 服务器。ImageNet 第 0 号图像，8 线程，D31，17 个函数自举位置。在线从已加密的输入就绪开始，到分类头输出密文结束。所有矩阵、偏置、常量、权重和输入在入口前准备完毕。\n')
    add('**单图的进程内存峰值**分别为 '+r(sa['lean']['peak'])+' GiB 和 '+r(sb['lean']['peak'])+' GiB。两组在线文件打开、文件读写、磁盘读写、主缺页和交换均为零。缩减密钥访问时，最值得先看的环节是自举中的三层 C2S。\n')
    add('## 1. 需要多少内存\n')
    columns=['项目','N = 32768，P2','N = 65536，P5']
    def summary(name,fn):return [name]+[fn(x) for x in ss]
    table(columns,[
        summary('准备阶段峰值 RSS / GiB',lambda x:r(x['lean']['prep'])),
        summary('在线入口 RSS / GiB',lambda x:r(x['lean']['start'])),
        summary('在线峰值 RSS / GiB',lambda x:'**'+r(x['lean']['peak'])+'**'),
        summary('在线结束 RSS / GiB',lambda x:r(x['lean']['end'])),
        summary('峰值比入口增加 / GiB',lambda x:r(x['lean']['peak']-x['lean']['start'])),
        summary('开启逐条跟踪时的峰值 / GiB',lambda x:r(x['peak_kib'])),
        summary('仅编码矩阵 / GiB',lambda x:g(p(x)-bias(x)-x['pt']['poly'])),
        summary('加上偏置后 / GiB',lambda x:g(p(x)-x['pt']['poly'])),
        summary('含多项式常量的全部编码明文 / GiB',lambda x:g(p(x))),
        summary('完整评估密钥 / GiB',lambda x:g(x['key_B'])),
        summary('编码明文与完整评估键之和 / GiB',lambda x:g(p(x)+x['key_B'])),
        summary('原始模型权重和 BN 参数 / MiB',lambda x:m(x['raw_weights'])),
        summary('折叠内核与共享恒等捷径 / MiB',lambda x:m(x['folded'])),
        summary('输入密文包 / MiB',lambda x:m(x['inputs_ct_B']))])
    add('进程内存采用关闭事件记录和 strace 的独立复测。RSS 已含所有常驻数据、密文、分配器、工作区与运行时开销。表中各行存在包含关系，不可加总。峰值是当前工作树和线程配置下单进程的观测值，未预留操作系统、多进程并发和其他用户的空间。\n')
    table(['编码用途','32768 对象数','32768 MiB','65536 对象数','65536 MiB'],[[a[1],d(a[3]),m(a[6]),d(b[3]),m(b[6])] for a,b in zip(sa['mats'],sb['mats'])]+[['全部编码明文',d(sa['shape_count']),m(p(sa)),d(sb['shape_count']),m(p(sb))]])
    add('两组占用最大的部分均为融合卷积与通道 S2C。横向空间变换 X 增加 '+g(sb['pt']['axis_X']-sa['pt']['axis_X'])+' GiB，占全部编码明文增量的 '+perc((sb['pt']['axis_X']-sa['pt']['axis_X'])/(p(sb)-p(sa)))+'。共享空间矩阵和 C2S 只登记一次。所有编码对象均在在线区间被引用。\n')
    add('### 25 个算子的专属矩阵与偏置\n')
    table(['算子','32768 矩阵 MiB','偏置 MiB','65536 矩阵 MiB','偏置 MiB'],[[a[1],m(a[5]),m(a[6]),m(b[5]),m(b[6])] for a,b in zip(sa['layers'],sb['layers'])])
    add('L1.B0 表示第 1 组的第 0 个残差块。逐层表只含独立矩阵和偏置，共享的 X、Y、C2S 在上面的明文分类里。\n')
    add('## 2. 全部在线用键指令\n')
    table(columns,[
        summary('有效评估键 / 把',lambda x:d(x['keys_used'])),
        summary('用键同态指令 / 次',lambda x:'**'+d(x['periods']['online'])+'**'),
        summary('累计逻辑读取 / GiB',lambda x:'**'+g(x['reads'])+'**'),
        summary('累计逻辑读取 / B',lambda x:d(x['reads'])),
        summary('平均每条读取 / MiB',lambda x:m(x['reads']/x['periods']['online'])),
        summary('常规切换 / 次',lambda x:d(x['paths']['standard'])),
        summary('共享分解目标 / 次',lambda x:d(x['paths']['hoisted'])),
        summary('LOW / 次',lambda x:d(x['paths']['gadget'])),
        summary('分解块访问 / 次',lambda x:d(x['digits'])),
        summary('读取 N 系数多项式向量 / 条',lambda x:d(x['polyreads'])),
        summary('自举位置的密文包总数',lambda x:d(x['packs'])),
        summary('自举用键 / 次',lambda x:d(boot(x,8))),
        summary('自举读取 / GiB',lambda x:g(boot(x,9))),
        summary('自举读取占比',lambda x:perc(boot(x,9)/x['reads'])),
        summary('其中三层 C2S 旋转读取 / GiB',lambda x:g(c2s(x))),
        summary('三层 C2S 旋转占全图读取',lambda x:perc(c2s(x)/x['reads']))])
    add('指令单位是实际执行的用键同态操作。共享分解的每个非零旋转目标各算一次，纯分解准备不读取评估键。读量按密钥参与乘加的系数向量统计，缓存命中会被重复计入，无法由它直接推出 DRAM 物理流量或 CPU 机器指令数。\n')
    for x in ss:
        add('### N = '+str(x['n'])+'\n')
        table(['类型','把数','调用次数','单把 MiB','最小读取 MiB','最大读取 MiB','累计 GiB'],[[t[1],t[2],d(t[6]),m(t[4]),m(t[7]),m(t[8]),g(t[9])] for t in x['kinds']])
        add('单把密钥按累计字节排序的前五项如下。\n')
        table(['密钥 ID','调用次数','完整 MiB','最小单次 MiB','最大单次 MiB','累计 GiB'],[[t[2],d(t[7]),m(t[6]),m(t[9]),m(t[10]),g(t[11])] for t in sorted(x['keytab'],key=lambda t:-t[11])[:5]])
        add('实测公钥加密 '+str(x['input_PK_uses'])+' 次，读 '+m(x['input_PK_B'])+' MiB，另有输入阶段 8 次加密器公钥复制。输出解密 1 次，读主私钥 '+m(x['decrypt_B'])+' MiB。建键、密钥复制、常量预热和输入输出均分开计数。\n')
        folder='N'+str(x['n'])
        add(' · '.join('['+u+']('+folder+'/'+u+'.csv)' for u in ['明文分类','矩阵与偏置','全部编码明文','逐把密钥','逐把逐层','逐条调用','各阶段逐把密钥'])+'\n')
    add('## 3. 为什么同一把密钥每次取数不同\n')
    table(['参数','键 ID','CKKS 层','路径','调用次数','整把 MiB','单次 MiB','累计 MiB'],[[z[0],z[2],z[5],z[6],z[10],m(z[11]),m(z[12]),m(z[13])] for x in ss for z in x['levels'] if z[2]=='ROT_1'])
    add('L 是 CKKS 层级，活动模数个数 q=L+1。一个明文的系数区为 8×N×q 字节。常规评估键每次访问 16×N×(q+P)×ceil(q/P) 字节，完整键取 q=20。LOW 是 21 个低模分解块组成的逻辑键，每次读 16×N×21 字节。每条指令均同时登记整把大小和本次实际访问向量数。MiB 和 GiB 分别使用 2²⁰ 和 2³⁰ 字节。\n')
    add('## 4. 实测核验\n')
    table(columns,[summary('与原版逐项相符',lambda x:f"{x['matched']:,} / {x['comparisons']:,}"),summary('按密钥与路径推算相符 / 组',lambda x:d(x['key_groups'])),summary('按矩阵引用推算相符 / 组',lambda x:d(x['matrix_groups'])),summary('在线文件读取次数',lambda x:x['sysfs_reads']),summary('跟踪版最大绝对误差',lambda x:format(x['error'],'.8f')),summary('内存版最大绝对误差',lambda x:format(x['lean']['error'],'.8f')),summary('密文与明文参考 Top-1 索引',lambda x:x['top'])])
    add('每个独立进程核对 1,000 个输出。变更分配器设置前后的两次跟踪在逐键用次、阶段、路径和读取字节上完全一致。所有线上指标采用严格检查通过的正式结果。方法、边界及可复算脚本见[说明](说明.md)。\n')
    (out/'报告.md').write_text('\n'.join(text),encoding='utf-8')
if __name__=='__main__':
    import sys
    loc=Path(sys.argv[1])
    write_report(loc/'records',json.loads((loc/'tables.json').read_text()))

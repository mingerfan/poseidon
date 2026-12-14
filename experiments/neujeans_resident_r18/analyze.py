"""Prepare presentation tables and unabridged UTF-8 CSV records for both ring degrees."""
import csv,json,math,re,sys,zipfile
from pathlib import Path
from collections import Counter,defaultdict
from check import tsv,typed,writecsv,measure,reference,root,sha
from predict import predict
from datetime import datetime
Mi=2**20;Gi=2**30
plain_names=dict(axis_Y='纵向空间变换 Y',axis_X='横向空间变换 X',fused='卷积与通道 S2C',conv_bias='卷积及捷径偏置',c2s='自举 C2S',compact='池化后通道压缩',fc='全连接分类矩阵',fc_bias='分类偏置',poly='多项式常量')
key_names=dict(rotation='旋转',conjugate='共轭',relin='重线性化',gadget='转入稀疏密钥',**{'return':'切回主密钥'},public='公钥',main_secret='主私钥',sparse_secret='临时稀疏私钥')
op_names=dict(standard='常规切换',hoisted='共享分解',gadget='低模分解',encrypt='公钥加密',decrypt='私钥解密',symmetric_zero='对称加密零',copy_generator='生成器复制',copy_power_buffer='初始化幂缓存',copy_encryptor='加密器复制',copy_decryptor='解密器复制',copy_relin_seed='幂缓存种子复制',copy_relin_expand='幂缓存扩容复制',square_secret_two_operands='私钥平方两操作数',low_message='构造低模消息',return_source_Q_limb='返程消息单模数',permute_secret='私钥自同构')
period_names=dict(setup='建键及初始化',priming='明文预热',input='输入准备',online='在线推理',verification='输出验证')
def group(items,fn):
    m=defaultdict(list)
    for x in items:m[fn(x)].append(x)
    return m
def tot(data,k):return sum(x[k] for x in data)
def payloads(s):
    """Independent shape cross-check of the original and BN-folded weights held by Network."""
    ci=64;w=3*64*7*7;b=64;pw=pb=0;channels=(64,128,256,512)
    for i,co in enumerate(channels):
        if i:pw+=ci*co;pb+=co
        w+=9*(ci*co+3*co*co);b+=4*co;ci=co
    identity=sum(co*co+co for co in channels)
    rows=[]
    def put(which,name,elements,unit,note):
        rows.append([s['n'],which,name,elements,unit,elements*unit,note])
    put('原始模型','卷积权重',w,8,'含 7×7 首层及 16 个 3×3 卷积')
    put('原始模型','卷积 BN 参数',4*b,8,'每个通道四个向量分量')
    put('原始模型','捷径投影权重',pw,8,'三个 1×1 投影')
    put('原始模型','捷径投影 BN 参数',4*pb,8,'每个通道四个向量分量')
    put('原始模型','全连接权重与偏置',513000,8,'1,000 × 512 及 1,000 个偏置')
    assert sum(x[5] for x in rows)==s['raw_weights']
    put('折叠内核','卷积含偏置',w+b,8,'BN 已折入，原始模型仍保留')
    put('折叠内核','捷径投影含偏置',pw+pb,8,'三个带偏置的投影')
    put('折叠内核','共享恒等捷径含偏置',identity,8,'四种通道数，每种只存一份')
    assert sum(x[5] for x in rows if x[1]=='折叠内核')==s['folded']
    put('输入与参考','标准化像素',3*224*224,8,'单图 RGB，double')
    assert rows[-1][5]==s['image']
    put('输入与参考','参考输出',1000,8,'明文前向先于在线推理')
    put('输入与参考','加密输入',s['input_PK_uses'],16*s['n']*4,'每包两个分量，四个有效 Q 模数')
    assert rows[-1][5]==s['inputs_ct_B']
    return rows
def compact(s):
    s=s.replace(' bootstrap L0->L19->L3','.boot').replace('head average/compact L3->L2 FC L2->L1','head').split(' L')[0]
    return s.replace('layer','L').replace('.block','.B').replace('conv1_S2K','conv1').replace('conv2+S2C','conv2').replace('stem.conv+S2C','stem.conv').replace('shared_prefix','prefix')
def family(v):
    if v['kind'] in ['fused','conv_bias']:return compact(v['name'].split('/')[0])
    if v['kind']=='poly':return 'D31.carrier' if 'carrier' in v['name'] else 'D31.harmonic'
    return v['name']
def readlean(c,s):
    info=json.loads((c/'result.json').read_text())
    assert info['state']=='completed' and info['returncode']==0 and info['reset_hwm'] is True
    assert info['N']==s['n'] and info['Q']==s['q']
    log=next(c.glob('resnet18_*.log')).read_text()
    assert int(re.search(r'^image=0 label=(\d+)',log,re.M)[1])==s['label']
    ct,plain=([float(x) for x in re.search('^'+nm+r': (.+)$',log,re.M)[1].split()] for nm in ('final_logits','plain_logits'))
    top=ct.index(max(ct));err=max(abs(x-y) for x,y in zip(ct,plain))
    assert 'run_done' in log and len(ct)==len(plain)==1000 and all(math.isfinite(x) for x in ct+plain)
    assert err<.01 and top==plain.index(max(plain))==s['top']
    a,b=info['entry'],info['exit']
    io={k:b['io'][k]-a['io'][k] for k in a['io']}
    assert io['read_bytes']==io['write_bytes']==0 and io['rchar']==1 and io['wchar']==len(f"DONE {info['pid']}\n") and io['syscr']==io['syscw']==1
    samples=[r for r in csv.DictReader(open(c/'rss.csv')) if r['period']=='online']
    assert max(int(r['VmSwap']) for r in samples)==0
    return dict(start=a['status']['VmRSS'],peak=b['status']['VmHWM'],end=b['status']['VmRSS'],prep=info['preload']['status']['VmHWM'],start_smaps=a['smaps']['Rss'],
                anon=a['status']['RssAnon'],t=b['t_s']-a['t_s'],top=top,error=err,read=io['read_bytes'],write=io['write_bytes'],swap=0,cores=info['cores'],
                sample_peak=max(int(r['VmRSS']) for r in samples),samples=len(samples),io_delta=io)
def analyze(out,case,target,partial):
    s=measure(case,partial and '--allow-cpu-query' in sys.argv)
    pred,pt_pred=predict(case)
    n=s['n'];q=s['q'];p=s['p']
    s['key_groups']=len(pred);s['matrix_groups']=len(pt_pred)
    lean=out/'lean'/case.name
    if '--trace-only' not in sys.argv and (lean/'result.json').exists() and json.loads((lean/'result.json').read_text())['state']=='completed':
        s['lean']=readlean(lean,s)
        for src in [case,lean]:
            v=json.loads((src/'result.json').read_text())
            for f,new in [(src.parent/'build/app'/f'resnet18_neujeans_q{q}_n{n}','sha256_exe'),(src.parent/'build/core/libposeidon_shared.so','sha256_core')]:
                assert sha(f)==v[new]
    elif not partial:raise Exception("awaiting independent RSS "+str(lean))
    _,_,raw,_=reference(root,n)
    s.update(raw_weights=raw['raw_weights'],folded=raw['folded_weights'],image=raw['input_pixels'])
    reg=target/f'N{n}';reg.mkdir(exist_ok=True)
    ms=list(typed(case/'plaintexts.tsv','level diag bytes capacity_B uses'))
    assert all(x['bytes']==x['capacity_B'] for x in ms)
    keys={k['key']:k for k in typed(case/'keys.tsv','step elt digits full_B')}
    events=list(typed(case/'calls.tsv','idx us pack level Q P digits mask Q_polys P_polys full_B read_B'))
    online=[e for e in events if e['period']=='online']
    for i,e in enumerate(online):
        e['number']=i+1
        e['kind']=keys[e['key']]['kind']
    uses=list(typed(case/'uses.tsv','uses bytes'))
    stages=list(typed(case/'stages.tsv','idx us maxrss_KiB minflt majflt'))
    start=next(b for b in stages if b['stage']=='online_start')
    end=next(b for b in stages if b['stage']=='online_end')
    order=[b['stage'] for b in stages if start['idx']<b['idx']<end['idx']]
    assert len(order)==59 and len(set(order))==len(order)
    assert set(x['stage'] for x in online)<=set(order)
    writecsv(reg/'逐条调用.csv',['单图序号','完成时刻_us','网络阶段','子阶段','包或分支索引','HE指令','路径','Key_ID','旋转步长','Galois元素','CKKS层','Q数','P数','有效digit','完整digit','Q向量读','P向量读','整把_B','本次读取_B','整把_MiB','本次读取_MiB','累计读取_B'],
             callrows(online,keys,start['us']))
    writecsv(reg/'逐条非推理记录.csv',['进程内序号','阶段','位置','子阶段','包或分支索引','操作','密钥ID','Q数','P数','digit','整把_B','本次_B'],
        ([e['idx'],period_names[e['period']],e['stage'],e['phase'],e['pack'],op_names[e['op']],e['key'],e['Q'],e['P'],e['digits'],e['full_B'],e['read_B']] for e in events if e['period']!='online'))
    writecsv(reg/'入口与出口清单.csv',['环维度','区间','累计编码次数','常驻编码对象','逻辑键登记数','累计事件数'],
             ([n,period,x['encodes'],x['pt_objects'],x['keys'],x['calls']] for period,name in [('已预加载','checks_ready.tsv'),('已解密验证','checks.tsv')] for x in tsv(case/name)))
    writecsv(reg/'全部编码明文.csv',['用途','分组','对象名','层级','对角号或系数ID','载荷_B','容量_B','在线用次'],([plain_names[m['kind']],family(m),m['name'],m['level'],m['diag'],m['bytes'],m['capacity_B'],m['uses']] for m in ms))
    writecsv(reg/'逐层明文引用.csv',['网络阶段','对象名','明文使用数','被引用系数载荷_B'],([x['stage'],x['name'],x['uses'],x['bytes']] for x in uses))
    # Per object family and per matrix, without double charging shared factors.
    byname=group(ms,lambda x:x['name'])
    matrices=[]
    for name,rows in byname.items():
        r=rows[0];assert len(set(m['level'] for m in rows))==1
        matrices.append([n,plain_names[r['kind']],family(r),name,r['level'],len(rows),r['bytes'],tot(rows,'bytes'),tot(rows,'uses'),sum(not m['uses'] for m in rows)])
    writecsv(reg/'矩阵与偏置.csv',['N','用途','分组','矩阵或常量组','层级','明文个数','单个_B','占用_B','在线使用次数','未用明文数'],matrices)
    s['matrix_details']=matrices
    s['mats']=[]
    for kind in plain_names:
        m=[r for r in ms if r['kind']==kind]
        s['mats'].append([n,plain_names[kind],len(set(x['name'] for x in m)),len(m),min(x['level'] for x in m),max(x['level'] for x in m),tot(m,'bytes'),tot(m,'uses'),sum(not x['uses'] for x in m)])
    s['layers']=[]
    for name in order:
        label=compact(name)
        own=[x for x in ms if x['kind'] in ['fused','conv_bias'] and family(x)==label]
        w=[x for x in own if x['kind']=='fused'];b=[x for x in own if x['kind']=='conv_bias']
        if not w: continue
        s['layers'].append([n,label,len(set(x['name'] for x in w)),len(w),len(b),tot(w,'bytes'),tot(b,'bytes'),tot(own,'bytes')])
    assert len(s['layers'])==25 and sum(x[-1] for x in s['layers'])==s['pt']['conv_bias']+s['pt']['fused']
    s['common']=[x for x in matrices if x[1] not in [plain_names[t] for t in ['fused','conv_bias','poly']]]
    kinds=['rotation','conjugate','relin','gadget','return']
    s['kinds']=[];s['keytab']=[];s['levels']=[];s['shapes']=[];s['offline']=[]
    keycalls=group(online,lambda x:x['key'])
    digitrows=[]
    for kind in kinds+['public','main_secret','sparse_secret']:
        ks=sorted([v for v in keys.values() if v['kind']==kind],key=lambda x:x['step'])
        selected=[e for e in online if e['kind']==kind]
        if kind in kinds:
            s['kinds'].append([n,key_names[kind],len(ks),sum(x['key'] in keycalls for x in ks),ks[0]['full_B'],tot(ks,'full_B'),len(selected),
                               min(r['read_B'] for r in selected),max(r['read_B'] for r in selected),tot(selected,'read_B'),tot(selected,'digits'),
                               sum(r['Q_polys']+r['P_polys'] for r in selected)])
        for k in ks:
            key=k['key'];calls=keycalls.get(key,[])
            step=k['step'] if kind=='rotation' else None
            elt=k['elt'] if k['elt']>=0 else None
            s['keytab'].append([n,key_names[kind],key,step,elt,k['digits'],k['full_B'],len(calls),sum(r['op']=='hoisted' for r in calls),
                       min((r['read_B'] for r in calls),default=0),max((r['read_B'] for r in calls),default=0),tot(calls,'read_B'),tot(calls,'digits')])
            for (l,op),rs in sorted(group(calls,lambda x:(x['level'],x['op'])).items()):
                x=rs[0];assert len(set(y['read_B'] for y in rs))==1
                s['levels'].append([n,key_names[kind],key,step,elt,l,op_names[op],x['Q'],x['P'],x['digits'],len(rs),x['full_B'],x['read_B'],tot(rs,'read_B')])
            if kind not in kinds:continue
            for j in range(k['digits']):
                sub=[r for r in calls if r['digits']>j]
                digitrows.append([key,key_names[kind],j,len(sub),k['full_B']//k['digits'],min((r['read_B']//r['digits'] for r in sub),default=0),
                                max((r['read_B']//r['digits'] for r in sub),default=0),sum(r['read_B']//r['digits'] for r in sub)])
    assert sum(r[-1] for r in digitrows)==s['reads']
    writecsv(reg/'密钥分解块.csv',['Key_ID','指令类型','digit从0起','访问次数','整块_B','最小单次_B','最大单次_B','累计_B'],digitrows)
    writecsv(reg/'逐把密钥.csv',['N','类型','密钥ID','步长','Galois元素','完整digit','整把_B','调用次数','其中共享分解','最小单次_B','最大单次_B','累计_B','digit用次'],s['keytab'])
    writecsv(reg/'逐把逐层.csv',['N','类型','密钥ID','步长','元素','层级','路径','Q数','P数','有效digit','次数','整把_B','单次_B','累计_B'],s['levels'])
    by_key=group(events,lambda x:x['key'])
    per_key=[]
    for row in s['keytab']:
        key=row[2];rs=by_key.get(key,[])
        all_periods=[(len(sub),tot(sub,'read_B')) for sub in ([r for r in rs if r['period']==per] for per in period_names)]
        assert sum(x[0] for x in all_periods)==len(rs)
        per_key.append(row[:3]+[row[6]]+[x for pair in all_periods for x in pair])
    assert sum(x[10] for x in per_key)==len(online) and sum(x[11] for x in per_key)==s['reads']
    writecsv(reg/'各阶段逐把密钥.csv',['N','类型','密钥ID','整把_B']+[nm+k for nm in period_names.values() for k in ['次数','读取_B']],per_key)
    s['per_key']=per_key
    for (l,k,op),rs in sorted(group(online,lambda x:(x['level'],x['kind'],x['op'])).items()):
        x=rs[0]
        s['shapes'].append([n,key_names[k],l,op_names[op],x['Q'],x['P'],x['digits'],len(set(t['key'] for t in rs)),len(rs),x['full_B'],x['read_B'],tot(rs,'read_B')])
    for (period,ph,op,key,sz),rows in group((x for x in events if x['period']!='online'),lambda x:(x['period'],x['phase'] if x['period']=='setup' else '',x['op'],x['key'] if x['period']!='priming' else keys[x['key']]['kind'],x['read_B'])).items():
        s['offline'].append([n,period_names[period],ph,op_names[op],key_names.get(key,key),len(rows),rows[0]['full_B'],sz,tot(rows,'read_B')])
    # Aggregate by network stage; the complete trace retains source names.
    s['stages']=[]
    for j,name in enumerate(order):
        selected=[e for e in online if e['stage']==name];c=Counter(e['kind'] for e in selected)
        s['stages'].append([n,j+1,compact(name),*(c[k] for k in kinds),len(selected),tot(selected,'read_B'),tot(selected,'digits'),len(set(e['key'] for e in selected))])
    writecsv(reg/'网络阶段.csv',['N','序号','层','旋转','共轭','重线性化','转稀疏','切回','指令数','读取_B','digit用次','键数'],s['stages'])
    s['lookup']=[]
    for (name,ph,key,l,op),rs in group(online,lambda e:(e['stage'],e['phase'],e['key'],e['level'],e['op'])).items():
        s['lookup'].append([order.index(name),ph,key,l,op,len(rs),rs[0]['read_B']])
    assert sum(x[5]*x[6] for x in s['lookup'])==s['reads']
    s['lookup'].sort()
    index={(i,ph,k,l,op):j for j,(i,ph,k,l,op,_,_) in enumerate(s['lookup'])}
    s['seq']=[[index[order.index(r['stage']),r['phase'],r['key'],r['level'],r['op']],r['us']-start['us'],r['pack']] for r in online]
    assert sum(s['lookup'][x[0]][6] for x in s['seq'])==s['reads']
    s['stagenames']=order
    s['paths']=dict(Counter(x['op'] for x in online))
    s['phases']=[]
    for phase,rs in group(online,lambda e:e['phase']).items():
        s['phases'].append([n,phase,len(set(r['stage'] for r in rs)),len(set(r['key'] for r in rs)),len(rs),tot(rs,'digits'),
                            min(r['read_B'] for r in rs),max(r['read_B'] for r in rs),tot(rs,'read_B')])
    assert tot(online,'read_B')==sum(r[-1] for r in s['phases'])
    writecsv(reg/'明文分类.csv',['N','用途','分组数','对象数','最低层','最高层','占用_B','引用数','未用数'],s['mats'])
    writecsv(reg/'逐层卷积.csv',['N','网络层','矩阵数','对角明文数','偏置数','融合矩阵_B','偏置_B','合计_B'],s['layers'])
    writecsv(reg/'密钥分类.csv',['N','类型','生成把数','实用把数','单把_B','常驻_B','调用次数','最小读取_B','最大读取_B','累计读取_B','digit次数','多项式向量读数'],s['kinds'])
    writecsv(reg/'指令尺寸.csv',['N','类型','层级','路径','Q数','P数','有效digit','不同键数','次数','整把_B','单次_B','累计_B'],s['shapes'])
    writecsv(reg/'子阶段用键.csv',['N','子阶段','涉及阶段数','不同键数','调用数','digit次数','最小读取_B','最大读取_B','累计读取_B'],s['phases'])
    s['fingerprint']=sha(case/'calls.tsv')
    s['unused']=Counter(m['kind'] for m in ms if not m['uses'])
    s['shape_count']=len(ms)
    s['input_PK_uses']=sum(e['op']=='encrypt' for e in events)
    s['input_PK_B']=sum(e['read_B'] for e in events if e['op']=='encrypt')
    s['decrypt_B']=sum(e['read_B'] for e in events if e['op']=='decrypt')
    s['inputs_ct_B']=s['input_PK_uses']*16*n*4
    s['payloads']=payloads(s)
    writecsv(reg/'原始数据与输入.csv',['N','类别','对象','元素或包数','单元_B','载荷_B','说明'],s['payloads'])
    s['op_dur_us']=end['us']-start['us']
    s['priming_reads']=sum(e['read_B'] for e in events if e['period']=='priming')
    s['events_by_key']=[(key,len(rs),tot(rs,'read_B')) for key,rs in keycalls.items()]
    for f in ['prediction.csv','comparison.csv','verified.json']:
        (reg/f).write_bytes((case/f).read_bytes())
    # Supply samples, baseline checks and an independently verifiable run manifest.
    s['build']={}
    stage_mem=[[n,i+1,compact(name)] for i,name in enumerate(order)]
    for nm,src in [('audit',case),('lean',lean)]:
        if nm=='lean' and 'lean' not in s:continue
        meta=json.loads((src/'result.json').read_text())
        s['build'][nm]={k:meta[k] for k in ['N','Q','cores','nthreads','image','sha256_exe','sha256_core','reset_hwm','returncode','summary']}
        s['build'][nm]['source_hash']=sha(src.parent/'build/sha256.json')
        samples=list(csv.DictReader(open(src/'rss.csv')))
        slices=group((x for x in samples if x['period']=='online'),lambda x:x['marker'])
        assert 'nj_'+str(start['idx']+1) in slices and 'nj_'+str(end['idx']-1) in slices
        for i,row in enumerate(stage_mem):
            bucket=slices.get('nj_'+str(start['idx']+1+i),[])
            values=[int(x['VmRSS']) for x in bucket]
            row.extend([len(values),min(values,default=None),max(values,default=None)])
        writecsv(reg/('内存采样_'+nm+'.csv'),['自进程启动_s','区间','阶段','RSS_KiB','HWM_KiB','匿名_KiB','文件_KiB','共享_KiB','交换_KiB','线程数'],
          ([x['t_s'],x['period'],compact(order[int(x['marker'][3:])-start['idx']-1]) if x['marker'].startswith('nj_') and start['idx']<int(x['marker'][3:])<end['idx'] else x['marker'],
           *(x[k] for k in ['VmRSS','VmHWM','RssAnon','RssFile','RssShmem','VmSwap','Threads'])] for x in samples))
    if 'lean' in s:
        s['stage_memory']=stage_mem
        writecsv(reg/'阶段驻留内存.csv',['N','序号','阶段','跟踪版样点','跟踪版最小_KiB','跟踪版最大_KiB','内存版样点','内存版最小_KiB','内存版最大_KiB'],stage_mem)
    previous=out.parent/'tables.json'
    if out.name=='strict' and previous.exists():
        original=next(x for x in json.loads(previous.read_text()) if x['n']==n)
        for field in ['pt','pt_counts','inventory','keys_used','key_B','reads','digits','polyreads','keytab','levels','stages','mats','layers','lookup','kinds','shapes','per_key','paths','top']:
            assert s[field]==original[field],field
        assert s['build']['audit']['sha256_exe']==original['build']['audit']['sha256_exe']
        assert s['build']['audit']['sha256_core']==original['build']['audit']['sha256_core']
        writecsv(reg/'两轮跟踪对照.csv',['配置','环维度','明文_B','评估键_B','用键次数','逻辑读取_B','Top1索引','最大绝对误差','入口_KiB','峰值_KiB','读盘_B','写盘_B','CPU虚拟文件读次','跟踪二进制SHA256'],
            ([name,n,sum(y['pt'].values()),y['key_B'],y['periods']['online'],y['reads'],y['top'],y['error'],y['entry_kib'],y['peak_kib'],y['io_delta']['read_bytes'],y['io_delta']['write_bytes'],y['sysfs_reads'],y['build']['audit']['sha256_exe']] for name,y in [('初测',original),('正式',s)]))
        s['initial_comparison']=dict(key_groups_equal=True,initial_sysfs=original['sysfs_reads'],initial_peak_kib=original['peak_kib'])
    (reg/'运行核验.json').write_text(json.dumps({k:v for k,v in s.items() if k not in ['keytab','levels','matrix_details','lookup','events_by_key','seq','per_key']},ensure_ascii=False,indent=2))
    return s
def callrows(online,keys,start):
    total=0
    for x in online:
        total+=x['read_B'];k=keys[x['key']]
        yield [x['number'],x['us']-start,x['stage'],x['phase'],x['pack'] if x['pack']>=0 else '',key_names[x['kind']],op_names[x['op']],x['key'],
            k['step'] if x['kind']=='rotation' else '',k['elt'] if k['elt']>=0 else '',x['level'],x['Q'],x['P'],x['digits'],k['digits'],x['Q_polys'],x['P_polys'],
            x['full_B'],x['read_B'],x['full_B']/Mi,x['read_B']/Mi,total]
def main():
    out=Path(sys.argv[1]).resolve()
    target=out/'records';target.mkdir(exist_ok=True)
    partial='--partial' in sys.argv
    data=[]
    for n in [32768,65536]:
        case=out/('q20_n'+str(n))
        if partial and (not (case/'result.json').exists() or json.loads((case/'result.json').read_text())['state']!='completed'):continue
        data.append(analyze(out,case,target,partial))
        print('postprocessed',n)
    if data:
        (out/'tables.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
    if len(data)==2 and not partial:
        from report import write_report
        write_report(target,data)
        code=Path(__file__).parent
        for nm in ('说明.md','verify_records.py'):
            (target/nm).write_bytes((code/nm).read_bytes())
        folders=target/'复现代码'/'experiments'/'neujeans_resident_r18';folders.mkdir(parents=True,exist_ok=True)
        for name in ('build.py','core.py','model.py','audit.cpp','audit.hpp','lean.py','memory.cpp','memory.hpp','run.py','check.py','predict.py','analyze.py','report.py','verify_records.py','说明.md','README.zh-CN.md'):
            (folders/name).write_bytes((code/name).read_bytes())
        (target/'SHA256SUMS.txt').write_text(''.join(sha(f)+'  '+str(f.relative_to(target))+'\n' for f in sorted(target.rglob('*')) if f.is_file() and f.name!='SHA256SUMS.txt'))
        with zipfile.ZipFile(out/'records.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
            for f in sorted(target.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(target))
        from verify_records import verify
        verify(out/'records.zip')
if __name__=='__main__':main()

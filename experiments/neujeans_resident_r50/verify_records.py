"""Recompute byte and call totals from the exported data without running Poseidon."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,io,csv,json,sys,zipfile,math,re
if not __debug__:
    raise RuntimeError('Use Python without -O')
def check(get,n):
    prefix=f'N{n}/'
    def rows(name):
        return csv.DictReader(io.StringIO(get(prefix+name+'.csv').decode('utf-8-sig')))
    s=json.loads(get(prefix+'运行核验.json'))
    assert s['n']==n and s['q']==20 and s['p']==(2 if n==32768 else 5)
    p=s['p']
    if n==32768 or 'p_primes' in s:
        assert s['variant']=='HYBRID'
        bits=([46,46] if n==32768 else [51]*5)
        assert [i.bit_length() for i in s['q_primes']]==[43,34,34,34]+[40]*15+[44]
        assert [i.bit_length() for i in s['p_primes']]==bits
        assert len(set(s['q_primes']+s['p_primes']))==20+p
        assert all(i%(2*n)==1 for i in s['q_primes']+s['p_primes'])
    keys={r['密钥ID']:r for r in rows('逐把密钥')}
    assert len(keys)==s['inventory']+3 and {'PK','SK','SK_tmp'}<=keys.keys()
    assert all(s['build'][k]['returncode']==0 and s['build'][k]['reset_hwm'] for k in ('audit','lean'))
    for x in (s,s['lean']):
        assert 0<=x['error']<.01 and x['top']==s['top']
        v=x['io_delta']
        assert v['read_bytes']==v['write_bytes']==0
        assert v['syscr']==v['syscw']==1 and v['rchar']==1
    assert s['major_faults']==s['swap_kib']==s['sysfs_reads']==s['lean']['swap']==0
    assert s['encodes_before']==s['encodes_after']==s['shape_count']+s['input_PK_uses']
    assert s['entry_objects']==s['post_objects']==s['shape_count']
    assert s['online_encodes']==s['syscall_unexpected']==0
    data=get(prefix+'在线文件访问核验.log').decode().splitlines()
    assert '"NJR_BEGIN"' in data[0] and '"NJR_END"' in data[-1]
    tags=[];anon=0
    for row in data[1:-1]:
        if ' --- SIG' in row:continue
        tag=re.search(r'prctl\(PR_SET_NAME, "nj_(\d+)"\)',row)
        if tag:tags.append(int(tag[1]));continue
        assert ' mmap(' in row and 'MAP_ANONYMOUS' in row,row
        anon+=1
    assert len(tags)==s['marks']==149 and tags==list(range(tags[0],tags[0]+149))
    assert anon==s['nr_mmaps']
    pt=Counter();groups=Counter();uses=Counter();seen=set()
    for r in rows('全部编码明文'):
        a=(r['对象名'],r['对角号或系数ID']);size=int(r['载荷_B'])
        assert a not in seen and size==int(r['容量_B'])==8*n*(int(r['层级'])+1)
        seen.add(a);pt[r['用途']]+=size;groups[a[0]]+=size;uses[a[0]]+=int(r['在线用次'])
    assert len(seen)==s['shape_count'] and sum(pt.values())==sum(s['pt'].values())
    assert pt=={a[1]:a[6] for a in s['mats']}
    matrices={r['矩阵或常量组']:r for r in rows('矩阵与偏置')}
    assert groups=={k:int(r['占用_B']) for k,r in matrices.items()}
    assert uses=={k:int(r['在线使用次数']) for k,r in matrices.items()}
    grouped=Counter()
    for r in rows('逐层明文引用'):grouped[r['对象名']]+=int(r['明文使用数'])
    assert grouped==uses
    seq=reads=prev_us=0;back={}
    calls=Counter();totals=Counter();by_period=Counter();by_period_B=Counter()
    levels=Counter();stagecount=Counter();pred=Counter();digits=Counter();digit_B=Counter()
    hoist=Counter();ranges=defaultdict(set)
    types={'常规切换':'standard','共享分解':'hoisted','低模分解':'gadget'}
    for r in rows('逐条调用'):
        seq+=1
        key=r['Key_ID'];l=int(r['CKKS层']);q=l+1
        d=23 if key=='LOW' else (q+p-1)//p
        pp=0 if key=='LOW' else p
        size=16*n*d*(q+pp)
        full=23*16*n if key=='LOW' else 16*n*((20+p-1)//p)*(20+p)
        assert int(r['单图序号'])==seq and prev_us<=int(r['完成时刻_us'])
        prev_us=int(r['完成时刻_us'])
        if key=='BACK':back[seq]=(r['网络阶段'],r['包或分支索引'],size,prev_us)
        assert r['HE指令']==keys[key]['类型'] and int(r['整把_B'])==int(keys[key]['整把_B'])==full
        assert int(r['本次读取_B'])==size and int(r['有效digit'])==d
        fee=full if p==1 and key=='BACK' else 0
        assert int(r['临时副本读_B'])==int(r['临时副本写_B'])==fee and int(r['本次含复制读_B'])==size+fee
        assert int(r['Q数'])==q and int(r['P数'])==pp
        assert int(r['Q向量读'])==2*d*q and int(r['P向量读'])==2*d*pp
        assert float(r['整把_MiB'])*2**20==full and float(r['本次读取_MiB'])*2**20==size
        assert r['旋转步长']==keys[key]['步长'] and r['Galois元素']==keys[key]['Galois元素']
        if key.startswith('ROT_'):assert pow(5,int(r['旋转步长']),2*n)==int(r['Galois元素'])
        reads+=size;assert reads==int(r['累计读取_B'])
        calls[key]+=1;totals[key]+=size;hoist[key]+=int(r['路径']=='共享分解')
        by_period[key,'在线推理']+=1;by_period_B[key,'在线推理']+=size
        ranges[key].add(size)
        levels[key,l,r['路径'],size]+=1;stagecount[r['网络阶段']]+=1
        pred[r['网络阶段'],r['子阶段'],l,key,types[r['路径']],size]+=1
        for j in range(d):
            digits[key,j]+=1;digit_B[key,j]+=size//d
    assert seq==s['periods']['online'] and reads==s['reads'] and sum(digits.values())==s['digits']
    assert len(back)==s['packs']==(766 if n==32768 else 383)
    copy_ids=set();copy_B=prime_B=nprime=0
    for r in rows('返程密钥副本'):
        assert p==1 and r['密钥ID']=='BACK'
        size=int(r['额外读_B'])
        assert size==int(r['额外写_B'])==int(r['整把_B'])==int(keys['BACK']['整把_B'])
        if r['区间']=='明文预热':
            assert not r['对应单图指令号'] and int(r['距在线起点_us'])<0
            nprime+=1;prime_B+=size;continue
        num=int(r['对应单图指令号'])
        assert r['区间']=='在线推理' and num not in copy_ids
        assert back[num][:3]==(r['阶段'],r['包索引'],size) and 0<=int(r['距在线起点_us'])<=back[num][3]
        copy_ids.add(num);copy_B+=size
    assert len(copy_ids)==s['copies']==(s['packs'] if p==1 else 0)
    assert nprime==s['prime_copies']==(49 if p==1 else 0) and prime_B==s['prime_copy_B']
    assert copy_B==s['copy_B'] and reads+copy_B==s['reads_incl_copy']
    extra=regular=logical=nevents=previous=0
    for r in rows('在线用键与附加复制'):
        nevents+=1
        assert int(r['进程事件号'])>previous
        previous=int(r['进程事件号'])
        extra+=int(r['副本读_B']);regular+=int(r['运算读_B']);logical+=int(r['合计读_B'])
        if r['操作']=='adapter_copy':
            assert int(r['单图指令号']) in copy_ids and r['密钥ID']=='BACK'
            assert r['副本读_B']==r['副本写_B']==r['整把_B'] and int(r['运算读_B'])==0
    assert extra==copy_B and regular==reads and logical==reads+copy_B and nevents==len(copy_ids)+seq
    assert len(calls)==s['keys_used'] and len(pred)==s['key_groups']
    assert not set(calls)&{'PK','SK','SK_tmp'}
    for k,v in keys.items():
        assert int(v['调用次数'])==calls[k] and int(v['累计_B'])==totals[k] and int(v['其中共享分解'])==hoist[k]
        assert int(v['最小单次_B'])==min(ranges[k],default=0) and int(v['最大单次_B'])==max(ranges[k],default=0)
    assert sum(int(v['整把_B']) for k,v in keys.items() if k not in ('PK','SK','SK_tmp'))==s['key_B']
    assert levels=={(r['密钥ID'],int(r['层级']),r['路径'],int(r['单次_B'])):int(r['次数']) for r in rows('逐把逐层')}
    assert pred=={(r['stage'],r['phase'],int(r['level']),r['key'],r['op'],int(r['read_B_per_call'])):int(r['predicted']) for r in rows('prediction')}
    for r in rows('密钥分解块'):
        k=(r['Key_ID'],int(r['digit从0起']))
        assert digits.pop(k,0)==int(r['访问次数']) and digit_B.pop(k,0)==int(r['累计_B'])
    assert not digits and not digit_B
    stages=list(rows('网络阶段'))
    assert len(stages)==147 and sum(int(x['读取_B']) for x in stages)==reads
    assert len(s['layers'])==65 and s['copy_checks']==49 and s['plain_match']==1000
    assert all(stagecount[name]==int(r['指令数']) for name,r in zip(s['stagenames'],stages))
    for r in rows('逐条非推理记录'):
        pair=(r['密钥ID'],r['阶段']);by_period[pair]+=1;by_period_B[pair]+=int(r['本次_B'])
    periods=('建键及初始化','明文预热','输入准备','在线推理','输出验证')
    rows_cost=list(rows('各区间访存汇总'))
    assert len(rows_cost)==5
    for v in rows_cost:
        per=v['区间']
        calls_in=sum(a for (k,b),a in by_period.items() if b==per)
        work=sum(a for (k,b),a in by_period_B.items() if b==per)
        extra=copy_B if per=='在线推理' else prime_B if per=='明文预热' else 0
        assert int(v['用键及显式操作数'])==calls_in and int(v['不含返程副本读_B'])==work
        assert int(v['副本读_B'])==int(v['副本写_B'])==extra and int(v['含复制读_B'])==work+extra
    complete=list(rows('逐键含副本汇总'))
    assert len(complete)==len(keys)
    for v in complete:
        k=v['密钥ID'];extra=copy_B if k=='BACK' else 0
        assert int(v['在线含副本读_B'])==totals[k]+extra and int(v['在线指令数'])==calls[k]
        assert int(v['全程含副本读_B'])==sum(by_period_B[k,t] for t in periods)+extra+(prime_B if k=='BACK' else 0)
    for r in rows('各阶段逐把密钥'):
        for t in periods:
            pair=(r['密钥ID'],t)
            assert by_period.pop(pair,0)==int(r[t+'次数'])
            assert by_period_B.pop(pair,0)==int(r[t+'读取_B'])
    assert not by_period and not by_period_B
    for f,col,count in [('prediction','diff',s['key_groups']),('comparison','difference',s['comparisons'])]:
        regs=list(rows(f));assert len(regs)==count and all(int(r[col])==0 for r in regs)
    print('PASS',n,'encoded_plaintexts',len(seen),'plain_B',sum(pt.values()),'HE_calls',seq,'key_B',s['key_B'],'read_B',reads)
def verify(target):
    if target.is_file():
        z=zipfile.ZipFile(target)
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        get=z.read
    else:get=lambda p:(target/p).read_bytes()
    sums=get('SHA256SUMS.txt').decode().splitlines()
    for line in sums:
        sha,path=line.split('  ',1)
        assert not Path(path).is_absolute() and '..' not in Path(path).parts
        assert hashlib.sha256(get(path)).hexdigest()==sha,path
    print('SHA256 OK',len(sums))
    for n in [32768,65536]:check(get,n)
if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)

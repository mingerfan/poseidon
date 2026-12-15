"""Join counter and timing passes. All checks run before publishing final tables."""
import argparse
import collections
import csv
import gzip
import json
import math
from pathlib import Path
import re
from layout import network
from metrics import derived, metrics, peak_metrics

C=collections.Counter
def combine(dst,src):
    for key,value in src.items():
        if key in peak_metrics:dst[key]=max(dst[key],value)
        else:dst[key]+=value
def get_counts(path,n,p_count=None):
    operator=collections.defaultdict(C)
    phases=collections.defaultdict(C)
    levels=collections.defaultdict(C)
    for item in csv.DictReader(path.open(),delimiter='\t'):
        stage,phase,level,k,v=(item[x] for x in ['stage','phase','level','metric','value'])
        level=int(level);v=int(v)
        extra={k:v}
        # mod_down_ntt's explicit correction-array clear also reaches set_zero_uint.
        # Keep the leaf copy/zero event and remove the duplicate parent write.
        if k=='base_reduce_component' and level>=0:
            extra['kernel_write_B']=-8*n*(level+1)*v
        if k=='ks_normal' and p_count==1 and level>=0:
            # Ordinary BV reductions have no mod_down_ntt correction buffer.
            extra['kernel_write_B']=16*n*(level+1)*v
        if k=='pt_mul':
            assert level>=0
            extra['pt_operand_B']=v*8*n*(level+1)
        for dest in (operator[stage],phases[stage,phase],levels[stage,phase,level]):
            combine(dest,extra)
    for v in operator.values():
        v['pool_extra']=max(0,v['pool_peak_B']-v['pool_start_B'])
        v['rss_layer']=max(v['rss_start_B'],v['rss_end_B'])
    for group in [operator,phases,levels]:
        for v in group.values():derived(v,n)
    return operator,phases,levels

def sample_rss(path):
    result=C()
    for r in csv.DictReader(path.open()):
        result[r['stage']]=max(result[r['stage']],int(r['rss_kib'])*1024)
    return result

def load_run(out,kind,m,n,t):
    folder=out/f"{kind}-r{m}-n{n}-t{t}"
    record=json.loads((folder/'result.json').read_text())
    assert record['state']=='passed' and record['returncode']==0,folder
    body=(out/record['trace']).read_text()
    assert body.strip().endswith('run_done')
    plain=[float(s) for s in re.search(r'^plain_logits: (.*)$',body,re.M)[1].split()]
    encrypted=[float(s) for s in re.search(r'^final_logits: (.*)$',body,re.M)[1].split()]
    assert len(plain)==len(encrypted)==1000 and all(map(math.isfinite,plain+encrypted))
    error=max(abs(a-b) for a,b in zip(plain,encrypted))
    assert error==record['max_logit_error'] and error<=.01
    assert encrypted.index(max(encrypted))==plain.index(max(plain))==record['top1']
    times={name:float(v) for name,v in re.findall(r'^end (.+) seconds=(\S+)$',body,re.M)}
    times.pop('input_encode_encrypt')
    assert math.isclose(sum(times.values()),record['infer_s'],rel_tol=0,abs_tol=1e-6)
    return folder,record,body,plain,times

def analyze(out):
    summary={}; ops={}; groups={}; phase={}; lvl={}; boot_site={};setup={};layouts={};checks=[];recs=[]
    references={}
    paired18=all((out/f'paired-r18-n{n}-t1/result.json').is_file() for n in (32768,65536))
    for m in [18,50]:
        for n in [32768,65536]:
            _,initial,_,ref_initial,initial_times=load_run(out,'timing',m,n,1)
            if m==18 and paired18:
                _,one,_,ref_o,t1=load_run(out,'paired',m,n,1)
                assert ref_o==ref_initial and list(t1)==list(initial_times)
                trials=[('1T 首轮分时',initial),('1T',one)]
            else:
                one,ref_o,t1=initial,ref_initial,initial_times
                trials=[('1T',one)]
            clean8,eight,body,ref_e,t8=load_run(out,'timing',m,n,8)
            prof,pr,_,ref_p,tp=load_run(out,'profile',m,n,8)
            trials.extend([('8T',eight),('计数8T',pr)])
            assert len({(r['Q'],r['P'],r['qp_bits']) for _,r in trials})==1, (m,n,'mixed Q/P configurations')
            recs.extend(r for _,r in trials)
            assert ref_e==ref_o==ref_p==references.setdefault(m,ref_e),(m,n,'plain logits')
            shapes=network(m,n)
            assert list(shapes)==list(t1)==list(t8)==list(tp)
            ct,ph,lv=get_counts(prof/'counters.tsv',n,eight['P'])
            assert set(ct)==set(shapes)|{'setup.context','setup.weights_matrices','setup.evalkeys','input_encode_encrypt'}
            rss=sample_rss(prof/'rss.csv')
            srss=sample_rss(clean8/'rss.csv')
            start_info=C()
            for k in ('setup.context','setup.weights_matrices','setup.evalkeys','input_encode_encrypt'):
                v=ct[k]
                v['rss_layer']=max(rss[k],v['rss_layer'])
                setup[m,n,k]=v
                if k!='input_encode_encrypt':combine(start_info,v)
            stored_keys=sum(start_info[k] for k in ('galois_key_B','relin_key_B','encap_key_B','return_key_B'))
            shared=start_info['weight_matrix_B']+start_info['bias_B']
            q,p=eight['Q'],eight['P']
            total=C()
            for stage,(src,dst,mac,note) in shapes.items():
                v=ct[stage]
                assert v['butterfly']==(v['ntt']+v['intt'])*(n//2)*(n.bit_length()-1),(m,n,stage,'ntt')
                assert v['ks_normal']+v['ks_hoisted']==v['rot']+v['conjugate']+v['relin']+v['raise'],(m,n,stage,'ks')
                # Low-q gadget switch is separate from the QP key switch back.
                if ' bootstrap ' in stage:
                    assert v['bootstrap']==src.packs==dst.packs
                    ds=sum(ph[stage,'C2S.'+str(i)]['pt_mul'] for i in (1,2,3))
                    ro=sum(ph[stage,'C2S.'+str(i)]['rot'] for i in (1,2,3))
                    assert ds==(126 if n==32768 else 158)*dst.packs,(m,n,stage,'C2S plaintexts',ds)
                    assert ro==(34 if n==32768 else 38)*dst.packs,(m,n,stage,'C2S rotations',ro)
                    assert v['ct_mul']+v['square']==v['relin']
                    v['sites']=1
                else:assert v['bootstrap']==0
                v.update({'infer_s':t8[stage],'one_s':t1[stage],'logical_mac':mac,
                          'ct_in_B':16*n*(src.level+1)*src.packs,'ct_out_B':16*n*(dst.level+1)*dst.packs})
                v['rss_layer']=max(v['rss_layer'],rss[stage])
                v['clean_sample_rss']=srss[stage]
                v['resident_keys']=stored_keys;v['shared_matrix']=shared
                grp=stage.split('.')[0].split(' ')[0]
                group=groups.setdefault((m,n,grp),C())
                entry=group.get('pool_start_B',v['pool_start_B'])
                combine(group,v);combine(total,v)
                group['pool_start_B']=entry;group['pool_end_B']=v['pool_end_B']
                v['parallel_speedup']=v['one_s']/v['infer_s']
                ops[m,n,stage]=v;layouts[m,n,stage]=(src,dst,note)
            assert total['bootstrap']==eight['packs'] and total['sites']==eight['sites']
            for (stage,phase_name),v in ph.items():
                if ' bootstrap ' in stage:
                    combine(phase.setdefault((m,n,phase_name),C()),v)
                    boot_site[m,n,stage,phase_name]=v
            for (stage,phase_name,level),v in lv.items():
                if stage in shapes:
                    combine(lvl.setdefault((m,n,level),C()),v)
            total.update({k:start_info[k] for k in ('galois_key_B','relin_key_B','encap_key_B','return_key_B')})
            total['pool_start_B']=ct[next(iter(shapes))]['pool_start_B']
            total['pool_end_B']=ct[next(reversed(shapes))]['pool_end_B']
            total['pool_extra']=max(ct[s]['pool_extra'] for s in shapes)
            for tag,r in trials:
                checks.append([f'ResNet{m}',n,tag,r['cores'],r['sites'],r['packs'],r['top1'],r['max_logit_error'],
                               r['infer_s'],r['setup_s'],r['process_s'],r['peak_rss_gib'],r['trace']])
            total['parallel_speedup']=one['infer_s']/eight['infer_s']
            total['rss_peak']=eight['peak_rss_gib']*2**30
            total['rss_one']=one['peak_rss_gib']*2**30
            total['slots']=n//2;total['q']=q;total['p']=p;total['digits_top']=math.ceil(q/p);total['qp']=eight['qp_bits']
            total['galois_steps']=int(re.search(r'^galois_steps=(\d+)$',body,re.M)[1])
            total['err8']=eight['max_logit_error'];total['err1']=one['max_logit_error']
            for col,k in [('setup_s','setup_s'),('process_s','process_s'),('bootstrap_s','bootstrap_s'),('input_s','input_s')]:total[col]=eight[k]
            total['one_process_s']=one['process_s'];total['other_s']=eight['infer_s']-eight['bootstrap_s']
            total['one_setup_s']=one['setup_s'];total['one_input_s']=one['input_s']
            total['one_bootstrap_s']=one['bootstrap_s'];total['one_other_s']=one['infer_s']-one['bootstrap_s']
            summary[m,n]=total
    return summary,ops,groups,phase,lvl,boot_site,setup,layouts,checks,recs

def compare(a,b):return (a,b,b/a if a else None)
def write_csv(folder,name,title,rows):
    with (folder/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(title);w.writerows(rows)

def pair_rows(mapping,metric_keys):
    order=list(dict.fromkeys((m,*rest) for m,n,*rest in mapping))
    for m,*rest in order:
        lo=mapping.get((m,32768,*rest),C());hi=mapping.get((m,65536,*rest),C())
        for key in metric_keys:
            group,label,unit,factor=metrics[key]
            a,b=lo[key],hi[key]
            if not (a or b):continue
            vals=compare(a/factor,b/factor)
            if key=='clean_sample_rss' and (not a or not b):
                vals=(a/factor if a else None,b/factor if b else None,None)
            yield [f'ResNet{m}',*rest,group,label,unit,*vals]

def tables(out,export):
    summary,ops,groups,phase,lvl,site,setup,layouts,checks,recs=analyze(out)
    tables={}
    def table(name,headers,rows):
        tables[name]=(headers,list(rows))
        write_csv(export,name,*tables[name])
    network_rows=[]
    for k,(group,label,unit,factor) in metrics.items():
        vals=[]
        for m in [18,50]:
            vals.extend(compare(summary[m,32768][k]/factor,summary[m,65536][k]/factor))
        network_rows.append([group,label,unit,*vals,k])
    table('全网总表',['类别','指标','单位','R18 32768','R18 65536','R18 65536/32768','R50 32768','R50 65536','R50 65536/32768','原始字段'],network_rows)
    table('运行验收',['模型','N','运行','物理核','自举站点','自举密文','Top1','最大绝对误差','密文推理 s','初始化 s','进程总时间 s','RSS峰值 GiB','日志'],checks)
    history=out.parents[1]/'test-results'
    historical=[]
    for threads,key,sources in (
        (1,'one_s',[(None,'resnet-neujeans-q19-t1-20261202/summary.json')]),
        (8,'infer_s',[(model,f'resnet-neujeans-q19-20261202/resnet{model}/summary.json') for model in (18,50)])):
        for model,source in sources:
            old=history/source
            if not old.is_file():continue
            for row in json.loads(old.read_text())['results']:
                m=model or int(row['model'][6:]); n=row['N']
                assert row['status']=='passed' and row['Q']==19
                a=row['encrypted_inference_seconds']; b=summary[m,n][key]
                historical.append([f'ResNet{m}',n,threads,a,b,b/a,100*(b/a-1),source])
    if historical:
        table('两层历史对照',['模型','N','线程','Q19 两层 C2S 秒','本次 Q20 三层 C2S 秒','本次/历史','耗时变化 %','历史记录'],historical)
    head=['类别','指标','单位','32768','65536','65536/32768']
    online=[k for k,v in metrics.items() if v[0] not in ('配置','精度') and k not in ('rss_peak','rss_one','err8','err1','setup_s','input_s','process_s','one_process_s','bootstrap_s','other_s')]
    for v in groups.values():v['parallel_speedup']=v['one_s']/v['infer_s']
    table('网络阶段',['模型','阶段',*head],pair_rows(groups,online))
    paths={}
    for (m,n,stage),v in ops.items():
        path='全部自举站点' if ' bootstrap ' in stage else '其余密文算子'
        bucket=paths.setdefault((m,n,path),C())
        combine(bucket,v)
    for v in paths.values():v['parallel_speedup']=v['one_s']/v['infer_s']
    table('自举与其余算子',['模型','阶段',*head],pair_rows(paths,[k for k in online if k not in ('pool_start_B','pool_end_B')]))
    # Rank the signed contributions to the end-to-end difference. The group
    # and operator views each independently sum to the network difference.
    attribution=[]
    for m in (18,50):
        for granularity,data in [('网络阶段',groups),('执行算子',ops)]:
            names=[name for model,n,name in data if model==m and n==32768]
            for key in ('infer_s','one_s','butterfly','traffic','key_read_B','digits_applied'):
                _,label,unit,scale=metrics[key]
                net=summary[m,65536][key]-summary[m,32768][key]
                changes=[]
                for name in names:
                    small=data[m,32768,name][key]
                    large=data[m,65536,name][key]
                    changes.append((name,small,large,large-small))
                assert math.isclose(sum(d for _,_,_,d in changes),net,abs_tol=1e-5)
                for rank,(name,a,b,d) in enumerate(sorted(changes,key=lambda item:abs(item[-1]),reverse=True),1):
                    attribution.append([f'ResNet{m}',granularity,label,unit,rank,name,a/scale,b/scale,
                                        b/a if a else None,d/scale,100*d/net if net else None])
    table('差距归因',['模型','粒度','指标','单位','绝对差排名','执行算子','32768','65536',
                       '65536/32768','差值 65536−32768','占全网净差 %'],attribution)
    table('逐层明细',['模型','执行算子',*head],pair_rows(ops,online))
    fp=['infer_s','one_s','rss_layer','clean_sample_rss','pool_peak_B','pool_extra','hoist_workspace_max_B','prepared_digits_max_B','weight_matrix_B','bias_B','pt_operand_B','key_read_B','kernel_read_B','kernel_write_B','ct_in_B','ct_out_B']
    table('逐层存储搬运',['模型','执行算子',*head],pair_rows(ops,fp))
    table('自举分段',['模型','自举内部段',*head],pair_rows(phase,online))
    normalized=[]
    for m in (18,50):
        names=list(dict.fromkeys(name for model,_,name in phase if model==m))
        for key,label in [('one_bootstrap_s','1线程累计站点耗时 / 自举密文数'),('bootstrap_s','8线程累计站点耗时 / 自举密文数')]:
            values=[summary[m,n][key]/summary[m,n]['bootstrap'] for n in (32768,65536)]
            normalized.append([f'ResNet{m}','整次自举',label,'秒/密文',*compare(*values)])
        for name in ['整次自举']+names:
            for key in ('pt_mul','rot','ks','digits_applied','ntt','intt','butterfly','traffic','key_read_B'):
                _,label,unit,scale=metrics[key]
                values=[]
                for n in (32768,65536):
                    value=(sum(phase.get((m,n,s),C())[key] for s in names) if name=='整次自举'
                           else phase.get((m,n,name),C())[key])
                    values.append(value/(scale*summary[m,n]['bootstrap']))
                if any(values):normalized.append([f'ResNet{m}',name,label,unit+'/密文',*compare(*values)])
    table('每密文自举',['模型','自举内部段','指标','单位','32768','65536','65536/32768'],normalized)
    selected=['pt_mul','rot','conjugate','ct_mul','square','relin','rescale','ks','digits_applied','ntt','intt','butterfly','key_read_B','kernel_read_B','kernel_write_B']
    table('逐站自举',['模型','执行算子','自举内部段',*head],pair_rows(site,selected))
    ks=['ks','ks_normal','ks_hoisted','hoist_prepare','digits_prepared','digits_applied','key_read_B','base_extend_digit','base_reduce_component','rot','relin','ntt','intt']
    level_rows=[]
    for row in pair_rows(lvl,ks):
        model=int(row[0][6:]);level=row[1]
        active=level+1 if level>=0 else None
        avg=[]
        for N in [32768,65536]:
            v=lvl.get((model,N,level),C())
            avg.append(v['digits_applied']/v['ks'] if v['ks'] else None)
        level_rows.append([row[0],level if level>=0 else '未绑定',active,summary[model,32768]['p'],
                           summary[model,65536]['p'],*avg,*row[2:]])
    table('有效模数层级',['模型','实际 CKKS level','活跃 Q 个数','32768 P 个数','65536 P 个数',
                         '32768 实际 digit/切换','65536 实际 digit/切换',*head],level_rows)
    table('初始化及输入',['模型','准备阶段',*head],pair_rows(setup,[k for k in metrics if k not in ('pool_extra',)]+['pool_extra']))
    rows=[]
    for (m,n,stage),(a,b,note) in layouts.items():
        if n!=32768:continue
        for direction in ['输入','输出']:
            for label,unit,fun in [
                ('密文操作数','条',lambda v,n:v.packs),('物理可用槽总数','槽',lambda v,n:v.packs*n//2),
                ('逻辑特征位点等价数','个',lambda v,n:v.logical_values),
                ('逻辑占用率','%',lambda v,n:100*v.logical_values/(v.packs*n//2)),
                ('密文系数载荷','MiB',lambda v,n:16*n*(v.level+1)*v.packs/2**20)]:
                vals=[]
                for N in [32768,65536]:
                    av,bv,_=layouts[m,N,stage];v=av if direction=='输入' else bv
                    vals.append(fun(v,N))
                rows.append([f'ResNet{m}',stage,direction,v.domain,v.h,v.channels,v.side,v.level,label,unit,*compare(*vals),note])
    table('打包布局',['模型','执行算子','方向','表示','有效边长','通道数','填充边长','level','指标','单位','32768','65536','65536/32768','说明'],rows)
    with gzip.open(export/'层级原始计数.tsv.gz','wt',encoding='utf-8',newline='') as dst:
        dst.write('model\tN\tstage\tphase\tlevel\tmetric\tvalue\n')
        for m in (18,50):
            for n in (32768,65536):
                path=out/f'profile-r{m}-n{n}-t8/counters.tsv'
                with path.open() as f:
                    next(f)
                    for line in f:dst.write(f'{m}\t{n}\t'+line)
    (export/'运行清单.json').write_text(json.dumps(recs,indent=2,ensure_ascii=False)+'\n')
    return tables,summary

if __name__=='__main__':
    from workbook import workbook
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    args=p.parse_args()
    out=args.directory.resolve();export=out/'report';export.mkdir(exist_ok=True)
    t,s=tables(out,export)
    workbook(export,t,s)

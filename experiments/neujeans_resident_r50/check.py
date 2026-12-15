"""Independent accounting for resident NeuJeans. Only sizes/IDs/observations are exported."""
import csv,json,math,sys,re,hashlib
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parents[2]
def tsv(f):
    with open(f,encoding='utf8') as h:yield from csv.DictReader(h,delimiter='\t')
def writecsv(f,header,rows):
    with open(f,'w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h);w.writerow(header);w.writerows(rows)
def typed(f,cols):
    for x in tsv(f):
        for c in cols.split():x[c]=int(x[c])
        yield x
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as fd:
        for b in iter(lambda:fd.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def syscall_lines(buf):
    pending={}
    for row in buf:
        if '<unfinished ...>' in row:
            tid=row.split()[0]
            assert tid not in pending
            pending[tid]=row.split(' <unfinished ...>')[0].rstrip()
            continue
        if ' resumed>' in row:
            tid=row.split()[0]
            prefix=pending.pop(tid)
            suffix=row.split(' resumed>',1)[1]
            row=prefix+(' ' if prefix.endswith(',') else '')+suffix
        yield row
    assert not pending
def trace(f,allow_cpu_query=False):
    began=ended=0; unexpected=[];anon=0;marks=[];pending={};sysfs=0
    with open(f) as buf:
        for line in syscall_lines(buf):
            if 'PR_SET_NAME, "NJR_BEGIN"' in line:began+=1;continue
            if 'PR_SET_NAME, "NJR_END"' in line:ended+=1;continue
            if not began or ended:continue
            if allow_cpu_query:
                match=re.fullmatch(r'(\d+)\s+\S+\s+openat\(AT_FDCWD, "/sys/devices/system/cpu/online", O_RDONLY\|O_CLOEXEC\)\s+= (\d+)',line.strip())
                if match:
                    assert match[1] not in pending
                    pending[match[1]]=int(match[2]);continue
                match=re.fullmatch(r'(\d+)\s+\S+\s+read\((0x[0-9a-f]+), 0x[0-9a-f]+, 0x400\)\s+= 0x5',line.strip())
                if match and pending.get(match[1])==int(match[2],16):
                    pending.pop(match[1]);sysfs+=1;continue
            if 'prctl(PR_SET_NAME, "nj_' in line:
                marks.append((int(line.split('"nj_')[1].split('"')[0]),float(line.split()[1])))
                continue
            if 'mmap(' in line and 'MAP_ANONYMOUS' in line:anon+=1;continue
            if '<... mmap resumed>' in line or '<... prctl resumed>' in line or ' --- SIG' in line:continue
            unexpected.append(line[:170])
    assert began==ended==1 and marks,(began,ended)
    if unexpected:print('Inspect I/O',len(unexpected),unexpected[:4])
    assert not pending
    return marks,anon,unexpected,sysfs
def splitname(s):
    return s.split('/')[0]
def reference(case,n):
    # Never compare P2 counters against a historical BV run.
    label=f'profile-r50-n{n}-t8'
    ref=case.parent/'reference-full'/label
    if not ref.exists():
        ref=case.parent/'reference'/label
    if n==65536 and not ref.exists():
        ref=root/'test-results/neujeans-data-full-20261210'/label
    status=json.loads((ref/'result.json').read_text())
    p_count=2 if n==32768 else 5
    assert (status['model'],status['N'],status['Q'],status['P'])==(50,n,20,p_count)
    assert status['state']=='passed' and status['kind']=='profile'
    assert status['threads']==8 and status['image']==0 and status['packs']==(766 if n==32768 else 383)
    p=ref/'counters.tsv'
    metrics={'ks_normal','ks_hoisted','rot_direct','rot_batch','encap','relin','conjugate','digits_applied','key_read_B'}
    ref,mat,raw=Counter(),Counter(),Counter()
    for r in tsv(p):
        stage,phase,k,level,v=r['stage'],r['phase'],r['metric'],int(r['level']),int(r['value'])
        raw[k]+=v
        if k in metrics and v:ref[stage,phase,level,k]+=v
        if k in {'weight_matrix_B','bias_B'}:mat[stage,k]+=v
    return ref,mat,raw,p
def source_metrics(data):
    got=Counter()
    for x in data:
        s,l=x['stage'],x['level']
        ph=x['phase'] if ' bootstrap ' in s else 'operator'
        if ph=='activation.real':ph='real_output'
        def inc(k,v=1):got[s,ph,l,k]+=v
        inc('key_read_B',x['read_B'])
        if x['key']=='LOW':
            inc('encap');continue
        inc('digits_applied',x['digits'])
        inc('ks_hoisted' if x['op']=='hoisted' else 'ks_normal')
        if x['key'].startswith('ROT'):inc('rot_batch' if x['op']=='hoisted' else 'rot_direct')
        if x['key']=='CONJ':inc('conjugate')
        if x['key']=='RLK':inc('relin')
    return got
def measure(case,allow_cpu_query=False):
    info=json.loads((case/'result.json').read_text());n=info['N'];q=info['Q'];p=2 if n==32768 else 5
    assert info['model']=='ResNet50' and info['allocator_arenas']==384
    assert n in [32768,65536] and q==20 and info['image']==0 and info['nthreads']==8
    assert info['returncode']==0 and info['state']=='completed'
    ms=list(typed(case/'plaintexts.tsv','level diag bytes capacity_B uses'))
    keys={k['key']:k for k in typed(case/'keys.tsv','step elt digits full_B')}
    all_events=list(typed(case/'calls.tsv','idx us pack level Q P digits mask Q_polys P_polys full_B read_B'))
    online=[r for r in all_events if r['period']=='online' and r['op']!='adapter_copy']
    copies=[r for r in all_events if r['op']=='adapter_copy']
    online_copies=[r for r in copies if r['period']=='online']
    prime_copies=[r for r in copies if r['period']=='priming']
    use=list(typed(case/'uses.tsv','uses bytes'))
    stages=list(typed(case/'stages.tsv','idx us maxrss_KiB minflt majflt'))
    before=next(typed(case/'checks_ready.tsv','encodes pt_objects keys'))
    after=next(typed(case/'checks.tsv','encodes pt_objects keys'))
    assert all((int(data['N']),int(data['Q']),int(data['P']))==(n,q,p) for data in (before,after))
    assert [r['idx'] for r in all_events]==list(range(1,len(all_events)+1))
    assert all(before[c]==after[c] for c in ['encodes','pt_objects','keys'])
    assert len(ms)==before['pt_objects'] and len(keys)==before['keys']
    for f in ['plaintexts','keys']:
        import itertools
        for a,b in itertools.zip_longest(tsv(case/(f+'_ready.tsv')),tsv(case/(f+'.tsv'))):
            assert a and b
            a.pop('uses',None);b.pop('uses',None)
            assert a==b
    assert all(e['us']<=f['us'] for e,f in zip(all_events,all_events[1:]))
    # Elt-to-step mapping is checked independently for both 3 and 5 generators below.
    rots=[x for x in keys.values() if x['kind']=='rotation']
    base=next(k['elt'] for k in rots if k['step']==1)
    assert all(pow(base,k['step'],2*n)==k['elt'] for k in rots)
    assert keys['CONJ']['elt']==2*n-1
    mains={'rotation','conjugate','gadget','relin','return'}
    k_main={k:v for k,v in keys.items() if v['kind'] in mains}
    for k,v in k_main.items():
        digits=23 if k=='LOW' else math.ceil(q/p)
        assert v['digits']==digits
        assert v['full_B']==16*n*digits*(1 if k=='LOW' else q+p)
    for x in online:
        v=k_main[x['key']]
        assert 0<=x['level']<q and x['Q']==x['level']+1 and x['full_B']==v['full_B']
        if x['key']=='LOW':
            assert x['level']==x['P']==0 and x['op']=='gadget';d=23
        else:
            assert x['P']==p and x['op'] in ('standard','hoisted');d=math.ceil(x['Q']/p)
        assert x['mask']==(1<<d)-1 and x['digits']==d
        assert x['Q_polys']==2*d*x['Q'] and x['P_polys']==2*d*x['P']
        assert x['read_B']==16*n*d*(x['Q']+x['P'])<=v['full_B']
    types=Counter(x['key'] for x in online)
    counts=Counter(x['period'] for x in all_events if x['op']!='adapter_copy')
    packs=766 if n==32768 else 383
    assert len(copies)==len(online_copies)+len(prime_copies)
    assert len(online_copies)==(packs if p==1 else 0) and len(prime_copies)==(49 if p==1 else 0)
    back={(x['period'],x['stage'],x['pack']):x for x in all_events if x['key']=='BACK' and x['op']=='standard'}
    assert len(back)==packs+49
    assert len({(x['period'],x['stage'],x['pack']) for x in copies})==len(copies)
    for c in copies:
        target=back[c['period'],c['stage'],c['pack']]
        assert c['idx']<target['idx'] and c['key']=='BACK' and c['read_B']==c['full_B']
        assert all(c[k]==target[k] for k in ['phase','level','Q','P','digits','mask','Q_polys','P_polys','read_B','full_B'])
    assert types['LOW']==types['BACK']==packs and types['CONJ']==2*packs and types['RLK']==29*packs
    inputs=[x for x in all_events if x['op']=='encrypt' and x['period']=='input']
    warmup=[x for x in all_events if x['op']=='encrypt' and x['period']=='priming']
    assert len(inputs)==(12 if n==32768 else 8) and len(warmup)==(49 if p==1 else 0)
    assert all(x['key']=='PK' and x['Q']==1 and x['P']==0 and x['read_B']==16*n for x in warmup)
    assert len(set(x['stage']for x in warmup))==len(warmup)
    assert before['encodes']==len(ms)+len(inputs)
    assert sorted(x['pack'] for x in inputs)==list(range(len(inputs)))
    assert all(x['period']=='input' and x['Q']==4 and x['P']==0 and x['read_B']==16*n*4 for x in inputs)
    assert sum(x['key']=='SK' and x['op']=='decrypt' for x in all_events)==1
    bypack=defaultdict(Counter)
    for x in online:
        if ' bootstrap ' in x['stage']:bypack[x['stage'],x['pack']][x['key']]+=1
    assert len(bypack)==packs and all(y['BACK']==y['LOW']==1 and y['RLK']==29 and y['CONJ']==2 for y in bypack.values())
    pt=Counter();ptuse=Counter();mat=Counter();cnt=Counter()
    assert len(ms)==len(set((m['name'],m['diag']) for m in ms))
    for m in ms:
        assert m['bytes']==8*n*(m['level']+1)<=m['capacity_B']
        pt[m['kind']]+=m['bytes'];cnt[m['kind']]+=1;ptuse[m['name']]+=m['uses']
        if m['kind']=='poly':continue
        name=splitname(m['name']) if m['kind'] in ['fused','conv_bias'] else 'setup.weights_matrices'
        mat[name,'bias_B' if 'bias' in m['kind'] else 'weight_matrix_B']+=m['bytes']
    assert len({splitname(m['name']) for m in ms if m['kind']=='fused'})==65
    checked=Counter()
    for x in use:checked[x['name']]+=x['uses']
    assert checked==ptuse and sum(x['bytes'] for x in use)==sum(m['bytes']*m['uses'] for m in ms)
    issues=[]
    if q==20:
        old,oldmat,raw,src=reference(case,n)
        required={'raw_weights','folded_weights','input_pixels','ct_copy'}
        missing=required-raw.keys()
        if missing:
            raise ValueError(f"{src} lacks {sorted(missing)}. Build the full byte counters with make_audit.py.")
        # to_main always copies the input ciphertext. BV also copies BACK once.
        old_copies=Counter()
        for r in tsv(src):
            if r['phase']=='to_main' and r['metric']=='ct_copy': old_copies[r['stage']]+=int(r['value'])
        assert len(old_copies)==49
        parts=Counter(x['stage'] for x in online if x['key']=='BACK')
        copy_B=Counter()
        for x in online_copies:copy_B[x['stage']]+=x['read_B']
        assert old_copies==Counter({k:c*16*n*q+copy_B[k] for k,c in parts.items()})
        got=source_metrics(online)
        checks=[]
        for a,b in [(old,got),(oldmat,mat)]:
            for k in sorted(a.keys()|b.keys()):
                k2=k if len(k)==4 else (k[0],'matrix',-1,k[1])
                line=[*k2,a[k],b[k],b[k]-a[k]]
                checks.append(line)
                if b[k]!=a[k]:issues.append(line)
        writecsv(case/'comparison.csv',['stage','phase','level','metric','baseline','resident','difference'],checks)
        print('baseline:',len(checks),'mismatch',len(issues),issues[:3])
        assert sum(v['full_B'] for v in k_main.values())==sum(raw[k] for k in ['galois_key_B','relin_key_B','return_key_B','encap_key_B'])
        info['matched']=len(checks)-len(issues);info['reference_lines']=len(checks);info['ref_sha256']=sha(src)
    marks,anon,unexpected,sysfs=trace(case/'io.trace',allow_cpu_query)
    start=next(b for b in stages if b['stage']=='online_start')
    end=next(b for b in stages if b['stage']=='online_end')
    assert marks[0][0]==start['idx'] and marks[-1][0]==end['idx']
    samples=list(csv.DictReader(open(case/'rss.csv')))
    live=[s for s in samples if s['period']=='online']
    io={k:info['exit']['io'][k]-v for k,v in info['entry']['io'].items()}
    # One byte releases the launch barrier. DONE <pid> and newline go to the parent pipe after NJR_END.
    control=(1,len(f"DONE {info['pid']}\n"))
    print('IO delta',io,'ctrl',control)
    swap=max(int(s['VmSwap']) for s in live)
    print('misses',end['majflt']-start['majflt'],'swap',swap,'anonymous mmaps',anon)
    print('key uses',len(online),'total B',sum(x['read_B'] for x in online),'periods',counts)
    print('plaintexts',pt,'dormant',Counter(x['kind'] for x in ms if not x['uses']))
    assert not unexpected and not issues and io['read_bytes']==io['write_bytes']==0 and swap==0
    assert (io['rchar']-5*sysfs,io['wchar'])==control and io['syscr']==1+sysfs and io['syscw']==1
    assert start['majflt']==end['majflt']
    assert info['reset_hwm'] is True
    rfile=next(case.glob('resnet50_*.log'));txt=rfile.read_text()
    assert f'model=resnet50_neujeans_q20 N={n} q_count=20 p_count={p}' in txt
    assert f'sites=49 pack_calls={packs}' in txt
    label=int(re.search(r'^image=0 label=(\d+)',txt,re.M)[1])
    ct,plain=([float(x) for x in re.search('^'+nm+r': (.+)$',txt,re.M)[1].split()] for nm in ('final_logits','plain_logits'))
    assert 'run_done' in txt and len(ct)==len(plain)==1000 and all(math.isfinite(v) for v in ct+plain)
    top=ct.index(max(ct));err=max(abs(x-y) for x,y in zip(ct,plain))
    assert top==plain.index(max(plain)) and err<.01
    ref_log=next((src.parent/'traces').glob('resnet50_*.log')).read_text()
    # Validate the actual chains as well as counts, including the 46-bit P2 basis.
    def chain(log,t):
        return [int(a) for a in re.search('^'+t+r': (.+)$',log,re.M)[1].split()]
    qs,ps=chain(txt,'Q'),chain(txt,'P')
    assert qs==chain(ref_log,'Q') and ps==chain(ref_log,'P')
    assert [v.bit_length() for v in qs]==[43,34,34,34]+[40]*15+[44]
    assert [v.bit_length() for v in ps]==([46,46] if n==32768 else [51]*5)
    assert f'top_dnum={math.ceil(q/p)} ' in txt and 'key_switch=HYBRID' in txt
    ref_plain=list(map(float,re.search(r'^plain_logits: (.+)$',ref_log,re.M)[1].split()))
    assert plain==ref_plain and len(ref_plain)==1000
    assert top==int(re.search('encrypted_pred=(\\d+)',ref_log)[1])
    summary=dict(q=q,p=p,n=n,p_primes=ps,q_primes=qs,variant='HYBRID',io_delta=io,nr_mmaps=anon,sysfs_reads=sysfs,marks=len(marks),major_faults=end['majflt']-start['majflt'],swap_kib=swap,
                 label=label,encodes_before=before['encodes'],encodes_after=after['encodes'],online_encodes=after['encodes']-before['encodes'],
                 syscall_unexpected=len(unexpected),trace_sha256=sha(case/'io.trace'),entry_objects=before['pt_objects'],post_objects=after['pt_objects'],
                 top=top,error=err,packs=packs,periods=counts,pt=pt,pt_counts=cnt,inventory=len(k_main),keys_used=len(types),entry_kib=info['entry']['status']['VmRSS'],
                 entry_smaps_kib=info['entry']['smaps']['Rss'],peak_kib=info['exit']['status']['VmHWM'],sample_peak_kib=max(int(r['VmRSS']) for r in live),
                 preload_peak_kib=info['preload']['status']['VmHWM'],exit_kib=info['exit']['status']['VmRSS'],nr_samples=len(live),
                 dur_s=(end['us']-start['us'])/1e6,matched=info.get('matched'),comparisons=info.get('reference_lines'),ref_sha256=info.get('ref_sha256'),
                 key_B=sum(k['full_B'] for k in k_main.values()),reads=sum(x['read_B'] for x in online),
                 digits=sum(x['digits'] for x in online),polyreads=sum(x['Q_polys']+x['P_polys'] for x in online),
                 distinct_B=sum(max((x['read_B'] for x in online if x['key']==k),default=0) for k in k_main),
                 copies=len(online_copies),copy_B=sum(x['read_B'] for x in online_copies),prime_copies=len(prime_copies),
                 prime_copy_B=sum(x['read_B'] for x in prime_copies),copy_checks=len(old_copies),plain_match=len(ref_plain))
    summary['reads_incl_copy']=summary['reads']+summary['copy_B']
    (case/'verified.json').write_text(json.dumps(summary,indent=2))
    print('VERIFIED',case)
    return summary
if __name__=='__main__':
    for arg in sys.argv[1:]:measure(Path(arg))

"""Verify the actual P2 and P5 digit and key-copy probes on the upstream N=1024 fixture."""
import os,sys,subprocess,json
from pathlib import Path
from collections import Counter
from check import typed,sha
build=Path(sys.argv[1]).resolve()
exe=build/'app/resnet50_neujeans_q20_test'
for p in [2,5]:
    root=build.parent/('fixture_p'+str(p));root.mkdir(exist_ok=True)
    env=dict(os.environ,RESNET50_RESULT_DIR=str(root),OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='384')
    subprocess.run([str(exe),str(p)],check=True,env=env)
    keys={k['key']:k for k in typed(root/'keys_fixture.tsv','step elt digits full_B')}
    calls=list(typed(root/'calls_fixture.tsv','idx us level Q P digits mask Q_polys P_polys full_B read_B'))
    types=Counter()
    for x in calls:
        key=x['key']
        if key in ('SK','PK','SK_tmp'):continue
        v=keys[key]
        full=23 if key=='LOW' else (20+p-1)//p
        assert v['digits']==full and v['full_B']==16*1024*full*(1 if key=='LOW' else 20+p)
        q=x['Q'];d=23 if key=='LOW' else (q+p-1)//p
        assert x['P']==(0 if key=='LOW' else p)
        assert x['digits']==d and x['Q_polys']==2*q*d and x['P_polys']==2*x['P']*d
        assert x['read_B']==(x['P']+q)*16*1024*d<=v['full_B']
        types[x['op'] if key!='BACK' or x['op']=='adapter_copy' else 'BACK']+=1
    assert min(types[k]for k in ['standard','hoisted','gadget','BACK'])>0
    assert types['adapter_copy']==(types['BACK'] if p==1 else 0)
    assert types['gadget']==types['BACK']
    (root/'validation.json').write_text(json.dumps(dict(sha256_exe=sha(exe),P=p,counts=types),indent=2))
    print('KEY_PROBE_FIXTURE_PASS P',p,types)

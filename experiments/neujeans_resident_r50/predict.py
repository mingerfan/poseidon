"""Independent HE call prediction from packed shapes, encoded diagonal indices and D31 schedule.
Uses the pre-inference inventory only. No run events / previous counters in the prediction.
"""
from pathlib import Path
from collections import Counter,defaultdict
import math,sys,csv,json
from check import typed,writecsv,reference,source_metrics
def ceildiv(x,y):return (x+y-1)//y
def bsgs(diags,slots,log_ratio,override=None):
    def steps(b):
        return {d%b for d in diags},{(d//b)*b for d in diags}
    block=slots
    while block>1:
        baby,giant=steps(block)
        a=len(giant)-1;b=(len(baby)-1)*(1<<log_ratio)
        if a==b and a!=0:break
        if a>b:
            block*=2
            break
        block//=2
    baby,giant=steps(override or block)
    return baby-{0},giant-{0}
def predict(case,plan_only=False):
    k=next(typed(case/'checks_ready.tsv','N Q P'))
    n,q,p=k['N'],k['Q'],k['P']
    slots=n//2
    ms=list(typed(case/'plaintexts_ready.tsv','level diag bytes'))
    matrices=defaultdict(set)
    for m in ms:
        if m['kind']!='poly':matrices[m['name']].add(m['diag'])
    inventory={r['key']:r for r in typed(case/'keys_ready.tsv','step elt digits full_B')}
    pred=Counter();pt_uses=Counter()
    def emit(s,f,l,key,op,count=1):
        if not count:return
        assert key in inventory,(s,f,l,key)
        pred[s,f,l,key,op]+=count
    def rotate(s,ph,level,ids,nr,hoist):
        for step in ids:
            if step:emit(s,ph,level,'ROT_'+str(step),'hoisted' if hoist else 'standard',nr)
    def transform(stage,phase,name,level,times):
        assert matrices[name],name
        pt_uses[stage,name]+=len(matrices[name])*times
        babies,giants=bsgs(matrices[name],slots,2 if name.startswith('C2S') else 1,64 if name.startswith('head') else None)
        rotate(stage,phase,level,babies,times,True);rotate(stage,phase,level,giants,times,False)
    def cap(h):return slots//(1<<h.bit_length())**2
    def prefix(stage,h,ci,mode,extra=1,width=3):
        counts=Counter(min(cap(h),ci-i) for i in range(0,ci,cap(h)))
        lanes=2 if mode=='stride2' and width>1 else 1
        for count,npack in counts.items():
            for j in range(lanes):
                key=f'.H{h}.C{count}.{mode}.lane{j}'
                transform(stage,'vertical','axis_Y'+key,3,extra*npack)
                transform(stage,'horizontal','axis_X'+key,2,extra*npack*lanes)
    def channel(stage,h0,h1,ci,co,lanes):
        # All source packs pay the baby rotations, even for structurally sparse outputs.
        capacity=cap(h1);b=1
        while b*b<capacity:b*=2
        stride=slots//capacity
        nip=ceildiv(ci,cap(h0))
        rotate(stage,'channel_baby',1,range(stride,stride*b,stride),nip*lanes,True)
        for op in range(ceildiv(co,capacity)):
            giants=set()
            for ip in range(nip):
                for lane in range(lanes):
                    name=f'{stage}/out{op}/in{ip}/lane{lane}'
                    if name in matrices:
                        pt_uses[stage,name]+=len(matrices[name])
                        giants|={(d//(stride*b))*(stride*b) for d in matrices[name]}
            pt_uses[stage,f'{stage}/out{op}/bias']+=1
            rotate(stage,'channel_giant',1,giants,1,False)
    def bootstrap(name,h,co):
        stage=f'{name} bootstrap L0->L{q-1}->L3'
        calls=ceildiv(co,cap(h))
        emit(stage,'to_ephemeral',0,'LOW','gadget',calls)
        emit(stage,'to_main',q-1,'BACK','standard',calls)
        for k2 in range(1,q-16):
            transform(stage,f'C2S.{k2}',f'C2S.{k2}',q-k2,calls)
        emit(stage,'C2S.real',16,'CONJ','standard',calls)
        emit(stage,'activation.real',3,'CONJ','standard',calls)
        # D31 powers and merge tree per pack. Tested against every level, not just aggregate.
        for ph,level in [('D31.carrier',16),('D31.harmonic',8)]:
            for drop,mult in enumerate([1,3,5,2,2]):emit(stage,ph,level-drop,'RLK','standard',calls*mult)
        for j in range(3):emit(stage,'square.'+str(1+j),11-j,'RLK','standard',calls)
    stem='stem.conv+S2C L3->L0'
    prefix(stem,112,3,'direct',4);channel(stem,112,112,3,64,4);bootstrap('stem.relu1',112,64)
    h=112;ci=64
    for layer in range(1,5):
        mid=64<<(layer-1);co=4*mid
        for block in range([3,4,6,3][layer-1]):
            name=f'layer{layer}.block{block}'
            first=block==0 and layer==1
            down=block==0 and layer>1
            front='avg' if first else 'direct'
            middle='stride2' if down else 'direct'
            hm=h//2 if first else h
            hp=h if block else h//2
            prefix(name+'.shared_prefix L3->L1',h,ci,front,width=1)
            channel(name+'.conv1_S2K L1->L0',h,hm,ci,mid,1)
            if down:prefix(name+'.shortcut L3->L0',h,ci,'stride2',width=1)
            channel(name+'.shortcut L3->L0',h,hp,ci,co,1)
            bootstrap(name+'.relu1',hm,mid)
            e=name+'.conv2+S2C L3->L0'
            prefix(e,hm,mid,middle)
            channel(e,hm,hp,mid,mid,4 if down else 1)
            bootstrap(name+'.relu2',hp,mid)
            e=name+'.conv3+S2C L3->L0'
            prefix(e,hp,mid,'direct',width=1)
            channel(e,hp,hp,mid,co,1)
            bootstrap(name+'.relu3',hp,co)
            h=hp;ci=co
    hd='head average/compact L3->L2 FC L2->L1'
    for i in range(ceildiv(2048,cap(7))):
        rotate(hd,'average_X',3,range(8,56,8),1,False)
        rotate(hd,'average_Y',3,range(1,7),1,False)
        transform(hd,'compact','head.compact.'+str(i),3,1)
    transform(hd,'classifier','head.fc',2,1);pt_uses[hd,'head.bias']+=1
    def one(k):
        s,f,l,key,op=k
        return 23*16*n if key=='LOW' else 16*n*ceildiv(l+1,p)*(l+1+p)
    total=sum(one(k)*v for k,v in pred.items())
    print(case.name,'expected',sum(pred.values()),'HE calls',total,'B',len(pred),'key groups',len(pt_uses),'matrix uses groups')
    if plan_only:
        return pred,pt_uses
    if q==20:
        old,_,_,_=reference(case,n)
        assert total==sum(v for k,v in old.items() if k[3]=='key_read_B')
        assert sum(pred.values())==sum(v for k,v in old.items() if k[3] in {'ks_normal','ks_hoisted','encap'})
    if (case/'calls.tsv').exists():
        actual=Counter()
        for x in typed(case/'calls.tsv','level'):
            if x['period']=='online' and x['op']!='adapter_copy':
                actual[x['stage'],x['phase'],x['level'],x['key'],x['op']]+=1
        got=Counter()
        for x in typed(case/'uses.tsv','uses'):
            if not x['name'].startswith('prime.'):got[x['stage'],x['name']]+=x['uses']
        writecsv(case/'prediction.csv',['stage','phase','level','key','op','predicted','observed','diff','read_B_per_call'],
             ([*k,pred[k],actual[k],actual[k]-pred[k],one(k)] for k in sorted(pred.keys()|actual.keys())))
        assert pred==actual,((pred-actual).most_common(5),(actual-pred).most_common(5))
        assert pt_uses==got,((pt_uses-got).most_common(5),(got-pt_uses).most_common(5))
        print('all matched')
    return pred,pt_uses
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',type=Path,nargs='+')
    parser.add_argument('--plan-only',action='store_true',help='Predict from the ready inventory before counters are available.')
    args=parser.parse_args()
    for case in args.cases:predict(case,plan_only=args.plan_only)

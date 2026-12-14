"""Logical tensor shapes and physical CKKS pack interfaces of the production graph."""
from dataclasses import dataclass
from math import ceil

@dataclass(frozen=True)
class View:
    h: int
    channels: int
    packs: int
    level: int
    logical_values: int
    domain: str
    side: int=0

def network(model, n):
    slots=n//2
    def spatial(h,c,level=3,lanes=1):
        side=1<<h.bit_length()
        return View(h,c,lanes*ceil(c/(slots//side**2)),level,h*h*c*lanes,"空间",side)
    def prep(a,h,lanes=1):
        return View(h,a.channels,a.packs*lanes,1,h*h*a.channels*lanes,"变换后分量",1<<h.bit_length())
    layers={}
    def put(name,src,dst,macs=0,detail=""):
        assert name not in layers
        layers[name]=(src,dst,macs,detail)
    src=spatial(112,3,3,4)
    tmp=spatial(112,64,0)
    put("stem.conv+S2C L3->L0",src,tmp,112**2*3*64*49,"输入为四个 RGB 奇偶子网格")
    def activate(name,inp):
        new=spatial(inp.h,inp.channels)
        put(name+" bootstrap L0->L19->L3",inp,new)
        return new
    x=activate("stem.relu1",tmp)
    for stage,blocks in enumerate([2,2,2,2] if model==18 else [3,4,6,3]):
        mid=64<<stage
        co=mid if model==18 else 4*mid
        for i in range(blocks):
            tag=f"layer{stage+1}.block{i}"
            first=stage==i==0
            down=stage>0 and i==0
            proj=i==0 and (model==50 or stage>0)
            a=x
            h1=a.h//2 if first or (model==18 and down) else a.h
            h2=h1//2 if model==50 and down else h1
            front=prep(a,h1,4 if model==18 and down else 1)
            put(tag+".shared_prefix L3->L1",a,front,detail="主路与匹配捷径复用，计一次")
            one=spatial(h1,mid,0)
            put(tag+".conv1_S2K L1->L0",front,one,h1*h1*a.channels*mid*(9 if model==18 else 1))
            # A shared stride-2 prefix contains four lanes for a 3x3 main
            # convolution. The 1x1 shortcut references only lane zero.
            shared=not (model==50 and down)
            skipin=prep(a,h1,1) if shared else a
            skip=spatial(h2,co,0)
            put(tag+".shortcut L3->L0",skipin,skip,h2*h2*a.channels*co if proj else 0,
                ("复用前缀，读所需 lane" if shared else "独立步长 2 前缀")+"；"+("投影" if proj else "恒等卷积"))
            one=activate(tag+".relu1",one)
            two=spatial(h2,mid if model==50 else co,0)
            put(tag+".conv2+S2C L3->L0",one,two,h2*h2*mid*two.channels*9)
            if model==50:
                two=activate(tag+".relu2",two)
                last=spatial(h2,co,0)
                put(tag+".conv3+S2C L3->L0",two,last,h2*h2*mid*co)
            else:
                last=two
            both=View(last.h,last.channels,2*last.packs,0,2*last.logical_values,"主路和残差两份",last.side)
            put(tag+".add L0",both,last)
            x=activate(tag+(".output_relu" if model==18 else ".relu3"),last)
    head=View(1,1000,1,1,1000,"logits")
    put("head average/compact L3->L2 FC L2->L1",x,head,x.channels*1000)
    return layers

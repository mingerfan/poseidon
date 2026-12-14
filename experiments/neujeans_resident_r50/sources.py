"""Fingerprint model inputs, compare isolated source trees, and archive only checksums."""
import csv,json,sys,subprocess
from pathlib import Path
from check import root,sha,writecsv

def inventory():
    tr=root/'Trident'
    files={}
    def add(k,path):
        assert path.is_file()
        files[str(path.relative_to(root))]=(k,path.stat().st_size,sha(path))
    w=sorted((tr/'resnet50/pretrained_parameters/resnet50_imagenet').glob('*.txt'))
    assert len(w)==267
    for f in w:add('模型权重与 BN',f)
    for name in ['test_label.txt','test_values.txt']:add('输入数据文件',tr/'resnet50/testFile'/name)
    profiles=tr/'resnet50_868/functional_profiles/selected'
    for f in sorted(profiles.glob('*.txt')):add('D31 配置与站点系数',f)
    add('D31 载波',tr/'resnet20/functional_params/carrier_k12_d31.txt')
    assert len(files)==320
    return files

def gather(out,first=False):
    out=Path(out).resolve();out.mkdir(exist_ok=True,parents=True)
    data=inventory()
    base=out/'inputs.json'
    if first:
        if base.exists():assert json.loads(base.read_text())=={k:list(v)for k,v in data.items()}
        else:base.write_text(json.dumps(data,indent=2,ensure_ascii=False))
        print('MODEL_INPUTS',len(data),sha(base));return
    assert json.loads(base.read_text())=={k:list(v)for k,v in data.items()}
    dest=out/'records';dest.mkdir(exist_ok=True)
    writecsv(dest/'数据来源指纹.csv',['项目相对路径','用途','源文件_B','SHA256'],([nm,*v] for nm,v in sorted(data.items())))
    versions=[]
    for mode,path in [('追踪',out/'build'),('独立内存',out/'lean/build')]:
        items=json.loads((path/'sha256.json').read_text())
        actual={}
        for path_s,sig in items.items():
            f=Path(path_s)
            try:rel=f.relative_to(root)
            except ValueError:continue
            if rel.parts[0] in ('src','Trident'):
                actual[str(rel)]=sig
            else:
                assert f.is_file() and sha(f)==sig,(mode,str(rel))
        versions.append(actual)
    assert versions[0]==versions[1] and len(versions[0])>100
    writecsv(dest/'编译源码指纹.csv',['项目相对路径','追踪版构建时原文件_SHA256','独立内存版构建时原文件_SHA256'],([nm,v,versions[1][nm]]for nm,v in sorted(versions[0].items())))
    print('SOURCE_IDENTITIES_PASS',len(versions[0]),len(data))

if __name__=='__main__':gather(sys.argv[1],'--before' in sys.argv)

"""Build isolated full-network variants. Only links to read-only dependencies/data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,shutil,shlex,subprocess as sp,json,hashlib,os
from core import instrument_core
here=Path(__file__).resolve().parent
root=here.parents[1]
work=Path(sys.argv[1]).resolve()
part=sys.argv[2] if len(sys.argv)>2 else 'all'
assert part in ['core','app','all','prepare']
work.mkdir(exist_ok=True,parents=True)
tree=work/'source';lib=work/'core';app=work/'app';original=root/'build-cpu-hoist'
for p in [tree,lib,tree/'Trident']:p.mkdir(exist_ok=True)
def link(dest,source):
    if not dest.exists():dest.symlink_to(source)
link(tree/'third_party',root/'third_party')
link(lib/'poseidon',original/'poseidon')
def run(cmd,cwd=work):sp.run(cmd,cwd=cwd,check=True)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if part!='app':
    shutil.copytree(root/'src',tree/'src',dirs_exist_ok=True)
    instrument_core(tree)
    entries=[e for e in json.loads((original/'compile_commands.json').read_text()) if 'poseidon_shared.dir/' in e['output']]
    def compile_one(e):
        src=tree/Path(e['file']).relative_to(root); dest=lib/e['output']
        dest.parent.mkdir(exist_ok=True,parents=True)
        cmd=shlex.split(e['command'])
        cmd[cmd.index('-o')+1]=str(dest);cmd[cmd.index('-c')+1]=str(src)
        cmd=[x.replace(f'-I{root}/src',f'-I{tree}/src') for x in cmd]
        if src.suffix!='.c':cmd[1:1]=['-include',str(here/'audit.hpp')]
        if part=='prepare':return
        print(src.name,flush=True)
        run(cmd,original)
    with ThreadPoolExecutor(max_workers=int(os.environ.get('NJR_BUILD_JOBS',5))) as pool:list(pool.map(compile_one,entries))
    if part!='prepare':
        run(['c++','-std=c++20','-pthread','-O3','-fPIC','-c',str(here/'audit.cpp'),'-o',str(lib/'audit.o')])
        run(shlex.split((original/'CMakeFiles/poseidon_shared.dir/link.txt').read_text())+['audit.o'],lib)
    print('core ready',flush=True)
if part!='core':
    from model import instrument_model
    tr=tree/'Trident'
    for name in ['resnet20','resnet18_859','resnet50_868','resnet18_l3','resnet50_l3','resnet_neujeans_q19']:
        target=tr/name;target.mkdir(exist_ok=True)
        for f in (root/'Trident'/name).iterdir():
            dest=target/f.name
            if f.is_file() and (f.suffix in ('.h','.cpp','.hpp') or f.name=='CMakeLists.txt'):
                if dest.is_symlink():raise RuntimeError(dest)
                shutil.copy2(f,dest)
            else:link(dest,f)
    link(tr/'resnet50',root/'Trident/resnet50')
    instrument_model(tree)
    if part=='prepare':sys.exit(0)
    run(['cmake','-S',str(tr/'resnet_neujeans_q19'),'-B',str(app),'-DCMAKE_BUILD_TYPE=Release',
        f'-DPOSEIDON_SOURCE_DIR={tree}',f'-DPOSEIDON_BINARY_DIR={lib}',f'-DCMAKE_CXX_FLAGS=-include {here}/audit.hpp'])
    targets=[f'resnet50_neujeans_q20_{tag}' for tag in ['n32768','n65536','test']]
    run(['cmake','--build',str(app),'-j'+os.environ.get('NJR_BUILD_JOBS','5'),'--target',*targets])
    files=[lib/'libposeidon_shared.so',*(app/t for t in targets),*(here/f for f in ['core.py','model.py','build.py','audit.cpp','audit.hpp'])]
    manifest={str(p):digest(p) for p in files}
    for p in sorted(tree.rglob('*')):
        if p.is_symlink() or not p.is_file() or p.suffix not in ['.h','.cpp','.c','.hpp','.txt']:continue
        manifest[str(p)]=digest(p)
        src=root/p.relative_to(tree)
        if src.exists():manifest[str(src)]=digest(src)
    (work/'sha256.json').write_text(json.dumps(manifest,indent=2))

"""Build an isolated diagnostic copy with the Release CPU flags of the timed library."""
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from instrument import instrument

here=Path(__file__).resolve().parent
root=here.parents[1]
work=Path(sys.argv[1]).resolve()
work.mkdir(parents=True,exist_ok=True)
tree=work/"source";lib=work/"core";app=work/"app";original=root/"build-cpu-hoist"
tree.mkdir(exist_ok=True);lib.mkdir(exist_ok=True)
shutil.copytree(root/'src',tree/'src',dirs_exist_ok=True)
def link(path,target):
    if not path.exists():path.symlink_to(target)
link(tree/'third_party',root/'third_party')
link(lib/'poseidon',original/'poseidon')
tr=tree/'Trident';tr.mkdir(exist_ok=True)
for name in ['resnet20','resnet18_859','resnet50_868','resnet18_l3','resnet50_l3','resnet_neujeans_q19']:
    target=tr/name;target.mkdir(exist_ok=True)
    for path in (root/'Trident'/name).iterdir():
        dest=target/path.name
        if path.is_file() and (path.name in ['parallel_utils.h','parallel_dft.cpp','sparse_encapsulation.cpp'] or name=='resnet_neujeans_q19'):
            shutil.copy2(path,dest)
        else:link(dest,path)
for path in (root/'Trident').iterdir():
    if path.is_dir() and not path.name.startswith(('.','build')):link(tr/path.name,path)
instrument(tree)
core_entries=[v for v in json.loads((original/'compile_commands.json').read_text()) if 'poseidon_shared.dir/' in v['output']]
def compile_one(v):
    src=Path(v['file'])
    dest=lib/v['output'];dest.parent.mkdir(exist_ok=True,parents=True)
    cmd=shlex.split(v['command'])
    cmd[cmd.index('-o')+1]=str(dest);cmd[cmd.index('-c')+1]=str(tree/src.relative_to(root))
    cmd=[x.replace(f'-I{root}/src',f'-I{tree}/src') for x in cmd]
    if src.suffix!='.c':cmd[1:1]=['-include',str(here/'audit.hpp')]
    subprocess.run(cmd,check=True,cwd=original)
with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:list(pool.map(compile_one,core_entries))
subprocess.run(['c++','-std=c++20','-pthread','-O3','-fPIC','-c',str(here/'audit.cpp'),'-o',str(lib/'audit.o')],check=True)
cmd=shlex.split((original/'CMakeFiles/poseidon_shared.dir/link.txt').read_text())
cmd.append('audit.o')
subprocess.run(cmd,check=True,cwd=lib)
subprocess.run(['cmake','-S',str(tr/'resnet_neujeans_q19'),'-B',str(app),'-DCMAKE_BUILD_TYPE=Release',
                f'-DPOSEIDON_SOURCE_DIR={tree}',f'-DPOSEIDON_BINARY_DIR={lib}',f'-DCMAKE_CXX_FLAGS=-include {here}/audit.hpp'],check=True)
targets=[f'resnet{m}_neujeans_q20_{tag}' for m in [18,50] for tag in ['n32768','n65536','test']]
subprocess.run(['cmake','--build',str(app),'-j10','--target',*targets],check=True)

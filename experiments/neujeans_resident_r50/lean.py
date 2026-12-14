"""Generate a separate measurement-only binary with empty probe bodies, and a runner without strace."""
import sys,os,shutil,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()/'lean'
base=out/'scripts'
base.mkdir(exist_ok=True,parents=True)
for f in ['core.py','model.py']:shutil.copy2(d/f,base/f)
for suffix in ['.hpp','.cpp']:shutil.copy2(d/('memory'+suffix),base/('audit'+suffix))
for f in ['build.py','run.py']:
    s=(d/f).read_text().replace('root=here.parents[1]','root=Path('+repr(str(d.parents[1]))+')').replace('root=Path(__file__).resolve().parents[2]','root=Path('+repr(str(d.parents[1]))+')')
    if f=='run.py':s=s.replace('def sha(p):','cmd=cmd[cmd.index("taskset"):]\ndef sha(p):')
    (base/f).write_text(s)
subprocess.run([sys.executable,str(base/'build.py'),str(out/'build'),sys.argv[2] if len(sys.argv)>2 else 'all'],check=True)

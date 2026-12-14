"""Run one real image in a fresh process. Observer only reads /proc, never model data."""
import csv,hashlib,json,os,re,resource,subprocess,sys,threading,time
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parents[2]
out=Path(sys.argv[1]).resolve()
q,n=int(sys.argv[2]),int(sys.argv[3])
cores=sys.argv[4]
tag=f'q{q}_n{n}'+(('_'+sys.argv[5]) if len(sys.argv)>5 else '')
case=out/tag
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
def mem_avail():
    return int(re.search(r'MemAvailable:\s+(\d+)',Path('/proc/meminfo').read_text())[1])
assert q==20 and n in (32768,65536)
if mem_avail()<int(os.environ.get('NJR_MIN_FREE_GIB','380'))*1024**2:raise RuntimeError('insufficient free headroom')
case.mkdir()
exe=out/'build/app'/f'resnet50_neujeans_q{q}_n{n}'
so=out/'build/core/libposeidon_shared.so'
env=dict(os.environ,OMP_NUM_THREADS='1',MALLOC_ARENA_MAX='384',RESNET50_THREADS='8',RESNET50_RESULT_DIR=str(case),NJR_SYNC='1',
         RESNET20_SHARED_HOIST='1',POSEIDON_HOIST_LAZY_REDUCTION='1',RESNET20_PARALLEL_POWERS='1',RESNET20_POLY_PLAN_CACHE='1',
         LD_LIBRARY_PATH=str(so.parent)+':'+os.environ.get('LD_LIBRARY_PATH',''))
for k in ('RESNET20_POLY_TRACE','RESNET20_DFT_TRACE'):env.pop(k,None)
raw='read,readv,pread64,preadv,preadv2,write,writev,pwrite64,pwritev,pwritev2'
trace='%file,'+raw+',mmap,sendfile,copy_file_range,splice,io_submit,io_uring_enter,prctl'
cmd=['strace','-f','-qq','-ttt','-s','32','-e','trace='+trace,'-e','raw='+raw,'-o',str(case/'io.trace'),
     'taskset','-c',cores,str(exe),'0','0']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
info=dict(started=datetime.now().isoformat(),cmd=cmd,Q=q,N=n,cores=cores,nthreads=8,image=0,model='ResNet50',allocator_arenas=384,sha256_exe=sha(exe),sha256_core=sha(so),state='starting')
def write():
    tmp=case/'result.tmp'
    tmp.write_text(json.dumps(info,indent=2))
    tmp.replace(case/'result.json')
write()
proc=subprocess.Popen(cmd,cwd=root,env=env,text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=(case/'stderr.log').open('w'),bufsize=1)
begin=time.monotonic()
stop=threading.Event()
def parse(p):
    return {k:int(v) for k,v in re.findall(r'^(\w+):\s+(\d+)',p.read_text(),re.M)}
cols=['VmRSS','VmHWM','VmSize','RssAnon','RssFile','RssShmem','VmSwap','Threads']
def sample(pid):
    path=Path('/proc')/str(pid)
    with (case/'rss.csv').open('w',buffering=1) as fd:
        w=csv.writer(fd);w.writerow(['t_s','unix_s','period','marker',*cols,'avail_KiB'])
        while not stop.is_set():
            try:
                s=parse(path/'status')
                marker=(path/'comm').read_text().strip()
                w.writerow([round(time.monotonic()-begin,6),time.time(),info['state'],marker,*(s.get(k,0) for k in cols),mem_avail()])
            except (ProcessLookupError,FileNotFoundError):break
            stop.wait(.20)
def snapshot(pid):
    path=Path('/proc')/str(pid)
    d=parse(path/'status')
    return dict(status={k:d.get(k,0) for k in cols},io=parse(path/'io'),smaps=parse(path/'smaps_rollup'),t_s=time.monotonic()-begin)
with (case/'console.log').open('w',buffering=1) as fd:
    for line in proc.stdout:
        fd.write(line);print(tag,round(time.monotonic()-begin,2),line.strip(),flush=True)
        if line.startswith('PROGRESS ') and 'pid' not in info:
            info['pid']=pid=int(line.split()[1]);info['state']='preparing';write()
            threading.Thread(target=sample,args=(pid,),daemon=True).start()
        if line.startswith('READY '):
            info['preload']=snapshot(pid)
            try:
                (Path('/proc')/str(pid)/'clear_refs').write_text('5\n')
                info['reset_hwm']=True
            except OSError as ex: info['reset_hwm']=str(ex)
            info['entry']=snapshot(pid);info['state']='online';write()
            proc.stdin.write('\n');proc.stdin.flush()
        if line.startswith('DONE '):
            info['exit']=snapshot(pid);info['state']='verification';write()
            proc.stdin.write('\n');proc.stdin.flush()
rc=proc.wait()
stop.set()
info.update(returncode=rc,elapsed_s=time.monotonic()-begin,state='failed',finished=datetime.now().isoformat())
write()
if rc: raise RuntimeError((case/'stderr.log').read_text()[-2500:])
log=next(case.glob('resnet50_*.log')).read_text()
info['summary']=re.search('^image_done: (.+)$',log,re.M)[1]
info['state']='completed'
write()
print(tag,info['summary'])

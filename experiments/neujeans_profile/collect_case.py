"""Run one pinned Q20 image and keep layer-correlated RSS and process status."""
import argparse, csv, hashlib, json, math, os, re, subprocess, time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
a = argparse.ArgumentParser()
a.add_argument("model",type=int,choices=[18,50])
a.add_argument("n",type=int,choices=[32768,65536])
a.add_argument("threads",type=int,choices=[1,8])
a.add_argument("cores")
a.add_argument("--output",type=Path,required=True)
a.add_argument("--build",type=Path,default=root/"Trident/build-resnet-neujeans-q20-20261207")
a.add_argument("--kind",default="timing")
a.add_argument("--core",type=Path,default=root/"build-cpu-hoist")
v=a.parse_args()
out=v.output.resolve()
out.mkdir(parents=True,exist_ok=True)
folder=out/f"{v.kind}-r{v.model}-n{v.n}-t{v.threads}"
folder.mkdir()
name=f"resnet{v.model}_neujeans_q20_n{v.n}"
exe=(v.build/name).resolve()
model=f"RESNET{v.model}"
env={k:z for k,z in os.environ.items() if not k.startswith(("RESNET","OMP_","POSEIDON_HOIST","LD_PRELOAD"))}
env.update(OMP_NUM_THREADS="1",LD_LIBRARY_PATH=str(v.core.resolve()),TZ="Asia/Shanghai")
env.update({model+"_THREADS":str(v.threads),model+"_RESULT_DIR":str(folder/"traces")})
if v.kind=="profile":
 env["NEUJEANS_COUNTS"]=str(folder/"counters.tsv")
cmd=["taskset","-c",v.cores,str(exe),"0","0"]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
record=dict(model=v.model,N=v.n,threads=v.threads,cores=v.cores,kind=v.kind,image=0,command=cmd,
            binary_sha256=sha(exe),library_sha256=sha(v.core/"libposeidon_shared.so"),state="starting")
def save():
 temp=folder/"result.tmp"
 temp.write_text(json.dumps(record,indent=2)+"\n")
 temp.replace(folder/"result.json")
save()
stage="setup"; trace=None
with (folder/"console.log").open("w") as console,(folder/"rss.csv").open("w",buffering=1) as rss:
 w=csv.writer(rss);w.writerow(["elapsed_s","stage","rss_kib","hwm_kib","os_threads"])
 start=time.monotonic()
 proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=console,stderr=subprocess.STDOUT)
 record.update(pid=proc.pid,state="running");save()
 while proc.poll() is None:
  if trace is None:
   paths=list((folder/"traces").glob("*.log"))
   if paths:trace=paths[0].open()
  if trace:
   for line in trace.readlines():
    if line.startswith("begin "):stage=line[6:].strip()
    elif line.startswith("end "):stage="between_operators"
    elif line.startswith("run_done"):stage="teardown"
  try:
   stat=Path(f"/proc/{proc.pid}/status").read_text()
   vals={k:int(val) for k,val in re.findall(r"^(VmRSS|VmHWM|Threads):\s+(\d+)",stat,re.M)}
   if "VmRSS" in vals:w.writerow([round(time.monotonic()-start,3),stage,vals["VmRSS"],vals["VmHWM"],vals["Threads"]])
  except FileNotFoundError:pass
  try:proc.wait(timeout=1)
  except subprocess.TimeoutExpired:pass
 stop=time.monotonic()
 if trace:trace.close()
import resource
record.update(returncode=proc.returncode,process_s=stop-start,peak_rss_gib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024**2,state="failed")
save()
if proc.returncode:raise SystemExit(proc.returncode)
log=next((folder/"traces").glob("*.log"))
body=log.read_text()
assert body.rstrip().endswith("run_done")
info=dict(kv.split("=") for kv in re.search(r"^image_done: (.+)$",body,re.M)[1].split())
q,p=([int(i) for i in re.search(rf"^{k}: (.+)$",body,re.M)[1].split()] for k in ("Q","P"))
q20_count=20
assert len(q)==q20_count and len(p)==(5 if v.n==65536 else 2)
if v.model==50 and v.n==32768:
 assert [prime.bit_length() for prime in q]==[43,34,34,34]+[40]*15+[44]
 assert [prime.bit_length() for prime in p]==[46,46]
 assert "top_dnum=10 " in body and "key_switch=HYBRID" in body
expected_sites, expected_packs={18:(17,184),50:(49,766)}[v.model]
expected_packs//=1 if v.n==32768 else 2
assert (int(info["sites"]),int(info["pack_calls"]),int(info["logits_level"]))==(expected_sites,expected_packs,1)
logits=[[float(i) for i in re.search(rf"^{k}_logits: (.+)$",body,re.M)[1].split()] for k in ("final","plain")]
assert all(len(values)==1000 and all(map(math.isfinite,values)) for values in logits)
error=max(abs(x-y) for x,y in zip(*logits))
assert error==float(info["max_logit_error"]) and error<=.01
assert logits[0].index(max(logits[0]))==logits[1].index(max(logits[1]))==int(info["plain_pred"])==int(info["encrypted_pred"])
events=[(k,float(s)) for k,s in re.findall(r"^end (.+) seconds=(\S+)$",body,re.M)]
bs=[s for k,s in events if " bootstrap L0->L19->L3" in k]
assert len(bs)==expected_sites
assert math.isclose(sum(s for k,s in events if k!="input_encode_encrypt"),float(info["encrypted_inference_seconds"]),abs_tol=1e-6,rel_tol=0)
record.update(state="passed",setup_s=float(re.search(r"^setup_seconds=(\S+)",body,re.M)[1]),bootstrap_s=sum(bs),
              infer_s=float(info["encrypted_inference_seconds"]),max_logit_error=error,top1=int(info["plain_pred"]),
              Q=len(q),P=len(p),qp_bits=sum(x.bit_length() for x in q+p),sites=expected_sites,packs=expected_packs,
              input_s=float(info["input_encode_encrypt_seconds"]),trace=str(log.relative_to(out)))
save()

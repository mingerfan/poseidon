#!/usr/bin/env python3
"""Run sequential baseline/candidate SiLU trials; not a security certificate."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from run_compact_network import sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--binary',type=Path,required=True)
    ap.add_argument('--baseline-profiles',type=Path,required=True)
    ap.add_argument('--candidate-profiles',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    artifacts=out/'artifacts';artifacts.mkdir()
    dependencies=subprocess.check_output(['ldd',str(args.binary.resolve())],text=True)
    library=next(Path(line.split('=>')[1].split()[0]) for line in dependencies.splitlines()
                 if 'libposeidon_shared' in line)
    binary=artifacts/args.binary.name;core=artifacts/library.name
    shutil.copy2(args.binary,binary);shutil.copy2(library,core)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    env['LD_LIBRARY_PATH']=str(artifacts)+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    report=dict(status='RUNNING',scope='sequential independent-key isolated SiLU trials; fixed token9707; grids B8/B11/B17 and exact layer3 gate',
        security_certified=False,hamming_weight=32,full_network_benchmark=False,
        binary_sha256=sha256(binary),library_sha256=sha256(core),trials={},comparison=[])
    def save():
        temporary=out/'comparison.json.tmp';temporary.write_text(json.dumps(report,indent=2)+'\n')
        temporary.replace(out/'comparison.json')
    save()
    for label,source in [('baseline',args.baseline_profiles),('compact871',args.candidate_profiles)]:
        profiles=out/(label+'_profiles');shutil.copytree(source,profiles)
        manifest=json.loads((profiles/'network.json').read_text());trace=Path(manifest['trace'])
        for name,digest in manifest['trace_sha256'].items():
            if sha256(trace/name)!=digest:raise ValueError('oracle hash mismatch: '+name)
        command=['/usr/bin/time','-v',str(binary),'--profiles',str(profiles),'--output',str(out/label),'--shard','2','--shards','24']
        report['trials'][label]={'command':command,'status':'RUNNING','profile_manifest_sha256':sha256(profiles/'network.json')};save()
        with (out/(label+'.log')).open('wb') as log:
            proc=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)
        report['trials'][label]['exit_code']=proc.returncode
        report['trials'][label]['status']='COMPLETE' if proc.returncode==0 else 'FAIL';save()
        if proc.returncode:
            report['status']='FAIL';save();return 1
    baseline=json.loads((out/'baseline/results.json').read_text())
    candidate=json.loads((out/'compact871/results.json').read_text())
    for a,b in zip(baseline['cases'],candidate['cases']):
        if a['name']!=b['name']:raise ValueError('case mismatch')
        report['comparison'].append(dict(name=a['name'],baseline_ms=a['native_evaluation_ms'],
            candidate_ms=b['native_evaluation_ms'],speedup=a['native_evaluation_ms']/b['native_evaluation_ms'],
            baseline_max_abs=a['total_error']['max_abs'],candidate_max_abs=b['total_error']['max_abs']))
    report['status']='COMPLETE_RESEARCH_COMPARISON';save()
    return 0


if __name__=='__main__':raise SystemExit(main())

#!/usr/bin/env python3
"""Evaluate selected attacks for a public parameter candidate; never certify security."""
import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parameters', type=Path, required=True)
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--hamming', type=int, required=True)
    ap.add_argument('--estimator', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--model', choices=['ADPS16', 'BDGL16'], default='BDGL16')
    ap.add_argument('--timeout', type=int, default=90)
    args = ap.parse_args()
    if args.hamming <= 0 or args.hamming % 2 or args.timeout <= 0:
        ap.error('positive even H and positive timeout required')
    sys.path.insert(0, str(args.estimator.resolve()))
    from sage.all import ZZ, RealField, oo
    from estimator import LWE, ND, RC
    candidate = next(c for c in json.loads(args.parameters.read_text()) if c['name'] == args.candidate)
    modulus = ZZ(math.prod(candidate['q'] + candidate['p']))
    params = LWE.Parameters(n=candidate['n'], q=modulus,
        Xs=ND.SparseTernary(args.hamming//2,args.hamming//2,candidate['n']),
        Xe=ND.CenteredBinomial(21), m=oo)
    model = getattr(RC,args.model)
    methods = {
        'usvp': lambda: LWE.primal_usvp(params,red_cost_model=model,red_shape_model='gsa'),
        'bdd': lambda: LWE.primal_bdd(params,red_cost_model=model,red_shape_model='gsa'),
        'dual': lambda: LWE.dual(params,red_cost_model=model),
        'dual_hybrid': lambda: LWE.dual_hybrid(params,red_cost_model=model),
        'bdd_hybrid': lambda: LWE.primal_hybrid(params,red_cost_model=model,red_shape_model='gsa',mitm=False,babai=False),
        'bdd_mitm_hybrid': lambda: LWE.primal_hybrid(params,red_cost_model=model,red_shape_model='gsa',mitm=True,babai=True),
    }
    report = dict(candidate=candidate,n=candidate['n'],hamming=args.hamming,
        model=args.model,secret_model='conditional balanced SparseTernary',
        application_sampler_matches_model=False,noise='CenteredBinomial(21)',samples='unbounded',
        estimator_commit=subprocess.check_output(['git','-C',str(args.estimator),'rev-parse','HEAD'],text=True).strip(),
        target_classical_bits=128,security_certified=False,status='RUNNING',attacks={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save(): args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    def timed_out(signum, frame): raise TimeoutError('per-attack time limit exceeded')
    signal.signal(signal.SIGALRM,timed_out)
    for name, method in methods.items():
        print('START',args.candidate,args.hamming,args.model,name,flush=True)
        save();start=time.monotonic()
        try:
            signal.alarm(args.timeout)
            cost=method();bits=float(RealField(256)(cost['rop']).log2())
            report['attacks'][name]=dict(bits=bits if math.isfinite(bits) else None,cost=str(cost),seconds=time.monotonic()-start)
        except Exception as error:
            report['attacks'][name]=dict(bits=None,error=repr(error),seconds=time.monotonic()-start)
        finally:signal.alarm(0)
        print(name,report['attacks'][name],flush=True);save()
    values=[v['bits'] for v in report['attacks'].values()]
    report['status']='REJECT_UNDER_MODEL' if any(v is not None and v<128 for v in values) else (
        'INCOMPLETE' if any(v is None for v in values) else 'NO_SELECTED_ATTACK_BELOW_TARGET')
    save()


if __name__=='__main__':main()

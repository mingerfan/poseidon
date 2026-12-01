#!/usr/bin/env python3
"""Screen public Q/P candidates with uSVP; this does not certify security.

Run using a Sage-enabled Python. Secrets are modeled as balanced fixed-weight
ternary variables. The application's current sampler must be audited separately;
it does not enforce a balanced sign split. No keys or secret coefficients are read.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parameters', type=Path, required=True)
    parser.add_argument('--estimator', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hamming', default='32,64,128,192,256')
    args = parser.parse_args()
    sys.path.insert(0, str(args.estimator.resolve()))
    from sage.all import ZZ, RealField, oo
    from estimator import LWE, ND, RC
    candidates = json.loads(args.parameters.read_text())
    weights = [int(v) for v in args.hamming.split(',')]
    if any(h <= 0 or h % 2 or any(h > c['n'] for c in candidates) for h in weights):
        parser.error('balanced fixed weights must be positive, even and no greater than n')
    report = dict(status='SCREEN_ONLY_NOT_SECURITY_VALIDATION', target_classical_bits=128,
                  secret_model='balanced SparseTernary(h/2,h/2,n), conditional surrogate',
                  application_sampler_matches_model=False,
                  noise_model='CenteredBinomial(21)', noise_stddev=math.sqrt(10.5),
                  samples='unbounded', attacks=['primal_usvp'],
                  omitted_attacks=['primal_bdd', 'dual', 'dual_hybrid', 'primal_hybrid', 'primal_mitm_hybrid'],
                  estimator_commit=subprocess.check_output(
                      ['git', '-C', str(args.estimator), 'rev-parse', 'HEAD'], text=True).strip(),
                  estimator_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((args.estimator / 'estimator').glob('*.py'))}, results=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    save()
    real = RealField(256)
    for candidate in candidates:
        q = ZZ(math.prod(candidate['q']))
        qp = q * ZZ(math.prod(candidate['p']))
        for h in weights:
            params = LWE.Parameters(n=candidate['n'], q=qp, Xs=ND.SparseTernary(h//2,h//2,candidate['n']),
                                    Xe=ND.CenteredBinomial(21), m=oo, tag=candidate['name'])
            row = dict(name=candidate['name'], n=candidate['n'], hamming=h,
                       dnum=candidate['full_level_dnum'],
                       nominal_Q_bits=sum(candidate['q_bits']), nominal_P_bits=sum(candidate['p_bits']),
                       actual_log2_Q=float(real(q).log2()), actual_log2_QP=float(real(qp).log2()),
                       certified=False, costs={})
            for model in ['ADPS16', 'BDGL16']:
                start = time.monotonic()
                try:
                    cost = LWE.primal_usvp(params, red_cost_model=getattr(RC, model), red_shape_model='gsa')
                    bits = float(real(cost['rop']).log2())
                    row['costs'][model] = dict(bits=bits if math.isfinite(bits) else None,
                                                cost=str(cost), seconds=time.monotonic()-start)
                except Exception as error:
                    row['costs'][model] = dict(bits=None, error=repr(error), seconds=time.monotonic()-start)
            report['results'].append(row)
            save()
            print(candidate['name'], 'h=',h, 'dnum=',row['dnum'],
                  {m:v['bits'] for m,v in row['costs'].items()}, flush=True)


if __name__ == '__main__':
    main()

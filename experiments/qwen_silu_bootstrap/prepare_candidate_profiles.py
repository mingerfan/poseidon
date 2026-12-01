#!/usr/bin/env python3
"""Refit frozen public profiles for the experimental compact871 plan."""
import argparse
import json
from pathlib import Path
import shutil

from generate_profile import generate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('use a new output directory')
    shutil.copytree(args.source, args.output)
    manifest = json.loads((args.source/'network.json').read_text())
    names = {v for layer in manifest['layers'] for v in layer.values()
             if isinstance(v,str) and v.endswith('.json')}
    names.update([manifest['final_inverse'],manifest['final_normalized']])
    for name in sorted(names):
        old=json.loads((args.source/name).read_text())
        # Keep the same public interval and target. Refit, do not truncate
        # the old 31-harmonic coefficients.
        profile=generate(old['bound'],15,target=old['target'],center=old['center'])
        if old['target']=='silu':profile['parameter_variant']='compact871'
        (args.output/name).write_text(json.dumps(profile,indent=2,allow_nan=False)+'\n')
    manifest['source_precision_revision']=manifest.pop('precision_revision',{})
    manifest['precision_revision']={'parameter_variant':'compact871','harmonic_degree':15,
        'fit':'fresh interval-specific fits; phases reselected; original intervals preserved',
        'variance':'unrescaled square and masked mean reduction; two rescalings to scale56 at L2'}
    manifest['candidate_parameters']={'variant':'compact871','Q_bits':[41]+[40]*4+[41]*14,
        'P_bits':[48,48],'QP_bits':871,'full_level_dnum':10,'hamming_weight':32,
        'harmonic_degree':15,'output_level':4,'security_certified':False,
        'scope':'research-only performance/accuracy trial; not an accepted secure configuration'}
    (args.output/'network.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'profiles_refitted':len(names),'output':str(args.output)},indent=2))


if __name__=='__main__':main()

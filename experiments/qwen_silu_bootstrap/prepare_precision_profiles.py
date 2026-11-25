#!/usr/bin/env python3
"""Tighten public identity-refresh ranges without changing model weights."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
from generate_profile import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('preserve existing frozen profiles; choose a new directory')
    shutil.copytree(args.source, args.output)
    manifest = json.loads((args.source / 'network.json').read_text())
    trace = Path(manifest['trace'])
    fitted = {}
    revisions = []

    def identity(name):
        values = np.fromfile(trace / (name + '.f64'), dtype='<f8')
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('invalid public exact trace: ' + name)
        # Include zero explicitly because every unused physical slot must also
        # lie inside the bootstrap domain. Ten percent span margin is much
        # larger than the unchanged full-network error acceptance threshold.
        low = min(0., float(values.min()))
        high = max(0., float(values.max()))
        center = .5 * (low + high)
        radius = .55 * (high - low)
        bound = 2. ** max(0, math.ceil(math.log2(max(radius, 1e-12))))
        key = (center, bound)
        if key not in fitted:
            file = f'centered_identity_{len(fitted)}.json'
            profile = generate(bound, 31, .3, target='identity', center=center)
            (args.output / file).write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
            fitted[key] = file
        revisions.append(dict(trace=name, center=center, bound=bound, exact_min=low, exact_max=high))
        return fitted[key]

    fields = {'input_normalized': 'input_rmsnorm', 'attention': 'attention',
              'post_attention': 'post_attention_residual',
              'post_normalized': 'post_attention_rmsnorm', 'product': 'mlp_swiglu', 'output': 'output'}
    for i, layer in enumerate(manifest['layers']):
        for field, name in fields.items():
            layer[field] = identity(f'layer_{i}.{name}')
        # Freeze the stable bound-11 fit explicitly; the original phase
        # search minimizes sampled error and can choose ill-conditioned fits.
        silu = json.loads((args.source / layer['silu']).read_text())
        if silu['bound'] == 11 and silu['degree'] == 31:
            name = 'silu_b11_stable.json'
            stable = generate(11., 31, .4)
            (args.output / name).write_text(json.dumps(stable, indent=2, allow_nan=False) + '\n')
            layer['silu'] = name
    manifest['final_normalized'] = identity('final_rmsnorm')
    manifest.setdefault('precision_revision', {})['identity_calibration'] = dict(
        method='public midpoint-centered intervals, zero included, power-of-two radius with span margin',
        empirical_only=True, profiles=revisions)
    manifest['precision_revision']['stc_gain_distribution'] = 'geometric across transform stages'
    manifest['precision_revision']['variance'] = 'unrescaled square and masked mean reduction; two rescalings to scale56 at L2'
    manifest['precision_revision']['bound11_silu_phase'] = .4
    (args.output / 'network.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'identity_profiles': len(fitted), 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()

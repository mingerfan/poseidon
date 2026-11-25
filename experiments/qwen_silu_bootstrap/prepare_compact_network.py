#!/usr/bin/env python3
"""Freeze single-token, official-weight ranges for the compact native runner.

Calibration is public/offline. It is not encrypted range checking and does not
establish a domain contract for prompts other than the recorded token.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from generate_profile import generate, silu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--token', type=int, default=9707)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.model / 'config.json').read_text())
    if config['hidden_size'] != 896 or config['num_hidden_layers'] != 24:
        raise ValueError('this calibration expects official Qwen2.5-0.5B')
    cache = {}

    def read(name):
        values = np.fromfile(args.trace / (name + '.f64'), dtype='<f8')
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('invalid trace: ' + name)
        return values

    def fit(target, bound, center=0.):
        key = (target, bound, center)
        if key not in cache:
            name = f'{target}_{len(cache)}.json'
            existing = args.output / name
            profile = json.loads(existing.read_text()) if existing.exists() else None
            if profile is None or (profile['target'], profile['bound'], profile['center']) != key:
                profile = generate(bound, 31, target=target, center=center)
            (args.output / name).write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
            cache[key] = name
            print(name, 'center=', center, 'bound=', bound,
                  'sampled_error=', profile['sampled_max_abs_error'], flush=True)
        return cache[key]

    def identity(name):
        maximum = float(np.max(np.abs(read(name))))
        return fit('identity', 2. ** max(0, math.ceil(math.log2(maximum * 1.5))))

    def inverse(name):
        x = read(name)
        variance = float(x @ x / len(x) + config['rms_norm_eps'])
        return fit('rsqrt', variance * .5, variance)

    manifest = dict(format='QWEN_COMPACT_NATIVE_V1', input_ids=[args.token],
                    model_config=config, layers=[], trace=str(args.trace.resolve()),
                    model=str(args.model.resolve()),
                    scope='one-token prefill; one generated token; public fixed-prompt calibration',
                    silu_tail_threshold=18., silu_tail_drift_fraction=.1)
    for i in range(24):
        prefix = f'layer_{i}.'
        gate, up = read(prefix + 'mlp_gate'), read(prefix + 'mlp_up')
        active = np.abs(gate) < 18.
        positive = np.flatnonzero(gate >= 18.).tolist()
        negative = np.flatnonzero(gate <= -18.).tolist()
        bound = float(math.ceil(1.1 * np.max(np.abs(gate[active]))))
        silu_file = fit('silu', bound)
        approximate = np.where(active, silu(gate), np.where(gate >= 18., gate, 0.))
        tail_error = float(np.max(np.abs((approximate - silu(gate)) * up)))
        layer = dict(input_inverse=inverse(prefix + 'input'),
                     input_normalized=identity(prefix + 'input_rmsnorm'),
                     attention=identity(prefix + 'attention'),
                     post_attention=identity(prefix + 'post_attention_residual'),
                     post_inverse=inverse(prefix + 'post_attention_residual'),
                     post_normalized=identity(prefix + 'post_attention_rmsnorm'),
                     product=identity(prefix + 'mlp_swiglu'),
                     output=identity(prefix + 'output'), silu=silu_file,
                     positive_tail=positive, negative_tail=negative,
                     sampled_tail_product_error=tail_error)
        manifest['layers'].append(layer)
        print('layer', i, 'positive_tail', positive, 'negative_tail', negative, flush=True)
    manifest['final_inverse'] = inverse('layer_23.output')
    manifest['final_normalized'] = identity('final_rmsnorm')
    # Hash the checkpoint and calibration so a resumed run cannot silently use
    # another model or replace its oracle.
    checkpoint = args.model / 'model.safetensors'
    with checkpoint.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
        manifest['checkpoint_sha256'] = digest.hexdigest()
    manifest['trace_sha256'] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.trace.glob('*.f64'))}
    (args.output / 'network.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

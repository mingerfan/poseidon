#!/usr/bin/env python3
"""Launch independent-key native SiLU accuracy trials or collect their results."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import struct
from zoneinfo import ZoneInfo

from run_compact_network import sha256


def launch(args):
    directory = args.profiles.resolve()
    manifest = json.loads((directory / 'network.json').read_text())
    trace = Path(manifest['trace'])
    for name, expected in manifest['trace_sha256'].items():
        if sha256(trace / name) != expected:
            raise ValueError('exact trace hash mismatch: ' + name)
    binary = args.binary.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dependencies = subprocess.check_output(['ldd', str(binary)], text=True)
    core = next(Path(line.split('=>')[1].split()[0]) for line in dependencies.splitlines()
                if 'libposeidon_shared' in line)
    record = dict(started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  binary=str(binary), binary_sha256=sha256(binary),
                  poseidon_library=str(core), poseidon_library_sha256=sha256(core),
                  profiles=str(directory), profile_manifest_sha256=sha256(directory / 'network.json'),
                  silu_profile_sha256={name: sha256(directory / name)
                                      for name in {layer['silu'] for layer in manifest['layers']}},
                  checkpoint_sha256=manifest['checkpoint_sha256'],
                  gate_trace_hashes_verified=True,
                  scope='freshly encrypted exact gates; all 24 layers of fixed token 9707; isolated activation',
                  note='parallel trials are for accuracy; recorded times are not standalone speed benchmarks',
                  cpu_info=Path('/proc/cpuinfo').read_text().split('\n\n')[0], jobs=[])
    baseline = directory.parent / 'full_native_880bit_run_01' / 'build_provenance.json'
    record['kernel_matches_network_run_01'] = (
        record['poseidon_library_sha256'] == json.loads(baseline.read_text())['poseidon_library_sha256']
        if baseline.exists() else None)
    # OMP does not parallelize the native kernel. Separate processes provide
    # independent key samples and keep the per-runtime evaluator single-threaded.
    environment = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for shard in range(args.shards):
        trial = output / f'key_{shard}'
        trial.mkdir()
        command = ['/usr/bin/time', '-v', str(binary), '--profiles', str(directory),
                   '--output', str(trial), '--shard', str(shard), '--shards', str(args.shards)]
        with (trial / 'process.log').open('wb') as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, env=environment,
                                       start_new_session=True)
        record['jobs'].append(dict(shard=shard, pid=process.pid, command=command))
        (output / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'jobs': record['jobs']}, indent=2))


def collect(args):
    output = args.output.resolve()
    launch_record = json.loads((output / 'launch.json').read_text())
    reports = []
    for job in launch_record['jobs']:
        report = json.loads((output / f"key_{job['shard']}" / 'results.json').read_text())
        if report['status'] != 'COMPLETE':
            raise ValueError(f"key {job['shard']} has not completed: {report['status']}")
        if report['N'] != 32768 or report['QP_bits'] != 880:
            raise ValueError('do not mix small-ring smoke tests with the requested real-ring experiment')
        reports.append(report)
    fingerprints = {report['public_key_fingerprint_fnv64'] for report in reports}
    if len(fingerprints) != len(reports):
        raise ValueError('independent-key fingerprint check failed')
    grids, layers = {}, {}
    for report in reports:
        for case in report['cases']:
            case = dict(case, shard=report['shard'])
            if case['kind'] == 'pure_kernel_grid':
                grids.setdefault(case['bound'], []).append(case)
            else:
                if case['layer'] in layers:
                    raise ValueError('duplicate real gate layer')
                layers[case['layer']] = case
    manifest = json.loads((Path(launch_record['profiles']) / 'network.json').read_text())
    expected_bounds = {json.loads((Path(launch_record['profiles']) / layer['silu']).read_text())['bound']
                       for layer in manifest['layers']}
    if set(grids) != expected_bounds or set(layers) != set(range(24)):
        raise ValueError('incomplete profile or layer coverage')
    for bound in (8., 11., 17.):
        if len(grids[bound]) != len(reports):
            raise ValueError('missing repeated-key critical profile')
    grid_summary = []
    scalar_path = output / 'profile_scalar_analysis.json'
    scalar = {row['bound']: row for row in json.loads(scalar_path.read_text())['profiles']} if scalar_path.exists() else {}
    for bound, cases in sorted(grids.items()):
        worst = max(cases, key=lambda c: c['total_error']['max_abs'])
        outliers = {'gt_1e-5': 0, 'gt_1e-4': 0, 'gt_1e-3': 0}
        scalar_count = 0
        for case in cases:
            path = output / f"key_{case['shard']}" / (case['name'] + '.csv')
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    error = float(row['total_abs_error'])
                    scalar_count += 1
                    for name, threshold in [('gt_1e-5', 1e-5), ('gt_1e-4', 1e-4), ('gt_1e-3', 1e-3)]:
                        outliers[name] += error > threshold
        if scalar_count != sum(case['total_error']['count'] for case in cases):
            raise ValueError('grid CSV sample count mismatch')
        grid_summary.append(dict(bound=bound, key_trials=len(cases),
            phase=worst['phase'],
            points_per_trial=worst['total_error']['count'],
            worst_total_max_abs=worst['total_error']['max_abs'],
            worst_trial_rmse=max(c['total_error']['rmse'] for c in cases),
            worst_trial_p99=max(c['total_error']['p99_abs'] for c in cases),
            worst_he_vs_frozen=max(c['he_vs_frozen']['max_abs'] for c in cases),
            max_input_roundtrip_error=max(c['encoding_error']['max_abs'] for c in cases),
            max_cts_phase_error=max(c['carrier']['cts']['max_semantic_error'] for c in cases),
            max_cts_magnitude=max(c['carrier']['cts']['max_magnitude'] for c in cases),
            max_periodic_carrier_error=max(c['carrier']['periodic']['max_semantic_error'] for c in cases),
            coefficient_l1=scalar.get(bound, {}).get('coefficient_l1'),
            radial_carrier_sensitivity=scalar.get(bound, {}).get('max_radial_carrier_sensitivity'),
            sampled_approximation_max_abs=max(c['approximation_error']['max_abs'] for c in cases),
            empirical_outlier_counts=outliers, pooled_scalar_evaluations=scalar_count,
            worst_sample=worst['total_error']['worst'], worst_key=worst['shard']))
    official_summary = [dict(layer=i, bound=c['bound'], gate_min=c['gate_min'], gate_max=c['gate_max'],
        positive_tail_count=c['positive_tail_count'], negative_tail_count=c['negative_tail_count'],
        activation_total_max_abs=c['total_error']['max_abs'], activation_rmse=c['total_error']['rmse'],
        activation_p99=c['total_error']['p99_abs'], crypto_max_abs=c['he_vs_frozen']['max_abs'],
        approximation_max_abs=c['approximation_error']['max_abs'],
        product_total_max_abs=c['product_total_error']['max_abs'],
        product_crypto_max_abs=c['product_he_vs_frozen']['max_abs'],
        worst_sample=c['total_error']['worst'], key=c['shard']) for i, c in sorted(layers.items())]
    for row in official_summary:
        layer = row['layer']
        with (output / f"key_{row['key']}" / f'layer_{layer}.csv').open() as stream:
            samples = list(csv.DictReader(stream))
        up_path = Path(manifest['trace']) / f'layer_{layer}.mlp_up.f64'
        up = struct.unpack('<4864d', up_path.read_bytes())
        if len(samples) != len(up):
            raise ValueError('official activation CSV sample count mismatch')
        # This is a diagnostic propagation of measured activation error, not
        # a replacement for any ciphertext operation in the experiment.
        propagated = [(float(sample['he_real']) - float(sample['exact_silu'])) * u
                      for sample, u in zip(samples, up)]
        row['activation_error_times_exact_up_max_abs'] = max(map(abs, propagated))
        worst = layers[layer]['product_total_error']['worst']
        index = worst['index']
        extra = worst['actual_real'] - float(samples[index]['he_real']) * up[index]
        row['product_worst_feature'] = index
        row['product_worst_is_positive_tail'] = index in manifest['layers'][layer]['positive_tail']
        row['activation_contribution_at_product_worst'] = propagated[index]
        row['additional_product_error_at_worst'] = extra
        if abs((worst['actual_real'] - worst['expected']) - (extra + propagated[index])) > 1e-10:
            raise ValueError('product error decomposition is inconsistent')
    maximum_grid = max(row['worst_total_max_abs'] for row in grid_summary)
    maximum_official = max(row['activation_total_max_abs'] for row in official_summary)
    summary = dict(status='COMPLETE', N=32768, Q_bits=832, P_bits=48, QP_bits=880,
        scale_bits=40, hamming_weight=32, independent_keys=len(reports),
        grid_profiles=len(grids), grid_bootstraps=sum(map(len, grids.values())),
        grid_scalar_evaluations=sum(c['total_error']['count'] for cases in grids.values() for c in cases),
        official_layers=24, official_scalar_evaluations=24 * 4864,
        public_key_fingerprints=sorted(fingerprints),
        kernel_unchanged=launch_record['kernel_matches_network_run_01'],
        poseidon_library_sha256=launch_record['poseidon_library_sha256'],
        absolute_accuracy_target=1e-5,
        pure_grid_meets_target=maximum_grid <= 1e-5,
        official_activation_meets_target=maximum_official <= 1e-5,
        max_pure_grid_error=maximum_grid, max_official_activation_error=maximum_official,
        max_official_product_error=max(row['product_total_max_abs'] for row in official_summary),
        max_activation_error_times_exact_up=max(row['activation_error_times_exact_up_max_abs']
                                              for row in official_summary),
        product_error_scope='includes activation, encryption of exact up, and ciphertext multiplication/rescaling; do not attribute the full product error to SiLU',
        official_worst_error_at_feature_zero_layers=[row['layer'] for row in official_summary
                                                   if row['worst_sample']['index'] == 0],
        scope=launch_record['scope'], note=launch_record['note'],
        reference=reports[0]['reference'],
        comparison='pure grid: no tail approximation; official: production masked kernel plus ciphertext-assembled frozen tails',
        upstream_network_error_included=False,
        grids=grid_summary, official_layers_detail=official_summary)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    for name, rows in [('grid_summary', grid_summary), ('official_summary', official_summary)]:
        scalar_keys = [k for k, value in rows[0].items() if not isinstance(value, dict)]
        with (output / (name + '.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=scalar_keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ('grids', 'official_layers_detail')}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=3)
    parser.add_argument('--collect', action='store_true')
    args = parser.parse_args()
    if args.collect:
        collect(args)
    else:
        if not args.binary or not args.profiles or args.shards < 1:
            parser.error('--binary, --profiles and positive --shards required for launch')
        launch(args)


if __name__ == '__main__':
    main()

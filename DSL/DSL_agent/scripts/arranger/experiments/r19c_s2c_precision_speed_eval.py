"""Evaluate S2C rescale fusion, attenuation-aware cuts and repeated eager inference."""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (S2C_PROFILE, _assert_a800, _asset_inputs,
    _bert_tier2, _compiled_model, _eval_slots as resnet_metrics, _replay_trace, _trace_instructions, read, write)


MODELS = ('bert-layer0', 'resnet20')
CAPS = (0.48, 0.72)
WEIGHTS = (0.0, 0.02, 0.05)
LOW_AMPLITUDES = (0.03, 0.06, 0.12, 0.18, 0.24, 0.36, 0.48)


def _compare(actual, reference):
    import numpy as np

    delta = np.abs(actual - reference)
    if actual.shape != reference.shape or not np.isfinite(delta).all() or np.any(delta > 1e-12 + 1e-12*np.abs(reference)):
        raise ValueError(f'Ideal replay violates mathematical tolerance: {delta.max()}')
    return float(delta.max(initial=0.0))


def _return_types(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('    return '):
                return line.split(' : ', 1)[1].strip()
    raise ValueError('Missing emitted output types')


def _trace(package, weights, out, *, lazy, rotation):
    args = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
            '--output-dir', str(out), '--rotation-policy', rotation]
    if lazy:
        args.append('--s2c-lazy-rescale')
    with out.with_suffix('.log').open('x') as log:
        subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)
    return out/'trace_model.mlir.gz'


def _case(out, component, inputs, cap, weight, *, keep_variants=False):
    import numpy as np
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r19b_bert_multitoken_eval import _fixture, _sample_inputs
    from arranger.export.gpu import repack_program

    started = time.monotonic()
    original, weights, table, calibration, records, samples = inputs
    bert = component == 'bert-layer0'
    out.mkdir(parents=True)
    package = repack_program(print_program(original), weights, table, out/'export', scale_mode='s2c_v4',
                             token_layout='multi_token' if bert else 'token', calibration_inputs=calibration,
                             boot_range_cap=cap, atten_noise_weight=weight)
    repacked = parse((package/'program.ptdsl').read_text())
    plan = read(package/'config/refresh_plan.json')
    weights_path = package.parent/'weights'/f'{repacked.name}.npz'
    eager = _trace(package, weights_path, out/'eager', lazy=False, rotation='naf_pow2')
    lazy = _trace(package, weights_path, out/'trace', lazy=True, rotation='naf_pow2')
    old = _trace_instructions(eager)
    new = _trace_instructions(lazy)
    original_counts = Counter(ins[1] for ins in old[0])
    new_counts = Counter(ins[1] for ins in new[0])
    report = read(lazy.parent/'s2c_lazy_rescale_summary.json')
    if report['rescales_eliminated'] != original_counts['rescalec'] - new_counts['rescalec']:
        raise ValueError('S2C rescale accounting differs from the emitted trace')
    boot_rows = read(lazy.parent/'agent_boot_trace.json')
    if (boot_rows != read(eager.parent/'agent_boot_trace.json') or len(boot_rows) != plan['boots']
            or _return_types(eager) != _return_types(lazy)):
        raise ValueError('S2C rescale fusion changed a Boot identity, boundary level or output type')
    sites = {row['agent_node'] for row in boot_rows}
    (out/'samples').mkdir()
    metrics = {}
    for tag, (sample, metadata) in samples.items():
        packed = _sample_inputs(repacked, sample)
        ref, ref_peaks = _replay_trace(old, packed)
        result, peaks = _replay_trace(new, packed)
        if peaks.keys() != sites or ref_peaks.keys() != sites:
            raise ValueError(f'{tag} changed the selected Boot set')
        delta = _compare(result, ref)
        for node in sites:
            if not math.isclose(peaks[node], ref_peaks[node], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f'{tag} fusion changed Boot input {node} beyond mathematical tolerance')
        write(out/'samples'/f'{tag}.json', _fixture(packed, ref))
        metrics[tag] = dict(metadata, max_math_error=delta, max_boot_peak=max(peaks.values(), default=0),
                            sites_over_0p90=sum(peak > 0.90 for peak in peaks.values()))
    del old, new
    if not bert:
        direct = _trace(package, weights_path, out/'trace-direct', lazy=True, rotation='direct')
        if (_return_types(direct) != _return_types(lazy)
                or read(direct.parent/'agent_boot_trace.json') != boot_rows):
            raise ValueError('Direct rotations changed physical Boot boundaries')
        sample, _ = samples['train:0']
        packed = _sample_inputs(repacked, sample)
        direct_trace = _trace_instructions(direct)
        result, direct_peaks = _replay_trace(direct_trace, packed)
        reference = np.asarray([r['values'] for r in read(out/'samples/train:0.json')['expected_outputs']])
        if direct_peaks.keys() != sites:
            raise ValueError('Direct rotations changed the selected Boot set')
        metrics['train:0']['direct_max_math_error'] = _compare(result, reference)
        rotation_direct = read(direct.parent/'trace_rotation_summary.json')
    else:
        rotation_direct = None
    histogram = Counter(plan.get('boot_atten_k', {}).values())
    histogram[0] = plan['boots'] - sum(histogram.values())
    if not keep_variants:
        # Retain counts and both audited boundaries, drop the redundant eager IR only.
        eager.unlink()
    record = dict(path=str(out), package=str(package.relative_to(out)), cap=cap, atten_noise_weight=weight,
                  boots=plan['boots'], attenuation=dict(sorted(histogram.items())), max_k=max(histogram),
                  sum_2_pow_k=sum((1 << k)*n for k, n in histogram.items()), samples=metrics,
                  original_ops=original_counts, lazy_ops=new_counts, rescale_fusion=report,
                  naf=read(lazy.parent/'trace_rotation_summary.json'), direct=rotation_direct,
                  wall_s=time.monotonic()-started)
    write(out/'case-summary.json', record)
    return record


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    args.output.mkdir(parents=True, exist_ok=True)
    assets = args.assets or args.output.parent/'r19a/mac-assets.json'
    if args.component:
        records = []
        report = args.output/(args.component+'.json')
        try:
            inputs = _asset_inputs(args.component, read(assets))
            caps = CAPS if args.cap is None else (args.cap,)
            for cap in caps:
                for weight in WEIGHTS:
                    case = args.output/args.component/f'cap-{cap:.2f}-weight-{weight:.2f}'
                    item = _case(case, args.component, inputs, cap, weight, keep_variants=True)
                    records.append(item)
                    print(f'{args.component} {cap}/{weight}: {item["boots"]} Boots; '
                          f'{item["rescale_fusion"]["rescales_eliminated"]} Rescales eliminated', flush=True)
            write(report, dict(component=args.component, status='complete', cases=records, peak_rss_bytes=_cpu_memory()))
        except Exception as error:
            write(report, dict(component=args.component, status='blocked', cases=records, error=str(error)))
            raise
        return
    models = {}
    status = 'R19C_MAC_PASS'
    for component in MODELS:
        command = [sys.executable, '-B', '-m', 'arranger.experiments.r19c_s2c_precision_speed_eval',
                   '--stage', 'mac', '--output', str(args.output), '--assets', str(assets)]
        if args.cap is not None:
            command.extend(('--cap', str(args.cap)))
        row = models[component] = run_component(args.output, command, component)
        if row['status'] != 'complete':
            status = 'R19C_BLOCKED_MAC_PREFLIGHT'
            break
        if any(case['rescale_fusion']['rescales_eliminated'] < 1800 for case in row['cases']):
            status = 'R19C_BLOCKED_RESCALE_GATE'
    write(args.output/'mac-summary.json', dict(status=status, models=models))
    if status != 'R19C_MAC_PASS':
        raise ValueError(f'{status}: see {args.output}/mac-summary.json')


def _sweep_cap(sweep):
    points = sweep['points']
    if tuple(point['amplitude'] for point in points) != LOW_AMPLITUDES:
        raise ValueError('Expected all seven downward sweep amplitudes')
    ratios = {}
    for row in points:
        amplitude = row['amplitude']
        rel_rms = row['rms_complex'] / amplitude
        rel_max = max(row['max_abs_real'], row['max_abs_imag']) / amplitude
        if (not math.isfinite(rel_rms) or not math.isfinite(rel_max) or min(rel_rms, rel_max) < 0
                or not math.isclose(rel_rms, row['rel_rms'], rel_tol=1e-12)
                or not math.isclose(rel_max, row['rel_max'], rel_tol=1e-12)):
            raise ValueError(f'Invalid relative error at amplitude {amplitude}')
        ratios[amplitude] = rel_rms
    candidates = {amplitude: ratios[amplitude] for amplitude in LOW_AMPLITUDES[1:]}
    best = min(candidates.values())
    cap = max(amplitude for amplitude, ratio in candidates.items() if ratio <= 1.10 * best)
    return cap, best, ratios


def _eligible_cases(cases, component, cap):
    bert = component == 'bert-layer0'
    boot_limit = 80 if bert else 96
    peak_limit = min(0.90, 1.35 * cap)
    required = ('heldout_short', 'heldout_mid', 'heldout_long') if bert else ('train:0',)
    return sorted((case for case in cases if case['cap'] == cap and case['boots'] <= boot_limit
                   and all(sample in case['samples'] and case['samples'][sample]['max_boot_peak'] <= peak_limit
                           for sample in required)),
                  key=lambda case: (case['sum_2_pow_k'], case['boots'], case['atten_noise_weight']))


def _select(args):
    cap, rel_min, ratios = _sweep_cap(read(args.q43))
    if cap not in CAPS:
        new_root = args.output/f'selected-cap-{cap:.2f}'
        options = [sys.executable, '-B', '-m', 'arranger.experiments.r19c_s2c_precision_speed_eval',
                   '--stage', 'mac', '--output', str(new_root), '--cap', str(cap),
                   '--assets', str(args.assets or args.output.parent/'r19a/mac-assets.json')]
        if not (new_root/'mac-summary.json').exists():
            subprocess.run(options, check=True)
    else:
        new_root = args.grid_root or args.output
    mac = read(new_root/'mac-summary.json')
    if mac['status'] != 'R19C_MAC_PASS':
        raise ValueError('The chosen cap requires a successful Mac preflight')
    models = mac['models']
    eligible = {component: _eligible_cases(item['cases'], component, cap)
                for component, item in models.items()}
    chosen = {model: rows[0] for model, rows in eligible.items() if rows}
    report = dict(status='R19C_SELECTED' if len(chosen) == len(MODELS) else 'R19C_BLOCKED_SWEEP_ADMISSION',
                  cap_selected=cap, rel_min=rel_min, rel_rms_by_amplitude=ratios,
                  amplitude_limit=min(0.90, 1.35 * cap), models=chosen,
                  cases={model: [case for case in item['cases'] if case['cap'] == cap] for model, item in models.items()},
                  eligible_counts={key: len(value) for key, value in eligible.items()})
    write(args.output/'selection.json', report)
    if len(chosen) != len(MODELS):
        raise ValueError('No qualifying candidate for one or more models under the measured guard')


def _settle_gpu(root):
    deadline = time.monotonic() + 30
    while True:
        try:
            _assert_a800(root)
            return
        except ValueError as error:
            if str(error) != 'The assigned A800 is occupied' or time.monotonic() >= deadline:
                raise
            time.sleep(1)


def _probes(root, runner):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner

    _assert_a800(root)
    out = root/'sweep-q43-low.json'
    directory = root/'probe-q43-low'
    directory.mkdir()
    code, elapsed, peak = _execute_runner([str(runner), '--amplitude-sweep', str(out), '--s2c-profile', S2C_PROFILE],
                                          directory, limit_memory=False)
    result = read(out)
    if (code or result.get('stage') != 'complete' or result['profile_id'] != S2C_PROFILE
            or (len(result['q_primes']), len(result['p_primes'])) != (43, 22)
            or result['q_bits'] != [q.bit_length() for q in result['q_primes']]):
        raise ValueError(f'q43 downward probe did not complete: {result.get("error")}')
    cap, _, _ = _sweep_cap(result)
    write(directory/'execution.json', dict(wall_s=elapsed, peak_mib=peak, runner_exit=code))
    print(f'q43: all seven lower amplitudes decoded, cap={cap:.2f}, output L{result["output_level"]}', flush=True)


def _operator_trace(path):
    operators = {}
    native = Counter()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row['event'] != 'compute':
                continue
            kind = row['op']
            entry = operators.setdefault(kind, dict(count=0, submission_ns=0))
            entry['count'] += 1
            entry['submission_ns'] += int(row['duration_ns'])
            if kind == 'Boot':
                native[(row['ordinal'], row['id'])] += 1
    return operators, native


class DirectRotationMemoryLimit(ValueError):
    pass


def _run_model(root, runner, component, stage_name, selected, rotation):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.kernels.layout import layout_from_record

    _assert_a800(root)
    compiled = _compiled_model(root, stage_name, selected)
    plan, plan_path, bundle, package, compilation = compiled
    expected = Counter((str(op['ordinal']), str(op['output'])) for phase in ('initialization', 'execution', 'finalization')
                       for op in plan[phase] if op.get('op') == 'boot')
    compilation.update(plan_instructions=sum(len(plan[phase]) for phase in ('initialization', 'execution', 'finalization')),
                       bundle_bytes=sum(path.stat().st_size for path in bundle.rglob('*') if path.is_file()))
    bert = component == 'bert-layer0'
    layout = layout_from_record(read(package/'interfaces/default.json')['outputs'][0]['layout']) if bert else None
    moduli = read(package/'config/moduli.json')
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json')]
    cases = {}
    for tag, metadata in selected['samples'].items():
        out = root/stage_name/'runs'/tag
        out.mkdir(parents=True)
        fixture = read(root/'stage'/stage_name/'samples'/f'{tag}.json')
        for section, key in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[section], plan[key], strict=True):
                row['value_id'] = value
        write(out/'fixture.json', fixture)
        cases[tag] = out, fixture, metadata
    if bert:
        for flag, filename in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'),
                               ('--decodeds', 'decoded.json'), ('--traces', 'runtime-trace.csv')):
            command.extend((flag, ','.join(str(out/filename) for out, _, _ in cases.values())))
    else:
        out, _, _ = cases['train:0']
        command.extend(str(out / filename) for filename in ('fixture.json', 'report.json', 'decoded.json'))
        command.extend(('--trace', str(out/'runtime-trace.csv')))
    command.extend(('--s2c-profile', S2C_PROFILE, '--bundle', str(bundle),
                    '--rotation-limit', str(selected['direct' if rotation == 'direct' else 'naf']['distinct_offsets'])))
    group = root/stage_name/'session'
    group.mkdir()
    code, wall, peak = _execute_runner(command, group, limit_memory=False)
    write(group/'execution.json', dict(wall_s=wall, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        with (group/'runner.log').open() as stream:
            tail = '\n'.join(stream.read().splitlines()[-8:])
        if rotation == 'direct' and re.search(r'Maximum pool size exceeded|cudaErrorMemoryAllocation|CUDA.*out of memory', tail, re.I):
            raise DirectRotationMemoryLimit(tail)
        raise ValueError(f'{component} runner exited {code}: {tail}')
    runs = []
    for tag, (out, fixture, metadata) in cases.items():
        report = read(out/'report.json')
        if (report['stage'] != 'complete' or report['native_boot_instructions'] != compilation['boots']
                or report['host_boot_instructions'] != 0 or report['actual_q_moduli'] != moduli['q_primes']
                or report['actual_p_moduli'] != moduli['p_primes'] or report['real_ternary_secret'] != 'PASS'):
            raise ValueError(f'{tag}: device Boot, exact moduli or key audit differs from the plan')
        ops, native = _operator_trace(out/'runtime-trace.csv.rank0.csv')
        if native != expected:
            raise ValueError(f'{tag}: native Boot ordinals or ValueIds changed')
        decoded = read(out/'decoded.json')
        metrics = (bert_metrics(fixture, decoded, layout, metadata['tokens']) if bert else
                   resnet_metrics(fixture, decoded, is_bert=False))
        if not bert and metrics['predicted_class'] != 6:
            raise ValueError('ResNet-20 train:0 class differs from the frozen 6')
        metrics.update(tag=tag, sample=metadata, boots=compilation['boots'], rotation_keys=len(report['rotation_key_basis']),
                       shared_setup_ms=report['shared_setup_ms'], shared_init_ms=report['shared_init_ms'],
                       sample_wall_ms=report['sample_wall_ms'], runtime=report['runtime_timing'], operators=ops,
                       native_key_audit={key: report[key] for key in ('main_secret_hw', 'ephemeral_secret_hw', 'max_eval_key_log2_pq')},
                       formal_security='NOT_MET', allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'])
        write(out/'metrics.json', metrics)
        runs.append(metrics)
        print(f'{tag}: {metrics["boots"]} native Boots, {metrics["runtime"]["online_execution_ms"] / 1000:.3f} s online', flush=True)
    if bert and len({(row['shared_setup_ms'], row['shared_init_ms']) for row in runs}) != 1:
        raise ValueError('BERT samples did not reuse one shared initialization')
    return dict(compilation=compilation, rotation=rotation, runs=runs, process_wall_s=wall, gpu_peak_mib=peak,
                tier2=_bert_tier2(runs) if bert else None, original_passes=sum(row['original_tolerance_passed'] for row in runs),
                formal_security='NOT_MET')


def _a800(args):
    import statistics

    root = args.root.resolve()
    runner = args.runner or args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
    if not os.access(runner, os.X_OK):
        raise ValueError('Expected the rebuilt standalone runner')
    if args.phase == 'probes':
        _probes(root, runner)
        return
    selection = read(root/'stage/selection.json')
    if selection['status'] != 'R19C_SELECTED':
        raise ValueError('A800 models require the measured amplitude and attenuation gate')
    result = dict(status='R19C_BLOCKED_A800', job=5473110, models={}, selection=selection,
                  probes={name: read(root/f'sweep-{name}.json') for name in ('q43', 'q50p25', 'q43-low')})
    try:
        bert = result['models']['bert-layer0'] = _run_model(root, runner, 'bert-layer0', 'bert-layer0',
                                                          selection['models']['bert-layer0'], 'naf_pow2')
        _settle_gpu(root)
        params = selection['models']['resnet20']
        try:
            resnet = _run_model(root, runner, 'resnet20', 'resnet20', params, 'direct')
        except DirectRotationMemoryLimit as error:
            result['direct_rotation_memory_failure'] = str(error)
            _settle_gpu(root)
            resnet = _run_model(root, runner, 'resnet20', 'resnet20-naf', params, 'naf_pow2')
        result['models']['resnet20'] = resnet
        bert_online = statistics.median(row['runtime']['online_execution_ms'] for row in bert['runs'])
        resnet_online = resnet['runs'][0]['runtime']['online_execution_ms']
        if bert_online < 5280 and resnet_online < 8340:
            result['status'] = ('R19C_BERT_TIER2_PASS' if bert['tier2']['passed'] else
                                'R19C_A800_COMPLETE_TIER2_MISS')
        else:
            result['status'] = 'R19C_BLOCKED_PERFORMANCE_GATE'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'select', 'a800'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--component', choices=MODELS)
    parser.add_argument('--cap', type=float)
    parser.add_argument('--q43', type=Path)
    parser.add_argument('--grid-root', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--build-root', type=Path)
    parser.add_argument('--runner', type=Path)
    parser.add_argument('--phase', choices=('probes', 'models'), default='probes')
    args = parser.parse_args(argv)
    if args.stage == 'mac':
        _mac(args)
    elif args.stage == 'select':
        _select(args)
    else:
        _a800(args)


if __name__ == '__main__':
    main()

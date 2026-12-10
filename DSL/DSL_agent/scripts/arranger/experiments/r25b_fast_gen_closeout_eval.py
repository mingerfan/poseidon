"""Mac-only R25b benchmarks using the authorized, locally staged model assets."""

import argparse
import ast
import ctypes
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from unittest.mock import patch
import os

import numpy as np

from arranger import plan, transformer_tensor
from arranger.calibration_fast import calibrate_transformer_fast
from arranger.experiments import r25a_incremental_cost_and_fast_gen_eval as reference
from arranger.export.gpu import PoseidonGpuProfile, _gpu_program


MATRIX = {
    'B1': ('resnet20', 'bert', 'qwen'),
    'B2': ('resnet20', 'bert', 'qwen'),
    'B3': ('bert', 'qwen'),
    'B4': ('resnet20', 'bert'),
}
CACHE_LIMIT = 8*2**20
RSS_LIMIT = 4*reference.GIB


def mac_gate(baselines, *, tests_passed, peak_rss_bytes):
    complete = all(len(baselines.get(group, ())) == len(models) for group, models in MATRIX.items())
    admitted = reference.mac_gate(baselines, tests_passed=tests_passed and complete,
                                  peak_rss_bytes=peak_rss_bytes)
    return admitted


def stage_verdict(gate):
    if not gate['equivalent']:
        return 'R25B_MAC_BLOCKED'
    return 'R25B_MAC_PASS' if gate['speed_targets_met'] else 'R25B_MAC_PARTIAL'


def _b1(program, weights, frozen, schedule, model):
    source, frozen = reference._source_and_frozen(program, frozen)
    _, program = _gpu_program(source, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_token')
    row = reference._b1(program, weights, frozen, schedule)
    cache = max(candidate['incremental']['cache_bytes'] for candidate in row['candidates'])
    row.update(cache_bytes=cache, speed_target_met=(cache < CACHE_LIMIT and row['hit_rate'] >= .8
               and row['speedup'] >= (2.5 if model == 'bert' else 4.0)))
    return row


def _b2(program, weights, frozen, inputs, output, schedule, model):
    # The reference uses whole-graph peak observation and independent two-pass package verification.
    # Capture the arrays from the timed runs so the numerical audit compares the actual planners.
    measurements = []
    observe = plan.collect_calibration_peaks

    def collect(*args, **kwargs):
        result = observe(*args, **kwargs)
        measurements.append((np.asarray(result), kwargs.get('observe_nodes')))
        return result

    with patch.object(plan, 'collect_calibration_peaks', collect):
        row = reference._b2(program, weights, frozen, inputs, output, schedule, require_speed=False)
    if len(measurements) < 2 or len(measurements) % 2:
        raise ValueError('Expected a peak collection for each repack arm')
    old, new = measurements[:len(measurements)//2], measurements[len(measurements)//2:]
    peak_diff = 0.
    for (expected, _), (actual, subset) in zip(old, new, strict=True):
        if subset is not None:
            selected = sorted(subset)
            expected, actual = expected[selected], actual[selected]
        peak_diff = max(peak_diff, float(np.max(np.abs(expected-actual), initial=0.)))
    packages = sorted(output.glob('*/*/config/refresh_plan.json'))
    if len(packages) != 2:
        raise ValueError('Expected two independently planned packages')
    old_plan, new_plan = map(reference._read, packages)

    def comparable(plan):
        excluded = ('timing', 'replay', 'candidates', 'boot_sensitivities')
        return dict({key: value for key, value in plan.items() if key not in excluded},
                    replay={key: value for key, value in plan['replay'].items() if key != 'apply_s'},
                    candidates={name: {key: value for key, value in candidate.items()
                                       if key != 'seconds' and not key.endswith('_s')}
                                for name, candidate in plan['candidates'].items()})

    first, second = (value['boot_sensitivities'] for value in (old_plan, new_plan))
    same_sites = first.keys() == second.keys() and all(first[key].keys() == second[key].keys() for key in first)
    diff = max((abs(first[key][field]-second[key][field]) for key in first for field in first[key]),
               default=0.) if same_sites else None
    ratio = row['speedup']
    row.update(peak_max_abs_diff=peak_diff, sensitivity_max_abs_diff=diff,
               samples=len(next(iter(inputs.values()))), boot_sites=len(first),
               equivalent=row['equivalent'] and comparable(old_plan) == comparable(new_plan)
               and same_sites and peak_diff <= 1e-12 and diff <= 1e-12,
               speed_target_met=(ratio['peaks'] >= 1.6 and ratio['package_verify'] >= 1.5
                                 and ratio['total'] >= (1.5 if model == 'bert' else 1.35)))
    return row


def _bert_layerwise_forward(program, weights, inputs, actual, expected, *, chunk_size, layer_count=12):
    """Replay each calibrated layer from the same canonical exact inputs."""
    hidden = [f'h{index}' for index in range(layer_count+1)]
    positions = {name: index+1 for index, op in enumerate(program.ops) for name in op.outputs}
    boundaries = [max(positions['h0'], positions['m0']), *(positions[name] for name in hidden[1:])]
    if (len(program.params) != 2 or program.outputs != (hidden[-1],)
            or boundaries != sorted(set(boundaries)) or boundaries[-1] != len(program.ops)):
        raise ValueError('Expected consecutive BERT encoder layers and one shared attention mask')

    canonical = replace(program, ops=tuple(
        replace(op, attrs=dict(op.attrs, shift=0.0, steps=0, inv_scale=1.0))
        if op.kind == 'softmax' else op for op in program.ops))
    prefix = replace(canonical, ops=canonical.ops[:boundaries[0]], outputs=('h0', 'm0'))

    def layers(source):
        for index, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            yield replace(source, ops=source.ops[start:stop], outputs=(hidden[index+1],), params=(
                replace(source.params[0], name=hidden[index]), replace(source.params[1], name='m0')))

    layer_programs = tuple(zip(layers(canonical), layers(actual), layers(expected), strict=True))
    rows = [dict(layer=index, input=hidden[index], output=hidden[index+1], samples=0,
                 max_abs_diff=0., max_tolerance_ratio=0., violations=0)
            for index in range(layer_count)]
    run = transformer_tensor.run
    sample_count = len(next(iter(inputs.values())))
    for start in range(0, sample_count, chunk_size):
        batch = {key: value[start:start+chunk_size] for key, value in inputs.items()}
        state, mask = run(prefix, weights, batch, act_mode='exact')
        for (exact_layer, fast_layer, ref_layer), row in zip(layer_programs, rows, strict=True):
            layer_inputs = {row['input']: state, 'm0': mask}
            observed = run(fast_layer, weights, layer_inputs, act_mode='program')
            baseline = run(ref_layer, weights, layer_inputs, act_mode='program')
            if observed.shape != baseline.shape:
                raise ValueError(f"BERT layer {row['layer']} output shapes differ")
            delta = np.abs(observed-baseline)
            limit = 1e-10 + 1e-10*np.abs(baseline)
            row['samples'] += len(state)
            row['max_abs_diff'] = max(row['max_abs_diff'], float(delta.max()))
            row['max_tolerance_ratio'] = max(row['max_tolerance_ratio'], float((delta/limit).max()))
            row['violations'] += int(np.count_nonzero(delta > limit))
            if row['layer']+1 < layer_count:
                state = run(exact_layer, weights, layer_inputs, act_mode='exact')
    return dict(program_forward=all(row['samples'] == sample_count and not row['violations'] for row in rows),
                max_forward_abs_diff=max(row['max_abs_diff'] for row in rows),
                forward_check_mode='layerwise_exact_inputs', layers=rows)


def _b3(program, weights, inputs, model):
    if model == 'bert':
        from arranger.experiments.r22a_bert_full_e2e_eval import calibrate_full_transformer_program as three_pass
        policy, chunk_size = 'bert_compact', 6
    else:
        from arranger.experiments.r22b_qwen2_full_e2e_eval import calibrate_qwen_program as three_pass
        policy, chunk_size = 'qwen_dynamic', 23
    collection = 0.
    run = transformer_tensor.run

    def measure(*args, **kwargs):
        nonlocal collection
        result, elapsed = reference._timed(run, *args, **kwargs)
        collection += elapsed
        return result

    with patch.object(transformer_tensor, 'run', measure):
        expected, total_old = reference._timed(three_pass, program, weights, inputs, chunk_size=chunk_size)
    actual, total_new = reference._timed(calibrate_transformer_fast, program, weights, inputs,
                                         policy=policy, chunk_size=chunk_size)
    stats = actual[2]
    # Keep the existing field and grid checks. An empty batch list skips their chained BERT replay.
    check_inputs = {key: value[:0] for key, value in inputs.items()} if model == 'bert' else inputs
    checks = reference.calibration_equivalence(weights, check_inputs, actual, expected, chunk_size=chunk_size)
    if model == 'bert':
        checks.update(_bert_layerwise_forward(program, weights, inputs, actual[0], expected[0],
                                              chunk_size=chunk_size))
        checks['equivalent'] &= checks['program_forward']
    else:
        checks['forward_check_mode'] = 'chained'
    one_pass = stats['forward_passes'] == 1 and not stats['fallback_second_pass']
    total_speed, collection_speed = total_old/total_new, collection/stats['collection_s']
    return dict(checks, equivalent=checks['equivalent'] and one_pass,
                speed_target_met=(total_speed if model == 'bert' else collection_speed) >= 2.2,
                reference_s=total_old, optimized_s=total_new, speedup=total_speed,
                reference_collection_s=collection, collection_speedup=collection_speed,
                samples=len(next(iter(inputs.values()))), chunk_size=chunk_size,
                **{key: stats[key] for key in ('collection_s', 'fit_s', 'forward_passes',
                                              'fallback_second_pass', 'score_cache_bytes')})


def _b4(program, weights, frozen, output):
    row = reference._b4(program, weights, frozen, output)
    plans = [reference._read(output/mode/'refresh/contract.json')['refresh_plan']
             for mode in ('full_dag', 'incremental_summary')]
    ignored = {'timing', 'candidates', 'incremental_cost'}
    # Candidate diagnostics contain wall clocks. Compare every other stable plan field.
    same = {k: v for k, v in plans[0].items() if k not in ignored} == {
        k: v for k, v in plans[1].items() if k not in ignored}
    sources = [next((output/mode/'emit').rglob('model.py'))
               for mode in ('full_dag', 'incremental_summary')]
    same_emit = ast.dump(ast.parse(sources[0].read_text())) == ast.dump(ast.parse(sources[1].read_text()))
    cache = row['incremental']['cache_bytes']
    return dict(row, cache_bytes=cache, emitted_model_equivalent=same_emit,
                equivalent=row['equivalent'] and same and same_emit and cache < CACHE_LIMIT)


def _worker(args):
    asset = reference._read(args.assets)[args.model]
    if args.group == 'B3' and args.model == 'bert':
        asset = dict(asset, weights=asset['initial_weights'], calibration_keys={}, calibration_count=12)
    program, weights, table, inputs = reference._assets(
        asset, calibration=args.group in ('B2', 'B3'), initial=args.group == 'B3')
    schedule = asset['conv_schedule']
    if args.group == 'B1':
        row = _b1(program, weights, table, schedule, args.model)
    elif args.group == 'B2':
        # repack_program accepts the source header at 16K and selects the 32K q50p25 target.
        program = replace(program, header=replace(program.header, slots=16384))
        weights = {key: np.asarray(value, dtype=np.float64) for key, value in weights.items()}
        for value in weights.values():
            value.flags.writeable = False
        row = _b2(program, weights, table, inputs, args.output, schedule, args.model)
    elif args.group == 'B3':
        row = _b3(program, weights, inputs, args.model)
    else:
        row = _b4(program, weights, table, args.output)
    reference._write(args.output/'metrics.json', dict(row, model=args.model, peak_rss_bytes=reference._peak()))


class _ProcessUsage(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_ubyte*16),
                *((field, ctypes.c_uint64) for field in (
                    'user_time', 'system_time', 'pkg_idle_wkups', 'interrupt_wkups', 'pageins',
                    'wired_size', 'resident_size', 'phys_footprint', 'start_time', 'exit_time'))]


def _run_worker(command, log):
    usage = _ProcessUsage()
    libproc = ctypes.CDLL('/usr/lib/libproc.dylib')
    resource_usage = libproc.proc_pid_rusage
    resource_usage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_ProcessUsage)]
    resource_usage.restype = ctypes.c_int
    peak = 0
    with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as child:
        while child.poll() is None:
            if resource_usage(child.pid, 0, ctypes.byref(usage)) == 0:
                peak = max(peak, usage.resident_size)
            if peak > RSS_LIMIT:
                child.kill()
                return child.wait(), peak
            sleep(.05)
        return child.returncode, peak


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tests-passed', action='store_true')
    parser.add_argument('--group', choices=MATRIX)
    parser.add_argument('--model', choices=MATRIX['B1'])
    args = parser.parse_args(argv)
    if sys.platform != 'darwin' or any(os.environ.get(name) != '1' for name in reference.THREADS):
        parser.error('Run on Mac with all three thread-count variables set to 1')
    if args.group:
        if args.model not in MATRIX[args.group]:
            parser.error('Invalid model for benchmark group')
        return _worker(args)
    if not args.tests_passed:
        parser.error('Finish the R25b and existing regression suites before benchmarking')

    results = {}
    started = monotonic()
    for group, models in MATRIX.items():
        results[group] = []
        for name in models:
            directory = args.output/group/name
            directory.mkdir(parents=True, exist_ok=False)
            command = [sys.executable, '-B', '-m', __spec__.name, '--assets', str(args.assets),
                       '--output', str(directory), '--group', group, '--model', name]
            log_path = directory/'worker.log'
            print(f'{group} {name}: starting', flush=True)
            with log_path.open('w') as log:
                code, observed = _run_worker(command, log)
            if code or observed > RSS_LIMIT:
                row = dict(equivalent=False, speed_target_met=False, model=name,
                           peak_rss_bytes=observed, worker_returncode=code, log=str(log_path))
            else:
                row = reference._read(directory/'metrics.json')
                row['peak_rss_bytes'] = max(observed, row['peak_rss_bytes'])
                row['equivalent'] &= row['peak_rss_bytes'] <= RSS_LIMIT
            results[group].append(row)
            print(f"{group} {name}: equivalent={row['equivalent']}, speed={row['speed_target_met']}", flush=True)
            if not row['equivalent']:
                break
        if any(not row['equivalent'] for row in results[group]):
            break
    peak = max([reference._peak(), *(row['peak_rss_bytes'] for rows in results.values() for row in rows)])
    gate = mac_gate(results, tests_passed=True, peak_rss_bytes=peak)
    summary = dict(status=stage_verdict(gate), gate=gate, benchmarks=results, peak_rss_bytes=peak,
                   formal_security='NOT_MET', wall_s=monotonic()-started)
    reference._write(args.output/'mac-summary.json', summary)
    print(summary['status'], flush=True)


if __name__ == '__main__':
    main()

"""Mac-only comparisons for incremental planning, export and calibration."""

import argparse
from dataclasses import asdict, replace
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

from arranger import plan as planner
from arranger.calibration_fast import calibrate_transformer_fast
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.export.transformer_package import entry, points
from arranger.incremental_cost import IncrementalCostEngine
from arranger.kernels import approx
from arranger.pipeline import ModularPipeline
from arranger.pipeline_config import PipelineConfig
from arranger.transformer_tensor import run

PROFILE = 'poseidon_gpu32768_s2c_q50p25'
GIB = 2**30
PLAN_FIELDS = ('boots', 'cuts', 'boot_nodes', 'substitutions', 'outputs', 'boot_atten_k',
               'boot_atten_factors', 'boot_xavg_p')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')


def _peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _timed(fn, *args, **kwargs):
    started = monotonic()
    value = fn(*args, **kwargs)
    return value, monotonic()-started


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix+'.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def _read(path):
    return json.loads(Path(path).read_text())


def mac_gate(baselines, *, tests_passed, peak_rss_bytes, prohibited_actions=0):
    """Keep exactness and performance as separate admission results."""
    complete = all(baselines.get(name) for name in ('B1', 'B2', 'B3', 'B4'))
    results = [row for group in baselines.values() for row in group]
    exact = (complete and tests_passed and peak_rss_bytes <= 4*GIB and not prohibited_actions
             and all(row['equivalent'] for row in results))
    return dict(equivalent=bool(exact), speed_targets_met=bool(exact and all(
        row['speed_target_met'] for row in results)))


def stage_verdict(gate):
    if not gate['equivalent']:
        return 'R25A_MAC_BLOCKED'
    return 'R25A_MAC_PASS' if gate['speed_targets_met'] else 'R25A_MAC_PARTIAL'


def _within(value, reference, tolerance):
    value, reference = np.asarray(value), np.asarray(reference)
    return bool(value.shape == reference.shape
                and np.all(np.abs(value-reference) <= tolerance + tolerance*np.abs(reference)))


def _point_eval(record, grid):
    from arranger.kernels.poly import cheb_eval

    method = record['method']
    if method == 'exact':
        return approx.function(record['fn'], grid)
    if method == 'cheb':
        lo, hi = record['domain']
        return cheb_eval(None, grid*(2/(hi-lo))-(hi+lo)/(hi-lo), record['coefficients'])
    return approx.evaluate(None, grid, record['fn'], method, record['domain'],
                           record['coefficients'], iters=record.get('iters') or 0)


def calibration_equivalence(weights, inputs, current, reference, *, chunk_size=100):
    fast_program, fast_table, fast_rows = current
    ref_program, ref_table, ref_rows = reference
    exact, values, metadata, grid_ok = True, True, fast_table.keys() == ref_table.keys(), True
    max_coeff_abs_diff, max_grid_abs_diff = 0.0, 0.0
    before_softmax = True
    for fast_op, ref_op in zip(fast_program.ops, ref_program.ops, strict=True):
        name = fast_op.outputs[0]
        if fast_op.kind == 'softmax':
            before_softmax = False
            exact &= fast_op.attrs['steps'] == ref_op.attrs['steps']
            for field in ('scores', 'shift', 'exp_domain'):
                exact &= _within(fast_rows[name][field], ref_rows[name][field], 0.0)
            for field in ('row_sums', 'inv_scale', 'inv_domain', 'step_domain', 'final_domain'):
                values &= _within(fast_rows[name][field], ref_rows[name][field], 1e-12)
        elif fast_op.kind in ('act', 'layernorm', 'rmsnorm'):
            point = name + ('::act' if fast_op.kind == 'act' else '::rsqrt')
            for field in ('observed', 'domain'):
                if before_softmax:
                    exact &= _within(fast_rows[point][field], ref_rows[point][field], 0.0)
                else:
                    values &= _within(fast_rows[point][field], ref_rows[point][field], 1e-12)
    for point in fast_table.keys() & ref_table.keys():
        a, b = fast_table[point], ref_table[point]
        skip = ('coefficients', 'domain')
        metadata &= {k: v for k, v in a.items() if k not in skip} == {
            k: v for k, v in b.items() if k not in skip}
        if 'coefficients' not in a or 'coefficients' not in b:
            metadata &= ('coefficients' in a) == ('coefficients' in b)
            continue
        a_coeff, b_coeff = np.asarray(a['coefficients']), np.asarray(b['coefficients'])
        if a_coeff.shape != b_coeff.shape:
            metadata = False
            continue
        max_coeff_abs_diff = max(max_coeff_abs_diff, float(np.max(np.abs(a_coeff-b_coeff), initial=0)))
        lo, hi = max(a['domain'][0], b['domain'][0]), min(a['domain'][1], b['domain'][1])
        if lo >= hi:
            grid_ok = False
            continue
        grid = np.linspace(lo, hi, 257)
        estimated, expected = _point_eval(a, grid), _point_eval(b, grid)
        grid_ok &= _within(estimated, expected, 1e-11)
        max_grid_abs_diff = max(max_grid_abs_diff, float(np.max(np.abs(estimated-expected))))
    forward = True
    max_forward_abs_diff = 0.0
    for start in range(0, len(next(iter(inputs.values()))), chunk_size):
        batch = {name: value[start:start+chunk_size] for name, value in inputs.items()}
        current_y, reference_y = run(fast_program, weights, batch), run(ref_program, weights, batch)
        actual = current_y if isinstance(current_y, list) else [current_y]
        expected = reference_y if isinstance(reference_y, list) else [reference_y]
        for a, b in zip(actual, expected, strict=True):
            forward &= _within(a, b, 1e-10)
            max_forward_abs_diff = max(max_forward_abs_diff, float(np.max(np.abs(a-b))))
    return dict(equivalent=bool(exact and values and metadata and grid_ok and forward),
                exact_fields=bool(exact), approximate_fields=bool(values),
                polynomial_metadata=bool(metadata), polynomial_grid=bool(grid_ok),
                program_forward=bool(forward), max_coeff_abs_diff=max_coeff_abs_diff,
                max_grid_abs_diff=max_grid_abs_diff, max_forward_abs_diff=max_forward_abs_diff)


def frozen_points(program):
    return {**points(program), **{
        op.outputs[0]: entry(op.attrs, op) for op in program.ops if op.kind == 'act'
    }}


def _source_and_frozen(program, table):
    source = print_program(program)
    renamed = {name: new for left, right in zip(program.ops, parse(source).ops, strict=True)
               for name, new in zip(left.outputs, right.outputs, strict=True)}
    rebound = {}
    for key, value in table.items():
        output, delimiter, role = key.partition('::')
        rebound[renamed.get(output, output)+delimiter+role] = value
    return source, rebound


def _equivalent_plan(first, second):
    a, left, p = first[:3]
    b, right, q = second[:3]
    return (all(a.get(key) == b.get(key) for key in PLAN_FIELDS)
            and p.boot_nodes == q.boot_nodes
            and abs(p.latency_us-q.latency_us) <= 1e-9
            and left.stats()['counts'] == right.stats()['counts']
            and left.stats()['rot_steps'] == right.stats()['rot_steps'])


def _adjacent(program, frozen):
    variants = [(program, frozen)]
    for index, op in enumerate(program.ops):
        if op.kind not in ('act', 'softmax'):
            continue
        key = 'exp_deg' if op.kind == 'softmax' else 'deg'
        if op.attrs.get(key) is None:
            continue
        for delta in (2, 4, 6, 8):
            changed = replace(op, attrs=dict(op.attrs, **{key: op.attrs[key] + delta}))
            variant = replace(program, ops=program.ops[:index]+(changed,)+program.ops[index+1:])
            updated = dict(frozen)
            output = op.outputs[0]
            updated.update({name: value for name, value in frozen_points(variant).items()
                            if name == output or name.startswith(f'{output}::')})
            variants.append((variant, updated))
            if len(variants) == 5:
                return variants
    raise ValueError('The workload needs candidates with a modifiable polynomial degree')


def _b1(program, weights, frozen, schedule):
    engine = IncrementalCostEngine()
    rows = []
    for candidate, table in _adjacent(program, frozen):
        options = dict(profile=PROFILE, frozen_approximations=table, conv_schedule=schedule)
        base, base_s = _timed(planner.plan_program, candidate, weights, **options)
        optimized, optimized_s = _timed(engine.evaluate_program, candidate, weights, **options)
        rows.append(dict(full_dag_s=base_s, incremental_s=optimized_s,
                         equivalent=_equivalent_plan(base, optimized), incremental=asdict(optimized[3])))
        del base, optimized
    adjacent = rows[1:]
    base_mean = sum(row['full_dag_s'] for row in adjacent)/len(adjacent)
    optimized_mean = sum(row['incremental_s'] for row in adjacent)/len(adjacent)
    hits = sum(row['incremental']['statement_hits'] for row in adjacent)
    statements = len(program.ops)*len(adjacent)
    speed = base_mean/optimized_mean
    return dict(equivalent=all(row['equivalent'] for row in rows), speed_target_met=speed >= 2.5 and
                hits/statements >= .8, speedup=speed, hit_rate=hits/statements,
                full_dag_adjacent_mean_s=base_mean, incremental_adjacent_mean_s=optimized_mean, candidates=rows)


def _two_pass(run_package, slots, plan, expected_calls, expected_outputs, *, frontend_normalize, profile):
    _, recorder, _ = planner.record_dag(run_package, slots, frontend_normalize=frontend_normalize, profile=profile)
    if recorder.calls != expected_calls or recorder.output_nodes != expected_outputs:
        raise planner.PlanError("The package's call sequence differs from arranger's lowering")
    return planner.verify(run_package, slots, plan, profile=profile)


def _measure_repack(program, weights, table, calibration, directory, schedule, *, reference=False):
    from contextlib import ExitStack
    from arranger.export.gpu import repack_program

    profile = 's2c_q50p25'
    calls = dict(lower=0.0, peaks=0.0, placement=0.0, periods=0.0, sensitivity=0.0, package_verify=0.0)
    functions = dict(lower='_record_candidate', peaks='collect_calibration_peaks',
                     placement='_choose_placement', periods='collect_static_periods',
                     sensitivity='_apply_sensitivity_attenuation', package_verify='_verify_package_and_calls')

    def instrument(name, fn):
        def measured(*args, **kwargs):
            result, seconds = _timed(fn, *args, **kwargs)
            calls[name] += seconds
            return result
        return measured

    with ExitStack() as stack:
        if reference:
            original = planner.plan_program

            def plan_legacy(*args, **kwargs):
                return original(*args, **kwargs, _reuse_tape=False)

            stack.enter_context(patch.object(planner, 'plan_program', plan_legacy))
        for name, attr in functions.items():
            fn = _two_pass if reference and name == 'package_verify' else getattr(planner, attr)
            stack.enter_context(patch.object(planner, attr, instrument(name, fn)))
        source, rebound = _source_and_frozen(program, table)
        return_value, seconds = _timed(
            repack_program, source, weights, rebound, directory,
            scale_mode=profile, calibration_inputs=calibration, conv_schedule=schedule,
            boot_atten_mode='xavg_sens', token_layout='multi_token',
        )
    calls['total'] = seconds
    return return_value, calls


def _b2(program, weights, frozen, calibration, directory, schedule, *, require_speed=True):
    old, old_times = _measure_repack(program, weights, frozen, calibration, directory/'full', schedule, reference=True)
    gc.collect()
    new, new_times = _measure_repack(program, weights, frozen, calibration, directory/'optimized', schedule)
    gc.collect()
    expected, actual = (_read(package/'config/refresh_plan.json') for package in (old, new))
    matches = all(actual.get(key) == expected.get(key) for key in PLAN_FIELDS)
    matches &= {k: v for k, v in actual['replay'].items() if k != 'apply_s'} == {
        k: v for k, v in expected['replay'].items() if k != 'apply_s'}
    arrays = [calibration[p.name][:1] for p in program.params]
    with planner._Package(old) as loaded:
        reference_y = loaded.runtime.run_numpy(weights, arrays)
    del loaded
    gc.collect()
    with planner._Package(new) as loaded:
        actual_y = loaded.runtime.run_numpy(weights, arrays)
    differences = [float(np.max(np.abs(a-b), initial=0.0))
                   for a, b in zip(actual_y, reference_y, strict=True)]
    ratios = {key: old_times[key]/new_times[key] for key in ('total', 'peaks', 'package_verify') if new_times[key]}
    return dict(equivalent=matches and max(differences) <= 1e-12,
                speed_target_met=not require_speed or all(ratios.get(key, 0) >= 1.6
                    for key in ('total', 'peaks', 'package_verify')),
                full_dag_s=old_times, optimized_s=new_times, speedup=ratios, ideal_max_abs_diff=max(differences))


def _b3(program, weights, calibration, policy):
    if policy == 'bert_compact':
        from arranger.experiments.r22a_bert_full_e2e_eval import calibrate_full_transformer_program as reference
    else:
        from arranger.experiments.r22b_qwen2_full_e2e_eval import calibrate_qwen_program as reference

    size = 100 if policy == 'bert_compact' else 32
    expected, reference_s = _timed(reference, program, weights, calibration, chunk_size=size)
    actual, optimized_s = _timed(calibrate_transformer_fast, program, weights, calibration,
                                 policy=policy, chunk_size=size)
    comparison = calibration_equivalence(weights, calibration, actual, expected, chunk_size=size)
    diagnostics = actual[2]
    one_pass = diagnostics['forward_passes'] == 1 and not diagnostics['fallback_second_pass']
    speed = reference_s/optimized_s
    return dict(comparison, reference_s=reference_s, optimized_s=optimized_s, speedup=speed,
                speed_target_met=one_pass and speed >= 2.2, samples=len(next(iter(calibration.values()))),
                **{key: diagnostics[key] for key in
                   ('forward_passes', 'fallback_second_pass', 'chunks_run', 'score_cache_bytes')})


def _b4(program, weights, frozen, output, hecate_opt=None):
    config = PipelineConfig.default().with_overrides([
        'intake.mode=external_ptdsl', 'synthesis.mode=off', 'emit.emitter=hecate_py',
    ])
    source, rebound = _source_and_frozen(program, frozen)
    weights_file = output/'weights.npz'
    np.savez(weights_file, **weights)
    plans = []
    emitted = []
    stop = 'compile' if hecate_opt else 'emit'
    for mode in ('full_dag', 'incremental_summary'):
        root = output/mode
        selected = config.with_overrides([f'synthesis.cost_engine={mode}'])
        pipeline = ModularPipeline(selected)
        contracts = pipeline.run(output_dir=root, stop_after=stop, hecate_opt=hecate_opt,
                                 inputs=dict(program_text=source, approximations=rebound), weights=weights_file)
        plan = _read(root/'refresh/contract.json')['refresh_plan']
        provenance = _read(root/'pipeline-provenance.json')
        if provenance['config']['synthesis']['cost_engine'] != mode:
            raise ValueError('Pipeline provenance disagrees with the selected cost engine')
        if contracts['refresh'].refresh_plan['boots'] != plan['boots']:
            raise ValueError('Refresh contract serialization changed the plan')
        package = contracts['emit'].package_dir
        emitted.append([_read(package/path) for path in
                        ('interfaces/default.json', 'config/weight_schema.json', 'config/approximations.json')])
        if stop == 'compile' and contracts['compile'].runtime_plan_path is None:
            raise ValueError('The compile stage produced no RuntimePlan')
        plans.append(plan)
    return dict(equivalent=all(plans[0].get(key) == plans[1].get(key) for key in PLAN_FIELDS)
                and emitted[0] == emitted[1] and 'incremental_cost' in plans[1], speed_target_met=True,
                boots=plans[1]['boots'], last_stage=stop, incremental=plans[1]['incremental_cost'])


def _assets(spec, *, calibration, initial=False):
    from arranger.dsl.typecheck import referenced_weights

    program = parse(Path(spec.get('initial_program', spec['program']) if initial else spec['program']).read_text())
    with np.load(spec['weights'], allow_pickle=False) as archive:
        weights = {key: archive[key] for key in referenced_weights(program)}
    for value in weights.values():
        value.flags.writeable = False
    table = None if initial else _read(spec['approximations']) if 'approximations' in spec else frozen_points(program)
    inputs = None
    if calibration:
        path = Path(spec['calibration'])
        frozen_training_sample = spec.get('calibration_sample') == 'train:0' and path.name == 'input.npz'
        if (path.name != 'calibration.npz' and not frozen_training_sample) or not path.is_file():
            raise FileNotFoundError(f'Expected the authorized calibration archive at {path}')
        with np.load(path, allow_pickle=False) as archive:
            keys = spec.get('calibration_keys', {})
            inputs = {param.name: archive[keys.get(param.name, param.name)] for param in program.params}
        if 'calibration_count' in spec:
            inputs = {key: value[:spec['calibration_count']] for key, value in inputs.items()}
    return program, weights, table, inputs


def _synthetic_search(model):
    header = '@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)'
    weights = {}
    if model == 'resnet20':
        lines = ['def convolution_candidate(x: Cipher[1,2,8,8]):', '    p = pack(x, layout="mux")']
        for i in range(4):
            source = 'p' if i == 0 else f'y{i-1}'
            lines.extend((f'    c{i} = conv2d({source}, w=W["w{i}"], stride=(1,1), pad=(1,1))',
                          f'    y{i} = act(c{i}, fn="relu", method="cheb", deg=15, domain=(-1.0,1.0))'))
            weights[f'w{i}'] = .04*np.cos(np.arange(36).reshape(2, 2, 3, 3)*.37+i)
        lines.extend(('    out = mean(y3, axis=(2,3), keepdim=False)', '    return out'))
    else:
        lines = ['def token_candidate(x: Cipher[1,8,16]):', '    p = pack(x, layout="multi_token")']
        norm = 'rmsnorm' if model == 'qwen' else 'layernorm'
        mask = 'causal' if model == 'qwen' else 'all'
        for i in range(4):
            source = 'p' if i == 0 else f'y{i-1}'
            lines.extend((f'    n{i} = {norm}({source}, eps=1e-5, rsqrt_method="remez", '
                          'rsqrt_domain=(0.01,2.0), rsqrt_deg=15, rsqrt_fit="relative")',
                          f'    a{i} = matmul(n{i}, n{i}, transpose_b=True, heads=2, kv_heads=2, scale=0.25)',
                          f'    s{i} = softmax(a{i}, keep="{mask}", exp_method="cheb", exp_domain=(-3.0,3.0), '
                          'exp_deg=11, inv_method="remez", inv_domain=(0.01,10.0), inv_deg=15)',
                          f'    c{i} = matmul(s{i}, n{i}, transpose_b=False, heads=2, kv_heads=2)',
                          f'    y{i} = act(c{i}, fn="gelu", method="cheb", deg=15, domain=(-2.0,2.0))'))
        lines.append('    return y3')
    program = parse('\n'.join((header, *lines))+'\n')
    for value in weights.values():
        value.flags.writeable = False
    return program, weights, frozen_points(program), None


def _worker(args):
    from arranger.export.gpu import _gpu_program, PoseidonGpuProfile

    spec = _read(args.assets).get(args.model, {})
    fallback = None
    try:
        program, weights, frozen, calibration = _assets(
            spec, calibration=args.group in ('B2', 'B3'), initial=args.group == 'B3')
    except (FileNotFoundError, KeyError) as exc:
        if args.group != 'B1':
            raise
        fallback = str(exc)
        program, weights, frozen, calibration = _synthetic_search(args.model)
    schedule = spec.get('conv_schedule', 'factorized_cyclic' if args.model == 'resnet20' else 'standard')
    if args.group == 'B1':
        source, frozen = _source_and_frozen(program, frozen)
        _, program = _gpu_program(source, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_token')
        row = _b1(program, weights, frozen, schedule)
    elif args.group == 'B2':
        row = _b2(program, weights, frozen, calibration, args.output, schedule,
                  require_speed=args.model != 'resnet20')
    elif args.group == 'B3':
        row = _b3(program, weights, calibration, spec['policy'])
    else:
        row = _b4(program, weights, frozen, args.output, hecate_opt=spec.get('hecate_opt'))
    _write(args.output/'metrics.json', dict(row, model=args.model, peak_rss_bytes=_peak(),
                                          synthetic_fallback=fallback))


def _run_bounded(command, log):
    peak = 0
    with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as worker:
        while worker.poll() is None:
            observed = subprocess.run(['/bin/ps', '-o', 'rss=', '-p', str(worker.pid)],
                                      capture_output=True, text=True, check=False).stdout.strip()
            if observed:
                peak = max(peak, int(observed)*1024)
            if peak > 4*GIB:
                worker.kill()
                return worker.wait(), peak
            sleep(.1)
        return worker.returncode, peak


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tests-passed', action='store_true')
    parser.add_argument('--group', choices=('B1', 'B2', 'B3', 'B4'))
    parser.add_argument('--model')
    args = parser.parse_args(argv)
    if sys.platform != 'darwin' or any(os.environ.get(name) != '1' for name in THREADS):
        parser.error('Run on Mac with all three thread-count variables set to 1')
    if args.group:
        return _worker(args)
    if not args.tests_passed:
        parser.error('Finish the regression suite before benchmarking')
    models = ('resnet20', 'bert', 'qwen')
    groups = {'B1': models, 'B2': models, 'B3': models[1:], 'B4': models[:1]}
    results = {}
    for group, names in groups.items():
        results[group] = []
        for name in names:
            directory = args.output/group/name
            directory.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, '-B', '-m', __name__ if __name__ != '__main__' else __spec__.name,
                       '--assets', str(args.assets), '--output', str(directory), '--group', group, '--model', name]
            with (directory/'worker.log').open('w') as log:
                exit_code, observed_rss = _run_bounded(command, log)
            if exit_code:
                row = dict(model=name, equivalent=False, speed_target_met=False,
                           worker_returncode=exit_code, log=str(directory/'worker.log'), peak_rss_bytes=observed_rss)
            else:
                row = _read(directory/'metrics.json')
                row['peak_rss_bytes'] = max(row['peak_rss_bytes'], observed_rss)
                row['equivalent'] &= row['peak_rss_bytes'] <= 4*GIB
            results[group].append(row)
            if not row['equivalent']:
                break
        if any(not row['equivalent'] for row in results[group]):
            break
    peak = max([_peak(), *(row.get('peak_rss_bytes', 0) for rows in results.values() for row in rows)])
    gate = mac_gate(results, tests_passed=True, peak_rss_bytes=peak)
    result = dict(status=stage_verdict(gate), gate=gate, benchmarks=results,
                  peak_rss_bytes=peak, formal_security='NOT_MET')
    _write(args.output/'mac-summary.json', result)
    print(result['status'])


if __name__ == '__main__':
    main()

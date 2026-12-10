"""Check static replica averaging and integer attenuation on frozen models."""

import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (
    S2C_PROFILE as Q43_BOOT, _asset_inputs, _compiled_model, _eval_slots,
    _replay_trace, _trace_instructions, read, write,
)
from arranger.experiments.r19c_s2c_precision_speed_eval import (
    DirectRotationMemoryLimit, _compare, _operator_trace, _return_types, _settle_gpu, _trace,
)
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.experiments.r19e_conv_opt_and_resnet20_eval import (
    Q43, Q50, REAL_Q43_SWEEP, REAL_Q50_SWEEP, select_relmax_exact,
)
from arranger.paths import RESULTS_DIR


COMPONENTS = ('resnet20', 'bert-layer0')
ARMS = ('resnet20-q50-xavg-cap010', 'resnet20-q43-xavg-cap024', 'resnet20-q50-xavg-cap012')


def choose_r19f_candidate(cases, *, cap, extra_boots=1):
    admitted = [row for row in cases if row['cap'] == cap and all(row['gates'].values())]
    if not admitted:
        raise ValueError(f'No R19f candidate passed at cap {cap:.2f}')
    maximum = min(row['boots'] for row in admitted) + extra_boots
    return min((row for row in admitted if row['boots'] <= maximum),
               key=lambda row: (row['sum_atten_factor'], row['boots'], row['atten_noise_weight']))


def _gates(case):
    q50 = case['scale_mode'] == Q50
    ops = case['ops']
    sites = case['boot_sites']
    coverage_sites = sites if q50 else [row for row in sites if row['atten_factor'] > 1]
    covered = sum(row['atten_xavg'] >= 2 for row in coverage_sites)
    coverage = (covered == len(sites) if q50 else
                10 * covered >= 9 * len(coverage_sites)
                and all(row['atten_xavg'] == 1 for row in sites if row['atten_factor'] == 1))
    return dict(
        boot_count=case['boots'] <= (26 if q50 else 90),
        rotation_keys=case['rotation_summary']['distinct_offsets'] <= 80 and not case['new_xavg_offsets'],
        rotate=ops['rotatec'] <= (1260 if q50 else 1450),
        rescale=ops['rescalec'] <= (620 if q50 else 700),
        period=all(row['atten_factor'] % row['atten_xavg'] == 0
                   and (row['atten_factor'] == 1 or row['atten_xavg'] == row['static_period']) for row in sites),
        coverage=coverage,
        replay=all(row['max_math_error'] <= 1e-12 for row in case['samples'].values()),
        amplitude=case['amplitude_passed'],
    )


def _case(out, component, assets, frozen, r19e_case, mode, cap, weight):
    import numpy as np

    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r19b_bert_multitoken_eval import _fixture, _sample_inputs
    from arranger.export.gpu import repack_program

    started = time.monotonic()
    original, weights, approximations, calibration, records, samples = assets
    bert = component == 'bert-layer0'
    schedule, rotation = ('standard', 'naf_pow2') if bert else ('factorized', 'direct')
    out.mkdir(parents=True)
    package = repack_program(print_program(original), weights, approximations, out/'export',
                             scale_mode=mode, token_layout='multi_token' if bert else 'token',
                             calibration_inputs=calibration, boot_range_cap=cap, atten_noise_weight=weight,
                             conv_schedule=schedule, boot_atten_mode='xavg_int')
    program = parse((package/'program.ptdsl').read_text())
    weights_path = package.parent/'weights'/f'{program.name}.npz'
    plan = read(package/'config/refresh_plan.json')
    eager = _trace(package, weights_path, out/'eager', lazy=False, rotation=rotation)
    lazy = _trace(package, weights_path, out/'trace', lazy=True, rotation=rotation)
    old, new = _trace_instructions(eager), _trace_instructions(lazy)
    ops = Counter(op for _, op, _, _ in new[0])
    fusion = read(lazy.parent/'s2c_lazy_rescale_summary.json')
    rows = read(lazy.parent/'agent_boot_trace.json')
    sites = {row['agent_node'] for row in rows}
    static_periods = plan['boot_static_periods']
    if (rows != read(eager.parent/'agent_boot_trace.json') or _return_types(lazy) != _return_types(eager)
            or len(sites) != len(rows) or len(rows) != plan['boots'] or {str(n) for n in sites} != static_periods.keys()):
        raise ValueError('Eager and lazy traces disagree on the planned Boot or output boundaries')
    if sum(op == 'rescalec' for _, op, _, _ in old[0]) - ops['rescalec'] != fusion['rescales_eliminated']:
        raise ValueError('Independent Rescale count differs from the fusion summary')
    boot_sites = [dict(agent_node=row['agent_node'], atten_factor=row.get('atten_factor', 1),
                       atten_xavg=row.get('atten_xavg', 1), static_period=static_periods[str(row['agent_node'])])
                  for row in rows]

    def amplitude(peaks):
        if peaks.keys() != sites or not all(math.isfinite(peak) for peak in peaks.values()):
            raise ValueError('Incomplete or nonfinite Boot input peaks')
        return dict(max_boot_peak=max(peaks.values(), default=0.0),
                    sites_over_0p90=sum(peak > 0.90 for peak in peaks.values()))

    (out/'samples').mkdir()
    measured_samples = {}
    for name, (sample, metadata) in samples.items():
        packed = _sample_inputs(program, sample)
        expected = np.asarray([row['values'] for row in read(frozen/f'{name}.json')['expected_outputs']])
        ref, _ = _replay_trace(old, packed)
        actual, peaks = _replay_trace(new, packed)
        error = max(_compare(actual, ref), _compare(actual, expected))
        if error > 1e-12:
            raise ValueError(f'{name} exceeds the absolute independent replay tolerance with {error:.9g}')
        measured_samples[name] = dict(metadata, max_math_error=error, **amplitude(peaks))
        write(out/'samples'/f'{name}.json', _fixture(packed, expected))
    del old
    measured_calibration = []
    for i, metadata in enumerate(records):
        sample = {name: values[i:i+1] for name, values in calibration.items()}
        _, peaks = _replay_trace(new, _sample_inputs(program, sample))
        measured_calibration.append(dict(metadata, **amplitude(peaks)))
    limit = min(.90, 1.35 * cap)
    passed = all(row['max_boot_peak'] <= limit and row['sites_over_0p90'] == 0
                 for row in [*measured_calibration, *measured_samples.values()])
    summary = read(lazy.parent/'trace_rotation_summary.json')
    new_xavg_offsets = sorted(set(summary['offsets']) - set(r19e_case['rotation_summary']['offsets']))
    record = dict(path=str(out), package=str(package.relative_to(out)), scale_mode=mode, cap=cap,
                  atten_noise_weight=weight, boots=plan['boots'], ops=ops, boot_sites=boot_sites,
                  sum_atten_factor=sum(row['atten_factor'] for row in boot_sites), samples=measured_samples,
                  calibration=measured_calibration, max_allowed_boot_peak=limit, amplitude_passed=passed,
                  trace_dir='trace', rotation=rotation, rotation_summary=summary, new_xavg_offsets=new_xavg_offsets,
                  rescale_fusion=fusion, wall_s=time.monotonic() - started)
    if not bert:
        record['gates'] = _gates(record)
    write(out/'case-summary.json', record)
    return record


def _mac_worker(args):
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    component = args.component
    cases = []
    report = args.output/f'{component}.json'
    try:
        assets = _asset_inputs(component, read(args.assets))
        frozen = Path(read(args.previous_selection)['models'][component]['path'])/'samples'
        previous = read(args.r19e_mac)['models'][component]['cases']
        grid = ([(Q50, cap, weight) for cap in (.08, .10, .12) for weight in (0., .02, .05)]
                + [(Q43, .24, weight) for weight in (0., .02, .05)]
                if component == 'resnet20' else [(Q43, .24, .05)])
        for mode, cap, weight in grid:
            comparator = next(row for row in previous if row['scale_mode'] == mode)
            path = args.output/component/f'{mode}-cap-{cap:.2f}-weight-{weight:.2f}'
            row = _case(path, component, assets, frozen, comparator, mode, cap, weight)
            cases.append(row)
            print(f'{mode} {cap:.2f}/{weight:.2f}: {row["boots"]} Boot, {row["ops"]["rotatec"]} Rotate, '
                  f'{row["ops"]["rescalec"]} Rescale; {row.get("gates", row["amplitude_passed"])}', flush=True)
    except Exception as error:
        write(report, dict(status='blocked', cases=cases, error=str(error), peak_rss_bytes=_cpu_memory()))
        raise
    write(report, dict(status='complete', cases=cases, peak_rss_bytes=_cpu_memory()))


def _selections(cases):
    return {
        name: choose_r19f_candidate([row for row in cases if row['scale_mode'] == mode],
                                   cap=cap, extra_boots=extra)
        for name, (mode, cap, extra) in zip(ARMS, [(Q50, .10, 1), (Q43, .24, 2), (Q50, .12, 1)], strict=True)
    }


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    args.output.mkdir(parents=True, exist_ok=True)
    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output),
               '--assets', str(args.assets), '--previous-selection', str(args.previous_selection),
               '--r19e-mac', str(args.r19e_mac)]
    models = {}
    result = dict(status='R19F_BLOCKED_MAC_GATE', models=models)
    try:
        for component in COMPONENTS:
            model = models[component] = run_component(args.output, command, component)
            if model['status'] != 'complete':
                raise ValueError(model.get('error', f'{component} did not complete'))
        bert, = models['bert-layer0']['cases']
        passed = (bert['boots'] == 58 and bert['ops']['rescalec'] == 409 and not bert['new_xavg_offsets']
                  and bert['rescale_fusion']['rescales_eliminated'] == 2423
                  and all(row['static_period'] == row['atten_xavg'] == 1 for row in bert['boot_sites'])
                  and len(bert['samples']) == 4 and bert['amplitude_passed']
                  and all(row['max_math_error'] <= 1e-12 for row in bert['samples'].values()))
        result['bert_regression_passed'] = passed
        result['selection'] = _selections(models['resnet20']['cases'])
        if not passed:
            raise ValueError('BERT preservation gate failed')
        result['status'] = 'R19F_MAC_PASS'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', result)


def _stage(args):
    mac = read(args.mac_summary)
    if mac['status'] != 'R19F_MAC_PASS':
        raise ValueError('R19F_MAC_PASS is required for staging')
    q50, q43 = read(args.q50_sweep), read(args.q43_sweep)
    if ((q50['profile_id'], q43['profile_id']) != (Q50_BOOT, Q43_BOOT)
            or (select_relmax_exact(q50), select_relmax_exact(q43)) != (.12, .24)):
        raise ValueError('Unexpected frozen scan profiles or minima')
    stage = args.output/'stage'
    stage.mkdir()
    selected = _selections(mac['models']['resnet20']['cases'])
    for arm, case in selected.items():
        source = Path(case['path'])
        dest, retry = stage/arm, stage/f'{arm}-naf'
        for path in (dest, retry):
            path.mkdir()
            for directory in ('export', 'samples'):
                shutil.copytree(source/directory, path/directory)
        shutil.copytree(source/case['trace_dir'], dest/'trace')
        case['direct'] = case['rotation_summary']
        package = retry/case['package']
        weights, = (package.parent/'weights').glob('*.npz')
        fallback = _trace(package, weights, retry/'trace', lazy=True, rotation='naf_pow2')
        direct = dest/'trace/trace_model.mlir.gz'
        if (_return_types(fallback) != _return_types(direct) or
                read(fallback.parent/'agent_boot_trace.json') != read(direct.parent/'agent_boot_trace.json')):
            raise ValueError(f'{arm} fallback changed its Boot or output boundaries')
        case['naf'] = read(fallback.parent/'trace_rotation_summary.json')
    history = read(args.history)['comparison']
    names = [name for name in history if name in ('R19a','R19c') or name.startswith(('R19d','R19e'))]
    write(stage/'selection.json', dict(models=selected, comparison={name: history[name] for name in names},
                                       frozen_sweep_optima=dict(q50=.12, q43=.24)))


def _two_pass_summary(runs):
    if len(runs) != 2 or len({(row['shared_setup_ms'], row['shared_init_ms']) for row in runs}) != 1:
        raise ValueError('Expected two cold and warm passes sharing one initialization')
    return dict(pass1=runs[0], pass2=runs[1], max_abs_real=max(row['max_abs_real'] for row in runs),
                max_abs_imag=max(row['max_abs_imag'] for row in runs))


def _run_arm(root, runner, name, selected, rotation):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner

    _assert_a800(root)
    plan, plan_path, bundle, package, compilation = _compiled_model(root, name, selected)
    expected = Counter((str(op['ordinal']), str(op['output']))
                       for phase in ('initialization', 'execution', 'finalization')
                       for op in plan[phase] if op.get('op') == 'boot')
    full = read(plan_path.parent/'agent_boot_audit.json')['boots']
    physical = read(plan_path.parent/'runtime-plan-only-audit.json')['boots']
    for a, b in zip(full, physical, strict=True):
        if ((a.get('atten_factor', 1), a.get('atten_xavg', 1)) !=
                (b.get('atten_factor', 1), b.get('atten_xavg', 1))):
            raise ValueError('The compiled integer attenuation audits disagree by Boot ordinal')
    work = root/name
    session = work/'session'
    session.mkdir()
    fixture = read(root/'stage'/name/'samples/train:0.json')
    for section, output in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
        for row, value in zip(fixture[section], plan[output], strict=True):
            row['value_id'] = value
    path = work/'train0.json'
    write(path, fixture)
    passes = [work/'pass1', work/'pass2']
    for path_out in passes:
        path_out.mkdir()
    profile = Q43_BOOT if selected['scale_mode'] == Q43 else Q50_BOOT
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'),
               '--s2c-profile', profile, '--bundle', str(bundle), '--fixtures', f'{path},{path}',
               '--rotation-limit', str(selected['direct' if rotation == 'direct' else 'naf']['distinct_offsets'])]
    for flag, filename in (('--reports','report.json'), ('--decodeds','decoded.json'), ('--traces','runtime-trace.csv')):
        command.extend((flag, ','.join(str(directory/filename) for directory in passes)))
    code, elapsed, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(wall_s=elapsed, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        reason = '\n'.join((session/'runner.log').read_text().splitlines()[-8:])
        if rotation == 'direct' and any(message in reason.lower() for message in
                                        ('maximum pool size exceeded', 'cudaerrormemoryallocation', 'out of memory')):
            raise DirectRotationMemoryLimit(reason)
        raise ValueError(f'{name} runner exited {code}: {reason}')
    moduli = read(package/'config/moduli.json')
    runs = []
    for index, directory in enumerate(passes, 1):
        report = read(directory/'report.json')
        trace = directory/'runtime-trace.csv.rank0.csv'
        operators, boot_trace = _operator_trace(trace)
        if (report['stage'] != 'complete' or report['native_boot_instructions'] != compilation['boots']
                or report['host_boot_instructions'] or report['actual_q_moduli'] != moduli['q_primes']
                or report['actual_p_moduli'] != moduli['p_primes'] or report['real_ternary_secret'] != 'PASS'
                or boot_trace != expected):
            raise ValueError(f'{name} Pass {index} fails its native Boot or modulus audit')
        with trace.open() as stream:
            boot_ms = [int(row['duration_ns']) / 1e6 for row in csv.DictReader(stream)
                       if row['event'] == 'compute' and row['op'] == 'Boot']
        run = _eval_slots(fixture, read(directory/'decoded.json'), is_bert=False)
        if run['predicted_class'] != 6:
            raise ValueError(f'{name} Pass {index} differs from frozen class 6')
        run.update(pass_index=index, native_boot_instructions=compilation['boots'],
                   rotation_keys=len(report['rotation_key_basis']), runtime=report['runtime_timing'],
                   online_execution_ms=report['online_execution_ms'], first_boot_ms=boot_ms[0],
                   steady_boot_median_ms=median(boot_ms[1:] or boot_ms), operators=operators,
                   allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                   formal_security='NOT_MET', shared_setup_ms=report['shared_setup_ms'],
                   shared_init_ms=report['shared_init_ms'], key_generation_ms=report['key_generation_ms'],
                   main_entry_to_all_outputs_ms=report['main_entry_to_all_outputs_ms'])
        write(directory/'metrics.json', run)
        runs.append(run)
        print(f'{name} Pass {index}: {run["online_execution_ms"]/1000:.3f} s online, '
              f'{run["max_abs_real"]:.6g} real, {run["max_abs_imag"]:.6g} imag', flush=True)
    return dict(compilation=compilation, rotation=rotation, process_wall_s=elapsed, gpu_peak_mib=peak,
                **_two_pass_summary(runs))


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root.resolve()
    runner = args.runner or args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R19F_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  models={}, formal_security='NOT_MET', original_tolerance='NOT_EVALUATED', binary_rebuilds=0)
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked hecate-opt and runner are required')
        selection = read(root/'stage/selection.json')
        result.update(status='R19F_BLOCKED_A800', comparison=selection['comparison'])
        for name in ARMS:
            if name == ARMS[2] and result['models'][ARMS[0]]['max_abs_real'] <= .006:
                result['skipped_reason'] = 'arm1_max_abs_real_le_6e-3'
                break
            case = selection['models'][name]
            _settle_gpu(root)
            try:
                model = _run_arm(root, runner, name, case, 'direct')
            except DirectRotationMemoryLimit as error:
                result.setdefault('direct_rotation_memory_failure', {})[name] = str(error)
                _settle_gpu(root)
                model = _run_arm(root, runner, f'{name}-naf', case, 'naf_pow2')
            result['models'][name] = model
            result['comparison'][f'R19f {name}'] = model
        q50 = any(
            all(row['native_boot_instructions'] <= 26 and row['rotation_keys'] <= 80
                for row in (model['pass1'], model['pass2']))
            and model['pass1']['online_execution_ms'] <= 4500 and model['pass2']['online_execution_ms'] <= 3900
            and model['max_abs_real'] <= .0065 and model['max_abs_real'] < .00830 and model['max_abs_imag'] <= 1e-5
            for name, model in result['models'].items() if name != ARMS[1])
        q43 = result['models'][ARMS[1]]
        q43_pass = q43['pass2']['online_execution_ms'] < 5000 and q43['max_abs_imag'] < 1e-4
        runs = [model[which] for model in result['models'].values() for which in ('pass1', 'pass2')]
        result.update(status='R19F_FULL_PASS' if q50 and q43_pass else 'R19F_A800_COMPLETE_PARTIAL',
                      performance=dict(q50=q50, q43=q43_pass),
                      original_tolerance=dict(passed=sum(row['original_tolerance_passed'] for row in runs),
                                              trials=len(runs)))
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'stage', 'a800'), required=True)
    parser.add_argument('--output', type=Path, default=RESULTS_DIR/'r19f')
    parser.add_argument('--component', choices=COMPONENTS)
    parser.add_argument('--assets', type=Path, default=RESULTS_DIR/'r19a/mac-assets.json')
    parser.add_argument('--previous-selection', type=Path, default=RESULTS_DIR/'r19c/a800-failover.tbmqk0/selection.json')
    parser.add_argument('--r19e-mac', type=Path, default=RESULTS_DIR/'r19e/mac-summary.json')
    parser.add_argument('--mac-summary', type=Path)
    parser.add_argument('--q50-sweep', type=Path, default=REAL_Q50_SWEEP)
    parser.add_argument('--q43-sweep', type=Path, default=REAL_Q43_SWEEP)
    parser.add_argument('--history', type=Path, default=RESULTS_DIR/'r19e/a800-summary.json')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--build-root', type=Path)
    parser.add_argument('--runner', type=Path)
    options = parser.parse_args(argv)
    if options.stage == 'mac':
        _mac(options)
    elif options.stage == 'stage':
        options.mac_summary = options.mac_summary or options.output/'mac-summary.json'
        _stage(options)
    else:
        if options.root is None or not (options.build_root or options.runner):
            parser.error('A800 requires --root and a locked runner')
        _a800(options)


if __name__ == '__main__':
    main()

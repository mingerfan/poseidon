"""Evaluate the factorized convolution schedule with frozen ResNet-20 and BERT assets."""

import argparse
from collections import Counter
import math
from pathlib import Path
import shutil
from statistics import median
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (
    S2C_PROFILE as Q43_BOOT, _asset_inputs, _replay_trace, _trace_instructions, read, write,
)
from arranger.experiments.r19c_s2c_precision_speed_eval import (
    LOW_AMPLITUDES, _compare, _return_types, _trace,
)
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.paths import RESULTS_DIR


REAL_Q43_SWEEP = (RESULTS_DIR/'r19c/a800-failover.tbmqk0/probe-evidence/probes-evidence/sweep-q43-low.json')
REAL_Q50_SWEEP = (RESULTS_DIR/'r19d/revised/probes-evidence/probes-evidence/sweep-q50p25-low.json')
ARMS = ('resnet20-q50-opt-cap012', 'resnet20-q43-opt-cap024', 'resnet20-q50-opt-cap006')
COMPONENTS = ('resnet20', 'bert-layer0')
Q50 = 's2c_q50p25'
Q43 = 's2c_v4'


def select_relmax_exact(sweep):
    points = sweep['points']
    if tuple(row['amplitude'] for row in points) != LOW_AMPLITUDES:
        raise ValueError('Expected the complete seven-point downward sweep')
    for row in points:
        ratio = max(row['max_abs_real'], row['max_abs_imag']) / row['amplitude']
        if (not math.isfinite(ratio) or ratio < 0 or not math.isfinite(row['rel_rms'])
                or row['rel_rms'] < 0 or not math.isclose(row['rel_max'], ratio, rel_tol=1e-12)):
            raise ValueError(f'Invalid peak error at amplitude {row["amplitude"]}')
    return min(points, key=lambda row: (row['rel_max'], row['rel_rms'], -row['amplitude']))['amplitude']


def _resnet_checks(case):
    ops = case['ops']
    q50 = case['scale_mode'] == Q50
    fusion = case['rescale_fusion']
    return dict(
        boots=case['boots'] <= (26 if q50 else 90),
        rotates=ops['rotatec'] <= 1220,
        rotation_keys=case['rotation_summary']['distinct_offsets'] <= 90,
        rescales=ops['rescalec'] <= (660 if q50 else 720),
        saved_rescales=not q50 or fusion['rescales_eliminated'] >= 2500,
        deferred_rotates=not q50 or fusion['rotates_at_deferred_scale'] <= 220,
        frozen_replay=case['samples']['train:0']['max_math_error'] <= 1e-12,
        amplitude=case['amplitude_passed'],
    )


def choose_resnet_candidate(cases, *, cap, extra_boots=1):
    admitted = [row for row in cases if row['cap'] == cap and all(_resnet_checks(row).values())]
    if not admitted:
        raise ValueError(f'No admitted ResNet-20 candidate at cap {cap}')
    maximum = min(row['boots'] for row in admitted) + extra_boots
    return min((row for row in admitted if row['boots'] <= maximum),
               key=lambda row: (row['sum_2_pow_k'], row['boots'], row['atten_noise_weight']))


def _case(out, component, assets, frozen, scale_mode, cap, weight):
    import numpy as np

    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r19b_bert_multitoken_eval import _fixture, _sample_inputs
    from arranger.export.gpu import repack_program

    started = time.monotonic()
    original, weights, approximations, calibration, calibration_records, samples = assets
    bert = component == 'bert-layer0'
    schedule, rotation = ('standard', 'naf_pow2') if bert else ('factorized', 'direct')
    out.mkdir(parents=True)
    package = repack_program(print_program(original), weights, approximations, out/'export',
                             scale_mode=scale_mode, token_layout='multi_token' if bert else 'token',
                             calibration_inputs=calibration, boot_range_cap=cap, atten_noise_weight=weight,
                             conv_schedule=schedule)
    program = parse((package/'program.ptdsl').read_text())
    weights_path = package.parent/'weights'/f'{program.name}.npz'
    plan = read(package/'config/refresh_plan.json')
    eager = _trace(package, weights_path, out/'eager', lazy=False, rotation=rotation)
    lazy = _trace(package, weights_path, out/'trace', lazy=True, rotation=rotation)
    eager_tape = _trace_instructions(eager)
    lazy_tape = _trace_instructions(lazy)
    ops = Counter(op for _, op, _, _ in lazy_tape[0])
    eager_rescales = sum(op == 'rescalec' for _, op, _, _ in eager_tape[0])
    fusion = read(lazy.parent/'s2c_lazy_rescale_summary.json')
    rows = read(lazy.parent/'agent_boot_trace.json')
    sites = {row['agent_node'] for row in rows}
    if (rows != read(eager.parent/'agent_boot_trace.json') or _return_types(lazy) != _return_types(eager)
            or len(sites) != len(rows) or len(rows) != plan['boots']):
        raise ValueError('Lazy fusion changed the Boot manifest or output types')
    if eager_rescales - ops['rescalec'] != fusion['rescales_eliminated']:
        raise ValueError('Emitted Rescale savings differ from the fusion report')

    def check_amplitude(peaks):
        if peaks.keys() != sites or not all(math.isfinite(peak) for peak in peaks.values()):
            raise ValueError('Incomplete or nonfinite Boot input peaks')
        return dict(max_boot_peak=max(peaks.values(), default=0.0),
                    sites_over_0p90=sum(peak > 0.90 for peak in peaks.values()))

    (out/'samples').mkdir()
    measured_samples = {}
    for tag, (sample, metadata) in samples.items():
        packed = _sample_inputs(program, sample)
        frozen_ref = np.asarray([row['values'] for row in read(frozen/f'{tag}.json')['expected_outputs']])
        eager_result, _ = _replay_trace(eager_tape, packed)
        actual, peaks = _replay_trace(lazy_tape, packed)
        difference = max(_compare(actual, eager_result), _compare(actual, frozen_ref))
        if difference > 1e-12:
            raise ValueError(f'{tag} exceeds the absolute independent replay tolerance with {difference:.9g}')
        measured_samples[tag] = dict(metadata, max_math_error=difference, **check_amplitude(peaks))
        write(out/'samples'/f'{tag}.json', _fixture(packed, frozen_ref))
    del eager_tape
    measured_calibration = []
    for index, metadata in enumerate(calibration_records):
        sample = {name: array[index:index+1] for name, array in calibration.items()}
        _, peaks = _replay_trace(lazy_tape, _sample_inputs(program, sample))
        measured_calibration.append(dict(metadata, **check_amplitude(peaks)))
    cap_limit = min(0.90, 1.35 * cap)
    amplitude_passed = all(row['max_boot_peak'] <= cap_limit and row['sites_over_0p90'] == 0
                           for row in [*measured_calibration, *measured_samples.values()])
    attenuation = plan.get('boot_atten_k', {})
    result = dict(path=str(out), package=str(package.relative_to(out)), scale_mode=scale_mode,
                  cap=cap, atten_noise_weight=weight, boots=plan['boots'], ops=ops,
                  samples=measured_samples, calibration=measured_calibration,
                  amplitude_passed=amplitude_passed, max_allowed_boot_peak=cap_limit,
                  sum_2_pow_k=plan['boots'] + sum((1 << k) - 1 for k in attenuation.values()),
                  trace_dir='trace', rotation=rotation, conv_schedule=schedule,
                  rotation_summary=read(lazy.parent/'trace_rotation_summary.json'),
                  rescale_fusion=fusion, eager_rescales=eager_rescales, wall_s=time.monotonic() - started)
    if not bert:
        result['gates'] = _resnet_checks(result)
    write(out/'case-summary.json', result)
    return result


def _mac_worker(args):
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    component = args.component
    cases = []
    report = args.output/f'{component}.json'
    try:
        assets = _asset_inputs(component, read(args.assets))
        frozen = Path(read(args.previous_selection)['models'][component]['path'])/'samples'
        grid = ([(Q50, cap, weight) for cap in (0.06, 0.12, 0.18) for weight in (0.0, 0.02, 0.05, 0.10)]
                + [(Q43, 0.24, weight) for weight in (0.0, 0.02, 0.05)]
                if component == 'resnet20' else [(Q43, 0.24, 0.05)])
        for mode, cap, weight in grid:
            out = args.output/component/f'{mode}-cap-{cap:.2f}-weight-{weight:.2f}'
            row = _case(out, component, assets, frozen, mode, cap, weight)
            cases.append(row)
            print(f'{mode} {cap:.2f}/{weight:.2f}: {row["boots"]} Boot, {row["ops"]["rotatec"]} Rotate, '
                  f'{row["ops"]["rescalec"]} Rescale; gates {row.get("gates", row["amplitude_passed"])}', flush=True)
    except Exception as error:
        write(report, dict(status='blocked', cases=cases, error=str(error), peak_rss_bytes=_cpu_memory()))
        raise
    write(report, dict(status='complete', cases=cases, peak_rss_bytes=_cpu_memory()))


def _arms(cases):
    return {
        arm: choose_resnet_candidate([row for row in cases if row['scale_mode'] == mode],
                                     cap=cap, extra_boots=extra)
        for arm, (mode, cap, extra) in zip(ARMS, [(Q50, .12, 1), (Q43, .24, 2), (Q50, .06, 1)], strict=True)
    }


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    args.output.mkdir(parents=True, exist_ok=True)
    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output),
               '--assets', str(args.assets), '--previous-selection', str(args.previous_selection)]
    models = {}
    report = dict(status='R19E_BLOCKED_MAC_GATE', models=models)
    try:
        for component in COMPONENTS:
            models[component] = run_component(args.output, command, component)
            if models[component]['status'] != 'complete':
                raise ValueError(models[component].get('error', f'{component} worker did not complete'))
        bert, = models['bert-layer0']['cases']
        bert_pass = (bert['boots'] == 58 and bert['ops']['rescalec'] == 409
                     and bert['rescale_fusion']['rescales_eliminated'] == 2423 and bert['amplitude_passed']
                     and len(bert['samples']) == 4
                     and all(row['max_math_error'] <= 1e-12 for row in bert['samples'].values()))
        report['bert_regression_passed'] = bert_pass
        report['selection'] = _arms(models['resnet20']['cases'])
        if not bert_pass:
            raise ValueError('BERT preservation gate failed')
        report['status'] = 'R19E_MAC_PASS'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', report)


def _stage(args):
    mac = read(args.mac_summary)
    if mac['status'] != 'R19E_MAC_PASS':
        raise ValueError('R19E_MAC_PASS is required for staging')
    q50, q43 = read(args.q50_sweep), read(args.q43_sweep)
    if (q50['profile_id'], q43['profile_id']) != (Q50_BOOT, Q43_BOOT):
        raise ValueError('Unexpected locked sweep profiles')
    caps = dict(q50=select_relmax_exact(q50), q43=select_relmax_exact(q43))
    if caps != dict(q50=.12, q43=.24):
        raise ValueError(f'Unexpected frozen sweep optima {caps}')
    stage = args.output/'stage'
    stage.mkdir()
    selected = _arms(mac['models']['resnet20']['cases'])
    for arm, case in selected.items():
        source = Path(case['path'])
        dest = stage/arm
        retry = stage/f'{arm}-naf'
        for path in (dest, retry):
            path.mkdir()
            for directory in ('export', 'samples'):
                shutil.copytree(source/directory, path/directory)
        shutil.copytree(source/case['trace_dir'], dest/'trace')
        case['direct'] = case['rotation_summary']
        package = retry/case['package']
        weights, = (package.parent/'weights').glob('*.npz')
        fallback = _trace(package, weights, retry/'trace', lazy=True, rotation='naf_pow2')
        primary = dest/'trace/trace_model.mlir.gz'
        if (_return_types(fallback) != _return_types(primary) or
                read(fallback.parent/'agent_boot_trace.json') != read(primary.parent/'agent_boot_trace.json')):
            raise ValueError(f'{arm} NAF fallback changed the output or Boot boundaries')
        case['naf'] = read(fallback.parent/'trace_rotation_summary.json')
    history = read(args.history)['comparison']['resnet20']
    names = [name for name in history if name in ('R19a', 'R19c') or name.startswith('R19d')]
    write(stage/'selection.json', dict(models=selected, caps=caps,
                                       comparison={name: history[name] for name in names}))


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root.resolve()
    runner = args.runner or args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
    report = dict(status='R19E_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  models={}, formal_security='NOT_MET', original_tolerance='NOT_EVALUATED', binary_rebuilds=0)
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    try:
        _assert_a800(root)
        if not (runner.is_file() and runner.stat().st_mode & 0o111 and shutil.which('hecate-opt')):
            raise ValueError('The pinned runner and hecate-opt are required')
        selection = read(root/'stage/selection.json')
        report.update(status='R19E_BLOCKED_A800', caps=selection['caps'], comparison=selection['comparison'])
        for arm in ARMS:
            if arm == ARMS[2] and report['models'][ARMS[0]]['runs'][0]['max_abs_real'] <= .005:
                report['skipped_reason'] = 'arm1_max_abs_real_le_5e-3'
                break
            case = selection['models'][arm]
            r19c.S2C_PROFILE = Q43_BOOT if case['scale_mode'] == Q43 else Q50_BOOT
            r19c._settle_gpu(root)
            name = arm
            try:
                model = r19c._run_model(root, runner, 'resnet20', name, case, 'direct')
            except r19c.DirectRotationMemoryLimit as error:
                report.setdefault('direct_rotation_memory_failure', {})[arm] = str(error)
                r19c._settle_gpu(root)
                name = f'{arm}-naf'
                model = r19c._run_model(root, runner, 'resnet20', name, case, 'naf_pow2')
            run, = model['runs']
            runner_report = read(root/name/'runs/train:0/report.json')
            run.update({field: runner_report[field] for field in ('key_generation_ms', 'main_entry_to_all_outputs_ms')})
            report['models'][arm] = model
            report['comparison'][f'R19e {arm}'] = dict(
                samples=1, median=dict(run, **run['runtime']), device_op_medians=run['operators'],
                process_wall_s=model['process_wall_s'], gpu_peak_mib=model['gpu_peak_mib'],
                compilation=model['compilation'], passed_original_tolerance=model['original_passes'],
                formal_security='NOT_MET')
        q50_pass = any(
            row['boots'] <= 26 and row['runtime']['online_execution_ms'] <= 4200
            and row['max_abs_real'] <= .006 and row['max_abs_imag'] <= 1e-5
            for name, model in report['models'].items() if name != ARMS[1] for row in model['runs']
        )
        q43_pass = report['models'][ARMS[1]]['runs'][0]['runtime']['online_execution_ms'] < 5000
        report.update(status='R19E_FULL_PASS' if q50_pass and q43_pass else 'R19E_A800_COMPLETE_PARTIAL',
                      performance=dict(q50=q50_pass, q43=q43_pass),
                      original_tolerance=dict(passed=sum(model['original_passes'] for model in report['models'].values()),
                                              trials=len(report['models'])))
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'stage', 'a800'), required=True)
    parser.add_argument('--output', type=Path, default=RESULTS_DIR/'r19e')
    parser.add_argument('--component', choices=COMPONENTS)
    parser.add_argument('--assets', type=Path, default=RESULTS_DIR/'r19a/mac-assets.json')
    parser.add_argument('--previous-selection', type=Path,
                        default=RESULTS_DIR/'r19c/a800-failover.tbmqk0/selection.json')
    parser.add_argument('--mac-summary', type=Path)
    parser.add_argument('--q50-sweep', type=Path, default=REAL_Q50_SWEEP)
    parser.add_argument('--q43-sweep', type=Path, default=REAL_Q43_SWEEP)
    parser.add_argument('--history', type=Path, default=RESULTS_DIR/'r19d/a800-summary.json')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--build-root', type=Path)
    parser.add_argument('--runner', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'mac':
        _mac(args)
    elif args.stage == 'stage':
        args.mac_summary = args.mac_summary or args.output/'mac-summary.json'
        _stage(args)
    else:
        if not args.root or not (args.build_root or args.runner):
            parser.error('A800 requires --root and the existing --build-root or --runner')
        _a800(args)


if __name__ == '__main__':
    main()

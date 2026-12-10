"""Evaluate fixed-S40 level lowering, folded BN and hybrid rotations on frozen inputs."""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (
    _asset_inputs, _compiled_model, _eval_slots, _replay_trace, _trace_instructions, read, write,
)
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.paths import RESULTS_DIR


RESNET_DIRECT = 'resnet20-q50-alap-direct'
RESNET_HYBRID = 'resnet20-q50-alap-hybrid'
BERT = 'bert-layer0-q43-alap'
ARMS = (RESNET_DIRECT, RESNET_HYBRID, BERT)
COMPONENTS = ('resnet20', 'bert-layer0')
BERT_TAGS = ('cal_0', 'heldout_short', 'heldout_mid', 'heldout_long')
R19F = 'resnet20-q50-xavg-cap012'


def _emit_trace(package, weights_path, directory, *, alap, rotation):
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights_path),
               '--output-dir', str(directory), '--s2c-lazy-rescale', '--rotation-policy', rotation]
    if alap:
        command.append('--s2c-alap-levels')
    with directory.with_suffix('.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return directory/'trace_model.mlir.gz'


def _read_case(trace, refs, *, baseline=None, calibration=()):
    import numpy as np

    tape = _trace_instructions(trace)
    rows = read(trace.parent/'agent_boot_trace.json')
    sites = {row['agent_node'] for row in rows}
    samples, results = {}, {}
    for tag, (inputs, expected) in refs.items():
        actual, peaks = _replay_trace(tape, inputs)
        error = float(np.abs(actual-expected).max())
        if not np.isfinite(error) or set(peaks) != sites or not all(math.isfinite(v) for v in peaks.values()):
            raise ValueError(f'{tag} has incomplete or nonfinite ideal replay')
        samples[tag] = dict(max_math_error=error, max_boot_peak=max(peaks.values(), default=0.0),
                            sites_over_0p90=sum(value > 0.90 for value in peaks.values()))
        if baseline is None:
            results[tag] = np.asarray(actual)
        else:
            samples[tag]['baseline_max_math_error'] = float(np.max(np.abs(actual - baseline[tag])))
    max_calibration_peak = max((max(_replay_trace(tape, inputs)[1].values()) for inputs in calibration), default=0.0)
    count = Counter(instruction[1] for instruction in tape[0])
    input_levels = [int(level) for level in re.findall(r'\* (\d+)>>', _signature(trace))]
    return dict(boots=len(rows), ops=dict(count), samples=samples, input_levels=input_levels,
                max_calibration_peak=max_calibration_peak,
                rotation_summary=read(trace.parent/'trace_rotation_summary.json'),
                alap=read(trace.parent/'s2c_alap_summary.json') if (trace.parent/'s2c_alap_summary.json').exists() else None), results


def _signature(trace):
    with gzip.open(trace, 'rt') as stream:
        line = next(line for line in stream if line.lstrip().startswith('func.func '))
    return line.split(') -> ', 1)[0]


def _boot_check(trace, frozen_trace):
    fields = ('agent_node', 'earth_input', 'earth_consumers', 'external_input_index', 'emitter_input_level',
              'atten_k', 'atten_factor', 'atten_xavg', 'atten_block')

    def records(path):
        return [tuple(row.get(key) for key in fields) for row in read(path.parent/'agent_boot_trace.json')]

    return records(trace) == records(frozen_trace) and _signature(trace) == _signature(frozen_trace)


def _gates(name, case):
    rotations = case['rotation_summary']['distinct_offsets']
    ops = case['ops']
    summary = case['alap']
    gate = dict(frozen_boot_contract=case['frozen_boot_contract'],
                math=all(row['max_math_error'] <= 1e-12 and row['baseline_max_math_error'] <= 1e-12
                         for row in case['samples'].values()),
                amplitude=(case['max_calibration_peak'] <= case['max_allowed_boot_peak'] and
                           all(row['sites_over_0p90'] == 0 and row['max_boot_peak'] <= case['max_allowed_boot_peak']
                               for row in case['samples'].values())))
    if name == BERT:
        return dict(gate, boots=case['boots'] == 58, rescales=ops['rescalec'] == 409,
                    rotations=ops['rotatec'] == 1450, keys=rotations == 28,
                    lowering=(summary['avg_rotate_level_after'] <= 17.5 and
                              summary['avg_rotate_level_before'] - summary['avg_rotate_level_after'] >= 2.5))
    gate.update(boots=case['boots'] == 25, rescales=ops['rescalec'] == 593,
                encodes=summary['emitted_encodes'] <= 2600)
    if name == RESNET_HYBRID:
        return dict(gate, rotations=ops['rotatec'] <= 1300, keys=rotations <= 52)
    return dict(gate, rotations=ops['rotatec'] == 1213, keys=rotations == 77,
                lowering=(summary['avg_rotate_level_after'] <= 13.5 and
                          summary['avg_rotate_level_before'] - summary['avg_rotate_level_after'] >= 2.5))


def _mac_worker(args):
    import numpy as np

    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
    from arranger.export.gpu import repack_program

    component = args.component
    is_bert = component == 'bert-layer0'
    if is_bert:
        frozen_root, case_name, mode, cap = args.r19d_stage, component, 's2c_v4', .24
        variants = ((BERT, 'naf_pow2'),)
    else:
        frozen_root, case_name, mode, cap = args.r19f_stage, R19F, 's2c_q50p25', .12
        variants = ((RESNET_DIRECT, 'direct'), (RESNET_HYBRID, 'hybrid'))
    start = time.monotonic()
    report = dict(status='blocked', arms={})
    workspace = args.output/component
    workspace.mkdir()
    try:
        selection = read(frozen_root/'selection.json')['models'][case_name]
        frozen = frozen_root/case_name
        frozen_trace = frozen/'trace/trace_model.mlir.gz'
        original, weights, approximations, calibration, records, samples = _asset_inputs(component, read(args.assets))
        package = repack_program(print_program(original), weights, approximations, workspace/'export',
                                 scale_mode=mode, token_layout='multi_token' if is_bert else 'token',
                                 calibration_inputs=calibration, boot_range_cap=cap, atten_noise_weight=.05,
                                 conv_schedule='standard' if is_bert else 'factorized',
                                 boot_atten_mode='pow2' if is_bert else 'xavg_int')
        weights_path = package.parent/'weights'/f'{original.name}.npz'
        tags = BERT_TAGS if is_bert else ('train:0',)
        if set(samples) != set(tags):
            raise ValueError(f'{component} has different frozen sample identities')
        refs = {}
        for tag in tags:
            fixture = read(frozen/'samples'/f'{tag}.json')
            refs[tag] = tuple(np.asarray([item['values'] for item in fixture[group]])
                              for group in ('inputs','expected_outputs'))
        del fixture
        if not is_bert:
            resnet = read(args.r19c_selection).get('resnet20')
            if resnet is None:
                resnet = read(args.r19c_selection)['models']['resnet20']
            reference = read(Path(resnet['path'])/'samples/train:0.json')
            reference = np.asarray([item['values'] for item in reference['expected_outputs']])
            frozen_inputs, frozen_outputs = refs['train:0']
            if np.max(np.abs(frozen_outputs - reference)) > 1e-12:
                raise ValueError('R19f and R19c reference outputs differ')
            refs['train:0'] = frozen_inputs, reference
        repacked = parse((package/'program.ptdsl').read_text())
        for tag, (sample, meta) in samples.items():
            if any(selection['samples'][tag].get(key) != meta.get(key) for key in ('index','sample_id','tokens')):
                raise ValueError(f'{tag} does not match the frozen sample metadata')
            packed = _sample_inputs(repacked, sample)
            if not np.array_equal(packed, refs[tag][0]):
                raise ValueError(f'{tag} does not match the frozen packed input')
        calibration_inputs = []
        if not is_bert:
            for i in range(len(records)):
                sample = {key: values[i:i+1] for key, values in calibration.items()}
                calibration_inputs.append(_sample_inputs(repacked, sample))
        base = _emit_trace(package, weights_path, workspace/'baseline', alap=False, rotation=selection['rotation'])
        baseline, baseline_outputs = _read_case(base, refs)
        baseline['frozen_boot_contract'] = _boot_check(base, frozen_trace)
        if not is_bert:
            baseline['fewer_encodes'] = baseline['ops']['encode'] < selection['ops']['encode']
            baseline['same_structure'] = (baseline['boots'] == selection['boots'] and
                                          {op:n for op,n in baseline['ops'].items() if op != 'encode'} ==
                                          {op:n for op,n in selection['ops'].items() if op != 'encode'})
        report['baseline'] = baseline
        for name, rotation in variants:
            trace = _emit_trace(package, weights_path, workspace/name, alap=True, rotation=rotation)
            case, _ = _read_case(trace, refs, baseline=baseline_outputs, calibration=calibration_inputs)
            case.update(path=str(trace.parent), package=str(package.relative_to(workspace)), rotation=rotation,
                        samples_path=str(frozen/'samples'), frozen_boot_contract=_boot_check(trace, frozen_trace),
                        scale_mode=mode, max_allowed_boot_peak=min(.90, 1.35*cap))
            for tag in refs:
                if 'tokens' in selection['samples'][tag]:
                    case['samples'][tag]['tokens'] = selection['samples'][tag]['tokens']
            case['gates'] = _gates(name, case)
            report['arms'][name] = case
            print(name, case['gates'], flush=True)
        report['status'] = 'complete'
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        report['error'] = str(exc)
        raise
    finally:
        report.update(peak_rss_bytes=_cpu_memory(), wall_s=time.monotonic()-start)
        write(args.output/f'{component}.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output),
               '--assets', str(args.assets), '--r19f-stage', str(args.r19f_stage),
               '--r19d-stage', str(args.r19d_stage), '--r19c-selection', str(args.r19c_selection)]
    results, arms = {}, {}
    for component in COMPONENTS:
        report = results[component] = run_component(args.output, command, component)
        arms.update(report.get('arms', {}))
        if report['status'] != 'complete':
            break
    admitted = (all(report['status'] == 'complete' for report in results.values()) and set(arms) == set(ARMS)
                and all(all(arm['gates'].values()) for arm in arms.values())
                and all(report['baseline']['frozen_boot_contract'] and
                        all(row['max_math_error'] <= 1e-12 for row in report['baseline']['samples'].values())
                        for report in results.values())
                and all(results['resnet20']['baseline'][key] for key in ('fewer_encodes', 'same_structure')))
    status = 'R20A_MAC_PASS' if admitted else 'R20A_BLOCKED_MAC_GATE'
    write(args.output/'mac-summary.json', dict(status=status, components=results, arms=arms))
    print(status, flush=True)
    return 0 if admitted else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R20A_MAC_PASS':
        raise ValueError('R20A_MAC_PASS is required before staging')
    root = args.output/'stage'
    root.mkdir()
    selection = {}
    for name in ARMS:
        case = report['arms'][name]
        stage = root/name
        src = Path(case['path'])
        shutil.copytree(src, stage/'trace')
        shutil.copytree(src.parent/'export', stage/'export')
        samples = stage/'samples'
        samples.mkdir()
        for tag in case['samples']:
            shutil.copy2(Path(case['samples_path'])/f'{tag}.json', samples/f'{tag}.json')
        selection[name] = {key: case[key] for key in ('package','boots','rotation','rotation_summary','samples','alap')}
    history = {round_: read(args.output.parent/round_/'a800-summary.json')['models']
               for round_ in ('r19d','r19e','r19f')}
    write(root/'selection.json', dict(models=selection, comparison=history))


def _run_arm(root, runner, name, case):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19a_s2c_gpu_eval import S2C_PROFILE

    is_bert = name == BERT
    plan, plan_path, bundle, package, compilation = _compiled_model(root, name, case)
    directory = root/name
    full = read(plan_path.parent/'agent_boot_audit.json')['boots']
    physical = read(plan_path.parent/'runtime-plan-only-audit.json')['boots']
    fields = ('atten_factor','atten_xavg')
    if any(a.get(key, 1) != b.get(key, 1) for a, b in zip(full, physical, strict=True) for key in fields):
        raise ValueError(f'{name} Boot attenuation differs between the two audits')
    print(name, f'{len(physical)} Boot sites passed both compiler audits', flush=True)
    expected = Counter((str(row['ordinal']), str(row['output_id'])) for row in physical)
    session = directory/'session'
    session.mkdir()
    tags = BERT_TAGS if is_bert else ('pass1','pass2')
    case_dirs = [directory/tag for tag in tags]
    fixtures = []
    for tag, current in zip(tags, case_dirs, strict=True):
        current.mkdir()
        fixture = read(root/'stage'/name/'samples'/f'{tag if is_bert else "train:0"}.json')
        for group, key in (('inputs','external_inputs'), ('expected_outputs','final_outputs')):
            for row, value in zip(fixture[group], plan[key], strict=True):
                row['value_id'] = value
        path = current/'fixture.json'
        write(path, fixture)
        fixtures.append(path)

    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', S2C_PROFILE if is_bert else Q50_BOOT,
               '--rotation-limit', str(case['rotation_summary']['distinct_offsets']),
               '--fixtures', ','.join(map(str, fixtures))]
    for flag, path in (('--reports','report.json'), ('--decodeds','decoded.json'), ('--traces','runtime-trace.csv')):
        command.extend((flag, ','.join(str(current/path) for current in case_dirs)))
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(wall_s=wall, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        raise ValueError(f'{name} runner exited {code}; see {session / "runner.log"}')
    runs = _read_arm_runs(root/'stage'/name, directory, tags, case, compilation['boots'], expected)
    for tag, metrics in runs.items():
        write(directory/tag/'metrics.json', metrics)
        print(name, tag, f'{metrics["online_execution_ms"] / 1000:.3f} s online, rel_L2={metrics["rel_L2"]:.6g}', flush=True)
    return dict(runs=runs, compilation=compilation, rotation=case['rotation'], process_wall_s=wall, gpu_peak_mib=peak)


def _read_arm_runs(stage, directory, tags, case, boot_count, expected):
    """Apply the same quality and trace checks to fresh or retained run files."""
    import numpy as np

    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.kernels.layout import layout_from_record

    is_bert = tags == BERT_TAGS
    package = stage/case['package']
    layout = None
    if is_bert:
        entry, = read(package/'interfaces/default.json')['outputs']
        layout = layout_from_record(entry['layout'])
    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag in tags:
        current = directory/tag
        fixture = read(stage/'samples'/f'{tag if is_bert else "train:0"}.json')
        report = read(current/'report.json')
        decoded = read(current/'decoded.json')
        trace = current/'runtime-trace.csv.rank0.csv'
        operators, boot_trace = _operator_trace(trace)
        if (report['stage'] != 'complete' or report['native_boot_instructions'] != boot_count
                or report['host_boot_instructions'] or report['actual_q_moduli'] != moduli['q_primes']
                or report['actual_p_moduli'] != moduli['p_primes'] or report['real_ternary_secret'] != 'PASS'
                or boot_trace != expected):
            raise ValueError(f'{directory.name}/{tag} fails the native Boot or modulus audit')
        with trace.open() as stream:
            boot_ms = [int(row['duration_ns']) / 1e6 for row in csv.DictReader(stream)
                       if row['event'] == 'compute' and row['op'] == 'Boot']
        if is_bert:
            metrics = bert_metrics(fixture, decoded, layout, case['samples'][tag]['tokens'])
            rel_l2 = metrics['rel_l2_real_all_tokens']
        else:
            metrics = _eval_slots(fixture, decoded, is_bert=False)
            ref = np.asarray(fixture['expected_outputs'][0]['values'])
            real = np.asarray(decoded['outputs'][0]['real'])
            rel_l2 = float(np.linalg.norm(real - ref) / np.linalg.norm(ref))
        metrics.update(rel_L2=rel_l2, native_boot_instructions=report['native_boot_instructions'],
                       rotation_keys=len(report['rotation_key_basis']), online_execution_ms=report['online_execution_ms'],
                       first_boot_ms=boot_ms[0], steady_boot_median_ms=median(boot_ms[1:] or boot_ms),
                       encode_submission_ms=report['shared_init_timing']['encode_submission_ms'],
                       key_generation_ms=report['key_generation_ms'], shared_init_ms=report['shared_init_ms'],
                       shared_setup_ms=report['shared_setup_ms'], allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                       formal_security='NOT_MET', operators=operators)
        runs[tag] = metrics
    if len({(row['shared_init_ms'], row['shared_setup_ms']) for row in runs.values()}) != 1:
        raise ValueError(f'{directory.name} did not share runner initialization across the frozen inputs')
    return runs


def _performance(name, model):
    runs = model['runs']
    if name == BERT:
        heldout = [runs[tag] for tag in BERT_TAGS if tag != 'cal_0']
        relative = median(row['rel_L2'] for row in heldout)
        padding = max(max(row['padding_max_real'], row['padding_max_imag']) for row in heldout)
        model['tier2'] = dict(real_relative_l2_median=relative, max_padding=padding,
                              passed=relative <= 1e-3 and padding <= 1e-6)
        return dict(boots=all(row['native_boot_instructions'] == 58 for row in runs.values()),
                    keys=all(row['rotation_keys'] == 28 for row in runs.values()),
                    online=median(row['online_execution_ms'] for row in runs.values()) <= 3750,
                    tier2=model['tier2']['passed'])
    direct = name == RESNET_DIRECT
    gate = dict(boots=all(row['native_boot_instructions'] == 25 for row in runs.values()),
                keys=all(row['rotation_keys'] == 77 if direct else row['rotation_keys'] <= 52 for row in runs.values()),
                online=runs['pass2']['online_execution_ms'] <= (3450 if direct else 3550),
                encoding=all(row['encode_submission_ms'] <= 185000 for row in runs.values()),
                classification=all(row['predicted_class'] == 6 for row in runs.values()),
                real=all(row['rel_L2'] <= 7e-4 and row['max_abs_real'] <= 1.1e-2 for row in runs.values()),
                imaginary=all(row['max_abs_imag'] <= 1e-5 for row in runs.values()))
    if not direct:
        gate['key_generation'] = all(row['key_generation_ms'] <= 48000 for row in runs.values())
    return gate


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R20A_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  models={}, formal_security='NOT_MET', original_tolerance='NOT_EVALUATED', binary_rebuilds=0)
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked hecate-opt and runner are required')
        selection = read(root/'stage/selection.json')
        result.update(status='R20A_BLOCKED_A800', comparison=selection['comparison'])
        for name in ARMS:
            r19c._settle_gpu(root)
            model = result['models'][name] = _run_arm(root, runner, name, selection['models'][name])
            model['performance'] = _performance(name, model)
        runs = [row for model in result['models'].values() for row in model['runs'].values()]
        passed = all(all(model['performance'].values()) for model in result['models'].values())
        result.update(status='R20A_FULL_PASS' if passed else 'R20A_A800_COMPLETE_PARTIAL',
                      original_tolerance=dict(passed=sum(row['original_tolerance_passed'] for row in runs), trials=len(runs)))
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac','stage','a800'), required=True)
    for option in ('output','mac-summary','assets','r19c-selection','r19d-stage','r19f-stage','root','build-root','runner'):
        parser.add_argument('--'+option, type=lambda path: Path(path).resolve())
    parser.add_argument('--component', choices=COMPONENTS)
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('--stage a800 requires --root and the locked runner location')
        return _a800(args)
    args.output = args.output or (RESULTS_DIR/'r20a')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'stage':
        return _stage(args)
    if sys.platform != 'darwin':
        parser.error('Mac offline preflight requires macOS')
    base = args.output.parent
    args.assets = args.assets or base/'r19a/mac-assets.json'
    args.r19c_selection = args.r19c_selection or base/'r19c/selection.json'
    args.r19d_stage = args.r19d_stage or base/'r19d/revised/stage'
    args.r19f_stage = args.r19f_stage or base/'r19f/coverage-revised/stage'
    return _mac(args)


if __name__ == '__main__':
    sys.exit(main())

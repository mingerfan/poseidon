"""R19d frozen-model planning and ciphertext evaluation on the existing A800."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (
    S2C_PROFILE as Q43_BOOT, _asset_inputs, _replay_trace, _trace_instructions, read, write,
)
from arranger.experiments.r19c_s2c_precision_speed_eval import (
    LOW_AMPLITUDES, WEIGHTS, _compare, _eligible_cases, _return_types, _trace,
)


MODELS = ('bert-layer0', 'resnet20')
CAP_Q43 = 0.24
LADDER_CAPS = (0.12, 0.18, 0.24)
Q50_MODES = ('s2c_q50p25', 's2c_ladder')
Q50_ARMS = {'resnet20-q50-fixed': 's2c_q50p25', 'resnet20-q50-ladder': 's2c_ladder'}
MAX_Q50_BOOTS = 30
MIN_RESCALES_SAVED = 1400
Q50_BOOT = 's2c-first-degree59-da2-q50p25'
JOB, NODE = '5475094', 'gpu2'
GPU_UUID = 'GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e'
SMOKE_SOURCE = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def ladder_smoke(x: Cipher[1,2,4]):
    y = pack(x, layout="token")
    z = act(y, fn="square", method="exact")
    return z
'''


def select_relmax(sweep):
    points = sweep['points']
    if tuple(row['amplitude'] for row in points) != LOW_AMPLITUDES:
        raise ValueError('Expected the complete seven-point amplitude sweep')
    ratios = {}
    for row in points:
        peak = max(row['max_abs_real'], row['max_abs_imag'])
        ratio = peak / row['amplitude']
        if not math.isfinite(ratio) or ratio < 0 or not math.isclose(ratio, row['rel_max'], rel_tol=1e-12):
            raise ValueError(f"Invalid peak error at amplitude {row['amplitude']}")
        ratios[row['amplitude']] = ratio
    best = min(ratios.values())
    return max(amplitude for amplitude, ratio in ratios.items() if ratio <= 1.10 * best), best, ratios


def _case(out, component, assets, mode, cap, weight, frozen_fixtures):
    import numpy as np

    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r19b_bert_multitoken_eval import _fixture, _sample_inputs
    from arranger.export.gpu import repack_program

    started = time.monotonic()
    original, weights, approximations, calibration, _, samples = assets
    bert = component == 'bert-layer0'
    out.mkdir(parents=True)
    package = repack_program(print_program(original), weights, approximations, out/'export',
                             scale_mode=mode, token_layout='multi_token' if bert else 'token',
                             calibration_inputs=calibration, boot_range_cap=cap,
                             atten_noise_weight=weight)
    program = parse((package/'program.ptdsl').read_text())
    weights_path = package.parent/'weights'/f'{program.name}.npz'
    plan = read(package/'config/refresh_plan.json')
    rotation = 'naf_pow2' if bert else 'direct'
    eager = _trace(package, weights_path, out/'eager', lazy=False, rotation=rotation)
    path = _trace(package, weights_path, out/'trace', lazy=True, rotation=rotation)
    old = _trace_instructions(eager)
    new = _trace_instructions(path)
    counts = Counter(op for _, op, _, _ in new[0])
    boot_rows = read(path.parent/'agent_boot_trace.json')
    if (len(boot_rows) != plan['boots'] or boot_rows != read(eager.parent/'agent_boot_trace.json')
            or _return_types(path) != _return_types(eager)):
        raise ValueError('Lazy reductions changed Boot or output boundaries')
    (out/'samples').mkdir()
    rows = {}
    for tag, (sample, metadata) in samples.items():
        packed = _sample_inputs(program, sample)
        reference, _ = _replay_trace(old, packed)
        output, peaks = _replay_trace(new, packed)
        expected = np.asarray([row['values'] for row in
                               read(frozen_fixtures/f'{tag}.json')['expected_outputs']])
        difference = max(_compare(output, reference), _compare(output, expected))
        if difference > 1e-12 or peaks.keys() != {row['agent_node'] for row in boot_rows}:
            raise ValueError(f'{component} {tag} failed independent frozen replay')
        rows[tag] = dict(metadata, max_math_error=difference, max_boot_peak=max(peaks.values(), default=0),
                         sites_over_0p90=sum(peak > 0.90 for peak in peaks.values()))
        write(out/'samples'/f'{tag}.json', _fixture(packed, expected))
    info = read(path.parent/'trace_rotation_summary.json')
    attenuation = plan.get('boot_atten_k', {})
    record = dict(path=str(out), package=str(package.relative_to(out)), scale_mode=mode, cap=cap,
                  atten_noise_weight=weight, boots=plan['boots'], samples=rows, ops=counts,
                  sum_2_pow_k=plan['boots'] + sum((1 << k) - 1 for k in attenuation.values()),
                  trace_dir=path.parent.name, rotation=rotation, rotation_summary=info,
                  wall_s=time.monotonic() - started)
    record['rescale_fusion'] = read(path.parent/'s2c_lazy_rescale_summary.json')
    record['eager_rescales'] = sum(op == 'rescalec' for _, op, _, _ in old[0])
    if record['eager_rescales'] - counts['rescalec'] != record['rescale_fusion']['rescales_eliminated']:
        raise ValueError('The emitted Rescale count differs from the fusion plan')
    write(out/'case-summary.json', record)
    return record


def _q50_admitted(cases, modes):
    return [row for row in cases if row['scale_mode'] in modes and row['boots'] <= MAX_Q50_BOOTS
            and row['rescale_fusion']['rescales_eliminated'] >= MIN_RESCALES_SAVED
            and row['samples']['train:0']['max_math_error'] <= 1e-12]


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    args.output.mkdir(parents=True, exist_ok=True)
    assets = args.assets or args.output.parent/'r19a/mac-assets.json'
    previous = args.previous_selection or args.output.parent/'r19c/a800-failover.tbmqk0/selection.json'
    if args.component:
        component = args.component
        inputs = _asset_inputs(component, read(assets))
        frozen = Path(read(previous)['models'][component]['path'])/'samples'
        if component == 'bert-layer0':
            grid = [('s2c_v4', CAP_Q43, weight) for weight in WEIGHTS]
        else:
            caps = LADDER_CAPS if args.cap_q50 is None else (args.cap_q50,)
            modes = Q50_MODES[:1] if args.reuse_mac or args.fixed_only else Q50_MODES
            grid = [('s2c_v4', CAP_Q43, 0.0)] if not args.reuse_mac and args.cap_q50 is None else []
            grid.extend((mode, cap, weight) for mode in modes for cap in caps for weight in WEIGHTS)
        rows = []
        report_path = args.output/f'{component}.json'
        try:
            for mode, cap, weight in grid:
                directory = args.output/component/f'{mode}-cap-{cap:.2f}-weight-{weight:.2f}'
                item = _case(directory, component, inputs, mode, cap, weight, frozen)
                rows.append(item)
                print(f'{mode} {cap}/{weight}: {item["boots"]} Boot and {item["ops"]["rescalec"]} Rescale', flush=True)
            write(report_path, dict(status='complete', cases=rows, peak_rss_bytes=_cpu_memory()))
        except Exception as error:
            write(report_path, dict(status='blocked', cases=rows, error=str(error)))
            raise
        return
    retained = read(args.reuse_mac)['models'] if args.reuse_mac else None
    models = {'bert-layer0': retained['bert-layer0']} if retained else {}
    components = MODELS if args.cap_q50 is None and not retained else ('resnet20',)
    for component in components:
        command = [sys.executable, '-B', '-m', 'arranger.experiments.r19d_tier2_and_resnet20_q50_eval',
                   '--stage', 'mac', '--output', str(args.output), '--assets', str(assets),
                   '--previous-selection', str(previous)]
        if args.cap_q50 is not None:
            command.extend(('--cap-q50', str(args.cap_q50)))
        if args.reuse_mac:
            command.extend(('--reuse-mac', str(args.reuse_mac)))
        if args.fixed_only:
            command.append('--fixed-only')
        models[component] = run_component(args.output, command, component)
        if models[component]['status'] != 'complete':
            write(args.output/'mac-summary.json', dict(status='R19D_BLOCKED_MAC_PREFLIGHT', models=models))
            raise ValueError(models[component]['error'])
    if retained:
        previous_cnn = retained['resnet20']
        cnn = models['resnet20']
        cnn['cases'][:0] = [row for row in previous_cnn['cases'] if row['scale_mode'] != Q50_MODES[0]]
        cnn['guard_peak_rss_bytes'] = max(cnn['guard_peak_rss_bytes'], previous_cnn['guard_peak_rss_bytes'])
    bert = (_eligible_cases(models['bert-layer0']['cases'], 'bert-layer0', CAP_Q43)
            if 'bert-layer0' in models else [])
    modes = Q50_MODES[:1] if args.fixed_only else Q50_MODES
    q50 = _q50_admitted(models['resnet20']['cases'], modes)
    admitted = {row['scale_mode'] for row in q50} == set(modes)
    status = 'R19D_MAC_PASS' if (bert or args.cap_q50 is not None) and admitted else 'R19D_BLOCKED_MAC_PLAN_GATE'
    write(args.output/'mac-summary.json', dict(status=status, models=models,
          bert_selection=bert[0] if bert else None, q50_eligible=q50))
    if status != 'R19D_MAC_PASS':
        raise ValueError(status)


def _prepare_smoke(out):
    import numpy as np

    from arranger.experiments.r19b_bert_multitoken_eval import _fixture
    from arranger.export.gpu import PoseidonGpuProfile, repack_program
    from arranger.export.poseidon_gpu_boot import boot_locations
    from arranger.export.poseidon_gpu_scale import emit
    from arranger.manage.greedy import RecordingBackend

    profile = PoseidonGpuProfile('s2c_ladder')
    frozen = {'z': dict(fn='square', method='exact', op_id=1)}
    package = repack_program(SMOKE_SOURCE, {}, frozen, out/'export', scale_mode='s2c_ladder',
                             boot_range_cap=CAP_Q43)
    tape = RecordingBackend(profile.slots)
    x = tape.input(0)
    high = x*x + x
    low = high*high
    final = (low*low).bootstrap()
    tape.output([final])
    tags, evidence = boot_locations(tape, [0], dict(boots=1, outputs=[[0, 0]], substitutions=[]))
    trace = out/'trace'
    trace.mkdir()
    boot_levels, aligned = {}, {}
    emit(tape, trace/'trace_model.mlir.gz', profile.spec, name='ladder_smoke', locations=tags,
         multiply_levels=3, scale_mode='s2c_ladder', rns_moduli=profile.q_primes,
         boot_input_levels=boot_levels, boot_scale_aligned=aligned)
    evidence[0].update(emitter_input_level=next(iter(boot_levels.values())),
                       boot_scale_align=bool(aligned))
    write(trace/'agent_boot_trace.json', evidence)
    data = np.linspace(-0.125, 0.125, profile.slots)
    reference = ((data*data + data)**2)**2
    write(out/'fixture.json', _fixture([data], [reference]))
    write(out/'selection.json', dict(package=str(package.relative_to(out)), boots=1))


def _assert_a800(root):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu

    if os.environ.get('SLURM_JOB_ID') != JOB or socket.gethostname().split('.')[0] != NODE:
        raise ValueError(f'Expected existing Slurm job {JOB} on {NODE}')
    device = gpu.gpu_snapshot()
    active = subprocess.check_output(['nvidia-smi', '--id=' + GPU_UUID, '--query-compute-apps=pid',
                                     '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    if active or device['utilization_percent'] > 5:
        raise ValueError('The assigned A800 is occupied')
    if device['memory_free_mib'] < 40960 or shutil.disk_usage(root).free < 4 * 2**30:
        raise ValueError('The assigned A800 or node scratch lacks its free capacity reserve')


def _smoke(root, runner):
    import numpy as np

    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19a_s2c_gpu_eval import _compiled_model
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    _assert_a800(root)
    stage = root/'stage/smoke'
    plan, plan_path, bundle, package, compilation = _compiled_model(root, 'smoke', read(stage/'selection.json'))
    fixture = read(stage/'fixture.json')
    for group, values in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
        for row, value in zip(fixture[group], plan[values], strict=True):
            row['value_id'] = value
    dest = root/'smoke'
    paths = [dest/key for key in ('fixture.json', 'report.json', 'decoded.json', 'runtime-trace')]
    write(paths[0], fixture)
    code, wall, peak = _execute_runner([str(runner), str(plan_path), str(package/'config/operator-spec.json'),
                                      *map(str, paths[:3]), '--bundle', str(bundle), '--trace', str(paths[3]),
                                      '--s2c-profile', Q50_BOOT], dest, limit_memory=False)
    if code not in (0, 1):
        raise ValueError(f'The locked runner exited {code} during the ladder smoke test')
    runner_report = read(paths[1])
    slots, = read(paths[2])['outputs']
    expected = np.asarray(fixture['expected_outputs'][0]['values'])
    residual = np.asarray(slots['real']) - expected + 1j * np.asarray(slots['imaginary'])
    execution, boots = _operator_trace(dest/'runtime-trace.rank0.csv')
    expected_boot = Counter((str(op['ordinal']), str(op['output'])) for op in plan['execution']
                            if op.get('op') == 'boot')
    primes = read(package/'config/moduli.json')
    maximum = float(np.max(np.abs(residual)))
    if (runner_report['stage'] != 'complete' or runner_report['host_boot_instructions'] != 0
            or runner_report['native_boot_instructions'] != 1 or boots != expected_boot
            or runner_report['actual_q_moduli'] != primes['q_primes']
            or runner_report['actual_p_moduli'] != primes['p_primes']
            or not math.isfinite(maximum) or maximum > 1e-3):
        raise ValueError(f'Native ladder smoke failed with max complex error {maximum:.9g}')
    return dict(compile=compilation, boot_instructions=1, operators=execution, max_abs_complex=maximum,
                elapsed_s=wall, peak_mib=peak, formal_security='NOT_MET')


def _q50_probe(root, runner):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner

    _assert_a800(root)
    stage = root/'stage/smoke'
    primes = read(stage/read(stage/'selection.json')['package']/'config/moduli.json')
    dest = root/'q50p25-probe'
    dest.mkdir()
    raw = root/'sweep-q50p25-low.json'
    code, wall, peak = _execute_runner([str(runner), '--amplitude-sweep', str(raw),
                                      '--s2c-profile', Q50_BOOT], dest, limit_memory=False)
    sweep = read(raw)
    if (code or sweep['profile_id'] != Q50_BOOT or sweep['stage'] != 'complete'
            or sweep['q_primes'] != primes['q_primes'] or sweep['p_primes'] != primes['p_primes']
            or (sweep['slots'], sweep['output_level'], sweep['output_scale_log2']) != (32768, 30, 40)):
        raise ValueError('The locked q50p25 sweep differs from its staged profile')
    cap, minimum, ratios = select_relmax(sweep)
    return dict(cap_q50=cap, minimum_rel_max=minimum, rel_max_by_amplitude=ratios, elapsed_s=wall, peak_mib=peak,
                main_secret_hw=sweep['main_secret_hw'], formal_security='NOT_MET')


def _stage_cases(args):
    mac = read(args.mac_summary)
    if mac['status'] != 'R19D_MAC_PASS':
        raise ValueError('Staging requires the successful Mac report')
    if args.sweep_summary is None:
        _prepare_smoke(args.output/'stage/smoke')
        return
    probes = read(args.sweep_summary)
    if probes['status'] != 'R19D_PROBES_PASS':
        raise ValueError('Model staging requires the completed ladder smoke and q50p25 sweep')
    cap = probes['q50p25']['cap_q50']
    q43 = next(row for row in mac['models']['resnet20']['cases'] if row['scale_mode'] == 's2c_v4')
    stage = args.output/'stage'
    stage.mkdir(parents=True, exist_ok=True)
    selected = {'bert-layer0': mac['bert_selection'], 'resnet20-q43': q43}
    eligible = (read(args.cap_report) if args.cap_report else mac)['q50_eligible']
    for arm, mode in Q50_ARMS.items():
        if mode == 's2c_ladder' and probes['smoke']['status'] != 'PASS':
            continue
        candidates = [row for row in eligible if row['scale_mode'] == mode and row['cap'] == cap
                      and row['samples']['train:0']['max_boot_peak'] <= min(0.90, 1.35*cap)]
        if not candidates:
            raise ValueError(f'No {mode} candidate meets the Mac gates at measured cap {cap}')
        expected_boots = 24 if mode == 's2c_q50p25' else 23
        selected[arm] = min(candidates, key=lambda row: (
            row['boots'] != expected_boots, row['sum_2_pow_k'], row['boots'], row['atten_noise_weight']))
    for name, case in selected.items():
        source = Path(case['path'])
        dest = stage/name
        dest.mkdir()
        for directory in ('export', 'samples'):
            shutil.copytree(source/directory, dest/directory)
        shutil.copytree(source/case['trace_dir'], dest/'trace')
        case['naf' if name == 'bert-layer0' else 'direct'] = case['rotation_summary']
        if name in Q50_ARMS:
            retry = stage/f'{name}-naf'
            retry.mkdir()
            for directory in ('export', 'samples'):
                shutil.copytree(dest/directory, retry/directory)
            package = retry/case['package']
            weights_path, = (package.parent/'weights').glob('*.npz')
            fallback = _trace(package, weights_path, retry/'trace', lazy=True, rotation='naf_pow2')
            primary = dest/'trace/trace_model.mlir.gz'
            if (_return_types(fallback) != _return_types(primary)
                    or read(fallback.parent/'agent_boot_trace.json') != read(primary.parent/'agent_boot_trace.json')):
                raise ValueError('q50p25 NAF fallback changes physical Boot or output boundaries')
            case['naf'] = read(fallback.parent/'trace_rotation_summary.json')
    write(stage/'selection.json', dict(models=selected, probes=probes))


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root.resolve()
    runner = args.runner or args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
    if not os.access(runner, os.X_OK):
        raise ValueError('The existing pinned runner is required')
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    _assert_a800(root)
    report = dict(status='R19D_BLOCKED_A800', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  formal_security='NOT_MET')
    if args.phase == 'probes':
        try:
            if args.smoke_summary is not None:
                previous = read(args.smoke_summary)
                if (previous['job'], previous['node'], previous['gpu_uuid']) != (int(JOB), NODE, GPU_UUID):
                    raise ValueError('The saved smoke report is from a different allocation')
                report['smoke'] = previous['smoke']
                print('Resumed with the existing ladder smoke result', flush=True)
            else:
                try:
                    report['smoke'] = dict(status='PASS', **_smoke(root, runner))
                    print(f'Native ladder smoke decoded: {report["smoke"]["max_abs_complex"]:.5g}', flush=True)
                except (ValueError, subprocess.SubprocessError) as error:
                    report['smoke'] = dict(status='BLOCKED', error=str(error), skipped_arm='resnet20-q50-ladder')
                    print(f'S2C ladder smoke blocked; Arm 3b skipped: {error}', flush=True)
            r19c._settle_gpu(root)
            report['q50p25'] = _q50_probe(root, runner)
            report['status'] = 'R19D_PROBES_PASS'
        except Exception as error:
            report['error'] = str(error)
            raise
        finally:
            write(root/'probes-summary.json', report)
        return
    selected = read(root/'stage/selection.json')
    report['probes'] = selected['probes']
    report['selection'] = {
        name: {key: case[key] for key in ('scale_mode', 'cap', 'atten_noise_weight', 'boots')}
        for name, case in selected['models'].items()
    }
    report['models'] = {}
    try:
        for name, case in selected['models'].items():
            component = 'bert-layer0' if name == 'bert-layer0' else 'resnet20'
            r19c.S2C_PROFILE = Q50_BOOT if name in Q50_ARMS else Q43_BOOT
            r19c._settle_gpu(root)
            try:
                model = r19c._run_model(root, runner, component, name, case, case['rotation'])
            except r19c.DirectRotationMemoryLimit as error:
                if name not in Q50_ARMS or 'naf' not in case:
                    raise
                report.setdefault('direct_rotation_memory_failure', {})[name] = str(error)
                r19c._settle_gpu(root)
                model = r19c._run_model(root, runner, component, f'{name}-naf', case, 'naf_pow2')
            report['models'][name] = model
        bert = report['models']['bert-layer0']
        passing = (bert['tier2']['passed']
                   and statistics.median(row['runtime']['online_execution_ms'] for row in bert['runs']) < 4000
                   and any(model['compilation']['boots'] <= MAX_Q50_BOOTS
                           and model['runs'][0]['max_abs_real'] <= 0.01
                           for name, model in report['models'].items() if name in Q50_ARMS))
        report['status'] = 'R19D_FULL_PASS' if passing else 'R19D_A800_COMPLETE_PARTIAL'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'stage', 'a800'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--component', choices=MODELS)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--previous-selection', type=Path)
    parser.add_argument('--cap-q50', type=float)
    parser.add_argument('--fixed-only', action='store_true')
    parser.add_argument('--reuse-mac', type=Path)
    parser.add_argument('--mac-summary', type=Path)
    parser.add_argument('--sweep-summary', type=Path)
    parser.add_argument('--smoke-summary', type=Path)
    parser.add_argument('--cap-report', type=Path)
    parser.add_argument('--phase', choices=('probes', 'models'), default='probes')
    parser.add_argument('--root', type=Path)
    parser.add_argument('--build-root', type=Path)
    parser.add_argument('--runner', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'mac':
        _mac(args)
    elif args.stage == 'stage':
        _stage_cases(args)
    else:
        _a800(args)


if __name__ == '__main__':
    main()

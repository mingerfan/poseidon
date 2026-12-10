"""Evaluate sensitivity attenuation and cyclic convolution under the locked S2C profile."""

import argparse
from collections import Counter
import csv
import gc
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import _asset_inputs, _compiled_model, read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import (
    BERT_TAGS, COMPONENTS, VAL_INDICES, VAL_TAGS, _metrics_resnet, _replay, _shared_initialization, _val32_shard,
    summarize_bert, summarize_val32, validate_val32_selection,
)
from arranger.paths import RESULTS_DIR


BERT_Q50_SENS_HYBRID2 = 'bert-layer0-q50-sens-hybrid2'
BERT_Q50_SENS_DIRECT = 'bert-layer0-q50-sens-direct'
RESNET_EVEN30_CYCLIC_VAL32 = 'resnet20-q50-even30-cyclic-val32'
ARMS = (BERT_Q50_SENS_HYBRID2, BERT_Q50_SENS_DIRECT, RESNET_EVEN30_CYCLIC_VAL32)
ROTATIONS = {BERT_Q50_SENS_HYBRID2: (1210, 81), BERT_Q50_SENS_DIRECT: (986, 177),
             RESNET_EVEN30_CYCLIC_VAL32: (995, 76)}
VAL03_EXTRA_TAGS = ('val_03_rep1', 'val_03_rep2', 'val_03_rep3', 'val_03_rep4')
VAL03_FIVE_PASS_TAGS = ('val_03', *VAL03_EXTRA_TAGS)


def mac_gate(arm, case):
    bert = arm != RESNET_EVEN30_CYCLIC_VAL32
    rotate, keys = ROTATIONS[arm]
    rotation, alap = case['rotation_summary'], case['alap']
    samples, calibration = case['samples'], case['calibration']
    gate = dict(
        boots=case['boots'] == (20 if bert else 18),
        rescales=case['ops']['rescalec'] == (380 if bert else 420),
        rotations=case['ops']['rotatec'] == rotate and rotation['distinct_offsets'] == keys,
        levels=alap['avg_rotate_level_after'] <= (13.0 if bert else 11.5),
        sumM=case['sumM'] <= (800 if bert else 160),
        samples=set(samples) == set(BERT_TAGS if bert else VAL_TAGS) and all(
            row['max_math_error'] <= 1e-12 and row['sites_over_0p90'] == 0
            and row['max_boot_peak'] <= (.65 if bert else .25) for row in samples.values()),
        calibration=bool(calibration) and all(
            row['max_boot_peak'] <= (.505 if bert else .162) and row['sites_over_0p90'] == 0
            for row in calibration.values()),
    )
    if bert:
        gate['calibration'] &= len(calibration) == 24 and all(
            row['max_math_error'] <= 1e-12 for row in calibration.values())
        if arm == BERT_Q50_SENS_HYBRID2:
            gate['min_uses_and_drop'] = (rotation['rotation_min_uses'] == 2 and
                                        alap['avg_rotate_level_before'] - alap['avg_rotate_level_after'] >= 8.0)
    else:
        gate.update(graph=case['ops']['mulcc'] == 152 and alap['emitted_encodes'] <= 2500 and case['xavg_sites'] == 18,
                    split=set(samples) == set(VAL_TAGS)
                    and tuple(samples[tag]['cifar_test_index'] for tag in VAL_TAGS) == VAL_INDICES,
                    top1=all(row['approx_predicted_class'] == row['label'] for row in samples.values()))
    return gate


def _mac_worker(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import (
        BERT_Q50_HYBRID2, _bert_samples, _emit, _resnet_samples, _trace_case, even_relu_program,
    )
    from arranger.export.gpu import repack_program

    root = args.output/args.component
    root.mkdir()
    started = time.monotonic()
    report = dict(status='blocked', arms={})
    bert = args.component == 'bert-layer0'
    try:
        original, weights, approximations, calibration, records, frozen = _asset_inputs(args.component, read(args.assets))
        program, table = (original, approximations) if bert else even_relu_program(original, approximations)
        package = repack_program(
            print_program(program), weights, table, root/'export', scale_mode='s2c_q50p25',
            token_layout='multi_token' if bert else 'token', conv_schedule='standard' if bert else 'factorized_cyclic',
            calibration_inputs=calibration, boot_range_cap=.36 if bert else .12, atten_noise_weight=.05,
            boot_atten_mode='xavg_sens' if bert else 'xavg_int', latency_model='profile' if bert else 'a800_linear_lazy')
        weights_path = package.parent/'weights'/f'{program.name}.npz'
        if bert:
            refs, cal, samples_dir = _bert_samples(
                args, parse((package/'program.ptdsl').read_text()), weights, table, calibration, records, frozen)
            plan = read(package/'config/refresh_plan.json')
            report['boot_sensitivities'] = len(plan['boot_sensitivities'])
        else:
            shard = _val32_shard(args.cifar_work_root)
            validate_val32_selection(shard, VAL_INDICES)
            validate_val32_selection(shard.resolve(), VAL_INDICES)
        gc.collect()
        for arm in (ARMS[:2] if bert else (RESNET_EVEN30_CYCLIC_VAL32,)):
            rotation_arm = BERT_Q50_HYBRID2 if arm == BERT_Q50_SENS_HYBRID2 else arm
            trace = _emit(package, weights_path, root/arm, rotation_arm)
            tape, sites, case = _trace_case(trace, package, root)
            report['arms'][arm] = case
            if bert:
                case['samples'] = {tag: dict(meta, **_replay(tape, packed, sites, ref))
                                   for tag, (packed, ref, meta) in refs.items()}
                case['calibration'] = {tag: dict(meta, **_replay(tape, packed, sites, ref))
                                       for tag, (packed, ref, meta) in cal.items()}
            else:
                samples_dir = root/'samples'
                samples_dir.mkdir()
                case['samples'], case['calibration'] = _resnet_samples(
                    shard, package, weights_path, original, weights, calibration, records, tape, sites, samples_dir)
                if _cpu_memory() >= 2 * 2**30:
                    raise ValueError('Sequential val32 exceeded the 2 GiB RSS requirement')
                write(root/'val32_manifest.json', dict(samples=case['samples'], shard=str(shard)))
            case['samples_path'] = str(samples_dir)
            case['gates'] = mac_gate(arm, case)
            print(arm, case['gates'], flush=True)
            del tape
            gc.collect()
        report['status'] = 'complete'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report.update(peak_rss_bytes=_cpu_memory(), wall_s=time.monotonic()-started)
        write(args.output/f'{args.component}.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output)]
    for key in ('assets', 'r19d_stage', 'r20b_stage', 'cifar_work_root'):
        value = getattr(args, key)
        if value is not None:
            command.extend(('--'+key.replace('_', '-'), str(value)))
    arms, components = {}, {}
    for name in COMPONENTS:
        case = components[name] = run_component(args.output, command, name)
        arms.update(case.get('arms', {}))
        if case['status'] != 'complete' or not all(all(row['gates'].values()) for row in case['arms'].values()):
            break
    passed = (set(arms) == set(ARMS) and all(x['status'] == 'complete' for x in components.values())
              and all(all(row['gates'].values()) for row in arms.values()))
    status = 'R20D_MAC_PASS' if passed else 'R20D_BLOCKED_MAC_GATE'
    write(args.output/'mac-summary.json', dict(status=status, components=components, arms=arms))
    print(status, flush=True)
    return 0 if passed else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R20D_MAC_PASS':
        raise ValueError('R20D_MAC_PASS is required before staging')
    root = args.output/'stage'
    root.mkdir()
    cases = {}
    for arm in ARMS:
        case = report['arms'][arm]
        dest = root/arm
        source = Path(case['path'])
        shutil.copytree(source, dest/'trace')
        shutil.copytree(source.parent/'export', dest/'export')
        (dest/'samples').mkdir()
        for tag in case['samples']:
            shutil.copy2(Path(case['samples_path'])/f'{tag}.json', dest/'samples'/f'{tag}.json')
        if arm == RESNET_EVEN30_CYCLIC_VAL32:
            shutil.copy2(source.parent/'val32_manifest.json', dest/'val32_manifest.json')
            for tag in VAL03_EXTRA_TAGS:
                shutil.copy2(dest/'samples/val_03.json', dest/'samples'/f'{tag}.json')
        cases[arm] = {key: case[key] for key in ('boots', 'package', 'rotation_summary', 'samples')}
    base = Path(os.environ.get('PT_RESULTS', args.output.parent))
    history = {name: read(base/name/'a800-summary.json')
               for name in ('r20b', 'r20c')}
    write(root/'selection.json', dict(status=report['status'], models=cases, comparison=history))


def summarize_val03_five_pass(runs):
    fields = ('ciphertext_predicted_class', 'rel_L2', 'max_abs_real', 'max_abs_imag')
    passes = {}
    for tag in VAL03_FIVE_PASS_TAGS:
        row = runs[tag]
        value = {key: row[key] for key in fields}
        value['clean_pass'] = (row['ciphertext_predicted_class'] == 3
                               and row['rel_L2'] <= 1.2e-3 and row['max_abs_imag'] <= 1e-5)
        value['original_tolerance_passed'] = row['original_tolerance_passed']
        passes[tag] = value
    count = sum(row['clean_pass'] for row in passes.values())
    return dict(cifar_test_index=9003, samples=5, clean_passes=count, passed=count >= 4, runs=passes)


def performance_gate(arm, model):
    summary = model['summary']
    rows = model['runs'].values()
    bert = arm != RESNET_EVEN30_CYCLIC_VAL32
    gate = dict(boots=all(row['native_boot_instructions'] == (20 if bert else 18) for row in rows),
                keys=all(row['rotation_keys'] == ROTATIONS[arm][1] for row in rows))
    if bert:
        hybrid = arm == BERT_Q50_SENS_HYBRID2
        gate.update(tier2=summary['tier2']['passed'],
                    online=summary['online_execution_ms']['median'] <= (3080 if hybrid else 2800))
        if hybrid:
            gate['key_generation'] = summary['key_generation_ms'] <= 65000
        else:
            gate.update(memory=summary['allocated_peak_bytes'] <= 60 * 2**30, imaginary=summary['max_abs_imag'] <= 2e-4)
    else:
        gate.update(encoding=summary['encode_submission_ms'] <= 115000,
                    online=summary['steady_online_ms']['median'] <= 2650,
                    classification=summary['approx_plaintext_agreement'] >= 31 and summary['ciphertext_top1_correct'] >= 31,
                    real=summary['rel_L2']['median'] <= 6.5e-4 and summary['rel_L2']['max'] <= 1.2e-3,
                    imaginary=summary['max_abs_imag']['max'] <= 1e-5,
                    val03_five_pass=model['val03_five_pass']['passed'])
    return gate


def stage_verdict(models):
    if set(models) != set(ARMS):
        raise ValueError('All three audited R20d Arms are required')
    for arm, tags in zip(ARMS, (BERT_TAGS, BERT_TAGS, (*VAL_TAGS, *VAL03_EXTRA_TAGS)), strict=True):
        if set(models[arm]['runs']) != set(tags):
            raise ValueError(f'{arm} lacks complete ciphertext evidence')
    return ('R20D_FULL_PASS' if all(all(performance_gate(arm, model).values()) for arm, model in models.items())
            else 'R20D_A800_COMPLETE_PARTIAL')


def _run_arm(root, runner, arm, case):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.kernels.layout import layout_from_record

    bert = arm != RESNET_EVEN30_CYCLIC_VAL32
    tags = BERT_TAGS if bert else (*VAL_TAGS, *VAL03_EXTRA_TAGS)
    stage, directory = root/'stage'/arm, root/arm
    plan, plan_path, bundle, package, compilation = _compiled_model(root, arm, case)
    compilation['compile_and_audit_wall_s'] = compilation['compile_and_full_audit_s']
    logical = read(plan_path.parent/'agent_boot_audit.json')['boots']
    physical = read(plan_path.parent/'runtime-plan-only-audit.json')['boots']
    if any(a.get(key, 1) != b.get(key, 1) for a, b in zip(logical, physical, strict=True)
           for key in ('atten_factor', 'atten_xavg')):
        raise ValueError(f'{arm} compiled Boot attenuation differs between the two audits')
    expected = Counter((str(row['ordinal']), str(row['output_id'])) for row in physical)
    print(arm, f'{len(physical)} Boot sites passed both compiler audits', flush=True)

    fixtures, run_dirs = [], []
    for tag in tags:
        dest = directory/tag
        dest.mkdir()
        fixture = read(stage/'samples'/f'{tag}.json')
        for group, ids in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[group], plan[ids], strict=True):
                row['value_id'] = value
        fixtures.append(dest/'fixture.json')
        run_dirs.append(dest)
        write(fixtures[-1], fixture)
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', Q50_BOOT, '--rotation-limit', str(ROTATIONS[arm][1]),
               '--fixtures', ','.join(map(str, fixtures))]
    for flag, name in (('--reports', 'report.json'), ('--decodeds', 'decoded.json'), ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(d/name) for d in run_dirs)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(wall_s=wall, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        raise ValueError(f'{arm} runner exited {code}')

    layout = layout_from_record(read(package/'interfaces/default.json')['outputs'][0]['layout']) if bert else None
    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag, dest, fixture in zip(tags, run_dirs, fixtures, strict=True):
        report, decoded = read(dest/'report.json'), read(dest/'decoded.json')
        trace = dest/'runtime-trace.csv.rank0.csv'
        operators, boot_trace = _operator_trace(trace)
        if (report['stage'] != 'complete' or report['native_boot_instructions'] != len(physical)
                or report['host_boot_instructions'] or report['real_ternary_secret'] != 'PASS'
                or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
                or boot_trace != expected):
            raise ValueError(f'{arm}/{tag} failed native Boot or modulus verification')
        with trace.open() as stream:
            boot_ms = [int(row['duration_ns'])/1e6 for row in csv.DictReader(stream)
                       if row['event'] == 'compute' and row['op'] == 'Boot']
        meta = case['samples']['val_03' if tag in VAL03_EXTRA_TAGS else tag]
        metrics = (bert_metrics(read(fixture), decoded, layout, meta['tokens']) if bert
                   else dict(_metrics_resnet(read(fixture), decoded), **meta))
        metrics.update(native_boot_instructions=report['native_boot_instructions'],
                       rotation_keys=len(report['rotation_key_basis']), online_execution_ms=report['online_execution_ms'],
                       boot_median_ms=median(boot_ms), encode_submission_ms=report['shared_init_timing']['encode_submission_ms'],
                       key_generation_ms=report['key_generation_ms'], shared_init_ms=report['shared_init_ms'],
                       shared_setup_ms=report['shared_setup_ms'],
                       allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                       operators=operators, boot_trace_passed=True)
        runs[tag] = metrics
        write(dest/'metrics.json', metrics)
        print(arm, tag, f'{metrics["online_execution_ms"]/1000:.3f} s online', flush=True)
    _shared_initialization(runs.values())
    model = dict(compilation=compilation, runs=runs, process_wall_s=wall, gpu_peak_mib=peak)
    if bert:
        model['summary'] = summarize_bert(runs)
        model['summary']['max_abs_imag'] = max(row['max_abs_imag'] for row in runs.values())
    else:
        model['summary'] = summarize_val32({tag: runs[tag] for tag in VAL_TAGS}, wall, peak)
        model['summary'].update(amortized_wall_per_image_s=None,
                                process_wall_includes_val03_repeats=True,
                                amortized_wall_per_execution_s=wall/len(tags))
        model['val03_five_pass'] = summarize_val03_five_pass(runs)
    return model


def _comparison(models, history):
    bert, resnet = [], []
    for round_, names, resnet_name, source in (
        ('R20b', ('bert-layer0-q43-alap-hybrid2', 'bert-layer0-q43-alap-direct'),
         'resnet20-q50-alap-direct-val32', history['r20b']['models']),
        ('R20c', ('bert-layer0-q50-alap-hybrid2', 'bert-layer0-q50-alap-direct'),
         'resnet20-q50-even30-bsgs-val32', history['r20c']['models']),
        ('R20d', ARMS[:2], RESNET_EVEN30_CYCLIC_VAL32, models),
    ):
        for name in names:
            group = source[name]
            row = next(iter(group['runs'].values()))
            bert.append(dict(round=round_, arm=name, boots=row['native_boot_instructions'], keys=row['rotation_keys'],
                             max_abs_imag=max(r['max_abs_imag'] for r in group['runs'].values()), **{
                                 key: group['summary'][key] for key in (
                                     'tier2', 'online_execution_ms', 'key_generation_ms', 'allocated_peak_bytes',
                                     'original_tolerance_passed', 'formal_security')
                             }))
        group = source[resnet_name]
        row = group['runs']['val_00']
        resnet.append(dict(round=round_, arm=resnet_name, boots=row['native_boot_instructions'],
                           keys=row['rotation_keys'], **group['summary']))
    return dict(bert=bert, resnet20=resnet)


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R20D_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, models={},
                  formal_security='NOT_MET', binary_rebuilds=0, native_boot_instructions=0, ciphertext_runs=0,
                  original_tolerance='NOT_EVALUATED')
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked hecate-opt and runner must be executable')
        selection = read(root/'stage/selection.json')
        if selection['status'] != 'R20D_MAC_PASS':
            raise ValueError('R20D_MAC_PASS is required before A800 execution')
        result['status'] = 'R20D_BLOCKED_A800'
        for arm in ARMS:
            r19c._settle_gpu(root)
            model = result['models'][arm] = _run_arm(root, runner, arm, selection['models'][arm])
            model['performance'] = performance_gate(arm, model)
            result['ciphertext_runs'] += len(model['runs'])
            result['native_boot_instructions'] += sum(row['native_boot_instructions'] for row in model['runs'].values())
        if (result['ciphertext_runs'], result['native_boot_instructions']) != (44, 808):
            raise ValueError('R20d ciphertext or native Boot evidence is incomplete')
        result.update(status=stage_verdict(result['models']),
                      val03_five_pass=result['models'][RESNET_EVEN30_CYCLIC_VAL32]['val03_five_pass'],
                      original_tolerance=dict(trials=44, passed=sum(
                          row['original_tolerance_passed'] for model in result['models'].values() for row in model['runs'].values())),
                      comparison_table=_comparison(result['models'], selection['comparison']))
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'stage', 'a800'), required=True)
    parser.add_argument('--component', choices=COMPONENTS)
    for option in ('output', 'mac-summary', 'assets', 'r19d-stage', 'r20b-stage', 'cifar-work-root',
                   'root', 'build-root', 'runner'):
        parser.add_argument('--'+option, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('A800 requires --root and the existing runner location')
        return _a800(args)
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r20d'
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'stage':
        return _stage(args)
    if sys.platform != 'darwin':
        parser.error('Mac offline evaluation requires macOS')
    base = Path(os.environ.get('PT_RESULTS', args.output.parent))
    args.assets = args.assets or base/'r19a/mac-assets.json'
    args.r19d_stage = args.r19d_stage or base/'r19d/revised/stage'
    args.r20b_stage = args.r20b_stage or base/'r20b/revised/stage'
    return _mac(args)


if __name__ == '__main__':
    sys.exit(main())

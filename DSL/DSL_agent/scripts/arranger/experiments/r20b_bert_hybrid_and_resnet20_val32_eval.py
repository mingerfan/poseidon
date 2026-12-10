"""Compare frozen BERT rotation policies and measure ResNet-20 on CIFAR val32."""

import argparse
from collections import Counter
import csv
import gc
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import (
    S2C_PROFILE, _assert_math, _asset_inputs, _compiled_model, _replay_trace,
    _trace_instructions, read, write,
)
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.experiments.r20a_alap_bnfold_hybrid_eval import BERT, BERT_TAGS, RESNET_DIRECT, R19F, _boot_check
from arranger.paths import RESULTS_DIR


BERT_HYBRID2 = 'bert-layer0-q43-alap-hybrid2'
BERT_DIRECT = 'bert-layer0-q43-alap-direct'
RESNET_VAL32 = 'resnet20-q50-alap-direct-val32'
ARMS = (BERT_HYBRID2, BERT_DIRECT, RESNET_VAL32)
COMPONENTS = ('bert-layer0', 'resnet20')
VAL_INDICES = tuple(range(9000, 9032))
VAL_TAGS = tuple(f'val_{i:02d}' for i in range(32))
ROTATIONS = {BERT_HYBRID2: (1210, 81), BERT_DIRECT: (986, 177), RESNET_VAL32: (1213, 77)}
SLOTS = 32768
MAC_RSS_LIMIT = 4 * 2**30
RECORDS = Path('platforms/aarch64-linux/results/agent-cifar-offline-records-r1804/cifar10-records')


def validate_val32_selection(shard, indices):
    if Path(shard).name != 'test-09000.records' or tuple(indices) != VAL_INDICES:
        raise ValueError('val32 requires test-09000.records rows 0 through 31')


def _load_val32(shard, indices):
    from arranger.data.cifar import normalize

    validate_val32_selection(shard, indices)
    source = shard.resolve()
    validate_val32_selection(source, indices)
    with source.open('rb', buffering=0) as stream:
        payload = stream.read(len(VAL_INDICES) * 3073)
    rows = np.frombuffer(payload, dtype=np.uint8).reshape(len(VAL_INDICES), 3073)
    return normalize(rows[:, 1:].reshape(-1, 3, 32, 32)), rows[:, 0].astype(np.int64)


def _val32_shard(work_root):
    sources = [work_root] if work_root else [
        os.environ.get('POSEIDON_WORK_ROOT'), '/private/tmp/poseidon-r14a.Ap7XtPwR/inputs/poseidon-work']
    for source in sources:
        if source:
            path = Path(source)/RECORDS/'test-09000.records'
            validate_val32_selection(path.resolve(), VAL_INDICES)
            if path.is_file():
                return path
    raise FileNotFoundError('Could not find the authorized test-09000.records shard')


def build_fixture(packed, reference):
    return dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                inputs=[dict(name='input_0', values=packed.tolist())],
                expected_outputs=[dict(name='output_0', values=reference.tolist())])


def _emit(package, weights, directory, arm):
    rotation = 'hybrid' if arm == BERT_HYBRID2 else 'direct'
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
               '--output-dir', str(directory), '--s2c-lazy-rescale', '--s2c-alap-levels',
               '--rotation-policy', rotation]
    if rotation == 'hybrid':
        command.extend(('--rotation-min-uses', '2'))
    with directory.with_suffix('.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return directory/'trace_model.mlir.gz'


def _replay(tape, inputs, sites, reference=None):
    actual, peaks = _replay_trace(tape, inputs)
    if set(peaks) != sites or not all(math.isfinite(value) for value in peaks.values()):
        raise ValueError('Ideal replay has missing or nonfinite Boot peaks')
    row = dict(max_boot_peak=max(peaks.values()), sites_over_0p90=sum(v > .9 for v in peaks.values()))
    if reference is not None:
        row['max_math_error'] = _assert_math(actual, reference)
    return row


def _exact_resnet_class(image, weights):
    def conv_bn(value, conv, bn, stride):
        padded = np.pad(value, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        result = np.einsum('cxyij,ocij->oxy', windows[:, ::stride, ::stride],
                           weights[conv+'.weight'], optimize=True)
        scale = weights[bn+'.weight'] / np.sqrt(weights[bn+'.running_var'] + 1e-5)
        return (result - weights[bn+'.running_mean'][:, None, None]) * scale[:, None, None] + weights[bn+'.bias'][:, None, None]

    value = np.maximum(conv_bn(image, 'conv1', 'bn1', 1), 0.0)
    for stage in range(1, 4):
        for block in range(3):
            prefix = f'layer{stage}.{block}'
            stride = 2 if stage > 1 and block == 0 else 1
            residual = value
            value = np.maximum(conv_bn(value, prefix+'.conv1', prefix+'.bn1', stride), 0.0)
            value = conv_bn(value, prefix+'.conv2', prefix+'.bn2', 1)
            if stride == 2:
                pad = residual.shape[0]//2
                residual = np.pad(residual[:, ::2, ::2], ((pad, pad), (0, 0), (0, 0)))
            value = np.maximum(value + residual, 0.0)
    logits = weights['linear.weight'] @ value.mean(axis=(1, 2)) + weights['linear.bias']
    return int(np.argmax(logits))


def _resnet_samples(args, package, weights_path, exact_weights, calibration, calibration_records,
                    tape, sites, frozen, samples_dir):
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    sys.path.insert(0, str(package))
    try:
        from resnet20 import runtime, weights
        from resnet20.numpy_backend import NumpyBackend

        weights = weights.load(weights_path)
        train = read(frozen/'samples/train:0.json')
        r19c = read(args.r19c_selection)['models']['resnet20']
        r19c_ref = read(Path(r19c['path'])/'samples/train:0.json')['expected_outputs']
        train0 = _replay(tape, [np.asarray(train['inputs'][0]['values'])], sites,
                         np.asarray([item['values'] for item in r19c_ref]))

        images = calibration['img']
        if not calibration_records or len(images) != len(calibration_records):
            raise ValueError('Expected the frozen ResNet-20 calibration inputs used by repack_program')
        measured = []
        for i, meta in enumerate(calibration_records):
            packed, = runtime.pack_arrays([images[i:i+1]])
            measured.append(dict(meta, **_replay(tape, [packed[0]], sites)))
        calibration_peaks = dict(source='repack_program.calibration_inputs', samples=measured,
                                 max_boot_peak=max(row['max_boot_peak'] for row in measured))
        write(samples_dir.parent/'calibration-diagnostics.json', dict(train0=train0, calibration=calibration_peaks))
        if max(train0['max_boot_peak'], calibration_peaks['max_boot_peak']) > .162:
            raise ValueError('Frozen repack calibration peak or train:0 peak exceeds 0.162')

        shard = _val32_shard(args.cifar_work_root)
        images, labels = _load_val32(shard, VAL_INDICES)
        manifest = {}
        for i, tag in enumerate(VAL_TAGS):
            packed = runtime.pack_arrays([images[i:i+1]])
            backend = NumpyBackend(SLOTS, batch=1)
            backend.bind(packed)
            runtime.invoke(backend, weights)
            output, = backend._outputs
            ref = output.value[0]
            replay = _replay(tape, [packed[0][0]], sites, ref[None])
            logits = np.sort(ref[:10])
            manifest[tag] = dict(replay, cifar_test_index=VAL_INDICES[i], label=int(labels[i]),
                                 approx_predicted_class=int(ref[:10].argmax()),
                                 approx_logit_margin=float(logits[-1] - logits[-2]),
                                 exact_predicted_class=_exact_resnet_class(images[i], exact_weights))
            write(samples_dir/f'{tag}.json', build_fixture(packed[0][0], ref))
            del backend, output, ref, packed
            # Backend-owned constants and outputs retain their backend.
            gc.collect()
            if _cpu_memory() > MAC_RSS_LIMIT:
                raise ValueError('Sequential val32 exceeded the Mac 4 GiB RSS limit')
        write(samples_dir.parent/'val32_manifest.json', dict(shard=str(shard), samples=manifest))
        return manifest, train0, calibration_peaks
    finally:
        sys.path.pop(0)


def mac_gate(arm, case):
    summary = case['alap']
    keys = case['rotation_summary']
    rotate, key_count = ROTATIONS[arm]
    bert = arm != RESNET_VAL32
    tags = BERT_TAGS if bert else VAL_TAGS
    samples = case['samples']
    gate = dict(
        frozen_boot_contract=case['frozen_boot_contract'],
        boots=case['boots'] == (58 if bert else 25),
        rescales=case['ops']['rescalec'] == (409 if bert else 593),
        rotations=case['ops']['rotatec'] == rotate and keys['distinct_offsets'] == key_count,
        lowering=summary['avg_rotate_level_after'] <= (17.5 if bert else 13.5),
        math_and_peak=set(samples) == set(tags) and all(
            row['max_math_error'] <= 1e-12 and row['sites_over_0p90'] == 0
            and row['max_boot_peak'] <= (.324 if bert else .35) for row in samples.values()),
    )
    if bert:
        gate['lowering'] &= summary['avg_rotate_level_before'] - summary['avg_rotate_level_after'] >= 2.5
        if arm == BERT_HYBRID2:
            gate['rotation_min_uses'] = keys['rotation_min_uses'] == 2
    else:
        gate.update(encodes=summary['emitted_encodes'] <= 2600,
                    split=tuple(samples[tag]['cifar_test_index'] for tag in VAL_TAGS) == VAL_INDICES,
                    calibration=case['train0']['max_math_error'] <= 1e-12
                    and bool(case['calibration']['samples'])
                    and max(case['train0']['max_boot_peak'], case['calibration']['max_boot_peak']) <= .162)
    return gate


def _mac_worker(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
    from arranger.export.gpu import repack_program

    component = args.component
    bert = component == 'bert-layer0'
    mode, cap = ('s2c_v4', .24) if bert else ('s2c_q50p25', .12)
    older_root, older_name = (args.r19d_stage, component) if bert else (args.r19f_stage, R19F)
    frozen = args.r20a_stage/(BERT if bert else RESNET_DIRECT)
    workspace = args.output/component
    workspace.mkdir()
    report = dict(status='blocked', arms={})
    started = time.monotonic()
    try:
        original, weights, approximations, calibration, calibration_records, frozen_samples = _asset_inputs(
            component, read(args.assets))
        package = repack_program(print_program(original), weights, approximations, workspace/'export',
                                 scale_mode=mode, token_layout='multi_token' if bert else 'token',
                                 conv_schedule='standard' if bert else 'factorized', calibration_inputs=calibration,
                                 boot_range_cap=cap, boot_atten_mode='pow2' if bert else 'xavg_int',
                                 atten_noise_weight=.05)
        weights_path = package.parent/'weights'/f'{original.name}.npz'
        frozen_meta = read(older_root/'selection.json')['models'][older_name]['samples']
        repacked = parse((package/'program.ptdsl').read_text())
        refs = {}
        for tag, (sample, meta) in frozen_samples.items():
            row = read(frozen/'samples'/f'{tag}.json')
            old_row = read(older_root/older_name/'samples'/f'{tag}.json')
            if (any(frozen_meta[tag].get(k) != meta.get(k) for k in ('index', 'sample_id', 'tokens'))
                    or row['inputs'] != old_row['inputs']
                    or not np.array_equal(_sample_inputs(repacked, sample), [v['values'] for v in row['inputs']])):
                raise ValueError(f'{tag} does not match the frozen metadata and packed inputs')
            refs[tag] = tuple(np.asarray([v['values'] for v in row[key]]) for key in ('inputs', 'expected_outputs'))
        for arm in (ARMS[:2] if bert else (RESNET_VAL32,)):
            trace = _emit(package, weights_path, workspace/arm, arm)
            tape = _trace_instructions(trace)
            sites = {row['agent_node'] for row in read(trace.parent/'agent_boot_trace.json')}
            case = dict(path=str(trace.parent), package=str(package.relative_to(workspace)), boots=len(sites),
                        ops=dict(Counter(row[1] for row in tape[0])),
                        rotation_summary=read(trace.parent/'trace_rotation_summary.json'),
                        alap=read(trace.parent/'s2c_alap_summary.json'),
                        frozen_boot_contract=all(_boot_check(trace, path/'trace/trace_model.mlir.gz')
                                                 for path in (frozen, older_root/older_name)))
            report['arms'][arm] = case
            if not case['frozen_boot_contract']:
                raise ValueError(f'{arm} changed the frozen Boot contract')
            if bert:
                case['samples'] = {}
                for tag in BERT_TAGS:
                    identity = {key: frozen_samples[tag][1][key] for key in ('index', 'sample_id', 'tokens')}
                    case['samples'][tag] = dict(identity, **_replay(tape, refs[tag][0], sites, refs[tag][1]))
                case['samples_path'] = str(frozen/'samples')
            else:
                dest = workspace/'samples'
                dest.mkdir()
                case['samples'], case['train0'], case['calibration'] = _resnet_samples(
                    args, package, weights_path, weights, calibration, calibration_records, tape, sites, frozen, dest)
                case['samples_path'] = str(dest)
                case['val32_manifest'] = str(workspace/'val32_manifest.json')
                case['plaintext_top1'] = {kind: sum(r[kind+'_predicted_class'] == r['label']
                                                     for r in case['samples'].values())/32
                                          for kind in ('approx', 'exact')}
            del tape
            case['gates'] = mac_gate(arm, case)
            print(arm, case['gates'], flush=True)
        report['status'] = 'complete'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report.update(peak_rss_bytes=_cpu_memory(), wall_s=time.monotonic() - started)
        write(args.output/f'{component}.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output)]
    for key in ('assets', 'r19c_selection', 'r19d_stage', 'r19f_stage', 'r20a_stage', 'cifar_work_root'):
        if getattr(args, key):
            command.extend(('--'+key.replace('_', '-'), str(getattr(args, key))))
    results, arms = {}, {}
    for component in COMPONENTS:
        result = results[component] = run_component(args.output, command, component)
        arms.update(result.get('arms', {}))
        if result['status'] != 'complete' or any(not all(a['gates'].values()) for a in result['arms'].values()):
            break
    passed = (set(arms) == set(ARMS) and all(r['status'] == 'complete' for r in results.values())
              and all(all(case['gates'].values()) for case in arms.values()))
    status = 'R20B_MAC_PASS' if passed else 'R20B_BLOCKED_MAC_GATE'
    write(args.output/'mac-summary.json', dict(status=status, components=results, arms=arms))
    print(status, flush=True)
    return 0 if passed else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R20B_MAC_PASS':
        raise ValueError('R20B_MAC_PASS is required before staging')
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
        if arm == RESNET_VAL32:
            shutil.copy2(case['val32_manifest'], dest/'val32_manifest.json')
        cases[arm] = {key: case[key] for key in ('boots', 'package', 'rotation_summary', 'samples')}
    results_root = Path(os.environ.get('PT_RESULTS', args.output.parent))
    history = {name: read(results_root/name/'a800-summary.json')['models']
               for name in ('r19d', 'r19e', 'r19f', 'r20a')}
    write(root/'selection.json', dict(status=report['status'], models=cases, comparison=history))


def _metrics_resnet(fixture, decoded):
    reference, = fixture['expected_outputs']
    actual, = decoded['outputs']
    if reference['name'] != actual['name'] or actual['name'] != 'output_0' or decoded['slots_per_output'] != SLOTS:
        raise ValueError('Unexpected ResNet-20 decoding interface')
    ref, real, imag = map(np.asarray, (reference['values'], actual['real'], actual['imaginary']))
    if any(array.shape != (SLOTS,) or not np.isfinite(array).all() for array in (ref, real, imag)):
        raise ValueError('ResNet-20 decoding is incomplete or nonfinite')
    real_error, imag_error = np.abs(real - ref), np.abs(imag)
    j_real = float((real_error/(1e-5 + 1e-4*np.abs(ref))).max())
    j_imag = float(imag_error.max()/1e-5)
    return dict(rel_L2=float(np.linalg.norm(real_error)/max(np.linalg.norm(ref), 1e-12)),
                logits_rel_L2=float(np.linalg.norm(real_error[:10])/max(np.linalg.norm(ref[:10]), 1e-12)),
                max_abs_real=float(real_error.max()), max_abs_imag=float(imag_error.max()),
                logits_max_abs_real=float(real_error[:10].max()), ciphertext_predicted_class=int(real[:10].argmax()),
                J_real=j_real, J_imag=j_imag, J=max(j_real, j_imag), original_tolerance_passed=max(j_real, j_imag) <= 1)


def _shared_initialization(runs):
    shared = {(row['shared_init_ms'], row['shared_setup_ms']) for row in runs}
    if len(shared) != 1:
        raise ValueError('Runner did not share initialization across the fixtures')
    return next(iter(shared))


def _stats(values):
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)), max=float(max(values)))


def summarize_val32(runs, process_wall_s, gpu_peak_mib):
    if set(runs) != set(VAL_TAGS):
        raise ValueError('val32 requires every fixture from val_00 through val_31')
    rows = [runs[tag] for tag in VAL_TAGS]
    init, setup = _shared_initialization(rows)
    cold, *steady = rows
    cipher_correct = sum(r['ciphertext_predicted_class'] == r['label'] for r in rows)
    return dict(
        samples=32, ciphertext_top1_correct=cipher_correct, ciphertext_top1_accuracy=cipher_correct/32,
        approx_plaintext_agreement=sum(r['ciphertext_predicted_class'] == r['approx_predicted_class'] for r in rows),
        exact_plaintext_agreement=sum(r['ciphertext_predicted_class'] == r['exact_predicted_class'] for r in rows),
        approx_plaintext_top1_correct=sum(r['approx_predicted_class'] == r['label'] for r in rows),
        exact_plaintext_top1_correct=sum(r['exact_predicted_class'] == r['label'] for r in rows),
        **{key: _stats([r[key] for r in rows]) for key in ('rel_L2', 'max_abs_real', 'max_abs_imag', 'J_real',
                                                         'J_imag', 'logits_rel_L2', 'logits_max_abs_real')},
        cold_online_ms=cold['online_execution_ms'], steady_online_ms=_stats([r['online_execution_ms'] for r in steady]),
        steady_boot_median_ms=median(r['boot_median_ms'] for r in steady),
        encode_submission_ms=cold['encode_submission_ms'], key_generation_ms=cold['key_generation_ms'],
        shared_init_ms=init, shared_setup_ms=setup, process_wall_s=process_wall_s,
        amortized_wall_per_image_s=process_wall_s/32, allocated_peak_bytes=max(r['allocated_peak_bytes'] for r in rows),
        gpu_peak_mib=gpu_peak_mib, original_tolerance_passed=sum(r['original_tolerance_passed'] for r in rows),
        formal_security='NOT_MET',
    )


def summarize_bert(runs):
    heldout = [runs[tag] for tag in BERT_TAGS[1:]]
    relative = median(r['rel_l2_real_all_tokens'] for r in heldout)
    padding = max(max(r['padding_max_real'], r['padding_max_imag']) for r in heldout)
    return dict(tier2=dict(real_relative_l2_median=relative, max_padding=padding,
                           passed=relative <= 1e-3 and padding <= 1e-6),
                online_execution_ms=_stats([r['online_execution_ms'] for r in runs.values()]),
                key_generation_ms=max(r['key_generation_ms'] for r in runs.values()),
                allocated_peak_bytes=max(r['allocated_peak_bytes'] for r in runs.values()),
                original_tolerance_passed=sum(r['original_tolerance_passed'] for r in runs.values()),
                formal_security='NOT_MET')


def performance_gate(arm, model):
    summary = model['summary']
    rows = model['runs'].values()
    bert = arm != RESNET_VAL32
    gate = dict(boots=all(r['native_boot_instructions'] == (58 if bert else 25) for r in rows),
                keys=all(r['rotation_keys'] == ROTATIONS[arm][1] for r in rows))
    if bert:
        gate.update(tier2=summary['tier2']['passed'],
                    online=summary['online_execution_ms']['median'] <= (3550 if arm == BERT_HYBRID2 else 3400))
        if arm == BERT_HYBRID2:
            gate['key_generation'] = summary['key_generation_ms'] <= 90000
        else:
            gate['memory'] = summary['allocated_peak_bytes'] <= 50 * 2**30
    else:
        gate.update(encoding=summary['encode_submission_ms'] <= 185000,
                    online=summary['steady_online_ms']['median'] <= 3450,
                    classification=summary['approx_plaintext_agreement'] >= 31 and summary['ciphertext_top1_correct'] >= 31,
                    real=summary['rel_L2']['median'] <= 7e-4 and summary['rel_L2']['max'] <= 1.2e-3,
                    imaginary=summary['max_abs_imag']['max'] <= 1.5e-5)
    return gate


def stage_verdict(models):
    if set(models) != set(ARMS):
        raise ValueError('All three audited Arms are required')
    for arm, tags in zip(ARMS, (BERT_TAGS, BERT_TAGS, VAL_TAGS), strict=True):
        if set(models[arm]['runs']) != set(tags):
            raise ValueError(f'{arm} lacks complete ciphertext evidence')
    return ('R20B_FULL_PASS' if all(all(performance_gate(arm, model).values()) for arm, model in models.items())
            else 'R20B_A800_COMPLETE_PARTIAL')


def _run_arm(root, runner, arm, case):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.kernels.layout import layout_from_record

    bert = arm != RESNET_VAL32
    tags = BERT_TAGS if bert else VAL_TAGS
    stage, directory = root/'stage'/arm, root/arm
    plan, plan_path, bundle, package, compilation = _compiled_model(root, arm, case)
    compilation['compile_and_audit_wall_s'] = compilation['compile_and_full_audit_s']
    full = read(plan_path.parent/'agent_boot_audit.json')['boots']
    physical = read(plan_path.parent/'runtime-plan-only-audit.json')['boots']
    if any(a.get(key, 1) != b.get(key, 1) for a, b in zip(full, physical, strict=True)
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
               '--s2c-profile', S2C_PROFILE if bert else Q50_BOOT,
               '--rotation-limit', str(ROTATIONS[arm][1]), '--fixtures', ','.join(map(str, fixtures))]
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
            boot_ms = [int(r['duration_ns'])/1e6 for r in csv.DictReader(stream)
                       if r['event'] == 'compute' and r['op'] == 'Boot']
        meta = case['samples'][tag]
        metrics = (bert_metrics(read(fixture), decoded, layout, meta['tokens']) if bert
                   else dict(_metrics_resnet(read(fixture), decoded), **meta))
        metrics.update(native_boot_instructions=report['native_boot_instructions'],
                       rotation_keys=len(report['rotation_key_basis']), online_execution_ms=report['online_execution_ms'],
                       boot_median_ms=median(boot_ms), encode_submission_ms=report['shared_init_timing']['encode_submission_ms'],
                       key_generation_ms=report['key_generation_ms'], shared_init_ms=report['shared_init_ms'],
                       shared_setup_ms=report['shared_setup_ms'], allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                       operators=operators, boot_trace_passed=True)
        runs[tag] = metrics
        write(dest/'metrics.json', metrics)
        print(arm, tag, f'{metrics["online_execution_ms"]/1000:.3f} s online', flush=True)
    _shared_initialization(runs.values())
    summary = summarize_bert(runs) if bert else summarize_val32(runs, wall, peak)
    return dict(compilation=compilation, runs=runs, summary=summary, process_wall_s=wall, gpu_peak_mib=peak)


def _comparison(models, history):
    def bert_row(arm, model):
        runs = tuple(model['runs'].values())
        summary = summarize_bert(model['runs'])
        return dict(arm=arm, keys=runs[0]['rotation_keys'], boots=runs[0]['native_boot_instructions'],
                    rotation_count=runs[0]['operators']['Rotate']['count'],
                    gpu_peak_mib=model['gpu_peak_mib'], **summary)

    historical = history['r20a'][BERT]
    resnet = history['r20a'][RESNET_DIRECT]['runs']['pass2']
    return dict(bert=[bert_row('naf_pow2', historical),
                      bert_row('hybrid(2)', models[BERT_HYBRID2]), bert_row('direct', models[BERT_DIRECT])],
                resnet20=dict(r20a_train0_pass2=resnet, val32=models[RESNET_VAL32]['summary'],
                              historical={round_: {name: case for name, case in arms.items() if name.startswith('resnet20')}
                                          for round_, arms in history.items()}))


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R20B_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, models={},
                  formal_security='NOT_MET', binary_rebuilds=0, native_boot_instructions=0, ciphertext_runs=0)
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked runner and hecate-opt must be executable')
        selection = read(root/'stage/selection.json')
        if selection['status'] != 'R20B_MAC_PASS':
            raise ValueError('R20B_MAC_PASS is required before A800 execution')
        result.update(status='R20B_BLOCKED_A800', original_tolerance='NOT_EVALUATED')
        for arm in ARMS:
            r19c._settle_gpu(root)
            model = result['models'][arm] = _run_arm(root, runner, arm, selection['models'][arm])
            model['performance'] = performance_gate(arm, model)
            result['ciphertext_runs'] += len(model['runs'])
            result['native_boot_instructions'] += sum(r['native_boot_instructions'] for r in model['runs'].values())
        if (result['ciphertext_runs'], result['native_boot_instructions']) != (40, 1264):
            raise ValueError('A800 ciphertext or native Boot evidence is incomplete')
        result.update(status=stage_verdict(result['models']),
                      original_tolerance=dict(trials=40, passed=sum(
                          m['summary']['original_tolerance_passed'] for m in result['models'].values())),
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
    for option in ('output', 'mac-summary', 'assets', 'r19c-selection', 'r19d-stage', 'r19f-stage', 'r20a-stage',
                   'cifar-work-root', 'root', 'build-root', 'runner'):
        parser.add_argument('--'+option, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('A800 requires --root and the existing runner location')
        return _a800(args)
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r20b'
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'stage':
        return _stage(args)
    if sys.platform != 'darwin':
        parser.error('Mac offline evaluation requires macOS')
    base = Path(os.environ.get('PT_RESULTS', args.output.parent))
    args.assets = args.assets or base/'r19a/mac-assets.json'
    args.r19c_selection = args.r19c_selection or base/'r19c/selection.json'
    args.r19d_stage = args.r19d_stage or base/'r19d/revised/stage'
    args.r19f_stage = args.r19f_stage or base/'r19f/coverage-revised/stage'
    args.r20a_stage = args.r20a_stage or base/'r20a/stage'
    return _mac(args)


if __name__ == '__main__':
    sys.exit(main())

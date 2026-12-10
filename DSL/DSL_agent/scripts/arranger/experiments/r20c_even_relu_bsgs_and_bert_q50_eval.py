"""Measure the frozen R20c S2C profiles on authorized held-out inputs."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import gc
import importlib
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import time

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import _asset_inputs, _compiled_model, _trace_instructions, read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import (
    BERT_TAGS, COMPONENTS, VAL_INDICES, VAL_TAGS, _load_val32, _metrics_resnet, _replay,
    _shared_initialization, _val32_shard, build_fixture, summarize_bert, summarize_val32,
)
from arranger.paths import RESULTS_DIR


BERT_Q50_HYBRID2 = 'bert-layer0-q50-alap-hybrid2'
BERT_Q50_DIRECT = 'bert-layer0-q50-alap-direct'
RESNET_EVEN30_VAL32 = 'resnet20-q50-even30-bsgs-val32'
ARMS = (BERT_Q50_HYBRID2, BERT_Q50_DIRECT, RESNET_EVEN30_VAL32)
ROTATIONS = {BERT_Q50_HYBRID2: (1210, 81), BERT_Q50_DIRECT: (986, 177), RESNET_EVEN30_VAL32: (1120, 76)}


def validate_heldout_selection(shard, indices, *, size):
    if size not in (32, 1000) or Path(shard).name != 'test-09000.records' or tuple(indices) != tuple(range(9000, 9000+size)):
        raise ValueError('Expected the authorized CIFAR held-out prefix from test-09000.records')


def even_relu_program(program, original):
    from arranger.kernels.poly import cheb_fit_even_relu

    ops, frozen = [], {}
    for op in program.ops:
        if op.kind == 'act':
            name, = op.outputs
            entry = original[name]
            if op.attrs['fn'] != 'relu' or entry['fn'] != 'relu' or tuple(entry['domain']) != op.attrs['domain']:
                raise ValueError(f'{name} is outside the frozen ReLU contract')
            bound = max(abs(v) for v in entry['domain'])
            domain = (-bound, bound)
            op = replace(op, attrs=dict(fn='relu', method='cheb', deg=30, domain=domain))
            frozen[name] = dict(op_id=op.id, lineno=op.lineno, fn='relu', method='cheb', deg=30,
                                domain=domain, coefficients=cheb_fit_even_relu(30, bound, alpha=0.1).tolist())
        ops.append(op)
    if len(frozen) != 19 or frozen.keys() != original.keys():
        raise ValueError('Expected exactly the 19 frozen ResNet-20 ReLU activations')
    return replace(program, ops=tuple(ops)), frozen


def _plain_resnet(program, weights, images, approximations=None):
    from arranger.kernels.conv import fold_bn

    env = {program.params[0].name: images}
    uses = Counter(name for op in program.ops for name in op.inputs)
    uses.update(program.outputs)
    chebval = np.polynomial.chebyshev.chebval
    for op in program.ops:
        output, = op.outputs
        x = env[op.inputs[0]]
        a = op.attrs
        if op.kind == 'conv2d':
            ph, pw = a['pad']
            sh, sw = a['stride']
            weight = weights[a['w'].name]
            if a['dilation'] != (1, 1) or a['groups'] != 1:
                raise ValueError('Unexpected frozen ResNet convolution geometry')
            padded = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
            windows = np.lib.stride_tricks.sliding_window_view(padded, weight.shape[-2:], axis=(2, 3))
            x = np.einsum('ncxyij,ocij->noxy', windows[:, :, ::sh, ::sw], weight, optimize=True)
            del windows, padded
            bias = None if a['b'] is None else weights[a['b'].name]
            if a['bn'] is not None:
                bn = a['bn']
                scale, shift = fold_bn(weights[bn+'.weight'], weights[bn+'.bias'], weights[bn+'.running_mean'],
                                       weights[bn+'.running_var'], a['bn_eps'], bias)
                x = x * scale[None, :, None, None] + shift[None, :, None, None]
            elif bias is not None:
                x += bias[None, :, None, None]
        elif op.kind == 'act':
            if approximations is None:
                x = np.maximum(x, 0.0)
            else:
                row = approximations[output]
                lo, hi = row['domain']
                value = x * (2 / (hi - lo)) - (hi + lo) / (hi - lo)
                if row['method'] == 'cheb':
                    x = chebval(value, row['coefficients'])
                elif row['method'] == 'minimax_comp':
                    for coefficients in row['coefficients']:
                        value = chebval(value, coefficients)
                    x = x * (value + .5)
                else:
                    raise ValueError('Unexpected frozen ResNet activation')
                del value
        elif op.kind == 'add':
            x = x + env[op.inputs[1]]
        elif op.kind == 'slice':
            slices = [slice(None)] * x.ndim
            slices[a['axis']] = slice(a['start'], a['end'], a['step'])
            x = x[tuple(slices)]
        elif op.kind == 'pad':
            w0, w1, h0, h1, c0, c1 = a['pads']
            x = np.pad(x, ((0, 0), (c0, c1), (h0, h1), (w0, w1)))
        elif op.kind == 'mean':
            x = x.mean(axis=a['axis'], keepdims=a['keepdim'])
        elif op.kind == 'linear':
            x = x @ weights[a['w'].name].T
            if a['b'] is not None:
                x += weights[a['b'].name]
        elif op.kind not in ('pack', 'relayout'):
            raise ValueError(f'Unexpected frozen ResNet operation {op.kind}')
        env[output] = x
        for name in op.inputs:
            uses[name] -= 1
            if uses[name] == 0:
                del env[name]
    output, = program.outputs
    logits = env[output]
    if logits.shape != (len(images), 10) or not np.isfinite(logits).all():
        raise ValueError('The plain ResNet-20 output is invalid')
    return logits


def _val1000(shard, program, weights, original, even):
    from arranger.data.cifar import normalize
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory

    size, batch = 1000, 100
    source = shard.resolve()
    for path in (shard, source):
        validate_heldout_selection(path, range(9000, 10000), size=size)
    correct = Counter()
    agreements = Counter()
    errors = {'even30': [], 'original': []}
    with source.open('rb', buffering=0) as stream:
        for _ in range(size // batch):
            rows = np.frombuffer(stream.read(batch * 3073), dtype=np.uint8).reshape(batch, 3073)
            images = normalize(rows[:, 1:].reshape(batch, 3, 32, 32))
            labels = rows[:, 0]
            exact = _plain_resnet(program, weights, images)
            prediction = exact.argmax(axis=1)
            correct['exact'] += int(np.count_nonzero(prediction == labels))
            denominator = np.maximum(np.linalg.norm(exact, axis=1), 1e-12)
            for name, table in (('original', original), ('even30', even)):
                approximation = _plain_resnet(program, weights, images, table)
                predicted = approximation.argmax(axis=1)
                correct[name] += int(np.count_nonzero(predicted == labels))
                agreements[name] += int(np.count_nonzero(predicted == prediction))
                errors[name].extend((np.linalg.norm(approximation - exact, axis=1) / denominator).tolist())
                del approximation
            del rows, images, labels, exact, prediction, denominator
            gc.collect()
            if _cpu_memory() >= 1.5 * 2**30:
                raise ValueError('The val1000 worker exceeded the 1.5 GiB RSS requirement')
    return dict(images=size, shard=str(shard), peak_rss_bytes=_cpu_memory(),
                **{f'{key}_top1_correct': count for key, count in correct.items()},
                **{f'{key}_exact_agreement': count for key, count in agreements.items()},
                **{f'{key}_vs_exact_rel_l2_median': median(values) for key, values in errors.items()})


def _emit(package, weights, directory, arm):
    rotation = 'hybrid' if arm == BERT_Q50_HYBRID2 else 'direct'
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
               '--output-dir', str(directory), '--s2c-lazy-rescale', '--s2c-alap-levels',
               '--rotation-policy', rotation]
    if rotation == 'hybrid':
        command.extend(('--rotation-min-uses', '2'))
    with directory.with_suffix('.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return directory/'trace_model.mlir.gz'


def _trace_case(trace, package, workspace):
    tape = _trace_instructions(trace)
    rows = read(trace.parent/'agent_boot_trace.json')
    sites = {row['agent_node'] for row in rows}
    if len(rows) != len(sites):
        raise ValueError('Multiple Boot records share one Agent node')
    return tape, sites, dict(path=str(trace.parent), package=str(package.relative_to(workspace)), boots=len(rows),
                             ops=dict(Counter(row[1] for row in tape[0])),
                             rotation_summary=read(trace.parent/'trace_rotation_summary.json'),
                             alap=read(trace.parent/'s2c_alap_summary.json'),
                             xavg_sites=sum(row.get('atten_xavg', 1) > 1 for row in rows),
                             sumM=sum(row.get('atten_factor', 1) for row in rows))


def _bert_samples(args, repacked, weights, approximations, calibration, records, frozen):
    from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
    from arranger.export.gpu_preflight import frozen_plain_forward

    older = args.r19d_stage
    previous = args.r20b_stage
    old_case = read(older/'selection.json')['models']['bert-layer0']
    prev_name = 'bert-layer0-q43-alap-direct'
    prev_case = read(previous/'selection.json')['models'][prev_name]
    samples = {}
    if set(frozen) != set(BERT_TAGS):
        raise ValueError('Expected the four frozen BERT sample identities')
    for tag in BERT_TAGS:
        value, meta = frozen[tag]
        identifier = {key: meta[key] for key in ('index', 'sample_id', 'tokens')}
        packed = _sample_inputs(repacked, value)
        row = read(previous/prev_name/'samples'/f'{tag}.json')
        original = read(older/'bert-layer0/samples'/f'{tag}.json')
        if (any(case['samples'][tag][key] != v for key, v in identifier.items() for case in (old_case, prev_case))
                or row['inputs'] != original['inputs']
                or not np.array_equal(packed, [entry['values'] for entry in row['inputs']])):
            raise ValueError(f'{tag} does not match the two frozen BERT inputs')
        reference = np.asarray([entry['values'] for entry in row['expected_outputs']])
        samples[tag] = packed, reference, identifier
    verified = {}
    for i, meta in enumerate(records):
        value = {key: array[i:i+1] for key, array in calibration.items()}
        _, outputs, _ = frozen_plain_forward(repacked, weights, approximations, value)
        packed = _sample_inputs(repacked, value)
        verified[str(meta['index'])] = packed, np.stack([array[0] for array in outputs]), meta
    if len(verified) != 24:
        raise ValueError('Expected 24 distinct authorized BERT calibration samples')
    return samples, verified, previous/prev_name/'samples'


def _resnet_samples(shard, package, weights_path, program, weights, calibration, records, tape, sites, samples_dir):
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.plan import _Package

    validate_heldout_selection(shard, VAL_INDICES, size=32)
    images, labels = _load_val32(shard, VAL_INDICES)
    report = {}
    with _Package(package) as loaded:
        backend_class = importlib.import_module(program.name+'.numpy_backend').NumpyBackend
        package_weights = loaded.weights_module.load(weights_path)
        if not records or len(calibration['img']) != len(records):
            raise ValueError('Expected the frozen repack calibration inputs')
        measured = {}
        for i, record in enumerate(records):
            packed, = loaded.runtime.pack_arrays([calibration['img'][i:i+1]])
            measured[str(record['index'])] = dict(record, **_replay(tape, [packed[0]], sites))
        for i, tag in enumerate(VAL_TAGS):
            image = images[i:i+1]
            packed = loaded.runtime.pack_arrays([image])
            backend = backend_class(32768, batch=1)
            backend.bind(packed)
            loaded.runtime.invoke(backend, package_weights)
            output, = backend._outputs
            ref = output.value[0]
            checks = _replay(tape, [packed[0][0]], sites, ref[None])
            logits = np.sort(ref[:10])
            report[tag] = dict(checks, cifar_test_index=VAL_INDICES[i], label=int(labels[i]),
                               approx_predicted_class=int(ref[:10].argmax()),
                               approx_logit_margin=float(logits[-1] - logits[-2]),
                               exact_predicted_class=int(_plain_resnet(program, weights, image)[0].argmax()))
            write(samples_dir/f'{tag}.json', build_fixture(packed[0][0], ref))
            del backend, output, ref, packed
            gc.collect()
            if _cpu_memory() > 4 * 2**30:
                raise ValueError('Sequential val32 exceeded the Mac 4 GiB RSS limit')
    return report, measured


def mac_gate(arm, case):
    bert = arm != RESNET_EVEN30_VAL32
    rotate, keys = ROTATIONS[arm]
    r = case['rotation_summary']
    s = case['alap']
    samples, calibration = case['samples'], case['calibration']
    cap = .162 if bert else .25
    gate = dict(
        boots=case['boots'] == (22 if bert else 19),
        rescales=case['ops']['rescalec'] == (384 if bert else 471),
        rotations=case['ops']['rotatec'] == rotate and r['distinct_offsets'] == keys,
        levels=s['avg_rotate_level_after'] <= (13.5 if bert else 12.0),
        samples=set(samples) == set(BERT_TAGS if bert else VAL_TAGS) and all(
            row['max_math_error'] <= 1e-12 and row['sites_over_0p90'] == 0 and row['max_boot_peak'] <= cap
            for row in samples.values()),
        calibration=bool(calibration) and all(
            row['max_boot_peak'] <= .162 and row['sites_over_0p90'] == 0 for row in calibration.values()),
    )
    if bert:
        gate['calibration'] &= len(calibration) == 24 and all(
            row['max_math_error'] <= 1e-12 for row in calibration.values())
        if arm == BERT_Q50_HYBRID2:
            gate['min_uses_and_drop'] = (r['rotation_min_uses'] == 2 and
                                        s['avg_rotate_level_before'] - s['avg_rotate_level_after'] >= 8.0)
    else:
        quality = case['val1000']
        gate.update(val1000=quality['even30_top1_correct'] >= 920
                    and quality['even30_exact_agreement'] >= 980
                    and quality['even30_vs_exact_rel_l2_median'] <= .12,
                    graph=case['ops']['mulcc'] == 152 and s['emitted_encodes'] <= 2100
                    and case['xavg_sites'] == 19 and case['sumM'] <= 160,
                    split=tuple(samples[tag]['cifar_test_index'] for tag in VAL_TAGS) == VAL_INDICES,
                    top1=all(row['approx_predicted_class'] == row['label'] for row in samples.values()))
    return gate


def _mac_worker(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.export.gpu import repack_program

    root = args.output/args.component
    root.mkdir()
    started = time.monotonic()
    report = dict(status='blocked', arms={})
    bert = args.component == 'bert-layer0'
    try:
        original, weights, approximations, calibration, records, frozen = _asset_inputs(args.component, read(args.assets))
        if bert:
            program, table = original, approximations
        else:
            program, table = even_relu_program(original, approximations)
            shard = _val32_shard(args.cifar_work_root)
            report['val1000'] = _val1000(shard, original, weights, approximations, table)
            write(root/'val1000.json', report['val1000'])
            print('ResNet-20 val1000', report['val1000'], flush=True)
        package = repack_program(print_program(program), weights, table, root/'export',
                                 scale_mode='s2c_q50p25', token_layout='multi_token' if bert else 'token',
                                 conv_schedule='standard' if bert else 'factorized', calibration_inputs=calibration,
                                 boot_range_cap=.12, atten_noise_weight=.05, boot_atten_mode='pow2' if bert else 'xavg_int',
                                 latency_model='profile' if bert else 'a800_linear')
        weights_path = package.parent/'weights'/f'{program.name}.npz'
        if bert:
            refs, cal, samples_dir = _bert_samples(
                args, parse((package/'program.ptdsl').read_text()), weights, table, calibration, records, frozen)
        gc.collect()
        for arm in (ARMS[:2] if bert else (RESNET_EVEN30_VAL32,)):
            trace = _emit(package, weights_path, root/arm, arm)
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
                case['val1000'] = report['val1000']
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
    status = 'R20C_MAC_PASS' if passed else 'R20C_BLOCKED_MAC_GATE'
    write(args.output/'mac-summary.json', dict(status=status, components=components, arms=arms))
    print(status, flush=True)
    return 0 if passed else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R20C_MAC_PASS':
        raise ValueError('R20C_MAC_PASS is required before staging')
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
        if arm == RESNET_EVEN30_VAL32:
            shutil.copy2(source.parent/'val32_manifest.json', dest/'val32_manifest.json')
            shutil.copy2(source.parent/'val1000.json', dest/'val1000.json')
        cases[arm] = {key: case[key] for key in ('boots', 'package', 'rotation_summary', 'samples')}
    base = Path(os.environ.get('PT_RESULTS', args.output.parent))
    history = {name: read(base/name/'a800-summary.json')
               for name in ('r19a', 'r19c', 'r19d', 'r19e', 'r19f', 'r20a', 'r20b')}
    write(root/'selection.json', dict(status=report['status'], models=cases, comparison=history))


def performance_gate(arm, model):
    summary = model['summary']
    rows = model['runs'].values()
    bert = arm != RESNET_EVEN30_VAL32
    gate = dict(boots=all(row['native_boot_instructions'] == (22 if bert else 19) for row in rows),
                keys=all(row['rotation_keys'] == ROTATIONS[arm][1] for row in rows))
    if bert:
        hybrid = arm == BERT_Q50_HYBRID2
        gate.update(tier2=summary['tier2']['passed'],
                    online=summary['online_execution_ms']['median'] <= (2950 if hybrid else 2750))
        if hybrid:
            gate['key_generation'] = summary['key_generation_ms'] <= 95000
        else:
            gate['memory'] = summary['allocated_peak_bytes'] <= 60 * 2**30
    else:
        gate.update(encoding=summary['encode_submission_ms'] <= 105000,
                    online=summary['steady_online_ms']['median'] <= 2800,
                    classification=summary['approx_plaintext_agreement'] >= 31 and summary['ciphertext_top1_correct'] >= 31,
                    real=summary['rel_L2']['median'] <= 6e-4 and summary['rel_L2']['max'] <= 1.2e-3,
                    imaginary=summary['max_abs_imag']['max'] <= 1e-5)
    return gate


def stage_verdict(models):
    if set(models) != set(ARMS):
        raise ValueError('All three audited R20c Arms are required')
    for arm, tags in zip(ARMS, (BERT_TAGS, BERT_TAGS, VAL_TAGS), strict=True):
        if set(models[arm]['runs']) != set(tags):
            raise ValueError(f'{arm} lacks complete ciphertext evidence')
    return ('R20C_FULL_PASS' if all(all(performance_gate(arm, model).values()) for arm, model in models.items())
            else 'R20C_A800_COMPLETE_PARTIAL')


def _run_arm(root, runner, arm, case):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.kernels.layout import layout_from_record

    bert = arm != RESNET_EVEN30_VAL32
    tags = BERT_TAGS if bert else VAL_TAGS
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
        meta = case['samples'][tag]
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
    if bert:
        summary = summarize_bert(runs)
        summary['max_abs_imag'] = max(row['max_abs_imag'] for row in runs.values())
    else:
        summary = summarize_val32(runs, wall, peak)
    return dict(compilation=compilation, runs=runs, summary=summary, process_wall_s=wall, gpu_peak_mib=peak)


def _comparison(models, history):
    bert, resnet = [], []
    previous = history['r20b']['models']
    for arm, old_arm in zip(ARMS[:2], ('bert-layer0-q43-alap-hybrid2', 'bert-layer0-q43-alap-direct'), strict=True):
        for name, profile, model in ((old_arm, 'q43', previous[old_arm]), (arm, 'q50p25', models[arm])):
            runs = list(model['runs'].values())
            summary = model['summary']
            bert.append(dict(arm=name, profile=profile, keys=runs[0]['rotation_keys'],
                             boots=runs[0]['native_boot_instructions'], tier2=summary['tier2'],
                             online_ms=summary['online_execution_ms'], key_generation_ms=summary['key_generation_ms'],
                             allocated_peak_bytes=summary['allocated_peak_bytes'],
                             max_abs_imag=max(row['max_abs_imag'] for row in runs)))
    for round_, prior in (*history.items(), ('r20c', {'models': models})):
        for arm, case in prior['models'].items():
            if not arm.startswith('resnet20'):
                continue
            row = dict(round=round_, arm=arm)
            if 'summary' in case:
                summary = case['summary']
                row.update(timing='val32_steady_median', online_ms=summary['steady_online_ms']['median'],
                           rel_L2=summary['rel_L2'], max_abs_real=summary['max_abs_real']['max'],
                           max_abs_imag=summary['max_abs_imag']['max'],
                           boots=case['compilation']['boots'])
            elif 'runs' in case or 'pass2' in case:
                runs = case.get('runs', {})
                if 'pass2' in case:
                    timing, result = 'pass2', case['pass2']
                elif isinstance(runs, list) and runs:
                    timing, result = 'single_pass', runs[-1]
                    row['sample'] = result.get('tag')
                elif runs:
                    timing, result = next(reversed(runs.items()))
                else:
                    continue
                runtime = result.get('runtime', result.get('timings', {}))
                row.update(timing=timing, online_ms=result.get('online_execution_ms', runtime.get('online_execution_ms')),
                           boots=result.get('native_boot_instructions', result.get('boots')),
                           max_abs_real=result.get('max_abs_real'),
                           max_abs_imag=result.get('max_abs_imag'))
            else:
                row.update(stage=case.get('stage'), reason=case.get('reason'))
            resnet.append(row)
    return dict(bert=bert, resnet20=resnet)


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R20C_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, models={},
                  formal_security='NOT_MET', binary_rebuilds=0, native_boot_instructions=0, ciphertext_runs=0,
                  original_tolerance='NOT_EVALUATED')
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked hecate-opt and runner must be executable')
        selection = read(root/'stage/selection.json')
        if selection['status'] != 'R20C_MAC_PASS':
            raise ValueError('R20C_MAC_PASS is required before A800 execution')
        result['status'] = 'R20C_BLOCKED_A800'
        for arm in ARMS:
            r19c._settle_gpu(root)
            model = result['models'][arm] = _run_arm(root, runner, arm, selection['models'][arm])
            model['performance'] = performance_gate(arm, model)
            result['ciphertext_runs'] += len(model['runs'])
            result['native_boot_instructions'] += sum(row['native_boot_instructions'] for row in model['runs'].values())
        if (result['ciphertext_runs'], result['native_boot_instructions']) != (40, 784):
            raise ValueError('R20c ciphertext or native Boot evidence is incomplete')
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
    for option in ('output', 'mac-summary', 'assets', 'r19d-stage', 'r20b-stage', 'cifar-work-root',
                   'root', 'build-root', 'runner'):
        parser.add_argument('--'+option, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('A800 requires --root and the existing runner location')
        return _a800(args)
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r20c'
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

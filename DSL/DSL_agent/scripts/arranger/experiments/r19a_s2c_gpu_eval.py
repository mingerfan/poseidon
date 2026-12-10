"""Prepare and evaluate frozen ResNet-20 and BERT Layer 0 on eager S2C."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
import time

CAP = 0.48
SLOTS = 32768
MO = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)"\(([^)]*)\)')
VALUE = re.compile(r'%[a-z]+\d+')
COMPONENTS = ('resnet20', 'bert-layer0')
S2C_PROFILE = 's2c-first-degree22-da3-q43-dnum4-real-only'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, record):
    with Path(path).open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _trace_instructions(path):
    import numpy as np

    operations, constants, results = [], {}, []
    uses = Counter()
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#p'):
                name, payload = line.split(' = dense<', 1)
                raw = payload.split('>', 1)[0]
                constants[name] = (np.frombuffer(bytes.fromhex(raw[3:-1]), dtype='<f8')
                                   if raw.startswith('"0x') else float(raw))
                continue
            match = MO.match(line)
            if match:
                out, op, args = match.groups()
                args = tuple(VALUE.findall(args))
                uses.update(args)
                prop = None
                if op == 'encode':
                    prop = re.search(r'payload = (#p\d+)', line)[1]
                elif op == 'rotatec':
                    prop = int(re.search(r'offset = array<i64: (\d+)>', line)[1])
                elif op == 'bootstrapc':
                    prop = int(re.search(r'poseidon_agent_boot_(\d+)', line)[1])
                operations.append((out, op, args, prop))
            elif line.startswith('    return '):
                results = VALUE.findall(line.split(' : ', 1)[0])
    uses.update(results)
    if not results:
        raise ValueError('S2C trace has no outputs')
    return operations, constants, results, uses


def _replay_trace(trace, inputs):
    """Interpret the emitted SSA independently, keeping only live slot arrays."""
    import numpy as np

    operations, constants, results, uses = trace
    uses = uses.copy()
    values = {f'%arg{i}': row for i, row in enumerate(inputs)}
    peaks = {}
    for out, op, args, prop in operations:
        if op == 'encode':
            value = constants[prop]
        elif op in ('addcp', 'addcc'):
            value = values[args[0]] + values[args[1]]
        elif op in ('mulcp', 'mulcc'):
            value = values[args[0]] * values[args[1]]
        elif op == 'rotatec':
            value = np.roll(values[args[0]], -prop)
        elif op == 'negatec':
            value = -values[args[0]]
        elif op in ('modswitchc', 'rescalec', 'relinearize', 'bootstrapc'):
            value = values[args[0]]
            if op == 'bootstrapc':
                if prop in peaks:
                    raise ValueError(f'Duplicate Agent Boot {prop}')
                peaks[prop] = float(np.max(np.abs(value)))
        else:
            raise ValueError(f'Unexpected emitted operation {op}')
        if uses[out]:
            values[out] = value
        for key in args:
            uses[key] -= 1
            if not uses[key]:
                del values[key]
    return np.stack([values[key] for key in results]), peaks


def _assert_math(actual, reference):
    import numpy as np

    left, right = np.asarray(actual), np.asarray(reference)
    if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Frozen replay has a changed shape or nonfinite values')
    error = float(np.max(np.abs(left - right)))
    if error > 1e-12:
        raise ValueError(f'Frozen mathematical replay differs by {error:.9g}')
    return error


def _asset_inputs(component, assets):
    import numpy as np

    from arranger.dsl.parser import parse
    from arranger.dsl.typecheck import referenced_weights
    from arranger.experiments.r14m2b_gpu_pilot import bert_layer0, frozen_table
    from arranger.experiments.r16a_a800_bert_pilot import TAGS, _partition
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _float_arrays, select_stratified_calibration
    from arranger.export.gpu_preflight import frozen_plain_forward

    if component == 'resnet20':
        root = Path(assets['resnet_fixture'])
        if read(root/'recovery-report.json')['sample'] != 'train:0':
            raise ValueError('Expected the frozen train:0 sample')
        program = parse((Path(assets['resnet_frozen'])/'program.ptdsl').read_text())
        table = read(Path(assets['resnet_frozen'])/'config/approximations.json')
        weights = _float_arrays(assets['resnet_weights'])
        image = _float_arrays(root/'input.npz')['img']
        if image.ndim == 3:
            image = image[np.newaxis, ...]
        inputs = {'img': image}
        return program, weights, table, inputs, [{'index': 0}], {'train:0': (inputs, {'index': 0})}

    settings = read(assets['bert_assets'])
    cal_dir = Path(settings['calibration_dir'])
    partition = _partition(cal_dir)
    with np.load(cal_dir/'calibration.npz', allow_pickle=False) as data:
        masks = data['attention_mask']
        indices = select_stratified_calibration(partition['calibration'], masks)
        inputs = dict(inputs_embeds=data['inputs_embeds'][indices], attention_mask=masks[indices])
    program, prelude = bert_layer0(parse(read(settings['finalist'])['source']))
    with np.load(settings['full_weights'], allow_pickle=False) as data:
        prelude_weights = {name: data[name] for name in referenced_weights(prelude)}
    embedding, _, _ = frozen_plain_forward(prelude, prelude_weights, frozen_table(prelude), inputs)
    calibration = dict(emb=embedding[0], attention_mask=inputs['attention_mask'])
    records = [dict(index=int(i), tokens=int(mask.sum()))
               for i, mask in zip(indices, calibration['attention_mask'], strict=True)]
    frozen = Path(settings['r16a_stage'])
    meta = read(frozen/'mac-fixtures-summary.json')['samples']
    samples = {}
    for tag in TAGS:
        row = dict(meta[tag])
        index = row['index']
        if (row['sample_id'] != partition['sample_ids'][index]
                or (tag == 'cal_0' and index not in indices)
                or (tag != 'cal_0' and not 1000 <= index < 2000)):
            raise ValueError(f'{tag} is outside its authorized frozen partition')
        samples[tag] = (_float_arrays(frozen/'samples'/tag/'inputs.npz'), row)
    table = read(frozen/'package/config/approximations.json')
    return program, _float_arrays(settings['layer_weights']), table, calibration, records, samples


def _fixture(original, repacked, weights, table, inputs, trace, sites, metadata, *, is_bert, emit_fixture=True):
    import numpy as np
    from arranger.export.gpu_preflight import frozen_plain_forward
    from arranger.lower import pack_inputs

    old, _, _ = frozen_plain_forward(original, weights, table, inputs)
    new, packed_outputs, _ = frozen_plain_forward(repacked, weights, table, inputs)
    difference = max(_assert_math(v, x) for v, x in zip(new, old, strict=True))
    packed_inputs = [value[0] for value in pack_inputs(repacked, [inputs[p.name] for p in repacked.params])]
    replay, peaks = _replay_trace(trace, packed_inputs)
    if peaks.keys() != sites:
        raise ValueError('Emitted ideal replay changed the Agent Boot identities')
    outputs = np.stack([row[0] for row in packed_outputs])
    maximum = _assert_math(replay, outputs)
    if is_bert and (outputs.shape != (40, SLOTS) or np.any(outputs[:, 128:] != 0)):
        raise ValueError('BERT Layer 0 output layout differs from the frozen 40 token interface')
    reference = None
    if emit_fixture:
        reference = dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                         inputs=[dict(name=f'input_{i}', values=row.tolist()) for i, row in enumerate(packed_inputs)],
                         expected_outputs=[dict(name=f'output_{i}', values=row.tolist()) for i, row in enumerate(outputs)])
    metrics = dict(metadata, repack_max_abs=difference, emitted_max_abs=maximum,
                   max_boot_peak=max(peaks.values(), default=0.0),
                   sites_over_0p90=sum(peak > 0.90 for peak in peaks.values()))
    if not is_bert:
        logits = np.asarray(old[0]).reshape(-1)
        metrics['reference_class'] = int(logits.argmax())
        if metrics['reference_class'] != 6:
            raise ValueError('Frozen ResNet train:0 reference class differs from 6')
    return reference, metrics


def prepare_component(output, assets, component):
    from arranger.dsl.ir import canonical
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.export.gpu import repack, repack_program

    started = time.monotonic()
    output.mkdir(parents=True)
    original, weights, table, inputs, metadata, samples = _asset_inputs(component, assets)
    is_bert = component == 'bert-layer0'
    options = dict(output_root=output/'export', scale_mode='s2c_v4',
                   calibration_inputs=inputs, boot_range_cap=CAP)
    if is_bert:
        package = repack_program(print_program(original), weights, table, **options)
    else:
        package = repack(assets['resnet_frozen'], assets['resnet_weights'], **options)
    repacked = parse((package/'program.ptdsl').read_text())
    before, after = canonical(original), canonical(repacked)
    for item in (before, after):
        for key in ('slots', 'l_max', 'boot_out_level'):
            item['header'].pop(key)
    if before != after:
        raise ValueError('Repacking changed the frozen arithmetic')

    plan = read(package/'config/refresh_plan.json')
    trace_dir = output/'trace'
    package_weights = package.parent/'weights'/f'{repacked.name}.npz'
    subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(package_weights),
                    '--output-dir', str(trace_dir), '--rotation-policy', 'naf_pow2'], check=True)
    rows = read(trace_dir/'agent_boot_trace.json')
    rotation = read(trace_dir/'trace_rotation_summary.json')
    sites = {row['agent_node'] for row in rows}
    if len(sites) != plan['boots'] or len(rows) != len(sites) or rotation['distinct_offsets'] > 29:
        raise ValueError('S2C Boot census or rotation basis differs from the plan')
    mlir = trace_dir/'trace_model.mlir.gz'
    trace = _trace_instructions(mlir)
    results = {}
    sample_dir = output/'samples'
    sample_dir.mkdir()
    # Repack and replay the complete calibration split one row at a time to bound slot storage.
    calibration = []
    for position, record in enumerate(metadata):
        selected = {key: value[position:position + 1] for key, value in inputs.items()}
        _, metric = _fixture(original, repacked, weights, table, selected, trace, sites, record,
                             is_bert=is_bert, emit_fixture=False)
        calibration.append(metric)
        if metric['max_boot_peak'] > CAP:
            write(output/'calibration-failure.json', metric)
            raise ValueError(f'Calibrated S2C peak exceeds {CAP} at sample {record["index"]}')
        print(f'{component} calibration {position+1}/{len(metadata)}', flush=True)
    for tag, (selected, record) in samples.items():
        fixture, metric = _fixture(original, repacked, weights, table, selected, trace, sites, record, is_bert=is_bert)
        write(sample_dir/f'{tag}.json', fixture)
        results[tag] = metric
        if tag.startswith('heldout_') and metric['sites_over_0p90']:
            write(output/'heldout-failure.json', metric)
            raise ValueError(f'{tag}: S2C input exceeds the held-out 0.90 limit')
    peak_rss = _cpu_memory()
    if peak_rss > 4 * 2**30:
        raise ValueError('Mac S2C process exceeded 4 GiB RSS')
    summary = dict(status='PASS', component=component, package=str(package.relative_to(output)),
                   boots=plan['boots'], cuts=len(plan['cuts']), rotation=rotation,
                   mlir_gzip_bytes=mlir.stat().st_size, samples=results, calibration=calibration,
                   peak_rss_bytes=peak_rss, wall_s=time.monotonic()-started)
    write(output/'mac-summary.json', summary)
    return summary


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    args.output.mkdir(parents=True, exist_ok=True)
    assets = args.assets or args.output/'mac-assets.json'
    if args.component:
        try:
            result = prepare_component(args.output/args.component, read(assets), args.component)
            result['status'] = 'complete'
        except Exception as error:
            write(args.output/f'{args.component}.json', dict(status='blocked', error=str(error)))
            raise
        write(args.output/f'{args.component}.json', result)
        return
    results = {}
    for component in COMPONENTS:
        command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output),
                   '--assets', str(assets)]
        results[component] = run_component(args.output, command, component)
        if results[component]['status'] != 'complete':
            write(args.output/'mac-summary.json', dict(status='R19A_MAC_BLOCKED', models=results))
            raise ValueError(results[component]['error'])
    write(args.output/'mac-summary.json', dict(status='R19A_MAC_PASS', models=results))


def _compiled_model(root, component, model):
    import shutil

    from arranger.export.poseidon_gpu_boot import audit_compile, audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    stage = root/'stage'/component
    package = stage/model['package']
    trace = stage/'trace/trace_model.mlir.gz'
    output = root/component
    output.mkdir()
    compiled = output/'compiled'
    compiler = shutil.which('hecate-opt')
    if not compiler:
        raise RuntimeError('Locked hecate-opt is absent')
    started = time.monotonic()
    argv = package_argv(package, Path(compiler), trace, compiled, compile_profile='release',
                        elide_large_attrs=True, omit_debuginfo=False)
    sys.path.insert(0, str(package))
    try:
        with (output/'compiler.log').open('x') as log:
            code, _, _ = run_compilation(package, trace, compiled, argv, audit='off', log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{component} eager compilation exited {code}')
    audit_compile(trace, compiled/'lowered.mlir', package)
    elapsed = time.monotonic() - started
    independent = audit_compile_runtime_plan_only(trace, compiled, package,
                                                 audit_path=compiled/'runtime-plan-only-audit.json')
    full = read(compiled/'agent_boot_audit.json')['boots']
    fields = ('ordinal', 'input_id', 'output_id', 'input_level', 'input_scale_log2')
    if len(full) != model['boots'] or len(full) != independent['boot_count']:
        raise ValueError('Compiled S2C Boot count differs from the Agent')
    for actual, check in zip(full, independent['boots'], strict=True):
        if any(actual[field] != check[field] for field in fields) or actual.get('atten_k', 0) != check['atten_k']:
            raise ValueError('Full and independent compiled S2C audits differ')
    plan_path, = compiled.glob('*.runtime-plan.json')
    bundle, = compiled.glob('*.bundle')
    plan = read(plan_path)
    if (plan['format_version'] not in (2, 3) or 'waterline' in plan
            or not any(op['kind'] == 'release' for op in plan['execution'])):
        raise ValueError('Compiled plan lacks the eager memory reuse contract')
    return (plan, plan_path, bundle, package,
            dict(compile_and_full_audit_s=elapsed, boots=len(full), plan_format_version=plan['format_version']))


def _eval_slots(fixture, decoded, *, is_bert, tokens=None):
    import numpy as np

    names = [row['name'] for row in fixture['expected_outputs']]
    if [row['name'] for row in decoded['outputs']] != names or decoded['slots_per_output'] != SLOTS:
        raise ValueError('Decoded sample has a changed output interface')
    ref = np.asarray([row['values'] for row in fixture['expected_outputs']])
    real = np.asarray([row['real'] for row in decoded['outputs']])
    imag = np.abs(np.asarray([row['imaginary'] for row in decoded['outputs']]))
    if any(x.shape != (len(names), SLOTS) or not np.isfinite(x).all() for x in (ref, real, imag)):
        raise ValueError('S2C sample decoding is incomplete or nonfinite')
    re = np.abs(real - ref)
    re_ratio = re/(1e-5 + 1e-4*np.abs(ref))
    im_ratio = imag/1e-5
    j_re, j_im = float(re_ratio.max()), float(im_ratio.max())
    worst = np.maximum(re_ratio, im_ratio)
    row, slot = divmod(int(worst.argmax()), SLOTS)
    metrics = dict(max_abs_real=float(re.max()), max_abs_imag=float(imag.max()),
                   J_real=j_re, J_imag=j_im, J=max(j_re, j_im),
                   imag_to_real_J_ratio=j_im/max(j_re, 1e-12),
                   worst_output=row, worst_slot=slot,
                   dominant_component='real' if j_re >= j_im else 'imag',
                   bad_slots=int(np.count_nonzero(worst > 1)), slots=ref.size,
                   original_tolerance_passed=max(j_re, j_im) <= 1)
    if is_bert:
        if ref.shape != (40, SLOTS) or not 1 <= tokens <= 40 or np.any(ref[:, 128:] != 0):
            raise ValueError('Unexpected BERT output or padding interface')
        metrics.update(rel_l2_real_all_tokens=float(np.linalg.norm(re[:, :128]) /
                                                  max(np.linalg.norm(ref[:, :128]), 1e-12)),
                       rel_l2_real_active_tokens=float(np.linalg.norm(re[:tokens, :128]) /
                                                     max(np.linalg.norm(ref[:tokens, :128]), 1e-12)),
                       padding_max_real=float(re[:, 128:].max()), padding_max_imag=float(imag[:, 128:].max()))
    else:
        if ref.shape != (1, SLOTS) or ref[0, :10].argmax() != 6:
            raise ValueError('Unexpected ResNet-20 train:0 logits interface')
        metrics['predicted_class'] = int(real[0, :10].argmax())
    return metrics


def _ciphertext_sample(root, runner, component, tag, sample, compiled):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner

    _assert_a800(root)
    plan, plan_path, bundle, package, compilation = compiled
    fixture = read(root/'stage'/component/'samples'/f'{tag}.json')
    for key, identifiers in (('inputs', plan['external_inputs']), ('expected_outputs', plan['final_outputs'])):
        for row, value_id in zip(fixture[key], identifiers, strict=True):
            row['value_id'] = value_id
    case = root/component/'runs'/tag
    case.mkdir(parents=True)
    fixture_path = case/'fixture.json'
    write(fixture_path, fixture)
    report_path = case/'report.json'
    decoded_path = case/'decoded.json'
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'), str(fixture_path),
               str(report_path), str(decoded_path), '--s2c-profile', S2C_PROFILE, '--bundle', str(bundle),
               '--trace', str(case/'runtime-trace.csv')]
    returncode, wall_s, peak = _execute_runner(command, case, limit_memory=False)
    report = read(report_path)
    if (returncode not in (0, 1) or report.get('stage') != 'complete'
            or report.get('host_boot_instructions') != 0
            or report.get('native_boot_instructions') != compilation['boots']):
        raise ValueError(f'{component} {tag}: CKKS execution failed at {report.get("stage")}')
    expected_boots = Counter((str(op['ordinal']), str(op['output']))
                             for phase in ('initialization', 'execution', 'finalization') for op in plan[phase]
                             if op.get('op') == 'boot')
    with (case/'runtime-trace.csv.rank0.csv').open() as stream:
        executed_boots = Counter((row['ordinal'], row['id']) for row in csv.DictReader(stream)
                                 if row['event'] == 'compute' and row['op'] == 'Boot')
    if executed_boots != expected_boots:
        raise ValueError('A800 Boot ordinals and output IDs differ from the audited plan')
    moduli = read(package/'config/moduli.json')
    if any(report[f'actual_{kind}_moduli'] != moduli[f'{kind}_primes'] for kind in ('q', 'p')):
        raise ValueError('A800 runtime primes differ from the frozen S2C profile')
    basis = report['rotation_key_basis']
    if len(basis) > 29:
        raise ValueError('A800 runner used too many rotation keys')
    metrics = _eval_slots(fixture, read(decoded_path), is_bert=component == 'bert-layer0', tokens=sample.get('tokens'))
    timings = report['runtime_timing']
    metrics.update(tag=tag, sample=sample, runner_exit=returncode, cold_seconds=wall_s, gpu_peak_used_mib=peak,
                   allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                   boots=compilation['boots'], rotation_keys=len(basis), timings=timings,
                   key_generation_ms=report['key_generation_ms'], boot_setup_ms=report['boot_setup_ms'],
                   gpu_api_setup_ms=report['gpu_api_setup_ms'],
                   native_boot_key_budget=dict(real_ternary_secret=report['real_ternary_secret'],
                                               main_hw=report['main_secret_hw'], ephemeral_hw=report['ephemeral_secret_hw'],
                                               log2_pq=report['max_eval_key_log2_pq']),
                   formal_security='NOT_EVALUATED')
    write(case/'metrics.json', metrics)
    return metrics


def _bert_tier2(runs):
    import numpy as np

    if {row['tag'] for row in runs} != {'cal_0', 'heldout_short', 'heldout_mid', 'heldout_long'}:
        raise ValueError('Expected the four frozen BERT samples')
    hold = [row for row in runs if row['tag'] != 'cal_0']
    errors = [row['rel_l2_real_all_tokens'] for row in hold]
    p50, p95 = map(float, np.quantile(errors, (0.50, 0.95)))
    padding = max(max(row['padding_max_real'], row['padding_max_imag']) for row in hold)
    return dict(passed=p50 <= 1e-3 and p95 <= 2.5e-3 and padding < 1e-5,
                real_relative_l2_median=p50, real_relative_l2_p95=p95, max_padding=padding)


def _assert_a800(root):
    import os
    import shutil

    from arranger.experiments.r15b_a800_resnet20_eval import gpu_snapshot

    if os.environ.get('SLURM_JOB_ID') != '5473110' or subprocess.check_output(
            ['hostname', '-s'], text=True).strip() != 'gpu4':
        raise ValueError('Expected existing job 5473110 on gpu4')
    gpu = gpu_snapshot()
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True).strip()
    if active or gpu['utilization_percent'] > 5:
        raise ValueError('The assigned A800 is occupied')
    if shutil.disk_usage(root).free < 4 * 2**30:
        raise ValueError('The project disk reserve is unavailable on the assigned job')


def _a800(args):
    root = args.root.resolve()
    _assert_a800(root)
    runner = args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
    mac = read(root/'stage/mac-summary.json')
    if mac['status'] != 'R19A_MAC_PASS' or not runner.is_file():
        raise ValueError('Expected the completed Mac preflight and locked standalone runner')
    summary = dict(status='R19A_A800_RUNNING', models={}, job=5473110)
    try:
        for component in COMPONENTS:
            model = mac['models'][component]
            compiled = _compiled_model(root, component, model)
            print(f'{component} eager compile and both Boot audits passed', flush=True)
            result = dict(compilation=compiled[-1], runs=[])
            summary['models'][component] = result
            for tag, sample in model['samples'].items():
                metrics = _ciphertext_sample(root, runner, component, tag, sample, compiled)
                result['runs'].append(metrics)
                print(f'{component} {tag}: decoded {metrics["slots"]} slots, J={metrics["J"]:.6g}', flush=True)
                if component == 'resnet20' and metrics['predicted_class'] != 6:
                    raise ValueError('ResNet-20 ciphertext top-1 differs from the frozen class 6')
            result['original_tolerance_passes'] = sum(row['original_tolerance_passed'] for row in result['runs'])
            if component == 'bert-layer0':
                result['tier2'] = _bert_tier2(result['runs'])
        summary['status'] = 'R19A_PASS'
    except Exception as error:
        summary.update(status='R19A_BLOCKED_A800', error=str(error))
        raise
    finally:
        write(root/'a800-summary.json', summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('mac', 'a800'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--component', choices=COMPONENTS)
    parser.add_argument('--build-root', type=Path)
    parser.add_argument('--root', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'mac':
        if args.output is None:
            parser.error('--output is required for Mac preflight')
        _mac(args)
    else:
        if args.build_root is None or args.root is None:
            parser.error('--build-root and --root are required for A800 evaluation')
        _a800(args)


if __name__ == '__main__':
    main()

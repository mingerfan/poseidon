"""R21a offline generation, release compilation, and S2C template rebinding."""

import argparse
from collections import Counter
import gc
import gzip
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import BERT_TAGS
from arranger.paths import RESULTS_DIR


BERT_FULL_COMPILE = 'bert-layer0-r21a-full-compile'
BERT_RELEASE_NODUMP = 'bert-layer0-r21a-release-nodump'
BERT_LAYER1_TEMPLATE_REBIND = 'bert-layer1-synth-r21a-template-rebind'
ARMS = (BERT_FULL_COMPILE, BERT_RELEASE_NODUMP, BERT_LAYER1_TEMPLATE_REBIND)
GRAPH = {'bert-layer0': (14, 103, 194, 469, 78, 226), 'resnet20': (18, 152, 420, 995, 76, 140)}
COMPONENTS = tuple(GRAPH)
HISTORICAL_TRACES = {
    'bert-layer0': 'r20e/bert-layer0/bert-layer0-q50-packed-softmax-direct',
    'resnet20': 'r20d/resnet20/resnet20-q50-even30-cyclic-val32',
}


def synthesize_layer1_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    synthesized = {}
    for key, value in weights.items():
        row = np.array(value, dtype=np.float64, copy=True)
        if key.endswith(('.weight', '.bias')):
            row *= .96
        if key.endswith('.bias'):
            row += .005
        synthesized[key] = row
    return synthesized


def _calibration_reference(program, weights, arrays, recorder, inner, *, frozen_approximations, conv_schedule):
    from arranger.backends import MockBackend
    from arranger.lower import lower

    class PeakBackend(MockBackend):
        def __init__(self, slots):
            super().__init__(slots)
            self.peaks = []

        def _record_node(self, value):
            self.peaks.append(float(np.max(np.abs(value.value))))
            return value

    call_peaks = [0.0] * len(recorder.calls)
    for sample in zip(*arrays, strict=True):
        mock = PeakBackend(program.header.slots)
        mock.bind(list(sample))
        try:
            lower(program, weights, mock, frozen_approximations=frozen_approximations,
                  conv_schedule=conv_schedule)
            call_peaks = [max(a, b) for a, b in zip(mock.peaks, call_peaks, strict=True)]
        finally:
            mock.release_batch()
    remap = getattr(inner, 'remap', None)
    peaks = [0.0] * len(inner.kind)
    for (_, nid, _), peak in zip(recorder.calls, call_peaks, strict=True):
        node = nid if remap is None else remap.get(nid)
        if node is not None:
            peaks[node] = max(peaks[node], peak)
    for _, _, extra in recorder.calls:
        for nid in extra:
            node = nid if remap is None else remap.get(nid)
            if node is not None and inner.kind[node] == 'neg':
                peaks[node] = max(peaks[node], peaks[inner.args[node][0]])
    return peaks


def _sensitivity_reference(recorded, sites, inputs, *, eps=1e-4):
    binary = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply}
    tape = [node for node in recorded.nodes if node.kind != 'constant']
    constants = {node.id: node.data for node in recorded.nodes if node.kind == 'constant'}
    outputs = [value.nid for value in recorded._outputs]
    boots = [node.id for node in tape if node.kind == 'bootstrap']
    uses = Counter(arg for node in tape for arg in node.args if arg not in constants)
    uses.update(outputs)
    unit = np.random.default_rng(0).standard_normal(recorded.slots)

    def evaluate(site=None, cubic=False):
        live = {-i-1: np.asarray(value).reshape(-1) for i, value in enumerate(inputs)}
        remaining = uses.copy()
        for node in tape:
            args = [constants[arg] if arg in constants else live[arg] for arg in node.args]
            result = args[0]
            if node.kind in binary:
                result = binary[node.kind](*args)
            elif node.kind == 'rotate':
                result = np.roll(result, -node.attrs['offset'][0])
            elif node.kind == 'negate':
                result = -result
            elif node.kind == 'bootstrap':
                if node.id == site:
                    result = result + eps*(result**3 if cubic else unit)
            else:
                raise ValueError(f'Unexpected independent replay operation {node.kind}')
            if remaining[node.id]:
                live[node.id] = result
            for arg in node.args:
                if arg in remaining:
                    remaining[arg] -= 1
                    if not remaining[arg]:
                        del live[arg]
        return np.concatenate([live[nid] for nid in outputs])

    baseline = evaluate()
    norm = np.linalg.norm(baseline)
    return {site: ((float(np.linalg.norm(evaluate(boot)-baseline)/(eps*norm)),
                    float(np.linalg.norm(evaluate(boot, cubic=True)-baseline)/(eps*norm)))
                   if norm else (0.0, 0.0))
            for boot, site in zip(boots, sites, strict=True)}


def _test_numerical_equivalence(program, weights, table, calibration, package, weights_path, *, schedule, bert):
    from arranger.export.template_reuse import record_package_graph
    from arranger.lower import lower, pack_inputs
    from arranger.plan import collect_boot_sensitivities, collect_calibration_peaks, record_dag

    def run(backend):
        lower(program, weights, backend, frozen_approximations=table, conv_schedule=schedule)

    inner, recorder, _ = record_dag(run, program.header.slots, frontend_normalize=bert,
                                    profile='poseidon_gpu32768_s2c_q50p25')
    source = [calibration[param.name][:3] for param in program.params]
    arrays = pack_inputs(program, source)
    common = dict(frozen_approximations=table, conv_schedule=schedule)
    started = perf_counter()
    fast = collect_calibration_peaks(program, weights, arrays, recorder=recorder, inner=inner, **common)
    peak_fast_s = perf_counter()-started
    started = perf_counter()
    slow = _calibration_reference(program, weights, arrays, recorder, inner, **common)
    peak_reference_s = perf_counter()-started
    peak_difference = max(abs(a-b) for a, b in zip(fast, slow, strict=True))
    del inner, recorder
    gc.collect()

    recorded, sites, *_ = record_package_graph(package, weights_path)
    sample = [rows[0] for rows in arrays]
    started = perf_counter()
    fast = collect_boot_sensitivities(recorded, sites, sample)
    sensitivity_fast_s = perf_counter()-started
    started = perf_counter()
    slow = _sensitivity_reference(recorded, sites, sample)
    sensitivity_reference_s = perf_counter()-started
    difference = max(abs(a-b) for site in sites for a, b in zip(fast[site], slow[site], strict=True))
    return dict(peak_max_difference=peak_difference, sensitivity_max_difference=difference,
                peak_fast_s=peak_fast_s, peak_reference_s=peak_reference_s, sensitivity_fast_s=sensitivity_fast_s,
                sensitivity_reference_s=sensitivity_reference_s, peak_samples=len(arrays[0]),
                sensitivity_sites=len(sites))


def _rebind_ideal_tape(tape, original, target):
    operations, constants, results, uses = tape
    rebound = {}
    for (out, _, _, key), left, right in zip(
            (row for row in operations if row[1] == 'encode'), original, target, strict=True):
        if not np.all(left == constants[key]):
            raise ValueError('The physical trace and in-memory template encode order differ')
        rebound[out] = right
    rebound_ops = [(out, op, args, out if op == 'encode' else prop) for out, op, args, prop in operations]
    return rebound_ops, rebound, results, uses


def _check_historical_trace(trace, historical):
    def instructions(path):
        with gzip.open(path, 'rt') as stream:
            yield from (line for line in stream if not line.startswith('#p'))

    if (any(a != b for a, b in zip(instructions(trace), instructions(historical/'trace_model.mlir.gz'), strict=True))
            or read(trace.parent/'agent_boot_trace.json') != read(historical/'agent_boot_trace.json')):
        raise ValueError('Emitted operator, level, scale or Boot structure differs from the historical graph')


def _layer_samples(args, file_root, original, repacked, weights, synthesized, frozen, table, tape, rebound,
                   sites):
    from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _alignment, _fixture, _relative
    from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import _replay
    from arranger.export.gpu_preflight import frozen_plain_forward
    from arranger.transformer_tensor import run

    previous = args.base/'r20b/revised/stage/bert-layer0-q43-alap-direct/samples'
    older = args.base/'r19d/revised/stage/bert-layer0/samples'
    summaries = [{}, {}]
    for number, (layer_weights, layer_trace) in enumerate(zip((weights, synthesized), (tape, rebound), strict=True)):
        samples_dir = file_root/f'layer{number}_samples'
        exact_dir = file_root/f'layer{number}_exact_refs'
        samples_dir.mkdir()
        exact_dir.mkdir()
        for tag in BERT_TAGS:
            inputs, meta = frozen[tag]
            packed = _sample_inputs(repacked, inputs)
            expected_inputs = read(previous/f'{tag}.json')['inputs']
            if (read(older/f'{tag}.json')['inputs'] != expected_inputs
                    or not np.array_equal(packed, [v['values'] for v in expected_inputs])):
                raise ValueError(f'{tag} changed the frozen R19d or R20b input')
            exact = run(original, layer_weights, inputs, act_mode='exact')[0]
            plain, values, _ = frozen_plain_forward(repacked, layer_weights, table, inputs)
            plain_reference, = plain
            packed_reference = np.stack([array[0] for array in values])
            mask = np.asarray(inputs['attention_mask'][0], dtype=bool)
            if exact.shape != (40, 128) or int(mask.sum()) != meta['tokens']:
                raise ValueError('BERT fixture has a changed output layout')
            alignment = _alignment(plain_reference[0], exact, mask)
            row = dict(meta, **_replay(layer_trace, packed, sites, packed_reference), approx_vs_exact=alignment)
            if number:
                old = read(file_root/'layer0_samples'/f'{tag}.json')['expected_outputs'][0]['values']
                row['plain_vs_layer0_rel_l2'] = _relative(packed_reference[0], np.asarray(old))
            summaries[number][tag] = row
            write(samples_dir/f'{tag}.json', _fixture(packed, packed_reference))
            write(exact_dir/f'{tag}.json', dict(exact_output=exact.tolist(), attention_mask=mask.tolist(),
                  tokens=meta['tokens'], frozen_approx_vs_exact_rel_l2_all=alignment['all']))
    return summaries


def mac_gate(components):
    gates = {}
    for name in COMPONENTS:
        case = components[name]
        boots, muls, scales, rotates, keys, total = GRAPH[name]
        expected = (boots, muls, scales, rotates, keys)
        gates[name] = dict(graph=case['historical_structure_match']
                                 and (case['boots'], case['ops'].get('mulcc'), case['ops'].get('rescalec'),
                                  case['ops'].get('rotatec'), case['rotation_summary']['distinct_offsets']) == expected
                                 and case['sumM'] == total,
                           repack=case['repack_wall_s'] <= (7.5 if name == 'bert-layer0' else 5.5),
                           peaks=case['equivalence']['peak_max_difference'] <= 1e-12,
                           sensitivity=case['equivalence']['sensitivity_max_difference'] <= 1e-12,
                           memory=case['peak_rss_bytes'] <= 4*2**30)
    bert = components['bert-layer0']
    for name, maximum in (('layer0', .65), ('layer1', .60)):
        rows = bert[name]
        gates['bert-layer0'][name+'_replay'] = set(rows) == set(BERT_TAGS) and all(
            row['max_math_error'] <= 1e-12 and row['max_boot_peak'] <= maximum and row['sites_over_0p90'] == 0
            for row in rows.values())
    gates['bert-layer0'].update(
        template=bert['template_signature'] == bert['layer1_signature'] and bert['changed_blobs'] >= 1800,
        synthesized=median(row['plain_vs_layer0_rel_l2'] for row in bert['layer1'].values()) >= .05,
        approx=median(row['approx_vs_exact']['all'] for row in bert['layer1'].values()) <= 2.2e-3,
    )
    return gates


def _mac_worker(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.experiments.r19a_s2c_gpu_eval import _asset_inputs
    from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import _emit, _trace_case, even_relu_program
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import (
        BERT_PACKED_SOFTMAX_DIRECT, compact_softmax_program,
    )
    from arranger.export.gpu import repack_program
    from arranger.export.template_reuse import capture_package_template, rebind_compiled_template

    root = args.output/args.component
    root.mkdir()
    report = dict(status='blocked')
    bert = args.component == 'bert-layer0'
    try:
        original, weights, table, calibration, _, frozen = _asset_inputs(args.component, read(args.assets))
        if bert:
            program, table, fitting = compact_softmax_program(original, weights, table, calibration)
            write(root/'softmax-calibration.json', fitting)
        else:
            program, table = even_relu_program(original, table)
        schedule = 'standard' if bert else 'factorized_cyclic'
        started = perf_counter()
        package = repack_program(
            print_program(program), weights, table, root/'export', scale_mode='s2c_q50p25', conv_schedule=schedule,
            token_layout='multi_token' if bert else 'token', boot_atten_mode='xavg_sens' if bert else 'xavg_int',
            calibration_inputs=calibration, boot_range_cap=.36 if bert else .12, atten_noise_weight=.05,
            latency_model='profile' if bert else 'a800_linear_lazy')
        report['repack_wall_s'] = perf_counter()-started
        weights_path = package.parent/'weights'/f'{program.name}.npz'
        repacked = parse((package/'program.ptdsl').read_text())
        report['equivalence'] = _test_numerical_equivalence(repacked, weights, table, calibration, package,
                                                            weights_path, schedule=schedule, bert=bert)
        gc.collect()
        started = perf_counter()
        trace = _emit(package, weights_path, root/'trace', BERT_RELEASE_NODUMP)
        report['emit_wall_s'] = perf_counter()-started
        _check_historical_trace(trace, args.base/HISTORICAL_TRACES[args.component])
        report['historical_structure_match'] = True
        tape, sites, case = _trace_case(trace, package, args.output)
        report.update(case, weights_path=str(weights_path.relative_to(args.output)))
        if bert:
            with np.load(weights_path, allow_pickle=False) as data:
                synthesized = synthesize_layer1_weights({key: data[key] for key in data.files})
            np.savez_compressed(root/'bert_layer1_synth.npz', **synthesized)
            original_capture = capture_package_template(package, weights_path)
            new_capture = capture_package_template(package, root/'bert_layer1_synth.npz')
            if original_capture['earth_boots'] != read(trace.parent/'agent_boot_trace.json'):
                raise ValueError('In-memory and disk Boot evidence differ')
            if original_capture['structure_signature'] != new_capture['structure_signature']:
                raise ValueError('The synthesized Layer 1 template structure differs')
            old_vectors, new_vectors = original_capture['encode_payloads'], new_capture['encode_payloads']
            report.update(template_signature=original_capture['structure_signature'],
                          layer1_signature=new_capture['structure_signature'],
                          capture_wall_s=original_capture['capture_wall_s'],
                          layer1_capture_wall_s=new_capture['capture_wall_s'],
                          changed_blobs=sum(not np.array_equal(a, b)
                                            for a, b in zip(old_vectors, new_vectors, strict=True)))
            rebound = _rebind_ideal_tape(tape, old_vectors, new_vectors)
            report['layer0'], report['layer1'] = _layer_samples(
                args, root, original, repacked, weights, synthesized, frozen, table, tape, rebound, sites)
            del rebound, original_capture, new_capture, old_vectors, new_vectors
            gc.collect()
            history = args.base/'r20e/a800-evidence/models-evidence'/BERT_PACKED_SOFTMAX_DIRECT/'compiled'
            historical_plan = history/'lowered._hecate_bert_layer0.runtime-plan.json'
            if historical_plan.is_file():
                binding = rebind_compiled_template(historical_plan, report['template_signature'], package,
                                                   root/'bert_layer1_synth.npz', root/'mac-rebound')
                report['historical_template_rebind'] = _binding_report(binding)
        report['status'] = 'complete'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report['peak_rss_bytes'] = _cpu_memory()
        write(args.output/f'{args.component}.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    components, processes = {}, {}
    try:
        for name in COMPONENTS:
            command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output),
                       '--assets', str(args.assets), '--base', str(args.base)]
            components[name] = run_component(args.output, command, name)
            processes[name] = {key: components[name][key] for key in ('exit_code', 'guard_peak_rss_bytes')}
            components[name]['peak_rss_bytes'] = components[name]['guard_peak_rss_bytes']
            if processes[name]['exit_code'] or components[name]['status'] != 'complete':
                raise ValueError(f'{name} offline worker did not finish')
        gates = mac_gate(components)
        passed = all(all(group.values()) for group in gates.values())
        report = dict(status='R21A_MAC_PASS' if passed else 'R21A_BLOCKED_MAC_GATE', components=components,
                      processes=processes, gates=gates)
    except Exception as error:
        report = dict(status='R21A_BLOCKED_MAC_GATE', error=str(error), components=components, processes=processes)
    write(args.output/'mac-summary.json', report)
    print(report['status'], flush=True)
    return 0 if report['status'] == 'R21A_MAC_PASS' else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R21A_MAC_PASS':
        raise ValueError('R21A_MAC_PASS is required before staging')
    case = report['components']['bert-layer0']
    source, stage = args.output/'bert-layer0', args.output/'stage'
    stage.mkdir()
    package = args.output/case['package']
    shutil.copytree(package, stage/package.name)
    shutil.copy2(args.output/case['weights_path'], stage/'bert_layer0.npz')
    shutil.copy2(source/'bert_layer1_synth.npz', stage/'bert_layer1_synth.npz')
    trace = stage/'trace'
    trace.mkdir()
    for name in ('trace_model.mlir.gz', 'agent_boot_trace.json'):
        shutil.copy2(source/'trace'/name, trace/name)
    for layer in (0, 1):
        for suffix in ('samples', 'exact_refs'):
            name = f'layer{layer}_{suffix}'
            shutil.copytree(source/name, stage/name)
    history = read(args.base/'r20e/a800-summary.json')
    write(stage/'selection.json', dict(status=report['status'], package=package.name,
          template_signature=case['template_signature'], offline=report['components'], r20e=history['models']))


def _binding_report(binding):
    return {key: str(value) if isinstance(value, Path) else value for key, value in binding.items()}


def _audit_key(row):
    return (row['ordinal'], row['input_id'], row['output_id'], row['input_level'], row['input_scale_log2'],
            row.get('atten_k', 0), row.get('atten_factor', 1), row.get('atten_xavg', 1))


def _compile(root, package, arm):
    from arranger.export.poseidon_gpu_boot import audit_compile, audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = root/'stage/trace/trace_model.mlir.gz'
    output = root/arm
    output.mkdir()
    compiled = output/'compiled'
    full = arm == BERT_FULL_COMPILE
    started = perf_counter()
    argv = package_argv(package, Path(shutil.which('hecate-opt')), trace, compiled,
                        compile_profile='release', elide_large_attrs=True, omit_debuginfo=not full)
    sys.path.insert(0, str(package))
    try:
        with (output/'compiler.log').open('x') as log:
            code, compile_s, _ = run_compilation(package, trace, compiled, argv, audit='off', log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{arm} compilation exited {code}')
    full_s = 0.0
    if full:
        audit_at = perf_counter()
        audit_compile(trace, compiled/'lowered.mlir', package)
        full_s = perf_counter()-audit_at
    audit_at = perf_counter()
    audit = audit_compile_runtime_plan_only(trace, compiled, package,
                                             audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-audit_at
    rows = audit['boots']
    if len(rows) != GRAPH['bert-layer0'][0]:
        raise ValueError(f'{arm} changed the Agent Boot count')
    if full and (list(map(_audit_key, rows))
                 != list(map(_audit_key, read(compiled/'agent_boot_audit.json')['boots']))):
        raise ValueError('Full IR and RuntimePlan-only Boot audit differ')
    plan_path, = compiled.glob('*.runtime-plan.json')
    bundle, = compiled.glob('*.bundle')
    plan = read(plan_path)
    if (plan['format_version'] not in (2, 3) or 'waterline' in plan
            or not any(step.get('kind') == 'release' for step in plan['execution'])):
        raise ValueError('Compiler did not produce the frozen eager memory-reuse contract')
    metrics = dict(hecate_opt_invocations=1, hecate_compile_s=compile_s, full_ir_audit_s=full_s,
                   rp_only_audit_s=audit_s, total_compile_and_audit_s=perf_counter()-started,
                   runtime_plan_only_audit_passed=True, full_ir_audit_passed=full,
                   plan_bytes=plan_path.stat().st_size, lower_ir_bytes=(compiled/'lowered.mlir').stat().st_size,
                   bundle_bytes=(bundle/'data.bin').stat().st_size, boot_count=len(rows))
    write(output/'compilation.json', metrics)
    print(arm, metrics, flush=True)
    return metrics, plan_path, bundle, rows


def _run_fixtures(root, runner, package, arm, plan_path, bundle, audited, layer):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import _shared_initialization
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _summarize, exact_reference_metrics
    from arranger.kernels.layout import layout_from_record

    plan = read(plan_path)
    stage, directory = root/'stage', root/arm
    fixtures, run_dirs = [], []
    for tag in BERT_TAGS:
        dest = directory/tag
        dest.mkdir()
        path = dest/'fixture.json'
        fixture = read(stage/f'layer{layer}_samples'/f'{tag}.json')
        for group, ids in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[group], plan[ids], strict=True):
                row['value_id'] = value
        write(path, fixture)
        fixtures.append(path)
        run_dirs.append(dest)
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', Q50_BOOT, '--rotation-limit', '78', '--fixtures', ','.join(map(str, fixtures))]
    for flag, name in (('--reports', 'report.json'), ('--decodeds', 'decoded.json'), ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(dest/name) for dest in run_dirs)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(wall_s=wall, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        raise ValueError(f'{arm} ciphertext runner exited {code}')

    layout = layout_from_record(read(package/'interfaces/default.json')['outputs'][0]['layout'])
    moduli = read(package/'config/moduli.json')
    expected = Counter((str(row['ordinal']), str(row['output_id'])) for row in audited)
    runs = {}
    for tag, dest, fixture in zip(BERT_TAGS, run_dirs, fixtures, strict=True):
        report, decoded = read(dest/'report.json'), read(dest/'decoded.json')
        operators, boots = _operator_trace(dest/'runtime-trace.csv.rank0.csv')
        if (report['stage'] != 'complete' or report['host_boot_instructions']
                or report['real_ternary_secret'] != 'PASS' or report['actual_q_moduli'] != moduli['q_primes']
                or report['actual_p_moduli'] != moduli['p_primes'] or report['native_boot_instructions'] != 14
                or len(report['rotation_key_basis']) != 78 or boots != expected):
            raise ValueError(f'{arm}/{tag} failed the native execution contract')
        exact = read(stage/f'layer{layer}_exact_refs'/f'{tag}.json')
        metrics = bert_metrics(read(fixture), decoded, layout, exact['tokens'])
        real = np.asarray(decoded['outputs'][0]['real'])
        metrics.update(exact_reference_metrics(real, exact))
        if layer:
            layer0 = read(stage/'layer0_samples'/f'{tag}.json')['expected_outputs'][0]['values']
            metrics['ciphertext_vs_layer0_plain_rel_l2'] = float(
                np.linalg.norm(real-layer0)/max(np.linalg.norm(layer0), 1e-12))
        metrics.update(native_boot_instructions=report['native_boot_instructions'],
                       rotation_keys=len(report['rotation_key_basis']), online_execution_ms=report['online_execution_ms'],
                       encode_submission_ms=report['shared_init_timing']['encode_submission_ms'],
                       key_generation_ms=report['key_generation_ms'], shared_init_ms=report['shared_init_ms'],
                       shared_setup_ms=report['shared_setup_ms'],
                       allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                       operators=operators, boot_trace_passed=True, host_boot_instructions=0)
        runs[tag] = metrics
        write(dest/'metrics.json', metrics)
        print(arm, tag, f'{metrics["online_execution_ms"]/1000:.3f} s online', flush=True)
    _shared_initialization(runs.values())
    return dict(runs=runs, process_wall_s=wall, gpu_peak_mib=peak, summary=_summarize(runs))


def performance_gates(models, offline):
    baseline, release, rebound = (models[arm] for arm in ARMS)
    baseline_s = baseline['compilation']['total_compile_and_audit_s']
    release_s = release['compilation']['total_compile_and_audit_s']
    rebind_s = rebound['compilation']['rebind_and_audit_wall_s']
    gates = dict(offline=offline['bert-layer0']['repack_wall_s'] <= 7.5, release_faster=release_s < baseline_s,
                 zero_hecate=rebound['compilation']['hecate_opt_invocations'] == 0,
                 rebind_latency=0 < rebind_s <= 4.0 and baseline_s >= 5*rebind_s,
                 distinct_weights=all(row['ciphertext_vs_layer0_plain_rel_l2'] >= .05
                                      for row in rebound['runs'].values()))
    for name, model, exact in (('layer0', release, 2e-3), ('layer1', rebound, 2.2e-3)):
        summary = model['summary']
        gates[name] = (summary['online_execution_ms']['median'] <= 1800.0 and summary['tier2']['passed']
                       and summary['heldout_vs_exact_rel_l2_median'] <= exact and summary['max_abs_imag'] <= 2.5e-4)
    return gates


def stage_verdict(models, offline):
    if set(models) != set(ARMS) or models[BERT_FULL_COMPILE].get('runs'):
        raise ValueError('Expected the three ordered R21a arms')
    if any(not model['compilation']['runtime_plan_only_audit_passed'] for model in models.values()):
        raise ValueError('All three arms require RuntimePlan audit')
    if not models[BERT_FULL_COMPILE]['compilation']['full_ir_audit_passed']:
        raise ValueError('The baseline requires its full IR audit')
    for arm in ARMS[1:]:
        runs = models[arm]['runs']
        if set(runs) != set(BERT_TAGS) or any(
                row['native_boot_instructions'] != 14 or row['rotation_keys'] != 78 or not row['boot_trace_passed']
                for row in runs.values()):
            raise ValueError('Expected all eight decodes with 112 audited native Boots')
        if models[arm]['summary']['formal_security'] != 'NOT_MET':
            raise ValueError('Formal security admission must be reported independently')
    return ('R21A_FULL_PASS' if all(performance_gates(models, offline).values())
            else 'R21A_A800_COMPLETE_PARTIAL')


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800
    from arranger.export.template_reuse import rebind_compiled_template

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    models = {}
    result = dict(status='R21A_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, models=models,
                  formal_security='NOT_MET', ciphertext_runs=0, native_boot_instructions=0, binary_rebuilds=0,
                  original_tolerance='NOT_EVALUATED')
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('Locked hecate-opt and runner must be executable')
        stage = root/'stage'
        selection = read(stage/'selection.json')
        if selection['status'] != 'R21A_MAC_PASS':
            raise ValueError('R21A_MAC_PASS is required before A800 execution')
        result['status'] = 'R21A_BLOCKED_A800'
        package = stage/selection['package']
        first, _, _, baseline = _compile(root, package, BERT_FULL_COMPILE)
        models[BERT_FULL_COMPILE] = dict(compilation=first)
        r19c._settle_gpu(root)
        release, template, bundle, audited = _compile(root, package, BERT_RELEASE_NODUMP)
        if list(map(_audit_key, baseline)) != list(map(_audit_key, audited)):
            raise ValueError('Release compilation changed the physical Boot contract')
        models[BERT_RELEASE_NODUMP] = dict(compilation=release, **_run_fixtures(
            root, runner, package, BERT_RELEASE_NODUMP, template, bundle, audited, 0))
        result.update(ciphertext_runs=4, native_boot_instructions=56)

        r19c._settle_gpu(root)
        path = root/BERT_LAYER1_TEMPLATE_REBIND
        path.mkdir()
        rebound = rebind_compiled_template(template, selection['template_signature'], package,
                                           stage/'bert_layer1_synth.npz', path/'rebound')
        audited_rebound = read(path/'rebound/runtime-plan-only-audit.json')['boots']
        if list(map(_audit_key, audited)) != list(map(_audit_key, audited_rebound)):
            raise ValueError('Template rebinding changed the physical Boot contract')
        binding = dict(_binding_report(rebound), hecate_opt_invocations=0, runtime_plan_only_audit_passed=True)
        write(path/'compilation.json', binding)
        print(BERT_LAYER1_TEMPLATE_REBIND, binding, flush=True)
        models[BERT_LAYER1_TEMPLATE_REBIND] = dict(compilation=binding, **_run_fixtures(
            root, runner, package, BERT_LAYER1_TEMPLATE_REBIND, rebound['plan_path'], rebound['bundle_dir'],
            audited_rebound, 1))
        result.update(ciphertext_runs=8, native_boot_instructions=112,
                      status=stage_verdict(models, selection['offline']),
                      gates=performance_gates(models, selection['offline']),
                      offline=selection['offline'], r20e=selection['r20e'],
                      original_tolerance=dict(trials=8, passed=sum(
                          models[arm]['summary']['original_tolerance_passed'] for arm in ARMS[1:])),
                      release_speedup=first['total_compile_and_audit_s']/release['total_compile_and_audit_s'],
                      rebind_speedup=first['total_compile_and_audit_s']/binding['rebind_and_audit_wall_s'])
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
    for option in ('output', 'base', 'assets', 'mac-summary', 'root', 'build-root', 'runner'):
        parser.add_argument('--'+option, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('A800 requires --root and the existing runner location')
        return _a800(args)
    args.base = args.base or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))
    args.output = args.output or args.base/'r21a'
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == 'stage':
        return _stage(args)
    if sys.platform != 'darwin':
        parser.error('Mac offline evaluation requires macOS')
    args.assets = args.assets or args.base/'r19a/mac-assets.json'
    return _mac_worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

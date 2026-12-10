"""Validate frozen Qwen2 with fused multi-token Softmax and Norm on A800."""

import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from arranger.experiments import r22b_qwen2_full_e2e_eval as baseline
from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.paths import RESULTS_DIR


ARM_HYBRID8, ARM_HYBRID4 = ARMS = baseline.ARMS
VAL_TAGS, REP4_TAGS = baseline.VAL_TAGS, baseline.REP4_TAGS
TAGS = {ARM_HYBRID8: VAL_TAGS, ARM_HYBRID4: REP4_TAGS}
BOOT_COUNT = 37
GRAPH = {ARM_HYBRID8: (37, 597, 1079, 3239, 34, 9937),
         ARM_HYBRID4: (37, 597, 1079, 2701, 109, 9937)}
COMPONENTS = ('references', 'repack', *ARMS)
MAC_PASS = 'R22C_MAC_PASS'
DATA_READS = dict(confirm_sample_reads=0, report_sample_reads=0)


def _references(args):
    from arranger.dsl.parser import parse
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.transformer_tensor import run

    split = baseline._split(args)
    heldout = baseline._samples(args.model/'samples/heldout.npz', len(VAL_TAGS))
    program = parse((args.output/'calibrated.ptdsl').read_text())
    table = read(args.output/'frozen-approximations.json')
    weights = baseline._weights(args.model/'graph/weights.npz')
    approx = run(program, weights, heldout, point_evaluator=_table_evaluator(table)).reshape(len(VAL_TAGS), -1)
    exact = np.load(args.baseline/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
    manifest = read(args.baseline/'val20_manifest.json')
    if (approx.shape != (len(VAL_TAGS), baseline.VOCAB_SIZE) or approx.shape != exact.shape
            or not np.isfinite(approx).all() or not np.isfinite(exact).all()):
        raise ValueError('Invalid frozen Qwen2 vocabulary references')
    for i, row in enumerate(manifest):
        observed = (i, split['heldout'][i], int(heldout['attention_mask'][i].sum()),
                    int(heldout['sel'][i].argmax()), int(exact[i].argmax()), int(approx[i].argmax()))
        if observed != tuple(row[key] for key in
                             ('position', 'split_index', 'tokens', 'sel_pos', 'exact_top1', 'approx_top1')):
            raise ValueError(f'{VAL_TAGS[i]} differs from the frozen manifest')
    if len(manifest) != len(VAL_TAGS) or tuple(
            manifest[VAL_TAGS.index(tag)]['tokens'] for tag in REP4_TAGS) != (1, 12, 22, 32):
        raise ValueError('Invalid frozen val20 or representative length strata')
    np.save(args.output/'approx_logits.npy', approx, allow_pickle=False)
    return dict(gates={'frozen_references': True}, samples=len(manifest), **DATA_READS)


def _emit_arm(args):
    from arranger.dsl.parser import parse
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.lower import pack_inputs

    arm = args.component
    exported = read(args.output/'repack.json')
    package = args.output/exported['package']
    directory = args.output/'staged'/arm
    directory.mkdir(parents=True)
    trace = directory/'trace'
    started = perf_counter()
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights',
               str(args.output/exported['weights']), '--output-dir', str(trace),
               '--s2c-lazy-rescale', '--s2c-alap-levels', '--rotation-policy', 'hybrid',
               '--rotation-min-uses', '8' if arm == ARM_HYBRID8 else '4']
    with (directory/'emit.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    emit_s = perf_counter()-started
    mlir = trace/'trace_model.mlir.gz'
    tape = _trace_instructions(mlir)
    boots = read(trace/'agent_boot_trace.json')
    sites = {int(row['agent_node']) for row in boots}
    ops = Counter(row[1] for row in tape[0])
    rotation = read(trace/'trace_rotation_summary.json')
    graph = (len(sites), ops['mulcc'], ops['rescalec'], ops['rotatec'], rotation['distinct_offsets'],
             sum(row.get('atten_factor', 1) for row in boots))
    result = dict(arm=arm, graph=list(graph), expected_graph=list(GRAPH[arm]), emit_wall_s=emit_s,
                  mlir_gzip_bytes=mlir.stat().st_size, encodes=ops['encode'], mulcp=ops['mulcp'],
                  rotation=rotation, alap=read(trace/'s2c_alap_summary.json'), samples={},
                  gates={'graph': graph == GRAPH[arm] and len(boots) == len(sites) == ops['bootstrapc']})
    if not result['gates']['graph']:
        return result
    if len(tape[2]) != baseline.OUTPUT_CTS:
        raise ValueError('Qwen2 emission changed the ten-ciphertext output interface')

    heldout = baseline._samples(args.model/'samples/heldout.npz', len(VAL_TAGS))
    approx = np.load(args.output/'approx_logits.npy', mmap_mode='r', allow_pickle=False)
    program = parse((package/'program.ptdsl').read_text())
    samples = directory/'samples'
    samples.mkdir()
    for tag in TAGS[arm]:
        i = VAL_TAGS.index(tag)
        inputs = [row[0] for row in pack_inputs(program, [heldout[p.name][i:i+1] for p in program.params])]
        if len(inputs) != 3 or any(row.shape != (baseline.SLOTS,) for row in inputs):
            raise ValueError(f'{tag}: expected three packed Qwen2 input ciphertexts')
        expected = baseline.pack_vocab_slots(approx[i])
        replay, peaks = _replay_trace(tape, inputs)
        if replay.shape != expected.shape or peaks.keys() != sites or not np.isfinite(replay).all():
            raise ValueError(f'{tag}: ideal replay changed the output or Boot interface')
        error = np.abs(replay-expected)
        result['samples'][tag] = dict(max_math_error=float(error.max()),
                                     math_pass=bool(np.all(error <= 1e-12+1e-12*np.abs(expected))),
                                     max_boot_peak=max(peaks.values()), sites_over_0p90=sum(v > .9 for v in peaks.values()),
                                     sites_over_1p00=sum(v > 1 for v in peaks.values()))
        write(samples/f'{tag}.json', dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
              inputs=[dict(name=f'input_{j}', values=row.tolist()) for j, row in enumerate(inputs)],
              expected_outputs=[dict(name=f'output_{j}', values=row.tolist()) for j, row in enumerate(expected)]))
    rows = result['samples'].values()
    result['gates'].update(sample_count=len(rows) == len(TAGS[arm]), math=all(row['math_pass'] for row in rows),
                           peaks=all(row['max_boot_peak'] <= .55
                                     and row['sites_over_0p90'] == row['sites_over_1p00'] == 0 for row in rows))
    return result


def _mac_worker(args):
    import resource

    result = dict(status='blocked')
    started = perf_counter()
    try:
        if args.component == 'references':
            result.update(_references(args))
        elif args.component == 'repack':
            result.update(baseline._repack(args))
            result['gates'] = {'packing': (
                result['calibration_samples'], result['boots'], result['sumM'], result['layout'], result['gap']
            ) == (83, BOOT_COUNT, 9937, 'multi_token', 128)}
        else:
            result.update(_emit_arm(args))
        result['status'] = 'complete'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      wall_s=perf_counter()-started)
        write(args.output/f'{args.component}.json', result)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    command = [sys.executable, '-B', '-m', __spec__.name, 'mac', '--output', str(args.output),
               '--baseline', str(args.baseline), '--model', str(args.model)]
    report = dict(status='R22C_BLOCKED_MAC_GATE', components={}, **DATA_READS)
    try:
        for name in ('calibrated.ptdsl', 'frozen-approximations.json'):
            (args.output/name).symlink_to(args.baseline/name)
        for component in COMPONENTS:
            row = run_component(args.output, command, component)
            report['components'][component] = row
            if row['status'] != 'complete' or row['exit_code'] or not all(row['gates'].values()):
                report['blocked_component'] = component
                break
        else:
            stage = args.output/'staged'
            package = args.output/report['components']['repack']['package']
            shutil.copytree(package, stage/'package')
            for name in ('val20_manifest.json', 'exact_logits.npy'):
                shutil.copy2(args.baseline/name, stage/name)
            history = read(args.baseline/'a800-summary.json')
            approx = np.load(args.output/'approx_logits.npy', mmap_mode='r', allow_pickle=False)
            peaks = np.max(np.abs(approx), axis=1)
            previous = {
                arm: dict(history['summaries'][arm], rel_max_imag=max(
                    history['arms'][arm]['runs'][tag]['max_abs_imag']/float(peaks[VAL_TAGS.index(tag)])
                    for tag in TAGS[arm]))
                for arm in ARMS
            }
            write(stage/'selection.json', dict(status=MAC_PASS, package='package', mac=report['components'],
                                               r22b=previous))
            stage.rename(args.output/'stage')
            report['status'] = MAC_PASS
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', report)
        print(report['status'], report.get('blocked_component', ''), flush=True)
    return 0 if report['status'] == MAC_PASS else 1


def score_vocab(fixture, decoded, exact):
    result = baseline.score_vocab(fixture, decoded, exact)
    peak = max(float(np.max(np.abs(row['values']))) for row in fixture['expected_outputs'])
    if peak <= 0:
        raise ValueError('Relative imaginary error requires nonzero frozen reference logits')
    result['rel_max_imag'] = result['max_abs_imag']/peak
    return result


def stage_verdict(arms, previous):
    if set(arms) != set(ARMS):
        raise ValueError('Both R22c arms must complete')
    summaries, gates = {}, {}
    for arm, record in arms.items():
        runs = record['runs']
        if record['compiled_boots'] != BOOT_COUNT or any(
                row['native_boot_instructions'] != BOOT_COUNT or row['host_boot_instructions'] != 0
                or row['secret_key_assisted_refresh'] is not False or not row['boot_trace_passed']
                or row['rotation_keys'] != GRAPH[arm][4] for row in runs.values()):
            raise ValueError('Incomplete Qwen2 native Boot or rotation evidence')
        result = baseline.summarize_arm(arm, runs)
        result['rel_max_imag'] = max(row['rel_max_imag'] for row in runs.values())
        summaries[arm] = result

    h8, h4 = (summaries[arm] for arm in ARMS)
    for arm, s in summaries.items():
        multi = arm == ARM_HYBRID8
        approx, full, times = (s[field] for field in ('logit_rel_l2_vs_approx', 'full_slot_rel_l2_vs_approx',
                                                      'online_execution_ms'))
        gates[arm] = dict(exact=s['exact_agreement'] >= (19 if multi else 4),
                          approximate=s['approx_agreement'] >= (19 if multi else 4),
                          top5=s['top5_overlap_vs_exact']['median'] >= 4,
                          approx_logits=approx['median'] <= (3e-3 if multi else 5e-3) and approx['max'] <= 2e-2,
                          exact_logits=s['logit_rel_l2_vs_exact']['median'] <= (4e-3 if multi else 6e-3),
                          full_slots=full['median'] <= (3e-3 if multi else 5e-3) and full['max'] <= 2e-2,
                          padding=max(s['padding_max_real'], s['padding_max_imag']) <= 1e-4,
                          imaginary=s['rel_max_imag'] <= 2e-4 and s['max_abs_imag'] <= 3e-3,
                          online=times['median'] <= (6850 if multi else 6450)
                          and times['median'] < previous[arm]['online_execution_ms']['median']
                          and (times['p95'] <= 7000 if multi else times['median'] < h8['online_execution_ms']['median']),
                          memory=s['allocated_peak_bytes'] <= (32 if multi else 38)*2**30
                          and (not multi or s['allocated_peak_bytes'] < h4['allocated_peak_bytes']))
    gates[ARM_HYBRID8]['key_generation'] = (h8['rotation_keys'] < h4['rotation_keys']
                                            and h8['key_generation_ms'] < h4['key_generation_ms'])
    return dict(status=('R22C_A800_COMPLETE' if all(all(row.values()) for row in gates.values())
                        else 'R22C_A800_COMPLETE_PARTIAL'),
                gates=gates, summaries=summaries, original_tolerance_passed_count=sum(
                    s['original_tolerance_passed_count'] for s in summaries.values()), formal_security='NOT_MET')


def _check_compiled(arm, plan, audit):
    boot_ids = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    plan_ids = Counter((str(row['ordinal']), str(row['output'])) for row in plan['execution'] if row.get('op') == 'boot')
    if (audit['boot_count'] != BOOT_COUNT or len(audit['boots']) != BOOT_COUNT or len(boot_ids) != BOOT_COUNT
            or boot_ids != plan_ids or plan['format_version'] not in (2, 3) or plan.get('waterline')
            or not any(step['kind'] == 'release' for step in plan['execution'])
            or (len(plan['external_inputs']), len(plan['final_outputs'])) != (3, baseline.OUTPUT_CTS)):
        raise ValueError(f'{arm} RuntimePlan violates the 37-Boot and 3-input/10-output contract')
    return boot_ids


def _check_native(report, trace, expected, moduli, keys):
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != BOOT_COUNT
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(set(report['rotation_key_basis'])) != keys
            or trace != expected or sum(trace.values()) != BOOT_COUNT):
        raise ValueError('GPU execution violates the locked Qwen2 native Boot audit')


def _compile(root, package, arm, compiler):
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = root/'stage'/arm/'trace/trace_model.mlir.gz'
    directory = root/arm
    directory.mkdir()
    compiled = directory/'compiled'
    started = perf_counter()
    argv = package_argv(package, compiler, trace, compiled, compile_profile='release',
                        elide_large_attrs=True, omit_debuginfo=True)
    sys.path.insert(0, str(package))
    try:
        with (directory/'compiler.log').open('x') as log:
            code, compile_s, _ = run_compilation(package, trace, compiled, argv, audit='off', log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{arm} release compilation exited {code}')
    auditing = perf_counter()
    audit = audit_compile_runtime_plan_only(trace, compiled, package, audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-auditing
    plan_path, = compiled.glob('*.runtime-plan.json')
    bundle, = compiled.glob('*.bundle')
    plan = read(plan_path)
    boot_ids = _check_compiled(arm, plan, audit)
    times = dict(hecate_opt_invocations=1, hecate_compile_s=compile_s, rp_only_audit_s=audit_s,
                 total_compile_and_audit_s=perf_counter()-started, plan_bytes=plan_path.stat().st_size,
                 bundle_bytes=(bundle/'data.bin').stat().st_size, compiled_boots=audit['boot_count'])
    write(directory/'compilation.json', times)
    print(arm, times, flush=True)
    return plan_path, bundle, plan, boot_ids, times


def _score_run(tag, fixture, dest, exact, manifest, expected, moduli, keys, parse_trace):
    report = read(dest/'report.json')
    operators, boot_trace = parse_trace(dest/'runtime-trace.csv.rank0.csv')
    _check_native(report, boot_trace, expected, moduli, keys)
    i = VAL_TAGS.index(tag)
    row = manifest[i]
    values = score_vocab(fixture, read(dest/'decoded.json'), exact[i])
    values.update(baseline._runtime_metrics(report, operators), split_index=row['split_index'], tokens=row['tokens'])
    if (values['pred_exact'], values['pred_approx']) != (row['exact_top1'], row['approx_top1']):
        raise ValueError(f'{tag} reference differs from frozen val20 manifest')
    return values


def _run_arm(args, package, arm, exact, manifest):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    root = args.root
    plan_path, bundle, plan, expected, comp = _compile(root, package, arm, args.hecate_opt)
    directory, assets = root/arm, root/'stage'/arm
    destinations = []
    for tag in TAGS[arm]:
        dest = directory/tag
        dest.mkdir()
        fixture = read(assets/'samples'/f'{tag}.json')
        for group, ids in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[group], plan[ids], strict=True):
                row['value_id'] = value
        write(dest/'fixture.json', fixture)
        destinations.append(dest)
    keys = GRAPH[arm][4]
    command = [str(args.runner), str(plan_path), str(package/'config/operator-spec.json'),
               '--bundle', str(bundle), '--s2c-profile', Q50_BOOT, '--rotation-limit', str(keys)]
    for flag, name in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'), ('--decodeds', 'decoded.json'),
                       ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(dest/name) for dest in destinations)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0, 1):
        raise ValueError(f'{arm} shared-initialization runner exited {code}')
    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag, dest in zip(TAGS[arm], destinations, strict=True):
        values = _score_run(tag, read(dest/'fixture.json'), dest, exact, manifest, expected, moduli, keys, _operator_trace)
        write(dest/'metrics.json', values)
        runs[tag] = values
    print(arm, len(runs), 'decodes and', BOOT_COUNT*len(runs), 'audited native Boots', flush=True)
    return dict(runs=runs, compiled_boots=BOOT_COUNT, compilation=comp, process_wall_s=wall, gpu_peak_mib=peak)


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R22C_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, profile=Q50_BOOT,
                  arms={}, binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  formal_security='NOT_MET', **DATA_READS)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt, os.X_OK) or not os.access(args.runner, os.X_OK):
            raise ValueError('Locked A800 executables must be available')
        stage = root/'stage'
        selected = read(stage/'selection.json')
        if selected['status'] != MAC_PASS:
            raise ValueError(f'{MAC_PASS} is required before A800 compilation')
        package = stage/selected['package']
        exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
        manifest = read(stage/'val20_manifest.json')
        if exact.shape != (len(VAL_TAGS), baseline.VOCAB_SIZE) or [r['position'] for r in manifest] != list(range(len(VAL_TAGS))):
            raise ValueError('Missing frozen 20-prompt exact references')
        result['status'] = 'R22C_BLOCKED_A800_EXECUTION'
        for arm in ARMS:
            r19c._settle_gpu(root)
            result['arms'][arm] = _run_arm(args, package, arm, exact, manifest)
        result.update(stage_verdict(result['arms'], selected['r22b']))
        result['samples'] = sum(s['samples'] for s in result['summaries'].values())
        result['native_boots'] = sum(s['native_boots'] for s in result['summaries'].values())
        result['comparison'] = {
            arm: dict(r22b=dict(selected['r22b'][arm], boots=baseline.GRAPH[arm][0]),
                      r22c=dict(result['summaries'][arm], boots=BOOT_COUNT))
            for arm in ARMS}
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def _independent_trace(path):
    boots, operators = Counter(), {}
    with path.open() as events:
        for row in csv.DictReader(events):
            if row['event'] == 'compute':
                name = row['op']
                tally = operators.setdefault(name, dict(count=0, submission_ns=0))
                tally['count'] += 1
                tally['submission_ns'] += int(row['duration_ns'])
                if name == 'Boot':
                    boots[(row['ordinal'], row['id'])] += 1
    return operators, boots


def verify_a800(output):
    """Independently recompute the gates from the returned ciphertext evidence."""
    root = Path(output)
    stage, evidence = root/'stage', root/'a800-evidence'
    result = read(root/'a800-summary.json')
    selected = read(stage/'selection.json')
    package = stage/selected['package']
    moduli = read(package/'config/moduli.json')
    exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
    manifest = read(stage/'val20_manifest.json')
    arms, lines = {}, []
    for arm in ARMS:
        path = evidence/arm
        audit = read(path/'compiled/runtime-plan-only-audit.json')
        plan_file, = (path/'compiled').glob('*.runtime-plan.json')
        expected = _check_compiled(arm, read(plan_file), audit)
        runs = {}
        for tag in TAGS[arm]:
            fixture = read(stage/arm/'samples'/f'{tag}.json')
            values = _score_run(tag, fixture, path/tag, exact, manifest, expected, moduli, GRAPH[arm][4],
                                _independent_trace)
            recorded = result['arms'][arm]['runs'][tag]
            for key, value in values.items():
                equal = (math.isclose(value, recorded[key], rel_tol=1e-12, abs_tol=1e-14)
                         if type(value) is float else value == recorded[key])
                if not equal:
                    raise ValueError(f'{arm}/{tag} mismatch in recomputed {key}')
            runs[tag] = values
        arms[arm] = dict(runs=runs, compiled_boots=audit['boot_count'])
        lines.append(f'{arm}: {len(runs)} decodes and {BOOT_COUNT*len(runs)} native Boot events passed')
    verified = stage_verdict(arms, selected['r22b'])
    if any(verified[key] != result[key] for key in ('status', 'gates', 'original_tolerance_passed_count', 'formal_security')):
        raise ValueError('Independent A800 acceptance differs from the recorded verdict')
    with (root/'a800-verification.log').open('x') as log:
        log.write('\n'.join((*lines, verified['status']))+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac, a800 = commands.add_parser('mac'), commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for name in ('output', 'baseline', 'model'):
        mac.add_argument('--'+name, type=absolute, required=name != 'output')
    mac.add_argument('--component', choices=COMPONENTS)
    for name in ('root', 'hecate-opt', 'runner'):
        a800.add_argument('--'+name, type=absolute, required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('R22c offline workers require the Mac RSS guard')
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r22c'
    args.output.mkdir(parents=True, exist_ok=True)
    return _mac_worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

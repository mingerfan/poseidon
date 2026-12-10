"""R20e packed BERT attention, calibration-only Softmax fitting, and S2C evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import replace
import gc
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import time
from typing import TYPE_CHECKING

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import _asset_inputs, _assert_math, _compiled_model, read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT, _assert_a800
from arranger.experiments.r20b_bert_hybrid_and_resnet20_val32_eval import BERT_TAGS, _replay, _shared_initialization, summarize_bert
from arranger.paths import RESULTS_DIR

if TYPE_CHECKING:
    from arranger.dsl.ir import Program


BERT_PACKED_FROZEN_DIRECT = 'bert-layer0-q50-packed-frozen-direct'
BERT_PACKED_SOFTMAX_DIRECT = 'bert-layer0-q50-packed-softmax-direct'
BERT_PACKED_SOFTMAX_HYBRID2 = 'bert-layer0-q50-packed-softmax-hybrid2'
ARMS = (BERT_PACKED_FROZEN_DIRECT, BERT_PACKED_SOFTMAX_DIRECT, BERT_PACKED_SOFTMAX_HYBRID2)
GRAPH = dict(zip(ARMS, ((21, 168, 295, 493, 78), (14, 103, 194, 469, 78), (14, 103, 194, 522, 55)), strict=True))
SOFTMAX_ROLES = ('exp', 'inv', 'step_inv[0]', 'final_inv')


def compact_softmax_program(program, weights, approximations, calibration_inputs, *, score_margin: float = 0.25,
                            inv_scale_margin: float = 2.5, step_domain: tuple[float, float] = (0.014, 1.35),
                            final_domain: tuple[float, float] = (0.014, 1.35)) -> tuple[Program, dict, dict]:
    """Fit fixed Softmax polynomials using only the supplied calibration samples."""
    from arranger.export.transformer_package import points
    from arranger.transformer_tensor import run

    if not (math.isfinite(score_margin) and score_margin >= 0 and math.isfinite(inv_scale_margin)
            and inv_scale_margin > 1.0 and all(
                len(pair) == 2 and 0 < pair[0] < pair[1] < math.inf for pair in (step_domain, final_domain))):
        raise ValueError('Expected finite margins and positive ordered Softmax domains')
    outputs = {op.outputs[0] for op in program.ops if op.kind == 'softmax'}
    if not outputs:
        raise ValueError('The calibration program has no Softmax')

    def with_softmax(updates):
        return replace(program, ops=tuple(replace(op, attrs=dict(op.attrs, **updates[op.outputs[0]]))
                                          if op.kind == 'softmax' else op for op in program.ops))

    def probe(probe_program, role):
        bounds = {}

        def observe(name, data, _):
            if name.endswith('::'+role):
                key = name.split('::', 1)[0]
                bounds[key] = (float(np.min(data)), float(np.max(data)))

        run(probe_program, weights, calibration_inputs, observer=observe, act_mode='exact')
        if set(bounds) != outputs or not all(math.isfinite(v) for pair in bounds.values() for v in pair):
            raise ValueError(f'Incomplete or nonfinite {role} calibration')
        return bounds

    scores = probe(with_softmax({key: dict(shift=0.0, steps=0, inv_scale=1.0) for key in outputs}), 'exp')
    rows = probe(with_softmax({key: dict(shift=scores[key][1], steps=2, inv_scale=1.0)
                              for key in outputs}), 'inv')
    diagnostics, updates = {}, {}
    for key in sorted(outputs):
        lo, hi = scores[key]
        row_min, row_max = rows[key]
        if hi <= lo or row_min <= 0:
            raise ValueError(f'Degenerate score or row-sum calibration at {key}')
        span = hi-lo
        s_lo, s_hi = lo-score_margin*span, hi+score_margin*span
        exp_domain = ((s_lo-hi)*.25, (s_hi-hi)*.25)
        inv_scale = row_max*inv_scale_margin
        inv_domain = (row_min/inv_scale_margin/inv_scale, 1.0)
        updates[key] = dict(
            shift=hi, inv_scale=inv_scale, steps=2,
            exp_method='cheb', exp_domain=exp_domain, exp_deg=11, exp_degrees=None, exp_eps=None,
            exp_deg0=None, exp_iters=None, exp_fit=None,
            inv_method='remez', inv_domain=inv_domain, inv_deg=31, inv_degrees=None, inv_eps=None,
            inv_deg0=None, inv_iters=None, inv_fit='relative',
            step_inv_method='remez', step_inv_domain=step_domain, step_inv_deg=15,
            step_inv_degrees=None, step_inv_eps=None, step_inv_deg0=None, step_inv_iters=None, step_inv_fit='relative',
            final_inv_method='newton', final_inv_domain=final_domain, final_inv_deg=None, final_inv_degrees=None,
            final_inv_eps=None, final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative')
        diagnostics[key] = dict(score_range=scores[key], row_sum_range=rows[key], shift=hi, inv_scale=inv_scale,
                                exp_domain=exp_domain, inv_domain=inv_domain, step_domain=step_domain,
                                final_domain=final_domain)
    compact = with_softmax(updates)
    compact_table = {key: value for key, value in approximations.items() if key.split('::', 1)[0] not in outputs}
    # Fit only the changed Softmax nodes. Existing non-Softmax coefficients stay frozen.
    fitted = points(replace(compact, ops=tuple(op for op in compact.ops if op.kind == 'softmax')))
    compact_table.update(fitted)
    return compact, compact_table, diagnostics


def _table_evaluator(table):
    from arranger.kernels import approx
    from arranger.kernels.poly import act_cheb, act_minimax

    def evaluate(op, role, value, attrs, _mask):
        point = op.outputs[0]
        if role != 'act':
            point += '::'+role.split('[', 1)[0]
        row = table[point]
        method, fn = row['method'], row['fn']
        if method == 'exact':
            return approx.function(fn, value)
        if method == 'cheb':
            return act_cheb(None, value, fn, row['deg'], row['domain'], coefficients=row['coefficients'])
        if method == 'minimax_comp':
            return act_minimax(None, value, tuple(row['degrees']), row['domain'], coefficients=row['coefficients'])
        return approx.evaluate(None, value, fn, method, row['domain'], row['coefficients'], iters=row.get('iters', 0))

    return evaluate


def _relative(actual, reference):
    return float(np.linalg.norm(actual-reference) / max(np.linalg.norm(reference), 1e-12))


def _alignment(actual, exact, mask):
    return dict(all=_relative(actual, exact), active=_relative(actual[mask], exact[mask]))


def _quality(program, compact, weights, approximations, compact_table, calibration, records, frozen, exact_dir):
    from arranger.transformer_tensor import run

    old_point, new_point = _table_evaluator(approximations), _table_evaluator(compact_table)
    domains = {op.outputs[0]+'::'+role: tuple(op.attrs[role.split('[', 1)[0]+'_domain'])
               for op in compact.ops if op.kind == 'softmax' for role in SOFTMAX_ROLES}

    def sample(value, meta):
        bounds = {}

        def observe(name, values, _):
            if name in domains:
                low, high = domains[name]
                a, b = float(values.min()), float(values.max())
                bad = int(np.count_nonzero((values < low) | (values > high) | ~np.isfinite(values)))
                bounds[name] = dict(observed=(a, b), domain=(low, high), out_of_domain=bad)

        exact = run(program, weights, value, act_mode='exact')[0]
        old = run(program, weights, value, point_evaluator=old_point)[0]
        new = run(compact, weights, value, point_evaluator=new_point, observer=observe)[0]
        mask = np.asarray(value['attention_mask'][0], dtype=bool)
        if set(bounds) != set(domains) or int(mask.sum()) != meta['tokens']:
            raise ValueError('Softmax domains or active-token metadata are incomplete')
        row = dict(index=meta['index'], tokens=meta['tokens'], domains=bounds,
                   frozen_vs_exact=_alignment(old, exact, mask), new_vs_exact=_alignment(new, exact, mask))
        return row, exact, mask

    cal = {}
    for i, meta in enumerate(records):
        value = {key: array[i:i+1] for key, array in calibration.items()}
        cal[str(meta['index'])], _, _ = sample(value, meta)
    evaluation = {}
    exact_dir.mkdir()
    for tag in BERT_TAGS:
        value, meta = frozen[tag]
        row, exact, mask = sample(value, meta)
        evaluation[tag] = row
        if exact.shape != (40, 128):
            raise ValueError('Unexpected exact BERT Layer 0 output shape')
        write(exact_dir/f'{tag}.json', dict(exact_output=exact.tolist(), attention_mask=mask.tolist(),
              tokens=meta['tokens'], frozen_approx_vs_exact_rel_l2_all=row['frozen_vs_exact']['all']))
    calibration_errors = [r['new_vs_exact']['active'] for r in cal.values()]
    return dict(calibration=cal, evaluation=evaluation, points=sorted(domains),
                calibration_active_median=median(calibration_errors), calibration_active_max=max(calibration_errors))


def _fixture(packed, reference):
    return dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                inputs=[dict(name=f'input_{i}', values=array.tolist()) for i, array in enumerate(packed)],
                expected_outputs=[dict(name=f'output_{i}', values=array.tolist()) for i, array in enumerate(reference)])


def _references(args, program, weights, table, calibration, records, frozen, samples_dir, *, compact):
    from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import _bert_samples
    from arranger.export.gpu_preflight import frozen_plain_forward

    refs, cal, historical = _bert_samples(args, program, weights, table, calibration, records, frozen)
    samples_dir.mkdir()
    for tag, (packed, reference, meta) in refs.items():
        _, results, _ = frozen_plain_forward(program, weights, table, frozen[tag][0])
        new_reference = np.stack([row[0] for row in results])
        if compact:
            refs[tag] = packed, new_reference, meta
            write(samples_dir/f'{tag}.json', _fixture(packed, new_reference))
        else:
            _assert_math(new_reference, reference)
            shutil.copy2(historical/f'{tag}.json', samples_dir/f'{tag}.json')
    return refs, cal


def mac_gate(arm, case, quality):
    boots, mulcc, rescales, rotates, keys = GRAPH[arm]
    rotation, alap = case['rotation_summary'], case['alap']
    samples, calibration = case['samples'], case['calibration']
    frozen = arm == BERT_PACKED_FROZEN_DIRECT
    gate = dict(
        graph=(case['boots'], case['ops']['mulcc'], case['ops']['rescalec'], case['ops']['rotatec'],
               rotation['distinct_offsets']) == (boots, mulcc, rescales, rotates, keys),
        levels=alap['avg_rotate_level_after'] <= (14.5 if frozen else 15.5),
        sumM=case['sumM'] <= (760 if frozen else 260),
        samples=set(samples) == set(BERT_TAGS) and all(
            row['max_math_error'] <= 1e-12 and row['max_boot_peak'] <= .65 and row['sites_over_0p90'] == 0
            for row in samples.values()),
        calibration=len(calibration) == 24 and all(
            row['max_math_error'] <= 1e-12 and row['max_boot_peak'] <= .505 and row['sites_over_0p90'] == 0
            for row in calibration.values()),
    )
    if not frozen:
        gate.update(
            plain_alignment=len(quality['calibration']) == 24
            and quality['calibration_active_median'] <= 1.90e-3 and quality['calibration_active_max'] <= 2.30e-3
            and set(quality['evaluation']) == set(BERT_TAGS) and all(
                row['new_vs_exact'][key] - row['frozen_vs_exact'][key] <= 2.0e-5
                for row in quality['evaluation'].values() for key in ('all', 'active')),
            domains=len(quality['points']) == 4 and all(
                set(row['domains']) == set(quality['points'])
                and all(point['out_of_domain'] == 0 for point in row['domains'].values())
                for split in ('calibration', 'evaluation') for row in quality[split].values()),
        )
    if arm == BERT_PACKED_SOFTMAX_HYBRID2:
        gate['hybrid'] = (rotation['rotation_min_uses'] == 2
                          and alap['avg_rotate_level_before'] - alap['avg_rotate_level_after'] >= 6.5)
    return gate


def _mac_worker(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import BERT_Q50_HYBRID2, _emit, _trace_case
    from arranger.export.gpu import repack_program

    root = args.output/'bert-layer0'
    root.mkdir()
    start = time.monotonic()
    report = dict(status='blocked', arms={})
    try:
        program, weights, approximations, calibration, records, frozen = _asset_inputs('bert-layer0', read(args.assets))
        compact, table, diagnostics = compact_softmax_program(program, weights, approximations, calibration)
        write(root/'softmax-calibration.json', diagnostics)
        report['quality'] = _quality(program, compact, weights, approximations, table, calibration, records,
                                     frozen, root/'exact_refs')
        write(root/'plaintext-quality.json', report['quality'])
        variants = ((False, program, approximations, ARMS[:1]), (True, compact, table, ARMS[1:]))
        for changed, variant, coefficients, arms in variants:
            name = 'compact' if changed else 'frozen'
            package = repack_program(
                print_program(variant), weights, coefficients, root/(name+'_export'), scale_mode='s2c_q50p25',
                token_layout='multi_token', conv_schedule='standard', boot_atten_mode='xavg_sens',
                calibration_inputs=calibration, boot_range_cap=.36, atten_noise_weight=.05, latency_model='profile')
            weights_path = package.parent/'weights'/f'{variant.name}.npz'
            repacked = parse((package/'program.ptdsl').read_text())
            samples_dir = root/(name+'_samples')
            refs, cal = _references(args, repacked, weights, coefficients, calibration, records, frozen,
                                    samples_dir, compact=changed)
            for arm in arms:
                policy = BERT_Q50_HYBRID2 if arm == BERT_PACKED_SOFTMAX_HYBRID2 else arm
                trace = _emit(package, weights_path, root/arm, policy)
                tape, sites, case = _trace_case(trace, package, root)
                report['arms'][arm] = case
                case['samples'] = {tag: dict(meta, **_replay(tape, packed, sites, ref))
                                   for tag, (packed, ref, meta) in refs.items()}
                case['calibration'] = {tag: dict(meta, **_replay(tape, packed, sites, ref))
                                       for tag, (packed, ref, meta) in cal.items()}
                case['samples_path'] = str(samples_dir)
                case['gates'] = mac_gate(arm, case, report['quality'])
                print(arm, case['gates'], flush=True)
                del tape
                gc.collect()
            del refs, cal
            gc.collect()
        report['status'] = 'complete'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report.update(peak_rss_bytes=_cpu_memory(), wall_s=time.monotonic()-start)
        write(args.output/'bert-layer0.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if args.component:
        return _mac_worker(args)
    command = [sys.executable, '-B', '-m', __spec__.name, '--stage', 'mac', '--output', str(args.output)]
    for key in ('assets', 'r19d_stage', 'r20b_stage'):
        command.extend(('--'+key.replace('_', '-'), str(getattr(args, key))))
    report = run_component(args.output, command, 'bert-layer0')
    arms = report.get('arms', {})
    passed = (set(arms) == set(ARMS) and report['status'] == 'complete'
              and all(all(row['gates'].values()) for row in arms.values()))
    status = 'R20E_MAC_PASS' if passed else 'R20E_BLOCKED_MAC_GATE'
    write(args.output/'mac-summary.json', dict(status=status, arms=arms, component=report))
    print(status, flush=True)
    return 0 if passed else 1


def _stage(args):
    report = read(args.mac_summary or args.output/'mac-summary.json')
    if report['status'] != 'R20E_MAC_PASS':
        raise ValueError('R20E_MAC_PASS is required before staging')
    root = args.output/'stage'
    root.mkdir()
    cases = {}
    for arm in ARMS:
        case = report['arms'][arm]
        dest = root/arm
        source = Path(case['path'])
        package = source.parent/case['package']
        shutil.copytree(source, dest/'trace')
        shutil.copytree(package, dest/case['package'])
        shutil.copytree(package.parent/'weights', dest/Path(case['package']).parent/'weights')
        shutil.copytree(case['samples_path'], dest/'samples')
        cases[arm] = {key: case[key] for key in ('boots', 'package', 'rotation_summary', 'samples')}
    shutil.copytree(args.output/'bert-layer0/exact_refs', root/'exact_refs')
    base = Path(os.environ.get('PT_RESULTS', args.output.parent))
    history = {name: read(base/name/'a800-summary.json')
               for name in ('r20b', 'r20c', 'r20d')}
    write(root/'selection.json', dict(status=report['status'], models=cases, comparison=history))


def exact_reference_metrics(real, reference):
    exact = np.asarray(reference['exact_output'], dtype=np.float64)
    mask = np.asarray(reference['attention_mask'], dtype=bool)
    real = np.asarray(real, dtype=np.float64)
    if (real.shape != (32768,) or exact.shape != (40, 128) or mask.shape != (40,)
            or not 1 <= int(mask.sum()) == reference['tokens']
            or not np.isfinite(real).all() or not np.isfinite(exact).all()):
        raise ValueError('Invalid BERT exact reference or compact output')
    ct = real.reshape(128, 256)[:40, :128]
    aligned = _alignment(ct, exact, mask)
    return dict(rel_l2_vs_exact_all_tokens=aligned['all'], rel_l2_vs_exact_active_tokens=aligned['active'],
                frozen_approx_vs_exact_rel_l2_all=reference['frozen_approx_vs_exact_rel_l2_all'])


def _summarize(runs):
    result = summarize_bert(runs)
    heldout = [runs[tag] for tag in BERT_TAGS[1:]]
    result.update(heldout_vs_exact_rel_l2_median=median(row['rel_l2_vs_exact_all_tokens'] for row in heldout),
                  heldout_vs_exact_active_rel_l2_median=median(row['rel_l2_vs_exact_active_tokens'] for row in heldout),
                  max_abs_imag=max(row['max_abs_imag'] for row in runs.values()))
    return result


def performance_gate(arm, model):
    boots, _, _, _, keys = GRAPH[arm]
    frozen = arm == BERT_PACKED_FROZEN_DIRECT
    hybrid = arm == BERT_PACKED_SOFTMAX_HYBRID2
    rows = model['runs'].values()
    summary = model['summary']
    return dict(
        boots=all(r['native_boot_instructions'] == boots for r in rows),
        keys=all(r['rotation_keys'] == keys for r in rows),
        key_generation=summary['key_generation_ms'] <= (38000 if hybrid else 50000),
        memory=summary['allocated_peak_bytes'] <= (40 if hybrid else 45)*2**30,
        online=summary['online_execution_ms']['median'] <= (2220 if frozen else 1880 if hybrid else 1800),
        tier2=summary['tier2']['passed'],
        vs_exact=summary['heldout_vs_exact_rel_l2_median'] <= (2.1e-3 if frozen else 2.0e-3),
        imaginary=summary['max_abs_imag'] <= (3.0e-4 if frozen else 2.5e-4),
    )


def stage_verdict(models):
    if set(models) != set(ARMS) or any(set(group['runs']) != set(BERT_TAGS) for group in models.values()):
        raise ValueError('All three audited four-sample Arms are required')
    return ('R20E_FULL_PASS' if all(all(performance_gate(arm, model).values()) for arm, model in models.items())
            else 'R20E_A800_COMPLETE_PARTIAL')


def _run_arm(root, runner, arm, case):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19b_bert_multitoken_eval import _eval_slots as bert_metrics
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.kernels.layout import layout_from_record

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
    for tag in BERT_TAGS:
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
               '--s2c-profile', Q50_BOOT, '--rotation-limit', str(GRAPH[arm][-1]),
               '--fixtures', ','.join(map(str, fixtures))]
    for flag, name in (('--reports', 'report.json'), ('--decodeds', 'decoded.json'), ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(d/name) for d in run_dirs)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(wall_s=wall, peak_mib=peak, runner_exit=code))
    if code not in (0, 1):
        raise ValueError(f'{arm} runner exited {code}')

    layout = layout_from_record(read(package/'interfaces/default.json')['outputs'][0]['layout'])
    if (layout.n, layout.L, layout.D, layout.stride) != (32768, 40, 128, 256):
        raise ValueError('The executable output is outside the frozen BERT layout contract')
    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag, dest, fixture in zip(BERT_TAGS, run_dirs, fixtures, strict=True):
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
        exact_ref = read(root/'stage/exact_refs'/f'{tag}.json')
        if meta['tokens'] != exact_ref['tokens']:
            raise ValueError(f'{arm}/{tag} has a mismatched exact reference')
        metrics = bert_metrics(read(fixture), decoded, layout, meta['tokens'])
        metrics.update(exact_reference_metrics(decoded['outputs'][0]['real'], exact_ref))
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
    return dict(compilation=compilation, runs=runs, process_wall_s=wall, gpu_peak_mib=peak, summary=_summarize(runs))


def _comparison(models, history):
    result = []
    for label, models_for_round in (*((k, v['models']) for k, v in history.items()), ('r20e', models)):
        for arm, model in models_for_round.items():
            if not arm.startswith('bert-layer0-'):
                continue
            runs = list(model['runs'].values())
            summary = model['summary']
            result.append(dict(round=label.upper(), arm=arm, boots=runs[0]['native_boot_instructions'],
                               keys=runs[0]['rotation_keys'], max_abs_imag=max(r['max_abs_imag'] for r in runs),
                               online_ms=summary['online_execution_ms'], tier2=summary['tier2'],
                               key_generation_ms=summary['key_generation_ms'],
                               allocated_peak_bytes=summary['allocated_peak_bytes'],
                               heldout_vs_exact_rel_l2_median=summary.get('heldout_vs_exact_rel_l2_median')))
    return result


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c

    root = args.root
    runner = args.runner or args.build_root/'runner-build/poseidon_s2c_plan_runner'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R20E_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, models={},
                  formal_security='NOT_MET', binary_rebuilds=0, native_boot_instructions=0, ciphertext_runs=0,
                  original_tolerance='NOT_EVALUATED')
    try:
        _assert_a800(root)
        if not os.access(runner, os.X_OK) or not shutil.which('hecate-opt'):
            raise ValueError('The locked hecate-opt and runner must be executable')
        selection = read(root/'stage/selection.json')
        if selection['status'] != 'R20E_MAC_PASS':
            raise ValueError('R20E_MAC_PASS is required before A800 execution')
        result['status'] = 'R20E_BLOCKED_A800'
        for arm in ARMS:
            r19c._settle_gpu(root)
            model = result['models'][arm] = _run_arm(root, runner, arm, selection['models'][arm])
            model['performance'] = performance_gate(arm, model)
            result['ciphertext_runs'] += len(model['runs'])
            result['native_boot_instructions'] += sum(row['native_boot_instructions'] for row in model['runs'].values())
        if (result['ciphertext_runs'], result['native_boot_instructions']) != (12, 196):
            raise ValueError('R20e ciphertext or native Boot evidence is incomplete')
        result.update(status=stage_verdict(result['models']),
                      original_tolerance=dict(trials=12, passed=sum(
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
    parser.add_argument('--component', choices=('bert-layer0',))
    for option in ('output', 'mac-summary', 'assets', 'r19d-stage', 'r20b-stage', 'root', 'build-root', 'runner'):
        parser.add_argument('--'+option, type=lambda value: Path(value).expanduser().resolve())
    args = parser.parse_args(argv)
    if args.stage == 'a800':
        if args.root is None or (args.runner is None and args.build_root is None):
            parser.error('A800 requires --root and the existing runner location')
        return _a800(args)
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r20e'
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

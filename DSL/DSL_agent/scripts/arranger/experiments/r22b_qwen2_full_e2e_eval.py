"""Frozen Qwen2 calibration and full-vocabulary CKKS evaluation for R22b."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import math
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges, _chunks, _relative, _softmax_overrides, _stats
from arranger.paths import RESULTS_DIR


ARM_HYBRID8 = 'qwen2-full-q50-hybrid8'
ARM_HYBRID4 = 'qwen2-full-q50-hybrid4'
ARMS = (ARM_HYBRID8, ARM_HYBRID4)
SLOTS = 32768
VOCAB_SIZE = 151936
OUTPUT_CTS = 10
VOCAB_WIDTHS = (16384,) * 9 + (4480,)
VALID_VOCAB = np.arange(SLOTS)[None, :] < np.asarray(VOCAB_WIDTHS)[:, None]
VAL20_COUNT = 20
VAL_TAGS = tuple(f'val_{i:02d}' for i in range(VAL20_COUNT))
REP4_POSITIONS = (12, 1, 10, 11)
REP4_TAGS = tuple(VAL_TAGS[i] for i in REP4_POSITIONS)
GRAPH = {ARM_HYBRID8: (45, 597, 1109, 3239, 34, 10005),
         ARM_HYBRID4: (45, 597, 1109, 2701, 109, 10005)}
COMPONENTS = ('calibrate', 'heldout', 'repack', *ARMS)


def pack_vocab_slots(logits):
    values = np.asarray(logits, dtype=np.float64)
    if values.shape != (VOCAB_SIZE,) or not np.isfinite(values).all():
        raise ValueError('Expected 151936 finite vocabulary logits')
    packed = np.zeros((OUTPUT_CTS, SLOTS))
    packed[VALID_VOCAB] = values
    return packed


def unpack_vocab_slots(slots, *, require_zero_padding=True):
    values = np.asarray(slots, dtype=np.float64)
    if values.shape != (OUTPUT_CTS, SLOTS) or not np.isfinite(values).all():
        raise ValueError('Expected ten finite, 32768-slot outputs')
    if require_zero_padding and np.any(values[~VALID_VOCAB] != 0):
        raise ValueError('Vocabulary reference occupies padding slots')
    return values[VALID_VOCAB]


def _validate_split(split):
    if (split['seed'] != 20261024 or len(split['calibration']) != 83 or len(split['heldout']) != 20):
        raise ValueError('Expected the frozen Qwen2 calibrated and held-out partition')
    n = len(split['sample_ids'])
    seen = set()
    for name in ('calibration', 'heldout', 'confirm', 'report'):
        indices = split[name]
        if (any(type(index) is not int or not 0 <= index < n for index in indices)
                or len(set(indices)) != len(indices) or seen.intersection(indices)):
            raise ValueError('Qwen2 split indices are invalid or overlapping')
        seen.update(indices)
    return split


def _samples(path, count):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('inputs_embeds', 'attention_mask', 'sel')}
    x, mask, select = (arrays[key] for key in ('inputs_embeds', 'attention_mask', 'sel'))
    if (x.shape != (count, 32, 32) or not np.isfinite(x).all()
            or mask.shape != (count, 32) or select.shape != mask.shape
            or not np.isin(mask, (0, 1)).all() or not np.isin(select, (0, 1)).all()
            or not mask.any(axis=1).all() or not np.all(select.sum(axis=1) == 1)):
        raise ValueError(f'Invalid Qwen2 masked or one-hot inputs in {path.name}')
    last = np.where(mask != 0, np.arange(32), -1).max(axis=1)
    if not np.array_equal(select.argmax(axis=1), last):
        raise ValueError(f'{path.name}: sel does not name the last valid token')
    return arrays


def _weights(path):
    with np.load(path, allow_pickle=False) as data:
        weights = {name: data[name] for name in data.files}
    if len(weights) != 97 or any(v.dtype != np.float64 or not np.isfinite(v).all() for v in weights.values()):
        raise ValueError('Expected all 97 finite float64 Qwen2 weight tensors')
    return weights


def _point_name(op, role):
    return f'{op.outputs[0]}::{role}'


def calibrate_qwen_program(program, weights, calibration_inputs, *, chunk_size: int = 32,
                           rsqrt_margin: float = 1.5, act_margin: float = 0.25,
                           score_margin: float = 0.25, inv_scale_margin: float = 1.5,
                           step_domain: tuple[float, float] = (0.012, 1.5),
                           final_domain: tuple[float, float] = (0.012, 1.5)):
    """Fit Qwen2 point functions exclusively from the supplied calibration arrays."""
    from arranger.dsl.typecheck import check
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table
    from arranger.transformer_tensor import run

    if (type(chunk_size) is not int or chunk_size <= 0
            or not all(type(x) in (int, float) and math.isfinite(x) and x > 0
                       for x in (rsqrt_margin, act_margin, score_margin, inv_scale_margin))
            or min(rsqrt_margin, inv_scale_margin) < 1
            or any(not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                   or not all(type(x) in (int, float) for x in bounds)
                   or not 0 < bounds[0] < bounds[1] < math.inf for bounds in (step_domain, final_domain))):
        raise ValueError('Invalid Qwen2 calibration bounds, margins, or chunk size')
    if (not isinstance(calibration_inputs, dict) or not calibration_inputs
            or calibration_inputs.keys() != {param.name for param in program.params}):
        raise ValueError('Expected one calibration array per program parameter')
    arrays = {key: np.asarray(values) for key, values in calibration_inputs.items()}
    if (any(v.ndim == 0 or v.dtype.kind not in 'biuf' or not np.isfinite(v).all() for v in arrays.values())
            or len({len(v) for v in arrays.values()}) != 1 or not len(next(iter(arrays.values())))):
        raise ValueError('Calibration arrays must be finite, nonempty, and aligned')

    def observe(candidate):
        ranges = _Ranges(candidate)
        for batch in _chunks(arrays, chunk_size):
            run(candidate, weights, batch, act_mode='exact', observer=ranges)
        return ranges.rows

    def bounds(ranges, op, role):
        row = ranges[_point_name(op, role)]
        return row['minimum'], row['maximum']

    nonlinear = observe(program)
    softmax = tuple(op for op in program.ops if op.kind == 'softmax')
    scores = observe(_softmax_overrides(program, {
        op.id: dict(shift=0.0, steps=0, inv_scale=1.0) for op in softmax}))
    steps = {}
    for op in softmax:
        lo, hi = bounds(scores, op, 'exp')
        if lo >= hi:
            raise ValueError(f'Degenerate Qwen2 attention scores at {op.outputs[0]}')
        steps[op.id] = max(2, math.ceil(math.log2(max(1.25*(hi-lo)/5.5, 1.0))))
    sums = observe(_softmax_overrides(program, {
        op.id: dict(shift=bounds(scores, op, 'exp')[1], steps=steps[op.id], inv_scale=1.0)
        for op in softmax}))
    updated, diagnostics = [], {}
    for op in program.ops:
        a = op.attrs
        if op.kind in ('layernorm', 'rmsnorm'):
            lo, hi = bounds(nonlinear, op, 'rsqrt')
            if not 0 < lo <= hi:
                raise ValueError(f'Invalid variance at {op.outputs[0]}')
            domain = lo/rsqrt_margin, hi*rsqrt_margin
            ratio = domain[1]/domain[0]
            small = ratio <= 50
            a = dict(a, rsqrt_domain=domain, rsqrt_method='remez' if small else 'newton',
                     rsqrt_fit='relative', rsqrt_deg=15 if small else None, rsqrt_deg0=None if small else 31,
                     rsqrt_iters=None if small else (1 if ratio <= 600 else 2), rsqrt_degrees=None, rsqrt_eps=None)
            diagnostics[_point_name(op, 'rsqrt')] = dict(observed=(lo, hi), domain=domain, ratio=ratio,
                                                         method=a['rsqrt_method'], iterations=a['rsqrt_iters'])
        elif op.kind == 'act':
            lo, hi = bounds(nonlinear, op, 'act')
            if lo >= hi:
                raise ValueError(f'Degenerate activation range at {op.outputs[0]}')
            span = hi-lo
            domain = lo-act_margin*span, hi+act_margin*span
            a = dict(a, domain=domain, method='cheb', deg=63, degrees=None, eps=None, deg0=None, iters=None, fit=None)
            diagnostics[_point_name(op, 'act')] = dict(observed=(lo, hi), domain=domain)
        elif op.kind == 'softmax':
            lo, hi = bounds(scores, op, 'exp')
            row_min, row_max = bounds(sums, op, 'inv')
            if not 0 < row_min <= row_max:
                raise ValueError(f'Degenerate Qwen2 Softmax row sums at {op.outputs[0]}')
            n = steps[op.id]
            scale, span = 2.0**-n, hi-lo
            exp_domain = ((lo-score_margin*span-hi)*scale, (hi+score_margin*span-hi)*scale)
            inv_scale = row_max*inv_scale_margin
            inv_domain = (row_min/inv_scale_margin/inv_scale, 1.0)
            a = dict(a, shift=hi, steps=n, inv_scale=inv_scale, inv_budget=None,
                     exp_method='cheb', exp_domain=exp_domain, exp_deg=11, exp_degrees=None,
                     exp_eps=None, exp_deg0=None, exp_iters=None, exp_fit=None,
                     inv_method='remez', inv_domain=inv_domain, inv_deg=31, inv_fit='relative',
                     inv_degrees=None, inv_eps=None, inv_deg0=None, inv_iters=None,
                     step_inv_method='remez', step_inv_domain=tuple(step_domain), step_inv_deg=15,
                     step_inv_fit='relative', step_inv_degrees=None, step_inv_eps=None,
                     step_inv_deg0=None, step_inv_iters=None,
                     final_inv_method='newton', final_inv_domain=tuple(final_domain), final_inv_deg0=31,
                     final_inv_iters=1, final_inv_fit='relative', final_inv_deg=None,
                     final_inv_degrees=None, final_inv_eps=None)
            diagnostics[op.outputs[0]] = dict(scores=(lo, hi), row_sums=(row_min, row_max), shift=hi, steps=n,
                                             inv_scale=inv_scale, exp_domain=exp_domain, inv_domain=inv_domain,
                                             step_domain=step_domain, final_domain=final_domain)
        updated.append(replace(op, attrs=a) if a is not op.attrs else op)
    calibrated = replace(program, ops=tuple(updated))
    checked = check(calibrated, {key: value.shape for key, value in weights.items()})
    if not checked.ok:
        raise ValueError(f'Ill-typed Qwen2 calibration result: {checked.diags}')
    return calibrated, frozen_table(calibrated), diagnostics


def _domains(program):
    domains = {}
    for op in program.ops:
        a = op.attrs
        if op.kind == 'act':
            domains[_point_name(op, 'act')] = a['domain']
        elif op.kind in ('layernorm', 'rmsnorm'):
            domains[_point_name(op, 'rsqrt')] = a['rsqrt_domain']
        elif op.kind == 'softmax':
            domains[_point_name(op, 'exp')] = a['exp_domain']
            domains[_point_name(op, 'inv')] = a['inv_domain']
            for i in range(a['steps']-1):
                domains[_point_name(op, f'step_inv[{i}]')] = a['step_inv_domain']
            domains[_point_name(op, 'final_inv')] = a['final_inv_domain']
    return domains


def _top5(values):
    return np.argsort(-values, kind='stable')[:5]


def _overlap(left, right):
    return len(set(_top5(left)).intersection(_top5(right)))


def _split(args):
    return _validate_split(read(args.model/'model_info.json')['split'])


def _freeze(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program

    _split(args)
    program = parse(args.program.read_text())
    samples = _samples(args.model/'samples/calibration.npz', 83)
    started = perf_counter()
    calibrated, table, diagnostics = calibrate_qwen_program(program, _weights(args.model/'graph/weights.npz'), samples)
    (args.output/'calibrated.ptdsl').write_text(print_program(calibrated))
    write(args.output/'frozen-approximations.json', table)
    domains = _domains(calibrated)
    write(args.output/'calibration-diagnostics.json', dict(samples=83, points=diagnostics,
                                                          domains=domains, wall_s=perf_counter()-started))
    return dict(calibration_samples=83, nonlinear_points=len(domains))


def _heldout(args):
    from arranger.dsl.parser import parse
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.transformer_tensor import run

    split = _split(args)
    inputs = _samples(args.model/'samples/heldout.npz', VAL20_COUNT)
    weights = _weights(args.model/'graph/weights.npz')
    original = parse(args.program.read_text())
    calibrated = parse((args.output/'calibrated.ptdsl').read_text())
    evaluator = _table_evaluator(read(args.output/'frozen-approximations.json'))
    domains = _domains(calibrated)
    observer = _Ranges(calibrated, domains)
    exact = run(original, weights, inputs, act_mode='exact').reshape(VAL20_COUNT, -1)
    approx = run(calibrated, weights, inputs, observer=observer, point_evaluator=evaluator).reshape(VAL20_COUNT, -1)
    if exact.shape != (VAL20_COUNT, VOCAB_SIZE) or approx.shape != exact.shape or domains.keys() != observer.rows.keys():
        raise ValueError('Held-out output or nonlinear points differ from the frozen full-model interface')
    rows = []
    for position, (a, e) in enumerate(zip(approx, exact, strict=True)):
        exact_ranks, approx_ranks = _top5(e), _top5(a)
        rows.append(dict(position=position, split_index=split['heldout'][position],
                         tokens=int(inputs['attention_mask'][position].sum()), sel_pos=int(inputs['sel'][position].argmax()),
                         exact_top1=int(exact_ranks[0]), approx_top1=int(approx_ranks[0]),
                         exact_margin=float(e[exact_ranks[0]]-e[exact_ranks[1]]),
                         approx_margin=float(a[approx_ranks[0]]-a[approx_ranks[1]]),
                         logit_relative_l2=_relative(a-e, e), top5_overlap=len(set(exact_ranks)&set(approx_ranks))))
    if tuple(rows[i]['tokens'] for i in REP4_POSITIONS) != (1, 12, 22, 32):
        raise ValueError('Representative Qwen2 prompts differ from the frozen length strata')
    write(args.output/'val20_manifest.json', rows)
    np.save(args.output/'exact_logits.npy', exact, allow_pickle=False)
    np.save(args.output/'approx_logits.npy', approx, allow_pickle=False)
    quality = dict(samples=VAL20_COUNT, top1_agreement=sum(row['exact_top1'] == row['approx_top1'] for row in rows),
                   top5_overlap=_stats([row['top5_overlap'] for row in rows]),
                   logit_relative_l2=_stats([row['logit_relative_l2'] for row in rows]),
                   violations=sum(row['out_of_domain'] for row in observer.rows.values()),
                   points={key: dict(row, domain=domains[key]) for key, row in observer.rows.items()})
    quality['gates'] = dict(domains=len(domains) == 25 and quality['violations'] == 0,
                            top1=quality['top1_agreement'] == VAL20_COUNT,
                            logits=quality['logit_relative_l2']['median'] <= 2.5e-3
                            and quality['logit_relative_l2']['max'] <= 5e-3)
    write(args.output/'plaintext-quality.json', quality)
    return quality


def _repack(args):
    from arranger.dsl.parser import parse
    from arranger.export.gpu import repack_program

    samples = _samples(args.model/'samples/calibration.npz', 83)
    started = perf_counter()
    package = repack_program((args.output/'calibrated.ptdsl').read_text(),
                             _weights(args.model/'graph/weights.npz'), read(args.output/'frozen-approximations.json'),
                             args.output/'export', scale_mode='s2c_q50p25', token_layout='multi_token',
                             boot_atten_mode='xavg_sens', boot_range_cap=.36, atten_noise_weight=.05,
                             latency_model='profile', calibration_inputs=samples)
    seconds = perf_counter()-started
    plan = read(package/'config/refresh_plan.json')
    program = parse((package/'program.ptdsl').read_text())
    pack, = [op for op in program.ops if op.kind == 'pack' and op.inputs == ('inputs_embeds',)]
    weights, = (package.parent/'weights').glob('*.npz')
    return dict(package=str(package.relative_to(args.output)), weights=str(weights.relative_to(args.output)),
                boots=plan['boots'], sumM=plan['boots']+sum(v-1 for v in plan['boot_atten_factors'].values()),
                calibration_samples=83, repack_wall_s=seconds, gap=pack.attrs['gap'], layout=pack.attrs['layout'])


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
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights',
               str(args.output/exported['weights']), '--output-dir', str(trace),
               '--s2c-lazy-rescale', '--s2c-alap-levels', '--rotation-policy', 'hybrid',
               '--rotation-min-uses', '8' if arm == ARM_HYBRID8 else '4']
    started = perf_counter()
    with (directory/'emit.log').open('x') as log:
        import subprocess

        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    emit_s = perf_counter()-started

    mlir = trace/'trace_model.mlir.gz'
    tape = _trace_instructions(mlir)
    boots = read(trace/'agent_boot_trace.json')
    sites = {int(row['agent_node']) for row in boots}
    ops = Counter(row[1] for row in tape[0])
    rotation = read(trace/'trace_rotation_summary.json')
    alap = read(trace/'s2c_alap_summary.json')
    graph = (len(sites), ops['mulcc'], ops['rescalec'], ops['rotatec'], rotation['distinct_offsets'],
             sum(row.get('atten_factor', 1) for row in boots))
    result = dict(arm=arm, graph=list(graph), expected_graph=list(GRAPH[arm]), emit_wall_s=emit_s,
                  mlir_gzip_bytes=mlir.stat().st_size, encodes=ops['encode'], rotation=rotation,
                  alap=alap, samples={})
    if graph != GRAPH[arm] or len(boots) != len(sites) or ops['bootstrapc'] != len(sites):
        result['gates'] = dict(graph=False)
        return result
    if len(tape[2]) != OUTPUT_CTS:
        raise ValueError('Qwen2 emission changed the ten-ciphertext output interface')

    heldout = _samples(args.model/'samples/heldout.npz', VAL20_COUNT)
    approx = np.load(args.output/'approx_logits.npy', mmap_mode='r', allow_pickle=False)
    program = parse((package/'program.ptdsl').read_text())
    positions = range(VAL20_COUNT) if arm == ARM_HYBRID8 else REP4_POSITIONS
    samples = directory/'samples'
    samples.mkdir()
    for i in positions:
        tag = VAL_TAGS[i]
        inputs = [row[0] for row in pack_inputs(program, [heldout[p.name][i:i+1] for p in program.params])]
        if len(inputs) != 3 or any(row.shape != (SLOTS,) for row in inputs):
            raise ValueError(f'{tag}: expected three packed Qwen2 input ciphertexts')
        expected = pack_vocab_slots(approx[i])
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
    result['gates'] = dict(graph=True, sample_count=len(result['samples']) == len(positions),
                            math=all(row['math_pass'] for row in result['samples'].values()),
                            peaks=all(row['max_boot_peak'] <= .55 and
                                      row['sites_over_0p90'] == row['sites_over_1p00'] == 0
                                      for row in result['samples'].values()))
    return result


def _mac_worker(args):
    import resource

    workers = dict(zip(COMPONENTS, (_freeze, _heldout, _repack, _emit_arm, _emit_arm), strict=True))
    result = dict(status='blocked')
    started = perf_counter()
    try:
        result.update(workers[args.component](args), status='complete')
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      wall_s=perf_counter()-started)
        write(args.output/f'{args.component}.json', result)


def _mac_gate(component, row):
    if row['status'] != 'complete' or row['exit_code'] or row['guard_peak_rss_bytes'] > 4*2**30:
        return False
    if component == 'calibrate':
        return (row['calibration_samples'], row['nonlinear_points']) == (83, 25)
    if component == 'repack':
        return (row['calibration_samples'], row['boots'], row['sumM'], row['layout'], row['gap']) == (
            83, 45, 10005, 'multi_token', 128)
    return all(row['gates'].values())


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    command = [sys.executable, '-B', '-m', __spec__.name, 'mac', '--output', str(args.output),
               '--program', str(args.program), '--model', str(args.model)]
    report = dict(status='R22B_BLOCKED_MAC_GATE', components={}, confirm_sample_reads=0, report_sample_reads=0)
    try:
        for component in COMPONENTS:
            row = run_component(args.output, command, component)
            report['components'][component] = row
            if not _mac_gate(component, row):
                report['blocked_component'] = component
                break
        else:
            stage = args.output/'staged'
            package = args.output/report['components']['repack']['package']
            shutil.copytree(package, stage/'package')
            for name in ('val20_manifest.json', 'exact_logits.npy'):
                shutil.copy2(args.output/name, stage/name)
            write(stage/'selection.json', dict(status='R22B_MAC_PASS', package='package',
                                               mac=report['components']))
            stage.rename(args.output/'stage')
            report['status'] = 'R22B_MAC_PASS'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', report)
        print(report['status'], report.get('blocked_component', ''), flush=True)
    return 0 if report['status'] == 'R22B_MAC_PASS' else 1


def score_vocab(fixture, decoded, exact):
    names = [f'output_{j}' for j in range(OUTPUT_CTS)]
    if (decoded['slots_per_output'] != SLOTS or [v['name'] for v in decoded['outputs']] != names
            or [v['name'] for v in fixture['expected_outputs']] != names):
        raise ValueError('Invalid full-vocabulary ciphertext interface')
    real = np.asarray([v['real'] for v in decoded['outputs']])
    imag = np.asarray([v['imaginary'] for v in decoded['outputs']])
    approx = np.asarray([v['values'] for v in fixture['expected_outputs']])
    real_logits = unpack_vocab_slots(real, require_zero_padding=False)
    approx_logits = unpack_vocab_slots(approx)
    unpack_vocab_slots(imag, require_zero_padding=False)
    exact = np.asarray(exact)
    if exact.shape != (VOCAB_SIZE,) or not np.isfinite(exact).all():
        raise ValueError('Invalid exact Qwen2 logits')
    error = real-approx
    real_j = float(np.max(np.abs(error)/(1e-5+1e-4*np.abs(approx))))
    imag_j = float(np.max(np.abs(imag))/1e-5)
    return dict(pred_cipher=int(real_logits.argmax()), pred_exact=int(exact.argmax()),
                pred_approx=int(approx_logits.argmax()), top5_overlap_vs_exact=_overlap(real_logits, exact),
                top5_overlap_vs_approx=_overlap(real_logits, approx_logits),
                logit_rel_l2_vs_approx=_relative(real_logits-approx_logits, approx_logits),
                logit_rel_l2_vs_exact=_relative(real_logits-exact, exact),
                full_slot_rel_l2_vs_approx=_relative(error, approx), padding_max_real=float(np.max(np.abs(real[~VALID_VOCAB]))),
                padding_max_imag=float(np.max(np.abs(imag[~VALID_VOCAB]))), max_abs_real=float(np.max(np.abs(error))),
                max_abs_imag=float(np.max(np.abs(imag))), J_real=real_j, J_imag=imag_j,
                original_tolerance_passed=max(real_j, imag_j) <= 1)


def summarize_arm(arm, runs):
    tags = VAL_TAGS if arm == ARM_HYBRID8 else REP4_TAGS
    if set(runs) != set(tags):
        raise ValueError(f'Missing frozen Qwen2 fixtures in {arm}')
    rows = [runs[tag] for tag in tags]
    shared = {(row['shared_init_ms'], row['shared_setup_ms'], row['key_generation_ms']) for row in rows}
    if len(shared) != 1:
        raise ValueError(f'{arm} did not share initialization across the batch')
    init, setup, key_ms = next(iter(shared))
    steady = rows[1:] if arm == ARM_HYBRID8 else rows
    return dict(
        samples=len(rows), exact_agreement=sum(row['pred_cipher'] == row['pred_exact'] for row in rows),
        approx_agreement=sum(row['pred_cipher'] == row['pred_approx'] for row in rows),
        **{field: _stats([row[field] for row in rows]) for field in
           ('logit_rel_l2_vs_approx', 'logit_rel_l2_vs_exact', 'full_slot_rel_l2_vs_approx',
            'top5_overlap_vs_exact', 'top5_overlap_vs_approx')},
        **{field: max(row[field] for row in rows) for field in
           ('padding_max_real', 'padding_max_imag', 'max_abs_real', 'max_abs_imag', 'allocated_peak_bytes')},
        online_execution_ms=_stats([row['online_execution_ms'] for row in steady]),
        first_online_ms=rows[0]['online_execution_ms'], key_generation_ms=key_ms, shared_init_ms=init,
        shared_setup_ms=setup, rotation_keys=rows[0]['rotation_keys'],
        native_boots=sum(row['native_boot_instructions'] for row in rows),
        original_tolerance_passed_count=sum(row['original_tolerance_passed'] for row in rows),
        formal_security='NOT_MET')


def stage_verdict(arms):
    if set(arms) != set(ARMS):
        raise ValueError('Both R22b arms must complete')
    summaries = {arm: summarize_arm(arm, record['runs']) for arm, record in arms.items()}
    for arm, record in arms.items():
        if record['compiled_boots'] != 45 or any(
                row['native_boot_instructions'] != 45 or row['host_boot_instructions'] != 0
                or row['secret_key_assisted_refresh'] is not False or not row['boot_trace_passed']
                or row['rotation_keys'] != GRAPH[arm][4] for row in record['runs'].values()):
            raise ValueError('Incomplete Qwen2 native Boot or rotation evidence')
    h8, h4 = (summaries[arm] for arm in ARMS)
    gates = {}
    for arm, s in summaries.items():
        multi = arm == ARM_HYBRID8
        approx, full, times = (s[field] for field in ('logit_rel_l2_vs_approx', 'full_slot_rel_l2_vs_approx',
                                                      'online_execution_ms'))
        gates[arm] = dict(exact=s['exact_agreement'] >= (19 if multi else 4),
                          approximate=s['approx_agreement'] >= (19 if multi else 4),
                          top5=s['top5_overlap_vs_exact']['median'] >= 4,
                          approx_logits=approx['median'] <= 5e-3 and (not multi or approx['max'] <= 2e-2),
                          exact_logits=s['logit_rel_l2_vs_exact']['median'] <= 6e-3,
                          full_slots=full['median'] <= 5e-3 and (not multi or full['max'] <= 2e-2),
                          padding=max(s['padding_max_real'], s['padding_max_imag']) <= 1e-4,
                          imaginary=s['max_abs_imag'] <= 5e-4,
                          online=times['median'] <= (9500 if multi else 8800)
                          and (times['p95'] <= 9800 if multi else times['median'] < h8['online_execution_ms']['median']),
                          memory=s['allocated_peak_bytes'] <= (36 if multi else 42)*2**30
                          and (not multi or s['allocated_peak_bytes'] < h4['allocated_peak_bytes']))
    gates[ARM_HYBRID8]['key_generation'] = (h8['rotation_keys'] < h4['rotation_keys']
                                            and h8['key_generation_ms'] < h4['key_generation_ms'])
    return dict(status=('R22B_A800_COMPLETE' if all(all(row.values()) for row in gates.values())
                        else 'R22B_A800_COMPLETE_PARTIAL'),
                gates=gates, summaries=summaries, original_tolerance_passed_count=sum(
                    s['original_tolerance_passed_count'] for s in summaries.values()), formal_security='NOT_MET')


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
    if (audit['boot_count'] != 45 or len(audit['boots']) != 45 or plan['format_version'] not in (2, 3)
            or 'waterline' in plan or not any(step['kind'] == 'release' for step in plan['execution'])
            or (len(plan['external_inputs']), len(plan['final_outputs'])) != (3, 10)):
        raise ValueError(f'{arm} RuntimePlan violates the 45-Boot and 3-input/10-output contract')
    times = dict(hecate_opt_invocations=1, hecate_compile_s=compile_s, rp_only_audit_s=audit_s,
                 total_compile_and_audit_s=perf_counter()-started, plan_bytes=plan_path.stat().st_size,
                 bundle_bytes=(bundle/'data.bin').stat().st_size, compiled_boots=audit['boot_count'])
    write(directory/'compilation.json', times)
    print(arm, times, flush=True)
    return plan_path, bundle, plan, audit, times


def _check_native(report, boot_trace, audit, moduli, keys):
    expected = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != 45
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(report['rotation_key_basis']) != keys
            or boot_trace != expected or sum(expected.values()) != 45):
        raise ValueError('GPU execution violates the locked Qwen2 native Boot audit')


def _runtime_metrics(report, operators):
    names = ('online_execution_ms', 'key_generation_ms', 'shared_init_ms', 'shared_setup_ms',
             'native_boot_instructions', 'host_boot_instructions', 'secret_key_assisted_refresh')
    return dict({key: report[key] for key in names}, operators=operators, boot_trace_passed=True,
                rotation_keys=len(report['rotation_key_basis']),
                allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'])


def _run_arm(args, package, arm, exact, manifest):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    root = args.root
    plan_path, bundle, plan, audit, comp = _compile(root, package, arm, args.hecate_opt)
    directory, assets = root/arm, root/'stage'/arm
    tags = VAL_TAGS if arm == ARM_HYBRID8 else REP4_TAGS
    dirs = []
    for tag in tags:
        dest = directory/tag
        dest.mkdir()
        fixture = read(assets/'samples'/f'{tag}.json')
        for group, ids in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[group], plan[ids], strict=True):
                row['value_id'] = value
        write(dest/'fixture.json', fixture)
        dirs.append(dest)
    keys = GRAPH[arm][4]
    command = [str(args.runner), str(plan_path), str(package/'config/operator-spec.json'),
               '--bundle', str(bundle), '--s2c-profile', Q50_BOOT, '--rotation-limit', str(keys)]
    for flag, name in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'), ('--decodeds', 'decoded.json'),
                       ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(dest/name) for dest in dirs)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0, 1):
        raise ValueError(f'{arm} shared-initialization runner exited {code}')

    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag, dest in zip(tags, dirs, strict=True):
        report = read(dest/'report.json')
        operators, boot_trace = _operator_trace(dest/'runtime-trace.csv.rank0.csv')
        _check_native(report, boot_trace, audit, moduli, keys)
        i = VAL_TAGS.index(tag)
        values = score_vocab(read(dest/'fixture.json'), read(dest/'decoded.json'), exact[i])
        values.update(_runtime_metrics(report, operators), split_index=manifest[i]['split_index'],
                      tokens=manifest[i]['tokens'])
        if (values['pred_exact'], values['pred_approx']) != (manifest[i]['exact_top1'], manifest[i]['approx_top1']):
            raise ValueError(f'{arm}/{tag} reference differs from frozen val20 manifest')
        write(dest/'metrics.json', values)
        runs[tag] = values
    print(arm, len(runs), 'decodes and', 45*len(runs), 'audited native Boots', flush=True)
    return dict(runs=runs, compiled_boots=45, compilation=comp, process_wall_s=wall, gpu_peak_mib=peak)


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R22B_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, profile=Q50_BOOT,
                  arms={}, binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  formal_security='NOT_MET', confirm_sample_reads=0, report_sample_reads=0)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt, os.X_OK) or not os.access(args.runner, os.X_OK):
            raise ValueError('Locked A800 executables must be available')
        stage = root/'stage'
        selected = read(stage/'selection.json')
        if selected['status'] != 'R22B_MAC_PASS':
            raise ValueError('R22B_MAC_PASS is required before A800 compilation')
        package = stage/selected['package']
        exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
        manifest = read(stage/'val20_manifest.json')
        if exact.shape != (20, VOCAB_SIZE) or [r['position'] for r in manifest] != list(range(20)):
            raise ValueError('Missing frozen 20-prompt exact references')
        result['status'] = 'R22B_BLOCKED_A800_EXECUTION'
        for arm in ARMS:
            r19c._settle_gpu(root)
            result['arms'][arm] = _run_arm(args, package, arm, exact, manifest)
        result.update(stage_verdict(result['arms']), samples=24, native_boots=1080)
        result['history'] = dict(qwen2_token=dict(mulcc=38752, rotatec=92303))
        for arm, s in result['summaries'].items():
            result['history'][arm] = dict(boots=45, mulcc=597, rotatec=GRAPH[arm][3], keys=s['rotation_keys'],
                                           online_ms=s['online_execution_ms']['median'],
                                           exact_agreement=s['exact_agreement'], samples=s['samples'])
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def verify_a800(output):
    """Recompute vocabulary accuracy, error, and gates from retrieved raw evidence."""
    root = Path(output)
    stage, evidence = root/'stage', root/'a800-evidence'
    result = read(root/'a800-summary.json')
    package = stage/read(stage/'selection.json')['package']
    moduli = read(package/'config/moduli.json')
    exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
    manifest = read(stage/'val20_manifest.json')
    arms, lines = {}, []
    for arm in ARMS:
        path = evidence/arm
        audit = read(path/'compiled/runtime-plan-only-audit.json')
        plan_file, = (path/'compiled').glob('*.runtime-plan.json')
        plan = read(plan_file)
        seen = Counter((str(row['ordinal']), str(row['output'])) for row in plan['execution'] if row.get('op') == 'boot')
        if seen != Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots']):
            raise ValueError(f'{arm} compiled Boot identities differ from audit')
        runs = {}
        for tag in (VAL_TAGS if arm == ARM_HYBRID8 else REP4_TAGS):
            sample = path/tag
            report = read(sample/'report.json')
            boots, operators = Counter(), {}
            with (sample/'runtime-trace.csv.rank0.csv').open() as events:
                for row in csv.DictReader(events):
                    if row['event'] != 'compute':
                        continue
                    name = row['op']
                    tally = operators.setdefault(name, dict(count=0, submission_ns=0))
                    tally['count'] += 1
                    tally['submission_ns'] += int(row['duration_ns'])
                    if name == 'Boot':
                        boots[(row['ordinal'], row['id'])] += 1
            _check_native(report, boots, audit, moduli, GRAPH[arm][4])
            i = VAL_TAGS.index(tag)
            values = score_vocab(read(stage/arm/'samples'/f'{tag}.json'), read(sample/'decoded.json'), exact[i])
            values.update(_runtime_metrics(report, operators), split_index=manifest[i]['split_index'],
                          tokens=manifest[i]['tokens'])
            recorded = result['arms'][arm]['runs'][tag]
            for key, value in values.items():
                equal = (math.isclose(value, recorded[key], rel_tol=1e-12, abs_tol=1e-14)
                         if type(value) is float else value == recorded[key])
                if not equal:
                    raise ValueError(f'{arm}/{tag} mismatch in recomputed {key}')
            runs[tag] = values
        arms[arm] = dict(runs=runs, compiled_boots=audit['boot_count'])
        lines.append(f'{arm}: {len(runs)} decodes and {45*len(runs)} native Boot events passed')
    verified = stage_verdict(arms)
    if any(verified[key] != result[key] for key in ('status', 'gates', 'original_tolerance_passed_count', 'formal_security')):
        raise ValueError('Independent A800 acceptance differs from the recorded verdict')
    (root/'a800-verification.log').write_text('\n'.join((*lines, verified['status']))+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac, a800 = commands.add_parser('mac'), commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for option in ('output', 'program', 'model'):
        mac.add_argument('--'+option, type=absolute, required=option != 'output')
    mac.add_argument('--component', choices=COMPONENTS)
    for option in ('root', 'hecate-opt', 'runner'):
        a800.add_argument('--'+option, type=absolute, required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('R22b offline workers require the Mac RSS guard')
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r22b'
    args.output.mkdir(parents=True, exist_ok=True)
    return _mac_worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

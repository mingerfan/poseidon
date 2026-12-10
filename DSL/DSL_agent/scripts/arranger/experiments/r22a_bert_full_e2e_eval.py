"""Calibrate, export, and evaluate full BERT-tiny under the frozen R22a split."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
from time import perf_counter

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.paths import RESULTS_DIR


ARM_DIRECT = 'bert-full-q50-direct'
ARM_HYBRID4 = 'bert-full-q50-hybrid4'
ARMS = (ARM_DIRECT, ARM_HYBRID4)
PILOT_TAGS = ('cal_0', 'heldout_short', 'heldout_mid', 'heldout_long')
PILOT_IDENTITIES = ((2, 'train:59157', 8), (1001, 'train:14296', 9),
                    (1000, 'train:32447', 22), (1018, 'train:32470', 28))
VAL32_COUNT = 32
VAL_TAGS = tuple(f'val_{i:02d}' for i in range(VAL32_COUNT))
GRAPH = {ARM_DIRECT: (29, 231, 434, 997, 78, 465), ARM_HYBRID4: (29, 231, 434, 1103, 55, 465)}
SLOTS = 32768
COMPONENTS = ('calibrate', 'heldout', 'repack', *ARMS)
SOFTMAX_POINTS = ('exp', 'inv', 'step_inv[0]', 'final_inv')


def _point_name(op, role):
    return f'{op.outputs[0]}::{role}'


class _Ranges:
    """Accumulate plain tensor observations by operator identity and role."""

    def __init__(self, program, domains=None):
        self.ops = {op.id: op for op in program.ops}
        self.domains = domains
        self.rows = {}

    def __call__(self, _name, _values, _config):
        pass

    def sample_event(self, op_id, role, values, mask):
        key = _point_name(self.ops[op_id], role)
        if self.domains is not None and key not in self.domains:
            raise ValueError(f'Unexpected held-out nonlinear point {key}')
        values = values if mask is None else values[mask]
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f'Empty or nonfinite observation at {key}')
        lo, hi = float(values.min()), float(values.max())
        row = self.rows.setdefault(key, dict(minimum=lo, maximum=hi, out_of_domain=0))
        row['minimum'], row['maximum'] = min(row['minimum'], lo), max(row['maximum'], hi)
        if self.domains is not None:
            low, high = self.domains[key]
            row['out_of_domain'] += int(np.count_nonzero((values < low) | (values > high)))


def _chunks(arrays, size):
    n = len(next(iter(arrays.values())))
    for start in range(0, n, size):
        yield {key: value[start:start + size] for key, value in arrays.items()}


def _softmax_overrides(program, updates):
    return replace(program, ops=tuple(replace(op, attrs=dict(op.attrs, **updates[op.id]))
                                      if op.kind == 'softmax' else op for op in program.ops))


def calibrate_full_transformer_program(
    program,
    weights,
    calibration_inputs,
    *,
    chunk_size: int = 100,
    rsqrt_margin: float = 1.5,
    act_margin: float = 0.25,
    score_margin: float = 0.25,
    inv_scale_margin: float = 1.5,
    step_domain: tuple[float, float] = (0.012, 1.35),
    final_domain: tuple[float, float] = (0.012, 1.35),
):
    """Fit the frozen nonlinear approximations using only supplied calibration inputs."""
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table
    from arranger.transformer_tensor import run

    if (type(chunk_size) is not int or chunk_size <= 0
            or not all(type(x) in (int, float) and math.isfinite(x) and x > 0
                       for x in (rsqrt_margin, act_margin, score_margin, inv_scale_margin))
            or min(rsqrt_margin, inv_scale_margin) < 1
            or any(not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                   or not all(type(x) in (int, float) for x in bounds)
                   or not 0 < bounds[0] < bounds[1] < math.inf for bounds in (step_domain, final_domain))):
        raise ValueError('Invalid calibration bounds, margins, or chunk size')
    if (not isinstance(calibration_inputs, dict) or not calibration_inputs
            or calibration_inputs.keys() != {param.name for param in program.params}):
        raise ValueError('Expected a finite array for each calibration input')
    arrays = {key: np.asarray(value) for key, value in calibration_inputs.items()}
    if (any(value.ndim == 0 or value.dtype.kind not in 'biuf' or not np.isfinite(value).all()
            for value in arrays.values()) or len({len(value) for value in arrays.values()}) != 1
            or not len(next(iter(arrays.values())))):
        raise ValueError('Expected nonempty, finite, aligned calibration arrays')

    def observe(candidate):
        ranges = _Ranges(candidate)
        for batch in _chunks(arrays, chunk_size):
            run(candidate, weights, batch, act_mode='exact', observer=ranges)
        return ranges.rows

    def bounds(rows, op, role):
        row = rows[_point_name(op, role)]
        return row['minimum'], row['maximum']

    nonlinear = observe(program)
    softmax = tuple(op for op in program.ops if op.kind == 'softmax')
    scores = observe(_softmax_overrides(program, {
        op.id: dict(shift=0.0, steps=0, inv_scale=1.0) for op in softmax}))
    sums = observe(_softmax_overrides(program, {
        op.id: dict(shift=bounds(scores, op, 'exp')[1], steps=2, inv_scale=1.0) for op in softmax}))
    updated, diagnostics = [], {}
    for op in program.ops:
        a = op.attrs
        if op.kind in ('layernorm', 'rmsnorm'):
            lo, hi = bounds(nonlinear, op, 'rsqrt')
            if not 0 < lo <= hi:
                raise ValueError(f'Invalid variance at {op.outputs[0]}')
            domain = lo/rsqrt_margin, hi*rsqrt_margin
            a = dict(a, rsqrt_domain=domain)
            diagnostics[_point_name(op, 'rsqrt')] = dict(observed=(lo, hi), domain=domain)
        elif op.kind == 'act':
            lo, hi = bounds(nonlinear, op, 'act')
            if lo >= hi:
                raise ValueError(f'Degenerate activation range at {op.outputs[0]}')
            span = hi - lo
            domain = lo-act_margin*span, hi+act_margin*span
            a = dict(a, domain=domain)
            diagnostics[_point_name(op, 'act')] = dict(observed=(lo, hi), domain=domain)
        elif op.kind == 'softmax':
            lo, hi = bounds(scores, op, 'exp')
            row_min, row_max = bounds(sums, op, 'inv')
            if hi <= lo or not 0 < row_min <= row_max:
                raise ValueError(f'Degenerate Softmax calibration at {op.outputs[0]}')
            span = hi-lo
            exp_domain = ((lo - score_margin*span - hi)*.25, (hi + score_margin*span - hi)*.25)
            inv_scale = row_max*inv_scale_margin
            inv_domain = (row_min/inv_scale_margin/inv_scale, 1.0)
            a = dict(a, shift=hi, steps=2, inv_scale=inv_scale,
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
            diagnostics[op.outputs[0]] = dict(scores=(lo, hi), row_sums=(row_min, row_max),
                                             shift=hi, inv_scale=inv_scale, exp_domain=exp_domain,
                                             inv_domain=inv_domain, step_domain=step_domain, final_domain=final_domain)
        updated.append(replace(op, attrs=a) if a is not op.attrs else op)
    calibrated = replace(program, ops=tuple(updated))
    return calibrated, frozen_table(calibrated), diagnostics


def _partition(args):
    from arranger.experiments.r16a_a800_bert_pilot import _partition as validate

    return validate(args.calibration_dir)


def _read_samples(path):
    with np.load(path, allow_pickle=False) as archive:
        embeds, mask, labels = (archive[key] for key in ('inputs_embeds', 'attention_mask', 'labels'))
    if (embeds.shape != (1000, 40, 128) or not np.isfinite(embeds).all() or mask.shape != (1000, 40)
            or not np.isin(mask, (0, 1)).all() or np.any(mask.sum(axis=1) == 0)
            or labels.shape != (1000,) or not np.isin(labels, (0, 1)).all()):
        raise ValueError(f'Invalid frozen split payload in {path.name}')
    return dict(inputs_embeds=embeds, attention_mask=mask), labels


def _weights(path):
    with np.load(path, allow_pickle=False) as archive:
        if len(archive.files) != 57:
            raise ValueError('Expected all 57 frozen BERT-tiny weight tensors')
        weights = {name: archive[name] for name in archive.files}
    if any(value.dtype != np.float64 or not np.isfinite(value).all() for value in weights.values()):
        raise ValueError('Expected finite float64 frozen weights')
    return weights


def _take(rows, indices):
    return {name: array[indices] for name, array in rows.items()}


def _metadata(position, inputs, labels, partition, *, heldout):
    if type(position) is not int or not 0 <= position < 1000:
        raise ValueError('Sample position is outside the authorized split')
    index = position + (1000 if heldout else 0)
    return dict(position=position, index=index, sample_id=partition['sample_ids'][index],
                tokens=int(inputs['attention_mask'][position].sum()), label=int(labels[position]))


def _stats(values):
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)), max=float(max(values)))


def _relative(delta, reference):
    norm = float(np.linalg.norm(reference))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('Relative L2 requires a finite nonzero reference')
    return float(np.linalg.norm(delta)/norm)


def _domains(program):
    domains = {}
    for op in program.ops:
        a = op.attrs
        if op.kind == 'act':
            domains[_point_name(op, 'act')] = a['domain']
        elif op.kind in ('layernorm', 'rmsnorm'):
            domains[_point_name(op, 'rsqrt')] = a['rsqrt_domain']
        elif op.kind == 'softmax':
            for role in SOFTMAX_POINTS:
                prefix = role.split('[', 1)[0]
                domains[_point_name(op, role)] = a[prefix+'_domain']
    return domains


def _freeze(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program

    _partition(args)
    samples, _ = _read_samples(args.calibration_dir/'calibration.npz')
    program = parse(read(args.candidate)['source'])
    started = perf_counter()
    calibrated, table, ranges = calibrate_full_transformer_program(program, _weights(args.weights), samples)
    (args.output/'calibrated.ptdsl').write_text(print_program(calibrated))
    write(args.output/'frozen-approximations.json', table)
    write(args.output/'calibration-diagnostics.json', dict(samples=1000, source='sst2-native-v1:calibration',
                                                          points=ranges, wall_s=perf_counter()-started))
    return dict(calibration_samples=1000, domains=len(_domains(calibrated)))


def _heldout(args):
    from arranger.dsl.parser import parse
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.transformer_tensor import run

    partition = _partition(args)
    inputs, labels = _read_samples(args.heldout)
    weights = _weights(args.weights)
    original = parse(read(args.candidate)['source'])
    program = parse((args.output/'calibrated.ptdsl').read_text())
    point = _table_evaluator(read(args.output/'frozen-approximations.json'))
    domains = _domains(program)
    observer = _Ranges(program, domains)
    exact, approx = [], []
    for batch in _chunks(inputs, 100):
        exact.append(run(original, weights, batch, act_mode='exact'))
        approx.append(run(program, weights, batch, observer=observer, point_evaluator=point))
    exact, approx = np.concatenate(exact), np.concatenate(approx)
    if exact.shape != (1000, 2) or approx.shape != exact.shape or len(domains) != 16 or observer.rows.keys() != domains.keys():
        raise ValueError('Full BERT did not produce two logits and all 16 nonlinear observations')
    exact_preds, approx_preds = exact.argmax(axis=1), approx.argmax(axis=1)
    errors = [_relative(a-b, b) for a, b in zip(approx, exact, strict=True)]
    val32 = []
    for i in range(VAL32_COUNT):
        val32.append(dict(_metadata(i, inputs, labels, partition, heldout=True), pred_exact=int(exact_preds[i]),
                          pred_approx=int(approx_preds[i]), exact_logits=exact[i].tolist(),
                          approx_logits=approx[i].tolist(), logit_relative_l2=errors[i],
                          exact_gap=float(abs(exact[i, 0]-exact[i, 1])),
                          approx_gap=float(abs(approx[i, 0]-approx[i, 1]))))
    write(args.output/'val32_manifest.json', [
        {key: row[key] for key in ('position', 'index', 'sample_id', 'tokens', 'label')} for row in val32])
    result = dict(samples=1000, exact_top1=int(np.count_nonzero(exact_preds == labels)),
                  approx_top1=int(np.count_nonzero(approx_preds == labels)),
                  exact_approx_agreement=int(np.count_nonzero(exact_preds == approx_preds)),
                  logit_relative_l2=_stats(errors),
                  points={name: dict(row, domain=domains[name]) for name, row in observer.rows.items()},
                  violations=sum(row['out_of_domain'] for row in observer.rows.values()),
                  val32_exact_top1=int(np.count_nonzero(exact_preds[:32] == labels[:32])),
                  val32_approx_top1=int(np.count_nonzero(approx_preds[:32] == labels[:32])),
                  val32_agreement=int(np.count_nonzero(exact_preds[:32] == approx_preds[:32])),
                  val32_logit_relative_l2=_stats(errors[:32]),
                  val32_min_exact_gap=min(row['exact_gap'] for row in val32),
                  val32_min_approx_gap=min(row['approx_gap'] for row in val32), val32=val32)
    result['gates'] = dict(domains=result['violations'] == 0, agreement=result['exact_approx_agreement'] >= 995,
                           accuracy=result['approx_top1'] >= 915, val32=result['val32_agreement'] == 32
                           and result['val32_logit_relative_l2']['median'] <= 2e-3)
    write(args.output/'plaintext-quality.json', result)
    return result


def _repack(args):
    from arranger.experiments.r18a_bert_accuracy_keys_eval import select_stratified_calibration
    from arranger.export.gpu import repack_program

    partition = _partition(args)
    arrays, _ = _read_samples(args.calibration_dir/'calibration.npz')
    selected = select_stratified_calibration(np.asarray(partition['calibration']), arrays['attention_mask'], per_tier=24)
    calibration = _take(arrays, selected)
    del arrays
    started = perf_counter()
    package = repack_program((args.output/'calibrated.ptdsl').read_text(), _weights(args.weights),
                             read(args.output/'frozen-approximations.json'), args.output/'export',
                             scale_mode='s2c_q50p25', token_layout='multi_token', boot_atten_mode='xavg_sens',
                             boot_range_cap=.36, atten_noise_weight=.05, latency_model='profile',
                             calibration_inputs=calibration)
    elapsed = perf_counter()-started
    plan = read(package/'config/refresh_plan.json')
    config = read(package/'config/model.json')
    weights_path, = (package.parent/'weights').glob('*.npz')
    factors = plan['boot_atten_factors']
    return dict(package=str(package.relative_to(args.output)), weights=str(weights_path.relative_to(args.output)),
                model=config['name'], boots=plan['boots'], calibration_positions=selected, repack_wall_s=elapsed,
                sumM=plan['boots']+sum(value-1 for value in factors.values()),
                boot_atten_factors=factors, boot_xavg_p=plan['boot_xavg_p'])


def _pilot_inputs(args, partition, heldout, heldout_labels, original, program, weights, point):
    from arranger.transformer_tensor import run

    calibration, cal_labels = _read_samples(args.calibration_dir/'calibration.npz')
    for name, (index, sample_id, tokens) in zip(PILOT_TAGS, PILOT_IDENTITIES, strict=True):
        is_heldout = index >= 1000
        position = index-1000 if is_heldout else index
        rows, labels = (heldout, heldout_labels) if is_heldout else (calibration, cal_labels)
        meta = _metadata(position, rows, labels, partition, heldout=is_heldout)
        if (meta['index'], meta['sample_id'], meta['tokens']) != (index, sample_id, tokens):
            raise ValueError(f'{name} disagrees with the frozen cross-round identity')
        inputs = _take(rows, slice(position, position+1))
        yield name, inputs, dict(meta, exact_logits=run(original, weights, inputs, act_mode='exact')[0].tolist(),
                                 approx_logits=run(program, weights, inputs, point_evaluator=point)[0].tolist())


def _emit_arm(args):
    import subprocess
    from arranger.dsl.parser import parse
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.lower import pack_inputs

    arm = args.component
    exported = read(args.output/'repack.json')
    package = args.output/exported['package']
    backed_weights = args.output/exported['weights']
    directory = args.output/'staged'/arm
    directory.mkdir(parents=True)
    trace = directory/'trace'
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(backed_weights),
               '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels']
    command.extend(('--rotation-policy', 'direct') if arm == ARM_DIRECT
                   else ('--rotation-policy', 'hybrid', '--rotation-min-uses', '4'))
    started = perf_counter()
    with (directory/'emit.log').open('x') as log:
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
    report = dict(arm=arm, graph=list(graph), expected_graph=list(GRAPH[arm]), emit_wall_s=emit_s,
                  mlir_gzip_bytes=mlir.stat().st_size, rotation=rotation, alap=alap, samples={})
    if graph != GRAPH[arm] or len(boots) != len(sites) or ops['bootstrapc'] != len(sites):
        report['gates'] = dict(graph=False)
        return report

    heldout, labels = _read_samples(args.heldout)
    repacked = parse((package/'program.ptdsl').read_text())
    if arm == ARM_DIRECT:
        refs = read(args.output/'plaintext-quality.json')['val32']
        rows = ((tag, _take(heldout, slice(ref['position'], ref['position']+1)), ref)
                for tag, ref in zip(VAL_TAGS, refs, strict=True))
    else:
        original = parse(read(args.candidate)['source'])
        program = parse((args.output/'calibrated.ptdsl').read_text())
        point = _table_evaluator(read(args.output/'frozen-approximations.json'))
        rows = _pilot_inputs(args, _partition(args), heldout, labels, original, program, _weights(args.weights), point)
    references_dir, samples_dir = directory/'exact_refs', directory/'samples'
    references_dir.mkdir()
    samples_dir.mkdir()
    for tag, inputs, ref in rows:
        packed = [row[0] for row in pack_inputs(repacked, [inputs[p.name] for p in repacked.params])]
        if len(packed) != 2 or any(row.shape != (SLOTS,) for row in packed):
            raise ValueError(f'{tag}: expected two 32768-slot ciphertext inputs')
        approximation = np.zeros((1, SLOTS))
        approximation[0, :2] = ref['approx_logits']
        exact = np.asarray(ref['exact_logits'])
        if exact.shape != (2,) or not np.isfinite(approximation).all() or not np.isfinite(exact).all():
            raise ValueError(f'{tag}: expected finite exact and approximate logits')
        decoded, peaks = _replay_trace(tape, packed)
        if decoded.shape != approximation.shape or not np.isfinite(decoded).all() or peaks.keys() != sites:
            raise ValueError(f'{tag}: independent ideal replay changed the output or Boot interface')
        error = np.abs(decoded-approximation)
        metrics = dict(max_math_error=float(error.max()), math_pass=bool(
            np.all(error <= 1e-12+1e-12*np.abs(approximation))),
            max_boot_peak=max(peaks.values()), sites_over_0p90=sum(value > .9 for value in peaks.values()),
            sites_over_1p00=sum(value > 1. for value in peaks.values()))
        write(samples_dir/f'{tag}.json', dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
              inputs=[dict(name=f'input_{i}', values=array.tolist()) for i, array in enumerate(packed)],
              expected_outputs=[dict(name='output_0', values=approximation[0].tolist())]))
        write(references_dir/f'{tag}.json', ref)
        report['samples'][tag] = metrics
    report['gates'] = dict(graph=True, sample_count=set(report['samples']) == set(
        VAL_TAGS if arm == ARM_DIRECT else PILOT_TAGS),
        math=all(row['math_pass'] for row in report['samples'].values()),
        peaks=all(row['max_boot_peak'] <= .65 and row['sites_over_0p90'] == row['sites_over_1p00'] == 0
                  for row in report['samples'].values()))
    return report


def _mac_worker(args):
    import resource

    workers = dict(zip(COMPONENTS, (_freeze, _heldout, _repack, _emit_arm, _emit_arm), strict=True))
    report = dict(status='blocked')
    started = perf_counter()
    try:
        report.update(workers[args.component](args), status='complete')
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      wall_s=perf_counter()-started)
        destination = args.output/f'{args.component}.json'
        write(destination, report)


def mac_gate(component, report):
    if report['status'] != 'complete' or report['exit_code'] or report['guard_peak_rss_bytes'] > 4*2**30:
        return False
    if component == 'calibrate':
        return (report['calibration_samples'], report['domains']) == (1000, 16) and report['guard_peak_rss_bytes'] < 600_000_000
    if component == 'repack':
        return report['boots'] == 29 and report['sumM'] == 465 and len(report['calibration_positions']) == 72
    return all(report['gates'].values())


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    command = [sys.executable, '-B', '-m', __spec__.name, 'mac']
    for key in ('output', 'results', 'weights'):
        command.extend(('--'+key, str(getattr(args, key))))
    report = dict(status='R22A_BLOCKED_MAC_GATE', components={}, confirm_sample_reads=0, report_sample_reads=0)
    try:
        for component in COMPONENTS:
            evidence = run_component(args.output, command, component)
            report['components'][component] = evidence
            if not mac_gate(component, evidence):
                report['blocked_component'] = component
                break
        else:
            exported = report['components']['repack']
            directory = args.output/'staged'
            package = args.output/exported['package']
            shutil.copytree(package, directory/'package')
            shutil.copy2(args.output/'val32_manifest.json', directory/'val32_manifest.json')
            previous = read(args.results/'r21a/a800-summary.json')['models']['bert-layer0-r21a-release-nodump']
            write(directory/'selection.json', dict(status='R22A_MAC_PASS', package='package',
                  mac=report['components'], r21a=dict(boots=14, keys=78,
                                                     online_ms=previous['summary']['online_execution_ms']['median'])))
            directory.rename(args.output/'stage')
            report['status'] = 'R22A_MAC_PASS'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', report)
        print(report['status'], report.get('blocked_component', ''), flush=True)
    return 0 if report['status'] == 'R22A_MAC_PASS' else 1


def classify_logits(fixture, decoded, reference):
    expected, = fixture['expected_outputs']
    row, = decoded['outputs']
    if (expected['name'] != 'output_0' or row['name'] != expected['name'] or decoded['slots_per_output'] != SLOTS):
        raise ValueError('Unexpected BERT ciphertext output')
    real, imag, approx = (np.asarray(values, dtype=np.float64) for values in
                          (row['real'], row['imaginary'], expected['values']))
    exact = np.asarray(reference['exact_logits'], dtype=np.float64)
    if (any(a.shape != (SLOTS,) or not np.isfinite(a).all() for a in (real, imag, approx))
            or np.any(approx[2:] != 0.0) or exact.shape != (2,) or not np.isfinite(exact).all()
            or reference['label'] not in (0, 1)):
        raise ValueError('BERT logits, label, or padding violate the frozen interface')
    residual = real-approx
    real_j = float(np.max(np.abs(residual)/(1e-5+1e-4*np.abs(approx))))
    imaginary_j = float(np.max(np.abs(imag))/1e-5)
    return dict(pred_cipher=int(real[:2].argmax()), pred_approx=int(approx[:2].argmax()), pred_exact=int(exact.argmax()),
                label=reference['label'], logit_rel_l2_vs_approx=_relative(residual[:2], approx[:2]),
                logit_rel_l2_vs_exact=_relative(real[:2]-exact, exact),
                full_slot_rel_l2_vs_approx=_relative(residual, approx),
                padding_max_real=float(np.max(np.abs(real[2:]))), padding_max_imag=float(np.max(np.abs(imag[2:]))),
                max_abs_real=float(np.max(np.abs(residual))), max_abs_imag=float(np.max(np.abs(imag))),
                J_real=real_j, J_imag=imaginary_j, original_tolerance_passed=max(real_j, imaginary_j) <= 1)


def summarize_arm(arm, runs):
    tags = VAL_TAGS if arm == ARM_DIRECT else PILOT_TAGS
    if set(runs) != set(tags):
        raise ValueError(f'Missing R22a fixtures in {arm}')
    rows = [runs[tag] for tag in tags]
    heldout = rows if arm == ARM_DIRECT else rows[1:]
    shared = {(row['shared_init_ms'], row['shared_setup_ms'], row['key_generation_ms']) for row in rows}
    if len(shared) != 1:
        raise ValueError(f'Shared initialization is inconsistent for {arm}')
    init, setup, keys = next(iter(shared))
    return dict(
        samples=len(rows), top1=sum(row['pred_cipher'] == row['label'] for row in rows),
        exact_top1=sum(row['pred_exact'] == row['label'] for row in rows),
        approx_top1=sum(row['pred_approx'] == row['label'] for row in rows),
        exact_agreement=sum(row['pred_cipher'] == row['pred_exact'] for row in rows),
        approx_agreement=sum(row['pred_cipher'] == row['pred_approx'] for row in rows),
        **{field: _stats([row[field] for row in heldout]) for field in
           ('logit_rel_l2_vs_approx', 'logit_rel_l2_vs_exact', 'full_slot_rel_l2_vs_approx')},
        **{field: max(row[field] for row in rows) for field in
           ('padding_max_real', 'padding_max_imag', 'max_abs_real', 'max_abs_imag', 'allocated_peak_bytes')},
        online_execution_ms=_stats([row['online_execution_ms'] for row in
                                    (rows[1:] if arm == ARM_DIRECT else rows)]),
        first_online_ms=rows[0]['online_execution_ms'], shared_init_ms=init, shared_setup_ms=setup,
        key_generation_ms=keys, rotation_keys=rows[0]['rotation_keys'],
        native_boots=sum(row['native_boot_instructions'] for row in rows),
        original_tolerance_passed_count=sum(row['original_tolerance_passed'] for row in rows),
        formal_security='NOT_MET')


def stage_verdict(arms):
    if set(arms) != set(ARMS):
        raise ValueError('Both R22a arms are required')
    direct, hybrid = (arms[arm] for arm in ARMS)
    summaries = {arm: summarize_arm(arm, arms[arm]['runs']) for arm in ARMS}
    ds, hs = (summaries[arm] for arm in ARMS)
    for arm, payload in zip(ARMS, (direct, hybrid), strict=True):
        if payload['compiled_boots'] != 29 or any(
                row['native_boot_instructions'] != 29 or row['host_boot_instructions'] != 0
                or row['secret_key_assisted_refresh'] is not False or not row['boot_trace_passed']
                or row['rotation_keys'] != GRAPH[arm][4] for row in payload['runs'].values()):
            raise ValueError('Incomplete R22a native Boot or rotation evidence')
    gates = {}
    for arm, summary in summaries.items():
        is_direct = arm == ARM_DIRECT
        approx = summary['logit_rel_l2_vs_approx']
        full = summary['full_slot_rel_l2_vs_approx']
        gates[arm] = dict(
            sst2_top1=summary['top1'] >= 30 if is_direct else True,
            exact=summary['exact_agreement'] >= 31 if is_direct else summary['exact_agreement'] == 4,
            approximate=summary['approx_agreement'] >= 31 if is_direct else summary['approx_agreement'] == 4,
            approx_logits=approx['median'] <= 5e-3 and (not is_direct or approx['max'] <= 2e-2),
            exact_logits=summary['logit_rel_l2_vs_exact']['median'] <= 6e-3,
            full_slots=full['median'] <= 5e-3 and (not is_direct or full['max'] <= 2e-2),
            padding=max(summary['padding_max_real'], summary['padding_max_imag']) <= 1e-5,
            imaginary=summary['max_abs_imag'] <= 5e-4,
            online=summary['online_execution_ms']['median'] <= (4200 if is_direct else 4350)
                   and (not is_direct or summary['online_execution_ms']['p95'] <= 4300),
            memory=(summary['allocated_peak_bytes'] <= 45*2**30 if is_direct else
                    summary['allocated_peak_bytes'] < ds['allocated_peak_bytes']))
    gates[ARM_HYBRID4]['key_generation'] = hs['rotation_keys'] < ds['rotation_keys'] and hs['key_generation_ms'] < ds['key_generation_ms']
    return dict(status=('R22A_A800_COMPLETE' if all(all(row.values()) for row in gates.values())
                        else 'R22A_A800_COMPLETE_PARTIAL'),
                gates=gates, summaries=summaries, original_tolerance_passed_count=sum(
                    row['original_tolerance_passed_count'] for row in summaries.values()), formal_security='NOT_MET')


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
    audit_started = perf_counter()
    audit = audit_compile_runtime_plan_only(trace, compiled, package,
                                             audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-audit_started
    plan_path, = list(compiled.glob('*.runtime-plan.json'))
    bundle, = list(compiled.glob('*.bundle'))
    plan = read(plan_path)
    if (audit['boot_count'] != 29 or len(audit['boots']) != 29
            or plan['format_version'] not in (2, 3) or 'waterline' in plan
            or not any(step['kind'] == 'release' for step in plan['execution'])):
        raise ValueError(f'{arm} compiled plan changed the 29-site eager memory-reuse contract')
    metrics = dict(hecate_opt_invocations=1, hecate_compile_s=compile_s, rp_only_audit_s=audit_s,
                   total_compile_and_audit_s=perf_counter()-started, plan_bytes=plan_path.stat().st_size,
                   bundle_bytes=(bundle/'data.bin').stat().st_size, compiled_boots=audit['boot_count'])
    write(directory/'compilation.json', metrics)
    print(arm, metrics, flush=True)
    return plan_path, bundle, plan, audit, metrics


def _check_native(report, trace_boots, audit, moduli, keys):
    expected = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != 29
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(report['rotation_key_basis']) != keys
            or trace_boots != expected or sum(expected.values()) != 29):
        raise ValueError('Native execution differs from the locked 29-site CKKS plan')


def _run_arm(root, arm, compiler, runner, package):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    plan_path, bundle, plan, audit, compilation = _compile(root, package, arm, compiler)
    directory, assets = root/arm, root/'stage'/arm
    tags = VAL_TAGS if arm == ARM_DIRECT else PILOT_TAGS
    run_dirs = []
    for tag in tags:
        dest = directory/tag
        dest.mkdir()
        fixture = read(assets/'samples'/f'{tag}.json')
        for group, ids in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
            for row, value in zip(fixture[group], plan[ids], strict=True):
                row['value_id'] = value
        write(dest/'fixture.json', fixture)
        run_dirs.append(dest)
    keys = GRAPH[arm][4]
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'),
               '--bundle', str(bundle), '--s2c-profile', Q50_BOOT, '--rotation-limit', str(keys)]
    for flag, name in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'),
                       ('--decodeds', 'decoded.json'), ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(dest/name) for dest in run_dirs)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0, 1):
        raise ValueError(f'{arm}: shared-initialization runner exited {code}')

    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag, dest in zip(tags, run_dirs, strict=True):
        report = read(dest/'report.json')
        operators, boots = _operator_trace(dest/'runtime-trace.csv.rank0.csv')
        _check_native(report, boots, audit, moduli, keys)
        decoded, reference = read(dest/'decoded.json'), read(assets/'exact_refs'/f'{tag}.json')
        metrics = classify_logits(read(dest/'fixture.json'), decoded, reference)
        metrics.update({name: report[name] for name in
                        ('online_execution_ms', 'key_generation_ms', 'shared_init_ms', 'shared_setup_ms',
                         'native_boot_instructions', 'host_boot_instructions', 'secret_key_assisted_refresh')})
        metrics.update(operators=operators, boot_trace_passed=True, rotation_keys=keys,
                       allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                       sample_id=reference['sample_id'], index=reference['index'])
        write(dest/'metrics.json', metrics)
        runs[tag] = metrics
    print(arm, f'{len(runs)} decoded, {sum(row["native_boot_instructions"] for row in runs.values())} audited Boots',
          flush=True)
    return dict(runs=runs, compiled_boots=audit['boot_count'], compilation=compilation,
                process_wall_s=wall, gpu_peak_mib=peak)


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R22A_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  profile=Q50_BOOT, arms={}, binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  formal_security='NOT_MET', confirm_sample_reads=0, report_sample_reads=0)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt, os.X_OK) or not os.access(args.runner, os.X_OK):
            raise ValueError('Locked A800 executables must be available')
        stage = root/'stage'
        selection = read(stage/'selection.json')
        if selection['status'] != 'R22A_MAC_PASS':
            raise ValueError('R22A_MAC_PASS is required before compilation')
        package = stage/selection['package']
        result['status'] = 'R22A_BLOCKED_A800_EXECUTION'
        for arm in ARMS:
            r19c._settle_gpu(root)
            result['arms'][arm] = _run_arm(root, arm, args.hecate_opt, args.runner, package)
        result.update(stage_verdict(result['arms']), samples=36, native_boots=1044)
        history = dict(bert_full_token=dict(boots=10305), r21a_layer0=selection['r21a'])
        for arm, summary in result['summaries'].items():
            history[arm] = dict(boots=29, keys=summary['rotation_keys'], online_ms=summary['online_execution_ms']['median'],
                                top1=summary['top1'], samples=summary['samples'])
        result['history'] = history
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def verify_a800(output):
    """Recompute acceptance from retrieved reports, decoded arrays and operator events."""
    root = Path(output)
    staged, evidence = root/'stage', root/'a800-evidence'
    result = read(root/'a800-summary.json')
    selection = read(staged/'selection.json')
    moduli = read(staged/selection['package']/'config/moduli.json')
    arms = {}
    lines = []
    for arm in ARMS:
        directory = evidence/arm
        audit = read(directory/'compiled/runtime-plan-only-audit.json')
        plan_path, = list((directory/'compiled').glob('*.runtime-plan.json'))
        plan = read(plan_path)
        plan_boots = Counter((str(row['ordinal']), str(row['output'])) for row in plan['execution']
                             if row.get('op') == 'boot')
        if plan_boots != Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots']):
            raise ValueError(f'{arm}: RuntimePlan Boot identities differ from its audit')
        runs = {}
        keys = GRAPH[arm][4]
        for tag in (VAL_TAGS if arm == ARM_DIRECT else PILOT_TAGS):
            sample = directory/tag
            report = read(sample/'report.json')
            boots, operators = Counter(), {}
            with (sample/'runtime-trace.csv.rank0.csv').open() as source, (sample/'runtime_trace.jsonl').open('x') as dest:
                for event in csv.DictReader(source):
                    dest.write(json.dumps(event, separators=(',', ':'))+'\n')
                    if event['event'] == 'compute':
                        kind = event['op']
                        totals = operators.setdefault(kind, dict(count=0, submission_ns=0))
                        totals['count'] += 1
                        totals['submission_ns'] += int(event['duration_ns'])
                        if kind == 'Boot':
                            boots[(event['ordinal'], event['id'])] += 1
            _check_native(report, boots, audit, moduli, keys)
            reference = read(staged/arm/'exact_refs'/f'{tag}.json')
            values = classify_logits(read(staged/arm/'samples'/f'{tag}.json'),
                                     read(sample/'decoded.json'), reference)
            values.update({name: report[name] for name in
                           ('online_execution_ms', 'key_generation_ms', 'shared_init_ms', 'shared_setup_ms',
                            'native_boot_instructions', 'host_boot_instructions', 'secret_key_assisted_refresh')})
            values.update(rotation_keys=len(report['rotation_key_basis']), boot_trace_passed=True,
                          allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                          operators=operators, sample_id=reference['sample_id'], index=reference['index'])
            expected = result['arms'][arm]['runs'][tag]
            for key, value in values.items():
                equal = math.isclose(value, expected[key], rel_tol=1e-12, abs_tol=1e-14) if type(value) is float else value == expected[key]
                if not equal:
                    raise ValueError(f'{arm}/{tag}: Mac recomputation differs for {key}')
            runs[tag] = values
        arms[arm] = dict(runs=runs, compiled_boots=audit['boot_count'])
        lines.append(f'{arm}: {len(runs)} decodes and {29*len(runs)} native Boot events passed')
    verified = stage_verdict(arms)
    if any(verified[key] != result[key] for key in ('status', 'gates', 'original_tolerance_passed_count', 'formal_security')):
        raise ValueError('Independent A800 acceptance differs from the recorded verdict')
    lines.append(verified['status'])
    (root/'a800-verification.log').write_text('\n'.join(lines)+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac, a800 = commands.add_parser('mac'), commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for option in ('output', 'results', 'weights'):
        mac.add_argument('--'+option, type=absolute, required=option == 'weights')
    mac.add_argument('--component', choices=COMPONENTS)
    for option in ('root', 'hecate-opt', 'runner'):
        a800.add_argument('--'+option, type=absolute, required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('The R22a offline workers require the Mac RSS guard')
    args.results = args.results or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))
    args.output = args.output or args.results/'r22a'
    args.output.mkdir(parents=True, exist_ok=True)
    args.candidate = args.results/'r14m2a2/p2-1-bert-rules-final/model-candidate.json'
    args.calibration_dir = args.results/'r14m2b/bert-native-calibration'
    args.heldout = args.results/'r16a/bert-native-heldout/heldout.npz'
    return _mac_worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

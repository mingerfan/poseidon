"""Profile the full Qwen2 decoder and evaluate independent deep-block templates."""

import argparse
from collections import Counter
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np


LENGTH, WIDTH, SHARD_WIDTH, SLOTS = 32, 896, 608, 32768
ATTN_MODEL = 'qwen2_0p5b_deep_attn'
MLP_MODEL = 'qwen2_0p5b_deep_mlp_shard608'
ATTN_LAYERS, MLP_LAYERS = (17, 18, 19, 20), (17, 18, 19)
ATTN_TEMPLATE_LAYER = MLP_TEMPLATE_LAYER = 19
REP4_POSITIONS = (14, 8, 0, 9)
REP4_TAGS = tuple(f'val_{i:02d}' for i in REP4_POSITIONS)
REP4_LENGTHS = (4, 12, 25, 32)
TEMPLATE = dict(rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True,
                s2c_alap_levels=True)
ARM_ATTN = 'qwen05b-deep-attn-l19-template-hybrid8'
ARM_MLP = 'qwen05b-deep-mlp-l19-template-hybrid8'
ARMS = (ARM_ATTN, ARM_MLP)
LAYERS = {ARM_ATTN: ATTN_LAYERS, ARM_MLP: MLP_LAYERS}
GRAPH = {ARM_ATTN: (24, 250, 410, 2402, 64, 193), ARM_MLP: (14, 74, 120, 854, 22, 2876)}
ENCODES = {ARM_ATTN: 5938, ARM_MLP: 3204}
MUL_CP = {ARM_ATTN: 11804, ARM_MLP: 6280}
MIN_CHANGED = {ARM_ATTN: 5500, ARM_MLP: 3000}
INPUTS = {ARM_ATTN: 3, ARM_MLP: 2}
COMPONENTS = ('profile24', 'calibrate', 'heldout', 'repack_attn', 'repack_mlp', *ARMS)
MAC_PASS = 'R24A_MAC_PASS'
DATA_READS = dict(confirm_sample_reads=0, report_sample_reads=0)
JOB, NODE = '5475094', 'gpu2'
GPU_UUID = 'GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e'
Q50_BOOT = 's2c-first-degree59-da2-q50p25'
ROOT = Path('/private/tmp/poseidon-r14m2a2-retest.rf1hEqik')


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def _stem(arm, lid):
    return f'attn_l{lid}' if arm == ARM_ATTN else f'mlp_l{lid}_s0'


def _input_name(arm, split, lid):
    return f'{split}_attn_x_{lid}.npy' if arm == ARM_ATTN else f'{split}_mlp_r_{lid}.npy'


def _layer_inputs(output, arm, split, lid, model=None):
    rows = np.load(output/'inputs'/_input_name(arm, split, lid), mmap_mode='r', allow_pickle=False)
    if arm == ARM_MLP:
        return dict(hidden=rows)
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _samples

    arrays = _samples(model, 'calibration' if split == 'cal' else 'heldout')
    return dict(inputs_embeds=rows, attention_mask=arrays['attention_mask'])


def _load_array(archive, key, shape):
    value = archive[key]
    if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
        raise ValueError(f'Invalid Qwen2 tensor {key} with shape {value.shape}')
    return value


def _attn_weights(archive, lid):
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import LAYER, WEIGHTS

    prefix = f'original.model.layers.{lid}'
    return {old.replace(LAYER, 'layer'): _load_array(archive, old.replace(LAYER, prefix), shape)
            for old, shape in WEIGHTS.items()}


def _mlp_weights(archive, lid, *, calibration_only=False):
    prefix = f'original.model.layers.{lid}'
    norm = _load_array(archive, prefix+'.post_attention_layernorm.weight', (WIDTH,))
    gate = _load_array(archive, prefix+'.mlp.gate_proj.weight', (4864, WIDTH))
    if calibration_only:
        return norm, gate
    up = _load_array(archive, prefix+'.mlp.up_proj.weight', (4864, WIDTH))
    down = _load_array(archive, prefix+'.mlp.down_proj.weight', (WIDTH, 4864))
    return norm, gate, up, down


def _with_newton(program):
    return replace(program, ops=tuple(
        replace(op, attrs=dict(op.attrs, rsqrt_method='newton', rsqrt_deg=None,
                              rsqrt_deg0=31, rsqrt_iters=4, rsqrt_fit='relative'))
        if op.kind == 'rmsnorm' else op for op in program.ops))


def _attn_program(steps, shift=0.0, inv_scale=1.0, **domains):
    from arranger.dsl.ir import WeightRef
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import LAYER, _program

    base = _program(steps, shift, inv_scale, **domains)
    ops = tuple(replace(op, attrs={
        key: WeightRef(val.name.replace(LAYER, 'layer')) if isinstance(val, WeightRef) else val
        for key, val in op.attrs.items()}) for op in base.ops)
    return _with_newton(replace(base, name=ATTN_MODEL, ops=ops))


def _mlp_program(rsqrt, silu, *, length=LENGTH, width=WIDTH):
    from arranger.dsl.ir import WeightRef
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import NORM, _program

    base = _program(rsqrt, silu, length=length, hidden=width)
    ops = tuple(replace(op, attrs={
        key: WeightRef('layer.post_attention_layernorm.weight') if isinstance(val, WeightRef)
        and val.name == NORM else val for key, val in op.attrs.items()}) for op in base.ops)
    return _with_newton(replace(base, name=MLP_MODEL, ops=ops))


def _variance(hidden):
    return np.mean(hidden * hidden, axis=-1, keepdims=True) + 1e-6


def _bounds(values):
    return [float(values.min()), float(values.max())]


def _merge(left, right):
    return [min(left[0], right[0]), max(left[1], right[1])]


def _act_domain(bounds):
    lo, hi = bounds
    margin = .25 * (hi - lo)
    return lo - margin, hi + margin


def _variance_domain(bounds):
    return bounds[0] / 1.5, bounds[1] * 1.5


def _steps(bounds):
    return max(2, math.ceil(math.log2(max(1.25 * (bounds[1] - bounds[0]) / 5.5, 1.0))))


def _inside(bounds, domain):
    return domain[0] <= bounds[0] <= bounds[1] <= domain[1]


def _profile_split(program, attn, mlp, x, mask, saved):
    from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _bounds as range_point
    from arranger.transformer_tensor import run

    norm, gate, up, down = mlp
    observer = _Ranges(program)
    y = np.empty_like(x)
    v2_range, g_range = [math.inf, -math.inf], [math.inf, -math.inf]
    for offset in range(0, len(x), 8):
        batch = slice(offset, offset + 8)
        r = run(program, attn, dict(inputs_embeds=x[batch], attention_mask=mask[batch]),
                observer=observer, act_mode='exact')
        if saved is not None:
            saved[batch] = r
        v2 = _variance(r)
        h = r * np.reciprocal(np.sqrt(v2)) * norm
        g = h @ gate.T
        v2_range = _merge(v2_range, _bounds(v2))
        g_range = _merge(g_range, _bounds(g))
        y[batch] = r + ((g / (1 + np.exp(-g))) * (h @ up.T)) @ down.T
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite exact deep decoder output')
    return y, dict(sc_range=[v * 4096 for v in range_point(observer.rows, 'exp')],
                   v1_range=list(range_point(observer.rows, 'rsqrt')), v2_range=v2_range, g_range=g_range)


def _profile24(args):
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _samples, validate_split
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import SHARD_KEYS

    output = args.output
    validate_split(read(args.model/'model_info.json')['split'])
    samples = {key: _samples(args.model, split) for key, split in
               (('cal', 'calibration'), ('held', 'heldout'))}
    hidden = {key: data.pop('inputs_embeds') for key, data in samples.items()}
    (output/'inputs').mkdir()
    (output/'weights').mkdir()
    program = _attn_program(12)
    layers = []
    with np.load(args.weights, allow_pickle=False) as archive:
        for lid in range(24):
            attn, mlp = _attn_weights(archive, lid), _mlp_weights(archive, lid)
            if lid in ATTN_LAYERS:
                np.savez(output/'weights'/f'attn_l{lid}.npz', **attn)
            if lid in MLP_LAYERS:
                norm, g, u, d = mlp
                np.savez(output/'weights'/f'mlp_l{lid}_s0.npz', **dict(zip(
                    ('layer.post_attention_layernorm.weight', *SHARD_KEYS),
                    (norm, g[:SHARD_WIDTH], u[:SHARD_WIDTH], d[:, :SHARD_WIDTH]), strict=True)))
                del norm, g, u, d
            observed = {}
            for k, x in hidden.items():
                if lid in ATTN_LAYERS:
                    np.save(output/'inputs'/_input_name(ARM_ATTN, k, lid), x, allow_pickle=False)
                saved = np.empty_like(x) if lid in MLP_LAYERS else None
                hidden[k], observed[k] = _profile_split(program, attn, mlp, x,
                                                        samples[k]['attention_mask'], saved)
                if saved is not None:
                    np.save(output/'inputs'/_input_name(ARM_MLP, k, lid), saved, allow_pickle=False)
                del x, saved
            del attn, mlp
            cal, held = observed['cal'], observed['held']
            raw = {key: _merge(cal[key], held[key]) for key in cal}
            layer = dict(layer=lid, calibration=cal, heldout=held, **raw,
                         steps=_steps(cal['sc_range']), v1_ratio=raw['v1_range'][1]/raw['v1_range'][0],
                         v2_ratio=raw['v2_range'][1]/raw['v2_range'][0],
                         attn_violations=sum((not _inside(held['sc_range'], _act_domain(cal['sc_range'])),
                                              not _inside(held['v1_range'], _variance_domain(cal['v1_range'])))),
                         mlp_violations=sum((not _inside(held['g_range'], _act_domain(cal['g_range'])),
                                             not _inside(held['v2_range'], _variance_domain(cal['v2_range'])))))
            layers.append(layer)
            print(f'L{lid}: steps={layer["steps"]}, v1 ratio={layer["v1_ratio"]:.2f}', flush=True)
    count3 = sum(row['steps'] == 3 for row in layers)
    count4 = sum(row['steps'] <= 4 for row in layers)
    result = dict(layers=layers, steps3=count3, steps_le4=count4, **DATA_READS)
    result['gates'] = dict(depth=len(layers) == 24 and count3 == 13 and count4 == 20,
                           attn=all(layers[i]['steps'] == 3 and layers[i]['attn_violations'] == 0 for i in ATTN_LAYERS),
                           mlp=all(layers[i]['mlp_violations'] == 0 for i in MLP_LAYERS))
    write(output/'layer24-profile.json', result)
    return result


def _target_weights(output, arm, lid):
    with np.load(output/'weights'/f'{_stem(arm, lid)}.npz', allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def _calibrate_attn(weights, inputs):
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _bounds as bounds, _observe

    preliminary = _observe(_attn_program(12), weights, inputs)
    v1 = bounds(preliminary, 'rsqrt')
    lo, hi = (v * 4096 for v in bounds(preliminary, 'exp'))
    steps = _steps((lo, hi))
    rows = _observe(_attn_program(steps, hi), weights, inputs)
    row_min, row_max = bounds(rows, 'inv')
    scale = 2.0**-steps
    inv_scale = row_max * 1.5
    inv_lo = row_min / 1.5 / inv_scale
    low, high = _act_domain((lo, hi))
    attrs = dict(rsqrt_domain=_variance_domain(v1), exp_domain=((low-hi)*scale, (high-hi)*scale),
                 inv_domain=(inv_lo, 1.0))
    return _attn_program(steps, hi, inv_scale, **attrs), steps, inv_lo


def _calibrate(args):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _domains

    results = {}
    for arm in ARMS:
        for lid in LAYERS[arm]:
            stem = _stem(arm, lid)
            inputs = _layer_inputs(args.output, arm, 'cal', lid, args.model)
            if arm == ARM_ATTN:
                program, steps, inv_lo = _calibrate_attn(_target_weights(args.output, arm, lid), inputs)
                attrs, = [op.attrs for op in program.ops if op.kind == 'softmax']
                gate = steps == 3 and inv_lo >= .003 and attrs['row_scale'] == 'sqrt'
                details = dict(steps=steps, inv_lo=inv_lo, row_scale=attrs['row_scale'])
            else:
                with np.load(args.weights, allow_pickle=False) as archive:
                    norm, gate_weight = _mlp_weights(archive, lid, calibration_only=True)
                v2_range, g_range = [math.inf, -math.inf], [math.inf, -math.inf]
                for i in range(0, len(inputs['hidden']), 8):
                    r = inputs['hidden'][i:i+8]
                    v2 = _variance(r)
                    g = (r * np.reciprocal(np.sqrt(v2)) * norm) @ gate_weight.T
                    v2_range = _merge(v2_range, _bounds(v2))
                    g_range = _merge(g_range, _bounds(g))
                del norm, gate_weight
                program = _mlp_program(_variance_domain(v2_range), _act_domain(g_range))
                gate, details = True, dict(v2_range=v2_range, g_range=g_range)
            program = parse(print_program(program))
            domains = _domains(program)
            points = len(domains)
            count = len(next(iter(inputs.values())))
            results[stem] = dict(calibration_samples=count, nonlinear_points=points, domains=domains,
                                 passed=gate and count == 23 and points == (6 if arm == ARM_ATTN else 2), **details)
            (args.output/f'{stem}.ptdsl').write_text(print_program(program))
            write(args.output/f'{stem}_approx.json', frozen_table(program))
    return dict(layers=results, gates=dict(calibration=all(r['passed'] for r in results.values())))


def _program_assets(output, arm, lid):
    from arranger.dsl.parser import parse

    stem = _stem(arm, lid)
    return parse((output/f'{stem}.ptdsl').read_text()), read(output/f'{stem}_approx.json')


def _heldout(args):
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges, _chunks, _stats
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _domains
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import (
        _relative_hidden, _samples, validate_split,
    )
    from arranger.transformer_tensor import run

    output = args.output
    split = validate_split(read(args.model/'model_info.json')['split'])
    masks = _samples(args.model, 'heldout')['attention_mask']
    previous = read(args.r23a/'val16_manifest.json')
    manifest = []
    for tag, i, length in zip(REP4_TAGS, REP4_POSITIONS, REP4_LENGTHS, strict=True):
        active = np.flatnonzero(masks[i]).tolist()
        current = dict(tag=tag, position=i, tokens=len(active), active_tokens=active, split_index=split['heldout'][i])
        if len(active) != length or any(previous[i][key] != current[key] for key in
                                       ('position', 'tokens', 'active_tokens', 'split_index')):
            raise ValueError(f'{tag}: authorized representative manifest changed')
        manifest.append(current)
    write(output/'rep4_manifest.json', manifest)
    (output/'refs').mkdir()
    quality = {}
    for arm in ARMS:
        for lid in LAYERS[arm]:
            stem = _stem(arm, lid)
            program, table = _program_assets(output, arm, lid)
            arrays = _layer_inputs(output, arm, 'held', lid, args.model)
            weights = _target_weights(output, arm, lid)
            observer = _Ranges(program, _domains(program))
            evaluate = _table_evaluator(table)
            scores, exact, approx = [], [], []
            for batch in _chunks(arrays, 8):
                for ref, val in zip(run(program, weights, batch, act_mode='exact'),
                                    run(program, weights, batch, observer=observer, point_evaluator=evaluate),
                                    strict=True):
                    i = len(scores)
                    scores.append(_relative_hidden(val, ref, masks[i].astype(bool)))
                    if i in REP4_POSITIONS:
                        exact.append((i, ref))
                        approx.append((i, val))
            for name, data in (('exact', exact), ('approx', approx)):
                indexed = dict(data)
                np.save(output/'refs'/f'{stem}_{name}.npy',
                        np.stack([indexed[i] for i in REP4_POSITIONS]), allow_pickle=False)
            for name, data in arrays.items():
                np.save(output/'refs'/f'{stem}_{name}.npy', data[list(REP4_POSITIONS)], allow_pickle=False)
            violations = sum(row['out_of_domain'] for row in observer.rows.values())
            stats = {name: _stats([row[name] for row in scores]) for name in ('all', 'active')}
            median_limit, max_limit = (5e-4, 1e-3) if arm == ARM_ATTN else (5e-3, 7e-3)
            quality[stem] = dict(samples=len(scores), points=observer.rows, violations=violations, **stats,
                                 passed=len(scores) == 256 and observer.rows.keys() == _domains(program).keys()
                                 and violations == 0 and all(row['median'] <= median_limit
                                                             and row['max'] <= max_limit for row in stats.values()))
            del arrays, weights
    result = dict(layers=quality, gates=dict(heldout=all(r['passed'] for r in quality.values())), **DATA_READS)
    write(output/'plaintext-quality.json', result)
    return result


def _repack(args, arm):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.export.gpu import repack_program

    lid, output = 19, args.output
    program, table = _program_assets(output, arm, lid)
    weights = _target_weights(output, arm, lid)
    started = perf_counter()
    package = repack_program(print_program(program), weights, table, output/'export'/arm,
                             scale_mode='s2c_q50p25', token_layout='multi_token', boot_atten_mode='xavg_sens',
                             boot_range_cap=.36, atten_noise_weight=.05, latency_model='profile',
                             calibration_inputs=_layer_inputs(output, arm, 'cal', lid, args.model))
    plan = read(package/'config/refresh_plan.json')
    repacked = parse((package/'program.ptdsl').read_text())
    first, = [op for op in repacked.ops if op.kind == 'pack'
              and op.inputs == (repacked.params[0].name,)]
    boots = plan['boots']
    total = boots + sum(v-1 for v in plan['boot_atten_factors'].values())
    return dict(package=str(package.relative_to(output)), boots=boots, sumM=total,
                layout=first.attrs['layout'], gap=first.attrs['gap'], repack_wall_s=perf_counter()-started,
                gates=dict(template=(boots, total, first.attrs['layout'], first.attrs['gap'])
                           == (GRAPH[arm][0], GRAPH[arm][5], 'multi_token', 1)))


def build_rebind_package(template_package_dir, target_program_text, target_approximations, dest_dir):
    """Materialize the target coefficients and code over the original placement."""
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program
    from arranger.export.transformer_codegen import generate

    source, target = Path(template_package_dir), Path(dest_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    name = read(source/'config/model.json')['name']
    text, program = _gpu_program(target_program_text, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_token')
    if program.name != name:
        raise ValueError('The target program name differs from the template package')
    model = generate(program)
    shutil.copytree(source, target)
    (target/'program.ptdsl').write_text(text)
    (target/name/'model.py').write_text(model)
    write(target/'config/approximations.json', target_approximations)
    return target


def _rep_array(output, arm, lid, field):
    return np.load(output/'refs'/f'{_stem(arm, lid)}_{field}.npy', mmap_mode='r', allow_pickle=False)


def _packed_references(output, arm, lid, package):
    from arranger.dsl.parser import parse
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _packed
    from arranger.lower import pack_inputs

    program = parse((package/'program.ptdsl').read_text())
    inputs = [_rep_array(output, arm, lid, p.name) for p in program.params]
    approx = _rep_array(output, arm, lid, 'approx')
    return [([r[0] for r in pack_inputs(program, [array[i:i+1] for array in inputs])], _packed(approx[i]))
            for i in range(len(REP4_TAGS))]


def _replay_samples(tape, rows, sites, samples):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _fixture

    results = {}
    for tag, (inputs, expected) in zip(REP4_TAGS, rows, strict=True):
        actual, peaks = _replay_trace(tape, inputs)
        if actual.shape != (2, SLOTS) or not np.isfinite(actual).all() or peaks.keys() != sites:
            raise ValueError(f'{tag}: invalid deep-block replay')
        error = np.abs(actual-expected)
        results[tag] = dict(max_math_error=float(error.max()),
                            math_pass=bool(np.all(error <= 1e-12 + 1e-12*np.abs(expected))),
                            max_boot_peak=max(peaks.values()),
                            sites_over_0p90=sum(v > .90 for v in peaks.values()),
                            sites_over_1p00=sum(v > 1.0 for v in peaks.values()))
        write(samples/f'{tag}.json', _fixture(inputs, expected))
    return results


def _template_payloads(tape, path):
    """Spool ordered template constants so only one layer's payloads stay resident."""
    with path.open('wb') as stream:
        for _, op, _, key in tape[0]:
            if op == 'encode':
                value = tape[1][key]
                vector = value if isinstance(value, np.ndarray) else np.full(SLOTS, value, dtype=np.float64)
                vector.tofile(stream)


def _rebound_tape(structure, captured, template_file):
    operations, results, uses = structure
    payloads = captured['encode_payloads']
    encode_outputs = [out for out, op, _, _ in operations if op == 'encode']
    changed = 0
    with template_file.open('rb') as stream:
        for value, _ in zip(payloads, encode_outputs, strict=True):
            original = np.fromfile(stream, dtype=np.float64, count=SLOTS)
            if original.shape != value.shape:
                raise ValueError('Invalid captured encode payload width')
            changed += bool(np.any(original != value))
        if stream.read(1):
            raise ValueError('Template encode tape has extra constants')
    rebound_ops = [(out, op, args, out if op == 'encode' else key) for out, op, args, key in operations]
    return (rebound_ops, dict(zip(encode_outputs, payloads, strict=True)), results, uses), changed


def _emit_arm(args, arm):
    from tempfile import TemporaryDirectory

    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r22a_bert_full_e2e_eval import _relative
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from arranger.export.template_reuse import capture_package_template

    output, stem = args.output, 'attn' if arm == ARM_ATTN else 'mlp'
    recorded = read(output/f'repack_{stem}.json')
    source = output/recorded['package']
    directory = output/'staged'/arm
    packages = directory/'packages'
    packages.mkdir(parents=True)
    base = packages/'layer_19'
    shutil.copytree(source, base)
    trace = directory/'trace'
    weights = output/'weights'
    argv = [sys.executable, '-B', str(base/'trace_model.py'),
            '--weights', str(weights/f'{_stem(arm, 19)}.npz'), '--output-dir', str(trace),
            '--s2c-lazy-rescale', '--s2c-alap-levels', '--rotation-policy', 'hybrid',
            '--rotation-min-uses', '8']
    started = perf_counter()
    with (directory/'emit.log').open('x') as log:
        subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT)
    emit_s = perf_counter()-started
    tape = _trace_instructions(trace/'trace_model.mlir.gz')
    boots = read(trace/'agent_boot_trace.json')
    sites = {r['agent_node'] for r in boots}
    ops = Counter(row[1] for row in tape[0])
    rotation = read(trace/'trace_rotation_summary.json')['distinct_offsets']
    graph = (len(sites), ops['mulcc'], ops['rescalec'], ops['rotatec'], rotation,
             sum(r.get('atten_factor', 1) for r in boots))
    n_inputs = len({value for _, _, operands, _ in tape[0] for value in operands if value.startswith('%arg')})
    graph_ok = (graph == GRAPH[arm] and len(boots) == len(sites) == ops['bootstrapc']
                and (ops['encode'], ops['mulcp'], n_inputs, len(tape[2])) ==
                (ENCODES[arm], MUL_CP[arm], INPUTS[arm], 2))
    result = dict(graph=graph, expected_graph=GRAPH[arm], encodes=ops['encode'], mulcp=ops['mulcp'],
                  inputs=n_inputs, outputs=len(tape[2]), emit_wall_s=emit_s, layers={}, gates=dict(graph=graph_ok))
    if not graph_ok:
        return result
    rows = _packed_references(output, arm, 19, base)
    samples = directory/'samples'/'layer_19'
    samples.mkdir(parents=True)
    template_samples = _replay_samples(tape, rows, sites, samples)
    structure = (tape[0], tape[2], tape[3])
    with TemporaryDirectory(prefix='payloads-', dir=directory) as cache:
        template_file = Path(cache)/'template.f64'
        _template_payloads(tape, template_file)
        covered = {key for _, op, _, key in tape[0] if op == 'encode'} == tape[1].keys()
        quantization = _quantize_trace(tape)
        errors = {tag: _relative(_replay_trace(tape, inputs)[0]-expected, expected)
                  for tag, (inputs, expected) in zip(REP4_TAGS, rows, strict=True)}
        quantization.update(encodes=ops['encode'], all_payloads_covered=covered, relative_l2=errors)
        write(output/f'sparse-encode-audit-{stem}.json', quantization)
        result['quantization'] = quantization
        result['gates']['encoding'] = (covered and quantization['worst']['max_abs'] <= 5e-5
                                       and max(errors.values()) <= (1e-3 if arm == ARM_ATTN else 3e-3))
        del tape
        gc.collect()

        for lid in (19, *(n for n in LAYERS[arm] if n != 19)):
            name = f'layer_{lid}'
            stem_l = _stem(arm, lid)
            package = packages/name
            if lid != 19:
                build_rebind_package(base, (output/f'{stem_l}.ptdsl').read_text(),
                                     read(output/f'{stem_l}_approx.json'), package)
            captured = capture_package_template(package, weights/f'{stem_l}.npz', **TEMPLATE)
            if lid == 19:
                result['template_signature'] = captured['structure_signature']
            target_tape, changed = _rebound_tape(structure, captured, template_file)
            matches = captured['earth_boots'] == boots
            case = dict(structure_signature=captured['structure_signature'], encode_count=captured['encode_count'],
                        earth_boots_match=matches, changed_blobs=changed)
            result['layers'][name] = case
            if (not matches or captured['structure_signature'] != result['template_signature']
                    or captured['encode_count'] != ENCODES[arm]
                    or (changed != 0 if lid == 19 else changed < MIN_CHANGED[arm])):
                result['gates']['templates'] = False
                return result
            if lid == 19:
                case['samples'] = template_samples
            else:
                sample_dir = directory/'samples'/name
                sample_dir.mkdir()
                case['samples'] = _replay_samples(target_tape, _packed_references(output, arm, lid, package),
                                                  sites, sample_dir)
            del target_tape, captured
            gc.collect()
    checked = [sample for layer in result['layers'].values() for sample in layer['samples'].values()]
    result['gates'].update(templates=True, math=all(row['math_pass'] for row in checked),
                           peaks=all(row['max_boot_peak'] <= .70
                                     and row['sites_over_0p90'] == row['sites_over_1p00'] == 0 for row in checked))
    return result


def _worker(args):
    import resource

    started = perf_counter()
    report = dict(status='blocked')
    component = args.component
    try:
        if component in ARMS:
            report.update(_emit_arm(args, component))
        elif component.startswith('repack_'):
            report.update(_repack(args, ARM_ATTN if component == 'repack_attn' else ARM_MLP))
        else:
            report.update({'profile24': _profile24, 'calibrate': _calibrate, 'heldout': _heldout}[component](args))
        report['status'] = 'complete' if all(report['gates'].values()) else 'blocked'
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        report.update(wall_s=perf_counter()-started,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{component}.json', report)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if args.component:
        return _worker(args)
    output = args.output
    command = [sys.executable, '-B', '-m', __spec__.name, 'mac', '--output', str(output),
               '--model', str(args.model), '--weights', str(args.weights), '--r23a', str(args.r23a)]
    results = {}
    status = dict(status='R24A_MAC_BLOCKED', components=results, **DATA_READS)
    for component in COMPONENTS:
        row = run_component(output, command, component)
        results[component] = row
        write(output/'mac-summary.json', status)
        if (row.get('status') != 'complete' or row.get('exit_code') != 0
                or row['guard_peak_rss_bytes'] > 4 * 2**30 or not all(row['gates'].values())):
            raise ValueError(f'R24a Mac gate blocked at {component}')
        print(component, row['gates'], flush=True)
    stage = output/'stage'
    stage.mkdir()
    for name in ('weights', 'refs'):
        shutil.copytree(output/name, stage/name)
    for arm in ARMS:
        shutil.copytree(output/'staged'/arm, stage/arm)
    for name in ('rep4_manifest.json', 'layer24-profile.json'):
        shutil.copy2(output/name, stage/name)
    baseline = read(args.r23a/'a800-summary.json')
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import ARM_HYBRID8

    baseline_arm = baseline['summaries'][ARM_HYBRID8]
    write(stage/'r23a-baseline.json', {k: baseline_arm[k] for k in
                                      ('online_execution_ms', 'allocated_peak_bytes')})
    write(stage/'selection.json', dict(status=MAC_PASS,
                                       template_signature={arm: results[arm]['template_signature'] for arm in ARMS}))
    status['status'] = MAC_PASS
    write(output/'mac-summary.json', status)
    print(MAC_PASS, flush=True)


def score_attention_with_delta(fixture, decoded, exact, sample, residual):
    """Score the residual block and the attention update on the same slots."""
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import OUTPUT_NAMES, score_hidden
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _outputs, _packed

    residual = np.asarray(residual)
    if residual.shape != (LENGTH, WIDTH) or not np.isfinite(residual).all():
        raise ValueError('Invalid attention residual input shape or values')
    full = score_hidden(fixture, decoded, exact, sample)
    packed = _packed(residual)
    approx = np.asarray([row['values'] for row in fixture['expected_outputs']])
    actual = [dict(name=name, real=np.asarray(row['real'])-x, imaginary=row['imaginary'])
              for name, row, x in zip(OUTPUT_NAMES, decoded['outputs'], packed, strict=True)]
    delta = score_hidden(dict(expected_outputs=_outputs(approx-packed)),
                         dict(slots_per_output=SLOTS, outputs=actual), exact-residual, sample)
    return dict(residual=full, delta=delta)


def _quality(metrics, median, maximum, cosine):
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import COSINE, L2

    return (all(metrics[k]['median'] <= median and metrics[k]['max'] <= maximum for k in L2)
            and min(metrics[k] for k in COSINE) >= cosine)


def _offline(arm, layers):
    template_s = layers['layer_19']['compilation']['total_compile_and_audit_s']
    times = [layers[f'layer_{i}']['compilation']['rebind_and_audit_wall_s']
             for i in LAYERS[arm] if i != 19]
    median = float(np.median(times))
    if median <= 0 or template_s <= 0 or any(t <= 0 for t in times):
        raise ValueError('Invalid compile or rebind duration')
    total = template_s+sum(times)
    return dict(hecate_compiles=1, rebinds=len(times), release_compile_s=template_s,
                rebind_median_s=median, rebind_s=times, median_speedup=template_s/median,
                total_offline_s=total, baseline_compiles_s=len(layers)*template_s, ratio=total/(len(layers)*template_s))


def stage_verdict(arms, signatures):
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _clean_slots, _summarize

    if set(arms) != set(ARMS) or set(signatures) != set(ARMS) or not all(signatures.values()):
        raise ValueError('Both arm signatures and all seven deep layers are required')
    metrics, templates, gates = {}, {}, {}
    samples = native = original_pass = 0
    for arm, layers in arms.items():
        if set(layers) != {f'layer_{i}' for i in LAYERS[arm]}:
            raise ValueError(f'{arm} is missing a deep layer')
        attn = arm == ARM_ATTN
        keys, boots = GRAPH[arm][4], GRAPH[arm][0]
        all_rows, by_layer, bundle_ids = [], {}, set()
        for name, record in layers.items():
            compile_record, runs = record['compilation'], record['runs']
            rebound = name != 'layer_19'
            identifier = compile_record['bundle_id']
            if (not identifier or identifier in bundle_ids
                    or compile_record['hecate_opt_invocations'] != int(not rebound)
                    or compile_record['boot_count'] != boots or compile_record['encode_count'] != ENCODES[arm]
                    or (rebound and (compile_record['structure_signature'] != signatures[arm]
                                     or compile_record['changed_blobs'] < MIN_CHANGED[arm]
                                     or compile_record['boot_contract_match'] is not True))
                    or set(runs) != set(REP4_TAGS)):
                raise ValueError(f'{arm}/{name}: invalid compilation or cross-layer binding evidence')
            bundle_ids.add(identifier)
            rows = [runs[tag] for tag in REP4_TAGS]
            if any(r['native_boot_instructions'] != boots or r['host_boot_instructions'] != 0
                   or r['secret_key_assisted_refresh'] is not False or not r['boot_trace_passed']
                   or r['rotation_keys'] != keys for r in rows):
                raise ValueError(f'{arm}/{name}: invalid native Boot execution evidence')
            by_layer[name] = _summarize(rows, latency=True)
            samples += len(rows)
            native += sum(r['native_boot_instructions'] for r in rows)
            original_pass += sum(r['original_tolerance_passed'] for r in rows)
            all_rows.extend(rows)
        full = _summarize(all_rows)
        update = _summarize([row['delta'] for row in all_rows]) if attn else full
        stats = _offline(arm, layers)
        metrics[arm] = dict(layers=by_layer, output=full, update=update)
        templates[arm] = stats
        gates[arm] = dict(template=stats['rebind_median_s'] <= (16 if attn else 10)
                         and stats['median_speedup'] >= 2.8 and stats['ratio'] <= (.50 if attn else .60),
                         update=_quality(update, .01 if attn else .015, .02 if attn else .025, .999),
                         slots=_clean_slots(full, imag_max=5e-3),
                         online=all(layer['online_execution_ms']['median'] <= (6000 if attn else 3200)
                                    for layer in by_layer.values()),
                         memory=max(layer['peak_bytes'] for layer in by_layer.values()) <= (56 if attn else 46)*2**30)
        if attn:
            gates[arm]['residual'] = _quality(full, 5e-4, 2e-3, .99999)
    passed = all(all(arm.values()) for arm in gates.values())
    return dict(status='R24A_A800_COMPLETE' if passed else 'R24A_A800_COMPLETE_PARTIAL',
                samples=samples, native_boots=native, original_tolerance_passed_count=original_pass,
                formal_security='NOT_MET', gates=gates, templates=templates, summaries=metrics)


def _plan_evidence(path, arm):
    plan_file, = path.glob('*.runtime-plan.json')
    plan = read(plan_file)
    audit = read(path/'runtime-plan-only-audit.json')
    sites = Counter((str(r['ordinal']), str(r['output_id'])) for r in audit['boots'])
    compiled = Counter((str(r['ordinal']), str(r['output'])) for r in plan['execution'] if r.get('op') == 'boot')
    boots = GRAPH[arm][0]
    if (audit['boot_count'] != boots or len(sites) != boots or compiled != sites
            or plan['format_version'] not in (2, 3) or plan.get('waterline')
            or (len(plan['external_inputs']), len(plan['final_outputs'])) != (INPUTS[arm], 2)
            or not any(r['kind'] == 'release' for r in plan['execution'])):
        raise ValueError(f'{arm}: invalid eager RuntimePlan or Boot identities')
    return plan_file, plan, audit, sites


def _encode_ids(plan, arm):
    rows = [r for phase in ('initialization', 'execution') for r in plan[phase] if r['kind'] == 'encode']
    if len(rows) != ENCODES[arm] or any(r['payload']['kind'] != 'bundle' for r in rows):
        raise ValueError(f'{arm}: invalid compiled encode count or payload contract')
    return [r['payload']['content'] for r in rows]


def _compile(args, stage, arm, package, directory):
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = stage/arm/'trace/trace_model.mlir.gz'
    compiled = directory/'compiled'
    started = perf_counter()
    argv = package_argv(package, args.hecate_opt, trace, compiled, compile_profile='release',
                        elide_large_attrs=True, omit_debuginfo=True)
    sys.path.insert(0, str(package))
    try:
        with (directory/'compiler.log').open('x') as log:
            code, compile_s, _ = run_compilation(package, trace, compiled, argv, audit='off', log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{arm} release compilation exited {code}')
    audit_at = perf_counter()
    audit_compile_runtime_plan_only(trace, compiled, package, audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-audit_at
    bundle, = compiled.glob('*.bundle')
    path, plan, audit, ids = _plan_evidence(compiled, arm)
    shutil.copy2(trace.parent/'agent_boot_trace.json', compiled/'agent_boot_trace.json')
    return path, bundle, plan, audit, ids, dict(
        hecate_opt_invocations=1, hecate_compile_s=compile_s, audit_s=audit_s,
        total_compile_and_audit_s=perf_counter()-started, boot_count=audit['boot_count'],
        encode_count=len(_encode_ids(plan, arm)), bundle_id=plan['plaintext_bundle']['id'])


def _bindings_match(plan, audit, base_plan, base_audit, arm):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _audit_key

    changed = sum(a != b for a, b in zip(_encode_ids(base_plan, arm), _encode_ids(plan, arm), strict=True))
    matches = list(map(_audit_key, audit['boots'])) == list(map(_audit_key, base_audit['boots']))
    return changed, matches


def _rebind(stage, arm, lid, package, directory, signature, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.export.template_reuse import rebind_compiled_template

    binding = rebind_compiled_template(template[0], signature, package, stage/'weights'/f'{_stem(arm, lid)}.npz',
                                      directory/'rebound', bundle_id=f'{arm}-layer{lid}', audit=True, **TEMPLATE)
    path, plan, audit, ids = _plan_evidence(directory/'rebound', arm)
    changed, matches = _bindings_match(plan, audit, template[2], template[3], arm)
    if (binding['structure_signature'] != signature or binding['encode_count'] != ENCODES[arm]
            or binding['boot_count'] != GRAPH[arm][0] or changed < MIN_CHANGED[arm] or not matches):
        raise ValueError(f'{arm}/layer_{lid}: physical template contract changed')
    metrics = dict(_binding_report(binding), hecate_opt_invocations=0, bundle_id=plan['plaintext_bundle']['id'],
                   changed_blobs=changed, boot_contract_match=matches)
    return path, binding['bundle_dir'], plan, audit, ids, metrics


def _score_run(directory, fixture, exact, residual, sample, expected, moduli, arm, parse_trace):
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _runtime_metrics
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import score_hidden

    report = read(directory/'report.json')
    operators, native = parse_trace(directory/'runtime-trace.csv.rank0.csv')
    boots, keys = GRAPH[arm][0], GRAPH[arm][4]
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != boots
            or native != expected or sum(native.values()) != boots
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(set(report['rotation_key_basis'])) != keys):
        raise ValueError(f'{directory}: GPU native Boot or profile evidence differs from plan')
    decoded = read(directory/'decoded.json')
    if arm == ARM_ATTN:
        scores = score_attention_with_delta(fixture, decoded, exact, sample, residual)
        metrics = dict(scores['residual'], delta=scores['delta'])
    else:
        metrics = score_hidden(fixture, decoded, exact, sample)
    return dict(metrics, **_runtime_metrics(report, operators), tokens=sample['tokens'],
                split_index=sample['split_index'])


def _sample_refs(stage, arm, lid):
    exact = _rep_array(stage, arm, lid, 'exact')
    residual = _rep_array(stage, arm, lid, 'inputs_embeds') if arm == ARM_ATTN else [None]*4
    return exact, residual


def _bound_fixture(stage, arm, lid, tag, plan):
    source = stage/arm/'samples'/f'layer_{lid}'/f'{tag}.json'
    fixture = read(source)
    for field, reference in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
        for row, value in zip(fixture[field], plan[reference], strict=True):
            row['value_id'] = value
    return fixture


def _run_layer(args, stage, arm, lid, directory, package, compilation, manifest):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    plan_file, bundle, plan, _, ids, metrics = compilation
    write(directory/'compilation.json', metrics)
    destinations = []
    for tag in REP4_TAGS:
        dest = directory/tag
        dest.mkdir()
        write(dest/'fixture.json', _bound_fixture(stage, arm, lid, tag, plan))
        destinations.append(dest)
    command = [str(args.runner), str(plan_file), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', Q50_BOOT, '--rotation-limit', str(GRAPH[arm][4])]
    for flag, name in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'), ('--decodeds', 'decoded.json'),
                       ('--traces', 'runtime-trace.csv')):
        command.extend((flag, ','.join(str(dest/name) for dest in destinations)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0, 1):
        raise ValueError(f'{arm}/layer_{lid}: runner exited {code}')
    moduli = read(package/'config/moduli.json')
    exact, residual = _sample_refs(stage, arm, lid)
    runs = {}
    for i, (tag, dest) in enumerate(zip(REP4_TAGS, destinations, strict=True)):
        runs[tag] = _score_run(dest, read(dest/'fixture.json'), exact[i], residual[i], manifest[i],
                               ids, moduli, arm, _operator_trace)
        write(dest/'metrics.json', runs[tag])
    print(arm, lid, '4 decodes and', 4*GRAPH[arm][0], 'audited native Boots', flush=True)
    return dict(compilation=metrics, runs=runs, process_wall_s=wall, gpu_peak_mib=peak)


def _selection(stage):
    selection = read(stage/'selection.json')
    if selection['status'] != MAC_PASS:
        raise ValueError(f'{MAC_PASS} required before an A800 run')
    records = read(stage/'rep4_manifest.json')
    if (tuple(r['tag'] for r in records) != REP4_TAGS or tuple(r['tokens'] for r in records) != REP4_LENGTHS
            or tuple(r['position'] for r in records) != REP4_POSITIONS):
        raise ValueError('Invalid frozen REP4 manifest')
    return selection['template_signature'], records


def _comparison(stage, verdict):
    profile = read(stage/'layer24-profile.json')
    baseline = read(stage/'r23a-baseline.json')
    at = verdict['templates'][ARM_ATTN]
    count = profile['steps3']
    base_s, median = at['release_compile_s'], at['rebind_median_s']
    return dict(profile24=profile, extrapolation_steps3=dict(layers=count,
                one_compile_and_rebind_s=base_s+(count-1)*median, all_compile_s=count*base_s),
                layer0=dict(boots=30, mulcc=344, rescale=581, **baseline),
                deep_attn=dict(boots=24, mulcc=250, rescale=410, layers=verdict['summaries'][ARM_ATTN]['layers']))


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root, stage = args.root, args.root/'stage'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id='+GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R24A_BLOCKED_A800_JOB', arms={k: {} for k in ARMS}, job=int(JOB), node=NODE,
                  gpu_uuid=GPU_UUID, profile=Q50_BOOT, formal_security='NOT_MET', binary_rebuilds=0,
                  slurm_jobs_created=0, slurm_jobs_cancelled=0, **DATA_READS)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt, os.X_OK) or not os.access(args.runner, os.X_OK):
            raise ValueError('Locked compiler and runner must be executable')
        signatures, manifest = _selection(stage)
        result['status'] = 'R24A_BLOCKED_A800_EXECUTION'
        for arm in ARMS:
            identifiers = set()
            for lid in (19, *(i for i in LAYERS[arm] if i != 19)):
                r19c._settle_gpu(root)
                name = f'layer_{lid}'
                directory, package = root/arm/name, stage/arm/'packages'/name
                directory.mkdir(parents=True)
                if lid == 19:
                    template = compiled = _compile(args, stage, arm, package, directory)
                    r19c._settle_gpu(root)
                else:
                    compiled = _rebind(stage, arm, lid, package, directory, signatures[arm], template)
                identifier = compiled[-1]['bundle_id']
                if identifier in identifiers:
                    raise ValueError(f'{arm}: duplicate bundle identity')
                identifiers.add(identifier)
                print(arm, lid, compiled[-1], flush=True)
                result['arms'][arm][name] = _run_layer(args, stage, arm, lid, directory,
                                                       package, compiled, manifest)
        verdict = stage_verdict(result['arms'], signatures)
        result.update(verdict, comparison=_comparison(stage, verdict))
        print(result['status'], flush=True)
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write(root/'a800-summary.json', result)


def verify_a800(output):
    """Check the transferred plans and recompute both accuracy views from raw slots."""
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _compare_metrics

    stage, evidence = output/'stage', output/'a800-evidence'
    recorded = read(output/'a800-summary.json')
    signatures, manifest = _selection(stage)
    models, log = {}, []
    for arm in ARMS:
        models[arm] = {}
        for lid in (19, *(i for i in LAYERS[arm] if i != 19)):
            name = f'layer_{lid}'
            directory = evidence/arm/name
            compiled = directory/('compiled' if lid == 19 else 'rebound')
            _, plan, audit, ids = _plan_evidence(compiled, arm)
            meta = read(directory/'compilation.json')
            bundle, = compiled.glob('*.bundle/manifest.json')
            earth = read(compiled/'agent_boot_trace.json')
            if (meta['bundle_id'] != plan['plaintext_bundle']['id']
                    or meta['bundle_id'] != read(bundle)['bundle_id']
                    or meta['boot_count'] != audit['boot_count'] or meta['encode_count'] != len(_encode_ids(plan, arm))):
                raise ValueError(f'{arm}/{name}: invalid compiled bundle metadata')
            if lid == 19:
                base_plan, base_audit, base_earth = plan, audit, earth
            else:
                changed, matches = _bindings_match(plan, audit, base_plan, base_audit, arm)
                if (changed != meta['changed_blobs'] or not matches or earth != base_earth):
                    raise ValueError(f'{arm}/{name}: compiled cross-layer Boot or payload mapping changed')
            exact, residual = _sample_refs(stage, arm, lid)
            moduli = read(stage/arm/'packages'/name/'config/moduli.json')
            runs = {}
            for i, tag in enumerate(REP4_TAGS):
                dest = directory/tag
                fixture = read(dest/'fixture.json')
                if fixture != _bound_fixture(stage, arm, lid, tag, plan):
                    raise ValueError(f'{arm}/{name}/{tag}: frozen fixture payload differs')
                score = _score_run(dest, fixture, exact[i], residual[i], manifest[i], ids, moduli,
                                   arm, _independent_trace)
                on_device = recorded['arms'][arm][name]['runs'][tag]
                if arm == ARM_ATTN and not _compare_metrics(score['delta'], on_device['delta']):
                    raise ValueError(f'{arm}/{name}/{tag}: independent attention update score differs')
                fields = {k: v for k, v in score.items() if k != 'delta'}
                if not _compare_metrics(fields, {k: v for k, v in on_device.items() if k != 'delta'}):
                    raise ValueError(f'{arm}/{name}/{tag}: independent block score differs')
                runs[tag] = score
            log.append(f'{arm}/{name}: 4 decodes and {4*GRAPH[arm][0]} native Boot events passed')
            models[arm][name] = dict(compilation=meta, runs=runs)
    verified = stage_verdict(models, signatures)
    fields = ('status', 'samples', 'native_boots', 'formal_security', 'original_tolerance_passed_count',
              'gates', 'templates')
    if any(recorded[k] != verified[k] for k in fields) or (verified['samples'], verified['native_boots']) != (28, 552):
        raise ValueError('Independent deep-block verdict differs')
    log.extend(('5 zero-compile cross-layer bindings passed',
                '16 attention residual and pure update comparisons passed', verified['status']))
    with (output/'a800-verification.log').open('x') as stream:
        stream.write('\n'.join(log) + '\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac, a800 = commands.add_parser('mac'), commands.add_parser('a800')
    verify = commands.add_parser('verify_a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for name in ('output', 'model', 'weights', 'r23a'):
        mac.add_argument('--'+name, type=absolute, required=True)
    mac.add_argument('--component', choices=COMPONENTS)
    for name in ('root', 'hecate-opt', 'runner'):
        a800.add_argument('--'+name, type=absolute, required=True)
    verify.add_argument('--output', type=absolute, required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        _a800(args)
    elif args.command == 'verify_a800':
        print(verify_a800(args.output)['status'])
    else:
        if sys.platform != 'darwin':
            parser.error('R24a Mac workers require the Mac RSS guard')
        _mac(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

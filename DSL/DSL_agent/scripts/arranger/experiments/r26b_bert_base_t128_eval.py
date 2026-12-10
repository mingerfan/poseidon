"""R26b skewed BERT-base attention, direct rotations, and FFN512 evaluation."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np

LENGTH, WIDTH, FFN_WIDTH, HEADS, DH, SLOTS, DENSE_STRIDE = 128, 768, 3072, 12, 64, 32768, 256
FFN_SHARD_WIDTH = 512
ARM_CORE_ATTN = 'bert-base-core-attn-l0-template-direct'
ARM_O_LN1 = 'bert-base-o-res-ln1-l0-template-direct'
ARM_FFN512 = 'bert-base-ffn512-l0-template-direct'
ARMS = (ARM_CORE_ATTN, ARM_O_LN1, ARM_FFN512)
INSTANCES = {
    ARM_CORE_ATTN: (('layer_0', 0, 0), ('layer_1', 1, 0)),
    ARM_O_LN1: (('layer_0', 0, 0), ('layer_1', 1, 0)),
    ARM_FFN512: (('l0_s0', 0, 0), ('l0_s1', 0, 1), ('l1_s0', 1, 0)),
}
ARM_SHORT = dict(zip(ARMS, ('core_attn', 'o_ln1', 'ffn512'), strict=True))
REP4_TAGS = ('p10', 'p35', 'p65', 'p95')
COMPONENTS = ('profile_l01', 'calibrate_l01', 'heldout_l01',
              *(f'repack_{short}' for short in ARM_SHORT.values()), *ARMS)
TEMPLATE = dict(rotation_policy='direct', s2c_lazy_rescale=True, s2c_alap_levels=True)
BOOT_PROFILE = 's2c-first-degree59-da2-q50p25'
LIMITS = {ARM_CORE_ATTN: (34, 10, 96, 9000, 56), ARM_O_LN1: (4, 6, 56, 1000, 54),
          ARM_FFN512: (4, 3, 56, 1350, 64)}
ENCODE_LIMITS = dict(zip(ARMS, (1500, 4700, 6500), strict=True))
ROTATION_LIMITS = dict(zip(ARMS, (2200, 220, 260), strict=True))
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
L2 = tuple(f'{reference}_{scope}_relative_l2' for reference in ('approx', 'exact') for scope in ('all', 'active'))
COSINE = tuple(f'{reference}_{scope}_cosine' for reference in ('approx', 'exact') for scope in ('all', 'active'))


def _short(arm):
    return ARM_SHORT[arm]


def _label(arm, instance):
    return f'{_short(arm)}_{instance}'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def _template_instance(arm):
    return INSTANCES[arm][0][0]


def _payload_gate(arm, changed, encodes):
    return changed > 0 if arm == ARM_CORE_ATTN else changed >= .90 * encodes


def _weights_path(output, arm, layer):
    return output/'weights'/f'{_label(arm, layer)}.npz'


def _program_path(output, arm, layer):
    return output/f'{_label(arm, layer)}.ptdsl'


def _frozen_path(output, arm, layer):
    return output/f'{_label(arm, layer)}_approx.json'


def _layer_weights(model):
    from safetensors import safe_open

    from arranger.experiments import r26a_bert_base_t128_eval as previous

    pairs = {
        previous.ARM_ATTN: {
            **{f'attn.{name}.{key}': f'attention.{branch}.{layer}.{suffix}'
               for name, branch, layer in (('q', 'self', 'query'), ('k', 'self', 'key'),
                                           ('v', 'self', 'value'), ('o', 'output', 'dense'))
               for key, suffix in (('w', 'weight'), ('b', 'bias'))},
            'ln1.w': 'attention.output.LayerNorm.weight', 'ln1.b': 'attention.output.LayerNorm.bias',
        },
        previous.ARM_FFN: {
            'ffn.w1': 'intermediate.dense.weight', 'ffn.b1': 'intermediate.dense.bias',
            'ffn.w2': 'output.dense.weight', 'ffn.b2': 'output.dense.bias',
            'ln2.w': 'output.LayerNorm.weight', 'ln2.b': 'output.LayerNorm.bias',
        },
    }
    with safe_open(str(model/'hf/model.safetensors'), framework='numpy') as archive:
        return [{arm: {key: archive.get_tensor(f'bert.encoder.layer.{layer}.{suffix}')
                       for key, suffix in mapping.items()} for arm, mapping in pairs.items()}
                for layer in range(2)]


def _module_source(arm, attention, gelu_range=None):
    from arranger.experiments import r26a_bert_base_t128_eval as previous

    if arm == ARM_FFN512:
        source = previous._module_source(previous.ARM_FFN256, {previous.ARM_ATTN: attention},
                                         gelu_range=gelu_range)
        return source.replace(previous.FFN256_MODEL, 'bert_base_ffn512', 1)
    previous_arm = previous.ARM_CORE_ATTN if arm == ARM_CORE_ATTN else previous.ARM_O_LN1
    return previous._module_source(previous_arm, {previous.ARM_ATTN: attention})


def _counts(weights):
    from unittest.mock import patch

    from arranger.experiments import r26a_bert_base_t128_eval as previous
    from arranger.backends.streaming_count import StreamingCountBackend
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program
    from arranger.kernels import transformer as kernel
    from arranger.lower import lower

    def count(program, bound):
        backend = StreamingCountBackend(SLOTS)
        lower(program, bound, backend)
        stats = backend.stats()
        return dict(mul_cc=stats['counts']['mul_cc'], rotations=stats['counts']['rot'],
                    additions=stats['counts']['add'], nodes=stats['ops_total'],
                    direct_keys=len({step % SLOTS for step in stats['rot_steps']} - {0}))

    attention = previous._source(previous.ARM_ATTN, steps=2)
    profile = PoseidonGpuProfile('s2c_q50p25')
    _, dense = _gpu_program(attention, profile, token_layout='multi_token')
    pack = dense.ops[0]
    if pack.attrs['gap'] != DENSE_STRIDE:
        raise ValueError('Dense L0 count program did not select stride 256')
    old = replace(dense, ops=(replace(pack, attrs=dict(pack.attrs, gap=2048)), *dense.ops[1:]))
    _, core = _gpu_program(_module_source(ARM_CORE_ATTN, attention), profile, token_layout='multi_token')
    with patch.object(kernel, '_multi_matmul_chunked', kernel._multi_matmul_chunked_diag):
        reference = count(core, {})
    old_counts, dense_counts, skew = count(old, weights), count(dense, weights), count(core, {})
    full_mul = old_counts['mul_cc'] / dense_counts['mul_cc']
    full_rot = old_counts['rotations'] / dense_counts['rotations']
    core_rot = reference['rotations'] / skew['rotations']
    return dict(full_layouts={'2048': old_counts, '256': dense_counts},
                core_layouts={'diagonal': reference, 'skewed': skew},
                reductions=dict(full_mul_cc=full_mul, full_rotations=full_rot, core_rotations=core_rot),
                passed=(full_mul >= 12 and full_rot >= 35 and core_rot >= 3
                        and reference['mul_cc'] == skew['mul_cc']))


def _profile_l01(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as previous
    from arranger.transformer_tensor import run

    manifest = read(args.model/'split_manifest.json')
    if (manifest['calibration_split'], manifest['heldout_split'], manifest['confirm_sample_reads'],
            manifest['report_sample_reads']) != ('train[0:256]', 'train[256:512]', 0, 0):
        raise ValueError('Invalid BERT calibration/heldout partition')
    bound = _layer_weights(args.model)
    counts = _counts(bound[0][previous.ARM_ATTN])
    write(args.output/'layout-counts.json', counts)
    if not counts['passed']:
        raise ValueError(f"R26b layout count reductions missed the gate: {counts['reductions']}")
    ranges = [{arm: {} for arm in previous.BLOCKS} for _ in bound]
    programs = {arm: parse(previous._source(arm)) for arm in previous.BLOCKS}
    fields = ('attn', 'ffn', 'q', 'k', 'v', 'ctx')
    inputs = args.output/'exact-inputs'
    inputs.mkdir(parents=True)
    for split, short in (('calibration', 'cal'), ('heldout', 'held')):
        samples = previous._data(args.model, split)
        with ExitStack() as files:
            streams = {(name, layer): files.enter_context((inputs/f'{short}_{name}_l{layer}.npy').open('wb'))
                       for name in fields for layer in range(2)}
            for stream in streams.values():
                np.lib.format.write_array_header_1_0(
                    stream, dict(descr=np.dtype(np.float64).str, fortran_order=False, shape=(256, LENGTH, WIDTH)))

            def save_projection(op, value):
                name = {'q': 'q', 'k': 'k', 'v': 'v', 'a': 'ctx'}.get(op.outputs[0])
                if name is not None:
                    np.asarray(value, dtype=np.float64).tofile(streams[name, layer])

            for index in range(0, 256, 4):
                section = slice(index, index+4)
                state, mask = samples['x'][section], samples['mask'][section]
                for layer in range(2):
                    for arm in previous.BLOCKS:
                        is_attention = arm == previous.ARM_ATTN
                        np.asarray(state, dtype=np.float64).tofile(streams['attn' if is_attention else 'ffn', layer])
                        arrays = dict(x=state, mask=mask) if is_attention else dict(x=state)
                        state = run(programs[arm], bound[layer][arm], arrays, act_mode='exact',
                                    observer=previous._ranges(ranges[layer][arm]) if split == 'calibration' else None,
                                    step_observer=save_projection if is_attention else None)
        del samples
    weights = args.output/'weights'
    weights.mkdir()
    for layer in range(2):
        np.savez(weights/f'attn_l{layer}.npz', **bound[layer][previous.ARM_ATTN])
    for arm, arm_instances in INSTANCES.items():
        for name, layer, shard in arm_instances:
            if arm == ARM_FFN512:
                full = bound[layer][previous.ARM_FFN]
                if (full['ffn.w1'].shape != (FFN_WIDTH, WIDTH) or full['ffn.b1'].shape != (FFN_WIDTH,)
                        or full['ffn.w2'].shape != (WIDTH, FFN_WIDTH)):
                    raise ValueError('Unexpected BERT-base FFN projection shape')
                channel = slice(shard * FFN_SHARD_WIDTH, (shard + 1) * FFN_SHARD_WIDTH)
                named = {'ffn.w1': full['ffn.w1'][channel], 'ffn.b1': full['ffn.b1'][channel],
                         'ffn.w2': full['ffn.w2'][:, channel]}
            else:
                previous_arm = previous.ARM_CORE_ATTN if arm == ARM_CORE_ATTN else previous.ARM_O_LN1
                named = previous._module_weights(previous_arm, bound[layer], shard)
            np.savez(_weights_path(args.output, arm, name), **named)
    write(args.output/'layer01-profile.json', ranges)
    return dict(layers=2, samples=256, counts=counts)


def _layer_calibration(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as previous
    from arranger.transformer_tensor import run

    output = args.output
    profiles = read(output/'layer01-profile.json')
    masks = previous._data(args.model, 'calibration')['mask']
    attention_sources = []
    for layer in range(2):
        parameters = previous._attention_parameters(profiles[layer][previous.ARM_ATTN], adaptive=False)
        program = parse(previous._source(previous.ARM_ATTN, **parameters))
        with np.load(output/'weights'/f'attn_l{layer}.npz', allow_pickle=False) as archive:
            weights = {key: archive[key] for key in archive.files}
        x = previous._cached_input(output, 'cal', previous.ARM_ATTN, layer)
        ranges = {}
        for start in range(0, 256, 4):
            section = slice(start, start+4)
            run(program, weights, dict(x=x[section], mask=masks[section]), act_mode='exact',
                observer=previous._ranges(ranges))
        attention_sources.append(previous._source(previous.ARM_ATTN, **previous._finish_attention(parameters, ranges)))
    for arm, arm_instances in INSTANCES.items():
        for name, layer, _ in arm_instances:
            source = _module_source(arm, attention_sources[layer], profiles[layer][previous.ARM_FFN]['act'])
            source, _, table = previous._freeze(source)
            _program_path(output, arm, name).write_text(source)
            write(_frozen_path(output, arm, name), table)
    return dict(arms=list(ARMS), layers=[0, 1], calibration_samples=256)


def _module_inputs(output, split, arm, layer, masks):
    from arranger.experiments import r26a_bert_base_t128_eval as previous

    if arm == ARM_FFN512:
        return dict(x=previous._cached_input(output, split, previous.ARM_FFN, layer))
    previous_arm = previous.ARM_CORE_ATTN if arm == ARM_CORE_ATTN else previous.ARM_O_LN1
    return previous._module_inputs(output, split, previous_arm, layer, masks)


def _heldout(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as previous
    from arranger.transformer_tensor import run

    output = args.output
    masks = previous._data(args.model, 'heldout')['mask']
    reps = previous._rep4(masks)
    selected = [r['position'] for r in reps]
    write(output/'rep4_manifest.json', reps)
    refs = output/'refs'
    refs.mkdir()
    np.save(refs/'rep4_mask.npy', masks[selected], allow_pickle=False)
    bounds = {ARM_CORE_ATTN: (.005, .006, 4), ARM_O_LN1: (.0005, .001, 1),
              ARM_FFN512: (.005, .007, 1)}
    summaries = {}
    for arm, arm_instances in INSTANCES.items():
        for name, layer, _ in arm_instances:
            program = parse(_program_path(output, arm, name).read_text())
            table = read(_frozen_path(output, arm, name))
            with np.load(_weights_path(output, arm, name), allow_pickle=False) as archive:
                weights = {key: archive[key] for key in archive.files}
            arrays = _module_inputs(output, 'held', arm, layer, masks)
            metrics = dict(all=[], active=[])
            violations = Counter()
            exact_rows, approx_rows = {}, {}
            for start in range(0, 256, 2):
                section = slice(start, start+2)
                inputs = {key: array[section] for key, array in arrays.items()}
                exact = run(program, weights, inputs, act_mode='exact')
                approx = previous._frozen_forward(program, weights, inputs, table, violations)
                for i, (a, e, m) in enumerate(zip(approx, exact, masks[section], strict=True), start):
                    valid = m.astype(bool)
                    metrics['all'].append(previous._l2(a, e))
                    metrics['active'].append(previous._l2(a[valid], e[valid]))
                    if i in selected:
                        exact_rows[i], approx_rows[i] = e.copy(), a.copy()
            stem = _label(arm, name)
            for key, array in arrays.items():
                np.save(refs/f'{stem}_{key}.npy', array[selected], allow_pickle=False)
            np.save(refs/f'{stem}_exact.npy', np.stack([exact_rows[i] for i in selected]), allow_pickle=False)
            np.save(refs/f'{stem}_approx.npy', np.stack([approx_rows[i] for i in selected]), allow_pickle=False)
            values = {key: previous._distribution(rows) for key, rows in metrics.items()}
            med, maximum, points = bounds[arm]
            passed = (len(violations) == points and not any(violations.values())
                      and all(row['median'] <= med and row['max'] <= maximum for row in values.values()))
            summaries[stem] = dict(samples=256, relative_l2=values, violations=dict(violations), passed=passed)
            del arrays, weights
            gc.collect()
    write(output/'plaintext-quality.json', summaries)
    if not all(row['passed'] for row in summaries.values()):
        raise ValueError('BERT L0/L1 plaintext heldout quality or domain gate failed')
    return summaries


def _repack(args, arm):
    from arranger.dsl.parser import parse
    from arranger.export.gpu import repack_program
    from arranger.experiments.r26a_bert_base_t128_eval import _data

    output = args.output
    name = _template_instance(arm)
    with np.load(_weights_path(output, arm, name), allow_pickle=False) as archive:
        weights = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
    masks = _data(args.model, 'calibration')['mask'] if arm == ARM_CORE_ATTN else None
    inputs = {key: array[:16] for key, array in _module_inputs(output, 'cal', arm, 0, masks).items()}
    atten_mode, range_cap = ('xavg_int', .30) if arm == ARM_CORE_ATTN else ('xavg_sens', .36)
    package = repack_program(_program_path(output, arm, name).read_text(), weights, read(_frozen_path(output, arm, name)),
                             output/'repacked'/_short(arm), scale_mode='s2c_q50p25', token_layout='multi_token',
                             calibration_inputs=inputs, boot_atten_mode=atten_mode, boot_range_cap=range_cap,
                             atten_noise_weight=.05, latency_model='profile')
    plan = read(package/'config/refresh_plan.json')
    pack = parse((package/'program.ptdsl').read_text()).ops[0]
    info = dict(package=str(package.relative_to(output)), boots=plan['boots'],
                layout=pack.attrs['layout'], gap=pack.attrs['gap'], calibration_samples=16)
    write(output/f'repack_{_short(arm)}-metrics.json', info)
    if not (0 < info['boots'] <= LIMITS[arm][0] and info['gap'] == DENSE_STRIDE and info['layout'] == 'multi_token'):
        raise ValueError(f'{arm}: repack lost required dense layout or Boot budget')
    return info


def _packed_refs(output, arm, layer, package):
    from arranger.dsl.parser import parse
    from arranger.kernels.layout import MultiTokenLayout, pack_sequence
    from arranger.lower import pack_inputs

    program = parse((package/'program.ptdsl').read_text())
    stem = _label(arm, layer)
    arrays = [np.load(output/'refs'/f'{stem}_{p.name}.npy', mmap_mode='r', allow_pickle=False) for p in program.params]
    refs = np.load(output/'refs'/f'{stem}_approx.npy', mmap_mode='r', allow_pickle=False)
    out = MultiTokenLayout(SLOTS, LENGTH, WIDTH, DENSE_STRIDE)
    return [([x[0] for x in pack_inputs(program, [array[i:i+1] for array in arrays])],
             np.stack(pack_sequence(refs[i], out))) for i in range(4)]


def _emit(args, arm):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r26a_bert_base_t128_eval import _l2, _replay
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import (
        _rebound_tape, _template_payloads, build_rebind_package,
    )
    from arranger.export.template_reuse import capture_package_template

    output, short = args.output, _short(arm)
    repacked = read(output/f'repack_{short}-metrics.json')
    destination = output/'staged'/arm
    template = _template_instance(arm)
    base = destination/'packages'/template
    shutil.copytree(output/repacked['package'], base)
    trace = destination/'trace'
    weights = _weights_path(output, arm, template)
    # Use the same validated float64 weights for standalone export and template capture.
    for name, _, _ in INSTANCES[arm]:
        path = _weights_path(output, arm, name)
        with np.load(path, allow_pickle=False) as archive:
            named = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
        np.savez(path, **named)
        del named
    started = perf_counter()
    with (destination/'emit.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(base/'trace_model.py'), '--weights', str(weights),
                        '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels',
                        '--rotation-policy', 'direct'],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    wall = perf_counter()-started
    tape = _trace_instructions(trace/'trace_model.mlir.gz')
    boots = read(trace/'agent_boot_trace.json')
    ops = Counter(row[1] for row in tape[0])
    rotations = read(trace/'trace_rotation_summary.json')['distinct_offsets']
    n_inputs = len({value for _, _, operands, _ in tape[0] for value in operands if value.startswith('%arg')})
    graph = (len(boots), ops['mulcc'], ops['rescalec'], ops['rotatec'], rotations,
             sum(row.get('atten_factor', 1) for row in boots))
    report = dict(graph=graph, inputs=n_inputs, outputs=len(tape[2]), encodes=ops['encode'], emit_wall_s=wall,
                  layers={}, gates={})
    write(destination/'graph.json', report)
    if not (len(boots) == ops['bootstrapc'] == repacked['boots']
            and n_inputs == LIMITS[arm][1] and len(tape[2]) == 3 and rotations <= LIMITS[arm][2]
            and 0 < ops['encode'] <= ENCODE_LIMITS[arm] and ops['rotatec'] <= ROTATION_LIMITS[arm]):
        raise ValueError(f'{arm}: emitted graph missed its gate: {report}')
    with TemporaryDirectory(prefix='constants-', dir=destination) as temporary:
        payloads = Path(temporary)/'all-encodes.f64'
        structure = (tape[0], tape[2], tape[3])
        _template_payloads(tape, payloads)
        first_refs = _packed_refs(output, arm, template, base)
        cases = {template: _replay(tape, first_refs, destination/'samples'/template)}
        bindings = {}
        quantization = _quantize_trace(tape)
        quantization['relative_l2'] = {tag: _l2(_replay_trace(tape, inputs)[0], expected)
                                       for tag, (inputs, expected) in zip(REP4_TAGS, first_refs, strict=True)}
        write(output/f'sparse-encode-audit-{short}.json', quantization)
        del tape
        gc.collect()
        if (quantization['worst']['max_abs'] > 5e-5 or
                max(quantization['relative_l2'].values()) > .002):
            raise ValueError(f'{arm}: 28-bit encode or quantized replay gate failed')
        captured = capture_package_template(base, weights, **TEMPLATE)
        signature = captured['structure_signature']
        if captured['encode_count'] != ops['encode'] or captured['earth_boots'] != boots:
            raise ValueError(f'{arm}: template capture differs from emitted L0')
        del captured
        gc.collect()
        for name, _, _ in INSTANCES[arm][1:]:
            target = destination/'packages'/name
            build_rebind_package(base, _program_path(output, arm, name).read_text(),
                                 read(_frozen_path(output, arm, name)), target)
            captured = capture_package_template(target, _weights_path(output, arm, name), **TEMPLATE)
            if (captured['structure_signature'] != signature or captured['encode_count'] != ops['encode']
                    or captured['earth_boots'] != boots):
                raise ValueError(f'{arm}/{name}: template structure or Boot contract differs')
            rebound, changed = _rebound_tape(structure, captured, payloads)
            bindings[name] = dict(changed_encodes=changed, replace_fraction=changed / captured['encode_count'])
            if not _payload_gate(arm, changed, captured['encode_count']):
                raise ValueError(f'{arm}/{name}: only {bindings[name]["replace_fraction"]:.2%} changed encode payloads')
            cases[name] = _replay(rebound, _packed_refs(output, arm, name, target), destination/'samples'/name)
            del rebound, captured
            gc.collect()
    report.update(template_signature=signature, bindings=bindings, layers=cases, quantization=quantization)
    write(destination/'graph.json', report)
    if not all(row['math_pass'] and row['max_boot_peak'] <= .85 and row['sites'] == len(boots)
               and row['sites_over_0p90'] == row['sites_over_1p00'] == 0
               for case in cases.values() for row in case.values()):
        raise ValueError(f'{arm}: independent replay or Boot peak gate failed')
    return report


def _worker(args):
    commands = {'profile_l01': _profile_l01, 'calibrate_l01': _layer_calibration,
                'heldout_l01': _heldout}
    handlers = {f'repack_{_short(arm)}': (_repack, arm) for arm in ARMS}
    handlers.update({arm: (_emit, arm) for arm in ARMS})
    record = dict(component=args.component)
    started = perf_counter()
    try:
        if args.component in commands:
            metrics = commands[args.component](args)
        else:
            handler, arm = handlers[args.component]
            metrics = handler(args, arm)
        record.update(status='complete', metrics=metrics)
    except Exception as error:
        record.update(status='blocked', error=str(error), error_type=type(error).__name__)
        raise
    finally:
        record.update(wall_s=perf_counter()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{args.component}.json', record)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if sys.platform != 'darwin' or any(os.environ.get(name) != '1' for name in THREADS):
        raise ValueError('R26b Mac components require Darwin and the locked single-thread environment')
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', '-m', 'arranger.experiments.r26b_bert_base_t128_eval',
               '_worker', '--model', str(args.model), '--output', str(args.output)]
    components = {}
    for component in COMPONENTS:
        print(f'{component} starting', flush=True)
        result = components[component] = run_component(args.output, command, component)
        print(f"{component} {result['status']} RSS {result['guard_peak_rss_bytes']/2**30:.3f} GiB", flush=True)
        if result['status'] != 'complete':
            break
    passed = len(components) == len(COMPONENTS) and all(x['status'] == 'complete' for x in components.values())
    summary = dict(status='R26B_MAC_PASS' if passed else 'R26B_MAC_BLOCKED', components=components,
                   confirm_sample_reads=0, report_sample_reads=0, formal_security='NOT_MET')
    if passed:
        stage = args.output/'stage'
        stage.mkdir()
        for arm in ARMS:
            shutil.copytree(args.output/'staged'/arm, stage/arm)
        for name in ('refs', 'weights'):
            shutil.copytree(args.output/name, stage/name)
        shutil.copy2(args.output/'rep4_manifest.json', stage/'rep4_manifest.json')
        write(stage/'selection.json', dict(status='R26B_MAC_PASS', arms={arm: components[arm]['metrics'] for arm in ARMS}))
    write(args.output/'mac-summary.json', summary)
    print(summary['status'], flush=True)
    return 0 if passed else 1


def stage_verdict(arms, selection):
    from arranger.experiments.r26a_bert_base_t128_eval import _distribution

    if set(arms) != set(ARMS) or set(selection) != set(ARMS):
        raise ValueError('Three independently verified R26b arms are required')
    summaries, gates = {}, {}
    native = original = samples = 0
    bundles = set()
    for arm in ARMS:
        expected = selection[arm]
        boots, _, _, _, keys, _ = expected['graph']
        rows = arms[arm]
        names = [name for name, _, _ in INSTANCES[arm]]
        if set(rows) != set(names):
            raise ValueError(f'{arm}: missing or unexpected target instances')
        all_runs, medians, rebind_times = [], {}, {}
        for position, name in enumerate(names):
            compilation, runs = rows[name]['compilation'], rows[name]['runs']
            bundle = compilation['bundle_id']
            if (not bundle or bundle in bundles or compilation['hecate_opt_invocations'] != int(position == 0)
                    or compilation['boot_count'] != boots or compilation['encode_count'] != expected['encodes']
                    or (position and (compilation['structure_signature'] != expected['template_signature']
                                     or not _payload_gate(arm, compilation['changed_blobs'], compilation['encode_count'])
                                     or compilation['boot_contract_match'] is not True))
                    or set(runs) != set(REP4_TAGS)):
                raise ValueError(f'{arm}/{name}: rejected compilation or template binding')
            bundles.add(bundle)
            values = list(runs.values())
            if any(row['native_boot_instructions'] != boots or row['host_boot_instructions'] != 0
                   or row['secret_key_assisted_refresh'] is not False or not row['boot_trace_passed']
                   or row['rotation_keys'] != keys for row in values):
                raise ValueError(f'{arm}/{name}: rejected native Boot trace')
            medians[name] = float(np.median([v['online_execution_ms'] for v in values]))
            all_runs.extend(values)
            if position:
                rebind_times[name] = compilation['rebind_and_audit_wall_s']
        base = rows[names[0]]['compilation']['total_compile_and_audit_s']
        if min(base, *rebind_times.values()) <= 0:
            raise ValueError(f'{arm}: invalid offline execution time')
        speedups = {name: base / wall for name, wall in rebind_times.items()}
        ratios = {k: _distribution([r[k] for r in all_runs]) for k in L2}
        min_cosine = min(r[k] for r in all_runs for k in COSINE)
        imag_abs = max(r['max_abs_imag'] for r in all_runs)
        imag_rel = max(r['rel_max_imag'] for r in all_runs)
        peak = max(r['allocated_peak_bytes'] for r in all_runs)
        samples += len(all_runs)
        native += sum(r['native_boot_instructions'] for r in all_runs)
        original += sum(r['original_tolerance_passed'] for r in all_runs)
        summaries[arm] = dict(boot_count=boots, online_median_ms=medians, allocated_peak_bytes=peak,
                              compile_and_audit_s=base, rebind_and_audit_s=rebind_times, rebind_speedup=speedups,
                              l2=ratios, min_cosine=min_cosine, rel_max_imag=imag_rel, max_abs_imag=imag_abs)
        med_l2, max_l2, cosine = (.005, .015, .9995) if arm == ARM_O_LN1 else (.01, .025, .999)
        template_gate = min(speedups.values()) >= (1.8 if arm == ARM_CORE_ATTN else 2.5)
        if arm == ARM_CORE_ATTN:
            template_gate &= max(rebind_times.values()) <= 8.0
        imag_limit = .002 if arm == ARM_CORE_ATTN else .001
        gates[arm] = dict(template=template_gate, cosine=min_cosine >= cosine,
                          l2=all(r['median'] <= med_l2 and r['max'] <= max_l2 for r in ratios.values()),
                          imaginary=imag_rel <= imag_limit and imag_abs <= .01,
                          online=max(medians.values()) <= LIMITS[arm][3], memory=peak <= LIMITS[arm][4]*2**30)
    composition = {ARM_CORE_ATTN: 1, ARM_O_LN1: 4, ARM_FFN512: 6}
    online_ms = sum(summaries[arm]['online_median_ms'][_template_instance(arm)] * count
                    for arm, count in composition.items())
    speedup = 24203.489074 / online_ms
    composition_pass = online_ms <= 18000 and speedup >= 1.30
    complete = composition_pass and all(all(row.values()) for row in gates.values())
    return dict(status='R26B_A800_COMPLETE' if complete else 'R26B_A800_COMPLETE_PARTIAL',
                samples=samples, native_boots=native, zero_compile_rebindings=4, original_tolerance_passed_count=original,
                formal_security='NOT_MET', gates=gates, summaries=summaries,
                comparison=dict(
                    r26b=dict(online_ms=online_ms, speedup_vs_r26a=speedup, passed=composition_pass,
                              native_boots=sum(summaries[arm]['boot_count'] * count for arm, count in composition.items()),
                              scope='single-layer estimate: CoreAttn + 4 O/Res/LN1 + 6 FFN512'),
                    r26a=dict(online_ms=24203.489074, native_boots=47),
                    benchmark_v6=dict(single_layer_s=6.304, full_12layer_s=76.417, boots_per_layer=23,
                                      max_abs_single=37.94, max_abs_full=27322, original_tolerance='FAIL'),
                    benchmark_packed=dict(single_layer_s=5.391, full_12layer_s=64.858, boots_per_layer=23,
                                          max_abs_single=61.54, max_abs_full=28789.56, original_tolerance='FAIL'),
                    cerium=dict(single_layer_s=6.059, full_12layer_s=None)))


def _selection(stage):
    selection = read(stage/'selection.json')
    if selection['status'] != 'R26B_MAC_PASS' or set(selection['arms']) != set(ARMS):
        raise ValueError('R26B_MAC_PASS with three arms is required')
    reps = read(stage/'rep4_manifest.json')
    if tuple(row['tag'] for row in reps) != REP4_TAGS or len({row['position'] for row in reps}) != 4:
        raise ValueError('Invalid REP4 manifest')
    return selection['arms'], reps


def _plan_evidence(directory, arm, expected):
    path, = directory.glob('*.runtime-plan.json')
    plan = read(path)
    audit = read(directory/'runtime-plan-only-audit.json')
    native = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    compiled = Counter((str(row['ordinal']), str(row['output'])) for row in plan['execution'] if row.get('op') == 'boot')
    if (plan['format_version'] not in (2, 3) or plan.get('waterline') or compiled != native
            or audit['boot_count'] != sum(native.values()) or len(native) != expected['graph'][0]
            or len(plan['external_inputs']) != LIMITS[arm][1] or len(plan['final_outputs']) != 3
            or not any(row['kind'] == 'release' for row in plan['execution'])):
        raise ValueError(f'{arm}: invalid eager runtime plan and audit')
    return path, plan, audit, native


def _payloads(plan):
    return [row['payload']['content'] for phase in ('initialization', 'execution') for row in plan[phase]
            if row['kind'] == 'encode' and row['payload']['kind'] == 'bundle']


def _compile(args, stage, arm, package, target, expected):
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = stage/arm/'trace/trace_model.mlir.gz'
    compiled = target/'compiled'
    started = perf_counter()
    argv = package_argv(package, args.hecate_opt, trace, compiled, compile_profile='release',
                        elide_large_attrs=True, omit_debuginfo=True)
    sys.path.insert(0, str(package))
    try:
        with (target/'compiler.log').open('x') as log:
            code, wall, _ = run_compilation(package, trace, compiled, argv, audit='off', log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{arm}: locked hecate-opt failed with exit {code}')
    audit_start = perf_counter()
    audit_compile_runtime_plan_only(trace, compiled, package, audit_path=compiled/'runtime-plan-only-audit.json')
    path, plan, audit, native = _plan_evidence(compiled, arm, expected)
    shutil.copy2(trace.parent/'agent_boot_trace.json', compiled)
    bundle, = compiled.glob('*.bundle')
    if (bundle/'data.bin').stat().st_size > 8*2**30:
        raise ValueError(f'{arm}: compiled plaintext bundle exceeds 8 GiB')
    if len(_payloads(plan)) != expected['encodes']:
        raise ValueError(f'{arm}: compiled encode count changed')
    meta = dict(hecate_opt_invocations=1, hecate_compile_s=wall, audit_s=perf_counter()-audit_start,
                total_compile_and_audit_s=perf_counter()-started, boot_count=audit['boot_count'],
                encode_count=len(_payloads(plan)), bundle_id=plan['plaintext_bundle']['id'])
    return path, bundle, plan, audit, native, meta


def _binding_metrics(plan, audit, old_plan, old_audit):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _audit_key

    changes = sum(a != b for a, b in zip(_payloads(plan), _payloads(old_plan), strict=True))
    matches = list(map(_audit_key, audit['boots'])) == list(map(_audit_key, old_audit['boots']))
    return dict(changed_blobs=changes, boot_contract_match=matches)


def _rebind(stage, arm, name, package, target, expected, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.export.template_reuse import rebind_compiled_template

    report = rebind_compiled_template(template[0], expected['template_signature'], package,
                                      _weights_path(stage, arm, name), target/'rebound',
                                      bundle_id=f'{arm}-{name}', audit=True, **TEMPLATE)
    path, plan, audit, native = _plan_evidence(target/'rebound', arm, expected)
    if (report['bundle_dir']/'data.bin').stat().st_size > 8*2**30:
        raise ValueError(f'{arm}/{name}: rebound plaintext bundle exceeds 8 GiB')
    meta = dict(_binding_report(report), hecate_opt_invocations=0, bundle_id=plan['plaintext_bundle']['id'],
                **_binding_metrics(plan, audit, template[2], template[3]))
    if (meta['bundle_id'] == template[-1]['bundle_id'] or not meta['boot_contract_match']
            or not _payload_gate(arm, meta['changed_blobs'], meta['encode_count'])):
        raise ValueError(f'{arm}: rebound Boot or payload gate failed')
    return path, report['bundle_dir'], plan, audit, native, meta


def _bound_fixture(stage, arm, name, tag, plan):
    fixture = read(stage/arm/'samples'/name/f'{tag}.json')
    for field, keys in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
        for row, key in zip(fixture[field], plan[keys], strict=True):
            row['value_id'] = key
    return fixture


def _score_device(stage, arm, name, index, directory, fixture, native, moduli, expected, trace_reader):
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _runtime_metrics
    from arranger.experiments.r26a_bert_base_t128_eval import _score_slots

    report = read(directory/'report.json')
    operators, observed = trace_reader(directory/'runtime-trace.csv.rank0.csv')
    boots, keys = expected['graph'][0], expected['graph'][4]
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != boots
            or observed != native or len(set(report['rotation_key_basis'])) != keys
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS'):
        raise ValueError(f'{directory}: native Boot traces or locked context disagree')
    stem = _label(arm, name)
    exact = np.load(stage/'refs'/f'{stem}_exact.npy', mmap_mode='r', allow_pickle=False)[index]
    mask = np.load(stage/'refs'/'rep4_mask.npy', mmap_mode='r', allow_pickle=False)[index].astype(bool)
    return dict(_score_slots(fixture, read(directory/'decoded.json'), exact, mask), **_runtime_metrics(report, operators))


def _resolve_visible_gpu(environ):
    keys = ('CUDA_VISIBLE_DEVICES', 'SLURM_STEP_GPUS', 'SLURM_JOB_GPUS')
    device = next((environ[key].strip() for key in keys if key in environ), '')
    gpu_uuid = r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}'
    if not re.fullmatch(rf'(?:[0-9]+|{gpu_uuid})', device):
        raise ValueError('Expected one visible GPU index or UUID')
    return device


def _gpu_precheck(args):
    import getpass
    import socket

    job = os.environ.get('SLURM_JOB_ID')
    if not job or not job.isdecimal():
        raise ValueError('Run within the existing A800 Slurm job')
    rows = subprocess.check_output(['squeue', '-h', '-j', job, '-o', '%u|%T|%N'], text=True).splitlines()
    user, state, nodes = rows[0].split('|') if len(rows) == 1 else ('', '', '')
    if (user, state, nodes) != (getpass.getuser(), 'RUNNING', socket.gethostname().split('.')[0]):
        raise ValueError('Current process is outside the running user allocation')
    if any(not path.is_file() or not os.access(path, os.X_OK) for path in (args.hecate_opt, args.runner)):
        raise ValueError('Locked A800 compiler or runner is unavailable')
    device = _resolve_visible_gpu(os.environ)
    gpu = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=name,uuid',
                                   '--format=csv,noheader'], text=True).strip()
    name, uuid = (item.strip() for item in gpu.split(','))
    if 'A800' not in name:
        raise ValueError(f'Allocated GPU is {name}')
    return job, nodes, device, uuid


def _settle(device):
    for _ in range(12):
        query = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=utilization.gpu,memory.free',
                                         '--format=csv,noheader,nounits'], text=True)
        util, free = map(int, query.split(','))
        if util <= 5 and free >= 40960:
            return
        sleep(5)
    raise ValueError('Allocated A800 failed to settle')


def _execute_runner(command, directory, uuid):
    query = ['nvidia-smi', f'--id={uuid}', '--query-gpu=memory.used,utilization.gpu',
             '--format=csv,noheader,nounits']
    peak = 0
    started = perf_counter()
    with (directory/'gpu-memory.csv').open('x') as samples, (directory/'runner.log').open('x') as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                while True:
                    row = subprocess.check_output(query, text=True, timeout=10)
                    used, utilization = map(int, row.split(','))
                    peak = max(peak, used)
                    samples.write(f'{used},{utilization}\n')
                    samples.flush()
                    if process.poll() is not None:
                        break
                    sleep(1)
            finally:
                if process.poll() is None:
                    process.kill()
    return process.returncode, perf_counter()-started, peak


def _run_device(args, stage, arm, name, package, target, compiled, expected, uuid):
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    path, bundle, plan, _, native, compilation = compiled
    write(target/'compilation.json', compilation)
    destinations = [target/tag for tag in REP4_TAGS]
    for tag, directory in zip(REP4_TAGS, destinations, strict=True):
        write(directory/'fixture.json', _bound_fixture(stage, arm, name, tag, plan))
    command = [str(args.runner), str(path), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', BOOT_PROFILE, '--rotation-limit', str(expected['graph'][4])]
    for flag, filename in (('--fixtures', 'fixture.json'), ('--reports', 'report.json'),
                       ('--decodeds','decoded.json'), ('--traces','runtime-trace.csv')):
        command.extend((flag, ','.join(str(d/filename) for d in destinations)))
    session = target/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, uuid)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0, 1):
        raise ValueError(f'{arm}/{name}: runner exited {code}')
    moduli = read(package/'config/moduli.json')
    rows = {}
    for i, (tag, directory) in enumerate(zip(REP4_TAGS, destinations, strict=True)):
        rows[tag] = _score_device(stage, arm, name, i, directory, read(directory/'fixture.json'),
                                  native, moduli, expected, _operator_trace)
        write(directory/'metrics.json', rows[tag])
    return dict(compilation=compilation, runs=rows, process_wall_s=wall, gpu_peak_mib=peak)


def _a800(args):
    root = args.root
    stage = root/'stage'
    selection, _ = _selection(stage)
    job, node, device, uuid = _gpu_precheck(args)
    result = dict(status='R26B_A800_BLOCKED', job=job, node=node, gpu_uuid=uuid, arms={}, profile=BOOT_PROFILE,
                  formal_security='NOT_MET', binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  confirm_sample_reads=0, report_sample_reads=0)
    try:
        for arm in ARMS:
            result['arms'][arm] = {}
            for name, _, _ in INSTANCES[arm]:
                target = root/'a800-evidence'/arm/name
                target.mkdir(parents=True)
                package = stage/arm/'packages'/name
                _settle(device)
                if name == _template_instance(arm):
                    template = compiled = _compile(args, stage, arm, package, target, selection[arm])
                    _settle(device)
                else:
                    compiled = _rebind(stage, arm, name, package, target, selection[arm], template)
                result['arms'][arm][name] = _run_device(args, stage, arm, name, package, target, compiled, selection[arm], uuid)
        result.update(stage_verdict(result['arms'], selection))
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)
    print(result['status'])


def _compare_verdict(expected, recorded, rel_tol=1e-12, abs_tol=1e-12):
    if type(expected) is not type(recorded):
        return False
    if isinstance(expected, dict):
        return expected.keys() == recorded.keys() and all(
            _compare_verdict(value, recorded[key], rel_tol, abs_tol) for key, value in expected.items())
    if isinstance(expected, list):
        return len(expected) == len(recorded) and all(
            _compare_verdict(a, b, rel_tol, abs_tol) for a, b in zip(expected, recorded, strict=True))
    if isinstance(expected, float):
        return (math.isfinite(expected) and math.isfinite(recorded)
                and math.isclose(expected, recorded, rel_tol=rel_tol, abs_tol=abs_tol))
    return expected == recorded


def verify_a800(output):
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _compare_metrics

    stage = output/'stage'
    selection, _ = _selection(stage)
    recorded = read(output/'a800-summary.json')
    rows, log = {}, []
    for arm in ARMS:
        rows[arm] = {}
        for name, _, _ in INSTANCES[arm]:
            directory = output/'a800-evidence'/arm/name
            template = name == _template_instance(arm)
            compiled = directory/('compiled' if template else 'rebound')
            _, plan, audit, native = _plan_evidence(compiled, arm, selection[arm])
            meta = read(directory/'compilation.json')
            bundle, = compiled.glob('*.bundle/manifest.json')
            earth = read(compiled/'agent_boot_trace.json')
            if (meta['bundle_id'] != read(bundle)['bundle_id'] or meta['bundle_id'] != plan['plaintext_bundle']['id']
                    or meta['encode_count'] != len(_payloads(plan)) or meta['boot_count'] != audit['boot_count']):
                raise ValueError(f'{arm}/{name}: bundle or Boot metadata differs')
            if template:
                original_plan, original_audit, original_earth = plan, audit, earth
            else:
                binding = _binding_metrics(plan, audit, original_plan, original_audit)
                if earth != original_earth or any(meta[k] != v for k, v in binding.items()):
                    raise ValueError(f'{arm}/{name}: independent compiled binding audit differs')
            moduli = read(stage/arm/'packages'/name/'config/moduli.json')
            scores = {}
            for i, tag in enumerate(REP4_TAGS):
                path = directory/tag
                fixture = read(path/'fixture.json')
                if fixture != _bound_fixture(stage, arm, name, tag, plan):
                    raise ValueError(f'{arm}/{name}/{tag}: frozen fixture differs')
                scores[tag] = _score_device(stage, arm, name, i, path, fixture, native, moduli,
                                            selection[arm], _independent_trace)
                if not _compare_metrics(scores[tag], recorded['arms'][arm][name]['runs'][tag]):
                    raise ValueError(f'{arm}/{name}/{tag}: independent decoded metrics differ')
            rows[arm][name] = dict(compilation=meta, runs=scores)
            log.append(f'{arm}/{name}: 4 decoded samples and {4*len(native)} native Boots verified')
    verdict = stage_verdict(rows, selection)
    if (not verdict.keys() <= recorded.keys()
            or not _compare_verdict(verdict, {key: recorded[key] for key in verdict})
            or verdict['samples'] != 28):
        raise ValueError('Independent R26b verdict differs')
    (output/'a800-verification.log').write_text('\n'.join([*log, '4 zero-compile rebindings verified', verdict['status']])+'\n')
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('mac', '_worker'):
        mode = commands.add_parser(name)
        mode.add_argument('--model', type=Path, required=True)
        mode.add_argument('--output', type=Path, required=True)
        if name == '_worker':
            mode.add_argument('--component', choices=COMPONENTS, required=True)
    device = commands.add_parser('a800')
    device.add_argument('--root', type=Path, required=True)
    device.add_argument('--hecate-opt', type=Path, required=True)
    device.add_argument('--runner', type=Path, required=True)
    verify = commands.add_parser('verify_a800')
    verify.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'verify_a800':
        return 0 if verify_a800(args.output) else 1
    return {'mac': _mac, '_worker': _worker, 'a800': _a800}[args.command](args)



if __name__ == '__main__':
    sys.exit(main())

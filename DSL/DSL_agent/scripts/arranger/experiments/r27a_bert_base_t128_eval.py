"""R27a feature-major BERT-base evaluation with locked GPU binaries."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np

from .r26c_bert_base_t128_eval import (
    BOOT_PROFILE, LAZY_MODES, REP4_TAGS, TEMPLATE, THREADS, _replay, read, write,
)

LENGTH, WIDTH, SLOTS, DENSE_STRIDE = 128, 768, 32768, 256
FFN_WIDTH = 1024
ARM_CORE_ATTN = 'core_attn'
ARM_LINEAR = 'linear768'
ARM_O_LN1 = 'o_res_ln1'
ARM_FFN = 'ffn1024'
ARM_LN2 = 'res_ln2'
ARMS = (ARM_CORE_ATTN, ARM_LINEAR, ARM_O_LN1, ARM_FFN, ARM_LN2)
LAZY_ARMS = (ARM_CORE_ATTN,)
LAYERS = (('layer_0', 0, None), ('layer_1', 1, None))
INSTANCES = {
    ARM_CORE_ATTN: LAYERS,
    ARM_LINEAR: (('l0_q', 0, 'q'), ('l0_k', 0, 'k'), ('l0_v', 0, 'v')),
    ARM_O_LN1: LAYERS,
    ARM_FFN: (('l0_s0', 0, 0), ('l0_s1', 0, 1), ('l1_s0', 1, 0)),
    ARM_LN2: LAYERS,
}
COMPONENTS = ('profile_l01', 'calibrate_l01', 'heldout_l01', 'layout_counts',
              *(f'repack_{arm}' for arm in ARMS), *ARMS)
BOOT_COUNTS = dict(zip(ARMS, (19, 0, 0, 4, 0), strict=True))
INPUT_COUNTS = dict(zip(ARMS, (10, 3, 6, 3, 6), strict=True))
COUNTS = {
    ARM_LINEAR: (2304, 90, 30),
    ARM_O_LN1: (2322, 106, 30),
    ARM_FFN: (6372, 210, 30),
    ARM_LN2: (18, 16, 8),
}
L2 = tuple(f'{ref}_{scope}_relative_l2' for ref in ('approx', 'exact') for scope in ('all', 'active'))
COSINE = tuple(key.replace('relative_l2', 'cosine') for key in L2)
DEFAULT_OUTPUT = Path('/tmp/poseidon-r14m2a2-retest.rf1hEqik/r27a')


def _short(arm):
    return arm


def _label(arm, instance):
    return f'{_short(arm)}_{instance}'


def _template_instance(arm):
    return INSTANCES[arm][0][0]


def _weights_path(output, arm, layer):
    return output/'weights'/f'{_label(arm, layer)}.npz'


def _program_path(output, arm, layer):
    return output/f'{_label(arm, layer)}.ptdsl'


def _frozen_path(output, arm, layer):
    return output/f'{_label(arm, layer)}_approx.json'


def _boot_count_ok(arm, boots):
    return boots == BOOT_COUNTS[arm]


def _module_source(arm, attention, ranges):
    from arranger.experiments import r26a_bert_base_t128_eval as previous

    header = attention.splitlines()[0]
    cipher = f'Cipher[1,{LENGTH},{WIDTH}]'
    if arm == ARM_CORE_ATTN:
        return previous._module_source(previous.ARM_CORE_ATTN, {previous.ARM_ATTN: attention})
    if arm == ARM_LINEAR:
        return f'''{header}
def r27a_linear768(x: {cipher}):
    h = pack(x, layout="token")
    y = linear(h, w=W["w"], b=W["b"], algo="bsgs")
    return y
'''
    if arm == ARM_FFN:
        low, high = ranges[previous.ARM_FFN]['act']
        return f'''{header}
def r27a_ffn1024(x: {cipher}):
    h = pack(x, layout="token")
    i = linear(h, w=W["ffn.w1"], b=W["ffn.b1"], algo="bsgs")
    g = act(i, fn="gelu", method="cheb", deg=63, domain={(low - .25, high + .25)})
    y = linear(g, w=W["ffn.w2"], algo="bsgs")
    return y
'''
    scope = previous.ARM_ATTN if arm == ARM_O_LN1 else previous.ARM_FFN
    lo, hi = ranges[scope]['rsqrt']
    norm = f'rsqrt_method="remez", rsqrt_domain={(.90 * lo, 1.15 * hi)}, rsqrt_deg=15, rsqrt_fit="relative"'
    if arm == ARM_O_LN1:
        return f'''{header}
def r27a_o_res_ln1(ctx: {cipher}, res: {cipher}):
    c = pack(ctx, layout="token")
    h = pack(res, layout="token")
    o = linear(c, w=W["o.w"], b=W["o.b"], algo="bsgs")
    r = add(o, h)
    y = layernorm(r, w=W["ln1.w"], b=W["ln1.b"], eps=1e-12, {norm})
    return y
'''
    return f'''{header}
def r27a_res_ln2(ffn: {cipher}, res: {cipher}):
    f = pack(ffn, layout="token")
    h = pack(res, layout="token")
    r = add(f, h)
    y = layernorm(r, w=W["ln2.w"], b=W["ln2.b"], eps=1e-12, {norm})
    return y
'''


def _module_inputs(output, split, arm, layer, masks):
    source = output/'exact-inputs'

    def load(field):
        return np.load(source/f'{split}_{field}_l{layer}.npy', mmap_mode='r', allow_pickle=False)

    if arm == ARM_CORE_ATTN:
        arrays = {p: load(p) for p in ('q', 'k', 'v')}
        arrays['mask'] = masks
        return arrays
    if arm == ARM_LINEAR:
        return dict(x=load('attn'))
    if arm == ARM_O_LN1:
        return dict(ctx=load('ctx'), res=load('attn'))
    if arm == ARM_FFN:
        return dict(x=load('ffn'))
    return dict(ffn=load('ffn_proj'), res=load('ffn'))


def _profile_l01(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as previous
    from arranger.experiments.r26b_bert_base_t128_eval import _layer_weights
    from arranger.transformer_tensor import run

    manifest = read(args.model/'split_manifest.json')
    if (manifest['calibration_split'], manifest['heldout_split'], manifest['confirm_sample_reads'],
            manifest['report_sample_reads']) != ('train[0:256]', 'train[256:512]', 0, 0):
        raise ValueError('Invalid BERT calibration/heldout partition')
    bound = _layer_weights(args.model)
    ranges = [{arm: {} for arm in previous.BLOCKS} for _ in bound]
    programs = {arm: parse(previous._source(arm)) for arm in previous.BLOCKS}
    fields = ('attn', 'ffn', 'q', 'k', 'v', 'ctx', 'ffn_proj')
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
                fields = {'q': 'q', 'k': 'k', 'v': 'v', 'a': 'ctx'} if is_attention else {'o': 'ffn_proj'}
                name = fields.get(op.outputs[0])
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
                                    step_observer=save_projection)
        del samples
    weights = args.output/'weights'
    weights.mkdir()
    for layer in range(2):
        np.savez(weights/f'attn_l{layer}.npz', **bound[layer][previous.ARM_ATTN])
    for arm, arm_instances in INSTANCES.items():
        for name, layer, projection in arm_instances:
            if arm == ARM_LINEAR:
                named = {key: bound[layer][previous.ARM_ATTN][f'attn.{projection}.{key}'] for key in ('w', 'b')}
            elif arm == ARM_LN2:
                named = {key: bound[layer][previous.ARM_FFN][key] for key in ('ln2.w', 'ln2.b')}
            elif arm == ARM_FFN:
                original = bound[layer][previous.ARM_FFN]
                section = slice(projection * FFN_WIDTH, (projection + 1) * FFN_WIDTH)
                named = {'ffn.w1': original['ffn.w1'][section], 'ffn.b1': original['ffn.b1'][section],
                         'ffn.w2': original['ffn.w2'][:, section]}
            else:
                previous_arm = previous.ARM_CORE_ATTN if arm == ARM_CORE_ATTN else previous.ARM_O_LN1
                named = previous._module_weights(previous_arm, bound[layer], None)
            np.savez(_weights_path(args.output, arm, name), **named)
    write(args.output/'layer01-profile.json', ranges)
    return dict(layers=2, samples=256)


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
        parameters.update(inv_degree=11, final_degree=30)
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
            source = _module_source(arm, attention_sources[layer], profiles[layer])
            source, _, table = previous._freeze(source)
            _program_path(output, arm, name).write_text(source)
            write(_frozen_path(output, arm, name), table)
    return dict(arms=list(ARMS), layers=[0, 1], calibration_samples=256)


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
    bounds = {ARM_CORE_ATTN: (.005, .006, 4), ARM_O_LN1: (1e-4, 1e-4, 1),
              ARM_LINEAR: (1e-4, 1e-4, 0), ARM_FFN: (1e-3, 2e-3, 1),
              ARM_LN2: (1e-4, 1e-4, 1)}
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
    masks = _data(args.model, 'calibration')['mask'] if arm in LAZY_ARMS else None
    inputs = {key: array[:16] for key, array in _module_inputs(output, 'cal', arm, 0, masks).items()}
    atten_mode, range_cap = ('xavg_int', .30) if arm in LAZY_ARMS else ('xavg_sens', .36)
    layout = 'multi_token' if arm == ARM_CORE_ATTN else 'multi_feature'
    package = repack_program(_program_path(output, arm, name).read_text(), weights, read(_frozen_path(output, arm, name)),
                             output/'repacked'/_short(arm), scale_mode='s2c_q50p25', token_layout=layout,
                             calibration_inputs=inputs, boot_atten_mode=atten_mode, boot_range_cap=range_cap,
                             atten_noise_weight=.05, latency_model='profile')
    plan = read(package/'config/refresh_plan.json')
    pack = parse((package/'program.ptdsl').read_text()).ops[0]
    info = dict(package=str(package.relative_to(output)), boots=plan['boots'],
                layout=pack.attrs['layout'], gap=pack.attrs['gap'], calibration_samples=16)
    write(output/f'repack_{_short(arm)}-metrics.json', info)
    if not (_boot_count_ok(arm, info['boots']) and info['gap'] == DENSE_STRIDE and info['layout'] == layout):
        raise ValueError(f'{arm}: repack lost required dense layout or Boot budget')
    return info


def _layout_counts(args):
    from arranger.backends.streaming_count import StreamingCountBackend
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program
    from arranger.lower import lower

    profile = PoseidonGpuProfile('s2c_q50p25')
    results = {}
    for arm in ARMS:
        name = _template_instance(arm)
        source = _program_path(args.output, arm, name).read_text()
        table = read(_frozen_path(args.output, arm, name))
        with np.load(_weights_path(args.output, arm, name), allow_pickle=False) as archive:
            weights = {key: archive[key] for key in archive.files}
        result = {}
        for packing in ('multi_token', 'multi_feature') if arm in COUNTS else ('multi_token',):
            _, program = _gpu_program(source, profile, token_layout=packing)
            backend = StreamingCountBackend(SLOTS)
            lower(program, weights, backend, frozen_approximations=table)
            stats = backend.stats()
            result[packing] = (stats['counts']['mul_cp'], stats['counts']['rot'],
                               len({step % SLOTS for step in stats['rot_steps']} - {0}))
            del backend
        results[arm] = result
    write(args.output/'layout-counts.json', results)
    for arm, expected in COUNTS.items():
        if results[arm]['multi_feature'] != expected:
            raise ValueError(f'{arm}: expected MulCP, rotations and keys {expected}, got {results[arm]}')
    return results


def _packed_refs(output, arm, layer, package):
    from arranger.dsl.parser import parse
    from arranger.kernels.layout import MultiTokenLayout, pack_sequence
    from arranger.lower import pack_inputs

    program = parse((package/'program.ptdsl').read_text())
    stem = _label(arm, layer)
    arrays = [np.load(output/'refs'/f'{stem}_{p.name}.npy', mmap_mode='r', allow_pickle=False) for p in program.params]
    refs = np.load(output/'refs'/f'{stem}_approx.npy', mmap_mode='r', allow_pickle=False)
    out = MultiTokenLayout(SLOTS, LENGTH, WIDTH, DENSE_STRIDE, feature_major=arm != ARM_CORE_ATTN)
    return [([x[0] for x in pack_inputs(program, [array[i:i+1] for array in arrays])],
             np.stack(pack_sequence(refs[i], out))) for i in range(4)]


def _emit(args, arm):
    for name, _, _ in INSTANCES[arm]:
        path = _weights_path(args.output, arm, name)
        with np.load(path, allow_pickle=False) as archive:
            named = {key: np.asarray(archive[key], dtype=np.float64) for key in archive.files}
        np.savez(path, **named)
    del named
    modes = LAZY_MODES if arm in LAZY_ARMS else ('off',)
    return {mode: _emit_mode(args.output, arm, mode) for mode in modes}


def build_rebind_package(base, source, table, target, *, feature_major):
    from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import build_rebind_package as materialize
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program

    if feature_major:
        source, _ = _gpu_program(source, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_feature')
    return materialize(base, source, table, target)


def _emit_mode(output, arm, mode):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r26a_bert_base_t128_eval import _l2
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import (
        _rebound_tape, _template_payloads,
    )
    from arranger.export.template_reuse import capture_package_template

    repacked = read(output/f'repack_{_short(arm)}-metrics.json')
    destination = output/'staged'/arm/mode
    template = _template_instance(arm)
    base = destination/'packages'/template
    shutil.copytree(output/repacked['package'], base)
    trace = destination/'trace'
    weights = _weights_path(output, arm, template)
    options = dict(TEMPLATE, s2c_lazy_mulcc=mode)
    started = perf_counter()
    with (destination/'emit.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(base/'trace_model.py'), '--weights', str(weights),
                        '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels',
                        '--rotation-policy', 'direct', '--s2c-lazy-mulcc', mode],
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
                  relinearize=ops['relinearize'], lazy_mulcc_mode=mode, layers={})
    write(destination/'graph.json', report)
    if not (len(boots) == ops['bootstrapc'] == repacked['boots']
            and n_inputs == INPUT_COUNTS[arm] and len(tape[2]) == 3):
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
        write(destination/'sparse-encode-audit.json', quantization)
        del tape
        gc.collect()
        if max(quantization['relative_l2'].values()) > .001:
            raise ValueError(f'{arm}: 28-bit encode or quantized replay gate failed')
        captured = capture_package_template(base, weights, **options)
        signature = captured['structure_signature']
        if captured['encode_count'] != ops['encode'] or captured['earth_boots'] != boots:
            raise ValueError(f'{arm}: template capture differs from emitted L0')
        del captured
        gc.collect()
        for name, _, _ in INSTANCES[arm][1:]:
            target = destination/'packages'/name
            build_rebind_package(base, _program_path(output, arm, name).read_text(),
                                 read(_frozen_path(output, arm, name)), target, feature_major=arm != ARM_CORE_ATTN)
            captured = capture_package_template(target, _weights_path(output, arm, name), **options)
            if (captured['structure_signature'] != signature or captured['encode_count'] != ops['encode']
                    or captured['earth_boots'] != boots):
                raise ValueError(f'{arm}/{name}: template structure or Boot contract differs')
            rebound, changed = _rebound_tape(structure, captured, payloads)
            bindings[name] = dict(changed_encodes=changed, replace_fraction=changed / captured['encode_count'])
            if mode == 'rescale_only':
                shutil.copytree(destination.parent/'relin_rescale'/'samples'/name, destination/'samples'/name)
            else:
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
                'heldout_l01': _heldout, 'layout_counts': _layout_counts}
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
        raise ValueError('R27a Mac components require Darwin and the locked single-thread environment')
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', '-m', 'arranger.experiments.r27a_bert_base_t128_eval',
               '_worker', '--model', str(args.model), '--output', str(args.output)]
    components = {}
    for component in COMPONENTS:
        print(f'{component} starting', flush=True)
        result = components[component] = run_component(args.output, command, component)
        print(f"{component} {result['status']} RSS {result['guard_peak_rss_bytes']/2**30:.3f} GiB", flush=True)
        if result['status'] != 'complete':
            break
    passed = len(components) == len(COMPONENTS) and all(x['status'] == 'complete' for x in components.values())
    summary = dict(status='R27A_MAC_PASS' if passed else 'R27A_MAC_BLOCKED', components=components,
                   confirm_sample_reads=0, report_sample_reads=0, formal_security='NOT_MET')
    if passed:
        stage = args.output/'stage'
        stage.mkdir()
        for arm in ARMS:
            shutil.copytree(args.output/'staged'/arm, stage/arm)
        for name in ('refs', 'weights'):
            shutil.copytree(args.output/name, stage/name)
        shutil.copy2(args.output/'rep4_manifest.json', stage/'rep4_manifest.json')
        write(stage/'selection.json', dict(status='R27A_MAC_PASS', arms={arm: components[arm]['metrics'] for arm in ARMS}))
    write(args.output/'mac-summary.json', summary)
    print(summary['status'], flush=True)
    return 0 if passed else 1


def stage_verdict(arms, selection, lazy_mode):
    from arranger.experiments.r26a_bert_base_t128_eval import _distribution

    if set(arms) != set(ARMS) or set(selection) != set(ARMS):
        raise ValueError('Five independently verified R27a arms are required')
    if lazy_mode not in LAZY_MODES:
        raise ValueError('Missing selected lazy mulcc mode')
    limits = {
        ARM_CORE_ATTN: (.015, .001, 5450 if lazy_mode == 'relin_rescale' else 5800, 45, 2.0),
        ARM_LINEAR: (.00001, .0001, 400, 25, 3.0),
        ARM_O_LN1: (.005, .0005, 480, 32, 2.5),
        ARM_FFN: (.005, .0005, 1150, 58, 3.0),
        ARM_LN2: (.005, .0005, 350, 22, 2.0),
    }
    summaries, gates = {}, {}
    native = original = samples = 0
    bundles = set()
    for arm in ARMS:
        expected = selection[arm]
        boots, _, _, _, keys, _ = expected['graph']
        if not _boot_count_ok(arm, boots):
            raise ValueError(f'{arm}: selected Boot count differs from the frozen acceptance count')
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
        arm_original = sum(r['original_tolerance_passed'] for r in all_runs)
        original += arm_original
        summaries[arm] = dict(boot_count=boots, online_median_ms=medians, allocated_peak_bytes=peak,
                              compile_and_audit_s=base, rebind_and_audit_s=rebind_times, rebind_speedup=speedups,
                              l2=ratios, min_cosine=min_cosine, rel_max_imag=imag_rel, max_abs_imag=imag_abs,
                              original_tolerance_passed_count=arm_original)
        max_l2, imag_limit, online_limit, memory_gib, speedup_limit = limits[arm]
        gates[arm] = dict(template=min(speedups.values()) >= speedup_limit,
                          l2=all(ratios[key]['max'] <= max_l2 for key in L2 if key.startswith('approx_')),
                          imaginary=imag_rel <= imag_limit,
                          online=max(medians.values()) <= online_limit, memory=peak <= memory_gib*2**30)
    if samples != 48 or native != 200 or len(bundles) != 12:
        raise ValueError('R27a requires 48 decoded samples, 200 native Boots and 12 unique bundles')
    qkv = sum(summaries[ARM_LINEAR]['online_median_ms'].values())
    ln2 = summaries[ARM_LN2]['online_median_ms']['layer_0']
    ffn = 3 * float(np.median([summaries[ARM_FFN]['online_median_ms'][key] for key in ('l0_s0', 'l0_s1')]))
    o_ln1 = summaries[ARM_O_LN1]['online_median_ms']['layer_0']
    core = summaries[ARM_CORE_ATTN]['online_median_ms']['layer_0']
    online_ms = qkv + core + o_ln1 + ffn + ln2
    speedup = 24203.489074 / online_ms
    composition_pass = online_ms <= 10500 and speedup >= 2.30
    ffn_speedup = 4825.304298 / ffn
    ffn_pass = ffn <= 3450 and ffn_speedup >= 1.40
    complete = composition_pass and ffn_pass and all(all(row.values()) for row in gates.values())
    return dict(status='R27A_A800_COMPLETE' if complete else 'R27A_A800_COMPLETE_PARTIAL',
                samples=samples, native_boots=native, publish_compilations=5, zero_compile_rebindings=7,
                original_tolerance_passed_count=original,
                linear768_original_tolerance_passed_count=summaries[ARM_LINEAR]['original_tolerance_passed_count'],
                formal_security='NOT_MET', gates=gates, summaries=summaries,
                comparison=dict(
                    r27a=dict(online_ms=online_ms, speedup_vs_r26a=speedup, passed=composition_pass,
                              qkv_ms=qkv, core_attn_ms=core, o_res_ln1_ms=o_ln1, ln2_ms=ln2,
                              ffn_ms=ffn, ffn_passed=ffn_pass, ffn_speedup_vs_r26b=ffn_speedup,
                              native_boots=sum(BOOT_COUNTS.values()) + 2 * BOOT_COUNTS[ARM_FFN]),
                    r26c=dict(online_ms=13142.9472585, separate_components_ms=12457.240811, native_boots=39),
                    r26b=dict(online_ms=14577.493847, native_boots=49, ffn_ms=4825.304298),
                    r26a=dict(online_ms=24203.489074, native_boots=47),
                    benchmark_v6=dict(single_layer_s=6.304, full_12layer_s=76.417, boots_per_layer=23,
                                      max_abs_single=37.94, max_abs_full=27322, original_tolerance='FAIL'),
                    benchmark_packed=dict(single_layer_s=5.391, full_12layer_s=64.858, boots_per_layer=23,
                                          max_abs_single=61.54, max_abs_full=28789.56, original_tolerance='FAIL'),
                    cerium=dict(single_layer_s=6.059, full_12layer_s=None)))


def _selection(stage):
    selection = read(stage/'selection.json')
    if selection['status'] != 'R27A_MAC_PASS' or set(selection['arms']) != set(ARMS):
        raise ValueError('R27A_MAC_PASS with five arms is required')
    reps = read(stage/'rep4_manifest.json')
    if tuple(row['tag'] for row in reps) != REP4_TAGS or len({row['position'] for row in reps}) != 4:
        raise ValueError('Invalid REP4 manifest')
    return selection['arms'], reps


def _active_selection(arms, lazy_mode):
    return {arm: arms[arm][lazy_mode if arm in LAZY_ARMS else 'off'] for arm in ARMS}


def _arm_path(stage, arm, expected):
    return stage/arm/expected['lazy_mulcc_mode']


def _probe_3poly(hecate_opt, directory, confirm):
    directory.mkdir()
    source = directory/'3poly-add.mlir'
    source.write_text('''module {
  func.func @probe(%a: tensor<1x!ckks.poly<2 * 40 * 12>>, %b: tensor<1x!ckks.poly<2 * 40 * 12>>) -> tensor<1x!ckks.poly<2 * 40 * 9>> {
    %p = "ckks.mulcc"(%a, %b) : (tensor<1x!ckks.poly<2 * 40 * 12>>, tensor<1x!ckks.poly<2 * 40 * 12>>) -> tensor<1x!ckks.poly<3 * 80 * 12>>
    %s = "ckks.addcc"(%p, %p) : (tensor<1x!ckks.poly<3 * 80 * 12>>, tensor<1x!ckks.poly<3 * 80 * 12>>) -> tensor<1x!ckks.poly<3 * 80 * 12>>
    %r = "ckks.relinearize"(%s) : (tensor<1x!ckks.poly<3 * 80 * 12>>) -> tensor<1x!ckks.poly<2 * 80 * 12>>
    %o = "ckks.rescalec"(%r) : (tensor<1x!ckks.poly<2 * 80 * 12>>) -> tensor<1x!ckks.poly<2 * 40 * 9>>
    return %o : tensor<1x!ckks.poly<2 * 40 * 9>>
  }
}
''')
    started = perf_counter()
    with (directory/'compiler.log').open('x') as log:
        try:
            code = subprocess.run([str(hecate_opt), str(source), '-o', str(directory/'verified.mlir')],
                                  stdout=log, stderr=subprocess.STDOUT, timeout=30, check=False).returncode
        except subprocess.TimeoutExpired:
            log.write('Compiler probe exceeded 30 seconds\n')
            code = None
    result = dict(exit_code=code, timed_out=code is None, wall_s=perf_counter() - started,
                  mode='rescale_only', runner_pass=False)
    if code == 0:
        try:
            result['runner_metrics'] = confirm(directory)
        except Exception as error:
            result['fallback_reason'] = f'release compile, audit or runner: {error}'
            (directory/'runner-failure.log').write_text(traceback.format_exc())
        else:
            result.update(mode='relin_rescale', runner_pass=True)
    else:
        result['fallback_reason'] = 'MLIR verification timed out' if code is None else f'MLIR verification exit {code}'
    write(directory/'result.json', result)
    return result


def _plan_evidence(directory, arm, expected):
    path, = directory.glob('*.runtime-plan.json')
    plan = read(path)
    audit = read(directory/'runtime-plan-only-audit.json')
    native = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    compiled = Counter((str(row['ordinal']), str(row['output'])) for row in plan['execution'] if row.get('op') == 'boot')
    if (plan['format_version'] not in (2, 3) or plan.get('waterline') or compiled != native
            or audit['boot_count'] != sum(native.values()) or len(native) != expected['graph'][0]
            or len(plan['external_inputs']) != INPUT_COUNTS[arm] or len(plan['final_outputs']) != 3
            or not any(row['kind'] == 'release' for row in plan['execution'])):
        raise ValueError(f'{arm}: invalid eager runtime plan and audit')
    return path, plan, audit, native


def _compile(args, stage, arm, package, target, expected):
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.experiments.r26b_bert_base_t128_eval import _payloads
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = _arm_path(stage, arm, expected)/'trace/trace_model.mlir.gz'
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


def _rebind(stage, arm, name, package, target, expected, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics
    from arranger.export.template_reuse import rebind_compiled_template

    report = rebind_compiled_template(template[0], expected['template_signature'], package,
                                      _weights_path(stage, arm, name), target/'rebound',
                                      bundle_id=f'r27a-{arm}-{name}', audit=True,
                                      s2c_lazy_mulcc=expected['lazy_mulcc_mode'], **TEMPLATE)
    path, plan, audit, native = _plan_evidence(target/'rebound', arm, expected)
    if (report['bundle_dir']/'data.bin').stat().st_size > 8*2**30:
        raise ValueError(f'{arm}/{name}: rebound plaintext bundle exceeds 8 GiB')
    meta = dict(_binding_report(report), hecate_opt_invocations=0, bundle_id=plan['plaintext_bundle']['id'],
                **_binding_metrics(plan, audit, template[2], template[3]))
    if meta['bundle_id'] == template[-1]['bundle_id'] or not meta['boot_contract_match']:
        raise ValueError(f'{arm}: rebound Boot or bundle audit failed')
    return path, report['bundle_dir'], plan, audit, native, meta


def _bound_fixture(stage, arm, name, tag, plan, expected):
    fixture = read(_arm_path(stage, arm, expected)/'samples'/name/f'{tag}.json')
    for field, keys in (('inputs', 'external_inputs'), ('expected_outputs', 'final_outputs')):
        for row, key in zip(fixture[field], plan[keys], strict=True):
            row['value_id'] = key
    return fixture


def _score_slots(fixture, decoded, exact, mask, *, feature_major):
    from arranger.experiments.r26a_bert_base_t128_eval import _l2
    from arranger.kernels.layout import MultiTokenLayout, unpack_sequence

    names = tuple(f'output_{i}' for i in range(3))
    if (decoded['slots_per_output'] != SLOTS or tuple(r['name'] for r in decoded['outputs']) != names
            or tuple(r['name'] for r in fixture['expected_outputs']) != names):
        raise ValueError('Invalid dense BERT output interface')
    approx = np.asarray([row['values'] for row in fixture['expected_outputs']])
    real = np.asarray([row['real'] for row in decoded['outputs']])
    imag = np.asarray([row['imaginary'] for row in decoded['outputs']])
    if any(x.shape != (3, SLOTS) or not np.isfinite(x).all() for x in (approx, real, imag)):
        raise ValueError('Invalid dense BERT CKKS values')
    layout = MultiTokenLayout(SLOTS, LENGTH, WIDTH, DENSE_STRIDE, feature_major=feature_major)
    hidden, reference = (unpack_sequence(values, layout) for values in (real, approx))
    delta = np.abs(real - approx)
    max_imag = float(np.abs(imag).max())
    j_real = float((delta / (1e-5 + 1e-4 * np.abs(approx))).max())
    j_imag = max_imag / 1e-5
    result = dict(max_abs_real=float(delta.max()), max_abs_imag=max_imag,
                  rel_max_imag=max_imag / max(float(np.abs(approx).max()), 1e-12),
                  J_real=j_real, J_imag=j_imag, original_tolerance_passed=max(j_real, j_imag) <= 1.0)
    for name, target in (('approx', reference), ('exact', exact)):
        for scope, a, b in (('all', hidden, target), ('active', hidden[mask], target[mask])):
            flat, reference = a.ravel(), b.ravel()
            result[f'{name}_{scope}_relative_l2'] = _l2(flat, reference)
            result[f'{name}_{scope}_cosine'] = float(np.dot(flat, reference) /
                                                    (np.linalg.norm(flat) * np.linalg.norm(reference)))
    return result


def _score_device(stage, arm, name, index, directory, fixture, native, moduli, expected, trace_reader):
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _runtime_metrics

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
    return dict(_score_slots(fixture, read(directory/'decoded.json'), exact, mask,
                             feature_major=arm != ARM_CORE_ATTN), **_runtime_metrics(report, operators))


def _run_device(args, stage, arm, name, package, target, compiled, expected, uuid, tags=REP4_TAGS):
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace
    from arranger.experiments.r26b_bert_base_t128_eval import _execute_runner

    path, bundle, plan, _, native, compilation = compiled
    write(target/'compilation.json', compilation)
    destinations = [target/tag for tag in tags]
    for tag, directory in zip(tags, destinations, strict=True):
        write(directory/'fixture.json', _bound_fixture(stage, arm, name, tag, plan, expected))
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
    for i, (tag, directory) in enumerate(zip(tags, destinations, strict=True)):
        rows[tag] = _score_device(stage, arm, name, i, directory, read(directory/'fixture.json'),
                                  native, moduli, expected, _operator_trace)
        write(directory/'metrics.json', rows[tag])
    return dict(compilation=compilation, runs=rows, process_wall_s=wall, gpu_peak_mib=peak)


def _a800(args):
    from arranger.experiments.r26b_bert_base_t128_eval import _gpu_precheck, _settle

    root = args.root
    stage = root/'stage'
    selection, _ = _selection(stage)
    job, node, device, uuid = _gpu_precheck(args)
    if (job, node) != ('5475094', 'gpu2'):
        raise ValueError('R27a requires existing job 5475094 on gpu2')
    result = dict(status='R27A_A800_FAILED', job=job, node=node, gpu_uuid=uuid, arms={}, profile=BOOT_PROFILE,
                  formal_security='NOT_MET', binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  confirm_sample_reads=0, report_sample_reads=0)
    try:
        probe_directory = root/'hecate-3poly-probe'
        base_name = _template_instance(ARM_CORE_ATTN)

        def confirm(directory):
            expected = selection[ARM_CORE_ATTN]['relin_rescale']
            package = _arm_path(stage, ARM_CORE_ATTN, expected)/'packages'/base_name
            _settle(device)
            candidate = _compile(args, stage, ARM_CORE_ATTN, package, directory, expected)
            result = _run_device(args, stage, ARM_CORE_ATTN, base_name, package, directory, candidate, expected,
                                 uuid, tags=REP4_TAGS[:1])
            return result['runs'][REP4_TAGS[0]]

        probe = _probe_3poly(args.hecate_opt, probe_directory, confirm)
        result.update(lazy_mulcc_mode=probe['mode'], hecate_3poly_addcc_probe=probe)
        selection = _active_selection(selection, probe['mode'])
        for arm in ARMS:
            result['arms'][arm] = {}
            for name, _, _ in INSTANCES[arm]:
                target = root/'a800-evidence'/arm/name
                target.mkdir(parents=True)
                package = _arm_path(stage, arm, selection[arm])/'packages'/name
                _settle(device)
                if name == _template_instance(arm):
                    if arm == ARM_CORE_ATTN and probe['runner_pass']:
                        shutil.move(probe_directory/'compiled', target/'compiled')
                        path, plan, audit, native = _plan_evidence(target/'compiled', arm, selection[arm])
                        bundle, = (target/'compiled').glob('*.bundle')
                        meta = read(probe_directory/'compilation.json')
                        template = compiled = (path, bundle, plan, audit, native, meta)
                    else:
                        template = compiled = _compile(args, stage, arm, package, target, selection[arm])
                    _settle(device)
                else:
                    compiled = _rebind(stage, arm, name, package, target, selection[arm], template)
                result['arms'][arm][name] = _run_device(args, stage, arm, name, package, target, compiled, selection[arm], uuid)
        result.update(stage_verdict(result['arms'], selection, probe['mode']))
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)
    print(result['status'])


def verify_a800(output):
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics, _compare_verdict, _payloads
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _compare_metrics

    stage = output/'stage'
    selection, _ = _selection(stage)
    recorded = read(output/'a800-summary.json')
    probe = read(output/'hecate-3poly-probe'/'result.json')
    mode = 'relin_rescale' if probe['exit_code'] == 0 and probe['runner_pass'] else 'rescale_only'
    if probe != recorded['hecate_3poly_addcc_probe'] or mode != probe['mode'] or mode != recorded['lazy_mulcc_mode']:
        raise ValueError('Compiler probe evidence disagrees with the selected mode')
    if mode == 'rescale_only' and not probe.get('fallback_reason'):
        raise ValueError('Compiler probe fallback reason is missing')
    selection = _active_selection(selection, mode)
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
            moduli = read(_arm_path(stage, arm, selection[arm])/'packages'/name/'config/moduli.json')
            if arm == ARM_CORE_ATTN and template and probe['runner_pass']:
                tag = REP4_TAGS[0]
                path = output/'hecate-3poly-probe'/tag
                fixture = read(path/'fixture.json')
                if fixture != _bound_fixture(stage, arm, name, tag, plan, selection[arm]):
                    raise ValueError('Runner probe fixture differs from the official template')
                score = _score_device(stage, arm, name, 0, path, fixture, native, moduli,
                                      selection[arm], _independent_trace)
                if not _compare_metrics(score, probe['runner_metrics']):
                    raise ValueError('Independent 3-poly runner probe metrics differ')
            scores = {}
            for i, tag in enumerate(REP4_TAGS):
                path = directory/tag
                fixture = read(path/'fixture.json')
                if fixture != _bound_fixture(stage, arm, name, tag, plan, selection[arm]):
                    raise ValueError(f'{arm}/{name}/{tag}: frozen fixture differs')
                scores[tag] = _score_device(stage, arm, name, i, path, fixture, native, moduli,
                                            selection[arm], _independent_trace)
                if not _compare_metrics(scores[tag], recorded['arms'][arm][name]['runs'][tag]):
                    raise ValueError(f'{arm}/{name}/{tag}: independent decoded metrics differ')
            rows[arm][name] = dict(compilation=meta, runs=scores)
            log.append(f'{arm}/{name}: 4 decoded samples and {4*len(native)} native Boots verified')
    verdict = stage_verdict(rows, selection, mode)
    if (not verdict.keys() <= recorded.keys()
            or not _compare_verdict(verdict, {key: recorded[key] for key in verdict})
            or verdict['samples'] != 48 or verdict['native_boots'] != 200):
        raise ValueError('Independent R27a verdict differs')
    (output/'a800-verification.log').write_text('\n'.join([*log, '7 zero-compile rebindings verified', verdict['status']])+'\n')
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('mac', '_worker'):
        mode = commands.add_parser(name)
        mode.add_argument('--model', type=Path, required=True)
        mode.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
        if name == '_worker':
            mode.add_argument('--component', choices=COMPONENTS, required=True)
    device = commands.add_parser('a800')
    device.add_argument('--root', '--output', type=Path, required=True)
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

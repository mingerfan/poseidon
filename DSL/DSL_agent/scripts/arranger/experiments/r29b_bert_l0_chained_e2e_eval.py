"""R29b: one-context, device-resident BERT-base Layer 0 chain."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gc
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import r29a_bert_base_closed_loop_eval as prev
from arranger.runners.slurm_a800 import SlurmA800Config, build_srun_command, resolve_slurm_environment

old, prior, read, write, TAGS = prev.old, prev.prior, prev.read, prev.write, prev.TAGS
LINEAR, CORE, O_LN1, FFN, LN2 = ARMS = (prev.LINEAR, old.CORE, prev.O_LN1, old.FFN, 'res_ln2_chained')
NAMES = {LINEAR: prev.INSTANCES[LINEAR], CORE: ('layer_0',), O_LN1: ('layer_0',),
         FFN: ('l0_s0', 'l0_s1', 'l0_s2'), LN2: ('layer_0',)}
INPUTS = dict(zip(ARMS, (3, 10, 6, 3, 6), strict=True))
BOOTS = dict(zip(ARMS, (0, 19, 1, 4, 0), strict=True))
MODES = {arm: 'rescale_only' if arm == CORE else 'off' for arm in ARMS}
COMPONENTS = ('calibration', 'fixtures', *(f'repack_{a}' for a in (O_LN1, CORE, FFN, LINEAR, LN2)),
              *ARMS, *(f'chain_{a}' for a in ARMS))
PROFILE = prior.BOOT_PROFILE


def k_for(peak):
    if not math.isfinite(peak) or peak < 0:
        raise ValueError('Expected finite nonnegative calibration peak')
    return 0 if peak <= .30 else max(0, math.ceil(math.log2(peak / .30)))


def boundary_shifts(peaks):
    shifts = {key: k_for(peaks[key]) for key in ('q', 'k', 'v', 'ctx', 'h1', 'ffn')}
    shifts['v'] = max(shifts['v'], shifts['ctx'])
    return shifts


def fold(arm, name, weights, shifts):
    factors = {}
    if arm == LINEAR:
        factors = dict.fromkeys(('w', 'b'), shifts[name[-1]])
    elif arm == O_LN1:
        factors = dict.fromkeys(('ln1.w', 'ln1.b'), shifts['h1'])
    if not factors.keys() <= weights.keys():
        raise ValueError('Incomplete boundary affine map')
    return {k: np.ldexp(v, -factors[k]) if k in factors else v for k, v in weights.items()}


def fold_ffn_gelu(table, shift):
    """Scale the shared scalar polynomial, keeping the output projection at full precision."""
    key, = (key for key, item in table.items() if item['fn'] == 'gelu' and item['method'] == 'cheb')
    item = table[key]
    scaled = np.ldexp(np.asarray(item['coefficients'], dtype=np.float64), -shift)
    return {**table, key: {**item, 'coefficients': scaled.tolist()}}


def _ln2_source(domain):
    return f'''{prev.HEADER}
def r29b_res_ln2_chained(res: Cipher[1,128,768], ffn_sum: Cipher[1,128,768]):
    h = pack(res, layout="multi_feature", gap=256)
    d = pack(ffn_sum, layout="multi_feature", gap=256)
    p = bias(d, b=W["ffn.b2"], axis=2)
    r = add(p, h)
    y = layernorm(r, w=W["ln2.w"], b=W["ln2.b"], eps=1e-12, rsqrt_method="remez", rsqrt_domain={tuple(domain)}, rsqrt_deg=15, rsqrt_fit="relative")
    return y
'''


def _layer(base, bias):
    """Independent tensor path. Use the full 3072-column FFN, with its output bias added once."""
    from arranger.dsl.parser import parse
    from arranger.experiments.r26a_bert_base_t128_eval import _frozen_forward
    from arranger.transformer_tensor import run

    cases = {}
    for arm in old.ARMS:
        for name, _, _ in old.INSTANCES[arm]:
            if arm == FFN and name != 'l0_s0':
                continue
            weights = base / 'full-ffn-weights.npz' if arm == FFN else prior._weights_path(base/'stage', arm, name)
            cases[arm, name] = (parse(prior._program_path(base, arm, name).read_text()), prev._weights(weights),
                                read(prior._frozen_path(base, arm, name)))

    def forward(x, mask, exact=False):
        def evaluate(arm, name='layer_0', **inputs):
            program, weights, table = cases[arm, name]
            if exact:
                return run(program, weights, inputs, act_mode='exact')
            return _frozen_forward(program, weights, inputs, table, Counter())

        states = {key: evaluate(old.LINEAR, 'l0_' + key, x=x) for key in 'qkv'}
        states['ctx'] = evaluate(CORE, **states, mask=mask)
        states['h1'] = evaluate(old.O_LN1, ctx=states['ctx'], res=x)
        states['ffn'] = evaluate(FFN, 'l0_s0', x=states['h1'])
        states['out'] = evaluate(old.LN2, res=states['h1'], ffn=states['ffn'] + bias)
        return states
    return forward


def _load(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)


def _calibration(args):
    from arranger.experiments import r26a_bert_base_t128_eval as bert

    root, base, layout = args.output, args.baseline, args.layout
    split = read(args.model/'split_manifest.json')
    if (split['calibration_split'], split['heldout_split'], split['confirm_sample_reads'],
            split['report_sample_reads']) != ('train[0:256]', 'train[256:512]', 0, 0):
        raise ValueError('Unexpected SST-2 partition')
    data = bert._data(args.model, 'calibration')
    (root/'weights').mkdir()
    (root/'refs').mkdir()
    bias = prev._weights(prior._weights_path(layout/'stage', prev.LN2, 'layer_0'))['ffn.b2']
    forward = _layer(base, bias)
    keys = ('q', 'k', 'v', 'ctx', 'h1', 'ffn')
    peaks = dict.fromkeys(keys, 0.)
    # Only these calibration activations are needed to plan internal refreshes.
    arrays = {k: np.lib.format.open_memmap(args.scratch/f'{k}.npy', 'w+', dtype=np.float64, shape=(256, 128, 768))
              for k in keys}
    for start in range(0, 256, 4):
        sl = slice(start, start + 4)
        states = forward(data['x'][sl].astype(np.float64), data['mask'][sl])
        for key in keys:
            block = states[key]
            if not np.isfinite(block).all():
                raise ValueError(f'{key}: nonfinite calibration')
            peaks[key] = max(peaks[key], float(np.max(np.abs(block))))
            arrays[key][sl] = block
    shifts = boundary_shifts(peaks)
    for arm in ARMS:
        previous = prev.LN2 if arm == LN2 else arm
        source_root = base if arm in (CORE, FFN) else layout
        for name in NAMES[arm]:
            source = prior._program_path(source_root, previous, name).read_text()
            # Namespace even the compiled template bundles independently of R28b/R29a.
            source = source.replace('def ', 'def r29b_', 1)
            table = read(prior._frozen_path(source_root, previous, name))
            if arm == FFN:
                table = fold_ffn_gelu(table, shifts['ffn'])
            if arm == LN2:
                frozen, = table.values()
                source, _, table = bert._freeze(_ln2_source(frozen['domain']))
                if next(iter(table.values()))['coefficients'] != frozen['coefficients']:
                    raise ValueError('LN2 approximation changed')
            w = prev._weights(prior._weights_path(source_root/'stage', previous, name))
            np.savez(prior._weights_path(root, arm, name), **fold(arm, name, w, shifts))
            prior._program_path(root, arm, name).write_text(source)
            write(prior._frozen_path(root, arm, name), table)
    result = dict(samples=256, peaks=peaks, shifts=shifts,
                  scaled={key: math.ldexp(peaks[key], -shifts[key]) for key in keys})
    write(root/'boundary-scales.json', result)
    return result


def _fixtures(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.kernels.layout import MultiTokenLayout, pack_sequence
    from arranger.transformer_tensor import run

    root, refs = args.output, args.output/'refs'
    data = bert._data(args.model, 'heldout')
    reps = bert._rep4(data['mask'])
    if reps != read(args.baseline/'rep4_manifest.json'):
        raise ValueError('Changed representative samples')
    positions = [row['position'] for row in reps]
    write(root/'rep4_manifest.json', reps)
    x, mask = data['x'][positions].astype(np.float64), data['mask'][positions]
    np.save(refs/'rep4_mask.npy', mask)
    bias = prev._weights(prior._weights_path(root, LN2, 'layer_0'))['ffn.b2']
    forward = _layer(args.baseline, bias)
    ref, exact = forward(x, mask), forward(x, mask, exact=True)
    shifts = read(root/'boundary-scales.json')['shifts']
    for arm in ARMS:
        for name in NAMES[arm]:
            program = parse(prior._program_path(root, arm, name).read_text())
            weights = prev._weights(prior._weights_path(root, arm, name))
            if arm == LINEAR:
                inputs = dict(x=x)
            elif arm == CORE:
                inputs = dict(q=ref['q'], k=ref['k'], v=np.ldexp(ref['v'], -shifts['ctx']), mask=mask)
            elif arm == O_LN1:
                inputs = dict(ctx=ref['ctx'], res=x)
            elif arm == FFN:
                inputs = dict(x=ref['h1'])
            else:
                inputs = dict(res=ref['h1'], ffn_sum=ref['ffn'])
            table = read(prior._frozen_path(root, arm, name))
            fields = dict(inputs, approx=bert._frozen_forward(program, weights, inputs, table, Counter()))
            if arm == O_LN1:
                fields['exact'] = run(program, weights, inputs, act_mode='exact')
            for key, value in fields.items():
                np.save(refs/f'{prior._label(arm, name)}_{key}.npy', value)
    np.save(refs/'layer0_exact.npy', exact['out'])
    np.save(refs/'layer0_approx.npy', ref['out'])
    layout = MultiTokenLayout(prior.SLOTS, 128, 768, 256, feature_major=True)
    for i, tag in enumerate(TAGS):
        pad = np.zeros(prior.SLOTS)
        pad[:128] = mask[i]
        fixture = bert._fixture([*pack_sequence(x[i], layout), pad], pack_sequence(ref['out'][i], layout))
        for j, row in enumerate(fixture['inputs']):
            row['value_id'] = j
        write(root/'chain-fixtures'/f'{tag}.json', fixture)
    return dict(representatives=reps, unsplit_ffn_width=3072)


def _repack(args, arm):
    from arranger.export.gpu import repack_program
    from arranger.experiments.r26a_bert_base_t128_eval import _data

    root, name = args.output, NAMES[arm][0]
    data = _data(args.model, 'calibration')
    shifts = read(root/'boundary-scales.json')['shifts']
    def saved(key):
        return _load(args.scratch/f'{key}.npy')
    if arm == LINEAR:
        inputs = dict(x=data['x'][:16])
    elif arm == CORE:
        inputs = dict(q=saved('q'), k=saved('k'), v=np.ldexp(saved('v'), -shifts['ctx']), mask=data['mask'])
    elif arm == O_LN1:
        inputs = dict(ctx=saved('ctx'), res=data['x'])
    elif arm == FFN:
        inputs = dict(x=saved('h1'))
    else:
        inputs = dict(res=saved('h1')[:16], ffn_sum=saved('ffn')[:16])
    # Use the strict calibration cap, including at non-periodic internal sites.
    mode = 'xavg_int'
    package = repack_program(prior._program_path(root, arm, name).read_text(),
                             prev._weights(prior._weights_path(root, arm, name)),
                             read(prior._frozen_path(root, arm, name)), root/'repacked'/arm,
                             scale_mode='s2c_q50p25', token_layout={CORE: 'multi_token', FFN: 'multi_feature'}.get(arm, 'token'),
                             calibration_inputs=inputs, boot_atten_mode=mode, boot_range_cap=.30,
                             atten_noise_weight=.05, latency_model='profile')
    plan = read(package/'config/refresh_plan.json')
    nodes = sorted({r[-1] for key in ('substitutions', 'outputs') for r in plan[key]})
    result = dict(package=str(package.relative_to(root)), boots=plan['boots'], boot_nodes=nodes,
                  placement=plan['placement'], cuts=plan['cuts'], candidates=plan['candidates'],
                  calibration_samples=len(next(iter(inputs.values()))), latency_us=plan['latency_us'])
    write(root/f'repack_{arm}-metrics.json', result)
    if (len(nodes) != plan['boots'] or plan['boots'] != BOOTS[arm]
            or (arm == O_LN1 and plan['placement'] != 'stage-cut+bypass')):
        raise ValueError(f'{arm}: unexpected {plan["placement"]} with {plan["boots"]} Boots')
    return result


@contextmanager
def _interfaces():
    with patch.dict(prior.INPUT_COUNTS, INPUTS), patch.dict(prior.BOOT_COUNTS, BOOTS):
        yield


def _emit(args, arm):
    instances = tuple((name, 0, None) for name in NAMES[arm])
    with (_interfaces(), patch.dict(old.INSTANCES, {arm: instances}), patch.dict(old.MODES, MODES),
          patch.object(prior, 'ARM_CORE_ATTN', LINEAR if arm == LINEAR else CORE)):
        return old._emit(args, arm)


def _tapes(args, arm):
    from arranger.experiments.r19a_s2c_gpu_eval import _trace_instructions
    from arranger.export.template_reuse import capture_package_template

    root = args.output
    directory = root/'staged'/arm/MODES[arm]
    graph = read(directory/'graph.json')
    boots = read(directory/'trace/agent_boot_trace.json')
    ops, values, outputs, uses = _trace_instructions(directory/'trace/trace_model.mlir.gz')
    yield NAMES[arm][0], (ops, values, outputs, uses)
    del values
    keyed = [(out, op, operands, out if op == 'encode' else prop) for out, op, operands, prop in ops]
    encodes = [out for out, op, _, _ in ops if op == 'encode']
    for name in NAMES[arm][1:]:
        captured = capture_package_template(directory/'packages'/name, prior._weights_path(root, arm, name),
                                            s2c_lazy_mulcc=MODES[arm], **prior.TEMPLATE)
        if captured['structure_signature'] != graph['template_signature'] or captured['earth_boots'] != boots:
            raise ValueError(f'{arm}/{name}: rebound signature or Boot trace differs')
        yield name, (keyed, dict(zip(encodes, captured['encode_payloads'], strict=True)), outputs, uses)
        del captured


def _chain_replay(args, arm):
    """Use raw slots between actual emitted programs, retaining only live cut tensors."""
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace
    from arranger.experiments.r26a_bert_base_t128_eval import _data
    from arranger.kernels.layout import MultiTokenLayout, pack_sequence, unpack_sequence

    root, scratch = args.output, args.scratch
    k = read(root/'boundary-scales.json')['shifts']
    positions = {r['position']: r['tag'] for r in read(root/'rep4_manifest.json')}
    layout = MultiTokenLayout(prior.SLOTS, 128, 768, 256, feature_major=True)
    shape = (256, 3, prior.SLOTS)
    def path(key):
        return scratch/f'live-{key}.npy'
    def create(key):
        return np.lib.format.open_memmap(path(key), 'w+', dtype='f8', shape=shape)
    def live(key):
        return _load(path(key))
    if arm == LINEAR:
        data = _data(args.model, 'heldout')
        x = create('x')
        for j, v in enumerate(data['x']):
            x[j] = pack_sequence(v.astype(np.float64), layout)
        np.save(path('mask'), data['mask'])
        del x, data
    if arm == CORE:
        mask = live('mask')
    if arm == LN2:
        ref = _load(root/'refs/layer0_approx.npy')
    report, differences = {}, {}
    for index, (name, tape) in enumerate(_tapes(args, arm)):
        inputs = {LINEAR: ['x'], CORE: list('qkv'), O_LN1: ['ctx', 'x'], FFN: ['h1'], LN2: ['h1', 'ffn']}[arm]
        arrays = [live(key) for key in inputs]
        key = {LINEAR: name[-1], CORE: 'ctx', O_LN1: 'h1', FFN: 'ffn', LN2: None}[arm]
        if key:
            dest = (np.lib.format.open_memmap(path(key), 'r+') if arm == FFN and index else create(key))
        sites, boundary, violations = {}, [], 0
        for i in range(256):
            values = [row for array in arrays for row in array[i]]
            if arm == CORE:
                pad = np.zeros(prior.SLOTS)
                pad[:128] = mask[i]
                values.append(pad)
            result, peaks = _replay_trace(tape, values)
            if (result.shape != shape[1:] or len(peaks) != BOOTS[arm] or not np.isfinite(result).all()
                    or not all(math.isfinite(p) for p in peaks.values())):
                raise ValueError(f'{arm}/{name}: invalid ideal execution')
            for site, peak in peaks.items():
                sites[str(site)] = max(sites.get(str(site), 0.), peak)
                violations += int(peak > .36)
            if arm == FFN and index:
                result += dest[i]
            if key and (arm != FFN or index == 2):
                peak = float(np.max(np.abs(result)))
                boundary.append(peak)
                violations += int(peak > .36)
                result = np.ldexp(result, k[key] - (k['ctx'] if key == 'v' else 0))
            if key:
                dest[i] = result
            elif i in positions:
                tag = positions[i]
                differences[tag] = float(np.max(np.abs(unpack_sequence(result, layout) - ref[TAGS.index(tag)])))
        if key:
            del dest
        del tape, arrays, values
        gc.collect()
        row = dict(samples=256, internal_site_maxima=sites, internal_max=max(sites.values(), default=0.),
                   boundary_max=max(boundary, default=0.), boundary_triples=len(boundary), violations=violations)
        report[name] = row
        write(root/f'heldout-{arm}.json', report)
        if violations:
            raise ValueError(f'{arm}/{name}: {violations} internal or boundary Boot inputs exceed 0.36')
    if arm == LN2 and (set(differences) != set(TAGS) or not max(differences.values()) <= 1e-12):
        raise ValueError(f'Raw nine-stage replay differs from full-width FFN: {differences}')
    return dict(instances=report, final_differences=differences)


def _worker(args):
    component = args.component
    started, record = perf_counter(), dict(component=component)
    try:
        if component in ('calibration', 'fixtures'):
            metrics = (_calibration if component == 'calibration' else _fixtures)(args)
        elif component.startswith('repack_'):
            metrics = _repack(args, component.removeprefix('repack_'))
        elif component.startswith('chain_'):
            metrics = _chain_replay(args, component.removeprefix('chain_'))
        else:
            metrics = _emit(args, component)
        record.update(status='complete', metrics=metrics)
    except Exception as exc:
        record.update(status='blocked', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record.update(wall_s=perf_counter() - started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{component}.json', record)


def _selection(stage):
    saved = read(stage/'selection.json')
    if (saved['status'] != 'R29B_MAC_PASS' or set(saved['arms']) != set(ARMS)
            or tuple(r['tag'] for r in read(stage/'rep4_manifest.json')) != TAGS
            or saved['heldout_samples'] != 256 or not 0 <= saved['max_boot_peak'] <= .36
            or not 0 <= saved['max_abs_error'] <= 1e-12):
        raise ValueError('Incomplete R29b Mac verification')
    rotations = set()
    for arm, graph in saved['arms'].items():
        if (set(graph['layers']) != set(NAMES[arm]) or graph['graph'][0] != BOOTS[arm] or
                (graph['inputs'], graph['outputs']) != (INPUTS[arm], 3) or graph['lazy_mulcc_mode'] != MODES[arm]):
            raise ValueError(f'{arm}: incomplete chain')
        rotations.update(read(stage/arm/MODES[arm]/'trace/trace_rotation_summary.json')['offsets'])
        for name, cases in graph['layers'].items():
            if (set(cases) != set(TAGS) or any(not row['math_pass'] or row['sites'] != BOOTS[arm]
                    or not row['max_boot_peak'] <= .36 or not graph['quantization'][name][tag] <= 1e-3
                    for tag, row in cases.items())):
                raise ValueError(f'{arm}/{name}: missing ideal, range or 28-bit checks')
    if len(rotations) != 113:
        raise ValueError(f'Unexpected rotation union {len(rotations)}')
    return saved['arms']


def _prepare(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if sys.platform != 'darwin' or any(os.environ.get(key) != '1' for key in prior.THREADS):
        raise ValueError('Mac single-thread preparation required')
    root = args.output
    root.mkdir(exist_ok=True, parents=True)
    components = {}
    summary = dict(status='R29B_MAC_BLOCKED', components=components, confirm_sample_reads=0,
                   report_sample_reads=0, formal_security='NOT_MET')
    try:
        with TemporaryDirectory(prefix='slot-state-', dir=root) as scratch:
            command = [sys.executable, '-B', '-m', __spec__.name, '_worker', '--model', str(args.model),
                       '--output', str(root), '--baseline', str(args.baseline), '--layout', str(args.layout),
                       '--scratch', scratch]
            for part in COMPONENTS:
                print(part, 'starting', flush=True)
                row = components[part] = run_component(root, command, part)
                peak = summary['peak_rss_bytes'] = max(r['guard_peak_rss_bytes'] for r in components.values())
                write(root/'mac-summary.json', summary)
                print(part, row['status'], f"{row['guard_peak_rss_bytes']/2**30:.3f} GiB", flush=True)
                if row['status'] != 'complete' or peak > old.RSS_LIMIT:
                    print(row.get('error'), flush=True)
                    return 1
        arms = {arm: components[arm]['metrics'] for arm in ARMS}
        replay = {arm: components['chain_'+arm]['metrics'] for arm in ARMS}
        sites = [row for result in replay.values() for row in result['instances'].values()]
        if (len(sites) != 9 or sum(len(s['internal_site_maxima']) for s in sites) != 32
                or sum(s['boundary_triples'] for s in sites) != 6 * 256 or any(s['violations'] for s in sites)):
            raise ValueError('Incomplete Boot entrance checks')
        metrics = dict(heldout_samples=256, instances=9, internal_boots=32, boundary_boots=18,
                       rotation_keys=113, intermediate_repack_count=0, planned_o_boots=1,
                       max_boot_peak=max(max(s['internal_max'], s['boundary_max']) for s in sites),
                       max_abs_error=max(replay[LN2]['final_differences'].values()),
                       worst_28bit_l2=max(v for g in arms.values() for sample in g['quantization'].values()
                                          for v in sample.values()))
        stage = root/'stage'
        stage.mkdir()
        for arm in ARMS:
            shutil.move(root/'staged'/arm, stage/arm)
        for directory in ('weights', 'refs', 'chain-fixtures'):
            shutil.copytree(root/directory, stage/directory)
        for fname in ('rep4_manifest.json', 'boundary-scales.json'):
            shutil.copy2(root/fname, stage)
        write(stage/'selection.json', dict(status='R29B_MAC_PASS', arms=arms, **metrics))
        _selection(stage)
        summary.update(status='R29B_MAC_PASS', **metrics)
        return 0
    finally:
        write(root/'mac-summary.json', summary)
        print(summary['status'], flush=True)


def _triple(name):
    return [f'{name}_{i}' for i in range(3)]


def chain_stages(k, paths):
    stages = []
    t = _triple
    def plan(arm, instance, inputs, output, release=()):
        path, bundle = paths[arm, instance]
        stages.append(dict(kind='plan', name=prior._label(arm, instance), inputs=inputs, outputs=t(output),
                           plan=str(path), bundle=str(bundle), release=list(release)))

    def refresh(name, inputs, outputs, doublings):
        if doublings < 0:
            raise ValueError('Downscaling on a refresh boundary')
        stages.append(dict(kind='refresh', name='refresh_'+name, inputs=inputs, outputs=outputs,
                           release=inputs, doublings=doublings))

    for name in 'qkv':
        plan(LINEAR, 'l0_'+name, t('x'), name)
    # Q and K have the same calibrated exponent for L0. Group their six
    # independent refreshes in one stage without changing their Boot count.
    if k['q'] == k['k']:
        refresh('qk', t('q')+t('k'), t('q_ref')+t('k_ref'), k['q'])
    else:
        for name in 'qk':
            refresh(name, t(name), t(name+'_ref'), k[name])
    refresh('v', t('v'), t('v_ref'), k['v']-k['ctx'])
    qkv = t('q_ref') + t('k_ref') + t('v_ref') + ['mask_0']
    plan(CORE, 'layer_0', qkv, 'ctx', qkv)
    refresh('ctx', t('ctx'), t('ctx_ref'), k['ctx'])
    projected = t('ctx_ref') + t('x')
    plan(O_LN1, 'layer_0', projected, 'h1', projected)
    refresh('h1', t('h1'), t('h1_ref'), k['h1'])
    for j in range(3):
        plan(FFN, f'l0_s{j}', t('h1_ref'), f'd{j}')
    terms = [[f'd{j}_{i}' for j in range(3)] for i in range(3)]
    stages.append(dict(kind='sum', name='ffn_sum', terms=terms, outputs=t('dsum'), release=sum(terms, [])))
    refresh('dsum', t('dsum'), t('ffn_ref'), k['ffn'])
    final = t('h1_ref') + t('ffn_ref')
    plan(LN2, 'layer_0', final, 'y', final)
    return stages


def stage_verdict(compilations, standalone, chain):
    if set(compilations) != {prior._label(a, n) for a in ARMS for n in NAMES[a]}:
        raise ValueError('Expected all nine compilation records')
    bundles = set()
    for arm in ARMS:
        for j, name in enumerate(NAMES[arm]):
            c = compilations[prior._label(arm, name)]
            if (not c['bundle_id'] or c['bundle_id'] in bundles or c['hecate_opt_invocations'] != int(j == 0)
                    or c['boot_count'] != BOOTS[arm] or (j and c['boot_contract_match'] is not True)):
                raise ValueError('Invalid compilation, Boot contract or duplicate bundle_id')
            bundles.add(c['bundle_id'])

    def summarize(rows, full):
        if set(rows) != set(TAGS):
            raise ValueError('Expected four decodes')
        for r in rows.values():
            if (r['host_boot_instructions'] != 0 or r['secret_key_assisted_refresh'] is not False
                    or r['native_boot_instructions'] != (50 if full else 1) or r['boot_trace_passed'] is not True
                    or (full and (r['intermediate_decryptions'] != 0 or r['internal_boot_instructions'] != 32
                        or r['boundary_boot_instructions'] != 18 or r['rotation_keys'] != 113))):
                raise ValueError('Invalid native chain audit')
            if (not 0 < r['online_execution_ms'] < math.inf or not 0 < r['allocated_peak_bytes'] < math.inf
                    or not 0 <= r['rel_max_imag'] < math.inf or any(not 0 <= r[key] < math.inf for key in prior.L2)
                    or any(not math.isfinite(r[key.replace('relative_l2', 'cosine')]) for key in prior.L2)):
                raise ValueError('Nonfinite or missing timing, allocation or decode')
        times = [r['online_execution_ms'] for r in rows.values()]
        result = dict(online_median_ms=float(np.median(times)), online_p95_ms=float(np.percentile(times, 95)),
                      peak_gib=max(r['allocated_peak_bytes'] for r in rows.values())/2**30,
                      native_boots=sum(r['native_boot_instructions'] for r in rows.values()), decodes=len(rows),
                      original_tolerance_passed_count=sum(r['original_tolerance_passed'] for r in rows.values()),
                      rel_max_imag=max(r['rel_max_imag'] for r in rows.values()))
        for key in prior.L2:
            cosine = key.replace('relative_l2', 'cosine')
            result[key] = max(r[key] for r in rows.values())
            result[cosine] = min(r[cosine] for r in rows.values())
        return result

    single, full = summarize(standalone, False), summarize(chain, True)
    quality = (max(single[k] for k in prior.L2 if k.startswith('approx_')) <= .005
               and single['rel_max_imag'] <= .0005 and full['approx_all_relative_l2'] <= .02
               and full['approx_all_cosine'] >= .999)
    gates = dict(memory_o=single['peak_gib'] <= 32., memory_chain=full['peak_gib'] <= 68.,
                 timing=full['online_median_ms'] <= 10500.)
    status = 'R29B_A800_FAILED'
    if quality:
        if all(gates.values()):
            status = 'R29B_A800_COMPLETE'
        elif sum(not passed for passed in gates.values()) == 1:
            status = 'R29B_A800_COMPLETE_PARTIAL'
    return dict(status=status, standalone=single, chain=full, gates=gates, quality=quality,
                formal_security='NOT_MET', compilations=5, rebindings=4, intermediate_decryptions=0)


def _rebind(stage, arm, name, target, graph, template):
    from arranger.export.template_reuse import rebind_compiled_template
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics

    package = stage/arm/MODES[arm]/'packages'/name
    binding = rebind_compiled_template(template[0], graph['template_signature'], package,
                                       prior._weights_path(stage, arm, name), target/'rebound',
                                       bundle_id=f'r29b-{arm}-{name}', audit=True,
                                       s2c_lazy_mulcc=MODES[arm], **prior.TEMPLATE)
    path, plan, audit, native = prior._plan_evidence(target/'rebound', arm, graph)
    meta = dict(_binding_report(binding), hecate_opt_invocations=0, bundle_id=plan['plaintext_bundle']['id'],
                **_binding_metrics(plan, audit, template[2], template[3]))
    return path, binding['bundle_dir'], plan, audit, native, meta


def _manifest(root, paths, shifts):
    directory = root/'a800-evidence'/'chain'
    spec = root/'stage'/LINEAR/MODES[LINEAR]/'packages'/'l0_q'/'config/operator-spec.json'
    result = dict(format_version=1, spec=str(spec), stages=chain_stages(shifts, paths),
                  external_inputs=_triple('x')+['mask_0'], final_outputs=_triple('y'))
    for key, file in (('fixtures', 'fixture.json'), ('reports', 'report.json'),
                      ('decodeds', 'decoded.json'), ('traces', 'runtime-trace.csv')):
        result[key] = [str(directory/tag/file) for tag in TAGS]
    return result


def _chain_fixture(stage, tag, ids):
    fixture = read(stage/'chain-fixtures'/f'{tag}.json')
    for row, key in zip(fixture['expected_outputs'], ids, strict=True):
        row['value_id'] = key
    return fixture


def _chain_trace(path, stages, native):
    expected = {}
    for stage in stages:
        name = stage['name']
        if stage['kind'] == 'plan':
            expected[name] = Counter(('compute', *key) for key in native[name].elements())
        elif stage['kind'] == 'refresh':
            expected[name] = Counter(('boundary', str(i), str(i)) for i in range(len(stage['inputs'])))
        else:
            expected[name] = Counter()
    observed, active = {}, None
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row['event'] == 'stage':
                active = row['op']
                if active in observed:
                    raise ValueError('Duplicate stage marker')
                observed[active] = Counter()
            elif row['op'] == 'Boot':
                observed[active][row['event'], row['ordinal'], row['id']] += 1
            elif row['event'] == 'comm_wait':
                raise ValueError('Unexpected host communication during chain execution')
    if list(observed) != list(expected) or observed != expected:
        raise ValueError('Runtime trace differs from station-by-station native Boot contract')


def _check_ckks(fixture, decoded, report):
    """Use the runner's original complex error at each slot, including the standalone run."""
    reference = np.asarray([row['values'] for row in fixture['expected_outputs']])
    real = np.asarray([row['real'] for row in decoded['outputs']])
    imag = np.asarray([row['imaginary'] for row in decoded['outputs']])
    ratio = np.hypot(real-reference, imag)/(1e-5 + 1e-4*np.abs(reference))
    worst = float(ratio.max())
    bad = int(np.count_nonzero(ratio > 1.))
    if (ratio.shape != (3, prior.SLOTS) or not np.isfinite(ratio).all()
            or not math.isclose(worst, report['comparison']['J'], rel_tol=1e-12)
            or bad != report['comparison']['bad_slots']
            or report['comparison']['slots_checked'] != ratio.size or (worst <= 1) != report['passed']):
        raise ValueError('CKKS independent comparison differs')
    return dict(J=worst, bad_slots=bad, original_tolerance_passed=worst <= 1)


def _score_chain(root, stages, native, output_ids):
    stage = root/'stage'
    spec = stage/LINEAR/MODES[LINEAR]/'packages'/'l0_q'/'config/moduli.json'
    moduli = read(spec)
    exact = _load(stage/'refs/layer0_exact.npy')
    masks = _load(stage/'refs/rep4_mask.npy')
    rows = {}
    names = {step['name'] for step in stages}
    keys = set()
    for arm in ARMS:
        keys.update(read(stage/arm/MODES[arm]/'trace/trace_rotation_summary.json')['offsets'])
    for i, tag in enumerate(TAGS):
        path = root/'a800-evidence'/'chain'/tag
        fixture = read(path/'fixture.json')
        if fixture != _chain_fixture(stage, tag, output_ids):
            raise ValueError('Chain fixture differs from frozen input or reference')
        r, decoded = read(path/'report.json'), read(path/'decoded.json')
        _chain_trace(path/'runtime-trace.csv.rank0.csv', stages, native)
        if (r['stage'] != 'complete' or r['profile_id'] != PROFILE or r['real_ternary_secret'] != 'PASS'
                or r['actual_q_moduli'] != moduli['q_primes'] or r['actual_p_moduli'] != moduli['p_primes']
                or {k % prior.SLOTS for k in r['rotation_key_basis']} != {k % prior.SLOTS for k in keys}
                or [str(v['value_id']) for v in decoded['outputs']] != list(map(str, output_ids))
                or r['formal_security'] != 'NOT_EVALUATED' or r['boot_implementation'] != 'native_device_bootstrap'):
            raise ValueError('Chain target, decode, rotation or security evidence differs')
        timings, peaks = r['stage_timings'], r['stage_peak_allocated_bytes']
        if (set(timings) != names or set(peaks) != names or not all(0 < v < math.inf for v in timings.values())
                or not all(0 < v < math.inf for v in peaks.values())
                or not math.isclose(sum(timings.values()), r['online_execution_ms'], rel_tol=1e-12)):
            raise ValueError('Chain measurement mismatch')
        score = prior._score_slots(fixture, decoded, exact[i], masks[i].astype(bool), feature_major=True)
        score.update(_check_ckks(fixture, decoded, r))
        fields = ('native_boot_instructions', 'internal_boot_instructions', 'boundary_boot_instructions',
                  'host_boot_instructions', 'intermediate_decryptions', 'secret_key_assisted_refresh',
                  'stage_timings', 'stage_peak_allocated_bytes', 'online_execution_ms', 'shared_init_ms',
                  'input_encryption_ms', 'key_generation_ms', 'shared_setup_ms')
        rows[tag] = dict(score, **{key: r[key] for key in fields}, rotation_keys=len(r['rotation_key_basis']),
                         allocated_peak_bytes=max(peaks.values()), boot_trace_passed=True)
    return rows


def _a800(args):
    from arranger.experiments.r26b_bert_base_t128_eval import _execute_runner, _settle

    root = args.root.resolve()
    stage = root/'stage'
    selection = _selection(stage)
    env = resolve_slurm_environment()
    if env['node'] != 'gpu9' or env['partition'] != 'dzagexclu12' or args.runner.name != 'poseidon_s2c_plan_runner_r29b':
        raise ValueError('Expected Southwest gpu9 and the isolated R29b runner')
    if (root/'a800-summary.json').exists() or (root/'a800-evidence').exists():
        raise ValueError('Expected a fresh directory')
    result = dict(status='R29B_A800_BLOCKED', **env, profile=PROFILE, builds={}, formal_security='NOT_MET',
                  confirm_sample_reads=0, report_sample_reads=0, slurm_jobs_created=1, slurm_jobs_cancelled=0,
                  library_rebuilds=0)
    summary = root/'a800-summary.json'
    native, paths = {}, {}
    try:
        old._smoke(root, args)
        with _interfaces():
            for arm in ARMS:
                graph = selection[arm]
                for i, name in enumerate(NAMES[arm]):
                    key = prior._label(arm, name)
                    print(key, 'compile' if not i else 'rebind', flush=True)
                    target = root/'a800-evidence'/arm/name
                    target.mkdir(parents=True)
                    package = prior._arm_path(stage, arm, graph)/'packages'/name
                    if i == 0:
                        template = compiled = prior._compile(args, stage, arm, package, target, graph)
                    else:
                        compiled = _rebind(stage, arm, name, target, graph, template)
                    paths[arm, name] = compiled[:2]
                    native[key] = compiled[4]
                    meta = result['builds'][key] = compiled[-1]
                    if (meta['encode_count'] != graph['encodes'] or (i and not meta['boot_contract_match'])
                            or len(set(r['bundle_id'] for r in result['builds'].values())) != len(paths)):
                        raise ValueError(f'{key}: bundle or rebind mismatch')
                    write(target/'compilation.json', meta)
                    if arm == O_LN1:
                        standalone = package, target, compiled
                    if arm == LN2:
                        output_ids = compiled[2]['final_outputs']
                    write(summary, result)
        print('Running standalone O_Res_LN1', flush=True)
        _settle(env['device'])
        result['single_session'] = prior._run_device(args, stage, O_LN1, 'layer_0', *standalone,
                                                      selection[O_LN1], env['gpu_uuid'])
        for tag, row in result['single_session']['runs'].items():
            case = standalone[1]/tag
            row.update(_check_ckks(read(case/'fixture.json'), read(case/'decoded.json'), read(case/'report.json')))
            write(case/'metrics.json', row)
        write(summary, result)
        manifest = _manifest(root, paths, read(stage/'boundary-scales.json')['shifts'])
        directory = root/'a800-evidence'/'chain'
        for tag in TAGS:
            write(directory/tag/'fixture.json', _chain_fixture(stage, tag, output_ids))
        write(directory/'manifest.json', manifest)
        print('Running Layer 0 device chain', flush=True)
        _settle(env['device'])
        command = [str(args.runner), '--chain', str(directory/'manifest.json'), '--s2c-profile', PROFILE,
                   '--rotation-limit', '160']
        code, wall, peak = _execute_runner(command, directory, env['gpu_uuid'])
        result.update(runner_exit=code, chain_process_s=wall, chain_process_peak_mib=peak)
        if code not in (0, 1):
            raise ValueError(f'Chain runner exited {code}')
        rows = result['chain_runs'] = _score_chain(root, manifest['stages'], native, output_ids)
        result.update(stage_verdict(result['builds'], result['single_session']['runs'], rows))
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write(summary, result)
    print(result['status'], flush=True)
    return 0 if result['status'].startswith('R29B_A800_COMPLETE') else 1


def verify_a800(output):
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics, _compare_verdict, _payloads

    stage, evidence = output/'stage', output/'a800-evidence'
    selection = _selection(stage)
    saved = read(output/'a800-summary.json')
    if (saved['partition'] != 'dzagexclu12' or saved['node'] != 'gpu9' or saved['profile'] != PROFILE
            or saved['slurm_jobs_created'] != 1 or saved['slurm_jobs_cancelled'] or saved['library_rebuilds']
            or saved['confirm_sample_reads'] or saved['report_sample_reads'] or saved['runner_exit'] not in (0, 1)
            or not read(output/'toolchain-smoke/result.json')['loaded_libraries']):
        raise ValueError('Unexpected allocation or toolchain')
    manifest = read(evidence/'chain/manifest.json')
    remote = Path(manifest['fixtures'][0]).parents[3]
    paths, native, builds, single, lines = {}, {}, {}, {}, []
    with _interfaces():
        for arm in ARMS:
            graph = selection[arm]
            for i, name in enumerate(NAMES[arm]):
                key = prior._label(arm, name)
                root = evidence/arm/name
                compiled = root/('rebound' if i else 'compiled')
                path, plan, audit, native[key] = prior._plan_evidence(compiled, arm, graph)
                meta = builds[key] = read(root/'compilation.json')
                bundle, = compiled.glob('*.bundle')
                paths[arm, name] = (remote/path.relative_to(output), remote/bundle.relative_to(output))
                if (meta != saved['builds'][key] or meta['bundle_id'] != read(bundle/'manifest.json')['bundle_id']
                        or meta['bundle_id'] != plan['plaintext_bundle']['id'] or meta['boot_count'] != audit['boot_count']
                        or meta['encode_count'] != len(_payloads(plan)) or meta['encode_count'] != graph['encodes']
                        or read(compiled/'agent_boot_trace.json') != read(stage/arm/MODES[arm]/'trace/agent_boot_trace.json')):
                    raise ValueError(f'{key}: template metadata or Boot identity differs')
                if i:
                    comparison = _binding_metrics(plan, audit, base_plan, base_audit)
                    if (any(meta[k] != v for k, v in comparison.items())
                            or meta['structure_signature'] != graph['template_signature']):
                        raise ValueError(f'{key}: mismatched rebinding')
                else:
                    base_plan, base_audit = plan, audit
                if arm == LN2:
                    output_ids = plan['final_outputs']
                if arm == O_LN1:
                    moduli = read(stage/arm/MODES[arm]/'packages'/name/'config/moduli.json')
                    for j, tag in enumerate(TAGS):
                        fixture = prior._bound_fixture(stage, arm, name, tag, plan, graph)
                        if read(root/tag/'fixture.json') != fixture:
                            raise ValueError('Standalone fixture differs')
                        single[tag] = prior._score_device(stage, arm, name, j, root/tag, fixture, native[key],
                                                          moduli, graph, _independent_trace)
                        single[tag].update(_check_ckks(fixture, read(root/tag/'decoded.json'),
                                                       read(root/tag/'report.json')))
                lines.append(f'{key} verified, {len(native[key])} internal Boots')
    if manifest != _manifest(remote, paths, read(stage/'boundary-scales.json')['shifts']):
        raise ValueError('Device chain routing differs from the authorized calibration')
    rows = _score_chain(output, manifest['stages'], native, output_ids)
    verdict = stage_verdict(builds, single, rows)
    if (not _compare_verdict(rows, saved['chain_runs']) or not _compare_verdict(single, saved['single_session']['runs'])
            or not _compare_verdict(verdict, {k: saved[k] for k in verdict})):
        raise ValueError('Mac independent metrics or verdict differ')
    lines.extend(('5 compiled, 4 rebound, 9 unique bundles', 'Standalone 4 decodes, 4 native Boots',
                  'Layer 0 4 decodes, 128 internal + 72 boundary native Boots, 0 intermediate decryptions',
                  verdict['status']))
    (output/'a800-verification.log').write_text('\n'.join(lines)+'\n')
    return verdict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', '_worker'):
        p = commands.add_parser(command)
        p.add_argument('--model', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--baseline', type=Path, default=old.DEFAULT_OUTPUT)
        p.add_argument('--layout', type=Path, default=old.DEFAULT_OUTPUT.with_name('r29a'))
        if command == '_worker':
            p.add_argument('--component', choices=COMPONENTS, required=True)
            p.add_argument('--scratch', type=Path, required=True)
    p = commands.add_parser('a800')
    for flag in ('root', 'hecate-opt', 'runner'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.set_defaults(resume=False)
    commands.add_parser('verify_a800').add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'verify_a800':
        print(verify_a800(args.output)['status'])
        return 0
    return {'prepare': _prepare, '_worker': _worker, 'a800': _a800}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())

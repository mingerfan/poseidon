"""R29a BERT-base layout boundaries, nine-stage replay and 12-layer inventory."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import gc
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from arranger.runners.slurm_a800 import SlurmA800Config, build_srun_command, resolve_slurm_environment
from . import r28b_dzeshell_bert_l0_eval as old

prior = old.prior
read, write = old.read, old.write
LINEAR, O_LN1, LN2 = ARMS = ('linear768_to_token', 'o_res_ln1_from_token', 'res_ln2_3shard')
INSTANCES = {LINEAR: ('l0_q', 'l0_k', 'l0_v'), O_LN1: ('layer_0',), LN2: ('layer_0',)}
INPUTS = {LINEAR: 3, O_LN1: 6, LN2: 12}
COUNTS = {LINEAR: (0, 2442, 141, 46, 3), O_LN1: (14, 2460, 157, 46, 11), LN2: (14, 18, 16, 8, 8)}
LIMITS = {LINEAR: (1e-5, .0001, 28), O_LN1: (.005, .0005, 32), LN2: (.005, .0005, 24)}
TAGS = prior.REP4_TAGS
COMPONENTS = ('boundaries', *(f'repack_{arm}' for arm in ARMS), *ARMS,
              'closed_loop', 'profile12', 'readiness')
HEADER = '@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)'


def _source(arm, domain=None):
    cipher = 'Cipher[1,128,768]'
    if arm == LINEAR:
        return f'''{HEADER}
def r29a_linear768_to_token(x: {cipher}):
    h = pack(x, layout="multi_feature", gap=256)
    y = linear(h, w=W["w"], b=W["b"], algo="bsgs")
    z = relayout(y, layout="multi_token", gap=256)
    return z
'''
    norm = (f'eps=1e-12, rsqrt_method="remez", rsqrt_domain={tuple(domain)}, '
            'rsqrt_deg=15, rsqrt_fit="relative"')
    if arm == O_LN1:
        return f'''{HEADER}
def r29a_o_res_ln1_from_token(ctx: {cipher}, res: {cipher}):
    t = pack(ctx, layout="multi_token", gap=256)
    h = pack(res, layout="multi_feature", gap=256)
    c = relayout(t, layout="multi_feature", gap=256)
    o = linear(c, w=W["o.w"], b=W["o.b"], algo="bsgs")
    r = add(o, h)
    y = layernorm(r, w=W["ln1.w"], b=W["ln1.b"], {norm})
    return y
'''
    if arm != LN2:
        raise ValueError(arm)
    return f'''{HEADER}
def r29a_res_ln2_3shard(res: {cipher}, d0: {cipher}, d1: {cipher}, d2: {cipher}):
    h = pack(res, layout="multi_feature", gap=256)
    a = pack(d0, layout="multi_feature", gap=256)
    b = pack(d1, layout="multi_feature", gap=256)
    c = pack(d2, layout="multi_feature", gap=256)
    s01 = add(a, b)
    s012 = add(s01, c)
    p = bias(s012, b=W["ffn.b2"], axis=2)
    r = add(p, h)
    y = layernorm(r, w=W["ln2.w"], b=W["ln2.b"], {norm})
    return y
'''


def _weights(path):
    return {k: np.asarray(v, dtype=np.float64) for k, v in old._load_weights(path).items()}


def _boundaries(args):
    from safetensors import safe_open
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.transformer_tensor import run

    root, base = args.output, args.baseline
    manifest = read(args.model / 'split_manifest.json')
    if (manifest['calibration_split'], manifest['heldout_split'], manifest['confirm_sample_reads'],
            manifest['report_sample_reads']) != ('train[0:256]', 'train[256:512]', 0, 0):
        raise ValueError('Unexpected BERT data partition')
    (root / 'weights').mkdir()
    refs = root / 'refs'
    refs.mkdir()
    with safe_open(str(args.model / 'hf/model.safetensors'), framework='numpy') as archive:
        b2 = archive.get_tensor('bert.encoder.layer.0.output.dense.bias').astype(np.float64)
    if b2.shape != (768,) or not np.any(b2):
        raise ValueError('Expected the nonzero full FFN output bias')
    cases = {}
    for arm, previous in zip(ARMS, (old.LINEAR, old.O_LN1, old.LN2), strict=True):
        for name in INSTANCES[arm]:
            saved = read(prior._frozen_path(base, previous, name))
            norm = next(iter(saved.values()), {})
            source, program, table = bert._freeze(_source(arm, norm.get('domain')))
            if norm and next(iter(table.values()))['coefficients'] != norm['coefficients']:
                raise ValueError('Frozen rsqrt coefficients changed')
            weights = _weights(prior._weights_path(base / 'stage', previous, name))
            if arm == LN2:
                weights['ffn.b2'] = b2
            np.savez(prior._weights_path(root, arm, name), **weights)
            prior._program_path(root, arm, name).write_text(source)
            write(prior._frozen_path(root, arm, name), table)
            cases[arm, name] = program, table, weights

    # Recreate each shard input from the same authorized, exact train trajectory.
    ffn = parse(prior._program_path(base, old.FFN, 'l0_s0').read_text())
    parts = [_weights(prior._weights_path(base / 'stage', old.FFN, f'l0_s{i}')) for i in range(3)]
    summaries = {}
    for split, prefix, count in (('calibration', 'cal', 16), ('heldout', 'held', 256)):
        data = bert._data(args.model, split)
        mask = data['mask']
        if prefix == 'held':
            reps = bert._rep4(mask)
            if reps != read(base / 'rep4_manifest.json'):
                raise ValueError('REP4 differs from R28b')
            positions = [row['position'] for row in reps]
            write(root / 'rep4_manifest.json', reps)
            np.save(refs / 'rep4_mask.npy', mask[positions], allow_pickle=False)
        else:
            positions = list(range(count))
        context = np.load(base / 'exact-inputs' / f'{prefix}_ctx_l0.npy', mmap_mode='r', allow_pickle=False)
        residual = np.load(base / 'exact-inputs' / f'{prefix}_ffn_l0.npy', mmap_mode='r', allow_pickle=False)
        for (arm, name), (program, table, weights) in cases.items():
            stem = prior._label(arm, name)
            metrics, violations, saved = dict(all=[], active=[]), Counter(), defaultdict(dict)
            for start in range(0, count, 2):
                rows = slice(start, start + 2)
                x = data['x'][rows].astype(np.float64)
                if arm == LINEAR:
                    inputs = dict(x=x)
                elif arm == O_LN1:
                    inputs = dict(ctx=context[rows], res=x)
                else:
                    h = residual[rows]
                    inputs = dict(res=h, **{f'd{i}': run(ffn, w, dict(x=h), act_mode='exact')
                                            for i, w in enumerate(parts)})
                fields = dict(inputs)
                if prefix == 'held':
                    exact = run(program, weights, inputs, act_mode='exact')
                    approx = bert._frozen_forward(program, weights, inputs, table, violations)
                    fields.update(exact=exact, approx=approx)
                    for a, e, active in zip(approx, exact, mask[rows].astype(bool), strict=True):
                        metrics['all'].append(bert._l2(a, e))
                        metrics['active'].append(bert._l2(a[active], e[active]))
                for pos in positions:
                    if start <= pos < start + 2:
                        for key, arr in fields.items():
                            saved[key][pos] = arr[pos - start].copy()
            arrays = {k: np.stack([v[p] for p in positions]) for k, v in saved.items()}
            if prefix == 'cal':
                if name == INSTANCES[arm][0]:
                    np.savez(root / f'cal-{arm}.npz', **arrays)
                continue
            for key, array in arrays.items():
                np.save(refs / f'{stem}_{key}.npy', array, allow_pickle=False)
            values = {key: bert._distribution(rows) for key, rows in metrics.items()}
            passed = (len(violations) == int(arm != LINEAR) and not any(violations.values())
                      and all(row['median'] <= 1e-4 and row['max'] <= 1e-4 for row in values.values()))
            summaries[stem] = dict(samples=count, relative_l2=values, violations=dict(violations), passed=passed)
        del data, residual, context
    write(root / 'plaintext-quality.json', summaries)
    if not all(v['passed'] for v in summaries.values()):
        raise ValueError('Boundary plaintext quality or domain mismatch')
    return summaries


def _repack(args, arm):
    from arranger.backends.streaming_count import StreamingCountBackend
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
    from arranger.lower import lower

    root, name = args.output, INSTANCES[arm][0]
    source = prior._program_path(root, arm, name).read_text()
    weights = _weights(prior._weights_path(root, arm, name))
    frozen = read(prior._frozen_path(root, arm, name))
    _, program = _gpu_program(source, PoseidonGpuProfile('s2c_q50p25'), token_layout='token')
    backend = StreamingCountBackend(prior.SLOTS)
    lower(program, weights, backend, frozen_approximations=frozen)
    stats = backend.stats()
    ops = stats['counts']
    keys = {step % prior.SLOTS for step in stats['rot_steps']} - {0}
    counts = (ops.get('mul_cc', 0), ops['mul_cp'], ops['rot'], len(keys), stats['max_total_depth'])
    expected = COUNTS[arm]
    min_cp = expected[1] - (0 if arm == LINEAR else 9)
    if (counts[0] != expected[0] or counts[2:] != expected[2:] or not min_cp <= counts[1] <= expected[1]):
        raise ValueError(f'{arm}: expected {COUNTS[arm]}, got {counts}')
    del backend
    package = repack_program(source, weights, frozen, root / 'repacked' / arm,
                             scale_mode='s2c_q50p25', token_layout='token',
                             calibration_inputs=_weights(root / f'cal-{arm}.npz'),
                             boot_atten_mode='xavg_sens', boot_range_cap=.36, atten_noise_weight=.05,
                             latency_model='profile')
    plan = read(package / 'config/refresh_plan.json')
    boot_nodes = sorted({item[-1] for field in ('substitutions', 'outputs') for item in plan[field]})
    if len(boot_nodes) != plan['boots']:
        raise ValueError(f'{arm}: Boot source count differs from the plan')
    info = dict(package=str(package.relative_to(root)), counts=counts, boots=plan['boots'],
                boot_nodes=boot_nodes, calibration_samples=16)
    write(root / f'repack_{arm}-metrics.json', info)
    if not 0 <= plan['boots'] <= (3 if arm == O_LN1 else 0):
        raise ValueError(f'{arm}: Boot budget exceeded')
    return info


@contextmanager
def _interfaces():
    # The R27a helpers use a single token-output arm and a table of input widths.
    # Supply the new interfaces only for this call. The original audit logic stays intact.
    with patch.dict(prior.INPUT_COUNTS, INPUTS), patch.object(prior, 'ARM_CORE_ATTN', LINEAR):
        yield


def _emit(args, arm):
    root = args.output
    counts = read(root / f'repack_{arm}-metrics.json')
    instances = tuple((name, 0, None) for name in INSTANCES[arm])
    with (_interfaces(), patch.dict(old.INSTANCES, {arm: instances}), patch.dict(old.MODES, {arm: 'off'}),
          patch.dict(prior.BOOT_COUNTS, {arm: counts['boots']})):
        result = old._emit(args, arm)
    if (result['graph'][0] != counts['boots'] or result['inputs'] != INPUTS[arm]
            or result['graph'][4] != COUNTS[arm][3] or result['outputs'] != 3):
        raise ValueError(f'{arm}: emitted interface differs from the boundary plan')
    return result


def _reference(args, x, mask):
    """Tensor reference using the frozen nonlinearities and one unsplit width-3072 FFN."""
    from arranger.dsl.parser import parse
    from arranger.experiments.r26a_bert_base_t128_eval import _frozen_forward

    base = args.baseline

    def forward(arm, name, **inputs):
        program = parse(prior._program_path(base, arm, name).read_text())
        weights = _weights(base / 'full-ffn-weights.npz' if arm == old.FFN else
                           prior._weights_path(base / 'stage', arm, name))
        return _frozen_forward(program, weights, inputs, read(prior._frozen_path(base, arm, name)), Counter())

    qkv = {key: forward(old.LINEAR, 'l0_' + key, x=x) for key in 'qkv'}
    ctx = forward(old.CORE, 'layer_0', **qkv, mask=mask)
    residual = forward(old.O_LN1, 'layer_0', ctx=ctx, res=x)
    bias = _weights(prior._weights_path(args.output, LN2, 'layer_0'))['ffn.b2']
    return forward(old.LN2, 'layer_0', ffn=forward(old.FFN, 'l0_s0', x=residual) + bias, res=residual)


def _play_group(args, arm, batches, evidence):
    """Use the exact emitted SSA, substituting only the rebound encode payloads."""
    from arranger.experiments.r19a_s2c_gpu_eval import _trace_instructions, _replay_trace
    from arranger.export.template_reuse import capture_package_template

    if arm in ARMS:
        root, paths, names = args.output, args.output / 'staged', INSTANCES[arm]
    else:
        root = paths = args.baseline / 'stage'
        names = tuple(name for name, _, _ in old.INSTANCES[arm])
    mode = old.MODES.get(arm, 'off')
    directory = paths / arm / mode
    graph = read(directory / 'graph.json')
    templates = directory / 'trace'
    boots = read(templates / 'agent_boot_trace.json')
    tape = _trace_instructions(templates / 'trace_model.mlir.gz')
    operations, results, uses = tape[0], tape[2], tape[3]
    encoded = [out for out, op, _, _ in operations if op == 'encode']
    keyed = [(out, op, operands, out if op == 'encode' else prop)
             for out, op, operands, prop in operations]
    outputs = []
    for i, name in enumerate(names):
        if i:
            cap = capture_package_template(directory / 'packages' / name, prior._weights_path(root, arm, name),
                                           s2c_lazy_mulcc=mode, **prior.TEMPLATE)
            if cap['structure_signature'] != graph['template_signature'] or cap['earth_boots'] != boots:
                raise ValueError(f'{arm}/{name}: rebound structure differs')
            tape = keyed, dict(zip(encoded, cap['encode_payloads'], strict=True)), results, uses
            del cap
        values, samples = [], {}
        for tag, inputs in zip(TAGS, batches, strict=True):
            if len(inputs) != graph['inputs']:
                raise ValueError(f'{arm}/{name}: input ciphertext count mismatch')
            slots, peaks = _replay_trace(tape, inputs)
            if slots.shape != (3, prior.SLOTS) or not np.isfinite(slots).all() or len(peaks) != len(boots):
                raise ValueError(f'{arm}/{name}: invalid raw stage output')
            values.append(slots)
            samples[tag] = dict(boots=len(peaks), max_boot_peak=max(peaks.values(), default=0.))
        outputs.append(np.stack(values))
        evidence[prior._label(arm, name)] = samples
        del tape
        gc.collect()
    return outputs


def _closed_loop(args):
    from arranger.kernels.layout import MultiTokenLayout, pack_sequence, unpack_sequence

    refs = args.output / 'refs'
    x = np.load(refs / f'{LINEAR}_l0_q_x.npy', allow_pickle=False)
    masks = np.load(refs / 'rep4_mask.npy', allow_pickle=False)
    expected = _reference(args, x, masks)
    layout = MultiTokenLayout(prior.SLOTS, 128, 768, 256, feature_major=True)
    initial = np.stack([pack_sequence(item, layout) for item in x])
    mask_slots = np.zeros((len(TAGS), 1, prior.SLOTS))
    mask_slots[:, 0, :128] = masks
    rows = {}
    qkv = _play_group(args, LINEAR, initial, rows)
    ctx, = _play_group(args, old.CORE, np.concatenate([*qkv, mask_slots], axis=1), rows)
    residual, = _play_group(args, O_LN1, np.concatenate([ctx, initial], axis=1), rows)
    shards = _play_group(args, old.FFN, residual, rows)
    result, = _play_group(args, LN2, np.concatenate([residual, *shards], axis=1), rows)
    actual = np.stack([unpack_sequence(values, layout) for values in result])
    delta = np.abs(actual - expected)
    report = dict(stages=rows, samples=len(TAGS), intermediate_repack_count=0, full_ffn_width=3072,
                  max_abs_error=float(delta.max()), per_sample=dict(zip(TAGS, delta.max(axis=(1, 2)).tolist())))
    write(args.output / 'layer0-closed-loop.json', report)
    if len(rows) != 9 or not np.all(delta <= 1e-12):
        raise ValueError('Nine-stage closed loop diverged from the unsplit Layer 0 tensor forward')
    return report


def _profile12(args):
    from arranger.dsl.parser import parse
    from arranger.experiments import r26a_bert_base_t128_eval as bert
    from arranger.transformer_tensor import run

    weights = bert._all_weights(args.model)
    sample = bert._data(args.model, 'calibration')
    ranges = [{arm: {} for arm in bert.BLOCKS} for _ in weights]
    programs = {arm: parse(bert._source(arm)) for arm in bert.BLOCKS}
    if len(weights) != 12 or len(sample['x']) != 256:
        raise ValueError('Incomplete layer or calibration inventory')
    for start in range(0, 256, 4):
        sl = slice(start, start + 4)
        state = sample['x'][sl]
        for layer, tensors in enumerate(weights):
            for arm in bert.BLOCKS:
                inputs = dict(x=state)
                if arm == bert.ARM_ATTN:
                    inputs['mask'] = sample['mask'][sl]
                state = run(programs[arm], tensors[arm], inputs, act_mode='exact',
                            observer=bert._ranges(ranges[layer][arm]))
    write(args.output / 'layer12-profile.json', ranges)
    return dict(calibration_samples=256, layers=len(weights))


def _inventory(frozen, bert):
    """Count structural templates. Fitted scalar values are rebound, not template keys."""
    from arranger.dsl.parser import parse

    groups = {key: defaultdict(list) for key in (LINEAR, old.CORE, O_LN1, old.FFN, LN2)}
    layers = []
    for i, row in enumerate(frozen):
        attn, ffn = [parse(row[b]['source']) for b in bert.BLOCKS]
        def structural(op):
            attrs = {k: v for k, v in op.attrs.items() if v is not None and
                     (k.endswith(('method', 'deg', 'deg0', 'iters', 'fit')) or k == 'steps')}
            if op.kind == 'layernorm':
                lo, hi = op.attrs['rsqrt_domain']
                attrs['fused'] = (attrs['rsqrt_method'] in ('cheb', 'remez')
                                  and abs(2. / ((hi - lo) * 768)) >= 1e-4)
            return tuple(sorted(attrs.items()))
        soft, = (op for op in attn.ops if op.kind == 'softmax')
        norm1, = (op for op in attn.ops if op.kind == 'layernorm')
        norm2, = (op for op in ffn.ops if op.kind == 'layernorm')
        gelu, = (op for op in ffn.ops if op.kind == 'act')
        layers.append(dict(layer=i, softmax_steps=soft.attrs['steps']))
        groups[LINEAR][(('width', 768),)].extend(f'l{i}_{key}' for key in 'qkv')
        for name, op in ((old.CORE, soft), (O_LN1, norm1), (LN2, norm2)):
            groups[name][structural(op)].append(f'layer_{i}')
        groups[old.FFN][structural(gelu)].extend(f'l{i}_s{j}' for j in range(3))
    arms = {}
    for arm, classes in groups.items():
        count = sum(map(len, classes.values()))
        arms[arm] = dict(instances=count, unique_templates=len(classes), zero_compile_rebindings=count-len(classes),
                         groups=[dict(signature=dict(key), instances=ids) for key, ids in classes.items()])
    total = sum(r['unique_templates'] for r in arms.values())
    if len(layers) != 12 or sum(a['instances'] for a in arms.values()) != 108:
        raise ValueError('Incomplete BERT-base structural inventory')
    return dict(layers=layers, arms=arms, instances=108, required_compilations=total,
                zero_compile_rebindings=108-total, scope='structural readiness, no 12-layer compilation')


def _readiness(args):
    from arranger.experiments import r26a_bert_base_t128_eval as bert

    quality = bert._chain(args)
    report = dict(_inventory(read(args.output / 'chain12-frozen.json'), bert),
                  calibration_samples=256, heldout=quality, confirm_sample_reads=0, report_sample_reads=0)
    write(args.output / 'bert12-readiness.json', report)
    if quality['samples'] != 256 or quality['top1_match'] != 256 or quality['total_violations']:
        raise ValueError('Full BERT-base heldout chain missed the agreement or domain requirement')
    return report


def _worker(args):
    component = args.component
    actions = dict(boundaries=_boundaries, closed_loop=_closed_loop, profile12=_profile12, readiness=_readiness)
    started, record = perf_counter(), dict(component=component)
    try:
        if component in actions:
            metrics = actions[component](args)
        elif component.startswith('repack_'):
            metrics = _repack(args, component.removeprefix('repack_'))
        else:
            metrics = _emit(args, component)
        record.update(status='complete', metrics=metrics)
    except Exception as exc:
        record.update(status='blocked', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record.update(wall_s=perf_counter() - started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output / f'{component}.json', record)


def _baseline(baseline):
    if (baseline['status'] not in ('R28B_A800_COMPLETE', 'R28B_A800_COMPLETE_PARTIAL')
            or baseline['node'] != 'gpu9' or baseline['partition'] != SlurmA800Config().partition
            or not baseline['gpu_uuid'] or baseline['profile'] != prior.BOOT_PROFILE
            or not baseline['ffn_reconstruction_passed'] or baseline['samples'] != 36
            or baseline['native_boots'] != 124 or baseline['native_boots_per_layer'] != 31
            or set(baseline['summaries']) != set(old.ARMS) or set(baseline['arms']) != set(old.ARMS)):
        raise ValueError('Incomplete or incompatible R28b baseline')
    bundles, costs = set(), {}
    for arm, rows in old.INSTANCES.items():
        names = {row[0] for row in rows}
        if set(baseline['arms'][arm]) != names or set(baseline['summaries'][arm]) != names:
            raise ValueError(f'Missing R28b instance in {arm}')
        costs[arm] = 0.
        for name in sorted(names):
            bundle = baseline['arms'][arm][name]['compilation']['bundle_id']
            metrics = baseline['summaries'][arm][name]
            elapsed = metrics['online_median_ms']
            if (not bundle or bundle in bundles or not math.isfinite(elapsed) or elapsed <= 0
                    or metrics['native_boots_per_sample'] != prior.BOOT_COUNTS[arm]):
                raise ValueError(f'Invalid R28b result for {arm}/{name}')
            bundles.add(bundle)
            costs[arm] += elapsed
    if len(bundles) != 9 or not math.isclose(sum(costs.values()), baseline['cross_cluster']['r28b_online_ms'],
                                             rel_tol=1e-12):
        raise ValueError('R28b measured time or bundle count differs')
    return bundles, costs


def _prepare(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    if sys.platform != 'darwin' or any(os.environ.get(key) != '1' for key in prior.THREADS):
        raise ValueError('Mac preparation requires the single-thread environment')
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    baseline = read(args.baseline / 'a800-summary.json')
    _baseline(baseline)
    if (args.baseline / 'a800-verification.log').read_text().splitlines()[-1] != baseline['status']:
        raise ValueError('R28b baseline must be independently verified')
    command = [sys.executable, '-B', '-m', __spec__.name, '_worker', '--model', str(args.model),
               '--output', str(root), '--baseline', str(args.baseline)]
    components = {}
    summary = dict(status='R29A_MAC_BLOCKED', components=components, confirm_sample_reads=0,
                   report_sample_reads=0, formal_security='NOT_MET')
    try:
        for component in COMPONENTS:
            print(f'{component} starting', flush=True)
            row = components[component] = run_component(root, command, component)
            print(f"{component} {row['status']} RSS {row['guard_peak_rss_bytes'] / 2**30:.3f} GiB", flush=True)
            if row['status'] != 'complete' or row['guard_peak_rss_bytes'] > old.RSS_LIMIT:
                return 1
        arms = {arm: components[arm]['metrics'] for arm in ARMS}
        stage = root / 'stage'
        stage.mkdir()
        for arm in ARMS:
            shutil.move(root / 'staged' / arm, stage / arm)
        for name in ('weights', 'refs'):
            shutil.copytree(root / name, stage / name)
        shutil.copy2(root / 'rep4_manifest.json', stage)
        write(stage / 'r28b-baseline.json', baseline)
        write(stage / 'selection.json', dict(status='R29A_MAC_PASS', arms=arms))
        _selection(stage)
        summary.update(status='R29A_MAC_PASS', samples=20, instances=5,
                       peak_rss_bytes=max(v['guard_peak_rss_bytes'] for v in components.values()))
        return 0
    finally:
        write(root / 'mac-summary.json', summary)
        print(summary['status'], flush=True)


def _selection(stage):
    saved = read(stage / 'selection.json')
    reps = read(stage / 'rep4_manifest.json')
    if (saved['status'] != 'R29A_MAC_PASS' or set(saved['arms']) != set(ARMS)
            or tuple(row['tag'] for row in reps) != TAGS):
        raise ValueError('Missing authorized selection')
    for arm, row in saved['arms'].items():
        if (set(row['layers']) != set(INSTANCES[arm]) or row['inputs'] != INPUTS[arm]
                or row['outputs'] != 3 or row['graph'][4] != COUNTS[arm][3]
                or not 0 <= row['graph'][0] <= (3 if arm == O_LN1 else 0)):
            raise ValueError(f'{arm}: invalid interface')
        for name, tests in row['layers'].items():
            quant = row['quantization'][name]
            if (set(tests) != set(TAGS) or set(quant) != set(TAGS)
                    or any(not t['math_pass'] or not t['max_boot_peak'] <= .85
                           or t['sites'] != row['graph'][0] or not quant[tag] <= 1e-3 for tag, t in tests.items())):
                raise ValueError(f'{arm}/{name}: missing ideal or 28-bit audit')
    return saved['arms']


def stage_verdict(arms, selection, baseline):
    previous, costs = _baseline(baseline)
    if set(arms) != set(ARMS) or set(selection) != set(ARMS):
        raise ValueError('Incomplete R29a arms')
    summaries, gates, bundles = {}, {}, set()
    samples = native = original = compilations = rebindings = 0
    for arm, names in INSTANCES.items():
        expected = selection[arm]
        boots = expected['graph'][0]
        if (set(arms[arm]) != set(names) or not 0 <= boots <= (3 if arm == O_LN1 else 0)
                or expected['graph'][4] != COUNTS[arm][3]):
            raise ValueError(f'{arm}: invalid instance list, Boot count or rotation keys')
        summaries[arm] = {}
        for i, name in enumerate(names):
            entry = arms[arm][name]
            meta, runs = entry['compilation'], entry['runs']
            bundle = meta['bundle_id']
            if (not bundle or bundle in previous or bundle in bundles or set(runs) != set(TAGS)
                    or meta['hecate_opt_invocations'] != int(i == 0) or meta['boot_count'] != boots
                    or meta['encode_count'] != expected['encodes']
                    or (i and (meta['structure_signature'] != expected['template_signature']
                               or meta['boot_contract_match'] is not True))):
                raise ValueError(f'{arm}/{name}: invalid bundle, template or decode evidence')
            bundles.add(bundle)
            compilations += i == 0
            rebindings += i != 0
            values = list(runs.values())
            if any(r['native_boot_instructions'] != boots or r['host_boot_instructions'] != 0
                   or r['secret_key_assisted_refresh'] is not False or r['boot_trace_passed'] is not True
                   or r['rotation_keys'] != expected['graph'][4] for r in values):
                raise ValueError(f'{arm}/{name}: native Boot or key check failed')
            times = [r['online_execution_ms'] for r in values]
            if (any(not math.isfinite(t) or t <= 0 for t in times)
                    or any(not math.isfinite(r[k]) or r[k] < 0 for r in values for k in (*prior.L2, 'rel_max_imag'))
                    or any(r['allocated_peak_bytes'] <= 0 for r in values)):
                raise ValueError(f'{arm}/{name}: invalid measurements')
            relative = {key: max(r[key] for r in values) for key in prior.L2}
            imag = max(r['rel_max_imag'] for r in values)
            peak = max(r['allocated_peak_bytes'] for r in values)
            max_l2, max_imag, max_gib = LIMITS[arm]
            gates[prior._label(arm, name)] = dict(
                l2=max(relative[key] for key in prior.L2 if key.startswith('approx_')) <= max_l2,
                imaginary=imag <= max_imag, memory=peak <= max_gib * 2**30)
            count = sum(r['original_tolerance_passed'] for r in values)
            samples += len(runs)
            native += sum(r['native_boot_instructions'] for r in values)
            original += count
            summaries[arm][name] = dict(online_median_ms=float(np.median(times)),
                                        online_p95_ms=float(np.percentile(times, 95)),
                                        allocated_peak_bytes=peak, l2_max=relative, rel_max_imag=imag,
                                        original_tolerance_passed_count=count, native_boots_per_sample=boots,
                                        compile_s=meta.get('total_compile_and_audit_s'),
                                        rebind_s=meta.get('rebind_and_audit_wall_s'))
    if (len(bundles), samples, compilations, rebindings, native) != (5, 20, 3, 2, 4*selection[O_LN1]['graph'][0]):
        raise ValueError('Incomplete R29a execution')
    comparison = {}
    for arm, prev in ((LINEAR, old.LINEAR), (old.CORE, old.CORE), (O_LN1, old.O_LN1),
                      (old.FFN, old.FFN), (LN2, old.LN2)):
        t = costs[prev] if arm == prev else sum(r['online_median_ms'] for r in summaries[arm].values())
        comparison[arm] = dict(r28b_ms=costs[prev], r29a_ms=t, delta_ms=t-costs[prev],
                               source='R28b' if arm == prev else 'R29a')
    total = sum(row['r29a_ms'] for row in comparison.values())
    vram = summaries[O_LN1]['layer_0']['allocated_peak_bytes']
    old_vram = baseline['summaries'][old.O_LN1]['layer_0']['allocated_peak_bytes']
    quality = all(g['l2'] and g['imaginary'] for g in gates.values())
    memory = all(g['memory'] for g in gates.values())
    status = 'R29A_A800_FAILED'
    if total <= 10500 and quality:
        status = 'R29A_A800_COMPLETE' if memory else 'R29A_A800_COMPLETE_PARTIAL'
    return dict(status=status, samples=samples, native_boots=native, native_boots_per_layer=31+native//4,
                publish_compilations=compilations, zero_compile_rebindings=rebindings, gates=gates,
                original_tolerance_passed_count=original, formal_security='NOT_MET', summaries=summaries,
                closed_loop=dict(arms=comparison, r28b_online_ms=sum(costs.values()), r29a_online_ms=total,
                                 delta_ms=total-sum(costs.values()), estimated_instances=0,
                                 o_ln1_r28b_bytes=old_vram, o_ln1_r29a_bytes=vram, o_ln1_delta_bytes=vram-old_vram))


def _rebind(stage, arm, name, package, target, expected, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _binding_report
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics
    from arranger.export.template_reuse import rebind_compiled_template

    report = rebind_compiled_template(template[0], expected["template_signature"], package,
                                      prior._weights_path(stage, arm, name), target / "rebound",
                                      bundle_id=f"r29a-{arm}-{name}", audit=True,
                                      s2c_lazy_mulcc=expected["lazy_mulcc_mode"], **prior.TEMPLATE)
    path, plan, audit, native = prior._plan_evidence(target / "rebound", arm, expected)
    if (report["bundle_dir"] / "data.bin").stat().st_size > 8 * 2**30:
        raise ValueError(f"{arm}/{name}: rebound plaintext bundle exceeds 8 GiB")
    meta = dict(_binding_report(report), hecate_opt_invocations=0, bundle_id=plan["plaintext_bundle"]["id"],
                **_binding_metrics(plan, audit, template[2], template[3]))
    if meta["bundle_id"] == template[-1]["bundle_id"] or not meta["boot_contract_match"]:
        raise ValueError(f"{arm}/{name}: rebound Boot or bundle audit failed")
    return path, report["bundle_dir"], plan, audit, native, meta


def _check_device(env, baseline):
    if any(env[k] != baseline[k] for k in ('partition', 'node', 'gpu_uuid')):
        raise ValueError('Expected the same Southwest gpu9 A800 as the measured R28b baseline')


def _a800(args):
    from arranger.experiments.r26b_bert_base_t128_eval import _settle

    root, stage = args.root, args.root / 'stage'
    selection = _selection(stage)
    baseline = read(stage / 'r28b-baseline.json')
    _baseline(baseline)
    env = resolve_slurm_environment()
    _check_device(env, baseline)
    summary = root / 'a800-summary.json'
    if summary.exists() or (root / 'a800-evidence').exists():
        raise ValueError('Expected a fresh R29a evidence directory')
    arms = {}
    result = dict(status='R29A_A800_BLOCKED', **env, profile=prior.BOOT_PROFILE, arms=arms,
                  confirm_sample_reads=0, report_sample_reads=0, formal_security='NOT_MET',
                  binary_rebuilds=0, slurm_jobs_created=1, slurm_jobs_cancelled=0)
    try:
        old._smoke(root, args)
        write(summary, result)
        with _interfaces():
            for arm in ARMS:
                expected = selection[arm]
                instances = arms[arm] = {}
                for index, name in enumerate(INSTANCES[arm]):
                    print(f'{arm}/{name} starting', flush=True)
                    target = root / 'a800-evidence' / arm / name
                    target.mkdir(parents=True)
                    package = prior._arm_path(stage, arm, expected) / 'packages' / name
                    _settle(env['device'])
                    if index == 0:
                        template = compiled = prior._compile(args, stage, arm, package, target, expected)
                    else:
                        compiled = _rebind(stage, arm, name, package, target, expected, template)
                    instances[name] = prior._run_device(args, stage, arm, name, package, target,
                                                        compiled, expected, env['gpu_uuid'])
                    write(summary, result)
                    print(f'{arm}/{name} complete', flush=True)
        result.update(stage_verdict(arms, selection, baseline))
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write(summary, result)
    print(result['status'], flush=True)
    return 0 if result['status'].startswith('R29A_A800_COMPLETE') else 1


def verify_a800(output):
    with _interfaces():
        return _verify(output)


def _verify(output):
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace
    from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import _compare_metrics
    from arranger.experiments.r26b_bert_base_t128_eval import _binding_metrics, _compare_verdict, _payloads

    stage = output / "stage"
    selection = _selection(stage)
    recorded = read(output / "a800-summary.json")
    baseline = read(stage / "r28b-baseline.json")
    if baseline != read(output.parent / "r28b/a800-summary.json"):
        raise ValueError("R28b summary differs from local evidence")
    _check_device(recorded, baseline)
    if (recorded["profile"] != prior.BOOT_PROFILE or recorded["slurm_jobs_created"] != 1
            or recorded["binary_rebuilds"] or recorded["slurm_jobs_cancelled"]
            or recorded["confirm_sample_reads"] or recorded["report_sample_reads"]
            or not read(output / "toolchain-smoke/result.json")["loaded_libraries"]):
        raise ValueError("Allocation, profile, or toolchain check failed")
    rows, lines = {}, []
    for arm in ARMS:
        expected = selection[arm]
        rows[arm] = {}
        for index, name in enumerate(INSTANCES[arm]):
            directory = output / "a800-evidence" / arm / name
            compiled = directory / ("compiled" if index == 0 else "rebound")
            _, plan, audit, native = prior._plan_evidence(compiled, arm, expected)
            meta = read(directory / "compilation.json")
            if meta != recorded["arms"][arm][name]["compilation"]:
                raise ValueError("Compilation metadata mismatch")
            earth = read(compiled / "agent_boot_trace.json")
            if earth != read(prior._arm_path(stage, arm, expected) / "trace/agent_boot_trace.json"):
                raise ValueError("Boot trace differs from the emitted template")
            manifest, = compiled.glob("*.bundle/manifest.json")
            if (meta["bundle_id"] != read(manifest)["bundle_id"]
                    or meta["bundle_id"] != plan["plaintext_bundle"]["id"]
                    or meta["boot_count"] != audit["boot_count"] or meta["encode_count"] != len(_payloads(plan))):
                raise ValueError(f"{arm}/{name}: bundle or Boot metadata differs")
            if index == 0:
                base_plan, base_audit, base_earth = plan, audit, earth
            else:
                binding = _binding_metrics(plan, audit, base_plan, base_audit)
                if earth != base_earth or any(meta[key] != value for key, value in binding.items()):
                    raise ValueError(f"{arm}/{name}: independent binding audit differs")
            package = prior._arm_path(stage, arm, expected) / "packages" / name
            moduli = read(package / "config/moduli.json")
            runs = {}
            for i, tag in enumerate(prior.REP4_TAGS):
                path = directory / tag
                fixture = read(path / "fixture.json")
                if fixture != prior._bound_fixture(stage, arm, name, tag, plan, expected):
                    raise ValueError(f"{arm}/{name}/{tag}: bound fixture differs")
                score = prior._score_device(stage, arm, name, i, path, fixture, native, moduli, expected,
                                            _independent_trace)
                if not _compare_metrics(score, recorded["arms"][arm][name]["runs"][tag]):
                    raise ValueError(f"{arm}/{name}/{tag}: independent decoded metrics differ")
                runs[tag] = score
            rows[arm][name] = dict(compilation=meta, runs=runs)
            lines.append(f"{arm}/{name}: 4 decoded samples and {4 * len(native)} native Boots verified")
    verdict = stage_verdict(rows, selection, baseline)
    if not _compare_verdict(verdict, {key: recorded[key] for key in verdict}):
        raise ValueError('Independent R29a verdict differs')
    lines.extend(('2 zero-compile rebindings verified', f"9 instance sum: {verdict['closed_loop']['r29a_online_ms']} ms",
                  f"CKKS {verdict['original_tolerance_passed_count']}/20, formal_security=NOT_MET", verdict['status']))
    (output / 'a800-verification.log').write_text('\n'.join(lines) + '\n')
    return verdict


def _launch(args):
    config = SlurmA800Config(time_limit='01:30:00', job_name='arranger-r29a', node='gpu9')
    argv = [sys.executable, '-B', '-m', __spec__.name, 'a800', '--root', str(args.root),
            '--hecate-opt', str(args.hecate_opt), '--runner', str(args.runner)]
    return subprocess.run(build_srun_command(config, argv), check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for action in ('prepare', '_worker'):
        item = commands.add_parser(action)
        item.add_argument('--model', type=Path, required=True)
        item.add_argument('--output', type=Path, required=True)
        item.add_argument('--baseline', type=Path, default=old.DEFAULT_OUTPUT)
        if action == '_worker':
            item.add_argument('--component', choices=COMPONENTS, required=True)
    for action in ('a800', 'launch_a800'):
        item = commands.add_parser(action)
        item.add_argument('--root', type=Path, required=True)
        item.add_argument('--hecate-opt', type=Path, required=True)
        item.add_argument('--runner', type=Path, required=True)
        item.set_defaults(resume=False)
    commands.add_parser('verify_a800').add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'verify_a800':
        print(verify_a800(args.output)['status'], flush=True)
        return 0
    return {'prepare': _prepare, '_worker': _worker, 'a800': _a800, 'launch_a800': _launch}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())

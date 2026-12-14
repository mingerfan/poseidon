"""R29c BERT-base 12-layer device chain with a packed, encrypted classifier."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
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

import numpy as np

from . import r29b_bert_l0_chained_e2e_eval as prev
from arranger.runners.slurm_a800 import (SlurmA800Config, build_srun_command,
                                        resolve_slurm_environment, validate_toolchain_binaries)

prior, read, write = prev.prior, prev.read, prev.write
LINEAR, CORE, PROJ, FFN, LN2 = prev.ARMS
HEAD = 'cls_head'
MODES = dict(prev.MODES, cls_head='off')
INPUTS = dict(prev.INPUTS, cls_head=3)
SLOTS = prior.SLOTS
TAGS = (*prev.TAGS, *(f'h{i:02d}' for i in range(4, 16)))
CLS_SLOTS = [0, 128]
LIMIT = 4 * 2**30
SECURITY = 'NOT_MET'
CLUSTERS = {'dzagexclu12': 'dzeshell', 'dzagnormal': 'dzeshell', 'qdagnormal': 'qdeshell'}
INSTALLATIONS = {'dzeshell': 'poseidon-sw', 'qdeshell': 'poseidon-a800-5473110'}
WORK_LIMIT = 3 * 2**30
TEMPLATE_LIMIT = 2 * 2**30
SCRATCH_LIMIT = 95 * 2**30
OPTIONS = dict(scale_mode='s2c_q50p25', boot_atten_mode='xavg_int', boot_range_cap=.30,
               atten_noise_weight=.05, latency_model='profile')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pool(snapshot, partition):
    """Read one-line scontrol records, excluding nodes that cannot accept an 8-CPU task."""
    nodes = {}
    for line in snapshot.splitlines():
        fields = dict(item.split('=', 1) for item in line.split() if '=' in item)
        if partition not in fields.get('Partitions', '').split(','):
            continue
        gres = fields.get('Gres', '').upper()
        if 'A800' not in gres or '80GB' not in gres:
            continue
        def tres(key):
            return dict(x.split('=', 1) for x in fields.get(key, '').split(',') if '=' in x)
        cfg, alloc = tres('CfgTRES'), tres('AllocTRES')
        free = int(cfg['gres/gpu']) - int(alloc.get('gres/gpu', 0))
        cpus = int(cfg['cpu']) - int(alloc.get('cpu', 0))
        usable = fields['State'] in ('MIXED', 'IDLE', 'ALLOCATED') and cpus >= 8
        nodes[fields['NodeName']] = max(0, free) if usable else 0
    return nodes


def choose_queue(southwest, east=None):
    """Only query the other cluster if neither southwest partition has a free A800."""
    _require(southwest.strip(), 'Missing dzeshell scontrol snapshot')
    for priority, (partition, cluster) in enumerate(CLUSTERS.items(), 1):
        if cluster == 'qdeshell' and east is None:
            return None
        snapshot = southwest if cluster == 'dzeshell' else east
        _require(snapshot.strip(), 'Missing qdeshell scontrol snapshot')
        nodes = _pool(snapshot, partition)
        if any(nodes.values()):
            node = min(nodes, key=lambda n: (-nodes[n], n))
            return dict(cluster=cluster, partition=partition, node=node, priority=priority,
                        free_gpus=nodes[node])
    nodes = _pool(southwest, 'dzagexclu12')
    _require(nodes, 'Missing A800 nodes for the fallback partition')
    return dict(cluster='dzeshell', partition='dzagexclu12', node=min(nodes), priority=4, free_gpus=0)


def _allocation(root):
    sw = (root/'scontrol-dzeshell.log').read_text()
    choice = choose_queue(sw)
    return choice or choose_queue(sw, (root/'scontrol-qdeshell.log').read_text())


def _validate_device(row, choice):
    _require(all(row[k] == choice[k] for k in choice) and
             CLUSTERS.get(row['partition']) == row['cluster'] and
             'A800' in row['gpu_name'] and '80GB' in row['gpu_name'].replace(' ', '') and
             row['gpu_uuid'].startswith('GPU-') and ',' not in row['device'],
             'A800 allocation differs from the selected queue or device')


def select_heldout16(mask, labels):
    from .r26a_bert_base_t128_eval import _rep4

    labels = np.asarray(labels)
    _require(mask.shape == (256, 128) and labels.shape == (256,) and np.isin(labels, [0, 1]).all(),
             'Expected 256 binary training holdouts')
    lengths = mask.sum(axis=1)
    indices = [row['position'] for row in _rep4(mask)]
    for label in (0, 1):
        need = 8 - sum(labels[i] == label for i in indices)
        pool = sorted((i for i in range(256) if labels[i] == label and i not in indices),
                      key=lambda i: (lengths[i], i))
        _require(len(pool) >= need, 'Insufficient authorized examples')
        indices.extend(pool[round(j * (len(pool)-1) / (need-1))] for j in range(need))
    _require(len(set(indices)) == 16 and int(labels[indices].sum()) == 8, 'Invalid balanced selection')
    return [dict(tag=tag, position=i, tokens=int(lengths[i]), label=int(labels[i]))
            for tag, i in zip(TAGS, indices, strict=True)]


def cls_source(domain, width=768):
    return f'''{prev.prev.HEADER}
def r29c_cls_head(x: Cipher[1,128,{width}]):
    h = pack(x, layout="multi_feature", gap=256)
    p = linear(h, w=W["pooler.w"], b=W["pooler.b"])
    t = act(p, fn="tanh", method="cheb", domain={tuple(domain)}, deg=127)
    y = linear(t, w=W["cls.w"], b=W["cls.b"])
    return y
'''


def pad_classifier(pool_w, pool_b, cls_w, cls_b):
    width = len(pool_b)
    _require(pool_w.shape == (width, width) and cls_w.shape == (2, width) and cls_b.shape == (2,),
             'Unexpected classifier shapes')
    w, b = np.zeros((256, width)), np.zeros(256)
    w[:2], b[:2] = cls_w, cls_b
    return {'pooler.w': pool_w.astype(np.float64), 'pooler.b': pool_b.astype(np.float64),
            'cls.w': w, 'cls.b': b}


def _head_weights(model):
    from safetensors import safe_open
    with safe_open(str(model/'hf/model.safetensors'), framework='numpy') as archive:
        return pad_classifier(*(archive.get_tensor(f'{layer}.{kind}') for layer in
                                ('bert.pooler.dense', 'classifier') for kind in ('weight', 'bias')))


def check_refresh(plan, *, head_width=None):
    replay = plan['replay']
    sites = {str(row[-1]) for key in ('substitutions', 'outputs') for row in plan[key]}
    levels, scales = replay['boot_input_levels'], replay['boot_input_scales']
    _require(len(sites) == plan['boots'] == replay['boots'] == replay['inner_boots']
             and plan['calls'] == replay['calls'] and sites == set(levels) == set(scales)
             and replay['min_level'] >= 5 and all(5 <= v <= 30 for v in levels.values())
             and all(v == 40 for v in scales.values()), 'Illegal S2C refresh replay')
    if head_width is not None:
        _require(plan['boots'] == 3 if head_width == 768 else 1 <= plan['boots'] <= 3,
                 f"Unexpected classifier refresh count {plan['boots']} for width {head_width}")
    return plan['boots']


def _label(arm, name):
    return f'{arm}/{name}'


def _bid(label):
    return 'r29c-' + label.replace('/', '-')


def _three(name):
    return [f'{name}_{j}' for j in range(3)]


def chain_stages(shifts, paths=None, *, layer0_only=False):
    """Describe exact buffer lifetimes for the short and full invocations."""
    stages = []
    def plan(arm, name, inputs, output, release):
        label = _label(arm, name)
        p, b = paths[label] if paths is not None else ('', '')
        stages.append(dict(kind='plan', name=label, plan=str(p), bundle=str(b), inputs=inputs,
                           outputs=['logits_0'] if arm == HEAD else _three(output), release=release,
                           bundle_id=_bid(label), unlink_bundle_after=not layer0_only))

    def refresh(name, src, dst, counts):
        stages.append(dict(kind='refresh', name=f'refresh_{name}_l{i}', inputs=src, outputs=dst,
                           doublings=counts, release=src))

    x = _three('x')
    for i in range(1 if layer0_only else 12):
        k = shifts[i]
        layer = f'layer_{i}'
        prefix = f'l{i}_'
        for field in 'qkv':
            plan(LINEAR, prefix+field, x, prefix+field, [])
        before = sum((_three(prefix+c) for c in 'qkv'), [])
        after = sum((_three(prefix+c+'_ref') for c in 'qkv'), [])
        refresh('qkv', before, after, [k['q']]*3 + [k['k']]*3 + [k['v']-k['ctx']]*3)
        args = after + ['mask_0']
        plan(CORE, layer, args, prefix+'ctx', args if layer0_only or i == 11 else after)
        ctx = _three(prefix+'ctx_ref')
        refresh('ctx', _three(prefix+'ctx'), ctx, k['ctx'])
        plan(PROJ, layer, ctx+x, prefix+'h1', ctx+x)
        h1 = _three(prefix+'h1_ref')
        refresh('h1', _three(prefix+'h1'), h1, k['h1'])
        for s in range(3):
            plan(FFN, prefix+f's{s}', h1, prefix+f'd{s}', [])
        terms = [[prefix+f'd{s}_{j}' for s in range(3)] for j in range(3)]
        summed, restored = _three(prefix+'dsum'), _three(prefix+'ffn')
        stages.append(dict(kind='sum', name=f'ffn_sum_l{i}', terms=terms, outputs=summed, release=sum(terms, [])))
        refresh('dsum', summed, restored, k['ffn'])
        plan(LN2, layer, h1+restored, prefix+'y', h1+restored)
        if not layer0_only:
            x = _three(prefix+'y_ref')
            refresh('out', _three(prefix+'y'), x, k['out'])
    if not layer0_only:
        plan(HEAD, HEAD, x, 'logits', x)
    _check_liveness(stages, layer0_only)
    return stages


def _check_liveness(stages, short=False):
    counts = Counter(s['kind'] for s in stages)
    expected = dict(plan=9, sum=1, refresh=4) if short else dict(plan=109, sum=12, refresh=60)
    _require(counts == expected and len({s['name'] for s in stages}) == len(stages), 'Stage count or collision')
    live = set(_three('x') + ['mask_0'])
    defined, ids = live.copy(), set()
    boundaries = 0
    for stage in stages:
        args = stage.get('inputs', sum(stage.get('terms', []), []))
        release = stage['release']
        _require(set(args) <= live and set(release) <= set(args) and len(set(release)) == len(release),
                 f"{stage['name']}: invalid input or release")
        _require(not defined.intersection(stage['outputs']), 'Redefined buffer')
        if stage['kind'] == 'refresh':
            boundaries += len(args)
            d = stage['doublings']
            counts = d if isinstance(d, list) else [d]*len(args)
            _require(len(counts) == len(args) and all(type(k) is int and k >= 0 for k in counts),
                     'Invalid refresh counts')
        if stage['kind'] == 'plan':
            _require(stage['bundle_id'] == _bid(stage['name']) and stage['bundle_id'] not in ids
                     and stage['unlink_bundle_after'] is (not short), 'Invalid plan bundle')
            ids.add(stage['bundle_id'])
        live.difference_update(release)
        live.update(stage['outputs'])
        defined.update(stage['outputs'])
    _require(live == (set(_three('l0_y')) if short else {'logits_0'}) and boundaries == (18 if short else 252),
             'Incorrect final buffers or boundary Boot count')


def stage_verdict(m):
    """Distinguish integrity errors, numerical failures and single performance misses."""
    _require(m['formal_security'] == SECURITY and m['intermediate_decryptions'] == 0
             and m['host_boot_instructions'] == 0 and m['secret_key_assisted_refresh'] is False
             and m['decoded'] == 16 and m['boot_trace_passed'] and m['rotation_keys_complete']
             and m['native_boots'] == m['expected_boots'] >= 16*252
             and m['gpu_encode_calls'] == m['encode_count'] > 0
             and m['bundle_ids'] == 109 and 13 <= m['compilations'] <= 24
             and m['rebindings'] == 109 - m['compilations'], 'Full chain integrity failure')
    _require(all(math.isfinite(m[key]) and m[key] >= 0 for key in
                 ('approx_l2_median', 'exact_l2_median', 'shared_init_ms', 'peak_gib', 'online_median_ms')),
             'Nonfinite measurement')
    quality = (min(m['exact_agreement'], m['approx_agreement']) >= 15
               and m['approx_l2_median'] <= .05 and m['exact_l2_median'] <= .15)
    misses = sum((m['shared_init_ms'] > 1800000, m['peak_gib'] > 72, m['online_median_ms'] > 180000))
    if not quality or misses > 1:
        return 'R29C_A800_FAILED'
    return 'R29C_A800_COMPLETE_PARTIAL' if misses else 'R29C_A800_COMPLETE'



def _normalize(source):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program

    source = print_program(parse(source))
    return source, parse(source)


def _program_parts(bert, frozen, k):
    """Reindex the original approximation rows without fitting any encoder function."""
    att, ff = (frozen[b] for b in bert.BLOCKS)
    def norm(src, original):
        line, = (s for s in original.splitlines() if s.startswith('    y = layernorm('))
        return '\n'.join(line if s.startswith('    y = layernorm(') else s for s in src.splitlines())+'\n'

    ff_rows = ff['source'].splitlines()
    projection, = (i for i, line in enumerate(ff_rows) if line.startswith('    o = linear('))
    ff_rows[projection] = ff_rows[projection].replace(', b=W["ffn.b2"]', '')
    sources = {
        LINEAR: prev.prev._source(LINEAR),
        CORE: bert._module_source(bert.ARM_CORE_ATTN, {bert.ARM_ATTN: att['source']}),
        PROJ: norm(prev.prev._source(PROJ, (1., 2.)), att['source']),
        FFN: '\n'.join(ff_rows[:projection+1]+['    return o', '']),
        LN2: norm(prev._ln2_source((1., 2.)), ff['source'])}
    parts = {}
    for arm, src in sources.items():
        src = src.replace(src.splitlines()[1].split('(')[0], 'def r29c_'+arm, 1)
        source, program = _normalize(src)
        table = {}
        for op in program.ops:
            if op.kind not in ('softmax', 'layernorm', 'act'):
                continue
            original = att if arm in (CORE, PROJ) else ff
            old, = (v for v in _normalize(original['source'])[1].ops if v.kind == op.kind)
            for key, row in original['approximations'].items():
                point, sep, role = key.partition('::')
                if point == old.outputs[0]:
                    table[op.outputs[0]+sep+role] = dict(row, op_id=op.id, lineno=op.lineno)
        parts[arm] = (source, prev.fold_ffn_gelu(table, k['ffn']) if arm == FFN else table)
    return parts


def _save_member(stage, members, arm, name, layer, program, w, peak):
    name_id = _label(arm, name)
    _require(name_id not in members and math.isfinite(peak), 'Invalid calibration member')
    path = prior._weights_path(stage, arm, name)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(path, **{key: np.asarray(v, dtype=np.float64) for key, v in w.items()})
    source, table = program
    write(stage/'frozen'/f'{_bid(name_id)}.json', dict(source=source, table=table))
    members[name_id] = dict(layer=layer, peak=peak, bundle_id=_bid(name_id))


def _layer_members(stage, members, i, frozen, w, peaks, shifts, bert):
    parts = _program_parts(bert, frozen, shifts)
    att, ff = (w[a] for a in bert.BLOCKS)
    def save(arm, name, values, field):
        weights = prev.fold(arm, name, values, shifts)
        _save_member(stage, members, arm, name, i, parts[arm], weights, peaks[field])

    name = f'layer_{i}'
    for key in 'qkv':
        save(LINEAR, f'l{i}_{key}', {a: att[f'attn.{key}.{a}'] for a in ('w', 'b')}, key)
    save(CORE, name, {}, 'ctx')
    save(PROJ, name, bert._module_weights(bert.ARM_O_LN1, w, None), 'h1')
    for s in range(3):
        sl = slice(s * 1024, (s+1) * 1024)
        save(FFN, f'l{i}_s{s}', {'ffn.w1': ff['ffn.w1'][sl], 'ffn.b1': ff['ffn.b1'][sl],
                                 'ffn.w2': ff['ffn.w2'][:, sl]}, f's{s}')
    save(LN2, name, {'ffn.b2': ff['ffn.b2'], **{
        key: np.ldexp(ff[key].astype(np.float64), -shifts['out']) for key in ('ln2.w', 'ln2.b')}}, 'out')


def _tensor_path(args, split, i, field):
    if field == 'x' and i:
        i, field = i-1, 'out'
    return args.scratch/f'{split}-l{i}-{field}.npy'


def _layer_forward(args, split, i, frozen, weights, mask, violations):
    from arranger.transformer_tensor import run
    from . import r26a_bert_base_t128_eval as bert
    from .r20e_bert_packed_attn_and_softmax_eval import _table_evaluator

    x = prev._load(_tensor_path(args, split, i, 'x'))
    fields = ('q', 'k', 'v', 'ctx', 'h1', 'ffn', 'out')
    saved = {key: np.lib.format.open_memmap(_tensor_path(args, split, i, key), 'w+', dtype='f8',
                                            shape=(256, 128, 768)) for key in fields}
    peaks = dict.fromkeys((*fields, 's0', 's1', 's2'), 0.)
    def observe(key, data):
        peak = float(np.max(np.abs(data)))
        _require(math.isfinite(peak), f'Nonfinite {split} L{i} {key}')
        peaks[key] = max(peaks[key], peak)
        if key in saved:
            saved[key][sl] = data

    def step(op, value):
        name = op.outputs[0]
        if arm == bert.ARM_ATTN:
            field = {'v2': 'q', 'v3': 'k', 'v4': 'v', 'v7': 'ctx'}.get(name)
            if field:
                observe(field, value)
        elif name == 'v1':
            for s, data in enumerate(np.split(value, 3, axis=-1)):
                observe(f's{s}', data)
        elif name == 'v3':
            observe('ffn', value-weights[arm]['ffn.b2'])

    def apply(op, role, value, attrs, m):
        selected = value if m is None else value[m]
        lo, hi = attrs['domain']
        violations[f'l{i}_{role}'] += int(np.count_nonzero((selected < lo) | (selected > hi)))
        return evaluator(op, role, value, attrs, m)

    programs = {a: (_normalize(frozen[a]['source'])[1], _table_evaluator(frozen[a]['approximations']))
                for a in bert.BLOCKS}
    for j in range(0, 256, 2):
        sl = slice(j, j+2)
        state = x[sl]
        for arm, key in zip(bert.BLOCKS, ('h1', 'out'), strict=True):
            program, evaluator = programs[arm]
            inp = dict(x=state, mask=mask[sl]) if key == 'h1' else dict(x=state)
            state = run(program, weights[arm], inp, act_mode='program', point_evaluator=apply, step_observer=step)
            observe(key, state)
    return peaks


def _plain(args, split):
    from . import r26a_bert_base_t128_eval as bert

    root, stage = args.output, args.output/'pending'
    cal = split == 'calibration'
    manifest = read(args.model/'split_manifest.json')
    _require([manifest[k] for k in ('calibration_split', 'heldout_split', 'confirm_sample_reads',
                                   'report_sample_reads')] == ['train[0:256]', 'train[256:512]', 0, 0],
             'Unexpected SST-2 partition')
    frozen_path = args.r29a/'chain12-frozen.json'
    weights = bert._all_weights(args.model)
    if not frozen_path.exists():
        frozen_path = root/'chain12-frozen.json'
        if cal:
            prev.prev._profile12(args)
            sources = bert._fit_pair(args, adaptive=True, bound=weights)
            write(frozen_path, [{a: dict(source=row[a], approximations=bert._freeze(row[a])[2])
                                 for a in bert.BLOCKS} for row in sources])
    frozen = read(frozen_path)
    inventory = prev.prev._inventory(frozen, bert)['arms']
    data = bert._data(args.model, split)
    np.save(_tensor_path(args, split, 0, 'x'), data['x'].astype(np.float64))
    np.save(args.scratch/f'{split}-mask.npy', data['mask'])
    masks = data['mask']
    del data
    violations = Counter()
    members, shifts, maxima = {}, [], []
    for i, row in enumerate(frozen):
        peaks = _layer_forward(args, split, i, row, weights[i], masks, violations)
        maxima.append(peaks)
        if cal:
            k = dict(prev.boundary_shifts(peaks), out=prev.k_for(peaks['out']))
            shifts.append(k)
            _layer_members(stage, members, i, row, weights[i], peaks, k, bert)
        print(split, i, 'domain violations', sum(violations.values()), flush=True)
        write(root/f'{split}-maxima.json', maxima)
    del weights
    head = _head_weights(args.model)
    x = prev._load(_tensor_path(args, split, 11, 'out'))
    if cal:
        lo, hi = math.inf, -math.inf
        for j in range(0, 256, 4):
            p = x[j:j+4] @ head['pooler.w'].T + head['pooler.b']
            lo, hi = min(lo, float(p.min())), max(hi, float(p.max()))
        pad = .25*max(hi-lo, 1.)
        domain = (lo-pad, hi+pad)
        source, _, table = bert._freeze(cls_source(domain))
        _save_member(stage, members, HEAD, HEAD, 12, (source, table), head, max(abs(lo), abs(hi)))
        groups = [[_label(LN2 if a == prev.prev.LN2 else a, name) for name in group['instances']]
                  for a, arm in inventory.items() for group in arm['groups']]
        groups.append([_label(HEAD, HEAD)])
        labels = [s['name'] for s in chain_stages(shifts) if s['kind'] == 'plan']
        _require(len(groups) == 13 and len(members) == 109 and sorted(sum(groups, [])) ==
                 sorted(members) == sorted(labels), 'Not the R29a structural inventory')
        write(root/'index.json', dict(members=members, groups=groups, shifts=shifts, domain=domain))
        return dict(layers=len(frozen), frozen=str(frozen_path), samples=256, pool_range=[lo, hi],
                    domain=domain, groups=len(groups), instances=len(labels), shifts=shifts, violations=dict(violations))

    saved = read(stage/'frozen'/f'{_bid(_label(HEAD, HEAD))}.json')
    program = _normalize(saved['source'])[1]
    results = np.lib.format.open_memmap(args.scratch/'predictions.npy', 'w+', dtype='f8', shape=(256, 128, 256))
    for j in range(0, 256, 4):
        results[j:j+4] = bert._frozen_forward(program, head, dict(x=x[j:j+4]), saved['table'], violations)
    _require(np.isfinite(results).all(), 'Nonfinite classifier')
    np.save(root/'approx_logits.npy', results[:, 0, :2])
    return dict(samples=256, violations=dict(violations), total_violations=sum(violations.values()))



def _component(args, name):
    from .r15a_gpu_replan_eval import run_component

    command = [sys.executable, '-B', '-m', __spec__.name, '_worker', '--model', str(args.model),
               '--output', str(args.output), '--r29a', str(args.r29a), '--scratch', str(args.scratch)]
    print(name, 'starting', flush=True)
    record = run_component(args.output, command, name)
    print(name, record['status'], f"{record['guard_peak_rss_bytes']/2**30:.3f} GiB", flush=True)
    return record


def _worker(args):
    started = perf_counter()
    part = args.component
    record = dict(component=part)
    try:
        if part in ('calibration', 'heldout'):
            metrics = _plain(args, part)
        elif part == 'oracle':
            metrics = _oracle(args)
        elif part.startswith('pack_'):
            metrics = _pack_template(args)
        elif part.startswith('replay_'):
            metrics = _chain_replay(args)
        else:
            raise ValueError(part)
        record.update(metrics=metrics, status='complete')
    except Exception as exc:
        record.update(status='blocked', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        record.update(wall_s=perf_counter()-started, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{part}.json', record)


def _cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', '_worker', 'launch_a800', 'a800', 'verify_a800'])
    for name in ('model', 'r29a', 'scratch', 'output', 'stage-dir', 'runner', 'hecate-opt'):
        parser.add_argument('--'+name, type=lambda p: Path(p).resolve(), required=name == 'output')
    parser.add_argument('--component')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.stage in ('prepare', '_worker'):
        _require(sys.platform == 'darwin' and all(os.environ.get(v) == '1' for v in prior.THREADS),
                 'Mac single-thread preparation required')
        _require(args.model is not None, 'Missing local model')
        args.r29a = args.r29a or next(p/'r29a' for p in args.output.parents if (p/'r29a').is_dir())
        if args.stage == '_worker':
            return _worker(args)
        return _prepare(args)
    if args.stage == 'launch_a800':
        return _launch(args)
    if args.stage == 'a800':
        return _a800(args)
    return verify_a800(args.output)


def _layout(width=768, *, feature=True):
    from arranger.kernels.layout import MultiTokenLayout
    return MultiTokenLayout(SLOTS, 128, width, 256, feature_major=feature)


def _oracle(args):
    import torch
    from transformers import AutoModelForSequenceClassification
    from . import r26a_bert_base_t128_eval as bert
    from arranger.kernels.layout import pack_sequence

    root = args.output
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model/'hf', local_files_only=True, attn_implementation='eager').eval()
    data = bert._data(args.model, 'heldout')
    labels = data['labels']
    samples = select_heldout16(data['mask'], labels)
    write(root/'heldout16_manifest.json', samples)
    rep4 = [r['position'] for r in samples[:4]]
    exact = np.empty((256, 2), dtype='f4')
    layer0 = {}
    # Some Transformers versions collect hidden states only at the outer model boundary.
    first = {}
    def capture_l0(_module, _args, output):
        first['output'] = output[0] if isinstance(output, (tuple, list)) else output
    hook = model.bert.encoder.layer[0].register_forward_hook(capture_l0)
    with torch.inference_mode():
        for j in range(0, 256, 2):
            sl = slice(j, j+2)
            mask = torch.as_tensor(data['mask'][sl], dtype=torch.long)
            if 'input_ids' in data:
                result = model(input_ids=torch.as_tensor(data['input_ids'][sl], dtype=torch.long),
                               attention_mask=mask)
                logits = result.logits
            else:
                embedded = torch.as_tensor(data['x'][sl], dtype=torch.float32)
                valid = mask.bool()[:, None, None, :]
                ext = torch.zeros(valid.shape, dtype=embedded.dtype).masked_fill(~valid, torch.finfo(embedded.dtype).min)
                result = model.bert.encoder(embedded, attention_mask=ext)
                logits = model.classifier(model.bert.pooler(result.last_hidden_state))
            exact[sl] = logits.numpy()
            hidden = first.pop('output')
            _require(tuple(hidden.shape) == (2, 128, 768), 'PyTorch L0 shape')
            for h in range(j, j+2):
                if h in rep4:
                    layer0[h] = hidden[h-j].numpy().copy()
    hook.remove()
    del model
    np.save(root/'exact_logits.npy', exact)
    approx = prev._load(root/'approx_logits.npy')
    a, b = approx.argmax(axis=-1), exact.argmax(axis=-1)
    quality = dict(samples=len(a), top1_match=int((a == b).sum()), exact_accuracy=float((b == labels).mean()),
                   approx_accuracy=float((a == labels).mean()), total_violations=read(
                       root/'heldout.json')['metrics']['total_violations'], confirm_sample_reads=0, report_sample_reads=0)
    write(root/'quality.json', quality)
    _require(np.isfinite(exact).all() and quality['top1_match'] >= 255 and not quality['total_violations'],
             f'Heldout classification or nonlinear range: {quality}')
    k0 = read(root/'index.json')['shifts'][0]
    q = prev._load(_tensor_path(args, 'heldout', 0, 'q'))
    y = prev._load(_tensor_path(args, 'heldout', 0, 'out'))
    pred = prev._load(args.scratch/'predictions.npy')
    for row in samples:
        pos, tag = row['position'], row['tag']
        slots = pack_sequence(data['x'][pos].astype(np.float64), _layout())
        pad = np.zeros(SLOTS)
        pad[:128] = data['mask'][pos]
        fixture = bert._fixture([*slots, pad], pack_sequence(pred[pos], _layout(256)))
        for j, entry in enumerate(fixture['inputs']):
            entry['value_id'] = j
        fixture.update(sample=row, exact_logits=exact[pos].tolist(), approx_logits=approx[pos].tolist())
        if pos in rep4:
            fixture['refs'] = dict(
                q=np.stack(pack_sequence(np.ldexp(q[pos], -k0['q']), _layout(feature=False))).tolist(),
                l0=np.stack(pack_sequence(np.ldexp(y[pos], -k0['out']), _layout())).tolist(),
                exact0=layer0[pos].tolist())
        write(root/'pending'/'fixtures'/f'{tag}.json', fixture)
    return quality


def _member_spec(stage, label):
    return read(stage/'frozen'/f'{_bid(label)}.json')


def _template(stage, graph):
    return stage/'templates'/graph['id']


def _package(stage, graph):
    return _template(stage, graph)/graph['package']


def _instance_package(stage, graph, label, target):
    base = _package(stage, graph)
    if label == graph['representative']:
        return base
    spec = _member_spec(stage, label)
    return prior.build_rebind_package(base, spec['source'], spec['table'], target,
                                      feature_major=graph['arm'] == FFN)


def _cal_inputs(args, arm, i, shifts):
    def load(field):
        return prev._load(_tensor_path(args, 'calibration', i, field))
    if arm in (LINEAR, HEAD):
        return dict(x=load('x'))
    if arm == CORE:
        return dict(q=load('q'), k=load('k'), v=np.ldexp(load('v'), -shifts[i]['ctx']),
                    mask=prev._load(args.scratch/'calibration-mask.npy'))
    if arm == PROJ:
        return dict(ctx=load('ctx'), res=load('x'))
    if arm == FFN:
        return dict(x=load('h1'))
    if arm == LN2:
        return dict(res=load('h1'), ffn_sum=load('ffn'))
    raise ValueError(arm)


def _pack_template(args):
    from arranger.export.gpu import repack_program
    from arranger.export.template_reuse import capture_package_template
    from .r19a_s2c_gpu_eval import _trace_instructions

    stage = args.output/'pending'
    request = read(args.scratch/f'{args.component}.json')
    index = read(args.output/'index.json')
    label = request['representative']
    arm, name = label.split('/')
    i = index['members'][label]['layer']
    dest = stage/'templates'/request['id']
    spec = _member_spec(stage, label)
    weights = prior._weights_path(stage, arm, name)
    package = repack_program(spec['source'], prev.prev._weights(weights), spec['table'], dest/'repacked',
                             token_layout={CORE: 'multi_token', FFN: 'multi_feature'}.get(arm, 'token'),
                             calibration_inputs=_cal_inputs(args, arm, i, index['shifts']), **OPTIONS)
    plan = read(package/'config/refresh_plan.json')
    n = check_refresh(plan, head_width=768 if arm == HEAD else None)
    print(label, 'planned Boots', n, 'placement', plan['placement'], flush=True)
    trace = dest/'trace'
    gc.collect()
    with (args.output/f'{args.component}-emit.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
                        '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels',
                        '--rotation-policy', 'direct', '--s2c-lazy-mulcc', MODES[arm]],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    ops, constants, results, uses = _trace_instructions(trace/'trace_model.mlir.gz')
    del constants
    gc.collect()
    counts = Counter(op for _, op, _, _ in ops)
    inputs = {v for _, _, operands, _ in ops for v in operands if v.startswith('%arg')}
    _require(inputs == {f'%arg{j}' for j in range(INPUTS[arm])} and len(results) == (1 if arm == HEAD else 3),
             f'{label}: changed interface')
    boots = read(trace/'agent_boot_trace.json')
    rotation = read(trace/'trace_rotation_summary.json')
    capture = capture_package_template(package, weights, s2c_lazy_mulcc=MODES[arm], **prior.TEMPLATE)
    _require(len(boots) == n == counts['bootstrapc'] and capture['earth_boots'] == boots and
             capture['encode_count'] == counts['encode'], f'{label}: trace/plan disagreement')
    graph = dict(request, package=str(package.relative_to(dest)), arm=arm, inputs=len(inputs), outputs=len(results),
                 boots=n, counts=dict(counts), encodes=counts['encode'], offsets=rotation['offsets'],
                 template_signature=capture['structure_signature'], placement=plan['placement'],
                 boot_sites=[b['agent_node'] for b in boots], lazy_mulcc_mode=MODES[arm])
    write(args.scratch/(graph['id']+'-structure.json'), dict(operations=ops, results=results, uses=dict(uses)))
    return graph


def _load_tape(args, graph, label):
    from arranger.export.template_reuse import capture_package_template
    from .r19a_s2c_gpu_eval import _trace_instructions

    stage = args.output/'pending'
    trace = _template(stage, graph)/'trace'
    if label == graph['representative']:
        return _trace_instructions(trace/'trace_model.mlir.gz')
    arm, name = label.split('/')
    with TemporaryDirectory(dir=args.scratch) as temp:
        package = _instance_package(stage, graph, label, Path(temp)/'rebound')
        captured = capture_package_template(package, prior._weights_path(stage, arm, name),
                                            s2c_lazy_mulcc=MODES[arm], **prior.TEMPLATE)
    _require(captured['structure_signature'] == graph['template_signature']
             and captured['encode_count'] == graph['encodes']
             and captured['earth_boots'] == read(trace/'agent_boot_trace.json'),
             f'{label}: rebound structure/Boot contract differs from {graph["representative"]}')
    structure = read(args.scratch/(graph['id']+'-structure.json'))
    operations = [(key, op, operands, key if op == 'encode' else arg)
                  for key, op, operands, arg in structure['operations']]
    encodes = (key for key, op, _, _ in operations if op == 'encode')
    constants = dict(zip(encodes, captured['encode_payloads'], strict=True))
    return operations, constants, structure['results'], Counter(structure['uses'])


def _slot_file(args, name):
    return args.scratch/'live'/(name+'.f64')


def _block(args, name, start, count, mode='r'):
    return np.memmap(_slot_file(args, name), dtype='f8', mode=mode,
                     shape=(count, SLOTS), offset=start*SLOTS*8)


def _create_slots(args, names):
    for name in names:
        path = _slot_file(args, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            f.truncate(512*SLOTS*8)


def _initial_slots(args):
    from arranger.kernels.layout import pack_sequence

    names = _three('x')+['mask_0']
    _create_slots(args, names)
    for j, split in enumerate(('calibration', 'heldout')):
        inputs = prev._load(_tensor_path(args, split, 0, 'x'))
        mask = prev._load(args.scratch/f'{split}-mask.npy')
        arrays = [_block(args, name, 256*j, 256, 'r+') for name in names]
        for i, row in enumerate(inputs):
            for array, value in zip(arrays[:-1], pack_sequence(row, _layout()), strict=True):
                array[i] = value
            arrays[-1][i, :128] = mask[i]
        del arrays, array, inputs, mask


def _difference(actual, ref):
    err = np.abs(actual-ref)
    _require(np.isfinite(err).all(), 'Nonfinite chain difference')
    return dict(max_abs=float(err.max()), pass_1e12=bool(np.all(err <= 1e-12+1e-12*np.abs(ref))),
                pass_1e11=bool(np.all(err <= 1e-11+1e-11*np.abs(ref))))


def _chain_replay(args):
    """Evaluate all 512 trajectories in exact manifest order. Only input and diagnostic copies are (un)packed."""
    from arranger.kernels.layout import unpack_sequence
    from .r19a_s2c_gpu_eval import _replay_trace
    from .r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from .r26a_bert_base_t128_eval import _l2

    request = read(args.scratch/f'{args.component}.json')
    selection = read(args.scratch/'assignments.json')
    reps = {256+r['position']: r['tag'] for r in read(args.output/'heldout16_manifest.json')[:4]}
    if request['first']:
        _initial_slots(args)
    reports, differences, audits = {}, {}, {}
    for step in request['steps']:
        name, kind = step['name'], step['kind']
        outputs = step['outputs']
        inputs = step.get('inputs', sum(step.get('terms', []), []))
        _create_slots(args, outputs)
        if kind == 'plan':
            graph = selection[name]
            tape = _load_tape(args, graph, name)
            expected = graph['boots']
            gc.collect()
        if kind == 'refresh':
            expected = len(inputs)
            count = step['doublings']
            powers = count if isinstance(count, list) else [count]*len(inputs)
        if kind == 'sum':
            expected = 0
        maxima = [{}, {}]
        audit = kind == 'plan' and (name == graph['representative'] or name in request['audit'])
        examples = {}
        for start in range(0, 512, 8):
            values = [_block(args, key, start, 8) for key in inputs]
            dest = [_block(args, key, start, 8, 'r+') for key in outputs]
            stats = maxima[start//256]
            for j in range(8):
                index = start+j
                rows = [np.asarray(x[j]) for x in values]
                if kind == 'plan':
                    actual, sites = _replay_trace(tape, rows)
                elif kind == 'sum':
                    actual = np.stack([rows[h]+rows[h+1]+rows[h+2] for h in range(0, 9, 3)])
                    sites = {}
                else:
                    sites = {h: float(np.abs(v).max()) for h, v in enumerate(rows)}
                    actual = np.stack([np.ldexp(v, d) for v, d in zip(rows, powers, strict=True)])
                _require(actual.shape == (len(outputs), SLOTS) and np.isfinite(actual).all()
                         and len(sites) == expected, f'{name}: invalid SSA result at {index}')
                for key, peak in sites.items():
                    _require(math.isfinite(peak), f'{name}: nonfinite Boot input')
                    stats[str(key)] = max(stats.get(str(key), 0.), peak)
                for h, item in enumerate(actual):
                    dest[h][j] = item
                if index in reps:
                    tag = reps[index]
                    if audit:
                        examples[tag] = ([x.copy() for x in rows], actual.copy())
                    if name.startswith('refresh_out_l'):
                        i = int(name.split('_l')[-1])
                        ref = prev._load(_tensor_path(args, 'heldout', i, 'out'))[index-256]
                        differences[tag] = _difference(unpack_sequence(actual, _layout()), ref)
                    elif name == _label(HEAD, HEAD):
                        ref = prev._load(args.output/'approx_logits.npy')[index-256]
                        differences[tag] = _difference(actual[0, CLS_SLOTS], ref)
            del values, dest, rows, actual
        if kind == 'plan':
            if audit:
                quant = _quantize_trace(tape)
                quant['relative_l2'] = {tag: _l2(_replay_trace(tape, inp)[0], ref)
                                        for tag, (inp, ref) in examples.items()}
                audits[name] = quant
                write(args.output/'encoding'/(_bid(name)+'.json'), quant)
                _require(len(examples) == 4 and all(v <= 1e-3 for v in quant['relative_l2'].values()),
                         f'{name}: 28-bit encoding mismatch {quant["relative_l2"]}')
            del tape, examples
            gc.collect()
        for key in step['release']:
            _slot_file(args, key).unlink()
        _require(all(len(m) == expected for m in maxima), f'{name}: incomplete sites')
        a, b = [max(m.values(), default=0.) for m in maxima]
        reports[name] = dict(kind=kind, samples_per_split=256, calibration_sites=maxima[0],
                             heldout_sites=maxima[1], calibration_peak=a, heldout_peak=b,
                             sites_over_1p00=sum(v > 1. for v in maxima[1].values()),
                             over_limit=a > .70 or b > .85)
        print(name, 'sites', expected, 'calibration/heldout', a, b, flush=True)
        write(args.output/(args.component+'-peaks.json'), reports)
    if differences:
        _require(set(differences) == set(TAGS[:4]), 'Expected all four reference checks')
    return dict(stages=reports, differences=differences, audits=audits)


def _prepare(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    args.scratch = root/'work'
    args.scratch.mkdir(exist_ok=args.resume)
    stage = root/'pending'
    _require(not (root/'stage').exists(), 'Preserve existing stage')
    summary = dict(status='R29C_MAC_BLOCKED', components={}, confirm_sample_reads=0, report_sample_reads=0,
                   formal_security=SECURITY, peak_rss_bytes=0, profile=prev.PROFILE)
    def component(part, request=None):
        path = root/f'{part}.json'
        if request is not None:
            write(args.scratch/f'{part}.json', request)
        if args.resume and path.exists():
            record = read(path)
        else:
            record = _component(args, part)
        peak = record['guard_peak_rss_bytes']
        summary['components'][part] = dict(status=record['status'], wall_s=record.get('wall_s'), peak_rss_bytes=peak)
        summary['peak_rss_bytes'] = max(summary['peak_rss_bytes'], peak)
        write(root/'mac-summary.json', summary)
        _require(record['status'] == 'complete' and record['exit_code'] == 0 and peak <= LIMIT,
                 f'{part}: {record.get("error", "incomplete")}')
        return record['metrics']

    def pack(members):
        key = max(members, key=lambda name: index['members'][name]['peak'])
        tag = 't'+str(len(packed)).zfill(2)
        graph = component('pack_'+tag, dict(id=tag, representative=key))
        packed.append(graph)
        return dict(graph, members=members)

    try:
        summary['calibration'] = component('calibration')
        summary['heldout'] = component('heldout')
        summary['quality'] = component('oracle')
        index = read(root/'index.json')
        shifts = index['shifts']
        steps = chain_stages(shifts)
        audit = {s['name'] for s in steps[:15] if s['kind'] == 'plan'}
        for i, k in enumerate(shifts):
            for arm, field in ((FFN, 'ffn'), (LN2, 'out')):
                if k[field] == max(d[field] for d in shifts):
                    audit.update(label for label, m in index['members'].items() if m['layer'] == i
                                 and label.startswith(arm+'/'))
        packed = []
        templates = [pack(group) for group in reversed(index['groups'])]
        iteration = 0
        while True:
            assignment = {name: group for group in templates for name in group['members']}
            _require(set(assignment) == set(index['members']) and 13 <= len(templates) <= 24,
                     'Invalid cross-layer inventory')
            write(args.scratch/'assignments.json', assignment)
            stages, audits, differences = {}, {}, {}
            for j, step in enumerate(steps):
                if step['kind'] != 'plan':
                    continue
                stop = j + 1
                while stop < len(steps) and steps[stop]['kind'] != 'plan':
                    stop += 1
                result = component(f'replay_{iteration}_{j:03d}', dict(
                    steps=steps[j:stop], first=j == 0, audit=sorted(audit)))
                stages.update(result['stages'])
                audits.update(result['audits'])
                if result['differences']:
                    differences[steps[stop-1]['name']] = result['differences']
                for name, row in result['stages'].items():
                    if row['over_limit']:
                        _require(row['kind'] == 'plan' and name != assignment[name]['representative'],
                                 f'{name}: cannot split fixed boundary or own representative, {row}')
            peaks = dict(stages=stages, max_boot_peak=max(r['heldout_peak'] for r in stages.values()),
                         max_calibration_peak=max(r['calibration_peak'] for r in stages.values()),
                         sites_over_1p00=sum(r['sites_over_1p00'] for r in stages.values()))
            write(root/f'boot-peaks-{iteration}.json', peaks)
            bad = {label for label, row in stages.items() if row['over_limit']}
            if not bad:
                break
            for group in list(templates):
                subset = [n for n in group['members'] if n in bad]
                if subset:
                    _require(len(templates) < 24, 'Cross-layer split exceeds 24 templates')
                    group['members'] = [n for n in group['members'] if n not in bad]
                    templates.append(pack(subset))
            iteration += 1
        n = sum(g['boots']*len(g['members']) for g in templates)
        _require(len(stages) == 181 and sum(len(v['heldout_sites']) for v in stages.values()) == n+252
                 and peaks['max_boot_peak'] <= .85 and peaks['max_calibration_peak'] <= .70
                 and peaks['sites_over_1p00'] == 0 and assignment[_label(HEAD, HEAD)]['boots'] == 3,
                 'Boot coverage or entrance limit')
        _require((audit | {g['representative'] for g in templates}) <= audits.keys(), 'Missing encoding audit')
        errors = [v for rows in differences.values() for v in rows.values()]
        final = differences[_label(HEAD, HEAD)]
        write(root/'ideal-replay.json', differences)
        _require(len(differences) == 13 and len(errors) == 52 and all(row['pass_1e11'] for row in final.values()),
                 f'Classification slots differ from frozen reference: {final}')
        selection = dict(status='R29C_MAC_PASS', profile=prev.PROFILE, templates=templates, shifts=shifts,
                         samples=read(root/'heldout16_manifest.json'), heldout_samples=256,
                         internal_boots=n, boundary_boots=252, encoding_cases=len(audits),
                         max_relative_l2_28bit=max(max(d['relative_l2'].values()) for d in audits.values()),
                         max_abs_logits=max(d['max_abs'] for d in final.values()),
                         max_abs_all=max(v['max_abs'] for v in errors), pass_1e12=all(v['pass_1e12'] for v in errors),
                         intermediate_repack_count=0, formal_security=SECURITY,
                         **{k: v for k, v in peaks.items() if k != 'stages'})
        write(stage/'selection.json', selection)
        size = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
        _require(size < 1.5*2**30 and not any(stage.rglob('data.bin')), f'Stage content/size {size}')
        _selection(stage)
        stage.rename(root/'stage')
        summary.update(selection, stage_bytes=size)
        print(summary['status'], flush=True)
        shutil.rmtree(args.scratch)
        return 0
    except Exception as exc:
        summary.update(status='R29C_MAC_BLOCKED', error=str(exc))
        raise
    finally:
        write(root/'mac-summary.json', summary)


def _selection(stage):
    plan = read(stage/'selection.json')
    graphs = plan['templates']
    by_name = {n: g for g in graphs for n in g['members']}
    expected = {s['name'] for s in chain_stages(plan['shifts']) if s['kind'] == 'plan'}
    _require(plan['status'] == 'R29C_MAC_PASS' and plan['profile'] == prev.PROFILE and 13 <= len(graphs) <= 24
             and sum(len(g['members']) for g in graphs) == len(by_name) == 109 and set(by_name) == expected
             and all(g['representative'] in g['members'] for g in graphs)
             and len({_bid(n) for n in by_name}) == 109 and by_name[_label(HEAD, HEAD)]['boots'] == 3
             and sum(g['boots'] for g in by_name.values()) == plan['internal_boots']
             and plan['boundary_boots'] == 252 and plan['sites_over_1p00'] == 0
             and plan['max_boot_peak'] <= .85 and plan['max_calibration_peak'] <= .70
             and plan['max_relative_l2_28bit'] <= 1e-3 and plan['intermediate_repack_count'] == 0
             and tuple(r['tag'] for r in plan['samples']) == TAGS
             and Counter(r['label'] for r in plan['samples']) == {0: 8, 1: 8}, 'Mac acceptance incomplete')
    return plan, by_name


def _read_instance(stage, evidence, graph, name):
    from .r26b_bert_base_t128_eval import _payloads

    directory = evidence/name
    plan = read(directory/'plan.json')
    manifest = read(directory/'bundle/manifest.json')
    audit = read(directory/'runtime-plan-only-audit.json')
    trace = read(directory/'agent_boot_trace.json')
    meta = read(directory/'compilation.json')
    invocations = int(name == graph['representative'])
    _require(meta['hecate_opt_invocations'] == invocations and meta['template'] == graph['id']
             and meta['bundle_id'] == plan['plaintext_bundle']['id'] == manifest['bundle_id'] == _bid(name)
             and meta['encode_count'] == graph['encodes'] == len(_payloads(plan))
             and set(_payloads(plan)) == {r['content'] for r in manifest['blobs']}
             and trace == read(_template(stage, graph)/'trace/agent_boot_trace.json')
             and plan['format_version'] in (2, 3) and not plan.get('waterline')
             and graph['inputs'] == len(plan['external_inputs']) and graph['outputs'] == len(plan['final_outputs'])
             and audit['audit_mode'] == 'runtime_plan_only' and audit['final_outputs'] == list(map(str, plan['final_outputs']))
             and audit['boot_count'] == len(trace) == graph['boots'] == len(audit['boots']),
             f'{name}: invalid RuntimePlan or compilation evidence')
    observed = Counter((str(r['ordinal']), str(r['output'])) for r in plan['execution'] if r.get('op') == 'boot')
    native = Counter((str(r['ordinal']), str(r['output_id'])) for r in audit['boots'])
    _require(observed == native and len(native) == graph['boots'] and all(
        (r['input_level'], r['input_scale_log2'], r['output_level'], r['output_scale_log2']) == (5, 40, 30, 40)
        for r in audit['boots']), f'{name}: invalid Boot audit')
    def attenuation(rows):
        return Counter((r.get('atten_factor', 1 << r.get('atten_k', 0)), r.get('atten_xavg', 1)) for r in rows)
    _require(attenuation(audit['boots']) == attenuation(trace),
             f'{name}: attenuation audit differs')
    return dict(inputs=plan['external_inputs'], outputs=plan['final_outputs'], native=native, meta=meta)


def _usage(root):
    # stage/ points at run2. Only account for files created in this run.
    return sum((Path(folder)/file).stat().st_size
               for folder, _, files in os.walk(root) for file in files)


def _scratch_parent(mem_mib, free_bytes):
    if mem_mib >= 150 * 1024 and free_bytes >= 150 * 2**30:
        return Path('/dev/shm')
    return Path(os.environ.get('TMPDIR') or '/tmp')


def _record_scratch(args):
    args.peak_scratch = max(args.peak_scratch, _usage(args.scratch))
    _require(args.peak_scratch <= SCRATCH_LIMIT, 'R29c scratch exceeds 95 GiB')


@contextmanager
def _transit(root, template):
    """Only one compiler output lives on /work. Transfers can cross filesystems."""
    parent = root/'compile-tmp'
    parent.mkdir()
    pending = parent/template.name
    try:
        _require(not template.exists(), 'Refusing to replace a template')
        pending.mkdir()
        yield pending
        template.parent.mkdir(exist_ok=True)
        shutil.move(str(pending), str(template))
    finally:
        shutil.rmtree(parent)


def _compile(args, graph, directory, pending):
    from arranger.export.templates.compile_model import package_argv
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.manage import streams

    stage = args.output/'stage'
    base = _package(stage, graph)
    trace = _template(stage, graph)/'trace/trace_model.mlir.gz'
    argv = package_argv(base, args.hecate_opt, trace, pending, compile_profile='release',
                        elide_large_attrs=True, omit_debuginfo=True)
    # streams.run materializes >1 GiB MLIR next to the output. Use its gzip stdin
    # transport directly so even the FFN traces need no uncompressed file on /work.
    started = perf_counter()
    with (directory/'compiler.log').open('w') as log:
        rc = streams._run(argv, cwd=pending, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        raise ValueError(f"{graph['id']}: hecate-opt exit {rc}")
    seconds = perf_counter()-started
    audit_compile_runtime_plan_only(trace, pending, base, audit_path=pending/'runtime-plan-only-audit.json')
    _require(_usage(pending) <= TEMPLATE_LIMIT, 'Single template transit exceeds 2.0 GiB')
    return seconds


def _build(args, graph, name, evidence):
    directory = evidence/name
    directory.mkdir(parents=True, exist_ok=args.resume)
    original = name == graph['representative']
    template = args.scratch/'compiled'/graph['id']
    started = perf_counter()
    with (_transit(args.output, template) if original else nullcontext(template)) as source:
        seconds = _compile(args, graph, directory, source) if original else 0.
        paths, info = _publish(args, graph, name, evidence, source, seconds, started)
        if original:
            used = _usage(args.output)
            _require(used <= WORK_LIMIT, 'Work quota exceeded during publication')
            args.peak_work = max(args.peak_work, used)
    if original:
        # The runner now owns the published copy with its unique bundle ID.
        _record_scratch(args)
        old, = template.glob('*.bundle')
        (old/'data.bin').unlink()
    return paths, info


def _publish(args, graph, name, evidence, template, seconds, started):
    from arranger.export.template_reuse import rebind_compiled_template
    from .r26b_bert_base_t128_eval import _binding_metrics, _payloads

    arm, instance = name.split('/')
    stage = args.output/'stage'
    directory = evidence/name
    original = name == graph['representative']
    compiled = args.scratch/'plans'/name
    source, = template.glob('*.runtime-plan.json')
    compiled.parent.mkdir(parents=True, exist_ok=True)
    # Publish every instance with its own bundle namespace, including each compiler representative.
    with TemporaryDirectory(dir=args.scratch) as temp:
        package = _instance_package(stage, graph, name, Path(temp)/'model')
        binding = rebind_compiled_template(source, graph['template_signature'], package,
                                           prior._weights_path(stage, arm, instance), compiled,
                                           bundle_id=_bid(name), audit=True, **prior.TEMPLATE,
                                           s2c_lazy_mulcc=MODES[arm])
        _record_scratch(args)
    path, bundle = binding['plan_path'], binding['bundle_dir']
    base_plan, plan = read(source), read(path)
    metrics = _binding_metrics(plan, read(compiled/'runtime-plan-only-audit.json'),
                               base_plan, read(template/'runtime-plan-only-audit.json'))
    _require(metrics['boot_contract_match'] and (not original or _payloads(plan) == _payloads(base_plan)),
             f'{name}: changed compiled Boot contract or template plaintexts')
    meta = dict(template=graph['id'], representative=graph['representative'], bundle_id=_bid(name),
                hecate_opt_invocations=int(original), compile_s=seconds, encode_count=binding['encode_count'],
                transit_bundle_bytes=next(template.glob('*.bundle/data.bin')).stat().st_size if original else 0,
                transit_bytes=_usage(template) if original else 0,
                binding_s=binding['rebind_and_audit_wall_s'], build_s=perf_counter()-started,
                bundle_bytes=binding['bundle_bytes'], **metrics)
    shutil.copy2(path, directory/'plan.json')
    for file in ('runtime-plan-only-audit.json', 'agent_boot_trace.json'):
        shutil.copy2(compiled/file, directory/file)
    (directory/'bundle').mkdir(exist_ok=True)
    shutil.copy2(bundle/'manifest.json', directory/'bundle/manifest.json')
    write(directory/'compilation.json', meta)
    return (path, bundle), _read_instance(stage, evidence, graph, name)


def _fixture(stage, tag, mode, interface):
    base = read(stage/'fixtures'/f'{tag}.json')
    fixture = {key: base[key] for key in ('format_version', 'tolerances', 'inputs', 'expected_outputs')}
    if mode != 'full':
        short = mode == 'short'
        fixture['expected_outputs'] = [dict(name=f'output_{i}', values=v)
                                       for i, v in enumerate(base['refs']['l0' if short else 'q'])]
        if not short:
            fixture['inputs'] = fixture['inputs'][:3]
            for row, key in zip(fixture['inputs'], interface['inputs'], strict=True):
                row['value_id'] = key
    for row, key in zip(fixture['expected_outputs'], interface['outputs'], strict=True):
        row['value_id'] = key
    return fixture


def _manifest(directory, spec, stages, tags):
    result = dict(format_version=1, spec=str(spec), stages=stages, external_inputs=_three('x')+['mask_0'],
                  final_outputs=stages[-1]['outputs'])
    for k, f in (('fixtures', 'fixture.json'), ('reports', 'report.json'), ('decodeds', 'decoded.json'),
                 ('traces', 'runtime-trace.csv')):
        result[k] = [str(directory/tag/f) for tag in tags]
    return result


def _ckks(fixture, decoded, report):
    ref = np.asarray([row['values'] for row in fixture['expected_outputs']])
    real = np.asarray([row['real'] for row in decoded['outputs']])
    imag = np.asarray([row['imaginary'] for row in decoded['outputs']])
    _require(decoded['slots_per_output'] == SLOTS and real.shape == imag.shape == ref.shape
             and ref.shape[1] == SLOTS, 'Invalid slot count')
    error = np.hypot(real-ref, imag)
    score = error/(1e-5+1e-4*np.abs(ref))
    worst = float(np.max(score))
    count = int(np.count_nonzero(score > 1.))
    check = report['comparison']
    _require(math.isfinite(worst) and math.isclose(worst, check['J'], rel_tol=1e-12)
             and count == check['bad_slots'] and check['slots_checked'] == score.size
             and (worst <= 1.) == report['passed'], 'Independent CKKS score mismatch')
    return real, imag, dict(J=worst, bad_slots=count, passed=worst <= 1.,
                            max_abs_real=float(np.max(np.abs(real-ref))), max_abs_imag=float(np.max(np.abs(imag))))


def _distance(actual, target, prefix):
    from .r26a_bert_base_t128_eval import _l2
    x, y = actual.ravel(), np.asarray(target, dtype=np.float64).ravel()
    cosine = float(np.dot(x, y)/max(1e-30, np.linalg.norm(x)*np.linalg.norm(y)))
    return {prefix+'_l2': _l2(x, y), prefix+'_cosine': cosine}


def _arm_paths(mode, plan):
    if mode in ('cpu', 'gpu'):
        return [], [_label(LINEAR, 'l0_q')], TAGS[:4]
    steps = chain_stages(plan['shifts'], layer0_only=mode == 'short')
    return steps, [s['name'] for s in steps if s['kind'] == 'plan'], TAGS if mode == 'full' else TAGS[:4]


def _summarize(rows):
    def quantile(key, q):
        return float(np.quantile([r[key] for r in rows.values()], q))
    first = next(iter(rows.values()))
    return dict(samples=len(rows), decoded=len(rows), original_ckks_pass=sum(r['passed'] for r in rows.values()),
                worst_J=max(r['J'] for r in rows.values()), formal_security=SECURITY, rows=rows,
                online_median_ms=quantile('online_execution_ms', .5), online_p95_ms=quantile('online_execution_ms', .95),
                peak_gib=max(r['allocated_peak_bytes'] for r in rows.values())/2**30,
                native_boots=sum(r['native_boot_instructions'] for r in rows.values()),
                shared_init_ms=first['shared_init_ms'], key_generation_ms=first['key_generation_ms'],
                gpu_encode_calls=first['gpu_encode_calls'], gpu_encode_ms=first['gpu_encode_ms'],
                gpu_raw_h2d_ms=first['gpu_raw_h2d_ms'], boot_trace_passed=True, rotation_keys_complete=True)


def _evaluate(root, mode, plan, graphs, interfaces, paths, remote):
    """Re-evaluate from raw plans, CSV traces, fixtures, reports and decoded complex slots."""
    from arranger.kernels.layout import unpack_sequence
    from .r22c_qwen2_fused_closeout_eval import _independent_trace

    stage = root/'stage'
    directory = root/'a800-evidence'/mode
    steps, names, tags = _arm_paths(mode, plan)
    native = {n: interfaces[n]['native'] for n in names}
    internal = sum(sum(counter.values()) for counter in native.values())
    boundary = sum(len(s['inputs']) for s in steps if s['kind'] == 'refresh')
    encodes = sum(graphs[n]['encodes'] for n in names)
    keys = {o % SLOTS for n in names for o in graphs[n]['offsets']}
    package = _package(stage, graphs[names[0]])
    moduli = read(package/'config/moduli.json')
    last = interfaces[names[-1]]
    execution = read(directory/'execution.json')
    _require(execution['runner_exit'] in (0, 1), f'{mode}: interrupted runner')
    if steps:
        expected = chain_stages(plan['shifts'], paths, layer0_only=mode == 'short')
        location = remote/'a800-evidence'/mode
        profile = remote/package.relative_to(root)/'config/operator-spec.json'
        _require(read(directory/'manifest.json') == _manifest(location, profile, expected, tags),
                 'Chain wiring, lifetimes, scaling or bundle retention changed')
    rows = {}
    for tag in tags:
        case = directory/tag
        fixture = read(case/'fixture.json')
        report, decoded = read(case/'report.json'), read(case/'decoded.json')
        path = case/'runtime-trace.csv.rank0.csv'
        _require(fixture == _fixture(stage, tag, mode, last) and
                 report['stage'] == 'complete' and report['profile_id'] == prev.PROFILE
                 and report['actual_q_moduli'] == moduli['q_primes'] and report['actual_p_moduli'] == moduli['p_primes']
                 and report['real_ternary_secret'] == 'PASS' and report['formal_security'] == 'NOT_EVALUATED'
                 and report['boot_implementation'] == 'native_device_bootstrap'
                 and report['secret_key_assisted_refresh'] is False and report['host_boot_instructions'] == 0
                 and report['native_boot_instructions'] == internal+boundary
                 and {k % SLOTS for k in report['rotation_key_basis']} == keys
                 and list(map(str, last['outputs'])) == [str(d['value_id']) for d in decoded['outputs']],
                 f'{mode}/{tag}: interface, keyset, fixture or native execution mismatch')
        real, imag, row = _ckks(fixture, decoded, report)
        device, = report['device_measurements']
        row.update({key: device[key] for key in ('gpu_encode_calls', 'gpu_encode_ms', 'gpu_raw_h2d_ms',
                                                'allocated_peak_bytes', 'pool_reserved_bytes')})
        row.update({key: report[key] for key in ('native_boot_instructions', 'shared_init_ms', 'input_encryption_ms',
                                                'key_generation_ms', 'online_execution_ms')})
        _require(row['gpu_encode_calls'] == (0 if mode == 'cpu' else encodes) and encodes > 0 and
                 all(0 < row[k] < math.inf for k in ('shared_init_ms', 'online_execution_ms', 'allocated_peak_bytes')),
                 f'{mode}/{tag}: unexpected GPU encodes/timing')
        if steps:
            prev._chain_trace(path, steps, native)
            times, peaks = report['stage_timings'], report['stage_peak_allocated_bytes']
            _require(report['intermediate_decryptions'] == 0 and report['internal_boot_instructions'] == internal
                     and report['boundary_boot_instructions'] == boundary and set(peaks) == set(times) ==
                     {s['name'] for s in steps} and all(0 < v < math.inf for v in times.values())
                     and all(0 < v <= row['allocated_peak_bytes'] for v in peaks.values())
                     and math.isclose(sum(times.values()), row['online_execution_ms'], rel_tol=1e-12),
                     f'{mode}/{tag}: stage evidence changed')
            row['layers_ms'] = [sum(times[s['name']] for s in steps[j:j+15])
                                for j in range(0, 180 if mode == 'full' else 1, 15)]
            saved = read(stage/'fixtures'/f'{tag}.json')
            if mode == 'short':
                shift = plan['shifts'][0]['out']
                h = np.ldexp(unpack_sequence(real, _layout()), shift)
                ref = np.ldexp(unpack_sequence(np.asarray(saved['refs']['l0']), _layout()), shift)
                row.update(_distance(h, ref, 'approx'), **_distance(h, saved['refs']['exact0'], 'exact'))
            else:
                logits = real[0, CLS_SLOTS]
                row.update(logits=logits.tolist(), label=saved['sample']['label'], choice=int(logits.argmax()),
                           cls_head_ms=times[_label(HEAD, HEAD)])
                for kind in ('approx', 'exact'):
                    ref = saved[kind+'_logits']
                    row.update(_distance(logits, ref, kind))
                    row[kind+'_choice'] = int(np.argmax(ref))
        else:
            operators, found = _independent_trace(path)
            _require(found == native[names[0]] and operators, f'{mode}/{tag}: standalone boot mismatch')
        rows[tag] = row
    stats = _summarize(rows)
    stats.update(encode_count=encodes, rotation_keys=len(keys), expected_boots=len(tags)*(internal+boundary),
                 host_boot_instructions=0, secret_key_assisted_refresh=False, intermediate_decryptions=0)
    if steps:
        stats['layer_medians_ms'] = np.median([r['layers_ms'] for r in rows.values()], axis=0).tolist()
        for kind in ('approx', 'exact'):
            stats[kind+'_l2_median'] = float(np.median([r[kind+'_l2'] for r in rows.values()]))
            stats[kind+'_l2_max'] = max(r[kind+'_l2'] for r in rows.values())
            stats[kind+'_min_cosine'] = min(r[kind+'_cosine'] for r in rows.values())
    if mode == 'short':
        stats['gate'] = (stats['shared_init_ms'] <= 300000 and stats['online_median_ms'] <= 12000
                         and stats['peak_gib'] <= 68 and stats['approx_l2_max'] <= .02
                         and stats['approx_min_cosine'] >= .999 and stats['gpu_encode_calls'] > 0)
    if mode == 'full':
        for kind in ('exact', 'approx'):
            stats[kind+'_agreement'] = sum(r['choice'] == r[kind+'_choice'] for r in rows.values())
            stats[kind+'_accuracy'] = sum(r['label'] == r[kind+'_choice'] for r in rows.values())/len(tags)
        stats['accuracy'] = sum(r['label'] == r['choice'] for r in rows.values())/len(tags)
        stats['compilations'] = sum(interfaces[n]['meta']['hecate_opt_invocations'] for n in names)
        stats['rebindings'] = len(names)-stats['compilations']
        stats['bundle_ids'] = len({interfaces[n]['meta']['bundle_id'] for n in names})
    return stats


def _compare_encoding(output, cpu, gpu):
    worst = worst_real = 0.
    for tag in TAGS[:4]:
        def values(mode):
            path = output/'a800-evidence'/mode/tag/'decoded.json'
            return np.asarray([np.asarray(r['real'])+1j*np.asarray(r['imaginary']) for r in read(path)['outputs']])
        delta = values('cpu') - values('gpu')
        worst = max(worst, float(np.max(np.abs(delta))))
        worst_real = max(worst_real, float(np.max(np.abs(delta.real))))
    j_diff = abs(gpu['worst_J'] - cpu['worst_J'])
    return dict(max_abs=worst, max_abs_real=worst_real, worst_J_diff=j_diff,
                gate=(gpu['gpu_encode_calls'] == gpu['encode_count'] > 0 and gpu['gpu_encode_ms'] > 0
                      and gpu['shared_init_ms'] < cpu['shared_init_ms']
                      and worst <= 1e-5 and j_diff <= .05))


def _execute(args, mode, selection, graphs, interfaces, paths, env):
    from .r26b_bert_base_t128_eval import _execute_runner, _settle

    root, stage = args.output, args.output/'stage'
    directory = root/'a800-evidence'/mode
    steps, names, tags = _arm_paths(mode, selection)
    last = interfaces[names[-1]]
    if not (args.resume and (directory/'execution.json').exists()):
        spec = _package(stage, graphs[names[0]])/'config/operator-spec.json'
        for tag in tags:
            write(directory/tag/'fixture.json', _fixture(stage, tag, mode, last))
        backend = 'cpu' if mode == 'cpu' else 'gpu'
        if steps:
            steps = chain_stages(selection['shifts'], paths, layer0_only=mode == 'short')
            write(directory/'manifest.json', _manifest(directory, spec, steps, tags))
            cmd = [str(args.runner), '--chain', str(directory/'manifest.json')]
        else:
            path, bundle = paths[names[0]]
            cmd = [str(args.runner), str(path), str(spec), '--bundle', str(bundle)]
            for key, file in (('fixtures', 'fixture.json'), ('reports', 'report.json'), ('decodeds', 'decoded.json'),
                              ('traces', 'runtime-trace.csv')):
                cmd.extend(['--'+key, ','.join(str(directory/tag/file) for tag in tags)])
        cmd.extend(['--backend', backend, '--s2c-profile', prev.PROFILE, '--rotation-limit', '160'])
        _settle(env['device'])
        print('Starting', mode, len(tags), 'samples', flush=True)
        rc, seconds, peak = _execute_runner(cmd, directory, env['gpu_uuid'])
        write(directory/'execution.json', dict(runner_exit=rc, process_wall_s=seconds, peak_mib=peak,
                                                backend=backend, job=env['job']))
        _require(rc in (0, 1), f'{mode}: runner exit {rc}')
    if steps:
        expected = mode == 'short'
        _require(all((paths[n][1]/'data.bin').is_file() == expected for n in names),
                 f'{mode}: unexpected bundle lifetime')
    return _evaluate(root, mode, selection, graphs, interfaces, paths, root)


def _a800(args):
    env = resolve_slurm_environment()
    root = args.output
    choice = _allocation(root)
    env.update(cluster=choice['cluster'], priority=choice['priority'], free_gpus=choice['free_gpus'],
               gpu_name=subprocess.check_output(
                   ['nvidia-smi', '-i', env['gpu_uuid'], '--query-gpu=name', '--format=csv,noheader'],
                   text=True, timeout=10).strip())
    _validate_device(env, choice)
    evidence, stage = root/'a800-evidence', root/'stage'
    selection, graphs = _selection(stage)
    home = (Path.home()/INSTALLATIONS[env['cluster']]).resolve()
    mem_mib = int(os.environ['R29C_JOB_MEM_MIB'])
    shm_free = int(os.environ['R29C_SHM_FREE_BYTES'])
    env.update(job_mem_mib=mem_mib, shm_free_bytes=shm_free, scratch=str(args.scratch))
    _require(root.is_relative_to(home)
             and args.scratch.parent == _scratch_parent(mem_mib, shm_free).resolve()
             and args.scratch.name == 'r29c-'+env['job'] and args.scratch.is_dir()
             and args.hecate_opt == (home/'bin/hecate-opt').resolve()
             and args.runner == (home/'bin/poseidon_s2c_plan_runner_r29c').resolve(), 'Invalid job or runner')
    binaries = validate_toolchain_binaries(args.hecate_opt, args.runner)
    result = dict(status='R29C_A800_BLOCKED', **env, profile=prev.PROFILE, binaries=binaries,
                  remote=str(root), formal_security=SECURITY, confirm_sample_reads=0, report_sample_reads=0,
                  library_rebuilds=0, slurm_jobs_created=1, slurm_jobs_cancelled=0,
                  builds={}, paths={}, sessions={}, released_templates=[])
    summary = root/'a800-summary.json'
    evidence.mkdir(exist_ok=args.resume)
    args.peak_work = _usage(root)
    args.peak_scratch = _usage(args.scratch)
    paths, interfaces = {}, {}
    def build(name):
        if name in paths:
            return
        graph = graphs[name]
        if name != graph['representative']:
            build(graph['representative'])
        print('compile' if name == graph['representative'] else 'rebind', name, flush=True)
        dest = args.scratch/'plans'/name
        if args.resume and (evidence/name/'compilation.json').is_file() and dest.exists():
            path, = dest.glob('*.runtime-plan.json')
            bundle, = dest.glob('*.bundle')
            paths[name] = path, bundle
            interfaces[name] = _read_instance(stage, evidence, graph, name)
        else:
            paths[name], interfaces[name] = _build(args, graph, name, evidence)
        result['paths'][name] = list(map(str, paths[name]))
        result['builds'][name] = interfaces[name]['meta']
        if all(member in paths for member in graph['members']):
            # Compiled sources serve only rebindings. The chain reads scratch/plans.
            source = args.scratch/'compiled'/graph['id']
            if source.exists():
                shutil.rmtree(source)
            result['released_templates'].append(graph['id'])
        result['scratch_peak_bytes'] = args.peak_scratch
        write(summary, result)
    try:
        sessions = result['sessions']
        for mode in ('cpu', 'gpu', 'short', 'full'):
            for name in _arm_paths(mode, selection)[1]:
                build(name)
            if mode == 'full':
                _require(not any((args.scratch/'compiled').iterdir()) and
                         all((bundle/'data.bin').is_file() for _, bundle in paths.values()),
                         'Compiled sources remain or published chain bundles missing')
            sessions[mode] = _execute(args, mode, selection, graphs, interfaces, paths, env)
            if mode == 'gpu':
                result['encoding_check'] = _compare_encoding(root, sessions['cpu'], sessions['gpu'])
                _require(result['encoding_check']['gate'], '1A: CPU/GPU equivalence or initialization gate')
            if mode == 'short':
                _require(sessions[mode]['gate'], '1B: L0 performance or quality gate')
            write(summary, result)
        result['status'] = stage_verdict(sessions['full'])
        _require(_usage(root) <= WORK_LIMIT and not any(evidence.rglob('data.bin'))
                 and not (root/'compile-tmp').exists(), 'Work evidence limit or unclean transit')
    except Exception as exc:
        result.update(error=str(exc), status='R29C_A800_BLOCKED')
        raise
    finally:
        result.update(evidence_bytes=_usage(evidence), work_peak_bytes=max(args.peak_work, _usage(root)),
                      compile_tmp_cleaned=not (root/'compile-tmp').exists())
        write(summary, result)
    print(result['status'])
    return 0


def _launch(args):
    choice = _allocation(args.output)
    _require(args.output.is_relative_to((Path.home()/INSTALLATIONS[choice['cluster']]).resolve()),
             'Submit on the selected cluster')
    config = SlurmA800Config(cluster=choice['cluster'], partition=choice['partition'], node=choice['node'],
                             time_limit='03:00:00', job_name='arranger-r29c')
    command = build_srun_command(config,
                                 ['bash', str(args.output/'run.sh')]+(['--resume'] if args.resume else []))
    command.insert(command.index('bash'), '--mem=200G')
    write(args.output/'launch.json', dict(command=command, allocation=choice))
    return subprocess.run(command, cwd=args.output, check=False).returncode


def verify_a800(output):
    from .r26b_bert_base_t128_eval import _binding_metrics, _compare_verdict

    root, stage, evidence = output, output/'stage', output/'a800-evidence'
    selection, graphs = _selection(stage)
    saved = read(root/'a800-summary.json')
    choice = _allocation(root)
    _validate_device(saved, choice)
    if 'scratch_peak_bytes' in saved:
        completed = {g['id'] for g in selection['templates'] if all(n in saved['builds'] for n in g['members'])}
        _require('--mem=200G' in read(root/'launch.json')['command']
                 and 0 <= saved['scratch_peak_bytes'] <= SCRATCH_LIMIT
                 and sorted(saved['released_templates']) == sorted(completed),
                 'Unexpected memory request, scratch usage or template cleanup')
    _require(read(root/'launch.json')['allocation'] == choice
             and saved['profile'] == prev.PROFILE and saved['slurm_jobs_created'] == 1
             and saved['formal_security'] == SECURITY and not any(saved[k] for k in
                 ('report_sample_reads', 'confirm_sample_reads', 'library_rebuilds', 'slurm_jobs_cancelled'))
             and not any(evidence.rglob('data.bin')) and saved['compile_tmp_cleaned']
             and saved['evidence_bytes'] <= saved['work_peak_bytes'] <= WORK_LIMIT
             and saved['evidence_bytes'] == _usage(evidence)
             and set(saved['builds']) == set(saved['paths']) <= set(graphs), 'Incomplete device evidence')
    remote = Path(saved['remote'])
    paths, interfaces = {}, {}
    for name in saved['builds']:
        graph = graphs[name]
        path, bundle = map(Path, saved['paths'][name])
        _require(path.parent == bundle.parent and str(path.parent).endswith(
            '/r29c-'+saved['job']+'/plans/'+name) and bundle.suffix == '.bundle', 'Unexpected plan scratch path')
        paths[name] = path, bundle
        info = interfaces[name] = _read_instance(stage, evidence, graph, name)
        _require(info['meta'] == saved['builds'][name], f'{name}: build evidence mismatch')
        rep = graph['representative']
        size = info['meta']['transit_bundle_bytes']
        transit = info['meta']['transit_bytes']
        _require((0 < size <= transit <= TEMPLATE_LIMIT) if name == rep else size == transit == 0,
                 'Invalid template staging size')
        if name != rep:
            data = _binding_metrics(*(read(evidence/n/k) for n in (name, rep)
                                      for k in ('plan.json', 'runtime-plan-only-audit.json')))
            _require(data['boot_contract_match'] and data['changed_blobs'] == info['meta']['changed_blobs'],
                     f'{name}: rebind changed Boot contract or replacement count')
    results = {}
    for mode in ('cpu', 'gpu', 'short', 'full'):
        if mode not in saved['sessions']:
            break
        row = results[mode] = _evaluate(root, mode, selection, graphs, interfaces, paths, remote)
        _require(_compare_verdict(row, saved['sessions'][mode]), f'{mode}: independent measurements differ')
        print(mode, 'decoded', row['decoded'], 'native Boots', row['native_boots'],
              'CKKS passes', row['original_ckks_pass'], 'worst J', row['worst_J'])
    smoke = _compare_encoding(root, results['cpu'], results['gpu']) if 'gpu' in results else None
    if smoke is not None:
        _require(_compare_verdict(smoke, saved['encoding_check']), 'Encoding diagnostics differ')
    if set(interfaces) != set(graphs) or 'full' not in results:
        print('R29C_A800_BLOCKED', len(interfaces), 'plans checked, formal_security =', SECURITY,
              saved.get('error', 'Incomplete device evidence'))
        return 1
    verdict = stage_verdict(results['full'])
    _require(smoke['gate'] and results['short']['gate']
             and verdict == saved['status'], 'Independent gate difference')
    write(root/'verified.json', dict(status=verdict, sessions=results, encoding_check=smoke, formal_security=SECURITY))
    print(verdict, '109 plans checked, formal_security =', SECURITY)
    return 0


if __name__ == '__main__':
    sys.exit(_cli())

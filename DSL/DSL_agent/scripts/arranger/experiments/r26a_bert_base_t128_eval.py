"""R26a dense-attention BERT-base evaluation on local SST-2 assets."""

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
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

LENGTH, WIDTH, FFN_WIDTH, HEADS, DH, SLOTS, DENSE_STRIDE = 128, 768, 3072, 12, 64, 32768, 256
ATTN_MODEL, FFN_MODEL = 'bert_base_attn_ln1', 'bert_base_ffn3072_ln2'
ARM_ATTN, ARM_FFN = 'bert-base-attn-ln1-l0-template-hybrid8', 'bert-base-ffn3072-ln2-l0-template-hybrid8'
BLOCKS, LAYERS = (ARM_ATTN, ARM_FFN), (0, 1)
ARM_CORE_ATTN = 'bert-base-core-attn-l0-template-hybrid8'
ARM_O_LN1 = 'bert-base-o-res-ln1-l0-template-hybrid8'
ARM_FFN256 = 'bert-base-ffn256-l0-template-hybrid8'
CORE_ATTN_MODEL, O_LN1_MODEL, FFN256_MODEL = 'bert_base_core_attn', 'bert_base_o_res_ln1', 'bert_base_ffn256'
FFN_SHARD_WIDTH = 256
ARMS = (ARM_CORE_ATTN, ARM_O_LN1, ARM_FFN256)
INSTANCES = {
    ARM_CORE_ATTN: (('layer_0', 0, 0), ('layer_1', 1, 0)),
    ARM_O_LN1: (('layer_0', 0, 0), ('layer_1', 1, 0)),
    ARM_FFN256: (('l0_s0', 0, 0), ('l0_s1', 0, 1), ('l1_s0', 1, 0)),
}
ARM_SHORT = dict(zip(ARMS, ('core_attn', 'o_ln1', 'ffn256'), strict=True))
REP4_TAGS = ('p10', 'p35', 'p65', 'p95')
COMPONENTS = ('profile12', 'chain12', 'calibrate_l01', 'heldout_l01',
              *(f'repack_{short}' for short in ARM_SHORT.values()), *ARMS)
TEMPLATE = dict(rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True, s2c_alap_levels=True)
BOOT_PROFILE = 's2c-first-degree59-da2-q50p25'
LIMITS = {ARM_CORE_ATTN: (32, 10, 70, 9000, 52), ARM_O_LN1: (4, 6, 45, 1500, 42),
          ARM_FFN256: (4, 3, 45, 1200, 40)}
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
L2 = tuple(f'{reference}_{scope}_relative_l2' for reference in ('approx', 'exact') for scope in ('all', 'active'))
COSINE = tuple(f'{reference}_{scope}_cosine' for reference in ('approx', 'exact') for scope in ('all', 'active'))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def _short(arm):
    return ARM_SHORT.get(arm, 'attn' if arm == ARM_ATTN else 'ffn')


def _label(arm, layer):
    return f'{_short(arm)}_{layer}' if arm in ARMS else f'{_short(arm)}_l{layer}'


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


def _data(model, split):
    if split not in ('calibration', 'heldout'):
        raise ValueError(f'Unauthorized SST-2 split {split}')
    with np.load(model/'samples'/f'{split}.npz', allow_pickle=False) as data:
        x, mask = data['inputs_embeds'], data['attention_mask']
        if x.shape != (256, LENGTH, WIDTH) or mask.shape != (256, LENGTH):
            raise ValueError('Unexpected BERT split shape')
        result = dict(x=x, mask=mask)
        if split == 'heldout':
            label = 'labels' if 'labels' in data else 'label'
            result['labels'] = data[label].reshape(-1)
            if 'input_ids' in data:
                result['input_ids'] = data['input_ids']
            if len(result['labels']) != 256:
                raise ValueError('Unexpected SST-2 label count')
    return result


def _all_weights(model):
    from safetensors import safe_open

    pairs = {
        ARM_ATTN: {**{f'attn.{name}.{key}': f'attention.{branch}.{path}.{suffix}'
                     for name, branch, path in (('q', 'self', 'query'), ('k', 'self', 'key'),
                                                ('v', 'self', 'value'), ('o', 'output', 'dense'))
                     for key, suffix in (('w','weight'), ('b','bias'))},
                   'ln1.w':'attention.output.LayerNorm.weight', 'ln1.b':'attention.output.LayerNorm.bias'},
        ARM_FFN: {'ffn.w1':'intermediate.dense.weight', 'ffn.b1':'intermediate.dense.bias',
                  'ffn.w2':'output.dense.weight', 'ffn.b2':'output.dense.bias',
                  'ln2.w':'output.LayerNorm.weight', 'ln2.b':'output.LayerNorm.bias'},
    }
    with safe_open(str(model/'hf/model.safetensors'), framework='numpy') as archive:
        return [{arm: {key: archive.get_tensor(f'bert.encoder.layer.{i}.{suffix}')
                       for key, suffix in mapping.items()} for arm, mapping in pairs.items()}
                for i in range(12)]


def _norm_fields(lo, hi, *, adaptive):
    lo, hi = .65*lo, 1.40*hi
    if lo <= 0 or lo >= hi:
        raise ValueError('Invalid calibration variance range')
    if adaptive and hi/lo > 200:
        return f'rsqrt_method="newton", rsqrt_domain={(lo,hi)}, rsqrt_deg0=31, rsqrt_iters=3, rsqrt_fit="relative"'
    degree = 31 if adaptive and hi/lo > 25 else 15
    return f'rsqrt_method="remez", rsqrt_domain={(lo,hi)}, rsqrt_deg={degree}, rsqrt_fit="relative"'


def _source(arm, *, steps=0, shift=0., inv_scale=1., exp_degree=11, exp_domain=(-2., 2.),
            inv_domain=(.01, 1.4), step_domain=(.01, 1.4), final_domain=(.01, 1.4),
            inv_degree=31, final_degree=31, norm_fields=None, gelu_degree=63, gelu_domain=(-6., 6.)):
    header = '@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)'
    norm_fields = norm_fields or 'rsqrt_method="remez", rsqrt_domain=(.05,10.0), rsqrt_deg=15, rsqrt_fit="relative"'
    if arm == ARM_ATTN:
        step = (f', step_inv_method="remez", step_inv_domain={step_domain}, step_inv_deg=15, '
                f'step_inv_fit="relative", final_inv_method="remez", final_inv_domain={final_domain}, '
                f'final_inv_deg={final_degree}, final_inv_fit="relative"') if steps else ''
        return f'''{header}
def {ATTN_MODEL}(x: Cipher[1,{LENGTH},{WIDTH}], mask: Mask[1,{LENGTH}]):
    h = pack(x, layout="token")
    m = pack(mask, layout="flat", gap=1)
    q = linear(h, w=W["attn.q.w"], b=W["attn.q.b"], algo="bsgs")
    k = linear(h, w=W["attn.k.w"], b=W["attn.k.b"], algo="bsgs")
    v = linear(h, w=W["attn.v.w"], b=W["attn.v.b"], algo="bsgs")
    s = matmul(q, k, transpose_b=True, heads={HEADS}, kv_heads={HEADS}, scale={DH**-.5})
    p = softmax(s, mask=m, keep="all", shift={shift}, steps={steps}, exp_method="cheb", exp_domain={exp_domain}, exp_deg={exp_degree}, inv_method="remez", inv_domain={inv_domain}, inv_deg={inv_degree}, inv_fit="relative", inv_scale={inv_scale}{step})
    a = matmul(p, v, transpose_b=False, heads={HEADS}, kv_heads={HEADS})
    o = linear(a, w=W["attn.o.w"], b=W["attn.o.b"], algo="bsgs")
    r = add(o, h)
    y = layernorm(r, w=W["ln1.w"], b=W["ln1.b"], eps=1e-12, {norm_fields})
    return y
'''
    return f'''{header}
def {FFN_MODEL}(x: Cipher[1,{LENGTH},{WIDTH}]):
    h = pack(x, layout="token")
    i = linear(h, w=W["ffn.w1"], b=W["ffn.b1"], algo="bsgs")
    g = act(i, fn="gelu", method="cheb", deg={gelu_degree}, domain={gelu_domain})
    o = linear(g, w=W["ffn.w2"], b=W["ffn.b2"], algo="bsgs")
    r = add(o, h)
    y = layernorm(r, w=W["ln2.w"], b=W["ln2.b"], eps=1e-12, {norm_fields})
    return y
'''


def _module_source(arm, sources, *, gelu_range=None):
    attention = sources[ARM_ATTN].splitlines()
    header = attention[0]
    cipher = f'Cipher[1,{LENGTH},{WIDTH}]'
    if arm == ARM_CORE_ATTN:
        start = next(i for i, line in enumerate(attention) if line.startswith('    s = matmul('))
        return '\n'.join((header, f'def {CORE_ATTN_MODEL}(q: {cipher}, k: {cipher}, v: {cipher}, mask: Mask[1,{LENGTH}]):',
                          *(f'    {p}_packed = pack({p}, layout="token")' for p in ('q', 'k', 'v')),
                          '    m = pack(mask, layout="flat", gap=1)',
                          attention[start].replace('matmul(q, k,', 'matmul(q_packed, k_packed,'),
                          attention[start+1], attention[start+2].replace('matmul(p, v,', 'matmul(p, v_packed,'),
                          '    return a', ''))
    if arm == ARM_O_LN1:
        norm = next(line for line in attention if line.startswith('    y = layernorm('))
        return '\n'.join((header, f'def {O_LN1_MODEL}(ctx: {cipher}, res: {cipher}):',
                          '    c = pack(ctx, layout="token")', '    h = pack(res, layout="token")',
                          '    o = linear(c, w=W["o.w"], b=W["o.b"], algo="bsgs")',
                          '    r = add(o, h)', norm, '    return y', ''))
    lo, hi = gelu_range
    gelu = f'    g = act(i, fn="gelu", method="cheb", deg=63, domain={(lo-.25, hi+.25)})'
    return '\n'.join((header, f'def {FFN256_MODEL}(x: {cipher}):',
                      '    h = pack(x, layout="token")',
                      '    i = linear(h, w=W["ffn.w1"], b=W["ffn.b1"], algo="bsgs")',
                      gelu, '    o = linear(g, w=W["ffn.w2"], algo="bsgs")', '    return o', ''))


def _module_weights(arm, layer, shard):
    if arm == ARM_CORE_ATTN:
        return {}
    if arm == ARM_O_LN1:
        weights = layer[ARM_ATTN]
        return {key: weights[f'attn.{key}'] if key.startswith('o.') else weights[key]
                for key in ('o.w', 'o.b', 'ln1.w', 'ln1.b')}
    weights = layer[ARM_FFN]
    section = slice(shard * FFN_SHARD_WIDTH, (shard + 1) * FFN_SHARD_WIDTH)
    return {'ffn.w1': weights['ffn.w1'][section], 'ffn.b1': weights['ffn.b1'][section],
            'ffn.w2': weights['ffn.w2'][:, section]}


def _ranges(rows):
    class Observer:
        def __call__(self, *args):
            pass

        def sample_event(self, op_id, role, values, mask):
            if mask is not None:
                values = values[mask]
            key = 'step_inv' if role.startswith('step_inv[') else role
            old = rows.get(key, (math.inf, -math.inf))
            rows[key] = (min(old[0], float(values.min())), max(old[1], float(values.max())))

    return Observer()


def _counts(weights):
    from arranger.backends.streaming_count import StreamingCountBackend
    from arranger.export.gpu import PoseidonGpuProfile, _gpu_program
    from arranger.lower import lower

    _, dense = _gpu_program(_source(ARM_ATTN, steps=2), PoseidonGpuProfile('s2c_q50p25'),
                            token_layout='multi_token')
    if dense.ops[0].attrs['gap'] != DENSE_STRIDE:
        raise ValueError('Dense L0 count program did not select stride 256')
    old_pack = dense.ops[0]
    old = replace(dense, ops=(replace(old_pack, attrs=dict(old_pack.attrs, gap=2048)), *dense.ops[1:]))
    cases = {}
    for stride, program in ((2048, old), (DENSE_STRIDE, dense)):
        backend = StreamingCountBackend(SLOTS)
        lower(program, weights, backend)
        data = backend.stats()
        cases[str(stride)] = dict(mul_cc=data['counts']['mul_cc'], rotations=data['counts']['rot'],
                                  direct_keys=len({s % SLOTS for s in data['rot_steps']} - {0}),
                                  nodes=data['ops_total'])
        del backend
        gc.collect()
    reduction = {key: cases['2048'][key]/cases['256'][key] for key in cases['2048']}
    gate = all(reduction[k] >= value for k, value in dict(mul_cc=10, rotations=10, direct_keys=12, nodes=4.5).items())
    return dict(layouts=cases, reductions=reduction, passed=gate)


def _profile(args):
    from arranger.dsl.parser import parse
    from arranger.transformer_tensor import run

    manifest = read(args.model/'split_manifest.json')
    if (manifest['calibration_split'], manifest['heldout_split'], manifest['confirm_sample_reads'],
            manifest['report_sample_reads']) != ('train[0:256]', 'train[256:512]', 0, 0):
        raise ValueError('Invalid BERT calibration/heldout partition')
    bound = _all_weights(args.model)
    counts = _counts(bound[0][ARM_ATTN])
    write(args.output/'layout-counts.json', counts)
    if not counts['passed']:
        raise ValueError(f"Dense L0 operation reductions missed the gate: {counts['reductions']}")
    ranges = [{arm: {} for arm in BLOCKS} for _ in bound]
    programs = {arm: parse(_source(arm)) for arm in BLOCKS}
    inputs = args.output/'exact-inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    for split, short, depth in (('calibration', 'cal', 12), ('heldout', 'held', 2)):
        samples = _data(args.model, split)
        saved = {(arm, layer): np.lib.format.open_memmap(
            inputs/f'{short}_{_label(arm, layer)}.npy', mode='w+', dtype=np.float64,
            shape=(256, LENGTH, WIDTH)) for arm in BLOCKS for layer in LAYERS}
        with ExitStack() as files:
            projected = {(name, layer): files.enter_context((inputs/f'{short}_{name}_l{layer}.npy').open('wb'))
                         for name in ('q', 'k', 'v', 'ctx') for layer in LAYERS}
            for stream in projected.values():
                np.lib.format.write_array_header_1_0(
                    stream, dict(descr=np.dtype(np.float64).str, fortran_order=False, shape=(256, LENGTH, WIDTH)))

            def save_projection(op, value):
                name = {'q': 'q', 'k': 'k', 'v': 'v', 'a': 'ctx'}.get(op.outputs[0])
                if name is not None:
                    np.asarray(value, dtype=np.float64).tofile(projected[name, layer])

            for index in range(0, 256, 4):
                section = slice(index, index+4)
                state, mask = samples['x'][section], samples['mask'][section]
                for layer in range(depth):
                    for arm in BLOCKS:
                        if layer in LAYERS:
                            saved[arm, layer][section] = state
                        inputs_arm = dict(x=state, mask=mask) if arm == ARM_ATTN else dict(x=state)
                        state = run(programs[arm], bound[layer][arm], inputs_arm, act_mode='exact',
                                    observer=_ranges(ranges[layer][arm]) if split == 'calibration' else None,
                                    step_observer=save_projection if arm == ARM_ATTN and layer in LAYERS else None)
        for array in saved.values():
            array.flush()
        del saved, array, samples
    for layer in LAYERS:
        for arm in BLOCKS:
            path = _weights_path(args.output, arm, layer)
            path.parent.mkdir(exist_ok=True)
            np.savez(path, **bound[layer][arm])
    for arm, instances in INSTANCES.items():
        for name, layer, shard in instances:
            np.savez(_weights_path(args.output, arm, name), **_module_weights(arm, bound[layer], shard))
    write(args.output/'layer12-profile.json', ranges)
    return dict(layers=12, samples=256, counts=counts)


def _attention_parameters(ranges, *, adaptive):
    lo, hi = ranges['exp']
    span = hi-lo
    steps = max(2, math.ceil(math.log2(max(span / 4.0, 1.0)))) if adaptive else 2
    scale = 2.0**-steps
    return dict(steps=steps, shift=hi, exp_degree=7 if steps >= 3 else 11,
                exp_domain=((-1.25*span)*scale, (.25*span)*scale),
                inv_degree=15 if adaptive else 31, final_degree=15 if adaptive else 31,
                norm_fields=_norm_fields(*ranges['rsqrt'], adaptive=adaptive))


def _finish_attention(parameters, ranges):
    inv_lo, inv_hi = ranges['inv']
    scale = 1.4*inv_hi
    def margin(key):
        lo, hi = ranges[key]
        return .65*lo, 1.4*hi
    return dict(parameters, inv_scale=scale, inv_domain=(.65*inv_lo/scale, 1.),
                step_domain=margin('step_inv'), final_domain=margin('final_inv'))


def _ffn_parameters(ranges, *, adaptive):
    lo, hi = ranges['act']
    margin = .25*(hi-lo)
    domain = lo-margin, hi+margin
    width = domain[1]-domain[0]
    degree = 63 if not adaptive or width <= 45 else 127 if width <= 120 else 255
    return dict(gelu_domain=domain, gelu_degree=degree,
                norm_fields=_norm_fields(*ranges['rsqrt'], adaptive=adaptive))


def _fit_pair(args, *, adaptive, bound=None):
    from arranger.dsl.parser import parse
    from arranger.transformer_tensor import run

    profiles = read(args.output/'layer12-profile.json')
    samples = _data(args.model, 'calibration')
    layer_ids = tuple(range(12)) if adaptive else LAYERS
    parameters = {i: _attention_parameters(profiles[i][ARM_ATTN], adaptive=adaptive) for i in layer_ids}
    ranges = {i: {} for i in layer_ids}
    programs = {i: parse(_source(ARM_ATTN, **parameters[i])) for i in layer_ids}
    exact_ffn = parse(_source(ARM_FFN))
    for layer in layer_ids:
        if not adaptive:
            with np.load(_weights_path(args.output, ARM_ATTN, layer), allow_pickle=False) as archive:
                target = {key: archive[key] for key in archive.files}
            x = _cached_input(args.output, 'cal', ARM_ATTN, layer)
            for index in range(0, 256, 4):
                section = slice(index, index+4)
                run(programs[layer], target, dict(x=x[section], mask=samples['mask'][section]),
                    act_mode='exact', observer=_ranges(ranges[layer]))
    if adaptive:
        for index in range(0, 256, 4):
            section = slice(index, index+4)
            state, mask = samples['x'][section], samples['mask'][section]
            for layer in layer_ids:
                after = run(programs[layer], bound[layer][ARM_ATTN], dict(x=state, mask=mask),
                            act_mode='exact', observer=_ranges(ranges[layer]))
                state = run(exact_ffn, bound[layer][ARM_FFN], dict(x=after), act_mode='exact')
    return [{ARM_ATTN: _source(ARM_ATTN, **_finish_attention(parameters[i], ranges[i])),
             ARM_FFN: _source(ARM_FFN, **_ffn_parameters(profiles[i][ARM_FFN], adaptive=adaptive))}
            for i in layer_ids]


def _cached_input(output, split, arm, layer):
    return np.load(output/'exact-inputs'/f'{split}_{_label(arm, layer)}.npy',
                   mmap_mode='r', allow_pickle=False)


def _freeze(source):
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table

    normalized = print_program(parse(source))
    program = parse(normalized)
    return normalized, program, frozen_table(program)


def _layer_calibration(args):
    sources = _fit_pair(args, adaptive=False)
    profiles = read(args.output/'layer12-profile.json')
    for layer in LAYERS:
        for arm in BLOCKS:
            source, _, table = _freeze(sources[layer][arm])
            _program_path(args.output, arm, layer).write_text(source)
            write(_frozen_path(args.output, arm, layer), table)
    for arm, instances in INSTANCES.items():
        for name, layer, _ in instances:
            source, _, table = _freeze(_module_source(arm, sources[layer], gelu_range=profiles[layer][ARM_FFN]['act']))
            _program_path(args.output, arm, name).write_text(source)
            write(_frozen_path(args.output, arm, name), table)
    return dict(arms=list(ARMS), layers=list(LAYERS), calibration_samples=256)


def _frozen_forward(program, weights, inputs, table, violations):
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.transformer_tensor import run

    frozen = _table_evaluator(table)
    def apply(op, role, value, attrs, mask):
        selected = value if mask is None else value[mask]
        lo, hi = attrs['domain']
        violations[role] += int(np.count_nonzero((selected < lo) | (selected > hi)))
        return frozen(op, role, value, attrs, mask)

    return run(program, weights, inputs, point_evaluator=apply, act_mode='program')


def _l2(actual, expected):
    return float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected), 1e-12))


def _distribution(rows):
    return dict(median=float(np.median(rows)), max=float(np.max(rows)))


def _chain(args):
    import torch
    from transformers import AutoModelForSequenceClassification
    from arranger.transformer_tensor import run

    bound = _all_weights(args.model)
    sources = _fit_pair(args, adaptive=True, bound=bound)
    frozen = [{arm: _freeze(layer[arm])[1:] for arm in BLOCKS} for layer in sources]
    write(args.output/'chain12-frozen.json', [
        {arm: dict(source=source[arm], approximations=bundle[arm][1]) for arm in BLOCKS}
        for source, bundle in zip(sources, frozen, strict=True)])
    sample = _data(args.model, 'heldout')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model/'hf', local_files_only=True, attn_implementation='eager').eval()
    top1 = exact_correct = approx_correct = 0
    errors = []
    layer_errors = [[] for _ in bound]
    violations = Counter()
    batch_size = 2
    with torch.inference_mode():
        for index in range(0, 256, batch_size):
            section = slice(index, index+batch_size)
            state = exact = sample['x'][section]
            mask = sample['mask'][section]
            for layer in range(12):
                for arm in BLOCKS:
                    program, table = frozen[layer][arm]
                    approx_inputs = dict(x=state, mask=mask) if arm == ARM_ATTN else dict(x=state)
                    state = _frozen_forward(program, bound[layer][arm], approx_inputs, table, violations)
                    exact_inputs = dict(x=exact, mask=mask) if arm == ARM_ATTN else dict(x=exact)
                    exact = run(program, bound[layer][arm], exact_inputs, act_mode='exact')
                layer_errors[layer].extend(_l2(x, y) for x, y in zip(state, exact, strict=True))
            if 'input_ids' in sample:
                oracle = model(input_ids=torch.as_tensor(sample['input_ids'][section], dtype=torch.long),
                               attention_mask=torch.as_tensor(mask, dtype=torch.long)).logits
            else:
                embedded = torch.as_tensor(sample['x'][section], dtype=torch.float32)
                valid = torch.as_tensor(mask, dtype=torch.bool)[:, None, None, :]
                extended = torch.zeros(valid.shape, dtype=embedded.dtype).masked_fill(
                    ~valid, torch.finfo(embedded.dtype).min)
                encoded = model.bert.encoder(embedded, attention_mask=extended).last_hidden_state
                oracle = model.classifier(model.bert.pooler(encoded))
            guessed = model.classifier(model.bert.pooler(torch.as_tensor(state, dtype=torch.float32)))
            labels, a, b = sample['labels'][section], guessed.numpy(), oracle.numpy()
            ap, bp = a.argmax(axis=-1), b.argmax(axis=-1)
            top1 += int(np.count_nonzero(ap == bp))
            exact_correct += int(np.count_nonzero(bp == labels))
            approx_correct += int(np.count_nonzero(ap == labels))
            errors.extend(_l2(x, y) for x, y in zip(a, b, strict=True))
    report = dict(samples=256, batch_size=batch_size, top1_match=top1, exact_accuracy=exact_correct/256,
                  approx_accuracy=approx_correct/256, logit_relative_l2=_distribution(errors),
                  layer_relative_l2=[_distribution(row) for row in layer_errors], violations=dict(violations),
                  total_violations=sum(violations.values()))
    write(args.output/'chain12-quality.json', report)
    if top1 < 251 or exact_correct/256 - approx_correct/256 > .01 or np.median(errors) > .01:
        raise ValueError('BERT-base full 12-layer approximation missed the heldout accuracy gate')
    return report


def _rep4(mask):
    lengths = mask.sum(axis=1).astype(int)
    ordered = np.sort(lengths)
    result = []
    for tag, fraction in zip(REP4_TAGS, (.10, .35, .65, .95), strict=True):
        tokens = int(ordered[math.ceil(len(ordered)*fraction)-1])
        index = int(np.flatnonzero(lengths == tokens)[0])
        result.append(dict(tag=tag, position=index, tokens=tokens))
    if len({row['position'] for row in result}) != len(REP4_TAGS):
        raise ValueError('REP4 percentiles did not yield four distinct samples')
    return result


def _module_inputs(output, split, arm, layer, masks):
    def projected(name):
        return np.load(output/'exact-inputs'/f'{split}_{name}_l{layer}.npy',
                       mmap_mode='r', allow_pickle=False)

    if arm == ARM_CORE_ATTN:
        return {**{name: projected(name) for name in ('q', 'k', 'v')}, 'mask': masks}
    if arm == ARM_O_LN1:
        return dict(ctx=projected('ctx'), res=_cached_input(output, split, ARM_ATTN, layer))
    return dict(x=_cached_input(output, split, ARM_FFN, layer))


def _heldout(args):
    from arranger.dsl.parser import parse
    from arranger.transformer_tensor import run

    output = args.output
    masks = _data(args.model, 'heldout')['mask']
    reps = _rep4(masks)
    selected = [r['position'] for r in reps]
    write(output/'rep4_manifest.json', reps)
    refs = output/'refs'
    refs.mkdir(exist_ok=True)
    np.save(refs/'rep4_mask.npy', masks[selected], allow_pickle=False)
    bounds = {ARM_ATTN: (.002, .0035, 5), ARM_FFN: (.005, .007, 2),
              ARM_CORE_ATTN: (.005, .006, 4), ARM_O_LN1: (.0005, .001, 1),
              ARM_FFN256: (.005, .007, 1)}
    tasks = [(arm, layer, layer) for layer in LAYERS for arm in BLOCKS]
    tasks.extend((arm, name, layer) for arm, instances in INSTANCES.items() for name, layer, _ in instances)
    summaries = {}
    batch_size = 2
    for arm, name, layer in tasks:
        program = parse(_program_path(output, arm, name).read_text())
        table = read(_frozen_path(output, arm, name))
        with np.load(_weights_path(output, arm, name), allow_pickle=False) as archive:
            weights = {key: archive[key] for key in archive.files}
        if arm in ARMS:
            arrays = _module_inputs(output, 'held', arm, layer, masks)
        else:
            arrays = dict(x=_cached_input(output, 'held', arm, layer))
            if arm == ARM_ATTN:
                arrays['mask'] = masks
        metrics = dict(all=[], active=[])
        violations = Counter()
        exact_rows, approx_rows = {}, {}
        for start in range(0, 256, batch_size):
            section = slice(start, start+batch_size)
            inputs = {key: array[section] for key, array in arrays.items()}
            exact = run(program, weights, inputs, act_mode='exact')
            approx = _frozen_forward(program, weights, inputs, table, violations)
            for i, (a, e, m) in enumerate(zip(approx, exact, masks[section], strict=True), start):
                valid = m.astype(bool)
                metrics['all'].append(_l2(a, e))
                metrics['active'].append(_l2(a[valid], e[valid]))
                if i in selected and arm in ARMS:
                    exact_rows[i], approx_rows[i] = e.copy(), a.copy()
        stem = _label(arm, name)
        if arm in ARMS:
            for key, array in arrays.items():
                np.save(refs/f'{stem}_{key}.npy', array[selected], allow_pickle=False)
            np.save(refs/f'{stem}_exact.npy', np.stack([exact_rows[i] for i in selected]), allow_pickle=False)
            np.save(refs/f'{stem}_approx.npy', np.stack([approx_rows[i] for i in selected]), allow_pickle=False)
        values = {key: _distribution(rows) for key, rows in metrics.items()}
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


def _fixture(inputs, expected):
    return dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                inputs=[dict(name=f'input_{i}', values=row.tolist()) for i, row in enumerate(inputs)],
                expected_outputs=[dict(name=f'output_{i}', values=row.tolist()) for i, row in enumerate(expected)])


def _replay(tape, packed, target):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace

    rows = {}
    target.mkdir(parents=True, exist_ok=True)
    for tag, (inputs, expected) in zip(REP4_TAGS, packed, strict=True):
        actual, peaks = _replay_trace(tape, inputs)
        delta = np.abs(actual-expected)
        rows[tag] = dict(max_abs_error=float(delta.max()), max_boot_peak=max(peaks.values()),
                         sites_over_0p90=sum(p > .9 for p in peaks.values()),
                         sites_over_1p00=sum(p > 1. for p in peaks.values()), sites=len(peaks),
                         math_pass=bool(np.all(delta <= 1e-12+1e-12*np.abs(expected))))
        write(target/f'{tag}.json', _fixture(inputs, expected))
    return rows


def _emit(args, arm):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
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
                        '--rotation-policy', 'hybrid', '--rotation-min-uses', '8'],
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
            and 0 < ops['encode'] <= 4700):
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
    commands = {'profile12': _profile, 'chain12': _chain, 'calibrate_l01': _layer_calibration,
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
        raise ValueError('R26a Mac components require Darwin and the locked single-thread environment')
    args.output.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-B', '-m', 'arranger.experiments.r26a_bert_base_t128_eval',
               '_worker', '--model', str(args.model), '--output', str(args.output)]
    components = {}
    for component in COMPONENTS:
        print(f'{component} starting', flush=True)
        result = components[component] = run_component(args.output, command, component)
        print(f"{component} {result['status']} RSS {result['guard_peak_rss_bytes']/2**30:.3f} GiB", flush=True)
        if result['status'] != 'complete':
            break
    passed = len(components) == len(COMPONENTS) and all(x['status'] == 'complete' for x in components.values())
    summary = dict(status='R26A_MAC_PASS' if passed else 'R26A_MAC_BLOCKED', components=components,
                   confirm_sample_reads=0, report_sample_reads=0, formal_security='NOT_MET')
    if passed:
        stage = args.output/'stage'
        stage.mkdir()
        for arm in ARMS:
            shutil.copytree(args.output/'staged'/arm, stage/arm)
        for name in ('refs', 'weights'):
            shutil.copytree(args.output/name, stage/name)
        for name in ('rep4_manifest.json', 'chain12-quality.json'):
            shutil.copy2(args.output/name, stage/name)
        write(stage/'selection.json', dict(status='R26A_MAC_PASS', arms={arm: components[arm]['metrics'] for arm in ARMS}))
    write(args.output/'mac-summary.json', summary)
    print(summary['status'], flush=True)
    return 0 if passed else 1


def stage_verdict(arms, selection):
    if set(arms) != set(ARMS) or set(selection) != set(ARMS):
        raise ValueError('Three independently verified R26a arms are required')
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
        gates[arm] = dict(template=min(speedups.values()) >= 2.5, cosine=min_cosine >= cosine,
                          l2=all(r['median'] <= med_l2 and r['max'] <= max_l2 for r in ratios.values()),
                          imaginary=imag_rel <= .001 and imag_abs <= .01,
                          online=max(medians.values()) <= LIMITS[arm][3], memory=peak <= LIMITS[arm][4]*2**30)
    complete = all(all(row.values()) for row in gates.values())
    composition = {ARM_CORE_ATTN: 1, ARM_O_LN1: 4, ARM_FFN256: 12}
    return dict(status='R26A_A800_COMPLETE' if complete else 'R26A_A800_COMPLETE_PARTIAL',
                samples=samples, native_boots=native, zero_compile_rebindings=4, original_tolerance_passed_count=original,
                formal_security='NOT_MET', gates=gates, summaries=summaries,
                comparison=dict(
                    r26a=dict(online_ms=sum(summaries[arm]['online_median_ms'][_template_instance(arm)] * count
                                           for arm, count in composition.items()),
                              native_boots=sum(summaries[arm]['boot_count'] * count for arm, count in composition.items()),
                              scope='single-layer estimate: CoreAttn + 4 O/Res/LN1 + 12 FFN256; '
                                    'three O/Res/LN1 timings bound QKV and their extra Boots cover Res/LN2'),
                    benchmark_v6=dict(single_layer_s=6.304, full_12layer_s=76.417, boots_per_layer=23,
                                      max_abs_single=37.94, max_abs_full=27322, original_tolerance='FAIL'),
                    benchmark_packed=dict(single_layer_s=5.391, full_12layer_s=64.858, boots_per_layer=23,
                                          max_abs_single=61.54, max_abs_full=28789.56, original_tolerance='FAIL'),
                    cerium=dict(single_layer_s=6.059, full_12layer_s=None)))


def _selection(stage):
    selection = read(stage/'selection.json')
    if selection['status'] != 'R26A_MAC_PASS' or set(selection['arms']) != set(ARMS):
        raise ValueError('R26A_MAC_PASS with three arms is required')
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


def _score_slots(fixture, decoded, exact, mask):
    from arranger.kernels.layout import MultiTokenLayout, unpack_sequence

    expected_names = tuple(f'output_{i}' for i in range(3))
    if (decoded['slots_per_output'] != SLOTS or tuple(r['name'] for r in decoded['outputs']) != expected_names
            or tuple(r['name'] for r in fixture['expected_outputs']) != expected_names):
        raise ValueError('Invalid dense BERT output interface')
    approx = np.asarray([row['values'] for row in fixture['expected_outputs']])
    real = np.asarray([row['real'] for row in decoded['outputs']])
    imag = np.asarray([row['imaginary'] for row in decoded['outputs']])
    if any(x.shape != (3, SLOTS) or not np.isfinite(x).all() for x in (approx, real, imag)):
        raise ValueError('Invalid dense BERT CKKS values')
    layout = MultiTokenLayout(SLOTS, LENGTH, WIDTH, DENSE_STRIDE)
    hidden = unpack_sequence(real, layout)
    reference = unpack_sequence(approx, layout)
    delta = np.abs(real-approx)
    max_imag = float(np.abs(imag).max())
    error_real = float((delta/(1e-5+1e-4*np.abs(approx))).max())
    error_imag = max_imag/1e-5
    result = dict(max_abs_real=float(delta.max()), max_abs_imag=max_imag,
                  rel_max_imag=max_imag/max(float(np.abs(approx).max()), 1e-12),
                  J_real=error_real, J_imag=error_imag,
                  original_tolerance_passed=max(error_real, error_imag) <= 1.)
    for name, value in (('approx', reference), ('exact', exact)):
        for scope, a, b in (('all', hidden, value), ('active', hidden[mask], value[mask])):
            flat, expected = a.ravel(), b.ravel()
            result[f'{name}_{scope}_relative_l2'] = _l2(flat, expected)
            result[f'{name}_{scope}_cosine'] = float(np.dot(flat, expected)/(np.linalg.norm(flat)*np.linalg.norm(expected)))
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
    return dict(_score_slots(fixture, read(directory/'decoded.json'), exact, mask), **_runtime_metrics(report, operators))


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
    device = os.environ.get('SLURM_STEP_GPUS') or os.environ.get('SLURM_JOB_GPUS')
    if not device or ',' in device:
        raise ValueError('Expected a single allocated GPU device')
    gpu = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=name,uuid',
                                   '--format=csv,noheader'], text=True).strip()
    name, uuid = (item.strip() for item in gpu.split(','))
    if 'A800' not in name:
        raise ValueError(f'Allocated GPU is {name}')
    return job, nodes, device, uuid


def _settle(device):
    from time import sleep

    for _ in range(12):
        query = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=utilization.gpu,memory.free',
                                         '--format=csv,noheader,nounits'], text=True)
        util, free = map(int, query.split(','))
        if util <= 5 and free >= 40960:
            return
        sleep(5)
    raise ValueError('Allocated A800 failed to settle')


def _run_device(args, stage, arm, name, package, target, compiled, expected):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    path, bundle, plan, _, native, compilation = compiled
    write(target/'compilation.json', compilation)
    destinations = [target/tag for tag in REP4_TAGS]
    for tag, directory in zip(REP4_TAGS, destinations, strict=True):
        write(directory/'fixture.json', _bound_fixture(stage, arm, name, tag, plan))
    command = [str(args.runner), str(path), str(package/'config/operator-spec.json'), '--bundle', str(bundle),
               '--s2c-profile', BOOT_PROFILE, '--rotation-limit', str(expected['graph'][4])]
    for flag, name in (('--fixtures','fixture.json'), ('--reports','report.json'),
                       ('--decodeds','decoded.json'), ('--traces','runtime-trace.csv')):
        command.extend((flag, ','.join(str(d/name) for d in destinations)))
    session = target/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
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
    result = dict(status='R26A_A800_BLOCKED', job=job, node=node, gpu_uuid=uuid, arms={}, profile=BOOT_PROFILE,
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
                result['arms'][arm][name] = _run_device(args, stage, arm, name, package, target, compiled, selection[arm])
        result.update(stage_verdict(result['arms'], selection))
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)
    print(result['status'])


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
    if any(verdict[key] != recorded[key] for key in verdict) or verdict['samples'] != 28:
        raise ValueError('Independent R26a verdict differs')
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

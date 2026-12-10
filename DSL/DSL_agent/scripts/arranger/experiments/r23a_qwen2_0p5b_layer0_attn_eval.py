"""Calibrate and evaluate the real Qwen2-0.5B first attention block."""

import argparse
from collections import Counter
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r22c_qwen2_fused_closeout_eval as previous
from arranger.experiments.r19a_s2c_gpu_eval import read, write, _replay_trace, _trace_instructions
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges, _chunks, _relative, _stats
from arranger.experiments.r22b_qwen2_full_e2e_eval import _domains, _runtime_metrics
from arranger.kernels.layout import MultiTokenLayout, pack_sequence, unpack_sequence
from arranger.paths import RESULTS_DIR


MODEL = 'qwen2_0p5b_layer0_attn'
LENGTH, WIDTH, SLOTS = 32, 896, 32768
OUT_LAYOUT = MultiTokenLayout(SLOTS, LENGTH, WIDTH, 2048)
OUTPUT_NAMES = ('output_0', 'output_1')
VALID_SLOTS = np.zeros((len(OUTPUT_NAMES), SLOTS), dtype=bool)
for slot_group in range(len(OUTPUT_NAMES)):
    VALID_SLOTS[slot_group, OUT_LAYOUT.slot_indices(slot_group)] = True
VALID_SLOTS.flags.writeable = False
LAYER = 'original.model.layers.0'
ATTN = LAYER+'.self_attn'
WEIGHTS = {
    LAYER+'.input_layernorm.weight': (896,),
    ATTN+'.q_proj.weight': (896,896), ATTN+'.q_proj.bias': (896,),
    ATTN+'.k_proj.weight': (128,896), ATTN+'.k_proj.bias': (128,),
    ATTN+'.v_proj.weight': (128,896), ATTN+'.v_proj.bias': (128,),
    ATTN+'.o_proj.weight': (896,896),
    'u4.public.n32': (1,32,896), 'u4.public.n37': (1,32,896),
    'u4.public.n39': (1,32,128), 'u4.public.n44': (1,32,128),
}
ARM_HYBRID8 = 'qwen05b-l0-attn-q50-hybrid8'
ARM_HYBRID4 = 'qwen05b-l0-attn-q50-hybrid4'
ARMS = (ARM_HYBRID8, ARM_HYBRID4)
VAL_TAGS = tuple(f'val_{i:02d}' for i in range(16))
REP4_POSITIONS = (14, 8, 0, 9)
REP4_TAGS = tuple(VAL_TAGS[i] for i in REP4_POSITIONS)
TAGS = {ARM_HYBRID8: VAL_TAGS, ARM_HYBRID4: REP4_TAGS}
GRAPH = {ARM_HYBRID8: (30,344,581,2574,63,250), ARM_HYBRID4: (30,344,581,1855,157,250)}
BOOT_COUNT = 30
COMPONENTS = ('calibrate', 'heldout', 'repack', *ARMS)
DATA_READS = dict(confirm_sample_reads=0, report_sample_reads=0)
MAC_PASS = 'R23A_MAC_PASS'


def validate_split(split):
    counts = dict(calibration=23, heldout=256, confirm=20, report=160)
    ids = split['sample_ids']
    if (split['version'] != 's4-qwen-original-block-training-v1' or split['seed'] != 20261024
            or len(ids) != 459 or len(set(ids)) != len(ids)):
        raise ValueError('Expected the locked 459-sample Qwen2-0.5B split')
    seen = set()
    for name, count in counts.items():
        indices = split[name]
        if (len(indices) != count or len(set(indices)) != count or seen.intersection(indices)
                or any(type(i) is not int or not 0 <= i < len(ids) for i in indices)):
            raise ValueError(f'Invalid or overlapping {name} indices')
        seen.update(indices)
    return split


def load_weights(path):
    weights = {}
    with np.load(path, allow_pickle=False) as archive:
        for key, shape in WEIGHTS.items():
            value = archive[key]
            if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'Invalid locked weight tensor {key}')
            value.flags.writeable = False
            weights[key] = value
    return weights


def _samples(model, name):
    count = {'calibration': 23, 'heldout': 256}[name]
    with np.load(model/'samples'/f'{name}.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ('inputs_embeds', 'attention_mask')}
    x, mask = arrays['inputs_embeds'], arrays['attention_mask']
    if (x.shape != (count, LENGTH, WIDTH) or not np.isfinite(x).all()
            or mask.shape != (count, LENGTH) or not np.isin(mask, (0, 1)).all()
            or not np.all(mask[:, 0] == 1)):
        raise ValueError(f'Invalid authorized {name} input or attention mask')
    return arrays


def _rope(width):
    index = tuple(head + (j+32)%64 for head in range(0, width, 64) for j in range(64))
    sign = (-1,)*32 + (1,)*32
    return index, sign*(width//64)


def _program(steps, shift=0.0, inv_scale=1.0, *, rsqrt_domain=(1e-5, 1.0), exp_domain=(-2.0, 2.0),
             inv_domain=(0.003, 1.0)):
    qi, qs = _rope(896)
    ki, ks = _rope(128)
    return parse(f"""@fhe.program(slots=16384, refresh='agent', placement='program-plan', l_max=5, boot_out_level=5)
def {MODEL}(inputs_embeds: Cipher[1,32,896], attention_mask: Mask[1,32]):
    x = pack(inputs_embeds, layout='token')
    am = pack(attention_mask, layout='flat')
    h = rmsnorm(x, w=W[{LAYER+'.input_layernorm.weight'!r}], eps=1e-06, rsqrt_method='remez', rsqrt_domain={rsqrt_domain}, rsqrt_deg=15, rsqrt_fit='relative')
    q = linear(h, w=W[{ATTN+'.q_proj.weight'!r}], b=W[{ATTN+'.q_proj.bias'!r}], algo='bsgs')
    q1 = mul(q, W['u4.public.n32'])
    q_rot = shuffle(q, index={qi}, sign={qs})
    q2 = mul(q_rot, W['u4.public.n37'])
    qq = add(q1, q2)
    k = linear(h, w=W[{ATTN+'.k_proj.weight'!r}], b=W[{ATTN+'.k_proj.bias'!r}], algo='bsgs')
    k1 = mul(k, W['u4.public.n39'])
    k_rot = shuffle(k, index={ki}, sign={ks})
    k2 = mul(k_rot, W['u4.public.n44'])
    kk = add(k1, k2)
    v = linear(h, w=W[{ATTN+'.v_proj.weight'!r}], b=W[{ATTN+'.v_proj.bias'!r}], algo='bsgs')
    sc = matmul(qq, kk, transpose_b=True, heads=14, kv_heads=2, scale=0.125)
    pr = softmax(sc, keep='causal', mask=am, shift={shift}, inv_scale={inv_scale}, steps={steps}, exp_method='cheb', exp_domain={exp_domain}, exp_deg=11, inv_method='remez', inv_domain={inv_domain}, inv_deg=31, inv_fit='relative', step_inv_method='remez', step_inv_domain=(0.012, 1.5), step_inv_deg=15, step_inv_fit='relative', final_inv_method='newton', final_inv_domain=(0.012, 1.5), final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative', row_scale='sqrt')
    at = matmul(pr, v, transpose_b=False, heads=14, kv_heads=2)
    o = linear(at, w=W[{ATTN+'.o_proj.weight'!r}], algo='bsgs')
    r = add(x, o)
    return r
""")


def _observe(program, weights, inputs):
    from arranger.transformer_tensor import run

    observer = _Ranges(program)
    for chunk in _chunks(inputs, 8):
        run(program, weights, chunk, observer=observer, act_mode='exact')
    return observer.rows


def _bounds(rows, suffix):
    row, = [value for name, value in rows.items() if name.endswith('::'+suffix)]
    return row['minimum'], row['maximum']


def _calibrate(args):
    from arranger.backends import CountBackend
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table
    from arranger.lower import lower

    validate_split(read(args.model/'model_info.json')['split'])
    weights = load_weights(args.weights)
    inputs = _samples(args.model, 'calibration')
    rows = _observe(_program(12), weights, inputs)
    v_lo, v_hi = _bounds(rows, 'rsqrt')
    exp_lo, exp_hi = _bounds(rows, 'exp')
    s_lo, s_hi = exp_lo*4096, exp_hi*4096
    span = s_hi-s_lo
    steps = max(2, math.ceil(math.log2(max(1.25*span/5.5, 1.0))))
    trials = []
    while True:
        rows = _observe(_program(steps, s_hi), weights, inputs)
        row_min, row_max = _bounds(rows, 'inv')
        inv_scale = row_max*1.5
        inv_lo = row_min/1.5/inv_scale
        trials.append(dict(steps=steps, row_min=row_min, row_max=row_max, inv_lo=inv_lo))
        if inv_lo >= .003:
            break
        steps += 1
    scale = 2.0**-steps
    program = _program(steps, s_hi, inv_scale, rsqrt_domain=(v_lo/1.5, v_hi*1.5),
                       exp_domain=((s_lo-.25*span-s_hi)*scale, (s_hi+.25*span-s_hi)*scale),
                       inv_domain=(inv_lo, 1.0))
    program = parse(print_program(program))
    source = print_program(program)
    table = frozen_table(program)
    (args.output/'calibrated.ptdsl').write_text(source)
    write(args.output/'frozen-approximations.json', table)
    attrs, = [op.attrs for op in program.ops if op.kind == 'softmax']
    result = dict(calibration_samples=len(inputs['inputs_embeds']), nonlinear_points=len(_domains(program)),
                  steps=steps, row_scale=attrs['row_scale'], score_range=[s_lo,s_hi], variance_range=[v_lo,v_hi],
                  trials=trials, weight_tensors=len(weights), weights_bytes=sum(v.nbytes for v in weights.values()))
    result['gates'] = dict(calibration=result['calibration_samples'] == 23 and result['nonlinear_points'] == 13
                          and steps == 10 and result['row_scale'] == 'sqrt')
    if result['gates']['calibration']:
        counter = CountBackend(program.header.slots, boot_out_level=program.header.boot_out_level)
        lower(program, weights, counter, frozen_approximations=table)
        result['token_baseline'] = counter.stats()
    return result


def _frozen(output):
    return (parse((output/'calibrated.ptdsl').read_text()), read(output/'frozen-approximations.json'))


def _relative_hidden(actual, reference, active):
    return dict(all=_relative(actual-reference, reference),
                active=_relative((actual-reference)[active], reference[active]))


def _heldout(args):
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.transformer_tensor import run

    split = validate_split(read(args.model/'model_info.json')['split'])
    weights = load_weights(args.weights)
    inputs = _samples(args.model, 'heldout')
    program, table = _frozen(args.output)
    domains = _domains(program)
    observer = _Ranges(program, domains)
    evaluator = _table_evaluator(table)
    scores, exact16, approx16 = [], [], []
    for chunk in _chunks(inputs, 8):
        exact = run(program, weights, chunk, act_mode='exact')
        approx = run(program, weights, chunk, observer=observer, point_evaluator=evaluator)
        for e, a, mask in zip(exact, approx, chunk['attention_mask'], strict=True):
            position = len(scores)
            active = mask.astype(bool)
            scores.append(dict(position=position, split_index=split['heldout'][position],
                               tokens=int(mask.sum()), active_tokens=np.flatnonzero(active).tolist(),
                               **_relative_hidden(a, e, active)))
            if position < len(VAL_TAGS):
                exact16.append(e)
                approx16.append(a)
    if len(scores) != 256 or tuple(scores[i]['tokens'] for i in REP4_POSITIONS) != (4,12,25,32):
        raise ValueError('Held-out count or the frozen representative length strata changed')
    quality = dict(samples=len(scores), points=observer.rows,
                   violations=sum(row['out_of_domain'] for row in observer.rows.values()),
                   all_tokens=_stats([row['all'] for row in scores]),
                   active_tokens=_stats([row['active'] for row in scores]))
    quality['gates'] = dict(domains=len(domains) == 13 and observer.rows.keys() == domains.keys()
                            and quality['violations'] == 0,
                            error=all(quality[key]['median'] <= 1e-4 and quality[key]['max'] <= 5e-4
                                      for key in ('all_tokens','active_tokens')))
    write(args.output/'val16_manifest.json', scores[:len(VAL_TAGS)])
    np.save(args.output/'exact_outputs_val16.npy', np.stack(exact16), allow_pickle=False)
    np.save(args.output/'approx_outputs_val16.npy', np.stack(approx16), allow_pickle=False)
    write(args.output/'plaintext-quality.json', quality)
    return quality


def _repack(args):
    from arranger.export.gpu import repack_program

    output = args.output
    program, table = _frozen(output)
    inputs = _samples(args.model, 'calibration')
    started = perf_counter()
    package = repack_program(print_program(program), load_weights(args.weights), table, output/'export',
                             scale_mode='s2c_q50p25', token_layout='multi_token', boot_atten_mode='xavg_sens',
                             boot_range_cap=.36, atten_noise_weight=.05, latency_model='profile',
                             calibration_inputs=inputs)
    plan = read(package/'config/refresh_plan.json')
    boot_count = plan['boots']
    sum_m = boot_count+sum(v-1 for v in plan['boot_atten_factors'].values())
    program = parse((package/'program.ptdsl').read_text())
    pack, = [op for op in program.ops if op.kind == 'pack' and op.inputs == ('inputs_embeds',)]
    weights, = (package.parent/'weights').glob('*.npz')
    layout, gap = pack.attrs['layout'], pack.attrs['gap']
    return dict(package=str(package.relative_to(output)), weights=str(weights.relative_to(output)),
                boots=boot_count, sumM=sum_m, layout=layout, gap=gap, calibration_samples=23,
                repack_wall_s=perf_counter()-started, gates={'packing': (boot_count,sum_m,layout,gap)
                                                                      == (30,250,'multi_token',1)})


def _quantize_trace(tape):
    from arranger.export.poseidon_gpu_boot import _canonical_plaintext_roundtrip

    # Each payload is replaced after the ideal runs to keep only one copy of the constant tape.
    constants = tape[1]
    worst = dict(constant=None, max_abs=0.0)
    for name, value in constants.items():
        if isinstance(value, np.ndarray):
            if value.shape != (SLOTS,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid MLIR plaintext {name}')
            decoded = _canonical_plaintext_roundtrip(value, 2**28)
            error = float(np.max(np.abs(decoded-value)))
            constants[name] = decoded.real.copy()
        else:
            rounded = math.copysign(math.floor(abs(value)*2**28+.5), value)/2**28
            error = abs(rounded-value)
            constants[name] = rounded
        if error > worst['max_abs']:
            worst = dict(constant=name, max_abs=error)
    return dict(scale_bits=28, constants=len(constants), worst=worst)


def _emit_arm(args):
    from arranger.lower import pack_inputs

    arm, output = args.component, args.output
    exported = read(output/'repack.json')
    package = output/exported['package']
    directory = output/'staged'/arm
    directory.mkdir(parents=True)
    trace = directory/'trace'
    argv = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(output/exported['weights']),
            '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels',
            '--rotation-policy', 'hybrid', '--rotation-min-uses', '8' if arm == ARM_HYBRID8 else '4']
    start = perf_counter()
    with (directory/'emit.log').open('x') as log:
        subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT)
    emit_s = perf_counter()-start
    tape = _trace_instructions(trace/'trace_model.mlir.gz')
    boots = read(trace/'agent_boot_trace.json')
    sites = {int(row['agent_node']) for row in boots}
    ops = Counter(row[1] for row in tape[0])
    keys = read(trace/'trace_rotation_summary.json')['distinct_offsets']
    graph = (len(sites), ops['mulcc'], ops['rescalec'], ops['rotatec'], keys,
             sum(row.get('atten_factor', 1) for row in boots))
    result = dict(graph=graph, expected_graph=GRAPH[arm], encodes=ops['encode'], mulcp=ops['mulcp'],
                  output_ciphertexts=len(tape[2]), emit_wall_s=emit_s, samples={},
                  gates={'graph': graph == GRAPH[arm] and BOOT_COUNT == len(boots) == ops['bootstrapc']
                                  and len(tape[2]) == len(OUTPUT_NAMES)
                                  and (ops['encode'],ops['mulcp']) == (5937,11961)})
    if not result['gates']['graph']:
        return result

    inputs = _samples(args.model, 'heldout')
    refs = np.load(output/'approx_outputs_val16.npy', mmap_mode='r', allow_pickle=False)
    program = parse((package/'program.ptdsl').read_text())
    fixtures = directory/'samples'
    fixtures.mkdir()
    reps = {}
    for tag in TAGS[arm]:
        i = VAL_TAGS.index(tag)
        packed = [row[0] for row in pack_inputs(program, [inputs[p.name][i:i+1] for p in program.params])]
        if len(packed) != 3 or any(row.shape != (SLOTS,) for row in packed):
            raise ValueError(f'{tag}: expected three input ciphertexts')
        expected = np.stack(pack_sequence(refs[i], OUT_LAYOUT))
        ideal, peaks = _replay_trace(tape, packed)
        if ideal.shape != expected.shape or peaks.keys() != sites or not np.isfinite(ideal).all():
            raise ValueError(f'{tag}: ideal replay changed the output or Boot interface')
        error = np.abs(ideal-expected)
        result['samples'][tag] = dict(max_math_error=float(error.max()),
                                     math_pass=bool(np.all(error <= 1e-12+1e-12*np.abs(expected))),
                                     max_boot_peak=max(peaks.values()), sites_over_0p90=sum(v > .9 for v in peaks.values()),
                                     sites_over_1p00=sum(v > 1. for v in peaks.values()))
        write(fixtures/f'{tag}.json', dict(format_version=1, tolerances=dict(atol=1e-5,rtol=1e-4),
              inputs=[dict(name=f'input_{j}', values=row.tolist()) for j,row in enumerate(packed)],
              expected_outputs=[dict(name=name, values=row.tolist()) for name,row in zip(OUTPUT_NAMES,expected)]))
        if arm == ARM_HYBRID8 and tag in REP4_TAGS:
            reps[tag] = (packed, expected)
    if arm == ARM_HYBRID8:
        audit = _quantize_trace(tape)
        audit['encodes'] = ops['encode']
        audit['relative_l2'] = {tag: _relative(_replay_trace(tape, packed)[0]-expected, expected)
                                for tag,(packed,expected) in reps.items()}
        write(output/'sparse-encode-audit.json', audit)
        result['quantization'] = audit
        result['gates']['encoding'] = (audit['worst']['max_abs'] <= 5e-5 and len(reps) == 4
                                      and max(audit['relative_l2'].values()) <= 5e-3)
    rows = result['samples'].values()
    result['gates'].update(math=all(row['math_pass'] for row in rows),
                           peaks=all(row['max_boot_peak'] <= .55
                                     and row['sites_over_0p90'] == row['sites_over_1p00'] == 0 for row in rows))
    return result


def _worker(args):
    import resource

    result = dict(status='blocked')
    try:
        action = {'calibrate': _calibrate, 'heldout': _heldout, 'repack': _repack}.get(args.component, _emit_arm)
        result.update(action(args), status='complete')
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{args.component}.json', result)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    output = args.output
    command = [sys.executable, '-B', '-m', __spec__.name, 'mac', '--output', str(output),
               '--weights', str(args.weights), '--model', str(args.model)]
    report = dict(status='R23A_BLOCKED_MAC_GATE', components={}, **DATA_READS)
    try:
        for component in COMPONENTS:
            row = run_component(output, command, component)
            report['components'][component] = row
            if (row['status'] != 'complete' or row['exit_code'] or row['guard_peak_rss_bytes'] > 4*2**30
                    or not all(row['gates'].values())):
                report['blocked_component'] = component
                break
        else:
            stage = output/'staged'
            shutil.copytree(output/report['components']['repack']['package'], stage/'package')
            for name in ('val16_manifest.json','exact_outputs_val16.npy'):
                shutil.copy2(output/name, stage/name)
            write(stage/'selection.json', dict(status=MAC_PASS, package='package', mac=report['components']))
            stage.rename(output/'stage')
            report['status'] = MAC_PASS
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(output/'mac-summary.json', report)
        print(report['status'], report.get('blocked_component', ''), flush=True)
    return 0 if report['status'] == MAC_PASS else 1


def score_hidden(fixture, decoded, exact, sample):
    if (decoded['slots_per_output'] != SLOTS
            or tuple(row['name'] for row in decoded['outputs']) != OUTPUT_NAMES
            or tuple(row['name'] for row in fixture['expected_outputs']) != OUTPUT_NAMES):
        raise ValueError('Expected two 32768-slot hidden-state outputs')
    real = np.asarray([row['real'] for row in decoded['outputs']], dtype=np.float64)
    imag = np.asarray([row['imaginary'] for row in decoded['outputs']], dtype=np.float64)
    approx = np.asarray([row['values'] for row in fixture['expected_outputs']], dtype=np.float64)
    exact = np.asarray(exact)
    active = np.asarray(sample['active_tokens'])
    if (any(array.shape != (2,SLOTS) or not np.isfinite(array).all() for array in (real,imag,approx))
            or np.any(approx[~VALID_SLOTS] != 0) or exact.shape != (LENGTH,WIDTH) or not np.isfinite(exact).all()
            or active.shape != (sample['tokens'],) or not len(active) or active.dtype.kind not in 'iu'
            or np.any((active < 0) | (active >= LENGTH)) or len(set(active)) != len(active)):
        raise ValueError('Invalid hidden-state slots, references or active token indices')
    unpacked = unpack_sequence(np.where(VALID_SLOTS, real, 0.0), OUT_LAYOUT)
    approx_hidden = unpack_sequence(approx, OUT_LAYOUT)
    abs_real = np.abs(real-approx)
    abs_imag = np.abs(imag)
    peak = float(np.max(np.abs(approx)))
    if peak <= 0:
        raise ValueError('Hidden-state reference has zero amplitude')
    values = dict(max_abs_real=float(abs_real.max()), max_abs_imag=float(abs_imag.max()),
                  rel_max_imag=float(abs_imag.max()/peak), padding_max_real=float(np.max(np.abs(real[~VALID_SLOTS]))),
                  padding_max_imag=float(abs_imag[~VALID_SLOTS].max()))
    values['J_real'] = float(np.max(abs_real/(1e-5+1e-4*np.abs(approx))))
    values['J_imag'] = float(abs_imag.max()/1e-5)
    values['original_tolerance_passed'] = max(values['J_real'],values['J_imag']) <= 1.0
    for name, reference in (('approx',approx_hidden),('exact',exact)):
        errors = _relative_hidden(unpacked, reference, active)
        for region, arr, ref in (('all',unpacked,reference),('active',unpacked[active],reference[active])):
            a, b = arr.ravel(), ref.ravel()
            denom = np.linalg.norm(a)*np.linalg.norm(b)
            if not np.isfinite(denom) or denom <= 0:
                raise ValueError('Hidden-state cosine requires nonzero finite outputs')
            values[f'{region}_cosine_vs_{name}'] = float(np.dot(a,b)/denom)
            values[f'{region}_l2_vs_{name}'] = errors[region]
    return values


def stage_verdict(arms):
    if set(arms) != set(ARMS):
        raise ValueError('Both Qwen2-0.5B arms must complete')
    summaries, gates = {}, {}
    l2_fields = tuple(f'{region}_l2_vs_{ref}' for region in ('all','active') for ref in ('approx','exact'))
    cosine_fields = tuple(f'{region}_cosine_vs_{ref}' for region in ('all','active') for ref in ('approx','exact'))
    for arm in ARMS:
        record = arms[arm]
        runs = record['runs']
        keys = GRAPH[arm][4]
        if (set(runs) != set(TAGS[arm]) or record['compiled_boots'] != BOOT_COUNT
                or any(row['native_boot_instructions'] != BOOT_COUNT or row['host_boot_instructions'] != 0
                       or row['secret_key_assisted_refresh'] is not False or not row['boot_trace_passed']
                       or row['rotation_keys'] != keys for row in runs.values())):
            raise ValueError(f'{arm}: incomplete native Boot, sample or rotation evidence')
        rows = [runs[tag] for tag in TAGS[arm]]
        shared = {(row['shared_init_ms'], row['shared_setup_ms'], row['key_generation_ms']) for row in rows}
        if len(shared) != 1:
            raise ValueError(f'{arm} did not share initialization across all fixtures')
        init, setup, key_ms = next(iter(shared))
        wide = arm == ARM_HYBRID8
        summary = dict(samples=len(rows), native_boots=BOOT_COUNT*len(rows), rotation_keys=keys,
                       key_generation_ms=key_ms, shared_init_ms=init, shared_setup_ms=setup,
                       original_tolerance_passed_count=sum(row['original_tolerance_passed'] for row in rows),
                       online_execution_ms=_stats([row['online_execution_ms'] for row in (rows[1:] if wide else rows)]))
        summary.update({key: _stats([row[key] for row in rows]) for key in l2_fields})
        summary.update({key: min(row[key] for row in rows) for key in cosine_fields})
        summary.update({key: max(row[key] for row in rows) for key in
                        ('padding_max_real','padding_max_imag','max_abs_real','max_abs_imag',
                         'rel_max_imag','allocated_peak_bytes')})
        summaries[arm] = summary
        gates[arm] = dict(
            l2=all(summary[key]['median'] <= median and summary[key]['max'] <= peak for key, median, peak in
                   (('all_l2_vs_approx',.015,.03),('all_l2_vs_exact',.015,.03),('active_l2_vs_exact',.02,.035))),
            cosine=min(summary[key] for key in cosine_fields) >= .999,
            padding=max(summary['padding_max_real'],summary['padding_max_imag']) <= 1e-4,
            imaginary=max(summary['rel_max_imag'],summary['max_abs_imag']) <= 5e-4,
            online=summary['online_execution_ms']['median'] <= (7500 if wide else 7000)
            and (not wide or summary['online_execution_ms']['p95'] <= 8000),
            memory=summary['allocated_peak_bytes'] <= (52 if wide else 60)*2**30)
    h8,h4 = (summaries[arm] for arm in ARMS)
    gates[ARM_HYBRID8]['memory'] &= h8['allocated_peak_bytes'] < h4['allocated_peak_bytes']
    gates[ARM_HYBRID8]['keys'] = (h8['key_generation_ms'] < h4['key_generation_ms']
                                  and h8['rotation_keys'] < h4['rotation_keys'])
    gates[ARM_HYBRID4]['online'] &= h4['online_execution_ms']['median'] < h8['online_execution_ms']['median']
    passed = all(all(row.values()) for row in gates.values())
    return dict(status='R23A_A800_COMPLETE' if passed else 'R23A_A800_COMPLETE_PARTIAL',
                summaries=summaries, gates=gates, formal_security='NOT_MET',
                original_tolerance_passed_count=sum(row['original_tolerance_passed_count']
                                                    for row in summaries.values()))


def _check_compiled(plan, audit):
    boot_ids = Counter((str(row['ordinal']), str(row['output_id'])) for row in audit['boots'])
    compiled = Counter((str(row['ordinal']), str(row['output']))
                       for row in plan['execution'] if row.get('op') == 'boot')
    if (audit['boot_count'] != BOOT_COUNT or len(audit['boots']) != BOOT_COUNT or len(boot_ids) != BOOT_COUNT
            or compiled != boot_ids or plan['format_version'] not in (2,3) or plan.get('waterline')
            or not any(step['kind'] == 'release' for step in plan['execution'])
            or (len(plan['external_inputs']),len(plan['final_outputs'])) != (3,2)):
        raise ValueError('RuntimePlan violates the 30-Boot and 3-input/2-output contract')
    return boot_ids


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
    start_audit = perf_counter()
    audit = audit_compile_runtime_plan_only(trace, compiled, package, audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-start_audit
    plan_path, = compiled.glob('*.runtime-plan.json')
    bundle, = compiled.glob('*.bundle')
    plan = read(plan_path)
    expected = _check_compiled(plan, audit)
    times = dict(hecate_opt_invocations=1, hecate_compile_s=compile_s, rp_only_audit_s=audit_s,
                 total_compile_and_audit_s=perf_counter()-started, plan_bytes=plan_path.stat().st_size,
                 bundle_bytes=(bundle/'data.bin').stat().st_size, compiled_boots=audit['boot_count'])
    write(directory/'compilation.json', times)
    print(arm, times, flush=True)
    return plan_path,bundle,plan,expected,times


def _score_run(sample_dir, fixture, exact, sample, expected_boots, moduli, keys, parse_trace):
    report = read(sample_dir/'report.json')
    operators,native = parse_trace(sample_dir/'runtime-trace.csv.rank0.csv')
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != BOOT_COUNT
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(set(report['rotation_key_basis'])) != keys
            or native != expected_boots or sum(native.values()) != BOOT_COUNT):
        raise ValueError(f'{sample_dir.name}: GPU execution violates native Boot, modulus or key audit')
    values = score_hidden(fixture, read(sample_dir/'decoded.json'), exact, sample)
    return dict(values, **_runtime_metrics(report, operators), tokens=sample['tokens'], split_index=sample['split_index'])


def _run_arm(args, package, arm, exact, manifest):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    root = args.root
    plan_path,bundle,plan,expected,compilation = _compile(root, package, arm, args.hecate_opt)
    directory = root/arm
    destinations = []
    for tag in TAGS[arm]:
        dest = directory/tag
        dest.mkdir()
        fixture = read(root/'stage'/arm/'samples'/f'{tag}.json')
        for group, ids in (('inputs','external_inputs'),('expected_outputs','final_outputs')):
            for row, value in zip(fixture[group],plan[ids],strict=True):
                row['value_id'] = value
        write(dest/'fixture.json', fixture)
        destinations.append(dest)
    keys = GRAPH[arm][4]
    command = [str(args.runner),str(plan_path),str(package/'config/operator-spec.json'),'--bundle',str(bundle),
               '--s2c-profile',Q50_BOOT,'--rotation-limit',str(keys)]
    for flag,name in (('--fixtures','fixture.json'),('--reports','report.json'),('--decodeds','decoded.json'),
                      ('--traces','runtime-trace.csv')):
        command.extend((flag,','.join(str(dest/name) for dest in destinations)))
    session = directory/'session'
    session.mkdir()
    code, wall, peak = _execute_runner(command, session, limit_memory=False)
    write(session/'execution.json', dict(runner_exit=code, process_wall_s=wall, peak_mib=peak))
    if code not in (0,1):
        raise ValueError(f'{arm} shared-initialization runner exited {code}')
    moduli = read(package/'config/moduli.json')
    runs = {}
    for tag,dest in zip(TAGS[arm],destinations,strict=True):
        index = VAL_TAGS.index(tag)
        runs[tag] = _score_run(dest, read(dest/'fixture.json'), exact[index], manifest[index],
                               expected, moduli, keys, _operator_trace)
        write(dest/'metrics.json', runs[tag])
    print(arm, len(runs), 'decodes and', BOOT_COUNT*len(runs), 'audited native Boots', flush=True)
    return dict(runs=runs, compiled_boots=BOOT_COUNT, compilation=compilation, process_wall_s=wall, gpu_peak_mib=peak)


def _references(root):
    stage = root/'stage'
    selected = read(stage/'selection.json')
    if selected['status'] != MAC_PASS:
        raise ValueError(f'{MAC_PASS} is required before A800 compilation')
    exact = np.load(stage/'exact_outputs_val16.npy', mmap_mode='r', allow_pickle=False)
    manifest = read(stage/'val16_manifest.json')
    if (exact.shape != (16,LENGTH,WIDTH) or [row['position'] for row in manifest] != list(range(16))
            or tuple(manifest[i]['tokens'] for i in REP4_POSITIONS) != (4,12,25,32)):
        raise ValueError('Missing frozen val16 references')
    return stage/selected['package'], exact, manifest, selected


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1,'--id='+GPU_UUID)
    result = dict(status='R23A_BLOCKED_A800_JOB', arms={}, job=int(JOB), node=NODE, gpu_uuid=GPU_UUID,
                  profile=Q50_BOOT, binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  formal_security='NOT_MET', **DATA_READS)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt,os.X_OK) or not os.access(args.runner,os.X_OK):
            raise ValueError('Locked compiler and runner must be executable')
        package,exact,manifest,selection = _references(root)
        result['status'] = 'R23A_BLOCKED_A800_EXECUTION'
        r19c._assert_a800 = _assert_a800
        for arm in ARMS:
            r19c._settle_gpu(root)
            result['arms'][arm] = _run_arm(args, package, arm, exact, manifest)
        result.update(stage_verdict(result['arms']))
        result.update(samples=sum(row['samples'] for row in result['summaries'].values()),
                      native_boots=sum(row['native_boots'] for row in result['summaries'].values()),
                      comparison=dict(token16384=selection['mac']['calibrate']['token_baseline'],
                                      multi_token32768={arm: dict(zip(
                                          ('boot','mul_cc','rescale','rot','keys','sumM'),GRAPH[arm],strict=True),
                                          mul_cp=selection['mac'][arm]['mulcp'],outputs=2) for arm in ARMS}))
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def verify_a800(output):
    """Independently score all decoded samples and their native Boot identities."""
    root = Path(output)
    package,exact,manifest,_ = _references(root)
    result = read(root/'a800-summary.json')
    moduli = read(package/'config/moduli.json')
    arms,lines = {},[]
    for arm in ARMS:
        path = root/'a800-evidence'/arm
        plan, = (path/'compiled').glob('*.runtime-plan.json')
        audit = read(path/'compiled/runtime-plan-only-audit.json')
        expected = _check_compiled(read(plan),audit)
        runs = {}
        for tag in TAGS[arm]:
            index = VAL_TAGS.index(tag)
            fixture = read(root/'stage'/arm/'samples'/f'{tag}.json')
            values = _score_run(path/tag, fixture, exact[index], manifest[index],
                                expected, moduli, GRAPH[arm][4], previous._independent_trace)
            archived = result['arms'][arm]['runs'][tag]
            if any((not math.isclose(v, archived[k], rel_tol=1e-12, abs_tol=1e-14))
                   if type(v) is float else v != archived[k] for k,v in values.items()):
                raise ValueError(f'{arm}/{tag}: independent scoring disagrees with the A800 evidence')
            runs[tag] = values
        arms[arm] = dict(runs=runs, compiled_boots=audit['boot_count'])
        lines.append(f'{arm}: {len(runs)} decodes and {len(runs)*BOOT_COUNT} native Boot events passed')
    verified = stage_verdict(arms)
    if any(verified[key] != result[key] for key in ('status','gates','original_tolerance_passed_count','formal_security')):
        raise ValueError('Independent A800 acceptance differs from the recorded verdict')
    with (root/'a800-verification.log').open('x') as log:
        log.write('\n'.join((*lines,verified['status']))+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac,a800 = commands.add_parser('mac'),commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for name in ('output','weights','model'):
        mac.add_argument('--'+name,type=absolute,required=name != 'output')
    mac.add_argument('--component',choices=COMPONENTS)
    for name in ('root','hecate-opt','runner'):
        a800.add_argument('--'+name,type=absolute,required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('R23a offline workers require the Mac RSS guard')
    args.output = args.output or Path(os.environ.get('PT_RESULTS',RESULTS_DIR))/'r23a'
    args.output.mkdir(parents=True,exist_ok=True)
    return _worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

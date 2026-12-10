"""Evaluate the frozen Qwen2-0.5B Layer 0 SwiGLU MLP as eight exact slices."""

import argparse
from collections import Counter
import gc
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import read, write
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT


MODEL = 'qwen2_0p5b_layer0_mlp_shard608'
FULL_MODEL = 'qwen2_0p5b_layer0_mlp_full4864'
SHARDS, SHARD_WIDTH, MLP_WIDTH = 8, 608, 4864
LENGTH, WIDTH, SLOTS = 32, 896, 32768
BOOT_COUNT, ENCODE_COUNT = 6, 3135
LAYER = 'original.model.layers.0'
NORM = LAYER+'.post_attention_layernorm.weight'
PROJECTIONS = ('gate_proj', 'up_proj', 'down_proj')
FULL_KEYS = tuple(LAYER+'.mlp.'+name+'.weight' for name in PROJECTIONS)
SHARD_KEYS = tuple('shard.'+name+'.weight' for name in PROJECTIONS)
ARM_HYBRID8 = 'qwen05b-l0-mlp-8shard-hybrid8'
ARM_DIRECT = 'qwen05b-l0-mlp-shard0-direct'
ARMS = (ARM_HYBRID8, ARM_DIRECT)
GRAPH = {ARM_HYBRID8: (6,42,78,850,22,94), ARM_DIRECT: (6,42,78,418,73,94)}
TEMPLATE = dict(rotation_policy='hybrid', rotation_min_uses=8, s2c_lazy_rescale=True, s2c_alap_levels=True)
REP4_POSITIONS = (14,8,0,9)
REP4_TAGS = tuple(f'val_{i:02d}' for i in REP4_POSITIONS)
REP4_LENGTHS = (4,12,25,32)
COMPONENTS = ('calibrate','heldout','repack',*ARMS)
DATA_READS = dict(confirm_sample_reads=0, report_sample_reads=0)
MAC_PASS = 'R23B_MAC_PASS'


def _checked_weights(weights, hidden, intermediate):
    shapes = ((hidden,), (intermediate,hidden), (intermediate,hidden), (hidden,intermediate))
    for key, shape in zip((NORM,*FULL_KEYS), shapes, strict=True):
        value = weights[key]
        if value.dtype != np.float64 or value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f'Invalid weight {key}, expected finite float64 {shape}')
    return weights


def load_mlp_weights(path):
    with np.load(path, allow_pickle=False) as archive:
        weights = {key: archive[key] for key in (NORM,*FULL_KEYS)}
    return _checked_weights(weights, WIDTH, MLP_WIDTH)


def split_weights(weights, *, hidden=WIDTH, shard_width=SHARD_WIDTH):
    _checked_weights(weights, hidden, SHARDS*shard_width)
    gate,up,down = (weights[k] for k in FULL_KEYS)
    for shard in range(SHARDS):
        span = slice(shard*shard_width,(shard+1)*shard_width)
        yield dict(zip((NORM,*SHARD_KEYS), (weights[NORM],gate[span,:],up[span,:],down[:,span]), strict=True))


def _program(rsqrt_domain, silu_domain, *, full=False, length=LENGTH, hidden=WIDTH):
    from arranger.dsl.parser import parse
    name = FULL_MODEL if full else MODEL
    gate,up,down = FULL_KEYS if full else SHARD_KEYS
    tail = '    y = add(x,d)\n    return y' if full else '    return d'
    return parse(f"""@fhe.program(slots=16384, refresh='agent', placement='program-plan', l_max=5, boot_out_level=5)
def {name}(hidden: Cipher[1,{length},{hidden}]):
    x = pack(hidden, layout='token')
    h = rmsnorm(x, w=W[{NORM!r}], eps=1e-06, rsqrt_method='remez', rsqrt_domain={rsqrt_domain}, rsqrt_deg=15, rsqrt_fit='relative')
    g = linear(h, w=W[{gate!r}], algo='bsgs')
    s = act(g, fn='silu', method='cheb', domain={silu_domain}, deg=31)
    u = linear(h, w=W[{up!r}], algo='bsgs')
    m = mul(s,u)
    d = linear(m, w=W[{down!r}], algo='bsgs')
{tail}
""")


def _attention_inputs(args, split):
    from arranger.dsl.parser import parse
    from arranger.experiments import r23a_qwen2_0p5b_layer0_attn_eval as attn
    from arranger.experiments.r22a_bert_full_e2e_eval import _chunks
    from arranger.transformer_tensor import run

    provenance = attn.validate_split(read(args.model/'model_info.json')['split'])
    arrays = attn._samples(args.model, split)
    program = parse((args.r23a/'calibrated.ptdsl').read_text())
    weights = attn.load_weights(args.weights)
    r = np.concatenate([run(program, weights, chunk, act_mode='exact') for chunk in _chunks(arrays,8)])
    if r.shape != (len(provenance[split]),LENGTH,WIDTH) or not np.isfinite(r).all():
        raise ValueError('Frozen attention changed the MLP input interface')
    return r, arrays['attention_mask'], provenance[split]


def _calibrate(args):
    from arranger.backends import CountBackend
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r14m2b_gpu_pilot import frozen_table
    from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges, _chunks
    from arranger.lower import lower
    from arranger.transformer_tensor import run

    output = args.output
    cal_r,_,_ = _attention_inputs(args,'calibration')
    np.save(output/'cal_r.npy',cal_r,allow_pickle=False)
    weights = load_mlp_weights(args.weights)
    probe = _program((1e-6,1.0),(-16.,16.),full=True)
    observer = _Ranges(probe)
    for chunk in _chunks(dict(hidden=cal_r),8):
        run(probe,weights,chunk,observer=observer,act_mode='exact')
    variance, = [x for key,x in observer.rows.items() if key.endswith('::rsqrt')]
    activation, = [x for key,x in observer.rows.items() if key.endswith('::act')]
    rsqrt = (variance['minimum']/1.5,variance['maximum']*1.5)
    lo,hi = activation['minimum'],activation['maximum']
    silu = (lo-.25*(hi-lo),hi+.25*(hi-lo))
    shard = parse(print_program(_program(rsqrt,silu)))
    full = parse(print_program(_program(rsqrt,silu,full=True)))
    table = frozen_table(shard)
    if table != frozen_table(full):
        raise ValueError('Shard and full-width programs have different frozen coefficients')
    write(output/'frozen-approximations.json',table)
    for name,program in (('calibrated_shard.ptdsl',shard),('calibrated_full.ptdsl',full)):
        (output/name).write_text(print_program(program))
    (output/'weights').mkdir()
    for s, shard_weights in enumerate(split_weights(weights)):
        np.savez(output/'weights'/f'shard_{s}.npz',**shard_weights)
    counter = CountBackend(full.header.slots,boot_out_level=full.header.boot_out_level)
    lower(full,weights,counter,frozen_approximations=table)
    counts = counter.stats()
    baseline = dict(counts['counts'], outputs=counts['outputs'], keys=len(counts['rot_steps']))
    gate = (len(cal_r),len(observer.rows),len(weights),s+1) == (23,2,4,8)
    return dict(calibration_samples=len(cal_r),nonlinear_points=len(observer.rows),mlp_weight_tensors=len(weights),
                mlp_weight_bytes=sum(a.nbytes for a in weights.values()),attention_weight_tensors=12,shards=s+1,
                rsqrt_domain=rsqrt,silu_domain=silu,points=observer.rows,token_baseline=baseline,
                gates=dict(calibration=gate))


def _heldout(args):
    from arranger.dsl.parser import parse
    from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
    from arranger.experiments.r22a_bert_full_e2e_eval import _Ranges, _chunks, _relative, _stats
    from arranger.transformer_tensor import run

    output = args.output
    held_r,masks,indices = _attention_inputs(args,'heldout')
    attn_refs = np.load(args.r23a/'exact_outputs_val16.npy',allow_pickle=False,mmap_mode='r')
    attn_diff = float(np.max(np.abs(held_r[:16]-attn_refs)))
    legacy = read(args.r23a/'val16_manifest.json')
    positions = list(REP4_POSITIONS)
    if (len(held_r) != 256 or attn_diff > 1e-13 or tuple(int(masks[i].sum()) for i in positions) != REP4_LENGTHS
            or any(legacy[i]['split_index'] != indices[i] or legacy[i]['active_tokens'] != np.flatnonzero(masks[i]).tolist()
                   for i in positions)):
        raise ValueError('Attention replay or the locked representative sample manifest differs')
    weights = load_mlp_weights(args.weights)
    full = parse((output/'calibrated_full.ptdsl').read_text())
    shard = parse((output/'calibrated_shard.ptdsl').read_text())
    table = read(output/'frozen-approximations.json')
    evaluator = _table_evaluator(table)
    domains = {name if '::' in name else name+'::act': row['domain'] for name,row in table.items()}
    observer = _Ranges(full,domains)
    exact,approx = [],[]
    for chunk in _chunks(dict(hidden=held_r),8):
        exact.append(run(full,weights,chunk,act_mode='exact'))
        approx.append(run(full,weights,chunk,observer=observer,point_evaluator=evaluator))
    exact,approx = np.concatenate(exact),np.concatenate(approx)
    active = masks.astype(bool)
    stats = {
        key: _stats([_relative((a-e)[m],e[m]) for a,e,m in zip(approx,exact,selected,strict=True)])
        for key,selected in (('all_tokens',np.ones_like(active)),('active_tokens',active))
    }
    r, e, a = held_r[positions],exact[positions],approx[positions]
    inputs = dict(hidden=r)
    exact_shards,approx_shards = [],[]
    for bindings in split_weights(weights):
        exact_shards.append(run(shard,bindings,inputs,act_mode='exact'))
        approx_shards.append(run(shard,bindings,inputs,point_evaluator=evaluator))
    exact_shards,approx_shards = np.stack(exact_shards),np.stack(approx_shards)
    deviations = {}
    for label, parts, ref in (('exact',exact_shards,e),('approx',approx_shards,a)):
        total = parts.sum(axis=0)
        deviations[label] = dict(increment=float(np.max(np.abs(total-(ref-r)))),
                                 residual=float(np.max(np.abs(r+total-ref))))
    violations = sum(row['out_of_domain'] for row in observer.rows.values())
    gates = dict(domains=violations == 0 and len(domains) == 2 and observer.rows.keys() == domains.keys(),
                 quality=all(row['median'] <= 3e-4 and row['max'] <= 5e-4 for row in stats.values()),
                 additive=all(max(row.values()) <= 1e-12 for row in deviations.values()))
    manifest = [dict(tag=tag, position=i, split_index=indices[i],tokens=int(masks[i].sum()),
                     active_tokens=np.flatnonzero(active[i]).tolist())
                for tag,i in zip(REP4_TAGS,positions,strict=True)]
    write(output/'rep4_manifest.json',manifest)
    for name,value in (('inputs_r',r),('exact_shards',exact_shards),('approx_shards',approx_shards),
                       ('exact_full',e),('approx_full',a)):
        np.save(output/f'rep4_{name}.npy',value,allow_pickle=False)
    result = dict(samples=256,attention_max_abs=attn_diff,points=observer.rows,violations=violations,
                  reconstruction_max_abs=deviations,gates=gates,**stats)
    write(output/'plaintext-quality.json',result)
    return result


def _repack(args):
    from arranger.dsl.parser import parse
    from arranger.export.gpu import repack_program

    output = args.output
    with np.load(output/'weights/shard_0.npz',allow_pickle=False) as archive:
        weights = {k:archive[k] for k in (NORM,*SHARD_KEYS)}
    started = perf_counter()
    package = repack_program((output/'calibrated_shard.ptdsl').read_text(),weights,
                             read(output/'frozen-approximations.json'),output/'export',
                             scale_mode='s2c_q50p25',token_layout='multi_token',boot_atten_mode='xavg_sens',
                             boot_range_cap=.36,atten_noise_weight=.05,latency_model='profile',
                             calibration_inputs=dict(hidden=np.load(output/'cal_r.npy',allow_pickle=False)))
    plan = read(package/'config/refresh_plan.json')
    boots = plan['boots']
    sum_m = boots+sum(v-1 for v in plan['boot_atten_factors'].values())
    pack, = [op for op in parse((package/'program.ptdsl').read_text()).ops if op.kind == 'pack']
    layout,gap = pack.attrs['layout'],pack.attrs['gap']
    return dict(package=str(package.relative_to(output)),boots=boots,sumM=sum_m,layout=layout,gap=gap,
                repack_wall_s=perf_counter()-started,
                gates=dict(packing=(boots,sum_m,layout,gap) == (6,94,'multi_token',1)))


def _packed(value):
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import OUT_LAYOUT
    from arranger.kernels.layout import pack_sequence
    return np.stack(pack_sequence(value,OUT_LAYOUT))


def _outputs(values):
    names = ('output_0','output_1')
    return [dict(name=name,values=row.tolist()) for name,row in zip(names,values,strict=True)]


def _fixture(packed, expected):
    return dict(format_version=1,tolerances=dict(atol=1e-5,rtol=1e-4),
                inputs=[dict(name=f'input_{i}',values=row.tolist()) for i,row in enumerate(packed)],
                expected_outputs=_outputs(expected))


def _changed_payloads(left, right):
    return sum(not np.array_equal(a,b) for a,b in zip(left,right,strict=True))


def _emit_arm(args):
    from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
    from arranger.experiments.r22a_bert_full_e2e_eval import _relative
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import _quantize_trace
    from arranger.export.template_reuse import capture_package_template

    output,arm = args.output,args.component
    package = output/read(output/'repack.json')['package']
    directory = output/'staged'/arm
    directory.mkdir(parents=True)
    trace = directory/'trace'
    hybrid = arm == ARM_HYBRID8
    weights = output/'weights'
    argv = [sys.executable,'-B',str(package/'trace_model.py'),'--weights',str(weights/'shard_0.npz'),
            '--output-dir',str(trace),'--s2c-lazy-rescale','--s2c-alap-levels','--rotation-policy',
            'hybrid' if hybrid else 'direct']
    if hybrid:
        argv += ['--rotation-min-uses','8']
    started = perf_counter()
    with (directory/'emit.log').open('x') as log:
        subprocess.run(argv,check=True,stdout=log,stderr=subprocess.STDOUT)
    mlir = trace/'trace_model.mlir.gz'
    tape = _trace_instructions(mlir)
    boots = read(trace/'agent_boot_trace.json')
    sites = {int(row['agent_node']) for row in boots}
    ops = Counter(row[1] for row in tape[0])
    graph = (len(sites),ops['mulcc'],ops['rescalec'],ops['rotatec'],
             read(trace/'trace_rotation_summary.json')['distinct_offsets'],
             sum(row.get('atten_factor',1) for row in boots))
    n_inputs = len({v for _,_,values,_ in tape[0] for v in values if v.startswith('%arg')})
    result = dict(graph=graph,expected_graph=GRAPH[arm],encodes=ops['encode'],mulcp=ops['mulcp'],
                  inputs=n_inputs,outputs=len(tape[2]),emit_wall_s=perf_counter()-started,shards={},
                  gates=dict(graph=graph == GRAPH[arm] and len(boots) == ops['bootstrapc'] == BOOT_COUNT
                             and (ops['encode'],ops['mulcp'],n_inputs,len(tape[2])) == (ENCODE_COUNT,6238,2,2)))
    if not result['gates']['graph']:
        return result
    inputs = [_packed(x) for x in np.load(output/'rep4_inputs_r.npy',allow_pickle=False)]
    refs = np.load(output/'rep4_approx_shards.npy',mmap_mode='r',allow_pickle=False)
    for s in range(SHARDS if hybrid else 1):
        shard = f'shard_{s}'
        case = dict(samples={})
        result['shards'][shard] = case
        uses = tape
        if hybrid:
            captured = capture_package_template(package,weights/f'{shard}.npz',**TEMPLATE)
            payloads = captured['encode_payloads']
            signature = captured['structure_signature']
            if s == 0:
                template_signature,original = signature,payloads
                result['template_signature'] = signature
            changed = _changed_payloads(original,payloads) if s else 0
            case.update(structure_signature=signature,encode_count=captured['encode_count'],changed_blobs=changed,
                        earth_boots_match=captured['earth_boots'] == boots)
            if not (signature == template_signature and captured['encode_count'] == ENCODE_COUNT
                    and case['earth_boots_match'] and (s == 0 or changed >= 3000)):
                result['gates']['templates'] = False
                return result
            if s:
                uses = _rebind_ideal_tape(tape,original,payloads)
            del captured,payloads
        samples = directory/'samples'
        if hybrid:
            samples = samples/shard
        samples.mkdir(parents=True)
        for i,tag in enumerate(REP4_TAGS):
            packed,expected = inputs[i],_packed(refs[s,i])
            actual,peaks = _replay_trace(uses,packed)
            if actual.shape != (2,SLOTS) or peaks.keys() != sites or not np.isfinite(actual).all():
                raise ValueError(f'{shard}/{tag}: invalid replay interface')
            error = np.abs(actual-expected)
            case['samples'][tag] = dict(max_math_error=float(error.max()),
                                        math_pass=bool(np.all(error <= 1e-12+1e-12*np.abs(expected))),
                                        max_boot_peak=max(peaks.values()),
                                        sites_over_0p90=sum(x > .9 for x in peaks.values()),
                                        sites_over_1p00=sum(x > 1. for x in peaks.values()))
            write(samples/f'{tag}.json',_fixture(packed,expected))
        del uses
        gc.collect()
    if hybrid:
        del original
        gc.collect()
        encoded = {prop for _,op,_,prop in tape[0] if op == 'encode'}
        audit = _quantize_trace(tape)
        audit.update(encodes=ops['encode'],all_payloads_covered=encoded == tape[1].keys())
        replay_errors = {}
        for i,tag in enumerate(REP4_TAGS):
            expected = _packed(refs[0,i])
            actual,_ = _replay_trace(tape,inputs[i])
            replay_errors[tag] = _relative(actual-expected,expected)
        audit['relative_l2'] = replay_errors
        write(output/'sparse-encode-audit.json',audit)
        result['quantization'] = audit
        result['gates'].update(templates=True,encoding=audit['all_payloads_covered']
                               and audit['worst']['max_abs'] <= 5e-5 and max(replay_errors.values()) <= 1e-3)
    cases = [row for case in result['shards'].values() for row in case['samples'].values()]
    result['gates'].update(math=all(row['math_pass'] for row in cases),
                           peaks=all(row['max_boot_peak'] <= .55 and row['sites_over_0p90']
                                     == row['sites_over_1p00'] == 0 for row in cases))
    return result


def _worker(args):
    import resource

    result = dict(status='blocked')
    try:
        action = {'calibrate':_calibrate,'heldout':_heldout,'repack':_repack}.get(args.component,_emit_arm)
        result.update(action(args),status='complete')
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        result.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write(args.output/f'{args.component}.json',result)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    output = args.output
    command = [sys.executable,'-B','-m',__spec__.name,'mac','--output',str(output),
               '--weights',str(args.weights),'--model',str(args.model),'--r23a',str(args.r23a)]
    report = dict(status='R23B_BLOCKED_MAC_GATE',components={},**DATA_READS)
    try:
        for component in COMPONENTS:
            row = run_component(output,command,component)
            report['components'][component] = row
            if (row['status'] != 'complete' or row['exit_code'] or row['guard_peak_rss_bytes'] > 4*2**30
                    or not all(row['gates'].values())):
                report['blocked_component'] = component
                break
        else:
            stage = output/'staged'
            shutil.copytree(output/report['components']['repack']['package'],stage/'package')
            shutil.copytree(output/'weights',stage/'weights')
            for name in ('rep4_manifest.json','rep4_inputs_r.npy','rep4_exact_shards.npy','rep4_approx_shards.npy',
                         'rep4_exact_full.npy','rep4_approx_full.npy'):
                shutil.copy2(output/name,stage/name)
            write(stage/'selection.json',dict(status=MAC_PASS,package='package',mac=report['components'],
                                              template_signature=report['components'][ARM_HYBRID8]['template_signature']))
            stage.rename(output/'stage')
            report['status'] = MAC_PASS
    except Exception as exc:
        report['error'] = str(exc)
        raise
    finally:
        write(output/'mac-summary.json',report)
        print(report['status'],report.get('blocked_component',''),flush=True)
    return 0 if report['status'] == MAC_PASS else 1


def reconstruct_full(decoded, residual, exact, approx, sample):
    """Sum the decoded CKKS slots and score both the increment and residual."""
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import score_hidden, OUTPUT_NAMES

    if len(decoded) != SHARDS:
        raise ValueError('All eight shards are required for reconstruction')
    real,imag = np.zeros((2,SLOTS)),np.zeros((2,SLOTS))
    for shard in decoded:
        if (shard['slots_per_output'] != SLOTS
                or tuple(row['name'] for row in shard['outputs']) != OUTPUT_NAMES):
            raise ValueError('Invalid shard ciphertext interface')
        parts = [np.asarray([row[k] for row in shard['outputs']]) for k in ('real','imaginary')]
        if any(a.shape != (2,SLOTS) or not np.isfinite(a).all() for a in parts):
            raise ValueError('Invalid shard slots')
        real += parts[0]
        imag += parts[1]

    def score(real, e, a):
        actual = dict(slots_per_output=SLOTS,outputs=[
            dict(name=name,real=r,imaginary=j) for name,r,j in zip(OUTPUT_NAMES,real,imag,strict=True)])
        return score_hidden(dict(expected_outputs=_outputs(_packed(a))),actual,e,sample)

    return dict(d_full=score(real,exact-residual,approx-residual),
                y_full=score(_packed(residual)+real,exact,approx))


L2 = tuple(f'{part}_l2_vs_{kind}' for part in ('all','active') for kind in ('approx','exact'))
COSINE = tuple(f'{part}_cosine_vs_{kind}' for part in ('all','active') for kind in ('approx','exact'))
PEAKS = ('padding_max_real','padding_max_imag','max_abs_imag','rel_max_imag')


def _summarize(rows, *, latency=False):
    from arranger.experiments.r22a_bert_full_e2e_eval import _stats
    result = {key:_stats([row[key] for row in rows]) for key in L2}
    result.update({key:min(row[key] for row in rows) for key in COSINE})
    result.update({key:max(row[key] for row in rows) for key in PEAKS})
    if latency:
        shared = {(r['shared_init_ms'],r['shared_setup_ms'],r['key_generation_ms']) for r in rows}
        if len(shared) != 1:
            raise ValueError('Each shard must share initialization across four samples')
        init,setup,keys = next(iter(shared))
        result.update(online_execution_ms=_stats([r['online_execution_ms'] for r in rows]),
                      key_generation_ms=keys,shared_init_ms=init,shared_setup_ms=setup,
                      peak_bytes=max(r['allocated_peak_bytes'] for r in rows))
    return result


def _quality(summary, *, full):
    return (all(summary[k]['max'] <= (.006 if full else .01)
                and (not full or summary[k]['median'] <= .003) for k in L2)
            and min(summary[k] for k in COSINE) >= .9999)


def _clean_slots(summary, *, imag_max):
    return (max(summary['padding_max_real'],summary['padding_max_imag']) <= 1e-4
            and summary['max_abs_imag'] <= imag_max and summary['rel_max_imag'] <= 5e-4)


def stage_verdict(arms, reconstruction, signature):
    if (set(arms) != set(ARMS) or set(arms[ARM_HYBRID8]) != {f'shard_{i}' for i in range(SHARDS)}
            or set(arms[ARM_DIRECT]) != {'shard_0'} or set(reconstruction) != set(REP4_TAGS)):
        raise ValueError('Incomplete shard or reconstruction evidence')
    original_passes = 0
    summaries = {}
    for arm, shards in arms.items():
        keys = GRAPH[arm][4]
        summaries[arm] = {}
        for name,record in shards.items():
            runs,compile_record = record['runs'],record['compilation']
            rebound = name != 'shard_0'
            if (set(runs) != set(REP4_TAGS) or compile_record['boot_count'] != BOOT_COUNT
                    or compile_record['hecate_opt_invocations'] != int(not rebound)
                    or (rebound and (compile_record['structure_signature'] != signature
                                     or compile_record['encode_count'] != ENCODE_COUNT
                                     or compile_record['changed_blobs'] < 3000 or not compile_record['boot_contract_match']))
                    or any(r['native_boot_instructions'] != BOOT_COUNT or r['host_boot_instructions'] != 0
                           or r['secret_key_assisted_refresh'] is not False or not r['boot_trace_passed']
                           or r['rotation_keys'] != keys for r in runs.values())):
                raise ValueError(f'{arm}/{name}: invalid compile, native Boot or binding evidence')
            rows = [runs[tag] for tag in REP4_TAGS]
            summaries[arm][name] = _summarize(rows,latency=True)
            original_passes += sum(r['original_tolerance_passed'] for r in rows)
    hybrid, direct = (summaries[a] for a in ARMS)
    hyb_runs = arms[ARM_HYBRID8]
    if len({r['compilation']['bundle_id'] for r in hyb_runs.values()}) != SHARDS:
        raise ValueError('The eight hybrid bundles must have different IDs')
    release_s = hyb_runs['shard_0']['compilation']['total_compile_and_audit_s']
    times = [hyb_runs[f'shard_{s}']['compilation']['rebind_and_audit_wall_s'] for s in range(1,SHARDS)]
    midpoint = float(np.median(times))
    total = release_s+sum(times)
    template = dict(hecate_compiles=1,rebinds=len(times),release_compile_s=release_s,rebind_s=times,
                    rebind_median_s=midpoint,median_speedup=release_s/midpoint,total_offline_s=total,
                    baseline_8_compiles_s=SHARDS*release_s,offline_ratio=total/(SHARDS*release_s))
    reconstructed = {kind:_summarize([reconstruction[tag][kind] for tag in REP4_TAGS])
                     for kind in ('y_full','d_full')}
    h0,d0 = hybrid['shard_0'],direct['shard_0']
    h_times = [r['online_execution_ms']['median'] for r in hybrid.values()]
    gates = dict(template=midpoint <= 9 and template['median_speedup'] >= 2.8 and template['offline_ratio'] <= .45,
                 keys=h0['key_generation_ms'] < d0['key_generation_ms'] and GRAPH[ARM_HYBRID8][4] < GRAPH[ARM_DIRECT][4],
                 reconstruction=all(_quality(r,full=True) for r in reconstructed.values())
                 and _clean_slots(reconstructed['y_full'],imag_max=1e-3),
                 shard_quality=all(_quality(r,full=False) for arm in summaries.values() for r in arm.values()),
                 shard_slots=all(_clean_slots(r,imag_max=5e-4) for arm in summaries.values() for r in arm.values()),
                 hybrid_online=max(h_times) <= 2600 and sum(h_times) <= 20000,
                 direct_online=d0['online_execution_ms']['median'] <= 2200
                 and d0['online_execution_ms']['median'] < h0['online_execution_ms']['median'],
                 hybrid_memory=max(r['peak_bytes'] for r in hybrid.values()) <= 46*2**30
                 and h0['peak_bytes'] < d0['peak_bytes'], direct_memory=d0['peak_bytes'] <= 50*2**30)
    return dict(status='R23B_A800_COMPLETE' if all(gates.values()) else 'R23B_A800_COMPLETE_PARTIAL',
                summaries=summaries,reconstruction_summary=reconstructed,template=template,gates=gates,
                original_tolerance_passed_count=original_passes,formal_security='NOT_MET')


def _plan_evidence(compiled):
    plan_file, = compiled.glob('*.runtime-plan.json')
    plan = read(plan_file)
    audit = read(compiled/'runtime-plan-only-audit.json')
    ids = Counter((str(r['ordinal']),str(r['output_id'])) for r in audit['boots'])
    compiled_ids = Counter((str(r['ordinal']),str(r['output'])) for r in plan['execution'] if r.get('op') == 'boot')
    if (audit['boot_count'] != BOOT_COUNT or len(audit['boots']) != BOOT_COUNT or len(ids) != BOOT_COUNT
            or compiled_ids != ids or plan['format_version'] not in (2,3) or plan.get('waterline')
            or not any(r['kind'] == 'release' for r in plan['execution'])
            or (len(plan['external_inputs']),len(plan['final_outputs'])) != (2,2)):
        raise ValueError('Invalid six-Boot two-input two-output RuntimePlan')
    return plan_file,plan,audit,ids


def _encode_ids(plan):
    steps = [r for phase in ('initialization','execution') for r in plan[phase] if r['kind'] == 'encode']
    if len(steps) != ENCODE_COUNT or any(r['payload']['kind'] != 'bundle' for r in steps):
        raise ValueError('RuntimePlan does not bind all expected encode entries')
    return [r['payload']['content'] for r in steps]


def _compile(args, package, arm, directory):
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only
    from arranger.export.templates.compile_model import package_argv, run_compilation

    trace = args.root/'stage'/arm/'trace/trace_model.mlir.gz'
    compiled = directory/'compiled'
    started = perf_counter()
    argv = package_argv(package,args.hecate_opt,trace,compiled,compile_profile='release',
                        elide_large_attrs=True,omit_debuginfo=True)
    sys.path.insert(0,str(package))
    try:
        with (directory/'compiler.log').open('x') as log:
            code,compile_s,_ = run_compilation(package,trace,compiled,argv,audit='off',log=log)
    finally:
        sys.path.pop(0)
    if code:
        raise ValueError(f'{arm} release compilation exited {code}')
    audit_at = perf_counter()
    audit_compile_runtime_plan_only(trace,compiled,package,audit_path=compiled/'runtime-plan-only-audit.json')
    audit_s = perf_counter()-audit_at
    bundle, = compiled.glob('*.bundle')
    plan_file,plan,audit,ids = _plan_evidence(compiled)
    shutil.copy2(trace.parent/'agent_boot_trace.json',compiled/'agent_boot_trace.json')
    metrics = dict(hecate_opt_invocations=1,hecate_compile_s=compile_s,audit_s=audit_s,
                   total_compile_and_audit_s=perf_counter()-started,boot_count=audit['boot_count'],
                   encode_count=len(_encode_ids(plan)),bundle_id=plan['plaintext_bundle']['id'])
    return plan_file,bundle,plan,audit,ids,metrics


def _rebind(args, package, path, s, signature, template):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _audit_key, _binding_report
    from arranger.export.template_reuse import rebind_compiled_template

    base_file,_,base_plan,base_audit,*_ = template
    binding = rebind_compiled_template(base_file,signature,package,args.root/'stage/weights'/f'shard_{s}.npz',
                                       path/'rebound',bundle_id=f'qwen05b-l0-mlp-shard{s}-hybrid8',
                                       audit=True,**TEMPLATE)
    plan_file,plan,audit,ids = _plan_evidence(path/'rebound')
    match = list(map(_audit_key,base_audit['boots'])) == list(map(_audit_key,audit['boots']))
    changed = sum(a != b for a,b in zip(_encode_ids(base_plan),_encode_ids(plan),strict=True))
    if (binding['structure_signature'] != signature or binding['encode_count'] != ENCODE_COUNT
            or binding['boot_count'] != BOOT_COUNT or changed < 3000 or not match):
        raise ValueError(f'Shard {s} changed the physical template contract')
    metrics = dict(_binding_report(binding),hecate_opt_invocations=0,
                   bundle_id=plan['plaintext_bundle']['id'],changed_blobs=changed,boot_contract_match=match)
    return plan_file,binding['bundle_dir'],plan,audit,ids,metrics


def _score_run(directory, fixture, exact, sample, expected, moduli, keys, parse_trace):
    from arranger.experiments.r22b_qwen2_full_e2e_eval import _runtime_metrics
    from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import score_hidden

    report = read(directory/'report.json')
    operators,native = parse_trace(directory/'runtime-trace.csv.rank0.csv')
    if (report['stage'] != 'complete' or report['host_boot_instructions'] != 0
            or report['secret_key_assisted_refresh'] is not False or report['native_boot_instructions'] != BOOT_COUNT
            or report['actual_q_moduli'] != moduli['q_primes'] or report['actual_p_moduli'] != moduli['p_primes']
            or report['real_ternary_secret'] != 'PASS' or len(set(report['rotation_key_basis'])) != keys
            or native != expected or sum(native.values()) != BOOT_COUNT):
        raise ValueError(f'{directory}: GPU execution violates native Boot contract')
    return dict(score_hidden(fixture,read(directory/'decoded.json'),exact,sample),
                **_runtime_metrics(report,operators), tokens=sample['tokens'],split_index=sample['split_index'])


def _run_shard(args, package, arm, s, directory, compilation, exact, manifest):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.experiments.r19c_s2c_precision_speed_eval import _operator_trace

    plan_file,bundle,plan,_,ids,metrics = compilation
    write(directory/'compilation.json',metrics)
    assets = _sample_directory(args.root/'stage',arm,s)
    destinations = []
    for tag in REP4_TAGS:
        dest = directory/tag
        dest.mkdir()
        fixture = read(assets/f'{tag}.json')
        for field,which in (('inputs','external_inputs'),('expected_outputs','final_outputs')):
            for row,value in zip(fixture[field],plan[which],strict=True):
                row['value_id'] = value
        write(dest/'fixture.json',fixture)
        destinations.append(dest)
    keys = GRAPH[arm][4]
    command = [str(args.runner),str(plan_file),str(package/'config/operator-spec.json'),'--bundle',str(bundle),
               '--s2c-profile',Q50_BOOT,'--rotation-limit',str(keys)]
    for flag,name in (('--fixtures','fixture.json'),('--reports','report.json'),('--decodeds','decoded.json'),
                      ('--traces','runtime-trace.csv')):
        command.extend((flag,','.join(str(d/name) for d in destinations)))
    session = directory/'session'
    session.mkdir()
    code,wall,peak = _execute_runner(command,session,limit_memory=False)
    write(session/'execution.json',dict(runner_exit=code,process_wall_s=wall,peak_mib=peak))
    if code not in (0,1):
        raise ValueError(f'{arm}/shard_{s} runner exited {code}')
    moduli = read(package/'config/moduli.json')
    runs = {}
    for i,(tag,dest) in enumerate(zip(REP4_TAGS,destinations,strict=True)):
        runs[tag] = _score_run(dest,read(dest/'fixture.json'),exact[s,i],manifest[i],ids,moduli,keys,_operator_trace)
        write(dest/'metrics.json',runs[tag])
    print(arm,f'shard_{s}',4,'decodes and',24,'audited native Boots',flush=True)
    return dict(compilation=metrics,runs=runs,process_wall_s=wall,gpu_peak_mib=peak)


def _sample_directory(stage, arm, s):
    parent = stage/arm/'samples'
    return parent/f'shard_{s}' if arm == ARM_HYBRID8 else parent


def _references(stage):
    select = read(stage/'selection.json')
    if select['status'] != MAC_PASS:
        raise ValueError(f'{MAC_PASS} is required')
    manifest = read(stage/'rep4_manifest.json')
    if (tuple(row['tag'] for row in manifest) != REP4_TAGS
            or tuple(row['tokens'] for row in manifest) != REP4_LENGTHS
            or tuple(row['position'] for row in manifest) != REP4_POSITIONS):
        raise ValueError('Invalid frozen REP4 manifest')
    arrays = {k:np.load(stage/f'rep4_{k}.npy',allow_pickle=False,mmap_mode='r')
              for k in ('inputs_r','exact_full','approx_full','exact_shards','approx_shards')}
    if any(a.shape != ((SHARDS,4,LENGTH,WIDTH) if k.endswith('_shards') else (4,LENGTH,WIDTH))
           or not np.isfinite(a).all() for k,a in arrays.items()):
        raise ValueError('Invalid frozen REP4 hidden-state references')
    return select,manifest,arrays


def _reconstruct(directory, manifest, arrays):
    return {tag:reconstruct_full(
        [read(directory/ARM_HYBRID8/f'shard_{s}'/tag/'decoded.json') for s in range(SHARDS)],
        arrays['inputs_r'][i],arrays['exact_full'][i],arrays['approx_full'][i],manifest[i])
        for i,tag in enumerate(REP4_TAGS)}


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root,stage = args.root,args.root/'stage'
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1,'--id='+GPU_UUID)
    r19c._assert_a800 = _assert_a800
    result = dict(status='R23B_BLOCKED_A800_JOB',arms={a:{} for a in ARMS},job=int(JOB),node=NODE,gpu_uuid=GPU_UUID,
                  profile=Q50_BOOT,binary_rebuilds=0,slurm_jobs_created=0,slurm_jobs_cancelled=0,
                  formal_security='NOT_MET',**DATA_READS)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt,os.X_OK) or not os.access(args.runner,os.X_OK):
            raise ValueError('Locked compiler and runner must be executable')
        selection,manifest,arrays = _references(stage)
        package = stage/selection['package']
        signature = selection['template_signature']
        result['status'] = 'R23B_BLOCKED_A800_EXECUTION'
        hybrid = ARM_HYBRID8
        bundle_ids = set()
        for s in range(SHARDS):
            r19c._settle_gpu(root)
            name = f'shard_{s}'
            directory = root/hybrid/name
            directory.mkdir(parents=True)
            if s == 0:
                template = compiled = _compile(args,package,hybrid,directory)
            else:
                compiled = _rebind(args,package,directory,s,signature,template)
            identifier = compiled[-1]['bundle_id']
            if identifier in bundle_ids:
                raise ValueError('Duplicate plaintext bundle identity')
            bundle_ids.add(identifier)
            print(hybrid,name,compiled[-1],flush=True)
            result['arms'][hybrid][name] = _run_shard(args,package,hybrid,s,directory,compiled,
                                                      arrays['exact_shards'],manifest)
        result['reconstruction'] = _reconstruct(root,manifest,arrays)
        r19c._settle_gpu(root)
        directory = root/ARM_DIRECT/'shard_0'
        directory.mkdir(parents=True)
        compiled = _compile(args,package,ARM_DIRECT,directory)
        print(ARM_DIRECT,'shard_0',compiled[-1],flush=True)
        result['arms'][ARM_DIRECT]['shard_0'] = _run_shard(args,package,ARM_DIRECT,0,directory,compiled,
                                                          arrays['exact_shards'],manifest)
        result.update(stage_verdict(result['arms'],result['reconstruction'],signature))
        result.update(samples=sum(len(r['runs']) for a in result['arms'].values() for r in a.values()),
                      native_boots=sum(run['native_boot_instructions'] for a in result['arms'].values()
                                       for r in a.values() for run in r['runs'].values()),
                      comparison=dict(token16384=selection['mac']['calibrate']['token_baseline'],
                                      multi_token32768={arm:dict(mul_cc=8*GRAPH[arm][1],mul_cp=8*6238,
                                                                rot=8*GRAPH[arm][3],keys=GRAPH[arm][4],outputs=2,
                                                                scope='measured_all_shards' if arm == hybrid else
                                                                '8x_shard_0_operation_count') for arm in ARMS}))
        print(result['status'],flush=True)
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write(root/'a800-summary.json',result)


def _compare_metrics(actual, expected):
    return actual.keys() == expected.keys() and all(
        math.isclose(v,expected[k],rel_tol=1e-12,abs_tol=1e-14) if type(v) is float else v == expected[k]
        for k,v in actual.items())


def verify_a800(output):
    from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _audit_key
    from arranger.experiments.r22c_qwen2_fused_closeout_eval import _independent_trace

    root = Path(output)
    recorded = read(root/'a800-summary.json')
    stage,evidence = root/'stage',root/'a800-evidence'
    selection,manifest,arrays = _references(stage)
    moduli = read(stage/selection['package']/'config/moduli.json')
    signature = selection['template_signature']
    arms,lines = {},[]
    for arm in ARMS:
        arms[arm] = {}
        for s in range(SHARDS if arm == ARM_HYBRID8 else 1):
            name = f'shard_{s}'
            directory = evidence/arm/name
            compiled = directory/('rebound' if s else 'compiled')
            _,plan,audit,ids = _plan_evidence(compiled)
            metadata = read(directory/'compilation.json')
            manifest_file, = compiled.glob('*.bundle/manifest.json')
            if (metadata['bundle_id'] != plan['plaintext_bundle']['id']
                    or metadata['bundle_id'] != read(manifest_file)['bundle_id']
                    or metadata['encode_count'] != len(_encode_ids(plan))
                    or metadata['boot_count'] != audit['boot_count']):
                raise ValueError(f'{arm}/{name}: independent template metadata differs')
            if arm == ARM_HYBRID8:
                disk_boots = read(compiled/'agent_boot_trace.json')
                if s == 0:
                    original_ids = _encode_ids(plan)
                    original_audit = list(map(_audit_key,audit['boots']))
                    original_boots = disk_boots
                else:
                    changed = sum(x != y for x,y in zip(original_ids,_encode_ids(plan),strict=True))
                    if (changed != metadata['changed_blobs'] or disk_boots != original_boots
                            or list(map(_audit_key,audit['boots'])) != original_audit
                            or metadata['structure_signature'] != signature):
                        raise ValueError(f'{arm}/{name}: physical template changed')
            runs = {}
            for i,tag in enumerate(REP4_TAGS):
                path = directory/tag
                fixture = read(path/'fixture.json')
                source = read(_sample_directory(stage,arm,s)/f'{tag}.json')
                for field,which in (('inputs','external_inputs'),('expected_outputs','final_outputs')):
                    if ([r['value_id'] for r in fixture[field]] != plan[which]
                            or [{k:v for k,v in r.items() if k != 'value_id'} for r in fixture[field]] != source[field]):
                        raise ValueError(f'{arm}/{name}/{tag}: compiled fixture differs from frozen slots')
                score = _score_run(path,fixture,arrays['exact_shards'][s,i],manifest[i],ids,moduli,GRAPH[arm][4],
                                   _independent_trace)
                if not _compare_metrics(score,recorded['arms'][arm][name]['runs'][tag]):
                    raise ValueError(f'{arm}/{name}/{tag}: independent score differs')
                runs[tag] = score
            arms[arm][name] = dict(compilation=metadata,runs=runs)
            lines.append(f'{arm}/{name}: 4 decodes and 24 native Boot events passed')
    full = _reconstruct(evidence,manifest,arrays)
    for tag,parts in full.items():
        for kind,row in parts.items():
            if not _compare_metrics(row,recorded['reconstruction'][tag][kind]):
                raise ValueError(f'{tag}/{kind}: reconstructed score differs')
    verified = stage_verdict(arms,full,signature)
    fields = ('status','gates','original_tolerance_passed_count','formal_security','template')
    if any(verified[k] != recorded[k] for k in fields):
        raise ValueError('Independent verdict differs from recorded evidence')
    lines.extend(('7 zero-compile template bindings passed','4 complete reconstructions passed',verified['status']))
    with (root/'a800-verification.log').open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    mac,a800 = commands.add_parser('mac'),commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for name in ('output','model','weights','r23a'):
        mac.add_argument('--'+name,type=absolute,required=True)
    mac.add_argument('--component',choices=COMPONENTS)
    for name in ('root','hecate-opt','runner'):
        a800.add_argument('--'+name,type=absolute,required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('R23b Mac workers require the Mac RSS guard')
    args.output.mkdir(parents=True,exist_ok=True)
    return _worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

"""Prepare and run the frozen R15b BERT Layer 0 pilot on the existing A800."""

import argparse
from collections import Counter
import csv
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import r15b_a800_resnet20_eval as r15b
else:
    import r15b_a800_resnet20_eval as r15b


TAGS = ('cal_0', 'heldout_short', 'heldout_mid', 'heldout_long')
TOKENS, WIDTH, SLOTS, BOOTS = 40, 128, 8192, 1400
PREFIX = 'lowered._hecate_bert_layer0'
MAX_VRAM_MIB = 31 * 1024
MAX_RUNTIME_S = 1800
MIN_FREE_MIB = 40960
ATOL, RTOL = 1e-5, 1e-4
TIMINGS = ('cold_seconds', 'online_execution_ms', 'boot_submission_ms',
           'compute_submission_including_boot_ms', 'bundle_read_ms', 'bundle_resident_bytes',
           'encode_submission_ms', 'gpu_encode_ms', 'communication_post_ms',
           'allocated_peak_bytes', 'gpu_peak_used_mib')
REAL_FIELDS = ('rel_l2_real_all_tokens', 'rel_l2_real_active_tokens',
               'max_abs_real_active_tokens', 'max_abs_real_all_slots',
               'padding_max_real', 'padding_max_imag')


class PilotStop(RuntimeError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def select_bert_pilot_samples(calibration, cal_mask, heldout, held_mask, sample_ids):
    from .r14m2b_gpu_pilot import select_bert_indices

    positions = (
        select_bert_indices(calibration, cal_mask, split='calibration')[:1],
        select_bert_indices(heldout, held_mask, split='heldout'),
    )
    selected = []
    for split, ids, mask, entries in zip(('calibration', 'heldout'), (calibration, heldout),
                                          (cal_mask, held_mask), positions, strict=True):
        for pos in entries:
            index = ids[pos]
            selected.append(dict(split=split, index=index, position=pos,
                                 sample_id=sample_ids[index], tokens=int(mask[pos].sum())))
    if len({row['index'] for row in selected}) != 4 or len({row['sample_id'] for row in selected}) != 4:
        raise ValueError('Expected four distinct SST-2 samples')
    return {tag: row for tag, row in zip(TAGS, selected, strict=True)}


def evaluate_bert_decoded_outputs(fixture, decoded, tokens):
    expected, outputs = fixture['expected_outputs'], decoded['outputs']
    names = [f'output_{i}' for i in range(TOKENS)]
    if (not 1 <= tokens <= TOKENS or [row['name'] for row in expected] != names
            or [row['name'] for row in outputs] != names):
        raise ValueError('Expected forty ordered BERT Layer 0 output ciphertexts')
    ref = np.asarray([row['values'] for row in expected], dtype=np.float64)
    real = np.asarray([row['real'] for row in outputs], dtype=np.float64)
    imag = np.abs(np.asarray([row['imaginary'] for row in outputs], dtype=np.float64))
    if any(x.shape != (TOKENS, SLOTS) or not np.isfinite(x).all() for x in (ref, real, imag)):
        raise ValueError('Expected forty complete, finite decoded BERT output rows')
    if np.any(ref[:, WIDTH:] != 0.0):
        raise ValueError('BERT reference padding must be zero')
    real = np.abs(real-ref)
    j_real, j_imag = real/(ATOL+RTOL*np.abs(ref)), imag/ATOL
    joint = np.maximum(j_real, j_imag)

    def relative(count):
        base, difference = ref[:count, :WIDTH], real[:count, :WIDTH]
        return float(np.linalg.norm(difference)/max(np.linalg.norm(base), 1e-12))

    def describe(index):
        token, slot = divmod(int(index), SLOTS)
        return dict(output=names[token], token=token, slot=slot, is_padding_slot=slot >= WIDTH,
                    active_token=token < tokens, value=float(joint[token, slot]),
                    component='real' if j_real[token, slot] >= j_imag[token, slot] else 'imag')

    token_errors = [dict(token=t, active_token=t < tokens,
                         max_real_valid=float(real[t,:WIDTH].max()),
                         max_imag_valid=float(imag[t,:WIDTH].max()),
                         max_real_padding=float(real[t,WIDTH:].max()),
                         max_imag_padding=float(imag[t,WIDTH:].max()),
                         bad_slots=int(np.count_nonzero(joint[t] > 1)))
                    for t in range(TOKENS)]
    flat = joint.ravel()
    top = np.argsort(-flat, kind='stable')[:50]
    re, im = float(j_real.max()), float(j_imag.max())
    metrics = dict(rel_l2_real_all_tokens=relative(TOKENS), rel_l2_real_active_tokens=relative(tokens),
                   max_abs_real_active_tokens=float(real[:tokens,:WIDTH].max()),
                   max_abs_real_all_slots=float(real.max()),
                   max_abs_imag_active_tokens=float(imag[:tokens,:WIDTH].max()),
                   max_abs_imag_all_slots=float(imag.max()), padding_max_real=float(real[:,WIDTH:].max()),
                   padding_max_imag=float(imag[:,WIDTH:].max()), J_real=re, J_imag=im, J=max(re,im),
                   imag_to_real_J_ratio=im/max(re,1e-12), dominant_component='real' if re >= im else 'imag',
                   worst_normalized_slot=describe(top[0]), bad_real=int(np.count_nonzero(j_real > 1)),
                   bad_imaginary=int(np.count_nonzero(j_imag > 1)), bad_slots=int(np.count_nonzero(joint > 1)),
                   slots=TOKENS*SLOTS, original_tolerance_passed=max(re,im) <= 1)
    return metrics, dict(tokens=token_errors, worst_slots=[describe(x) for x in top])


def verify_native_edges(source, compiled, plan, earth, audited, *, expected_boots=BOOTS):
    rows = {row['agent_node']: row for row in earth}
    if (len(earth) != expected_boots or len(rows) != expected_boots or len(audited) != expected_boots
            or set(rows) != set(source[3]) or {item['agent_node'] for item in audited} != set(rows)):
        raise ValueError('Frozen, emitted and compiled Boot identities differ')
    values = {str(row['id']): row for row in plan['values']}
    output_scales = [float(values[str(key)]['scale_log2']) for key in plan['final_outputs']]
    if (len(output_scales) != TOKENS or not all(abs(x-40.0) <= 1e-6 for x in output_scales)):
        raise ValueError('Expected 40 compiled BERT outputs at S40')
    verified = []
    for item in audited:
        node = item['agent_node']
        row, before = rows[node], source[3][node]
        output = str(item['output_id'])
        after = values[output]
        scale = item['input_scale_log2']
        drift = abs(scale-before['input_scale'])
        k = row.get('atten_k', 0)
        if (not 4 <= before['input_level'] == row['emitter_input_level'] == item['input_level'] <= 49
                or not (drift <= 1e-6 and abs(scale-40.0) <= 1e-6)
                or not before['output_level'] == after['level'] == 22
                or not before['output_scale'] == after['scale_log2'] == 45.0
                or type(k) is not int or not 0 <= k <= 6):
            raise ValueError(f'BERT Boot {node} changed level, scale or attenuation contract')
        before_tail = r15b.restored_value(source, before['name'], k)
        after_tail = r15b.restored_value(compiled, compiled[2][output], k)
        left = r15b.frontier(source[0],source[1],source[4],before_tail)
        right = r15b.frontier(compiled[0],compiled[1],compiled[4],after_tail)
        if left != right:
            raise ValueError(f'BERT Boot {node} changed compiled consumer edges')
        verified.append(dict(item, atten_k=k, earth_input=row['earth_input'], consumer_edges_match=True,
                             consumer_edges=[(*edge, count) for edge, count in sorted(left.items())],
                             scale_drift_log2=drift, output_level=22, output_scale_log2=45.0))
    return dict(boots=verified, output_scales=output_scales, output_scale_ok=True,
                all_consumer_edges_match=True, max_scale_drift=max(x['scale_drift_log2'] for x in verified))


def _stats(values):
    return dict(median=float(np.median(values)), p95=float(np.quantile(values, .95)), max=float(max(values)))


def summarize_runs(runs):
    held = [row for row in runs if row['tag'] != 'cal_0']
    complete_holdout = {row['tag'] for row in held} == set(TAGS[1:])
    stats = {field:_stats([row[field] for row in held]) for field in (*REAL_FIELDS, *TIMINGS)} if held else {}
    l2 = stats.get('rel_l2_real_all_tokens')
    tier2 = None
    if complete_holdout:
        tier2 = bool(l2['median'] <= 1e-3 and l2['p95'] <= 2.5e-3
                     and stats['padding_max_real']['max'] < 1e-5 and stats['padding_max_imag']['max'] < 1e-5)
    passes = sum(row['original_tolerance_passed'] for row in runs)
    return dict(tier2_reference=dict(passed=tier2, heldout_stats=stats, heldout_complete=complete_holdout),
                imag_and_dominance=[{key: row[key] for key in ('tag', 'J_real', 'J_imag',
                    'dominant_component','max_abs_imag_active_tokens','max_abs_imag_all_slots',
                    'imag_to_real_J_ratio','worst_normalized_slot','peak_diagnostics')} for row in runs],
                legacy_tolerance=dict(verdict='PASS' if len(runs) == passes == 4 else
                    'FAIL' if passes < len(runs) else 'UNMEASURED', passed_samples=passes, tested_samples=len(runs),
                    heldout_passed=sum(row['original_tolerance_passed'] for row in held), heldout_tested=len(held)),
                security_admission='NOT_MET')


def _partition(calibration_dir):
    info = r15b.read(calibration_dir/'model_info.json')['split']
    source = r15b.read(calibration_dir/'source.json')['partition']
    for split in (info, source):
        if ((split['version'],split['seed']) != ('sst2-native-v1',20261024)
                or split['calibration'] != list(range(1000)) or split['heldout'] != list(range(1000,2000))):
            raise ValueError('Expected the frozen SST-2 calibration and held-out source')
    if info['sample_ids'][:2000] != source['sample_ids'][:2000]:
        raise ValueError('SST-2 authorized sample identities differ')
    return info


def _read_samples(path):
    with np.load(path, allow_pickle=False) as data:
        emb, mask = data['inputs_embeds'], data['attention_mask']
    if emb.shape != (1000,TOKENS,WIDTH) or not np.isfinite(emb).all():
        raise ValueError(f'{path.name}: expected the original 1,000 finite embeddings')
    return emb, mask


def _peak_entries(peaks, attenuation):
    entries = [dict(agent_node=node,k=k,raw_peak=float(peaks[node]),
                    peak_after_attenuation=math.ldexp(float(peaks[node]),-k))
               for node,k in attenuation.items()]
    ordered = sorted(entries, key=lambda row: (-row['peak_after_attenuation'],row['agent_node']))
    return dict(boot_sites=len(entries), max_raw_peak=max(x['raw_peak'] for x in entries),
                max_peak_after_attenuation=ordered[0]['peak_after_attenuation'],
                sites_over_0p90=sum(x['peak_after_attenuation'] > .90 for x in entries),
                sites_over_1p50=sum(x['peak_after_attenuation'] > 1.50 for x in entries), worst_five=ordered[:5])


def prepare(args):
    from ..cost import POSEIDON_GPU_NATIVE_PROFILE
    from ..dsl.parser import parse
    from ..dsl.typecheck import referenced_weights
    from ..export.gpu_preflight import check_repack_semantics, frozen_plain_forward
    from ..lower import lower
    from ..plan import collect_calibration_peaks, record_dag
    from .r14m2b_gpu_pilot import _cpu_peak, bert_layer0, frozen_table

    output = args.output.resolve()
    info = _partition(args.calibration_dir)
    cal, held = _read_samples(args.calibration_dir/'calibration.npz'), _read_samples(args.heldout_npz)
    selected = select_bert_pilot_samples(info['calibration'], cal[1], info['heldout'], held[1], info['sample_ids'])
    if (selected['cal_0']['index'],selected['cal_0']['sample_id'],selected['cal_0']['tokens']) != (2,'train:59157',8):
        raise ValueError('Unexpected cal_0 identity')
    layer, prelude = bert_layer0(parse(r15b.read(args.bert_finalist)['source']))
    frozen = parse((args.package/'program.ptdsl').read_text())
    approximation = r15b.read(args.package/'config/approximations.json')
    names = referenced_weights(layer) | referenced_weights(prelude)
    with np.load(args.full_weights,allow_pickle=False) as data:
        weights = {name:data[name] for name in names}
    with np.load(args.layer_weights,allow_pickle=False) as data:
        if set(data.files) != referenced_weights(layer) or any(not np.array_equal(data[name],weights[name])
                                                                 for name in data.files):
            raise ValueError('Frozen layer and prelude weight sources differ')
    check_repack_semantics(layer, frozen, weights, approximation, expected_output_blocks=[WIDTH]*TOKENS)
    plan = r15b.read(args.package/'config/refresh_plan.json')
    boot_rows = r15b.read(args.trace/'agent_boot_trace.json')
    frozen_k = {int(node): k for node,k in plan['boot_atten_k'].items()}
    attenuation = {row['agent_node']:row.get('atten_k',0) for row in boot_rows}
    if (len(boot_rows) != plan['boots'] or len(attenuation) != BOOTS or plan['levels']['scale_mode'] != 'native'
            or frozen_k != {node:k for node,k in attenuation.items() if k}):
        raise ValueError('The trace and frozen R15b plan disagree on Boot or attenuation')
    dag, recorder, _ = record_dag(lambda backend: lower(frozen, weights, backend,
        frozen_approximations=approximation), SLOTS, frontend_normalize=True, profile=POSEIDON_GPU_NATIVE_PROFILE)
    if (recorder.call_count != plan['calls']
            or not all(0 <= node < len(dag.kind) for node in attenuation)):
        raise ValueError('Peak collection call tape differs from the frozen plan')

    stage = output/'stage'
    stage.mkdir()
    shutil.copytree(args.package, stage/'package', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(args.trace, stage/'trace')
    shutil.copyfile(Path(__file__),stage/'r16a_a800_bert_pilot.py')
    shutil.copyfile(Path(r15b.__file__),stage/'r15b_a800_resnet20_eval.py')
    sys.path.insert(0,str(stage/'package'))
    fixture_module = importlib.import_module('poseidon_gpu_fixture')
    rows = {}
    prelude_approx = frozen_table(prelude)
    for tag, item in selected.items():
        directory = stage/'samples'/tag
        directory.mkdir(parents=True)
        pos = item['position']
        data = cal if item['split'] == 'calibration' else held
        mask = data[1][pos:pos+1]
        emb, _, _ = frozen_plain_forward(prelude, weights, prelude_approx,
            dict(inputs_embeds=data[0][pos:pos+1],attention_mask=mask))
        inputs = dict(emb=emb[0],attention_mask=mask)
        reference, _, _ = frozen_plain_forward(layer, weights, approximation, inputs)
        np.savez(directory/'inputs.npz',**inputs)
        np.savez(directory/'reference.npz',v15=reference[0])
        fixture = fixture_module.make_fixture(args.layer_weights, directory/'inputs.npz', directory/'reference.npz')
        if ([row['name'] for row in fixture['inputs']] != [f'input_{i}' for i in range(41)]
                or [row['name'] for row in fixture['expected_outputs']] != [f'output_{i}' for i in range(TOKENS)]
                or np.any(np.asarray([row['values'] for row in fixture['expected_outputs']])[:,WIDTH:] != 0)):
            raise ValueError(f'{tag}: wrong ciphertext interface or nonzero reference padding')
        r15b.write(directory/'fixture.json',fixture)
        peaks = collect_calibration_peaks(frozen,weights,inputs,recorder=recorder,inner=dag,
                                         frozen_approximations=approximation)
        rows[tag] = dict(item,**_peak_entries(peaks,attenuation))
        if _cpu_peak() > 4*2**30:
            raise RuntimeError('Fixture preparation exceeded 4 GiB RSS')
        print(tag,rows[tag],flush=True)
        del peaks, fixture, reference, emb, inputs
    summary = dict(samples=rows, peak_rss_bytes=_cpu_peak(), boot_sites=BOOTS,
                   math_equivalence=True, reference_padding_zero=True)
    r15b.write(stage/'mac-fixtures-summary.json',summary)
    r15b.write(output/'mac-fixtures-summary.json',summary)


def compile_layer(root):
    package, trace, compiled = root/'package', root/'trace', root/'compiled'
    hecate = shutil.which('hecate-opt')
    if not hecate or compiled.exists():
        raise PilotStop('R16A_BLOCKED_COMPILE', 'Expected the locked compiler and a fresh compile directory')
    temp = root/'tmp'
    temp.mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        command = [sys.executable,str(package/'compile_model.py'),'--hecate-opt',hecate,
                   '--input',str(trace/'trace_model.mlir.gz'),'--output-dir',str(compiled)]
        with (root/'compile.log').open('x') as log:
            process = subprocess.Popen(command,env=dict(os.environ,TMPDIR=str(temp)),
                                       stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                code = process.wait(timeout=1800)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
                raise
        if code:
            raise subprocess.CalledProcessError(code,command)
        compile_s = time.monotonic()-start
        plan = r15b.read(compiled/(PREFIX+'.runtime-plan.json'))
        bundle_bytes = r15b.bundle_size(compiled/(PREFIX+'.bundle'))
        memory_file = compiled/(PREFIX+'.memory.json')
        memory = r15b.read(memory_file) if memory_file.is_file() else {}
        peak = max((item['peak_bytes'] for item in memory.get('places',())
                    if item['place']['kind'] == 'device'),default=None)
    except (OSError, ValueError, subprocess.SubprocessError, KeyError) as exc:
        raise PilotStop('R16A_BLOCKED_COMPILE',str(exc)) from exc
    ops = Counter(step['op'] for phase in ('initialization','execution','finalization')
                  for step in plan[phase] if step.get('op') is not None)
    compiled_summary = dict(compile_s=compile_s,bundle_bytes=bundle_bytes,
                            planned_peak_device_bytes=peak,operator_counts=dict(ops))
    r15b.write(root/'compiled-summary.json',compiled_summary)
    if not 0 < bundle_bytes <= 8*2**30 or (peak is not None and peak > 31*2**30):
        raise PilotStop('S0-VRAM-EXCEEDED','The compiled allocation report or bundle exceeded the R16a limit')
    return compiled_summary


def audit_layer(root):
    from poseidon_gpu_boot import audit_plan

    trace, compiled = root/'trace',root/'compiled'
    try:
        start = time.monotonic()
        plan = r15b.read(compiled/(PREFIX+'.runtime-plan.json'))
        spec = r15b.read(root/'package/config/operator-spec.json')
        earth = r15b.read(trace/'agent_boot_trace.json')
        source_file, lowered = trace/'trace_model.mlir.gz',compiled/'lowered.mlir'
        rows = audit_plan(lowered,plan,spec,earth)
        audit = verify_native_edges(r15b.graph(source_file),r15b.graph(lowered),plan,earth,rows)
        audit['audit_s'] = time.monotonic()-start
        r15b.write(root/'bert-r15b-audit.json',audit)
        return audit
    except (OSError,ValueError,KeyError,OverflowError) as exc:
        raise PilotStop('R16A_BLOCKED_AUDIT',str(exc)) from exc


def enforce_run_limits(elapsed, peak_mib, *, limit_memory=True):
    if limit_memory and peak_mib > MAX_VRAM_MIB:
        raise PilotStop('S0-VRAM-EXCEEDED',f'{peak_mib} MiB sampled on the device')
    if elapsed > MAX_RUNTIME_S:
        raise PilotStop('S0-RUNTIME-BUDGET',f'{elapsed:.3f} seconds elapsed')


def cleanliness(run, classify, *, expected_boots=BOOTS, min_free_mib=MIN_FREE_MIB):
    result = classify(run, expected_native_boots=expected_boots, min_free_vram_mib=min_free_mib)
    result['original_tolerance_passed'] = bool(run['original_tolerance_passed'])
    return result


def _recorded_peak(stream, current):
    while True:
        cursor = stream.tell()
        line = stream.readline()
        if not line.endswith('\n'):
            stream.seek(cursor)
            return current
        if line.strip():
            current = max(current,r15b.gpu_row(line)['memory_used_mib'])


def _execute_runner(command, directory, *, limit_memory=True):
    memory = directory/'gpu-memory.csv'
    start = time.monotonic()
    with memory.open('x') as samples,(directory/'runner.log').open('x') as log:
        monitor = subprocess.Popen(r15b.GPU_QUERY+['-lms','100'],stdout=samples,stderr=log)
        try:
            process = subprocess.Popen(command,stdout=log,stderr=log)
            try:
                peak = 0
                with memory.open() as stream:
                    while process.poll() is None:
                        peak = _recorded_peak(stream,peak)
                        enforce_run_limits(time.monotonic()-start,peak,limit_memory=limit_memory)
                        time.sleep(.1)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)
    elapsed = time.monotonic()-start
    samples = r15b.gpu_samples(memory)
    if not samples:
        raise PilotStop('R16A_BLOCKED_RUNTIME','Missing GPU memory measurements')
    peak = max(row['memory_used_mib'] for row in samples)
    enforce_run_limits(elapsed,peak,limit_memory=limit_memory)
    return process.returncode,elapsed,peak


def run_sample(root, tag, sample, audit, compile_s, runner, io_mode, *, waterline=None):
    from poseidon_gpu_fixture import check_fixture, classify_standard_run, security_preflight

    directory = root/'runs'/tag
    before = r15b.gpu_snapshot()
    min_free = MIN_FREE_MIB if waterline is None else 0
    if before['memory_free_mib'] < min_free or before['utilization_percent'] > 5:
        raise PilotStop('R16A_BLOCKED_ALLOCATION',f'{tag} did not start on an idle A800: {before}')
    directory.mkdir(parents=True)
    compiled = root/'compiled'
    fixture = root/'samples'/tag/'fixture.json'
    spec = root/'package/config/operator-spec.json'
    if waterline is not None:
        expected = r15b.read(fixture)
        expected['waterline'] = waterline
        fixture = directory/'runtime-fixture.json'
        r15b.write(fixture,expected)
    command = [runner,str(compiled/(PREFIX+'.runtime-plan.json')),str(spec),str(fixture),
               str(directory/'report.json'),str(directory/'decoded.json'),
               '--bundle',str(compiled/(PREFIX+'.bundle')),'--backend','auto',
               '--native-boot-workspace-bytes','1073741824','--trace',str(directory/'gpu.csv')]
    code,elapsed,peak = _execute_runner(command,directory,limit_memory=waterline is None)
    after = r15b.gpu_snapshot()
    r15b.write(directory/'execution.json',dict(runner_exit=code,elapsed_seconds=elapsed,
               gpu_before=before,gpu_after=after,gpu_peak_used_mib=peak))
    try:
        report = r15b.read(directory/'report.json')
        if code not in (0,1) or report['stage'] != 'complete':
            raise ValueError(f'Runner exit={code}, stage={report["stage"]}: {report.get("error")}')
        if waterline is not None and report.get('waterline') != waterline:
            raise ValueError('The runner did not apply the requested Waterline memory settings')
        trace, = directory.glob('gpu.csv.rank*.csv')
        expected, decoded = r15b.read(fixture),r15b.read(directory/'decoded.json')
        with trace.open() as stream:
            verified = check_fixture(expected,report,decoded,audit,csv.DictReader(stream))
        security = security_preflight(r15b.read(spec),report)
        if (report['devices'][0]['uuid'] != r15b.UUID or not security['matching_runtime_context']
                or security['reported_qp_product_bits'] != 1740):
            raise ValueError('Runtime security or GPU identity differs from the frozen experiment')
        metrics, token_errors = evaluate_bert_decoded_outputs(expected,decoded,sample['tokens'])
        timing = report['runtime_timing']
        allocation, = report['device_measurements']
        metrics.update({key:timing[key] for key in TIMINGS if key in timing})
        metrics.update(tag=tag,compile_s=compile_s,stage=report['stage'],runner_exit=code,
            elapsed_seconds=elapsed,cold_seconds=report['main_entry_to_all_outputs_ms']/1000,
            runtime_plan_seconds=report['runtime_ms']/1000,online_seconds=timing['online_execution_ms']/1000,
            gpu_encode_ms=allocation['gpu_encode_ms'],
            allocated_peak_bytes=allocation['allocated_peak_bytes'],gpu_peak_used_mib=peak,
            gpu_before=before,gpu_after=after,native_boot_calls=verified['native_boot_calls'],
            decoded_complete=True,security=security,security_admission='NOT_MET',
            key_generation_ms=report.get('key_generation_ms'),gpu_api_setup_ms=report.get('gpu_api_setup_ms'),
            input_encryption_ms=report.get('input_encryption_ms'),tokens=sample['tokens'],
            sample_id=sample['sample_id'],index=sample['index'],peak_diagnostics=sample,
            io_mode='nonresident_or_local' if not timing['bundle_resident_bytes'] else io_mode)
    except (OSError,ValueError,KeyError) as exc:
        raise PilotStop('R16A_BLOCKED_RUNTIME',f'{tag}: {exc}') from exc
    metrics['cleanliness'] = cleanliness(metrics,classify_standard_run,min_free_mib=min_free)
    r15b.write(directory/'token-errors.json',token_errors)
    r15b.write(directory/'metrics.json',metrics)
    print(tag,metrics['cleanliness'],metrics['online_execution_ms'],metrics['J'],flush=True)
    return metrics


def _time_remaining():
    text = subprocess.check_output(['squeue','-h','-j',r15b.JOB,'-o','%L'],text=True,timeout=15).strip()
    if text == 'UNLIMITED':
        return math.inf
    match = re.fullmatch(r'(?:(\d+)-)?(\d+(?::\d+){1,2})',text)
    if match is None:
        return 0
    seconds = sum(int(value)*60**place for place,value in enumerate(reversed(match[2].split(':'))))
    return int(match[1] or 0)*86400+seconds


def _journal(root, result):
    path = root/'runs.jsonl'
    saved = [json.loads(line)['tag'] for line in path.read_text().splitlines()] if path.exists() else []
    if result['tag'] not in saved:
        with path.open('a') as stream:
            stream.write(json.dumps(result,allow_nan=False)+'\n')
            stream.flush()
            os.fsync(stream.fileno())


def run(root, *, resume=False, waterline=None):
    sys.path.insert(0,str(root/'package'))
    summary = dict(status='R16A_RUNNING',job=r15b.JOB,device=r15b.UUID,runs=[],new_slurm_jobs=0)
    retry_root = root/'failed-attempts'
    try:
        try:
            if waterline is None:
                r15b.assert_allocation(root)
            else:
                if (os.environ.get('SLURM_JOB_ID') != r15b.JOB
                        or subprocess.check_output(['hostname','-s'],text=True).strip() != 'gpu4'
                        or shutil.disk_usage(root).free < 10*2**30):
                    raise RuntimeError('Expected current job on gpu4 and 10 GiB free disk')
                r15b.gpu_snapshot()
            if not (runner := shutil.which('poseidon_runtime_gpu_qwen_e2e')):
                raise RuntimeError('The locked GPU runner is unavailable')
        except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:
            raise PilotStop('R16A_BLOCKED_ALLOCATION',str(exc)) from exc
        if waterline is not None:
            summary['runtime_waterline'] = waterline
            for key in ('POSEIDON_GPU_RUNTIME_MAXIMUM_POOL_MB','POSEIDON_GPU_RUNTIME_INITIAL_POOL_MB'):
                os.environ.pop(key,None)
        os.environ['POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES'] = str(
            2*2**30 if waterline is None else waterline['host_budget_bytes'])
        samples = r15b.read(root/'mac-fixtures-summary.json')['samples']
        if resume:
            if not all((root/f).is_file() for f in ('compiled-summary.json','bert-r15b-audit.json')):
                raise PilotStop('R16A_BLOCKED_AUDIT','Resume requires prior completed compilation and audit')
            compiled, audit = (r15b.read(root/f) for f in ('compiled-summary.json','bert-r15b-audit.json'))
            if (len(audit['boots']) != BOOTS or not audit['all_consumer_edges_match']
                    or not audit['output_scale_ok']):
                raise PilotStop('R16A_BLOCKED_AUDIT','Resume audit does not satisfy R16a')
        else:
            compiled = compile_layer(root)
            summary['compile'] = compiled
            audit = audit_layer(root)
        summary['compile'] = compiled
        summary['audit'] = {key:audit[key] for key in ('audit_s','output_scale_ok',
                                'all_consumer_edges_match','max_scale_drift')}
        summary['audit']['boot_sites'] = len(audit['boots'])
        summary['io_mode'] = 'resident'
        retries = len(list(retry_root.glob('*')))
        for tag in TAGS:
            case = root/'runs'/tag
            while True:
                if case.exists():
                    if not (case/'metrics.json').is_file():
                        raise PilotStop('R16A_BLOCKED_RUNTIME',f'{tag} has an unfinished attempt; retained in place')
                    result = r15b.read(case/'metrics.json')
                else:
                    print(f'{tag} starting',flush=True)
                    result = run_sample(root,tag,samples[tag],audit,compiled['compile_s'],runner,
                                        summary['io_mode'],waterline=waterline)
                if result['cleanliness']['clean']:
                    _journal(root,result)
                    summary['runs'].append(result)
                    break
                if retries >= 2 or (retry_root/tag).exists():
                    raise PilotStop('R16A_BLOCKED_RUNTIME',f'{tag} exhausted the unclean run retry budget')
                retry_root.mkdir(exist_ok=True)
                case.rename(retry_root/tag)
                retries += 1
            summary['io_mode'] = result['io_mode']
            if tag == 'cal_0' and result['elapsed_seconds'] > 900 and _time_remaining() < 3*result['elapsed_seconds']+60:
                summary['status'] = 'R16A_CAL0_ONLY_TIME_BUDGET'
                break
        else:
            summary['status'] = 'R16A_A800_PASS'
    except PilotStop as exc:
        summary.update(status=exc.code,error=str(exc))
    finally:
        summary.update(summarize_runs(summary['runs']))
        r15b.write(root/'summary.json',summary)
    print(summary['status'],flush=True)
    return 0 if summary['status'] in ('R16A_A800_PASS','R16A_CAL0_ONLY_TIME_BUDGET') else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','run'),required=True)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--runtime-waterline',type=Path,help='Use the allocation budgets in this JSON for a resumed run')
    inputs = ('output','package','trace','layer-weights','full-weights','bert-finalist','calibration-dir','heldout-npz')
    for name in inputs:
        parser.add_argument('--'+name,type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'prepare':
        if any(getattr(args,name.replace('-','_')) is None for name in inputs):
            parser.error('prepare requires all frozen package, trace, weight and sample paths')
        prepare(args)
        return 0
    if args.root is None:
        parser.error('run requires --root')
    if args.runtime_waterline is not None and not args.resume:
        parser.error('runtime Waterline overrides require an already audited artifact and --resume')
    waterline = None if args.runtime_waterline is None else r15b.read(args.runtime_waterline)
    return run(args.root.resolve(), resume=args.resume, waterline=waterline)


if __name__ == '__main__':
    raise SystemExit(main())

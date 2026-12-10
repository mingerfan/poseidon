"""Compile, audit and benchmark the frozen ResNet pair in Slurm job 5473110."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import time

JOB = '5473110'
UUID = 'GPU-21616b34-a1bb-784e-75e0-d6946eed12b6'
PREFIX = 'lowered._hecate_resnet20'
GPU_QUERY = ['nvidia-smi', '--query-gpu=uuid,memory.used,memory.free,utilization.gpu',
             '--format=csv,noheader,nounits']
ORDER = [('old', 1), ('new', 1), ('old', 2), ('new', 2), ('old', 3), ('new', 3)]
TRANSPORT = {'ckks.modswitchc', 'ckks.rescalec', 'ckks.relinearize', 'dist.transfer'}
SCALE = re.compile(r'runtime\.scale_log2 = ([^ ]+) : f64')
POLY = re.compile(r'!ckks\.poly<(\d+) \* (\d+) \* (\d+)>')
BOOT_TAG = re.compile(r'poseidon_agent_boot_(\d+)')

TIMINGS = ('online_execution_ms', 'boot_submission_ms', 'compute_submission_including_boot_ms',
           'bundle_read_ms', 'bundle_resident_bytes', 'encode_submission_ms', 'communication_post_ms')


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    temp = path.with_suffix('.tmp')
    with temp.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def gpu_row(raw):
    uuid, used, free, util = [x.strip() for x in raw.strip().split(',')]
    if uuid != UUID:
        raise ValueError(f'Wrong A800 UUID {uuid}')
    return dict(uuid=uuid, memory_used_mib=int(used), memory_free_mib=int(free), utilization_percent=int(util))


def gpu_samples(path):
    with path.open() as stream:
        return [gpu_row(line) for line in stream if line.endswith('\n') and line.strip()]


def gpu_snapshot():
    return gpu_row(subprocess.check_output(GPU_QUERY, text=True, timeout=10))


def assert_allocation(root):
    if os.environ.get('SLURM_JOB_ID') != JOB or subprocess.check_output(['hostname', '-s'], text=True).strip() != 'gpu4':
        raise RuntimeError('Expected existing Slurm job 5473110 on gpu4')
    gpu = gpu_snapshot()
    if gpu['memory_free_mib'] < 40960 or shutil.disk_usage(root).free < 10*2**30:
        raise RuntimeError('Current A800 step lacks 40 GiB free VRAM or 10 GiB of disk')


def compile_new(root):
    directory = root/'new'/'compiled'
    if directory.exists():
        raise FileExistsError('Use a fresh directory for the new compile')
    (root/'tmp').mkdir(exist_ok=True)
    environment = dict(os.environ, TMPDIR=str(root/'tmp'))
    command = [sys.executable, str(root/'package/compile_model.py'), '--hecate-opt', shutil.which('hecate-opt'),
               '--input', str(root/'new/trace_model.mlir.gz'), '--output-dir', str(directory)]
    start = time.monotonic()
    with (root/'new-compile.log').open('x') as log:
        subprocess.run(command, env=environment, stdout=log, stderr=log, check=True, timeout=600)
    return directory, time.monotonic()-start


def graph(path):
    from poseidon_gpu_boot import _operation, _VALUE_ID

    nodes, users, ids, raw_sites, types, exits = {}, defaultdict(list), {}, {}, {}, []
    stream = gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()
    with stream:
        for line in stream:
            parsed = _operation(line)
            if parsed is None:
                stripped = line.lstrip()
                if stripped.startswith(('return ', '"func.return"(')):
                    operands = stripped.split(' : ', 1)[0]
                    exits.extend(re.findall(r'%[\w.]+', operands))
                continue
            node, kind, args = parsed
            nodes[node] = (kind, args)
            for pos, arg in enumerate(args):
                users[arg].append((node, pos))
            for token in _VALUE_ID.findall(line):
                ids[token] = node
            scale = SCALE.search(line)
            if scale is not None:
                types[node] = float(scale[1])
            marker = BOOT_TAG.search(line)
            if path.suffix == '.gz' and kind == 'ckks.bootstrapc' and marker is not None:
                before, after = POLY.findall(line)
                raw_sites[int(marker[1])] = dict(name=node, input_level=int(before[2]),
                                                input_scale=types.get(args[0], float(before[1])),
                                                output_level=int(after[2]),
                                                output_scale=float(scale[1]))
    return nodes, users, ids, raw_sites, Counter(exits)


def restored_value(graph_data, node, k):
    nodes, users, _, _, _ = graph_data
    for _ in range(k):
        destinations = {user for user, _ in users[node]}
        if len(destinations) != 1:
            raise ValueError('Boot restoration branches early')
        target, = destinations
        if nodes[target] != ('ckks.addcc', (node, node)):
            raise ValueError('Boot restoration is not doubling')
        node = target
    return node


def frontier(nodes, users, outputs, start):
    """Fingerprint nontransport consumers and output uses of one Boot result."""
    pending = [start]
    seen = set()
    edges = Counter()
    while pending:
        value = pending.pop()
        if value in seen:
            continue
        seen.add(value)
        if outputs[value]:
            edges[('output', 0)] += outputs[value]
        for node, pos in users[value]:
            kind, _ = nodes[node]
            if kind in TRANSPORT:
                pending.append(node)
            else:
                edges[(kind, pos)] += 1
    return edges


def audit_pair_side(root, source, compiled, spec, count, *, native):
    from poseidon_gpu_boot import audit_plan

    evidence = read(source/'agent_boot_trace.json')
    rp = read(compiled/(PREFIX+'.runtime-plan.json'))
    rows = audit_plan(compiled/'lowered.mlir', rp, spec, evidence)
    if len(rows) != count:
        raise ValueError(f'Expected {count} compiled Boots')
    raw = graph(source/'trace_model.mlir.gz')
    placed = graph(compiled/'lowered.mlir')
    values = {str(row['id']): row for row in rp['values']}
    earth = {item['agent_node']: item for item in evidence}
    for item in rows:
        node = item['agent_node']
        expected = raw[3][node]
        after = values[str(item['output_id'])]
        source_scale = item['input_scale_log2']
        output = str(item['output_id'])
        delta = abs(source_scale - expected['input_scale'])
        if (expected['input_level'] != item['input_level'] or not 4 <= item['input_level'] <= 49
                or delta > 1e-6 or expected['output_level'] != after['level'] or after['level'] != 22
                or expected['output_scale'] != after['scale_log2'] or after['scale_log2'] != 45):
            raise ValueError(f'Boot {node} compiled level/scale differs from the frozen trace')
        if native and abs(source_scale - 40) > 1e-6:
            raise ValueError(f'Boot {node} compiled input is outside S40')
        attenuation = earth[node].get('atten_k', 0)
        raw_end = restored_value(raw, expected['name'], attenuation)
        lowered_end = restored_value(placed, placed[2][output], attenuation)
        before = frontier(raw[0], raw[1], raw[4], raw_end)
        compiled_edges = frontier(placed[0], placed[1], placed[4], lowered_end)
        item.update(earth_input=earth[node]['earth_input'], scale_drift_log2=delta, output_level=after['level'],
                    output_scale_log2=after['scale_log2'],
                    source_consumer_edges=[(*edge, count) for edge, count in sorted(before.items())],
                    compiled_consumer_edges=[(*edge, count) for edge, count in sorted(compiled_edges.items())],
                    consumer_edges_match=before == compiled_edges)
    audit_path = root/('new-audit.json' if native else 'old-audit.json')
    output_scales = [values[str(value)]['scale_log2'] for value in rp['final_outputs']]
    output_ok = not native or all(abs(x-40) <= 1e-6 for x in output_scales)
    audit = dict(boots=rows, output_scales=output_scales, output_scale_ok=output_ok,
                 all_consumer_edges_match=all(row['consumer_edges_match'] for row in rows))
    write(audit_path, audit)
    if not output_ok or not audit['all_consumer_edges_match']:
        raise ValueError(f'Compiled consumer or output contract differs in {audit_path}')
    return audit


def bundle_size(bundle):
    return sum(path.stat().st_size for path in bundle.rglob('*') if path.is_file())


def prepare_io(root, old, new, probe):
    if probe['stage'] != 'complete':
        raise RuntimeError('Bundle resident probe did not complete')
    resident = probe['runtime_timing']['bundle_resident_bytes']
    if resident > 0:
        os.environ['POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES'] = '2147483648'
        return {'old': old, 'new': new}, dict(mode='resident', bytes=resident)
    os.environ.pop('POSEIDON_RUNTIME_BUNDLE_RESIDENT_BYTES', None)
    location = next((path for path in map(Path, ('/dev/shm', '/tmp'))
                     if shutil.disk_usage(path).free >= 10*2**30), None)
    if location is None:
        raise RuntimeError('No node-local disk with the required free space')
    directory = location/root.name
    directory.mkdir(mode=0o700)
    staged = {}
    for name, source in [('old', old), ('new', new)]:
        target = directory/name
        target.mkdir()
        shutil.copyfile(source/(PREFIX+'.runtime-plan.json'), target/(PREFIX+'.runtime-plan.json'))
        shutil.copytree(source/(PREFIX+'.bundle'), target/(PREFIX+'.bundle'))
        staged[name] = target
    return staged, dict(mode='node_local', directory=str(directory), bytes=0)


def run_encrypted(root, name, compiled, audit, fixture, spec_path, io_mode):
    import numpy as np
    from poseidon_gpu_fixture import check_fixture, classify_standard_run, security_preflight

    case = root/'runs'/name
    metrics_path = case/'metrics.json'
    if metrics_path.exists():
        return read(metrics_path)
    path = case/'gpu-memory.csv'
    if case.exists():
        # A recorder failure can leave a complete decoded run. Recover its
        # evidence without repeating the measured ciphertext execution.
        report = read(case/'report.json')
        if report['stage'] != 'complete':
            raise ValueError(f'{name}: prior attempt lacks a complete GPU report')
        samples = gpu_samples(path)
        before, after = samples[0], gpu_snapshot()
        elapsed = None
        partial = metrics_path.with_suffix('.tmp')
        if partial.exists():
            value = re.search(r'"elapsed_seconds": ([.eE+\-0-9]+)', partial.read_text())
            if value is not None:
                elapsed = float(value[1])
            partial.rename(case/'metrics-incomplete.txt')
        code = 0 if report.get('passed') else 1
    else:
        case.mkdir(parents=True)
        before = gpu_snapshot()
        if before['memory_free_mib'] < 40960 or before['utilization_percent'] > 5:
            raise RuntimeError(f'Busy GPU before {name}: {before}')
        args = [shutil.which('poseidon_runtime_gpu_qwen_e2e'), str(compiled/(PREFIX+'.runtime-plan.json')),
                str(spec_path), str(fixture), str(case/'report.json'), str(case/'decoded.json'),
                '--bundle', str(compiled/(PREFIX+'.bundle')), '--backend', 'auto',
                '--native-boot-workspace-bytes', '1073741824', '--trace', str(case/'gpu.csv')]
        print(f'{name} started', flush=True)
        with path.open('x') as samples, (case/'runner.log').open('x') as log:
            monitor = subprocess.Popen(GPU_QUERY+['-lms', '100'], stdout=samples, stderr=log)
            started = time.monotonic()
            process = subprocess.Popen(args, stdout=log, stderr=log)
            try:
                with path.open() as measurements:
                    while process.poll() is None:
                        while True:
                            cursor = measurements.tell()
                            line = measurements.readline()
                            if not line.endswith('\n'):
                                measurements.seek(cursor)
                                break
                            if line.strip() and gpu_row(line)['memory_used_mib'] > 31*1024:
                                raise RuntimeError(f'{name}: exceeded 31 GiB device memory')
                        if time.monotonic()-started > 600:
                            raise TimeoutError(f'{name}: ciphertext runner exceeded 600 seconds')
                        time.sleep(.1)
                elapsed = time.monotonic()-started
                code = process.returncode
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                monitor.terminate()
                monitor.wait(timeout=10)
        after = gpu_snapshot()
    used = [row['memory_used_mib'] for row in gpu_samples(path)]
    peak = max(used)
    if peak > 31*1024 or code not in (0, 1):
        raise RuntimeError(f'{name}: GPU resource or runner exit failure')
    report = read(case/'report.json')
    if report.get('stage') != 'complete':
        raise RuntimeError(f"{name}: {report.get('error', 'incomplete GPU execution')}")
    decoded = read(case/'decoded.json')
    expected = read(fixture)
    trace, = case.glob('gpu.csv.rank*.csv')
    with trace.open() as stream:
        metrics = check_fixture(expected, report, decoded, audit, csv.DictReader(stream))
    if report['devices'][0]['uuid'] != UUID:
        raise ValueError('Runner used the wrong device')
    secure = security_preflight(read(spec_path), report)
    timing = report['runtime_timing']
    if (not secure['matching_runtime_context'] or secure['reported_qp_product_bits'] != 1740
            or (io_mode == 'resident' and timing['bundle_resident_bytes'] <= 0)):
        raise ValueError('Runtime changed its frozen context or I/O policy')
    reference = np.asarray(expected['expected_outputs'][0]['values'])
    output = decoded['outputs'][0]
    real, imag = np.asarray(output['real']), np.asarray(output['imaginary'])
    delta = real-reference
    tolerance = 1e-5+1e-4*np.abs(reference)
    j = np.maximum(np.abs(delta)/tolerance, np.abs(imag)/1e-5)
    match = int(real[:10].argmax()) == int(reference[:10].argmax())
    errors = case/'slot-errors.csv'
    if errors.exists():
        with errors.open() as stream:
            recorded = [float(row['J']) for row in csv.DictReader(stream)]
        if len(recorded) != 8192 or not np.array_equal(recorded, j):
            raise ValueError(f'{name}: saved per-slot errors differ from independent evaluation')
    else:
        with errors.open('x') as stream:
            writer = csv.writer(stream)
            writer.writerow(['slot', 'reference', 'real_error', 'imaginary_error', 'J'])
            writer.writerows(zip(range(8192), reference, delta, imag, j, strict=True))
    allocation, = report['device_measurements']
    metrics.update(run=name, stage=report['stage'], runner_exit=code, decoded_complete=True,
                   gpu_before=before, gpu_after=after, elapsed_seconds=elapsed,
                   cold_seconds=report['main_entry_to_all_outputs_ms']/1000,
                   online_seconds=timing['online_execution_ms']/1000, runtime_plan_seconds=report['runtime_ms']/1000,
                   gpu_peak_used_mib=peak, samples=len(used), argmax_match=match,
                   failed_slots=int(np.count_nonzero(j > 1)), original_tolerance_passed=bool(max(j) <= 1),
                   security_admission='NOT_MET', security=secure,
                   gpu_encode_ms=allocation['gpu_encode_ms'], allocated_peak_bytes=allocation['allocated_peak_bytes'])
    metrics.update({field: timing[field] for field in TIMINGS})
    metrics['cleanliness'] = classify_standard_run(metrics, expected_native_boots=len(audit['boots']))
    write(case/'metrics.json', metrics)
    with (root/'runs.jsonl').open('a') as stream:
        stream.write(json.dumps(metrics, allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    print({k:metrics[k] for k in ('run', 'native_boot_calls', 'online_execution_ms', 'bundle_read_ms',
                                 'max_normalized_error', 'argmax_match')}, flush=True)
    if not metrics['cleanliness']['clean']:
        raise RuntimeError(f'{name}: runner failed the clean execution checks')
    return metrics


def summarise(result, baseline):
    rows = result['runs']
    fields = (*TIMINGS, 'gpu_encode_ms', 'allocated_peak_bytes', 'cold_seconds', 'gpu_peak_used_mib',
              'max_abs_error', 'max_imag_error', 'max_normalized_error', 'J_real')
    by_side = {side: {field:median(row[field] for row in rows if row['run'].startswith(side+'_'))
                      for field in fields} for side in ('old', 'new')}
    old, new = by_side['old'], by_side['new']
    result.update(medians=by_side, io_delta_ms=baseline['bundle_read_ms']-old['bundle_read_ms'],
                  online_delta_ms=old['online_execution_ms']-new['online_execution_ms'],
                  boot_submission_delta_ms=old['boot_submission_ms']-new['boot_submission_ms'],
                  compute_submission_delta_ms=(old['compute_submission_including_boot_ms']
                                              - new['compute_submission_including_boot_ms']),
                  argmax_matches=sum(row['argmax_match'] for row in rows),
                  original_tolerance_passes={side:sum(row['original_tolerance_passed'] for row in rows
                                                      if row['run'].startswith(side+'_'))
                                             for side in by_side})
    checks = dict(argmax=result['argmax_matches']==6,
                  performance=(result['online_delta_ms']>0 and result['boot_submission_delta_ms']>0
                               and result['compute_submission_delta_ms']>0 and result['io_delta_ms']>0),
                  error=(new['max_abs_error'] < min(old['max_abs_error'], .12457994217564305, 2.617686072576443)
                         and new['J_real'] < min(old['J_real'], 8588.605911314762, 87300.70582428125)))
    result['checks'] = checks
    result['status'] = 'R15B_A800_PASS' if all(checks.values()) else 'R15B_A800_TARGET_MISSED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--old', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    root, old = args.root.resolve(), args.old.resolve()
    assert_allocation(root)
    sys.path.insert(0, str(root/'package'))
    old_compiled = old/'old/compiled'
    new_plan = read(root/'package/config/refresh_plan.json')
    next_boots = new_plan['boots']
    spec_path = root/'package/config/operator-spec.json'
    spec = read(spec_path)
    if spec != read(old/'package/config/operator-spec.json'):
        raise ValueError('The two bundles must use the same frozen OperatorSpec')
    result = dict(status='R15B_A800_RUNNING', sample='train:0', slurm_job=JOB, gpu=UUID,
                  new_slurm_jobs=0, runs=[], security_admission='NOT_MET')
    try:
        probe = read(root/'resident-probe/report.json')
        result['resident_probe'] = probe['runtime_timing']
        baseline = read(old/'runs/old_1/report.json')['runtime_timing']
        result['nonresident_baseline'] = baseline
        if args.resume:
            previous = read(root/'summary.json')
            if not previous.get('audit_passed'):
                raise ValueError('Resume requires both completed compile audits')
            new_compiled, seconds = root/'new/compiled', previous['new_compile_s']
        else:
            new_compiled, seconds = compile_new(root)
        result['new_compile_s'] = seconds
        directories = {'old': old_compiled, 'new': new_compiled}
        for name, directory in directories.items():
            size = bundle_size(directory/(PREFIX+'.bundle'))
            if not 0 < size <= 8*2**30:
                raise RuntimeError(f'{name}: bundle outside 8 GiB admission')
            result[name+'_bundle_bytes'] = size
        if args.resume:
            audits = {side: read(root/f'{side}-audit.json') for side in ('old', 'new')}
            if any(not audit['all_consumer_edges_match'] or not audit['output_scale_ok'] for audit in audits.values()):
                raise ValueError('Resume found an incomplete compile audit')
        else:
            audits = {'old': audit_pair_side(root, old/'old', old_compiled, spec, 62, native=False),
                      'new': audit_pair_side(root, root/'new', new_compiled, spec, next_boots, native=True)}
        result['boot_counts'] = dict(old=62, new=next_boots)
        result['audit_passed'] = True
        staged, result['io'] = prepare_io(root, old_compiled, new_compiled, probe)
        fixture = old/'fixture.json'
        for side, index in ORDER:
            metrics = run_encrypted(root, f'{side}_{index}', staged[side], audits[side], fixture, spec_path,
                                    result['io']['mode'])
            result['runs'].append(metrics)
            write(root/'summary.json', result)
            time.sleep(1)
        summarise(result, baseline)
    except Exception as exc:
        result.update(status='R15B_A800_BLOCKED', error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        write(root/'summary.json', result)


if __name__ == '__main__':
    main()

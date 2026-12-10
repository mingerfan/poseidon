"""Local R15a comparison of frozen 8192-slot GPU plans and physical traces."""

import argparse
from collections import Counter
import ctypes
import gzip
import importlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import time

import numpy as np

from ..backends.refresh import RefreshBackend
from ..backends.streaming_count import StreamingCountBackend
from ..dsl.parser import parse
from ..dsl.printer import print_program
from ..export.gpu import repack, repack_program
from ..export.gpu_preflight import check_boot_level_contract, check_repack_semantics, check_vram_and_storage_budget
from ..export.poseidon_gpu_boot import boot_locations
from ..export.poseidon_gpu_sensitivity import _IdealBootGraph
from ..lower import lower
from .r10_paper_metrics import write_json
from .r14m2a2_profile import live_rss
from .r14m2b_gpu_pilot import _bert_layer_inputs, frozen_table, live_ciphertext_bound, prepare_qwen


MODELS = ('resnet20', 'bert-layer0', 'qwen-head', 'qwen-layer0')
BASELINE_BOOTS = dict(zip(MODELS, (62, 3080, 225, 40000), strict=True))
RSS_LIMIT = 4*2**30
OP = re.compile(r'^\s+%c\d+ = "ckks\.([a-z]+)"')
BOOT_INPUT = re.compile(r': \(tensor<1x!ckks\.poly<\d+ \* \d+ \* (\d+)>>\) ->')


def read_json(path):
    return json.loads(path.read_text())


def trace_package(package, weights, target):
    started = time.monotonic()
    log_path = target.with_suffix('.log')
    with log_path.open('w') as log:
        result = subprocess.run([sys.executable, '-B', str(package/'trace_model.py'),
                                 '--weights', str(weights), '--output-dir', str(target)],
                                cwd=package, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('\n'.join(log_path.read_text().splitlines()[-14:]))
    return time.monotonic()-started


def physical_trace(target, expected_boots):
    counts = Counter()
    boot_levels = []
    with gzip.open(target/'trace_model.mlir.gz', 'rt') as stream:
        for line in stream:
            match = OP.match(line)
            if match is None:
                continue
            op = match[1]
            counts[op] += 1
            if op == 'bootstrapc':
                boot_levels.append(int(BOOT_INPUT.search(line)[1]))
    if len(boot_levels) != expected_boots:
        raise ValueError(f'{target}: expected {expected_boots} Boot instructions, found {len(boot_levels)}')
    return dict(boots=expected_boots, emitter_input_level=dict(sorted(Counter(boot_levels).items())),
                l12_l20_boots=sum(12 <= level <= 20 for level in boot_levels),
                operators={op: counts[op] for op in ('mulcp', 'mulcc', 'rescalec', 'bootstrapc')})


def plan_metrics(plan):
    return dict(boots=plan['boots'], cuts=len(plan['cuts']), planner_latency_us=plan['latency_us'],
                placement=plan['placement'], timing=plan.get('timing'))


def record_planned_levels(package, weights_path, target, plan):
    config = read_json(package/'config/model.json')
    sys.path.insert(0, str(package))
    try:
        runtime = importlib.import_module(config['name']+'.runtime')
        loader = importlib.import_module(config['name']+'.weights')
        manager = importlib.import_module(config['name']+'.core.manage')
        recorded = manager.RecordingBackend(config['slots'])
        planner_levels = {}
        nodes = []

        class LevelReplay(runtime.RefreshBackend):
            def _planned(self, x, node):
                if node not in self._planned_cache:
                    planner_levels[node] = x.level
                return super()._planned(x, node)

        active = LevelReplay(recorded, policy='plan', plan=plan, on_planned_boot=nodes.append,
                             **plan['levels'])
        runtime.invoke(recorded, loader.load(weights_path), active=active)
    finally:
        sys.path.pop(0)
    _, replay = boot_locations(recorded, nodes, plan, include_consumers=True)
    emitted = read_json(target/'agent_boot_trace.json')
    audit = []
    for row, predicted in zip(emitted, replay, strict=True):
        node = row['agent_node']
        physical = row['emitter_input_level']
        planned = planner_levels.get(node)
        evidence = dict(row, planner_input_level=planned)
        audit.append(evidence)
        if ({k: v for k, v in row.items() if k != 'emitter_input_level'} != predicted
                or planned != physical or not 4 <= physical <= 49):
            write_json(target/'boot-level-audit.json', audit)
            raise ValueError(f'Boot {node}: planner L{planned}, emitter L{physical}, source {row["earth_input"]}')
    write_json(target/'boot-level-audit.json', audit)
    return recorded, runtime, len(audit)


def ideal_resnet_replay(recorded, runtime, fixture_root):
    if read_json(fixture_root/'recovery-report.json')['sample'] != 'train:0':
        raise ValueError('Expected the authorized train:0 ResNet fixture')
    with np.load(fixture_root/'input.npz', allow_pickle=False) as archive:
        packed = runtime.pack_arrays([archive['img']])
    references = read_json(fixture_root/'fixture.json')['expected_outputs']
    coordinates = [(i, slot) for i in range(len(references)) for slot in range(recorded.slots)]
    graph = _IdealBootGraph(recorded, coordinates)
    live = graph.bind(packed)
    graph.forward(live, 0, len(graph.nodes), checkpoint=lambda: None)
    decoded = graph.references(live).reshape(len(references), recorded.slots)
    reference = np.asarray([row['values'] for row in references])
    difference = np.abs(decoded-reference)
    tolerance = 1e-12+1e-12*np.abs(reference)
    if not np.all(difference <= tolerance):
        worst = int(np.argmax(difference/tolerance))
        raise ValueError(f'train:0 independent ideal replay differs at flattened slot {worst}, '
                         f'absolute error {difference.flat[worst]}')
    return dict(sample='train:0', max_abs_diff=float(difference.max()), slots=decoded.size)


def evaluate_resnet(args, report):
    output = args.output
    old_package = args.resnet_old_package
    old_plan = read_json(old_package/'config/refresh_plan.json')
    if old_plan['boots'] != BASELINE_BOOTS['resnet20']:
        raise ValueError('Expected the historical 62-Boot ResNet package')
    old_trace = output/'resnet20-old-trace'
    old_trace_s = trace_package(old_package, args.resnet_weights, old_trace)
    report['old'] = dict(plan_metrics(old_plan), **physical_trace(old_trace, old_plan['boots']),
                         emission_s=old_trace_s)
    started = time.monotonic()
    package = repack(args.resnet_frozen, args.resnet_weights, output/'resnet20-gpu8192')
    plan = read_json(package/'config/refresh_plan.json')
    report['new'] = dict(plan_metrics(plan), export_s=time.monotonic()-started)
    check_boot_level_contract(plan, read_json(package/'config/operator-spec.json'))
    trace = output/'resnet20-trace'
    weights = package.parent/'weights/resnet20.npz'
    report['new']['emission_s'] = trace_package(package, weights, trace)
    report['new'].update(physical_trace(trace, plan['boots']))
    recorded, runtime, checked = record_planned_levels(package, weights, trace, plan)
    report['new']['verified_boot_levels'] = checked
    report['new']['math'] = ideal_resnet_replay(recorded, runtime, args.resnet_fixture)


def evaluate_bert(args, report):
    output, history = args.output, args.r14m2b_history
    old = read_json(history/'bert-layer0-preflight.json')
    old_guard = read_json(history/'b1-bert-base-trace-guard.json')
    report['old'] = dict(physical_trace(history/'b1-bert-base-trace', BASELINE_BOOTS['bert-layer0']),
                         resources=old['checks']['resources'], trace_guard=old_guard)
    program, weights, inputs, calibration = _bert_layer_inputs(args)
    approximation = frozen_table(program)
    started = time.monotonic()
    package = repack_program(print_program(program), weights, approximation, output/'bert-layer0-gpu8192')
    plan = read_json(package/'config/refresh_plan.json')
    report['new'] = dict(plan_metrics(plan), export_s=time.monotonic()-started, calibration=calibration)
    check_boot_level_contract(plan, read_json(package/'config/operator-spec.json'))
    trace = output/'bert-layer0-trace'
    weights_path = package.parent/'weights/bert_layer0.npz'
    report['new']['emission_s'] = trace_package(package, weights_path, trace)
    report['new'].update(physical_trace(trace, plan['boots']))
    _, _, checked = record_planned_levels(package, weights_path, trace, plan)
    report['new']['verified_boot_levels'] = checked
    repacked = parse((package/'program.ptdsl').read_text())
    report['new']['math'] = check_repack_semantics(program, repacked, weights, approximation,
                                                  calibration_inputs=inputs, expected_output_blocks=[128]*40)
    inner = StreamingCountBackend(8192, boot_out_level=22)
    active = RefreshBackend(inner, policy='plan', plan=plan, **plan['levels'])
    lower(repacked, weights, active, frozen_approximations=approximation)
    counts = inner.stats()
    counts['max_live_ciphertexts'] = live_ciphertext_bound(repacked, weights, approximation, plan)
    report['new']['resources'] = check_vram_and_storage_budget(op_counts=counts)
    report['new']['op_counts'] = counts


def qwen_metrics(report):
    return dict(boots=report['plan_boots'], ops_total=report['op_counts']['ops_total'],
                max_live_ciphertexts=report['op_counts']['max_live_ciphertexts'],
                resources=report['checks']['resources'], planning_s=report['planning_s'],
                streaming_replay_s=report['streaming_replay_s'])


def evaluate_qwen(args, report):
    old = read_json(args.r14m2b_history/(args.component+'-b1.json'))
    report['old'] = dict(qwen_metrics(old), peak_rss_bytes=old['peak_rss_bytes'])
    detail = {}
    args.report = args.output/(args.component+'-detail.json')
    prepare_qwen(args, detail)
    write_json(args.report, detail)
    report['new'] = dict(qwen_metrics(detail), sample_reads=detail['authorized_samples_read'])


def worker(args):
    path = args.output/(args.component+'.json')
    report = dict(component=args.component)
    started = time.monotonic()
    try:
        evaluate = {'resnet20': evaluate_resnet, 'bert-layer0': evaluate_bert}.get(args.component, evaluate_qwen)
        evaluate(args, report)
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='blocked', error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        report.update(wall_s=time.monotonic()-started,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write_json(path, report)


def process_tree(pid, child_pids):
    todo = [pid]
    buffer = (ctypes.c_int*256)()
    while todo:
        current = todo.pop()
        yield current
        count = child_pids(current, ctypes.byref(buffer), ctypes.sizeof(buffer))
        todo.extend(child for child in buffer[:max(0, count)] if child > 0)


def run_component(output, command, component):
    child_pids = ctypes.CDLL(None).proc_listchildpids
    child_pids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    peak = 0
    with (output/(component+'-worker.log')).open('x') as log, subprocess.Popen(
            [*command, '--component', component], stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True) as child:
        try:
            while child.poll() is None:
                peak = max(peak, *(live_rss(pid) for pid in process_tree(child.pid, child_pids)))
                if peak > RSS_LIMIT:
                    os.killpg(child.pid, signal.SIGKILL)
                    break
                time.sleep(.05)
            code = child.wait()
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    path = output/(component+'.json')
    report = read_json(path) if path.exists() else dict(component=component, status='blocked')
    peak = max(peak, report.get('peak_rss_bytes', 0), report.get('child_peak_rss_bytes', 0))
    report.update(guard_peak_rss_bytes=peak, exit_code=code)
    if peak > RSS_LIMIT:
        report.update(status='blocked', error=f'{component}: RSS {peak} exceeds {RSS_LIMIT}')
    elif code and 'error' not in report:
        report.update(status='blocked', error=f'{component} worker exited {code}; see its log')
    write_json(path, report)
    return report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('output', 'resnet-frozen', 'resnet-old-package', 'resnet-weights', 'resnet-fixture',
                   'bert-finalist', 'bert-weights', 'bert-calibration', 'qwen-assets', 'r14m2b-history'):
        parser.add_argument('--'+option, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--component', choices=MODELS)
    args = parser.parse_args(argv)
    if sys.platform != 'darwin':
        parser.error('The R15a evaluation runs only on the local Mac')
    if args.component:
        worker(args)
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output/'summary.json'
    if summary_path.exists():
        archived = args.output/'regression-blocked-summary.json'
        if archived.exists() or read_json(summary_path)['stage'] != 'regression':
            parser.error('Use an evaluation directory without a prior model run')
        summary_path.rename(archived)
    summary = dict(status='running', stage='model_evaluation', models={}, rss_limit_bytes=RSS_LIMIT,
                   a800=0, ssh=0, slurm=0, provider_calls=0, confirm_samples=0, report_samples=0,
                   qwen_mixed_source_scans=0, toolchain_rebuilds=0, new_weights_downloaded=0)
    command = [sys.executable, '-B', '-m', __spec__.name, *argv]
    for component in MODELS:
        summary['component'] = component
        write_json(summary_path, summary)
        report = run_component(args.output, command, component)
        summary['models'][component] = report
        if report['status'] != 'complete':
            summary.update(status='R15A_BLOCKED', error=report.get('error'))
            break
    else:
        summary['status'] = ('R15A_PASS' if all(report['new']['boots'] < BASELINE_BOOTS[name]
                                               for name, report in summary['models'].items()) else 'R15A_NO_BOOT_REDUCTION')
    write_json(summary_path, summary)
    return int(summary['status'] != 'R15A_PASS')


if __name__ == '__main__':
    raise SystemExit(main())

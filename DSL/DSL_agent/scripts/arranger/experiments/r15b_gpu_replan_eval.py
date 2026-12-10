"""Verify R15b on the four frozen local components before using the A800."""

import argparse
from collections import Counter
from dataclasses import replace
import gc
import gzip
import importlib
import math
from pathlib import Path
import re
import resource
import sys
import time
from unittest.mock import patch

import numpy as np

from .. import plan as planning
from ..backends.refresh import RefreshBackend
from ..backends.streaming_count import StreamingCountBackend
from ..cost import POSEIDON_GPU_NATIVE_PROFILE
from ..dsl.parser import parse
from ..dsl.printer import print_program
from ..export.gpu import PoseidonGpuProfile, repack, repack_program
from ..export.gpu_preflight import check_boot_level_contract, check_repack_semantics, check_vram_and_storage_budget
from ..export.poseidon_gpu_boot import boot_locations
from ..lower import lower
from ..models.mapped_info import load_component_mapped_weights
from ..stage_plan import _simulate_native, model_for
from .qwen_archive_recover import MODEL, metadata
from .r10_paper_metrics import write_json
from .r14m2b_gpu_pilot import (_bert_layer_inputs, _structural, frozen_table,
                               live_ciphertext_bound, measure_qwen_component)
from .r15a_gpu_replan_eval import (MODELS, RSS_LIMIT, ideal_resnet_replay, physical_trace,
                                   plan_metrics, read_json, run_component, trace_package)

LIMITS = (30, 1400, 191, 32991)
OP = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)"\(([^)]*)\)')
SCALE = re.compile(r'runtime\.scale_log2 = ([^ ]+) : f64')
BOOT = re.compile(r'poseidon_agent_boot_(\d+)')
ATTEN = re.compile(r'poseidon_agent_atten_pre_(\d+)')


def capture_export(export, **kwargs):
    """Retain planner evidence without keeping the finalized graph alive during emission."""
    sample_peaks = planner = None
    original_plan = planning.plan_program
    original_peaks = planning.collect_calibration_peaks

    def collect(*a, **k):
        nonlocal sample_peaks
        sample_peaks = original_peaks(*a, **k)
        return sample_peaks

    def run(*a, **k):
        nonlocal planner
        result = original_plan(*a, **k)
        plan, dag, placement = result[:3]
        model = model_for(POSEIDON_GPU_NATIVE_PROFILE)
        simulated = _simulate_native(dag, placement.refreshed_uses, model, boot_atten_k=plan['boot_atten_k'])
        if simulated is None:
            raise ValueError('Native plan fails independent level and scale simulation')
        _, scale, latency, sites = simulated
        if abs(sum(latency) - placement.latency_us) > 1e-5:
            raise ValueError('Native plan and independent simulation latency differ')
        planner = dict(graph_scale_min=min(scale), graph_scale_max=max(scale), sites={
            nid: (li, sc, sample_peaks[nid]) for nid, (li, sc) in sites.items()
        })
        return result

    with patch.object(planning, 'collect_calibration_peaks', collect), patch.object(planning, 'plan_program', run):
        package = export(**kwargs)
    return package, planner


def verify_trace(path, rows, planner, native):
    attenuation = {r['agent_node']: r.get('atten_k', 0) for r in rows}
    scale = {}
    unit_payloads, unit = set(), set()
    input_scales, output_scales = {}, []
    normal_min, aux_min, aux_error = math.inf, math.inf, 0.0
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            if line.startswith('#p') and ' = dense<1.0>' in line:
                unit_payloads.add(line.split(' ', 1)[0])
            match = OP.match(line)
            if match is not None:
                out, kind, args = match.groups()
                scale[out] = float(SCALE.search(line)[1])
                if kind == 'encode' and re.search(r'payload = (#p\d+)', line)[1] in unit_payloads:
                    unit.add(out)
                elif kind == 'mulcp':
                    plain = args.split(', ')[-1]
                    hit = ATTEN.search(line)
                    if hit is not None or plain in unit:
                        k = attenuation[int(hit[1])] if hit is not None else 0
                        factor = 2.0**(scale[plain]-k)
                        aux_min = min(aux_min, scale[plain])
                        aux_error = max(aux_error, abs(round(factor)/factor - 1))
                    else:
                        normal_min = min(normal_min, scale[plain])
                elif kind == 'bootstrapc':
                    input_scales[int(BOOT.search(line)[1])] = scale.get(args, native.waterline)
            elif line.lstrip().startswith('return '):
                outputs = line.split('return ', 1)[1].split(' : ', 1)[0].split(', ')
                output_scales = [scale.get(value, native.waterline) for value in outputs]
    if set(input_scales) != set(planner['sites']):
        raise ValueError('Emitted and planned native Boot sites differ')
    return dict(emitter_boot_scales=input_scales, output_scales=output_scales,
                min_model_plain_scale=None if normal_min == math.inf else normal_min,
                min_aux_plain_scale=None if aux_min == math.inf else aux_min,
                max_aux_relative_error=aux_error)


def verify_package(package, destination, planner):
    plan = read_json(package/'config/refresh_plan.json')
    profile = PoseidonGpuProfile('native')
    check_boot_level_contract(plan, profile.spec)
    config = read_json(package/'config/model.json')
    weights = package.parent/'weights'/f"{config['name']}.npz"
    seconds = trace_package(package, weights, destination)
    rows = read_json(destination/'agent_boot_trace.json')
    sys.path.insert(0, str(package))
    try:
        runtime = importlib.import_module(config['name']+'.runtime')
        loader = importlib.import_module(config['name']+'.weights')
        manager = importlib.import_module(config['name']+'.core.manage')
        recorded = manager.RecordingBackend(config['slots'])
        nodes = []
        active = runtime.RefreshBackend(recorded, policy='plan', plan=plan,
                                        on_planned_boot=nodes.append, **plan['levels'])
        runtime.invoke(recorded, loader.load(weights), active=active)
    finally:
        sys.path.pop(0)

    _, roles = boot_locations(recorded, nodes, plan, include_consumers=True)
    native = active.scale_model
    physical = verify_trace(destination/'trace_model.mlir.gz', rows, planner, native)
    entries = []
    for row, role in zip(rows, roles, strict=True):
        node = row['agent_node']
        li, sc, peak = planner['sites'][node]
        k = row.get('atten_k', 0)
        value = math.ldexp(peak, -k)
        entry = dict(row, planner_level=li, replay_level=active.planned_boot_input_levels[node],
                     peak=peak, guarded_peak=value, planner_scale=sc,
                     replay_scale=active.planned_boot_input_scales[node],
                     emitter_scale=physical['emitter_boot_scales'][node])
        entries.append(entry)
        if (any(row[key] != value for key, value in role.items()) or
                not 4 <= li == entry['replay_level'] == row['emitter_input_level'] <= 49 or
                sc not in (40.0, 45.0) or not sc == entry['replay_scale'] == entry['emitter_scale'] or
                value > .9 or k != native.boot_atten_k(peak)):
            write_json(destination/'boot-level-scale-range-audit.json', entries)
            raise ValueError(f'Boot {node} failed source, layer, scale or range verification: {entry}')
    write_json(destination/'boot-level-scale-range-audit.json', entries)
    if (any(s not in (40.0, 45.0) for s in physical['output_scales'])
            or not 40.0 <= planner['graph_scale_min'] <= planner['graph_scale_max'] <= 54.0
            or (physical['min_model_plain_scale'] is not None and physical['min_model_plain_scale'] < 24.9)
            or (physical['min_aux_plain_scale'] is not None and physical['min_aux_plain_scale'] < 20.0)
            or physical['max_aux_relative_error'] > 1e-8):
        raise ValueError(f'Native graph scale or encoding floor failed: {physical}')
    report = dict(plan_metrics(plan), emission_s=seconds, **physical_trace(destination, plan['boots']),
                  attenuation_histogram=Counter(row.get('atten_k', 0) for row in rows),
                  peak_after_attenuation=max((entry['guarded_peak'] for entry in entries), default=0.0),
                  verified_boot_sites=len(entries), scale_checks=physical,
                  logical_scale_range=[planner['graph_scale_min'], planner['graph_scale_max']])
    return report, recorded, runtime, plan


def resnet(args, report):
    proof = read_json(args.resnet_fixture/'recovery-report.json')
    if proof['sample'] != 'train:0':
        raise ValueError('Only frozen train:0 is authorized')
    with np.load(args.resnet_fixture/'input.npz', allow_pickle=False) as data:
        calibration = dict(img=np.asarray(data['img'], dtype=np.float64))
    if calibration['img'].ndim == 3:
        calibration['img'] = calibration['img'][None, ...]
    out = args.output/'resnet20-gpu8192'
    started = time.monotonic()
    package, planner = capture_export(repack, frozen_package=args.resnet_frozen, weights_path=args.resnet_weights,
                                      output_root=out, scale_mode='native', calibration_inputs=calibration)
    report['new'] = dict(export_s=time.monotonic()-started, package=str(package))
    result, recorded, runtime, _ = verify_package(package, args.output/'resnet20-trace', planner)
    report['new'].update(result)
    report['new']['math'] = ideal_resnet_replay(recorded, runtime, args.resnet_fixture)


def bert(args, report):
    program, weights, inputs, calibration = _bert_layer_inputs(args)
    approximate = frozen_table(program)
    package, planner = capture_export(repack_program, program_text=print_program(program), weights=weights,
                                      approximations=approximate, output_root=args.output/'bert-layer0-gpu8192',
                                      scale_mode='native', calibration_inputs=inputs)
    report['new'] = dict(package=str(package), calibration=calibration)
    result, recorded, _, plan = verify_package(package, args.output/'bert-layer0-trace', planner)
    report['new'].update(result)
    del recorded
    repacked = parse((package/'program.ptdsl').read_text())
    report['new']['math'] = check_repack_semantics(program, repacked, weights, approximate,
                                                   calibration_inputs=inputs, expected_output_blocks=[128]*40)
    inner = StreamingCountBackend(8192, boot_out_level=22)
    lower(repacked, weights, RefreshBackend(inner, policy='plan', plan=plan, **plan['levels']),
          frozen_approximations=approximate)
    counts = inner.stats()
    counts['max_live_ciphertexts'] = live_ciphertext_bound(repacked, weights, approximate, plan)
    report['new']['resources'] = check_vram_and_storage_budget(op_counts=counts)


def qwen(args, report):
    graph, source = metadata(args.qwen_assets)
    head = args.component == 'qwen-head'
    segment = graph.head if head else graph.layers[0]
    component = parse(print_program(replace(segment.program, name=args.component.replace('-', '_'))))
    profile = PoseidonGpuProfile('native')
    approximate = frozen_table(component)
    details = dict(source_member=source['source_member'], sample_reads=0)
    report['new'] = details
    with load_component_mapped_weights(args.qwen_assets/MODEL, segment) as weights:
        program, structure = _structural(component, weights, approximate, profile, [4096]*37+[384] if head else None)
        details['structure'] = structure
        measure_qwen_component(program, weights, approximate, profile, details, layer=not head, segment=segment,
                               plan_path=args.output/(args.component+'-refresh-plan.json'))
    details['boots'] = details['plan_boots']
    gc.collect()


def worker(args):
    old = read_json(args.r15a_summary)['models'][args.component]
    report = dict(component=args.component, old=old['old'], r15a=old['new'])
    started = time.monotonic()
    try:
        evaluate = {'resnet20': resnet, 'bert-layer0': bert}.get(args.component, qwen)
        evaluate(args, report)
        limit = LIMITS[MODELS.index(args.component)]
        if report['new']['boots'] > limit:
            raise ValueError(f"Native Boot count {report['new']['boots']} exceeds {limit}")
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='blocked', error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        report.update(wall_s=time.monotonic()-started,
                      peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        write_json(args.output/(args.component+'.json'), report)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('output', 'r15a-summary', 'resnet-frozen', 'resnet-weights', 'resnet-fixture',
                   'bert-finalist', 'bert-weights', 'bert-calibration', 'qwen-assets'):
        parser.add_argument('--'+option, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--component', choices=MODELS)
    args = parser.parse_args(argv)
    if sys.platform != 'darwin':
        parser.error('R15b evaluation uses the local Mac')
    if args.component:
        worker(args)
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output/'summary.json'
    if summary_path.exists():
        archive = args.output/'spec-blocked-summary.json'
        if archive.exists() or read_json(summary_path).get('status') != 'R15B_BLOCKED_SPEC_CONFLICT':
            parser.error('Use an evaluation directory without a prior model execution')
        summary_path.rename(archive)
    report = dict(status='R15B_MAC_RUNNING', models={}, rss_limit_bytes=RSS_LIMIT, a800_runs=0,
                  slurm_new_jobs=0, confirm_samples=0, report_samples=0, qwen_mixed_source_scans=0)
    command = [sys.executable, '-B', '-m', __spec__.name, *argv]
    try:
        for component in MODELS:
            report['component'] = component
            report['models'][component] = run_component(args.output, command, component)
            if report['models'][component]['status'] != 'complete':
                report.update(status='R15B_MAC_BLOCKED', error=report['models'][component]['error'])
                return 1
        report['status'] = 'R15B_MAC_PASS'
        return 0
    finally:
        write_json(summary_path, report)


if __name__ == '__main__':
    raise SystemExit(main())

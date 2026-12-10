"""Preflight compact BERT Layer 0 and evaluate its frozen samples on the assigned A800."""

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess
import sys
import time

from arranger.experiments.r19a_s2c_gpu_eval import (CAP, S2C_PROFILE, _assert_a800, _asset_inputs,
                                                    _bert_tier2, _compiled_model, _replay_trace,
                                                    _trace_instructions, read, write)


COMPONENT = 'bert-layer0'
PROFILES = {COMPONENT: 's2c_v4', COMPONENT + '-8192': 'native'}


def _math_error(actual, reference):
    import numpy as np

    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError('Compact replay changed the output shape or produced nonfinite values')
    difference = np.abs(actual - reference)
    tolerance = 1e-12 + 1e-12 * np.abs(reference)
    if np.any(difference > tolerance):
        i = np.unravel_index(np.argmax(difference / tolerance), difference.shape)
        raise ValueError(f'Compact replay differs at {i}: {actual[i]} vs {reference[i]}, |Δ|={difference[i]}')
    return float(difference.max())


def _sample_inputs(program, sample):
    from arranger.lower import pack_inputs

    return [array[0] for array in pack_inputs(program, [sample[param.name] for param in program.params])]


def _fixture(packed, reference):
    return dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                inputs=[dict(name=f'input_{i}', values=row.tolist()) for i, row in enumerate(packed)],
                expected_outputs=[dict(name=f'output_{i}', values=row.tolist()) for i, row in enumerate(reference)])


def _prepare(output, assets, component):
    import numpy as np
    from arranger.dsl.ir import canonical
    from arranger.dsl.parser import parse
    from arranger.dsl.printer import print_program
    from arranger.experiments.r18a_bert_accuracy_keys_eval import _cpu_memory
    from arranger.export.gpu import _with_multi_token_packs, repack_program
    from arranger.export.gpu_preflight import frozen_plain_forward
    from arranger.kernels.layout import MultiTokenLayout, layout_from_record, pack_sequence, unpack_sequence

    started = time.monotonic()
    output.mkdir()
    original, weights, table, calibration, records, samples = _asset_inputs(COMPONENT, assets)
    scale_mode = PROFILES[component]
    s2c = scale_mode == 's2c_v4'
    plan_start = time.monotonic()
    package = repack_program(print_program(original), weights, table, output/'export', scale_mode=scale_mode,
                             token_layout='multi_token', calibration_inputs=calibration,
                             boot_range_cap=CAP if s2c else None)
    plan_wall = time.monotonic() - plan_start
    repacked = parse((package/'program.ptdsl').read_text())
    before, after = canonical(_with_multi_token_packs(original)), canonical(repacked)
    for record in (before, after):
        for key in ('slots', 'l_max', 'boot_out_level'):
            record['header'].pop(key)
    if before != after or read(package/'config/approximations.json') != table:
        raise ValueError('Compact repacking changed the frozen program or approximation table')
    interface = read(package/'interfaces/default.json')
    output_entry, = interface['outputs']
    output_layout = layout_from_record(output_entry['layout'])
    if not isinstance(output_layout, MultiTokenLayout):
        raise ValueError('Expected MultiTokenLayout in the standalone output interface')
    if s2c and len(output_layout.blocks) != 1:
        raise ValueError('S2C preflight requires one compact output ciphertext')
    plan = read(package/'config/refresh_plan.json')
    trace_dir = output/'trace'
    package_weights = package.parent/'weights'/f'{repacked.name}.npz'
    with (output/'trace.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(package_weights),
                        '--output-dir', str(trace_dir), '--rotation-policy', 'naf_pow2'],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    trace_file = trace_dir/'trace_model.mlir.gz'
    boot_rows = read(trace_dir/'agent_boot_trace.json')
    rotation = read(trace_dir/'trace_rotation_summary.json')
    boot_sites = {row['agent_node'] for row in boot_rows}
    if len(boot_sites) != len(boot_rows) or len(boot_rows) != plan['boots']:
        raise ValueError('The compact trace changed the Boot census')
    if s2c and (plan['boots'] > 250 or rotation['distinct_offsets'] > 29
                or any(row['emitter_input_level'] != 5 for row in boot_rows)):
        raise ValueError('S2C compact preflight exceeded its Boot or rotation contract')
    trace = _trace_instructions(trace_file)
    sample_dir = output/'samples'
    sample_dir.mkdir()
    metrics = {}
    for tag, (inputs, metadata) in samples.items():
        old, _, _ = frozen_plain_forward(original, weights, table, inputs)
        packed = _sample_inputs(repacked, inputs)
        replay, peaks = _replay_trace(trace, packed)
        if peaks.keys() != boot_sites:
            raise ValueError('The independent replay changed compact Boot sites')
        reference = old[0][0]
        error = _math_error(unpack_sequence(replay, output_layout), reference)
        overs = sum(peak > 0.90 for peak in peaks.values())
        if s2c and tag.startswith('heldout_') and overs:
            raise ValueError(f'{tag}: {overs} Boot inputs above 0.90')
        metrics[tag] = dict(metadata, replay_max_abs=error, nonzero_padding=0,
                            max_boot_peak=max(peaks.values(), default=0.0), sites_over_0p90=overs)
        if s2c:
            write(sample_dir/f'{tag}.json', _fixture(packed, pack_sequence(reference, output_layout)))
        print(f'{component} {tag}: {error:.6g} max ideal replay difference', flush=True)
    calibration_metrics = []
    if s2c:
        for number, row in enumerate(records):
            inputs = {name: values[number:number + 1] for name, values in calibration.items()}
            _, peaks = _replay_trace(trace, _sample_inputs(repacked, inputs))
            peak = max(peaks.values(), default=0.0)
            if peaks.keys() != boot_sites or not np.isfinite(peak) or peak > CAP:
                raise ValueError(f'Calibrated sample {row["index"]} exceeds the S2C Boot cap: {peak}')
            calibration_metrics.append(dict(row, max_boot_peak=peak))
    return dict(status='complete', component=component, package=str(package.relative_to(output)),
                slots=repacked.header.slots, boots=plan['boots'], cuts=len(plan['cuts']),
                rotation=rotation, output_ciphertexts=len(output_layout.blocks), samples=metrics,
                calibration=calibration_metrics, plan_export_s=plan_wall,
                trace_gzip_bytes=trace_file.stat().st_size, physical_operations=len(trace[0]),
                peak_rss_bytes=_cpu_memory(), wall_s=time.monotonic() - started)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    args.output.mkdir(parents=True, exist_ok=True)
    assets = args.assets or args.output.parent/'r19a/mac-assets.json'
    if args.component:
        try:
            row = _prepare(args.output/args.component, read(assets), args.component)
        except Exception as error:
            write(args.output/(args.component+'.json'), dict(status='blocked', error=str(error)))
            raise
        write(args.output/(args.component+'.json'), row)
        return
    models = {}
    status = 'R19B_MAC_PASS'
    for component in PROFILES:
        command = [sys.executable, '-B', '-m', 'arranger.experiments.r19b_bert_multitoken_eval',
                   '--stage', 'mac', '--output', str(args.output), '--assets', str(assets)]
        row = models[component] = run_component(args.output, command, component)
        if row['status'] != 'complete':
            status = 'R19B_BLOCKED_MAC_PREFLIGHT'
            break
    write(args.output/'mac-summary.json', dict(status=status, models=models))
    if status != 'R19B_MAC_PASS':
        raise ValueError(row['error'])
    history = read(args.output.parent/'r19a/a800-summary.json')
    write(args.output/'history.json', history['comparison'][COMPONENT])


def _eval_slots(fixture, decoded, layout, tokens):
    import numpy as np

    output, = decoded['outputs']
    expected, = fixture['expected_outputs']
    if (output['name'] != 'output_0' or expected['name'] != 'output_0'
            or decoded['slots_per_output'] != layout.n or not 1 <= tokens <= layout.L):
        raise ValueError('Unexpected encrypted compact BERT interface')
    reference = np.asarray(expected['values'])
    real = np.asarray(output['real'])
    imag = np.abs(np.asarray(output['imaginary']))
    if any(row.shape != (layout.n,) or not np.isfinite(row).all() for row in (reference, real, imag)):
        raise ValueError('Compact BERT decode is incomplete or nonfinite')
    live = layout.slot_indices(0)
    padding = np.ones(layout.n, dtype=bool)
    padding[live] = False
    if np.any(reference[padding] != 0.0):
        raise ValueError('Frozen BERT output has nonzero padding')
    error = np.abs(real - reference)
    re_ratio = error / (1e-5 + 1e-4 * np.abs(reference))
    im_ratio = imag / 1e-5
    j_real, j_imag = float(re_ratio.max()), float(im_ratio.max())
    worst = np.maximum(re_ratio, im_ratio)
    return dict(rel_l2_real_all_tokens=float(np.linalg.norm(error[live]) /
                                             max(np.linalg.norm(reference[live]), 1e-12)),
                rel_l2_real_active_tokens=float(np.linalg.norm(error[live[:tokens]]) /
                                                max(np.linalg.norm(reference[live[:tokens]]), 1e-12)),
                max_abs_real=float(error.max()), max_abs_imag=float(imag.max()),
                J_real=j_real, J_imag=j_imag, J=max(j_real, j_imag),
                imag_to_real_J_ratio=j_imag / max(j_real, 1e-12),
                dominant_component='real' if j_real >= j_imag else 'imag', worst_slot=int(worst.argmax()),
                padding_max_real=float(error[padding].max()), padding_max_imag=float(imag[padding].max()),
                slots=layout.n, bad_slots=int(np.count_nonzero(worst > 1)),
                original_tolerance_passed=bool(worst.max() <= 1))


def _encrypted_sample(root, runner, compiled, tag, sample):
    from arranger.experiments.r16a_a800_bert_pilot import _execute_runner
    from arranger.kernels.layout import layout_from_record

    _assert_a800(root)
    plan, plan_path, bundle, package, compilation = compiled
    fixture = read(root/'stage'/COMPONENT/'samples'/f'{tag}.json')
    for key, identifiers in (('inputs', plan['external_inputs']), ('expected_outputs', plan['final_outputs'])):
        for row, value_id in zip(fixture[key], identifiers, strict=True):
            row['value_id'] = value_id
    case = root/COMPONENT/'runs'/tag
    case.mkdir(parents=True)
    fixture_path, report_path, decoded_path = (case/name for name in ('fixture.json', 'report.json', 'decoded.json'))
    write(fixture_path, fixture)
    command = [str(runner), str(plan_path), str(package/'config/operator-spec.json'), str(fixture_path),
               str(report_path), str(decoded_path), '--s2c-profile', S2C_PROFILE, '--bundle', str(bundle),
               '--trace', str(case/'runtime-trace.csv')]
    code, wall, peak = _execute_runner(command, case, limit_memory=False)
    report = read(report_path)
    if (code not in (0, 1) or report.get('stage') != 'complete' or report.get('host_boot_instructions') != 0
            or report.get('native_boot_instructions') != compilation['boots']):
        raise ValueError(f'{tag}: compact BERT runner exited {code} at {report.get("stage")}: {report.get("error")}')
    expected = Counter((str(op['ordinal']), str(op['output'])) for phase in ('initialization', 'execution', 'finalization')
                       for op in plan[phase] if op.get('op') == 'boot')
    with (case/'runtime-trace.csv.rank0.csv').open() as trace:
        ran = Counter((row['ordinal'], row['id']) for row in csv.DictReader(trace)
                      if row['event'] == 'compute' and row['op'] == 'Boot')
    if ran != expected or len(report['rotation_key_basis']) > 29:
        raise ValueError(f'{tag}: device Boot trace or rotation keys differ from the audited contract')
    moduli = read(package/'config/moduli.json')
    if any(report[f'actual_{kind}_moduli'] != moduli[f'{kind}_primes'] for kind in ('q', 'p')):
        raise ValueError(f'{tag}: GPU runtime moduli differ from the frozen S2C profile')
    entry, = read(package/'interfaces/default.json')['outputs']
    metrics = _eval_slots(fixture, read(decoded_path), layout_from_record(entry['layout']), sample['tokens'])
    security = dict(real_ternary_secret=report['real_ternary_secret'], main_hw=report['main_secret_hw'],
                    ephemeral_hw=report['ephemeral_secret_hw'], log2_pq=report['max_eval_key_log2_pq'])
    if (security['real_ternary_secret'] != 'PASS' or security['main_hw'] != 32768
            or security['ephemeral_hw'] != 32 or not security['log2_pq'] < 1782):
        raise ValueError(f'{tag}: original native Boot key budget failed')
    metrics.update(tag=tag, sample=sample, runner_exit=code, cold_seconds=wall, gpu_peak_used_mib=peak,
                   allocated_peak_bytes=report['device_measurements'][0]['allocated_peak_bytes'],
                   boots=compilation['boots'], rotation_basis=report['rotation_key_basis'],
                   key_generation_ms=report['key_generation_ms'], boot_setup_ms=report['boot_setup_ms'],
                   gpu_api_setup_ms=report['gpu_api_setup_ms'], timings=report['runtime_timing'],
                   native_boot_key_budget=security, formal_security='NOT_MET')
    write(case/'metrics.json', metrics)
    return metrics


def _a800(args):
    root = args.root.resolve()
    summary = dict(status='R19B_BLOCKED_A800', job=5473110, runs=[], formal_security='NOT_MET')
    try:
        _assert_a800(root)
        runner = args.build_root.resolve()/'runner-build/poseidon_s2c_plan_runner'
        mac = read(root/'stage/mac-summary.json')
        if mac['status'] != 'R19B_MAC_PASS' or not os.access(runner, os.X_OK):
            raise ValueError('Expected dual-profile Mac qualification and the locked runner')
        summary['historical'] = read(root/'stage/history.json')
        model = mac['models'][COMPONENT]
        compiled = _compiled_model(root, COMPONENT, model)
        plan, _, bundle, _, info = compiled
        summary['compilation'] = dict(info, instructions=sum(len(plan[phase]) for phase in
                                     ('initialization', 'execution', 'finalization')),
                                      bundle_bytes=sum(p.stat().st_size for p in bundle.rglob('*') if p.is_file()))
        print(f'compact BERT compile and both audits passed at {info["boots"]} Boot sites', flush=True)
        for tag, sample in model['samples'].items():
            metrics = _encrypted_sample(root, runner, compiled, tag, sample)
            summary['runs'].append(metrics)
            print(f'{tag}: decoded {metrics["slots"]} slots, J={metrics["J"]:.6g}', flush=True)
        tier2 = summary['tier2'] = _bert_tier2(summary['runs'])
        summary['original_tolerance_passes'] = sum(run['original_tolerance_passed'] for run in summary['runs'])
        summary['status'] = 'R19B_TIER2_PASS' if tier2['passed'] else 'R19B_A800_COMPLETE_TIER2_MISS'
    except Exception as error:
        summary['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'a800'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--component', choices=PROFILES)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--build-root', type=Path)
    args = parser.parse_args(argv)
    if args.stage == 'mac':
        _mac(args)
    else:
        _a800(args)


if __name__ == '__main__':
    main()

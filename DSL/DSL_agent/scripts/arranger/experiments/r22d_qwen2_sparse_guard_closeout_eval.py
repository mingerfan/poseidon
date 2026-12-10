"""Validate the sparse plaintext encoding guard against frozen Qwen2 releases."""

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

from arranger.experiments import r22b_qwen2_full_e2e_eval as baseline
from arranger.experiments import r22c_qwen2_fused_closeout_eval as fused
from arranger.experiments.r19a_s2c_gpu_eval import read, write, _replay_trace, _trace_instructions
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import GPU_UUID, JOB, NODE, Q50_BOOT
from arranger.paths import RESULTS_DIR


ARM_HYBRID8, ARM_HYBRID4 = ARMS = fused.ARMS
VAL_TAGS, REP4_TAGS, TAGS = fused.VAL_TAGS, fused.REP4_TAGS, fused.TAGS
BOOT_COUNT = fused.BOOT_COUNT
GRAPH = {ARM_HYBRID8: (37, 597, 1081, 3239, 34, 9937),
         ARM_HYBRID4: (37, 597, 1081, 2701, 109, 9937)}
COMPONENTS = fused.COMPONENTS
DATA_READS = fused.DATA_READS
MAC_PASS = 'R22D_MAC_PASS'


def sparse_encode_error(vector):
    """Relative L2 error after the real CKKS canonical embedding and 28-bit rounding."""
    from arranger.export.poseidon_gpu_boot import _canonical_plaintext_roundtrip

    decoded = _canonical_plaintext_roundtrip(vector, 2**28)
    return float(np.linalg.norm(decoded-vector)/np.linalg.norm(vector))


def _sparse_constants(constants):
    errors = []
    for name, value in constants.items():
        if isinstance(value, np.ndarray):
            if value.shape != (baseline.SLOTS,) or not np.isfinite(value).all():
                raise ValueError(f'{name}: invalid full-slot constant')
            nonzeros = int(np.count_nonzero(value))
            if 0 < nonzeros < baseline.SLOTS:
                errors.append(dict(constant=name, nonzeros=nonzeros, relative_l2=sparse_encode_error(value)))
    if not errors:
        raise ValueError('Arm 1 contains no sparse constants to verify')
    return dict(scale_bits=28, count=len(errors), worst=max(errors, key=lambda row: row['relative_l2']),
                constants=errors)


def _emit_arm(args):
    from arranger.dsl.parser import parse
    from arranger.lower import pack_inputs

    arm = args.component
    exported = read(args.output/'repack.json')
    package = args.output/exported['package']
    directory = args.output/'staged'/arm
    directory.mkdir(parents=True)
    trace = directory/'trace'
    started = perf_counter()
    command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights',
               str(args.output/exported['weights']), '--output-dir', str(trace),
               '--s2c-lazy-rescale', '--s2c-alap-levels', '--rotation-policy', 'hybrid',
               '--rotation-min-uses', '8' if arm == ARM_HYBRID8 else '4']
    with (directory/'emit.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    mlir = trace/'trace_model.mlir.gz'
    tape = _trace_instructions(mlir)
    boots = read(trace/'agent_boot_trace.json')
    sites = {int(row['agent_node']) for row in boots}
    ops = Counter(row[1] for row in tape[0])
    rotation = read(trace/'trace_rotation_summary.json')
    graph = (len(sites), ops['mulcc'], ops['rescalec'], ops['rotatec'], rotation['distinct_offsets'],
             sum(row.get('atten_factor', 1) for row in boots))
    result = dict(arm=arm, graph=list(graph), expected_graph=list(GRAPH[arm]), emit_wall_s=perf_counter()-started,
                  mlir_gzip_bytes=mlir.stat().st_size, encodes=ops['encode'], mulcp=ops['mulcp'], samples={},
                  gates={'graph': graph == GRAPH[arm] and len(boots) == len(sites) == ops['bootstrapc']})
    if not result['gates']['graph']:
        return result
    if len(tape[2]) != baseline.OUTPUT_CTS:
        raise ValueError('Qwen2 emission changed the ten-ciphertext output interface')
    if arm == ARM_HYBRID8:
        audit = _sparse_constants(tape[1])
        write(args.output/'sparse-encode-audit.json', audit)
        result.update(sparse_constants=audit['count'], sparse_worst=audit['worst'])
        result['gates']['sparse_encoding'] = audit['worst']['relative_l2'] <= 1e-3
        if not result['gates']['sparse_encoding']:
            return result

    heldout = baseline._samples(args.model/'samples/heldout.npz', len(VAL_TAGS))
    approx = np.load(args.output/'approx_logits.npy', mmap_mode='r', allow_pickle=False)
    program = parse((package/'program.ptdsl').read_text())
    samples = directory/'samples'
    samples.mkdir()
    for tag in TAGS[arm]:
        i = VAL_TAGS.index(tag)
        inputs = [row[0] for row in pack_inputs(program, [heldout[p.name][i:i+1] for p in program.params])]
        if len(inputs) != 3 or any(row.shape != (baseline.SLOTS,) for row in inputs):
            raise ValueError(f'{tag}: expected three packed Qwen2 input ciphertexts')
        expected = baseline.pack_vocab_slots(approx[i])
        replay, peaks = _replay_trace(tape, inputs)
        if replay.shape != expected.shape or peaks.keys() != sites or not np.isfinite(replay).all():
            raise ValueError(f'{tag}: ideal replay changed the output or Boot interface')
        error = np.abs(replay-expected)
        result['samples'][tag] = dict(max_math_error=float(error.max()),
                                     math_pass=bool(np.all(error <= 1e-12+1e-12*np.abs(expected))),
                                     max_boot_peak=max(peaks.values()), sites_over_0p90=sum(v > .9 for v in peaks.values()),
                                     sites_over_1p00=sum(v > 1 for v in peaks.values()))
        write(samples/f'{tag}.json', dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
              inputs=[dict(name=f'input_{j}', values=row.tolist()) for j, row in enumerate(inputs)],
              expected_outputs=[dict(name=f'output_{j}', values=row.tolist()) for j, row in enumerate(expected)]))
    rows = result['samples'].values()
    result['gates'].update(sample_count=len(rows) == len(TAGS[arm]), math=all(row['math_pass'] for row in rows),
                           peaks=all(row['max_boot_peak'] <= .55
                                     and row['sites_over_0p90'] == row['sites_over_1p00'] == 0 for row in rows))
    return result


def _mac_worker(args):
    import resource

    result = dict(status='blocked')
    started = perf_counter()
    try:
        if args.component == 'references':
            result.update(fused._references(args))
        elif args.component == 'repack':
            result.update(baseline._repack(args))
            result['gates'] = {'packing': (
                result['calibration_samples'], result['boots'], result['sumM'], result['layout'], result['gap']
            ) == (83, BOOT_COUNT, 9937, 'multi_token', 128)}
        else:
            result.update(_emit_arm(args))
        result['status'] = 'complete'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      child_peak_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                      wall_s=perf_counter()-started)
        write(args.output/f'{args.component}.json', result)


def _mac(args):
    from arranger.experiments.r15a_gpu_replan_eval import run_component

    command = [sys.executable, '-B', '-m', __spec__.name, 'mac', '--output', str(args.output),
               '--baseline', str(args.baseline), '--model', str(args.model), '--r22c', str(args.r22c)]
    report = dict(status='R22D_BLOCKED_MAC_GATE', components={}, **DATA_READS)
    try:
        for name in ('calibrated.ptdsl', 'frozen-approximations.json'):
            (args.output/name).symlink_to(args.baseline/name)
        for component in COMPONENTS:
            row = run_component(args.output, command, component)
            report['components'][component] = row
            if row['status'] != 'complete' or row['exit_code'] or not all(row['gates'].values()):
                report['blocked_component'] = component
                break
        else:
            stage = args.output/'staged'
            package = args.output/report['components']['repack']['package']
            shutil.copytree(package, stage/'package')
            for name in ('val20_manifest.json', 'exact_logits.npy'):
                shutil.copy2(args.baseline/name, stage/name)
            old = read(args.baseline/'a800-summary.json')
            prior = read(args.r22c/'a800-summary.json')
            approx = np.load(args.output/'approx_logits.npy', mmap_mode='r', allow_pickle=False)
            peaks = np.max(np.abs(approx), axis=1)
            previous = {
                arm: dict(old['summaries'][arm], rel_max_imag=max(
                    old['arms'][arm]['runs'][tag]['max_abs_imag']/float(peaks[VAL_TAGS.index(tag)])
                    for tag in TAGS[arm]))
                for arm in ARMS
            }
            write(stage/'selection.json', dict(status=MAC_PASS, package='package', mac=report['components'],
                                               r22b=previous, r22c=prior['summaries']))
            stage.rename(args.output/'stage')
            report['status'] = MAC_PASS
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        write(args.output/'mac-summary.json', report)
        print(report['status'], report.get('blocked_component', ''), flush=True)
    return 0 if report['status'] == MAC_PASS else 1


def stage_verdict(arms, r22b, r22c):
    verdict = fused.stage_verdict(arms, r22b)
    verdict['status'] = verdict['status'].replace('R22C_', 'R22D_', 1)
    verdict['comparison'] = {
        arm: dict(r22b=dict(r22b[arm], boots=baseline.GRAPH[arm][0]),
                  r22c=dict(r22c[arm], boots=fused.BOOT_COUNT),
                  r22d=dict(verdict['summaries'][arm], boots=BOOT_COUNT))
        for arm in ARMS}
    return verdict


def _a800(args):
    from arranger.experiments import r15b_a800_resnet20_eval as gpu
    from arranger.experiments import r19c_s2c_precision_speed_eval as r19c
    from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import _assert_a800

    root = args.root
    gpu.UUID = GPU_UUID
    gpu.GPU_QUERY.insert(1, '--id=' + GPU_UUID)
    result = dict(status='R22D_BLOCKED_A800_JOB', job=int(JOB), node=NODE, gpu_uuid=GPU_UUID, profile=Q50_BOOT,
                  arms={}, binary_rebuilds=0, slurm_jobs_created=0, slurm_jobs_cancelled=0,
                  formal_security='NOT_MET', **DATA_READS)
    try:
        _assert_a800(root)
        if not os.access(args.hecate_opt, os.X_OK) or not os.access(args.runner, os.X_OK):
            raise ValueError('Locked A800 executables must be available')
        stage = root/'stage'
        selected = read(stage/'selection.json')
        if selected['status'] != MAC_PASS:
            raise ValueError(f'{MAC_PASS} is required before A800 compilation')
        package = stage/selected['package']
        exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
        manifest = read(stage/'val20_manifest.json')
        if exact.shape != (len(VAL_TAGS), baseline.VOCAB_SIZE) or [r['position'] for r in manifest] != list(range(len(VAL_TAGS))):
            raise ValueError('Missing frozen 20-prompt exact references')
        result['status'] = 'R22D_BLOCKED_A800_EXECUTION'
        r19c._assert_a800 = _assert_a800
        for arm in ARMS:
            r19c._settle_gpu(root)
            result['arms'][arm] = fused._run_arm(args, package, arm, exact, manifest)
        result.update(stage_verdict(result['arms'], selected['r22b'], selected['r22c']))
        result['samples'] = sum(s['samples'] for s in result['summaries'].values())
        result['native_boots'] = sum(s['native_boots'] for s in result['summaries'].values())
        print(result['status'], flush=True)
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        write(root/'a800-summary.json', result)


def verify_a800(output):
    """Verify native Boot identities and all acceptance metrics from the raw reports."""
    root = Path(output)
    stage, evidence = root/'stage', root/'a800-evidence'
    result = read(root/'a800-summary.json')
    selected = read(stage/'selection.json')
    package = stage/selected['package']
    moduli = read(package/'config/moduli.json')
    exact = np.load(stage/'exact_logits.npy', mmap_mode='r', allow_pickle=False)
    manifest = read(stage/'val20_manifest.json')
    arms, lines = {}, []
    for arm in ARMS:
        path = evidence/arm
        audit = read(path/'compiled/runtime-plan-only-audit.json')
        plan_file, = (path/'compiled').glob('*.runtime-plan.json')
        expected = fused._check_compiled(arm, read(plan_file), audit)
        runs = {}
        for tag in TAGS[arm]:
            fixture = read(stage/arm/'samples'/f'{tag}.json')
            values = fused._score_run(tag, fixture, path/tag, exact, manifest, expected, moduli, GRAPH[arm][4],
                                      fused._independent_trace)
            recorded = result['arms'][arm]['runs'][tag]
            for key, value in values.items():
                equal = (math.isclose(value, recorded[key], rel_tol=1e-12, abs_tol=1e-14)
                         if type(value) is float else value == recorded[key])
                if not equal:
                    raise ValueError(f'{arm}/{tag} mismatch in recomputed {key}')
            runs[tag] = values
        arms[arm] = dict(runs=runs, compiled_boots=audit['boot_count'])
        lines.append(f'{arm}: {len(runs)} decodes and {BOOT_COUNT*len(runs)} native Boot events passed')
    verified = stage_verdict(arms, selected['r22b'], selected['r22c'])
    if any(verified[key] != result[key] for key in ('status', 'gates', 'original_tolerance_passed_count', 'formal_security')):
        raise ValueError('Independent A800 acceptance differs from the recorded verdict')
    with (root/'a800-verification.log').open('x') as log:
        log.write('\n'.join((*lines, verified['status']))+'\n')
    return verified


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    mac, a800 = commands.add_parser('mac'), commands.add_parser('a800')

    def absolute(value):
        return Path(value).expanduser().resolve()

    for name in ('output', 'baseline', 'model', 'r22c'):
        mac.add_argument('--'+name, type=absolute, required=name != 'output')
    mac.add_argument('--component', choices=COMPONENTS)
    for name in ('root', 'hecate-opt', 'runner'):
        a800.add_argument('--'+name, type=absolute, required=True)
    args = parser.parse_args(argv)
    if args.command == 'a800':
        return _a800(args)
    if sys.platform != 'darwin':
        parser.error('R22d offline workers require the Mac RSS guard')
    args.output = args.output or Path(os.environ.get('PT_RESULTS', RESULTS_DIR))/'r22d'
    args.output.mkdir(parents=True, exist_ok=True)
    return _mac_worker(args) if args.component else _mac(args)


if __name__ == '__main__':
    sys.exit(main())

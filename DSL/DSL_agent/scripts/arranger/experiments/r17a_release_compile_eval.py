"""Measure R17a frozen-plan equivalence on Mac and release compilation in an existing job."""

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from time import perf_counter


PHASES = ('initialization', 'execution', 'finalization')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, result):
    with Path(path).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


def plan_terms(plan):
    source_nodes = sorted({row[-1] for key in ('substitutions', 'outputs') for row in plan[key]})
    if len(source_nodes) != plan['boots']:
        raise ValueError('Refresh plan has inconsistent Boot sources')
    return dict(boots=plan['boots'], cuts=plan['cuts'], boot_nodes=source_nodes,
                boot_atten_k=plan.get('boot_atten_k', {}))


def mode_a_fixture(output):
    import numpy as np
    import torch
    from arranger.data.samples import Samples
    from arranger.pipeline import ModularPipeline
    from arranger.pipeline_config import PipelineConfig

    class SmallClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 2, dtype=torch.float64)
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor([[1, .5, 0, .25], [-.5, 1, .25, 0]], dtype=torch.float64))
                self.linear.bias.fill_(0.125)

        def forward(self, x):
            return self.linear(x)

    xs = [{'x': np.array([values], dtype=np.float64)}
          for values in ((1, 2, 1, 0), (.5, 1, .5, 1), (0, 1, 1, 0))]
    ids = [str(i) for i in range(len(xs))]
    config = PipelineConfig.default().with_overrides(
        ['refresh.planner=external_compiler', 'refresh.boot_range_guard=false', 'emit.emitter=hecate_py'])
    work = ModularPipeline(config).run(output_dir=output, stop_after='synthesis',
                                      inputs=dict(model=SmallClassifier().eval(), samples=Samples('tensor', xs, ids),
                                                  split=dict(calibration=[0, 1, 2], heldout=[], confirm=[], report=[])))
    return list(work)


def audit_terms(rows):
    return {str(row['output_id']): (int(row['input_level']), row['input_scale_log2'], int(row.get('atten_k', 0)))
            for row in rows}


def run_mac(output, assets):
    import numpy as np
    import resource
    from arranger.export.poseidon_gpu_boot import audit_compile_runtime_plan_only

    config = read(assets)
    stages = mode_a_fixture(output/'mode-a')
    if stages != ['intake', 'synthesis']:
        raise ValueError('Mode A did not stop at synthesis')
    result = {'mode_a': {'stages': stages, 'path': str(output/'mode-a/synthesis')}, 'mode_b': {}}
    fixture = Path(config['resnet_fixture'])
    if read(fixture/'recovery-report.json')['sample'] != 'train:0':
        raise ValueError('Mode B requires the authorized train:0 fixture')
    with np.load(fixture/'input.npz', allow_pickle=False) as data:
        image = data['img']
    if image.ndim == 3:
        image = image[None]
    calibration = output/'resnet-calibration.npz'
    np.savez(calibration, img=image)
    source = Path(config['resnet_frozen'])
    for planner, reference_key, count in (('agent_waterline', 'waterline_plan', 51), ('agent_native', 'native_plan', 27)):
        destination = output/planner
        command = [sys.executable, '-B', '-m', 'arranger.pipeline', '--start-from', 'refresh',
                   '--stop-after', 'refresh', '--output', str(destination), '--program', str(source/'program.ptdsl'),
                   '--weights', config['resnet_weights'], '--approximations', str(source/'config/approximations.json'),
                   '--calibration-inputs', str(calibration), '--set', f'refresh.planner={planner}',
                   '--set', f'refresh.native_scale={"true" if planner == "agent_native" else "false"}']
        subprocess.run(command, check=True)
        plan = read(destination/'refresh/contract.json')['refresh_plan']
        terms = plan_terms(plan)
        match = terms == plan_terms(read(config[reference_key]))
        if plan['boots'] != count or not match:
            raise ValueError(f'{planner} differs from the frozen RefreshPlan')
        result['mode_b'][planner] = dict(boots=count, cuts=len(terms['cuts']), matches_frozen=match,
                                        attenuated_boots=len(terms['boot_atten_k']), contract=str(destination/'refresh/contract.json'))

    compiled = Path(config['bert_compiled'])
    trace, package = Path(config['bert_trace']), Path(config['bert_package'])
    started = perf_counter()
    audit = audit_compile_runtime_plan_only(trace/'trace_model.mlir.gz', compiled, package,
                                            audit_path=output/'bert-runtime-plan-only-audit.json')
    elapsed = perf_counter() - started
    full = read(compiled/'agent_boot_audit.json')
    plan = read(compiled/audit['plan'])
    frozen_full = read(config['bert_full_summary'])
    output_set = list(map(str, plan['final_outputs']))
    values = {str(row['id']): row for row in plan['values']}
    exact = (audit['boot_count'] == len(full['boots']) == 1400
             and audit_terms(audit['boots']) == audit_terms(full['boots'])
             and audit['max_input_scale_drift'] == frozen_full['max_scale_drift']
             and audit['final_outputs'] == output_set
             and [values[identifier]['scale_log2'] for identifier in output_set] == frozen_full['output_scales'])
    if not exact:
        raise ValueError('BERT cached RuntimePlan audit differs from the existing full audit')
    peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    if sys.platform != 'darwin':
        peak *= 1024
    if peak > 4 * 2**30:
        raise ValueError('Mac peak RSS exceeded 4 GiB')
    result.update(bert=dict(boots=audit['boot_count'], final_outputs=len(output_set),
                            max_input_scale_drift=audit['max_input_scale_drift'], exact=exact, audit_s=elapsed),
                  peak_rss_bytes=peak, status='MAC_STAGES_PASSED')
    write(output/'mac-summary.json', result)


def artifact_size(path):
    return path.stat().st_size if path.is_file() else sum(item.stat().st_size for item in path.rglob('*') if item.is_file())


def capability_probe(compiler, output):
    probe = subprocess.run([str(compiler), '--help'], check=True, capture_output=True, text=True)
    text = probe.stdout + probe.stderr
    (output/'hecate-help.log').write_text(text)
    match = re.search(r'^[ \t]*--runtime-plan-format[^\n]*\n(?:[ \t]+=[^\n]*\n)*', text, re.MULTILINE)
    capabilities = dict(elide_large_attrs='--mlir-elide-elementsattrs-if-larger' in text,
                        binary_format=bool(match and re.search(r'\bbinary\b', match.group())))
    write(output/'hecate-capabilities.json', capabilities)
    return capabilities


def compare_json(debug, release):
    left, right = debug['plan_only'], release['plan_only']
    if (debug['op_counts'] != release['op_counts'] or debug['bundle_bytes'] != release['bundle_bytes']
            or left['final_outputs'] != right['final_outputs']
            or left['level_atten_multiset'] != right['level_atten_multiset']):
        raise ValueError('Release RuntimePlan counts, Boot contract, final outputs, or bundle size differ')
    boot_key = lambda row: (row['input_level'], row['atten_k'], row['output_level'],
                            row['input_scale_log2'], row['output_scale_log2'])
    left_types, right_types = (sorted(map(boot_key, report['boots'])) for report in (left, right))
    for a, b in zip(left_types, right_types, strict=True):
        if a[:3] != b[:3] or any(abs(x-y) > 1e-12 for x, y in zip(a[3:], b[3:])):
            raise ValueError('Release RuntimePlan Boot input/output type differs')
    if (debug['final_levels'] != release['final_levels']
            or any(abs(a-b) > 1e-12 for a,b in zip(debug['final_scales'], release['final_scales'], strict=True))):
        raise ValueError('Release RuntimePlan final output parameters differ')


def gpu_idle():
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,utilization.gpu,memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    rows = [row.split(', ') for row in info.strip().splitlines()]
    selected = [row for row in rows if row[0].endswith('d12b6')]
    busy = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                                    '--format=csv,noheader,nounits'], text=True)
    if (len(selected) != 1 or int(selected[0][1]) > 5 or int(selected[0][2]) < 40960
            or selected[0][0] in busy):
        raise RuntimeError(f'Expected idle A800 d12b6; observed {info.strip()} and {busy.strip()}')
    return dict(uuid=selected[0][0], utilization=int(selected[0][1]), memory_free_mib=int(selected[0][2]))


def run_a800(root, assets):
    if os.environ.get('SLURM_JOB_ID') != '5473110' or socket.gethostname().split('.')[0] != 'gpu4':
        raise RuntimeError('A800 compilation requires existing job 5473110 on gpu4')
    compiler_path = shutil.which('hecate-opt')
    if compiler_path is None:
        raise RuntimeError('Locked hecate-opt does not resolve')
    compiler = Path(compiler_path)
    sys.path.insert(0, str(root/'tools'))
    from compile_model import package_argv, run_compilation
    from poseidon_gpu_boot import audit_compile_runtime_plan_only

    config = read(assets)
    gpu = gpu_idle()
    caps = capability_probe(compiler, root)
    models = {}
    for model, count in (('resnet20', 27), ('bert-layer0', 1400)):
        paths = config[model]
        package, trace = Path(paths['package']), Path(paths['trace'])
        destination = root/model
        destination.mkdir()
        modes = {}
        for name, profile, format_, audit in (
                ('debug_verify', 'debug_verify', 'json', 'full'),
                ('release_json', 'release', 'json', 'full' if caps['elide_large_attrs'] else 'runtime_plan_only'),
                ('release_binary', 'release', 'binary', 'off')):
            active = gpu_idle()
            print(f'{model} {name} on {active["uuid"]}', flush=True)
            target = destination/name
            argv = package_argv(package, compiler, trace, target, compile_profile=profile, plan_format=format_,
                                elide_large_attrs=caps['elide_large_attrs'], omit_debuginfo=audit != 'full')
            with (destination/f'{name}.log').open('x') as log:
                log.write(json.dumps(argv) + '\n')
                log.flush()
                sys.path.insert(0, str(package))
                try:
                    with redirect_stdout(log), redirect_stderr(log):
                        code, compile_s, audit_s = run_compilation(package, trace, target, argv, audit=audit, log=log)
                finally:
                    sys.path.pop(0)
            if code != 0:
                raise subprocess.CalledProcessError(code, argv)
            bundle, = target.glob('*.bundle')
            expected_suffix = 'json' if format_ == 'json' else 'bin'
            plan_path, = target.glob(f'*.runtime-plan.{expected_suffix}')
            stats = dict(compile_s=compile_s, audit_full_s=audit_s if audit == 'full' else None,
                         audit_plan_only_s=audit_s if audit == 'runtime_plan_only' else None,
                         lowered_mlir_bytes=(target/'lowered.mlir').stat().st_size,
                         plan_bytes=plan_path.stat().st_size, bundle_bytes=artifact_size(bundle))
            if stats['bundle_bytes'] <= 0 or stats['plan_bytes'] <= 0:
                raise ValueError(f'Empty compiled {model} {name} artifacts')
            if format_ == 'json':
                audit_path = target/'agent_boot_audit.json'
                if audit == 'full':
                    start = perf_counter()
                    report = audit_compile_runtime_plan_only(trace, target, package,
                                                              audit_path=target/'runtime-plan-only-audit.json')
                    stats['audit_plan_only_s'] = perf_counter() - start
                    if audit_terms(read(audit_path)['boots']) != audit_terms(report['boots']):
                        raise ValueError(f'MLIR audit and RuntimePlan audit differ for {model} {name}')
                else:
                    report = read(audit_path)
                if report['boot_count'] != count:
                    raise ValueError(f'Unexpected native Boot count for {model} {name}')
                plan = read(plan_path)
                values = {str(row['id']): row for row in plan['values']}
                stats.update(plan_only=report, boot_count=count,
                             op_counts=dict(Counter(step['op'] for phase in PHASES for step in plan[phase]
                                                    if step['kind'] == 'compute')),
                             final_levels=[values[row]['level'] for row in report['final_outputs']],
                             final_scales=[values[row]['scale_log2'] for row in report['final_outputs']])
            stats['compile_speedup'] = (modes['debug_verify']['compile_s'] / compile_s) if modes else 1.0
            modes[name] = stats
            write(destination/f'{name}-metrics.json', {key: value for key, value in stats.items() if key != 'plan_only'})
            if name == 'release_json':
                compare_json(modes['debug_verify'], stats)
        models[model] = {name: {key: value for key, value in stats.items() if key != 'plan_only'}
                         for name, stats in modes.items()}
    write(root/'a800-compile-summary.json', dict(gpu=gpu, capabilities=caps, models=models))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('mac', 'a800'), required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--assets', type=Path)
    args = parser.parse_args(argv)
    destination = args.output if args.stage == 'mac' else args.root
    if destination is None:
        parser.error('Use --output for Mac or --root for A800')
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    assets = args.assets or destination/f'{args.stage}-inputs.json'
    if args.stage == 'mac':
        run_mac(destination, assets)
    else:
        run_a800(destination, assets)


if __name__ == '__main__':
    main()

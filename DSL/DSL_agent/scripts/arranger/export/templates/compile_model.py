"""Substitute paths into the exported compiler command and execute it once."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter


ROOT = Path(__file__).resolve().parent


def compile_options(argv, *, compile_profile='debug_verify', plan_format='json',
                    reserve_bytes=None, elide_large_attrs=False, omit_debuginfo=False):
    if compile_profile not in ('debug_verify', 'release') or plan_format not in ('json', 'binary'):
        raise ValueError('Unknown compile profile or RuntimePlan format')
    if reserve_bytes is not None and (type(reserve_bytes) is not int or reserve_bytes <= 0):
        raise ValueError('Reserve bytes must be a positive integer')
    removed = set()
    if compile_profile == 'release':
        removed.update(('--mlir-disable-threading', '--verify-each'))
        if omit_debuginfo:
            removed.add('--mlir-print-debuginfo')
    result = [arg for arg in argv if arg not in removed]
    overrides = {}
    if plan_format == 'binary':
        overrides['--runtime-plan-format='] = 'binary'
    if reserve_bytes is not None:
        overrides['--runtime-plan-reserve-bytes='] = str(reserve_bytes)
    for flag, value in overrides.items():
        matches = [i for i, arg in enumerate(result) if arg.startswith(flag)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one compiler argument for {flag}')
        result[matches[0]] = flag + value
    elide = '--mlir-elide-elementsattrs-if-larger=16'
    if compile_profile == 'release' and elide_large_attrs and elide not in result:
        result.insert(result.index('-o') if '-o' in result else len(result), elide)
    return result


def package_argv(package, hecate_opt, trace, output, **options):
    substitutions = dict(hecate_opt=str(hecate_opt.resolve()), input=str(trace.resolve()),
                         package=str(package.resolve()), output_dir=str(output.resolve()))
    template = json.loads((package/'config/compile_argv.json').read_text())
    return [arg.format(**substitutions) for arg in compile_options(template, **options)]


def run_compilation(package, trace, output, argv, *, audit='full', log=None):
    gpu = (package/'poseidon_gpu_boot.py').is_file()
    if gpu and not (trace.parent/'agent_boot_trace.json').is_file():
        raise ValueError('Poseidon GPU compilation requires Agent Boot trace evidence')
    output.mkdir(parents=True)
    started = perf_counter()
    if trace.suffix == '.gz' or Path(str(trace)+'.gz').exists():
        import importlib
        config = json.loads((package/'config/model.json').read_text())
        streams = importlib.import_module(config['name']+'.core.manage.streams')
        code = streams.run(argv, cwd=output, stdout=log, stderr=subprocess.STDOUT if log else None).returncode
    else:
        code = subprocess.run(argv, check=False, stdout=log, stderr=subprocess.STDOUT if log else None).returncode
    compile_s = perf_counter() - started
    started = perf_counter()
    if code == 0 and gpu and audit == 'full':
        from poseidon_gpu_boot import audit_compile
        audit_compile(trace, output/'lowered.mlir', package)
    elif code == 0 and gpu and audit == 'runtime_plan_only':
        from poseidon_gpu_boot import audit_compile_runtime_plan_only
        audit_compile_runtime_plan_only(trace, output, package)
    elif code == 0 and audit == 'off':
        if not (any(output.glob('*.bundle')) and any(output.glob('*.runtime-plan.*'))):
            raise ValueError('Compiler did not write a bundle and RuntimePlan')
    audit_s = perf_counter() - started if code == 0 and gpu and audit != 'off' else 0.0
    return code, compile_s, audit_s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hecate-opt", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mode", choices=("compiler", "managed"), default="compiler")
    parser.add_argument('--compile-profile', choices=('debug_verify', 'release'), default='debug_verify')
    parser.add_argument('--plan-format', choices=('json', 'binary'), default='json')
    parser.add_argument('--reserve-bytes', type=int)
    parser.add_argument('--elide-large-attrs', action='store_true')
    parser.add_argument('--audit', choices=('full', 'runtime_plan_only', 'off'), default='full')
    args = parser.parse_args()
    if args.plan_format == 'binary' and args.audit != 'off':
        parser.error('binary RuntimePlan requires --audit off')
    if args.reserve_bytes is not None and args.reserve_bytes <= 0:
        parser.error('--reserve-bytes must be positive')
    substitutions = dict(hecate_opt=str(args.hecate_opt.resolve()), input=str(args.input.resolve()),
                         package=str(ROOT), output_dir=str(args.output_dir.resolve()))
    gpu = (ROOT/'poseidon_gpu_boot.py').is_file()
    if gpu and args.mode != 'compiler':
        parser.error('Poseidon GPU compilation requires the explicit Agent Boot trace')
    if args.mode == 'managed':
        if (args.compile_profile, args.plan_format, args.reserve_bytes, args.elide_large_attrs,
                args.audit) != ('debug_verify', 'json', None, False, 'full'):
            parser.error('RuntimePlan options require compiler mode')
        import importlib
        config = json.loads((ROOT/'config/model.json').read_text())
        streams = importlib.import_module(config['name']+'.core.manage.streams')
        template = json.loads((ROOT/'config/managed_compile_argv.json').read_text())
        commands = [[a.format(**substitutions) for a in argv] for argv in template]
        if args.dry_run:
            print(json.dumps(commands))
            return 0
        if args.output_dir.exists():
            parser.error('Use a new output directory; existing artifacts are preserved')
        args.output_dir.mkdir(parents=True)
        for argv in commands:
            result = streams.run(argv,cwd=args.output_dir)
            if result.returncode:
                return result.returncode
        return 0
    try:
        argv = package_argv(ROOT, args.hecate_opt, args.input, args.output_dir,
                            compile_profile=args.compile_profile, plan_format=args.plan_format,
                            reserve_bytes=args.reserve_bytes, elide_large_attrs=args.elide_large_attrs,
                            omit_debuginfo=args.audit in ('runtime_plan_only', 'off'))
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(argv))
        return 0
    if args.output_dir.exists():
        parser.error("Use a new output directory; existing artifacts are preserved")
    if gpu and not (args.input.parent/'agent_boot_trace.json').is_file():
        parser.error('Poseidon GPU compilation requires Agent Boot trace evidence')
    return run_compilation(ROOT, args.input, args.output_dir, argv, audit=args.audit)[0]


if __name__ == "__main__":
    raise SystemExit(main())

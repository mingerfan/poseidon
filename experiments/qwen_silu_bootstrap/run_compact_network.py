#!/usr/bin/env python3
"""Verify frozen inputs and launch a persistent official-network benchmark."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--profiles', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-layers', type=int, default=24)
    parser.add_argument('--validation-mode', choices=['strict', 'report-only'], default='strict')
    args = parser.parse_args()
    profiles = args.profiles.resolve()
    manifest = json.loads((profiles / 'network.json').read_text())
    model, trace = Path(manifest['model']), Path(manifest['trace'])
    if sha256(model / 'model.safetensors') != manifest['checkpoint_sha256']:
        raise ValueError('checkpoint hash differs from frozen calibration')
    for name, digest in manifest['trace_sha256'].items():
        if sha256(trace / name) != digest:
            raise ValueError('calibration oracle hash mismatch: ' + name)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'launch.json').exists():
        raise ValueError('choose a new output directory to preserve existing evidence')
    dependencies = subprocess.check_output(['ldd', str(args.binary.resolve())], text=True)
    core_library = next(Path(line.split('=>')[1].split()[0]) for line in dependencies.splitlines()
                        if 'libposeidon_shared' in line)
    # Keep the running job reproducible even if development builds change.
    artifacts = output / 'artifacts'
    artifacts.mkdir()
    binary_snapshot = artifacts / args.binary.name
    library_snapshot = artifacts / core_library.name
    shutil.copy2(args.binary, binary_snapshot)
    shutil.copy2(core_library, library_snapshot)
    profile_snapshot = output / 'profiles'
    shutil.copytree(profiles, profile_snapshot)
    command = ['/usr/bin/time', '-v', str(binary_snapshot),
               '--model', str(model), '--profiles', str(profile_snapshot),
               '--input-id', str(manifest['input_ids'][0]),
               '--max-layers', str(args.max_layers),
               '--report', str(output / 'results.json'),
               '--log-file', str(output / 'network.log')]
    if args.validation_mode != 'strict':
        command.extend(['--validation-mode', args.validation_mode])
    profile_names = {value for layer in manifest['layers'] for value in layer.values()
                     if isinstance(value, str) and value.endswith('.json')}
    profile_names.update([manifest['final_inverse'], manifest['final_normalized']])
    environment = dict(os.environ, OMP_NUM_THREADS='16', OPENBLAS_NUM_THREADS='1')
    environment['LD_LIBRARY_PATH'] = str(artifacts) + (
        ':' + environment['LD_LIBRARY_PATH'] if environment.get('LD_LIBRARY_PATH') else '')
    snapshot_dependencies = subprocess.check_output(['ldd', str(binary_snapshot)], env=environment, text=True)
    if str(library_snapshot) not in snapshot_dependencies:
        raise ValueError('snapshot executable is not loading its frozen Poseidon library')
    with (output / 'process.log').open('wb') as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
    record = dict(pid=process.pid, process_group=process.pid,
                  started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  command=command, binary_sha256=sha256(args.binary),
                  validation_mode=args.validation_mode,
                  original_binary=str(args.binary.resolve()), original_profiles=str(profiles),
                  profile_manifest_sha256=sha256(profiles / 'network.json'),
                  checkpoint_sha256=manifest['checkpoint_sha256'],
                  poseidon_library=str(library_snapshot), poseidon_library_sha256=sha256(library_snapshot),
                  profile_sha256={name: sha256(profiles / name) for name in sorted(profile_names)},
                  environment={key: environment[key] for key in
                               ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LD_LIBRARY_PATH']},
                  cpu_info=Path('/proc/cpuinfo').read_text().split('\n\n')[0])
    (output / 'launch.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'pid': process.pid, 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()

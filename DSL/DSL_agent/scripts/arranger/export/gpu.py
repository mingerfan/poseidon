"""Repack a frozen PT-Agent export for the Poseidon single-GPU native Boot profile."""

import argparse
import ast
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from ..dsl.parser import parse
from ..cost import (POSEIDON_GPU32768_S2C_PROFILE, POSEIDON_GPU32768_S2C_Q50P25_PROFILE,
                    POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE,
                    POSEIDON_GPU_NATIVE_PROFILE, POSEIDON_GPU_PROFILE, PROFILES)
from ..paths import PROFILES_DIR
from .package import export_package
from .templates.compile_model import compile_options


class PoseidonGpuProfile:
    """The profile pair used by framework scripts/qwen3_dsl/compile_plans.py."""

    name = POSEIDON_GPU_PROFILE

    def __init__(self, scale_mode='waterline'):
        profiles = {'waterline': POSEIDON_GPU_PROFILE, 'native': POSEIDON_GPU_NATIVE_PROFILE,
                    's2c_v4': POSEIDON_GPU32768_S2C_PROFILE,
                    's2c_q50p25': POSEIDON_GPU32768_S2C_Q50P25_PROFILE,
                    's2c_ladder': POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE}
        if scale_mode not in profiles:
            raise ValueError('Invalid GPU scale mode')
        self.name = profiles[scale_mode]
        self.scale_mode = scale_mode
        self.s2c = scale_mode in ('s2c_v4', 's2c_q50p25', 's2c_ladder')
        directory = profiles['s2c_q50p25'] if scale_mode == 's2c_ladder' else self.name
        self.directory = PROFILES_DIR / (directory if self.s2c else POSEIDON_GPU_PROFILE)
        self.spec_path = self.directory / 'operator-spec.json'
        self.spec = json.loads(self.spec_path.read_text())
        self.context = self.spec['context']
        self.boot, = self.spec['boot_profiles']
        self.boot_id = self.boot['profile_id']
        self.slots = self.context['poly_degree'] // 2
        bit_widths = set(self.context['rns_moduli_log2'])
        self.compiler = json.loads((self.directory / 'compiler-profile.json').read_text())
        if self.s2c:
            primes = json.loads((self.directory / 'moduli.json').read_text())
            self.q_primes = primes['q_primes']
            self.p_primes = primes['p_primes']
            if (self.spec['rescale_mode'] != 'lazy' or 'rns_moduli' in self.context
                    or len(self.q_primes) != len(self.context['rns_moduli_log2'])
                    or len(self.p_primes) != (22 if scale_mode == 's2c_v4' else 25)
                    or [q.bit_length() for q in self.q_primes] != self.context['rns_moduli_log2']):
                raise ValueError('Invalid S2C V4 modulus contract')
        else:
            if len(bit_widths) != 1 or self.spec['rescale_mode'] != 'native':
                raise ValueError('Poseidon GPU profile requires native rescale and equal-width Q')
            width, = bit_widths
            level_budget = self.boot['output_level'] - self.spec['levels']['lower_bound'] + 1
            self.compiler.update(polynomialDegree=self.context['poly_degree'], rescalingFactor=width,
                                 levelUpperBound=level_budget, bootstrapLevelUpperBound=level_budget,
                                 bootstrapLevelLowerBound=1)

    def compile_template(self, *, compile_profile='debug_verify', plan_format='json',
                         reserve_bytes=None, elide_large_attrs=False, omit_debuginfo=False):
        # The digest is required by RuntimePlan as operator-spec identity metadata.
        digest = hashlib.sha256(self.spec_path.read_bytes()).hexdigest()
        spec = '{package}/config/operator-spec.json'
        mib = 2**20
        gib = 2**30
        schedule = ['--runtime-plan-plaintext-schedule=eager'] if self.s2c else [
            '--runtime-plan-plaintext-schedule=waterline',
            '--runtime-plan-prepare-backend=auto', f'--runtime-plan-gpu-budget-bytes={31 * gib}',
            f'--runtime-plan-reserve-bytes={6 * gib}', f'--runtime-plan-workspace-bytes-per-op={gib}',
            f'--runtime-plan-host-budget-bytes={64 * gib}', f'--runtime-plan-pinned-budget-bytes={gib}',
            f'--runtime-plan-raw-budget-bytes={64 * mib}', '--runtime-plan-waterline-fraction=0.5',
            '--runtime-plan-lookahead-groups=128',
        ]
        argv = [
            '{hecate_opt}', '{input}', '--ckks-to-runtime-plan',
            '--ckks-config={package}/config/compiler-config.json',
            f'--waterline={self.context["default_scale_log2"]}',
            f'--bootstrap-scale={self.boot["output_scale_log2"]}',
            '--mlir-disable-threading', '--verify-each', '--polynomial-optimizations=none',
            '--mlir-print-op-generic', '--mlir-print-debuginfo', '--runtime-plan-id=3101',
            f'--runtime-plan-target-id={self.spec["target_id"]}',
            '--runtime-plan-capability-version=1',
            f'--runtime-plan-operator-spec-id={self.spec["spec_id"]}',
            f'--runtime-plan-operator-spec-version={self.spec["version"]}',
            f'--runtime-plan-operator-spec-sha256=sha256:{digest}',
            f'--runtime-plan-context-id={self.context["context_id"]}', '--runtime-plan-ntt=true',
            f'--runtime-plan-boot-profile={self.boot_id}', '--runtime-plan-boot-implementation=native',
            '--runtime-plan-inline-payload-max-bytes=4096',
            '--runtime-plan-device-count=1',
            '--runtime-plan-device-counts=1', f'--runtime-plan-operator-spec-path={spec}',
            '--runtime-plan-communication-profile-path={package}/config/communication-profile.json',
            '--runtime-plan-memory=true', '--runtime-plan-memory-reuse=true',
            '--runtime-plan-memory-report=true', *schedule, '--runtime-plan-format=json',
            '--runtime-plan-bundle-format=pack', '--runtime-plan-report-io=true',
            '-o', '{output_dir}/lowered.mlir',
        ]
        return compile_options(argv, compile_profile=compile_profile, plan_format=plan_format,
                               reserve_bytes=reserve_bytes, elide_large_attrs=elide_large_attrs,
                               omit_debuginfo=omit_debuginfo)

    def install(self, destination):
        (destination / 'compiler-config.json').write_text(json.dumps(self.compiler, indent=2) + '\n')
        for name in ('operator-spec.json', 'communication-profile.json'):
            shutil.copyfile(self.directory / name, destination / name)
        if self.s2c:
            shutil.copyfile(self.directory / 'moduli.json', destination / 'moduli.json')
        shutil.copyfile(Path(__file__).resolve().parents[1] / 'backends/gpu_scale.py',
                        destination.parent / 'gpu_scale.py')
        for script in ('poseidon_gpu_fixture.py', 'poseidon_gpu_boot.py', 'poseidon_gpu_scale.py',
                       'poseidon_gpu_search.py', 'poseidon_gpu_sensitivity.py', 'generic_gpu_mask.py'):
            shutil.copyfile(Path(__file__).with_name(script), destination.parent / script)

    def export_boot_range_cap(self, override):
        if (self.s2c and override is not None
                and (type(override) not in (int, float) or not math.isfinite(override) or not 0 < override <= 0.95)):
            raise ValueError('S2C Boot range cap must be finite and in (0, 0.95]')
        return override


def _with_multi_token_packs(program, *, feature_major=False):
    shapes = {param.name: param.shape for param in program.params}
    slots = program.header.slots
    qk_ops = [op for op in program.ops if op.kind == 'matmul' and op.attrs.get('transpose_b')]
    max_heads = max((op.attrs['heads'] for op in qk_ops), default=0)
    if feature_major and any(op.kind == 'matmul' and op.attrs.get('transpose_b') is not None
                             for op in program.ops):
        raise ValueError('multi_feature does not support attention matmul')

    def supports_dense(op, width, length, stride):
        heads, kv_heads = op.attrs['heads'], op.attrs['kv_heads']
        if heads != kv_heads or width % heads:
            return False
        dh = width // heads
        head_stride = max(dh, 1 << (length - 1).bit_length())
        return (dh > 0 and dh & (dh - 1) == 0 and stride % dh == 0
                and heads % (stride // dh) == 0 and stride % head_stride == 0)

    ops = []
    for op in program.ops:
        if op.kind != 'pack' or op.attrs['layout'] != 'token':
            ops.append(op)
            continue
        _, length, width = shapes[op.inputs[0]]
        default_stride = min(slots, 2 << (width - 1).bit_length())
        dense_stride = slots // length
        if feature_major:
            dense = (default_stride * length > slots and slots % length == 0
                     and dense_stride >= 2 and dense_stride & (dense_stride - 1) == 0
                     and width % dense_stride == 0)
            ops.append(replace(op, attrs=dict(op.attrs, layout='multi_feature',
                                              gap=dense_stride if dense else 1)))
            continue
        if (default_stride * length > slots and slots % length == 0
                and dense_stride >= 2 and dense_stride & (dense_stride - 1) == 0
                and width % dense_stride == 0
                and all(supports_dense(qop, width, length, dense_stride) for qop in qk_ops)):
            ops.append(replace(op, attrs=dict(op.attrs, layout='multi_token', gap=dense_stride)))
            continue
        stride = default_stride
        while max_heads and stride < slots:
            tokens_per_ct = min(length, slots // stride)
            token_groups = (length + tokens_per_ct - 1) // tokens_per_ct
            key_width = length if token_groups == 1 else token_groups * tokens_per_ct
            head_stride = 1 << (key_width - 1).bit_length()
            if max_heads * head_stride <= stride:
                break
            stride *= 2
        gap = stride if stride > default_stride else 1
        ops.append(replace(op, attrs=dict(op.attrs, layout='multi_token', gap=gap)))
    return replace(program, ops=tuple(ops))


def _gpu_program(text, profile, *, token_layout='token'):
    """Keep frozen arithmetic and replan its refreshes on the new layout."""
    original = parse(text)
    if original.header.refresh != 'agent' or original.header.placement != 'program-plan':
        raise ValueError('GPU repacking requires a frozen Agent program-plan')
    levels = PROFILES[profile.name]
    decorator, = [d for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)
                  for d in node.decorator_list if d.lineno == original.header.lineno]
    lines = text.splitlines(keepends=True)
    lines[decorator.lineno - 1:decorator.end_lineno] = [
        f'@fhe.program(slots={profile.slots}, refresh="agent", placement="program-plan", '
        f'l_max={levels["input_level"]}, boot_out_level={levels["boot_out_level"]})\n']
    source = ''.join(lines)
    program = parse(source)
    if token_layout in ('multi_token', 'multi_feature'):
        from ..dsl.printer import print_program

        source = print_program(_with_multi_token_packs(program, feature_major=token_layout == 'multi_feature'))
        program = parse(source)
    elif token_layout != 'token':
        raise ValueError('GPU token layout must be token, multi_token or multi_feature')
    return source, program


def repack(frozen_package, weights_path, output_root, *, scale_mode='waterline', calibration_inputs=None,
           boot_range_cap=None, token_layout='token', atten_noise_weight=0.0, conv_schedule='standard',
           boot_atten_mode='pow2', latency_model='profile'):
    frozen_package = Path(frozen_package)
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError('Use a new GPU export directory')
    source = frozen_package / 'program.ptdsl'
    config = frozen_package / 'config'
    approximations = json.loads((config / 'approximations.json').read_text())
    schema = json.loads((config / 'weight_schema.json').read_text())
    with np.load(weights_path, allow_pickle=False) as archive:
        if set(archive.files) != set(schema):
            raise ValueError('NPZ keys differ from the frozen weight schema')
        weights = {name: np.asarray(archive[name], dtype=np.float64) for name in schema}
    for name, array in weights.items():
        if list(array.shape) != schema[name] or not np.isfinite(array).all():
            raise ValueError(f'Invalid frozen weight {name}')

    profile = PoseidonGpuProfile(scale_mode)
    text, program = _gpu_program(source.read_text(), profile, token_layout=token_layout)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.poseidon-gpu-', dir=output_root.parent) as temporary:
        stage = Path(temporary) / 'export'
        provenance = os.path.relpath(source.resolve(), output_root.resolve())
        package = export_package(text, program, weights, stage, run_info={'program_path': provenance},
                                 frozen_approximations=approximations, gpu_profile=profile,
                                 calibration_inputs=calibration_inputs,
                                 boot_range_cap=profile.export_boot_range_cap(boot_range_cap),
                                 atten_noise_weight=atten_noise_weight, conv_schedule=conv_schedule,
                                 boot_atten_mode=boot_atten_mode, latency_model=latency_model)
        output_root.mkdir(exist_ok=False)
        try:
            for item in stage.iterdir():
                item.rename(output_root / item.name)
        except OSError:
            shutil.rmtree(output_root)
            raise
    return output_root / package.name


def repack_program(program_text, weights, approximations, output_root, *, run_info=None,
                   scale_mode='waterline', calibration_inputs=None, boot_range_cap=None, token_layout='token',
                   atten_noise_weight=0.0, conv_schedule='standard', boot_atten_mode='pow2',
                   latency_model='profile'):
    """Export a frozen component with newly planned GPU refresh locations."""
    from ..dsl.typecheck import referenced_weights

    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError('Use a new GPU export directory')
    original = parse(program_text)
    if (original.header.slots, original.header.l_max, original.header.boot_out_level,
            original.header.refresh, original.header.placement) != (16384, 5, 5, 'agent', 'program-plan'):
        raise ValueError('Expected a frozen CPU Agent program-plan')
    if not isinstance(approximations, dict):
        raise ValueError('Pass the original frozen approximation table')
    profile = PoseidonGpuProfile(scale_mode)
    text, program = _gpu_program(program_text, profile, token_layout=token_layout)
    names = referenced_weights(program)
    if not names <= weights.keys():
        raise ValueError(f'Missing frozen weights: {sorted(names-weights.keys())}')
    bound = {name: weights[name] for name in sorted(names)}
    if any(value.dtype != np.float64 for value in bound.values()):
        raise ValueError('Frozen GPU component weights must be float64')
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.poseidon-gpu-component-', dir=output_root.parent) as temporary:
        stage = Path(temporary)/'export'
        package = export_package(text, program, bound, stage, run_info=run_info,
                                 frozen_approximations=approximations, gpu_profile=profile,
                                 calibration_inputs=calibration_inputs,
                                 boot_range_cap=profile.export_boot_range_cap(boot_range_cap),
                                 atten_noise_weight=atten_noise_weight, conv_schedule=conv_schedule,
                                 boot_atten_mode=boot_atten_mode, latency_model=latency_model)
        stage.rename(output_root)
    return output_root/package.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-package', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scale-mode', choices=('waterline', 'native', 's2c_v4', 's2c_q50p25', 's2c_ladder'),
                        default='waterline')
    parser.add_argument('--token-layout', choices=('token', 'multi_token', 'multi_feature'), default='token')
    parser.add_argument('--conv-schedule', choices=('standard', 'factorized', 'factorized_cyclic'), default='standard')
    parser.add_argument('--boot-atten-mode', choices=('pow2', 'xavg_int', 'xavg_sens'), default='pow2')
    args = parser.parse_args()
    print(repack(args.frozen_package, args.weights, args.out,
                 scale_mode=args.scale_mode, token_layout=args.token_layout, conv_schedule=args.conv_schedule,
                 boot_atten_mode=args.boot_atten_mode))


if __name__ == '__main__':
    main()

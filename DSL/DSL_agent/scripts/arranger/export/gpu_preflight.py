"""Read-only physical admission for the fixed Poseidon GPU profile."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from ..backends.base import BackendError


GIB = 1024**3


class GpuPreflightError(ValueError):
    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(code, detail)


def _require(condition, code, detail):
    if not condition:
        raise GpuPreflightError(code, detail)


def check_profile_wordlen(spec):
    context = spec.get('context', {})
    primes = context.get('rns_moduli', ())
    _require(spec.get('target_id') == 'poseidon-ckks-gpu' and spec.get('rescale_mode') == 'native'
             and context.get('poly_degree') == 16384 and set(context.get('rns_moduli_log2', ())) == {30}
             and len(primes) == 50 and len(set(primes)) == 50
             and all(type(prime) is int and prime.bit_length() == 30 for prime in primes),
             'S0-PROFILE-WORDLEN', 'Expected N=16384, native rescale and 50 exact 30-bit Q primes')
    return dict(passed=True, poly_degree=16384, slots=8192, q_count=50, prime_bits=30)


def _program(value):
    from ..dsl.parser import parse

    return parse(value) if isinstance(value, str) else value


def frozen_plain_forward(program, weights, approximations, inputs):
    """Replay original scalar coefficients and retain every physical output slot."""
    from ..backends.packed_mock import MockSharedState, WindowedPackedMockBackend
    from ..lower import decode_outputs, lower, pack_inputs
    from ..kernels.layout import layout_blocks
    from ..plan import immutable_weight_key
    from ..search_budget import SearchBudget

    program = _program(program)
    arrays = [np.asarray(inputs[p.name], dtype=np.float64) for p in program.params]
    batch = len(arrays[0])
    if batch == 0 or any(len(x) != batch or not np.isfinite(x).all() for x in arrays):
        raise GpuPreflightError('S0-REPACK-MISMATCH', 'Expected finite aligned calibration samples')
    budget = SearchBudget(schedule='r14m2', packed_validation=True)
    state = MockSharedState(budget, immutable_weight_key(weights), (program.header.slots, program.name))
    backend = WindowedPackedMockBackend(program.header.slots, batch, shared_state=state)
    backend.bind(pack_inputs(program, arrays))
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            values, layouts = lower(program, weights, backend, frozen_approximations=approximations)
        outputs = [np.asarray(x.value) for x in values]
        blocks = [block for layout in layouts for _, _, block in layout_blocks(layout)]
        padding = []
        for value, block in zip(outputs, blocks, strict=True):
            if not hasattr(block, 'size'):
                raise ValueError('Expected a flat Transformer output block')
            padding.append(float(np.max(np.abs(value[..., block.size:]), initial=0.0)))
        return decode_outputs(outputs, layouts), outputs, padding
    finally:
        backend.release_batch()


def check_repack_semantics(program_16k, program_8k, weights, approximations, *,
                           calibration_inputs=None, expected_output_blocks=None):
    from ..dsl.ir import canonical
    from ..dsl.typecheck import check
    from ..kernels.layout import TokenLayout, layout_blocks, multi_flat_layout

    original, repacked = _program(program_16k), _program(program_8k)
    left, right = canonical(original), canonical(repacked)
    fields = ('slots', 'l_max', 'boot_out_level')
    x = tuple(left['header'].pop(key) for key in fields)
    y = tuple(right['header'].pop(key) for key in fields)
    code = 'S0-REPACK-MISMATCH'
    _require(x == (16384, 5, 5) and y == (8192, 22, 22) and left == right,
             code, 'Frozen arithmetic, coefficients, inputs and outputs must match across slot counts')
    _require(isinstance(approximations, dict), code, 'Expected the frozen approximation table')
    if calibration_inputs is not None:
        _require(bool(approximations) or not any(op.kind in ('softmax', 'layernorm', 'rmsnorm', 'act')
                 for op in repacked.ops), code, 'The approximation coefficients must be supplied')
    checked = check(repacked, {name: value.shape for name, value in weights.items()})
    _require(checked.ok, code, [d.msg for d in checked.diags if d.severity == 'error'])
    widths = {}
    for width, count in ((128, 1), (4864, 2), (151936, 38)):
        blocks = layout_blocks(multi_flat_layout(8192, width))
        widths[width] = [block.size for _, _, block in blocks]
        _require(len(blocks) == count, code, f'Unexpected physical blocks for width {width}')
    _require(widths[151936] == [4096]*37+[384], code, 'Unexpected vocabulary block tail')
    actual_blocks = []
    for name in repacked.outputs:
        shape = checked.shapes[name]
        if len(shape) == 3:
            blocks = layout_blocks(TokenLayout(8192, *shape[1:]))
        else:
            blocks = layout_blocks(multi_flat_layout(8192, shape[-1]))
        actual_blocks.extend(block.size for _, _, block in blocks)
    if expected_output_blocks is not None:
        expected = expected_output_blocks
        _require(len(actual_blocks) == expected if isinstance(expected, int) else actual_blocks == list(expected),
                 code, 'The output block count or active widths differ')
    result = dict(passed=True, output_active_widths=actual_blocks, layout_widths=widths,
                  vocab_padding=[384, 8192], samples=0)
    if calibration_inputs is not None:
        try:
            old, _, old_padding = frozen_plain_forward(original, weights, approximations, calibration_inputs)
            new, _, new_padding = frozen_plain_forward(repacked, weights, approximations, calibration_inputs)
        except (ValueError, FloatingPointError, RuntimeError, BackendError) as exc:
            raise GpuPreflightError(code, str(exc)) from exc
        maximum = 0.0
        for ref, val in zip(old, new, strict=True):
            _require(ref.shape == val.shape and np.isfinite(ref).all() and np.isfinite(val).all(),
                     code, 'Repacked reference shape or finite-domain check failed')
            difference = np.abs(ref-val)
            maximum = max(maximum, float(np.max(difference, initial=0.0)))
            _require(np.all(difference <= 1e-12+1e-12*np.abs(ref)), code, {'max_abs_diff': maximum})
        padding = max((*old_padding, *new_padding), default=0.0)
        _require(padding == 0.0, code, {'padding_max_abs': padding})
        result.update(samples=len(next(iter(calibration_inputs.values()))),
                      max_abs_diff=maximum, padding_max_abs=padding)
    return result


def check_mask_encode_rounding(mask_vectors, spec, levels):
    from .poseidon_gpu_boot import _mask_encoding_error

    code = 'S0-ENCODE-ROUNDING'
    q = spec['context']['rns_moduli']
    slots = spec['context']['poly_degree']//2
    vectors, levels = tuple(mask_vectors), tuple(levels)
    _require(len(vectors) == len(levels), code, 'Every mask needs its actual physical encoding level')
    maximum = 0.0
    for vector, level in zip(vectors, levels, strict=True):
        array = np.asarray(vector, dtype=np.float64)
        _require(type(level) is int and 4 <= level < len(q) and array.shape == (slots,)
                 and np.isin(array, (-1, 1)).all() and array.sum() == 0,
                 code, 'Expected a balanced ±1 slot vector and a permitted physical Q level')
        maximum = max(maximum, _mask_encoding_error(array, float(q[level])))
    _require(maximum <= 5e-7, code, {'max_encode_error': maximum})
    return dict(passed=True, checks=len(vectors), max_encode_error=maximum)


def _instructions(plan):
    return (step for phase in ('initialization', 'execution', 'finalization')
            for step in plan.get(phase, ()))


def check_boot_level_contract(plan_or_audit, spec):
    code = 'S0-BOOT-LEVEL-CONTRACT'
    profiles = spec.get('boot_profiles', ())
    expected = dict(input_level_min=4, input_level_max=49, output_level=22,
                    output_scale_log2=45, implementation='native')
    _require(len(profiles) == 1 and all(profiles[0].get(k) == v for k, v in expected.items()),
             code, 'Native Boot must implement L4–L49 to L22/S45')
    data = plan_or_audit
    if 'execution' in data:
        values = {str(row['id']): row for row in data['values']}
        rows = []
        for step in _instructions(data):
            if step.get('op') == 'boot':
                inputs, output = step['inputs'], values[str(step['output'])]
                _require(len(inputs) == 1, code, 'Native Boot requires a single input')
                rows.append(dict(input_level=values[str(inputs[0])]['level'], output_level=output['level'],
                                 output_scale_log2=output['scale_log2'],
                                 implementation=step['attrs']['implementation']))
    elif isinstance(data.get('boots'), list):
        rows = data['boots']
    else:
        levels = data.get('levels', {})
        plain_mul = levels.get('mul_cp_levels', 3)
        align_drop = levels.get('boot_align_drop', 0)
        _require(all(levels.get(key) == value for key, value in
                     dict(input_level=22, boot_in_level=4, boot_out_level=22, mul_levels=3).items())
                 and type(plain_mul) is int and plain_mul in (1, 3)
                 and type(align_drop) is int and align_drop in (0, 1),
                 code, 'The frozen symbolic plan must use the GPU physical level model')
        mode = levels.get('scale_mode', 'waterline')
        _require(mode in ('waterline', 'native'), code, 'Invalid symbolic GPU scale mode')
        if mode == 'native':
            context = spec['context']
            attenuation = data.get('boot_atten_k', {})
            _require(levels.get('rns_moduli') == context['rns_moduli']
                     and levels.get('default_scale_log2') == context['default_scale_log2']
                     and levels.get('boot_scale_log2') == profiles[0]['output_scale_log2']
                     and isinstance(attenuation, dict)
                     and all(type(k) is int and 1 <= k <= 16 for k in attenuation.values()),
                     code, 'Invalid native GPU scale profile or Boot attenuation')
        return dict(passed=True, boots=data['boots'], evidence='symbolic_plan', mul_levels=3,
                    mul_cp_levels=plain_mul, boot_align_drop=align_drop)
    _require(data.get('mul_levels', 3) == 3 and all(
        4 <= row['input_level'] <= 49 and row.get('output_level') == 22
        and row.get('output_scale_log2') == 45 and row.get('implementation') == 'native'
        for row in rows), code, 'A compiled Boot violates the physical level or native implementation contract')
    return dict(passed=True, boots=len(rows), mul_levels=3, evidence='physical')


def check_vram_and_storage_budget(*, runtime_plan=None, bundle_dir=None, op_counts=None,
                                  free_vram_bytes=None, free_disk_bytes=None):
    code = 'S0-VRAM-EXCEEDED'
    if runtime_plan is None:
        counts = op_counts or {}
        payload = counts.get('const_bytes', counts.get('distinct_consts', 0)*8192*8)
        # Charge the GPU's four-byte words at the full Q50 chain and include
        # the configured 6 GiB reserve and 1 GiB per-operation workspace.
        live = counts.get('max_live_ciphertexts', counts.get('ops_total', 0))
        peak = 7*GIB + live*2*50*16384*4
        bundle = payload
        if op_counts is None:
            _require(bundle_dir is None, code, 'Bundle verification requires its compiled memory report')
    else:
        report = runtime_plan.get('memory_report') or runtime_plan.get('memory')
        places = report.get('places', ()) if isinstance(report, dict) else ()
        device_peaks = [row['peak_bytes'] for row in places
                        if row.get('place') == dict(kind='device', rank=0, index=0)]
        peak = device_peaks[0] if len(device_peaks) == 1 else None
        _require(isinstance(peak, int) and peak > 0, code, 'Compiled RuntimePlan needs a peak-device memory report')
        _require(bundle_dir is not None and Path(bundle_dir).is_dir(), code, 'Compiled bundle is missing')
        bundle = sum(path.stat().st_size for path in Path(bundle_dir).rglob('*') if path.is_file())
    passed = (0 <= peak <= 31*GIB and 0 <= bundle <= 8*GIB
              and (free_vram_bytes is None or free_vram_bytes >= 40*GIB)
              and (free_disk_bytes is None or free_disk_bytes >= 10*GIB))
    result = dict(passed=passed, estimated=runtime_plan is None, peak_vram_bytes=peak, bundle_bytes=bundle,
                  free_vram_bytes=free_vram_bytes, free_disk_bytes=free_disk_bytes)
    _require(passed, code, result)
    return result


def check_rescale_coalesce_compat(compile_argv, *, base_plan=None, cand_plan=None, masked_sites=0):
    code = 'S0-RESCALE-COALESCE'
    disabled = ('--runtime-plan-coalesce-rescales=0', '--runtime-plan-coalesce-rescales=false')
    _require('--ckks-to-runtime-plan' in compile_argv
             and not any(arg.lower() in disabled for arg in compile_argv),
             code, 'Native CKKS-to-RuntimePlan reduction coalescing must be enabled')
    _require((base_plan is None) == (cand_plan is None), code, 'Need both compiled plans for comparison')
    result = dict(passed=True, compiler_coalesces=True)
    if cand_plan is not None:
        def counts(plan):
            return Counter(step['op'] for step in _instructions(plan) if step.get('kind') == 'compute')

        old, new = counts(base_plan), counts(cand_plan)
        delta = {op: new[op]-old[op] for op in ('boot', 'mul_cc', 'rotate', 'rescale')}
        _require(delta['boot'] == delta['mul_cc'] == delta['rotate'] == 0
                 and delta['rescale'] <= 2*masked_sites, code, delta)
        result['delta'] = delta
    return result


def run_gpu_preflight(program_16k, program_8k, weights, approximations, spec, plan, compile_argv, *,
                      calibration_inputs=None, expected_output_blocks=None, mask_vectors=(),
                      mask_levels=(), op_counts=None, bundle_dir=None, runtime_plan=None,
                      free_vram_bytes=None, free_disk_bytes=None):
    return dict(profile=check_profile_wordlen(spec),
                repack=check_repack_semantics(program_16k, program_8k, weights, approximations,
                                              calibration_inputs=calibration_inputs,
                                              expected_output_blocks=expected_output_blocks),
                encoding=check_mask_encode_rounding(mask_vectors, spec, mask_levels),
                boot=check_boot_level_contract(runtime_plan or plan, spec),
                resources=check_vram_and_storage_budget(runtime_plan=runtime_plan, bundle_dir=bundle_dir,
                                                        op_counts=op_counts, free_vram_bytes=free_vram_bytes,
                                                        free_disk_bytes=free_disk_bytes),
                coalesce=check_rescale_coalesce_compat(compile_argv))

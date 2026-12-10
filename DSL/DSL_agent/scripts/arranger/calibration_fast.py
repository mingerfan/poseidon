"""Fit transformer approximations from a canonical shared calibration pass."""

from collections import defaultdict
from dataclasses import replace
import math
from time import perf_counter
from typing import Callable

import numpy as np

from . import transformer_tensor
from .export.transformer_package import entry, points


class _Collector:
    def __init__(self, outputs, limit):
        self.outputs = outputs
        self.limit = limit
        self.nonlinear = {}
        self.scores = {}
        self.sums = {}
        self.saved = defaultdict(list)
        self.cache_bytes = 0
        self.fallback = False
        self.settings = None

    def __call__(self, name, values, config):
        pass

    @staticmethod
    def _extend(rows, key, values):
        if not values.size:
            raise ValueError(f'Empty observation at {key}')
        lo, hi = float(values.min()), float(values.max())
        if not math.isfinite(lo) or not math.isfinite(hi):
            raise ValueError(f'Nonfinite observation at {key}')
        if key in rows:
            old_lo, old_hi = rows[key]
            lo, hi = min(old_lo, lo), max(old_hi, hi)
        rows[key] = lo, hi

    def sample_event(self, op_id, role, values, mask):
        if self.settings is None and role in ('rsqrt', 'act'):
            self._extend(self.nonlinear, f'{self.outputs[op_id]}::{role}', values)

    def row_sums(self, op_id, x, keep):
        shift, steps = self.settings[op_id]
        scaled = (x - shift) * (2.0 ** (-steps))
        sums = (np.exp(np.where(keep, scaled, 0.0)) * keep).sum(axis=-1, keepdims=True)
        self._extend(self.sums, op_id, sums)

    def raw_softmax_event(self, op_id, x, keep):
        if self.settings is not None:
            self.row_sums(op_id, x, keep)
            return
        self._extend(self.scores, op_id, x[keep])
        if self.fallback:
            return
        compact = keep[:, :1, :1, :] if keep.ndim == 4 else keep
        cached_keep = compact if compact is keep or (keep == compact).all() else keep
        size = x.size * 8 + cached_keep.nbytes
        if self.cache_bytes + size > self.limit:
            self.saved.clear()
            self.fallback = True
        else:
            self.saved[op_id].append((np.array(x, dtype=np.float64, copy=True), cached_keep.copy()))
            self.cache_bytes += size


def collect_transformer_calibration_single_pass(
    program, weights, calibration_inputs: dict[str, np.ndarray], *, chunk_size: int = 100,
    softmax_steps: int | Callable[[object, float, float], int] = 2,
    max_cached_score_bytes: int = 256 * 2**20,
) -> dict:
    started = perf_counter()
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('Calibration chunk size must be positive')
    if type(max_cached_score_bytes) is not int or max_cached_score_bytes < 0:
        raise ValueError('Invalid score cache size')
    if not isinstance(calibration_inputs, dict) or not calibration_inputs or (
        calibration_inputs.keys() != {param.name for param in program.params}
    ):
        raise ValueError('Expected one calibration array per program parameter')
    arrays = {name: np.asarray(value) for name, value in calibration_inputs.items()}
    if (any(not value.ndim or value.dtype.kind not in 'biuf' or not np.isfinite(value).all()
            for value in arrays.values()) or len({len(value) for value in arrays.values()}) != 1
            or not len(next(iter(arrays.values())))):
        raise ValueError('Calibration arrays must be finite, nonempty, and aligned')

    softmax = tuple(op for op in program.ops if op.kind == 'softmax')
    canonical = replace(program, ops=tuple(
        replace(op, attrs=dict(op.attrs, shift=0.0, steps=0, inv_scale=1.0))
        if op.kind == 'softmax' else op for op in program.ops
    ))
    collector = _Collector({op.id: op.outputs[0] for op in program.ops}, max_cached_score_bytes)
    sample_count = len(next(iter(arrays.values())))

    def forward():
        for start in range(0, sample_count, chunk_size):
            batch = {name: value[start:start+chunk_size] for name, value in arrays.items()}
            transformer_tensor.run(canonical, weights, batch, act_mode='exact', observer=collector)

    forward()
    collector.settings = {}
    for op in softmax:
        lo, hi = collector.scores[op.id]
        steps = softmax_steps(op, lo, hi) if callable(softmax_steps) else softmax_steps
        if hi <= lo or type(steps) is not int or not 0 <= steps:
            raise ValueError(f'Invalid Softmax score range or step count at {op.outputs[0]}')
        collector.settings[op.id] = hi, steps

    if collector.fallback:
        forward()
    else:
        for op_id, chunks in collector.saved.items():
            for scores, keep in chunks:
                collector.row_sums(op_id, scores, keep)
    softmax_rows = {}
    for op in softmax:
        lo, hi = collector.sums[op.id]
        if not 0 < lo <= hi:
            raise ValueError(f'Invalid Softmax row sums at {op.outputs[0]}')
        shift, steps = collector.settings[op.id]
        softmax_rows[op.outputs[0]] = dict(scores=collector.scores[op.id], row_sums=(lo, hi),
                                           shift=shift, steps=steps)
    passes = 2 if collector.fallback else 1
    return dict(
        nonlinear={name: dict(minimum=lo, maximum=hi)
                   for name, (lo, hi) in collector.nonlinear.items()},
        softmax=softmax_rows,
        forward_passes=passes,
        chunks_run=passes*((sample_count + chunk_size - 1)//chunk_size),
        score_cache_bytes=collector.cache_bytes,
        fallback_second_pass=collector.fallback,
        collection_s=perf_counter()-started,
    )


def _dynamic_steps(_op, lo, hi):
    return max(2, math.ceil(math.log2(max(1.25*(hi-lo)/5.5, 1.0))))


def calibrate_transformer_fast(program, weights, calibration_inputs, *, policy='bert_compact',
                               chunk_size=100, **margins):
    if policy not in ('bert_compact', 'qwen_dynamic'):
        raise ValueError('Unknown calibration policy')
    return _calibrate(program, weights, calibration_inputs, chunk_size=chunk_size,
                      dynamic=policy == 'qwen_dynamic', **margins)


def _calibrate(program, weights, inputs, *, chunk_size, dynamic, rsqrt_margin=1.5,
               act_margin=.25, score_margin=.25, inv_scale_margin=1.5, step_domain=None,
               final_domain=None, max_cached_score_bytes=256 * 2**20):
    default_domain = (0.012, 1.5 if dynamic else 1.35)
    step_domain = default_domain if step_domain is None else step_domain
    final_domain = default_domain if final_domain is None else final_domain
    if (not all(type(value) in (int, float) and math.isfinite(value) and value > 0
                for value in (rsqrt_margin, act_margin, score_margin, inv_scale_margin))
            or min(rsqrt_margin, inv_scale_margin) < 1
            or any(not isinstance(domain, (tuple, list)) or len(domain) != 2
                   or not all(type(v) in (int, float) for v in domain)
                   or not 0 < domain[0] < domain[1] < math.inf
                   for domain in (step_domain, final_domain))):
        raise ValueError('Invalid calibration margins or bounds')
    collected = collect_transformer_calibration_single_pass(
        program, weights, inputs, chunk_size=chunk_size,
        softmax_steps=_dynamic_steps if dynamic else 2,
        max_cached_score_bytes=max_cached_score_bytes,
    )
    started_fit = perf_counter()
    diagnostics = {key: collected[key] for key in
                   ('forward_passes', 'chunks_run', 'score_cache_bytes', 'fallback_second_pass', 'collection_s')}
    updated = []
    for op in program.ops:
        name = op.outputs[0]
        attrs = op.attrs
        if op.kind in ('layernorm', 'rmsnorm', 'act'):
            role = 'act' if op.kind == 'act' else 'rsqrt'
            point = f'{name}::{role}'
            observed = collected['nonlinear'][point]
            lo, hi = observed['minimum'], observed['maximum']
            if role == 'act':
                if lo >= hi:
                    raise ValueError(f'Degenerate activation range at {name}')
                span = hi-lo
                domain = lo-act_margin*span, hi+act_margin*span
                attrs = dict(attrs, domain=domain)
                if dynamic:
                    attrs.update(method='cheb', deg=63, degrees=None, eps=None,
                                 deg0=None, iters=None, fit=None)
            else:
                if not 0 < lo <= hi:
                    raise ValueError(f'Invalid variance at {name}')
                domain = lo/rsqrt_margin, hi*rsqrt_margin
                attrs = dict(attrs, rsqrt_domain=domain)
            diagnostics[point] = dict(observed=(lo, hi), domain=domain)
            if dynamic and role == 'rsqrt':
                ratio = domain[1]/domain[0]
                small = ratio <= 50
                attrs.update(rsqrt_method='remez' if small else 'newton', rsqrt_fit='relative',
                             rsqrt_deg=15 if small else None, rsqrt_deg0=None if small else 31,
                             rsqrt_iters=None if small else (1 if ratio <= 600 else 2),
                             rsqrt_degrees=None, rsqrt_eps=None)
                diagnostics[point].update(ratio=ratio, method=attrs['rsqrt_method'],
                                          iterations=attrs['rsqrt_iters'])
        elif op.kind == 'softmax':
            row = collected['softmax'][name]
            lo, hi = row['scores']
            row_min, row_max = row['row_sums']
            steps = row['steps']
            scale, span = 2.0**-steps, hi-lo
            exp_domain = (lo-score_margin*span-hi)*scale, (hi+score_margin*span-hi)*scale
            inv_scale = row_max*inv_scale_margin
            inv_domain = row_min/inv_scale_margin/inv_scale, 1.0
            attrs = dict(attrs, shift=hi, steps=steps, inv_scale=inv_scale,
                         exp_method='cheb', exp_domain=exp_domain, exp_deg=11, exp_degrees=None,
                         exp_eps=None, exp_deg0=None, exp_iters=None, exp_fit=None,
                         inv_method='remez', inv_domain=inv_domain, inv_deg=31, inv_fit='relative',
                         inv_degrees=None, inv_eps=None, inv_deg0=None, inv_iters=None,
                         step_inv_method='remez', step_inv_domain=tuple(step_domain), step_inv_deg=15,
                         step_inv_fit='relative', step_inv_degrees=None, step_inv_eps=None,
                         step_inv_deg0=None, step_inv_iters=None,
                         final_inv_method='newton', final_inv_domain=tuple(final_domain), final_inv_deg0=31,
                         final_inv_iters=1, final_inv_fit='relative', final_inv_deg=None,
                         final_inv_degrees=None, final_inv_eps=None)
            if dynamic:
                attrs['inv_budget'] = None
            diagnostics[name] = dict(row, inv_scale=inv_scale, exp_domain=exp_domain,
                                     inv_domain=inv_domain, step_domain=step_domain, final_domain=final_domain)
            if not dynamic:
                del diagnostics[name]['steps']
        updated.append(op if attrs is op.attrs else replace(op, attrs=attrs))
    calibrated = replace(program, ops=tuple(updated))
    if dynamic:
        from .dsl.typecheck import check

        checked = check(calibrated, {name: value.shape for name, value in weights.items()})
        if not checked.ok:
            raise ValueError(f'Ill-typed calibration result: {checked.diags}')
    frozen = points(calibrated)
    frozen.update({op.outputs[0]: entry(op.attrs, op) for op in updated if op.kind == 'act'})
    diagnostics['fit_s'] = perf_counter()-started_fit
    return calibrated, frozen, diagnostics

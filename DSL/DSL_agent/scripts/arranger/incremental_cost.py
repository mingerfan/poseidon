"""Task-local compact statement replay for the shared placement planner."""

from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
from hashlib import blake2b
from struct import pack
from time import monotonic
from weakref import ref

import numpy as np

from . import lower as lowering
from .backends.base import _vector
from .backends.packed_mock import MockSharedState, _nested_arrays
from .backends.refresh import RValue
from .config import LINEAR_TALL_MIN_RATIO
from .dsl.ir import ValueRef, WeightRef
from .kernels import FlatLayout, KernelError, MuxLayout, add_mux, linear_flat, mean_mux
from .kernels import cnn, multi
from .kernels.conv import fold_bn
from .kernels.layout import MultiFlatLayout, MultiMuxLayout, SEQUENCE_LAYOUTS, layout_blocks
from .plan import immutable_weight_key, plan_program, record_dag
from .regional_lowering import (
    ADD, CONST, MUL, NEG, ROT, SIMPLE, STAGE, SUB, _Capture, _interface, _key,
)
from .search_budget import check_deadline
from .transformer_lower import dispatch, uses_transformer


@dataclass(slots=True)
class _DagConstant:
    const_id: int
    plain_key: bytes
    neg_key: bytes | None
    vector: None = None


class _DagConstantPool:
    def __init__(self, slots: int, weight_key, *, max_kernel_bytes: int = 64 * 2**20,
                 need_neg_key: bool = True):
        self.slots, self.weight_key = slots, weight_key
        self.token = object()
        self.by_id, self.by_content, self.by_scalar, self.by_object = {}, {}, {}, {}
        self.metadata_bytes = 0
        self.max_kernel_bytes = max_kernel_bytes
        self.need_neg_key = need_neg_key
        self._kernels = OrderedDict()
        self._kernel_bytes = 0

    def _insert(self, key, neg_key):
        item = _DagConstant(len(self.by_id), key, neg_key)
        self.by_id[item.const_id] = self.by_content[key] = item
        self.metadata_bytes += 192
        return item

    def _intern_validated(self, data):
        key = blake2b(data, digest_size=16).digest()
        item = self.by_content.get(key)
        if item is None:
            neg_key = blake2b(np.negative(data), digest_size=16).digest() if self.need_neg_key else None
            item = self._insert(key, neg_key)
        return item

    def intern(self, vec):
        scalar = None
        if isinstance(vec, (list, tuple)) and len(vec) == 1 and type(vec[0]) in (int, float):
            try:
                scalar = pack('d', vec[0])
            except OverflowError:
                pass
            found = self.by_scalar.get(scalar)
            if found is not None:
                return found
        readonly = type(vec) is np.ndarray and not vec.flags.writeable
        if readonly:
            found = self.by_object.get(id(vec))
            if found is not None and found[0]() is vec:
                return found[1]
        data = _vector(vec, self.slots, broadcast=True)
        item = self._intern_validated(data)
        if scalar is not None:
            self.by_scalar[scalar] = item
        if readonly:
            identity = id(vec)

            def forget(owner):
                found = self.by_object.get(identity)
                if found is not None and found[0] is owner:
                    self.by_object.pop(identity)

            self.by_object[identity] = ref(vec, forget), item
        return item

    def negated(self, item: _DagConstant) -> _DagConstant:
        if item.neg_key is None:
            raise ValueError('Constant pool entry has no negation key')
        negative = self.by_content.get(item.neg_key)
        return self._insert(item.neg_key, item.plain_key) if negative is None else negative

    def kernel(self, key, factory, owners):
        if key[0] not in MockSharedState.KEYS or any(
                isinstance(owner, np.ndarray) and owner.flags.writeable for owner in owners):
            return factory()
        if key in self._kernels:
            self._kernels.move_to_end(key)
            return self._kernels[key][1]
        result = factory()
        arrays = {id(array): array for array in _nested_arrays(result)}
        size = sum(array.nbytes for array in arrays.values()) + 256
        if size <= self.max_kernel_bytes and all(not array.flags.writeable for array in arrays.values()):
            self._kernels[key] = size, result, owners
            self._kernel_bytes += size
            while self._kernel_bytes > self.max_kernel_bytes:
                _, (released, _, _) = self._kernels.popitem(last=False)
                self._kernel_bytes -= released
        return result


@dataclass(frozen=True)
class StatementSummary:
    op_kind: str
    op_counts: tuple[tuple[str, int], ...]
    rot_steps: tuple[int, ...]
    mul_depth: int
    const_count: int
    event_count: int
    trace_bytes: int


@dataclass(frozen=True)
class IncrementalStats:
    statement_hits: int
    statement_misses: int
    bypassed_statements: int
    reused_events: int
    total_events: int
    lower_s: float
    dp_s: float
    candidates_s: float
    total_s: float
    cache_entries: int
    cache_bytes: int


_CODES = {ADD: 'add', SUB: 'sub', ROT: 'rot', NEG: 'neg'}


def _summarize(kind, trace, num_inputs):
    counts, rotations = Counter(), set()
    depth, plains = [0]*num_inputs, [False]*num_inputs
    for i, code in enumerate(trace.op_codes):
        d = 0
        if code == MUL:
            left, right = trace.left_val[i], trace.right_val[i]
            left_cipher = trace.left_kind[i] and not plains[left]
            right_cipher = trace.right_kind[i] and not plains[right]
            counts['mul_cc' if left_cipher and right_cipher else 'mul_cp'] += 1
            d = 1 + max(depth[left] if left_cipher else 0, depth[right] if right_cipher else 0)
        elif code in _CODES:
            counts[_CODES[code]] += 1
            d = depth[trace.left_val[i]] if trace.left_kind[i] else 0
            if code in (ADD, SUB) and trace.right_kind[i]:
                d = max(d, depth[trace.right_val[i]])
            if code == ROT:
                rotations.add(trace.right_val[i])
        depth.append(d)
        plains.append(code == CONST)
    return StatementSummary(kind, tuple(sorted(counts.items())), tuple(sorted(rotations)),
                            max(depth, default=0), len(trace.constant_ids), len(trace.op_codes), trace.size)


class _Bypass(Exception):
    pass


def _lower_statement(program, op, env, weights, backend, consumers, input_bn, conv_schedule, frozen):
    kind, attrs = op.kind, op.attrs
    value, layout = env[op.inputs[0]]
    folded = []
    factorized = conv_schedule != 'standard'

    def ref(name):
        return None if attrs.get(name) is None else weights[attrs[name].name]

    def bn(prefix, eps, bias=None):
        return fold_bn(weights[prefix+'.weight'], weights[prefix+'.bias'],
                       weights[prefix+'.running_mean'], weights[prefix+'.running_var'], eps, bias)

    if kind == 'pack':
        layout = lowering._pack_layout(op, layout.shape, program.header.slots)
        if isinstance(layout, SEQUENCE_LAYOUTS) and not isinstance(value, list):
            value = [value]
    elif (isinstance(layout, SEQUENCE_LAYOUTS)
          or kind in ('layernorm', 'rmsnorm', 'softmax', 'matmul', 'shuffle', 'select', 'sub', 'mul', 'scale', 'bias')
          or 'constant' in attrs
          or kind == 'linear' and isinstance(layout, FlatLayout)
          and 2*(1 << (layout.size-1).bit_length()) <= layout.n
          and ref('w').shape[0]/(1 << (layout.size-1).bit_length()) >= LINEAR_TALL_MIN_RATIO):
        value, layout = dispatch(op, env, weights, backend, consumers=consumers)
    elif kind in ('conv2d', 'linear'):
        w, bias = ref('w'), ref('b')
        if op.id in input_bn:
            options = {'groups': attrs['groups']} if kind == 'conv2d' else {}
            w, bias = cnn.fold_input_bn(w, bias, *input_bn[op.id], **options)
        uses = consumers[op.outputs[0]]
        follows = len(uses) == 1 and uses[0].kind == 'batchnorm' and op.outputs[0] not in program.outputs
        if kind == 'conv2d':
            if (not isinstance(layout, (MuxLayout, MultiMuxLayout))
                    or attrs['algo'] != 'mpcb' or attrs['dilation'] != (1, 1)
                    or attrs['groups'] not in (1, layout.C)
                    or attrs['stride'][0] != attrs['stride'][1] or attrs['pad'] != ((w.shape[2]-1)//2,)*2):
                raise _Bypass
            scale, shift = bn(attrs['bn'], attrs['bn_eps'], bias) if attrs['bn'] is not None else (None, bias)
            if follows:
                next_op = uses[0]
                extra_scale, extra_shift = bn(next_op.attrs['bn'], next_op.attrs['eps'])
                shift = extra_shift if shift is None else extra_scale*shift+extra_shift
                scale = extra_scale if scale is None else extra_scale*scale
                folded.append(next_op)
            depthwise = attrs['groups'] > 1 and attrs['groups'] == layout.C and w.shape[:2] == (layout.C, 1)
            kernel = cnn.depthwise_blocks if depthwise else multi.conv2d_blocks
            options = {} if depthwise else dict(factorized=factorized, cyclic=conv_schedule == 'factorized_cyclic')
            value, layout = kernel(backend, value, layout, w, stride=attrs['stride'][0],
                                   scale=scale, shift=shift, **options)
        else:
            if follows:
                next_op = uses[0]
                scale, bias = bn(next_op.attrs['bn'], next_op.attrs['eps'], bias)
                w = w*scale[:, None]
                folded.append(next_op)
            if isinstance(layout, (MuxLayout, MultiMuxLayout)):
                kernel = cnn.flatten_linear
            elif isinstance(layout, (FlatLayout, MultiFlatLayout)):
                kernel = multi.linear_blocks if isinstance(layout, multi.MULTI) or w.shape[0] > layout.n//2 else linear_flat
            else:
                raise _Bypass
            value, layout = kernel(backend, value, layout, w, bias, algo=attrs['algo'], n1=attrs['n1'])
    elif kind == 'batchnorm':
        scale, shift = bn(attrs['bn'], attrs['eps'])
        target = lowering._forward_bn_target(op, consumers, program.outputs)
        if target is not None:
            input_bn[target.id] = scale, shift
        else:
            value, layout = cnn.batchnorm_blocks(backend, value, layout, scale, shift)
    elif kind == 'act':
        coefficients = None
        if frozen is not None and attrs['method'] != 'exact':
            row = frozen.get(op.outputs[0], {})
            if row.get('method') != attrs['method'] or 'coefficients' not in row:
                raise _Bypass
            coefficients = row['coefficients']
        if isinstance(layout, multi.MULTI):
            value, layout = multi.act_blocks(backend, value, layout,
                lambda item, block: lowering._act_block(backend, item, block, attrs, 'program', coefficients=coefficients))
        else:
            value = lowering._act_block(backend, value, layout, attrs, 'program', coefficients=coefficients)
    elif kind == 'add':
        other, other_layout = env[op.inputs[1]]
        if isinstance(layout, multi.MULTI) or isinstance(other_layout, multi.MULTI):
            value, layout = multi.add_blocks(backend, value, layout, other, other_layout)
        elif isinstance(layout, MuxLayout) and isinstance(other_layout, MuxLayout):
            value, layout = add_mux(backend, value, layout, other, other_layout)
        elif isinstance(layout, FlatLayout) and layout == other_layout:
            value = value+other
        else:
            raise _Bypass
    elif kind in ('avgpool', 'maxpool'):
        if not isinstance(layout, (MuxLayout, MultiMuxLayout)):
            raise _Bypass
        if kind == 'avgpool':
            value, layout = cnn.avgpool_blocks(backend, value, layout, kernel=attrs['k'],
                                              stride=attrs['stride'], pad=attrs['pad'])
        else:
            activation = dict(attrs, fn='relu')
            value, layout = cnn.maxpool_blocks(backend, value, layout, kernel=attrs['k'],
                stride=attrs['stride'], pad=attrs['pad'],
                apply=lambda item: lowering._act_block(backend, item, None, activation, 'program'))
    elif kind == 'concat' and attrs['axis'] == 1:
        pairs = [env[name] for name in op.inputs]
        value, layout = cnn.concat_blocks([item[0] for item in pairs], [item[1] for item in pairs])
    elif kind == 'flatten' and attrs['start_dim'] == 1:
        if isinstance(layout, (MuxLayout, MultiMuxLayout)) and layout.H == layout.W == 1:
            value, layout = multi.mean_blocks(backend, value, layout)
        elif not isinstance(layout, (MuxLayout, MultiMuxLayout, FlatLayout, MultiFlatLayout)):
            raise _Bypass
    elif kind == 'mean' and isinstance(layout, (MuxLayout, MultiMuxLayout)) and (
            attrs['axis'] == (2, 3) and not attrs['keepdim']):
        kernel = multi.mean_blocks if isinstance(layout, multi.MULTI) or layout.C > layout.n//2 else mean_mux
        value, layout = kernel(backend, value, layout, factorized=factorized)
    elif kind == 'relayout' and attrs['layout'] == 'flat' and isinstance(layout, MultiMuxLayout):
        value, layout = multi.relayout_blocks(backend, value, layout)
    elif kind == 'relayout' and attrs['layout'] == 'flat' and isinstance(layout, (FlatLayout, MultiFlatLayout)):
        pass
    elif kind == 'slice':
        from .kernels import downsample_pad_mux
        from .kernels.layout import multi_mux_layout

        uses = consumers[op.outputs[0]]
        if (not isinstance(layout, (MuxLayout, MultiMuxLayout)) or attrs['axis'] != 2
                or attrs['start'] != 0 or attrs['end'] not in (None, layout.H)
                or attrs['step'] != 2 or len(uses) != 1):
            raise _Bypass
        second = uses[0]
        following = consumers[second.outputs[0]]
        if (second.kind != 'slice' or second.attrs not in (
                dict(axis=3, start=0, end=layout.W, step=2), dict(axis=3, start=0, end=None, step=2))
                or len(following) != 1 or following[0].kind != 'pad'):
            raise _Bypass
        pad = following[0]
        pads = pad.attrs['pads']
        if len(pads) != 6 or pads[:4] != (0, 0, 0, 0):
            raise _Bypass
        out = multi_mux_layout(layout.n, layout.C+pads[4]+pads[5], layout.H//2, layout.W//2, layout.k*2)
        kernel = multi.downsample_blocks if isinstance(layout, multi.MULTI) or isinstance(out, multi.MULTI) else downsample_pad_mux
        value, layout = kernel(backend, value, layout, pads[4], pads[5], factorized=factorized)
        folded.extend((second, pad))
    else:
        raise _Bypass
    return value, layout, folded


_CACHEABLE = SIMPLE | {'matmul', 'gelu', 'pack', 'slice', 'pad', 'batchnorm'}


def _lower_with_statement_cache(program, weights, recorder, engine, pool, weight_key, frontend_normalize,
                                frozen, conv_schedule, metrics, summaries):
    env, index = {}, 0
    consumers = defaultdict(list)
    producers = {}
    for op in program.ops:
        producers[op.outputs[0]] = op
        for name in op.inputs:
            consumers[name].append(op)
    consumers['__ops__'] = program.ops
    for param in program.params:
        packs = [op for op in consumers[param.name] if op.kind == 'pack' and op.inputs == (param.name,)]
        layout = lowering._pack_layout(packs[0], param.shape, recorder.slots) if len(packs) == 1 else None
        count = len(layout_blocks(layout)) if layout is not None else 1
        inputs = [recorder.input(index+i) for i in range(count)]
        env[param.name] = (inputs if count > 1 else inputs[0], lowering.RawLayout(param.shape))
        index += count
    remaining = Counter(name for op in program.ops for name in op.inputs)
    remaining.update(program.outputs)
    for op in program.ops:
        remaining.update(a.name for a in op.attrs.values() if isinstance(a, ValueRef) and a.name not in op.inputs)

    ignored, input_bn = set(), {}
    for op in program.ops:
        check_deadline()
        if op.id in ignored:
            continue
        recorder.op_context = op.id
        output = op.outputs[0]
        attrs = op.attrs
        uses = consumers[output]
        folds = len(uses) == 1 and uses[0].kind == 'batchnorm' and output not in program.outputs
        cross_statement = (op.kind in ('conv2d', 'linear') and (op.id in input_bn or folds)
                           or op.kind == 'batchnorm' and lowering._forward_bn_target(op, consumers, program.outputs)
                           or op.kind == 'slice' and not isinstance(env[op.inputs[0]][1], SEQUENCE_LAYOUTS))
        weight_dependent = (any(isinstance(value, WeightRef) for value in attrs.values())
                            or op.kind == 'batchnorm' or op.kind == 'conv2d' and attrs.get('bn') is not None)
        names = list(op.inputs)
        names.extend(value.name for value in attrs.values() if isinstance(value, ValueRef) and value.name not in names)
        arguments, interface = _interface(names, env)
        cacheable = op.kind in _CACHEABLE and not cross_statement and (
            not weight_dependent or weight_key is not None) and all(isinstance(a, RValue) for a in arguments)
        folded = []
        if cacheable:
            if op.kind == 'matmul':
                first = producers.get(op.inputs[0])
                keep = attrs.get('__keep__', 'all')
                if len(uses) == 1 and uses[0].kind == 'softmax':
                    keep = uses[0].attrs['keep']
                if first is not None and first.kind == 'softmax':
                    keep = first.attrs['keep']
                attrs = dict(attrs, __keep__=keep)
            subset = {name[len(output):]: value for name, value in (frozen or {}).items()
                      if name == output or name.startswith(f'{output}::')}
            key = (recorder.slots, frontend_normalize, conv_schedule, weight_key if weight_dependent else None,
                   op.kind, _key(attrs), _key(subset), interface)
            found = engine._traces.get(key)
            constants = None if found is None else found[0].bind(pool)
            if constants is not None:
                trace, summary = found
                engine._traces.move_to_end(key)
                value, layout = recorder.inner.replay_compact_trace(recorder, trace, arguments, constants)
                metrics['hits'] += 1
                metrics['reused'] += summary.event_count
            else:
                metrics['misses'] += 1
                capture = _Capture(arguments, pool)
                recorder._region_capture = capture
                try:
                    value, layout, folded = _lower_statement(
                        program, op, env, weights, recorder, consumers, input_bn, conv_schedule, frozen)
                finally:
                    recorder._region_capture = None
                trace = capture.complete(value, layout)
                summary = None if trace is None else _summarize(op.kind, trace, len(arguments))
                if trace is not None:
                    engine._store_trace(key, trace, summary)
                else:
                    metrics['bypassed'] += 1
            if summary is not None:
                summaries.append(summary)
                metrics['events'] += summary.event_count
        else:
            metrics['bypassed'] += 1
            value, layout, folded = _lower_statement(
                program, op, env, weights, recorder, consumers, input_bn, conv_schedule, frozen)
        ignored.update(item.id for item in folded)
        metrics['bypassed'] += len(folded)
        env[(folded[-1] if folded else op).outputs[0]] = value, layout
        for done in (op, *folded):
            uses = list(done.inputs)
            uses.extend(a.name for a in done.attrs.values() if isinstance(a, ValueRef) and a.name not in done.inputs)
            for name in uses:
                remaining[name] -= 1
                if not remaining[name]:
                    env.pop(name, None)
    recorder.output([item for name in program.outputs for value, layout in (env[name],)
                     for item in (value if isinstance(layout, SEQUENCE_LAYOUTS) else multi.values_list(value, layout))])


class IncrementalCostEngine:
    def __init__(self, *, max_trace_bytes: int = 256 * 2**20, max_entries: int = 2048):
        if max_trace_bytes < 0 or max_entries < 0:
            raise ValueError('Invalid statement cache bounds')
        self.max_trace_bytes = max_trace_bytes
        self.max_entries = max_entries
        self.clear()

    def clear(self) -> None:
        self._traces = OrderedDict()
        self.region_cache = OrderedDict()
        self._pools = OrderedDict()
        self._trace_bytes = 0

    @property
    def _constant_bytes(self):
        return sum(pool.metadata_bytes for pool in self._pools.values())

    def _store_trace(self, key, trace, summary):
        previous = self._traces.pop(key, None)
        self._trace_bytes += trace.size - (previous[0].size if previous else 0)
        self._traces[key] = trace, summary
        self._trim()

    def _trim(self):
        while len(self._traces) > self.max_entries or self._trace_bytes > self.max_trace_bytes:
            _, (trace, _) = self._traces.popitem(last=False)
            self._trace_bytes -= trace.size

    def _record(self, program, weights, profile, frontend_normalize, frozen, conv_schedule, metrics, summaries,
                *, normalize_dag=None):
        if conv_schedule not in ('standard', 'factorized', 'factorized_cyclic'):
            raise ValueError('Unknown convolution schedule')
        weight_key = immutable_weight_key(weights)
        readonly = {}
        for name, value in weights.items():
            if isinstance(value, np.ndarray) and value.flags.writeable:
                value = value.view()
                value.flags.writeable = False
            readonly[name] = value
        slots = program.header.slots
        pool_key = (slots, weight_key, frontend_normalize)
        pool = self._pools.get(pool_key)
        if pool is None:
            pool = self._pools[pool_key] = _DagConstantPool(slots, weight_key, need_neg_key=frontend_normalize)
        self._pools.move_to_end(pool_key)
        while len(self._pools) > max(1, min(self.max_entries, 16)):
            _, retired = self._pools.popitem(last=False)
            for key, (trace, _) in tuple(self._traces.items()):
                if trace.pool_token is retired.token:
                    del self._traces[key]
                    self._trace_bytes -= trace.size
        if normalize_dag is None:
            normalize_dag = frontend_normalize
        try:
            return record_dag(
                lambda active: _lower_with_statement_cache(
                    program, readonly, active, self, pool, weight_key, frontend_normalize,
                    frozen, conv_schedule, metrics, summaries),
                program.header.slots, frontend_normalize=normalize_dag, profile=profile, const_pool=pool)
        except (_Bypass, KernelError, KeyError):
            metrics.clear()
            metrics['bypassed'] = len(program.ops)
            summaries.clear()
            return record_dag(
                lambda active: lowering.lower(program, readonly, active, frozen_approximations=frozen,
                                              conv_schedule=conv_schedule),
                program.header.slots, frontend_normalize=normalize_dag, profile=profile)

    def evaluate_program(
        self, program, weights, *, profile: str = 'qwen48', frontend_normalize: bool | None = None,
        frozen_approximations: dict | None = None, calibration_inputs=None, calibration_peaks=None,
        boot_range_cap: float | None = None, atten_noise_weight: float = 0.0,
        conv_schedule: str = 'standard', boot_atten_mode: str = 'pow2', latency_model: str = 'profile',
    ) -> tuple[dict, object, object, IncrementalStats]:
        started = monotonic()
        metrics, summaries = Counter(), []

        def record(profile, normalized):
            inner, recorder, seconds = self._record(program, weights, profile, normalized, frozen_approximations,
                                                    conv_schedule, metrics, summaries)
            return inner, recorder, seconds, 0.0

        plan, inner, placement = plan_program(
            program, weights, profile=profile, frontend_normalize=frontend_normalize,
            frozen_approximations=frozen_approximations, calibration_inputs=calibration_inputs,
            calibration_peaks=calibration_peaks, boot_range_cap=boot_range_cap,
            atten_noise_weight=atten_noise_weight, conv_schedule=conv_schedule, boot_atten_mode=boot_atten_mode,
            latency_model=latency_model, _record=record,
        )
        timing = plan['timing']
        stats = IncrementalStats(metrics['hits'], metrics['misses'], metrics['bypassed'], metrics['reused'],
                                 metrics['events'], timing['lower_s'], timing['dp_s'], timing['candidates_s'],
                                 monotonic()-started, len(self._traces), self._trace_bytes + self._constant_bytes)
        return plan, inner, placement, stats

    def summarize_program(self, program, weights, *, profile: str = 'qwen48', frontend_normalize: bool | None = None,
                          frozen_approximations: dict | None = None, conv_schedule: str = 'standard') -> dict:
        normalized = uses_transformer(program) if frontend_normalize is None else frontend_normalize
        metrics, summaries = Counter(), []
        inner, _, _ = self._record(program, weights, profile, normalized, frozen_approximations,
                                   conv_schedule, metrics, summaries, normalize_dag=False)
        stats = inner.stats()
        return dict(op_counts=stats['counts'], rot_keys=stats['rot_steps'],
                    max_mul_depth=stats['max_total_depth'], statement_count=len(program.ops),
                    statement_hits=metrics['hits'], statement_misses=metrics['misses'], summaries=summaries)

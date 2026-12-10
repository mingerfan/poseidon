"""E5a: agent-side bootstrap placement expressed by call number.

A refresh plan is computed on the same cost DAG the depth-dp estimate uses, while a ``record`` RefreshBackend
numbers every ciphertext-producing call of the lowering. The depth-dp simulation names, for each bootstrapped
node, the users that read its refreshed value; the plan translates those (user, node) pairs into
(call number, operand position) substitutions. The ``plan`` policy replays the same lowering and refreshes
exactly those operands, so the cost model and an exported package insert the same bootstraps.
"""

from copy import deepcopy
from dataclasses import dataclass, field, replace
import gc
import importlib
import json
import math
import operator
from pathlib import Path
import sys
import time
from types import MappingProxyType

import numpy as np

from .backends import CountBackend, DagBackend, RefreshBackend
from .backends.base import Backend, BackendError, _Cipher, _Plain, _Value, _vector
from .backends.cost_dag import CostDag
from .backends.refresh import RValue
from .manage.greedy import RecordingBackend
from .search_budget import check_deadline, current_search


PLAN_FORMAT = "pt-agent-refresh-plan-v1"


class PlanError(Exception):
    pass


def levels(profile="qwen48") -> dict:
    from .cost import PROFILES
    config = PROFILES[profile]
    return {key: config[key] for key in ("input_level", "boot_in_level", "boot_out_level", "mul_levels",
                                         "mul_cp_levels", "boot_align_drop", "scale_mode",
                                         "default_scale_log2", "boot_scale_log2", "rns_moduli")
            if key in config}


_BINARY = {'add': operator.add, 'sub': operator.sub, 'mul': operator.mul}


class _DepthRecorder(RefreshBackend):
    """Capture reusable statements without materializing a call tape or stages."""

    _depth_only = True

    def __init__(self, inner, profile):
        unrecorded = inner._apply
        super().__init__(inner, policy='record', **levels(profile))
        inner._apply = unrecorded

    def _binary(self, kind, left, right):
        x = left.value if isinstance(left, RValue) else left
        y = right.value if isinstance(right, RValue) else right
        value = RValue(self, _BINARY[kind](x, y), None)
        capture = self._region_capture
        if capture is not None and not capture.failed:
            capture.add(kind, (capture.operand(left), capture.operand(right)), value)
        return value

    def _unary(self, kind, x, step=None):
        if kind == 'rot':
            if type(step) is not int:
                raise BackendError('Rotation step must be an int, excluding bool')
            if step % self.slots == 0:
                return x
        value = RValue(self, -x.value if kind == 'neg' else x.value.rotate(step), None)
        capture = self._region_capture
        if capture is not None and not capture.failed:
            capture.add(kind, (capture.operand(x), step), value)
        return value


def record_dag(run, slots, *, frontend_normalize, profile="qwen48", const_pool=None, record=True, audit=False):
    """Run one lowering, ``run(active)``, over a recording wrapper; returns the DAG, the recorder and seconds."""
    inner = (CostDag if frontend_normalize else DagBackend)(slots, const_pool=const_pool)
    check_recording = check_deadline if current_search() is not None else None
    recorder_class = _AuditedRecorder if audit else RefreshBackend
    recorder = (recorder_class(inner, policy="record", check_recording=check_recording, **levels(profile))
                if record else _DepthRecorder(inner, profile))
    recorder.shared_state = const_pool
    started = time.monotonic()
    check_deadline()
    run(recorder)
    check_deadline()
    if frontend_normalize:
        normalization_started = time.monotonic()
        inner.finalize()
        if check_recording is not None:
            inner._planning_normalization_s = time.monotonic()-normalization_started
    if hasattr(inner, '_constant_objects'):
        inner._constant_objects.clear()
    if hasattr(inner, '_constants'):
        inner._constants = dict(enumerate(inner._constants.values()))
    for name in ('_constant_objects', '_constants'):
        cache = getattr(recorder, name, None)
        if cache is not None:
            cache.clear()
    check_deadline()
    return inner, recorder if record else None, time.monotonic()-started


def _ranges(values):
    ranges = []
    for value in values:
        if ranges and ranges[-1][1] == value:
            ranges[-1][1] = value+1
        else:
            ranges.append([value, value+1])
    return ranges


@dataclass(frozen=True)
class _PeriodicConst:
    tile: np.ndarray
    period: int

    def __neg__(self):
        tile = -self.tile
        tile.flags.writeable = False
        return _PeriodicConst(tile, self.period)

    def __array_ufunc__(self, op, method, *operands, **kwargs):
        # Historical independent replays apply NumPy ufuncs directly to recorded nodes.
        if method == '__call__' and op in (np.add, np.subtract, np.multiply) and not kwargs:
            return _apply_const_op(op, *operands)
        return NotImplemented


@dataclass(frozen=True)
class _RepeatConst:
    values: np.ndarray
    repeat: int

    def __neg__(self):
        values = -self.values
        values.flags.writeable = False
        return _RepeatConst(values, self.repeat)

    def __array_ufunc__(self, op, method, *operands, **kwargs):
        if method == '__call__' and op in (np.add, np.subtract, np.multiply) and not kwargs:
            return _apply_const_op(op, *operands)
        return NotImplemented


def _compact_constant(data, slots):
    if isinstance(data, (float, _PeriodicConst, _RepeatConst)):
        return data
    array = np.asarray(data, dtype=np.float64)
    sample = float(array.flat[0])
    uniform = array.ndim == 0 or array.min() == array.max()
    if uniform and sample == 0.0 and array.ndim:
        uniform = bool(np.all(np.signbit(array) == np.signbit(sample)))
    if uniform:
        return sample
    if array.shape == (slots,):
        contains_zero = np.any(array == 0.0)
        block = 1
        while block <= slots // 2:
            if (slots % block == 0 and array[0] == array[block] and array[-1] == array[block - 1]
                    and np.array_equal(array[:-block], array[block:])
                    and (not contains_zero or
                         np.array_equal(np.signbit(array[:-block]), np.signbit(array[block:])))):
                tile = array[:block].copy()
                tile.flags.writeable = False
                return _PeriodicConst(tile, slots // block)
            block *= 2
        if slots >= 2 and array[0] == array[1]:
            values = array
            repeat = 1
            while values.size % 2 == 0:
                left, right = values[::2], values[1::2]
                if not (np.array_equal(left, right) and
                        (not contains_zero or np.array_equal(np.signbit(left), np.signbit(right)))):
                    break
                values = left
                repeat *= 2
            if repeat > 1:
                values = values.copy()
                values.flags.writeable = False
                return _RepeatConst(values, repeat)
    if array.flags.writeable:
        array = array.copy()
        array.flags.writeable = False
    return array


class _FastRecord(RecordingBackend):
    """Record arithmetic with immutable constants and without content deduplication."""

    def __init__(self, slots):
        super().__init__(slots)
        self._next_const = 0

    def const(self, vec):
        if isinstance(vec, (float, _PeriodicConst, _RepeatConst)):
            return self._validated_const(vec)
        if isinstance(vec, np.ndarray) and vec.dtype == np.float64 and vec.shape == (self.slots,):
            if not np.isfinite(vec).all():
                raise BackendError('Expected a finite constant vector')
            data = vec.copy() if vec.flags.writeable else vec
            data.flags.writeable = False
        else:
            data = _vector(vec, self.slots, broadcast=True)
        return self._validated_const(data)

    def _validated_const(self, data):
        name = f'k{self._next_const}'
        self._next_const += 1
        return _Plain(self, _compact_constant(data, self.slots), name)


class _CallAlignedRecord(_FastRecord):
    def __init__(self, slots):
        super().__init__(slots)
        self.call_nids = []
        self.layout_periods: dict[int, int] = {}
        self.layout_events = []
        self.sub_negatives = {}

    def input(self, index):
        value = super().input(index)
        self.call_nids.append(value.nid)
        return value

    def _apply(self, kind, left, right=None, *, step=None):
        value = super()._apply(kind, left, right, step=step)
        if kind == 'sub' and isinstance(right, _Cipher):
            self.sub_negatives[value.nid] = value.nid - 1
        self.call_nids.append(value.nid)
        return value

    def observe_layout(self, value, layout):
        values = value if isinstance(value, (list, tuple)) else (value,)
        for item, period in zip(values, _layout_periods(values, layout), strict=True):
            self.layout_periods[item.nid] = period
            self.layout_events.append((len(self.call_nids), item.nid, period))


class _PairedValue(_Cipher):
    __slots__ = ('pair',)

    def __init__(self, backend, left, right):
        super().__init__(backend, is_input=getattr(getattr(left, 'value', left), 'is_input', False))
        self.pair = (left, right)


class _PairedBackend:
    """Send one program's arithmetic to two independent backends."""

    def __init__(self, inner, other, *, const_pool=None):
        self.inner, self.other = inner, other
        self.slots = inner.slots
        self.shared_state = None
        self.const_pool = const_pool
        self._left = inner.inner if isinstance(inner, RefreshBackend) else inner
        self._right = other.inner if isinstance(other, RefreshBackend) else other
        self._scalars = {}

    @property
    def op_context(self):
        return self.inner.op_context

    @op_context.setter
    def op_context(self, value):
        self.inner.op_context = self.other.op_context = value

    def stage(self, name):
        self.inner.stage(name)
        if hasattr(self.other, 'stage'):
            self.other.stage(name)

    def input(self, index):
        return _PairedValue(self, self.inner.input(index), self.other.input(index))

    def const(self, value):
        if self.const_pool is not None:
            item = self.const_pool.intern(value)
            pair = self._left._pooled_plain(item), self._right._pooled_plain(item)
        else:
            data = _vector(value, self.slots, broadcast=True)
            pool = getattr(self._left, 'const_pool', None)
            left = self.inner.const(data) if pool is None else self._left._pooled_plain(pool._intern_validated(data))
            right = (self.other._validated_const(data) if isinstance(self.other, _FastRecord)
                     else self.other.const(data))
            pair = left, right
        return _Plain(self, pair, None)

    def _binary(self, kind, left, right):
        def pair(value):
            if isinstance(value, _Value) and value.backend is not self:
                raise BackendError('Values belong to different paired backends')
            if isinstance(value, _PairedValue):
                return value.pair
            if self.const_pool is not None and type(value) in (int, float):
                key = _scalar_key(value)
                if key not in self._scalars:
                    self._scalars[key] = self.const([value]).data
                return self._scalars[key]
            return value.data if isinstance(value, _Plain) else (value, value)

        x0, x1 = pair(left)
        y0, y1 = pair(right)
        op = _BINARY[kind]
        return _PairedValue(self, op(x0, y0), op(x1, y1))

    def _apply(self, kind, value, *, step=None):
        left, right = value.pair
        if kind == 'rot':
            return _PairedValue(self, left.rotate(step), right.rotate(step))
        if kind == 'neg':
            return _PairedValue(self, -left, -right)
        return _PairedValue(self, left.bootstrap(), right.bootstrap())

    def observe_layout(self, value, layout):
        callback = getattr(self.other, 'observe_layout', None)
        if callback is not None:
            other = [item.pair[1] for item in value] if isinstance(value, list) else value.pair[1]
            callback(other, layout)

    def output(self, values):
        self.inner.output([value.pair[0] for value in values])
        self.other.output([value.pair[1] for value in values])


def _scalar_key(value):
    return float(value).hex()


class _ArithmeticCalls(list):
    def __init__(self):
        super().__init__()
        self.signature = []


class _AuditedRecorder(RefreshBackend):
    """Retain operation names and plaintext identities alongside the call IDs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = _ArithmeticCalls()

    def _identity(self, operand, *, negate=False):
        if isinstance(operand, RValue):
            return operand.value.nid
        item = (operand._pool_item if isinstance(operand, _Plain)
                else self.inner.const_pool.intern([operand]))
        return item.neg_key if negate else item.plain_key

    def _binary(self, kind, left, right):
        # CostDag records subtraction of a plaintext as addition of its negation.
        negated_plain = kind == 'sub' and isinstance(self.inner, CostDag) and not isinstance(right, RValue)
        self.calls.signature.append(('add' if negated_plain else kind,
                                     self._identity(left), self._identity(right, negate=negated_plain)))
        return super()._binary(kind, left, right)

    def _unary(self, kind, value, step=None):
        if kind != 'rot' or step % self.slots:
            self.calls.signature.append((kind, value.value.nid, None if step is None else step % self.slots))
        return super()._unary(kind, value, step)


@dataclass(frozen=True)
class _RecordedTape:
    slots: int
    constants: dict
    tape: tuple
    last_use: dict
    call_nids: tuple
    output_nids: tuple
    layout_periods: dict
    layout_events: tuple = ()
    sub_negatives: dict = field(default_factory=dict)


def _extract_recorded_tape(recorded):
    slots = recorded.slots
    constants = {node.id: _compact_constant(node.data, slots) for node in recorded.nodes
                 if node.kind == 'constant'}
    tape = tuple((node.id, node.kind, tuple(node.args), node.attrs.get('offset', (0,))[0] % slots)
                 for node in recorded.nodes if node.kind != 'constant')
    last_use = {arg: nid for nid, _, args, _ in tape for arg in args if arg not in constants}
    result = _RecordedTape(slots, constants, tape, last_use, tuple(getattr(recorded, 'call_nids', ())),
                           tuple(value.nid for value in recorded._outputs),
                           getattr(recorded, 'layout_periods', {}), tuple(getattr(recorded, 'layout_events', ())),
                           getattr(recorded, 'sub_negatives', {}))
    recorded.nodes.clear()
    recorded._inputs.clear()
    recorded._outputs = None
    return result


def _record_calibration(program, weights, frozen_approximations, conv_schedule):
    from .lower import lower

    recorded = _CallAlignedRecord(program.header.slots)
    lower(program, weights, recorded, frozen_approximations=frozen_approximations, conv_schedule=conv_schedule)
    return _extract_recorded_tape(recorded)


def _recorded_value(kind, args, shift, constants, live, fallback=None):
    def operand(node):
        if node in constants:
            return constants[node]
        if fallback is None or node in live:
            return live[node]
        return fallback[node]

    value = operand(args[0])
    if kind in _BINARY:
        return _apply_const_op(_ARRAY_OP[kind], value, operand(args[1]))
    if kind == 'negate':
        return -value
    if kind == 'rotate':
        return np.concatenate((value[..., shift:], value[..., :shift]), axis=-1) if shift else value
    if kind == 'bootstrap':
        return value
    raise ValueError(f'Unsupported recorded operation {kind}')


_ARRAY_OP = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply, 'negate': np.negative}


def _apply_const_op(op, first, second, out=None):
    if isinstance(first, _RepeatConst) or isinstance(second, _RepeatConst):
        return _apply_repeat_op(op, first, second, out)
    first_periodic = isinstance(first, _PeriodicConst)
    second_periodic = isinstance(second, _PeriodicConst)
    if not (first_periodic or second_periodic):
        return op(first, second, out=out)
    if first_periodic and second_periodic:
        slots = first.tile.size * first.period
        if slots != second.tile.size * second.period:
            raise ValueError('Periodic operands have different slot counts')
        width = max(first.tile.size, second.tile.size)
        result = _apply_const_op(op, first.tile if first.tile.size == width else first,
                                 second.tile if second.tile.size == width else second)
        if out is None:
            return np.tile(result, slots // width)
        out.reshape(*out.shape[:-1], -1, width)[...] = result
        return out
    constant = first if first_periodic else second
    other = np.asarray(second if first_periodic else first)
    width = constant.tile.size
    shape = out.shape if out is not None else other.shape or (constant.period * width,)
    view = other if other.ndim == 0 else other.reshape(*other.shape[:-1], -1, width)
    operands = (constant.tile, view) if first_periodic else (view, constant.tile)
    if out is None and other.ndim == 0:
        return np.tile(op(*operands), constant.period)
    target = None if out is None else out.reshape(*shape[:-1], -1, width)
    result = op(*operands, out=target)
    return result.reshape(shape) if out is None else out


def _apply_repeat_op(op, first, second, out):
    first_repeat = isinstance(first, _RepeatConst)
    constant, other = (first, second) if first_repeat else (second, first)
    repeat = constant.repeat
    slots = constant.values.size * repeat

    def ordered(left, right):
        return (left, right) if first_repeat else (right, left)

    if isinstance(other, _RepeatConst):
        if other.values.size * other.repeat != slots:
            raise ValueError('Repeated operands have different slot counts')
        if other.repeat < repeat:
            return _apply_repeat_op(lambda a, b, **kw: op(b, a, **kw), second, first, out)
        result = op(*ordered(constant.values, np.repeat(other.values, other.repeat // repeat)))
        if out is None:
            return np.repeat(result, repeat)
        out.reshape(*out.shape[:-1], -1, repeat)[...] = result[:, None]
        return out
    if isinstance(other, _PeriodicConst):
        width = other.tile.size
        if width * other.period != slots:
            raise ValueError('Compressed operands have different slot counts')
        target = np.empty(slots, dtype=np.float64) if out is None else out
        if width >= repeat:
            shape = (slots // width, width // repeat, repeat)
            left = constant.values.reshape(shape[0], shape[1], 1)
            right = other.tile.reshape(1, shape[1], repeat)
        else:
            shape = (slots // repeat, repeat // width, width)
            left = constant.values[:, None, None]
            right = other.tile[None, None, :]
        op(*ordered(left, right), out=target.reshape(*target.shape[:-1], *shape))
        return target
    other = np.asarray(other)
    if other.ndim == 0 and out is None:
        return np.repeat(op(*ordered(constant.values, other)), repeat)
    shape = out.shape if out is not None else other.shape
    view = other if not other.ndim else other.reshape(*other.shape[:-1], -1, repeat)
    target = None if out is None else out.reshape(*shape[:-1], -1, repeat)
    result = op(*ordered(constant.values[:, None], view), out=target)
    return result.reshape(shape) if out is None else out


class _SlotBuffers:
    def __init__(self, shape):
        self.shape = shape
        self.free = []
        self.owned = set()

    def buffer(self):
        value = self.free.pop() if self.free else np.empty(self.shape, dtype=np.float64)
        self.owned.add(id(value))
        return value

    def evaluate(self, nid, kind, args, shift, constants, live, last_use, fallback=None):
        def operand(key):
            if key in constants:
                return constants[key]
            return live[key] if fallback is None or key in live else fallback[key]

        values = tuple(map(operand, args))
        output = None
        if kind in _ARRAY_OP:
            for key, value in zip(args, values):
                if last_use.get(key) == nid and id(value) in self.owned:
                    output = value
                    break
            if output is None:
                output = self.buffer()
            if kind == 'negate':
                np.negative(values[0], out=output)
            else:
                _apply_const_op(_ARRAY_OP[kind], *values, out=output)
        else:
            output = self.buffer()
            if kind == 'rotate' and shift:
                output[:, :-shift] = values[0][..., shift:]
                output[:, -shift:] = values[0][..., :shift]
            elif kind in ('rotate', 'bootstrap'):
                output[:] = values[0]
            else:
                raise ValueError(f'Unsupported recorded operation {kind}')
        for key in args:
            if last_use.get(key) == nid:
                dead = live.pop(key, None)
                if dead is not None and dead is not output:
                    self.release(dead)
        return output

    def release(self, value):
        if id(value) in self.owned:
            self.owned.remove(id(value))
            if len(self.free) < 64:
                self.free.append(value)


def _compile_slot_tape(tape, external, constants, last_use, *, retained=()):
    positions = {nid: slot for slot, nid in enumerate(external)}
    values = list(external.values())
    writable = set()
    rows = []
    for nid, kind, args, shift in tape:
        for arg in args:
            if arg not in positions:
                positions[arg] = len(values)
                values.append(constants[arg])
        operands = tuple(positions[arg] for arg in args)
        reusable = tuple(arg in writable and last_use.get(arg) == nid for arg in args)
        free = tuple(positions[arg] for arg in dict.fromkeys(args) if arg in writable and last_use.get(arg) == nid)
        positions[nid] = len(values)
        values.append(None)
        writable.add(nid)
        opcode = _ARRAY_OP.get(kind, kind)
        a, b = (operands[0], operands[1] if len(operands) == 2 else -1)
        rows.append((opcode, positions[nid], a, b, shift, reusable[0], len(reusable) == 2 and reusable[1], free,
                     nid in last_use or nid in retained))
    return rows, values, positions


def _evaluate_flat_row(row, values, buffers):
    op, dst, a, b, shift, reuse_a, reuse_b, free, retain = row
    first = values[a]
    if isinstance(op, np.ufunc):
        result = first if reuse_a else values[b] if reuse_b else buffers.buffer()
        if b < 0:
            op(first, out=result)
        else:
            _apply_const_op(op, first, values[b], out=result)
    else:
        result = buffers.buffer()
        if op == 'rotate' and shift:
            result[..., :-shift] = first[..., shift:]
            result[..., -shift:] = first[..., :shift]
        else:
            result[...] = first
    for slot in free:
        if values[slot] is not result:
            buffers.release(values[slot])
        values[slot] = None
    if retain:
        values[dst] = result
    return result


def collect_calibration_peaks(program, weights, calibration_inputs, *, recorder, inner,
                              frozen_approximations=None, conv_schedule="standard", period_checks=None,
                              batch_size: int = 8, observe_nodes=None, recorded_tape=None):
    """Lower once and map batched calibration peaks to the finalized DAG."""
    from .lower import pack_inputs

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Expected a positive calibration batch size')
    if isinstance(calibration_inputs, dict):
        arrays = pack_inputs(program, [calibration_inputs[p.name] for p in program.params])
    else:
        arrays = [np.asarray(value, dtype=np.float64) for value in calibration_inputs]
    if not arrays or any(x.ndim != 2 or x.shape[1] != program.header.slots or len(x) == 0
                         or len(x) != len(arrays[0]) or not np.isfinite(x).all() for x in arrays):
        raise ValueError('Expected nonempty finite packed calibration samples')
    call_peaks = [0.0]*len(recorder.calls)
    table = getattr(inner, 'remap', None)
    checks_by_call = {}
    if period_checks:
        checks = dict(period_checks)
        for node, period in period_checks.items():
            if inner.kind[node] == 'neg':
                source, = inner.args[node]
                checks[source] = max(checks.get(source, 1), period)
        for seq, (_, result, _) in enumerate(recorder.calls):
            target = result if table is None else table.get(result)
            if target in checks:
                checks_by_call[seq] = target, program.header.slots // checks[target]

    if recorded_tape is None:
        recorded_tape = _record_calibration(program, weights, frozen_approximations, conv_schedule)
    if len(recorded_tape.call_nids) != len(recorder.calls):
        raise PlanError(f'Calibration made {len(recorded_tape.call_nids)} calls, expected {len(recorder.calls)}')
    constants, tape, last_use = recorded_tape.constants, recorded_tape.tape, recorded_tape.last_use
    nid_to_seqs, checks_by_nid = {}, {}
    observed = None if observe_nodes is None else set(observe_nodes)
    if observed is not None:
        observed.update(inner.args[node][0] for node in tuple(observed) if inner.kind[node] == 'neg')
    for seq, (nid, (_, result, _)) in enumerate(zip(recorded_tape.call_nids, recorder.calls, strict=True)):
        target = result if table is None else table.get(result)
        if observed is None or target in observed:
            nid_to_seqs.setdefault(nid, []).append(seq)
        if seq in checks_by_call:
            checks_by_nid.setdefault(nid, []).append(checks_by_call[seq])

    def observe(nid, value, start):
        for target, block in checks_by_nid.get(nid, ()):
            deltas = np.max(np.abs(value[:, :-block] - value[:, block:]), axis=-1)
            violations = np.flatnonzero(~(deltas <= 1e-12))
            if violations.size:
                off = int(violations[0])
                raise PlanError(f'Calibration sample {start + off} violates the static period at '
                                f'Boot {target}: {float(deltas[off])}')
        if nid in nid_to_seqs:
            peak = max(abs(float(value.min())), abs(float(value.max())))
            if not math.isfinite(peak):
                raise BackendError('Calibration arithmetic produced a nonfinite value')
            for seq in nid_to_seqs[nid]:
                call_peaks[seq] = max(call_peaks[seq], peak)

    bound = {-index-1: array for index, array in enumerate(arrays)}
    chunk = min(len(arrays[0]), batch_size)
    rows, initial, positions = _compile_slot_tape(tape, bound, constants, last_use)
    observed_rows = [index in nid_to_seqs or index in checks_by_nid for index, _, _, _ in tape]
    try:
        with np.errstate(over='raise', invalid='raise'):
            for nid, array in bound.items():
                observe(nid, array, 0)
            for start in range(0, len(arrays[0]), chunk):
                live = initial.copy()
                for nid, array in bound.items():
                    live[positions[nid]] = array[start:start+chunk]
                buffers = _SlotBuffers((len(arrays[0][start:start+chunk]), program.header.slots))
                for index, row in enumerate(rows):
                    if index % 2048 == 0:
                        check_deadline()
                    value = _evaluate_flat_row(row, live, buffers)
                    if observed_rows[index]:
                        observe(tape[index][0], value, start)
                    if not row[-1]:
                        buffers.release(value)
    except FloatingPointError as exc:
        raise BackendError('Calibration arithmetic produced a nonfinite value') from exc

    peaks = [0.0]*len(inner.kind)
    for (_, result, extra), peak in zip(recorder.calls, call_peaks, strict=True):
        target = result if table is None else table.get(result)
        if target is not None:
            peaks[target] = max(peaks[target], peak)
    # Intermediate negations removed from the call tape share their source's
    # absolute values and appear as extra nodes in normalized subtraction.
    for _, _, extra in recorder.calls:
        for old in extra:
            node = old if table is None else table.get(old)
            if node is not None and inner.kind[node] == 'neg':
                peaks[node] = max(peaks[node], peaks[inner.args[node][0]])
    return peaks


class _PeriodValue(_Cipher):
    __slots__ = ('period', 'seq')

    def __init__(self, backend, period, seq, *, is_input=False):
        super().__init__(backend, is_input=is_input)
        self.period, self.seq = period, seq


def _constant_period(data, slots):
    if isinstance(data, _PeriodicConst):
        return data.period
    if isinstance(data, _RepeatConst):
        return _constant_period(data.values, data.values.size)
    if isinstance(data, (int, float)):
        return slots
    data = np.asarray(data, dtype=np.float64)
    period = slots
    if data.size != 1:
        while period > 1:
            block = slots // period
            if np.array_equal(data[:-block], data[block:]):
                break
            period //= 2
    return period


def _layout_periods(values, layout):
    from .kernels.layout import MultiMuxLayout, MuxLayout

    if isinstance(layout, MultiMuxLayout):
        return tuple(block.p for _, _, block in layout.blocks)
    return (layout.p if isinstance(layout, MuxLayout) else 1,) * len(values)


class _PeriodBackend(Backend):
    def __init__(self, slots, expected_calls):
        super().__init__(slots)
        self.calls = []
        self.expected_calls = expected_calls

    def _record(self, period, *, is_input=False):
        if len(self.calls) >= self.expected_calls:
            raise PlanError('Static period replay exceeded the recorded call count')
        value = _PeriodValue(self, period, len(self.calls), is_input=is_input)
        self.calls.append(period)
        return value

    def _make_input(self, index):
        return self._record(1, is_input=True)

    def const(self, vec):
        return _Plain(self, _constant_period(vec, self.slots), None)

    def _apply(self, kind, left, right=None, *, step=None):
        period = left.period if isinstance(left, _PeriodValue) else left.data
        if right is not None:
            period = min(period, right.period if isinstance(right, _PeriodValue) else right.data)
        return self._record(period)

    def observe_layout(self, value, layout):
        values = value if isinstance(value, (list, tuple)) else (value,)
        for item, period in zip(values, _layout_periods(values, layout), strict=True):
            item.period = period
            self.calls[item.seq] = period


def _tape_periods(recorded):
    periods = {nid: _constant_period(data, recorded.slots) for nid, data in recorded.constants.items()}
    instructions = iter(recorded.tape)
    instruction = next(instructions, None)
    events = iter(recorded.layout_events)
    event = next(events, None)
    for index, nid in enumerate(recorded.call_nids, 1):
        if nid < 0:
            periods[nid] = 1
        while instruction is not None and instruction[0] <= nid:
            node, _, args, _ = instruction
            periods[node] = min(periods[arg] for arg in args)
            instruction = next(instructions, None)
        while event is not None and event[0] == index:
            _, alias, period = event
            periods[alias] = period
            event = next(events, None)
        if not recorded.layout_events and nid in recorded.layout_periods:
            periods[nid] = recorded.layout_periods[nid]
    return [periods[nid] for nid in recorded.call_nids]


def collect_static_periods(program, weights, *, recorder=None, inner=None, profile="qwen48",
                           frontend_normalize=None, frozen_approximations=None,
                           conv_schedule="standard", recorded_tape=None) -> list[int]:
    """Replay ciphertext-producing calls with replication periods in place of slot arrays."""
    from .lower import lower
    from .transformer_lower import uses_transformer

    if recorder is None or inner is None:
        if frontend_normalize is None:
            frontend_normalize = uses_transformer(program)
        inner, recorder, _, _ = _record_candidate(
            program, weights, profile, frontend_normalize, frozen_approximations, True, None,
            conv_schedule=conv_schedule)
    if recorded_tape is None:
        backend = _PeriodBackend(program.header.slots, len(recorder.calls))
        lower(program, weights, backend, frozen_approximations=frozen_approximations,
              conv_schedule=conv_schedule)
        calls = backend.calls
    else:
        calls = _tape_periods(recorded_tape)
    if len(calls) != len(recorder.calls):
        raise PlanError(f'Static period replay made {len(calls)} calls, expected {len(recorder.calls)}')
    remap = getattr(inner, 'remap', None)
    periods = [1] * len(inner.kind)
    extra_negs = set()
    for (_, result, extra), period in zip(recorder.calls, calls, strict=True):
        target = result if remap is None else remap.get(result)
        if target is not None:
            periods[target] = max(periods[target], period)
        for old in extra:
            node = old if remap is None else remap.get(old)
            if node is not None and inner.kind[node] == 'neg':
                extra_negs.add(node)
    for node in sorted(extra_negs):
        periods[node] = max(periods[node], periods[inner.args[node][0]])
    return periods


def s2c_integer_attenuation(peak: float, cap: float, period: int = 1) -> tuple[int, int]:
    """Return the integer attenuation factor and the replica count used for restoration."""
    if (not math.isfinite(peak) or peak < 0 or not 0 < cap <= .95 or
            type(period) is not int or period < 1 or period & (period - 1)):
        raise ValueError('Invalid S2C integer attenuation inputs')
    if peak <= cap:
        return 1, 1
    maximum = 1 << 28
    if period > maximum or peak / maximum > cap:
        raise ValueError('S2C integer attenuation exceeds the representable range')
    factor = period * max(1, math.ceil(peak / (period * cap)))
    if peak / factor > cap:
        factor += period
    if not 2 <= factor <= maximum:
        raise ValueError('S2C integer attenuation exceeds the representable range')
    return factor, period


def s2c_sensitivity_attenuation(peak: float, cap: float, j_rand: float, j_cubic: float, *, period: int = 1,
                                sigma: float = 3.5e-6, c3: float = 7.0e-3, c_safe_floor: float = 0.50,
                                cubic_floor: float = 0.06, allow_above_one: bool = True) -> tuple[int, int]:
    if (not all(math.isfinite(x) for x in (peak, cap, j_rand, j_cubic, sigma, c3, c_safe_floor, cubic_floor))
            or peak < 0 or not 0 < cap <= .95 or j_rand < 0 or j_cubic < 0 or sigma <= 0 or c3 <= 0
            or not 0 < cubic_floor <= c_safe_floor <= .95
            or type(period) is not int or period < 1 or period & (period - 1)):
        raise ValueError('Invalid S2C sensitivity attenuation inputs')
    m_safe, _ = s2c_integer_attenuation(peak, max(cap, c_safe_floor), period)
    if not allow_above_one:
        if m_safe > 1:
            raise PlanError('The planned Boot level cannot accommodate the required safe attenuation')
        return 1, 1
    m_hi_raw = max(m_safe, math.ceil(peak / cubic_floor)) if peak > cubic_floor else m_safe
    m_hi = period * ((m_hi_raw + period - 1) // period)
    m_opt = 1
    if j_rand > 1e-12 and j_cubic > 0.0:
        m_star = ((math.sqrt(2.0) * c3 * j_cubic) / (sigma * j_rand)) ** (1.0 / 3.0)
        m_round = max(1, int(round(m_star)))
        m_opt = min(m_hi, period * ((m_round + period - 1) // period))
    factor = max(m_safe, m_opt)
    if factor > 1 << 28:
        raise ValueError('S2C sensitivity attenuation exceeds the representable range')
    return factor, period if factor > 1 else 1


def collect_boot_sensitivities(recorded, boot_nodes: list[int], sample0: list[np.ndarray], *,
                               eps: float = 1e-4) -> dict[int, tuple[float, float]]:
    """Measure relative output changes from two deterministic perturbations at each Boot."""
    if isinstance(recorded, _RecordedTape):
        outputs, constants, tape = recorded.output_nids, recorded.constants, recorded.tape
        input_count = sum(nid < 0 for nid in recorded.call_nids)
        last_use = dict(recorded.last_use)
    else:
        outputs = tuple(value.nid for value in recorded._outputs)
        constants = {node.id: _compact_constant(node.data, recorded.slots)
                     for node in recorded.nodes if node.kind == 'constant'}
        tape = [(node.id, node.kind, tuple(node.args), node.attrs.get('offset', (0,))[0] % recorded.slots)
                for node in recorded.nodes if node.kind != 'constant']
        input_count = len(recorded._inputs)
        last_use = {arg: nid for nid, _, args, _ in tape for arg in args if arg not in constants}
    boot_positions = [(index, nid) for index, (nid, kind, _, _) in enumerate(tape) if kind == 'bootstrap']
    boot_ids = [nid for _, nid in boot_positions]
    if len(boot_ids) != len(boot_nodes) or len(set(boot_nodes)) != len(boot_nodes) or not 0 < eps < math.inf:
        raise ValueError('Invalid Boot sites or finite difference step')
    inputs = [np.asarray(row, dtype=np.float64) for row in sample0]
    if (len(inputs) != input_count or any(
            row.shape not in ((recorded.slots,), (1, recorded.slots)) or not np.isfinite(row).all()
            for row in inputs)):
        raise ValueError('Sensitivity requires one finite packed input sample')
    end = max((nid for nid, _, _, _ in tape), default=-1) + 1
    last_use.update((nid, end) for nid in outputs)
    if not boot_ids:
        return {}
    needed_until = dict.fromkeys(outputs, len(boot_positions))
    cones = []
    for boot_index, (position, boot) in enumerate(boot_positions):
        needed_until[boot] = max(needed_until.get(boot, -1), boot_index)
        dirty, dirty_tape, dirty_last = {boot}, [], {}
        for index in range(position+1, len(tape)):
            if (index-position) % 256 == 0:
                check_deadline()
            row = tape[index]
            nid, _, args, _ = row
            if not any(arg in dirty for arg in args):
                continue
            dirty.add(nid)
            dirty_tape.append(row)
            for arg in args:
                if arg in dirty:
                    dirty_last[arg] = nid
                elif arg not in constants:
                    needed_until[arg] = max(needed_until.get(arg, -1), boot_index)
        dirty_last.update((nid, end) for nid in outputs if nid in dirty)
        cones.append((boot, dirty, dirty_tape, dirty_last))

    release = [[] for _ in boot_positions]
    for nid, boot_index in needed_until.items():
        if boot_index < len(release):
            release[boot_index].append(nid)

    base_inputs = {-i-1: row.reshape(-1) for i, row in enumerate(inputs)}
    base_last = dict(last_use)
    base_last.update(dict.fromkeys(needed_until, end))
    base_rows, base_live, base_positions = _compile_slot_tape(tape, base_inputs, constants, base_last)
    base_buffers = _SlotBuffers((recorded.slots,))
    for index, row in enumerate(base_rows):
        if index % 256 == 0:
            check_deadline()
        value = _evaluate_flat_row(row, base_live, base_buffers)
        if not row[-1]:
            base_buffers.release(value)

    baseline = np.concatenate([base_live[base_positions[nid]] for nid in outputs])
    norm = float(np.linalg.norm(baseline))
    if norm == 0.0:
        return {int(key): (0.0, 0.0) for key in boot_nodes}
    unit = np.random.default_rng(0).standard_normal(recorded.slots)
    limit = max(1.0, (1.0 / eps) ** 0.5)
    sensitivity = {}
    for (boot, dirty, dirty_tape, dirty_last), key, released in zip(cones, boot_nodes, release, strict=True):
        x = base_live[base_positions[boot]]
        peak = float(np.max(np.abs(x)))
        if peak > limit:
            u = x / peak
            cubic_perturbed = x + (eps * peak) * (u * u * u)
            cubic_scale = peak * peak
        else:
            cubic_perturbed = x + eps * (x ** 3)
            cubic_scale = 1.0
        external = {arg: base_live[base_positions[arg]] for _, _, args, _ in dirty_tape
                    for arg in args if arg not in dirty and arg not in constants}
        external[boot] = np.stack((x + eps * unit, cubic_perturbed))
        dirty_rows, dirty_live, dirty_positions = _compile_slot_tape(dirty_tape, external, constants, dirty_last)
        buffers = _SlotBuffers((2, recorded.slots))
        for index, row in enumerate(dirty_rows):
            if index % 256 == 0:
                check_deadline()
            value = _evaluate_flat_row(row, dirty_live, buffers)
            if not row[-1]:
                buffers.release(value)

        def relative_delta(row, scale=1.0):
            squared = 0.0
            for nid in outputs:
                if nid in dirty:
                    diff = dirty_live[dirty_positions[nid]][row] - base_live[base_positions[nid]]
                    squared += float(np.dot(diff, diff))
            return scale * math.sqrt(squared) / (eps * norm)

        jr, jc = relative_delta(0), relative_delta(1, cubic_scale)
        if not math.isfinite(jr) or not math.isfinite(jc):
            raise PlanError(f'Nonfinite sensitivity at Boot {key}')
        sensitivity[int(key)] = jr, jc
        for nid in released:
            base_live[base_positions[nid]] = None
    return sensitivity


def _splice_planned_boots_into_tape(recorded, plan):
    substitutions = {}
    for seq, position, node in plan['substitutions']:
        substitutions.setdefault(recorded.call_nids[seq], {})[position] = node
    inserted = {}
    rows = []
    deferred = {}
    negations = {recorded.sub_negatives[nid] for nid in substitutions if nid in recorded.sub_negatives}
    next_nid = 1 + max([*recorded.constants, *(row[0] for row in recorded.tape)], default=-1)

    def boot(node, source):
        nonlocal next_nid
        if node not in inserted:
            inserted[node] = next_nid
            rows.append((next_nid, 'bootstrap', (source,), 0))
            next_nid += 1
        return inserted[node]

    for nid, kind, args, offset in recorded.tape:
        if nid in negations:
            deferred[nid] = (nid, kind, args, offset)
            continue
        if nid in substitutions:
            changed = list(args)
            negate = deferred.pop(recorded.sub_negatives.get(nid), None)
            for position, node in substitutions[nid].items():
                if negate is not None and position in (1, -1):
                    negative, neg_kind, (source,), neg_offset = negate
                    negate = (negative, neg_kind, (boot(node, source),), neg_offset)
                else:
                    changed[position] = boot(node, changed[position])
            if negate is not None:
                rows.append(negate)
            args = tuple(changed)
        rows.append((nid, kind, args, offset))
    outputs = list(recorded.output_nids)
    for position, node in plan['outputs']:
        outputs[position] = boot(node, outputs[position])
    if len(inserted) != plan['boots']:
        raise PlanError('Calibration tape does not cover all planned Boot sites')
    last_use = {arg: nid for nid, _, args, _ in rows for arg in args if arg not in recorded.constants}
    return replace(recorded, tape=tuple(rows), last_use=last_use, output_nids=tuple(outputs)), list(inserted)


def _apply_sensitivity_attenuation(program, weights, plan, inner, placement, calibration_inputs, *,
                                   frozen_approximations, conv_schedule, profile, node_peaks,
                                   boot_range_cap, atten_noise_weight, latency_model, recorded_tape=None):
    from .lower import lower, pack_inputs
    from .stage_plan import model_for, simulate

    model = model_for(profile, boot_range_cap=boot_range_cap, atten_noise_weight=atten_noise_weight,
                      require_stage_cut=False, latency_model=latency_model)
    simulation = simulate(inner, {key: set(uses) for key, uses in placement.refreshed_uses.items()},
                          model, node_peaks=node_peaks)
    if simulation is None:
        raise PlanError('The selected S2C placement cannot be simulated for sensitivity attenuation')
    sim_levels, _ = simulation
    if recorded_tape is None:
        recorded = _FastRecord(program.header.slots)
        boot_nodes = []
        active = RefreshBackend(recorded, policy='plan', plan=plan, on_planned_boot=boot_nodes.append, **levels(profile))
        lower(program, weights, active, frozen_approximations=frozen_approximations, conv_schedule=conv_schedule)
    else:
        recorded, boot_nodes = _splice_planned_boots_into_tape(recorded_tape, plan)
    if isinstance(calibration_inputs, dict):
        sample0 = pack_inputs(program, [calibration_inputs[param.name][:1] for param in program.params])
    else:
        sample0 = [rows[0] for rows in calibration_inputs]
    sensitivity = collect_boot_sensitivities(recorded, boot_nodes, sample0)
    if recorded_tape is None:
        recorded.nodes.clear()
        recorded._inputs.clear()
        recorded._outputs = None
        del active
        gc.collect()
    min_atten_lvl = model.boot_in_level + model.boot_align_drop
    cap = plan['levels']['boot_range_cap']
    factors, attenuation, xavg = {}, {}, {}
    for node, (jr, jc) in sorted(sensitivity.items()):
        key = str(node)
        factor, replicas = s2c_sensitivity_attenuation(
            node_peaks[node], cap, jr, jc, period=int(plan['boot_static_periods'][key]),
            allow_above_one=sim_levels[node] >= min_atten_lvl)
        if factor > 1:
            factors[key] = factor
            attenuation[key] = (factor - 1).bit_length()
            if replicas > 1:
                xavg[key] = replicas
    plan['levels']['boot_atten_mode'] = 'xavg_sens'
    plan.update(boot_atten_factors=factors, boot_atten_k=attenuation, boot_xavg_p=xavg,
                boot_sensitivities={str(key): {'j_rand': jr, 'j_cubic': jc} for key, (jr, jc) in sorted(sensitivity.items())})


def express(inner, recorder, placement, *, profile="qwen48", node_peaks=None, boot_range_cap=None,
            boot_atten_mode="pow2", node_periods=None) -> dict:
    """Translate a depth-dp placement on ``inner`` into call-number substitutions of ``recorder``."""
    remap = getattr(inner, "remap", None)

    def node(value):
        return value if remap is None else remap.get(value)

    refreshed = {value: set(users) for value, users in placement.refreshed_uses.items()}
    ret = len(inner.kind)
    substitutions, dead, negations = [], [], {}
    for seq, (operands, result, extra) in enumerate(recorder.calls):
        if seq % 2048 == 0:
            check_deadline()
        target = node(result)
        if target is None:
            dead.append(seq)
            continue
        if (not any(value is not None and node(value) in refreshed for value in operands)
                and not any(node(item) in refreshed for item in extra)):
            continue
        touched = {target}
        touched.update(item for item in map(node, extra) if item is not None)
        positions = {}
        for position, value in enumerate(operands):
            if value is None:
                continue
            users = refreshed.get(node(value))
            if users and not users.isdisjoint(touched):
                positions[position] = node(value)
        # A frontend subtraction is neg+add, and value numbering can share that neg among several calls.
        # A refreshed neg is level-preserving over its operand, so the call refreshes that operand instead,
        # keyed by the neg node: one bootstrap per refreshed neg, as in the DAG.
        for item in extra:
            middle = node(item)
            users = refreshed.get(middle) if middle is not None else None
            if not users or inner.kind[middle] != "neg" or users.isdisjoint(touched):
                continue
            source = inner.args[middle][0]
            matches = [position for position, value in enumerate(operands)
                       if value is not None and node(value) == source]
            if len(matches) != 1 or matches[0] in positions:
                raise PlanError(f"Call {seq} refreshes an internal negation ambiguously")
            positions[matches[0]] = middle
            negations[middle] = source
        substitutions.extend([seq, position, canonical] for position, canonical in sorted(positions.items()))
    outputs = [[position, node(value)] for position, value in enumerate(recorder.output_nodes)
               if ret in refreshed.get(node(value), ())]
    covered = {item[-1] for item in substitutions} | {item[-1] for item in outputs}
    if covered != set(placement.boot_nodes):
        raise PlanError(f"Plan covers {len(covered)} bootstrapped nodes, the placement has {placement.boots}")
    # A refreshed negation is emitted as bootstrap(source); when the source itself is refreshed too, both are
    # the same bootstrap of the same ciphertext, which the compiler's CSE keeps once. Share one key for them.
    merged = {middle: source for middle, source in negations.items() if source in covered}
    if merged:
        substitutions = [[seq, position, merged.get(key, key)] for seq, position, key in substitutions]
    boots = len(covered)-len(merged)
    result = dict(format=PLAN_FORMAT, placement="depth-dp", calls=recorder.call_count, boots=boots,
                merged=sorted(merged),
                barriers=placement.barriers, cuts=list(placement.cuts), latency_us=placement.latency_us,
                substitutions=substitutions, outputs=outputs, dead=_ranges(dead), levels=levels(profile))
    mode = result['levels'].get('scale_mode')
    s2c = mode in ('s2c_v4', 's2c_ladder')
    if boot_atten_mode not in ('pow2', 'xavg_int'):
        raise ValueError('Unknown Boot attenuation mode')
    if boot_atten_mode == 'xavg_int' and mode != 's2c_v4':
        raise ValueError('Integer Boot attenuation requires fixed S40 S2C')
    if mode == 'native' or s2c:
        from .stage_plan import model_for, s2c_attenuation_k
        model = model_for(profile, boot_range_cap=boot_range_cap)
        if s2c:
            cap = model.s2c_range_cap
            result['levels']['boot_range_cap'] = cap
        elif boot_range_cap is not None:
            result['levels']['boot_range_cap'] = model.scale_model.boot_range_cap
        attenuation = {}
        if boot_atten_mode == 'xavg_int':
            factors, xavg, static_periods = {}, {}, {}
            if node_peaks is not None:
                for node in sorted(covered):
                    key = str(merged.get(node, node))
                    period = 1 if node_periods is None else node_periods[node]
                    static_periods[key] = period
                    factor, replicas = s2c_integer_attenuation(node_peaks[node], cap, period)
                    if factor > 1:
                        factors[key] = factor
                        attenuation[key] = (factor - 1).bit_length()
                        if replicas > 1:
                            xavg[key] = replicas
            result['levels']['boot_atten_mode'] = boot_atten_mode
            result.update(boot_atten_factors=factors, boot_xavg_p=xavg, boot_static_periods=static_periods)
        elif node_peaks is not None:
            for node in sorted(covered):
                k = (s2c_attenuation_k(node_peaks[node], cap) if s2c
                     else model.scale_model.boot_atten_k(node_peaks[node]))
                if k is None:
                    raise PlanError(f'Boot {node} exceeds the representable calibration range')
                if k:
                    attenuation[str(merged.get(node, node))] = k
        result['boot_atten_k'] = attenuation
    return result


def _merge(placement, plan, profile, *, inner=None, latency_model="profile"):
    """The placement with the bootstraps the plan shares (see express) counted once."""
    if not plan["merged"]:
        return placement
    if plan['levels'].get('scale_mode') in ('native', 's2c_v4', 's2c_ladder'):
        from .stage_plan import as_placement, model_for
        uses = {node: set(readers) for node, readers in placement.refreshed_uses.items()}
        for neg in plan['merged']:
            source, = inner.args[neg]
            uses[source].add(neg)
            del uses[neg]
        model = model_for(profile, boot_range_cap=plan['levels'].get('boot_range_cap'),
                          require_stage_cut=latency_model == "profile", latency_model=latency_model)
        merged = as_placement(inner, uses, model, cuts=placement.cuts, max_depth=placement.max_depth,
                              boot_atten_k=plan['boot_atten_k'])
        plan['latency_us'] = merged.latency_us
        return merged
    from dataclasses import replace
    from .cost import PROFILES, load_latency
    if latency_model == "profile":
        boot = load_latency(profile)["bootstrap_single"][PROFILES[profile]["boot_in_level"]]
    else:
        from .stage_plan import model_for
        boot = model_for(profile, require_stage_cut=False, latency_model=latency_model).boot_us
    merged = set(plan["merged"])
    node_latency = dict(placement.node_latency)
    for value in merged:
        node_latency[value] -= boot
    result = replace(placement, boots=placement.boots-len(merged), latency_us=placement.latency_us-len(merged)*boot,
                     boot_nodes=[value for value in placement.boot_nodes if value not in merged],
                     node_latency=node_latency)
    plan["latency_us"] = result.latency_us
    return result


def _placement(inner, profile):
    from .cost import depth_dp_estimate
    return depth_dp_estimate(inner, profile)


PLANNED = ("depth-dp-plan", "program-plan")
_MAX_CACHED_GRAPH_NODES = 600_000
_MAX_CACHED_ENTRIES = 4


@dataclass(frozen=True)
class _WeightBindings:
    ids: tuple
    # Hold owners so that the ids still name the same arrays after rebinding.
    arrays: tuple = field(compare=False, repr=False)


def immutable_weight_key(weights):
    """Task weights are fixed; bypass dependent caches for writable inputs."""
    bindings = sorted(weights.items())
    if any(not isinstance(value, np.ndarray) or value.flags.writeable for _, value in bindings):
        return None
    return _WeightBindings(tuple((name, id(value)) for name, value in bindings),
                           tuple(value for _, value in bindings))


def _remember(cache, key, value, size):
    # A full normalized Transformer can contain more than 500k nodes.
    # Limit both the number of retained graphs and the sum of their sizes.
    if size > _MAX_CACHED_GRAPH_NODES:
        return
    cache[key] = (size, value)
    cache.move_to_end(key)
    while (len(cache) > _MAX_CACHED_ENTRIES
           or sum(entry[0] for entry in cache.values()) > _MAX_CACHED_GRAPH_NODES):
        cache.popitem(last=False)


def _record_candidate(program, weights, profile, frontend_normalize, frozen_approximations, keep_recorder, budget,
                      *, record=True, conv_schedule="standard", aligned_record=None, audit=False):
    from .lower import lower

    key = None
    region_identity = None
    pool = None
    schedule_key = () if conv_schedule == "standard" else (conv_schedule,)
    weight_key = (immutable_weight_key(weights)
                  if budget is not None and budget.reuse and not keep_recorder and frozen_approximations is None
                  and aligned_record is None
                  else None)
    if weight_key is not None and budget.schedule == 'r14m2':
        from .cost import PROFILES, load_latency
        from .regional_lowering import CacheIdentity, TaskConstantPool, _key
        header = program.header
        interface = tuple((param.name, param.kind, param.shape) for param in program.params)
        region_identity = CacheIdentity(
            program.name, weight_key, header.slots,
            tuple((op.id, _key(op.attrs)) for op in program.ops if op.kind in ('pack', 'relayout')),
            interface, profile, _key((PROFILES[profile], header.l_max, header.boot_out_level)),
            _key(load_latency(profile)), _key(frozen_approximations), bool(frontend_normalize),
            'pt-agent-cost-dag-v2' if frontend_normalize else 'pt-agent-cost-dag-v1',
            (header.manage, header.refresh) + schedule_key)
        if frontend_normalize:
            pool = TaskConstantPool.for_task(budget, header.slots, weight_key)
    if weight_key is not None:
        from .dsl.printer import print_program
        locations = tuple((op.id, op.lineno, op.call_lines) for op in program.ops)
        lowered = program
        if program.header.placement in PLANNED:
            # Both declared placements run the same agent lowering. The
            # placement search runs after recording, including for export.
            lowered = replace(program, header=replace(program.header, placement="depth-dp-plan"))
        key = (print_program(lowered), weight_key, profile, frontend_normalize, locations, record,
               region_identity) + schedule_key
        if key in budget.lowering_cache:
            budget.lowering_cache.move_to_end(key)
            _, (inner, recorder) = budget.lowering_cache[key]
            budget.counts["lowering_cache_hits"] += 1
            return inner, recorder, 0.0, 0.0
        budget.counts["lowering_cache_misses"] += 1
    if audit or aligned_record is not None:
        from .incremental_cost import _DagConstantPool

        pool = _DagConstantPool(program.header.slots, None)
    normalization_s = 0.0
    if record or pool is not None:
        previous = budget.region_identity if budget is not None else None
        if budget is not None:
            budget.region_identity = region_identity
        try:
            inner, recorder, seconds = record_dag(
                lambda active: lower(program, weights, active if aligned_record is None else
                                     _PairedBackend(active, aligned_record), frozen_approximations=frozen_approximations,
                                     conv_schedule=conv_schedule),
                program.header.slots, frontend_normalize=frontend_normalize, profile=profile,
                const_pool=pool, record=record, audit=audit)
        finally:
            if budget is not None:
                budget.region_identity = previous
        normalization_s = getattr(inner, "_planning_normalization_s", 0.0)
    else:
        started = time.monotonic()
        inner = (CostDag if frontend_normalize else DagBackend)(program.header.slots)
        lower(program, weights, inner, conv_schedule=conv_schedule)
        check_deadline()
        if frontend_normalize:
            normalization_started = time.monotonic()
            inner.finalize()
            normalization_s = time.monotonic()-normalization_started
        check_deadline()
        recorder, seconds = None, time.monotonic()-started
    if key is not None:
        # The recorded graph is read-only after lowering. Retain the statistics,
        # even if a subsequent Mock pass releases plaintext caches.
        inner._recorded_plan_stats = inner.stats()
        if budget.schedule == 'r14m2':
            from .dsl.ir import canonical
            from .regional_lowering import _key
            inner._planning_ast_key = _key(canonical(lowered))
        inner._constant_objects.clear()
        inner._constants.clear()
        _remember(budget.lowering_cache, key, (inner, recorder), len(inner.kind))
    return inner, recorder, max(0.0, seconds-normalization_s), normalization_s


def _bootable_nodes(inner, recorder) -> frozenset[int] | None:
    from .stage_plan import StageOrderError, labels

    try:
        stages = labels(inner, recorder)
    except StageOrderError:
        return None
    stage_ids = {stage: index for index, stage in enumerate(sorted({value for value in stages if value[0] >= 0}))}
    li = [stage_ids.get(stage, -1) for stage in stages]
    if any(li[arg] > li[nid] for nid, args in enumerate(inner.args) for arg in args):
        return None
    last = [-1] * len(inner.kind)
    for stage, inputs in zip(li, inner.args, strict=True):
        for arg in inputs:
            last[arg] = max(last[arg], stage)
    nodes = {nid for nid, (first, final) in enumerate(zip(li, last, strict=True)) if 0 <= first < final}
    nodes.update(value.nid for value in inner._outputs)
    nodes.update(inner.args[node][0] for node in tuple(nodes) if inner.kind[node] == 'neg')
    return frozenset(nodes)


def _choose_placement(inner, recorder, profile, full_search, budget, *, node_peaks=None,
                      boot_range_cap=None, atten_noise_weight=0.0, latency_model="profile", depth_placement=None):
    node_labels = None
    key = None
    lightweight = None
    if budget is not None and budget.reuse and node_peaks is None:
        from .cost import PROFILES, load_latency
        from .stage_plan import StageOrderError, labels
        model = PROFILES[profile]
        try:
            node_labels = labels(inner, recorder) if full_search else None
        except StageOrderError:
            # Let candidates() preserve its normal depth-dp fallback and record
            # the stage-order diagnostic.
            pass
        if not full_search or node_labels is not None:
            table = tuple((name, tuple(values)) for name, values in sorted(load_latency(profile).items()))
            config = tuple(sorted((name, tuple(value) if isinstance(value, list) else value)
                                  for name, value in levels(profile).items()))
            config = (*config, model.get("boot_normalization_levels", 1))
            if boot_range_cap is not None:
                config = (*config, ("boot_range_cap", boot_range_cap))
            if atten_noise_weight:
                config = (*config, ("atten_noise_weight", atten_noise_weight))
            ast = getattr(inner, '_planning_ast_key', None)
            if ast is not None:
                key = (profile, full_search, len(inner.kind), tuple(inner.counts.counts.values()), ast)
                lightweight = (inner, node_labels, config, table)
            else:
                key = (profile, full_search, config, table, tuple(inner.kind), tuple(inner.args),
                       tuple(value.nid for value in inner._outputs),
                       None if node_labels is None else tuple(node_labels))
            if latency_model != "profile":
                key = (*key, ("latency_model", latency_model))
        cached = budget.placement_cache.get(key) if key is not None else None
        if cached is not None and lightweight is not None:
            cached = cached if _placement_structure(cached[1][3]) == _placement_structure(lightweight) else None
        if cached is not None:
            budget.placement_cache.move_to_end(key)
            placement, variant, summary = cached[1][:3]
            budget.counts["placement_cache_hits"] += 1
            summary = deepcopy(summary)
            for entry in (summary or {}).values():
                for metric in ("seconds", "dp_s", "total_s", "prune_s", "node_steps",
                               "node_visits", "scans", "trials"):
                    if metric in entry:
                        entry[metric] = 0
            return _placement_copy(placement), variant, summary, 0.0, 0.0
        budget.counts["placement_cache_misses"] += 1
    check_deadline()
    started = time.monotonic()
    placement = _placement(inner, profile) if depth_placement is None else depth_placement
    check_deadline()
    dp_s = time.monotonic()-started
    variant, summary, candidates_s = "depth-dp", None, 0.0
    if full_search:
        from .stage_plan import candidates, model_for, select
        started = time.monotonic()
        found = candidates(inner, recorder, placement, model_for(profile, boot_range_cap=boot_range_cap,
                           atten_noise_weight=atten_noise_weight, latency_model=latency_model), node_labels=node_labels,
                           node_peaks=node_peaks)
        check_deadline()
        candidates_s = time.monotonic()-started
        variant = select(found)
        placement = found[variant]["placement"]
        summary = {name: {key: value for key, value in entry.items() if key != "placement"}
                   for name, entry in found.items() if not name.startswith("_")}
    elif levels(profile).get('scale_mode') in ('native', 's2c_v4', 's2c_ladder'):
        from .stage_plan import as_placement, model_for
        uses = {v: set(u) for v, u in placement.refreshed_uses.items()}
        placement = as_placement(inner, uses, model_for(profile, boot_range_cap=boot_range_cap,
                                 atten_noise_weight=atten_noise_weight, latency_model=latency_model), cuts=placement.cuts,
                                 max_depth=placement.max_depth, node_peaks=node_peaks)
    if key is not None and not any("error" in entry for entry in (summary or {}).values()):
        snapshot = _placement_copy(placement, readonly=True)
        if lightweight is not None:
            saved = (snapshot, variant, deepcopy(summary), lightweight)
        else:
            saved = (snapshot, variant, deepcopy(summary))
        _remember(budget.placement_cache, key, saved, len(inner.kind))
    return placement, variant, summary, dp_s, candidates_s


def _placement_copy(placement, *, readonly=False):
    sequence = tuple if readonly else list
    uses = {node: sequence(users) for node, users in placement.refreshed_uses.items()}
    latency = placement.node_latency.copy()
    if readonly:
        uses, latency = MappingProxyType(uses), MappingProxyType(latency)
    return replace(placement, cuts=sequence(placement.cuts), boot_nodes=sequence(placement.boot_nodes),
                   node_latency=latency, refreshed_uses=uses)


def _placement_structure(entry):
    inner, labels, config, table = entry
    return (tuple(inner.kind), tuple(inner.args), tuple(value.nid for value in inner._outputs),
            None if labels is None else tuple(labels), config, table)


def plan_program(program, weights, *, profile="qwen48", frontend_normalize=None, keep_recorder=False,
                 frozen_approximations=None, calibration_inputs=None, calibration_peaks=None,
                 boot_range_cap=None, atten_noise_weight=0.0, conv_schedule="standard",
                 boot_atten_mode="pow2", latency_model="profile", _record=None, _reuse_tape=True, _audit=False):
    """Plan from arranger's own lowering; returns (plan, finalized DAG, placement[, recorder]).

    ``depth-dp-plan`` keeps the depth-dp placement (E5a); ``program-plan`` (E5b) keeps the lowest predicted
    latency among depth-dp, depth-dp + pruning, stage-cut and stage-cut + pruning."""
    from .cost import PROFILES
    from .transformer_lower import uses_transformer
    if boot_atten_mode not in ('pow2', 'xavg_int', 'xavg_sens'):
        raise ValueError('Unknown Boot attenuation mode')
    if boot_atten_mode in ('xavg_int', 'xavg_sens') and PROFILES[profile].get('scale_mode') != 's2c_v4':
        raise ValueError('Integer Boot attenuation requires fixed S40 S2C')
    if boot_atten_mode == 'xavg_sens' and (calibration_inputs is None or program.header.placement != 'program-plan'):
        raise PlanError('Sensitivity attenuation requires calibration inputs and program-plan')
    if boot_range_cap is not None or atten_noise_weight != 0.0 or latency_model != "profile":
        from .stage_plan import model_for
        model_for(profile, boot_range_cap=boot_range_cap, atten_noise_weight=atten_noise_weight,
                  require_stage_cut=False, latency_model=latency_model)
    check_deadline()
    budget = current_search()
    started_plan = time.monotonic()
    previous_hits = budget.counts["region_hits"] if budget is not None else 0
    previous_misses = budget.counts["region_misses"] if budget is not None else 0
    if any(op.kind == "refresh" for op in program.ops):
        raise PlanError("depth-dp-plan programs must not contain refresh statements")
    if frontend_normalize is None:
        frontend_normalize = uses_transformer(program)
    need_tape = _reuse_tape and (calibration_inputs is not None or boot_atten_mode in ('xavg_int', 'xavg_sens'))
    aligned = _CallAlignedRecord(program.header.slots) if need_tape and _record is None else None
    if _record is None:
        inner, recorder, lower_s, normalization_s = _record_candidate(
            program, weights, profile, frontend_normalize, frozen_approximations, keep_recorder, budget,
            conv_schedule=conv_schedule, aligned_record=aligned, audit=_audit)
    else:
        inner, recorder, lower_s, normalization_s = _record(profile, frontend_normalize)
    shared_tape = (_extract_recorded_tape(aligned) if aligned is not None else
                   _record_calibration(program, weights, frozen_approximations, conv_schedule) if need_tape else None)
    del aligned
    if calibration_inputs is not None and calibration_peaks is not None:
        raise PlanError('Pass calibration inputs or calibration peaks, not both')
    node_peaks = calibration_peaks
    depth_placement = None
    if calibration_inputs is not None:
        observe = _bootable_nodes(inner, recorder) if _reuse_tape else None
        if observe is not None:
            depth_placement = _placement(inner, profile)
            observe |= frozenset(depth_placement.boot_nodes)
        node_peaks = collect_calibration_peaks(program, weights, calibration_inputs, recorder=recorder,
                                               inner=inner, frozen_approximations=frozen_approximations,
                                               conv_schedule=conv_schedule, observe_nodes=observe,
                                               recorded_tape=shared_tape)
    program_plan = program.header.placement == "program-plan"
    supported = PROFILES[profile].get("boot_normalization_levels", 1) == 0
    full_search = program_plan and supported and (budget is None or budget.full_search)
    choose_started = time.monotonic()
    placement, variant, summary, dp_s, candidates_s = _choose_placement(
        inner, recorder, profile, full_search, budget, node_peaks=node_peaks, boot_range_cap=boot_range_cap,
        atten_noise_weight=atten_noise_weight, latency_model=latency_model, depth_placement=depth_placement)
    choose_s = time.monotonic()-choose_started
    started = time.monotonic()
    node_periods = None
    if boot_atten_mode in ('xavg_int', 'xavg_sens'):
        node_periods = collect_static_periods(program, weights, recorder=recorder, inner=inner,
                                              frozen_approximations=frozen_approximations,
                                              conv_schedule=conv_schedule, recorded_tape=shared_tape)
        checks = {node: node_periods[node] for node in placement.boot_nodes if node_periods[node] > 1}
        if checks and calibration_inputs is not None:
            collect_calibration_peaks(program, weights, calibration_inputs, recorder=recorder, inner=inner,
                                      frozen_approximations=frozen_approximations, conv_schedule=conv_schedule,
                                      period_checks=checks, observe_nodes=frozenset() if _reuse_tape else None,
                                      recorded_tape=shared_tape)
    plan = express(inner, recorder, placement, profile=profile, node_peaks=node_peaks, boot_range_cap=boot_range_cap,
                   boot_atten_mode='xavg_int' if boot_atten_mode == 'xavg_sens' else boot_atten_mode,
                   node_periods=node_periods)
    if atten_noise_weight:
        plan['levels']['atten_noise_weight'] = atten_noise_weight
    placement = _merge(placement, plan, profile, inner=inner, latency_model=latency_model)
    if boot_atten_mode == 'xavg_sens':
        _apply_sensitivity_attenuation(
            program, weights, plan, inner, placement, calibration_inputs, frozen_approximations=frozen_approximations,
            conv_schedule=conv_schedule, profile=profile, node_peaks=node_peaks, boot_range_cap=boot_range_cap,
            atten_noise_weight=atten_noise_weight, latency_model=latency_model, recorded_tape=shared_tape)
    del shared_tape
    check_deadline()
    if program_plan and not supported:
        plan["search_mode"] = "depth-dp-profile-fallback"
        summary = {variant: dict(boots=placement.boots, latency_us=placement.latency_us, seconds=dp_s)}
    elif program_plan and not full_search:
        plan["search_mode"] = "depth-dp-only"
    plan.update(placement=variant, candidates=summary)
    plan["timing"] = dict(lower_s=lower_s, dp_s=dp_s, candidates_s=candidates_s, map_s=time.monotonic()-started)
    if budget is not None:
        plan["timing"]["normalization_s"] = normalization_s
        plan["timing"]["candidate_overhead_s"] = max(0.0, choose_s-dp_s-candidates_s)
        if budget.schedule == 'r14m2':
            estimate_s = time.monotonic() - started_plan
            budget.timing.setdefault("first_estimate_s", estimate_s)
            hits = budget.counts["region_hits"] - previous_hits
            if hits:
                budget.timing["adjacent_candidate_s"] = estimate_s
            # The existing estimate recorder sums timing values. Add only
            # measurements already made; verify_program records replay later.
            for key in ("cold_start_s", "first_estimate_s", "adjacent_candidate_s"):
                if key in budget.timing:
                    plan["timing"][key] = budget.timing[key]
            plan["timing"]["region_hits"] = hits
            plan["timing"]["region_misses"] = budget.counts["region_misses"] - previous_misses
    plan["source"] = "arranger.lower"
    if keep_recorder:
        return plan, inner, placement, recorder
    return plan, inner, placement


def estimate_depth_dag(program, weights, profile, frontend_normalize, budget):
    """With an active search, reuse exact compiler depth estimates across matching DAGs."""
    before_hits = budget.counts['statement_hits']
    before_misses = budget.counts['statement_misses']
    inner, _, lower_s, normalization_s = _record_candidate(
        program, weights, profile, frontend_normalize, None, False, budget, record=False)
    started = time.monotonic()
    placement, _, _, dp_s, _ = _choose_placement(inner, None, profile, False, budget)
    timing = dict(lower_s=lower_s, normalization_s=normalization_s, dp_s=dp_s,
                  candidate_overhead_s=max(0.0, time.monotonic()-started-dp_s))
    if budget.schedule == 'r14m2':
        timing.update(region_hits=budget.counts['statement_hits']-before_hits,
                      region_misses=budget.counts['statement_misses']-before_misses)
    return inner, placement, timing


def verify(run, slots, plan, *, profile="qwen48", const_pool=None) -> dict:
    """Replay one lowering under the plan policy on a CountBackend; returns the replayed counts."""
    from .cost import PROFILES
    inner = CountBackend(slots, boot_out_level=PROFILES[profile]["boot_out_level"], const_pool=const_pool)
    checkpoint = check_deadline if current_search() is not None else None
    active = RefreshBackend(inner, policy="plan", plan=plan, check_recording=checkpoint, **levels(profile))
    active.shared_state = const_pool
    started = time.monotonic()
    check_deadline()
    run(active)
    check_deadline()
    return _replay_report(active, inner, plan, started)


def _replay_report(active, inner, plan, started):
    stats = active.stats()
    result = dict(boots=stats["boots"], calls=stats["calls"], min_level=stats["min_level"],
                  apply_s=time.monotonic()-started, inner_boots=inner.stats()["counts"]["boot"])
    if result["boots"] != plan["boots"] or result["inner_boots"] != plan["boots"]:
        raise PlanError(f"Plan replay inserted {result['boots']} bootstraps, the plan has {plan['boots']}")
    if active.scale_mode in ('s2c_v4', 's2c_ladder'):
        result['boot_input_levels'] = active.planned_boot_input_levels
        result['boot_input_scales'] = active.planned_boot_input_scales
    return result


def _verify_package_and_calls(run, slots, plan, expected_calls, expected_outputs, *,
                              frontend_normalize, profile):
    from .cost import PROFILES
    from .incremental_cost import _DagConstantPool

    pool = _DagConstantPool(slots, None, need_neg_key=frontend_normalize)
    inner = CountBackend(slots, boot_out_level=PROFILES[profile]['boot_out_level'], const_pool=pool)
    checkpoint = check_deadline if current_search() is not None else None
    active = RefreshBackend(inner, policy='plan', plan=plan, check_recording=checkpoint, **levels(profile))
    dag = (CostDag if frontend_normalize else DagBackend)(slots, const_pool=pool)
    signature = getattr(expected_calls, 'signature', None)
    recorder_class = RefreshBackend if signature is None else _AuditedRecorder
    recorder = recorder_class(dag, policy='record', check_recording=checkpoint, **levels(profile))
    started = time.monotonic()
    check_deadline()
    try:
        run(_PairedBackend(recorder, active, const_pool=pool))
    except BackendError as exc:
        raise PlanError(f"The package's call sequence differs from arranger's lowering: {exc}") from exc
    check_deadline()
    if recorder.calls != expected_calls or recorder.output_nodes != expected_outputs:
        raise PlanError("The package's call sequence differs from arranger's lowering")
    if signature is not None and recorder.calls.signature != signature:
        raise PlanError("The package's call sequence differs from arranger's lowering (operation or constant)")
    return _replay_report(active, inner, plan, started)


def verify_program(program, weights, plan, *, profile="qwen48") -> dict:
    from .lower import lower
    from .regional_lowering import TaskConstantPool

    budget = current_search()
    pool = None
    if budget is not None and budget.schedule == 'r14m2' and budget.reuse:
        pool = TaskConstantPool.for_task(budget, program.header.slots, immutable_weight_key(weights))
    replay = verify(lambda active: lower(program, weights, active), program.header.slots, plan,
                    profile=profile, const_pool=pool)
    if budget is not None and budget.schedule == 'r14m2':
        budget.timing["independent_replay_s"] = replay["apply_s"]
        plan.get("timing", {})["independent_replay_s"] = replay["apply_s"]
    return replay


@dataclass(frozen=True)
class CallTape:
    """Optional diagnostic input. Calls carry operand references to earlier calls."""

    identity: tuple
    calls: tuple
    outputs: tuple
    counts: tuple


def call_tape_identity(program, weights, profile):
    from .dsl.ir import canonical
    from .regional_lowering import _key

    return _key(canonical(program)), immutable_weight_key(weights), program.header.slots, profile


def verify_from_call_tape(program, weights, plan, tape, *, profile='qwen48'):
    """Reject an inconsistent diagnostic tape. Commit and export use verify_program."""
    identity = call_tape_identity(program, weights, profile)
    if tape.identity != identity or identity[1] is None or plan['levels'] != levels(profile):
        raise PlanError('Call tape identity or level profile differs')
    if len(tape.calls) != plan['calls'] or any(row[0] != i for i, row in enumerate(tape.calls)):
        raise PlanError('Call tape numbers must be contiguous and cover the plan')

    substitutions = {}
    for seq, position, node in plan['substitutions']:
        placements = substitutions.setdefault(seq, {})
        if position in placements or not 0 <= seq < len(tape.calls):
            raise PlanError('Call tape has an invalid Boot consumption edge')
        placements[position] = node
    outputs = dict(plan['outputs'])
    if len(outputs) != len(plan['outputs']) or any(not 0 <= pos < len(tape.outputs) for pos in outputs):
        raise PlanError('Call tape has an invalid Boot output edge')
    dead = set()
    for lo, hi in plan['dead']:
        if not 0 <= lo < hi <= len(tape.calls):
            raise PlanError('Call tape has an invalid dead call range')
        dead.update(range(lo, hi))

    inner = CountBackend(program.header.slots, boot_out_level=levels(profile)['boot_out_level'])
    native = []
    active = RefreshBackend(inner, policy='plan', plan=plan, on_planned_boot=native.append, **levels(profile))
    values = []
    covered = set()

    def value_of(operand, position, seq, boots):
        kind, payload = operand
        if kind == 'plain' and position not in boots:
            if not isinstance(payload, (tuple, float, int)):
                raise PlanError('Call tape plaintext must be immutable')
            return active.const(payload) if isinstance(payload, tuple) else payload
        if kind != 'cipher' or type(payload) is not int or not 0 <= payload < seq:
            raise PlanError('Call tape has an invalid operand or Boot consumption edge')
        if payload in dead and seq not in dead:
            raise PlanError('Call tape reads a dead value at a live call')
        if position in boots:
            if tape.calls[payload][4] != boots[position] or seq in dead:
                raise PlanError('Call tape Boot source or consumer differs')
            covered.add(boots[position])
        return values[payload]

    try:
        for seq, kind, operands, parameter, _ in tape.calls:
            if seq % 1024 == 0:
                check_deadline()
            boots = substitutions.get(seq, {})
            if any(not 0 <= position < len(operands) for position in boots):
                raise PlanError('Call tape has an invalid Boot consumption edge')
            inputs = [value_of(item, pos, seq, boots) for pos, item in enumerate(operands)]
            if kind == 'input' and not inputs:
                value = active.input(parameter)
            elif kind in _BINARY and len(inputs) == 2:
                value = _BINARY[kind](*inputs)
            elif kind == 'rot' and len(inputs) == 1 and parameter % active.slots:
                value = inputs[0].rotate(parameter)
            elif kind == 'neg' and len(inputs) == 1:
                value = -inputs[0]
            else:
                raise PlanError('Call tape contains an invalid arithmetic call')
            if active.call_count != seq+1:
                raise PlanError('Call tape changed replay call numbering')
            values.append(value)
        active.output([value_of(('cipher', seq), position, len(tape.calls), outputs)
                       for position, seq in enumerate(tape.outputs)])
    except BackendError as exc:
        raise PlanError(f'Call tape level or reachability check failed: {exc}') from exc
    if len(native) != plan['boots'] or len(native) != len(set(native)) or set(native) != covered:
        raise PlanError('Call tape Boot reuse or coverage differs')
    stats = inner.stats()
    actual = (active.stats()['boots'], stats['counts']['boot'], stats['ops_total'],
              tuple(stats['rot_steps']), stats['distinct_consts'])
    if actual != tape.counts:
        raise PlanError('Call tape replay counts differ')
    return dict(zip(('boots', 'inner_boots', 'ops_total', 'rot_steps', 'distinct_consts'), actual))


class _Package:
    """Import an exported package in this process for one planning pass, then forget its modules."""

    def __init__(self, package):
        self.package = Path(package)
        self.name = json.loads((self.package/"config/model.json").read_text())["name"]

    def __enter__(self):
        sys.path.insert(0, str(self.package))
        self.runtime = importlib.import_module(self.name+".runtime")
        self.weights_module = importlib.import_module(self.name+".weights")
        return self

    def __exit__(self, *exc):
        sys.path.remove(str(self.package))
        for key in [key for key in sys.modules if key == self.name or key.startswith(self.name+".")]:
            del sys.modules[key]


def plan_package(package, weights_path, program, *, profile="qwen48", weights=None,
                 frozen_approximations=None, calibration_inputs=None, boot_range_cap=None,
                 atten_noise_weight=0.0, conv_schedule="standard", boot_atten_mode="pow2",
                 latency_model="profile") -> dict:
    """The exported package's plan, verified by replaying the package's own forward.

    depth-dp-plan plans on the package's forward directly (E5a). program-plan needs statement labels, which
    Arranger's lowering supplies: it plans there and requires the package to make the identical call sequence."""
    from .transformer_lower import uses_transformer
    if boot_atten_mode not in ('pow2', 'xavg_int', 'xavg_sens'):
        raise ValueError('Unknown Boot attenuation mode')
    if program.header.placement != 'program-plan' and boot_atten_mode != 'pow2':
        raise PlanError('Integer Boot attenuation requires program-plan')
    if any(op.kind == "refresh" for op in program.ops):
        raise PlanError("depth-dp-plan programs must not contain refresh statements")
    if program.header.placement == "program-plan":
        plan, inner, _, recorder = plan_program(program, weights, profile=profile, keep_recorder=True,
                                                frozen_approximations=frozen_approximations,
                                                calibration_inputs=calibration_inputs,
                                                boot_range_cap=boot_range_cap,
                                                atten_noise_weight=atten_noise_weight,
                                                conv_schedule=conv_schedule, boot_atten_mode=boot_atten_mode,
                                                latency_model=latency_model, _audit=True)
        calls, outputs = recorder.calls, recorder.output_nodes
        del inner, recorder
        with _Package(package) as loaded:
            package_weights = loaded.weights_module.load(weights_path)

            def run(active):
                loaded.runtime.invoke(active.inner, package_weights, active=active)

            plan["source"] = "arranger.lower; package call sequence identical"
            plan["replay"] = _verify_package_and_calls(
                run, program.header.slots, plan, calls, outputs,
                frontend_normalize=uses_transformer(program), profile=profile)
        return plan
    if latency_model != "profile":
        from .stage_plan import model_for
        model_for(profile, require_stage_cut=False, latency_model=latency_model)
    with _Package(package) as loaded:
        weights = loaded.weights_module.load(weights_path)

        def run(active):
            loaded.runtime.invoke(active.inner, weights, active=active)

        inner, recorder, lower_s = record_dag(run, program.header.slots,
                                              frontend_normalize=uses_transformer(program), profile=profile)
        started = time.monotonic()
        placement = _placement(inner, profile)
        dp_s = time.monotonic()-started
        started = time.monotonic()
        plan = express(inner, recorder, placement, profile=profile)
        _merge(placement, plan, profile, inner=inner, latency_model=latency_model)
        plan["timing"] = dict(lower_s=lower_s, dp_s=dp_s, map_s=time.monotonic()-started)
        plan["source"] = "package.runtime.invoke"
        del inner, recorder
        plan["replay"] = verify(run, program.header.slots, plan, profile=profile)
    return plan

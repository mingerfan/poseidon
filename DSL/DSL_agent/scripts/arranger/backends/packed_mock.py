"""Opt-in packed Mock execution with fewer copies of private arrays."""

import math
from weakref import WeakValueDictionary

import numpy as np

from .base import BackendError, _Cipher, _Plain
from .mock import MockBackend, MockExpr


_ARITHMETIC = {'add': np.add, 'sub': np.subtract, 'mul_cc': np.multiply, 'mul_cp': np.multiply}
_EMPTY_COL = np.empty((1, 0), dtype=np.float64)
_EMPTY_COL.flags.writeable = False


class PackedMockBackend(MockBackend):
    def __init__(self, slots, batch, **kwargs):
        if batch is None:
            raise BackendError("packed Mock requires a positive batch size")
        super().__init__(slots, batch, **kwargs)

    def _owned_expr(self, data, *, is_input=False):
        # The caller provides private float64 data that already passed validation.
        data.flags.writeable = False
        value = MockExpr.__new__(MockExpr)
        _Cipher.__init__(value, self, is_input=is_input)
        value.value = data
        return value

    def _make_input(self, index):
        if self._bound is None or index >= len(self._bound):
            raise BackendError("Bind an input vector before requesting its index")
        # bind() has already copied and validated this input. Backend.input()
        # issues each index once, so transfer it out of the private bind list.
        value = self._record_node(self._owned_expr(self._bound[index], is_input=True))
        self._bound[index] = None
        return value

    def _apply(self, kind, left, right=None, *, step=None):
        def data(value):
            return value.data if isinstance(value, _Plain) else value.value

        try:
            with np.errstate(over="raise", invalid="raise"):
                x = data(left)
                y = data(right) if right is not None else None
                # Objects with custom NumPy dispatch can return caller-owned
                # arrays. Keep the defensive copy on that path.
                if (type(x) is not np.ndarray or x.dtype != np.float64
                        or (y is not None and (type(y) is not np.ndarray or y.dtype != np.float64))):
                    return super()._apply(kind, left, right, step=step)
                if kind == "add":
                    out = x + y
                elif kind == "sub":
                    out = x - y
                elif kind in ("mul_cc", "mul_cp"):
                    out = x * y
                elif kind == "neg":
                    out = -x
                elif kind == "rot":
                    out = np.roll(x, -step, axis=-1)
                elif kind == "boot":
                    out = x.copy()
                else:
                    raise BackendError(f"Unknown operation {kind}")
                expected_shape = (self.batch, self.slots)
                if out.dtype != np.float64 or out.shape != expected_shape or not out.flags.owndata:
                    return self._record_node(MockExpr(self, out))
                if not np.isfinite(out).all():
                    raise BackendError(f"Expected a finite array of shape {expected_shape}")
                return self._record_node(self._owned_expr(out))
        except FloatingPointError as exc:
            raise BackendError("Mock arithmetic produced a nonfinite value") from exc



class _CompactSlots:
    __slots__ = ()

    @property
    def shape(self):
        return len(self.fill), self.slots

    @property
    def ndim(self):
        return 2

    @property
    def dtype(self):
        return self.fill.dtype

    def __array__(self, dtype=None, copy=None):
        result = self.view(0, self.slots)
        if dtype is not None and result.dtype != dtype:
            result = result.astype(dtype)
        if copy:
            result = result.copy()
        result.flags.writeable = False
        return result

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2 and item[0] is Ellipsis and isinstance(item[1], slice):
            lo, hi, step = item[1].indices(self.slots)
            if step == 1:
                return self.view(lo, hi)
        return np.asarray(self)[item]


class WindowedSlotArray(_CompactSlots):
    """A float64 vector batch with an exactly constant middle interval."""

    __slots__ = ('slots', 'head', 'fill', 'tail', 'zero_fill')

    def __init__(self, slots, head, fill, tail):
        self.slots = slots
        self.head = head if head.size else _EMPTY_COL
        self.fill = fill
        self.tail = tail if tail.size else _EMPTY_COL
        self.zero_fill = bool(np.count_nonzero(fill) == 0)
        for part in (self.head, fill, self.tail):
            part.flags.writeable = False

    @classmethod
    def compress(cls, data):
        slots = data.shape[-1]
        mid = slots // 2
        fill = data[:, mid:mid+1]
        bits = data.view(np.uint64)
        different = np.any(bits != fill.view(np.uint64), axis=0)
        left = np.flatnonzero(different[:mid])
        right = np.flatnonzero(different[mid:])
        head = int(left[-1])+1 if left.size else 0
        tail = slots-mid-int(right[0]) if right.size else 0
        if head+tail >= mid:
            return data
        return cls(slots, data[:, :head].copy() if head else _EMPTY_COL, fill.copy(),
                   data[:, slots-tail:].copy() if tail else _EMPTY_COL)

    @property
    def nbytes(self):
        return self.head.nbytes + self.fill.nbytes + self.tail.nbytes

    def view(self, start, end):
        end = max(start, end)
        left = self.head.shape[1]
        right = self.slots-self.tail.shape[1]
        if end <= left:
            return self.head[:, start:end]
        if start >= right:
            return self.tail[:, start-right:end-right]
        if start >= left and end <= right:
            return np.broadcast_to(self.fill, (len(self.fill), end-start))
        out = np.empty((len(self.fill), end-start), dtype=np.float64)
        out[...] = self.fill
        if start < left:
            out[:, :left-start] = self.head[:, start:]
        if end > right:
            out[:, right-start:] = self.tail[:, :end-right]
        return out

    def map(self, function):
        return WindowedSlotArray(self.slots, function(self.head) if self.head.size else _EMPTY_COL,
                                 function(self.fill), function(self.tail) if self.tail.size else _EMPTY_COL)

    def apply(self, other, function):
        head = max(self.head.shape[1], other.head.shape[1])
        tail = max(self.tail.shape[1], other.tail.shape[1])
        if not (head or tail):
            return WindowedSlotArray(self.slots, _EMPTY_COL, function(self.fill, other.fill), _EMPTY_COL)
        if head+tail >= self.slots//2:
            return function(np.asarray(self), np.asarray(other))
        return WindowedSlotArray(
            self.slots, function(self.view(0, head), other.view(0, head)) if head else _EMPTY_COL,
            function(self.fill, other.fill),
            function(self.view(self.slots-tail, self.slots),
                     other.view(self.slots-tail, self.slots)) if tail else _EMPTY_COL)

    def rotated(self, step):
        slots = self.slots
        step %= slots
        width = self.head.shape[1] + self.tail.shape[1]
        if not width or not step:
            return self
        if (not self.tail.size and not width & (width-1) and
                2*width < slots and step == slots-width):
            return RepeatedSlotArray(slots, self.head, 1, width, self.fill)
        start = (slots-self.tail.shape[1]-step) % slots
        end = start + width
        if end > slots:
            head, tail = end-slots, slots-start
        elif end <= slots//2:
            head, tail = end, 0
        else:
            head, tail = 0, slots-start
        if head+tail >= slots//2:
            return _dense_rotate(np.asarray(self), step)

        return WindowedSlotArray(slots, self._rotated_part(0, head, step), self.fill,
                                 self._rotated_part(slots-tail, slots, step))

    def _rotated_part(self, lo, hi, step):
        if lo == hi:
            return _EMPTY_COL
        origin = (lo+step) % self.slots
        last = origin+hi-lo
        if last <= self.slots:
            return self.view(origin, last).copy()
        return np.concatenate((self.view(origin, self.slots), self.view(0, last-self.slots)), axis=1)


class RepeatedSlotArray(_CompactSlots):
    """A cyclic interval of repeated copies of one float64 tile."""

    __slots__ = ('slots', 'tile', 'count', 'offset', 'fill')

    def __init__(self, slots, tile, count, offset, fill):
        period = tile.shape[1]
        if not period or slots % period or not 1 <= count <= slots // period:
            raise ValueError('Invalid repeated slot geometry')
        self.slots, self.tile, self.count, self.fill = slots, tile, count, fill
        self.offset = offset % slots
        tile.flags.writeable = fill.flags.writeable = False

    @property
    def width(self):
        return self.tile.shape[1]*self.count

    def view(self, start, end):
        period = self.tile.shape[1]
        first = (start-self.offset) % self.slots
        size = end-start
        if self.width == self.slots and first == 0 and size % period == 0:
            return np.tile(self.tile, (1, size // period))
        if first+size <= self.width and first % period+size <= period:
            return self.tile[:, first % period:first % period+size]
        index = first + np.arange(size)
        values = self.tile[:, index % period]
        if self.width != self.slots:
            values[:, index % self.slots >= self.width] = self.fill
        return values

    def rotated(self, step):
        if self.width == self.slots:
            step = (step-self.offset) % self.tile.shape[1]
            tile = _dense_rotate(self.tile, step) if step else self.tile
            return RepeatedSlotArray(self.slots, tile, self.count, 0, self.fill)
        return RepeatedSlotArray(self.slots, self.tile, self.count, self.offset-step, self.fill)

    def map(self, function):
        tile = function(self.tile)
        fill = self.fill if self.width == self.slots else function(self.fill)
        return RepeatedSlotArray(self.slots, tile, self.count, self.offset, fill)

    def doubled_with(self, other):
        if self.count != other.count or self.tile.shape != other.tile.shape:
            return None
        width = self.width
        if 2*width > self.slots or (other.offset-self.offset) % self.slots != width:
            return None
        if not (_same_bits(self.tile, other.tile) and _same_bits(self.fill, other.fill)):
            return None
        tile = self.tile + self.fill
        if 2*width == self.slots and tile.shape[1] == 1:
            return WindowedSlotArray(self.slots, _EMPTY_COL, tile, _EMPTY_COL)
        repeated = RepeatedSlotArray(self.slots, tile, 2*self.count, self.offset,
                                     self.fill+self.fill)
        return repeated.rotated(0) if repeated.width == self.slots else repeated


def _same_bits(left, right):
    return left is right or np.array_equal(left.view(np.uint64), right.view(np.uint64))


def _dense_rotate(data, step):
    out = np.empty_like(data)
    out[..., :-step] = data[..., step:]
    out[..., -step:] = data[..., :step]
    return out


def _nested_arrays(data):
    if isinstance(data, np.ndarray):
        yield data
    elif isinstance(data, (tuple, list)):
        for part in data:
            yield from _nested_arrays(part)


class MockSharedState:
    """Bounded task-local data whose content is independent of the approximation."""

    KEYS = frozenset(('linear.diagonal', 'linear.bias', 'linear.mask', 'transformer.tall',
                      'transformer.tall_bias', 'transformer.norm_weight', 'transformer.norm_bias',
                      'transformer.gather', 'transformer.plain', 'multi.diagonal', 'multi.mask',
                      'multi.bias'))

    def __init__(self, budget, weight_key, layout):
        self.budget, self.identity = budget, (weight_key, layout)
        self.cache = budget.mock_cache
        self.reusable = weight_key is not None
        self.stable_vectors = WeakValueDictionary()

    def value(self, group, key, factory, size, *, owners=()):
        key = self.identity, group, key
        if self.reusable and key in self.cache:
            self.cache.move_to_end(key)
            self.budget.counts[f'mock_{group}_hits'] += 1
            return self.cache[key][1][0]
        value = factory()
        if self.reusable:
            self.budget.counts[f'mock_{group}_misses'] += 1
            self.budget.cache_store('mock', {key: (size(value), (value, owners))})
        return value

    def kernel(self, key, factory, owners):
        if key[0] not in self.KEYS or any(isinstance(owner, np.ndarray) and owner.flags.writeable
                                         for owner in owners):
            return factory()
        def register(data):
            arrays = {id(array): array for array in _nested_arrays(data)}
            for identity, array in arrays.items():
                if not array.flags.writeable:
                    self.stable_vectors[identity] = array
            return sum(array.nbytes for array in arrays.values()) + 256

        value = self.value('kernel', key, factory, register, owners=owners)
        # A later batch has its own identity lookup for the shared payloads.
        if not isinstance(value, np.ndarray) or self.stable_vectors.get(id(value)) is not value:
            register(value)
        return value


class WindowedPackedMockBackend(PackedMockBackend):
    """Opt-in compact evaluator with the original dense fallback and error class."""

    _windowed_exact = True

    def __init__(self, slots, batch, *, shared_state):
        super().__init__(slots, batch)
        self.shared_state = shared_state
        self._plain_id = 0
        self._scalars = {}
        self._const_by_id = {}

    def _owned_expr(self, data, *, is_input=False):
        if isinstance(data, _CompactSlots):
            value = MockExpr.__new__(MockExpr)
            _Cipher.__init__(value, self, is_input=is_input)
            value.value = data
            return value
        return super()._owned_expr(data, is_input=is_input)

    def bind(self, inputs):
        if not isinstance(inputs, list):
            raise BackendError('bind requires a list of slot vectors')
        buffers = []
        for value in inputs:
            if (type(value) is np.ndarray and value.dtype == np.float64 and not value.flags.writeable
                    and value.shape == (self.batch, self.slots) and np.isfinite(value).all()):
                data = value
            else:
                data = self._value(value)
            buffers.append(WindowedSlotArray.compress(data))
        self._bound = buffers

    def const(self, vector):
        from .base import _vector

        stable = self.shared_state.stable_vectors.get(id(vector)) is vector
        if stable:
            previous = self._const_by_id.get(id(vector))
            if previous is not None and previous[0] is vector:
                return previous[1]
        data = np.asarray(vector)
        if data.shape == (1,) and data.dtype.kind in 'iuf' and np.isfinite(data[0]):
            return self._scalar(float(data[0]))

        def pack():
            if type(vector) is np.ndarray and vector.dtype == np.float64 and not vector.flags.writeable:
                safe = vector
                if safe.shape != (self.slots,) or not np.isfinite(safe).all():
                    safe = _vector(vector, self.slots, broadcast=True)
            else:
                safe = _vector(vector, self.slots, broadcast=True)
            return WindowedSlotArray.compress(safe.reshape(1, -1))

        if stable:
            compact = self.shared_state.value('const', id(vector), pack, lambda value: value.nbytes+128, owners=(vector,))
            plain = self._plain(compact)
            self._const_by_id[id(vector)] = (vector, plain)
            return plain
        return self._plain(pack())

    def _scalar(self, scalar):
        key = scalar if scalar or math.copysign(1., scalar) > 0 else '-0.0'
        if key not in self._scalars:
            value = WindowedSlotArray(self.slots, _EMPTY_COL, np.array([[scalar]]), _EMPTY_COL)
            self._scalars[key] = self._plain(value)
        return self._scalars[key]

    def _operand(self, value):
        if type(value) in (int, float):
            try:
                scalar = float(value)
            except OverflowError as exc:
                raise BackendError('Expected a finite numeric vector') from exc
            if math.isfinite(scalar):
                return self._scalar(scalar)
        return super()._operand(value)

    def _plain(self, value):
        name = f'k{self._plain_id}'
        self._plain_id += 1
        return _Plain(self, value, name)

    def release_batch(self):
        self._const_by_id.clear()
        self._scalars.clear()
        super().release_batch()

    def _apply(self, kind, left, right=None, *, step=None):
        x = left.data if isinstance(left, _Plain) else left.value
        if right is None:
            if kind == 'neg':
                out = x.map(np.negative) if isinstance(x, _CompactSlots) else -x
            elif kind == 'rot':
                out = x.rotated(step) if isinstance(x, _CompactSlots) else _dense_rotate(x, step)
            elif kind == 'boot':
                out = x.map(np.copy) if isinstance(x, _CompactSlots) else x.copy()
            else:
                raise BackendError(f'Unknown operation {kind}')
        else:
            y = right.data if isinstance(right, _Plain) else right.value
            out = self._apply_binary(kind, x, y)
        return self._record_node(self._owned_expr(out))

    def _apply_binary(self, kind, x, y):
        arithmetic = _ARITHMETIC[kind]
        if kind == 'mul_cp' and isinstance(y, WindowedSlotArray) and y.zero_fill:
            head, tail = y.head.shape[1], y.tail.shape[1]
            if head+tail < self.slots//2:
                if isinstance(x, _CompactSlots):
                    out_head = x.view(0, head)*y.head if head else _EMPTY_COL
                    out_tail = x.view(self.slots-tail, self.slots)*y.tail if tail else _EMPTY_COL
                else:
                    out_head = x[:, :head]*y.head if head else _EMPTY_COL
                    out_tail = x[:, -tail:]*y.tail if tail else _EMPTY_COL
                return WindowedSlotArray(self.slots, out_head, np.zeros((self.batch, 1)), out_tail)
        if isinstance(x, WindowedSlotArray) and isinstance(y, WindowedSlotArray):
            return x.apply(y, arithmetic)
        if kind == 'add' and isinstance(y, RepeatedSlotArray):
            if isinstance(x, WindowedSlotArray) and x.head.shape[1] == y.width and not x.tail.size:
                x = RepeatedSlotArray(self.slots, x.head, 1, 0, x.fill)
            if isinstance(x, RepeatedSlotArray):
                doubled = x.doubled_with(y)
                if doubled is not None:
                    return doubled
        if arithmetic is np.multiply:
            if isinstance(x, WindowedSlotArray):
                x, y = y, x
            if isinstance(y, WindowedSlotArray) and y.zero_fill:
                head, tail = y.head.shape[1], y.tail.shape[1]
                if head+tail < self.slots//2:
                    return WindowedSlotArray(
                        self.slots, x[..., :head]*y.head if head else _EMPTY_COL,
                        np.zeros((self.batch, 1)),
                        x[..., -tail:]*y.tail if tail else _EMPTY_COL)
        return arithmetic(_operand_array(x), _operand_array(y))

    def apply_exact(self, value, fn, *, prefix=None):
        from ..kernels.approx import function

        if not isinstance(value, MockExpr) or value.backend is not self:
            raise BackendError('Exact activation requires a local Mock ciphertext')
        array = value.value
        if prefix is not None and prefix < self.slots//2:
            head = function(fn, array[..., :prefix])
            return self._owned_expr(WindowedSlotArray(
                self.slots, head, np.zeros((self.batch, 1)), _EMPTY_COL))
        if prefix is not None:
            out = np.zeros((self.batch, self.slots))
            out[..., :prefix] = function(fn, array[..., :prefix])
            return self._owned_expr(out)
        if isinstance(array, _CompactSlots):
            return self._owned_expr(array.map(lambda data: function(fn, data)))
        return self._owned_expr(function(fn, array))


def _operand_array(value):
    if isinstance(value, WindowedSlotArray) and not (value.head.size or value.tail.size):
        return value.fill
    return np.asarray(value)

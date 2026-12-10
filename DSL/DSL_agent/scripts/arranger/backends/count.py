"""Operation counts and per-value depth/level bookkeeping."""

from math import copysign

import numpy as np

from .base import Backend, BackendError, LevelError, _Cipher, _Counters, _Plain


class CountExpr(_Cipher):
    __slots__ = ('depth', 'total_depth', 'level')

    def __init__(self, backend, depth=0, total_depth=0, level=None, *, is_input=False):
        super().__init__(backend, is_input=is_input)
        self.depth, self.total_depth, self.level = depth, total_depth, level


class CountBackend(Backend):
    _keep_const_data = False

    def __init__(self, slots, input_level=None, boot_out_level=None, *, const_pool=None):
        super().__init__(slots)
        for value in (input_level, boot_out_level):
            if value is not None and (type(value) is not int or value < 0):
                raise BackendError("Levels must be nonnegative integers or None")
        self.input_level, self.boot_out_level = input_level, boot_out_level
        self.const_pool = const_pool
        self._const_by_id = self._constant_objects
        self._scalar_plains = {}
        self._counter = _Counters()
        self._max_depth = self._max_total_depth = 0
        self._min_level = None

    def const(self, vec):
        if self.const_pool is not None:
            readonly = type(vec) is np.ndarray and not vec.flags.writeable
            if readonly:
                previous = self._const_by_id.get(id(vec))
                if previous is not None and previous[0] is vec:
                    return previous[1]
            item = self.const_pool.intern(vec)
            if item is not None:
                result = self._pooled_plain(item)
                if readonly:
                    self._const_by_id[id(vec)] = (vec, result)
                return result
        return super().const(vec)

    def _pooled_plain(self, item):
        result = self._constants.get(item.plain_key)
        if result is None:
            result = self._constants[item.plain_key] = _Plain(self, None, f'k{len(self._constants)}')
        return result

    def _operand(self, value):
        if type(value) in (int, float):
            if not self._constants:
                self._scalar_plains.clear()
            key = value if value or copysign(1.0, value) > 0 else '-0.0'
            plain = self._scalar_plains.get(key)
            if plain is None:
                plain = self._scalar_plains[key] = self.const([value])
            return plain
        return super()._operand(value)

    def _track(self, value):
        self._max_depth = max(self._max_depth, value.depth)
        self._max_total_depth = max(self._max_total_depth, value.total_depth)
        if value.level is not None:
            self._min_level = value.level if self._min_level is None else min(self._min_level, value.level)
        return value

    def _make_input(self, index):
        return self._track(CountExpr(self, level=self.input_level, is_input=True))

    def _apply(self, kind, left, right=None, *, step=None):
        first, other = (left, right) if isinstance(left, _Cipher) else (right, left)
        depth, total_depth = first.depth, first.total_depth
        level = None if self.input_level is None else first.level
        if isinstance(other, _Cipher):
            depth = max(depth, other.depth)
            total_depth = max(total_depth, other.total_depth)
            if level is not None:
                level = min(level, other.level)
        if kind in ("mul_cc", "mul_cp"):
            depth += 1
            total_depth += 1
            if level is not None:
                level -= 1
        elif kind == "boot":
            if self.boot_out_level is None:
                raise BackendError("bootstrap requires boot_out_level")
            depth = 0
            level = self.boot_out_level if self.input_level is not None else None
        if level is not None and level < 0:
            raise LevelError(self._counter.total, "Ciphertext level would be negative")
        self._counter.record(kind, step)
        return self._track(CountExpr(self, depth, total_depth, level))

    def stats(self):
        result = self._counter.stats(len(self._constants))
        result.update(rot_steps=sorted(self._counter.rot_steps), max_depth=self._max_depth,
                      max_total_depth=self._max_total_depth, min_level=self._min_level,
                      outputs=0 if self._outputs is None else len(self._outputs))
        return result

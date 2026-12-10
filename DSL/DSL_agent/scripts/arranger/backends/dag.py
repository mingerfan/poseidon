"""Arithmetic DAG with PT-DSL source ownership and CountBackend statistics."""

from .base import Backend, BackendError, _Cipher, _Counters, _Plain


class DagExpr(_Cipher):
    __slots__ = ('nid',)

    def __init__(self, backend, nid, *, is_input=False):
        super().__init__(backend, is_input=is_input)
        self.nid = nid


class DagBackend(Backend):
    _keep_const_data = False

    def __init__(self, slots, *, const_pool=None):
        super().__init__(slots)
        self.const_pool = self.shared_state = const_pool
        self.kind: list[str] = []
        self.args: list[tuple[int, ...]] = []
        self.prog_op: list[int | None] = []
        self.counts = _Counters()
        self._depth = []
        self._total_depth = []

    def const(self, vec):
        if self.const_pool is not None:
            item = self.const_pool.intern(vec)
            if item is not None:
                return self._pooled_plain(item)
        return super().const(vec)

    def _pooled_plain(self, item):
        named = self._constants.get(item.plain_key)
        if named is None:
            named = self._constants[item.plain_key] = _Plain(self, None, f'k{len(self._constants)}')
        return _Plain(self, item.vector, named.name, pool_item=item)

    def replay_compact_trace(self, recorder, trace, inputs, const_pool):
        from ..regional_lowering import ADD, CONST, MUL, NEG, ROT, STAGE, SUB
        from ..search_budget import check_deadline
        from .refresh import RValue

        values = [value.value for value in inputs]
        collect = not getattr(recorder, '_depth_only', False)
        for index, code in enumerate(trace.op_codes):
            if index % 1024 == 0:
                check_deadline()
            a = trace.left_val[index]
            if code == CONST:
                values.append(self._pooled_plain(const_pool[a]))
                continue
            if code == STAGE:
                recorder.stage(trace.stages[a])
                values.append(None)
                continue

            left = values[a] if trace.left_kind[index] else self._operand(trace.scalars[a])
            b = trace.right_val[index]
            if code in (ROT, NEG):
                result = self._apply('rot' if code == ROT else 'neg', left, step=b if code == ROT else None)
                operands = (left.nid,)
            else:
                right = values[b] if trace.right_kind[index] else self._operand(trace.scalars[b])
                left_plain, right_plain = isinstance(left, _Plain), isinstance(right, _Plain)
                operands = (None if left_plain else left.nid, None if right_plain else right.nid)
                if code != SUB and left_plain:
                    left, right = right, left
                kind = ('mul_cp' if left_plain or right_plain else 'mul_cc') if code == MUL else (
                    'add' if code == ADD else 'sub')
                result = self._apply(kind, left, right)
            if collect:
                recorder.calls.append((operands, result.nid, ()))
                recorder._seq += 1
            values.append(result)

        is_list, result_slots, layout = trace.output
        wrapped = dict(enumerate(inputs))
        result = []
        for is_ref, slot in result_slots:
            if not is_ref:
                raise BackendError('Cached output is not a ciphertext')
            if slot not in wrapped:
                wrapped[slot] = RValue(recorder, values[slot], None)
            result.append(wrapped[slot])
        return (result if is_list else result[0]), layout

    def _append(self, kind, args, *, is_input=False):
        nid = len(self.kind)
        depth = max((self._depth[arg] for arg in args), default=0)
        total_depth = max((self._total_depth[arg] for arg in args), default=0)
        if kind in ('mul_cc', 'mul_cp'):
            depth += 1
            total_depth += 1
        elif kind == 'boot':
            depth = 0
        self.kind.append(kind)
        self.args.append(args)
        self.prog_op.append(self.op_context)
        self._depth.append(depth)
        self._total_depth.append(total_depth)
        return DagExpr(self, nid, is_input=is_input)

    def _make_input(self, index):
        return self._append('input', (), is_input=True)

    def _apply(self, kind, left, right=None, *, step=None):
        args = tuple(value.nid for value in (left, right) if isinstance(value, _Cipher))
        self.counts.record(kind, step)
        return self._append(kind, args)

    def stats(self):
        result = self.counts.stats(len(self._constants))
        result.update(rot_steps=sorted(self.counts.rot_steps), max_depth=max(self._depth, default=0),
                      max_total_depth=max(self._total_depth, default=0), min_level=None,
                      outputs=0 if self._outputs is None else len(self._outputs), nodes=len(self.kind))
        return result

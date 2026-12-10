"""U4 §7.8 frontend normalization, used exclusively by the cost model."""

from collections import Counter
from math import copysign

from ..regional_lowering import ADD, CONST, MUL, NEG, ROT, STAGE, SUB

from .base import BackendError, _Cipher, _Counters, _Plain
from .dag import DagBackend, DagExpr
from .refresh import RValue


class CostDag(DagBackend):
    """Frontend subtraction, ordered value numbering, then output reachability."""
    def __init__(self, slots, *, const_pool=None):
        super().__init__(slots)
        self.const_pool = const_pool
        self.shared_state = const_pool
        self.numbering = {}
        self.operands = []
        self.steps = []
        self.finalized = False
        self._scalar_plains = {}

    def const(self, vec):
        # Keep the payload with the live Plain operand, while the existing
        # Backend.const deduplication table retains only its k name. This
        # permits sub(x,k) -> add(x,const(-k)) without retaining every array.
        if self.const_pool is not None:
            item = self.const_pool.intern(vec)
            if item is not None:
                return self._pooled_plain(item)
        return self._const(vec, keep_data=True)

    def _pooled_plain(self, item):
        named = self._constants.get(item.plain_key)
        if named is None:
            named = self._constants[item.plain_key] = _Plain(self, None, f'k{len(self._constants)}')
        return _Plain(self, item.vector, named.name, pool_item=item)

    def _operand(self, value):
        if self.const_pool is not None and type(value) in (int, float):
            key = value if value or copysign(1.0, value) > 0 else '-0.0'
            plain = self._scalar_plains.get(key)
            if plain is None:
                plain = self._scalar_plains[key] = self.const([value])
            return plain
        return super()._operand(value)

    def replay_compact_trace(self, recorder, trace, inputs, const_pool):
        """Rebind a statement to this DAG and number its calls in current order."""
        from ..search_budget import check_deadline

        # Keep only inner values in the event stream. Wrap the returned values
        # once, keeping aliases to inputs and repeated outputs intact.
        values = [value.value for value in inputs]
        collect = not getattr(recorder, '_depth_only', False)
        plains = [None]*len(const_pool)
        scalar_plains = [None]*len(trace.scalars)
        for index, code in enumerate(trace.op_codes):
            if index % 1024 == 0:
                check_deadline()
            a = trace.left_val[index]
            if code == CONST:
                # Name constants in their original call order.
                if plains[a] is None:
                    plains[a] = self._pooled_plain(const_pool[a])
                values.append(plains[a])
                continue
            if code == STAGE:
                recorder.stage(trace.stages[a])
                values.append(None)
                continue

            left = values[a] if trace.left_kind[index] else None
            if left is None:
                left = self._trace_scalar(a, trace, scalar_plains)
            b = trace.right_val[index]
            if code == ROT or code == NEG:
                kind = 'rot' if code == ROT else 'neg'
                step = b if code == ROT else None
                right = None
                if collect:
                    operands = (left.nid,)
            else:
                right = (values[b] if trace.right_kind[index]
                         else self._trace_scalar(b, trace, scalar_plains))
                left_plain, right_plain = isinstance(left, _Plain), isinstance(right, _Plain)
                step = None
                if collect:
                    operands = (None if left_plain else left.nid, None if right_plain else right.nid)
                if code != SUB and left_plain:
                    left, right = right, left
                if code == MUL:
                    kind = 'mul_cp' if left_plain or right_plain else 'mul_cc'
                else:
                    kind = 'add' if code == ADD else 'sub'
            if collect and code == SUB:
                recorder._touched = []
            result = self._apply(kind, left, right, step=step)
            if collect:
                extra = ()
                if code == SUB:
                    extra = recorder._extra_nodes(result.nid)
                recorder.calls.append((operands, result.nid, extra))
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

    def _trace_scalar(self, index, trace, plains):
        plain = plains[index]
        if plain is None:
            plain = plains[index] = self._operand(trace.scalars[index])
        return plain

    def _append(self, kind, args, *, is_input=False):
        nid = len(self.kind)
        self.kind.append(kind)
        self.args.append(args)
        self.prog_op.append(self.op_context)
        return DagExpr(self, nid, is_input=is_input)

    def _make_input(self, index):
        value = super()._make_input(index)
        self.operands.append(())
        self.steps.append(None)
        return value

    def _apply(self, kind, left, right=None, *, step=None):
        if self.finalized:
            raise BackendError('Cost DAG has already been finalized')
        if kind == 'sub':
            if isinstance(right, _Plain):
                item = self.const_pool.negated(right._pool_item) if right._pool_item is not None else None
                negative = self._pooled_plain(item) if item is not None else self.const(-right.data)
            else:
                negative = self._apply('neg', right)
            return self._apply('add',left,negative)
        lhs = ('cipher', left.nid) if isinstance(left, _Cipher) else ('plain', left.name)
        if right is None:
            operands, args = (lhs,), (left.nid,)
        elif isinstance(right, _Cipher):
            operands = lhs, ('cipher', right.nid)
            args = (left.nid, right.nid) if isinstance(left, _Cipher) else (right.nid,)
        else:
            operands, args = (lhs, ('plain', right.name)), (left.nid,)
        key = kind,operands,step
        value = self.numbering.get(key)
        if value is not None:
            return value
        value = self._append(kind, args)
        self.operands.append(operands)
        self.steps.append(step)
        self.numbering[key] = value
        return value

    def finalize(self):
        """Retain output ancestors in their original order and renumber them."""
        if self.finalized:
            return
        if self._outputs is None:
            raise BackendError('Finalize requires declared cost DAG outputs')
        live, pending = set(),[v.nid for v in self._outputs]
        while pending:
            nid = pending.pop()
            if nid not in live:
                live.add(nid)
                pending.extend(self.args[nid])
        keep = [nid for nid in range(len(self.kind)) if nid in live]
        remap = {old:new for new,old in enumerate(keep)}
        # E5a: refresh plans recorded before finalize translate their node ids through this map.
        self.remap = remap
        before = Counter(self.prog_op)
        reachable = Counter(self.prog_op[nid] for nid in keep)
        self.normalization = dict(value_numbered_nodes=len(self.kind),live_nodes=len(keep),
            unreachable_nodes=len(self.kind)-len(keep),
            by_op=[dict(id=owner,before_dce=total,reachable=reachable[owner],
                        unreachable=total-reachable[owner]) for owner,total in before.items()])
        self.kind = [self.kind[nid] for nid in keep]
        self.args = [tuple(remap[a] for a in self.args[nid]) for nid in keep]
        self.prog_op = [self.prog_op[nid] for nid in keep]
        self.operands = [tuple((tag,remap[value] if tag=='cipher' else value) for tag,value in self.operands[nid])
                         for nid in keep]
        self.steps = [self.steps[nid] for nid in keep]
        self._inputs = [DagExpr(self,remap[v.nid],is_input=True) for v in self._inputs if v.nid in remap]
        self._outputs = [DagExpr(self,remap[v.nid]) for v in self._outputs]
        self._depth,self._total_depth = [],[]
        self.counts = _Counters()
        self.live_constants = set()
        for nid,(kind,args) in enumerate(zip(self.kind,self.args)):
            depth = max((self._depth[a] for a in args),default=0)
            total = max((self._total_depth[a] for a in args),default=0)
            if kind in ('mul_cc','mul_cp'):
                depth += 1
                total += 1
            elif kind == 'boot':
                depth = 0
            self._depth.append(depth)
            self._total_depth.append(total)
            if kind != 'input':
                self.counts.record(kind,self.steps[nid])
            self.live_constants.update(value for tag,value in self.operands[nid] if tag=='plain')
        self.numbering.clear()
        self.finalized = True

    def stats(self):
        if not self.finalized:
            raise BackendError('Cost DAG statistics require finalize')
        result = super().stats()
        result['distinct_consts'] = len(self.live_constants)
        return result

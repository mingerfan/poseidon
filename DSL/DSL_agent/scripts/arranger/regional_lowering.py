"""Task-local statement traces replayed through the current global cost DAG."""

from array import array
from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import blake2b
from struct import pack
from sys import getsizeof
from weakref import WeakValueDictionary, ref

import numpy as np

from .backends.base import _vector
from .backends.packed_mock import MockSharedState, _nested_arrays
from .backends.refresh import RValue
from .dsl.ir import ValueRef, WeightRef
from .search_budget import CACHE_LIMIT, check_deadline


SIMPLE = frozenset(('act', 'add', 'avgpool', 'bias', 'concat', 'conv2d', 'flatten', 'layernorm',
                    'linear', 'maxpool', 'mean', 'mul', 'relayout', 'rmsnorm', 'scale', 'select',
                    'shuffle', 'softmax', 'sub'))
MAX_VECTOR_BYTES = 24 * 1024**2
MAX_TASK_BYTES = 96 * 1024**2
MAX_EVENTS = 250_000
LEGACY_MAX_EVENTS = 16_000
REGION_LIMIT = 512 * 2**20
CONST, STAGE, ADD, SUB, MUL, ROT, NEG = range(7)
_OP_CODES = dict(const=CONST, stage=STAGE, add=ADD, sub=SUB, mul=MUL, rot=ROT, neg=NEG)


@dataclass(frozen=True)
class CacheIdentity:
    model_id: str
    immutable_weight_key: object
    slots: int
    layout_signature: tuple
    input_interface_bucket: tuple
    profile: str
    level_config: tuple
    latency_table_tuple: tuple
    frozen_approx_version: tuple
    const_dedup_policy: bool
    cost_model_version: str
    prune_policy: tuple


class RegionDagCache:
    def __init__(self, budget, identity):
        self.budget, self.identity = budget, identity

    def get(self, key):
        key = self.identity, key
        cache = self.budget.region_cache
        item = cache.get(key)
        self.budget.counts['region_hits' if item else 'region_misses'] += 1
        if item:
            cache.move_to_end(key)
            return item[1]

    def commit(self, pending):
        self.budget.cache_store('region', {(self.identity, key): (trace.size, trace)
                                          for key, trace in pending.items()},
                                limit=CACHE_LIMIT if any(isinstance(t, CompactStatementTrace)
                                                         for t in pending.values()) else REGION_LIMIT)


@dataclass(frozen=True)
class ComponentSummary:
    boots_pred: int
    latency_pred_us: float
    boundary_boots: int
    counts: tuple
    rot_keys: int
    const_count: int
    input_levels: tuple
    output_levels: tuple


class ComponentSummaryCache:
    """Compare component identities before pricing and retain verified summaries separately."""

    def __init__(self, budget, identity, boot_out_level, split, estimate):
        self.budget, self.identity = budget, identity
        self.boot_out_level, self.split, self.estimate = boot_out_level, split, estimate

    def evaluate(self, program, *, verify=False):
        from .dsl.printer import print_program

        partition = self.split(program)
        parts = (*partition.layers, partition.head)
        if len(parts) != 25:
            raise ValueError('Expected 24 layers and one head')
        pending = {}
        summaries = []
        recomputed = []
        timings = {}
        cache = self.budget.component_cache
        for index, part in enumerate(parts):
            check_deadline()
            source = print_program(part.program)
            key = self.identity, index, source
            entry = (cache.get((key, True)) or cache.get((key, False))) if self.budget.reuse else None
            verified_key = key, True
            if verify and self.budget.reuse:
                entry = cache.get(verified_key)
            if entry is None:
                started = self.budget.clock()
                result = self.estimate(part, verify)
                timings[index] = self.budget.clock() - started
                if not isinstance(result, ComponentSummary):
                    raise TypeError('Expected an immutable ComponentSummary')
                pending[key, verify] = (512 + len(source) * 4 + 128 * len(result.counts), result)
                recomputed.append(index)
            else:
                found_key = verified_key if verified_key in cache else (key, False)
                cache.move_to_end(found_key)
                result = entry[1]
            summaries.append(result)
        check_deadline()
        if verify and any(not row.input_levels or not row.output_levels or
                          any(level != self.boot_out_level for level in (*row.input_levels, *row.output_levels))
                          for row in summaries):
            raise ValueError('Component boundary levels failed the boot_out_level contract')
        if self.budget.reuse:
            self.budget.cache_store('component', pending)
        score = dict(latency_pred_us=sum(row.latency_pred_us for row in summaries),
                     boots_pred=sum(row.boots_pred for row in summaries))
        return dict(**score, recomputed=recomputed, component_seconds=timings,
                    const_bytes=sum(row.const_count * part.program.header.slots * 8
                                    for row, part in zip(summaries, parts, strict=True)),
                    rot_keys=sum(row.rot_keys for row in summaries),
                    proxy_score=None if verify else score,
                    verified_component_placement=({i: asdict(summaries[i]) for i in recomputed} if verify else None),
                    full_program_plan=score if verify else None)


def _key(value):
    if isinstance(value, dict):
        return tuple((name, _key(item)) for name, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_key(item) for item in value)
    return (type(value), value.hex() if type(value) is float else value)


def _interface(names, env):
    values, interface, seen = [], [], {}
    for name in names:
        value, layout = env[name]
        arguments = value if isinstance(value, list) else [value]
        positions = []
        for item in arguments:
            key = id(item)
            if key not in seen:
                seen[key] = len(values)
                values.append(item)
            positions.append(seen[key])
        interface.append((layout, isinstance(value, list), tuple(positions)))
    return values, tuple(interface)


@dataclass
class _Constant:
    const_id: int
    plain_key: bytes
    vector: np.ndarray
    neg_item: object = None


class TaskConstantPool:
    """Share trusted, immutable kernel payloads within one CPU search task."""

    def __init__(self, budget, slots, weight_key):
        self.budget, self.slots, self.weight_key = budget, slots, weight_key
        self.token = object()
        self.by_id = WeakValueDictionary()
        self.by_object = WeakValueDictionary()
        self.by_content = WeakValueDictionary()
        self.by_scalar = WeakValueDictionary()
        self.next_id = 0

    @classmethod
    def for_task(cls, budget, slots, weight_key):
        if budget is None or budget.schedule != 'r14m2' or not budget.reuse or weight_key is None:
            return None
        pool = getattr(budget, 'task_constant_pool', None)
        if pool is None or (pool.slots, pool.weight_key) != (slots, weight_key):
            pool = budget.task_constant_pool = cls(budget, slots, weight_key)
        return pool

    def intern(self, vec):
        scalar = None
        if isinstance(vec, (list, tuple)) and len(vec) == 1 and type(vec[0]) in (int, float):
            try:
                scalar = pack('d', vec[0])
            except OverflowError:
                pass  # Retain the original vector validation and error.
            item = self.by_scalar.get(scalar)
            if item is not None:
                return item
        elif type(vec) is np.ndarray and not vec.flags.writeable:
            item = self.by_object.get(id(vec))
            if item is not None and item.vector is vec:
                return item
        trusted = (type(vec) is np.ndarray and vec.shape == (self.slots,) and vec.dtype == np.float64
                   and not vec.flags.writeable and vec.flags.c_contiguous and np.isfinite(vec).all())
        data = vec if trusted else _vector(vec, self.slots, broadcast=True)
        key = blake2b(data, digest_size=16).digest()
        item = self.by_content.get(key)
        if item is None:
            item = _Constant(self.next_id, key, data)
            location = (self.token, 'const', item.const_id)
            self.budget.cache_store('region', {location: (data.nbytes+192, item)})
            if location not in self.budget.region_cache:
                return None
            self.next_id += 1
            self.by_id[item.const_id] = item
            self.by_content[key] = item
            self.by_object[id(data)] = item
        if scalar is not None:
            self.by_scalar[scalar] = item
        return item

    def negated(self, item):
        negative = item.neg_item() if item.neg_item is not None else None
        if negative is not None:
            return negative
        data = np.negative(item.vector)
        data.flags.writeable = False
        negative = self.intern(data)
        if negative is not None:
            item.neg_item = ref(negative)
            negative.neg_item = ref(item)
        return negative

    def kernel(self, key, factory, owners):
        if key[0] not in MockSharedState.KEYS or any(
                isinstance(owner, np.ndarray) and owner.flags.writeable for owner in owners):
            return factory()
        location = (self.token, 'kernel', key)
        cache = self.budget.region_cache
        cached = cache.get(location)
        if cached is not None:
            return cached[1][0]
        result = factory()
        arrays = {id(data): data for data in _nested_arrays(result)}
        if all(not data.flags.writeable for data in arrays.values()):
            size = sum(data.nbytes for data in arrays.values()) + 256
            self.budget.cache_store('region', {location: (size, (result, owners))})
        return result


@dataclass
class _Trace:
    events: list
    output: tuple
    size: int

    def play(self, backend, values):
        def operand(spec):
            ref, value = spec
            return values[value] if ref else value

        for index, (kind, args) in enumerate(self.events):
            if index % 1024 == 0:
                check_deadline()
            if kind == 'const':
                result = backend.const(args[0])
            elif kind == 'stage':
                result = backend.stage(args[0])
            elif kind in ('rot', 'neg'):
                result = backend._unary(kind, operand(args[0]), args[1])
            else:
                result = backend._binary(kind, *(operand(x) for x in args))
            values.append(result)
        is_list, outputs, layout = self.output
        result = [operand(item) for item in outputs]
        return (result if is_list else result[0]), layout


@dataclass(slots=True)
class CompactStatementTrace:
    op_codes: array
    left_kind: array
    left_val: array
    right_kind: array
    right_val: array
    scalars: tuple
    stages: tuple
    constant_ids: array
    output: tuple
    size: int
    pool_token: object

    def bind(self, pool):
        if pool is None or pool.token is not self.pool_token:
            return None
        items = [pool.by_id.get(const_id) for const_id in self.constant_ids]
        return items if all(item is not None for item in items) else None


class _Capture:
    def __init__(self, values, pool=None):
        self.values = {id(value): (value, index) for index, value in enumerate(values)}
        self.input_count = len(values)
        self.events = []
        self.size = 0
        self.failed = False
        self.pool = pool
        self.constant_ids = array('Q') if pool is not None else None
        if pool is not None:
            self.op_codes, self.left_kind, self.left_val = array('B'), array('B'), array('I')
            self.right_kind, self.right_val = array('B'), array('i')
            self.scalars, self.stages, self.constants = {}, {}, {}

    def operand(self, value):
        if type(value) in (int, float):
            return False, value
        record = self.values.get(id(value))
        if record is None:
            self.failed = True
            return False, None
        return True, record[1]

    def add(self, kind, args, result=None):
        if self.failed:
            return
        index = len(self.op_codes) if self.pool is not None else len(self.events)
        if index >= (MAX_EVENTS if self.pool is not None else LEGACY_MAX_EVENTS):
            self.failed = True
            return
        if result is not None:
            self.values[id(result)] = (result, self.input_count + index)
        if self.pool is None:
            self.events.append((kind, args))
        else:
            code = _OP_CODES[kind]
            a_ref = b_ref = False
            b = 0
            if code == CONST:
                a = args[0]
            elif code == STAGE:
                a = self.stages.setdefault(args[0], len(self.stages))
            else:
                a_ref, a = args[0]
                if not a_ref:
                    a = self._scalar_index(a)
                if code == ROT:
                    b = args[1] % self.pool.slots
                elif code != NEG:
                    b_ref, b = args[1]
                    if not b_ref:
                        b = self._scalar_index(b)
            self.op_codes.append(code)
            self.left_kind.append(a_ref)
            self.left_val.append(a)
            self.right_kind.append(b_ref)
            self.right_val.append(b)

    def _scalar_index(self, value):
        # Equal float keys normally merge the two zeros. Keep the sign here.
        key = (type(value), value.hex() if type(value) is float else value)
        return self.scalars.setdefault(key, (len(self.scalars), value))[0]

    def constant(self, vector, result):
        if self.failed:
            return
        if self.pool is not None:
            item = result._pool_item
            if item is None:
                self.failed = True
                return
            index = self.constants.get(item.const_id)
            if index is None:
                index = self.constants[item.const_id] = len(self.constant_ids)
                self.constant_ids.append(item.const_id)
            self.add('const', (index,), result)
            return
        data = result.data if result.data is not None else np.asarray(vector, dtype=np.float64)
        if self.size + data.nbytes > MAX_VECTOR_BYTES:
            self.failed = True
            return
        if data.flags.writeable:
            data = data.copy()
            data.flags.writeable = False
        self.size += data.nbytes
        self.add('const', (data,), result)

    def complete(self, value, layout):
        outputs = [self.operand(item) for item in (value if isinstance(value, list) else [value])]
        if not self.failed:
            result = (isinstance(value, list), tuple(outputs), layout)
            if self.pool is not None:
                scalars = tuple(value for _, value in self.scalars.values())
                stages = tuple(self.stages)
                buffers = (self.op_codes, self.left_kind, self.left_val, self.right_kind,
                           self.right_val, scalars, stages, self.constant_ids)
                trace = CompactStatementTrace(*buffers, result, 0, self.pool.token)
                trace.size = (getsizeof(trace) + sum(map(getsizeof, buffers))
                              + sum(map(getsizeof, scalars)) + sum(map(getsizeof, stages))
                              + getsizeof(result) + getsizeof(result[1])
                              + sum(map(getsizeof, result[1])))
                return trace
            size = self.size + (len(self.events) + self.input_count) * 192
            return _Trace(self.events, result, size)


class StatementTraces:
    def __init__(self, budget, backend, weights):
        self.budget = budget
        self.backend = backend
        from .plan import immutable_weight_key
        self.weights = immutable_weight_key(weights)
        self.pending = OrderedDict()
        self.pending_bytes = 0
        self.pool = getattr(backend, 'shared_state', None)
        self.region_cache = (RegionDagCache(budget, budget.region_identity)
                             if budget.region_identity is not None else None)

    def start(self, op, env, consumers, outputs, input_bn):
        check_deadline()
        if self.budget.schedule == 'r14m2' and self.region_cache is None:
            return None, None
        if op.kind not in SIMPLE and not (self.pool is not None and op.kind in ('matmul', 'gelu')):
            return None, None
        uses = consumers[op.outputs[0]]
        if (op.kind in ('conv2d', 'linear') and
                (op.id in input_bn or (len(uses) == 1 and uses[0].kind == 'batchnorm'
                                       and op.outputs[0] not in outputs))):
            return None, None
        depends_on_weights = (any(isinstance(value, WeightRef) for value in op.attrs.values())
                              or op.kind == 'conv2d' and op.attrs.get('bn') is not None)
        if depends_on_weights and self.weights is None:
            return None, None
        inputs = list(op.inputs)
        inputs.extend(value.name for value in op.attrs.values()
                      if isinstance(value, ValueRef) and value.name not in inputs)
        arguments, interface = _interface(inputs, env)
        if not all(isinstance(arg, RValue) for arg in arguments):
            return None, None
        key = (self.backend.slots, self.weights if depends_on_weights else None,
               op.id, op.region, op.kind, _key(op.attrs), interface)
        cache = self.budget.statement_cache
        found = self.region_cache.get(key) if self.region_cache is not None else cache.get(key)
        if isinstance(found, CompactStatementTrace):
            constants = found.bind(self.pool)
            if constants is None:
                if self.region_cache is not None:
                    self.budget.counts['region_hits'] -= 1
                    self.budget.counts['region_misses'] += 1
                found = None
        if found is not None:
            self.budget.counts['statement_hits'] += 1
            flat = isinstance(found, CompactStatementTrace)
            self.budget.counts['statement_events_replayed'] += len(found.op_codes if flat else found.events)
            if self.region_cache is None:
                cache.move_to_end(key)
            if flat:
                return key, self.backend.inner.replay_compact_trace(self.backend, found, arguments, constants)
            return key, found.play(self.backend, arguments)
        self.budget.counts['statement_misses'] += 1
        self.backend._region_capture = _Capture(arguments, self.pool)
        return key, None

    def finish(self, key, value, layout):
        capture = self.backend._region_capture
        self.backend._region_capture = None
        if capture is None:
            return
        trace = capture.complete(value, layout)
        if trace is not None and trace.size > 0:
            self.pending[key] = trace
            self.pending_bytes += trace.size
            self._trim(self.pending, 'pending_bytes')

    def _trim(self, cache, size_attr, owner=None):
        owner = self if owner is None else owner
        size = getattr(owner, size_attr)
        limit = REGION_LIMIT if self.region_cache is not None else MAX_TASK_BYTES
        while size > limit or len(cache) > 512:
            _, trace = cache.popitem(last=False)
            size -= trace.size
        setattr(owner, size_attr, size)

    def commit(self):
        check_deadline()
        if self.region_cache is not None:
            self.region_cache.commit(self.pending)
            return
        cache = self.budget.statement_cache
        for key, trace in self.pending.items():
            if key in cache:
                self.budget.statement_bytes -= cache.pop(key).size
            cache[key] = trace
            self.budget.statement_bytes += trace.size
        self._trim(cache, 'statement_bytes', self.budget)

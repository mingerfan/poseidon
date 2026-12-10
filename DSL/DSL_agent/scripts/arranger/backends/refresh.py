"""Refresh placement around the existing arithmetic backends.

Three policies share one call numbering (E5a): ``lazy`` refreshes a multiplication operand whose level is
exhausted (the original behaviour); ``record`` numbers every ciphertext-producing call over a DAG backend
without tracking levels, so a placement can be computed on the recorded DAG; ``plan`` replays the same calls
and refreshes exactly the operands a recorded placement names, by call number and operand position.
"""

from collections import Counter
import operator

from .base import BackendError, _Plain
from .gpu_scale import NativeScaleModel


POLICIES = ("lazy", "record", "plan")
_BINARY = {"add": operator.add, "sub": operator.sub, "mul": operator.mul}


class LadderScaleModel:
    """The fixed two-state S2C scale contract used by planning, replay and emission."""

    waterline = boot_scale = 40
    high_scale = 50
    scale_tol = 0

    def __init__(self, boot_in_level, boot_out_level):
        self.boot_in_level = boot_in_level
        self.boot_out_level = boot_out_level

    def plan_boot_align(self, level, scale, *, atten_k=0):
        plain_scale = 20 if scale == self.high_scale else 28
        if atten_k is None or not 0 <= atten_k <= plain_scale:
            return None
        drops = 2 if atten_k or scale == self.high_scale else 0
        if level - drops < self.boot_in_level:
            return None
        return self.boot_in_level, self.waterline, drops, plain_scale

    def plan_output_align(self, level, scale):
        drops = 2 if scale == self.high_scale else 0
        if level - drops < self.boot_in_level:
            return None
        return level - drops, self.waterline, drops

    align_latency = NativeScaleModel.align_latency
    rescale_latency = staticmethod(NativeScaleModel.rescale_latency)
    boot_wrapper_latency = NativeScaleModel.boot_wrapper_latency

    def operation(self, kind, l1, s1, l2=None, s2=None, *, table=None):
        level = min(l1, l2) if l2 is not None else l1
        scale, drops = s1, 0
        if kind == 'mul_cc':
            scale, drops = (self.high_scale, 2) if s1 == s2 == self.waterline else (self.waterline, 3)
            key = 'mul_double'
        elif kind == 'mul_cp':
            drops, key = 2, 'mul_single'
        elif l2 is not None:
            scale, key = max(s1, s2), 'add_double'
        else:
            key = {'rot': 'rotate_single', 'neg': 'negate_single'}.get(kind, 'add_single')
        if level - drops < self.boot_in_level:
            return None
        cost = 0
        if table is not None:
            cost = table[key][level] + self.rescale_latency(table, level, drops)
            if l2 is not None and kind in ('add', 'sub'):
                if s1 != s2:
                    cost += table['mul_single'][level]
                if kind == 'sub':
                    cost += table['negate_single'][l2]
        return level - drops, scale, cost


class RValue(_Plain):
    __slots__ = ('value', 'level', 'input_only', 'scale')

    # Plain ancestry gives reflected operations priority over an inner Plain on the left.
    def __init__(self, backend, value, level, input_only: bool = False, scale=None):
        self.backend, self.value, self.level = backend, value, level
        self.input_only, self.scale = input_only, scale
        if level is not None:
            if level < backend.boot_in_level:
                raise BackendError("Refresh result level is below boot_in_level")
            backend._min_level = min(backend._min_level, level)

    def __add__(self, other):
        return self.backend._binary("add", self, other)

    def __radd__(self, other):
        return self.backend._binary("add", other, self)

    def __sub__(self, other):
        return self.backend._binary("sub", self, other)

    def __rsub__(self, other):
        return self.backend._binary("sub", other, self)

    def __mul__(self, other):
        return self.backend._binary("mul", self, other)

    def __rmul__(self, other):
        return self.backend._binary("mul", other, self)

    def __neg__(self):
        if self.backend.policy != "lazy" or self.backend.scale_model is not None:
            return self.backend._unary("neg", self)
        value = -self.value
        self.backend._record("negate_single", self.level)
        return RValue(self.backend, value, self.level, self.input_only)

    def rotate(self, k):
        if self.backend.policy != "lazy" or self.backend.scale_model is not None:
            return self.backend._unary("rot", self, k)
        value = self.value.rotate(k)
        if value is self.value:
            return self
        self.backend._record("rotate_single", self.level)
        return RValue(self.backend, value, self.level, self.input_only)

    def bootstrap(self):
        if self.backend.policy != "lazy":
            raise BackendError("Explicit refresh is unsupported under a recorded placement")
        if self.level < self.backend.boot_in_level:
            raise BackendError("bootstrap input level is below boot_in_level")
        if self.backend.scale_model is not None:
            return self.backend._native_boot(self)
        value = self.value.bootstrap()
        self.backend._boots += 1
        self.backend._record("bootstrap_single", self.backend.boot_in_level)
        return RValue(self.backend, value, self.backend.boot_out_level)


class _Plan:
    """Read-only view of a refresh plan: call -> operand positions, each with its canonical DAG node."""

    def __init__(self, plan):
        self.calls = int(plan["calls"])
        self.boot_atten_k = {int(node): int(k) for node, k in plan.get('boot_atten_k', {}).items()}
        self.substitutions = {}
        for seq, position, node in plan["substitutions"]:
            self.substitutions.setdefault(seq, {})[position] = node
        self.outputs = {position: node for position, node in plan["outputs"]}
        # Release a refreshed value after the last call that reads it, unless an output reads it.
        last = {}
        for seq, _, node in plan["substitutions"]:
            last[node] = max(seq, last.get(node, seq))
        kept = set(self.outputs.values())
        self.release = {}
        for node, seq in last.items():
            if node not in kept:
                self.release.setdefault(seq, []).append(node)
        self.dead = set()
        for start, end in plan["dead"]:
            self.dead.update(range(start, end))


class RefreshBackend:
    def __init__(self, inner, *, input_level: int, boot_in_level: int, boot_out_level: int,
                 latency_table: dict | None = None, policy: str = "lazy", plan: dict | None = None,
                 on_planned_boot=None, mul_levels: int = 1, mul_cp_levels: int | None = None,
                 boot_align_drop: int = 0, check_recording=None, scale_mode='waterline',
                 default_scale_log2=None, boot_scale_log2=None, rns_moduli=None):
        if policy not in POLICIES:
            raise BackendError("Refresh policy must be lazy, record or plan")
        if (policy == "plan") != (plan is not None):
            raise BackendError("The plan policy, and only it, requires a refresh plan")
        self.inner, self.slots = inner, inner.slots
        self.input_level, self.boot_in_level, self.boot_out_level = input_level, boot_in_level, boot_out_level
        self.mul_levels = mul_levels
        self.mul_cp_levels = mul_levels if mul_cp_levels is None else mul_cp_levels
        self.boot_align_drop = boot_align_drop
        self.scale_mode = scale_mode
        self.default_scale_log2 = default_scale_log2
        self.scale_model = None
        if scale_mode == 'native':
            self.scale_model = NativeScaleModel(tuple(rns_moduli), boot_in_level, boot_out_level,
                                                default_scale_log2, boot_scale_log2)
        elif scale_mode == 's2c_ladder':
            self.scale_model = LadderScaleModel(boot_in_level, boot_out_level)
        elif scale_mode not in ('waterline', 's2c_v4'):
            raise BackendError('Invalid GPU scale mode')
        self.planned_boot_input_levels = {}
        self.planned_boot_input_scales = {}
        self.latency_table = latency_table
        self.on_planned_boot = on_planned_boot
        self.policy = policy
        self._boots = 0
        self._min_level = input_level
        self._latency_us = None if latency_table is None else 0
        self._level_hist = Counter()
        self._cache = {}
        self._seq = 0
        self._plan = _Plan(plan) if plan is not None else None
        self._planned_cache = {}
        self._region_capture = None
        self._checkpoint = check_recording
        if policy == "record":
            # Per call: operand DAG nodes by position (None for plaintexts), the result node and any other
            # DAG nodes the inner backend created or reused during the call (a frontend sub is neg+add).
            self.calls, self.output_nodes, self._touched = [], None, None
            # E5b: (statement order, stage order within the statement) of every DAG node, by node id.
            self.node_stage, self._statements, self._stages = [], {}, {}
            self._statement, self._stage = -1, 0
            original = inner._apply

            def logged(kind, left, right=None, *, step=None):
                if check_recording is not None and self._seq % 2048 == 0:
                    check_recording()
                value = original(kind, left, right, step=step)
                if self._touched is not None:
                    self._touched.append(value.nid)
                if value.nid == len(self.node_stage):
                    self.node_stage.append((self._statement, self._stage))
                return value

            inner._apply = logged

    @property
    def op_context(self):
        return getattr(self.inner, "op_context", None)

    @op_context.setter
    def op_context(self, value):
        if hasattr(self.inner, "op_context"):
            self.inner.op_context = value
        if self.policy == "record" and value is not None:
            self._statement = self._statements.setdefault(value, len(self._statements))
            self._stage = 0

    def stage(self, name):
        """Stage names number in first-appearance order within a statement (record policy only)."""
        if self._region_capture is not None:
            self._region_capture.add('stage', (name,))
        if self.policy == "record":
            names = self._stages.setdefault(self._statement, {})
            self._stage = names.setdefault(name, len(names)+1)

    @property
    def call_count(self) -> int:
        return self._seq

    def input(self, i):
        value = self.inner.input(i)
        if self.policy == "record":
            self.calls.append(((), value.nid, ()))
            if value.nid == len(self.node_stage):
                self.node_stage.append((-1, 0))
        self._seq += 1
        scale = self.scale_model.waterline if self.scale_model is not None else None
        return RValue(self, value, None if self.policy == "record" else self.input_level,
                      input_only=True, scale=scale)

    def const(self, vec):
        result = self.inner.const(vec)
        if self._region_capture is not None:
            self._region_capture.constant(vec, result)
        return result

    def output(self, values):
        values = list(values)
        if self.policy == "plan":
            for position, node in self._plan.outputs.items():
                values[position] = self._planned(values[position], node)
            if self._seq != self._plan.calls:
                raise BackendError(f"Refresh plan covers {self._plan.calls} calls, this run made {self._seq}")
        if self.policy == "record":
            self.output_nodes = [value.value.nid for value in values]
        if self.scale_model is not None and self.policy != 'record':
            for value in values:
                alignment = self.scale_model.plan_output_align(value.level, value.scale)
                if alignment is None:
                    raise BackendError('Unalignable native GPU output')
                self._native_alignment(value.level, alignment[2])
        self.inner.output([value.value for value in values])

    def apply_exact(self, x, fn):
        self._seq += 1
        return RValue(self, self.inner.apply_exact(x.value, fn), x.level, scale=x.scale)

    def _record(self, key, level, *, rescale: bool = False, rescale_drops=0, align_drop=0):
        self._level_hist[level] += 1
        if self.latency_table is not None:
            self._latency_us += self.latency_table[key][level]
            drops = rescale_drops or (self.mul_levels if rescale else 0)
            if drops:
                self._latency_us += drops * self.latency_table["rescale_single"][level]
            if align_drop:
                self._latency_us += align_drop * (self.latency_table["mul_single"][level]
                                                  + self.latency_table["rescale_single"][level])

    def _native_alignment(self, level, drops):
        if drops and self.latency_table is not None:
            self._latency_us += self.scale_model.align_latency(self.latency_table, level, drops)

    def _native_boot(self, x, *, node=None, k=0):
        alignment = self.scale_model.plan_boot_align(x.level, x.scale, atten_k=k)
        if alignment is None:
            raise BackendError(f'Unalignable native Boot input at node {node}')
        level, scale, drops, _ = alignment
        if node is not None:
            self.planned_boot_input_levels[node] = level
            self.planned_boot_input_scales[node] = scale
        if self.latency_table is not None:
            self._latency_us += self.scale_model.boot_wrapper_latency(self.latency_table, x.level, drops, k)
        self._boots += 1
        self._record('bootstrap_single', self.boot_in_level)
        # Ideal and recording backends keep the logical Boot; the emitter
        # materializes the physical attenuation and its exact inverse.
        return RValue(self, x.value.bootstrap(), self.boot_out_level, scale=self.scale_model.boot_scale)

    def _refreshed(self, x):
        key = id(x)
        if key not in self._cache:
            self._cache[key] = (x, x.bootstrap())
        return self._cache[key][1]

    def _planned(self, x, node):
        """The refreshed value of DAG node ``node``; duplicates of one node share a single bootstrap."""
        if self._planned_cache.get(node, False) is None:
            raise BackendError(f"Refresh plan reads node {node} after its last planned use")
        if node not in self._planned_cache:
            if not isinstance(x, RValue) or x.backend is not self:
                raise BackendError("A planned refresh must name a ciphertext of this backend")
            if x.level is None or x.level < self.boot_in_level:
                raise BackendError("Planned bootstrap input level is below boot_in_level")
            if self.scale_model is not None:
                value = self._native_boot(x, node=node, k=self._plan.boot_atten_k.get(node, 0))
                if self.on_planned_boot is not None:
                    self.on_planned_boot(node)
                self._planned_cache[node] = value
                return value
            if self.scale_mode == 's2c_v4':
                k = self._plan.boot_atten_k.get(node, 0)
                if not 0 <= k <= 28:
                    raise BackendError(f'Invalid S2C attenuation at Boot {node}')
                if x.level < self.boot_in_level + (self.boot_align_drop if k else 0):
                    raise BackendError(f'Planned S2C Boot {node} has insufficient levels for attenuation')
                self.planned_boot_input_levels[node] = self.boot_in_level
                self.planned_boot_input_scales[node] = self.default_scale_log2
            value = x.value.bootstrap()
            if self.on_planned_boot is not None:
                self.on_planned_boot(node)
            self._boots += 1
            self._record("bootstrap_single", self.boot_in_level)
            self._planned_cache[node] = RValue(self, value, self.boot_out_level)
        return self._planned_cache[node]

    def _release_planned(self, seq):
        for node in self._plan.release.get(seq, ()):
            self._planned_cache[node] = None

    def _extra_nodes(self, result):
        touched, self._touched = self._touched, None
        return tuple(node for node in touched if node != result) if len(touched) > 1 else ()

    def _binary(self, kind, left, right):
        left_cipher, right_cipher = isinstance(left, RValue), isinstance(right, RValue)
        both_cipher = left_cipher and right_cipher
        if (left_cipher and left.backend is not self) or (right_cipher and right.backend is not self):
            raise BackendError("Values belong to different refresh backends")
        operation = _BINARY[kind]
        multiply = kind == "mul"
        policy = self.policy
        if policy == "record":
            x = left.value if left_cipher else left
            y = right.value if right_cipher else right
            if kind == "sub":
                self._touched = []
            result = operation(x, y)
            extra = self._extra_nodes(result.nid) if kind == "sub" else ()
            self.calls.append(((x.nid if left_cipher else None, y.nid if right_cipher else None),
                               result.nid, extra))
            self._seq += 1
            input_only = not multiply and (not left_cipher or left.input_only) and (not right_cipher or right.input_only)
            value = RValue(self, result, None, input_only)
            capture = self._region_capture
            if capture is not None and not capture.failed:
                capture.add(kind, (capture.operand(left), capture.operand(right)), value)
            return value
        drop = (self.mul_levels if both_cipher else self.mul_cp_levels) if multiply else 0
        seq = self._seq
        dead = False
        if policy == "plan":
            if self._checkpoint is not None and seq % 2048 == 0:
                self._checkpoint()
            replacements = self._plan.substitutions.get(seq)
            if replacements is not None:
                for position, node in replacements.items():
                    if position in (0, -2):
                        left = self._planned(left, node)
                    elif position in (1, -1):
                        right = self._planned(right, node)
                    else:
                        raise IndexError("list index out of range")
                self._release_planned(seq)
            dead = seq in self._plan.dead
        elif multiply and self.scale_model is None:
            if left_cipher and left.level-drop < self.boot_in_level:
                left = self._refreshed(left)
            if right_cipher and right.level-drop < self.boot_in_level:
                right = self._refreshed(right)
        if self.scale_model is not None:
            return self._native_binary(kind, left, right, left_cipher, right_cipher, dead)
        level = result_level = None
        align_drop = 0
        input_only = not multiply and (not left_cipher or left.input_only) and (not right_cipher or right.input_only)
        if not dead:
            if not (left_cipher or right_cipher):
                raise ValueError("min() arg is an empty sequence")
            level = left.level if left_cipher else right.level
            if level is None or (right_cipher and right.level is None):
                raise BackendError(f"Call {seq} reads a value outside the output DAG")
            if both_cipher and right.level < level:
                level = right.level
            if (self.scale_mode != 's2c_v4' and self.boot_align_drop and not multiply
                    and both_cipher and level == self.boot_out_level):
                if left.input_only != right.input_only:
                    align_drop = self.boot_align_drop
            result_level = level-drop-align_drop
            if result_level < self.boot_in_level:
                if policy == "plan":
                    raise BackendError(f"Planned placement leaves call {seq} below boot_in_level")
                raise BackendError("Arithmetic result level is below boot_in_level")
        result = operation(left.value if left_cipher else left, right.value if right_cipher else right)
        if level is not None:
            key = ("mul" if multiply else "add")+("_double" if both_cipher else "_single")
            self._record(key, level, rescale_drops=drop, align_drop=align_drop)
        self._seq += 1
        return RValue(self, result, result_level, input_only)

    def _native_binary(self, kind, left, right, left_cipher, right_cipher, dead):
        label = ('mul_cc' if left_cipher and right_cipher else 'mul_cp') if kind == 'mul' else kind
        native = self.scale_model
        state = None
        if not dead:
            inputs = [x for x, is_cipher in ((left, left_cipher), (right, right_cipher)) if is_cipher]
            types = [(x.level, x.scale) for x in inputs]
            if any(level is None for level, _ in types):
                raise BackendError(f'Call {self._seq} reads a value outside the output DAG')

            def step(types):
                return native.operation(label, *(x for item in types for x in item), table=self.latency_table)

            state = step(types)
            if state is None and self.policy == 'lazy':
                # Try the minimum number of refreshes, without executing any
                # until the physical operation and Boot edges are feasible.
                reset = self.boot_out_level, native.boot_scale
                choices = [(i,) for i in sorted(range(len(inputs)), key=lambda i: types[i][0])]
                if len(inputs) == 2:
                    choices.append((0, 1))
                for positions in choices:
                    if any(native.plan_boot_align(*types[i]) is None for i in positions):
                        continue
                    state = step([reset if i in positions else ty for i, ty in enumerate(types)])
                    if state is not None:
                        revised = iter(self._refreshed(x) if i in positions else x for i, x in enumerate(inputs))
                        if left_cipher:
                            left = next(revised)
                        if right_cipher:
                            right = next(revised)
                        break
            if state is None:
                raise BackendError(f'Infeasible native GPU {kind} at call {self._seq}: {types}')
            self._level_hist[min(x.level for x, cipher in ((left, left_cipher), (right, right_cipher)) if cipher)] += 1
            if self.latency_table is not None:
                self._latency_us += state[2]
        result = _BINARY[kind](left.value if left_cipher else left, right.value if right_cipher else right)
        self._seq += 1
        input_only = kind != 'mul' and (not left_cipher or left.input_only) and (not right_cipher or right.input_only)
        return RValue(self, result, state[0] if state else None, input_only, state[1] if state else None)

    def _unary(self, kind, x, step=None):
        """Negation and rotation under the record and plan policies."""
        if kind == "rot":
            if type(step) is not int:
                raise BackendError("Rotation step must be an int, excluding bool")
            if step % self.slots == 0:
                return x
        seq = self._seq
        dead = False
        if self.policy == "plan":
            if self._checkpoint is not None and seq % 2048 == 0:
                self._checkpoint()
            replacements = self._plan.substitutions.get(seq)
            if replacements is not None:
                for position, node in replacements.items():
                    if position not in (0, -1):
                        raise IndexError("list index out of range")
                    x = self._planned(x, node)
                self._release_planned(seq)
            dead = seq in self._plan.dead
        value = -x.value if kind == "neg" else x.value.rotate(step)
        if self.policy == "record":
            self.calls.append(((x.value.nid,), value.nid, ()))
            self._seq += 1
            result = RValue(self, value, None, x.input_only)
            capture = self._region_capture
            if capture is not None and not capture.failed:
                capture.add(kind, (capture.operand(x), step), result)
            return result
        level = None if dead else x.level
        if not dead:
            if level is None:
                raise BackendError(f"Call {seq} reads a value outside the output DAG")
            if level < self.boot_in_level:
                raise BackendError(f"Planned placement leaves call {seq} below boot_in_level")
            self._record("negate_single" if kind == "neg" else "rotate_single", level)
        self._seq += 1
        return RValue(self, value, level, x.input_only, x.scale if not dead else None)

    def stats(self) -> dict:
        result = dict(boots=self._boots, min_level=self._min_level, latency_us=self._latency_us,
                      level_hist=dict(self._level_hist))
        if self.policy != "lazy":
            result.update(calls=self._seq, policy=self.policy)
        return result

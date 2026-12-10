"""Read-only BERT profiling in isolated CPU workers for R14-M2a2."""

import argparse
from collections import Counter, OrderedDict
from contextlib import ExitStack
from copy import deepcopy
import ctypes
from functools import wraps
import json
import math
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

PROGRAM_STARTED = time.monotonic()

import numpy as np

from ..backends.base import BackendError, _Plain
from ..backends.mock import MockExpr
from ..backends.packed_mock import PackedMockBackend


PROFILE_LIMIT = 720
RSS_LIMIT = int(3.5 * 2**30)
TOTAL_RSS_LIMIT = 4 * 2**30
CACHE_LIMIT = 1536 * 2**20
THREADS = dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                         'NUMEXPR_NUM_THREADS'), '1')
ORDERS = (('off', 'on'), ('on', 'off'), ('off', 'on'))
CACHE_REFERENCE = dict(adjacent_off=20.47, adjacent_on=21.05, independent_replay_on=7.93)
MOCK_REFERENCE = dict(exact_wall_s=20.73, approx_wall_s=110.72)
PASS = 'P0_PASS_ADMIT_P1'
NUMERIC = 'S0-NUMERIC-MISMATCH'
DRIFT = 'S0-ENV-DRIFT'
OVERHEAD = 'S0-INSTRUMENTATION-OVERHEAD'
RSS = 'S0-RSS-LIMIT'
INCOMPLETE = 'S0-INCOMPLETE-BUDGET'
COST_FIELDS = ('cold_start_s', 'adjacent_candidate_s', 'key_build_s', 'miss_const_and_pack_s',
               'miss_kernel_logic_s', 'capture_overhead_s', 'hit_replay_s', 'normalization_s',
               'placement_key_s', 'placement_lookup_copy_s', 'dp_s', 'stage_cut_prune_s',
               'express_map_s', 'independent_replay_s', 'peak_rss_bytes')
MOCK_FIELDS = ('wall_s', 'input_pack_s', 'const_and_diag_s', 'slot_add_sub_s', 'slot_mul_s',
               'slot_rot_s', 'slot_other_s', 'errstate_and_finite_s', 'observer_domain_s',
               'unpack_and_gc_s', 'peak_rss_bytes')


def persist(path, value):
    started = time.monotonic()
    staging = path.with_suffix('.tmp')
    staging.write_text(json.dumps(value, allow_nan=False) + '\n')
    staging.replace(path)
    return time.monotonic() - started


class Timers:
    def __init__(self):
        self.seconds = Counter()
        self.stack = []
        self.enabled = True

    def instrument(self, stack, target, name, category):
        original = getattr(target, name)

        @wraps(original)
        def timed(*args, **kwargs):
            if not self.enabled:
                return original(*args, **kwargs)
            key = category(*args, **kwargs) if callable(category) else category
            if key is None or (self.stack and self.stack[-1][0] == key):
                return original(*args, **kwargs)
            started = time.perf_counter()
            frame = [key, 0.]
            self.stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                self.stack.pop()
                if self.stack:
                    self.stack[-1][1] += elapsed
                self.seconds[key] += elapsed - frame[1]

        stack.enter_context(patch.object(target, name, timed))


class Stop(RuntimeError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def prepare_programs(args):
    from ..dsl.ir import canonical
    from ..dsl.parser import parse

    text = args.source.read_text()
    base = parse(text)
    previous = [op for op in base.ops if op.lineno == 12 and op.kind == 'softmax'
                and op.attrs.get('inv_iters') == 3 and op.attrs.get('step_inv_iters') == 2]
    if len(previous) != 1 or len(base.ops) != 38 or base.header.slots != 16384 or (
            base.params[0].shape != (1, 40, 128)):
        raise Stop(NUMERIC, 'Expected the original 38-operation R121 BERT fixture')
    adjacent = deepcopy(base)
    adjacent.ops[previous[0].id].attrs['inv_iters'] = 2
    finalist = deepcopy(base)
    finalist.ops[previous[0].id].attrs['step_inv_iters'] = 1
    saved = json.loads((args.history / 'rules/model-candidate.json').read_text())
    if (canonical(finalist) != canonical(parse(saved['source'])) or saved['cost']['boots_pred'] != 10305
            or saved['profile'] != 'qwen48' or saved['validation_scope'] != 'internal_heldout'):
        raise Stop(NUMERIC, 'B differs from the saved 10,305-Boot rules finalist')
    lines = text.splitlines()[:12]
    lines[-1] = lines[-1].replace('step_inv_iters=2', 'step_inv_iters=1')
    probe = parse('\n'.join((*lines, '    return p0')) + '\n')
    if (probe.outputs != ('p0',) or probe.ops != finalist.ops[:len(probe.ops)]
            or probe.ops[-1].lineno != 12):
        raise Stop(NUMERIC, 'B_probe is not the exact first-softmax prefix of B')
    return base, adjacent, finalist, probe


def cost_worker(info, base, adjacent, mode, started, *, warm=False):
    from .. import plan, regional_lowering as regions
    from ..backends.base import Backend
    from ..cost import estimate_normalized
    from ..kernels import slots
    from ..search_budget import SearchBudget

    if warm:
        start = time.perf_counter()
        with SearchBudget(schedule='r14m2').scoped():
            cost = estimate_normalized(base, info.graph.weights, profile='qwen48', verify_plan=True)
        return dict(first_estimate_s=time.perf_counter()-start, boots=cost['boots_pred'])

    timers = Timers()
    budget = SearchBudget(schedule='r14m2', reuse=mode != 'off', started=started)
    captures = {}
    core_plan = plan.plan_program
    verify = plan.verify_program
    choose = plan._choose_placement
    key_clock = []
    active_choice = []

    class PlacementCache(OrderedDict):
        def get(self, key, default=None):
            if active_choice:
                key_clock.append(time.perf_counter() - active_choice[0])
            started_lookup = time.perf_counter()
            found = super().get(key, default)
            timers.seconds['placement_lookup_copy_s'] += time.perf_counter() - started_lookup
            return found

    def take_plan(*args, **kwargs):
        result = core_plan(*args, **kwargs)
        captures.update({key: result[0][key] for key in ('cuts', 'substitutions', 'outputs', 'barriers')})
        return result

    def measure_choice(*args, **kwargs):
        active_choice.append(time.perf_counter())
        try:
            return choose(*args, **kwargs)
        finally:
            active_choice.pop()

    def run_independent_replay(*args, **kwargs):
        timers.enabled = False
        try:
            return verify(*args, **kwargs)
        finally:
            timers.enabled = True

    budget.placement_cache = PlacementCache()
    cold = time.monotonic() - started
    with ExitStack() as stack, budget.scoped():
        stack.enter_context(patch.object(plan, 'plan_program', take_plan))
        stack.enter_context(patch.object(plan, '_choose_placement', measure_choice))
        stack.enter_context(patch.object(plan, 'verify_program', run_independent_replay))
        for name in ('_key', '_interface'):
            timers.instrument(stack, regions, name, 'key_build_s')
        timers.instrument(stack, regions._Trace, 'play', 'hit_replay_s')
        for name in ('start', 'finish'):
            timers.instrument(stack, regions.StatementTraces, name, 'capture_overhead_s')
        timers.instrument(stack, regions._Capture, 'complete', 'capture_overhead_s')
        timers.instrument(stack, Backend, 'const', lambda *a, **kw: (
            'miss_const_and_pack_s' if not any(frame[0] == 'hit_replay_s' for frame in timers.stack) else None))
        timers.instrument(stack, slots, 'memoize', lambda *a, **kw: (
            'miss_const_and_pack_s' if not timers.stack or timers.stack[0][0] != 'hit_replay_s' else None))
        timers.instrument(stack, plan, 'deepcopy', lambda *a, **kw: (
            'placement_lookup_copy_s' if active_choice else None))
        first_started = time.perf_counter()
        base_cost = estimate_normalized(base, info.graph.weights, profile='qwen48', verify_plan=True)
        first = time.perf_counter() - first_started
        base_mapping = dict(captures)
        timers.seconds.clear()
        key_clock.clear()
        comparison_started = time.perf_counter()
        candidate = estimate_normalized(adjacent, info.graph.weights, profile='qwen48', verify_plan=True)
        elapsed = time.perf_counter() - comparison_started
    refresh = candidate['refresh_plan']
    timing = refresh['timing']
    lower_measured = dict(timers.seconds)
    detail = {key: lower_measured.get(key, 0.) for key in COST_FIELDS}
    detail.update(cold_start_s=cold, first_estimate_s=first, adjacent_candidate_s=elapsed,
                  normalization_s=timing['normalization_s'], dp_s=timing['dp_s'],
                  placement_key_s=sum(key_clock), stage_cut_prune_s=timing['candidates_s'],
                  express_map_s=timing['map_s'], independent_replay_s=timing['independent_replay_s'],
                  lower_s=timing['lower_s'], peak_rss_bytes=peak_rss())
    detail['miss_kernel_logic_s'] = max(0., timing['lower_s'] - sum(detail[k] for k in
        ('key_build_s', 'miss_const_and_pack_s', 'capture_overhead_s', 'hit_replay_s')))
    exact = {key: candidate[key] for key in
             ('boots_pred', 'latency_pred_us', 'boot_nodes', 'counts', 'distinct_consts')}
    exact.update(captures, baseline_boots=base_cost['boots_pred'], baseline_mapping=base_mapping,
                 placement=refresh['variant'],
                 replay={key: val for key, val in refresh['replay'].items() if key != 'apply_s'})
    return dict(timing=detail, equivalence=exact, counters=dict(budget.counts))


def mock_context(info, args):
    from ..data.samples import StoredSplits
    from ..planners.agent_tools import build_context, MOCK_VAL_BATCH, VAL_BATCH

    calibration = json.loads((args.model / 'calibration.json').read_text())
    ctx = build_context(info, calibration, samples=StoredSplits(args.model / 'samples', info))
    ctx.prompt_version, ctx.profile, ctx.placement = 'r8-v11', 'qwen48', 'program-plan'
    if len(ctx.val_images) != 20 or min(VAL_BATCH, MOCK_VAL_BATCH) != 10:
        raise Stop(NUMERIC, 'Expected 20 original held-out samples with the original 10-sample batching')
    return ctx


def anchor_worker(ctx, program):
    from .. import transformer_validation as validation
    from ..backends.mock import validation_backend
    from ..planners.transformer_tuner import measure_tuning
    from ..search_budget import SearchBudget

    original = validation.execute
    batches = []

    def timed_batch(program, weights, inputs, **kwargs):
        if kwargs.get('engine') != 'mock':
            return original(program, weights, inputs, **kwargs)
        started = time.perf_counter()
        try:
            return original(program, weights, inputs, **kwargs)
        finally:
            batches.append(dict(samples=len(next(iter(inputs.values()))),
                                seconds=time.perf_counter()-started, peak_rss_bytes=peak_rss()))

    with SearchBudget(schedule='r14m2', packed_validation=True).scoped():
        backend = validation_backend()
        started = time.perf_counter()
        exact = validation.exact_check(program, ctx, engine='mock')
        exact_seconds = time.perf_counter()-started
        with patch.object(validation, 'execute', timed_batch):
            started = time.perf_counter()
            approx = measure_tuning(program, ctx, 20, rule='v8-6.24', engine='mock')
            approx_seconds = time.perf_counter()-started
    keys = ('total', 'feasible', 'agree', 'n_diverged', 'agreement_pct', 'max_u',
            'max_u_calibrated', 'max_u_analytic', 'logit_rel_err', 'diverged_indices', 'error')
    return dict(exact_wall_s=exact_seconds, approx_wall_s=approx_seconds,
                approx_batch_walls_s=[row['seconds'] for row in batches], approx_batches=batches,
                exact_numeric=exact, approx_numeric={key: approx.get(key) for key in keys},
                backend=backend.__name__, peak_rss_bytes=peak_rss())


class InstrumentedPackedMockBackend(PackedMockBackend):
    """Only the short probe uses these inline timers and the existing Mock arithmetic."""

    def __init__(self, slots, batch, *, times):
        super().__init__(slots, batch)
        self.times = times

    def const(self, vec):
        begun = time.perf_counter()
        try:
            return super().const(vec)
        finally:
            self.times['const_and_diag_s'] += time.perf_counter()-begun

    def release_batch(self):
        begun = time.perf_counter()
        try:
            return super().release_batch()
        finally:
            self.times['unpack_and_gc_s'] += time.perf_counter()-begun

    def _apply(self, kind, left, right=None, *, step=None):
        x = left.data if isinstance(left, _Plain) else left.value
        y = (right.data if isinstance(right, _Plain) else right.value) if right is not None else None
        if (type(x) is not np.ndarray or x.dtype != np.float64
                or (y is not None and (type(y) is not np.ndarray or y.dtype != np.float64))):
            return super()._apply(kind, left, right, step=step)
        started = time.perf_counter()
        try:
            with np.errstate(over='raise', invalid='raise'):
                operation = time.perf_counter()
                if kind == 'add':
                    out = x+y
                    category = 'slot_add_sub_s'
                elif kind == 'sub':
                    out = x-y
                    category = 'slot_add_sub_s'
                elif kind in ('mul_cc', 'mul_cp'):
                    out = x*y
                    category = 'slot_mul_s'
                elif kind == 'rot':
                    out = np.roll(x, -step, axis=-1)
                    category = 'slot_rot_s'
                elif kind == 'neg':
                    out = -x
                    category = 'slot_other_s'
                elif kind == 'boot':
                    out = x.copy()
                    category = 'slot_other_s'
                else:
                    raise BackendError(f'Unknown operation {kind}')
                arithmetic = time.perf_counter()-operation
                expected = (self.batch, self.slots)
                if out.dtype != np.float64 or out.shape != expected or not out.flags.owndata:
                    value = MockExpr(self, out)
                elif not np.isfinite(out).all():
                    raise BackendError(f'Expected a finite array of shape {expected}')
                else:
                    value = self._owned_expr(out)
            self.times[category] += arithmetic
            self.times['errstate_and_finite_s'] += time.perf_counter()-started-arithmetic
            return self._record_node(value)
        except FloatingPointError as exc:
            raise BackendError('Mock arithmetic produced a nonfinite value') from exc


def probe_worker(program, weights, inputs, mode):
    from .. import transformer_validation as validation
    from ..domain_criteria import maximum_u
    from ..kernels import slots
    from ..planners import agent_tools
    from ..search_budget import SearchBudget

    budget = SearchBudget(schedule='r14m2', packed_validation=True)
    point_attributes = {point.key: point.attrs for point in validation.points(program)}
    measured = {}
    for exact in (True, False):
        timers = Timers()
        observations = []

        def observe(name, value, cfg):
            attrs = point_attributes[name]
            domain = attrs['domain']
            observations.append(dict(name=name, obs_min=float(value.min()), obs_max=float(value.max()),
                                     max_u=maximum_u(value, domain, fn=attrs.get('fn'), version='r8-v11')))

        def samples(op_id, role, values, mask):
            active = values if mask is None else values[np.broadcast_to(mask, values.shape)]
            if active.size:
                observations.append(dict(op=op_id, role=role, obs_min=float(active.min()),
                                         obs_max=float(active.max())))

        def inverse(op_id, role, values, result):
            product = values * result
            observations.append(dict(op=op_id, role=role, inv_min=float(product.min()),
                                     inv_max=float(product.max())))

        observe.sample_event = samples
        observe.inverse_event = inverse
        with ExitStack() as stack, budget.scoped():
            if mode == 'inst':
                def backend(slots, batch):
                    return InstrumentedPackedMockBackend(slots, batch, times=timers.seconds)

                stack.enter_context(patch.object(validation, 'validation_backend', lambda _: backend))
                timers.instrument(stack, validation, 'pack_inputs', 'input_pack_s')
                timers.instrument(stack, slots, 'memoize', 'const_and_diag_s')
                timers.instrument(stack, agent_tools, '_unpack', 'unpack_and_gc_s')
                timers.instrument(stack, validation, 'decode_outputs', 'unpack_and_gc_s')
                # Keep callback semantics identical; only the instrumented arm times them.
                def timed_callback(callback):
                    def timed(*args):
                        begin = time.perf_counter()
                        try:
                            return callback(*args)
                        finally:
                            timers.seconds['observer_domain_s'] += time.perf_counter()-begin

                    return timed

                observer = timed_callback(observe)
                observer.sample_event = timed_callback(samples)
                observer.inverse_event = timed_callback(inverse)
            else:
                observer = observe
            started = time.perf_counter()
            output = validation.execute(program, weights, inputs, engine='mock', exact=exact, observer=observer)
            wall = time.perf_counter()-started
        timing = {key: timers.seconds[key] for key in MOCK_FIELDS}
        timing.update(wall_s=wall, peak_rss_bytes=peak_rss())
        measured['exact' if exact else 'approx'] = dict(timing=timing, output=output.tolist(),
                                                       domain=observations, output_shape=list(output.shape))
    return measured


def probe_equivalence(light, inst, tolerance=1e-12):
    def difference(a, b):
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            return max((difference(a[key], b[key]) for key in a), default=0.)
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return max((difference(x, y) for x, y in zip(a, b)), default=0.)
        if type(a) in (int, float) and type(b) in (int, float):
            return abs(a-b) if math.isfinite(a) and math.isfinite(b) else math.inf
        return 0. if a == b else math.inf

    rows = {}
    for phase in ('exact', 'approx'):
        a, b = light[phase], inst[phase]
        x, y = np.asarray(a['output']), np.asarray(b['output'])
        output = (float(np.max(np.abs(x-y))) if x.shape == y.shape and x.size and
                  np.isfinite(x).all() and np.isfinite(y).all() else math.inf)
        domain = difference(a['domain'], b['domain'])
        rows[phase] = dict(passed=output <= tolerance and domain <= tolerance,
                           output_max_diff=output if math.isfinite(output) else None,
                           domain_max_diff=domain if math.isfinite(domain) else None)
    return rows


def peak_rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


def live_rss(pid):
    if sys.platform == 'darwin':
        buffer = (ctypes.c_uint64 * 12)()
        success = ctypes.CDLL(None).proc_pid_rusage(pid, 0, ctypes.byref(buffer))
        return buffer[8] if success == 0 else 0
    try:
        pages = int(Path(f'/proc/{pid}/statm').read_text().split()[1])
    except (FileNotFoundError, IndexError):
        return 0
    return pages * os.sysconf('SC_PAGE_SIZE')


def launch(args, report, label, mode, deadline):
    output = args.out.parent / f'{label}.json'
    started = time.monotonic()
    if started >= deadline:
        raise Stop(INCOMPLETE, f'{label} reached its dispatch deadline')
    command = [sys.executable, '-B', '-m', __spec__.name, '--model', str(args.model),
               '--source', str(args.source), '--history', str(args.history), '--out', str(output),
               '--worker', mode, '--started', str(started)]
    peak = task_peak = 0
    with output.with_suffix('.log').open('x') as log, subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT) as child:
        try:
            while child.poll() is None:
                worker = live_rss(child.pid)
                task = worker + live_rss(os.getpid())
                peak, task_peak = max(peak, worker), max(task_peak, task)
                report['max_worker_rss_bytes'] = max(report['max_worker_rss_bytes'], peak)
                report['max_task_rss_bytes'] = max(report['max_task_rss_bytes'], task_peak)
                if peak > RSS_LIMIT or task_peak > TOTAL_RSS_LIMIT:
                    raise Stop(RSS, f'{label} live worker RSS {peak}, combined RSS {task_peak}')
                if time.monotonic() >= deadline:
                    raise Stop(INCOMPLETE, f'{label} hit its absolute deadline')
                time.sleep(.08)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
        if child.returncode:
            raise Stop(INCOMPLETE, f'{label} exited {child.returncode}; see {log.name}')
    row = json.loads(output.read_text())
    peak = max(peak, row['peak_rss_bytes'])
    task_peak = max(task_peak, peak + live_rss(os.getpid()))
    report['max_worker_rss_bytes'] = max(report['max_worker_rss_bytes'], peak)
    report['max_task_rss_bytes'] = max(report['max_task_rss_bytes'], task_peak)
    if peak > RSS_LIMIT or task_peak > TOTAL_RSS_LIMIT:
        raise Stop(RSS, f'{label} worker peak {peak}, combined bound {task_peak}')
    row.update(peak_rss_bytes=peak, task_peak_rss_bytes=task_peak,
               worker_wall_s=time.monotonic()-started, artifact=output.name)
    print(f'{label} completed in {row["worker_wall_s"]:.2f}s', flush=True)
    return row


def quantiles(rows, fields):
    result = {}
    for key in fields:
        values = sorted(row[key] for row in rows)
        index = .95 * (len(values)-1)
        base = int(index)
        upper = min(base+1, len(values)-1)
        result[key] = dict(p50=statistics.median(values), p95=values[base]+(index-base)*(values[upper]-values[base]))
    return result


def drift_side(value, reference, limit=.2):
    if value < reference*(1-limit):
        return -1
    return 1 if value > reference*(1+limit) else 0


def should_stop_on_same_side(pairs, references):
    return (len(pairs) >= 2 and any(
        drift_side(pairs[0][key], reference) == drift_side(pairs[1][key], reference) != 0
        for key, reference in references.items()))


def cache_metrics(pair):
    off, on = (pair[mode]['timing'] for mode in ('off', 'on'))
    return dict(adjacent_off=off['adjacent_candidate_s'], adjacent_on=on['adjacent_candidate_s'],
                independent_replay_on=on['independent_replay_s'])


def record_gate(report, key, passed, observed, reference, limit, stop_code):
    report['gates'][key] = dict(passed=passed, observed=observed, reference=reference, limit=limit,
                                stop_code=stop_code)
    if passed is False:
        raise Stop(stop_code, key)


def gate_cache(report):
    pairs = report['cache_pairs']['pairs']
    complete = [pair for pair in pairs if 'equivalence_passed' in pair]
    if not complete:
        return
    expected = dict(boots_pred=10705, latency_pred_us=2822741948.0, baseline_boots=10705)
    numeric = all(pair['equivalence_passed'] and all(
        pair['equivalence_summary'][key] == value for key, value in expected.items()) for pair in complete)
    record_gate(report, 'G1_cache_numeric', (len(complete) == 3 or None) if numeric else False,
                [pair['equivalence_summary'] for pair in complete], expected, 'exact equality', NUMERIC)
    observations = [cache_metrics(pair) for pair in complete]
    if len(complete) == 3:
        summary = {mode: quantiles([pair[mode]['timing'] for pair in complete],
                                   COST_FIELDS + ('first_estimate_s', 'lower_s')) for mode in ('off', 'on')}
        report['cache_pairs']['summary_p50_p95'] = summary
        observed = {key: statistics.median(row[key] for row in observations) for key in CACHE_REFERENCE}
        record_gate(report, 'G3a_cache_drift',
                    all(not drift_side(observed[key], ref) for key, ref in CACHE_REFERENCE.items()),
                    observed, CACHE_REFERENCE, .2, DRIFT)
    else:
        record_gate(report, 'G3a_cache_drift',
                    False if should_stop_on_same_side(observations, CACHE_REFERENCE) else None,
                    observations, CACHE_REFERENCE, .2, DRIFT)


def anchor_numeric(row, history=None):
    exact, approx = row['exact_numeric'], row['approx_numeric']
    correct = (exact.get('ok') is True and exact['logit_max_diff'] <= 1e-9
               and approx['feasible'] is True and approx['total'] == approx['agree'] == 20
               and approx['n_diverged'] == 0 and row['backend'] == 'PackedMockBackend'
               and [batch['samples'] for batch in row['approx_batches']] == [10, 10])
    return correct and (history is None or all(
        approx[key] is not None and abs(approx[key]-history[key]) <= 1e-9 for key in ('max_u', 'logit_rel_err')))


def gate_mock(report, b_reference):
    anchors = report['full_mock_anchors']
    probes = report['short_mock_probes']
    numeric = {}
    for name in ('B_light', 'A_light'):
        if name in anchors:
            numeric[name] = bool(anchor_numeric(anchors[name], b_reference if name == 'B_light' else None))
    probe_checks = [pair['equivalence'] for pair in probes['pairs'] if 'equivalence' in pair]
    numeric.update({f'probe_pair_{index+1}': all(row['passed'] for row in observed.values())
                    for index, observed in enumerate(probe_checks)})
    tests_passed = report['exception_tests']['passed']
    numeric['exception_tests'] = tests_passed
    complete = len(probe_checks) == 3 and all(key in anchors for key in ('B_light', 'A_light'))
    record_gate(report, 'G2_mock_numeric', (True if complete else None) if all(numeric.values()) else False,
                numeric, {key: b_reference[key] for key in ('max_u', 'logit_rel_err')},
                dict(full_exact=1e-9, historic_b=1e-9, probe=1e-12, agree=20, n_diverged=0), NUMERIC)


def gate_anchor_drift(report, historical):
    anchors = report['full_mock_anchors']
    b = anchors['B_light']
    drift = {}
    for key, reference in MOCK_REFERENCE.items():
        prior = historical['walls'][key]
        drift[key] = dict(observed_s=b[key], historical_median_s=reference,
                          fractional_change=b[key]/reference-1.,
                          rules_fractional_change=b[key]/prior[0]-1.,
                          historical_range_s=[min(prior), max(prior)])
    anchors['env_drift_B_vs_hist'] = drift
    record_gate(report, 'G3b_mock_B_drift',
                all(not drift_side(b[key], ref) for key, ref in MOCK_REFERENCE.items()),
                drift, MOCK_REFERENCE, .2, DRIFT)


def gate_probes(report):
    probes = report['short_mock_probes']
    complete = [pair for pair in probes['pairs'] if 'overhead_ratio' in pair]
    rows = [pair['overhead_ratio'] for pair in complete]
    phases = ('exact', 'approx')
    if len(rows) == 3:
        observed = quantiles(rows, phases)
        probes['overhead_p50_p95'] = observed
        fields = tuple(key for key in MOCK_FIELDS if key not in ('wall_s', 'peak_rss_bytes'))
        probes['breakdown_share_p50_p95'] = {
            phase: quantiles([{key: pair['inst'][phase][key] / pair['inst'][phase]['wall_s']
                              for key in fields} for pair in complete], fields)
            for phase in phases}
        passed = all(observed[phase]['p50'] <= .35 for phase in phases)
    else:
        observed = rows
        passed = False if len(rows) >= 2 and any(rows[0][key] > .35 and rows[1][key] > .35
                                                  for key in phases) else None
    record_gate(report, 'G4_probe_overhead', passed, observed, 'light wall time', .35, OVERHEAD)


def historical_context(args):
    history = json.loads((args.history / 'ABLATION.json').read_text())
    manifest = history['manifest']
    command = manifest['command']
    flags = {'--program': args.source, '--model-dir': args.model, '--profile': 'qwen48',
             '--prompt-version': 'r8-v11', '--tune-rule': 'v8-6.24'}
    matches = all(flag in command and command[command.index(flag)+1] == str(value)
                  for flag, value in flags.items())
    if not matches or manifest.get('schedule') != 'r14m2' or manifest.get('packed_validation') is not True:
        raise Stop(NUMERIC, 'Saved ablation does not match the original packed held-out invocation')
    walls = dict(exact_wall_s=[], approx_wall_s=[])
    for name in ('rules', 'rank', 'combine'):
        terminal, = [row for row in history['arms'][name]['finalist_quality'] if row['engine'] == 'mock']
        tuning = json.loads((args.history / name / 'model-tuning.json').read_text())
        exact, = [row for row in tuning['history'] if row['phase'] == 'final_exact']
        if not (exact.get('passed') and terminal.get('passed') and terminal['total'] == 20):
            raise Stop(NUMERIC, f'Historical {name} lacks the required full packed validation')
        walls['exact_wall_s'].append(exact['seconds'])
        walls['approx_wall_s'].append(terminal['seconds'])
        if name == 'rules':
            b_reference = terminal
    return dict(b_reference=b_reference, walls=walls,
                compat=dict(matched_model_source_profile_rule=True, backend='PackedMockBackend',
                            exact_entry='validation.exact_check', approx_entry='transformer_tuner.measure_tuning',
                            exact_batch=[4], approx_batches=[10, 10],
                            batch_evidence='Original validation entry with MOCK_VAL_BATCH=10; historical logs record 20 outputs',
                            history_state='same worker after search', current_state='dedicated anchor worker'))


def initial_report():
    gates = {key: dict(passed=None, observed=None, reference=None, limit=None, stop_code=code)
             for key, code in (('G1_cache_numeric', NUMERIC), ('G2_mock_numeric', NUMERIC),
                               ('G3a_cache_drift', DRIFT), ('G3b_mock_B_drift', DRIFT),
                               ('G4_probe_overhead', OVERHEAD), ('G5_completeness_rss', INCOMPLETE))}
    return dict(status='running', admit_p1=False, diagnostic_only=True, budget_s=PROFILE_LIMIT,
                max_worker_rss_bytes=0, max_task_rss_bytes=0, total_task_rss_limit_bytes=TOTAL_RSS_LIMIT,
                cache_pool_limit_bytes=CACHE_LIMIT, env_threads=THREADS, workloads={}, warmup=None,
                cache_pairs=dict(completed_pairs=0, pairs=[]), full_mock_anchors={},
                short_mock_probes=dict(completed_pairs=0, pairs=[]), gates=gates, persist_s=0.)


def run(args):
    started = PROGRAM_STARTED
    report = initial_report()

    def checkpoint():
        report['elapsed_s'] = time.monotonic()-started
        report['persist_s'] += persist(args.out, report)

    def remaining_until(seconds):
        return started + seconds - time.monotonic()

    try:
        if any(os.environ.get(key) != value for key, value in THREADS.items()):
            raise Stop(INCOMPLETE, 'One-thread settings must be in force before importing NumPy')
        tests = args.tests_log.read_text().splitlines()
        report['exception_tests'] = dict(passed='OK' in tests and any(
            'test_probe_backend_preserves_overflow_and_nan' in line and line.endswith(' ... ok') for line in tests),
            path=str(args.tests_log))
        if not report['exception_tests']['passed']:
            raise Stop(NUMERIC, 'No passing P0 overflow/NaN regression record')
        a, adjacent, b, probe = prepare_programs(args)
        report['workloads'] = dict(A=dict(ops=len(a.ops), inv_iters=3, step_inv_iters=2),
                                   A_prime=dict(ops=len(adjacent.ops), inv_iters=2, step_inv_iters=2),
                                   B=dict(ops=len(b.ops), inv_iters=3, step_inv_iters=1,
                                          historical_ast_equal=True, historical_boots=10305),
                                   B_probe=dict(ops=len(probe.ops), last_line=12, outputs=['p0'],
                                                slots=probe.header.slots, samples=1, prefix_equal=True))
        history = historical_context(args)
        report['warmup'] = launch(args, report, 'warm-cost', 'warm', started+30)
        if report['warmup']['boots'] != 10705:
            raise Stop(NUMERIC, 'Warmup A differs from the 10,705-Boot reference')
        checkpoint()
        for number, order in enumerate(ORDERS, 1):
            pair = dict(order=order)
            full = {}
            report['cache_pairs']['pairs'].append(pair)
            for mode in order:
                if remaining_until(340) < 48 and remaining_until(720) < 370:
                    raise Stop(INCOMPLETE, 'Insufficient time to dispatch another cache arm')
                row = launch(args, report, f'cache-{number}-{mode}', mode, started+340)
                full[mode] = row.pop('equivalence')
                pair[mode] = row
                checkpoint()
            pair['equivalence_passed'] = full['off'] == full['on']
            observed = full['off']
            pair['equivalence_summary'] = {key: observed[key] for key in
                                           ('boots_pred', 'baseline_boots', 'latency_pred_us',
                                            'counts', 'distinct_consts', 'placement', 'replay')}
            pair['equivalence_summary'].update(substitutions=len(observed['substitutions']),
                                               outputs=len(observed['outputs']), cuts=len(observed['cuts']))
            report['cache_pairs']['completed_pairs'] = number
            gate_cache(report)
            checkpoint()
        for mode in ('B', 'A'):
            if remaining_until(700) < 155:
                raise Stop(INCOMPLETE, f'Insufficient time to dispatch anchor {mode}')
            row = launch(args, report, f'anchor-{mode}-light', f'anchor-{mode}', started+645)
            row['historical_entry_compat'] = history['compat']
            report['full_mock_anchors'][f'{mode}_light'] = row
            gate_mock(report, history['b_reference'])
            if mode == 'B':
                gate_anchor_drift(report, history)
            checkpoint()
        anchors = report['full_mock_anchors']
        anchors['candidate_delta_A_vs_B'] = {
            key: dict(delta_s=anchors['A_light'][key]-anchors['B_light'][key],
                      fraction=anchors['A_light'][key]/anchors['B_light'][key]-1.)
            for key in MOCK_REFERENCE}
        for number, order in enumerate((('light', 'inst'), ('inst', 'light'), ('light', 'inst')), 1):
            if remaining_until(700) < 18:
                raise Stop(INCOMPLETE, 'Insufficient time to dispatch another B_probe pair')
            pair = dict(order=order)
            full = {}
            report['short_mock_probes']['pairs'].append(pair)
            for mode in order:
                row = launch(args, report, f'probe-{number}-{mode}', mode, started+700)
                full[mode] = row['probe']
                pair[mode] = {phase: row['probe'][phase]['timing'] for phase in ('exact', 'approx')}
                pair[mode].update(artifact=row['artifact'], peak_rss_bytes=row['peak_rss_bytes'],
                                  worker_wall_s=row['worker_wall_s'])
                checkpoint()
            pair['equivalence'] = probe_equivalence(full['light'], full['inst'])
            pair['overhead_ratio'] = {phase: pair['inst'][phase]['wall_s']/pair['light'][phase]['wall_s']-1.
                                      for phase in ('exact', 'approx')}
            report['short_mock_probes']['completed_pairs'] = number
            gate_mock(report, history['b_reference'])
            gate_probes(report)
            checkpoint()
    except Stop as exc:
        report.update(status=exc.code, stop_detail=str(exc))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        report.update(status=INCOMPLETE, stop_detail=f'{type(exc).__name__}: {exc}')
    finally:
        resource_ok = (report['max_worker_rss_bytes'] <= RSS_LIMIT and
                       report['max_task_rss_bytes'] <= TOTAL_RSS_LIMIT and report['status'] != RSS)
        counts = dict(warmup=int(report['warmup'] is not None),
                      cache=report['cache_pairs']['completed_pairs'],
                      anchors=sum(key in report['full_mock_anchors'] for key in ('A_light','B_light')),
                      probes=report['short_mock_probes']['completed_pairs'])
        expected = dict(warmup=1, cache=3, anchors=2, probes=3)
        report['gates']['G5_completeness_rss'] = dict(
            passed=counts == expected and resource_ok and remaining_until(720) >= 0,
            observed=dict(counts=counts, worker_rss=report['max_worker_rss_bytes'],
                          task_rss=report['max_task_rss_bytes'], completed_at_s=time.monotonic()-started),
            reference=expected, limit=dict(wall_s=720, worker_rss=RSS_LIMIT, task_rss=TOTAL_RSS_LIMIT),
            stop_code=INCOMPLETE if resource_ok else RSS)
        if report['status'] == 'running':
            if all(gate['passed'] is True for gate in report['gates'].values()):
                report.update(status=PASS, admit_p1=True, diagnostic_only=False)
            else:
                report.update(status=INCOMPLETE, stop_detail='Gate table is incomplete')
        checkpoint()
        if remaining_until(720) < 0:
            report['gates']['G5_completeness_rss']['passed'] = False
            if report['status'] == PASS:
                report.update(status=INCOMPLETE, admit_p1=False, diagnostic_only=True,
                              stop_detail='Absolute clock expired during final persistence')
        report['elapsed_s'] = time.monotonic()-started
        persist(args.out, report)
    print(f'P0 {report["status"]} in {report["elapsed_s"]:.2f}s', flush=True)
    return int(report['status'] != PASS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'source', 'history', 'out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--tests-log', type=Path)
    parser.add_argument('--worker', choices=('warm', 'off', 'on', 'anchor-A', 'anchor-B', 'light', 'inst'))
    parser.add_argument('--started', type=float)
    args = parser.parse_args()
    if args.worker is None:
        if args.tests_log is None or args.out.exists():
            parser.error('Require a test log and a new output file')
        return run(args)

    from ..cost import PROFILES
    from ..models.info import ModelInfo
    from ..toolchain import boot_window_rule

    info = ModelInfo.load(args.model)
    if info.task != 'classification' or boot_window_rule() != 'r121' or (
            PROFILES['qwen48']['boot_normalization_levels'] != 0):
        raise ValueError('Expected original BERT with the R121 placement profile')
    a, adjacent, b, probe = prepare_programs(args)
    mode = args.worker
    if mode in ('warm', 'off', 'on'):
        result = cost_worker(info, a, adjacent, mode, args.started, warm=mode == 'warm')
    else:
        ctx = mock_context(info, args)
        if mode.startswith('anchor-'):
            result = anchor_worker(ctx, b if mode == 'anchor-B' else a)
        else:
            inputs = {key: value[:1] for key, value in ctx.val_inputs.items()}
            result = dict(probe=probe_worker(probe, ctx.weights, inputs, mode))
    result['peak_rss_bytes'] = peak_rss()
    persist(args.out, result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""E5b: bootstrap placement on PT-DSL statement and kernel-stage boundaries.

Every DAG node carries a label (statement order, stage order within the statement, multiplicative depth within
the stage). A cut lies between two consecutive labels. At a cut, every ciphertext produced before it, read after
it and already multiplied since its last refresh is bootstrapped; values that were not multiplied pass the cut
(DaCapo's bypass). After a cut every live ciphertext is then at boot_out_level, so the cheapest placement up to a
cut depends only on the previous cut: a dynamic program over cuts with exact level and latency simulation.
A generic pruning pass then drops single bootstraps that a fixed plan does not need; it applies to any plan.
"""

from array import array
from dataclasses import dataclass, replace
from functools import lru_cache
import heapq
import math
import time

from .backends.gpu_scale import NativeScaleModel
from .backends.refresh import LadderScaleModel
from .placement import Placement, _input_only
from .search_budget import check_deadline, current_search


MUL = ("mul_cc", "mul_cp")


class StageOrderError(Exception):
    pass


@dataclass
class Model:
    """Latency and level rules shared with placement.depth_dp (absolute levels index the latency table)."""
    table: dict
    input_level: int
    boot_in_level: int
    boot_out_level: int
    mul_levels: int = 1
    mul_cp_levels: int | None = None
    boot_align_drop: int = 0
    scale_model: NativeScaleModel | LadderScaleModel | None = None
    s2c_range_cap: float | None = None
    atten_noise_weight: float = 0.0
    mul_cp_rescale_weight: float = 1.0

    def __post_init__(self):
        if self.mul_cp_levels is None:
            self.mul_cp_levels = self.mul_levels

    def mul_drop(self, kind):
        return self.mul_levels if kind == 'mul_cc' else self.mul_cp_levels if kind == 'mul_cp' else 0

    @property
    def add_align_drop(self):
        return self.boot_align_drop if self.s2c_range_cap is None else 0

    @property
    def boot_us(self):
        return self.table["bootstrap_single"][self.boot_in_level]

    def boot_weight(self, k):
        return self.boot_us * (1.0 + self.atten_noise_weight * ((1 << k) - 1))

    def op_latency(self, kind, ciphers, level, *, align_drop=0):
        if kind in MUL:
            key = "mul_double" if kind == "mul_cc" else "mul_single"
            rescale_weight = self.mul_cp_rescale_weight if kind == "mul_cp" else 1.0
            return self.table[key][level] + rescale_weight * self.mul_drop(kind) * self.table["rescale_single"][level]
        key = ("rotate_single" if kind == "rot" else "negate_single" if kind == "neg"
               else "add_double" if ciphers == 2 else "add_single")
        latency = self.table[key][level]
        if align_drop:
            latency += align_drop * (self.table['mul_single'][level] + self.table['rescale_single'][level])
        return latency


def model_for(profile="qwen48", *, require_stage_cut=True, boot_range_cap=None, atten_noise_weight=0.0,
              latency_model="profile"):
    from .cost import PROFILES, load_latency
    config = PROFILES[profile]
    if latency_model not in ("profile", "a800_linear", "a800_linear_lazy"):
        raise ValueError("Unknown placement latency model")
    s2c = config.get('scale_mode') in ('s2c_v4', 's2c_ladder')
    if latency_model != "profile" and not s2c:
        raise ValueError("The A800 linear latency model requires an S2C profile")
    if (type(atten_noise_weight) not in (int, float) or not math.isfinite(atten_noise_weight)
            or atten_noise_weight < 0):
        raise ValueError('Attenuation noise weight must be finite and nonnegative')
    if require_stage_cut and config.get("boot_normalization_levels", 1) != 0:
        raise StageOrderError("stage-cut placement models a bootstrap window without normalization levels")
    native = None
    if config.get('scale_mode') == 'native':
        native = NativeScaleModel(tuple(config['rns_moduli']), config['boot_in_level'],
                                  config['boot_out_level'], config['default_scale_log2'],
                                  config['boot_scale_log2'])
    elif config.get('scale_mode') == 's2c_ladder':
        native = LadderScaleModel(config['boot_in_level'], config['boot_out_level'])
    table = load_latency(profile)
    if latency_model != "profile":
        n = len(table["rotate_single"])
        additions = [max(10.0, 10.0 + 4.0 * level) for level in range(n)]
        table = dict(table,
                     rotate_single=[max(50.0, 60.0 * (level + 1)) for level in range(n)],
                     mul_double=[max(50.0, 120.0 + 70.0 * level) for level in range(n)],
                     mul_single=[max(20.0, 10.0 + 6.0 * level) for level in range(n)],
                     rescale_single=[max(30.0, 40.0 + 55.0 * level) for level in range(n)],
                     add_double=additions, add_single=additions, negate_single=additions,
                     bootstrap_single=[34200.0 if n > 45 else 20500.0] * len(table["bootstrap_single"]))
    model = Model(table, config["input_level"], config["boot_in_level"], config["boot_out_level"],
                  config.get("mul_levels", 1), config.get('mul_cp_levels'), config.get('boot_align_drop', 0), native,
                  config.get('boot_range_cap') if s2c else None, atten_noise_weight,
                  mul_cp_rescale_weight=0.15 if latency_model == "a800_linear_lazy" else 1.0)
    if boot_range_cap is None:
        return model
    if ((native is None and not s2c) or type(boot_range_cap) not in (float, int)
            or not 0 < boot_range_cap <= 0.95 or not math.isfinite(boot_range_cap)):
        raise ValueError('Boot range cap requires a native profile and a finite number in (0, 0.95]')
    if s2c:
        return replace(model, s2c_range_cap=boot_range_cap)
    return replace(model, scale_model=replace(native, boot_range_cap=boot_range_cap))


def s2c_attenuation_k(peak, cap):
    if not math.isfinite(peak) or peak < 0:
        raise ValueError('Expected a finite nonnegative Boot peak')
    if peak <= cap:
        return 0
    if peak > math.ldexp(cap, 28):
        return None  # S28 cannot encode an exact 2**-k above k=28.
    k = math.ceil(math.log2(peak / cap))
    return k + (math.ldexp(peak, -k) > cap)


def _s2c_boot_minimums(model, size, node_peaks, boot_atten_k):
    if model.s2c_range_cap is None:
        return None
    ks = _attenuation(model, size, node_peaks, boot_atten_k)
    return [math.inf if k < 0 else model.boot_in_level + (model.boot_align_drop if k else 0) for k in ks]


def _users(dag):
    n = len(dag.kind)
    users = [[] for _ in range(n)]
    for nid, args in enumerate(dag.args):
        if nid % 2048 == 0:
            check_deadline()
        for arg in set(args):
            users[arg].append(nid)
    for value in dag._outputs or []:
        users[value.nid].append(n)
    return users


def labels(dag, recorder):
    """(statement, stage, depth within the stage) per finalized node, from the recorder's creation stages."""
    remap = getattr(dag, "remap", None)
    n = len(dag.kind)
    stages = [None]*n
    for old, stage in enumerate(recorder.node_stage):
        if old % 2048 == 0:
            check_deadline()
        new = old if remap is None else remap.get(old)
        if new is not None:
            stages[new] = stage
    if any(stage is None for stage in stages):
        raise StageOrderError("A DAG node has no recorded stage")
    local = [0]*n
    for nid, (kind, args) in enumerate(zip(dag.kind, dag.args)):
        if nid % 2048 == 0:
            check_deadline()
        depth = max((local[arg] for arg in args if stages[arg] == stages[nid]), default=0)
        local[nid] = depth+(kind in MUL)
    return [(stage[0], stage[1], depth) for stage, depth in zip(stages, local)]


def _attenuation(model, size, node_peaks, boot_atten_k):
    scale = model.scale_model
    if boot_atten_k is not None:
        return array('b', (boot_atten_k.get(i, boot_atten_k.get(str(i), 0)) for i in range(size)))
    if node_peaks is None:
        return array('b', [0]) * size
    if len(node_peaks) != size:
        raise StageOrderError('Calibration peaks do not match the DAG')
    if model.s2c_range_cap is not None:
        return array('b', (-1 if (k := s2c_attenuation_k(p, model.s2c_range_cap)) is None else k
                           for p in node_peaks))
    return array('b', (-1 if (k := scale.boot_atten_k(p)) is None else k for p in node_peaks))


def _attenuation_objective(placement, model, ks):
    total = sum(1 << ks[node] for node in placement.boot_nodes)
    return placement.latency_us + model.atten_noise_weight * model.boot_us * (total - placement.boots), total


def _native_price(model):
    @lru_cache(maxsize=16384)
    def transition(kind, l1, s1, l2=None, s2=None):
        return model.scale_model.operation(kind, l1, s1, l2, s2, table=model.table)
    return transition


def _native_extra(model, state, k, boot, output_count, output_refreshed, *, post_boot_drop=0):
    native = model.scale_model
    level, scale = state
    cost = 0.0
    input_type = None
    if boot:
        alignment = native.plan_boot_align(level, scale, atten_k=None if k < 0 else k)
        if alignment is None:
            return None
        input_type = alignment[:2]
        cost += model.boot_us + native.boot_wrapper_latency(model.table, level, alignment[2], k)
    if output_count:
        out_l, out_s = (model.boot_out_level - post_boot_drop, native.boot_scale) if output_refreshed else state
        alignment = native.plan_output_align(out_l, out_s)
        if alignment is None:
            return None
        cost += output_count * native.align_latency(model.table, out_l, alignment[2])
    return cost, input_type


def _simulate_native(dag, refreshed, model, *, node_peaks=None, boot_atten_k=None,
                     post_boot_level_drop_sites=None):
    n = len(dag.kind)
    level, scale, latency = array('i', [0])*n, array('d', [0])*n, array('d', [0])*n
    native = model.scale_model
    entry, reset = (model.input_level, native.waterline), (model.boot_out_level, native.boot_scale)
    dropped_reset = (model.boot_out_level - 1, native.boot_scale)
    drop_sites = frozenset() if post_boot_level_drop_sites is None else post_boot_level_drop_sites
    transition = _native_price(model)
    ks = _attenuation(model, n, node_peaks, boot_atten_k)
    outputs = {}
    for item in dag._outputs or ():
        outputs[item.nid] = outputs.get(item.nid, 0) + 1
    boot_types = {}
    for nid, (kind, args) in enumerate(zip(dag.kind, dag.args)):
        if nid % 2048 == 0:
            check_deadline()
        if kind == 'input':
            state = entry
        else:
            operands = ((dropped_reset if arg in drop_sites else reset)
                        if nid in refreshed.get(arg, ()) else (level[arg], scale[arg])
                        for arg in args)
            result = transition(kind, *(x for operand in operands for x in operand))
            if result is None:
                return None
            state = result[:2]
            latency[nid] = result[2]
        level[nid], scale[nid] = state
        readers = refreshed.get(nid, ())
        if readers or nid in outputs:
            extra = _native_extra(model, state, ks[nid], bool(readers), outputs.get(nid, 0), n in readers,
                                  post_boot_drop=int(nid in drop_sites))
            if extra is None:
                return None
            latency[nid] += extra[0]
            if extra[1] is not None:
                boot_types[nid] = extra[1]
    return level, scale, latency, boot_types


def select_feasible_fused_mask_sites(dag, refreshed, model, boot_atten_k) -> frozenset[int]:
    """Keep a deterministic maximal subset of the attenuated Boot sites."""
    candidates = sorted(int(node) for node, k in boot_atten_k.items() if k >= 1 and refreshed.get(int(node)))
    accepted = set()

    def feasible(sites):
        return _simulate_native(dag, refreshed, model, boot_atten_k=boot_atten_k,
                                post_boot_level_drop_sites=sites) is not None

    def admit(nodes):
        combined = accepted.union(nodes)
        if feasible(combined):
            accepted.update(nodes)
        elif len(nodes) > 1:
            middle = len(nodes) // 2
            admit(nodes[:middle])
            admit(nodes[middle:])

    if candidates:
        admit(candidates)
    return frozenset(accepted)


def simulate(dag, refreshed, model, *, node_peaks=None, boot_atten_k=None):
    """Exact levels and latency of a fixed plan: refreshed[v] is the set of users reading v's bootstrap."""
    if model.scale_model is not None:
        result = _simulate_native(dag, refreshed, model, node_peaks=node_peaks, boot_atten_k=boot_atten_k)
        return None if result is None else (result[0], result[2])
    n = len(dag.kind)
    level, latency = [0]*n, [0.0]*n
    in_only = _input_only(dag) if model.add_align_drop else None
    boot_min = _s2c_boot_minimums(model, n, node_peaks, boot_atten_k)
    for nid, (kind, args) in enumerate(zip(dag.kind, dag.args)):
        if nid % 2048 == 0:
            check_deadline()
        if kind == "input":
            level[nid] = model.input_level
            continue
        current = min(model.boot_out_level if nid in refreshed.get(arg, ()) else level[arg] for arg in args)
        align = 0
        if in_only is not None and current == model.boot_out_level and kind in ('add', 'sub') and len(args) == 2:
            left, right = args
            if (in_only[left] and nid not in refreshed.get(left, ())) != (in_only[right] and nid not in refreshed.get(right, ())):
                align = model.add_align_drop
        level[nid] = current-model.mul_drop(kind)-align
        if level[nid] < model.boot_in_level:
            return None
        latency[nid] = model.op_latency(kind, len(args), current, align_drop=align)
    if boot_min is not None and any(level[nid] < boot_min[nid] for nid in refreshed):
        return None
    return level, latency


def as_placement(dag, refreshed, model, *, cuts, max_depth, node_peaks=None, boot_atten_k=None):
    if model.scale_model is not None:
        result = _simulate_native(dag, refreshed, model, node_peaks=node_peaks, boot_atten_k=boot_atten_k)
        if result is None:
            raise StageOrderError("Native scale or Boot alignment is infeasible")
        costs = {nid: x for nid, x in enumerate(result[2]) if x}
        return Placement(list(cuts), len(cuts), len(refreshed), sum(costs.values()), sorted(refreshed),
                         costs, max_depth, {nid: sorted(readers) for nid, readers in refreshed.items()})
    result = simulate(dag, refreshed, model, node_peaks=node_peaks, boot_atten_k=boot_atten_k)
    return _placement_from_simulation(refreshed, model, cuts, max_depth, result)


def _placement_from_simulation(refreshed, model, cuts, max_depth, result):
    if result is None:
        raise StageOrderError("Plan is infeasible")
    _, latency = result
    node_latency = {nid: value for nid, value in enumerate(latency) if value}
    for value in refreshed:
        node_latency[value] = node_latency.get(value, 0)+model.boot_us
    total = sum(latency)+len(refreshed)*model.boot_us
    return Placement(list(cuts), len(cuts), len(refreshed), total, sorted(refreshed), node_latency, max_depth,
                     {value: sorted(users) for value, users in refreshed.items()})


def _stage_rows(budget, groups, kind, args, last_use, model, in_only=None):
    """Prepare reusable transitions for large labels, with graph-local node ids."""
    if budget is None or not budget.reuse:
        return {}
    capacity = 32_768
    result = {}
    cache = budget.row_cache
    context = (model.boot_in_level, model.boot_out_level, model.mul_levels, model.mul_cp_levels,
               model.boot_align_drop, model.mul_cp_rescale_weight,
               tuple((name, tuple(values)) for name, values in sorted(model.table.items())))
    for label, group in enumerate(groups):
        if not 32 <= len(group) <= min(capacity, 4096):
            continue
        check_deadline()
        local = {nid: i for i, nid in enumerate(group)}
        external = {}
        rows = []
        for nid in group:
            refs = tuple(local[arg] if arg in local else -1-external.setdefault(arg, len(external))
                         for arg in args[nid])
            row = (kind[nid], refs, max(0, last_use[nid]-label))
            if in_only is not None:
                row += (tuple(in_only[arg] for arg in args[nid]),)
            rows.append(row)
        signature = (context, tuple(rows))
        size = len(group)
        if signature not in cache:
            cache[signature] = (size, {})
        cache.move_to_end(signature)
        _, transitions = cache[signature]
        result[label] = (tuple(external), transitions)
        capacity -= size
        while sum(entry[0] for entry in cache.values()) > 32_768 or len(cache) > 128:
            cache.popitem(last=False)
    return result


def stage_cut(dag, node_labels, model, *, max_depth=0, time_limit=600.0, users=None, node_peaks=None):
    """Cheapest refresh-all-touched placement over label cuts; returns (Placement, stats)."""
    if model.input_level != model.boot_out_level:
        raise StageOrderError("stage-cut assumes inputs enter at boot_out_level")
    started = time.monotonic()
    n = len(dag.kind)
    kind, args = dag.kind, dag.args
    distinct = sorted({node_labels[nid] for nid in range(n) if kind[nid] != "input"})
    index = {label: i for i, label in enumerate(distinct)}
    m = len(distinct)
    li = [-1 if kind[nid] == "input" else index[node_labels[nid]] for nid in range(n)]
    if users is None:
        users = _users(dag)
    for nid in range(n):
        if nid % 2048 == 0:
            check_deadline()
        for arg in args[nid]:
            if li[arg] > li[nid]:
                raise StageOrderError(f"Node {nid} reads node {arg} from a later stage label")
    last_use = [max((m if user == n else li[user] for user in users[nid]), default=-2) for nid in range(n)]
    groups = [[] for _ in range(m)]
    for nid in range(n):
        if li[nid] >= 0:
            groups[li[nid]].append(nid)
    if model.scale_model is not None:
        scanner = (_stage_cut_s2c_ladder if isinstance(model.scale_model, LadderScaleModel)
                   else _stage_cut_native)
        return scanner(dag, model, distinct, li, groups, last_use, users,
                       max_depth, started, time_limit, node_peaks)
    drop = bytearray(model.mul_drop(k) for k in kind)
    top, low, boot = model.boot_out_level, model.boot_in_level, model.boot_us
    in_only = _input_only(dag) if model.add_align_drop else None
    boot_min = _s2c_boot_minimums(model, n, node_peaks, None)
    align = bytearray(n)
    if in_only is not None:
        # Values still at the input scale are at the top and never refreshed by a cut.
        for nid, (node_kind, operands) in enumerate(zip(kind, args)):
            if node_kind in ('add', 'sub') and len(operands) == 2 and in_only[operands[0]] != in_only[operands[1]]:
                align[nid] = model.add_align_drop
    price = {}
    tables = []
    for nid, node_kind in enumerate(kind):
        if nid % 2048 == 0:
            check_deadline()
        if node_kind == "input":
            tables.append(None)
            continue
        key = node_kind, len(args[nid]), align[nid]
        if key not in price:
            price[key] = tuple(model.op_latency(node_kind, len(args[nid]), level,
                                                align_drop=align[nid] if level == top else 0)
                               for level in range(low, top+1))
        tables.append(price[key])
    best, prev = [math.inf]*m, [None]*m
    best_end, prev_end = math.inf, None
    level = [0]*n
    work = visits = starts = 0
    budget = current_search()
    ks = (_attenuation(model, n, node_peaks, None)
          if model.atten_noise_weight and model.s2c_range_cap is not None and node_peaks is not None else None)
    boot_costs = [model.boot_weight(max(0, k)) for k in ks] if ks is not None else None
    stage_rows = _stage_rows(budget, groups, kind, args, last_use, model, in_only) if boot_min is None else {}

    def scan(a, base, record):
        """Advance from cut a (after label a; -1 is the start); report each reachable boundary."""
        nonlocal work, visits, starts
        starts += 1
        accumulated, alive, expire = 0.0, 0, {}
        alive_cost, cost_expire = 0.0, {}
        invalid_until = -1
        entry = model.input_level if a < 0 else top
        for label in range(a+1, m):
            group = groups[label]
            row = stage_rows.get(label)
            new_expirations = expire
            if row is not None:
                external, transitions = row
                # Include the running float in the key. Summing a cached
                # stage subtotal would change rounding and could change a tie.
                state = (tuple(entry if li[nid] <= a else level[nid] for nid in external), accumulated)
                transition = transitions.get(state)
                if transition is not None:
                    budget.counts["stage_row_cache_hits"] += 1
                    budget.counts["stage_row_reused_nodes"] += len(group)
                    accumulated, new_levels, expirations = transition
                    for nid, value in zip(group, new_levels):
                        level[nid] = value
                    for offset, count in expirations:
                        end = label+offset
                        alive += count
                        expire[end] = expire.get(end, 0)+count
                    work += len(group)
                    alive -= expire.pop(label, 0)
                    record(label, base+accumulated, alive)
                    continue
                budget.counts["stage_row_cache_misses"] += 1
                new_expirations = {}
            for nid in group:
                visits += 1
                if budget is not None and visits % 2048 == 0:
                    check_deadline()
                operands = args[nid]
                if len(operands) == 2:
                    left, right = operands
                    current = min(entry if li[left] <= a else level[left],
                                  entry if li[right] <= a else level[right])
                elif len(operands) == 1:
                    arg, = operands
                    current = entry if li[arg] <= a else level[arg]
                else:
                    current = min(entry if li[arg] <= a else level[arg] for arg in operands)
                result_level = current-drop[nid]-(align[nid] if current == top else 0)
                if result_level < low:
                    return
                accumulated += tables[nid][current-low]
                level[nid] = result_level
                if result_level < top and last_use[nid] > label:
                    if boot_min is not None and result_level < boot_min[nid]:
                        invalid_until = max(invalid_until, last_use[nid])
                    alive += 1
                    end = last_use[nid]
                    new_expirations[end] = new_expirations.get(end, 0)+1
                    if boot_costs is not None:
                        cost = boot_costs[nid]
                        alive_cost += cost
                        cost_expire[end] = cost_expire.get(end, 0.0) + cost
            if row is not None:
                for end, count in new_expirations.items():
                    expire[end] = expire.get(end, 0)+count
                if len(transitions) >= 4:
                    transitions.pop(next(iter(transitions)))
                transitions[state] = (accumulated, tuple(level[nid] for nid in group),
                                      tuple((end-label, count) for end, count in new_expirations.items()))
            work += len(group)
            alive -= expire.pop(label, 0)
            alive_cost -= cost_expire.pop(label, 0.0)
            if label == m - 1 or label >= invalid_until:
                record(label, base+accumulated, alive, alive_cost if boot_costs is not None else None)

    for a in range(-1, m-1):
        check_deadline()
        base = 0.0 if a < 0 else best[a]
        if base == math.inf:
            continue

        def record(label, cost, alive, alive_cost=None, a=a):
            nonlocal best_end, prev_end
            if label == m-1:
                if cost < best_end:
                    best_end, prev_end = cost, a
            else:
                cut_cost = cost + (alive * boot if alive_cost is None else alive_cost)
                if cut_cost < best[label]:
                    best[label], prev[label] = cut_cost, a

        scan(a, base, record)
        if time.monotonic()-started > time_limit:
            raise TimeoutError(f"stage-cut exceeded {time_limit} s at cut {a} of {m}")
    if prev_end is None:
        raise StageOrderError("No feasible stage-cut placement")
    cuts, a = [], prev_end
    while a is not None and a >= 0:
        cuts.append(a)
        a = prev[a]
    cuts.reverse()
    dp_s = time.monotonic()-started
    # Refreshed values of the chosen segments, from the same simulation.
    refreshed, bounds = {}, [-1]+cuts
    for start, cut in zip(bounds, cuts):
        check_deadline()
        produced = []
        entry = model.input_level if start < 0 else top
        for label in range(start+1, cut+1):
            for nid in groups[label]:
                current = min(entry if li[arg] <= start else level[arg] for arg in args[nid])
                level[nid] = current-drop[nid]-(align[nid] if current == top else 0)
                produced.append(nid)
        for nid in produced:
            if level[nid] < top and last_use[nid] > cut:
                refreshed[nid] = {user for user in users[nid] if (m if user == n else li[user]) > cut}
    placement = as_placement(dag, refreshed, model, cuts=[distinct[c] for c in cuts], max_depth=max_depth,
                             node_peaks=node_peaks)
    objective = placement.latency_us if ks is None else _attenuation_objective(placement, model, ks)[0]
    if not math.isclose(objective, best_end, rel_tol=1e-9, abs_tol=1e-3):
        raise StageOrderError(f"stage-cut objective {best_end} differs from its plan simulation {objective}")
    stats = dict(labels=m, cuts=len(cuts), dp_s=dp_s, total_s=time.monotonic()-started, node_steps=work)
    if ks is not None:
        stats['objective_us'] = best_end
    if budget is not None:
        budget.counts["stage_cut_node_visits"] += visits
        budget.counts["stage_cut_scans"] += starts
        stats.update(node_visits=visits, scans=starts)
    return placement, stats


def _stage_cut_s2c_ladder(*args):
    return _stage_cut_native(*args, weighted_attenuation=True)


def _stage_cut_native(dag, model, labels, li, groups, last_use, users, max_depth, started,
                      time_limit, node_peaks, *, weighted_attenuation=False):
    n, m = len(dag.kind), len(groups)
    k = _attenuation(model, n, node_peaks, None)
    native = model.scale_model
    in_only = _input_only(dag)
    lv, sc = array('i', [0])*n, array('d', [0])*n
    transition = _native_price(model)
    best, prev = [math.inf]*m, [None]*m
    best_end, prev_end = math.inf, None
    output_nodes = [item.nid for item in dag._outputs or ()]
    work = scans = 0

    def state(nid, a):
        if li[nid] <= a:
            return model.boot_out_level, native.waterline if in_only[nid] else native.boot_scale
        return lv[nid], sc[nid]

    @lru_cache(maxsize=16384)
    def boot_price(level, scale, attenuation):
        extra = _native_extra(model, (level, scale), attenuation, True, 0, False)
        if extra is None:
            return None
        penalty = model.boot_weight(attenuation) - model.boot_us if weighted_attenuation else 0
        return extra[0] + penalty

    def advance(nid, a):
        args = dag.args[nid]
        left = state(args[0], a)
        return (transition(dag.kind[nid], *left, *state(args[1], a)) if len(args) == 2
                else transition(dag.kind[nid], *left))

    if not m:
        place = as_placement(dag, {}, model, cuts=[], max_depth=max_depth, node_peaks=node_peaks)
        return place, dict(labels=0, cuts=0, dp_s=0.0, total_s=time.monotonic()-started, node_steps=0)

    for a in range(-1, m-1):
        check_deadline()
        base = 0.0 if a < 0 else best[a]
        if not math.isfinite(base):
            continue
        scans += 1
        price, alive, invalid_until = base, 0.0, -1
        expires = {}
        feasible = True
        for lab in range(a+1, m):
            for nid in groups[lab]:
                work += 1
                if work % 2048 == 0:
                    check_deadline()
                    if time.monotonic()-started > time_limit:
                        raise TimeoutError(f"stage-cut exceeded {time_limit} s at cut {a} of {m}")
                result = advance(nid, a)
                if result is None:
                    feasible = False
                    break
                lv[nid], sc[nid], cost = result
                price += cost
                end = last_use[nid]
                if lab < m-1 and end > lab and not in_only[nid]:
                    cost = boot_price(lv[nid], sc[nid], k[nid])
                    if cost is None:
                        invalid_until = max(invalid_until, end-1)
                    else:
                        alive += cost
                        expires[end] = expires.get(end, 0.0) + cost
            if not feasible:
                break
            if lab == m-1:
                end_cost = price
                for oid in output_nodes:
                    level, scale = state(oid, a)
                    alignment = native.plan_output_align(level, scale)
                    if alignment is None:
                        end_cost = math.inf
                        break
                    end_cost += native.align_latency(model.table, level, alignment[2])
                if end_cost < best_end:
                    best_end, prev_end = end_cost, a
            else:
                alive -= expires.pop(lab, 0.0)
                if lab > invalid_until and price + alive < best[lab]:
                    best[lab], prev[lab] = price + alive, a
        if time.monotonic()-started > time_limit:
            raise TimeoutError(f"stage-cut exceeded {time_limit} s at cut {a} of {m}")

    if prev_end is None:
        raise StageOrderError("No feasible native stage-cut placement")
    cuts, a = [], prev_end
    while a >= 0:
        cuts.append(a)
        a = prev[a]
    cuts.reverse()
    dp_s = time.monotonic()-started
    refreshed = {}
    for a, cut in zip([-1]+cuts, cuts):
        for lab in range(a+1, cut+1):
            for nid in groups[lab]:
                if not in_only[nid] and last_use[nid] > cut:
                    refreshed[nid] = {user for user in users[nid] if user == n or li[user] > cut}
    del lv, sc
    placement = as_placement(dag, refreshed, model, cuts=[labels[c] for c in cuts],
                             max_depth=max_depth, node_peaks=node_peaks)
    objective = _attenuation_objective(placement, model, k)[0] if weighted_attenuation else placement.latency_us
    if not math.isclose(objective, best_end, rel_tol=1e-9, abs_tol=1e-3):
        raise StageOrderError(f"Native stage-cut objective {best_end} differs from its plan simulation {objective}")
    stats = dict(labels=m, cuts=len(cuts), dp_s=dp_s, total_s=time.monotonic()-started,
                 node_steps=work, node_visits=work, scans=scans)
    if weighted_attenuation:
        stats['best_end'] = best_end
    return placement, stats


def _prune_native(dag, placement, model, passes, region_limit, users, node_peaks, boot_atten_k):
    started = time.monotonic()
    native = model.scale_model
    n = len(dag.kind)
    refreshed = {v: set(u) for v, u in placement.refreshed_uses.items()}
    result = _simulate_native(dag, refreshed, model, node_peaks=node_peaks, boot_atten_k=boot_atten_k)
    if result is None:
        raise StageOrderError('Plan to prune is infeasible')
    level, scale, latency, _ = result
    ks = _attenuation(model, n, node_peaks, boot_atten_k)
    reset = model.boot_out_level, native.boot_scale
    transition = _native_price(model)
    outputs = {}
    for val in dag._outputs or ():
        outputs[val.nid] = outputs.get(val.nid, 0) + 1
    if users is None:
        users = _users(dag)
    removed = trials = pops = 0
    for _ in range(passes):
        before = removed
        for value in sorted(refreshed, key=lambda v: (len(refreshed[v]), v)):
            trials += 1
            if trials % 32 == 1:
                check_deadline()
            readers = refreshed[value]
            heap = sorted(u for u in readers if u != n)
            queued = set(heap)
            updates, costs = {}, {}
            old = _native_extra(model, (level[value], scale[value]), ks[value], True,
                                outputs.get(value, 0), n in readers)
            new = _native_extra(model, (level[value], scale[value]), ks[value], False,
                                outputs.get(value, 0), False)
            if new is None:
                continue
            costs[value] = latency[value] - old[0] + new[0]
            steps, feasible = 0, True
            while heap:
                nid = heapq.heappop(heap)
                steps += 1
                pops += 1
                if pops % 2048 == 0:
                    check_deadline()
                if steps > region_limit:
                    feasible = False
                    break
                args = dag.args[nid]
                states = (reset if arg != value and nid in refreshed.get(arg, ()) else
                          updates.get(arg, (level[arg], scale[arg])) for arg in args)
                op = transition(dag.kind[nid], *(x for state in states for x in state))
                if op is None:
                    feasible = False
                    break
                child_readers = refreshed.get(nid, ())
                extra = _native_extra(model, op[:2], ks[nid], bool(child_readers),
                                      outputs.get(nid, 0), n in child_readers)
                if extra is None:
                    feasible = False
                    break
                costs[nid] = op[2] + extra[0]
                if op[0] != level[nid] or abs(op[1] - scale[nid]) > native.scale_tol:
                    updates[nid] = op[:2]
                    for child in users[nid]:
                        if child != n and child not in queued and child not in child_readers:
                            queued.add(child)
                            heapq.heappush(heap, child)
            penalty = model.boot_weight(ks[value]) - model.boot_us if isinstance(native, LadderScaleModel) else 0
            if feasible and sum(cost - latency[nid] for nid, cost in costs.items()) < penalty:
                for nid, state in updates.items():
                    level[nid], scale[nid] = state
                for nid, cost in costs.items():
                    latency[nid] = cost
                del refreshed[value]
                removed += 1
        if before == removed:
            break
    del result, level, scale, latency
    final = as_placement(dag, refreshed, model, cuts=placement.cuts, max_depth=placement.max_depth,
                         node_peaks=node_peaks, boot_atten_k=boot_atten_k)
    return final, dict(removed=removed, prune_s=time.monotonic()-started, trials=trials, node_visits=pops)


def prune(dag, placement, model, *, passes=3, region_limit=50000, users=None, simulation=None,
          node_peaks=None, boot_atten_k=None):
    """Drop single bootstraps of a fixed plan while it stays feasible and its latency falls."""
    if model.scale_model is not None:
        return _prune_native(dag, placement, model, passes, region_limit, users, node_peaks, boot_atten_k)
    started = time.monotonic()
    n = len(dag.kind)
    refreshed = {value: set(users) for value, users in placement.refreshed_uses.items()}
    result = (simulate(dag, refreshed, model, node_peaks=node_peaks, boot_atten_k=boot_atten_k)
              if simulation is None else simulation)
    if result is None:
        raise StageOrderError("Plan to prune is infeasible")
    level, latency = result if simulation is None else (result[0].copy(), result[1].copy())
    if users is None:
        users = _users(dag)
    removed = trials = pops = 0
    budget = current_search()
    in_only = _input_only(dag) if model.add_align_drop else None
    boot_min = _s2c_boot_minimums(model, n, node_peaks, boot_atten_k)
    for _ in range(passes):
        changed = False
        for value in sorted(refreshed, key=lambda v: (len(refreshed[v]), v)):
            trials += 1
            if budget is not None and trials % 32 == 1:
                check_deadline()
            readers = refreshed[value]
            heap = sorted(user for user in readers if user != n)
            heapq.heapify(heap)
            queued = set(heap)
            new_level, new_latency, visited, feasible = {}, {}, 0, True
            while heap:
                nid = heapq.heappop(heap)
                visited += 1
                pops += 1
                if budget is not None and pops % 2048 == 0:
                    check_deadline()
                if visited > region_limit:
                    feasible = False
                    break
                current = min(model.boot_out_level if (nid in refreshed.get(arg, ()) and arg != value)
                              else new_level.get(arg, level[arg]) for arg in dag.args[nid])
                kind = dag.kind[nid]
                align = 0
                args = dag.args[nid]
                if in_only is not None and current == model.boot_out_level and kind in ('add', 'sub') and len(args) == 2:
                    left, right = args
                    left_input = in_only[left] and (left == value or nid not in refreshed.get(left, ()))
                    right_input = in_only[right] and (right == value or nid not in refreshed.get(right, ()))
                    if left_input != right_input:
                        align = model.add_align_drop
                result_level = current-model.mul_drop(kind)-align
                if result_level < model.boot_in_level:
                    feasible = False
                    break
                if boot_min is not None and nid != value and nid in refreshed and result_level < boot_min[nid]:
                    feasible = False
                    break
                cost = model.op_latency(kind, len(args), current, align_drop=align)
                if cost != latency[nid]:
                    new_latency[nid] = cost
                if result_level != level[nid]:
                    new_level[nid] = result_level
                    for user in users[nid]:
                        # Node ids are topological: by the time a user is popped
                        # every changed predecessor has already been processed.
                        if user != n and user not in queued and user not in refreshed.get(nid, ()):
                            queued.add(user)
                            heapq.heappush(heap, user)
            if not feasible:
                continue
            delta = sum(new_latency[nid]-latency[nid] for nid in new_latency)-model.boot_us
            if delta < 0:
                for nid, value_level in new_level.items():
                    level[nid] = value_level
                for nid, cost in new_latency.items():
                    latency[nid] = cost
                del refreshed[value]
                removed += 1
                changed = True
        if not changed:
            break
    pruned = as_placement(dag, refreshed, model, cuts=placement.cuts, max_depth=placement.max_depth,
                          node_peaks=node_peaks, boot_atten_k=boot_atten_k)
    stats = dict(removed=removed, prune_s=time.monotonic()-started)
    if budget is not None:
        budget.counts["prune_trials"] += trials
        budget.counts["prune_node_visits"] += pops
        stats.update(trials=trials, node_visits=pops)
    return pruned, stats


def _single_cut_bypass(dag, lbls, model, users, depth, result, node_peaks):
    """Try crossing the cut without refreshing paths that already have enough Q."""
    started = time.monotonic()
    n = len(dag.kind)
    drop = [model.mul_drop(kind) for kind in dag.kind]
    rem_drop = [0] * n
    for v in reversed(range(n)):
        rem_drop[v] = max((drop[u] + rem_drop[u] for u in users[v] if u < n), default=0)
    lvls = [model.input_level] * n
    for v, args in enumerate(dag.args):
        if dag.kind[v] != 'input':
            lvls[v] = min(lvls[a] for a in args) - drop[v]
    needed = [v for v in range(n) if lvls[v] < model.input_level
              and lvls[v] - rem_drop[v] < model.boot_in_level]
    ks = (_attenuation(model, n, node_peaks, None)
          if model.atten_noise_weight and node_peaks is not None else None)

    def objective(pl):
        return _attenuation_objective(pl, model, ks)[0] if ks is not None else pl.latency_us

    best = min(objective(e['placement']) for e in result.values() if 'placement' in e)
    limit = result['stage-cut']['placement'].boots
    winner = None
    for cut in sorted(set(lbls)):
        check_deadline()
        refreshed = {}
        for v in needed:
            if lbls[v] <= cut:
                readers = {u for u in users[v] if u == n or lbls[u] > cut}
                if readers:
                    refreshed[v] = readers
                    if len(refreshed) >= limit:
                        break
        if not refreshed or len(refreshed) >= limit:
            continue
        try:
            candidate = as_placement(dag, refreshed, model, cuts=[cut], max_depth=depth,
                                     node_peaks=node_peaks)
            pl, stats = prune(dag, candidate, model, users=users, node_peaks=node_peaks)
        except StageOrderError:
            continue
        score = objective(pl)
        if score < best:
            best = score
            winner = dict(placement=pl, boots=pl.boots, latency_us=pl.latency_us, removed=stats['removed'])
    if winner is not None:
        result['stage-cut+bypass'] = dict(winner, seconds=time.monotonic()-started)


def candidates(dag, recorder, depth_placement, model, *, time_limit=600.0, node_labels=None, node_peaks=None):
    """The four E5b candidates; each entry has boots, latency_us, seconds and its Placement (or an error)."""
    result = {}
    started = time.monotonic()
    users = _users(dag)
    if model.scale_model is not None or model.s2c_range_cap is not None:
        for name in ('depth-dp', 'stage-cut'):
            try:
                if name == 'depth-dp':
                    uses = {v: set(u) for v, u in depth_placement.refreshed_uses.items()}
                    candidate = as_placement(dag, uses, model, cuts=depth_placement.cuts,
                                             max_depth=depth_placement.max_depth, node_peaks=node_peaks)
                    details = dict(total_s=0.0)
                else:
                    lbls = labels(dag, recorder) if node_labels is None else node_labels
                    candidate, details = stage_cut(dag, lbls,
                                                   model, max_depth=depth_placement.max_depth, time_limit=time_limit,
                                                   users=users, node_peaks=node_peaks)
                result[name] = dict(placement=candidate, seconds=details['total_s'],
                                    boots=candidate.boots, latency_us=candidate.latency_us, **details)
            except (StageOrderError, TimeoutError) as exc:
                result[name] = dict(error=f'{type(exc).__name__}: {exc}')
                continue
            pruned, stats = prune(dag, candidate, model, users=users, node_peaks=node_peaks)
            result[name+'+prune'] = dict(placement=pruned, seconds=stats['prune_s'],
                                         boots=pruned.boots, latency_us=pruned.latency_us, **stats)
        cut = result.get('stage-cut', {}).get('placement')
        if cut is not None and len(cut.cuts) == 1 and cut.boots > 1:
            _single_cut_bypass(dag, lbls, model, users, depth_placement.max_depth, result, node_peaks)
        result['_seconds'] = time.monotonic()-started
        if model.atten_noise_weight and node_peaks is not None:
            ks = _attenuation(model, len(dag.kind), node_peaks, None)
            for entry in result.values():
                if isinstance(entry, dict) and 'placement' in entry:
                    entry['objective_us'], entry['sum_atten_pow2'] = _attenuation_objective(entry['placement'], model, ks)
        return result
    refreshed = {v: set(u) for v, u in depth_placement.refreshed_uses.items()}
    base_simulation = simulate(dag, refreshed, model)
    base = _placement_from_simulation(refreshed, model, depth_placement.cuts,
                                      depth_placement.max_depth, base_simulation)
    if base.boots != depth_placement.boots or not math.isclose(base.latency_us, depth_placement.latency_us,
                                                               rel_tol=1e-9, abs_tol=1e-3):
        raise StageOrderError("Plan simulation differs from depth-dp on its own placement")
    result["depth-dp"] = dict(placement=base, seconds=0.0)
    depth_pruned, depth_prune_stats = prune(dag, base, model, users=users, simulation=base_simulation)
    result["depth-dp+prune"] = dict(placement=depth_pruned, seconds=depth_prune_stats["prune_s"],
                                   **depth_prune_stats)
    try:
        cut, stats = stage_cut(dag, labels(dag, recorder) if node_labels is None else node_labels, model,
                               max_depth=depth_placement.max_depth, time_limit=time_limit, users=users)
        result["stage-cut"] = dict(placement=cut, seconds=stats["total_s"], **stats)
        budget = current_search()
        if budget is not None and budget.reuse and cut.refreshed_uses == base.refreshed_uses:
            # Pruning follows the same refreshed edges and deterministic node
            # order. The original cut description belongs to each variant.
            pruned = replace(depth_pruned, cuts=cut.cuts, barriers=cut.barriers, max_depth=cut.max_depth)
            stats = dict(removed=depth_prune_stats["removed"], prune_s=0.0, trials=0, node_visits=0)
            budget.counts["shared_prune_seeds"] += 1
        else:
            pruned, stats = prune(dag, cut, model, users=users)
        result["stage-cut+prune"] = dict(placement=pruned, seconds=stats["prune_s"], **stats)
    except (StageOrderError, TimeoutError) as exc:
        result["stage-cut"] = dict(error=f"{type(exc).__name__}: {exc}")
        result["stage-cut+prune"] = dict(error="stage-cut unavailable")
    for entry in result.values():
        if "placement" in entry:
            entry.update(boots=entry["placement"].boots, latency_us=entry["placement"].latency_us)
    result["_seconds"] = time.monotonic()-started
    return result


def select(result):
    names = [name for name, entry in result.items() if not name.startswith("_") and "placement" in entry]
    if not names:
        raise StageOrderError(f"No feasible placement: {result.get('stage-cut', {}).get('error')}")
    return min(names, key=lambda name: (result[name].get("objective_us", result[name]["latency_us"]), names.index(name)))

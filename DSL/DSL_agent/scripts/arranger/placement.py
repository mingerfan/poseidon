"""The specified depth-dp boundaries and full-level bootstrap simulation."""

from dataclasses import dataclass, field

from .backends.dag import DagBackend


@dataclass
class Placement:
    cuts: list[int]
    barriers: int
    boots: int
    latency_us: float
    boot_nodes: list[int]
    node_latency: dict[int, float]
    max_depth: int
    # E5a: for each bootstrapped node, the users (node ids; len(dag.kind) for the outputs) that the
    # simulation below served with the refreshed value.
    refreshed_uses: dict[int, list[int]] = field(default_factory=dict)


class PlacementError(Exception):
    pass


def boot_normalization_levels(rule: str, rescaling_factor: int, waterline: int) -> int:
    """Levels a post-bootstrap segment reserves for normalization under a compiler rule.

    "dacapo-39c1fb2" always reserves one; "r121" (the Qwen25 R121 GreedyBootstrapPlacement
    change) reserves it only when the rescaling factor differs from the waterline.
    """
    if rule not in ("dacapo-39c1fb2", "r121"):
        raise PlacementError(f"Unknown bootstrap window rule: {rule}")
    return 0 if rule == "r121" and rescaling_factor == waterline else 1


def _input_only(dag):
    """Identify values that preserve the original input scale without a refresh."""
    result = bytearray()
    for kind, args in zip(dag.kind, dag.args):
        result.append(kind == 'input' or (kind in ('neg', 'rot', 'add', 'sub')
                                          and bool(args) and all(result[arg] for arg in args)))
    return result


def depth_dp(dag: DagBackend, *, last_boot_level: int, boot_in_level: int, boot_out_level: int,
             latency_table: dict, boot_normalization_levels: int = 1, mul_levels: int = 1,
             mul_cp_levels: int | None = None, boot_align_drop: int = 0,
             checkpoint=None) -> Placement:
    """GreedyBootstrapPlacement depth-dp. A segment that starts after a bootstrap spans
    last_boot_level - boot_normalization_levels multiplicative depths (1 for DaCapo 39c1fb2,
    0 under the R121 rule when the rescaling factor equals the waterline)."""
    if 'boot' in dag.kind:
        raise PlacementError('depth-dp model requires a program without explicit refresh')
    plain_mul = mul_levels if mul_cp_levels is None else mul_cp_levels
    if (boot_normalization_levels not in (0, 1) or boot_align_drop not in (0, 1)
            or not 1 <= plain_mul <= mul_levels <= last_boot_level-boot_normalization_levels):
        raise PlacementError('bootstrap segment budget must leave at least one level')
    in_only = _input_only(dag) if boot_align_drop else None
    n = len(dag.kind)
    ret = n
    users = [[] for _ in range(n)]
    for nid, args in enumerate(dag.args):
        if checkpoint is not None and nid % 2048 == 0:
            checkpoint()
        for arg in args:
            users[arg].append(nid)
    for value in dag._outputs or []:
        users[value.nid].append(ret)
    depth = []
    node_drop = bytearray()
    for nid, (kind, args) in enumerate(zip(dag.kind, dag.args)):
        if checkpoint is not None and nid % 2048 == 0:
            checkpoint()
        drop = mul_levels if kind == 'mul_cc' else plain_mul if kind == 'mul_cp' else 0
        if boot_align_drop and kind in ('add', 'sub') and len(args) == 2 and in_only[args[0]] != in_only[args[1]]:
            drop = boot_align_drop
        node_drop.append(drop)
        depth.append(max((depth[arg] for arg in args), default=0)+drop)
    maxd = max(depth, default=0)
    overshoot = [0]*(maxd+1)
    for nid, drop in enumerate(node_drop):
        if checkpoint is not None and nid % 2048 == 0:
            checkpoint()
        if drop > 1:
            pre = depth[nid]-drop
            for cut in range(pre+1, depth[nid]):
                overshoot[cut] = max(overshoot[cut], cut-pre)
    depth.append(maxd+1)
    for nid in range(n-1, -1, -1):
        if checkpoint is not None and nid % 2048 == 0:
            checkpoint()
        if dag.kind[nid] in ('rot', 'neg') and users[nid]:
            depth[nid] = min(depth[user] for user in users[nid])
    crossing = [0]*(maxd+2)
    for nid, uses in enumerate(users):
        if checkpoint is not None and nid % 2048 == 0:
            checkpoint()
        if uses:
            start = 0 if dag.kind[nid] == 'input' else depth[nid]
            end = max(start, max(depth[user] for user in uses))
            crossing[start] += 1
            crossing[end] -= 1
    for index in range(1, maxd+1):
        crossing[index] += crossing[index-1]
    budget = last_boot_level
    segment = budget-boot_normalization_levels
    cost = [float('inf')]*(maxd+1)
    cost[0] = 0
    prev = [-1]*(maxd+1)
    for end in range(1, maxd+1):
        if checkpoint is not None and end % 2048 == 0:
            checkpoint()
        if end <= budget:
            cost[end] = 0
        for start in range(end-1, max(0, end-segment)-1, -1):
            if end-start+overshoot[start] > segment:
                continue
            candidate = cost[start]+crossing[start]
            if candidate < cost[end]:
                cost[end], prev[end] = candidate, start
    cuts = []
    end = maxd
    while prev[end] >= 0:
        end = prev[end]
        cuts.append(end)
    cuts.reverse()
    levels = [0]*n
    remaining = [len(uses) for uses in users]
    live = {nid: None for nid, kind in enumerate(dag.kind) if kind == 'input' and users[nid]}
    nxt = barriers = 0
    boot_nodes, node_latency = [], {}
    booted, refreshed = set(), {}
    for index, nid in enumerate(sorted(range(n+1), key=depth.__getitem__)):
        if checkpoint is not None and index % 2048 == 0:
            checkpoint()
        if nid != ret and dag.kind[nid] == 'input':
            continue
        while nxt < len(cuts) and depth[nid] > cuts[nxt]:
            barriers += 1
            end = cuts[nxt+1] if nxt+1 < len(cuts) else maxd
            safe = budget-(end-cuts[nxt])-overshoot[cuts[nxt]]
            for value in live:
                if levels[value] > budget:
                    raise PlacementError(f'live value exceeds the bootstrap budget at node {value}')
                if levels[value] > safe:
                    levels[value] = 0
                    boot_nodes.append(value)
                    booted.add(value)
                    node_latency[value] = node_latency.get(value, 0)+latency_table['bootstrap_single'][boot_in_level]
            nxt += 1
        if nid == ret:
            for value in dag._outputs or []:
                if value.nid in booted:
                    refreshed.setdefault(value.nid, set()).add(ret)
            continue
        args, kind = dag.args[nid], dag.kind[nid]
        for arg in args:
            if arg in booted:
                refreshed.setdefault(arg, set()).add(nid)
        level = max((levels[arg] for arg in args), default=0)
        table_level = boot_out_level-level
        if kind in ('mul_cc', 'mul_cp'):
            drop = mul_levels if kind == 'mul_cc' else plain_mul
            if level + drop > budget:
                raise PlacementError(f'multiplication exceeds the bootstrap budget at node {nid}')
            key = 'mul_double' if kind == 'mul_cc' else 'mul_single'
            latency = latency_table[key][table_level] + drop * latency_table['rescale_single'][table_level]
            levels[nid] = level + drop
        else:
            key = ('rotate_single' if kind == 'rot' else 'negate_single' if kind == 'neg'
                   else 'add_double' if len(args) == 2 else 'add_single')
            latency = latency_table[key][table_level]
            if boot_align_drop and level == 0 and kind in ('add', 'sub') and len(args) == 2:
                left, right = args
                if (in_only[left] and left not in booted) != (in_only[right] and right not in booted):
                    level += boot_align_drop
                    latency += boot_align_drop * (latency_table['mul_single'][table_level]
                                                  + latency_table['rescale_single'][table_level])
            levels[nid] = level
        node_latency[nid] = node_latency.get(nid, 0)+latency
        for arg in args:
            remaining[arg] -= 1
            if remaining[arg] == 0:
                live.pop(arg, None)
        if remaining[nid] > 0:
            live[nid] = None
    return Placement(cuts, barriers, len(boot_nodes), sum(node_latency.values()), boot_nodes, node_latency, maxd,
                     {value: sorted(users) for value, users in refreshed.items()})

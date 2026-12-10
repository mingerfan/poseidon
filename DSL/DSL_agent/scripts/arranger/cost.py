"""Compiler placement estimates, lazy refresh estimates and RuntimePlan reports."""

from collections import Counter
import json
import math
from pathlib import Path
import gc
from weakref import WeakSet

from .backends import CountBackend, DagBackend, RefreshBackend
from .lower import lower
from .placement import depth_dp, PlacementError
from .paths import PROFILES_DIR
from .toolchain import BOOT_CONFIG_DIR


PROFILES = {"qwen48": dict(input_level=5, boot_in_level=1, boot_out_level=5,
                           latency=BOOT_CONFIG_DIR / "compiler-config.json",
                           limits=dict(const_bytes=4*2**30, rot_keys=None),
                           boot_input_bound=None, boot_abs_error=None)}


def _boot_normalization(boot: str) -> int:
    """Post-bootstrap normalization levels of the configured compiler for this boot profile."""
    from .placement import boot_normalization_levels
    from .toolchain import management_profile
    config = management_profile('dacapo-depth-dp', boot)
    return boot_normalization_levels(config['boot_window'], config['rescalingFactor'], config['waterline'])


PROFILES['qwen48']['boot_normalization_levels'] = _boot_normalization('qwen48')

POSEIDON_GPU_PROFILE = 'poseidon_gpu8192'
POSEIDON_GPU_NATIVE_PROFILE = 'poseidon_gpu8192_native'
POSEIDON_GPU32768_S2C_PROFILE = 'poseidon_gpu32768_s2c'
POSEIDON_GPU32768_S2C_Q50P25_PROFILE = 'poseidon_gpu32768_s2c_q50p25'
POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE = 'poseidon_gpu32768_s2c_q50p25_ladder'
_gpu_spec = json.loads((PROFILES_DIR / POSEIDON_GPU_PROFILE / 'operator-spec.json').read_text())
_gpu_boot, = _gpu_spec['boot_profiles']
_gpu_context = _gpu_spec['context']
_gpu_log_q = [math.log2(prime) for prime in _gpu_context['rns_moduli']]
# PARS keeps normal operands below waterline plus one Q. Budget the largest
# possible multiplication by the smallest Q, then validate actual states after lowering.
_gpu_scale_floor = _gpu_context['default_scale_log2'] + min(_gpu_log_q)
_gpu_scale_ceiling = max(_gpu_boot['output_scale_log2'],
                         _gpu_context['default_scale_log2'] + max(_gpu_log_q))
_gpu_mul_levels = math.ceil((2*_gpu_scale_ceiling - _gpu_scale_floor) / min(_gpu_log_q))
PROFILES[POSEIDON_GPU_PROFILE] = dict(
    input_level=_gpu_boot['output_level'], boot_in_level=_gpu_boot['input_level_min'],
    boot_out_level=_gpu_boot['output_level'], boot_normalization_levels=0, mul_levels=_gpu_mul_levels,
    mul_cp_levels=1, boot_align_drop=int(_gpu_boot['output_scale_log2'] != _gpu_context['default_scale_log2']),
    limits=dict(const_bytes=4*2**30, rot_keys=None), boot_input_bound=None, boot_abs_error=None,
)

PROFILES[POSEIDON_GPU_NATIVE_PROFILE] = dict(
    PROFILES[POSEIDON_GPU_PROFILE], scale_mode='native',
    default_scale_log2=_gpu_context['default_scale_log2'],
    boot_scale_log2=_gpu_boot['output_scale_log2'],
    rns_moduli=list(_gpu_context['rns_moduli']),
)
_s2c_directory = PROFILES_DIR / POSEIDON_GPU32768_S2C_PROFILE
_s2c_spec = json.loads((_s2c_directory / 'operator-spec.json').read_text())
PROFILES[POSEIDON_GPU32768_S2C_PROFILE] = dict(
    PROFILES[POSEIDON_GPU_PROFILE], input_level=23, boot_in_level=5, boot_out_level=23,
    mul_levels=3, mul_cp_levels=2, boot_align_drop=2, scale_mode='s2c_v4',
    default_scale_log2=40, boot_scale_log2=40, boot_range_cap=0.48,
    rns_moduli=json.loads((_s2c_directory / 'moduli.json').read_text())['q_primes'],
)
_q50_directory = PROFILES_DIR / POSEIDON_GPU32768_S2C_Q50P25_PROFILE
_q50_spec = json.loads((_q50_directory / 'operator-spec.json').read_text())
PROFILES[POSEIDON_GPU32768_S2C_Q50P25_PROFILE] = dict(
    PROFILES[POSEIDON_GPU32768_S2C_PROFILE], input_level=30, boot_out_level=30, boot_range_cap=0.24,
    rns_moduli=json.loads((_q50_directory / 'moduli.json').read_text())['q_primes'],
)
PROFILES[POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE] = dict(
    PROFILES[POSEIDON_GPU32768_S2C_Q50P25_PROFILE], scale_mode='s2c_ladder', ladder_high_scale_log2=50,
)


_estimate_backends = WeakSet()


def release_estimate_caches():
    """Release lowering payloads before Mock, retaining cached cost results."""
    from .kernels.slots import _current
    current = _current.get()
    for backend in list(_estimate_backends):
        backend._constant_objects.clear()
        backend._constants.clear()
        if current is not None and current[0] is backend:
            current[1].clear()
            current[2].clear()
    backend = None
    # Cost DAG values and polynomial recurrences can form unreachable cycles.
    gc.collect()


def load_latency(profile: str) -> dict:
    specs = {POSEIDON_GPU_PROFILE: _gpu_spec, POSEIDON_GPU_NATIVE_PROFILE: _gpu_spec,
             POSEIDON_GPU32768_S2C_PROFILE: _s2c_spec, POSEIDON_GPU32768_S2C_Q50P25_PROFILE: _q50_spec,
             POSEIDON_GPU32768_S2C_Q50P25_LADDER_PROFILE: _q50_spec}
    if profile in specs:
        s2c = PROFILES[profile].get('scale_mode') in ('s2c_v4', 's2c_ladder')
        spec = specs[profile]
        boot, = spec['boot_profiles']
        operations = dict(add_double='add_cc', add_single='add_cp', mul_double='mul_cc',
                          mul_single='mul_cp', negate_single='negate', rotate_single='rotate',
                          rescale_single='rescale', modswitch_single='mod_switch')
        table = {name: spec['operators'][operation]['latency_us_by_level']
                 for name, operation in operations.items()}
        first = boot['input_level_min']
        table['bootstrap_single'] = (boot['latency_us_by_input_level'] if s2c
                                     else [0] * first + boot['latency_us_by_input_level'])
        return table
    table = json.loads(PROFILES[profile]["latency"].read_text())["latencyTable"]
    return {key.removeprefix("earth."): values for key, values in table.items()}


def depth_dp_estimate(backend, profile: str = "qwen48"):
    """The depth-dp placement the estimate uses, on a finished (and, for CostDag, finalized) DAG."""
    from .search_budget import check_deadline, current_search

    config = PROFILES[profile]
    add_align_drop = config.get('boot_align_drop', 0) if config.get('scale_mode') not in ('s2c_v4', 's2c_ladder') else 0
    return depth_dp(backend, last_boot_level=config['boot_out_level']-config['boot_in_level'],
                    boot_in_level=config['boot_in_level'], boot_out_level=config['boot_out_level'],
                    latency_table=load_latency(profile),
                    boot_normalization_levels=config.get('boot_normalization_levels', 1),
                    mul_levels=config.get('mul_levels', 1),
                    mul_cp_levels=config.get('mul_cp_levels'), boot_align_drop=add_align_drop,
                    checkpoint=check_deadline if current_search() is not None else None)


def estimate(program, weights, *, profile: str = "qwen48", placement_model=None,
             frontend_normalize=None, verify_plan=True) -> dict:
    from .search_budget import check_deadline, current_search
    check_deadline()
    budget = current_search()
    planning_timing = None
    if frontend_normalize is None:
        from .transformer_lower import uses_transformer
        frontend_normalize = uses_transformer(program)
    config = PROFILES[profile]
    if placement_model is None:
        if program.header.refresh == 'agent' and program.header.placement in ('depth-dp-plan', 'program-plan'):
            placement_model = program.header.placement
        else:
            placement_model = ('depth-dp' if program.header.refresh == 'compiler'
                               and program.header.placement == 'depth-dp' else 'lazy')
    if placement_model not in ('depth-dp', 'lazy', 'depth-dp-plan', 'program-plan'):
        raise ValueError('placement_model must be depth-dp, depth-dp-plan, program-plan or lazy')
    table = load_latency(profile)
    exact = placement_model in ('depth-dp', 'depth-dp-plan', 'program-plan') or program.header.refresh == 'agent'
    screening = (placement_model == 'program-plan' and budget is not None
                 and budget.schedule == 'r14m2' and not budget.full_search)
    depth_proxy = screening and not verify_plan
    if depth_proxy:
        from .plan import PlanError, estimate_depth_dag
        if any(op.kind == 'refresh' for op in program.ops):
            raise PlanError('depth-dp-plan programs must not contain refresh statements')
        backend, placement, planning_timing = estimate_depth_dag(
            program, weights, profile, frontend_normalize, budget)
        _estimate_backends.add(backend)
        exact = False
    elif placement_model in ('depth-dp-plan', 'program-plan'):
        # E5a: the agent places bootstraps with the same depth-dp, recorded by call number.
        from .plan import plan_program, verify_program
        if screening:
            with budget.scoped(full_search=True):
                plan, backend, placement = plan_program(program, weights, profile=profile,
                                                        frontend_normalize=frontend_normalize)
        else:
            plan, backend, placement = plan_program(program, weights, profile=profile,
                                                    frontend_normalize=frontend_normalize)
        _estimate_backends.add(backend)
    elif placement_model == 'depth-dp' and budget is not None:
        from .plan import estimate_depth_dag
        backend, placement, planning_timing = estimate_depth_dag(
            program, weights, profile, frontend_normalize, budget)
        _estimate_backends.add(backend)
    elif placement_model == 'depth-dp':
        if frontend_normalize:
            from .backends.cost_dag import CostDag
            backend = CostDag(program.header.slots)
        else:
            backend = DagBackend(program.header.slots)
        _estimate_backends.add(backend)
        lower(program, weights, backend)
        if frontend_normalize:
            backend.finalize()
        placement = depth_dp_estimate(backend, profile)
    if placement_model in ('depth-dp', 'depth-dp-plan', 'program-plan'):
        check_deadline()
        stats = getattr(backend, "_recorded_plan_stats", None)
        if stats is None:
            stats = backend.stats()
        counts = dict(stats['counts'])
        counts['boot'] = placement.boots
        op_by_id = {op.id: op for op in program.ops}

        def location(nid):
            op = op_by_id.get(backend.prog_op[nid])
            return (op.lineno, tuple(op.call_lines)) if op is not None else (None, ())

        by_location, boots = Counter(), Counter()
        for nid, latency in placement.node_latency.items():
            by_location[location(nid)] += latency
        for nid in placement.boot_nodes:
            boots[location(nid)] += 1
        total = placement.latency_us
        hotspots = [dict(line=line, call_lines=list(call_lines),
                         latency_share=round(latency/total, 3) if total else 0.0,
                         boots=boots[(line, call_lines)])
                    for (line, call_lines), latency in by_location.most_common(5)]
        result = dict(counts=counts, ops_total=sum(counts.values()), max_depth=placement.max_depth,
                    rot_keys=len(stats['rot_steps']), distinct_consts=stats['distinct_consts'],
                    const_bytes=stats['distinct_consts']*program.header.slots*8,
                    boots_pred=placement.boots, latency_pred_us=total, level_hist={},
                    placement_model=placement_model, placement_exact=exact, barriers=placement.barriers,
                    boot_nodes=placement.boot_nodes, hotspots=hotspots,
                    boot_share=placement.boots*table['bootstrap_single'][config['boot_in_level']]/total if total else 0.0)
        if frontend_normalize:
            result['normalization'] = {key:value for key,value in backend.normalization.items() if key!='by_op'}
            result['normalization']['by_line'] = [dict(row,
                line=op_by_id[row['id']].lineno if row['id'] in op_by_id else None,
                op=op_by_id[row['id']].kind if row['id'] in op_by_id else 'input')
                for row in backend.normalization['by_op']]
        from .transformer_lower import uses_transformer
        if uses_transformer(program):
            from .transformer_cost import details
            result.update(details(program,weights,backend,placement))
        if planning_timing is not None:
            result['planning_timing'] = planning_timing
        if depth_proxy:
            result['refresh_plan'] = dict(variant='depth-dp', search_mode='depth-dp-only',
                                          candidates=None, calls=None, substitutions=None,
                                          outputs=None, dead_calls=None, timing=planning_timing)
        elif placement_model in ('depth-dp-plan', 'program-plan'):
            result['refresh_plan'] = dict(variant=plan['placement'], candidates=plan.get('candidates'),
                                          calls=plan['calls'], substitutions=len(plan['substitutions']),
                                          outputs=len(plan['outputs']),
                                          dead_calls=sum(end-start for start, end in plan['dead']),
                                          timing=plan['timing'])
            if verify_plan:
                replay = verify_program(program, weights, plan, profile=profile)
                result['refresh_plan']['replay'] = replay
                if budget is not None:
                    result['refresh_plan']['timing']['replay_s'] = replay['apply_s']
            if placement_model == 'program-plan':
                from .stage_plan import _simulate_native, simulate, model_for
                model = model_for(profile, require_stage_cut=False)
                if model.scale_model is None:
                    simulated = simulate(backend, placement.refreshed_uses, model)
                else:
                    simulated = _simulate_native(backend, placement.refreshed_uses, model,
                                                 boot_atten_k=plan['boot_atten_k'])
                if simulated is None:
                    raise PlacementError('Selected program-plan failed level simulation')
                level = simulated[0]
                if model.scale_model is not None:
                    level = {nid: ty[0] for nid, ty in simulated[3].items()}
                grouped = {}
                for nid in placement.boot_nodes:
                    grouped.setdefault(location(nid), []).append(level[nid] - model.boot_in_level)
                result['refresh_plan']['levels_left_at_refresh'] = [
                    dict(line=line, call_lines=list(call_lines), mean=sum(values)/len(values))
                    for (line, call_lines), values in grouped.items()]
                if plan.get('search_mode'):
                    result['refresh_plan']['search_mode'] = plan['search_mode']
                if plan.get('search_mode') == 'depth-dp-only':
                    result['placement_exact'] = False
        check_deadline()
        return result
    inner = CountBackend(program.header.slots, boot_out_level=config["boot_out_level"])
    _estimate_backends.add(inner)
    backend = RefreshBackend(inner, **{key: config[key] for key in ("input_level", "boot_in_level", "boot_out_level")},
                             latency_table=table, mul_levels=config.get('mul_levels', 1),
                             mul_cp_levels=config.get('mul_cp_levels'), boot_align_drop=config.get('boot_align_drop', 0),
                             **{key: config[key] for key in ('scale_mode', 'default_scale_log2', 'boot_scale_log2',
                                                             'rns_moduli') if key in config})
    lower(program, weights, backend)
    counts, refresh = inner.stats(), backend.stats()
    return dict(counts=counts["counts"], ops_total=counts["ops_total"], max_depth=counts["max_total_depth"],
                rot_keys=len(counts["rot_steps"]), distinct_consts=counts["distinct_consts"],
                const_bytes=counts["distinct_consts"]*program.header.slots*8,
                boots_pred=refresh["boots"], latency_pred_us=refresh["latency_us"], level_hist=refresh["level_hist"],
                placement_model=placement_model, placement_exact=exact, barriers=None,
                boot_nodes=[], hotspots=[],
                boot_share=refresh['boots']*table['bootstrap_single'][config['boot_in_level']]/refresh['latency_us']
                if refresh['latency_us'] else 0.0)


def estimate_normalized(program, weights, *, profile="qwen48", placement_model=None, verify_plan=True):
    """r8-v7 selects the normalized graph even for an existing CNN program."""
    return estimate(program,weights,profile=profile,placement_model=placement_model,frontend_normalize=True,
                    verify_plan=verify_plan)


def estimate_fast(program, weights, *, profile="qwen48", **kwargs):
    return estimate(program, weights, profile=profile, verify_plan=False, **kwargs)


def estimate_normalized_fast(program, weights, *, profile="qwen48", **kwargs):
    return estimate_normalized(program, weights, profile=profile, verify_plan=False, **kwargs)


def plan_latency(plan_path, profile: str = "qwen48") -> dict:
    plan = json.loads(Path(plan_path).read_text())
    table = load_latency(profile)
    levels = {value["id"]: value["level"] for value in plan["values"]}
    keys = dict(add_cc="add_double", sub_cc="add_double", add_cp="add_single", sub_cp="add_single",
                negate="negate_single", rotate="rotate_single", mul_cc="mul_double", mul_cp="mul_single",
                rescale="rescale_single", mod_switch="modswitch_single", boot="bootstrap_single")
    by_op, untimed = Counter(), Counter()
    for step in plan["execution"]:
        op = step["op"]
        if op in keys:
            by_op[op] += table[keys[op]][levels[step["inputs"][0]]]
        else:
            untimed[op] += 1
    return dict(latency_us=sum(by_op.values()), by_op=dict(by_op), untimed=dict(untimed),
                boots=sum(step["op"] == "boot" for step in plan["execution"]), steps=len(plan["execution"]))

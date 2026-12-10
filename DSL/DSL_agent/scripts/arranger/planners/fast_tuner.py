"""Bounded CNN and BERT approximation tuning over a checked incumbent."""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
import math

from ..backends import BackendError
from ..cost import POSEIDON_GPU_PROFILE, PROFILES, estimate, estimate_normalized
from ..dsl.ir import canonical
from ..dsl.printer import print_program
from ..lower import LoweringError
from ..plan import PlanError
from ..placement import PlacementError
from ..quality import model_metric, quality_fields, quality_matches
from ..search_budget import SearchTimeout, check_deadline, current_search, write_result
from ..tensor_sim import cached_estimate
from .approximation_failures import NUMERICAL_ERRORS
from .search_selector import rank_actions
from .tuner import LADDER, TuneResult, _exact_check, _strict, in_focus, validate

MAX_LOCAL = 12
MAX_GLOBAL = 4
MAX_FINALISTS = 1
COARSE_SAMPLES = 8
MAX_PLAN_SECONDS = 45
NORMALIZED = {'r8-v7', 'r8-v8', 'r8-v9', 'r8-v10', 'r8-v11'}
EXPECTED_FAILURES = (BackendError, LoweringError, PlacementError, PlanError, *NUMERICAL_ERRORS)


@dataclass(frozen=True)
class Move:
    op: object
    prefix: str
    field: str
    old: int
    new: int
    benefit: float
    risk: float
    path_length: int

    def update(self, candidate):
        key = f'{self.prefix}_{self.field}' if self.prefix else self.field
        candidate.ops[self.op.id].attrs[key] = self.new

    def record(self):
        return dict(line=self.op.lineno, call_lines=list(self.op.call_lines),
                    kind=self.field, role=self.prefix or self.op.kind, old=self.old, new=self.new)


def _numeric_steps(attrs):
    method = attrs['method']
    if method in ('cheb', 'remez', 'newton'):
        degree = 'deg0' if method == 'newton' else 'deg'
        old = attrs[degree]
        lower = next((value for value in LADDER if value < old), None)
        if lower is not None:
            yield degree, old, lower, old - lower
    if method == 'newton' and attrs['iters'] > 0:
        old = attrs['iters']
        yield 'iters', old, old - 1, max(1, attrs['deg0'])


def _path_lengths(program):
    """Count dependent statements on the longest path through each live operator."""
    depth = {}
    upstream = {}
    for op in program.ops:
        check_deadline()
        length = 1 + max((depth.get(name, 0) for name in op.inputs), default=0)
        upstream[op.id] = length
        for name in op.outputs:
            depth[name] = length
    tail = dict.fromkeys(program.outputs, 0)
    result = {}
    for op in reversed(program.ops):
        length = max((tail.get(name, -1) for name in op.outputs), default=-1)
        if length >= 0:
            result[op.id] = upstream[op.id] + length
            for name in op.inputs:
                tail[name] = max(tail.get(name, 0), length + 1)
    return result


def _menu(program, before, validation, focus, transformer):
    """Use registered local moves without fitting a global candidate graph."""
    if transformer:
        from ..transformer_validation import points
        locations = ((point.op, point.prefix, point.attrs) for point in points(program))
    else:
        locations = ((op, '', op.attrs) for op in program.ops if op.kind in ('act', 'maxpool'))
    hotspot = {(row['line'], tuple(row['call_lines'])): row['latency_share']
               for row in before.get('hotspots', ())}
    risks = {row['program_line']: row['max_u'] for row in validation.get('worst_acts', ())}
    paths = _path_lengths(program)
    visited = set()
    moves = []
    for op, prefix, attrs in locations:
        check_deadline()
        location = op.id, prefix
        if location in visited or op.id not in paths or not in_focus(op, focus):
            continue
        visited.add(location)
        risk = risks.get(op.lineno, 1.0)
        if not isinstance(risk, (int, float)) or not math.isfinite(risk):
            risk = 1.0
        share = hotspot.get((op.lineno, op.call_lines), 0)
        for field, old, new, gain in _numeric_steps(attrs):
            moves.append(Move(op, prefix, field, old, new, gain * (1 + share), risk, paths[op.id]))
    return sorted(moves, key=lambda move: (-move.benefit, -move.path_length, move.risk,
                                          move.op.id, move.prefix, move.field))


def _proxy(program, weights, *, profile):
    mode = None if program.header.refresh == 'agent' else 'depth-dp'
    return estimate(program, weights, profile=profile, placement_model=mode, verify_plan=False)


def _normalized_proxy(program, weights, *, profile):
    mode = None if program.header.refresh == 'agent' else 'depth-dp'
    return estimate_normalized(program, weights, profile=profile, placement_model=mode, verify_plan=False)


def _resource_fit(cost, ctx):
    return all(limit is None or cost[name] <= limit for name, limit in PROFILES[ctx.profile]['limits'].items())


def _ast_key(program):
    return json.dumps(canonical(program), sort_keys=True, separators=(',', ':'))


def tune_bounded(program, ctx, *, baseline_cost, baseline_validation, engine, engine_profile, cache,
                 client, focus, rule, transformer, budget_s, component_cache=None):
    from . import transformer_tuner as token

    budget = current_search()
    new_schedule = budget.schedule == 'r14m2'
    offline_rules = new_schedule and budget.llm_mode == 'rules'
    started = budget.clock()
    model_end = min(budget.deadline, budget.model_end, started + budget_s)
    exploration_end = min(model_end, budget.model_exploration)
    before = dict(latency_pred_us=None, boots_pred=None)
    before.update(baseline_cost or {})
    initial = baseline_validation or {}
    history = []
    coarse_evals = full_evals = estimates = 0
    llm_calls_start = budget.counts['model_llm_calls']
    llm_s_start = budget.counts['model_llm_seconds']
    baseline_score = before['latency_pred_us']
    initial_ok = initial.get('feasible') is True and isinstance(baseline_score, (int, float))
    normalized = transformer or getattr(ctx, 'prompt_version', 'r8-v4') in NORMALIZED
    estimator = estimate_normalized if normalized else estimate
    proxy = _normalized_proxy if normalized else _proxy
    metric = model_metric(getattr(ctx, 'model_info', None))

    def diagnostics(result):
        return dict(**quality_fields(result, metric),
                    **{field: result.get(field) for field in (
                        'total', 'max_u', 'max_u_calibrated', 'max_u_analytic',
                        'agreement_pct', 'top1', 'exact_top1', 'acc_drop_pp', 'logit_rel_err',
                        'n_diverged', 'boot_input_max_abs')})

    def progress(phase, *, terminal=False):
        if budget.artifacts is not None:
            write_result(budget.artifacts / 'model-progress.json',
                         dict(phase=phase, seconds=budget.clock() - budget.started,
                              terminal_deadline=budget.deadline if terminal else None,
                              counts=dict(budget.counts), history=history))

    def finish(candidate=program, cost=before, result=initial, moves=(), reason=None):
        feasible = initial_ok if not moves else result['feasible']
        history.append(dict(
            phase='result', accepted=bool(moves), feasible=feasible, reason=reason,
            latency_pred_us=cost['latency_pred_us'], **diagnostics(result), worst_acts=result.get('worst_acts', [])))
        source = print_program(candidate)
        accepted_states = [dict(source=source, cost=deepcopy(cost), round=1)] if moves else []
        result_type = token.ConvergentTuneResult if token.convergent_rule(rule) else TuneResult
        fields = dict(sweeps=int(coarse_evals > 0), converged=False) if result_type is not TuneResult else {}
        return result_type(candidate, source, [move.record() for move in moves], before, cost, coarse_evals,
                           full_evals, budget.clock() - started, history, feasible,
                           search='fast', estimates=estimates, accepted_states=accepted_states,
                           llm_calls=budget.counts['model_llm_calls'] - llm_calls_start,
                           llm_s=budget.counts['model_llm_seconds'] - llm_s_start, **fields)

    if not initial_ok:
        return finish(reason='no_validated_baseline')
    if not math.isfinite(baseline_score):
        return finish(reason='no_comparable_baseline_cost')
    task = getattr(getattr(ctx, 'model_info', None), 'task', None)
    if transformer and task != 'classification' and not (task == 'causal_lm' and component_cache is not None):
        return finish(reason='unsupported_model')
    if budget.counts['model_full'] >= MAX_FINALISTS:
        return finish(reason='full_plan_limit')
    if engine_profile not in ('mock', 'tensor'):
        raise ValueError('engine_profile must be "mock" or "tensor"')
    if engine_profile == 'tensor':
        engine = 'tensor'
    criteria_version = getattr(ctx, 'prompt_version', 'r8-v4')
    final_engine = ('mock' if (transformer and criteria_version in NORMALIZED - {'r8-v7'})
                    or engine_profile == 'mock' else 'tensor')
    if new_schedule:
        final_engine = 'tensor'

    def measure(candidate, n, active_engine, cost=None):
        if transformer:
            return token.measure_tuning(candidate, ctx, n, rule=rule, engine=active_engine)
        return validate(candidate, ctx, n, engine=active_engine, cache=cache,
                        boot_nodes=cost['boot_nodes'] if cost is not None else None)

    def accepted(result):
        if transformer:
            return not result.get('analytic_domain_violation') and not token.tuning_rejections(result, ctx, rule)
        if getattr(ctx, 'val_labels', None) is None and 'acc_drop_pp' not in result:
            return result['feasible']
        return _strict(result)

    # Tensor prefix validation has no CKKS noise model or final-plan authority.
    # Profiles requiring either are checked only against the final planned Boot sites.
    profile = PROFILES[ctx.profile]
    tensor_prefix = profile['boot_input_bound'] is None and profile['boot_abs_error'] is None
    selected = None
    try:
        with budget.scoped(full_search=False, deadline=exploration_end):
            check_deadline()
            slots = MAX_LOCAL - budget.counts['model_candidates']
            if slots <= 0 or budget.counts['model_exact'] >= MAX_GLOBAL:
                return finish(reason='exploration_limit')
            menu = _menu(program, before, initial, focus, transformer)[:max(0, slots)]
            if not menu:
                return finish(reason='no_eligible_moves')
            budget.counts['model_candidates'] += len(menu)
            action_moves = {f'm{index}': move for index, move in enumerate(menu, 1)}
            locations = {(row['line'], tuple(row['call_lines'])): row for row in before.get('hotspots', ())}
            boot_slack = {(row['line'], tuple(row['call_lines'])): row['mean'] for row in
                          (before.get('refresh_plan') or {}).get('levels_left_at_refresh', ())}
            layer_numbers = {line: index for index, line in enumerate(dict.fromkeys(
                op.call_lines[0] for op in program.ops if op.call_lines))}
            actions = []
            for key, move in action_moves.items():
                public = dict(role=move.prefix or move.op.kind, region=move.op.id,
                              dependencies=move.path_length, local_cost=1.0 / (1 + move.benefit), risk=move.risk)
                if new_schedule:
                    location = (move.op.lineno, move.op.call_lines)
                    row = locations.get(location, {})
                    train = getattr(ctx, 'calibration_action_features', {}).get((move.op.id, move.prefix), {})
                    cal_u = train.get('cal_max_u')
                    public.update(op_group=move.op.kind,
                                  layer_index=layer_numbers.get(move.op.call_lines[0]) if move.op.call_lines else None,
                                  move_kind=move.field, old_val=move.old, new_val=move.new,
                                  est_depth_saved=(move.old - move.new if move.field == 'iters' else
                                                   move.old.bit_length() - move.new.bit_length()),
                                  site_boots=row.get('boots'), site_latency_share=row.get('latency_share'),
                                  boot_barrier_slack=boot_slack.get(location), cal_max_u=cal_u,
                                  cal_u_headroom=train.get('cal_u_headroom'),
                                  cal_sensitivity_rank=train.get('cal_sensitivity_rank'))
                actions.append(dict(id=key, public=public))
            rule_order = [(action['id'],) for action in actions]
            progress('selector')
            def compatible(a, b):
                left, right = (action_moves[item['id']].op for item in (a, b))
                return left.id != right.id and (not new_schedule or not (
                    set(left.outputs) & set(right.inputs) or set(right.outputs) & set(left.inputs)))

            actions = rank_actions(actions, client=client, lane='model', limit=len(actions), compatible=compatible)
            history.append(dict(phase='proposal_order', differs_from_rules=actions != rule_order,
                                legal_pair_count=sum(len(action) > 1 for action in actions),
                                order=actions, rules_top4=rule_order[:MAX_GLOBAL]))
            seen = {_ast_key(program)} if offline_rules else set()
            for action in actions:
                check_deadline()
                if budget.counts['model_exact'] >= MAX_GLOBAL or budget.counts['model_coarse'] >= MAX_LOCAL:
                    break
                moves = tuple(action_moves[key] for key in action)
                trial = deepcopy(program)
                for move in moves:
                    move.update(trial)
                source = _ast_key(trial) if offline_rules else print_program(trial)
                if source in seen:
                    if offline_rules:
                        budget.counts['model_ast_duplicates'] += 1
                    continue
                seen.add(source)
                row = dict(phase='screen', actions=list(action), accepted=False)
                history.append(row)
                try:
                    if tensor_prefix:
                        budget.counts['model_coarse'] += 1
                        coarse_evals += 1
                        progress('coarse_validation')
                        observation = measure(trial, COARSE_SAMPLES, 'tensor')
                        check_deadline()
                        if not accepted(observation):
                            row['rejected'] = 'prefix'
                            continue
                    budget.counts['model_exact'] += 1
                    estimates += 1
                    progress('graph_estimate')
                    row['estimated'] = True
                    tentative = (component_cache.evaluate(trial) if component_cache is not None else
                                 cached_estimate(trial, ctx.weights, ctx.profile, proxy, cache=cache))
                    check_deadline()
                except EXPECTED_FAILURES:
                    row['rejected'] = 'evaluation'
                    continue
                score = tentative['latency_pred_us']
                if not math.isfinite(score):
                    row['rejected'] = 'nonfinite_cost'
                    continue
                plan = tentative.get('refresh_plan') or {}
                row.update(proxy_latency_us=score, boots=tentative.get('boots_pred'),
                           estimate='recorded_placement' if plan else 'graph_proxy',
                           placement=plan.get('variant'), timing=plan.get('timing', tentative.get('planning_timing')))
                if component_cache is not None:
                    row.update(proxy_score=tentative['proxy_score'], components=tentative['recomputed'],
                               component_seconds=tentative['component_seconds'])
                if selected is None or score < selected[0]:
                    selected = score, trial, moves, tentative, action
    except SearchTimeout:
        history.append(dict(phase='screen_stop', accepted=False, reason='exploration_deadline'))
    if selected is None:
        return finish(reason='no_finalist')

    _, finalist, moves, tentative, finalist_action = selected
    if offline_rules:
        history.append(dict(phase='finalist_dispatched', actions=list(finalist_action),
                            seconds=budget.clock()-budget.started))
    reason = None
    try:
        with budget.scoped(full_search=False, deadline=model_end):
            check_deadline()
            check_engine = engine if transformer else ('tensor' if engine_profile == 'tensor' else 'mock')
            if new_schedule:
                check_engine = 'mock'
            progress('final_exact')
            verification_started = budget.clock()
            with budget.scoped(deadline=budget.verification_end(verification_started)):
                if not _exact_check(finalist, ctx, engine=check_engine)['ok']:
                    return finish(reason='exact_mismatch')
                check_deadline()
            exact_seconds = budget.clock() - verification_started
            history.append(dict(phase='final_exact', seconds=exact_seconds, passed=True))
            plan_end = min(model_end - budget.verification_reserve_s, budget.clock() + MAX_PLAN_SECONDS)
            budget.counts['model_full'] += 1
            progress('full_placement')
            estimates += 1
            try:
                with budget.scoped(full_search=True, deadline=plan_end):
                    check_deadline()
                    cost = (component_cache.evaluate(finalist, verify=True) if component_cache is not None else
                            cached_estimate(finalist, ctx.weights, ctx.profile, estimator, cache=cache))
                    check_deadline()
            except SearchTimeout:
                if (finalist.header.refresh != 'agent' or finalist.header.placement != 'program-plan'
                        or ctx.profile == POSEIDON_GPU_PROFILE
                        or tentative.get('refresh_plan', {}).get('variant') != 'depth-dp'):
                    raise
                # Preserve the fallback placement choice through independent confirmation and export.
                finalist = replace(finalist, header=replace(finalist.header, placement='depth-dp-plan'))
                budget.counts['model_depth_fallback'] += 1
                reason = 'verified_depth_dp'
                cost = None

            replay_seconds = (cost or {}).get('refresh_plan', {}).get('replay', {}).get('apply_s', 0)
            verification_end = (model_end if new_schedule else
                                budget.clock() + budget.verification_cap_s - exact_seconds - replay_seconds)
            with budget.scoped(deadline=verification_end):
                check_deadline()
                if cost is None:
                    check_deadline()
                    estimates += 1
                    cost = cached_estimate(finalist, ctx.weights, ctx.profile, estimator, cache=cache)
                    check_deadline()
                    plan = cost['refresh_plan']
                    if plan['variant'] != 'depth-dp' or 'replay' not in plan:
                        return finish(reason='depth_dp_replay_missing')
                plan = cost.get('refresh_plan') or {}
                history.append(dict(phase='final_placement', accepted=False,
                                    actions=list(finalist_action),
                                    estimate='independent_replay' if 'replay' in plan else 'measured_graph',
                                    search_mode=plan.get('search_mode'), placement=plan.get('variant'),
                                    latency_pred_us=cost['latency_pred_us'], boots=cost.get('boots_pred'),
                                    timing=plan.get('timing', cost.get('planning_timing')),
                                    full_program_plan=cost.get('full_program_plan'),
                                    verified_component_placement=cost.get('verified_component_placement'),
                                    component_seconds=cost.get('component_seconds')))
                score = cost['latency_pred_us']
                if before.get('placement_model') == 'program-plan' and before.get('placement_exact') is False:
                    return finish(reason='incumbent_needs_comparable_placement')
                too_many_boots = (offline_rules and before['boots_pred'] is not None and
                                  (cost.get('boots_pred') is None or cost['boots_pred'] > before['boots_pred']))
                if not math.isfinite(score) or score >= baseline_score or too_many_boots or not _resource_fit(cost, ctx):
                    return finish(reason='final_cost_or_resources')
                budget.counts['model_finalist'] += 1
                full_evals += 1
                progress('final_quality', terminal=True)
                quality_started = budget.clock()
                verified = measure(finalist, None, final_engine, cost)
                check_deadline()
                passed = accepted(verified)
                history.append(dict(phase='final_quality', engine=final_engine,
                                    seconds=budget.clock() - quality_started,
                                    feasible=verified['feasible'], passed=passed, **diagnostics(verified)))
                if not passed:
                    return finish(reason='final_quality')
                if new_schedule and budget.packed_validation and task == 'classification' and (
                        criteria_version in NORMALIZED - {'r8-v7'}):
                    full_evals += 1
                    packed_started = budget.clock()
                    count = min(20, verified['total'])
                    peer = measure(finalist, count, 'mock', cost)
                    check_deadline()
                    passed = accepted(peer) and (count < verified['total'] or quality_matches(verified, peer, metric))
                    history.append(dict(phase='final_quality', engine='mock', passed=passed,
                                        feasible=peer['feasible'], seconds=budget.clock() - packed_started,
                                        **diagnostics(peer)))
                    if not passed:
                        return finish(reason='final_engine_mismatch')
                elif not new_schedule and tensor_prefix and final_engine != engine:
                    full_evals += 1
                    peer = measure(finalist, None, engine, cost)
                    check_deadline()
                    passed = accepted(peer) and quality_matches(verified, peer, metric)
                    history.append(dict(phase='final_quality', engine=engine, feasible=peer['feasible'],
                                        passed=passed, **diagnostics(peer)))
                    if not passed:
                        return finish(reason='final_engine_mismatch')
    except SearchTimeout:
        return finish(reason='finalist_deadline')
    except EXPECTED_FAILURES:
        return finish(reason='finalist_evaluation')
    return finish(finalist, cost, verified, moves, reason)

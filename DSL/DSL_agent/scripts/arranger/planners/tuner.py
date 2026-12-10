"""Deterministic activation tuning using held-out validation and predicted cost."""

import copy
from dataclasses import dataclass, field
import time
from ..quality import is_regression, model_metric, quality_fields, quality_matches, strict_tuner_quality

from ..cost import estimate, estimate_normalized, estimate_fast, estimate_normalized_fast
from ..dsl.ir import Program
from ..dsl.printer import print_program
from ..tensor_sim import cached_estimate
from ..kernels import approx
from .agent_tools import _exact_check, validate


LADDER = (255, 127, 63, 31, 15, 7)
TARGET_U = 0.80
N_COARSE = 200
TUNER_MAX_ACC_DROP_PP = 0.3


@dataclass
class TuneResult:
    program: Program
    source: str
    changes: list[dict]
    cost_before: dict
    cost_after: dict
    coarse_evals: int
    full_evals: int
    seconds: float
    history: list[dict]
    feasible: bool
    search: str = "sweep"
    llm_calls: int = 0
    llm_s: float = 0.0
    estimates: int = 0
    accepted_states: list[dict] = field(default_factory=list)


def _strict(result):
    return strict_tuner_quality(result, TUNER_MAX_ACC_DROP_PP)


def in_focus(op, focus):
    """True when no focus is given, or `op` sits on a focus line or is called from one."""
    return focus is None or op.lineno in focus or any(line in focus for line in op.call_lines)


def _changes(original, current):
    changes = []
    for old, new in zip(original.ops, current.ops):
        if old.kind in ('act', 'maxpool'):
            fields=(('domain','degrees') if old.attrs['method']=='composite' else
                    ('domain','iters','deg0') if old.attrs['method']=='newton' else ('domain','deg'))
            for kind in fields:
                if old.attrs[kind] != new.attrs[kind]:
                    changes.append(dict(line=old.lineno, call_lines=list(old.call_lines), kind=kind,
                                        old=old.attrs[kind], new=new.attrs[kind]))
    return changes


def _new_settings(attrs):
    method=attrs['method']
    if method=='remez':
        degree=next((d for d in LADDER if d < attrs['deg']),None)
        return [] if degree is None else [dict(attrs=dict(deg=degree))]
    if method=='newton':
        result=[]
        if attrs['iters']>0:
            result.append(dict(attrs=dict(iters=attrs['iters']-1)))
        degree=next((d for d in LADDER if d < attrs['deg0']),None)
        if degree is not None:
            result.append(dict(attrs=dict(deg0=degree)))
        return result
    from ..backends import CountBackend
    from ..kernels.poly import cheb_eval
    import numpy as np
    b=CountBackend(8)
    depth=approx.activation(b,b.input(0),attrs).depth
    if depth <= 3:
        return []
    sign=np.linspace(attrs['eps'],1.0,2**16)
    for c in approx.fitted_coefficients(attrs):
        sign=cheb_eval(None,sign,c)
    target=float(np.max(np.abs(sign-0.5)))
    try:
        found=approx.search_composite(depth-1,attrs['eps'],target)
    except approx.CompositeSearchError as exc:
        if exc.attempted and len(exc.exclusions)==exc.attempted:
            raise
        # Converged candidates can all miss the current error/depth budget.
        # Keep the current program and expose the search result in history.
        return [dict(attrs=None,search=dict(error=str(exc),attempted=exc.attempted,
                         excluded=len(exc.exclusions),exclusions=exc.exclusions))]
    return [dict(attrs=dict(degrees=tuple(found['degrees'])),search=found)]


def tune(program, ctx, *, budget_s: float = 2400, max_sweeps: int = 1,
         engine: str = "tensor", cache: bool = True, engine_profile: str = "mock",
         client=None, iteration=0, focus=None, baseline_cost=None, baseline_validation=None) -> TuneResult:
    """`focus` (a set of source lines) restricts the descent moves to points on those lines; the domain
    alignment still covers every point."""
    if getattr(ctx, 'prompt_version', 'r8-v4') in ('r8-v8','r8-v9','r8-v10','r8-v11'):
        from ..dsl.interface import require_interface
        require_interface(program, ctx.model_info)
    from ..search_budget import current_search
    from ..transformer_lower import uses_transformer
    if uses_transformer(program):
        from .transformer_tuner import tune as token_tune
        fast = current_search() is not None
        return token_tune(program,ctx,budget_s=budget_s,max_sweeps=max_sweeps,engine=engine,
                          cache=cache,engine_profile=engine_profile,
                          **(dict(client=client,iteration=iteration) if fast or getattr(ctx,'tune_search','sweep')=='llm-select' else {}),
                          **(dict(baseline_cost=baseline_cost, baseline_validation=baseline_validation) if fast else {}),
                          **({} if focus is None else dict(focus=focus)))
    if current_search() is not None:
        from .fast_tuner import tune_bounded
        from .transformer_tuner import _tune_rule, validate_tune_rule
        rule = validate_tune_rule(getattr(ctx, 'prompt_version', 'r8-v4'), _tune_rule.get())
        return tune_bounded(program, ctx, baseline_cost=baseline_cost, baseline_validation=baseline_validation,
                            engine=engine, engine_profile=engine_profile, cache=cache, client=client,
                            focus=focus, rule=rule, transformer=False, budget_s=budget_s)
    if engine_profile not in ("mock", "tensor"):
        raise ValueError('engine_profile must be "mock" or "tensor"')
    if engine_profile == "tensor":
        engine = "tensor"
    started = time.monotonic()
    estimator = estimate_normalized if getattr(ctx,'prompt_version','r8-v4') in ('r8-v7','r8-v8','r8-v9','r8-v10','r8-v11') else estimate
    if getattr(ctx, 'placement', None):
        estimator = estimate_normalized_fast if estimator is estimate_normalized else estimate_fast
    def cost_of(candidate):
        return cached_estimate(candidate, ctx.weights, ctx.profile, estimator, cache=cache)

    def validation(candidate, n=None, cost=None):
        if engine == "mock":
            cost = cost_of(candidate) if cost is None else cost
            return validate(candidate, ctx, n, boot_nodes=cost['boot_nodes'], engine=engine, cache=cache)
        return validate(candidate, ctx, n, engine=engine, cache=cache)

    cur = copy.deepcopy(program)
    before = cost_of(cur)
    history = []
    accepted_states = []
    coarse_evals = full_evals = 0

    def full(candidate):
        nonlocal full_evals
        full_evals += 1
        return validation(candidate)

    def record(phase, candidate, cost, result, accepted, **details):
        regression = is_regression(model_metric(getattr(ctx, 'model_info', None)), result)
        precision = (dict(**quality_fields(result), total=result.get('total'), max_u=result.get('max_u')) if regression else
            dict(agree=result.get('agree'), total=result.get('total'), max_u=result.get('max_u'), top1=result.get('top1'),
                 exact_top1=result.get('exact_top1'), acc_drop_pp=result.get('acc_drop_pp')))
        entry = dict(phase=phase, latency_pred_us=cost['latency_pred_us'],
                     **precision,
                     accepted=accepted, **details)
        history.append(entry)
        observed = (f"relative_error={entry['relative_error']}" if regression else
                    f"agree={entry['agree']}/{entry['total']}")
        print(f"TUNER phase={phase} accepted={accepted} {observed} "
              f"max_u={entry['max_u']} latency_pred_us={entry['latency_pred_us']}", flush=True)

    def finish(candidate, result, feasible):
        after = cost_of(candidate)
        if initial['feasible'] and after['latency_pred_us'] > before['latency_pred_us']:
            candidate, result, after, feasible = copy.deepcopy(program), initial, before, True
            record('rollback_cost', candidate, after, result, False)
        if engine == "tensor":
            verified = validate(candidate, ctx, boot_nodes=after['boot_nodes'],
                                engine="tensor" if engine_profile == "tensor" else "mock", cache=cache)
            metric = model_metric(getattr(ctx, 'model_info', None))
            fields = ('feasible', 'relative_error') if is_regression(metric, result) else ('feasible', 'agree')
            for field in fields:
                matches = quality_matches(result, verified, metric) if field == 'relative_error' else verified[field] == result[field]
                if not matches:
                    raise RuntimeError(
                        f"Final Mock verification differs from tensor: {field} "
                        f"tensor={result[field]!r}, mock={verified[field]!r}")
            result = verified
        record('result', candidate, after, result, feasible, feasible=feasible,
               boot_input_max_abs=result.get('boot_input_max_abs'), worst_acts=result.get('worst_acts', []))
        return TuneResult(candidate, print_program(candidate), _changes(program, candidate), before, after,
                          coarse_evals, full_evals, time.monotonic()-started, history, feasible,
                          accepted_states=accepted_states)

    initial = full(cur)
    if initial['diverged'] or not _exact_check(cur, ctx, **(dict(engine="tensor") if engine_profile == "tensor" else {}))['ok']:
        return finish(cur, initial, False)
    aligned = copy.deepcopy(cur)
    acts = [op for op in aligned.ops if op.kind in ('act', 'maxpool')]
    for op, row in zip(acts, initial['rows']):
        lo, hi = row['obs_min'], row['obs_max']
        if lo is None or hi is None:
            continue
        if op.attrs['method'] in ('minimax_comp','composite'):
            bound = max(abs(lo), abs(hi)) / TARGET_U
            domain = (-bound, bound)
        else:
            center, half = (lo+hi)/2, (hi-lo)/2/TARGET_U
            domain = (center-half, center+half)
        op.attrs['domain'] = tuple(round(value, 3) for value in domain)
    # Degenerate rounded domains cannot be executed; reject this whole alignment.
    if all(op.attrs['domain'][0] < op.attrs['domain'][1] and not (
            op.attrs['method'] in approx.NEW_METHODS and op.attrs.get('fn') in ('inv','rsqrt')
            and op.attrs['domain'][0] <= 0) for op in acts):
        aligned_result = full(aligned)
        aligned_cost = cost_of(aligned)
    else:
        aligned_result = dict(initial, feasible=False)
        aligned_cost = before
    accepted_alignment = _strict(aligned_result)
    record('domain', aligned, aligned_cost, aligned_result, accepted_alignment,
           changes=_changes(program, aligned))
    if accepted_alignment:
        cur, current_result, current_cost = aligned, aligned_result, aligned_cost
    elif initial['feasible']:
        current_result, current_cost = initial, before
        record('rollback_domain', cur, before, initial, False)
    else:
        return finish(copy.deepcopy(program), initial, False)

    for sweep in range(max_sweeps):
        if time.monotonic()-started >= budget_s:
            break
        base = copy.deepcopy(cur)
        base_result = current_result
        accepted = []
        hotspots = current_cost.get('hotspots', [])
        ranked = {(row['line'], tuple(row.get('call_lines', ()))): rank
                  for rank, row in reversed(list(enumerate(sorted(hotspots,
                                      key=lambda row: row.get('latency_share', 0), reverse=True))))}
        order = sorted((index for index, op in enumerate(cur.ops) if op.kind in ('act', 'maxpool') and in_focus(op, focus)),
                       key=lambda index: (ranked.get((cur.ops[index].lineno, cur.ops[index].call_lines), len(ranked)), index))
        for index in order:
            if time.monotonic()-started >= budget_s:
                break
            op = cur.ops[index]
            if op.attrs['method'] in approx.NEW_METHODS:
                for setting in _new_settings(op.attrs):
                    if time.monotonic()-started >= budget_s:
                        break
                    updates=setting['attrs']
                    if updates is None:
                        record('skip_search',cur,current_cost,{},False,act=index,line=op.lineno,
                               call_lines=list(op.call_lines),kind='degrees',search=setting['search'])
                        continue
                    trial=copy.deepcopy(cur)
                    trial.ops[index].attrs.update(updates)
                    cost=cost_of(trial)
                    field=next(iter(updates))
                    detail=dict(act=index,line=op.lineno,call_lines=list(op.call_lines),kind=field,
                                old=cur.ops[index].attrs[field],new=updates[field],sweep=sweep)
                    if 'search' in setting:
                        detail['search']=setting['search']
                    if cost['latency_pred_us'] >= current_cost['latency_pred_us']:
                        record('skip_cost',trial,cost,{},False,**detail)
                        continue
                    result=validation(trial,N_COARSE,cost)
                    coarse_evals += 1
                    record('coarse',trial,cost,result,_strict(result),**detail)
                    if _strict(result):
                        accepted.append((index,dict(updates)))
                        cur,current_cost=trial,cost
                continue
            if op.attrs['method'] != 'cheb':
                continue
            degree = next((degree for degree in LADDER if degree < op.attrs['deg']), None)
            if degree is None:
                continue
            trial = copy.deepcopy(cur)
            trial.ops[index].attrs['deg'] = degree
            cost = cost_of(trial)
            detail = dict(act=index, line=op.lineno, call_lines=list(op.call_lines), kind='deg',
                          old=op.attrs['deg'], new=degree, sweep=sweep)
            if cost['latency_pred_us'] >= current_cost['latency_pred_us']:
                record('skip_cost', trial, cost, {}, False, **detail)
                continue
            result = validation(trial, N_COARSE, cost)
            coarse_evals += 1
            record('coarse', trial, cost, result, _strict(result), **detail)
            if _strict(result):
                accepted.append((index, degree))
                cur, current_cost = trial, cost
        current_result = full(cur)
        record('confirm', cur, current_cost, current_result, _strict(current_result), sweep=sweep)
        if not _strict(current_result):
            # Prefix 0 is the already confirmed sweep base. Search all longer prefixes.
            low, high = 0, len(accepted)-1
            kept, kept_result = base, base_result
            while low < high:
                middle = (low+high+1)//2
                trial = copy.deepcopy(base)
                for index, degree in accepted[:middle]:
                    if isinstance(degree,dict):
                        trial.ops[index].attrs.update(degree)
                    else:
                        trial.ops[index].attrs['deg'] = degree
                result = full(trial)
                cost = cost_of(trial)
                record('prefix', trial, cost, result, _strict(result), prefix=middle, sweep=sweep)
                if _strict(result):
                    low, kept, kept_result = middle, trial, result
                else:
                    high = middle-1
            cur, current_result = kept, kept_result
            current_cost = cost_of(cur)
            record('rollback', cur, current_cost, current_result, True,
                   kept=low, removed=len(accepted)-low, sweep=sweep)
        if print_program(cur) != print_program(base):
            accepted_states.append(dict(source=print_program(cur), cost=copy.deepcopy(current_cost), round=sweep+1))
        if not accepted or time.monotonic()-started >= budget_s:
            break
    return finish(cur, current_result, current_result['feasible'])

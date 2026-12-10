"""Tune a prepared CNN or BERT candidate under the model lane's shared deadline."""

import argparse
import json
import os
from pathlib import Path
import resource
import sys
from uuid import uuid4

import numpy as np

from ..cost import PROFILES
from ..data.samples import StoredSplits
from ..dsl.parser import parse
from ..models.info import ModelInfo
from ..planners.agent_tools import build_context, evaluate
from ..planners.transformer_session import json_safe, load_state
from ..planners.transformer_tuner import tune_rule_scope, validate_tune_rule
from ..planners.tuner import tune
from ..search_budget import SearchTimeout, budget_from_env, check_deadline, write_result
from ..transformer_lower import uses_transformer


def _qwen_components(ctx, budget):
    from .qwen_layered_structure import SegmentLowering, split_program
    from .qwen_staged_generation import Segments
    from ..backends import CountBackend
    from ..cost import estimate_normalized, load_latency
    from ..plan import immutable_weight_key, plan_program
    from ..regional_lowering import ComponentSummary, ComponentSummaryCache, _key

    config = PROFILES[ctx.profile]
    level = config['boot_out_level']
    weights = immutable_weight_key(ctx.weights)
    if weights is None:
        raise ValueError('Component pricing requires the original read-only Qwen weights')
    identity = ('qwen-full24', weights, ctx.profile, _key(config), _key(load_latency(ctx.profile)))

    def estimate_component(part, verify):
        cost = estimate_normalized(part.program, ctx.weights, profile=ctx.profile, verify_plan=False)
        output_count = 34 if part.role == 'layer' else 19
        boundary = 32 if part.role == 'layer' else output_count
        input_levels, output_levels = (level,) * 34, (level,) * output_count
        if verify:
            plan, _, _ = plan_program(part.program, ctx.weights, profile=ctx.profile)
            state = Segments(CountBackend(part.program.header.slots, boot_out_level=level))
            out = state.run(part.program.name, state.inputs, plan, SegmentLowering(part, ctx.weights))
            if len(out) != output_count:
                raise ValueError('Qwen component output layout differs from the typed boundary')
            result = state.normalize(out[:boundary], 'component-boundary') + out[boundary:]
            state.finish(result)
            input_levels = tuple(handle.level for handle in state.inputs)
            output_levels = tuple(handle.level for handle in result)
            if state.metadata['boundary_bootstraps'] != boundary:
                raise ValueError('Qwen component boundary Boot count differs')
        counts = dict(cost['counts'])
        counts['boot'] = counts.get('boot', 0) + boundary
        return ComponentSummary(
            cost['boots_pred'] + boundary,
            cost['latency_pred_us'] + boundary * load_latency(ctx.profile)['bootstrap_single'][config['boot_in_level']],
            boundary, tuple(sorted(counts.items())), cost['rot_keys'], cost['distinct_consts'],
            input_levels, output_levels)

    return ComponentSummaryCache(budget, identity, level,
                                 lambda program: split_program(program, ctx.weight_shapes), estimate_component)


class TimedSearchClient:
    """Record one advisory call without retaining prompts or response content."""

    def __init__(self, client, budget):
        self.client = client
        self.budget = budget

    def chat_once(self, messages, *, purpose, deadline):
        from ..llm import LLMError

        started = self.budget.clock()
        tag = f'{purpose}-{self.budget.llm_mode}-{uuid4().hex}'
        path = self.budget.artifacts / 'model-api.json'
        record = dict(status='started', ledger_purpose=tag, started_s=started - self.budget.started)
        write_result(path, record)
        try:
            reply = self.client.chat_once(messages, purpose=tag, deadline=deadline)
        except LLMError as exc:
            record.update(status='error', error=exc.code)
            raise
        else:
            usage = reply.get('usage', {})
            record.update(status='returned', finish_reason=reply.get('finish_reason'),
                          provider_seconds=reply.get('seconds'),
                          usage={key: usage[key] for key in (
                              'prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens',
                              'prompt_cache_miss_tokens') if key in usage})
            return reply
        finally:
            write_result(path, dict(record, seconds=self.budget.clock() - started))


def run(args, budget):
    started = budget.clock()
    if budget.schedule == 'r14m2':
        budget.timing['cold_start_s'] = started - budget.started
    saved = load_state(args.session) if args.session is not None else None
    requested_rule = getattr(args, 'tune_rule', None)
    if saved is None:
        source = args.program.read_text()
        prompt_version = args.prompt_version or 'r8-v11'
        engine_profile = args.engine_profile or 'tensor'
        rule = validate_tune_rule(prompt_version, requested_rule)
        focus = None
    else:
        pending = saved.get('pending')
        if saved.get('phase') != 'tune' or not isinstance(pending, dict) or not pending.get('source'):
            raise ValueError('Require a prepared SESSION.json with its original pending tune candidate')
        source = pending['source']
        prompt_version = saved['prompt_version']
        engine_profile = saved['engine_profile']
        if args.prompt_version not in (None, prompt_version) or args.engine_profile not in (None, engine_profile):
            raise ValueError('Prepared session and requested validation policy differ')
        focus = pending.get('focus')
        rule = validate_tune_rule(prompt_version, saved.get('tune_rule'))
        if requested_rule is not None and validate_tune_rule(prompt_version, requested_rule) != rule:
            raise ValueError('Prepared session and requested tuning rule differ')

    model_path = args.model_dir
    program = parse(source)
    placement = program.header.placement
    if saved is not None and saved.get('placement') is not None and saved['placement'] != placement:
        raise ValueError('Prepared session and program placement differ')
    try:
        with budget.scoped(full_search=False, deadline=budget.model_end):
            check_deadline()
            prepare_started = budget.clock()
            info = ModelInfo.load(model_path)
            if saved is not None and saved.get('split_version') is not None and (
                    saved['split_version'] != info.split.get('version')):
                raise ValueError('Prepared session and held-out split version differ')
            causal = budget.schedule == 'r14m2' and info.task == 'causal_lm' and uses_transformer(program)
            if uses_transformer(program) and info.task != 'classification' and not causal:
                raise ValueError('The bounded Transformer tuner requires a classification model')
            calibration = json.loads((model_path / 'calibration.json').read_text())
            samples = StoredSplits(model_path / 'samples', info)
            ctx = build_context(info, calibration, samples=samples)
            for weight in ctx.weights.values():
                if isinstance(weight, np.ndarray):
                    weight.flags.writeable = False
            ctx.prompt_version = prompt_version
            ctx.profile = args.profile
            ctx.placement = placement if program.header.refresh == 'agent' else None
            check_deadline()
            baseline_started = budget.clock()
            # Price the incumbent under its declared placement once. Comparing a
            # finalist's four-way result with the incumbent's depth proxy can
            # admit a slowdown. This admission is inside the shared task clock
            # and separate from the finalist's one search.
            baseline_attempts = budget.counts['full_estimates']
            components = _qwen_components(ctx, budget) if causal else None
            with budget.scoped(full_search=True, deadline=budget.model_exploration):
                if components is not None:
                    from ..planners.transformer_tuner import measure_tuning, tuning_rejections
                    validation = measure_tuning(program, ctx, None, rule=rule, engine='tensor')
                    feasible = validation['feasible'] and not tuning_rejections(validation, ctx, rule)
                    feedback = dict(stage='complete', feasible=feasible, validation=validation,
                                    cost=components.evaluate(program, verify=True) if feasible else {})
                else:
                    feedback = evaluate(source, ctx, engine_profile=engine_profile)
                check_deadline()
            budget.counts['model_incumbent_full'] = budget.counts['full_estimates'] - baseline_attempts
            if feedback['stage'] != 'complete' or not feedback['feasible'] or feedback.get('stop'):
                return dict(status='baseline_rejected', stage=feedback['stage'],
                            seconds=budget.clock() - started)
            baseline_validation = dict(feedback['validation'], feasible=True)
            baseline = json_safe(dict(
                cost=feedback['cost'], validation=baseline_validation, label='baseline',
                validation_scope='internal_heldout', profile=ctx.profile,
                committed_s=budget.clock() - budget.started, tune_rule=rule))
            budget.save_candidate('model', dict(baseline, source=source))
            stages = dict(prepare_s=baseline_started - prepare_started,
                          baseline_s=budget.clock() - baseline_started)
            if budget.artifacts is not None:
                write_result(budget.artifacts / 'model-baseline.json', dict(baseline, stages=stages))

            client = None
            ledger = os.environ.get('PT_AGENT_SEARCH_LLM_BUDGET_PATH')
            if ledger and budget.llm_mode != 'rules':
                from ..llm import LLMClient
                call_limit = int(os.environ.get('PT_AGENT_SEARCH_LLM_CALL_LIMIT', '450'))
                if call_limit <= 0:
                    raise ValueError('The shared Provider call limit must be positive')
                client = TimedSearchClient(LLMClient(Path(ledger), max_total_calls=call_limit,
                                                     max_tokens=4096), budget)
            tune_started = budget.clock()
            with tune_rule_scope(rule):
                if components is None:
                    result = tune(program, ctx, engine_profile=engine_profile, client=client, focus=focus,
                                  baseline_cost=feedback['cost'], baseline_validation=baseline_validation)
                else:
                    from ..planners.fast_tuner import tune_bounded
                    result = tune_bounded(program, ctx, baseline_cost=feedback['cost'],
                                          baseline_validation=baseline_validation, engine='tensor',
                                          engine_profile=engine_profile, cache=True, client=client,
                                          focus=focus, rule=rule, transformer=True, budget_s=300,
                                          component_cache=components)
            check_deadline()
            if result.feasible and result.changes:
                budget.save_candidate('model', json_safe(dict(
                    source=result.source, cost=result.cost_after, validation=result.history[-1],
                    label='tuned', validation_scope='internal_heldout', profile=ctx.profile,
                    committed_s=budget.clock() - budget.started)))
            stages['tune_s'] = budget.clock() - tune_started
            return dict(status='complete', tuned=bool(result.feasible and result.changes),
                        counts=dict(budget.counts), seconds=budget.clock() - started,
                        reason=result.history[-1]['reason'], estimates=result.estimates,
                        validation_evaluations=result.full_evals,
                        baseline_placement=feedback['cost'].get('placement_variant'),
                        counts_behind_deadline=budget.clock() < budget.deadline,
                        stages=stages, history=result.history, timing=budget.timing,
                        region_hits=budget.counts['region_hits'], region_misses=budget.counts['region_misses'])
    except SearchTimeout:
        return dict(status='deadline', counts=dict(budget.counts), seconds=budget.clock() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True,
                        help='Prepared ModelInfo, calibration and original samples directory')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--session', type=Path, help='Saved pending SESSION.json')
    source.add_argument('--program', type=Path, help='Prepared PT-DSL program')
    parser.add_argument('--profile', choices=tuple(PROFILES), default='qwen48')
    parser.add_argument('--prompt-version', choices=tuple(f'r8-v{index}' for index in range(4, 12)))
    parser.add_argument('--engine-profile', choices=('tensor', 'mock'))
    parser.add_argument('--tune-rule', help='Existing precision acceptance rule used for each finalist')
    args = parser.parse_args()
    budget = budget_from_env('model')
    if budget is None:
        parser.error('Launch this worker through arranger.fast_search')
    result = json_safe(run(args, budget))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result['peak_rss_bytes'] = peak if sys.platform == 'darwin' else peak * 1024
    write_result(budget.artifacts / 'model-tuning.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'history'}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

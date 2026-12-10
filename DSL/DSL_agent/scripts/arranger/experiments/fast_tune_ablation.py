"""Compare matched model tuning modes on independent equal task clocks."""

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys

from ..fast_search import supervise
from ..search_budget import LLM_MODES, SCHEDULES, write_result


QUALITY_FIELDS = (
    'feasible', 'total', 'agree', 'agreement_pct', 'top1', 'exact_top1',
    'acc_drop_pp', 'relative_error', 'logit_rel_err', 'max_u',
    'max_u_calibrated', 'max_u_analytic', 'n_diverged',
)


def _read(path):
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def _candidate(record):
    if not record:
        return None
    cost, quality = record['cost'], record['validation']
    plan = cost.get('refresh_plan') or {}
    return dict(
        label=record['label'], validation_scope=record['validation_scope'], profile=record['profile'],
        committed_s=record.get('committed_s'), latency_pred_us=cost.get('latency_pred_us'),
        boots_pred=cost.get('boots_pred'), placement_model=cost.get('placement_model'),
        placement_variant=plan.get('variant', cost.get('placement_variant')),
        placement_search=plan.get('search_mode'), quality={name: quality.get(name) for name in QUALITY_FIELDS},
    )


def _provider(record, ledger):
    if not record or ledger is None:
        return record or None
    tag = record['ledger_purpose']
    with ledger.open() as stream:
        # Writers use the same advisory lock. Avoid a blocking diagnostic if
        # another authorized task currently owns the ledger.
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(record, ledger_record='busy')
        matches = []
        for line in stream:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get('purpose') == tag:
                matches.append(entry)
    if len(matches) != 1:
        return dict(record, ledger_record='unavailable' if not matches else 'ambiguous')
    entry, = matches
    fields = ('status', 'seconds', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'error')
    return dict(record, ledger_record={name: entry.get(name) for name in fields})


def _summarize(directory, ledger):
    if not directory.exists():
        return None
    supervisor = _read(directory / 'REPORT.json')
    tuning = _read(directory / 'model-tuning.json')
    progress = _read(directory / 'model-progress.json')
    candidate = _read(directory / 'model-candidate.json')
    baseline = _read(directory / 'model-baseline.json')
    if not baseline and candidate.get('label') == 'baseline':
        baseline = candidate
    counts = tuning.get('counts', progress.get('counts', {}))
    phases = tuning.get('history', progress.get('history', []))
    final_plan = next((phase for phase in phases if phase['phase'] == 'final_placement'), None)
    final_quality = [phase for phase in phases if phase['phase'] == 'final_quality']
    proposal = next((phase for phase in phases if phase['phase'] == 'proposal_order'), None)
    evaluated = [phase['actions'] for phase in phases if phase.get('estimated')]
    qualified = candidate.get('label') == 'tuned' and bool(candidate['validation'].get('feasible'))
    return dict(
        supervisor=supervisor.get('lanes', {}).get('model', {'status': 'interrupted'}),
        task_seconds=supervisor.get('seconds'), worker_status=tuning.get('status'),
        stages=tuning.get('stages', baseline.get('stages')),
        reason=tuning.get('reason') or supervisor.get('lanes', {}).get('model', {}).get('deadline_phase'),
        last_phase=progress.get('phase'),
        baseline=_candidate(baseline), candidate=_candidate(candidate),
        api=_provider(_read(directory / 'model-api.json'), ledger),
        selector_calls=counts.get('model_llm_calls'), selector_seconds=counts.get('model_llm_seconds'),
        finalists=counts.get('model_finalist'), full_plans=counts.get('model_full'),
        validation_passes=tuning.get('validation_evaluations'), counts=counts,
        proposal_order=proposal, finalist_plan=final_plan, finalist_quality=final_quality,
        evaluated_actions=evaluated,
        ttfi_s=candidate.get('committed_s') if qualified else None,
        qualified_improvement_rate=int(qualified),
    )


def _paired(rules, mode):
    baseline = rules['baseline']
    reference, candidate = rules['candidate'], mode['candidate']
    fields = ('profile', 'validation_scope', 'latency_pred_us', 'boots_pred', 'placement_model',
              'placement_variant', 'quality')
    matched = bool(baseline and mode['baseline'] and all(
        baseline[field] == mode['baseline'][field] for field in fields))
    report = dict(matched_baseline=matched, both_feasible=False, latency_saved_us=None,
                  latency_saved_fraction=None, boots_saved=None)
    if not matched or not reference or not candidate or not (
            reference['quality']['feasible'] and candidate['quality']['feasible']):
        return report
    report['both_feasible'] = True
    # Both values use the same registered profile, even when final placement differs.
    first, second = reference['latency_pred_us'], candidate['latency_pred_us']
    if type(first) in (float, int) and type(second) in (float, int) and 0 < first and (
            math.isfinite(first) and math.isfinite(second)):
        report.update(latency_saved_us=first - second, latency_saved_fraction=(first - second) / first)
    first, second = reference['boots_pred'], candidate['boots_pred']
    if type(first) is int and type(second) is int:
        report['boots_saved'] = first - second
    return report


def _llm_value(records, controls):
    rules = records.get('rules', {})
    rule_actions = {tuple(action) for action in rules.get('evaluated_actions', ())}
    gain = False
    for name, row in records.items():
        actions = {tuple(action) for action in row['evaluated_actions']}
        finalist = tuple((row['finalist_plan'] or {}).get('actions', ()))
        has_pair = bool((row['proposal_order'] or {}).get('legal_pair_count'))
        row['differs_from_rules'] = name != 'rules' and bool(rules) and (actions != rule_actions or has_pair)
        row['finalist_hit'] = bool(name != 'rules' and rules and row['qualified_improvement_rate'] and
                                   finalist and (len(finalist) > 1 or finalist not in rule_actions))
        if name not in controls or not row['qualified_improvement_rate']:
            continue
        comparison = controls[name]
        rule_time, candidate_time = rules['ttfi_s'], row['ttfi_s']
        faster = rule_time is not None and candidate_time is not None and candidate_time <= .85 * rule_time
        latency = (comparison['latency_saved_fraction'] or 0) >= .02
        boots = rules['candidate']['boots_pred'] if rules['candidate'] else None
        boot_gain = bool(boots and (comparison['boots_saved'] or 0) >= .02 * boots)
        quality = (row['candidate'] or {}).get('quality', {})
        reference = (rules['candidate'] or {}).get('quality', {})
        quality_ok = all(type(quality.get(field)) in (float, int) and type(value) in (float, int) and
                         relation * quality[field] >= relation * value for field, relation in (
                             ('agreement_pct', 1), ('top1', 1), ('acc_drop_pp', -1),
                             ('max_u', -1), ('max_u_calibrated', -1), ('max_u_analytic', -1),
                             ('logit_rel_err', -1), ('relative_error', -1), ('n_diverged', -1))
                         if (value := reference.get(field)) is not None)
        gain |= (comparison['both_feasible'] and quality_ok and
                 row['qualified_improvement_rate'] >= rules['qualified_improvement_rate'] and
                 (faster or latency or boot_gain))
    return 'LLM_GAIN_OBSERVED' if gain else 'NO_LLM_GAIN_PREFER_RULES'


def run_ablation(*, artifacts, model_dir, source, session=False, modes=('rules',), seconds=300,
                 profile='qwen48', prompt_version=None, engine_profile=None, llm_budget_path=None,
                 llm_call_limit=None, tune_rule=None, schedule='legacy', packed_validation=False):
    selected = tuple(dict.fromkeys(modes))
    if not selected or any(mode not in LLM_MODES for mode in selected):
        raise ValueError('Choose at least one registered tuning mode')
    if not math.isfinite(seconds) or not 0 < seconds <= 300:
        raise ValueError('Each paired arm requires a positive budget of at most 300 seconds')
    ledger = Path(llm_budget_path).resolve(strict=True) if llm_budget_path is not None else None
    if any(mode != 'rules' for mode in selected) and (ledger is None or not ledger.is_file()):
        raise ValueError('Rank and combine require an explicitly authorized existing Provider ledger')
    if llm_call_limit is not None and (ledger is None or type(llm_call_limit) is not int or llm_call_limit <= 0):
        raise ValueError('An explicit positive Provider call limit requires its existing ledger')
    model = Path(model_dir).resolve(strict=True)
    source = Path(source).resolve(strict=True)
    command = [sys.executable, '-B', '-m', 'arranger.experiments.fast_tune_saved',
               '--model-dir', str(model), '--session' if session else '--program', str(source),
               '--profile', profile]
    if prompt_version is not None:
        command.extend(('--prompt-version', prompt_version))
    if engine_profile is not None:
        command.extend(('--engine-profile', engine_profile))
    if tune_rule is not None:
        command.extend(('--tune-rule', tune_rule))
    manifest = dict(version=1, seconds_per_arm=seconds, command=command)
    if schedule != 'legacy' or packed_validation:
        manifest.update(schedule=schedule, packed_validation=packed_validation)
    directory = Path(artifacts).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'ablation.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = directory / 'manifest.json'
        if manifest_path.exists():
            if _read(manifest_path) != manifest:
                raise ValueError('Existing ablation has different model inputs, executable, or timing policy')
        elif any((directory / mode).exists() for mode in LLM_MODES):
            raise ValueError('Existing arms require their original matched ablation manifest')
        else:
            write_result(manifest_path, manifest)
        if any(mode != 'rules' for mode in selected):
            bound = directory / 'provider-ledger.json'
            setting = dict(path=str(ledger), call_limit=450 if llm_call_limit is None else llm_call_limit)
            if bound.exists() and _read(bound) != setting:
                raise ValueError('All paid arms must use the same originally supplied ledger')
            if not bound.exists():
                write_result(bound, setting)
        for mode in selected:
            arm = directory / mode
            # A directory is created before the supervisor starts a process.
            # Preserve an interrupted arm as an attempt on resumption as well.
            if not arm.exists():
                if mode != 'rules' and schedule == 'r14m2':
                    rules = _summarize(directory / 'rules', None) or {}
                    checks = rules.get('finalist_quality', ())
                    if (rules.get('worker_status') != 'complete' or rules['supervisor']['status'] != 'finished'
                            or not checks or packed_validation and not any(
                                item.get('engine') == 'mock' for item in checks)):
                        continue
                supervise(artifacts=arm, model=command, llm_mode=mode, seconds=seconds,
                          llm_budget_path=ledger if mode != 'rules' else None,
                          **(dict(schedule=schedule, packed_validation=packed_validation)
                             if schedule != 'legacy' or packed_validation else {}),
                          **(dict(llm_call_limit=llm_call_limit)
                             if mode != 'rules' and llm_call_limit is not None else {}))
        records = {}
        for mode in LLM_MODES:
            arm = _summarize(directory / mode, ledger if mode != 'rules' else None)
            if arm is not None:
                records[mode] = arm
        controls = {mode: _paired(records['rules'], row) for mode, row in records.items()
                    if mode != 'rules' and 'rules' in records}
        result = dict(manifest=manifest, arms=records, paired_with_rules=controls,
                      llm_value_verdict=_llm_value(records, controls),
                      latency_scope='Predicted operation latency from the common profile in microseconds',
                      quality_scope='Internal held-out validation')
        write_result(directory / 'ABLATION.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--program', type=Path)
    source.add_argument('--session', type=Path)
    parser.add_argument('--seconds', type=float, default=300)
    parser.add_argument('--budget-schedule', choices=SCHEDULES, default='legacy')
    parser.add_argument('--packed-validation', action='store_true')
    parser.add_argument('--profile', default='qwen48')
    parser.add_argument('--prompt-version', choices=tuple(f'r8-v{index}' for index in range(4, 12)))
    parser.add_argument('--engine-profile', choices=('tensor', 'mock'))
    parser.add_argument('--tune-rule', help='Existing precision acceptance rule shared across arms')
    parser.add_argument('--modes', choices=LLM_MODES, nargs='+')
    parser.add_argument('--llm-budget-path', type=Path, help='Existing authorized shared call ledger')
    parser.add_argument('--llm-call-limit', type=int, help='Absolute call limit for the shared ledger')
    args = parser.parse_args()
    modes = args.modes or (LLM_MODES if args.llm_budget_path is not None else ('rules',))
    result = run_ablation(artifacts=args.artifacts, model_dir=args.model_dir,
                          source=args.session or args.program, session=args.session is not None,
                          modes=modes, seconds=args.seconds, profile=args.profile,
                          prompt_version=args.prompt_version, engine_profile=args.engine_profile,
                          llm_budget_path=args.llm_budget_path, llm_call_limit=args.llm_call_limit,
                          tune_rule=args.tune_rule, schedule=args.budget_schedule,
                          packed_validation=args.packed_validation)
    print(json.dumps({'arms': {name: row['supervisor']['status'] for name, row in result['arms'].items()},
                      'report': str(args.artifacts / 'ABLATION.json')}, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

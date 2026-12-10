"""Verify schedule compatibility and the measured one-shot ranking policy."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arranger.dsl.parser import parse
from arranger.experiments.fast_tune_ablation import _llm_value, _paired, _summarize
from arranger.planners.search_selector import rank_actions
from arranger.search_budget import SearchBudget, SearchTimeout, check_deadline, write_result


class BudgetSelectorTests(unittest.TestCase):
    def test_r14m2_schedule_removes_40s_verification_truncation_while_keeping_legacy_compat(self):
        from arranger.planners import fast_tuner, tuner
        from arranger.tests.test_fast_tuner import estimate, observation, source

        for schedule, expected in (('legacy', 40), ('r14m2', 290)):
            now = 0.
            budget = SearchBudget(clock=lambda: now, schedule=schedule)
            ctx = SimpleNamespace(profile='qwen48', weights={}, val_labels=[0], prompt_version='r8-v4')

            def validate(program, ctx, n, **kwargs):
                nonlocal now
                if n is None:
                    self.assertEqual(budget.deadline, expected)
                    now = 70.
                return observation()

            with budget.scoped(), patch.object(fast_tuner, 'validate', side_effect=validate), \
                    patch.object(fast_tuner, 'cached_estimate', return_value=estimate(50)), \
                    patch.object(fast_tuner, '_exact_check', return_value={'ok': True}) as exact:
                result = tuner.tune(parse(source()), ctx, engine_profile='tensor', baseline_cost=estimate(100),
                                    baseline_validation=observation())
            self.assertEqual(bool(result.changes), schedule == 'r14m2')
            self.assertEqual(exact.call_args.kwargs['engine'], 'mock' if schedule == 'r14m2' else 'tensor')
        self.assertEqual(SearchBudget(started=0).verification_cap_s, 40.)

    def test_dual_model_300s_clock_isolation_and_atomic_baseline_retention(self):
        with TemporaryDirectory() as directory:
            now = 0.
            bert, qwen = (SearchBudget(clock=lambda: now, started=0, schedule='r14m2', dual_models=True,
                                        model_index=i, artifacts=Path(directory) / str(i)) for i in range(2))
            self.assertEqual((bert.model_start, bert.model_exploration, bert.model_end), (0, 95, 142))
            self.assertEqual((qwen.model_start, qwen.model_exploration, qwen.model_end), (145, 245, 288))
            self.assertEqual(bert.end, qwen.end)
            for budget in (bert, qwen):
                now = budget.model_start
                budget.save_candidate('model', {'label': 'baseline'})
                with budget.scoped(deadline=budget.model_end):
                    now = budget.model_end
                    with self.assertRaises(SearchTimeout):
                        check_deadline()
                saved = json.loads((budget.artifacts / 'model-candidate.json').read_text())
                self.assertEqual(saved, {'label': 'baseline'})

    def test_enriched_selector_keeps_desensitization_and_slot0_rule_protection(self):
        private = ['privateFirst', 'privateSecond', 'privateThird']
        public = dict(op_group='softmax', layer_index=2, move_kind='deg', old_val=15, new_val=7,
                      est_depth_saved=1, site_boots=4, site_latency_share=.2, cal_max_u=.7,
                      cal_u_headroom=.3, boot_barrier_slack=3, cal_sensitivity_rank=1)
        actions = [dict(id=key, public=dict(public, secret='privateContent')) for key in private]

        def once(messages, *, purpose, deadline):
            self.assertEqual(deadline, 12.)
            payload = json.loads(messages[-1]['content'])
            self.assertEqual(payload[0], dict(public, id='0'))
            self.assertNotIn('private', str(messages))
            return {'content': json.dumps(dict(ranking=['2', '0', '1'],
                                              pairs=[['0', '1'], ['1', '2']]))}

        budget = SearchBudget(clock=lambda: 0., llm_mode='combine', schedule='r14m2')
        with budget.scoped():
            choices = rank_actions(actions, client=SimpleNamespace(chat_once=once),
                                   compatible=lambda a, b: a['id'] != private[0])
        self.assertEqual(choices[0], (private[0],))
        self.assertEqual(choices[1], (private[1], private[2]))
        self.assertNotIn((private[0], private[1]), choices)

    def test_ablation_summary_computes_ttfi_finalist_hit_and_verdict(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = dict(label='baseline', validation_scope='internal_heldout', profile='qwen48',
                            cost=dict(latency_pred_us=100, boots_pred=10),
                            validation=dict(feasible=True, agreement_pct=100., max_u=.5))
            rows = {}
            for mode, action, seconds, latency in (('rules', 'm1', 200, 90), ('rank', 'm5', 150, 89)):
                run = root / mode
                run.mkdir()
                history = [dict(phase='screen', estimated=True, actions=[action]),
                           dict(phase='final_placement', actions=[action])]
                for filename, value in (
                        ('model-tuning.json', dict(history=history)), ('model-baseline.json', baseline),
                        ('model-candidate.json', dict(baseline, label='tuned',
                                                      cost=dict(latency_pred_us=latency, boots_pred=10),
                                                      committed_s=seconds))):
                    write_result(run / filename, value)
                rows[mode] = _summarize(run, None)
            verdict = _llm_value(rows, {'rank': _paired(rows['rules'], rows['rank'])})
            self.assertEqual(verdict, 'LLM_GAIN_OBSERVED')
            self.assertTrue(rows['rank']['differs_from_rules'])
            self.assertTrue(rows['rank']['finalist_hit'])
            self.assertEqual(rows['rank']['ttfi_s'], 150)
            self.assertEqual(rows['rank']['qualified_improvement_rate'], 1)

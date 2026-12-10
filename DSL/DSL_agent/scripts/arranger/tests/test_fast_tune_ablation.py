"""Matched-arm accounting and recovery without contacting a Provider."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from arranger.experiments import fast_tune_ablation as ablation
from arranger.experiments.fast_tune_saved import TimedSearchClient
from arranger.search_budget import SearchBudget, write_result


def candidate(label, latency, boots=10):
    return dict(label=label, validation_scope='internal_heldout', profile='qwen48', committed_s=1,
                source='private test program', cost=dict(latency_pred_us=latency, boots_pred=boots,
                                                       placement_model='depth-dp'),
                validation=dict(feasible=True, total=20, agree=20, acc_drop_pp=0, max_u=.3))


class FastTuneAblationTests(unittest.TestCase):
    def options(self, root):
        model = root / 'model'
        model.mkdir()
        program = root / 'frozen.ptdsl'
        program.write_text('same saved candidate')
        return dict(model_dir=model, source=program, artifacts=root / 'results', seconds=15,
                    prompt_version='r8-v4', engine_profile='tensor')

    @staticmethod
    def fake_run(*, artifacts, model, llm_mode, seconds, llm_budget_path, llm_call_limit=None):
        artifacts.mkdir()
        baseline = candidate('baseline', 1000)
        write_result(artifacts / 'model-baseline.json', baseline)
        write_result(artifacts / 'model-candidate.json',
                     candidate('tuned', 800 if llm_mode == 'rank' else 900))
        write_result(artifacts / 'REPORT.json', dict(lanes=dict(model=dict(status='finished')), seconds=2))
        write_result(artifacts / 'model-tuning.json',
                     dict(status='complete', counts=dict(model_full=1, model_finalist=1),
                          history=[dict(phase='final_quality', passed=True, engine='mock', total=20)]))
        if llm_budget_path is not None:
            write_result(artifacts / 'model-api.json',
                         dict(ledger_purpose=f'test-{llm_mode}', status='returned', seconds=.2))

    def test_matches_executable_inputs_budget_and_ledger_accounting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.options(root)
            ledger = root / 'calls.jsonl'
            ledger.write_text(json.dumps(dict(purpose='test-rank', status=200, seconds=.15,
                                              prompt_tokens=50, completion_tokens=7)) + '\n')
            with patch.object(ablation, 'supervise', side_effect=self.fake_run) as run:
                result = ablation.run_ablation(**options, modes=('rules', 'rank', 'combine'),
                                               llm_budget_path=ledger, llm_call_limit=546)
            args = [call.kwargs for call in run.call_args_list]
            self.assertEqual([entry['llm_mode'] for entry in args], ['rules', 'rank', 'combine'])
            self.assertTrue(all(item['model'] == args[0]['model'] and item['seconds'] == 15 for item in args))
            self.assertEqual([item['llm_budget_path'] for item in args], [None, ledger.resolve(), ledger.resolve()])
            self.assertEqual([item.get('llm_call_limit') for item in args], [None, 546, 546])
            rank = result['arms']['rank']
            self.assertEqual(rank['api']['ledger_record']['completion_tokens'], 7)
            self.assertEqual(rank['candidate']['quality']['agree'], 20)
            self.assertEqual(rank['finalist_quality'][0]['total'], 20)
            self.assertEqual(rank['finalists'], 1)
            self.assertTrue(result['paired_with_rules']['rank']['both_feasible'])
            self.assertAlmostEqual(result['paired_with_rules']['rank']['latency_saved_fraction'], 1 / 9)

    def test_resume_preserves_already_attempted_paid_arm_even_with_no_receipt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            options = self.options(root)
            ledger = root / 'calls.jsonl'
            ledger.touch()
            with patch.object(ablation, 'supervise', side_effect=self.fake_run) as first:
                ablation.run_ablation(**options)
            first.assert_called_once()
            interrupted = options['artifacts'] / 'rank'
            interrupted.mkdir()
            write_result(interrupted / 'model-api.json',
                         dict(status='started', ledger_purpose='interrupted-acquired'))
            with patch.object(ablation, 'supervise', side_effect=self.fake_run) as resumed:
                result = ablation.run_ablation(**options, modes=('rules', 'rank', 'combine'),
                                               llm_budget_path=ledger)
            resumed.assert_called_once()
            self.assertEqual(resumed.call_args.kwargs['llm_mode'], 'combine')
            self.assertEqual(result['arms']['rank']['supervisor']['status'], 'interrupted')
            self.assertEqual(result['arms']['rank']['api']['status'], 'started')
            self.assertEqual(result['arms']['rank']['api']['ledger_record'], 'unavailable')
            self.assertFalse(result['paired_with_rules']['rank']['both_feasible'])

    def test_paid_opt_in_must_explicitly_name_existing_ledger(self):
        with TemporaryDirectory() as directory:
            options = self.options(Path(directory))
            with patch.object(ablation, 'supervise') as run:
                with self.assertRaisesRegex(ValueError, 'existing Provider ledger'):
                    ablation.run_ablation(**options, modes=('rank',))
            run.assert_not_called()
            self.assertFalse(options['artifacts'].exists())

    def test_timing_record_contains_only_allowed_provider_usage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            budget = SearchBudget(artifacts=root, clock=lambda: 15.)
            original = Mock()
            original.chat_once.return_value = dict(
                content='private reply contents', usage=dict(prompt_tokens=11, completion_tokens=9, payload=1000),
                seconds=.1, finish_reason='stop')
            logged = TimedSearchClient(original, budget)
            logged.chat_once([{'content': 'private prompt contents'}], purpose='fast-tune-model', deadline=17.)
            raw = (root / 'model-api.json').read_text()
            self.assertNotIn('private', raw)
            self.assertNotIn('payload', raw)
            record = json.loads(raw)
            self.assertEqual(record['usage'], {'prompt_tokens': 11, 'completion_tokens': 9})
            self.assertEqual(original.chat_once.call_args.kwargs['purpose'], record['ledger_purpose'])


if __name__ == '__main__':
    unittest.main()

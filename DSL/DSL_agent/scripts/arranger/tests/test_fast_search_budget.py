import fcntl
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from arranger.fast_search import supervise
from arranger.llm import LLMClient, LLMError
from arranger.planners.search_selector import rank_actions
from arranger.search_budget import SearchBudget, SearchTimeout, check_deadline, current_search


class SearchBudgetTests(unittest.TestCase):
    def test_combined_deadlines_and_nested_scope(self):
        now = [1000.]
        budget = SearchBudget(combined=True, clock=lambda: now[0])
        self.assertEqual((budget.model_exploration, budget.model_end, budget.gpu_exploration,
                          budget.gpu_dispatch, budget.end), (1140, 1180, 1260, 1285, 1300))
        with budget.scoped(deadline=1080, full_search=False):
            with budget.scoped(deadline=1290, full_search=True):
                self.assertIs(current_search(), budget)
                self.assertEqual(budget.deadline, 1080)
                self.assertTrue(budget.full_search)
                now[0] = 1080
                with self.assertRaises(SearchTimeout):
                    check_deadline()
            self.assertFalse(budget.full_search)
        self.assertIsNone(current_search())
        self.assertTrue(budget.full_search)

    def test_supervisor_handoff_and_timeout_preserve_only_committed_candidate(self):
        worker = (
            "import os, sys, time; from arranger.search_budget import budget_from_env; "
            "lane = sys.argv[1]; budget = budget_from_env(lane); "
            "budget.save_candidate(lane, dict(start=budget.started, lane=lane)); "
            "time.sleep(60) if lane == 'gpu' else None"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'task'
            result = supervise(artifacts=path, model=[sys.executable, '-B', '-c', worker, 'model'],
                               gpu=[sys.executable, '-B', '-c', worker, 'gpu'], seconds=1.2)
            self.assertEqual(result['lanes']['model']['status'], 'finished')
            self.assertEqual(result['lanes']['gpu']['status'], 'deadline')
            self.assertTrue(result['lanes']['gpu']['candidate'])
            model = json.loads((path / 'model-candidate.json').read_text())
            gpu = json.loads((path / 'gpu-candidate.json').read_text())
            self.assertEqual(model['start'], gpu['start'])
            self.assertLess(result['seconds'], 4)
            self.assertEqual(result, json.loads((path / 'REPORT.json').read_text()))

    def test_supervisor_stops_uninterruptible_final_verification(self):
        worker = (
            "import time; from arranger.search_budget import budget_from_env, write_result; "
            "budget = budget_from_env('model'); "
            "budget.save_candidate('model', dict(label='baseline')); "
            "write_result(budget.artifacts/'model-progress.json', "
            "dict(phase='final_quality', terminal_deadline=time.monotonic()+.2)); "
            "time.sleep(60)"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'task'
            result = supervise(artifacts=path, model=[sys.executable, '-B', '-c', worker], seconds=2)
            lane = result['lanes']['model']
            self.assertEqual((lane['status'], lane['deadline_phase']), ('deadline', 'final_quality'))
            self.assertLess(lane['seconds'], 1.5)
            self.assertEqual(json.loads((path / 'model-candidate.json').read_text()), {'label': 'baseline'})

    def test_one_shot_provider_does_not_wait_for_locked_accounting(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'calls.jsonl'
            with path.open('w') as locked:
                fcntl.flock(locked.fileno(), fcntl.LOCK_EX)
                started = time.monotonic()
                with patch('arranger.llm.load_api_key') as credentials:
                    with self.assertRaisesRegex(LLMError, 'transport_timeout'):
                        LLMClient(path).chat_once([], purpose='test', deadline=started + .05)
                credentials.assert_not_called()
                self.assertLess(time.monotonic() - started, .5)
            self.assertEqual(path.read_text(), '')


class SearchSelectorTests(unittest.TestCase):
    class Client:
        def __init__(self, response):
            self.response = response
            self.calls = []

        def chat_once(self, messages, *, purpose, deadline):
            self.calls.append((messages, purpose, deadline))
            return {'content': json.dumps(self.response)}

    actions = [dict(id=name, public=dict(role='rescale', risk=ix, secret='private-weight'))
               for ix, name in enumerate(('rule', 'x', 'y', 'z'))]

    def test_rank_only_offline_control_and_proposal_validation(self):
        reply = dict(ranking=['2', '1', 'unknown', '2', '0'],
                     pairs=[['1', '3'], ['3', '3'], ['2', '3']])
        for mode, expected in (
                ('rules', [('rule',), ('x',), ('y',), ('z',)]),
                ('rank', [('rule',), ('y',), ('x',), ('z',)]),
                ('combine', [('rule',), ('x', 'z'), ('y',), ('x',)])):
            with self.subTest(mode=mode):
                client = self.Client(reply)
                budget = SearchBudget(combined=True, clock=lambda: 100., llm_mode=mode)
                with budget.scoped():
                    result = rank_actions(self.actions, client=client, compatible=lambda a, b: True, limit=4)
                    self.assertEqual(result, expected)
                    rank_actions(self.actions, client=client, lane='model')
                    rank_actions(self.actions, client=client, lane='gpu')
                    rank_actions(self.actions, client=client, lane='gpu')
                self.assertEqual(len(client.calls), 0 if mode == 'rules' else 2)
                for messages, purpose, deadline in client.calls:
                    self.assertNotIn('private-weight', str(messages))
                    self.assertNotIn('"rule"', str(messages))
                    self.assertEqual(deadline, 112.)

    def test_expired_provider_response_falls_back_without_retry(self):
        now = [700.]
        budget = SearchBudget(clock=lambda: now[0], llm_mode='combine')
        class LateClient:
            def chat_once(self, messages, *, purpose, deadline):
                now[0] = deadline
                return {'content': '{"ranking":["3"]}'}
        with budget.scoped():
            order = rank_actions(self.actions, client=LateClient(), limit=4)
            self.assertEqual(order, [('rule',), ('x',), ('y',), ('z',)])
            self.assertEqual(budget.counts['model_llm_calls'], 1)
            self.assertEqual(budget.counts['model_llm_seconds'], 12)

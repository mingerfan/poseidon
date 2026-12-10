"""Exercise opt-in tuning limits, full validation, and verified fallback."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from arranger.dsl.parser import parse
from arranger.experiments import fast_tune_saved
from arranger.planners import fast_tuner, transformer_tuner, tuner
from arranger.search_budget import SearchBudget, SearchTimeout


BERT_POINTS = '''@fhe.program(slots=1024)
def sample(x:Cipher[1,3,7], m:Mask[1,7]):
    p=pack(x,layout="token")
    mask=pack(m,layout="flat")
    y=softmax(p,keep="all",mask=mask,shift=0.7,inv_scale=3.0,exp_method="remez",
              exp_domain=(-2,2),exp_deg=15,inv_method="newton",inv_domain=(0.01,100),
              inv_deg0=7,inv_iters=2)
    return y
'''


def source(n=1, *, planned=False):
    header = '@fhe.program(slots=4096'
    if planned:
        header += ', refresh="agent", placement="program-plan", l_max=5, boot_out_level=5'
    lines = [header + ')', 'def sample(x:Cipher[1,9]):', '    v0=pack(x,layout="flat")']
    lines.extend(f'    v{i}=act(v{i-1},fn="silu",method="cheb",deg=31,domain=(-2.0,2.0))'
                 for i in range(1, n + 1))
    return '\n'.join([*lines, f'    return v{n}', ''])


def observation(feasible=True):
    return dict(feasible=feasible, diverged=False, agree=8, total=8, max_u=.5,
                acc_drop_pp=0., agreement_pct=100.)


def estimate(latency):
    return dict(latency_pred_us=latency, boots_pred=10, const_bytes=0, boot_nodes=[],
                refresh_plan=dict(variant='depth-dp', replay=dict(boots=10)))


class FastTunerTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.budget = SearchBudget(clock=lambda: self.now, combined=True)
        self.ctx = SimpleNamespace(profile='qwen48', weights={}, val_labels=[0], prompt_version='r8-v4')

    def tune(self, program, **kwargs):
        with self.budget.scoped():
            return tuner.tune(program, self.ctx, engine_profile='tensor',
                              baseline_cost=estimate(100), baseline_validation=observation(), **kwargs)

    def test_cnn_caps_proposals_and_only_accepts_verified_finalist(self):
        program = parse(source(15))
        estimator = []

        def cost(p, *args, **kwargs):
            estimator.append((self.budget.full_search, self.budget.deadline, p))
            return estimate(90 - len(estimator))

        with patch.object(fast_tuner, 'cached_estimate', side_effect=cost), \
                patch.object(fast_tuner, 'validate', return_value=observation()) as validate, \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = self.tune(program)
            again = self.tune(program)
        self.assertEqual(self.budget.counts['model_candidates'], 12)
        self.assertEqual(self.budget.counts['model_exact'], 4)
        self.assertEqual(self.budget.counts['model_full'], 1)
        self.assertEqual(self.budget.counts['model_finalist'], 1)
        self.assertEqual([flag for flag, _, _ in estimator], [False] * 4 + [True])
        self.assertEqual(estimator[-1][1], 45.)
        self.assertEqual([call.args[2] for call in validate.call_args_list], [8] * 4 + [None])
        self.assertEqual(result.search, 'fast')
        self.assertEqual(result.changes[0]['new'], 15)
        self.assertEqual(program.ops[-1].attrs['deg'], 31)
        self.assertEqual(again.changes, [])

    def test_failed_full_quality_retains_baseline(self):
        program = parse(source())
        with patch.object(fast_tuner, 'cached_estimate', return_value=estimate(50)), \
                patch.object(fast_tuner, 'validate', side_effect=[observation(), observation(False)]), \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = self.tune(program)
        self.assertIs(result.program, program)
        self.assertTrue(result.feasible)
        self.assertEqual(result.cost_after['latency_pred_us'], 100)
        self.assertEqual(result.accepted_states, [])
        self.assertEqual(result.history[-1]['reason'], 'final_quality')

    def test_actual_symbolic_estimate_includes_final_plan_replay(self):
        program = parse(source(planned=True))
        with self.budget.scoped(), \
                patch.object(fast_tuner, 'validate', return_value=observation()), \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = tuner.tune(program, self.ctx, engine_profile='tensor',
                                baseline_cost=estimate(10**9), baseline_validation=observation())
        self.assertTrue(result.feasible)
        self.assertEqual(result.changes[0]['new'], 15)
        plan = result.cost_after['refresh_plan']
        self.assertEqual(plan['replay']['boots'], result.cost_after['boots_pred'])
        self.assertEqual(plan['replay']['inner_boots'], result.cost_after['boots_pred'])

    def test_program_plan_timeout_depth_fallback_is_explicit_and_replayed(self):
        program = parse(source(planned=True))

        def cost(candidate, *args, **kwargs):
            if self.budget.full_search:
                self.now = self.budget.deadline
                raise SearchTimeout('full plan expired')
            return estimate(70 if candidate.header.placement == 'depth-dp-plan' else 80)

        with patch.object(fast_tuner, 'cached_estimate', side_effect=cost) as measured, \
                patch.object(fast_tuner, 'validate', return_value=observation()), \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = self.tune(program)
        self.assertEqual(measured.call_count, 3)
        self.assertEqual(parse(result.source).header.placement, 'depth-dp-plan')
        self.assertEqual(result.history[-1]['reason'], 'verified_depth_dp')
        self.assertEqual(result.cost_after['refresh_plan']['replay']['boots'], 10)
        self.assertEqual(self.budget.counts['model_full'], 1)
        self.assertEqual(self.budget.counts['model_depth_fallback'], 1)

    def test_approximate_incumbent_cost_does_not_authorize_full_plan_promotion(self):
        program = parse(source())
        baseline = dict(estimate(100), placement_model='program-plan', placement_exact=False)
        with self.budget.scoped(), \
                patch.object(fast_tuner, 'cached_estimate', return_value=estimate(50)), \
                patch.object(fast_tuner, 'validate', return_value=observation()) as validate, \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = tuner.tune(program, self.ctx, engine_profile='tensor',
                                baseline_cost=baseline, baseline_validation=observation())
        self.assertEqual(result.history[-1]['reason'], 'incumbent_needs_comparable_placement')
        self.assertEqual(result.changes, [])
        self.assertEqual([call.args[2] for call in validate.call_args_list], [8])

    def test_expired_validation_does_not_publish_finalist(self):
        def validate(program, ctx, n, **kwargs):
            if n is None:
                self.now = self.budget.deadline
            return observation()

        with patch.object(fast_tuner, 'cached_estimate', return_value=estimate(50)), \
                patch.object(fast_tuner, 'validate', side_effect=validate), \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = self.tune(parse(source()))
        self.assertEqual(result.changes, [])
        self.assertEqual(result.history[-1]['reason'], 'finalist_deadline')

    def test_final_checks_share_the_same_forty_second_allowance(self):
        def exact(*args, **kwargs):
            self.now = 20.
            return {'ok': True}

        def cost(*args, **kwargs):
            result = estimate(50)
            if self.budget.full_search:
                self.now = 50.
                result['refresh_plan']['replay']['apply_s'] = 4.
            return result

        def validate(program, ctx, n, **kwargs):
            if n is None:
                self.assertEqual(self.budget.deadline, 66.)
                self.now = 66.
            return observation()

        with patch.object(fast_tuner, 'cached_estimate', side_effect=cost), \
                patch.object(fast_tuner, 'validate', side_effect=validate), \
                patch.object(fast_tuner, '_exact_check', side_effect=exact):
            result = self.tune(parse(source()))
        self.assertEqual(result.changes, [])
        self.assertEqual(result.history[-1]['reason'], 'finalist_deadline')

    def test_transformer_gate_reuses_tuner_policy_for_finalist(self):
        program = parse(BERT_POINTS)
        self.ctx.model_info = SimpleNamespace(task='classification', threshold={'agreement_pct': 99.})
        with patch.object(fast_tuner, 'cached_estimate', return_value=estimate(50)), \
                patch.object(transformer_tuner, 'measure_tuning', return_value=observation()) as measured, \
                patch.object(transformer_tuner, 'tuning_rejections',
                             side_effect=lambda result, *_: [] if measured.call_args.args[2] else ['accuracy']), \
                patch.object(fast_tuner, '_exact_check', return_value={'ok': True}):
            result = self.tune(program)
        self.assertGreater(measured.call_count, 1)
        self.assertEqual(measured.call_args.args[2], None)
        self.assertEqual(result.changes, [])
        self.assertEqual(result.history[-1]['reason'], 'final_quality')

    def test_prepared_worker_keeps_saved_candidate_during_timeout(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'calibration.json').write_text('{}')
            (root / 'program.ptdsl').write_text(source())
            args = SimpleNamespace(session=None, model_dir=root, program=root / 'program.ptdsl',
                                   engine_profile='tensor', prompt_version='r8-v4', profile='qwen48')
            budget = SearchBudget(clock=lambda: self.now, artifacts=root / 'out')
            feedback = dict(stage='complete', feasible=True, validation=observation(), cost=estimate(100))

            def price_incumbent(*args, **kwargs):
                self.assertTrue(budget.full_search)
                return feedback

            with patch.object(fast_tune_saved.ModelInfo, 'load', return_value=SimpleNamespace(task='classification')), \
                    patch.object(fast_tune_saved, 'build_context', return_value=self.ctx), \
                    patch.object(fast_tune_saved, 'evaluate', side_effect=price_incumbent), \
                    patch.object(fast_tune_saved, 'tune', side_effect=SearchTimeout('tune expired')):
                result = fast_tune_saved.run(args, budget)
            self.assertEqual(result['status'], 'deadline')
            saved = json.loads((budget.artifacts / 'model-candidate.json').read_text())
            self.assertEqual(saved['label'], 'baseline')
            self.assertEqual(saved['validation_scope'], 'internal_heldout')


if __name__ == '__main__':
    unittest.main()

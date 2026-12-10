"""Region cache identity and exact placement, and Qwen component isolation."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from arranger.cost import POSEIDON_GPU_PROFILE, estimate_normalized
from arranger.dsl.parser import parse
from arranger.plan import plan_program
from arranger.regional_lowering import CacheIdentity, ComponentSummary, ComponentSummaryCache, RegionDagCache
from arranger.search_budget import SearchBudget
from arranger.tensor_sim import cached_estimate
from arranger.tests.test_e5a_plan import SOFTMAX
from arranger.tests.test_e5b_placement import PLAN


class CacheEquivalenceTests(unittest.TestCase):
    def test_region_dag_cache_matches_uncached_cost_boots_cuts_and_constants(self):
        source = SOFTMAX.format(header=PLAN).replace(' return p', ' q=scale(a,c=0.5)\n return (p,q)')
        base, edited = (parse(text) for text in (source, source.replace('exp_deg=7', 'exp_deg=3')))

        def evaluate(reuse):
            budget = SearchBudget(schedule='r14m2', reuse=reuse)
            with budget.scoped():
                first = cached_estimate(base, {}, POSEIDON_GPU_PROFILE, estimate_normalized, cache=False)
                second = cached_estimate(edited, {}, POSEIDON_GPU_PROFILE, estimate_normalized, cache=False)
                plan, _, _ = plan_program(edited, {}, profile=POSEIDON_GPU_PROFILE)
            return first, second, plan, budget

        before, after = evaluate(False), evaluate(True)
        for left, right in zip(before[:2], after[:2]):
            for key in ('boots_pred', 'latency_pred_us', 'boot_nodes', 'counts', 'distinct_consts'):
                self.assertEqual(left[key], right[key])
            self.assertEqual(left['refresh_plan']['variant'], right['refresh_plan']['variant'])
        self.assertEqual(before[2]['cuts'], after[2]['cuts'])
        self.assertGreater(after[3].counts['region_hits'], 0)
        self.assertIsNotNone(after[1]['refresh_plan']['timing']['adjacent_candidate_s'])

    def test_cache_identity_invalidation_on_profile_layout_or_writable_weights(self):
        budget = SearchBudget(schedule='r14m2')
        identity = CacheIdentity('transformer', (), 8192, ('token',), (32,), 'profile', (5,), (1,),
                                 ('a',), True, 'v1', ('default',))
        trace = SimpleNamespace(size=1024, events=())
        RegionDagCache(budget, identity).commit({'region': trace})
        self.assertIs(RegionDagCache(budget, identity).get('region'), trace)
        for change in (dict(profile='other'), dict(slots=4096), dict(layout_signature=('score',)),
                       dict(frozen_approx_version=('b',))):
            self.assertIsNone(RegionDagCache(budget, replace(identity, **change)).get('region'))
        program = parse(SOFTMAX.format(header=PLAN))
        with budget.scoped():
            plan_program(program, {'extra': np.ones(1)}, profile=POSEIDON_GPU_PROFILE)
        self.assertEqual(len(budget.region_cache), 1)
        self.assertEqual(budget.region_bytes, trace.size)

    def test_qwen_component_summary_cache_isolates_mutated_layer_and_separates_proxy_from_verified(self):
        budget = SearchBudget(schedule='r14m2')
        baseline = [parse(SOFTMAX.format(header=PLAN).replace('def sm', f'def layer{i}'))
                    for i in range(25)]
        changed = list(baseline)
        changed[5] = parse(SOFTMAX.format(header=PLAN).replace('def sm', 'def layer5')
                           .replace('exp_deg=7', 'exp_deg=3'))
        calls = []

        def split(programs):
            parts = [SimpleNamespace(program=program, index=i) for i, program in enumerate(programs)]
            return SimpleNamespace(layers=parts[:24], head=parts[-1])

        def estimate(part, verify):
            calls.append((part.index, verify))
            level = 4 if part.index == 5 and invalid else 5
            return ComponentSummary(2, 10., 1, (('boot', 2),), 3, 4, (5,), (level,))

        invalid = False
        cache = ComponentSummaryCache(budget, 'qwen', 5, split, estimate)
        full = cache.evaluate(baseline, verify=True)
        self.assertEqual(len(calls), 25)
        self.assertEqual(full['full_program_plan']['boots_pred'], 50)
        calls.clear()
        proxy = cache.evaluate(changed)
        self.assertEqual(calls, [(5, False)])
        self.assertIsNotNone(proxy['proxy_score'])
        self.assertIsNone(proxy['full_program_plan'])
        invalid = True
        with self.assertRaisesRegex(ValueError, 'boot_out_level'):
            cache.evaluate(changed, verify=True)
        invalid = False
        complete = cache.evaluate(changed, verify=True)
        self.assertEqual(calls, [(5, False), (5, True), (5, True)])
        self.assertIsNone(complete['proxy_score'])
        self.assertEqual(len(complete['verified_component_placement']), 1)
        self.assertEqual(complete['full_program_plan']['boots_pred'], 50)

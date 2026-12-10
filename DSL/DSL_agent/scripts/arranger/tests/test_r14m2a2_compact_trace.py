"""Exercise compact statements, placement, and independent replay together."""

from array import array
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from arranger import plan as planning, stage_plan
from arranger.cost import POSEIDON_GPU_PROFILE, estimate_normalized
from arranger.dsl.parser import parse
from arranger.plan import (CallTape, PlanError, call_tape_identity, estimate_depth_dag,
                           immutable_weight_key, levels, plan_program, verify_from_call_tape,
                           verify_program)
from arranger.regional_lowering import CompactStatementTrace, SUB, TaskConstantPool
from arranger.search_budget import CACHE_LIMIT, SearchBudget
from arranger.tests.test_e5a_plan import SOFTMAX
from arranger.tests.test_e5b_placement import PLAN


class CompactTraceTests(unittest.TestCase):
    def test_compact_replay_rebuilds_global_cse_and_placement(self):
        source = SOFTMAX.format(header=PLAN).replace(
            ' return p', ' q=scale(a,c=0.5)\n r=scale(a,c=0.5)\n return (p,q,r)')
        base, edit = (parse(text) for text in (source, source.replace('exp_deg=7', 'exp_deg=3')))
        weight = np.arange(3., dtype=np.float64)
        weight.flags.writeable = False
        weights = {'unused': weight}
        results = []
        for reuse in (False, True):
            budget = SearchBudget(schedule='r14m2', reuse=reuse)
            with budget.scoped():
                plan_program(base, weights)
                plan, dag, placement = plan_program(edit, weights)
                replay = verify_program(edit, weights, plan)
            if reuse:
                entries = [value for _, value in budget.region_cache.values()
                           if isinstance(value, CompactStatementTrace)]
                self.assertTrue(entries)
                self.assertGreater(budget.counts['statement_events_replayed'], 0)
                self.assertEqual(entries[0].constant_ids.itemsize, 8)
            plan.pop('timing')
            plan.pop('candidates')
            replay.pop('apply_s')
            results.append((plan, dag.kind, dag.args, dag.operands, dag.remap, dag.stats(),
                            placement.boot_nodes, placement.refreshed_uses, replay))
        self.assertEqual(*results)

    def test_flat_tape_and_negative_plain_match_uncached_plan(self):
        source = SOFTMAX.format(header=PLAN).replace(
            ' return p', ' q=scale(a,c=0.5)\n r=scale(a,c=0.5)\n return (p,q,r)')
        base = parse(source)
        edit = parse(source.replace('c=0.5)\n return', 'c=0.25)\n return'))
        outputs = []
        for reuse in (False, True):
            budget = SearchBudget(schedule='r14m2', reuse=reuse)
            with budget.scoped():
                plan_program(base, {}, profile=POSEIDON_GPU_PROFILE)
                plan, dag, placement = plan_program(edit, {}, profile=POSEIDON_GPU_PROFILE)
                replay = verify_program(edit, {}, plan, profile=POSEIDON_GPU_PROFILE)
            outputs.append((plan['cuts'], plan['substitutions'], plan['dead'], placement.boot_nodes,
                            dag.args, dag.operands, dag.stats(),
                            {k: v for k, v in replay.items() if k != 'apply_s'}))
            if reuse:
                traces = [value for _, value in budget.region_cache.values()
                          if isinstance(value, CompactStatementTrace)]
                self.assertTrue(any(SUB in trace.op_codes for trace in traces))
                self.assertGreater(budget.counts['statement_events_replayed'], 0)
                for trace in traces:
                    buffers = (trace.op_codes, trace.left_kind, trace.left_val,
                               trace.right_kind, trace.right_val, trace.constant_ids)
                    self.assertTrue(all(isinstance(data, array) for data in buffers))
                    self.assertEqual(tuple(data.typecode for data in buffers), ('B', 'B', 'I', 'B', 'i', 'Q'))
                    self.assertGreaterEqual(trace.size, sum(len(data)*data.itemsize for data in buffers))
                pool = budget.task_constant_pool
                zero = pool.intern([0.0])
                negative = pool.negated(zero)
                self.assertIs(pool.negated(zero), negative)
                self.assertIs(pool.negated(negative), zero)
                np.testing.assert_array_equal(negative.vector.view(np.uint64),
                                              (-zero.vector).view(np.uint64))
        self.assertEqual(*outputs)

    def test_program_plan_screen_routes_to_depth_only_and_final_replays(self):
        program = parse(SOFTMAX.format(header=PLAN))
        budget = SearchBudget(schedule='r14m2')
        profile = POSEIDON_GPU_PROFILE
        with budget.scoped(full_search=False):
            with (
                patch.object(planning, 'estimate_depth_dag', wraps=estimate_depth_dag) as proxy,
                patch.object(planning, 'express', side_effect=AssertionError('screen call mapping')),
                patch.object(planning, 'verify_program', side_effect=AssertionError('screen replay')),
                patch.object(stage_plan, 'simulate', side_effect=AssertionError('screen simulation')),
            ):
                result = estimate_normalized(program, {}, profile=profile, verify_plan=False)
            proxy.assert_called_once()
            self.assertFalse(result['placement_exact'])
            self.assertEqual(result['refresh_plan']['search_mode'], 'depth-dp-only')
            self.assertEqual(result['refresh_plan']['variant'], 'depth-dp')
        with (
            budget.scoped(full_search=True),
            patch.object(planning, 'express', wraps=planning.express) as express,
            patch.object(planning, 'verify_program', wraps=verify_program) as verify,
        ):
            result = estimate_normalized(program, {}, profile=profile)
        express.assert_called_once()
        verify.assert_called_once()
        self.assertIn('stage-cut+prune', result['refresh_plan']['candidates'])
        self.assertEqual(result['refresh_plan']['replay']['boots'], result['boots_pred'])

    def test_pool_identity_and_memory_fallback(self):
        budget = SearchBudget(schedule='r14m2')
        weight = np.ones(8)
        self.assertIsNone(TaskConstantPool.for_task(budget, 64, immutable_weight_key({'w': weight})))
        weight.flags.writeable = False
        identity = immutable_weight_key({'w': weight})
        pool = TaskConstantPool.for_task(budget, 64, identity)
        one = pool.intern([0.5])
        self.assertIs(pool.intern((0.5,)), one)
        self.assertNotEqual(one.plain_key, pool.intern([0.25]).plain_key)
        self.assertNotEqual(pool.intern([0.0]).plain_key, pool.intern([-0.0]).plain_key)
        self.assertIsNot(TaskConstantPool.for_task(budget, 128, identity), pool)
        full = SearchBudget(schedule='r14m2')
        full.mock_bytes = CACHE_LIMIT
        self.assertIsNone(TaskConstantPool.for_task(full, 64, identity).intern([0.5]))
        self.assertEqual(full.region_bytes, 0)

    def test_diagnostic_tape_detects_numbering_source_edge_and_level_errors(self):
        program = parse('''@fhe.program(slots=1024)
def example(x: Cipher[1,8]):
 a = pack(x, layout="flat")
 b = scale(a,c=0.5)
 c = add(b,a)
 return c
''')
        identity = call_tape_identity(program, {}, 'qwen48')
        plan = dict(calls=3, boots=1, substitutions=[[2, 0, 1]], outputs=[], dead=[], levels=levels())
        calls = ((0, 'input', (), 0, 0),
                 (1, 'mul', (('cipher', 0), ('plain', 0.5)), None, 1),
                 (2, 'add', (('cipher', 1), ('cipher', 0)), None, 2))
        tape = CallTape(identity, calls, (2,), (1, 1, 3, (), 1))
        self.assertEqual(verify_from_call_tape(program, {}, plan, tape)['boots'], 1)
        with self.assertRaisesRegex(PlanError, 'contiguous'):
            verify_from_call_tape(program, {}, plan, replace(tape, calls=(*calls[:-1], (4, *calls[-1][1:]))))
        for position, node, error in ((0, 0, 'source'), (2, 1, 'consumption')):
            with self.assertRaisesRegex(PlanError, error):
                verify_from_call_tape(program, {}, dict(plan, substitutions=[[2, position, node]]), tape)
        many = levels()['input_level']-levels()['boot_in_level']+1
        long = calls[:1] + tuple((i, 'mul', (('cipher', i-1), ('plain', .5)), None, i)
                                 for i in range(1, many+1))
        with self.assertRaisesRegex(PlanError, 'level'):
            verify_from_call_tape(program, {}, dict(plan, calls=len(long), boots=0, substitutions=[]),
                                  replace(tape, calls=long, outputs=(many,)))
        # Explicit diagnostic failures never replace the authoritative lowering.
        with patch('arranger.plan.verify_from_call_tape', side_effect=AssertionError('diagnostic only')):
            self.assertEqual(verify_program(program, {}, plan)['boots'], 1)

    def test_fast_screen_has_no_full_replay_and_shares_its_statements(self):
        source = SOFTMAX.format(header=PLAN).replace(' return p', ' q=scale(a,c=0.5)\n return (p,q)')
        base, edit = (parse(text) for text in (source, source.replace('exp_deg=7', 'exp_deg=3')))
        budget = SearchBudget(schedule='r14m2')
        with budget.scoped():
            plan_program(base, {})
            with patch('arranger.plan.express', side_effect=AssertionError('screen has no call plan')):
                dag, placement, timing = estimate_depth_dag(edit, {}, 'qwen48', True, budget)
            self.assertTrue(dag.finalized)
            self.assertGreater(timing['region_hits'], 0)
            self.assertNotIn('independent_replay_s', timing)
            final = estimate_normalized(edit, {})
        self.assertEqual(final['refresh_plan']['replay']['boots'], final['boots_pred'])
        self.assertIn('independent_replay_s', final['refresh_plan']['timing'])
        self.assertGreaterEqual(placement.boots, 0)


if __name__ == '__main__':
    unittest.main()

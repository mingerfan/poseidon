"""P1 exact windows, original validation semantics, and offline dispatch."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger import transformer_validation as validation
from arranger.backends.base import BackendError
from arranger.backends.mock import MockBackend
from arranger.backends.packed_mock import (MockSharedState, RepeatedSlotArray,
                                           WindowedPackedMockBackend, WindowedSlotArray)
from arranger.dsl.parser import parse
from arranger.kernels import transformer
from arranger.kernels.layout import FlatLayout
from arranger.planners import fast_tuner
from arranger.search_budget import SearchBudget, SearchTimeout
from arranger.tests.test_fast_tuner import estimate, observation, source
from arranger.tests.test_packed_mock import SOURCE


class WindowMockTests(unittest.TestCase):
    def test_window_operators_and_dense_rotation_fallback_are_bit_exact(self):
        slots = 32
        left = np.zeros((2, slots))
        right = np.full((2, slots), -0.)
        left[:, :3] = [[1., 3., -4.], [-2., 3., 1.]]
        right[:, -2:] = [[-1., 2.], [1., 7.]]
        budget = SearchBudget(schedule='r14m2')
        state = MockSharedState(budget, (), (slots,))
        new = WindowedPackedMockBackend(slots, 2, shared_state=state)
        old = MockBackend(slots, 2)
        results = []
        for backend in (old, new):
            backend.bind([left, right])
            x, y = backend.input(0), backend.input(1)
            results.append([x+y, x-y, x*y, x*2., -x, x.rotate(2), x.rotate(16),
                            backend.apply_exact(x, 'exp'), x.bootstrap()])
        self.assertIsInstance(results[1][0].value, WindowedSlotArray)
        self.assertIsInstance(results[1][6].value, np.ndarray)
        for a, b in zip(*results, strict=True):
            np.testing.assert_array_equal(a.value.view(np.uint64), np.asarray(b.value).view(np.uint64))

    def test_transformer_exact_and_approximate_match_observations_and_error_type(self):
        program = parse(SOURCE)
        samples = dict(x=np.array([[[.1, .2]], [[-.2, .3]]]), m=np.array([[1., 0.], [1., 1.]]))
        budget = SearchBudget(schedule='r14m2', packed_validation=True, windowed_mock=True)

        def run(exact):
            seen = []
            output = validation.execute(program, {}, samples, engine='mock', exact=exact,
                                        observer=lambda name, value, cfg: seen.append((name, value.copy(), cfg)))
            return output, seen

        for exact in (True, False):
            original, seen = run(exact)
            with budget.scoped():
                result, observed = run(exact)
            np.testing.assert_array_equal(result, original)
            self.assertEqual([(x[0], x[2]) for x in observed], [(x[0], x[2]) for x in seen])
            for a, b in zip(seen, observed, strict=True):
                np.testing.assert_array_equal(a[1], b[1])

        samples['x'][-1, -1, -1] = np.nan
        with self.assertRaises(BackendError) as original:
            run(False)
        with budget.scoped(), self.assertRaises(BackendError) as current:
            run(False)
        self.assertIs(type(current.exception), type(original.exception))

    def test_exact_and_approximate_share_only_stable_sample_and_geometry_entries(self):
        program = parse(SOURCE)
        values = dict(x=np.array([[[.1, .2]], [[-.2, .3]]]), m=np.ones((2, 2)))
        for value in values.values():
            value.flags.writeable = False
        budget = SearchBudget(schedule='r14m2', packed_validation=True, windowed_mock=True)
        with budget.scoped():
            validation.execute(program, {}, {key: val[:1] for key, val in values.items()},
                               engine='mock', exact=True)
            validation.execute(program, {}, values, engine='mock')
            self.assertEqual(budget.counts['mock_samples_hits'], 1)
            self.assertEqual(budget.counts['mock_samples_misses'], 2)
            shifted = {key: value.copy() for key, value in values.items()}
            for value in shifted.values():
                value.flags.writeable = False
            validation.execute(program, {}, shifted, engine='mock')
            self.assertEqual(budget.counts['mock_samples_misses'], 4)
        for geometry in ((1024,), (2048,)):
            left = MockSharedState(budget, ('fixed',), geometry)
            transient = lambda: np.array([1.])
            a = left.kernel(('approx.coefficient', 0), transient, ())
            b = left.kernel(('approx.coefficient', 0), transient, ())
            self.assertIsNot(a, b)
        self.assertLessEqual(budget.mock_bytes+budget.region_bytes+budget.component_bytes, 1536*2**20)

    def test_rules_deduplicates_ast_dispatches_and_keeps_baseline_on_timeout(self):
        program = parse(source())
        move = list(fast_tuner._menu(program, {}, {}, None, False))[0]
        ctx = SimpleNamespace(profile='qwen48', weights={}, val_labels=[0], prompt_version='r8-v4')
        before = estimate(100)
        validation = observation()
        for fail in (False, True):
            with self.subTest(fail=fail):
                budget = SearchBudget(schedule='r14m2', clock=lambda: 3.)
                with budget.scoped(), patch.object(fast_tuner, '_menu', return_value=[
                        replace(move, new=move.old), move, move]), patch.object(
                        fast_tuner, 'cached_estimate', return_value=estimate(80)), patch.object(
                        fast_tuner, 'validate', return_value=validation), patch.object(
                        fast_tuner, '_exact_check', side_effect=SearchTimeout() if fail else None,
                        return_value={'ok': True}):
                    result = fast_tuner.tune_bounded(program, ctx, baseline_cost=before,
                        baseline_validation=validation, engine='tensor', engine_profile='tensor',
                        cache=True, client=None, focus=None, rule=None, transformer=False, budget_s=300)
                self.assertEqual(budget.counts['model_exact'], 1)
                self.assertEqual(budget.counts['model_ast_duplicates'], 2)
                dispatched, = [row for row in result.history if row['phase']=='finalist_dispatched']
                self.assertEqual(dispatched['seconds'], 0.)
                self.assertEqual(result.cost_after['latency_pred_us'], 100 if fail else 80)

    def test_repeated_broadcast_tall_linear_and_dense_zero_mask(self):
        slots = 64
        scalar = np.full((2, slots), -0.)
        scalar[0, 0] = 3.
        # Keep a real one-slot head in both rows, including -0 against +0.
        scalar[1, 1:] = 0.
        tile = np.zeros_like(scalar)
        tile[:, :4] = [[1., 2., -3., 4.], [.25, -1., -2., 2.]]
        dense = np.broadcast_to(np.arange(slots)-32., scalar.shape).copy()
        mask = np.zeros(slots)
        mask[:5], mask[-2:] = 1., -2.
        weights = np.arange(64, dtype=float).reshape(16, 4) / 8
        state = MockSharedState(SearchBudget(), (), (slots,))

        def run(backend):
            backend.bind([scalar, tile, dense])
            s, x, y = [backend.input(i) for i in range(3)]
            repeated = x+x.rotate(-4)
            for width in (8, 16, 32):
                repeated = repeated+repeated.rotate(-width)
            return (transformer.broadcast(backend, s, slots), repeated, repeated.rotate(3),
                    transformer.tall_linear(backend, x, FlatLayout(slots, 4), weights)[0],
                    repeated.rotate(3)*backend.const(mask), y*backend.const(mask))

        old = run(MockBackend(slots, 2))
        new = run(WindowedPackedMockBackend(slots, 2, shared_state=state))
        self.assertIsInstance(new[0].value, WindowedSlotArray)
        self.assertEqual(new[0].value.head.shape[1], 0)
        for i in (1, 2):
            self.assertIsInstance(new[i].value, RepeatedSlotArray)
            np.testing.assert_array_equal(old[i].value.view(np.uint64),
                                          np.asarray(new[i].value).view(np.uint64))
        self.assertIsInstance(new[-2].value, WindowedSlotArray)
        self.assertIsInstance(new[-1].value, WindowedSlotArray)
        for expected, actual in zip(old, new, strict=True):
            np.testing.assert_array_equal(expected.value, np.asarray(actual.value))
        signed = np.array([[-0., -2., 0., 4.]])
        phase = RepeatedSlotArray(slots, signed, 8, 3, np.array([[-0.]]))
        shifted = phase.rotated(-32)
        full = phase.doubled_with(shifted)
        self.assertEqual(full.offset, 0)
        np.testing.assert_array_equal(
            np.asarray(full).view(np.uint64),
            (np.asarray(phase) + np.asarray(shifted)).view(np.uint64))

    def test_scalar_sum_crops_window_before_full_slot_broadcast(self):
        slots = 64
        values = np.zeros((2, slots))
        values[:, :8] = [[1., 2., -3., 4., 5., -6., 7., 8.],
                         [-1., 2., 3., 4., -5., 6., 7., -8.]]
        values[:, -3:] = [[9., -10., 11.], [-12., 13., -14.]]
        old = MockBackend(slots, 2)
        state = MockSharedState(SearchBudget(), (), (slots,))
        new = WindowedPackedMockBackend(slots, 2, shared_state=state)
        for backend in (old, new):
            backend.bind([values])
        x, y = old.input(0), new.input(0)
        self.assertIsInstance(y.value, WindowedSlotArray)
        self.assertEqual((y.value.head.shape[1], y.value.tail.shape[1]), (8, 3))

        expected = transformer.scalar_sum(old, x, 0, 8)
        actual = transformer.scalar_sum(new, y, 0, 8)
        self.assertIsInstance(actual.value, WindowedSlotArray)
        self.assertEqual(actual.value.head.shape[1], 1)
        self.assertEqual(actual.value.tail.size, 0)
        np.testing.assert_array_equal(expected.value, np.asarray(actual.value))

        expected = transformer.broadcast(old, expected, slots)
        actual = transformer.broadcast(new, actual, slots)
        self.assertIsInstance(actual.value, WindowedSlotArray)
        self.assertEqual(actual.value.head.size, 0)
        self.assertEqual(actual.value.tail.size, 0)
        np.testing.assert_array_equal(expected.value, np.asarray(actual.value))

    def test_exact_transformer_routes_and_prefix_match_dense(self):
        slots = 64
        data = np.full((2, slots), 2.)
        data[:, :4] = [[.25, .5, 1., 1.5], [1.25, .75, 2.5, 3.]]
        old = MockBackend(slots, 2)
        state = MockSharedState(SearchBudget(), (), (slots,))
        new = WindowedPackedMockBackend(slots, 2, shared_state=state)
        for backend in (old, new):
            backend.bind([data])
        x, y = old.input(0), new.input(0)
        for fn in ('inv', 'rsqrt', 'exp', 'gelu', 'tanh'):
            with self.subTest(fn=fn):
                expected = transformer.apply(old, x, {'fn': fn}, exact=True)
                actual = transformer.apply(new, y, {'fn': fn}, exact=True)
                self.assertIsInstance(actual.value, WindowedSlotArray)
                np.testing.assert_array_equal(expected.value, np.asarray(actual.value))
                actual = new.apply_exact(y, fn, prefix=4).value
                self.assertIsInstance(actual, WindowedSlotArray)
                np.testing.assert_array_equal(actual.head, expected.value[:, :4])
                np.testing.assert_array_equal(np.asarray(actual)[:, 4:], 0.)

    def test_nested_kernel_bytes_and_bert_width_grouping_with_failure_replay(self):
        budget = SearchBudget(schedule='r14m2', packed_validation=True)
        self.assertTrue(budget.windowed_mock)
        self.assertFalse(SearchBudget(packed_validation=True).windowed_mock)
        self.assertFalse(SearchBudget(schedule='r14m2', packed_validation=True, windowed_mock=False).windowed_mock)
        with patch.dict('os.environ', {'PT_AGENT_WINDOWED_MOCK': '0'}):
            self.assertFalse(SearchBudget(schedule='r14m2', packed_validation=True).windowed_mock)
        state = MockSharedState(budget, (), (16384,))
        first, second = np.zeros(8), np.zeros(16)
        first.flags.writeable = second.flags.writeable = False
        nested = ((((0, 1), first),), (((1, 2), second),))
        for index, key in enumerate(('transformer.plain', 'multi.diagonal', 'multi.mask',
                                     'multi.bias', 'transformer.gather')):
            value = state.kernel((key,), lambda: nested, ())
            self.assertIs(value, nested)
            self.assertIs(state.stable_vectors[id(first)], first)
            self.assertIs(state.stable_vectors[id(second)], second)
            self.assertEqual(budget.mock_bytes, (index+1)*(first.nbytes+second.nbytes+256))

        program = parse('''@fhe.program(slots=16384)
def sample(x: Cipher[1,40,128], m: Mask[1,40]):
    a = pack(x, layout="token")
    mask = pack(m, layout="flat")
    return a
''')
        x = np.zeros((20, 40, 128))
        x[:, 0, 0] = np.arange(20)
        reference = np.ones((20, 1))
        info = SimpleNamespace(task='regression', threshold={'relative_error': .5}, input_handling={})
        ctx = SimpleNamespace(model_info=info, weights={}, val_images=x, val_exact_logits=reference,
                              val_inputs=dict(x=x, m=np.ones((20, 40))), val_labels=None, act_tensors=[])
        for fail in (False, True):
            sizes = []

            def execute(program, weights, arrays, **kwargs):
                batch = arrays['x']
                sizes.append(len(batch))
                if fail and np.max(batch[:, 0, 0]) >= 10:
                    raise BackendError('injected nonfinite value')
                return np.ones((len(batch), 1))

            with budget.scoped(), patch.object(validation, 'execute', side_effect=execute):
                result = validation.validate(program, ctx, engine='mock')
            self.assertEqual(sizes, [20, 10, 10] if fail else [20])
            self.assertEqual(result['diverged_indices'], list(range(10, 20)) if fail else [])


if __name__ == '__main__':
    unittest.main()

"""Check that the opt-in packed Mock preserves arithmetic and validation."""

from types import SimpleNamespace
import unittest

import numpy as np

from arranger import transformer_validation as validation
from arranger.backends.base import BackendError
from arranger.backends.mock import MockBackend, MockExpr
from arranger.backends.packed_mock import PackedMockBackend
from arranger.dsl.parser import parse
from arranger.search_budget import SearchBudget


SOURCE = '''@fhe.program(slots=1024)
def sample(x: Cipher[1,1,2], m: Mask[1,2]):
    a = pack(x, layout="token")
    mask = pack(m, layout="flat")
    p = softmax(a, mask=mask, exp_method="cheb", exp_domain=(-1.,1.), exp_deg=7,
                inv_method="remez", inv_domain=(.3,6.), inv_deg=7)
    return p
'''


class PackedMockTests(unittest.TestCase):
    def test_arithmetic_and_seeded_observation(self):
        def run(kind):
            backend = kind(4, batch=2, watch=[0, 3, 6], noise=(1e-3, 22))
            external = np.arange(8, dtype=np.int32).reshape(2, 4)
            backend.bind([external, external[:, ::-1]])
            external.fill(99)
            x, y = backend.input(0), backend.input(1)
            self.assertIs(x.rotate(-8), x)
            values = [x, y, x * y, x + y, 2 - x, -x, x.rotate(-3), x.bootstrap(), y * .5]
            backend.output(values[2:])
            for value in values:
                self.assertIs(type(value), MockExpr)
                self.assertEqual(value.value.dtype, np.float64)
                self.assertEqual(value.value.shape, (2, 4))
                self.assertFalse(value.value.flags.writeable)
                self.assertFalse(np.shares_memory(value.value, external))
            self.assertFalse(np.shares_memory(x.value, values[7].value))
            np.testing.assert_array_equal(x.value, values[7].value)
            return [value.value for value in values], backend.watch_max

        before, old_watch = run(MockBackend)
        after, new_watch = run(PackedMockBackend)
        self.assertEqual(old_watch, new_watch)
        self.assertEqual(set(new_watch), {0, 3, 6})
        for expected, actual in zip(before, after):
            np.testing.assert_array_equal(expected, actual)

    def test_input_and_arithmetic_errors_still_apply(self):
        for kind in (MockBackend, PackedMockBackend):
            with self.subTest(backend=kind.__name__):
                backend = kind(4, batch=2)
                with self.assertRaisesRegex(BackendError, 'Bind an input vector'):
                    backend.input(0)
                for bad in (np.zeros((1, 4)), np.full((2, 4), np.nan)):
                    with self.assertRaisesRegex(BackendError, 'finite array of shape'):
                        backend.bind([bad])
                with self.assertRaisesRegex(BackendError, 'finite batch array'):
                    MockExpr(backend, 'not numeric')
                data = np.full((2, 4), 1e300)
                backend.bind([data])
                x = backend.input(0)
                with self.assertRaisesRegex(BackendError, 'consecutive integers'):
                    backend.input(0)
                with self.assertRaisesRegex(BackendError, 'nonfinite value'):
                    x * x
                with self.assertRaisesRegex(BackendError, 'different backend'):
                    x + MockExpr(kind(4, batch=2), data)
                x.value = np.full((2, 4), np.inf)
                with self.assertRaisesRegex(BackendError, 'finite array of shape'):
                    x.bootstrap()

    def test_input_can_be_retried_after_observer_error(self):
        backend = PackedMockBackend(4, batch=2, watch=[0], noise=(1., -1))
        sample = np.arange(8, dtype=float).reshape(2, 4)
        backend.bind([sample])
        with self.assertRaises(ValueError):
            backend.input(0)
        np.testing.assert_array_equal(backend.input(0).value, sample)

    def test_transformer_outputs_and_observer_order(self):
        program = parse(SOURCE)
        arrays = dict(x=np.array([[[.1, .2]], [[-.2, .3]]]), m=np.array([[1., 0.], [1., 1.]]))

        def run(executor, exact):
            events = []

            def observe(name, values, cfg):
                events.append((('point', name, cfg), (values.copy(),)))

            def samples(op, role, values, mask):
                arrays = (values.copy(),) if mask is None else (values.copy(), mask.copy())
                events.append((('sample', op, role), arrays))

            def inverse(op, role, values, result):
                events.append((('inverse', op, role), (values.copy(), result.copy())))

            observe.sample_event = samples
            observe.inverse_event = inverse
            return executor(program, {}, arrays, exact=exact, observer=observe), events

        def original(*args, **kwargs):
            return validation.execute(*args, engine='mock', **kwargs)

        for exact in (False, True):
            with self.subTest(exact=exact):
                expected, old_events = run(original, exact)
                with SearchBudget(packed_validation=True).scoped():
                    actual, new_events = run(original, exact)
                np.testing.assert_array_equal(expected, actual)
                self.assertEqual({'point', 'sample', 'inverse'}, {key[0] for key, _ in old_events})
                self.assertEqual([key for key, _ in old_events], [key for key, _ in new_events])
                for (_, old), (_, new) in zip(old_events, new_events):
                    self.assertEqual(len(old), len(new))
                    for expected_values, actual_values in zip(old, new):
                        np.testing.assert_array_equal(expected_values, actual_values)

    def test_full_validator_retains_batches_and_divergence(self):
        program = parse(SOURCE)
        logits = np.linspace(-.2, .3, 22).reshape(11, 1, 2)
        values = np.exp(logits)
        reference = values / values.sum(axis=-1, keepdims=True)
        info = SimpleNamespace(task='regression', threshold={'relative_error': .5}, input_handling={},
                               inputs=[dict(name='x', shape=[1, 1, 2], kind='tokens'),
                                       dict(name='m', shape=[1, 2], kind='mask')])

        def run(arrays):
            outputs, diagnostics, batches = [], [], []
            context = SimpleNamespace(prompt_version='r8-v8', model_info=info, weights={}, weight_shapes={},
                                      val_images=arrays['x'], val_inputs=arrays, val_exact_logits=reference,
                                      val_labels=None, val_split='heldout', act_tensors=['p::exp', 'p::inv'])
            result = validation.validate(program, context, engine='mock', output_callback=outputs.append,
                                         diagnostic_callback=diagnostics.append, batch_callback=batches.append)
            return result, outputs[0], diagnostics, len(batches)

        for divergent in (False, True):
            with self.subTest(divergent=divergent):
                arrays = dict(x=logits.copy(), m=np.ones((11, 2)))
                if divergent:
                    arrays['x'][-1, 0, 0] = np.nan
                old, old_values, old_diagnostics, old_batches = run(arrays)
                with SearchBudget(packed_validation=True).scoped():
                    new, new_values, new_diagnostics, new_batches = run(arrays)
                self.assertEqual(old, new)
                self.assertEqual(old_diagnostics, new_diagnostics)
                self.assertEqual(old_batches, new_batches)
                self.assertEqual(new['images_done'], 10 if divergent else 11)
                self.assertEqual(new['diverged_indices'], [10] if divergent else [])
                np.testing.assert_array_equal(old_values, new_values)

"""R22d tests for the sparse CKKS guard, fallback arithmetic and A800 verdicts."""

import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import MockBackend
from arranger.backends.dag import DagBackend
from arranger.dsl.parser import parse
from arranger.experiments import r22d_qwen2_sparse_guard_closeout_eval as ev
from arranger.kernels import transformer as tr
from arranger.kernels.layout import FlatLayout, MultiScoreLayout, MultiTokenLayout, pack_flat, pack_sequence
from arranger.transformer_tensor import run as tensor_run
from test_r22b_qwen2_full_e2e import _arrays, _weights
from test_r22c_softmax_head_fusion import _bind, _source


class _CaptureConstants(MockBackend):
    def __init__(self, slots):
        super().__init__(slots, stream_constants=False)
        self.current_stage = None
        self.sum_masks = []

    def stage(self, name):
        self.current_stage = name

    def const(self, vec):
        value = super().const(vec)
        if self.current_stage == 'inv.sum' and isinstance(vec, np.ndarray):
            self.sum_masks.append(np.array(vec, copy=True))
        return value


class R22dTests(unittest.TestCase):
    def test_t1_sparse_guard_wide_rmsnorm_and_encoding(self):
        layout = MultiTokenLayout(32768, 32, 32, 128)
        wide = dict(method='remez', fn='rsqrt', domain=(200., 5000.), deg=15)
        small = dict(method='remez', fn='rsqrt', domain=(.25, .35), deg=15)

        def normalize(backend, layout, source, attrs, eps, *, exact=False, observe=None):
            inputs = _bind(backend, pack_sequence(source, layout))
            result, _ = tr.normalize(backend, inputs, layout, None, None, eps, attrs, rms=True,
                                     exact=exact, observe=observe)
            return result[0].value

        # Known interior intersections of the wide Remez fit with exact rsqrt.
        # A separate off-intersection input checks equality with unfused Remez.
        eps = 1e-5
        variance = np.resize([624.0810375121405, 2665.6577518647327, 4400.717783462223], layout.L)
        signs = np.tile([1., -1.], layout.D//2)
        source = np.sqrt(variance[:, None]-eps)*signs
        backend = MockBackend(layout.n, stream_constants=False)
        with patch.object(tr, '_eval_unit_poly', wraps=tr._eval_unit_poly) as unit:
            unfused = normalize(backend, layout, source, wide, eps)
        unit.assert_not_called()
        exact = normalize(MockBackend(layout.n), layout, source, wide, eps, exact=True)
        np.testing.assert_allclose(unfused, exact, atol=1e-12, rtol=0)

        shifted = source+0.15
        expected = normalize(MockBackend(layout.n), layout, shifted, wide, eps, observe=lambda *_: None)
        actual = normalize(MockBackend(layout.n), layout, shifted, wide, eps)
        np.testing.assert_array_equal(actual, expected)

        sparse = [plain.data for plain in backend._constants.values()
                  if 0 < np.count_nonzero(plain.data) < layout.n]
        self.assertTrue(any(np.count_nonzero(v) == layout.L and max(v) == 1/layout.D for v in sparse))
        self.assertLessEqual(max(ev.sparse_encode_error(v) for v in sparse), 1e-3)
        original = np.zeros(layout.n)
        original[np.arange(layout.L)*layout.stride] = 2/((5000.-200.)*layout.D)
        self.assertGreater(ev.sparse_encode_error(original), 1e-3)
        self.assertFalse(tr._sparse_encode_safe(original[0], layout.L, layout.n))

        compact = MultiTokenLayout(128, 2, 16, 32)
        source = np.tile([.5, -.5], (compact.L, compact.D//2))
        with patch.object(tr, '_eval_unit_poly', wraps=tr._eval_unit_poly) as unit:
            fused = normalize(MockBackend(compact.n), compact, source, small, .03125)
        unit.assert_called_once()
        exact = normalize(MockBackend(compact.n), compact, source, small, .03125, exact=True)
        np.testing.assert_allclose(fused, exact, atol=1e-12, rtol=0)

    def test_t2_softmax_guards_affine_and_divisor(self):
        data, weights = _arrays(7), _weights()
        scores = tensor_run(parse(_source(3, 'v10')), weights, data)
        layout = MultiScoreLayout(1024, 8, 4, 8, 64, 8)
        mask_layout = FlatLayout(layout.n, layout.L)
        score_values = pack_sequence(scores[0], layout)
        arrays = [*score_values, pack_flat(data['mask'][0], mask_layout)]
        source = _source(3, 'v11').splitlines()
        chosen = '    v11 = softmax(v10, keep="causal", mask=v1, exp_method="cheb", exp_domain=(-2.,1.), exp_deg=11, '
        for divisor in (3.5, 1000.):
            with self.subTest(divisor=divisor):
                lines = [chosen + f'inv_scale={divisor}, inv_method="remez", inv_domain=(0.0001,10.), '
                         'inv_deg=31, inv_fit="relative")' if line.startswith('    v11 =') else line
                         for line in source]
                program = parse('\n'.join(lines)+'\n')
                attrs = program.ops[-1].attrs
                exp = tr.approximation(attrs, 'exp', 'exp')
                inv = tr.approximation(attrs, 'inv', 'inv')

                def lower(backend, observe=None):
                    *inputs, mask = _bind(backend, arrays)
                    return tr.softmax(backend, inputs, layout, exp, inv, keep='causal',
                                      mask=[mask], mask_layout=mask_layout, inv_scale=divisor, observe=observe)[0][0]

                backend = _CaptureConstants(layout.n)
                with patch.object(tr, '_eval_unit_poly', wraps=tr._eval_unit_poly) as unit:
                    result = lower(backend).value
                expected, = pack_sequence(tensor_run(program, weights, data)[0], layout)
                np.testing.assert_allclose(result, expected, atol=1e-12, rtol=0)
                inverse_calls = [call for call in unit.call_args_list if call.args[2]['fn'] == 'inv']
                self.assertEqual(len(inverse_calls), int(divisor == 3.5))
                expected_mask = np.zeros(layout.n)
                heads = np.arange(layout.L)[:, None]*layout.stride + np.arange(layout.H)*layout.head_stride
                expected_mask[heads] = 2/((10.-.0001)*divisor) if divisor == 3.5 else 1.
                reducer, = [v for v in backend.sum_masks
                            if np.array_equal(np.flatnonzero(v), heads.ravel())]
                np.testing.assert_array_equal(reducer, expected_mask)

                new, old = DagBackend(layout.n), DagBackend(layout.n)
                lower(new)
                lower(old, lambda *_: None)
                if divisor == 3.5:
                    self.assertLess(new.stats()['counts']['mul_cp'], old.stats()['counts']['mul_cp'])
                else:
                    self.assertEqual(new.stats()['counts']['mul_cp'], old.stats()['counts']['mul_cp'])

    def test_t3_three_round_comparison_and_gate(self):
        arms, b, c = {}, {}, {}
        for arm in ev.ARMS:
            wide = arm == ev.ARM_HYBRID8
            sample = dict(pred_cipher=7, pred_exact=7, pred_approx=7, top5_overlap_vs_exact=5,
                          top5_overlap_vs_approx=5, logit_rel_l2_vs_approx=1e-3, logit_rel_l2_vs_exact=1e-3,
                          full_slot_rel_l2_vs_approx=1e-3, padding_max_real=0., padding_max_imag=0.,
                          max_abs_real=1e-4, max_abs_imag=1e-4, rel_max_imag=1e-5,
                          shared_init_ms=1000., shared_setup_ms=900., key_generation_ms=100. if wide else 200.,
                          online_execution_ms=6800. if wide else 6400., allocated_peak_bytes=(30 if wide else 34)*2**30,
                          native_boot_instructions=37, host_boot_instructions=0, secret_key_assisted_refresh=False,
                          boot_trace_passed=True, rotation_keys=ev.GRAPH[arm][4], original_tolerance_passed=False)
            arms[arm] = dict(compiled_boots=37, runs={tag: dict(sample) for tag in ev.TAGS[arm]})
            b[arm] = dict(online_execution_ms=dict(median=7060. if wide else 6579.))
            c[arm] = dict(online_execution_ms=dict(median=6631. if wide else 6104.))
        run = arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[0]]
        run['original_tolerance_passed'] = True
        accepted = ev.stage_verdict(arms, b, c)
        self.assertEqual((accepted['status'], accepted['original_tolerance_passed_count'],
                          accepted['formal_security']), ('R22D_A800_COMPLETE', 1, 'NOT_MET'))
        comparison = accepted['comparison'][ev.ARM_HYBRID8]
        self.assertEqual({name: summary['boots'] for name, summary in comparison.items()},
                         dict(r22b=45, r22c=37, r22d=37))
        self.assertEqual(comparison['r22c']['online_execution_ms']['median'], 6631.)
        run['pred_cipher'] = 9
        self.assertEqual(ev.stage_verdict(arms, b, c)['status'], 'R22D_A800_COMPLETE_PARTIAL')
        run['native_boot_instructions'] = 36
        with self.assertRaisesRegex(ValueError, 'native Boot'):
            ev.stage_verdict(arms, b, c)


if __name__ == '__main__':
    unittest.main()

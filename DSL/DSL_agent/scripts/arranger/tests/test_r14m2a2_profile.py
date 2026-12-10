"""Lightweight P0 gate checks and same-program short-probe equivalence."""

from collections import Counter
import unittest

import numpy as np

from arranger.backends.base import BackendError
from arranger.backends.packed_mock import PackedMockBackend
from arranger.dsl.parser import parse
from arranger.experiments import r14m2a2_profile as profile


SOURCE = '''@fhe.program(slots=1024)
def prefix(x: Cipher[1,1,2], m: Mask[1,2]):
    a = pack(x, layout="token")
    mask = pack(m, layout="flat")
    p0 = softmax(a, mask=mask, exp_method="cheb", exp_domain=(-1.,1.), exp_deg=7,
                 inv_method="remez", inv_domain=(.3,6.), inv_deg=7)
    return p0
'''


class ProfileTests(unittest.TestCase):
    def test_gate_table_distinguishes_numerics_drift_and_overhead(self):
        report = profile.initial_report()
        self.assertEqual(set(report['gates']), {
            'G1_cache_numeric', 'G2_mock_numeric', 'G3a_cache_drift',
            'G3b_mock_B_drift', 'G4_probe_overhead', 'G5_completeness_rss'})
        self.assertFalse(report['admit_p1'])
        self.assertTrue(report['diagnostic_only'])
        pair = dict(equivalence_passed=False, equivalence_summary={},
                    off={'timing': {}}, on={'timing': {}})
        report['cache_pairs']['pairs'].append(pair)
        with self.assertRaises(profile.Stop) as raised:
            profile.gate_cache(report)
        self.assertEqual(raised.exception.code, profile.NUMERIC)
        self.assertFalse(report['gates']['G1_cache_numeric']['passed'])
        report['short_mock_probes']['pairs'] = [
            {'overhead_ratio': dict(exact=.36, approx=.01)},
            {'overhead_ratio': dict(exact=.37, approx=.02)}]
        with self.assertRaises(profile.Stop) as raised:
            profile.gate_probes(report)
        self.assertEqual(raised.exception.code, profile.OVERHEAD)
        self.assertFalse(report['gates']['G4_probe_overhead']['passed'])

    def test_cache_early_stop_requires_same_metric_and_same_side(self):
        ref = {'first': 10., 'second': 20.}
        high = {'first': 12.1, 'second': 20.}
        low = {'first': 7.9, 'second': 20.}
        self.assertFalse(profile.should_stop_on_same_side([high], ref))
        self.assertFalse(profile.should_stop_on_same_side([high, low], ref))
        self.assertFalse(profile.should_stop_on_same_side([high, {'first': 10., 'second': 25.}], ref))
        self.assertFalse(profile.should_stop_on_same_side([high, {'first': 12., 'second': 20.}], ref))
        self.assertTrue(profile.should_stop_on_same_side([high, high], ref))
        self.assertTrue(profile.should_stop_on_same_side([low, low], ref))

    def test_probe_light_and_instrumented_outputs_and_domains_match(self):
        probe = parse(SOURCE)
        samples = dict(x=np.array([[[.1, .2]]]), m=np.array([[1., 1.]]))
        light = profile.probe_worker(probe, {}, samples, 'light')
        inst = profile.probe_worker(probe, {}, samples, 'inst')
        for phase, result in profile.probe_equivalence(light, inst).items():
            self.assertTrue(result['passed'], phase)
            self.assertEqual(result['domain_max_diff'], 0.)
            self.assertEqual(result['output_max_diff'], 0.)
            self.assertGreater(inst[phase]['timing']['slot_mul_s'], 0.)
            self.assertGreater(inst[phase]['timing']['errstate_and_finite_s'], 0.)
            self.assertEqual(light[phase]['timing']['slot_mul_s'], 0.)
        inst['approx']['domain'][0]['obs_min'] += .01
        self.assertFalse(profile.probe_equivalence(light, inst)['approx']['passed'])

    def test_probe_backend_preserves_overflow_and_nan(self):
        for backend in (PackedMockBackend(4, 1),
                        profile.InstrumentedPackedMockBackend(4, 1, times=Counter())):
            with self.assertRaisesRegex(BackendError, 'finite array of shape'):
                backend.bind([np.full((1, 4), np.nan)])
            backend.bind([np.full((1, 4), 1e300)])
            value = backend.input(0)
            with self.assertRaisesRegex(BackendError, 'nonfinite value'):
                value * value


if __name__ == '__main__':
    unittest.main()

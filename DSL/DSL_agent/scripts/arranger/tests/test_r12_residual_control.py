"""Directional checks for R12 residual attribution and release criteria."""

import unittest

import numpy as np

from arranger.export.poseidon_gpu_fixture import (
    attribute_c1_residuals,
    r12_phase0_decision,
    r12_real_residual_components,
)
from arranger.export.poseidon_gpu_search import (
    _r12_stress_gate,
    build_jacobian_orthogonal_mask,
    real_residual_dc_v2,
)


class R12ResidualTests(unittest.TestCase):
    def test_real_residual_dc_v2_flags_high_mean_low_peak_site(self):
        high, low = real_residual_dc_v2([1.,1.],[.5,.01])
        self.assertAlmostEqual(high,2e-5 + 1.5e-3*.35**2)
        self.assertEqual(low,2e-5)

    def test_shared_orth_v2_reduces_activation_dc_and_slot6_abs(self):
        checker = np.tile((1.,-1.),4096)
        activation = .5 + .25*checker
        gradients = np.zeros((10,8192))
        gradients[2] = .1 * checker
        gradients[6] = .8 * checker
        tolerance = np.full(10,.001)
        tolerance[2] = 1.2e-5
        mask = build_jacobian_orthogonal_mask(
            {22616: gradients},{22616},1/tolerance,
            site_dc_scales={22616:2.04e-4}, imag_dc_weight=2.0,
            abs_weight=1.0, abs_tol_ref=.001,
            activation_vectors={22616:activation}, activation_weight=.35,
        )
        self.assertEqual(mask.sum(),0.)
        self.assertLess(abs(np.mean(activation*mask)),.01*abs(np.mean(activation*checker)))
        score = np.abs(gradients @ mask)
        old = np.abs(gradients @ checker)
        self.assertLess((score/tolerance).max(),.01*(old/tolerance).max())
        self.assertLess(float(score[6]),.01*float(old[6]))
        self.assertTrue(np.all(score<=old))

    def test_cpu2_v2_rejects_worst_slot_migration_and_imag_regression(self):
        def mode(slot2,slot4,imag,max_real):
            scores = np.zeros(10)
            scores[[2,4]] = (slot2,slot4)
            real = scores.max()
            return dict(p95_real_by_slot=scores,p95_J_real=real,median_J_real=real,
                        J_real=np.full(64,real),max_real=np.full(64,max_real),p95_max_real=max_real,
                        J=np.full(64,max(real,imag)),p95_J_imag=imag,median_J_imag=imag,
                        padding_within_tol=True,kappa_re_worst_median=1.)

        def result(stats, bound):
            return dict(modes={'P-Indep':stats},U_re=bound,U_abs=bound)

        base = result(mode(3000,800,100,.4),10.)
        c1 = result(mode(300,40,10,.1),1.)
        good = result(mode(100,60,10,.03),.2)
        self.assertTrue(_r12_stress_gate(base,c1,good)['passed'])
        moved = result(mode(100,110,10,.03),.2)
        migration = _r12_stress_gate(base,c1,moved)
        self.assertFalse(migration['passed'])
        self.assertEqual(migration['modes']['P-Indep']['regressed_slots'],[4])
        imag = result(mode(100,60,10.6,.03),.2)
        self.assertIn('imaginary',_r12_stress_gate(base,c1,imag)['modes']['P-Indep']['failures'])

    def test_phase0_counterfactual_separates_odd_order_and_imag_coupling(self):
        slots = 8192
        real_site, imag_site = 22616, 2352
        sites = {real_site, imag_site, *range(60)}
        x = np.linspace(-1.0, 1.0, slots)
        mask = np.tile((1., -1.), slots // 2)
        odd = .01 * x ** 3
        shaped_real = .002 + odd + .003 * mask
        residuals = dict.fromkeys(sites, np.zeros(slots, dtype=np.complex128))
        residuals[real_site] = shaped_real.astype(complex)
        residuals[imag_site] = np.full(slots, .1j)

        def replay(deltas, *, cut=None):
            a = deltas.get(real_site, 0)
            b = deltas.get(imag_site, 0)
            return np.broadcast_to(a+b*b, (slots,))

        actual = replay(residuals)
        result = attribute_c1_residuals(
            np.zeros(slots), actual, residuals, dict.fromkeys(sites,x), {real_site:mask}, replay,
            wrapper_parts={}, quantized_output=np.zeros(slots), v52={'main_id':'a','skip_id':'b'},
            tail_output=actual,
        )
        self.assertTrue(result['replay_check']['matches'])
        self.assertAlmostEqual(result['CF-2']['imag_only']['slot_2']['signed_real'], -.01)
        self.assertAlmostEqual(result['CF-2']['real_only']['slot_2']['signed_real'], shaped_real[2])
        self.assertAlmostEqual(result['CF-5']['parts']['Odd_3']['slot_2']['signed_real'], odd[2])
        self.assertAlmostEqual(result['CF-5']['parts']['Even_DC']['slot_2']['signed_real'], .002)
        self.assertAlmostEqual(result['CF-5']['parts']['MaskMod']['slot_2']['signed_real'], .003)

    def test_cf5_reconstructs_rank_deficient_odd_and_mask_terms_once(self):
        x = np.tile((1., 1., -1., -1.), 2048)
        mask = np.tile((1., -1.), 4096)
        residual = .001 + .01*x + .002*mask
        parts, fit = r12_real_residual_components(x, residual, mask)
        self.assertEqual(fit['rank'], 3)
        self.assertIsNone(fit['condition'])
        np.testing.assert_allclose(sum(parts.values()), residual, atol=1e-12, rtol=0)
        np.testing.assert_allclose(parts['Odd_1'] + parts['Odd_3'], .01*x, atol=1e-12, rtol=0)
        np.testing.assert_allclose(parts['MaskMod'], .002*mask, atol=1e-12, rtol=0)

    def test_phase0_stop_precedence_preserves_non_stopping_flags(self):
        def slot(error):
            return {'signed_real': error}

        def sample(nonboot):
            return {'replay_check': {'nonboot_over_40_percent': nonboot},
                    'CF-2': {'imag_only': {'slot_2': slot(.0)}}, 'actual': {'slot_2': slot(.001)}}

        persistent = {'CF-4': {22616:{'slot_6':slot(.025)}}, 'last_boot_dc': -.00085,
                      'CF-5': {'parts': {'Real_without_22616': {'slot_2':slot(.001),'J_real':100},
                                         'Odd_total_without_22616': {'slot_2':slot(.0008)}}}}
        variation = {'CF-2': {'real_only': {'J_real': 150}}}
        self.assertEqual(r12_phase0_decision([sample(True)]*2,persistent,variation)['stop'], 'S0-A')
        valid = r12_phase0_decision([sample(False)]*2,persistent,variation)
        self.assertIsNone(valid['stop'])
        self.assertEqual(set(valid['slot2_floor_flags']), {'random_or_imag_coupled','odd_order_invariant'})
        persistent['CF-4'][22616]['slot_6'] = slot(.007)
        self.assertEqual(r12_phase0_decision([sample(False)]*2,persistent,variation)['stop'], 'S0-B1')


if __name__ == '__main__':
    unittest.main()

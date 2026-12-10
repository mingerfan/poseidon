import json
import os
import unittest
from itertools import product
from pathlib import Path

import numpy as np

from arranger.export.poseidon_gpu_fixture import local_real_gate
from arranger.export.poseidon_gpu_search import (
    _REAL_MASK_BLOCKS,
    _matched_real_non_top3,
    _real_residual_gate,
    build_jacobian_orthogonal_mask,
    real_residual_partitions,
    real_residual_prior,
    real_residual_signs,
    run_plaintext_dual_stress_mc,
    verify_joint_level_plan,
)
from arranger.tests.test_r10_boot_error import runtime_graph
from arranger.tests._artifacts import RESULTS_DIR, require


class RealResidualControlTests(unittest.TestCase):
    def test_local_real_gate_rejects_a2_inflation_and_unimproved_high_baseline(self):
        low = local_real_gate(2.58e-5, 1.54e-4, 0.478)
        self.assertEqual(low['rule_branch'], 'low_baseline_abs')
        self.assertEqual(low['local_limit'], 6e-5)
        self.assertFalse(low['passed'])
        for candidate, peak in ((2.50e-3, 30), (6.0e-4, 5.3736)):
            with self.subTest(candidate=candidate, peak=peak):
                high = local_real_gate(4.19e-3, candidate, peak)
                self.assertEqual(high['rule_branch'], 'high_baseline_halved_and_tol')
                self.assertFalse(high['passed'])
        self.assertTrue(local_real_gate(6e-5, 6e-5, 0.0)['passed'])

    def test_local_real_gate_accepts_high_baseline_halved_within_amplitude_tol(self):
        actual = local_real_gate(4.192e-3, 1.285e-4, 5.3736)
        self.assertEqual(actual['rule_branch'], 'high_baseline_halved_and_tol')
        self.assertEqual(actual['base_real'], 4.192e-3)
        self.assertEqual(actual['cand_real'], 1.285e-4)
        self.assertAlmostEqual(actual['local_limit'], 5.4736e-4)
        self.assertTrue(actual['passed'])

    def test_non_top3_matched_baseline_check_separates_genuine_from_concentrated(self):
        reference = np.zeros(10)
        base = (1e-5 * np.array([25, 25, 20, 30], dtype=np.complex128))[:, None]
        patterns = np.tile(list(product((-1, 1), repeat=4)), (4, 1))
        signs = np.repeat(patterns[:, :, None], 2, axis=2)

        def replay(residuals, draws, checkpoint):
            checkpoint()
            output = np.zeros((len(draws), len(reference)), dtype=np.complex128)
            output[:, 2] = draws[:, :, 0] @ residuals[:, 0].real
            return output

        concentrated = base.copy()
        concentrated[:3] *= .1
        rejected = _matched_real_non_top3(reference, base, concentrated, (0, 1, 2),
                                         signs, replay, lambda: None)
        passed = _matched_real_non_top3(reference, base, base * .1, (0, 1, 2),
                                       signs, replay, lambda: None)
        self.assertAlmostEqual(rejected['base_top3_only_real_p95'], 70.0)
        self.assertAlmostEqual(rejected['base_without_top3_real_p95'], 30.0)
        self.assertAlmostEqual(rejected['non_top3_real_p95_ratio'], 1.0)
        self.assertEqual(rejected['non_top3_real_wins'], 0)
        self.assertFalse(rejected['non_top3_passed'])
        self.assertAlmostEqual(passed['non_top3_real_p95_ratio'], .1)
        self.assertAlmostEqual(passed['unmask_top3_real_p95'], 73.0)
        self.assertEqual(passed['non_top3_real_wins'], 64)
        self.assertTrue(passed['non_top3_passed'])

    def test_joint_real_imag_row_weighting_suppresses_low_real_weight_logit(self):
        rng = np.random.default_rng(1100)
        alternating = np.tile((1., -1.), 4096)
        gradients = np.zeros((10, 8192))
        gradients[2] = .25 * alternating + rng.normal(0, .5, 8192)
        gradients[6] = .85 * alternating + rng.normal(0, .7, 8192)
        weights = np.ones(10)
        weights[2], weights[6] = 81523, 478

        old = build_jacobian_orthogonal_mask({224: gradients}, {224}, weights)
        joint = build_jacobian_orthogonal_mask(
            {224: gradients}, {224}, weights, site_dc_scales={224: 2e-5}, imag_dc_weight=2.0)

        self.assertLess(abs(gradients[6] @ joint), .25 * abs(gradients[6] @ old))
        self.assertEqual(np.count_nonzero(joint == 1), 4096)
        self.assertEqual(np.count_nonzero(joint == -1), 4096)

    def test_rolled_sweeps_preserve_determinism_and_balance(self):
        rng = np.random.default_rng(1100)
        gradients = rng.standard_normal((10, 8192))
        weights = np.linspace(500, 80000, 10)
        dc_scales = {224: 8e-5}
        weighted = gradients * np.maximum(weights * dc_scales[224], 2.0)[:, None]
        masks = [build_jacobian_orthogonal_mask(
            {224: gradients}, {224}, weights, sweeps=sweeps, site_dc_scales=dc_scales)
            for sweeps in range(6)]

        projection = weighted @ np.stack(masks, axis=1)
        energy = np.abs(projection).max(axis=0) + .05 * np.linalg.norm(projection, axis=0)
        self.assertTrue(np.all(np.diff(energy) <= 1e-9))
        self.assertLess(energy[-1], energy[0])
        self.assertTrue(all(np.count_nonzero(mask == 1) == np.count_nonzero(mask == -1) == 4096
                            for mask in masks))
        repeated = build_jacobian_orthogonal_mask(
            {224: gradients}, {224}, weights, sweeps=5, site_dc_scales=dc_scales)
        np.testing.assert_array_equal(masks[-1], repeated)

    def test_jacobian_orth_mask_balance_and_suppression(self):
        slots = np.arange(8192, dtype=np.float64)
        shape = 1.0 + 0.3 * np.cos(2 * np.pi * slots / 128) + 0.2 * (-1.0)**slots
        gradients = np.arange(1, 11, dtype=np.float64)[:, None] * shape
        weights = np.linspace(1.0, 2.0, 10)
        mask = build_jacobian_orthogonal_mask({224: gradients}, {224}, weights)
        weighted = gradients * weights[:, None]

        self.assertEqual(np.count_nonzero(mask == 1), 4096)
        self.assertEqual(np.count_nonzero(mask == -1), 4096)
        self.assertLessEqual(np.abs(weighted @ mask).max(), 0.01 * np.abs(weighted.sum(axis=1)).max())
        np.testing.assert_array_equal(mask, build_jacobian_orthogonal_mask({224: gradients}, {224}, weights))

    def test_joint_level_forbids_double_drop_on_adjacent_masked_boots(self):
        plan, boots = runtime_graph([
            ('boot', ['input'], 'first', 22),
            ('rescale', ['first'], 'shared', 7),
            ('boot', ['shared'], 'second', 22),
            ('add_cc', ['shared', 'second'], 'output', 7),
        ], ['output'])

        self.assertEqual(verify_joint_level_plan(plan, boots, mask_sites={2}), {2: {'input_level': 6}})
        self.assertEqual(verify_joint_level_plan(plan, boots, mask_sites={0}),
                         {0: {'input_level': 21}, 2: {'input_level': 6}, '__outputs__': {'output': 6}})
        with self.assertRaisesRegex(ValueError, 'Boot 2 below its limit'):
            verify_joint_level_plan(plan, boots, mask_sites={0, 2}, max_boot_drop=0)

    def test_two_component_imaginary_prior_and_real_dominant_baseline(self):
        sites = sum(_REAL_MASK_BLOCKS, ())
        prior = real_residual_prior(np.full(len(sites), 6.0))
        np.testing.assert_array_equal(prior, real_residual_prior(np.full(len(sites), 6.0)))
        np.testing.assert_allclose(prior.imag.mean(axis=1), 2e-5, rtol=1e-12)
        np.testing.assert_allclose(prior.imag.std(axis=1), 2.5e-5, rtol=1e-12)
        np.testing.assert_allclose(prior.real.std(axis=1), 5.0e-6, rtol=1e-12)
        self.assertAlmostEqual(float(np.median(np.max(np.abs(prior.imag), axis=1))), 1.3e-4, delta=2.5e-5)
        gradients = np.zeros((len(sites), 10, 8192))
        gradients[:, 2] = 1 / 8192
        stress = run_plaintext_dual_stress_mc(gradients, np.zeros(8192), prior, real_residual_signs(sites))
        for row in stress['modes'].values():
            self.assertGreater(row['median_J_real'], row['median_J_imag'])

    def test_three_stress_partitions_cover_each_boot_exactly_once(self):
        sites = sum(_REAL_MASK_BLOCKS, ())
        partitions = real_residual_partitions(sites)
        self.assertEqual(tuple(map(len, partitions.values())), (62, 11, 5))
        for groups in partitions.values():
            self.assertCountEqual(sum(groups, ()), sites)
        signs = real_residual_signs(sites)
        for mode in ('P-Block-block', 'P-Block-stage'):
            np.testing.assert_array_equal(signs[mode][:, 0, :], signs[mode][:, 1, :])
        self.assertTrue(np.any(signs['P-Indep'][:, 0, :] != signs['P-Indep'][:, 1, :]))

    def test_imaginary_worst_slot_keeps_real_kappa_and_bound_rejects_cancellation(self):
        gradients = np.zeros((2, 10, 16))
        gradients[:, 2] = 1 / 16
        gradients[:, 7] = np.arange(16, dtype=np.float64) / 16 - 7.5 / 16
        directions = np.tile((1 + 1j * 0.1) * np.ones(16), (2, 1))
        directions[:, 3] += 1j
        cancelled = directions.copy()
        cancelled[1] = -directions[1].real + 1j * directions[1].imag
        cancelled.imag *= .01
        signs = {'P-Indep': np.ones((64, 2, 2), dtype=np.int64)}
        reference = np.zeros(16)

        base = run_plaintext_dual_stress_mc(gradients, reference, directions, signs)
        trial = run_plaintext_dual_stress_mc(gradients, reference, cancelled, signs)
        passed, checks = _real_residual_gate(base, trial)
        row = trial['modes']['P-Indep']
        self.assertGreater(row['median_J_imag'], row['median_J_real'])
        self.assertTrue(np.isfinite(row['kappa_re_worst_median']))
        self.assertGreater(row['kappa_re_slot2_median'], 0)
        self.assertEqual(checks['P-Indep']['wins_count'], 64)
        self.assertEqual(trial['U_re'], base['U_re'])
        self.assertFalse(passed)

    def test_adjacent_masks_allow_l6_to_l4_but_never_l5_to_l3(self):
        def chain(level):
            return runtime_graph([
                ('boot', ['input'], 'first', 22),
                ('rescale', ['first'], 'shared', level),
                ('boot', ['shared'], 'output', 22),
            ], ['output'])

        plan, boots = chain(6)
        changes = verify_joint_level_plan(plan, boots, mask_sites={0, 2}, l_output_min=4)
        self.assertEqual(changes[2]['input_level'], 4)
        self.assertEqual(changes['__outputs__'], {'output': 21})
        plan, boots = chain(5)
        with self.assertRaisesRegex(ValueError, 'Boot 2 below its limit'):
            verify_joint_level_plan(plan, boots, mask_sites={0, 2}, l_output_min=4)
        plan, boots = runtime_graph([
            ('boot', ['input'], 'fresh', 22),
            ('rescale', ['fresh'], 'output', 4),
        ], ['output'])
        with self.assertRaisesRegex(ValueError, 'graph output below its limit'):
            verify_joint_level_plan(plan, boots, mask_sites={0})


_MASK_EVIDENCE = Path(os.environ.get('PT_REAL_MASK_EVIDENCE', RESULTS_DIR / 'r11b-real-mask'))


@require(_MASK_EVIDENCE / 'compiled/agent_boot_audit.json', _MASK_EVIDENCE / 'compiled-comparison.json',
         _MASK_EVIDENCE / 'ideal.json', _MASK_EVIDENCE / 'v2-coefficients.json')
class CompiledRealMaskTests(unittest.TestCase):
    def test_selective_mask_audit_fields_and_encoding_bound(self):
        audit = json.loads((_MASK_EVIDENCE / 'compiled/agent_boot_audit.json').read_text())
        compare = json.loads((_MASK_EVIDENCE / 'compiled-comparison.json').read_text())
        ideal = json.loads((_MASK_EVIDENCE / 'ideal.json').read_text())
        coefficients = json.loads((_MASK_EVIDENCE / 'v2-coefficients.json').read_text())
        selected = set(audit['masked_boot_sites'])
        self.assertTrue(selected)
        self.assertEqual(len(audit['boots']), 62)
        self.assertCountEqual(audit['masked_boot_sites'] + audit['unmasked_boot_sites'],
                              [row['agent_node'] for row in audit['boots']])
        self.assertEqual(audit['mask_balance_sum'], 0)
        self.assertTrue(audit['mask_exclusive_pre_edge_verified'])
        self.assertTrue(audit['mask_pre_fanout_post_verified'])
        self.assertLessEqual(audit['mask_physical_encode_max_err'], 1e-6)
        for row in audit['boots']:
            self.assertGreaterEqual(row['input_level'], 4)
            self.assertLessEqual(row['mask_plan_level_drop'], 1 + (row['agent_node'] in selected))
        self.assertTrue(compare['same_boot_placement'])
        self.assertEqual(compare['candidate']['native_boot_calls'], 62)
        self.assertEqual(set(compare['allowed_physical_changes']['v2_regions'].values()), {-1})
        self.assertEqual(ideal['checked_slots'], 8192)
        self.assertLessEqual(ideal['max_ideal_abs_error'], 1e-12)
        self.assertEqual(coefficients['matching_coefficient_vectors'], 56)

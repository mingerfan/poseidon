import gzip
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.experiments.r14m2b_gpu_pilot import frozen_table, qwen_sample_policy, select_bert_indices
from arranger.dsl.parser import parse
from arranger.export import gpu_preflight as check
from arranger.export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan
from arranger.export.poseidon_gpu_fixture import (check_generic_mask_op_budget,
                                                   summarize_transformer_gpu_validation)
from test_poseidon_gpu_region_audit import regional_plan


def source(depth=1):
    lines = ['@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)',
             'def transformer_probe(x: Cipher[1,2,4]):', '    v0 = pack(x, layout="token")']
    lines.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, depth+1))
    return '\n'.join((*lines, f'    return v{depth}'))+'\n'


class R14M2bGpuPreflightTests(unittest.TestCase):
    def setUp(self):
        self.profile = PoseidonGpuProfile()

    def expect_code(self, code, call, *args, **kwargs):
        with self.assertRaises(check.GpuPreflightError) as error:
            call(*args, **kwargs)
        self.assertEqual(error.exception.code, code)

    def test_preflight_rejects_qwen48_wordlen_and_accepts_poseidon_gpu8192(self):
        self.assertEqual(check.check_profile_wordlen(self.profile.spec)['q_count'], 50)
        self.expect_code('S0-PROFILE-WORDLEN', check.check_profile_wordlen,
                         dict(target_id='qwen48', rescale_mode='eager',
                              context=dict(poly_degree=32768, rns_moduli_log2=[43, 60])))

    def test_preflight_repack_semantics_and_qwen_block_split_invariants(self):
        old = source()
        new, _ = _gpu_program(old, self.profile)
        inputs = dict(x=np.arange(8, dtype=np.float64).reshape(1, 2, 4))
        evidence = check.check_repack_semantics(old, new, {}, frozen_table(parse(old)), calibration_inputs=inputs,
                                                 expected_output_blocks=[4, 4])
        self.assertEqual(evidence['layout_widths'][128], [128])
        self.assertEqual(evidence['layout_widths'][4864], [4096, 768])
        self.assertEqual(evidence['layout_widths'][151936], [4096]*37+[384])
        self.assertEqual((evidence['max_abs_diff'], evidence['padding_max_abs']), (0, 0))
        with patch.object(check, 'frozen_plain_forward',
                          side_effect=[([np.zeros(1)], [], [0]), ([np.array([2e-12])], [], [0])]):
            self.expect_code('S0-REPACK-MISMATCH', check.check_repack_semantics, old, new, {}, frozen_table(parse(old)),
                             calibration_inputs=inputs)

    def test_preflight_boot_contract_encode_rounding_vram_and_coalesce(self):
        spec = self.profile.spec
        mask = [1., -1.]*4096
        self.assertLessEqual(check.check_mask_encode_rounding([mask], spec, [6])['max_encode_error'], 5e-7)
        with patch('arranger.export.poseidon_gpu_boot._mask_encoding_error', return_value=6e-7):
            self.expect_code('S0-ENCODE-ROUNDING', check.check_mask_encode_rounding, [mask], spec, [6])
        boot = dict(input_level=4, output_level=22, output_scale_log2=45, implementation='native')
        self.assertTrue(check.check_boot_level_contract(dict(boots=[boot]), spec)['passed'])
        self.expect_code('S0-BOOT-LEVEL-CONTRACT', check.check_boot_level_contract,
                         dict(boots=[dict(boot, input_level=3)]), spec)
        self.assertTrue(check.check_vram_and_storage_budget(
            op_counts=dict(max_live_ciphertexts=1), free_vram_bytes=40*check.GIB)['passed'])
        self.expect_code('S0-VRAM-EXCEEDED', check.check_vram_and_storage_budget,
                         op_counts=dict(max_live_ciphertexts=4000))
        argv = self.profile.compile_template()
        self.assertTrue(check.check_rescale_coalesce_compat(argv)['passed'])
        self.expect_code('S0-RESCALE-COALESCE', check.check_rescale_coalesce_compat,
                         argv+['--runtime-plan-coalesce-rescales=0'])

    def test_generic_v3_mask_trace_emit_and_audit_roundtrip_non_resnet(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            text = source(12)
            package = repack_program(text, {}, frozen_table(parse(text)), root/'package')
            weights = root/'package/weights/transformer_probe.npz'
            command = [sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(weights),
                       '--output-dir']

            def trace(name, flags=()):
                proc = subprocess.run([*command, str(root/name), *flags], capture_output=True)
                self.assertEqual(proc.returncode, 0, proc.stderr.decode())
                return json.loads((root/name/'agent_boot_trace.json').read_text())

            rows = trace('base')
            self.assertGreaterEqual(len(rows), 2)
            self.assertTrue(all('earth_consumers' in row for row in rows))
            sites = [row['agent_node'] for row in rows[:2]]
            masks = [[1, -1]*4096, [1, 1, -1, -1]*2048]
            frozen = dict(schema_version=3, expected_boots=len(rows), sites=sites, physical_changes={},
                          mask_groups=[dict(group_id=f'g{i}', sites=[site], mask=mask)
                                       for i, (site, mask) in enumerate(zip(sites, masks))])
            save, audited = root/'mask.json', root/'base-audit.json'
            save.write_text(json.dumps(frozen))
            audited.write_text(json.dumps(dict(boots=[dict(row, input_level=8) for row in rows])))
            flags = ['--plan-generic-mask', str(save), '--real-mask-baseline-audit', str(audited)]
            result = trace('masked', flags)
            self.assertEqual([row['mask_group_id'] for row in result if row.get('slot_mask')], ['g0', 'g1'])
            with gzip.open(root/'masked/trace_model.mlir.gz', 'rt') as stream:
                emitted = stream.read()
            for site in sites:
                self.assertIn(f'poseidon_agent_mask_pre_{site}', emitted)
                self.assertIn(f'poseidon_agent_mask_post_{site}', emitted)
            rows[0]['earth_consumers'] = [dict(node=-1, operand=0)]
            audited.write_text(json.dumps(dict(boots=[dict(row, input_level=8) for row in rows])))
            proc = subprocess.run([*command, str(root/'invalid'), *flags], capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b'changed a Boot source or consumer', proc.stderr)
            plan, base = regional_plan(10)
            boot, = base['boots']
            placed = root/'placed.mlir'
            placed.write_text('  %p = "ckks.mulcp"(%arg0, %plain) {dist.logical_id = 12 : i64} : () -> () loc("poseidon_agent_value_7":1:0)\n'
                              '  %r = "ckks.rescalec"(%p) {dist.logical_id = 13 : i64} : () -> ()\n'
                              '  %b = "ckks.bootstrapc"(%r) {dist.logical_id = 14 : i64} : () -> () loc("poseidon_agent_boot_7":1:0)\n')
            spec = dict(self.profile.spec, boot_profiles=[dict(self.profile.boot, profile_id='native')])
            self.assertEqual(audit_plan(placed, plan, spec, [boot])[0]['earth_consumers'],
                             boot['earth_consumers'])

    def test_generic_mask_op_budget_and_transformer_four_column_summary(self):
        plan, base = regional_plan(10)
        new_plan, candidate = regional_plan(20)
        candidate.update(masked_boot_sites=[7], mask_group_count=1)
        self.assertTrue(check_generic_mask_op_budget(plan, new_plan, base, candidate)['passed'])
        candidate['boots'][0]['earth_consumers'][0]['node'] = 20
        self.assertFalse(check_generic_mask_op_budget(plan, new_plan, base, candidate)['passed'])
        base_run = dict(sample_id=0, clean=True, rel_l2_real=.004, padding_max_real=0.,
                        padding_max_imag=0., online_seconds=20., max_abs_imag=.002,
                        J_real=50., J_imag=200., J=200.)
        cand_run = dict(base_run, rel_l2_real=.0009, online_seconds=20.5, max_abs_imag=.0035)
        result = summarize_transformer_gpu_validation('layer', [base_run], [cand_run])
        self.assertEqual([result[key]['status'] for key in
                          ('tier2_real', 'imag_nonexplosion', 'legacy_tolerance', 'security')],
                         ['PASS', 'PASS', 'FAIL', 'NOT_MET (diagnostic_profile)'])
        cand_run.update(padding_max_imag=1e-5, max_abs_imag=.01)
        result = summarize_transformer_gpu_validation('layer', [base_run], [cand_run])
        self.assertEqual(result['tier2_real']['status'], 'FAIL')
        self.assertEqual(result['imag_nonexplosion']['status'], 'FAIL')

    def test_r14m2b_forbids_random_inputs_and_confirm_report_splits(self):
        mask = np.arange(40) < np.array([6, 8, 16, 20, 34, 37])[:, None]
        self.assertEqual(select_bert_indices(range(6), mask, split='calibration'), list(range(6)))
        for index in (2000, 2999, 3000, 3871):
            with self.assertRaisesRegex(ValueError, 'authorized'):
                select_bert_indices([index], mask[:1], split='heldout')
        self.assertEqual(qwen_sample_policy(), 'PARTIAL_STRUCTURAL_COMPILED_AWAITING_SAMPLES')
        with self.assertRaisesRegex(ValueError, 'presplit'):
            qwen_sample_policy(requested=True)

    def test_gpu_emitter_handles_left_plaintext_add_and_mul(self):
        from arranger.export.poseidon_gpu_scale import emit
        from arranger.manage.greedy import RecordingBackend

        def trace(path, left):
            backend = RecordingBackend(8192)
            x = backend.input(0)
            two = backend.const([2.])
            factor = backend.const([.25])
            add = backend._apply('add', two, -x) if left else backend._apply('add', -x, two)
            mul = backend._apply('mul_cp', factor, x) if left else backend._apply('mul_cp', x, factor)
            ref = (add+mul).bootstrap()
            backend.output([ref])
            levels = {}
            emit(backend, path, self.profile.spec, name='probe',
                 locations={ref.nid: 'poseidon_agent_boot_1'}, multiply_levels=3,
                 boot_input_levels=levels)
            with gzip.open(path, 'rt') as stream:
                return stream.read(), list(levels.values())

        with TemporaryDirectory() as directory:
            root = Path(directory)
            old, old_levels = trace(root/'left.gz', True)
            new, new_levels = trace(root/'right.gz', False)
        self.assertIn('"ckks.addcp"', old)
        self.assertIn('"ckks.mulcp"', old)
        self.assertEqual(old, new)
        self.assertEqual(old_levels, new_levels)
        self.assertEqual(len(old_levels), 1)

    def test_checkpointed_boot_site_gradients_matches_finite_difference(self):
        from arranger.export.poseidon_gpu_sensitivity import checkpointed_boot_site_gradients
        from arranger.manage.greedy import RecordingBackend

        backend = RecordingBackend(8)
        x = backend.input(0)
        boot = (x*.5).bootstrap()
        result = (boot*boot).rotate(3)+boot
        backend.output([result])
        values = np.arange(8, dtype=np.float64).reshape(1, 8)/8
        coords = [(0, 0), (0, 4)]
        returned = checkpointed_boot_site_gradients(
            backend, [values], coords, [boot.nid], checkpoint=lambda: None,
            checkpoint_stride=2, max_vector_bytes=4096)
        primal = values[0]*.5

        def evaluate(value):
            return (np.roll(value*value, -3)+value)[[0, 4]]

        numerical = np.empty((2, 8))
        for col in range(8):
            perturbation = np.zeros(8)
            perturbation[col] = 1e-5
            numerical[:, col] = (evaluate(primal+perturbation)-evaluate(primal-perturbation))/2e-5
        np.testing.assert_array_equal(returned.activations[boot.nid], primal)
        np.testing.assert_array_equal(returned.references, evaluate(primal))
        np.testing.assert_allclose(returned.seed_gradients[0], numerical, atol=1e-8, rtol=0)
        self.assertLessEqual(returned.peak_vector_bytes, 4096)

    def test_qwen_passthrough_outputs_do_not_trigger_repack_mismatch(self):
        from arranger.experiments.r14m2b_gpu_pilot import measure_qwen_component

        text = ('@fhe.program(slots=8192, refresh="agent", placement="program-plan", l_max=22, boot_out_level=22)\n'
                'def alias_probe(x: Cipher[1,32,4], am: Mask[1,32], sel: Mask[1,32]):\n'
                '    v0 = pack(x, layout="token")\n'
                '    v1 = pack(am, layout="flat")\n'
                '    v2 = pack(sel, layout="flat")\n'
                '    v3 = add(v0, v0)\n'
                '    return v3, v1, v2\n')
        report = measure_qwen_component(parse(text), {}, {}, self.profile, {}, layer=True)
        self.assertEqual(report['verified_readonly_aliases'], ['v1', 'v2'])
        self.assertEqual(report['plan_boots'], 0)
        self.assertEqual(report['op_counts']['outputs'], 34)
        self.assertEqual(report['op_counts']['ops_total'], 32)

    def test_bert_fit_sites_exclude_ineligible_and_keep_sample_quotas(self):
        from arranger.experiments.r14m2b_gpu_pilot import _balanced_bert_fit_sites

        sites = list(range(17))
        eligible = list(range(1, 16))
        sample_risk = np.zeros((6, len(sites)))
        reservations = []
        for sample, scale in enumerate((1, 1, 10, 10, 1000, 1000)):
            sample_risk[sample, [0, 16]] = 1e6
            preferred = [2*sample+1, 2*sample+2]
            reservations.append(preferred)
            sample_risk[sample, preferred] = np.array([4., 3.])*scale
            sample_risk[sample, 13:16] = np.array([2.5, 2., 1.])*scale

        fitted, metrics = _balanced_bert_fit_sites(sites, eligible, sample_risk, 14)

        self.assertEqual(set(fitted), set(range(1, 15)))
        self.assertEqual(len(fitted), 14)
        for indices, row in zip(reservations, metrics['per_sample_fit_coverage'], strict=True):
            self.assertTrue(set(indices).issubset(fitted))
            self.assertEqual(row['quota_sites'], 2)
            self.assertEqual(row['covered_sites'], 4)
        self.assertGreater(metrics['eligible_risk_coverage'], .9)
        self.assertLess(metrics['cumulative_risk_coverage'], .01)

    def test_generic_mask_preserves_candidate_diagnostics_on_cpu_rejection(self):
        from arranger.export.generic_gpu_mask import CalibrationPack, MaskPlanningSpec, plan_generic_gpu_mask

        seeds = np.broadcast_to([1., 2., 1., 2.], (2, 4, 1, 4))
        audit = [dict(agent_node=site, ordinal=site, layer_index=0, op_group=0) for site in range(4)]
        pack = CalibrationPack(model_id='test', slots=4, boot_audit=audit,
                               activations=np.ones((2, 4, 4)), seed_gradients=seeds,
                               seed_scales=np.ones(2), bucket_ids=(0, 1), references=np.zeros((2, 1)))
        replay_sample_ids = []

        def replay(sample, residual, signs, checkpoint):
            replay_sample_ids.append(sample)
            return np.full((16, 1), 2e-4)

        result = plan_generic_gpu_mask(
            pack, physical_check=lambda sites: {}, preparation_delta=lambda groups: 0,
            replay=replay,
            spec=MaskPlanningSpec(max_groups=1, svd_rank_bounds=(1, 1), site_fractions=(1.,)),
        )

        self.assertEqual(result['status'], 'S1-CPU')
        self.assertIsNone(result['frozen'])
        self.assertTrue(result['compression_distortion']['passed'])
        trial, = result['candidate_diagnostics']
        self.assertEqual(trial['name'], '4-1')
        self.assertEqual(trial['prep_delta'], 0)
        self.assertIsInstance(trial['U_rel_med'], float)
        self.assertEqual(len(trial['non_top_r']), 1)
        for sample in trial['non_top_r']:
            self.assertAlmostEqual(sample['baseline_q95'], 2e-4)
            self.assertAlmostEqual(sample['candidate_q95'], 2e-4)
            self.assertEqual(sample['wins'], 0)
            self.assertFalse(sample['passed'])
        self.assertEqual(replay_sample_ids, [0, 0])

    def test_partitioned_mask_prunes_zero_gradient_slots_exactly(self):
        from arranger.export.generic_gpu_mask import build_partitioned_l1_mask

        slots = 256
        rows = np.zeros((2, slots))
        rows[:, [0, 2, 3, 62, 89, 148, 210, 249]] = (
            [3., 2., -1., 4., 6., -2., 3., 1.], [1., 4., 2., -1., 2., 1., -3., 1.])
        parts = (np.arange(32), np.arange(32, 192), np.arange(192, 256))
        args = ({7: rows}, (7,), [1., 1.5], {7: 2.})
        kwargs = dict(slot_partitions=parts, sweeps=5, block_size=8)
        original_any = np.any

        def mark_all_slots_active(array, *args, **kwargs):
            if array.shape == (slots, 2) and kwargs.get('axis') == 1:
                return np.ones(slots, dtype=bool)
            return original_any(array, *args, **kwargs)

        with patch('arranger.export.generic_gpu_mask.np.any', side_effect=mark_all_slots_active):
            baseline, baseline_stats = build_partitioned_l1_mask(*args, **kwargs)
        mask, stats = build_partitioned_l1_mask(*args, **kwargs)
        self.assertGreater(stats['swaps_accepted'], 0)
        np.testing.assert_array_equal(mask, baseline)
        self.assertEqual(stats, baseline_stats)
        for part in parts:
            self.assertEqual(mask[part].sum(), 0.)

    def test_generic_mask_early_rejection_reuses_baseline_replay(self):
        from arranger.export.generic_gpu_mask import CalibrationPack, MaskPlanningSpec, plan_generic_gpu_mask

        sites = 5
        pack = CalibrationPack(
            model_id='test', slots=4,
            boot_audit=[dict(agent_node=site, ordinal=site, layer_index=0, op_group=0) for site in range(sites)],
            activations=np.ones((2, sites, 4)),
            seed_gradients=np.broadcast_to([1., 2., 1., 2.], (2, sites, 1, 4)),
            seed_scales=np.ones(2), bucket_ids=(0, 1), references=np.zeros((2, 1)))
        spec = MaskPlanningSpec(max_groups=1, svd_rank_bounds=(1, 1), site_fractions=(1., .8))
        calls = []

        def replay(sample, residual, signs, checkpoint):
            calls.append(sample)
            return np.full((16, 1), 2e-4)

        def plan(replay):
            return plan_generic_gpu_mask(pack, physical_check=lambda sites: {},
                                         preparation_delta=lambda groups: 0, replay=replay, spec=spec)

        result = plan(replay)
        self.assertEqual(result['status'], 'S1-CPU')
        first, second = result['candidate_diagnostics']
        check1, = first['non_top_r']
        check2, = second['non_top_r']
        self.assertEqual(check1['removed_sites'], check2['removed_sites'])
        self.assertFalse(check1['passed'])
        self.assertFalse(check2['passed'])
        self.assertEqual(calls, [0, 0, 0])
        calls.clear()

        def timeout_during_second_candidate(sample, residual, signs, checkpoint):
            result = replay(sample, residual, signs, checkpoint)
            if len(calls) == 3:
                raise TimeoutError('test replay timeout')
            return result

        with self.assertRaises(TimeoutError) as error:
            plan(timeout_during_second_candidate)
        self.assertEqual(error.exception.candidate_diagnostics[0], first)
        self.assertEqual(calls, [0, 0, 0])

    def test_cancellable_dc_distinguishes_impulses_zero_sum_and_cross_slot_sum(self):
        from arranger.export.poseidon_gpu_sensitivity import (checkpointed_ideal_sensitivity,
                                                               ideal_sensitivity)
        from arranger.manage.greedy import RecordingBackend

        backend = RecordingBackend(8)
        x = backend.input(0)
        impulse = x.bootstrap()
        zero_sum = (x*.5).bootstrap()
        cross_sum = (x*.25).bootstrap()
        backend.output([impulse, zero_sum-zero_sum.rotate(1), cross_sum+cross_sum.rotate(1)])
        args = (backend, [np.zeros((1, 8))], [(0, 0), (1, 0), (2, 0)])
        ordinary = ideal_sensitivity(*args, checkpoint=lambda: None)
        checkpointed = checkpointed_ideal_sensitivity(*args, checkpoint=lambda: None, checkpoint_stride=2)
        self.assertEqual(checkpointed.influence, ordinary.influence)
        self.assertEqual(checkpointed.dc_influence, ordinary.dc_influence)
        self.assertEqual(checkpointed.cancellable_dc, ordinary.cancellable_dc)
        self.assertGreater(ordinary.dc_influence[impulse.nid], 0.)
        self.assertEqual(ordinary.cancellable_dc[impulse.nid], 0.)
        self.assertEqual(ordinary.dc_influence[zero_sum.nid], 0.)
        self.assertEqual(ordinary.cancellable_dc[zero_sum.nid], 0.)
        self.assertGreater(ordinary.cancellable_dc[cross_sum.nid], 0.)
        self.assertEqual(ordinary.cancellable_dc[cross_sum.nid], ordinary.dc_influence[cross_sum.nid])

    def test_generic_mask_prunes_harmful_zero_sum_site(self):
        from arranger.export.generic_gpu_mask import CalibrationPack, MaskPlanningSpec, plan_generic_gpu_mask

        rows = np.array([[1., 1., 1., 1.]]*4 + [[3., -1., -1., -1.]])
        seeds = np.broadcast_to(rows[None, :, None, :], (2, 5, 1, 4))
        pack = CalibrationPack(
            model_id='test', slots=4,
            boot_audit=[dict(agent_node=site, ordinal=site, layer_index=0, op_group=0) for site in range(5)],
            activations=np.ones((2, 5, 4)), seed_gradients=seeds, seed_scales=np.ones(2),
            bucket_ids=(0, 1), references=np.zeros((2, 1)))
        proposals = []
        prepared = []

        def physical_check(sites):
            proposals.append(sorted(sites))
            return {'selected': sorted(sites)}

        def preparation_delta(groups):
            prepared.append([group['sites'] for group in groups])
            return 0

        def replay(sample, residual, signs, checkpoint):
            return (signs[:, :, 0] @ (seeds[sample, :, 0, :]*residual.real).sum(axis=-1))[:, None]

        prior = np.full(rows.shape, 2.**-12, dtype=complex)
        with patch('arranger.export.generic_gpu_mask.real_residual_prior', return_value=prior):
            result = plan_generic_gpu_mask(
                pack, physical_check=physical_check, preparation_delta=preparation_delta, replay=replay,
                spec=MaskPlanningSpec(max_groups=1, svd_rank_bounds=(1, 1), site_fractions=(1.,)))

        self.assertEqual(result['status'], 'frozen')
        self.assertEqual(result['frozen']['sites'], [0, 1, 2, 3])
        self.assertEqual(result['frozen']['physical_changes'], {'selected': [0, 1, 2, 3]})
        self.assertEqual(proposals[-1], [0, 1, 2, 3])
        self.assertEqual(prepared, [[[0, 1, 2, 3]]])
        trial, = result['candidate_diagnostics']
        self.assertEqual(trial['pruned_harmful_sites_count'], 1)
        self.assertEqual(trial['masked_sites_count'], 4)
        self.assertGreater(result['unmasked_U_rel_med'], trial['U_rel_med'])
        self.assertEqual(trial['unmasked_U_rel_med'], result['unmasked_U_rel_med'])
        self.assertEqual(trial['sample_linear_ratio'], [0., 0.])
        self.assertEqual([row['wins'] for row in trial['non_top_r']], [16, 16])

    def test_bert_slot_widths_and_controlled_sibling_propagation(self):
        from arranger.experiments.r14m2b_gpu_pilot import (_balanced_bert_fit_sites, _bert_slot_partitions,
                                                            _propagate_bert_mask_groups)

        slots = 1024
        gradients = np.zeros((2, 5, 3, slots))
        gradients[0, 0, 0, 37] = gradients[1, 1, 1, 123] = gradients[0, 2, 2, 510] = 1.
        gradients[1, 4, 1, -1] = 1.
        partitions = _bert_slot_partitions(range(5), gradients)
        for site, width in enumerate((40, 128, 512)):
            active, rest = partitions[site]
            np.testing.assert_array_equal(active, np.arange(width))
            np.testing.assert_array_equal(rest, np.arange(width, slots))
        for site in (3, 4):
            full, = partitions[site]
            np.testing.assert_array_equal(full, np.arange(slots))

        fitted, _ = _balanced_bert_fit_sites(range(5), range(5), [[0., 2., 1., 0., 0.]], 4)
        self.assertEqual(fitted, [1, 2])
        groups = [dict(sites=[0, 1, 6]), dict(sites=[2])]
        signatures = {site: (site//6, 5, 1) for site in range(11)}
        signatures[9] = (3, 5, 1)
        checked = []

        def physical_check(sites):
            checked.append(sites)
            return None if 5 in sites else {}

        masked = _propagate_bert_mask_groups(groups, range(10), signatures, {0, 1, 2, 3, 6, 7},
                                             physical_check, checkpoint=lambda: None)
        self.assertEqual(masked, {0, 1, 2, 4, 6})
        self.assertEqual(groups, [dict(sites=[0, 1, 6, 4]), dict(sites=[2])])
        self.assertEqual(checked, [{0, 1, 2, 4, 6}, {0, 1, 2, 4, 5, 6}])

    def test_walsh_init_mask_balances_even_partitions(self):
        from arranger.export.generic_gpu_mask import _walsh_init_mask

        parts = (np.arange(40), np.arange(40, 46), np.arange(46, 48))
        masks = [_walsh_init_mask(parts, 48, stride) for stride in (1, 2, 4, 8)]
        np.testing.assert_array_equal(masks[0], np.tile((1., -1.), 24))
        np.testing.assert_array_equal(masks[1][parts[1]], [1., 1., -1., -1., 1., -1.])
        self.assertEqual(len({tuple(mask) for mask in masks}), len(masks))
        for mask in masks:
            np.testing.assert_array_equal(np.abs(mask), np.ones(48))
            for part in parts:
                self.assertEqual(mask[part].sum(), 0.)

    def test_residual_cover_adds_a_second_conflicting_mask(self):
        from arranger.export.generic_gpu_mask import CalibrationPack, MaskPlanningSpec, plan_generic_gpu_mask

        alternating = np.array([1., -1., 1., -1.])
        pairs = np.array([1., 1., -1., -1.])
        diagonal = alternating*pairs
        rows = np.tile(np.stack((1.+2.*(pairs+diagonal), 1.+2.*(alternating+diagonal))), (4, 1))
        n, b, s = 2, len(rows), 4
        gradients = np.broadcast_to(rows[None, :, None, :], (n, b, 1, s))
        pack = CalibrationPack(
            model_id='test', slots=s,
            boot_audit=[dict(agent_node=site, ordinal=site, layer_index=0, op_group=0) for site in range(b)],
            activations=np.ones((n, b, s)), seed_gradients=gradients, seed_scales=np.ones(n),
            bucket_ids=(0, 1), references=np.zeros((n, 1)))

        def replay(sample, residual, signs, checkpoint):
            real = (gradients[sample, :, 0]*residual.real).sum(axis=-1)
            return (signs[:, :, 0] @ real)[:, None]

        prior = np.full((b, s), 2.**-12, dtype=complex)

        def plan(replay):
            with patch('arranger.export.generic_gpu_mask.real_residual_prior', return_value=prior):
                return plan_generic_gpu_mask(
                    pack, physical_check=lambda sites: {'selected': sorted(sites)},
                    preparation_delta=lambda groups: len(groups)-1, replay=replay,
                    spec=MaskPlanningSpec(max_groups=2, svd_rank_bounds=(1, 1), site_fractions=(1.,)))

        result = plan(replay)
        self.assertEqual(result['status'], 'frozen')
        shared, cover = result['pool_diagnostics']
        self.assertEqual((shared['name'], cover['name']), ('8-1', '8-2'))
        self.assertEqual((shared['strategy'], cover['strategy']), ('shared', 'residual_cover'))
        self.assertEqual((shared['masked_sites_count'], cover['masked_sites_count']), (4, 8))
        self.assertLessEqual(cover['U_rel_med'], .85*shared['U_rel_med'])
        self.assertTrue(cover['eligible'])
        trial, = result['candidate_diagnostics']
        self.assertEqual((trial['strategy'], trial['groups_count']), ('residual_cover', 2))
        self.assertEqual([row['wins'] for row in trial['non_top_r']], [16, 16])
        frozen = result['frozen']
        self.assertEqual(frozen['schema_version'], 3)
        self.assertEqual([group['group_id'] for group in frozen['mask_groups']], ['g0', 'g1'])
        self.assertEqual([group['sites'] for group in frozen['mask_groups']], [list(range(0, b, 2)), list(range(1, b, 2))])

        def expired_replay(sample, residual, signs, checkpoint):
            raise TimeoutError('test replay timeout')

        with self.assertRaises(TimeoutError) as error:
            plan(expired_replay)
        self.assertEqual(error.exception.pool_diagnostics, result['pool_diagnostics'])

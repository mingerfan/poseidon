"""R14a dataset selection, gradient compression and plaintext acceptance."""

from collections import Counter
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.poseidon_gpu_boot import _audit_masks, normalize_real_mask_plan
from arranger.export.poseidon_gpu_fixture import (
    check_compiled_op_budget,
    classify_standard_run,
    summarize_multisample_validation,
)
from arranger.export.poseidon_gpu_scale import _Emitter, _Value
from arranger.export.poseidon_gpu_search import (
    _r14a_gram_svd,
    _r14a_multisample_gate,
    _r14a_ordinal_groups,
    build_slot_l1_orthogonal_mask,
    select_r14a_cifar_indices,
)


class R14aMultisampleTests(unittest.TestCase):
    def test_cal10_and_val20_selection_is_deterministic_balanced_and_disjoint_from_confirm_report(self):
        train = np.concatenate((np.full(20,6),np.arange(9,-1,-1),np.arange(10)))
        heldout = np.tile(np.roll(np.arange(10),3),100)
        cal10 = select_r14a_cifar_indices(train,split='cal10')
        val20 = select_r14a_cifar_indices(heldout,split='val20')

        self.assertEqual(cal10,sorted(int(np.flatnonzero(train==label)[0]) for label in range(10)))
        self.assertEqual(val20,sorted(9000+int(index) for label in range(10)
                                     for index in np.flatnonzero(heldout==label)[:2]))
        self.assertEqual(Counter(train[cal10]),dict.fromkeys(range(10),1))
        self.assertEqual(Counter(heldout[np.asarray(val20)-9000]),dict.fromkeys(range(10),2))
        self.assertTrue(set(val20).isdisjoint(range(9000)))
        self.assertEqual(val20,select_r14a_cifar_indices(heldout,split='val20'))
        with self.assertRaises(ValueError):
            select_r14a_cifar_indices(heldout[:20],split='val20')
        with self.assertRaises(ValueError):
            select_r14a_cifar_indices(heldout,split='confirm')

    def test_gram_svd_compression_preserves_multisample_energy_and_topological_split(self):
        rng = np.random.default_rng(1100)
        left,_ = np.linalg.qr(rng.normal(size=(100,100)))
        singular = np.linspace(3.,1.,100)
        rows = np.zeros((100,8192))
        rows[:,:100] = left*singular
        compressed,energies = _r14a_gram_svd(rows)

        self.assertEqual(compressed.shape,(10,8192))
        np.testing.assert_allclose(energies,singular[:10]**2,atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(compressed@compressed.T,np.diag(energies),atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose((compressed@rows.T)@(rows@compressed.T),
                                   np.diag(energies**2),atol=1e-12,rtol=1e-12)

        sites = rng.permutation(np.arange(50000,50062))
        locations = [{'agent_node':site,'ordinal':200+7*ordinal} for ordinal,site in enumerate(sites)]
        selected = set(sites[5:-5])
        groups = dict(_r14a_ordinal_groups(locations[::-1],selected))
        self.assertEqual(groups,{'a':set(sites[5:31]),'b':set(sites[31:-5])})
        self.assertEqual(groups['a']|groups['b'],selected)
        self.assertFalse(groups['a']&groups['b'])

    def test_multisample_cpu2_tier2_gate_rejects_single_sample_overfit_and_imag_regression(self):
        modes = ('P-Indep','P-Block-block','P-Block-stage')

        def results(q95,imag,bound):
            ranges = np.broadcast_to(q95,(10,)).copy()
            row = dict(q95_rel_range_max_real=ranges,q95_max_abs_imag=np.full(10,imag),
                       rel_range_trials=np.repeat(ranges[:,None],64,axis=1),
                       padding_max_real=0.,padding_max_imag=0.)
            return dict(U_rel_max=bound,U_rel_med=bound,modes=dict.fromkeys(modes,row))

        base,c1 = results(.01,.002,.08),results(.002,.001,.02)
        candidate = results(.001,.00104,.01)
        self.assertTrue(_r14a_multisample_gate(base,c1,candidate,padding_verified=True)['passed'])

        overfit = results(np.r_[.00005,np.full(9,.003)],.00104,.01)
        result = _r14a_multisample_gate(base,c1,overfit,padding_verified=True)
        self.assertFalse(result['passed'])
        for row in result['modes'].values():
            self.assertIn('no_image_regression',row['failures'])
            np.testing.assert_array_equal(row['regressed_image_positions'],np.arange(1,10))

        imag_regression = results(.001,.00106,.01)
        result = _r14a_multisample_gate(base,c1,imag_regression,padding_verified=True)
        self.assertFalse(result['passed'])
        self.assertTrue(all(row['failures']==['imaginary'] for row in result['modes'].values()))

    def test_slot_l1_mask_supports_arbitrary_channel_count_k24(self):
        for k_channels in (10,24):
            with self.subTest(k_channels=k_channels):
                gradients = np.zeros((k_channels,8192))
                gradients[-1,[0,1,3]] = [3.,-10.,6.]
                tolerance = np.ones(k_channels)
                offsets = np.zeros(k_channels)
                for sweeps in (1,3):
                    mask,stats = build_slot_l1_orthogonal_mask(
                        {1:gradients},(1,),tolerance,{1:1.},unmasked_dc_re=offsets,
                        unmasked_dc_abs=offsets,sweeps=sweeps,block_size=1,max_refreshes_per_sweep=1)
                    self.assertEqual(np.count_nonzero(mask==1.),4096)
                    self.assertEqual(np.count_nonzero(mask==-1.),4096)
                    self.assertLess(stats['final_energy'],stats['initial_energy'])
                    self.assertEqual(stats['dc_U_re'],1.)
                    self.assertEqual(stats['dc_U_abs'],1.)
                    if sweeps==1:
                        first_energy = stats['final_energy']
                    else:
                        self.assertLessEqual(stats['final_energy'],first_energy)

        rows = np.diag(np.arange(100,0,-1,dtype=float))
        compressed,energies = _r14a_gram_svd(rows,24)
        self.assertEqual(compressed.shape,(24,100))
        np.testing.assert_allclose(energies,np.arange(100,76,-1,dtype=float)**2)

    def test_r14b_cpu2_gate_uses_c1_median_floor_and_stage_base_guard(self):
        modes = ('P-Indep','P-Block-block','P-Block-stage')

        def metrics(ranges):
            ranges = np.broadcast_to(ranges,(10,)).copy()
            return dict(q95_rel_range_max_real=ranges,q95_max_abs_imag=np.ones(10),
                        rel_range_trials=np.repeat(ranges[:,None],64,axis=1),
                        padding_max_real=0.,padding_max_imag=0.)

        base = dict(U_rel_max=.05,U_rel_med=.05,modes={mode:metrics(
            .003 if mode=='P-Block-stage' else .008) for mode in modes})
        c1_ranges = np.r_[.00083,np.full(9,.00256)]
        c1 = dict(U_rel_max=.02,U_rel_med=.02,modes={mode:metrics(c1_ranges) for mode in modes})
        balanced = np.r_[.0018,np.full(9,.0012)]
        candidate = dict(U_rel_max=.01,U_rel_med=.01,modes={mode:metrics(balanced) for mode in modes})

        gate = _r14a_multisample_gate(base,c1,candidate,padding_verified=True)
        self.assertTrue(gate['passed'])
        self.assertGreater(balanced[0],1.15*c1_ranges[0])
        self.assertAlmostEqual(gate['modes']['P-Indep']['image_limits'][0],.00192)

        candidate['modes']['P-Indep'] = metrics(np.r_[.00193,balanced[1:]])
        gate = _r14a_multisample_gate(base,c1,candidate,padding_verified=True)
        self.assertFalse(gate['passed'])
        self.assertEqual(gate['modes']['P-Indep']['failures'],['no_image_regression'])
        np.testing.assert_array_equal(gate['modes']['P-Indep']['regressed_image_positions'],[0])

        candidate['modes']['P-Indep'] = metrics(balanced)
        candidate['modes']['P-Block-stage'] = metrics(.00155)
        gate = _r14a_multisample_gate(base,c1,candidate,padding_verified=True)
        self.assertFalse(gate['passed'])
        stage = gate['modes']['P-Block-stage']
        self.assertAlmostEqual(stage['independent_base_limit'],.002)
        self.assertAlmostEqual(stage['same_mode_base_limit'],.0015)
        self.assertEqual(stage['failures'],['base_q95_median'])

    def test_normalize_mask_plan_v1_compat_and_v2_invariants(self):
        mask_a,mask_b = [1.,-1.,1.,-1.],[1.,1.,-1.,-1.]
        legacy = dict(sites=[1,2],family='shared_orth',mask=mask_a)
        normalized = normalize_real_mask_plan(legacy,4)
        self.assertEqual(normalized['schema_version'],1)
        self.assertEqual(normalized['mask_groups'],[dict(group_id='shared',sites=[1,2],mask=mask_a)])
        self.assertIn('mask',legacy)
        plan = dict(schema_version=2,family='dual_group_l1_multi',sites=[1,2,3],
                    physical_changes={},cpu_metrics_vs_c1={},
                    baseline_input_levels={str(site):6 for site in range(1,63)},
                    mask_groups=[dict(group_id='b',sites=[3],mask=mask_b),
                                 dict(group_id='a',sites=[1,2],mask=mask_a)])
        result = normalize_real_mask_plan(plan,4)
        self.assertEqual([group['group_id'] for group in result['mask_groups']],['a','b'])
        self.assertEqual(len(result['baseline_input_levels']),62)
        malformed = (
            dict(plan,mask=mask_a),dict(plan,mask_groups=[]),
            dict(plan,mask_groups=[plan['mask_groups'][0],dict(plan['mask_groups'][1],sites=[1,2,3])]),
            dict(plan,mask_groups=[plan['mask_groups'][0],dict(plan['mask_groups'][1],group_id='b')]),
            dict(plan,mask_groups=[plan['mask_groups'][0],dict(plan['mask_groups'][1],mask=[1.]*4)]),
            dict(plan,sites=[1,3]),dict(plan,baseline_input_levels={1:6}),
        )
        for invalid in malformed:
            with self.assertRaises(ValueError):
                normalize_real_mask_plan(invalid,4)

    def test_dual_group_emit_and_audit_roundtrip_and_scale_cache(self):
        spec = PoseidonGpuProfile().spec
        vectors = [[1.,-1.,1.,-1.],[1.,1.,-1.,-1.]]
        groups = [dict(group_id=name,sites=sites,mask=mask)
                  for name,sites,mask in zip(('a','b'),([7,8],[9]),vectors,strict=True)]
        emitter = _Emitter(spec,4,3,mask_groups=groups)
        for site in (7,8,9):
            result = emitter.lower(SimpleNamespace(kind='bootstrap'),[_Value(f'%selected{site}',6,40,2)],
                                   f'poseidon_agent_boot_{site}')
            self.assertEqual((result.level,result.scale),(21,45))
        self.assertIs(emitter.mask_for_boot(7),emitter.mask_for_boot(8))
        self.assertEqual(list(emitter.constants),['poseidon_boot_slot_mask_a','poseidon_boot_slot_mask_b'])
        graph = ''.join(emitter.lines)
        for site in (7,8,9):
            self.assertLess(graph.index(f'poseidon_agent_mask_pre_{site}'),graph.index(f'poseidon_agent_boot_{site}'))
            self.assertLess(graph.index(f'poseidon_agent_boot_{site}'),graph.index(f'poseidon_agent_mask_post_{site}'))
        shared = _Emitter(spec,4,3,mask_groups=normalize_real_mask_plan(dict(sites=[7],mask=vectors[0]),4)['mask_groups'])
        self.assertEqual(shared.mask_for_boot(7)[0],'poseidon_boot_slot_mask')
        with self.assertRaises(ValueError):
            _Emitter(spec,4,3,mask_groups=groups,boot_slot_mask=True)

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            bundle = path/'compiled.bundle'
            bundle.mkdir()
            payloads = np.array([payload for _,payload in emitter.constants.values()],dtype='<f8')
            (bundle/'data.bin').write_bytes(payloads.tobytes())
            (bundle/'manifest.json').write_text(json.dumps(dict(blobs=[
                dict(content=label,offset=32*index,byte_length=32)
                for index,label in enumerate(('a','b'))])))
            steps = [dict(kind='prepare_plaintext',output=str(i),payload=dict(kind='bundle',content=name))
                     for i,name in enumerate(('a','a','b','b'))]
            plan = dict(initialization=[],execution=steps,finalization=[])
            pairs = {7:('0','1'),8:('0','1'),9:('2','3')}
            metadata = {str(i):dict(scale_log2=30.) for i in range(4)}
            expected = {7:vectors[0],8:vectors[0],9:vectors[1]}
            module = 'arranger.export.poseidon_gpu_boot._mask_encoding_error'
            with patch(module,side_effect=[2e-7,4e-7]) as error:
                audited = _audit_masks(path/'lowered.mlir',plan,pairs,4,expected_masks_by_site=expected,
                                       max_encode_error=5e-7,metadata=metadata)
            self.assertEqual(audited,{7:2e-7,8:2e-7,9:4e-7})
            self.assertEqual(error.call_count,2)
            with patch(module,side_effect=[2e-7,6e-7]):
                with self.assertRaisesRegex(ValueError,'Boot 9 physical mask encoding'):
                    _audit_masks(path/'lowered.mlir',plan,pairs,4,expected_masks_by_site=expected,
                                 max_encode_error=5e-7,metadata=metadata)
            with patch(module,return_value=6e-7):
                legacy = _audit_masks(path/'lowered.mlir',plan,{7:pairs[7]},4,
                                      expected_masks_by_site={7:vectors[0]},metadata=metadata)
            self.assertEqual(legacy,{7:6e-7})

    def test_tier2_multisample_summary_and_clean_exit1_regression(self):
        refs = [dict(index=9000+i,label=i%10,pred_ref=i%10) for i in range(20)]

        def runs(relative,l2,online):
            return [dict(index=ref['index'],pred_ckks=ref['pred_ref'],passed=False,
                         stage='complete',runner_exit=1,decoded_complete=True,native_boot_calls=62,
                         gpu_before=dict(memory_free_mib=60000,utilization_percent=0),
                         gpu_after=dict(memory_free_mib=60020),
                         online_seconds=online,runtime_plan_seconds=14.,cold_seconds=100.,
                         rel_range_max_real=relative,rel_l2_real=l2,max_abs_real=4*relative,
                         max_abs_imag=.001,padding_max_real=0.,padding_max_imag=0.,
                         legacy_J_real=12.,legacy_J_imag=100.,legacy_J=100.) for ref in refs]

        base,c1,cand = runs(.004,.006,12.5),runs(.001,.002,12.5),runs(.0004,.0006,12.6)
        self.assertEqual(classify_standard_run(cand[0]),
                         dict(execution_completed=True,original_tolerance_passed=False,clean=True,needs_retry=False))
        self.assertTrue(classify_standard_run(dict(cand[0],gpu_after=dict(memory_free_mib=59500),
                                                   decoded_complete=False))['needs_retry'])
        summary = summarize_multisample_validation(refs,base,c1,cand)
        self.assertEqual(summary['tier2_verdict'],'TIER2_PASS')
        self.assertFalse(summary['original_tolerance_passed'])
        self.assertEqual(summary['security_admission'],'NOT_MET (diagnostic_profile)')

        rejected = copy.deepcopy(cand)
        for row in rejected:
            row.update(online_seconds=13.,rel_l2_real=.0026)
        rejected[0].update(pred_ckks=1,rel_range_max_real=.0026)
        rejected[1]['pred_ckks'] = 0
        summary = summarize_multisample_validation(refs,base,c1,rejected)
        self.assertEqual(summary['tier2_verdict'],'TIER2_FAIL')
        for key in ('argmax','accuracy','range_max','l2_median','l2_max','online'):
            self.assertFalse(summary['tier2_checks'][key])

        delta = dict(mul_cp_calls=0,rescale_calls=0,rescale_prime_drops=0,native_boot_calls=0,
                     plaintext_preparation_calls=16)
        audit = dict(masked_boot_sites=list(range(52)))
        self.assertTrue(check_compiled_op_budget(dict(delta=delta),audit,family='dual_group_l1_multi')['passed'])
        self.assertFalse(check_compiled_op_budget(dict(delta=delta),audit,family='shared_l1_multi')['passed'])

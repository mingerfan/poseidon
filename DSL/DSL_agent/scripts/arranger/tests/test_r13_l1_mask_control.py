"""R13 plaintext solver, exact decomposition and diagnostic release tests."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.export.poseidon_gpu_search import (
    _REAL_MASK_BLOCKS,
    _r13_decompose,
    _r13_step0d_gate,
    _r13b_stress_gate,
    build_jacobian_orthogonal_mask,
    build_slot_l1_orthogonal_mask,
    plan_real_residual_v3_candidate,
    real_residual_dc_v2,
    real_residual_prior,
)
from arranger.tests._artifacts import RESULTS_DIR, require


class R13MaskTests(unittest.TestCase):
    def test_slot_l1_mask_balances_slot2_and_slot3_beats_old_linf_solver(self):
        rng = np.random.default_rng(42)
        gradients = {s:rng.normal(size=(10,8192))*np.linspace(.15,1.,10)[:,None]
                     for s in range(12)}
        for g in gradients.values():
            g[3] *= 3.
        tolerance = np.full(10,.001)
        tolerance[2] = 1.2e-5
        # Span the real R12 DC weights so slot 2 is not hidden by the imaginary weight floor.
        scales = dict(zip(gradients,np.geomspace(5.6e-3,2e-4,len(gradients)),strict=True))
        old = build_jacobian_orthogonal_mask(
            gradients,gradients,1/tolerance,site_dc_scales=scales,
            imag_dc_weight=2.,abs_weight=1.,abs_tol_ref=.001)
        mask, result = build_slot_l1_orthogonal_mask(gradients,gradients,tolerance,scales)
        old_abs = sum(scales[s]*np.abs(g@old) for s,g in gradients.items())
        self.assertEqual(mask.sum(),0.)
        self.assertLess(result['dc_U_re'],.90*np.max(old_abs/tolerance))
        self.assertLess(result['dc_U_abs'],.90*old_abs.max())

    def test_deadzone_activation_hinge_silent_below_threshold_and_active_above(self):
        mask = np.tile((1.,-1.),4096)
        gradients = {1:np.zeros((10,8192))}
        tolerance = np.full(10,.001)
        scales = {1:2e-5}
        for strength in (.005,.25):
            act = {1:.5+strength*mask}
            out, stats = build_slot_l1_orthogonal_mask(
                gradients,(1,),tolerance,scales,activation_vectors=act,activation_weight=1.,
                init_mask=mask)
            if strength == .005:
                np.testing.assert_array_equal(out,mask)
                self.assertEqual(stats['initial_energy'],0.)
            else:
                self.assertGreater(stats['initial_energy'],0.)
                self.assertLessEqual(stats['max_activation_ratio'],.025)
            self.assertEqual(stats['dc_U_re'],0.)
            self.assertLessEqual(stats['final_energy'],stats['initial_energy'])

    def test_warm_start_from_c1_is_deterministic_and_monotone(self):
        rng = np.random.default_rng(15)
        rows = {1:rng.normal(size=(10,8192))}
        warm = np.tile((1.,1.,-1.,-1.),2048)
        def solve(sweeps):
            return build_slot_l1_orthogonal_mask(rows,(1,),np.ones(10),{1:1.},
                                                 init_mask=warm,sweeps=sweeps)
        _, one = solve(1)
        a, two = solve(2)
        b, repeated = solve(2)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(two,repeated)
        self.assertLessEqual(two['final_energy'],one['final_energy'])
        np.testing.assert_array_equal(warm,np.tile((1.,1.,-1.,-1.),2048))
        with self.assertRaises(TypeError):
            build_slot_l1_orthogonal_mask(rows,(1,),np.ones(10),{1:1.},spatial_noise=np.zeros(8192))

    def test_dual_group_l1_additive_unsigned_reduction(self):
        rng = np.random.default_rng(12)
        gradients = {s:rng.normal(size=(10,8192)) for s in (1,2)}
        tolerance = np.full(10,.001)
        tolerance[2] = 1e-5
        init = np.tile((1.,-1.),4096)
        before = sum(np.abs(g@init) for g in gradients.values())
        after = np.zeros(10)
        for site,g in gradients.items():
            mask,_ = build_slot_l1_orthogonal_mask(gradients,(site,),tolerance,{site:1.})
            after += np.abs(g@mask)
        self.assertLess(np.max(after/tolerance),np.max(before/tolerance))
        self.assertLess(after.max(),before.max())

    def test_slot_l1_multistep_avoids_overshoot_and_improves_dc_l1(self):
        gradient = np.zeros((10,8192))
        gradient[2,[0,1,3]] = [3.,-10.,6.]
        initial = np.tile((1.,-1.),4096)
        self.assertEqual(gradient[2]@initial,7.)
        # The steepest swap would cross the L1 minimum and increase its magnitude.
        self.assertEqual(gradient[2]@initial+2*(gradient[2,1]-gradient[2,0]),-19.)
        result,stats = build_slot_l1_orthogonal_mask(
            {1:gradient},(1,),np.ones(10),{1:1.},init_mask=initial,
            sweeps=1,block_size=1,max_refreshes_per_sweep=1)
        self.assertEqual((result[0],result[1]),(-1.,-1.))
        self.assertEqual(result.sum(),0.)
        self.assertEqual(stats['swaps_accepted'],1)
        self.assertEqual(stats['dc_U_re'],1.)
        self.assertEqual(stats['dc_U_abs'],1.)
        self.assertLess(stats['final_energy'],stats['initial_energy'])

    def test_r13b_normalized_real_gate_rejects_old_finalist_and_enforces_dc_58_wins(self):
        modes = ('P-Indep','P-Block-block','P-Block-stage')

        def metrics(trials, absolute=1., *, p95=None):
            return dict(J_real=trials,J=trials,p95_J_real=float(np.quantile(trials,.95)) if p95 is None else p95,
                        median_J_real=float(np.median(trials)),p95_J_imag=1.,median_J_imag=1.,
                        p95_real_by_slot=np.full(10,absolute),max_real=np.full(64,absolute),
                        p95_max_real=absolute,padding_within_tol=True,kappa_re_worst_median=1.)

        def summary(rows,bound=100.):
            return dict(modes=dict(zip(modes,rows,strict=True)),U_re=bound,U_abs=bound)

        c1 = summary([metrics(np.full(64,200.),p95=n) for n in (370.52,364.94,233.12)])
        previous = summary([metrics(np.full(64,60.),.1,p95=n) for n in (250.19,269.30,245.53)],10.)
        c1_dc = {mode:np.full(64,200.) for mode in modes}
        improved_dc = {mode:np.full(64,50.) for mode in modes}
        result = _r13b_stress_gate(c1,c1,previous,c1_dc,improved_dc,30.)
        self.assertFalse(result['passed'])
        for row in result['modes'].values():
            self.assertTrue(row['dc']['passed'])
            self.assertFalse(row['tail']['checks']['p95'])

        improved = summary([metrics(np.full(64,35.),.1) for _ in modes],10.)
        for wins in (57,58):
            with self.subTest(dc_real_wins=wins):
                # Tied draws fail strict paired wins while leaving both Q95s unchanged.
                old_dc = np.r_[np.full(wins,200.),np.zeros(64-wins)]
                new_dc = np.r_[np.full(wins,50.),np.zeros(64-wins)]
                result = _r13b_stress_gate(c1,c1,improved,{m:old_dc for m in modes},
                                           {m:new_dc for m in modes},30.)
                for row in result['modes'].values():
                    self.assertEqual(row['dc']['real_wins'],wins)
                    self.assertEqual(row['dc']['passed'],wins==58)
                self.assertEqual(result['passed'],wins==58)

        c1 = summary([metrics(np.r_[np.full(51,400.),np.full(13,150.)]),
                      metrics(np.full(64,100.)),metrics(np.r_[np.full(57,100.),np.full(7,180.)])])
        candidate = summary([metrics(np.r_[np.full(51,35.),np.full(13,151.)],.1),
                             metrics(np.full(64,55.),.1),metrics(np.full(64,35.),.1)],10.)
        result = _r13b_stress_gate(c1,c1,candidate,c1_dc,improved_dc,30.)
        indep,block,stage = (result['modes'][m]['tail'] for m in modes)
        self.assertEqual((indep['n_tail'],indep['w_tail']),(64,51))
        self.assertFalse(indep['checks']['tail_or_median'])
        self.assertEqual(block['n_tail'],0)
        self.assertFalse(block['use_tail'])
        self.assertFalse(block['checks']['tail_or_median'])
        self.assertEqual(stage['n_tail'],7)
        self.assertFalse(stage['use_tail'])
        self.assertTrue(stage['checks']['tail_or_median'])

        c1['modes'][modes[2]] = metrics(np.r_[np.full(56,100.),np.full(8,180.)])
        candidate['modes'][modes[2]] = metrics(np.r_[np.full(62,35.),np.full(2,181.)],.1)
        stage = _r13b_stress_gate(c1,c1,candidate,c1_dc,improved_dc,30.)['modes'][modes[2]]['tail']
        self.assertEqual((stage['n_tail'],stage['w_tail']),(8,6))
        self.assertTrue(stage['use_tail'])
        self.assertFalse(stage['checks']['tail_or_median'])

    def test_step0d_gate_matrix_and_joint_same_mask_rule(self):
        thresholds = dict(U_re_limit=8.,U_abs_limit=1.7)
        def row(label,family,re,absolute):
            return dict(label=label,family=family,U_re=re,U_abs=absolute)
        for single,dual,status in ((True,True,'PASS_BOTH'),(True,False,'PASS_SINGLE_ONLY'),
                                   (False,True,'PASS_DUAL_ONLY'),(False,False,'S1-DIAG-INF')):
            rows = [row('d2_shared_l1_cold_act0','shared_l1',7. if single else 9.,1.4),
                    row('d2_dual_l1_warm_act1','dual_group_l1',7.,1.4 if dual else 2.)]
            result = _r13_step0d_gate(rows,thresholds)
            self.assertEqual(result['status'],status)
            self.assertEqual(result['proceed_to_cpu2'],single or dual)
        rows = [row('d2_shared_l1_cold_act0','shared_l1',7.,2.),
                row('d2_shared_l1_cold_act1','shared_l1',9.,1.4),
                row('d1_frozen_c1','',0.,0.),row('D4','shared_l1',0.,0.)]
        self.assertFalse(_r13_step0d_gate(rows,thresholds)['passing_candidates'])
        self.assertEqual(_r13_step0d_gate(rows,thresholds,timed_out=True)['status'],'S1-DIAG-TIMEOUT')

    def test_r13_candidate_pool_respects_12_limit_and_emits_min_gap_on_s1_cpu(self):
        sites = sum(_REAL_MASK_BLOCKS,())
        def selected(n):
            return set(sites[:n])
        problem = SimpleNamespace(
            sites=sites,reference=np.zeros(10),prior=np.ones((62,1),dtype=np.complex128),
            gradients=np.zeros((62,10,1)),tolerance=np.ones(10),dc=np.zeros(62),
            c1_sites=selected(52),c1_mask=None,fixed=lambda *a:{},
            signs=lambda candidate:1., selections=lambda:{f'S_{n}':selected(n) for n in (44,48,52)},
            solve=lambda label,family,selected,**_:dict(label=label,family=family,sites=sorted(selected),
                                                        solver_stats={}),
            d3=lambda _:dict(padding_max_real=0.,padding_max_imag=0.))
        mode = dict(p95_J_real=1.,p95_max_real=1.,p95_J_imag=1.,p95_real_by_slot=np.ones(10),
                    J_real=np.ones(64),max_real=np.ones(64),J=np.ones(64),median_J_imag=1.,
                    padding_within_tol=True,median_J_real=1.,kappa_re_worst_median=1.)
        modes = {m:mode for m in ('P-Indep','P-Block-block','P-Block-stage')}
        with patch('arranger.export.poseidon_gpu_search._R13MaskProblem',return_value=problem), patch(
                'arranger.export.poseidon_gpu_search.run_plaintext_dual_stress_mc',
                return_value=dict(U_re=1.,U_abs=1.,modes=modes)):
            result = plan_real_residual_v3_candidate(None,None,None,None,None,None,None,None,None)
        self.assertEqual(result['status'],'S1-CPU')
        self.assertEqual(len(result['pool']),12)
        self.assertLessEqual(len(result['finalists']),2)
        self.assertAlmostEqual(result['min_gap_summary']['min_U_abs_gap'],.55)
        self.assertEqual(len(result['min_gap_summary']['by_mode']),3)

    def test_d3_exact_decomposition_synthetic(self):
        d = np.broadcast_to(np.array([[.06],[-.04]]),(2,10))
        z = np.broadcast_to(np.array([[-.025],[-.01]]),(2,10))
        expected = np.full((2,10),.02)
        result = _r13_decompose(d,z,np.array([True,False]),expected,np.ones(10),(1,2),
                                padding_verified=True)
        row = result['by_slot'][0]
        self.assertAlmostEqual(row['same_site_overlap_l1'],.05)
        self.assertAlmostEqual(row['r12_combined_l1'],.085)
        self.assertLessEqual(result['max_site_reconstruction_err'],1e-15)
        self.assertLessEqual(result['max_slot_reconstruction_err'],1e-12)


_R12 = Path(os.environ.get('PT_R12_R13_EVIDENCE',RESULTS_DIR/'r12-r13'))
_R11 = Path(os.environ.get('PT_R11B_FROZEN_EVIDENCE',RESULTS_DIR/'r11b-step5'))


class R13FrozenEvidenceTests(unittest.TestCase):
    @require(_R12/'cache/r12_plaintext_cache.npz',_R12/'r12/cpu2/cpu2-report.json',
             _R12/'r12/cpu2/plain-base/compiled/agent_boot_audit.json',
             _R11/'frozen-C1.json',_R11/'frozen-validation/fixture.json')
    def test_d3_exact_decomposition_and_greedy52_repro(self):
        def load(path):
            return json.loads(path.read_text())
        rows = load(_R12/'r12/cpu2/plain-base/compiled/agent_boot_audit.json')['boots']
        sites = [row['agent_node'] for row in rows]
        best = next(row for row in load(_R12/'r12/cpu2/cpu2-report.json')['pool']
                    if row['label']=='greedy_52' and row['activation_weight']==0.)
        old = load(_R11/'frozen-C1.json')
        ref, = load(_R11/'frozen-validation/fixture.json')['expected_outputs']
        tolerance = 1e-5+1e-4*np.abs(np.asarray(ref['values'][:10]))
        with np.load(_R12/'cache/r12_plaintext_cache.npz',allow_pickle=False) as cache:
            grads = {s:cache[f'gradient_{s}'] for s in sites}
            activation = {s:cache[f'activation_{s}'] for s in sites}
        peaks = [np.max(np.abs(activation[s])) for s in sites]
        dc = real_residual_dc_v2(peaks,[np.mean(activation[s]) for s in sites])
        spatial = real_residual_prior(peaks,dc_scales=dc).real-dc[:,None]
        gradient = np.stack(list(grads.values()))
        expected = np.sqrt(2/np.pi)*5e-6*np.linalg.norm(gradient,axis=2)

        def replay(selected,mask):
            active = np.isin(sites,selected)
            signs = np.ones((62,8192))
            signs[active] = mask
            d = np.einsum('sij,sj->si',gradient,dc[:,None]*signs,optimize=True)
            z = np.einsum('sij,sj->si',gradient,spatial*signs,optimize=True)
            return _r13_decompose(d,z,active,expected,tolerance,sites,padding_verified=True)['by_slot'][2]

        m = build_jacobian_orthogonal_mask(
            grads,best['sites'],1/tolerance,site_dc_scales=dict(zip(sites,dc,strict=True)),
            imag_dc_weight=2.,abs_weight=1.,abs_tol_ref=float(np.median(tolerance)),
            activation_vectors=activation)
        result, previous = replay(best['sites'],m),replay(old['sites'],old['mask'])
        for key,expected in (('r12_combined_norm',871.7644),('triangle_sum_norm',1144.4861),
                             ('same_site_overlap_norm',272.7217)):
            self.assertAlmostEqual(result[key],expected,delta=1e-3)
        self.assertNotEqual(result['spatial_fixed_l1'],previous['spatial_fixed_l1'])
        self.assertEqual(result['spatial_expected_l1'],previous['spatial_expected_l1'])

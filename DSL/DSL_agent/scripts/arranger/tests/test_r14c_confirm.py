"""R14c confirmation cohort and independent acceptance criteria."""

from collections import Counter
from copy import deepcopy
import unittest

import numpy as np

from arranger.export.poseidon_gpu_fixture import (
    classify_standard_run,
    select_confirm_cifar_indices,
    summarize_confirm_validation,
)


def confirmation_fixture():
    refs = [dict(index=8000+i,label=i%10,pred_ref=i%10,margin_ref=.3,is_anchor=i<10)
            for i in range(50)]

    def runs(cohort, relative, imaginary):
        return [dict(index=ref['index'],pred_ckks=ref['pred_ref'],passed=False,
                     runner_exit=1,stage='complete',decoded_complete=True,native_boot_calls=62,
                     gpu_before=dict(memory_free_mib=60000,utilization_percent=0),
                     gpu_after=dict(memory_free_mib=60002),rel_range_max_real=relative,
                     rel_l2_real=1.5*relative,max_abs_real=10*relative,max_abs_imag=imaginary,
                     padding_max_real=1.e-6,padding_max_imag=1.e-8,legacy_J_real=3.,
                     legacy_J_imag=imaginary/1.e-5,legacy_J=imaginary/1.e-5,
                     online_seconds=12.8,runtime_plan_seconds=14.,cold_seconds=103.)
                for ref in cohort]

    return refs,runs(refs,1.e-4,1.98e-3),runs(refs[:10],3.e-3,2.e-3),runs(refs[:10],7.e-4,1.8e-3)


class R14cConfirmTests(unittest.TestCase):
    def test_confirm50_and_anchor10_selection_is_balanced_and_disjoint_from_heldout_report(self):
        labels = np.random.default_rng(1100).permutation(np.repeat(np.arange(10),100))
        cohort = select_confirm_cifar_indices(labels)
        self.assertEqual(cohort,select_confirm_cifar_indices(labels.tolist()))
        self.assertEqual(cohort['confirm'],sorted(8000+int(i) for label in range(10)
                                                 for i in np.flatnonzero(labels==label)[:5]))
        self.assertEqual(cohort['anchor'],sorted(8000+int(np.flatnonzero(labels==label)[0]) for label in range(10)))
        self.assertLess(set(cohort['anchor']),set(cohort['confirm']))
        self.assertEqual(Counter(labels[np.asarray(cohort['confirm'])-8000]),dict.fromkeys(range(10),5))
        self.assertEqual(Counter(labels[np.asarray(cohort['anchor'])-8000]),dict.fromkeys(range(10),1))
        self.assertTrue(all(8000<=index<9000 for index in cohort['confirm']))
        self.assertEqual(len(select_confirm_cifar_indices(labels,per_class=3,anchor_per_class=2)['anchor']),20)
        for invalid,params in ((labels[:-1],{}),(np.zeros(1000),{}),(labels,dict(anchor_per_class=0)),
                               (labels,dict(per_class=2,anchor_per_class=3)),(labels,dict(per_class=2.5))):
            with self.assertRaises(ValueError):
                select_confirm_cifar_indices(invalid,**params)

    def test_confirm_validation_uses_bounded_imag_guard_and_rejects_explosion(self):
        refs,c3,base,c1 = confirmation_fixture()
        c3[0]['max_abs_imag'] = 1.6e-3
        result = summarize_confirm_validation(refs,c3,base,c1)
        self.assertEqual(result['confirm_tier2_verdict'],'CONFIRM_TIER2_PASS')
        self.assertEqual(len(result['confirm_tier2_checks']),14)
        self.assertFalse(result['original_tolerance_passed'])
        self.assertEqual(result['original_tolerance_passed_images'],0)
        self.assertEqual(result['security_admission'],'NOT_MET (diagnostic_profile)')
        self.assertAlmostEqual(result['confirm50']['max_abs_imag']['median'],1.10*1.8e-3)
        self.assertAlmostEqual(result['imag_median_limit'],3.5e-3)
        pair = result['anchor10']['imag_anchor_diagnostics']['C1']
        differences = np.array([-2.e-4]+[1.8e-4]*9)
        self.assertEqual(pair['wins'],1)
        self.assertAlmostEqual(pair['mean_diff'],float(differences.mean()))
        self.assertAlmostEqual(pair['std_diff'],float(differences.std(ddof=1)))
        self.assertAlmostEqual(pair['t_statistic'],float(differences.mean()/differences.std(ddof=1)*np.sqrt(10)))

        for key,field,value,positions in (
            ('imag_median','max_abs_imag',.0036,range(50)),
            ('imag_p95','max_abs_imag',.011,range(46,50)),
            ('range_p95','rel_range_max_real',.003,range(46,50)),
            ('range_max','rel_range_max_real',.0051,[49]),
            ('l2_p95','rel_l2_real',.003,range(46,50)),
            ('l2_max','rel_l2_real',.0051,[49]),
            ('padding','padding_max_imag',1.e-5,[49]),
            ('anchor_vs_base','rel_range_max_real',.00076,range(10)),
            ('anchor_vs_c1','rel_range_max_real',.00036,range(10)),
            ('anchor_online','online_seconds',13.2,range(10)),
        ):
            with self.subTest(check=key):
                rejected = deepcopy(c3)
                for position in positions:
                    rejected[position][field] = value
                result = summarize_confirm_validation(refs,rejected,base,c1)
                self.assertEqual(result['confirm_tier2_verdict'],'CONFIRM_TIER2_FAIL')
                self.assertFalse(result['confirm_tier2_checks'][key])

        wrong = deepcopy(c3)
        wrong[0]['pred_ckks'],wrong[1]['pred_ckks'] = 1,0
        result = summarize_confirm_validation(refs,wrong,base,c1)
        self.assertEqual(result['confirm50']['argmax_match'],48)
        self.assertEqual(result['confirm50']['correct_ckks'],result['confirm50']['correct_ref']-2)
        self.assertFalse(result['confirm_tier2_checks']['argmax'])
        self.assertFalse(result['confirm_tier2_checks']['accuracy'])
        self.assertEqual(result['confirm50']['disagreed_indices'],[8000,8001])
        self.assertEqual(set(result['confirm50']['disagreements'][0]),
                         {'index','label','pred_ref','pred_ckks','margin_ref','max_abs_real'})

    def test_confirm_validation_rejects_unclean_runs_or_wrong_split_indices(self):
        refs,c3,base,c1 = confirmation_fixture()
        self.assertEqual(classify_standard_run(c3[0]),
                         dict(execution_completed=True,original_tolerance_passed=False,clean=True,needs_retry=False))
        summarize_confirm_validation(refs,c3,base,c1)
        for invalid in (7999,9000):
            with self.subTest(index=invalid),self.assertRaises(ValueError):
                summarize_confirm_validation([dict(refs[0],index=invalid),*refs[1:]],c3,base,c1)
        for invalid in (
            [dict(c3[0],decoded_complete=False),*c3[1:]],
            [dict(c3[0],gpu_after=dict(memory_free_mib=59400)),*c3[1:]],
        ):
            with self.assertRaises(ValueError):
                summarize_confirm_validation(refs,invalid,base,c1)
        for index in (8999,8010):
            with self.subTest(anchor=index),self.assertRaises(ValueError):
                summarize_confirm_validation(refs,c3,[dict(base[0],index=index),*base[1:]],c1)
        moved = [dict(base[0],index=8010),*base[1:]]
        with self.assertRaises(ValueError):
            summarize_confirm_validation(refs,c3,moved,moved)

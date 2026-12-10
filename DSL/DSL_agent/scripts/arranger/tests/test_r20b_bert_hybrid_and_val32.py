"""R20b split, fixture and independent performance-gate tests."""

import unittest

import numpy as np

from arranger.experiments import r20b_bert_hybrid_and_resnet20_val32_eval as r20b


def _bert_model(keys):
    runs = {
        tag: dict(rel_l2_real_all_tokens=8e-4, padding_max_real=0.0, padding_max_imag=5e-7,
                  online_execution_ms=3300, key_generation_ms=89000, allocated_peak_bytes=49 * 2**30,
                  native_boot_instructions=58, rotation_keys=keys, original_tolerance_passed=False)
        for tag in r20b.BERT_TAGS
    }
    return dict(runs=runs, summary=r20b.summarize_bert(runs))


class R20bTests(unittest.TestCase):
    def test_t1_heldout_split_guard_rejects_report_and_confirm(self):
        shard = 'test-09000.records'
        r20b.validate_val32_selection(shard, range(9000, 9032))
        for index in (0, 7999, 8000, 8999, 10000):
            with self.subTest(index=index), self.assertRaises(ValueError):
                r20b.validate_val32_selection(shard, [index, *range(9001, 9032)])
        for path, indices in (('test-08000.records', r20b.VAL_INDICES), (shard, range(9032, 9064))):
            with self.subTest(path=path, indices=indices), self.assertRaises(ValueError):
                r20b.validate_val32_selection(path, indices)

    def test_t2_val32_fixture_schema_and_aggregation(self):
        fixture = r20b.build_fixture(np.zeros(2), np.ones(2))
        self.assertEqual(fixture, dict(format_version=1, tolerances=dict(atol=1e-5, rtol=1e-4),
                                       inputs=[dict(name='input_0', values=[0., 0.])],
                                       expected_outputs=[dict(name='output_0', values=[1., 1.])]))
        runs = {}
        for i, tag in enumerate(r20b.VAL_TAGS):
            runs[tag] = dict(
                ciphertext_predicted_class=int(i == 31), label=0, approx_predicted_class=0,
                exact_predicted_class=int(i == 31), shared_init_ms=160000, shared_setup_ms=200000,
                online_execution_ms=10000 if i == 0 else 3000 + i, boot_median_ms=50,
                encode_submission_ms=135000, key_generation_ms=45000, allocated_peak_bytes=2**35,
                rel_L2=i*1e-5, logits_rel_L2=i*2e-5, max_abs_real=1e-3,
                max_abs_imag=1e-6, J_real=2, J_imag=.1, logits_max_abs_real=1e-3,
                original_tolerance_passed=i < 7, native_boot_instructions=25, rotation_keys=77)
        summary = r20b.summarize_val32(runs, 320, 38000)
        self.assertEqual(summary['ciphertext_top1_accuracy'], 31/32)
        self.assertEqual(summary['approx_plaintext_agreement'], 31)
        self.assertEqual(summary['exact_plaintext_agreement'], 32)
        self.assertEqual(summary['approx_plaintext_top1_correct'], 32)
        self.assertEqual(summary['exact_plaintext_top1_correct'], 31)
        self.assertEqual(summary['original_tolerance_passed'], 7)
        self.assertEqual(summary['cold_online_ms'], 10000)
        self.assertEqual(summary['steady_online_ms'], dict(median=3016., p95=3029.5, max=3031.))
        self.assertEqual(summary['amortized_wall_per_image_s'], 10)
        for field, multiplier in (('rel_L2', 1), ('logits_rel_L2', 2)):
            for stat, value in (('median', 15.5), ('p95', 29.45), ('max', 31)):
                self.assertAlmostEqual(summary[field][stat], value*multiplier*1e-5)
        models = {r20b.BERT_HYBRID2: _bert_model(81), r20b.BERT_DIRECT: _bert_model(177),
                  r20b.RESNET_VAL32: dict(runs=runs, summary=summary)}
        self.assertEqual(r20b.stage_verdict(models), 'R20B_FULL_PASS')
        summary['steady_online_ms']['median'] = 3450.01
        self.assertEqual(r20b.stage_verdict(models), 'R20B_A800_COMPLETE_PARTIAL')
        self.assertEqual(summary['formal_security'], 'NOT_MET')
        runs['val_31']['shared_setup_ms'] += 1
        with self.assertRaises(ValueError):
            r20b.summarize_val32(runs, 320, 38000)

    def test_t3_bert_hybrid2_and_direct_gate_logic(self):
        for arm, rotates, keys, limit in ((r20b.BERT_HYBRID2, 1210, 81, 3550),
                                          (r20b.BERT_DIRECT, 986, 177, 3400)):
            with self.subTest(arm=arm):
                case = dict(frozen_boot_contract=True, boots=58, ops=dict(rescalec=409, rotatec=rotates),
                            rotation_summary=dict(distinct_offsets=keys, rotation_min_uses=2),
                            alap=dict(avg_rotate_level_after=17.5, avg_rotate_level_before=20.0),
                            samples={tag: dict(max_math_error=1e-12, sites_over_0p90=0, max_boot_peak=.324)
                                     for tag in r20b.BERT_TAGS})
                self.assertTrue(all(r20b.mac_gate(arm, case).values()))
                case['ops']['rotatec'] += 1
                self.assertFalse(r20b.mac_gate(arm, case)['rotations'])

                model = _bert_model(keys)
                self.assertTrue(all(r20b.performance_gate(arm, model).values()))
                model['summary']['online_execution_ms']['median'] = limit + .01
                self.assertFalse(r20b.performance_gate(arm, model)['online'])
                for field, value in (('padding_max_imag', 1.1e-6), ('rel_l2_real_all_tokens', 1.1e-3)):
                    with self.subTest(field=field):
                        sample = _bert_model(keys)
                        for tag in r20b.BERT_TAGS[1:]:
                            sample['runs'][tag][field] = value
                        sample['summary'] = r20b.summarize_bert(sample['runs'])
                        self.assertFalse(r20b.performance_gate(arm, sample)['tier2'])
                model = _bert_model(keys)
                field, check = (('key_generation_ms', 'key_generation') if keys == 81
                                else ('allocated_peak_bytes', 'memory'))
                model['summary'][field] = 90000.01 if keys == 81 else 50 * 2**30 + 1
                self.assertFalse(r20b.performance_gate(arm, model)[check])


if __name__ == '__main__':
    unittest.main()

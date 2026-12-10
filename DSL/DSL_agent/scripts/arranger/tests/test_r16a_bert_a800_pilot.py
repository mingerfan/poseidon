from copy import deepcopy
import gzip
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.experiments import r16a_a800_bert_pilot as pilot
from arranger.export import poseidon_gpu_boot
from arranger.export.poseidon_gpu_fixture import classify_standard_run


class BertA800PilotTests(unittest.TestCase):
    def test_t1_all_slots_and_token_metrics(self):
        ref = np.zeros((40,8192))
        ref[:,0] = 1
        real, imag = ref.copy(), np.zeros_like(ref)
        real[0,1], real[39,1], real[10,128] = 2e-5, 5e-5, 4e-5
        imag[1,3], imag[2,129] = -3e-5, -8e-5
        fixture = {'expected_outputs':[dict(name=f'output_{i}',values=row) for i,row in enumerate(ref)]}
        decoded = {'outputs':[dict(name=f'output_{i}',real=r,imaginary=j)
                              for i,(r,j) in enumerate(zip(real,imag,strict=True))]}
        metrics, errors = pilot.evaluate_bert_decoded_outputs(fixture,decoded,2)
        self.assertAlmostEqual(metrics['rel_l2_real_active_tokens'],2e-5/math.sqrt(2))
        self.assertAlmostEqual(metrics['rel_l2_real_all_tokens'],math.hypot(2e-5,5e-5)/math.sqrt(40))
        for key, expected in dict(max_abs_real_active_tokens=2e-5,max_abs_real_all_slots=5e-5,
                max_abs_imag_active_tokens=3e-5,max_abs_imag_all_slots=8e-5,
                padding_max_real=4e-5,padding_max_imag=8e-5,J_real=5.,J_imag=8.,J=8.).items():
            self.assertAlmostEqual(metrics[key],expected)
        self.assertEqual((metrics['bad_real'],metrics['bad_imaginary'],metrics['bad_slots']),(3,2,5))
        self.assertEqual(metrics['dominant_component'],'imag')
        worst = metrics['worst_normalized_slot']
        self.assertEqual((worst['output'],worst['slot'],worst['component'],worst['is_padding_slot']),
                         ('output_2',129,'imag',True))
        self.assertEqual(len(errors['tokens']),40)
        self.assertEqual(len(errors['worst_slots']),50)
        self.assertEqual(errors['tokens'][10]['max_real_padding'],4e-5)
        self.assertEqual(errors['tokens'][39]['max_real_valid'],5e-5)
        self.assertEqual(errors['tokens'][1]['max_imag_valid'],3e-5)
        self.assertEqual(errors['worst_slots'][0],worst)

    def test_t2_native_edges_and_output_contract(self):
        mlir = []
        earth, audited, values = [], [], []
        for node,k in ((1,0),(2,3)):
            value = f'%b{node}'
            mlir.append(f'{value} = "ckks.bootstrapc"(%arg0) {{runtime.value_id = {node} : i64, '
                        f'runtime.scale_log2 = 45.0 : f64}} : (tensor<1x!ckks.poly<2 * 40 * 6>>) '
                        f'-> tensor<1x!ckks.poly<2 * 45 * 22>> loc("poseidon_agent_boot_{node}")')
            for step in range(k):
                next_value = f'%r{node}{step}'
                mlir.append(f'{next_value} = "ckks.addcc"({value}, {value})')
                value = next_value
            mlir.append(f'%c{node} = "ckks.mulcp"({value}, %p)')
            earth.append(dict(agent_node=node,emitter_input_level=6,earth_input='%arg0',atten_k=k))
            audited.append(dict(agent_node=node,output_id=node,input_level=6,input_scale_log2=40.,ordinal=node))
            values.append(dict(id=node,level=22,scale_log2=45.))
        outputs = list(range(10,50))
        values.extend(dict(id=key,level=4,scale_log2=40.) for key in outputs)
        plan = dict(values=values,final_outputs=outputs)
        text = '\n'.join(mlir)+'\n'
        with TemporaryDirectory() as temp, patch.dict(sys.modules,{'poseidon_gpu_boot':poseidon_gpu_boot}):
            root = Path(temp)
            source, compiled = root/'source.mlir.gz',root/'compiled.mlir'
            with gzip.open(source,'wt') as stream:
                stream.write(text)
            original = pilot.r15b.graph(source)
            compiled.write_text(text)
            actual = pilot.r15b.graph(compiled)
            summary = pilot.verify_native_edges(original,actual,plan,earth,audited,expected_boots=2)
            self.assertEqual([x['atten_k'] for x in summary['boots']],[0,3])
            self.assertEqual(summary['output_scales'],[40.]*40)
            for change in ('edges','level','input_scale','boot_output_scale','output_scale','doubling'):
                with self.subTest(change=change):
                    p, rows, lowered = deepcopy(plan),deepcopy(audited),text
                    if change == 'edges':
                        lowered = text.replace('"ckks.mulcp"(%b1','"ckks.addcp"(%b1')
                    elif change == 'level':
                        rows[0]['input_level'] = 3
                    elif change == 'input_scale':
                        rows[0]['input_scale_log2'] = 40.01
                    elif change == 'boot_output_scale':
                        p['values'][0]['scale_log2'] = 44.
                    elif change == 'output_scale':
                        p['values'][-1]['scale_log2'] = 39.
                    elif change == 'doubling':
                        lowered = text.replace('"ckks.addcc"(%r21, %r21)','"ckks.addcc"(%r21, %r20)')
                    compiled.write_text(lowered)
                    with self.assertRaises(ValueError):
                        pilot.verify_native_edges(original,pilot.r15b.graph(compiled),p,earth,rows,expected_boots=2)

    def test_t3_sample_ranges_and_length_buckets(self):
        cal, held = [2,3,4,5,6,7],[1000,1001,1002,1003]
        cal_mask = np.arange(40) < np.array([8,9,14,16,30,32])[:,None]
        held_mask = np.arange(40) < np.array([10,24,25,30])[:,None]
        samples = [f'train:{i}' for i in range(1004)]
        rows = pilot.select_bert_pilot_samples(cal,cal_mask,held,held_mask,samples)
        self.assertEqual([row['index'] for row in rows.values()],[2,1000,1001,1002])
        self.assertEqual([row['tokens'] for row in rows.values()],[8,10,24,25])
        self.assertEqual(len({row['sample_id'] for row in rows.values()}),4)
        for index in (999,2000,3000):
            with self.subTest(index=index),self.assertRaises(ValueError):
                pilot.select_bert_pilot_samples(cal,cal_mask,[index,*held[1:]],held_mask,samples)
        samples[1000] = samples[2]
        with self.assertRaisesRegex(ValueError,'distinct'):
            pilot.select_bert_pilot_samples(cal,cal_mask,held,held_mask,samples)

    def test_t4_clean_failure_and_four_columns(self):
        row = dict.fromkeys((*pilot.REAL_FIELDS,*pilot.TIMINGS),0.)
        row.update(online_seconds=1.,runtime_plan_seconds=1.,cold_seconds=2.,
                   stage='complete',runner_exit=1,decoded_complete=True,native_boot_calls=1400,
                   gpu_before={'memory_free_mib':80000,'utilization_percent':0},
                   gpu_after={'memory_free_mib':80000},original_tolerance_passed=False,
                   J_real=1.,J_imag=2.,dominant_component='imag',imag_to_real_J_ratio=2.,
                   max_abs_imag_active_tokens=2e-5,max_abs_imag_all_slots=2e-5,
                   worst_normalized_slot={'is_padding_slot':False},peak_diagnostics={'sites_over_0p90':0})
        status = pilot.cleanliness(row,classify_standard_run)
        self.assertTrue(status['clean'])
        self.assertFalse(status['needs_retry'])
        self.assertFalse(status['original_tolerance_passed'])
        rows = [dict(row,tag=tag) for tag in pilot.TAGS]
        summary = pilot.summarize_runs(rows)
        self.assertTrue(summary['tier2_reference']['passed'])
        self.assertEqual(len(summary['imag_and_dominance']),4)
        self.assertEqual(summary['legacy_tolerance']['verdict'],'FAIL')
        self.assertEqual(summary['legacy_tolerance']['heldout_tested'],3)
        self.assertEqual(summary['security_admission'],'NOT_MET')
        self.assertIsNone(pilot.summarize_runs(rows[:1])['tier2_reference']['passed'])
        for elapsed, peak, code in ((1801,100,'S0-RUNTIME-BUDGET'),(200,31745,'S0-VRAM-EXCEEDED')):
            with self.subTest(code=code),self.assertRaises(pilot.PilotStop) as caught:
                pilot.enforce_run_limits(elapsed,peak)
            self.assertEqual(caught.exception.code,code)


if __name__ == '__main__':
    unittest.main()

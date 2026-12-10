"""Directed tests for exact MLP slices, template binding, and encrypted scoring."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r23b_qwen2_0p5b_layer0_mlp_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
from arranger.transformer_tensor import run
from test_r19f_xavg_int_atten import bind_runtime_plan


def _synthetic():
    def array(shape, phase):
        return np.sin(np.arange(np.prod(shape)).reshape(shape)*.34+phase)*.07
    bindings = dict(zip((ev.NORM,*ev.FULL_KEYS),
        (1+array((16,),.2),array((64,16),.7),array((64,16),1.3),array((16,64),2.1)),strict=True))
    data = dict(hidden=.16+array((2,4,16),.31))
    return bindings,data


class R23bTests(unittest.TestCase):
    def test_t1_exact_shards_and_weight_shapes(self):
        weights, inputs = _synthetic()
        shard = ev._program((.005,.12),(-2.,2.),length=4,hidden=16)
        full = ev._program((.005,.12),(-2.,2.),full=True,length=4,hidden=16)
        table = frozen_table(shard)
        self.assertEqual(table,frozen_table(full))
        pieces = list(ev.split_weights(weights,hidden=16,shard_width=8))
        self.assertEqual(len(pieces),8)
        for i,p in enumerate(pieces):
            cut = slice(8*i,8*(i+1))
            np.testing.assert_array_equal(p[ev.SHARD_KEYS[0]],weights[ev.FULL_KEYS[0]][cut])
            np.testing.assert_array_equal(p[ev.SHARD_KEYS[1]],weights[ev.FULL_KEYS[1]][cut])
            np.testing.assert_array_equal(p[ev.SHARD_KEYS[2]],weights[ev.FULL_KEYS[2]][:,cut])
        for kw in (dict(act_mode='exact'),dict(point_evaluator=_table_evaluator(table))):
            residual = inputs['hidden']
            target = run(full,weights,inputs,**kw)
            increment = np.sum([run(shard,w,inputs,**kw) for w in pieces],axis=0)
            np.testing.assert_allclose(increment,target-residual,atol=1e-12,rtol=0)
            np.testing.assert_allclose(increment+residual,target,atol=1e-12,rtol=0)
        for wrong in (weights[ev.FULL_KEYS[0]][:-1], np.full((64,16),np.inf)):
            bad = dict(weights)
            bad[ev.FULL_KEYS[0]] = wrong
            with self.assertRaisesRegex(ValueError,'Invalid weight'):
                list(ev.split_weights(bad,hidden=16,shard_width=8))

    def test_t2_rebind_hybrid_template_without_compiler(self):
        weights,inputs = _synthetic()
        pieces = list(ev.split_weights(weights,hidden=16,shard_width=8))
        program = parse(print_program(ev._program((.005,.12),(-2.,2.5),length=4,hidden=16)))
        profile = PoseidonGpuProfile('s2c_q50p25')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = repack_program(print_program(program),pieces[0],frozen_table(program),root/'export',
                                     scale_mode='s2c_q50p25',token_layout='multi_token',
                                     boot_atten_mode='xavg_sens',boot_range_cap=.36,
                                     calibration_inputs={k:v[:1] for k,v in inputs.items()})
            original, = (package.parent/'weights').glob('*.npz')
            changed = root/'second.npz'
            np.savez(changed,**pieces[1])
            source = capture_package_template(package,original,**ev.TEMPLATE)
            other = capture_package_template(package,changed,**ev.TEMPLATE)
            signature = source['structure_signature']
            self.assertEqual(signature,other['structure_signature'])
            left,right = (source['encode_payloads'],other['encode_payloads'])
            expected = sum(bool(np.any(a != b)) for a,b in zip(left,right,strict=True))
            self.assertGreater(expected,0)
            self.assertEqual(ev._changed_payloads(left,right),expected)

            trace = root/'trace'
            command = [sys.executable,'-B',str(package/'trace_model.py'),'--weights',str(original),
                       '--output-dir',str(trace),'--s2c-lazy-rescale','--s2c-alap-levels','--rotation-policy',
                       'hybrid','--rotation-min-uses','8']
            subprocess.run(command,check=True,capture_output=True,text=True)
            raw = bind_runtime_plan(trace/'trace_model.mlir.gz',root/'lowered.mlir',profile)
            compiled = root/'test.runtime-plan.json'
            ev.write(compiled,raw)
            rebound = rebind_compiled_template(compiled,signature,package,changed,root/'rebound',audit=True,
                                               **ev.TEMPLATE)
            self.assertTrue((rebound['bundle_dir']/'data.bin').is_file())
            report = ev.read(root/'rebound/runtime-plan-only-audit.json')
            self.assertEqual(rebound['encode_count'],len(left))
            self.assertEqual(rebound['boot_count'],len(source['earth_boots']))
            self.assertEqual(rebound['boot_count'],report['boot_count'])
            with self.assertRaisesRegex(ValueError,'structure differs'):
                rebind_compiled_template(compiled,'invalid',package,changed,root/'rejected',audit=True,
                                         **ev.TEMPLATE)
            self.assertFalse((root/'rejected').exists())

    def test_t3_reconstruction_and_stage_verdict(self):
        from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import VALID_SLOTS, OUTPUT_NAMES

        shape = (ev.LENGTH,ev.WIDTH)
        residual = np.cos(np.arange(np.prod(shape)).reshape(shape)*.03)*.31+.8
        delta = np.sin(np.arange(np.prod(shape)).reshape(shape)*.01)*.01+.2
        reference = residual+delta
        packed = ev._packed(delta/8)
        real,imag = packed.copy(),np.zeros_like(packed)
        real[~VALID_SLOTS] = 1e-7
        imag[~VALID_SLOTS] = 2e-7
        decoded = dict(slots_per_output=ev.SLOTS,outputs=[
            dict(name=n,real=r,imaginary=j) for n,r,j in zip(OUTPUT_NAMES,real,imag,strict=True)])
        metrics = ev.reconstruct_full([decoded]*8,residual,reference,reference,
                                      dict(tokens=4,active_tokens=[0,1,2,3]))
        for kind in ('y_full','d_full'):
            self.assertAlmostEqual(metrics[kind]['all_l2_vs_exact'],0.0)
            self.assertAlmostEqual(metrics[kind]['active_cosine_vs_approx'],1.0)
            self.assertAlmostEqual(metrics[kind]['padding_max_real'],8e-7)
            self.assertAlmostEqual(metrics[kind]['padding_max_imag'],16e-7)
        with self.assertRaisesRegex(ValueError,'eight shards'):
            ev.reconstruct_full([decoded]*7,residual,reference,reference,dict(tokens=1,active_tokens=[0]))
        arms = {}
        for arm in ev.ARMS:
            hybrid = arm == ev.ARM_HYBRID8
            arms[arm] = {}
            for s in range(8 if hybrid else 1):
                comp = dict(boot_count=6,encode_count=3135,hecate_opt_invocations=int(s == 0),
                            bundle_id=f'{arm}/{s}',structure_signature='signature',boot_contract_match=True,
                            changed_blobs=3000,total_compile_and_audit_s=28.,rebind_and_audit_wall_s=5.)
                row = dict(metrics['d_full'],native_boot_instructions=6,host_boot_instructions=0,
                           secret_key_assisted_refresh=False,boot_trace_passed=True,rotation_keys=22 if hybrid else 73,
                           key_generation_ms=150. if hybrid else 210.,online_execution_ms=2100. if hybrid else 1900.,
                           allocated_peak_bytes=(40 if hybrid else 45)*2**30,shared_init_ms=500.,shared_setup_ms=1000.,
                           original_tolerance_passed=False)
                arms[arm][f'shard_{s}'] = dict(compilation=comp,runs={tag:dict(row) for tag in ev.REP4_TAGS})
        reconstruction = {tag:metrics for tag in ev.REP4_TAGS}
        arms[ev.ARM_DIRECT]['shard_0']['runs'][ev.REP4_TAGS[0]]['original_tolerance_passed'] = True
        result = ev.stage_verdict(arms,reconstruction,'signature')
        self.assertEqual((result['status'],result['original_tolerance_passed_count'],result['formal_security']),
                         ('R23B_A800_COMPLETE',1,'NOT_MET'))
        self.assertAlmostEqual(result['template']['median_speedup'],5.6)
        slow = deepcopy(arms)
        for name,r in slow[ev.ARM_HYBRID8].items():
            if name != 'shard_0':
                r['compilation']['rebind_and_audit_wall_s'] = 12.
        self.assertEqual(ev.stage_verdict(slow,reconstruction,'signature')['status'],'R23B_A800_COMPLETE_PARTIAL')
        slow[ev.ARM_HYBRID8]['shard_1']['compilation']['hecate_opt_invocations'] = 1
        with self.assertRaisesRegex(ValueError,'invalid compile'):
            ev.stage_verdict(slow,reconstruction,'signature')

    def test_t4_compute_import_and_cli_arguments(self):
        module = ev.__name__
        script = f"""
import sys
import {module}
for name in ('arranger.export.gpu','arranger.transformer_tensor',
             'arranger.experiments.r15a_gpu_replan_eval'):
    assert name not in sys.modules, name
"""
        subprocess.run([sys.executable,'-B','-c',script],check=True,capture_output=True,text=True)
        for command in ('mac','a800'):
            result = subprocess.run([sys.executable,'-B','-m',module,command],
                                    capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('required',result.stderr)


if __name__ == '__main__':
    unittest.main()

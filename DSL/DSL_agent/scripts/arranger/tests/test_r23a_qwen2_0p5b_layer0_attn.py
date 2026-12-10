"""Directed checks for R23a row scaling, export and hidden-state evaluation."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import BackendError, MockBackend
from arranger.backends.base import _vector
from arranger.dsl.errors import PTDSLError
from arranger.dsl.parser import parse
from arranger.experiments import r23a_qwen2_0p5b_layer0_attn_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.export.gpu import repack_program
from arranger.kernels import transformer as tr
from arranger.kernels.layout import FlatLayout, MultiScoreLayout, MultiTokenLayout, pack_flat, pack_sequence
from arranger.lower import pack_inputs
from arranger.transformer_tensor import run
from test_r22b_qwen2_full_e2e import _arrays, _weights
from test_r22c_softmax_head_fusion import _bind, _source


def _softmax_source(length, heads, divisor):
    inv_lo = 1e-4 if divisor == 1000.0 else 0.2
    return f"""@fhe.program(slots=1024, refresh='agent', placement='program-plan', l_max=5, boot_out_level=5)
def tiny_row(x: Cipher[1,{length},{heads*4}], m: Mask[1,{length}]):
    q = pack(x, layout='token')
    mask = pack(m, layout='flat')
    logits = matmul(q, q, transpose_b=True, heads={heads}, kv_heads={heads}, scale=0.5)
    out = softmax(logits, keep='causal', mask=mask, row_scale='sqrt', steps=4, inv_scale={divisor},
                  exp_method='cheb', exp_domain=(-2.0,2.0), exp_deg=11,
                  inv_method='remez', inv_domain=({inv_lo},8.0), inv_deg=31, inv_fit='relative',
                  step_inv_method='remez', step_inv_domain=(0.05,1.7), step_inv_deg=31, step_inv_fit='relative',
                  final_inv_method='newton', final_inv_domain=(0.05,1.7),
                  final_inv_deg0=31, final_inv_iters=1, final_inv_fit='relative')
    return out
"""


class _Observe:
    def __init__(self):
        self.rows = {}

    def __call__(self, *_):
        pass

    def sample_event(self, _, name, values, mask):
        self.rows[name] = values.copy()


class R23aTests(unittest.TestCase):
    def test_t1_readonly_vector_fast_path(self):
        original = np.arange(8,dtype=np.float64)
        original.flags.writeable = False
        self.assertIs(_vector(original,8,broadcast=False),original)
        self.assertIs(_vector(original,8,broadcast=True),original)
        for source in (original.copy(),original.astype(np.float32),np.arange(16.)[::2],list(original)):
            if isinstance(source,np.ndarray) and not source.flags.c_contiguous:
                source.flags.writeable = False
            copied = _vector(source,8,broadcast=False)
            self.assertIsNot(copied,source)
            self.assertFalse(copied.flags.writeable)
            np.testing.assert_array_equal(copied,source)
        for number in (np.nan,np.inf):
            bad = original.copy()
            bad[0] = number
            bad.flags.writeable = False
            with self.assertRaises(BackendError):
                _vector(bad,8,broadcast=False)
        scalar = np.array([3.0])
        scalar.flags.writeable = False
        broadcast = _vector(scalar,8,broadcast=True)
        self.assertIsNot(broadcast,scalar)
        np.testing.assert_array_equal(broadcast, np.full(8,3.0))
        with self.assertRaises(BackendError):
            _vector(scalar,8,broadcast=False)

    def test_t2_balanced_rows_across_groups_and_sparse_fallback(self):
        for length,heads,divisor in ((8,4,3.5),(16,2,3.5),(8,4,1000.0)):
            with self.subTest(length=length,heads=heads,divisor=divisor):
                source = _softmax_source(length,heads,divisor)
                program = parse(source)
                softmax = program.ops[-1]
                attrs = softmax.attrs
                self.assertEqual(attrs['row_scale'],'sqrt')
                for invalid in (source.replace("keep='causal'","keep='all'"), source.replace('steps=4','steps=0')):
                    with self.assertRaises(PTDSLError):
                        parse(invalid)
                token = np.sin(np.arange(length*heads*4).reshape(1,length,heads*4)/9.0)
                data = dict(x=token,m=np.ones((1,length)))
                capture = {}
                run(program,{},data,step_observer=lambda op,value: capture.update(
                    scores=value.copy()) if op.kind == 'matmul' else None)
                layout = MultiScoreLayout((length//2)*64,length,heads,length,64,length)
                self.assertEqual(layout.token_groups,2)
                mask_layout = FlatLayout(layout.n,length)
                arrays = [*pack_sequence(capture['scores'][0],layout),pack_flat(data['m'][0],mask_layout)]
                exp,inv,step,final = [tr.approximation(attrs,role,'exp' if role == 'exp' else 'inv')
                                      for role in ('exp','inv','step_inv','final_inv')]
                observations = {}

                def lower(observer):
                    backend = MockBackend(layout.n)
                    *values,mask = _bind(backend,arrays)
                    out,_ = tr.softmax(backend,values,layout,exp,inv,keep='causal',mask=[mask],
                                       mask_layout=mask_layout,inv_scale=divisor,steps=4,row_scale='sqrt',
                                       step_inv=step,final_inv=final,observe=observer)
                    return np.stack([v.value for v in out])

                def observe(name,item,_,cfg,mask):
                    observations.setdefault(name,[]).append(item.value.copy())

                tensor_observer = _Observe()
                result = run(program,{},data,observer=tensor_observer,act_mode='approx')
                ref = np.stack(pack_sequence(result[0],layout))
                np.testing.assert_allclose(lower(observe),ref,atol=1e-12,rtol=0)
                np.testing.assert_allclose(lower(None),ref,atol=1e-12,rtol=0)
                exp_slots = pack_sequence(tensor_observer.rows['exp'][0],layout)
                active_slots = pack_sequence(np.broadcast_to(np.tri(length),(heads,length,length)),layout)
                for actual, expected, active in zip(observations['exp'],exp_slots,active_slots,strict=True):
                    active = active.astype(bool)
                    np.testing.assert_allclose(actual[active],expected[active],atol=1e-12,rtol=0)
                for name in ('inv','step_inv[0]','step_inv[1]','step_inv[2]','final_inv'):
                    actual = []
                    for group,values in enumerate(observations[name]):
                        positions = (np.arange(layout.tokens_in_group(group))[:,None]*layout.stride
                                     + np.arange(heads)*layout.head_stride)
                        actual.append(values[positions].T)
                    tensor_rows = tensor_observer.rows[name][0,:,:,0]
                    np.testing.assert_allclose(np.concatenate(actual,axis=1),tensor_rows,atol=1e-12,rtol=0)
                    if divisor != 1000. and name in ('step_inv[1]','step_inv[2]','final_inv'):
                        self.assertTrue(np.all((tensor_rows >= 1/length) & (tensor_rows <= 1.0)),
                                        (name,tensor_rows.min(),tensor_rows.max()))
                if divisor == 1000.:
                    first_coeff = 2/((8.0-1e-4)*divisor*np.sqrt(length))
                    first_div = 1/(divisor*np.sqrt(length))
                    self.assertFalse(tr._sparse_encode_safe(first_coeff,(length//2)*heads,layout.n))
                    self.assertFalse(tr._sparse_encode_safe(first_div,(length//2)*heads,layout.n))

    def test_t3_independent_two_group_export(self):
        source = (_source(2,'v12').replace('slots=1024','slots=16384')
                  .replace('layout="token"','layout="multi_token", gap=8192')
                  .replace('steps=2,','steps=2, row_scale="sqrt",'))
        program, weights, inputs = parse(source), _weights(), _arrays(7)
        table = frozen_table(program)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = repack_program(source,weights,table,root/'gpu',scale_mode='s2c_q50p25',
                                     token_layout='multi_token',calibration_inputs=inputs)
            packed = parse((package/'program.ptdsl').read_text())
            weights_path, = (package.parent/'weights').glob('*.npz')
            trace = root/'trace'
            process = subprocess.run([sys.executable,'-B',str(package/'trace_model.py'),'--weights',
                                      str(weights_path),'--output-dir',str(trace),'--s2c-lazy-rescale',
                                      '--s2c-alap-levels','--rotation-policy','hybrid','--rotation-min-uses','8'],
                                     capture_output=True,text=True)
            self.assertEqual(process.returncode,0,process.stderr)
            packed_inputs = [row[0] for row in pack_inputs(packed,[inputs[p.name] for p in packed.params])]
            replay,_ = ev._replay_trace(ev._trace_instructions(trace/'trace_model.mlir.gz'),packed_inputs)
            layout = MultiTokenLayout(ev.SLOTS,8,8,8192)
            self.assertEqual(layout.token_groups,2)
            reference = run(program,weights,inputs,act_mode='approx')
            np.testing.assert_allclose(replay,pack_sequence(reference[0],layout),atol=1e-12,rtol=0)

    def test_t4_split_hidden_scoring_and_verdict(self):
        split = dict(version='s4-qwen-original-block-training-v1',seed=20261024,sample_ids=list(range(459)),
                     calibration=list(range(23)),heldout=list(range(23,279)),
                     confirm=list(range(279,299)),report=list(range(299,459)))
        self.assertIs(ev.validate_split(split),split)
        overlap = deepcopy(split)
        overlap['confirm'][0] = overlap['heldout'][17]
        with self.assertRaisesRegex(ValueError,'overlapping'):
            ev.validate_split(overlap)
        exact = 1.0+np.sin(np.arange(ev.LENGTH*ev.WIDTH).reshape(ev.LENGTH,ev.WIDTH)*.1)
        ref = np.stack(pack_sequence(exact,ev.OUT_LAYOUT))
        self.assertEqual(int((~ev.VALID_SLOTS).sum()),36864)
        real,imag = ref.copy(),np.zeros_like(ref)
        real[~ev.VALID_SLOTS] = 1.5e-5
        imag[~ev.VALID_SLOTS] = 3e-5
        fixture = dict(expected_outputs=[dict(name=n,values=v) for n,v in zip(ev.OUTPUT_NAMES,ref)])
        decoded = dict(slots_per_output=ev.SLOTS, outputs=[
            dict(name=name,real=r,imaginary=i) for name,r,i in zip(ev.OUTPUT_NAMES,real,imag)])
        metrics = ev.score_hidden(fixture,decoded,exact,dict(tokens=4,active_tokens=[0,1,2,3]))
        self.assertEqual(metrics['all_l2_vs_exact'],0.0)
        self.assertAlmostEqual(metrics['active_cosine_vs_exact'],1.0)
        self.assertEqual((metrics['padding_max_real'],metrics['padding_max_imag']),(1.5e-5,3e-5))
        self.assertFalse(metrics['original_tolerance_passed'])
        arms = {}
        for arm in ev.ARMS:
            wide = arm == ev.ARM_HYBRID8
            row = dict(metrics,native_boot_instructions=30,host_boot_instructions=0,
                       secret_key_assisted_refresh=False,boot_trace_passed=True,rotation_keys=ev.GRAPH[arm][4],
                       online_execution_ms=7200. if wide else 6800.,allocated_peak_bytes=(45 if wide else 48)*2**30,
                       shared_init_ms=1000.,shared_setup_ms=400000.,key_generation_ms=100. if wide else 200.)
            arms[arm] = dict(compiled_boots=30,runs={tag: dict(row) for tag in ev.TAGS[arm]})
        changed = arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[0]]
        changed['original_tolerance_passed'] = True
        verdict = ev.stage_verdict(arms)
        self.assertEqual((verdict['status'],verdict['original_tolerance_passed_count'],verdict['formal_security']),
                         ('R23A_A800_COMPLETE',1,'NOT_MET'))
        changed['active_l2_vs_exact'] = .04
        self.assertEqual(ev.stage_verdict(arms)['status'],'R23A_A800_COMPLETE_PARTIAL')
        changed['native_boot_instructions'] = 29
        with self.assertRaisesRegex(ValueError,'native Boot'):
            ev.stage_verdict(arms)


if __name__ == '__main__':
    unittest.main()

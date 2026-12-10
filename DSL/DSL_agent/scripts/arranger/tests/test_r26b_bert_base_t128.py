"""Directed checks for the R26b skewed kernels and three-arm evaluation."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.kernels import transformer as tr
from arranger.kernels.layout import FlatLayout, MultiTokenLayout, pack_flat, pack_sequence, unpack_sequence
from test_r26a_bert_base_t128 import _attention_source, _wave


def _attention(backend, kernel, layout, heads, dh, keep='all'):
    count = len(layout.blocks)
    q, k, v = ([backend.input(start+i) for i in range(count)] for start in (0, count, 2*count))
    score, sl = kernel(backend, q, layout, k, layout, True, heads, heads, .125, keep, dh)
    return score, sl, v


class R26bTests(unittest.TestCase):
    def test_t1_token_skew_and_attention_equivalence(self):
        length, stride = 16, 32
        for dh in (8, 16):
            backend = MockBackend(length*stride)
            source = _wave((length, stride//dh, dh), 31)
            backend.bind([source.ravel()])
            ciphertext = backend.input(0)
            for direction in (1, -1):
                with self.subTest(dh=dh, direction=direction):
                    skewed = tr._skew_tokens(backend, ciphertext, length, stride, dh, direction)
                    row = (np.arange(length)[:, None, None] + direction*np.arange(dh)) % length
                    expected = source[row, np.arange(stride//dh)[None, :, None], np.arange(dh)]
                    np.testing.assert_allclose(skewed.value.reshape(source.shape), expected, atol=1e-12, rtol=0)

        for length, heads, dh in ((16, 8, 8), (16, 4, 16), (8, 4, 16)):
            for keep in ('all', 'causal'):
                with self.subTest(length=length, heads=heads, dh=dh, keep=keep):
                    slots = length*stride
                    layout = MultiTokenLayout(slots, length, heads*dh, stride)
                    flat = FlatLayout(slots, length)
                    q, k, v = (_wave((length, heads*dh), period) for period in (19, 23, 29))
                    mask = (np.arange(length) < length-2).astype(float)
                    inputs = sum((pack_sequence(a, layout) for a in (q,k,v)), [])
                    backend = MockBackend(slots)
                    backend.bind([*inputs, pack_flat(mask, flat)])
                    with patch.object(tr, '_multi_matmul_chunked_diag',
                                      wraps=tr._multi_matmul_chunked_diag) as diag:
                        s, sl, vs = _attention(backend, tr._multi_matmul_chunked, layout, heads, dh, keep)
                        exp = dict(fn='exp', method='cheb', deg=11, domain=(-1., 1.))
                        inv = dict(fn='inv', method='remez', deg=15, domain=(.01, 2.), fit='relative')
                        probs, _ = tr.softmax(backend, s, sl, exp, inv, keep=keep,
                                              mask=[backend.input(len(inputs))], mask_layout=flat,
                                              steps=1, step_inv=inv, exact=True)
                        result, out = tr._multi_matmul_chunked(backend, probs, sl, vs, layout, False,
                                                               heads, heads, None, keep, dh)
                        self.assertEqual(diag.call_count, 2 if length % dh else 0)
                    qh, kh, vh = (x.reshape(length, heads, dh).transpose(1, 0, 2) for x in (q,k,v))
                    valid = mask.astype(bool)
                    if keep == 'causal':
                        valid = valid & np.tri(length, dtype=bool)
                    weights = np.exp(.125 * (qh @ kh.swapaxes(-2, -1))) * valid
                    exact = ((weights/weights.sum(axis=-1, keepdims=True)) @ vh).transpose(1, 0, 2).reshape(v.shape)
                    np.testing.assert_allclose(unpack_sequence([item.value for item in result], out),
                                               exact, atol=1e-12, rtol=0)
                    count = len(layout.blocks)
                    backend = MockBackend(slots)
                    backend.bind(inputs[:2*count])
                    zeros, _ = tr._multi_matmul_chunked(
                        backend, [backend.input(i) for i in range(count)], layout,
                        [backend.input(count+i) for i in range(count)], layout, True, heads, heads, 0., keep, dh)
                    self.assertTrue(all(np.count_nonzero(item.value) == 0 for item in zeros))

    def test_t2_full_ring_skewed_operator_counts(self):
        layout = MultiTokenLayout(32768, 128, 768, 256)
        counts = []
        for kernel in (tr._multi_matmul_chunked_diag, tr._multi_matmul_chunked):
            backend = CountBackend(32768)
            s, sl, v = _attention(backend, kernel, layout, 12, 64)
            kernel(backend, s, sl, v, layout, False, 12, 12, None, 'all', 64)
            counts.append(backend.stats()['counts'])
        old, new = counts
        self.assertEqual((old['mul_cc'], new['mul_cc']), (768, 768))
        self.assertGreaterEqual(old['rot']/new['rot'], 3.5)
        self.assertGreaterEqual(old['add']/new['add'], 1.8)

    def test_t3_direct_export_and_rebinding(self):
        from arranger.dsl.parser import parse
        from arranger.dsl.printer import print_program
        from arranger.experiments.r14m2b_gpu_pilot import frozen_table
        from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
        from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
        from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
        from arranger.experiments.r24a_qwen2_0p5b_deep_cross_layer_eval import build_rebind_package
        from arranger.experiments.r26b_bert_base_t128_eval import TEMPLATE
        from arranger.export.gpu import PoseidonGpuProfile, repack_program
        from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
        from arranger.lower import pack_inputs
        from arranger.transformer_tensor import run
        from test_r19f_xavg_int_atten import bind_runtime_plan

        ffn = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def ffn_shard(x: Cipher[1,128,256]):
    h = pack(x, layout="token")
    y = linear(h, w=W["up"], b=W["bias"], algo="bsgs")
    z = act(y, fn="gelu", method="cheb", deg=7, domain=(-2.0,2.0))
    out = linear(z, w=W["down"], algo="bsgs")
    return out
'''
        attn_input = dict(x=_wave((1,128,512),41)*.1, mask=(np.arange(128)[None,:]<64).astype(float))
        ffn_input = dict(x=_wave((1,128,256),37)*.1)
        weights = {'up': _wave((128,256),17)*.01, 'bias': _wave((128,),19)*.1,
                   'down': _wave((256,128),23)*.01}
        for name, source, before, after, sample, width in (
                ('attention', _attention_source(128,512,8,8), {}, {}, attn_input, 512),
                ('ffn', ffn, weights, {key: value*.9 for key,value in weights.items()}, ffn_input, 256)):
            with self.subTest(name=name), TemporaryDirectory() as folder:
                root = Path(folder)
                source = print_program(parse(source))
                program = parse(source)
                table = frozen_table(program)
                package = repack_program(source, before, table, root/'source', scale_mode='s2c_q50p25',
                                         token_layout='multi_token', calibration_inputs=sample)
                base_weights, = (package.parent/'weights').glob('*.npz')
                target_weights = root/'target.npz'
                np.savez(target_weights, **after)
                deployed = parse((package/'program.ptdsl').read_text())
                self.assertEqual(deployed.ops[0].attrs['gap'], 256)
                trace = root/'trace'
                subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(base_weights),
                                '--output-dir', str(trace), '--rotation-policy', 'direct',
                                '--s2c-lazy-rescale', '--s2c-alap-levels'], check=True, capture_output=True)
                target = build_rebind_package(package, source, table, root/'target')
                base = capture_package_template(package, base_weights, **TEMPLATE)
                rebound = capture_package_template(target, target_weights, **TEMPLATE)
                self.assertEqual(base['structure_signature'], rebound['structure_signature'])
                self.assertEqual(base['earth_boots'], rebound['earth_boots'])
                mlir = trace/'trace_model.mlir.gz'
                plan = bind_runtime_plan(mlir, root/'lowered.mlir', PoseidonGpuProfile('s2c_q50p25'))
                compiled = root/'test.runtime-plan.json'
                compiled.write_text(json.dumps(plan))
                report = rebind_compiled_template(compiled, base['structure_signature'], target, target_weights,
                                                  root/'rebound', audit=True, **TEMPLATE)
                self.assertEqual(report['structure_signature'], rebound['structure_signature'])
                self.assertTrue((root/'rebound/runtime-plan-only-audit.json').is_file())
                tape = _rebind_ideal_tape(_trace_instructions(mlir), base['encode_payloads'], rebound['encode_payloads'])
                packed = [row[0] for row in pack_inputs(deployed, [sample[p.name] for p in deployed.params])]
                result, _ = _replay_trace(tape, packed)
                actual = unpack_sequence(result, MultiTokenLayout(32768,128,width,256))
                expected = run(program, after, sample, point_evaluator=_table_evaluator(table))[0]
                np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_t4_phase_verdict_and_numeric_comparison(self):
        from arranger.experiments import r26b_bert_base_t128_eval as ev

        arms, selection = {}, {}
        for arm, boots, keys, online in ((ev.ARM_CORE_ATTN, 31, 89, 8000.),
                                         (ev.ARM_O_LN1, 1, 50, 900.), (ev.ARM_FFN512, 2, 46, 1000.)):
            selection[arm] = dict(graph=(boots, 1, 1, 1, keys, 1),
                                  template_signature='locked', encodes=10)
            sample = dict(native_boot_instructions=boots, host_boot_instructions=0, rotation_keys=keys,
                          secret_key_assisted_refresh=False, boot_trace_passed=True, online_execution_ms=online,
                          max_abs_imag=1e-4, rel_max_imag=1e-5, allocated_peak_bytes=1024,
                          original_tolerance_passed=False, **dict.fromkeys(ev.L2, .0001),
                          **dict.fromkeys(ev.COSINE, 1.))
            arms[arm] = {}
            for index, (name, _, _) in enumerate(ev.INSTANCES[arm]):
                meta = dict(bundle_id=f'{arm}-{name}', boot_count=boots, encode_count=10,
                            hecate_opt_invocations=int(index == 0))
                meta.update(dict(total_compile_and_audit_s=3.) if index == 0 else
                            dict(rebind_and_audit_wall_s=1., structure_signature='locked',
                                 changed_blobs=9, boot_contract_match=True))
                arms[arm][name] = dict(compilation=meta, runs={tag: dict(sample) for tag in ev.REP4_TAGS})
        result = ev.stage_verdict(arms, selection)
        self.assertEqual(result['status'], 'R26B_A800_COMPLETE')
        self.assertEqual((result['samples'], result['native_boots'], result['zero_compile_rebindings']), (28,280,4))
        self.assertEqual(result['original_tolerance_passed_count'], 0)
        self.assertEqual(result['formal_security'], 'NOT_MET')
        self.assertEqual(result['comparison']['r26b']['online_ms'], 17600.)
        self.assertEqual(result['comparison']['r26b']['native_boots'], 47)
        changed = deepcopy(arms)
        for sample in changed[ev.ARM_CORE_ATTN]['layer_0']['runs'].values():
            sample['online_execution_ms'] = 8800.
        self.assertEqual(ev.stage_verdict(changed, selection)['status'], 'R26B_A800_COMPLETE_PARTIAL')
        for key, value in (('hecate_opt_invocations', 1),
                           ('bundle_id', arms[ev.ARM_CORE_ATTN]['layer_0']['compilation']['bundle_id'])):
            changed = deepcopy(arms)
            changed[ev.ARM_CORE_ATTN]['layer_1']['compilation'][key] = value
            with self.assertRaises(ValueError):
                ev.stage_verdict(changed, selection)
        changed = deepcopy(result)
        changed['summaries'][ev.ARM_CORE_ATTN]['min_cosine'] += 1e-15
        self.assertTrue(ev._compare_verdict(result, changed))
        changed['summaries'][ev.ARM_CORE_ATTN]['min_cosine'] += 1e-9
        self.assertFalse(ev._compare_verdict(result, changed))
        for key, value in (('status', 'R26B_A800_COMPLETE_PARTIAL'), ('gates', {}), ('samples', 27),
                           ('native_boots', 279), ('formal_security', 'PASS')):
            self.assertFalse(ev._compare_verdict(result, dict(result, **{key:value})))
        self.assertFalse(ev._compare_verdict([False], [0]))
        self.assertFalse(ev._compare_verdict([np.inf], [np.inf]))

    def test_t5_lazy_entry_and_visible_gpu_resolution(self):
        from arranger.experiments import r26b_bert_base_t128_eval as ev

        script = f'''import sys, {ev.__name__}
assert not {{'torch', 'transformers', 'arranger.export.gpu', 'arranger.transformer_tensor'}} & sys.modules.keys()
'''
        subprocess.run([sys.executable, '-B', '-c', script], check=True)
        self.assertEqual(ev._resolve_visible_gpu({'CUDA_VISIBLE_DEVICES':'0', 'SLURM_STEP_GPUS':'7'}), '0')
        self.assertEqual(ev._resolve_visible_gpu({'SLURM_STEP_GPUS':'5', 'SLURM_JOB_GPUS':'7'}), '5')
        uuid = 'GPU-8e5abaf5-c58e-9426-93d3-8d4e6699ae0e'
        self.assertEqual(ev._resolve_visible_gpu({'SLURM_JOB_GPUS':uuid}), uuid)
        for options in ({}, {'CUDA_VISIBLE_DEVICES':'', 'SLURM_STEP_GPUS':'7'},
                        {'CUDA_VISIBLE_DEVICES':'0,1'}, {'SLURM_STEP_GPUS':'no-device'}):
            with self.assertRaises(ValueError):
                ev._resolve_visible_gpu(options)
        for mode in ('mac', 'a800', 'verify_a800'):
            result = subprocess.run([sys.executable, '-B', '-m', ev.__name__, mode], capture_output=True)
            self.assertEqual(result.returncode, 2)

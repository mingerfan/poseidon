"""R22b tests for Qwen2 packing, calibration, sensitivity and full-vocabulary scoring."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r22b_qwen2_full_e2e_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _sensitivity_reference
from arranger.export.gpu import _with_multi_token_packs, repack_program
from arranger.export.package import export_package
from arranger.kernels import approx, transformer as tr
from arranger.kernels.layout import FlatLayout, KernelError, MultiTokenLayout, pack_sequence, unpack_sequence
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.manage.greedy import RecordingBackend
from arranger.plan import collect_boot_sensitivities
from arranger.transformer_tensor import run


MICRO = '''@fhe.program(slots=1024, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def tinyq(x: Cipher[1,8,8], mask: Mask[1,8], sel: Mask[1,8]):
    v0 = pack(x, layout="token")
    v1 = pack(mask, layout="flat")
    v2 = pack(sel, layout="flat")
    v3 = rmsnorm(v0, w=W["norm"], eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.01,1.2), rsqrt_deg=15, rsqrt_fit="relative")
    v4 = linear(v3, w=W["q"], algo="bsgs")
    v5 = shuffle(v4, index=(1,0,3,2,5,4,7,6), sign=(-1,1,-1,1,-1,1,-1,1))
    v6 = mul(v5, W["scale"])
    v7 = add(v4, v6)
    v8 = linear(v3, w=W["kv"], algo="bsgs")
    v9 = shuffle(v8, index=(1,0,3,2), sign=(-1,1,-1,1))
    v10 = matmul(v7, v9, transpose_b=True, heads=4, kv_heads=2, scale=0.5)
    v11 = softmax(v10, keep="causal", mask=v1, exp_method="cheb", exp_domain=(-2.0,1.0), exp_deg=11, inv_method="remez", inv_domain=(0.01,10.0), inv_deg=31, inv_fit="relative")
    v12 = matmul(v11, v8, transpose_b=False, heads=4, kv_heads=2)
    v13 = act(v12, fn="silu", method="cheb", deg=31, domain=(-1.2,1.0))
    v14 = select(v13, v2)
    v15 = linear(v14, w=W["lm"], algo="bsgs")
    return v15
'''
CALIBRATION = '''@fhe.program(slots=1024, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def fit_qwen(x: Cipher[1,8,8], y: Cipher[1,8,8], z: Cipher[1,8,8], mask: Mask[1,8]):
    v0 = pack(x, layout="token")
    v1 = pack(y, layout="token")
    v2 = pack(z, layout="token")
    v3 = pack(mask, layout="flat")
    v4 = rmsnorm(v0, w=W["norm"], eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.01,2.0), rsqrt_deg=15)
    v5 = rmsnorm(v1, w=W["norm"], eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.01,2.0), rsqrt_deg=15)
    v6 = rmsnorm(v2, w=W["norm"], eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.01,2.0), rsqrt_deg=15)
    v7 = add(v4,v5)
    v8 = add(v7,v6)
    v9 = matmul(v8,v8,transpose_b=True,heads=4,kv_heads=4,scale=10.0)
    v10 = softmax(v9, keep="causal", mask=v3, exp_method="cheb", exp_domain=(-2.0,1.0), exp_deg=11, inv_method="remez", inv_domain=(0.01,10.0), inv_deg=31, inv_fit="relative")
    v11 = matmul(v10,v8,transpose_b=False,heads=4,kv_heads=4)
    v12 = act(v11, fn="silu", method="cheb", deg=31, domain=(-4.0,4.0))
    return v12
'''


def _arrays(position):
    return dict(x=(.32+.05*np.sin(np.arange(64))).reshape(1, 8, 8),
                mask=np.ones((1, 8)), sel=np.eye(8)[position:position+1])


def _weights():
    return dict(norm=np.ones(8), q=np.eye(8)*.3, kv=np.eye(8)[:4]*.2, scale=np.full((8, 8), .25),
                lm=np.cos(np.arange(1200*8, dtype=float)).reshape(1200, 8)*.15)


class R22bTests(unittest.TestCase):
    def test_t1_multitoken_shuffle_select_stride_and_export(self):
        original = parse(MICRO)
        program = _with_multi_token_packs(original)
        self.assertEqual(program.ops[0].attrs['gap'], 32)
        bert_geometry = parse(MICRO.replace('Cipher[1,8,8]', 'Cipher[1,8,16]').replace('heads=4', 'heads=2'))
        self.assertEqual(_with_multi_token_packs(bert_geometry).ops[0].attrs['gap'], 1)
        weights, table = _weights(), frozen_table(program)
        packed_program = parse(print_program(program))
        for pos in (0, 4, 7):
            data = _arrays(pos)
            backend = MockBackend(1024, batch=1)
            backend.bind(pack_inputs(packed_program, [data[p.name] for p in packed_program.params]))
            values, layouts = lower(packed_program, weights, backend, frozen_approximations=table)
            actual, = decode_outputs([value.value for value in values], layouts)
            np.testing.assert_allclose(actual, run(original, weights, data), atol=1e-12, rtol=0)

        index, sign = (1, 0, 3, 2, 5, 4, 7, 6), (-1, 1, -1, 1, -1, 1, -1, 1)
        count = CountBackend(1024)
        layout = MultiTokenLayout(1024, 8, 8, 32)
        values, _ = tr.shuffle(count, [count.input(0)], layout, index, sign)
        count.output(values)
        self.assertEqual(count.stats()['counts']['rot'], 2)
        self.assertEqual(set(count.stats()['rot_steps']), {1, 1023})
        for bad in (index[:-1], (*index[:-1], 8)):
            with self.assertRaises(KernelError):
                tr.shuffle(count, list(count._inputs), layout, bad, None)
        with self.assertRaises(KernelError):
            wide = MultiTokenLayout(256, 8, 257, 256)
            tr.shuffle(count, list(count._inputs), wide, tuple(range(257)), None)
        with self.assertRaises(KernelError):
            tr.select(count, list(count._inputs), layout, [], FlatLayout(1024, 8))

        layout = MultiTokenLayout(256, 8, 8, 64)
        self.assertEqual(layout.token_groups, 2)
        entries = np.cos(np.arange(64)*.81).reshape(8, 8)
        shuffled = entries[:, index]*np.asarray(sign)
        for pos in (0, 5, 7):
            backend = MockBackend(256)
            mask = np.zeros(256)
            mask[pos] = 1
            backend.bind([*pack_sequence(entries, layout), mask])
            values = [backend.input(i) for i in range(2)]
            selector = backend.input(2)
            roped, out = tr.shuffle(backend, values, layout, index, sign)
            np.testing.assert_allclose(unpack_sequence([v.value for v in roped], out), shuffled,
                                       atol=1e-12, rtol=0)
            picked, _ = tr.select(backend, roped, out, [selector], FlatLayout(256, 8))
            np.testing.assert_allclose(picked[0].value[:8], shuffled[pos], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(picked[0].value[8:], 0.0)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = _arrays(7)
            reference = run(original, weights, data)
            np.savez(root/'inputs.npz', **data)
            np.save(root/'reference.npy', reference, allow_pickle=False)
            cpu = export_package(print_program(packed_program), packed_program, weights, root/'cpu',
                                 frozen_approximations=table)
            subprocess.run([sys.executable, '-B', str(cpu/'run_numpy.py'), '--weights',
                            str(cpu.parent/'weights/tinyq.npz'), '--inputs', str(root/'inputs.npz'),
                            '--output', str(root/'output.npy')], check=True, capture_output=True)
            np.testing.assert_allclose(np.load(root/'output.npy', allow_pickle=False), reference, atol=1e-12, rtol=0)
            gpu = repack_program(MICRO.replace('slots=1024', 'slots=16384'), weights, table, root/'gpu',
                                 scale_mode='s2c_q50p25', token_layout='multi_token', calibration_inputs=data)
            subprocess.run([sys.executable, '-B', str(gpu/'poseidon_gpu_fixture.py'), 'make', '--weights',
                            str(gpu.parent/'weights/tinyq.npz'), '--inputs', str(root/'inputs.npz'),
                            '--reference', str(root/'reference.npy'), '--out', str(root/'fixture.json')],
                           check=True, capture_output=True)
            slots = np.array(ev.read(root/'fixture.json')['expected_outputs'][0]['values'])
            np.testing.assert_allclose(slots[:1200], reference.reshape(-1), atol=1e-12, rtol=0)
            np.testing.assert_array_equal(slots[1200:], 0.0)

    def test_t2_scaled_cubic_sensitivity_and_low_range_exactness(self):
        slots = 32
        graph = RecordingBackend(slots)
        x = graph.input(0)
        y = (x*.5).bootstrap()
        z = (y*y+x.rotate(3)).bootstrap()
        graph.output([z*y+x])
        small = np.linspace(-1, 2, slots)
        actual = collect_boot_sensitivities(graph, [3, 7], [small])
        expected = _sensitivity_reference(graph, [3, 7], [small])
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], atol=1e-15, rtol=0)

        large = np.linspace(1.5e5, 2.0e5, slots)
        nonlinear = RecordingBackend(slots)
        huge = nonlinear.input(0).bootstrap()
        attrs = dict(fn='rsqrt', method='newton', domain=(1e5,3e5), deg0=31, iters=2, fit='relative')
        coeffs = np.polynomial.chebyshev.chebinterpolate(lambda x: 1/np.sqrt(2e5+1e5*x), 31)
        nonlinear.output([approx.activation(nonlinear, huge, attrs, coefficients=coeffs)])
        with np.errstate(over='raise', invalid='raise'):
            jr, jc = collect_boot_sensitivities(nonlinear, [9], [large])[9]
        self.assertTrue(np.isfinite([jr, jc]).all() and jr > 0 and jc > 0)

        linear = RecordingBackend(slots)
        large_ct = linear.input(0).bootstrap()
        linear.output([(large_ct*.5).rotate(3)])
        cubic = collect_boot_sensitivities(linear, [5], [large])[5][1]
        expected_l2 = np.linalg.norm(large**3)/np.linalg.norm(large)
        self.assertLessEqual(abs(cubic-expected_l2)/expected_l2, 1e-6)

    def test_t3_pure_calibration_chunks_and_split_guard(self):
        program = parse(CALIBRATION)
        base = (.4+.03*np.sin(np.arange(5*8*8).reshape(5, 8, 8)*.71))
        arrays = dict(x=base*np.linspace(1, 3, 5)[:, None, None],
                      y=base*np.linspace(1, 8, 5)[:, None, None],
                      z=base*np.linspace(1, 32, 5)[:, None, None],
                      mask=np.ones((5, 8)))
        for value in arrays.values():
            value.flags.writeable = False
        weights = {'norm': np.ones(8)}
        chunk, table, ranges = ev.calibrate_qwen_program(program, weights, arrays, chunk_size=2)
        whole, reference, whole_ranges = ev.calibrate_qwen_program(program, weights, arrays, chunk_size=5)
        self.assertEqual(set(table), set(reference))
        self.assertEqual(ranges.keys(), whole_ranges.keys())
        for key in table:
            np.testing.assert_allclose(table[key]['coefficients'], reference[key]['coefficients'], atol=1e-12, rtol=0)
        rms = [op.attrs for op in chunk.ops if op.kind == 'rmsnorm']
        self.assertEqual([(a['rsqrt_method'], a['rsqrt_deg'], a['rsqrt_deg0'], a['rsqrt_iters']) for a in rms],
                         [('remez', 15, None, None), ('newton', None, 31, 1), ('newton', None, 31, 2)])
        self.assertGreater(chunk.producer('v10').attrs['steps'], 2)
        self.assertEqual(chunk.producer('v10').attrs['steps'], whole.producer('v10').attrs['steps'])
        self.assertEqual(chunk.producer('v12').attrs['deg'], 63)
        self.assertEqual(program.producer('v12').attrs['deg'], 31)
        for bad in (dict(chunk_size=0), dict(rsqrt_margin=np.inf), dict(step_domain=(.6,.3)),
                    dict(act_margin=-1), dict(inv_scale_margin=0)):
            with self.assertRaises(ValueError):
                ev.calibrate_qwen_program(program, weights, arrays, **bad)
        with self.assertRaises(ValueError):
            ev.calibrate_qwen_program(program, weights, dict(arrays, y=arrays['y'][:-1]))
        split = dict(seed=20261024, calibration=list(range(83)), heldout=list(range(83,103)),
                     confirm=list(range(103,123)), report=list(range(123,223)), sample_ids=list(range(223)))
        self.assertEqual(ev._validate_split(split), split)
        for group, index in (('heldout', 0), ('confirm', 223), ('calibration', -1)):
            bad = deepcopy(split)
            bad[group][0] = index
            with self.assertRaises(ValueError):
                ev._validate_split(bad)

    def test_t4_vocab_packing_scoring_and_verdict(self):
        logits = np.linspace(-.9, 1.3, ev.VOCAB_SIZE)
        pack = ev.pack_vocab_slots(logits)
        self.assertEqual(pack.shape, (10,32768))
        self.assertEqual(np.count_nonzero(~ev.VALID_VOCAB), 175744)
        np.testing.assert_array_equal(pack[~ev.VALID_VOCAB], 0.)
        np.testing.assert_array_equal(ev.unpack_vocab_slots(pack), logits)
        fixture = dict(expected_outputs=[dict(name=f'output_{i}', values=row) for i, row in enumerate(pack)])
        real = pack.copy()
        real[-1, 4500] = 5e-6
        with self.assertRaisesRegex(ValueError, 'padding'):
            ev.unpack_vocab_slots(real)
        decoded = dict(slots_per_output=ev.SLOTS,
                       outputs=[dict(name=f'output_{i}', real=row, imaginary=np.zeros(ev.SLOTS))
                                for i, row in enumerate(real)])
        scores = ev.score_vocab(fixture, decoded, logits)
        self.assertEqual(scores['top5_overlap_vs_exact'], 5)
        self.assertEqual(scores['pred_cipher'], ev.VOCAB_SIZE-1)
        self.assertEqual(scores['padding_max_real'], 5e-6)
        self.assertEqual(scores['logit_rel_l2_vs_approx'], 0.)
        self.assertGreater(scores['full_slot_rel_l2_vs_approx'], 0.)

        def row(i, keys, memory, online):
            return dict(pred_cipher=i, pred_approx=i, pred_exact=i,
                        logit_rel_l2_vs_approx=.001, logit_rel_l2_vs_exact=.002, full_slot_rel_l2_vs_approx=.001,
                        top5_overlap_vs_exact=4, top5_overlap_vs_approx=5, padding_max_real=1e-6, padding_max_imag=0.,
                        max_abs_real=.01, max_abs_imag=1e-5, allocated_peak_bytes=memory*2**30,
                        online_execution_ms=(16000 if keys == 34 and i == 0 else online+i),
                        shared_init_ms=30000, shared_setup_ms=35000, key_generation_ms=keys*200,
                        rotation_keys=keys, original_tolerance_passed=i == 2, native_boot_instructions=45,
                        host_boot_instructions=0, secret_key_assisted_refresh=False, boot_trace_passed=True)

        arms = {arm: dict(compiled_boots=45, runs={tag: row(i, keys, memory, online) for i, tag in enumerate(tags)})
                for arm, tags, keys, memory, online in ((ev.ARM_HYBRID8, ev.VAL_TAGS, 34, 34, 9100),
                                                       (ev.ARM_HYBRID4, ev.REP4_TAGS, 109, 40, 8000))}
        report = ev.stage_verdict(arms)
        self.assertEqual(report['status'], 'R22B_A800_COMPLETE')
        self.assertEqual(report['original_tolerance_passed_count'], 2)
        self.assertEqual(report['formal_security'], 'NOT_MET')
        h8 = report['summaries'][ev.ARM_HYBRID8]
        self.assertEqual((h8['online_execution_ms']['median'], h8['online_execution_ms']['p95']), (9110, 9118.1))
        self.assertEqual(h8['native_boots'], 900)
        arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[0]]['padding_max_imag'] = 1.01e-4
        self.assertEqual(ev.stage_verdict(arms)['status'], 'R22B_A800_COMPLETE_PARTIAL')
        arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[1]]['host_boot_instructions'] = 1
        with self.assertRaisesRegex(ValueError, 'Incomplete Qwen2'):
            ev.stage_verdict(arms)

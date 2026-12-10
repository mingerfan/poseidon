"""Deterministic R19e kernel, export, scale and sweep checks."""

import gzip
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import MockBackend
from arranger.dsl.parser import parse
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.experiments.r19c_s2c_precision_speed_eval import _return_types, _trace
from arranger.experiments.r19e_conv_opt_and_resnet20_eval import (
    Q50, REAL_Q43_SWEEP, REAL_Q50_SWEEP, choose_resnet_candidate, select_relmax_exact,
)
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import emit, plan_s2c_lazy_mulcp_reductions
from arranger.kernels.conv import conv2d_mux, downsample_pad_mux
from arranger.kernels.layout import layout_blocks, multi_mux_layout, mux_layout, pack_mux, unpack_mux
from arranger.kernels.multi import conv2d_blocks, downsample_blocks, values_list
from arranger.kernels.poly import cheb_fit
from arranger.kernels.slots import sum_slots, sum_slots_target
from arranger.manage.greedy import RecordingBackend
from arranger.tests.test_r4_conv import conv_ref
from test_r19d_s2c_ladder_and_relmax import bind_test_plan
from _artifacts import require


def deterministic(shape, modulus=7, divisor=16):
    return (np.arange(math.prod(shape), dtype=np.float64).reshape(shape) % modulus - modulus//2) / divisor


def rotation_stats(recorded):
    offsets = [node.attrs['offset'][0] for node in recorded.nodes if node.kind == 'rotate']
    return len(offsets), len(set(offsets))


class ConvScheduleTests(unittest.TestCase):
    def test_t1_sum_slots_target(self):
        for size in (1, 2, 4, 8, 16):
            for stride in (1, 3):
                vector = np.arange(128, dtype=np.float64) - 29
                backend = MockBackend(128)
                backend.bind([vector])
                value = backend.input(0)
                for target in range(size):
                    result = sum_slots_target(backend, value, size, stride, target)
                    self.assertEqual(result.value[target*stride], sum(vector[j*stride] for j in range(size)))
        for size, stride, target in ((3, 1, 0), (4, 1, -1), (4, 1, 4), (True, 1, 0), (4, True, 0)):
            with self.assertRaises(ValueError):
                sum_slots_target(None, None, size, stride, target)

    def _check_slots(self, vector, layout, expected):
        unused = np.ones(layout.n, dtype=bool)
        unused[layout.index_grid()] = False
        if unused.any():
            np.testing.assert_allclose(vector[unused], 0, rtol=0, atol=1e-12)
        for copy in range(layout.p):
            np.testing.assert_allclose(unpack_mux(vector, layout, copy), expected, rtol=0, atol=1e-12)

    def _evaluate(self, fn, array, layout, expected, factorized):
        blocks = layout_blocks(layout)
        packed = [pack_mux(array[lo:hi], sublayout) for lo, hi, sublayout in blocks]
        mock = MockBackend(layout.n)
        mock.bind(packed)
        xs = [mock.input(i) for i in range(len(blocks))]
        result, out = fn(mock, xs if len(xs) > 1 else xs[0], factorized)
        actual = tuple(item.value for item in values_list(result, out))
        for vector, (lo, hi, sublayout) in zip(actual, layout_blocks(out), strict=True):
            self._check_slots(vector, sublayout, expected[lo:hi])
        recorder = RecordingBackend(layout.n, retain_constants=False)
        inputs = [recorder.input(i) for i in range(len(blocks))]
        fn(recorder, inputs if len(inputs) > 1 else inputs[0], factorized)
        return actual, out, rotation_stats(recorder)

    def test_t2_conv2d_mux_factorized_equivalence_and_savings(self):
        cases = [
            ('conv1', 32768, 3, 16, 32, 1, 1, (28, 21)),
            ('layer1', 32768, 16, 16, 32, 1, 1, None),
            ('l2.0.conv1', 32768, 16, 32, 32, 1, 2, None),
            ('layer2', 32768, 32, 32, 16, 2, 1, None),
            ('l3.0.conv1', 32768, 32, 64, 16, 2, 2, (154, 98)),
            ('layer3', 32768, 64, 64, 8, 4, 1, (122, 66)),
            ('p=1', 128, 7, 7, 4, 1, 1, None),
            ('non-power T, stride 2', 256, 3, 5, 4, 1, 2, None),
        ]
        for name, n, ci, co, dim, k, stride, counts in cases:
            with self.subTest(case=name):
                layout = mux_layout(n, ci, dim, dim, k)
                array = deterministic((ci, dim, dim))
                weights = deterministic((co, ci, 3, 3), modulus=5)
                scale, shift = deterministic((co,)) + 1.0, deterministic((co,), modulus=3)
                expected = conv_ref(array, weights, stride, 1)*scale[:, None, None] + shift[:, None, None]

                def apply(b, x, factorized):
                    return conv2d_mux(b, x, layout, weights, stride=stride, scale=scale, shift=shift,
                                      factorized=factorized)

                standard, fast = [self._evaluate(apply, array, layout, expected, flag) for flag in (False, True)]
                self.assertEqual(standard[1], fast[1])
                np.testing.assert_allclose(standard[0], fast[0], atol=1e-12, rtol=0)
                if counts:
                    self.assertEqual((standard[2][0], fast[2][0]), counts)
                    self.assertLess(fast[2][1], standard[2][1])
        for ci, dim, k, before in ((16, 32, 1, 8), (32, 16, 2, 16)):
            layout = mux_layout(32768, ci, dim, dim, k)
            array = deterministic((ci, dim, dim))
            expected = np.pad(array[:, ::2, ::2], ((before, before), (0, 0), (0, 0)))

            def downsample(b, x, factorized):
                return downsample_pad_mux(b, x, layout, before, before, factorized=factorized)

            standard, fast = [self._evaluate(downsample, array, layout, expected, flag) for flag in (False, True)]
            np.testing.assert_allclose(standard[0], fast[0], atol=1e-12, rtol=0)

    def test_t3_multi_conv2d_blocks_factorized(self):
        layout = multi_mux_layout(128, 17, 4, 4, 1)
        array = deterministic((17, 4, 4))
        for stride, co in ((1, 22), (2, 45)):
            weights = deterministic((co, 17, 3, 3), modulus=5)
            scale, shift = deterministic((co,)) + 1, deterministic((co,), modulus=3)
            expected = conv_ref(array, weights, stride, 1)*scale[:, None, None] + shift[:, None, None]

            def apply(b, x, factorized):
                return conv2d_blocks(b, x, layout, weights, stride=stride, scale=scale, shift=shift,
                                     factorized=factorized)

            standard, fast = [self._evaluate(apply, array, layout, expected, flag) for flag in (False, True)]
            self.assertTrue(len(layout_blocks(fast[1])) > 1)
            self.assertEqual(standard[1], fast[1])
            np.testing.assert_allclose(standard[0], fast[0], atol=1e-12, rtol=0)
            self.assertLess(fast[2][0], standard[2][0])
        expected = np.pad(array[:, ::2, ::2], ((4, 24), (0, 0), (0, 0)))

        def downsample(b, x, factorized):
            return downsample_blocks(b, x, layout, 4, 24, factorized=factorized)

        standard, fast = [self._evaluate(downsample, array, layout, expected, flag) for flag in (False, True)]
        np.testing.assert_allclose(standard[0], fast[0], atol=1e-12, rtol=0)
        self.assertLess(fast[2][0], standard[2][0])

    def test_t4_backward_pruned_lazy_rescale(self):
        profile = PoseidonGpuProfile('s2c_v4')
        slots = profile.slots
        fanout = RecordingBackend(slots)
        x = fanout.input(0)
        reduced = sum_slots(fanout, x*.125 + x*.25 + x*.375 + x*.5, 4, 1)
        branches = [reduced.rotate(i*8) * (i/16) for i in range(1, 5)]
        fanout.output([branches[0].bootstrap(), *branches[1:]])
        bucket = RecordingBackend(slots)
        x, y = bucket.input(0), bucket.input(1)
        merged = (x*.125 + y*.25).rotate(1) + (x*.375 + y*.5).rotate(2)
        bucket.output([merged + merged.rotate(-8)])
        bsgs = RecordingBackend(slots)
        x = bsgs.input(0)
        bsgs.output([(x*.125 + x.rotate(1)*.25).rotate(8) + (x*.375 + x.rotate(2)*.5).rotate(16)])
        with TemporaryDirectory() as tmp:
            for index, (recorded, deferred) in enumerate(((fanout, 0), (bucket, 2), (bsgs, 2))):
                with self.subTest(case=index):
                    sites = {node.id: f'poseidon_agent_boot_{node.id}'
                             for node in recorded.nodes if node.kind == 'bootstrap'}
                    _, plan = plan_s2c_lazy_mulcp_reductions(recorded, set(sites), input_level=23,
                        log_q=[math.log2(q) for q in profile.q_primes], multiply_levels=3)
                    self.assertEqual(plan['lazy_roots'], 1)
                    self.assertEqual(plan['rotates_at_deferred_scale'], deferred)
                    if recorded is fanout:
                        # Four terminal rotations created four roots before pruning,
                        # so the four-leaf component previously saved no Rescales.
                        self.assertGreater(plan['rescales_eliminated'], 0)
                        self.assertEqual(plan['rescales_eliminated'], 3)
                    output, boot_levels, types = [], [], []
                    for lazy in (False, True):
                        trace = Path(tmp)/f'{index}-{lazy}.mlir.gz'
                        levels = {}
                        emit(recorded, trace, profile.spec, name='r19e_reduce', locations=sites, multiply_levels=3,
                             scale_mode='s2c_v4', rns_moduli=profile.q_primes,
                             s2c_lazy_rescale=lazy, boot_input_levels=levels)
                        inputs = [deterministic((slots,), modulus=7+2*i) for i in range(len(recorded._inputs))]
                        output.append(_replay_trace(_trace_instructions(trace), inputs)[0])
                        boot_levels.append(levels)
                        types.append(_return_types(trace))
                        if lazy:
                            with gzip.open(trace, 'rt') as stream:
                                scales = [line.rsplit(' -> ', 1)[-1] for line in stream if '"ckks.rotatec"' in line]
                            self.assertEqual(sum('2 * 68 *' in line for line in scales), deferred)
                            if recorded is fanout or recorded is bucket:
                                self.assertIn('2 * 40 *', scales[-1])
                    np.testing.assert_allclose(output[0], output[1], atol=1e-12, rtol=0)
                    self.assertEqual(boot_levels[0], boot_levels[1])
                    self.assertEqual(types[0], types[1])

    def test_t5_repack_factorized_standalone_package(self):
        source = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def r19e_probe(x: Cipher[1,3,32,32]):
    a = pack(x, layout="mux")
    first = conv2d(a, w=W["w1"], stride=(1,1), pad=(1,1))
    c = act(first, fn="relu", method="cheb", deg=31, domain=(-2.0,2.0))
    d = conv2d(c, w=W["w2"], stride=(2,2), pad=(1,1))
    sx = slice(c, axis=2, start=0, step=2)
    sy = slice(sx, axis=3, start=0, step=2)
    skip = pad(sy, pads=(0,0,0,0,8,8))
    merged = add(d, skip)
    avg = mean(merged, axis=(2,3), keepdim=False)
    logits = linear(avg, w=W["w3"])
    return logits
'''
        profile = PoseidonGpuProfile('s2c_v4')
        weights = dict(w1=deterministic((16, 3, 3, 3), divisor=128),
                       w2=deterministic((32, 16, 3, 3), divisor=256),
                       w3=deterministic((3, 32), divisor=64))
        frozen = {'c': dict(fn='relu', method='cheb', op_id=2, deg=31, domain=[-2., 2.],
                            coefficients=cheb_fit('relu', 31, -2.0, 2.0).tolist())}
        sample = {'x': deterministic((1, 3, 32, 32))}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root/'input.npy', sample['x'], allow_pickle=False)
            results = []
            for schedule in ('standard', 'factorized'):
                base = root/schedule
                package = repack_program(source, weights, frozen, base/'export', scale_mode='s2c_v4',
                                         calibration_inputs=sample, conv_schedule=schedule)
                config = read(package/'config/model.json')
                self.assertEqual(config.get('conv_schedule', 'standard'), schedule)
                plan = read(package/'config/refresh_plan.json')
                self.assertEqual(plan['source'], 'arranger.lower; package call sequence identical')
                weights_path = package.parent/'weights/r19e_probe.npz'
                subprocess.run([sys.executable, '-B', str(package/'run_numpy.py'), '--weights', str(weights_path),
                                '--inputs', str(root/'input.npy'), '--output', str(base/'out.npy')], check=True)
                trace = _trace(package, weights_path, base/'trace', lazy=True, rotation='direct')
                rows = read(trace.parent/'agent_boot_trace.json')
                lowered = base/'lowered.mlir'
                runtime = bind_test_plan(trace, lowered, profile)
                self.assertEqual(len(audit_plan(lowered, runtime, profile.spec, rows)), plan['boots'])
                self.assertEqual(audit_runtime_plan_only(runtime, profile.spec, rows)['boot_count'], plan['boots'])
                tape = _trace_instructions(trace)
                program = parse((package/'program.ptdsl').read_text())
                output, _ = _replay_trace(tape, _sample_inputs(program, sample))
                rotations = [arg for _, op, _, arg in tape[0] if op == 'rotatec']
                rescales = sum(op == 'rescalec' for _, op, _, _ in tape[0])
                if schedule == 'factorized':
                    eager = _trace(package, weights_path, base/'eager', lazy=False, rotation='direct')
                    eager_rescales = sum(op == 'rescalec' for _, op, _, _ in _trace_instructions(eager)[0])
                results.append((output, np.load(base/'out.npy', allow_pickle=False),
                                (len(rotations), rescales, len(set(rotations)))))
            standard, fast = results
            np.testing.assert_allclose(standard[0], fast[0], atol=1e-12, rtol=0)
            np.testing.assert_allclose(standard[1], fast[1], atol=1e-12, rtol=0)
            old_rotate, old_rescale, old_keys = standard[2]
            new_rotate, new_rescale, new_keys = fast[2]
            self.assertLess(new_rotate, old_rotate)
            self.assertLess(new_keys, old_keys)
            self.assertLessEqual(new_rescale, old_rescale)
            self.assertLess(new_rescale, eager_rescales)
            print(f'T5 Rotate, Rescale, keys: {standard[2]} -> {fast[2]}; '
                  f'factorized eager Rescale: {eager_rescales}', flush=True)


class SelectionTests(unittest.TestCase):
    @require(REAL_Q50_SWEEP, REAL_Q43_SWEEP)
    def test_t6_exact_relmax_and_candidate_selection(self):
        self.assertEqual(select_relmax_exact(read(REAL_Q50_SWEEP)), .12)
        self.assertEqual(select_relmax_exact(read(REAL_Q43_SWEEP)), .24)

        def case(boots, total, weight, *, cap=.12, rotate=1100):
            return dict(scale_mode=Q50, cap=cap, boots=boots, sum_2_pow_k=total,
                        atten_noise_weight=weight, ops=dict(rotatec=rotate, rescalec=640),
                        rotation_summary={'distinct_offsets': 80},
                        rescale_fusion=dict(rescales_eliminated=2600, rotates_at_deferred_scale=180),
                        samples={'train:0': {'max_math_error': 0.0}}, amplitude_passed=True)

        chosen = case(25, 404, .05)
        candidates = [case(24, 1048, .0), case(25, 450, .02), chosen, case(26, 150, .1),
                      case(24, 40, 0, cap=.06), case(24, 20, .05, rotate=1300)]
        self.assertIs(choose_resnet_candidate(candidates, cap=.12), chosen)

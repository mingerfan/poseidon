"""R22c directed tests for fused multi-token arithmetic and A800 acceptance."""

import ast
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import MockBackend
from arranger.backends.dag import DagBackend
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r22c_qwen2_fused_closeout_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.export.gpu import _with_multi_token_packs, repack_program
from arranger.export.package import export_package
from arranger.kernels import transformer as tr
from arranger.kernels.layout import FlatLayout, MultiScoreLayout, MultiTokenLayout, pack_flat, pack_sequence
from arranger.transformer_tensor import run as tensor_run
from test_r22b_qwen2_full_e2e import MICRO, _arrays, _weights


_SOFTMAX = ('    v11 = softmax(v10, keep="causal", mask=v1, shift=0.15, inv_scale=3.5, steps=3, '
            'exp_method="cheb", exp_domain=(-0.2,0.3), exp_deg=11, '
            'inv_method="remez", inv_domain=(0.2,2.4), inv_deg=31, inv_fit="relative", '
            'step_inv_method="remez", step_inv_domain=(0.09,1.5), step_inv_deg=15, step_inv_fit="relative", '
            'final_inv_method="newton", final_inv_domain=(0.09,1.5), final_inv_deg0=15, '
            'final_inv_iters=2, final_inv_fit="relative")')


def _source(steps, output='v15'):
    lines = []
    for line in MICRO.splitlines():
        if line.startswith('    v11 ='):
            line = _SOFTMAX.replace('steps=3', f'steps={steps}')
        lines.append(line)
        if line.startswith(f'    {output} ='):
            break
    return '\n'.join([*lines, f'    return {output}', ''])


def _bind(backend, arrays):
    if isinstance(backend, MockBackend):
        backend.bind(arrays)
    return [backend.input(i) for i in range(len(arrays))]


class _Depth(DagBackend):
    def __init__(self, slots):
        super().__init__(slots)
        self.inverse_entry = None

    def stage(self, name):
        if name == 'inv.inverse':
            self.inverse_entry = len(self.kind)


class _SoftmaxObservations:
    def __init__(self):
        self.values = {}
        self.inverse = {}

    def __call__(self, name, value, layout, attrs, mask):
        self.values[name] = value.value.copy(), attrs, mask

    def inverse_result(self, name, total, inverse):
        self.inverse[name] = total.value.copy(), inverse.value.copy()


class R22cTests(unittest.TestCase):
    def test_t1_softmax_fusion_and_raw_observations(self):
        program = parse(_source(3, 'v11'))
        data, weights = _arrays(7), _weights()
        scores = tensor_run(parse(_source(3, 'v10')), weights, data)
        layout = MultiScoreLayout(1024, 8, 4, 8, 64, 8)
        mask_layout = FlatLayout(layout.n, layout.L)
        arrays = [*pack_sequence(scores[0], layout), pack_flat(data['mask'][0], mask_layout)]
        attrs = program.ops[-1].attrs
        exp, inv, step, final = [tr.approximation(attrs, role, 'exp' if role == 'exp' else 'inv')
                                 for role in ('exp', 'inv', 'step_inv', 'final_inv')]

        def lower(backend, observer):
            *values, mask = _bind(backend, arrays)
            result, _ = tr.softmax(backend, values, layout, exp, inv, keep='causal', mask=[mask],
                                   mask_layout=mask_layout, shift=attrs['shift'], inv_scale=attrs['inv_scale'],
                                   steps=3, step_inv=step, final_inv=final, observe=observer)
            backend.output(result)
            return result[0]

        observed = _SoftmaxObservations()
        old = lower(MockBackend(layout.n), observed).value
        new = lower(MockBackend(layout.n), None).value
        reference, = pack_sequence(tensor_run(program, weights, data)[0], layout)
        np.testing.assert_allclose(new, old, atol=1e-12, rtol=0)
        np.testing.assert_allclose(new.reshape(-1), reference, atol=1e-12, rtol=0)

        names = ('exp', 'inv', 'step_inv[0]', 'step_inv[1]', 'final_inv')
        self.assertEqual(tuple(observed.values), names)
        self.assertEqual(tuple(observed.inverse), names[1:])
        heads = layout.slot_indices(0)[:, :, 0]
        live = np.tri(layout.L).astype(bool)
        shifted = (scores[0]-attrs['shift'])*2.0**-3
        exp_expected = tr.apply(None, shifted, exp)*live
        exponent_positions = layout.slot_indices(0).transpose(1, 0, 2)[:, live]
        np.testing.assert_allclose(observed.values['exp'][0].reshape(-1)[exponent_positions],
                                   shifted[:, live], atol=1e-15, rtol=0)
        probability = exp_expected
        for i, name in enumerate(names[1:]):
            divisor = attrs['inv_scale'] if i == 0 else 1.0
            point = (inv, step, step, final)[i]
            total = probability.sum(axis=-1)/divisor
            raw, used_attrs, _ = observed.values[name]
            inverse_input, inverse_output = observed.inverse[name]
            self.assertEqual(used_attrs, point)
            np.testing.assert_array_equal(raw, inverse_input)
            np.testing.assert_allclose(raw.reshape(-1)[heads], total.T, atol=1e-12, rtol=0)
            inverse = tr.apply(None, total, point)
            np.testing.assert_allclose(inverse_output.reshape(-1)[heads], inverse.T, atol=1e-12, rtol=0)
            probability = (probability*(inverse/divisor)[..., None])**2

        fused_dag, old_dag = _Depth(layout.n), _Depth(layout.n)
        lower(fused_dag, None)
        lower(old_dag, lambda *_: None)
        self.assertLess(fused_dag.stats()['counts']['mul_cp'], old_dag.stats()['counts']['mul_cp'])
        self.assertLess(max(fused_dag._depth[:fused_dag.inverse_entry]),
                        max(old_dag._depth[:old_dag.inverse_entry]))

    def test_t2_norm_affine_padding_and_newton_fallback(self):
        for dimension in (16, 12):
            layout = MultiTokenLayout(128, 2, dimension, 32)
            source = np.tile(np.array([0.5, -0.5]), (layout.L, dimension//2))
            weight, eps = np.linspace(.8, 1.2, dimension), 0.03125
            arrays = pack_sequence(source, layout)
            for rms in (False, True):
                with self.subTest(dimension=dimension, rms=rms):
                    remez = dict(method='remez', fn='rsqrt', domain=(.25, .35), deg=15)
                    newton = dict(method='newton', fn='rsqrt', domain=(.25, .35), deg0=15, iters=2)

                    def lower(backend, attrs, observer=None, *, exact=False):
                        values, _ = tr.normalize(backend, _bind(backend, arrays), layout, weight, None,
                                                 eps, attrs, rms=rms, observe=observer, exact=exact)
                        backend.output(values)
                        return values[0]

                    with patch.object(tr, '_eval_unit_poly', wraps=tr._eval_unit_poly) as unit:
                        fused = lower(MockBackend(layout.n), remez).value
                    unit.assert_called_once()
                    mapped = unit.call_args.args[1].value.reshape(-1)
                    self.assertTrue(np.all(np.abs(mapped) <= 1.0))
                    bcast = np.arange(layout.L)[:, None]*layout.stride + np.arange(16)
                    lo, hi = remez['domain']
                    np.testing.assert_allclose(mapped[bcast], (2*(.25+eps)-(hi+lo))/(hi-lo),
                                               atol=1e-15, rtol=0)
                    outside = np.ones(layout.n, dtype=bool)
                    outside[bcast] = False
                    np.testing.assert_allclose(mapped[outside], (2*tr._safe_domain_pad((lo, hi))-(hi+lo))/(hi-lo),
                                               atol=1e-15, rtol=0)
                    np.testing.assert_allclose(fused, lower(MockBackend(layout.n), remez, exact=True).value,
                                               atol=1e-12, rtol=0)
                    unused = np.ones(layout.n, dtype=bool)
                    unused[layout.slot_indices(0)] = False
                    np.testing.assert_array_equal(fused.reshape(-1)[unused], 0.0)

                    fused_dag, old_dag = DagBackend(layout.n), DagBackend(layout.n)
                    lower(fused_dag, remez)
                    lower(old_dag, remez, observer=lambda *_: None)
                    self.assertEqual(fused_dag.stats()['counts']['mul_cp'] + 1,
                                     old_dag.stats()['counts']['mul_cp'])
                    with patch.object(tr, '_eval_unit_poly', side_effect=AssertionError('Newton was fused')):
                        np.testing.assert_array_equal(lower(MockBackend(layout.n), newton).value,
                                                      lower(MockBackend(layout.n), newton, lambda *_: None).value)

    def test_t3_standalone_frozen_arithmetic_and_gpu_fixture(self):
        source = _source(2)
        program = parse(print_program(_with_multi_token_packs(parse(source))))
        weights, data = _weights(), _arrays(7)
        table = frozen_table(program)
        reference = tensor_run(program, weights, data)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root/'inputs.npz', **data)
            np.save(root/'reference.npy', reference, allow_pickle=False)
            cpu = export_package(print_program(program), program, weights, root/'cpu',
                                 frozen_approximations=table)
            kernels, = cpu.rglob('transformer.py')
            self.assertFalse(any(isinstance(node, ast.ImportFrom) and node.module == 'poly'
                                 for node in ast.walk(ast.parse(kernels.read_text()))))
            subprocess.run([sys.executable, '-B', str(cpu/'run_numpy.py'), '--weights',
                            str(cpu.parent/'weights/tinyq.npz'), '--inputs', str(root/'inputs.npz'),
                            '--output', str(root/'output.npy')], check=True, capture_output=True)
            np.testing.assert_allclose(np.load(root/'output.npy', allow_pickle=False), reference,
                                       atol=1e-12, rtol=0)
            gpu = repack_program(source.replace('slots=1024', 'slots=16384'), weights, table, root/'gpu',
                                 scale_mode='s2c_q50p25', token_layout='multi_token', calibration_inputs=data)
            subprocess.run([sys.executable, '-B', str(gpu/'poseidon_gpu_fixture.py'), 'make', '--weights',
                            str(gpu.parent/'weights/tinyq.npz'), '--inputs', str(root/'inputs.npz'),
                            '--reference', str(root/'reference.npy'), '--out', str(root/'fixture.json')],
                           check=True, capture_output=True)
            values = np.asarray(ev.read(root/'fixture.json')['expected_outputs'][0]['values'])
            np.testing.assert_allclose(values[:1200], reference.reshape(-1), atol=1e-12, rtol=0)
            np.testing.assert_array_equal(values[1200:], 0.0)

    def test_t4_a800_metrics_and_stage_gates(self):
        approximate = np.linspace(-10., 9., ev.baseline.VOCAB_SIZE)
        packed = ev.baseline.pack_vocab_slots(approximate)
        fixture = dict(expected_outputs=[dict(name=f'output_{i}', values=values)
                                         for i, values in enumerate(packed)])
        decoded = dict(slots_per_output=ev.baseline.SLOTS, outputs=[
            dict(name=f'output_{i}', real=values, imaginary=np.where(values == -10., 1.5e-3, 0.))
            for i, values in enumerate(packed)])
        accuracy = ev.score_vocab(fixture, decoded, approximate)
        self.assertAlmostEqual(accuracy['rel_max_imag'], 1.5e-4)
        self.assertFalse(accuracy['original_tolerance_passed'])
        arms, previous = {}, {}
        for arm in ev.ARMS:
            wide = arm == ev.ARM_HYBRID8
            sample = dict(accuracy, shared_init_ms=1000., shared_setup_ms=900.,
                          key_generation_ms=100. if wide else 200., online_execution_ms=6800. if wide else 6400.,
                          allocated_peak_bytes=(30 if wide else 34)*2**30, boot_trace_passed=True,
                          native_boot_instructions=37, host_boot_instructions=0, secret_key_assisted_refresh=False,
                          rotation_keys=ev.GRAPH[arm][4])
            arms[arm] = dict(compiled_boots=37, runs={tag: dict(sample) for tag in ev.TAGS[arm]})
            previous[arm] = dict(online_execution_ms=dict(median=7060. if wide else 6579.))
        arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[0]]['original_tolerance_passed'] = True
        accepted = ev.stage_verdict(arms, previous)
        self.assertEqual((accepted['status'], accepted['original_tolerance_passed_count'],
                          accepted['formal_security']), ('R22C_A800_COMPLETE', 1, 'NOT_MET'))

        slower_than_baseline = deepcopy(previous)
        slower_than_baseline[ev.ARM_HYBRID8]['online_execution_ms']['median'] = 6800.
        partial = ev.stage_verdict(arms, slower_than_baseline)
        self.assertEqual(partial['status'], 'R22C_A800_COMPLETE_PARTIAL')
        self.assertFalse(partial['gates'][ev.ARM_HYBRID8]['online'])

        arms[ev.ARM_HYBRID4]['runs'][ev.REP4_TAGS[1]]['native_boot_instructions'] = 36
        with self.assertRaisesRegex(ValueError, 'native Boot'):
            ev.stage_verdict(arms, previous)


if __name__ == '__main__':
    unittest.main()

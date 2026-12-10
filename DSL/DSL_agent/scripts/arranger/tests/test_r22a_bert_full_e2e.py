"""R22a equivalence, calibration isolation, and acceptance contracts."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.backends.cost_dag import CostDag
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r22a_bert_full_e2e_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.experiments.r18a_bert_accuracy_keys_eval import select_stratified_calibration
from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _sensitivity_reference
from arranger.export.gpu import repack_program
from arranger.export.package import export_package
from arranger.kernels.layout import FlatLayout, KernelError, MultiTokenLayout
from arranger.lower import decode_outputs, lower, pack_inputs
from arranger.manage.greedy import RecordingBackend
from arranger.plan import collect_boot_sensitivities, record_dag
from arranger.transformer_lower import dispatch
from arranger.transformer_tensor import run


SLICE_SOURCE = '''@fhe.program(slots=1024, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def slice_probe(x: Cipher[1,8,16]):
    p = pack(x, layout="multi_token")
    s = slice(p, axis=1, start={start}, end={end}, step=1)
    f = linear(s, w=W["pool.weight"], b=W["pool.bias"], algo="bsgs")
    a = act(f, fn="tanh", method="cheb", deg=63, domain=(-1.25,1.0))
    c = linear(a, w=W["classifier.weight"], algo="bsgs")
    o = flatten(c, start_dim=1)
    return o
'''
CALIBRATION_SOURCE = '''@fhe.program(slots=1024, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def fit_probe(x: Cipher[1,8,16], mask: Mask[1,8]):
    p = pack(x, layout="multi_token")
    m = pack(mask, layout="flat")
    n0 = layernorm(p, eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.0001,2.0), rsqrt_deg=15, rsqrt_fit="relative")
    a0 = matmul(n0, n0, transpose_b=True, heads=2, kv_heads=2, scale=0.25)
    s0 = softmax(a0, mask=m, exp_method="cheb", exp_domain=(-2.0,2.0), exp_deg=7, inv_method="remez", inv_domain=(0.01,50.0), inv_deg=15, inv_fit="relative")
    u0 = matmul(s0, n0, transpose_b=False, heads=2, kv_heads=2)
    v0 = act(u0, fn="gelu", method="cheb", deg=31, domain=(-3.0,3.0))
    n1 = layernorm(v0, eps=1e-5, rsqrt_method="remez", rsqrt_domain=(0.0001,2.0), rsqrt_deg=15, rsqrt_fit="relative")
    a1 = matmul(n1, n1, transpose_b=True, heads=2, kv_heads=2, scale=0.25)
    s1 = softmax(a1, mask=m, exp_method="cheb", exp_domain=(-2.0,2.0), exp_deg=7, inv_method="remez", inv_domain=(0.01,50.0), inv_deg=15, inv_fit="relative")
    u1 = matmul(s1, n1, transpose_b=False, heads=2, kv_heads=2)
    v1 = act(u1, fn="tanh", method="cheb", deg=63, domain=(-3.0,3.0))
    return v1
'''


class R22aTests(unittest.TestCase):
    def test_t1_multitoken_static_slice_and_export(self):
        sample = np.sin(np.arange(128, dtype=float)).reshape(1, 8, 16)*.2
        mask = {'pool.weight': np.eye(16, dtype=float)*.55, 'pool.bias': np.linspace(-.08, .08, 16),
                'classifier.weight': np.cos(np.arange(32, dtype=float).reshape(2, 16))*.12}
        for start in (0, 7):
            source = SLICE_SOURCE.format(start=start, end=start+1)
            program = parse(source)
            table = frozen_table(program)
            reference = run(program, mask, {'x': sample})
            backend = MockBackend(1024, batch=1)
            backend.bind(pack_inputs(program, [sample]))
            values, layouts = lower(program, mask, backend, frozen_approximations=table)
            self.assertEqual(layouts, [FlatLayout(1024, 2)])
            actual, = decode_outputs([row.value for row in values], layouts)
            np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)

            op = program.ops[1]
            count = CountBackend(1024)
            layout = MultiTokenLayout(1024, 8, 16, 32)
            values, _ = dispatch(op, {op.inputs[0]: ([count.input(0)], layout)}, mask, count)
            count.output(values)
            self.assertEqual(count.stats()['counts'].get('rot', 0), int(start != 0))
            self.assertEqual(set(count.stats()['rot_steps']), {7*layout.stride} if start else set())
            for override in (dict(axis=2), dict(step=2), dict(start=0, end=2)):
                invalid = replace(op, attrs=dict(op.attrs, **override))
                with self.assertRaises(KernelError):
                    dispatch(invalid, {op.inputs[0]: ([count._inputs[0]], layout)}, mask, count)

            with TemporaryDirectory() as folder:
                root = Path(folder)
                package = export_package(source, program, mask, root/'cpu', frozen_approximations=table)
                inputs, ref, output = (root/f'{name}.npy' for name in ('inputs', 'ref', 'output'))
                np.save(inputs, sample, allow_pickle=False)
                np.save(ref, reference, allow_pickle=False)
                subprocess.run([sys.executable, '-B', str(package/'run_numpy.py'), '--weights',
                                str(package.parent/'weights/slice_probe.npz'), '--inputs', str(inputs),
                                '--output', str(output)], check=True, capture_output=True)
                np.testing.assert_allclose(np.load(output, allow_pickle=False), reference, atol=1e-12, rtol=0)
                gpu_source = print_program(replace(program, header=replace(program.header, slots=16384)))
                gpu_table = frozen_table(parse(gpu_source))
                gpu = repack_program(gpu_source, mask, gpu_table, root/'gpu', scale_mode='s2c_q50p25',
                                     token_layout='multi_token', calibration_inputs={'x': sample})
                fixture_path = root/'fixture.json'
                subprocess.run([sys.executable, '-B', str(gpu/'poseidon_gpu_fixture.py'), 'make', '--weights',
                                str(gpu.parent/'weights/slice_probe.npz'), '--inputs', str(inputs), '--reference',
                                str(ref), '--out', str(fixture_path)], check=True, capture_output=True)
                fixture = ev.read(fixture_path)
                np.testing.assert_allclose(fixture['expected_outputs'][0]['values'][:2], reference[0],
                                           atol=1e-12, rtol=0)

    def test_t2_record_cleanup_and_exact_dirty_cones(self):
        constants = np.linspace(.1, .7, 64)
        constants.flags.writeable = False

        def toy(backend):
            x, y = backend.input(0), backend.input(1)
            p = x*backend.const(constants)+y
            q = p*p-y
            backend.output([q, q*backend.const(constants)+x])

        baseline = CostDag(64)
        toy(baseline)
        baseline.finalize()
        inner, _, _ = record_dag(toy, 64, frontend_normalize=True)
        self.assertTrue(baseline._constant_objects)
        self.assertEqual(len(inner._constant_objects), 0)
        self.assertTrue(inner._constants)
        self.assertTrue(all(v.data is None for v in inner._constants.values()))
        self.assertEqual(inner.stats()['distinct_consts'], baseline.stats()['distinct_consts'])

        recorded = RecordingBackend(64)
        x, y = recorded.input(0), recorded.input(1)
        shared = x*recorded.const(constants)+y
        early = shared.bootstrap()
        mid = (early*early+shared+y.rotate(3)).bootstrap()
        late = (mid+early.rotate(-7)+y*shared).bootstrap()
        recorded.output([mid, late+early, y.rotate(5)+shared])
        snapshot = [(n.id, n.kind, tuple(n.args)) for n in recorded.nodes]
        data = [np.linspace(-.2, .2, 64), np.linspace(.3, 1.2, 64)]
        sites = [5, 18, 35]
        reference = _sensitivity_reference(recorded, sites, data)
        measured = collect_boot_sensitivities(recorded, sites, data)
        for key in sites:
            np.testing.assert_allclose(measured[key], reference[key], atol=1e-15, rtol=0)
        self.assertEqual(snapshot, [(n.id, n.kind, tuple(n.args)) for n in recorded.nodes])

    def test_t3_calibration_chunk_equivalence_and_data_guards(self):
        program = parse(CALIBRATION_SOURCE)
        x = np.sin(np.arange(5*8*16, dtype=float)*.37).reshape(5, 8, 16)*.25
        mask = np.array([[1, 1, 1, 1, 0, 0, 0, 0]]*5, dtype=float)
        x.flags.writeable = mask.flags.writeable = False
        inputs = dict(x=x, mask=mask)
        chunk, coefficients, ranges = ev.calibrate_full_transformer_program(program, {}, inputs, chunk_size=2)
        whole, reference, expected = ev.calibrate_full_transformer_program(program, {}, inputs, chunk_size=5)
        self.assertEqual(set(ev._domains(chunk)), set(ev._domains(whole)))
        self.assertEqual(ranges.keys(), expected.keys())
        self.assertEqual(len(ev._domains(chunk)), 12)
        for key in coefficients:
            a, b = coefficients[key], reference[key]
            np.testing.assert_allclose(a['domain'], b['domain'], atol=1e-13, rtol=0)
            np.testing.assert_allclose(a['coefficients'], b['coefficients'], atol=1e-12, rtol=0)
        for op in chunk.ops:
            if op.kind == 'softmax':
                self.assertEqual(tuple(op.attrs[k] for k in ('steps', 'exp_deg', 'inv_deg', 'step_inv_deg',
                                                             'final_inv_deg0', 'final_inv_iters')),
                                 (2, 11, 31, 15, 31, 1))
            elif op.kind == 'act':
                self.assertEqual(op.attrs['deg'], 31 if op.attrs['fn'] == 'gelu' else 63)
        self.assertEqual(program.producer('s0').attrs['exp_deg'], 7)
        for bad in (dict(chunk_size=0), dict(rsqrt_margin=np.inf), dict(step_domain=(.3, .2)),
                    dict(inv_scale_margin=-1), dict(score_margin=0)):
            with self.assertRaises(ValueError):
                ev.calibrate_full_transformer_program(program, {}, inputs, **bad)
        for bad in ({}, dict(x=x, mask=mask[:-1]), dict(x=x, mask=np.full_like(mask, np.nan))):
            with self.assertRaises(ValueError):
                ev.calibrate_full_transformer_program(program, {}, bad)
        for outside in (-1, 1000):
            with self.assertRaises(ValueError):
                ev._metadata(outside, {}, None, {}, heldout=False)
        with self.assertRaises(ValueError):
            select_stratified_calibration([1000], np.ones((1, 40)), per_tier=1)

    def test_t4_a800_full_model_summary_and_gate(self):
        def sample(i, keys, memory):
            return dict(pred_cipher=i%2, pred_approx=i%2, pred_exact=i%2, label=i%2,
                        logit_rel_l2_vs_approx=.002, logit_rel_l2_vs_exact=.003,
                        full_slot_rel_l2_vs_approx=.002, padding_max_real=1e-8, padding_max_imag=1e-8,
                        max_abs_real=1e-4, max_abs_imag=1e-4, allocated_peak_bytes=memory*2**30,
                        online_execution_ms=7800 if i == 0 and keys == 78 else (4000+i),
                        shared_init_ms=200000., shared_setup_ms=220000., key_generation_ms=keys*450.,
                        rotation_keys=keys, original_tolerance_passed=i == 1,
                        native_boot_instructions=29, host_boot_instructions=0,
                        secret_key_assisted_refresh=False, boot_trace_passed=True)

        arms = {arm: dict(compiled_boots=29, runs={tag: sample(i, keys, memory) for i, tag in enumerate(tags)})
                for arm, keys, memory, tags in ((ev.ARM_DIRECT, 78, 41, ev.VAL_TAGS),
                                                (ev.ARM_HYBRID4, 55, 39, ev.PILOT_TAGS))}
        arms[ev.ARM_DIRECT]['runs']['val_00']['label'] = 1
        report = ev.stage_verdict(arms)
        self.assertEqual(report['status'], 'R22A_A800_COMPLETE')
        self.assertEqual(report['original_tolerance_passed_count'], 2)
        self.assertEqual(report['formal_security'], 'NOT_MET')
        direct = report['summaries'][ev.ARM_DIRECT]
        self.assertEqual((direct['top1'], direct['exact_agreement'], direct['approx_agreement']), (31, 32, 32))
        self.assertEqual(direct['native_boots'], 928)
        self.assertEqual(direct['online_execution_ms']['median'], 4016)
        self.assertEqual(direct['online_execution_ms']['p95'], 4029.5)
        arms[ev.ARM_HYBRID4]['runs']['heldout_short']['padding_max_real'] = 1.1e-5
        self.assertEqual(ev.stage_verdict(arms)['status'], 'R22A_A800_COMPLETE_PARTIAL')
        arms[ev.ARM_HYBRID4]['runs']['cal_0']['secret_key_assisted_refresh'] = True
        with self.assertRaisesRegex(ValueError, 'Incomplete R22a native Boot'):
            ev.stage_verdict(arms)

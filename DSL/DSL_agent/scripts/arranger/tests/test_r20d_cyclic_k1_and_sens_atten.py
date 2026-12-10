"""R20d cyclic convolution, attenuation and release tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.experiments import r20d_cyclic_k1_and_bert_sens_atten_eval as ev
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import _emit
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.gpu_preflight import frozen_plain_forward
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.kernels import conv2d_mux, mux_layout, pack_mux
from arranger.kernels.poly import cheb_fit_even_relu
from arranger.plan import PlanError, s2c_sensitivity_attenuation
from arranger.stage_plan import model_for
from test_r19e_conv_opt_and_lazy_prune import deterministic
from test_r19f_xavg_int_atten import CNN, bind_runtime_plan, cnn_fixture


def _even_cnn():
    source = CNN.replace('deg=127', 'deg=30').replace(
        '    pooled = mean(merged,',
        '    activated2 = act(merged, fn="relu", method="cheb", deg=30, domain=(-2.0,2.0))\n'
        '    pooled = mean(activated2,')
    weights, _, sample = cnn_fixture()
    coefficients = cheb_fit_even_relu(30, 2.0).tolist()
    table = {op.outputs[0]: dict(op_id=op.id, fn='relu', method='cheb', deg=30, domain=(-2., 2.),
                                 coefficients=coefficients)
             for op in parse(source).ops if op.kind == 'act'}
    return source, weights, table, sample


class R20dTest(unittest.TestCase):
    def test_t1_cyclic_k1_conv_equivalence_and_counts(self):
        for ci, legacy, cyclic in ((3, 21, 11), (16, 42, 23)):
            with self.subTest(ci=ci):
                lin = mux_layout(32768, ci, 32, 32, 1)
                weight = deterministic((16, ci, 3, 3), divisor=128)
                image = deterministic((ci, lin.H, lin.W))
                scale = np.linspace(.5, 1.5, 16)
                shift = np.linspace(-.2, .3, 16)
                mock = MockBackend(lin.n)
                mock.bind([pack_mux(image, lin)])
                x = mock.input(0)
                expected, out = conv2d_mux(mock, x, lin, weight, stride=1, scale=scale, shift=shift)
                actual, layout = conv2d_mux(mock, x, lin, weight, stride=1, scale=scale, shift=shift,
                                            factorized=True, cyclic=True)
                self.assertEqual(layout, out)
                np.testing.assert_allclose(actual.value, expected.value, atol=1e-12, rtol=0)
                zero, layout = conv2d_mux(mock, x, lin, np.zeros_like(weight), stride=1, scale=scale, shift=shift,
                                          factorized=True, cyclic=True)
                # The mathematical result of zero convolution is the broadcast shift alone.
                bias = np.broadcast_to(shift[:, None, None], (16, out.H, out.W))
                np.testing.assert_array_equal(zero.value, pack_mux(bias, layout))
                for enabled, rot, depth in ((False, legacy, 2), (True, cyclic, 1)):
                    count = CountBackend(lin.n)
                    value, _ = conv2d_mux(count, count.input(0), lin, weight, stride=1, scale=scale, shift=shift,
                                          factorized=True, cyclic=enabled)
                    count.output([value])
                    stats = count.stats()
                    self.assertEqual((stats['counts']['rot'], stats['max_depth']), (rot, depth))
        for k, stride in ((2, 1), (1, 2)):
            with self.subTest(k=k, stride=stride):
                lin = mux_layout(512, 4, 8, 8, k)
                weight = deterministic((4, 4, 3, 3))
                mock = MockBackend(lin.n)
                mock.bind([pack_mux(deterministic((4, 8, 8)), lin)])
                x = mock.input(0)
                expected, out = conv2d_mux(mock, x, lin, weight, stride=stride, factorized=True)
                value, layout = conv2d_mux(mock, x, lin, weight, stride=stride, factorized=True, cyclic=True)
                self.assertEqual(layout, out)
                np.testing.assert_allclose(value.value, expected.value, atol=1e-12, rtol=0)

    def _audit_cnn(self, root, *, attenuation, latency, cap):
        source, weights, table, sample = _even_cnn()
        profile = PoseidonGpuProfile('s2c_q50p25')
        package = repack_program(source, weights, table, root/'export', scale_mode='s2c_q50p25',
                                 conv_schedule='factorized_cyclic', boot_atten_mode=attenuation,
                                 calibration_inputs=sample, boot_range_cap=cap,
                                 atten_noise_weight=.05, latency_model=latency)
        trace = _emit(package, package.parent/'weights/xavg_probe.npz', root/'trace', ev.RESNET_EVEN30_CYCLIC_VAL32)
        repacked = parse((package/'program.ptdsl').read_text())
        _, expected, _ = frozen_plain_forward(repacked, weights, table, sample)
        actual, _ = _replay_trace(_trace_instructions(trace), _sample_inputs(repacked, sample))
        np.testing.assert_allclose(actual, np.stack([r[0] for r in expected]), atol=1e-12, rtol=0)
        lowered = root/'lowered.mlir'
        runtime = bind_runtime_plan(trace, lowered, profile)
        rows = read(trace.parent/'agent_boot_trace.json')
        self.assertGreater(len(rows), 0)
        self.assertEqual(len(audit_plan(lowered, runtime, profile.spec, rows)), len(rows))
        self.assertEqual(audit_runtime_plan_only(runtime, profile.spec, rows,
                                                bundle=root/'test.bundle')['boot_count'], len(rows))
        return read(package/'config/refresh_plan.json')

    def test_t2_a800_linear_lazy_and_cyclic_repack_audit(self):
        name = 'poseidon_gpu32768_s2c_q50p25'
        lazy = model_for(name, latency_model='a800_linear_lazy')
        linear = model_for(name, latency_model='a800_linear')
        self.assertEqual((lazy.mul_cp_rescale_weight, linear.mul_cp_rescale_weight,
                          model_for(name).mul_cp_rescale_weight), (.15, 1., 1.))
        self.assertEqual(lazy.table, linear.table)
        self.assertLess(lazy.op_latency('mul_cp', 1, 22), linear.op_latency('mul_cp', 1, 22))
        self.assertEqual(lazy.op_latency('mul_cc', 2, 22), linear.op_latency('mul_cc', 2, 22))
        with self.assertRaises(ValueError):
            model_for('qwen48', latency_model='a800_linear_lazy')
        with TemporaryDirectory() as tmp:
            self._audit_cnn(Path(tmp), attenuation='xavg_int', latency='a800_linear_lazy', cap=.12)

    def test_t3_xavg_sens_closed_form_and_repack_audit(self):
        atten = s2c_sensitivity_attenuation
        self.assertEqual(atten(1., .36, 15., 0.), (2, 1))
        self.assertEqual(atten(1., .36, 15., 0., period=4), (4, 4))
        self.assertEqual(atten(.96, .36, .001, 1000., period=4), (16, 4))
        self.assertEqual(atten(.4, .36, 1., 1., allow_above_one=False), (1, 1))
        with self.assertRaises(PlanError):
            atten(1., .36, 1., 1., allow_above_one=False)
        for args in ((float('nan'), .36, 1., 1.), (1., 0., 1., 1.), (1., .36, -1., 1.), (1., .36, 1., -1.)):
            with self.assertRaises(ValueError):
                atten(*args)
        with self.assertRaises(ValueError):
            atten(1., .36, 1., 1., period=3)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = self._audit_cnn(root, attenuation='xavg_sens', latency='profile', cap=.36)
            self.assertEqual(plan['levels']['boot_atten_mode'], 'xavg_sens')
            self.assertTrue(plan['boot_sensitivities'])
            self.assertEqual(len(plan['boot_sensitivities']), plan['boots'])
            source, weights, table, _ = _even_cnn()
            with self.assertRaises(PlanError):
                repack_program(source, weights, table, root/'no-calibration', scale_mode='s2c_q50p25',
                               conv_schedule='factorized_cyclic', boot_atten_mode='xavg_sens',
                               boot_range_cap=.36, atten_noise_weight=.05)

    def test_t4_r20d_split_guard_val03_five_pass_and_gate_logic(self):
        ev.validate_val32_selection('test-09000.records', ev.VAL_INDICES)
        for index in (0, 7999, 8000, 8999, 10000):
            with self.assertRaises(ValueError):
                ev.validate_val32_selection('test-09000.records', [index, *ev.VAL_INDICES[1:]])
        with self.assertRaises(ValueError):
            ev.validate_val32_selection('test-08000.records', ev.VAL_INDICES)
        models = {}
        sample = dict(max_math_error=1e-12, sites_over_0p90=0, max_boot_peak=.16)
        for arm in ev.ARMS:
            bert = arm != ev.RESNET_EVEN30_CYCLIC_VAL32
            tags = ev.BERT_TAGS if bert else ev.VAL_TAGS
            rotate, keys = ev.ROTATIONS[arm]
            boots = 20 if bert else 18
            case = dict(boots=boots, ops=dict(rescalec=380 if bert else 420, rotatec=rotate, mulcc=152),
                        rotation_summary=dict(distinct_offsets=keys, rotation_min_uses=2),
                        alap=dict(avg_rotate_level_after=11., avg_rotate_level_before=21., emitted_encodes=2459),
                        samples={tag: dict(sample) for tag in tags},
                        calibration={i: dict(sample) for i in range(24 if bert else 1)},
                        xavg_sites=18, sumM=715 if bert else 140)
            if not bert:
                for tag, index in zip(tags, ev.VAL_INDICES, strict=True):
                    case['samples'][tag].update(cifar_test_index=index, approx_predicted_class=3, label=3)
            self.assertTrue(all(ev.mac_gate(arm, case).values()))
            case['calibration'][0]['max_boot_peak'] = .506 if bert else .163
            self.assertFalse(ev.mac_gate(arm, case)['calibration'])
            runs = {tag: dict(native_boot_instructions=boots, rotation_keys=keys, online_execution_ms=2500,
                              key_generation_ms=54000, allocated_peak_bytes=40*2**30, original_tolerance_passed=False,
                              rel_l2_real_all_tokens=5e-4, padding_max_real=1e-7, padding_max_imag=0)
                    for tag in tags}
            if bert:
                summary = ev.summarize_bert(runs)
                summary['max_abs_imag'] = 1e-5
                models[arm] = dict(runs=runs, summary=summary)
            else:
                for row in runs.values():
                    row.update(ciphertext_predicted_class=3, label=3, approx_predicted_class=3,
                               exact_predicted_class=3, shared_init_ms=90000, shared_setup_ms=300000,
                               boot_median_ms=34, encode_submission_ms=100000, rel_L2=5e-4,
                               logits_rel_L2=5e-4, max_abs_real=1e-3, max_abs_imag=5e-6,
                               J_real=3, J_imag=.5, logits_max_abs_real=1e-3)
                summary = ev.summarize_val32(runs, 400, 73000)
                for tag in ev.VAL03_EXTRA_TAGS:
                    runs[tag] = dict(runs['val_03'])
                runs[ev.VAL03_EXTRA_TAGS[0]]['rel_L2'] = 1.21e-3
                five = ev.summarize_val03_five_pass(runs)
                self.assertEqual(five['clean_passes'], 4)
                self.assertTrue(five['passed'])
                models[arm] = dict(runs=runs, summary=summary, val03_five_pass=five)
            self.assertEqual(summary['formal_security'], 'NOT_MET')
        self.assertEqual(ev.stage_verdict(models), 'R20D_FULL_PASS')
        model = models[ev.RESNET_EVEN30_CYCLIC_VAL32]
        model['runs'][ev.VAL03_EXTRA_TAGS[1]]['max_abs_imag'] = 1.1e-5
        model['val03_five_pass'] = ev.summarize_val03_five_pass(model['runs'])
        self.assertEqual(model['val03_five_pass']['clean_passes'], 3)
        self.assertEqual(ev.stage_verdict(models), 'R20D_A800_COMPLETE_PARTIAL')

"""R20c deterministic arithmetic, plan and evaluation conformance."""

import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.experiments import r20c_even_relu_bsgs_and_bert_q50_eval as r20c
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.gpu_preflight import frozen_plain_forward
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.kernels import KernelError, conv2d_mux, downsample_pad_mux, mean_mux, mux_layout, pack_mux
from arranger.kernels.poly import act_cheb, cheb_eval, cheb_fit, cheb_fit_even_relu
from arranger.kernels.slots import accumulate
from arranger.stage_plan import model_for
from test_r19f_xavg_int_atten import CNN, bind_runtime_plan, cnn_fixture


class R20cTest(unittest.TestCase):
    def test_t1_even_cheb_eval_and_wls_relu_fitter(self):
        coef = cheb_fit_even_relu(30, 8.44)
        self.assertEqual((len(coef), coef.dtype, coef[1]), (31, np.float64, 8.44/2))
        self.assertTrue(np.all(coef[3::2] == 0))
        for deg, bound, alpha in ((31, 1, .1), (2, 1, .1), (256, 1, .1), (4, 0, .1),
                                  (4, 1, 0), (4, float('inf'), .1), (4, 1, float('nan'))):
            with self.subTest(deg=deg, bound=bound, alpha=alpha), self.assertRaises(KernelError):
                cheb_fit_even_relu(deg, bound, alpha=alpha)

        x = np.linspace(-1, 1, 256)
        exported = dict(np=np, KernelError=KernelError, accumulate=accumulate)
        exec(inspect.getsource(cheb_eval), exported)
        for deg in (30, 62):
            with self.subTest(deg=deg):
                coeffs = cheb_fit_even_relu(deg, 8.44)
                expected = np.polynomial.chebyshev.chebval(x, coeffs)
                mock = MockBackend(len(x))
                mock.bind([x])
                mock.output([cheb_eval(mock, mock.input(0), coeffs)])
                for result in (cheb_eval(None, x, coeffs), mock.outputs[0],
                               exported['cheb_eval'](None, x, coeffs)):
                    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
        with self.assertRaises(KernelError):
            cheb_eval(None, x, [2., 0., 0., 0., 0.])

        baseline = CountBackend(len(x))
        baseline.output([act_cheb(baseline, baseline.input(0), 'relu', 31, (-8.44, 8.45))])
        forced_shift = CountBackend(len(x))
        u = forced_shift.input(0)*(1/8.44) + 0.0
        forced_shift.output([cheb_eval(forced_shift, u, coef)])
        folded = CountBackend(len(x))
        folded.output([act_cheb(folded, folded.input(0), 'relu', 30, (-8.44, 8.44), coefficients=coef)])
        for backend, expected in ((baseline, (11, 29)), (folded, (8, 14))):
            count = backend.stats()['counts']
            self.assertEqual((count['mul_cc'], count['mul_cp']), expected)
        self.assertEqual(folded.stats()['counts']['add']+1, forced_shift.stats()['counts']['add'])

    def test_t2_bsgs_downsample_and_mean_mux_equivalence(self):
        for dims, pad, old, new in (((32768, 16, 32, 32, 1), 8, 37, 9),
                                    ((32768, 32, 16, 16, 2), 16, 50, 10)):
            with self.subTest(dims=dims):
                lin = mux_layout(*dims)
                image = np.linspace(-1, 1, lin.C*lin.H*lin.W).reshape(lin.C, lin.H, lin.W)
                mock = MockBackend(lin.n)
                mock.bind([pack_mux(image, lin)])
                x = mock.input(0)
                standard, out = downsample_pad_mux(mock, x, lin, pad, pad)
                value, layout = downsample_pad_mux(mock, x, lin, pad, pad, factorized=True)
                self.assertEqual(out, layout)
                np.testing.assert_allclose(standard.value, value.value, rtol=0, atol=1e-12)
                legacy = CountBackend(lin.n)
                weight = np.zeros((lin.C+2*pad, lin.C, 1, 1))
                channels = np.arange(lin.C)
                weight[channels+pad, channels, 0, 0] = 1
                legacy.output([conv2d_mux(legacy, legacy.input(0), lin, weight, stride=2, factorized=True)[0]])
                improved = CountBackend(lin.n)
                improved.output([downsample_pad_mux(improved, improved.input(0), lin, pad, pad, factorized=True)[0]])
                for backend, rotations, depth in ((legacy, old, 2), (improved, new, 1)):
                    stats = backend.stats()
                    self.assertEqual((stats['counts']['rot'], stats['max_depth']), (rotations, depth))

        for dims in ((16384, 64, 8, 8, 4), (256, 4, 4, 4, 1), (256, 8, 2, 2, 2)):
            with self.subTest(dims=dims):
                lin = mux_layout(*dims)
                image = np.linspace(-1, 1, lin.C*lin.H*lin.W).reshape(lin.C, lin.H, lin.W)
                mock = MockBackend(lin.n)
                mock.bind([pack_mux(image, lin)])
                x = mock.input(0)
                standard, out = mean_mux(mock, x, lin)
                value, layout = mean_mux(mock, x, lin, factorized=True)
                self.assertEqual(out, layout)
                np.testing.assert_allclose(standard.value, value.value, rtol=0, atol=1e-12)
                if lin.C == 64:
                    for factorized, expected in ((False, 21), (True, 12)):
                        count = CountBackend(lin.n)
                        count.output([mean_mux(count, count.input(0), lin, factorized=factorized)[0]])
                        self.assertEqual(count.stats()['counts']['rot'], expected)

    def test_t3_a800_linear_latency_model_and_repack_dual_audit(self):
        profile = PoseidonGpuProfile('s2c_q50p25')
        default_table = model_for(profile.name).table
        linear = model_for(profile.name, latency_model='a800_linear')
        self.assertTrue(np.all(np.diff(linear.table['rotate_single']) > 0))
        self.assertEqual(linear.boot_us, 34200.0)
        self.assertEqual(model_for(profile.name).table, default_table)
        for name, choice in ((profile.name, 'invalid'), ('qwen48', 'a800_linear')):
            with self.assertRaises(ValueError):
                model_for(name, latency_model=choice)

        source = CNN.replace('deg=127', 'deg=30').replace(
            '    pooled = mean(merged,',
            '    activated2 = act(merged, fn="relu", method="cheb", deg=30, domain=(-2.0,2.0))\n'
            '    pooled = mean(activated2,')
        weights, _, sample = cnn_fixture()
        coefficients = cheb_fit_even_relu(30, 2.0).tolist()
        program = parse(source)
        table = {op.outputs[0]: dict(op_id=op.id, fn='relu', method='cheb', deg=30,
                                     domain=(-2., 2.), coefficients=coefficients)
                 for op in program.ops if op.kind == 'act'}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = repack_program(source, weights, table, root/'export', scale_mode='s2c_q50p25',
                                     calibration_inputs=sample, conv_schedule='factorized', boot_atten_mode='xavg_int',
                                     boot_range_cap=.12, atten_noise_weight=.05, latency_model='a800_linear')
            trace = r20c._emit(package, package.parent/'weights/xavg_probe.npz', root/'trace', r20c.RESNET_EVEN30_VAL32)
            repacked = parse((package/'program.ptdsl').read_text())
            _, expected, _ = frozen_plain_forward(repacked, weights, table, sample)
            actual, _ = _replay_trace(_trace_instructions(trace), _sample_inputs(repacked, sample))
            np.testing.assert_allclose(actual, np.stack([row[0] for row in expected]), rtol=0, atol=1e-12)
            lowered = root/'lowered.mlir'
            plan = bind_runtime_plan(trace, lowered, profile)
            evidence = read(trace.parent/'agent_boot_trace.json')
            self.assertGreater(len(evidence), 0)
            self.assertEqual(len(audit_plan(lowered, plan, profile.spec, evidence)), len(evidence))
            self.assertEqual(audit_runtime_plan_only(plan, profile.spec, evidence,
                                                    bundle=root/'test.bundle')['boot_count'], len(evidence))

    def test_t4_r20c_split_guard_and_gate_logic(self):
        for size in (32, 1000):
            indices = range(9000, 9000+size)
            r20c.validate_heldout_selection('test-09000.records', indices, size=size)
            for index in (0, 7999, 8000, 8999, 10000):
                with self.assertRaises(ValueError):
                    r20c.validate_heldout_selection('test-09000.records', [index, *indices[1:]], size=size)
            with self.assertRaises(ValueError):
                r20c.validate_heldout_selection('test-08000.records', indices, size=size)
        models = {}
        sample = dict(max_math_error=1e-12, sites_over_0p90=0, max_boot_peak=.16)
        for arm in r20c.ARMS:
            bert = arm != r20c.RESNET_EVEN30_VAL32
            tags = r20c.BERT_TAGS if bert else r20c.VAL_TAGS
            rotate, keys = r20c.ROTATIONS[arm]
            boots = 22 if bert else 19
            case = dict(boots=boots, ops=dict(rescalec=384 if bert else 471, rotatec=rotate, mulcc=152),
                        rotation_summary=dict(distinct_offsets=keys, rotation_min_uses=2),
                        alap=dict(avg_rotate_level_after=12., avg_rotate_level_before=21., emitted_encodes=2020),
                        samples={tag: dict(sample) for tag in tags},
                        calibration={i: dict(sample) for i in range(24 if bert else 1)})
            if not bert:
                case.update(val1000=dict(even30_top1_correct=925, even30_exact_agreement=985,
                                         even30_vs_exact_rel_l2_median=.0954), xavg_sites=19, sumM=120)
                for tag, index in zip(tags, r20c.VAL_INDICES, strict=True):
                    case['samples'][tag].update(cifar_test_index=index, approx_predicted_class=1, label=1)
            self.assertTrue(all(r20c.mac_gate(arm, case).values()))
            case['calibration'][0]['max_boot_peak'] = .163
            self.assertFalse(r20c.mac_gate(arm, case)['calibration'])
            runs = {tag: dict(native_boot_instructions=boots, rotation_keys=keys, online_execution_ms=2500,
                              key_generation_ms=80000, allocated_peak_bytes=40*2**30, original_tolerance_passed=False,
                              rel_l2_real_all_tokens=5e-4, padding_max_real=1e-7, padding_max_imag=0)
                    for tag in tags}
            if bert:
                summary = r20c.summarize_bert(runs)
            else:
                for row in runs.values():
                    row.update(ciphertext_predicted_class=1, label=1, approx_predicted_class=1,
                               exact_predicted_class=1, shared_init_ms=90000, shared_setup_ms=300000,
                               boot_median_ms=34, encode_submission_ms=100000, rel_L2=5e-4,
                               logits_rel_L2=5e-4, max_abs_real=1e-3, max_abs_imag=5e-6,
                               J_real=3, J_imag=.5, logits_max_abs_real=1e-3)
                summary = r20c.summarize_val32(runs, 400, 73000)
            self.assertEqual(summary['formal_security'], 'NOT_MET')
            models[arm] = dict(runs=runs, summary=summary)
        self.assertEqual(r20c.stage_verdict(models), 'R20C_FULL_PASS')
        models[r20c.RESNET_EVEN30_VAL32]['summary']['rel_L2']['max'] = 1.21e-3
        self.assertEqual(r20c.stage_verdict(models), 'R20C_A800_COMPLETE_PARTIAL')

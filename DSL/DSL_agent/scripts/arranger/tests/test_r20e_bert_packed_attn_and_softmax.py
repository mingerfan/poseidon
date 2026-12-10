"""R20e packed attention, calibration probes and exact-reference gate tests."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends import CountBackend, MockBackend
from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r20e_bert_packed_attn_and_softmax_eval as ev
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions, read
from arranger.experiments.r19b_bert_multitoken_eval import _sample_inputs
from arranger.experiments.r20c_even_relu_bsgs_and_bert_q50_eval import _emit
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.gpu_preflight import frozen_plain_forward
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.transformer_package import points
from arranger.kernels import transformer as tr
from arranger.kernels.layout import FlatLayout, MultiScoreLayout, MultiTokenLayout, pack_flat, pack_sequence
from test_r19b_multi_token import bind, wave
from test_r19f_xavg_int_atten import bind_runtime_plan


MINI = '''@fhe.program(slots=4096, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def r20e_probe(x: Cipher[1,8,32], key_mask: Mask[1,8]):
    v0 = pack(x, layout="multi_token")
    v1 = pack(key_mask, layout="flat")
    v2 = linear(v0, w=W["arbitrary_projection"])
    v3 = matmul(v0, v2, transpose_b=True, heads=2, kv_heads=2, scale=0.25)
    v4 = softmax(v3, mask=v1, exp_method="cheb", exp_domain=(-0.5,0.5), exp_deg=7, inv_method="remez", inv_domain=(0.01,12.0), inv_deg=15, inv_fit="relative")
    v5 = matmul(v4, v2, transpose_b=False, heads=2, kv_heads=2)
    return v5
'''


class R20eTest(unittest.TestCase):
    def test_t1_packed4_matmul_and_bsgs_mask_equivalence_and_counts(self):
        geometries = (
            (32768, 40, 2, 2, 64, 256, 'all', None),
            (32768, 40, 2, 2, 64, 256, 'causal', .125),
            (32768, 37, 2, 2, 64, 256, 'all', None),
            (32768, 37, 2, 2, 64, 256, 'causal', None),
            (8192, 5, 2, 2, 16, 64, 'all', None),
            (32768, 24, 4, 2, 32, 256, 'causal', None),
            (32768, 39, 4, 2, 32, 256, 'all', None),
            (2048, 24, 2, 2, 32, 128, 'all', None),
            (32768, 40, 2, 2, 64, 256, 'all', 0.0),
        )
        for n, length, heads, kv, dh, stride, keep, scale in geometries:
            with self.subTest(n=n, length=length, heads=heads, kv=kv, dh=dh, keep=keep, scale=scale):
                q_layout = MultiTokenLayout(n, length, heads*dh, stride)
                k_layout = MultiTokenLayout(n, length, kv*dh, stride)
                width = q_layout.tokens_per_ct*q_layout.token_groups
                score = MultiScoreLayout(n, length, heads, length, stride, max(dh, 1 << (width-1).bit_length()))
                right = pack_sequence(wave((length, kv*dh), 37), k_layout)
                for transpose, left_layout, left in (
                    (True, q_layout, pack_sequence(wave((length, heads*dh), 41), q_layout)),
                    (False, score, pack_sequence(wave((heads, length, length), 43), score)),
                ):
                    outputs = []
                    for packed in (False, True):
                        mock = MockBackend(n)
                        inputs = bind(mock, left+right)
                        result, layout = tr._multi_matmul(
                            mock, inputs[:len(left)], left_layout, inputs[len(left):], k_layout,
                            transpose, heads, kv, scale, keep, packed=packed)
                        outputs.append((layout, np.stack([value.value for value in result])))
                        if (n, length, keep, scale) == (32768, 40, 'all', None):
                            count = CountBackend(n)
                            xs = [count.input(i) for i in range(len(inputs))]
                            values, _ = tr._multi_matmul(
                                count, xs[:len(left)], left_layout, xs[len(left):], k_layout,
                                transpose, heads, kv, scale, keep, packed=packed)
                            count.output(values)
                            counts = count.stats()['counts']
                            self.assertEqual(tuple(counts[k] for k in ('mul_cc', 'mul_cp', 'rot')),
                                             (40, 40, 319) if not packed else (10, 15, 87) if transpose else (10, 12, 86))
                    self.assertEqual(outputs[0][0], outputs[1][0])
                    np.testing.assert_allclose(outputs[0][1], outputs[1][1], atol=1e-12, rtol=0)

                mask_layout = FlatLayout(n, length)
                packed_mask = pack_flat((np.arange(length) % 3 != 0).astype(float), mask_layout)
                for group in range(score.token_groups):
                    values = []
                    for bsgs in (False, True):
                        b = MockBackend(n)
                        values.append(tr._multi_attention_mask(b, score, group, bind(b, [packed_mask]), mask_layout,
                                                              bsgs=bsgs).value)
                        if (n, length, keep, scale) == (32768, 40, 'all', None):
                            count = CountBackend(n)
                            count.output([tr._multi_attention_mask(count, score, group, [count.input(0)],
                                                                  mask_layout, bsgs=bsgs)])
                            stats = count.stats()
                            self.assertEqual((stats['counts']['rot'], stats['max_depth']), (13 if bsgs else 41, 1))
                    np.testing.assert_allclose(values[0], values[1], atol=1e-12, rtol=0)

    def test_t2_compact_softmax_program_and_repack_audit(self):
        program = parse(MINI)
        weights = {'arbitrary_projection': np.eye(32, dtype=np.float64)+wave((32, 32), 43)*.15}
        cal = dict(x=wave((1, 8, 32), 19), key_mask=np.array([[1, 1, 1, 0, 1, 1, 0, 1.]], dtype=float))
        table = points(program)
        compact, fitted, diagnostics = ev.compact_softmax_program(program, weights, table, cal)
        softmax = next(op for op in compact.ops if op.kind == 'softmax')
        self.assertEqual(tuple(softmax.attrs[k] for k in ('steps', 'exp_deg', 'inv_deg', 'step_inv_deg',
                                                         'final_inv_deg0', 'final_inv_iters')), (2, 11, 31, 15, 31, 1))
        self.assertEqual({k: len(v['coefficients']) for k, v in fitted.items()},
                         {'v4::exp': 12, 'v4::inv': 32, 'v4::step_inv': 16, 'v4::final_inv': 32})
        self.assertEqual(set(diagnostics), {'v4'})
        self.assertEqual(program.producer('v4').attrs['steps'], 0)
        self.assertEqual(set(table), {'v4::exp', 'v4::inv'})
        for overrides in (dict(score_margin=-.1), dict(inv_scale_margin=1), dict(step_domain=(1., .5)),
                          dict(final_domain=(0., 1.)), dict(score_margin=np.inf)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                ev.compact_softmax_program(program, weights, table, cal, **overrides)
        no_softmax = replace(program, ops=tuple(op for op in program.ops if op.kind != 'softmax'))
        with self.assertRaises(ValueError):
            ev.compact_softmax_program(no_softmax, weights, table, cal)

        # The slot geometry is calibrated at 4096. Repack requires its frozen
        # CPU interchange header (16384 slots), then emits at 32768 slots.
        source = print_program(replace(compact, header=replace(compact.header, slots=16384)))
        profile = PoseidonGpuProfile('s2c_q50p25')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = repack_program(source, weights, fitted, root/'export', scale_mode='s2c_q50p25',
                                     token_layout='multi_token', boot_atten_mode='xavg_sens',
                                     boot_range_cap=.36, atten_noise_weight=.05, calibration_inputs=cal)
            trace = _emit(package, package.parent/'weights/r20e_probe.npz', root/'trace', ev.BERT_PACKED_SOFTMAX_DIRECT)
            repacked = parse((package/'program.ptdsl').read_text())
            _, output, _ = frozen_plain_forward(repacked, weights, fitted, cal)
            actual, _ = _replay_trace(_trace_instructions(trace), _sample_inputs(repacked, cal))
            np.testing.assert_allclose(actual, np.stack([r[0] for r in output]), atol=1e-12, rtol=0)
            rows = read(trace.parent/'agent_boot_trace.json')
            lowered = root/'lowered.mlir'
            runtime = bind_runtime_plan(trace, lowered, profile)
            self.assertGreater(len(rows), 0)
            self.assertEqual(len(audit_plan(lowered, runtime, profile.spec, rows)), len(rows))
            self.assertEqual(audit_runtime_plan_only(runtime, profile.spec, rows,
                                                    bundle=root/'test.bundle')['boot_count'], len(rows))

    def test_t3_r20e_mac_gate_exact_ref_and_stage_verdict(self):
        point_names = ['softmax::'+role for role in ev.SOFTMAX_ROLES]

        def quality_sample():
            return dict(domains={key: dict(out_of_domain=0) for key in point_names},
                        new_vs_exact=dict(all=.0018, active=.0018), frozen_vs_exact=dict(all=.00181, active=.00181))

        models = {}
        for arm in ev.ARMS:
            boots, mulcc, rescale, rotate, keys = ev.GRAPH[arm]
            sample = dict(max_math_error=1e-12, max_boot_peak=.50, sites_over_0p90=0)
            case = dict(boots=boots, ops=dict(mulcc=mulcc, rescalec=rescale, rotatec=rotate),
                        rotation_summary=dict(distinct_offsets=keys, rotation_min_uses=2),
                        alap=dict(avg_rotate_level_before=22., avg_rotate_level_after=14.),
                        samples={tag: dict(sample) for tag in ev.BERT_TAGS},
                        calibration={i: dict(sample) for i in range(24)}, sumM=190)
            quality = dict(calibration={i: quality_sample() for i in range(24)},
                           evaluation={tag: quality_sample() for tag in ev.BERT_TAGS},
                           points=point_names, calibration_active_median=.0018, calibration_active_max=.0019)
            self.assertTrue(all(ev.mac_gate(arm, case, quality).values()))
            case['calibration'][0]['max_boot_peak'] = .506
            case['ops']['mulcc'] -= 1
            gate = ev.mac_gate(arm, case, quality)
            self.assertFalse(gate['graph'])
            self.assertFalse(gate['calibration'])
            if arm != ev.BERT_PACKED_FROZEN_DIRECT:
                quality['evaluation']['heldout_mid']['domains'][point_names[0]]['out_of_domain'] = 1
                quality['evaluation']['heldout_mid']['new_vs_exact']['active'] = .0023
                gate = ev.mac_gate(arm, case, quality)
                self.assertFalse(gate['domains'])
                self.assertFalse(gate['plain_alignment'])

            runs = {tag: dict(native_boot_instructions=boots, rotation_keys=keys, online_execution_ms=1700,
                              key_generation_ms=33000, allocated_peak_bytes=35*2**30, original_tolerance_passed=False,
                              rel_l2_real_all_tokens=6e-4, padding_max_real=1e-7, padding_max_imag=0,
                              rel_l2_vs_exact_all_tokens=.0018, rel_l2_vs_exact_active_tokens=.0018,
                              max_abs_imag=1e-5) for tag in ev.BERT_TAGS}
            summary = ev._summarize(runs)
            models[arm] = dict(runs=runs, summary=summary)
            self.assertEqual(summary['formal_security'], 'NOT_MET')
        self.assertEqual(ev.stage_verdict(models), 'R20E_FULL_PASS')
        models[ev.BERT_PACKED_SOFTMAX_DIRECT]['summary']['heldout_vs_exact_rel_l2_median'] = .0021
        self.assertEqual(ev.stage_verdict(models), 'R20E_A800_COMPLETE_PARTIAL')

        exact = np.ones((40, 128))
        active = np.arange(40) % 2 == 0
        slots = np.zeros((128, 256))
        slots[:40, :128] = exact + np.where(active[:, None], .25, .50)
        info = ev.exact_reference_metrics(slots.reshape(-1), dict(
            exact_output=exact, attention_mask=active, tokens=20, frozen_approx_vs_exact_rel_l2_all=.0018))
        self.assertAlmostEqual(info['rel_l2_vs_exact_all_tokens'], np.sqrt((.25**2 + .50**2)/2))
        self.assertEqual(info['rel_l2_vs_exact_active_tokens'], .25)

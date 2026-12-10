"""Directed checks for the deep-block cross-layer experiment."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.dsl.parser import parse
from arranger.dsl.printer import print_program
from arranger.experiments import r24a_qwen2_0p5b_deep_cross_layer_eval as ev
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _rebind_ideal_tape
from arranger.experiments.r20e_bert_packed_attn_and_softmax_eval import _table_evaluator
from arranger.experiments.r23a_qwen2_0p5b_layer0_attn_eval import OUTPUT_NAMES, VALID_SLOTS
from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import COSINE, L2, _outputs, _packed
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.template_reuse import capture_package_template, rebind_compiled_template
from arranger.lower import pack_inputs
from arranger.transformer_tensor import run
from test_r19f_xavg_int_atten import bind_runtime_plan
from test_r23b_qwen2_0p5b_layer0_mlp import _synthetic


class R24aTests(unittest.TestCase):
    def test_t1_rebind_different_domains_coefficients_and_weights(self):
        from arranger.experiments.r23b_qwen2_0p5b_layer0_mlp_eval import NORM, split_weights
        from arranger.kernels.layout import MultiTokenLayout, unpack_sequence

        weights, inputs = _synthetic()
        first, second = list(split_weights(weights, hidden=16, shard_width=8))[:2]
        for bound in (first, second):
            bound['layer.post_attention_layernorm.weight'] = bound.pop(NORM)
        second['layer.post_attention_layernorm.weight'] = second['layer.post_attention_layernorm.weight'] * 1.03
        p = parse(print_program(ev._mlp_program((.005, .12), (-2., 2.5), length=4, width=16)))
        q = parse(print_program(ev._mlp_program((.006, .13), (-2.1, 2.6), length=4, width=16)))
        a, b = frozen_table(p), frozen_table(q)
        self.assertNotEqual(a, b)
        sample = {k: v[:1] for k, v in inputs.items()}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = repack_program(print_program(p), first, a, root/'export',
                                     scale_mode='s2c_q50p25', token_layout='multi_token',
                                     calibration_inputs=sample, boot_atten_mode='xavg_sens', boot_range_cap=.36)
            raw_weights, = (package.parent/'weights').glob('*.npz')
            target_weights = root/'target.npz'
            np.savez(target_weights, **second)
            target = ev.build_rebind_package(package, print_program(q), b, root/'target')
            paths = [f.relative_to(package) for f in package.rglob('*') if f.is_file()]
            changed = {str(f) for f in paths if (package/f).read_text() != (target/f).read_text()}
            self.assertEqual(changed, {'program.ptdsl', f'{p.name}/model.py', 'config/approximations.json'})
            baseline = capture_package_template(package, raw_weights, **ev.TEMPLATE)
            target_cap = capture_package_template(target, target_weights, **ev.TEMPLATE)
            self.assertEqual(baseline['structure_signature'], target_cap['structure_signature'])
            self.assertEqual(baseline['earth_boots'], target_cap['earth_boots'])

            trace = root/'trace'
            subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights', str(raw_weights),
                            '--output-dir', str(trace), '--s2c-lazy-rescale', '--s2c-alap-levels', '--rotation-policy',
                            'hybrid', '--rotation-min-uses', '8'], check=True, capture_output=True)
            mlir = trace/'trace_model.mlir.gz'
            compiled = root/'test.runtime-plan.json'
            ev.write(compiled, bind_runtime_plan(mlir, root/'lowered.mlir', PoseidonGpuProfile('s2c_q50p25')))
            rebound = rebind_compiled_template(compiled, baseline['structure_signature'], target, target_weights,
                                              root/'rebound', audit=True, **ev.TEMPLATE)
            self.assertTrue((rebound['bundle_dir']/'data.bin').is_file())
            self.assertEqual(ev.read(root/'rebound/runtime-plan-only-audit.json')['boot_count'], rebound['boot_count'])
            tape = _trace_instructions(mlir)
            left, right = baseline['encode_payloads'], target_cap['encode_payloads']
            ev._template_payloads(tape, root/'constants.f64')
            streamed, count = ev._rebound_tape((tape[0], tape[2], tape[3]), target_cap, root/'constants.f64')
            self.assertEqual(count, sum(bool(np.any(x != y)) for x, y in zip(left, right, strict=True)))
            self.assertGreater(count, 0)
            original = _rebind_ideal_tape(tape, left, right)
            target_program = parse((target/'program.ptdsl').read_text())
            packed = [row[0] for row in pack_inputs(target_program, [sample['hidden']])]
            result, _ = _replay_trace(streamed, packed)
            np.testing.assert_array_equal(result, _replay_trace(original, packed)[0])
            output = unpack_sequence(result, MultiTokenLayout(ev.SLOTS, 4, 16, 32))
            np.testing.assert_allclose(output, run(q, second, sample, point_evaluator=_table_evaluator(b))[0],
                                       atol=1e-12, rtol=0)
            with self.assertRaises(FileExistsError):
                ev.build_rebind_package(package, print_program(q), b, target)
            with self.assertRaisesRegex(ValueError, 'program name'):
                ev.build_rebind_package(package, print_program(q).replace(f'def {p.name}(', 'def wrong('),
                                        b, root/'invalid')

    def test_t2_massive_activation_and_attention_delta(self):
        from arranger.kernels import approx

        variances = np.geomspace(.25, 750., 256)
        attrs = dict(fn='rsqrt', method='newton', deg0=31, iters=4, domain=(.25, 750.), fit='relative')
        inverse = approx.activation(None, variances, attrs)
        self.assertLess(float(np.max(np.abs(inverse * np.sqrt(variances)-1))), 1e-4)

        coord = np.arange(ev.LENGTH * ev.WIDTH).reshape(ev.LENGTH, ev.WIDTH)
        x = 3.0 + .1 * np.sin(coord)
        delta = .1 + .02 * np.cos(coord)
        approximation = x + delta
        true = x + delta * 1.1
        result = _packed(x + delta * 1.01)
        imag = np.zeros_like(result)
        result[~VALID_SLOTS] = 2e-7
        imag[~VALID_SLOTS] = 3e-7
        fixture = dict(expected_outputs=_outputs(_packed(approximation)))
        decoded = dict(slots_per_output=ev.SLOTS, outputs=[
            dict(name=name, real=r, imaginary=i) for name, r, i in zip(OUTPUT_NAMES, result, imag, strict=True)])
        sample = dict(tokens=4, active_tokens=[0, 1, 2, 3])
        scores = ev.score_attention_with_delta(fixture, decoded, true, sample, x)
        self.assertLess(scores['residual']['all_l2_vs_approx'], scores['delta']['all_l2_vs_approx'])
        self.assertAlmostEqual(scores['delta']['all_l2_vs_approx'], .01)
        self.assertAlmostEqual(scores['delta']['active_l2_vs_exact'], .09 / 1.1)
        self.assertAlmostEqual(scores['delta']['active_cosine_vs_exact'], 1.0)
        for row in scores.values():
            self.assertAlmostEqual(row['padding_max_real'], 2e-7)
            self.assertAlmostEqual(row['padding_max_imag'], 3e-7)
        with self.assertRaisesRegex(ValueError, 'residual input shape'):
            ev.score_attention_with_delta(fixture, decoded, true, sample, x[:1])

    def test_t3_stage_verdict(self):
        signatures = {arm: f'{arm}-signature' for arm in ev.ARMS}
        arms = {}
        pure = dict({k: 1e-5 for k in L2}, **{k: 1.0 for k in COSINE},
                    padding_max_real=0., padding_max_imag=0., max_abs_imag=2e-6, rel_max_imag=1e-6)
        for arm in ev.ARMS:
            boots, keys = ev.GRAPH[arm][0], ev.GRAPH[arm][4]
            arms[arm] = {}
            for lid in ev.LAYERS[arm]:
                comp = dict(hecate_opt_invocations=int(lid == 19), boot_count=boots, encode_count=ev.ENCODES[arm],
                            bundle_id=f'{arm}-{lid}', structure_signature=signatures[arm], boot_contract_match=True,
                            changed_blobs=ev.MIN_CHANGED[arm], total_compile_and_audit_s=45.,
                            rebind_and_audit_wall_s=6.)
                row = dict(pure, native_boot_instructions=boots, host_boot_instructions=0,
                           secret_key_assisted_refresh=False, boot_trace_passed=True, rotation_keys=keys,
                           shared_init_ms=500, shared_setup_ms=1000, key_generation_ms=200,
                           online_execution_ms=2100., allocated_peak_bytes=35*2**30,
                           original_tolerance_passed=lid==19, delta=dict(pure))
                arms[arm][f'layer_{lid}'] = dict(compilation=comp, runs={tag: deepcopy(row) for tag in ev.REP4_TAGS})
        result = ev.stage_verdict(arms, signatures)
        self.assertEqual((result['status'], result['samples'], result['native_boots'],
                          result['original_tolerance_passed_count'], result['formal_security']),
                         ('R24A_A800_COMPLETE', 28, 552, 8, 'NOT_MET'))
        self.assertEqual([result['templates'][arm]['rebinds'] for arm in ev.ARMS], [3, 2])
        for kind in ('update', 'latency', 'memory', 'speedup'):
            modified = deepcopy(arms)
            layer = modified[ev.ARM_ATTN]['layer_17']
            for row in layer['runs'].values():
                if kind == 'update':
                    row['delta']['all_l2_vs_exact'] = .03
                elif kind == 'latency':
                    row['online_execution_ms'] = 6100.
                elif kind == 'memory':
                    row['allocated_peak_bytes'] = 57 * 2**30
            if kind == 'speedup':
                modified[ev.ARM_ATTN]['layer_19']['compilation']['total_compile_and_audit_s'] = 15.
            self.assertEqual(ev.stage_verdict(modified, signatures)['status'], 'R24A_A800_COMPLETE_PARTIAL')
        for field, value in (('hecate_opt_invocations', 1), ('boot_contract_match', False),
                             ('bundle_id', f'{ev.ARM_ATTN}-19')):
            modified = deepcopy(arms)
            modified[ev.ARM_ATTN]['layer_20']['compilation'][field] = value
            with self.assertRaisesRegex(ValueError, 'binding evidence'):
                ev.stage_verdict(modified, signatures)

    def test_t4_lazy_compute_entry(self):
        script = f"""
import sys
import {ev.__name__}
for name in ('arranger.export.gpu', 'arranger.transformer_tensor',
             'arranger.experiments.r15a_gpu_replan_eval'):
    assert name not in sys.modules, name
"""
        subprocess.run([sys.executable, '-B', '-c', script], check=True, capture_output=True)
        for command in ('mac', 'a800'):
            result = subprocess.run([sys.executable, '-B', '-m', ev.__name__, command],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('required', result.stderr)


if __name__ == '__main__':
    unittest.main()

import unittest
import math

import numpy as np

from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.poseidon_gpu_fixture import _audit_allowed_physical_changes, summarize_paired_runs
from arranger.export.poseidon_gpu_scale import ReductionScale, _Emitter, _Value
from arranger.export.poseidon_gpu_search import (
    BOOT_GAIN_CANDIDATES,
    BOOT_INPUT_SCALE_PROBES,
    HeadroomReport,
    check_native_boot_input,
    compute_runtime_plan_headroom,
    plan_boot_input_scale_alignment,
    plan_boot_scalar_gains,
    verify_joint_level_plan,
)


def runtime_graph(edges, outputs):
    levels = {'input': 22}
    steps = []
    boots = []
    for ordinal, (op, inputs, output, level) in enumerate(edges):
        levels[output] = level
        steps.append(dict(kind='compute', op=op, inputs=inputs, output=output, ordinal=ordinal))
        if op == 'boot':
            boots.append(dict(agent_node=ordinal, input_id=inputs[0], output_id=output))
    plan = dict(values=[dict(id=value, kind='ciphertext', level=level)
                        for value, level in levels.items()],
                external_inputs=['input'], initialization=[], execution=steps,
                finalization=[], final_outputs=outputs)
    return plan, boots


class BootErrorTests(unittest.TestCase):
    def test_multi_prime_rescale_headroom(self):
        plan, boots = runtime_graph([
            ('boot', ['input'], 'start', 21),
            ('rescale', ['start'], 'finish', 18),
        ], ['finish'])
        report = compute_runtime_plan_headroom(plan, boots, max_output_drop=0)
        self.assertEqual(report.headroom_strict, {0: 0})
        self.assertEqual(report.headroom_legal, {0: 0})

    def test_shared_value_boot_and_bypass(self):
        plan, boots = runtime_graph([
            ('boot', ['input'], 'shared', 21),
            ('mod_switch', ['shared'], 'boot_input', 18),
            ('boot', ['boot_input'], 'next', 22),
            ('rescale', ['shared'], 'bypass', 18),
        ], ['next', 'bypass'])
        report = compute_runtime_plan_headroom(plan, boots, max_output_drop=0)
        self.assertEqual(report.headroom_strict[0], 0)
        self.assertEqual(report.headroom_legal[0], 0)
        direct, boots = runtime_graph([
            ('boot', ['input'], 'shared', 21),
            ('boot', ['shared'], 'next', 22),
            ('rescale', ['shared'], 'bypass', 18),
        ], ['next', 'bypass'])
        report = compute_runtime_plan_headroom(direct, boots, max_output_drop=0)
        self.assertEqual(report.headroom_strict[0], 0)
        self.assertEqual(report.headroom_legal[0], 0)

    def test_max_boot_drop_and_output_contract(self):
        plan, boots = runtime_graph([
            ('boot', ['input'], 'start', 22),
            ('rescale', ['start'], 'level18', 18),
            ('boot', ['level18'], 'level22', 22),
            ('rescale', ['level22'], 'level4', 4),
            ('boot', ['level4'], 'last', 22),
            ('rescale', ['last'], 'finish', 2),
        ], ['finish'])
        result = verify_joint_level_plan(plan, boots, {0, 4})
        self.assertEqual(result, {2: {'input_level': 17}, '__outputs__': {'finish': 1}})
        with self.assertRaisesRegex(ValueError, 'Boot 2'):
            verify_joint_level_plan(plan, boots, {0}, max_boot_drop=0)
        with self.assertRaisesRegex(ValueError, 'Boot 4'):
            verify_joint_level_plan(plan, boots, {0, 2})
        with self.assertRaisesRegex(ValueError, 'graph output'):
            verify_joint_level_plan(plan, boots, {4}, max_output_drop=0)

    def test_gain_cap_forbids_8x(self):
        peaks = dict.fromkeys(range(4), 0.15)
        room = dict.fromkeys(peaks, 1)
        report = HeadroomReport(room, room, frozenset(), {})
        args = dict(locations=[dict(agent_node=node) for node in peaks], mock_max_abs=peaks,
                    headroom_report=report)
        for cap, mode in ((1.0, 'none'), (2.0, 'none'), (2.0, 'shared')):
            result = plan_boot_scalar_gains(None, None, **args, b_cap=cap, k_max=2, mask_mode=mode)
            self.assertEqual(result.site_k, dict.fromkeys(peaks, 2))
        with self.assertRaises(ValueError):
            plan_boot_scalar_gains(None, None, **args, b_cap=2.0, k_max=3)

    def test_v2_reduction_shift_by_one_level(self):
        profile = PoseidonGpuProfile()
        q = profile.spec['context']['rns_moduli'][12]
        writer = _Emitter(profile.spec, profile.slots, 3)
        source = _Value('%source', 12, 40.0, 2)
        coefficients = [np.full(profile.slots, 2.0**-k) for k in range(1, 57)]
        before = [row.copy() for row in coefficients]
        for index, data in enumerate(coefficients):
            writer.multiply_plain(source, (f'coeff{index}', data), 40.0, 1, defer=True)
            (level, scale), = [(level, scale) for name, level, scale in writer.encodings
                               if name == f'coeff{index}']
            self.assertEqual(level, 12)
            self.assertAlmostEqual(scale, math.log2(q), places=12)
            np.testing.assert_array_equal(writer.constants[f'coeff{index}'][1], before[index])
        high = _Value('%product', 12, 40.0 + math.log2(q), 2)
        node = type('Add', (), {'kind': 'add'})()
        self.assertEqual(writer.lower_reduction(node, (high, high), 'v2', ReductionScale(
            12, 40.0, 7, root=True)).physical, (11, 40.0, 2))

        def joint_plan(source_level):
            return runtime_graph([
                ('boot', ['input'], 'boot', source_level),
                ('mul_cp', ['boot'], 'product', 13),
                ('rescale', ['product'], 'output', 12),
            ], ['output'])

        self.assertEqual(verify_joint_level_plan(
            *joint_plan(13), {0}, l_output_min=4, v2_region_outputs={368: 'output'}),
            {'__outputs__': {'output': 11}, '__v2_regions__': {368: -1}})
        # Model an additional input-level loss against the frozen nominal reduction.
        with self.assertRaisesRegex(ValueError, 'shift by -2'):
            verify_joint_level_plan(*joint_plan(12), {0}, max_output_drop=2, l_output_min=4,
                                    v2_region_outputs={368: 'output'})

        def region(level):
            def state(value_id, current, scale=40.0):
                return dict(value_id=value_id, level=current, scale_log2=scale)

            return dict(boots=[], operations=[
                dict(op='mul_cp', nodes=[361], output=state('product', level)),
                dict(op='add_cc', nodes=[368], output=state('sum', level)),
                dict(op='rescale', nodes=[368], inputs=[state('sum', level)],
                     output=state('output', level - 1)),
            ])

        plan = dict(values=[], final_outputs=[])
        audit = dict(v2_reduction_groups=[dict(root=368, coefficient_products=[361])])
        allowed = {'__v2_regions__': {'368': -1}}
        self.assertEqual(_audit_allowed_physical_changes(
            region(13), region(12), audit, plan, plan, allowed)['v2_regions'], {'368': -1})
        with self.assertRaisesRegex(ValueError, 'whitelist'):
            _audit_allowed_physical_changes(region(13), region(12), audit, plan, plan, {})
        with self.assertRaisesRegex(ValueError, 'shifted by -2'):
            _audit_allowed_physical_changes(region(13), region(11), audit, plan, plan, allowed)

    def test_inverse_gain_uses_divisible_encoding_scale(self):
        profile = PoseidonGpuProfile()
        q = profile.spec['context']['rns_moduli'][22]
        writer = _Emitter(profile.spec, profile.slots, 3)
        for k in range(1, 5):
            source = _Value('%boot', 22, 45., 2)
            result = writer._emit_post_boot_inv_pow2(source, k, q, 21, 224)
            encoding, = [scale for name, level, scale in writer.encodings
                         if name == f'poseidon_inverse_gain_{k}' and level == 22]
            self.assertAlmostEqual(encoding, math.log2(q - 1), places=12)
            self.assertEqual(result.level, 21)
            self.assertAlmostEqual(result.scale, 45.0 + math.log2((q - 1) / q), places=12)

    def test_a3_disabled_and_plan_b_s55_site_filter(self):
        self.assertEqual(BOOT_GAIN_CANDIDATES, ('a1_unmasked_b1', 'a2_unmasked_b2'))
        self.assertEqual(BOOT_INPUT_SCALE_PROBES, (45.0,))
        spec = PoseidonGpuProfile().spec
        peaks = {224: .436, 312: .478, 398: 2.596, 310: 3.718}
        plan = plan_boot_input_scale_alignment(None, spec,
            locations=[dict(agent_node=node, input_level=18) for node in peaks],
            q_primes=spec['context']['rns_moduli'], q0_level=1,
            native_cfg=dict(bootstrap_ratio=32, mock_max_abs=peaks, guard_bits=4.0),
            target_sites=set(peaks), target_scale_log2=45.0)
        self.assertEqual(set(plan.site_overrides), {224, 312})
        accepted, result = check_native_boot_input(18, 45.0, spec['context']['rns_moduli'], 1, dict(
            bootstrap_ratio=32, input_level_min=4, input_level_max=49, input_peak=.436, guard_bits=4.0))
        self.assertTrue(accepted)
        self.assertEqual(result['normalized_log2_scale'], 55)
        self.assertTrue(1 <= result['multiplier'] <= 2**53)

        def region(input_scale):
            return dict(boots=[dict(agent_node=224,
                input=dict(level=19, scale_log2=input_scale, components=2),
                output=dict(level=22, scale_log2=45.0, components=2))])

        empty_plan = dict(values=[], final_outputs=[])
        allowed = {'224': dict(input_level=19, input_scale_log2=45.0)}
        audit = _audit_allowed_physical_changes(
            region(40.0), region(45.0), {}, empty_plan, empty_plan, allowed)
        self.assertEqual(audit['boots'], {'224': {'input_scale_log2': 45.0}})
        with self.assertRaisesRegex(ValueError, 'whitelist'):
            _audit_allowed_physical_changes(
                region(40.0), region(45.0), {}, empty_plan, empty_plan, {})
        with self.assertRaisesRegex(ValueError, 'whitelist'):
            _audit_allowed_physical_changes(region(40.0), region(45.0), {}, empty_plan, empty_plan,
                                           {'224': dict(input_level=18, input_scale_log2=45.0)})

    def test_preregistered_pairing_keeps_three_verdicts_separate(self):
        def row(joint):
            return dict(max_abs_error=1e-4, max_imag_error=joint*1e-5, max_normalized_error=joint,
                        online_seconds=1., runtime_plan_seconds=2., cold_seconds=3.,
                        atol=1e-5, rtol=1e-4, passed=False)
        result = summarize_paired_runs([row(x) for x in (100, 110, 120)],
                                      [row(x) for x in (28, 30, 32)])
        self.assertTrue(result['half_error_passed'])
        self.assertFalse(result['original_tolerance_passed'])
        self.assertEqual(result['security_admission'], 'NOT_MET (diagnostic_profile)')
        self.assertFalse(result['needs_more_pairs'])

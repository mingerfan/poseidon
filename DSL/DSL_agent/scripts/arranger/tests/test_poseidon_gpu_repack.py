import gzip
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.backends import CountBackend, RefreshBackend
from arranger.cost import POSEIDON_GPU_PROFILE
from arranger.dsl.parser import parse
from arranger.export.gpu import PoseidonGpuProfile, repack
from arranger.export import poseidon_gpu_fixture
from arranger.export.poseidon_gpu_boot import _audit_masks, audit_plan, boot_locations
from arranger.export.poseidon_gpu_fixture import (check_fixture, compare_compiled_plans,
                                                   security_preflight)
from arranger.export.poseidon_gpu_scale import _Emitter, _Value
from arranger.lower import lower
from arranger.plan import plan_program


PROGRAM = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def gpu_layout_probe(x: Cipher[1,17,32,32]):
    a = pack(x, layout="mux")
    p = conv2d(a, w=W["w"], stride=(1,1), pad=(0,0))
    output = act(p, fn="silu", method="cheb", deg=3, domain=(-1.0,1.0))
    return output
'''


class PoseidonGpuRepackTests(unittest.TestCase):
    def test_report_preflight_checks_the_exact_combined_moduli(self):
        spec = PoseidonGpuProfile().spec
        boot_id = spec['boot_profiles'][0]['profile_id']
        self.assertEqual(security_preflight(spec)['native_boot_output_q_product_bits'][boot_id], 690)
        spec['context']['rns_moduli'] = q = spec['context']['rns_moduli'][:13]
        report = dict(context=dict(poly_degree=16384), actual_q_moduli=q,
                      actual_p_moduli=[2**29 + 1, 2**29 + 3], security_level='none; numerical validation context')
        result = security_preflight(spec, report)
        self.assertEqual(result['status'], 'q_and_p_exceed_poseidon_tc128_capacity')
        self.assertEqual(result['reported_qp_product_bits'], 448)
        self.assertEqual(result['reported_security_level'], report['security_level'])
        report['actual_p_moduli'] = [2**29 + 1]
        self.assertEqual(security_preflight(spec, report)['status'], 'runtime_security_disabled')
        report['actual_q_moduli'] = q[1:]
        result = security_preflight(spec, report)
        self.assertEqual(result['status'], 'runtime_context_does_not_match_package')
        self.assertIsNone(result['reported_qp_product_bits'])

    def test_secure_check_rejects_a_numerically_valid_report(self):
        spec = PoseidonGpuProfile().spec
        context = dict(poly_degree=16384)
        zero = [0.0] * 8192
        fixture = dict(context=context, expected_outputs=[dict(name='output_0', values=zero)])
        report = dict(stage='complete', passed=True, host_boot_instructions=0, native_boot_instructions=1,
                      secret_key_assisted_refresh=False, devices=[{}], context=context,
                      runtime_timing=dict(boot_calls=1), security_level='none; numerical validation context')
        decoded = dict(format_version=1, slots_per_output=8192,
                       outputs=[dict(name='output_0', real=zero, imaginary=zero)])
        audit = dict(boots=[dict(ordinal=9, output_id='12')])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config').mkdir()
            (root/'config/operator-spec.json').write_text(json.dumps(spec))
            args = ['poseidon_gpu_fixture.py', 'check']
            for name, value in [('fixture', fixture), ('report', report), ('decoded', decoded), ('boot-audit', audit)]:
                path = root/(name + '.json')
                path.write_text(json.dumps(value))
                args.extend(('--' + name, str(path)))
            trace = root/'gpu.rank0.csv'
            trace.write_text('event,op,ordinal,id\ncompute,Boot,9,12\n')
            args.extend(('--trace', str(trace)))
            with patch.object(poseidon_gpu_fixture, 'ROOT', root), patch.object(sys, 'argv', args):
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(poseidon_gpu_fixture.main(), 0)
                self.assertTrue(json.loads(output.getvalue())['passed'])
                with redirect_stdout(StringIO()) as output, patch.object(sys, 'argv', args + ['--require-secure']):
                    self.assertEqual(poseidon_gpu_fixture.main(), 1)
                result = json.loads(output.getvalue())
                self.assertTrue(result['numerical_passed'])
                self.assertFalse(result['passed'])
                self.assertEqual(result['security']['status'], 'q_alone_exceeds_poseidon_tc128_capacity')

    def test_frozen_q_alone_rejects_secure_admission(self):
        spec = PoseidonGpuProfile().spec
        report = security_preflight(spec)
        self.assertEqual(report['status'], 'q_alone_exceeds_poseidon_tc128_capacity')
        self.assertEqual(report['q_product_bits'], 1500)
        self.assertEqual(report['combined_modulus_capacity_bits'], 438)
        self.assertFalse(report['native_secure_admission'])
        spec['context']['rns_moduli'] = [65537]
        self.assertEqual(security_preflight(spec)['status'],
                         'requires_exact_p_and_native_key_security_evidence')
        self.assertFalse(security_preflight(spec)['native_secure_admission'])

    def test_compiled_comparison_counts_rescales_after_rewrites(self):
        def plan(offset, extra_rescale):
            incoming, boot, result = (str(offset + i) for i in range(3))
            values = [dict(id=name, level=level, scale_log2=40.0, components=2)
                      for name, level in ((incoming, 6), (boot, 22), (result, 20))]
            steps = [dict(kind='compute', op='boot', ordinal=0, inputs=[incoming], output=boot)]
            if extra_rescale:
                steps.append(dict(kind='compute', op='rescale', ordinal=1, inputs=[boot], output=result))
            target = dict(target_id='poseidon-ckks-gpu', world_size=1, device_counts=[1])
            audit = dict(boots=[dict(agent_node=7, ordinal=0, input_id=incoming, output_id=boot)])
            prep = [dict(kind='encode')] if extra_rescale else []
            return dict(target=target, values=values, initialization=prep, execution=steps,
                        finalization=[dict(kind='prepare_plaintext')]), audit

        baseline, before = plan(0, False)
        candidate, after = plan(10, True)
        result = compare_compiled_plans(baseline, candidate, before, after)
        self.assertTrue(result['same_boot_contracts'])
        self.assertTrue(result['rescale_work_increased'])
        self.assertEqual(result['delta']['rescale_calls'], 1)
        self.assertEqual(result['delta']['rescale_prime_drops'], 2)
        self.assertEqual(result['baseline']['plaintext_preparation_calls'], 1)
        self.assertEqual(result['candidate']['plaintext_preparation_calls'], 2)
        after['boots'][0]['input_id'] = '12'
        with self.assertRaisesRegex(ValueError, 'different compiled ciphertext'):
            compare_compiled_plans(baseline, candidate, before, after)

    def test_agent_uses_gpu_scale_budget_and_replays_selected_boots(self):
        lines = ['@fhe.program(slots=8192, refresh="agent", placement="program-plan", '
                 'l_max=22, boot_out_level=22)',
                 'def deep_probe(x: Cipher[1,4]):', '    v0 = pack(x, layout="flat")']
        lines.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, 9))
        lines.append('    return v8')
        program = parse('\n'.join(lines))
        plan, _, _ = plan_program(program, {}, profile=POSEIDON_GPU_PROFILE)
        self.assertEqual(plan['levels']['mul_levels'], 3)
        self.assertGreater(plan['boots'], 0)
        nodes = []
        backend = CountBackend(8192, boot_out_level=22)
        replay = RefreshBackend(backend, policy='plan', plan=plan, on_planned_boot=nodes.append,
                                **plan['levels'])
        lower(program, {}, replay)
        selected = {row[-1] for row in plan['substitutions']} | {row[-1] for row in plan['outputs']}
        self.assertEqual(set(nodes), selected)
        self.assertEqual(len(nodes), backend.stats()['counts']['boot'])

    def test_frozen_coefficients_and_repacked_fixture(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / 'frozen'
            (frozen / 'config').mkdir(parents=True)
            (frozen / 'program.ptdsl').write_text(PROGRAM)
            weights = (np.arange(4 * 17, dtype=np.float64).reshape(4, 17, 1, 1) - 30) / 4096
            weights_file = root / 'weights.npz'
            np.savez(weights_file, w=weights)
            (frozen / 'config/weight_schema.json').write_text(json.dumps({'w': [4, 17, 1, 1]}))
            coefficients = [1/8, 1/2, 1/16, -1/32]
            approximations = {'output': dict(op_id=2, lineno=5, fn='silu', method='cheb', deg=3,
                                             domain=[-1.0, 1.0], coefficients=coefficients)}
            (frozen / 'config/approximations.json').write_text(json.dumps(approximations))
            package = repack(frozen, weights_file, root / 'gpu')
            original = parse((frozen / 'program.ptdsl').read_text())
            adapted = parse((package / 'program.ptdsl').read_text())
            self.assertEqual(original.header.slots, 16384)
            self.assertEqual(adapted.header.slots, 8192)
            self.assertEqual(adapted.header.refresh, 'agent')
            self.assertEqual(adapted.header.placement, 'program-plan')
            self.assertEqual((adapted.params, adapted.ops, adapted.outputs),
                             (original.params, original.ops, original.outputs))
            self.assertEqual(json.loads((package / 'config/approximations.json').read_text()), approximations)
            with np.load(root / 'gpu/weights/gpu_layout_probe.npz') as archive:
                np.testing.assert_array_equal(archive['w'], weights)

            compiler = json.loads((package / 'config/compiler-config.json').read_text())
            self.assertEqual((compiler['polynomialDegree'], compiler['levelUpperBound']), (16384, 19))
            command = subprocess.check_output([sys.executable, '-B', str(package / 'compile_model.py'),
                                               '--hecate-opt', '/tmp/hecate-opt', '--input', 'trace.mlirbc',
                                               '--output-dir', 'compiled', '--dry-run'], cwd=root, text=True)
            args = json.loads(command)
            for arg in ('--ckks-to-runtime-plan', '--runtime-plan-target-id=poseidon-ckks-gpu', '--runtime-plan-device-count=1',
                        '--runtime-plan-boot-implementation=native', '--bootstrap-scale=45',
                        '--runtime-plan-format=json', '--runtime-plan-bundle-format=pack'):
                self.assertIn(arg, args)
            self.assertNotIn('--dacapo', args)
            self.assertFalse(any(arg.startswith('--runtime-plan-physical-level-operator-spec-path=')
                                 for arg in args))
            self.assertEqual(json.loads((package / 'config/refresh_plan.json').read_text())['levels'],
                             {'input_level': 22, 'boot_in_level': 4, 'boot_out_level': 22, 'mul_levels': 3,
                              'mul_cp_levels': 1, 'boot_align_drop': 1})
            self.assertFalse((root / 'compiled').exists())
            trace = root / 'trace'
            subprocess.run([sys.executable, '-B', str(package / 'trace_model.py'),
                            '--weights', str(weights_file), '--output-dir', str(trace)],
                           check=True, cwd=root)
            signature = json.loads((trace / 'signature.json').read_text())
            self.assertEqual(signature['native_export_format'], 'ckks-agent-boot-text')
            with gzip.open(trace / signature['mlir'], 'rt') as stream:
                graph = stream.read()
            self.assertIn('"ckks.rescalec"', graph)
            self.assertIn('ckks.rns_moduli = array<i64:', graph)
            self.assertNotIn('"earth.', graph)

            inputs = ((np.arange(17 * 32 * 32, dtype=np.float64) % 31 - 15) / 64).reshape(1, 17, 32, 32)
            convolved = np.einsum('bcij,oc->boij', inputs, weights[:, :, 0, 0])
            reference = np.polynomial.chebyshev.chebval(convolved, coefficients)
            np.save(root / 'inputs.npy', inputs)
            np.save(root / 'reference.npy', reference)
            fixture_file = root / 'fixture.json'
            subprocess.run([sys.executable, '-B', str(package / 'poseidon_gpu_fixture.py'), 'make',
                            '--weights', str(weights_file), '--inputs', str(root / 'inputs.npy'),
                            '--reference', str(root / 'reference.npy'), '--out', str(fixture_file)],
                           check=True, cwd=root)
            fixture = json.loads(fixture_file.read_text())
            self.assertEqual(len(fixture['inputs']), 3)
            self.assertTrue(all(len(row['values']) == 8192 for row in fixture['expected_outputs']))
            with self.assertRaises(FileExistsError):
                repack(frozen, weights_file, root / 'gpu')

    def test_ckks_acceptance_uses_agent_tolerance(self):
        context = {'poly_degree': 4}
        fixture = dict(context=context, expected_outputs=[dict(name='output_0', values=[1.0, 0.0])])
        report = dict(stage='complete', passed=True, host_boot_instructions=0, native_boot_instructions=1,
                      secret_key_assisted_refresh=False, devices=[{}], context=context,
                      runtime_timing=dict(boot_calls=1))
        row = dict(name='output_0', real=[1.0, 0.0], imaginary=[0.0, 0.0])
        decoded = dict(format_version=1, slots_per_output=2, outputs=[row])
        audit = {'boots': [dict(ordinal=9, output_id='12')]}
        events = [dict(event='compute', op='Boot', ordinal='9', id='12')]
        self.assertTrue(check_fixture(fixture, report, decoded, audit, events)['passed'])
        row['imaginary'][1] = 4e-4
        result = check_fixture(fixture, report, decoded, audit, events)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['max_normalized_error'], 40.)
        self.assertEqual(result['max_scaled_error'], 0.)
        row['imaginary'][1] = 0.
        with self.assertRaises(ValueError):
            check_fixture(fixture, report, decoded, audit, [dict(events[0], id='99')])
        row['real'][0] += 2e-4
        self.assertFalse(check_fixture(fixture, report, decoded, audit, events)['passed'])
        report['passed'] = False
        self.assertEqual(check_fixture(fixture, report, decoded, audit, events)['native_boot_calls'], 1)
        report['secret_key_assisted_refresh'] = True
        with self.assertRaises(ValueError):
            check_fixture(fixture, report, decoded, audit, events)

    def test_native_scale_join_uses_prime_weighted_unit(self):
        profile = PoseidonGpuProfile()
        emitter = _Emitter(profile.spec, profile.slots, multiply_levels=3)
        after_boot = _Value('%boot', 22, 45, 2)
        other = _Value('%other', 19, 40, 2)
        output = emitter.lower(SimpleNamespace(kind='add'), [after_boot, other], None)
        self.assertEqual((output.level, output.scale), (19, 40))
        unit, = emitter.encodings.values()
        self.assertAlmostEqual(unit.scale, np.log2(profile.context['rns_moduli'][22]) - 5)
        self.assertIn('"ckks.rescalec"', ''.join(emitter.lines))
        self.assertLess(abs(round(2**unit.scale)/2**unit.scale - 1), 2e-8)
        with self.assertRaisesRegex(ValueError, 'Encoded unit loses precision'):
            emitter.multiply_plain(_Value('%product', 22, 69.9, 2), emitter.unit, 40, 1)

    def test_reversible_slot_mask_preserves_boot_contract(self):
        profile = PoseidonGpuProfile()
        emitter = _Emitter(profile.spec, profile.slots, multiply_levels=3, boot_slot_mask=True)
        result = emitter.lower(SimpleNamespace(kind='bootstrap'), [_Value('%selected', 6, 40, 2)],
                               'poseidon_agent_boot_7')
        _, mask = emitter.boot_mask
        self.assertEqual((np.count_nonzero(mask == 1), np.count_nonzero(mask == -1)), (4096, 4096))
        np.testing.assert_array_equal(mask * mask, np.ones(8192))
        self.assertEqual((result.level, result.scale), (21, 45))
        graph = ''.join(emitter.lines)
        self.assertEqual(graph.count('"ckks.bootstrapc"'), 1)
        self.assertLess(graph.index('poseidon_agent_mask_pre_7'), graph.index('"ckks.bootstrapc"'))
        self.assertLess(graph.index('"ckks.bootstrapc"'), graph.index('poseidon_agent_mask_post_7'))

    def test_boot_audit_rejects_different_balanced_masks(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            bundle = directory / 'masked.bundle'
            bundle.mkdir()
            vectors = np.asarray([[-1, -1, 1, 1], [1, -1, 1, -1]], dtype='<f8')
            (bundle / 'data.bin').write_bytes(vectors.tobytes())
            manifest = {'blobs': [
                {'content': name, 'offset': index * 32, 'byte_length': 32}
                for index, name in enumerate(('first', 'second'))
            ]}
            (bundle / 'manifest.json').write_text(json.dumps(manifest))
            execution = [dict(kind='prepare_plaintext', output=str(index),
                              payload=dict(kind='bundle', content=name))
                         for index, name in enumerate(('first', 'first', 'second', 'second'))]
            plan = dict(initialization=[], execution=execution, finalization=[])
            lowered = directory / 'lowered.mlir'
            _audit_masks(lowered, plan, {7: ('0', '1')}, 4)
            _audit_masks(lowered, plan, {7: ('0', '1'), 8: ('2', '3')}, 4, per_site={7, 8})
            with self.assertRaisesRegex(ValueError, 'Reused per-site Boot mask'):
                _audit_masks(lowered, plan, {7: ('0', '1'), 8: ('0', '1')}, 4, per_site={7, 8})
            with self.assertRaisesRegex(ValueError, 'Boot masks differ'):
                _audit_masks(directory / 'lowered.mlir', plan, {7: ('0', '2')}, 4)

    def test_audit_rejects_a_boot_on_another_ciphertext(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.mlir'
            recorded = SimpleNamespace(nodes=[SimpleNamespace(kind='mul', id=0, args=[-1,-1]),
                                              SimpleNamespace(kind='bootstrap', id=1, args=[0])])
            tags, evidence = boot_locations(recorded, [7], dict(boots=1, substitutions=[[2, 0, 7]], outputs=[]))
            self.assertEqual(evidence, [{'agent_node': 7, 'earth_input': '%v0'}])
            self.assertEqual(tags, {0:'poseidon_agent_value_7', 1:'poseidon_agent_boot_7'})
            placed = ('  %1 = "ckks.mulcc"(%arg0, %arg0) {dist.logical_id = 1 : i64} : () -> () loc(#loc1)\n'
                      '  %2 = "ckks.modswitchc"(%1) {dist.logical_id = 2 : i64} : () -> ()\n'
                      '  %3 = "ckks.bootstrapc"(%2) {dist.logical_id = 3 : i64} : () -> () loc(#loc2)\n'
                      '  #loc1 = loc("poseidon_agent_value_7":1:0)\n'
                      '  #loc2 = loc("poseidon_agent_boot_7":1:0)\n')
            path.write_text(placed)
            target = dict(target_id='poseidon-ckks-gpu', world_size=1, device_counts=[1])
            profile = dict(profile_id='native', input_level_min=4, input_level_max=49,
                           input_components=2, output_level=22, output_scale_log2=45, output_components=2)
            spec = dict(target_id=target['target_id'], boot_profiles=[profile])
            step = dict(kind='compute', op='boot', inputs=['2'], output='3', ordinal=4,
                        place={'kind': 'device', 'rank': 0, 'index': 0},
                        attrs=dict(implementation='native', operator_profile='native', target_level=22,
                                   target_scale_log2=45, target_components=2))
            values = [dict(id='2', level=5, scale_log2=40.5, components=2),
                      dict(id='3', level=22, scale_log2=45, components=2)]
            plan = dict(target=target, values=values, external_inputs=['0'],
                        initialization=[], execution=[step], finalization=[])
            result = audit_plan(path, plan, spec, evidence)
            self.assertEqual((result[0]['agent_node'], result[0]['input_id']), (7, '2'))
            path.write_text(placed.replace('"ckks.modswitchc"(%1)', '"ckks.modswitchc"(%arg0)'))
            with self.assertRaisesRegex(ValueError, 'changed the selected operand'):
                audit_plan(path, plan, spec, evidence)

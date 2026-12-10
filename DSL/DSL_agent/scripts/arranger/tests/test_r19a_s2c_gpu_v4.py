"""Integer-scale S2C planning, emission and eager RuntimePlan contracts."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.cost import POSEIDON_GPU32768_S2C_PROFILE
from arranger.dsl.parser import parse
from arranger.export.gpu import PoseidonGpuProfile
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import decompose_rotation_naf, emit, make_rescale_normalization
from arranger.manage.greedy import RecordingBackend
from arranger.plan import plan_program, verify_program

PROFILE = PoseidonGpuProfile('s2c_v4')


class S2cV4Test(unittest.TestCase):
    def test_q43_normalization(self):
        for source_scale, drops, first in ((68, 2, 7), (80, 3, 8)):
            for level in range(first, 24):
                with self.subTest(source_scale=source_scale, level=level):
                    native_drops, multiplier, error = make_rescale_normalization(
                        PROFILE.q_primes[:level + 1], 2.0**source_scale, drops, 2.0**40)
                    self.assertEqual(native_drops, drops)
                    self.assertGreater(multiplier, 0)
                    self.assertLessEqual(error, 1e-9)

    def test_emitter_integer_scale_and_attenuation(self):
        backend = RecordingBackend(32768)
        x = backend.input(0)
        first = (x * x * 0.5).rotate(15).bootstrap()
        second = (first * 0.5).bootstrap()
        backend.output([second])
        boots = [node.id for node in backend.nodes if node.kind == 'bootstrap']
        levels = {}
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.mlir.gz'
            emit(backend, path, PROFILE.spec, name='s2c', multiply_levels=3,
                 locations={node: f'poseidon_agent_boot_{i}' for i, node in enumerate(boots)},
                 boot_atten_k={0: 2}, boot_input_levels=levels,
                 scale_mode='s2c_v4', rns_moduli=PROFILE.q_primes, rotation_policy='naf_pow2')
            with gzip.open(path, 'rt') as stream:
                text = stream.read()
        self.assertNotIn('runtime.scale_log2', text)
        self.assertNotIn('ckks.rns_moduli', text)
        self.assertEqual(levels, {node: 5 for node in boots})
        self.assertEqual(text.count('poseidon_agent_atten_post_0'), 2)
        self.assertEqual(text.count('poseidon_agent_atten_pre_0'), 1)
        self.assertEqual(text.count('"ckks.modswitchc"'), 2)
        for line in text.splitlines():
            if '"ckks.bootstrapc"' in line:
                self.assertIn('(tensor<1x!ckks.poly<2 * 40 * 5>>) -> tensor<1x!ckks.poly<2 * 40 * 23>>', line)
            if 'poseidon_agent_atten_pre_0' in line:
                self.assertIn('poly<1 * 28 * 18>', line)
                self.assertIn('poly<2 * 68 * 18>', line)

    def test_all_naf_offsets(self):
        basis = set()
        for step in range(32768):
            digits = decompose_rotation_naf(step, 32768)
            self.assertEqual(sum(digits) % 32768, step)
            basis.update(digits)
        self.assertLessEqual(len(basis), 29)

    def test_dual_audit_and_tampering(self):
        source = '''%c0 = "ckks.encode"() {runtime.value_id = 1 : i64}
%p = "dist.transfer"(%c0) {runtime.value_id = 7 : i64}
%c1 = "ckks.mulcp"(%arg0, %p) {runtime.value_id = 2 : i64} loc("poseidon_agent_atten_pre_17":1:0)
%c2 = "ckks.rescalec"(%c1) {runtime.value_id = 3 : i64}
%c3 = "ckks.modswitchc"(%c2) {runtime.value_id = 4 : i64}
%c4 = "ckks.bootstrapc"(%c3) {runtime.value_id = 5 : i64} loc("poseidon_agent_boot_17":1:0)
%c5 = "ckks.addcc"(%c4, %c4) {runtime.value_id = 6 : i64} loc("poseidon_agent_atten_post_17":1:0)
'''
        place = dict(kind='device', rank=0, index=0)
        rows = [dict(agent_node=17, external_input_index=0, emitter_input_level=5, atten_k=1)]
        plan = dict(format_version=2, external_inputs=['0'], final_outputs=['6'],
                    target=dict(target_id=PROFILE.spec['target_id'], world_size=1, device_counts=[1]),
                    values=[dict(id=str(i), level=level, scale_log2=scale, components=components)
                            for i, (level, scale, components) in enumerate(
                                [(23, 40, 2), (23, 28, 1), (23, 68, 2), (21, 40, 2),
                                 (5, 40, 2), (23, 40, 2), (23, 40, 2), (23, 28, 1)])],
                    initialization=[dict(kind='encode', output='1', payload=dict(kind='bundle', content='half'))],
                    execution=[dict(kind='compute', op='boot', place=place, ordinal=1,
                                    inputs=['4'], output='5', attrs=dict(implementation='native',
                                    operator_profile=PROFILE.boot_id, target_level=23, target_scale_log2=40,
                                    target_components=2)),
                               dict(kind='compute', op='add_cc', place=place, ordinal=2,
                                    inputs=['5', '5'], output='6')],
                    finalization=[])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'lowered.mlir'
            path.write_text(source)
            bundle = root / 'test.bundle'
            bundle.mkdir()
            payload = struct.pack('<d', 0.5) * 32768
            (bundle / 'data.bin').write_bytes(payload)
            (bundle / 'manifest.json').write_text(json.dumps(
                dict(blobs=[dict(content='half', offset=0, byte_length=len(payload))])))
            self.assertEqual(audit_plan(path, plan, PROFILE.spec, rows)[0]['atten_k'], 1)
            self.assertEqual(audit_runtime_plan_only(plan, PROFILE.spec, rows)['boot_count'], 1)
            for index, key, value in ((4, 'level', 6), (5, 'level', 22), (6, 'scale_log2', 39)):
                bad = deepcopy(plan)
                bad['values'][index][key] = value
                with self.assertRaises(ValueError):
                    audit_plan(path, bad, PROFILE.spec, rows)
                with self.assertRaises(ValueError):
                    audit_runtime_plan_only(bad, PROFILE.spec, rows)
            bad = deepcopy(plan)
            bad['execution'][-1]['inputs'] = ['5', '4']
            with self.assertRaises(ValueError):
                audit_runtime_plan_only(bad, PROFILE.spec, rows)
            path.write_text(source.replace('(%c4, %c4)', '(%c4, %c3)'))
            with self.assertRaises(ValueError):
                audit_plan(path, plan, PROFILE.spec, rows)

    def test_s2c_profile_and_legacy_compile_contract(self):
        self.assertEqual(PROFILE.slots, 32768)
        self.assertEqual(PROFILE.spec['rescale_mode'], 'lazy')
        self.assertNotIn('rns_moduli', PROFILE.context)
        args = PROFILE.compile_template(compile_profile='release', elide_large_attrs=True)
        for required in ('--runtime-plan-plaintext-schedule=eager', '--runtime-plan-bundle-format=pack',
                         '--runtime-plan-memory-reuse=true', '--bootstrap-scale=40', '--waterline=40'):
            self.assertIn(required, args)
        self.assertFalse(any('--runtime-plan-gpu-budget-bytes=' in arg for arg in args))
        for mode in ('native', 'waterline'):
            old = PoseidonGpuProfile(mode)
            self.assertEqual(old.slots, 8192)
            self.assertIn('--runtime-plan-plaintext-schedule=waterline', old.compile_template())

    def test_planner_and_independent_attenuated_replay(self):
        source = ['@fhe.program(slots=32768, refresh="agent", placement="program-plan", '
                  'l_max=23, boot_out_level=23)', 'def scale_probe(x: Cipher[1,2,4]):',
                  '    v0 = pack(x, layout="token")']
        source.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, 9))
        program = parse('\n'.join((*source, '    return v8')) + '\n')
        calibration = {'x': np.ones((1, 2, 4), dtype=np.float64)}
        plan, _, _ = plan_program(program, {}, profile=POSEIDON_GPU32768_S2C_PROFILE,
                                  calibration_inputs=calibration)
        self.assertGreater(plan['boots'], 0)
        self.assertEqual(set(plan['boot_atten_k'].values()), {2})
        replay = verify_program(program, {}, plan, profile=POSEIDON_GPU32768_S2C_PROFILE)
        self.assertEqual(set(replay['boot_input_levels'].values()), {5})
        self.assertEqual(set(replay['boot_input_scales'].values()), {40})


if __name__ == '__main__':
    unittest.main()

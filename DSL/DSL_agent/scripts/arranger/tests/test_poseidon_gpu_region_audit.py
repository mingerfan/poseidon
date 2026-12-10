from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from arranger.export.poseidon_gpu_boot import audit_plan, boot_locations
from arranger.export.poseidon_gpu_fixture import compare_compiled_plans


def regional_plan(offset):
    value = lambda index: str(offset + index)
    values = [dict(id=value(index), level=level, scale_log2=scale, components=components)
              for index, (level, scale, components) in enumerate(
                  [(7, 40, 2), (7, 30, 1), (7, 70, 2), (6, 40, 2), (22, 45, 2), (22, 45, 2)])]
    place = dict(kind='device', rank=0, index=0)
    execution = [dict(kind='compute', op=op, inputs=list(map(value, inputs)), output=value(output),
                      ordinal=index, place=place)
                 for index, (op, inputs, output) in enumerate(
                     [('mul_cp', [0, 1], 2), ('rescale', [2], 3), ('boot', [3], 4), ('add_cc', [4, 4], 5)])]
    execution[2]['attrs'] = dict(implementation='native', operator_profile='native', target_level=22,
                                 target_scale_log2=45, target_components=2)
    target = dict(target_id='poseidon-ckks-gpu', world_size=1, device_counts=[1])
    plan = dict(target=target, values=values, external_inputs=[value(0)], initialization=[],
                execution=execution, finalization=[])
    boots = [dict(agent_node=7, ordinal=2, input_id=value(3), output_id=value(4), earth_input='%v0',
                  earth_consumers=[dict(node=2, operand=0), dict(node=2, operand=1)])]
    return plan, dict(boots=boots, region_values=[dict(node=0, value_id=value(2)), dict(node=2, value_id=value(5))])


class PoseidonGpuRegionAuditTests(unittest.TestCase):
    def test_export_and_compile_bind_logical_edges_and_regional_values(self):
        recorded = SimpleNamespace(
            nodes=[SimpleNamespace(id=0, kind='mul', args=(-1, -2)),
                   SimpleNamespace(id=1, kind='bootstrap', args=(0,)),
                   SimpleNamespace(id=2, kind='add', args=(1, 1))],
            _outputs=[SimpleNamespace(nid=2)])
        _, earth = boot_locations(recorded, [7], dict(boots=1, substitutions=[[2, 0, 7]], outputs=[]),
                                  include_consumers=True)
        plan, expected = regional_plan(10)
        spec = dict(target_id=plan['target']['target_id'],
                    boot_profiles=[dict(profile_id='native', input_level_min=4, input_level_max=49,
                                        input_components=2, output_level=22, output_scale_log2=45,
                                        output_components=2)])
        with TemporaryDirectory() as temporary:
            mlir = Path(temporary) / 'lowered.mlir'
            mlir.write_text('  %p = "ckks.mulcp"(%arg0, %plain) {dist.logical_id = 12 : i64} : () -> () loc(#loc0)\n'
                            '  %r = "ckks.rescalec"(%p) {dist.logical_id = 13 : i64} : () -> ()\n'
                            '  %b = "ckks.bootstrapc"(%r) {dist.logical_id = 14 : i64} : () -> () loc(#loc1)\n'
                            '  %a = "ckks.addcc"(%b, %b) {dist.logical_id = 15 : i64} : () -> () loc(#loc2)\n'
                            '  #loc0 = loc("poseidon_agent_value_7+poseidon_agent_region_0":1:0)\n'
                            '  #loc1 = loc("poseidon_agent_boot_7":1:0)\n'
                            '  #loc2 = loc("poseidon_agent_region_2":1:0)\n')
            regional_values = []
            boots = audit_plan(mlir, plan, spec, earth, region_values=regional_values)
        self.assertEqual(regional_values, expected['region_values'])
        self.assertEqual(boots[0]['earth_consumers'], expected['boots'][0]['earth_consumers'])
        self.assertEqual(boots[0]['earth_input'], expected['boots'][0]['earth_input'])

    def test_compare_reports_runtime_scales_and_rejects_changed_consumers(self):
        baseline, before = regional_plan(10)
        candidate, after = regional_plan(20)
        # A compiler can allocate different ValueIds and Boot input scales while retaining the logical edge.
        for index in (1, 2, 3):
            candidate['values'][index]['scale_log2'] += 1
        compared = compare_compiled_plans(baseline, candidate, before, after, require_region=True)
        self.assertTrue(compared['same_boot_placement'])
        self.assertFalse(compared['same_boot_contracts'])
        self.assertEqual(compared['delta']['rescale_calls'], 0)
        local = compared['region']['candidate']
        self.assertEqual(local['op_counts'], dict(mul_cp=1, add_cc=1, rescale=1))
        self.assertEqual(local['operations'][0]['inputs'][1]['scale_log2'], 31)
        self.assertEqual(local['operations'][1]['nodes'], [])
        self.assertEqual(local['boots'][0]['input']['scale_log2'], 41)
        self.assertEqual(len(local['boots'][0]['compiled_consumers']), 2)
        self.assertEqual(compared['changed_immediate_boot_consumers'], [])
        after['boots'][0]['earth_consumers'][0]['node'] = 10
        with self.assertRaisesRegex(ValueError, 'placement, order or logical consumers'):
            compare_compiled_plans(baseline, candidate, before, after, require_region=True)

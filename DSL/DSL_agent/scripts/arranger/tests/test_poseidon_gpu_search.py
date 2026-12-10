import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arranger.export.gpu import PoseidonGpuProfile, repack
from arranger.export.poseidon_gpu_fixture import AGENT_ATOL, AGENT_RTOL
from arranger.export.poseidon_gpu_scale import ReductionScale, _Emitter, _Value, balanced_slot_mask, emit
from arranger.export.poseidon_gpu_search import _Measure, search
from arranger.export.poseidon_gpu_sensitivity import ideal_sensitivity
from arranger.export.templates.trace_model import _gpu_compiler_coalesces_rescales
from arranger.manage.greedy import RecordingBackend


class PhysicalGpuSearchTests(unittest.TestCase):
    def setUp(self):
        self.profile = PoseidonGpuProfile()
        self.recorded = RecordingBackend(self.profile.slots)
        self.source = self.recorded.input(0)

    def search(self, **options):
        return search(self.recorded, self.profile.spec, multiply_levels=3, **options)

    def text(self, path, locations, *, mask=False, policy=None):
        emit(self.recorded, path, self.profile.spec, name='gpu_search_test', locations=locations,
             multiply_levels=3, boot_slot_mask=mask, physical_search=policy)
        with gzip.open(path, 'rt') as stream:
            return stream.read()

    def test_native_rescale_rejoins_fixed_boot_input(self):
        squared = self.source * self.source
        selected = squared * self.source
        boot = selected.bootstrap()
        self.recorded.output([boot])
        locations = {selected.nid: 'poseidon_agent_value_9', boot.nid: 'poseidon_agent_boot_9'}
        for mask in (False, True):
            with self.subTest(mask=mask), TemporaryDirectory() as folder:
                policy = self.search(locations=locations, boot_slot_mask=mask)
                self.assertEqual(policy.decisions, {squared.nid: ('native', 1)})
                self.assertEqual(policy.boot_inputs[boot.nid], (16, 40, 2))
                self.assertLess(policy.summary['selected_estimated_us'],
                                policy.summary['baseline_estimated_us'])
                self.assertFalse(policy.summary['baseline_fallback'])
                graph = self.text(Path(folder)/'trace.gz', locations, mask=mask, policy=policy)
                boots = [line for line in graph.splitlines() if '"ckks.bootstrapc"' in line]
                instruction, = boots
                level = 15 if mask else 16
                self.assertIn(f'(tensor<1x!ckks.poly<2 * 40 * {level}>>)', instruction)
                self.assertIn('poseidon_agent_boot_9', instruction)
                self.assertIn('poseidon_agent_value_9', graph)

    def test_linear_join_reuses_one_native_rescale(self):
        left = self.source * 0.25
        right = self.source * 0.125
        total = left + right
        self.recorded.output([total])
        policy = self.search(locations={})
        self.assertEqual(policy.decisions, {left.nid: ('defer', 1), right.nid: ('defer', 1),
                                           total.nid: ('join', 1)})
        self.assertEqual(policy.outputs[total.nid], (21, 40, 2))
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            baseline = self.text(directory/'base.gz', {})
            candidate = self.text(directory/'candidate.gz', {}, policy=policy)
            self.assertEqual(baseline.count('"ckks.mulcp"'), candidate.count('"ckks.mulcp"'))
            self.assertEqual(baseline.count('"ckks.rescalec"'), 2)
            self.assertEqual(candidate.count('"ckks.rescalec"'), 1)
            self.assertLess(candidate.index('"ckks.addcc"'), candidate.index('"ckks.rescalec"'))
        self.assertTrue(self.search(locations={}, region_limit=2).summary['baseline_fallback'])

    def test_regional_sum_aligns_coefficients_before_one_rescale(self):
        emitter = _Emitter(self.profile.spec, self.profile.slots, 3)
        left = _Value('%boot', 21, 45, 2)
        right = _Value('%power', 12, 40, 2)
        multiply = SimpleNamespace(kind='mul')
        left_product = emitter.lower(multiply, (left, ('left', np.array([0.125]))), 'left',
                                     reduction=ReductionScale(12, 40, 1))
        right_product = emitter.lower(multiply, (right, ('right', np.array([-0.25]))), 'right',
                                      reduction=ReductionScale(12, 40, 1))
        result = emitter.lower(SimpleNamespace(kind='add'), (left_product, right_product), 'join',
                               reduction=ReductionScale(12, 40, 2, root=True))
        self.assertEqual(left_product.physical, right_product.physical)
        self.assertAlmostEqual(emitter.encodings['right', 12, right_product.scale - 40].scale
                               - emitter.encodings['left', 12, left_product.scale - 45].scale, 5)
        self.assertEqual(result.physical, (11, 40, 2))
        joined = ''.join(emitter.lines)
        self.assertEqual(joined.count('"ckks.rescalec"'), 1)
        self.assertLess(joined.index('"ckks.addcc"'), joined.index('"ckks.rescalec"'))

    def test_exposed_product_keeps_its_original_rescale(self):
        left = self.source * 0.25
        right = self.source * 0.125
        self.recorded.output([left + right, left])
        policy = self.search(locations={})
        self.assertTrue(policy.summary['baseline_fallback'])
        self.assertEqual(policy.decisions, {})

    def test_pipeline_leaves_supported_reductions_to_the_compiler(self):
        left = self.source * 0.25
        right = self.source * 0.125
        total = left + right
        self.recorded.output([total])
        standalone = self.search(locations={})
        pipeline = self.search(locations={}, compiler_coalesces_rescales=True)
        self.assertEqual(standalone.summary['selected_join_deferrals'], 1)
        self.assertEqual(standalone.summary['compiler_join_deferrals_suppressed'], 0)
        self.assertEqual(pipeline.summary['selected_join_deferrals'], 0)
        self.assertEqual(pipeline.summary['compiler_join_deferrals_suppressed'], 1)
        self.assertTrue(pipeline.summary['baseline_fallback'])
        self.assertIn(total.nid, standalone.decisions)

    def test_pipeline_context_honors_explicit_coalescing_flag(self):
        native = ['--ckks-to-runtime-plan']
        self.assertTrue(_gpu_compiler_coalesces_rescales(native))
        self.assertFalse(_gpu_compiler_coalesces_rescales([]))
        self.assertFalse(_gpu_compiler_coalesces_rescales(
            [*native, '--runtime-plan-coalesce-rescales=false']))
        self.assertTrue(_gpu_compiler_coalesces_rescales(
            [*native, '--runtime-plan-coalesce-rescales=true']))

    def test_shared_boot_mask_preserves_the_original_generator(self):
        slots = self.profile.slots
        legacy = np.ones(slots)
        legacy[:slots // 2] = -1
        np.random.Generator(np.random.PCG64(123)).shuffle(legacy)
        np.testing.assert_array_equal(balanced_slot_mask(slots), legacy)
        with self.assertRaisesRegex(ValueError, 'require Boot slot masking'):
            _Emitter(self.profile.spec, slots, 3, boot_slot_mask_per_site=True)

    def test_site_masks_follow_agent_ids_in_writer_and_measurement(self):
        slots = self.profile.slots
        writer = _Emitter(self.profile.spec, slots, 3, boot_slot_mask=True,
                          boot_slot_mask_per_site=True)
        measure = _Measure(self.profile.spec, slots, 3, True, True)
        node = SimpleNamespace(kind='bootstrap')
        original = _Value('%input', 8, 40, 2)
        for agent_node in (31, 7):
            marker = f'poseidon_agent_boot_{agent_node}'
            emitted = writer.lower(node, [original], marker)
            measure.begin()
            measured = measure.lower(node, [original], marker)
            self.assertEqual(emitted.physical, measured.physical)
            name, data = writer.boot_masks_by_site[agent_node]
            np.testing.assert_array_equal(data, measure.boot_masks_by_site[agent_node][1])
            np.testing.assert_array_equal(data, balanced_slot_mask(slots, agent_node))
            self.assertEqual(np.count_nonzero(data == -1), slots // 2)
            self.assertEqual(np.count_nonzero(data == 1), slots // 2)
            var_ids = {value.name for key, value in writer.encodings.items() if key[0] == name}
            self.assertEqual(len(var_ids), 2)
            for phase in ('pre', 'post'):
                line, = [line for line in writer.lines if f'poseidon_agent_mask_{phase}_{agent_node}' in line]
                self.assertTrue(any(f', {value})' in line for value in var_ids))
        self.assertFalse(np.array_equal(writer.boot_masks_by_site[7][1], writer.boot_masks_by_site[31][1]))

    def test_trial_cannot_change_output_scale(self):
        product = self.source * self.source
        self.recorded.output([product])
        policy = self.search(locations={})
        self.assertGreater(policy.summary['trials'], 0)
        self.assertEqual(policy.decisions, {})

    def test_joined_native_choices_are_evaluated_together(self):
        other = self.recorded.input(1)
        left = self.source * self.source
        right = other * other
        total = (left + right) * self.source
        boot = total.bootstrap()
        self.recorded.output([boot])
        policy = self.search(locations={})
        self.assertEqual(policy.decisions, {left.nid: ('native', 1), right.nid: ('native', 1)})
        self.assertEqual(policy.boot_inputs[boot.nid], (16, 40, 2))
        self.assertLess(policy.summary['selected_estimated_us'], policy.summary['baseline_estimated_us'])

    def test_ideal_adjoint_uses_only_the_selected_output_coordinate(self):
        recorded = RecordingBackend(4)
        source = recorded.input(0)
        twice = source * 2.0
        other = source * 3.0
        product = twice.rotate(1) * other
        refreshed = product.bootstrap()
        output = -refreshed
        recorded.output([output])
        result = ideal_sensitivity(recorded, [np.array([[1.0, 2.0, 3.0, 4.0]])],
                                   [(0, 0)], checkpoint=lambda: None)
        tolerance = AGENT_ATOL + AGENT_RTOL * 12.0
        self.assertEqual(result.output_coordinates, 1)
        self.assertAlmostEqual(result.influence[twice.nid], 3.0 / tolerance)
        self.assertAlmostEqual(result.influence[other.nid], 4.0 / tolerance)
        self.assertAlmostEqual(result.influence[product.nid], 1.0 / tolerance)
        self.assertAlmostEqual(result.influence[refreshed.nid], 1.0 / tolerance)

    def test_sensitivity_reorders_equivalent_cost_reductions(self):
        low = self.source * 0.125 + self.source * 0.25
        high = self.source * 0.5 + self.source * 0.75
        self.recorded.output([low * 0.01 + high])
        policy = self.search(locations={}, trial_limit=1)
        self.assertIn(low.nid, policy.decisions)
        aware = self.search(locations={}, trial_limit=1,
                            ideal_inputs=[np.ones((1, self.profile.slots))], output_slots=[(0, 0)])
        self.assertIn(high.nid, aware.decisions)
        metrics = aware.summary['sensitivity']
        self.assertTrue(metrics['available'])
        self.assertLess(metrics['selected_proxy'], metrics['baseline_proxy'])
        with patch('arranger.export.poseidon_gpu_search.time.monotonic', side_effect=(0, 16)):
            expired = self.search(locations={}, trial_limit=1,
                                  ideal_inputs=[np.ones((1, self.profile.slots))], output_slots=[(0, 0)])
        self.assertEqual(expired.decisions, policy.decisions)
        self.assertFalse(expired.summary['sensitivity']['available'])

    def test_exported_trace_checkpoints_only_after_emission(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            frozen = directory/'frozen'
            (frozen/'config').mkdir(parents=True)
            (frozen/'config'/'weight_schema.json').write_text('{}')
            approximation = dict(fn='square', method='exact')
            (frozen/'config'/'approximations.json').write_text(json.dumps(
                dict(y=dict(approximation, op_id=1, lineno=4),
                     z=dict(approximation, op_id=2, lineno=5))))
            (frozen/'program.ptdsl').write_text(
                '@fhe.program(slots=16384, refresh="agent", placement="program-plan", '
                'l_max=5, boot_out_level=5)\n'
                'def gpu_search_probe(x: Cipher[1,4]):\n'
                '    p = pack(x, layout="flat")\n'
                '    y = act(p, fn="square", method="exact")\n'
                '    z = act(y, fn="square", method="exact")\n'
                '    return z\n')
            parameters = directory/'weights.npz'
            np.savez(parameters)
            sample = directory/'input.npy'
            np.save(sample, np.array([[0.25, -0.5, 0.75, 1.0]]))
            package = repack(frozen, parameters, directory/'export')
            trace = directory/'trace'
            artifacts = directory/'artifacts'
            scripts = Path(__file__).resolve().parents[2]
            python_path = os.environ.get('PYTHONPATH')
            worker_path = os.pathsep.join((str(scripts), python_path)) if python_path else str(scripts)
            env = dict(os.environ, PYTHONPATH=worker_path, PT_AGENT_SEARCH_LANE='gpu',
                       PT_AGENT_SEARCH_STARTED=str(time.monotonic()),
                       PT_AGENT_SEARCH_ARTIFACTS=str(artifacts), PT_AGENT_SEARCH_SECONDS='300',
                       PT_AGENT_SEARCH_LLM_MODE='rules')
            subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights',
                            str(parameters), '--output-dir', str(trace), '--gpu-physical-search',
                            '--gpu-sensitivity-fixture', str(sample)],
                           cwd=directory, env=env, check=True, capture_output=True)
            checkpoint = json.loads((artifacts/'gpu-candidate.json').read_text())
            self.assertEqual(checkpoint['stage'], 'trace_emitted')
            self.assertFalse(checkpoint['compilation_completed'])
            self.assertFalse(checkpoint['ciphertext_verified'])
            self.assertTrue(checkpoint['compiler_coalesces_rescales'])
            self.assertEqual(checkpoint['sensitivity']['output_coordinates'], 4)
            for key in ('trace', 'search', 'signature'):
                self.assertTrue(Path(checkpoint[key]).is_file())
            self.assertTrue((trace/'agent_boot_trace.json').is_file())


if __name__ == '__main__':
    unittest.main()

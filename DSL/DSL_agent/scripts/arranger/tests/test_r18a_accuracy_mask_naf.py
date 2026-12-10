"""R18a checks for stratified calibration, NAF and fused physical contracts."""

from copy import deepcopy
import gzip
import json
import re
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.backends.dag import DagBackend
from arranger.cost import POSEIDON_GPU_NATIVE_PROFILE as NATIVE
from arranger.dsl.parser import parse
from arranger.experiments.r14m2b_gpu_pilot import frozen_table
from arranger.experiments.r18a_bert_accuracy_keys_eval import select_stratified_calibration
from arranger.export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only
from arranger.export.poseidon_gpu_scale import balanced_slot_mask, decompose_rotation_naf, emit
from arranger.manage.greedy import RecordingBackend
from arranger.plan import plan_program
from arranger.stage_plan import _simulate_native, model_for, select_feasible_fused_mask_sites
from arranger.tests.test_r15b_native_gpu_scale import mocked_compilation, square_source


PROFILE = PoseidonGpuProfile('native')
SLOTS = 8192


def _emit_fixture(root, graph, locations, **options):
    path = root/f'source-{len(list(root.glob("source-*.mlir.gz")))}.mlir.gz'
    levels, rotation = {}, {}
    emit(graph, path, PROFILE.spec, name='fixture', locations=locations, multiply_levels=3,
         scale_mode='native', boot_input_levels=levels, rotation_summary=rotation, **options)
    with gzip.open(path, 'rt') as stream:
        return stream.read(), levels, rotation


def _runtime_compute_steps(placed, plan):
    mapping = {'addcc': 'add_cc', 'mulcp': 'mul_cp', 'rescalec': 'rescale'}
    pattern = re.compile(r'^\s*%c(\d+) = "ckks\.(\w+)"\(([^)]*)\)')
    ordinal = len(plan['execution'])
    for line in placed.read_text().splitlines():
        match = pattern.match(line)
        if match and match[2] in mapping:
            inputs = [int(index) + 1 if kind == 'c' else -int(index) for kind, index
                      in re.findall(r'%(c|arg)(\d+)', match[3])]
            plan['execution'].append(dict(kind='compute', ordinal=ordinal, op=mapping[match[2]],
                                          output=int(match[1])+1, inputs=inputs))
            ordinal += 1


def _fused_fixture(root):
    graph = RecordingBackend(SLOTS)
    raw = graph.input(0)*.5
    boot = raw.bootstrap()
    graph.output([boot])
    locations = {raw.nid:'poseidon_agent_value_7', boot.nid:'poseidon_agent_boot_7'}
    source, levels, _ = _emit_fixture(root, graph, locations, boot_atten_k={7:2},
                                       fused_atten_mask_sites=(7,))
    rows = [dict(agent_node=7, earth_input=f'%v{raw.nid}', emitter_input_level=levels[boot.nid],
                 fused_atten_mask=True, atten_k=2)]
    placed, plan, blobs = mocked_compilation(root, source, rows)
    _runtime_compute_steps(placed, plan)
    return graph, locations, source, rows, placed, plan, blobs


class AccuracyMaskNafTests(unittest.TestCase):
    def test_t1_exhaustive_naf(self):
        atoms = {sign*(1 << bit) % SLOTS for bit in range(13) for sign in (1,-1)}
        offsets = set()
        slots = np.arange(SLOTS)
        for shift in range(SLOTS):
            steps = decompose_rotation_naf(shift, SLOTS)
            offsets.update(steps)
            self.assertEqual(sum(steps) % SLOTS, shift)
            self.assertLessEqual(set(steps), atoms)
            if shift in atoms:
                self.assertEqual(len(steps), 1)
            restored = slots
            for step in steps:
                restored = np.roll(restored, -step)
            np.testing.assert_array_equal(restored, np.roll(slots, -shift))
        self.assertEqual(decompose_rotation_naf(0, SLOTS), ())
        self.assertLessEqual(len(offsets), 25)
        for slots in (0, 1, 18):
            with self.assertRaises(ValueError):
                decompose_rotation_naf(1, slots)

    def test_t2_naf_tag_on_chain_tail(self):
        graph = RecordingBackend(SLOTS)
        raw = (graph.input(0)*.5).rotate(15)
        boot = raw.bootstrap()
        graph.output([boot])
        tags = {raw.nid:'poseidon_agent_value_7', boot.nid:'poseidon_agent_boot_7'}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            direct, _, original = _emit_fixture(root, graph, tags)
            native, levels, summary = _emit_fixture(root, graph, tags, rotation_policy='naf_pow2')
            self.assertEqual(original['offsets'], [15])
            self.assertEqual(summary['offsets'], [16,8191])
            self.assertEqual(direct.count('poseidon_agent_value_7'), 1)
            rotations = [line for line in native.splitlines() if '"ckks.rotatec"' in line]
            self.assertEqual(len(rotations), 2)
            self.assertNotIn('poseidon_agent_value_7', rotations[0])
            self.assertIn('poseidon_agent_value_7', rotations[-1])
            rows = [dict(agent_node=7, earth_input=f'%v{raw.nid}', emitter_input_level=levels[boot.nid])]
            placed, plan, _ = mocked_compilation(root, native, rows)
            self.assertEqual(audit_plan(placed, plan, PROFILE.spec, rows)[0]['agent_node'], 7)

    def test_t3_configurable_guard(self):
        program_text = square_source(29)
        _, program = _gpu_program(program_text, PROFILE)
        _, dag, _ = plan_program(program, {}, profile=NATIVE)
        peaks = [.75]*len(dag.kind)
        old, _, _ = plan_program(program, {}, profile=NATIVE, calibration_peaks=peaks)
        default, _, _ = plan_program(program, {}, profile=NATIVE, calibration_peaks=peaks, boot_range_cap=.90)
        strict, _, _ = plan_program(program, {}, profile=NATIVE, calibration_peaks=peaks, boot_range_cap=.50)
        self.assertEqual(old['boot_atten_k'], default['boot_atten_k'])
        self.assertEqual(old['substitutions'], default['substitutions'])
        self.assertEqual(set(strict['boot_atten_k'].values()), {1})
        self.assertEqual(strict['levels']['boot_range_cap'], .5)
        for invalid in (0, -1, .951, float('inf'), float('nan'), True):
            with self.assertRaises(ValueError):
                model_for(NATIVE, boot_range_cap=invalid)
        with TemporaryDirectory() as temp:
            package = repack_program(program_text, {}, frozen_table(parse(program_text)), Path(temp)/'export', scale_mode='native',
                                     calibration_inputs={'x':np.ones((1,2,4))}, boot_range_cap=.50)
            self.assertEqual(json.loads((package/'config/refresh_plan.json').read_text())['levels']['boot_range_cap'], .5)

    def test_t4_calibration_indices(self):
        ids = np.arange(36)[::-1]
        masks = np.arange(40)[None, :] < np.repeat([5, 17, 28], 12)[:, None]
        selected = select_stratified_calibration(ids, masks)
        self.assertEqual(selected, [*range(24,32),*range(12,20),*range(8)])
        for invalid in (1000, 1999, 2000, 3871):
            rejected = ids.copy()
            rejected[0] = invalid
            with self.assertRaises(ValueError):
                select_stratified_calibration(rejected, masks)

    def test_t5_fused_mechanics_and_ideal(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            graph, locations, fused, rows, placed, plan, _ = _fused_fixture(root)
            direct, levels, _ = _emit_fixture(root, graph, locations, boot_atten_k={7:2})
            audit, = audit_plan(placed, plan, PROFILE.spec, rows)
            self.assertEqual(rows[0]['emitter_input_level'], next(iter(levels.values())))
            self.assertEqual(fused.count('poseidon_agent_atten_mask_pre_7'), 1)
            self.assertEqual(fused.count('poseidon_agent_atten_pre_7'), 0)
            self.assertEqual(fused.count('poseidon_agent_atten_post_7'), 2)
            self.assertEqual(fused.count('poseidon_agent_mask_post_7'), 1)
            self.assertEqual(fused.count('"ckks.mulcp"'), direct.count('"ckks.mulcp"') + 1)
            values = {str(row['id']):row for row in plan['values']}
            after = values[audit['mask_restore_id']]
            self.assertEqual((after['level'],after['scale_log2']), (21,45))
            base = np.linspace(-.3, .8, SLOTS)
            mask = balanced_slot_mask(SLOTS)
            ideal = base * (mask/4)
            ideal = (ideal+ideal)*2 * mask
            np.testing.assert_allclose(ideal, base, rtol=0, atol=1e-12)

    def test_t6_fused_audit_rejects_tampering(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            _, _, _, rows, placed, plan, blobs = _fused_fixture(root)
            audit, = audit_plan(placed, plan, PROFILE.spec, rows)
            result = audit_runtime_plan_only(plan, PROFILE.spec, rows, native_scale_log2=40)
            self.assertEqual(result['boots'][0]['mask_restore_id'], audit['mask_restore_id'])
            pre,post = audit['fused_mask_ids']
            archive = root/'plan.bundle/data.bin'
            original = archive.read_bytes()
            mlir = placed.read_text()
            for identifier, altered in ((pre, 0.),(post, 0.)):
                enc = next(row for row in plan['initialization'] if str(row['output'])==identifier)
                start = next(blob['offset'] for blob in blobs if blob['content']==enc['payload']['content'])
                struct_value = struct.pack('<d', altered)
                archive.write_bytes(original[:start] + struct_value + original[start+8:])
                with self.assertRaises(ValueError):
                    audit_plan(placed, plan, PROFILE.spec, rows)
                archive.write_bytes(original)
            placed.write_text(mlir.replace('poseidon_agent_atten_post_7', 'invalid', 1))
            with self.assertRaises(ValueError):
                audit_plan(placed, plan, PROFILE.spec, rows)
            placed.write_text(mlir)
            bad = deepcopy(plan)
            plain = next(value for value in bad['values'] if str(value['id'])==post)
            plain['scale_log2'] += 1
            for check in (lambda: audit_plan(placed,bad,PROFILE.spec,rows),
                          lambda: audit_runtime_plan_only(bad,PROFILE.spec,rows,native_scale_log2=40)):
                with self.assertRaises(ValueError):
                    check()

    def test_t7_level_safe_subset(self):
        graph = DagBackend(SLOTS)
        gates = {}
        outputs = []
        for index, depth in enumerate((16,18)):
            source = graph.input(index)
            value = source*.5
            gates[source.nid] = {value.nid}
            for _ in range(depth-1):
                value = value*.5
            outputs.append(value)
        graph.output(outputs)
        model = model_for(NATIVE,boot_range_cap=.50)
        factors = {site:1 for site in gates}
        levels = _simulate_native(graph,gates,model,boot_atten_k=factors)
        self.assertIsNotNone(levels)
        self.assertEqual([levels[0][out.nid] for out in outputs], [6,4])
        sites = select_feasible_fused_mask_sites(graph,gates,model,factors)
        self.assertEqual(sites, frozenset({min(gates)}))
        self.assertEqual(len(_simulate_native(graph,gates,model,boot_atten_k=factors,
                                              post_boot_level_drop_sites=sites)[3]), len(gates))

    def test_t8_default_profile_is_unchanged(self):
        self.assertEqual(model_for(NATIVE).scale_model.boot_range_cap, .90)
        self.assertEqual(model_for(NATIVE), model_for(NATIVE,boot_range_cap=.90))
        self.assertEqual(decompose_rotation_naf(-1, SLOTS), (SLOTS-1,))

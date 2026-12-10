"""R19d exact integer-scale transitions and frozen real-sweep selection."""

from copy import deepcopy
import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from arranger.experiments.r19a_s2c_gpu_eval import _replay_trace, _trace_instructions
from arranger.experiments.r19c_s2c_precision_speed_eval import _return_types
from arranger.experiments.r19d_tier2_and_resnet20_q50_eval import select_relmax
from arranger.export.gpu import PoseidonGpuProfile, repack_program
from arranger.export.poseidon_gpu_boot import audit_plan, audit_runtime_plan_only, boot_locations
from arranger.export.poseidon_gpu_scale import emit, make_rescale_normalization
from arranger.manage.greedy import RecordingBackend
from arranger.paths import RESULTS_DIR
from arranger.plan import express, levels, record_dag, verify
from arranger.backends.refresh import RefreshBackend
from arranger.stage_plan import labels, model_for, prune, simulate, stage_cut
from _artifacts import require


Q43 = PoseidonGpuProfile('s2c_v4')
FIXED = PoseidonGpuProfile('s2c_q50p25')
LADDER = PoseidonGpuProfile('s2c_ladder')
REAL_SWEEP = (RESULTS_DIR/'r19c/a800-failover.tbmqk0/probe-evidence/probes-evidence/sweep-q43-low.json')


def bind_test_plan(trace, lowered, profile):
    """Construct only test ValueIds and payloads from the actual emitted graph."""
    instructions, payloads, outputs, _ = _trace_instructions(trace)
    op_pattern = re.compile(r'^\s*(%c\d+) = "ckks\.(\w+)"')
    types = re.compile(r'poly<(\d+) \* (\d+) \* (\d+)>')
    top = profile.boot['output_level']
    ids, values, inputs = {}, [], []
    with gzip.open(trace, 'rt') as raw, lowered.open('w') as bound:
        for line in raw:
            if line.startswith('  func.func'):
                for arg in re.findall(r'%arg\d+(?=:)', line):
                    identifier = ids[arg] = str(len(ids))
                    inputs.append(identifier)
                    values.append(dict(id=identifier, components=2, scale_log2=40, level=top))
            if match := op_pattern.match(line):
                identifier = ids[match[1]] = str(len(ids))
                components, scale, level = map(int, types.findall(line)[-1])
                values.append(dict(id=identifier, components=components, scale_log2=scale, level=level))
                left, right = line.rsplit(' : (', 1)
                line = f'{left} {{runtime.value_id = {identifier} : i64}} : ({right}'
            bound.write(line)
    initialization, execution, spans = [], [], []
    place = dict(kind='device', rank=0, index=0)
    bundle = lowered.parent/'test.bundle'
    bundle.mkdir()
    with (bundle/'data.bin').open('wb') as out:
        for ordinal, (result, name, operands, prop) in enumerate(instructions):
            if name == 'encode':
                array = np.broadcast_to(payloads[prop], (profile.slots,))
                data = np.asarray(array, dtype='<f8').tobytes()
                content = ids[result]
                spans.append(dict(content=content, offset=out.tell(), byte_length=len(data)))
                out.write(data)
                initialization.append(dict(kind='encode', output=content, payload=dict(kind='bundle', content=content)))
            else:
                op = {'bootstrapc': 'boot', 'addcc': 'add_cc'}.get(name, name)
                row = dict(kind='compute', op=op, inputs=[ids[arg] for arg in operands],
                           output=ids[result], ordinal=ordinal, place=place)
                if op == 'boot':
                    row['attrs'] = dict(implementation='native', operator_profile=profile.boot_id,
                                        target_level=top, target_scale_log2=40, target_components=2)
                execution.append(row)
    (bundle/'manifest.json').write_text(json.dumps(dict(blobs=spans)))
    return dict(format_version=2, external_inputs=inputs, final_outputs=[ids[arg] for arg in outputs],
                target=dict(target_id=profile.spec['target_id'], world_size=1, device_counts=[1]),
                values=values, initialization=initialization, execution=execution, finalization=[])


class S2cLadderTest(unittest.TestCase):
    def test_t1_exact_primes_and_transitions(self):
        self.assertEqual((len(LADDER.q_primes), len(LADDER.p_primes)), (50, 25))
        self.assertEqual([prime.bit_length() for prime in LADDER.q_primes], LADDER.context['rns_moduli_log2'])
        self.assertNotIn('rns_moduli', LADDER.context)
        for input_scale, drops, output_scale in ((80, 2, 50), (90, 3, 40), (100, 3, 40),
                                                 (68, 2, 40), (78, 2, 50), (70, 2, 40)):
            for level in range(7, 31):
                with self.subTest(level=level, scale=input_scale, drops=drops):
                    actual, multiplier, error = make_rescale_normalization(
                        LADDER.q_primes[:level+1], 2.0**input_scale, drops, 2.0**output_scale)
                    self.assertEqual(actual, drops)
                    self.assertGreater(multiplier, 0)
                    self.assertLessEqual(error, 1e-9)

    def test_t2_nine_square_chain_and_deep_ladder_replay(self):
        def lower(count):
            def run(backend):
                value = x = backend.input(0)
                for index in range(count):
                    backend.op_context = index
                    value = value*value
                    if index == 0:
                        value = value + x
                backend.output([value])
            return run

        with TemporaryDirectory() as directory:
            directory = Path(directory)
            for profile, count, boot_count in ((FIXED, 9, 1), (LADDER, 9, 0), (LADDER, 13, 1)):
                run = lower(count)
                graph, recorder, _ = record_dag(run, 32768, frontend_normalize=True, profile=profile.name)
                model = model_for(profile.name, atten_noise_weight=0.05)
                peaks = [0.4] * len(graph.kind)
                placement, stats = stage_cut(graph, labels(graph, recorder), model, node_peaks=peaks)
                planned, _ = prune(graph, placement, model, node_peaks=peaks)
                self.assertEqual(planned.boots, boot_count)
                if profile is LADDER:
                    before = simulate(graph, placement.refreshed_uses, model, node_peaks=peaks)
                    self.assertAlmostEqual(stats['best_end'], sum(before[1]) + model.boot_us*0.05*placement.boots)
                plan = express(graph, recorder, planned, profile=profile.name, node_peaks=peaks)
                agreed = verify(run, 32768, plan, profile=profile.name)
                self.assertEqual(agreed['inner_boots'], boot_count)
                self.assertTrue(all(x == 5 for x in agreed['boot_input_levels'].values()))
                self.assertTrue(all(x == 40 for x in agreed['boot_input_scales'].values()))
                if count != 13:
                    continue
                actual = RecordingBackend(32768)
                ids = []
                run(RefreshBackend(actual, policy='plan', plan=plan, on_planned_boot=ids.append,
                                   **levels(profile.name)))
                tags, rows = boot_locations(actual, ids, plan)
                scale, aligned = {}, {}
                trace = directory/'deep.mlir.gz'
                emit(actual, trace, profile.spec, name='deep', locations=tags, multiply_levels=3,
                     scale_mode='s2c_ladder', rns_moduli=profile.q_primes, boot_input_levels=scale,
                     boot_scale_aligned=aligned, boot_atten_k={int(n): k for n,k in plan['boot_atten_k'].items()})
                for row, (node, level) in zip(rows, scale.items(), strict=True):
                    row['emitter_input_level'] = level
                    row.update(atten_k=plan['boot_atten_k'].get(str(row['agent_node']), 0))
                    if node in aligned:
                        row['boot_scale_align'] = True
                lowered = directory/'lowered.mlir'
                runtime = bind_test_plan(trace, lowered, profile)
                self.assertEqual(len(audit_plan(lowered, runtime, profile.spec, rows)), boot_count)
                self.assertEqual(audit_runtime_plan_only(runtime, profile.spec, rows)['boot_count'], boot_count)
                bad = deepcopy(runtime)
                output, = bad['final_outputs']
                bad['values'][int(output)]['scale_log2'] = 50
                with self.assertRaises(ValueError):
                    audit_runtime_plan_only(bad, profile.spec, rows)
                x = np.linspace(0.59, 0.604, 32768)
                reference = x*x + x
                for _ in range(count - 1):
                    reference = reference*reference
                output, _ = _replay_trace(_trace_instructions(trace), [x])
                np.testing.assert_allclose(output[0], reference, atol=1e-12, rtol=0)

    def test_t3_rotate_and_cross_level_lazy_reduction(self):
        graph = RecordingBackend(32768)
        x = graph.input(0)
        reduced = (x * 0.125).rotate(1) + (x*x) * 0.25
        result = reduced.bootstrap() + (x*0.5).rotate(2)
        graph.output([result])
        site, = [node.id for node in graph.nodes if node.kind == 'bootstrap']
        counts, inputs, outputs, seen = [], [], [], []
        with TemporaryDirectory() as directory:
            for lazy in (False, True):
                trace = Path(directory)/f'{lazy}.mlir.gz'
                at_boot, fusion = {}, {}
                emit(graph, trace, Q43.spec, name='rotate_reduce', locations={site: 'poseidon_agent_boot_0'},
                     multiply_levels=3, scale_mode='s2c_v4', rns_moduli=Q43.q_primes,
                     s2c_lazy_rescale=lazy, boot_input_levels=at_boot, s2c_lazy_rescale_summary=fusion)
                tape = _trace_instructions(trace)
                counts.append(sum(op == 'rescalec' for _, op, _, _ in tape[0]))
                inputs.append(at_boot)
                outputs.append(_return_types(trace))
                seen.append(_replay_trace(tape, [np.linspace(-0.4, 0.4, 32768)])[0])
                with gzip.open(trace, 'rt') as stream:
                    rotations = [line for line in stream if '"ckks.rotatec"' in line]
                self.assertEqual(len(rotations), 2)
                self.assertIn('2 * 40 *', rotations[1])
                self.assertIn('2 * 68 *' if lazy else '2 * 40 *', rotations[0])
        self.assertEqual(counts[0] - counts[1], 1)
        self.assertEqual(inputs[0], inputs[1])
        self.assertEqual(outputs[0], outputs[1])
        np.testing.assert_allclose(seen[0], seen[1], atol=1e-12, rtol=0)

    def test_t3_materializes_scale_before_another_plain_multiply(self):
        graph = RecordingBackend(32768)
        x = graph.input(0)
        reduced = (x*0.125).rotate(1) + (x*x)*0.25
        again = (reduced*0.5).rotate(2)
        graph.output([reduced.rotate(3) + again + (x*0.0625).rotate(4)])
        inputs = [np.linspace(-0.4, 0.4, 32768)]
        output = []
        with TemporaryDirectory() as directory:
            for lazy in (False, True):
                trace = Path(directory)/f'{lazy}.mlir.gz'
                emit(graph, trace, Q43.spec, name='nested', locations={}, multiply_levels=3,
                     scale_mode='s2c_v4', rns_moduli=Q43.q_primes, s2c_lazy_rescale=lazy)
                output.append(_replay_trace(_trace_instructions(trace), inputs)[0])
        np.testing.assert_allclose(output[0], output[1], atol=1e-12, rtol=0)

    def test_t5_standalone_ladder_mini_package(self):
        source = ['@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)',
                  'def ladder_probe(x: Cipher[1,2,4]):', '    v0 = pack(x, layout="token")']
        source.extend(f'    v{i} = act(v{i-1}, fn="square", method="exact")' for i in range(1, 13))
        frozen = {f'v{i}': dict(fn='square', method='exact', op_id=i) for i in range(1, 13)}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            package = repack_program('\n'.join([*source, '    return v12', '']), {}, frozen, root/'export',
                                     scale_mode='s2c_ladder', boot_range_cap=0.24,
                                     calibration_inputs={'x': np.full((1, 2, 4), 0.7)})
            out = root/'trace'
            child = subprocess.run([sys.executable, '-B', str(package/'trace_model.py'), '--weights',
                                    str(package.parent/'weights/ladder_probe.npz'), '--output-dir', str(out),
                                    '--s2c-lazy-rescale'], capture_output=True)
            self.assertEqual(child.returncode, 0, child.stderr.decode())
            rows = json.loads((out/'agent_boot_trace.json').read_text())
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(row['emitter_input_level'] == 5 for row in rows))
            lowered = root/'lowered.mlir'
            plan = bind_test_plan(out/'trace_model.mlir.gz', lowered, LADDER)
            self.assertEqual(len(audit_plan(lowered, plan, LADDER.spec, rows)), len(rows))
            self.assertEqual(audit_runtime_plan_only(plan, LADDER.spec, rows)['boot_count'], len(rows))


@require(REAL_SWEEP)
class RealSweepTest(unittest.TestCase):
    def test_t4_real_q43_peak_optimum(self):
        cap, best, ratios = select_relmax(json.loads(REAL_SWEEP.read_text()))
        self.assertEqual(cap, 0.24)
        self.assertEqual(best, ratios[cap])

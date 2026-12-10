"""Focused checks for R25b's planner, tape replay, and calibration."""

from collections import Counter
from dataclasses import replace
from math import isfinite
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import runpy
import unittest
from unittest.mock import patch

import numpy as np

from arranger import calibration_fast, incremental_cost, plan
from arranger.backends import RefreshBackend
from arranger.dsl.parser import parse
from arranger.experiments import r25a_incremental_cost_and_fast_gen_eval as reference
from arranger.experiments import r25b_fast_gen_closeout_eval as evaluation
from arranger.experiments.r21a_offline_gen_and_template_compile_eval import (
    _calibration_reference, _sensitivity_reference,
)
from arranger.experiments.r22a_bert_full_e2e_eval import calibrate_full_transformer_program
from arranger.export.gpu import PoseidonGpuProfile, _gpu_program, repack_program
from arranger.lower import lower, pack_inputs
from arranger.tests.test_r25a_incremental_cost_and_fast_gen import _cnn, _transformer, _with_slots


class R25bTests(unittest.TestCase):
    def test_t1_dag_constant_pool_metadata_budget_and_negation(self):
        pool = incremental_cost._DagConstantPool(16384, None)
        axis = np.arange(16384, dtype=np.float64)
        for i in range(500):
            vector = axis+i
            item = pool.intern(vector)
            self.assertIsNone(item.vector)
            negative = pool.negated(item)
            self.assertIs(pool.negated(negative), item)
            self.assertIs(pool.intern(-vector), negative)
        self.assertLess(pool.metadata_bytes, 256*2**10)

        pool = incremental_cost._DagConstantPool(16384, None, need_neg_key=False)
        with patch.object(incremental_cost, 'blake2b', wraps=incremental_cost.blake2b) as digest:
            item = pool.intern(axis)
        self.assertEqual(digest.call_count, 1)
        self.assertIsNone(item.neg_key)

        for name in ('resnet20', 'bert'):
            with self.subTest(model=name):
                program, weights, table, _ = reference._synthetic_search(name)
                engine = incremental_cost.IncrementalCostEngine(max_trace_bytes=2**20)
                for i, (candidate, frozen) in enumerate(reference._adjacent(program, table)[:2]):
                    options = dict(profile=reference.PROFILE, frozen_approximations=frozen)
                    expected = plan.plan_program(candidate, weights, **options)
                    actual = engine.evaluate_program(candidate, weights, **options)
                    self.assertTrue(reference._equivalent_plan(expected, actual))
                    stats = actual[3]
                    self.assertLess(stats.cache_bytes, 2**20)
                    if i:
                        self.assertGreaterEqual(stats.statement_hits / len(candidate.ops), .8)

    def test_t2_paired_backend_single_const_validation_and_tamper_guard(self):
        clean = """def forward(backend):
    value = backend.input(0)
    a = backend.const([0.25])
    b = backend.const([0.75])
    backend.output([(value+a) * b + a])
"""
        profile = 'qwen48'
        slots = 16
        with TemporaryDirectory() as directory:
            model = Path(directory)/'model.py'
            model.write_text(clean)
            run = runpy.run_path(str(model))['forward']
            dag, recorder, _ = plan.record_dag(
                run, slots, profile=profile, audit=True, frontend_normalize=False,
                const_pool=incremental_cost._DagConstantPool(slots, None))
            refresh = plan.express(dag, recorder, plan._placement(dag, profile), profile=profile)
            options = dict(frontend_normalize=False, profile=profile)
            expected = reference._two_pass(run, slots, refresh, recorder.calls, recorder.output_nodes, **options)
            original = incremental_cost._DagConstantPool.intern
            seen = Counter()

            def intern(pool, vec):
                self.assertFalse(pool.need_neg_key)
                seen[tuple(vec)] += 1
                return original(pool, vec)

            with patch.object(incremental_cost._DagConstantPool, 'intern', intern), patch.object(
                    incremental_cost, '_vector', wraps=incremental_cost._vector) as vector:
                actual = plan._verify_package_and_calls(
                    run, slots, refresh, recorder.calls, recorder.output_nodes, **options)
            self.assertEqual(seen, Counter({(.25,): 1, (.75,): 1}))
            self.assertEqual(vector.call_count, 2)
            self.assertEqual({k: v for k, v in actual.items() if k != 'apply_s'},
                             {k: v for k, v in expected.items() if k != 'apply_s'})
            for changed in (clean.replace('value+a', 'value-a'), clean.replace('[0.75]', '[0.625]'),
                            clean.replace('* b + a', '* a + b')):
                model.write_text(changed)
                with self.assertRaisesRegex(plan.PlanError, 'call sequence differs'):
                    plan._verify_package_and_calls(runpy.run_path(str(model))['forward'], slots, refresh,
                                                   recorder.calls, recorder.output_nodes, **options)

        with self.subTest(domain=(-6.0, 6.0)), TemporaryDirectory() as directory:
            source = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def symmetric_gelu(x: Cipher[1,8,16]):
    p = pack(x, layout="multi_token")
    y = act(p, fn="gelu", method="cheb", deg=63, domain=(-6.0,6.0))
    return y
'''
            program = parse(source)
            source, table = reference._source_and_frozen(program, reference.frozen_points(program))
            _, target = _gpu_program(source, PoseidonGpuProfile('s2c_q50p25'), token_layout='multi_token')
            _, _, _, expected = plan.plan_program(target, {}, keep_recorder=True, profile=reference.PROFILE,
                                                   frozen_approximations=table)
            package = repack_program(source, {}, table, Path(directory)/'package',
                                     token_layout='multi_token', scale_mode='s2c_q50p25')
            counts = reference._read(package/'config/refresh_plan.json')['replay']
            self.assertEqual(counts['calls'], len(expected.calls))

    def test_t3_scalar_compression_and_flat_evaluator_bitwise_exact(self):
        recorded = SimpleNamespace(slots=4, nodes=[
            SimpleNamespace(id=0, kind='constant', data=np.full(4, .5)),
            SimpleNamespace(id=1, kind='constant', data=np.arange(4.0))],
            call_nids=(), _outputs=[], _inputs=[], layout_periods={}, layout_events=(), sub_negatives={})
        constants = plan._extract_recorded_tape(recorded).constants
        self.assertIsInstance(constants[0], float)
        self.assertIsInstance(constants[1], np.ndarray)
        for make in (_cnn, _transformer):
            with self.subTest(model=make.__name__):
                program, weights, arrays = make()
                if make is _transformer:
                    program = calibrate_full_transformer_program(program, weights, arrays)[0]
                program = _with_slots(program, 1024)
                frozen = reference.frozen_points(program)
                refresh, inner, _, recorder = plan.plan_program(
                    program, weights, profile=reference.PROFILE, frozen_approximations=frozen,
                    keep_recorder=True)
                packed = pack_inputs(program, [arrays[p.name] for p in program.params])
                tape = plan._record_calibration(program, weights, frozen, 'standard')
                peaks = plan.collect_calibration_peaks(program, weights, packed, recorder=recorder,
                                                       inner=inner, recorded_tape=tape)
                expected = _calibration_reference(program, weights, packed, recorder, inner,
                                                   frozen_approximations=frozen, conv_schedule='standard')
                np.testing.assert_array_equal(peaks, expected)
                with_boots, sites = plan._splice_planned_boots_into_tape(tape, refresh)
                legacy = plan._FastRecord(program.header.slots)
                observed = []
                active = RefreshBackend(legacy, policy='plan', plan=refresh,
                                        on_planned_boot=observed.append, **plan.levels(reference.PROFILE))
                lower(program, weights, active, frozen_approximations=frozen)
                self.assertEqual(sites, observed)
                self.assertTrue(sites)
                sample = [row[0] for row in packed]
                for _ in range(2):
                    self.assertEqual(plan.collect_boot_sensitivities(with_boots, sites, sample),
                                     _sensitivity_reference(legacy, observed, sample))

    def test_t4_compact_keep_mask_and_timing_fields(self):
        program, weights, inputs = _transformer()

        class FullKeep(calibration_fast._Collector):
            def raw_softmax_event(self, op_id, x, keep):
                if self.settings is not None:
                    return self.row_sums(op_id, x, keep)
                self._extend(self.scores, op_id, x[keep])
                self.saved[op_id].append((x.copy(), keep.copy()))
                self.cache_bytes += x.nbytes + keep.nbytes

        for kind in ('all', 'causal'):
            with self.subTest(mask=kind):
                candidate = replace(program, ops=tuple(
                    replace(op, attrs=dict(op.attrs, keep=kind)) if op.kind == 'softmax' else op
                    for op in program.ops))
                fitted = calibration_fast.calibrate_transformer_fast(candidate, weights, inputs, chunk_size=2)
                with patch.object(calibration_fast, '_Collector', FullKeep):
                    expected = calibration_fast.calibrate_transformer_fast(candidate, weights, inputs, chunk_size=2)
                self.assertEqual(fitted[:2], expected[:2])
                self.assertEqual({k: v for k, v in fitted[2].items() if isinstance(v, dict)},
                                 {k: v for k, v in expected[2].items() if isinstance(v, dict)})
                size, full = (result[2]['score_cache_bytes'] for result in (fitted, expected))
                (self.assertLess if kind == 'all' else self.assertEqual)(size, full)
                for name in ('collection_s', 'fit_s'):
                    self.assertTrue(isfinite(fitted[2][name]) and fitted[2][name] >= 0)

        with self.subTest(forward_check='layerwise_exact_inputs'):
            program = parse('''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def bert_probe(x: Cipher[1,2,2], mask: Mask[1,2]):
    h0 = pack(x, layout="multi_token")
    m0 = pack(mask, layout="flat", gap=1)
    h1 = add(h0, h0)
    h2 = add(h1, h1)
    return h2
''')
            inputs = dict(x=np.arange(1., 13.).reshape(3, 2, 2), mask=np.ones((3, 2)))
            options = dict(chunk_size=2, layer_count=2)
            identical = evaluation._bert_layerwise_forward(program, {}, inputs, program, program, **options)
            self.assertTrue(identical['program_forward'])
            self.assertEqual(identical['max_forward_abs_diff'], 0.)
            changed = replace(program, ops=program.ops[:2]+(replace(program.ops[2], kind='mul'),)+program.ops[3:])
            different = evaluation._bert_layerwise_forward(program, {}, inputs, changed, program, **options)
            self.assertFalse(different['program_forward'])
            self.assertEqual([row['samples'] for row in different['layers']], [3, 3])
            self.assertGreater(different['layers'][0]['violations'], 0)
            self.assertEqual(different['layers'][1]['violations'], 0)
            self.assertEqual(different['layers'][1]['max_abs_diff'], 0.)

    def test_t5_r25b_mac_gate_and_verdict(self):
        rows = {group: [dict(equivalent=True, speed_target_met=True) for _ in models]
                for group, models in evaluation.MATRIX.items()}
        kwargs = dict(tests_passed=True, peak_rss_bytes=4*reference.GIB)
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(rows, **kwargs)), 'R25B_MAC_PASS')
        rows['B1'][0]['speed_target_met'] = False
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(rows, **kwargs)), 'R25B_MAC_PARTIAL')
        rows['B1'][0]['equivalent'] = False
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(rows, **kwargs)), 'R25B_MAC_BLOCKED')
        rows['B1'][0]['equivalent'] = True
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(
            rows, **dict(kwargs, peak_rss_bytes=4*reference.GIB+1))), 'R25B_MAC_BLOCKED')

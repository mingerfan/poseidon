"""Deterministic Mac-only acceptance tests for R25a."""

from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from arranger import calibration_fast, incremental_cost, pipeline, pipeline_config, plan, transformer_tensor
from arranger.backends import CountBackend, RefreshBackend
from arranger.dsl.parser import parse
from arranger.experiments import r25a_incremental_cost_and_fast_gen_eval as evaluation
from arranger.experiments.r21a_offline_gen_and_template_compile_eval import _calibration_reference, _sensitivity_reference
from arranger.experiments.r22a_bert_full_e2e_eval import calibrate_full_transformer_program
from arranger.experiments.r22b_qwen2_full_e2e_eval import calibrate_qwen_program
from arranger.lower import lower, pack_inputs
from arranger.tests.test_r22a_bert_full_e2e import CALIBRATION_SOURCE


CNN = '''@fhe.program(slots=16384, refresh="agent", placement="program-plan", l_max=5, boot_out_level=5)
def compact_cnn(x: Cipher[1,2,4,4]):
    p = pack(x, layout="mux")
    c0 = conv2d(p, w=W["w0"], stride=(1,1), pad=(1,1))
    a0 = act(c0, fn="relu", method="cheb", deg=15, domain=(-0.8,0.8))
    c1 = conv2d(a0, w=W["w1"], stride=(1,1), pad=(1,1))
    a1 = act(c1, fn="relu", method="cheb", deg=19, domain=(-0.8,0.8))
    c2 = conv2d(a1, w=W["w2"], stride=(1,1), pad=(1,1))
    a2 = act(c2, fn="relu", method="cheb", deg=17, domain=(-0.8,0.8))
    f = mean(a2, axis=(2,3), keepdim=False)
    return f
'''


def _cnn():
    weights = {f'w{i}': np.cos(np.arange(36).reshape(2, 2, 3, 3)*.73+i)*.06 for i in range(3)}
    arrays = dict(x=np.sin(np.arange(96).reshape(3, 2, 4, 4)*.38)*.3)
    return parse(CNN), weights, arrays


def _transformer():
    source = CALIBRATION_SOURCE.replace(
        '    v0 = act(u0,', '    u0_linear = linear(u0, w=W["p0"], algo="bsgs")\n    v0 = act(u0_linear,',
    ).replace(
        '    v1 = act(u1,', '    u1_linear = linear(u1, w=W["p1"], algo="bsgs")\n    v1 = act(u1_linear,',
    )
    weights = {f'p{i}': np.eye(16)*(.7+i*.05) for i in range(2)}
    x = (0.18*np.sin(np.arange(3*8*16)*.41)+.03*np.cos(np.arange(3*8*16)*.37)).reshape(3, 8, 16)
    mask = np.array([[1]*8, [1]*6+[0]*2, [1]*4+[0]*4])
    return parse(source), weights, dict(x=x, mask=mask)


def _with_slots(program, slots):
    return replace(program, header=replace(program.header, slots=slots))


def _vary(program):
    ops = list(program.ops)
    index = next(i for i, op in enumerate(ops) if op.kind == 'act')
    op = ops[index]
    ops[index] = replace(op, attrs=dict(op.attrs, deg=op.attrs['deg']+2))
    return replace(program, ops=tuple(ops))


class R25aTests(unittest.TestCase):
    def test_t1_incremental_cost_engine_exact_and_adjacent_hit(self):
        for make, normalized in ((_cnn, False), (_transformer, True)):
            program, weights, _ = make()
            for value in weights.values():
                value.flags.writeable = False
            for profile in ('qwen48', evaluation.PROFILE):
                with self.subTest(program=program.name, profile=profile):
                    engine = incremental_cost.IncrementalCostEngine()
                    for candidate_index, candidate in enumerate((program, _vary(program))):
                        table = evaluation.frozen_points(candidate)
                        options = dict(profile=profile, frontend_normalize=normalized,
                                       frozen_approximations=table)
                        expected = plan.plan_program(candidate, weights, **options, keep_recorder=True)
                        recorded = []

                        def record(*args, **kwargs):
                            result = plan.record_dag(*args, **kwargs)
                            recorded.append(result[1])
                            return result

                        with patch.object(incremental_cost, 'record_dag', side_effect=record):
                            actual = engine.evaluate_program(candidate, weights, **options)
                        self.assertTrue(evaluation._equivalent_plan(expected, actual))
                        self.assertEqual(expected[1].kind, actual[1].kind)
                        self.assertEqual(expected[1].args, actual[1].args)
                        self.assertEqual(expected[1].prog_op, actual[1].prog_op)
                        self.assertEqual(expected[3].calls, recorded[0].calls)
                        self.assertEqual(expected[3].node_stage, recorded[0].node_stage)
                        self.assertEqual(expected[3].output_nodes, recorded[0].output_nodes)
                        stats = actual[3]
                        if candidate_index:
                            self.assertGreater(stats.statement_hits, 0)
                            self.assertLessEqual(stats.statement_misses, 2)
                            self.assertGreater(stats.reused_events, 0)

                    summary = engine.summarize_program(candidate, weights, **options)
                    count = CountBackend(candidate.header.slots)
                    lower(candidate, weights, count, frozen_approximations=table)
                    self.assertEqual(summary['op_counts'], count.stats()['counts'])
                    self.assertEqual(summary['rot_keys'], count.stats()['rot_steps'])

            mutable = {name: value.copy() for name, value in weights.items()}
            engine = incremental_cost.IncrementalCostEngine()
            engine.evaluate_program(program, mutable)
            for matrix in mutable.values():
                matrix.flat[0] *= 3
            actual = engine.evaluate_program(program, mutable)
            self.assertTrue(evaluation._equivalent_plan(plan.plan_program(program, mutable), actual))
            self.assertGreater(actual[3].bypassed_statements, 0)
            engine.clear()
            self.assertFalse(engine.region_cache)

    def test_t2_modular_pipeline_incremental_summary_and_neutrality(self):
        program, weights, _ = _cnn()
        for value in weights.values():
            value.flags.writeable = False
        for module in (pipeline, pipeline_config, incremental_cost, calibration_fast):
            self.assertIsNone(re.search(r'resnet|\bbert\b|qwen2', Path(module.__file__).read_text(), re.I))
        full_config = pipeline_config.PipelineConfig.default()
        config = full_config.with_overrides(['synthesis.cost_engine=incremental_summary'])
        full, optimized = pipeline.ModularPipeline(full_config), pipeline.ModularPipeline(config)
        with TemporaryDirectory() as temp:
            for i, candidate in enumerate((program, _vary(program))):
                text, coefficients = evaluation._source_and_frozen(candidate, evaluation.frozen_points(candidate))
                source = dict(program_text=text, approximations=coefficients)
                plans = [
                    owner.run(output_dir=Path(temp)/f'{name}-{i}', start_from='refresh', stop_after='refresh',
                              inputs=source, weights=weights)['refresh'].refresh_plan
                    for name, owner in (('full', full), ('optimized', optimized))
                ]
                for field in ('boots', 'cuts', 'boot_atten_k'):
                    self.assertEqual(plans[0].get(field), plans[1].get(field))
                self.assertIn('incremental_cost', plans[1])
            self.assertGreater(plans[1]['incremental_cost']['statement_hits'], 0)

    def test_t3_unified_tape_peaks_periods_sensitivity_and_single_pass_package(self):
        with TemporaryDirectory() as base:
            for index, make in enumerate((_cnn, _transformer)):
                with self.subTest(fixture=make.__name__):
                    original, weights, inputs = make()
                    if index == 1:
                        original, _, _ = calibrate_full_transformer_program(original, weights, inputs)
                    original = _with_slots(original, 16384)
                    program = _with_slots(original, 32768)
                    table = evaluation.frozen_points(program)
                    graph_options = dict(profile=evaluation.PROFILE, frozen_approximations=table)
                    base_plan, inner, placement, recorder = plan.plan_program(
                        program, weights, calibration_inputs=inputs, keep_recorder=True, **graph_options)
                    tape = plan._record_calibration(program, weights, table, 'standard')
                    arguments = [inputs[param.name] for param in program.params]
                    packed = pack_inputs(program, arguments)
                    ref_peaks = _calibration_reference(program, weights, packed, recorder, inner,
                                                       frozen_approximations=table, conv_schedule='standard')
                    peak_kwargs = dict(recorder=recorder, inner=inner, frozen_approximations=table)
                    peaks = plan.collect_calibration_peaks(program, weights, packed, **peak_kwargs)
                    np.testing.assert_allclose(peaks, ref_peaks, rtol=0, atol=1e-12)
                    bootable = plan._bootable_nodes(inner, recorder) | frozenset(
                        plan._placement(inner, evaluation.PROFILE).boot_nodes)
                    focused = plan.collect_calibration_peaks(
                        program, weights, packed, observe_nodes=bootable, recorded_tape=tape, **peak_kwargs)
                    np.testing.assert_array_equal(np.asarray(focused)[list(bootable)],
                                                  np.asarray(peaks)[list(bootable)])
                    search = dict(profile=evaluation.PROFILE, full_search=True, budget=None)
                    self.assertEqual(plan._choose_placement(inner, recorder, **search, node_peaks=peaks)[0],
                                     plan._choose_placement(inner, recorder, **search, node_peaks=focused)[0])
                    periods = plan.collect_static_periods(program, weights, recorded_tape=tape, **peak_kwargs)
                    self.assertEqual(periods, plan.collect_static_periods(program, weights, **peak_kwargs))
                    self.assertTrue(any(period > 1 for period in periods) if index == 0 else all(
                        period == 1 for period in periods))
                    dirty = [row.copy() for row in packed]
                    dirty[0][0, -1] += 2
                    with self.assertRaises(plan.PlanError):
                        plan.collect_calibration_peaks(program, weights, dirty, recorded_tape=tape,
                                                       period_checks={recorder.calls[0][1]: 2}, **peak_kwargs)
                    plan_options = dict(calibration_inputs=inputs, boot_atten_mode='xavg_sens', boot_range_cap=.36)
                    legacy = plan.plan_program(program, weights, _reuse_tape=False, **graph_options, **plan_options)[0]
                    optimized = plan.plan_program(program, weights, **graph_options, **plan_options)[0]
                    for key in ('boot_atten_factors', 'boot_atten_k', 'boot_xavg_p'):
                        self.assertEqual(legacy[key], optimized[key])
                    for site, pair in legacy['boot_sensitivities'].items():
                        np.testing.assert_allclose(list(optimized['boot_sensitivities'][site].values()),
                                                   list(pair.values()), atol=1e-12, rtol=0)
                    with_boots, sites = plan._splice_planned_boots_into_tape(tape, base_plan)
                    conventional = plan._FastRecord(program.header.slots)
                    observed = []
                    active = RefreshBackend(conventional, policy='plan', plan=base_plan,
                                            on_planned_boot=observed.append, **plan.levels(evaluation.PROFILE))
                    lower(program, weights, active, frozen_approximations=table)
                    self.assertEqual(sites, observed)
                    sample = [row[0] for row in packed]
                    actual = plan.collect_boot_sensitivities(with_boots, sites, sample)
                    reference = _sensitivity_reference(conventional, observed, sample)
                    for site in sites:
                        np.testing.assert_allclose(actual[site], reference[site], rtol=0, atol=1e-12)

                    root = Path(base)/str(index)
                    root.mkdir()
                    stats = evaluation._b2(original, weights, table, inputs, root, 'standard', require_speed=False)
                    self.assertTrue(stats['equivalent'], stats)
                    generated = next((root/'optimized').rglob('model.py'))
                    package = next(parent for parent in generated.parents
                                   if (parent/'config/refresh_plan.json').is_file())
                    generated_plan = json.loads((package/'config/refresh_plan.json').read_text())
                    with plan._Package(package) as loaded:
                        weights_path = next((package.parent/'weights').glob('*.npz'))
                        package_weights = loaded.weights_module.load(weights_path)
                        _, independent, _ = plan.record_dag(
                            lambda backend: loaded.runtime.invoke(backend.inner, package_weights, active=backend),
                            program.header.slots, profile=evaluation.PROFILE, frontend_normalize=index == 1)
                    generated.write_text(generated.read_text()+'''

_clean_forward = forward

def forward(backend, *args, **kwargs):
    first, *rest = _clean_forward(backend, *args, **kwargs)
    raw = first.value
    changed = [x+1.0 for x in raw] if isinstance(raw, list) else raw+1.0
    return [type(first)(changed, first.layout), *rest]
''')
                    with plan._Package(package) as loaded, self.assertRaisesRegex(plan.PlanError, 'call sequence differs'):
                        plan._verify_package_and_calls(
                            lambda backend: loaded.runtime.invoke(backend.inner, package_weights, active=backend),
                            program.header.slots, generated_plan, independent.calls, independent.output_nodes,
                            profile=evaluation.PROFILE, frontend_normalize=index == 1)

    def test_t4_single_pass_transformer_calibration_equivalence(self):
        program, weights, inputs = _transformer()
        original = calibrate_full_transformer_program(program, weights, inputs, chunk_size=2)[0]
        first = original.producer('s0')
        stress = replace(program, ops=tuple(
            replace(first, attrs=dict(first.attrs, steps=8)) if op.outputs == ('s0',) else op
            for op in program.ops))
        dynamic = replace(program, ops=tuple(
            replace(op, kind='rmsnorm') if op.kind == 'layernorm' else
            replace(op, attrs=dict(op.attrs, scale=2.0)) if op.outputs == ('a1',) else op
            for op in program.ops))
        for candidate, policy, reference in (
                (program, 'bert_compact', calibrate_full_transformer_program),
                (stress, 'bert_compact', calibrate_full_transformer_program),
                (dynamic, 'qwen_dynamic', calibrate_qwen_program)):
            with self.subTest(policy=policy, input_steps=candidate.producer('s0').attrs['steps']):
                expected = reference(candidate, weights, inputs, chunk_size=2)
                with patch.object(transformer_tensor, 'run', wraps=transformer_tensor.run) as calls:
                    actual = calibration_fast.calibrate_transformer_fast(
                        candidate, weights, inputs, policy=policy, chunk_size=2)
                    self.assertEqual(calls.call_count, 2)
                    self.assertEqual(actual[2]['forward_passes'], 1)
                    self.assertFalse(actual[2]['fallback_second_pass'])
                comparison = evaluation.calibration_equivalence(weights, inputs, actual, expected)
                self.assertTrue(comparison['equivalent'], comparison)
                with patch.object(transformer_tensor, 'run', wraps=transformer_tensor.run) as calls:
                    fallback = calibration_fast.calibrate_transformer_fast(
                        candidate, weights, inputs, policy=policy, chunk_size=2, max_cached_score_bytes=1)
                    self.assertEqual(calls.call_count, 4)
                    self.assertEqual(fallback[2]['forward_passes'], 2)
                    self.assertTrue(fallback[2]['fallback_second_pass'])
                self.assertEqual(fallback[:2], actual[:2])
                metrics = {'forward_passes', 'chunks_run', 'score_cache_bytes', 'fallback_second_pass', 'collection_s', 'fit_s'}
                self.assertEqual({k: v for k, v in fallback[2].items() if k not in metrics},
                                 {k: v for k, v in actual[2].items() if k not in metrics})

    def test_t5_r25a_mac_gate_and_verdict(self):
        passing = {f'B{i}': [dict(equivalent=True, speed_target_met=True)] for i in range(1, 5)}
        kwargs = dict(tests_passed=True, peak_rss_bytes=4*evaluation.GIB)
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(passing, **kwargs)), 'R25A_MAC_PASS')
        passing['B1'][0]['speed_target_met'] = False
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(passing, **kwargs)), 'R25A_MAC_PARTIAL')
        passing['B1'][0]['equivalent'] = False
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(passing, **kwargs)), 'R25A_MAC_BLOCKED')
        passing['B1'][0]['equivalent'] = True
        kwargs['peak_rss_bytes'] += 1
        self.assertEqual(evaluation.stage_verdict(evaluation.mac_gate(passing, **kwargs)), 'R25A_MAC_BLOCKED')
